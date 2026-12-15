"""Step CF2: the CPU-preset VRAM check of ``scripts/check-embed-router.sh``, with fakes.

The script is copied into a scratch tree with a fake ``hugin-jail`` (a router that holds one
model, answers the probe's subcommands and applies ``POST /models/unload``) and a fake
``nvidia-smi`` (VRAM computed from what the fake router has loaded). One scenario per hole the
FX2 tester found, plus the green runs. The real router is checked by hand (the step's log).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = [pytest.mark.unit, pytest.mark.skipif(not shutil.which("jq"), reason="needs jq")]

SCRIPT = REPO_ROOT / "scripts" / "check-embed-router.sh"
LIB = REPO_ROOT / "scripts" / "lib" / "embed-vram.sh"
PRIVATE_VAR = REPO_ROOT / "scripts" / "lib" / "private-var.sh"
# Synthetic names: the script must use the ones the app gives it, whatever they are.
CHAT, CPU, GPU = "chat-x", "cpu-x", "gpu-x"

FAKE_JAIL = (
    """#!/usr/bin/env python3
import json, os, sys

state_path, sc = os.environ["FAKE_STATE"], json.loads(os.environ["FAKE_SCENARIO"])
state = json.load(open(state_path))
IDS = ["@CPU@", "@GPU@", "@CHAT@"]
if sys.argv[2:4] == ["-m", "hugin"]:
    assert sys.argv[4:] == ["models", "--json"], sys.argv
    if sc.get("models_fails"):
        print("error: no chat model", file=sys.stderr); sys.exit(2)
    print(json.dumps({"registry": "x", "chat": {"id": "@CHAT@", "served_name": "@CHAT@",
        "config_version": "0" * 12, "source": "roles.chat"},
        "embedder": {"id": "e", "placements": {"cpu": "@CPU@", "gpu": "@GPU@"}}}))
    sys.exit(0)
cmd = sys.argv[3]
open(state_path + ".calls", "a").write(" ".join(sys.argv[3:]) + "\\n")
GOOD = {"dims": [1024], "norm_min": 1.0, "norm_max": 1.0, "index_order_ok": True,
        "batch_vs_single_cos": 1.0, "reorder_vs_single_cos_min": 1.0, "base64_dims": 1024,
        "base64_vs_list_cos": 1.0, "tokenize_status": 200, "tokenize_n": 5,
        "throughput_tok_s": 300.0}

def save():
    json.dump(state, open(state_path, "w"))

if cmd == "list":
    status = {i: ("loaded" if i in state["loaded"] else "unloaded") for i in IDS}
    print(json.dumps({"models": status}))
elif cmd == "unload":
    if sc.get("unload_fails"):
        print(json.dumps({"error": "boom"})); sys.exit(1)
    was = list(state["loaded"])
    state["loaded"] = [i for i in was if i in sc.get("unload_leaves", [])]
    save()
    print(json.dumps({"was_loaded": was, "unload_status": {}, "still_loaded": state["loaded"]}))
elif cmd == "embed":
    model = sys.argv[4]
    state["loaded"] = [model]
    if model == "@CPU@":
        state["fall"] = sc.get("fall_after_cpu", 0)
    save()
    print(json.dumps({"model": model, **GOOD}))
elif cmd == "vectors":
    print(json.dumps({"model": sys.argv[4], "vectors": [[0.1, 0.2]]}))
elif cmd == "cos":
    print(json.dumps({"cos_min": 1.0, "cos_max": 1.0, "cos_all": [1.0], "same_top3_order": "1/1"}))
elif cmd == "chat":
    assert sys.argv[4] == "@CHAT@", sys.argv
    state["loaded"] = ["@CHAT@"]
    save()
    print(json.dumps({"status": 200, "seconds": 1.0, "finish": "stop", "reply": "ok"}))
""".replace("@CPU@", CPU)
    .replace("@GPU@", GPU)
    .replace("@CHAT@", CHAT)
)

FAKE_SMI = """#!/usr/bin/env python3
import json, os

sc = json.loads(os.environ["FAKE_SCENARIO"])
state = json.load(open(os.environ["FAKE_STATE"]))
used = sc.get("foreign", 300) - state.get("fall", 0)
used += sum(sc["footprint"].get(i, 0) for i in state["loaded"])
print(used)
"""

BASH = "/bin/bash"
FOOT = {CHAT: 6800, GPU: 1200, CPU: 0}


def run(tmp: Path, **scenario: object) -> tuple[int, str]:
    tree = tmp / "tree"
    for name in ("scripts/lib", "deploy/devbox", "bin"):
        (tree / name).mkdir(parents=True, exist_ok=True)
    shutil.copy(SCRIPT, tree / "scripts" / "check-embed-router.sh")
    shutil.copy(LIB, tree / "scripts" / "lib" / "embed-vram.sh")
    shutil.copy(PRIVATE_VAR, tree / "scripts" / "lib" / "private-var.sh")
    for path, text in (
        (tree / "deploy/devbox/hugin-jail", FAKE_JAIL),
        (tree / "bin/nvidia-smi", FAKE_SMI),
    ):
        path.write_text(text)
        path.chmod(0o755)
    sc = {"footprint": FOOT, **scenario}
    state = tmp / "state.json"
    state.write_text(json.dumps({"loaded": sc.pop("initial_loaded", [CHAT])}))
    env = {
        **os.environ,
        "FAKE_STATE": str(state),
        "FAKE_SCENARIO": json.dumps(sc),
        "PATH": f"{tree / 'bin'}:{os.environ['PATH']}",
        "SETTLE_SLEEP": "0",
    }
    done = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [BASH, str(tree / "scripts" / "check-embed-router.sh"), "--no-cut"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    run.calls = (
        (tmp / "state.json.calls").read_text() if (tmp / "state.json.calls").exists() else ""
    )
    summaries = list((tree / "var" / "check-embed-router").glob("*/summary.txt"))
    return done.returncode, summaries[0].read_text() if summaries else done.stderr


@pytest.mark.parametrize("loaded", [[CHAT], [GPU], [CPU], []])
def test_green_from_every_starting_state(tmp_path: Path, loaded: list[str]) -> None:
    code, text = run(tmp_path, initial_loaded=loaded)
    assert code == 0, text
    assert "ok    cpu: baseline 300 MiB, nothing loaded" in text
    assert "GREEN" in text


def test_the_cpu_embedder_on_the_gpu_is_a_rise_that_no_eviction_hides(tmp_path: Path) -> None:
    # the old check passed 7005 -> 1300 after the eviction of the chat model (hole a)
    code, text = run(tmp_path, footprint={**FOOT, CPU: 1300})
    assert code == 1
    assert "FAIL  cpu: VRAM rose by 1300 MiB at after the probe" in text


@pytest.mark.parametrize(("rise", "green"), [(127, True), (128, False), (299, False)])
def test_the_rise_limit_edge(tmp_path: Path, rise: int, green: bool) -> None:
    code, text = run(tmp_path, footprint={**FOOT, CPU: rise})
    assert (code == 0) is green, text


def test_a_fall_with_nothing_loaded_at_the_baseline_is_unexplained(tmp_path: Path) -> None:
    code, text = run(tmp_path, fall_after_cpu=200)
    assert code == 1
    assert "FAIL  cpu: VRAM fell by 200 MiB at after the probe" in text
    assert "unexplained" in text


def test_an_unload_that_leaves_the_chat_model_is_a_silent_no_eviction(tmp_path: Path) -> None:
    code, text = run(tmp_path, unload_leaves=[CHAT])
    assert code == 1
    assert f"models still loaded after the unload: {CHAT}" in text


def test_the_cpu_embedder_left_loaded_is_not_a_loaded_at_start_excuse(tmp_path: Path) -> None:
    code, text = run(tmp_path, initial_loaded=[CPU], unload_leaves=[CPU])
    assert code == 1
    assert f"models still loaded after the unload: {CPU}" in text


def test_a_gpu_that_does_not_settle_low_is_not_a_known_state(tmp_path: Path) -> None:
    code, text = run(tmp_path, foreign=5000)
    assert code == 1
    assert "not a known state" in text


def test_the_script_uses_the_names_the_app_gives_it(tmp_path: Path) -> None:
    code, text = run(tmp_path)
    assert code == 0, text
    assert f"models: chat {CHAT}, embedder cpu {CPU}, gpu {GPU}" in text
    for name in (CPU, GPU, CHAT):
        assert f"ok    listed: {name}" in text
    calls = run.calls.splitlines()
    assert f"embed {CPU}" in calls
    assert f"embed {GPU}" in calls
    assert f"vectors {CPU}" in calls
    assert f"vectors {GPU}" in calls
    assert f"chat {CHAT}" in calls
    assert not any("qwen" in line for line in [*calls, text])


def test_names_that_cannot_be_read_stop_the_script_before_any_router_call(
    tmp_path: Path,
) -> None:
    code, text = run(tmp_path, models_fails=True)
    assert code == 1
    assert "FAIL  the app's model names could not be read" in text
    assert "RED: 1 failed" in text
    assert run.calls == ""


def test_a_failed_unload_call_fails_the_check(tmp_path: Path) -> None:
    code, text = run(tmp_path, unload_fails=True)
    assert code == 1
    assert "FAIL  cpu: the unload call failed" in text
    assert "FAIL  cpu: models still loaded after the unload: the unload call failed" in text


# --- The judging functions alone -------------------------------------------------------------


def judge(call: str) -> tuple[int, str]:
    done = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [BASH, "-c", f". {LIB}; {call}"], capture_output=True, text=True, check=False, timeout=10
    )
    return done.returncode, done.stdout


@pytest.mark.parametrize(
    ("call", "code"),
    [
        ("judge_cpu_vram 300 a=300 b=427", 0),
        ("judge_cpu_vram 300 a=428", 1),
        ("judge_cpu_vram 300 a=236", 0),
        ("judge_cpu_vram 300 a=235", 1),
        ("judge_cpu_vram 300 a=300 b=100 c=300", 1),  # a dip between two good readings
        ("judge_baseline 300 ''", 0),
        ("judge_baseline 1025 ''", 1),
        ("judge_baseline 300 x", 1),
    ],
)
def test_the_judging_functions(call: str, code: int) -> None:
    assert judge(call)[0] == code
