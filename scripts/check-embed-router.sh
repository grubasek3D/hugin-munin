#!/usr/bin/env bash
# Live check of the two embedder presets on the jailed model router (retrieval step 2,
# design note tech/retrieval-v1.md section 3.2). The app's way: every request is made by a Python
# probe inside hugin-jail, over the router's unix socket (/run/hugin/model/router.sock).
# nvidia-smi runs on the host, between the probe's calls.
#
#   scripts/check-embed-router.sh            # all checks; the chat model is loaded at the end
#   scripts/check-embed-router.sh --no-cut   # skip the test of a running chat call
#
# WARNING: the CPU check unloads every model first (the chat model too), and any embedder
# request evicts the chat model (--models-max 1), and the chat-cut test
# asks for an embedder while a short generation runs: it can cut the work of other local clients
# on the same machine. Run it only at an agreed time. It never edits models.ini and never restarts
# the router.
#
# Checks: both ids listed; per id one call (dimension 1024, norm 1, batch order, base64,
# /tokenize with the model id in the body); device = none keeps the CPU child off the GPU
# (every model unloaded first through POST /models/unload, the GPU baseline confirmed, then the
# VRAM judged against it by scripts/lib/embed-vram.sh; throughput); the GPU preset loads in the
# shared 8 GiB; cosine of CPU against GPU on eight fixed synthetic sentences; the chat model
# answers again, with its reload time; the chat-cut test. Results in var/check-embed-router/<UTC time>/summary.txt.
# Everything there is written on the host: the directory is read-only in the jail, so a
# jailed process cannot rewrite a past check's summary (user decision D151); the probe prints
# what it finds, the embedders' vectors included.
# The model names (the chat model, the two embedder presets) are not written here: the script
# asks the app for them once, at its start (python -m hugin models --json, in the jail), writes
# them into the summary and hands them to the probe as arguments. If that fails it stops red
# before the first router call.
# Exit 0 green, 1 red. Cosine numbers and times are printed, not judged, except where noted.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
jail="$repo/deploy/devbox/hugin-jail"
# shellcheck source=lib/private-var.sh
source "$here/lib/private-var.sh"
private_var "$repo" || exit 1
out="$repo/var/check-embed-router/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
summary="$out/summary.txt"
fails=0
cut_test=1
[[ "${1:-}" == --no-cut ]] && cut_test=0

say() { echo "$*" | tee -a "$summary"; }
ok() { say "ok    $*"; }
bad() { say "FAIL  $*"; fails=$((fails + 1)); }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
# shellcheck source=lib/embed-vram.sh
. "$here/lib/embed-vram.sh"

cat >"$out/probe.py" <<'PY'
"""Probe run inside hugin-jail: one subcommand, one JSON object on stdout."""

import base64
import json
import math
import struct
import sys
import threading
import time

import httpx

SOCK = "/run/hugin/model/router.sock"
SENTENCES = [
    "Lekarz niezwłocznie powiadamia lekarza drugiego dyżuru o pogorszeniu stanu pacjenta.",
    "Pielęgniarka mierzy ciśnienie tętnicze i saturację co piętnaście minut.",
    "Antybiotyk podaje się w ciągu godziny od rozpoznania wstrząsu septycznego.",
    "Rodzinę pacjenta informuje lekarz prowadzący, nie pielęgniarka dyżurna.",
    "Kto zleca lek w nocy, gdy apteka szpitalna jest zamknięta?",
    "Po jakim czasie należy powtórzyć pomiar mleczanu?",
    "Wynik NEWS2 równy siedem wymaga natychmiastowej oceny lekarskiej.",
    "Dokumentację medyczną przechowuje się dwadzieścia lat od ostatniego wpisu.",
]


def client(read: float = 300.0) -> httpx.Client:
    transport = httpx.HTTPTransport(uds=SOCK)
    return httpx.Client(
        transport=transport, base_url="http://router", timeout=httpx.Timeout(read, connect=5)
    )


def norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm(a) * norm(b))


def embed(c: httpx.Client, model: str, texts: list[str], **extra: object) -> httpx.Response:
    return c.post("/v1/embeddings", json={"model": model, "input": texts, **extra})


def cmd_list() -> dict:
    data = client(10).get("/v1/models").json()["data"]
    return {"models": {m["id"]: m.get("status", {}).get("value") for m in data}}


def cmd_unload() -> dict:
    """Unload every model through the router's own API (POST /models/unload) and wait."""
    c = client(30)

    def present() -> list[str]:
        data = c.get("/v1/models").json()["data"]
        return [m["id"] for m in data if m.get("status", {}).get("value") != "unloaded"]

    was = present()
    codes = {m: c.post("/models/unload", json={"model": m}).status_code for m in was}
    deadline = time.monotonic() + 90
    left = present()
    while left and time.monotonic() < deadline:
        time.sleep(1)
        left = present()
    return {"was_loaded": was, "unload_status": codes, "still_loaded": left}


def cmd_embed(model: str) -> dict:
    c = client()
    t0 = time.monotonic()
    r1 = embed(c, model, [SENTENCES[0]])
    first_s = time.monotonic() - t0
    r1.raise_for_status()
    single = r1.json()["data"][0]["embedding"]
    batch_texts = SENTENCES[::-1]  # reversed: a mix-up of order would show
    t0 = time.monotonic()
    rb = embed(c, model, batch_texts)
    batch_s = time.monotonic() - t0
    rb.raise_for_status()
    data = rb.json()["data"]
    order_ok = [d["index"] for d in data] == list(range(len(batch_texts)))
    vecs = [d["embedding"] for d in data]
    # the batch member for SENTENCES[0] is the last one; it must equal the single call
    same = cos(single, vecs[-1])
    rs = [embed(c, model, [t]).json()["data"][0]["embedding"] for t in batch_texts[:3]]
    singles_match = min(cos(rs[i], vecs[i]) for i in range(3))
    b64 = embed(c, model, [SENTENCES[0]], encoding_format="base64").json()["data"][0]["embedding"]
    raw = base64.b64decode(b64)
    floats = list(struct.unpack(f"<{len(raw) // 4}f", raw))
    tok = c.post("/tokenize", json={"model": model, "content": SENTENCES[0]})
    tokens = tok.json().get("tokens") if tok.status_code == 200 else None
    big = SENTENCES * 4
    t0 = time.monotonic()
    rt = embed(c, model, big)
    big_s = time.monotonic() - t0
    big_tokens = rt.json()["usage"]["prompt_tokens"]
    return {
        "model": model,
        "first_call_s": round(first_s, 2),
        "batch8_s": round(batch_s, 2),
        "dims": sorted({len(v) for v in vecs + [single]}),
        "norm_min": round(min(norm(v) for v in vecs), 6),
        "norm_max": round(max(norm(v) for v in vecs), 6),
        "index_order_ok": order_ok,
        "batch_vs_single_cos": round(same, 6),
        "reorder_vs_single_cos_min": round(singles_match, 6),
        "base64_type": type(b64).__name__,
        "base64_dims": len(floats),
        "base64_vs_list_cos": round(cos(floats, single), 6),
        "tokenize_status": tok.status_code,
        "tokenize_n": None if tokens is None else len(tokens),
        "prompt_tokens_single": r1.json()["usage"]["prompt_tokens"],
        "prompt_tokens_batch8": rb.json()["usage"]["prompt_tokens"],
        "throughput_tok_s": round(big_tokens / big_s, 1),
        "throughput_tokens": big_tokens,
    }


def cmd_vectors(model: str) -> dict:
    """The vectors on stdout: the jail cannot write var/check-embed-router (D151)."""
    r = embed(client(), model, SENTENCES)
    r.raise_for_status()
    return {"model": model, "vectors": [d["embedding"] for d in r.json()["data"]]}


def cmd_cos(path_a: str, path_b: str) -> dict:
    a, b = json.load(open(path_a))["vectors"], json.load(open(path_b))["vectors"]
    cs = [cos(x, y) for x, y in zip(a, b, strict=True)]
    # nearest neighbours of each sentence among the others, per backend: same order?
    def order(vs: list[list[float]], i: int) -> list[int]:
        others = [j for j in range(len(vs)) if j != i]
        return sorted(others, key=lambda j: -cos(vs[i], vs[j]))[:3]
    same_nn = sum(order(a, i) == order(b, i) for i in range(len(a)))
    return {
        "cos_min": round(min(cs), 6),
        "cos_max": round(max(cs), 6),
        "cos_all": [round(x, 6) for x in cs],
        "same_top3_order": f"{same_nn}/{len(a)}",
    }


def chat_once(c: httpx.Client, chat: str, prompt: str, max_tokens: int) -> dict:
    t0 = time.monotonic()
    r = c.post(
        "/v1/chat/completions",
        json={
            "model": chat,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    body = r.json()
    ch = (body.get("choices") or [{}])[0]
    return {
        "status": r.status_code,
        "seconds": round(time.monotonic() - t0, 2),
        "finish": ch.get("finish_reason"),
        "reply": (ch.get("message", {}).get("content") or "")[:60],
    }


def cmd_chat(chat: str) -> dict:
    return chat_once(client(), chat, "Odpowiedz jednym słowem: dzień dobry.", 16)


def cmd_cut(chat: str, embedder: str) -> dict:
    """A streamed chat call; 2 s after its first token an embedder is requested."""
    res: dict = {"chunks": 0, "finish": None, "error": None}
    ev = threading.Event()

    def stream() -> None:
        try:
            with client().stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": chat,
                    "stream": True,
                    "max_tokens": 160,
                    "messages": [{"role": "user", "content": "Policz po polsku od 1 do 60."}],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            ) as r:
                res["status"] = r.status_code
                for line in r.iter_lines():
                    if line.startswith("data: {"):
                        ev.set()
                        res["chunks"] += 1
                        fin = json.loads(line[6:])["choices"][0].get("finish_reason")
                        res["finish"] = fin or res["finish"]
                    res["t_last"] = round(time.monotonic() - t_start, 2)
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"[:200]

    t_start = time.monotonic()
    th = threading.Thread(target=stream)
    th.start()
    if not ev.wait(120):
        return {"error": "chat call never started", **res}
    time.sleep(2)
    chunks_at_request = res["chunks"]
    t0 = time.monotonic()
    emb_err = None
    try:
        r = embed(client(), embedder, [SENTENCES[0]])
        emb_status = r.status_code
    except Exception as e:  # noqa: BLE001
        emb_status, emb_err = None, f"{type(e).__name__}: {e}"[:200]
    emb_s = round(time.monotonic() - t0, 2)
    th.join(120)
    return {
        "chunks_at_embedder_request": chunks_at_request,
        "chat_chunks_total": res["chunks"],
        "chat_finish": res["finish"],
        "chat_error": res["error"],
        "chat_status": res.get("status"),
        "chat_seconds": res.get("t_last"),
        "embedder_status": emb_status,
        "embedder_error": emb_err,
        "embedder_seconds": emb_s,
    }


if __name__ == "__main__":
    name, args = sys.argv[1], sys.argv[2:]
    fn = {
        "list": cmd_list, "unload": cmd_unload, "embed": cmd_embed, "vectors": cmd_vectors,
        "cos": cmd_cos, "chat": cmd_chat, "cut": cmd_cut,
    }[name]
    try:
        print(json.dumps(fn(*args)))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": f"{type(e).__name__}: {e}"[:300]}))
        sys.exit(1)
PY

probe() { "$jail" python "$out/probe.py" "$@" | tee -a "$out/raw.jsonl"; }
# The probe prints the vectors of MODEL and the host writes them to NAME.json: the jail cannot
# write here (var/check-embed-router is a host-side record, read-only in the jail; user
# decision D151). raw.jsonl gets the count, not the vectors.
vectors() {
  "$jail" python "$out/probe.py" vectors "$1" >"$out/$2.json"
  jq -c '{model, saved: (.vectors | length)}' "$out/$2.json" >>"$out/raw.jsonl"
}
field() { jq -r "$1" <<<"$2"; }

say "check-embed-router $(date -u +%FT%TZ)"

# The names come from the app's own configuration, before any router call.
if ! names="$("$jail" python -m hugin models --json)" \
  || ! chat="$(jq -er .chat.served_name <<<"$names")" \
  || ! cpu="$(jq -er .embedder.placements.cpu <<<"$names")" \
  || ! gpu="$(jq -er .embedder.placements.gpu <<<"$names")"; then
  bad "the app's model names could not be read (python -m hugin models --json)"
  say "RED: $fails failed"
  exit 1
fi
say "models: chat $chat, embedder cpu $cpu, gpu $gpu (from python -m hugin models)"
say "VRAM at start: $(vram) MiB"

# 1. both ids listed
j="$(probe list)"
say "$j"
for id in "$cpu" "$gpu" "$chat"; do
  [[ "$(field ".models[\"$id\"] // \"missing\"" "$j")" != missing ]] && ok "listed: $id" \
    || bad "not listed: $id"
done

# 2. CPU preset, measured from a known state. The router holds one model (--models-max 1), so
# a baseline taken while the chat model or the GPU embedder is loaded is not comparable: the
# first CPU request evicts it and the fall hides a rise (D169, and the FX2 tester's holes: a fall
# masking a rise, the CPU embedder counted as "loaded at the start", no bound on an explained
# fall, a silent no-eviction, the 299 MiB edge). So: unload EVERY model through the router's
# API, wait for the GPU to settle, confirm the baseline (nothing loaded, VRAM low), then run
# the CPU probe. Pass only when every reading stays within (-FALL_NOISE, CPU_RISE_MAX) MiB of
# the baseline: with nothing loaded at the start no fall can be explained, so any fall fails.
if j="$(probe unload)"; then
  say "cpu: unloaded through POST /models/unload: $(jq -c '{was_loaded, still_loaded}' <<<"$j")"
  left="$(field '.still_loaded // ["unknown"] | join(",")' "$j")"
else
  bad "cpu: the unload call failed"
  left="the unload call failed"
fi
base="$(settle_vram)" || say "info  cpu: VRAM was still moving after 20 readings"
reason="$(judge_baseline "$base" "$left")" && ok "cpu: $reason" || bad "cpu: $reason"
j="$(probe embed "$cpu")" || bad "cpu probe failed"
v1="$(vram)"
say "cpu: VRAM $base -> $v1 MiB (baseline -> after the probe)"
[[ "$(field .dims[0] "$j")" == 1024 && "$(field '.dims|length' "$j")" == 1 ]] \
  && ok "cpu: dimension 1024" || bad "cpu: dimension"
jq -e '.norm_min > 0.9999 and .norm_max < 1.0001' <<<"$j" >/dev/null \
  && ok "cpu: norm 1" || bad "cpu: norm"
[[ "$(field .index_order_ok "$j")" == true ]] && ok "cpu: batch index order" || bad "cpu: order"
jq -e '.reorder_vs_single_cos_min > 0.999 and .batch_vs_single_cos > 0.999' <<<"$j" >/dev/null \
  && ok "cpu: batch members equal single calls" || bad "cpu: batch vs single"
jq -e '.base64_dims == 1024 and .base64_vs_list_cos > 0.9999' <<<"$j" >/dev/null \
  && ok "cpu: base64 decodes to the same vector" || bad "cpu: base64"
jq -e '.tokenize_status == 200 and .tokenize_n > 0' <<<"$j" >/dev/null \
  && ok "cpu: /tokenize with model in the body" || bad "cpu: /tokenize"
reason="$(judge_cpu_vram "$base" "after the probe=$v1")" \
  && ok "cpu: $reason (device = none keeps it off the GPU)" || bad "cpu: $reason"
jq -e '.throughput_tok_s < 1500' <<<"$j" >/dev/null \
  && ok "cpu: throughput $(field .throughput_tok_s "$j") tok/s (CPU range)" \
  || bad "cpu: throughput $(field .throughput_tok_s "$j") tok/s looks like a GPU"
vectors "$cpu" cpu
reason="$(judge_cpu_vram "$base" "after the vectors call=$(vram)")" \
  && ok "cpu: $reason" || bad "cpu: $reason"

# 3. GPU preset
v0="$(vram)"
j="$(probe embed "$gpu")" || bad "gpu probe failed"
v1="$(vram)"
say "gpu: VRAM $v0 -> $v1 MiB of 8192"
[[ "$(field .dims[0] "$j")" == 1024 ]] && ok "gpu: dimension 1024" || bad "gpu: dimension"
jq -e '.norm_min > 0.9999 and .norm_max < 1.0001' <<<"$j" >/dev/null \
  && ok "gpu: norm 1" || bad "gpu: norm"
[[ "$(field .index_order_ok "$j")" == true ]] && ok "gpu: batch index order" || bad "gpu: order"
jq -e '.reorder_vs_single_cos_min > 0.999 and .batch_vs_single_cos > 0.999' <<<"$j" >/dev/null \
  && ok "gpu: batch members equal single calls" || bad "gpu: batch vs single"
jq -e '.tokenize_status == 200' <<<"$j" >/dev/null && ok "gpu: /tokenize" || bad "gpu: /tokenize"
((v1 > v0)) && ok "gpu: loaded on the GPU (+$((v1 - v0)) MiB)" || bad "gpu: VRAM did not grow"
vectors "$gpu" gpu
say "gpu: VRAM with the vectors call: $(vram) MiB"

# 4. CPU against GPU
j="$(probe cos "$out/cpu.json" "$out/gpu.json")"
say "CPU vs GPU, 8 fixed sentences: $(jq -c . <<<"$j")"
jq -e '.cos_min >= 0.999' <<<"$j" >/dev/null && ok "cpu/gpu cosine min >= 0.999" \
  || bad "cpu/gpu cosine min below 0.999"

# 5. chat model comes back
j="$(probe chat "$chat")" || bad "chat call failed"
[[ "$(field .status "$j")" == 200 ]] && ok "chat answers again, reload $(field .seconds "$j") s" \
  || bad "chat after the embedders"
say "VRAM with the chat model: $(vram) MiB"

# 6. is a running chat call cut when an embedder is asked for?
if ((cut_test)); then
  j="$(probe cut "$chat" "$cpu")" || bad "chat-cut probe failed"
  say "chat-cut: $(jq -c . <<<"$j")"
  if jq -e '.chat_finish != null and .chat_error == null' <<<"$j" >/dev/null; then
    say "info  chat-cut: the running generation finished ($(field .chat_finish "$j")); " \
      "embedder waited $(field .embedder_seconds "$j") s"
  else
    say "info  chat-cut: the running generation did NOT finish cleanly (cut) - see line above"
  fi
  # the cut test ends with the embedder loaded: bring the chat model back
  j="$(probe chat "$chat")" || bad "chat call failed after the cut test"
  [[ "$(field .status "$j")" == 200 ]] && ok "chat back after cut test: $(field .seconds "$j") s" \
    || bad "chat after the cut test"
fi

j="$(probe list)"
say "final: $(jq -c .models <<<"$j")"
say "VRAM at end: $(vram) MiB; results in $out"
((fails == 0)) && { say "GREEN"; exit 0; }
say "RED: $fails failed"
exit 1
