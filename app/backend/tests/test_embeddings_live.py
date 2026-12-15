"""Retrieval step 4 on the live model router: one embedding per placement, a count with the
embedder's own tokenizer, the server's refusal of a text too long for one batch, and the
chunk counts of the four index variants with the real token counter (design note
``tech/retrieval-v1.md`` sections 3.2, 4.2 and 6, and section 8 "Real model, on demand").

Every test asks the router for the embedder, which unloads the chat model; the next chat
call loads it back (about 6 s). So they run only on request, through the real startup, with
the records in a temporary call log; in the app's network jail (the command in
``app/backend/README.md``):

    HUGIN_ALLOW_EVICT=1 <jail> pytest -m integration -s tests/test_embeddings_live.py

The texts are the fixed Polish pangram, synthetic procedure text and invented sentences: no
case text. Numbers are printed (``-s``) for the step log.
"""

import math
import os
import time
from contextlib import aclosing
from datetime import date

import pytest

from hugin import __main__ as cli
from hugin.calllog import JsonlCallLog
from hugin.core.config import REPO_ROOT
from hugin.core.startup import startup
from hugin.provider import EmbeddingError, Placement, open_embedder
from hugin.retrieval import RouterTokenCounter, clause_chunks, fixed_chunks, load_procedures

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("HUGIN_ALLOW_EVICT") != "1",
        reason="unloads the chat model on the shared router: set HUGIN_ALLOW_EVICT=1",
    ),
]

PROCEDURES = REPO_ROOT / "testdata" / "procedures"
SENTENCES = [
    "Lekarz dyżurny ocenia pacjenta po zgłoszeniu pielęgniarki.",
    "Wynik badania laboratoryjnego trafia do karty w ciągu godziny.",
    "Pompa infuzyjna jest sprawdzana przed każdym podłączeniem leku.",
]


@pytest.fixture(autouse=True)
def calllog_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HUGIN_CALLLOG_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def settings(egress_hook):
    return startup()


def logged_calls(directory):
    log = JsonlCallLog(directory)
    return [
        call
        for path in sorted(directory.glob("*.jsonl"))
        for call in log.read(date.fromisoformat(path.stem))
    ]


def norm(vector):
    return math.sqrt(math.fsum(value * value for value in vector))


def cosine(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / (norm(a) * norm(b))


@pytest.mark.parametrize("placement", ["cpu", "gpu"])
async def test_one_embedding_per_placement(settings, calllog_dir, placement: Placement):
    async with aclosing(open_embedder(settings, placement=placement)) as provider:
        cold = await provider.embed([cli.PING_TEXT], "passage")
        warm = await provider.embed(SENTENCES, "query")
        count = await provider.count_tokens(cli.PING_TEXT)
    calls = logged_calls(calllog_dir)
    print(
        f"\n{placement}: dims {cold.dimensions}, norm {norm(cold.vectors[0]):.6f}, "
        f"cold {cold.latency_ms} ms ({cold.prompt_tokens} prompt tokens), "
        f"warm {warm.latency_ms} ms for {len(SENTENCES)} queries "
        f"({warm.prompt_tokens} prompt tokens), pangram {count.tokens} tokens, "
        f"calls {[(c.request.operation, c.outcome.status, c.outcome.latency_ms) for c in calls]}"
    )
    assert cold.dimensions == warm.dimensions == provider.dimensions == 1024
    assert all(abs(norm(vector) - 1) < 1e-3 for vector in (*cold.vectors, *warm.vectors))
    assert len(warm.vectors) == len(SENTENCES)
    assert warm.prefix == provider.prefix("query") != ""
    assert count.tokens > 0
    assert [call.call_id for call in calls] == [*cold.call_ids, *warm.call_ids, count.call_id]
    assert [call.request.operation for call in calls] == ["chat", "chat", "tokenize"]
    assert {call.request.adapter for call in calls} == {"openai_compat_embeddings"}
    assert {call.outcome.status for call in calls} == {"ok"}


async def test_the_placements_agree_on_the_same_text(settings):
    """The same file on two presets: one compatibility hash and nearly equal vectors (W4
    measured cosine 0.99932 at the least on eight sentences)."""
    vectors = {}
    for placement in ("cpu", "gpu"):
        async with aclosing(open_embedder(settings, placement=placement)) as provider:
            result = await provider.embed(SENTENCES, "passage")
        vectors[placement] = result
    assert vectors["cpu"].compat_hash == vectors["gpu"].compat_hash
    cosines = [
        cosine(a, b) for a, b in zip(vectors["cpu"].vectors, vectors["gpu"].vectors, strict=True)
    ]
    print(f"\ncpu against gpu: cosine {', '.join(f'{c:.6f}' for c in cosines)}")
    assert min(cosines) > 0.99


async def test_a_text_too_long_for_one_batch_is_refused_not_cut(settings, calllog_dir):
    long_text = " ".join(SENTENCES * 120)
    async with aclosing(open_embedder(settings, placement=settings.embed_query_placement)) as p:
        tokens = (await p.count_tokens(long_text)).tokens
        with pytest.raises(EmbeddingError) as caught:
            await p.embed([long_text], "passage")
    call = logged_calls(calllog_dir)[-1]
    print(
        f"\n{tokens} tokens: {caught.value.kind}, HTTP {caught.value.status}, "
        f"call log {call.outcome.status}"
    )
    assert caught.value.kind == "input_too_long"
    assert call.outcome.status == "http_status"


def test_chunk_counts_of_the_four_variants_with_the_real_counter(settings):
    """The real counter runs its calls on an event loop of its own, so this test is
    synchronous. Counts on the build placement, the one an index build embeds on."""
    procedures = load_procedures(PROCEDURES)
    counter = RouterTokenCounter(
        lambda: open_embedder(settings, placement=settings.embed_build_placement)
    )
    started = time.perf_counter()
    variants = {
        "clause, title and section": [
            chunk for p in procedures for chunk in clause_chunks(p, counter)
        ],
        "clause, bare": [
            chunk for p in procedures for chunk in clause_chunks(p, counter, context="none")
        ],
        "fixed 64/16": [
            chunk for p in procedures for chunk in fixed_chunks(p, counter, size=64, overlap=16)
        ],
        "fixed 128/32": [
            chunk for p in procedures for chunk in fixed_chunks(p, counter, size=128, overlap=32)
        ],
    }
    seconds = time.perf_counter() - started
    lines = [
        f"{name}: {len(chunks)} chunks, tokens max {max(c.n_tokens for c in chunks)}, "
        f"total {sum(c.n_tokens for c in chunks)}"
        for name, chunks in variants.items()
    ]
    print(f"\n{len(counter.call_ids)} count calls in {seconds:.1f} s\n" + "\n".join(lines))
    assert len(variants["clause, title and section"]) == len(variants["clause, bare"]) == 125
    assert all(c.n_tokens <= 511 for chunks in variants.values() for c in chunks)
    assert len(variants["fixed 64/16"]) > len(variants["fixed 128/32"])
    assert len(counter.call_ids) == len(set(counter.call_ids))
