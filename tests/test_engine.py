"""Engine tests: chunked equality, batching cap, interleaving, cancellation."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from app.model import FixedEmbeddingModel
from app.scheduler import EngineConfig, InferenceEngine

LONG_TICKET = (
    "3号循环水泵出口压力波动，压力表指针在0.32至0.55MPa之间摆动，"
    "怀疑出口阀门卡涩。值班人员到场检查发现泵体振动约0.9mm/s，"
    "轴承温度75摄氏度，已停机挂牌并联系检修班处理。"
) * 12

SHORT_TICKET = "2号冷却风机电机温度过高报警，已停机检查。"


def make_engine(**overrides) -> InferenceEngine:
    config = EngineConfig(
        batch_token_limit=overrides.pop("batch_token_limit", 256),
        chunk_tokens=overrides.pop("chunk_tokens", 32),
        max_batch_size=overrides.pop("max_batch_size", 16),
        delay_ms=overrides.pop("delay_ms", 0),
        embedding_dim=overrides.pop("embedding_dim", 32),
        batch_history=overrides.pop("batch_history", 50),
    )
    return InferenceEngine(model=FixedEmbeddingModel(config.embedding_dim), config=config)


def run_with_engine(engine: InferenceEngine, coro_fn):
    async def main():
        await engine.start()
        try:
            return await coro_fn()
        finally:
            await engine.stop()

    return asyncio.run(main())


# ---------------------------------------------------------------------------
# chunked inference must equal one-shot full-text inference
# ---------------------------------------------------------------------------
def test_chunked_vector_equals_full_text_mean():
    engine = make_engine(chunk_tokens=17, batch_token_limit=200)

    async def scenario():
        job = await engine.submit(LONG_TICKET)
        assert await engine.wait_for_idle(timeout=5.0)
        detail = await engine.job_snapshot(job["id"])
        return detail

    detail = run_with_engine(engine, scenario)

    model = engine.model
    ids = model.encode(LONG_TICKET).ids
    reference = model.mean_vector(ids)
    reference = reference / np.linalg.norm(reference)

    assert detail["status"] == "completed"
    assert detail["chunk_count"] > 1
    assert detail["done_chunks"] == detail["chunk_count"]
    assert detail["vector_norm"] == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(detail["vector"], reference, rtol=1e-10, atol=1e-12)


def test_tokens_split_exactly_and_no_tokens_lost():
    model = FixedEmbeddingModel(8)
    ids = model.encode(LONG_TICKET).ids
    chunks = model.chunk(ids, 32)
    assert [len(c) for c in chunks[:-1]] == [32] * (len(chunks) - 1)
    assert sum(len(c) for c in chunks) == len(ids)
    assert [t for c in chunks for t in c] == ids


# ---------------------------------------------------------------------------
# padded positions per batch never exceed the configured cap
# ---------------------------------------------------------------------------
def test_batch_padded_positions_never_exceed_limit():
    limit, chunk = 128, 24
    engine = make_engine(batch_token_limit=limit, chunk_tokens=chunk)

    async def scenario():
        texts = [LONG_TICKET, SHORT_TICKET, SHORT_TICKET * 3, LONG_TICKET[:200]]
        await engine.submit_many(texts)
        assert await engine.wait_for_idle(timeout=5.0)
        snap = await engine.snapshot()
        return snap

    snap = run_with_engine(engine, scenario)
    assert snap["batches"], "expected batches"
    for batch in snap["batches"]:
        assert batch["padded_positions"] <= limit
        assert batch["padded_positions"] == len(batch["tasks"]) * max(
            task["token_count"] for task in batch["tasks"]
        )
        assert batch["valid_tokens"] <= batch["padded_positions"]


def test_padding_is_counted_for_mixed_chunk_widths():
    # 40-token and 7-token documents force a narrow final chunk alongside a
    # full-width chunk; the batch must pad the narrow row rather than exceed.
    engine = make_engine(batch_token_limit=64, chunk_tokens=24, max_batch_size=8)

    async def scenario():
        text_a = "泵" * 40
        text_b = "阀" * 7
        jobs = await engine.submit_many([text_a, text_b])
        assert await engine.wait_for_idle(timeout=5.0)
        return await engine.snapshot(), jobs

    snap, jobs = run_with_engine(engine, scenario)
    for batch in snap["batches"]:
        assert batch["padded_positions"] <= 64
    statuses = {job["id"]: job for job in snap["jobs"]}
    assert all(statuses[job["id"]]["status"] == "completed" for job in jobs)


# ---------------------------------------------------------------------------
# different tickets share one forward pass
# ---------------------------------------------------------------------------
def test_different_tickets_share_a_batch():
    engine = make_engine(batch_token_limit=512, chunk_tokens=64)

    async def scenario():
        await engine.submit_many([LONG_TICKET, SHORT_TICKET])
        assert await engine.wait_for_idle(timeout=5.0)
        return await engine.snapshot()

    snap = run_with_engine(engine, scenario)
    assert snap["stats"]["batches_shared"] >= 1
    assert any(batch["distinct_jobs"] >= 2 for batch in snap["batches"])


# ---------------------------------------------------------------------------
# a short ticket submitted mid-way can finish before the long one
# ---------------------------------------------------------------------------
def test_short_ticket_completes_while_long_ticket_runs():
    engine = make_engine(
        batch_token_limit=256, chunk_tokens=16, max_batch_size=16, delay_ms=120
    )

    async def scenario():
        long_job = await engine.submit(LONG_TICKET)
        # Wait until the long ticket is actually in flight, then insert a
        # short ticket.  It should finish in an earlier batch than the long
        # ticket's final chunk.
        assert await engine.wait_for_batch_started(timeout=5.0)
        short_job = await engine.submit(SHORT_TICKET)
        assert await engine.wait_for_idle(timeout=20.0)
        long_detail = await engine.job_snapshot(long_job["id"])
        short_detail = await engine.job_snapshot(short_job["id"])
        snap = await engine.snapshot()
        return long_detail, short_detail, snap

    long_detail, short_detail, snap = run_with_engine(engine, scenario)
    assert short_detail["status"] == "completed"
    assert long_detail["status"] == "completed"
    assert short_detail["completed_at"] < long_detail["completed_at"]

    short_batch = next(
        b for b in snap["batches"] if short_detail["id"] in b["completed_jobs"]
    )
    long_final_batch = max(
        (b for b in snap["batches"] if long_detail["id"] in b["completed_jobs"]),
        key=lambda b: b["number"],
    )
    assert short_batch["number"] < long_final_batch["number"]
    assert long_final_batch["distinct_jobs"] >= 1


# ---------------------------------------------------------------------------
# cancellation semantics
# ---------------------------------------------------------------------------
def test_cancel_in_flight_discards_vector_but_siblings_complete():
    engine = make_engine(
        batch_token_limit=512, chunk_tokens=16, max_batch_size=16, delay_ms=150
    )

    async def scenario():
        long_job = await engine.submit(LONG_TICKET)
        sibling = await engine.submit(SHORT_TICKET)
        assert await engine.wait_for_batch_started(timeout=5.0)
        # The long ticket and the sibling are inside the same forward pass.
        snap_before = await engine.snapshot()
        in_flight = snap_before["batches"][0]
        assert long_job["id"] in {t["job_id"] for t in in_flight["tasks"]}
        assert sibling["id"] in {t["job_id"] for t in in_flight["tasks"]}

        accepted, _, _ = await engine.cancel(long_job["id"])
        assert accepted
        assert await engine.wait_for_idle(timeout=20.0)
        return (
            await engine.job_snapshot(long_job["id"]),
            await engine.job_snapshot(sibling["id"]),
            await engine.snapshot(),
        )

    long_detail, sibling_detail, snap = run_with_engine(engine, scenario)
    assert long_detail["status"] == "cancelled"
    assert long_detail["vector"] is None
    assert long_detail["has_vector"] is False
    # The in-flight chunks of the cancelled ticket must be discarded, not
    # accumulated into a partial vector.
    assert long_detail["done_chunks"] < long_detail["chunk_count"]
    assert sibling_detail["status"] == "completed"
    assert sibling_detail["vector"] is not None
    assert snap["stats"]["discarded_chunks_total"] >= 1

    first_batch = snap["batches"][-1]  # oldest batch retained
    assert first_batch["cancelled_jobs"] and long_detail["id"] in first_batch["cancelled_jobs"]


def test_cancel_queued_ticket_drops_all_pending_chunks():
    engine = make_engine(
        batch_token_limit=64, chunk_tokens=16, max_batch_size=4, delay_ms=150
    )

    async def scenario():
        long_job = await engine.submit(LONG_TICKET)
        assert await engine.wait_for_batch_started(timeout=5.0)
        # Many chunks are still queued; cancellation must remove them.
        pending_before = await engine.pending_count()
        assert pending_before > 0
        accepted, _, view = await engine.cancel(long_job["id"])
        assert accepted
        assert view["status"] == "cancelled"
        pending_after = await engine.pending_count()
        assert pending_after == 0
        assert await engine.wait_for_idle(timeout=10.0)
        detail = await engine.job_snapshot(long_job["id"])
        # A short ticket submitted afterwards still works.
        short_job = await engine.submit(SHORT_TICKET)
        assert await engine.wait_for_idle(timeout=10.0)
        short_detail = await engine.job_snapshot(short_job["id"])
        return detail, short_detail, pending_before, pending_after

    detail, short_detail, pending_before, pending_after = run_with_engine(
        engine, scenario
    )
    assert detail["vector"] is None
    assert detail["status"] == "cancelled"
    assert short_detail["status"] == "completed"
    assert short_detail["vector"] is not None
    assert pending_after < pending_before


def test_cancel_completed_job_rejected():
    engine = make_engine(chunk_tokens=32, batch_token_limit=256)

    async def scenario():
        job = await engine.submit(SHORT_TICKET)
        assert await engine.wait_for_idle(timeout=5.0)
        return await engine.cancel(job["id"])

    accepted, reason, view = run_with_engine(engine, scenario)
    assert not accepted
    assert "completed" in reason
    assert view["status"] == "completed"
    assert view["has_vector"] is True


def test_cancelled_job_never_reports_vector_even_after_late_chunks():
    engine = make_engine(
        batch_token_limit=128, chunk_tokens=16, max_batch_size=8, delay_ms=100
    )

    async def scenario():
        long_job = await engine.submit(LONG_TICKET)
        assert await engine.wait_for_batch_started(timeout=5.0)
        await engine.cancel(long_job["id"])
        assert await engine.wait_for_idle(timeout=20.0)
        first = await engine.job_snapshot(long_job["id"])
        # Give the worker extra ticks; status/vector must not change.
        await asyncio.sleep(0.3)
        second = await engine.job_snapshot(long_job["id"])
        return first, second

    first, second = run_with_engine(engine, scenario)
    assert first["status"] == second["status"] == "cancelled"
    assert first["vector"] is None and second["vector"] is None
    assert first["done_chunks"] == second["done_chunks"]


# ---------------------------------------------------------------------------
# model determinism and normalisation
# ---------------------------------------------------------------------------
def test_model_is_deterministic_across_instances():
    a = FixedEmbeddingModel(16)
    b = FixedEmbeddingModel(16)
    np.testing.assert_array_equal(a.embeddings, b.embeddings)
    assert a.encode("轴承温度异常") == b.encode("轴承温度异常")


def test_empty_token_text_rejected():
    engine = make_engine()

    async def scenario():
        with pytest.raises(ValueError):
            await engine.submit("，。！  \n")
        return True

    assert run_with_engine(engine, scenario)
