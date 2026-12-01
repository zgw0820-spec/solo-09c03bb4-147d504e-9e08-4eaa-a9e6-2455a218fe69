"""Edge-case and invariant tests for the scheduler."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from app.model import FixedEmbeddingModel
from app.scheduler import EngineConfig, InferenceEngine

LONG_TEXT = "泵电机轴承温度过高已停机检查" * 40
MID_TEXT = "冷却风机振动超标，紧固地脚螺栓后复测。" * 6
SHORT_TEXT = "2号泵温度高。"


def make_engine(**overrides) -> InferenceEngine:
    config = EngineConfig(
        batch_token_limit=overrides.pop("batch_token_limit", 96),
        chunk_tokens=overrides.pop("chunk_tokens", 8),
        max_batch_size=overrides.pop("max_batch_size", 8),
        delay_ms=overrides.pop("delay_ms", 0),
        embedding_dim=overrides.pop("embedding_dim", 16),
        batch_history=overrides.pop("batch_history", 100),
        chunk_window=overrides.pop("chunk_window", None),
    )
    return InferenceEngine(model=FixedEmbeddingModel(config.embedding_dim), config=config)


def run(engine, coro_fn):
    async def main():
        await engine.start()
        try:
            return await coro_fn()
        finally:
            await engine.stop()

    return asyncio.run(main())


def test_config_rejects_chunk_larger_than_batch():
    with pytest.raises(ValueError):
        EngineConfig(batch_token_limit=32, chunk_tokens=64)
    with pytest.raises(ValueError):
        EngineConfig(batch_token_limit=0)
    with pytest.raises(ValueError):
        EngineConfig(chunk_window=0)


def test_window_persists_until_job_finishes():
    engine = make_engine(chunk_window=3, batch_token_limit=96, chunk_tokens=8)

    async def scenario():
        job = await engine.submit(LONG_TEXT)
        # Outstanding chunks must never exceed the configured window.
        max_outstanding = 0
        for _ in range(200):
            async with engine._lock:
                j = engine._jobs[job["id"]]
                max_outstanding = max(max_outstanding, j.outstanding_chunks)
                if j.status == "completed":
                    break
            await asyncio.sleep(0.005)
        assert await engine.wait_for_idle(timeout=10.0)
        return await engine.job_snapshot(job["id"]), max_outstanding

    detail, max_outstanding = run(engine, scenario)
    assert detail["status"] == "completed"
    assert max_outstanding <= 3


def test_many_tickets_all_complete_and_share_batches():
    engine = make_engine(batch_token_limit=128, chunk_tokens=16)

    async def scenario():
        texts = [LONG_TEXT, MID_TEXT, SHORT_TEXT, MID_TEXT, LONG_TEXT[:60], SHORT_TEXT]
        jobs = await engine.submit_many(texts)
        assert await engine.wait_for_idle(timeout=15.0)
        snap = await engine.snapshot()
        details = [await engine.job_snapshot(job["id"]) for job in jobs]
        return snap, details

    snap, details = run(engine, scenario)
    assert all(d["status"] == "completed" for d in details)
    assert all(abs(d["vector_norm"] - 1.0) < 1e-9 for d in details)
    assert snap["stats"]["batches_shared"] >= 1
    for batch in snap["batches"]:
        assert batch["padded_positions"] <= 128


def test_chunk_equals_reference_for_varied_lengths():
    engine = make_engine(batch_token_limit=100, chunk_tokens=7)

    async def scenario():
        jobs = await engine.submit_many([LONG_TEXT, MID_TEXT, SHORT_TEXT])
        assert await engine.wait_for_idle(timeout=10.0)
        return [await engine.job_snapshot(job["id"]) for job in jobs]

    details = run(engine, scenario)
    model = FixedEmbeddingModel(16)
    for detail, text in zip(details, [LONG_TEXT, MID_TEXT, SHORT_TEXT]):
        ids = model.encode(text).ids
        ref = model.mean_vector(ids)
        ref = ref / np.linalg.norm(ref)
        np.testing.assert_allclose(detail["vector"], ref, rtol=1e-10, atol=1e-12)


def test_cancel_before_worker_runs_leaves_no_work():
    engine = make_engine()

    async def scenario():
        await engine.start()
        job = await engine.submit(LONG_TEXT)
        # Cancel synchronously before yielding to the worker.
        accepted, _, _ = await engine.cancel(job["id"])
        assert accepted
        assert await engine.pending_count() == 0
        assert await engine.wait_for_idle(timeout=5.0)
        return await engine.job_snapshot(job["id"]), await engine.snapshot()

    detail, snap = run(engine, scenario)
    assert detail["status"] == "cancelled"
    assert detail["vector"] is None
    assert detail["done_chunks"] == 0
    assert snap["stats"]["jobs_active"] == 0


def test_cancelling_one_of_two_shares_batch_partner_completes():
    engine = make_engine(
        batch_token_limit=192, chunk_tokens=16, max_batch_size=12, delay_ms=100
    )

    async def scenario():
        a = await engine.submit(LONG_TEXT)
        b = await engine.submit(MID_TEXT)
        assert await engine.wait_for_batch_started(timeout=5.0)
        snap = await engine.snapshot()
        # Both tickets present in the in-flight batch.
        current = snap["batches"][0]
        job_ids = {task["job_id"] for task in current["tasks"]}
        assert {a["id"], b["id"]} <= job_ids
        await engine.cancel(b["id"])
        assert await engine.wait_for_idle(timeout=10.0)
        return (
            await engine.job_snapshot(a["id"]),
            await engine.job_snapshot(b["id"]),
            await engine.snapshot(),
        )

    a, b, snap = run(engine, scenario)
    assert a["status"] == "completed" and a["vector"] is not None
    assert b["status"] == "cancelled" and b["vector"] is None
    assert snap["stats"]["discarded_chunks_total"] >= 1


def test_stats_and_batch_history_are_bounded():
    engine = make_engine(batch_history=3, batch_token_limit=64, chunk_tokens=16)

    async def scenario():
        await engine.submit_many([LONG_TEXT, MID_TEXT])
        assert await engine.wait_for_idle(timeout=10.0)
        return await engine.snapshot()

    snap = run(engine, scenario)
    assert snap["stats"]["batches_retained"] <= 3
    assert snap["stats"]["batches_total"] > snap["stats"]["batches_retained"]
    assert len(snap["batches"]) <= 3
    # Totals still count every batch, not only the retained window.
    assert snap["stats"]["padded_positions_total"] >= sum(
        b["padded_positions"] for b in snap["batches"]
    )


def test_delay_update_takes_effect():
    engine = make_engine(delay_ms=0)

    async def scenario():
        await engine.update_delay(10)
        assert (await engine.config_view())["delay_ms"] == 10
        job = await engine.submit(SHORT_TEXT)
        assert await engine.wait_for_idle(timeout=5.0)
        return await engine.job_snapshot(job["id"])

    detail = run(engine, scenario)
    assert detail["status"] == "completed"


def test_progress_monotonic_and_chunk_index_unique_per_batch():
    engine = make_engine(batch_token_limit=128, chunk_tokens=8)

    async def scenario():
        await engine.submit(LONG_TEXT)
        assert await engine.wait_for_idle(timeout=10.0)
        return await engine.snapshot()

    snap = run(engine, scenario)
    for batch in snap["batches"]:
        keys = [(t["job_id"], t["chunk_index"]) for t in batch["tasks"]]
        assert len(keys) == len(set(keys))
    detail = snap["jobs"][0]
    assert detail["done_chunks"] == detail["chunk_count"]
    assert detail["progress"] == 1.0


def test_idle_not_reported_while_cancelled_batch_is_in_flight():
    engine = make_engine(
        batch_token_limit=96, chunk_tokens=8, max_batch_size=8, delay_ms=150
    )

    async def scenario():
        job = await engine.submit(LONG_TEXT)
        assert await engine.wait_for_batch_started(timeout=5.0)
        await engine.cancel(job["id"])
        # All queued work is dropped, but one forward pass is still running;
        # the engine must not look idle yet.
        assert engine._is_idle_locked() is False
        assert await engine.wait_for_idle(timeout=10.0)
        return await engine.snapshot()

    snap = run(engine, scenario)
    assert snap["stats"]["jobs_active"] == 0
    assert snap["stats"]["discarded_chunks_total"] >= 1


def test_repeated_cancel_is_idempotent():
    engine = make_engine(delay_ms=80, batch_token_limit=96, chunk_tokens=8)

    async def scenario():
        job = await engine.submit(LONG_TEXT)
        assert await engine.wait_for_batch_started(timeout=5.0)
        first = await engine.cancel(job["id"])
        second = await engine.cancel(job["id"])
        assert await engine.wait_for_idle(timeout=10.0)
        return first, second, await engine.job_snapshot(job["id"])

    first, second, detail = run(engine, scenario)
    assert first[0] is True
    assert second[0] is False and "already cancelled" in second[1]
    assert detail["status"] == "cancelled"
    assert detail["vector"] is None
