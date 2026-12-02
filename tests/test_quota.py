"""Crew-quota tests: metering, blocking, top-up resume, cancellation billing."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from app.model import FixedEmbeddingModel
from app.scheduler import EngineConfig, InferenceEngine

LONG_TEXT = "泵" * 96  # 96 tokens -> 6 chunks of 16
SHORT_TEXT = "2号泵温度高。"
NARROW_TEXT = "2号泵温度高，已处理。"  # 7 tokens


def make_engine(**overrides) -> InferenceEngine:
    config = EngineConfig(
        batch_token_limit=overrides.pop("batch_token_limit", 32),
        chunk_tokens=overrides.pop("chunk_tokens", 16),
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


def test_new_crew_starts_at_zero_and_ticket_blocks():
    engine = make_engine()

    async def scenario():
        job = await engine.submit(LONG_TEXT, crew_id="C1")
        # No quota: nothing can run, but the engine reports stalled work.
        assert await engine.wait_for_idle(timeout=0.3) is False
        return (
            await engine.job_snapshot(job["id"]),
            await engine.crew_balance("C1"),
            await engine.snapshot(),
        )

    detail, crew, snap = run(engine, scenario)
    assert detail["status"] == "blocked"
    assert detail["done_chunks"] == 0
    assert detail["chunk_count"] == 6
    assert detail["vector"] is None
    assert crew["balance"] == 0 and crew["debited"] == 0
    assert snap["stats"]["batches_total"] == 0
    assert snap["stats"]["jobs_blocked"] == 1


def test_top_up_resumes_and_keeps_progress_and_id():
    engine = make_engine()

    async def scenario():
        job = await engine.submit(LONG_TEXT, crew_id="C1")
        assert await engine.wait_for_idle(timeout=0.3) is False
        blocked_before = await engine.job_snapshot(job["id"])

        # Exactly one batch's worth: 2 rows x 16 padded positions.
        await engine.top_up("C1", 32)
        assert await engine.wait_for_idle(timeout=0.3) is False
        blocked_mid = await engine.job_snapshot(job["id"])

        await engine.top_up("C1", 64)
        assert await engine.wait_for_idle(timeout=5.0) is True
        final = await engine.job_snapshot(job["id"])
        crew = await engine.crew_balance("C1")
        snap = await engine.snapshot()
        return blocked_before, blocked_mid, final, crew, snap

    before, mid, final, crew, snap = run(engine, scenario)

    assert before["status"] == mid["status"] == "blocked"
    assert before["id"] == mid["id"] == final["id"]
    assert mid["done_chunks"] == 2, "progress made before a top-up must be kept"
    assert mid["progress"] == pytest.approx(2 / 6, abs=1e-4)
    assert final["status"] == "completed"
    assert final["done_chunks"] == 6
    assert final["vector"] is not None

    # Resume must reuse accumulated chunk sums, not recompute anything.
    model = FixedEmbeddingModel(16)
    ids = model.encode(LONG_TEXT).ids
    reference = model.mean_vector(ids)
    reference = reference / np.linalg.norm(reference)
    np.testing.assert_allclose(final["vector"], reference, rtol=1e-10, atol=1e-12)

    # 32 + 64 topped up, 96 charged (6 rows x width 16).
    assert crew["debited"] == 96
    assert crew["balance"] == 0
    assert final["charged_positions"] == 96
    for batch in snap["batches"]:
        assert batch["padded_positions"] <= 32


def test_charge_is_padded_width_per_crew_row():
    # A 16-token chunk and a 7-token chunk share a batch padded to 2 x 16.
    # Both crews pay the padded width (16), not their own valid tokens.
    engine = make_engine(batch_token_limit=32, chunk_tokens=16)

    async def scenario():
        await engine.top_up("WIDE", 100)
        await engine.top_up("NARROW", 100)
        wide = await engine.submit("泵" * 16, crew_id="WIDE")
        narrow = await engine.submit("阀" * 7, crew_id="NARROW")
        assert await engine.wait_for_idle(timeout=5.0)
        snap = await engine.snapshot()
        return (
            snap,
            await engine.job_snapshot(wide["id"]),
            await engine.job_snapshot(narrow["id"]),
            await engine.crew_balance("WIDE"),
            await engine.crew_balance("NARROW"),
        )

    snap, wide, narrow, wide_crew, narrow_crew = run(engine, scenario)
    assert wide["status"] == narrow["status"] == "completed"

    shared = next(b for b in snap["batches"] if b["distinct_jobs"] == 2)
    assert shared["padded_positions"] == 32
    assert shared["valid_tokens"] == 23
    charges = {c["crew_id"]: c["charged"] for c in shared["crew_charges"]}
    assert charges == {"WIDE": 16, "NARROW": 16}

    assert wide_crew["debited"] == 16 and wide_crew["balance"] == 84
    assert narrow_crew["debited"] == 16 and narrow_crew["balance"] == 84
    # Per-ticket accounting matches the padded width, not valid tokens.
    assert wide["charged_positions"] == 16
    assert narrow["charged_positions"] == 16


def test_broke_crew_does_not_hold_back_funded_crew():
    engine = make_engine(batch_token_limit=32, chunk_tokens=16)

    async def scenario():
        await engine.top_up("POOR", 16)
        await engine.top_up("RICH", 100)
        poor = await engine.submit(LONG_TEXT, crew_id="POOR")
        rich = await engine.submit(SHORT_TEXT, crew_id="RICH")
        # RICH finishes; POOR is stalled after its first charged chunk.
        for _ in range(200):
            rich_detail = await engine.job_snapshot(rich["id"])
            if rich_detail["status"] == "completed":
                break
            await asyncio.sleep(0.01)
        return (
            rich_detail,
            await engine.job_snapshot(poor["id"]),
            await engine.crew_balance("POOR"),
        )

    rich, poor, poor_crew = run(engine, scenario)
    assert rich["status"] == "completed" and rich["vector"] is not None
    assert poor["status"] == "blocked"
    assert poor["done_chunks"] == 1
    assert poor_crew["debited"] == 16 and poor_crew["balance"] == 0


def test_cancel_before_any_batch_is_not_charged():
    engine = make_engine()

    async def scenario():
        await engine.top_up("C1", 50)
        await engine.start()
        job = await engine.submit(LONG_TEXT, crew_id="C1")
        # Cancel synchronously before the worker can assemble a batch.
        accepted, _, view = await engine.cancel(job["id"])
        assert accepted
        assert await engine.wait_for_idle(timeout=2.0)
        return (
            view,
            await engine.job_snapshot(job["id"]),
            await engine.crew_balance("C1"),
            await engine.snapshot(),
        )

    view, detail, crew, snap = run(engine, scenario)
    assert detail["status"] == "cancelled"
    assert view["charged_positions"] == 0
    assert crew["balance"] == 50 and crew["debited"] == 0
    assert snap["stats"]["charged_positions_total"] == 0


def test_cancel_queued_chunks_are_free_but_started_batch_still_billed():
    engine = make_engine(batch_token_limit=32, chunk_tokens=16, delay_ms=150)

    async def scenario():
        await engine.top_up("C1", 32)
        job = await engine.submit(LONG_TEXT, crew_id="C1")
        assert await engine.wait_for_batch_started(timeout=5.0)
        # First batch (2 rows) is in flight and already debited; the rest are
        # queued behind it.
        assert await engine.pending_count() > 0
        accepted, _, view = await engine.cancel(job["id"])
        assert accepted
        assert await engine.wait_for_idle(timeout=10.0)
        return (
            view,
            await engine.job_snapshot(job["id"]),
            await engine.crew_balance("C1"),
            await engine.snapshot(),
        )

    view, detail, crew, snap = run(engine, scenario)
    assert detail["status"] == "cancelled"
    assert detail["vector"] is None
    assert view["charged_positions"] == 32
    assert detail["charged_positions"] == 32
    # Queued chunks were dropped without additional charge.
    assert crew["debited"] == 32
    assert crew["balance"] == 0
    assert snap["stats"]["discarded_chunks_total"] >= 1


def test_cancel_blocked_ticket_is_allowed_and_uncharged():
    engine = make_engine()

    async def scenario():
        job = await engine.submit(LONG_TEXT, crew_id="C1")
        assert await engine.wait_for_idle(timeout=0.3) is False
        accepted, _, view = await engine.cancel(job["id"])
        assert accepted
        return view, await engine.snapshot()

    view, snap = run(engine, scenario)
    assert view["status"] == "cancelled"
    assert view["charged_positions"] == 0
    assert snap["stats"]["jobs_blocked"] == 0
    assert snap["stats"]["pending_chunks"] == 0


def test_top_up_validation():
    engine = make_engine()

    async def scenario():
        with pytest.raises(ValueError):
            await engine.top_up("C1", 0)
        with pytest.raises(ValueError):
            await engine.top_up("C1", -5)
        with pytest.raises(ValueError):
            await engine.top_up("   ", 5)
        topup = await engine.top_up("  C1  ", 12)
        crew = await engine.crew_balance("C1")
        return topup, crew

    topup, crew = run(engine, scenario)
    assert topup["balance"] == 12
    assert crew["crew_id"] == "C1" and crew["balance"] == 12


def test_unmetered_tickets_are_not_charged():
    engine = make_engine()

    async def scenario():
        job = await engine.submit(LONG_TEXT)
        assert await engine.wait_for_idle(timeout=5.0)
        return await engine.job_snapshot(job["id"]), await engine.snapshot()

    detail, snap = run(engine, scenario)
    assert detail["status"] == "completed"
    assert detail["crew_id"] is None
    assert detail["charged_positions"] == 0
    assert snap["crews"] == []
    for batch in snap["batches"]:
        assert batch["crew_charges"] == []
        assert batch["charged_positions"] == 0
