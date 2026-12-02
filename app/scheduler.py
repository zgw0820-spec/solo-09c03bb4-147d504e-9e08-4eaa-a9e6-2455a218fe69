"""Batching inference engine for fault-ticket embeddings.

Design goals
------------
* Every forward pass is a single NumPy batch of *chunks*; chunks from
  different tickets share one padded ``(B, L)`` array.
* A batch may never exceed ``batch_token_limit`` padded positions
  (``B * L <= limit``), padding included.
* Long tickets are split into fixed-size chunks and only a bounded number of
  chunks per ticket may be outstanding at once, so memory stays bounded and
  chunk results are committed by index, independent of arrival order.
* A document is delivered only after every chunk has been collected; its
  vector is the mean of all valid token vectors, L2-normalised.
* Short, newly submitted documents can complete while a long document is
  still being processed: fresh tickets are prioritised during batch
  assembly, while a reserved slot guarantees long tickets keep draining.
* Cancelling a document never delivers a partial or in-flight vector, while
  other documents sharing the same forward pass complete normally.
* Tickets carrying a crew number are metered against that crew's token
  quota.  The amount debited when a batch starts is the batch's padded width
  times the number of that crew's chunks (rows) in it -- padding included.
  The quota gate only looks at whether every crew in the candidate batch can
  currently cover its share; wide and narrow chunks may still share a batch
  as long as the padded positions fit and every crew can pay.  A ticket that
  cannot pay is parked ("blocked") with its id and computed progress intact
  and resumes in the same batch position once the crew is topped up.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Literal

import numpy as np

from .model import FixedEmbeddingModel

JobStatus = Literal["queued", "running", "blocked", "completed", "cancelled"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


@dataclass
class CrewQuota:
    crew_id: str
    balance: int = 0
    debited: int = 0

    def view(self) -> dict:
        return {
            "crew_id": self.crew_id,
            "balance": self.balance,
            "debited": self.debited,
        }


@dataclass
class Job:
    id: str
    text: str
    token_ids: np.ndarray
    chunk_count: int
    chunk_sums: np.ndarray
    seq: int
    crew_id: str | None = None
    status: JobStatus = "queued"
    charged: int = 0
    # Number of chunks ever enqueued (pending + in flight + done).
    scheduled_chunks: int = 0
    chunk_done: np.ndarray | None = None
    vector: np.ndarray | None = None
    raw_norm: float | None = None
    created_at: datetime = field(default_factory=_utcnow)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    cancelled_at: datetime | None = None
    blocked_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.chunk_done is None:
            self.chunk_done = np.zeros(self.chunk_count, dtype=bool)

    @property
    def token_count(self) -> int:
        return int(self.token_ids.size)

    @property
    def done_chunks(self) -> int:
        return int(self.chunk_done.sum())

    @property
    def remaining_chunks(self) -> int:
        return self.chunk_count - self.done_chunks

    @property
    def outstanding_chunks(self) -> int:
        return self.scheduled_chunks - self.done_chunks


@dataclass(eq=False)
class ChunkTask:
    job_id: str
    index: int


@dataclass
class BatchRecord:
    number: int
    started_at: datetime
    capacity: int
    padded_positions: int
    valid_tokens: int
    tasks: list[dict]
    distinct_jobs: int
    duration_ms: float | None = None
    finished_at: datetime | None = None
    state: str = "running"
    discarded_chunks: int = 0
    completed_jobs: list[str] = field(default_factory=list)
    cancelled_jobs: list[str] = field(default_factory=list)
    padding_ratio: float = 0.0
    charged_positions: int = 0
    crew_charges: list[dict] = field(default_factory=list)

    def view(self) -> dict:
        return {
            "number": self.number,
            "started_at": _iso(self.started_at),
            "finished_at": _iso(self.finished_at),
            "duration_ms": (
                round(self.duration_ms, 2) if self.duration_ms is not None else None
            ),
            "state": self.state,
            "capacity": self.capacity,
            "padded_positions": self.padded_positions,
            "valid_tokens": self.valid_tokens,
            "padding_ratio": round(self.padding_ratio, 4),
            "occupancy_ratio": (
                round(self.padded_positions / self.capacity, 4)
                if self.capacity
                else 0.0
            ),
            "tasks": self.tasks,
            "distinct_jobs": self.distinct_jobs,
            "discarded_chunks": self.discarded_chunks,
            "completed_jobs": list(self.completed_jobs),
            "cancelled_jobs": list(self.cancelled_jobs),
            "charged_positions": self.charged_positions,
            "crew_charges": list(self.crew_charges),
        }


@dataclass(frozen=True)
class EngineConfig:
    batch_token_limit: int = 256
    chunk_tokens: int = 64
    max_batch_size: int = 16
    delay_ms: int = 0
    embedding_dim: int = 64
    batch_history: int = 200
    # Per-ticket cap on chunks queued/in flight.  ``None`` derives a bound
    # that is larger than one batch, so long tickets always keep a backlog.
    chunk_window: int | None = None

    def __post_init__(self) -> None:
        if self.batch_token_limit <= 0:
            raise ValueError("batch_token_limit must be positive")
        if self.chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")
        if self.chunk_tokens > self.batch_token_limit:
            raise ValueError(
                "chunk_tokens must not exceed batch_token_limit "
                f"({self.chunk_tokens} > {self.batch_token_limit})"
            )
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if self.delay_ms < 0:
            raise ValueError("delay_ms must not be negative")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.batch_history <= 0:
            raise ValueError("batch_history must be positive")
        if self.chunk_window is not None and self.chunk_window <= 0:
            raise ValueError("chunk_window must be positive when set")


class InferenceEngine:
    """Async scheduler around the fixed NumPy embedding model."""

    def __init__(
        self,
        model: FixedEmbeddingModel | None = None,
        config: EngineConfig | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.model = model or FixedEmbeddingModel(self.config.embedding_dim)
        self.delay_ms = int(self.config.delay_ms)
        self._jobs: dict[str, Job] = {}
        self._crews: dict[str, CrewQuota] = {}
        self._pending: deque[ChunkTask] = deque()
        self._batches: deque[BatchRecord] = deque(maxlen=self.config.batch_history)
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._worker: asyncio.Task | None = None
        self._batch_number = 0
        self._seq = 0
        # Cumulative counters survive the bounded batch history.
        self._totals = {
            "batches_shared": 0,
            "padded_positions": 0,
            "valid_tokens": 0,
            "discarded_chunks": 0,
            "charged_positions": 0,
        }
        # Per-ticket cap on outstanding chunks.  Keeping it small means a very
        # long ticket cannot monopolise memory or starve other tickets, while
        # still allowing a backlog (more than one full batch) so cancellation
        # can drop queued work.
        if self.config.chunk_window is not None:
            self._chunk_window = self.config.chunk_window
        else:
            batch_chunks = max(
                1, self.config.batch_token_limit // self.config.chunk_tokens
            )
            self._chunk_window = max(
                batch_chunks * 2, min(self.config.max_batch_size, 32)
            )
        self._batch_started = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        # True while a forward pass is running.  Cancelling a ticket whose
        # chunks are in flight must not make the engine look idle before the
        # batch result has been discarded/committed.
        self._batch_in_flight = False

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    async def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._stop.clear()
            self._worker = asyncio.create_task(
                self._run_worker(), name="ticket-inference-worker"
            )

    async def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._worker is not None:
            await self._worker
            self._worker = None
        self._idle.set()

    async def _run_worker(self) -> None:
        while not self._stop.is_set():
            batch = await self._take_batch()
            if batch is not None:
                await self._execute_batch(batch)
                # Let submits made during the former batch join the next one;
                # an empty event-loop turn is enough to collect them.
                await asyncio.sleep(0)
                continue
            if self._stop.is_set():
                break
            # Clear before re-checking so a submit racing with the wait is not
            # lost.
            self._wake.clear()
            if await self.pending_count() > 0:
                continue
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=0.05)
            except asyncio.TimeoutError:
                pass
        self._idle.set()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    async def submit(self, text: str, crew_id: str | None = None) -> dict:
        jobs = await self.submit_many([text], crew_id=crew_id)
        return jobs[0]

    async def submit_many(
        self, texts: Iterable[str], crew_id: str | None = None
    ) -> list[dict]:
        texts = list(texts)
        crew_id = self._normalize_crew_id(crew_id)
        # Validate everything before mutating state, so a bad row cannot leave
        # a half-submitted request behind.
        encoded = [self.model.encode(text) for text in texts]
        for text, item in zip(texts, encoded):
            if not item.ids:
                raise ValueError(f"正文没有有效 token（仅空白或标点）: {text[:40]!r}")

        prepared: list[Job] = []
        async with self._lock:
            if crew_id is not None and crew_id not in self._crews:
                # A new crew starts at zero; tickets from it wait for a top-up.
                self._crews[crew_id] = CrewQuota(crew_id=crew_id, balance=0)
            for text, item in zip(texts, encoded):
                token_ids = np.asarray(item.ids, dtype=np.int64)
                chunk_count = -(-token_ids.size // self.config.chunk_tokens)
                self._seq += 1
                job = Job(
                    id=uuid.uuid4().hex[:10],
                    text=text,
                    token_ids=token_ids,
                    chunk_count=chunk_count,
                    chunk_sums=np.zeros(
                        (chunk_count, self.model.dim), dtype=np.float64
                    ),
                    seq=self._seq,
                    crew_id=crew_id,
                )
                self._jobs[job.id] = job
                prepared.append(job)
                self._schedule_job_locked(job)
            self._idle.clear()
        self._wake.set()
        return [self._job_view(job) for job in prepared]

    @staticmethod
    def _normalize_crew_id(crew_id: str | None) -> str | None:
        if crew_id is None:
            return None
        if not isinstance(crew_id, str):
            raise ValueError("crew_id must be a string")
        crew_id = crew_id.strip()
        if not crew_id:
            return None
        if len(crew_id) > 64:
            raise ValueError("crew_id must be at most 64 characters")
        if any(ord(ch) < 32 for ch in crew_id):
            raise ValueError("crew_id must not contain control characters")
        return crew_id

    async def cancel(self, job_id: str) -> tuple[bool, str, dict | None]:
        """Cancel a job.

        Returns ``(accepted, reason, job_view)``.  Queued chunks are removed
        immediately.  A chunk already inside a forward pass is still computed
        for the rest of its batch, but its result is discarded.
        """

        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "job not found", None
            if job.status == "completed":
                return False, "job already completed", self._job_view(job)
            if job.status == "cancelled":
                return False, "job already cancelled", self._job_view(job)

            before = len(self._pending)
            self._pending = deque(
                task for task in self._pending if task.job_id != job_id
            )
            dropped = before - len(self._pending)

            job.status = "cancelled"
            job.cancelled_at = _utcnow()
            job.blocked_at = None
            # Chunks of this job that are still queued are dropped without a
            # charge; a batch already running keeps its charge (and discards
            # this job's result).
            view = self._job_view(job)
            view["pending_chunks_dropped"] = dropped
            view["charged_positions"] = job.charged
            idle = self._is_idle_locked()
        self._wake.set()
        if idle:
            self._idle.set()
        return True, "cancel requested", view

    async def update_delay(self, delay_ms: int) -> int:
        if delay_ms < 0 or delay_ms > 60_000:
            raise ValueError("delay_ms must be between 0 and 60000")
        async with self._lock:
            self.delay_ms = int(delay_ms)
        return self.delay_ms

    async def crew_balance(self, crew_id: str) -> dict | None:
        crew_id = self._normalize_crew_id(crew_id)
        if crew_id is None:
            return None
        async with self._lock:
            crew = self._crews.get(crew_id)
            # An unseen crew starts at zero without being registered yet;
            # only submitting or topping up creates the entry.
            view = crew.view() if crew else CrewQuota(crew_id=crew_id).view()
            view["known"] = crew is not None
            return view

    async def top_up(self, crew_id: str, amount: int) -> dict:
        """Add ``amount`` positions to a crew's quota and wake blocked work.

        Unknown crew ids are created at zero and then topped up as requested;
        a differently-cased/spaced spelling is a distinct crew, so the UI
        surfaces the exact id that was funded.
        """

        crew_id = self._normalize_crew_id(crew_id)
        if crew_id is None:
            raise ValueError("crew_id must not be empty")
        if not isinstance(amount, int) or isinstance(amount, bool):
            raise ValueError("amount must be an integer")
        if amount <= 0:
            raise ValueError("amount must be positive")
        async with self._lock:
            crew = self._crews.get(crew_id)
            if crew is None:
                crew = CrewQuota(crew_id=crew_id, balance=0)
                self._crews[crew_id] = crew
            crew.balance += amount
            resumed = self._unblock_locked(crew_id)
            if resumed:
                # Work is runnable again; do not leave a stale idle signal.
                self._idle.clear()
            idle = self._is_idle_locked()
        self._wake.set()
        if idle:
            self._idle.set()
        return crew.view()

    async def snapshot(self) -> dict:
        async with self._lock:
            jobs = sorted(
                self._jobs.values(), key=lambda job: job.created_at, reverse=True
            )
            batches = list(self._batches)
            return {
                "jobs": [self._job_view(job) for job in jobs],
                "batches": [batch.view() for batch in reversed(batches)],
                "stats": self._stats_locked(),
                "config": self._config_view_locked(),
                "crews": [crew.view() for crew in self._crews.values()],
            }

    async def job_snapshot(self, job_id: str) -> dict | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            return self._job_detail(job) if job else None

    async def config_view(self) -> dict:
        async with self._lock:
            return self._config_view_locked()

    async def wait_for_idle(self, timeout: float = 10.0) -> bool:
        """Wait until no queued or in-flight work remains (tests/demo hook)."""

        try:
            await asyncio.wait_for(self._idle.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def wait_for_batch_started(self, timeout: float = 5.0) -> bool:
        try:
            await asyncio.wait_for(self._batch_started.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def pending_count(self) -> int:
        async with self._lock:
            return self._live_pending_locked()

    # ------------------------------------------------------------------
    # chunk helpers
    # ------------------------------------------------------------------
    def _chunk_length(self, job: Job, index: int) -> int:
        start = index * self.config.chunk_tokens
        return max(0, min(self.config.chunk_tokens, job.token_ids.size - start))

    def _chunk_ids(self, job: Job, index: int) -> np.ndarray:
        start = index * self.config.chunk_tokens
        return job.token_ids[start : start + self.config.chunk_tokens]

    def _schedule_job_locked(self, job: Job) -> None:
        """Enqueue next chunks until the per-ticket window is full."""

        while (
            job.scheduled_chunks < job.chunk_count
            and job.outstanding_chunks < self._chunk_window
        ):
            self._pending.append(
                ChunkTask(job_id=job.id, index=job.scheduled_chunks)
            )
            job.scheduled_chunks += 1

    # ------------------------------------------------------------------
    # batching
    # ------------------------------------------------------------------
    async def _take_batch(self) -> list[ChunkTask] | None:
        async with self._lock:
            self._prune_locked()
            if not self._pending:
                return None

            pending = [
                task
                for task in self._pending
                if self._jobs[task.job_id].status in ("queued", "running")
            ]  # deque order == FIFO; blocked tickets are parked, not queued
            if not pending:
                if self._is_idle_locked():
                    self._idle.set()
                return None
            limit = self.config.batch_token_limit
            max_size = self.config.max_batch_size

            fresh = [task for task in pending if task.index == 0]
            continuation = [task for task in pending if task.index > 0]

            def remaining(task: ChunkTask) -> int:
                job = self._jobs.get(task.job_id)
                return job.remaining_chunks if job else 0

            # Shortest remaining work first: a newly arrived short ticket is
            # served promptly and can finish while a long ticket drains.
            fresh.sort(key=lambda t: (remaining(t), t.index))
            continuation.sort(key=lambda t: (remaining(t), t.index))

            if max_size == 1:
                # No spare slot: strict FIFO is the only fair policy.
                scheduled = pending
            else:
                # Reserve one slot for the oldest continuation so a steady
                # stream of fresh tickets cannot starve a long ticket.
                reserved = [continuation[0]] if continuation else []
                reserved_ids = {id(task) for task in reserved}
                scheduled = (
                    reserved
                    + [t for t in fresh if id(t) not in reserved_ids]
                    + [t for t in continuation if id(t) not in reserved_ids]
                )

            chosen: list[ChunkTask] = []
            chosen_ids: set[int] = set()
            max_len = 0
            # Crews whose padded share of the candidate batch is already
            # debited.  When the widest row grows, every share is recomputed
            # and the extra is taken from the crew.
            reserved_quota: dict[str, int] = {}
            shortfall: dict[str, int] = {}

            def crew_rows(crew_id: str) -> int:
                return sum(
                    1
                    for task in chosen
                    if self._jobs[task.job_id].crew_id == crew_id
                )

            def try_add(task: ChunkTask) -> bool:
                nonlocal max_len
                if id(task) in chosen_ids:
                    return False
                if len(chosen) >= max_size:
                    return False
                job = self._jobs[task.job_id]
                length = self._chunk_length(job, task.index)
                candidate_max = max(max_len, length)
                # Hard rule: padded positions (rows x widest row) <= limit.
                if (len(chosen) + 1) * candidate_max > limit:
                    return False
                crew_id = job.crew_id
                # A wider row raises every crew's padded share.  Check the
                # whole new share table (old crews plus this row's crew)
                # before committing anything.
                share: dict[str, int] = {}
                if candidate_max > max_len:
                    share = {
                        crew: crew_rows(crew) * candidate_max
                        for crew in reserved_quota
                    }
                    if crew_id is not None:
                        share[crew_id] = (crew_rows(crew_id) + 1) * candidate_max
                elif crew_id is not None:
                    share = {
                        crew_id: reserved_quota.get(crew_id, 0) + candidate_max
                    }

                extra: dict[str, int] = {}
                for crew, amount in share.items():
                    if crew not in reserved_quota:
                        # First row for this crew in the candidate batch.
                        extra[crew] = amount
                        continue
                    if amount > reserved_quota[crew]:
                        extra[crew] = amount - reserved_quota[crew]
                for crew, amount in extra.items():
                    crew_quota = self._crews[crew] if crew in self._crews else None
                    if crew_quota is None:  # pragma: no cover - metered jobs have crews
                        return False
                    if crew_quota.balance < amount:
                        shortfall.setdefault(crew, amount - crew_quota.balance)
                        return False
                for crew, amount in extra.items():
                    self._crews[crew].balance -= amount
                    reserved_quota[crew] = reserved_quota.get(crew, 0) + amount
                max_len = candidate_max
                chosen.append(task)
                chosen_ids.add(id(task))
                return True

            # Two passes: a wide chunk that did not fit after narrow ones may
            # still fit once the batch's widest row is established.
            for task in scheduled:
                try_add(task)
            for task in scheduled:
                if id(task) not in chosen_ids:
                    try_add(task)

            if shortfall:
                # A crew that could not cover its padded share is parked, so
                # its tickets wait for a top-up instead of repeatedly failing
                # batch assembly.  Chunks already chosen still run and are
                # charged ("already started" work keeps billing).
                for task in scheduled:
                    job = self._jobs[task.job_id]
                    if job.crew_id in shortfall and job.status in (
                        "queued",
                        "running",
                    ):
                        self._park_job_locked(job)

            if not chosen:
                # Remaining tasks stay queued, so other crews are not held
                # back by a broke one.
                if self._is_idle_locked():
                    self._idle.set()
                return None

            chosen_set = set(chosen)
            self._pending = deque(
                task for task in self._pending if task not in chosen_set
            )

            self._batch_number += 1
            lengths = [
                self._chunk_length(self._jobs[task.job_id], task.index)
                for task in chosen
            ]
            width = max(lengths)
            padded = len(chosen) * width
            if padded > limit:  # pragma: no cover - guarded by try_add
                raise RuntimeError("batch padded positions exceed configured limit")

            # What each crew actually pays: padded width x its rows in this
            # batch.  ``reserved_quota`` holds the amounts already debited.
            charged_by_crew: dict[str, int] = {}
            for task in chosen:
                crew_id = self._jobs[task.job_id].crew_id
                if crew_id is None:
                    # Tickets without a crew keep the original flow: no bill.
                    continue
                job = self._jobs[task.job_id]
                job.charged += width
                charged_by_crew[crew_id] = charged_by_crew.get(crew_id, 0) + width
            for crew_id, amount in charged_by_crew.items():
                self._crews[crew_id].debited += amount
            self._totals["charged_positions"] += sum(charged_by_crew.values())
            if reserved_quota != charged_by_crew:  # pragma: no cover - invariant
                raise RuntimeError("crew quota reservation does not match batch charge")

            record = BatchRecord(
                number=self._batch_number,
                started_at=_utcnow(),
                capacity=limit,
                padded_positions=padded,
                valid_tokens=sum(lengths),
                tasks=[
                    {
                        "job_id": task.job_id,
                        "chunk_index": task.index,
                        "token_count": length,
                        "crew_id": self._jobs[task.job_id].crew_id,
                        "charged_positions": width,
                    }
                    for task, length in zip(chosen, lengths)
                ],
                distinct_jobs=len({task.job_id for task in chosen}),
                charged_positions=sum(charged_by_crew.values()),
                crew_charges=[
                    {"crew_id": crew_id, "charged": amount}
                    for crew_id, amount in charged_by_crew.items()
                ],
            )
            record.padding_ratio = (
                (padded - record.valid_tokens) / padded if padded else 0.0
            )
            self._batches.append(record)
            self._totals["padded_positions"] += padded
            self._totals["valid_tokens"] += record.valid_tokens
            if record.distinct_jobs > 1:
                self._totals["batches_shared"] += 1

            for task in chosen:
                job = self._jobs[task.job_id]
                if job.started_at is None:
                    job.started_at = _utcnow()
                if job.status == "queued":
                    job.status = "running"

            self._batch_started.set()
            self._idle.clear()
            self._batch_in_flight = True
            return chosen

    def _prune_locked(self) -> None:
        """Drop tasks of finished/cancelled jobs and already-done chunks."""

        if not self._pending:
            return
        kept: deque[ChunkTask] = deque()
        for task in self._pending:
            job = self._jobs.get(task.job_id)
            if job is None or job.status not in ("queued", "running", "blocked"):
                continue
            if task.index >= job.chunk_count or job.chunk_done[task.index]:
                continue
            kept.append(task)
        self._pending = kept

    def _live_pending_locked(self) -> int:
        return sum(
            1
            for task in self._pending
            if self._jobs[task.job_id].status in ("queued", "running")
        )

    def _park_job_locked(self, job: Job) -> None:
        """Mark a metered job as blocked on quota, keeping id and progress."""

        if job.status not in ("queued", "running"):
            return
        job.status = "blocked"
        if job.blocked_at is None:
            job.blocked_at = _utcnow()

    def _unblock_locked(self, crew_id: str | None = None) -> int:
        """Return blocked jobs to the queue after a top-up.

        Their chunk tasks were kept in the pending deque while parked (they
        were merely skipped during batch assembly), so only the status has to
        change; the scheduler resumes from the already-computed progress.
        When ``crew_id`` is given only that crew's tickets are released.
        """

        resumed = 0
        for job in self._jobs.values():
            if job.status != "blocked":
                continue
            if crew_id is not None and job.crew_id != crew_id:
                continue
            job.status = "running" if job.started_at is not None else "queued"
            job.blocked_at = None
            self._schedule_job_locked(job)
            resumed += 1
        return resumed

    async def _execute_batch(self, tasks: list[ChunkTask]) -> None:
        batch = self._batches[-1]
        started = time.perf_counter()

        # Demo delay keeps the in-flight batch observable for the UI and makes
        # cancellation tests deterministic.  It happens before the forward pass.
        delay = self.delay_ms
        if delay > 0:
            await asyncio.sleep(delay / 1000.0)

        lengths = [
            self._chunk_length(self._jobs[task.job_id], task.index) for task in tasks
        ]
        width = max(lengths)
        ids = np.zeros((len(tasks), width), dtype=np.int64)
        mask = np.zeros((len(tasks), width), dtype=np.float32)
        for row, (task, length) in enumerate(zip(tasks, lengths)):
            ids[row, :length] = self._chunk_ids(self._jobs[task.job_id], task.index)
            mask[row, :length] = 1.0

        # One forward pass for every chunk in the batch, across all tickets.
        sums, counts = self.model.forward(ids, mask)
        if np.any(counts != np.asarray(lengths, dtype=np.int64)):  # pragma: no cover
            raise RuntimeError("batch mask/count mismatch")

        async with self._lock:
            discarded = 0
            completed: list[str] = []
            cancelled: list[str] = []
            touched: dict[str, Job] = {}
            for row, task in enumerate(tasks):
                job = self._jobs.get(task.job_id)
                if job is None:
                    discarded += 1
                    continue
                if job.status == "cancelled":
                    # In-flight result is not delivered; sibling rows from
                    # other tickets commit normally.
                    discarded += 1
                    if job.id not in cancelled:
                        cancelled.append(job.id)
                    continue
                if job.status in ("completed", "cancelled") or job.chunk_done[
                    task.index
                ]:
                    discarded += 1
                    if job.status == "cancelled" and job.id not in cancelled:
                        cancelled.append(job.id)
                    continue
                job.chunk_sums[task.index] = sums[row]
                job.chunk_done[task.index] = True
                touched[job.id] = job
                if job.done_chunks >= job.chunk_count:
                    # Every chunk collected: mean over valid tokens, then L2.
                    mean = job.chunk_sums.sum(axis=0) / job.token_count
                    norm = float(np.linalg.norm(mean))
                    if norm > 0:
                        job.vector = mean / norm
                    else:  # pragma: no cover - random vectors make this absurd
                        job.vector = np.zeros_like(mean)
                    job.raw_norm = norm
                    job.status = "completed"
                    job.completed_at = _utcnow()
                    completed.append(job.id)
                else:
                    if job.status != "blocked":
                        job.status = "running"

            # Refill each touched ticket's chunk window (blocked tickets keep
            # their tasks enqueued but parked).
            for job in touched.values():
                if job.status in ("queued", "running", "blocked"):
                    self._schedule_job_locked(job)

            batch.finished_at = _utcnow()
            batch.duration_ms = (time.perf_counter() - started) * 1000.0
            batch.state = "done"
            batch.discarded_chunks = discarded
            batch.completed_jobs = completed
            batch.cancelled_jobs = cancelled
            self._totals["discarded_chunks"] += discarded
            self._batch_in_flight = False
            idle = self._is_idle_locked()

        self._batch_started.clear()
        if idle:
            self._idle.set()

    def _is_idle_locked(self) -> bool:
        if self._batch_in_flight:
            return False
        if self._live_pending_locked():
            return False
        # A blocked ticket is stalled work: a top-up can release it, so the
        # engine is not "done" while one exists.
        return not any(
            job.status in ("queued", "running", "blocked")
            for job in self._jobs.values()
        )

    # ------------------------------------------------------------------
    # views
    # ------------------------------------------------------------------
    def _job_view(self, job: Job) -> dict:
        return {
            "id": job.id,
            "status": job.status,
            "text_preview": job.text[:80],
            "token_count": job.token_count,
            "chunk_count": job.chunk_count,
            "done_chunks": job.done_chunks,
            "progress": round(job.done_chunks / job.chunk_count, 4),
            "created_at": _iso(job.created_at),
            "started_at": _iso(job.started_at),
            "completed_at": _iso(job.completed_at),
            "cancelled_at": _iso(job.cancelled_at),
            "vector_dim": self.model.dim,
            "raw_norm": job.raw_norm,
            "has_vector": job.vector is not None,
            "crew_id": job.crew_id,
            "charged_positions": job.charged,
            "blocked_at": _iso(job.blocked_at),
        }

    def _job_detail(self, job: Job) -> dict:
        view = self._job_view(job)
        view["text"] = job.text
        view["vector"] = job.vector.tolist() if job.vector is not None else None
        view["vector_norm"] = (
            float(np.linalg.norm(job.vector)) if job.vector is not None else None
        )
        return view

    def _stats_locked(self) -> dict:
        jobs = list(self._jobs.values())
        return {
            "jobs_total": len(jobs),
            "jobs_completed": sum(job.status == "completed" for job in jobs),
            "jobs_cancelled": sum(job.status == "cancelled" for job in jobs),
            "jobs_blocked": sum(job.status == "blocked" for job in jobs),
            "jobs_active": sum(job.status in ("queued", "running") for job in jobs),
            "pending_chunks": self._live_pending_locked(),
            "batches_total": self._batch_number,
            "batches_retained": len(self._batches),
            "batches_shared": self._totals["batches_shared"],
            "padded_positions_total": self._totals["padded_positions"],
            "valid_tokens_total": self._totals["valid_tokens"],
            "discarded_chunks_total": self._totals["discarded_chunks"],
            "charged_positions_total": self._totals["charged_positions"],
        }

    def _config_view_locked(self) -> dict:
        return {
            "batch_token_limit": self.config.batch_token_limit,
            "chunk_tokens": self.config.chunk_tokens,
            "max_batch_size": self.config.max_batch_size,
            "chunk_window": self._chunk_window,
            "delay_ms": self.delay_ms,
            "embedding_dim": self.model.dim,
            "vocab_size": self.model.known_vocab_size,
            "oov_buckets": self.model.oov_buckets,
            "normalization": "L2",
            "reduction": "mean over valid tokens",
        }
