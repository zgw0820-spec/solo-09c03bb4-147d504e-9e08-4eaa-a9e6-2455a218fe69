"""FastAPI application for fault-ticket embedding inference."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .model import FixedEmbeddingModel
from .scheduler import EngineConfig, InferenceEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def config_from_env() -> EngineConfig:
    return EngineConfig(
        batch_token_limit=_int_env("BATCH_TOKEN_LIMIT", 256),
        chunk_tokens=_int_env("CHUNK_TOKENS", 64),
        max_batch_size=_int_env("MAX_BATCH_SIZE", 16),
        delay_ms=_int_env("BATCH_DELAY_MS", 0),
        embedding_dim=_int_env("EMBEDDING_DIM", 64),
        batch_history=_int_env("BATCH_HISTORY", 200),
    )


class SubmitRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    crew_id: str | None = Field(default=None, max_length=64)


class BulkSubmitRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=32)
    crew_id: str | None = Field(default=None, max_length=64)


class DelayRequest(BaseModel):
    delay_ms: int = Field(ge=0, le=60_000)


class TopUpRequest(BaseModel):
    crew_id: str = Field(min_length=1, max_length=64)
    amount: int = Field(gt=0, le=10_000_000)


def create_app(
    config: EngineConfig | None = None,
    model: FixedEmbeddingModel | None = None,
) -> FastAPI:
    engine = InferenceEngine(model=model, config=config or config_from_env())

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(
        title="故障工单向量推理",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/config")
    async def get_config() -> dict:
        return await engine.config_view()

    @app.post("/api/jobs", status_code=201)
    async def submit_job(payload: SubmitRequest) -> dict:
        try:
            return await engine.submit(payload.text, crew_id=payload.crew_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/jobs/bulk", status_code=201)
    async def submit_bulk(payload: BulkSubmitRequest) -> dict:
        try:
            jobs = await engine.submit_many(payload.texts, crew_id=payload.crew_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"jobs": jobs}

    @app.get("/api/jobs")
    async def list_jobs() -> dict:
        return await engine.snapshot()

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict:
        job = await engine.job_snapshot(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict:
        accepted, reason, job = await engine.cancel(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=reason)
        if not accepted:
            raise HTTPException(status_code=409, detail=reason)
        return {"accepted": True, "reason": reason, "job": job}

    @app.post("/api/delay")
    async def set_delay(payload: DelayRequest) -> dict:
        try:
            value = await engine.update_delay(payload.delay_ms)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"delay_ms": value}

    @app.get("/api/crews/{crew_id}")
    async def get_crew(crew_id: str) -> dict:
        crew = await engine.crew_balance(crew_id)
        if crew is None:
            raise HTTPException(status_code=404, detail="crew not found")
        return crew

    @app.post("/api/crews/topup")
    async def top_up_crew(payload: TopUpRequest) -> dict:
        try:
            return await engine.top_up(payload.crew_id, payload.amount)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.middleware("http")
    async def _no_store(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


app = create_app()
