"""HTTP API tests exercised through FastAPI's TestClient."""

from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import FixedEmbeddingModel
from app.scheduler import EngineConfig

LONG_TEXT = (
    "3号循环水泵出口压力波动，压力表指针在0.32至0.55MPa之间摆动，"
    "怀疑出口阀门卡涩。值班人员到场检查发现泵体振动约0.9mm/s，"
    "轴承温度75摄氏度，已停机挂牌并联系检修班处理。"
) * 10
SHORT_TEXT = "2号冷却风机电机温度过高报警，已停机检查。"


@pytest.fixture()
def client():
    config = EngineConfig(
        batch_token_limit=128,
        chunk_tokens=16,
        max_batch_size=8,
        delay_ms=0,
        embedding_dim=16,
        batch_history=50,
    )
    app = create_app(config=config, model=FixedEmbeddingModel(16))
    with TestClient(app) as test_client:
        yield test_client


def submit(client, text):
    res = client.post("/api/jobs", json={"text": text})
    assert res.status_code == 201, res.text
    return res.json()


def wait_done(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        job = res.json()
        if job["status"] in ("completed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish in time")


def test_index_and_static_assets(client):
    assert client.get("/").status_code == 200
    assert "故障工单向量推理" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"


def test_submit_and_fetch_vector(client):
    job = submit(client, LONG_TEXT)
    assert job["chunk_count"] > 1
    done = wait_done(client, job["id"])
    assert done["status"] == "completed"
    assert done["vector"] is not None
    assert abs(done["vector_norm"] - 1.0) < 1e-9
    assert len(done["vector"]) == 16


def test_batches_respect_limit_and_report_occupancy(client):
    job = submit(client, LONG_TEXT)
    wait_done(client, job["id"])
    snap = client.get("/api/jobs").json()
    limit = snap["config"]["batch_token_limit"]
    assert snap["batches"]
    for batch in snap["batches"]:
        assert batch["padded_positions"] <= limit
        assert batch["padded_positions"] == len(batch["tasks"]) * max(
            task["token_count"] for task in batch["tasks"]
        )
        assert 0.0 <= batch["padding_ratio"] <= 1.0


def test_invalid_text_rejected(client):
    assert client.post("/api/jobs", json={"text": "   ，。。 "}).status_code == 422
    assert client.post("/api/jobs", json={"text": ""}).status_code == 422


def test_cancel_unknown_and_completed(client):
    assert client.post("/api/jobs/deadbeef/cancel").status_code == 404
    job = submit(client, SHORT_TEXT)
    wait_done(client, job["id"])
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 409


def test_delay_endpoint_validates_and_applies(client):
    assert client.post("/api/delay", json={"delay_ms": -1}).status_code == 422
    assert client.post("/api/delay", json={"delay_ms": 25}).json()["delay_ms"] == 25
    assert client.get("/api/config").json()["delay_ms"] == 25


def test_bulk_submit_shares_batches(client):
    res = client.post("/api/jobs/bulk", json={"texts": [LONG_TEXT, SHORT_TEXT]})
    assert res.status_code == 201
    jobs = res.json()["jobs"]
    for job in jobs:
        wait_done(client, job["id"])
    snap = client.get("/api/jobs").json()
    assert snap["stats"]["batches_shared"] >= 1


def test_chunked_api_vector_matches_full_text_reference(client):
    job = submit(client, LONG_TEXT)
    done = wait_done(client, job["id"])
    model = FixedEmbeddingModel(16)
    ids = model.encode(LONG_TEXT).ids
    reference = model.mean_vector(ids)
    reference = reference / np.linalg.norm(reference)
    np.testing.assert_allclose(done["vector"], reference, rtol=1e-10, atol=1e-12)


def test_cancel_in_flight_via_api(client):
    client.post("/api/delay", json={"delay_ms": 400})
    long_job = submit(client, LONG_TEXT)
    short_job = submit(client, SHORT_TEXT)

    # Give the worker time to put both tickets into the same forward pass.
    time.sleep(0.15)
    snapshot = client.get("/api/jobs").json()
    active = snapshot["stats"]["jobs_active"]
    assert active >= 2, snapshot["stats"]

    res = client.post(f"/api/jobs/{long_job['id']}/cancel")
    assert res.status_code == 200, res.text
    assert res.json()["job"]["status"] == "cancelled"

    long_done = wait_done(client, long_job["id"], timeout=10.0)
    short_done = wait_done(client, short_job["id"], timeout=10.0)
    assert long_done["status"] == "cancelled"
    assert long_done["vector"] is None
    assert short_done["status"] == "completed"
    assert short_done["vector"] is not None

    snap = client.get("/api/jobs").json()
    assert snap["stats"]["discarded_chunks_total"] >= 1
