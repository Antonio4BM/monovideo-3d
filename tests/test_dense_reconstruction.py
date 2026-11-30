"""Tests for dense reconstruction requests and retained sparse validation."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError, LockError

from app.main import app
from app.pipeline.tools import validate_sparse_inputs

client = TestClient(app)
JOB_ID = "11111111-1111-1111-1111-111111111111"
REQUEST = {
    "job_id": JOB_ID,
    "feature_extractor_algorithm": "SIFT",
    "from_sparse": True,
}


@pytest.mark.parametrize("algorithm", ["SIFT", "ORB", "AKAZE"])
@pytest.mark.parametrize("from_sparse", [True, False])
def test_dense_endpoint_enqueues(sparse_workspace, algorithm, from_sparse):
    """Pass both pipeline modes and supported algorithms to the queue."""
    data_dir, job_id = sparse_workspace
    payload = dict(REQUEST, feature_extractor_algorithm=algorithm,
                   from_sparse=from_sparse)
    if not from_sparse:
        payload["strides"] = 5
    with (
        patch("app.main.DATA_DIR", data_dir),
        patch("app.main.enqueue_reconstruction",
              return_value=MagicMock(id="rq-dense-job")) as enqueue,
    ):
        response = client.post("/dense_reconstruction", json=payload)
    assert response.status_code == 202
    assert response.json() == {
        "message": "Dense reconstruction queued",
        "job_id": job_id,
        "queue_job_id": "rq-dense-job",
    }
    enqueue.assert_called_once_with(
        job_id, None if from_sparse else 5, "dense", algorithm,
        from_sparse=from_sparse,
    )


@pytest.mark.parametrize("changes", [
    {"job_id": "../../outside"},
    {"feature_extractor_algorithm": "SURF"},
    {"feature_extractor_algorithm": None},
    {"from_sparse": "invalid"},
    {"from_sparse": False},
    {"strides": 0},
    {"strides": -1},
])
def test_dense_endpoint_rejects_invalid_request(changes):
    """Reject invalid fields before touching the queue."""
    with patch("app.main.enqueue_reconstruction") as enqueue:
        response = client.post("/dense_reconstruction", json=REQUEST | changes)
    assert response.status_code == 422
    enqueue.assert_not_called()


@pytest.mark.parametrize("field", list(REQUEST))
def test_dense_endpoint_requires_fields(field):
    """Require the reconstruction ID, feature algorithm, and boolean flag."""
    payload = REQUEST.copy()
    del payload[field]
    response = client.post("/dense_reconstruction", json=payload)
    assert response.status_code == 422


def test_dense_endpoint_unknown_job(tmp_path):
    """Return 404 for an absent local sparse job."""
    with patch("app.main.DATA_DIR", tmp_path), patch(
        "app.main.enqueue_reconstruction"
    ) as enqueue:
        response = client.post("/dense_reconstruction", json=REQUEST)
    assert response.status_code == 404
    enqueue.assert_not_called()


def test_dense_full_pipeline_needs_no_local_files(tmp_path):
    """Allow full processing to download the original S3 video later."""
    with patch("app.main.DATA_DIR", tmp_path), patch(
        "app.main.enqueue_reconstruction", return_value=MagicMock(id="rq-id")
    ):
        response = client.post(
            "/dense_reconstruction",
            json=REQUEST | {"from_sparse": False, "strides": 8},
        )
    assert response.status_code == 202


@pytest.mark.parametrize("missing", [
    "frames/frame_0.jpg", "colmap/images/frame_0.jpg",
    "colmap/sparse/2/cameras.bin", "colmap/sparse/2/images.bin",
    "colmap/sparse/2/points3D.bin",
])
def test_dense_endpoint_incomplete_sparse_inputs(sparse_workspace, missing):
    """Reject missing inputs and dangling image links before enqueueing."""
    data_dir, job_id = sparse_workspace
    (data_dir / job_id / missing).unlink()
    with patch("app.main.DATA_DIR", data_dir), patch(
        "app.main.enqueue_reconstruction"
    ) as enqueue:
        response = client.post("/dense_reconstruction", json=REQUEST)
    assert response.status_code == 409
    assert response.json()["detail"]
    enqueue.assert_not_called()


@pytest.mark.parametrize("error", [ConnectionError("offline"), LockError("busy")])
def test_dense_endpoint_redis_unavailable(sparse_workspace, error):
    """Report queue failures as retryable HTTP errors."""
    data_dir, _ = sparse_workspace
    with patch("app.main.DATA_DIR", data_dir), patch(
        "app.main.enqueue_reconstruction",
        side_effect=error,
    ):
        response = client.post("/dense_reconstruction", json=REQUEST)
    assert response.status_code == 503
    assert "try again" in response.json()["detail"]


@pytest.mark.parametrize("status", ["queued", "started"])
def test_dense_endpoint_returns_existing_queue_id(sparse_workspace, status):
    """Repeated submissions return the active job ID without enqueueing again."""
    data_dir, job_id = sparse_workspace
    queue = MagicMock()
    existing = MagicMock(
        id="rq-existing", args=(job_id, None),
        func_name="app.queue.jobs.run_dense_reconstruction",
    )
    existing.get_status.return_value = status
    queue.get_job_ids.return_value = [existing.id] if status == "queued" else []
    queue.started_job_registry.get_job_ids.return_value = (
        [existing.id] if status == "started" else []
    )
    queue.fetch_job.return_value = existing
    with (
        patch("app.main.DATA_DIR", data_dir),
        patch("app.queue.jobs.get_queue", return_value=queue),
    ):
        for _ in range(2):
            response = client.post("/dense_reconstruction", json=REQUEST)
            assert response.status_code == 202
            assert response.json()["queue_job_id"] == existing.id
    queue.enqueue.assert_not_called()


def test_validate_sparse_inputs_after_cleanup(sparse_workspace):
    """Accept sparse models without a video, database, or feature archive."""
    validate_sparse_inputs(*sparse_workspace)


def test_validate_sparse_inputs_broken_image_link(sparse_workspace):
    """Reject an unreadable COLMAP image even when another frame remains."""
    data_dir, job_id = sparse_workspace
    frame = data_dir / job_id / "frames/frame_0.jpg"
    frame.rename(frame.with_name("frame_1.jpg"))
    with pytest.raises(ValueError, match="links"):
        validate_sparse_inputs(data_dir, job_id)


@pytest.mark.parametrize("contents", [b"", b"broken"])
def test_validate_sparse_inputs_invalid_model(sparse_workspace, contents):
    """Reject empty or truncated binary model files."""
    data_dir, job_id = sparse_workspace
    (data_dir / job_id / "colmap/sparse/2/images.bin").write_bytes(contents)
    with pytest.raises(ValueError, match="model"):
        validate_sparse_inputs(data_dir, job_id)


def test_validate_sparse_inputs_invalid_uuid(tmp_path):
    """Do not resolve job paths outside the UUID namespace."""
    with pytest.raises(ValueError):
        validate_sparse_inputs(tmp_path, "../outside")


def test_validate_sparse_inputs_empty_cameras(sparse_workspace):
    """Require camera data for the model selected by the dense pipeline."""
    data_dir, job_id = sparse_workspace
    (data_dir / job_id / "colmap/sparse/2/cameras.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="cameras.bin"):
        validate_sparse_inputs(data_dir, job_id)
