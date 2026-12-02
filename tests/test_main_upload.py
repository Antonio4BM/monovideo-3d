"""Tests for the video upload endpoint queue integration."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from fastapi.concurrency import run_in_threadpool
from redis.exceptions import ConnectionError

from app.main import app


client = TestClient(app)


@pytest.fixture
def threadpool_mock(monkeypatch):
    """Track enqueue offloading while using the real thread pool."""
    mock = AsyncMock(wraps=run_in_threadpool)
    monkeypatch.setattr("app.main.run_in_threadpool", mock)
    return mock


def test_video_upload_enqueues_sparse_job(tmp_path, monkeypatch, threadpool_mock):
    """Pass video bytes to the queue in a thread with the default algorithm."""
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    Path("static").mkdir()
    (Path("static") / "index.html").write_text("<html></html>")

    fake_job = MagicMock()
    with patch("app.main.enqueue_reconstruction", return_value=fake_job) as enqueue:
        response = client.post(
            "/video-upload",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
            data={"strides": "10", "reconstruction": "sparse"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["message"] == "Video upload and reconstruction queued"
    assert "job_id" in payload

    job_id = payload["job_id"]
    threadpool_mock.assert_awaited_once_with(
        enqueue, job_id, 10, "sparse", "SIFT", video_bytes=b"video-bytes",
    )
    enqueue.assert_called_once_with(
        job_id, 10, "sparse", "SIFT", video_bytes=b"video-bytes",
    )


@pytest.mark.parametrize("algorithm", ["SIFT", "ORB", "AKAZE"])
def test_video_upload_enqueues_dense_job(
    tmp_path, monkeypatch, algorithm, threadpool_mock,
):
    """Queue video bytes for dense reconstruction with the chosen algorithm."""
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    Path("static").mkdir()
    (Path("static") / "index.html").write_text("<html></html>")

    fake_job = MagicMock()
    with patch("app.main.enqueue_reconstruction", return_value=fake_job) as enqueue:
        response = client.post(
            "/video-upload",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
            data={
                "strides": "5", "reconstruction": "dense",
                "feature_extractor_algorithm": algorithm,
            },
        )

    assert response.status_code == 200
    job_id = response.json()["job_id"]
    enqueue.assert_called_once_with(
        job_id, 5, "dense", algorithm, video_bytes=b"video-bytes",
    )


def test_video_upload_reports_queue_failure():
    """Return a retryable error when Redis cannot accept the video."""
    with patch(
        "app.main.enqueue_reconstruction", side_effect=ConnectionError("down"),
    ):
        response = client.post(
            "/video-upload",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
            data={"strides": "5", "reconstruction": "sparse"},
        )
    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Unable to queue video. Please try again later."
    )


@pytest.mark.parametrize("strides", ["0", "-1"])
def test_video_upload_rejects_invalid_strides(strides):
    """Reject invalid frame intervals before transferring bytes to Redis."""
    with patch("app.main.enqueue_reconstruction") as enqueue:
        response = client.post(
            "/video-upload",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
            data={"strides": strides, "reconstruction": "sparse"},
        )
    assert response.status_code == 422
    enqueue.assert_not_called()


def test_video_upload_rejects_invalid_reconstruction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    Path("static").mkdir()
    (Path("static") / "index.html").write_text("<html></html>")

    with patch("app.main.enqueue_reconstruction") as enqueue:
        response = client.post(
            "/video-upload",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
            data={"strides": "5", "reconstruction": "mesh"},
        )

    assert response.status_code == 422
    enqueue.assert_not_called()


def test_video_upload_requires_form_fields(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    Path("static").mkdir()
    (Path("static") / "index.html").write_text("<html></html>")

    with patch("app.main.enqueue_reconstruction") as enqueue:
        response = client.post(
            "/video-upload",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
        )

    assert response.status_code == 422
    enqueue.assert_not_called()


@pytest.mark.parametrize("algorithm", ["SURF", "orb"])
def test_video_upload_rejects_invalid_algorithm(tmp_path, monkeypatch, algorithm):
    """Reject unsupported algorithm values before saving or enqueuing uploads."""
    monkeypatch.chdir(tmp_path)
    with patch("app.main.enqueue_reconstruction") as enqueue:
        response = client.post(
            "/video-upload",
            files={"file": ("clip.mp4", b"video", "video/mp4")},
            data={
                "strides": "5", "reconstruction": "sparse",
                "feature_extractor_algorithm": algorithm,
            },
        )
    assert response.status_code == 422
    enqueue.assert_not_called()
    assert not Path("data").exists()
