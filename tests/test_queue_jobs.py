"""Tests for reconstruction queue jobs."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import MagicMock, patch

import pytest
from redis.exceptions import LockError

from app.queue.jobs import (
    build_sparse_paths,
    enqueue_reconstruction,
    get_active_reconstruction_jobs,
    process_sparse_job,
    run_dense_reconstruction,
    run_sparse_reconstruction,
)
from app.settings import Settings

DEFAULT_SETTINGS = Settings(data_directory=Path("data"), job_timeout=3300)


@pytest.fixture(autouse=True)
def configure_job_settings(monkeypatch):
    """Use explicit shared Pydantic settings and mock the S3 video download."""
    monkeypatch.setattr("app.queue.jobs.get_settings", lambda: DEFAULT_SETTINGS)

    def download_video(key, destination):
        assert key == f"{destination.parent.name}/video.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fake-video")

    monkeypatch.setattr("app.queue.jobs.get_object", download_video)


def test_build_sparse_paths():
    video_path, output_path = build_sparse_paths("abc-123")

    assert video_path == "data/abc-123/video.mp4"
    assert output_path == "data/abc-123/frames"


@pytest.mark.parametrize("mode,worker", [
    ("sparse", process_sparse_job), ("dense", run_dense_reconstruction),
])
def test_queued_video_is_uploaded_before_reconstruction(
    tmp_path, monkeypatch, mode, worker,
):
    """Carry bytes through enqueue and upload once before running COLMAP."""
    monkeypatch.chdir(tmp_path)
    queue = MagicMock()
    video_bytes = b"video-bytes\x00\xff"
    enqueue_reconstruction(
        "job-upload", 5, mode, "ORB", queue, video_bytes=video_bytes,
    )
    queued_args = queue.enqueue.call_args.args
    queued_kwargs = queue.enqueue.call_args.kwargs.copy()
    assert queued_args == (worker, "job-upload", 5)
    assert queued_kwargs.pop("job_timeout") == 3300
    assert queued_kwargs["video_bytes"] == video_bytes
    video = Path("data/job-upload/video.mp4")

    with (
        patch("app.queue.jobs.put_object") as upload,
        patch("app.queue.jobs.get_object") as download,
        patch("app.queue.jobs.subprocess.run") as run,
        patch("app.queue.jobs.prepare_artifacts"),
        patch("app.queue.jobs.publish_artifacts"),
        patch("app.queue.jobs.cleanup_published_artifacts") as cleanup,
    ):
        def verify_video(*args, **kwargs):
            """Require successful S3 upload and a local video before COLMAP."""
            upload.assert_called_once_with("job-upload/video.mp4", video_bytes)
            assert video.read_bytes() == video_bytes

        run.side_effect = verify_video
        result = queued_args[0](*queued_args[1:], **queued_kwargs)

    assert result["reconstruction"] == mode
    assert run.call_count == (2 if mode == "dense" else 1)
    download.assert_not_called()
    cleanup.assert_called_once()


@pytest.mark.parametrize("worker", [process_sparse_job, run_dense_reconstruction])
def test_video_upload_failure_stops_worker(tmp_path, monkeypatch, worker):
    """Fail the job before COLMAP or publication when S3 rejects the video."""
    monkeypatch.chdir(tmp_path)
    with (
        patch("app.queue.jobs.put_object", side_effect=RuntimeError("S3 down")),
        patch("app.queue.jobs.get_object") as download,
        patch("app.queue.jobs.subprocess.run") as run,
        patch("app.queue.jobs.prepare_artifacts") as prepare,
        patch("app.queue.jobs.publish_artifacts") as publish,
        patch("app.queue.jobs.cleanup_published_artifacts") as cleanup,
    ):
        with pytest.raises(RuntimeError, match="S3 down"):
            worker("job-upload", 5, video_bytes=b"video-bytes")
    for mock in (download, run, prepare, publish, cleanup):
        mock.assert_not_called()


def test_video_bytes_cannot_be_combined_with_sparse_reuse():
    """Reject new video data when processing retained sparse results."""
    queue = MagicMock()
    with pytest.raises(ValueError, match="cannot be combined"):
        enqueue_reconstruction(
            "job", None, "dense", "SIFT", queue,
            from_sparse=True, video_bytes=b"video-bytes",
        )
    queue.enqueue.assert_not_called()
    with pytest.raises(ValueError, match="cannot be combined"):
        run_dense_reconstruction(
            "job", None, from_sparse=True, video_bytes=b"video-bytes",
        )


def test_run_sparse_reconstruction_missing_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    job_id = "missing-job"
    monkeypatch.setattr("app.queue.jobs.get_object", lambda key, destination: None)

    with pytest.raises(FileNotFoundError, match="Video not found"):
        run_sparse_reconstruction(job_id, strides=5)


@pytest.mark.parametrize("algorithm", ["SIFT", "ORB", "AKAZE"])
def test_run_sparse_reconstruction_invokes_cli(tmp_path, monkeypatch, algorithm):
    monkeypatch.chdir(tmp_path)
    job_id = "job-1"
    video_dir = Path("data") / job_id
    video_dir.mkdir(parents=True)
    (video_dir / "video.mp4").write_bytes(b"fake-video")

    with patch("app.queue.jobs.subprocess.run") as run_mock:
        run_mock.return_value = MagicMock(returncode=0)
        result = run_sparse_reconstruction(
            job_id, strides=15, feature_extractor_algorithm=algorithm
        )

    assert result == {
        "job_id": job_id,
        "video_path": "data/job-1/video.mp4",
        "output_path": "data/job-1/frames",
        "reconstruction": "sparse",
    }
    args = run_mock.call_args.args[0]
    assert args[1:3] == ["-m", "app.reconstruction"]
    assert "colmap-sparse" in args
    assert "--video_path" in args
    assert "data/job-1/video.mp4" in args
    assert "--output_path" in args
    assert "data/job-1/frames" in args
    assert "--strides" in args
    assert "15" in args
    assert args[args.index("--feature_extractor_algorithm") + 1] == algorithm
    assert run_mock.call_args.kwargs["check"] is True


@pytest.mark.parametrize("algorithm", ["SIFT", "ORB", "AKAZE"])
def test_run_dense_reconstruction_runs_sparse_then_dense(
    tmp_path, monkeypatch, algorithm
):
    monkeypatch.chdir(tmp_path)
    job_id = "job-dense"
    video_dir = Path("data") / job_id
    video_dir.mkdir(parents=True)
    (video_dir / "video.mp4").write_bytes(b"fake-video")

    with patch("app.queue.jobs.time.monotonic", side_effect=[10.0, 12.5]), patch(
        "app.queue.jobs.subprocess.run"
    ) as run_mock, patch(
        "app.queue.jobs.prepare_artifacts"
    ) as prepare_mock, patch(
        "app.queue.jobs.publish_artifacts"
    ) as publish_mock:
        run_mock.return_value = MagicMock(returncode=0)
        prepare_mock.return_value = Path("data/job-dense/artifacts/summary.json")
        result = run_dense_reconstruction(
            job_id, strides=8, feature_extractor_algorithm=algorithm
        )

    assert result == {
        "job_id": job_id,
        "video_path": "data/job-dense/video.mp4",
        "output_path": "data/job-dense/frames",
        "reconstruction": "dense",
    }
    assert run_mock.call_count == 2
    sparse_args = run_mock.call_args_list[0].args[0]
    dense_args = run_mock.call_args_list[1].args[0]
    assert "colmap-sparse" in sparse_args
    assert "8" in sparse_args
    assert sparse_args[
        sparse_args.index("--feature_extractor_algorithm") + 1
    ] == algorithm
    assert "colmap-dense" in dense_args
    assert "--images_path" in dense_args
    assert "data/job-dense/frames" in dense_args
    assert not (tmp_path / video_dir / "video.mp4").exists()
    artifact_args = prepare_mock.call_args.args
    assert artifact_args[:4] == (video_dir, job_id, algorithm, 8)
    assert datetime.fromisoformat(artifact_args[4]).tzinfo == timezone.utc
    assert artifact_args[5] == 2.5
    publish_mock.assert_called_once_with(prepare_mock.return_value)


def test_sparse_job_prepares_artifacts_after_pipeline(tmp_path, monkeypatch):
    """Prepare sparse artifacts only after the pipeline returns successfully."""
    monkeypatch.chdir(tmp_path)
    with patch("app.queue.jobs.time.monotonic", side_effect=[2.0, 5.0]), patch(
        "app.queue.jobs.run_sparse_reconstruction"
    ) as run_mock, patch(
        "app.queue.jobs.prepare_artifacts"
    ) as prepare_mock, patch(
        "app.queue.jobs.publish_artifacts"
    ) as publish_mock:
        run_mock.return_value = {"job_id": "job-sparse"}
        prepare_mock.return_value = Path("data/job-sparse/artifacts/summary.json")
        result = process_sparse_job("job-sparse", 5, "ORB")

    assert result == {"job_id": "job-sparse"}
    artifact_args = prepare_mock.call_args.args
    assert artifact_args[:4] == (
        Path("data/job-sparse"), "job-sparse", "ORB", 5,
    )
    assert datetime.fromisoformat(artifact_args[4]).tzinfo == timezone.utc
    assert artifact_args[5] == 3.0
    publish_mock.assert_called_once_with(prepare_mock.return_value)


@pytest.mark.parametrize("worker", [process_sparse_job, run_dense_reconstruction])
@pytest.mark.parametrize("failed_step", ["prepare", "publish"])
def test_job_failure_retains_local_files(
    tmp_path, monkeypatch, worker, failed_step,
):
    """Propagate preparation or publication failures without local cleanup."""
    monkeypatch.chdir(tmp_path)
    job_root = Path("data/job-failed")
    files = [
        job_root / "video.mp4",
        job_root / "colmap/database.db",
        job_root / "frames/frame.jpg",
        job_root / "colmap/reconstructed.glb",
        job_root / "artifacts/database.db",
        job_root / "artifacts/features.tar",
        job_root / "artifacts/summary.json",
    ]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"retained")
    sparse_result = {
        "job_id": "job-failed",
        "output_path": str(job_root / "frames"),
    }

    with patch("app.queue.jobs.run_sparse_reconstruction") as sparse, patch(
        "app.queue.jobs.subprocess.run"
    ), patch("app.queue.jobs.prepare_artifacts") as prepare, patch(
        "app.queue.jobs.publish_artifacts"
    ) as publish:
        sparse.return_value = sparse_result
        prepare.return_value = job_root / "artifacts/summary.json"
        if failed_step == "prepare":
            prepare.side_effect = RuntimeError("preparation failed")
        else:
            publish.side_effect = RuntimeError("publication failed")

        with pytest.raises(RuntimeError, match="failed"):
            worker("job-failed", 5, "ORB")

    assert all(path.is_file() for path in files)
    if failed_step == "prepare":
        publish.assert_not_called()
    else:
        publish.assert_called_once_with(job_root / "artifacts/summary.json")


@pytest.mark.parametrize("worker", [process_sparse_job, run_dense_reconstruction])
@pytest.mark.parametrize("algorithm", ["SIFT", "ORB", "AKAZE"])
def test_success_removes_published_files_and_keeps_outputs(
    tmp_path, monkeypatch, worker, algorithm,
):
    """Clean local database, feature files, and artifacts after publication."""
    monkeypatch.chdir(tmp_path)
    job_root = Path("data/job-complete")
    video = job_root / "video.mp4"
    database = job_root / "colmap/database.db"
    model = job_root / "colmap/reconstructed.glb"
    frame = job_root / "frames/frame.jpg"
    summary = job_root / "artifacts/summary.json"
    snapshot = job_root / "artifacts/database.db"
    archive = job_root / "artifacts/features.tar"
    feature = job_root / "colmap/features" / algorithm.lower() / "frame.npz"
    for path in (video, database, model, frame, summary, snapshot, archive):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"local")
    if algorithm != "SIFT":
        feature.parent.mkdir(parents=True)
        feature.write_bytes(b"npz")

    with patch("app.queue.jobs.run_sparse_reconstruction") as sparse, patch(
        "app.queue.jobs.subprocess.run"
    ), patch("app.queue.jobs.prepare_artifacts", return_value=summary), patch(
        "app.queue.jobs.publish_artifacts"
    ) as publish:
        sparse.return_value = {
            "job_id": "job-complete", "output_path": str(job_root / "frames"),
        }
        worker("job-complete", 5, algorithm)

    publish.assert_called_once_with(summary)
    assert not video.exists()
    assert not database.exists()
    assert not (job_root / "artifacts").exists()
    assert not feature.exists()
    assert model.is_file()
    assert frame.is_file()


def test_enqueue_reconstruction_sparse_uses_queue():
    """Enqueue a SIFT sparse job on the supplied queue."""
    fake_queue = MagicMock()
    fake_job = MagicMock(name="job")
    fake_queue.enqueue.return_value = fake_job

    job = enqueue_reconstruction(
        "uuid-1",
        strides=10,
        reconstruction="sparse",
        feature_extractor_algorithm="SIFT",
        queue=fake_queue,
    )

    assert job is fake_job
    fake_queue.enqueue.assert_called_once_with(
        process_sparse_job,
        "uuid-1",
        10,
        feature_extractor_algorithm="SIFT",
        job_timeout=DEFAULT_SETTINGS.job_timeout,
    )


def test_enqueue_reconstruction_dense_uses_queue():
    """Enqueue a SIFT dense job on the supplied queue."""
    fake_queue = MagicMock()
    fake_job = MagicMock(name="job")
    fake_queue.enqueue.return_value = fake_job

    job = enqueue_reconstruction(
        "uuid-dense",
        strides=5,
        reconstruction="dense",
        feature_extractor_algorithm="SIFT",
        queue=fake_queue,
    )

    assert job is fake_job
    fake_queue.enqueue.assert_called_once_with(
        run_dense_reconstruction,
        "uuid-dense",
        5,
        feature_extractor_algorithm="SIFT",
        from_sparse=False,
        job_timeout=DEFAULT_SETTINGS.job_timeout,
    )


def test_enqueue_reconstruction_rejects_invalid_mode():
    """Reject an unsupported mode with a valid feature algorithm."""
    with pytest.raises(ValueError, match="Unsupported reconstruction"):
        enqueue_reconstruction(
            "uuid-x", strides=5, reconstruction="mesh",
            feature_extractor_algorithm="SIFT",
        )


def test_enqueue_reconstruction_creates_queue_when_omitted():
    """Create a queue when enqueuing a SIFT job without one."""
    fake_queue = MagicMock()
    fake_job = MagicMock(name="job")
    fake_queue.enqueue.return_value = fake_job

    with patch("app.queue.jobs.get_queue", return_value=fake_queue) as get_queue:
        job = enqueue_reconstruction(
            "uuid-2", strides=5, reconstruction="sparse",
            feature_extractor_algorithm="SIFT",
        )

    get_queue.assert_called_once_with()
    fake_queue.enqueue.assert_called_once_with(
        process_sparse_job,
        "uuid-2",
        5,
        feature_extractor_algorithm="SIFT",
        job_timeout=DEFAULT_SETTINGS.job_timeout,
    )
    assert job is fake_job


@pytest.mark.parametrize("algorithm", ["SIFT", "ORB", "AKAZE"])
@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_enqueue_passes_algorithm_to_worker(algorithm, mode):
    """Preserve the selected algorithm in the serialized worker arguments."""
    queue = MagicMock()
    enqueue_reconstruction(
        "job", 5, mode, queue=queue, feature_extractor_algorithm=algorithm
    )
    assert queue.enqueue.call_args.kwargs["feature_extractor_algorithm"] == algorithm
    assert queue.enqueue.call_args.kwargs["job_timeout"] == DEFAULT_SETTINGS.job_timeout


def test_enqueue_rejects_invalid_algorithm():
    """Reject invalid feature algorithms before creating a queued job."""
    queue = MagicMock()
    with pytest.raises(ValueError, match="Unsupported feature algorithm"):
        enqueue_reconstruction(
            "job", 5, "sparse", queue=queue, feature_extractor_algorithm="SURF"
        )
    queue.enqueue.assert_not_called()


@pytest.mark.parametrize("algorithm", ["SIFT", "ORB", "AKAZE"])
def test_dense_reuses_cleaned_sparse_workspace(
    sparse_workspace, monkeypatch, algorithm,
):
    """Reuse sparse outputs after publication removed its inputs."""
    data_dir, job_id = sparse_workspace
    settings = Settings(data_directory=data_dir, job_timeout=3300)
    monkeypatch.setattr("app.queue.jobs.get_settings", lambda: settings)
    job_root = data_dir / job_id

    def create_dense_output(*args, **kwargs):
        """Simulate the dense CLI exporting its GLB model."""
        (job_root / "colmap/fused.glb").write_bytes(b"dense-model")

    with (
        patch("app.queue.jobs.run_sparse_reconstruction") as sparse,
        patch("app.queue.jobs.get_object") as download,
        patch(
            "app.queue.jobs.subprocess.run", side_effect=create_dense_output,
        ) as run,
        patch("app.queue.jobs.prepare_artifacts") as prepare,
        patch("app.queue.jobs.publish_artifacts") as publish,
        patch("app.queue.jobs.cleanup_published_artifacts") as cleanup,
    ):
        result = run_dense_reconstruction(
            job_id, None, algorithm, from_sparse=True,
        )
    assert result == {
        "job_id": job_id,
        "video_path": str(job_root / "video.mp4"),
        "output_path": str(job_root / "frames"),
        "reconstruction": "dense",
    }
    assert run.call_count == 1
    assert run.call_args.args[0][-3:] == [
        "colmap-dense", "--images_path", str(job_root / "frames"),
    ]
    assert run.call_args.kwargs == {"check": True}
    for mock in (sparse, download, prepare, publish, cleanup):
        mock.assert_not_called()
    assert (job_root / "frames/frame_0.jpg").is_file()
    assert (job_root / "colmap/reconstructed.glb").is_file()
    assert not (job_root / "colmap/database.db").exists()


@pytest.mark.parametrize("failure", ["missing", "empty", "subprocess"])
def test_dense_reuse_failure_retains_sparse_inputs(
    sparse_workspace, monkeypatch, failure,
):
    """Fail the RQ job if dense processing fails to produce a usable output."""
    data_dir, job_id = sparse_workspace
    monkeypatch.setattr(
        "app.queue.jobs.get_settings",
        lambda: Settings(data_directory=data_dir),
    )
    job_root = data_dir / job_id
    if failure == "empty":
        (job_root / "colmap/fused.glb").touch()
    error = subprocess.CalledProcessError(1, "colmap")
    with patch("app.queue.jobs.subprocess.run") as run:
        if failure == "subprocess":
            run.side_effect = error
        expected = (
            subprocess.CalledProcessError
            if failure == "subprocess" else FileNotFoundError
        )
        with pytest.raises(expected):
            run_dense_reconstruction(job_id, None, from_sparse=True)
    assert (job_root / "frames/frame_0.jpg").is_file()
    assert (job_root / "colmap/reconstructed.glb").is_file()


def test_dense_worker_revalidates_inputs(sparse_workspace, monkeypatch):
    """Reject inputs removed after the API originally accepted the job."""
    data_dir, job_id = sparse_workspace
    monkeypatch.setattr(
        "app.queue.jobs.get_settings",
        lambda: Settings(data_directory=data_dir),
    )
    (data_dir / job_id / "colmap/sparse/2/cameras.bin").unlink()
    with patch("app.queue.jobs.subprocess.run") as run:
        with pytest.raises(ValueError, match="cameras.bin"):
            run_dense_reconstruction(job_id, None, from_sparse=True)
    run.assert_not_called()


def test_enqueue_dense_reuse_passes_flag():
    """Serialize sparse reuse with the existing 55-minute queue timeout."""
    queue = MagicMock()
    enqueue_reconstruction(
        "job", None, "dense", "ORB", queue, from_sparse=True,
    )
    queue.enqueue.assert_called_once_with(
        run_dense_reconstruction, "job", None,
        feature_extractor_algorithm="ORB", from_sparse=True, job_timeout=3300,
    )


def test_enqueue_rejects_sparse_reuse_for_sparse_job():
    """Prevent the dense-only flag from reaching a sparse worker."""
    queue = MagicMock()
    with pytest.raises(ValueError, match="only supported for dense"):
        enqueue_reconstruction(
            "job", 5, "sparse", "SIFT", queue, from_sparse=True,
        )
    queue.enqueue.assert_not_called()


@pytest.mark.parametrize("strides", [None, 0, -1])
def test_full_dense_processing_requires_positive_strides(strides):
    """Reject missing or invalid frame intervals before full processing."""
    with pytest.raises(ValueError, match="Positive strides"):
        run_dense_reconstruction("job", strides)
    with pytest.raises(ValueError, match="Positive strides"):
        enqueue_reconstruction("job", strides, "dense", "SIFT")


def test_dense_reuse_rejects_invalid_algorithm():
    """Validate algorithm metadata even when feature extraction is skipped."""
    with pytest.raises(ValueError, match="Unsupported feature algorithm"):
        run_dense_reconstruction("job", None, "SURF", from_sparse=True)


@pytest.mark.parametrize("status", ["queued", "started"])
@pytest.mark.parametrize("mode,worker", [
    ("dense", run_dense_reconstruction), ("sparse", process_sparse_job),
])
def test_enqueue_returns_existing_active_job(status, mode, worker):
    """Reuse the RQ ID for the same reconstruction instead of adding work."""
    queue = MagicMock()
    existing = MagicMock(
        args=("same-job", 5),
        func_name=f"app.queue.jobs.{worker.__name__}",
    )
    existing.get_status.return_value = status
    queue.get_job_ids.return_value = ["rq-existing"] if status == "queued" else []
    queue.started_job_registry.get_job_ids.return_value = (
        ["rq-existing"] if status == "started" else []
    )
    queue.fetch_job.return_value = existing

    result = enqueue_reconstruction("same-job", 5, mode, "SIFT", queue)

    assert result is existing
    queue.enqueue.assert_not_called()
    queue.get_job_ids.assert_called_once_with()
    queue.started_job_registry.get_job_ids.assert_called_once_with(cleanup=False)
    queue.connection.lock.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("status", [
    "finished", "failed", "canceled", "stopped", None,
])
def test_enqueue_allows_retry_after_inactive_job(status):
    """Ignore inactive jobs still present in a queue or registry snapshot."""
    queue = MagicMock()
    existing = MagicMock(
        args=("same-job", None),
        func_name="app.queue.jobs.run_dense_reconstruction",
    )
    existing.get_status.return_value = status
    queue.get_job_ids.return_value = ["rq-old"]
    queue.fetch_job.return_value = existing

    result = enqueue_reconstruction(
        "same-job", None, "dense", "SIFT", queue, from_sparse=True,
    )

    assert result is queue.enqueue.return_value
    queue.enqueue.assert_called_once()


@pytest.mark.parametrize("args,worker", [
    (("other-job", None), "run_dense_reconstruction"),
    (("same-job", 5), "process_sparse_job"),
])
def test_enqueue_distinguishes_reconstruction_and_mode(args, worker):
    """Do not reuse work for a different reconstruction or pipeline mode."""
    queue = MagicMock()
    existing = MagicMock(args=args, func_name=f"app.queue.jobs.{worker}")
    existing.get_status.return_value = "queued"
    queue.get_job_ids.return_value = ["rq-other"]
    queue.fetch_job.return_value = existing

    enqueue_reconstruction(
        "same-job", None, "dense", "SIFT", queue, from_sparse=True,
    )
    queue.enqueue.assert_called_once()


def test_active_jobs_deduplicates_snapshots_and_skips_missing_records():
    """Handle a job moving to started and another expiring during inspection."""
    queue = MagicMock()
    active = MagicMock(
        args=("job", None),
        func_name="app.queue.jobs.run_dense_reconstruction",
    )
    active.get_status.return_value = "started"
    unrelated = MagicMock(args=("job",), func_name="other.task")
    no_args = MagicMock(
        args=(), func_name="app.queue.jobs.run_dense_reconstruction",
    )
    queue.get_job_ids.return_value = ["active", "missing", "other", "empty"]
    queue.started_job_registry.get_job_ids.return_value = ["active"]
    queue.fetch_job.side_effect = [active, None, unrelated, no_args]

    with patch("app.queue.jobs.get_queue", return_value=queue):
        assert get_active_reconstruction_jobs() == [active]
    assert queue.fetch_job.call_count == 4


def test_enqueue_reuses_job_being_picked_up_by_worker():
    """Include work dequeued but not yet registered as started by RQ."""
    queue = MagicMock()
    existing = MagicMock(
        args=("same-job", None),
        func_name="app.queue.jobs.run_dense_reconstruction",
    )
    existing.get_status.return_value = "queued"
    queue.get_job_ids.return_value = []
    queue.intermediate_queue.get_job_ids.return_value = ["rq-pending-start"]
    queue.started_job_registry.get_job_ids.return_value = []
    queue.fetch_job.return_value = existing

    result = enqueue_reconstruction(
        "same-job", None, "dense", "SIFT", queue, from_sparse=True,
    )

    assert result is existing
    queue.enqueue.assert_not_called()
    existing.get_status.assert_called_once_with(refresh=False)


def test_simultaneous_enqueue_requests_share_one_job():
    """Serialize concurrent callers so the second observes the first enqueue."""
    queue = MagicMock(name="queue")
    queue.name = "test-queue"
    queue.connection.lock.return_value = Lock()
    queue.started_job_registry.get_job_ids.return_value = []
    existing = MagicMock(
        args=("same-job", None),
        func_name="app.queue.jobs.run_dense_reconstruction",
    )
    existing.get_status.return_value = "queued"
    ids = []
    queue.get_job_ids.side_effect = lambda: list(ids)
    queue.fetch_job.return_value = existing

    def add_job(*args, **kwargs):
        """Make the queued job visible to subsequent inspections."""
        ids.append("rq-new")
        return existing

    queue.enqueue.side_effect = add_job
    ready = Barrier(2)

    def request_job():
        """Start both enqueue requests together."""
        ready.wait(timeout=5)
        return enqueue_reconstruction(
            "same-job", None, "dense", "SIFT", queue, from_sparse=True,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(request_job) for _ in range(2)]
        results = [future.result(timeout=5) for future in futures]

    assert results == [existing, existing]
    queue.enqueue.assert_called_once()
    assert queue.connection.lock.call_count == 2
    queue.connection.lock.assert_called_with(
        "test-queue:enqueue:dense:same-job", timeout=30, blocking_timeout=5,
    )


def test_enqueue_lock_failure_does_not_enqueue():
    """Propagate lock contention instead of adding an unchecked duplicate."""
    queue = MagicMock()
    queue.connection.lock.return_value.__enter__.side_effect = LockError("busy")
    with pytest.raises(LockError):
        enqueue_reconstruction(
            "same-job", None, "dense", "SIFT", queue, from_sparse=True,
        )
    queue.enqueue.assert_not_called()
