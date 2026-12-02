"""Background jobs that run the reconstruction pipeline."""

import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from rq import Queue
from rq.job import Job

from app.pipeline.tools import validate_sparse_inputs
from app.queue.artifacts import cleanup_published_artifacts, prepare_artifacts
from app.queue.connection import get_queue
from app.queue.publish import publish_artifacts
from app.s3 import get_object, put_object
from app.settings import get_settings

logging.basicConfig(level=logging.INFO)

RECONSTRUCTION_SPARSE = "sparse"
RECONSTRUCTION_DENSE = "dense"
VALID_FEATURE_ALGORITHMS = frozenset({"SIFT", "ORB", "AKAZE"})
VALID_RECONSTRUCTIONS = frozenset({RECONSTRUCTION_SPARSE, RECONSTRUCTION_DENSE})


def build_sparse_paths(job_id: str) -> tuple[str, str]:
    """Build relative video and frames paths for a job UUID.

    Args:
        job_id (str): Upload directory UUID under ``data/``.

    Returns:
        tuple[str, str]: Relative ``video_path`` and ``output_path``.
    """
    base = get_settings().data_directory / job_id
    video_path = str(base / "video.mp4")
    output_path = str(base / "frames")
    return video_path, output_path


def run_sparse_reconstruction(
    job_id: str,
    strides: int,
    feature_extractor_algorithm: str = "SIFT",
    *,
    video_bytes: bytes | None = None,
) -> dict[str, str]:
    """Store an incoming video or download it, then run ``colmap-sparse``.

    Args:
        job_id (str): UUID of the upload directory under ``data/``.
        strides (int): Frame skip interval when extracting frames.
        feature_extractor_algorithm (str): SIFT, ORB, or AKAZE; defaults to SIFT.
        video_bytes (bytes | None): Video to upload to S3 and save locally;
            download the existing S3 video when omitted.

    Returns:
        dict[str, str]: Job id and paths used for video and frames output.

    Raises:
        ValueError: If the feature algorithm is unsupported.
        botocore.exceptions.ClientError: If the S3 upload or download fails.
        OSError: If the local video cannot be written.
        FileNotFoundError: If the video file does not exist.
        subprocess.CalledProcessError: If the reconstruction CLI exits non-zero.
    """
    if feature_extractor_algorithm not in VALID_FEATURE_ALGORITHMS:
        raise ValueError(f"Unsupported feature algorithm: {feature_extractor_algorithm}")
    video_path, output_path = build_sparse_paths(job_id)
    if video_bytes is None:
        get_object(f"{job_id}/video.mp4", Path(video_path))
    else:
        put_object(f"{job_id}/video.mp4", video_bytes)
        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        Path(video_path).write_bytes(video_bytes)
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "app.reconstruction",
            "colmap-sparse",
            "--video_path",
            video_path,
            "--output_path",
            output_path,
            "--strides",
            str(strides),
            "--feature_extractor_algorithm",
            feature_extractor_algorithm,
        ],
        check=True,
    )
    return {
        "job_id": job_id,
        "video_path": video_path,
        "output_path": output_path,
        "reconstruction": RECONSTRUCTION_SPARSE,
    }


def process_sparse_job(
    job_id: str,
    strides: int,
    feature_extractor_algorithm: str = "SIFT",
    *,
    video_bytes: bytes | None = None,
) -> dict[str, str]:
    """Run sparse reconstruction and retain local files on failure.

    Args:
        job_id (str): UUID of the upload directory under ``data/``.
        strides (int): Frame skip interval when extracting frames.
        feature_extractor_algorithm (str): SIFT, ORB, or AKAZE; defaults to SIFT.
        video_bytes (bytes | None): Optional video to upload before processing.

    Returns:
        dict[str, str]: Job metadata including the removed video's original
        path and the retained frames directory.

    Raises:
        ValueError: If the feature algorithm is unsupported.
        botocore.exceptions.ClientError: If the S3 upload or download fails.
        FileNotFoundError: If the downloaded video file does not exist.
        subprocess.CalledProcessError: If the reconstruction CLI exits non-zero.
        OSError: If the local video cannot be written or removed.
    """
    video_path, _ = build_sparse_paths(job_id)
    started = time.monotonic()
    result = run_sparse_reconstruction(
        job_id, strides, feature_extractor_algorithm,
        video_bytes=video_bytes,
    )
    duration = time.monotonic() - started
    completed_at = datetime.now(timezone.utc).isoformat()
    summary_path = prepare_artifacts(
        Path(video_path).parent, job_id, feature_extractor_algorithm,
        strides, completed_at, duration,
    )
    publish_artifacts(summary_path)
    cleanup_published_artifacts(Path(video_path).parent, feature_extractor_algorithm)
    return result


def run_dense_reconstruction(
    job_id: str,
    strides: int | None,
    feature_extractor_algorithm: str = "SIFT",
    from_sparse: bool = False,
    *,
    video_bytes: bytes | None = None,
) -> dict[str, str]:
    """Run dense reconstruction, optionally reusing retained sparse inputs.

    Args:
        job_id (str): UUID of the upload directory under ``data/``.
        strides (int | None): Frame interval; unused for sparse reuse.
        feature_extractor_algorithm (str): SIFT, ORB, or AKAZE; default SIFT.
        from_sparse (bool): Reuse a completed local sparse reconstruction.
        video_bytes (bytes | None): Optional video for full reconstruction;
            cannot be combined with sparse reuse.

    Returns:
        dict[str, str]: Job id, original video path, retained output paths,
        and reconstruction mode.

    Raises:
        ValueError: If the algorithm, strides, or sparse inputs are invalid.
        botocore.exceptions.ClientError: If the S3 upload or download fails.
        FileNotFoundError: If the video, local job, or dense output is missing.
        subprocess.CalledProcessError: If a reconstruction CLI exits non-zero.
        OSError: If the local video cannot be written or removed.
    """
    if feature_extractor_algorithm not in VALID_FEATURE_ALGORITHMS:
        raise ValueError(
            f"Unsupported feature algorithm: {feature_extractor_algorithm}"
        )
    if from_sparse and video_bytes is not None:
        raise ValueError("video_bytes cannot be combined with from_sparse")
    if not from_sparse and (strides is None or strides <= 0):
        raise ValueError(
            "Positive strides are required for full reconstruction"
        )

    video_path, output_path = build_sparse_paths(job_id)
    started = time.monotonic()
    if from_sparse:
        validate_sparse_inputs(get_settings().data_directory, job_id)
        sparse_result = {
            "job_id": job_id,
            "video_path": video_path,
            "output_path": output_path,
        }
    else:
        sparse_result = run_sparse_reconstruction(
            job_id, strides,
            feature_extractor_algorithm=feature_extractor_algorithm,
            video_bytes=video_bytes,
        )
        output_path = sparse_result["output_path"]

    subprocess.run(
        [
            sys.executable,
            "-m",
            "app.reconstruction",
            "colmap-dense",
            "--images_path",
            output_path,
        ],
        check=True,
    )
    if from_sparse:
        fused_path = Path(output_path).parent / "colmap" / "fused.glb"
        if not fused_path.is_file() or fused_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Dense reconstruction output not found: {fused_path}"
            )
        return {**sparse_result, "reconstruction": RECONSTRUCTION_DENSE}

    duration = time.monotonic() - started
    completed_at = datetime.now(timezone.utc).isoformat()
    summary_path = prepare_artifacts(
        Path(video_path).parent, job_id, feature_extractor_algorithm,
        strides, completed_at, duration,
    )
    publish_artifacts(summary_path)
    cleanup_published_artifacts(Path(video_path).parent, feature_extractor_algorithm)
    return {
        **sparse_result,
        "reconstruction": RECONSTRUCTION_DENSE,
    }


def get_active_reconstruction_jobs(queue: Optional[Queue] = None) -> list[Job]:
    """Read queued and running reconstruction jobs without registry cleanup.

    Args:
        queue (Queue | None): Queue to inspect; created if omitted.

    Returns:
        list[Job]: Active sparse and dense jobs, with each RQ ID listed once.
    """
    target_queue = queue or get_queue()
    # Follow the worker's queue-to-intermediate-to-started transition so a
    # job being picked up is still considered active.
    queued_ids = target_queue.get_job_ids()
    intermediate_ids = target_queue.intermediate_queue.get_job_ids()
    running_ids = target_queue.started_job_registry.get_job_ids(cleanup=False)
    job_ids = dict.fromkeys([*queued_ids, *intermediate_ids, *running_ids])
    worker_names = {
        f"{__name__}.process_sparse_job",
        f"{__name__}.run_dense_reconstruction",
    }
    jobs = []
    for queue_job_id in job_ids:
        job = target_queue.fetch_job(queue_job_id)
        if (
            job is not None
            and job.func_name in worker_names
            and job.args
            and job.get_status(refresh=False) in {"queued", "started"}
        ):
            jobs.append(job)
    return jobs


def enqueue_reconstruction(
    job_id: str,
    strides: int | None,
    reconstruction: str,
    feature_extractor_algorithm: str,
    queue: Optional[Queue] = None,
    *,
    from_sparse: bool = False,
    video_bytes: bytes | None = None,
) -> Job:
    """Enqueue a sparse or dense reconstruction job for an upload UUID.

    Args:
        job_id (str): UUID of the upload directory under ``data/``.
        strides (int | None): Frame interval; unused for sparse reuse.
        feature_extractor_algorithm (str): SIFT, ORB, or AKAZE; default SIFT.
        reconstruction (str): Either ``sparse`` or ``dense``.
        queue (Queue | None): Optional RQ queue; created if omitted.
        from_sparse (bool): Reuse sparse inputs for a dense job only.
        video_bytes (bytes | None): Optional video serialized into Redis for
            the worker to upload; cannot be combined with sparse reuse.

    Returns:
        Job: Existing queued/running job for this reconstruction and mode, or
            a new RQ job with a 55-minute ``job_timeout``.

    Raises:
        ValueError: If the mode, algorithm, strides, or reuse flag is invalid.
    """

    if reconstruction not in VALID_RECONSTRUCTIONS:
        raise ValueError(f"Unsupported reconstruction: {reconstruction}")

    if feature_extractor_algorithm not in VALID_FEATURE_ALGORITHMS:
        raise ValueError(
            f"Unsupported feature algorithm: {feature_extractor_algorithm}"
        )

    if from_sparse and reconstruction != RECONSTRUCTION_DENSE:
        raise ValueError(
            "from_sparse is only supported for dense reconstruction"
        )
    if from_sparse and video_bytes is not None:
        raise ValueError("video_bytes cannot be combined with from_sparse")
    if not from_sparse and (strides is None or strides <= 0):
        raise ValueError(
            "Positive strides are required for full reconstruction"
        )

    target_queue = queue or get_queue()
    worker = (
        run_dense_reconstruction
        if reconstruction == RECONSTRUCTION_DENSE
        else process_sparse_job
    )
    worker_kwargs = (
        {"from_sparse": from_sparse}
        if reconstruction == RECONSTRUCTION_DENSE else {}
    )
    if video_bytes is not None:
        worker_kwargs["video_bytes"] = video_bytes
    worker_name = f"{worker.__module__}.{worker.__name__}"
    lock_name = f"{target_queue.name}:enqueue:{reconstruction}:{job_id}"
    with target_queue.connection.lock(
        lock_name, timeout=30, blocking_timeout=5,
    ):
        for existing_job in get_active_reconstruction_jobs(target_queue):
            if (
                existing_job.args[0] == job_id
                and existing_job.func_name == worker_name
            ):
                return existing_job
        return target_queue.enqueue(
            worker,
            job_id,
            strides,
            feature_extractor_algorithm=feature_extractor_algorithm,
            job_timeout=get_settings().job_timeout,
            **worker_kwargs,
        )
