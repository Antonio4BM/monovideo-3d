"""Shared reconstruction workspace fixtures."""

import struct
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def catalog_active_jobs(monkeypatch):
    """Provide active queue jobs to catalog tests without contacting Redis.

    Args:
        monkeypatch (pytest.MonkeyPatch): Test attribute override helper.

    Returns:
        MagicMock: Active reconstruction lookup, initially returning no jobs.
    """
    lookup = MagicMock(return_value=[])
    monkeypatch.setattr(
        "app.reconstruction_catalog.get_active_reconstruction_jobs", lookup,
    )
    return lookup


@pytest.fixture
def sparse_workspace(tmp_path):
    """Create retained sparse files without publication inputs.

    Args:
        tmp_path (Path): Isolated pytest directory.

    Returns:
        tuple[Path, str]: Data directory and reconstruction UUID.
    """
    job_id = "11111111-1111-1111-1111-111111111111"
    job_root = tmp_path / job_id
    frame = job_root / "frames" / "frame_0.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"jpeg")
    images = job_root / "colmap" / "images"
    images.mkdir(parents=True)
    (images / frame.name).symlink_to(frame)
    model = job_root / "colmap" / "sparse" / "2"
    model.mkdir(parents=True)
    for filename in ("cameras.bin", "images.bin", "points3D.bin"):
        (model / filename).write_bytes(struct.pack("<Q", 1))
    (job_root / "colmap" / "reconstructed.glb").write_bytes(b"sparse-model")
    return tmp_path, job_id
