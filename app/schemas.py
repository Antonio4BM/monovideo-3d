"""Pydantic schemas shared by the API routes."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class DenseReconstructionRequest(BaseModel):
    """Options for a dense job using sparse inputs or the S3 video."""

    job_id: uuid.UUID
    feature_extractor_algorithm: Literal["SIFT", "ORB", "AKAZE"]
    from_sparse: bool
    strides: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_full_pipeline_strides(self) -> "DenseReconstructionRequest":
        """Require a frame interval when the sparse pipeline will run.

        Returns:
            DenseReconstructionRequest: The validated request.

        Raises:
            ValueError: If a full reconstruction has no frame interval.
        """
        if not self.from_sparse and self.strides is None:
            raise ValueError("strides is required when from_sparse is false")
        return self
