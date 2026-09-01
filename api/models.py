"""Pydantic models for FastAPI request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional


class PredictRequest(BaseModel):
    """Request model for prediction endpoint."""
    
    # File will be uploaded via multipart form, so no field needed here
    pass


class PredictResponse(BaseModel):
    """Response model for prediction endpoint."""
    
    spoof_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of spoofing (0.0 = bona-fide, 1.0 = spoof)"
    )
    label: str = Field(
        ...,
        description="Predicted label: 'bona-fide' or 'spoof'"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score (distance from 0.5)"
    )
    threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Decision threshold used"
    )
    language: Optional[str] = Field(
        default=None,
        description="Detected language (if applicable)"
    )


class HealthResponse(BaseModel):
    """Response model for health check."""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    message: Optional[str] = Field(default=None, description="Additional message")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    
    error: str = Field(..., description="Error message")
    status_code: int = Field(..., description="HTTP status code")
    details: Optional[str] = Field(default=None, description="Additional details")
