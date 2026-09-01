"""
FastAPI server for anti-spoofing inference.

Provides REST API endpoints for audio upload and spoof detection.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import argparse
from contextlib import asynccontextmanager
from typing import Optional

from .models import PredictResponse, HealthResponse, ErrorResponse
from .inference import InferenceEngine
from .middleware import RateLimiter, AudioValidator


# Global state
inference_engine: Optional[InferenceEngine] = None
rate_limiter = RateLimiter(requests_per_minute=100)
audio_validator = AudioValidator()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    global inference_engine
    try:
        from models.baseline import MLPBaseline
        default_model = MLPBaseline(input_size=64000)
        inference_engine = InferenceEngine(model=default_model)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load model on startup: {e}")
        inference_engine = None
    yield
    # Cleanup on shutdown if necessary
    inference_engine = None


# Initialize FastAPI app
app = FastAPI(
    title="AI Voice Deepfake Shield API",
    description="Detect AI-generated (TTS/voice-cloned) speech vs real human speech",
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        model_loaded=inference_engine is not None,
        message="Service is running",
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    }
)
async def predict(
    request: Request,
    audio: UploadFile = File(...),
    threshold: Optional[float] = None,
):
    """
    Predict if audio is spoofed or bona-fide.
    """
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not rate_limiter.allow_request(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    try:
        audio_data = await audio.read()
        if not audio_validator.validate(audio_data, audio.filename or "audio.wav"):
            raise HTTPException(status_code=400, detail="Invalid audio file")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading audio: {str(e)}")
    
    try:
        spoof_prob, label = inference_engine.predict_from_file_bytes(
            audio_data,
            filename=audio.filename or "audio.wav",
            threshold=threshold or 0.5
        )
        
        return PredictResponse(
            spoof_probability=spoof_prob,
            label=label,
            confidence=max(spoof_prob, 1 - spoof_prob),
            threshold=threshold or 0.5,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.post("/predict-batch", response_model=list)
async def predict_batch(
    request: Request,
    files: list[UploadFile] = File(...),
):
    """
    Batch prediction for multiple audio files.
    """
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    responses = []
    for file in files:
        audio_bytes = await file.read()
        if audio_validator.validate(audio_bytes, file.filename or "audio.wav"):
            spoof_prob, label = inference_engine.predict_from_file_bytes(
                audio_bytes,
                filename=file.filename or "audio.wav",
            )
            responses.append(PredictResponse(
                spoof_probability=spoof_prob,
                label=label,
                confidence=max(spoof_prob, 1 - spoof_prob),
            ))
    return responses



@app.get("/info")
async def get_info():
    """Get information about the model and configuration."""
    return {
        "name": "AI Voice Deepfake Shield",
        "version": "0.1.0",
        "description": "Detect AI-generated speech",
        "supported_formats": ["wav", "mp3", "m4a", "flac"],
        "audio_duration_limits": {
            "min": 0.5,
            "max": 30.0,
        },
        "rate_limit": "100 requests per minute",
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler."""
    err = ErrorResponse(
        error=str(exc.detail),
        status_code=exc.status_code,
    )
    content = err.model_dump() if hasattr(err, "model_dump") else err.dict()
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
    )


def main():
    """Main entry point for FastAPI server."""
    parser = argparse.ArgumentParser(
        description="Run anti-spoofing inference server"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run on",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker processes",
    )
    
    args = parser.parse_args()
    
    # TODO: Implement main
    # - Store model path in global or configuration
    # - Start uvicorn server
    # - Handle graceful shutdown
    
    uvicorn.run(
        "api.app:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=False,
    )


if __name__ == "__main__":
    main()
