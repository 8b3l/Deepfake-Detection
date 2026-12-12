
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from processor import classify_video, AnalysisError, MODEL_PATH

app = FastAPI(
    title="Deepfake Detection API",
    version="1.0.0"
)

MAX_SIZE = 50 * 1024 * 1024


@app.get("/")
def home():
    return {"message": "Deepfake Detection API"}


@app.get("/health")
def health():
    return {
        "status": "running",
        "model_file_exists": MODEL_PATH.is_file()
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(
            status_code=415,
            detail="Unsupported video format"
        )

    if file.size is not None and file.size > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Video exceeds 50 MiB"
        )

    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model file is missing"
        )

    with TemporaryDirectory() as temp_dir:

        video_path = Path(temp_dir) / f"video{suffix}"

        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        try:
            result = classify_video(video_path)

        except AnalysisError as error:
            raise HTTPException(
                status_code=500,
                detail=str(error)
            ) from error

        return {
            "filename": file.filename,
            "prediction": result.label,
            "fake_score": result.fake_score,
            "sampled_frames": result.sampled_frames
        }
