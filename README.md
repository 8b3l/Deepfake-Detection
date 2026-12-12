
# Deepfake Detection

A deep learning application for preliminary video deepfake detection, available as a desktop application and a containerized REST API.

![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-FF6F00)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-green)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)

[Docker Hub](https://hub.docker.com/r/ammarbassam/deepfake-detection) |
[Model Release](https://github.com/8b3l/Deepfake-Detection/releases/tag/v1.0.0)

## Overview

This project uses a ResNet50 + GRU architecture to analyze
video frames for signs of facial manipulation.

Originally developed as a desktop application, the project
was extended with a FastAPI REST API, Docker containerization,
and automated regression testing through GitHub Actions.

## Features

- Desktop application using CustomTkinter.
- Video preprocessing using OpenCV.
- Deep learning inference using TensorFlow and Keras.
- REST API with interactive Swagger documentation.
- Temporary video file processing.
- File extension and upload size checks.
- Legacy Keras model compatibility.
- Docker image distribution through Docker Hub.
- Automated regression tests on Python 3.11 and 3.13.
- Evaluation tools for labeled video datasets.

## System Architecture

```mermaid
flowchart TD
    A[Desktop Application] --> C[Video Processing]
    B[FastAPI REST API] --> C
    C --> D[OpenCV Frame Sampling]
    D --> E[ResNet50 Feature Extraction]
    E --> F[GRU Temporal Analysis]
    F --> G[Model Score]
    G --> H[Preliminary Real or Fake Classification]
```

## Quick Start with Docker

Docker must be installed and running.

### 1. Pull the published image

```bash
docker pull ammarbassam/deepfake-detection:v1.0
```

### 2. Run the container

```bash
docker run -d -p 127.0.0.1:8000:8000 --name deepfake-api ammarbassam/deepfake-detection:v1.0
```

### 3. Open the interactive API

http://localhost:8000/docs

Select POST /predict, click Try it out, upload a video,
and click Execute.

The published v1.0 image includes the trained model and
its runtime dependencies. The latest GitHub source includes
an additional Keras loading fix not yet published in v1.0.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Service information |
| GET | /health | Service status and model file existence |
| POST | /predict | Upload and analyze a video |
| GET | /docs | Interactive Swagger UI |
| GET | /redoc | API documentation |

### Example Response

```json
{
  "filename": "sample.mp4",
  "prediction": "real",
  "fake_score": 0.0194,
  "sampled_frames": 16
}
```

The response above is illustrative. The score is not a
calibrated probability of manipulation.

The API supports MP4, AVI, MOV, and MKV extensions,
with a configured upload limit of 50 MiB.

## Local Installation

### Windows PowerShell

```powershell
git clone https://github.com/8b3l/Deepfake-Detection.git
cd Deepfake-Detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download [Model.keras (280 MiB)](https://github.com/8b3l/Deepfake-Detection/releases/download/v1.0.0/Model.keras)
and place it in the project root.

If Windows reports a path-length error during installation,
clone the project into a shorter directory such as C:\src.

### Run the Desktop Application

```powershell
.\.venv\Scripts\python.exe app.py
```

Select a video and click Start Analysis.

### Run the REST API

```powershell
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart
.\.venv\Scripts\python.exe -m uvicorn api:app --reload
```

Open http://localhost:8000/docs.

## Build the Docker Image from Source

Make sure Model.keras exists in the project root.

```bash
docker build -t deepfake-detection:local .
docker run -d -p 127.0.0.1:8000:8000 deepfake-detection:local
```

## Model Architecture

| Component | Description |
|-----------|-------------|
| Framework | TensorFlow / Keras |
| CNN Backbone | ResNet50 |
| Temporal Model | GRU |
| Input Resolution | 224 x 224 |
| Sequence Length | 16 frames |
| Output | Single sigmoid score |
| Decision Threshold | 0.5 (provisional) |

The current preprocessing pipeline samples every fifth
frame from the first 76 frames at most.

Frames are converted to RGB, resized to 224 x 224,
and normalized to the range 0–1.

Short sequences are padded by repeating the last
sampled frame.

## Model Evaluation

Create a CSV manifest containing labeled videos:

```csv
path,label
videos/clip-01.mp4,real
videos/clip-02.mp4,fake
```

Run:

```powershell
.\.venv\Scripts\python.exe evaluate.py evaluation.csv
```

The evaluation report includes:

- Confusion matrix.
- Precision.
- Recall.
- F1-score.
- False-positive rate.

Use independent test data and separate validation data
when selecting the classification threshold. Keep source
videos, their derivatives, and known identities grouped
by dataset split to prevent data leakage.

## Automated Testing

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

GitHub Actions runs regression tests on Python 3.11 and 3.13.

The tests cover inference behavior, invalid video handling,
model loading, weight preservation, and evaluation logic.

## Project Structure

```text
Deepfake-Detection/
├── .github/workflows/
├── tests/
├── api.py
├── app.py
├── processor.py
├── evaluate.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-api.txt
└── README.md
```

Model.keras is available separately through GitHub Releases.

## Current Limitations

- The current model samples only the beginning of the video.
- Facial regions are not explicitly detected or aligned.
- Audio manipulation is not analyzed.
- Training data provenance and label mapping are not
  fully documented.
- Model scores are not calibrated probabilities.
- Generalization performance requires independent evaluation.
- The API is intended for local experimentation and requires
  additional security controls before public hosting.

Results should be treated as preliminary assessments,
not definitive evidence of manipulation.

## Roadmap

- [x] Desktop application
- [x] Deep learning inference pipeline
- [x] FastAPI REST API
- [x] Docker containerization
- [x] Docker Hub publishing
- [x] Automated regression tests
- [ ] Independent model benchmarking
- [ ] Improved temporal frame sampling
- [ ] Face detection and alignment experiments
- [ ] Model fine-tuning and retraining
- [ ] Automated Docker publishing
- [ ] Cloud deployment

## Author

**Ammar Bassam Saleh**

Computer Engineering | AI & Machine Learning

[GitHub](https://github.com/8b3l) |
[LinkedIn](https://www.linkedin.com/in/ammarsaleh11)
