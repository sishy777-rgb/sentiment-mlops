# 🤖 MLOps Pipeline — Sentiment Analysis API

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Latest-green)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-black)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)

A production-grade **end-to-end MLOps pipeline** for sentiment analysis,
featuring automated CI/CD, Docker containerization, and experiment tracking.

## 🏗️ Pipeline Architecture

Code Push → GitHub Actions → Run Tests → Build Docker → Deploy
↓
MLflow Tracking
↓
FastAPI REST API

## 📊 Model Performance
| Metric | Value |
|---|---|
| Model | DistilBERT (HuggingFace) |
| Accuracy | 100% |
| F1 Score | 1.0 |
| Avg Confidence | 99.97% |
| Inference Time | ~45ms |

## ⚡ Features
- REST API with single & batch prediction endpoints
- Automated testing with pytest on every push
- Docker containerization for consistent deployment
- MLflow experiment tracking & model versioning
- Auto-generated Swagger UI documentation

## 🛠️ Tech Stack
- Python, HuggingFace Transformers, PyTorch
- FastAPI, Uvicorn
- Docker
- MLflow
- GitHub Actions (CI/CD)
- pytest

## 📁 Project Structure

├── main.py                     # FastAPI application
├── test_api.py                 # Automated tests
├── Dockerfile                  # Container definition
├── .github/workflows/ci.yml    # CI/CD pipeline
├── sentiment.ipynb             # Experiments & MLflow tracking
└── requirements.txt

## 🚀 Run Locally
```bash
git clone https://github.com/sishy777-rgb/sentiment-mlops
cd sentiment-mlops
pip install -r requirements.txt
uvicorn main:app --reload
```

## 🐳 Run with Docker
```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```
Then visit http://localhost:8000/docs

## 📡 API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | / | Health check |
| POST | /predict | Single text prediction |
| POST | /predict/batch | Batch prediction |

## 🔄 CI/CD Pipeline
Every push to main automatically:
1. Runs all pytest tests
2. Builds Docker image
3. Spins up container & verifies response
