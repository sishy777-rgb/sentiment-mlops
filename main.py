from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import time

app = FastAPI(title="Sentiment Analysis API", version="1.0")

# Load model once at startup
print("Loading model...")
sentiment_pipeline = pipeline(
    "text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)
print("Model ready! ✅")

# Request schema
class TextInput(BaseModel):
    text: str

class BatchInput(BaseModel):
    texts: list[str]

# Health check endpoint
@app.get("/")
def root():
    return {"status": "Sentiment Analysis API is running! 🚀"}

# Single prediction endpoint
@app.post("/predict")
def predict(input: TextInput):
    start = time.time()
    result = sentiment_pipeline(input.text)[0]
    latency = time.time() - start
    
    return {
        "text": input.text,
        "sentiment": result["label"],
        "confidence": round(result["score"] * 100, 2),
        "latency_ms": round(latency * 1000, 2)
    }

# Batch prediction endpoint
@app.post("/predict/batch")
def predict_batch(input: BatchInput):
    start = time.time()
    results = sentiment_pipeline(input.texts)
    latency = time.time() - start
    
    return {
        "results": [
            {
                "text": text,
                "sentiment": result["label"],
                "confidence": round(result["score"] * 100, 2)
            }
            for text, result in zip(input.texts, results)
        ],
        "total_latency_ms": round(latency * 1000, 2),
        "samples": len(input.texts)
    }