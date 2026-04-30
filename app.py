from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# Load model once at startup
classifier = pipeline("sentiment-analysis")

class TextRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Sentiment API running"}

@app.post("/predict")
async def predict(request: TextRequest):
    result = classifier(request.text)[0]
    return {
        "label": result["label"],
        "score": float(result["score"])
    }