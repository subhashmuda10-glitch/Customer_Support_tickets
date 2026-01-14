from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import os
import numpy as np
from typing import Dict, Any
from sklearn.preprocessing import LabelEncoder

app = FastAPI(title="Customer Support Ticket Classifier", version="1.0.0")

class TicketRequest(BaseModel):
    ticket_text: str
    model_type: str = "baseline"  # "baseline" or "bert"

class TicketResponse(BaseModel):
    model_used: str
    predicted_category: str
    confidence: float
    all_probabilities: Dict[str, float]

# Global model variables
baseline_models = {}
bert_pipeline = None
bert_classes = []

print("🚀 Initializing models...")

# 1. LOAD BASELINE TF-IDF + Logistic Regression
BASELINE_PATH = "artifacts_baseline"
if os.path.exists(BASELINE_PATH):
    try:
        baseline_models['tfidf'] = joblib.load(os.path.join(BASELINE_PATH, "tfidf_vectorizer.joblib"))
        baseline_models['cat_encoder'] = joblib.load(os.path.join(BASELINE_PATH, "category_label_encoder.joblib"))
        baseline_models['clf_cat'] = joblib.load(os.path.join(BASELINE_PATH, "ticket_type_logreg.joblib"))
        print("✅ Baseline TF-IDF + Logistic Regression loaded")
    except Exception as e:
        print(f"⚠️  Baseline models not found: {e}")

# 2. LOAD DISTILBERT
BERT_PATH = "artifacts_bert_final"  # or "artifacts_bert"
if os.path.exists(BERT_PATH):
    try:
        bert_pipeline = pipeline(
            "text-classification",
            model=BERT_PATH,
            tokenizer=BERT_PATH,
            device=0 if torch.cuda.is_available() else -1
        )
        print("✅ DistilBERT loaded")
    except Exception as e:
        print(f"⚠️  BERT model not found: {e}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "baseline_available": 'tfidf' in baseline_models,
        "bert_available": bert_pipeline is not None
    }

@app.post("/predict", response_model=TicketResponse)
async def predict_ticket(request: TicketRequest):
    """Predict ticket category using baseline or BERT"""
    
    text = request.ticket_text.strip()
    model_type = request.model_type.lower()
    
    if not text:
        raise HTTPException(status_code=400, detail="Ticket text cannot be empty")
    
    # BASELINE TF-IDF + Logistic Regression
    if model_type == "baseline" and 'tfidf' in baseline_models:
        try:
            X_vec = baseline_models['tfidf'].transform([text.lower()])
            cat_logits = baseline_models['clf_cat'].decision_function(X_vec)
            cat_probs = np.exp(cat_logits) / np.exp(cat_logits).sum(axis=1, keepdims=True)
            cat_idx = np.argmax(cat_probs, axis=1)[0]
            
            return TicketResponse(
                model_used="TF-IDF + Logistic Regression",
                predicted_category=baseline_models['cat_encoder'].inverse_transform([cat_idx])[0],
                confidence=float(cat_probs[0][cat_idx]),
                all_probabilities={cls: float(prob) for cls, prob in zip(baseline_models['cat_encoder'].classes_, cat_probs[0])}
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Baseline prediction failed: {str(e)}")
    
    # DISTILBERT
    elif model_type == "bert" and bert_pipeline:
        try:
            outputs = bert_pipeline(
                text,
                return_all_scores=True
            )[0]

            probs = {
                o["label"]: float(o["score"])
                for o in outputs
            }

            raw_label = max(probs, key=probs.get)
            best_label = bert_label_map.get(raw_label, raw_label)


            return TicketResponse(
                model_used="DistilBERT",
                predicted_category=best_label,
                confidence=probs[best_label],
                all_probabilities=probs
            )

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"BERT prediction failed: {str(e)}"
            )

    
    else:
        available_models = []
        if 'tfidf' in baseline_models:
            available_models.append("baseline")
        if bert_pipeline:
            available_models.append("bert")
            
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{model_type}' not available. Try: {available_models}"
        )

@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "baseline_tf_idf": 'tfidf' in baseline_models,
        "distilbert": bert_pipeline is not None
    }

