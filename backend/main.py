from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import re
import numpy as np

from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    GPT2TokenizerFast,
    GPT2LMHeadModel
)

# -------------------- APP SETUP --------------------
app = FastAPI(title="Hybrid AI Text Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- LOAD MODELS (ONCE) --------------------
ROBERTA_PATH = "roberta-base-openai-detector"

roberta_tokenizer = RobertaTokenizer.from_pretrained(ROBERTA_PATH)
roberta_model = RobertaForSequenceClassification.from_pretrained(ROBERTA_PATH)
roberta_model.eval()

id2label = roberta_model.config.id2label
label2id = roberta_model.config.label2id
AI_INDEX = label2id.get("AI", 1)  # safe fallback

# GPT-2 for perplexity
gpt2_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")
gpt2_model.eval()

# -------------------- INPUT SCHEMA --------------------
class TextInput(BaseModel):
    text: str

# -------------------- HELPERS --------------------
def roberta_ai_probability(text: str) -> float:
    inputs = roberta_tokenizer(
        text,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )
    with torch.no_grad():
        outputs = roberta_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
    return probs[AI_INDEX].item()

def calculate_perplexity(text: str) -> float:
    encodings = gpt2_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    with torch.no_grad():
        outputs = gpt2_model(**encodings, labels=encodings["input_ids"])
    return torch.exp(outputs.loss).item()

def perplexity_to_ai_prob(ppl: float) -> float:
    if ppl < 30:
        return 0.9
    elif ppl < 60:
        return 0.7
    elif ppl < 100:
        return 0.5
    else:
        return 0.25

def burstiness_score(text: str) -> float:
    sentences = re.split(r"[.!?]", text)
    lengths = [len(s.split()) for s in sentences if len(s.split()) > 3]

    if len(lengths) < 3:
        return 0.5

    std = np.std(lengths)
    if std < 5:
        return 0.8
    elif std < 10:
        return 0.6
    else:
        return 0.3

def repetition_score(text: str) -> float:
    words = text.lower().split()
    if len(words) < 20:
        return 0.5

    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < 0.4:
        return 0.8
    elif unique_ratio < 0.55:
        return 0.6
    else:
        return 0.3

def hybrid_score(r, p, b, rep):
    return (
        0.45 * r +
        0.25 * p +
        0.15 * b +
        0.15 * rep
    )

def verdict(score: float):
    if score > 0.85:
        return "High Confidence AI", True
    elif score > 0.65:
        return "Likely AI", True
    elif score < 0.35:
        return "Likely Human", False
    else:
        return "Uncertain / Mixed", False

# -------------------- API ENDPOINT --------------------
@app.post("/detect-text")
def detect_text(data: TextInput):
    text = data.text.strip()
    if not text:
        return {"error": "Empty text"}

    r_prob = roberta_ai_probability(text)

    ppl = calculate_perplexity(text)
    ppl_prob = perplexity_to_ai_prob(ppl)

    burst = burstiness_score(text)
    repeat = repetition_score(text)

    final = hybrid_score(r_prob, ppl_prob, burst, repeat)
    label, is_ai = verdict(final)

    return {
        "is_ai_generated": is_ai,
        "final_ai_probability": f"{round(final * 100, 2)}%",
        "verdict": label,
        "signals": {
            "roberta": round(r_prob, 3),
            "perplexity": round(ppl_prob, 3),
            "burstiness": round(burst, 3),
            "repetition": round(repeat, 3)
        }
    }

if __name__ == "__main__":
    import uvicorn

    # Start the local server
    uvicorn.run(app, host="127.0.0.1", port=8000)