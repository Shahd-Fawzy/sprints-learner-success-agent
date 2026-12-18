"""HTTP service that n8n calls. Python holds the NLP/ML models, n8n orchestrates.

Endpoints
  GET  /health
  POST /sentiment  {"text": "..."}                       -> TextBlob polarity + distress cues
  POST /retrieve   {"text": "...", "top_k": 2}          -> NER entities + RAG documents + draft answer
  GET  /risk/<learner_id>                               -> dropout probability from the PyTorch model
  POST /analyze    {"learner_id": "...", "text": "..."} -> everything in one call (used for testing)
Run:  python scripts/service.py   (listens on port 5001)
"""
import time

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request

from agent_logic import compose_answer, decide_route, load_agent_params
from data_cleaning import clean_learner_data
from features import build_tabular_features
from nlp_pipeline import (PROJECT_ROOT, CurriculumRetriever, build_ner_pipeline,
                          extract_modules_and_dates, load_word_vectors)
from nlp_preprocessing import find_distress_cues, get_sentiment_polarity
from train_pytorch import load_risk_classifier
from textblob import TextBlob

app = Flask(__name__)
STATE = {}


def load_everything():
    """Load models once at start-up so requests are fast."""
    STATE["params"] = load_agent_params()
    STATE["nlp"] = build_ner_pipeline()
    STATE["retriever"] = CurriculumRetriever(load_word_vectors())
    classifier, saved = load_risk_classifier(PROJECT_ROOT / "models" / "risk_classifier.pth")
    clean_table = clean_learner_data(pd.read_csv(PROJECT_ROOT / "data" / "sprints_learner_data.csv"))
    feature_table = build_tabular_features(clean_table, number_of_weeks=5)
    scaled = (feature_table.to_numpy(dtype=np.float32) - np.array(saved["feature_means"], dtype=np.float32)) \
        / np.array(saved["feature_stds"], dtype=np.float32)
    with torch.no_grad():
        probabilities = torch.sigmoid(classifier(torch.tensor(scaled))).numpy()
    STATE["risk_by_learner"] = dict(zip(clean_table["learner_id"], probabilities.tolist()))
    # Warm-up call so the first real request is not slower.
    TextBlob("warm up").sentiment
    STATE["nlp"]("warm up Oct 12")


def look_up_risk(learner_id):
    if not learner_id:
        return None
    return STATE["risk_by_learner"].get(learner_id)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "learners_loaded": len(STATE["risk_by_learner"])})


@app.post("/sentiment")
def sentiment_endpoint():
    text = (request.get_json(silent=True) or {}).get("text", "")
    polarity = get_sentiment_polarity(text)
    cues = find_distress_cues(text)
    params = STATE["params"]
    return jsonify({"polarity": round(polarity, 4), "distress_cues": cues,
                    "is_negative": bool(polarity < params["negative_polarity_threshold"] or cues)})


@app.post("/retrieve")
def retrieve_endpoint():
    body = request.get_json(silent=True) or {}
    text = body.get("text", "")
    top_k = int(body.get("top_k", STATE["params"]["top_k_documents"]))
    documents = STATE["retriever"].retrieve(text, top_k)
    entities = extract_modules_and_dates(STATE["nlp"], text)
    return jsonify({"entities": entities, "documents": documents,
                    "best_score": documents[0]["score"], "answer": compose_answer(documents)})


@app.get("/risk/<learner_id>")
def risk_endpoint(learner_id):
    probability = look_up_risk(learner_id)
    if probability is None:
        return jsonify({"learner_id": learner_id, "found": False}), 404
    high_risk = probability >= STATE["params"]["high_risk_probability_threshold"]
    return jsonify({"learner_id": learner_id, "found": True, "dropout_probability": round(probability, 4),
                    "risk_label": "High Risk" if high_risk else "Low Risk"})


@app.post("/analyze")
def analyze_endpoint():
    started = time.perf_counter()
    body = request.get_json(silent=True) or {}
    text = body.get("text", "")
    polarity = get_sentiment_polarity(text)
    cues = find_distress_cues(text)
    documents = STATE["retriever"].retrieve(text, STATE["params"]["top_k_documents"])
    entities = extract_modules_and_dates(STATE["nlp"], text)
    risk_probability = look_up_risk(body.get("learner_id"))
    decision = decide_route(polarity, cues, documents[0]["score"], risk_probability, STATE["params"])
    reply = {"learner_id": body.get("learner_id"), "polarity": round(polarity, 4), "entities": entities,
             "risk_probability": None if risk_probability is None else round(risk_probability, 4),
             **decision}
    if decision["route"] == "auto_answer":
        reply["answer"] = compose_answer(documents)
    else:
        reply["answer"] = "Your message has been passed to a human learner-success operator who will contact you."
    reply["processing_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return jsonify(reply)


if __name__ == "__main__":
    load_everything()
    app.run(host="0.0.0.0", port=5001, threaded=True)
