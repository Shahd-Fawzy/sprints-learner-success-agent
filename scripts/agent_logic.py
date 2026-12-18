"""Routing rules of the Deliberative Agent (pure functions, no web code)."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARAMS_PATH = PROJECT_ROOT / "models" / "agent_params.json"

DEFAULT_PARAMS = {
    "negative_polarity_threshold": -0.1,
    "minimum_retrieval_score": 0.35,
    "high_risk_probability_threshold": 0.27,
    "top_k_documents": 2,
}


def load_agent_params():
    params = dict(DEFAULT_PARAMS)
    if PARAMS_PATH.exists():
        saved_params = json.loads(PARAMS_PATH.read_text())
        params.update(saved_params.get("routing", {}))
        params["high_risk_probability_threshold"] = saved_params.get(
            "high_risk_probability_threshold", params["high_risk_probability_threshold"])
    return params


def decide_route(polarity, distress_cues, best_retrieval_score, risk_probability, params):
    """Deliberate over the evidence and choose a route.

    Evidence is weighed in this order:
      1. negative sentiment or distress wording -> human operator
      2. nothing relevant found in the curriculum -> human operator
      3. otherwise answer automatically
    A learner who is also High Risk gets priority 'high' so humans see them first.
    """
    reasons = []
    if polarity < params["negative_polarity_threshold"]:
        reasons.append(f"negative sentiment (polarity {polarity:.2f})")
    if distress_cues:
        reasons.append("distress wording: " + ", ".join(distress_cues))
    if not reasons and best_retrieval_score < params["minimum_retrieval_score"]:
        reasons.append(f"no confident curriculum match (score {best_retrieval_score:.2f})")

    learner_is_high_risk = (risk_probability is not None
                            and risk_probability >= params["high_risk_probability_threshold"])
    if reasons:
        route = "escalate_to_human"
    else:
        route = "auto_answer"
    priority = "normal"
    if learner_is_high_risk and (route == "escalate_to_human" or polarity < 0.1):
        priority = "high"
    return {"route": route, "priority": priority, "reasons": reasons,
            "learner_high_risk": bool(learner_is_high_risk)}


def compose_answer(retrieved_documents):
    """Template answer built from the best retrieved document (no LLM call)."""
    best = retrieved_documents[0]
    return (f"Here is what the curriculum says about '{best['title']}' ({best['module']}): "
            f"{best['text']}")
