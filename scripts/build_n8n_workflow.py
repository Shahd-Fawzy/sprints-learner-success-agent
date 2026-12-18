"""Generate n8n_workflows/learner_success_agent.json (importable into n8n 1.x).

Flow:
 Webhook -> Start timer -> TextBlob sentiment (HTTP) -> IF negative
    yes -> Risk lookup (HTTP) -> Escalation ticket (Set) ----------------------+
    no  -> RAG retrieve (HTTP) -> IF confident match                            +-> Respond to Webhook
                 yes -> Auto answer (Set) --------------------------------------+
                 no  -> Low-confidence escalation (Set) -------------------------+
"""
import json
import sys
from pathlib import Path

PYTHON_SERVICE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://host.docker.internal:5001"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "n8n_workflows" / "learner_success_agent.json"
MINIMUM_RETRIEVAL_SCORE = 0.35


def string_assignment(assignment_id, field_name, expression):
    value_type = "number" if field_name == "processing_ms" else "string"
    return {"id": assignment_id, "name": field_name, "value": expression, "type": value_type}


def set_node(node_id, name, position, assignments):
    return {"parameters": {"assignments": {"assignments": assignments}, "options": {}},
            "id": node_id, "name": name, "type": "n8n-nodes-base.set", "typeVersion": 3.4, "position": position}


def http_node(node_id, name, position, method, url, json_body=None, continue_on_fail=False):
    parameters = {"method": method, "url": url, "options": {"timeout": 3000}}
    if json_body is not None:
        parameters.update({"sendBody": True, "specifyBody": "json", "jsonBody": json_body})
    node = {"parameters": parameters, "id": node_id, "name": name,
            "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2, "position": position}
    if continue_on_fail:
        node["onError"] = "continueRegularOutput"
    return node


QUERY_TEXT = "$('Start timer').item.json.query"
LEARNER_ID = "$('Start timer').item.json.learner_id"
ELAPSED_MS = "={{ Date.now() - $('Start timer').item.json.started_at }}"

nodes = [
    {"parameters": {"httpMethod": "POST", "path": "learner-query", "responseMode": "responseNode", "options": {}},
     "id": "n1", "name": "Webhook", "type": "n8n-nodes-base.webhook", "typeVersion": 2,
     "position": [0, 300], "webhookId": "sprints-learner-query"},
    {"parameters": {"assignments": {"assignments": [
        {"id": "a1", "name": "query", "value": "={{ $json.body.query }}", "type": "string"},
        {"id": "a2", "name": "learner_id", "value": "={{ $json.body.learner_id }}", "type": "string"},
        {"id": "a3", "name": "started_at", "value": "={{ Date.now() }}", "type": "number"}]}, "options": {}},
     "id": "n2", "name": "Start timer", "type": "n8n-nodes-base.set", "typeVersion": 3.4, "position": [220, 300]},
    http_node("n3", "TextBlob sentiment", [440, 300], "POST", f"{PYTHON_SERVICE_URL}/sentiment",
              "={{ JSON.stringify({ text: " + QUERY_TEXT + " }) }}"),
    {"parameters": {"conditions": {"options": {"caseSensitive": True, "typeValidation": "strict"},
        "conditions": [{"id": "c1", "leftValue": "={{ $json.is_negative }}", "rightValue": "",
                        "operator": {"type": "boolean", "operation": "true", "singleValue": True}}],
        "combinator": "and"}, "options": {}},
     "id": "n4", "name": "Negative sentiment?", "type": "n8n-nodes-base.if", "typeVersion": 2.2, "position": [660, 300]},
    http_node("n5", "Risk lookup", [900, 160], "GET", "=" + PYTHON_SERVICE_URL + "/risk/{{ " + LEARNER_ID + " }}",
              continue_on_fail=True),
    set_node("n6", "Escalation ticket", [1120, 160], [
        string_assignment("e1", "route", "escalate_to_human"),
        string_assignment("e2", "priority",
                          "={{ $('Risk lookup').item.json.risk_label === 'High Risk' ? 'high' : 'normal' }}"),
        string_assignment("e3", "reason",
                          "={{ 'sentiment polarity ' + $('TextBlob sentiment').item.json.polarity + ' ' + $('TextBlob sentiment').item.json.distress_cues.join(', ') }}"),
        string_assignment("e4", "answer", "Your message has been passed to a human learner-success operator."),
        string_assignment("e5", "processing_ms", ELAPSED_MS)]),
    http_node("n7", "RAG retrieve", [900, 440], "POST", f"{PYTHON_SERVICE_URL}/retrieve",
              "={{ JSON.stringify({ text: " + QUERY_TEXT + ", top_k: 2 }) }}"),
    {"parameters": {"conditions": {"options": {"caseSensitive": True, "typeValidation": "strict"},
        "conditions": [{"id": "c2", "leftValue": "={{ $json.best_score }}", "rightValue": MINIMUM_RETRIEVAL_SCORE,
                        "operator": {"type": "number", "operation": "gte"}}], "combinator": "and"}, "options": {}},
     "id": "n8", "name": "Confident match?", "type": "n8n-nodes-base.if", "typeVersion": 2.2, "position": [1120, 440]},
    set_node("n9", "Auto answer", [1340, 360], [
        string_assignment("f1", "route", "auto_answer"),
        string_assignment("f2", "priority", "normal"),
        string_assignment("f3", "answer", "={{ $json.answer }}"),
        string_assignment("f4", "entities", "={{ JSON.stringify($json.entities) }}"),
        string_assignment("f5", "processing_ms", ELAPSED_MS)]),
    set_node("n10", "Low-confidence escalation", [1340, 540], [
        string_assignment("g1", "route", "escalate_to_human"),
        string_assignment("g2", "priority", "normal"),
        string_assignment("g3", "reason", "no confident curriculum match"),
        string_assignment("g4", "answer", "Your message has been passed to a human learner-success operator."),
        string_assignment("g5", "processing_ms", ELAPSED_MS)]),
    {"parameters": {"respondWith": "json", "responseBody": "={{ JSON.stringify($json) }}", "options": {}},
     "id": "n11", "name": "Respond to Webhook", "type": "n8n-nodes-base.respondToWebhook", "typeVersion": 1.1,
     "position": [1580, 300]},
]


def link(source_name, target_name, output_index=0):
    return source_name, output_index, target_name


connection_list = [
    link("Webhook", "Start timer"), link("Start timer", "TextBlob sentiment"),
    link("TextBlob sentiment", "Negative sentiment?"),
    link("Negative sentiment?", "Risk lookup", 0), link("Negative sentiment?", "RAG retrieve", 1),
    link("Risk lookup", "Escalation ticket"), link("Escalation ticket", "Respond to Webhook"),
    link("RAG retrieve", "Confident match?"),
    link("Confident match?", "Auto answer", 0), link("Confident match?", "Low-confidence escalation", 1),
    link("Auto answer", "Respond to Webhook"), link("Low-confidence escalation", "Respond to Webhook"),
]
connections = {}
for source_name, output_index, target_name in connection_list:
    outputs = connections.setdefault(source_name, {"main": []})["main"]
    while len(outputs) <= output_index:
        outputs.append([])
    outputs[output_index].append({"node": target_name, "type": "main", "index": 0})

workflow = {"name": "Sprints Learner Success Agent", "nodes": nodes, "connections": connections,
            "active": False, "settings": {"executionOrder": "v1"}, "pinData": {}, "tags": []}
OUTPUT_PATH.write_text(json.dumps(workflow, indent=2))
print("written", OUTPUT_PATH, "nodes:", len(nodes))
