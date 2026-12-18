"""Static checks on the n8n export (we cannot run n8n inside the build environment)."""
import json
from pathlib import Path

workflow_path = Path(__file__).resolve().parent.parent / "n8n_workflows" / "learner_success_agent.json"
workflow = json.loads(workflow_path.read_text())
node_names = {node["name"] for node in workflow["nodes"]}
problems = []

for source_name, outputs in workflow["connections"].items():
    if source_name not in node_names:
        problems.append(f"connection from unknown node {source_name}")
    for output_list in outputs["main"]:
        for target in output_list:
            if target["node"] not in node_names:
                problems.append(f"{source_name} -> unknown node {target['node']}")

connected_targets = {t["node"] for outs in workflow["connections"].values() for lst in outs["main"] for t in lst}
for node in workflow["nodes"]:
    if node["name"] != "Webhook" and node["name"] not in connected_targets:
        problems.append(f"node {node['name']} has no incoming connection")
    parameters_text = json.dumps(node["parameters"])
    if "{{" in parameters_text:
        for key, value in node["parameters"].items():
            if isinstance(value, str) and "{{" in value and not value.startswith("="):
                problems.append(f"{node['name']}.{key} has an expression without leading '='")

webhook = [n for n in workflow["nodes"] if n["type"].endswith("webhook")][0]
respond = [n for n in workflow["nodes"] if n["type"].endswith("respondToWebhook")]
if webhook["parameters"]["responseMode"] != "responseNode" or not respond:
    problems.append("webhook must use responseNode with a Respond to Webhook node")

print("nodes:", len(node_names), "| connections:", sum(len(l) for o in workflow["connections"].values() for l in o["main"]))
print("OK" if not problems else "\n".join(problems))
