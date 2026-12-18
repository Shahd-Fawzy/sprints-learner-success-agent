"""Measure end-to-end latency of the running n8n workflow (webhook -> response).

Usage:  python scripts/measure_n8n_latency.py [webhook_url] [number_of_rounds]
Default URL is the n8n production webhook; activate the workflow first.
(While testing in the editor use http://localhost:5678/webhook-test/learner-query.)
"""
import statistics
import sys
import time

import requests

WEBHOOK_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5678/webhook/learner-query"
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 25
LATENCY_BUDGET_SECONDS = 3.5

TEST_MESSAGES = [
    {"learner_id": "LRN-1003", "query": "I can't keep up with the math in Week 2. Thinking of quitting."},
    {"learner_id": "LRN-1017", "query": "n8n workflow is failing on the HTTP node, any tips? Ticket submitted on Nov 22nd."},
    {"learner_id": "LRN-1009", "query": "Are we allowed to use spaCy instead of NLTK for the upcoming project?"},
    {"learner_id": "LRN-1019", "query": "This is the worst experience, none of the code from the notebook works."},
    {"learner_id": "LRN-1024", "query": "Can we get an extension on the Capstone? The RAG implementation is taking a while."},
]

if __name__ == "__main__":
    durations = []
    for round_number in range(ROUNDS):
        for message in TEST_MESSAGES:
            started = time.perf_counter()
            response = requests.post(WEBHOOK_URL, json=message, timeout=10)
            durations.append(time.perf_counter() - started)
            if round_number == 0:
                print(response.status_code, response.text[:160])
    durations.sort()
    print(f"requests: {len(durations)}")
    print(f"median {statistics.median(durations) * 1000:.0f} ms | p95 {durations[int(0.95 * len(durations))] * 1000:.0f} ms | max {durations[-1] * 1000:.0f} ms")
    print("under 3.5 s:", durations[-1] < LATENCY_BUDGET_SECONDS)
