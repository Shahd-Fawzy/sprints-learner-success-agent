# Sprints Learner Success & Support Agent (capstone)

Predicts which learners are likely to drop out, and answers or escalates learner messages through an n8n workflow.

> **Data note.** `data/original_starter_24_rows.csv` holds the 24 real starter rows. `scripts/data_gen.py` extends them to 2,000 **simulated** rows (`data/sprints_learner_data.csv`). All metrics are on synthetic data. See `docs/CHANGELOG.md`, items 4-6, for how the simulator was tuned.

## Layout
```
data/         sprints_learner_data.csv, processed_embeddings.bin, curriculum_corpus.txt
database/     schema_design.erd (DBML), setup_and_queries.sql, sprints.db (generated)
models/       risk_classifier.pth, sequence_predictor.pth, word2vec.model, fasttext.model, agent_params.json
notebooks/    01 EDA+SQL, 02 ML/DL + latent space, 03 NLP + latency  (all executed, outputs included)
n8n_workflows/learner_success_agent.json
scripts/      db.py (database) | models.py (PyTorch definitions) | nlp_preprocessing.py, nlp_pipeline.py (NLP)
              train_pytorch.py, features.py, data_cleaning.py, latent_space.py, agent_logic.py, service.py
docs/         Evaluation report (PDF), presentation (PDF + PPTX), charter, changelog, demo script
outputs/      figures, SQL query results, model_metrics.json
```

## Run it
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python scripts/data_gen.py          # rebuild the dataset (optional, already included)
python scripts/db.py                # build SQLite DB, run every query in the SQL file
python scripts/train_pytorch.py     # train both PyTorch models -> models/*.pth, outputs/model_metrics.json
python scripts/nlp_pipeline.py      # Word2Vec + FastText + demo of NER and retrieval
# notebooks: open notebooks/01..03 in Jupyter and run all
```

## Run the n8n agent
1. `python scripts/service.py`  (Flask on port 5001: `/sentiment`, `/retrieve`, `/risk/<id>`, `/analyze`)
2. `docker compose up`  (n8n on http://localhost:5678)
3. In n8n: Workflows > Import from file > `n8n_workflows/learner_success_agent.json`, then activate it.
   If n8n is not in Docker, regenerate the file with your service URL: `python scripts/build_n8n_workflow.py http://localhost:5001`.
4. Try it:
```bash
curl -X POST http://localhost:5678/webhook/learner-query -H 'content-type: application/json' \
  -d '{"learner_id":"LRN-1003","query":"I cannot keep up with the math. Thinking of quitting."}'
```
5. Measure latency (target < 3.5 s): `python scripts/measure_n8n_latency.py`

**Status:** the workflow JSON passes `python scripts/validate_workflow.py` but was **not executed in n8n** where this repo was built (n8n could not be installed there). The Python endpoints it calls were tested directly.

## Key results (synthetic data)
| | |
|---|---|
| Risk classifier F1 / recall (test, n=300) | 0.829 / 0.898 (target F1 >= 0.82); 5-split mean 0.827, min 0.796 |
| LSTM project-score MAE / R2 | 2.97 points / 0.90 |
| Latent-space clusters | 3 groups with 0%, 20%, 89% dropout |
| Python service latency | median 6 ms, max 15 ms (400 requests) |
