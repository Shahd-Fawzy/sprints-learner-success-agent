# Project charter - Sprints Learner Success & Support Agent

**Problem.** The "AI Pioneers" cohort overwhelmed Sprints support. (1) Nobody can tell from fragmented LMS data which learners are about to drop out. (2) The support desk is flooded with repeated curriculum questions that delay urgent cases.

**Scope.** SQL schema + query file; pandas cleaning; Matplotlib dropout trends; PyTorch feed-forward risk classifier; PyTorch LSTM on 5 weekly quiz scores; spaCy NER; Gensim Word2Vec (compared with FastText); n8n workflow (HTTP trigger, TextBlob sentiment, retrieval, human escalation); one integration notebook with latent-space clusters. Deliverables: repo, PDF evaluation report, 8-10 slide deck, 3-5 min demo.

**Success criteria.** F1 >= 0.82 on the test set with few false negatives; n8n request-to-routing < 3.5 s; modular code (database, models, NLP in separate modules); report explains LSTM hidden-state behaviour and latent-space validation.

**Risks.** Only 24 real rows -> synthetic data; tiny test set -> noisy F1; TextBlob misses implicit distress; no real curriculum corpus; n8n cannot be run where the code was built.

**Assumptions.** Dropout = learner stopped before the project; a late missing quiz means the learner stopped; the 25-document knowledge base represents the curriculum; the human operator queue exists on the Sprints side.
