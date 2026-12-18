"""NLP pipeline (Sprint 4): spaCy NER, Word2Vec/FastText embeddings, retrieval."""
import random
import re
from pathlib import Path

import numpy as np
import spacy
from gensim.models import FastText, KeyedVectors, Word2Vec
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from curriculum_knowledge import KNOWLEDGE_BASE
from nlp_preprocessing import normalize_text, tokenize_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODULE_NAMES = ["SQL", "pandas", "Matplotlib", "PyTorch", "LSTM", "Word2Vec", "spaCy",
                "TextBlob", "n8n", "Gensim", "NLTK", "Jupyter", "gradient descent", "RAG",
                "forget gate", "generative AI", "deep learning", "Deep Learning"]
# Dates the bootcamp forum uses that the statistical model may miss.
EXTRA_DATE_PATTERN = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?\b"
    r"|\bthe\s+\d{1,2}(?:st|nd|rd|th)\b"
    r"|\b(?:last|next|this)\s+(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b", re.IGNORECASE)


def build_ner_pipeline():
    """spaCy small English model + EntityRuler for curriculum module names."""
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    patterns = []
    for module_name in MODULE_NAMES:
        token_patterns = [{"LOWER": word.lower()} for word in module_name.split()]
        patterns.append({"label": "MODULE", "pattern": token_patterns})
    ruler.add_patterns(patterns)
    return nlp


def extract_modules_and_dates(nlp, forum_text):
    """Return {'modules': [...], 'dates': [...]} found in one forum comment."""
    document = nlp(str(forum_text))
    module_mentions = []
    date_mentions = []
    for entity in document.ents:
        if entity.label_ == "MODULE":
            module_mentions.append(entity.text)
        elif entity.label_ == "DATE":
            date_mentions.append(entity.text)
    # Rule-based safety net for date formats the statistical model often misses.
    for regex_match in EXTRA_DATE_PATTERN.finditer(str(forum_text)):
        found_date = regex_match.group(0)
        already_found = any(found_date.lower() in known.lower() or known.lower() in found_date.lower()
                            for known in date_mentions)
        if not already_found:
            date_mentions.append(found_date)
    return {"modules": module_mentions, "dates": date_mentions}


def build_training_sentences(random_seed=7, copies_per_document=12):
    """Create the Word2Vec corpus from the knowledge base.

    Each document is split into sentences. For each copy we also add sentences
    sampled from the same module so words get varied, realistic contexts.
    """
    generator = random.Random(random_seed)
    sentences_by_module = {}
    for document in KNOWLEDGE_BASE:
        sentence_list = re.split(r"(?<=[.!?])\s+", document["text"])
        sentences_by_module.setdefault(document["module"], []).extend(sentence_list)

    training_sentences = []
    for document in KNOWLEDGE_BASE:
        own_sentences = re.split(r"(?<=[.!?])\s+", document["text"])
        module_sentences = sentences_by_module[document["module"]]
        for _ in range(copies_per_document):
            mixed = own_sentences + generator.sample(module_sentences, k=min(2, len(module_sentences)))
            generator.shuffle(mixed)
            for sentence in mixed:
                tokens = tokenize_text(sentence)
                if len(tokens) >= 3:
                    training_sentences.append(tokens)
    return training_sentences


def train_word2vec(training_sentences, vector_size=60):
    return Word2Vec(training_sentences, vector_size=vector_size, window=5, min_count=1,
                    sg=1, epochs=80, seed=7, workers=1)


def train_fasttext(training_sentences, vector_size=60):
    return FastText(training_sentences, vector_size=vector_size, window=5, min_count=1,
                    sg=1, epochs=80, seed=7, workers=1, min_n=3, max_n=5, bucket=50000)


def embed_text(word_vectors, text, idf_weights=None):
    """Mean of word vectors (IDF-weighted when weights are given)."""
    collected_vectors = []
    collected_weights = []
    for token in tokenize_text(text):
        if token in ENGLISH_STOP_WORDS:
            continue
        if token in word_vectors.key_to_index:
            collected_vectors.append(word_vectors[token])
            collected_weights.append(1.0 if idf_weights is None else idf_weights.get(token, 1.0))
    if not collected_vectors:
        return np.zeros(word_vectors.vector_size, dtype=np.float32)
    weights = np.array(collected_weights, dtype=np.float32)
    return np.average(np.array(collected_vectors), axis=0, weights=weights)


def cosine_similarity_matrix(query_vector, document_matrix):
    query_norm = np.linalg.norm(query_vector) + 1e-9
    document_norms = np.linalg.norm(document_matrix, axis=1) + 1e-9
    return (document_matrix @ query_vector) / (document_norms * query_norm)


class CurriculumRetriever:
    """Hybrid retriever: TF-IDF keyword score + Word2Vec embedding score."""

    def __init__(self, word_vectors, embedding_weight=0.4):
        self.word_vectors = word_vectors
        self.embedding_weight = embedding_weight
        self.documents = KNOWLEDGE_BASE
        document_texts = [d["title"] + ". " + d["text"] for d in self.documents]
        self.tfidf = TfidfVectorizer(tokenizer=tokenize_text, lowercase=False,
                                     token_pattern=None, ngram_range=(1, 2), sublinear_tf=True,
                                     stop_words=list(ENGLISH_STOP_WORDS))
        self.tfidf_matrix = self.tfidf.fit_transform(document_texts)
        idf_by_token = dict(zip(self.tfidf.get_feature_names_out(), self.tfidf.idf_))
        self.idf_by_token = idf_by_token
        self.document_embeddings = np.array(
            [embed_text(word_vectors, text, idf_by_token) for text in document_texts])

    def retrieve(self, query, top_k=3):
        query_tfidf = self.tfidf.transform([query])
        keyword_scores = (self.tfidf_matrix @ query_tfidf.T).toarray().ravel()
        query_embedding = embed_text(self.word_vectors, query, self.idf_by_token)
        embedding_scores = cosine_similarity_matrix(query_embedding, self.document_embeddings)
        combined = (1 - self.embedding_weight) * keyword_scores + self.embedding_weight * embedding_scores
        best_positions = np.argsort(-combined)[:top_k]
        results = []
        for position in best_positions:
            document = self.documents[position]
            results.append({"id": document["id"], "title": document["title"], "module": document["module"],
                            "text": document["text"], "score": round(float(combined[position]), 4),
                            "keyword_score": round(float(keyword_scores[position]), 4)})
        return results


def save_embedding_files(word2vec_model, fasttext_model):
    word2vec_model.save(str(PROJECT_ROOT / "models" / "word2vec.model"))
    fasttext_model.save(str(PROJECT_ROOT / "models" / "fasttext.model"))
    word2vec_model.wv.save_word2vec_format(str(PROJECT_ROOT / "data" / "processed_embeddings.bin"), binary=True)


def load_word_vectors():
    return Word2Vec.load(str(PROJECT_ROOT / "models" / "word2vec.model")).wv


if __name__ == "__main__":
    sentences = build_training_sentences()
    print("training sentences:", len(sentences), "vocabulary:", len({t for s in sentences for t in s}))
    word2vec_model = train_word2vec(sentences)
    fasttext_model = train_fasttext(sentences)
    save_embedding_files(word2vec_model, fasttext_model)
    (PROJECT_ROOT / "data" / "curriculum_corpus.txt").write_text(
        "\n".join(" ".join(s) for s in sentences), encoding="utf-8")
    for probe in ["lstm", "gradient", "spacy", "missing"]:
        print(probe, "->", [w for w, _ in word2vec_model.wv.most_similar(probe, topn=5)])
    print("OOV 'lstms' in word2vec:", "lstms" in word2vec_model.wv.key_to_index,
          "| fasttext can embed it:", fasttext_model.wv["lstms"].shape)
    nlp = build_ner_pipeline()
    for example in ["The module on Oct 12 was too fast for PyTorch.", "Ticket submitted on Nov 22nd about n8n.",
                    "The Matplotlib viz session on the 14th was clear.", "Lecture from last Tuesday on the forget gate was cut off.",
                    "pandas assignment due on Nov 5?"]:
        print(example, "->", extract_modules_and_dates(nlp, example))
    retriever = CurriculumRetriever(word2vec_model.wv)
    for question in ["Where is the submission link for the pandas assignment?", "Can someone explain the forget gate in LSTM?",
                     "n8n workflow is failing on the HTTP node", "When are the final project grades released?"]:
        print(question, "->", [(r["id"], r["title"], r["score"]) for r in retriever.retrieve(question, 2)])
