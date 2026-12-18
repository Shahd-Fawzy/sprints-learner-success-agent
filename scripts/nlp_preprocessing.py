"""Text preprocessing and sentiment helpers shared by notebooks and the n8n service."""
import re
from textblob import TextBlob

# Words that signal distress even when TextBlob polarity is close to zero.
DISTRESS_CUES = ["quit", "quitting", "dropping out", "drop out", "give up", "hopeless",
                 "worst", "completely lost", "not for me", "cannot continue", "can't keep up",
                 "falling behind", "struggling", "confusing"]


def normalize_text(raw_text):
    """Lowercase, remove URLs and extra spaces. Keeps apostrophes (can't)."""
    text = str(raw_text).lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(raw_text):
    """Split normalised text into word tokens."""
    return normalize_text(raw_text).split()


def get_sentiment_polarity(raw_text):
    """TextBlob polarity in [-1, 1]. Empty text gives 0."""
    if not raw_text or not str(raw_text).strip():
        return 0.0
    return float(TextBlob(str(raw_text)).sentiment.polarity)


def find_distress_cues(raw_text):
    """Return the distress phrases that appear in the text."""
    lowered_text = str(raw_text).lower()
    found_cues = []
    for cue in DISTRESS_CUES:
        if cue in lowered_text:
            found_cues.append(cue)
    return found_cues
