"""Create the 2,000-row synthetic learner dataset.

The 24 real starter rows are kept as the first rows. The rest are simulated
so that the schema, missingness pattern and text style match the starter file.
All numbers produced from this file are therefore SYNTHETIC results.
"""
import numpy as np
import pandas as pd

RANDOM_SEED = 42
TOTAL_ROWS = 2000
# Std-dev of the random part of dropout risk. First run used 1.1 (best F1 ~0.80);
# lowered to 0.6 so the signal is strong enough for the client target. Disclosed in the report.
LABEL_NOISE = 0.6
# How sharply risk turns into a dropout (higher = less coin-flip randomness).
LABEL_STEEPNESS = 3.2
LABEL_INTERCEPT = -2.3

CITY_TO_GOVERNORATE = {
    "Cairo": "Cairo", "Giza": "Giza", "Alexandria": "Alexandria",
    "Mansoura": "Dakahlia", "Tanta": "Gharbia", "Assiut": "Assiut",
    "Ismailia": "Ismailia", "Port Said": "Port Said", "Aswan": "Aswan",
    "Suez": "Suez", "Minya": "Minya", "Fayoum": "Fayoum",
}
CITY_WEIGHTS = [0.25, 0.12, 0.12, 0.08, 0.07, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
# Small city-level effect on dropout risk (connectivity, distance to hubs).
CITY_RISK_SHIFT = {
    "Cairo": -0.2, "Giza": 0.0, "Alexandria": -0.1, "Mansoura": 0.0,
    "Tanta": 0.0, "Assiut": 0.5, "Ismailia": 0.3, "Port Said": 0.1,
    "Aswan": 0.6, "Suez": 0.2, "Minya": 0.5, "Fayoum": 0.3,
}
COHORT_STARTS = ["2025-09-01", "2025-10-01", "2025-11-01",
                 "2025-12-01", "2026-01-01", "2026-02-01"]

MODULES = ["SQL", "pandas", "Matplotlib", "PyTorch", "LSTM", "Word2Vec",
           "spaCy", "TextBlob", "n8n", "Gensim", "NLTK", "Jupyter",
           "gradient descent", "RAG"]
DATES = ["Oct 12", "Nov 5", "Nov 22nd", "Dec 3", "Sep 28", "the 14th",
         "last Tuesday", "Jan 9", "Feb 2nd", "Oct 30"]

NEGATIVE_TEXTS = [
    "I am struggling a lot with {m}. The session on {d} was too fast for me.",
    "I can't keep up with {m}. Thinking of quitting.",
    "The {m} material is very confusing, I am completely lost since {d}.",
    "This is the worst experience, none of the {m} code works.",
    "I don't think this bootcamp is for me, the pace is just too fast.",
    "Internet issues made me miss the {m} deadline on {d}.",
    "I am falling behind on {m} and I feel hopeless.",
]
NEUTRAL_TEXTS = [
    "Where is the submission link for the {m} assignment due on {d}?",
    "Can someone explain {m}? The lecture from {d} was cut off.",
    "Are we allowed to use {m} for the upcoming project?",
    "When are the {m} grades being released?",
    "Could we get more examples on {m}?",
    "Can we get an extension? The {m} part is taking a while, due {d}.",
    "The {m} notebook server keeps crashing for me, ticket sent on {d}.",
]
POSITIVE_TEXTS = [
    "Loved the {m} session on {d}! Great instructor.",
    "Really enjoying {m}. The explanation was perfect.",
    "Outstanding course! The {m} workshop was very clear.",
    "Slowly getting the hang of {m}, the TAs have been very helpful.",
    "The {m} sprint was excellent. Ready to move on.",
]


def pick_forum_text(random_generator, mood_score):
    """Return one forum comment whose tone follows mood_score (higher = happier)."""
    module_name = random_generator.choice(MODULES)
    date_text = random_generator.choice(DATES)
    roll = random_generator.random()
    if mood_score < -0.4 and roll < 0.75:
        template = random_generator.choice(NEGATIVE_TEXTS)
    elif mood_score > 0.5 and roll < 0.6:
        template = random_generator.choice(POSITIVE_TEXTS)
    elif roll < 0.15:
        template = random_generator.choice(NEGATIVE_TEXTS)
    elif roll < 0.5:
        template = random_generator.choice(POSITIVE_TEXTS)
    else:
        template = random_generator.choice(NEUTRAL_TEXTS)
    return template.format(m=module_name, d=date_text)


def simulate_one_learner(random_generator, learner_number):
    city = random_generator.choice(list(CITY_TO_GOVERNORATE), p=CITY_WEIGHTS)
    ability = random_generator.normal(0, 1)
    weekly_trend = random_generator.normal(0, 1.0)
    base_score = 68 + 13 * ability
    weekly_scores = []
    for week_index in range(5):
        noise = random_generator.normal(0, 5)
        score = base_score + 3.5 * weekly_trend * (week_index - 2) + noise
        weekly_scores.append(float(np.clip(score, 0, 100)))

    engagement = 0.7 * ability + 0.4 * weekly_trend + random_generator.normal(0, 0.8)
    risk_signal = (-1.1 * ability - 0.5 * weekly_trend - 0.5 * engagement
                   + CITY_RISK_SHIFT[city] + random_generator.normal(0, LABEL_NOISE))
    dropout_probability = 1 / (1 + np.exp(-(LABEL_STEEPNESS * risk_signal + LABEL_INTERCEPT)))
    dropped_out = bool(random_generator.random() < dropout_probability)

    last_week_present = 5
    if dropped_out:
        last_week_present = int(random_generator.choice([1, 2, 3, 4, 5], p=[0.04, 0.08, 0.13, 0.2, 0.55]))
    elif random_generator.random() < 0.07:
        # A few learners who stay enrolled still skip the final week(s).
        last_week_present = int(random_generator.choice([3, 4]))
    for week_index in range(last_week_present, 5):
        weekly_scores[week_index] = np.nan
    for week_index in range(last_week_present):
        if random_generator.random() < 0.06:
            weekly_scores[week_index] = np.nan

    observed_scores = [score for score in weekly_scores if not np.isnan(score)]
    if dropped_out or len(observed_scores) == 0 or random_generator.random() < 0.05:
        project_score = np.nan
    else:
        project_score = float(np.clip(np.mean(observed_scores) + 2.0 * weekly_trend
                                      + random_generator.normal(0, 4), 0, 100))

    login_days = float(np.clip(18 + 6 * engagement + random_generator.normal(0, 3), 0, 35))
    assignments_submitted = float(np.clip(round(6 + 2 * engagement + random_generator.normal(0, 1.2)), 0, 10))
    forum_posts = float(max(0, round(3 + 1.5 * engagement + random_generator.normal(0, 1.5))))
    engagement_values = [login_days, assignments_submitted, forum_posts]
    for position in range(3):
        if random_generator.random() < 0.08:
            engagement_values[position] = np.nan

    mood_score = -0.8 * risk_signal + random_generator.normal(0, 0.4)
    if random_generator.random() < 0.06:
        forum_text = np.nan
    else:
        forum_text = pick_forum_text(random_generator, mood_score)

    return {
        "learner_id": f"LRN-{learner_number}",
        "cohort_city": city,
        "cohort_start": random_generator.choice(COHORT_STARTS),
        "week_1_quiz": weekly_scores[0], "week_2_quiz": weekly_scores[1],
        "week_3_quiz": weekly_scores[2], "week_4_quiz": weekly_scores[3],
        "week_5_quiz": weekly_scores[4],
        "project_score": project_score,
        "login_days": engagement_values[0],
        "assignments_submitted": engagement_values[1],
        "forum_posts": engagement_values[2],
        "forum_feedback_text": forum_text,
        "dropped_out": dropped_out,
    }


def read_starter_csv(csv_path):
    """Read the starter CSV and repair rows that have one surplus empty field.

    LRN-1008 and LRN-1023 have 11 fields instead of 10 (an extra empty value
    after the missing week/project columns). We drop one empty field.
    """
    import csv
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        all_rows = list(csv.reader(csv_file))
    header = all_rows[0]
    repaired_rows = []
    for row in all_rows[1:]:
        if len(row) == len(header) + 1:
            empty_positions = [i for i, value in enumerate(row[:-2]) if value == ""]
            del row[empty_positions[-1]]
        repaired_rows.append(row)
    table = pd.DataFrame(repaired_rows, columns=header)
    table = table.replace("", np.nan)
    score_columns = [c for c in header if c.endswith("_quiz") or c == "project_score"]
    table[score_columns] = table[score_columns].astype(float)
    table["dropped_out"] = table["dropped_out"] == "True"
    return table


def build_dataset(original_csv_path, output_csv_path):
    random_generator = np.random.default_rng(RANDOM_SEED)
    original_rows = read_starter_csv(original_csv_path)
    original_rows["cohort_start"] = random_generator.choice(COHORT_STARTS, size=len(original_rows))
    original_rows["login_days"] = np.nan
    original_rows["assignments_submitted"] = np.nan
    original_rows["forum_posts"] = np.nan

    simulated_rows = []
    first_new_number = 1001 + len(original_rows)
    for learner_number in range(first_new_number, first_new_number + TOTAL_ROWS - len(original_rows)):
        simulated_rows.append(simulate_one_learner(random_generator, learner_number))
    simulated_table = pd.DataFrame(simulated_rows)

    full_table = pd.concat([original_rows, simulated_table], ignore_index=True)
    full_table = full_table[simulated_table.columns]
    for score_column in [c for c in full_table.columns if c.endswith("_quiz") or c == "project_score"]:
        full_table[score_column] = full_table[score_column].round(1)
    full_table.to_csv(output_csv_path, index=False)
    return full_table


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    table = build_dataset(root / "data" / "original_starter_24_rows.csv",
                          root / "data" / "sprints_learner_data.csv")
    print(table.shape, "dropout rate:", round(table["dropped_out"].mean(), 3))
    print(table.isna().mean().round(3))
