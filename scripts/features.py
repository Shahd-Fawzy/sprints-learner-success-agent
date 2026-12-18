"""Turn the clean learner table into model inputs (tabular and sequence)."""
import numpy as np
import pandas as pd

from data_cleaning import QUIZ_COLUMNS
from nlp_preprocessing import find_distress_cues, get_sentiment_polarity

TABULAR_FEATURE_NAMES_FULL = [
    "week_1", "week_2", "week_3", "week_4", "week_5",
    "quizzes_taken", "mean_observed", "slope_per_week", "min_observed", "last_observed",
    "login_days", "assignments_submitted", "forum_posts",
    "forum_polarity", "distress_cue", "has_forum_text",
]


def compute_slope(observed_scores):
    """Least-squares slope of score against week number (0 if fewer than 2 points)."""
    if len(observed_scores) < 2:
        return 0.0
    week_positions = np.arange(len(observed_scores))
    slope_value = np.polyfit(week_positions, observed_scores, 1)[0]
    return float(slope_value)


def build_tabular_features(clean_table, number_of_weeks=5):
    """Feature table for the feed-forward classifier.

    number_of_weeks=5 uses the whole course. number_of_weeks=3 builds the
    early-warning version that only sees weeks 1-3.
    """
    feature_rows = []
    for _, learner_row in clean_table.iterrows():
        weekly_scores = learner_row[QUIZ_COLUMNS].to_numpy(dtype=float)[:number_of_weeks]
        weeks_taken_mask = ~np.isnan(weekly_scores)
        # Weeks the learner never reached count as 0 points (quiz not taken).
        weekly_scores_zero_filled = np.nan_to_num(weekly_scores, nan=0.0)
        observed_scores = weekly_scores[weeks_taken_mask]

        feature_row = {}
        for week_index in range(number_of_weeks):
            feature_row[f"week_{week_index + 1}"] = weekly_scores_zero_filled[week_index] / 100.0
        feature_row["quizzes_taken"] = float(weeks_taken_mask.sum()) / number_of_weeks
        if len(observed_scores) > 0:
            feature_row["mean_observed"] = observed_scores.mean() / 100.0
            feature_row["min_observed"] = observed_scores.min() / 100.0
            feature_row["last_observed"] = observed_scores[-1] / 100.0
        else:
            feature_row["mean_observed"] = 0.0
            feature_row["min_observed"] = 0.0
            feature_row["last_observed"] = 0.0
        feature_row["slope_per_week"] = compute_slope(observed_scores) / 100.0
        feature_row["login_days"] = learner_row["login_days"] / 35.0
        feature_row["assignments_submitted"] = learner_row["assignments_submitted"] / 10.0
        feature_row["forum_posts"] = learner_row["forum_posts"] / 10.0

        forum_text = learner_row["forum_feedback_text"]
        feature_row["forum_polarity"] = get_sentiment_polarity(forum_text)
        feature_row["distress_cue"] = float(len(find_distress_cues(forum_text)) > 0)
        feature_row["has_forum_text"] = float(learner_row["has_forum_text"])
        feature_rows.append(feature_row)

    feature_table = pd.DataFrame(feature_rows, index=clean_table.index)
    return feature_table


def build_sequence_inputs(clean_table):
    """Inputs for the LSTM: for each learner with a project score, 5 weeks x 2 channels.

    Channel 0 = quiz score / 100 (0 where the quiz was not taken)
    Channel 1 = 1 if the quiz was taken, 0 otherwise.
    Target    = project score / 100.
    """
    learners_with_project = clean_table[~clean_table["project_missing"]]
    quiz_values = learners_with_project[QUIZ_COLUMNS].to_numpy(dtype=float)
    taken_mask = ~np.isnan(quiz_values)
    score_channel = np.nan_to_num(quiz_values, nan=0.0) / 100.0
    sequence_array = np.stack([score_channel, taken_mask.astype(float)], axis=2)
    target_array = learners_with_project["project_score"].to_numpy(dtype=float) / 100.0
    return sequence_array.astype(np.float32), target_array.astype(np.float32), learners_with_project.index
