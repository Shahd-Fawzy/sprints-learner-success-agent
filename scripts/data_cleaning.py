"""pandas cleaning for the learner dataset (Sprint 1).

Two kinds of missing quiz scores exist and they are treated differently:
  * sporadic gap: a learner skipped one quiz but took later ones -> interpolate
  * trailing gap: no quizzes after some week (learner stopped) -> structural,
    kept as missing in the clean table and flagged, filled with 0 only when
    building model features.
Engagement metrics are filled with the median of the learner's cohort start
month, plus a missing flag, so no information about being missing is lost.
"""
import numpy as np
import pandas as pd

QUIZ_COLUMNS = ["week_1_quiz", "week_2_quiz", "week_3_quiz", "week_4_quiz", "week_5_quiz"]
ENGAGEMENT_COLUMNS = ["login_days", "assignments_submitted", "forum_posts"]


def count_trailing_missing_weeks(quiz_scores):
    """Number of weeks at the end with no quiz score."""
    trailing_count = 0
    for score in reversed(list(quiz_scores)):
        if np.isnan(score):
            trailing_count += 1
        else:
            break
    return trailing_count


def fill_sporadic_gaps(quiz_scores):
    """Linearly interpolate gaps that sit between two observed scores."""
    scores = pd.Series(quiz_scores, dtype=float)
    first_observed = scores.first_valid_index()
    last_observed = scores.last_valid_index()
    if first_observed is None:
        return scores.to_numpy()
    inside_window = scores.loc[first_observed:last_observed]
    inside_window = inside_window.interpolate(method="linear")
    scores.loc[first_observed:last_observed] = inside_window
    # A missing week 1 before the first observed score gets the first observed score.
    scores.loc[:first_observed] = scores.loc[:first_observed].fillna(scores.loc[first_observed])
    return scores.to_numpy()


def clean_learner_data(raw_table):
    """Return a cleaned copy of the learner table with missing-value flags."""
    clean_table = raw_table.copy()
    clean_table["dropped_out"] = clean_table["dropped_out"].astype(bool)

    quiz_matrix = clean_table[QUIZ_COLUMNS].to_numpy(dtype=float)
    clean_table["quizzes_missing_raw"] = np.isnan(quiz_matrix).sum(axis=1)

    trailing_counts = []
    filled_rows = []
    for row_scores in quiz_matrix:
        trailing_counts.append(count_trailing_missing_weeks(row_scores))
        filled_rows.append(fill_sporadic_gaps(row_scores))
    clean_table["trailing_missing_weeks"] = trailing_counts
    clean_table[QUIZ_COLUMNS] = np.array(filled_rows)

    for engagement_column in ENGAGEMENT_COLUMNS:
        flag_name = engagement_column + "_was_missing"
        clean_table[flag_name] = clean_table[engagement_column].isna()
        cohort_median = clean_table.groupby("cohort_start")[engagement_column].transform("median")
        overall_median = clean_table[engagement_column].median()
        clean_table[engagement_column] = clean_table[engagement_column].fillna(cohort_median)
        clean_table[engagement_column] = clean_table[engagement_column].fillna(overall_median)

    clean_table["forum_feedback_text"] = clean_table["forum_feedback_text"].fillna("")
    clean_table["has_forum_text"] = clean_table["forum_feedback_text"].str.len() > 0
    clean_table["project_missing"] = clean_table["project_score"].isna()
    clean_table["cohort_start"] = pd.to_datetime(clean_table["cohort_start"])
    return clean_table
"""pandas cleaning for the learner dataset (Sprint 1).

Two kinds of missing quiz scores exist and they are treated differently:
  * sporadic gap: a learner skipped one quiz but took later ones -> interpolate
  * trailing gap: no quizzes after some week (learner stopped) -> structural,
    kept as missing in the clean table and flagged, filled with 0 only when
    building model features.
Engagement metrics are filled with the median of the learner's cohort start
month, plus a missing flag, so no information about being missing is lost.
"""
import numpy as np
import pandas as pd

QUIZ_COLUMNS = ["week_1_quiz", "week_2_quiz", "week_3_quiz", "week_4_quiz", "week_5_quiz"]
ENGAGEMENT_COLUMNS = ["login_days", "assignments_submitted", "forum_posts"]


def count_trailing_missing_weeks(quiz_scores):
    """Number of weeks at the end with no quiz score."""
    trailing_count = 0
    for score in reversed(list(quiz_scores)):
        if np.isnan(score):
            trailing_count += 1
        else:
            break
    return trailing_count


def fill_sporadic_gaps(quiz_scores):
    """Linearly interpolate gaps that sit between two observed scores."""
    scores = pd.Series(quiz_scores, dtype=float)
    first_observed = scores.first_valid_index()
    last_observed = scores.last_valid_index()
    if first_observed is None:
        return scores.to_numpy()
    inside_window = scores.loc[first_observed:last_observed]
    inside_window = inside_window.interpolate(method="linear")
    scores.loc[first_observed:last_observed] = inside_window
    # A missing week 1 before the first observed score gets the first observed score.
    scores.loc[:first_observed] = scores.loc[:first_observed].fillna(scores.loc[first_observed])
    return scores.to_numpy()


def clean_learner_data(raw_table):
    """Return a cleaned copy of the learner table with missing-value flags."""
    clean_table = raw_table.copy()
    clean_table["dropped_out"] = clean_table["dropped_out"].astype(bool)

    quiz_matrix = clean_table[QUIZ_COLUMNS].to_numpy(dtype=float)
    clean_table["quizzes_missing_raw"] = np.isnan(quiz_matrix).sum(axis=1)

    trailing_counts = []
    filled_rows = []
    for row_scores in quiz_matrix:
        trailing_counts.append(count_trailing_missing_weeks(row_scores))
        filled_rows.append(fill_sporadic_gaps(row_scores))
    clean_table["trailing_missing_weeks"] = trailing_counts
    clean_table[QUIZ_COLUMNS] = np.array(filled_rows)

    for engagement_column in ENGAGEMENT_COLUMNS:
        flag_name = engagement_column + "_was_missing"
        clean_table[flag_name] = clean_table[engagement_column].isna()
        cohort_median = clean_table.groupby("cohort_start")[engagement_column].transform("median")
        overall_median = clean_table[engagement_column].median()
        clean_table[engagement_column] = clean_table[engagement_column].fillna(cohort_median)
        clean_table[engagement_column] = clean_table[engagement_column].fillna(overall_median)

    clean_table["forum_feedback_text"] = clean_table["forum_feedback_text"].fillna("")
    clean_table["has_forum_text"] = clean_table["forum_feedback_text"].str.len() > 0
    clean_table["project_missing"] = clean_table["project_score"].isna()
    clean_table["cohort_start"] = pd.to_datetime(clean_table["cohort_start"])
    return clean_table
