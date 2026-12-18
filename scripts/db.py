"""Database connection and loading logic (kept apart from models and NLP)."""
import re
import sqlite3
from pathlib import Path

import pandas as pd

from data_cleaning import QUIZ_COLUMNS, clean_learner_data
from data_gen import CITY_TO_GOVERNORATE
from nlp_preprocessing import get_sentiment_polarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SQL_FILE_PATH = PROJECT_ROOT / "database" / "setup_and_queries.sql"
DATABASE_PATH = PROJECT_ROOT / "database" / "sprints.db"

MODULE_TABLE_ROWS = [
    (1, "SQL & Data Analytics", 1, 1),
    (2, "pandas & Matplotlib", 1, 2),
    (3, "Machine Learning with PyTorch", 2, 3),
    (4, "Deep Learning and LSTM", 3, 4),
    (5, "NLP & Generative AI", 4, 5),
]
# Which course module a forum keyword belongs to.
KEYWORD_TO_MODULE_ID = {
    "sql": 1, "pandas": 2, "matplotlib": 2, "jupyter": 2,
    "gradient descent": 3, "pytorch": 3, "lstm": 4,
    "word2vec": 5, "spacy": 5, "textblob": 5, "n8n": 5,
    "gensim": 5, "nltk": 5, "rag": 5, "generative": 5,
}


def get_connection(database_path=DATABASE_PATH):
    """Open a SQLite connection with foreign keys enforced."""
    connection = sqlite3.connect(str(database_path))
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def read_sql_file(sql_path=SQL_FILE_PATH):
    """Split the SQL file into the schema text and a dict of named queries."""
    full_text = Path(sql_path).read_text(encoding="utf-8")
    pieces = re.split(r"^-- QUERY: (\w+)\s*$", full_text, flags=re.MULTILINE)
    schema_text = pieces[0]
    named_queries = {}
    for position in range(1, len(pieces), 2):
        named_queries[pieces[position]] = pieces[position + 1].strip()
    return schema_text, named_queries


def find_module_id_for_text(ticket_text):
    lowered_text = ticket_text.lower()
    for keyword, module_id in KEYWORD_TO_MODULE_ID.items():
        if keyword in lowered_text:
            return module_id
    return None


def build_database(clean_table, database_path=DATABASE_PATH):
    """Create the schema and fill every table from the clean learner table."""
    if Path(database_path).exists():
        Path(database_path).unlink()
    connection = get_connection(database_path)
    schema_text, _ = read_sql_file()
    connection.executescript(schema_text)

    governorate_names = sorted(set(CITY_TO_GOVERNORATE.values()))
    governorate_ids = {}
    for governorate_name in governorate_names:
        cursor = connection.execute("INSERT INTO governorates (governorate_name) VALUES (?)", (governorate_name,))
        governorate_ids[governorate_name] = cursor.lastrowid

    city_ids = {}
    for city_name, governorate_name in CITY_TO_GOVERNORATE.items():
        cursor = connection.execute("INSERT INTO cities (city_name, governorate_id) VALUES (?, ?)",
                                    (city_name, governorate_ids[governorate_name]))
        city_ids[city_name] = cursor.lastrowid

    cohort_ids = {}
    for cohort_start in sorted(clean_table["cohort_start"].dt.strftime("%Y-%m-%d").unique()):
        cursor = connection.execute("INSERT INTO cohorts (cohort_start) VALUES (?)", (cohort_start,))
        cohort_ids[cohort_start] = cursor.lastrowid

    connection.executemany(
        "INSERT INTO modules (module_id, module_name, sprint_number, course_week) VALUES (?, ?, ?, ?)",
        MODULE_TABLE_ROWS)

    ticket_status_cycle = ["resolved", "resolved", "open", "resolved", "open"]
    ticket_counter = 0
    for _, learner_row in clean_table.iterrows():
        cohort_key = learner_row["cohort_start"].strftime("%Y-%m-%d")
        connection.execute(
            "INSERT INTO learners VALUES (?, ?, ?, ?, ?, ?, ?)",
            (learner_row["learner_id"], city_ids[learner_row["cohort_city"]], cohort_ids[cohort_key],
             float(learner_row["login_days"]), float(learner_row["assignments_submitted"]),
             float(learner_row["forum_posts"]), int(learner_row["dropped_out"])))
        for week_number, quiz_column in enumerate(QUIZ_COLUMNS, start=1):
            quiz_score = learner_row[quiz_column]
            # Only store quizzes that were really taken (trailing gaps stay absent).
            weeks_in_course = 5
            first_missing_week = weeks_in_course - int(learner_row["trailing_missing_weeks"]) + 1
            if week_number >= first_missing_week:
                continue
            connection.execute(
                "INSERT INTO grades (learner_id, module_id, assessment_type, course_week, score) VALUES (?, ?, 'quiz', ?, ?)",
                (learner_row["learner_id"], week_number, week_number, float(quiz_score)))
        if not learner_row["project_missing"]:
            connection.execute(
                "INSERT INTO grades (learner_id, module_id, assessment_type, course_week, score) VALUES (?, NULL, 'project', NULL, ?)",
                (learner_row["learner_id"], float(learner_row["project_score"])))
        if learner_row["has_forum_text"]:
            ticket_text = learner_row["forum_feedback_text"]
            polarity = get_sentiment_polarity(ticket_text)
            status = ticket_status_cycle[ticket_counter % len(ticket_status_cycle)]
            ticket_date = (learner_row["cohort_start"] + pd.Timedelta(days=7 + ticket_counter % 28)).strftime("%Y-%m-%d")
            connection.execute(
                "INSERT INTO support_tickets (learner_id, module_id, ticket_text, sentiment_polarity, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (learner_row["learner_id"], find_module_id_for_text(ticket_text), ticket_text, polarity, status, ticket_date))
            ticket_counter += 1
    connection.commit()
    return connection


def run_named_queries(connection, output_folder):
    """Execute every named query, save each result as CSV and return them."""
    _, named_queries = read_sql_file()
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    results = {}
    for query_name, query_text in named_queries.items():
        result_table = pd.read_sql_query(query_text, connection)
        result_table.to_csv(Path(output_folder) / f"{query_name}.csv", index=False)
        results[query_name] = result_table
    return results


if __name__ == "__main__":
    raw_table = pd.read_csv(PROJECT_ROOT / "data" / "sprints_learner_data.csv")
    clean_table = clean_learner_data(raw_table)
    connection = build_database(clean_table)
    all_results = run_named_queries(connection, PROJECT_ROOT / "outputs" / "sql_results")
    for query_name, result_table in all_results.items():
        print(f"\n=== {query_name}  ({len(result_table)} rows)")
        print(result_table.head(6).to_string(index=False))
