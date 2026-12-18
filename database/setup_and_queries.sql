-- Sprints Learner Success database (SQLite dialect).
-- Part 1: schema.  Part 2: named queries ("-- QUERY: name" starts each one).
-- Run with:  python scripts/db.py   (builds database/sprints.db and saves every result)

PRAGMA foreign_keys = ON;

CREATE TABLE governorates (
    governorate_id   INTEGER PRIMARY KEY,
    governorate_name TEXT NOT NULL UNIQUE
);

CREATE TABLE cities (
    city_id          INTEGER PRIMARY KEY,
    city_name        TEXT NOT NULL UNIQUE,
    governorate_id   INTEGER NOT NULL REFERENCES governorates(governorate_id)
);

CREATE TABLE cohorts (
    cohort_id        INTEGER PRIMARY KEY,
    cohort_start     DATE NOT NULL UNIQUE
);

CREATE TABLE learners (
    learner_id            TEXT PRIMARY KEY,
    city_id               INTEGER NOT NULL REFERENCES cities(city_id),
    cohort_id             INTEGER NOT NULL REFERENCES cohorts(cohort_id),
    login_days            REAL,
    assignments_submitted REAL,
    forum_posts           REAL,
    dropped_out           INTEGER NOT NULL CHECK (dropped_out IN (0, 1))
);

CREATE TABLE modules (
    module_id     INTEGER PRIMARY KEY,
    module_name   TEXT NOT NULL,
    sprint_number INTEGER NOT NULL,
    course_week   INTEGER NOT NULL UNIQUE
);

CREATE TABLE grades (
    grade_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id      TEXT NOT NULL REFERENCES learners(learner_id),
    module_id       INTEGER REFERENCES modules(module_id),
    assessment_type TEXT NOT NULL CHECK (assessment_type IN ('quiz', 'project')),
    course_week     INTEGER,
    score           REAL
);

CREATE TABLE support_tickets (
    ticket_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id         TEXT NOT NULL REFERENCES learners(learner_id),
    module_id          INTEGER REFERENCES modules(module_id),
    ticket_text        TEXT NOT NULL,
    sentiment_polarity REAL,
    status             TEXT NOT NULL CHECK (status IN ('open', 'resolved', 'escalated')),
    created_at         DATE
);

CREATE INDEX idx_grades_learner  ON grades(learner_id);
CREATE INDEX idx_tickets_learner ON support_tickets(learner_id);
CREATE INDEX idx_learners_city   ON learners(city_id);

-- QUERY: dropout_rate_by_governorate
SELECT g.governorate_name,
       COUNT(*)                          AS learners,
       SUM(l.dropped_out)                AS dropped,
       ROUND(100.0 * AVG(l.dropped_out), 1) AS dropout_pct
FROM learners l
JOIN cities c       ON c.city_id = l.city_id
JOIN governorates g ON g.governorate_id = c.governorate_id
GROUP BY g.governorate_name
ORDER BY dropout_pct DESC;

-- QUERY: dropout_rate_by_cohort
SELECT co.cohort_start,
       COUNT(*)                          AS learners,
       ROUND(100.0 * AVG(l.dropped_out), 1) AS dropout_pct
FROM learners l
JOIN cohorts co ON co.cohort_id = l.cohort_id
GROUP BY co.cohort_start
ORDER BY co.cohort_start;

-- QUERY: average_quiz_score_by_week_and_outcome
SELECT gr.course_week,
       l.dropped_out,
       COUNT(gr.score)            AS quizzes_taken,
       ROUND(AVG(gr.score), 1)    AS average_score
FROM grades gr
JOIN learners l ON l.learner_id = gr.learner_id
WHERE gr.assessment_type = 'quiz' AND gr.score IS NOT NULL
GROUP BY gr.course_week, l.dropped_out
ORDER BY gr.course_week, l.dropped_out;

-- QUERY: learners_with_falling_grades
-- Window function: week-over-week change; flags learners whose score fell in 3+ weeks.
WITH weekly_change AS (
    SELECT learner_id,
           course_week,
           score,
           score - LAG(score) OVER (PARTITION BY learner_id ORDER BY course_week) AS change_from_previous
    FROM grades
    WHERE assessment_type = 'quiz' AND score IS NOT NULL
)
SELECT learner_id,
       SUM(CASE WHEN change_from_previous < 0 THEN 1 ELSE 0 END) AS weeks_with_drop,
       ROUND(MIN(score), 1) AS lowest_score
FROM weekly_change
GROUP BY learner_id
HAVING weeks_with_drop >= 3
ORDER BY weeks_with_drop DESC, lowest_score ASC
LIMIT 25;

-- QUERY: quizzes_missed_per_learner_distribution
SELECT quizzes_missed,
       COUNT(*) AS learners,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_pct
FROM (
    SELECT l.learner_id,
           l.dropped_out,
           5 - COUNT(gr.score) AS quizzes_missed
    FROM learners l
    LEFT JOIN grades gr
           ON gr.learner_id = l.learner_id
          AND gr.assessment_type = 'quiz'
          AND gr.score IS NOT NULL
    GROUP BY l.learner_id, l.dropped_out
)
GROUP BY quizzes_missed
ORDER BY quizzes_missed;

-- QUERY: ticket_volume_and_sentiment_by_module
SELECT m.module_name,
       COUNT(*)                              AS tickets,
       ROUND(AVG(t.sentiment_polarity), 3)   AS average_polarity,
       SUM(CASE WHEN t.sentiment_polarity < -0.1 THEN 1 ELSE 0 END) AS negative_tickets
FROM support_tickets t
JOIN modules m ON m.module_id = t.module_id
GROUP BY m.module_name
ORDER BY tickets DESC;

-- QUERY: negative_tickets_from_learners_who_dropped
SELECT l.learner_id,
       c.city_name,
       t.sentiment_polarity,
       t.ticket_text
FROM support_tickets t
JOIN learners l ON l.learner_id = t.learner_id
JOIN cities c   ON c.city_id = l.city_id
WHERE t.sentiment_polarity < -0.1 AND l.dropped_out = 1
ORDER BY t.sentiment_polarity ASC
LIMIT 20;

-- QUERY: interaction_log_export
-- Historical interaction log: one row per learner with grades, engagement and ticket count.
SELECT l.learner_id,
       c.city_name,
       g.governorate_name,
       co.cohort_start,
       MAX(CASE WHEN gr.assessment_type='quiz' AND gr.course_week=1 THEN gr.score END) AS week_1_quiz,
       MAX(CASE WHEN gr.assessment_type='quiz' AND gr.course_week=2 THEN gr.score END) AS week_2_quiz,
       MAX(CASE WHEN gr.assessment_type='quiz' AND gr.course_week=3 THEN gr.score END) AS week_3_quiz,
       MAX(CASE WHEN gr.assessment_type='quiz' AND gr.course_week=4 THEN gr.score END) AS week_4_quiz,
       MAX(CASE WHEN gr.assessment_type='quiz' AND gr.course_week=5 THEN gr.score END) AS week_5_quiz,
       MAX(CASE WHEN gr.assessment_type='project' THEN gr.score END)                  AS project_score,
       l.login_days, l.assignments_submitted, l.forum_posts,
       (SELECT COUNT(*) FROM support_tickets t WHERE t.learner_id = l.learner_id)     AS ticket_count,
       l.dropped_out
FROM learners l
JOIN cities c       ON c.city_id = l.city_id
JOIN governorates g ON g.governorate_id = c.governorate_id
JOIN cohorts co     ON co.cohort_id = l.cohort_id
LEFT JOIN grades gr ON gr.learner_id = l.learner_id
GROUP BY l.learner_id;
