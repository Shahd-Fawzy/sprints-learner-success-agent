"""Draw the ERD and the architecture diagram as PNG files for the report and deck."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGURE_FOLDER = Path(__file__).resolve().parent.parent / "outputs" / "figures"
FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
BLUE = "#2a6f97"
LIGHT = "#e8f1f7"
RED = "#d1495b"
GREY = "#555555"


def draw_box(axis, x, y, width, height, title, lines=(), header_color=BLUE, font_size=8):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.01,rounding_size=0.08",
                                  facecolor="white", edgecolor=header_color, linewidth=1.4))
    axis.add_patch(FancyBboxPatch((x, y + height - 0.42), width, 0.42, boxstyle="round,pad=0.01,rounding_size=0.08",
                                  facecolor=header_color, edgecolor=header_color))
    axis.text(x + width / 2, y + height - 0.21, title, ha="center", va="center", color="white",
              fontsize=font_size + 1, fontweight="bold")
    for line_number, line_text in enumerate(lines):
        axis.text(x + 0.12, y + height - 0.68 - line_number * 0.3, line_text, fontsize=font_size, va="center", color="#222")


def connect(axis, start, end, label="", color=GREY, style="-|>", curve=0.0):
    axis.annotate("", xy=end, xytext=start,
                  arrowprops=dict(arrowstyle=style, color=color, linewidth=1.3, connectionstyle=f"arc3,rad={curve}"))
    if label:
        axis.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, label, fontsize=7.5, color=color, ha="center")


def box_height(number_of_lines):
    return 0.42 + 0.25 + number_of_lines * 0.27


def draw_erd():
    fig, axis = plt.subplots(figsize=(11, 7.2))
    axis.set_xlim(0, 11); axis.set_ylim(0, 7.2); axis.axis("off")
    boxes = {}

    def place(name, x, y, width, lines, color=BLUE):
        height = box_height(len(lines))
        draw_box(axis, x, y, width, height, name, lines, header_color=color, font_size=8)
        boxes[name] = (x, y, width, height)

    place("governorates", 0.2, 5.6, 2.4, ["PK governorate_id", "governorate_name"])
    place("cities", 0.2, 3.4, 2.4, ["PK city_id", "city_name", "FK governorate_id"])
    place("cohorts", 0.2, 1.3, 2.4, ["PK cohort_id", "cohort_start"])
    place("learners", 3.7, 2.6, 3.0, ["PK learner_id", "FK city_id", "FK cohort_id", "login_days",
                                       "assignments_submitted", "forum_posts", "dropped_out"])
    place("grades", 8.0, 4.75, 2.8, ["PK grade_id", "FK learner_id", "FK module_id", "assessment_type", "course_week", "score"])
    place("modules", 8.0, 3.0, 2.8, ["PK module_id", "module_name", "course_week"])
    place("support_tickets", 8.0, 0.4, 2.8, ["PK ticket_id", "FK learner_id", "FK module_id", "ticket_text",
                                              "sentiment_polarity", "status"], color=RED)
    connect(axis, (1.4, 5.6), (1.4, 4.95), "1:N")
    connect(axis, (2.6, 4.1), (3.7, 4.3), "1:N")
    connect(axis, (2.6, 2.2), (3.7, 3.2), "1:N")
    connect(axis, (6.7, 4.8), (8.0, 5.9), "1:N")
    connect(axis, (6.7, 3.3), (8.0, 2.0), "1:N")
    connect(axis, (9.4, 4.48), (9.4, 4.75), "")
    axis.text(9.55, 4.55, "1:N", fontsize=7.5, color=GREY)
    connect(axis, (9.4, 3.0), (9.4, 2.62), "")
    axis.text(9.55, 2.72, "1:N", fontsize=7.5, color=GREY)
    axis.set_title("Sprints learner-success database: entity-relationship diagram", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURE_FOLDER / "erd.png", dpi=170)
    plt.close(fig)


def draw_architecture():
    fig, axis = plt.subplots(figsize=(12, 6.6))
    axis.set_xlim(0, 12); axis.set_ylim(0, 6.6); axis.axis("off")
    top_y = 4.4
    draw_box(axis, 0.1, top_y, 2.3, box_height(3), "Data sources", ["learner CSV (2,000 rows)", "forum posts / tickets", "curriculum corpus"], font_size=7.5)
    draw_box(axis, 2.8, top_y, 2.4, box_height(3), "Sprint 1 · data", ["SQL schema + queries", "pandas cleaning", "Matplotlib trends"], font_size=7.5)
    draw_box(axis, 5.6, top_y, 2.7, box_height(3), "Sprints 2-3 · models", ["Feed-forward risk model", "LSTM on 5 weekly scores", "latent space + clusters"], font_size=7.5)
    draw_box(axis, 8.7, top_y, 3.1, box_height(3), "Sprint 4 · NLP", ["spaCy NER (modules, dates)", "Word2Vec vs FastText", "TextBlob sentiment"], font_size=7.5)
    for start_x, end_x in [(2.4, 2.8), (5.2, 5.6), (8.3, 8.7)]:
        connect(axis, (start_x, top_y + 0.7), (end_x, top_y + 0.7))
    draw_box(axis, 5.6, 2.65, 6.2, 1.05, "Python service (Flask)",
             ["/sentiment  ·  /retrieve  ·  /risk/<id>  ·  agent_params.json"], font_size=7.5, header_color="#6a4c93")
    connect(axis, (6.95, top_y), (6.95, 3.7), "", color="#6a4c93")
    connect(axis, (10.25, top_y), (10.25, 3.7), "", color="#6a4c93")
    draw_box(axis, 0.1, 0.2, 11.7, 2.05, "n8n workflow  (event-driven, target < 3.5 s)", [], font_size=8, header_color="#2d6a4f")
    steps = [("Webhook\nPOST query", 0.5), ("TextBlob\nsentiment (HTTP)", 2.4), ("Negative or\ndistress?  (IF)", 4.3)]
    for text, x_position in steps:
        axis.add_patch(FancyBboxPatch((x_position, 0.55), 1.5, 0.8, boxstyle="round,pad=0.02", facecolor=LIGHT, edgecolor="#2d6a4f"))
        axis.text(x_position + 0.75, 0.95, text, ha="center", va="center", fontsize=7.5)
    axis.add_patch(FancyBboxPatch((7.2, 1.15), 4.3, 0.6, boxstyle="round,pad=0.02", facecolor="#fde8ea", edgecolor=RED))
    axis.text(9.35, 1.45, "YES  ->  risk lookup  ->  human operator (priority from risk)", ha="center", va="center", fontsize=7.5)
    axis.add_patch(FancyBboxPatch((7.2, 0.35), 4.3, 0.6, boxstyle="round,pad=0.02", facecolor=LIGHT, edgecolor="#2d6a4f"))
    axis.text(9.35, 0.65, "NO  ->  RAG retrieve  ->  auto answer (low match -> human)", ha="center", va="center", fontsize=7.5)
    connect(axis, (2.0, 0.95), (2.4, 0.95)); connect(axis, (3.9, 0.95), (4.3, 0.95))
    connect(axis, (5.8, 1.1), (7.2, 1.45), color=RED); connect(axis, (5.8, 0.8), (7.2, 0.65))
    connect(axis, (8.7, 2.25), (8.7, 2.65), "", color="#6a4c93", style="<|-|>")
    axis.text(8.85, 2.42, "HTTP", fontsize=7.5, color="#6a4c93")
    axis.set_title("Learner Success Agent: architecture", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURE_FOLDER / "architecture.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw_erd()
    draw_architecture()
    print("diagrams saved")
