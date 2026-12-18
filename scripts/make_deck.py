"""Build the 10-slide business deck (python-pptx) -> docs/Sprints_Architecture_Presentation.pptx"""
import json
from pathlib import Path

from PIL import Image as PilImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "outputs" / "figures"
metrics = json.loads((ROOT / "outputs" / "model_metrics.json").read_text())
clf = metrics["risk_classifier_full_5_weeks"]

NAVY = RGBColor(0x1D, 0x3F, 0x56)
BLUE = RGBColor(0x2A, 0x6F, 0x97)
RED = RGBColor(0xD1, 0x49, 0x5B)
GREY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xE8, 0xF1, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

presentation = Presentation()
presentation.slide_width = Inches(13.333)
presentation.slide_height = Inches(7.5)
blank_layout = presentation.slide_layouts[6]


def add_text(slide, text, left, top, width, height, size=16, bold=False, color=GREY, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    lines = text if isinstance(text, list) else [text]
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(6)
        run = paragraph.add_run()
        is_heading = line.startswith("##")
        run.text = line[2:].strip() if is_heading else line
        run.font.size = Pt(size + 2 if is_heading else size)
        run.font.bold = True if is_heading else bold
        run.font.color.rgb = NAVY if is_heading else color
        run.font.name = "Calibri"
    return box


def add_slide(title, note=None, footer="Results use synthetic data (24 real starter rows + 1,976 simulated)."):
    slide = presentation.slides.add_slide(blank_layout)
    bar = slide.shapes.add_shape(1, 0, 0, presentation.slide_width, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    add_text(slide, title, 0.6, 0.35, 12.1, 1.0, size=28, bold=True, color=NAVY)
    if footer:
        add_text(slide, footer, 0.6, 7.0, 10, 0.3, size=10, color=GREY)
    if note:
        slide.notes_slide.notes_text_frame.text = note
    return slide


def add_picture(slide, file_name, left, top, max_width, max_height):
    path = FIG / file_name
    width_px, height_px = PilImage.open(path).size
    scale = min(max_width / width_px, max_height / height_px)
    picture = slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width_px * scale), Inches(height_px * scale))
    return picture


def stat_card(slide, left, top, value, label, color=BLUE, width=2.9):
    card = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(1.5))
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT; card.line.fill.background()
    add_text(slide, value, left + 0.15, top + 0.1, width - 0.3, 0.8, size=34, bold=True, color=color)
    add_text(slide, label, left + 0.15, top + 0.9, width - 0.3, 0.6, size=13, color=GREY)


# 1 ---------------------------------------------------------------- title
slide = presentation.slides.add_slide(blank_layout)
background = slide.shapes.add_shape(1, 0, 0, presentation.slide_width, presentation.slide_height)
background.fill.solid(); background.fill.fore_color.rgb = NAVY; background.line.fill.background()
add_text(slide, "Sprints Learner Success Agent", 0.8, 2.3, 11.5, 1.2, size=44, bold=True, color=WHITE)
add_text(slide, "Find learners at risk of dropping out, and answer or escalate their questions automatically",
         0.8, 3.6, 11, 1.0, size=22, color=RGBColor(0xCF, 0xE3, 0xF0))
add_text(slide, "Capstone presentation for the Sprints stakeholder  |  AI &amp; ML - Intermediate".replace("&amp;", "&"), 0.8, 5.6, 11, 0.5, size=14, color=RGBColor(0xCF, 0xE3, 0xF0))
slide.notes_slide.notes_text_frame.text = "Open with the two problems: nobody can see who is about to drop out, and the support desk is drowning in repeat questions."

# 2 ---------------------------------------------------------------- problem
slide = add_slide("Two problems are slowing Sprints down as the AI Pioneers cohort grows",
                  "Stress that the dropout figures are from simulated data; the real export will replace them.")
add_text(slide, ["##1  We cannot see who is about to drop out", "Signals are spread across quizzes, logins, forum posts and tickets. Nobody has time to join them by hand."],
         0.7, 1.7, 5.6, 2.6, size=18)
add_text(slide, ["##2  Support is flooded with repeat questions", "Routine curriculum questions delay the replies that really need a person, such as a learner who says they are quitting."],
         6.9, 1.7, 5.6, 2.6, size=18)
stat_card(slide, 0.7, 4.6, "36%", "of learners dropped out in our dataset (simulated)", RED)
stat_card(slide, 3.9, 4.6, "12 pts", "lower week-1 quiz score for those who later dropped out", BLUE)
stat_card(slide, 7.1, 4.6, "25% to 72%+", "dropout rate for learners who missed 0 vs 2 or more quizzes", RED, width=3.4)

# 3 ---------------------------------------------------------------- architecture
slide = add_slide("One system predicts risk, understands messages and routes them to the right person",
                  "Walk left to right along the top (data to models to NLP), then the bottom (n8n workflow).")
add_picture(slide, "architecture.png", 0.7, 1.4, 11.9, 5.4)

# 4 ---------------------------------------------------------------- data / ERD
slide = add_slide("A relational database joins grades, engagement and tickets for every learner",
                  "The SQL file builds the schema and runs eight reporting queries; the demo shows a few of them.")
add_picture(slide, "erd.png", 0.5, 1.3, 7.6, 5.5)
add_text(slide, ["##7 tables, keys and constraints", "learners, grades, support tickets, modules, cohorts, cities, governorates.",
                 "##8 saved queries", "Dropout by governorate and cohort, grade drops with a window function, ticket sentiment by module, full interaction-log export.",
                 "##Cleaning in pandas", "Skipped quizzes are interpolated; a learner who stopped attending is flagged, not filled in."],
         8.4, 1.5, 4.5, 5.3, size=14)

# 5 ---------------------------------------------------------------- trends
slide = add_slide("Dropout is highest in Ismailia and Upper Egypt, and missed quizzes are a clear warning sign",
                  "Cohorts are flat by construction in the simulation; do not present a cohort trend.")
add_picture(slide, "dropout_by_governorate.png", 0.6, 1.4, 6.6, 5.2)
add_picture(slide, "quiz_trajectory_by_outcome.png", 7.3, 1.4, 5.6, 3.2)
add_text(slide, ["Ismailia 50%, Aswan 48%, Minya 46%, Assiut 46%; Cairo and Alexandria about 30%.",
                 "Learners who later drop out start about 12 points lower in week 1."], 7.3, 4.8, 5.6, 2.0, size=14)

# 6 ---------------------------------------------------------------- classifier
slide = add_slide(f"The risk model finds {clf['recall']*100:.0f}% of learners who drop out, with F1 {clf['f1']:.2f} against a 0.82 target",
                  "Be upfront: narrow pass, logistic regression scores 0.856, one of five re-splits was 0.796.")
stat_card(slide, 0.7, 1.5, f"{clf['f1']:.3f}", "F1 on held-out test set (target 0.82)", BLUE)
stat_card(slide, 0.7, 3.2, f"{clf['recall']*100:.0f}%", f"recall: {clf['false_negative']} of {clf['false_negative']+clf['true_positive']} High Risk learners missed", RED)
stat_card(slide, 0.7, 4.9, f"{clf['precision']*100:.0f}%", "precision: about 1 in 4 flagged learners is a false alarm", GREY)
add_picture(slide, "confusion_matrix.png", 4.4, 1.4, 4.2, 3.8)
add_text(slide, ["##How much to trust it", "5 random splits: F1 0.80 to 0.85 (mean 0.827).",
                 "A simple logistic regression scores 0.856, so a simple model may be the better product.",
                 "Weeks 1-3 only: F1 0.75, so early warning needs real data."], 8.9, 1.5, 4.0, 5.2, size=14)

# 7 ---------------------------------------------------------------- LSTM + latent
slide = add_slide("Learners fall into three behaviour groups, each with a clear action",
                  "The LSTM predicts project score with 3-point average error; the latent clusters turn model output into actions.")
add_picture(slide, "latent_space.png", 0.5, 1.4, 8.0, 3.2)
add_text(slide, ["Steady (495 learners): 0% dropout  ->  auto-answer", "Wobbling (906): 20% dropout  ->  teaching-assistant check-in in 3 days",
                 "Disengaging (599): 89% dropout  ->  mentor outreach in 24 hours"], 0.6, 4.8, 7.9, 1.9, size=15)
add_text(slide, ["##LSTM on weekly quiz scores", "Predicts the project score to within 3 points on average (R squared 0.90).",
                 "Its forget gate keeps about 60% of memory per week, so early weeks count less (1.1 vs 2.6 points of effect) but still count."],
         8.8, 1.5, 4.2, 5.2, size=14)

# 8 ---------------------------------------------------------------- agent
slide = add_slide("The agent answers routine questions and hands distressed learners to a person",
                  "Show the two example messages. Sentiment alone misses 'thinking of quitting', so distress phrases are checked too.")
steps = [("1  Message arrives", "HTTP webhook in n8n"), ("2  Read the tone", "TextBlob sentiment + distress phrases"),
         ("3a  Negative", "Human operator; priority high if the learner is High Risk"), ("3b  Neutral or positive", "Find the curriculum answer; if no good match, human")]
for index, (heading, detail) in enumerate(steps):
    left = 0.6 + index * 3.15
    card = slide.shapes.add_shape(1, Inches(left), Inches(1.5), Inches(2.95), Inches(1.9))
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT if index < 2 else (RGBColor(0xFD, 0xE8, 0xEA) if index == 2 else LIGHT); card.line.fill.background()
    add_text(slide, heading, left + 0.15, 1.6, 2.7, 0.5, size=16, bold=True, color=NAVY)
    add_text(slide, detail, left + 0.15, 2.2, 2.7, 1.2, size=13)
add_text(slide, ["\"I can't keep up with the math in Week 2. Thinking of quitting.\"  ->  human, high priority (learner is High Risk)",
                 "\"n8n workflow is failing on the HTTP node, any tips?\"  ->  automatic answer from the n8n HTTP-node guide",
                 "TextBlob scores the first message 0.0, so the distress-phrase check is what catches it.",
                 "Python service answers in about 10 ms (max 15 ms over 400 requests); full n8n timing still to be measured."],
         0.7, 3.8, 12.0, 3.0, size=15)

# 9 ---------------------------------------------------------------- evidence
slide = add_slide("What is proven, and what still needs to be confirmed on real data and in n8n",
                  "This slide is the honest status; do not skip it.")
rows = [("Requirement", "Status"),
        ("F1 >= 0.82 with few false negatives", f"Met on test set ({clf['f1']:.3f}); not on every split"),
        ("Latency < 3.5 s", "Python side 15 ms max; n8n end-to-end still to measure"),
        ("Modular code (DB, models, NLP separate)", "Met"),
        ("LSTM hidden state and latent space explained", "Met, in the evaluation report"),
        ("n8n workflow", "Built and statically checked; not yet run in n8n"),
        ("Real data", "Only 24 real rows; results are on simulated data")]
table = slide.shapes.add_table(len(rows), 2, Inches(0.7), Inches(1.5), Inches(11.9), Inches(4.6)).table
table.columns[0].width = Inches(5.9); table.columns[1].width = Inches(6.0)
for row_index, (left_text, right_text) in enumerate(rows):
    for column_index, text in enumerate((left_text, right_text)):
        cell = table.cell(row_index, column_index)
        cell.text = text
        paragraph = cell.text_frame.paragraphs[0]
        paragraph.runs[0].font.size = Pt(15)
        paragraph.runs[0].font.bold = row_index == 0
        paragraph.runs[0].font.color.rgb = WHITE if row_index == 0 else GREY
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE if row_index == 0 else (LIGHT if row_index % 2 else WHITE)

# 10 --------------------------------------------------------------- next steps
slide = add_slide("Next steps: real data, a live n8n pilot, and a language model for the answers",
                  "End with the asks: the real export and the real curriculum corpus.", footer=None)
add_text(slide, ["1  Re-train on the real 2,000-row export and re-check F1 and thresholds.",
                 "2  Run the workflow in n8n, record end-to-end latency, then pilot with one support shift.",
                 "3  Replace the 25-document stand-in with the real curriculum, and add a language-model step so replies are written, not copied.",
                 "4  Add Arabic and mixed Arabic-English sentiment: TextBlob only reads English.",
                 "5  Track outreach by governorate so no region is systematically missed.",
                 "",
                 "What we need from Sprints: the real learner export, the curriculum documents, and a human operator queue to receive escalations."],
         0.8, 1.6, 11.7, 5.2, size=19)

output_path = ROOT / "docs" / "Sprints_Architecture_Presentation.pptx"
presentation.save(str(output_path))
print("deck saved", output_path)
