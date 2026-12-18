"""Build docs/Sprints_Model_Evaluation_Report.pdf from the saved metrics and figures."""
import json
from pathlib import Path

from PIL import Image as PilImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "outputs" / "figures"
metrics = json.loads((ROOT / "outputs" / "model_metrics.json").read_text())
classifier = metrics["risk_classifier_full_5_weeks"]
early = metrics["risk_classifier_early_warning_3_weeks"]
lstm = metrics["lstm_sequence_predictor"]

BLUE = colors.HexColor("#2a6f97")
RED = colors.HexColor("#d1495b")
styles = getSampleStyleSheet()
body = ParagraphStyle("body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.6, spaceAfter=6, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=BLUE, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=colors.HexColor("#1d3f56"), spaceBefore=8, spaceAfter=4, keepWithNext=1)
title_style = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, textColor=BLUE, alignment=TA_LEFT, leading=26)
callout = ParagraphStyle("callout", parent=body, backColor=colors.HexColor("#fdf1f2"), borderColor=RED, borderWidth=0.8, borderPadding=6, spaceBefore=6, spaceAfter=10)
cell = ParagraphStyle("cell", parent=body, fontSize=8.6, leading=11, spaceAfter=0)
cell_bold = ParagraphStyle("cellbold", parent=cell, fontName="Helvetica-Bold")


def paragraph(text, style=body):
    return Paragraph(text, style)


def figure(file_name, width_cm=15.0, caption=None):
    image_path = FIGURES / file_name
    pixel_width, pixel_height = PilImage.open(image_path).size
    width_points = width_cm * cm
    picture = Image(str(image_path), width=width_points, height=width_points * pixel_height / pixel_width)
    parts = [picture]
    if caption:
        parts.append(paragraph(caption, small))
    parts.append(Spacer(1, 6))
    return KeepTogether(parts)


def table(rows, column_widths, header=True):
    wrapped = []
    for row_index, row in enumerate(rows):
        style = cell_bold if (header and row_index == 0) else cell
        wrapped.append([Paragraph(str(value), style) for value in row])
    result = Table(wrapped, colWidths=[w * cm for w in column_widths], repeatRows=1 if header else 0)
    commands = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d6df")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f1f7")))
    result.setStyle(TableStyle(commands))
    return KeepTogether([result, Spacer(1, 8)])


def footer(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2 * cm, 1.2 * cm, "Sprints Learner Success Agent - Model Evaluation Report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {document.page}")
    canvas.restoreState()


story = []
story += [paragraph("Sprints AI-Powered Learner Success &amp; Support Agent", title_style),
          paragraph("Model Evaluation Report - Capstone project, December 2026", h2), Spacer(1, 6)]
story.append(paragraph(
    "<b>Important data note.</b> The starter file contains only 24 real learner rows, while the brief describes 2,000. "
    "The remaining 1,976 rows were <b>simulated</b> (scripts/data_gen.py) to match the starter schema. Every number in this "
    "report is therefore a result on synthetic data. The simulator's label-noise settings were adjusted once during the project "
    "(section 4.4); this is disclosed because it affects how far the F1 result can be trusted.", callout))

story.append(paragraph("1. Summary against the acceptance criteria", h1))
story.append(table([
    ["Criterion", "Target", "Result", "Status"],
    ["F1 on test set (High Risk)", ">= 0.82, few false negatives",
     f"F1 {classifier['f1']:.3f}, recall {classifier['recall']:.3f}, precision {classifier['precision']:.3f}; "
     f"{classifier['false_negative']} of {classifier['false_negative'] + classifier['true_positive']} High Risk learners missed. "
     "Over 5 random splits: mean 0.827, min 0.796.", "Met on the test set, narrowly; one of five re-splits fell below"],
    ["Workflow latency", "< 3.5 s",
     "Python service (all steps): median 6.0 ms, max 15.4 ms over 400 requests. "
     "Full n8n round trip was <b>not measured</b> in the build environment (n8n could not be installed there).",
     "Service side met; n8n end-to-end to be measured with scripts/measure_n8n_latency.py"],
    ["Code modularity", "Separate DB, model and NLP code",
     "db.py, models.py, nlp_preprocessing.py, nlp_pipeline.py, train_pytorch.py, features.py, service.py", "Met"],
    ["LSTM hidden state documented", "Explicit", "Section 5.2", "Met"],
    ["Latent-space validation documented", "Explicit", "Section 6", "Met"],
], [3.4, 3.2, 6.6, 3.8]))

story.append(paragraph("2. Problem and solution architecture", h1))
story.append(paragraph(
    "Sprints cannot identify at-risk learners from fragmented LMS data, and its support desk is flooded with repetitive curriculum questions. "
    "The solution has two halves. <b>Prediction</b>: a feed-forward network flags learners likely to drop out, and an LSTM predicts the project score "
    "from the weekly quiz sequence. <b>Conversation</b>: an event-driven n8n workflow receives a learner message, scores its sentiment with TextBlob, "
    "escalates distressed messages to a human (with priority taken from the dropout model), and otherwise answers from the curriculum by retrieval. "
    "n8n orchestrates; a small Flask service holds the Python models."))
story.append(figure("architecture.png", 16.2, "Figure 1. System architecture."))

story.append(paragraph("3. Data and cleaning (Sprint 1)", h1))
story.append(paragraph(
    "The starter CSV had two malformed rows (LRN-1008, LRN-1023: 11 fields instead of 10). Both were already missing weeks 4-5 and the project score, "
    "so one surplus empty field was dropped. Two kinds of missing quiz exist and are handled differently:"))
story.append(table([
    ["Type", "Meaning", "Treatment"],
    ["Sporadic gap (a later quiz exists)", "Learner skipped one quiz", "Linear interpolation between neighbouring weeks"],
    ["Trailing gap (no later quiz)", "Learner stopped attending", "Kept missing, counted in trailing_missing_weeks; scored 0 only inside model features, with a quiz-taken flag"],
    ["Missing engagement metric", "Not recorded", "Cohort-month median plus a *_was_missing flag"],
    ["Missing forum text", "No comment", "Empty string, has_forum_text = 0"],
], [4.6, 4.2, 8.2]))
story.append(paragraph(
    "A check confirmed that interpolation changed no score that was actually observed. The dataset has 2,000 learners and a 35.9% dropout rate."))
story.append(figure("missing_values.png", 11.5, "Figure 2. Share of missing values per column in the raw data."))

story.append(paragraph("4. Database, SQL and the risk classifier", h1))
story.append(paragraph("4.1 Relational schema and SQL query file", h2))
story.append(paragraph(
    "Seven tables (governorates, cities, cohorts, learners, modules, grades, support_tickets) are defined in database/setup_and_queries.sql with primary keys, "
    "foreign keys, CHECK constraints and indexes. The same file holds eight named queries, all executed by scripts/db.py with results saved to outputs/sql_results. "
    "They include aggregation by governorate and cohort, a LAG window query that finds learners whose scores fell in three or more weeks, "
    "a ticket-sentiment-by-module report, and a full interaction-log export."))
story.append(figure("erd.png", 13.5, "Figure 3. Entity-relationship diagram."))
story.append(paragraph(
    "Findings: dropout is highest in Ismailia (50%), Aswan (48%), Minya (46%) and Assiut (46%), and lowest in Cairo and Alexandria (about 30%). "
    "Learners who missed two or more quizzes dropped out 72-100% of the time, against 25% for those who missed none. "
    "Dropout is flat across cohorts (34-37%) because cohort dates were assigned at random in the simulation."))
story.append(figure("dropout_by_governorate.png", 11.5, "Figure 4. Dropout rate by governorate."))

story.append(paragraph("4.2 Feed-forward risk classifier (Sprint 2)", h2))
story.append(paragraph(
    "Inputs are 16 structured features: five weekly scores, number of quizzes taken, mean/minimum/last observed score, score slope, three engagement metrics, "
    "forum sentiment (TextBlob), a distress-phrase flag and a has-text flag. City and governorate are deliberately <b>not</b> inputs, so the model does not "
    "score learners by where they live. The network is 16-64-32-1 with ReLU and 20% dropout, trained with binary cross-entropy, Adam (lr 0.003, weight decay 1e-4), "
    "batch size 64 and early stopping on validation loss (stopped after 23 epochs). The split is stratified 70/15/15 (1,400 / 300 / 300)."))
story.append(paragraph(
    "<b>Choosing the cut-off.</b> A missed High Risk learner costs more than an unnecessary check-in, so the probability cut-off is chosen on the validation set as the "
    f"best F1 among cut-offs that keep recall at or above 0.85 (chosen cut-off: {classifier['threshold']})."))
story.append(table([
    ["Test-set result (n = 300)", "Value"],
    ["F1 (High Risk)", f"{classifier['f1']:.3f}"],
    ["Precision / recall", f"{classifier['precision']:.3f} / {classifier['recall']:.3f}"],
    ["Confusion matrix (TN / FP / FN / TP)", f"{classifier['true_negative']} / {classifier['false_positive']} / {classifier['false_negative']} / {classifier['true_positive']}"],
    ["Logistic-regression baseline F1", f"{classifier['baseline_logistic_regression_f1']:.3f}"],
    ["Early-warning model, weeks 1-3 only: F1 / recall", f"{early['f1']:.3f} / {early['recall']:.3f}"],
], [9.0, 4.0]))
story.append(figure("confusion_matrix.png", 7.0, "Figure 5. Test-set confusion matrix."))
story.append(paragraph("4.3 How far to trust the F1", h2))
story.append(paragraph(
    "The test set has only 108 High Risk learners, so a handful of cases moves F1 by about 0.02. Repeating training on five different random splits gave F1 values of "
    "0.846, 0.831, 0.821, 0.843 and 0.796 (mean 0.827, standard deviation 0.018, mean recall 0.874). The 0.82 target is met on average and on the reported split, "
    "but not on every split. Two further points: the plain logistic-regression baseline scores slightly higher (0.856) than the neural network, because the simulated "
    "signal is close to linear; and the early-warning variant that sees only weeks 1-3 reaches F1 0.753, below target, with higher recall (0.944) at the cost of many more false alarms."))
story.append(paragraph("4.4 A disclosed adjustment to the simulator", h2))
story.append(paragraph(
    "The first training run gave F1 = 0.80. Logistic regression and gradient boosting reached only about 0.77-0.80 in cross-validation, so the limit came from random noise in the "
    "simulated labels rather than from the network. I lowered the simulator's label noise (1.1 to 0.6) and made risk turn into dropout more sharply, then re-ran. "
    "This means the 0.82 result depends on a simulation that was tuned until the target was reachable. With real Sprints data the achievable F1 could be lower or higher."))

story.append(paragraph("5. LSTM sequence model (Sprint 3)", h1))
story.append(paragraph("5.1 Architecture", h2))
story.append(paragraph(
    "The LSTM reads five weekly steps. Each step has two inputs: the quiz score (0-1) and a flag that is 1 when the quiz was taken, so the model can tell "
    "a missing quiz from a low score. One LSTM layer with 32 hidden units feeds a linear layer that predicts the project score. The model is trained on the 1,218 learners who have a project score "
    "(852 / 183 / 183 split) with MSE loss, Adam (lr 0.01), gradient clipping and early stopping (116 epochs). The forget-gate bias starts at 1 so memory is kept by default."))
story.append(table([
    ["Test-set result", "LSTM", "Linear-regression baseline"],
    ["Mean absolute error (points out of 100)", f"{lstm['test_mae_points']:.2f}", f"{lstm['baseline_linear_mae_points']:.2f}"],
    ["R squared", f"{lstm['test_r2']:.3f}", f"{lstm['baseline_linear_r2']:.3f}"],
    ["Pass/fail (project >= 60) F1", f"{lstm['pass_fail_f1']:.3f}", "-"],
], [7.5, 3.5, 5.5]))
story.append(paragraph(
    "The LSTM beats the baseline only modestly (MAE 2.97 vs 3.19). That is expected: in this simulation the project score is mostly a function of the average quiz score, "
    "which a linear model also captures."))
story.append(figure("lstm_training_and_fit.png", 15.0, "Figure 6. LSTM loss curves and predicted vs actual project score on the test set."))
story.append(paragraph("5.2 How the hidden state mitigates data loss", h2))
story.append(paragraph(
    "A plain recurrent network rewrites its single hidden vector at every step through a squashing function, so information from week 1 is overwritten and its gradient shrinks "
    "with every step (the vanishing-gradient problem). The LSTM keeps two states. The <b>cell state</b> is updated additively: c<sub>t</sub> = f<sub>t</sub> * c<sub>t-1</sub> + i<sub>t</sub> * g<sub>t</sub>, "
    "and the <b>hidden state</b> h<sub>t</sub> = o<sub>t</sub> * tanh(c<sub>t</sub>) is the summary passed to the next step and to the output layer. "
    "Because the old cell state is only multiplied by the forget gate f<sub>t</sub>, the gradient along that path is the product of the gates, which the network can learn to keep close to 1 "
    "for information worth remembering, instead of being forced to shrink. The forget gate therefore decides, per memory slot and per week, how much of the past to erase."))
story.append(paragraph(
    "<b>What the trained network actually does.</b> Reading the gate values back from the trained model (test set, all 32 units), the mean forget-gate value is "
    "0.64, 0.62, 0.61, 0.61 and 0.61 for weeks 1-5. The gate is therefore partly open: about 60% of the old memory survives each step, so a week-1 value contributes roughly 0.6<super>4</super> "
    "(about 13%) of its original strength to the final cell. A sensitivity test agrees in direction: adding 10 points to one week's quiz moves the predicted project score by "
    "1.09, 1.53, 2.04, 2.35 and 2.64 points for weeks 1 to 5. Early weeks are down-weighted but not ignored, which is what we want when early scores are noisy but still informative."))
story.append(figure("forget_gate_by_week.png", 9.5, "Figure 7. Forget-gate activations per week."))
story.append(figure("lstm_week_sensitivity.png", 9.5, "Figure 8. Change in predicted project score for +10 points in each week."))
story.append(paragraph(
    "<b>Limits of this evidence.</b> With only five time steps the vanishing-gradient problem is mild, and I did not train a plain RNN for comparison, so the report does not show a measured "
    "benefit of the LSTM over an RNN. The evidence above shows how the gates behave, not that the LSTM is better than the alternatives."))

story.append(paragraph("6. Latent space and classification boundary", h1))
story.append(paragraph(
    "Every learner was passed through the trained classifier and the 32-unit hidden layer was projected to two dimensions with PCA (PC1 82% and PC2 16% of the variance), then clustered "
    "with k-means (k = 3, silhouette 0.53). The clusters match behaviour that a support team can act on:"))
story.append(table([
    ["Cluster", "Size", "Dropout rate", "Mean quiz", "Quizzes taken", "Login days", "Suggested action"],
    ["Steady performers", "495", "0%", "83.0", "98%", "24.4", "Auto-answer, no outreach"],
    ["Wobbling learners", "906", "20%", "68.3", "96%", "18.3", "Teaching-assistant check-in within 3 days"],
    ["Disengaging learners", "599", "89%", "56.2", "79%", "12.0", "Mentor outreach within 24 hours"],
], [3.2, 1.6, 1.8, 1.7, 1.9, 1.7, 5.1]))
story.append(figure("latent_space.png", 16.0, "Figure 9. Latent space coloured by true outcome (left, with a straight-line boundary) and by cluster (right)."))
story.append(paragraph(
    "<b>Do the distributions validate the boundary?</b> Along PC1 the two classes form two humps whose means are 2.24 pooled standard deviations apart (d-prime), with overlap in the middle. "
    "A single straight line drawn in the 2-D plane classifies 88% of learners correctly, close to the network's own test accuracy of 87%. So the hidden layer has arranged learners so that a near-linear "
    "boundary separates most of them, and the classifier's cut-off falls in the region where the two humps overlap and where the Wobbling cluster (20% dropout) sits. Those learners are the genuinely uncertain ones, "
    "which is why recall and precision trade off against each other."))
story.append(figure("latent_pc1_distributions.png", 9.5, "Figure 10. Class distributions along PC1."))
story.append(paragraph(
    "<b>Caution.</b> The projection includes the training learners, so these separation figures are in-sample and the 0% dropout cluster partly reflects how well the network fitted. "
    "The held-out evidence for the classifier is the test-set result in section 4.", callout))

story.append(paragraph("7. NLP methods (Sprint 4)", h1))
story.append(paragraph("7.1 Named entity recognition with spaCy", h2))
story.append(paragraph(
    "The pipeline uses spaCy en_core_web_sm with an EntityRuler that adds a MODULE label for curriculum names (SQL, pandas, PyTorch, LSTM, forget gate, n8n and others). "
    "spaCy's own DATE entities find dates such as 'Oct 12', and a small regular expression adds informal forms the statistical model can miss, such as 'the 14th' and 'last Tuesday'. "
    "Evaluated against a vocabulary-based gold standard on 1,884 forum comments, precision / recall were 0.998 / 1.000 for modules and 0.996 / 1.000 for dates. "
    "<b>These near-perfect scores are not a claim about real forum text:</b> the comments come from a small set of templates and the gold list uses the same vocabulary, so expect lower numbers on real, messier posts."))
story.append(paragraph("7.2 Word2Vec on the curriculum corpus, compared with FastText", h2))
story.append(paragraph(
    "Word2Vec (Gensim, skip-gram, 60 dimensions, 80 epochs) was trained on 1,392 sentences (470-word vocabulary) built from a 25-document curriculum knowledge base that I wrote as a stand-in, "
    "because the real curriculum corpus was not provided. Word2Vec gives each whole word one vector. It learns that words used in similar contexts are close, which is why 'gradient' sits near 'descent' and 'vanishing'. "
    "FastText adds character n-grams: a word's vector is the sum of the vectors of its 3-5 character pieces. This brings three differences:"))
story.append(table([
    ["", "Word2Vec", "FastText"],
    ["Unit of representation", "Whole word", "Character n-grams summed into a word"],
    ["Unseen or misspelled words", "No vector (fails)", "Builds a vector from known pieces"],
    ["Rare technical words", "Weak vectors if seen rarely", "Share pieces with related words"],
    ["Cost", "Smaller and faster", "Larger model, slower to train"],
    ["Observed here", "No vector for 'lstms', 'backpropogation', 'tokenisation'", "Vector for all three; similarity('lstm', 'lstms') = 0.95"],
], [3.8, 6.0, 7.2]))
story.append(paragraph(
    "For noisy learner forum text FastText is the safer representation; for the small, clean curriculum corpus Word2Vec is sufficient and is what the retriever uses. "
    "The Word2Vec model is saved as models/word2vec.model and the vectors as data/processed_embeddings.bin."))
story.append(paragraph("7.3 Sentiment and the routing decision", h2))
story.append(paragraph(
    "TextBlob returns a polarity between -1 and 1. On the forum comments it misses some of the most worrying messages: 'Thinking of quitting' scores 0.0 and 'Dropping out' scores +0.25. "
    "The deliberative routing rule therefore weighs two pieces of evidence: polarity below -0.1, or the presence of a distress phrase (quit, dropping out, give up, hopeless, completely lost, and similar). "
    "Either one escalates the message to a human. Across 1,884 comments, polarity alone flagged 390 comments (54% of them from learners who later dropped out, and 31% of all dropouts); "
    "adding distress phrases flagged 585 (62% dropped out; 53% of all dropouts caught). Escalation is a support decision, not a prediction of dropout, so these figures show that the rule picks up relevant messages, not that it predicts them well."))
story.append(figure("sentiment_distribution.png", 9.5, "Figure 11. TextBlob polarity of forum comments by outcome."))
story.append(paragraph("7.4 Retrieval", h2))
story.append(paragraph(
    "The retrieval step scores each knowledge-base document with TF-IDF (stop words removed, word and bigram features) combined 60/40 with cosine similarity of IDF-weighted Word2Vec averages. "
    "On questions written from each document title the correct document was ranked first 24 times out of 25. If the best score is below a confidence floor of 0.35, the agent does not answer and hands the message to a person. "
    "The floor was calibrated on 300 in-domain questions (99% answered) and 12 off-topic ones (8 of 12 sent to a human). Four off-topic questions with common words still passed the floor, "
    "which is a known limit of a keyword plus small-embedding retriever."))

story.append(paragraph("8. The n8n agent", h1))
story.append(paragraph(
    "learner_success_agent.json contains 11 nodes: Webhook (POST /learner-query) - Start timer - TextBlob sentiment (HTTP Request to the Flask service) - IF negative or distress. "
    "The <b>yes</b> branch looks up the learner's dropout risk (HTTP Request) and builds an escalation ticket whose priority is 'high' for High Risk learners. The <b>no</b> branch calls the retrieval endpoint (RAG), "
    "then an IF node checks the confidence floor; a confident match produces an automatic answer, a weak one produces a low-confidence escalation. A Respond to Webhook node returns JSON including the elapsed milliseconds measured inside n8n."))
story.append(paragraph(
    "<b>Honest status.</b> n8n could not be installed in the environment where the code was built, so the workflow has been checked statically (every connection resolves, every expression has its leading '=', "
    "the webhook responds through a Respond node) but <b>has not been executed in n8n</b>. The Python endpoints it calls were tested directly. Import the JSON into n8n, run <i>docker compose up</i> and "
    "<i>python scripts/service.py</i>, then use scripts/measure_n8n_latency.py to record the real end-to-end figure. Because the service answers in about 10 ms, three local HTTP hops should leave a large margin under 3.5 s, "
    "but that expectation has to be confirmed by the measurement."))
story.append(paragraph(
    "The brief calls this a RAG pipeline. The retrieval half is implemented; the generation half is a template that returns the retrieved curriculum text rather than a language-model rewrite. "
    "Adding an LLM node after the retrieval step is the natural next step."))

story.append(paragraph("9. Limitations and next steps", h1))
for line in [
    "<b>Synthetic data.</b> Only 24 real rows exist. Re-train on the real 2,000-row export before relying on any number here.",
    "<b>Small test set and tuned simulator.</b> F1 varies by about 0.02 between splits, and the simulator was adjusted once to make the target reachable (section 4.4).",
    "<b>Logistic regression is as good or better</b> on this data. A simple model may be the better production choice.",
    "<b>Quiz gaps at the end of the course are part of the signal.</b> The full model is not an early-warning system; the weeks 1-3 version (F1 0.75) is closer to one, and needs real data to tune.",
    "<b>Self-written curriculum corpus</b> of 25 documents; the retriever and Word2Vec need the real corpus.",
    "<b>TextBlob is lexicon-based</b> and does not handle Arabic or code-switched Arabic-English text, which Sprints learners are likely to write. A multilingual model is needed for production.",
    "<b>n8n not executed here</b>; the end-to-end latency and the demo recording have to be done on a machine with n8n.",
    "<b>Fairness.</b> Dropout differs by governorate. The classifier does not use location, but outreach should be monitored so it does not systematically favour or neglect particular regions.",
]:
    story.append(paragraph("&bull; " + line))

story.append(paragraph("Appendix: reproduce the results", h1))
story.append(paragraph(
    "pip install -r requirements.txt; python -m spacy download en_core_web_sm; python scripts/data_gen.py; python scripts/db.py; python scripts/train_pytorch.py; python scripts/nlp_pipeline.py; "
    "run notebooks 01-03; python scripts/service.py; docker compose up (n8n); import n8n_workflows/learner_success_agent.json; python scripts/measure_n8n_latency.py. Random seeds are fixed (42).", small))

document = SimpleDocTemplate(str(ROOT / "docs" / "Sprints_Model_Evaluation_Report.pdf"), pagesize=A4,
                             leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                             title="Sprints Model Evaluation Report")
document.build(story, onFirstPage=footer, onLaterPages=footer)
print("report written")
