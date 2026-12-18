"""Train and evaluate both PyTorch models; saves .pth files and metrics JSON."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from torch import nn

from data_cleaning import clean_learner_data
from features import build_sequence_inputs, build_tabular_features
from models import RiskClassifier, SequencePredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RANDOM_SEED = 42
PASS_MARK_FOR_PROJECT = 0.60


def set_all_seeds(seed_value=RANDOM_SEED):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)


def load_clean_table():
    raw_table = pd.read_csv(PROJECT_ROOT / "data" / "sprints_learner_data.csv")
    return clean_learner_data(raw_table)


def split_train_validation_test(feature_matrix, labels):
    """70% train / 15% validation / 15% test, stratified on the label."""
    train_x, holdout_x, train_y, holdout_y = train_test_split(
        feature_matrix, labels, test_size=0.30, stratify=labels, random_state=RANDOM_SEED)
    validation_x, test_x, validation_y, test_y = train_test_split(
        holdout_x, holdout_y, test_size=0.50, stratify=holdout_y, random_state=RANDOM_SEED)
    return train_x, validation_x, test_x, train_y, validation_y, test_y


def pick_threshold(validation_probabilities, validation_labels, minimum_recall=0.85):
    """Pick the cut-off with the best F1 among cut-offs that keep recall >= minimum_recall.

    Missing a High Risk learner (false negative) is the costly error, so recall
    is protected first and F1 is then maximised. If no cut-off reaches the
    recall floor, the cut-off with the highest recall is used.
    """
    best_threshold = None
    best_f1 = -1.0
    highest_recall_threshold = 0.5
    highest_recall = -1.0
    for candidate in np.arange(0.10, 0.80, 0.01):
        predicted = (validation_probabilities >= candidate).astype(int)
        recall_value = recall_score(validation_labels, predicted, zero_division=0)
        f1_value = f1_score(validation_labels, predicted, zero_division=0)
        if recall_value > highest_recall:
            highest_recall = recall_value
            highest_recall_threshold = float(candidate)
        if recall_value >= minimum_recall and f1_value > best_f1:
            best_f1 = f1_value
            best_threshold = float(candidate)
    if best_threshold is None:
        return highest_recall_threshold
    return best_threshold


def describe_binary_results(true_labels, predicted_labels):
    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    return {
        "f1": round(float(f1_score(true_labels, predicted_labels)), 4),
        "precision": round(float(precision_score(true_labels, predicted_labels)), 4),
        "recall": round(float(recall_score(true_labels, predicted_labels)), 4),
        "true_negative": int(true_negative), "false_positive": int(false_positive),
        "false_negative": int(false_negative), "true_positive": int(true_positive),
    }


def train_risk_classifier(feature_table, labels, number_of_epochs=200):
    """Train the feed-forward network and return model, scaler stats, threshold, metrics."""
    set_all_seeds()
    splits = split_train_validation_test(feature_table.to_numpy(dtype=np.float32), labels.to_numpy(dtype=np.float32))
    train_x, validation_x, test_x, train_y, validation_y, test_y = splits

    feature_means = train_x.mean(axis=0)
    feature_stds = train_x.std(axis=0) + 1e-6
    train_x_scaled = (train_x - feature_means) / feature_stds
    validation_x_scaled = (validation_x - feature_means) / feature_stds
    test_x_scaled = (test_x - feature_means) / feature_stds

    model = RiskClassifier(input_size=train_x.shape[1])
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)

    train_tensor_x = torch.tensor(train_x_scaled)
    train_tensor_y = torch.tensor(train_y)
    validation_tensor_x = torch.tensor(validation_x_scaled)

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    loss_history = []
    for epoch_number in range(number_of_epochs):
        model.train()
        shuffled_positions = torch.randperm(len(train_tensor_x))
        for batch_start in range(0, len(shuffled_positions), 64):
            batch_positions = shuffled_positions[batch_start:batch_start + 64]
            optimizer.zero_grad()
            batch_logits = model(train_tensor_x[batch_positions])
            batch_loss = loss_function(batch_logits, train_tensor_y[batch_positions])
            batch_loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_tensor_x)
            validation_loss = loss_function(validation_logits, torch.tensor(validation_y)).item()
        loss_history.append(validation_loss)
        if validation_loss < best_validation_loss - 1e-4:
            best_validation_loss = validation_loss
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        validation_probabilities = torch.sigmoid(model(validation_tensor_x)).numpy()
        test_probabilities = torch.sigmoid(model(torch.tensor(test_x_scaled))).numpy()
    chosen_threshold = pick_threshold(validation_probabilities, validation_y)
    test_predictions = (test_probabilities >= chosen_threshold).astype(int)
    metrics = describe_binary_results(test_y, test_predictions)
    metrics["threshold"] = round(chosen_threshold, 2)
    metrics["epochs_run"] = len(loss_history)

    baseline_model = LogisticRegression(max_iter=1000)
    baseline_model.fit(train_x_scaled, train_y)
    baseline_predictions = baseline_model.predict(test_x_scaled)
    metrics["baseline_logistic_regression_f1"] = round(float(f1_score(test_y, baseline_predictions)), 4)

    artifacts = {
        "model": model, "feature_names": list(feature_table.columns),
        "feature_means": feature_means, "feature_stds": feature_stds,
        "threshold": chosen_threshold, "loss_history": loss_history,
        "test_x_scaled": test_x_scaled, "test_y": test_y, "test_probabilities": test_probabilities,
        "split_sizes": [len(train_y), len(validation_y), len(test_y)],
    }
    return artifacts, metrics


def save_risk_classifier(artifacts, output_path):
    torch.save({
        "state_dict": artifacts["model"].state_dict(),
        "input_size": len(artifacts["feature_names"]),
        "feature_names": artifacts["feature_names"],
        "feature_means": artifacts["feature_means"].tolist(),
        "feature_stds": artifacts["feature_stds"].tolist(),
        "threshold": artifacts["threshold"],
    }, output_path)


def load_risk_classifier(model_path):
    """Load the saved classifier and its scaling information."""
    saved = torch.load(model_path, weights_only=False)
    model = RiskClassifier(input_size=saved["input_size"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


def train_sequence_predictor(clean_table, number_of_epochs=300):
    """Train the LSTM on learners who have a project score."""
    set_all_seeds()
    sequences, targets, _ = build_sequence_inputs(clean_table)
    train_x, holdout_x, train_y, holdout_y = train_test_split(sequences, targets, test_size=0.30, random_state=RANDOM_SEED)
    validation_x, test_x, validation_y, test_y = train_test_split(holdout_x, holdout_y, test_size=0.50, random_state=RANDOM_SEED)

    model = SequencePredictor()
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    train_tensor_x, train_tensor_y = torch.tensor(train_x), torch.tensor(train_y)
    validation_tensor_x, validation_tensor_y = torch.tensor(validation_x), torch.tensor(validation_y)

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    training_losses = []
    validation_losses = []
    gradient_norms_by_epoch = []
    for epoch_number in range(number_of_epochs):
        model.train()
        shuffled_positions = torch.randperm(len(train_tensor_x))
        for batch_start in range(0, len(shuffled_positions), 64):
            batch_positions = shuffled_positions[batch_start:batch_start + 64]
            optimizer.zero_grad()
            batch_loss = loss_function(model(train_tensor_x[batch_positions]), train_tensor_y[batch_positions])
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        gradient_norms_by_epoch.append(float(model.lstm.weight_hh_l0.grad.norm()))
        model.eval()
        with torch.no_grad():
            training_loss = loss_function(model(train_tensor_x), train_tensor_y).item()
            validation_loss = loss_function(model(validation_tensor_x), validation_tensor_y).item()
        training_losses.append(training_loss)
        validation_losses.append(validation_loss)
        if validation_loss < best_validation_loss - 1e-6:
            best_validation_loss = validation_loss
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 30:
                break
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_predictions = model(torch.tensor(test_x)).numpy()
    mean_absolute_error_points = float(mean_absolute_error(test_y, test_predictions)) * 100
    r2_value = float(r2_score(test_y, test_predictions))
    pass_true = (test_y >= PASS_MARK_FOR_PROJECT).astype(int)
    pass_predicted = (test_predictions >= PASS_MARK_FOR_PROJECT).astype(int)

    # Baseline: linear regression on the same flattened inputs.
    baseline_model = LinearRegression().fit(train_x.reshape(len(train_x), -1), train_y)
    baseline_predictions = baseline_model.predict(test_x.reshape(len(test_x), -1))

    metrics = {
        "test_mae_points": round(mean_absolute_error_points, 2),
        "test_r2": round(r2_value, 4),
        "pass_fail_f1": round(float(f1_score(pass_true, pass_predicted)), 4),
        "baseline_linear_mae_points": round(float(mean_absolute_error(test_y, baseline_predictions)) * 100, 2),
        "baseline_linear_r2": round(float(r2_score(test_y, baseline_predictions)), 4),
        "epochs_run": len(training_losses), "split_sizes": [len(train_y), len(validation_y), len(test_y)],
    }
    artifacts = {"model": model, "training_losses": training_losses, "validation_losses": validation_losses,
                 "gradient_norms": gradient_norms_by_epoch, "test_x": test_x, "test_y": test_y,
                 "test_predictions": test_predictions}
    return artifacts, metrics


if __name__ == "__main__":
    clean_table = load_clean_table()
    labels = clean_table["dropped_out"].astype(int)

    full_features = build_tabular_features(clean_table, number_of_weeks=5)
    classifier_artifacts, classifier_metrics = train_risk_classifier(full_features, labels)
    save_risk_classifier(classifier_artifacts, PROJECT_ROOT / "models" / "risk_classifier.pth")

    early_features = build_tabular_features(clean_table, number_of_weeks=3)
    early_artifacts, early_metrics = train_risk_classifier(early_features, labels)

    sequence_artifacts, sequence_metrics = train_sequence_predictor(clean_table)
    torch.save({"state_dict": sequence_artifacts["model"].state_dict()},
               PROJECT_ROOT / "models" / "sequence_predictor.pth")

    all_metrics = {"risk_classifier_full_5_weeks": classifier_metrics,
                   "risk_classifier_early_warning_3_weeks": early_metrics,
                   "lstm_sequence_predictor": sequence_metrics}
    (PROJECT_ROOT / "outputs").mkdir(exist_ok=True)
    (PROJECT_ROOT / "outputs" / "model_metrics.json").write_text(json.dumps(all_metrics, indent=2))
    print(json.dumps(all_metrics, indent=2))
