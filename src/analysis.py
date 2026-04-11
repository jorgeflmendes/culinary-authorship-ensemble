"""Evaluation and post-hoc analysis helpers."""

from collections import defaultdict

import numpy as np
from scipy.stats import entropy, spearmanr
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

def calculate_diversity_metrics(oof_preds, model_names, y_true):
    """Calculate ensemble diversity metrics"""
    n_models = len(model_names)
    predictions = np.array(
        [np.argmax(oof_preds[m], axis=1) for m in model_names]
    )

    q_statistics = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            n11 = np.sum(
                (predictions[i] == y_true) & (predictions[j] == y_true)
            )
            n00 = np.sum(
                (predictions[i] != y_true) & (predictions[j] != y_true)
            )
            n10 = np.sum(
                (predictions[i] == y_true) & (predictions[j] != y_true)
            )
            n01 = np.sum(
                (predictions[i] != y_true) & (predictions[j] == y_true)
            )

            if (n11 * n00 + n01 * n10) != 0:
                q = (n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10)
                q_statistics.append(q)

    disagreement = 0
    for i in range(len(y_true)):
        unique_preds = len(set(predictions[:, i]))
        if unique_preds > 1:
            disagreement += 1
    disagreement_rate = disagreement / len(y_true)

    double_faults = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            df = np.sum(
                (predictions[i] != y_true) & (predictions[j] != y_true)
            )
            double_faults.append(df / len(y_true))

    return {
        "q_statistic_mean": np.mean(q_statistics),
        "q_statistic_std": np.std(q_statistics),
        "disagreement_rate": disagreement_rate,
        "double_fault_mean": np.mean(double_faults),
        "double_fault_std": np.std(double_faults),
    }

def analyze_calibration(oof_preds, model_names, y_true):
    calibration_stats = {}

    for model in model_names:
        probs = oof_preds[model]
        predictions = np.argmax(probs, axis=1)
        max_probs = np.max(probs, axis=1)

        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0
        bin_stats = []

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (max_probs > bin_lower) & (max_probs <= bin_upper)
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                accuracy_in_bin = (
                    (predictions[in_bin] == y_true[in_bin]).mean()
                )
                avg_confidence_in_bin = max_probs[in_bin].mean()
                ece += (
                    np.abs(avg_confidence_in_bin - accuracy_in_bin)
                    * prop_in_bin
                )

                bin_stats.append(
                    {
                        "range": f"{bin_lower:.1f}-{bin_upper:.1f}",
                        "samples": in_bin.sum(),
                        "accuracy": accuracy_in_bin,
                        "confidence": avg_confidence_in_bin,
                    }
                )

        calibration_stats[model] = {
            "ece": ece,
            "bin_stats": bin_stats,
        }

    return calibration_stats

def analyze_confusion_matrix_detailed(oof_preds, y_true, le):
    ensemble_preds = np.argmax(
        np.mean([oof_preds[m] for m in oof_preds], axis=0), axis=1
    )

    cm = confusion_matrix(y_true, ensemble_preds)

    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    analysis = {
        "confusion_matrix": cm,
        "normalized_cm": cm_normalized,
        "per_class_recall": np.diag(cm_normalized),
        "per_class_precision": np.diag(cm) / cm.sum(axis=0),
    }

    np.fill_diagonal(cm, 0)
    top_confusions = []

    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j] > 0:
                top_confusions.append(
                    (le.classes_[i], le.classes_[j], cm[i, j])
                )

    top_confusions.sort(key=lambda x: x[2], reverse=True)
    analysis["top_confusions"] = top_confusions[:15]

    return analysis

def analyze_uncertainty(oof_preds, model_names, y_true):
    uncertainty_stats = {}

    for model in model_names:
        probs = oof_preds[model]
        predictions = np.argmax(probs, axis=1)
        correct = predictions == y_true

        entropies = entropy(probs.T)

        uncertainty_stats[model] = {
            "mean_entropy": np.mean(entropies),
            "mean_entropy_correct": np.mean(entropies[correct]),
            "mean_entropy_wrong": np.mean(entropies[~correct])
            if (~correct).sum() > 0
            else 0,
            "high_uncertainty_count": np.sum(entropies > 1.5),
            "low_uncertainty_count": np.sum(entropies < 0.5),
        }

    return uncertainty_stats

def analyze_per_class_metrics(oof_preds, y_true, le):
    ensemble_preds = np.argmax(
        np.mean([oof_preds[m] for m in oof_preds], axis=0), axis=1
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, ensemble_preds, average=None
    )

    metrics_per_class = {}
    for i, chef_id in enumerate(le.classes_):
        metrics_per_class[int(chef_id)] = {
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": support[i],
        }

    macro_avg = {
        "precision": np.mean(precision),
        "recall": np.mean(recall),
        "f1": np.mean(f1),
    }

    weighted_avg = {
        "precision": np.average(precision, weights=support),
        "recall": np.average(recall, weights=support),
        "f1": np.average(f1, weights=support),
    }

    return metrics_per_class, macro_avg, weighted_avg

def analyze_model_correlations(oof_preds, model_names):
    n_models = len(model_names)
    n_samples = len(oof_preds[model_names[0]])

    predictions = np.zeros((n_samples, n_models))
    for i, model in enumerate(model_names):
        predictions[:, i] = np.argmax(oof_preds[model], axis=1)

    corr_matrix = np.zeros((n_models, n_models))
    for i in range(n_models):
        for j in range(n_models):
            if i == j:
                corr_matrix[i, j] = 1.0
            else:
                corr, _ = spearmanr(predictions[:, i], predictions[:, j])
                corr_matrix[i, j] = corr

    return corr_matrix, predictions

def analyze_disagreements(predictions, model_names, y_true):
    n_models = len(model_names)
    disagreement_matrix = np.zeros((n_models, n_models))
    accuracy_when_disagree = defaultdict(
        lambda: {"correct": 0, "total": 0}
    )

    for i in range(len(y_true)):
        for m1 in range(n_models):
            for m2 in range(m1 + 1, n_models):
                if predictions[i, m1] != predictions[i, m2]:
                    disagreement_matrix[m1, m2] += 1
                    disagreement_matrix[m2, m1] += 1

                    if predictions[i, m1] == y_true[i]:
                        accuracy_when_disagree[model_names[m1]][
                            "correct"
                        ] += 1
                    if predictions[i, m2] == y_true[i]:
                        accuracy_when_disagree[model_names[m2]][
                            "correct"
                        ] += 1

                    accuracy_when_disagree[model_names[m1]]["total"] += 1
                    accuracy_when_disagree[model_names[m2]]["total"] += 1

    return disagreement_matrix, accuracy_when_disagree

def analyze_confidence_distribution(oof_preds, model_names, y_true):
    confidence_stats = {}

    for model in model_names:
        probs = oof_preds[model]
        max_probs = np.max(probs, axis=1)
        predictions = np.argmax(probs, axis=1)
        correct = predictions == y_true

        confidence_stats[model] = {
            "mean_confidence": np.mean(max_probs),
            "mean_confidence_correct": np.mean(max_probs[correct]),
            "mean_confidence_wrong": np.mean(max_probs[~correct])
            if (~correct).sum() > 0
            else 0,
            "median_confidence": np.median(max_probs),
            "low_confidence_count": np.sum(max_probs < 0.5),
            "high_confidence_count": np.sum(max_probs > 0.9),
            "accuracy": np.mean(correct),
        }

    return confidence_stats

def analyze_per_class_performance(oof_preds, model_names, y_true, le):
    per_class_stats = {}

    for model in model_names:
        predictions = np.argmax(oof_preds[model], axis=1)
        per_class_stats[model] = {}

        for class_idx in np.unique(y_true):
            mask = y_true == class_idx
            class_acc = np.mean(predictions[mask] == y_true[mask])
            per_class_stats[model][int(le.classes_[class_idx])] = class_acc

    return per_class_stats

def analyze_disambiguation_effectiveness(
    disambiguation_oof, y_true, le, config
):
    disambiguation_stats = {}

    for chef_a, chef_b in config.AMBIGUOUS_PAIRS:
        try:
            class_a_idx = np.where(le.classes_ == chef_a)[0][0]
            class_b_idx = np.where(le.classes_ == chef_b)[0][0]
        except IndexError:
            continue

        mask = np.isin(y_true, [class_a_idx, class_b_idx])
        if mask.sum() == 0:
            continue

        expert_scores = disambiguation_oof[(chef_a, chef_b)][mask]
        y_filtered = y_true[mask]

        predictions = (expert_scores > 0.5).astype(int)
        predictions = np.where(predictions == 1, class_a_idx, class_b_idx)

        accuracy = np.mean(predictions == y_filtered)
        confidence = np.abs(expert_scores - 0.5) * 2

        disambiguation_stats[(chef_a, chef_b)] = {
            "accuracy": accuracy,
            "n_samples": mask.sum(),
            "mean_confidence": np.mean(confidence),
            "high_confidence_acc": np.mean(
                predictions[confidence > 0.7] == y_filtered[confidence > 0.7]
            )
            if (confidence > 0.7).sum() > 0
            else 0,
            "low_confidence_acc": np.mean(
                predictions[confidence < 0.3] == y_filtered[confidence < 0.3]
            )
            if (confidence < 0.3).sum() > 0
            else 0,
        }

    return disambiguation_stats

def analyze_error_patterns(oof_preds, y_true, le, config):
    predictions = np.argmax(
        np.mean([oof_preds[m] for m in oof_preds], axis=0), axis=1
    )
    errors = predictions != y_true

    error_analysis = {
        "total_errors": errors.sum(),
        "error_rate": errors.mean(),
        "errors_by_class": {},
        "most_confused_pairs": [],
    }

    for class_idx in np.unique(y_true):
        mask = y_true == class_idx
        error_analysis["errors_by_class"][int(le.classes_[class_idx])] = {
            "count": errors[mask].sum(),
            "rate": errors[mask].mean(),
            "total_samples": mask.sum(),
        }

    cm = confusion_matrix(y_true, predictions)
    np.fill_diagonal(cm, 0)

    confused_pairs = []
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    (le.classes_[i], le.classes_[j], cm[i, j])
                )

    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    error_analysis["most_confused_pairs"] = confused_pairs[:10]

    return error_analysis

