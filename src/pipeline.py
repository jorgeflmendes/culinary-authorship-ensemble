"""Public pipeline entrypoint."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from collections import Counter

from rich import box
from rich.panel import Panel
from rich.table import Table
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from .analysis import (
    analyze_calibration,
    analyze_confidence_distribution,
    analyze_confusion_matrix_detailed,
    analyze_disagreements,
    analyze_disambiguation_effectiveness,
    analyze_error_patterns,
    analyze_model_correlations,
    analyze_per_class_metrics,
    analyze_per_class_performance,
    analyze_uncertainty,
    calculate_diversity_metrics,
)
from .config import Config
from .features import prepare_base_data, set_seed
from .reporting import ReportGenerator
from .runtime import DEVICE, console
from .training import (
    evaluate_meta_with_disambiguation,
    generate_oof_with_disambiguation,
    train_final_models_and_predict,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline")
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Run prediction on test set after training",
    )
    args = parser.parse_args()

    config = Config()
    config.ensure_directories()
    set_seed(config.RANDOM_STATE)

    console.print()
    console.print(
        Panel.fit(
            "[bold magenta] PIPELINE [/bold magenta]\n",
            border_style="magenta",
            box=box.DOUBLE,
        )
    )

    if args.predict:
        console.print(
            Panel.fit(
                "[bold yellow] PREDICTION MODE ENABLED[/bold yellow]\n"
                "[cyan]Will predict on test set after training[/cyan]",
                border_style="yellow",
            )
        )

    console.print("\n[bold cyan]Feature Configuration:[/bold cyan]")
    feature_table = Table(box=box.ROUNDED)
    feature_table.add_column("Model", style="cyan")
    feature_table.add_column("Features", style="yellow")

    for model_name in ["SVM", "LGBM", "MLP", "CNN", "DISAMBIGUATION"]:
        features_dict = getattr(config, f"{model_name}_FEATURES")
        enabled_features = [k for k, v in features_dict.items() if v]
        feature_table.add_row(model_name, ", ".join(enabled_features))

    console.print(feature_table)

    report = ReportGenerator(config.REPORT_FILE)
    report.add_content(f"Execution date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report.add_content(f"Random seed: {config.RANDOM_STATE}")
    report.add_content(f"N_SPLITS: {config.N_SPLITS}")
    report.add_content(f"Device: {DEVICE}")
    report.add_content(f"Save DeBERTa checkpoints: {config.SAVE_DEBERTA_CHECKPOINTS}")
    report.add_content(f"Prediction mode: {args.predict}")

    report.add_section("FEATURE CONFIGURATION")
    for model_name in ["SVM", "LGBM", "MLP", "CNN", "DISAMBIGUATION"]:
        features_dict = getattr(config, f"{model_name}_FEATURES")
        report.add_content(f"\n{model_name}:")
        for feat, enabled in features_dict.items():
            status = "enabled" if enabled else "disabled"
            report.add_content(f"  - {feat}: {status}")

    train_df, raw_embeddings = prepare_base_data(config, is_test=False)

    try:
        with open(config.BEST_PARAMS_FILE, "r", encoding="utf-8") as file:
            best_params = json.load(file)
    except FileNotFoundError:
        console.print("[yellow]Warning: using default parameters[/yellow]")
        best_params = {"meta_model_type": "LGBM"}

    y_train_raw = train_df["chef_id"].values
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    num_classes = len(le.classes_)

    table = Table(title="Dataset Information", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Total samples", f"{len(train_df):,}")
    table.add_row("Number of chefs", str(num_classes))
    table.add_row("Chef IDs", str(sorted(le.classes_)))
    console.print(table)

    report.add_section("DATASET INFORMATION")
    report.add_content(f"Total samples: {len(train_df)}")
    report.add_content(f"Number of chefs: {num_classes}")
    report.add_content(f"Chef IDs: {sorted(le.classes_)}")
    report.add_content("\nClass distribution:")
    class_counts = Counter(y_train_raw)
    for chef_id in sorted(class_counts.keys()):
        count = class_counts[chef_id]
        pct = 100 * count / len(y_train_raw)
        report.add_content(f"  Chef {chef_id}: {count} samples ({pct:.2f}%)")

    kfold = StratifiedKFold(
        n_splits=config.N_SPLITS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    start_time = time.time()
    (
        meta_features,
        disambiguation_oof,
        kfold_splits,
        all_fold_experts,
        oof_preds,
        fold_scores,
    ) = generate_oof_with_disambiguation(
        config,
        train_df,
        raw_embeddings,
        y_train,
        num_classes,
        kfold,
        best_params,
        le,
    )
    training_time = time.time() - start_time

    console.print("\n[bold cyan]Analyzing results...[/bold cyan]\n")

    report.add_section("INDIVIDUAL MODEL PERFORMANCE")
    perf_table = Table(title="Model Performance Summary", box=box.ROUNDED)
    perf_table.add_column("Model", style="cyan")
    perf_table.add_column("Mean Acc", style="green")
    perf_table.add_column("Std", style="yellow")
    perf_table.add_column("Min", style="red")
    perf_table.add_column("Max", style="magenta")

    for model in sorted(fold_scores.keys()):
        scores = fold_scores[model]
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        min_score = np.min(scores)
        max_score = np.max(scores)

        perf_table.add_row(
            model.upper(),
            f"{mean_score:.5f}",
            f"{std_score:.5f}",
            f"{min_score:.5f}",
            f"{max_score:.5f}",
        )

        report.add_content(f"\n{model.upper()}:")
        report.add_content(f"  Mean Accuracy: {mean_score:.5f} +/- {std_score:.5f}")
        report.add_content(f"  Range: [{min_score:.5f}, {max_score:.5f}]")
        report.add_content(f"  Fold scores: {[f'{s:.5f}' for s in scores]}")

    console.print(perf_table)

    console.print("\n[bold cyan]Analyzing model diversity...[/bold cyan]")
    model_names = sorted(oof_preds.keys())
    diversity_metrics = calculate_diversity_metrics(oof_preds, model_names, y_train)

    report.add_section("ENSEMBLE DIVERSITY METRICS")
    report.add_content(
        f"Q-statistic: {diversity_metrics['q_statistic_mean']:.4f} +/- "
        f"{diversity_metrics['q_statistic_std']:.4f}"
    )
    report.add_content(f"Disagreement rate: {diversity_metrics['disagreement_rate']:.4f}")
    report.add_content(
        f"Double fault: {diversity_metrics['double_fault_mean']:.4f} +/- "
        f"{diversity_metrics['double_fault_std']:.4f}"
    )

    corr_matrix, predictions = analyze_model_correlations(oof_preds, model_names)
    report.add_section("MODEL CORRELATION ANALYSIS")
    report.add_table(
        ["Model"] + model_names,
        [
            [model_names[i]] + [f"{corr_matrix[i, j]:.3f}" for j in range(len(model_names))]
            for i in range(len(model_names))
        ],
        title="Correlation Matrix (Spearman)",
    )

    disagreement_matrix, accuracy_when_disagree = analyze_disagreements(
        predictions, model_names, y_train
    )
    _ = disagreement_matrix

    report.add_section("MODEL DISAGREEMENT ANALYSIS")
    report.add_content("When models disagree, accuracy of each model:\n")
    for model in model_names:
        stats = accuracy_when_disagree[model]
        if stats["total"] > 0:
            acc = stats["correct"] / stats["total"]
            report.add_content(
                f"{model:>12}: {acc:.4f} ({stats['correct']}/{stats['total']} disagreements)"
            )

    confidence_stats = analyze_confidence_distribution(oof_preds, model_names, y_train)
    report.add_section("CONFIDENCE DISTRIBUTION ANALYSIS")
    for model in model_names:
        stats = confidence_stats[model]
        report.add_content(f"\n{model.upper()}:")
        report.add_content(f"  Mean confidence: {stats['mean_confidence']:.4f}")
        report.add_content(f"  Mean confidence (correct): {stats['mean_confidence_correct']:.4f}")
        report.add_content(f"  Mean confidence (wrong): {stats['mean_confidence_wrong']:.4f}")
        report.add_content(f"  Low confidence (<0.5): {stats['low_confidence_count']}")
        report.add_content(f"  High confidence (>0.9): {stats['high_confidence_count']}")

    calibration_stats = analyze_calibration(oof_preds, model_names, y_train)
    report.add_section("CALIBRATION ANALYSIS")
    for model in model_names:
        stats = calibration_stats[model]
        report.add_content(f"\n{model.upper()}:")
        report.add_content(f"  Expected Calibration Error: {stats['ece']:.4f}")

    uncertainty_stats = analyze_uncertainty(oof_preds, model_names, y_train)
    report.add_section("UNCERTAINTY ANALYSIS (ENTROPY)")
    for model in model_names:
        stats = uncertainty_stats[model]
        report.add_content(f"\n{model.upper()}:")
        report.add_content(f"  Mean entropy: {stats['mean_entropy']:.4f}")
        report.add_content(f"  Mean entropy (correct): {stats['mean_entropy_correct']:.4f}")
        report.add_content(f"  Mean entropy (wrong): {stats['mean_entropy_wrong']:.4f}")

    per_class_stats = analyze_per_class_performance(oof_preds, model_names, y_train, le)
    report.add_section("PER-CLASS PERFORMANCE ANALYSIS")
    report.add_content("Accuracy by chef for each model:\n")
    for chef_id in sorted(le.classes_):
        report.add_content(f"\nChef {chef_id}:")
        for model in model_names:
            acc = per_class_stats[model].get(chef_id, 0)
            report.add_content(f"  {model:>12}: {acc:.4f}")

    metrics_per_class, macro_avg, weighted_avg = analyze_per_class_metrics(oof_preds, y_train, le)
    report.add_section("DETAILED PER-CLASS METRICS")
    report.add_table(
        ["Chef ID", "Precision", "Recall", "F1-Score", "Support"],
        [
            [
                str(chef_id),
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1']:.4f}",
                str(metrics['support']),
            ]
            for chef_id, metrics in sorted(metrics_per_class.items())
        ],
        title="Per-Class Metrics",
    )
    report.add_content("\nMacro Average:")
    report.add_content(f"  Precision: {macro_avg['precision']:.4f}")
    report.add_content(f"  Recall: {macro_avg['recall']:.4f}")
    report.add_content(f"  F1-Score: {macro_avg['f1']:.4f}")
    report.add_content("\nWeighted Average:")
    report.add_content(f"  Precision: {weighted_avg['precision']:.4f}")
    report.add_content(f"  Recall: {weighted_avg['recall']:.4f}")
    report.add_content(f"  F1-Score: {weighted_avg['f1']:.4f}")

    cm_analysis = analyze_confusion_matrix_detailed(oof_preds, y_train, le)
    report.add_section("CONFUSION MATRIX ANALYSIS")
    report.add_content("Top 15 most confused pairs:\n")
    for i, (chef_a, chef_b, count) in enumerate(cm_analysis['top_confusions'], 1):
        report.add_content(f"  {i:2d}. Chef {chef_a} -> Chef {chef_b}: {count} errors")

    disambiguation_stats = analyze_disambiguation_effectiveness(disambiguation_oof, y_train, le, config)
    report.add_section("DISAMBIGUATION EXPERTS ANALYSIS")
    for pair, stats in disambiguation_stats.items():
        report.add_content(f"\nChef {pair[0]} vs Chef {pair[1]}:")
        report.add_content(f"  Accuracy: {stats['accuracy']:.4f}")
        report.add_content(f"  Samples: {stats['n_samples']}")
        report.add_content(f"  Mean confidence: {stats['mean_confidence']:.4f}")

    error_analysis = analyze_error_patterns(oof_preds, y_train, le, config)
    report.add_section("ERROR PATTERN ANALYSIS")
    report.add_content(f"Total errors: {error_analysis['total_errors']}")
    report.add_content(f"Error rate: {error_analysis['error_rate']:.4f}\n")

    console.print(Panel.fit("[bold yellow]Evaluating final ensemble...[/bold yellow]", border_style="yellow"))
    mean_acc, std_acc, mean_corrections = evaluate_meta_with_disambiguation(
        meta_features,
        y_train,
        config,
        best_params,
        le,
        disambiguation_oof,
        kfold_splits,
        all_fold_experts,
        oof_preds,
    )

    report.add_section("FINAL ENSEMBLE PERFORMANCE")
    report.add_content(f"Mean Accuracy: {mean_acc:.5f} +/- {std_acc:.5f}")
    report.add_content(f"Mean corrections per fold: {mean_corrections:.1f}")
    report.add_content(f"Total training time: {training_time:.2f}s")
    report.add_content(f"Time per fold: {training_time / config.N_SPLITS:.2f}s")

    if args.predict:
        console.print("\n")
        console.print(Panel.fit("[bold green]RUNNING TEST PREDICTION[/bold green]", border_style="green"))
        test_df, raw_embeddings_test = prepare_base_data(config, is_test=True)
        console.print(f"[green]Loaded test set:[/green] {len(test_df)} samples")
        final_predictions = train_final_models_and_predict(
            config,
            train_df,
            test_df,
            raw_embeddings,
            raw_embeddings_test,
            y_train,
            le,
            best_params,
            meta_features,
        )
        predictions_df = pd.DataFrame({
            "id": test_df.index if "id" not in test_df.columns else test_df["id"],
            "chef_id": final_predictions,
        })
        predictions_df.to_csv(config.PREDICTIONS_FILE, index=False)
        console.print(f"[green]Predictions saved to:[/green] [cyan]{config.PREDICTIONS_FILE}[/cyan]")

    report.save()


if __name__ == "__main__":
    main()
