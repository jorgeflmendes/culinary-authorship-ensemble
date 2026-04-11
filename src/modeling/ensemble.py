"""Ensembling, calibration, and disambiguation models."""

import lightgbm as lgb
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score

from ..runtime import console

class SimpleCalibratedEnsemble:
    def __init__(self, problem_classes=[1533, 8688, 3288]):
        self.problem_classes = problem_classes
        self.calibrators = {}
        self.le = None

    def fit_calibration(self, X, y, predictions, le):
        self.le = le

        for chef_id in self.problem_classes:
            try:
                class_idx = np.where(le.classes_ == chef_id)[0][0]
            except IndexError:
                continue

            y_binary = (y == class_idx).astype(int)
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(predictions[:, class_idx], y_binary)
            self.calibrators[class_idx] = calibrator

    def apply_calibration(self, predictions):
        calibrated_preds = predictions.copy()

        for class_idx, calibrator in self.calibrators.items():
            calibrated_preds[:, class_idx] = calibrator.predict(
                predictions[:, class_idx]
            )

        row_sums = calibrated_preds.sum(axis=1, keepdims=True)
        return calibrated_preds / row_sums

class EnhancedDisambiguationExpert:
    """Enhanced disambiguation expert with multiple models"""
    def __init__(self, chef_a, chef_b, le):
        self.chef_a = chef_a
        self.chef_b = chef_b
        self.le = le
        self.class_a_idx = np.where(le.classes_ == chef_a)[0][0]
        self.class_b_idx = np.where(le.classes_ == chef_b)[0][0]
        self.models = []

    def train(self, X_train, y_train, X_val, y_val):
        train_mask = np.isin(
            y_train, [self.class_a_idx, self.class_b_idx]
        )
        val_mask = np.isin(y_val, [self.class_a_idx, self.class_b_idx])

        if train_mask.sum() < 10 or val_mask.sum() < 5:
            console.print(
                f"  [yellow]⚠[/yellow] Not enough samples for "
                f"{self.chef_a} vs {self.chef_b}"
            )
            return None

        X_train_binary = X_train[train_mask]
        y_train_binary = (y_train[train_mask] == self.class_a_idx).astype(
            int
        )

        X_val_binary = X_val[val_mask]
        y_val_binary = (y_val[val_mask] == self.class_a_idx).astype(int)

        lgbm_model_1 = lgb.LGBMClassifier(
            n_estimators=1000,
            max_depth=10,
            learning_rate=0.008,
            random_state=42,
            subsample=0.88,
            colsample_bytree=0.88,
            min_child_weight=2,
            verbosity=-1,
        )
        lgbm_model_1.fit(X_train_binary, y_train_binary)

        lgbm_model_2 = lgb.LGBMClassifier(
            n_estimators=800,
            max_depth=7,
            learning_rate=0.012,
            random_state=43,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=4,
            verbosity=-1,
        )
        lgbm_model_2.fit(X_train_binary, y_train_binary)

        lgbm_model_3 = lgb.LGBMClassifier(
            n_estimators=1200,
            max_depth=6,
            learning_rate=0.005,
            random_state=44,
            subsample=0.90,
            colsample_bytree=0.90,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=0.1,
            verbosity=-1,
        )
        lgbm_model_3.fit(X_train_binary, y_train_binary)

        self.models = [lgbm_model_1, lgbm_model_2, lgbm_model_3]

        probs = []
        for model in self.models:
            probs.append(model.predict_proba(X_val_binary)[:, 1])

        ensemble_probs = np.mean(probs, axis=0)
        ensemble_pred = (ensemble_probs > 0.5).astype(int)

        acc = accuracy_score(y_val_binary, ensemble_pred)
        console.print(
            f"  [green]✓[/green] Disambiguation {self.chef_a} vs "
            f"{self.chef_b}: [cyan]{acc:.4f}[/cyan]"
        )

        return acc

    def predict(self, X):
        if not self.models:
            return None

        probs = []
        for model in self.models:
            probs.append(model.predict_proba(X)[:, 1])

        return np.mean(probs, axis=0)

def train_disambiguation_experts(
    X_train, y_train, X_val, y_val, config, le
):
    experts = {}

    console.print("\n  [bold cyan]🎯 Training Enhanced Disambiguation Experts:[/bold cyan]")

    for chef_a, chef_b in config.AMBIGUOUS_PAIRS:
        expert = EnhancedDisambiguationExpert(chef_a, chef_b, le)
        acc = expert.train(X_train, y_train, X_val, y_val)

        if acc is not None:
            experts[(chef_a, chef_b)] = expert

    return experts

