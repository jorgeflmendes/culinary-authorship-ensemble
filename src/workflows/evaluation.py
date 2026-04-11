"""Meta-model evaluation workflows."""

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from ..runtime import console

def evaluate_meta_with_disambiguation(
    meta_features,
    y_train,
    config,
    best_params,
    le,
    disambiguation_oof,
    kfold_splits,
    all_fold_experts,
    oof_preds,
):
    fold_accuracies = []
    fold_corrections = []

    console.print(
        Panel.fit(
            "[bold yellow]EVALUATING META-MODEL WITH ENHANCED "
            "DISAMBIGUATION CASCADE[/bold yellow]",
            border_style="yellow",
        )
    )

    calibrator = SimpleCalibratedEnsemble(
        problem_classes=config.PROBLEM_CLASSES
    )

    ambiguous_class_pairs = []
    for chef_a, chef_b in config.AMBIGUOUS_PAIRS:
        try:
            class_a_idx = np.where(le.classes_ == chef_a)[0][0]
            class_b_idx = np.where(le.classes_ == chef_b)[0][0]
            ambiguous_class_pairs.append(
                (class_a_idx, class_b_idx, (chef_a, chef_b))
            )
        except IndexError:
            continue

    for fold, (train_idx, val_idx) in enumerate(kfold_splits):
        X_meta_train = meta_features[train_idx]
        X_meta_val = meta_features[val_idx]
        y_meta_train = y_train[train_idx]
        y_meta_val = y_train[val_idx]

        meta_model_type = best_params.get("meta_model_type", "LGBM")

        if meta_model_type == "Voting":
            clf1 = LogisticRegression(
                C=1.5,
                max_iter=2500,
                random_state=config.RANDOM_STATE,
            )
            clf2 = lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.04,
                max_depth=7,
                random_state=config.RANDOM_STATE,
                verbosity=-1,
            )
            clf3 = lgb.LGBMClassifier(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=8,
                random_state=config.RANDOM_STATE + 1,
                verbosity=-1,
            )
            final_meta_model = VotingClassifier(
                estimators=[("lr", clf1), ("lgbm1", clf2), ("lgbm2", clf3)],
                voting="soft",
            )
        else:
            final_meta_model = lgb.LGBMClassifier(
                n_estimators=700,
                learning_rate=0.02,
                max_depth=8,
                subsample=0.88,
                colsample_bytree=0.88,
                min_child_weight=2,
                reg_alpha=0.05,
                reg_lambda=0.05,
                random_state=config.RANDOM_STATE,
                verbosity=-1,
            )

        final_meta_model.fit(X_meta_train, y_meta_train)

        val_proba = final_meta_model.predict_proba(X_meta_val)

        if fold == 0:
            calibrator.fit_calibration(
                X_meta_train,
                y_meta_train,
                final_meta_model.predict_proba(X_meta_train),
                le,
            )

        val_proba_calibrated = calibrator.apply_calibration(val_proba)

        val_preds = np.argmax(val_proba_calibrated, axis=1)
        max_confidences = np.max(val_proba_calibrated, axis=1)

        disambiguation_corrections = 0
        fold_experts = all_fold_experts[fold]

        for i in range(len(val_preds)):
            predicted_class = val_preds[i]
            confidence = max_confidences[i]

            if confidence < config.DISAMBIGUATION_THRESHOLD:
                for (
                    class_a_idx,
                    class_b_idx,
                    (chef_a, chef_b),
                ) in ambiguous_class_pairs:
                    if predicted_class in [class_a_idx, class_b_idx]:
                        expert_score = disambiguation_oof[
                            (chef_a, chef_b)
                        ][val_idx[i]]

                        if expert_score > 0.5:
                            new_pred = class_a_idx
                        else:
                            new_pred = class_b_idx

                        if new_pred != predicted_class:
                            val_preds[i] = new_pred
                            disambiguation_corrections += 1

                        break

        fold_score = accuracy_score(y_meta_val, val_preds)
        fold_accuracies.append(fold_score)
        fold_corrections.append(disambiguation_corrections)

        console.print(
            f"  Fold {fold + 1}: [green]{fold_score:.5f}[/green] "
            f"({disambiguation_corrections} corrections)"
        )

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_corrections = np.mean(fold_corrections)

    return mean_acc, std_acc, mean_corrections

