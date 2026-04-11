"""Final-model training and test-time inference workflows."""

import gc
import os
import random

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from rich.panel import Panel
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..features import assemble_features, extract_finetuned_embeddings
from ..modeling.classical import train_lgbm, train_svm_rbf
from ..modeling.ensemble import EnhancedDisambiguationExpert, SimpleCalibratedEnsemble
from ..modeling.neural import EnhancedTextCNN, load_glove_embeddings, train_fixed_cnn, train_mlp
from ..modeling.transformer import TransformerDataset, get_llrd_optimizer, get_transformer_predictions, train_transformer_epoch
from ..runtime import DEVICE, console

def train_final_models_and_predict(config, train_df, test_df, raw_embeddings_train,
                                   raw_embeddings_test, y_train, le, best_params,
                                   meta_features):
    console.print(
        Panel.fit(
            "[bold green]TRAINING FINAL MODELS ON FULL DATASET[/bold green]",
            border_style="green",
        )
    )

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    num_classes = len(le.classes_)

    console.print("\n[yellow]→[/yellow] Training final DeBERTa on full training data...")
    model_name = config.TRANSFORMER_MODELS["deberta"]

    final_deberta_path = os.path.join(config.MODELS_DIR, "deberta_final.pth")

    if os.path.exists(final_deberta_path):
        console.print(f"[green]✓[/green] Loading final DeBERTa from {final_deberta_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        deberta_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes
        ).to(DEVICE)
        deberta_model.load_state_dict(torch.load(final_deberta_path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        g = torch.Generator()
        g.manual_seed(config.RANDOM_STATE)

        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)

        train_dataset = TransformerDataset(
            train_df.text_for_transformers.values,
            y_train,
            tokenizer,
            config.TRANSFORMER_MAX_LENGTH,
        )

        accumulation_steps = config.GRADIENT_ACCUMULATION_STEPS.get("deberta", 1)
        micro_batch_size = config.TRANSFORMER_BATCH_SIZE // accumulation_steps

        train_loader = DataLoader(
            train_dataset,
            batch_size=micro_batch_size,
            shuffle=True,
            num_workers=2,
            worker_init_fn=seed_worker,
            generator=g,
        )

        deberta_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes
        ).to(DEVICE)

        optimizer = get_llrd_optimizer(
            deberta_model, config.TRANSFORMER_LR, config.LLRD_DECAY_RATE
        )
        total_steps = len(train_loader) * config.TRANSFORMER_EPOCHS
        warmup_steps = int(total_steps * config.TRANSFORMER_WARMUP_RATIO)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        optimizer.zero_grad()
        for epoch in range(config.TRANSFORMER_EPOCHS):
            train_loss = train_transformer_epoch(
                deberta_model,
                train_loader,
                optimizer,
                scheduler,
                accumulation_steps=accumulation_steps,
            )
            console.print(f"  Epoch {epoch+1}: Loss = [cyan]{train_loss:.4f}[/cyan]")

        torch.save(deberta_model.state_dict(), final_deberta_path)
        console.print(f"[green]✓[/green] Saved final DeBERTa to {final_deberta_path}")

    console.print("[cyan]→ Predicting with DeBERTa on test set...[/cyan]")
    test_dataset = TransformerDataset(
        test_df.text_for_transformers.values,
        np.zeros(len(test_df)),  
        tokenizer,
        config.TRANSFORMER_MAX_LENGTH,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.TRANSFORMER_BATCH_SIZE * 2,
        num_workers=2,
    )

    deberta_test_preds = get_transformer_predictions(deberta_model, test_loader)

    console.print("[cyan]→ Extracting finetuned embeddings...[/cyan]")
    finetuned_embeddings_train = extract_finetuned_embeddings(
        deberta_model,
        train_df.text_for_transformers.values.tolist(),
        tokenizer,
        config,
        batch_size=16
    )
    finetuned_embeddings_test = extract_finetuned_embeddings(
        deberta_model,
        test_df.text_for_transformers.values.tolist(),
        tokenizer,
        config,
        batch_size=16
    )

    to_delete = ["deberta_model", "tokenizer", "train_dataset", "test_loader"]
    for varname in to_delete:
        if varname in locals():
            del locals()[varname]
    gc.collect()
    torch.cuda.empty_cache()

    console.print("\n[yellow]→[/yellow] Preparing features for train and test...")

    vec = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
    )
    tfidf_train_full = vec.fit_transform(train_df["full_recipe_text_cleaned"])
    tfidf_test_full = vec.transform(test_df["full_recipe_text_cleaned"])

    selector = SelectKBest(chi2, k=min(config.TFIDF_K_BEST, tfidf_train_full.shape[1]))
    tfidf_train_selected = selector.fit_transform(tfidf_train_full, y_train)
    tfidf_test_selected = selector.transform(tfidf_test_full)

    vec_ingredients = TfidfVectorizer(
        max_features=config.INGREDIENTS_TFIDF_MAX_FEATURES,
        ngram_range=(1, 2),
    )
    tfidf_ing_train = vec_ingredients.fit_transform(train_df["ingredients_text"])
    tfidf_ing_test = vec_ingredients.transform(test_df["ingredients_text"])

    mlb = MultiLabelBinarizer()
    tags_train = mlb.fit_transform(train_df["tags"])
    tags_test = mlb.transform(test_df["tags"])

    manual_feat_cols = [
        "num_ingredients", "num_steps", "num_tags", "recipe_name_len",
        "description_len", "avg_step_length", "avg_ingredient_length",
        "steps_ingredients_ratio", "year", "month", "baking_score",
        "savory_score", "simple_score", "baking_vs_savory", "baking_vs_simple",
        "savory_vs_simple", "baking_technique_count", "savory_technique_count",
        "technique_ratio", "name_dessert_score", "name_savory_score",
        "complexity_score", "complexity_per_ingredient", "is_weekend",
        "quarter", "year_month", "days_since_start", "quarter_sin",
        "quarter_cos", "month_sin", "month_cos", "unique_ingredient_ratio",
        "ingredient_diversity", "short_steps_ratio", "long_steps_ratio",
        "has_dessert_tag", "has_main_dish_tag", "has_quick_tag",
        "steps_per_ingredient", "words_per_step", "chars_per_ingredient",
        "name_has_number", "name_word_count",
    ]

    cuisine_keywords = ["italian", "asian", "mexican", "american", "french"]
    manual_feat_cols.extend([f"has_{c}" for c in cuisine_keywords])

    techniques = ["bake", "fry", "grill", "roast", "steam", "boil"]
    manual_feat_cols.extend([f"uses_{t}" for t in techniques])

    scaler_manual = MinMaxScaler()
    manual_feats_train = scaler_manual.fit_transform(train_df[manual_feat_cols])
    manual_feats_test = scaler_manual.transform(test_df[manual_feat_cols])

    advanced_text_feat_cols = ["word_count", "char_count", "avg_word_length", "stopword_ratio"]
    scaler_adv = MinMaxScaler()
    advanced_text_feats_train = scaler_adv.fit_transform(train_df[advanced_text_feat_cols])
    advanced_text_feats_test = scaler_adv.transform(test_df[advanced_text_feat_cols])

    chef_specific_feat_cols = [
        "chef_1533_score", "chef_8688_score", "chef_3288_score",
        "chef_1533_vs_8688", "chef_1533_vs_3288", "chef_8688_vs_3288",
    ]
    scaler_chef = MinMaxScaler()
    chef_specific_feats_train = scaler_chef.fit_transform(train_df[chef_specific_feat_cols])
    chef_specific_feats_test = scaler_chef.transform(test_df[chef_specific_feat_cols])

    console.print("\n[yellow]→[/yellow] Training final SVM...")
    X_train_svm = assemble_features(
        config.SVM_FEATURES,
        tfidf_text=tfidf_train_selected,
        tfidf_ingredients=tfidf_ing_train,
        tags=tags_train,
        manual_features=manual_feats_train,
        embeddings_pretrained=raw_embeddings_train,
        embeddings_finetuned=finetuned_embeddings_train,
        advanced_text=advanced_text_feats_train,
        chef_specific=chef_specific_feats_train,
    )
    X_test_svm = assemble_features(
        config.SVM_FEATURES,
        tfidf_text=tfidf_test_selected,
        tfidf_ingredients=tfidf_ing_test,
        tags=tags_test,
        manual_features=manual_feats_test,
        embeddings_pretrained=raw_embeddings_test,
        embeddings_finetuned=finetuned_embeddings_test,
        advanced_text=advanced_text_feats_test,
        chef_specific=chef_specific_feats_test,
    )

    svm_model = train_svm_rbf(X_train_svm, y_train, params=config.SVM_RBF_PARAMS)
    svm_test_preds = svm_model.predict_proba(X_test_svm)
    console.print("[green]✓[/green] SVM predictions complete")

    console.print("\n[yellow]→[/yellow] Training final LightGBM...")
    X_train_lgbm = assemble_features(
        config.LGBM_FEATURES,
        tfidf_text=tfidf_train_selected,
        tfidf_ingredients=tfidf_ing_train,
        tags=tags_train,
        manual_features=manual_feats_train,
        embeddings_pretrained=raw_embeddings_train,
        embeddings_finetuned=finetuned_embeddings_train,
        advanced_text=advanced_text_feats_train,
        chef_specific=chef_specific_feats_train,
    )
    X_test_lgbm = assemble_features(
        config.LGBM_FEATURES,
        tfidf_text=tfidf_test_selected,
        tfidf_ingredients=tfidf_ing_test,
        tags=tags_test,
        manual_features=manual_feats_test,
        embeddings_pretrained=raw_embeddings_test,
        embeddings_finetuned=finetuned_embeddings_test,
        advanced_text=advanced_text_feats_test,
        chef_specific=chef_specific_feats_test,
    )

    lgbm_params = {
        "n_estimators": 800,
        "max_depth": 9,
        "learning_rate": 0.015,
        "subsample": 0.88,
        "colsample_bytree": 0.88,
        "min_child_weight": 2,
        "reg_alpha": 0.05,
        "reg_lambda": 0.05,
    }
    lgbm_model = train_lgbm(X_train_lgbm, y_train, params=lgbm_params)
    lgbm_test_preds = lgbm_model.predict_proba(X_test_lgbm)
    console.print("[green]✓[/green] LightGBM predictions complete")

    console.print("\n[yellow]→[/yellow] Training final MLP...")
    X_train_mlp = assemble_features(
        config.MLP_FEATURES,
        tfidf_text=tfidf_train_selected,
        tfidf_ingredients=tfidf_ing_train,
        tags=tags_train,
        manual_features=manual_feats_train,
        embeddings_pretrained=raw_embeddings_train,
        embeddings_finetuned=finetuned_embeddings_train,
        advanced_text=advanced_text_feats_train,
        chef_specific=chef_specific_feats_train,
    )
    X_test_mlp = assemble_features(
        config.MLP_FEATURES,
        tfidf_text=tfidf_test_selected,
        tfidf_ingredients=tfidf_ing_test,
        tags=tags_test,
        manual_features=manual_feats_test,
        embeddings_pretrained=raw_embeddings_test,
        embeddings_finetuned=finetuned_embeddings_test,
        advanced_text=advanced_text_feats_test,
        chef_specific=chef_specific_feats_test,
    )

    mlp_model = train_mlp(
        X_train_mlp,
        y_train,
        X_train_mlp.shape[1],
        num_classes,
        config,
    )
    mlp_model.eval()

    with torch.no_grad():
        test_tensor = torch.tensor(X_test_mlp.toarray(), dtype=torch.float32).to(DEVICE)
        mlp_test_preds = torch.softmax(mlp_model(test_tensor), dim=1).cpu().numpy()
    console.print("[green]✓[/green] MLP predictions complete")

    console.print("\n[yellow]→[/yellow] Training final CNN...")
    tokenizer_deep = Tokenizer(num_words=config.CNN_MAX_VOCAB_SIZE)
    all_texts = pd.concat([train_df["full_recipe_text_cleaned"], 
                          test_df["full_recipe_text_cleaned"]])
    tokenizer_deep.fit_on_texts(all_texts)

    X_train_seq = tokenizer_deep.texts_to_sequences(train_df["full_recipe_text_cleaned"])
    X_test_seq = tokenizer_deep.texts_to_sequences(test_df["full_recipe_text_cleaned"])

    X_train_pad = pad_sequences(X_train_seq, maxlen=config.CNN_MAX_LEN, 
                                padding="post", truncating="post")
    X_test_pad = pad_sequences(X_test_seq, maxlen=config.CNN_MAX_LEN, 
                              padding="post", truncating="post")

    embedding_matrix = load_glove_embeddings(
        config.GLOVE_EMBEDDING_PATH,
        tokenizer_deep.word_index,
        config.CNN_MAX_VOCAB_SIZE,
        config.CNN_EMBEDDING_DIM,
    )

    cnn_extra_features_train = []
    if config.CNN_FEATURES.get("manual_features", False):
        cnn_extra_features_train.append(manual_feats_train)
    if config.CNN_FEATURES.get("advanced_text", False):
        cnn_extra_features_train.append(advanced_text_feats_train)

    X_train_extra = np.hstack(cnn_extra_features_train)

    cnn_extra_features_test = []
    if config.CNN_FEATURES.get("manual_features", False):
        cnn_extra_features_test.append(manual_feats_test)
    if config.CNN_FEATURES.get("advanced_text", False):
        cnn_extra_features_test.append(advanced_text_feats_test)

    X_test_extra = np.hstack(cnn_extra_features_test)

    X_train_pad_inner, X_val_pad, X_train_extra_inner, X_val_extra, y_train_inner, y_val = (
        train_test_split(X_train_pad, X_train_extra, y_train, 
                        test_size=0.1, random_state=config.RANDOM_STATE, stratify=y_train)
    )

    cnn_model = EnhancedTextCNN(
        config.CNN_MAX_VOCAB_SIZE,
        config.CNN_EMBEDDING_DIM,
        config.CNN_N_FILTERS,
        config.CNN_FILTER_SIZES,
        num_classes,
        config.CNN_DROPOUT,
        num_extra_features=X_train_extra.shape[1],
        pretrained_embedding=embedding_matrix,
        attn_heads=6,
    ).to(DEVICE)

    cnn_model = train_fixed_cnn(
        cnn_model,
        X_train_pad_inner,
        X_train_extra_inner,
        y_train_inner,
        X_val_pad,
        X_val_extra,
        y_val,
        config,
    )

    cnn_model.eval()
    with torch.no_grad():
        text_tensor = torch.tensor(X_test_pad, dtype=torch.long).to(DEVICE)
        extra_tensor = torch.tensor(X_test_extra, dtype=torch.float32).to(DEVICE)
        cnn_test_preds = torch.softmax(cnn_model(text_tensor, extra_tensor), dim=1).cpu().numpy()
    console.print("[green]✓[/green] CNN predictions complete")

    console.print("\n[yellow]→[/yellow] Training final disambiguation experts...")

    X_train_disambiguation = assemble_features(
        config.DISAMBIGUATION_FEATURES,
        tfidf_text=tfidf_train_selected,
        tfidf_ingredients=tfidf_ing_train,
        tags=tags_train,
        manual_features=manual_feats_train,
        embeddings_pretrained=raw_embeddings_train,
        embeddings_finetuned=finetuned_embeddings_train,
        advanced_text=advanced_text_feats_train,
        chef_specific=chef_specific_feats_train,
    )

    X_test_disambiguation = assemble_features(
        config.DISAMBIGUATION_FEATURES,
        tfidf_text=tfidf_test_selected,
        tfidf_ingredients=tfidf_ing_test,
        tags=tags_test,
        manual_features=manual_feats_test,
        embeddings_pretrained=raw_embeddings_test,
        embeddings_finetuned=finetuned_embeddings_test,
        advanced_text=advanced_text_feats_test,
        chef_specific=chef_specific_feats_test,
    )

    X_train_dis_inner, X_val_dis, y_train_dis_inner, y_val_dis = train_test_split(
        X_train_disambiguation, y_train,
        test_size=0.1, random_state=config.RANDOM_STATE, stratify=y_train
    )

    final_disambiguation_experts = {}
    for chef_a, chef_b in config.AMBIGUOUS_PAIRS:
        expert = EnhancedDisambiguationExpert(chef_a, chef_b, le)
        acc = expert.train(X_train_dis_inner, y_train_dis_inner, X_val_dis, y_val_dis)
        if acc is not None:
            final_disambiguation_experts[(chef_a, chef_b)] = expert

    disambiguation_test_preds = {}
    for (chef_a, chef_b), expert in final_disambiguation_experts.items():
        probs = expert.predict(X_test_disambiguation)
        if probs is not None:
            disambiguation_test_preds[(chef_a, chef_b)] = probs

    console.print("[green]✓[/green] Disambiguation experts predictions complete")

    console.print("\n[yellow]→[/yellow] Combining test predictions...")

    all_test_features = []
    all_test_features.append(deberta_test_preds)
    all_test_features.append(svm_test_preds)
    all_test_features.append(lgbm_test_preds)
    all_test_features.append(mlp_test_preds)
    all_test_features.append(cnn_test_preds)

    for pair in config.AMBIGUOUS_PAIRS:
        if pair in disambiguation_test_preds:
            all_test_features.append(disambiguation_test_preds[pair].reshape(-1, 1))
        else:

            all_test_features.append(np.zeros((len(test_df), 1)))

    meta_features_test = np.hstack(all_test_features)

    console.print("\n[yellow]→[/yellow] Training final meta-model on full data...")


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

    all_train_features_full = []

    console.print("[cyan]→ Getting full model predictions on train set...[/cyan]")

    svm_train_preds_full = svm_model.predict_proba(X_train_svm)
    lgbm_train_preds_full = lgbm_model.predict_proba(X_train_lgbm)

    mlp_model.eval()
    with torch.no_grad():
        train_tensor = torch.tensor(X_train_mlp.toarray(), dtype=torch.float32).to(DEVICE)
        mlp_train_preds_full = torch.softmax(mlp_model(train_tensor), dim=1).cpu().numpy()

    cnn_model.eval()
    with torch.no_grad():
        text_tensor = torch.tensor(X_train_pad, dtype=torch.long).to(DEVICE)
        extra_tensor = torch.tensor(X_train_extra, dtype=torch.float32).to(DEVICE)
        cnn_train_preds_full = torch.softmax(cnn_model(text_tensor, extra_tensor), dim=1).cpu().numpy()

    console.print("[cyan]→ Getting DeBERTa predictions on train set...[/cyan]")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    deberta_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_classes
    ).to(DEVICE)
    deberta_model.load_state_dict(torch.load(final_deberta_path))

    train_dataset = TransformerDataset(
        train_df.text_for_transformers.values,
        y_train,
        tokenizer,
        config.TRANSFORMER_MAX_LENGTH,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.TRANSFORMER_BATCH_SIZE * 2,
        num_workers=2,
    )
    deberta_train_preds_full = get_transformer_predictions(deberta_model, train_loader)

    del deberta_model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    disambiguation_train_preds_full = {}
    for (chef_a, chef_b), expert in final_disambiguation_experts.items():
        probs = expert.predict(X_train_disambiguation)
        if probs is not None:
            disambiguation_train_preds_full[(chef_a, chef_b)] = probs

    all_train_features_full.append(deberta_train_preds_full)
    all_train_features_full.append(svm_train_preds_full)
    all_train_features_full.append(lgbm_train_preds_full)
    all_train_features_full.append(mlp_train_preds_full)
    all_train_features_full.append(cnn_train_preds_full)

    for pair in config.AMBIGUOUS_PAIRS:
        if pair in disambiguation_train_preds_full:
            all_train_features_full.append(disambiguation_train_preds_full[pair].reshape(-1, 1))
        else:
            all_train_features_full.append(np.zeros((len(train_df), 1)))

    meta_features_train_full = np.hstack(all_train_features_full)

    final_meta_model.fit(meta_features, y_train)
    console.print("[green]✓[/green] Final meta-model trained")

    console.print("\n[yellow]→[/yellow] Making final predictions with calibration...")

    calibrator = SimpleCalibratedEnsemble(problem_classes=config.PROBLEM_CLASSES)
    train_proba = final_meta_model.predict_proba(meta_features_train_full)
    calibrator.fit_calibration(
        meta_features_train_full,
        y_train,
        train_proba,
        le,
    )

    test_proba = final_meta_model.predict_proba(meta_features_test)
    test_proba_calibrated = calibrator.apply_calibration(test_proba)

    test_preds = np.argmax(test_proba_calibrated, axis=1)
    max_confidences = np.max(test_proba_calibrated, axis=1)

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

    disambiguation_corrections = 0
    for i in range(len(test_preds)):
        predicted_class = test_preds[i]
        confidence = max_confidences[i]

        if confidence < config.DISAMBIGUATION_THRESHOLD:
            for class_a_idx, class_b_idx, (chef_a, chef_b) in ambiguous_class_pairs:
                if predicted_class in [class_a_idx, class_b_idx]:
                    if (chef_a, chef_b) in disambiguation_test_preds:
                        expert_score = disambiguation_test_preds[(chef_a, chef_b)][i]

                        if expert_score > 0.5:
                            new_pred = class_a_idx
                        else:
                            new_pred = class_b_idx

                        if new_pred != predicted_class:
                            test_preds[i] = new_pred
                            disambiguation_corrections += 1

                    break

    console.print(f"[green]✓[/green] Applied {disambiguation_corrections} disambiguation corrections")

    final_predictions = le.inverse_transform(test_preds)

    return final_predictions

