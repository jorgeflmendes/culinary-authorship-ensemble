"""Cross-validation and out-of-fold generation workflows."""

import gc
import os
import random

import lightgbm as lgb
import numpy as np
import torch
from rich.panel import Panel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..features import assemble_features, extract_finetuned_embeddings
from ..modeling.classical import train_lgbm, train_svm_rbf
from ..modeling.ensemble import EnhancedDisambiguationExpert
from ..modeling.neural import EnhancedTextCNN, load_glove_embeddings, train_fixed_cnn, train_mlp
from ..modeling.transformer import TransformerDataset, get_llrd_optimizer, get_transformer_predictions, train_transformer_epoch
from ..runtime import DEVICE, console

def generate_oof_with_disambiguation(
    config,
    train_df,
    raw_embeddings,
    y_train,
    num_classes,
    kfold,
    best_params,
    le,
):
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    model_set = ["deberta", "svm_rbf", "lgbm", "mlp", "cnn"]

    oof_preds = {
        model: np.zeros((len(y_train), num_classes)) for model in model_set
    }

    fold_scores = {model: [] for model in model_set}

    disambiguation_oof = {
        pair: np.zeros(len(y_train)) for pair in config.AMBIGUOUS_PAIRS
    }

    all_fold_experts = []
    finetuned_embeddings_all = np.zeros((len(y_train), 1024))
    kfold_splits = list(kfold.split(train_df, y_train))

    base_lgbm_params = {
        "n_estimators": 800,
        "max_depth": 9,
        "learning_rate": 0.015,
        "subsample": 0.88,
        "colsample_bytree": 0.88,
        "min_child_weight": 2,
        "reg_alpha": 0.05,
        "reg_lambda": 0.05,
    }

    for fold, (train_idx, val_idx) in enumerate(kfold_splits):
        console.print(
            Panel.fit(
                f"[bold magenta]FOLD {fold + 1}/{config.N_SPLITS}[/bold magenta]",
                border_style="magenta",
            )
        )

        train_df_fold = train_df.iloc[train_idx]
        val_df_fold = train_df.iloc[val_idx]
        y_train_fold = y_train[train_idx]
        y_val_fold = y_train[val_idx]

        model_name = config.TRANSFORMER_MODELS["deberta"]
        model_name_short = model_name.split("/")[-1]
        cache_filename = (
            f"transformer_oof_{model_name_short}_fold{fold}_"
            f"seed{config.RANDOM_STATE}_len{config.TRANSFORMER_MAX_LENGTH}_"
            f"eps{config.TRANSFORMER_EPOCHS}_lr{config.TRANSFORMER_LR}_"
            f"llrd{config.LLRD_DECAY_RATE}.npy"
        )
        cache_filepath = os.path.join(config.CACHE_DIR, cache_filename)

        checkpoint_path = os.path.join(
            config.CHECKPOINT_DIR,
            f"deberta_fold{fold}_seed{config.RANDOM_STATE}.pth"
        )

        if os.path.exists(cache_filepath):
            console.print(
                f"[green]✓[/green] Loading DeBERTa predictions from cache"
            )
            oof_preds["deberta"][val_idx] = np.load(cache_filepath)

            if os.path.exists(checkpoint_path):
                console.print(
                    f"[green]✓[/green] Loading DeBERTa checkpoint for embeddings"
                )
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, num_labels=num_classes
                ).to(DEVICE)
                model.load_state_dict(torch.load(checkpoint_path))

                console.print("  [cyan]→ Extracting finetuned embeddings for train set...[/cyan]")
                train_texts = train_df_fold.text_for_transformers.values.tolist()
                train_embeddings = extract_finetuned_embeddings(
                    model, train_texts, tokenizer, config
                )
                finetuned_embeddings_all[train_idx] = train_embeddings

                console.print("  [cyan]→ Extracting finetuned embeddings for val set...[/cyan]")
                val_texts = val_df_fold.text_for_transformers.values.tolist()
                val_embeddings = extract_finetuned_embeddings(
                    model, val_texts, tokenizer, config
                )
                finetuned_embeddings_all[val_idx] = val_embeddings

                del model, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
        else:
            console.print(
                "[yellow]→[/yellow] Training DeBERTa (will be cached)..."
            )
            accumulation_steps = config.GRADIENT_ACCUMULATION_STEPS.get(
                "deberta", 1
            )

            g = torch.Generator()
            g.manual_seed(config.RANDOM_STATE)

            def seed_worker(worker_id):
                worker_seed = torch.initial_seed() % 2**32
                np.random.seed(worker_seed)
                random.seed(worker_seed)

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            micro_batch_size = (
                config.TRANSFORMER_BATCH_SIZE // accumulation_steps
            )

            train_dataset = TransformerDataset(
                train_df_fold.text_for_transformers.values,
                y_train_fold,
                tokenizer,
                config.TRANSFORMER_MAX_LENGTH,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=micro_batch_size,
                shuffle=True,
                num_workers=2,
                worker_init_fn=seed_worker,
                generator=g,
            )

            val_dataset = TransformerDataset(
                val_df_fold.text_for_transformers.values,
                y_val_fold,
                tokenizer,
                config.TRANSFORMER_MAX_LENGTH,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.TRANSFORMER_BATCH_SIZE * 2,
                num_workers=2,
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_classes
            ).to(DEVICE)

            optimizer = get_llrd_optimizer(
                model, config.TRANSFORMER_LR, config.LLRD_DECAY_RATE
            )
            total_steps = len(train_loader) * config.TRANSFORMER_EPOCHS
            warmup_steps = int(
                total_steps * config.TRANSFORMER_WARMUP_RATIO
            )
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )

            optimizer.zero_grad()
            for epoch in range(config.TRANSFORMER_EPOCHS):
                train_loss = train_transformer_epoch(
                    model,
                    train_loader,
                    optimizer,
                    scheduler,
                    accumulation_steps=accumulation_steps,
                )
                console.print(
                    f"  Epoch {epoch+1}: Loss = [cyan]{train_loss:.4f}[/cyan]"
                )

            fold_preds = get_transformer_predictions(model, val_loader)
            oof_preds["deberta"][val_idx] = fold_preds
            np.save(cache_filepath, fold_preds)

            if config.SAVE_DEBERTA_CHECKPOINTS:
                torch.save(model.state_dict(), checkpoint_path)
                console.print(
                    f"[green]✓[/green] Saved DeBERTa checkpoint: "
                    f"[cyan]{checkpoint_path}[/cyan]"
                )

            console.print("  [cyan]→ Extracting finetuned embeddings for train set...[/cyan]")
            train_texts = train_df_fold.text_for_transformers.values.tolist()
            train_embeddings = extract_finetuned_embeddings(
                model, train_texts, tokenizer, config
            )
            finetuned_embeddings_all[train_idx] = train_embeddings

            console.print("  [cyan]→ Extracting finetuned embeddings for val set...[/cyan]")
            val_texts = val_df_fold.text_for_transformers.values.tolist()
            val_embeddings = extract_finetuned_embeddings(
                model, val_texts, tokenizer, config
            )
            finetuned_embeddings_all[val_idx] = val_embeddings

            del (
                model,
                tokenizer,
                train_dataset,
                val_dataset,
                train_loader,
                val_loader,
                optimizer,
                scheduler,
            )
            gc.collect()
            torch.cuda.empty_cache()

        acc = accuracy_score(
            y_val_fold, np.argmax(oof_preds["deberta"][val_idx], axis=1)
        )
        fold_scores["deberta"].append(acc)
        console.print(
            f"  DeBERTa Accuracy: [green]{acc:.5f}[/green]"
        )

        console.print(
            "  [yellow]→[/yellow] Preparing features..."
        )

        vec = TfidfVectorizer(
            max_features=config.TFIDF_MAX_FEATURES,
            ngram_range=config.TFIDF_NGRAM_RANGE,
        )
        tfidf_train_full = vec.fit_transform(
            train_df_fold["full_recipe_text_cleaned"]
        )
        tfidf_val_full = vec.transform(
            val_df_fold["full_recipe_text_cleaned"]
        )

        selector = SelectKBest(
            chi2, k=min(config.TFIDF_K_BEST, tfidf_train_full.shape[1])
        )
        tfidf_train_selected = selector.fit_transform(
            tfidf_train_full, y_train_fold
        )
        tfidf_val_selected = selector.transform(tfidf_val_full)

        vec_ingredients = TfidfVectorizer(
            max_features=config.INGREDIENTS_TFIDF_MAX_FEATURES,
            ngram_range=(1, 2),
        )
        tfidf_ing_train = vec_ingredients.fit_transform(
            train_df_fold["ingredients_text"]
        )
        tfidf_ing_val = vec_ingredients.transform(
            val_df_fold["ingredients_text"]
        )

        mlb = MultiLabelBinarizer()
        tags_train = mlb.fit_transform(train_df_fold["tags"])
        tags_val = mlb.transform(val_df_fold["tags"])

        manual_feat_cols = [
            "num_ingredients",
            "num_steps",
            "num_tags",
            "recipe_name_len",
            "description_len",
            "avg_step_length",
            "avg_ingredient_length",
            "steps_ingredients_ratio",
            "year",
            "month",
            "baking_score",
            "savory_score",
            "simple_score",
            "baking_vs_savory",
            "baking_vs_simple",
            "savory_vs_simple",
            "baking_technique_count",
            "savory_technique_count",
            "technique_ratio",
            "name_dessert_score",
            "name_savory_score",
            "complexity_score",
            "complexity_per_ingredient",
            "is_weekend",
            "quarter",
            "year_month",
            "days_since_start",
            "quarter_sin",
            "quarter_cos",
            "month_sin",
            "month_cos",
            "unique_ingredient_ratio",
            "ingredient_diversity",
            "short_steps_ratio",
            "long_steps_ratio",
            "has_dessert_tag",
            "has_main_dish_tag",
            "has_quick_tag",
            "steps_per_ingredient",
            "words_per_step",
            "chars_per_ingredient",
            "name_has_number",
            "name_word_count",
        ]

        cuisine_keywords = [
            "italian",
            "asian",
            "mexican",
            "american",
            "french",
        ]
        manual_feat_cols.extend([f"has_{c}" for c in cuisine_keywords])

        techniques = ["bake", "fry", "grill", "roast", "steam", "boil"]
        manual_feat_cols.extend([f"uses_{t}" for t in techniques])

        scaler_manual = MinMaxScaler()
        manual_feats_train = scaler_manual.fit_transform(
            train_df_fold[manual_feat_cols]
        )
        manual_feats_val = scaler_manual.transform(
            val_df_fold[manual_feat_cols]
        )

        advanced_text_feat_cols = [
            "word_count",
            "char_count",
            "avg_word_length",
            "stopword_ratio",
        ]
        scaler_adv = MinMaxScaler()
        advanced_text_feats_train = scaler_adv.fit_transform(
            train_df_fold[advanced_text_feat_cols]
        )
        advanced_text_feats_val = scaler_adv.transform(
            val_df_fold[advanced_text_feat_cols]
        )

        chef_specific_feat_cols = [
            "chef_1533_score",
            "chef_8688_score",
            "chef_3288_score",
            "chef_1533_vs_8688",
            "chef_1533_vs_3288",
            "chef_8688_vs_3288",
        ]
        scaler_chef = MinMaxScaler()
        chef_specific_feats_train = scaler_chef.fit_transform(
            train_df_fold[chef_specific_feat_cols]
        )
        chef_specific_feats_val = scaler_chef.transform(
            val_df_fold[chef_specific_feat_cols]
        )

        embeddings_pretrained_train = raw_embeddings[train_idx]
        embeddings_pretrained_val = raw_embeddings[val_idx]
        embeddings_finetuned_train = finetuned_embeddings_all[train_idx]
        embeddings_finetuned_val = finetuned_embeddings_all[val_idx]

        console.print("  [yellow]→[/yellow] Training SVM...")
        X_train_svm = assemble_features(
            config.SVM_FEATURES,
            tfidf_text=tfidf_train_selected,
            tfidf_ingredients=tfidf_ing_train,
            tags=tags_train,
            manual_features=manual_feats_train,
            embeddings_pretrained=embeddings_pretrained_train,
            embeddings_finetuned=embeddings_finetuned_train,
            advanced_text=advanced_text_feats_train,
            chef_specific=chef_specific_feats_train,
        )
        X_val_svm = assemble_features(
            config.SVM_FEATURES,
            tfidf_text=tfidf_val_selected,
            tfidf_ingredients=tfidf_ing_val,
            tags=tags_val,
            manual_features=manual_feats_val,
            embeddings_pretrained=embeddings_pretrained_val,
            embeddings_finetuned=embeddings_finetuned_val,
            advanced_text=advanced_text_feats_val,
            chef_specific=chef_specific_feats_val,
        )

        oof_preds["svm_rbf"][val_idx] = train_svm_rbf(
            X_train_svm, y_train_fold, params=config.SVM_RBF_PARAMS
        ).predict_proba(X_val_svm)

        acc = accuracy_score(
            y_val_fold, np.argmax(oof_preds["svm_rbf"][val_idx], axis=1)
        )
        fold_scores["svm_rbf"].append(acc)
        console.print(f"  SVM Accuracy: [green]{acc:.5f}[/green]")

        console.print("  [yellow]→[/yellow] Training LightGBM...")
        X_train_lgbm = assemble_features(
            config.LGBM_FEATURES,
            tfidf_text=tfidf_train_selected,
            tfidf_ingredients=tfidf_ing_train,
            tags=tags_train,
            manual_features=manual_feats_train,
            embeddings_pretrained=embeddings_pretrained_train,
            embeddings_finetuned=embeddings_finetuned_train,
            advanced_text=advanced_text_feats_train,
            chef_specific=chef_specific_feats_train,
        )
        X_val_lgbm = assemble_features(
            config.LGBM_FEATURES,
            tfidf_text=tfidf_val_selected,
            tfidf_ingredients=tfidf_ing_val,
            tags=tags_val,
            manual_features=manual_feats_val,
            embeddings_pretrained=embeddings_pretrained_val,
            embeddings_finetuned=embeddings_finetuned_val,
            advanced_text=advanced_text_feats_val,
            chef_specific=chef_specific_feats_val,
        )

        oof_preds["lgbm"][val_idx] = train_lgbm(
            X_train_lgbm, y_train_fold, params=base_lgbm_params
        ).predict_proba(X_val_lgbm)

        acc = accuracy_score(
            y_val_fold, np.argmax(oof_preds["lgbm"][val_idx], axis=1)
        )
        fold_scores["lgbm"].append(acc)
        console.print(f"  LightGBM Accuracy: [green]{acc:.5f}[/green]")

        console.print("  [yellow]→[/yellow] Training MLP...")
        X_train_mlp = assemble_features(
            config.MLP_FEATURES,
            tfidf_text=tfidf_train_selected,
            tfidf_ingredients=tfidf_ing_train,
            tags=tags_train,
            manual_features=manual_feats_train,
            embeddings_pretrained=embeddings_pretrained_train,
            embeddings_finetuned=embeddings_finetuned_train,
            advanced_text=advanced_text_feats_train,
            chef_specific=chef_specific_feats_train,
        )
        X_val_mlp = assemble_features(
            config.MLP_FEATURES,
            tfidf_text=tfidf_val_selected,
            tfidf_ingredients=tfidf_ing_val,
            tags=tags_val,
            manual_features=manual_feats_val,
            embeddings_pretrained=embeddings_pretrained_val,
            embeddings_finetuned=embeddings_finetuned_val,
            advanced_text=advanced_text_feats_val,
            chef_specific=chef_specific_feats_val,
        )

        mlp_model = train_mlp(
            X_train_mlp,
            y_train_fold,
            X_train_mlp.shape[1],
            num_classes,
            config,
        )
        mlp_model.eval()

        with torch.no_grad():
            val_tensor = torch.tensor(
                X_val_mlp.toarray(), dtype=torch.float32
            ).to(DEVICE)
            oof_preds["mlp"][val_idx] = (
                torch.softmax(mlp_model(val_tensor), dim=1).cpu().numpy()
            )

        acc = accuracy_score(
            y_val_fold, np.argmax(oof_preds["mlp"][val_idx], axis=1)
        )
        fold_scores["mlp"].append(acc)
        console.print(f"  MLP Accuracy: [green]{acc:.5f}[/green]")

        console.print("  [yellow]→[/yellow] Training CNN...")
        tokenizer_deep = Tokenizer(num_words=config.CNN_MAX_VOCAB_SIZE)
        tokenizer_deep.fit_on_texts(
            train_df_fold["full_recipe_text_cleaned"]
        )

        X_train_seq = tokenizer_deep.texts_to_sequences(
            train_df_fold["full_recipe_text_cleaned"]
        )
        X_val_seq = tokenizer_deep.texts_to_sequences(
            val_df_fold["full_recipe_text_cleaned"]
        )

        X_train_pad = pad_sequences(
            X_train_seq,
            maxlen=config.CNN_MAX_LEN,
            padding="post",
            truncating="post",
        )
        X_val_pad = pad_sequences(
            X_val_seq,
            maxlen=config.CNN_MAX_LEN,
            padding="post",
            truncating="post",
        )

        embedding_matrix = load_glove_embeddings(
            config.GLOVE_EMBEDDING_PATH,
            tokenizer_deep.word_index,
            config.CNN_MAX_VOCAB_SIZE,
            config.CNN_EMBEDDING_DIM,
        )

        cnn_extra_features = []
        if config.CNN_FEATURES.get("manual_features", False):
            cnn_extra_features.append(manual_feats_train)
        if config.CNN_FEATURES.get("advanced_text", False):
            cnn_extra_features.append(advanced_text_feats_train)
        if config.CNN_FEATURES.get("embeddings_pretrained", False):
            cnn_extra_features.append(embeddings_pretrained_train)
        if config.CNN_FEATURES.get("embeddings_finetuned", False):
            cnn_extra_features.append(embeddings_finetuned_train)
        if config.CNN_FEATURES.get("chef_specific", False):
            cnn_extra_features.append(chef_specific_feats_train)

        X_train_extra = np.hstack(cnn_extra_features) if cnn_extra_features else manual_feats_train

        cnn_extra_features_val = []
        if config.CNN_FEATURES.get("manual_features", False):
            cnn_extra_features_val.append(manual_feats_val)
        if config.CNN_FEATURES.get("advanced_text", False):
            cnn_extra_features_val.append(advanced_text_feats_val)
        if config.CNN_FEATURES.get("embeddings_pretrained", False):
            cnn_extra_features_val.append(embeddings_pretrained_val)
        if config.CNN_FEATURES.get("embeddings_finetuned", False):
            cnn_extra_features_val.append(embeddings_finetuned_val)
        if config.CNN_FEATURES.get("chef_specific", False):
            cnn_extra_features_val.append(chef_specific_feats_val)

        X_val_extra = np.hstack(cnn_extra_features_val) if cnn_extra_features_val else manual_feats_val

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
            X_train_pad,
            X_train_extra,
            y_train_fold,
            X_val_pad,
            X_val_extra,
            y_val_fold,
            config,
        )

        cnn_model.eval()
        with torch.no_grad():
            text_tensor = torch.tensor(X_val_pad, dtype=torch.long).to(
                DEVICE
            )
            extra_tensor = torch.tensor(
                X_val_extra, dtype=torch.float32
            ).to(DEVICE)
            oof_preds["cnn"][val_idx] = (
                torch.softmax(cnn_model(text_tensor, extra_tensor), dim=1)
                .cpu()
                .numpy()
            )

        acc = accuracy_score(
            y_val_fold, np.argmax(oof_preds["cnn"][val_idx], axis=1)
        )
        fold_scores["cnn"].append(acc)
        console.print(f"  CNN Accuracy: [green]{acc:.5f}[/green]")

        X_train_disambiguation = assemble_features(
            config.DISAMBIGUATION_FEATURES,
            tfidf_text=tfidf_train_selected,
            tfidf_ingredients=tfidf_ing_train,
            tags=tags_train,
            manual_features=manual_feats_train,
            embeddings_pretrained=embeddings_pretrained_train,
            embeddings_finetuned=embeddings_finetuned_train,
            advanced_text=advanced_text_feats_train,
            chef_specific=chef_specific_feats_train,
        )

        X_val_disambiguation = assemble_features(
            config.DISAMBIGUATION_FEATURES,
            tfidf_text=tfidf_val_selected,
            tfidf_ingredients=tfidf_ing_val,
            tags=tags_val,
            manual_features=manual_feats_val,
            embeddings_pretrained=embeddings_pretrained_val,
            embeddings_finetuned=embeddings_finetuned_val,
            advanced_text=advanced_text_feats_val,
            chef_specific=chef_specific_feats_val,
        )

        fold_experts = train_disambiguation_experts(
            X_train_disambiguation,
            y_train_fold,
            X_val_disambiguation,
            y_val_fold,
            config,
            le,
        )

        all_fold_experts.append(fold_experts)

        for (chef_a, chef_b), expert in fold_experts.items():
            probs = expert.predict(X_val_disambiguation)
            if probs is not None:
                disambiguation_oof[(chef_a, chef_b)][val_idx] = probs

    all_oof_features = []

    for model in sorted(model_set):
        all_oof_features.append(oof_preds[model])

    for pair in config.AMBIGUOUS_PAIRS:
        all_oof_features.append(disambiguation_oof[pair].reshape(-1, 1))

    meta_features = np.hstack(all_oof_features)

    return (
        meta_features,
        disambiguation_oof,
        kfold_splits,
        all_fold_experts,
        oof_preds,
        fold_scores,
    )

