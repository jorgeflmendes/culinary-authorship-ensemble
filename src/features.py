"""Data preparation, feature engineering, and embedding extraction."""

import ast
import os
import random
import re

import nltk
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from .runtime import DEVICE, console

def set_seed(seed_value=42):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    os.environ["PYTHONHASHSEED"] = str(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def download_nltk_resources():
    resources = {
        "tokenizers/punkt": "punkt",
        "corpora/stopwords": "stopwords",
    }
    for path, resource_id in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            console.print(
                f"[yellow]Downloading NLTK resource: "
                f"{resource_id}...[/yellow]"
            )
            nltk.download(resource_id, quiet=True)

def safe_literal_eval(s):
    if isinstance(s, str):
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return []
    return s if isinstance(s, list) else []

def advanced_text_cleaner(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(
        r"\b(tsp|tsp.|t)\b", " teaspoon ", text, flags=re.IGNORECASE
    )
    text = re.sub(
        r"\b(tbsp|tbsp.|T)\b", " tablespoon ", text, flags=re.IGNORECASE
    )
    text = re.sub(r"\b(oz|oz.)\b", " ounce ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(lb|lb.)\b", " pound ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(c|c.)\b", " cup ", text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text

def create_manual_features(df):
    df["num_ingredients"] = df["ingredients"].apply(len)
    df["num_steps"] = df["steps"].apply(len)
    df["num_tags"] = df["tags"].apply(len)
    df["recipe_name_len"] = df["recipe_name"].str.len()
    df["description_len"] = df["description"].str.len()
    df["avg_step_length"] = df["steps_str"].str.len() / (
        df["num_steps"] + 1e-6
    )
    df["avg_ingredient_length"] = df["ingredients_str"].str.len() / (
        df["num_ingredients"] + 1e-6
    )
    df["steps_ingredients_ratio"] = df["num_steps"] / (
        df["num_ingredients"] + 1e-6
    )
    df["data"] = pd.to_datetime(df["data"], errors="coerce", dayfirst=True)
    df["year"] = df["data"].dt.year
    df["month"] = df["data"].dt.month
    for col in ["year", "month"]:
        df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 2000)
    return df.fillna(0)

def create_advanced_text_features(
    df, text_col="full_recipe_text_cleaned"
):
    stop_words = set(stopwords.words("english"))
    df["word_count"] = df[text_col].apply(lambda x: len(str(x).split()))
    df["char_count"] = df[text_col].str.len()
    df["avg_word_length"] = df["char_count"] / (df["word_count"] + 1e-6)
    df["stopword_count"] = df[text_col].apply(
        lambda x: len(
            [w for w in str(x).lower().split() if w in stop_words]
        )
    )
    df["stopword_ratio"] = df["stopword_count"] / (
        df["word_count"] + 1e-6
    )
    return df

def create_discriminative_features(df):
    baking_ingredients = {
        "butter": 3,
        "sugar": 3,
        "vanilla": 2,
        "flour": 2,
        "egg": 2,
        "chocolate": 2,
        "cream": 2,
        "unsalted butter": 3,
    }
    savory_ingredients = {
        "garlic": 3,
        "onion": 3,
        "olive oil": 3,
        "tomato": 2,
        "pepper": 1,
        "herbs": 2,
        "basil": 2,
        "oregano": 1,
    }
    simple_ingredients = {
        "chicken": 2,
        "pasta": 2,
        "rice": 2,
        "vegetables": 1,
        "sauce": 2,
    }

    def calc_signature_score(ingredients_str, signature_dict):
        score = 0
        for ingredient, weight in signature_dict.items():
            if ingredient in ingredients_str.lower():
                score += weight
        return score

    df["baking_score"] = df["ingredients_str"].apply(
        lambda x: calc_signature_score(x, baking_ingredients)
    )
    df["savory_score"] = df["ingredients_str"].apply(
        lambda x: calc_signature_score(x, savory_ingredients)
    )
    df["simple_score"] = df["ingredients_str"].apply(
        lambda x: calc_signature_score(x, simple_ingredients)
    )

    df["baking_vs_savory"] = df["baking_score"] / (
        df["savory_score"] + 1
    )
    df["baking_vs_simple"] = df["baking_score"] / (df["simple_score"] + 1)
    df["savory_vs_simple"] = df["savory_score"] / (df["simple_score"] + 1)

    baking_techniques = ["bake", "oven", "preheat", "degrees", "cool"]
    savory_techniques = [
        "sauté",
        "fry",
        "simmer",
        "season",
        "brown",
        "heat",
    ]

    df["baking_technique_count"] = df["steps_str"].apply(
        lambda x: sum(1 for t in baking_techniques if t in x.lower())
    )
    df["savory_technique_count"] = df["steps_str"].apply(
        lambda x: sum(1 for t in savory_techniques if t in x.lower())
    )
    df["technique_ratio"] = df["baking_technique_count"] / (
        df["savory_technique_count"] + 1
    )

    dessert_words = [
        "cake",
        "cookie",
        "pie",
        "tart",
        "brownie",
        "dessert",
        "sweet",
    ]
    savory_words = [
        "soup",
        "salad",
        "pasta",
        "chicken",
        "beef",
        "stew",
    ]

    df["name_dessert_score"] = df["recipe_name"].apply(
        lambda x: sum(1 for w in dessert_words if w in x.lower())
    )
    df["name_savory_score"] = df["recipe_name"].apply(
        lambda x: sum(1 for w in savory_words if w in x.lower())
    )

    df["complexity_score"] = (
        df["num_steps"] * 0.4
        + df["num_ingredients"] * 0.3
        + df["description_len"] / 100 * 0.3
    )
    df["complexity_per_ingredient"] = df["complexity_score"] / (
        df["num_ingredients"] + 1
    )

    df["is_weekend"] = (
        df["data"].dt.dayofweek.isin([5, 6]).astype(int)
    )
    df["quarter"] = df["data"].dt.quarter
    df["year_month"] = df["year"] * 12 + df["month"]
    df["days_since_start"] = (df["data"] - df["data"].min()).dt.days

    df["quarter_sin"] = np.sin(2 * np.pi * df["quarter"] / 4)
    df["quarter_cos"] = np.cos(2 * np.pi * df["quarter"] / 4)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["unique_ingredient_ratio"] = df["ingredients"].apply(
        lambda x: len(set(x)) / (len(x) + 1e-6)
    )
    df["ingredient_diversity"] = df["ingredients"].apply(
        lambda x: len(set([i.split()[0] for i in x if i]))
    )

    df["short_steps_ratio"] = df["steps"].apply(
        lambda x: sum(1 for s in x if len(s) < 50) / (len(x) + 1e-6)
    )
    df["long_steps_ratio"] = df["steps"].apply(
        lambda x: sum(1 for s in x if len(s) > 200) / (len(x) + 1e-6)
    )

    df["has_dessert_tag"] = (
        df["tags_str"]
        .str.contains("dessert|sweet|baking", case=False)
        .astype(int)
    )
    df["has_main_dish_tag"] = (
        df["tags_str"]
        .str.contains("main-dish|dinner|entree", case=False)
        .astype(int)
    )
    df["has_quick_tag"] = (
        df["tags_str"]
        .str.contains("easy|quick|simple|weeknight", case=False)
        .astype(int)
    )

    return df

def create_chef_specific_features(df):
    df["ingredients_text"] = df["ingredients"].apply(lambda x: " ".join(x))
    df["steps_per_ingredient"] = df["num_steps"] / (
        df["num_ingredients"] + 1e-6
    )
    df["words_per_step"] = df["word_count"] / (df["num_steps"] + 1e-6)
    df["chars_per_ingredient"] = df["char_count"] / (
        df["num_ingredients"] + 1e-6
    )

    chef_1533_indicators = {
        "cinnamon": 2,
        "nutmeg": 2,
        "cloves": 2,
        "ginger": 1,
        "molasses": 3,
        "brown sugar": 2,
    }

    chef_8688_indicators = {
        "cumin": 3,
        "paprika": 2,
        "cayenne": 2,
        "chili": 2,
        "jalapeño": 3,
        "hot sauce": 2,
    }

    chef_3288_indicators = {
        "parmesan": 3,
        "mozzarella": 2,
        "ricotta": 2,
        "romano": 3,
        "provolone": 2,
        "italian seasoning": 2,
    }

    def calc_chef_score(ingredients_str, indicators_dict):
        score = 0
        for ingredient, weight in indicators_dict.items():
            if ingredient in ingredients_str.lower():
                score += weight
        return score

    df["chef_1533_score"] = df["ingredients_str"].apply(
        lambda x: calc_chef_score(x, chef_1533_indicators)
    )
    df["chef_8688_score"] = df["ingredients_str"].apply(
        lambda x: calc_chef_score(x, chef_8688_indicators)
    )
    df["chef_3288_score"] = df["ingredients_str"].apply(
        lambda x: calc_chef_score(x, chef_3288_indicators)
    )

    df["chef_1533_vs_8688"] = df["chef_1533_score"] / (df["chef_8688_score"] + 1)
    df["chef_1533_vs_3288"] = df["chef_1533_score"] / (df["chef_3288_score"] + 1)
    df["chef_8688_vs_3288"] = df["chef_8688_score"] / (df["chef_3288_score"] + 1)

    cuisine_keywords = [
        "italian",
        "asian",
        "mexican",
        "american",
        "french",
    ]
    for cuisine in cuisine_keywords:
        df[f"has_{cuisine}"] = (
            df["tags_str"].str.contains(cuisine, case=False).astype(int)
        )

    techniques = ["bake", "fry", "grill", "roast", "steam", "boil"]
    for tech in techniques:
        df[f"uses_{tech}"] = (
            df["steps_str"].str.contains(tech, case=False).astype(int)
        )

    df["name_has_number"] = (
        df["recipe_name"].str.contains(r"\d").astype(int)
    )
    df["name_word_count"] = df["recipe_name"].str.split().str.len()

    return df

def get_text_embeddings(texts, config, model_name, cache_suffix="train"):
    """Get embeddings from pretrained model (train/test safe)"""
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    model_name_safe = model_name.replace("/", "_")
    cache_file = os.path.join(
        config.CACHE_DIR, f"embeddings_{model_name_safe}_{cache_suffix}.npy"
    )

    if os.path.exists(cache_file):
        console.print(
            f"[green]✓[/green] Loading embeddings from cache: "
            f"[cyan]{cache_file}[/cyan]"
        )
        return np.load(cache_file)

    console.print(
        f"[yellow]→[/yellow] Generating embeddings for {model_name}..."
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
    embeddings = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            "[cyan]Extracting embeddings...", total=len(texts) // 16
        )

        for i in range(0, len(texts), 16):
            inputs = tokenizer(
                texts[i : i + 16],
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            )
            with torch.no_grad():
                outputs = model(
                    **{k: v.to(DEVICE) for k, v in inputs.items()}
                )
            embeddings.append(
                outputs.last_hidden_state[:, 0, :].cpu().numpy()
            )
            progress.update(task, advance=1)

    final_embeddings = np.vstack(embeddings)
    np.save(cache_file, final_embeddings)
    return final_embeddings

def extract_finetuned_embeddings(model, texts, tokenizer, config, batch_size=16):
    """Extract embeddings from a finetuned DeBERTa model"""
    model.eval()
    embeddings = []

    with torch.no_grad():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "[cyan]Extracting finetuned embeddings...", 
                total=len(texts) // batch_size
            )

            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=config.TRANSFORMER_MAX_LENGTH,
                )

                outputs = model.deberta(
                    **{k: v.to(DEVICE) for k, v in inputs.items()}
                )

                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)
                progress.update(task, advance=1)

    return np.vstack(embeddings)

def prepare_base_data(config, is_test=False, test_file=None):
    """Prepare data with feature engineering - supports both train and test"""
    if is_test:
        console.print(
            Panel.fit(
                "[bold cyan]PREPARING TEST DATASET[/bold cyan]",
                border_style="cyan",
            )
        )
        file_path = test_file or os.path.join(config.INPUT_DIR, config.TEST_FILE)
    else:
        console.print(
            Panel.fit(
                "[bold cyan]PREPARING TRAINING DATASET WITH ENHANCED "
                "FEATURES[/bold cyan]",
                border_style="cyan",
            )
        )
        file_path = os.path.join(config.INPUT_DIR, config.TRAIN_FILE)

    download_nltk_resources()
    df = pd.read_csv(file_path, sep=";", on_bad_lines="warn")

    for col in ["tags", "steps", "ingredients"]:
        df[col] = df[col].apply(safe_literal_eval)

    for col in ["recipe_name", "description"]:
        df[col] = df[col].fillna("").astype(str)

    for col in ["tags", "steps", "ingredients"]:
        df[f"{col}_str"] = df[col].apply(lambda x: " ".join(map(str, x)))

    df = create_manual_features(df)

    df["full_recipe_text"] = (
        df["recipe_name"]
        + " "
        + df["description"]
        + " "
        + df["steps_str"]
        + " "
        + df["tags_str"]
        + " "
        + df["ingredients_str"]
    )
    df["full_recipe_text_cleaned"] = df["full_recipe_text"].apply(
        advanced_text_cleaner
    )
    df["text_for_transformers"] = (
        df["recipe_name"]
        + " [SEP] "
        + df["description"]
        + " [SEP] "
        + df["steps_str"]
        + " [SEP] "
        + df["tags_str"]
        + " [SEP] "
        + df["ingredients_str"]
    )

    df = create_advanced_text_features(df, "full_recipe_text_cleaned")
    df = create_discriminative_features(df)
    df = create_chef_specific_features(df)
    df.fillna(0, inplace=True)

    cache_suffix = "test" if is_test else "train"

    raw_embeddings = get_text_embeddings(
        df["full_recipe_text"].tolist(),
        config,
        model_name=config.TRANSFORMER_MODELS["deberta"],
        cache_suffix=cache_suffix,
    )

    return df, raw_embeddings

def assemble_features(
    feature_dict,
    tfidf_text=None,
    tfidf_ingredients=None,
    tags=None,
    manual_features=None,
    embeddings_pretrained=None,
    embeddings_finetuned=None,
    advanced_text=None,
    chef_specific=None,
):
    """Assemble features based on configuration flags"""
    feature_list = []

    if feature_dict.get("tfidf_text", False) and tfidf_text is not None:
        feature_list.append(tfidf_text)

    if feature_dict.get("tfidf_ingredients", False) and tfidf_ingredients is not None:
        feature_list.append(tfidf_ingredients)

    if feature_dict.get("tags", False) and tags is not None:
        feature_list.append(csr_matrix(tags))

    if feature_dict.get("manual_features", False) and manual_features is not None:
        feature_list.append(csr_matrix(manual_features))

    if feature_dict.get("embeddings_pretrained", False) and embeddings_pretrained is not None:
        feature_list.append(csr_matrix(embeddings_pretrained))

    if feature_dict.get("embeddings_finetuned", False) and embeddings_finetuned is not None:
        feature_list.append(csr_matrix(embeddings_finetuned))

    if feature_dict.get("advanced_text", False) and advanced_text is not None:
        feature_list.append(csr_matrix(advanced_text))

    if feature_dict.get("chef_specific", False) and chef_specific is not None:
        feature_list.append(csr_matrix(chef_specific))

    if not feature_list:
        raise ValueError("No features selected! Check feature configuration.")

    return hstack(feature_list).astype(np.float32)

