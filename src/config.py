"""Project configuration and path management."""

from pathlib import Path

from .runtime import PROJECT_ROOT


class Config:
    ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "submissions"
    INPUT_DIR = str(PROJECT_ROOT)
    TRAIN_FILE = "train.csv"
    TEST_FILE = "test-no-labels.csv"
    PREDICTIONS_FILE = str(ARTIFACTS_DIR / "predictions.csv")
    BEST_PARAMS_FILE = str(ARTIFACTS_DIR / "best_full_ensemble_params.json")
    CACHE_DIR = str(ARTIFACTS_DIR / "cache" / "oof")
    CHECKPOINT_DIR = str(ARTIFACTS_DIR / "checkpoints")
    REPORT_FILE = str(ARTIFACTS_DIR / "training_report.txt")
    MODELS_DIR = str(ARTIFACTS_DIR / "models")

    VERBOSE = True
    RANDOM_STATE = 42
    N_SPLITS = 5

    TFIDF_MAX_FEATURES = 18000
    TFIDF_NGRAM_RANGE = (1, 3)
    TFIDF_K_BEST = 10000
    INGREDIENTS_TFIDF_MAX_FEATURES = 5000

    TRANSFORMER_MODELS = {"deberta": "microsoft/deberta-large"}

    GRADIENT_ACCUMULATION_STEPS = {"deberta": 4}
    TRANSFORMER_BATCH_SIZE = 8
    TRANSFORMER_MAX_LENGTH = 384
    TRANSFORMER_EPOCHS = 5
    TRANSFORMER_LR = 8e-6
    TRANSFORMER_WARMUP_RATIO = 0.15
    LLRD_DECAY_RATE = 0.85
    SAVE_DEBERTA_CHECKPOINTS = True

    SVM_RBF_PARAMS = {"C": 3.0, "gamma": "scale", "probability": True}

    MLP_BATCH_SIZE = 64
    MLP_EPOCHS = 120
    MLP_PATIENCE = 15
    MLP_LR = 8e-4
    MLP_WEIGHT_DECAY = 1e-4
    MLP_LABEL_SMOOTHING = 0.12
    MLP_USE_AMP = True

    GLOVE_EMBEDDING_PATH = str(PROJECT_ROOT / "glove.42B.300d.txt")
    CNN_EMBEDDING_DIM = 300
    CNN_MAX_VOCAB_SIZE = 40000
    CNN_MAX_LEN = 400
    CNN_N_FILTERS = 320
    CNN_FILTER_SIZES = [2, 3, 4, 5, 6, 7]
    CNN_DROPOUT = 0.40
    CNN_BATCH_SIZE = 32
    CNN_EPOCHS = 70
    CNN_PATIENCE = 10
    CNN_LR = 8e-4

    PROBLEM_CLASSES = [1533, 8688, 3288]
    AMBIGUOUS_PAIRS = [(8688, 3288), (1533, 3288), (1533, 8688)]
    DISAMBIGUATION_THRESHOLD = 0.82

    DEBERTA_FEATURES = {
        "transformer_text": True,
    }

    SVM_FEATURES = {
        "tfidf_text": True,
        "tfidf_ingredients": True,
        "tags": True,
        "manual_features": True,
        "embeddings_pretrained": False,
        "embeddings_finetuned": False,
        "advanced_text": False,
    }

    LGBM_FEATURES = {
        "tfidf_text": True,
        "tfidf_ingredients": True,
        "tags": True,
        "manual_features": True,
        "embeddings_pretrained": False,
        "embeddings_finetuned": False,
        "advanced_text": True,
    }

    MLP_FEATURES = {
        "tfidf_text": True,
        "tfidf_ingredients": True,
        "tags": True,
        "manual_features": True,
        "embeddings_pretrained": True,
        "embeddings_finetuned": False,
        "advanced_text": False,
    }

    CNN_FEATURES = {
        "text_sequences": True,
        "manual_features": True,
        "advanced_text": True,
        "embeddings_pretrained": False,
        "embeddings_finetuned": False,
    }

    DISAMBIGUATION_FEATURES = {
        "tfidf_text": True,
        "tfidf_ingredients": True,
        "tags": True,
        "manual_features": True,
        "embeddings_pretrained": True,
        "embeddings_finetuned": False,
        "advanced_text": True,
    }

    @classmethod
    def ensure_directories(cls):
        required_dirs = [
            Path(cls.INPUT_DIR),
            Path(cls.PREDICTIONS_FILE).parent,
            Path(cls.BEST_PARAMS_FILE).parent,
            Path(cls.CACHE_DIR),
            Path(cls.CHECKPOINT_DIR),
            Path(cls.REPORT_FILE).parent,
            Path(cls.MODELS_DIR),
            Path(cls.GLOVE_EMBEDDING_PATH).parent,
        ]
        for directory in required_dirs:
            directory.mkdir(parents=True, exist_ok=True)


__all__ = ["Config", "PROJECT_ROOT"]
