

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
PREPARED_DIR = ROOT_DIR / "prepared_data"
RESULTS_DIR = ROOT_DIR / "results"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
CACHE_DIR = ROOT_DIR / "cache"





DAVIDSON_FILE = DATA_DIR / "labeled_data.csv"

JIGSAW_FILE = DATA_DIR / "jigsaw-toxic-comment-train.csv"

ORIGINAL_COMBINED_FILE = (
    DATA_DIR / "combined_balanced_50_50.csv"
)

DATASETS = ("davidson", "jigsaw", "combined")

JIGSAW_LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

LABEL_NAMES = {
    0: "Non-toxic",
    1: "Toxic",
}





SEEDS = (42, 123, 2026)

DATASET_SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10





CLASSICAL_MODELS = (
    "logistic_regression",
    "linear_svm",
)

C_VALUES = (0.1, 1.0, 10.0)

NGRAM_RANGE = (1, 2)
SUBLINEAR_TF = True
TFIDF_NORM = "l2"

CLASS_WEIGHT = "balanced"
MAX_ITER = 1000

TFIDF_SETTINGS = {
    "davidson": {
        "min_df": 5,
        "max_df": 0.90,
    },
    "jigsaw": {
        "min_df": 10,
        "max_df": 0.95,
    },
    "combined": {
        "min_df": 10,
        "max_df": 0.95,
    },
}





MODEL_NAME = "xlm-roberta-base"

MAX_LENGTH = 256

LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01

NUM_EPOCHS = 3






TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2

USE_FP16 = True
USE_WEIGHTED_LOSS = True

EARLY_STOPPING_PATIENCE = 2

PRIMARY_METRIC = "f1_macro"

SAVE_TOTAL_LIMIT = 2





BOOTSTRAP_ITERATIONS = 10000
CONFIDENCE_LEVEL = 0.95
STATISTICAL_SEED = 42

PREVALENCE_LEVELS = (
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
)





BENCHMARK_SAMPLE_SIZE = 1000
BENCHMARK_REPETITIONS = 3
BENCHMARK_SEED = 42





def validate_config():

    total_ratio = (
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
    )

    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError("Invalid split ratios.")

    if len(set(SEEDS)) != len(SEEDS):
        raise ValueError("Duplicate random seeds.")

    for path in (
        DAVIDSON_FILE,
        JIGSAW_FILE,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    for directory in (
        PREPARED_DIR,
        RESULTS_DIR,
        CHECKPOINTS_DIR,
        CACHE_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


if __name__ == "__main__":

    validate_config()

    print("Project configuration: OK")
    print("Project directory:", ROOT_DIR)
    print("Datasets:", DATASETS)
    print("Seeds:", SEEDS)

    print(
        "Split ratios:",
        TRAIN_RATIO,
        VALIDATION_RATIO,
        TEST_RATIO,
    )

    print("Transformer:", MODEL_NAME)
    print("Learning rate:", LEARNING_RATE)
    print("Epochs:", NUM_EPOCHS)
    print("All source files found.")
    print("Configuration validation completed.")

