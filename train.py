import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from embedding_cache import file_hash, get_embedding
from config import TRAIN_DIR, TEST_DIR, MODEL_PATH, REPORT_PATH, ENCODER_VERSION


def dataset_files(directory):
    videos = sorted(p for p in Path(directory).glob("*/*")
                    if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".npy"})
    if not videos:
        raise ValueError(f"No labelled .mp4, .mov or exported .npy clips in {directory}")
    return videos


def check_datasets(train, test):
    train_labels = {p.parent.name for p in train}
    test_labels = {p.parent.name for p in test}
    if len(train_labels) < 2 or train_labels != test_labels:
        raise ValueError("Train/test must have the same two or more classes")
    if "no_action" not in train_labels:
        raise ValueError("Include no_action clips in both splits for continuous analysis")
    # Exact duplicate detection cannot catch separately encoded copies or related clips.
    seen = {}
    for split, files in (("train", train), ("test", test)):
        for p in files:
            digest = file_hash(p)
            if digest in seen:
                previous_split, previous_path = seen[digest]
                raise ValueError(f"Duplicate clip: {previous_split}/{previous_path} and {split}/{p}")
            seen[digest] = (split, p)


def load_dataset(files):
    features, labels = [], []
    for i, path in enumerate(files, 1):
        label = path.parent.name
        print(f"[{i}/{len(files)}] {path.name}: {label}", flush=True)
        features.append(get_embedding(path))
        labels.append(label)
    return np.stack(features), np.asarray(labels)


def train_classifier(X_train, y_train):
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    return classifier.fit(X_train, y_train)


def evaluate_classifier(classifier, X_test, y_test):
    predictions = classifier.predict(X_test)
    classes = classifier.classes_.tolist()
    report = classification_report(y_test, predictions, labels=classes, output_dict=True, zero_division=0)
    print(classification_report(y_test, predictions, labels=classes, zero_division=0))
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classes": classes,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=classes).tolist(),
        "classification_report": report,
    }


def main():
    parser = argparse.ArgumentParser(description="Train the frozen-encoder technique classifier")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Use a new path for each experiment")
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    args = parser.parse_args()

    train, test = dataset_files(args.train_dir), dataset_files(args.test_dir)
    check_datasets(train, test)
    X_train, y_train = load_dataset(train)
    X_test, y_test = load_dataset(test)
    classifier = train_classifier(X_train, y_train)
    metrics = evaluate_classifier(classifier, X_test, y_test)
    metadata = {"encoder_version": ENCODER_VERSION, "sklearn_version": sklearn.__version__,
                "embedding_dim": int(X_train.shape[1]), "train_count": len(train), "test_count": len(test)}
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": classifier, **metadata}, args.model)
    args.report.write_text(json.dumps({**metadata, **metrics}, indent=2))
    print(f"Saved {args.model}; report: {args.report}")


if __name__ == "__main__":
    main()
