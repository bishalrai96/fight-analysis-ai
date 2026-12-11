import json
import joblib
import numpy as np

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix
)

from encoder import extract_embedding


TRAIN_DIR = Path("dataset/train")
TEST_DIR = Path("dataset/test")
MODEL_PATH = Path("models/classifier.joblib")
REPORT_PATH = Path("reports/metrics.json")


def load_dataset(directory):
    embeddings = []
    labels = []

    videos = sorted(directory.glob("*/*.mp4"))

    if not videos:
        raise ValueError(f"No videos found in {directory}")

    for index, video_path in enumerate(videos):

        # Folder name is the correct technique
        label = video_path.parent.name

        print(
            f"[{index + 1}/{len(videos)}] "
            f"Processing {video_path.name}: {label}"
        )

        # V-JEPA extracts video features
        embedding = extract_embedding(video_path)

        embeddings.append(embedding)
        labels.append(label)

    return np.stack(embeddings), np.array(labels)


def train_classifier(X_train, y_train):

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    )

    # Actual training happens here
    classifier.fit(X_train, y_train)

    return classifier


def evaluate_classifier(classifier, X_test, y_test):

    predictions = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=classifier.classes_
    )

    print(f"\nAccuracy: {accuracy:.2%}")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "classes": classifier.classes_.tolist()
    }


def save_model(classifier):

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(classifier, MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")


def save_metrics(metrics):

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open("w") as file:
        json.dump(metrics, file, indent=4)

    print(f"Metrics saved to {REPORT_PATH}")


def main():

    print("Loading training dataset...")
    X_train, y_train = load_dataset(TRAIN_DIR)

    print("Loading testing dataset...")
    X_test, y_test = load_dataset(TEST_DIR)

    if set(y_train) != set(y_test):
        raise ValueError(
            "Training and test datasets must contain "
            "the same technique categories."
        )

    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")

    print("Training classifier...")
    classifier = train_classifier(X_train, y_train)

    print("Evaluating classifier...")
    metrics = evaluate_classifier(
        classifier,
        X_test,
        y_test
    )

    save_model(classifier)
    save_metrics(metrics)

    print("Training complete!")


if __name__ == "__main__":
    main()