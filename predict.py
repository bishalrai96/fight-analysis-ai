import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from config import ENCODER_VERSION, MODEL_PATH
from encoder import extract_embedding, extract_embedding_from_frames


def load_classifier(path=MODEL_PATH):
    # Only load model files created by you or another trusted source.
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("encoder_version") != ENCODER_VERSION:
        raise ValueError("Incompatible classifier. Retrain with v2 preprocessing.")
    return artifact["classifier"]


def classify_embedding(classifier, embedding, threshold=0.60):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    embedding = np.asarray(embedding)
    probabilities = classifier.predict_proba(embedding[None, :])[0]
    i = int(np.argmax(probabilities))
    label, confidence = str(classifier.classes_[i]), float(probabilities[i])
    return {"prediction": label if confidence >= threshold else "unknown",
            "top_class": label, "confidence": confidence,
            "probabilities": {str(k): float(v) for k, v in zip(classifier.classes_, probabilities)}}


def predict_frames(classifier, frames, threshold=0.60):
    return classify_embedding(classifier, extract_embedding_from_frames(frames), threshold)


def predict(video_path, model_path=MODEL_PATH, threshold=0.60):
    return classify_embedding(load_classifier(model_path), extract_embedding(video_path), threshold)


def main():
    parser = argparse.ArgumentParser(description="Classify one action-centred, actor-focused clip")
    parser.add_argument("video_path", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=0.60)
    args = parser.parse_args()
    print(json.dumps(predict(args.video_path, args.model, args.threshold), indent=2))


if __name__ == "__main__":
    main()
