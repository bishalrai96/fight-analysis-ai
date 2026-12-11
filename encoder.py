import torch
import cv2
import numpy as np

from transformers import AutoModel, AutoVideoProcessor

MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoVideoProcessor.from_pretrained(MODEL_ID)

model = AutoModel.from_pretrained(
    MODEL_ID,
    attn_implementation="sdpa"
).to(device)

model.eval()

def load_video(path, num_frames=16):
    capture = cv2.VideoCapture(str(path))
    frames = []

    while True:
        success, frame = capture.read()

        if not success:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    capture.release()

    if not frames:
        raise ValueError("Unable to read video")

    indices = np.linspace(
        0, len(frames) - 1, num_frames
    ).astype(int)

    return np.stack([frames[i] for i in indices])

def extract_embedding(video_path):
    frames = load_video(video_path)

    inputs = processor(
        frames,
        do_sample_frames=False,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        features = model.get_vision_features(**inputs)

    embedding = features.mean(dim=1)

    return embedding.squeeze(0).cpu().numpy()