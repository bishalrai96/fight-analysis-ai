"""Frozen V-JEPA 2; loaded only when an uncached embedding is needed."""
from functools import lru_cache
import numpy as np
from config import MODEL_ID, MODEL_REVISION
from video_utils import load_video, prepare_frames


@lru_cache(maxsize=1)
def get_encoder():
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using V-JEPA 2 on {device}", flush=True)
    processor = AutoVideoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, attn_implementation="sdpa",
        torch_dtype=torch.float32,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    return processor, model, device


def extract_embedding_from_frames(frames):
    import torch

    processor, model, device = get_encoder()
    frames = prepare_frames(frames)
    # Explicit T,C,H,W array; no implicit frame sampling.
    inputs = processor(
        np.ascontiguousarray(frames.transpose(0, 3, 1, 2)),
        do_sample_frames=False, return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        features = model.get_vision_features(**inputs)
        if not torch.is_tensor(features):
            features = features.last_hidden_state
        embedding = features.float().mean(dim=1)
    result = embedding.squeeze(0).cpu().numpy()
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"Unexpected embedding shape: {result.shape}")
    return result


def extract_embedding(path):
    return extract_embedding_from_frames(load_video(path))
