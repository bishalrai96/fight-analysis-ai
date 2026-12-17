"""Appearance recognition model: one embedding per person crop.

Uses DINOv2, a general-purpose image model, through transformers (already a
dependency). The embeddings are a general appearance cue, not a validated fighter identity model.
Set REID_MODEL = None in config.py to disable it.
"""
from functools import lru_cache

import numpy as np

from config import REID_MODEL, REID_REVISION


@lru_cache(maxsize=1)
def get_reid_model():
    import torch
    from transformers import AutoImageProcessor, AutoModel

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using appearance model {REID_MODEL} on {device}", flush=True)
    processor = AutoImageProcessor.from_pretrained(REID_MODEL, revision=REID_REVISION)
    model = AutoModel.from_pretrained(REID_MODEL, revision=REID_REVISION).to(device)
    model.eval()
    model.requires_grad_(False)
    return processor, model, device


def embed_people(rgb, boxes):
    """Unit-length embeddings aligned to boxes; invalid crops return None."""
    if REID_MODEL is None or len(boxes) == 0:
        return None
    import torch
    from video_utils import square_resize

    h, w = rgb.shape[:2]
    crops, valid_indices = [], []
    embeddings = [None] * len(boxes)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        if not np.isfinite([x1, y1, x2, y2]).all():
            continue
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        crops.append(square_resize(rgb[y1:y2, x1:x2]))
        valid_indices.append(i)
    if not crops:
        return embeddings
    processor, model, device = get_reid_model()
    inputs = processor(images=crops, return_tensors="pt").to(device)
    with torch.inference_mode():
        features = model(**inputs).pooler_output.float()
        features = torch.nn.functional.normalize(features, dim=1)
    for i, feature in zip(valid_indices, features.cpu().numpy()):
        if np.isfinite(feature).all() and np.linalg.norm(feature) > 0:
            embeddings[i] = feature
    return embeddings
