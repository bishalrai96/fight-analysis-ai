import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from config import CACHE_DIR, ENCODER_VERSION
from encoder import extract_embedding


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_embedding(path):
    key = hashlib.sha256(f"{ENCODER_VERSION}:{file_hash(path)}".encode()).hexdigest()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / f"{key}.npy"
    if target.exists():
        try:
            result = np.load(target, allow_pickle=False)
            if result.ndim == 1 and np.isfinite(result).all():
                print(f"Cache HIT: {Path(path).name}")
                return result
        except (OSError, ValueError):
            pass

    print(f"Cache MISS: {Path(path).name}")
    result = extract_embedding(path)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=CACHE_DIR, suffix=".npy", delete=False) as temp:
            temp_path = Path(temp.name)
            np.save(temp, result, allow_pickle=False)
        os.replace(temp_path, target)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return result
