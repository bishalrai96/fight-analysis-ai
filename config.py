import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("FIGHT_ANALYSIS_HOME", PROJECT_DIR))
MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
MODEL_REVISION = "97da79a206471ae7eb55cef280d08a2bcd9a156c"
NUM_FRAMES = 16
TARGET_FPS = 25
STRIDE = 4
IMAGE_SIZE = 256
CROP_MARGIN = 0.20
# Pose model: person boxes plus body keypoints for shorts and gloves.
DETECTOR_MODEL = "yolo11m-pose.pt"
TRACKER_CONFIG = PROJECT_DIR / "trackers" / "fight_bytetrack.yaml"
DETECTION_CONFIDENCE = 0.10  # let ByteTrack see low-confidence detections
KEYPOINT_MIN_CONF = 0.5       # ignore keypoints the pose model is unsure about

# Appearance recognition model (set REID_MODEL = None to disable)
REID_MODEL = "facebook/dinov2-small"
REID_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
REID_EVERY = 2                # embed every Nth frame; segments average them anyway

# Fighter identity (stitching tracker IDs into fighters A and B)
# How much each cue counts when comparing two people (parts not visible are skipped).
PART_WEIGHTS = {"shorts": 0.35, "gloves": 0.15, "reid": 0.50}
MIN_SHARED_WEIGHT = 0.50      # candidate and BOTH anchors must share these cues
IDENTITY_MIN_MARGIN = 0.10    # reject ambiguous appearance matches
OVERLAP_IOU = 0.10            # boxes overlapping more than this are "crowded" (clinch)
IDENTITY_MAX_DISTANCE = 0.50  # max appearance distance (0 = identical, 1 = unrelated)
MAX_INTERP_GAP = 0            # interpolation OFF by default; never used for training
# Bump when weights, preprocessing, precision or pooling changes.
ENCODER_VERSION = f"v2-{MODEL_ID}@{MODEL_REVISION}-{NUM_FRAMES}f-{TARGET_FPS}fps-square{IMAGE_SIZE}-fp32-mean"

TRAIN_DIR = DATA_ROOT / "dataset" / "train"
TEST_DIR = DATA_ROOT / "dataset" / "test"
MODEL_DIR = DATA_ROOT / "models"
MODEL_PATH = MODEL_DIR / "technique-v2.joblib"
REPORT_PATH = DATA_ROOT / "reports" / "technique-v2-metrics.json"
CACHE_DIR = DATA_ROOT / "cache" / "embeddings-v2"
VIDEO_DIR = DATA_ROOT / "videos"
