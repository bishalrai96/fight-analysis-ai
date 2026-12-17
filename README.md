# Fight analysis AI — identity tracking fix

Tracks two Muay Thai fighters, assigns stable identities A/B, exports manually
labelled video windows, and trains a technique classifier on frozen V-JEPA 2
embeddings. Tracking/assignment is separate from technique training.

## Upgrade

Copy these source files, the `trackers/` directory, and tests into your existing
Git repository. Keep your Git history, Google Drive data, and trained models.
Commit and push the changes, then pull the latest code into Colab. Do not commit
videos, datasets, caches, model weights or generated tracking reports.

The appearance sidecar format has changed. Run both `track` and `assign` again
in a fresh tracking output folder. Old A/B assignments are not accepted for
export or analysis. The V-JEPA encoder and classifier format are unchanged by
this identity fix, so a compatible existing classifier can still be loaded.
However, review old exported clips for wrong-fighter labels; regenerate affected
clips and retrain if necessary.

## Colab workflow

Select a GPU runtime. Pull your updated private repository using your existing
Git authentication setup. In the notebook:

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/fight-analysis-ai
!git pull
%pip install -r requirements-colab.txt
```

If dependencies were already imported, restart the runtime after installation
and rerun the mount/setup cells. Colab package versions may change; the
requirements intentionally retain its CUDA-enabled PyTorch installation.

```python
from pathlib import Path
import os
import sys
import subprocess

root = Path("/content/drive/MyDrive/fight-analysis-ai")
os.environ["FIGHT_ANALYSIS_HOME"] = str(root)

video = root / "videos/raw/sparring_001.mp4"
out = root / "tracking/sparring_001_v3"
assert video.is_file(), video

def run(*args):
    subprocess.run(
        [sys.executable, "-u", "main.py", *map(str, args)],
        check=True,
    )
```

### 1. Raw tracking

```python
run("track", video,
    "--tracks", out / "tracks.json",
    "--preview", out / "raw_preview.mp4")
```

Review raw_preview.mp4. At an exact timestamp where both fighters are clearly
visible and separated, note their numeric IDs. The raw IDs can still change:
ByteTrack is not the final identity assignment.

### 2. Stable identity assignment

```python
# EXAMPLE only; use the IDs and timestamp from YOUR preview.
run("assign", video,
    "--tracks", out / "tracks.json",
    "--fighter-a", 1,
    "--fighter-b", 2,
    "--at", 1.5,
    "--output", out / "fighters.json",
    "--preview", out / "fighters_preview.mp4")
```

Keep the generated appearance sidecar beside tracks.json. It is tied to the
exact tracking output and source video, not just the video filename.

Review fighters_preview.mp4, especially after clinches and occlusions.
A/B assignments are hypotheses, not verified ground truth.
The JSON contains per-frame identity status and segment decisions:

| Status | Meaning | Usable for export/analysis? |
|---|---|---|
| anchor | Selected reference track segment | Yes, after review |
| matched | Passed the appearance checks | Yes, after review |
| inferred_overlap | Continuity inferred across a shared overlap | No |
| interpolated | Estimated missing box (disabled by default) | No |
| unknown | Identity unresolved | No |

Track assignments no longer learn from their own guesses. The two reference
appearance profiles stay frozen. Comparisons use cues shared by both fighters
and the candidate, and ambiguous/weak matches are left unassigned. A track
segment is never assigned to the second-best fighter just because the preferred
fighter already has a box. Crowded boxes do not update appearance.

### 3. Export labelled technique windows

Manually find a technique and identify the fighter performing it. A window is
16 frames sampled at 25 fps (0.64 s of samples). For example:

```python
# Example timestamp and label only; use your actual reviewed footage.
run("export-clip", video,
    "--tracks", out / "fighters.json",
    "--fighter", "A",
    "--start", 3.0,
    "--output", root / "dataset/train/jab/sparring_001_A_jab_001.npy")
```

Export refuses windows without an observed identity for every sample and does
not overwrite existing clips. Raw numerical IDs require explicit
`--allow-raw-tracks` and manual identity verification. Do not use this flag to
bypass unresolved identities.

Populate separate train and test folders by technique label (e.g. jab, kick,
no_action). Keep entire source videos or sparring sessions separated between
train and test to avoid data leakage. Include varied fighters, angles and
backgrounds, and negative examples. Do not treat estimated or uncertain
assignments as correct labels.

### 4. Train and analyse

```python
subprocess.run([sys.executable, "-u", "train.py"], check=True)

run("analyse", video,
    "--tracks", out / "fighters.json",
    "--fighters", "A", "B",
    "--output", out / "analysis.json")
```

Tracking does not train the technique classifier. Training learns from all
current labelled clips, reusing cached embeddings when compatible. Analysis
reports candidate action runs, not precise strike counts or confirmed landings.

## Tests and limitations

```sh
python -m unittest discover -s tests -v
```

31 tests passed in the development environment (including synthetic/mocked
tracker and classifier tests). Python compilation also passed. The real
YOLO, DINOv2 and V-JEPA inference path has not been exercised on your sparring
video or a Colab GPU here.

The detection threshold of 0.10, appearance margin of 0.10, maximum
appearance distance of 0.50, minimum shared cue weight of 0.50, and ByteTrack
settings in `trackers/fight_bytetrack.yaml` are starting points, not
benchmarked settings. Test on a 10–20-second clip with a clinch/crossing and
manually compare ID switches and observed coverage. Conservative rejection may
increase unassigned frames. Similar clothing, occlusions, incorrect manually
selected anchors, and within-track identity switches can still cause errors.
DINOv2 is a general visual encoder, not a fighter-specific re-identification
model. No promise of perfectly stable IDs or improved numerical accuracy is
made until real-video evaluation is completed.
