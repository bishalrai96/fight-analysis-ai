import tempfile
import unittest
from pathlib import Path
import numpy as np
from analysis import merge_windows, fighter_window
from config import NUM_FRAMES
from video_utils import rolling_windows, union_box, validate_frames
from train import train_classifier, check_datasets, evaluate_classifier
from predict import classify_embedding


class PipelineTest(unittest.TestCase):
    def test_crop_union(self):
        boxes = [[10, 10, 30, 50]] * (NUM_FRAMES - 1) + [[20, 15, 45, 55]]
        self.assertEqual(union_box(boxes, 100, 100, margin=0), (10, 10, 45, 55))

    def test_window_stride(self):
        windows = list(rolling_windows(((i, None, {}) for i in range(25)), 4))
        self.assertEqual([w[0][0] for w in windows], [0, 4, 8])
        self.assertTrue(all(len(w) == NUM_FRAMES for w in windows))

    def test_gap_resets_window(self):
        samples = [(i, None, {}) for i in range(2 * NUM_FRAMES + 2) if i != 8]
        windows = list(rolling_windows(samples, 1))
        self.assertTrue(windows)
        self.assertEqual(windows[0][0][0], 9)
        self.assertTrue(all(all(b[0] == a[0]+1 for a,b in zip(w,w[1:])) for w in windows))

    def test_missing_fighter(self):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        rows = [(i, frame, {"1":[0,0,4,4]} if i else {}) for i in range(NUM_FRAMES)]
        self.assertIsNone(fighter_window(rows, "1"))
        self.assertIsNone(fighter_window(rows, "2"))

    def test_merge_separates_fighters_and_background(self):
        def row(track, start, label):
            return dict(track_id=track, start_frame=start, end_frame=start+16, prediction=label, confidence=.8)
        events = merge_windows([row("1",0,"jab"), row("2",0,"kick"), row("1",4,"jab"),
                                 row("1",8,"no_action"), row("1",12,"jab")])
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0]["window_count"], 2)
        self.assertEqual(events[0]["end_frame"], 20)

    def test_classifier_and_metrics(self):
        features = np.array([[1,0],[.9,.1],[0,1],[.1,.9],[0,0],[.05,0]])
        labels = np.array(["jab","jab","kick","kick","no_action","no_action"])
        classifier = train_classifier(features, labels)
        self.assertEqual(classify_embedding(classifier, np.array([1,0]), 0)["prediction"], "jab")
        self.assertEqual(classify_embedding(classifier, np.array([1,0]), 1)["prediction"], "unknown")
        self.assertEqual(evaluate_classifier(classifier, features, labels)["accuracy"], 1.0)

    def test_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as d:
            files = []
            for split in ("train","test"):
                for label in ("jab","no_action"):
                    p = Path(d)/split/label/"a.mp4"
                    p.parent.mkdir(parents=True)
                    p.write_bytes(label.encode())
                    files.append(p)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                check_datasets(files[:2], files[2:])

    def test_frame_shape(self):
        with self.assertRaises(ValueError):
            validate_frames(np.zeros((4,4,4,3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
