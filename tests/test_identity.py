"""Lightweight synthetic regression tests; no GPU/model weights required."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from config import NUM_FRAMES, TARGET_FPS, TRACKER_CONFIG
from appearance import (appearance_distance, appearance_path, save_appearance,
                        load_appearance, shared_weights, mean_descriptor)
from fighter_identity import (assign_segments, build_segments, fighter_frames,
                              assign_fighters, IDENTITY_VERSION)
from analysis import safe_frames, export_clip, analyse_video, fighter_window
from embedding_cache import file_hash

A = {"reid": np.array([1., 0.], dtype=np.float32)}
B = {"reid": np.array([0., 1.], dtype=np.float32)}
MID = {"reid": np.array([2**-.5, 2**-.5], dtype=np.float32)}
LEFT = [0, 0, 10, 20]
RIGHT = [50, 0, 60, 20]


def S(t, start, end, descriptor, crowded=False):
    return dict(track_id=str(t), start=start, end=end, crowded=crowded,
                descriptor=descriptor, label=None)


class IdentityTests(unittest.TestCase):
    def test_reconnect_fragmented_track_ids(self):
        segments = [S(1,0,5,A), S(2,0,5,B), S(7,7,12,A), S(8,7,12,B)]
        assign_segments(segments, 1, 2)
        self.assertEqual([s["label"] for s in segments], ["A","B","A","B"])

    def test_equal_distance_refused(self):
        segments = [S(1,0,5,A), S(2,0,5,B), S(7,7,12,MID)]
        assign_segments(segments, 1, 2)
        self.assertIsNone(segments[2]["label"])
        self.assertEqual(segments[2]["reason"], "ambiguous_match")

    def test_no_second_best_fallback(self):
        similar_b = {"reid": np.array([.8,.6])}
        segments = [S(1,0,10,A), S(2,0,1,similar_b), S(9,2,4,A)]
        assign_segments(segments, 1, 2)
        self.assertIsNone(segments[-1]["label"])
        self.assertEqual(segments[-1]["reason"], "identity_already_occupied")

    def test_prototypes_do_not_drift(self):
        # A series of long matches cannot move the manually chosen anchor.
        tilted = {"reid": np.array([.8,.6])}
        segments = [S(1,0,5,A), S(2,0,5,B), S(3,7,107,tilted), S(4,109,114,MID)]
        assign_segments(segments, 1, 2)
        self.assertEqual(segments[2]["label"], "A")
        self.assertIsNone(segments[3]["label"])
        self.assertEqual(appearance_distance(A, MID), appearance_distance(B, MID))

    def test_same_cues_required_for_both_distances(self):
        # A match must not compare shorts for A to gloves for B.
        a = {"shorts": np.array([1.,0.]), "reid": A["reid"]}
        b = {"gloves": np.array([1.,0.]), "reid": B["reid"]}
        candidate = {"shorts": np.array([1.,0.]), "gloves": np.array([0.,1.])}
        segments = [S(1,0,5,a), S(2,0,5,b), S(3,7,12,candidate)]
        assign_segments(segments, 1, 2)
        self.assertIsNone(segments[-1]["label"])
        self.assertEqual(shared_weights(a,b,candidate), {})

    def test_single_histogram_not_enough(self):
        a,b,c = [{"shorts": np.array(v)} for v in ([1.,0.],[0.,1.],[1.,0.])]
        segments = [S(1,0,5,a), S(2,0,5,b), S(3,7,12,c)]
        assign_segments(segments, 1, 2)
        self.assertIsNone(segments[-1]["label"])

    def test_one_sided_overlap_refused(self):
        segments = [S(1,0,5,A), S(2,0,5,B), S(1,6,10,None,True)]
        assign_segments(segments,1,2)
        self.assertIsNone(segments[-1]["label"])

    def test_two_sided_overlap_marked_inferred(self):
        segments = [S(1,0,1,A), S(2,0,1,B), S(1,2,3,None,True), S(1,4,5,A)]
        assign_segments(segments,1,2)
        frames = [{"1":LEFT,"2":RIGHT} for _ in range(2)] + [{"1":LEFT} for _ in range(4)]
        boxes, interp, quality = fighter_frames(frames,segments)
        self.assertEqual(quality[2]["A"]["status"], "inferred_overlap")
        filtered = safe_frames({"identity":{"version":IDENTITY_VERSION},"frames":boxes,"identity_status":quality})
        self.assertNotIn("A", filtered[2])
        self.assertIn("A", filtered[4])

    def test_swaps_through_overlap_left_unknown(self):
        segments = [S(1,0,5,A), S(2,0,5,B), S(1,6,7,None,True),
                    S(2,6,7,None,True), S(1,8,12,B),S(2,8,12,A)]
        assign_segments(segments,1,2)
        self.assertEqual([s["label"] for s in segments], ["A","B",None,None,"B","A"])

    def test_appearance_jump_splits_track(self):
        frames = [{"1":LEFT,"2":RIGHT} for _ in range(4)]
        app = {(i,"1"): A if i<2 else B for i in range(4)}
        app.update({(i,"2"):B if i<2 else A for i in range(4)})
        segments = build_segments(frames,app)
        assign_segments(segments,1,2,at_frame=0)
        self.assertEqual([(s["track_id"],s["start"],s["label"]) for s in segments],
                         [("1",0,"A"),("2",0,"B"),("1",2,"B"),("2",2,"A")])

    def test_interpolation_disabled_by_default_and_filtered_if_enabled(self):
        segments = [S(1,0,0,A), S(2,0,0,B), S(9,2,2,A)]
        assign_segments(segments,1,2)
        raw = [{"1":LEFT,"2":RIGHT},{},{"9":LEFT}]
        boxes, interp, quality = fighter_frames(raw,segments)
        self.assertEqual(boxes[1],{})
        self.assertEqual(quality[1]["A"]["status"],"unknown")
        self.assertEqual(interp["A"],0)
        boxes, interp, quality = fighter_frames(raw,segments,max_gap=1)
        self.assertEqual(quality[1]["A"]["status"],"interpolated")
        self.assertEqual(interp["A"],1)
        self.assertNotIn("A",safe_frames({"identity":{"version":IDENTITY_VERSION},
                                         "frames":boxes,"identity_status":quality})[1])

    def test_old_identity_data_rejected(self):
        with self.assertRaisesRegex(ValueError,"Legacy"):
            safe_frames({"identity":{},"frames":[{"A":LEFT}]})

    def test_raw_requires_explicit_opt_in(self):
        raw = {"frames":[{"1":LEFT}]}
        with self.assertRaisesRegex(ValueError,"assign command"):
            safe_frames(raw)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(safe_frames(raw,True),raw["frames"])

    def test_missing_status_rejected(self):
        with self.assertRaisesRegex(ValueError,"Missing status"):
            safe_frames({"identity":{"version":IDENTITY_VERSION},"frames":[{"A":LEFT}],
                         "identity_status":[{}]})

    def test_export_filters_before_crop(self):
        n = NUM_FRAMES
        frames = [{"A":LEFT} for _ in range(n)]
        quality = [{"A":{"status":"matched","source_track_id":"1"}} for _ in range(n)]
        quality[3]["A"] = {"status":"interpolated","source_track_id":None}
        data = {"identity":{"version":IDENTITY_VERSION},"frames":frames,
                "identity_status":quality,"frame_count":n}
        def sample(video, filtered):
            return ((i, np.zeros((32,32,3),np.uint8), row) for i,row in enumerate(filtered["frames"]))
        with patch("analysis.load_tracks",return_value=data), patch("analysis.tracked_samples",side_effect=sample):
            with patch("analysis.crop_actor") as crop:
                with self.assertRaisesRegex(ValueError,"lacks an observed identity"):
                    export_clip("video.mp4","tracks.json","A",0,"clip.npy")
                crop.assert_not_called()

    def test_analysis_filters_before_prediction(self):
        n = NUM_FRAMES
        frames = [{"A":LEFT,"B":RIGHT} for _ in range(n)]
        quality = [{"A":{"status":"matched","source_track_id":"1"},
                    "B":{"status":"matched","source_track_id":"2"}} for _ in range(n)]
        quality[2]["A"] = {"status":"inferred_overlap","source_track_id":"1"}
        data = {"identity":{"version":IDENTITY_VERSION},"frames":frames,"identity_status":quality,
                "frame_count":n,"track_counts":{"A":n,"B":n}}
        def samples(video, filtered):
            return ((i, np.zeros((32,64,3),np.uint8), row) for i,row in enumerate(filtered["frames"]))
        classifier = type("Classifier",(),{"classes_":["no_action","jab"]})()
        with tempfile.TemporaryDirectory() as temp:
            with patch("analysis.load_tracks",return_value=data), patch("analysis.tracked_samples",side_effect=samples), \
                 patch("analysis.load_classifier",return_value=classifier), patch("analysis.crop_actor",return_value="crop"), \
                 patch("analysis.predict_frames",return_value={"prediction":"jab","confidence":.8}) as prediction:
                result = analyse_video("video.mp4","fighters.json",["A","B"],Path(temp)/"result.json")
                self.assertEqual(prediction.call_count,1)
                self.assertEqual(result["windows"][0]["prediction"],"untracked")
                self.assertEqual(result["windows"][1]["prediction"],"jab")

    def test_sidecar_tied_to_exact_track_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"tracks.appearance.npz"
            save_appearance(path,"video-hash","track-run-one",[(0,"1",A)])
            result = load_appearance(path,"video-hash","track-run-one")
            np.testing.assert_allclose(result[(0,"1")]["reid"],A["reid"])
            with self.assertRaisesRegex(ValueError,"different tracking run"):
                load_appearance(path,"video-hash","track-run-two")

    def test_anchor_report_uses_requested_time(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            video = base/"video.mp4"
            video.write_bytes(b"synthetic video")
            frames = [{"1":LEFT,"2":RIGHT} for _ in range(3)] + [{}] + [{"1":LEFT,"2":RIGHT} for _ in range(3)]
            raw = dict(source_sha256=file_hash(video),fps=TARGET_FPS,tracking_run_id="test-run",
                       frames=frames,frame_count=len(frames),track_counts={"1":6,"2":6})
            tracks = base/"tracks.json"
            tracks.write_text(json.dumps(raw))
            records = [(i,t,A if t=="1" else B) for i,row in enumerate(frames) for t in row]
            save_appearance(appearance_path(tracks),file_hash(video),file_hash(tracks),records)
            result = assign_fighters(video,tracks,"1","2",base/"fighters.json",at_seconds=1/TARGET_FPS)
            self.assertEqual(result["identity"]["anchor_frame"],1)
            self.assertEqual(result["identity"]["anchor_seconds"],1/TARGET_FPS)
            self.assertEqual(result["identity_status"][4]["A"]["status"],"matched")
            self.assertEqual(result["identity"]["observed_frame_counts"]["A"],6)

    def test_invalid_embedding_not_matched(self):
        self.assertIsNone(appearance_distance({"reid": np.zeros(2)}, A))
        self.assertIsNone(appearance_distance({"reid": np.array([float("nan"),0])}, A))

    def test_histograms_renormalised_after_float16_storage(self):
        v = {"gloves": np.array([.2,.8],dtype=np.float32)}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"appearance.npz"
            save_appearance(path,"v","t",[(0,"1",v)])
            desc = load_appearance(path,"v","t")[(0,"1")]
            self.assertAlmostEqual(float(desc["gloves"].sum()),1.,places=6)

    def test_tracker_config_shipped(self):
        self.assertTrue(TRACKER_CONFIG.is_file())


if __name__ == "__main__":
    unittest.main()
