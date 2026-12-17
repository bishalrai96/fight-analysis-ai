"""Mocked detector integration: check tracker output/sidecar contract, not accuracy."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np

from appearance import load_appearance, appearance_path, body_regions
from config import DETECTION_CONFIDENCE
from embedding_cache import file_hash
from tracker import track_video


class Vector:
    def __init__(self, value):
        self.value = np.asarray(value)
    def int(self):
        return self
    def cpu(self):
        return self
    def tolist(self):
        return self.value.tolist()


class TrackerContractTest(unittest.TestCase):
    def test_tracker_outputs_bound_sidecar_and_skips_overlap(self):
        yolo = Mock()
        separate = SimpleNamespace(id=Vector([1,2]),xyxy=Vector([[0,0,10,20],[50,0,60,20]]))
        overlap = SimpleNamespace(id=Vector([1,2]),xyxy=Vector([[0,0,10,20],[1,0,11,20]]))
        yolo.track.side_effect = [[SimpleNamespace(boxes=separate,keypoints=None)],
                                  [SimpleNamespace(boxes=overlap,keypoints=None)]]
        ultralytics = SimpleNamespace(YOLO=Mock(return_value=yolo))
        writer = Mock()
        writer.isOpened.return_value = True
        cv2 = SimpleNamespace(cvtColor=lambda f,c: f.copy(),COLOR_RGB2BGR=0,
                              VideoWriter=Mock(return_value=writer),VideoWriter_fourcc=lambda *args:0,
                              putText=Mock(),rectangle=Mock(),FONT_HERSHEY_SIMPLEX=0)
        frames = [(i,np.zeros((32,64,3),np.uint8)) for i in range(2)]
        def describe(rgb,box,kp,kpc,embedding):
            self.assertIsNotNone(embedding)
            return {"reid":embedding}, {}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            video = root/"video.mp4"
            video.write_bytes(b"synthetic")
            tracks = root/"tracks.json"
            with patch.dict("sys.modules",{"cv2":cv2,"ultralytics":ultralytics}), \
                 patch("tracker.iter_frames",return_value=iter(frames)), \
                 patch("tracker.describe",side_effect=describe) as cue, \
                 patch("tracker.embed_people",return_value=[np.array([1.,0.]),np.array([0.,1.])]) as embed:
                data = track_video(video,tracks,root/"preview.mp4")
            self.assertEqual(data["frame_count"],2)
            self.assertEqual(data["track_counts"],{"1":2,"2":2})
            self.assertEqual(yolo.track.call_args.kwargs["conf"],DETECTION_CONFIDENCE)
            self.assertEqual(cue.call_count,2)
            self.assertEqual(embed.call_count,1)
            app = load_appearance(appearance_path(tracks),file_hash(video),file_hash(tracks))
            self.assertEqual(set(app),{(0,"1"),(0,"2")})

    def test_body_regions_do_not_include_skin(self):
        self.assertEqual(set(body_regions([0,0,100,100],None,None,(100,100,3))),
                         {"shorts","gloves"})


if __name__ == "__main__":
    unittest.main()
