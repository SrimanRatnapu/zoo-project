import json

import numpy as np

from zookeepers import dataset, real_data, spec


def test_every_mapped_label_exists():
    for v in real_data.ACCEPT.values():
        assert set(v) <= set(spec.LABELS)


def test_real_clips_need_an_unbroken_label(tmp_path):
    d = tmp_path / "annotations" / "test"
    d.mkdir(parents=True)
    det = lambda b, sp="chimpanzee": [{"bbox": [1, 2, 30, 40], "ape_id": 0, "species": sp, "behaviour": b}]
    frames = [{"frame_id": i, "detections": det("walking" if i <= 100 else "sitting")} for i in range(1, 150)]
    (d / "a.json").write_text(json.dumps({"video": "a", "annotations": frames}))
    (d / "b.json").write_text(json.dumps({"video": "b", "annotations": [{"frame_id": i, "detections": det("sitting", "gorilla")} for i in range(1, 200)]}))
    got = real_data.clips(tmp_path, "test")
    assert [(c["source_label"], c["frames"]) for c in got] == [("walking", 96)]


def test_crop_contains_every_box():
    boxes = [[10, 10, 50, 60], None, [200, 80, 240, 160]]
    x, y, s, _ = dataset.crop_window(boxes, 640, 360)
    for b in (boxes[0], boxes[2]):
        assert x <= b[0] and y <= b[1] and x + s >= b[2] and y + s >= b[3]


def test_grading():
    ex = [{"meta": {"source_label": "sitting", "accept": ["resting", "eating"]}}, {"meta": {"source_label": "walking", "accept": ["walking"]}},
          {"meta": {"source_label": "walking", "accept": ["walking"]}}]
    r = dataset.grade(ex, ['ok {"behavior": "Eating"}', '{"behavior": "walking"}', "no idea"])
    assert r["per_label"] == {"sitting": 1.0, "walking": 0.5} and np.isclose(r["balanced_accuracy"], 0.75) and np.isclose(r["unreadable"], 1 / 3)
