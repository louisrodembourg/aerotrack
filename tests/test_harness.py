"""The evaluation harnesses end to end, on the committed configs: synthetic datasets in the
real on-disk layout, and a detector that finds the bright rectangles drawn in the frames.
What is checked is the path from a config to its report, not a model."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from aerotrack.config import load_config
from aerotrack.data.gt import ImageGT, SplitGT
from aerotrack.eval.latency import summarize
from aerotrack.inference import STAGES
from aerotrack.paths import CONFIGS_DIR

NAMES = dict(enumerate(["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
                        "awning-tricycle", "bus", "motor"]))
TRAIN = {"id": "train-1", "name": "stub", "summary": {"weights": "best.pt"}}


class BrightBoxDetector:
    """Rectangles brighter than 128: bright red ones are cars, bright grey ones pedestrians."""

    names, device, backend = NAMES, "cpu", "torch"

    def __init__(self, *_, imgsz=640, conf=0.25, **__):
        self.imgsz, self.conf, self.runtime = imgsz, conf, {"backend": "torch", "half": False}

    def __call__(self, img):
        out = []
        _, _, stats, centers = cv2.connectedComponentsWithStats((img[..., 2] > 128).astype(np.uint8))
        for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:], strict=True):
            if area >= 40:
                is_car = img[int(cy), int(cx), 0] < 64
                out.append((x, y, x + w, y + h, 0.9, 3 if is_car else 0))
        return np.array(out, np.float32).reshape(-1, 6)

    def timed(self, img):
        return self(img), dict.fromkeys(STAGES, 1.0)


def _draw(img, box, car):
    x, y, w, h = box
    img[y:y + h, x:x + w] = (0, 0, 255) if car else (255, 255, 255)


@pytest.fixture
def stubbed(monkeypatch, isolated_paths):
    from aerotrack.eval import harness, track_harness, tune_tracker

    for mod in (harness, track_harness, tune_tracker):
        monkeypatch.setattr(mod, "Detector", BrightBoxDetector)
        monkeypatch.setattr(mod, "find_train_run", lambda ref: {**TRAIN, "name": ref})
    monkeypatch.setattr(harness, "PROCESSED_DIR", isolated_paths / "processed")
    return isolated_paths


def test_week11_degradation_config_runs_to_its_report(stubbed, tmp_path):
    from aerotrack.eval.harness import run_evaluation
    from aerotrack.eval.report import readme_section

    images = []
    rng = np.random.default_rng(0)
    for i in range(1, 5):
        img = np.full((240, 320, 3), 20, np.uint8)
        boxes = np.array([[20 + 5 * i, 30, 40, 24], [150, 100 + 10 * i, 12, 30]])
        _draw(img, boxes[0], car=True)
        _draw(img, boxes[1], car=False)
        path = stubbed / "raw" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img + rng.integers(0, 5, img.shape, dtype=np.uint8) * (img < 200))
        images.append(ImageGT(i, f"raw/{i}.png", 320, 240, boxes.astype(float), np.array([4, 1]),
                              np.zeros((0, 4))))
    SplitGT("visdrone_det", "test-dev", "visdrone", images).save(
        stubbed / "processed" / "visdrone_det" / "gt" / "test-dev.json")

    cfg = load_config(CONFIGS_DIR / "eval" / "w11_degradations.yaml",
                      [f"report_dir={tmp_path}/reports/w11"])
    out = run_evaluation(cfg)
    results = json.loads((out / "results.json").read_text())["results"]
    assert [r["model"] for r in results] == ["n640", "n1280"]
    for r in results:
        assert r["accuracy"]["per_class"]["car"]["AP"] == pytest.approx(1.0)
        scores = {x["label"]: x["mAP50-95"] for x in r["robustness"]}
        assert len(scores) == 12  # four degradations, three levels
        assert scores["motion_blur length=21"] < scores["motion_blur length=5"]
        assert scores["low_light gain=0.1"] == 0  # nothing is bright any more
    md = (out / "results.md").read_text()
    assert "## Robustness to synthetic degradations" in md and "(-100 %)" in md
    assert "motion_blur length=21" in readme_section(tmp_path / "reports")


@pytest.fixture
def mot_split(stubbed, monkeypatch):
    """Two sequences, one filmed in a video the detector was trained on: a car crossing at
    5 px per frame and a pedestrian standing still."""
    from collections import Counter

    from aerotrack.data.mot import write_benchmark
    from aerotrack.data.visdrone_mot import load_sequence
    from aerotrack.eval import track_harness, tune_tracker

    raw = stubbed / "raw" / "visdrone_mot" / "VisDrone2019-MOT-test-dev"
    seqs = []
    for name in ("uav0000009_00000_v", "uav0000201_00000_v"):
        rows = []
        for f in range(1, 13):
            img = np.full((240, 320, 3), 20, np.uint8)
            car, ped = (10 + 5 * f, 40, 40, 24), (200, 120, 14, 36)
            _draw(img, car, car=True)
            _draw(img, ped, car=False)
            path = raw / "sequences" / name / f"{f:07d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
            rows += [f"{f},1,{','.join(map(str, car))},1,4,0,0",
                     f"{f},2,{','.join(map(str, ped))},1,1,0,0"]
        ann = raw / "annotations" / f"{name}.txt"
        ann.parent.mkdir(parents=True, exist_ok=True)
        ann.write_text("\n".join(rows) + "\n")
        seqs.append(load_sequence(raw, name, Counter()))
    root = stubbed / "processed" / "visdrone_mot"
    for split in ("test-dev", "train", "val"):
        # Only the two classes that occur: TrackEval has no score for a class without a box.
        write_benchmark(root, split, seqs, ["pedestrian", "car"], threshold=0.5)
    monkeypatch.setitem(track_harness.MOT_ROOTS, "visdrone_mot", root)
    monkeypatch.setattr(tune_tracker, "tuning_sequences", lambda mot, splits: [
        (root / "train", s) for s in tune_tracker.sequences(root / "train")])
    return root


def test_camera_motion_config_runs_to_its_report(mot_split, tmp_path):
    from aerotrack.eval.report import readme_section
    from aerotrack.eval.track_harness import run_tracking_evaluation

    cfg = load_config(CONFIGS_DIR / "eval" / "w12_camera_motion.yaml",
                      [f"report_dir={tmp_path}/reports/w12", "latency.allow_throttled=true",
                       "latency.warmup=2", "latency.iters=5"])
    payload = json.loads((run_tracking_evaluation(cfg) / "results.json").read_text())
    assert [r["model"] for r in payload["results"]] == ["n640", "n640-cmc", "n1280", "n1280-cmc"]
    for r in payload["results"]:
        acc = r["accuracy"]
        assert acc["sequences"]["unseen"] == ["uav0000009_00000_v"]  # 0000201 gave training images
        assert acc["HOTA"] > 0.8 and acc["IDSW"] == 0
        assert acc["tracker"].get("camera_motion", False) == r["model"].endswith("-cmc")
        assert r["latency"][0]["tracking_included"] and r["latency"][0]["tracking"]["median_ms"] > 0
    assert "n640-cmc" in readme_section(tmp_path / "reports")


def test_camera_motion_grid_replays_cached_motions(mot_split, tmp_path):
    from aerotrack.eval.report import readme_section
    from aerotrack.eval.tune_tracker import run_tuning

    cfg = load_config(CONFIGS_DIR / "tune" / "w12_camera_motion.yaml",
                      [f"report_dir={tmp_path}/reports/tune"])
    payload = json.loads((run_tuning(cfg) / "results.json").read_text())
    for r in payload["results"]:
        assert len(r["trials"]) == 8  # 2 x 2 thresholds, with and without
        assert {t["tracker"]["camera_motion"] for t in r["trials"]} == {False, True}
        assert all(t["HOTA"] > 0.8 for t in r["trials"])
    assert "camera_motion=" in readme_section(tmp_path / "reports")


def test_total_p95_is_taken_per_iteration():
    """The slow stage changes from one frame to the next: the per-stage p95s must not add up."""
    samples = [{"preprocess": 1.0, "inference": 10.0 if i % 2 else 1.0,
                "postprocess": 1.0 if i % 2 else 10.0} for i in range(100)]
    s = summarize(samples)
    assert s["total"]["p95_ms"] == pytest.approx(12.0)
    assert s["inference"]["p95_ms"] + s["postprocess"]["p95_ms"] == pytest.approx(20.0)


def test_every_committed_config_loads():
    for path in Path(CONFIGS_DIR).glob("*/*.yaml"):
        if path.parent.name in ("train", "eval", "tune", "demo"):
            assert load_config(path, [])
