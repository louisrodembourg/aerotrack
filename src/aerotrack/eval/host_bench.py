"""Host stages of the C++ runtime against their own plain loops and against OpenCV.

Needs no dataset, no model and no GPU: frames are random pixels (a resize costs the same
whatever they show) and the NMS input is synthetic, clustered boxes for a sparse and a crowded
frame. The figures compare implementations on the machine that ran them; they are not pipeline
latencies and are never mixed with the T4 or M3 ones.

Every variant runs on one thread and is charged its CPU time, not wall time: the comparison
then holds on a shared machine, where a call can be interrupted for milliseconds. Variants of
a case run in turn, and output buffers are allocated once, as in the runtime.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from aerotrack import cpp_runtime
from aerotrack.experiments import start_run
from aerotrack.paths import REPORTS_DIR
from aerotrack.runtime import environment_info

FRAMES = [(765, 1360), (1080, 1920)]  # VisDrone-DET's most common size, Full HD
SIZES = [640, 1280]
OBJECTS = [30, 350]  # detections on the sparse and on the crowded clip (DECISIONS.md, demo video)
NAME = "host-stages"


def _opencv_letterbox(img: np.ndarray, size: int, out: np.ndarray, interpolation: int) -> None:
    """Ultralytics' LetterBox geometry, resized straight into a reused buffer."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = round((size - nh) / 2 - 0.1), round((size - nw) / 2 - 0.1)
    out[:top] = out[top + nh:] = 114
    out[top:top + nh, :left] = out[top:top + nh, left + nw:] = 114
    cv2.resize(img, (nw, nh), dst=out[top:top + nh, left:left + nw], interpolation=interpolation)


def crowded_head_output(objects: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """A raw detection head (4 + 10 classes, stride 8/16/32 anchors): ten candidates around
    each object above the tracker's 0.05 threshold, every other anchor below it."""
    n = sum((size // s) ** 2 for s in (8, 16, 32))
    raw = np.zeros((14, n), np.float32)
    raw[:2] = rng.uniform(0, size, (2, n))
    raw[2:4] = size / 32
    raw[4:] = rng.uniform(0, 0.04, (10, n))
    at = rng.choice(n, 10 * objects, replace=False)
    owner = np.repeat(np.arange(objects), 10)
    raw[:2, at] = (rng.uniform(20, size - 20, (objects, 2))[owner]
                   + rng.normal(0, size / 640, (len(at), 2))).T
    raw[4 + rng.integers(0, 10, objects)[owner], at] = rng.uniform(0.06, 0.95, len(at))
    return raw


def _time(variants: dict[str, Callable], warmup: int, iters: int) -> dict[str, dict]:
    samples: dict[str, list[float]] = {k: [] for k in variants}
    for i in range(warmup + iters):
        for name, fn in variants.items():
            t0 = time.thread_time_ns()
            fn()
            if i >= warmup:
                samples[name].append((time.thread_time_ns() - t0) / 1e6)
    return {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95)),
                "min_ms": float(np.min(v))} for k, v in samples.items()}


def run_host_bench(iters: int = 300, warmup: int = 30, reports_dir: Path = REPORTS_DIR) -> Path:
    cpp = cpp_runtime.load()
    config = {"name": NAME, "iters": iters, "warmup": warmup, "opencv_threads": 1, "seed": 0}
    rng = np.random.default_rng(config["seed"])
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the C++ stages are single-threaded
    cases = []
    try:
        with start_run(NAME, "bench-host", config, seed=0, device="cpu", tags=(NAME,)) as run:
            for h, w in FRAMES:
                img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                for size in SIZES:
                    out = np.zeros((size, size, 3), np.uint8)
                    if not np.array_equal(cpp.letterbox(img, size), cpp.letterbox(img, size, scalar=True)):
                        raise RuntimeError("vectorised letterbox differs from the plain loops")
                    ms = _time({
                        "plain": lambda i=img, s=size, o=out: cpp.letterbox(i, s, scalar=True, out=o),
                        "vectorised": lambda i=img, s=size, o=out: cpp.letterbox(i, s, out=o),
                        "opencv_exact": lambda i=img, s=size, o=out: _opencv_letterbox(
                            i, s, o, cv2.INTER_LINEAR_EXACT),
                        "opencv_linear": lambda i=img, s=size, o=out: _opencv_letterbox(
                            i, s, o, cv2.INTER_LINEAR),
                    }, warmup, iters)
                    cases.append({"stage": "letterbox", "case": f"{w}x{h} to {size}", "ms": ms})
            for size in SIZES:
                for objects in OBJECTS:
                    raw = crowded_head_output(objects, size, rng)
                    args = (raw, size, 1080, 1920, 0.05, 0.7, 500)
                    if not np.array_equal(cpp.postprocess(*args), cpp.postprocess(*args, scalar=True)):
                        raise RuntimeError("vectorised NMS differs from the plain loop")
                    ms = _time({"plain": lambda a=args: cpp.postprocess(*a, scalar=True),
                                "vectorised": lambda a=args: cpp.postprocess(*a)}, warmup, iters)
                    cases.append({"stage": "postprocess", "ms": ms,
                                  "case": f"{size}, {objects} objects ({10 * objects} candidates)"})
            run.summary({"cases": cases})
            payload = {"name": NAME, "kind": "host", "config": config, "run_id": run.id,
                       "compiler": cpp.compiler, "opencv": cv2.__version__,
                       "env": environment_info("cpu"), "cases": cases}
    finally:
        cv2.setNumThreads(threads)
    out_dir = reports_dir / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "results.md").write_text(render(payload))
    print(f"report: {out_dir / 'results.md'}")
    return out_dir


def host_table(payload: dict) -> str:
    rows = ["| Stage | Case | Plain loops | Vectorised | Speed-up | OpenCV exact | OpenCV default |",
            "|---|---|---|---|---|---|---|"]
    for c in payload["cases"]:
        ms = {k: v["median_ms"] for k, v in c["ms"].items()}
        cv = [f"{ms[k]:.2f}" if k in ms else "" for k in ("opencv_exact", "opencv_linear")]
        rows.append(f"| {c['stage']} | {c['case']} | {ms['plain']:.2f} | {ms['vectorised']:.2f} | "
                    f"{ms['plain'] / ms['vectorised']:.1f}x | {' | '.join(cv)} |")
    return (f"Median CPU time per call in ms, one thread, on {payload['env']['cpu']} ({payload['compiler']}, "
            f"OpenCV {payload['opencv']}), run `{payload['run_id']}`:\n\n" + "\n".join(rows))


def render(payload: dict) -> str:
    return f"""# {payload['name']}

Generated by `aerotrack bench-host` (no dataset, no GPU). Host stages of the C++ runtime:
the vectorised code against the plain loops it replaced, whose output it equals byte for byte
(checked before timing), and against OpenCV's resize: `INTER_LINEAR_EXACT`, the same 11-bit
arithmetic, and the default `INTER_LINEAR`, which rounds more coarsely. All are compiled or
shipped for this CPU, the plain loops included. The NMS input is synthetic. These figures
compare implementations on one CPU; they are not pipeline latencies.

{host_table(payload)}
"""
