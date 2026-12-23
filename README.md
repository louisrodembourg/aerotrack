# aerotrack

[![CI](https://github.com/louisrodembourg/aerotrack/actions/workflows/ci.yml/badge.svg)](https://github.com/louisrodembourg/aerotrack/actions/workflows/ci.yml)

**Real-time detection and tracking of vehicles and pedestrians in drone video, under an
embedded latency budget.** The deliverable is not a model but a measured trade-off: how
much accuracy each optimisation costs or buys at 25 FPS, batch 1, on a given device.

<img src="docs/presentation.webp" alt="30-second presentation: tracked drone footage, the Python and C++ pipelines racing on the same clock, and detection accuracy before and after fine-tuning" width="960">

<sub>The project in 30 seconds. The footage is VisDrone-MOT test-dev, never seen by the detector, tracked by
YOLO26n @ 1280 + ByteTrack; the numbers come from [`reports/`](reports). The longer 45 s demo is rendered by `make demo`
([how](DECISIONS.md#demo-video-week-12)).</sub>

## Highlights

- **145 FPS end to end on an NVIDIA T4, detection and tracking included:** 6.9 ms per frame
  (p95 7.5 ms) for YOLO26n @ 1280 + ByteTrack in C++, 5.8× inside the 25 FPS budget
  ([w10](reports/w10-cpp-tracking/results.md)). Timed on 100 frames of a clip with about 30
  objects in view; crowded frames cost more ([below](#speed-on-gpu-nvidia-t4)).
- **3.5× faster than the Python TensorRT pipeline at the same accuracy:** a C++ runtime
  (CUDA letterbox kernel, TensorRT FP16, NMS, ByteTrack) gives HOTA 46.8 against 46.7,
  going from 23.8 ms to 6.9 ms per frame.
- **Fine-tuning on drone images is the first-order gain:** mAP50-95 goes from 4.1
  (COCO weights, zero-shot) to 19.1 on VisDrone-DET test-dev, on the six classes COCO can name
  ([w3](reports/w3-vs-zero-shot/results.md)).
- **Small objects are won with resolution:** 640 → 1280 lifts mAP from 14.2 to 22.5 and
  doubles AP_small. Training at 1280 beats SAHI-style tiling at 640, and costs less latency
  ([w4](reports/w4-resolution/results.md), [w5](reports/w5-sahi/results.md)).
- **It transfers to another dataset:** on UAVDT, never used for training, the
  VisDrone-trained detector scores 28.4 mAP against 15.9 for COCO weights at the same 640
  input, and 30.3 at 1280 ([w11](reports/w11-uavdt-transfer/results.md)).
- **Its limits are measured too:** mAP falls to 9.1 at high altitude and 11.4 in fog on UAVDT,
  and strong motion blur erases the whole benefit of the 1280 input
  ([w11](reports/w11-degradations/results.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/tradeoff-dark.png">
  <img alt="Accuracy against latency per device: raising the input from 640 to 1280 lifts mAP from 14.2 to 22.5; the 1280 model fits the 40 ms budget on the T4 and on the M3 GPU, not on the CPU, where only the 640 inputs do." src="docs/tradeoff-light.png">
</picture>

<sub>Every point is a tracked run (`make figure`). Filled: plain YOLO26n at each input size.
Hollow: P2 head, or 2x2 tiling of the 640 model.</sub>

## What I built

| Area | Work |
|---|---|
| Detection | YOLO26 fine-tuned on VisDrone-DET (resolution sweep, P2 head, SAHI tiling, copy-paste augmentation), with ignored regions masked at training |
| Tracking | ByteTrack with a Kalman filter written from scratch, checked against Ultralytics; tracker thresholds tuned on sequences held out from both training and test; hybrid keyframe mode for CPU |
| Deployment | ONNX Runtime, TensorRT FP16 / INT8 (PTQ), a C++ runtime with a CUDA preprocessing kernel and ByteTrack ported to C++ (pybind11), tested equal to the Python reference |
| Evaluation | COCO mAP and TrackEval (HOTA, MOTA, IDF1); per-stage latency, device-synchronised, with the device, runtime versions and power state recorded |
| Infrastructure | Every number from a tracked run (config, commit + diff, seed, environment); remote training and benchmarks on Kaggle's free T4s driven from the CLI; locked environment shared by macOS (MPS) and Linux (CUDA); 126 tests run without any dataset, in CI on x86-64 and arm64 Linux |

```mermaid
flowchart LR
    A[Drone frame] --> B["Letterbox<br/>CUDA kernel<br/>0.9 ms"]
    B --> C["YOLO26n @ 1280<br/>TensorRT FP16<br/>5.0 ms"]
    C --> D["NMS<br/>0.8 ms"]
    D --> E["ByteTrack +<br/>Kalman filter<br/>0.2 ms"]
    E --> F[Tracks:<br/>id, box, class]
```

<sub>Median stage times of the C++ pipeline on a T4, from
[w10-cpp-tracking](reports/w10-cpp-tracking/results.md).</sub>

## Why the numbers can be trusted

- **No leakage:** fine-tuned models are reported on VisDrone-DET **test-dev**, never on
  val, which selects the checkpoint. Tracking is scored on the MOT sequences whose source
  video gave no training image, from a committed list.
- **No hand-typed results:** the tables are generated from `reports/*/results.json`, and
  each row names the tracked run (`runs/<id>/run.json`) that produced it. The headline numbers
  above are recomputed from those files by a test ([`test_reports.py`](tests/test_reports.py)).
- **Latency with context:** batch 1, images pre-decoded, a device sync after each stage.
  Each figure carries its device, its torch / ONNX Runtime / TensorRT versions and its
  power state; a throttled Mac is refused.
- **One pipeline for accuracy and latency** (`aerotrack.inference.Detector`): a backend
  can never be timed with one preprocessing and scored with another.
- **Every non-trivial choice is written down with the alternative rejected:**
  [DECISIONS.md](DECISIONS.md).

## Budget and hardware

Every variant is judged against one budget (`configs/project.yaml`):

> End-to-end pipeline (preprocess → detection → NMS → tracking) **≥ 25 FPS, batch 1**.

Development and the CPU / MPS figures run on an Apple M3 Pro. TensorRT and the C++ runtime
are measured on Kaggle's NVIDIA T4, stated as such and never as embedded. A Jetson Orin Nano
would give the embedded figure through the same `Detector`; buying one is still open
([DECISIONS.md](DECISIONS.md#hardware-for-weeks-8-10-end-of-week-6)).

## Findings

Detection on VisDrone-DET test-dev (1610 images never used for training or checkpoint
selection), mAP50-95 in %. Latency is measured on an Apple M3 Pro on AC power unless
stated, detection only unless stated.

### Accuracy

- **Fine-tuning is the first-order gain.** On the six classes COCO can name, YOLO26n goes
  from 4.1 zero-shot to 19.1 fine-tuned, YOLO26s from 7.9 to 23.3
  ([w3-vs-zero-shot](reports/w3-vs-zero-shot/results.md)).
- **YOLO26n is the primary axis.** s adds 3.6 points on the ten VisDrone classes (14.2 →
  17.8) but is the only one of the two to miss 25 FPS on CPU
  ([w3-reference](reports/w3-reference/results.md)).
- **Resolution is the strongest lever for small objects.** YOLO26n at 640 / 960 / 1280:
  14.2 / 19.0 / 22.5 mAP, AP_small doubling from 6.4 to 12.9. On CPU, inference time
  grows with pixel count, so only 640 stays within 25 FPS; on MPS all three do
  ([w4-resolution](reports/w4-resolution/results.md)).
- **A P2 (stride-4) head adds 1.2 points** at both 640 and 960, for 15 to 45 % more
  latency. On GPU, resolution buys more per millisecond (plain 1280 beats P2 at 960); on
  CPU, P2 at 640 is the most accurate model within the budget: 15.4 mAP at 33 FPS
  ([w4-p2](reports/w4-p2/results.md)).
- **Tiled inference (SAHI-style) helps, but training at the target resolution helps
  more.** Cutting each frame into 2x2 tiles plus the whole frame lifts the 640 model from
  14.2 to 18.1 mAP (27.9 ms on MPS); the model trained at 1280 reaches 22.5 in a single
  pass for 23.5 ms ([w5-sahi](reports/w5-sahi/results.md)).
- **Copy-paste of rare small objects does not help here.** Pasting objects of the five
  rarest classes into training images changes test-dev mAP by -0.1 (640) and -0.2 (1280),
  and the rare classes themselves by about a point either way
  ([w5-copy-paste](reports/w5-copy-paste/results.md)). The reference detector stays the
  plain one.

### Tracking

- **Tracking follows detection, and costs little.** ByteTrack (Kalman filter written from
  scratch, checked against Ultralytics' implementation) on VisDrone-MOT test-dev, scored on
  the 12 sequences whose videos the detector never saw. With thresholds tuned on separate
  unseen sequences, HOTA is 39.2 behind the 640 model and 46.8 behind the 1280 one (36.5
  and 42.1 with the defaults), with a third of the ID switches. The tracker takes ~1 ms
  per frame; end to end, n at 640 runs at 98 FPS on MPS and 44 FPS on CPU, n at 1280 at
  45 FPS on MPS ([w6-bytetrack-tuned](reports/w6-bytetrack-tuned/results.md),
  [w6-tracker-tuning](reports/w6-tracker-tuning/results.md)).
- **On CPU, keyframes buy back accuracy.** Running the 1280 model on one frame in three
  and letting the Kalman filter carry the tracks in between gives HOTA 42.7 at 32.6 FPS
  (mean) on ONNX Runtime CPU, against 39.2 for the 640 model on every frame, where the 1280
  model alone runs at 11 FPS. The price is an uneven frame time (~90 ms keyframes). With
  keyframes close together, Kalman prediction between them beats running the 640 model
  there; five frames apart, it drifts. On GPU, the 1280 model on every frame already fits
  the budget ([w6-keyframe](reports/w6-keyframe/results.md)).

### Speed on GPU (NVIDIA T4)

- **TensorRT FP16 is free accuracy-wise and halves inference; INT8 is not worth it here.**
  TensorRT FP16 gives the same mAP as torch FP32 to the decimal and runs the network 1.9-2.4x
  faster (640: 8.4 → 3.5 ms; 1280: 12.1 → 6.2 ms). INT8 post-training quantisation adds under
  10 % speed for -1.4 / -1.9 mAP ([w8-tensorrt](reports/w8-tensorrt/results.md)).
- **Then NMS was the bottleneck, and moving it to the host fixed it.** On the GPU, NMS took
  13.8-17.7 ms, more than the network. Copying the raw output to the CPU first cuts it to
  4.6-6.2 ms with identical detections: end to end, TensorRT FP16 runs n at 640 in 10.6 ms
  (95 FPS) and n at 1280 in 19.8 ms (51 FPS)
  ([w8-postprocess](reports/w8-postprocess/results.md)).
- **The C++ runtime halves the 640 pipeline at identical accuracy.** Same TensorRT FP16
  engines, same stages, one session: test-dev mAP50-95 is unchanged (14.2 and 22.6), and
  end to end goes from 10.1 to 5.3 ms at 640 (99 → 187 FPS) and from 19.5 to 14.1 ms at
  1280 (51 → 71 FPS). The gain is Python overhead: inference 3.7 → 2.1 ms and 6.6 → 4.9 ms
  (same engine), NMS 4.2 → 0.3 ms and 5.9 → 0.8 ms. p95 drops from 17.1 to 6.3 ms and from
  30.2 to 16.5 ms. Preprocessing is then the largest stage: the hand-written letterbox
  (single-threaded, no SIMD) is slower than OpenCV's, 2.9 vs 2.2 ms and 8.2 vs 6.7 ms
  ([w9-cpp](reports/w9-cpp/results.md)).
- **Preprocessing on the GPU: n at 1280 in 6.3 ms (160 FPS).** Uploading the original frame
  and letterboxing it in one CUDA kernel, with the host's integer arithmetic, gives
  identical detections (same mAP50-95 and per-class AP) and cuts preprocessing from 2.5 to
  0.8 ms at 640 and from 7.4 to 0.8 ms at 1280: end to end 4.7 → 2.7 ms (367 FPS) and
  12.6 → 6.3 ms, p95 3.5 and 7.1 ms. It is the C++ runtime's default
  ([w9-cpp-preprocess](reports/w9-cpp-preprocess/results.md)).
- **Detection + tracking end to end in C++: n at 1280 tracks in 6.9 ms per frame (145
  FPS).** ByteTrack and its Kalman filter ported to C++ give the same tracks as the Python
  ones (tested on identical detections) and the same scores on VisDrone-MOT test-dev: HOTA
  46.8 vs 46.7 at 1280, 39.1 vs 39.2 at 640, on the 12 sequences unseen by the detector.
  With tracking inside the timed loop, the frame goes from 23.8 to 6.9 ms at 1280 and from
  14.2 to 2.9 ms at 640, p95 from 40.7 to 7.5 ms; the tracker itself from 3.8 to 0.2 ms
  ([w10-cpp-tracking](reports/w10-cpp-tracking/results.md)).

- **Crowded frames: C++ postprocessing 4x faster, on the host CPU.** Timing the host stages on
  synthetic frames showed where a crowd hurts: at 1280, NMS over 3500 candidates brought the
  stage from 0.3 to 5.1 ms. Written without a branch per box, that loop is vectorised by the
  compiler: 1.2 ms, same boxes bit for bit. The host letterbox, slower than OpenCV's in the
  first C++ version, is 1.7-1.8x faster with SSE / NEON: ahead of OpenCV's bit-exact resize,
  still 11-34 % behind its default one, which rounds more coarsely. Measured on an Intel Xeon at
  2.30 GHz ([host-stages](reports/host-stages/results.md)); the T4 figures predate this change.
- **What the headline does not cover.** The end-to-end figures are timed on one sparse clip.
  On the M3 Pro, the same model drops from 45 FPS there to 24 FPS, under the budget, on a
  street with 345 detections per frame ([DECISIONS.md](DECISIONS.md#demo-video-week-12)). A
  crowded clip has not been timed on the T4 yet.

### Robustness

- **The detectors transfer to UAVDT, except from high up and in fog.** On UAVDT test
  (16 592 frames, vehicles only, never used for training), mAP50-95 is 15.9 for COCO
  YOLO26n, 28.4 for the VisDrone model at 640 and 30.3 at 1280. By attribute, the 1280
  model reaches 47.0 at low altitude but 9.1 at high altitude, and 43.8 at night but 11.4
  in fog ([w11-uavdt-transfer](reports/w11-uavdt-transfer/results.md)).
- **The 1280 model loses more than the 640 one when the frame loses detail.** On degraded
  copies of VisDrone-DET test-dev, a 5 px motion blur costs it 19 % of its mAP against 3 %, and
  JPEG at quality 10 costs 51 % against 24 %. At 11 px of blur its lead is gone (9.0 vs 8.8),
  and at 21 px it is the worse of the two (2.3 vs 2.6). A likely reason: a 1280 input lives on
  fine detail, which blur and compression destroy first, while shrinking to 640 already averages
  it away. Darkness is different: at a tenth of the exposure, 1280 keeps 10.6 mAP against 5.5.
  Neither model was trained on degraded frames
  ([w11-degradations](reports/w11-degradations/results.md)).

## Roadmap

| Weeks | Stage | |
|---|---|---|
| 1–2 | foundations, data pipeline, COCO baseline | done |
| 3–5 | fine-tuning on VisDrone-DET: resolution, P2 head, SAHI, copy-paste → reference detector frozen | done |
| 6–7 | ByteTrack on VisDrone-MOT (TrackEval), Kalman filter from scratch, keyframe mode, hardware decision | done |
| 8–10 | TensorRT FP16 / INT8, NMS placement, C++ runtime, CUDA preprocessing, ByteTrack in C++ | done |
| 11 | robustness: VisDrone → UAVDT transfer by attribute, synthetic degradations | done |
| 12 | demo video, write-up | done |
| next | camera-motion compensation for ByteTrack (`track/motion.py`) | written and tested on synthetic scenes, off by default, **not yet measured on VisDrone** (`make w12-camera-motion-tune`) |

## Full results

Generated by `uv run aerotrack readme-table` from `reports/*/results.json`; each row names
its tracked run. Methodology: [DECISIONS.md](DECISIONS.md).

<details>
<summary><b>Every table, per experiment</b> (accuracy, per-stage latency, tracking)</summary>

<!-- results:start -->
#### baseline ([full report](reports/baseline/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n | visdrone_to_coco | 640 | 9.3 | 16.2 | 2.8 | 14.8 | 47.5 | 548 | `20261026-122239-baseline-yolo26n-6c1c21` |
| yolo26s | visdrone_to_coco | 640 | 14.3 | 23.8 | 5.4 | 21.8 | 60.7 | 548 | `20261026-122333-baseline-yolo26s-fdf2b2` |
| yolo11n | visdrone_to_coco | 640 | 8.7 | 15.1 | 2.7 | 13.6 | 47.4 | 548 | `20261026-122437-baseline-yolo11n-6dd85e` |
| yolo11s | visdrone_to_coco | 640 | 13.4 | 22.4 | 4.7 | 21.3 | 58.1 | 548 | `20261026-122531-baseline-yolo11s-ce018b` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 0.9 | 5.3 | 1.0 | 7.6 | 9.3 | 131.4 | yes |
| yolo26n | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.5 | 18.9 | 0.9 | 21.4 | 22.8 | 46.8 | yes |
| yolo26s | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.1 | 11.9 | 1.4 | 14.4 | 15.6 | 69.5 | yes |
| yolo26s | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.6 | 59.1 | 1.3 | 62.2 | 66.4 | 16.1 | no |
| yolo11n | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 0.9 | 5.4 | 1.1 | 7.6 | 9.0 | 132.2 | yes |
| yolo11n | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 2.0 | 23.0 | 1.0 | 26.4 | 31.2 | 37.9 | yes |
| yolo11s | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.8 | 11.7 | 1.3 | 14.7 | 15.8 | 68.1 | yes |
| yolo11s | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 2.7 | 61.8 | 1.3 | 65.6 | 67.3 | 15.2 | no |

#### baseline-testdev ([full report](reports/baseline-testdev/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n | visdrone_to_coco | 640 | 4.1 | 7.6 | 1.3 | 8.4 | 24.1 | 1610 | `20261025-181334-baseline-testdev-yolo26n-39283d` |
| yolo26s | visdrone_to_coco | 640 | 7.9 | 13.8 | 2.7 | 13.7 | 36.3 | 1610 | `20261025-181538-baseline-testdev-yolo26s-083bf8` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|

#### host-stages ([full report](reports/host-stages/results.md))

Median CPU time per call in ms, one thread, on Intel(R) Xeon(R) Processor @ 2.30GHz (GNU 13.3.0, OpenCV 5.0.0), run `20261223-221514-host-stages-bda85b`:

| Stage | Case | Plain loops | Vectorised | Speed-up | OpenCV exact | OpenCV default |
|---|---|---|---|---|---|---|
| letterbox | 1360x765 to 640 | 2.04 | 1.11 | 1.8x | 1.68 | 0.83 |
| letterbox | 1360x765 to 1280 | 4.62 | 2.66 | 1.7x | 3.68 | 2.39 |
| letterbox | 1920x1080 to 640 | 1.29 | 0.72 | 1.8x | 1.33 | 0.61 |
| letterbox | 1920x1080 to 1280 | 6.39 | 3.54 | 1.8x | 4.93 | 2.92 |
| postprocess | 640, 30 objects (300 candidates) | 0.13 | 0.09 | 1.4x |  |  |
| postprocess | 640, 350 objects (3500 candidates) | 5.02 | 1.08 | 4.6x |  |  |
| postprocess | 1280, 30 objects (300 candidates) | 0.26 | 0.23 | 1.1x |  |  |
| postprocess | 1280, 350 objects (3500 candidates) | 5.14 | 1.23 | 4.2x |  |  |

#### w10-cpp-tracking ([full report](reports/w10-cpp-tracking/results.md))

HOTA, MOTA, IDF1, IDSW on the 12 sequences unseen by the detector:

| Model | Tracker | imgsz | HOTA | MOTA | IDF1 | IDSW | HOTA, all 17 seq. | Run |
|---|---|---|---|---|---|---|---|---|
| n640-python | bytetrack | 640 | 39.2 | 8.4 | 45.9 | 1162 | 39.0 | `20261103-203853-w10-cpp-tracking-n640-python-4be1e7` |
| n640-cpp | bytetrack-cpp | 640 | 39.1 | 8.6 | 45.8 | 1163 | 38.8 | `20261103-205304-w10-cpp-tracking-n640-cpp-7af2b5` |
| n1280-python | bytetrack | 1280 | 46.7 | 29.3 | 56.9 | 1253 | 47.1 | `20261103-205818-w10-cpp-tracking-n1280-python-ffddba` |
| n1280-cpp | bytetrack-cpp | 1280 | 46.8 | 30.3 | 57.1 | 1274 | 47.2 | `20261103-211246-w10-cpp-tracking-n1280-cpp-56119f` |

| Model | Backend | Device | Versions | Track | Total median | Total mean | Total p95 | Total max | FPS | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| n640-python | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 3.5 | 14.2 | 16.4 | 29.4 | 46.3 | 70.4 (median) | yes |
| n640-cpp | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 0.1 | 2.9 | 3.0 | 4.4 | 4.6 | 347.8 (median) | yes |
| n1280-python | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 3.8 | 23.8 | 26.6 | 40.7 | 70.3 | 42.0 (median) | yes |
| n1280-cpp | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 0.2 | 6.9 | 7.0 | 7.5 | 9.1 | 145.5 (median) | yes |

#### w11-degradations ([full report](reports/w11-degradations/results.md))

| Model | clean | motion_blur length=5 | motion_blur length=11 | motion_blur length=21 | noise sigma=5 | noise sigma=15 | noise sigma=30 | jpeg quality=50 | jpeg quality=20 | jpeg quality=10 | low_light gain=0.5 | low_light gain=0.25 | low_light gain=0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n640 | 14.2 | 13.8 (-3 %) | 8.8 (-38 %) | 2.6 (-82 %) | 13.5 (-5 %) | 9.3 (-34 %) | 4.2 (-70 %) | 12.8 (-10 %) | 12.9 (-9 %) | 10.7 (-24 %) | 13.1 (-8 %) | 10.4 (-26 %) | 5.5 (-61 %) |
| n1280 | 22.5 | 18.3 (-19 %) | 9.0 (-60 %) | 2.3 (-90 %) | 21.5 (-5 %) | 13.2 (-41 %) | 4.7 (-79 %) | 18.9 (-16 %) | 17.6 (-22 %) | 11.1 (-51 %) | 21.5 (-5 %) | 18.4 (-18 %) | 10.6 (-53 %) |

#### w11-uavdt-transfer ([full report](reports/w11-uavdt-transfer/results.md))

| Model | all | altitude=high | altitude=low | altitude=medium | long_term=false | long_term=true | view=bird | view=front | view=side | weather=daylight | weather=fog | weather=night |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n-coco-640 | 15.9 | 0.7 | 32.6 | 14.1 | 15.1 | 22.0 | 4.3 | 17.6 | 25.9 | 22.0 | 0.7 | 25.2 |
| n640-visdrone | 28.4 | 8.6 | 44.8 | 30.8 | 27.3 | 38.5 | 15.9 | 32.1 | 38.7 | 35.1 | 10.7 | 41.7 |
| n1280-visdrone | 30.3 | 9.1 | 47.0 | 33.6 | 28.9 | 42.4 | 16.5 | 34.3 | 41.5 | 37.6 | 11.4 | 43.8 |
| *frames* | 16592 | 1680 | 6987 | 7925 | 13157 | 3435 | 3217 | 10464 | 7611 | 9376 | 2181 | 5035 |

#### w3-reference ([full report](reports/w3-reference/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261026-123237-w3-reference-visdrone-yolo26n-640-028952` |
| visdrone-yolo26s-640 | visdrone | 640 | 17.8 | 31.0 | 9.0 | 26.9 | 38.1 | 1610 | `20261026-123505-w3-reference-visdrone-yolo26s-640-47ce4e` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.0 | 6.0 | 1.4 | 8.4 | 10.3 | 119.2 | yes |
| visdrone-yolo26n-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.5 | 18.9 | 1.7 | 22.4 | 24.8 | 44.7 | yes |
| visdrone-yolo26s-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.2 | 11.9 | 1.6 | 14.7 | 17.0 | 67.8 | yes |
| visdrone-yolo26s-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.4 | 59.8 | 1.8 | 63.1 | 66.4 | 15.8 | no |

#### w3-vs-zero-shot ([full report](reports/w3-vs-zero-shot/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n-coco | visdrone_to_coco | 640 | 4.1 | 7.6 | 1.3 | 8.4 | 24.1 | 1610 | `20261026-075557-w3-vs-zero-shot-yolo26n-coco-1df4c2` |
| visdrone-yolo26n-640 | visdrone_to_coco | 640 | 19.1 | 34.1 | 8.8 | 28.1 | 41.2 | 1610 | `20261026-080420-w3-vs-zero-shot-visdrone-yolo26n-640-eb9bc6` |
| yolo26s-coco | visdrone_to_coco | 640 | 7.9 | 13.8 | 2.7 | 13.7 | 36.3 | 1610 | `20261026-083827-w3-vs-zero-shot-yolo26s-coco-445337` |
| visdrone-yolo26s-640 | visdrone_to_coco | 640 | 23.3 | 40.4 | 11.8 | 34.1 | 43.4 | 1610 | `20261026-100208-w3-vs-zero-shot-visdrone-yolo26s-640-34a24d` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|

#### w4-p2 ([full report](reports/w4-p2/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261028-144908-w4-p2-visdrone-yolo26n-640-9a0f13` |
| visdrone-yolo26n-p2-640 | visdrone | 640 | 15.4 | 27.8 | 7.5 | 23.1 | 35.0 | 1610 | `20261028-145127-w4-p2-visdrone-yolo26n-p2-640-ce5b97` |
| visdrone-yolo26n-960 | visdrone | 960 | 19.0 | 33.1 | 10.2 | 27.9 | 38.7 | 1610 | `20261028-145423-w4-p2-visdrone-yolo26n-960-63db23` |
| visdrone-yolo26n-p2-960 | visdrone | 960 | 20.2 | 35.4 | 11.3 | 29.3 | 40.8 | 1610 | `20261028-145655-w4-p2-visdrone-yolo26n-p2-960-344600` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.1 | 6.1 | 1.5 | 8.7 | 10.9 | 115.3 | yes |
| visdrone-yolo26n-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.7 | 18.6 | 1.3 | 21.7 | 23.6 | 46.1 | yes |
| visdrone-yolo26n-p2-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.1 | 7.2 | 1.6 | 10.0 | 12.0 | 99.9 | yes |
| visdrone-yolo26n-p2-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.5 | 27.2 | 1.7 | 30.3 | 33.1 | 33.0 | yes |
| visdrone-yolo26n-960 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 2.0 | 9.5 | 1.8 | 13.5 | 15.3 | 74.3 | yes |
| visdrone-yolo26n-960 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 3.4 | 41.3 | 1.9 | 46.6 | 49.5 | 21.5 | no |
| visdrone-yolo26n-p2-960 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 2.1 | 14.6 | 2.3 | 19.0 | 21.8 | 52.6 | yes |
| visdrone-yolo26n-p2-960 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 3.3 | 60.4 | 2.3 | 66.0 | 70.0 | 15.1 | no |

#### w4-resolution ([full report](reports/w4-resolution/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261027-210740-w4-resolution-visdrone-yolo26n-640-a49658` |
| visdrone-yolo26n-960 | visdrone | 960 | 19.0 | 33.1 | 10.2 | 27.9 | 38.7 | 1610 | `20261027-211003-w4-resolution-visdrone-yolo26n-960-84f637` |
| visdrone-yolo26n-1280 | visdrone | 1280 | 22.5 | 38.9 | 12.9 | 32.6 | 42.8 | 1610 | `20261027-211247-w4-resolution-visdrone-yolo26n-1280-d04a2c` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.1 | 6.3 | 1.5 | 8.8 | 12.1 | 113.1 | yes |
| visdrone-yolo26n-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.6 | 18.6 | 1.3 | 21.9 | 28.2 | 45.7 | yes |
| visdrone-yolo26n-960 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 2.0 | 9.7 | 1.6 | 13.3 | 15.4 | 75.1 | yes |
| visdrone-yolo26n-960 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 3.6 | 41.7 | 2.4 | 47.7 | 50.8 | 21.0 | no |
| visdrone-yolo26n-1280 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 3.2 | 16.5 | 2.1 | 22.0 | 25.2 | 45.4 | yes |
| visdrone-yolo26n-1280 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 6.5 | 78.7 | 2.6 | 87.9 | 91.9 | 11.4 | no |

#### w5-copy-paste ([full report](reports/w5-copy-paste/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261031-202240-w5-copy-paste-visdrone-yolo26n-640-02aeed` |
| visdrone-yolo26n-640-cp | visdrone | 640 | 14.1 | 25.2 | 6.1 | 21.4 | 33.1 | 1610 | `20261031-202602-w5-copy-paste-visdrone-yolo26n-640-cp-a287aa` |
| visdrone-yolo26n-1280 | visdrone | 1280 | 22.5 | 38.9 | 12.9 | 32.6 | 42.8 | 1610 | `20261031-202921-w5-copy-paste-visdrone-yolo26n-1280-81ae85` |
| visdrone-yolo26n-1280-cp | visdrone | 1280 | 22.3 | 38.5 | 12.8 | 32.5 | 42.1 | 1610 | `20261031-203254-w5-copy-paste-visdrone-yolo26n-1280-cp-2b207f` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|

#### w5-sahi ([full report](reports/w5-sahi/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261028-180657-w5-sahi-visdrone-yolo26n-640-4d0a84` |
| visdrone-yolo26n-640-tiled | visdrone | 640 (2x2+full) | 18.1 | 32.5 | 10.5 | 25.3 | 31.8 | 1610 | `20261028-180917-w5-sahi-visdrone-yolo26n-640-tiled-bc48bf` |
| visdrone-yolo26n-p2-640-tiled | visdrone | 640 (2x2+full) | 19.3 | 34.9 | 11.7 | 26.7 | 33.2 | 1610 | `20261028-181356-w5-sahi-visdrone-yolo26n-p2-640-tiled-f5be67` |
| visdrone-yolo26n-1280 | visdrone | 1280 | 22.5 | 38.9 | 12.9 | 32.6 | 42.8 | 1610 | `20261028-182016-w5-sahi-visdrone-yolo26n-1280-e2b473` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.0 | 5.7 | 1.3 | 8.3 | 9.8 | 120.5 | yes |
| visdrone-yolo26n-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.7 | 18.6 | 1.3 | 21.7 | 24.0 | 46.0 | yes |
| visdrone-yolo26n-640-tiled | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 4.1 | 19.9 | 4.0 | 27.9 | 33.5 | 35.8 | yes |
| visdrone-yolo26n-640-tiled | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 7.6 | 82.4 | 4.3 | 94.3 | 101.4 | 10.6 | no |
| visdrone-yolo26n-p2-640-tiled | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 4.0 | 31.6 | 4.6 | 40.3 | 45.6 | 24.8 | no |
| visdrone-yolo26n-p2-640-tiled | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 7.6 | 120.0 | 5.3 | 132.8 | 140.3 | 7.5 | no |
| visdrone-yolo26n-1280 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 3.8 | 17.2 | 2.4 | 23.5 | 26.4 | 42.6 | yes |
| visdrone-yolo26n-1280 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 7.1 | 82.2 | 2.4 | 91.9 | 104.2 | 10.9 | no |

#### w6-bytetrack ([full report](reports/w6-bytetrack/results.md))

HOTA, MOTA, IDF1, IDSW on the 12 sequences unseen by the detector:

| Model | Tracker | imgsz | HOTA | MOTA | IDF1 | IDSW | HOTA, all 17 seq. | Run |
|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | bytetrack | 640 | 36.5 | -5.6 | 40.9 | 3790 | 35.1 | `20261028-213022-w6-bytetrack-visdrone-yolo26n-640-45f93a` |
| visdrone-yolo26n-p2-640 | bytetrack | 640 | 37.4 | -9.8 | 41.9 | 3630 | 36.3 | `20261028-213421-w6-bytetrack-visdrone-yolo26n-p2-640-9f824f` |
| visdrone-yolo26n-960 | bytetrack | 960 | 41.7 | 8.4 | 47.0 | 3585 | 41.3 | `20261028-213852-w6-bytetrack-visdrone-yolo26n-960-16a9a0` |
| visdrone-yolo26n-1280 | bytetrack | 1280 | 42.1 | 7.6 | 48.2 | 3438 | 43.5 | `20261028-214340-w6-bytetrack-visdrone-yolo26n-1280-315ce6` |

| Model | Backend | Device | Versions | Track | Total median | Total mean | Total p95 | Total max | FPS | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.3 | 10.2 | 10.9 | 16.5 | 20.2 | 98.1 (median) | yes |
| visdrone-yolo26n-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.5 | 23.0 | 23.8 | 29.0 | 33.0 | 43.4 (median) | yes |
| visdrone-yolo26n-p2-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.4 | 11.4 | 12.2 | 17.0 | 24.0 | 88.0 (median) | yes |
| visdrone-yolo26n-p2-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.5 | 31.9 | 32.7 | 38.2 | 44.0 | 31.4 (median) | yes |
| visdrone-yolo26n-960 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.4 | 14.7 | 15.6 | 21.0 | 27.4 | 68.1 (median) | yes |
| visdrone-yolo26n-960 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.5 | 48.6 | 49.0 | 54.3 | 60.9 | 20.6 (median) | no |
| visdrone-yolo26n-1280 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.5 | 23.3 | 24.1 | 29.3 | 38.2 | 43.0 (median) | yes |
| visdrone-yolo26n-1280 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.6 | 87.9 | 89.0 | 94.6 | 103.2 | 11.4 (median) | no |

#### w6-bytetrack-tuned ([full report](reports/w6-bytetrack-tuned/results.md))

HOTA, MOTA, IDF1, IDSW on the 12 sequences unseen by the detector:

| Model | Tracker | imgsz | HOTA | MOTA | IDF1 | IDSW | HOTA, all 17 seq. | Run |
|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | bytetrack | 640 | 39.2 | 8.5 | 46.0 | 1139 | 39.0 | `20261028-231419-w6-bytetrack-tuned-visdrone-yolo26n-640-172922` |
| visdrone-yolo26n-1280 | bytetrack | 1280 | 46.8 | 29.5 | 57.2 | 1266 | 47.2 | `20261028-231814-w6-bytetrack-tuned-visdrone-yolo26n-1280-193d7d` |

| Model | Backend | Device | Versions | Track | Total median | Total mean | Total p95 | Total max | FPS | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.0 | 10.2 | 10.8 | 15.5 | 24.7 | 97.6 (median) | yes |
| visdrone-yolo26n-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.1 | 22.7 | 23.4 | 27.6 | 31.9 | 44.0 (median) | yes |
| visdrone-yolo26n-1280 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.2 | 22.4 | 23.2 | 27.3 | 35.1 | 44.6 (median) | yes |
| visdrone-yolo26n-1280 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.3 | 87.7 | 88.5 | 92.8 | 111.8 | 11.4 (median) | no |

#### w6-keyframe ([full report](reports/w6-keyframe/results.md))

HOTA, MOTA, IDF1, IDSW on the 12 sequences unseen by the detector:

| Model | Tracker | imgsz | HOTA | MOTA | IDF1 | IDSW | HOTA, all 17 seq. | Run |
|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | bytetrack | 640 | 39.2 | 8.5 | 46.0 | 1139 | 39.0 | `20261029-084648-w6-keyframe-visdrone-yolo26n-640-83502b` |
| visdrone-yolo26n-1280 | bytetrack | 1280 | 46.8 | 29.5 | 57.2 | 1266 | 47.2 | `20261029-085032-w6-keyframe-visdrone-yolo26n-1280-83216c` |
| key1280-k2+640 | bytetrack | 1280 | 42.8 | 20.9 | 51.2 | 980 | 43.0 | `20261029-085619-w6-keyframe-key1280-k2+640-d61a1e` |
| key1280-k5+640 | bytetrack | 1280 | 40.7 | 11.9 | 48.0 | 1046 | 41.1 | `20261029-090112-w6-keyframe-key1280-k5+640-044306` |
| key1280-k2-predict | bytetrack | 1280 | 44.7 | 29.7 | 54.2 | 1388 | 45.3 | `20261029-090531-w6-keyframe-key1280-k2-predict-db0c60` |
| key1280-k3-predict | bytetrack | 1280 | 42.7 | 26.3 | 52.0 | 1440 | 43.3 | `20261029-090931-w6-keyframe-key1280-k3-predict-1e5312` |
| key1280-k5-predict | bytetrack | 1280 | 39.7 | 24.7 | 47.8 | 1325 | 39.6 | `20261029-091251-w6-keyframe-key1280-k5-predict-86ed3d` |

| Model | Backend | Device | Versions | Track | Total median | Total mean | Total p95 | Total max | FPS | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| visdrone-yolo26n-640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.0 | 10.1 | 10.7 | 14.7 | 19.0 | 98.8 (median) | yes |
| visdrone-yolo26n-640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.1 | 22.8 | 23.7 | 28.0 | 46.2 | 43.8 (median) | yes |
| visdrone-yolo26n-1280 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.2 | 22.2 | 22.9 | 27.7 | 35.4 | 45.1 (median) | yes |
| visdrone-yolo26n-1280 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.3 | 87.7 | 88.5 | 93.5 | 102.4 | 11.4 (median) | no |
| key1280-k2+640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.0 | 19.8 | 16.5 | 26.5 | 31.6 | 60.5 (mean) | yes |
| key1280-k2+640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.1 | 59.0 | 57.0 | 92.0 | 98.2 | 17.5 (mean) | no |
| key1280-k5+640 | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 1.0 | 9.0 | 12.3 | 23.6 | 28.0 | 81.4 (mean) | yes |
| key1280-k5+640 | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 1.1 | 24.2 | 37.2 | 89.8 | 96.1 | 26.9 (mean) | yes |
| key1280-k2-predict | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 0.5 | 10.7 | 11.8 | 26.2 | 40.6 | 84.9 (mean) | yes |
| key1280-k2-predict | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 0.6 | 44.2 | 45.2 | 93.7 | 98.9 | 22.1 (mean) | no |
| key1280-k3-predict | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 0.2 | 0.2 | 8.0 | 25.2 | 35.8 | 124.8 (mean) | yes |
| key1280-k3-predict | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 0.2 | 0.2 | 30.7 | 92.6 | 113.0 | 32.6 (mean) | yes |
| key1280-k5-predict | torch | Apple M3 Pro GPU (MPS) [AC] | torch 2.14.1 | 0.1 | 0.1 | 4.6 | 22.8 | 26.8 | 215.1 (mean) | yes |
| key1280-k5-predict | onnxruntime | Apple M3 Pro [AC] | ORT 1.31.0 | 0.2 | 0.2 | 17.9 | 90.0 | 93.3 | 55.8 (mean) | yes |

#### w6-tracker-tuning ([full report](reports/w6-tracker-tuning/results.md))

Selected tracker thresholds (MOT sequences unseen by the detector, not test-dev):

- visdrone-yolo26n-640: buffer=30, high=0.5, low=0.1, match=0.9, new=0.5 (HOTA 30.6 on 2654 tuning frames)
- visdrone-yolo26n-1280: buffer=30, high=0.5, low=0.05, match=0.9, new=0.6 (HOTA 39.6 on 2654 tuning frames)

#### w8-postprocess ([full report](reports/w8-postprocess/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| n640-trt-fp16-gpu-nms | visdrone | 640 | 14.1 | 25.5 | 6.3 | 21.3 | 33.8 | 1610 | `20261101-180710-w8-postprocess-n640-trt-fp16-gpu-nms-bb803d` |
| n640-trt-fp16-host-nms | visdrone | 640 | 14.1 | 25.5 | 6.3 | 21.3 | 33.8 | 1610 | `20261101-182315-w8-postprocess-n640-trt-fp16-host-nms-65a9a6` |
| n1280-trt-fp16-gpu-nms | visdrone | 1280 | 22.5 | 38.9 | 12.9 | 32.5 | 42.7 | 1610 | `20261101-182915-w8-postprocess-n1280-trt-fp16-gpu-nms-f288d3` |
| n1280-trt-fp16-host-nms | visdrone | 1280 | 22.5 | 38.9 | 12.9 | 32.5 | 42.7 | 1610 | `20261101-184346-w8-postprocess-n1280-trt-fp16-host-nms-78ca0c` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| n640-trt-fp16-gpu-nms | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 2.2 | 3.7 | 13.8 | 19.7 | 45.1 | 50.8 | yes |
| n640-trt-fp16-host-nms | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 2.2 | 3.7 | 4.6 | 10.6 | 18.2 | 94.6 | yes |
| n1280-trt-fp16-gpu-nms | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 6.5 | 6.7 | 17.7 | 31.1 | 68.7 | 32.2 | yes |
| n1280-trt-fp16-host-nms | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 6.6 | 6.7 | 6.2 | 19.8 | 32.8 | 50.5 | yes |

#### w8-tensorrt ([full report](reports/w8-tensorrt/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| n640-trt-fp16 | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261101-092549-w8-tensorrt-n640-trt-fp16-13c04e` |
| n640-trt-int8 | visdrone | 640 | 12.8 | 23.5 | 5.6 | 19.5 | 30.6 | 1610 | `20261101-094122-w8-tensorrt-n640-trt-int8-f94816` |
| n1280-trt-fp16 | visdrone | 1280 | 22.6 | 39.0 | 13.0 | 32.6 | 43.1 | 1610 | `20261101-100437-w8-tensorrt-n1280-trt-fp16-98e235` |
| n1280-trt-int8 | visdrone | 1280 | 20.7 | 36.7 | 12.2 | 30.0 | 35.9 | 1610 | `20261101-101956-w8-tensorrt-n1280-trt-int8-f9fc62` |
| n640-torch | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261101-104340-w8-tensorrt-n640-torch-e6f742` |
| n640-torch-fp16 | visdrone | 640 | 14.1 | 25.4 | 6.3 | 21.3 | 33.7 | 1610 | `20261101-105408-w8-tensorrt-n640-torch-fp16-e682fb` |
| n1280-torch | visdrone | 1280 | 22.6 | 39.0 | 13.0 | 32.6 | 43.1 | 1610 | `20261101-110435-w8-tensorrt-n1280-torch-1b3fb7` |
| n1280-torch-fp16 | visdrone | 1280 | 22.4 | 38.8 | 12.8 | 32.4 | 43.1 | 1610 | `20261101-111641-w8-tensorrt-n1280-torch-fp16-1d0922` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| n640-trt-fp16 | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 2.2 | 3.5 | 14.1 | 19.9 | 43.2 | 50.3 | yes |
| n640-trt-int8 | tensorrt int8 | Tesla T4 | TRT 10.16.1.11 | 2.2 | 3.2 | 12.8 | 18.2 | 44.8 | 54.9 | yes |
| n1280-trt-fp16 | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 6.6 | 6.2 | 16.3 | 29.5 | 65.4 | 33.9 | yes |
| n1280-trt-int8 | tensorrt int8 | Tesla T4 | TRT 10.16.1.11 | 6.7 | 5.7 | 14.7 | 27.1 | 60.6 | 36.9 | yes |
| n640-torch | torch | Tesla T4 | torch 2.14.1+cu126, TRT 10.16.1.11 | 2.2 | 8.4 | 13.2 | 24.4 | 48.9 | 41.0 | yes |
| n640-torch | onnxruntime | Intel(R) Xeon(R) CPU @ 2.00GHz | ORT 1.31.0, TRT 10.16.1.11 | 4.1 | 37.9 | 5.6 | 48.2 | 57.5 | 20.8 | no |
| n640-torch-fp16 | torch fp16 | Tesla T4 | torch 2.14.1+cu126, TRT 10.16.1.11 | 2.1 | 9.5 | 13.2 | 24.9 | 48.8 | 40.2 | yes |
| n1280-torch | torch | Tesla T4 | torch 2.14.1+cu126, TRT 10.16.1.11 | 6.7 | 12.1 | 16.4 | 35.4 | 71.3 | 28.3 | yes |
| n1280-torch | onnxruntime | Intel(R) Xeon(R) CPU @ 2.00GHz | ORT 1.31.0, TRT 10.16.1.11 | 13.5 | 168.1 | 7.3 | 189.9 | 319.0 | 5.3 | no |
| n1280-torch-fp16 | torch fp16 | Tesla T4 | torch 2.14.1+cu126, TRT 10.16.1.11 | 6.6 | 9.7 | 16.7 | 33.5 | 70.5 | 29.9 | yes |

#### w9-cpp ([full report](reports/w9-cpp/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| n640-trt-fp16-python | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261101-211148-w9-cpp-n640-trt-fp16-python-fd2254` |
| n640-trt-fp16-cpp | visdrone | 640 | 14.2 | 25.4 | 6.4 | 21.4 | 33.7 | 1610 | `20261101-212259-w9-cpp-n640-trt-fp16-cpp-0146f9` |
| n1280-trt-fp16-python | visdrone | 1280 | 22.6 | 39.0 | 13.0 | 32.6 | 43.2 | 1610 | `20261101-212655-w9-cpp-n1280-trt-fp16-python-7e79e3` |
| n1280-trt-fp16-cpp | visdrone | 1280 | 22.6 | 39.0 | 13.0 | 32.6 | 42.6 | 1610 | `20261101-213634-w9-cpp-n1280-trt-fp16-cpp-f0404d` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| n640-trt-fp16-python | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 2.2 | 3.7 | 4.2 | 10.1 | 17.1 | 98.6 | yes |
| n640-trt-fp16-cpp | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 2.9 | 2.1 | 0.3 | 5.3 | 6.3 | 187.4 | yes |
| n1280-trt-fp16-python | tensorrt fp16 | Tesla T4 | TRT 10.16.1.11 | 6.7 | 6.6 | 5.9 | 19.5 | 30.2 | 51.2 | yes |
| n1280-trt-fp16-cpp | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 8.2 | 4.9 | 0.8 | 14.1 | 16.5 | 70.8 | yes |

#### w9-cpp-preprocess ([full report](reports/w9-cpp-preprocess/results.md))

| Model | Class map | imgsz | mAP50-95 | mAP50 | AP_small | AP_medium | AP_large | Images | Run |
|---|---|---|---|---|---|---|---|---|---|
| n640-cpp-host-pre | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261101-222601-w9-cpp-preprocess-n640-cpp-host-pre-608d91` |
| n640-cpp-gpu-pre | visdrone | 640 | 14.2 | 25.5 | 6.4 | 21.3 | 33.7 | 1610 | `20261101-223514-w9-cpp-preprocess-n640-cpp-gpu-pre-b3166f` |
| n1280-cpp-host-pre | visdrone | 1280 | 22.6 | 39.0 | 13.0 | 32.6 | 42.6 | 1610 | `20261101-223904-w9-cpp-preprocess-n1280-cpp-host-pre-f61f90` |
| n1280-cpp-gpu-pre | visdrone | 1280 | 22.6 | 39.0 | 13.0 | 32.6 | 42.6 | 1610 | `20261101-224631-w9-cpp-preprocess-n1280-cpp-gpu-pre-444ba1` |

| Model | Backend | Device | Versions | Pre | Infer | Post | Total median | Total p95 | FPS (median) | ≥ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| n640-cpp-host-pre | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 2.5 | 1.8 | 0.2 | 4.7 | 5.6 | 213.1 | yes |
| n640-cpp-gpu-pre | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 0.8 | 1.7 | 0.2 | 2.7 | 3.5 | 366.6 | yes |
| n1280-cpp-host-pre | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 7.4 | 4.4 | 0.8 | 12.6 | 14.6 | 79.1 | yes |
| n1280-cpp-gpu-pre | cpp fp16 | Tesla T4 | GNU 13.3.0, TRT 10.16.1.11 | 0.8 | 4.6 | 0.8 | 6.3 | 7.1 | 159.5 | yes |

<!-- results:end -->


</details>

## Repository layout

```
configs/      project.yaml (budget), data/ (sources, class maps), train/, eval/, demo/
src/aerotrack/
  data/       download, per-dataset converters, ignore rule, class maps, visualisation
  inference.py  Detector (torch | onnxruntime | tensorrt | cpp): one pipeline for accuracy and latency
  eval/       detection (COCO), latency, tracking (TrackEval), harnesses, reports
  track/      Kalman filter (from scratch), ByteTrack, camera motion, TrackingPipeline (keyframe mode)
  train.py    Ultralytics training with masked ignored regions, as a tracked run
  remote/     Kaggle launcher (push, status, pull, data mirror)
  demo.py     export for the demo video
cpp/          C++ runtime: CUDA letterbox, TensorRT, NMS, ByteTrack (pybind11 module)
demo/         Remotion project rendering the demo video
reports/      generated reports, one per experiment
docs/         accuracy / latency figure, drawn from reports/
```

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/). Development happens on macOS Apple
Silicon (MPS) and Linux CUDA, from the same lockfile.

```bash
make setup        # locked environment
make data-min     # VisDrone-DET (~2 GB): enough for the two commands below
make smoke        # ~1 min: short training + evaluation on 100 images, local device
make baseline     # zero-shot COCO YOLO on VisDrone-DET val, accuracy + latency
make data         # everything: + VisDrone-MOT, UAVDT, visualisations, TrackEval checks
make test         # no dataset needed
make bench-host   # C++ letterbox and NMS on this machine's CPU, no dataset needed
make demo         # demo video: tracked export + Remotion render -> demo/out/ (needs Node)
```

Each week's evaluation runs on test-dev after its training runs are pulled, then
regenerates the README tables: `make w3-eval`, `w4-eval`, `w4-p2-eval`, `w5-sahi-eval`,
`w5-cp-eval`, `w6-track-eval`, `w6-track-tune`, `w6-track-tuned-eval`, `w6-keyframe-eval`,
`w11-transfer-eval`, `w11-degrade-eval`, `w12-camera-motion-tune`, `w12-camera-motion-eval`.

<details>
<summary><b>Training and GPU benchmarks on Kaggle or a CUDA box</b></summary>

Training runs on a remote NVIDIA GPU. Two ways, same tracked run at the end
(`runs/<id>/run.json`: config, commit, seed, device, environment, metrics, weights):

**Kaggle (free 2 × T4), driven from your machine.** Needs a Kaggle account with a
verified phone number and an API token under `~/.kaggle/` (`kaggle.json` or `access_token`).

```bash
uv run aerotrack kaggle push configs/train/visdrone_yolo26n_640.yaml \
    configs/train/visdrone_yolo26s_640.yaml --slug aerotrack-w3-ref   # one job per T4
uv run aerotrack kaggle status aerotrack-w3-ref
uv run aerotrack kaggle pull aerotrack-w3-ref                         # merge runs into runs/
```

A Kaggle GPU session stops at about 12 h; the kernel interrupts jobs at 11 h 15 and keeps
their checkpoints. `--resume <run id>` continues such a run in a new session from its
last epoch (same optimizer state and schedule), as a new run linked to the interrupted one:

```bash
uv run aerotrack kaggle push configs/train/visdrone_yolo26n_p2_960.yaml \
    --slug aerotrack-w4-p2-resume --resume 20261027-222023-visdrone-yolo26n-p2-960-93f3b8
```

The kernel carries the committed code (uncommitted changes are refused), installs the
same locked environment, downloads and converts the data, and trains. For live W&B
logging, add a `WANDB_API_KEY` secret to the kernel once in Kaggle's editor; otherwise
the runs come back offline and `wandb sync` uploads them.

**TensorRT and the C++ runtime (weeks 8-10) run on Kaggle only** (never on the Mac): the
kernel installs the TensorRT headers matching the wheel and builds `cpp/` before the data.

```bash
uv run aerotrack kaggle push configs/eval/w8_tensorrt.yaml --slug aerotrack-w8-trt
uv run aerotrack kaggle push configs/eval/w8_postprocess.yaml --slug aerotrack-w8-post
uv run aerotrack kaggle push configs/eval/w9_cpp.yaml --slug aerotrack-w9-cpp
uv run aerotrack kaggle push configs/eval/w9_cpp_preprocess.yaml --slug aerotrack-w9-cpp-pre
uv run aerotrack kaggle push configs/eval/w10_cpp_tracking.yaml --slug aerotrack-w10-cpp-track
uv run aerotrack kaggle pull <slug>   # then `uv run aerotrack readme-table`
uv run aerotrack build-cpp            # locally: host stages + ByteTrack only, for the tests
```

Kaggle jobs download only the splits they need (`aerotrack data download <dataset>
--split <split>`). When Google Drive refuses an archive ("Quota exceeded"),
`uv run aerotrack kaggle mirror visdrone_mot --split test-dev` uploads a private mirror
rebuilt from `data/raw/`, which kernels accept only if its content matches the digest
pinned in `configs/data/<dataset>.yaml` (DECISIONS.md).

**Any CUDA box with Docker** (or `--no-docker` on the host):

```bash
export WANDB_API_KEY=...        # optional: without it, W&B runs stay offline
scripts/remote_train.sh configs/train/visdrone_yolo26s_640.yaml
```

</details>

## Data

| Dataset | Use | Format produced |
|---|---|---|
| VisDrone2019-DET | detection training / evaluation | YOLO labels + ground-truth JSON, ignored regions kept apart |
| VisDrone2019-MOT | tracking evaluation | TrackEval MOTChallenge, one benchmark per evaluated class |
| UAVDT-Benchmark-M | transfer and robustness (vehicles) | both of the above, plus per-sequence attributes |

Ignored regions are masked during training and removed at evaluation with each dataset's
official rule. Class mappings, including the classes excluded from the COCO baseline,
are explicit in `configs/data/class_maps.yaml`.

## Licences

- **Code:** AGPL-3.0, because the project depends on Ultralytics (AGPL-3.0).
- **VisDrone:** for academic, non-commercial research. The official repository and site
  publish no formal licence file (checked October 2026); please cite Zhu et al.,
  *Detection and Tracking Meet Drones Challenge*, TPAMI 2021.
- **UAVDT:** "for research purpose only" (official site). Please cite Du et al.,
  *The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking*, ECCV 2018.

Dataset images and annotations are never committed to this repository; the demo video
shows VisDrone frames under the same academic, non-commercial terms.
