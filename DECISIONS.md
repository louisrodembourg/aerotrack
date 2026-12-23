# Decisions

One entry per non-trivial choice: what was chosen, what was rejected, why. Newest last.

## Tooling

**uv + universal lockfile, two platforms.** `tool.uv.environments` restricts resolution to
macOS arm64 and Linux x86_64. *Rejected:* conda (slow, no cross-platform lockfile), plain
pip + requirements (no lock across platforms). Jetson is out of the lock: JetPack ships
its own torch wheels; it will get its own environment at week 6 if it is chosen.

**torch from the cu126 index on Linux, PyPI on macOS.** PyPI's Linux wheels for torch 2.14
target CUDA 13, which needs an NVIDIA driver ≥ 580. Rented GPUs often run 550/570.
cu126 runs on any driver ≥ 525. *Rejected:* the default PyPI wheels (silent failure risk
on the remote box); cu128 (no torch 2.14.1 build published for it, checked on
download.pytorch.org).

**W&B for tracking, plus a local `runs/<id>/run.json`.** W&B mirrors remote runs without
copying files back. The local record is the source of truth for reports and the README,
so W&B being offline or down never loses a number. Without credentials, W&B runs offline
(`wandb sync` later). *Rejected:* MLflow (needs a reachable server or a manual `mlruns/`
sync from the remote machine).

**Ultralytics' own integrations disabled, settings repo-local.** `YOLO_CONFIG_DIR` points to
`.ultralytics/`, all logger integrations and analytics (`sync`) are off,
`YOLO_AUTOINSTALL=false`. Otherwise Ultralytics logs a second partial copy of each run,
and may `pip install` behind the lockfile's back.

**Docker for remote training, with a no-Docker fallback.** `scripts/remote_train.sh` builds
and runs `docker/Dockerfile.cuda` (base `nvidia/cuda:*-base`, since torch wheels bundle
CUDA/cuDNN). `--no-docker` runs the same steps on the host, for Kaggle where custom images
are impossible. The image has no `.git`: the commit is passed as a build arg and recorded
in each run. The base image comes from `nvcr.io` (NVIDIA's registry) rather than Docker
Hub: anonymous pulls, and no Docker Hub rate limit on shared GPU hosts.

## Data

**Own converters, not Ultralytics' `VisDrone.yaml` script.** That script *moves* the raw
images (`img.rename`) and drops ignored regions without masking them. It also sends
`others` (category 11) to class index 10, past the end of its 10-entry `names` (read in
ultralytics 8.4.187). Raw data must never be modified.

**VisDrone-DET from the Ultralytics GitHub mirror.** It is reliable, while the official
Google Drive links hit quota errors. Integrity: sha256 pinned in
`configs/data/visdrone_det.yaml`, and image counts checked against the VisDrone README
(6471 / 548 / 1610). *Not verified:* byte-equality with the Drive archives.

**Raw data read-only, processed images are symlinks.** Extracted files are `chmod a-w`.
`processed/*/images/` links to raw, so nothing is duplicated. Ultralytics does not resolve
symlinks when deriving label paths (checked in `data/base.py`). Our own code must not
resolve them either: one `.resolve()` in the subset writer sent Ultralytics looking for
labels in `data/raw/`, and it now uses `.absolute()`.

**Ignored regions: the official rule of each dataset, applied to both sides.**
- VisDrone (`dropObjects.m` in the MOT toolkit): a box is dropped when ≥ 50 % of its area
  lies in the *union* of category-0 and category-11 regions.
- UAVDT (`CalculateDetectionPR_*.m`): only detections strictly inside an ignore box are
  dropped.

The threshold is stored in the converted ground truth (`SplitGT.drop_coverage`).
*Rejected:* COCO `iscrowd` regions. They test overlap box by box (IoF), so a detection
straddling two adjacent ignore boxes survives, and VisDrone tiles crowds exactly that way.

**Ignored regions at training: masked on the fly.** `MaskedYOLODataset.load_image` paints
ignored pixels with the letterbox grey (114) before augmentation, keeping pixels inside
labeled boxes. *Rejected:* writing masked copies (double JPEG compression, 2 GB
duplicated); dropping the regions as Ultralytics does (ignored objects become
"background" negatives).

**Rows with score 0 on a real class → ignore region.** The README says they are "ignored in
evaluation". Measured: none exist in VisDrone-DET (all score-0 rows are category 0), so
this changes nothing today. The rule is in place for test-challenge-like files.

**Excluded classes (e.g. `van` for the COCO baseline) become ignore regions at
evaluation.** A COCO model calling a van a car is then neither rewarded nor penalised.
*Rejected:* dropping their ground truth only, which would count every such detection as a
false positive and bias the baseline against COCO models.

**COCO-baseline class map.** pedestrian + people → person, bicycle, car, truck, bus,
motor → motorcycle. Excluded: van (no COCO class, inconsistently car or truck in COCO),
tricycle, awning-tricycle. Mapping by class *name*, recorded in every report.

**TrackEval: one MOTChallenge benchmark per class.** `MotChallenge2DBox` only evaluates
`pedestrian` and rejects other class ids in tracker files (checked in its source), so
each class is written with class id 1 in its own folder. *Rejected:* the `Kitti2DBox` or
`BDD100K` loaders, which would need a format conversion of their own. The format is
validated by scoring the ground truth as a tracker: HOTA must be exactly 1.

**TrackEval numpy aliases restored at import.** Its last commit (12c8791) uses `np.int`,
`np.float` and `np.bool`, removed in numpy 1.24, in the MOTChallenge loader, HOTA and
Identity. These were aliases of builtins, so restoring them changes no behaviour.
*Rejected:* pinning numpy < 1.24 (incompatible with torch / Ultralytics), vendoring a
patched copy.

**VisDrone-MOT evaluated classes: pedestrian, car, van, truck, bus.** These are the
toolkit's five classes (README and `evaluateTrackA.m`). Other classes are kept out of the
benchmarks and counted in `stats.json`. Measured: 18 tracks on val and 229 on train change
class over their lifetime (e.g. car ↔ van). Each such track is split between two per-class
benchmarks. Ids cannot collide, since the benchmarks are separate, but the split costs
those tracks some IDF1 in a per-class evaluation. The count is reported in `stats.json`.

**UAVDT formats, read from the toolkit code (no README shipped).**
- `_gt_whole.txt` (category in column 9) is the DET ground truth.
- `_gt.txt` is the class-agnostic MOT ground truth. It drops objects marked out-of-view
  (column 7 ≠ 1 in gt_whole), so it is not row-identical to gt_whole (20 of 50 sequences
  differ). Classes are recovered by joining on (frame, id): 100 % of rows join.
- The class-agnostic `vehicle` benchmark is the official protocol; per-class benchmarks
  are ours.
- Deviation: the official MOT evaluation ignores ignore regions; we apply the UAVDT DET
  rule (fully inside) to both sides, which drops 614 of 340 906 test boxes.

**Sequence frame rate not written.** Neither dataset publishes it. `seqinfo.ini` omits
`frameRate` rather than inventing one; TrackEval only reads `seqLength`.

## Evaluation

**One `Detector` for accuracy and latency.** It runs preprocess → inference → postprocess,
with backends torch and onnxruntime, and TensorRT later behind the same interface.
*Rejected:* `model.val()` for accuracy plus a separate benchmark, which allows "accurate
with one preprocessing, fast with another".

**Fixed square letterbox (static batch-1 shape).** This is what an exported engine runs.
Ultralytics' `predict` pads to the minimum rectangle, so small mAP differences against
`yolo val` are expected. Agreement on detections is checked by a network test.

**COCO metrics with maxDets = 500, read from the precision array.** VisDrone images often
hold more than 100 objects, and the VisDrone protocol uses 500. `COCOeval.summarize()`
hard-codes the 100 column. Annotation ids start at 1, because pycocotools uses 0 as
"unmatched". COCO area ranges are kept for comparability; on VisDrone, "small" dominates.

**Latency: images pre-decoded, real images cycled, device sync after each stage.** Disk and
JPEG decoding are not part of the frame budget. NMS cost depends on the number of
candidates, so latency uses the deployment threshold (conf 0.25) while accuracy uses
0.001. End-to-end p95 is computed per iteration, not as a sum of per-stage p95.

**On MPS, postprocessing runs on the CPU.** Measured on M3 Pro: NMS / top-k on MPS costs
12–18 ms per image (overhead of many small kernels), against ~1.2 ms for copying the raw
output to the host and filtering there. The copy is billed to the postprocess stage. On
CUDA, NMS stays on the GPU.

**Tracking is not in the measured pipeline yet.** Until week 6, the reported FPS cover
pre + inference + post only, and every report says so.

## Baseline models

**YOLO26 as the reference family, YOLO11 as comparison, n and s for the baseline.**
- YOLO26 is NMS-free (`end2end: True` in `yolo26.yaml`) and has an official P2 config
  (`yolo26-p2.yaml`). The NMS stage of the budget is therefore an axis of analysis in
  itself; SAHI tile merging will still need NMS.
- YOLO11 keeps explicit NMS and has a more mature TensorRT INT8 track record.
- The n vs s choice is made in week 3, with the baseline numbers.

## Remote training (week 3)

**Kaggle, driven by the Kaggle CLI from the Mac.** Free, a fixed weekly GPU quota
(reported around 30 h by third-party sources; Kaggle's own pages could not be read
without a browser, so the figure is to be checked in the account), sessions of several
hours. The P100 is retired (`kaggle kernels push --help`, CLI 2.2.5): the free GPU is
2 × T4. *Rejected:* Colab (quota varies with demand, idle sessions are cut), paid
rentals (not needed until the measured throughput says so).

**The code travels inside the kernel script.** `push` embeds a base64 `git archive` of
HEAD (~75 KB) in the kernel. *Rejected:* a Kaggle dataset holding the code (one more
versioned object, and a race between dataset processing and the kernel start); cloning
from GitHub (needs a published repository or a token in Kaggle). Uncommitted changes are
refused, so the commit recorded in the run is exactly the code that ran.

**One job per T4, no DDP.** Ultralytics DDP re-imports the trainer class in a subprocess
from its module path (`generate_ddp_file`). Our trainer is built at run time to swap in
the masked dataset, and the tracked-run callbacks live in the parent process: both would
be lost. Two different runs in parallel (e.g. n and s) use the same session time instead.
The kernel samples GPU and CPU load every 30 s to show whether 2 jobs on Kaggle's vCPUs
are dataloader-bound.

**Kaggle CLI through `uvx`, pinned, not in the lockfile.** It only launches jobs from the
local machine; the training environment never needs it.

**Pulled runs are relocated, and the relocation is recorded.** Paths written on Kaggle
(`/kaggle/working/runs/...`) are rewritten to the local `runs/` and the run gets a
`relocated` field. Existing local runs are never overwritten.

## Evaluation protocol for fine-tuned models (week 3)

**Val selects, test-dev reports.** Ultralytics keeps `best.pt` by val fitness, so val
accuracy of a fine-tuned model is biased upwards. Reported numbers come from VisDrone-DET
test-dev (1610 images, labels public), which no choice ever looks at. The zero-shot
baseline is re-run on test-dev (`configs/eval/baseline_testdev.yaml`) so the comparison is
on the same images. *Rejected:* carving a held-out part out of train: its 6471 images share only 208
file-name prefixes, and a random split would put frames of one video on both sides.

The first field of a VisDrone-DET file name looks like a source-video id (the README does
not document it). Measured on those prefixes: test-dev shares none with train or val; val
shares 24 with train, covering 28 of its 548 images. Test-dev is therefore also the more
independent split.

**Fine-tuned vs zero-shot on identical classes.** A VisDrone fine-tune is also scored with
`visdrone_to_coco`: its predictions go through the same map as the ground truth
(pedestrian + people -> person, van dropped like the van ground truth). The gain from
fine-tuning is then measured on the classes the COCO model can name, next to the
10-class VisDrone score.

**Kaggle session measured (probe, 3 epochs, n and s in parallel, 2 workers each).**
Setup 2.3 min (uv sync 1.5, VisDrone-DET download + conversion 0.75). Training pass
~120 s/epoch for n and ~133 s for s; ~160 s/epoch with validation. The session is
CPU-bound: 4 vCPUs, load average 5.5, median GPU utilisation 31 % (n) and 70 % (s). The
100-epoch references therefore take ~4.5 h each, in parallel in one session.
*Not done:* `cache: ram` would remove JPEG decoding from the CPU budget, but Ultralytics
warns it breaks deterministic training (`data/base.py`), and runs already fit in one
session. To revisit if the week 4 sweeps are throughput-limited.

## Latency on the Mac (week 3)

**A throttled Mac is refused, and the power state is recorded.** The first week 3
evaluation ran overnight: the Mac slept and woke 217 times (`pmset -g log`), on battery
with Low Power Mode on. Its latency rows were wrong (YOLO26s faster than YOLO26n on
ONNX Runtime) and were discarded; accuracy does not depend on timing and was kept.
Measured in that state the next morning: YOLO26n zero-shot on MPS, 20.5 ms median
against 7.7 ms in the `baseline` report. Since then:
- every latency record carries `macos_power` (source, Low Power Mode), shown next to the
  device in reports, like the Jetson power mode;
- `aerotrack evaluate` refuses to time a Mac on battery or in Low Power Mode, before the
  accuracy pass, unless `latency.allow_throttled=true` (to measure that state on purpose);
- `make` wraps evaluations in `caffeinate -i`.

The baseline's power state was not recorded, so all Mac latency is re-measured in one
session under these rules. *Rejected:* detecting throttling from the timings themselves
(no reference to compare against on a new model).

**The ONNX export cache is keyed by the checkpoint's content.** It was keyed by file name,
and every fine-tune is `best.pt`: the first week 3 latency table timed, on ONNX Runtime,
the export of the 3-epoch YOLO26n probe for both 100-epoch references (YOLO26s showed
21.5 ms against 62.2 ms for the same architecture zero-shot, which exposed it). The key is
now `<stem>_<sha256[:12]>_<imgsz>_md<max_det>`. Release checkpoints were never affected
(unique names), so `baseline` stands; `w3-reference` was re-measured.

## Resolution sweep (week 4)

**YOLO26n at 640 / 960 / 1280, 100 epochs each, nominal batch 64.** Probe on Kaggle T4
(3 epochs, both jobs in parallel): 960 at batch 16 peaks at 12.2 GB, ~240 s/epoch with
validation (~7 h); 1280 at batch 8 peaks at 14.2 GB of 16, ~310-370 s/epoch (~9-10 h).
Batch differs between resolutions to fit memory; gradient accumulation keeps the
optimizer's nominal batch at 64 (`nbs`), so the schedule is the same. *Rejected:*
fewer epochs at high resolution (would confound resolution with training length).

**Session deadline in the kernel.** Kaggle's GPU session limit is reported as 12 h
(secondary sources; Kaggle's own page needs a browser), and it is unknown whether a
killed session keeps its output. The kernel interrupts jobs still running at 11 h 15
(SIGINT, which `uv run` forwards; checked). Ultralytics does not catch it, so the run is
recorded as `failed` with its checkpoints intact, never as a finished 100-epoch run.

**Measured.** Both runs finished 100 epochs without hitting the deadline: 960 in 7.8 h,
1280 in 11.1 h (9 minutes under the 11 h 15 cut-off, so 1280 is the largest YOLO26n
resolution one T4 session can train at this schedule). On test-dev, mAP50-95 goes
14.2 → 19.0 → 22.5 and AP_small 6.4 → 10.2 → 12.9 (`reports/w4-resolution/`). CPU
inference time scales with pixel count (×2.2 at 960, ×4.2 at 1280), so on the Mac only
640 holds 25 FPS on ONNX Runtime CPU; on MPS all three do, 1280 with little margin
(p95 25.2 ms, before tracking).

## P2 head (week 4)

**Ultralytics' `yolo26n-p2.yaml`, initialised from `yolo26n.pt`.** It adds a stride-4
detection level fed by the backbone's P2 features: VisDrone's median object is a few tens
of pixels, below what stride 8 resolves well, and resolution alone doubled AP_small. It
costs 9.6 GFLOPs against 6.2 for YOLO26n at 640 (Ultralytics `info()`, unfused). `model.load()` transfers the
tensors whose name and shape match (360 of 902: the backbone and part of the neck; the
head's layer indices shift, so the rest starts random). *Rejected:* `yolov8-p2.yaml`
(a different backbone, so the comparison would not isolate the head); training from
scratch (would confound the head with pre-training).

**Trained at 640 and 960, same schedule as the resolution sweep**, so each P2 run has a
plain counterpart at the same resolution. 960 runs at batch 8 (the P2 maps are 4x the P3
maps), nominal batch 64 as before. 1280 is left out: the plain model already needed 11.1 h
of the 11.25 h session there.

**P2 at 960 outgrew the session; resumed, not shortened.** The probe measured 5.7 min of
training per epoch (~13-14 h with validation); the full run was interrupted at the
deadline after 93 of 100 epochs (val mAP50-95 27.2). `aerotrack kaggle push --resume
<run id>` uploads that run's last.pt / best.pt as a private Kaggle dataset; a new session
continues from epoch 94 with the checkpoint's optimizer state, LR schedule and best
fitness (Ultralytics resume; only `data`, `save_dir`, `device` and `workers` are allowed to
change). The continuation is a new tracked run whose `resumed_from` names the interrupted
one, which stays untouched. Not bit-identical to an uninterrupted run (dataloader RNG
restarts), which is negligible over 7 cosine-tail epochs. *Rejected:* retraining 960 with
fewer epochs (a different schedule from the plain 960 run, so the comparison would no
longer isolate the head).

**Measured (`reports/w4-p2/`, test-dev).** P2 adds 1.2 mAP50-95 at both resolutions
(640: 14.2 → 15.4; 960: 19.0 → 20.2) and ~1 point of AP_small, for +15 % (640) to +41 %
(960) latency on MPS and +40-45 % on ONNX Runtime CPU. Raising resolution buys more per
millisecond: on MPS, plain 1280 (22.5 mAP, 22.0 ms in `reports/w4-resolution/`) beats P2
at 960 (20.2 mAP, 19.0 ms). P2 earns its place only where resolution cannot grow: under
the 25 FPS budget on CPU, P2 at 640 (15.4 mAP, 33 FPS) is the most accurate model
measured.

## Tiled inference, SAHI-style (week 5)

**Implemented in `inference.Detector`, not with the `sahi` package.** The package runs
its own prediction loop around the model, so its accuracy and its latency would come from
a different pipeline than every other row (one-pipeline rule), and it would have no ONNX /
TensorRT path. Here a frame is cut into a fixed rows x cols grid of crops overlapping by
20 % of a tile, plus the whole frame, each letterboxed to the model's input and run as one
batch (static batch 5 for 2x2+full in ONNX). *Rejected:* fixed-size tiles as in SAHI
(the number of tiles, hence the latency, would depend on each frame's resolution; a
deployed camera has one resolution, a fixed grid gives a fixed cost); running tiles one
by one (same detections, five calls per frame instead of one batched call; not measured).

**Merge: class-wise greedy suppression on intersection over the smaller box (IOS > 0.5).**
An object cut by a tile edge leaves a truncated box that lies inside the full one: their
IoU can be 0.5 or less, so plain NMS keeps both, while IOS is ~1. The whole-frame pass
supplies the uncut box for objects larger than a tile. *Rejected:* SAHI's box merging
(NMM, averaging coordinates): it changes box geometry the model never predicted, and
greedy suppression already removes the duplicates. Checked on a test-dev frame: torch CPU,
torch MPS and ONNX Runtime return the same 84 detections.

**Measured (`reports/w5-sahi/`, test-dev, one session).** Tiling the 640 model (2x2+full)
lifts mAP50-95 from 14.2 to 18.1 and AP_small from 6.4 to 10.5, at 27.9 ms on MPS against
8.3 ms; with P2 it reaches 19.3 but misses 25 FPS (40.3 ms). Training at 1280 instead gives
22.5 mAP in one pass for 23.5 ms on MPS, and is as fast as tiling on CPU (91.9 vs 94.3
ms): on this data, when retraining at a higher resolution is possible, it dominates
slicing. Tiling also costs large objects (AP_large 33.7 → 31.8), which the merge keeps
from the whole-frame pass only. It remains the option for a model that cannot be
retrained, and is not pursued further as a training-free lever here.

## Tracking (week 6)

**ByteTrack and its Kalman filter written in `aerotrack.track`, checked against
Ultralytics' BYTETracker.** The filter is coded from the equations (constant velocity over
centre, aspect ratio and height; noise proportional to box height, the SORT / DeepSORT /
ByteTrack constants). The association follows Ultralytics 8.4.187 step for step (score-
fused first stage, IoU-only low-score stage at 0.5, unconfirmed tracks at 0.7, 0.85-IoU
duplicate removal), so the two can be compared: on five synthetic scenes with misses,
weak detections, class flips and clutter, both return the same tracks, Kalman boxes and
classes at every frame, ids equal up to a fixed renaming (the reference numbers tracks
born in the same frame in `frozenset` iteration order). *Rejected:* using Ultralytics'
tracker (the from-scratch filter is a project goal, and its tracker sits behind its own
`predict`, outside our timed pipeline); `lap.lapjv` for the assignment, Ultralytics'
default (an extra compiled dependency; scipy's Hungarian solver then a cost threshold is
Ultralytics' own fallback, and what the comparison uses).

**Association is class-agnostic**, as in the reference: a track survives a car/van flip
of its detections and reports its latest class, so it is scored in the class benchmark
of each frame's class. *Rejected:* per-class trackers (a flip would end the track and
start a new id, an ID switch caused by the classifier, not the tracker).

**Tracking is reported on VisDrone-MOT test-dev, not val.** VisDrone-DET still images are
extracted from the same source videos: MOT val sequences 0000137, 0000182, 0000305 and
0000339 have 6 to 18 frames in DET train each, 0000086 and 0000117 have frames in DET val;
only 0000268 is unseen (file-name prefixes, checked October 2026). Val therefore serves to
tune the tracker; test-dev (official link, added to `configs/data/visdrone_mot.yaml`)
reports. Test-dev is not clean either: 5 of its 17 sequences come from videos with frames
in DET train (0000201, 0000297 twice) or DET val (0000249 twice). The headline scores use
the 12 others, found by `eval.tracking.seen_by_detector` from the file names rather than a
hand-made list; scores over all 17 are reported alongside, for comparison with published
results. *Rejected:* reporting all 17 only (inflated by memorised scenes); retraining the
detector without those videos (the detection results of weeks 3-5 would no longer apply
to the tracked model). A first pass on val (n at 640, not published) measured ByteTrack at 2.2 ms per
frame on the M3 Pro CPU.

**End-to-end latency includes the tracker.** Frames of one sequence are decoded
beforehand and run in order through detector + tracker update; the tracker restarts when
the frame list wraps so it never sees a jump in time.

**Measured (`reports/w6-bytetrack/`, MOT test-dev, 12 unseen sequences).** Tracking
quality follows detection quality: HOTA 36.5 (n 640), 37.4 (P2 640), 41.7 (960), 42.1
(1280), the same order as test-dev mAP. The tracker costs 1.3-1.6 ms per frame, so the
end-to-end budget is decided by the detector: on MPS all four hold 25 FPS, on CPU only the
640 models. Over all 17 sequences, 1280 scores 43.5 against 42.1 on the unseen ones, the
direction expected from the leaked videos. MOTA is near zero or negative (-9.8 to 8.4):
with the reference thresholds (new tracks from score 0.25) false positives outweigh the
matches MOTA credits; HOTA and IDF1 are less sensitive to them. These thresholds are
Ultralytics' defaults, not tuned for VisDrone; tuning them on MOT val is the next step,
and the test-dev numbers above stay as the untuned reference.

**Tracker thresholds tuned on the unseen MOT sequences, not on test-dev
(`reports/w6-tracker-tuning/`).** Only 4 sequences outside test-dev come from videos the
detectors never saw (MOT train 0000020, 0000138, 0000278; MOT val 0000268; 2654 frames):
they are the tuning set, gathered into one TrackEval benchmark. Detections are computed
once per model and replayed through a 32-point grid (high 0.25-0.6, new = high or
high + 0.1, low 0.05 / 0.1, match 0.8 / 0.9), selected on mean HOTA. Both deployment
candidates land on high 0.5 and match 0.9 (n 640: new 0.5, low 0.1; n 1280: new 0.6,
low 0.05, within 0.1 HOTA of low 0.1). *Rejected:* tuning on all of MOT val (6 of its 7
videos are known to the detector, whose over-confident scores would bias the thresholds);
a finer grid (4 sequences; neighbouring points already differ by tenths of a point).

**Measured once on test-dev with those thresholds (`reports/w6-bytetrack-tuned/`, 12
unseen sequences).** HOTA 36.5 → 39.2 (n 640) and 42.1 → 46.8 (n 1280), IDF1 40.9 → 46.0
and 48.2 → 57.2, ID switches divided by 3. Raising the threshold for starting and
first-matching tracks removes most tracks built on doubtful detections. MOTA rises
(-5.6 → 8.5, 7.6 → 29.5) but stays low for n 640: its false positives at score ≥ 0.5 are
still many on test-dev, where MOTA counts each one. Latency is unchanged (tracker 1.0-1.3
ms per frame).

## Hybrid keyframe mode (week 6)

**`track.pipeline.TrackingPipeline`: the key detector on one frame in K; between, a light
detector, or nothing and the tracker only predicts.** In predict-only frames ByteTrack
advances every track by its Kalman prediction and reports it there, without changing any
track's state (`ByteTrack.predict_only`); the frame still counts towards the lost-track
buffer. Tracks born on a keyframe are confirmed or dropped at the next keyframe, K frames
later. The same pipeline object serves accuracy, latency and threshold tuning.
*Rejected:* propagating boxes by optical flow between keyframes (another model to run and
time; the Kalman prediction is free, and was measured first).

**Budget on throughput (mean frame time) for keyframe pipelines.** Their frames cost
unevenly (a keyframe is the full key detector), so the median says nothing (with K=3 most
frames cost 0.2 ms). Mean, p95 and max are all reported. Meeting the budget on the mean
needs the keyframe's extra time to be absorbed, by an output delay of about one keyframe
time or by running the key detector asynchronously; frame by frame, a CPU keyframe (~90 ms)
still exceeds a 40 ms frame interval.

**Measured (`reports/w6-keyframe/`, MOT test-dev, 12 unseen sequences).** Key detector n
at 1280, tracker thresholds tuned for it.
- With keyframes close together, predict-only between them beats running the 640 model
  there (K=2: HOTA 44.7 vs 42.8) and costs nothing: the 640 detections, scored and
  localised differently, perturb tracks the 1280 keyframes keep cleaner. Far apart, the
  Kalman prediction drifts and the 640 detections help (K=5: 39.7 vs 40.7). (The
  1280-tuned thresholds are used for both; the 640 detections might do better with their
  own.)
- On CPU (ONNX Runtime), where n at 1280 runs at 11 FPS: K=3 predict-only reaches HOTA
  42.7 at 32.6 FPS mean, above n at 640 every frame (39.2 at 43.8 FPS); K=5 reaches 39.7
  at 55.8 FPS. Keyframes trade per-frame latency for accuracy within the throughput budget.
- On MPS, n at 1280 every frame already holds the budget (45 FPS) with the best HOTA
  (46.8): the hybrid mode is not needed there.

## Copy-paste of rare small objects (week 5)

**Own implementation (`aerotrack.data.copy_paste`), in the masked training dataset.**
Ultralytics' `copy_paste` only copies segmentation masks and returns box-only labels
unchanged (`augment.py`, `CopyPaste.__call__`), so it does nothing on VisDrone. A bank of
objects of the rare classes, 6-96 px on their longer side, is cropped once from the
training images when the training dataset is built (never the validation one); half the
training images then receive 1-8 of them, scaled like the receiving image, on background
that no labelled box, pasted object or ignored region occupies. Classes are drawn
uniformly before instances, so awning-tricycle is not drowned by truck. Pasting happens on
a copy of the image: Ultralytics buffers recent images for mosaic, and pasting in place
would accumulate objects across reads.

**Rare = under 5 % of training instances**, computed from the labels: bicycle (3.1 %),
truck (3.8 %), tricycle (1.4 %), awning-tricycle (0.9 %), bus (1.7 %); three of them are
among the four weakest classes on test-dev. *Rejected:* choosing classes by test-dev AP
(selection on the test set).

**Rectangular crops, random free position, no blending.** Box labels give no outline, so a
crop carries a little of its source background, and a position can be implausible (a bus
on a roof). *Rejected:* blending (Poisson or Gaussian edges: extra cost in a dataloader
that is already the bottleneck, for an effect not measured here); context-aware placement
(needs a road / roof segmentation the dataset does not have).

**Trained at 640 and 1280**, the CPU and GPU deployment candidates, same schedule as their
plain counterparts.

**Measured (`reports/w5-copy-paste/`, test-dev): no gain.** mAP50-95 14.2 → 14.1 at 640
and 22.5 → 22.3 at 1280. On the five pasted classes the changes go both ways and stay
within about a point (tricycle +0.5 / +0.7, awning-tricycle 0.0 / -1.3, bicycle -0.2 /
-0.1, truck -0.8 / +0.8, bus -0.3 / -0.2); with one seed per model, differences of this
size are not distinguishable from run-to-run variation, which was not measured. The bank
was large (30,809 objects), so the lack of effect is not for want of material. Likely
reasons, untested: the rare classes are rare as images of a scene type (tricycles in
markets, buses on main roads) more than as instances, and random placement puts them out
of context; mosaic already raises the number of objects per sample. The reference detector
stays the plain one. *Not pursued:* context-aware placement and several seeds, worth less
here than the deployment work of weeks 8-10.

## Hardware for weeks 8-10 (end of week 6)

**TensorRT is developed and measured on Kaggle's NVIDIA T4 first; a Jetson Orin Nano Super
is the embedded target if one is bought, which is still open.** What weeks 4-6 measured:
on a GPU, n at 1280 on every frame is the best pipeline within the budget; on a CPU, only
the 640 model (or the keyframe mode) is. The T4 (Turing, INT8 tensor cores) is free within
the weekly quota and runs the whole FP16 / INT8 PTQ / QAT method; benchmarks take minutes.
The Jetson would give the embedded figure (power modes, power draw, shared memory) through
the same `Detector`, at about USD 399 in October 2026 (USD 249 at launch, out of stock on
NVIDIA's US store). *Rejected:* renting a cloud L4 (about USD 0.4-0.6 per hour; no more
embedded than the free T4 for this purpose). Without a Jetson, results are stated as
"TensorRT on an NVIDIA T4", never as embedded.

## Detection head: one-to-many + NMS on every backend (week 8)

**Checked when the first TensorRT engine came out as (1, 14, 8400).** YOLO26 carries an
NMS-free (one-to-one) head and a one-to-many head. In Ultralytics 8.4.187 both
`AutoBackend` on our checkpoints (`end2end` False: output (1, 4 + classes, 8400), measured)
and every export with the default `nms=None` (`exporter.py`: `model.end2end =
self.args.nms is False ...`) run the one-to-many head; our postprocess then applies NMS.
Torch, ONNX Runtime and TensorRT have therefore always run the same head, and every
published accuracy and latency compares like with like; a test now checks that torch and
ONNX Runtime agree. *Not done (yet):* switching to the NMS-free head (`end2end=True` /
`nms=False`), which would drop NMS from the postprocess; it changes the network output,
so it would be a new, separately measured variant, not a fix.

## TensorRT on the T4 (week 8)

**Measured (`reports/w8-tensorrt/`, Kaggle Tesla T4, TensorRT 10.16.1.11, test-dev).**
- Accuracy: TensorRT FP16 equals torch FP32 (mAP50-95 14.2 at 640, 22.6 at 1280). INT8
  post-training quantisation, calibrated on the 548 val images, costs 1.4 (640) and 1.9
  (1280) points; at 1280 large objects lose most (AP_large 43.1 → 35.9). Torch FP16 changes
  accuracy by 0.1-0.2 and inference time not at all.
- Inference: 8.4 → 3.5 ms (FP16) → 3.2 ms (INT8) at 640, 12.1 → 6.2 → 5.7 ms at 1280: TensorRT
  FP16 runs the network 2.0-2.4x faster than torch; INT8 adds only 8-9 % on top, at batch 1
  on this small model, for its accuracy cost. FP16 is the TensorRT setting to keep.
- End to end the gain shrinks (640: 24.4 → 19.9 ms, 1280: 35.4 → 29.5 ms) because
  postprocessing (NMS, rescaling, copy to host) takes 13-16 ms on CUDA, more than inference.
  The same pattern was measured on MPS (NMS on the device 12-18 ms, ~1.2 ms after copying
  the raw output to the host), where the Detector already copies first; on CUDA it does not
  yet. Copying first on CUDA too is the next measurement, not yet a result.
- Spread: p95 is about twice the median (std 10-15 ms) on every GPU row, against 1-2 ms on
  the Mac: a shared cloud VM. Medians are reported; p95 on this machine is not a property of
  the model.
- The session's CPU (Intel Xeon 2.00 GHz) with ONNX Runtime: 48.2 ms at 640, 189.9 ms at
  1280, far slower than the M3 Pro's CPU (21.9 / 87.7 ms).

**NMS on the host on CUDA too (`reports/w8-postprocess/`, T4, TensorRT FP16, one session).**
Copying the raw output to the host before NMS takes postprocessing from 13.8 to 4.6 ms at
640 and from 17.7 to 6.2 ms at 1280, with identical detections; end to end 19.7 → 10.6 ms
(51 → 95 FPS) and 31.1 → 19.8 ms (32 → 51 FPS), and p95 drops by more than half (45 → 18
ms, 69 → 33 ms). It is the Detector's default on any GPU from this commit; `host_nms:
false` reproduces the earlier CUDA rows (`reports/w8-tensorrt/`), which keep NMS on the
device. Note: two builds of the same engine scored 14.2 and 14.1 at 640 (TensorRT picks
kernels per build); within one session the two settings score identically.

## C++ runtime (week 9)

**What runs in C++ (`cpp/`, Python module `aerotrack_cpp`).** The whole frame pipeline
behind `Detector(backend="cpp")`: letterbox on the host, upload of the 8-bit image, BGR→RGB
/ HWC→CHW / ÷255 in a CUDA kernel, TensorRT `enqueueV3`, download of the raw head output,
NMS and rescaling on the host. Same three stages, same boundaries and same per-stage sync
as the Python Detector with `host_nms` (the defaults), so their timings compare stage by
stage. The engine is the one `export_engine` builds for the `tensorrt` backend (same cache
key, Ultralytics' JSON header skipped). Rejected: a standalone C++ benchmark binary, which
would need its own accuracy path and break the one-pipeline rule; pybind11 adds a few
microseconds per stage call, against milliseconds per stage.

**Build on Kaggle (probe of the image, Ubuntu 24.04, g++ 13.3, CMake 3.31, CUDA 12.8).**
The `tensorrt-cu12-libs` wheel ships `libnvinfer.so.10` but no headers, and the image has
no TensorRT install. NVIDIA's apt repository (preconfigured on Kaggle) has
`libnvinfer-headers-dev` at every release, including the wheel's 10.16.1.11: the kernel
installs the headers at the wheel's exact version and links the wheel's library, the one
that built the engines. Rejected: apt's full `libnvinfer-dev` (default candidate 11.4, a
second TensorRT that cannot load 10.x engines); headers from the TensorRT OSS repository
(tagged 10.16.0, not 10.16.1). The CUDA runtime is linked statically: the process also
loads torch's own `libcudart` (cu126).

**Resize.** OpenCV is not installed for C++ on Kaggle, and is not needed: the letterbox is
~100 lines. It reproduces Ultralytics' LetterBox geometry exactly, and cv2's bilinear resize
as `INTER_LINEAR_EXACT` (11-bit fixed-point weights). Bit-matching `INTER_LINEAR`, which
LetterBox uses, is not possible portably: its rounding depends on the build. On the M3 Pro
(OpenCV 5.0) it differs from `INTER_LINEAR_EXACT` by 1 on ~20 % of values, and from an
emulation of OpenCV's generic SIMD path by 1 on ~25 %. The C++ letterbox is within 1 of
LetterBox everywhere (`tests/test_cpp.py`). Its effect on accuracy is measured on test-dev,
not assumed.

**NMS.** Ultralytics' `non_max_suppression` (best class per anchor, `conf` filter, at most
30000 candidates, class offset 7680 for class-aware NMS) followed by torchvision's NMS
(descending score order, IoU > threshold suppresses, float arithmetic), then `scale_boxes`
and clipping. Same detections as the Python postprocess up to the order of equal scores,
which torch's unstable `argsort` leaves arbitrary (`tests/test_cpp.py`).

**Measured (`reports/w9-cpp/`, Kaggle T4, TensorRT 10.16.1.11 linked from C++, g++ 13.3,
one session, same engines as the Python rows).** Accuracy unchanged: mAP50-95 14.2 / 22.6
for both runtimes, per-class AP within 0.1, AP_large at 1280 42.6 vs 43.2 (the ±1 pixels of
the letterbox). Median end to end 10.1 → 5.3 ms at 640, 19.5 → 14.1 ms at 1280; p95 17.1 →
6.3 and 30.2 → 16.5 ms. Per stage: inference 3.7 → 2.1 and 6.6 → 4.9 ms on the same engine
(AutoBackend's per-call Python and torch work), postprocess 4.2 → 0.3 and 5.9 → 0.8 ms
(Ultralytics' NMS in torch vs a plain loop), preprocess 2.2 → 2.9 and 6.7 → 8.2 ms: slower,
because the letterbox is single-threaded scalar code against OpenCV's SIMD and threads.
That is now the largest stage at 1280 and the next target (resize on the GPU from the
uploaded original frame, or threads), not yet a result.

**Preprocessing on the GPU (`reports/w9-cpp-preprocess/`, T4, one session).** With
`gpu_preprocess` the original 8-bit frame is uploaded (3.1 MB for a VisDrone frame,
against 4.9 MB letterboxed at 1280) and one CUDA kernel resizes, pads and converts it. The
resize taps come from the same `resize_taps` as the host letterbox and the arithmetic is the
same integers, so the network input is the same: test-dev mAP50-95 and every per-class AP
are identical in both modes. Preprocessing 2.5 → 0.8 ms (640) and 7.4 → 0.8 ms (1280); end
to end 4.7 → 2.7 ms and 12.6 → 6.3 ms, p95 5.6 → 3.5 and 14.6 → 7.1 ms. Default on for the
cpp backend from this commit; `gpu_preprocess: false` reproduces `reports/w9-cpp/`. The host
mode measured 4.7 / 12.6 ms here and 5.3 / 14.1 ms in `reports/w9-cpp/`: session-to-session
spread on a shared VM, which is why each comparison runs both settings in one session.
Rejected: threading or vectorising the host letterbox, which would still upload a
letterboxed frame larger than the original at 1280.

## Private data mirror for Kaggle (week 10)

**Why.** From Kaggle, Google Drive refused both VisDrone-MOT archives an evaluation needed
("Quota exceeded": Drive caps downloads per file per day, and these files are popular).
Data downloads now fetch only the splits a job needs (`--split`; a tracking job needs
test-dev, 2.2 GB, not the 11 GB of all three), which helps but did not suffice.

**What.** `aerotrack kaggle mirror <dataset> --split <split>` rebuilds an archive from the
extraction under `data/raw/` and uploads it as a PRIVATE Kaggle dataset, named per source
(`kaggle_mirror`). The extraction it starts from carries the marker proving the official
archive's sha256 was checked. The official archive itself is gone (extracted without
keeping archives), so the mirror cannot match that sha256; it is pinned instead by
`content_sha256`, a digest of every extracted file (path + sha256). A kernel extracts a
mirror only when the source pins that digest, and refuses it if the extracted content
differs. Rejected: retrying Drive the next day (the quota came back on two files in a row);
uploading without a digest (no way to tell a stale or partial mirror). The mirror stays
private, used only by this project's kernels; VisDrone's terms (academic, non-commercial
use) are unchanged by it, and it is never made public.

## ByteTrack in C++ (week 10)

**Port.** `cpp/src/bytetrack.cpp` follows `aerotrack/track/bytetrack.py` and `kalman.py`
step for step: thresholds, pool order, the end-of-frame merge, and the assignment, which is
scipy's `linear_sum_assignment` algorithm (shortest augmenting path, Crouse 2016) rewritten
in C++ rather than a different solver (lapjv, auction), so that ties resolve the same way.
On synthetic sequences (occlusions, weak detections, class flips, frames without
detections) the two trackers give the same ids, classes and scores and boxes within 1e-6
(`tests/test_cpp.py`); the Kalman covariance step is exact, the gain solve (LU) differs from
LAPACK's by rounding only.

**Measured (`reports/w10-cpp-tracking/`, T4, one session, tuned thresholds of week 6).**
On the 12 test-dev sequences unseen by the detector: HOTA 39.2 (Python) / 39.1 (C++) at
640, 46.7 / 46.8 at 1280, matching week 6's 39.2 and 46.8 obtained with torch: the
residual differences come from the detectors (TensorRT through AutoBackend vs the C++
runtime, whose letterbox pixels differ by 1), not the trackers. End to end, tracking
included, median 14.2 → 2.9 ms (640) and 23.8 → 6.9 ms (1280), p95 29.4 → 4.4 and 40.7 →
7.5 ms; ByteTrack 3.5 → 0.1 and 3.8 → 0.2 ms.

**Leakage list committed.** The first run of this config scored "unseen" on all 17
sequences: which sequences the detector saw was derived from the DET images on the machine,
and a Kaggle tracking job downloads none, so nothing looked seen, silently. The DET
train + val video ids are now committed (`configs/data/visdrone_det_videos.txt`, 260
videos), checked against the data by a test where it is present, and deriving them from
missing data raises. The bad run was not published.

## Demo video (week 12)

**Remotion, fed by a tracked export.** `aerotrack demo-export configs/demo/video.yaml` runs
the reference pipeline (YOLO26n @ 1280 + ByteTrack, week 6 tuned thresholds) through
`TrackingPipeline.timed_step` on four clips, in a tracked run, and writes the tracks, the
per-frame stage times and the headline numbers read from `reports/*/results.json` (with
run ids) to `demo/public/demo.json`; `demo/` (Remotion, React) only animates that file.
Rejected: a design tool producing the video from a brief, whose overlays and numbers would
be typed or invented; and burning the overlays into frames with OpenCV, which leaves no
room for motion design (trails, zoom, animated charts) without re-implementing it.

**Clips.** Four sequences of VisDrone-MOT test-dev whose video the detector never saw
(checked against `configs/data/visdrone_det_videos.txt`, the export refuses a seen one),
chosen for variety: night intersection, dense pedestrian street, roundabout, high
altitude. The tracker starts at frame 1 of each sequence; a 30-frame warm-up runs first
and is then discarded (`reset`). Played at 25 FPS: the dataset does not publish the
capture rate, so the video claims none, and 25 is the project budget.

**Latency shown.** The HUD shows the times measured during the export on the Mac that ran
it (device, power state, torch version on screen; the export refuses a throttled Mac, as
evaluations do), averaged over the last 8 frames because per-frame values flicker
unreadably; the stage bar is the current frame. Medians are 32-38 ms per clip, above the
22.4 ms of `reports/w6-bytetrack-tuned/` for the same model on the same Mac: NMS grows with
the number of candidate boxes, 2.1 ms for 29 detections on the parking-lot sequence that
report times against 13.3 ms for 345 on the pedestrian street (detector threshold 0.05,
which ByteTrack's second association needs). The dense clip is shown at 24 FPS, below
budget, as measured. The closing slide's T4 numbers are the week 10 ones, labelled.

**Rendering.** The chrome-headless-shell Remotion downloads aborts at start-up on this
Mac (macOS 26, `icu_util.cc: Check failed`); `demo/remotion.config.ts` uses the installed
Google Chrome when present. Frames and renders stay out of git (VisDrone images,
non-commercial licence); the MP4 is attached to the README through GitHub's uploads.

## Synthetic degradations (week 11)

**Applied to the source frame, in source pixels, before the letterbox.** That is where a camera
or a link degrades it, and every model then sees the same frame. A consequence to keep in mind
when reading the table: an 11 px blur on a 1360 px wide frame is about 5 px at a 640 input and
10 px at 1280.

**Measured (`reports/w11-degradations/`, VisDrone-DET test-dev).** The advantage of the 1280
input depends on detail being there: 22.5 vs 14.2 mAP on clean frames, 9.0 vs 8.8 at 11 px of
blur, 2.3 vs 2.6 at 21 px. JPEG at quality 10 brings it from 8.4 points to 0.4. Noise costs both
about as much (-79 / -70 % at sigma 30); low light costs the 1280 model less. Differences of a
tenth of a point (the 640 model scores 12.8 at quality 50 and 12.9 at quality 20) are not
interpreted: one run, no confidence interval. The obvious remedy, degraded copies in the
training augmentation, has not been tried.

## Host stages vectorised (December 2026)

**Plain loops kept as the reference.** `letterbox` and `postprocess` take `scalar=True`, which
runs the loops they replaced; the vectorised code must equal them byte for byte
(`tests/test_cpp.py`), so accuracy measured before the change still holds. The resize pairs the
two taps of each channel and multiplies them in one instruction (SSE4.1 `pmaddwd`, NEON
`vmlal`), and writes straight into the padded output. In NMS, the branch skipping boxes already
suppressed was the cost: mispredicted on crowded frames, and blocking vectorisation.
*Rejected:* linking OpenCV into the runtime (a dependency for one function, and its default
resize differs between builds); compiler vector extensions (tried first: GCC 13 made the resize
slower than the plain loop); several threads (cores the rest of the system would lose on a
board); vectorising the best-class scan (tried: about 0.1 ms, not worth the code).

**`-march=native`, `-ffp-contract=off`.** The module is always compiled on the machine that runs
it, so it can use that CPU. Fused multiply-adds are turned off: they would round the resize taps
and the Kalman filter differently from one CPU to the next.

**CPU time, not wall time, for this benchmark.** `aerotrack bench-host` compares implementations
of single-threaded functions; CPU time is not inflated by whatever else the machine runs.
Pipeline latencies stay wall-clock.

## Camera-motion compensation (December 2026)

**Why.** The Kalman filter predicts in image coordinates, as if the camera stood still. On a
drone it does not: a pan moves every box at once, and a small box displaced by its own width has
no overlap left with its prediction.

**What.** `track/motion.py` estimates the similarity between consecutive frames (sparse
Lucas-Kanade on corners, RANSAC), and ByteTrack applies it to every track's state and covariance
after the prediction. Method and settings are BoT-SORT's, taken as published. When fewer than 12
corners agree, the frame counts as unmoved. *Rejected:* a homography (more freedom to fit moving
objects); estimating the motion from the detections (needs the association it is meant to help).

**Status: not measured on VisDrone.** On synthetic flights with exact detections it removes the
identity changes caused by camera jerks (`tests/test_motion.py`); that says it works as designed,
not that it helps on real sequences. Off by default, Python tracker only: the C++ port is worth
writing only if the gain is there. To measure: `make w12-camera-motion-tune` (tuning sequences);
then, if it helps, `make w12-camera-motion-eval` once on test-dev.
