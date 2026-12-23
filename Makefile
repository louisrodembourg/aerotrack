.PHONY: demo figure bench-host w12-camera-motion-tune w12-camera-motion-eval w11-transfer-eval w11-degrade-eval cpp w5-cp-eval w3-eval w4-eval w4-p2-eval w5-sahi-eval w6-track-eval w6-track-tune w6-track-tuned-eval w6-keyframe-eval setup data data-det data-mot data-uavdt data-min viz check-data test lint smoke baseline readme docker-build help

RUN := uv run
CLI := $(RUN) aerotrack
# Latency runs keep a Mac awake: idle sleep throttled a whole night of measurements once.
KEEP_AWAKE := $(if $(filter Darwin,$(shell uname -s)),caffeinate -i,)
EVAL := $(KEEP_AWAKE) $(CLI) evaluate

help:  ## list targets
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-24s %s\n", $$1, $$2}'

setup:  ## install the locked environment (macOS arm64 or Linux x86_64)
	uv sync --frozen

data: data-det data-uavdt data-mot viz check-data  ## download + convert + visualise + check every dataset

data-min: data-det  ## only what smoke and baseline need (VisDrone-DET, ~2 GB)

data-det:
	$(CLI) data download visdrone_det
	$(CLI) data convert visdrone_det

data-mot:
	$(CLI) data download visdrone_mot
	$(CLI) data convert visdrone_mot

data-uavdt:
	$(CLI) data download uavdt
	$(CLI) data convert uavdt

viz:  ## draw converted labels on random frames -> reports/viz/
	$(CLI) data viz visdrone_det visdrone_mot uavdt

check-data:  ## converted MOT ground truth, scored by TrackEval as a tracker, must give HOTA = 1
	$(CLI) data check-trackeval visdrone_mot --split val
	$(CLI) data check-trackeval uavdt --split test

test:  ## unit tests, no dataset needed (the first run fetches yolo26n.pt; --run-network adds one)
	$(RUN) pytest -q

w11-transfer-eval:  ## week 11: VisDrone detectors on UAVDT test, by attribute, then README
	$(EVAL) configs/eval/w11_uavdt_transfer.yaml
	$(CLI) readme-table

w11-degrade-eval:  ## week 11: synthetic degradations on VisDrone-DET test-dev, then README
	$(EVAL) configs/eval/w11_degradations.yaml
	$(CLI) readme-table

w12-camera-motion-tune:  ## camera-motion compensation on the tuning sequences (not test-dev), then README
	$(KEEP_AWAKE) $(CLI) tune-tracker configs/tune/w12_camera_motion.yaml
	$(CLI) readme-table

w12-camera-motion-eval:  ## camera-motion compensation on VisDrone-MOT test-dev, latency included, then README
	$(EVAL) configs/eval/w12_camera_motion.yaml
	$(CLI) readme-table

bench-host: cpp  ## C++ letterbox and NMS on this machine's CPU, vs plain loops and OpenCV (no data)
	$(CLI) bench-host
	$(CLI) readme-table

demo:  ## README demo video: tracked export of the clips, then Remotion render -> demo/out/
	$(KEEP_AWAKE) $(CLI) demo-export configs/demo/video.yaml
	cd demo && npm ci && npm run render && npm run render:github

cpp:  ## build the C++ runtime (cpp/build/); TensorRT only where its wheel is installed
	$(CLI) build-cpp

lint:
	$(RUN) ruff check .

smoke:  ## ~1 min: short training + evaluation on 100 images, on the local device
	$(CLI) train configs/train/smoke.yaml

baseline:  ## COCO-pretrained YOLO on VisDrone-DET val, inference only
	$(EVAL) configs/eval/baseline.yaml
	$(CLI) readme-table

w3-eval:  ## week 3: fine-tuned references on test-dev (pull them from Kaggle first), then README
	$(EVAL) configs/eval/w3_reference.yaml
	$(EVAL) configs/eval/w3_vs_zero_shot.yaml
	$(CLI) readme-table

w4-eval:  ## week 4: YOLO26n resolution sweep on test-dev (pull from Kaggle first), then README
	$(EVAL) configs/eval/w4_resolution.yaml
	$(CLI) readme-table

w4-p2-eval:  ## week 4: YOLO26n P2 head vs plain at 640 and 960 on test-dev, then README
	$(EVAL) configs/eval/w4_p2.yaml
	$(CLI) readme-table

w5-sahi-eval:  ## week 5: tiled (SAHI-style) inference vs a 1280 input on test-dev, then README
	$(EVAL) configs/eval/w5_sahi.yaml
	$(CLI) readme-table

w6-track-eval:  ## week 6: ByteTrack on VisDrone-MOT test-dev behind each detector, end-to-end latency, then README
	$(EVAL) configs/eval/w6_bytetrack.yaml
	$(CLI) readme-table

w6-track-tuned-eval:  ## week 6: ByteTrack with the tuned thresholds on VisDrone-MOT test-dev, then README
	$(EVAL) configs/eval/w6_bytetrack_tuned.yaml
	$(CLI) readme-table

w6-keyframe-eval:  ## week 6: hybrid keyframe mode (1280 on keyframes) on VisDrone-MOT test-dev, then README
	$(EVAL) configs/eval/w6_keyframe.yaml
	$(CLI) readme-table

w6-track-tune:  ## week 6: ByteTrack threshold search on MOT sequences unseen by the detector
	$(KEEP_AWAKE) $(CLI) tune-tracker configs/tune/w6_bytetrack.yaml
	$(CLI) readme-table

w5-cp-eval:  ## week 5: copy-paste of rare small objects vs plain, 640 and 1280, on test-dev (accuracy), then README
	$(EVAL) configs/eval/w5_copy_paste.yaml
	$(CLI) readme-table

readme:  ## regenerate README results from tracked reports
	$(CLI) readme-table

figure:  ## redraw the README accuracy / latency figure from tracked reports
	$(CLI) tradeoff-figure

docker-build:  ## CUDA training image (linux/amd64; builds under emulation on Apple Silicon)
	docker buildx build --platform linux/amd64 -f docker/Dockerfile.cuda -t aerotrack:cuda --load .
