"""The README against the reports: its results block is current, and every headline number is
the one the tracked runs measured."""

import json
import re

import pytest

from aerotrack.eval.report import END, START, readme_section
from aerotrack.paths import REPO_ROOT, REPORTS_DIR

README = (REPO_ROOT / "README.md").read_text()
TEXT = re.sub(r"\s+", " ", README.split(START)[0])  # line breaks are not part of a claim


def _row(report: str, model: str) -> dict:
    payload = json.loads((REPORTS_DIR / report / "results.json").read_text())
    return next(r for r in payload["results"] if r["model"] == model)


def _map(report: str, model: str, key: str = "mAP50-95") -> str:
    return f"{100 * _row(report, model)['accuracy'][key]:.1f}"


def _under(report: str, model: str, label: str) -> float:
    return next(x["mAP50-95"] for x in _row(report, model)["robustness"] if x["label"] == label)


def _loss(model: str, label: str) -> str:
    clean = _row("w11-degradations", model)["accuracy"]["mAP50-95"]
    return f"{100 * (1 - _under('w11-degradations', model, label) / clean):.0f} %"


def _host(stage: str, case: str, variant: str) -> float:
    cases = json.loads((REPORTS_DIR / "host-stages" / "results.json").read_text())["cases"]
    return next(c["ms"][variant]["median_ms"] for c in cases
                if c["stage"] == stage and c["case"].startswith(case))


def test_readme_results_block_is_current():
    block = README.split(START, 1)[1].split(END, 1)[0]
    assert block.strip() == readme_section().strip(), "run `make readme`"


def _claims():
    cpp, py = _row("w10-cpp-tracking", "n1280-cpp"), _row("w10-cpp-tracking", "n1280-python")
    t_cpp, t_py = cpp["latency"][0]["total"], py["latency"][0]["total"]
    fps = 1000 / t_cpp["median_ms"]
    yield f"**{fps:.0f} FPS end to end on an NVIDIA T4"
    yield f"{t_cpp['median_ms']:.1f} ms per frame (p95 {t_cpp['p95_ms']:.1f} ms)"
    yield f"{fps / 25:.1f}× inside the 25 FPS budget"
    yield f"**{t_py['median_ms'] / t_cpp['median_ms']:.1f}× faster than the Python TensorRT pipeline"
    yield (f"HOTA {100 * cpp['accuracy']['HOTA']:.1f} against {100 * py['accuracy']['HOTA']:.1f}, "
           f"going from {t_py['median_ms']:.1f} ms to {t_cpp['median_ms']:.1f} ms")
    yield (f"mAP50-95 goes from {_map('w3-vs-zero-shot', 'yolo26n-coco')} (COCO weights, "
           f"zero-shot) to {_map('w3-vs-zero-shot', 'visdrone-yolo26n-640')} on VisDrone-DET")
    yield (f"640 → 1280 lifts mAP from {_map('w4-resolution', 'visdrone-yolo26n-640')} to "
           f"{_map('w4-resolution', 'visdrone-yolo26n-1280')}")
    uavdt = "w11-uavdt-transfer"
    yield (f"scores {_map(uavdt, 'n640-visdrone')} mAP against {_map(uavdt, 'yolo26n-coco-640')} "
           f"for COCO weights at the same 640 input, and {_map(uavdt, 'n1280-visdrone')} at 1280")
    groups = _row(uavdt, "n1280-visdrone")["accuracy"]["groups"]
    yield (f"falls to {100 * groups['altitude=high']['mAP50-95']:.1f} at high altitude and "
           f"{100 * groups['weather=fog']['mAP50-95']:.1f} in fog")
    blur, jpeg = "motion_blur length=5", "jpeg quality=10"
    yield f"costs it {_loss('n1280', blur)} of its mAP against {_loss('n640', blur)}"
    yield f"JPEG at quality 10 costs {_loss('n1280', jpeg)} against {_loss('n640', jpeg)}"
    for label, words in (("motion_blur length=11", "its lead is gone ({} vs {})"),
                         ("motion_blur length=21", "the worse of the two ({} vs {})"),
                         ("low_light gain=0.1", "1280 keeps {} mAP against {}")):
        yield words.format(*(f"{100 * _under('w11-degradations', m, label):.1f}"
                             for m in ("n1280", "n640")))
    crowd = [_host("postprocess", "1280, 350", v) for v in ("plain", "vectorised")]
    yield (f"brought the stage from {_host('postprocess', '1280, 30 ', 'plain'):.1f} to "
           f"{crowd[0]:.1f} ms")
    yield f"vectorised by the compiler: {crowd[1]:.1f} ms"


@pytest.mark.parametrize("claim", list(_claims()))
def test_headline_is_what_the_reports_say(claim):
    assert claim in TEXT


def test_ap_small_doubles_with_resolution():
    small = [_row("w4-resolution", f"visdrone-yolo26n-{s}")["accuracy"]["AP_small"] for s in (640, 1280)]
    assert "doubles AP_small" in TEXT and small[1] / small[0] >= 2


def test_every_number_of_the_figure_comes_from_a_report():
    from aerotrack.eval.tradeoff import OTHER, PLAIN, points

    plain = points(PLAIN)
    assert [p[2] for p in plain["onnxruntime"]] == [p[2] for p in plain["torch"]] == ["640", "960", "1280"]
    assert [p[2] for p in plain["cpp"]] == ["640", "1280"]
    assert all(len(v) == n for v, n in zip(points(OTHER).values(), (3, 3, 0), strict=True))
