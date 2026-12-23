"""The accuracy / latency figure of the README, drawn from reports/*/results.json only."""

from __future__ import annotations

import json
from pathlib import Path

from aerotrack.paths import REPO_ROOT, REPORTS_DIR

# Series: (label, how to recognise a latency row). Each is one device and one runtime.
SERIES = [("M3 Pro CPU, ONNX Runtime", "onnxruntime"), ("M3 Pro GPU, PyTorch", "torch"),
          ("NVIDIA T4, C++ + TensorRT", "cpp")]
# (report, model) -> short label; the plain YOLO26n of each resolution forms the line.
PLAIN = [("w4-resolution", "visdrone-yolo26n-640", "640"),
         ("w4-resolution", "visdrone-yolo26n-960", "960"),
         ("w4-resolution", "visdrone-yolo26n-1280", "1280"),
         ("w9-cpp-preprocess", "n640-cpp-gpu-pre", "640"),
         ("w9-cpp-preprocess", "n1280-cpp-gpu-pre", "1280")]
OTHER = [("w4-p2", "visdrone-yolo26n-p2-640", "P2 640"),
         ("w4-p2", "visdrone-yolo26n-p2-960", "P2 960"),
         ("w5-sahi", "visdrone-yolo26n-640-tiled", "640 tiled")]
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7",
              "series": ["#257de0", "#f47230", "#00b894"]},
    "dark": {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030",
             "series": ["#338ced", "#e76624", "#00a888"]},
}


def points(wanted: list[tuple[str, str, str]], reports_dir: Path = REPORTS_DIR) -> dict[str, list]:
    """backend -> [(median ms per frame, mAP50-95 in %, label)], fastest first."""
    out: dict[str, list] = {backend: [] for _, backend in SERIES}
    for report, model, label in wanted:
        payload = json.loads((reports_dir / report / "results.json").read_text())
        row = next(r for r in payload["results"] if r["model"] == model)
        for lat in row["latency"]:
            out[lat["runtime"]["backend"]].append(
                (lat["total"]["median_ms"], 100 * row["accuracy"]["mAP50-95"], label))
    return {k: sorted(v) for k, v in out.items()}


def draw(theme: str, dest: Path, budget_fps: float) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    t = THEMES[theme]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": t["ink"]})
    fig, ax = plt.subplots(figsize=(8.6, 4.7), facecolor=t["surface"])
    ax.set_facecolor(t["surface"])
    plain, other = points(PLAIN), points(OTHER)
    budget = 1000 / budget_fps
    halo = {"boxstyle": "square,pad=0.1", "fc": t["surface"], "ec": "none"}
    ax.axvline(budget, color=t["muted"], lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(budget * 0.97, 11.6, f"budget: {budget:.0f} ms\n({budget_fps:g} FPS)", ha="right",
            va="bottom", color=t["muted"], fontsize=9)
    for (name, backend), color in zip(SERIES, t["series"], strict=True):
        x, y, labels = zip(*plain[backend], strict=True)
        ax.plot(x, y, color=color, lw=2, marker="o", ms=8, mec=t["surface"], mew=1.5,
                label=name, zorder=3)
        for xi, yi, lab in zip(x, y, labels, strict=True):
            ax.annotate(lab, (xi, yi), xytext=(-7, 6), textcoords="offset points", ha="right",
                        fontsize=9, color=t["ink"], bbox=halo)
        for xi, yi, lab in other[backend]:
            ax.plot(xi, yi, "o", ms=7, mfc=t["surface"], mec=color, mew=1.8, zorder=3)
            ax.annotate(lab, (xi, yi), xytext=(8, -4), textcoords="offset points", fontsize=9,
                        color=t["muted"], bbox=halo)
    ax.set_xscale("log")
    ticks = [2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(1.9, 150)
    ax.set_ylim(11, 25)
    ax.set_xlabel("ms per frame, detection only, batch 1 (median, log scale)", color=t["muted"])
    ax.set_ylabel("mAP50-95 on VisDrone-DET test-dev (%)", color=t["muted"])
    ax.grid(color=t["grid"], lw=0.8, zorder=0)
    ax.tick_params(colors=t["muted"], length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(loc="lower left", frameon=False, labelcolor=t["ink"], fontsize=9)
    fig.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160, facecolor=t["surface"])
    plt.close(fig)


def draw_all(budget_fps: float, out_dir: Path = REPO_ROOT / "docs") -> list[Path]:
    paths = [out_dir / f"tradeoff-{theme}.png" for theme in THEMES]
    for theme, dest in zip(THEMES, paths, strict=True):
        draw(theme, dest, budget_fps)
    return paths
