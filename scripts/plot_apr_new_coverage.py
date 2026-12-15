"""Rebuild the report's New risk-coverage plot from the saved five-seed replay."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/experiments/round27/evidence"
PRED = ROOT / "outputs/experiments/round27/runs/main-remeasurement-20261213-full/predictions"
SERIES = {
    "r16_msp": ("Standard ResNet-18", "#516380"),
    "r16_ensemble": ("Ensemble", "#8655AA"),
    "r16_sure": ("SURE", "#C55B17"),
    "sure_apr_msp": ("SURE + APR", "#00796B"),
}


def curves():
    with (DATA / "phase2-blind-metrics.csv").open() as handle:
        expected = {(r["seed"], r["domain"], r["method"]): float(r["risk_at_90"])
                    for r in csv.DictReader(handle)}
    pairs = sorted({(s, d) for s, d, _ in expected})
    assert len(pairs) == 60
    total = {method: np.zeros(10000) for method in SERIES}
    for seed, domain in pairs:
        probs = {}
        for role in ("main", "aux_a", "aux_b", "sure", "apr"):
            with np.load(PRED / f"seed-{seed}/{role}-{domain}.npz") as data:
                if role == "main":
                    ids, labels = data["ids"], data["targets"]
                assert np.array_equal(ids, data["ids"]) and np.array_equal(labels, data["targets"])
                logits = data["logits"].astype(float)
                p = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs[role] = p / p.sum(axis=1, keepdims=True)
        ensemble = np.mean([probs[k] for k in ("main", "aux_a", "aux_b")], axis=0)
        for method, p in zip(SERIES, (probs["main"], ensemble, probs["sure"], probs["apr"])):
            order = np.argsort(-p.max(axis=1), kind="stable")
            risk = np.cumsum((p.argmax(axis=1) != labels)[order]) / np.arange(1, 10001)
            assert abs(risk[8999] - expected[seed, domain, method]) < 1e-10, (seed, domain, method)
            total[method] += risk / len(pairs)
    return total


def plot(data):
    image = Image.new("RGB", (1680, 860), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("arial.ttf", 33)
    ink = "#26354B"
    def label(x, y, text, anchor="lm"):
        draw.text((x, y), text, font=font, fill=ink, anchor=anchor)
    label(125, 45, "Error among accepted predictions (%)")
    for tick in range(0, 31, 5):
        y = 735 - tick * 21
        draw.line((125, y, 1585, y), "#D6DFE6", 2)
        label(95, y, str(tick), "rm")
    for tick in range(0, 101, 10):
        label(125 + tick * 14.6, 771, str(tick), "mm")
    label(855, 825, "Coverage (%)", "mm")
    for y in range(107, 736, 20):
        draw.line((1439, y, 1439, y+10), "#617087", 3)
    label(1439, 65, "90% coverage", "mm")
    for j, (method, (name, color)) in enumerate(SERIES.items()):
        values = data[method]
        y = 155 + j*55
        draw.line((165, y, 245, y), color, 8)
        label(265, y, name)
        draw.line([(125 + (i+1)*.146, 735 - values[i]*2100) for i in range(9, 10000, 10)], color, 7)
        draw.circle((1439, 735-values[8999]*2100), 11, color)
    image.save(ROOT / "docs/course/assets/apr-new-risk-coverage.png")


if __name__ == "__main__":
    plot(curves())
