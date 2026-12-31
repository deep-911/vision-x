"""Build the Vision-X static study with Python's standard library."""

import csv
import itertools
import math
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
OUT = ROOT / "dist"
DATA = ROOT / "results"
FILES = [
    "thresholds_test",
    "thresholds_validation",
    "by_grade",
    "threshold_changes",
    "history",
    "ranking",
]


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [
            {k: v if k == "Strategy" else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def verify(d):
    baseline, selected = d["thresholds_test"]
    valid = d["thresholds_validation"][-1]
    assert baseline["Threshold"] == 0.5
    assert selected["Threshold"] == valid["Threshold"] == 0.32987257838249207
    for r in d["thresholds_test"] + d["thresholds_validation"]:
        tn, fp, fn, tp = (r[k] for k in ("TN", "FP", "FN", "TP"))
        checks = {
            "Sensitivity": tp / (tp + fn),
            "Specificity": tn / (tn + fp),
            "Precision": tp / (tp + fp),
            "F1-score": 2 * tp / (2 * tp + fp + fn),
            "Accuracy": (tn + tp) / (tp + tn + fn + fp),
        }
        assert all(math.isclose(r[k], v) for k, v in checks.items())
    assert valid["TP"] == 145 and valid["FN"] == 6
    assert [(r["TN"], r["FP"], r["FN"], r["TP"]) for r in d["thresholds_test"]] == [
        (213, 16, 15, 120),
        (202, 27, 10, 125),
    ]
    grades, changes = d["by_grade"], d["threshold_changes"]
    assert len(grades) == len(changes) == 5
    for i, (g, s) in enumerate(zip(grades, changes)):
        assert g["diagnosis"] == s["diagnosis"] == i
        assert g["errors"] == g["FP"] + g["FN"]
        assert g["total"] == sum(g[k] for k in ("TN", "FP", "FN", "TP"))
        assert math.isclose(g["error_pct"], g["errors"] * 100 / g["total"])
    for k in ("TN", "FP", "FN", "TP"):
        assert sum(g[k] for g in grades) == selected[k]
    assert [r["new_true_positives"] for r in changes] == [0, 0, 4, 0, 1]
    assert [r["new_false_positives"] for r in changes] == [2, 9, 0, 0, 0]
    assert d["ranking"][0]["test_images"] == 364
    assert round(d["ranking"][0]["roc_auc"], 4) == 0.9688
    h = d["history"]
    assert [r["epoch"] for r in h] == [1, 2, 3, 4, 5]
    assert all(a["val_loss"] > b["val_loss"] for a, b in itertools.pairwise(h))
    assert math.isclose(
        h[-1]["val_accuracy"], d["thresholds_validation"][0]["Accuracy"]
    )


def icon(path):
    return (
        '<svg aria-hidden="true" viewBox="0 0 24 24" width="18" height="18" '
        'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round"><path d="{path}"/></svg>'
    )


def chart_art(kind):
    start = (
        '<svg aria-hidden="true" viewBox="0 0 180 110" fill="none" stroke-width="1.5">'
    )
    if kind == "layers":
        art = "".join(
            f'<path d="M{x} 12l37 12v74L{x} 86Z" fill="{color}" '
            'stroke="#006c6a" fill-opacity=".87"/>'
            for x, color in zip(
                [30, 50, 70, 90, 110],
                ["#caeae3", "#97dcd2", "#5bbdb5", "#2a928e", "#076466"],
            )
        )
        art += '<path stroke="#063853" d="M65 30V5h60v38m-80 27v35h58V77"/>'
        art += '<path stroke="#fdfefe" d="M118 48l19 6m-19 8 19 6m-19 8 19 6"/>'
    elif kind == "head":
        art = "".join(
            f'<path stroke="#73b6b1" d="M37 {y}L134 55"/>'
            f'<circle cx="37" cy="{y}" r="5" fill="#118078"/>'
            for y in range(10, 101, 15)
        )
        art += '<circle cx="134" cy="55" r="12" fill="#163c50"/><circle cx="134" cy="55" r="5" fill="#9ee8d6"/>'
    else:
        art = (
            '<path d="M20 12V91H162" stroke="#7e99a4"/>'
            '<path d="M20 66H162M82 66V91" stroke="#bd5526" stroke-dasharray="4 3"/>'
            '<path d="M20 88C122 88 57 15 162 15" stroke="#02726d" stroke-width="4"/>'
            '<circle cx="82" cy="66" r="6" fill="#ec8850" stroke="#803409"/>'
        )
    return start + art + "</svg>"


def panel(r, i):
    tn, fp, fn, tp = (int(r[k]) for k in ("TN", "FP", "FN", "TP"))
    totals = f"{tp} of 135 referable images flagged. {fp} of 229 non-referable images flagged."
    title = ["Default", "Selected"][i]
    rates = "".join(
        f"<div><dt>{k}</dt><dd>{r[k]:.2%}</dd></div>"
        for k in ["Accuracy", "Precision", "F1-score"]
    )

    def strip(n, m, rate, name, sub):
        return f"""<div class="strip">
          <div><span>{name}</span> <strong>{rate:.2%}</strong></div>
          <svg viewBox="0 0 {n} 4" preserveAspectRatio="none" aria-hidden="true">
            <rect width="{n}" height="4" fill="#f6c59e"/>
            <rect width="{m}" height="4" fill="#08726b"/></svg>
          <p>{sub}</p></div>"""

    misses = strip(
        135,
        tp,
        r["Sensitivity"],
        "Sensitivity",
        f"{tp} of 135 referable images flagged",
    )
    exclusions = strip(
        229,
        tn,
        r["Specificity"],
        "Specificity",
        f"{tn} of 229 non-referable images correctly excluded",
    )
    return f"""<div class="panel" id="cut-{i}" data-summary="{title} threshold. {totals}" {"hidden" if i == 0 else ""}>
      <div class="matrix">
        <table>
          <caption>Confusion matrix <span>{tn + fp + fn + tp} images</span></caption>
          <thead><tr><td>Actual ↓</td><th scope="col">Predicted<br>negative</th><th scope="col">Predicted<br>positive</th></tr></thead>
          <tbody>
            <tr><th scope="row">Non-<br>referable</th>
              <td class="right"><b>{tn}</b>True negatives</td>
              <td class="wrong"><b>{fp}</b>False positives</td></tr>
            <tr><th scope="row">Referable</th>
              <td class="wrong"><b>{fn}</b>False negatives</td>
              <td class="right"><b>{tp}</b>True positives</td></tr>
          </tbody>
        </table>
      </div>
      <div class="rates"><h3>Test performance <span>{tp + fp} flagged</span></h3>
        {misses}{exclusions}
        <dl>{rates}</dl>
      </div>
    </div>"""


def curve(h, key, lo, hi, ticks):
    def x(i):
        return 54 + 102 * i

    def y(value):
        return 204 - (value - lo) * 175 / (hi - lo)

    def fmt(value):
        return f"{value:.4f}" if key == "loss" else f"{value:.2%}"

    title = "Binary cross-entropy loss" if key == "loss" else "Accuracy"
    svg = '<svg viewBox="0 0 490 245" aria-hidden="true">'
    for tick in ticks:
        label = f"{tick:.2f}" if key == "loss" else f"{tick:.0%}"
        svg += f'<path d="M54 {y(tick)}H462" stroke="#d7e3e7"/><text x="41" y="{y(tick) + 5}" text-anchor="end">{label}</text>'
    for i in range(5):
        svg += f'<text x="{x(i)}" y="230" text-anchor="middle">{i + 1}</text>'
    for group in ["train", "val"]:
        values = [r[group + "_" + key] for r in h]
        points = " ".join(f"{x(i)},{y(v):.3f}" for i, v in enumerate(values))
        svg += f'<polyline class="{group}" points="{points}" stroke-width="3" stroke-linejoin="round" fill="none"/>'
        for i, v in enumerate(values):
            a, b = x(i), y(v)
            marker = (
                f'<circle cx="{a}" cy="{b}" r="4.5"/>'
                if group == "train"
                else f'<rect x="{a - 4}" y="{b - 4}" width="8" height="8"/>'
            )
            svg += f'<g class="mark {group}" data-at="{i + 1}"><circle class="halo" cx="{a}" cy="{b}" r="11"/>{marker}</g>'
    caption = "".join(
        f'<div data-epoch="{i + 1}" {"" if i == 4 else "hidden"}>'
        f"<span>Train <b>{fmt(r['train_' + key])}</b></span>"
        f"<span>Validation <b>{fmt(r['val_' + key])}</b></span></div>"
        for i, r in enumerate(h)
    )
    return f"<figure><figcaption>{title}</figcaption>{caption}{svg}</svg></figure>"


def grade_rows(d):
    out = ""
    labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    for i, (g, change) in enumerate(zip(d["by_grade"], d["threshold_changes"])):
        sel = int(g["errors"])
        default = int(
            sel + change["new_true_positives"] - change["new_false_positives"]
        )
        total = int(g["total"])
        out += f'<div class="grade"><span><b>{i}</b> {labels[i]}</span><div>'
        for num, cls in [(default, "train"), (sel, "val")]:
            out += f"""<div class="grade-line"><svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">
            <rect width="100" height="8" fill="#edf2f4"/><rect class="{cls}" width="{num / total * 100:.4f}" height="8"/></svg>
            <span><span class="sr">{"Default" if cls == "train" else "Selected"} </span>{num}/{total} <b>{num / total:.1%}</b></span></div>"""
        out += "</div></div>"
    return out


def render(d):
    verify(d)
    h = d["history"]
    rows = d["thresholds_test"]
    selected = rows[1]
    values = {
        "REPO": "https://github.com/deep-911/vision-x",
        "GIT": '<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 6v12M18 6v1q0 5-6 5t-6 5"/><circle cx="6" cy="4" r="2.5"/><circle cx="18" cy="4" r="2.5"/><circle cx="6" cy="20" r="2.5"/></svg>',
        "DOWN": icon("M12 3v17m-7-7 7 7 7-7"),
        "UP": icon("M5 19 19 5M6 5h13v13"),
        "DL": icon("M12 3v13m-6-6 6 6 6-6M4 17v4h16v-4"),
        "AUC": f"{d['ranking'][0]['roc_auc']:.4f}",
        "EXACT": str(selected["Threshold"]),
        "SENS": f"{selected['Sensitivity']:.2%}",
        "SPEC": f"{selected['Specificity']:.2%}",
        "LAYERS": chart_art("layers"),
        "HEAD": chart_art("head"),
        "DECISION": chart_art("decision"),
        "PANELS": "".join(panel(r, i) for i, r in enumerate(rows)),
        "GRADES": grade_rows(d),
        "CURVES": curve(h, "loss", 0.20, 0.38, [0.20, 0.24, 0.28, 0.32, 0.36])
        + curve(h, "accuracy", 0.84, 0.92, [0.84, 0.86, 0.88, 0.90, 0.92]),
    }
    choices = ""
    for i, r in enumerate(rows):
        label = ["Default", "Selected"][i]
        choices += f"""<label><input type="radio" name="threshold" value="{i}" aria-controls="cut-{i}" {"checked" if i else ""}>
        <span>{label} <b>{r["Threshold"]:.4f}</b></span></label>"""
    values["CHOICES"] = choices
    values["EPOCHS"] = "".join(
        f'<label><input type="radio" name="epoch" value="{i}" aria-label="Epoch {i}" {"checked" if i == 5 else ""}><span>{i}</span></label>'
        for i in range(1, 6)
    )
    table = '<table class="epoch-table"><thead><tr><th>Epoch</th><th>Train loss</th><th>Val. loss</th><th>Train acc.</th><th>Val. acc.</th></tr></thead><tbody>'
    for r in h:
        table += f"""<tr><th scope="row">{r["epoch"]:.0f}</th><td>{r["train_loss"]:.4f}</td><td>{r["val_loss"]:.4f}</td>
        <td>{r["train_accuracy"]:.2%}</td><td>{r["val_accuracy"]:.2%}</td></tr>"""
    values["HISTORY"] = table + "</tbody></table>"
    template = (SITE / "index.html").read_text(encoding="utf-8")
    return re.sub(r"%%([A-Z]+)%%", lambda m: values[m[1]], template)


if __name__ == "__main__":
    html = render({name: read(name) for name in FILES})
    OUT.mkdir(exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    for file in ["mark.svg", "retina.webp", "vision-x.css", "vision-x.js"]:
        shutil.copyfile(SITE / file, OUT / file)
    for name in FILES:
        shutil.copyfile(DATA / (name + ".csv"), OUT / "results" / (name + ".csv"))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print("Vision-X static site built in dist/")
