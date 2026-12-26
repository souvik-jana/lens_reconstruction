"""Overlay GRF-analysis detect-subset posteriors.

Loads samples.npz written by sie_gw_only.py. Missing files are skipped.

    uv run python GRF-analysis/overlay.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from gwemfish.corner_plot_utils import plot_multi_comparison_corner

if "science" in plt.style.available:
    plt.style.use(["science", "ieee", "high-vis"])
plt.rcParams["text.usetex"] = False

HERE = os.path.abspath(os.path.dirname(__file__))
OUT_ROOT = os.path.join(HERE, "outputs")
OVERLAY_DIR = os.path.join(OUT_ROOT, "overlay")
os.makedirs(OVERLAY_DIR, exist_ok=True)

RUN_DETECT_4 = True
RUN_DETECT_3 = True
RUN_DETECT_2 = True
RUN_FISHER_SOURCE = False
RUN_DERIV_APPROX_SOURCE = True
RUN_NAUTILUS_SOURCE = True

DETECT_COUNTS = [4, 3, 2]
METHOD_DIRS = {
    "fisher-source": "fisher_source",
    "deriv-approx-source": "deriv_approx_source",
    "nautilus-source": "nautilus_source",
}
METHOD_COLORS = {
    "fisher-source": "C4",
    "deriv-approx-source": "C3",
    "nautilus-source": "C1",
}
DETECT_COLORS = {
    4: "#0072B2",
    3: "#D55E00",
    2: "#009E73",
}

PLOT_KEYS = ["lens0_q", "T_star", "dL", "y0gw", "y1gw"]
TRUTHS = {
    "lens0_q": 0.5,
    "T_star": 7472713.403790,
    "dL": 15946.706162,
    "y0gw": 0.02,
    "y1gw": 0.00001,
}
PARAM_RANGES = {
    "lens0_q": (0.2, 0.9),
    "T_star": (2e6, 2.5e7),
    "dL": (5e3, 3.5e4),
    "y0gw": (-0.06, 0.06),
    "y1gw": (-0.06, 0.06),
}


def load_samples(path):
    data = np.load(path)
    return {k: np.asarray(data[k]) for k in data.files if k != "weights"}


def samples_finite(samples):
    for key, val in samples.items():
        if key == "weights":
            continue
        if not np.isfinite(np.asarray(val)).all():
            return False
    return True


def samples_path(n_detect, method):
    return os.path.join(
        OUT_ROOT, f"{n_detect}detect", METHOD_DIRS[method], "samples.npz"
    )


def load_if_present(n_detect, method):
    path = samples_path(n_detect, method)
    if not os.path.exists(path):
        print(f"  skip {n_detect}detect {method}: no samples at {path}")
        return None
    samp = load_samples(path)
    if not samples_finite(samp):
        print(f"  skip {n_detect}detect {method}: non-finite samples at {path}")
        return None
    keys = [k for k in PLOT_KEYS if k in samp]
    print(f"  load {n_detect}detect {method}: {path}  keys={keys}")
    return {k: np.asarray(samp[k]).reshape(-1) for k in keys}


print("=" * 72)
print("  GRF-analysis overlay")
print("=" * 72)

detect_on = [n for n, flag in [(4, RUN_DETECT_4), (3, RUN_DETECT_3), (2, RUN_DETECT_2)] if flag]
methods_on = [
    name
    for name, flag in [
        ("fisher-source", RUN_FISHER_SOURCE),
        ("deriv-approx-source", RUN_DERIV_APPROX_SOURCE),
        ("nautilus-source", RUN_NAUTILUS_SOURCE),
    ]
    if flag
]

corner_kw = {
    "levels": (0.68, 0.95),
    "fill_contours": True,
    "plot_density": False,
    "plot_datapoints": False,
    "hist_kwargs": {"density": True},
}
truths_plot = {k: TRUTHS[k] for k in PLOT_KEYS}
ranges = {k: PARAM_RANGES[k] for k in PLOT_KEYS}

for n_detect in detect_on:
    loaded = []
    for method in methods_on:
        samp = load_if_present(n_detect, method)
        if samp is None or len(samp) < 2:
            continue
        loaded.append((method, samp))
    if len(loaded) < 2:
        print(f"  skip methods_{n_detect}detect: need >=2 methods")
        continue
    shared = [k for k in PLOT_KEYS if all(k in s for _m, s in loaded)]
    if len(shared) < 2:
        print(f"  skip methods_{n_detect}detect: fewer than 2 shared keys")
        continue
    plot_multi_comparison_corner(
        [s for _m, s in loaded],
        {"params": shared},
        labels=[m for m, _s in loaded],
        colors=[METHOD_COLORS[m] for m, _s in loaded],
        truths_dict={"params": {k: truths_plot[k] for k in shared}},
        param_ranges={k: ranges[k] for k in shared},
        save_path=os.path.join(OVERLAY_DIR, f"methods_{n_detect}detect.png"),
        **corner_kw,
    )
    plt.close("all")
    print(f"  -> {OVERLAY_DIR}/methods_{n_detect}detect.png")

for method in methods_on:
    loaded = []
    for n_detect in detect_on:
        samp = load_if_present(n_detect, method)
        if samp is None or len(samp) < 2:
            continue
        loaded.append((n_detect, samp))
    if len(loaded) < 2:
        print(f"  skip detect_{METHOD_DIRS[method]}: need >=2 detect counts")
        continue
    shared = [k for k in PLOT_KEYS if all(k in s for _n, s in loaded)]
    if len(shared) < 2:
        print(f"  skip detect_{METHOD_DIRS[method]}: fewer than 2 shared keys")
        continue
    plot_multi_comparison_corner(
        [s for _n, s in loaded],
        {"params": shared},
        labels=[f"{n}detect" for n, _s in loaded],
        colors=[DETECT_COLORS[n] for n, _s in loaded],
        truths_dict={"params": {k: truths_plot[k] for k in shared}},
        param_ranges={k: ranges[k] for k in shared},
        save_path=os.path.join(OVERLAY_DIR, f"detect_{METHOD_DIRS[method]}.png"),
        **corner_kw,
    )
    plt.close("all")
    print(f"  -> {OVERLAY_DIR}/detect_{METHOD_DIRS[method]}.png")

save_json = os.path.join(OVERLAY_DIR, "overlay_info.json")
with open(save_json, "w") as f:
    json.dump(
        {
            "detect_counts": detect_on,
            "methods": methods_on,
            "plot_keys": PLOT_KEYS,
        },
        f,
        indent=2,
    )

print(f"\nDone -> {OVERLAY_DIR}/")
