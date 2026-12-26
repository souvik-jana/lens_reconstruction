"""Overlay with method switches + observable-subset tags (finds matching samples).

Same method RUN_* switches as geometry_ratios_overlay.py, plus USE_* flags that
match geometry_ratios_lenstronomy.py / geometry_ratios_lenstronomy_absolute.py.
Ratio and lenstronomy-absolute paths are built as::

    samples_{sampler}_{OBS_TAG}.npz

where OBS_TAG is ``full`` if every observable for that family is on, else the
underscore-joined active names (e.g. ``mu21_mu31_mu41``, ``td21_td32_td43``).

gwemfish absolute still uses ``samples.npz`` (no OBS_TAG in that script yet).

    uv run python examples/scripts/geometry_ratios_overlay_obs.py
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

COLOR = {
    "lenstronomy_emcee": "#56B4E9",
    "lenstronomy_nautilus": "#0072B2",
    "lenstronomy_nessai": "#F0E442",
    "lenstronomy_absolute_emcee": "#0072B2",
    "lenstronomy_absolute_nautilus": "#D55E00",
    "lenstronomy_absolute_nessai": "#009E73",
    "gwemfish_deriv_approx": "#CC79A7",
    "gwemfish_nautilus": "#000000",
}

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RATIO_ROOT = os.path.join(
    REPO_ROOT, "examples", "outputs", "geometry_ratios_lenstronomy"
)
LS_ABS_ROOT = os.path.join(
    REPO_ROOT, "examples", "outputs", "geometry_ratios_lenstronomy_absolute"
)
GW_ROOT = os.path.join(
    REPO_ROOT, "examples", "outputs", "geometry_ratios_gwemfish_absolute"
)
OUT_DIR = os.path.join(
    REPO_ROOT, "examples", "outputs", "geometry_ratios_overlay_obs"
)
os.makedirs(OUT_DIR, exist_ok=True)

# ===================== METHOD SWITCHES =====================
RUN_LENSTRONOMY_EMCEE = False
RUN_LENSTRONOMY_NAUTILUS = True
RUN_LENSTRONOMY_NESSAI = False

RUN_LENSTRONOMY_ABSOLUTE_EMCEE = False
RUN_LENSTRONOMY_ABSOLUTE_NAUTILUS = True
RUN_LENSTRONOMY_ABSOLUTE_NESSAI = False

RUN_GWEMFISH_DERIV_APPROX = False
RUN_GWEMFISH_NAUTILUS = True

# ===================== RATIO OBSERVABLES (geometry_ratios_lenstronomy) =====================
USE_R32_21 = False
USE_R43_21 = False
USE_MU21 = True
USE_MU31 = True
USE_MU41 = True

# ===================== ABSOLUTE OBSERVABLES (geometry_ratios_lenstronomy_absolute) =====================
USE_TD21 = True
USE_TD32 = True
USE_TD43 = True
USE_DLEFF1 = True
USE_DLEFF2 = True
USE_DLEFF3 = True
USE_DLEFF4 = True

AXIS_LIMITS = "absolute_prior"  # None | "absolute_prior"
OVERLAY_STYLE = "samples"  # "contours" | "samples"

ABSOLUTE_PRIOR_BOUNDS = {
    "q": (0.3, 0.78),
    "gamma": (1.0, 3.0),
    "T_star": (0.5e6, 1.7e7),
    "dL": (8000.0, 35000.0),
    "y0gw": (-0.07, 0.07),
    "y1gw": (-0.05, 0.05),
}

GEOMETRY_KEYS = ["q", "gamma", "y0gw", "y1gw"]
ABSOLUTE_KEYS = ["q", "gamma", "T_star", "dL", "y0gw", "y1gw"]

GW_RENAME_ABS = {
    "lens0_q": "q",
    "lens0_gamma": "gamma",
    "T_star": "T_star",
    "dL": "dL",
    "y0gw": "y0gw",
    "y1gw": "y1gw",
}

RATIO_OBS_NAMES = ["r32_21", "r43_21", "mu21", "mu31", "mu41"]
RATIO_USE = {
    "r32_21": USE_R32_21,
    "r43_21": USE_R43_21,
    "mu21": USE_MU21,
    "mu31": USE_MU31,
    "mu41": USE_MU41,
}

ABS_OBS_NAMES = [
    "td21",
    "td32",
    "td43",
    "dL_eff1",
    "dL_eff2",
    "dL_eff3",
    "dL_eff4",
]
ABS_USE = {
    "td21": USE_TD21,
    "td32": USE_TD32,
    "td43": USE_TD43,
    "dL_eff1": USE_DLEFF1,
    "dL_eff2": USE_DLEFF2,
    "dL_eff3": USE_DLEFF3,
    "dL_eff4": USE_DLEFF4,
}


def obs_tag(obs_names, use_map):
    active = [k for k in obs_names if use_map[k]]
    if not active:
        raise SystemExit("no observables enabled for this family (all USE_*=False)")
    if len(active) == len(obs_names):
        return "full"
    return "_".join(active)


def samples_path(root, sampler, tag):
    return os.path.join(root, sampler, f"samples_{sampler}_{tag}.npz")


RATIO_TAG = obs_tag(RATIO_OBS_NAMES, RATIO_USE)
ABS_TAG = obs_tag(ABS_OBS_NAMES, ABS_USE)

METHODS = [
    (
        RUN_LENSTRONOMY_EMCEE,
        "lenstronomy_emcee",
        samples_path(RATIO_ROOT, "emcee", RATIO_TAG),
        None,
        COLOR["lenstronomy_emcee"],
        "geometry",
    ),
    (
        RUN_LENSTRONOMY_NAUTILUS,
        "lenstronomy_nautilus",
        samples_path(RATIO_ROOT, "nautilus", RATIO_TAG),
        None,
        COLOR["lenstronomy_nautilus"],
        "geometry",
    ),
    (
        RUN_LENSTRONOMY_NESSAI,
        "lenstronomy_nessai",
        samples_path(RATIO_ROOT, "nessai", RATIO_TAG),
        None,
        COLOR["lenstronomy_nessai"],
        "geometry",
    ),
    (
        RUN_LENSTRONOMY_ABSOLUTE_EMCEE,
        "lenstronomy_absolute_emcee",
        samples_path(LS_ABS_ROOT, "emcee", ABS_TAG),
        None,
        COLOR["lenstronomy_absolute_emcee"],
        "absolute",
    ),
    (
        RUN_LENSTRONOMY_ABSOLUTE_NAUTILUS,
        "lenstronomy_absolute_nautilus",
        samples_path(LS_ABS_ROOT, "nautilus", ABS_TAG),
        None,
        COLOR["lenstronomy_absolute_nautilus"],
        "absolute",
    ),
    (
        RUN_LENSTRONOMY_ABSOLUTE_NESSAI,
        "lenstronomy_absolute_nessai",
        samples_path(LS_ABS_ROOT, "nessai", ABS_TAG),
        None,
        COLOR["lenstronomy_absolute_nessai"],
        "absolute",
    ),
    (
        RUN_GWEMFISH_DERIV_APPROX,
        "gwemfish_deriv_approx",
        os.path.join(GW_ROOT, "deriv_approx_source", "samples.npz"),
        GW_RENAME_ABS,
        COLOR["gwemfish_deriv_approx"],
        "absolute",
    ),
    (
        RUN_GWEMFISH_NAUTILUS,
        "gwemfish_nautilus",
        os.path.join(GW_ROOT, "nautilus_source", "samples.npz"),
        GW_RENAME_ABS,
        COLOR["gwemfish_nautilus"],
        "absolute",
    ),
]

TRUTHS = {
    "q": 0.5,
    "gamma": 2.0,
    "T_star": 7472713.403790,
    "dL": 15946.706162,
    "y0gw": 0.02,
    "y1gw": 0.00001,
}
CONTOUR_LEVELS = [0.95]


def load_samples(path):
    data = np.load(path)
    out = {k: np.asarray(data[k]) for k in data.files if k != "weights"}
    weights = np.asarray(data["weights"]) if "weights" in data.files else None
    return out, weights


def available_keys(samp, rename, kind):
    if rename is None:
        keys = ABSOLUTE_KEYS if kind == "absolute" else GEOMETRY_KEYS
        return [k for k in keys if k in samp]
    out = []
    for src, dst in rename.items():
        if src in samp:
            out.append(dst)
    return out


def to_selected(samp, rename, keys):
    if rename is None:
        return {k: np.asarray(samp[k]).reshape(-1) for k in keys}
    geom = {}
    inv = {dst: src for src, dst in rename.items()}
    for k in keys:
        src = inv.get(k, k)
        if src not in samp:
            raise KeyError(f"missing key {src!r} in samples; have {list(samp)}")
        geom[k] = np.asarray(samp[src]).reshape(-1)
    return geom


def equal_weight(samp, weights, rng, n=None):
    if weights is None:
        return samp
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    n = len(w) if n is None else n
    idx = rng.choice(len(w), size=n, p=w)
    return {k: v[idx] for k, v in samp.items()}


def quantiles(v, weights=None):
    v = np.asarray(v).reshape(-1)
    if weights is None:
        return [float(np.quantile(v, q)) for q in (0.16, 0.5, 0.84)]
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    order = np.argsort(v)
    v_s = v[order]
    cdf = np.cumsum(w[order])
    return [float(np.interp(q, cdf, v_s)) for q in (0.16, 0.5, 0.84)]


print("=" * 72)
print("  geometry_ratios_overlay_obs")
print(f"  ratio OBS_TAG={RATIO_TAG!r}  absolute OBS_TAG={ABS_TAG!r}")
print("=" * 72)

rng = np.random.default_rng(0)
loaded = []

for flag, label, path, rename, color, kind in METHODS:
    if not flag:
        print(f"  skip {label}: switch=False")
        continue
    if not os.path.exists(path):
        print(f"  skip {label}: no samples at {path}")
        continue
    raw, weights = load_samples(path)
    keys_here = available_keys(raw, rename, kind)
    loaded.append((label, raw, weights, rename, color, path, keys_here, kind))
    print(f"  load {label}: {path}  keys={keys_here}")

if len(loaded) < 2:
    raise SystemExit(
        f"need >= 2 methods with samples for overlay (got {len(loaded)}). "
        "Flip method switches and/or USE_* so OBS_TAG matches existing samples_* files."
    )

shared = set(loaded[0][6])
for _label, _raw, _w, _ren, _c, _p, keys_here, _kind in loaded[1:]:
    shared &= set(keys_here)
if not shared:
    raise SystemExit("no shared parameter keys across selected methods")

all_absolute = all(kind == "absolute" for *_rest, kind in loaded)
preferred = ABSOLUTE_KEYS if all_absolute else GEOMETRY_KEYS
PLOT_KEYS = [k for k in preferred if k in shared]
if not PLOT_KEYS:
    PLOT_KEYS = [k for k in ABSOLUTE_KEYS + GEOMETRY_KEYS if k in shared]

print(f"  overlay keys: {PLOT_KEYS}  (all_absolute={all_absolute})")

active = []
summary = {
    "ratio_obs_tag": RATIO_TAG,
    "absolute_obs_tag": ABS_TAG,
    "methods": {},
}
for label, raw, weights, rename, color, path, _keys, _kind in loaded:
    sel = to_selected(raw, rename, PLOT_KEYS)
    eq = equal_weight(sel, weights, rng)
    active.append((label, eq, sel, weights, color, path))

print(f"\n  16/50/84% ({', '.join(PLOT_KEYS)}):")
for label, _eq, sel, weights, _color, path in active:
    summary["methods"][label] = {"path": path, "quantiles": {}}
    parts = []
    for k in PLOT_KEYS:
        q = quantiles(sel[k], weights)
        summary["methods"][label]["quantiles"][k] = {
            "q16": q[0],
            "q50": q[1],
            "q84": q[2],
        }
        parts.append(f"{k}=[{q[0]:.4g}, {q[1]:.4g}, {q[2]:.4g}]")
    print(f"    {label}: " + "  ".join(parts))

with open(os.path.join(OUT_DIR, "geometry_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

truths_plot = {k: TRUTHS[k] for k in PLOT_KEYS if k in TRUTHS}
if AXIS_LIMITS is None:
    param_ranges = None
elif AXIS_LIMITS == "absolute_prior":
    param_ranges = {k: ABSOLUTE_PRIOR_BOUNDS[k] for k in PLOT_KEYS}
else:
    raise SystemExit(
        f"AXIS_LIMITS={AXIS_LIMITS!r}; use None or 'absolute_prior'"
    )
print(f"  axis limits: {AXIS_LIMITS}  ranges={param_ranges}")

if OVERLAY_STYLE == "contours":
    corner_kw = dict(
        hist_kwargs={"density": True},
        levels=CONTOUR_LEVELS,
        plot_datapoints=False,
        plot_density=False,
        plot_contours=True,
        fill_contours=False,
        no_fill_contours=True,
    )
elif OVERLAY_STYLE == "samples":
    corner_kw = dict(
        hist_kwargs={"density": True},
        plot_datapoints=False,
    )
else:
    raise SystemExit(
        f"OVERLAY_STYLE={OVERLAY_STYLE!r}; use 'contours' or 'samples'"
    )
print(f"  overlay style: {OVERLAY_STYLE}")

out_png = os.path.join(OUT_DIR, "overlay_geometry.png")
plot_multi_comparison_corner(
    [eq for _label, eq, _geom, _w, _c, _p in active],
    {"params": PLOT_KEYS},
    labels=[label for label, _eq, _geom, _w, _c, _p in active],
    colors=[color for _label, _eq, _geom, _w, color, _p in active],
    truths_dict={"params": truths_plot},
    param_ranges=param_ranges,
    save_path=out_png,
    **corner_kw,
)
plt.close("all")

print(f"\nDone ({len(active)} methods) -> {out_png}")
print(
    f"  ratio_tag={RATIO_TAG}  abs_tag={ABS_TAG}  "
    f"keys={PLOT_KEYS}  AXIS_LIMITS={AXIS_LIMITS}  OVERLAY_STYLE={OVERLAY_STYLE}"
)
