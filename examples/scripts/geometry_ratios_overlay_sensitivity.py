"""Overlay observable-sensitivity cases (family + USE_* + sampler).

Each of 5 CASES has ``enabled`` plus three knobs:

1. ``family`` — ``ratio`` | ``absolute``
2. observable ``USE_*`` for that family only
3. ``backend`` + ``sampler``
   - ratio: always lenstronomy; sampler in nautilus | emcee | nessai
   - absolute: backend lenstronomy | gwemfish;
     lenstronomy sampler nautilus | emcee | nessai;
     gwemfish sampler nautilus | deriv_approx (no OBS_TAG yet → samples.npz)

Paths for lenstronomy::

    samples_{sampler}_{OBS_TAG}.npz

Flip ``enabled`` to plot a subset (need >= 2 loaded traces).

    uv run python examples/scripts/geometry_ratios_overlay_sensitivity.py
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

CASE_COLORS = {
    "case1": "#0072B2",
    "case2": "#D55E00",
    "case3": "#009E73",
    "case4": "#CC79A7",
    "case5": "#E69F00",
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
    REPO_ROOT, "examples", "outputs", "geometry_ratios_overlay_sensitivity"
)
os.makedirs(OUT_DIR, exist_ok=True)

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
ABS_OBS_NAMES = [
    "td21",
    "td32",
    "td43",
    "dL_eff1",
    "dL_eff2",
    "dL_eff3",
    "dL_eff4",
]

BACKEND_SHORT = {"lenstronomy": "lt", "gwemfish": "gw"}
SAMPLER_SHORT = {
    "nautilus": "nat",
    "nessai": "nes",
    "emcee": "emc",
    "deriv_approx": "der",
}
OBS_TAG_SHORT = {
    "full": "full",
    "mu21_mu31_mu41": "MU",
    "r32_21_r43_21": "R",
    "td21_td32_td43": "TD",
    "dL_eff1_dL_eff2_dL_eff3_dL_eff4": "DLEFF",
}

TRUTHS = {
    "q": 0.5,
    "gamma": 2.0,
    "T_star": 7472713.403790,
    "dL": 15946.706162,
    "y0gw": 0.02,
    "y1gw": 0.00001,
}
CONTOUR_LEVELS = [0.95]

# Seed: case1–3 ratio MU / R / full (exist on disk); case4–5 abs templates off.
CASES = {
    "case1": {
        "enabled": True,
        "family": "ratio",
        "USE_R32_21": True,
        "USE_R43_21": False,
        "USE_MU21": False,
        "USE_MU31": False,
        "USE_MU41": False,
        "USE_TD21": False,
        "USE_TD32": False,
        "USE_TD43": False,
        "USE_DLEFF1": False,
        "USE_DLEFF2": False,
        "USE_DLEFF3": False,
        "USE_DLEFF4": False,
        "backend": "lenstronomy",
        "sampler": "nautilus",
    },
    "case2": {
        "enabled": False,
        "family": "ratio",
        "USE_R32_21": False,
        "USE_R43_21": True,
        "USE_MU21": False,
        "USE_MU31": False,
        "USE_MU41": False,
        "USE_TD21": False,
        "USE_TD32": False,
        "USE_TD43": False,
        "USE_DLEFF1": False,
        "USE_DLEFF2": False,
        "USE_DLEFF3": False,
        "USE_DLEFF4": False,
        "backend": "lenstronomy",
        "sampler": "nautilus",
    },
    "case3": {
        "enabled": False,
        "family": "ratio",
        "USE_R32_21": True,
        "USE_R43_21": True,
        "USE_MU21": False,
        "USE_MU31": False,
        "USE_MU41": False,
        "USE_TD21": False,
        "USE_TD32": False,
        "USE_TD43": False,
        "USE_DLEFF1": False,
        "USE_DLEFF2": False,
        "USE_DLEFF3": False,
        "USE_DLEFF4": False,
        "backend": "lenstronomy",
        "sampler": "nautilus",
    },
    "case4": {
        "enabled": False,
        "family": "absolute",
        "USE_R32_21": False,
        "USE_R43_21": False,
        "USE_MU21": True,
        "USE_MU31": True,
        "USE_MU41": True,
        "USE_TD21": True,
        "USE_TD32": True,
        "USE_TD43": True,
        "USE_DLEFF1": False,
        "USE_DLEFF2": False,
        "USE_DLEFF3": False,
        "USE_DLEFF4": False,
        "backend": "lenstronomy",
        "sampler": "nautilus",
    },
    "case5": {
        "enabled": False,
        "family": "absolute",
        "USE_R32_21": False,
        "USE_R43_21": False,
        "USE_MU21": True,
        "USE_MU31": True,
        "USE_MU41": True,
        "USE_TD21": True,
        "USE_TD32": True,
        "USE_TD43": True,
        "USE_DLEFF1": True,
        "USE_DLEFF2": True,
        "USE_DLEFF3": True,
        "USE_DLEFF4": True,
        "backend": "lenstronomy",
        "sampler": "nautilus",
    },
}


def obs_tag(obs_names, use_map):
    active = [k for k in obs_names if use_map[k]]
    if not active:
        raise SystemExit("no observables enabled for this family (all USE_*=False)")
    if len(active) == len(obs_names):
        return "full"
    return "_".join(active)


def short_obs_tag(tag):
    if tag is None:
        return None
    return OBS_TAG_SHORT.get(tag, tag)


def case_label(backend, sampler, tag):
    b = BACKEND_SHORT[backend]
    s = SAMPLER_SHORT[sampler]
    if tag is None:
        return f"{b}/{s}"
    return f"{b}/{s}/{short_obs_tag(tag)}"


def overlay_stem(labels):
    return "__vs__".join(lab.replace("/", "_") for lab in labels)


def ratio_use_map(cfg):
    return {
        "r32_21": cfg["USE_R32_21"],
        "r43_21": cfg["USE_R43_21"],
        "mu21": cfg["USE_MU21"],
        "mu31": cfg["USE_MU31"],
        "mu41": cfg["USE_MU41"],
    }


def abs_use_map(cfg):
    return {
        "td21": cfg["USE_TD21"],
        "td32": cfg["USE_TD32"],
        "td43": cfg["USE_TD43"],
        "dL_eff1": cfg["USE_DLEFF1"],
        "dL_eff2": cfg["USE_DLEFF2"],
        "dL_eff3": cfg["USE_DLEFF3"],
        "dL_eff4": cfg["USE_DLEFF4"],
    }


def resolve_case(name, cfg):
    family = cfg["family"]
    backend = cfg["backend"]
    sampler = cfg["sampler"]

    if family not in ("ratio", "absolute"):
        raise SystemExit(f"{name}: family={family!r}; use 'ratio' or 'absolute'")
    if family == "ratio":
        backend = "lenstronomy"
    if backend not in ("lenstronomy", "gwemfish"):
        raise SystemExit(
            f"{name}: backend={backend!r}; use 'lenstronomy' or 'gwemfish'"
        )
    if family == "ratio" and backend != "lenstronomy":
        raise SystemExit(f"{name}: ratio family requires backend='lenstronomy'")
    if backend == "lenstronomy" and sampler not in ("nautilus", "emcee", "nessai"):
        raise SystemExit(
            f"{name}: lenstronomy sampler={sampler!r}; "
            "use nautilus | emcee | nessai"
        )
    if backend == "gwemfish" and sampler not in ("nautilus", "deriv_approx"):
        raise SystemExit(
            f"{name}: gwemfish sampler={sampler!r}; use nautilus | deriv_approx"
        )
    if family == "ratio" and backend == "gwemfish":
        raise SystemExit(f"{name}: gwemfish has no ratio OBS_TAG path")

    if family == "ratio":
        tag = obs_tag(RATIO_OBS_NAMES, ratio_use_map(cfg))
        path = os.path.join(RATIO_ROOT, sampler, f"samples_{sampler}_{tag}.npz")
        rename = None
        kind = "geometry"
        label = case_label(backend, sampler, tag)
    elif backend == "lenstronomy":
        tag = obs_tag(ABS_OBS_NAMES, abs_use_map(cfg))
        path = os.path.join(LS_ABS_ROOT, sampler, f"samples_{sampler}_{tag}.npz")
        rename = None
        kind = "absolute"
        label = case_label(backend, sampler, tag)
    else:
        tag = None
        if sampler == "nautilus":
            path = os.path.join(GW_ROOT, "nautilus_source", "samples.npz")
        else:
            path = os.path.join(GW_ROOT, "deriv_approx_source", "samples.npz")
        rename = GW_RENAME_ABS
        kind = "absolute"
        label = case_label(backend, sampler, tag)

    return label, path, rename, kind, tag, family, backend, sampler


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
print("  geometry_ratios_overlay_sensitivity")
print("=" * 72)

rng = np.random.default_rng(0)
loaded = []
summary = {"cases": {}}

for name, cfg in CASES.items():
    if not cfg["enabled"]:
        print(f"  skip {name}: enabled=False")
        continue
    label, path, rename, kind, tag, family, backend, sampler = resolve_case(
        name, cfg
    )
    color = CASE_COLORS[name]
    if not os.path.exists(path):
        print(f"  skip {name} ({label}): no samples at {path}")
        summary["cases"][name] = {
            "enabled": True,
            "loaded": False,
            "label": label,
            "path": path,
            "tag": tag,
            "family": family,
            "backend": backend,
            "sampler": sampler,
        }
        continue
    raw, weights = load_samples(path)
    keys_here = available_keys(raw, rename, kind)
    loaded.append(
        (name, label, raw, weights, rename, color, path, keys_here, kind)
    )
    summary["cases"][name] = {
        "enabled": True,
        "loaded": True,
        "label": label,
        "path": path,
        "tag": tag,
        "family": family,
        "backend": backend,
        "sampler": sampler,
        "keys": keys_here,
    }
    print(f"  load {name} ({label}): {path}  keys={keys_here}")

if len(loaded) < 2:
    raise SystemExit(
        f"need >= 2 enabled cases with samples (got {len(loaded)}). "
        "Flip enabled and/or family/USE_*/sampler to match existing samples_* files."
    )

shared = set(loaded[0][7])
for _name, _label, _raw, _w, _ren, _c, _p, keys_here, _kind in loaded[1:]:
    shared &= set(keys_here)
if not shared:
    raise SystemExit("no shared parameter keys across selected cases")

all_absolute = all(kind == "absolute" for *_rest, kind in loaded)
preferred = ABSOLUTE_KEYS if all_absolute else GEOMETRY_KEYS
PLOT_KEYS = [k for k in preferred if k in shared]
if not PLOT_KEYS:
    PLOT_KEYS = [k for k in ABSOLUTE_KEYS + GEOMETRY_KEYS if k in shared]

print(f"  overlay keys: {PLOT_KEYS}  (all_absolute={all_absolute})")

active = []
for name, label, raw, weights, rename, color, path, _keys, _kind in loaded:
    sel = to_selected(raw, rename, PLOT_KEYS)
    eq = equal_weight(sel, weights, rng)
    active.append((name, label, eq, sel, weights, color, path))

print(f"\n  16/50/84% ({', '.join(PLOT_KEYS)}):")
for name, label, _eq, sel, weights, _color, path in active:
    summary["cases"][name]["quantiles"] = {}
    parts = []
    for k in PLOT_KEYS:
        q = quantiles(sel[k], weights)
        summary["cases"][name]["quantiles"][k] = {
            "q16": q[0],
            "q50": q[1],
            "q84": q[2],
        }
        parts.append(f"{k}=[{q[0]:.4g}, {q[1]:.4g}, {q[2]:.4g}]")
    print(f"    {name} ({label}): " + "  ".join(parts))

summary["plot_keys"] = PLOT_KEYS
summary["all_absolute"] = all_absolute

stem = overlay_stem([label for _n, label, _eq, _sel, _w, _c, _p in active])
summary["stem"] = stem
out_png = os.path.join(OUT_DIR, f"overlay_{stem}.png")
out_json = os.path.join(OUT_DIR, f"summary_{stem}.json")
with open(out_json, "w") as f:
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
print(f"  output stem: {stem}")

figs = plot_multi_comparison_corner(
    [eq for _n, _lab, eq, _sel, _w, _c, _p in active],
    {"params": PLOT_KEYS},
    labels=[label for _n, label, _eq, _sel, _w, _c, _p in active],
    colors=[color for _n, _lab, _eq, _sel, _w, color, _p in active],
    truths_dict={"params": truths_plot},
    param_ranges=param_ranges,
    save_path=None,
    **corner_kw,
)
for fig in figs:
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            for text in leg.get_texts():
                text.set_fontsize(7)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    print(f"Saved: {out_png}")
plt.close("all")

print(f"\nDone ({len(active)} cases) -> {out_png}")
print(f"  summary -> {out_json}")
print(f"  keys={PLOT_KEYS}  AXIS_LIMITS={AXIS_LIMITS}  OVERLAY_STYLE={OVERLAY_STYLE}")
