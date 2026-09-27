"""GW-only detected-subset reconstruction on the geometry-ratios absolute quad.

Same truth as examples/scripts/geometry_ratios_gwemfish_absolute.py (EPL+SHEAR,
q=0.5, phi=30 deg, source (0.02, 1e-5) -> 4 images). gamma and shear are fixed.
N_DETECT = 4 / 3 / 2 keeps the first N arriving images by inflating unused
error_scales slots (does not call prune_gw_images).

    uv run python GRF-analysis/sie_gw_only.py
"""

import copy
import json
import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=20")

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import scienceplots  # noqa: F401
from lenstronomy.Util.param_util import phi_q2_ellipticity

from gwemfish import (
    make_default_cfg,
    plot_system_observation,
    run_inference,
    setup_em_observation,
    setup_gw_observation,
)
from gwemfish.corner_plot_utils import plot_custom_params, plot_multi_comparison_corner
from gwemfish.data_sim import compute_gw_from_images
from gwemfish.fisher import invert_fisher_matrix
import gwemfish.nautilus_jit_cores as nautilus_jit_cores
import gwemfish.nautilus_source_inference as nautilus_source_inference

if "science" in plt.style.available:
    plt.style.use(["science", "ieee", "high-vis"])
plt.rcParams["text.usetex"] = False

HERE = os.path.abspath(os.path.dirname(__file__))
OUT_ROOT = os.path.join(HERE, "outputs")

# ===================== SWITCHES =====================
RUN_DETECT_4 = False
RUN_DETECT_3 = True
RUN_DETECT_2 = False
RUN_FISHER_SOURCE = True
RUN_DERIV_APPROX_SOURCE = True
RUN_NAUTILUS_SOURCE = True
NAUTILUS_RESUME = False
NAUTILUS_PRIOR_MODE = "manual"  # "fisher_h0" | "manual"
NAUTILUS_SIGMA_SPAN = 2.0
POOL = 4

NAUTILUS_NLIVE = 2000
NAUTILUS_NEFF = 5000
NAUTILUS_NLIKE_MAX = 500_000

# ===================== TRUTH (geometry_ratios_gwemfish_absolute) =====================
LENS_Q = 0.5
LENS_PHI_DEG = 30.0
Y0_TRUTH = 0.02
Y1_TRUTH = 0.00001
SIGMA_TD = 0.001
SIGMA_DL_EFF = 0.1
MASK_UNUSED = 1e10

Y0_LO, Y0_HI = -0.06, 0.06
Y1_LO, Y1_HI = -0.06, 0.06

CORNER_PARAMS = ["lens0_q", "T_star", "dL", "y0gw", "y1gw"]
PARAM_RANGES = {
    "lens0_q": (0.2, 0.9),
    "T_star": (2e6, 2.5e7),
    "dL": (5e3, 3.5e4),
    "y0gw": (Y0_LO, Y0_HI),
    "y1gw": (Y1_LO, Y1_HI),
}
CORNER_2D = {
    "levels": (0.68, 0.95),
    "fill_contours": True,
    "plot_density": False,
    "plot_datapoints": False,
    "hist_kwargs": {"density": True},
}

METHOD_COLORS = {
    "fisher-source": "C4",
    "deriv-approx-source": "C3",
    "nautilus-source": "C1",
}
METHOD_DIRS = {
    "fisher-source": "fisher_source",
    "deriv-approx-source": "deriv_approx_source",
    "nautilus-source": "nautilus_source",
}


def to_serializable(obj):
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    return str(obj)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(to_serializable(data), f, indent=2)


def save_samples(path, samples):
    np.savez(path, **{k: np.asarray(v) for k, v in samples.items()})


def samples_finite(samples):
    for key, val in samples.items():
        if key == "weights":
            continue
        if not np.isfinite(np.asarray(val)).all():
            return False
    return True


def plot_method_corner(samples, truths, method_dir):
    params = [p for p in CORNER_PARAMS if p in samples]
    kw = dict(CORNER_2D)
    if "weights" in samples:
        kw["weights"] = np.asarray(samples["weights"])
    plot_custom_params(
        samples=samples,
        params_to_plot=params,
        truths=truths,
        save_path=os.path.join(method_dir, "source_posterior_combined.png"),
        **kw,
    )


def apply_fisher_h0_priors(ctx, span):
    keys = ctx["likelihood"]["keys_to_include"]
    u0 = np.asarray(ctx["likelihood"]["u0"])
    H0 = np.asarray(ctx["fisher"]["H0"])
    regularize = bool((ctx.get("cfg") or {}).get("inference", {}).get("regularize", False))
    cov = np.asarray(invert_fisher_matrix(-H0, regularize=regularize))
    sigmas = np.sqrt(np.diag(cov))

    for i, key in enumerate(keys):
        sig = float(sigmas[i])
        if not np.isfinite(sig) or sig <= 0:
            print(f"  Nautilus prior {key}: skip (sigma={sig}) — keep existing prior")
            continue
        mu = float(u0[i])
        lo = mu - span * sig
        hi = mu + span * sig
        ctx["cfg"]["priors"][key] = dist.Uniform(lo, hi)
        print(f"  Nautilus prior {key}: Uniform({lo:.4g}, {hi:.4g})  [mu={mu:.4g}, sigma={sig:.4g}]")


def detect_error_scales(n_detect):
    if n_detect not in (2, 3, 4):
        raise ValueError(f"n_detect must be 2, 3, or 4, got {n_detect}")
    sig_td = np.full(3, MASK_UNUSED, dtype=float)
    sig_td[: n_detect - 1] = SIGMA_TD
    sig_dl = np.full(4, MASK_UNUSED, dtype=float)
    sig_dl[:n_detect] = SIGMA_DL_EFF
    return sig_td, sig_dl


def gw_loglike_core_array(lens_gw, gw_obs, error_scales):
    """Same as nautilus_jit_cores.gw_loglike_core but sigma_* may be arrays."""
    sigma_td_frac = np.asarray(error_scales.get("sigma_td", 0.3), dtype=float)
    sigma_dL_frac = np.asarray(error_scales.get("sigma_dL_eff", 0.3), dtype=float)
    td_floor = float(error_scales.get("sigma_td_floor", 1.0))
    key = (
        "gw-array",
        id(lens_gw),
        id(gw_obs),
        tuple(sigma_td_frac.ravel()),
        tuple(sigma_dL_frac.ravel()),
        td_floor,
    )
    if key in nautilus_jit_cores.CACHE:
        return nautilus_jit_cores.CACHE[key][0]

    obs_td = jnp.array(gw_obs["time_delays"])
    obs_dL_eff = jnp.array(gw_obs["dL_eff"])
    sigma_td = jnp.maximum(td_floor, jnp.asarray(sigma_td_frac) * obs_td)
    sigma_dL_eff = jnp.asarray(sigma_dL_frac) * obs_dL_eff

    @jax.jit
    def core(x_pos, y_pos, kwargs_lens, T_star, dL):
        _, model_td, _, model_dL_eff, _, _, _, _ = compute_gw_from_images(
            x_pos, y_pos, kwargs_lens, lens_gw, T_star, dL
        )
        return (
            nautilus_jit_cores.normal_logpdf(model_td, obs_td, sigma_td)
            + nautilus_jit_cores.normal_logpdf(model_dL_eff, obs_dL_eff, sigma_dL_eff)
        )

    nautilus_jit_cores.CACHE[key] = (core, lens_gw, gw_obs)
    return core


nautilus_jit_cores.gw_loglike_core = gw_loglike_core_array
nautilus_source_inference.gw_loglike_core = gw_loglike_core_array

CFG = make_default_cfg()
CFG["use_parameter_layout"] = True
CFG["lens_mass_parametrization"] = "q_phi"
CFG["lens"]["kwargs_lens"] = copy.deepcopy(CFG["lens"]["kwargs_lens"])
e1, e2 = phi_q2_ellipticity(np.deg2rad(LENS_PHI_DEG), LENS_Q)
CFG["lens"]["kwargs_lens"][0]["e1"] = float(e1)
CFG["lens"]["kwargs_lens"][0]["e2"] = float(e2)
CFG["gw"]["n_images"] = 4
CFG["gw"]["source_box_half_width"] = 0.4
CFG["gw"]["source_pos"] = (Y0_TRUTH, Y1_TRUTH)
CFG["gw"]["solver_params"]["backend"] = "helens"
CFG["gw"]["error_scales"]["sigma_td"] = SIGMA_TD
CFG["gw"]["error_scales"]["sigma_dL_eff"] = SIGMA_DL_EFF
CFG["em"]["kwargs_source"][0]["center_x"] = float(Y0_TRUTH)
CFG["em"]["kwargs_source"][0]["center_y"] = float(Y1_TRUTH)
CFG["inference"]["num_chains"] = 4
CFG["inference"]["num_samples"] = 2000
CFG["inference"]["num_warmup"] = 1000
CFG["inference"]["diagnostics"] = "warn"
CFG["nautilus"] = {
    "n_live": NAUTILUS_NLIVE,
    "n_eff": NAUTILUS_NEFF,
    "n_like_max": NAUTILUS_NLIKE_MAX,
    "resume": NAUTILUS_RESUME,
    "prior_check": True,
    "verbose": True,
    "pool": POOL,
    "jit": True,
}
CFG["output"]["output_dir"] = OUT_ROOT


if __name__ == "__main__":
    os.makedirs(OUT_ROOT, exist_ok=True)
    detect_counts = [
        n
        for n, flag in [(4, RUN_DETECT_4), (3, RUN_DETECT_3), (2, RUN_DETECT_2)]
        if flag
    ]
    active_methods = [
        name
        for name, flag in [
            ("fisher-source", RUN_FISHER_SOURCE),
            ("deriv-approx-source", RUN_DERIV_APPROX_SOURCE),
            ("nautilus-source", RUN_NAUTILUS_SOURCE),
        ]
        if flag
    ]
    print("=" * 72)
    print("  GRF-analysis sie_gw_only (first-N arriving, gamma fixed)")
    print(f"  q={LENS_Q} phi={LENS_PHI_DEG} deg  source=({Y0_TRUTH}, {Y1_TRUTH})")
    print(f"  detect={detect_counts}  methods={active_methods}")
    print(f"  out root: {OUT_ROOT}")
    print("=" * 72)

    ctx0 = setup_em_observation(cfg=CFG)
    ctx0 = setup_gw_observation(ctx0, cfg=ctx0["cfg"])
    if int(ctx0["n_images"]) != 4:
        raise RuntimeError(
            f"expected 4 GW images at source ({Y0_TRUTH}, {Y1_TRUTH}), "
            f"got {ctx0['n_images']}"
        )
    truth_params = ctx0["truth_params"]
    src = ctx0["cfg"]["gw"]["source_pos"]
    print(f"Simulated {ctx0['n_images']} GW images.")

    plot_system_observation(
        ctx0,
        cfg={
            "output": {
                "output_dir": OUT_ROOT,
                "save_system_plot_path": "system_observation.png",
            }
        },
    )
    plt.close("all")

    priors = {
        "lens1_gamma1": float(truth_params["lens1_gamma1"]),
        "lens1_gamma2": float(truth_params["lens1_gamma2"]),
        "lens1_ra_0": float(truth_params["lens1_ra_0"]),
        "lens1_dec_0": float(truth_params["lens1_dec_0"]),
        "lens0_theta_E": float(truth_params["lens0_theta_E"]),
        "lens0_center_x": float(truth_params["lens0_center_x"]),
        "lens0_center_y": float(truth_params["lens0_center_y"]),
        "lens0_phi": float(truth_params["lens0_phi"]),
        "lens0_gamma": float(truth_params["lens0_gamma"]),
        "T_star": dist.Uniform(2e6, 2.5e7),
        "dL": dist.Uniform(5e3, 3.5e4),
        "lens0_q": dist.Uniform(0.2, 0.9),
        "y0gw": dist.Uniform(Y0_LO, Y0_HI),
        "y1gw": dist.Uniform(Y1_LO, Y1_HI),
    }

    for n_detect in detect_counts:
        detect_dir = os.path.join(OUT_ROOT, f"{n_detect}detect")
        os.makedirs(detect_dir, exist_ok=True)
        sig_td, sig_dl = detect_error_scales(n_detect)
        ctx = copy.deepcopy(ctx0)
        ctx["cfg"]["priors"] = dict(priors)
        ctx["cfg"]["gw"]["source_plane_bounds"] = {
            "y0gw": (Y0_LO, Y0_HI),
            "y1gw": (Y1_LO, Y1_HI),
        }
        ctx["cfg"]["gw"]["error_scales"]["sigma_td"] = sig_td
        ctx["cfg"]["gw"]["error_scales"]["sigma_dL_eff"] = sig_dl
        err_cfg = {
            "sigma_td": sig_td,
            "sigma_dL_eff": sig_dl,
        }
        print(f"\n===== N_DETECT={n_detect}  sigma_td={sig_td}  sigma_dL={sig_dl} =====")
        save_json(
            {
                "n_detect": n_detect,
                "n_images": 4,
                "sigma_td": sig_td,
                "sigma_dL_eff": sig_dl,
                "source_pos": list(src),
                "lens_q": LENS_Q,
                "lens_phi_deg": LENS_PHI_DEG,
                "gamma_fixed": True,
            },
            os.path.join(detect_dir, "run_info.json"),
        )

        samples_by_method = {}
        truths_by_method = {}

        if RUN_FISHER_SOURCE:
            print("\n--- GW-only: fisher-source ---\n")
            method_dir = os.path.join(detect_dir, METHOD_DIRS["fisher-source"])
            os.makedirs(method_dir, exist_ok=True)
            samples, truths = run_inference(
                ctx,
                mode="GW-only",
                method="fisher-source",
                cfg={
                    "priors": priors,
                    "gw": {"error_scales": err_cfg},
                    "output": {
                        "output_dir": method_dir,
                        "json_tag": "fisher_source",
                    },
                },
            )
            truths.setdefault("y0gw", float(src[0]))
            truths.setdefault("y1gw", float(src[1]))
            save_samples(os.path.join(method_dir, "samples.npz"), samples)
            if samples_finite(samples):
                plot_method_corner(samples, truths, method_dir)
                plt.close("all")
                samples_by_method["fisher-source"] = samples
                truths_by_method["fisher-source"] = truths
            else:
                print("  skip fisher-source corner: non-finite samples (degenerate Fisher)")
            print(f"  -> {method_dir}")

        if RUN_DERIV_APPROX_SOURCE:
            print("\n--- GW-only: deriv-approx-source ---\n")
            method_dir = os.path.join(detect_dir, METHOD_DIRS["deriv-approx-source"])
            os.makedirs(method_dir, exist_ok=True)
            samples, truths = run_inference(
                ctx,
                mode="GW-only",
                method="deriv-approx-source",
                cfg={
                    "priors": priors,
                    "gw": {"error_scales": err_cfg},
                    "output": {
                        "output_dir": method_dir,
                        "json_tag": "deriv_approx_source",
                    },
                    "inference": {"informed": True},
                },
            )
            truths.setdefault("y0gw", float(src[0]))
            truths.setdefault("y1gw", float(src[1]))
            save_samples(os.path.join(method_dir, "samples.npz"), samples)
            if samples_finite(samples):
                plot_method_corner(samples, truths, method_dir)
                plt.close("all")
                samples_by_method["deriv-approx-source"] = samples
                truths_by_method["deriv-approx-source"] = truths
            else:
                print("  skip deriv-approx-source corner: non-finite samples")
            print(f"  -> {method_dir}")

        if RUN_NAUTILUS_SOURCE:
            if NAUTILUS_PRIOR_MODE == "fisher_h0":
                if "fisher" not in ctx or "likelihood" not in ctx:
                    print("\n--- Precursor fisher-source for H0 (nautilus only) ---\n")
                    run_inference(
                        ctx,
                        mode="GW-only",
                        method="fisher-source",
                        cfg={
                            "priors": priors,
                            "gw": {"error_scales": err_cfg},
                            "output": {
                                "output_dir": detect_dir,
                                "json_tag": "fisher_source_h0_precursor",
                            },
                        },
                    )
                print(f"\n--- Nautilus priors from Fisher H0 (span={NAUTILUS_SIGMA_SPAN}) ---\n")
                apply_fisher_h0_priors(ctx, NAUTILUS_SIGMA_SPAN)
            elif NAUTILUS_PRIOR_MODE == "manual":
                print("\n--- Nautilus manual priors ---\n")
                ctx["cfg"]["priors"] = dict(priors)
                ctx["cfg"]["gw"]["source_plane_bounds"] = {
                    "y0gw": (Y0_LO, Y0_HI),
                    "y1gw": (Y1_LO, Y1_HI),
                }
            else:
                raise ValueError(f"unknown NAUTILUS_PRIOR_MODE={NAUTILUS_PRIOR_MODE!r}")

            method_dir = os.path.join(detect_dir, METHOD_DIRS["nautilus-source"])
            os.makedirs(method_dir, exist_ok=True)
            checkpoint = os.path.join(method_dir, "nautilus_checkpoint.hdf5")
            print(f"\n--- GW-only: nautilus-source (resume={NAUTILUS_RESUME}) ---\n")
            samples, truths = run_inference(
                ctx,
                mode="GW-only",
                method="nautilus-source",
                cfg={
                    "priors": ctx["cfg"]["priors"],
                    "gw": {"error_scales": err_cfg},
                    "nautilus": {
                        "filepath": checkpoint,
                        "resume": NAUTILUS_RESUME,
                        "prior_check": True,
                        "pool": POOL,
                        "jit": True,
                    },
                    "output": {
                        "output_dir": method_dir,
                        "json_tag": "nautilus_source",
                    },
                },
            )
            truths.setdefault("y0gw", float(src[0]))
            truths.setdefault("y1gw", float(src[1]))
            n = min(
                len(np.asarray(v))
                for k, v in samples.items()
                if k != "weights"
            )
            if n < 100:
                raise RuntimeError(
                    f"nautilus returned {n} samples — hit n_like_max during exploration"
                )
            save_samples(os.path.join(method_dir, "samples.npz"), samples)
            if samples_finite(samples):
                plot_method_corner(samples, truths, method_dir)
                plt.close("all")
                samples_by_method["nautilus-source"] = samples
                truths_by_method["nautilus-source"] = truths
            else:
                print("  skip nautilus-source corner: non-finite samples")
            print(f"  -> {method_dir}")

        methods = tuple(samples_by_method.keys())
        if len(methods) < 2:
            print(f"skip comparison: need >=2 methods (have {len(methods)})")
            continue
        shared = [p for p in CORNER_PARAMS if all(p in samples_by_method[m] for m in methods)]
        if len(shared) < 2:
            print("skip comparison: fewer than 2 shared corner parameters")
            continue
        flat_truths = {}
        for t in truths_by_method.values():
            flat_truths.update(t)
        flat_truths.setdefault("y0gw", float(src[0]))
        flat_truths.setdefault("y1gw", float(src[1]))
        plot_multi_comparison_corner(
            [samples_by_method[m] for m in methods],
            {"all": shared},
            labels=list(methods),
            colors=[METHOD_COLORS[m] for m in methods],
            truths_dict={"all": {p: float(flat_truths[p]) for p in shared if p in flat_truths}},
            param_ranges={p: PARAM_RANGES[p] for p in shared if p in PARAM_RANGES},
            save_path=os.path.join(detect_dir, "comparison_{group_name}.png"),
            **CORNER_2D,
        )
        plt.close("all")
        print(f"Comparison saved under {detect_dir}/comparison_*.png")

    print(f"\nDone. Outputs under {OUT_ROOT}/")
