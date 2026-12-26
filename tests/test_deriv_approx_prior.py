"""deriv-approx must count the prior once.

The Taylor expansion is of likelihood * prior, and the approximate model samples
from the prior as well. Without taking the prior out of the expansion, a parameter
the data cannot constrain comes out sqrt(2) too narrow.

At second order with Gaussian priors the approximate posterior is exactly a
Gaussian of covariance inv(-H0), so the right widths are known without running a
reference sampler.

Run: pytest tests/test_deriv_approx_prior.py
"""

import copy

import numpy as np
import numpyro.distributions as dist
import pytest

from gwemfish import make_default_cfg, run_inference, setup_em_observation, setup_gw_observation

# 4000 near-independent draws give the width to about 2%; double counting shifts it by 29%.
WIDTH_TOL = 0.08


@pytest.fixture(scope="module")
def ctx():
    cfg = make_default_cfg()
    cfg["use_parameter_layout"] = True
    cfg["gw"]["n_images"] = 4
    cfg["gw"]["source_pos"] = (0.02, 0.01)
    cfg["gw"]["solver_params"]["backend"] = "jaxtronomy"
    cfg["gw"]["solver_params"]["jaxtronomy"]["solver"] = "analytical"
    # Errors this large leave the GW-only parameters to their priors.
    cfg["gw"]["error_scales"] = {"sigma_td": 10.0, "sigma_dL_eff": 10.0}
    ctx = setup_em_observation(cfg=cfg)
    return setup_gw_observation(ctx, cfg=ctx["cfg"])


def fixed_at_truth(ctx, mode, method):
    """cfg['priors'] pinning every parameter this mode and method would sample."""
    probe = copy.copy(ctx)
    run_inference(probe, mode=mode, method=method.replace("deriv-approx", "fisher"),
                  cfg={"inference": {"n_fisher_samples": 10, "regularize": True}})
    point = probe["likelihood"]["input_params"]
    return {k: float(point[k]) for k in probe["likelihood"]["keys_to_include"]}


def widths(ctx, mode, method, free_priors):
    """(expected, sampled) standard deviation of each free parameter."""
    run_ctx = copy.copy(ctx)
    priors = {**fixed_at_truth(ctx, mode, method), **free_priors}
    samples, _ = run_inference(run_ctx, mode=mode, method=method, cfg={
        "priors": priors,
        "inference": {"num_warmup": 500, "num_samples": 4000, "num_chains": 1}})
    keys = run_ctx["likelihood"]["keys_to_include"]
    assert set(keys) == set(free_priors)
    cov = np.linalg.inv(-np.asarray(run_ctx["fisher"]["H0"]))
    return np.sqrt(np.diag(cov)), np.array([np.std(samples[k]) for k in keys])


@pytest.mark.parametrize("mode, method, sigma_gamma", [
    ("GW-only", "deriv-approx-source", 0.02),
    ("GW-only", "deriv-approx", 0.002),
    ("EM-only", "deriv-approx", 0.0005),
    ("EM+GW", "deriv-approx-source", 0.0005),
    ("EM+GW", "deriv-approx", 0.0005),
])
def test_tight_prior_counts_once(ctx, mode, method, sigma_gamma):
    expected, sampled = widths(ctx, mode, method, {
        "lens0_gamma": dist.Normal(2.0, sigma_gamma)})
    assert sampled == pytest.approx(expected, rel=WIDTH_TOL)


def test_unconstrained_parameter_returns_its_prior(ctx):
    """The original symptom: gamma = 2 +- 0.02 came back as 0.014."""
    _, sampled = widths(ctx, "GW-only", "deriv-approx-source", {
        "lens0_gamma": dist.Normal(2.0, 0.02)})
    assert sampled[0] == pytest.approx(0.02, rel=WIDTH_TOL)


def test_flat_prior_leaves_expansion_alone(ctx):
    expected, sampled = widths(ctx, "EM-only", "deriv-approx", {
        "lens0_gamma": dist.Uniform(1.5, 2.5)})
    assert sampled == pytest.approx(expected, rel=WIDTH_TOL)
