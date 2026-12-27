"""hmc-informed must hand NUTS the covariance in numpyro's own variables.

NUTS moves in unlimited variables z (log or logit of x, depending on the prior)
and reads a bare matrix in alphabetical parameter order. The Fisher covariance is
in x and in our order, so it has to be converted and labelled.

Run: pytest tests/test_informed_mass_matrix.py
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from gwemfish import make_default_cfg, run_inference, setup_gw_observation
from gwemfish.inference import run_mcmc_informed

# Not alphabetical, one prior of each kind, widths five orders of magnitude apart.
NAMES = ["scale", "offset", "angle", "cut"]
U0 = np.array([500.0, 0.3, 1.2, 0.5])
SIGMA = np.array([10.0, 1e-4, 0.01, 0.002])
CORR = np.array([[1.0, 0.8, 0.0, 0.2],
                 [0.8, 1.0, 0.3, 0.0],
                 [0.0, 0.3, 1.0, -0.5],
                 [0.2, 0.0, -0.5, 1.0]])
COV = CORR * np.outer(SIGMA, SIGMA)
# dz/dx by hand: 1/x, 1, and (hi - lo) / ((x - lo) (hi - x)) for the two limited ones.
SLOPES = np.array([1 / 500.0, 1.0, 2.0 / (0.2 * 1.8), 3.0 / (1.5 * 1.5)])


def model():
    x = jnp.stack([
        numpyro.sample("scale", dist.LogNormal(6.0, 5.0)),
        numpyro.sample("offset", dist.Normal(0.0, 10.0)),
        numpyro.sample("angle", dist.Uniform(1.0, 3.0)),
        numpyro.sample("cut", dist.TruncatedNormal(0.0, 5.0, low=-1.0, high=2.0)),
    ])
    numpyro.factor("loglike", dist.MultivariateNormal(U0, COV).log_prob(x))


def run(order, num_warmup, num_samples, **kwargs):
    H0 = -np.linalg.inv(COV)[np.ix_(order, order)]
    return run_mcmc_informed(model, U0[order], [NAMES[i] for i in order], H0,
                             num_warmup=num_warmup, num_samples=num_samples,
                             num_chains=1, **kwargs)


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 3, 1, 0]], ids=["ours", "alphabetical"])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_nuts_gets_converted_and_labelled_covariance(order, scale):
    # Without warmup the matrix NUTS holds at the end is the one it was given.
    mcmc = run(order, num_warmup=0, num_samples=4, scale=scale)[3]
    (names, matrix), = mcmc.last_state.adapt_state.inverse_mass_matrix.items()
    at = [NAMES.index(k) for k in names]
    expected = scale**2 * (COV * np.outer(SLOPES, SLOPES))[np.ix_(at, at)]
    np.testing.assert_allclose(matrix, expected, rtol=1e-6, atol=1e-15)


def test_samples_well_without_warmup():
    # Only the supplied matrix can make this work: nothing is tuned.
    samples = run([0, 1, 2, 3], num_warmup=0, num_samples=3000)[0]
    draws = np.column_stack([samples[k] for k in NAMES])
    assert draws.std(axis=0) == pytest.approx(SIGMA, rel=0.1)
    assert np.all(np.abs(draws.mean(axis=0) - U0) < 0.15 * SIGMA)
    np.testing.assert_allclose(np.corrcoef(draws.T), CORR, atol=0.1)


@pytest.mark.parametrize("adapt_mass", [True, False])
def test_adapt_mass_decides_whether_our_matrix_survives_warmup(adapt_mass):
    mcmc = run([0, 1, 2, 3], num_warmup=200, num_samples=4, adapt_mass=adapt_mass)[3]
    matrix, = mcmc.last_state.adapt_state.inverse_mass_matrix.values()
    kept = np.allclose(matrix, COV * np.outer(SLOPES, SLOPES), rtol=1e-6, atol=1e-15)
    assert kept is not adapt_mass


# The second is the quiet one: every variance is positive, but one combination of
# the two parameters has a negative variance.
@pytest.mark.parametrize("bad_block", [
    [[-1.0, 0.0], [0.0, 1.0]],
    [[1.0, 2.0], [2.0, 1.0]],
    [[np.nan, 0.0], [0.0, 1.0]],
], ids=["negative-variance", "negative-combination", "nan"])
@pytest.mark.parametrize("adapt_mass", [True, False])
def test_invalid_covariance_stops_the_run(bad_block, adapt_mass):
    cov = np.eye(4)
    cov[:2, :2] = bad_block
    with pytest.raises(ValueError, match="not positive definite"):
        run_mcmc_informed(model, U0, NAMES, -np.linalg.inv(cov), num_warmup=2,
                          num_samples=4, num_chains=1, adapt_mass=adapt_mass)


def test_regularize_still_repairs_an_invalid_covariance():
    cov = COV.copy()
    cov[0, 1] = cov[1, 0] = 2 * SIGMA[0] * SIGMA[1]
    run_mcmc_informed(model, U0, NAMES, -np.linalg.inv(cov), num_warmup=2,
                      num_samples=4, num_chains=1, regularize=True)


@pytest.mark.parametrize("setting, expected", [({}, True), ({"hmc_informed_adapt_mass": False}, False)],
                         ids=["default", "off"])
def test_cfg_setting_reaches_the_sampler(monkeypatch, setting, expected):
    seen = {}

    class Stop(Exception):
        pass

    def record(model, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr("gwemfish.inference.run_mcmc_informed", record)
    cfg = make_default_cfg()
    cfg["use_parameter_layout"] = True
    cfg["em"]["enabled"] = False
    cfg["gw"]["source_pos"] = (0.06, 0.03)
    ctx = setup_gw_observation({}, cfg=cfg)
    with pytest.raises(Stop):
        run_inference(ctx, mode="GW-only", method="hmc-informed-source",
                      cfg={"inference": {**setting, "regularize": True}})
    assert seen["adapt_mass"] is expected
