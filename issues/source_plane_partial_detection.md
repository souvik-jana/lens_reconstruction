# Source-plane methods cannot drop a subset of a real quad

**Status:** open  
**Where:** `prune_gw_images` (`simple_pipeline.py`); `select_images` / `image_count_penalty` (`lens_setup.py`); `validate_helens_solver` (`nautilus_source_inference.py`); `gw_loglike_core` (`nautilus_jit_cores.py`) vs `FlexProbModelSourcePlaneGWOnly` (`flex_prob_model.py`)  
**Workaround:** GRF-analysis keeps `n_images=4` and inflates unused `error_scales` slots; wraps `gw_loglike_core` so nautilus jit accepts an array. Do not treat that wrap as the fix.

Two independent gaps. Together they block “this is a 4-image lens, we only detected 2 or 3 images.”

## 1. `prune_gw_images` is the wrong tool for a real subset

`prune_gw_images(ctx, n_keep=k)` rewrites the context so the pipeline believes the system **has k images**:

- `ctx["n_images"]` and `cfg["gw"]["n_images"]` → `k`
- `x_img_gw` / `y_img_gw`, `gw_obs["dL_eff"]`, `gw_obs["time_delays"]`, `truth_params` `image_x*` / `image_y*` truncated to the first `k` (arrival order)

Source-plane methods then require the solver to return **exactly k** distinct images (`image_count_penalty`, diagnostic check 1, nautilus `validate_helens_solver`).

That is correct when the extra image is a numerical artifact. It is wrong when the source is inside the caustic and the true count is still 4.

On the geometry-ratios / tutorial quad (EPL+SHEAR, γ=2, source `(0.02, 1e-5)`):

- **`n_keep=2`:** `nsolutions` becomes 3. The solver still finds 4 macros → `n_distinct != 2` → nautilus `validate_helens_solver` **raises**. fisher-source / deriv-approx-source expand at a truth the image-count guard rejects.
- **`n_keep=3`:** `has_excess` in `select_images` treats the spare slot as a central image and drops the nearest demagnified alive root. γ=2 has **no** central image, so a real macro is dropped. The count may pass, but the 3 model images need not be the same 3 that `prune_gw_images` kept in `gw_obs`.

### Fix

Do not change `n_images` when the lens is still a quad. Keep the 4-image solve and image-count guard. Drop information by masking observables (or by a first-class `obs_mask` / per-image `error_scales` array — see §2). Document that `prune_gw_images` is only for discarding a spurious extra image.

## 2. Array `error_scales` works for fisher / deriv-approx, not for nautilus jit

The intended mask (fractional σ; `1e10` ≈ unused) on a 4-image `gw_obs`:

```text
N_DETECT=2  sigma_td = [0.001, 1e10, 1e10]     # td21, td32, td43
            sigma_dL = [0.1, 0.1, 1e10, 1e10]  # dL1..dL4
```

`σ = error_scales["sigma_*"] * gw_obs[...]`. A `1e10` fraction makes that Normal term flat (σ is built from **observed** values, so the `log(σ)` piece is a constant).

**fisher-source / deriv-approx-source:** `FlexProbModelSourcePlaneGWOnly` multiplies without `float()` — a length-3 / length-4 array just works.

**nautilus-source + `jit=True`:** `gw_loglike_core` does

```python
sigma_td_frac = float(error_scales.get("sigma_td", 0.3))
sigma_dL_frac = float(error_scales.get("sigma_dL_eff", 0.3))
```

`float()` on a length-3/4 array raises (or would collapse the mask if it did not). The eager path `_gw_loglike_from_images` does **not** `float()` and would accept the array.

### Fix

Stop casting `sigma_td` / `sigma_dL_eff` to `float` in `gw_loglike_core`. Broadcast the same way fisher / deriv-approx do (`jnp.asarray(...) * obs`). Keep `sigma_td_floor` a scalar. Cache key must hash the full array, not a single float. Then `cfg["gw"]["error_scales"]` arrays work for every source-plane method, including jit + pool, with no import-time wrap.
