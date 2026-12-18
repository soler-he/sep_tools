# solo_functions.py
import numpy as np
import pandas as pd
import fit_spectra.odrpack_functions as pl_fit
from scipy.stats import t as studentt
import pickle

def closest_values(array, value):
    """Find the values closest to a given value.

    The number of returned values depends on the length of the input
    array:

    - Up to 10 values: return all available values.
    - 11 to 20 values: return half of the input values, rounded.
    - More than 20 values: return 10 values.

    The value equal to ``value`` is excluded from the search.

    Parameters
    ----------
    array : numpy.ndarray
        Array containing the values to search.
    value : float
        Value for which the closest values are found.

    Returns
    -------
    list
        Sorted values closest to ``value``.
    """
    array_length = len(array)

    if array_length <= 10:
        n_closest = array_length
    elif array_length <= 20:
        n_closest = round(array_length / 2)
    else:
        n_closest = 10

    array = np.delete(array, np.where(array == value))
    n_closest = min(n_closest, len(array))
    closest_values_array = np.array(())

    for _ in range(n_closest):
        absolute_val_array = np.abs(array - value)
        smallest_difference_index = absolute_val_array.argmin()
        closest_element = array[smallest_difference_index]

        closest_values_array = np.append(closest_values_array, closest_element,)

        array = np.delete(array, np.where(array == closest_element))

    return sorted(closest_values_array)



# ============================================================================
# Helpers
# ============================================================================

def _break_energy_interval(spec_e, e_err, break_energy):
    """Return the energy interval surrounding the data point nearest a break."""

    absolute_val_array = np.abs(spec_e - break_energy)
    smallest_difference_index = absolute_val_array.argmin()

    if smallest_difference_index == len(spec_e) - 1:
        low = (spec_e[smallest_difference_index - 1]
            - e_err[smallest_difference_index - 1])
        high = (spec_e[smallest_difference_index]
            + e_err[smallest_difference_index])
    else:
        low = (spec_e[smallest_difference_index]
            - e_err[smallest_difference_index])
        high = (spec_e[smallest_difference_index + 1]
            + e_err[smallest_difference_index + 1])

    return low, high


# ============================================================================
# Model fitting and selection
# ============================================================================
#
# Step 1 (per model): fit the model from all starting points (user guess
#         + optional random guesses). Keep the converged, physically valid
#         fit with the lowest reduced chi-squared (res_var).
#         "Physically valid" = _is_physical (breaks/cut-offs inside the
#         data, correct ordering, enough separation, alpha/beta != 0).
#
## Step 2 (only in "best" modes): compare the best fit of each candidate
#         model with ``criterion`` (lowest wins):
#           "bic"    -> chi^2 + k ln(n). Strongest penalty for n >= 8.
#           "aic"    -> chi^2 + 2k. Weaker penalty, favours more
#                       complex models.
#           "aicc"   -> AIC + 2k(k+1)/(n-k-1). Small-sample AIC,
#                       recommended over "aic" for typical spectra.
#           "redchi" -> lowest reduced chi^2 (old behaviour, no
#                       explicit penalty).
#         bic/aic/aicc are only meaningful if sum_square is a true
#         chi^2 (fit weighted with 1/sigma^2).
#
# Fallback: a simpler mode is used ONLY if no starting point of the
# requested mode gave a valid fit (see FALLBACK).
#   triple -> double_cut -> best_cd ;  double -> single ;  cut -> single
# ============================================================================

# Candidate models compared in each "best" mode.

CANDIDATES = {
    "best": ["triple", "double_cut", "cut", "double", "single"],
    "best_sd": ["single", "double"],
    "best_cd": ["cut", "double"],
}

# Next mode to try if the requested one gives no valid fit at all.
FALLBACK = {
    "triple": "double_cut",
    "double_cut": "best_cd",
    "double": "single",
    "cut": "single",
    "single": None,
    "best": None,
    "best_sd": None,
    "best_cd": None,
}


def compute_bic(result):
    """Bayesian Information Criterion for an odrpack result.

    BIC = chi^2 + k * ln(n)

    chi^2 is ``result.sum_square`` (weighted sum of squared residuals,
    including the ODR x-corrections), k is the number of fitted
    parameters and n the number of data points.

    Assumes the fits are weighted with 1/sigma^2, so that
    ``sum_square`` is a true chi-squared. Only BIC differences between
    models fitted to the same data are meaningful; lower is better.
    """
    n = result.yest.size
    k = len(result.beta)
    return result.sum_square + k * np.log(n)

def compute_aic(result):
    """Akaike Information Criterion for an odrpack result.

    AIC = chi^2 + 2k

    chi^2 is ``result.sum_square``, k the number of fitted parameters.
    Penalises extra parameters less than the BIC (2 vs ln(n) per
    parameter), so it favours more complex models when n >= 8.

    Same assumption as compute_bic: the fit is weighted with 1/sigma^2,
    so that sum_square is a true chi-squared. Only differences between
    models fitted to the same data are meaningful; lower is better.
    """
    k = len(result.beta)
    return result.sum_square + 2 * k


def compute_aicc(result):
    """Small-sample corrected AIC.

    AICc = AIC + 2k(k+1) / (n - k - 1)

    Recommended over the plain AIC when n is not much larger than k
    (rule of thumb: n/k < 40), which is the usual case for spectra.
    Converges to the AIC for large n.

    For n <= k + 1 the correction is undefined; inf is returned so that
    the model can never win the comparison. (The N_PARAMS guard only
    ensures n > k, so n = k + 1 can still reach this function.)
    """
    n = result.yest.size
    k = len(result.beta)
    if n - k - 1 <= 0:
        return np.inf
    return compute_aic(result) + 2 * k * (k + 1) / (n - k - 1)


SELECTION_CRITERIA = {
    "bic": compute_bic,
    "aic": compute_aic,
    "aicc": compute_aicc,
    "redchi": lambda r: r.res_var,
}


def select_fit(which_fit, starts, spec_e, spec_flux, e_err, flux_err,
               E_0, maxit, emin, emax, criterion="bic"):
    """Return (model name, ODR result, compared models) for the
    requested fit mode.

    - Single-model modes ("triple", "double_cut", "cut", "double",
      "single"): best fit of that model by reduced chi-squared.
    - "best" modes ("best", "best_sd", "best_cd"): best fit of each
      candidate model, then the model with the lowest ``criterion``
      ("bic", "aic", "aicc" or "redchi").
    - Falls back to a simpler mode (FALLBACK) only if the requested mode
      gives no converged, physically valid fit at all.

    ``compared models`` is the list of models that entered a comparison
    (only models with a valid fit). It is empty if the result came from
    a single-model mode. A "best" mode reached through the fallback
    (e.g. triple -> double_cut -> best_cd) also counts as a comparison.

    Returns (None, None, []) if nothing could be fitted.
    """
    if criterion not in SELECTION_CRITERIA:
        raise ValueError(f"Unknown criterion '{criterion}'.")
    score = SELECTION_CRITERIA[criterion]

    fit_kwargs = dict(spec_e=spec_e, spec_flux=spec_flux, e_err=e_err,
                      flux_err=flux_err, E_0=E_0, maxit=maxit,
                      emin=emin, emax=emax)
    mode = which_fit
    if mode not in FALLBACK:
        raise ValueError(f"Unknown fit mode '{which_fit}'.")

    while mode is not None:
        if mode in CANDIDATES:
            best_per_model = {}
            for model in CANDIDATES[mode]:
                result = best_fit_of_model(model, starts, **fit_kwargs)
                if result is not None:
                    best_per_model[model] = result
            if best_per_model:
                for m, r in best_per_model.items():
                    print(f"{m:10s} k={len(r.beta)} chi2={r.sum_square:8.3g} "
                          f"redchi={r.res_var:6.3g} BIC={compute_bic(r):8.3g} "
                          f"AIC={compute_aic(r):8.3g} AICc={compute_aicc(r):8.3g}")
                winner = min(best_per_model,
                             key=lambda m: score(best_per_model[m]))
                return winner, best_per_model[winner], list(best_per_model)
        else:
            result = best_fit_of_model(mode, starts, **fit_kwargs)
            if result is not None:
                return mode, result, []
        mode = FALLBACK[mode]

    return None, None, []
def _physical_limits(spec_e, e_min, e_max):
    """Energy range in which fitted breaks/cut-offs are accepted.

    Breaks and cut-offs cannot lie at the first/last points, because
    that would not be a physical result.
    """
    if e_min is None or e_min == spec_e[0]:
        emin = spec_e[0]
    else:
        emin = e_min

    if e_max is None or e_max == spec_e[-1]:
        emax = spec_e[-3]
    else:
        emax = e_max

    return emin, emax


def _run_fit(model, spec_e, spec_flux, e_err, flux_err, start, E_0, maxit):
    """Run a single ODR fit of ``model`` from the starting values ``start``."""
    common = dict(
        x=spec_e,
        y=spec_flux,
        xerr=e_err,
        yerr=flux_err,
        I_0=start["I_0"],
        E_0=E_0,
        gamma1=start["gamma1"],
        )

    if model == "single":
        return pl_fit.power_law_fit(**common)

    if model == "cut":
        return pl_fit.cut_pl_fit(
            **common,
            E_cut=start["E_cut"],
            exponent=start["exponent"],
            maxit=maxit,
            )

    if model == "double":
        return pl_fit.double_pl_fit(
            **common,
            gamma2=start["gamma2"],
            alpha=start["alpha"],
            E_break=start["E_break_low"],
            maxit=maxit,
            )

    if model == "double_cut":
        return pl_fit.cut_break_pl_fit(
            **common,
            gamma2=start["gamma2"],
            alpha=start["alpha"],
            E_break=start["E_break_low"],
            E_cut=start["E_cut"],
            exponent=start["exponent"],
            maxit=maxit,
            )

    if model == "triple":
        return pl_fit.triple_pl_fit(
            **common,
            gamma2=start["gamma2"],
            gamma3=start["gamma3"],
            alpha=start["alpha"],
            beta=start["beta"],
            E_break_low=start["E_break_low"],
            E_break_high=start["E_break_high"],
            maxit=maxit,
            )

    raise ValueError(f"Unknown model '{model}'.")

def _is_physical(model, result, spec_e, e_err, emin, emax):
    b = result.beta

    if result.sum_square == 0.0:
        return False

    if model == "single":
        return True

    if model == "cut":
        cut, exponent = b[2], b[3]
        return exponent != 0 and emin <= cut <= emax

    if model == "double":
        return b[3] != 0 and emin <= b[4] <= emax

    if model == "double_cut":
        alpha, breakp, cut, exponent = b[3], b[4], b[5], b[6]
        if alpha == 0 or exponent == 0:
            return False
        if not (emin < breakp < emax and emin < cut < emax and cut > breakp):
            return False
        low, high = _break_energy_interval(spec_e, e_err, breakp)
        return (cut - breakp) > (high - low)

    if model == "triple":
        alpha, beta, bl, bh = b[4], b[5], b[6], b[7]
        if alpha == 0 or beta == 0:
            return False
        if not (emin < bl < emax and emin < bh < emax and bl < bh):
            return False
        low, high = _break_energy_interval(spec_e, e_err, bl)
        return (bh - bl) > (high - low)

    raise ValueError(f"Unknown model '{model}'.")

N_PARAMS = {"single": 2, "cut": 4, "double": 5, "double_cut": 7, "triple": 8}

def best_fit_of_model(model, starts, spec_e, spec_flux, e_err, flux_err,
                      E_0, maxit, emin, emax):
    """Fit one model from all starting points.

    Returns the converged, physically valid fit with the lowest reduced
    chi-squared, or None if no starting point gave a valid fit.
    """
    # !!! Too few points for a model. With n ≤ k, the dof are ≤ 0, res_var and the t-value become NaN or inf, and the comparisons fail.
    if len(spec_e) <= N_PARAMS[model]:
        return None
    
    best = None

    for start in starts:
        result = _run_fit(model, spec_e, spec_flux, e_err, flux_err,
                          start, E_0, maxit)

        if not _is_valid_fit(result):
            continue

        if not _is_physical(model, result, spec_e, e_err, emin, emax):
            continue

        if best is None or result.res_var < best.res_var:
            best = result

    return best


# ============================================================================
# Result / plotting helpers
# ============================================================================

def _get_fit_errors(result):
    """
    Return the 95% confidence-interval-scaled ODR parameter errors.

    This preserves the original behavior:
        errors = student_t * result.sd_beta
    """
    dof = result.yest.size - len(result.beta)

    t_val = studentt.interval(0.95, dof)[1]
    return t_val * result.sd_beta


def _update_result_dataframe(
    result_dataframe,
    *,
    redchi,
    I_0,
    I0_err,
    E_0,
    gamma1,
    gamma1_err,
    gamma2=None,
    gamma2_err=None,
    gamma3=None,
    gamma3_err=None,
    breakp_1=None,
    breakp_1_err=None,
    breakp_2=None,
    breakp_2_err=None,
    cutoff=None,
    cutoff_err=None,
    alpha=None,
    beta=None,
    exponent=None,
    e_min=None,
    e_max=None,
    ):
    """Store the reported fit parameters in result_dataframe (one row).

    Conventions of the stored values:
    - Gamma1/2/3: physical slopes, low -> high energy (NOT the raw
      result.beta[1:4]; see _physical_params). Errors are 95% intervals.
    - Alpha/Beta: |smoothness| with sign + = steepening, - = upturn at
      break 1 / break 2. Labels only, do not plug the signed values into
      the fit functions.
    - Break points, cut-off and their errors: in MeV, 95% intervals.
    - Unused parameters of simpler models are stored as None.
    """

    result_dataframe["Reduced chi sq"] = redchi

    result_dataframe["I_0"] = I_0
    result_dataframe["I_0 err"] = I0_err

    result_dataframe["E_0"] = E_0 

    result_dataframe["Gamma1"] = gamma1
    result_dataframe["Gamma1 err"] = gamma1_err

    result_dataframe["Gamma2"] = gamma2
    result_dataframe["Gamma2 err"] = gamma2_err

    result_dataframe["Gamma3"] = gamma3
    result_dataframe["Gamma3 err"] = gamma3_err

    result_dataframe["Break point 1 [MeV]"] = breakp_1
    result_dataframe["Break point 1 err [MeV]"] = breakp_1_err

    result_dataframe["Break point 2 [MeV]"] = breakp_2
    result_dataframe["Break point 2 err [MeV]"] = breakp_2_err

    result_dataframe["Exponential cutoff point [MeV]"] = cutoff
    result_dataframe["Cutoff err [MeV]"] = cutoff_err

    result_dataframe["Alpha"] = alpha
    result_dataframe["Beta"] = beta
    result_dataframe["Exponent"] = exponent

    result_dataframe["E min [MeV]"] = e_min
    result_dataframe["E max [MeV]"] = e_max


def _plot_energy_marker(
    ax,
    energy,
    error,
    *,
    color,
    linestyle="--",
    label_prefix="E_b=",
    ):
    """
    Plot an energy marker in MeV or keV.

    The original code chose the unit according to whether the energy
    was below or above 1 MeV. This helper preserves that behavior.
    """

    if energy >= 1:
        value = energy
        value_err = error
        unit = "MeV"
    else:
        value = energy * 1e3
        value_err = error * 1e3
        unit = "keV"

    ax.axvline(x=energy,
                color=color,
                linestyle=linestyle,
                label=(
                    rf"$\mathregular{{{label_prefix}}}$ "
                    + f"{value:.1f}"
                    + "\n"
                    + r"$\pm$"
                    + f"{value_err:.1f}"
                    + f" {unit}"
                ),
                )

def _segment_matrix(model, b):
    """Matrix that converts the raw gammas into the physical slopes.

    Row k = physical segment k (low -> high energy), written as a linear
    combination of the raw gammas: slope_k = M[k] @ raw_gammas.
    See _physical_params for the full explanation.

    Returns (M, slice of raw gammas in beta, indices of alpha/beta in beta).
    """
    if model in ("double", "double_cut"):
        M = np.eye(2) if b[3] > 0 else np.array([[0., 1.], [1., 0.]])
        return M, slice(1, 3), (3,)

    if model == "triple":
        alpha, beta = b[4], b[5]
        a_act = [alpha < 0, alpha > 0, alpha > 0]
        b_act = [beta < 0, beta < 0, beta > 0]
        rows = []
        for a_on, b_on in zip(a_act, b_act):
            row = np.array([1., 0., 0.])
            if a_on:
                row += [-1., 1., 0.]
            if b_on:
                row += [0., -1., 1.]
            rows.append(row)
        return np.array(rows), slice(1, 4), (4, 5)

    raise ValueError(f"No segment matrix for model '{model}'.")


def _physical_params(model, result):
    """Convert raw ODR parameters into the reported (physical) parameters.

    HOW THE GAMMAS WORK
    -------------------
    The fit functions are broken power laws (assumed form, verify
    with test_triple_convention):

        double: I = I0 (E/E0)^g1 * [(E^a + Eb^a)/(E0^a + Eb^a)]^((g2-g1)/a)
        triple: double * [(E^b + Eb2^b)/(E0^b + Eb2^b)]^((g3-g2)/b)

    Each bracket is ~constant on one side of its break and changes the
    slope on the other side. WHICH side depends on the SIGN of the
    smoothness parameter:

        a > 0 : the alpha bracket acts ABOVE Eb1   (adds g2-g1 there)
        a < 0 : the alpha bracket acts BELOW Eb1   (adds g2-g1 there)
        (same for b and Eb2, adding g3-g2)

    So the raw parameters beta[1:4] are NOT necessarily the slopes from
    low to high energy. Physical slopes (Eb1 < Eb2):

        double:
            a > 0 : (g1, g2)
            a < 0 : (g2, g1)          <- same curve as (|a|, g2, g1)

        triple:
            a  b    below Eb1    between      above Eb2
            +  +    g1           g2           g3
            -  +    g2           g1           g1+g3-g2
            +  -    g1+g3-g2     g3           g2
            -  -    g3           g1+g3-g2     g1

    For the triple PL a negative sign does NOT just swap gammas: one
    segment becomes the combination g1+g3-g2.

    The raw sign of a/b carries NO physical meaning, it is only a
    parametrisation. Upturns come from the gamma values, not from the
    sign. E.g. these two raw fits are the same steepening curve:
        a=+5, g1=-2, g2=-3     and     a=-5, g1=-3, g2=-2

    ERRORS
    ------
    Each slope is slope = row @ raw_gammas, so
        var(slope) = row @ C @ row.T,   C = cov_beta * res_var
    (C has sd_beta**2 on its diagonal). The full covariance is needed
    because g1+g3-g2 mixes three correlated parameters. Errors are
    scaled to 95% intervals with the Student t value, like
    _get_fit_errors.

    REPORTED ALPHA / BETA
    ---------------------
    Reported value = |a| (|b|) with a sign that describes the SHAPE:
        +  steepening at that break  (slope_low > slope_high, e.g. -2 -> -3)
        -  upturn / hardening        (slope_low < slope_high, e.g. -3 -> -2)
    These are LABELS. Do not plug the signed values back into the fit
    function, because a negative sign there would swap the gammas again.
    To redraw a curve:
        - use the raw result.beta (pickle), or
        - from the CSV: |alpha|, |beta| > 0 with Gamma1, Gamma2, Gamma3
          in order (valid if the brackets are normalised at E0).

    Returns
    -------
    dict with
        gammas     : physical slopes, low -> high energy
        gamma_errs : 95% errors of those slopes
        smooth     : reported alpha (and beta) with the sign convention above
    """
    b = np.asarray(result.beta, dtype=float)
    dof = result.yest.size - len(b)
    t_val = studentt.interval(0.95, dof)[1]

    if model in ("single", "cut"):
        return dict(gammas=[b[1]], gamma_errs=[t_val * result.sd_beta[1]],
                    smooth=[])

    M, sl, smooth_idx = _segment_matrix(model, b)
    cov = result.cov_beta[sl, sl] * result.res_var
    slopes = M @ b[sl]
    errs = t_val * np.sqrt(np.diag(M @ cov @ M.T))

    smooth = [abs(b[i]) * (1 if slopes[k] >= slopes[k + 1] else -1)
              for k, i in enumerate(smooth_idx)]

    return dict(gammas=list(slopes), gamma_errs=list(errs), smooth=smooth)


def _is_valid_fit(result):
    """Check whether an ODR result exists and reports successful convergence."""
    if result is None:
        return False

    return pl_fit.check_odr_output(result)


def _make_result_dataframe(which_fit_final):
    """Create the one-row result DataFrame."""
    return pd.DataFrame({"Final fit type": which_fit_final},
        index=[0],
        )

# Index of each parameter in result.beta, per model.
# Must match the parameter order of the fit functions in odrpack_functions.
RAW_INDEX = {
    "single":     {"I_0": 0, "gamma1": 1},
    "cut":        {"I_0": 0, "gamma1": 1, "cut": 2, "exponent": 3},
    "double":     {"I_0": 0, "gamma1": 1, "gamma2": 2, "alpha": 3,
                   "break1": 4},
    "double_cut": {"I_0": 0, "gamma1": 1, "gamma2": 2, "alpha": 3,
                   "break1": 4, "cut": 5, "exponent": 6},
    "triple":     {"I_0": 0, "gamma1": 1, "gamma2": 2, "gamma3": 3,
                   "alpha": 4, "beta": 5, "break1": 6, "break2": 7},
}

# Column name of each parameter (same names as the physical file).
RAW_COLUMNS = {
    "I_0":      "I_0",
    "gamma1":   "Gamma1",
    "gamma2":   "Gamma2",
    "gamma3":   "Gamma3",
    "alpha":    "Alpha",
    "beta":     "Beta",
    "break1":   "Break point 1 [MeV]",
    "break2":   "Break point 2 [MeV]",
    "cut":      "Exponential cutoff point [MeV]",
    "exponent": "Exponent",
}


def _make_raw_result_dataframe(model, result, result_dataframe,
                               *, E_0, e_min, e_max):
    """One-row DataFrame with the RAW ODR parameters of the final fit.

    Same layout as the physical result DataFrame, but:
    - Gamma1/2/3 and Alpha/Beta are exactly result.beta (NOT reordered
      into physical slopes, raw sign of alpha/beta kept).
    - Every parameter has a 95% error (t * sd_beta), including Alpha,
      Beta and Exponent.
    I_0, break points, cut-off and exponent are identical to the
    physical file. Together with E_0 the values reproduce the fitted
    curve exactly (see raw_beta_from_row).
    Parameters the model does not have are stored as None.
    """
    b = np.asarray(result.beta, dtype=float)
    errors = _get_fit_errors(result)
    idx = RAW_INDEX[model]

    if len(idx) != len(b):
        raise ValueError(f"Model '{model}' expects {len(idx)} parameters, "
                         f"but the ODR result has {len(b)}.")

    def val(name):
        return b[idx[name]] if name in idx else None

    def err(name):
        return errors[idx[name]] if name in idx else None

    # Same header columns as the physical file.
    raw = result_dataframe[["Final fit type", "Requested fit",
                            "Models compared", "Selection criterion",
                            "N points", "N params",
                            "BIC", "AIC", "AICc"]].copy()

    raw["Reduced chi sq"] = result.res_var
    raw["Chi sq"] = result.sum_square

    raw["I_0"] = val("I_0")
    raw["I_0 err"] = err("I_0")

    raw["E_0"] = E_0

    raw["Gamma1"] = val("gamma1")
    raw["Gamma1 err"] = err("gamma1")

    raw["Gamma2"] = val("gamma2")
    raw["Gamma2 err"] = err("gamma2")

    raw["Gamma3"] = val("gamma3")
    raw["Gamma3 err"] = err("gamma3")

    raw["Break point 1 [MeV]"] = val("break1")
    raw["Break point 1 err [MeV]"] = err("break1")

    raw["Break point 2 [MeV]"] = val("break2")
    raw["Break point 2 err [MeV]"] = err("break2")

    raw["Exponential cutoff point [MeV]"] = val("cut")
    raw["Cutoff err [MeV]"] = err("cut")

    raw["Alpha"] = val("alpha")
    raw["Alpha err"] = err("alpha")

    raw["Beta"] = val("beta")
    raw["Beta err"] = err("beta")

    raw["Exponent"] = val("exponent")
    raw["Exponent err"] = err("exponent")

    raw["E min [MeV]"] = e_min
    raw["E max [MeV]"] = e_max

    return raw


def raw_beta_from_row(row):
    """Rebuild result.beta from one row of the raw CSV.

    Example
    -------
    df = pd.read_csv(path3, sep=";", index_col=0)
    row = df.iloc[0]
    beta = raw_beta_from_row(row)
    y = pl_fit.triple_pl_func(x, beta, row["E_0"])   # for a triple fit
    """
    idx = RAW_INDEX[row["Final fit type"]]
    beta = np.empty(len(idx))
    for name, i in idx.items():
        beta[i] = row[RAW_COLUMNS[name]]
    return beta

# ============================================================================
# Main function
# ============================================================================

def MAKE_THE_FIT(
    spec_e,
    spec_flux,
    e_err,
    flux_err,
    ax,
    direction="sun",
    which_fit="best",
    e_min=None,
    e_max=None,
    g1_guess=-2.0,
    g2_guess=None,
    g3_guess=None,
    alpha_guess=5.0,
    beta_guess=5,
    break_low_guess=0.065,
    break_high_guess=0.12,
    cut_guess=0.12,
    I0_guess=None,
    E_0 = 0.1,
    exponent_guess=2,
    use_random=False,
    iterations = 10,
    maxit = 10000,
    path = None,
    path2 = None,
    path3 = None,
    detailed_legend = False,
    criterion = "bic",
    ):
    """Fit a spectrum with a single, cut-off, double, double + cut-off or
    triple power law, plot the result on ``ax`` and optionally save it.

    Fit selection
    -------------
    Starting points: the user guesses, plus ``iterations`` random guesses
    if ``use_random`` is True. The random guesses are LOCAL: each
    parameter is drawn from the ~10 grid values closest to its guess, so
    the guesses themselves should be sensible.

    - Single-model modes ("triple", "double_cut", "cut", "double",
      "single"): the model is fitted from all starts, and the converged,
      physically valid fit with the lowest reduced chi^2 is kept. A
      simpler model is used only if NO start gives a valid fit
      (triple -> double_cut -> best_cd, double -> single, cut -> single).
      Check "Final fit type" in the output to see if this happened.
    - "best" modes ("best", "best_sd", "best_cd"): each candidate model
      is fitted as above, then compared with ``criterion``.

    Parameters
    ----------
    spec_e, spec_flux, e_err, flux_err : array-like
        Energies [MeV], fluxes and their uncertainties. Points with
        non-finite values or flux_err <= 0 are removed before fitting.
    ax : matplotlib Axes
        Axes to plot the fit on.
    direction : str
        Viewing direction, sets the single-PL colour.
    which_fit : str
        Fit mode, see above.
    e_min, e_max : float or None
        Energy range used for the fit. None = whole data range. If None,
        breaks/cut-offs are only accepted up to the 3rd-to-last point.
    g1_guess, g2_guess, g3_guess : float
        Starting slopes (g2/g3 default to g1-0.1 / g2-0.1).
    alpha_guess, beta_guess : float
        Starting smoothness parameters (positive).
    break_low_guess, break_high_guess, cut_guess : float
        Starting break and cut-off energies [MeV]. Should lie inside the
        data range.
    I0_guess : float or None
        Starting normalisation at E_0. None = estimated from a log-log
        linear fit of the data, evaluated at E_0.
    E_0 : float
        Normalisation energy [MeV] of all models.
    exponent_guess : float
        Starting exponent of the exponential cut-off.
    use_random, iterations : bool, int
        Use ``iterations`` additional random starting points.
    maxit : int
        Maximum ODR iterations (not used for the single PL).
    path : str or None
        Pickle file for the raw ODR result. Note: its beta contains the
        RAW parameters, not the reported Gamma1/2/3.
    path2 : str or None
        CSV file (sep=";") with the reported parameters.
    path3 : str or None
        CSV file (sep=";") with the RAW ODR parameters of the final fit
        (result.beta, NOT converted to physical slopes), their 95%
        errors, E_0 and chi^2, in the same column layout as path2.
        Use it to redraw the fitted curve (see raw_beta_from_row).
        None = not saved.
    detailed_legend : bool
        Add chi^2, I_0 and exponent to the legend.
    criterion : {"bic", "aic", "aicc", "redchi"}
        Model comparison in "best" modes (lowest wins). See the header
        comment above CANDIDATES. All three information criteria are
        stored in the CSV regardless of the choice.

    Returns
    -------
    ODR output of the selected fit (raw parameters).

    Conventions
    -----------
    - Reported Gamma1/2/3: physical slopes, low -> high energy. Errors
      are 95% intervals, propagated with the full covariance.
    - Reported Alpha/Beta: + = steepening, - = upturn at that break
      (labels only).
    - Plots and the pickle ALWAYS use the raw ODR parameter vector.
    - Full explanation of the gamma conventions: _physical_params.
    """
    # ========================================================================
    # 1. Prepare data and guesses
    # ========================================================================

    spec_e = np.asarray(spec_e, dtype=float)
    spec_flux = np.asarray(spec_flux, dtype=float)
    e_err = np.asarray(e_err, dtype=float)
    flux_err = np.asarray(flux_err, dtype=float)

    if g2_guess is None:
        g2_guess = g1_guess - 0.1
    if g3_guess is None:
        g3_guess = g2_guess - 0.1

    e_min_user, e_max_user = e_min, e_max   # for _physical_limits

    if e_min is None:
        e_min = spec_e[0]
    if e_max is None:
        e_max = spec_e[-1]

    spec_e_all = spec_e                     # xplot uses the unfiltered range

    fit_ind = np.where((spec_e >= e_min) & (spec_e <= e_max)
                       & np.isfinite(spec_flux) & np.isfinite(flux_err)
                       & (flux_err > 0) & np.isfinite(e_err))[0]

    spec_e = spec_e[fit_ind]
    spec_flux = spec_flux[fit_ind]
    e_err = e_err[fit_ind]
    flux_err = flux_err[fit_ind]

    # Fewer than 3 points: no model can be fitted (single PL has 2
    # parameters and needs n > k), and _physical_limits uses spec_e[-3].
    # Checked here, before anything indexes into spec_e.
    if len(spec_e) < 3:
        raise RuntimeError("Fewer than 3 valid data points in the fit range.")

    # Break/cut guesses must lie inside the FIT range (filtered data),
    # otherwise every start begins outside the data. Invalid guesses are
    # replaced by data-based defaults (1/3 and 2/3 of the points).
    n = len(spec_e)
    lo, hi = spec_e[0], spec_e[-1]

    if not (lo < break_low_guess < hi):
        break_low_guess = spec_e[n // 3]
    if not (lo < break_high_guess < hi):
        break_high_guess = spec_e[2 * n // 3]
    if break_high_guess <= break_low_guess:
        break_low_guess, break_high_guess = spec_e[n // 3], spec_e[2 * n // 3]
    if not (lo < cut_guess < hi):
        cut_guess = spec_e[2 * n // 3]

    # I_0 starting value at E_0 from a log-log linear fit of the data
    # (extrapolates correctly if E_0 lies outside the data range).
    if I0_guess is None:
        ok = spec_flux > 0
        slope, icpt = np.polyfit(np.log10(spec_e[ok]),
                                 np.log10(spec_flux[ok]), 1)
        I0_guess = 10**(icpt + slope * np.log10(E_0))


    # ========================================================================
    # 2. Generate random-search arrays
    # ========================================================================

    # Minimum scale so that a guess of 0 (or close to 0) still gives a
    # non-empty search range.
    def _g_range(g):
        s = max(abs(g), 0.4)
        return -10.0 * s, 10.0 * s, s / 4.0

    if use_random:

        gamma1_array = closest_values(np.arange(*_g_range(g1_guess)), g1_guess)
        gamma2_array = closest_values(np.arange(*_g_range(g2_guess)), g2_guess)
        gamma3_array = closest_values(np.arange(*_g_range(g3_guess)), g3_guess)

        I0_array = np.logspace(np.log10(I0_guess / 100), np.log10(I0_guess * 100), 200)

        a1_array = np.arange(0.01, 0.1, 0.01)
        a2_array = np.arange(0.1, 1.0, 0.05)
        a3_array = np.arange(1, 10, 0.5)
        a4_array = np.arange(10, 100, 10)
        a5_array = np.arange(100, 220, 20)

        alpha_array = np.hstack((a1_array, a2_array, a3_array, a4_array, a5_array))
        alpha_array = closest_values(alpha_array, alpha_guess)

        beta_array = np.hstack((a1_array, a2_array, a3_array, a4_array, a5_array))
        beta_array = closest_values(beta_array, beta_guess)

        # Candidate break/cut energies: log-spaced grid over the FIT range
        # (filtered data). Built from the data, so it always lies inside
        # the data and is never empty, for any energy range (EPT, HET, ...).
        # The end points are dropped, because breaks at the edges are
        # rejected by _is_physical anyway.
        # closest_values then keeps the ~10 grid values nearest to each
        # guess, so the random search stays LOCAL around the guesses
        # (roughly +-10-15 % in energy).
        break_grid = np.logspace(np.log10(spec_e[0]),
                                 np.log10(spec_e[-1]), 300)[1:-1]

        break_array_low = closest_values(break_grid, break_low_guess)
        break_array_high = closest_values(break_grid[1:], break_high_guess)
        cut_array = closest_values(break_grid[1:], cut_guess)


    # ========================================================================
    # 3. Plot/data preparation
    # ========================================================================

    color = {"sun": "crimson", "asun": "orange", "north": "darkslateblue", "south": "c"}

    xplot = np.logspace(np.log10(np.nanmin(spec_e_all)),
                        np.log10(np.nanmax(spec_e_all)), num=500)
    xplot = xplot[(xplot >= e_min) & (xplot <= e_max)]

    # ========================================================================
    # 4. Starting points: the user guess plus (optionally) random guesses
    # ========================================================================

    starts = [dict(
        I_0=I0_guess,
        gamma1=g1_guess,
        gamma2=g2_guess,
        gamma3=g3_guess,
        alpha=alpha_guess,
        beta=beta_guess,
        E_break_low=break_low_guess,
        E_break_high=break_high_guess,
        E_cut=cut_guess,
        exponent=exponent_guess,
        )]

    if use_random:

        for _ in range(iterations):

            break_low_random = np.random.choice(break_array_low)
            break_high_random = np.random.choice(break_array_high)

            if break_high_random < break_low_random:
                break_low_random, break_high_random = (
                    break_high_random, break_low_random)

            starts.append(dict(
                I_0=np.random.choice(I0_array),
                gamma1=np.random.choice(gamma1_array),
                gamma2=np.random.choice(gamma2_array),
                gamma3=np.random.choice(gamma3_array),
                alpha=np.random.choice(alpha_array),
                beta=np.random.choice(beta_array),
                E_break_low=break_low_random,
                E_break_high=break_high_random,
                E_cut=np.random.choice(cut_array),
                exponent=exponent_guess,
                ))

    # ========================================================================
    # 5. Fit and select the model
    # ========================================================================

    emin_phys, emax_phys = _physical_limits(spec_e, e_min_user, e_max_user)

    which_fit_final, result_final, compared_models = select_fit(
        which_fit,
        starts,
        spec_e,
        spec_flux,
        e_err,
        flux_err,
        E_0=E_0,
        maxit=maxit,
        emin=emin_phys,
        emax=emax_phys,
        criterion=criterion,
        )

    # ========================================================================
    # 6. Check that something was actually fitted
    # ========================================================================

    if result_final is None:

        raise RuntimeError("No valid fit was obtained for "
            f"which_fit='{which_fit}'.")

    result = result_final

    result_dataframe = _make_result_dataframe(which_fit_final)

    # Requested mode vs. final model: if they differ in a single-model
    # mode, the fallback chain was used.
    result_dataframe["Requested fit"] = which_fit

    # Models that entered a comparison (empty = no comparison).
    # The criterion is only stored if it actually decided between at
    # least two models.
    result_dataframe["Models compared"] = ", ".join(compared_models)
    result_dataframe["Selection criterion"] = (
        criterion if len(compared_models) >= 2 else None)

    result_dataframe["N points"] = result_final.yest.size
    result_dataframe["N params"] = len(result_final.beta)
    result_dataframe["BIC"] = compute_bic(result_final)
    result_dataframe["AIC"] = compute_aic(result_final)
    result_dataframe["AICc"] = compute_aicc(result_final)
    # ========================================================================
    # 7. SINGLE RESULT
    # ========================================================================

    if which_fit_final == "single":

        result_single_pl = result_final
        redchi_single = result_single_pl.res_var

        I_0 = result_single_pl.beta[0]
        gamma1 = result_single_pl.beta[1]

        errors = _get_fit_errors(result_single_pl)

        gamma1_err = errors[1]

        ax.plot([], [], " ", 
                            label="Single pl")
        if detailed_legend:

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{\chi²=}$"
                    f"{redchi_single:.2f}"
                ),
                )

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{I_0=}$"
                    + f"{I_0:.2e}"
                    + "/(s cm² sr MeV)"
                ),
                )

        fit_plot = pl_fit.simple_pl(xplot, [I_0, gamma1], E_0)

        ax.plot(
            xplot,
            fit_plot,
            "-",
            color=color[direction],
            label=(
                r"$\mathregular{\gamma=}$"
                f"{gamma1:.2f}"
                r"$\pm$"
                f"{gamma1_err:.2f}"
            ),
            )

        ax.plot(
            xplot,
            fit_plot,
            "--k",
            zorder=10,
            )

        _update_result_dataframe(
            result_dataframe,
            redchi=redchi_single,
            I_0=I_0,
            I0_err=errors[0],
            E_0 = E_0,
            gamma1=gamma1,
            gamma1_err=gamma1_err,
            e_min=e_min,
            e_max=e_max,
            )

    # ========================================================================
    # 8. DOUBLE RESULT
    # ========================================================================

    elif which_fit_final == "double":

        result_double = result_final

        breakp_1 = result_double.beta[4]
        #alpha = result_double.beta[3]
        I_0 = result_double.beta[0]

        redchi_double = result_double.res_var

        errors = _get_fit_errors(result_double)

        breakp_1_err = errors[4]

        # Physical slopes (low -> high E), 95% errors and the reported
        # alpha label (+ steepening, - upturn). The raw beta[1:3] are NOT
        # necessarily in physical order; see _physical_params.
        p = _physical_params(which_fit_final, result_final)
        gamma1, gamma2 = p["gammas"]
        gamma1_err, gamma2_err = p["gamma_errs"]
        alpha = p["smooth"][0]

        # The plot uses the RAW ODR parameters (the actual fitted function).
        fit_plot = pl_fit.double_pl_func(xplot, result_double.beta, E_0)

        fit_plot[fit_plot == 0] = np.nan

        ax.plot([], [], " ",
                    label="Double pl")

        if detailed_legend:

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{\chi²=}$"
                    f"{redchi_double:.2f}"
                ),
                )

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{I_0=}$"
                    + f"{I_0:.2e}"
                    + "/(s cm² sr MeV)"
                ),
                )

        ax.plot(
            xplot,
            fit_plot,
            "-b",
            label=(
                r"$\mathregular{\gamma_1=}$"
                f"{gamma1:.2f}"
                r"$\pm$"
                f"{gamma1_err:.2f}"
                "\n"
                r"$\mathregular{\gamma_2=}$"
                f"{gamma2:.2f}"
                r"$\pm$"
                f"{gamma2_err:.2f}"
                "\n"
                r"$\mathregular{\alpha=}$"
                f"{alpha:.2f}"
            ),
            )   

        _plot_energy_marker(
            ax,
            breakp_1,
            breakp_1_err,
            color="blue",
            label_prefix="E_b=",
            )

        _update_result_dataframe(
            result_dataframe,
            redchi=redchi_double,
            I_0=I_0,
            I0_err=errors[0],
            E_0 = E_0,
            gamma1=gamma1,
            gamma1_err=gamma1_err,
            gamma2=gamma2,
            gamma2_err=gamma2_err,
            breakp_1=breakp_1,
            breakp_1_err=breakp_1_err,
            alpha=alpha,
            e_min=e_min,
            e_max=e_max,
            )

    # ========================================================================
    # 9. CUT RESULT
    # ========================================================================

    elif which_fit_final == "cut":

        result_cut = result_final
        cut = result_cut.beta[2]

        redchi_cut = result_cut.res_var

        errors = _get_fit_errors(result_cut)

        I_0 = result_cut.beta[0]
        gamma1 = result_cut.beta[1]

        gamma1_err = errors[1]
        cut_err = errors[2]
        exponent = result_cut.beta[3]

        fit_plot = pl_fit.cut_pl_func(xplot, result_cut.beta, E_0)

        fit_plot[fit_plot == 0] = np.nan


        ax.plot([], [], " ",
                label="Single pl + exp cutoff",
                )

        if detailed_legend:

            ax.plot([], [], " ",
                label=(
                    "exponent: "
                    f"{exponent:.2f}"
                ),
                )

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{\chi²=}$"
                    f"{redchi_cut:.2f}"
                ),
                )

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{I_0=}$"
                    + f"{I_0:.2e}"
                    + "/(s cm² sr MeV)"
                ),
                )

        ax.plot(
            xplot,
            fit_plot,
            "-b",
            label=(
                r"$\mathregular{\gamma_1=}$"
                f"{gamma1:.2f}"
                r"$\pm$"
                f"{gamma1_err:.2f}"
                "\n"
                r"$\mathregular{exponent =}$"
                f"{exponent:.2f}"
            ),
            )

        _plot_energy_marker(
            ax,
            cut,
            cut_err,
            color="purple",
            label_prefix="E_c=",
            )

        _update_result_dataframe(
            result_dataframe,
            redchi=redchi_cut,
            I_0=I_0,
            I0_err=errors[0],
            E_0 = E_0,
            gamma1=gamma1,
            gamma1_err=gamma1_err,
            cutoff=cut,
            cutoff_err=cut_err,
            exponent=exponent,
            e_min=e_min,
            e_max=e_max,
            )

    # ========================================================================
    # 10. DOUBLE + CUTOFF RESULT
    # ========================================================================

    elif which_fit_final == "double_cut":

        result_cut = result_final

        breakp_1 = result_cut.beta[4]
        cut = result_cut.beta[5]
        #alpha = result_cut.beta[3]

        redchi_cut = result_cut.res_var

        errors = _get_fit_errors(result_cut)

        breakp_1_err = errors[4]
        cut_err = errors[5]

        I_0 = result_cut.beta[0]
        exponent = result_cut.beta[6]

        # Physical slopes (low -> high E), 95% errors and the reported
        # alpha label (+ steepening, - upturn). The raw beta[1:3] are NOT
        # necessarily in physical order; see _physical_params.
        p = _physical_params(which_fit_final, result_final)
        gamma1, gamma2 = p["gammas"]
        gamma1_err, gamma2_err = p["gamma_errs"]
        alpha = p["smooth"][0]

        # The plot uses the RAW ODR parameters (the actual fitted function).
        fit_plot = pl_fit.cut_break_pl_func(xplot, result_cut.beta, E_0)

        fit_plot[fit_plot == 0] = np.nan

        ax.plot([], [], " ",
                        label="Broken pl + exp cutoff",
                        )


        if detailed_legend:
            
            ax.plot([], [], " ",
                label=(
                    "exponent: "
                    f"{exponent:.2f}"
                ),
                )

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{\chi²=}$"
                    f"{redchi_cut:.2f}"
                ),
                )

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{I_0=}$"
                    + f"{I_0:.2e}"
                    + "/(s cm² sr MeV)"
                ),
                )

        ax.plot(
            xplot,
            fit_plot,
            "-b",
            label=(
                r"$\mathregular{\gamma_1=}$"
                f"{gamma1:.2f}"
                r"$\pm$"
                f"{gamma1_err:.2f}"
                "\n"
                r"$\mathregular{\gamma_2=}$"
                f"{gamma2:.2f}"
                r"$\pm$"
                f"{gamma2_err:.2f}"
                "\n"
                r"$\mathregular{\alpha=}$"
                f"{alpha:.2f}"
                "\n"
                r"$\mathregular{exponent =}$"
                f"{exponent:.2f}"
            ),
            )

        _plot_energy_marker(
            ax,
            breakp_1,
            breakp_1_err,
            color="blue",
            label_prefix="E_b=",
            )

        _plot_energy_marker(
            ax,
            cut,
            cut_err,
            color="purple",
            label_prefix="E_c=",
            )

        _update_result_dataframe(
            result_dataframe,
            redchi=redchi_cut,
            I_0=I_0,
            I0_err=errors[0],
            E_0 = E_0,
            gamma1=gamma1,
            gamma1_err=gamma1_err,
            gamma2=gamma2,
            gamma2_err=gamma2_err,
            breakp_1=breakp_1,
            breakp_1_err=breakp_1_err,
            cutoff=cut,
            cutoff_err=cut_err,
            alpha=alpha,
            exponent=exponent,
            e_min=e_min,
            e_max=e_max,
            )

    # ========================================================================
    # 11. TRIPLE RESULT
    # ========================================================================

    elif which_fit_final == "triple":

        result_triple = result_final

        breakp_1 = result_triple.beta[6]
        breakp_2 = result_triple.beta[7]

        #alpha = result_triple.beta[4]
        #beta = result_triple.beta[5]

        redchi_triple = result_triple.res_var

        errors = _get_fit_errors(result_triple)

        breakp_1_err = errors[6]
        breakp_2_err = errors[7]

        I_0 = result_triple.beta[0]

        # ================================================================
        # RAW vs PHYSICAL GAMMAS
        # ================================================================
        #
        # result_triple.beta = [I0, g1, g2, g3, a, b, Eb1, Eb2]
        #
        # g1, g2, g3 are parameters of the MATHEMATICAL function. Which
        # one appears below Eb1 / between / above Eb2 depends on the
        # signs of a and b. With a negative sign one segment even becomes
        # g1+g3-g2 (table in _physical_params).
        #
        # _physical_params returns:
        #   - Gamma1/2/3: the slopes as they appear in the plot,
        #     low -> high energy
        #   - their 95% errors, propagated with the full covariance
        #   - alpha/beta LABELS: + = steepening, - = upturn at Eb1 / Eb2
        #
        # This does NOT change the fitted function.
        # ================================================================

        p = _physical_params("triple", result_triple)
        gamma1, gamma2, gamma3 = p["gammas"]
        gamma1_err, gamma2_err, gamma3_err = p["gamma_errs"]
        alpha, beta = p["smooth"]

        # ================================================================
        # PLOT THE ACTUAL FITTED FUNCTION
        # ================================================================
        #
        # Always use the RAW result_triple.beta here. Never use
        # gamma1/2/3 or the signed alpha/beta labels: with a negative
        # label the function would swap the gammas and draw a different
        # curve.
        # ================================================================

        fit_plot = pl_fit.triple_pl_func(xplot, result_triple.beta, E_0)

        fit_plot[fit_plot == 0] = np.nan

        ax.plot([], [], " ", label="Triple pl",
            )
        if detailed_legend:

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{\chi²=}$"
                    f"{redchi_triple:.2f}"
                ),
                )

            ax.plot([], [], " ",
                label=(
                    r"$\mathregular{I_0=}$"
                    + f"{I_0:.2e}"
                    + "/(s cm² sr MeV)"
                ),
                )

        ax.plot(
            xplot,
            fit_plot,
            "-b",
            label=(
                r"$\mathregular{\gamma_1=}$"
                f"{gamma1:.2f}"
                r"$\pm$"
                f"{gamma1_err:.2f}"
                "\n"
                r"$\mathregular{\gamma_2=}$"
                f"{gamma2:.2f}"
                r"$\pm$"
                f"{gamma2_err:.2f}"
                "\n"
                r"$\mathregular{\gamma_3=}$"
                f"{gamma3:.2f}"
                r"$\pm$"
                f"{gamma3_err:.2f}"
                "\n"
                r"$\mathregular{\alpha=}$"
                f"{alpha:.2f}"
                "\n"
                r"$\mathregular{\beta=}$"
                f"{beta:.2f}"
            ),
            )

        _plot_energy_marker(
            ax,
            breakp_1,
            breakp_1_err,
            color="blue",
            label_prefix="E_b1=",
            )

        _plot_energy_marker(
            ax,
            breakp_2,
            breakp_2_err,
            color="purple",
            label_prefix="E_b2=",
            )

        _update_result_dataframe(
            result_dataframe,
            redchi=redchi_triple,
            I_0=I_0,
            I0_err=errors[0],
            E_0 = E_0,
            gamma1=gamma1,
            gamma1_err=gamma1_err,
            gamma2=gamma2,
            gamma2_err=gamma2_err,
            gamma3=gamma3,
            gamma3_err=gamma3_err,
            breakp_1=breakp_1,
            breakp_1_err=breakp_1_err,
            breakp_2=breakp_2,
            breakp_2_err=breakp_2_err,
            alpha=alpha,
            beta=beta,
            e_min=e_min,
            e_max=e_max,
            )

    # ========================================================================
    # 12. Save results
    # ========================================================================

    if path is not None:
        with open(path, "wb") as f:
            pickle.dump(result, f)

    if path2 is not None:
        # Physical values (reordered slopes, alpha/beta shape labels).
        result_dataframe.to_csv(path2, sep=";")

    if path3 is not None:
        # Raw ODR values (result.beta as fitted, all errors, E_0, chi^2).
        raw_dataframe = _make_raw_result_dataframe(
            which_fit_final,
            result_final,
            result_dataframe,
            E_0=E_0,
            e_min=e_min,
            e_max=e_max,
            )
        raw_dataframe.to_csv(path3, sep=";")

    
    return result


