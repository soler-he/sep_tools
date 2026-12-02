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
# Step 1: for ONE model, run all starting points (user guess + random
#         guesses) and keep the converged, physically valid fit with the
#         lowest reduced chi-squared (res_var).
# Step 2: in the "best" modes, compare the best fit of each candidate
#         model using the BIC (penalises extra parameters).
#
# Fallback to a simpler model happens ONLY if no starting point of the
# requested model produced a converged, physically valid fit.
# ============================================================================

# Models compared by BIC in each "best" mode.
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
    """Check that the fitted breaks/cut-offs of a converged fit make sense."""
    b = result.beta

    # A chi-squared of exactly zero indicates a degenerate fit.
    if result.sum_square == 0.0:
        return False

    if model == "single":
        return True

    if model == "cut":
        cut, exponent = b[2], b[3]
        return exponent != 0 and emin <= cut <= emax

    if model == "double":
        breakp = b[4]
        return emin <= breakp <= emax

    if model == "double_cut":
        alpha, breakp, cut, exponent = b[3], b[4], b[5], b[6]
        # First physical spectral index (depends on the sign of alpha).
        gamma1 = b[1] if alpha > 0 else b[2]

        if exponent == 0:
            return False

        if not (emin < breakp < emax
                and emin < cut < emax
                and cut > breakp):
            return False

        low, high = _break_energy_interval(spec_e, e_err, breakp)
        return gamma1 < 0 and (cut - breakp) > (high - low)

    if model == "triple":
        alpha, beta = b[4], b[5]
        break_low, break_high = b[6], b[7]
        gamma1 = b[1] if alpha > 0 else b[2]

        if not (emin < break_low < emax
                and emin < break_high < emax
                and break_low < break_high):
            return False

        # The triple PL is defined so that the two breaks are actually
        # interchangeable. This means that the 'high' break can become
        # the low break. These cases are rejected because they mess with
        # the meaning of the fit parameters.
        low, high = _break_energy_interval(spec_e, e_err, break_low)
        return ((break_high - break_low) > (high - low)
                and gamma1 < 0
                and (alpha > 0 or beta > 0))

    raise ValueError(f"Unknown model '{model}'.")


def best_fit_of_model(model, starts, spec_e, spec_flux, e_err, flux_err,
                      E_0, maxit, emin, emax):
    """Fit one model from all starting points.

    Returns the converged, physically valid fit with the lowest reduced
    chi-squared, or None if no starting point gave a valid fit.
    """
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


def select_fit(which_fit, starts, spec_e, spec_flux, e_err, flux_err,
               E_0, maxit, emin, emax):
    """Return (model name, ODR result) for the requested fit mode.

    - Single-model modes ("triple", "double_cut", "cut", "double",
      "single"): best fit of that model by reduced chi-squared.
    - "best" modes ("best", "best_sd", "best_cd"): best fit of each
      candidate model by reduced chi-squared, then the model with the
      lowest BIC.
    - Falls back to a simpler mode (see FALLBACK) only if the requested
      mode gives no converged, physically valid fit at all.

    Returns (None, None) if nothing could be fitted.
    """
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
                winner = min(best_per_model,
                             key=lambda m: compute_bic(best_per_model[m]))
                return winner, best_per_model[winner]

        else:
            result = best_fit_of_model(mode, starts, **fit_kwargs)
            if result is not None:
                return mode, result

        mode = FALLBACK[mode]

    return None, None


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
    """
    Store the final reported/physical fit parameters in result_dataframe.

    IMPORTANT:
    The gamma values passed here are the reordered/reporting convention,
    not necessarily result.beta[1:4].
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


def _reorder_double_gammas(
    raw_gamma1,
    raw_gamma2,
    raw_gamma1_err,
    raw_gamma2_err,
    alpha,
    ):
    """
    Convert the raw mathematical-function gamma parameters into the
    physical/plot-order Gamma1 and Gamma2 convention.

    IMPORTANT:
    raw_gamma1/raw_gamma2 refer to the parameters in result.beta.
    They do NOT necessarily correspond to the first/second spectral
    power law in the plotted spectrum.

    For a double power law, the correspondence depends on alpha.
    """

    if alpha > 0:
        gamma1 = raw_gamma1
        gamma1_err = raw_gamma1_err

        gamma2 = raw_gamma2
        gamma2_err = raw_gamma2_err

    else:
        gamma1 = raw_gamma2
        gamma1_err = raw_gamma2_err

        gamma2 = raw_gamma1
        gamma2_err = raw_gamma1_err

    return (gamma1, gamma1_err, gamma2, gamma2_err)


def _reorder_triple_gammas(
    raw_gamma1,
    raw_gamma2,
    raw_gamma3,
    raw_gamma1_err,
    raw_gamma2_err,
    raw_gamma3_err,
    alpha,
    beta,
    ):
    """
    Convert the raw ODR gamma parameters into the physical/plot-order
    Gamma1, Gamma2 and Gamma3 convention.

    IMPORTANT
    ---------
    The triple convolution can exchange the spectral components depending
    on the signs of alpha and beta.

    Therefore:

        result.beta[1] -> raw_gamma1
        result.beta[2] -> raw_gamma2
        result.beta[3] -> raw_gamma3

    are the gamma parameters of the MATHEMATICAL FUNCTION, whereas
    Gamma1/Gamma2/Gamma3 returned here are the physical/plot-order
    spectral indices.

    The plotted function must therefore continue to use:

        pl_fit.triple_pl_func(xplot, result.beta, E_0)

    and NOT the reordered Gamma1/Gamma2/Gamma3.
    """

    if alpha > 0 and beta > 0:

        gamma1 = raw_gamma1
        gamma1_err = raw_gamma1_err

        gamma2 = raw_gamma2
        gamma2_err = raw_gamma2_err

        gamma3 = raw_gamma3
        gamma3_err = raw_gamma3_err

    elif alpha < 0 and beta > 0:

        gamma1 = raw_gamma2
        gamma1_err = raw_gamma2_err

        gamma2 = raw_gamma1
        gamma2_err = raw_gamma1_err

        gamma3 = raw_gamma3
        gamma3_err = raw_gamma3_err

    elif beta < 0 and alpha > 0:

        gamma1 = raw_gamma1
        gamma1_err = raw_gamma1_err

        gamma2 = raw_gamma3
        gamma2_err = raw_gamma3_err

        gamma3 = raw_gamma2
        gamma3_err = raw_gamma2_err

    elif alpha < 0 and beta < 0:

        gamma1 = raw_gamma3
        gamma1_err = raw_gamma3_err

        gamma2 = raw_gamma2
        gamma2_err = raw_gamma2_err

        gamma3 = raw_gamma1
        gamma3_err = raw_gamma1_err

    else:
        raise ValueError(
            "alpha and beta cannot be zero when determining "
            "the triple-power-law gamma ordering.")

    return (gamma1, gamma1_err, gamma2, 
            gamma2_err, gamma3, gamma3_err)


def _apply_triple_sign_convention(gamma1, gamma2, gamma3, alpha, beta, ):
    """
    Preserve the existing alpha/beta sign convention used by the code.

    This function ONLY changes the reported alpha/beta convention.

    It does NOT modify the raw ODR parameter vector and therefore does
    not modify the plotted mathematical function.
    """

    if gamma1 > gamma2 and gamma2 > gamma3:

        if alpha < 0 and beta > 0:
            alpha = abs(alpha)

        if alpha > 0 and beta < 0:
            beta = abs(beta)

        if alpha < 0 and beta < 0:
            alpha = abs(alpha)
            beta = abs(beta)

    elif gamma1 > gamma2 and gamma2 < gamma3:

        if alpha > 0 and beta > 0:
            beta = -abs(beta)

        if alpha < 0 and beta > 0:
            a = alpha
            b = beta
            alpha = b
            beta = a

        if alpha < 0 and beta < 0:
            alpha = abs(alpha)

    elif gamma1 < gamma2 and gamma2 > gamma3:

        if alpha > 0 and beta > 0:
            alpha = -abs(alpha)

        if alpha > 0 and beta < 0:
            a = alpha
            b = beta
            alpha = b
            beta = a

        if alpha < 0 and beta < 0:
            beta = -abs(beta)

    return alpha, beta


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
    iterations=10,
    maxit=10000,
    path=None,
    path2=None,
    detailed_legend=False,
    ):
    """
    Fit the data to a single, double, triple, cutoff, or
    double-power-law + cutoff model.

    Fit selection
    -------------
    The starting points are the user guesses plus, if ``use_random`` is
    True, ``iterations`` sets of random guesses.

    - Single-model modes ("triple", "double_cut", "cut", "double",
      "single"): the model is fitted from all starting points and the
      converged, physically valid fit with the lowest reduced
      chi-squared is kept. A simpler model is used only if NO starting
      point gives a valid fit (triple -> double_cut -> best_cd,
      double -> single, cut -> single).
    - "best" modes ("best", "best_sd", "best_cd"): each candidate model
      is fitted as above, and the models are then compared using the
      BIC (lowest wins).

    Parameters
    ----------
    The mathematical ODR parameters and the reported physical parameters
    are deliberately kept separate.

    In particular, for the double and triple models:

        result_final.beta[1:4]

    are the raw gamma parameters of the mathematical convolution.

    The reported Gamma1/Gamma2/Gamma3 values are reordered according
    to alpha and beta so that they correspond to the physical/plot-order
    spectral components.

    The plotted curve ALWAYS uses the raw ODR parameter vector.
    """

    # ========================================================================
    # 1. Prepare guesses
    # ========================================================================

    if g2_guess is None:
        g2_guess = g1_guess - 0.1

    if g3_guess is None:
        g3_guess = g2_guess - 0.1

    spec_e = np.asarray(spec_e)
    spec_flux = np.asarray(spec_flux)
    e_err = np.asarray(e_err)
    flux_err = np.asarray(flux_err)

    if e_min is None:
        e_min = spec_e[0]

    if e_max is None:
        e_max = spec_e[-1]

    if I0_guess is None:
        absolute_val_array = np.abs(spec_e - 1)
        smallest_difference_index = absolute_val_array.argmin()
        I0_guess = spec_flux[smallest_difference_index]

    # ========================================================================
    # 2. Generate random-search arrays
    # ========================================================================

    g1_start_value = -np.abs(g1_guess) * 10.0
    g2_start_value = -np.abs(g2_guess) * 10.0
    g3_start_value = -np.abs(g3_guess) * 10.0

    g1_end_value = np.abs(g1_guess) * 10.0
    g2_end_value = np.abs(g2_guess) * 10.0
    g3_end_value = np.abs(g3_guess) * 10.0

    g1_step = np.abs(g1_guess / 4.0)
    g2_step = np.abs(g2_guess / 4.0)
    g3_step = np.abs(g3_guess / 4.0)

    if use_random:

        gamma1_array = closest_values(
            np.arange(g1_start_value, g1_end_value, g1_step),
            g1_guess)

        gamma2_array = closest_values(
            np.arange(g2_start_value, g2_end_value, g2_step),
            g2_guess)

        gamma3_array = closest_values(
            np.arange(g3_start_value, g3_end_value, g3_step),
            g3_guess)

        I0_array = np.arange(
            I0_guess / 100.0,
            I0_guess * 100.0,
            I0_guess / 500.0)

        a1_array = np.arange(0.01, 0.1, 0.01)
        a2_array = np.arange(0.1, 1.0, 0.05)
        a3_array = np.arange(1, 10, 0.5)
        a4_array = np.arange(10, 100, 10)
        a5_array = np.arange(100, 220, 20)

        alpha_array = np.hstack((a1_array, a2_array, a3_array, a4_array, a5_array))
        alpha_array = closest_values(alpha_array, alpha_guess)

        beta_array = np.hstack((a1_array, a2_array, a3_array, a4_array, a5_array))
        beta_array = closest_values(beta_array, beta_guess)

        if e_max < 0.1:

            break_array_low = np.arange( e_min, e_max, 0.001)

        elif e_max < 1.0:

            b1_array = np.arange(e_min, 0.1, 0.001)
            b2_array = np.arange(0.1, e_max, 0.005)

            break_array_low = np.hstack((b1_array, b2_array))

        elif e_max < 10:

            b1_array = np.arange(e_min, 0.1, 0.001)
            b2_array = np.arange(0.1, 1, 0.005)
            b3_array = np.arange(1, e_max, 0.01)

            break_array_low = np.hstack((b1_array, b2_array, b3_array))

        else:

            b1_array = np.arange(e_min, 0.1, 0.001)
            b2_array = np.arange(0.1, 1, 0.005)
            b3_array = np.arange(1, 10, 0.01)
            b4_array = np.arange(10, e_max, 1)

            break_array_low = np.hstack((b1_array, b2_array, b3_array, b4_array))

        break_array_high = break_array_low[1:]
        cut_array = break_array_low[1:]

        break_array_low = closest_values(break_array_low, break_low_guess)

        break_array_high = closest_values(break_array_high, break_high_guess)

        cut_array = closest_values(cut_array, cut_guess)

    # ========================================================================
    # 3. Plot/data preparation
    # ========================================================================

    color = {"sun": "crimson", "asun": "orange", "north": "darkslateblue", "south": "c"}

    xplot = np.logspace(
        np.log10(np.nanmin(spec_e)),
        np.log10(np.nanmax(spec_e)),
        num=500,
        )

    xplot = xplot[
        np.where(
            (xplot >= e_min)
            & (xplot <= e_max)
        )[0]]

    fit_ind = np.where(
        (spec_e >= e_min)
        & (spec_e <= e_max)
        & np.isfinite(spec_flux)
        & np.isfinite(flux_err)
        )[0]

    spec_e = spec_e[fit_ind]
    spec_flux = spec_flux[fit_ind]
    e_err = e_err[fit_ind]
    flux_err = flux_err[fit_ind]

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

    emin_phys, emax_phys = _physical_limits(spec_e, e_min, e_max)

    which_fit_final, result_final = select_fit(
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
        )

    # ========================================================================
    # 6. Check that something was actually fitted
    # ========================================================================

    if result_final is None:

        raise RuntimeError("No valid fit was obtained for "
            f"which_fit='{which_fit}'.")

    result = result_final

    result_dataframe = _make_result_dataframe(which_fit_final)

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
        alpha = result_double.beta[3]
        I_0 = result_double.beta[0]

        redchi_double = result_double.res_var

        errors = _get_fit_errors(result_double)

        breakp_1_err = errors[4]

        # ------------------------------------------------------------
        # Raw mathematical gamma parameters.
        #
        # These are NOT necessarily the first and second physical
        # power-law segments in the plotted spectrum.
        # ------------------------------------------------------------

        raw_gamma1 = result_double.beta[1]
        raw_gamma2 = result_double.beta[2]

        raw_gamma1_err = errors[1]
        raw_gamma2_err = errors[2]

        
        (   gamma1,
            gamma1_err,
            gamma2,
            gamma2_err,
        ) = _reorder_double_gammas(
            raw_gamma1,
            raw_gamma2,
            raw_gamma1_err,
            raw_gamma2_err,
            alpha,
        )

        # Preserve the existing alpha convention.
        if gamma1 < gamma2 and alpha > 0:
            alpha = -abs(alpha)

        elif gamma2 < gamma1 and alpha < 0:
            alpha = abs(alpha)

        # IMPORTANT:
        # The plot uses the ORIGINAL ODR parameter vector.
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
        alpha = result_cut.beta[3]

        redchi_cut = result_cut.res_var

        errors = _get_fit_errors(result_cut)

        breakp_1_err = errors[4]
        cut_err = errors[5]

        I_0 = result_cut.beta[0]
        exponent = result_cut.beta[6]

        # ------------------------------------------------------------
        # Raw mathematical gamma parameters.
        # ------------------------------------------------------------

        raw_gamma1 = result_cut.beta[1]
        raw_gamma2 = result_cut.beta[2]

        raw_gamma1_err = errors[1]
        raw_gamma2_err = errors[2]

        (   gamma1,
            gamma1_err,
            gamma2,
            gamma2_err,
        ) = _reorder_double_gammas(
            raw_gamma1,
            raw_gamma2,
            raw_gamma1_err,
            raw_gamma2_err,
            alpha,
        )

        # Preserve existing alpha sign convention.
        if gamma1 < gamma2 and alpha > 0:
            alpha = -abs(alpha)

        elif gamma2 < gamma1 and alpha < 0:
            alpha = abs(alpha)

        # IMPORTANT:
        # Use raw ODR parameters for the mathematical function.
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

        alpha = result_triple.beta[4]
        beta = result_triple.beta[5]

        redchi_triple = result_triple.res_var

        errors = _get_fit_errors(result_triple)

        breakp_1_err = errors[6]
        breakp_2_err = errors[7]

        I_0 = result_triple.beta[0]

        # ================================================================
        # RAW MATHEMATICAL GAMMAS
        # ================================================================
        #
        # These are the parameters that belong to the mathematical
        # convolution function.
        #
        # They are deliberately NOT assumed to be the physical spectral
        # Gamma1/Gamma2/Gamma3 ordering.
        #
        # The plotted curve below uses these parameters directly through
        #
        #     pl_fit.triple_pl_func(xplot, result_triple.beta, E_0)
        #
        # ================================================================

        raw_gamma1 = result_triple.beta[1]
        raw_gamma2 = result_triple.beta[2]
        raw_gamma3 = result_triple.beta[3]

        raw_gamma1_err = errors[1]
        raw_gamma2_err = errors[2]
        raw_gamma3_err = errors[3]

        # ================================================================
        # PHYSICAL / PLOT-ORDER GAMMAS
        # ================================================================
        #
        # Because alpha and beta can be positive or negative, the
        # convolution can exchange which raw mathematical gamma appears
        # as the first, second, or third physical power-law component.
        #
        # Therefore the reported Gamma1/Gamma2/Gamma3 are reordered here.
        #
        # THIS DOES NOT CHANGE THE FUNCTION BEING PLOTTED.
        # ================================================================

        (   gamma1,
            gamma1_err,
            gamma2,
            gamma2_err,
            gamma3,
            gamma3_err,
        ) = _reorder_triple_gammas(
            raw_gamma1,
            raw_gamma2,
            raw_gamma3,
            raw_gamma1_err,
            raw_gamma2_err,
            raw_gamma3_err,
            alpha,
            beta,
        )

        # ================================================================
        # Reported alpha/beta convention
        # ================================================================

        alpha, beta = _apply_triple_sign_convention(
            gamma1,
            gamma2,
            gamma3,
            alpha,
            beta,
            )

        # ================================================================
        # PLOT THE ACTUAL MATHEMATICAL FUNCTION
        # ================================================================
        #
        # DO NOT replace result_triple.beta by gamma1/gamma2/gamma3.
        #
        # The plotted function is the actual ODR mathematical model.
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

    # BIC of the selected fit (useful when comparing models afterwards).
    result_dataframe["BIC"] = compute_bic(result_final)

    # ========================================================================
    # 12. Save results
    # ========================================================================

    if path is not None:
        with open(path, "wb") as f:
            pickle.dump(result, f)

    if path2 is not None:
        result_dataframe.to_csv(path2, sep=";")

    return result





