"""Three-population model needed by the six mean-PYR Figure panels.

The BiC variables in the source are omitted because every BiC connection is
zero in these particular panels. No frequency estimates or unrelated sweeps
are included. Constants below come from the Figure-generating source cells.
"""
import numpy as np

try:
    from numba import njit
    ACCELERATED = True
except ImportError:
    ACCELERATED = False
    def njit(function):
        """Keep the same implementation usable without optional Numba."""
        return function

REFERENCE_DT = 0.1
REFERENCE_SAMPLES = 100
DURATION = (REFERENCE_SAMPLES - 1) * REFERENCE_DT
DELAY = 5 * REFERENCE_DT
BETA = 10.0
ALPHA_PYR, ALPHA_CCK, ALPHA_PV = 0.5, 0.8, 1.0
MAX_PYR, MAX_CCK, MAX_PV = 30.0, 40.0, 45.0
NOISE_D = 0.001
W_PV_PYR, W_PYR_PV, W_PV_PV = -0.06, 0.03, -0.03
OSCILLATION_AMPLITUDE = 2.0
ORIGINAL_ANGULAR_STEP = 6.23

@njit
def activation(u):
    """Original logistic activation, evaluated without overflow."""
    x = BETA * u
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    z = np.exp(x)
    return z / (1.0 + z)

@njit
def integrate(i_pyr, i_cck, i_pv, w_pv_cck, w_cck_pyr, increments):
    """Original dt=0.1 equations, 99 updates and five-sample delay."""
    dt = REFERENCE_DT
    steps = REFERENCE_SAMPLES - 1
    lag = 5
    rates = np.zeros((3, steps + 1))
    noise_dt = dt
    sigma_pyr = noise_dt * ALPHA_PYR * np.sqrt(2 * ALPHA_PYR * NOISE_D)
    sigma_cck = np.sqrt(2 * ALPHA_CCK * NOISE_D)
    sigma_pv = np.sqrt(2 * ALPHA_PV * NOISE_D)
    for step in range(steps):
        previous = step - lag
        pyr_delay = cck_delay = pv_delay = 0.0
        if previous >= 0:
            pyr_delay, cck_delay, pv_delay = rates[:, previous]
        angle = ORIGINAL_ANGULAR_STEP * (step - 5)
        input_pyr = (W_PV_PYR * pv_delay + w_cck_pyr * cck_delay
                     + i_pyr + OSCILLATION_AMPLITUDE * np.sin(angle))
        input_cck = w_pv_cck * pv_delay + i_cck
        input_pv = W_PV_PV * pv_delay + W_PYR_PV * pyr_delay + i_pv
        dw_pyr, dw_cck, dw_pv = increments[step]
        rates[0, step + 1] = (rates[0, step] + dt * ALPHA_PYR
            * (-rates[0, step] + MAX_PYR * activation(input_pyr)) + sigma_pyr * dw_pyr)
        rates[1, step + 1] = (rates[1, step] + dt * ALPHA_CCK
            * (-rates[1, step] + MAX_CCK * activation(input_cck)) + sigma_cck * dw_cck)
        rates[2, step + 1] = (rates[2, step] + dt * ALPHA_PV
            * (-rates[2, step] + MAX_PV * activation(input_pv)) + sigma_pv * dw_pv)
    return rates

@njit
def sweep(weights_pv_cck, weights_cck_pyr, i_pyr, i_cck, i_pv, seed):
    """Mean PYR activity over all 100 original samples at dt=0.1."""
    np.random.seed(seed)
    result = np.zeros((len(weights_pv_cck), len(weights_cck_pyr)))
    for row in range(len(weights_pv_cck)):
        for column in range(len(weights_cck_pyr)):
            increments = np.random.normal(0, 1, (REFERENCE_SAMPLES - 1, 3)) * np.sqrt(REFERENCE_DT)
            rates = integrate(i_pyr, i_cck, i_pv, weights_pv_cck[row], weights_cck_pyr[column], increments)
            total = 0.0
            for sample in range(REFERENCE_SAMPLES):
                total += rates[0, sample]
            result[row, column] = total / REFERENCE_SAMPLES
    return result
