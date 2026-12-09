"""Receiver conversions and a conservative IM/DD OOK link model."""
import numpy as np

def dbm_to_watt(dbm: float) -> float:
    return float(10.0 ** ((dbm - 30.0) / 10.0))

def watt_to_dbm(watt: float) -> float:
    return float(-np.inf if watt <= 0 else 10.0 * np.log10(watt) + 30.0)

def electrical_snr(signal_w: float, responsivity_a_w: float = 0.8,
                   bandwidth_hz: float = 1e9, temperature_k: float = 300.0,
                   load_ohm: float = 50.0, background_a: float = 2e-6,
                   dark_a: float = 1e-9) -> float:
    """Electrical SNR including shot and thermal noise (linear ratio)."""
    q = 1.602176634e-19
    k = 1.380649e-23
    photocurrent = responsivity_a_w * max(signal_w, 0.0)
    shot = 2*q*(photocurrent + background_a + dark_a)*bandwidth_hz
    thermal = 4*k*temperature_k*bandwidth_hz/load_ohm
    return float(photocurrent**2 / max(shot + thermal, np.finfo(float).tiny))

def ook_ber(snr_linear: float) -> float:
    """Coherent-equivalent OOK proxy, monotone and configurable by SNR."""
    return float(0.5 * np.exp(-max(snr_linear, 0.0) / 2.0))
