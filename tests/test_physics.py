import numpy as np
from physics.fog_model import fog_attenuation
from physics.fso_channel import beam_wander_variance, aperture_aware_wander_gain
from physics.receiver import dbm_to_watt, watt_to_dbm, ook_ber
from physics.turbulence_model import gamma_gamma_fading

def test_fog_reference():
    assert np.isclose(fog_attenuation(1.35, 1550)*3, 21.2, atol=.4)

def test_gamma_gamma_mean_and_variance():
    x, _, _, _ = gamma_gamma_fading(1e-15, 3000, 1550e-9, 50000, 4)
    assert abs(x.mean()-1) < .03
    assert x.var() > 0

def test_wander_scaling_and_bounds():
    a = beam_wander_variance(1e-15, 3000, .01)
    b = beam_wander_variance(1e-15, 3000, .04)
    assert a > b
    h = aperture_aware_wander_gain(.025, .055, np.sqrt(a))
    assert 0 < h <= 1

def test_conversions_and_ber_monotonicity():
    assert np.isclose(watt_to_dbm(dbm_to_watt(10)), 10)
    assert ook_ber(10) < ook_ber(1)
