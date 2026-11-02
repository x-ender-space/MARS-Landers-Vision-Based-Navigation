from __future__ import annotations

import numpy as np

from velarya.common import testing as T
from velarya.synth.atmosphere.descent import AtmoParams, descent_atmosphere
from velarya.synth.geometry.dtm_geometry import illum_geometry, surface_normals
from velarya.synth.geometry.raycast import cast_shadow_mask
from velarya.synth.photometry.albedo import AcqGeometry, recover_albedo
from velarya.synth.photometry.hapke import hapke_reflectance
from velarya.synth.photometry.hapke_inverse import invert_hapke_w
from velarya.synth.render.renderer import FakeRenderer
from velarya.synth.render.roundtrip import roundtrip_test
from velarya.synth.schema.config import photometry_v001
from velarya.synth.schema.frame_record import FrameRecord, SensorBlock
from velarya.synth.sensor.sensor_model import SensorParams, render_sensor

# A repeatable acquisition geometry: sun ~40 deg elevation, nadir view.
_SUN = np.array([np.cos(np.deg2rad(40.0)), 0.0, np.sin(np.deg2rad(40.0))])
_VIEW = np.array([0.0, 0.0, 1.0])


def _geom(dem, gsd):
    n = surface_normals(dem, gsd)
    return illum_geometry(n, _SUN, _VIEW)


# --- Hapke + inversion -------------------------------------------------------


def test_hapke_monotone_in_w():
    mu0 = np.array([0.7])
    mu = np.array([1.0])
    r_lo = hapke_reflectance(0.3, mu0, mu, 40.0)
    r_hi = hapke_reflectance(0.7, mu0, mu, 40.0)
    assert r_hi > r_lo


def test_inversion_recovers_known_albedo():
    dem = T.synthetic_dtm(hw=48, relief_m=30.0, seed=1)
    geom = _geom(dem, 5.0)
    w_true = np.full(dem.shape, 0.55)
    IF = hapke_reflectance(w_true, geom.mu0, geom.mu, geom.phase_deg)
    w_est, residual = invert_hapke_w(IF, geom.mu0, geom.mu, geom.phase_deg)
    valid = np.isfinite(w_est)
    assert np.nanmax(np.abs(w_est[valid] - 0.55)) < 1e-2


# --- Stage A albedo masking --------------------------------------------------


def test_recover_albedo_masks_shadows():
    dem = T.synthetic_dtm(hw=48, relief_m=120.0, seed=2)  # tall relief -> real shadows
    geom = _geom(dem, 5.0)
    IF = hapke_reflectance(np.full(dem.shape, 0.5), geom.mu0, geom.mu, geom.phase_deg)
    prod = recover_albedo(IF, dem, 5.0, AcqGeometry(_SUN, _VIEW))
    shadow = cast_shadow_mask(dem, 5.0, _SUN)
    # every shadowed pixel must be invalid (NaN albedo)
    assert not prod.valid_mask[shadow].any()
    assert np.isnan(prod.w[shadow]).all()


# --- THE ROUND-TRIP GATE (companion spec §12, first gate) --------------------


def test_roundtrip_gate_v1_pixel_exact_on_valid():
    # gentle relief so most pixels are lit (valid); the gate is about pixel-exactness there
    dem = T.synthetic_dtm(hw=64, relief_m=8.0, seed=3)
    geom = _geom(dem, 5.0)
    w_true = 0.3 + 0.4 * (np.sin(np.linspace(0, 3, dem.shape[0]))[:, None] * 0.5 + 0.5)
    w_true = np.broadcast_to(w_true, dem.shape).copy()
    IF = hapke_reflectance(w_true, geom.mu0, geom.mu, geom.phase_deg)

    report = roundtrip_test(
        IF, dem, 5.0, AcqGeometry(_SUN, _VIEW), renderer=FakeRenderer(), tol_psnr_db=40.0
    )
    assert report.passed
    assert report.psnr_db > 40.0  # analytic round trip recovers the input on valid pixels
    assert report.valid_fraction > 0.5


# --- Stage C atmosphere ------------------------------------------------------


def test_haze_decreases_as_altitude_drops():
    rng = np.random.default_rng(0)
    rad = 0.5 + 0.2 * rng.random((32, 32))
    atmo = AtmoParams(tau_total=1.5)
    high = descent_atmosphere(rad, altitude_m=8000.0, atmo=atmo)
    low = descent_atmosphere(rad, altitude_m=200.0, atmo=atmo)
    # lower altitude -> less haze -> contrast preserved -> higher variance
    assert low.std() > high.std()


def test_skylight_lifts_shadows():
    rad = np.zeros((16, 16))
    shadow = np.ones((16, 16), dtype=bool)
    atmo = AtmoParams(tau_total=2.0, skylight_coeff=0.1)
    out = descent_atmosphere(rad, altitude_m=100.0, atmo=atmo, shadow_mask=shadow)
    assert out.mean() > 0.0  # deep shadow is not pure black


# --- Stage D sensor ----------------------------------------------------------


def test_sensor_output_shape_dtype_and_reproducible():
    rad = np.full((32, 32), 0.4)
    p = SensorParams(motion_blur_px=0.0, plume_density=0.0)
    a = render_sensor(rad, p, seed=7)
    b = render_sensor(rad, p, seed=7)
    assert a.dtype == np.uint8 and a.shape == (32, 32)
    assert np.array_equal(a, b)  # seedable / reproducible


def test_vignette_darkens_corners():
    rad = np.full((64, 64), 0.5)
    p = SensorParams(read_noise=0.0, vignette=0.5, plume_density=0.0)
    img = render_sensor(rad, p, seed=0).astype(float)
    center = img[28:36, 28:36].mean()
    corner = img[:6, :6].mean()
    assert center > corner


def test_plume_occludes_bottom():
    rad = np.full((40, 40), 0.2)
    clean = render_sensor(rad, SensorParams(plume_density=0.0), seed=1).astype(float)
    dusty = render_sensor(rad, SensorParams(plume_density=0.9), seed=1).astype(float)
    # bottom rows brightened by brownout dust
    assert dusty[-5:].mean() > clean[-5:].mean()


# --- schema + config ---------------------------------------------------------


def test_frame_record_json_roundtrip_and_validation():
    rec = FrameRecord(
        frame_id="SYN_JEZERO_00000001",
        altitude_m=1240.0,
        sun_azimuth_deg=210.0,
        sun_elevation_deg=32.0,
        phase_angle_deg=41.5,
        tau_total=0.72,
        airlight=[0.14, 0.09, 0.06],
        hapke_params={"w": 0.55, "xi": -0.3, "B0": 1.0, "h": 0.06, "theta_bar": 20.0},
        albedo_source_id="JEZERO_HIRISE_ortho_v3",
        shadow_mask_id="SYN_JEZERO_00000001_shadow.png",
        sensor=SensorBlock(camera="LCAM-like", fov_deg=65.0, noise_seed=12345),
    )
    rec.validate_physical()
    back = FrameRecord.from_json(rec.to_json())
    assert back == rec


def test_frame_record_rejects_superphysical_albedo():
    import pytest

    rec = FrameRecord(
        frame_id="x",
        altitude_m=1.0,
        sun_azimuth_deg=0.0,
        sun_elevation_deg=10.0,
        phase_angle_deg=10.0,
        tau_total=0.5,
        airlight=[0.1],
        hapke_params={"w": 1.5},  # > 1 is unphysical
        albedo_source_id="a",
        shadow_mask_id="m",
        sensor=SensorBlock(camera="c", fov_deg=10.0),
    )
    with pytest.raises(ValueError, match="albedo w out of"):
        rec.validate_physical()


def test_photometry_config_hash_stable():
    assert photometry_v001().content_hash() == photometry_v001().content_hash()


def test_distortion_identity_when_zero_coeffs():
    from velarya.synth.sensor.projection import CameraSpec, apply_distortion

    rng = np.random.default_rng(0)
    img = rng.random((24, 24))
    cam = CameraSpec(
        focal_px=20.0,
        principal_pt=(12.0, 12.0),
        fov_deg=60.0,
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    out = apply_distortion(img, cam)
    assert np.allclose(out, img, atol=1e-9)  # no distortion -> identity remap


def test_distortion_handles_color():
    from velarya.synth.sensor.projection import CameraSpec, apply_distortion

    img = np.random.default_rng(1).random((16, 16, 3))
    cam = CameraSpec(
        focal_px=15.0,
        principal_pt=(8.0, 8.0),
        fov_deg=60.0,
        distortion=(0.1, 0.0, 0.0, 0.0, 0.0),
    )
    out = apply_distortion(img, cam)
    assert out.shape == (16, 16, 3)
