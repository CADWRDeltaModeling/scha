from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from scha.bands import BAND_LINES, band_cpd, parse_bands, parse_sacrificial
from scha.gains import gains, gains_state_space
from scha.params import SCHAParams
from scha.requirements import CompiledRequirements, Requirements, subtide_gap_grid
from scha.timestep import lambdas_from_cpd


def _params(step_h, bands=("D1", "D2", "D3", "D4"), n=3):
    lam = lambdas_from_cpd([band_cpd(b) for b in bands], step_h)
    return SCHAParams(m=2, n=n, rho=0.985 ** (4 * step_h), lambdas=list(lam), sigma2_eps=2.5e-3,
                      sigma2_zeta=2e-7 * step_h ** 3 / 0.25 ** 3,
                      sigma2_kappa=[5e-10, 2e-10, 2e-11, 1e-11][: len(bands)])


def test_parse_bands_and_sacrificial():
    assert parse_bands("D1-D6") == ["D1", "D2", "D3", "D4", "D5", "D6"]
    assert parse_bands("D4,D1,D2") == ["D1", "D2", "D4"]
    assert parse_bands(["D2", "D1"]) == ["D1", "D2"]
    with pytest.raises(ValueError):
        parse_bands("D0-D3")
    with pytest.raises(ValueError):
        parse_bands("D3-D1")
    b = parse_bands("D1-D6")
    assert parse_sacrificial(2, b) == ["D5", "D6"]
    assert parse_sacrificial(0, b) == []
    assert parse_sacrificial(None, b) == []
    assert parse_sacrificial("D5-D6", b) == ["D5", "D6"]
    with pytest.raises(ValueError):
        parse_sacrificial("D7", b)
    assert band_cpd("D2") == pytest.approx(24.0 / 12.4206012)
    assert BAND_LINES["D1"][0] == pytest.approx(0.83) and BAND_LINES["D1"][-1] == pytest.approx(1.13)


@pytest.mark.parametrize("step_h", [0.1, 0.25, 1.0])
def test_closed_form_gains_match_state_space(step_h):
    p = _params(step_h)
    f = np.linspace(0.05, 12.0 / step_h - 0.05, 400)
    g = gains(p, f, step_h)
    assert np.abs(g - gains_state_space(p, f, step_h)).max() < 1e-6
    assert np.all(g.sum(axis=0) <= 1.0 + 1e-12)


@pytest.mark.parametrize("phi", [0.0, 0.9, 0.99])
def test_damped_trend_gains_match_state_space(phi):
    step_h = 0.25
    p = replace(_params(step_h), phi=phi)
    f = np.linspace(0.01, 47.9, 400)
    assert np.abs(gains(p, f, step_h) - gains_state_space(p, f, step_h)).max() < 1e-6
    near = gains(replace(p, phi=1.0 - 1e-12), f, step_h)
    assert np.abs(near - gains(_params(step_h), f, step_h)).max() < 1e-6
    with pytest.raises(ValueError):
        replace(p, m=1)
    with pytest.raises(ValueError):
        replace(p, phi=1.0)


def test_gap_grid_and_margins():
    bands = parse_bands("D1-D6")
    grid = subtide_gap_grid(bands, 0.25)
    assert grid.max() == pytest.approx(47.9)
    for b in bands:  # no grid point inside a band's line set
        lines = BAND_LINES[b]
        assert not np.any((grid >= lines.min()) & (grid <= lines.max()))
    p = _params(0.25)
    bands4 = ["D1", "D2", "D3", "D4"]
    creq = CompiledRequirements.build(Requirements(sacrificial=0, post_filter=None), bands4, 0.25)
    rep = creq.report(p)
    g = creq.margins(p)
    n1 = BAND_LINES["D1"].size
    # passband margins are log(G) - log(1 - delta)
    assert np.exp(g[:n1].min()) * 0.99 == pytest.approx(rep["D1_min_gain"])
    assert rep["D1_min_gain"] == pytest.approx(gains(p, BAND_LINES["D1"], 0.25)[1].min())
    assert set(rep) >= {f"{b}_min_gain" for b in bands4}
    # sacrificing D3, D4 removes their passband rows
    creq2 = CompiledRequirements.build(Requirements(sacrificial=2, post_filter=None), bands4, 0.25)
    nlines = BAND_LINES["D3"].size + BAND_LINES["D4"].size
    assert creq2.margins(p).size == g.size - nlines


def test_harmonic_cap_placement_and_margins():
    from scha.bands import MAX_BAND
    from scha.requirements import unheld_harmonic_lines
    req = ["D1", "D2", "D3", "D4"]
    unheld = np.concatenate([BAND_LINES[f"D{j}"] for j in range(5, MAX_BAND + 1)])
    above = np.arange(MAX_BAND + 1, int(47.9 / band_cpd("D1")) + 1) * band_cpd("D1")
    # every band, not only D4, is capped on all unheld harmonics D5.. up to Nyquist - 0.1
    for b in req:
        np.testing.assert_allclose(unheld_harmonic_lines(b, req, 0.25), np.r_[unheld, above])
    # a sacrificial band is not capped on its own lines
    own = unheld_harmonic_lines("D5", req, 0.25)
    assert not np.isin(BAND_LINES["D5"], own).any() and np.isin(BAND_LINES["D6"], own).all()
    assert np.all(unheld_harmonic_lines("D4", req, 2.0) < 6.0 - 0.1)  # lines near Nyquist dropped
    p = _params(0.25)
    base = CompiledRequirements.build(Requirements(sacrificial=0, post_filter=None), req, 0.25)
    creq = CompiledRequirements.build(Requirements(sacrificial=0, post_filter=None, harmonic_cap=0.5), req, 0.25)
    m = creq.margins(p)
    nf = unheld.size + above.size
    assert m.size == base.margins(p).size + 4 * nf
    g = gains(p, np.r_[unheld, above], 0.25)
    np.testing.assert_allclose(m[-nf:], np.log(0.5) - np.log(g[4]))
    assert creq.report(p)["D2_harmonic_max_gain"] == pytest.approx(g[2].max())


def test_sub_raw_cap_grid_and_margins():
    p = _params(0.25)
    bands4 = ["D1", "D2", "D3", "D4"]
    base = CompiledRequirements.build(Requirements(sacrificial=0), bands4, 0.25)
    creq = CompiledRequirements.build(Requirements(sacrificial=0, sub_raw_cap=0.1), bands4, 0.25)
    grid = subtide_gap_grid(bands4, 0.25)
    above = grid[grid > BAND_LINES["D2"].max()]
    m = creq.margins(p)
    assert m.size == base.margins(p).size + above.size
    # raw gain, no post-filter, so the D1/D2 gap is excluded and H is not applied
    np.testing.assert_allclose(m[-above.size:], np.log(0.1) - np.log(gains(p, above, 0.25)[0]))
    rep = creq.report(p)
    assert rep["subtide_raw_max_gain"] == pytest.approx(gains(p, above, 0.25)[0].max())
    assert rep["subtide_raw_max_gain_cpd"] > BAND_LINES["D2"].max()


def test_default_crossover_guard_rejects_d1_taking_the_subtide():
    p = _params(0.25)
    bands4 = ["D1", "D2", "D3", "D4"]
    creq = CompiledRequirements.build(Requirements(sacrificial=0), bands4, 0.25)
    k = creq._cross_index
    assert creq._f[k] == pytest.approx(0.15)
    assert creq.margins(p)[k] > 0
    bad = replace(p, sigma2_zeta=1e-25, sigma2_kappa=[4e-6] + list(p.sigma2_kappa[1:]))
    assert creq.margins(bad)[k] < 0
    assert CompiledRequirements.build(Requirements(sacrificial=0, sub_cross=None), bands4, 0.25)._cross_index is None


def test_post_filter_response_matches_vtools_impulse():
    pytest.importorskip("vtools")
    from vtools.functions.filter import cosine_lanczos
    from scha.gains import cosine_lanczos_response
    for freq, step_h in (("15min", 0.25), ("h", 1.0)):
        n = 2 ** 14
        x = np.zeros(n)
        x[n // 2] = 1.0
        h = np.nan_to_num(cosine_lanczos(pd.Series(x, index=pd.date_range("2000-01-01", periods=n, freq=freq)),
                                         cutoff_period="18h").to_numpy())
        f = np.fft.rfftfreq(n, d=step_h / 24.0)
        H = np.abs(np.fft.rfft(h))
        sel = f < 4.0
        assert np.abs(cosine_lanczos_response(18.0, f[sel], step_h) - H[sel]).max() < 1e-8
