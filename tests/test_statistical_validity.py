"""
Statistical validity checks: known-tail GPD recovery, copula marginal
uniformity, and fixed-seed reproducibility of bootstrap and correlated MC.
"""

import logging

import numpy as np
import pytest
from scipy import stats

from catia.config import SIMULATION_CONFIG
from catia.correlation import ClaytonCopula, GumbelCopula, simulate_correlated_perils
from catia.extreme_value import ExtremeValueAnalyzer, _gpd_neg_log_likelihood, analyze_tail_risk
from catia.financial_impact import (
    FinancialImpactSimulator,
    MultiPerilSimulator,
    run_multi_peril_analysis,
)
from catia.uncertainty import RiskMetricUncertainty, quantify_risk_uncertainty


@pytest.fixture(autouse=True)
def _quiet_and_single_process():
    logging.disable(logging.CRITICAL)
    orig = SIMULATION_CONFIG.get("n_jobs", 1)
    SIMULATION_CONFIG["n_jobs"] = 1
    yield
    SIMULATION_CONFIG["n_jobs"] = orig
    logging.disable(logging.NOTSET)


def _rel_rmse(estimates, truth):
    est = np.asarray(estimates, dtype=float)
    return float(np.sqrt(np.mean(((est - truth) / truth) ** 2)))


class TestGPDKnownTailRecovery:
    XI, SIGMA = 0.3, 2.5e8  # dollar-scale heavy tail

    def _replicate(self, n_reps=40, n=4000, p=0.999):
        true_q = stats.genpareto.ppf(p, self.XI, scale=self.SIGMA)
        ours, ref = [], []
        for rep in range(n_reps):
            rng = np.random.default_rng(10_000 + rep)
            x = stats.genpareto.rvs(self.XI, scale=self.SIGMA, size=n, random_state=rng)
            u = np.percentile(x, 90)
            a = ExtremeValueAnalyzer(x)
            a.fit_gpd(threshold=u, method="mle")
            ours.append(a.gpd_var(p))
            y = x[x > u] - u
            c, _, sc = stats.genpareto.fit(y, floc=0)
            zeta = y.size / x.size
            ref.append(u + sc / c * ((zeta / (1 - p)) ** c - 1))
        return _rel_rmse(ours, true_q), _rel_rmse(ref, true_q)

    def test_q999_rmse_matches_reference_fit(self):
        ours, ref = self._replicate()
        assert ours <= ref * 1.05 + 0.005, f"ours={ours:.2%} ref={ref:.2%}"
        assert ours < 0.20, f"ours={ours:.2%}"

    def test_mle_likelihood_not_worse_than_scipy(self):
        for seed in range(15):
            y = stats.genpareto.rvs(0.25, scale=1.0, size=400, random_state=seed)
            a = ExtremeValueAnalyzer(y)
            fit = a.fit_gpd(threshold=0.0, method="mle")
            ours = _gpd_neg_log_likelihood(np.array([fit.shape, np.log(fit.scale)]), y)
            c, _, sc = stats.genpareto.fit(y, floc=0)
            ref = _gpd_neg_log_likelihood(np.array([c, np.log(sc)]), y)
            assert ours <= ref + 1e-6

    def test_mle_is_scale_invariant(self):
        y = stats.genpareto.rvs(0.2, scale=1.0, size=1500, random_state=3)
        small = ExtremeValueAnalyzer(y).fit_gpd(threshold=0.0, method="mle")
        large = ExtremeValueAnalyzer(y * 1e9).fit_gpd(threshold=0.0, method="mle")
        assert small.scale > 0 and large.scale > 0
        assert large.shape == pytest.approx(small.shape, abs=1e-4)
        assert large.scale / 1e9 == pytest.approx(small.scale, rel=1e-4)

    @pytest.mark.parametrize("method", ["mom", "pwm"])
    @pytest.mark.parametrize("xi", [0.0, 0.2])
    def test_moment_estimators_recover_shape(self, method, xi):
        y = stats.genpareto.rvs(xi, scale=1.0, size=50_000, random_state=11)
        fit = ExtremeValueAnalyzer(y).fit_gpd(threshold=0.0, method=method)
        assert fit.shape == pytest.approx(xi, abs=0.05)
        assert fit.scale == pytest.approx(1.0, rel=0.08)

    def test_bounded_tail_negative_xi_recovery(self):
        y = stats.genpareto.rvs(-0.25, scale=1e7, size=5000, random_state=19)
        fit = ExtremeValueAnalyzer(y).fit_gpd(threshold=0.0, method="mle")
        assert fit.shape == pytest.approx(-0.25, abs=0.05)
        assert fit.scale == pytest.approx(1e7, rel=0.08)

    def test_var_99_not_overwritten_by_995(self):
        x = stats.genpareto.rvs(0.25, scale=1e6, size=5000, random_state=5)
        out = analyze_tail_risk(x)
        assert out["var_estimates"]["var_99"] < out["var_estimates"]["var_99_5"]


class TestArchimedeanCopulaMarginals:
    @pytest.mark.parametrize("theta", [1.0, 1.5, 2.0, 4.0, 25.0])
    def test_gumbel_marginals_uniform_and_tau(self, theta):
        u = GumbelCopula(theta=theta).sample(20_000, random_state=7)
        assert np.all(np.isfinite(u) & (u > 0) & (u < 1))
        for j in range(2):
            assert stats.kstest(u[:, j], "uniform").pvalue > 0.01
        tau = stats.kendalltau(u[:, 0], u[:, 1])[0]
        assert tau == pytest.approx(1 - 1 / theta, abs=0.02)

    @pytest.mark.parametrize("theta", [0.5, 2.0, 25.0])
    def test_clayton_marginals_uniform_and_tau(self, theta):
        u = ClaytonCopula(theta=theta).sample(20_000, random_state=7)
        assert np.all(np.isfinite(u) & (u > 0) & (u < 1))
        for j in range(2):
            assert stats.kstest(u[:, j], "uniform").pvalue > 0.01
        tau = stats.kendalltau(u[:, 0], u[:, 1])[0]
        assert tau == pytest.approx(theta / (theta + 2), abs=0.02)


class TestFixedSeedReproducibility:
    @pytest.fixture
    def losses(self):
        return stats.lognorm.rvs(s=1.5, scale=1e6, size=2000, random_state=3)

    def test_bootstrap_cis_reproducible_by_default(self, losses):
        r1 = quantify_risk_uncertainty(losses, n_bootstrap=60, include_gpd=False)
        r2 = quantify_risk_uncertainty(losses, n_bootstrap=60, include_gpd=False)
        assert r1["confidence_intervals"] == r2["confidence_intervals"]

    def test_bootstrap_ci_independent_of_call_order(self, losses):
        a = RiskMetricUncertainty(losses, n_bootstrap=60, random_state=5)
        a_var = a.var_confidence_interval(95)
        b = RiskMetricUncertainty(losses, n_bootstrap=60, random_state=5)
        b.tvar_confidence_interval(99)
        b_var = b.var_confidence_interval(95)
        assert (a_var.lower, a_var.upper) == (b_var.lower, b_var.upper)

    @pytest.mark.parametrize("copula", ["t", "gaussian", "gumbel"])
    def test_correlated_path_reproducible(self, copula):
        kw = dict(use_correlation=True, copula_type=copula, random_seed=123)
        m1 = MultiPerilSimulator(["hurricane", "flood"], **kw).simulate_all_perils(3000)
        m2 = MultiPerilSimulator(["hurricane", "flood"], **kw).simulate_all_perils(3000)
        assert m1["correlation_used"] is True
        np.testing.assert_array_equal(m1["aggregate"]["losses"], m2["aggregate"]["losses"])
        m3 = MultiPerilSimulator(
            ["hurricane", "flood"], use_correlation=True, copula_type=copula, random_seed=124
        ).simulate_all_perils(3000)
        assert not np.array_equal(m1["aggregate"]["losses"], m3["aggregate"]["losses"])

    def test_independent_path_reproducible_and_perils_not_identical(self):
        kw = dict(use_correlation=False, random_seed=9)
        r1 = MultiPerilSimulator(["hurricane", "flood"], **kw).simulate_all_perils(2000)
        r2 = MultiPerilSimulator(["hurricane", "flood"], **kw).simulate_all_perils(2000)
        np.testing.assert_array_equal(r1["aggregate"]["losses"], r2["aggregate"]["losses"])
        h = r1["by_peril"]["hurricane"]["losses"] > 0
        f = r1["by_peril"]["flood"]["losses"] > 0
        assert not np.array_equal(h, f)

    def test_multi_peril_analysis_reproducible_with_uncertainty(self):
        kw = dict(
            perils=["hurricane", "flood"],
            include_evt=False,
            include_uncertainty=True,
            n_bootstrap=40,
            num_iterations=1500,
            random_seed=77,
        )
        a = run_multi_peril_analysis(**kw)
        b = run_multi_peril_analysis(**kw)
        np.testing.assert_array_equal(
            a["results"]["aggregate"]["losses"], b["results"]["aggregate"]["losses"]
        )
        assert a["aggregate_metrics"]["confidence_intervals"] == b["aggregate_metrics"]["confidence_intervals"]

    def test_simulate_correlated_perils_reproducible_by_default(self):
        a = simulate_correlated_perils(["hurricane", "flood"], n_simulations=1000)
        b = simulate_correlated_perils(["hurricane", "flood"], n_simulations=1000)
        np.testing.assert_array_equal(a["aggregate_loss"], b["aggregate_loss"])

    def test_bca_zero_inflated_losses_stay_finite(self):
        rng = np.random.default_rng(12)
        z = np.where(rng.random(500) < 0.96, 0.0, rng.lognormal(15, 1.5, 500))
        out = quantify_risk_uncertainty(z, n_bootstrap=50, include_gpd=False)
        for ci in out["confidence_intervals"].values():
            assert np.isfinite(ci["lower"]) and np.isfinite(ci["upper"])


_CROSS_PROCESS_PROBE = r"""
import json, logging, sys
logging.disable(logging.CRITICAL)
from catia.data_acquisition import DataAcquisition
from catia.financial_impact import FinancialImpactSimulator, run_multi_peril_analysis
da = DataAcquisition(use_mock_data=True)
clim = da.fetch_climate_data("US_Gulf_Coast", "2020-01-01", "2020-02-01")
socio = da.fetch_socioeconomic_data("US_Gulf_Coast")
ev = da.fetch_historical_events("US_Gulf_Coast", "hurricane")
spliced = FinancialImpactSimulator(
    0.5, {"body_mu": 14, "body_sigma": 1.5, "threshold": 5e6, "tail_shape": 1.8}, random_seed=5,
)._sample_spliced(200)
res = run_multi_peril_analysis(["hurricane", "flood"], copula_type="gumbel", include_evt=False,
                               num_iterations=2000, random_seed=3)
print(json.dumps({
    "climate": float(clim["temperature"].sum()),
    "population": float(socio["population"].iloc[0]),
    "events": ev[["year", "month"]].values.tolist(),
    "spliced": float(spliced.sum()),
    "result": json.dumps(res, sort_keys=True, default=str),
}))
"""


class TestCrossProcessReproducibility:
    """Same seed in separate interpreters (different PYTHONHASHSEED) must give identical results."""

    def _run(self, hash_seed: str) -> dict:
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path

        env = dict(os.environ, PYTHONHASHSEED=hash_seed, CATIA_USE_MOCK_DATA="1")
        out = subprocess.run(
            [sys.executable, "-c", _CROSS_PROCESS_PROBE],
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env, capture_output=True, text=True, timeout=300, check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])

    def test_mock_data_and_simulation_identical_across_processes(self):
        assert self._run("1") == self._run("2")

    def test_config_hash_ignores_snapshot_time(self):
        from catia.audit import get_config_snapshot, get_config_snapshot_hash

        a, b = get_config_snapshot(), get_config_snapshot()
        b["snapshot_at"] = "1970-01-01T00:00:00"
        assert get_config_snapshot_hash(a) == get_config_snapshot_hash(b)


class TestCorrelatedPathHonorsCalibration:
    def test_frequency_override_drives_correlated_losses(self):
        sev = {"mu": 14.0, "sigma": 1.0}
        overrides = {
            "hurricane": {"frequency_base": 3.0, "severity_params": sev},
            "flood": {"frequency_base": 0.2, "severity_params": sev},
        }
        res = MultiPerilSimulator(
            ["hurricane", "flood"], use_correlation=True,
            peril_overrides=overrides, random_seed=1,
        ).simulate_all_perils(40_000)
        expected_sev = np.exp(sev["mu"] + sev["sigma"] ** 2 / 2)
        for peril, lam in (("hurricane", 3.0), ("flood", 0.2)):
            mean = res["by_peril"][peril]["losses"].mean()
            assert mean == pytest.approx(lam * expected_sev, rel=0.05)


class TestThousandYearSamplingNoiseReduction:
    """Verify small-sample GPD regularization, zero-aware POT, and LHS variance reduction."""

    def test_penalized_mle_reduces_small_sample_heavy_tail_rmse(self):
        xi, sigma, n = 0.8, 2.5e6, 200
        true_q = stats.genpareto.ppf(0.999, xi, scale=sigma)
        rng = np.random.default_rng(1200)
        ours, ref = [], []
        for _ in range(80):
            y = stats.genpareto.rvs(xi, scale=sigma, size=n, random_state=rng)
            a = ExtremeValueAnalyzer(y)
            a.fit_gpd(threshold=0.0)  # default penalized_mle
            ours.append(a.gpd_var(0.999))
            c, _, sc = stats.genpareto.fit(y, floc=0)
            ref.append(stats.genpareto.ppf(0.999, c, scale=sc))
        rmse_ours = _rel_rmse(ours, true_q)
        rmse_ref = _rel_rmse(ref, true_q)
        assert rmse_ours < rmse_ref * 0.72, f"ours={rmse_ours:.2%} ref={rmse_ref:.2%}"

    def test_zero_inflated_pot_avoids_zero_threshold_blowup(self):
        # At freq=0.08, >90% of annual losses are 0; naive p90=0 inflated 1000-yr ~4x.
        sev = {"mu": 16.0, "sigma": 2.5}
        truth_sim = FinancialImpactSimulator(0.08, sev, random_seed=999)
        truth = truth_sim.calculate_return_periods(truth_sim.simulate_annual_losses(500_000))["1000_year"]
        losses = FinancialImpactSimulator(0.08, sev, random_seed=1).simulate_annual_losses(10_000)
        evt = analyze_tail_risk(losses)
        assert evt["gpd_parameters"]["threshold"] > 0.0
        est = evt["return_period_levels"]["1000_year"]
        assert abs(est - truth) / truth < 0.25

    def test_lhs_monte_carlo_1000_year_low_sampling_noise(self):
        sev = {"mu": 15.0, "sigma": 2.0}
        truth_sim = FinancialImpactSimulator(0.5, sev, random_seed=999)
        truth = truth_sim.calculate_return_periods(truth_sim.simulate_annual_losses(500_000))["1000_year"]
        ests = []
        for seed in range(25):
            sim = FinancialImpactSimulator(0.5, sev, random_seed=seed)
            losses = sim.simulate_annual_losses(10_000)
            ests.append(sim.calculate_return_periods(losses)["1000_year"])
        assert _rel_rmse(ests, truth) < 0.06

