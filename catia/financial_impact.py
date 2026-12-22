"""
Financial Impact Simulation Module for CATIA
Actuarial catastrophe modeling using frequency-severity models.
Monte Carlo simulations for loss exceedance curves and risk metrics.
"""

import logging
import time

import numpy as np
import pandas as pd
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from catia.exposure import ExposureStore
    from catia.vulnerability import VulnerabilitySet

from scipy.stats import gamma, lognorm, pareto, poisson, weibull_min

try:
    from joblib import Parallel, delayed
    _JOBLIB_AVAILABLE = True
except ImportError:
    _JOBLIB_AVAILABLE = False
    Parallel = delayed = None

try:
    from catia.metrics import record_simulation_duration
    _METRICS_AVAILABLE = True
except ImportError:
    _METRICS_AVAILABLE = False
    record_simulation_duration = None

from catia.config import (
    INTENSITY_DISTRIBUTION,
    PERIL_CONFIG,
    LOGGING_CONFIG,
    RISK_METRICS,
    SIMULATION_CONFIG,
)
from catia.extreme_value import ExtremeValueAnalyzer, analyze_tail_risk
from catia.uncertainty import RiskMetricUncertainty, quantify_risk_uncertainty
from catia.correlation import PerilCorrelationSimulator, simulate_correlated_perils

try:
    from catia.climate_scenarios import apply_scenario_to_peril_config
    _CLIMATE_SCENARIOS_AVAILABLE = True
except ImportError:
    _CLIMATE_SCENARIOS_AVAILABLE = False
    apply_scenario_to_peril_config = None  # type: ignore

try:
    from catia.exposure import ExposureStore
    from catia.vulnerability import VulnerabilitySet
    _EXPOSURE_AVAILABLE = True
except ImportError:
    _EXPOSURE_AVAILABLE = False
    ExposureStore = None  # type: ignore
    VulnerabilitySet = None  # type: ignore

# Configure logging
logging.basicConfig(level=LOGGING_CONFIG["level"], format=LOGGING_CONFIG["format"])
logger = logging.getLogger(__name__)


def _spliced_threshold_from_config(severity_params: Dict) -> float:
    """Compute spliced threshold as percentile of body (lognormal) from config."""
    body_s = severity_params.get("body_sigma", severity_params.get("sigma", 2))
    body_scale = np.exp(severity_params.get("body_mu", severity_params.get("mu", 15)))
    q = SIMULATION_CONFIG.get("spliced_threshold_percentile", 90) / 100.0
    return float(lognorm.ppf(q, s=body_s, scale=body_scale))


def _lhs_uniform_1d(n: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly permuted 1D Latin Hypercube sample in (1e-15, 1 - 1e-15)."""
    if n <= 0:
        return np.empty(0, dtype=float)
    if n == 1:
        return np.clip(rng.random(1), 1e-15, 1.0 - 1e-15)
    u = (np.arange(n, dtype=float) + rng.random(n)) / n
    rng.shuffle(u)
    return np.clip(u, 1e-15, 1.0 - 1e-15)


def _sample_poisson_lhs(lam: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified Poisson(lam) counts via inverse CDF over a 1D LHS grid."""
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    if lam <= 0:
        return np.zeros(n, dtype=np.int64)
    u = _lhs_uniform_1d(n, rng)
    k_max = int(max(32, np.ceil(lam + 14.0 * np.sqrt(lam + 1.0))))
    cdf = poisson.cdf(np.arange(k_max + 1), lam)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, u, side="left").astype(np.int64)


# ============================================================================
# FINANCIAL IMPACT SIMULATOR CLASS
# ============================================================================

class FinancialImpactSimulator:
    """Actuarial catastrophe modeling with Monte Carlo simulations."""
    
    def __init__(self, event_frequency: float, severity_params: Dict,
                 random_seed=None):
        """
        Initialize simulator.
        
        Args:
            event_frequency: Expected number of events per year (lambda for Poisson)
            severity_params: Parameters for severity distribution
                - Lognormal: {'mu': mean_log, 'sigma': std_log}
                - Pareto: {'scale': scale, 'shape': shape}
                - Weibull: {'c': shape, 'scale': scale}
                - Gamma: {'a': shape, 'scale': scale}
                - Spliced: {'body_mu', 'body_sigma', 'tail_shape', 'tail_scale', 'threshold'} or from config
            random_seed: int or ``np.random.SeedSequence``; defaults to
                ``SIMULATION_CONFIG['random_seed']``. Each instance owns its stream.
        """
        self.event_frequency = event_frequency
        self.severity_params = severity_params
        self.severity_dist = SIMULATION_CONFIG.get("severity_distribution", "Lognormal")
        self.random_seed = SIMULATION_CONFIG["random_seed"] if random_seed is None else random_seed
        self.rng = np.random.default_rng(self.random_seed)
        logger.info(f"FinancialImpactSimulator initialized (frequency={event_frequency})")

    def severity_ppf(self, u: np.ndarray) -> np.ndarray:
        """Inverse CDF of the configured severity (used for LHS & copula-driven draws)."""
        u = np.clip(np.asarray(u, dtype=float), 1e-15, 1.0 - 1e-15)
        p = self.severity_params
        if self.severity_dist == "Lognormal":
            return lognorm.ppf(u, s=p["sigma"], scale=np.exp(p["mu"]))
        if self.severity_dist == "Pareto":
            return pareto.ppf(u, p["shape"], scale=p["scale"])
        if self.severity_dist == "Weibull":
            return weibull_min.ppf(u, c=p["c"], scale=p["scale"])
        if self.severity_dist == "Gamma":
            return gamma.ppf(u, a=p["a"], scale=p["scale"])
        if self.severity_dist == "Spliced":
            threshold = p.get("threshold")
            if threshold is None:
                threshold = _spliced_threshold_from_config(p)
            body_s = p.get("body_sigma", p.get("sigma", 2))
            body_scale = np.exp(p.get("body_mu", p.get("mu", 15)))
            p_body = float(lognorm.cdf(threshold, s=body_s, scale=body_scale))
            out = np.empty_like(u)
            body = u <= p_body
            if p_body > 0:
                out[body] = lognorm.ppf(
                    np.clip(u[body] / p_body, 1e-15, 1 - 1e-15), s=body_s, scale=body_scale
                )
            tail_u = (u[~body] - p_body) / max(1.0 - p_body, 1e-15)
            out[~body] = pareto.ppf(
                np.clip(tail_u, 1e-15, 1 - 1e-15), p.get("tail_shape", 2.0), scale=threshold
            )
            return out
        raise ValueError(f"Unknown severity distribution: {self.severity_dist}")

    def _aggregate_from_counts(self, counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sum ``counts[i]`` stratified severities into slot i (vectorized compound draw)."""
        counts = np.asarray(counts, dtype=np.int64)
        total = int(counts.sum())
        out = np.zeros(counts.size)
        if total == 0:
            return out
        severities = self._sample_severity(total, rng=rng)
        owner = np.repeat(np.arange(counts.size), counts)
        np.add.at(out, owner, severities)
        return out

    def _sample_severity(self, size: int, rng=None) -> np.ndarray:
        """Sample severity losses via randomized Latin Hypercube inverse CDF."""
        rng = self.rng if rng is None else rng
        if self.severity_dist == "Spliced":
            return self._sample_spliced(size, rng)
        return self.severity_ppf(_lhs_uniform_1d(size, rng))

    def _sample_spliced(self, size: int, rng=None) -> np.ndarray:
        """Spliced: body (lognormal) below threshold, tail (Pareto) above, via LHS."""
        rng = self.rng if rng is None else rng
        p = self.severity_params
        threshold = p.get("threshold")
        if threshold is None:
            threshold = _spliced_threshold_from_config(p)
        body_s = p.get("body_sigma", p.get("sigma", 2))
        body_scale = np.exp(p.get("body_mu", p.get("mu", 15)))
        p_body = float(lognorm.cdf(threshold, s=body_s, scale=body_scale))
        u = _lhs_uniform_1d(size, rng)
        out = np.empty(size)
        body = u <= p_body
        if np.any(body) and p_body > 0:
            out[body] = lognorm.ppf(
                np.clip(u[body] / p_body, 1e-15, 1 - 1e-15), s=body_s, scale=body_scale
            )
        elif np.any(body):
            out[body] = threshold
        if np.any(~body):
            tail_u = (u[~body] - p_body) / max(1.0 - p_body, 1e-15)
            out[~body] = pareto.ppf(
                np.clip(tail_u, 1e-15, 1 - 1e-15), p.get("tail_shape", 2.0), scale=threshold
            )
        return out

    def simulate_annual_losses(self, num_years: int = 1,
                               rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """
        Simulate annual aggregate losses (stratified compound Poisson).

        Args:
            num_years: Number of years to simulate
            rng: Generator to draw from; defaults to this instance's seeded stream

        Returns:
            Array of annual aggregate losses
        """
        rng = self.rng if rng is None else rng
        counts = _sample_poisson_lhs(self.event_frequency, num_years, rng)
        return self._aggregate_from_counts(counts, rng)
    
    def _simulate_chunk(self, chunk_size: int, seed) -> np.ndarray:
        """Run a chunk of annual loss simulations with fixed seed (for parallel reproducibility)."""
        return self.simulate_annual_losses(chunk_size, rng=np.random.default_rng(seed))

    def monte_carlo_simulation(self) -> Dict:
        """
        Run Monte Carlo simulation for loss exceedance curves.
        Uses joblib for parallel execution when n_jobs is set in SIMULATION_CONFIG.
        Records duration metric if enabled.
        """
        start = time.time()
        num_iterations = SIMULATION_CONFIG["monte_carlo_iterations"]
        n_jobs = SIMULATION_CONFIG.get("n_jobs", 1)

        use_parallel = _JOBLIB_AVAILABLE and n_jobs != 1 and num_iterations >= 100
        if use_parallel:
            n_jobs = n_jobs if n_jobs > 0 else -1
            chunk_size = max(1, num_iterations // (n_jobs * 4 if n_jobs > 0 else 32))
            chunks = []
            it = 0
            while it < num_iterations:
                size = min(chunk_size, num_iterations - it)
                chunks.append((size, it))
                it += size
            seed_seq = (
                self.random_seed
                if isinstance(self.random_seed, np.random.SeedSequence)
                else np.random.SeedSequence(self.random_seed)
            )
            chunk_seeds = seed_seq.spawn(len(chunks))
            logger.info("Running Monte Carlo simulation (%s iterations, n_jobs=%s)...", num_iterations, n_jobs)
            results_list = Parallel(n_jobs=n_jobs)(
                delayed(self._simulate_chunk)(size, chunk_seeds[idx])
                for idx, (size, _) in enumerate(chunks)
            )
            all_losses = np.concatenate(results_list)
        else:
            logger.info("Running Monte Carlo simulation (%s iterations)...", num_iterations)
            all_losses = self.simulate_annual_losses(num_iterations)

        duration = time.time() - start
        if _METRICS_AVAILABLE and record_simulation_duration:
            record_simulation_duration(duration, perils=None)
        results = {
            "all_losses": all_losses,
            "mean_loss": float(np.mean(all_losses)),
            "median_loss": float(np.median(all_losses)),
            "std_loss": float(np.std(all_losses)),
            "min_loss": float(np.min(all_losses)),
            "max_loss": float(np.max(all_losses)),
        }
        logger.info("Simulation complete. Mean loss: $%s (duration: %.2fs)", f"{results['mean_loss']:,.0f}", duration)
        return results
    
    def calculate_var_tvar(self, losses: np.ndarray) -> Dict:
        """
        Calculate Value-at-Risk (VaR) and Tail Value-at-Risk (TVaR).
        
        Args:
            losses: Array of simulated losses
        
        Returns:
            Dictionary with VaR and TVaR metrics
        """
        confidence = RISK_METRICS["var_confidence"]
        percentile = int(confidence * 100)
        
        var = np.percentile(losses, percentile)
        
        # TVaR: average of losses exceeding VaR
        tail_losses = losses[losses >= var]
        tvar = np.mean(tail_losses) if len(tail_losses) > 0 else var
        
        results = {
            'var_confidence': confidence,
            'var': var,
            'tvar': tvar,
            'var_percentile': percentile,
            'tail_losses_count': len(tail_losses)
        }
        
        logger.info(f"VaR ({percentile}%): ${var:,.0f}")
        logger.info(f"TVaR ({percentile}%): ${tvar:,.0f}")
        
        return results
    
    def calculate_loss_exceedance_curve(self, losses: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate loss exceedance probability curve.
        
        Args:
            losses: Array of simulated losses
        
        Returns:
            Tuple of (loss_levels, exceedance_probabilities)
        """
        # Sort losses
        sorted_losses = np.sort(losses)
        
        # Calculate exceedance probabilities
        n = len(sorted_losses)
        exceedance_probs = np.arange(1, n + 1) / n
        
        # Reverse for exceedance curve (probability of exceeding loss level)
        exceedance_probs = 1 - exceedance_probs
        
        return sorted_losses, exceedance_probs
    
    def calculate_return_periods(self, losses: np.ndarray) -> Dict:
        """
        Calculate return periods for specific loss levels.
        
        Args:
            losses: Array of simulated losses
        
        Returns:
            Dictionary with return periods
        """
        return_periods = RISK_METRICS["return_periods"]
        results = {}
        
        for rp in return_periods:
            # Return period = 1 / (1 - percentile); Hazen plotting position (k - 0.5)/n
            # aligns with LHS stratum midpoints and eliminates linear-interpolation tail bias.
            percentile = 1 - (1 / rp)
            loss_level = float(np.percentile(losses, percentile * 100, method="hazen"))
            results[f"{rp}_year"] = loss_level
        
        logger.info("Return Period Analysis:")
        for rp, loss in results.items():
            logger.info(f"  {rp}: ${loss:,.0f}")
        
        return results
    
    def calculate_aggregate_metrics(self, losses: np.ndarray) -> Dict:
        """
        Calculate comprehensive aggregate metrics.
        
        Args:
            losses: Array of simulated losses
        
        Returns:
            Dictionary with all metrics
        """
        metrics = {
            'descriptive_stats': {
                'mean': np.mean(losses),
                'median': np.median(losses),
                'std': np.std(losses),
                'skewness': self._calculate_skewness(losses),
                'kurtosis': self._calculate_kurtosis(losses)
            },
            'risk_metrics': self.calculate_var_tvar(losses),
            'return_periods': self.calculate_return_periods(losses),
            'percentiles': {
                '50th': np.percentile(losses, 50),
                '75th': np.percentile(losses, 75),
                '90th': np.percentile(losses, 90),
                '95th': np.percentile(losses, 95),
                '99th': np.percentile(losses, 99)
            }
        }
        
        return metrics
    
    @staticmethod
    def _calculate_skewness(data: np.ndarray) -> float:
        """Calculate skewness."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 3)

    @staticmethod
    def _calculate_kurtosis(data: np.ndarray) -> float:
        """Calculate excess kurtosis."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 4) - 3

    def calculate_evt_metrics(self, losses: np.ndarray,
                              threshold_percentile: Optional[float] = None) -> Dict:
        """
        Calculate EVT-based risk metrics using Generalized Pareto Distribution.

        This provides more accurate tail risk estimates than empirical methods,
        especially for rare events (100+ year return periods).

        Args:
            losses: Array of simulated losses
            threshold_percentile: Percentile for GPD threshold selection

        Returns:
            Dictionary with EVT-based risk metrics
        """
        logger.info("Calculating EVT-based risk metrics...")
        evt_results = analyze_tail_risk(losses, threshold_percentile)

        logger.info(f"  GPD Shape (ξ): {evt_results['gpd_parameters']['shape_xi']:.4f}")
        logger.info(f"  Tail Type: {evt_results['gpd_parameters']['tail_type']}")

        return evt_results

    def calculate_comprehensive_metrics(self, losses: np.ndarray) -> Dict:
        """
        Calculate all risk metrics including both empirical and EVT-based.

        Args:
            losses: Array of simulated losses

        Returns:
            Dictionary with comprehensive risk metrics
        """
        # Standard empirical metrics
        empirical_metrics = self.calculate_aggregate_metrics(losses)

        # EVT-based metrics for tail risk
        evt_metrics = self.calculate_evt_metrics(losses)

        # Combine into comprehensive result
        return {
            'empirical': empirical_metrics,
            'evt': evt_metrics,
            'summary': {
                'mean_annual_loss': empirical_metrics['descriptive_stats']['mean'],
                'empirical_var_95': empirical_metrics['risk_metrics']['var'],
                'evt_var_95': evt_metrics['var_estimates']['var_95'],
                'empirical_tvar_95': empirical_metrics['risk_metrics']['tvar'],
                'evt_tvar_95': evt_metrics['tvar_estimates']['tvar_95'],
                'tail_type': evt_metrics['gpd_parameters']['tail_type'],
                'gpd_shape': evt_metrics['gpd_parameters']['shape_xi'],
                'recommendation': self._get_var_recommendation(
                    empirical_metrics['risk_metrics']['var'],
                    evt_metrics['var_estimates']['var_95'],
                    evt_metrics['gpd_parameters']['shape_xi']
                )
            }
        }

    def _get_var_recommendation(self, emp_var: float, evt_var: float, shape: float) -> str:
        """Generate recommendation based on VaR comparison."""
        diff_pct = (evt_var - emp_var) / emp_var * 100

        if shape > 0.2 and diff_pct > 10:
            return (f"Heavy tail detected (ξ={shape:.3f}). EVT VaR is {diff_pct:.1f}% higher. "
                    "USE EVT ESTIMATES for capital reserves and reinsurance pricing.")
        elif shape > 0:
            return (f"Moderate tail (ξ={shape:.3f}). Consider EVT for 100+ year return periods.")
        else:
            return "Light tail - empirical estimates are adequate."

    def calculate_uncertainty(self, losses: np.ndarray,
                             n_bootstrap: int = 500,
                             include_gpd: bool = True) -> Dict:
        """
        Quantify uncertainty in risk metrics using bootstrap methods.

        Provides confidence intervals for VaR, TVaR, return periods,
        and GPD parameters.

        Args:
            losses: Array of simulated losses
            n_bootstrap: Number of bootstrap samples (more = slower but more accurate)
            include_gpd: Whether to include GPD-based uncertainty (slower)

        Returns:
            Dictionary with uncertainty quantification results
        """
        logger.info(f"Quantifying uncertainty with {n_bootstrap} bootstrap samples...")

        results = quantify_risk_uncertainty(
            losses,
            n_bootstrap=n_bootstrap,
            include_gpd=include_gpd,
            random_state=self.random_seed,
        )

        logger.info(f"Estimation quality: {results['summary']['estimation_quality']}")
        logger.info(f"Average CI width: {results['summary']['mean_relative_width_pct']:.1f}%")

        return results

    def calculate_full_analysis(self, losses: np.ndarray,
                                include_uncertainty: bool = True,
                                n_bootstrap: int = 300) -> Dict:
        """
        Perform complete analysis including metrics, EVT, and uncertainty.

        Args:
            losses: Array of simulated losses
            include_uncertainty: Whether to run bootstrap uncertainty analysis
            n_bootstrap: Number of bootstrap samples

        Returns:
            Dictionary with complete analysis results
        """
        # Empirical metrics
        empirical = self.calculate_aggregate_metrics(losses)

        # EVT analysis
        evt = self.calculate_evt_metrics(losses)

        result = {
            'empirical': empirical,
            'evt': evt
        }

        # Uncertainty quantification (optional due to computational cost)
        if include_uncertainty:
            result['uncertainty'] = self.calculate_uncertainty(
                losses, n_bootstrap, include_gpd=False  # GPD uncertainty is slow
            )

        return result

# ============================================================================
# MULTI-PERIL SIMULATOR CLASS
# ============================================================================

class MultiPerilSimulator:
    """Simulates losses across multiple peril types with correlations."""

    def __init__(self, perils: List[str] = None,
                 use_correlation: bool = True,
                 copula_type: str = "t",
                 scenario_id: Optional[str] = None,
                 peril_overrides: Optional[Dict[str, Dict]] = None,
                 random_seed: Optional[int] = None):
        """
        Initialize multi-peril simulator.

        Args:
            perils: List of peril types to simulate
            use_correlation: Whether to use copula-based correlation
            copula_type: Type of copula ('gaussian', 't', 'gumbel', 'clayton')
            scenario_id: Optional climate scenario (e.g. RCP4.5_mid, SSP2_2050, high_stress)
            peril_overrides: Optional per-peril ``frequency_base`` / ``severity_params``
                from live/catalog calibration (see ``hazard_calibration``).
            random_seed: Master seed; defaults to ``SIMULATION_CONFIG['random_seed']``.
                Perils and the copula get independent child streams.
        """
        self.perils = perils or list(PERIL_CONFIG.keys())
        self.use_correlation = use_correlation
        self.copula_type = copula_type
        self.scenario_id = scenario_id
        self.peril_overrides = peril_overrides or {}
        self.simulators = {}
        self.correlation_simulator = None
        self.random_seed = SIMULATION_CONFIG["random_seed"] if random_seed is None else random_seed
        child_seeds = np.random.SeedSequence(self.random_seed).spawn(len(self.perils) + 1)
        self._copula_rng = np.random.default_rng(child_seeds[-1])

        # Create simulators for each peril (apply scenario if set)
        for idx, peril in enumerate(self.perils):
            config = PERIL_CONFIG.get(peril, {})
            override = self.peril_overrides.get(peril) or {}
            freq = float(override.get("frequency_base", config.get("frequency_base", 0.5)))
            sev = dict(override.get("severity_params") or config.get("severity_params", {"mu": 15, "sigma": 2}))
            if _CLIMATE_SCENARIOS_AVAILABLE and scenario_id and apply_scenario_to_peril_config:
                freq, sev = apply_scenario_to_peril_config(peril, freq, sev, scenario_id)
            self.simulators[peril] = FinancialImpactSimulator(
                event_frequency=freq,
                severity_params=sev,
                random_seed=child_seeds[idx],
            )

        # Create correlation simulator if enabled
        if use_correlation and len(self.perils) > 1:
            self.correlation_simulator = PerilCorrelationSimulator(
                self.perils, copula_type=copula_type
            )

        logger.info(f"MultiPerilSimulator initialized with {len(self.perils)} perils")
        if use_correlation:
            logger.info(f"  Correlation: {copula_type}-copula enabled")
        if scenario_id and scenario_id != "baseline":
            logger.info(f"  Climate scenario: {scenario_id}")

    def simulate_all_perils(self, num_iterations: int = None) -> Dict:
        """
        Run simulation for all perils.

        Args:
            num_iterations: Number of Monte Carlo iterations

        Returns:
            Dictionary with results for each peril and aggregate
        """
        num_iterations = num_iterations or SIMULATION_CONFIG["monte_carlo_iterations"]
        results = {'by_peril': {}, 'aggregate': {}}

        if self.use_correlation and self.correlation_simulator:
            # Use correlated simulation
            return self._simulate_correlated(num_iterations, results)
        else:
            # Use independent simulation (original behavior)
            return self._simulate_independent(num_iterations, results)

    def _simulate_independent(self, num_iterations: int, results: Dict) -> Dict:
        """Simulate perils independently (no correlation)."""
        total_losses = np.zeros(num_iterations)

        for peril, simulator in self.simulators.items():
            losses = simulator.simulate_annual_losses(num_years=num_iterations)
            metrics = simulator.calculate_aggregate_metrics(losses)

            results['by_peril'][peril] = {
                'name': PERIL_CONFIG[peril]['name'],
                'losses': losses,
                'metrics': metrics
            }

            total_losses += losses
            logger.info(f"  {peril}: Mean=${metrics['descriptive_stats']['mean']:,.0f}")

        aggregate_simulator = FinancialImpactSimulator(1.0, {'mu': 15, 'sigma': 2})
        results['aggregate'] = {
            'losses': total_losses,
            'metrics': aggregate_simulator.calculate_aggregate_metrics(total_losses)
        }
        results['correlation_used'] = False

        logger.info(f"Aggregate Mean Loss: ${results['aggregate']['metrics']['descriptive_stats']['mean']:,.0f}")
        return results

    def _simulate_correlated(self, num_iterations: int, results: Dict) -> Dict:
        """
        Simulate perils with copula-based correlation.

        Each year's event count is Poisson at the peril's (calibrated / scenario)
        frequency. The leading event's severity comes from the copula uniform
        through that peril's severity inverse CDF; further events in the same
        year are independent. Marginal annual losses therefore match the
        independent path while the leading severities carry the dependence.
        """
        u = self.correlation_simulator.generate_correlated_uniforms(
            num_iterations, self._copula_rng
        )

        total_losses = np.zeros(num_iterations)

        for idx, peril in enumerate(self.perils):
            simulator = self.simulators[peril]
            counts = _sample_poisson_lhs(simulator.event_frequency, num_iterations, simulator.rng)
            leading = simulator.severity_ppf(u[:, idx])
            losses = np.where(counts >= 1, leading, 0.0)
            losses += simulator._aggregate_from_counts(np.maximum(counts - 1, 0), simulator.rng)

            metrics = simulator.calculate_aggregate_metrics(losses)

            results['by_peril'][peril] = {
                'name': PERIL_CONFIG[peril]['name'],
                'losses': losses,
                'metrics': metrics
            }

            total_losses += losses
            logger.info(f"  {peril}: Mean=${metrics['descriptive_stats']['mean']:,.0f}")

        aggregate_simulator = FinancialImpactSimulator(1.0, {'mu': 15, 'sigma': 2})
        results['aggregate'] = {
            'losses': total_losses,
            'metrics': aggregate_simulator.calculate_aggregate_metrics(total_losses)
        }
        results['correlation_used'] = True
        results['correlation_info'] = self.correlation_simulator.get_correlation_summary()

        logger.info(f"Aggregate Mean Loss: ${results['aggregate']['metrics']['descriptive_stats']['mean']:,.0f}")
        logger.info(f"  Tail dependence: {self.correlation_simulator.copula.tail_dependence}")

        return results

    def get_peril_contribution(self, results: Dict) -> pd.DataFrame:
        """
        Calculate each peril's contribution to total loss.

        Args:
            results: Results from simulate_all_perils()

        Returns:
            DataFrame with peril contributions
        """
        contributions = []
        total_mean = results['aggregate']['metrics']['descriptive_stats']['mean']

        for peril, data in results['by_peril'].items():
            mean_loss = data['metrics']['descriptive_stats']['mean']
            contributions.append({
                'peril': peril,
                'peril_name': data['name'],
                'mean_loss': mean_loss,
                'contribution_pct': (mean_loss / total_mean * 100) if total_mean > 0 else 0,
                'var_95': data['metrics']['risk_metrics']['var'],
                'tvar_95': data['metrics']['risk_metrics']['tvar']
            })

        return pd.DataFrame(contributions).sort_values('mean_loss', ascending=False)


# ============================================================================
# EXPOSURE-BASED SIMULATION (loss = exposure × vulnerability)
# ============================================================================

def _sample_intensity(peril: str, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample hazard intensity for a peril using stratified LHS inverse CDF."""
    u = _lhs_uniform_1d(size, rng)
    cfg = INTENSITY_DISTRIBUTION.get(peril, {"dist": "weibull", "scale": 50, "shape": 2.0})
    if cfg.get("dist") == "weibull":
        scale = float(cfg.get("scale", 50))
        shape = float(cfg.get("shape", 2.0))
        return scale * ((-np.log1p(-u)) ** (1.0 / shape))
    # Fallback: uniform over a range
    return 100.0 * u


def _simulate_exposure_based_one_year(
    exposure_store: "ExposureStore",
    vulnerability_set: "VulnerabilitySet",
    perils: List[str],
    rng: np.random.Generator,
    scenario_id: Optional[str] = None,
    peril_overrides: Optional[Dict[str, Dict]] = None,
) -> Tuple[Dict[str, float], float]:
    """
    Simulate one year of losses using exposure × vulnerability.
    Returns (peril_annual_losses dict, aggregate_annual_loss).
    """
    records = exposure_store.records()
    if not records:
        return {p: 0.0 for p in perils}, 0.0

    scenario_adj = {}
    if scenario_id and scenario_id != "baseline" and _CLIMATE_SCENARIOS_AVAILABLE:
        try:
            from catia.climate_scenarios import get_scenario_adjustments
            scenario_adj = get_scenario_adjustments(scenario_id)
        except Exception:
            pass

    overrides = peril_overrides or {}
    total_tiv = exposure_store.get_total_tiv()
    peril_losses = {p: 0.0 for p in perils}

    for peril in perils:
        ov = overrides.get(peril) or {}
        freq = float(
            ov.get("frequency_base", PERIL_CONFIG.get(peril, {}).get("frequency_base", 0.5))
        )
        freq_mult = scenario_adj.get(peril, {}).get("frequency_multiplier", 1.0)
        sev_mult = scenario_adj.get(peril, {}).get("severity_multiplier", 1.0)
        n_events = rng.poisson(freq * freq_mult)
        if n_events == 0:
            continue
        intensities = _sample_intensity(peril, n_events, rng)
        for intensity in intensities:
            damage_ratio = vulnerability_set.damage_ratio(peril, float(intensity))
            # Event loss = sum over exposure of TIV * damage_ratio (single intensity applied to all)
            event_loss = total_tiv * damage_ratio * sev_mult
            peril_losses[peril] += event_loss

    aggregate = sum(peril_losses.values())
    return peril_losses, aggregate


def run_exposure_based_simulation(
    exposure_store: "ExposureStore",
    vulnerability_set: "VulnerabilitySet",
    perils: List[str],
    num_iterations: int = None,
    random_seed: int = None,
    scenario_id: Optional[str] = None,
    peril_overrides: Optional[Dict[str, Dict]] = None,
) -> Dict:
    """
    Run Monte Carlo simulation using exposure × vulnerability.
    Returns same structure as MultiPerilSimulator.simulate_all_perils() for downstream compatibility.
    """
    if not _EXPOSURE_AVAILABLE or ExposureStore is None or VulnerabilitySet is None:
        raise RuntimeError("Exposure and vulnerability modules required for exposure-based simulation")
    num_iterations = num_iterations or SIMULATION_CONFIG["monte_carlo_iterations"]
    if random_seed is None:
        random_seed = SIMULATION_CONFIG["random_seed"]

    by_peril_losses = {p: np.zeros(num_iterations) for p in perils}
    aggregate_losses = np.zeros(num_iterations)

    records = exposure_store.records()
    if records and perils:
        scenario_adj = {}
        if scenario_id and scenario_id != "baseline" and _CLIMATE_SCENARIOS_AVAILABLE:
            try:
                from catia.climate_scenarios import get_scenario_adjustments
                scenario_adj = get_scenario_adjustments(scenario_id)
            except Exception:
                pass

        overrides = peril_overrides or {}
        total_tiv = exposure_store.get_total_tiv()
        child_seeds = np.random.SeedSequence(random_seed).spawn(len(perils))

        for idx, peril in enumerate(perils):
            peril_rng = np.random.default_rng(child_seeds[idx])
            ov = overrides.get(peril) or {}
            freq = float(
                ov.get("frequency_base", PERIL_CONFIG.get(peril, {}).get("frequency_base", 0.5))
            )
            freq_mult = scenario_adj.get(peril, {}).get("frequency_multiplier", 1.0)
            sev_mult = scenario_adj.get(peril, {}).get("severity_multiplier", 1.0)
            counts = _sample_poisson_lhs(freq * freq_mult, num_iterations, peril_rng)
            total_events = int(counts.sum())
            if total_events > 0:
                intensities = _sample_intensity(peril, total_events, peril_rng)
                event_losses = np.array(
                    [
                        total_tiv * vulnerability_set.damage_ratio(peril, float(x)) * sev_mult
                        for x in intensities
                    ],
                    dtype=float,
                )
                owner = np.repeat(np.arange(num_iterations), counts)
                np.add.at(by_peril_losses[peril], owner, event_losses)
            aggregate_losses += by_peril_losses[peril]

    results = {"by_peril": {}, "aggregate": {}, "correlation_used": False}
    aggregate_simulator = FinancialImpactSimulator(1.0, {"mu": 15, "sigma": 2})

    for peril in perils:
        losses = by_peril_losses[peril]
        sim = FinancialImpactSimulator(
            PERIL_CONFIG.get(peril, {}).get("frequency_base", 0.5),
            PERIL_CONFIG.get(peril, {}).get("severity_params", {"mu": 15, "sigma": 2}),
        )
        results["by_peril"][peril] = {
            "name": PERIL_CONFIG.get(peril, {}).get("name", peril),
            "losses": losses,
            "metrics": sim.calculate_aggregate_metrics(losses),
        }

    results["aggregate"] = {
        "losses": aggregate_losses,
        "metrics": aggregate_simulator.calculate_aggregate_metrics(aggregate_losses),
    }
    logger.info(
        "Exposure-based simulation complete. Mean aggregate loss: $%s",
        f"{results['aggregate']['metrics']['descriptive_stats']['mean']:,.0f}",
    )
    return results


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def run_financial_impact_analysis(event_frequency: float,
                                  severity_params: Dict,
                                  peril: str = None) -> Dict:
    """
    Run complete financial impact analysis.

    Args:
        event_frequency: Expected events per year
        severity_params: Severity distribution parameters
        peril: Optional peril name for labeling

    Returns:
        Dictionary with all analysis results
    """
    simulator = FinancialImpactSimulator(event_frequency, severity_params)

    # Run Monte Carlo simulation
    sim_results = simulator.monte_carlo_simulation()

    # Calculate metrics
    metrics = simulator.calculate_aggregate_metrics(sim_results['all_losses'])

    # Calculate loss exceedance curve
    loss_levels, exceedance_probs = simulator.calculate_loss_exceedance_curve(sim_results['all_losses'])

    result = {
        'simulation_results': sim_results,
        'metrics': metrics,
        'loss_exceedance_curve': {
            'loss_levels': loss_levels,
            'exceedance_probabilities': exceedance_probs
        }
    }

    if peril:
        result['peril'] = peril
        result['peril_name'] = PERIL_CONFIG.get(peril, {}).get('name', peril)

    return result


def run_multi_peril_analysis(perils: List[str] = None,
                             include_evt: bool = True,
                             include_uncertainty: bool = False,
                             include_correlation: bool = True,
                             copula_type: str = "t",
                             n_bootstrap: int = 300,
                             num_iterations: Optional[int] = None,
                             scenario_id: Optional[str] = None,
                             exposure_store: Optional["ExposureStore"] = None,
                             vulnerability_set: Optional["VulnerabilitySet"] = None,
                             peril_overrides: Optional[Dict[str, Dict]] = None,
                             random_seed: Optional[int] = None) -> Dict:
    """
    Run financial impact analysis across multiple perils.

    Args:
        perils: List of peril types (uses all if None)
        include_evt: Whether to include EVT-based tail risk analysis
        include_uncertainty: Whether to include uncertainty quantification
        include_correlation: Whether to use copula-based peril correlation
        copula_type: Type of copula ('gaussian', 't', 'gumbel', 'clayton')
        n_bootstrap: Number of bootstrap samples for uncertainty
        num_iterations: Override Monte Carlo iterations (uses config default if None)
        scenario_id: Optional climate scenario (e.g. RCP4.5_mid, SSP2_2050, high_stress)
        exposure_store: If set with vulnerability_set, use exposure × vulnerability loss
        vulnerability_set: If set with exposure_store, use exposure-based simulation
        peril_overrides: Live/catalog calibrated frequency and severity by peril
        random_seed: Seed for simulation and bootstrap; defaults to
            ``SIMULATION_CONFIG['random_seed']``

    Returns:
        Dictionary with multi-peril analysis results
    """
    perils = perils or list(PERIL_CONFIG.keys())
    if random_seed is None:
        random_seed = SIMULATION_CONFIG["random_seed"]

    if exposure_store is not None and vulnerability_set is not None and _EXPOSURE_AVAILABLE:
        results = run_exposure_based_simulation(
            exposure_store, vulnerability_set, perils,
            num_iterations=num_iterations,
            random_seed=random_seed,
            scenario_id=scenario_id,
            peril_overrides=peril_overrides,
        )
        contributions = MultiPerilSimulator(
            perils, use_correlation=False, scenario_id=scenario_id,
            peril_overrides=peril_overrides, random_seed=random_seed,
        ).get_peril_contribution(results)
    else:
        simulator = MultiPerilSimulator(
            perils,
            use_correlation=include_correlation,
            copula_type=copula_type,
            scenario_id=scenario_id,
            peril_overrides=peril_overrides,
            random_seed=random_seed,
        )
        results = simulator.simulate_all_perils(num_iterations)
        contributions = simulator.get_peril_contribution(results)

    output = {
        'perils': perils,
        'results': results,
        'contributions': contributions.to_dict('records'),
        'aggregate_metrics': results['aggregate']['metrics'],
        'correlation_used': results.get('correlation_used', False),
        'peril_calibration': peril_overrides,
    }
    if scenario_id and scenario_id != "baseline":
        output['scenario_id'] = scenario_id

    # Add correlation info if used
    if results.get('correlation_used') and 'correlation_info' in results:
        output['correlation_info'] = results['correlation_info']

    aggregate_losses = results['aggregate']['losses']

    # Add EVT analysis for aggregate losses
    if include_evt:
        logger.info("Running EVT tail risk analysis on aggregate losses...")
        evt_results = analyze_tail_risk(aggregate_losses)
        output['evt_analysis'] = evt_results
        output['aggregate_metrics']['evt'] = {
            'gpd_var_95': evt_results['var_estimates']['var_95'],
            'gpd_tvar_95': evt_results['tvar_estimates']['tvar_95'],
            'gpd_shape': evt_results['gpd_parameters']['shape_xi'],
            'tail_type': evt_results['gpd_parameters']['tail_type'],
            'return_periods_evt': evt_results['return_period_levels']
        }

    # Add uncertainty quantification
    if include_uncertainty:
        logger.info(f"Running uncertainty analysis ({n_bootstrap} bootstrap samples)...")
        uncertainty_results = quantify_risk_uncertainty(
            aggregate_losses,
            n_bootstrap=n_bootstrap,
            include_gpd=False,  # GPD bootstrap is slow, skip for speed
            random_state=random_seed,
        )
        output['uncertainty'] = uncertainty_results
        output['aggregate_metrics']['confidence_intervals'] = {
            'var_95': uncertainty_results['confidence_intervals']['var_95'],
            'tvar_95': uncertainty_results['confidence_intervals']['tvar_95'],
            '100_year': uncertainty_results['confidence_intervals']['100_year'],
            'estimation_quality': uncertainty_results['summary']['estimation_quality']
        }

    return output


if __name__ == "__main__":
    print("=" * 60)
    print("Multi-Peril Financial Impact Analysis")
    print("=" * 60)

    # Run multi-peril analysis
    results = run_multi_peril_analysis()

    print(f"\nPerils Analyzed: {results['perils']}")
    print("\nPer-Peril Results:")
    for contrib in results['contributions']:
        print(f"  {contrib['peril_name']}: "
              f"Mean=${contrib['mean_loss']:,.0f} "
              f"({contrib['contribution_pct']:.1f}%)")

    print("\nAggregate Results:")
    agg = results['aggregate_metrics']
    print(f"  Mean Annual Loss: ${agg['descriptive_stats']['mean']:,.0f}")
    print(f"  VaR (95%): ${agg['risk_metrics']['var']:,.0f}")
    print(f"  TVaR (95%): ${agg['risk_metrics']['tvar']:,.0f}")
    print(f"  100-year loss: ${agg['return_periods']['100_year']:,.0f}")

