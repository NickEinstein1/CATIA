"""
Extreme Value Theory (EVT) Module for CATIA

Implements Generalized Pareto Distribution (GPD) for robust tail risk modeling.
Uses Peaks Over Threshold (POT) approach for extreme loss estimation.

Key concepts:
- GPD is theoretically justified for modeling exceedances over high thresholds
- Pickands-Balkema-de Haan theorem: exceedances follow GPD asymptotically
- More accurate VaR/TVaR estimates for rare events (100+ year return periods)
"""

import logging
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
from scipy.optimize import minimize, minimize_scalar

from catia.config import LOGGING_CONFIG, RISK_METRICS

logging.basicConfig(level=LOGGING_CONFIG["level"], format=LOGGING_CONFIG["format"])
logger = logging.getLogger(__name__)


def _gpd_neg_log_likelihood(params: np.ndarray, y: np.ndarray) -> float:
    """GPD negative log-likelihood in (xi, log sigma) parameterization."""
    xi, log_sigma = float(params[0]), float(params[1])
    # xi <= -1 makes the likelihood unbounded; keep to the regular region.
    if not np.isfinite(xi) or not np.isfinite(log_sigma) or xi <= -0.95 or xi > 5.0:
        return np.inf
    sigma = np.exp(log_sigma)
    n = y.size
    if abs(xi) < 1e-8:
        return n * log_sigma + float(np.sum(y)) / sigma
    z = xi * y / sigma
    if np.any(z <= -1.0):
        return np.inf
    return n * log_sigma + (1.0 + 1.0 / xi) * float(np.sum(np.log1p(z)))


def _gpd_mom_estimates(y: np.ndarray) -> Tuple[float, float]:
    """Moment estimators: mean = s/(1-xi), var = s^2/((1-xi)^2 (1-2xi))."""
    mean = float(np.mean(y))
    var = float(np.var(y, ddof=1)) if y.size > 1 else 0.0
    if var <= 0 or mean <= 0:
        return 0.0, max(mean, 1e-12)
    xi = 0.5 * (1.0 - mean ** 2 / var)
    return xi, mean * (1.0 - xi)


def _gpd_pwm_estimates(y: np.ndarray) -> Tuple[float, float]:
    """PWM estimators using a_1 = E[X (1 - F(X))] (Hosking & Wallis, xi = -k)."""
    n = y.size
    if n < 2:
        return 0.0, max(float(np.mean(y)) if n else 1.0, 1e-12)
    ys = np.sort(y)
    a0 = float(np.mean(ys))
    weights = (n - 1 - np.arange(n)) / (n - 1)
    a1 = float(np.mean(weights * ys))
    denom = a0 - 2.0 * a1
    if denom <= 0:
        return 0.0, max(a0, 1e-12)
    xi = 2.0 - a0 / denom
    sigma = 2.0 * a0 * a1 / denom
    return xi, sigma


def _gpd_profile_fit(y: np.ndarray) -> Optional[Tuple[float, float]]:
    """
    1D profile-likelihood MLE for GPD (Grimshaw 1993).

    Writing k = xi / sigma (domain k > -1 / max(y), k != 0), setting d(NLL)/d(xi) = 0
    gives the closed form xi(k) = mean(log(1 + k * y)) and sigma(k) = xi(k) / k > 0,
    reducing the 2D constrained problem to a 1D search over k.
    """
    y_max = float(np.max(y))
    y_min = float(np.min(y[y > 0])) if np.any(y > 0) else y_max
    if y_max <= 0:
        return None
    n = y.size

    def prof_nll(k: float) -> float:
        if abs(k) < 1e-12:
            mean_y = float(np.mean(y))
            return n * (np.log(mean_y) + 1.0)
        if k <= -1.0 / y_max:
            return np.inf
        xi = float(np.mean(np.log1p(k * y)))
        if xi <= -0.95 or xi > 5.0:
            return np.inf
        sigma = xi / k
        if sigma <= 0 or not np.isfinite(sigma):
            return np.inf
        return n * (np.log(sigma) + xi + 1.0)

    eps = 1e-9 / y_max
    lo = -1.0 / y_max + eps
    hi_upper = max(100.0 / max(y_min, 1e-12), 10.0 / y_max)

    candidates = [(0.0, float(np.mean(y)))]  # exponential (xi -> 0) limit
    # Negative-xi branch: k in (-1/y_max, 0)
    res_neg = minimize_scalar(prof_nll, bounds=(lo, -eps), method="bounded", options={"xatol": 1e-12})
    if res_neg.success and np.isfinite(res_neg.fun):
        k = float(res_neg.x)
        xi = float(np.mean(np.log1p(k * y)))
        candidates.append((xi, xi / k))

    # Positive-xi branch: bracket across decades of k > 0
    grid = np.geomspace(eps, hi_upper, 64)
    vals = np.array([prof_nll(float(g)) for g in grid])
    if np.any(np.isfinite(vals)):
        idx = int(np.nanargmin(vals))
        a = float(grid[max(0, idx - 2)])
        b = float(grid[min(len(grid) - 1, idx + 2)])
        res_pos = minimize_scalar(prof_nll, bounds=(a, b), method="bounded", options={"xatol": 1e-12})
        if res_pos.success and np.isfinite(res_pos.fun):
            k = float(res_pos.x)
            xi = float(np.mean(np.log1p(k * y)))
            if abs(k) >= 1e-12 and xi / k > 0:
                candidates.append((xi, xi / k))

    best: Optional[Tuple[float, float]] = None
    best_nll = np.inf
    for xi, sigma in candidates:
        if sigma > 0 and np.isfinite(xi) and np.isfinite(sigma):
            nll = _gpd_neg_log_likelihood(np.array([xi, np.log(sigma)]), y)
            if nll < best_nll:
                best_nll = nll
                best = (xi, sigma)
    return best


@dataclass
class GPDFitResult:
    """Results from GPD fitting."""
    shape: float  # xi (shape parameter): xi > 0 heavy tail, xi < 0 bounded, xi = 0 exponential
    scale: float  # sigma (scale parameter)
    threshold: float  # u (threshold)
    n_exceedances: int  # Number of observations above threshold
    n_total: int  # Total number of observations
    exceedance_rate: float  # Proportion of data above threshold
    method: str  # Fitting method used
    convergence: bool  # Whether optimization converged


class ExtremeValueAnalyzer:
    """
    Extreme Value Theory analyzer using Generalized Pareto Distribution.
    
    The GPD is used to model the distribution of exceedances over a threshold.
    CDF: F(x) = 1 - (1 + xi * x / sigma)^(-1/xi) for xi != 0
         F(x) = 1 - exp(-x / sigma) for xi = 0
    """
    
    def __init__(self, data: np.ndarray):
        """
        Initialize EVT analyzer.
        
        Args:
            data: Array of loss observations
        """
        self.data = np.asarray(data)
        self.n = len(self.data)
        self.gpd_fit: Optional[GPDFitResult] = None
        logger.info(f"ExtremeValueAnalyzer initialized with {self.n} observations")
    
    def select_threshold(self, method: str = "percentile", 
                         percentile: float = 90.0) -> float:
        """
        Select threshold for POT analysis.
        
        Args:
            method: Selection method ('percentile', 'mean_residual', 'sqrt_n')
            percentile: Percentile for threshold (default 90th)
        
        Returns:
            Selected threshold value
        """
        if method == "percentile":
            threshold = np.percentile(self.data, percentile)
        elif method == "sqrt_n":
            # Use top sqrt(n) observations (Hill estimator rule of thumb)
            k = int(np.sqrt(self.n))
            sorted_data = np.sort(self.data)[::-1]
            threshold = sorted_data[k] if k < self.n else sorted_data[-1]
        elif method == "mean_residual":
            # Mean residual life plot approach - find stability region
            threshold = np.percentile(self.data, 90)  # Fallback to 90th
        else:
            raise ValueError(f"Unknown threshold method: {method}")
        
        logger.info(f"Selected threshold: ${threshold:,.0f} (method={method})")
        return threshold
    
    def fit_gpd(self, threshold: Optional[float] = None,
                method: str = "mle") -> GPDFitResult:
        """
        Fit Generalized Pareto Distribution to exceedances.
        
        Args:
            threshold: Threshold value (auto-selected if None)
            method: Fitting method ('mle', 'mom', 'pwm')
        
        Returns:
            GPDFitResult with fitted parameters
        """
        if threshold is None:
            threshold = self.select_threshold()
        
        # Get exceedances
        exceedances = self.data[self.data > threshold] - threshold
        n_exceed = len(exceedances)
        
        if n_exceed < 10:
            logger.warning(f"Only {n_exceed} exceedances - results may be unreliable")
        
        if method == "mle":
            shape, scale, convergence = self._fit_gpd_mle(exceedances)
        elif method == "mom":
            shape, scale, convergence = self._fit_gpd_mom(exceedances)
        elif method == "pwm":
            shape, scale, convergence = self._fit_gpd_pwm(exceedances)
        else:
            raise ValueError(f"Unknown fitting method: {method}")
        
        self.gpd_fit = GPDFitResult(
            shape=shape,
            scale=scale,
            threshold=threshold,
            n_exceedances=n_exceed,
            n_total=self.n,
            exceedance_rate=n_exceed / self.n,
            method=method,
            convergence=convergence
        )
        
        logger.info(f"GPD fit: shape(ξ)={shape:.4f}, scale(σ)=${scale:,.0f}")
        logger.info(f"  Exceedances: {n_exceed}/{self.n} ({100*n_exceed/self.n:.1f}%)")
        
        return self.gpd_fit
    
    def _fit_gpd_mle(self, exceedances: np.ndarray) -> Tuple[float, float, bool]:
        """
        Maximum Likelihood Estimation for GPD.

        Normalizes exceedances to unit mean for scale invariance, solves the 1D
        Grimshaw profile likelihood, and polishes in (xi, log sigma) from
        profile, PWM, MoM, and exponential starts, keeping the lowest NLL.
        """
        y_raw = np.asarray(exceedances, dtype=float)
        y_raw = y_raw[np.isfinite(y_raw) & (y_raw >= 0)]
        if y_raw.size < 3:
            return 0.0, float(max(np.mean(y_raw) if y_raw.size else 1.0, 1e-12)), False
        scale = float(np.mean(y_raw))
        if scale <= 0:
            return 0.0, 1e-12, False
        y = y_raw / scale

        starts = [(0.0, 0.0)]
        prof = _gpd_profile_fit(y)
        if prof is not None:
            starts.insert(0, (float(np.clip(prof[0], -0.9, 4.5)), float(np.log(prof[1]))))
        for fitter in (_gpd_pwm_estimates, _gpd_mom_estimates):
            xi0, sigma0 = fitter(y)
            if np.isfinite(xi0) and np.isfinite(sigma0) and sigma0 > 0:
                starts.append((float(np.clip(xi0, -0.45, 1.5)), float(np.log(sigma0))))

        best_x: Optional[np.ndarray] = None
        best_nll = np.inf
        converged = False
        if prof is not None:
            cand = np.array([prof[0], np.log(prof[1])])
            nll = _gpd_neg_log_likelihood(cand, y)
            if np.isfinite(nll):
                best_x, best_nll, converged = cand, float(nll), True

        for x0 in starts[:3]:
            res = minimize(
                _gpd_neg_log_likelihood, np.asarray(x0), args=(y,),
                method="Nelder-Mead",
                options={"maxiter": 2000, "xatol": 1e-10, "fatol": 1e-11},
            )
            if np.isfinite(res.fun) and res.fun < best_nll:
                best_x, best_nll, converged = res.x, float(res.fun), bool(res.success)

        if best_x is None:
            xi0, sigma0 = _gpd_pwm_estimates(y)
            return float(xi0), float(max(sigma0, 1e-12) * scale), False
        return float(best_x[0]), float(np.exp(best_x[1]) * scale), converged

    def _fit_gpd_mom(self, exceedances: np.ndarray) -> Tuple[float, float, bool]:
        """Method of Moments estimation for GPD (valid for xi < 1/2)."""
        xi, sigma = _gpd_mom_estimates(np.asarray(exceedances, dtype=float))
        return xi, sigma, True

    def _fit_gpd_pwm(self, exceedances: np.ndarray) -> Tuple[float, float, bool]:
        """Probability Weighted Moments estimation for GPD (Hosking & Wallis 1987)."""
        xi, sigma = _gpd_pwm_estimates(np.asarray(exceedances, dtype=float))
        return xi, sigma, True

    def gpd_var(self, confidence: float = 0.95) -> float:
        """
        Calculate GPD-based Value-at-Risk.

        VaR_p = u + (sigma/xi) * [(n/Nu * (1-p))^(-xi) - 1]

        Args:
            confidence: Confidence level (e.g., 0.95 for 95% VaR)

        Returns:
            VaR estimate
        """
        if self.gpd_fit is None:
            self.fit_gpd()

        xi = self.gpd_fit.shape
        sigma = self.gpd_fit.scale
        u = self.gpd_fit.threshold
        zeta_u = self.gpd_fit.exceedance_rate

        p = confidence

        if abs(xi) < 1e-10:
            # Exponential case
            var = u + sigma * np.log(zeta_u / (1 - p))
        else:
            var = u + (sigma / xi) * ((zeta_u / (1 - p))**xi - 1)

        return var

    def gpd_tvar(self, confidence: float = 0.95) -> float:
        """
        Calculate GPD-based Tail Value-at-Risk (Expected Shortfall).

        TVaR_p = VaR_p / (1-xi) + (sigma - xi*u) / (1-xi)

        Args:
            confidence: Confidence level

        Returns:
            TVaR estimate
        """
        if self.gpd_fit is None:
            self.fit_gpd()

        xi = self.gpd_fit.shape
        sigma = self.gpd_fit.scale
        var = self.gpd_var(confidence)

        if xi >= 1:
            logger.warning("TVaR undefined for xi >= 1 (infinite mean)")
            return np.inf

        tvar = var / (1 - xi) + (sigma - xi * self.gpd_fit.threshold) / (1 - xi)

        return tvar

    def gpd_return_level(self, return_period: float) -> float:
        """
        Calculate loss level for a given return period.

        Args:
            return_period: Return period in years (e.g., 100 for 1-in-100 year)

        Returns:
            Expected loss level
        """
        if self.gpd_fit is None:
            self.fit_gpd()

        xi = self.gpd_fit.shape
        sigma = self.gpd_fit.scale
        u = self.gpd_fit.threshold
        zeta_u = self.gpd_fit.exceedance_rate

        # Probability of exceedance for return period
        p_exceed = 1 / return_period

        if abs(xi) < 1e-10:
            return_level = u + sigma * np.log(zeta_u / p_exceed)
        else:
            return_level = u + (sigma / xi) * ((zeta_u / p_exceed)**xi - 1)

        return return_level

    def calculate_all_evt_metrics(self) -> Dict:
        """
        Calculate comprehensive EVT-based risk metrics.

        Returns:
            Dictionary with all EVT metrics
        """
        if self.gpd_fit is None:
            self.fit_gpd()

        # Calculate VaR / TVaR across tail confidence levels
        confidence_levels = [
            ("90", 0.90),
            ("95", 0.95),
            ("99", 0.99),
            ("99_5", 0.995),
        ]
        var_estimates = {f"var_{label}": self.gpd_var(c) for label, c in confidence_levels}
        tvar_estimates = {f"tvar_{label}": self.gpd_tvar(c) for label, c in confidence_levels}

        # Calculate return period levels
        return_periods = RISK_METRICS["return_periods"]
        return_levels = {f"{rp}_year": self.gpd_return_level(rp) for rp in return_periods}

        # Compare with empirical estimates
        empirical_var_95 = np.percentile(self.data, 95)
        empirical_tvar_95 = np.mean(self.data[self.data >= empirical_var_95])

        return {
            'gpd_parameters': {
                'shape_xi': self.gpd_fit.shape,
                'scale_sigma': self.gpd_fit.scale,
                'threshold': self.gpd_fit.threshold,
                'exceedance_rate': self.gpd_fit.exceedance_rate,
                'tail_type': self._interpret_shape(self.gpd_fit.shape)
            },
            'var_estimates': var_estimates,
            'tvar_estimates': tvar_estimates,
            'return_period_levels': return_levels,
            'comparison': {
                'empirical_var_95': empirical_var_95,
                'gpd_var_95': var_estimates['var_95'],
                'var_difference_pct': (var_estimates['var_95'] - empirical_var_95) / empirical_var_95 * 100,
                'empirical_tvar_95': empirical_tvar_95,
                'gpd_tvar_95': tvar_estimates['tvar_95'],
                'tvar_difference_pct': (tvar_estimates['tvar_95'] - empirical_tvar_95) / empirical_tvar_95 * 100
            },
            'fit_quality': {
                'method': self.gpd_fit.method,
                'convergence': self.gpd_fit.convergence,
                'n_exceedances': self.gpd_fit.n_exceedances,
                'n_total': self.gpd_fit.n_total
            }
        }

    @staticmethod
    def _interpret_shape(xi: float) -> str:
        """Interpret the shape parameter."""
        if xi > 0.3:
            return "Heavy tail (Fréchet-type) - very high extreme risk"
        elif xi > 0:
            return "Heavy tail - elevated extreme risk"
        elif abs(xi) < 0.05:
            return "Exponential tail - moderate extreme risk"
        else:
            return "Bounded tail (Weibull-type) - limited extreme risk"


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def analyze_tail_risk(losses: np.ndarray, threshold_percentile: float = 90.0) -> Dict:
    """
    Perform complete EVT tail risk analysis.

    Args:
        losses: Array of loss observations
        threshold_percentile: Percentile for threshold selection

    Returns:
        Dictionary with comprehensive EVT analysis
    """
    analyzer = ExtremeValueAnalyzer(losses)
    threshold = analyzer.select_threshold(percentile=threshold_percentile)
    analyzer.fit_gpd(threshold=threshold, method="mle")

    return analyzer.calculate_all_evt_metrics()


def compare_risk_methods(losses: np.ndarray) -> Dict:
    """
    Compare empirical vs EVT-based risk metrics.

    Args:
        losses: Array of loss observations

    Returns:
        Comparison of methods for different return periods
    """
    analyzer = ExtremeValueAnalyzer(losses)
    analyzer.fit_gpd()

    return_periods = [10, 25, 50, 100, 250, 500, 1000]
    comparison = []

    for rp in return_periods:
        percentile = (1 - 1/rp) * 100
        empirical = np.percentile(losses, percentile) if percentile <= 100 else np.nan
        gpd = analyzer.gpd_return_level(rp)

        comparison.append({
            'return_period': rp,
            'empirical': empirical,
            'gpd': gpd,
            'difference_pct': ((gpd - empirical) / empirical * 100) if not np.isnan(empirical) else np.nan
        })

    return {
        'comparison': comparison,
        'gpd_parameters': {
            'shape': analyzer.gpd_fit.shape,
            'scale': analyzer.gpd_fit.scale,
            'threshold': analyzer.gpd_fit.threshold
        },
        'recommendation': _get_recommendation(analyzer.gpd_fit.shape)
    }


def _get_recommendation(shape: float) -> str:
    """Get recommendation based on tail behavior."""
    if shape > 0.2:
        return ("Heavy-tailed distribution detected. EVT/GPD estimates should be used "
                "for return periods beyond 50 years. Empirical estimates will underestimate risk.")
    elif shape > 0:
        return ("Moderately heavy tail. EVT improves accuracy for 100+ year return periods.")
    else:
        return ("Light or bounded tail. Empirical estimates may be adequate for most use cases.")


if __name__ == "__main__":
    # Demo with simulated catastrophe losses
    np.random.seed(42)

    # Simulate heavy-tailed losses (typical for CAT modeling)
    from scipy.stats import lognorm, pareto

    n_samples = 10000
    base_losses = lognorm.rvs(s=2, scale=np.exp(14), size=n_samples)

    print("=" * 70)
    print("Extreme Value Theory (EVT) Analysis Demo")
    print("=" * 70)

    # Analyze
    results = analyze_tail_risk(base_losses)

    print(f"\nGPD Parameters:")
    print(f"  Shape (ξ): {results['gpd_parameters']['shape_xi']:.4f}")
    print(f"  Scale (σ): ${results['gpd_parameters']['scale_sigma']:,.0f}")
    print(f"  Threshold: ${results['gpd_parameters']['threshold']:,.0f}")
    print(f"  Tail Type: {results['gpd_parameters']['tail_type']}")

    print(f"\nVaR Estimates:")
    for level, value in results['var_estimates'].items():
        print(f"  {level}: ${value:,.0f}")

    print(f"\nTVaR Estimates:")
    for level, value in results['tvar_estimates'].items():
        print(f"  {level}: ${value:,.0f}")

    print(f"\nReturn Period Levels:")
    for period, value in results['return_period_levels'].items():
        print(f"  {period}: ${value:,.0f}")

    print(f"\nComparison (Empirical vs GPD at 95%):")
    print(f"  Empirical VaR: ${results['comparison']['empirical_var_95']:,.0f}")
    print(f"  GPD VaR: ${results['comparison']['gpd_var_95']:,.0f}")
    print(f"  Difference: {results['comparison']['var_difference_pct']:.1f}%")

