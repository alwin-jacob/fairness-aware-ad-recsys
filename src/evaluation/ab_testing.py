"""A/B testing framework using statsmodels.

Compares control (baseline) vs treatment (ALS + fairness) models:
- Two-sample t-test for each metric
- Confidence intervals
- Effect size (Cohen's d)
- Power analysis

Control = PopularityBaseline or VanillaMF
Treatment = ALS + cvxpy fairness
"""

from __future__ import annotations

import numpy as np
import statsmodels.stats.api as sms
from scipy import stats


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Compute Cohen's d effect size between two groups.

    d = (mean1 - mean2) / pooled_std

    Interpretation:
        |d| < 0.2: negligible
        0.2 <= |d| < 0.5: small
        0.5 <= |d| < 0.8: medium
        |d| >= 0.8: large
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = group1.var(ddof=1), group2.var(ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std < 1e-10:
        return 0.0
    return float((group1.mean() - group2.mean()) / pooled_std)


def _interpret_effect_size(d: float) -> str:
    """Interpret Cohen's d magnitude."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    return "large"


def run_ab_test(
    control_metrics: dict[str, np.ndarray],
    treatment_metrics: dict[str, np.ndarray],
    significance_level: float = 0.05,
) -> dict:
    """Run A/B test comparing control and treatment per-user metrics.

    For each shared metric, performs:
    1. Welch's two-sample t-test (unequal variance)
    2. 95% confidence interval on the difference
    3. Cohen's d effect size
    4. Power analysis (power at the observed effect size)

    Args:
        control_metrics: metric_name -> array of per-user values (control group).
        treatment_metrics: metric_name -> array of per-user values (treatment group).
        significance_level: alpha level for hypothesis testing.

    Returns:
        Dict mapping metric_name to result dict with:
            t_stat, p_value, ci_lower, ci_upper, effect_size,
            effect_interpretation, power, significant, treatment_mean,
            control_mean, difference
    """
    results = {}

    shared_metrics = set(control_metrics.keys()) & set(treatment_metrics.keys())

    for metric_name in sorted(shared_metrics):
        control = np.asarray(control_metrics[metric_name], dtype=np.float64)
        treatment = np.asarray(treatment_metrics[metric_name], dtype=np.float64)

        if len(control) < 2 or len(treatment) < 2:
            continue

        # Welch's t-test (does not assume equal variances)
        t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)

        # Confidence interval on the difference (treatment - control)
        diff = treatment.mean() - control.mean()
        se_diff = np.sqrt(treatment.var(ddof=1) / len(treatment)
                          + control.var(ddof=1) / len(control))
        z = stats.norm.ppf(1 - significance_level / 2)
        ci_lower = diff - z * se_diff
        ci_upper = diff + z * se_diff

        # Cohen's d
        d = cohens_d(treatment, control)

        # Power analysis
        # Use the observed effect size to estimate power
        n_obs = min(len(control), len(treatment))
        try:
            power_analysis = sms.TTestIndPower()
            power = power_analysis.power(
                effect_size=abs(d) if abs(d) > 0.001 else 0.001,
                nobs1=len(treatment),
                ratio=len(control) / len(treatment),
                alpha=significance_level,
            )
        except Exception:
            power = float("nan")

        results[metric_name] = {
            "t_stat": float(t_stat),
            "p_value": float(p_value),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "effect_size": float(d),
            "effect_interpretation": _interpret_effect_size(d),
            "power": float(power),
            "significant": p_value < significance_level,
            "treatment_mean": float(treatment.mean()),
            "control_mean": float(control.mean()),
            "difference": float(diff),
        }

    return results


def format_ab_results(results: dict, significance_level: float = 0.05) -> str:
    """Format A/B test results as a readable table.

    Args:
        results: output of run_ab_test().
        significance_level: alpha level used.

    Returns:
        Formatted string table.
    """
    lines = []
    lines.append(f"A/B Test Results (alpha={significance_level})")
    lines.append("=" * 95)
    lines.append(
        f"{'Metric':<15} {'Control':>10} {'Treatment':>10} {'Diff':>10} "
        f"{'p-value':>10} {'Cohen d':>10} {'Sig?':>6} {'Power':>8}"
    )
    lines.append("-" * 95)

    for metric_name, r in sorted(results.items()):
        sig_marker = " ***" if r["significant"] else ""
        lines.append(
            f"{metric_name:<15} {r['control_mean']:>10.4f} {r['treatment_mean']:>10.4f} "
            f"{r['difference']:>+10.4f} {r['p_value']:>10.4f} {r['effect_size']:>+10.3f} "
            f"{'YES' if r['significant'] else 'no':>6} {r['power']:>8.3f}"
            f"{sig_marker}"
        )

    lines.append("-" * 95)
    lines.append("*** = statistically significant at the given alpha level")
    return "\n".join(lines)


def compute_sample_size(
    effect_size: float = 0.2,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> int:
    """Compute required sample size per group for a given target power.

    Args:
        effect_size: target Cohen's d effect size.
        alpha: significance level.
        power: desired statistical power.
        ratio: n_control / n_treatment.

    Returns:
        Required sample size for the treatment group.
    """
    analysis = sms.TTestIndPower()
    n = analysis.solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=ratio,
    )
    return int(np.ceil(n))
