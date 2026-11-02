"""Permanent per-site regression suite (TRN §8.4).

Every landed/validated site becomes a frozen end-to-end fixture with acceptance thresholds
tied to the EDL error budget (TRN §12: 3-sigma < X m, P(gross error) < ~1e-4). A new model
ships only if it regresses NO prior site — that is how n=1 -> n=2 -> ... becomes monotonically
increasing evidence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# A candidate model is anything callable on a site's input that yields a SiteOutcome.
SiteOutcome = "tuple[float, float]"  # (error_3sigma_m, p_gross_error)


@dataclass
class RegressionSite:
    site_id: str
    max_error_3sigma_m: float
    max_p_gross: float
    evaluate: Callable[[object], tuple[float, float]]  # candidate -> (err_3s, p_gross)


@dataclass
class RegressionResult:
    site_id: str
    error_3sigma_m: float
    p_gross: float
    passed: bool


class RegressionSuite:
    def __init__(self, sites: list[RegressionSite] | None = None):
        self.sites = sites or []

    def add_site(self, site: RegressionSite) -> None:
        self.sites.append(site)

    def run(self, candidate: object) -> list[RegressionResult]:
        results = []
        for s in self.sites:
            err, pg = s.evaluate(candidate)
            results.append(
                RegressionResult(
                    site_id=s.site_id,
                    error_3sigma_m=err,
                    p_gross=pg,
                    passed=(err <= s.max_error_3sigma_m and pg <= s.max_p_gross),
                )
            )
        return results

    def gate(self, candidate: object) -> tuple[bool, list[RegressionResult]]:
        """Ship gate: True only if EVERY prior site passes (no regression allowed)."""
        results = self.run(candidate)
        return (all(r.passed for r in results), results)
