"""Prior validation, discriminated-union parsing and closed-form summaries (checked against scipy.stats)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy import stats

from adtfs.contracts import (
    PRIOR_ADAPTER,
    Fixed,
    GroundCondition,
    LogNormal,
    LogUniform,
    Normal,
    ParameterSpec,
    ParameterStatus,
    ProvenanceClass,
    SpikeAndSlab,
    TruncatedNormal,
    Uniform,
)
from adtfs.contracts.priors import TRUNCATED_NORMAL_MIN_MASS

VALID_PRIORS: list[dict[str, Any]] = [
    {"kind": "fixed", "value": 0.005},
    {"kind": "normal", "mu": 0.3, "sigma": 0.2},
    {"kind": "lognormal", "mu_log": -1.0, "sigma_log": 0.5},
    {"kind": "uniform", "lower": 1.0, "upper": 8.0},
    {"kind": "loguniform", "lower": 1e-4, "upper": 0.1},
    {"kind": "truncated_normal", "mu": 0.0, "sigma": 1.0, "lower": 0.0},
    {"kind": "truncated_normal", "mu": 1.0, "sigma": 0.5, "upper": 1.2},
    {"kind": "truncated_normal", "mu": 0.0, "sigma": 1.0, "lower": -1.0, "upper": 2.0},
    {"kind": "spike_and_slab", "pi0": 0.5, "slab": {"kind": "loguniform", "lower": 0.01, "upper": 1.0}},
    {"kind": "spike_and_slab", "pi0": 0.2, "spike_value": 0.0, "slab": {"kind": "normal", "mu": 1.0, "sigma": 0.1}},
]

INVALID_PRIORS: list[tuple[str, dict[str, Any]]] = [
    ("normal sigma zero", {"kind": "normal", "mu": 0.0, "sigma": 0.0}),
    ("normal sigma negative", {"kind": "normal", "mu": 0.0, "sigma": -1.0}),
    ("normal nan mean", {"kind": "normal", "mu": math.nan, "sigma": 1.0}),
    ("normal infinite mean", {"kind": "normal", "mu": math.inf, "sigma": 1.0}),
    ("lognormal sigma zero", {"kind": "lognormal", "mu_log": 0.0, "sigma_log": 0.0}),
    ("lognormal mean overflow", {"kind": "lognormal", "mu_log": 700.0, "sigma_log": 2.0}),
    ("uniform empty", {"kind": "uniform", "lower": 1.0, "upper": 1.0}),
    ("uniform reversed", {"kind": "uniform", "lower": 2.0, "upper": 1.0}),
    ("uniform width overflow", {"kind": "uniform", "lower": -1.7e308, "upper": 1.7e308}),
    ("loguniform zero lower", {"kind": "loguniform", "lower": 0.0, "upper": 1.0}),
    ("loguniform negative lower", {"kind": "loguniform", "lower": -1.0, "upper": 1.0}),
    ("loguniform reversed", {"kind": "loguniform", "lower": 1.0, "upper": 0.5}),
    ("truncated no bounds", {"kind": "truncated_normal", "mu": 0.0, "sigma": 1.0}),
    ("truncated reversed", {"kind": "truncated_normal", "mu": 0.0, "sigma": 1.0, "lower": 1.0, "upper": 0.0}),
    ("truncated negligible mass", {"kind": "truncated_normal", "mu": 0.0, "sigma": 1.0, "lower": 10.0}),
    ("truncated sigma zero", {"kind": "truncated_normal", "mu": 0.0, "sigma": 0.0, "lower": 0.0}),
    ("spike pi0 zero", {"kind": "spike_and_slab", "pi0": 0.0, "slab": {"kind": "normal", "mu": 0.0, "sigma": 1.0}}),
    ("spike pi0 one", {"kind": "spike_and_slab", "pi0": 1.0, "slab": {"kind": "normal", "mu": 0.0, "sigma": 1.0}}),
    ("spike fixed slab", {"kind": "spike_and_slab", "pi0": 0.5, "slab": {"kind": "fixed", "value": 1.0}}),
    (
        "spike nested",
        {
            "kind": "spike_and_slab",
            "pi0": 0.5,
            "slab": {"kind": "spike_and_slab", "pi0": 0.5, "slab": {"kind": "normal", "mu": 0.0, "sigma": 1.0}},
        },
    ),
    ("unknown kind", {"kind": "cauchy", "loc": 0.0, "scale": 1.0}),
    ("missing kind", {"mu": 0.0, "sigma": 1.0}),
    ("extra field", {"kind": "normal", "mu": 0.0, "sigma": 1.0, "df": 3}),
]


@pytest.mark.parametrize("payload", VALID_PRIORS, ids=lambda p: str(p["kind"]))
def test_valid_priors_parse_through_the_discriminated_union(payload: dict[str, Any]) -> None:
    prior = PRIOR_ADAPTER.validate_python(payload)
    assert prior.kind == payload["kind"]
    low, high = prior.support()
    assert low <= prior.mean() <= high
    assert PRIOR_ADAPTER.validate_json(PRIOR_ADAPTER.dump_json(prior)) == prior


@pytest.mark.parametrize(("label", "payload"), INVALID_PRIORS, ids=[label for label, _ in INVALID_PRIORS])
def test_invalid_prior_parameters_are_rejected(label: str, payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PRIOR_ADAPTER.validate_python(payload)


def test_union_resolves_the_expected_classes() -> None:
    expected = [Fixed, Normal, LogNormal, Uniform, LogUniform, TruncatedNormal, TruncatedNormal, TruncatedNormal]
    parsed = [PRIOR_ADAPTER.validate_python(payload) for payload in VALID_PRIORS[: len(expected)]]
    assert [type(prior) for prior in parsed] == expected
    spike = PRIOR_ADAPTER.validate_python(VALID_PRIORS[8])
    assert isinstance(spike, SpikeAndSlab)
    assert isinstance(spike.slab, LogUniform)


def test_priors_are_frozen() -> None:
    prior = Normal(mu=0.0, sigma=1.0)
    with pytest.raises(ValidationError):
        prior.mu = 1.0


def test_closed_form_means_match_scipy() -> None:
    lognormal = LogNormal(mu_log=-1.0, sigma_log=0.5)
    assert lognormal.mean() == pytest.approx(stats.lognorm(s=0.5, scale=math.exp(-1.0)).mean(), rel=1e-12)
    assert lognormal.median() == pytest.approx(math.exp(-1.0), rel=1e-12)
    loguniform = LogUniform(lower=1e-4, upper=0.1)
    assert loguniform.mean() == pytest.approx(stats.loguniform(1e-4, 0.1).mean(), rel=1e-12)
    assert Uniform(lower=1.0, upper=8.0).mean() == pytest.approx(4.5)
    assert Fixed(value=0.005).support() == (0.005, 0.005)
    assert Normal(mu=0.3, sigma=0.2).support() == (-math.inf, math.inf)


@pytest.mark.parametrize(
    ("mu", "sigma", "lower", "upper"),
    [
        (0.0, 1.0, 0.0, None),
        (0.0, 1.0, None, 0.0),
        (0.0, 1.0, -1.0, 2.0),
        (0.0, 1.0, 3.0, None),  # upper tail: mass computed from survival functions
        (0.0, 1.0, 4.0, 4.5),
        (2.0, 0.3, None, 1.0),  # lower tail
    ],
)
def test_truncated_normal_mean_and_mass_match_scipy(
    mu: float, sigma: float, lower: float | None, upper: float | None
) -> None:
    prior = TruncatedNormal(mu=mu, sigma=sigma, lower=lower, upper=upper)
    a = -math.inf if lower is None else (lower - mu) / sigma
    b = math.inf if upper is None else (upper - mu) / sigma
    reference = stats.truncnorm(a, b, loc=mu, scale=sigma)
    assert prior.mean() == pytest.approx(reference.mean(), rel=1e-9)
    assert prior.mass() == pytest.approx(stats.norm.cdf(b) - stats.norm.cdf(a), rel=1e-9, abs=1e-15)


def test_truncated_normal_minimum_mass_threshold() -> None:
    assert TRUNCATED_NORMAL_MIN_MASS == 1e-6
    # mass just above the threshold is accepted (P(Z > 4.7) ~ 1.3e-6)
    TruncatedNormal(mu=0.0, sigma=1.0, lower=4.7)
    with pytest.raises(ValidationError, match="mass"):
        TruncatedNormal(mu=0.0, sigma=1.0, lower=4.9)


def test_spike_and_slab_mean_and_support() -> None:
    prior = SpikeAndSlab(pi0=0.25, spike_value=0.0, slab=Uniform(lower=1.0, upper=3.0))
    assert prior.mean() == pytest.approx(0.75 * 2.0)
    assert prior.support() == (0.0, 3.0)


@settings(max_examples=200, deadline=None)
@given(
    mu=st.floats(-10.0, 10.0),
    sigma=st.floats(0.01, 5.0),
    lower_offset=st.floats(-3.0, 3.0),
    width=st.floats(0.05, 10.0),
)
def test_truncated_normal_mean_lies_in_support(mu: float, sigma: float, lower_offset: float, width: float) -> None:
    lower = mu + lower_offset * sigma
    prior = TruncatedNormal(mu=mu, sigma=sigma, lower=lower, upper=lower + width * sigma)
    low, high = prior.support()
    assert low <= prior.mean() <= high
    reference = stats.truncnorm(lower_offset, lower_offset + width, loc=mu, scale=sigma).mean()
    assert prior.mean() == pytest.approx(reference, rel=1e-7, abs=1e-9 * sigma)


def test_parameter_value_only_carries_a_fixed_prior() -> None:
    spec = ParameterSpec(
        name="gain",
        unit="1",
        value=2.0,
        calibration_ref="validation/reports/synthetic_calibration.json",
        status=ParameterStatus.CALIBRATED,
        provenance_class=ProvenanceClass.MEASURED,
        ground_condition=GroundCondition.NOT_APPLICABLE,
    )
    assert spec.effective_prior == Fixed(value=2.0)
    assert spec.nominal == 2.0
    assert spec.sigma == 0.0
    assert spec.is_point_mass
    payload = spec.model_dump(mode="json") | {"value": None, "prior": {"kind": "uniform", "lower": 1.0, "upper": 3.0}}
    with_prior = ParameterSpec.model_validate(payload)
    assert with_prior.effective_prior == Uniform(lower=1.0, upper=3.0)
    assert with_prior.nominal == pytest.approx(2.0)
    assert with_prior.sigma == pytest.approx(2.0 / math.sqrt(12.0))
    assert not with_prior.is_point_mass


def _reference_moments(payload: dict[str, Any]) -> tuple[float, float]:
    """Mean and variance of a prior computed independently with scipy.stats (mixture by the law of total variance)."""
    kind = payload["kind"]
    if kind == "fixed":
        return payload["value"], 0.0
    if kind == "normal":
        return payload["mu"], payload["sigma"] ** 2
    if kind == "lognormal":
        dist = stats.lognorm(s=payload["sigma_log"], scale=math.exp(payload["mu_log"]))
    elif kind == "uniform":
        dist = stats.uniform(loc=payload["lower"], scale=payload["upper"] - payload["lower"])
    elif kind == "loguniform":
        dist = stats.loguniform(payload["lower"], payload["upper"])
    elif kind == "truncated_normal":
        mu, sigma = payload["mu"], payload["sigma"]
        a = -math.inf if payload.get("lower") is None else (payload["lower"] - mu) / sigma
        b = math.inf if payload.get("upper") is None else (payload["upper"] - mu) / sigma
        dist = stats.truncnorm(a, b, loc=mu, scale=sigma)
    else:
        pi0, spike = payload["pi0"], payload.get("spike_value", 0.0)
        slab_mean, slab_var = _reference_moments(payload["slab"])
        mean = pi0 * spike + (1.0 - pi0) * slab_mean
        second = pi0 * spike**2 + (1.0 - pi0) * (slab_var + slab_mean**2)
        return mean, second - mean**2
    return float(dist.mean()), float(dist.var())


@pytest.mark.parametrize("payload", VALID_PRIORS, ids=lambda p: str(p["kind"]))
def test_closed_form_variances_match_scipy(payload: dict[str, Any]) -> None:
    prior = PRIOR_ADAPTER.validate_python(payload)
    mean, variance = _reference_moments(payload)
    assert prior.mean() == pytest.approx(mean, rel=1e-9, abs=1e-15)
    assert prior.variance() == pytest.approx(variance, rel=1e-8, abs=1e-15)
    assert prior.std() == pytest.approx(math.sqrt(variance), rel=1e-8, abs=1e-15)


@pytest.mark.parametrize(
    ("mu", "sigma", "lower", "upper"),
    [(0.0, 1.0, 0.0, None), (0.0, 1.0, None, 0.0), (0.0, 1.0, 3.0, None), (0.0, 1.0, 4.0, 4.5), (2.0, 0.3, None, 1.0)],
)
def test_truncated_normal_variance_in_the_tails_matches_scipy(
    mu: float, sigma: float, lower: float | None, upper: float | None
) -> None:
    prior = TruncatedNormal(mu=mu, sigma=sigma, lower=lower, upper=upper)
    a = -math.inf if lower is None else (lower - mu) / sigma
    b = math.inf if upper is None else (upper - mu) / sigma
    assert prior.variance() == pytest.approx(stats.truncnorm(a, b, loc=mu, scale=sigma).var(), rel=1e-6)


def test_lognormal_variance_overflow_is_infinite() -> None:
    assert LogNormal(mu_log=690.0, sigma_log=4.0).variance() == math.inf
