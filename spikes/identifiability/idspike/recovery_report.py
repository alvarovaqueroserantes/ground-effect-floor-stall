"""Aggregation of model-class recovery replicates: confusion matrices, recall and precision, paired tier comparisons.

Failure tags are descriptive heuristics attached to misclassified replicates; they are not causal attributions. The
effect of the T1 gap-estimate bias is measured only by the paired T1 vs T1_nobias comparison (exact McNemar test).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from idspike.common import mcnemar_exact, quantiles, wilson_interval
from idspike.floor_models import CLASS_GK, CLASS_PREISACH, CLASS_RELAY, CLASSES

AMBIGUOUS = "ambiguous"
OPTIMIZER_SHORTFALL_TOL = 2.0  # log-likelihood units: true-class fit worse than the truth point by more than this
NARROW_SPREAD_MM = 1.2
HAZARD_UNEXPRESSED = 0.5  # expected hazard stalls in the training record


def confusion(records: list[dict[str, Any]], tier: str, rule: str) -> dict[str, dict[str, int]]:
    """Counts[truth][selected] for a tier and a selection rule (``bic``, ``heldout`` or ``consensus``)."""
    labels = [*CLASSES, AMBIGUOUS] if rule == "consensus" else list(CLASSES)
    table = {t: dict.fromkeys(labels, 0) for t in CLASSES}
    for rec in records:
        if tier not in rec["tiers"]:
            continue
        table[rec["truth_class"]][selected(rec, tier, rule)] += 1
    return table


def selected(rec: dict[str, Any], tier: str, rule: str) -> str:
    tr = rec["tiers"][tier]
    if rule == "bic":
        return str(tr["selected_bic"])
    if rule == "heldout":
        return str(tr["selected_heldout"])
    if rule == "consensus":
        return str(tr["selected_bic"]) if tr["selected_bic"] == tr["selected_heldout"] else AMBIGUOUS
    raise ValueError(rule)


def recovery_rates(table: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Per-class and pooled recovery rate with Wilson 95 % intervals."""
    out: dict[str, Any] = {}
    hits_total = 0
    n_total = 0
    for truth, row in table.items():
        n = sum(row.values())
        hits = row.get(truth, 0)
        lo, hi = wilson_interval(hits, n)
        out[truth] = {"hits": hits, "n": n, "rate": hits / n if n else float("nan"), "wilson95": [lo, hi]}
        hits_total += hits
        n_total += n
    lo, hi = wilson_interval(hits_total, n_total)
    out["pooled"] = {
        "hits": hits_total,
        "n": n_total,
        "rate": hits_total / n_total if n_total else float("nan"),
        "wilson95": [lo, hi],
    }
    return out


def precision_rates(table: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Per-class precision (true selections / all selections of that class) with Wilson 95 % intervals."""
    out: dict[str, Any] = {}
    for cls in CLASSES:
        selected_n = sum(row.get(cls, 0) for row in table.values())
        hits = table.get(cls, {}).get(cls, 0)
        lo, hi = wilson_interval(hits, selected_n)
        out[cls] = {
            "hits": hits,
            "selected": selected_n,
            "rate": hits / selected_n if selected_n else float("nan"),
            "wilson95": [lo, hi],
        }
    return out


def paired_tier_comparison(records: list[dict[str, Any]], tier_a: str, tier_b: str, rule: str) -> dict[str, Any]:
    """Paired correctness of the same replicates at two tiers, with the exact McNemar test per class and pooled."""
    groups: dict[str, list[dict[str, Any]]] = {cls: [] for cls in CLASSES}
    for rec in records:
        if tier_a in rec["tiers"] and tier_b in rec["tiers"]:
            groups[rec["truth_class"]].append(rec)

    def table(recs: list[dict[str, Any]]) -> dict[str, Any]:
        counts = {"both_correct": 0, "only_a_correct": 0, "only_b_correct": 0, "both_wrong": 0}
        discordant: list[dict[str, Any]] = []
        changed_selection = 0
        for rec in recs:
            truth = rec["truth_class"]
            sel_a = selected(rec, tier_a, rule)
            sel_b = selected(rec, tier_b, rule)
            ok_a, ok_b = sel_a == truth, sel_b == truth
            changed_selection += int(sel_a != sel_b)
            key = (
                "both_correct"
                if ok_a and ok_b
                else "only_a_correct"
                if ok_a
                else "only_b_correct"
                if ok_b
                else "both_wrong"
            )
            counts[key] += 1
            if ok_a != ok_b:
                discordant.append({"truth_class": truth, "replicate": rec["replicate"], tier_a: sel_a, tier_b: sel_b})
        return {
            "n_pairs": len(recs),
            **counts,
            "selection_changed": changed_selection,
            "mcnemar_exact_p_two_sided": mcnemar_exact(counts["only_a_correct"], counts["only_b_correct"]),
            "discordant_replicates": discordant,
        }

    out: dict[str, Any] = {"tier_a": tier_a, "tier_b": tier_b, "rule": rule}
    for cls, recs in groups.items():
        out[cls] = table(recs)
    out["pooled"] = table([r for recs in groups.values() for r in recs])
    return out


def loop_confusion(records: list[dict[str, Any]], tier: str) -> dict[str, Any]:
    """2x2 static-loop existence table (truth loop vs loop implied by the BIC-selected fit)."""
    table = {"truth_loop": {"fit_loop": 0, "fit_no_loop": 0}, "truth_no_loop": {"fit_loop": 0, "fit_no_loop": 0}}
    for rec in records:
        if tier not in rec["tiers"]:
            continue
        tr = rec["tiers"][tier]
        fit_loop = bool(tr["fit_loop"][tr["selected_bic"]]["loop"])
        row = "truth_loop" if rec["truth_loop"] else "truth_no_loop"
        table[row]["fit_loop" if fit_loop else "fit_no_loop"] += 1
    hits = table["truth_loop"]["fit_loop"] + table["truth_no_loop"]["fit_no_loop"]
    n = sum(sum(r.values()) for r in table.values())
    lo, hi = wilson_interval(hits, n)
    return {"table": table, "accuracy": hits / n if n else float("nan"), "wilson95": [lo, hi], "n": n}


def failure_tags(rec: dict[str, Any], tier: str) -> list[str]:
    """Descriptive failure-mode tags for a BIC misclassification (definitions in the report ``failure_mode_rules``).

    Tags describe the fitted and true worlds; they do not attribute causes. Tier-to-tier effects (for example the T1
    gap-estimate bias) are reported only through :func:`paired_tier_comparison`.
    """
    tr = rec["tiers"][tier]
    truth = rec["truth_class"]
    chosen = tr["selected_bic"]
    tags: list[str] = []
    if tr["optimizer_shortfall"] > OPTIMIZER_SHORTFALL_TOL:
        tags.append("optimizer_failure_true_class")
    chosen_loop = bool(tr["fit_loop"][chosen]["loop"])
    if truth == CLASS_GK and chosen == CLASS_RELAY and not chosen_loop:
        tags.append("loop_erased_relay_mimics_memoryless_threshold")
    if truth == CLASS_GK and chosen == CLASS_PREISACH and not chosen_loop:
        tags.append("zero_width_preisach_mimics_memoryless_threshold")
    if truth == CLASS_RELAY and not rec["truth_loop"] and chosen == CLASS_GK:
        tags.append("truth_loop_erased_by_hazard")
    if truth == CLASS_RELAY and chosen == CLASS_PREISACH:
        expected = rec["truth_diagnostics_train"].get("expected_hazard_stalls", 0.0)
        if expected < HAZARD_UNEXPRESSED:
            tags.append("hazard_unexpressed_relay_equals_narrow_preisach")
        else:
            tags.append("hazard_stalls_absorbed_by_threshold_spread")
    if truth == CLASS_PREISACH and chosen == CLASS_RELAY:
        if rec["truth"]["spread_mm"] < NARROW_SPREAD_MM:
            tags.append("narrow_spread_preisach_equals_relay")
        else:
            tags.append("spread_absorbed_by_hazard_and_lag")
    if truth == CLASS_PREISACH and chosen == CLASS_GK:
        tags.append("loop_missed_preisach_as_memoryless")
    if truth == CLASS_RELAY and rec["truth_loop"] and chosen == CLASS_GK:
        tags.append("loop_missed_relay_as_memoryless")
    if not tags:
        tags.append("unexplained")
    return tags


def parameter_errors(records: list[dict[str, Any]], tier: str) -> dict[str, Any]:
    """Errors of the true-class candidate's threshold parameters (fitted minus truth) in mm."""
    out: dict[str, Any] = {}
    for cls, names in (
        (CLASS_GK, (("h_c_mm", "h_c_mm"),)),
        (CLASS_RELAY, (("h_s_mm", "h_s_mm"), ("delta_mm", "delta_mm"))),
        (CLASS_PREISACH, (("h_s_mm", "h_s_mm"), ("delta_mm", "delta_mm"), ("spread_mm", "spread_mm"))),
    ):
        per_param: dict[str, Any] = {}
        for fit_name, truth_name in names:
            errs = [
                rec["tiers"][tier]["fits"][cls]["params"][fit_name] - rec["truth"][truth_name]
                for rec in records
                if rec["truth_class"] == cls and tier in rec["tiers"]
            ]
            arr = np.asarray(errs, dtype=np.float64)
            per_param[fit_name] = {
                "n": int(arr.size),
                "median_abs_error": float(np.median(np.abs(arr))) if arr.size else float("nan"),
                "bias": float(np.mean(arr)) if arr.size else float("nan"),
                **quantiles(arr, (0.05, 0.5, 0.95)),
            }
        out[cls] = per_param
    return out


def fit_budget_by_class(records: list[dict[str, Any]], tier: str) -> dict[str, Any]:
    """Evidence that start budgets are symmetric: starts and cross seeds per pass, evaluations and seconds per class."""
    out: dict[str, Any] = {}
    for cls in CLASSES:
        fits = [r["tiers"][tier]["fits"][cls] for r in records if tier in r["tiers"]]
        out[cls] = {
            "starts_per_pass_distinct": sorted({tuple(f.get("starts_per_pass", [])) for f in fits}),
            "cross_seeds_per_pass_distinct": sorted({tuple(f.get("cross_seeds_per_pass", [])) for f in fits}),
            "n_evals_quantiles": quantiles(np.asarray([f["n_evals"] for f in fits], dtype=np.float64)),
            "seconds_quantiles": quantiles(np.asarray([f["seconds"] for f in fits], dtype=np.float64)),
            "likelihood": sorted({str(f.get("likelihood", "unknown")) for f in fits}),
        }
    return out


def summarize_tier(records: list[dict[str, Any]], tier: str) -> dict[str, Any]:
    """All tier-level statistics for the report."""
    tier_records = [r for r in records if tier in r["tiers"]]
    confusions = {rule: confusion(tier_records, tier, rule) for rule in ("bic", "heldout", "consensus")}
    failures: list[dict[str, Any]] = []
    tag_counts: dict[str, int] = {}
    for rec in tier_records:
        tr = rec["tiers"][tier]
        if tr["selected_bic"] != rec["truth_class"]:
            tags = failure_tags(rec, tier)
            for tag in tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            failures.append(
                {
                    "truth_class": rec["truth_class"],
                    "replicate": rec["replicate"],
                    "selected_bic": tr["selected_bic"],
                    "selected_heldout": tr["selected_heldout"],
                    "delta_bic_true_minus_best_other": tr["delta_bic_true_minus_best_other"],
                    "optimizer_shortfall": tr["optimizer_shortfall"],
                    "truth_loop": rec["truth_loop"],
                    "truth_upper_branch_survival": rec["truth_upper_branch_survival"],
                    "tags": tags,
                }
            )
    margins = np.asarray([r["tiers"][tier]["bic_margin"] for r in tier_records], dtype=np.float64)
    shortfalls = np.asarray([r["tiers"][tier]["optimizer_shortfall"] for r in tier_records], dtype=np.float64)
    ho_margins = np.asarray([r["tiers"][tier]["heldout_relative_margin"] for r in tier_records], dtype=np.float64)
    agree = sum(1 for r in tier_records if r["tiers"][tier]["selected_bic"] == r["tiers"][tier]["selected_heldout"])
    fit_seconds = [sum(f["seconds"] for f in r["tiers"][tier]["fits"].values()) for r in tier_records]
    return {
        "n_replicates": len(tier_records),
        "confusion": confusions,
        "recovery": {rule: recovery_rates(table) for rule, table in confusions.items() if rule != "consensus"},
        "precision": {rule: precision_rates(table) for rule, table in confusions.items() if rule != "consensus"},
        "consensus_abstention_rate": 1.0 - agree / len(tier_records) if tier_records else float("nan"),
        "consensus_accuracy_when_decided": _consensus_accuracy(confusions["consensus"]),
        "loop_existence": loop_confusion(tier_records, tier),
        "bic_margin_quantiles": quantiles(margins, (0.05, 0.25, 0.5, 0.75, 0.95)),
        "heldout_relative_margin_quantiles": quantiles(ho_margins, (0.05, 0.25, 0.5, 0.75, 0.95)),
        "optimizer_shortfall_quantiles": quantiles(shortfalls, (0.05, 0.5, 0.95)),
        "optimizer_failures_true_class": int(np.sum(shortfalls > OPTIMIZER_SHORTFALL_TOL)),
        "misclassifications_bic": failures,
        "failure_tag_counts_bic": tag_counts,
        "parameter_errors_true_class": parameter_errors(tier_records, tier),
        "gap_error_rms_mm_quantiles": quantiles(
            np.asarray([r["tiers"][tier]["gap_error_rms_mm"] for r in tier_records]), (0.05, 0.5, 0.95)
        ),
        "fit_seconds_per_replicate_quantiles": quantiles(np.asarray(fit_seconds), (0.05, 0.5, 0.95)),
        "fit_budget_by_class": fit_budget_by_class(tier_records, tier),
        "diagnostic_relay_openloop_minus_filtered_negll_at_fit_quantiles": quantiles(
            np.asarray(
                [
                    r["tiers"][tier].get("diagnostic_relay_openloop_minus_filtered_negll_at_fit", float("nan"))
                    for r in tier_records
                ],
                dtype=np.float64,
            ),
            (0.05, 0.5, 0.95),
        ),
    }


def _consensus_accuracy(table: dict[str, dict[str, int]]) -> dict[str, Any]:
    hits = sum(row[t] for t, row in table.items())
    decided = sum(n for row in table.values() for label, n in row.items() if label != AMBIGUOUS)
    lo, hi = wilson_interval(hits, decided)
    return {"hits": hits, "decided": decided, "rate": hits / decided if decided else float("nan"), "wilson95": [lo, hi]}


def prior_predictive(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tier-independent properties of the sampled truth worlds (what the spike priors imply)."""
    relay = [r for r in records if r["truth_class"] == CLASS_RELAY]
    survival = np.asarray([r["truth_upper_branch_survival"] for r in relay], dtype=np.float64)
    expected = np.asarray([r["truth_diagnostics_train"]["expected_hazard_stalls"] for r in relay], dtype=np.float64)
    realized = np.asarray([r["truth_diagnostics_train"]["hazard_stalls"] for r in relay], dtype=np.float64)
    erased = sum(1 for r in relay if not r["truth_loop"])
    lo, hi = wilson_interval(erased, len(relay))
    preisach = [r for r in records if r["truth_class"] == CLASS_PREISACH]
    return {
        "relay_truths": len(relay),
        "relay_loop_erased_at_quasi_static_rate": {
            "count": erased,
            "fraction": erased / len(relay) if relay else 0.0,
            "wilson95": [lo, hi],
        },
        "relay_upper_branch_survival_quantiles": quantiles(survival, (0.05, 0.25, 0.5, 0.75, 0.95)),
        "relay_expected_hazard_stalls_train_quantiles": quantiles(expected, (0.05, 0.5, 0.95)),
        "relay_realized_hazard_stalls_train_quantiles": quantiles(realized, (0.05, 0.5, 0.95)),
        "preisach_partial_fraction_train_quantiles": quantiles(
            np.asarray([r["truth_diagnostics_train"]["partial_fraction"] for r in preisach], dtype=np.float64),
            (0.05, 0.5, 0.95),
        ),
        "record_duration_s_quantiles": quantiles(
            np.asarray([r["duration_train_s"] for r in records], dtype=np.float64), (0.05, 0.5, 0.95)
        ),
    }
