"""Run the model-class recovery spike and write ``validation/reports/spike_model_class_recovery.json``.

Usage (repository root)::

    uv run python spikes/identifiability/run_model_class_recovery.py --replicates 100 --workers 8

``--checkpoint`` appends finished replicates to a JSONL file and resumes from it, so an interrupted run can continue.
Every candidate class is scored with the same open-loop Gaussian profile likelihood and the same start budget
(orchestrator decision D8); T1_nobias is the paired T1 record without the OU gap bias.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from idspike.common import (
    REPORTS_DIR,
    git_head,
    host_info,
    load_replicates,
    source_manifest,
    utc_now,
    write_json_report,
    write_replicates_sidecar,
)
from idspike.excitation import L_NOMINAL, TIERS
from idspike.floor_models import CLASSES
from idspike.recovery import (
    CANDIDATE_SPECS,
    LAMBDA_SWITCH,
    LIKELIHOOD,
    LOOP_SURVIVAL_MIN,
    LOOP_WIDTH_MIN_MM,
    N_CANDIDATE_RELAYS,
    N_TRUTH_RELAYS,
    QUASI_STATIC_RATE,
    SEEDS_PER_OTHER_CLASS,
    FitSettings,
    Job,
    n_parameters,
    run_job,
)
from idspike.recovery_report import (
    HAZARD_UNEXPRESSED,
    NARROW_SPREAD_MM,
    OPTIMIZER_SHORTFALL_TOL,
    paired_tier_comparison,
    prior_predictive,
    summarize_tier,
)

REPORT_NAME = "spike_model_class_recovery.json"
SEED = 20260914


def _warm_up() -> None:
    """Import (and JIT-load) kernels once per worker process."""
    import idspike.floor_models  # noqa: F401


def compact_record(rec: dict[str, Any], tiers: list[str]) -> dict[str, Any]:
    """Selection-level summary of one replicate (used for appended sensitivity studies)."""
    out: dict[str, Any] = {"truth_class": rec["truth_class"], "replicate": rec["replicate"], "tiers": {}}
    for tier in tiers:
        tr = rec["tiers"][tier]
        out["tiers"][tier] = {
            "selected_bic": tr["selected_bic"],
            "selected_heldout": tr["selected_heldout"],
            "bic": {cls: fit["bic"] for cls, fit in tr["fits"].items()},
            "heldout_rmse": tr["heldout_rmse"],
            "relay_params": tr["fits"]["relay_lag_hazard"]["params"],
            "fit_loop": tr["fit_loop"],
            "optimizer_shortfall": tr["optimizer_shortfall"],
        }
    return out


def paired_block(records: list[dict[str, Any]], tiers: list[str]) -> dict[str, Any]:
    """Paired T1 vs T1_nobias comparison (same records, noise draws and optimizer streams; only the OU bias differs)."""
    if "T1" not in tiers or "T1_nobias" not in tiers:
        return {}
    return {
        "design": (
            "T1_nobias reuses the T1 white gap noise, load noise and per-class optimizer streams; only the OU gap bias "
            "(its own child stream) is removed. Exact two-sided McNemar test on the discordant pairs."
        ),
        "bic": paired_tier_comparison(records, "T1", "T1_nobias", "bic"),
        "heldout": paired_tier_comparison(records, "T1", "T1_nobias", "heldout"),
    }


def design_block(replicates: int, tiers: list[str], settings: FitSettings) -> dict[str, Any]:
    return {
        "question": (
            "Can the hybrid floor-state model class (docs/equations.md section 5) be recovered from load and gap "
            "records at T2-like and T1-like observation tiers?"
        ),
        "replicates_per_truth_class_per_tier": replicates,
        "seed": SEED,
        "truth_classes": {
            "gk_lag": {
                "model": "tau1 dX/dt + X = Phi((h - tau2 dh/dt - h_c)/sigma_w) (Gaussian-CDF static curve)",
                "priors": {
                    "h_c_mm": "U(14, 24)",
                    "sigma_w_mm": "logU(0.4, 2.0)",
                    "c1": "U(1, 8), tau1 = c1 L_f/U",
                    "c2": "U(0.5, 8), tau2 = c2 L_f/U",
                },
                "kb": ["hysteresis-01", "hysteresis-02", "hysteresis-03", "src-solvers-19"],
            },
            "relay_lag_hazard": {
                "model": (
                    "hard relay (stall below h_s, reattach above h_r = h_s + Delta), direction-dependent lag "
                    "tau_att >= tau_sep, in-band A->S hazard lambda0 = c0 kappa_env U/L_f; unknown in-band history "
                    "starts on the low branch"
                ),
                "priors": {
                    "h_s_mm": "U(12, 20)",
                    "delta_mm": "U(3, 8)",
                    "c_sep": "U(1, 4)",
                    "c_att": "U(c_sep, 8)",
                    "c0": "logU(1e-4, 0.1)",
                    "kappa_env": "logU(1, 100)",
                },
                "kb": ["hysteresis-05", "aero-03", "src-aero-10", "ADR-0004"],
            },
            "preisach_lag": {
                "model": (
                    f"{N_TRUTH_RELAYS} hard relays with thresholds h_s + spread z_i (z_i iid N(0,1)), widths "
                    "Delta U(0.85, 1.15), Dirichlet(8) weights, then direction-dependent lag"
                ),
                "priors": {"h_s_mm": "U(12, 20)", "delta_mm": "U(3, 8)", "spread_mm": "U(0.8, 3.0)"},
                "kb": ["hysteresis-13", "src-aero-04"],
            },
            "shared": {
                "floor_length_m": "U(0.5, 1.5) (docs/equations.md section 0)",
                "loss_fraction": "U(0.10, 0.40) (aero-20)",
                "load_map": "C = C_S(h) + X (C_A(h) - C_S(h)), C_A = C_A0 + C_A1 (h_ref - h), C_S = (1 - L) C_A",
                "c_a0_m2": "U(1.0, 1.4) (spike assumption; F2/F3 floor load not public, vehicle-17)",
                "c_a1_m2_per_m": "U(5, 25) (spike assumption)",
                "speed_mps": "U(45, 75), independent for training and held-out records",
                "truth_time_step_s": 5e-4,
                "lag_constants": "c in [1, 8] (docs/equations.md section 5)",
            },
        },
        "candidate_classes": {
            cls: {
                "parameters": {s.name: [s.lo, s.hi, "log" if s.log else "linear"] for s in CANDIDATE_SPECS[cls]},
                "k_bic": n_parameters(cls),
            }
            for cls in CLASSES
        }
        | {
            "notes": [
                "Branch map (b0, b1, d0, d1) profiled by least squares; noise sd profiled (k includes 4 + 1).",
                (
                    f"Likelihood '{LIKELIHOOD}' for every class: iid Gaussian residuals of the gap-driven (open-loop) "
                    "attachment trace through the profiled branch map. No class receives a closed-loop latent-state "
                    "correction from the observed load."
                ),
                "gk_lag candidate: logistic static curve (truth uses Gaussian CDF).",
                (
                    "relay_lag_hazard candidate: soft switching lambda_sw S((h_s - h)/w_s) with "
                    f"lambda_sw = {LAMBDA_SWITCH} 1/s and in-band hazard; scored by its mean-field expected "
                    "attachment E[X]. Diagnostic only (never used for selection): the closed-loop two-mode filter "
                    f"likelihood with up to {settings.diagnostic_em_iterations} EM iterations at the fitted optimum."
                ),
                f"preisach_lag candidate: {N_CANDIDATE_RELAYS} equal-weight mean-field soft relays at normal "
                "quantiles.",
                f"Convective times use the nominal floor length L_nom = {L_NOMINAL} m (c absorbs L_f/L_nom).",
            ]
        },
        "excitation_program": [
            "A: up/down sweeps 34 -> 6 -> 34 mm at ~3 mm/s and ~8 mm/s with 1 s holds",
            "B: 9 mm heave bursts at k = pi f L_nom/U in {0.02, 0.1, 0.3} and a 3 mm burst at k = 0.1 (minor loops)",
            "C: six kerb-like raised-cosine dips, depth 6-14 mm, 30-80 ms, on a 25-29 mm baseline",
            "D: holds at three in-band levels (15/20/25 mm +/- 1.5) approached from above and from below after a dip",
            "Truth gap includes smooth road roughness, sd 0.25 mm (low class A scale, track-17)",
            "Held-out record: independent realization of the same program at an independent speed",
        ],
        "tiers": {name: asdict(TIERS[name]) for name in tiers},
        "tier_notes": [
            "T2-like: 1 kHz, gap measured (sees roughness, white 0.1 mm), load noise 1 % of C_A0.",
            (
                "T1-like: 200 Hz, gap estimated without roughness plus OU bias 0.8 mm (2 s) and white 0.3 mm, "
                "load noise 3 %; gap error RMS below the G4 T1 ride-height limit of 1.5 mm."
            ),
            (
                "T1_nobias: paired sensitivity tier, the T1 record without the OU gap bias (same white gap noise, load "
                "noise and optimizer streams; the OU bias has its own child stream)."
            ),
            "Candidates are driven by the observed gap (T1: zero-phase 25 Hz low-pass); dh/dt by Savitzky-Golay.",
            "Force sampling at 1 kHz matches the quasi-static tunnel protocol of src-aero-10.",
        ],
        "fitting": asdict(settings)
        | {
            "procedure": (
                "Pass 1 for every class: Latin hypercube screen + distinct best starts, bounded Nelder-Mead in unit "
                "coordinates, polish restart, no cross seeds. Pass 2 for every class: restart from its own pass-1 "
                f"optimum plus {SEEDS_PER_OTHER_CLASS} data-derived seeds from each other class's pass-1 optimum, "
                f"topped up from a {settings.n_topup}-point Latin hypercube screen to the same number of distinct "
                "starts for every class. Each class has its own random stream keyed by (truth class, replicate, "
                "noise stream, candidate)."
            ),
            "seeds_per_other_class": SEEDS_PER_OTHER_CLASS,
        },
        "selection_rules": {
            "bic": "min 2 negll + k ln n on the training record",
            "heldout": "min open-loop (gap-driven) load RMSE on the held-out record",
            "consensus": "class chosen by both rules, otherwise ambiguous (abstain)",
        },
        "loop_existence_rule": {
            "gk_lag": "no static loop",
            "preisach_lag": f"loop if Delta >= {LOOP_WIDTH_MIN_MM} mm",
            "relay_lag_hazard": (
                f"loop if Delta >= {LOOP_WIDTH_MIN_MM} mm and upper-branch survival exp(-lambda0 Delta / r) >= "
                f"{LOOP_SURVIVAL_MIN} with r = {QUASI_STATIC_RATE * 1000:.1f} mm/s at the training speed"
            ),
        },
        "failure_mode_rules": {
            "optimizer_failure_true_class": (
                f"true-class negll worse than at the truth point by > {OPTIMIZER_SHORTFALL_TOL}"
            ),
            "hazard_unexpressed_relay_equals_narrow_preisach": f"expected hazard stalls < {HAZARD_UNEXPRESSED}",
            "narrow_spread_preisach_equals_relay": f"truth spread < {NARROW_SPREAD_MM} mm",
            "loop_erased_relay_mimics_memoryless_threshold": "GK truth selected as relay whose fitted loop is erased",
            "note": (
                "Tags are descriptive, not causal. The gap-bias effect is measured only by the paired T1 vs T1_nobias "
                "McNemar comparison (report 'paired_t1_vs_t1_nobias')."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--tiers", default="T2,T1,T1_nobias")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / REPORT_NAME)
    parser.add_argument(
        "--lambda-switch",
        type=float,
        default=None,
        help="soft-relay switching rate of the relay and Preisach candidates [1/s] (default 500)",
    )
    parser.add_argument(
        "--resummarize",
        action="store_true",
        help="recompute summaries of the existing report at --out from its stored replicates (no refits)",
    )
    parser.add_argument(
        "--append-sensitivity",
        default=None,
        help="name of a sensitivity study appended to the existing report at --out instead of overwriting it",
    )
    args = parser.parse_args()
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    settings = FitSettings() if args.lambda_switch is None else FitSettings(lambda_switch=args.lambda_switch)
    if args.resummarize:
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        stored = load_replicates(existing, args.out)
        if "replicates" in existing:
            # Migrate a schema-2 report still holding inline records to the out-of-repo sidecar (idspike.common).
            del existing["replicates"]
            existing["replicates_ref"] = write_replicates_sidecar(
                stored, REPORT_NAME.removesuffix(".json"), Path(__file__).name
            )
        existing["summary"] = {tier: summarize_tier(stored, tier) for tier in existing["summary"]}
        existing["paired_t1_vs_t1_nobias"] = paired_block(stored, list(existing["summary"]))
        existing["prior_predictive"] = prior_predictive(stored)
        existing["resummarized_utc"] = utc_now()
        existing["resummarize_source_manifest"] = source_manifest(Path(__file__))
        for study in existing.get("sensitivity", {}).values():
            study["prior_predictive_note"] = "same truth worlds as the main study (see top-level prior_predictive)"
        print(f"resummarized {write_json_report(existing, args.out)}", flush=True)
        return
    started = utc_now()
    t0 = time.perf_counter()

    done: dict[tuple[str, int], dict[str, Any]] = {}
    if args.checkpoint is not None and args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[(rec["truth_class"], rec["replicate"])] = rec
    jobs = [
        Job(cls, rep, tuple(tiers), SEED, settings)
        for rep in range(args.replicates)
        for cls in CLASSES
        if (cls, rep) not in done
    ]
    print(f"{len(done)} replicates resumed, {len(jobs)} to run with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_warm_up) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for fut in as_completed(futures):
            job = futures[fut]
            rec = fut.result()
            done[(job.truth_class, job.replicate)] = rec
            if args.checkpoint is not None:
                with args.checkpoint.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(rec, default=float) + "\n")
            sel = {t: rec["tiers"][t]["selected_bic"] for t in tiers}
            print(
                f"[{len(done)}/{args.replicates * len(CLASSES)}] {job.truth_class} rep {job.replicate}: "
                f"{rec['seconds']:.0f} s, BIC selection {sel}",
                flush=True,
            )
    records = sorted(done.values(), key=lambda r: (CLASSES.index(r["truth_class"]), r["replicate"]))
    first_20 = [r for r in records if r["replicate"] < 20]
    runtime = time.perf_counter() - t0
    if args.append_sensitivity:
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        existing.setdefault("sensitivity", {})[args.append_sensitivity] = {
            "started_utc": started,
            "finished_utc": utc_now(),
            "runtime_s": runtime,
            "workers": args.workers,
            "git_head": git_head(),
            "source_manifest": source_manifest(Path(__file__)),
            "tiers": tiers,
            "replicates_per_truth_class": args.replicates,
            "seed": SEED,
            "fitting": asdict(settings),
            "description": (
                "Same truth worlds, records, noise and optimizer streams as the main study and the same symmetric "
                "open-loop likelihood; only the soft-relay switching rate of the relay and Preisach candidates "
                f"changes to lambda_sw = {settings.lambda_switch} 1/s."
            ),
            "summary": {tier: summarize_tier(records, tier) for tier in tiers},
            "paired_t1_vs_t1_nobias": paired_block(records, tiers),
            "replicates_compact": [compact_record(rec, tiers) for rec in records],
        }
        path = write_json_report(existing, args.out)
        print(f"appended sensitivity '{args.append_sensitivity}' to {path} after {runtime:.0f} s", flush=True)
        return
    report = {
        "report": "spike_model_class_recovery",
        "schema_version": 2,
        "supersedes": (
            "schema 1 report (git HEAD 813fc1b7): relay scored by a closed-loop filter likelihood against open-loop GK "
            "and Preisach scores, asymmetric cross seeding, unpaired T1_nobias noise (review findings 13, 44, 45)"
        ),
        "milestone": "M1",
        "lane": "identifiability",
        "status": "complete" if len(records) == args.replicates * len(CLASSES) else "partial",
        "evidence": "synthetic truth worlds only; no real or team data; not a gate run",
        "started_utc": started,
        "finished_utc": utc_now(),
        "runtime_s": runtime,
        "runtime_note": "wall time of this invocation (resumed replicates excluded); machine shared with other agents",
        "workers": args.workers,
        "git_head": git_head(),
        "source_manifest": source_manifest(Path(__file__)),
        "host": host_info(),
        "gate_context": {
            "G6": (
                "model-class recovery >= 90 % on N = 100 replicate sets at T2 and T1 for in-set truth classes "
                "(docs/validation_gates.md); this spike uses the G6 sample size for in-set truths only (no "
                "out-of-set truths, no bridge sampling, open-loop likelihood) and is indicative only, not a gate run"
            )
        },
        "design": design_block(args.replicates, tiers, settings),
        "summary": {tier: summarize_tier(records, tier) for tier in tiers},
        "paired_t1_vs_t1_nobias": paired_block(records, tiers),
        "summary_first_20_replicates": {
            "note": (
                "Replicates 0-19 have the same truth worlds and gap programs as the superseded schema-1 report "
                "(N = 20); noise streams and scoring differ."
            ),
            "tiers": {tier: summarize_tier(first_20, tier) for tier in tiers},
            "paired_t1_vs_t1_nobias": paired_block(first_20, tiers),
        },
        "prior_predictive": prior_predictive(records),
        "replicates_ref": write_replicates_sidecar(records, REPORT_NAME.removesuffix(".json"), Path(__file__).name),
    }
    path = write_json_report(report, args.out)
    print(f"wrote {path} after {runtime:.0f} s", flush=True)


if __name__ == "__main__":
    main()
