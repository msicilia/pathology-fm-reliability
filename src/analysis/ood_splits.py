"""
ood_splits.py
=============
Mahalanobis out-of-distribution detection and the novelty gate over the splits of
config.SPLIT_SEEDS.

The OOD sweep and the gate use the split stored in the .npz, because the blurred
patches are embedded for its test split only. The far, near and artefact tiers and
the novelty gate need no new embeddings, so this stage repeats them on the pooled
embeddings for every seed of config.SPLIT_SEEDS (`splits.resplit`):

    far        OOD = test split of the donor task config.FAR_OOD[task], drawn
               with the same seed
    near       one class held out (tasks with three or more classes)
    artefact   the classes of config.ARTEFACT_CLASSES held out jointly (NCT-CRC-HE)

The Mahalanobis scorer is fitted on the training split, or on the training split
without the held-out classes. The novelty gate is set as in gate_operating_point.py:
the training split is divided into a fit and a validation part (seed
gate_operating_point.VALIDATION_SEED), the scorer is fitted on the fit part and
tau_ood is the 95th percentile of the validation scores.

Outputs:
    <out-dir>/ood_splits.csv    model, task, seed, tier, condition, auroc
    <out-dir>/gate_splits.csv   model, task, seed, quantity, value
    <out-dir>/ood_splits.md     per-encoder means and standard deviations over the seeds

Run from the repository root:
    uv run python src/analysis/ood_splits.py
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.analysis.gate_operating_point import ARTEFACT_ROW, ID_REJECT, VALIDATION_SEED
from src.lib import config
from src.lib.conditions import ARTEFACT, held_out_conditions, hold_out
from src.lib.scoring import MahalanobisScorer, auroc
from src.lib.splits import joint_strata, resplit, split_indices
from src.lib.tables import fmt, md_table, write_csv, write_lines

OOD_FIELDS = ("model", "task", "seed", "tier", "condition", "auroc")
GATE_FIELDS = ("model", "task", "seed", "quantity", "value")
# summary column -> (source, key): tier group of the AUROC table, or gate quantity
COLUMNS = {
    "far-OOD": ("ood", "far"),
    "near-OOD categorical": ("ood", "near_categorical"),
    "near-OOD grading": ("ood", "near_grading"),
    "artefact": ("ood", ARTEFACT),
    "ID rej.": ("gate", "reject_id"),
    "far rej.": ("gate", "reject_far"),
    "artefact rej.": ("gate", f"reject_{ARTEFACT}"),
}


def detection_auroc(split: dict, Z_ood) -> float:
    """AUROC of the Mahalanobis scorer fitted on the training split, test split as ID."""
    det = MahalanobisScorer().fit(split["Z_train"], split["y_train"])
    return auroc(det.score(split["Z_test"]), det.score(Z_ood))


def novelty_gate(split: dict, ood: dict) -> list[tuple[str, float]]:
    """Rejection rates of the novelty gate on the test split and on the sets in `ood`."""
    y, groups = split["y_train"], split["groups_train"]
    fit, val = split_indices(y, groups, joint_strata(y, split["sites_train"]),
                             seed=VALIDATION_SEED)
    det = MahalanobisScorer().fit(split["Z_train"][fit], y[fit])
    tau = float(np.quantile(det.score(split["Z_train"][val]), 1.0 - ID_REJECT))
    out = [("reject_id", (det.score(split["Z_test"]) > tau).mean())]
    out += [(f"reject_{name}", (det.score(Z) > tau).mean()) for name, Z in ood.items()]
    return [(q, float(v)) for q, v in out]


def run_job(model: str, task: str, seed: int, emb_dir: str):
    """All conditions of one (model, task, seed): (AUROC rows, gate rows)."""
    split = resplit(config.load(model, task, emb_dir), seed)
    Z_far = resplit(config.load(model, config.FAR_OOD[task], emb_dir), seed)["Z_test"]
    key = dict(model=model, task=task, seed=seed)
    ood = [dict(key, tier="far", condition=f"far_{config.FAR_OOD[task]}",
                auroc=detection_auroc(split, Z_far))]
    gate = [dict(key, quantity=q, value=v) for q, v in novelty_gate(split, {"far": Z_far})]
    for tier, condition, held_out in held_out_conditions(task, split["classes"]):
        reduced, Z_out = hold_out(split, held_out)
        ood.append(dict(key, tier=tier, condition=condition,
                        auroc=detection_auroc(reduced, Z_out)))
        if tier == ARTEFACT:
            gate += [dict(key, task=ARTEFACT_ROW, quantity=q, value=v)
                     for q, v in novelty_gate(reduced, {ARTEFACT: Z_out})]
    return ood, gate


def per_seed(ood: pd.DataFrame, gate: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per (model, seed): the mean AUROC of each tier group and the mean of each gate
    quantity over tasks (the artefact quantity has one task)."""
    ood = ood.assign(group=ood["tier"])
    near = ood["tier"] == "near"
    grading = ood["task"].isin(config.ORDINAL)
    ood.loc[near & grading, "group"] = "near_grading"
    ood.loc[near & ~grading, "group"] = "near_categorical"
    # ID and far rejection are averaged over the tasks, without the artefact setting
    gate = gate[(gate["task"] != ARTEFACT_ROW) | (gate["quantity"] == f"reject_{ARTEFACT}")]
    return {"ood": ood.groupby(["model", "seed", "group"])["auroc"].mean().unstack(),
            "gate": gate.groupby(["model", "seed", "quantity"])["value"].mean().unstack()}


def summary(models, ood: pd.DataFrame, gate: pd.DataFrame) -> list[str]:
    """Lines of ood_splits.md."""
    seeds = per_seed(ood, gate)
    L = ["# Mahalanobis OOD detection and the novelty gate over five splits", "",
         f"Seeds {', '.join(str(s) for s in config.SPLIT_SEEDS)} of the pooled embeddings. "
         "Cells: mean over the seeds of the per-seed value, with the sample standard deviation "
         "over the seeds in parentheses. AUROC columns: mean Mahalanobis AUROC over the "
         "conditions of the tier. Rejection columns: share of patches rejected by the novelty "
         f"gate (tau_ood at the {100 * (1 - ID_REJECT):.0f}th percentile of the validation "
         "scores), mean over the tasks; ID rej.: in-distribution test patches; far rej.: test "
         "patches of the far donor task; artefact rej.: NCT-CRC-HE artefact patches.", ""]
    rows = []
    for m in models:
        cells = [config.display(m)]
        for source, key in COLUMNS.values():
            v = seeds[source].loc[m, key]
            cells.append(f"{fmt(v.mean())} ({fmt(v.std(ddof=1))})")
        rows.append(cells)
    return L + md_table(["Encoder", *COLUMNS], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--out-dir", default=config.RES_DIR)
    ap.add_argument("--models", nargs="+", default=None, choices=list(config.ENCODERS))
    ap.add_argument("--jobs", type=int, default=-1, help="parallel (model, task, seed) jobs")
    args = ap.parse_args()
    models = args.models or config.list_models(args.emb_dir)
    models = [m for m in config.ENCODERS if m in models]
    tasks = [t for t in config.TASKS if t in config.FAR_OOD]

    jobs = [(m, t, s) for m in models for t in tasks for s in config.SPLIT_SEEDS]
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_job)(m, t, s, args.emb_dir) for m, t, s in jobs)
    ood = [row for rows, _ in results for row in rows]
    gate = [row for _, rows in results for row in rows]

    write_csv(os.path.join(args.out_dir, "ood_splits.csv"), OOD_FIELDS, ood)
    write_csv(os.path.join(args.out_dir, "gate_splits.csv"), GATE_FIELDS, gate)
    lines = summary(models, pd.DataFrame(ood), pd.DataFrame(gate))
    write_lines(os.path.join(args.out_dir, "ood_splits.md"), lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
