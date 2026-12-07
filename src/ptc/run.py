"""From keyword rules to a learned part-type classifier, measured on a hand-checked set.

    python -m ptc.run                                   # demo parts list
    python -m ptc.run --data D:/gold                    # real gld_stock_position descriptions
    python -m ptc.run --data D:/gold --labels my.csv    # + your hand-checked labels to score
    python -m ptc.run --parts feat_part_catalogue.csv   # parts from the catalogue project

Demo protocol: 6,000 parts. 600 form the hand-checked gold set, split in two: one half
chooses the review threshold, the other half reports results. No method ever trains on
gold labels; the classifier learns only from the label model's weak labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ptc import weak
from ptc.data import TYPES, generate
from ptc.model import PartTypeModel, expected_calibration_error, per_class, review_threshold, scores

MIN_CONFIDENCE = 0.0  # every weak label is used, weighted by its confidence (a hard cut-off
# at 0.6 silently removed every crash part from training on an earlier run)


def train_on_weak(df: pd.DataFrame, use_section: bool = True) -> tuple[PartTypeModel, dict]:
    votes = weak.apply(df)
    post, acc = weak.label_model(votes)
    conf = np.nan_to_num(post).max(axis=1)
    use = (conf > 0) & (conf >= MIN_CONFIDENCE)  # parts with no rule vote have no label
    model = PartTypeModel(use_section=use_section).fit(
        df[use], post[use].argmax(axis=1), weights=conf[use]
    )
    info = {
        "rule_coverage": round(float((votes != weak.ABSTAIN).any(axis=1).mean()), 3),
        "weak_labels_used": int(use.sum()),
        "learned_rule_accuracy": {
            name: (round(float(a), 3) if not np.isnan(a) else "not identifiable (prior 0.75)")
            for name, a in zip(weak.LFS, acc, strict=True)
        },
    }
    return model, info


def main(argv: list[str] | None = None) -> pd.DataFrame | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--labels", type=Path, help="CSV with Material,type for hand-checked parts")
    parser.add_argument(
        "--parts", type=Path, help="feat_part_catalogue.csv from the catalogue project"
    )
    args = parser.parse_args(argv)
    if args.data or args.parts:
        return run_real(args.data, args.labels, args.parts)

    out = Path("results")
    out.mkdir(exist_ok=True)
    df = generate()
    rng = np.random.default_rng(0)
    gold_idx = rng.choice(len(df), 600, replace=False)
    gold_mask = np.zeros(len(df), bool)
    gold_mask[gold_idx] = True
    train, gold = df[~gold_mask].reset_index(drop=True), df[gold_mask].reset_index(drop=True)
    tune, report = gold.iloc[:300], gold.iloc[300:]
    truth = report["true_type"].map(weak.T).to_numpy()

    votes = weak.apply(report)
    lm_post, _ = weak.label_model(weak.apply(pd.concat([train, report])))
    lm_report = lm_post[len(train) :]
    model, info = train_on_weak(train)
    model_nosec, _ = train_on_weak(train, use_section=False)
    proba = model.predict_proba(report)

    rows = [
        {"method": "Rules, majority vote", **scores(truth, weak.majority(votes))},
        {
            "method": "Rules, label model",
            **scores(
                truth,
                np.where(
                    np.isnan(lm_report).any(axis=1), -1, np.nan_to_num(lm_report).argmax(axis=1)
                ),
            ),
        },
        {
            "method": "Classifier, description only",
            **scores(truth, model_nosec.predict_proba(report).argmax(axis=1)),
        },
        {"method": "Classifier, description + section", **scores(truth, proba.argmax(axis=1))},
    ]
    table = pd.DataFrame(rows)

    # Review queue: threshold chosen on the tuning half, reported on the other half.
    th = review_threshold(model.predict_proba(tune), tune["true_type"].map(weak.T).to_numpy())
    auto = proba.max(axis=1) >= th
    queue = {
        "threshold": th,
        "auto_accepted_share": round(float(auto.mean()), 3),
        "auto_accepted_accuracy": round(
            float((proba.argmax(axis=1)[auto] == truth[auto]).mean()), 3
        ),
        "sent_to_review_share": round(float((~auto).mean()), 3),
        "accuracy_if_all_auto": round(float((proba.argmax(axis=1) == truth).mean()), 3),
    }
    cls = per_class(truth, proba.argmax(axis=1))
    confusion = pd.crosstab(
        pd.Series([TYPES[i] for i in truth], name="true"),
        pd.Series([TYPES[i] for i in proba.argmax(axis=1)], name="predicted"),
    )
    misses = report.assign(
        predicted=[TYPES[i] for i in proba.argmax(axis=1)], confidence=proba.max(axis=1).round(2)
    )
    misses = misses[misses["predicted"] != misses["true_type"]]

    table.to_csv(out / "comparison.csv", index=False)
    cls.to_csv(out / "per_class.csv", index=False)
    confusion.to_csv(out / "confusion.csv")
    misses.to_csv(out / "errors.csv", index=False)
    all_proba = model.predict_proba(df)
    pd.DataFrame(
        {
            "Material": df["Material"],
            "part_type": [TYPES[i] for i in all_proba.argmax(axis=1)],
            "confidence": all_proba.max(axis=1).round(3),
            "needs_review": all_proba.max(axis=1) < th,
        }
    ).to_csv(out / "feat_part_type.csv", index=False)
    meta = {
        **info,
        "review_queue": queue,
        "calibration_ece": expected_calibration_error(proba, truth),
        "gold_parts_reported": len(report),
        "training_parts": len(train),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(
        table.to_string(index=False),
        "\n",
        cls.to_string(index=False),
        "\n",
        confusion,
        "\n",
        json.dumps(meta, indent=1),
    )
    return table


def run_real(folder: Path | None, labels: Path | None, parts_file: Path | None = None) -> None:
    if parts_file is not None:
        df = pd.read_csv(parts_file).rename(columns={"section": "Material_Group"})
    else:
        for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
            p = folder / f"gld_stock_position{ext}"
            if p.exists():
                df = reader(p)
                break
        else:
            raise FileNotFoundError(f"no gld_stock_position file in {folder}")
    df = df.rename(columns={"Material_Description": "Material_description"})
    df["Material_description"] = df["Material_description"].astype(str).str.upper().str.strip()
    df["section"] = df["Material_Group"].astype(str).str.upper() if "Material_Group" in df else ""
    df = df.drop_duplicates("Material").reset_index(drop=True)
    model, info = train_on_weak(df)
    proba = model.predict_proba(df)
    out = Path("real_results")
    out.mkdir(exist_ok=True)
    result = pd.DataFrame(
        {
            "Material": df["Material"],
            "description": df["Material_description"],
            "part_type": [TYPES[i] for i in proba.argmax(axis=1)],
            "confidence": proba.max(axis=1).round(3),
        }
    )
    result.sort_values("confidence").to_csv(out / "feat_part_type.csv", index=False)
    print(
        {**info, "parts": len(df)},
        "\nLowest-confidence parts are listed first in",
        out / "feat_part_type.csv",
    )
    if labels is not None:
        lab = pd.read_csv(labels).merge(result, on="Material")
        t = lab["type"].map(weak.T).to_numpy()
        p = lab["part_type"].map(weak.T).to_numpy()
        print("Against your labels:", scores(t, p))


if __name__ == "__main__":
    main()
