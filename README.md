# Parts Text Classification

[![CI](https://github.com/Saminda44/parts-text-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/Saminda44/parts-text-classification/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Part of Spare Parts AI](https://img.shields.io/badge/portfolio-Spare%20Parts%20AI-17314f)](https://github.com/Saminda44/spare-parts-ai)

What kind of part is "CVR, SIDE RH"? A planner needs to know, because the type decides
how a part is stocked:
- **service** parts follow the service schedule;
- **wear** parts follow fleet age;
- **crash** parts are sporadic;
- **cosmetic** parts are colour-specific;
- **engine** parts are rare and expensive.

Nobody labels thousands of parts by hand. This project starts from the keyword rules a
planner would write anyway, turns them into training labels with **weak supervision**,
trains a text classifier on those labels, and sends the parts it's unsure about to a
person.

Part of the [Spare Parts AI portfolio](https://github.com/Saminda44/spare-parts-ai). It
reads part descriptions from `gld_stock_position`
([data pipeline](https://github.com/Saminda44/spare-parts-ml-data-pipeline)) or the parts
list from
[catalogue-pdf-llm-extraction](https://github.com/Saminda44/catalogue-pdf-llm-extraction),
and writes `feat_part_type.csv`.

## Results (6,000 demo parts; scored on 300 hand-checked parts never used in training)

| Method | Coverage | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Keyword rules, majority vote | 90% | 85.7% | 0.898 |
| Keyword rules, label model | 93% | 88.3% | 0.915 |
| Classifier on weak labels, description only | 100% | 90.3% | 0.902 |
| **Classifier on weak labels, description + section** | **100%** | **91.0%** | **0.913** |

Accuracy counts parts a method gives no answer for as wrong, so gaps in coverage are not
hidden.

**Review queue.** Parts whose confidence is below a threshold go to a person. The
threshold was chosen on one half of the gold set and is reported on the other: **87% of
parts are accepted automatically at 95.0% accuracy, and 13% go to review.** Confidence is
reasonably calibrated: expected calibration error is 0.08.

| Type | Precision | Recall |
|---|---:|---:|
| Service | 1.00 | 0.89 |
| Wear | 0.88 | 0.91 |
| Crash | 0.85 | 0.89 |
| Cosmetic | 0.90 | 0.98 |
| Engine | 0.96 | 0.89 |

The remaining errors are the hard cases built into the data on purpose:
- a plain "COVER, SIDE LH" (crash damage) predicted cosmetic, because most side covers in
  the BODY section are colour parts;
- "PLATE, CLUTCH" (a pressure plate, an engine part) predicted wear, like the friction
  plates beside it;
- typos such as "CABLE, CUTCH".

## How it got there: three failures worth knowing about

The first runs were worse, and each fix is a standard lesson in weak supervision:

1. **The label model deleted a whole class.** The crash rule fires on 897 parts and never
   alongside any other rule, so its accuracy can't be checked against anything. The
   label model's estimation reasoned in a circle (lower accuracy → smaller class → lower
   accuracy) and drove the rule to 5% accuracy, so no part was ever labelled crash.
   **Fix:** a rule with fewer than 30 overlaps keeps a prior accuracy (0.75) instead of
   an estimate, and the output says "not identifiable". The other rules get a MAP
   estimate under a Beta(4, 2) prior, floored at 0.5 (better than chance).
2. **Service parts had no reliable rule.** Error analysis on the *tuning* half of the gold
   set (never the reported half) showed service parts clustered in the ENGINE OIL and
   INTAKE sections, which no rule used. **Fix:** one new rule, labelled as added after
   error analysis. Iterating on rules this way is the normal workflow; keeping the
   reported half untouched is what keeps it honest.
3. **A confidence cut-off removed every crash example from training.** Lone crash votes
   come out at about 57% confidence, just under a 60% cut-off. **Fix:** train on every
   weak label, weighted by its confidence.

The label model's learned rule accuracies are reported in `results/run.json`. It found
the planted bad rules without seeing a single label: "gasket is engine" (0.53, wrong for
drain-plug gaskets), "cover is cosmetic" (0.64) and "plate is wear" (0.76).

## Method

| Step | File | How |
|---|---|---|
| Rules | `weak.py` | 13 keyword and catalogue-section rules; each votes or abstains |
| Label model | `weak.label_model` | One-coin Dawid–Skene by EM: learns each rule's accuracy from agreement, with no labels; MAP priors; non-identifiable rules held at the prior |
| Classifier | `model.py` | TF-IDF word 1–2 grams + character 2–4 grams (tolerates abbreviations and typos) + section, logistic regression, trained on weak labels weighted by confidence |
| Evaluation | `model.py` | Coverage, accuracy, macro-F1, per-class precision and recall, confusion matrix, expected calibration error |
| Review queue | `model.review_threshold` | Lowest threshold giving 95% accuracy on auto-accepted parts, searched over confidence quantiles |

The demo parts list (`data.py`) is deliberately messy:
- nouns that change type with context (COVER, GASKET, PLATE);
- the section deciding the type;
- abbreviations (BRK, LVR, GSKT), dropped letters and colour codes.

## Real mode

```bash
python -m ptc.run --data D:/gold                       # classify every part in gld_stock_position
python -m ptc.run --data D:/gold --labels checked.csv  # + score against parts you checked by hand
python -m ptc.run --parts feat_part_catalogue.csv      # parts list from the catalogue project
```

This writes `real_results/feat_part_type.csv` with the type and confidence for every
part, **lowest confidence first**, so the review list is the top of the file. Real
descriptions will need their own rules. Start with the ones in `weak.py`, read the
low-confidence parts, and add rules for what they have in common. Checking even 200 parts
by hand (`--labels`) turns this into a measured result.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m ptc.run        # demo, a few seconds, writes results/
pytest                   # 9 tests
```

The tests check:
- rules vote and abstain correctly, and majority vote abstains on ties;
- the label model downweights a rule that disagrees with the rest;
- an isolated rule keeps its class instead of collapsing;
- abstentions count as wrong;
- the classifier beats the rules on held-out parts;
- the review threshold rejects wrong low-confidence predictions;
- real mode lists the lowest-confidence parts first;
- unseen sections are handled.

## Next steps

- Compare sentence embeddings with the TF-IDF features on the same gold set.
- Add the fleet-age signal from
  [vehicle-parc-forecasting](https://github.com/Saminda44/vehicle-parc-forecasting): a
  part whose demand follows fleet age is evidence for wear.
- Active learning: send to review the parts that would most improve the model, not just
  the least confident.
