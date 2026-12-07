import numpy as np
import pandas as pd

from ptc import weak
from ptc.data import TYPES, generate
from ptc.model import PartTypeModel, expected_calibration_error, review_threshold, scores
from ptc.run import run_real, train_on_weak

T = weak.T


def one(desc, section="BODY"):
    return pd.DataFrame({"Material_description": [desc], "section": [section]})


def test_rules_vote_or_abstain():
    v = weak.apply(one("LEVER, BRAKE", "HANDLEBAR"))[0]
    names = list(weak.LFS)
    assert v[names.index("crash words")] == T["crash"]
    assert v[names.index("engine words")] == weak.ABSTAIN
    v = weak.apply(one("COVER, SIDE LH (RED)"))[0]
    assert v[names.index("colour code")] == T["cosmetic"]


def test_majority_vote_abstains_on_ties_and_silence():
    votes = np.array([[0, 1, -1], [2, 2, 1], [-1, -1, -1]])
    assert weak.majority(votes).tolist() == [-1, 2, -1]


def test_label_model_downweights_a_rule_that_disagrees_with_the_rest():
    # Rules 0 and 1 agree on the truth; rule 2 is right only half the time.
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 5, 3000)
    noisy = np.where(rng.random(3000) < 0.5, truth, (truth + 1) % 5)
    votes = np.stack([truth, truth, noisy], axis=1)
    _, acc = weak.label_model(votes)
    assert acc[0] > 0.95 and acc[1] > 0.95
    assert acc[2] < 0.7


def test_isolated_rule_keeps_the_prior_instead_of_collapsing():
    # Rule 2 never fires alongside another rule: its accuracy is not identifiable.
    votes = np.full((600, 3), -1)
    votes[:300, 0] = 0
    votes[:300, 1] = 0
    votes[300:, 2] = 3
    post, acc = weak.label_model(votes)
    assert np.isnan(acc[2])
    assert (np.nan_to_num(post[300:]).argmax(axis=1) == 3).all()  # class 3 survives


def test_scores_count_abstentions_as_wrong():
    s = scores(np.array([0, 1, 2, 3]), np.array([0, 1, -1, -1]))
    assert s["coverage"] == 0.5 and s["accuracy"] == 0.5


def test_classifier_beats_rules_on_held_out_parts():
    df = generate(3000, seed=1)
    train, test = df.iloc[:2500], df.iloc[2500:].reset_index(drop=True)
    model, info = train_on_weak(train)
    truth = test["true_type"].map(T).to_numpy()
    clf = scores(truth, model.predict_proba(test).argmax(axis=1))
    rules = scores(truth, weak.majority(weak.apply(test)))
    assert clf["coverage"] == 1.0
    assert clf["accuracy"] > rules["accuracy"]
    assert info["weak_labels_used"] < len(train)  # parts no rule fires on are not used


def test_review_threshold_and_calibration():
    proba = np.array([[0.95, 0.05], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]] * 10)
    truth = np.array([0, 0, 1, 0] * 10)
    th = review_threshold(np.pad(proba, ((0, 0), (0, 3))), truth, target=0.95)
    assert 0.6 < th <= 0.9  # accepts the 0.9 and 0.95 rows, rejects the wrong 0.6 ones
    assert 0 <= expected_calibration_error(np.pad(proba, ((0, 0), (0, 3))), truth) <= 1


def test_real_mode_reads_stock_position(tmp_path, monkeypatch):
    df = generate(800, seed=2).rename(columns={"section": "Material_Group"})
    df.drop(columns="true_type").to_csv(tmp_path / "gld_stock_position.csv", index=False)
    monkeypatch.chdir(tmp_path)
    run_real(tmp_path, None)
    out = pd.read_csv(tmp_path / "real_results" / "feat_part_type.csv")
    assert set(out["part_type"]) <= set(TYPES)
    assert out["confidence"].is_monotonic_increasing  # lowest confidence first, for review


def test_model_handles_unseen_sections():
    df = generate(500, seed=3)
    labels = df["true_type"].map(T).to_numpy()
    model = PartTypeModel().fit(df, labels)
    p = model.predict_proba(one("PAD, BRAKE", "A SECTION NEVER SEEN"))
    assert TYPES[p.argmax()] == "wear"
