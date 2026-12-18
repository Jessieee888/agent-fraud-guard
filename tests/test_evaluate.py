"""Tests for training/evaluate.py (step 3.4). Small hand-made label/score lists only."""

import numpy as np
import pytest

from training.evaluate import at_flag_rates, band_table, evaluate, recall_at_precision


def test_perfect_score_gives_pr_auc_1():
    y = [0, 0, 0, 1, 1]
    s = [0.1, 0.2, 0.3, 0.8, 0.9]
    assert evaluate(y, s)["pr_auc"] == pytest.approx(1.0)


def test_constant_score_gives_base_rate():
    # every row ties, so the model says nothing: PR-AUC = fraud rate
    y = [0, 0, 0, 1]
    result = evaluate(y, [0.5] * 4)
    assert result["pr_auc"] == pytest.approx(0.25)
    assert result["base_rate"] == pytest.approx(0.25)
    assert result["lift"] == pytest.approx(1.0)


def test_recall_at_precision_hand_example():
    # sorted by score: F, L, F, L, F
    # top 1 -> precision 1/1, recall 1/3; top 3 -> 2/3, 2/3; top 5 -> 3/5, 3/3
    y = [1, 0, 1, 0, 1]
    s = [0.9, 0.8, 0.7, 0.6, 0.5]
    assert recall_at_precision(y, s, 0.5) == pytest.approx(1.0)
    assert recall_at_precision(y, s, 0.65) == pytest.approx(2 / 3)
    assert recall_at_precision(y, s, 0.9) == pytest.approx(1 / 3)


def test_recall_at_precision_never_reached_is_zero():
    # the only fraud row has the lowest score: precision never reaches 0.5
    y = [0, 0, 0, 1]
    s = [0.9, 0.8, 0.7, 0.1]
    assert recall_at_precision(y, s, 0.5) == 0.0


def test_bands_cover_all_rows_and_fraud():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.05).astype(int)
    y[0] = 1
    s = rng.random(1000)
    bands = band_table(y, s)
    assert list(bands.index) == ["top 1%", "1-3.5%", "3.5-10%", "rest"]
    assert list(bands["rows"]) == [10, 25, 65, 900]
    assert bands["rows"].sum() == 1000
    assert bands["fraud"].sum() == y.sum()
    assert bands["share_of_fraud"].sum() == pytest.approx(1.0)


def test_bands_put_highest_scores_on_top():
    y = np.zeros(200, dtype=int)
    y[:2] = 1                       # 2 fraud rows with the 2 highest scores
    s = np.linspace(1.0, 0.0, 200)
    bands = band_table(y, s)
    assert bands.loc["top 1%", "fraud"] == 2
    assert bands.loc["top 1%", "precision"] == pytest.approx(1.0)


def test_pr_auc_clean_uses_only_clean_rows():
    # clean rows are ranked perfectly; the one non-clean fraud row scores lowest
    y = [0, 0, 1, 1, 1]
    s = [0.1, 0.2, 0.8, 0.9, 0.05]
    clean = [True, True, True, True, False]
    result = evaluate(y, s, clean_id=clean)
    assert result["pr_auc_clean"] == pytest.approx(1.0)
    assert result["base_rate_clean"] == pytest.approx(0.5)
    assert result["pr_auc"] < 1.0


def test_pr_auc_clean_is_nan_without_clean_id():
    assert np.isnan(evaluate([0, 1], [0.1, 0.9])["pr_auc_clean"])


def test_no_fraud_raises():
    with pytest.raises(ValueError, match="no fraud"):
        evaluate([0, 0, 0], [0.1, 0.2, 0.3])


def test_missing_score_raises():
    with pytest.raises(ValueError, match="missing"):
        evaluate([0, 1], [0.1, np.nan])


def test_bad_labels_raise():
    with pytest.raises(ValueError, match="only 0 and 1"):
        evaluate([0, 2], [0.1, 0.9])


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        evaluate([0, 1, 1], [0.1, 0.9])


def test_at_flag_rates_hand_example():
    # 10 rows, 3 fraud; sorted by score: F, L, F, L, L, F, L, L, L, L
    y = [1, 0, 1, 0, 0, 1, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    table = at_flag_rates(y, s, rates=(0.1, 0.3, 1.0))
    assert list(table["flagged"]) == [1, 3, 10]
    assert list(table["fraud"]) == [1, 2, 3]
    assert table["precision"].tolist() == pytest.approx([1.0, 2 / 3, 0.3])
    assert table["recall"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert table["min_score"].tolist() == pytest.approx([0.9, 0.7, 0.05])


def test_at_flag_rates_counts_everything_above_the_cut():
    # top 3.5% includes the top 1% (cumulative), unlike the band table
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < 0.05).astype(int)
    y[0] = 1
    s = rng.random(2000)
    table = at_flag_rates(y, s)
    bands = band_table(y, s)
    assert list(table.index) == ["1%", "3.5%", "10%"]
    assert list(table["flagged"]) == [20, 70, 200]
    assert table.loc["3.5%", "fraud"] == bands.loc["top 1%", "fraud"] + bands.loc["1-3.5%", "fraud"]
    assert table["recall"].is_monotonic_increasing


def test_at_flag_rates_bad_rate_raises():
    with pytest.raises(ValueError, match="rate"):
        at_flag_rates([0, 1], [0.1, 0.9], rates=(0.0,))
