import math

import pytest

from app.evaluation.metrics import Sample, aggregate, score_sample


def sample(ranked, relevant, clicked_ever):
    return Sample(ranked_job_ids=tuple(ranked), relevant_job_ids=frozenset(relevant),
                  all_clicked_job_ids=frozenset(clicked_ever))


def test_precision_divides_hits_by_k():
    score = score_sample(sample([10, 11, 12, 13, 14], {10, 12}, {10, 12}), k=5)
    assert score.precision == pytest.approx(0.4)
    assert score.recall == pytest.approx(1.0)


def test_recall_counts_every_click_of_the_candidate_not_only_the_list():
    score = score_sample(sample([1, 2, 3], {1}, {1, 7, 8, 9}), k=5)
    assert score.recall == pytest.approx(0.25)
    assert score.precision == pytest.approx(0.2)


def test_precision_of_a_short_list_still_divides_by_k():
    score = score_sample(sample([1, 2], {1, 2}, {1, 2}), k=5)
    assert score.precision == pytest.approx(0.4)


def test_ndcg_is_one_for_a_perfect_list():
    score = score_sample(sample([1, 2, 3], {1, 2, 3}, {1, 2, 3}), k=3)
    assert score.ndcg == pytest.approx(1.0)


def test_ndcg_is_lower_when_the_relevant_job_is_lower_in_the_list():
    top = score_sample(sample([1, 2], {1}, {1}), k=2)
    second = score_sample(sample([2, 1], {1}, {1}), k=2)
    assert top.ndcg == pytest.approx(1.0)
    assert second.ndcg == pytest.approx(1 / math.log2(3))


def test_ndcg_ideal_uses_the_smaller_of_k_and_the_clicks():
    # Two clicks in history, K = 5: the best possible list has both in its first two places.
    perfect = score_sample(sample([1, 2, 3, 4, 5], {1, 2}, {1, 2}), k=5)
    assert perfect.ndcg == pytest.approx(1.0)


def test_a_sample_needs_a_clicked_job():
    with pytest.raises(ValueError):
        score_sample(sample([1, 2], set(), set()), k=5)


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        score_sample(sample([1], {1}, {1}), k=0)


def test_aggregate_is_the_mean_with_the_sample_size():
    scores = [score_sample(sample([1, 2], {1}, {1}), k=2),
              score_sample(sample([2, 1], {1}, {1}), k=2)]
    agg = aggregate(scores)
    assert agg.sample_size == 2
    assert agg.precision == pytest.approx(0.5)
    assert agg.recall == pytest.approx(1.0)
    assert agg.ndcg == pytest.approx((1.0 + 1 / math.log2(3)) / 2)


def test_aggregate_without_samples_is_all_zero():
    agg = aggregate([])
    assert (agg.precision, agg.recall, agg.ndcg, agg.sample_size) == (0.0, 0.0, 0.0, 0)
