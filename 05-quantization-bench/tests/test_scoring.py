from types import SimpleNamespace

import pytest

from bench_quant import prompt_nll
from report import write_outputs


def test_score_observed_tokens_not_top_predictions():
    scores = [{0: SimpleNamespace(logprob=-0.1), 1: SimpleNamespace(logprob=-3.0)},
              {2: SimpleNamespace(logprob=-0.5)}]
    assert prompt_nll([0, 1, 2], [None, *scores]) == 3.5


@pytest.mark.parametrize("scores", [None, [None], [None, None], [None, {2: SimpleNamespace(logprob=-1)}]])
def test_incomplete_scores_invalidate_window(scores):
    with pytest.raises(ValueError):
        prompt_nll([0, 1], scores)


@pytest.mark.parametrize("value", [float("nan"), -float("inf"), 0.1])
def test_impossible_logprob_invalidates_window(value):
    with pytest.raises(ValueError):
        prompt_nll([0, 1], [None, {1: SimpleNamespace(logprob=value)}])


def test_invalid_run_preserves_previous_report(tmp_path):
    stem = tmp_path / "results"
    write_outputs([{"perplexity": 8.0}], stem)
    previous = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError):
        write_outputs([{"perplexity": float("nan")}], stem)
    for path, data in previous.items():
        assert path.read_bytes() == data
