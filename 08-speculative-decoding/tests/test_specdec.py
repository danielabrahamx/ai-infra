import pytest
import torch

from check_distribution import (
    DOCS_PATH,
    PROMPT,
    TARGET,
    TRIALS,
    VOCAB,
    chi_squared_test,
    compute_results,
    context_distances,
    exact_joint,
    make_model,
    render_docs,
    sampled_counts,
    softer_draft,
    total_variation,
)
from specdec import (
    ModelDraft,
    NgramDraft,
    baseline_generate,
    hf_logits_fn,
    probs_row,
    speculative_generate,
)

DRAFT = make_model(1, noise=1.0)


@pytest.fixture(scope="module")
def distribution_results():
    return compute_results()


def test_control_changes_the_distribution_for_every_history():
    distances = context_distances()
    assert len(distances) == VOCAB ** 2
    assert all(0 < distance <= 1 for distance in distances)
    assert distances[2 * VOCAB + 3] == pytest.approx(total_variation(
        exact_joint(TARGET), exact_joint(softer_draft)))


def test_chi_squared_pools_low_expected_cells():
    expected = exact_joint(TARGET) * TRIALS
    exact_fit = chi_squared_test(expected, expected)
    assert exact_fit["pooled_cells"] == int((expected < 5.0).sum())
    assert exact_fit["bins"] == VOCAB ** 2 - exact_fit["pooled_cells"] + 1
    assert exact_fit["df"] == exact_fit["bins"] - 1
    assert exact_fit["statistic"] == pytest.approx(0.0)
    assert exact_fit["p_value"] == pytest.approx(1.0)


@pytest.mark.parametrize("name,draft", [
    ("noisy draft", ModelDraft(DRAFT, 1.0)),
    ("verified draft", ModelDraft(softer_draft, 1.0)),
    ("verified n-gram", NgramDraft(VOCAB)),
])
def test_distribution_matches_target(name, draft, distribution_results):
    by_name = {row["name"]: row for row in distribution_results["samplers"]}
    if name in by_name:
        gof = by_name[name]
    else:
        def generate(generator):
            return speculative_generate(TARGET, draft, PROMPT, 3, k=2, temperature=1.0, gen=generator)[0]
        counts = sampled_counts(generate)
        gof = chi_squared_test(counts, exact_joint(TARGET) * TRIALS)

    assert gof["p_value"] > 0.01


def test_greedy_match_does_not_imply_distribution_match(distribution_results):
    assert torch.equal(baseline_generate(TARGET, PROMPT, 30),
                       baseline_generate(softer_draft, PROMPT, 30))
    reference = exact_joint(TARGET)
    assert total_variation(reference, exact_joint(softer_draft)) > 0.0
    by_name = {row["name"]: row for row in distribution_results["samplers"]}
    assert by_name["draft only"]["p_value"] < 1e-6


def test_docs_html_in_sync(distribution_results):
    current = DOCS_PATH.read_text(encoding="utf-8")
    expected = render_docs(current, distribution_results)
    assert current == expected, (
        "docs/index.html is out of sync with check_distribution.py. "
        "Run: python 08-speculative-decoding/check_distribution.py --write-docs"
    )


def test_zero_draft_probability_rejected_when_target_zero():
    class ZeroProbDraft:
        def propose(self, ids, k, gen):
            if k <= 0:
                return [], []
            q = torch.tensor([1.0, 0.0, 0.0])
            return [2], [q]  # q[2] == 0.0

    def target_fn(ids):
        logits = torch.full((len(ids), 3), -100.0)
        logits[:, 0] = 10.0  # greedy p = [1.0, 0.0, 0.0], so p[2] == 0.0
        return logits

    out, st = speculative_generate(target_fn, ZeroProbDraft(), torch.tensor([0]), max_new=2, k=1, temperature=0.0)
    assert st.accepted == 0
    assert out.tolist() == [0, 0, 0]


def test_zero_draft_probability_accepted_when_target_positive():
    class ZeroProbDraft:
        def propose(self, ids, k, gen):
            if k <= 0:
                return [], []
            q = torch.tensor([1.0, 0.0, 0.0])
            return [1], [q]  # q[1] == 0.0

    def target_fn(ids):
        logits = torch.full((len(ids), 3), -100.0)
        logits[:, 1] = 10.0  # greedy p = [0.0, 1.0, 0.0], so p[1] == 1.0 > 0
        return logits

    out, st = speculative_generate(target_fn, ZeroProbDraft(), torch.tensor([0]), max_new=2, k=1, temperature=0.0)
    assert st.accepted == 1
    assert out.tolist() == [0, 1, 1]


def test_residual_normalisation_falls_back_when_p_equals_q(monkeypatch):
    def target_fn(ids):
        return torch.tensor([[0.5, 1.5, -0.5]]).repeat(len(ids), 1)

    class IdenticalDraft:
        def propose(self, ids, k, gen):
            if k <= 0:
                return [], []
            q = probs_row(target_fn(ids)[-1], temperature=1.0)
            return [1], [q]

    # Force rejection even though p == q so clamp(p - q, min=0).sum() == 0.
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.tensor(1.0))
    out, st = speculative_generate(
        target_fn, IdenticalDraft(), torch.tensor([0]), max_new=2, k=1, temperature=1.0
    )
    assert st.accepted == 0
    assert len(out) == 3
    assert all(0 <= token < 3 for token in out.tolist())


@pytest.mark.parametrize("k", [1, 3, 5])
def test_greedy_equals_target_toy(k):
    for dr in (ModelDraft(DRAFT, 0.0), NgramDraft(VOCAB)):
        spec, _ = speculative_generate(TARGET, dr, PROMPT, 30, k=k, temperature=0.0)
        base = baseline_generate(TARGET, PROMPT, 30, 0.0)
        assert torch.equal(spec, base)


def test_stats_consistent():
    _, st = speculative_generate(TARGET, ModelDraft(DRAFT, 1.0), PROMPT, 40, k=4, temperature=1.0)
    assert 0 <= st.accepted <= st.proposed
    assert st.new_tokens == 40
    assert st.target_calls < 40  # fewer target passes than tokens


def test_perfect_draft_accepts_everything():
    _, st = speculative_generate(TARGET, ModelDraft(TARGET, 1.0), PROMPT, 40, k=4, temperature=1.0)
    assert st.acceptance_rate == 1.0


@pytest.mark.parametrize("budget", [1, 2, 5, 6, 7])
def test_perfect_draft_counts_only_returned_tokens(budget):
    output, stats = speculative_generate(TARGET, ModelDraft(TARGET, 0.0), PROMPT, budget, k=4)
    assert torch.equal(output, baseline_generate(TARGET, PROMPT, budget))
    assert stats.accepted == stats.proposed
    assert stats.accepted + stats.target_calls == stats.new_tokens == budget


def test_ngram_finds_repeat():
    ids = torch.tensor([5, 1, 2, 3, 9, 1, 2])
    toks, _ = NgramDraft(10, max_n=2).propose(ids, 3, None)
    assert toks == [3, 9, 1]


def test_greedy_equals_target_gpt2():
    """Real models: distilgpt2 draft, gpt2 target. Skipped if weights are not cached."""
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        tgt = tr.AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).eval()
        dft = tr.AutoModelForCausalLM.from_pretrained("distilgpt2", local_files_only=True).eval()
    except OSError as e:
        pytest.skip(f"weights unavailable: {e}")
    ids = tok("The quick brown fox", return_tensors="pt").input_ids[0]
    tf = hf_logits_fn(tgt)
    spec, st = speculative_generate(tf, ModelDraft(hf_logits_fn(dft), 0.0), ids, 24, k=4)
    base = baseline_generate(tf, ids, 24)
    assert torch.equal(spec, base)
    assert st.target_calls < 24
