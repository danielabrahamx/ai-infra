import pytest
import torch

from check_distribution import (PROMPT, TARGET, VOCAB, context_distances, exact_joint, make_model,
                                sampled_joint, softer_draft, total_variation)
from specdec import (speculative_generate, baseline_generate, ModelDraft,
                     NgramDraft, hf_logits_fn)

DRAFT = make_model(1, noise=1.0)


def test_control_changes_the_distribution_for_every_history():
    distances = context_distances()
    assert len(distances) == VOCAB ** 2
    assert all(0 < distance <= 1 for distance in distances)
    assert distances[2 * VOCAB + 3] == pytest.approx(total_variation(
        exact_joint(TARGET), exact_joint(softer_draft)))


@pytest.mark.parametrize("draft", [ModelDraft(DRAFT, 1.0), ModelDraft(softer_draft, 1.0),
                                   NgramDraft(VOCAB)])
def test_distribution_matches_target(draft):
    def generate(generator):
        return speculative_generate(TARGET, draft, PROMPT, 3, k=2, temperature=1.0, gen=generator)[0]

    assert total_variation(exact_joint(TARGET), sampled_joint(generate)) < 0.05


def test_greedy_match_does_not_imply_distribution_match():
    assert torch.equal(baseline_generate(TARGET, PROMPT, 30),
                       baseline_generate(softer_draft, PROMPT, 30))
    reference = exact_joint(TARGET)
    assert total_variation(reference, exact_joint(softer_draft)) > 0.08
    unverified = sampled_joint(lambda gen: baseline_generate(softer_draft, PROMPT, 3, 1.0, gen))
    assert total_variation(reference, unverified) > 0.08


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
