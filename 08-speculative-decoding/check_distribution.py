"""Compare two-token output distributions with an exactly enumerable CPU model."""
from itertools import product
from statistics import median

import torch

from specdec import ModelDraft, NgramDraft, baseline_generate, speculative_generate

VOCAB = 6
PROMPT = torch.tensor([2, 3, 2, 3])
TRIALS = 6000


def make_model(seed, noise=0.0):
    """Next-token logits depend only on the last two tokens."""
    shape = (VOCAB, VOCAB, VOCAB)
    table = torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * 1.5
    if noise:
        table += noise * torch.randn(shape, generator=torch.Generator().manual_seed(seed + 99))

    def logits(ids):
        previous = torch.cat([ids.new_zeros(1), ids[:-1]])
        return table[previous, ids]

    return logits


TARGET = make_model(1)


def softer_draft(ids):
    """Keep every argmax but move probability mass towards less likely tokens."""
    return TARGET(ids) / 2


def exact_joint(model, prompt=PROMPT):
    first = torch.softmax(model(prompt)[-1].double(), dim=-1)
    rows = []
    for token in range(VOCAB):
        prefix = torch.cat([prompt, torch.tensor([token])])
        second = torch.softmax(model(prefix)[-1].double(), dim=-1)
        rows.append(first[token] * second)
    return torch.stack(rows)


def sampled_joint(generate, trials=TRIALS):
    counts = torch.zeros(VOCAB, VOCAB, dtype=torch.float64)
    for seed in range(trials):
        output = generate(torch.Generator().manual_seed(seed))
        first, second = output[len(PROMPT):len(PROMPT) + 2].tolist()
        counts[first, second] += 1
    return counts / trials


def total_variation(left, right):
    return float((left - right).abs().sum() / 2)


def context_distances():
    """Enumerate every possible two-token history for this fixed transition table."""
    distances = []
    for history in product(range(VOCAB), repeat=2):
        prompt = torch.tensor(history)
        distances.append(total_variation(exact_joint(TARGET, prompt), exact_joint(softer_draft, prompt)))
    return distances


def run_check():
    reference = exact_joint(TARGET)
    print(f"PyTorch {torch.__version__}, CPU, seeds 0..{TRIALS - 1}")
    greedy_target = baseline_generate(TARGET, PROMPT, 30)
    greedy_draft = baseline_generate(softer_draft, PROMPT, 30)
    print(f"Greedy match (30 tokens): {torch.equal(greedy_target, greedy_draft)}")
    draft = exact_joint(softer_draft)
    print(f"Exact draft-only TV: {total_variation(reference, draft):.4f}")
    for first, second in (reference > draft).nonzero().tolist():
        print(f"Pair {first}, {second}: target {reference[first, second]:.2%}, draft {draft[first, second]:.2%}")
    distances = context_distances()
    print(f"Exact TV across {len(distances)} histories (min, median, max): "
          f"{min(distances):.4f}, {median(distances):.4f}, {max(distances):.4f}")
    samplers = {
        "target only": lambda gen: baseline_generate(TARGET, PROMPT, 3, 1.0, gen),
        "draft only": lambda gen: baseline_generate(softer_draft, PROMPT, 3, 1.0, gen),
        "verified draft": lambda gen: speculative_generate(
            TARGET, ModelDraft(softer_draft, 1.0), PROMPT, 3, 2, 1.0, gen)[0],
        "verified n-gram": lambda gen: speculative_generate(
            TARGET, NgramDraft(VOCAB), PROMPT, 3, 2, 1.0, gen)[0],
    }
    for name, generate in samplers.items():
        distance = total_variation(reference, sampled_joint(generate))
        print(f"{name:16s} sampled TV: {distance:.4f}")


if __name__ == "__main__":
    run_check()
