"""Compare two-token output distributions with an exactly enumerable CPU model."""
import argparse
from itertools import product
from pathlib import Path
from statistics import median

import torch

from specdec import ModelDraft, NgramDraft, baseline_generate, speculative_generate

VOCAB = 6
PROMPT = torch.tensor([2, 3, 2, 3])
TRIALS = 6000
MIN_EXPECTED_COUNT = 5.0
DOCS_PATH = Path(__file__).resolve().parent.parent / "docs" / "index.html"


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


def sampled_counts(generate, trials=TRIALS):
    counts = torch.zeros(VOCAB, VOCAB, dtype=torch.float64)
    for seed in range(trials):
        output = generate(torch.Generator().manual_seed(seed))
        first, second = output[len(PROMPT):len(PROMPT) + 2].tolist()
        counts[first, second] += 1
    return counts


def sampled_joint(generate, trials=TRIALS):
    return sampled_counts(generate, trials) / trials


def total_variation(left, right):
    return float((left - right).abs().sum() / 2)


def chi_squared_test(observed, expected, min_expected=MIN_EXPECTED_COUNT):
    """Pearson chi-squared goodness-of-fit test with low-expected cells pooled.

    Cells with expected count below min_expected are pooled into one tail bin.
    If that pooled bin is still below min_expected, the smallest remaining bins
    are folded into it until every bin has expected count at least min_expected
    or only two bins remain.
    """
    obs = observed.reshape(-1).double()
    exp = expected.reshape(-1).double()
    keep = exp >= min_expected
    pooled_cells = int((~keep).sum())
    kept_obs = obs[keep]
    kept_exp = exp[keep]
    if pooled_cells > 0:
        pool_obs = obs[~keep].sum()
        pool_exp = exp[~keep].sum()
        if pool_exp < min_expected and kept_exp.numel() > 1:
            order = torch.argsort(kept_exp)
            kept_obs = kept_obs[order]
            kept_exp = kept_exp[order]
            idx = 0
            while pool_exp < min_expected and idx < kept_exp.numel() - 1:
                pool_obs = pool_obs + kept_obs[idx]
                pool_exp = pool_exp + kept_exp[idx]
                idx += 1
                pooled_cells += 1
            kept_obs = kept_obs[idx:]
            kept_exp = kept_exp[idx:]
        kept_obs = torch.cat([kept_obs, pool_obs.unsqueeze(0)])
        kept_exp = torch.cat([kept_exp, pool_exp.unsqueeze(0)])
    statistic = float(((kept_obs - kept_exp) ** 2 / kept_exp).sum())
    df = int(kept_exp.numel() - 1)
    p_value = float(torch.special.gammaincc(
        torch.tensor(df / 2.0, dtype=torch.float64),
        torch.tensor(statistic / 2.0, dtype=torch.float64),
    ))
    return {
        "statistic": statistic,
        "df": df,
        "p_value": p_value,
        "bins": int(kept_exp.numel()),
        "pooled_cells": pooled_cells,
    }


def format_p_value(p_value, html=False):
    if p_value < 1e-300:
        return "&lt; 1e-300" if html else "< 1e-300"
    if p_value < 1e-4:
        return f"{p_value:.2e}"
    return f"{p_value:.4f}"


def context_distances():
    """Enumerate every possible two-token history for this fixed transition table."""
    distances = []
    for history in product(range(VOCAB), repeat=2):
        prompt = torch.tensor(history)
        distances.append(total_variation(exact_joint(TARGET, prompt), exact_joint(softer_draft, prompt)))
    return distances


def compute_results():
    reference = exact_joint(TARGET)
    draft = exact_joint(softer_draft)
    expected = reference * TRIALS
    greedy_target = baseline_generate(TARGET, PROMPT, 30)
    greedy_draft = baseline_generate(softer_draft, PROMPT, 30)
    first_logits = TARGET(PROMPT)[-1].tolist()
    top_first = int(torch.argmax(TARGET(PROMPT)[-1]))
    after_top = TARGET(torch.cat([PROMPT, torch.tensor([top_first])]))[-1].tolist()
    samplers = [
        ("target only", "Target alone",
         lambda gen: baseline_generate(TARGET, PROMPT, 3, 1.0, gen)),
        ("draft only", "Draft alone, no verification",
         lambda gen: baseline_generate(softer_draft, PROMPT, 3, 1.0, gen)),
        ("verified draft", "Verified draft",
         lambda gen: speculative_generate(TARGET, ModelDraft(softer_draft, 1.0), PROMPT, 3, 2, 1.0, gen)[0]),
        ("verified n-gram", "Verified prompt lookup",
         lambda gen: speculative_generate(TARGET, NgramDraft(VOCAB), PROMPT, 3, 2, 1.0, gen)[0]),
    ]
    rows = []
    for name, docs_label, generate in samplers:
        counts = sampled_counts(generate)
        tv = total_variation(reference, counts / TRIALS)
        gof = chi_squared_test(counts, expected)
        rows.append({
            "name": name,
            "docs_label": docs_label,
            "tv": tv,
            **gof,
        })
    return {
        "reference": reference,
        "draft": draft,
        "greedy_match": bool(torch.equal(greedy_target, greedy_draft)),
        "exact_tv": total_variation(reference, draft),
        "context_distances": context_distances(),
        "first_logits": first_logits,
        "after_five": after_top,
        "samplers": rows,
    }


def _replace_block(text, start_marker, end_marker, body):
    start = text.find(start_marker)
    if start == -1:
        raise ValueError(f"Missing start marker: {start_marker}")
    end = text.find(end_marker, start)
    if end == -1:
        raise ValueError(f"Missing end marker: {end_marker}")
    after_start = text.index("\n", start) + 1
    line_start = text.rfind("\n", 0, end) + 1
    return text[:after_start] + body + "\n" + text[line_start:]


def render_docs(html_text, results):
    reference = results["reference"]
    draft = results["draft"]
    losing = (reference > draft).nonzero().tolist()
    losing.sort(key=lambda pair: float(reference[pair[0], pair[1]]), reverse=True)
    other_target = float(1.0 - sum(reference[a, b] for a, b in losing))
    other_draft = float(1.0 - sum(draft[a, b] for a, b in losing))

    bar_lines = []
    for first, second in losing:
        t_pct = f"{100 * float(reference[first, second]):.2f}%"
        d_pct = f"{100 * float(draft[first, second]):.2f}%"
        bar_lines.extend([
            '        <div class="pair">',
            f'          <code>{first} → {second}</code>',
            '          <div>',
            f'            <div class="series" aria-label="Target"><div class="rail"><i style="--amount:{t_pct}"></i></div><span>{t_pct}</span></div>',
            f'            <div class="series draft" aria-label="Draft"><div class="rail"><i style="--amount:{d_pct}"></i></div><span>{d_pct}</span></div>',
            '          </div>',
            '        </div>',
        ])
    ot_pct = f"{100 * other_target:.2f}%"
    od_pct = f"{100 * other_draft:.2f}%"
    other_count = VOCAB * VOCAB - len(losing)
    bar_lines.extend([
        '        <div class="pair">',
        f'          <span>Other {other_count} pairs</span>',
        '          <div>',
        f'            <div class="series" aria-label="Target"><div class="rail"><i style="--amount:{ot_pct}"></i></div><span>{ot_pct}</span></div>',
        f'            <div class="series draft" aria-label="Draft"><div class="rail"><i style="--amount:{od_pct}"></i></div><span>{od_pct}</span></div>',
        '          </div>',
        '        </div>',
    ])

    prompt_str = str(PROMPT.tolist())
    caption_line = (
        f'        <figcaption>Exact probabilities for prompt <code>{prompt_str}</code> at temperature 1 '
        f'(the experiment below uses 0.50×, exact TV {results["exact_tv"]:.4f}). '
        f'<span id="hint" class="hint" hidden>Slide to 1.00× to recover the target distribution; '
        f'the greedy output stays the same at every setting.</span></figcaption>'
    )

    first_row = results["samplers"][0]
    df = first_row["df"]
    bins = first_row["bins"]
    pooled = first_row["pooled_cells"]
    table_lines = [
        '      <table>',
        f'        <thead><tr><th scope="col">Sampler</th><th scope="col">Sampled TV</th><th scope="col">Chi-squared (df = {df})</th><th scope="col">p-value</th></tr></thead>',
        '        <tbody>',
    ]
    for row in results["samplers"]:
        p_str = format_p_value(row["p_value"], html=True)
        table_lines.append(
            f'          <tr><td>{row["docs_label"]}</td><td>{row["tv"]:.4f}</td>'
            f'<td>{row["statistic"]:.2f}</td><td>{p_str}</td></tr>'
        )
    table_lines.extend([
        '        </tbody>',
        '      </table>',
        f'      <p class="note">{TRIALS:,} seeds (0 to {TRIALS - 1:,}) on prompt <code>{prompt_str}</code>. '
        f'Pearson chi-squared across all {VOCAB * VOCAB} two-token outcomes, pooling the {pooled} cells with expected '
        f'count below {int(MIN_EXPECTED_COUNT)} into one tail bin ({bins} bins, df = {df}). '
        f'Prompt lookup drafts tokens copied from an earlier match in the prompt instead of calling a second model.</p>',
    ])

    first_js = ", ".join(f"{v:.10f}" for v in results["first_logits"])
    after_js = ", ".join(f"{v:.10f}" for v in results["after_five"])
    logits_lines = [
        f"    const firstLogits = [{first_js}];",
        f"    const afterFive = [{after_js}];",
    ]

    updated = _replace_block(
        html_text,
        "<!-- BEGIN GENERATED: figure-bars -->",
        "<!-- END GENERATED: figure-bars -->",
        "\n".join(bar_lines),
    )
    updated = _replace_block(
        updated,
        "<!-- BEGIN GENERATED: figure-caption -->",
        "<!-- END GENERATED: figure-caption -->",
        caption_line,
    )
    updated = _replace_block(
        updated,
        "<!-- BEGIN GENERATED: results-table -->",
        "<!-- END GENERATED: results-table -->",
        "\n".join(table_lines),
    )
    updated = _replace_block(
        updated,
        "/* BEGIN GENERATED: logits */",
        "/* END GENERATED: logits */",
        "\n".join(logits_lines),
    )
    return updated


def run_check(write_docs=False, docs_path=DOCS_PATH):
    results = compute_results()
    reference = results["reference"]
    draft = results["draft"]
    distances = results["context_distances"]
    print(f"PyTorch {torch.__version__}, CPU, seeds 0..{TRIALS - 1}")
    print(f"Greedy match (30 tokens): {results['greedy_match']}")
    print(f"Exact draft-only TV: {results['exact_tv']:.4f}")
    for first, second in (reference > draft).nonzero().tolist():
        print(f"Pair {first}, {second}: target {reference[first, second]:.2%}, draft {draft[first, second]:.2%}")
    print(f"Exact TV across {len(distances)} histories (min, median, max): "
          f"{min(distances):.4f}, {median(distances):.4f}, {max(distances):.4f}")
    first_row = results["samplers"][0]
    print(f"Pearson chi-squared pooling: {first_row['pooled_cells']} cells with expected count < {MIN_EXPECTED_COUNT:g} "
          f"pooled into 1 tail bin ({first_row['bins']} bins, df={first_row['df']})")
    for row in results["samplers"]:
        p_str = format_p_value(row["p_value"])
        print(f"{row['name']:16s} sampled TV: {row['tv']:.4f}  "
              f"chi2({row['df']})={row['statistic']:7.2f}  p={p_str}")
    if write_docs:
        path = Path(docs_path)
        updated = render_docs(path.read_text(encoding="utf-8"), results)
        path.write_text(updated, encoding="utf-8")
        print(f"Updated {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-docs", action="store_true",
                        help="Sync generated constants, bars, table, and caption in docs/index.html.")
    args = parser.parse_args()
    run_check(write_docs=args.write_docs)


if __name__ == "__main__":
    main()
