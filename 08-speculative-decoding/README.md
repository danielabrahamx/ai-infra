# Speculative decoding: what does a greedy test miss?

The [decoder](specdec.py) lets a draft propose tokens and a target verify them in a single forward pass. The goal is to reduce target calls without changing the distribution of generated text. Matching greedy output tests only the most likely token at each step.

## A control that passes the wrong test

Take a six-token model whose logits depend on the previous two tokens. Give the draft exactly half the target logits. This keeps every argmax unchanged but makes less likely tokens more probable at temperature 1. Returning the draft directly is a deliberately incorrect sampler.

For the prompt `[2, 3, 2, 3]`, enumerate all 36 possible next-token pairs. Compute each reference probability as `P(first | prompt) × P(second | prompt, first)`. Total variation (TV) is half the sum of absolute differences between the two probability tables. A distance of zero means identical distributions.

**The draft alone matches all 30 greedy tokens but its exact TV distance from the target is 0.3495.** The probability of the opening pair `5 → 2` falls from 47.05% to 19.29%.

[Explore the probabilities in the interactive write-up](https://daniel-abraham-decoding.netlify.app/). Set the draft scale to 1.00× to recover the target distribution.

The exact comparison also covers all 36 possible two-token histories for this fixed model. TV ranges from 0.2044 to 0.4182, with a median of 0.2857. The sampled results below use only the original prompt.

| Sampler | Sampled TV | Chi-squared (df = 27) | p-value |
|---|---:|---:|---:|
| Target alone, to measure sampling noise | 0.0230 | 39.81 | 0.0533 |
| Draft alone, deliberately unverified | 0.3413 | 9254.69 | < 1e-300 |
| Draft with target verification | 0.0192 | 27.81 | 0.4210 |
| Prompt lookup with target verification | 0.0225 | 36.49 | 0.1049 |

[Reproduce the calculation](check_distribution.py) with PyTorch 2.15.0 on CPU. Each row uses seeds 0–5,999, temperature 1 and the same prompt. Generate three tokens with up to two proposals per pass, then score the first two. The third slot lets the decoder exercise the bonus-token path. No model download is needed. Pass `--write-docs` to sync the generated constants, bars, table and caption in [`docs/index.html`](../docs/index.html).

```bash
cd 08-speculative-decoding
python check_distribution.py
python -m pytest -q
```

The [tests](tests/test_specdec.py) run a Pearson chi-squared goodness-of-fit test comparing the observed counts across the 36 two-token outcomes with `6000 * exact_joint`. The 9 cells with expected count below 5 are pooled into a single tail bin, leaving 28 bins (27 degrees of freedom). Verified samplers must pass at `p > 0.01`, and the unverified negative control must fail at `p < 1e-6`. Total variation distance is reported alongside chi-squared for intuition; the verified draft scoring below the target-only sample in TV is just sampling noise and does not mean it is more accurate. This check cannot establish equivalence on other prompts or longer sequences.

## How verification works

1. Propose up to `k` tokens. Keep the draft distribution `q` at each position.
2. Score the prefix and proposals in one target pass to obtain `p` for each position.
3. Accept a proposed token `x` with probability `min(1, p(x) / q(x))`.
4. At the first rejection, draw a replacement from the normalised positive part of `p - q`. Discard the rest of the proposals.
5. If all proposals pass, draw one bonus token from the target.

This follows [Leviathan, Kalman and Matias (2023)](https://proceedings.mlr.press/v202/leviathan23a.html). At temperature zero the distributions are one-hot. The prompt-lookup draft copies what followed an earlier matching n-gram and also uses one-hot proposals.

Each target call contributes one replacement or bonus token. The decoder reserves space for that token in the final round, so `accepted + target_calls == new_tokens`. Acceptance is the fraction of proposals **actually checked** that were accepted. A discarded suffix after a rejection is not in the denominator.

## GPT-2 on CPU

The [demo](demo.py) uses GPT-2 as the target and either DistilGPT-2 or prompt lookup as the draft. Each run generates 64 tokens with `k=4`, seed 1. Target-only decoding needs 64 calls. The prompts are in the script.

```bash
python demo.py
python demo.py --temperature 0.8
```

| Greedy prompt | Draft | Accepted / checked | Target calls | Same tokens as target alone? |
|---|---|---:|---:|---|
| Free text | DistilGPT-2 | 41 / 57 | 23 | Yes |
| Free text | Prompt lookup | 10 / 29 | 54 | Yes |
| Repetitive | DistilGPT-2 | 46 / 54 | 18 | Yes |
| Repetitive | Prompt lookup | 50 / 52 | 14 | Yes |

Prompt lookup needed fewer calls than DistilGPT-2 on the repetitive prompt and more on free text. Two prompts cannot establish which draft is generally better. At nonzero temperature, individual samples need not match. The toy model above makes a distribution check possible.

**Correction:** the original implementation proposed a full block near the output limit, counted accepted tokens, then trimmed the sequence. For free text with DistilGPT-2 it reported 44 accepted tokens plus 23 target calls for a 64-token output. The corrected count is 41. The [regression test](tests/test_specdec.py) checks budgets on both sides of a block boundary.

Raw output: [greedy](demo_greedy.txt) and [temperature 0.8](demo_t0.8.txt). Both ran on 13 December 2026 on a shared ARM64 CPU with one PyTorch thread, PyTorch 2.15.0 and Transformers 5.27.1. Model revisions: `gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`, `distilgpt2` at `2290a62682d06624634c1f46a6ad5be0f47f38aa`.

This implementation recomputes the entire prefix without a KV cache. Fewer target calls do not imply a wall-clock speedup. No remote draft/verify pipeline was tested.
