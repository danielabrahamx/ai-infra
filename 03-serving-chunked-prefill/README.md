# 03 - Serving: chunked prefill

**Does chunking long prompts reduce pauses for other users?** In the 7B runs, the longest gap between streamed text chunks fell from 151 ms to 27 ms at a budget of 512 tokens. The 99.9th percentile moved the other way, from 8.7 ms to 14.5 ms. The choice of metric changes the conclusion.

## What is here
- `sim.py` - pure-python discrete-event simulator of continuous batching, chunked vs unchunked prefill.
- `sweep.py` - sweeps chunk budget. Writes `results.csv` and `plot.png` (plot needs matplotlib).
- `launch_vllm.sh`, `tune.sh`, `loadtest.py` - vLLM 70B launch, tuning loop, load client.
- `tests/test_sim.py` - simulator tests.

## Quickstart
```
python -m pip install -r requirements.txt
python -m pytest -q
python sweep.py
```

## Simulator model (all numbers SIMULATED)
- Step time = 8 ms + 0.05 ms x decode seqs + 0.12 ms x prefill tokens. The constants are assumptions, not measurements.
- Workload: 200 requests, Poisson 1 req/s, 10% long prompts (16k-32k tokens), 90% short (100-500), 64-256 output tokens, seed 0.
- Unchunked: waiting prompts run whole in a prefill step. Decodes stall.
- Chunked: each step runs all decodes first. Leftover token budget goes to prefill chunks.

## Simulated results (`sweep_output.txt`; SIMULATED, not hardware)
```
unchunked B= 32768 TTFTp50=     1479 TTFTp99=     7406 ITLp50=    8.4 ITLp99=     9.6 p99.9=  6041.7 tok/s=  149.4
chunked   B=   256 TTFTp50=     3231 TTFTp99=    10093 ITLp50=    8.4 ITLp99=    38.6 p99.9=    38.7 tok/s=  149.4
chunked   B=   512 TTFTp50=     2497 TTFTp99=     8442 ITLp50=    8.4 ITLp99=    69.3 p99.9=    69.4 tok/s=  149.4
chunked   B=  1024 TTFTp50=     1978 TTFTp99=     7938 ITLp50=    8.4 ITLp99=   130.7 p99.9=   130.8 tok/s=  149.4
chunked   B=  2048 TTFTp50=     1644 TTFTp99=     7814 ITLp50=    8.5 ITLp99=   253.5 p99.9=   253.7 tok/s=  149.4
chunked   B=  4096 TTFTp50=     1549 TTFTp99=     7641 ITLp50=    8.5 ITLp99=   499.1 p99.9=   499.4 tok/s=  149.4
chunked   B=  8192 TTFTp50=     1495 TTFTp99=     7601 ITLp50=    8.5 ITLp99=   989.6 p99.9=   990.9 tok/s=  149.4
chunked   B= 32768 TTFTp50=     1471 TTFTp99=     7407 ITLp50=    8.4 ITLp99=    47.0 p99.9=  3496.9 tok/s=  149.4
wrote plot.png
```

How to read:
- Unchunked has a normal ITL p50 and p99. Its tail is bad: ITL p99.9 is about 6 s. A long prefill freezes every decode.
- Chunked removes the freeze. ITL p99.9 is about the chunk step time (39 ms at B=256, 499 ms at B=4096).
- Small chunks cost TTFT: p50 TTFT 1.5 s (unchunked) vs 3.2 s (B=256). Long prompts need many steps.
- Throughput is the same in this model. Real GPUs differ (small chunks lose efficiency).
- p99 hides the stall because stalls are rare per token. Read p99.9.

## GPU observations (Modal, vLLM 0.19)

**Qwen2.5-7B-Instruct, 1x H100.** One run per configuration. 120 requests, Poisson arrivals at 3 req/s, 20% probability of a long prompt (8,000 rather than 300 words), up to 128 output tokens. TTFT measures time to first text. The client used non-empty text chunks as a proxy for tokens. These are client-side gaps, not GPU timings.

| Config | TTFT p50 | TTFT p99 | Gap p50 | Gap p99 | Gap p99.9 | Gap max | Chunks/s |
|---|---|---|---|---|---|---|---|
| [unchunked](gpu_results/load2_7b_unchunked.txt) | 22.7 ms | 201.5 ms | 6.1 ms | 6.8 ms | 8.7 ms | 151 ms | 343 |
| [chunk 512](gpu_results/load2_7b_chunk512.txt) | 22.5 ms | 119.3 ms | 6.0 ms | 7.1 ms | 14.5 ms | 27 ms | 344 |
| [chunk 2048](gpu_results/load2_7b_chunk2048.txt) | 22.5 ms | 63.2 ms | 6.0 ms | 6.9 ms | 18.2 ms | 67 ms | 344 |

The [simulation](results.csv) predicts a much larger effect. It uses assumed costs and a different workload. The hardware runs also reuse the same prompt prefix, so cache reuse could matter. The summaries do not identify what caused the largest gap. Similar output rates at a fixed offered load do not establish equal serving capacity.

**Qwen2.5-72B-Instruct, 4x H100 (TP=4).** 60 requests at 2 req/s, 20% chance of a 14,000-word prompt. TTFT p99 was 1.06 s (unchunked), 1.21 s (chunk 1024), 1.13 s (chunk 4096). Gap p99 was 18.7, 21.9 and 18.6 ms. The [archived summaries](gpu_results/) lack p99.9 and maximum gaps, so they cannot answer the same question. Llama 3.1 70B was not tested.

## Repeat the 7B workload

Start the server in one terminal and the client in another once the server is ready. See [the original sweep](../tools/modal_run3.py) for all three configurations.

```bash
MODEL=Qwen/Qwen2.5-7B-Instruct TP=1 MAX_LEN=16384 CHUNKED=1 MAX_BATCHED=512 bash launch_vllm.sh
```

```bash
python loadtest.py --model Qwen/Qwen2.5-7B-Instruct --n 120 --rate 3 \
  --long-frac 0.2 --long-words 8000 --max-tokens 128 --label 7b_chunk512
```

The archived runs used index `floor(n * p / 100)` capped at the last sample and included an extra arrival delay after the last dispatch. The current client uses nearest rank, stops the clock when requests finish and rejects incomplete streams. `itl_*` still measures gaps between text chunks. `tok_per_s` now requires server token counts; otherwise it is null. The archived summaries cannot be recomputed without the original event times.
