# ai-infra

Twelve experiments in language model inference, from CUDA kernels to serving. Three questions are a good starting point.

## Can the wrong sampler pass a greedy decoding test?

**Yes.** Halving a model's logits keeps the most likely token at every step. In a six-token model, that change alone moved the distribution of the next two tokens **0.3495** in total variation distance. A greedy test missed it completely.

[Try the interactive experiment](https://daniel-abraham-decoding.netlify.app/). Change the draft's logits and watch the probability of the opening pair change while the greedy output stays fixed.

[Speculative decoding](08-speculative-decoding) uses this altered model as a draft. On one prompt across 6,000 seeds, the sampled TV distance was **0.3413** without verification (chi-squared 9254.69, p < 1e-300) and **0.0192** with it (chi-squared 27.81, p = 0.4210). Sampling directly from the target gave TV **0.0230** (chi-squared 39.81, p = 0.0533). All three estimates include sampling noise.

Run the [distribution check](08-speculative-decoding/check_distribution.py) on CPU without downloading any model weights:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements-test.txt
python 08-speculative-decoding/check_distribution.py
python -m pytest -q
```

The suite skips CUDA tests without a GPU and the GPT-2 integration test without cached weights. Each project also has its own requirements and tests.

## What does INT4 compression cost in prediction quality?

On 10,220 scored tokens from WikiText-2, GPT-2 perplexity was 40.462 at full precision. Reducing INT4 group size from 128 to 32 improved perplexity from 47.701 to 44.077 at an estimated cost of 3.8 MiB of extra scale storage. This was a CPU weight simulation, not an INT4 speed measurement. [Method](05-quantization-bench) · [Results](05-quantization-bench/results_cpu.json)

## Does chunked prefill reduce streaming pauses?

On Qwen2.5-7B-Instruct, the longest observed gap fell from 151 ms to 27 ms with a 512-token budget. The 99.9th percentile **increased** from 8.7 ms to 14.5 ms. These are single runs on one H100, not a general recommendation. [Workload and limitations](03-serving-chunked-prefill) · [Unchunked](03-serving-chunked-prefill/gpu_results/load2_7b_unchunked.txt) · [Chunked](03-serving-chunked-prefill/gpu_results/load2_7b_chunk512.txt)

## Project index

| Project | Evidence | Boundary |
|---|---|---|
| [01 · CUDA matrix multiplication](01-cuda-matmul) | [H100 run](01-cuda-matmul/gpu_results/run.txt) | Tiled kernel reached 15% of cuBLAS throughput at 4096³. |
| [02 · Inference profiling](02-inference-physics) | [Qwen2.5-7B profile](02-inference-physics/gpu_results/run_7b.txt) | Includes profiler overhead. No Nsight trace. |
| [03 · Chunked prefill](03-serving-chunked-prefill) | [Simulation](03-serving-chunked-prefill/results.csv) and [vLLM runs](03-serving-chunked-prefill/gpu_results) | 7B and 72B. Only the later 7B runs record maximum gaps. |
| [04 · Prefix routing](04-prefix-aware-router) | [Mock replicas](04-prefix-aware-router/demo.py) | Simulated cache hits, not production traffic. |
| [05 · Quantisation](05-quantization-bench) | [CPU](05-quantization-bench/results_cpu.md) and [H100](05-quantization-bench/gpu_results/results_7b_int4.md) | Excluded both FP8 runs after invalid quality results. |
| [06 · Triton RMSNorm and softmax](06-triton-rmsnorm) | [H100 timings](06-triton-rmsnorm/gpu_results/bench.md) | Kernel timings at fixed shapes, not model speedups. |
| [07 · Distributed inference](07-distributed-inference) | [Cost model](07-distributed-inference/commcost.py) and [NCCL](07-distributed-inference/gpu_results) | One node. No 405B model run. |
| [08 · Speculative decoding](08-speculative-decoding) | [Sampler tests](08-speculative-decoding/tests/test_specdec.py) and [GPT-2 demo](08-speculative-decoding/demo.py) | Counts target passes without a KV cache. |
| [09 · Interconnects](09-multinode-interconnects) | [NCCL sweep](09-multinode-interconnects/gpu_results) | Up to eight H100s on one node. No inter-node measurements. |
| [10 · Queue autoscaling](10-gpu-queue-autoscaler) | [Simulation](10-gpu-queue-autoscaler/autoscaler/demo.py) | No live GPU provisioning. |
| [11 · Model gateway](11-llm-gateway) | [Routing and failover tests](11-llm-gateway/tests/test_gateway.py) | Mock upstreams. |
| [12 · Benchmark harness](12-benchmark-teardowns) | [Validation run](12-benchmark-teardowns/results/example-mock-validation.json) | Synthetic endpoint, not a model benchmark. |

## GPU runs

The [Modal scripts](tools) record the workloads for one H100 (01, 02, 03, 05, 06), four H100s (03, 72B) and eight H100s (07, 09). They require a Modal account, incur compute charges and can overwrite archived results. The runs were not repeated to estimate uncertainty. Library versions are not locked, so a rerun can differ.

[MIT licence](LICENSE)
