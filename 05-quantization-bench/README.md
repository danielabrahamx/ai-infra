# 05 - Quantization Bench

Compare FP16 with FP8 / INT4 (AWQ, GPTQ) for LLM serving. Measure perplexity, latency, and peak VRAM.
Also includes a from-scratch INT8/INT4 group-wise weight quantizer that runs on CPU.

On a [GPT-2 sample](results_cpu.md), shrinking INT4 groups from 128 to 32 lowered perplexity from 47.701 to 44.077. Estimated storage for the affected weights rose from 41.8 to 45.6 MiB. The test measures next-token prediction, not downstream behaviour.

## Files
| File | Purpose |
|---|---|
| `quant.py` | Symmetric group-wise INT8/INT4 quantizer (scales, INT4 packing, model patching). |
| `cpu_quant_demo.py` | Runs the quantizer on GPT-2 and measures real wikitext-2 perplexity delta on CPU. |
| `bench_quant.py` | GPU benchmark: FP16 vs AWQ/GPTQ (HF) and FP8 (vLLM). Writes JSON + markdown. |
| `ppl.py`, `report.py` | Shared perplexity/latency helpers and table writer. |
| `tests/test_quant.py` | Unit tests for the quantizer. |
| `results_cpu.json/.md` | Real output of `cpu_quant_demo.py`. |

## Quickstart
```bash
python -m pip install -r requirements.txt
python -m pytest -q
python cpu_quant_demo.py --max-tokens 10240        # CPU, about 10 min on a loaded laptop
```

## Method (quantizer)
- Weights split in groups of `g` along the input dimension.
- `scale = max|w| / qmax`; `q = clamp(round(w/scale))`. Symmetric, no zero point.
- INT4 codes pack two per byte. Storage counts fp16 scales.
- Applied to all attention/MLP Linear/Conv1D weights. Embeddings and `lm_head` stay in full precision.
- The CPU test dequantises to fp32 before matmul. It uses fp32 scales for the computation and assumes fp16 scales for the storage estimate. It does not measure INT kernel speed or peak memory.

## Results (CPU, actually run)
Model `gpt2` (124M), wikitext-2-raw-v1 test, first 10,240 tokens, 512-token non-overlapping windows. Baseline is fp32.

| config | perplexity | ppl_delta | estimated linear weights (MiB) | compression vs fp16 |
|---|---|---|---|---|
| fp32 | 40.462 | 0.0 | - | 1.0 |
| int8-g128 | 40.497 | +0.035 | 82.3 | 1.97x |
| int4-g128 | 47.701 | +7.239 | 41.8 | 3.88x |
| int4-g64 | 47.009 | +6.547 | 43.0 | 3.76x |
| int4-g32 | 44.077 | +3.615 | 45.6 | 3.56x |

Full table with CPU ms/token is in `results_cpu.md`. CPU latency there comes from fp32 matmuls with a noisy machine. Ignore it for speed claims.
These perplexities use a 10K-token subset, not the full test set. They do not match published full-set GPT-2 numbers.
Round-to-nearest only: no GPTQ/AWQ calibration.

## GPU benchmark (`bench_quant.py`)
```bash
python bench_quant.py --backend hf   --model facebook/opt-1.3b --tag fp16
python bench_quant.py --backend hf   --model <awq-checkpoint>  --tag awq-int4   # needs autoawq
python bench_quant.py --backend hf   --model <gptq-checkpoint> --tag gptq-int4  # needs gptqmodel
python bench_quant.py --backend vllm --model meta-llama/Llama-3.1-8B --quant fp8 --tag fp8   # sm89+ GPU
```
Each run appends a row to `results_gpu.json` and `results_gpu.md`. The scorer rejects missing or non-finite log probabilities. These checks cannot detect every finite but incorrect value. The two archived FP8 rows carry `invalid_reason`; the original `NaN` is encoded as JSON `null`.

## Status
| Item | State |
|---|---|
| Quantizer + 6 unit tests | Verified on CPU (6 passed). |
| INT8/INT4 perplexity delta on GPT-2 | Verified on CPU (table above). |
| HF fp16 vs vLLM bf16 (Modal H100, Qwen2.5-1.5B, wikitext-2 test, 298,785 tokens) | Verified. Perplexity 10.407 (HF fp16) and 10.414 (vLLM bf16). Results: `gpu_results/results.md`. |
| Qwen2.5-7B, vLLM, 29,970 tokens | bf16 perplexity 7.048, 5.98 ms/token. |
| FP8 via vLLM (online quantization) | **Excluded.** Perplexity was [NaN on 1.5B](gpu_results/results.md) and [37,247.54 on 7B](gpu_results/results_7b.md). Generation was not checked. The cause is unknown, so neither run supports a speed comparison. |
| INT4 on Qwen2.5-7B-Instruct, vLLM, H100, 29,970 tokens | bf16 perplexity 7.860 (5.86 ms/token). GPTQ-Int4 8.267 (3.24 ms/token). AWQ-Int4 8.425 (36.4 ms/token). The AWQ latency is unexplained and probably a slow kernel path in fp16. Do not cite it. Raw: `gpu_results/results_7b_int4.md`. |
| Latency | HF and vLLM latencies are measured differently and are not comparable. HF varied 13.3 to 18.5 ms/token between runs. |
| Peak VRAM | HF only (4462 MB). Not measured for vLLM. |

## License
MIT - Daniel Abraham
