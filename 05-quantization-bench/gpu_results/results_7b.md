FP8 is invalid: the perplexity is anomalous and generation was not checked. Do not use this row for speed or quality comparisons.

| tag | backend | model | perplexity | eval_tokens | ms_per_token | peak_vram_MB | gpu |
|---|---|---|---|---|---|---|---|
| vllm-bf16 | vllm | Qwen/Qwen2.5-7B | 7.048 | 29970 | 5.98 | n/a | NVIDIA H100 80GB HBM3 |
| vllm-fp8 | vllm | Qwen/Qwen2.5-7B | 37247.54 | 29970 | 4.1 | n/a | NVIDIA H100 80GB HBM3 |
