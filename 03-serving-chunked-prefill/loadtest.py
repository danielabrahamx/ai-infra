"""Open-loop vLLM load test. Measure client-side text gaps and server token counts."""
import argparse, asyncio, json, random, time
import aiohttp
from sim import pct


async def read_stream(lines):
    stamps = []
    tokens = None
    async for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if not stamps:
                raise ValueError("empty completion")
            return stamps, tokens
        event = json.loads(data)
        if event.get("error") is not None:
            raise ValueError("upstream stream error")
        if event.get("usage"):
            tokens = event["usage"].get("completion_tokens")
        choices = event.get("choices") or []
        if choices and choices[0].get("finish_reason") == "error":
            raise ValueError("generation failed")
        if choices and choices[0].get("text"):
            stamps.append(time.perf_counter())
    raise ValueError("stream ended before [DONE]")


async def one(sess, url, model, prompt, max_tokens):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "temperature": 0}
    start = time.perf_counter()
    async with sess.post(url + "/v1/completions", json=body) as response:
        response.raise_for_status()
        stamps, tokens = await read_stream(response.content)
    return stamps[0] - start, [later - earlier for earlier, later in zip(stamps, stamps[1:])], tokens


def summarize(results, wall):
    ttft, gaps, counts = zip(*results)
    itl = [gap for request in gaps for gap in request]
    return {
        "requests": len(results), "wall_s": wall,
        "ttft_p50_s": pct(ttft, 50), "ttft_p99_s": pct(ttft, 99),
        "itl_p50_s": pct(itl, 50) if itl else None,
        "itl_p99_s": pct(itl, 99) if itl else None,
        "itl_p999_s": pct(itl, 99.9) if itl else None,
        "itl_max_s": max(itl, default=None),
        "chunks_per_s": (len(itl) + len(results)) / wall,
        "tok_per_s": sum(counts) / wall if None not in counts else None,
    }


async def main(a):
    rng = random.Random(0)
    if a.n < 1 or a.rate <= 0:
        raise ValueError("request count and rate must be positive")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        tasks, t0 = [], time.perf_counter()
        for index in range(a.n):
            if index:
                await asyncio.sleep(rng.expovariate(a.rate))
            long = rng.random() < a.long_frac
            n_words = a.long_words if long else a.short_words   # ~1 token per word here
            tasks.append(asyncio.create_task(
                one(s, a.url, a.model, "lorem " * n_words, a.max_tokens)))
        results = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
    print(json.dumps({"label": a.label, **summarize(results, wall)}, allow_nan=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="meta-llama/Llama-3.1-70B-Instruct")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--rate", type=float, default=1.0, help="requests/s")
    p.add_argument("--long-frac", type=float, default=0.1)
    p.add_argument("--short-words", type=int, default=300)
    p.add_argument("--long-words", type=int, default=24000)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--label", default="run")
    asyncio.run(main(p.parse_args()))
