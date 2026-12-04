"""
Step 2: benchmark harness. Every later phase is measured against these numbers.
Workload: N requests with random prompt/output lengths, served ONE AT A TIME
(the naive baseline that continuous batching will beat in step 5).

Usage (WSL2):  python step2_bench.py --n 64 --seed 0
"""
import argparse
import json
import os
import random
import statistics
import time

import torch
from transformers import GPT2LMHeadModel

from step1_gpt2_kvcache import GPT2, sync


def make_workload(n, seed, vocab=50257):
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        p_len = rng.randint(16, 256)
        o_len = rng.randint(32, 256)           # GPT-2 max context is 1024; 256+256 is safe
        prompt = [rng.randrange(vocab) for _ in range(p_len)]
        reqs.append((prompt, o_len))
    return reqs


@torch.no_grad()
def serve_ours(model, prompt, n_new, dev):
    ids = torch.tensor([prompt], device=dev)
    sync(); t0 = time.perf_counter()
    logits, cache = model.forward(ids)                     # prefill
    nxt = logits[:, -1:].argmax(-1)
    sync(); ttft = time.perf_counter() - t0
    for _ in range(n_new - 1):                             # decode
        logits, cache = model.forward(nxt, cache)
        nxt = logits[:, -1:].argmax(-1)
    sync()
    return ttft, time.perf_counter() - t0


@torch.no_grad()
def serve_hf(model, prompt, n_new, dev):
    ids = torch.tensor([prompt], device=dev)
    kw = dict(do_sample=False, pad_token_id=50256, min_new_tokens=1)
    sync(); t0 = time.perf_counter()
    model.generate(ids, max_new_tokens=1, **kw)
    sync(); ttft = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.generate(ids, max_new_tokens=n_new, min_length=0, **{**kw, "min_new_tokens": n_new})
    sync()
    return ttft, time.perf_counter() - t0


def run(name, serve, model, reqs, dev):
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    serve(model, reqs[0][0][:16], 8, dev)                  # warmup
    ttfts, out_tok = [], 0
    sync(); t0 = time.perf_counter()
    for prompt, n_new in reqs:
        ttft, _ = serve(model, prompt, n_new, dev)
        ttfts.append(ttft)
        out_tok += n_new
    sync(); wall = time.perf_counter() - t0
    ttfts.sort()
    r = {
        "engine": name,
        "requests": len(reqs),
        "output_tokens": out_tok,
        "wall_s": round(wall, 2),
        "throughput_tok_s": round(out_tok / wall, 1),
        "ttft_p50_ms": round(1000 * statistics.median(ttfts), 1),
        "ttft_p90_ms": round(1000 * ttfts[int(0.9 * (len(ttfts) - 1))], 1),
        "peak_mem_MB": round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None,
    }
    print(json.dumps(r))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name() if dev == "cuda" else "cpu"
    print("device:", gpu)
    reqs = make_workload(args.n, args.seed)

    results = [run("ours_sequential", serve_ours, GPT2(device=dev), reqs, dev)]
    hf = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
    results.append(run("hf_sequential", serve_hf, hf, reqs, dev))

    os.makedirs("results", exist_ok=True)
    path = f"results/step2_n{args.n}_seed{args.seed}.json"
    with open(path, "w") as f:
        json.dump({"gpu": gpu, "results": results}, f, indent=2)
    print("saved", path)
