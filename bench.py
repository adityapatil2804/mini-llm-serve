"""Step 4b: benchmark harness. Writes results.json.
 A. HF transformers baseline (batched generate, padded)        -- same GPU, same model, fp16
 B. Batch scaling   (64 requests x 128 tokens, short prompts)
 C. Context scaling (16 requests x 64 tokens, prompt 256/1024/1900) -- exposes the K/V gather cost
 D. Poisson arrivals, variable output lengths: continuous vs static batching
All runs: greedy, fixed output length (EOS ignored) so token counts are identical across systems."""
import json, random, time, statistics as st, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import MiniQwen2
from paged import PagedEngine, Request

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
random.seed(0); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
R = {"gpu": torch.cuda.get_device_name(0), "model": MODEL, "dtype": "fp16"}

topics = ["GPU matrix multiplication", "why the sky is blue", "TCP congestion control", "KV caches",
          "vaccines", "inflation", "branch prediction", "public-key cryptography", "photosynthesis",
          "research questions", "B-trees", "orbital mechanics", "cricket", "loop optimization",
          "noise cancelling", "the Python GIL"]
def short_prompts(n):  # 8..~150 tokens
    return [tok(f"Explain {topics[i % 16]} (request {i})." + " Be detailed." * (i % 16 * 3)).input_ids
            for i in range(n)]
filler = tok(" ".join(f"Sentence {k}: the quick brown fox jumps over the lazy dog near the river bank."
                      for k in range(400))).input_ids
def long_prompt(i, L):
    head = tok(f"Request {i}. Summarize the following text.").input_ids
    return head + filler[: L - len(head)]

def table(title, cols, rows):
    print(f"\n== {title}\n" + " | ".join(f"{c:>12}" for c in cols))
    for r in rows: print(" | ".join(f"{v:>12.1f}" if isinstance(v, float) else f"{v:>12}" for v in r))

# ---------------- A. HF baseline (before we free HF's weights) ----------------
@torch.inference_mode()
def hf_run(prompts, new, bs):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for i in range(0, len(prompts), bs):
        enc = tok.pad({"input_ids": prompts[i:i + bs]}, return_tensors="pt").to("cuda")
        hf.generate(**enc, max_new_tokens=new, min_new_tokens=new, do_sample=False,
                    pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize(); return time.perf_counter() - t0
P64 = short_prompts(64)
hf_run(P64[:2], 8, 2)  # warmup
rows = []
for bs in (1, 16, 64):
    n = 8 if bs == 1 else 64            # batch=1 is slow: 8 requests is enough to measure
    w = hf_run(P64[:n], 128, bs)
    rows.append((bs, n * 128 / w)); print(f"  HF bs={bs}: {n*128/w:.1f} tok/s")
R["hf_baseline"] = [{"batch": b, "tok_s": t} for b, t in rows]
table("A. HF transformers generate() baseline", ["batch", "tok/s"], rows)
torch.cuda.empty_cache()

# ---------------- build our engine ----------------
eng = MiniQwen2(hf, max_seq=4096)
pe = PagedEngine(eng, block_size=16, kv_gb=1.2, max_batch=64, max_ctx=2048)
t = time.perf_counter(); pe.capture()
print(f"\nengine: {pe.num_blocks*16} KV slots, {len(pe.graphs)} graphs captured in {time.perf_counter()-t:.1f}s")
pe.run([Request(0, P64[0], 8)], max_batch=1)  # warmup

# ---------------- B. batch scaling ----------------
rows = []
for mb in (1, 8, 16, 32, 64):
    n = 8 if mb == 1 else 64
    reqs = [Request(i, P64[i], 128) for i in range(n)]
    pe.max_seen_batch = 0
    w = pe.run(reqs, max_batch=mb)
    rows.append((mb, pe.max_seen_batch, n * 128 / w, st.mean(r.t_done - r.t_arrive for r in reqs)))
R["batch_scaling"] = [dict(zip(["max_batch", "achieved_batch", "tok_s", "mean_latency_s"], r)) for r in rows]
table("B. Ours: batch scaling (short prompts, 128 new tokens)",
      ["max_batch", "achieved", "tok/s", "mean lat s"], rows)

# ---------------- C. context scaling ----------------
rows = []
for L in (256, 1024, 1900):
    reqs = [Request(i, long_prompt(i, L), 64) for i in range(16)]
    pe.max_seen_batch = 0
    w = pe.run(reqs, max_batch=16)
    decode = st.mean((r.t_done - r.t_first) for r in reqs)
    rows.append((L, pe.max_seen_batch, 16 * 64 / w, st.mean(r.t_first for r in reqs), 63 / decode))
R["context_scaling"] = [dict(zip(["prompt_len", "achieved_batch", "tok_s", "mean_ttft_s", "per_user_decode_tok_s"], r))
                        for r in rows]
table("C. Ours: context scaling (16 requests, 64 new tokens)",
      ["prompt_len", "achieved", "tok/s", "mean TTFT s", "user tok/s"], rows)

# ---------------- D. Poisson arrivals: continuous vs static ----------------
rows = []
for rate in (4.0, 16.0):                        # requests per second
    rnd = random.Random(1); t = 0.0; arr = []
    for _ in range(64):
        t += rnd.expovariate(rate); arr.append(t)
    lens = [rnd.randint(16, 256) for _ in range(64)]
    for mode in ("continuous", "static"):
        reqs = [Request(i, P64[i], lens[i]) for i in range(64)]
        for r, a in zip(reqs, arr): r.t_arrive = a
        w = pe.run(reqs, max_batch=32, static=(mode == "static"))
        lat = sorted(r.t_done - r.t_arrive for r in reqs)
        ttft = [r.t_first - r.t_arrive for r in reqs]
        rows.append((f"{rate:g}/s", mode, sum(lens) / w, st.mean(ttft), st.mean(lat), lat[int(0.99 * 63)]))
R["poisson"] = [dict(zip(["rate", "mode", "tok_s", "mean_ttft_s", "mean_latency_s", "p99_latency_s"], r)) for r in rows]
table("D. Poisson arrivals, outputs 16-256 tokens, max_batch 32",
      ["rate", "mode", "tok/s", "TTFT s", "mean lat s", "p99 lat s"], rows)

R["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(R, open("results.json", "w"), indent=2)
print(f"\npeak VRAM {R['peak_vram_gb']:.2f} GB  -> results.json written")
