"""Step 2: correctness test of our engine vs HF, then benchmark: no-cache vs our KV cache."""
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import MiniQwen2

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NEW = 128
tok = AutoTokenizer.from_pretrained(MODEL)
hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
eng = MiniQwen2(hf, max_seq=4096)

# ---------- 1. correctness ----------
ids = tok("The capital of France is Paris. The capital of Japan is", return_tensors="pt").input_ids.cuda()
with torch.inference_mode():
    ref = hf(ids, use_cache=False).logits[0].float()
    ours = eng.forward(ids[0], eng.new_cache()).float()
diff = (ref - ours).abs().max().item()
agree = (ref.argmax(-1) == ours.argmax(-1)).float().mean().item()
print(f"[correctness] max |logit diff| = {diff:.4f}  top-1 agreement = {agree*100:.1f}%")

# cache path must match full recompute: prefill part, then decode rest one by one
cache = eng.new_cache()
eng.forward(ids[0, :-3], cache)
for t in ids[0, -3:]:
    last = eng.forward(t.view(1), cache)
step_diff = (last[-1].float() - ours[-1]).abs().max().item()
print(f"[correctness] cached-decode vs full-prefill last-logit diff = {step_diff:.4f}")
assert agree > 0.95 and step_diff < 0.5, "Engine mismatch -- stop and send me this output"

# ---------- 2. benchmark ----------
@torch.inference_mode()
def naive(ids, n):
    torch.cuda.synchronize(); t0 = time.perf_counter(); ttft = None
    for i in range(n):
        nxt = hf(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        if i == 0: torch.cuda.synchronize(); ttft = time.perf_counter() - t0
    torch.cuda.synchronize(); return n, ttft, time.perf_counter() - t0

def ours_run(ids, n):
    out, ttft, total = eng.generate(ids[0], n)   # no EOS stop: fixed length for fair timing
    return len(out), ttft, total

base = "Explain how a GPU executes a matrix multiplication, step by step. "
print(f"\n{'prompt_len':>10} | {'method':>10} | {'TTFT ms':>8} | {'tok/s':>7}")
for reps in (1, 16, 64):                          # short, medium, long prompts
    p = tok(base * reps, return_tensors="pt").input_ids.cuda()
    for name, fn in (("no-cache", naive), ("our-cache", ours_run)):
        fn(p, 4)                                  # warmup
        n, ttft, total = fn(p, NEW)
        print(f"{p.shape[1]:>10} | {name:>10} | {ttft*1000:>8.1f} | {n/total:>7.1f}")
print(f"\nKV cache size (4096 tok): {eng.new_cache().nbytes()/1e6:.0f} MB | peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("sample:", tok.decode(eng.generate(tok('Explain KV caching in one sentence.', return_tensors='pt').input_ids.cuda()[0], 40, tok.eos_token_id)[0]))
