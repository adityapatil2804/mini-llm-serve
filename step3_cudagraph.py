"""Step 3: correctness + benchmark  (step-2 engine  vs  fused eager  vs  fused + CUDA graph)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import MiniQwen2
from graph_decoder import GraphDecoder

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NEW = 128
tok = AutoTokenizer.from_pretrained(MODEL)
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
eng = MiniQwen2(hf, max_seq=4096)
gd = GraphDecoder(eng, max_seq=2048)
gd.capture()

# ---------- correctness: graph decode must reproduce step-2 greedy tokens ----------
p = tok("Explain how a GPU executes a matrix multiplication.", return_tensors="pt").input_ids.cuda()[0]
ref, _, _ = eng.generate(p, 64)
for name, ug in (("fused-eager", False), ("cuda-graph", True)):
    out, _, _ = gd.generate(p, 64, use_graph=ug)
    m = next((i for i, (a, b) in enumerate(zip(ref, out)) if a != b), 64)
    print(f"[correctness] {name}: first {m}/64 tokens identical to step-2 engine")
print("[sample]", tok.decode(gd.generate(p, 48)[0]))

# ---------- benchmark ----------
base = "Explain how a GPU executes a matrix multiplication, step by step. "
runs = (("step2", lambda q: eng.generate(q, NEW)),
        ("fused-eager", lambda q: gd.generate(q, NEW, use_graph=False)),
        ("cuda-graph", lambda q: gd.generate(q, NEW, use_graph=True)))
print(f"\n{'prompt_len':>10} | {'method':>11} | {'TTFT ms':>8} | {'decode tok/s':>12}")
for reps in (1, 16, 64):
    q = tok(base * reps, return_tensors="pt").input_ids.cuda()[0]
    for name, fn in runs:
        fn(q)  # warmup
        out, ttft, total = fn(q)
        dec = (len(out) - 1) / (total - ttft)          # decode-only throughput
        print(f"{q.shape[0]:>10} | {name:>11} | {ttft*1000:>8.1f} | {dec:>12.1f}")
print(f"\npeak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB | ceiling ~83 tok/s (fp16, 256 GB/s)")
