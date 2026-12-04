"""Step 4: correctness (paged vs step-2 engine) + continuous-batching throughput benchmark."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import MiniQwen2
from paged import PagedEngine, Request

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
eng = MiniQwen2(hf, max_seq=4096)

topics = ["how a GPU executes matrix multiplication", "why the sky is blue", "how TCP congestion control works",
          "what a KV cache is in transformers", "how vaccines train the immune system", "the causes of inflation",
          "how a CPU branch predictor works", "how public-key cryptography works", "how photosynthesis works",
          "what makes a good research question", "how B-trees index a database", "how rockets reach orbit",
          "the rules of cricket", "how compilers optimize loops", "how noise-cancelling headphones work",
          "why Python has a GIL"]
prompts = [tok(f"Explain {t}." + " Be detailed." * (3 * i), return_tensors="pt").input_ids[0].tolist()
           for i, t in enumerate(topics)]   # lengths vary ~8..~150 tokens

# reference tokens from the step-2 engine (must run BEFORE PagedEngine frees unfused weights)
CHK = 48
refs = [eng.generate(torch.tensor(p, device="cuda"), CHK)[0] for p in prompts[:8]]

pe = PagedEngine(eng, block_size=16, kv_gb=1.0, max_batch=16, max_ctx=2048)
print(f"KV pool: {pe.num_blocks} blocks x 16 = {pe.num_blocks*16} token slots | capturing graphs...")
pe.capture()
print(f"captured {len(pe.graphs)} graphs | VRAM now {torch.cuda.memory_allocated()/1e9:.2f} GB")

def match(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

# ---------- correctness ----------
for name, mb, ug in (("alone, eager", 1, False), ("alone, graph", 1, True), ("batched x8, graph", 8, True)):
    reqs = [Request(i, p, CHK) for i, p in enumerate(prompts[:8])]
    pe.run(reqs, max_batch=mb, use_graph=ug)
    m = [match(r.out, ref) for r, ref in zip(reqs, refs)]
    print(f"[correctness] {name:>18}: identical tokens vs step-2 per request = {m}")
print("[sample]", tok.decode(reqs[1].out[:40]).replace("\n", " "))
assert pe.free.__len__() == pe.num_blocks - 1, "block leak"

# ---------- throughput ----------
NEW = 128
print(f"\n16 requests x {NEW} new tokens, prompts 8-150 tokens")
print(f"{'max_batch':>9} | {'wall s':>6} | {'total tok/s':>11} | {'mean TTFT s':>11} | {'mean latency s':>14}")
for mb in (1, 4, 8, 16):
    pe.run([Request(0, prompts[0], 8)], max_batch=1)  # warmup
    reqs = [Request(i, p, NEW) for i, p in enumerate(prompts)]
    wall = pe.run(reqs, max_batch=mb)
    ntok = sum(len(r.out) for r in reqs)
    print(f"{mb:>9} | {wall:>6.1f} | {ntok/wall:>11.1f} | {sum(r.t_first for r in reqs)/16:>11.2f} | "
          f"{sum(r.t_done for r in reqs)/16:>14.2f}")
print(f"\npeak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
