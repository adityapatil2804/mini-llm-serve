"""Step 1: naive generation, NO KV cache. Every step re-runs the full sequence.
This is the slow baseline that every later step must beat."""
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT = "Explain how a GPU executes a matrix multiplication."
NEW_TOKENS = 128

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()

@torch.inference_mode()
def generate_naive(prompt, n):
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    prompt_len = ids.shape[1]
    torch.cuda.synchronize(); t0 = time.perf_counter()
    first = None
    for i in range(n):
        logits = model(ids, use_cache=False).logits[:, -1, :]   # full recompute
        nxt = logits.argmax(-1, keepdim=True)                     # greedy
        ids = torch.cat([ids, nxt], dim=1)
        if i == 0:
            torch.cuda.synchronize(); first = time.perf_counter() - t0
        if nxt.item() == tok.eos_token_id:
            break
    torch.cuda.synchronize(); total = time.perf_counter() - t0
    gen = ids.shape[1] - prompt_len
    return tok.decode(ids[0, prompt_len:]), gen, first, total

generate_naive("warmup", 4)  # CUDA warmup
text, gen, ttft, total = generate_naive(PROMPT, NEW_TOKENS)
print(text, "\n" + "-" * 60)
print(f"tokens: {gen} | TTFT: {ttft*1000:.1f} ms | total: {total:.2f} s | {gen/total:.1f} tok/s")
print(f"peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
