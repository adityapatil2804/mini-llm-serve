"""Why is our decode slow? Measures GPU-busy time vs wall time per decode step."""
import time, torch
from torch.profiler import profile, ProfilerActivity
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import MiniQwen2

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
eng = MiniQwen2(hf)
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)

cache = eng.new_cache()
ids = tok("Hello world, this is a test prompt.", return_tensors="pt").input_ids.cuda()[0]
nxt = eng.forward(ids, cache)[-1].argmax().view(1)
for _ in range(10): nxt = eng.forward(nxt, cache)[-1].argmax().view(1)   # warmup

N = 50
torch.cuda.synchronize(); t0 = time.perf_counter()
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for _ in range(N): nxt = eng.forward(nxt, cache)[-1].argmax().view(1)
torch.cuda.synchronize(); wall = (time.perf_counter() - t0) / N * 1000

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(5): nxt = eng.forward(nxt, cache)[-1].argmax().view(1)
    torch.cuda.synchronize()
ev = prof.key_averages()
gpu_us = sum(x.self_device_time_total for x in ev) / 5
kernels = sum(x.count for x in ev if x.device_type == torch.autograd.DeviceType.CUDA) / 5

weights_gb = sum(p.numel() * p.element_size() for p in hf.parameters()) / 1e9
print(f"wall per decode step : {wall:.1f} ms  ({1000/wall:.1f} tok/s)")
print(f"GPU busy per step    : {gpu_us/1000:.1f} ms  -> GPU idle {100*(1-gpu_us/1000/wall):.0f}% of the time")
print(f"kernel launches/step : {kernels:.0f}")
print(f"ceiling (weights {weights_gb:.2f} GB / ~256 GB/s): ~{256/weights_gb:.0f} tok/s")
print(ev.table(sort_by="self_cpu_time_total", row_limit=12))
