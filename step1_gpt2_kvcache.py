"""
Mini-vLLM — Step 1: GPT-2 forward pass written by hand + KV cache.
Run on Kaggle (GPU T4/P100):  !python step1_gpt2_kvcache.py
Only HF is used to download weights and to check our numbers.
"""
import time
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


class GPT2:
    def __init__(self, name="gpt2", device="cuda", dtype=torch.float32):
        hf = GPT2LMHeadModel.from_pretrained(name)
        self.cfg = hf.config
        self.w = {
            k: v.to(device, dtype)
            for k, v in hf.state_dict().items()
            if v.is_floating_point() and not k.endswith((".attn.bias", ".attn.masked_bias"))
        }
        self.L, self.H, self.D = self.cfg.n_layer, self.cfg.n_head, self.cfg.n_embd
        self.hd = self.D // self.H
        self.device = device

    def ln(self, x, p):
        return F.layer_norm(x, (self.D,), self.w[p + ".weight"], self.w[p + ".bias"],
                            eps=self.cfg.layer_norm_epsilon)

    def lin(self, x, p):  # GPT-2 uses Conv1D: weight is [in, out]
        return x @ self.w[p + ".weight"] + self.w[p + ".bias"]

    @torch.no_grad()
    def forward(self, ids, cache=None):
        """ids: [B, T]. cache: list of (k, v), each [B, H, S, hd], or None.
        Returns logits [B, T, vocab] and the updated cache."""
        B, T = ids.shape
        past = 0 if cache is None else cache[0][0].shape[2]
        pos = torch.arange(past, past + T, device=ids.device)
        x = self.w["transformer.wte.weight"][ids] + self.w["transformer.wpe.weight"][pos]

        # causal mask that accounts for cached tokens (True = may attend)
        mask = torch.ones(T, past + T, dtype=torch.bool, device=ids.device).tril(diagonal=past)

        new_cache = []
        for i in range(self.L):
            p = f"transformer.h.{i}."
            h = self.ln(x, p + "ln_1")
            q, k, v = self.lin(h, p + "attn.c_attn").split(self.D, dim=-1)
            q, k, v = (t.view(B, T, self.H, self.hd).transpose(1, 2) for t in (q, k, v))
            if cache is not None:
                k = torch.cat([cache[i][0], k], dim=2)
                v = torch.cat([cache[i][1], v], dim=2)
            new_cache.append((k, v))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + self.lin(a.transpose(1, 2).reshape(B, T, self.D), p + "attn.c_proj")
            h = self.ln(x, p + "ln_2")
            h = F.gelu(self.lin(h, p + "mlp.c_fc"), approximate="tanh")
            x = x + self.lin(h, p + "mlp.c_proj")

        x = self.ln(x, "transformer.ln_f")
        logits = x @ self.w["transformer.wte.weight"].T  # tied embeddings
        return logits, new_cache

    @torch.no_grad()
    def generate(self, ids, n_new, use_cache=True):
        """Greedy decoding."""
        if not use_cache:
            for _ in range(n_new):
                logits, _ = self.forward(ids)
                ids = torch.cat([ids, logits[:, -1:].argmax(-1)], dim=1)
            return ids
        logits, cache = self.forward(ids)                      # prefill
        nxt = logits[:, -1:].argmax(-1)
        out = [ids, nxt]
        for _ in range(n_new - 1):                             # decode, 1 token at a time
            logits, cache = self.forward(nxt, cache)
            nxt = logits[:, -1:].argmax(-1)
            out.append(nxt)
        return torch.cat(out, dim=1)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn):
    sync()
    t = time.perf_counter()
    r = fn()
    sync()
    return r, time.perf_counter() - t


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = tok("The key idea behind efficient LLM serving is", return_tensors="pt").input_ids.to(dev)

    ours = GPT2(device=dev)
    ref = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()

    # 1) correctness: logits must match HF
    with torch.no_grad():
        diff = (ours.forward(ids)[0] - ref(ids).logits).abs().max().item()
    print(f"max |logit diff| vs HF: {diff:.2e}  ->", "PASS" if diff < 1e-3 else "FAIL")

    # 2) cache correctness: cached and uncached generation must be identical
    a = ours.generate(ids, 30, use_cache=False)
    b = ours.generate(ids, 30, use_cache=True)
    print("cache == no-cache:", torch.equal(a, b))
    print("sample:", tok.decode(b[0]))

    # 3) speed
    N = 200
    ours.generate(ids, 5)  # warmup
    _, t_nc = timed(lambda: ours.generate(ids, N, use_cache=False))
    _, t_c = timed(lambda: ours.generate(ids, N, use_cache=True))
    _, t_hf = timed(lambda: ref.generate(ids, max_new_tokens=N, do_sample=False,
                                         pad_token_id=tok.eos_token_id))
    print(f"no cache : {N / t_nc:7.1f} tok/s")
    print(f"KV cache : {N / t_c:7.1f} tok/s  ({t_nc / t_c:.1f}x)")
    print(f"HF       : {N / t_hf:7.1f} tok/s")
