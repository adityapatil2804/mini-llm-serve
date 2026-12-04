"""Step 3: static-shape decode step + CUDA graph.
- QKV fused into 1 matmul, gate+up fused into 1 matmul  (fewer launches)
- GQA without repeat_interleave: q viewed as [kv_heads, n_rep] (no KV copies)
- attention over the fixed-size cache with a length mask -> static shapes -> graphable
- token, position and history live on the GPU: the decode loop is pure g.replay(), zero syncs
"""
import time, torch
import torch.nn.functional as F


class GraphDecoder:
    def __init__(self, eng, max_seq=2048):
        self.e = e = eng
        dev, dt = e.device, e.dtype
        self.max_seq = max_seq
        self.cache = e.new_cache()
        assert self.cache.max_seq >= max_seq
        # fused weights (one-time copy, ~1.5 GB extra VRAM)
        self.W = []
        for L in e.m.layers:
            a, m = L.self_attn, L.mlp
            self.W.append(dict(
                ln1=L.input_layernorm.weight, ln2=L.post_attention_layernorm.weight,
                qkv_w=torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], 0),
                qkv_b=torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias], 0),
                o=a.o_proj.weight,
                gu=torch.cat([m.gate_proj.weight, m.up_proj.weight], 0),
                down=m.down_proj.weight))
        self.q_dim = e.n_heads * e.head_dim
        self.kv_dim = e.n_kv * e.head_dim
        self.ffn = e.m.layers[0].mlp.gate_proj.weight.shape[0]
        # static GPU state
        self.tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.hist = torch.zeros(max_seq + 1, dtype=torch.long, device=dev)
        self.ar = torch.arange(max_seq, device=dev)
        self.graph = None

    def _step(self):
        e, hd, nkv, nrep = self.e, self.e.head_dim, self.e.n_kv, self.e.n_rep
        S = self.max_seq
        x = e.m.embed_tokens.weight[self.tok]                      # [1, hidden]
        cos, sin = e.cos[self.pos], e.sin[self.pos]                # [1, hd]
        mask = (self.ar <= self.pos).view(1, 1, 1, S)              # attend to 0..pos
        for i, w in enumerate(self.W):
            h = e.rmsnorm(x, w["ln1"])
            qkv = F.linear(h, w["qkv_w"], w["qkv_b"])
            q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], -1)
            q = q.view(e.n_heads, 1, hd); k = k.view(nkv, 1, hd); v = v.view(nkv, 1, hd)
            q = q * cos + e.rotate_half(q) * sin
            k = k * cos + e.rotate_half(k) * sin
            Kc, Vc = self.cache.k[i, :, :S], self.cache.v[i, :, :S]   # [kv, S, hd] views
            Kc.index_copy_(1, self.pos, k); Vc.index_copy_(1, self.pos, v)
            # GQA trick: the n_rep query heads sharing a kv head become n_rep "query rows"
            o = F.scaled_dot_product_attention(q.view(1, nkv, nrep, hd), Kc[None], Vc[None], attn_mask=mask)
            x = x + F.linear(o.reshape(1, -1), w["o"])
            h = e.rmsnorm(x, w["ln2"])
            g, u = F.linear(h, w["gu"]).split(self.ffn, -1)
            x = x + F.linear(F.silu(g) * u, w["down"])
        x = e.rmsnorm(x, e.m.norm.weight)
        nxt = F.linear(x, e.lm_head).argmax(-1)                     # [1]
        self.pos.add_(1)
        self.tok.copy_(nxt)
        self.hist.index_copy_(0, self.pos, nxt)

    @torch.inference_mode()
    def capture(self):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.pos.zero_(); self._step()   # warmup (writes junk at pos 0..; prefill overwrites)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()

    @torch.inference_mode()
    def generate(self, ids, n, use_graph=True):
        """ids: 1-D prompt. Returns (tokens, ttft_s, total_s). Fixed length (no EOS) for benchmarking."""
        L = ids.shape[0]
        assert L + n <= self.max_seq
        self.cache.len = 0
        torch.cuda.synchronize(); t0 = time.perf_counter()
        first = self.e.forward(ids, self.cache)[-1].argmax().view(1)   # prefill (eager)
        self.tok.copy_(first); self.pos.fill_(L)
        torch.cuda.synchronize(); ttft = time.perf_counter() - t0
        for _ in range(n - 1):
            self.graph.replay() if use_graph else self._step()
        torch.cuda.synchronize(); total = time.perf_counter() - t0
        out = [first.item()] + self.hist[L + 1:L + n].tolist()
        return out, ttft, total
