"""Mini-LLM engine, step 2: our own Qwen2 forward pass + our own KV cache.
Weights are borrowed from the HF model; all compute (RMSNorm, RoPE, GQA attention,
SwiGLU MLP, cache management) is ours."""
import torch
import torch.nn.functional as F


class KVCache:
    """Preallocated contiguous cache: [layers, kv_heads, max_seq, head_dim] (batch=1).
    Step 3 replaces this with a paged block cache."""
    def __init__(self, n_layers, n_kv_heads, head_dim, max_seq, dtype, device):
        shape = (n_layers, n_kv_heads, max_seq, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)
        self.max_seq = max_seq
        self.len = 0  # tokens currently stored

    def nbytes(self):
        return self.k.numel() * self.k.element_size() * 2


class MiniQwen2:
    def __init__(self, hf_model, max_seq=4096):
        cfg = hf_model.config
        self.m = hf_model.model
        self.lm_head = hf_model.lm_head.weight
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.n_rep = self.n_heads // self.n_kv
        self.eps = cfg.rms_norm_eps
        self.dtype = self.lm_head.dtype
        self.device = self.lm_head.device
        self.max_seq = max_seq
        # RoPE tables (computed in fp32, like HF)
        # transformers v5 moved rope_theta into cfg.rope_parameters
        rp = getattr(cfg, "rope_parameters", None) or {}
        theta = rp.get("rope_theta") or getattr(cfg, "rope_theta", None) or 1e6
        inv = 1.0 / (theta **(torch.arange(0, self.head_dim, 2, device=self.device).float() / self.head_dim))
        freqs = torch.outer(torch.arange(max_seq, device=self.device).float(), inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos, self.sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def new_cache(self):
        return KVCache(self.n_layers, self.n_kv, self.head_dim, self.max_seq, self.dtype, self.device)

    def rmsnorm(self, x, w):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return w * xf.to(x.dtype)

    @staticmethod
    def rotate_half(x):
        d = x.shape[-1] // 2
        return torch.cat([-x[..., d:], x[..., :d]], dim=-1)

    def rope(self, x, pos):  # x: [heads, T, hd]
        cos, sin = self.cos[pos], self.sin[pos]
        return x * cos + self.rotate_half(x) * sin

    @torch.inference_mode()
    def forward(self, ids, cache):
        """ids: 1-D LongTensor of new tokens. Appends their K/V to the cache,
        returns logits for every new position: [T, vocab]."""
        T, start = ids.shape[0], cache.len
        end = start + T
        assert end <= cache.max_seq, "KV cache full"
        pos = torch.arange(start, end, device=self.device)
        x = self.m.embed_tokens.weight[ids]  # [T, hidden]

        # causal mask only needed when T>1 (prefill / chunked prefill)
        mask = None
        if T > 1:
            mask = torch.arange(end, device=self.device)[None, :] <= pos[:, None]  # [T, end]

        for i, layer in enumerate(self.m.layers):
            a = layer.self_attn
            h = self.rmsnorm(x, layer.input_layernorm.weight)
            q = F.linear(h, a.q_proj.weight, a.q_proj.bias).view(T, self.n_heads, self.head_dim).transpose(0, 1)
            k = F.linear(h, a.k_proj.weight, a.k_proj.bias).view(T, self.n_kv, self.head_dim).transpose(0, 1)
            v = F.linear(h, a.v_proj.weight, a.v_proj.bias).view(T, self.n_kv, self.head_dim).transpose(0, 1)
            q, k = self.rope(q, pos), self.rope(k, pos)

            cache.k[i, :, start:end] = k          # write new K/V
            cache.v[i, :, start:end] = v
            K = cache.k[i, :, :end].repeat_interleave(self.n_rep, dim=0)  # GQA -> all heads
            V = cache.v[i, :, :end].repeat_interleave(self.n_rep, dim=0)

            o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)  # [heads, T, hd]
            o = o.transpose(0, 1).reshape(T, -1)
            x = x + F.linear(o, a.o_proj.weight)

            mlp = layer.mlp
            h = self.rmsnorm(x, layer.post_attention_layernorm.weight)
            x = x + F.linear(F.silu(F.linear(h, mlp.gate_proj.weight)) * F.linear(h, mlp.up_proj.weight),
                             mlp.down_proj.weight)

        cache.len = end
        x = self.rmsnorm(x, self.m.norm.weight)
        return F.linear(x, self.lm_head)

    def generate(self, ids, n, eos=None):
        """Greedy. Returns (new_token_ids, ttft_s, total_s)."""
        import time
        cache = self.new_cache()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        logits = self.forward(ids, cache)              # prefill
        nxt = logits[-1].argmax()
        torch.cuda.synchronize(); ttft = time.perf_counter() - t0
        out = [nxt.item()]
        for _ in range(n - 1):                         # decode: 1 token per step
            if eos is not None and out[-1] == eos:
                break
            logits = self.forward(nxt.view(1), cache)
            nxt = logits[-1].argmax()
            out.append(nxt.item())
        torch.cuda.synchronize()
        return out, ttft, time.perf_counter() - t0
