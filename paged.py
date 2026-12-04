"""Step 4: paged KV cache + continuous batching (+ bucketed CUDA graphs).

KV pool   : one big tensor per layer, [num_slots, kv_heads, head_dim]; slot = block*BS + offset.
Blocks    : fixed-size (16 tokens). Each request owns a block table (list of block ids).
            Block 0 is a reserved garbage block used by padded batch rows.
Prefill   : per request, eager (attention over its own prompt), K/V scattered into its blocks.
Decode    : ONE batched step for all running requests. K/V gathered through block tables,
            masked by each request's length. Graphs captured per (batch bucket, context bucket).
Scheduler : continuous batching -- finished requests leave and waiting ones join every step.
Limits (fixed in later steps): full block reservation up front (no preemption); the gather
copies K/V (step 6 replaces it with a Triton paged-attention kernel); prefill is not batched.
"""
import math, time, torch
from collections import deque
import torch.nn.functional as F


class Request:
    def __init__(self, rid, prompt_ids, max_new):
        self.id, self.prompt, self.max_new = rid, list(prompt_ids), max_new
        self.out, self.blocks = [], []
        self.t_first = self.t_done = None
        self.t_arrive = 0.0


class PagedEngine:
    def __init__(self, eng, block_size=16, kv_gb=1.0, max_batch=16, max_ctx=2048, free_unfused=True):
        self.e = e = eng
        dev, dt = e.device, e.dtype
        self.bs, self.max_ctx, self.max_batch = block_size, max_ctx, max_batch
        assert max_ctx % block_size == 0 and max_ctx <= e.max_seq
        self.nb_max = max_ctx // block_size
        slot_bytes = e.n_layers * 2 * e.n_kv * e.head_dim * e.lm_head.element_size()
        self.num_blocks = int(kv_gb * 1e9 // (slot_bytes * block_size))
        S = self.num_blocks * block_size
        self.k_pool = torch.zeros(e.n_layers, S, e.n_kv, e.head_dim, dtype=dt, device=dev)
        self.v_pool = torch.zeros_like(self.k_pool)
        self.free = list(range(1, self.num_blocks))  # block 0 = garbage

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
        self.q_dim, self.kv_dim = e.n_heads * e.head_dim, e.n_kv * e.head_dim
        self.ffn = e.m.layers[0].mlp.gate_proj.weight.shape[0]
        if free_unfused:  # drop HF's unfused copies (~1.5 GB). MiniQwen2.forward is unusable after this.
            for L in e.m.layers:
                for lin in (L.self_attn.q_proj, L.self_attn.k_proj, L.self_attn.v_proj,
                            L.mlp.gate_proj, L.mlp.up_proj):
                    lin.weight.data = torch.empty(0, dtype=dt, device=dev)
                    if lin.bias is not None:
                        lin.bias.data = torch.empty(0, dtype=dt, device=dev)
            torch.cuda.empty_cache()

        self.b_buckets = sorted({b for b in (1, 2, 4, 8, 16, 32, 64) if b < max_batch} | {max_batch})
        self.c_buckets = sorted({c for c in (256, 512, 1024, 2048, 4096) if c < max_ctx} | {max_ctx})
        Bm = max_batch
        self.tok = torch.zeros(Bm, dtype=torch.long, device=dev)
        self.pos = torch.zeros(Bm, dtype=torch.long, device=dev)
        self.slot_map = torch.zeros(Bm, dtype=torch.long, device=dev)
        self.btab = torch.zeros(Bm, self.nb_max, dtype=torch.long, device=dev)
        self.out = torch.zeros(Bm, dtype=torch.long, device=dev)
        self.ar = torch.arange(max_ctx, device=dev)
        self.ar_bs = torch.arange(block_size, device=dev)
        self.graphs = {}

    # ------------------------------------------------------------------ kernels
    def _attn_ffn(self, x, w, attn_fn):
        e = self.e
        h = e.rmsnorm(x, w["ln1"])
        q, k, v = F.linear(h, w["qkv_w"], w["qkv_b"]).split([self.q_dim, self.kv_dim, self.kv_dim], -1)
        x = x + F.linear(attn_fn(q, k, v), w["o"])
        h = e.rmsnorm(x, w["ln2"])
        g, u = F.linear(h, w["gu"]).split(self.ffn, -1)
        return x + F.linear(F.silu(g) * u, w["down"])

    @torch.inference_mode()
    def _prefill(self, r):
        e, hd, nkv = self.e, self.e.head_dim, self.e.n_kv
        T = len(r.prompt)
        ids = torch.tensor(r.prompt, device=e.device)
        p = torch.arange(T)
        slots = (torch.tensor(r.blocks)[p // self.bs] * self.bs + p % self.bs).to(e.device)
        cos, sin = e.cos[:T, None, :], e.sin[:T, None, :]
        x = e.m.embed_tokens.weight[ids]
        for i, w in enumerate(self.W):
            def attn(q, k, v, i=i):
                q, k, v = q.view(T, e.n_heads, hd), k.view(T, nkv, hd), v.view(T, nkv, hd)
                q = q * cos + e.rotate_half(q) * sin
                k = k * cos + e.rotate_half(k) * sin
                self.k_pool[i].index_copy_(0, slots, k)
                self.v_pool[i].index_copy_(0, slots, v)
                K = k.transpose(0, 1).repeat_interleave(e.n_rep, 0)   # prompt-local, cheap
                V = v.transpose(0, 1).repeat_interleave(e.n_rep, 0)
                o = F.scaled_dot_product_attention(q.transpose(0, 1), K, V, is_causal=True)
                return o.transpose(0, 1).reshape(T, -1)
            x = self._attn_ffn(x, w, attn)
        x = e.rmsnorm(x[-1:], e.m.norm.weight)
        return F.linear(x, e.lm_head).argmax(-1).item()

    def _decode(self, B, C):
        """Static-shape batched decode over static buffers [:B]. Graph-capturable."""
        e, hd, nkv, nrep = self.e, self.e.head_dim, self.e.n_kv, self.e.n_rep
        tok, pos, sm = self.tok[:B], self.pos[:B], self.slot_map[:B]
        bt = self.btab[:B, :C // self.bs]
        slots = (bt[:, :, None] * self.bs + self.ar_bs).reshape(B, C)       # logical pos -> slot
        mask = (self.ar[:C][None, :] <= pos[:, None]).view(B, 1, 1, C)
        cos, sin = e.cos[pos][:, None, :], e.sin[pos][:, None, :]
        x = e.m.embed_tokens.weight[tok]
        for i, w in enumerate(self.W):
            def attn(q, k, v, i=i):
                q, k, v = q.view(B, e.n_heads, hd), k.view(B, nkv, hd), v.view(B, nkv, hd)
                q = q * cos + e.rotate_half(q) * sin
                k = k * cos + e.rotate_half(k) * sin
                kp, vp = self.k_pool[i], self.v_pool[i]
                kp.index_copy_(0, sm, k); vp.index_copy_(0, sm, v)
                K = kp[slots].transpose(1, 2)                               # [B, nkv, C, hd]
                V = vp[slots].transpose(1, 2)
                o = F.scaled_dot_product_attention(q.view(B, nkv, nrep, hd), K, V, attn_mask=mask)
                return o.reshape(B, -1)
            x = self._attn_ffn(x, w, attn)
        x = e.rmsnorm(x, e.m.norm.weight)
        self.out[:B].copy_(F.linear(x, e.lm_head).argmax(-1))

    @torch.inference_mode()
    def capture(self):
        pool = torch.cuda.graph_pool_handle()
        for B in reversed(self.b_buckets):
            for C in reversed(self.c_buckets):
                for t in (self.tok, self.pos, self.slot_map, self.btab): t.zero_()
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2): self._decode(B, C)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self._decode(B, C)
                self.graphs[(B, C)] = g
        torch.cuda.synchronize()

    # ------------------------------------------------------------------ scheduler
    @torch.inference_mode()
    def run(self, requests, max_batch=None, use_graph=True, eos=None, static=False):
        """Serve Requests (each may have .t_arrive, seconds after start). Returns wall time (s).
        static=False: continuous batching (join/leave every step).
        static=True : classic static batching (a new batch starts only when the current one is empty)."""
        max_batch = max_batch or self.max_batch
        assert max_batch <= self.max_batch
        waiting = deque(sorted(requests, key=lambda r: r.t_arrive))
        running = []
        torch.cuda.synchronize(); t0 = time.perf_counter()
        while waiting or running:
            now = time.perf_counter() - t0
            if not running and waiting and waiting[0].t_arrive > now:      # idle: wait for next arrival
                time.sleep(waiting[0].t_arrive - now)
            can_admit = (not static) or (not running)
            while can_admit and waiting and len(running) < max_batch \
                    and waiting[0].t_arrive <= time.perf_counter() - t0:
                r = waiting[0]
                total = len(r.prompt) + r.max_new
                assert total <= self.max_ctx, f"request {r.id} longer than max_ctx"
                need = math.ceil(total / self.bs)
                if need > len(self.free):
                    break
                waiting.popleft()
                r.blocks = [self.free.pop() for _ in range(need)]
                r.out = [self._prefill(r)]
                r.t_first = time.perf_counter() - t0
                if len(r.out) >= r.max_new or r.out[-1] == eos:
                    self._finish(r, t0)
                else:
                    running.append(r)
            if not running:
                w = waiting[0] if waiting else None
                if w and w.t_arrive <= time.perf_counter() - t0 \
                        and math.ceil((len(w.prompt) + w.max_new) / self.bs) > len(self.free):
                    raise RuntimeError("not enough KV blocks for a single request")
                continue
            # one batched decode step for every running request
            B = len(running)
            self.max_seen_batch = max(getattr(self, "max_seen_batch", 0), B)
            Bb = next(b for b in self.b_buckets if b >= B)
            pos = [len(r.prompt) + len(r.out) - 1 for r in running]    # position of the token we feed
            C = next(c for c in self.c_buckets if c > max(pos))
            pad = Bb - B
            self.tok[:Bb].copy_(torch.tensor([r.out[-1] for r in running] + [0] * pad))
            self.pos[:Bb].copy_(torch.tensor(pos + [0] * pad))
            self.slot_map[:Bb].copy_(torch.tensor(
                [r.blocks[p // self.bs] * self.bs + p % self.bs for r, p in zip(running, pos)] + [0] * pad))
            bt = torch.zeros(Bb, self.nb_max, dtype=torch.long)
            for j, r in enumerate(running):
                bt[j, :len(r.blocks)] = torch.tensor(r.blocks)
            self.btab[:Bb].copy_(bt)
            if use_graph:
                self.graphs[(Bb, C)].replay()
            else:
                self._decode(Bb, C)
            nxt = self.out[:B].tolist()                                   # one sync per step
            still = []
            for r, t in zip(running, nxt):
                r.out.append(t)
                if len(r.out) >= r.max_new or t == eos:
                    self._finish(r, t0)
                else:
                    still.append(r)
            running = still
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def _finish(self, r, t0):
        r.t_done = time.perf_counter() - t0
        self.free.extend(r.blocks); r.blocks = []
