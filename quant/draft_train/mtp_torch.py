#!/usr/bin/env python3
"""Torch mirror of the nord MTP draft head (engine/nord/forward.c
mtp_forward + layer_attn + layer_ffn + hc_mix/hc_combine), for LoRA
adaptation on pre-dumped hidden rows (HIDDEN_DUMP.md).

Weights come from the pack: nord-mtp-h4s300.gguf (blk.40.* + nextn.*,
Q8_0/Q4_0/F32) plus an aux npz with token embeddings and draft_out rows
extracted from trunk-slim.gguf (output.weight rows listed in
nord-draft-vocab.bin; see extract_aux() -- run it where the pack lives).

Fidelity notes: the engine quantizes activations per matmul and keeps KV
in fp16; this mirror is plain fp32/bf16 math on dequantized weights. That
is the standard LoRA-training approximation -- acceptance measured here is
offline acceptance against dumped target tokens, and the merged head still
has to pass the on-device sweep gate. Router top-8 selection and weights
follow layer_ffn exactly (softmax over all 256, top-8, renormalize).
"""
import json
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

E, HC, HE, LR = 2048, 4, 8192, 256
H, HKV, D = 16, 2, 256
NE, KU, FF = 256, 8, 512
EPS = 1e-6
ROPE_DIMS, ROPE_BASE = 64, 1e7

# ---------------------------------------------------------------- gguf io

def _gguf_tensors(path):
    d = open(path, "rb").read()
    magic, ver, nt, nkv = struct.unpack_from("<IIQQ", d, 0)
    assert magic == 0x46554747
    off = 24

    def s(off):
        n, = struct.unpack_from("<Q", d, off)
        return d[off + 8:off + 8 + n].decode("utf-8", "replace"), off + 8 + n

    types = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    align = 32
    for _ in range(nkv):
        k, off = s(off)
        t, = struct.unpack_from("<I", d, off)
        off += 4
        if t == 8:
            _, off = s(off)
        elif t == 9:
            et, n = struct.unpack_from("<IQ", d, off)
            off += 12
            if et == 8:
                for _ in range(n):
                    _, off = s(off)
            else:
                off += types[et] * n
        else:
            if k == "general.alignment":
                align, = struct.unpack_from("<I", d, off)
            off += types[t]
    tensors = {}
    for _ in range(nt):
        name, off = s(off)
        nd, = struct.unpack_from("<I", d, off)
        off += 4
        dims = struct.unpack_from("<%dQ" % nd, d, off)
        off += 8 * nd
        ty, offset = struct.unpack_from("<IQ", d, off)
        off += 12
        tensors[name] = (dims, ty, offset)
    data_start = (off + align - 1) // align * align
    return d, tensors, data_start


def _deq_q8_0(raw, rows, cols):
    nb = cols // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
    scale = b[:, :, :2].copy().view(np.float16).astype(np.float32)[:, :, 0]
    q = b[:, :, 2:].astype(np.int8).astype(np.float32)
    return (q * scale[:, :, None]).reshape(rows, cols)


def _deq_q4_0(raw, rows, cols):
    nb = cols // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 18)
    scale = b[:, :, :2].copy().view(np.float16).astype(np.float32)[:, :, 0]
    q = b[:, :, 2:]
    lo = (q & 0x0F).astype(np.float32) - 8
    hi = (q >> 4).astype(np.float32) - 8
    x = np.concatenate([lo, hi], axis=2)
    return (x * scale[:, :, None]).reshape(rows, cols)


def load_tensor(d, tensors, data_start, name):
    """Return float32 ndarray in gguf dim order (ne[0] fastest)."""
    dims, ty, offset = tensors[name]
    n = int(np.prod(dims))
    if ty == 0:
        arr = np.frombuffer(d, dtype=np.float32, count=n,
                            offset=data_start + offset)
        return arr.reshape(dims[::-1]).copy()
    cols = dims[0]
    rows = n // cols
    if ty == 8:
        rb = cols // 32 * 34
        raw = d[data_start + offset:data_start + offset + rb * rows]
        return _deq_q8_0(raw, rows, cols).reshape(dims[::-1])
    if ty == 2:
        rb = cols // 32 * 18
        raw = d[data_start + offset:data_start + offset + rb * rows]
        return _deq_q4_0(raw, rows, cols).reshape(dims[::-1])
    raise ValueError(f"{name}: ggml type {ty} not supported (want F32/Q8_0/Q4_0)")


def extract_aux(pack_dir, out_npz):
    """token_embd + draft_out rows from trunk-slim.gguf -> fp16 npz.
    Run where the pack is; the trainer only needs the npz."""
    import os
    d, tensors, ds = _gguf_tensors(os.path.join(pack_dir, "trunk-slim.gguf"))
    emb = load_tensor(d, tensors, ds, "token_embd.weight")
    out = load_tensor(d, tensors, ds, "output.weight")
    draft_ids = np.fromfile(os.path.join(pack_dir, "nord-draft-vocab.bin"),
                            dtype=np.int32)
    np.savez(out_npz, emb=emb.astype(np.float16),
             draft_out=out[draft_ids].astype(np.float16),
             draft_ids=draft_ids)
    return {"emb": emb.shape, "draft_out": (len(draft_ids), E)}


# ---------------------------------------------------------------- module

class LoRALinear(nn.Module):
    """Frozen base weight (out,in) + optional LoRA A/B. Base stored bf16."""

    def __init__(self, weight, rank=0, alpha=32.0):
        super().__init__()
        self.register_buffer("w", torch.as_tensor(weight, dtype=torch.bfloat16))
        self.rank = rank
        if rank:
            out_f, in_f = weight.shape
            self.lora_a = nn.Parameter(torch.randn(rank, in_f) * 0.01)
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank))
            self.scale = alpha / rank

    def forward(self, x):
        y = F.linear(x.to(torch.bfloat16), self.w).float()
        if self.rank:
            y = y + (x @ self.lora_a.T @ self.lora_b.T) * self.scale
        return y

    def merged(self):
        w = self.w.float()
        if self.rank:
            w = w + (self.lora_b @ self.lora_a) * self.scale
        return w


def rms(x, w=None):
    sc = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
    y = x.float() * sc
    return y * w if w is not None else y


class MTPHead(nn.Module):
    def __init__(self, mtp_gguf, aux_npz, rank=16, lora_targets=("attn", "eh", "shared")):
        super().__init__()
        d, tensors, ds = _gguf_tensors(mtp_gguf)

        def T(name):
            return load_tensor(d, tensors, ds, name)

        def lin(name, target):
            return LoRALinear(T(name), rank if target in lora_targets else 0)

        p = "blk.40."
        self.eh = lin(p + "nextn.eh_proj.weight", "eh")
        self.register_buffer("enorm", torch.as_tensor(T(p + "nextn.enorm.weight")))
        self.register_buffer("hnorm", torch.as_tensor(T(p + "nextn.hnorm.weight")))
        self.wq = lin(p + "attn_q.weight", "attn")
        self.wk = lin(p + "attn_k.weight", "attn")
        self.wv = lin(p + "attn_v.weight", "attn")
        self.wo = lin(p + "attn_output.weight", "attn")
        self.register_buffer("q_norm", torch.as_tensor(T(p + "attn_q_norm.weight")))
        self.register_buffer("k_norm", torch.as_tensor(T(p + "attn_k_norm.weight")))
        self.register_buffer("router", torch.as_tensor(T(p + "ffn_gate_inp.weight")))
        self.register_buffer("shexp_gate_inp",
                             torch.as_tensor(T(p + "ffn_gate_inp_shexp.weight")))
        self.sh_gate = lin(p + "ffn_gate_shexp.weight", "shared")
        self.sh_up = lin(p + "ffn_up_shexp.weight", "shared")
        self.sh_down = lin(p + "ffn_down_shexp.weight", "shared")
        # experts: gguf dims (E,FF,NE) -> array (NE,FF,E); down (FF,E,NE)->(NE,E,FF)
        for nm, attr in [("ffn_gate_exps", "e_gate"), ("ffn_up_exps", "e_up"),
                         ("ffn_down_exps", "e_down")]:
            arr = T(p + nm + ".weight")  # (NE, out, in)
            self.register_buffer(attr, torch.as_tensor(arr, dtype=torch.bfloat16))
        self.hc = {}
        for stage in ("attn", "ffn"):
            self.register_buffer(f"hc_{stage}_norm",
                                 torch.as_tensor(T(p + f"hc_{stage}_norm.weight")))
            self.hc[stage] = (
                LoRALinear(T(p + f"hc_{stage}_down_inject.weight")),
                LoRALinear(T(p + f"hc_{stage}_up.weight")))
        self.register_buffer("head_norm",
                             torch.as_tensor(T(p + "nextn.hc_head_norm.weight")))
        self.head_down = LoRALinear(T(p + "nextn.hc_head_down.weight"))
        self.head_up = LoRALinear(T(p + "nextn.hc_head_up.weight"))
        aux = np.load(aux_npz)
        self.register_buffer("emb", torch.as_tensor(aux["emb"]))
        self.register_buffer("draft_out", torch.as_tensor(aux["draft_out"]).to(torch.bfloat16))
        self.register_buffer("draft_ids",
                             torch.as_tensor(aux["draft_ids"].astype(np.int64)))
        # draft_id -> row, -1 if token not in draft vocab
        pos = torch.full((248320,), -1, dtype=torch.long)
        pos[self.draft_ids] = torch.arange(len(self.draft_ids))
        self.register_buffer("draft_pos", pos)

    def hc_mix(self, res, normw, down, up, has_inject=True):
        """res [N,HC,E] -> mixed [N,E], inject [N,HC] (forward.c hc_mix)."""
        xn = rms(res, normw.view(HC, E))                    # [N,HC,E]
        lo = down(xn.reshape(-1, HE)) / HC                  # [N,260|256]
        inject = lo[:, LR:LR + HC] if has_inject else None
        gate = up(F.silu(lo[:, :LR]))                       # [N,HE]
        mixed = (xn * torch.sigmoid(gate.view(-1, HC, E))).mean(1)
        return mixed, inject

    @staticmethod
    def hc_combine(res, blk, inject):
        w = 2.0 * torch.sigmoid(inject)                     # [N,HC]
        return res + blk.unsqueeze(1) * w.unsqueeze(-1)

    def attn(self, x, pos0, kv=None):
        """x [N,E] -> [N,E]; kv = (k,v) cache [T,HKV,D] or None.
        Returns (out, new_kv). Causal within the block."""
        N = x.shape[0]
        q = self.wq(x).view(N, H, 2 * D)
        qn = rms(q[:, :, :D], self.q_norm)
        gate = q[:, :, D:]
        k = rms(self.wk(x).view(N, HKV, D), self.k_norm)
        v = self.wv(x).view(N, HKV, D)
        pos = torch.arange(pos0, pos0 + N, device=x.device)
        qn = self._rope(qn, pos)
        k = self._rope(k, pos)
        if kv is not None:
            k = torch.cat([kv[0], k], 0)
            v = torch.cat([kv[1], v], 0)
        T = k.shape[0]
        # GQA: head h -> kv head h//8
        kk = k.repeat_interleave(H // HKV, dim=1)           # [T,H,D]
        vv = v.repeat_interleave(H // HKV, dim=1)
        scores = torch.einsum("nhd,thd->nht", qn, kk) / (D ** 0.5)
        mask = torch.arange(T, device=x.device)[None, None, :] > pos[:, None, None]
        scores = scores.masked_fill(mask, float("-inf"))
        att = torch.softmax(scores.float(), dim=-1)
        acc = torch.einsum("nht,thd->nhd", att, vv.float())
        acc = acc * torch.sigmoid(gate)
        return self.wo(acc.reshape(N, H * D)), (k, v)

    @staticmethod
    def _rope(x, pos):
        # x [N,H,D]; rotate first ROPE_DIMS dims, half-split pairs (forward.c rope)
        half = ROPE_DIMS // 2
        freqs = ROPE_BASE ** (-2.0 * torch.arange(half, device=x.device) / ROPE_DIMS)
        ang = pos.float()[:, None] * freqs[None, :]         # [N,half]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        x0, x1 = x[:, :, :half], x[:, :, half:ROPE_DIMS]
        rot = torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
        return torch.cat([rot, x[:, :, ROPE_DIMS:]], dim=-1)

    def ffn(self, x):
        """MoE FFN (layer_ffn): router top-8 + shared expert."""
        logits = x @ self.router.T                          # [N,NE] router (NE,E)
        probs = torch.softmax(logits.float(), dim=-1)
        wsel, sel = torch.topk(probs, KU, dim=-1)           # [N,KU]
        wsel = wsel / wsel.sum(-1, keepdim=True).clamp(min=6.103515625e-5)
        out = torch.zeros_like(x)
        # group tokens by expert; small N in training, loop is fine
        for e in range(NE):
            rows, slots = (sel == e).nonzero(as_tuple=True)
            if len(rows) == 0:
                continue
            xe = x[rows]
            h = F.silu(F.linear(xe.to(torch.bfloat16), self.e_gate[e]).float()) \
                * F.linear(xe.to(torch.bfloat16), self.e_up[e]).float()
            ye = F.linear(h.to(torch.bfloat16), self.e_down[e]).float()
            out.index_add_(0, rows, ye * wsel[rows, slots].unsqueeze(-1))
        shg = torch.sigmoid(x @ self.shexp_gate_inp)
        sh = self.sh_down(F.silu(self.sh_gate(x)) * self.sh_up(x))
        return out + sh * shg.unsqueeze(-1)

    def forward(self, tokens, hidden, pos0=0, kv=None, want_logits=True):
        """tokens [N] (token p), hidden [N,HC,E] (target row p-1).
        Returns (h_out [N,HC,E], logits [N,n_draft] or None, kv)."""
        e = self.emb[tokens].float()                        # [N,E]
        en = rms(e, self.enorm)                             # [N,E]
        hn = rms(hidden, self.hnorm.view(HC, E))            # [N,HC,E]
        cat = torch.cat([en.unsqueeze(1).expand(-1, HC, -1), hn], dim=-1)
        res = self.eh(cat.reshape(-1, 2 * E)).view(-1, HC, E)
        mixed, inject = self.hc_mix(res, self.hc_attn_norm, *self.hc["attn"])
        blk, kv = self.attn(mixed, pos0, kv)
        res = self.hc_combine(res, blk, inject)
        mixed, inject = self.hc_mix(res, self.hc_ffn_norm, *self.hc["ffn"])
        res = self.hc_combine(res, self.ffn(mixed), inject)
        logits = None
        if want_logits:
            mixed, _ = self.hc_mix(res, self.head_norm,
                                   self.head_down, self.head_up,
                                   has_inject=False)
            logits = F.linear(mixed.to(torch.bfloat16), self.draft_out).float()
        return res, logits, kv

    def draft_argmax(self, logits):
        return self.draft_ids[logits.argmax(-1)]


def acceptance(model, convs, device, depth=4, max_convs=None):
    """Offline acceptance on dumped conversations.

    convs: [{ids, mask, hidden [n,HC,E] fp16 numpy}] where hidden[i] is the
    target row at position i. Depth-1: anchor p (supervised token p+1)
    drafts from (token p, row p-1)... pairing per draft.c: mtp_forward
    pairs token p with row p-1 and predicts p+1. Chain: feed own draft
    token + own h_out, KV carried. Conditional acceptance per depth over
    supervised anchors whose chain reached that depth."""
    model.eval()
    reached = [0] * depth
    accepted = [0] * depth
    with torch.no_grad():
        for conv in convs[:max_convs]:
            ids, mask, hid = conv["ids"], conv["mask"], conv["hidden"]
            n = min(len(ids), len(hid) + 1)
            # prefill KV over all positions (teacher-forced pairing)
            toks = torch.tensor(ids[1:n], device=device)
            rows = torch.tensor(hid[:n - 1], device=device).float().view(-1, HC, E)
            _, logits, kv = model(toks, rows, pos0=1)
            pred1 = model.draft_argmax(logits).cpu().numpy()  # predicts ids[2:n+1]
            anchors = [p for p in range(1, n - 1) if mask[p + 1]]
            for p in anchors:
                # depth 1 from prefill logits at row index p-1
                if pred1[p - 1] != ids[p + 1]:
                    reached[0] += 1
                    continue
                reached[0] += 1
                accepted[0] += 1
                # chain depths 2..: need h_out at p; recompute single step
                # with cached KV truncated to p (positions 1..p)
                h_out, _, kvp = model(
                    torch.tensor([ids[p]], device=device),
                    torch.tensor(hid[p - 1:p], device=device).float().view(1, HC, E),
                    pos0=p, kv=(kv[0][:p], kv[1][:p]), want_logits=False)
                cur_tok, cur_h, cur_kv = ids[p + 1], h_out, kvp
                for d in range(1, depth):
                    if p + 1 + d >= n or not mask[p + 1 + d]:
                        break
                    reached[d] += 1
                    h_out, lg, cur_kv = model(
                        torch.tensor([cur_tok], device=device), cur_h,
                        pos0=p + d, kv=cur_kv)
                    cur_tok = int(model.draft_argmax(lg)[0])
                    cur_h = h_out
                    if cur_tok == ids[p + 1 + d]:
                        accepted[d] += 1
                    else:
                        break
    cond = [accepted[i] / reached[i] if reached[i] else 0.0 for i in range(depth)]
    surv, tok_pass = 1.0, 1.0
    for a in cond:
        surv *= a
        tok_pass += surv
    return {"reached": reached, "accepted": accepted, "cond_accept": cond,
            "tokens_per_pass": tok_pass}
