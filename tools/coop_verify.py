#!/usr/bin/env python3
"""Cooperative speculative decoding: phone drafts, partner verifies. PROTOTYPE.

Wave-3 idea (docs/REVOLUTION.md, "The phone computes alone"): the Note10+
drafts tokens cheaply (suffix / phrase / retrieval drafting are token-only;
an MTP head additionally needs the target hidden state, see below) and a
partner node on the LAN (the Pi host machine, or an optional Raspberry
Pi 5 8GB; runtime cooperation with thx is out of premise per the user,
2026-12-20 -- thx/Geekom are fine-tuning machines only) runs the target
model over
the draft rows and returns how many draft tokens are accepted plus the
correction/bonus token. Speculative decoding is exact *with respect to the
verifier's distribution* whatever the drafter is, so the phone's draft
quality only moves speed, never answers -- provided the acceptance rule
below is implemented faithfully and the verifier really is the model whose
answers we want (see EXACTNESS CAVEATS).

Everything in this file is a toy/mock or an estimate, NOT a measurement of
the real model:
  * ToyTarget / ToyDrafter are deterministic Markov distributions over a
    16-token vocabulary. They exist so the acceptance logic and the wire
    protocol can be tested end to end.
  * The mock server can sleep `--verify-ms` to simulate remote verify time
    and the client can sleep `--sim-rtt-ms` to simulate network RTT. Those
    are simulations of the latency model, not partner timings.
  * The latency model inputs (phone draft ~10 ms/pass, remote verify
    10-50 ms, RTT 0-50 ms, 2.25-4 tokens/pass) are wave-2 estimates.
    Phone-alone reference: ~11.5 tok/s estimated (196 ms/pass at
    2.25 tokens/pass).

Wire format
-----------
Length-prefixed JSON over TCP: 4-byte big-endian length + UTF-8 JSON object
(compact separators). JSON is for prototype clarity; a binary encoding of
the greedy request is ~100 B/pass (wave-2 estimate) and the JSON form
measures only a few hundred bytes -- either way bandwidth is noise and RTT
is the whole network cost. Message types:

  hello   {type, session_id, prompt_tokens, auth_token?,
           expected_verifier_model_id?}
  hello_ack {type, session_id, context_len, context_hash,
           verifier_model_id, verifier_quant_id, expert_k, tokenizer_id,
           exactness_scope}
  verify  {type, session_id, seq, context_len, context_hash,
           draft_tokens, draft_logprobs?, draft_distributions?,
           temperature, want_hidden?}
  verify_result {type, session_id, seq, accepted, next_token,
           next_kind ("correction"|"bonus"), target_logprobs?,
           next_hidden_b64?, verify_ms}
  error   {type, code, message}

`context_len`/`context_hash` pin the exact prefix the draft was made from;
the server keeps the session context (prompt + committed tokens) and
rejects a verify whose hash does not match, which forces a resync instead
of silently verifying against the wrong prefix (wrong KV/GDN state would
break exactness, not just speed). `seq` is a per-session counter so a
retried/duplicated request is detectable.

Acceptance (exact)
------------------
Greedy (temperature 0): accept draft tokens while each equals the target
argmax at its position; the first mismatch is replaced by that argmax
("correction"); if all match, emit the target argmax after the draft
("bonus"). Emitted per pass = accepted + 1, always >= 1.

Temperature > 0: speculative rejection sampling (Leviathan et al.). Draft
token x_i was sampled from q_i; target distribution at that position is
p_i. Accept x_i with probability min(1, p_i(x_i)/q_i(x_i)). On the first
rejection, sample the replacement from norm(max(0, p_i - q_i)) and stop.
If all draft tokens accept, sample the bonus from p_{K+1}. The emitted
sequence is distributed exactly as direct sampling from p, for ANY q --
but only if q_i is the distribution the draft token was actually sampled
from, after the same temperature/top-p/top-k transform the user asked for.

That last clause is the protocol's hard part at real vocab size. The
accept/reject coin needs only q_i(x_i) (`draft_logprobs`) and p_i(x_i)
(`target_logprobs`), but sampling the residual norm(max(0, p_i - q_i))
needs the FULL q_i (and p_i) distributions. At vocab 248,320, shipping
fp16 distributions is ~0.5 MB per draft row -- megabytes per pass, which
destroys the token-only economics. Real options, in order of preference:
  1. Greedy only (temperature 0): token-only, ~100 B/pass. Exact.
  2. Verifier recomputes q_i itself: it runs the same draft head
     (MTP/suffix/phrase state replicated server-side) so q never crosses
     the wire. Requires the draft head + its quantization to match.
  3. Ship full distributions: exact but bandwidth/RTT-prohibitive.
This prototype implements (1) and, over the toy 16-token vocab, (3) via
`draft_distributions`, so the rejection math is testable. It does not
pretend (3) scales.

EXACTNESS CAVEATS (what must match)
-----------------------------------
"Exact" means: identical output distribution to running the VERIFIER's
model directly. It does NOT automatically mean identical to the phone
pack. If the partner verifies with a Q8 GGUF (or BF16) while the phone pack is
NVQ2, the logits differ, argmax flips on near-ties, and the output is the
Q8 model's answer -- arguably closer to the original model, but not the
phone pack's answer, and gate comparisons against the phone pack will
show diffs. For phone-pack exactness the verifier must match: base
weights, quantization (same NVQ2 codebooks/scales, not just same bit
width), expert count k=8 and router behaviour, tokenizer/vocab, context
tokens and position ids, sampling transform (temperature/top-p/top-k/
min-p/penalties, applied identically to p and q), EOS/stop handling, and
recurrent/KV state precision (GDN state, KV dtype). Even then, different
kernels/hardware (CUDA vs NEON, fp16 vs fp32 accumulation) can flip
near-tie argmaxes: distribution-exact, not bit-exact. Decide up front
which model is ground truth; the hello handshake carries
verifier_model_id/quant_id/expert_k/tokenizer_id so a mismatch is loud,
not silent. The verifier must also roll back speculative state for
rejected rows (KV truncation AND GDN/recurrent state restore), or later
positions verify against polluted state.

MTP drafting caveat: an MTP head drafts from the target model's hidden
state. If verification is remote, the phone does not have the hidden state
for the correction/bonus token unless the server returns it
(`want_hidden` / `next_hidden_b64`: 2048 fp16 = 4 KB/pass, still small
next to RTT) or the phone runs its own full pass (196 ms -- defeats the
purpose). Token-only drafters (suffix/phrase/retrieval) need no hidden
state. Server-side drafting (partner drafts and verifies) needs nothing from
the phone but makes it a pure terminal.

Security: prototype only. Bind localhost by default; on a real network run
it inside the tailnet, keep the optional shared-secret check, and treat
the session id as an identifier, not authentication. Prompt tokens leave
the phone by design -- fine for a partner at home, a product decision otherwise.

Usage:
  python3 tools/coop_verify.py latency
  python3 tools/coop_verify.py demo --tokens 120 --verify-ms 30 --sim-rtt-ms 5
  python3 tools/coop_verify.py serve --port 8791 --verify-ms 30
  python3 tools/coop_verify.py client --port 8791 --tokens 120
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import random
import socket
import struct
import threading
import time
from dataclasses import dataclass, field

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 1 << 20  # prototype guard; real dists would exceed this


# --------------------------------------------------------------------------
# Small distribution helpers (stdlib only, lists of floats)
# --------------------------------------------------------------------------

def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def argmax(xs):
    return max(range(len(xs)), key=lambda i: xs[i])


def normalize(xs):
    s = sum(xs)
    if s <= 0:
        raise ValueError("cannot normalize a distribution with no mass")
    return [x / s for x in xs]


def sample_from(dist, rng):
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(dist):
        acc += p
        if r < acc:
            return i
    return len(dist) - 1  # fp rounding tail


def residual_dist(p, q):
    """norm(max(0, p - q)): the rejection-sampling replacement distribution."""
    return normalize([max(0.0, pi - qi) for pi, qi in zip(p, q)])


def context_hash(tokens):
    """Stable hash of a token-id prefix, for pinning draft to context."""
    h = hashlib.sha256()
    for t in tokens:
        h.update(struct.pack("<i", int(t)))
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------
# Exact acceptance logic (unit-testable, no I/O)
# --------------------------------------------------------------------------

@dataclass
class AcceptResult:
    accepted: int          # draft tokens kept (excludes next_token)
    next_token: int        # correction (first mismatch/rejection) or bonus
    next_kind: str         # "correction" | "bonus"

    @property
    def emitted(self):
        return self.accepted + 1


def greedy_accept(draft_tokens, target_dists):
    """target_dists[i] is p at draft position i; len == len(draft)+1.

    The last entry is the bonus distribution after the full draft.
    """
    if len(target_dists) != len(draft_tokens) + 1:
        raise ValueError("need len(draft)+1 target distributions")
    for i, tok in enumerate(draft_tokens):
        top = argmax(target_dists[i])
        if tok != top:
            return AcceptResult(i, top, "correction")
    return AcceptResult(len(draft_tokens),
                        argmax(target_dists[-1]), "bonus")


def rejection_accept(draft_tokens, draft_dists, target_dists, rng):
    """Speculative rejection sampling; exact w.r.t. target_dists.

    draft_dists[i] must be the exact q_i the draft token was sampled from
    (post temperature/top-p/etc.). See module docstring for why shipping
    full q_i does not scale past the toy vocab.
    """
    if len(target_dists) != len(draft_tokens) + 1:
        raise ValueError("need len(draft)+1 target distributions")
    if len(draft_dists) != len(draft_tokens):
        raise ValueError("need one draft distribution per draft token")
    for i, tok in enumerate(draft_tokens):
        p, q = target_dists[i], draft_dists[i]
        if q[tok] <= 0:
            raise ValueError("draft token has zero q-probability: "
                             "q is not the distribution it was sampled from")
        accept_prob = min(1.0, p[tok] / q[tok])
        if rng.random() >= accept_prob:
            repl = sample_from(residual_dist(p, q), rng)
            return AcceptResult(i, repl, "correction")
    bonus = sample_from(target_dists[-1], rng)
    return AcceptResult(len(draft_tokens), bonus, "bonus")


# --------------------------------------------------------------------------
# Toy target / drafter (deterministic; NOT the real model)
# --------------------------------------------------------------------------

class ToyTarget:
    """Deterministic Markov target: logits depend on the last two tokens.

    Hash-based so every process agrees bit-for-bit; that agreement is what
    makes the greedy-exactness test meaningful.
    """

    model_id = "toy-target-v1"
    quant_id = "toy-none"
    expert_k = 8
    tokenizer_id = "toy-vocab16"

    def __init__(self, vocab=16, seed=1234):
        self.vocab = vocab
        self.seed = seed

    def logits(self, context):
        a = context[-1] if context else 0
        b = context[-2] if len(context) >= 2 else 0
        out = []
        for tok in range(self.vocab):
            h = hashlib.sha256(
                f"{self.seed}:{b}:{a}:{tok}".encode()).digest()
            u = int.from_bytes(h[:4], "little") / 2**32  # [0,1)
            out.append((u - 0.5) * 6.0)
        # A mild self-consistency bump so acceptance is neither 0 nor 1.
        out[(a * 7 + 3) % self.vocab] += 1.5
        return out

    def distribution(self, context, temperature=0.0):
        logits = self.logits(context)
        if temperature <= 0:
            dist = [0.0] * self.vocab
            dist[argmax(logits)] = 1.0
            return dist
        return softmax([x / temperature for x in logits])

    def greedy_next(self, context):
        return argmax(self.logits(context))


class ToyDrafter:
    """Noisy copy of the target: q logits = 0.8 * p logits + hash noise.

    Any drafter preserves exactness; this one just gives a realistic
    sub-100% acceptance rate. `noise=0, scale=1` would be a perfect
    drafter; large noise is a bad one. Tests use both extremes.
    """

    def __init__(self, target, scale=0.8, noise=1.2, seed=99):
        self.target = target
        self.scale = scale
        self.noise = noise
        self.seed = seed

    def logits(self, context):
        a = context[-1] if context else 0
        out = []
        for tok in range(self.target.vocab):
            h = hashlib.sha256(
                f"draft:{self.seed}:{a}:{tok}".encode()).digest()
            u = int.from_bytes(h[:4], "little") / 2**32
            out.append(self.scale * self.target.logits(context)[tok]
                       + (u - 0.5) * 2.0 * self.noise)
        return out

    def distribution(self, context, temperature=0.0):
        logits = self.logits(context)
        if temperature <= 0:
            dist = [0.0] * self.target.vocab
            dist[argmax(logits)] = 1.0
            return dist
        return softmax([x / temperature for x in logits])

    def draft(self, context, k, temperature=0.0, rng=None):
        """Return (tokens, logprobs, distributions) for k draft tokens.

        At temperature 0 the draft is greedy w.r.t. q and the returned
        distributions are one-hot (logprob 0.0); rejection sampling is not
        used in that mode. At temperature > 0 tokens are sampled from the
        returned q_i, as exactness requires.
        """
        rng = rng or random.Random(0)
        tokens, logprobs, dists = [], [], []
        ctx = list(context)
        for _ in range(k):
            if temperature <= 0:
                tok = argmax(self.logits(ctx))
                dist = [0.0] * self.target.vocab
                dist[tok] = 1.0
                logp = 0.0
            else:
                dist = self.distribution(ctx, temperature)
                tok = sample_from(dist, rng)
                logp = math.log(max(dist[tok], 1e-300))
            tokens.append(tok)
            logprobs.append(logp)
            dists.append(dist)
            ctx.append(tok)
        return tokens, logprobs, dists


def target_dists_for(target, context, draft_tokens, temperature):
    """p_i for each draft position plus the bonus distribution."""
    dists = []
    ctx = list(context)
    for tok in draft_tokens:
        dists.append(target.distribution(ctx, temperature))
        ctx.append(tok)
    dists.append(target.distribution(ctx, temperature))
    return dists


def verify_in_process(target, context, draft_tokens, draft_dists,
                      temperature=0.0, rng=None):
    """One verify pass without sockets; the server wraps this."""
    p_dists = target_dists_for(target, context, draft_tokens, temperature)
    if temperature <= 0:
        result = greedy_accept(draft_tokens, p_dists)
    else:
        result = rejection_accept(draft_tokens, draft_dists, p_dists,
                                  rng or random.Random(0))
    target_logprobs = [
        math.log(max(p_dists[i][tok], 1e-300))
        for i, tok in enumerate(draft_tokens)
    ]
    return result, target_logprobs


# --------------------------------------------------------------------------
# Wire format: length-prefixed JSON
# --------------------------------------------------------------------------

class CoopError(Exception):
    pass


@dataclass
class VerifyRequest:
    session_id: str
    seq: int
    context_len: int
    context_hash: str
    draft_tokens: list
    temperature: float = 0.0
    draft_logprobs: list = None        # q_i(x_i), optional
    draft_distributions: list = None   # full q_i; toy vocab only, see docs
    want_hidden: bool = False          # ask for next hidden state (MTP)
    version: int = PROTOCOL_VERSION

    def to_dict(self):
        d = {"type": "verify", "version": self.version,
             "session_id": self.session_id, "seq": self.seq,
             "context_len": self.context_len,
             "context_hash": self.context_hash,
             "draft_tokens": list(self.draft_tokens),
             "temperature": self.temperature,
             "want_hidden": self.want_hidden}
        if self.draft_logprobs is not None:
            d["draft_logprobs"] = list(self.draft_logprobs)
        if self.draft_distributions is not None:
            d["draft_distributions"] = [list(x)
                                        for x in self.draft_distributions]
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(session_id=d["session_id"], seq=d["seq"],
                   context_len=d["context_len"],
                   context_hash=d["context_hash"],
                   draft_tokens=list(d["draft_tokens"]),
                   temperature=d.get("temperature", 0.0),
                   draft_logprobs=d.get("draft_logprobs"),
                   draft_distributions=d.get("draft_distributions"),
                   want_hidden=d.get("want_hidden", False),
                   version=d.get("version", PROTOCOL_VERSION))


@dataclass
class VerifyResponse:
    session_id: str
    seq: int
    accepted: int
    next_token: int
    next_kind: str
    target_logprobs: list = None       # p_i(x_i) per draft token, optional
    next_hidden_b64: str = None        # fp16 hidden state for MTP drafting
    verify_ms: float = 0.0             # server-side verify time (mock)
    version: int = PROTOCOL_VERSION

    def to_dict(self):
        d = {"type": "verify_result", "version": self.version,
             "session_id": self.session_id, "seq": self.seq,
             "accepted": self.accepted, "next_token": self.next_token,
             "next_kind": self.next_kind, "verify_ms": self.verify_ms}
        if self.target_logprobs is not None:
            d["target_logprobs"] = list(self.target_logprobs)
        if self.next_hidden_b64 is not None:
            d["next_hidden_b64"] = self.next_hidden_b64
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(session_id=d["session_id"], seq=d["seq"],
                   accepted=d["accepted"], next_token=d["next_token"],
                   next_kind=d["next_kind"],
                   target_logprobs=d.get("target_logprobs"),
                   next_hidden_b64=d.get("next_hidden_b64"),
                   verify_ms=d.get("verify_ms", 0.0),
                   version=d.get("version", PROTOCOL_VERSION))


def encode_frame(obj):
    payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_FRAME_BYTES:
        raise CoopError(f"frame too large: {len(payload)} B")
    return struct.pack(">I", len(payload)) + payload


def decode_frame(frame):
    if len(frame) < 4:
        raise CoopError("short frame")
    (n,) = struct.unpack(">I", frame[:4])
    if n > MAX_FRAME_BYTES or len(frame) < 4 + n:
        raise CoopError("bad frame length")
    return json.loads(frame[4:4 + n].decode("utf-8"))


def send_msg(sock, obj):
    data = encode_frame(obj)
    sock.sendall(data)
    return len(data)


def _recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise CoopError("connection closed")
        buf += chunk
    return buf


def recv_msg(sock):
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    if n > MAX_FRAME_BYTES:
        raise CoopError("frame too large")
    return json.loads(_recv_exact(sock, n).decode("utf-8"))


# --------------------------------------------------------------------------
# Mock verifier server + client (localhost TCP; toy target)
# --------------------------------------------------------------------------

class MockVerifierServer:
    """Threaded TCP server holding per-session context. Toy target only.

    `verify_delay_ms` sleeps inside each verify to simulate remote verify
    compute (e.g. 30 ms guess for a fast partner); it is a simulation knob, not a
    measurement of any real model.
    """

    def __init__(self, host="127.0.0.1", port=0, verify_delay_ms=0.0,
                 auth_token=None, target=None, seed=7):
        self.host, self.port = host, port
        self.verify_delay_ms = verify_delay_ms
        self.auth_token = auth_token
        self.target = target or ToyTarget()
        self.rng = random.Random(seed)
        self.sessions = {}   # session_id -> committed token list
        self._sock = None
        self._thread = None
        self._stop = threading.Event()

    @property
    def address(self):
        return self._sock.getsockname() if self._sock else (self.host,
                                                            self.port)

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._sock:
            self._sock.close()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._handle, args=(conn,),
                             daemon=True).start()

    def _handle(self, conn):
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not self._stop.is_set():
                try:
                    msg = recv_msg(conn)
                except (CoopError, OSError):
                    return
                try:
                    reply = self._dispatch(msg)
                except CoopError as e:
                    reply = {"type": "error", "code": "coop_error",
                             "message": str(e)}
                try:
                    send_msg(conn, reply)
                except OSError:
                    return

    def _dispatch(self, msg):
        kind = msg.get("type")
        if kind == "hello":
            return self._hello(msg)
        if kind == "verify":
            return self._verify(VerifyRequest.from_dict(msg))
        raise CoopError(f"unknown message type {kind!r}")

    def _hello(self, msg):
        if self.auth_token and msg.get("auth_token") != self.auth_token:
            raise CoopError("bad auth token")
        expected = msg.get("expected_verifier_model_id")
        if expected and expected != self.target.model_id:
            raise CoopError(
                f"verifier model mismatch: client expects {expected!r}, "
                f"server is {self.target.model_id!r} "
                f"(exactness would be w.r.t. the server model)")
        session_id = msg["session_id"]
        prompt = list(msg.get("prompt_tokens", []))
        self.sessions[session_id] = list(prompt)
        return {"type": "hello_ack", "version": PROTOCOL_VERSION,
                "session_id": session_id,
                "context_len": len(prompt),
                "context_hash": context_hash(prompt),
                "verifier_model_id": self.target.model_id,
                "verifier_quant_id": self.target.quant_id,
                "expert_k": self.target.expert_k,
                "tokenizer_id": self.target.tokenizer_id,
                "exactness_scope": "exact w.r.t. verifier distribution"}

    def _verify(self, req):
        ctx = self.sessions.get(req.session_id)
        if ctx is None:
            raise CoopError(f"unknown session {req.session_id!r}; hello first")
        if req.context_len != len(ctx) or \
                req.context_hash != context_hash(ctx):
            raise CoopError(
                "context_mismatch: draft prefix does not match server "
                "session context; resync required")
        if req.temperature > 0 and req.draft_distributions is None:
            raise CoopError(
                "temperature>0 needs draft_distributions in this "
                "prototype (full q_i for the residual); at real vocab "
                "size use greedy or verifier-recomputed q -- see docs")
        t0 = time.perf_counter()
        if self.verify_delay_ms:
            time.sleep(self.verify_delay_ms / 1000.0)
        result, target_logprobs = verify_in_process(
            self.target, ctx, req.draft_tokens,
            req.draft_distributions, req.temperature, self.rng)
        # Commit accepted draft tokens + correction/bonus; rejected rows
        # never enter the session context (real verifier: also roll back
        # KV/GDN state for those rows).
        committed = req.draft_tokens[:result.accepted] + [result.next_token]
        self.sessions[req.session_id] = ctx + committed
        verify_ms = (time.perf_counter() - t0) * 1000.0
        hidden = None
        if req.want_hidden:
            # Toy placeholder: real value is the 2048-d fp16 hidden state
            # of the last committed position (4 KB), for MTP drafting.
            hidden = base64.b64encode(
                struct.pack("<4e", 0.0, 0.0, 0.0, 0.0)).decode()
        return VerifyResponse(
            session_id=req.session_id, seq=req.seq,
            accepted=result.accepted, next_token=result.next_token,
            next_kind=result.next_kind, target_logprobs=target_logprobs,
            next_hidden_b64=hidden, verify_ms=verify_ms).to_dict()


class CoopClient:
    """Phone-side client: drafts locally, verifies remotely."""

    def __init__(self, host, port, drafter=None, auth_token=None,
                 sim_rtt_ms=0.0, session_id="phone-1"):
        self.host, self.port = host, port
        self.target = ToyTarget()
        self.drafter = drafter or ToyDrafter(self.target)
        self.auth_token = auth_token
        self.sim_rtt_ms = sim_rtt_ms  # simulation knob, not a measurement
        self.session_id = session_id
        self.sock = None
        self.context = []
        self.seq = 0
        self.hello_ack = None

    def connect(self, prompt_tokens):
        self.sock = socket.create_connection((self.host, self.port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        hello = {"type": "hello", "version": PROTOCOL_VERSION,
                 "session_id": self.session_id,
                 "prompt_tokens": list(prompt_tokens),
                 "expected_verifier_model_id": self.target.model_id}
        if self.auth_token:
            hello["auth_token"] = self.auth_token
        send_msg(self.sock, hello)
        ack = recv_msg(self.sock)
        if ack.get("type") == "error":
            raise CoopError(ack.get("message", "hello failed"))
        self.hello_ack = ack
        self.context = list(prompt_tokens)
        self.seq = 0
        return ack

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None

    def verify_once(self, draft_tokens, draft_logprobs=None,
                    draft_distributions=None, temperature=0.0):
        """Returns (VerifyResponse, socket_rtt_ms, request_bytes).

        Socket RTT here includes server verify time; the latency model
        keeps RTT (network only) and verify_ms separate, so do not add
        them twice when comparing.
        """
        req = VerifyRequest(
            session_id=self.session_id, seq=self.seq,
            context_len=len(self.context),
            context_hash=context_hash(self.context),
            draft_tokens=list(draft_tokens), temperature=temperature,
            draft_logprobs=draft_logprobs,
            draft_distributions=draft_distributions)
        if self.sim_rtt_ms:
            time.sleep(self.sim_rtt_ms / 1000.0)
        t0 = time.perf_counter()
        nbytes = send_msg(self.sock, req.to_dict())
        raw = recv_msg(self.sock)
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        if raw.get("type") == "error":
            raise CoopError(raw.get("message", "verify failed"))
        resp = VerifyResponse.from_dict(raw)
        if resp.seq != self.seq:
            raise CoopError(f"seq mismatch: sent {self.seq}, got {resp.seq}")
        self.seq += 1
        committed = list(draft_tokens[:resp.accepted]) + [resp.next_token]
        self.context.extend(committed)
        return resp, rtt_ms, nbytes

    def generate(self, n_tokens, draft_len=4, temperature=0.0, seed=1):
        """Draft+verify until n_tokens emitted. Returns (tokens, stats).

        Stats are toy/localhost numbers (plus any simulated delays); they
        measure the protocol loop, not the real model.
        """
        rng = random.Random(seed)
        emitted, passes, accepted_total = [], 0, 0
        rtts, req_bytes = [], []
        t0 = time.perf_counter()
        while len(emitted) < n_tokens:
            k = min(draft_len, n_tokens - len(emitted) - 1)
            k = max(k, 0)
            draft, logps, dists = self.drafter.draft(
                self.context, k, temperature, rng)
            resp, rtt, nbytes = self.verify_once(
                draft, logps,
                dists if temperature > 0 else None, temperature)
            emitted.extend(draft[:resp.accepted] + [resp.next_token])
            passes += 1
            accepted_total += resp.accepted
            rtts.append(rtt)
            req_bytes.append(nbytes)
        wall = time.perf_counter() - t0
        rtts_sorted = sorted(rtts)
        stats = {
            "tokens": len(emitted), "passes": passes,
            "tokens_per_pass": len(emitted) / passes if passes else 0.0,
            "accepted_per_pass": accepted_total / passes if passes else 0.0,
            "wall_s": wall,
            "tok_s_wall": len(emitted) / wall if wall else 0.0,
            "rtt_ms_mean": sum(rtts) / len(rtts) if rtts else 0.0,
            "rtt_ms_p95": rtts_sorted[int(0.95 * (len(rtts) - 1))]
            if rtts else 0.0,
            "request_bytes_mean": sum(req_bytes) / len(req_bytes)
            if req_bytes else 0.0,
            "sim_rtt_ms": self.sim_rtt_ms,
        }
        return emitted, stats


# --------------------------------------------------------------------------
# Latency model (estimates, not measurements)
# --------------------------------------------------------------------------

def estimate_invalidation(tokens_per_pass, draft_len=4):
    """Lower-bound P(optimistic pre-draft is invalid), geometric model.

    Per-token acceptance a solves T = (1 - a^(K+1)) / (1 - a). A pre-draft
    made while verify is in flight assumed every draft token accepts (and
    guessed the bonus); it survives with probability at most a^K, so
    p_invalidate >= 1 - a^K. Bonus misprediction only raises it. At
    T=2.25/K=4, a~0.59 and p_invalidate~0.88: pipelining rarely pays
    unless draft time rivals RTT+verify, which here it does not
    (~10 ms vs 15-100 ms). Note T=3.5-4.0 at K=4 implies a~0.82-0.89;
    reaching those T at wave-2 acceptance (~72-76%, infinite-chain
    model) needs a longer draft (K=6-8), which raises draft_ms and
    pushes p_invalidate back up (0.73-0.87 at T=4) -- the table's
    high-T rows are therefore optimistic on draft cost. Pre-drafting a
    tree over possible correction
    tokens multiplies phone draft cost by the branch count to buy back
    at most draft_ms per pass -- not modelled, almost certainly not
    worth it at these numbers.
    """
    if tokens_per_pass <= 1.0:
        return 1.0
    if tokens_per_pass >= draft_len + 1:
        return 0.0
    lo, hi = 0.0, 0.999999
    for _ in range(80):
        a = (lo + hi) / 2
        t = (1 - a ** (draft_len + 1)) / (1 - a)
        if t < tokens_per_pass:
            lo = a
        else:
            hi = a
    a = (lo + hi) / 2
    return 1.0 - a ** draft_len


def pass_ms(rtt_ms, verify_ms, draft_ms=10.0, pipeline=False,
            p_invalidate=None, tokens_per_pass=2.25, draft_len=4):
    """Milliseconds per verify pass.

    Serial: draft, then network+verify, repeat.
    1-deep pipeline: pre-draft the next pass during network+verify. The
    next draft depends on the accepted prefix, which is unknown until
    the response lands, so the pre-draft is optimistic (all-accept) and
    is thrown away with probability p_invalidate, costing a re-draft.
    p_invalidate=1 reproduces serial exactly.
    RTT is network-only; verify_ms is server compute. If a measured RTT
    already includes verify, pass verify_ms=0 to avoid double counting.
    """
    wait = rtt_ms + verify_ms
    if not pipeline:
        return draft_ms + wait
    p = estimate_invalidation(tokens_per_pass, draft_len) \
        if p_invalidate is None else p_invalidate
    if not 0.0 <= p <= 1.0:
        raise ValueError("p_invalidate must be in [0, 1]")
    # Wait for the response; pre-draft overlapped it. If valid but the
    # draft outlasted the wait, pay the remainder; if invalid, re-draft.
    return wait + (1 - p) * max(0.0, draft_ms - wait) + p * draft_ms


def coop_tok_s(rtt_ms, verify_ms, tokens_per_pass, draft_ms=10.0,
               pipeline=False, p_invalidate=None, draft_len=4):
    ms = pass_ms(rtt_ms, verify_ms, draft_ms, pipeline, p_invalidate,
                 tokens_per_pass, draft_len)
    return 1000.0 * tokens_per_pass / ms


def max_rtt_plus_verify_ms(target_tok_s, tokens_per_pass, draft_ms=10.0,
                           pipeline=False, p_invalidate=None, draft_len=4):
    """Largest RTT+verify budget (ms) that still hits target_tok_s."""
    budget = 1000.0 * tokens_per_pass / target_tok_s  # max pass_ms
    if not pipeline:
        return budget - draft_ms
    p = estimate_invalidation(tokens_per_pass, draft_len) \
        if p_invalidate is None else p_invalidate
    # Regime wait >= draft: pass = wait + p*draft.
    wait = budget - p * draft_ms
    if wait >= draft_ms:
        return wait
    # Regime wait < draft: pass = draft + p*wait.
    if p <= 0:
        return float("inf") if budget >= draft_ms else budget - draft_ms
    return (budget - draft_ms) / p


def format_latency_table(draft_ms=10.0):
    rtts = [0, 1, 2, 5, 10, 25, 50]
    verifies = [10, 20, 30, 50]
    tpps = [2.25, 3.0, 3.5, 4.0]
    lines = []
    lines.append("Cooperative verify latency model -- ESTIMATES, not "
                 "measurements.")
    lines.append(f"Serial passes: pass = draft {draft_ms:g} ms + RTT "
                 "(network only) + remote verify. "
                 "Phone-alone reference ~11.5 tok/s (196 ms/pass, "
                 "2.25 tok/pass).")
    lines.append("")
    header = "tok/pass verify_ms | " + " ".join(
        f"RTT{r:>3}ms" for r in rtts)
    lines.append(header)
    lines.append("-" * len(header))
    for tpp in tpps:
        for v in verifies:
            cells = " ".join(
                f"{coop_tok_s(r, v, tpp, draft_ms):7.1f}" for r in rtts)
            lines.append(f"{tpp:8.2f} {v:9d} | {cells}   tok/s")
        lines.append("")
    lines.append("Feasibility: max RTT+verify budget (ms) per target, "
                 "serial / 1-deep pipeline")
    lines.append("(pipeline p_invalidate from geometric model, K=4; "
                 "gain is small because draft ~10 ms << wait)")
    for target in (20, 30, 50):
        parts = []
        for tpp in tpps:
            s = max_rtt_plus_verify_ms(target, tpp, draft_ms)
            p = max_rtt_plus_verify_ms(target, tpp, draft_ms,
                                       pipeline=True)
            parts.append(f"T={tpp:g}: {s:.0f}/{p:.0f}")
        lines.append(f"  {target:2d} tok/s  " + "   ".join(parts))
    lines.append("")
    lines.append("Reading: wired LAN (RTT 1-5 ms) + 30 ms verify at "
                 "today's T=2.25 is ~45 ms/pass serial = ~50 tok/s; "
                 "tailnet RTT 25-50 ms still clears 20 tok/s at every "
                 "T in the table unless verify is also 50 ms and T "
                 "stays 2.25 (110 ms/pass = 20.5 tok/s, no margin). "
                 "The binding unknowns are the real partner verify ms and "
                 "whether T rises when verify is cheap enough to draft "
                 "longer -- both need the real model, not this toy.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _cmd_latency(args):
    print(format_latency_table(args.draft_ms))
    return 0


def _cmd_demo(args):
    server = MockVerifierServer(verify_delay_ms=args.verify_ms).start()
    try:
        host, port = server.address
        client = CoopClient(host, port, sim_rtt_ms=args.sim_rtt_ms)
        ack = client.connect([1, 2, 3])
        print(f"hello_ack: verifier={ack['verifier_model_id']} "
              f"quant={ack['verifier_quant_id']} k={ack['expert_k']} "
              f"scope={ack['exactness_scope']!r}")
        tokens, stats = client.generate(
            args.tokens, draft_len=args.draft_len,
            temperature=args.temperature, seed=args.seed)
        client.close()
    finally:
        server.stop()
    print(f"TOY/MOCK demo (localhost, simulated verify "
          f"{args.verify_ms:g} ms + simulated RTT {args.sim_rtt_ms:g} ms; "
          f"not real-model timings):")
    print(f"  tokens={stats['tokens']} passes={stats['passes']} "
          f"tokens/pass={stats['tokens_per_pass']:.2f} "
          f"accepted/pass={stats['accepted_per_pass']:.2f}")
    print(f"  wall={stats['wall_s']:.3f}s tok/s={stats['tok_s_wall']:.1f} "
          f"socket RTT mean={stats['rtt_ms_mean']:.2f} ms "
          f"p95={stats['rtt_ms_p95']:.2f} ms "
          f"(includes simulated verify)")
    print(f"  request bytes mean={stats['request_bytes_mean']:.0f} B "
          f"(JSON prototype; binary greedy ~100 B)")
    pred = coop_tok_s(args.sim_rtt_ms, args.verify_ms,
                      stats["tokens_per_pass"])
    print(f"  latency-model prediction at observed tokens/pass: "
          f"{pred:.1f} tok/s (draft 10 ms assumed; toy draft is ~0 ms, "
          f"so wall tok/s runs above the model)")
    print(f"  first tokens: {tokens[:24]}")
    return 0


def _cmd_serve(args):
    server = MockVerifierServer(host=args.host, port=args.port,
                                verify_delay_ms=args.verify_ms,
                                auth_token=args.auth_token).start()
    print(f"mock verifier (TOY target) on {server.address}, "
          f"simulated verify {args.verify_ms:g} ms; Ctrl-C to stop")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()
    return 0


def _cmd_client(args):
    client = CoopClient(args.host, args.port, auth_token=args.auth_token,
                        sim_rtt_ms=args.sim_rtt_ms)
    client.connect([1, 2, 3])
    tokens, stats = client.generate(args.tokens, draft_len=args.draft_len,
                                    temperature=args.temperature)
    client.close()
    print(f"TOY/MOCK client: {stats}")
    print(f"first tokens: {tokens[:24]}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("latency", help="print latency model table")
    p.add_argument("--draft-ms", type=float, default=10.0)
    p.set_defaults(fn=_cmd_latency)

    p = sub.add_parser("demo", help="localhost mock server + client")
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--draft-len", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--verify-ms", type=float, default=30.0,
                   help="simulated remote verify ms")
    p.add_argument("--sim-rtt-ms", type=float, default=5.0,
                   help="simulated network RTT ms")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(fn=_cmd_demo)

    p = sub.add_parser("serve", help="run mock verifier server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--verify-ms", type=float, default=30.0)
    p.add_argument("--auth-token", default=None)
    p.set_defaults(fn=_cmd_serve)

    p = sub.add_parser("client", help="run client against a server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--draft-len", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--sim-rtt-ms", type=float, default=0.0)
    p.add_argument("--auth-token", default=None)
    p.set_defaults(fn=_cmd_client)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
