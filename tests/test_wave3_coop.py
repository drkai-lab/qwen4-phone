#!/usr/bin/env python3
"""Host tests for tools/coop_verify.py (cooperative speculative decoding).

Toy/mock only: the target and drafter are deterministic 16-token Markov
distributions, the server is a localhost mock, and the latency numbers are
model estimates. Nothing here measures the real model, thx, or a phone.
Run: python3 tests/test_wave3_coop.py   (also pytest-compatible)
"""
import math
import os
import random
import socket
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import coop_verify as cv  # noqa: E402


def direct_greedy(target, prompt, n):
    ctx = list(prompt)
    out = []
    for _ in range(n):
        tok = target.greedy_next(ctx)
        out.append(tok)
        ctx.append(tok)
    return out


def coop_greedy_in_process(target, drafter, prompt, n, draft_len=4):
    ctx = list(prompt)
    out = []
    while len(out) < n:
        k = max(0, min(draft_len, n - len(out) - 1))
        draft, _logps, dists = drafter.draft(ctx, k, temperature=0.0)
        result, _tlp = cv.verify_in_process(target, ctx, draft, dists, 0.0)
        committed = draft[:result.accepted] + [result.next_token]
        out.extend(committed)
        ctx.extend(committed)
    return out


def test_greedy_exactness_vs_direct():
    """Any drafter -- good, noisy, adversarial -- yields the direct
    greedy sequence. That is the whole point of exact verification."""
    target = cv.ToyTarget()
    prompt = [1, 2, 3]
    expected = direct_greedy(target, prompt, 200)
    drafters = [
        cv.ToyDrafter(target),                          # default noisy
        cv.ToyDrafter(target, scale=1.0, noise=0.0),    # perfect
        cv.ToyDrafter(target, scale=0.0, noise=5.0),    # near-random
        cv.ToyDrafter(target, scale=-1.0, noise=0.0),   # adversarial
    ]
    for drafter in drafters:
        for draft_len in (0, 1, 4, 7):
            got = coop_greedy_in_process(target, drafter, prompt, 200,
                                         draft_len)
            assert got == expected, (draft_len, got[:20], expected[:20])
    print("greedy exactness OK (4 drafters x draft_len 0/1/4/7, 200 tok)")


def test_greedy_accept_units():
    # p_i one-hot-ish: argmaxes are 5, 2, 9, bonus 1.
    def onehot(tok, vocab=16):
        d = [0.0] * vocab
        d[tok] = 1.0
        return d
    dists = [onehot(5), onehot(2), onehot(9), onehot(1)]
    r = cv.greedy_accept([5, 2, 9], dists)
    assert (r.accepted, r.next_token, r.next_kind) == (3, 1, "bonus")
    r = cv.greedy_accept([5, 7, 9], dists)
    assert (r.accepted, r.next_token, r.next_kind) == (1, 2, "correction")
    r = cv.greedy_accept([], [onehot(4)])
    assert (r.accepted, r.next_token, r.next_kind) == (0, 4, "bonus")
    print("greedy_accept units OK")


def test_rejection_sampling_distribution():
    """First emitted token must follow p, however skewed q is.

    Seeded, coarse: N=30000, tol 0.015 (max std err ~0.0029, so ~5 sigma).
    K=1 isolates the accept/residual step; a second run with K=3 checks
    the first-token marginal through a longer draft chain.
    """
    p = [0.50, 0.25, 0.15, 0.10]
    q = [0.10, 0.20, 0.30, 0.40]  # deliberately backwards vs p
    rng = random.Random(20261220)
    n = 30000
    counts = [0] * 4
    for _ in range(n):
        draft = [cv.sample_from(q, rng)]
        # Bonus distribution is irrelevant to the first emitted token
        # when K=1 only if accepted... no: if accepted, first emitted is
        # the draft token; bonus is second. So first-token marginal = p.
        result = cv.rejection_accept(draft, [q], [p, p], rng)
        first = draft[0] if result.accepted == 1 else result.next_token
        counts[first] += 1
    freq = [c / n for c in counts]
    for f, pi in zip(freq, p):
        assert abs(f - pi) < 0.015, (freq, p)

    # K=3 chain, same p/q at every position (toy iid positions).
    rng = random.Random(4242)
    counts = [0] * 4
    for _ in range(n):
        draft = [cv.sample_from(q, rng) for _ in range(3)]
        result = cv.rejection_accept(draft, [q] * 3, [p] * 4, rng)
        first = draft[0] if result.accepted >= 1 else result.next_token
        counts[first] += 1
    freq = [c / n for c in counts]
    for f, pi in zip(freq, p):
        assert abs(f - pi) < 0.015, (freq, p)
    print(f"rejection sampling distribution OK (freq={freq} vs p={p})")


def test_rejection_units():
    # Residual of p=[.5,.5], q=[1,0] is one-hot on token 1.
    assert cv.residual_dist([0.5, 0.5], [1.0, 0.0]) == [0.0, 1.0]
    # q == p: always accept (accept_prob = 1), bonus from p.
    rng = random.Random(3)
    p = [0.2, 0.3, 0.5]
    for _ in range(200):
        draft = [cv.sample_from(p, rng) for _ in range(3)]
        r = cv.rejection_accept(draft, [p] * 3, [p] * 4, rng)
        assert r.accepted == 3 and r.next_kind == "bonus"
    # Draft token impossible under q means q was misreported: loud error.
    try:
        cv.rejection_accept([1], [[1.0, 0.0]], [[0.5, 0.5]] * 2,
                            random.Random(0))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for q[tok]==0")
    print("rejection units OK")


def test_protocol_roundtrip():
    req = cv.VerifyRequest(
        session_id="s1", seq=3, context_len=5,
        context_hash=cv.context_hash([1, 2, 3, 4, 5]),
        draft_tokens=[7, 8, 9], temperature=0.7,
        draft_logprobs=[-0.1, -1.2, -2.3], want_hidden=True)
    frame = cv.encode_frame(req.to_dict())
    back = cv.VerifyRequest.from_dict(cv.decode_frame(frame))
    assert back == req, (back, req)

    resp = cv.VerifyResponse(
        session_id="s1", seq=3, accepted=2, next_token=11,
        next_kind="correction", target_logprobs=[-0.05, -0.4, -3.0],
        verify_ms=29.5)
    back = cv.VerifyResponse.from_dict(
        cv.decode_frame(cv.encode_frame(resp.to_dict())))
    assert back == resp, (back, resp)

    # Framing over a real socketpair, two messages back to back.
    a, b = socket.socketpair()
    try:
        cv.send_msg(a, req.to_dict())
        cv.send_msg(a, resp.to_dict())
        assert cv.recv_msg(b)["draft_tokens"] == [7, 8, 9]
        assert cv.recv_msg(b)["accepted"] == 2
    finally:
        a.close()
        b.close()

    # Greedy request size: JSON prototype, still only a few hundred B.
    greedy = cv.VerifyRequest(
        session_id="phone-1", seq=0, context_len=1024,
        context_hash=cv.context_hash(list(range(1024))),
        draft_tokens=[100, 200, 300, 400], temperature=0.0,
        draft_logprobs=[-0.1, -0.2, -0.3, -0.4])
    size = len(cv.encode_frame(greedy.to_dict()))
    assert size < 512, size
    print(f"protocol roundtrip OK (greedy JSON request {size} B; "
          f"binary form ~100 B)")


def test_localhost_end_to_end():
    """Mock server + client over localhost TCP; greedy output must equal
    direct greedy on the toy target, and a context mismatch must error."""
    target = cv.ToyTarget()
    prompt = [1, 2, 3]
    server = cv.MockVerifierServer(verify_delay_ms=0.0).start()
    try:
        host, port = server.address
        client = cv.CoopClient(host, port)
        ack = client.connect(prompt)
        assert ack["verifier_model_id"] == target.model_id
        assert "exact w.r.t. verifier" in ack["exactness_scope"]
        tokens, stats = client.generate(120, draft_len=4, temperature=0.0)
        assert tokens == direct_greedy(target, prompt, 120)
        assert stats["tokens"] == 120 and stats["passes"] < 120
        assert stats["tokens_per_pass"] > 1.0
        assert stats["rtt_ms_mean"] < 50.0  # localhost sanity, toy only

        # Temperature > 0 path over the wire (toy vocab ships full q_i).
        client2 = cv.CoopClient(host, port, session_id="phone-2")
        client2.connect(prompt)
        tokens2, stats2 = client2.generate(60, draft_len=3,
                                           temperature=0.8, seed=5)
        assert len(tokens2) == 60 and stats2["passes"] >= 15
        client2.close()

        # Corrupt the client's view of context: server must reject.
        client.context.append(999 % target.vocab)
        try:
            client.verify_once([1, 2], temperature=0.0)
        except cv.CoopError as e:
            assert "context_mismatch" in str(e), e
        else:
            raise AssertionError("expected context_mismatch error")
        client.close()
    finally:
        server.stop()
    print(f"localhost end-to-end OK (greedy == direct, "
          f"tokens/pass={stats['tokens_per_pass']:.2f}, "
          f"localhost RTT mean={stats['rtt_ms_mean']:.2f} ms toy)")


def test_latency_model():
    # Monotonicity: worse RTT/verify -> slower; more tokens/pass -> faster.
    base = cv.coop_tok_s(5, 30, 2.25)
    assert cv.coop_tok_s(10, 30, 2.25) < base
    assert cv.coop_tok_s(5, 50, 2.25) < base
    assert cv.coop_tok_s(5, 30, 3.5) > base
    assert cv.coop_tok_s(0, 10, 4.0) > cv.coop_tok_s(50, 50, 2.25)
    for rtt in (0, 1, 2, 5, 10, 25, 50):
        row = [cv.coop_tok_s(rtt, v, 3.0) for v in (10, 20, 30, 50)]
        assert row == sorted(row, reverse=True), row

    # Serial arithmetic spot checks (draft 10 ms).
    assert math.isclose(cv.pass_ms(5, 30), 45.0)
    assert math.isclose(cv.coop_tok_s(5, 30, 2.25), 50.0)
    assert math.isclose(cv.coop_tok_s(50, 50, 2.25),
                        1000 * 2.25 / 110.0)

    # Pipeline: never worse than serial; p_invalidate=1 == serial;
    # p_invalidate=0 hides draft entirely when wait >= draft.
    for rtt, verify in ((5, 30), (25, 30), (50, 50), (1, 10)):
        serial = cv.coop_tok_s(rtt, verify, 3.0)
        pipe = cv.coop_tok_s(rtt, verify, 3.0, pipeline=True)
        assert pipe >= serial, (rtt, verify, pipe, serial)
        assert math.isclose(
            cv.pass_ms(rtt, verify, pipeline=True, p_invalidate=1.0),
            cv.pass_ms(rtt, verify))
        assert math.isclose(
            cv.pass_ms(rtt, verify, pipeline=True, p_invalidate=0.0),
            rtt + verify)
    # Invalidation lower bound falls as tokens/pass rises.
    inv = [cv.estimate_invalidation(t) for t in (2.25, 3.0, 3.5, 4.0)]
    assert inv == sorted(inv, reverse=True), inv
    # T=4 at K=4 needs per-token acceptance ~0.89, hence inv ~0.38;
    # longer drafts (K=7) at the same T push invalidation back to ~0.81.
    assert 0.8 < inv[0] < 0.95 and 0.3 < inv[-1] < 0.45, inv
    assert cv.estimate_invalidation(4.0, draft_len=7) > 0.75

    # 20 tok/s feasibility region (serial, draft 10 ms):
    # budget RTT+verify = 1000*T/20 - 10.
    for tpp, budget in ((2.25, 102.5), (3.0, 140.0), (3.5, 165.0),
                        (4.0, 190.0)):
        assert math.isclose(cv.max_rtt_plus_verify_ms(20, tpp), budget)
        # At the budget edge we hit 20; 1 ms past it we miss.
        assert cv.coop_tok_s(budget - 30, 30, tpp) >= 20.0
        assert cv.coop_tok_s(budget - 30 + 1, 30, tpp) < 20.0
    # Even worst grid cell (RTT 50 + verify 50) clears 20 at T=2.25,
    # barely; wired LAN + 30 ms verify clears 50 at T=2.25 exactly.
    assert cv.coop_tok_s(50, 50, 2.25) > 20.0
    assert cv.coop_tok_s(5, 30, 2.25) >= 50.0
    # 30 / 50 tok/s budgets at T=2.25 are 65 / 35 ms of RTT+verify.
    assert math.isclose(cv.max_rtt_plus_verify_ms(30, 2.25), 65.0)
    assert math.isclose(cv.max_rtt_plus_verify_ms(50, 2.25), 35.0)
    # Pipeline budget is >= serial budget, but only slightly at T=2.25
    # (invalidation ~0.89 eats almost all of the 10 ms draft hiding).
    gain = (cv.max_rtt_plus_verify_ms(20, 2.25, pipeline=True)
            - cv.max_rtt_plus_verify_ms(20, 2.25))
    assert 0.0 < gain < 2.0, gain
    print(f"latency model OK (invalidation bounds "
          f"{[round(x, 2) for x in inv]}, pipeline budget gain at "
          f"T=2.25 only {gain:.1f} ms)")


if __name__ == "__main__":
    test_greedy_exactness_vs_direct()
    test_greedy_accept_units()
    test_rejection_sampling_distribution()
    test_rejection_units()
    test_protocol_roundtrip()
    test_localhost_end_to_end()
    test_latency_model()
    print("ALL PASS")
