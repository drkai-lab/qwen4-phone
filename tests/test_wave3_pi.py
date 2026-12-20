#!/usr/bin/env python3
"""Host tests for tools/pi_split_sim.py (phone + Pi partner splits).

Synthetic/estimate inputs only; these check the simulator's arithmetic
and monotonicity, not any device. Pi = pi.dev framework; Pi 5 8GB is a
concrete partner preset the user may prepare.
"""
import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
_spec = importlib.util.spec_from_file_location(
    "pi_split_sim", os.path.join(ROOT, "tools", "pi_split_sim.py"))
m = importlib.util.module_from_spec(_spec)
sys.modules["pi_split_sim"] = m
_spec.loader.exec_module(m)


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_anchor_and_acceptance():
    # T at anchor p/K and phone-alone reproduction of ~11.5 tok/s.
    assert 2.2 < m.tokens_per_pass(0.56, 10) < 2.35
    assert 11.0 < m.phone_alone_tok_s() < 12.0
    # T increases in p and K, bounded by K+1.
    assert m.tokens_per_pass(0.8, 10) > m.tokens_per_pass(0.56, 10)
    assert m.tokens_per_pass(0.56, 16) > m.tokens_per_pass(0.56, 3)
    assert m.tokens_per_pass(0.999, 10) <= 11.0
    assert approx(m.row_scale(m.REF_ROWS), 1.0)


def test_transfer_math():
    # fp16 activations: rows * 2048 * 2 B per crossing.
    assert m.activation_bytes(1) == 4096
    assert m.activation_bytes(3.27) == 3.27 * 4096
    assert m.activation_bytes(2, crossings=40) == 2 * 4096 * 40
    # 12,500 B at 100 Mbps = 1 ms serialisation; one-way RTT/2 on top.
    assert approx(m.transfer_ms(12500, 100.0), 1.0)
    assert approx(m.transfer_ms(12500, 100.0, rtt_ms=2.0), 2.0)
    assert approx(m.transfer_ms(12500, 100.0, rtt_ms=2.0,
                                one_way=False), 3.0)
    assert m.transfer_ms(10**9, 10.0, rtt_ms=50.0, crossings=0) == 0.0
    # Expert blob bytes.
    d = m.split_d_expert_stream(35, 1000.0)
    assert d["bytes_per_pass"] == 35 * 843264


def test_monotonicity():
    # a) slower draft / higher RTT hurt; higher p helps.
    a = [m.split_a_pi_drafts(d, 5.0)["tok_s"] for d in (0, 5, 25, 50)]
    assert a == sorted(a, reverse=True)
    a = [m.split_a_pi_drafts(5, r)["tok_s"] for r in m.RTT_GRID]
    assert a == sorted(a, reverse=True)
    a = [m.split_a_pi_drafts(5, 5.0, p)["tok_s"]
         for p in (0.5, 0.65, 0.8)]
    assert a == sorted(a)
    # Pipelined pre-draft never hurts vs serial in this model.
    assert (m.split_a_pi_drafts(25, 5.0, pipeline=True)["tok_s"]
            >= m.split_a_pi_drafts(25, 5.0)["tok_s"])
    # b) slower Pi verify / higher RTT hurt; higher p helps.
    b = [m.split_b_pi_verifies(v, 5.0)["tok_s"]
         for v in (30, 75, 150, 300)]
    assert b == sorted(b, reverse=True)
    b = [m.split_b_pi_verifies(75, r)["tok_s"] for r in m.RTT_GRID]
    assert b == sorted(b, reverse=True)
    assert (m.split_b_pi_verifies(100, 5.0, 0.72)["tok_s"]
            > m.split_b_pi_verifies(100, 5.0, 0.56)["tok_s"])
    # c) faster Pi helps interior f; higher RTT / lower BW hurt.
    c = [m.split_c_layer(0.5, s, 2.0, 100.0)["tok_s"]
         for s in (0.5, 1.0, 2.0, 4.0)]
    assert c == sorted(c)
    c = [m.split_c_layer(0.5, 2.0, r, 100.0)["tok_s"] for r in m.RTT_GRID]
    assert c == sorted(c, reverse=True)
    c = [m.split_c_layer(0.5, 2.0, 2.0, bw)["tok_s"] for bw in m.BW_GRID]
    assert c == sorted(c)
    # d) more bandwidth / fewer cold experts help; overlap helps.
    d = [m.split_d_expert_stream(35, bw)["tok_s"] for bw in m.BW_GRID]
    assert d == sorted(d)
    assert (m.split_d_expert_stream(25, 100.0)["tok_s"]
            > m.split_d_expert_stream(45, 100.0)["tok_s"])
    assert (m.split_d_expert_stream(35, 100.0, overlap_frac=0.9)["tok_s"]
            > m.split_d_expert_stream(35, 100.0)["tok_s"])
    # e) T uplift helps; RTT and miss fraction hurt.
    e = [m.split_e_cache(2.0, t)["tok_s"] for t in (2.25, 3.0, 4.0)]
    assert e == sorted(e)
    e = [m.split_e_cache(r, 3.0)["tok_s"] for r in (0.2, 2, 10, 50)]
    assert e == sorted(e, reverse=True)
    assert (m.split_e_cache(25.0, 3.0, miss_frac=0.1)["tok_s"]
            > m.split_e_cache(25.0, 3.0, miss_frac=1.0)["tok_s"])


def test_layer_degenerates():
    phone = m.phone_alone_tok_s()
    # f=0: phone alone, Pi parameters irrelevant.
    for s, rtt, bw in ((0.5, 50.0, 10.0), (4.0, 0.2, 1000.0)):
        assert approx(m.split_c_layer(0.0, s, rtt, bw)["tok_s"], phone,
                      1e-9)
    # f=1: Pi alone at pi_speed; no boundary transfer.
    r = m.split_c_layer(1.0, 2.0, 50.0, 10.0)
    assert r["transfer_ms"] == 0.0 and r["phone_part_ms"] == 0.0
    assert approx(r["tok_s"], 2.0 * phone, 1e-9)
    assert approx(m.split_c_layer(1.0, 1.0, 2.0, 100.0)["tok_s"],
                  phone, 1e-9)
    # Interior f at pi_speed=1 is slower than either endpoint (transfer).
    assert m.split_c_layer(0.5, 1.0, 2.0, 100.0)["tok_s"] < phone
    # Pipeline upper bound beats serial and balances at balanced_f.
    s = 1.0
    ub = m.split_c_layer(m.balanced_f(s), s, 2.0, 100.0, pipeline=True)
    assert ub["tok_s"] > m.split_c_layer(0.5, s, 2.0, 100.0)["tok_s"]
    assert approx(ub["phone_part_ms"], ub["pi_part_ms"], 1e-9)


def test_twenty_region_sanity():
    # b) is the credible 20-exact split IF Pi's host verifies fast.
    assert m.split_b_pi_verifies(30, 2.0)["tok_s"] >= 20
    assert m.split_b_pi_verifies(300, 2.0)["tok_s"] < 20
    need = m.max_pi_verify_ms(10.0, 0.56, 20.0)
    assert 80 < need < 105
    assert m.split_b_pi_verifies(need, 10.0)["tok_s"] >= 20 - 1e-6
    assert m.split_b_pi_verifies(need + 5, 10.0)["tok_s"] < 20
    # Better drafting relaxes the verify requirement.
    assert m.max_pi_verify_ms(10.0, 0.72, 20.0) > need
    # a)/e) at today's acceptance cannot reach 20 even free/instant;
    # they need p ~0.81+.
    assert m.split_a_pi_drafts(0, 0.0, 0.56)["tok_s"] < 20
    p_req = m.required_p_split_a(5, 2.0, 20.0)
    assert 0.78 < p_req < 0.86
    assert m.split_a_pi_drafts(5, 2.0, p_req)["tok_s"] >= 20 - 1e-6
    t_req = m.required_t_split_e(2.0, target=20.0)
    assert 4.5 < t_req < 5.5
    # c) serial needs pi_speed growing as f shrinks; f=0.5 is extreme.
    assert m.min_pi_speed_layer(0.5, 2.0, 100.0) > 5.0
    assert 1.5 < m.min_pi_speed_layer(1.0, 2.0, 100.0) < 2.0
    assert m.min_pi_speed_layer(0.0, 2.0, 100.0) is None
    # d) cannot reach 20 alone even with free streaming / 10 ms stall.
    free = m.split_d_expert_stream(35, 1e9, 0.0, local_stall_ms=10.0,
                                   request_rtts=0.0)
    assert free["tok_s"] < 13
    # Break-even bandwidth vs a 2 ms stall is absurd; RTT kills it.
    assert m.breakeven_bw_mbps(35, 2.0, 0.0) > 50000
    assert m.breakeven_bw_mbps(35, 2.0, 2.0) is None
    assert m.breakeven_bw_mbps(35, 30.0, 0.0) < \
        m.breakeven_bw_mbps(35, 10.0, 0.0)


def test_pi5_preset_roles():
    pi5 = m.pi5_preset()
    assert pi5.ram_gb == 8.0 and pi5.bw_mbps == 1000.0 and pi5.always_on
    assert pi5.pi_speed < 1.0  # A76 Pi 5 is not faster than the SD855
    cap = m.capacity(pi5)
    assert cap["can_hold_full_pack"]        # on NVMe storage...
    assert pi5.ram_gb < m.PACK_GB           # ...but not in RAM
    # Pi 5 verify/layer/expert roles all at/below phone-alone, none 20.
    roles = m.pi5_roles()
    assert roles["verify"][0]["pi_verify_ms"] > \
        m.max_pi_verify_ms(10.0, 0.56, 20.0)
    assert roles["verify_tok_s_compute_only"] < m.phone_alone_tok_s()
    # NVMe streaming only makes verify worse.
    v = [x["pi_verify_ms"] for x in roles["verify"]]
    assert v == sorted(v)
    assert all(x["tok_s"] < 20 for x in roles["layer_serial"])
    assert roles["layer_serial"][1]["tok_s"] < m.phone_alone_tok_s()
    # 40-crossing interleaving is worse than one contiguous crossing.
    assert roles["layer_interleaved_40_crossings"]["tok_s"] < \
        roles["layer_serial"][1]["tok_s"]
    assert all(x["tok_s"] < m.phone_alone_tok_s()
               for x in roles["expert_stream_gbe"])
    # Draft/cache roles: value is acceptance/T uplift.
    d3 = {x["p"]: x["tok_s"] for x in roles["draft"]
          if x["draft_ms"] == 3}
    assert d3[0.56] < 20 <= d3[0.82]
    cache = {x["tok_per_pass"]: x["tok_s"] for x in roles["cache"]}
    assert cache[2.25] < cache[3.0] < 20 <= cache[4.94]
    # Framework host: restores contention loss, never exceeds clean.
    fh = roles["framework_host"]
    assert approx(fh[0]["tok_s_framework_on_phone"],
                  fh[0]["tok_s_framework_on_pi5"])
    assert fh[-1]["tok_s_framework_on_phone"] < \
        fh[-1]["tok_s_framework_on_pi5"]
    assert fh[-1]["extra_hot_experts_per_layer"] > 20
    # Batching: aggregate up, per-sequence down.
    b = roles["batching"]
    assert [x["aggregate_tok_s"] for x in b] == \
        sorted(x["aggregate_tok_s"] for x in b)
    assert [x["per_seq_tok_s"] for x in b] == \
        sorted((x["per_seq_tok_s"] for x in b), reverse=True)


def test_cli_json():
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "pi_split_sim.py"),
         "--json"], capture_output=True, text=True, check=True)
    r = json.loads(out.stdout)
    for key in ("a_pi_drafts", "b_pi_verifies", "c_layer",
                "d_expert_stream", "e_cache", "pi5_8gb", "verdict"):
        assert key in r, key
    assert "pi.dev" in r["pi_identity"]
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "pi_split_sim.py")],
        capture_output=True, text=True, check=True)
    assert "PREPARE Pi 5 IF" in out.stdout
    assert "ESTIMATES" in out.stdout


if __name__ == "__main__":
    test_anchor_and_acceptance()
    test_transfer_math()
    test_monotonicity()
    test_layer_degenerates()
    test_twenty_region_sanity()
    test_pi5_preset_roles()
    test_cli_json()
    print("ALL PASS")
