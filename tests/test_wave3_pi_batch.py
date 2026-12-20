#!/usr/bin/env python3
"""Host tests: tools/batch_sim.py model invariants + docs/PI.md provider
example validity + nordchat queue/cached-tokens hooks present.
Estimates only; no device or model numbers are claimed here."""
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import batch_sim as bs  # noqa: E402

fails = []


def ck(cond, msg):
    if not cond:
        fails.append(msg)
        print("FAIL", msg)


# calibration: single stream reproduces the 196 ms / 11.48 tok/s estimate
for sc in bs.SCENARIOS:
    ck(abs(bs.pass_ms(1, 2.25, sc) - 196.0) < 1e-9, f"{sc} calibration pass")
    agg, per, _ = bs.rates(1, 2.25, sc)
    ck(abs(agg - 11.48) < 0.01 and agg == per, f"{sc} calibration rate")

# union growth: sublinear, capped at the expert count
ck(bs.union_experts(1) == 8.0, "union(1)=topk")
ck(bs.union_experts(2) < 16.0, "union sublinear")
ck(bs.union_experts(10_000) == 256.0, "union capped")
ck(all(bs.union_experts(n) < bs.union_experts(n + 1) for n in range(1, 60)),
   "union monotone")

# batching: aggregate rises with B, per-agent falls, both scenarios
for sc in bs.SCENARIOS:
    aggs = [bs.rates(b, 2.25, sc)[0] for b in range(1, 9)]
    pers = [bs.rates(b, 2.25, sc)[1] for b in range(1, 9)]
    ck(all(x < y for x, y in zip(aggs, aggs[1:])), f"{sc} agg increasing")
    ck(all(x > y for x, y in zip(pers, pers[1:])), f"{sc} per-agent decreasing")
    # batched aggregate beats the serial cap, per-agent beats serial fair share
    ck(aggs[3] > aggs[0], f"{sc} B=4 agg beats serial")
    ck(pers[3] > aggs[0] / 4, f"{sc} B=4 per-agent beats serial fair share")

# headline answers (estimates, pinned so doc numbers cannot drift silently)
ck(bs.min_b_for_aggregate(20.0, 2.25, "optimistic") == 4, "optimistic 20 at B=4")
ck(bs.min_b_for_aggregate(20.0, 3.0, "optimistic") == 3, "optimistic T=3 20 at B=3")
ck(bs.min_b_for_aggregate(20.0, 2.25, "central") == 22, "central 20 only at B=22")
ck(abs(bs.rates(4, 2.25, "central")[0] - 16.31) < 0.01, "central B=4 agg 16.31")
ck(abs(bs.rates(4, 2.25, "optimistic")[1] - 5.17) < 0.01, "optimistic B=4 per 5.17")
# speculation helps at every B; T=1 is the no-draft floor
ck(bs.rates(4, 3.0, "central")[0] > bs.rates(4, 2.25, "central")[0]
   > bs.rates(4, 1.0, "central")[0], "T ordering at B=4")

# KV / RAM arithmetic against the manifest constants
ck(bs.CTX_BYTES_PER_TOKEN == 27796, "ctx bytes/token from manifest")
ck(abs(bs.kv_gb(1, 16384) - 0.455) < 0.001, "16k ctx = 0.46 GB")
ck(abs(bs.kv_gb(4, 16384) - 4 * bs.kv_gb(1, 16384)) < 1e-12, "KV linear in B")
ck(19_000 < bs.ctx_pool_tokens(192) < 21_000, "hot=192 pool ~20k tokens")
ck(bs.ctx_pool_tokens(160) > 4 * 16384 // 2, "hot=160 pool covers B=4x8k+")
ck(bs.ctx_pool_tokens(224) == 0, "hot=224 does not fit with fixed 4.96 GB")
ck(abs(bs.shared_prefix_saving_gb(4, 2048) - 0.171) < 0.001, "prefix saving B=4")
ck(bs.shared_prefix_saving_gb(1, 2048) == 0, "no saving at B=1")

# docs/PI.md provider example: valid JSON, fields Pi requires, id matches server
pi_md = open(os.path.join(ROOT, "docs", "PI.md")).read()
blocks = re.findall(r"```json\n(.*?)```", pi_md, re.S)
ck(len(blocks) == 1, "exactly one json example in PI.md")
cfg = json.loads(blocks[0])
prov = cfg["providers"]["qwen4-phone"]
ck(prov["api"] == "openai-completions", "provider api")
ck(prov["baseUrl"].endswith(":8080/v1"), "baseUrl ends /v1 on nordchat port")
ck(bool(prov.get("apiKey")), "dummy apiKey present (Pi needs one to list model)")
model = prov["models"][0]
ck(0 < model["contextWindow"] <= 32768, "contextWindow set to a real phone ctx")
ck(0 < model["maxTokens"] < model["contextWindow"], "maxTokens sane")
ck(model["compat"]["maxTokensField"] == "max_tokens", "maxTokensField matches server")
nordchat = open(os.path.join(ROOT, "engine", "chat", "nordchat.c")).read()
ck(f'#define MODEL_ID "{model["id"]}"' in nordchat, "model id matches nordchat MODEL_ID")

# nordchat hooks this change added (queue, cached_tokens, SSE comment)
ck("eng_lock_queue" in nordchat and "NORD_QUEUE_S" in nordchat, "queue hook present")
ck("prompt_tokens_details" in nordchat and "cached_tokens" in nordchat,
   "cached_tokens reported")
ck('": nordchat\\n\\n"' in nordchat, "SSE comment up front")

if fails:
    print(f"{len(fails)} failures")
    sys.exit(1)
print("test_wave3_pi_batch: all ok")
