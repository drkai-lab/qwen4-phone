#!/usr/bin/env python3
"""Tests for quant/draft_train/gen_pi_traces.py rendering/mask (no vocab:
a stub tokenizer maps chars to ids, specials still single ids)."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "quant", "draft_train"))
import gen_pi_traces as g  # noqa: E402


class StubTok:
    def push_text(self, text):
        out = []
        while text:
            hit = None
            for t, tid in g.SPECIALS:
                f = text.find(t)
                if f >= 0 and (hit is None or f < hit[0]):
                    hit = (f, t, tid)
            if hit is None:
                out.extend(ord(c) + 10 for c in text)
                break
            f, t, tid = hit
            out.extend(ord(c) + 10 for c in text[:f])
            out.append(tid)
            text = text[f + len(t):]
        return out


def test_render_mask_and_tools():
    tok = StubTok()
    turns = [("user", "直して"),
             ("assistant", "見ます。\n" + g.render_call("read", {"path": "a.py"})),
             ("tool", "x = 1"),
             ("assistant", "完了。")]
    ids, mask, text = g.render_conversation(tok, "/home/kai/p", turns)
    assert len(ids) == len(mask)
    assert "<tools>" in text and '"name": "read"' in text
    assert "<function=read>" in text and "<parameter=path>" in text
    # supervised = assistant content + im_end only
    sup_text = "".join(chr(i - 10) for i, m in zip(ids, mask)
                       if m and 10 <= i < 248000)
    assert "見ます" in sup_text and "完了" in sup_text
    assert "直して" not in sup_text and "x = 1" not in sup_text
    assert ids.count(g.TOOL_CALL) == 2  # system format example + the call
    assert mask[len(ids) - 1 - ids[::-1].index(g.TOOL_CALL)] == 1


def test_scenarios_all_kinds():
    rng = random.Random(1)
    domains = set()
    for i in range(12):
        domain, cwd, turns = g.scenario(rng, i)
        domains.add(domain)
        assert turns[0][0] == "user" and turns[-1][0] == "assistant"
        assert any("<tool_call>" in t for r, t in turns if r == "assistant")
    assert domains == {"pi-ja", "pi-en", "pi-code"}


if __name__ == "__main__":
    test_render_mask_and_tools()
    test_scenarios_all_kinds()
    print("ok")
