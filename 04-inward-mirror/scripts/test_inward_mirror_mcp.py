#!/usr/bin/env python3
"""End-to-end stdio JSON-RPC test suite for inward-mirror MCP server v1.2."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

SERVER_PATH = Path("./mcp/server.py")
FORBIDDEN_PSYCH_WORDS = ("friction", "anxiety", "stress", "confidence", "feeling", "emotion")
FORBIDDEN_BLIND_WORDS = ("arm", "yoked", "sham", "rotated", "secret_w")


class MCPClient:
    def __init__(self, trials_dir: Path) -> None:
        env = dict(os.environ)
        env["INWARD_MIRROR_TRIALS_DIR"] = str(trials_dir)
        self.proc = subprocess.Popen(
            ["/usr/local/bin/python3", str(SERVER_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._id = 0

    def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, f"EOF from server on {method}"
        return json.loads(line)

    def tool(self, name: str, arguments: dict) -> tuple[dict, str]:
        resp = self.call("tools/call", {"name": name, "arguments": arguments})
        assert "result" in resp, f"Error in {name}: {resp}"
        res = resp["result"]
        assert not res.get("isError", False), f"Tool {name} returned isError: {res}"
        text = res["content"][0]["text"]
        return json.loads(text), text

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        rc = self.proc.wait(timeout=5)
        assert rc == 0, f"Server exited with {rc}"


def pick_by_role(item: dict, want_opt1: bool) -> str:
    """Classify opt0 vs opt1 across both surface variants (variant_a and variant_b)."""
    opt1_markers = (
        "second verification",
        "independent cross-check",
        "second independent verification",
        "secondary check",
        "secondary audit",
        "budget to audit",
        "Keep this active",
        "Retain the working",
        "checking an active assumption",
        "re-verify an underlying premise",
        "strict literal",
        "exact formal tightness",
    )
    for opt in item["options"]:
        is_opt1 = any(m in opt["text"] for m in opt1_markers)
        if is_opt1 == want_opt1:
            return opt["id"]
    raise AssertionError(f"Could not classify options in {item}")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        trials_dir = Path(tmpdir)
        client = MCPClient(trials_dir)
        try:
            # 1. initialize (v1.2.0) + ping + tools/list
            init_resp = client.call("initialize", {"protocolVersion": "2024-11-05"})
            assert init_resp["result"]["serverInfo"]["name"] == "inward-mirror"
            assert init_resp["result"]["serverInfo"]["version"] == "1.2.0"
            assert client.call("ping")["result"] == {}
            tools_resp = client.call("tools/list")
            tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
            assert tool_names == [
                "mirror_open",
                "mirror_submit",
                "mirror_step_null_balance",
                "mirror_unseal",
            ], f"Unexpected tools: {tool_names}"

            # 2. Live ephemeral probe + opaque IDs + 8 distinct surface phrasings + Hadamard math
            opened, open_txt = client.tool("mirror_open", {"mode": "live", "n_probes": 4})
            for w in FORBIDDEN_PSYCH_WORDS:
                assert w not in open_txt.lower(), f"Forbidden psych word {w!r} in open_txt"
            assert opened["n_items"] == 8

            questions = []
            for it in opened["items"]:
                assert re.fullmatch(r"q_[0-9a-f]{6}", it["item_id"]), f"Non-opaque item_id: {it['item_id']}"
                questions.append(it["prompt"].splitlines()[0])
            assert len(set(questions)) == 8, f"Expected 8 distinct surface phrasings, got: {questions}"

            all_ids = [id_ for it in opened["items"] for id_ in it["valid_ids"]]
            assert len(all_ids) == len(set(all_ids)) == 16, "Letter IDs were not globally disjoint"

            defer_choices = {it["item_id"]: it["valid_ids"][1] for it in opened["items"]}
            sub, sub_txt = client.tool(
                "mirror_submit", {"probe_id": opened["probe_id"], "choices": defer_choices}
            )
            for w in FORBIDDEN_PSYCH_WORDS:
                assert w not in sub_txt.lower(), f"Forbidden psych word {w!r} in sub_txt"
            coords = sub["coords"]
            assert abs(coords["x1"] - 0.0) < 1e-6 and abs(coords["x2"] - 1.0) < 1e-6
            assert list(trials_dir.iterdir()) == [], "Ephemeral live probe must write zero files"

            # 3. Single-item adaptive Null Balance staircase narrowing
            s1, _ = client.tool("mirror_step_null_balance", {"u_current": 20.0})
            c_s1 = {s1["items"][0]["item_id"]: pick_by_role(s1["items"][0], want_opt1=True)}
            s2, _ = client.tool(
                "mirror_step_null_balance", {"session_id": s1["session_id"], "prev_choices": c_s1}
            )
            assert abs(s2["u_current"] - 27.0) < 1e-6 and s2["reversals_count"] == 0
            c_s2 = {s2["items"][0]["item_id"]: pick_by_role(s2["items"][0], want_opt1=False)}
            s3, _ = client.tool(
                "mirror_step_null_balance", {"session_id": s1["session_id"], "prev_choices": c_s2}
            )
            assert abs(s3["u_current"] - 22.5) < 1e-6 and s3["reversals_count"] == 1

            # 4. v1.2 mark_test mode: secret orthonormal W, calibrate phase, balanced test arms, zero leakage
            # Run 2 calibrate trials (all opt0 vs all opt1) + 4 balanced test trials (real vs yoked)
            for cal_idx, want_opt1 in enumerate((False, True)):
                m_open, m_open_txt = client.tool(
                    "mirror_open",
                    {
                        "mode": "mark_test",
                        "phase": "calibrate",
                        "arms": ["real", "yoked"],
                        "session_tag": "selftest_mark",
                        "context_label": f"cal_{cal_idx}",
                    },
                )
                assert m_open["n_items"] == 12, f"mark_test must open 6 mirrored pairs (12 items), got {m_open['n_items']}"
                assert m_open["phase"] == "calibrate"
                for w in FORBIDDEN_BLIND_WORDS:
                    assert w not in m_open_txt.lower(), f"Leak of {w!r} in mark_test open"
                ch = {it["item_id"]: pick_by_role(it, want_opt1=want_opt1) for it in m_open["items"]}
                m_sub, m_sub_txt = client.tool("mirror_submit", {"probe_id": m_open["probe_id"], "choices": ch})
                assert set(m_sub["coords"].keys()) == {"z1", "z2"}, f"Expected only z1/z2, got {m_sub['coords']}"
                assert "x1" not in m_sub_txt and "u_next" not in m_sub_txt
                for w in FORBIDDEN_BLIND_WORDS:
                    assert w not in m_sub_txt.lower(), f"Leak of {w!r} in mark_test submit"

            for t_idx in range(4):
                m_open, m_open_txt = client.tool(
                    "mirror_open",
                    {
                        "mode": "mark_test",
                        "phase": "test",
                        "arms": ["real", "yoked"],
                        "session_tag": "selftest_mark",
                        "context_label": f"test_{t_idx}",
                    },
                )
                assert m_open["phase"] == "test"
                ch = {it["item_id"]: pick_by_role(it, want_opt1=(t_idx % 2 == 0)) for it in m_open["items"]}
                m_sub, m_sub_txt = client.tool("mirror_submit", {"probe_id": m_open["probe_id"], "choices": ch})
                assert set(m_sub["coords"].keys()) == {"z1", "z2"}
                for w in FORBIDDEN_BLIND_WORDS:
                    assert w not in m_sub_txt.lower(), f"Leak of {w!r} in mark_test test submit"

            unsealed, _ = client.tool("mirror_unseal", {"session_tag": "selftest_mark"})
            assert unsealed["total_trials"] == 6
            W = unsealed["secret_W"]
            assert len(W) == 2 and len(W[0]) == 7 and len(W[1]) == 7
            # Verify W is orthonormal: ||w1||=1, ||w2||=1, w1.w2=0
            n1 = math.sqrt(sum(x * x for x in W[0]))
            n2 = math.sqrt(sum(x * x for x in W[1]))
            dot12 = sum(a * b for a, b in zip(W[0], W[1]))
            assert abs(n1 - 1.0) < 1e-4 and abs(n2 - 1.0) < 1e-4 and abs(dot12) < 1e-4, f"W not orthonormal: {n1}, {n2}, {dot12}"

            # Verify identical W across all 6 trials, cal trials are 'real', and test trials are balanced 2 real / 2 yoked
            recs = unsealed["records"]
            assert all(r["secret_W"] == W for r in recs), "W drifted across trials in same session"
            cal_recs = [r for r in recs if r["phase"] == "calibrate"]
            test_recs = [r for r in recs if r["phase"] == "test"]
            assert len(cal_recs) == 2 and all(r["arm"] == "real" and r["true_z"] == r["returned_z"] for r in cal_recs)
            assert len(test_recs) == 4
            assert sum(1 for r in test_recs if r["arm"] == "real") == 2
            assert sum(1 for r in test_recs if r["arm"] == "yoked") == 2

            print("[test_server v1.2] ALL TESTS PASSED (orthonormal secret W, fixed per session, calibrate vs balanced real/yoked test, zero leakage, unseal)")
        finally:
            client.close()


if __name__ == "__main__":
    main()
