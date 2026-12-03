import json

from review.audit_chain import GENESIS, append_entry, verify_chain


def test_chain_links_and_verifies(tmp_path):
    log = tmp_path / "audit.jsonl"
    a = append_entry(log, {"event": "x", "file": "a.py"})
    b = append_entry(log, {"event": "y", "file": "b.py"})
    assert a["prev_hash"] == GENESIS and b["prev_hash"] == a["hash"]
    assert verify_chain(log) == (True, None, 2)


def test_tampering_is_detected_with_line_number(tmp_path):
    log = tmp_path / "audit.jsonl"
    for i in range(4):
        append_entry(log, {"event": "e", "n": i})
    lines = log.read_text().splitlines()
    doc = json.loads(lines[1])
    doc["n"] = 999
    lines[1] = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    log.write_text("\n".join(lines) + "\n")
    ok, broken, _ = verify_chain(log)
    assert not ok and broken == 2


def test_deleted_entry_is_detected(tmp_path):
    log = tmp_path / "audit.jsonl"
    for i in range(3):
        append_entry(log, {"event": "e", "n": i})
    lines = log.read_text().splitlines()
    log.write_text(lines[0] + "\n" + lines[2] + "\n")
    ok, broken, _ = verify_chain(log)
    assert not ok and broken == 2


def test_missing_log_is_valid_and_empty(tmp_path):
    assert verify_chain(tmp_path / "none.jsonl") == (True, None, 0)


# ---- independent-review regressions
def test_entries_larger_than_the_tail_block_do_not_reset_the_chain(tmp_path):
    log = tmp_path / "a.jsonl"
    big = append_entry(log, {"event": "big", "blob": "x" * 30000})
    nxt = append_entry(log, {"event": "next"})
    assert nxt["prev_hash"] == big["hash"] != GENESIS
    assert verify_chain(log) == (True, None, 2)


def test_non_object_lines_are_reported_broken_not_crashed(tmp_path):
    for bad in ("[]", "null", "42", '"str"', "{not json"):
        log = tmp_path / "b.jsonl"
        log.write_text(bad + "\n")
        ok, line, _ = verify_chain(log)
        assert not ok and line == 1, bad


def test_unreadable_tail_fails_closed_instead_of_restarting_the_chain(tmp_path):
    import pytest
    from review.audit_chain import AuditChainError

    log = tmp_path / "c.jsonl"
    append_entry(log, {"event": "a"})
    with log.open("a") as fh:
        fh.write('{"event": "half-written')
    with pytest.raises(AuditChainError):
        append_entry(log, {"event": "b"})


def test_hmac_key_prevents_recomputing_a_forged_chain(tmp_path, monkeypatch):
    monkeypatch.setenv("HEALTHRAG_AUDIT_HMAC_KEY", "k" * 16)
    log = tmp_path / "h.jsonl"
    for i in range(3):
        append_entry(log, {"event": "e", "n": i})
    assert verify_chain(log)[0]
    # attacker rewrites entry 2 and recomputes plain SHA-256 hashes (no key): must NOT verify
    import hashlib
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    rows[1]["n"] = 999
    prev = rows[0]["hash"]
    for r in rows[1:]:
        r["prev_hash"] = prev
        body = {k: v for k, v in r.items() if k != "hash"}
        r["hash"] = hashlib.sha256((prev + json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)).encode()).hexdigest()
        prev = r["hash"]
    log.write_text("\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows) + "\n")
    assert not verify_chain(log)[0]
    monkeypatch.delenv("HEALTHRAG_AUDIT_HMAC_KEY")
    assert not verify_chain(tmp_path / "h.jsonl")[0], "a key-signed chain must not verify without the key"


def test_anchor_detects_truncation_and_rewrite(tmp_path):
    from review.audit_chain import head_hash, verify_against_anchor

    log = tmp_path / "d.jsonl"
    for i in range(4):
        append_entry(log, {"event": "e", "n": i})
    anchor = head_hash(log)
    append_entry(log, {"event": "later"})
    assert verify_against_anchor(log, anchor)[0], "growth after the anchor is fine"
    log.write_text("\n".join(log.read_text().splitlines()[:2]) + "\n")  # truncate the tail
    ok, msg = verify_against_anchor(log, anchor)
    assert not ok and "truncated" in msg
    assert not verify_against_anchor(log, "")[0]


def test_append_is_durable_and_locked_across_processes(tmp_path):
    import subprocess, sys
    log = tmp_path / "e.jsonl"
    code = ("import sys; sys.path.insert(0, %r)\nfrom pathlib import Path\nfrom review.audit_chain import append_entry\n"
            "[append_entry(Path(%r), {'event': 'p', 'i': i}) for i in range(25)]") % (str(__import__("pathlib").Path(__file__).resolve().parents[2]), str(log))
    procs = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(4)]
    assert all(p.wait(timeout=60) == 0 for p in procs)
    assert verify_chain(log) == (True, None, 100), "4 concurrent writers must still produce one valid chain"
