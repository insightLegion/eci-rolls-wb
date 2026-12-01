"""kl-final (2026-12-01): payload v 5 'draft_ocr' of task ocr-any and planner plan_sir_reprint.py. Offline: no network, no OCR."""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SCRAPE_POOL_PROJECT", "eci-rolls-test")
import hi_common as H  # noqa: E402
import pytest  # noqa: E402

ROLL = "S11-2026-FIR-2"
PDF = f"eci-rolls-all-form/pdf/{ROLL}/5/2026-FC-EROLLGEN-S11-5-SIR-FinalRoll-Revision2-MAL-1-WI.pdf"
DRAFT = "eci-rolls-all-ocr/ocr/S11/MAL/5/1.jsonl.gz"
HINTS = "eci-rolls-ssr-text/hints/S11-2027-DR/5.jsonl.gz"


def _item(**kw):
    pl = {"state": "S11", "ac": 5, "part": 1, "lang": "MAL", "keys": {ROLL: PDF}, "hints": HINTS, "model_set": "malH4",
          "roll_group": ROLL, "draft_ocr": {"key": DRAFT, "roll": "S11-2026-DR"}, "v": 5}
    pl.update(kw)
    return {"key": f"S11/MAL/{ROLL}/5/1", "payload": pl}


def _fetch(draft_sets=("malH4",)):
    def fetch(keys, dest):
        got = {}
        for k in keys:
            p = os.path.join(dest, k.replace("/", "__"))
            if k == DRAFT:      # the SIR item's file: draft + rev 1 final records
                with gzip.open(p, "wt", encoding="utf-8") as f:
                    for i, s in enumerate(draft_sets):
                        f.write(json.dumps({"roll": "S11-2026-DR", "serial_no": str(i + 1), "epic": "UAZ0000001",
                                            "source": "2026-EROLLGEN-S11-5-SIR-DraftRoll-Revision1-MAL-1-WI.pdf",
                                            "ocr_model_set": s}) + "\n")
                    f.write(json.dumps({"roll": "S11-2026-FIR", "serial_no": "1", "ocr_model_set": "malH4"}) + "\n")
            elif k.endswith(".gz"):
                with gzip.open(p, "wt", encoding="utf-8") as f:
                    f.write(json.dumps({"epic": "UAZ0000001", "name": "x"}) + "\n")
            else:
                open(p, "wb").write(b"%PDF-")
            got[k] = p
        return got
    return fetch


def _fake_eci(calls, seen):
    def run(cmd, env, timeout=3600):
        calls.append(list(cmd))
        if "--draft-records" in cmd:
            seen.extend(json.loads(l) for l in open(cmd[cmd.index("--draft-records") + 1]))
        out = cmd[cmd.index("--out") + 1]
        src = os.path.basename(cmd[2])
        rec = {"source": src, "page": 3, "box": 0, "kind": "SIR", "lang": "MAL", "serial_no": "1", "epic": "UAZ0000001", "flags": []}
        open(out, "w").write(json.dumps(rec) + "\n")
        json.dump({"pdfs": [{"pdf": src, "records": 1, "draft_fill": {"matched": 1}}], "voter_pages": 1}, open(out + ".summary.json", "w"))

        class RU:
            ru_utime, ru_stime = 1.0, 0.5
        return 0, "", RU()
    return run


@pytest.fixture
def ocr(monkeypatch):
    import ocr_any_task as O
    monkeypatch.setattr(O, "ensure_tessdata", lambda lang: None)
    monkeypatch.setattr(H, "CODE", "0123456789ab")
    monkeypatch.setattr(H, "code_commit", lambda: "0123456789ab")
    return O


def test_payload_v5():
    assert 5 in H.PAYLOAD_VERSIONS and H.DRAFT_OCR_PAYLOAD_V == 5
    assert H.payload_version(_item()["payload"]) == 5
    with pytest.raises(RuntimeError, match="v 5 key"):
        H.payload_version(_item(v=4)["payload"])
    assert H.ocr_base("S11", 5, ROLL, "MAL") == f"ocr/S11/MAL/{ROLL}/5"


def test_do_item_reads_draft_records_from_sir_output(ocr, monkeypatch):
    calls, seen, up, ctx = [], [], [], []
    monkeypatch.setattr(ocr, "_run", _fake_eci(calls, seen))
    real = H.repair_part
    monkeypatch.setattr(H, "repair_part", lambda recs, engines, rules=None, context=None: (ctx.append(context), real(recs, engines, rules, context))[1])
    rec = ocr.do_item(None, _item(), settings={}, fetch=_fetch(), upload=up.extend)
    assert len(calls) == 1      # only the reprint PDF runs; the draft PDF is not read again
    c = calls[0]
    assert c[c.index("--lang") + 1] == "MAL" and "--hint-2027" in c and "--cache-in" not in c
    assert [r["roll"] for r in seen] == ["S11-2026-DR"]        # only the draft roll's records of the SIR file
    assert ctx[0] and ctx[0][0]["roll"] == "S11-2026-DR"       # and the same records for the final_deleted repair
    assert [u[0] for u in up] == [f"ocr/S11/MAL/{ROLL}/5/1.summary.json", f"ocr/S11/MAL/{ROLL}/5/1.jsonl.gz"]
    recs = [json.loads(l) for l in gzip.decompress(up[1][1]).decode().splitlines()]
    summ = json.loads(up[0][1])
    assert {r["roll"] for r in recs} == {ROLL}
    assert summ["draft_ocr"]["records"] == 1 and summ["draft_ocr"]["key"] == DRAFT and len(summ["draft_ocr"]["sha256"]) == 64
    assert all(r["draft_ocr_sha256_16"] == summ["draft_ocr"]["sha256"][:16] for r in recs)
    assert rec["draft_ocr"] == summ["draft_ocr"] and rec["roll_group"] == ROLL and rec["lang"] == "MAL"
    assert all(r["ocr_model_set"] == "malH4" and r["hints_used"] is True for r in recs)


def test_do_item_draft_ocr_guards(ocr, monkeypatch):
    monkeypatch.setattr(ocr, "_run", _fake_eci([], []))
    with pytest.raises(RuntimeError, match="by \\['malH3', 'malH4'\\], item set malH4"):     # draft read by another set
        ocr.do_item(None, _item(), settings={}, fetch=_fetch(("malH4", "malH3")), upload=lambda f: None)
    with pytest.raises(RuntimeError, match="no S11-2026-DR records"):
        ocr.do_item(None, _item(), settings={}, fetch=_fetch(()), upload=lambda f: None)
    with pytest.raises(RuntimeError, match="planner error"):       # a draft roll in the item's own keys
        ocr.do_item(None, _item(keys={"S11-2026-DR": PDF.replace(ROLL, "S11-2026-DR"), ROLL: PDF}), settings={},
                    fetch=_fetch(), upload=lambda f: None)
    with pytest.raises(RuntimeError, match="planner error"):       # a set without draft_records
        ocr.do_item(None, _item(model_set="malN2", hints=None), settings={}, fetch=_fetch(), upload=lambda f: None)

    def nodraft(keys, dest):
        got = _fetch()(keys, dest)
        got[DRAFT] = None
        return got
    with pytest.raises(H.MissingRoll):
        ocr.do_item(None, _item(), settings={}, fetch=nodraft, upload=lambda f: None)


def test_repair_context_final_deleted():
    dr = {"roll": "S11-2026-DR", "source": "x-SIR-DraftRoll-y.pdf", "serial_no": "7", "epic": "UAZ1234567", "name": "draft name",
          "flags": []}
    fin = {"roll": ROLL, "source": "x-SIR-FinalRoll-Revision2-y.pdf", "serial_no": "7", "epic": "UAZ1234567", "name": "noise",
           "not_voter_box": True, "flags": ["name"] * 6, "readings": {}}
    recs = [dict(fin)]
    assert H.repair_part(recs, ["a", "b"], rules={})["final_deleted"] == 0     # without the draft: stays page noise
    recs = [dict(fin)]
    out = H.repair_part(recs, ["a", "b"], rules={}, context=[dr])
    assert out["final_deleted"] == 1 and recs[0]["name"] == "draft name" and recs[0]["deleted_in_final"] and len(recs) == 1


def test_plan_sir_reprint(monkeypatch):
    import plan_sir_reprint as R

    def psql(sql):
        if "FROM records" in sql:
            return ([{"record_id": f"{ROLL}/{ac}", "key": None, "file": None, "ac": ac, "part": None, "lang_used": lg, "lang": lg}
                     for ac, lg in ((2, "KAN"), (5, "MAL"), (6, "MAL"))]
                    + [{"record_id": f"{ROLL}/{ac}/{p}", "key": f"eci-rolls-all-form/pdf/{ROLL}/{ac}/f-MAL-{p}-WI.pdf",
                        "file": f"f-MAL-{p}-WI.pdf", "ac": ac, "part": p, "lang_used": None, "lang": None}
                       for ac, p in ((2, 1), (5, 1), (5, 2), (5, 3), (6, 1))])
        if "eci-rolls-all-form" in sql:      # fetch items
            return [{"key": f"{ROLL}/2", "status": "done"}, {"key": f"{ROLL}/5", "status": "done"}, {"key": f"{ROLL}/6", "status": "pending"}]
        if "S11/MAL/S11-2026-FIR-2/" in sql:
            return [{"key": f"S11/MAL/{ROLL}/5/1", "status": "done"}]
        return [{"key": "S11/MAL/5/1", "status": "done", "payload": {"model_set": "malH4", "hints": HINTS,
                                                                     "keys": {"S11-2026-DR": "d", "S11-2026-FIR": "f"}}},
                {"key": "S11/MAL/5/2", "status": "done", "payload": {"model_set": "malH4", "hints": HINTS,
                                                                     "keys": {"S11-2026-FIR": "f"}}}]
    monkeypatch.setattr(R.P, "psql_json", psql)
    items, summ = R.plan_state("S11")
    assert [i["key"] for i in items] == [f"S11/MAL/{ROLL}/5/1", f"S11/MAL/{ROLL}/5/2", f"S11/MAL/{ROLL}/5/3"]
    a, b, c = (i["payload"] for i in items)
    assert "draft_ocr" not in c and c["model_set"] == "malH4" and c["hints"] == HINTS and summ["parts_without_sir_item"] == 1
    assert a["draft_ocr"] == {"key": DRAFT, "roll": "S11-2026-DR"} and a["v"] == 5 and a["keys"] == {ROLL: f"eci-rolls-all-form/pdf/{ROLL}/5/f-MAL-1-WI.pdf"}
    assert "draft_ocr" not in b and b["v"] == 4 and b["roll_group"] == ROLL and b["model_set"] == "malH4"
    assert items[0]["partition_id"] == 100_005_001
    assert summ["left_out"]["lang KAN"] == [2] and summ["left_out"]["fetch not done"] == [6]
    for it in items:
        H.payload_version(it["payload"])
    items, summ = R.plan_state("S11", new_only=True)
    assert [i["key"] for i in items] == [f"S11/MAL/{ROLL}/5/2", f"S11/MAL/{ROLL}/5/3"]
    pq, ps = R.plan_parquet("S11")
    assert pq[0]["key"] == f"S11/MAL/{ROLL}/5" and pq[0]["payload"]["form_parts"] == [1] and pq[0]["payload"]["lang"] == "MAL"
    H.payload_version(pq[0]["payload"])


def test_plan_ssr(monkeypatch):
    import plan_sir_reprint as R

    def psql(sql):
        if "FROM records" in sql:
            roll = "S11-2025-DR" if "S11-2025-DR/" in sql else "S11-2025-FIR"
            rows = [{"record_id": f"{roll}/{ac}", "key": None, "file": None, "ac": ac, "part": None, "lang_used": lg, "lang": lg}
                    for ac, lg in ((2, "KAN"), (5, "MAL"))]
            parts = [(5, 1), (5, 2)] if roll.endswith("DR") else [(5, 1)]
            return rows + [{"record_id": f"{roll}/{ac}/{p}", "key": f"eci-rolls-all-form/pdf/{roll}/{ac}/f-MAL-{p}-WI.pdf", "file": "f",
                            "ac": ac, "part": p, "lang_used": None, "lang": None} for ac, p in parts]
        if "eci-rolls-all-form" in sql:
            roll = "S11-2025-DR" if "S11-2025-DR/" in sql else "S11-2025-FIR"
            return [{"key": f"{roll}/2", "status": "done"}, {"key": f"{roll}/5", "status": "done"}]
        if "S11-2025-SSR/" in sql:
            return []
        return [{"key": "S11/MAL/5/1", "status": "done", "payload": {"model_set": "malH4", "hints": HINTS, "keys": {}}}]
    monkeypatch.setattr(R.P, "psql_json", psql)
    items, summ = R.plan_ssr("S11")
    assert [i["key"] for i in items] == ["S11/MAL/S11-2025-SSR/5/1", "S11/MAL/S11-2025-SSR/5/2"]
    a, b = (i["payload"] for i in items)
    assert list(a["keys"]) == ["S11-2025-DR", "S11-2025-FIR"] and list(b["keys"]) == ["S11-2025-DR"]
    assert a["model_set"] == "malH4" and a["hints"] == HINTS and a["v"] == 5 and "draft_ocr" not in a and a["roll_group"] == "S11-2025-SSR"
    assert items[0]["partition_id"] == 301_005_001 and summ["left_out"] == {"lang ['KAN']": [2]}
    H.payload_version(a)
    assert H.ocr_base("S11", 5, "S11-2025-SSR", "MAL") == "ocr/S11/MAL/S11-2025-SSR/5"


def test_hints_cache(ocr, monkeypatch, tmp_path):
    monkeypatch.setattr(ocr, "_run", _fake_eci([], []))
    monkeypatch.setenv("ECI_HINTS_CACHE", str(tmp_path / "hc"))
    asked = []
    f0 = _fetch()

    def fetch(keys, dest):
        asked.append(list(keys))
        return f0(keys, dest)
    up = []
    r1 = ocr.do_item(None, _item(), settings={}, fetch=fetch, upload=up.extend)
    r2 = ocr.do_item(None, _item(), settings={}, fetch=fetch, upload=up.extend)
    assert HINTS in asked[0] and HINTS not in asked[1]          # the second item reads the box's cached copy
    assert r1["hints_sha256"] == r2["hints_sha256"] and r2["hints_records"] == 1
