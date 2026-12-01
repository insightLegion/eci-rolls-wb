"""formlang (2026-11-30): English form-route items (payload v 4: lang + roll_group), planner plan_form_lang_ocr.py.
Offline: no network, no OCR (hub database replaced by injected rows)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SCRAPE_POOL_PROJECT", "eci-rolls-test")
import hi_common as H  # noqa: E402
import plan_form_lang_ocr as L  # noqa: E402
import pytest  # noqa: E402


def test_payload_v4_and_paths():
    assert H.FORMLANG_PAYLOAD_V == 4 and H.PAYLOAD_V == 3 and 4 in H.PAYLOAD_VERSIONS
    assert H.payload_version({"v": 4, "lang": "ENG", "roll_group": "S05-2025-SSR"}) == 4
    with pytest.raises(RuntimeError, match="planner error"):
        H.payload_version({"v": 3, "lang": "ENG", "roll_group": "S05-2025-SSR"})
    assert H.ocr_base("S05", 13, "S05-2025-SSR", "ENG") == "ocr/S05/ENG/S05-2025-SSR/13"
    assert H.ocr_base("S05", 13, None, "ENG") == "ocr/S05/ENG/13"            # SIR path unchanged
    assert H.ocr_base("S08", 55, "S08-2025-SSR") == "ocr/S08/S08-2025-SSR/55"  # Hindi form path unchanged


def test_classify():
    assert L.group_of("S05-2024-GEN-FIR") == ("S05-2024-GEN-FIR", "GE", 2024)
    assert L.group_of("S03-2026-DR") == ("S03-2026-SSR", "SSR", 2026)
    for roll, why in (("S05-2025-SUPP-4", "supplement"), ("S25-2026-SUPP-JO-A-2", "adjudication"), ("S13-2026-BY-DR", "bye"),
                      ("S03-2026-FIR-2", "FIR-2"), ("S06-2027-DR", "2027")):
        assert L.group_of(roll) is None and why in L.classify(roll)[0], roll
    assert L.slot("GE", 2024) == 0 and L.slot("SSR", 2026) == 5


def _pdf(roll, ac, part, lang="ENG"):
    f = f"2025-EROLLGEN-{roll[:3]}-{ac}-Roll-Revision1-{lang}-{part}-WI.pdf"
    return {"record_id": f"{roll}/{ac}/{part}", "key": f"eci-rolls-all-form/pdf/{roll}/{ac}/{f}", "file": f, "ac": ac, "part": part}


def _acr(roll, ac, parts, lang="ENG"):
    return {"record_id": f"{roll}/{ac}", "key": None, "file": None, "ac": ac, "part": None, "part_numbers": list(parts),
            "extra_parts": [], "missing": [], "lang": lang}


ROWS = {
    "S05-2025-DR": [_acr("S05-2025-DR", 13, [1, 2]), _pdf("S05-2025-DR", 13, 1), _pdf("S05-2025-DR", 13, 2),
                    _acr("S05-2025-DR", 14, [1]), _pdf("S05-2025-DR", 14, 1)],
    "S05-2025-FIR": [_acr("S05-2025-FIR", 13, [1, 2]), _pdf("S05-2025-FIR", 13, 1),   # part 2: no final PDF -> one-roll part
                     _acr("S05-2025-FIR", 14, [1]), _pdf("S05-2025-FIR", 14, 1)],
    "S05-2024-GEN-FIR": [_acr("S05-2024-GEN-FIR", 13, [1]), _pdf("S05-2024-GEN-FIR", 13, 1)],
    "S03-2025-DR": [_acr("S03-2025-DR", 1, [1], "ASM"), _pdf("S03-2025-DR", 1, 1, "ASM"),
                    _acr("S03-2025-DR", 113, [7]), _pdf("S03-2025-DR", 113, 7)],
}
ROLLS = {"S05-2025-DR": {13: "done", 14: "done"}, "S05-2025-FIR": {13: "done", 14: "pending"},
         "S05-2024-GEN-FIR": {13: "done", 15: "failed"}, "S05-2025-SUPP-4": {13: "parked"},
         "S03-2025-DR": {1: "done", 113: "done"}, "S03-2026-FIR-2": {113: "done"}}


def _plan(**kw):
    return L.plan(rolls=ROLLS, rows_of=lambda r: ROWS.get(r, []), planned=kw.pop("planned", set()),
                  hints_ready=kw.pop("hints_ready", {"S05": ({13}, {}), "S03": (set(), {})}), **kw)


def test_plan_items_keys_sets_and_counts():
    items, summ, other = _plan()
    by = {i["key"]: i for i in items}
    assert sorted(by) == ["S03/ENG/S03-2025-SSR/113/7", "S05/ENG/S05-2024-GEN-FIR/13/1", "S05/ENG/S05-2025-SSR/13/1",
                          "S05/ENG/S05-2025-SSR/13/2"]
    p = by["S05/ENG/S05-2025-SSR/13/1"]["payload"]
    assert p["v"] == 4 and p["lang"] == "ENG" and p["roll_group"] == "S05-2025-SSR" and list(p["keys"]) == ["S05-2025-DR", "S05-2025-FIR"]
    assert p["model_set"] == "engD" and p["hints"] == "eci-rolls-ssr-text/hints/S05-2027-DR/13.jsonl.gz"
    assert list(by["S05/ENG/S05-2025-SSR/13/2"]["payload"]["keys"]) == ["S05-2025-DR"]
    q = by["S03/ENG/S03-2025-SSR/113/7"]["payload"]
    assert q["model_set"] == "engK11" and q["hints"] is None
    for it in items:      # base path of the task code
        pl = it["payload"]
        assert H.ocr_base(pl["state"], pl["ac"], pl["roll_group"], pl["lang"]) == "ocr/" + it["key"].rsplit("/", 1)[0]
        assert H.payload_version(pl) == 4 and len(it["key"].split("/")) == 5
    s = summ["S05/S05-2025-SSR"]
    assert s["acs_done"] == 1 and s["acs_waiting_fetch"] == 1 and s["parts_one_roll"] == 1 and s["pdfs"] == 3
    assert summ["S05/S05-2024-GEN-FIR"]["acs_waiting_fetch"] == 1
    assert summ["S03/S03-2025-SSR"]["acs_other_lang"] == {"ASM": 1} and other == {"S03": {"ASM": [1]}}
    assert summ["excluded: supplement"] == {"S05": 1} and summ["excluded: other print (FIR-2 / no test)"] == {"S03": 1}
    assert by["S05/ENG/S05-2025-SSR/13/1"]["partition_id"] == 200_000_000 + 3 * 1_000_000 + 13_001


def test_plan_no_hints_new_only_hold():
    items, _, _ = _plan(use_hints=False)
    assert {i["payload"]["model_set"] for i in items} == {"engK11"} and all(i["payload"]["hints"] is None for i in items)
    items, summ, _ = _plan(planned={("S05", "S05-2025-SSR", 13)})
    assert not [i for i in items if "/S05-2025-SSR/" in i["key"]] and summ["S05/S05-2025-SSR"]["acs_planned_before"] == 1
    rows = dict(ROLLS, **{"S25-2024-GEN-FIR": {5: "done"}})
    ROWS["S25-2024-GEN-FIR"] = [_acr("S25-2024-GEN-FIR", 5, [1]), _pdf("S25-2024-GEN-FIR", 5, 1)]
    try:
        items, summ, _ = L.plan(rolls=rows, rows_of=lambda r: ROWS.get(r, []), planned=set(), hints_ready={})
        assert summ["S25/S25-2024-GEN-FIR"]["held_state"] and not [i for i in items if i["key"].startswith("S25/")]
        items, _, _ = L.plan(rolls=rows, rows_of=lambda r: ROWS.get(r, []), planned=set(), hints_ready={}, release={"S25"})
        assert [i for i in items if i["key"].startswith("S25/")]
    finally:
        del ROWS["S25-2024-GEN-FIR"]
