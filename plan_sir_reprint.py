"""Planner for task ocr-any (and parquet-any): the FC-EROLLGEN rev 2 REPRINT of a SIR final roll ('-FIR-2'), with the OCR output
of the SIR DRAFT roll of the same part as the draft records (kl-final, 2026-12-01). Runs on the hub server (reads the hub's
Postgres read-only through psql, as the other planners); writes the items as JSON for seeding into eci-rolls-all-ocr.

  plan_sir_reprint.py OUT.json [--dry-run] [--states S11] [--acs 4,5] [--parts 1,2] [--new-only] [--partition-base N]
  plan_sir_reprint.py OUT.json --parquet [--states S11] [--acs ...]     parquet-any items (project eci-rolls-all-parquet) for the
                      ACs whose reprint items are all done
  plan_sir_reprint.py OUT.json --ssr [--parquet] [...]   the same for the state's SSR group in SSR (S11 SSR 2025 draft + final,
                      Malayalam): items '<state>/<lang>/<group>/<ac>/<part>' with both rolls (draft first), payload v 5, the set
                      and hints of the AC's SIR items; partition --partition-base (default 300,000,000) + rank x 1,000,000 + AC x
                      1,000 + part

Only the states in REPRINT are planned (2026-12-01: S11 Kerala, Malayalam). Every other state and roll is untouched: the other
planners still leave out '-FIR-2' prints ('other print, no test').
Source of the reprint PDFs: hub project eci-rolls-all-form (fetch-hi, form route): per-PDF record '<roll>/<ac>/<part>' with the
key, AC record '<roll>/<ac>' (lang_used); only ACs whose fetch item '<roll>/<ac>' is 'done' are planned.
Draft records: the done SIR item '<state>/<lang>/<ac>/<part>' of eci-rolls-all-ocr (plan_lang_ocr.py; it read the draft and the
rev 1 final roll) -> payload 'draft_ocr' {"key": "eci-rolls-all-ocr/ocr/<state>/<lang>/<ac>/<part>.jsonl.gz", "roll": draft roll}
(payload v 5, hi_common.DRAFT_OCR_PAYLOAD_V): ocr-any gives the draft roll's records of that file to eci_ocr as --draft-records
(round-3 Malayalam rules ECI_DRAFT_FIELDS / ECI_DRAFT_STAMP: the reprint keeps the draft serial) and to the final_deleted repair.
The draft PDF is not read again. Model set and hints: the SIR item's (malH4 with the AC's 2027 hints for S11 ACs 4-140). A part
without a done SIR item of its own (above the draft part list) takes the set and hints of its AC's SIR items and gets no
draft_ocr (counted 'parts_without_sir_item', 'parts_without_draft').
Language: the reprint's AC lang_used (else the file name's) must be the REPRINT language; other ACs are counted and left out
(S11 ACs 1-3: the reprint is in Kannada, no Kannada set).
Item: key '<state>/<lang>/<roll>/<ac>/<part>' (5 segments, roll group = the reprint roll id: output
ocr/<state>/<lang>/<roll>/<ac>/<part>.jsonl.gz, never the SIR item's path), payload {"state","ac","part","lang","keys":{roll: key},
"hints","model_set","roll_group": roll,"draft_ocr","v":5}.
Partition id: --partition-base (default 100,000,000: above every SIR item of eci-rolls-all-ocr, below the form-route items at
200,000,000) + RANK[state] x 1,000,000 + AC x 1,000 + part.
Parquet items: key '<state>/<lang>/<roll>/<ac>', payload {"state","ac","form_parts","roll_group","lang","ocr_project","rolls","v":4};
output parquet/<state>/<roll>/<lang>/ac_<ac>/data.parquet (only the reprint roll is in the OCR files).
--new-only leaves out parts that have an item in eci-rolls-all-ocr already. --dry-run prints the counts and writes nothing.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hi_common as H  # noqa: E402
import plan_hi_ocr as P  # noqa: E402

SRC = "eci-rolls-all-form"
TARGET = H.OCR_ALL_PROJECT
# state -> the reprint roll, the SIR draft roll whose OCR output gives the draft records, the language, fixed rank (never renumber)
REPRINT = {"S11": {"roll": "S11-2026-FIR-2", "draft": "S11-2026-DR", "lang": "MAL", "rank": 0}}
# --ssr (owner 2026-12-01 08:15): SSR rolls of the same state with the SIR rolls' set and 2027 hints. One item per part with the
# draft and final roll of the group (draft first: its readings are the final's cache and, with draft_records, its draft fill);
# roll group '<state>-<year>-SSR' as plan_form_ocr.py; payload v 5 (only kl-final code takes it). Test 2026-12-01 (3 parts): flag 8-16 %, 0 errors in 21 eye-checked values.
SSR = {"S11": {"group": "S11-2025-SSR", "rolls": ["S11-2025-DR", "S11-2025-FIR"], "lang": "MAL", "rank": 1}}
FILE_LANG = re.compile(r"-(HIN|ENG|TAM|BEN|MAL|TEL|KAN|GUJ|ORI|PAN|ASM|MAR|URD)-\d+-")


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def ints(s):
    return {int(x) for x in s.split(",") if x} if s else None


def reprint_rows(roll):
    return P.psql_json(
        "SELECT record_id, data->>'key' AS key, data->>'file' AS file, (data->>'ac')::int AS ac, (data->>'part')::int AS part, "
        "data->>'lang_used' AS lang_used, data->>'lang' AS lang "
        f"FROM records WHERE project = {P.lit(SRC)}" + P.prefix_cond(roll))


def fetch_done(roll):
    p = roll + "/"
    rows = P.psql_json(f"SELECT key, status FROM queue WHERE project = {P.lit(SRC)} "
                       f"AND key >= {P.lit(p)} AND key < {P.lit(p + 'zzzz')} AND starts_with(key, {P.lit(p)})")
    return {int(r["key"].split("/")[1]): r["status"] for r in rows if r["key"].count("/") == 1 and r["key"].split("/")[1].isdigit()}


def sir_items(state, lang):
    """{(ac, part): (status, payload)} of the SIR items '<state>/<lang>/<ac>/<part>' in eci-rolls-all-ocr."""
    p = f"{state}/{lang}/"
    rows = P.psql_json(f"SELECT key, status, payload FROM queue WHERE project = {P.lit(TARGET)} "
                       f"AND key >= {P.lit(p)} AND key < {P.lit(p + 'zzzz')} AND starts_with(key, {P.lit(p)})")
    out = {}
    for r in rows:
        k = r["key"].split("/")
        if len(k) == 4 and k[2].isdigit() and k[3].isdigit():
            out[(int(k[2]), int(k[3]))] = (r["status"], r["payload"])
    return out


def queued(state, lang, roll):
    p = f"{state}/{lang}/{roll}/"
    rows = P.psql_json(f"SELECT key, status FROM queue WHERE project = {P.lit(TARGET)} "
                       f"AND key >= {P.lit(p)} AND key < {P.lit(p + 'zzzz')} AND starts_with(key, {P.lit(p)})")
    return {r["key"]: r["status"] for r in rows}


def plan_state(st, acs=None, parts_only=None, new_only=False, base=100_000_000):
    cfg = REPRINT[st]
    roll, lang = cfg["roll"], cfg["lang"]
    rows = reprint_rows(roll)
    acr = {r["ac"]: r for r in rows if not r["key"]}
    pdfs = collections.defaultdict(dict)
    for r in rows:
        if r["key"]:
            pdfs[r["ac"]][r["part"]] = r
    done = fetch_done(roll)
    sir = sir_items(st, lang)
    have = queued(st, lang, roll) if new_only else {}
    items, summ = [], collections.Counter()
    left = collections.defaultdict(list)
    for ac in sorted(set(pdfs) | set(acr) | set(done)):
        if acs and ac not in acs:
            continue
        if done.get(ac) != "done":
            left["fetch not done"].append(ac)
            continue
        a = acr.get(ac) or {}
        al = a.get("lang_used") or a.get("lang")
        if not al:
            fl = {m.group(1) for x in pdfs[ac].values() for m in [FILE_LANG.search(x["file"] or "")] if m}
            al = fl.pop() if len(fl) == 1 else None
        if al != lang:
            left[f"lang {al}"].append(ac)
            continue
        for part, x in sorted(pdfs[ac].items()):
            if parts_only and part not in parts_only:
                continue
            key = f"{st}/{lang}/{roll}/{ac}/{part}"
            if key in have:
                summ["parts_queued_already"] += 1
                continue
            s = sir.get((ac, part))
            if not s or s[0] != "done":
                # a reprint part without a SIR item of its own (above the draft's part list): the set and hints of the AC's
                # other SIR items, no draft records
                acsp = [v[1] for (a2, _), v in sorted(sir.items()) if a2 == ac and v[0] == "done"]
                if not acsp or len({(x.get("model_set"), x.get("hints")) for x in acsp}) != 1:
                    left["part without a done SIR item, AC set unclear"].append(f"{ac}/{part}")
                    continue
                summ["parts_without_sir_item"] += 1
                s = ("done", {"model_set": acsp[0].get("model_set"), "hints": acsp[0].get("hints"), "keys": {}})
            sp = s[1]
            ms_name = sp.get("model_set")
            ms = H.MODEL_SETS.get(ms_name)
            if not ms or H.set_lang(ms) != lang:
                left[f"SIR item set {ms_name}"].append(f"{ac}/{part}")
                continue
            pl = {"state": st, "ac": ac, "part": part, "lang": lang, "keys": {roll: x["key"]}, "hints": sp.get("hints"),
                  "model_set": ms_name, "roll_group": roll, "v": H.FORMLANG_PAYLOAD_V}
            if ms.get("hints") == "required" and not sp.get("hints"):
                left["set needs hints, SIR item has none"].append(f"{ac}/{part}")
                continue
            if ms.get("draft_records") and cfg["draft"] in (sp.get("keys") or {}):
                pl["draft_ocr"] = {"key": f"{TARGET}/{H.ocr_base(st, ac, None, lang)}/{part}.jsonl.gz", "roll": cfg["draft"]}
                pl["v"] = H.DRAFT_OCR_PAYLOAD_V
                summ["parts_with_draft"] += 1
            else:
                summ["parts_without_draft"] += 1
            summ[f"set {ms_name}"] += 1
            items.append({"key": key, "partition_id": base + cfg["rank"] * 1_000_000 + ac * 1000 + part, "payload": pl})
        summ["acs_planned"] += 1
    summ["items"] = len(items)
    return items, {"state": st, "roll": roll, **dict(summ), "left_out": {k: v for k, v in sorted(left.items())}}


def plan_ssr(st, acs=None, parts_only=None, new_only=False, base=300_000_000):
    """--ssr: draft + final items of the state's SSR group, set and hints of the AC's done SIR items (all the same per AC)."""
    cfg = SSR[st]
    grp, rolls, lang = cfg["group"], cfg["rolls"], cfg["lang"]
    sir = sir_items(st, lang)
    have = queued(st, lang, grp) if new_only else {}
    pdfs, langs, done = collections.defaultdict(dict), collections.defaultdict(set), {}
    for roll in rolls:
        done[roll] = fetch_done(roll)
        for r in reprint_rows(roll):
            if r["key"]:
                pdfs[(r["ac"], r["part"])][roll] = r
            else:
                langs[r["ac"]].add(r.get("lang_used") or r.get("lang"))
    items, summ, left = [], collections.Counter(), collections.defaultdict(list)
    for ac in sorted({a for a, _ in pdfs} | set(langs)):
        if acs and ac not in acs:
            continue
        if any(done[r].get(ac) not in ("done", None) for r in rolls) or not any(done[r].get(ac) == "done" for r in rolls):
            left["fetch not done"].append(ac)
            continue
        if langs[ac] != {lang}:
            left[f"lang {sorted(map(str, langs[ac]))}"].append(ac)
            continue
        acsp = {(v[1].get("model_set"), v[1].get("hints")) for (a2, _), v in sir.items() if a2 == ac and v[0] == "done"}
        if len(acsp) != 1:
            left["SIR set / hints of the AC unclear"].append(ac)
            continue
        ms_name, hints = acsp.pop()
        ms = H.MODEL_SETS.get(ms_name)
        if not ms or H.set_lang(ms) != lang or (ms.get("hints") == "required" and not hints):
            left[f"SIR set {ms_name}"].append(ac)
            continue
        for (a2, part), by in sorted(pdfs.items()):
            if a2 != ac or (parts_only and part not in parts_only):
                continue
            key = f"{st}/{lang}/{grp}/{ac}/{part}"
            if key in have:
                summ["parts_queued_already"] += 1
                continue
            summ["parts_two_rolls" if len(by) == len(rolls) else "parts_one_roll"] += 1
            pl = {"state": st, "ac": ac, "part": part, "lang": lang, "keys": {r: by[r]["key"] for r in H.roll_order(by)},
                  "hints": hints, "model_set": ms_name, "roll_group": grp,
                  # v 5 (no draft_ocr): workers of older code (e.g. the GPU boxes, whose CRNN path is not gated for Malayalam)
                  # give the item back; only kl-final code (the CPU boxes) runs it
                  "v": H.DRAFT_OCR_PAYLOAD_V}
            summ[f"set {ms_name}"] += 1
            items.append({"key": key, "partition_id": base + cfg["rank"] * 1_000_000 + ac * 1000 + part, "payload": pl})
        summ["acs_planned"] += 1
    summ["items"] = len(items)
    return items, {"state": st, "group": grp, **dict(summ), "left_out": {k: v for k, v in sorted(left.items())}}


def plan_parquet(st, acs=None, ssr=False):
    cfg = SSR[st] if ssr else REPRINT[st]
    roll, lang = (cfg["group"] if ssr else cfg["roll"]), cfg["lang"]
    q = queued(st, lang, roll)
    by = collections.defaultdict(list)
    for k, s in q.items():
        ac, part = k.split("/")[3:5]
        by[int(ac)].append((int(part), s))
    items, summ = [], collections.Counter()
    for ac, parts in sorted(by.items()):
        if acs and ac not in acs:
            continue
        if all(s == "done" for _, s in parts):
            items.append({"key": f"{st}/{lang}/{roll}/{ac}", "partition_id": 100_000_000 + cfg["rank"] * 1000 + ac,
                          "payload": {"state": st, "ac": ac, "form_parts": sorted(p for p, _ in parts), "roll_group": roll,
                                      "lang": lang, "ocr_project": TARGET, "rolls": list(cfg["rolls"]) if ssr else [roll],
                                      "v": H.FORMLANG_PAYLOAD_V}})
            summ["acs_ready"] += 1
        else:
            summ["acs_not_ready"] += 1
    return items, dict(summ)


def main():
    out = sys.argv[1]
    ssr = "--ssr" in sys.argv
    table = SSR if ssr else REPRINT
    states = [s for s in (arg("--states") or ",".join(table)).split(",") if s]
    bad = [s for s in states if s not in table]
    if bad:
        raise SystemExit(f"no plan for {bad} (has {sorted(table)})")
    acs = ints(arg("--acs"))
    items, summs = [], []
    for st in states:
        if "--parquet" in sys.argv:
            it, sm = plan_parquet(st, acs, ssr)
        elif ssr:
            it, sm = plan_ssr(st, acs, ints(arg("--parts")), "--new-only" in sys.argv, int(arg("--partition-base", "300000000")))
        else:
            it, sm = plan_state(st, acs, ints(arg("--parts")), "--new-only" in sys.argv, int(arg("--partition-base", "100000000")))
        items += it
        summs.append(sm)
    print(json.dumps(summs, indent=1)[:4000])
    if "--dry-run" not in sys.argv:
        json.dump(items, open(out, "w"), ensure_ascii=False)
        json.dump(summs, open(out + ".summary.json", "w"), ensure_ascii=False, indent=1)
        print(f"{len(items)} items -> {out}")


if __name__ == "__main__":
    main()
