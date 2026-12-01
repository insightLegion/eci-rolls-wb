"""Planner for task ocr-any: the ENGLISH form-route rolls of the non-Hindi states (formlang, 2026-11-30). Runs on the hub server
(reads the hub's Postgres read-only through psql, as plan_form_ocr.py); writes the items as JSON for seeding into eci-rolls-all-ocr.

  plan_form_lang_ocr.py OUT.json [--dry-run] [--new-only] [--states S05,S13] [--types GE,SSR] [--acs 1,2] [--parts 1,10]
                        [--no-hints] [--hint-set engD] [--nohint-set engK11] [--release S25] [--include-partial]
                        [--partition-base N] [--resets OUT.sql] [--show-other-lang]

Source: hub project eci-rolls-all-form (task fetch-hi, form route; the non-Hindi states). Queue item '<roll id>/<ac>' per AC roll
('done' = every part of that AC roll the portal serves is stored; 'parked' = supplements, never planned), AC record
'<roll id>/<ac>' (lang / lang_used, part_numbers, extra_parts, missing), one record per stored PDF '<roll id>/<ac>/<part>' (key).
Roll types and groups: as plan_form_ocr.py (its classify / group_of):
  GE   '<st>-<year>-GEN-FIR' (GE 2024 final roll, print FC-EROLLGEN rev 2): one roll per item, roll group = the roll id.
  SSR  '<st>-<year>-DR' + '<st>-<year>-FIR' (SSR draft / final rev 1, print EROLLGEN) of the SAME year: one item, draft first (the
       draft's readings are the final's cache, and engK11 / engJ fill flagged final fields from the draft: draft_records). Roll
       group '<st>-<year>-SSR'. A year with only one of them -> one-roll items. Years 2024-2026 (Maharashtra 2024, most states
       2025, Assam 2025 + 2026).
  Not planned (counted): supplements (SUPP), adjudication lists (SUPP-JO), bye-elections (BY-), SIR rolls, other prints
  ('-FIR-2' = the FC-EROLLGEN rev 2 reprint of a final roll, S03 / S11 / S22 / S25 / U07 2026; no test yet), and 2027 rolls (the
  2027 SSR draft has a text layer: task ssrtext reads it, no OCR).
Language: ENGLISH ACs only. The language of an (AC, roll group) is lang_used (else lang) of the group's AC records, else the
language in the PDF file names ('-ENG-'). Other languages are counted per state and language (Assam ASM / BEN, Gujarat GUJ, ...)
and left out; an AC whose rolls name different languages is held (counted).
Model set: engD with the AC's 2027 hints when the state's 2027 SSR draft text in eci-rolls-ssr-text ('<st>-2027-DR/<ac>') is in
English and complete (plan_hi_ocr.ssr_done rules); else engK11 (no hints). --no-hints: engK11 everywhere. --hint-set /
--nohint-set choose other ENG sets. Roll year = the roll id's year (eci_ocr --roll-year: GE 2024 / SSR 2024 age gap 3 to the 2027
hints, SSR 2025 gap 2, SSR 2026 gap 1; year < 2026 also switches on the GE stamp template of the Hindi segmenter, which the
English segmenter does not use).
HELD states (planned only with --release ST): S25 West Bengal (plan_lang_ocr.py HOLD: English final rolls without their draft stay
below target with engK11; its GE 2024 roll is a final roll without a draft).
Item: key '<state>/ENG/<roll group>/<ac>/<part>' (5 segments: never the same as an English / Tamil SIR key '<state>/<lang>/<ac>/
<part>' of eci-rolls-all-ocr, whose third segment is a number, and plan_lang_ocr.py's --new-only / --parquet read only 4-segment
keys). Payload {"state","ac","part","lang":"ENG","keys":{roll id: bucket key},"hints","model_set","roll_group","v":4} (+
"extra_rolls"); v 4 = hi_common.FORMLANG_PAYLOAD_V (lang + roll_group in one item; workers of older code give it back untried).
Output ocr/<state>/ENG/<roll group>/<ac>/<part>.jsonl.gz (+ .summary.json), hi_common.ocr_base.
Only AC rolls whose fetch item is 'done' are planned; a group waits until every roll of the group that has a queue item for the
AC is done (--include-partial plans it with the done rolls; --resets later gives the item the other roll). Parts = PDFs stored;
a part with the PDF of one roll of a two-roll group is planned with that roll (counted: parts_one_roll). Listed parts without a
PDF get no item (counted: the AC records list the AC's CURRENT parts, not the roll's).
--new-only: leaves out (state, roll group, AC) that already have items in eci-rolls-all-ocr (batches as downloads finish).
Partition id (fixed): --partition-base (default 200,000,000: after every SIR item of eci-rolls-all-ocr, whose ids are below
100,000,000) + (FRANK[state] x 8 + slot) x 1,000,000 + AC x 1,000 + part; slot = (year - 2024) x 2 + (0 GE, 1 SSR).
--dry-run prints counts per state / roll group and the left-out ACs per state and language; writes nothing.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hi_common as H  # noqa: E402
import plan_form_ocr as F  # noqa: E402
import plan_hi_ocr as P  # noqa: E402

SRC = "eci-rolls-all-form"
TARGET = H.OCR_ALL_PROJECT
LANG = "ENG"
# Fixed partition rank per state (never renumber; a new state gets the next free rank)
FRANK = {"S05": 0, "S14": 1, "U01": 2, "S02": 3, "S13": 4, "S01": 5, "S03": 6, "S10": 7, "S15": 8, "S16": 9, "S17": 10,
         "S21": 11, "S29": 12, "U03": 13, "S22": 14, "U07": 15, "S25": 16, "S23": 17, "U06": 18, "U09": 19, "S11": 20, "S18": 21,
         "S19": 22, "S06": 23}
NAMES = {"S01": "Andhra Pradesh", "S02": "Arunachal Pradesh", "S03": "Assam", "S05": "Goa", "S06": "Gujarat", "S10": "Karnataka",
         "S11": "Kerala", "S13": "Maharashtra", "S14": "Manipur", "S15": "Meghalaya", "S16": "Mizoram", "S17": "Nagaland",
         "S18": "Odisha", "S19": "Punjab", "S21": "Sikkim", "S22": "Tamil Nadu", "S23": "Tripura", "S25": "West Bengal",
         "S29": "Telangana", "U01": "Andaman & Nicobar", "U03": "Dadra & Nagar Haveli, Daman & Diu", "U06": "Lakshadweep",
         "U07": "Puducherry", "U09": "Ladakh"}
HOLD = {"S25": "West Bengal: English final rolls without their draft stay below target with engK11 (plan_lang_ocr HOLD, job4); "
               "--release S25 to plan"}
FILE_LANG = re.compile(r"-(HIN|ENG|TAM|BEN|MAL|TEL|KAN|GUJ|ORI|PAN|ASM|MAR|URD)-\d+-")


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def classify(roll):
    """roll id -> (type GE / SSR-DR / SSR-FIR or 'excluded: ...', year). plan_form_ocr.classify + 2027 rolls excluded."""
    t, y = F.classify(roll)
    if y is not None and y >= 2027 and not t.startswith("excluded"):
        return "excluded: 2027 roll (text layer, task ssrtext)", y
    if t == "excluded: SIR (plan_hi_ocr.py)":
        return "excluded: SIR roll (plan_lang_ocr.py)", y
    if t == "excluded: other print (no gold)":
        return "excluded: other print (FIR-2 / no test)", y
    return t, y


def group_of(roll):
    t, _ = classify(roll)
    return None if t.startswith("excluded") or t == "other" else F.group_of(roll)


def slot(gtype, year):
    s = (year - 2024) * 2 + (0 if gtype == "GE" else 1)
    if not 0 <= s < 8:
        raise SystemExit(f"no partition slot for {gtype} {year} (planner covers 2024-2027)")
    return s


def form_rolls():
    """{roll id: {ac: queue status}} of every AC roll item of eci-rolls-all-form (one read of that project's queue)."""
    rows = P.psql_json(f"SELECT key, status FROM queue WHERE project = {P.lit(SRC)}")
    out = collections.defaultdict(dict)
    for r in rows:
        roll, _, ac = r["key"].partition("/")
        if ac.isdigit():
            out[roll][int(ac)] = r["status"]
    return out


def roll_rows(roll):
    """Per-PDF and per-AC hub records of one roll of eci-rolls-all-form (primary-key range: project, record_id prefix)."""
    return P.psql_json(
        "SELECT record_id, data->>'key' AS key, data->>'file' AS file, (data->>'ac')::int AS ac, (data->>'part')::int AS part, "
        "data->'part_numbers' AS part_numbers, data->'extra_parts' AS extra_parts, data->'missing' AS missing, "
        "coalesce(data->>'lang_used', data->>'lang') AS lang "
        f"FROM records WHERE project = {P.lit(SRC)}" + P.prefix_cond(roll))


def planned_groups():
    """{(state, group, ac)} that already have formlang items in eci-rolls-all-ocr (keys '<st>/<lang>/<group>/<ac>/<part>')."""
    rows = P.psql_json(f"SELECT key FROM queue WHERE project = {P.lit(TARGET)} "
                       "AND length(key) - length(replace(key, '/', '')) = 4")
    out = set()
    for r in rows:
        st, _, g, ac, _ = r["key"].split("/")
        out.add((st, g, int(ac)))
    return out


def eng_hints_ready(st):
    """-> ({ac whose 2027 SSR draft text is English and complete}, {ac: reason not ready}) for the state's '<st>-2027-DR'."""
    roll = f"{st}-2027-DR"
    ready, bad = P.ssr_done(H.SSR_TEXT_PROJECT, roll)
    if not ready and not bad:
        return set(), {}
    langs = {int(r["record_id"].split("/")[1]): r["lang"] for r in P.psql_json(
        f"SELECT record_id, data->>'lang' AS lang FROM records WHERE project = {P.lit(H.SSR_TEXT_PROJECT)}" + P.prefix_cond(roll))
        if r["record_id"].count("/") == 1 and r["record_id"].split("/")[1].isdigit()}
    for ac in list(ready):
        if langs.get(ac) != LANG:
            ready.discard(ac)
            bad[ac] = f"2027 text is {langs.get(ac)}"
    return ready, bad


def plan(states=None, types=None, acs_only=None, parts_only=None, use_hints=True, hint_set="engD", nohint_set="engK11", release=(),
         include_partial=False, new_only=False, base=200_000_000, rolls=None, rows_of=None, planned=None, hints_ready=None):
    """-> (items, summary, other_lang). rolls / rows_of(roll) / planned / hints_ready ({st: (ready, bad)}): injected in tests."""
    for s, need_h in ((hint_set, True), (nohint_set, False)):
        if s not in H.MODEL_SETS:
            raise SystemExit(f"model set {s} not in model_sets.json")
        if not H.compatible(H.MODEL_SETS[s], need_h, LANG):
            raise SystemExit(f"model set {s} does not fit {LANG} items {'with' if need_h else 'without'} hints")
    rolls = form_rolls() if rolls is None else rolls
    rows_of = rows_of or roll_rows
    planned = (planned_groups() if new_only else set()) if planned is None else planned
    groups = collections.defaultdict(dict)        # (state, group) -> {roll: {ac: status}}
    gmeta = {}
    excluded = collections.defaultdict(collections.Counter)    # reason -> {state: AC rolls}
    for roll, acs in sorted(rolls.items()):
        st = roll.split("-")[0]
        g = group_of(roll)
        if g is None:
            excluded[classify(roll)[0]][st] += len(acs)
            continue
        groups[(st, g[0])][roll] = acs
        gmeta[(st, g[0])] = g[1:]
    hints = {} if hints_ready is None else hints_ready
    other_lang = collections.defaultdict(lambda: collections.defaultdict(set))   # state -> lang -> {ac}
    items, summ = [], {}
    for (st, grp) in sorted(groups, key=lambda k: (FRANK.get(k[0], 99), slot(*gmeta[k]), k[1])):
        gtype, year = gmeta[(st, grp)]
        if states and st not in states or types and gtype not in types:
            continue
        if st not in FRANK:
            raise SystemExit(f"state {st} has no FRANK entry (add the next free rank)")
        if use_hints and st not in hints:
            hints[st] = eng_hints_ready(st)
        ready = hints.get(st, (set(), {}))[0] if use_hints else set()
        grolls = H.roll_order(groups[(st, grp)])
        all_acs = sorted(set().union(*[set(groups[(st, grp)][r]) for r in grolls]))
        if acs_only:
            all_acs = [a for a in all_acs if a in acs_only]
        s = {"state": st, "name": NAMES.get(st), "type": gtype, "year": year, "rolls": grolls, "acs": len(all_acs), "acs_done": 0,
             "acs_waiting_fetch": 0, "acs_partial_planned": 0, "acs_planned_before": 0, "acs_eng": 0, "acs_other_lang": {},
             "acs_lang_mixed": {}, "acs_lang_unknown": 0, "sets": collections.Counter(), "items": 0, "pdfs": 0, "parts_one_roll": 0,
             "listed_parts_without_pdf": 0, "stored_not_listed": 0, "held_state": None}
        summ[f"{st}/{grp}"] = s
        if st in HOLD and st not in release:
            s["held_state"] = HOLD[st]
        ok = {}
        for ac in all_acs:
            st_by_roll = {r: groups[(st, grp)][r].get(ac) for r in grolls}
            done = [r for r, x in st_by_roll.items() if x == "done"]
            if (st, grp, ac) in planned:
                s["acs_planned_before"] += 1
                continue
            if done and len(done) == len([r for r, x in st_by_roll.items() if x is not None]):
                ok[ac] = done
                s["acs_done"] += 1
            elif done and include_partial:
                ok[ac] = done
                s["acs_partial_planned"] += 1
            else:
                s["acs_waiting_fetch"] += 1
        if not ok:
            continue
        by_ac = collections.defaultdict(lambda: collections.defaultdict(dict))
        extra = collections.defaultdict(lambda: collections.defaultdict(set))
        lang = collections.defaultdict(set)
        for roll in grolls:
            if not any(roll in v for v in ok.values()):
                continue
            rows = rows_of(roll)
            pdf = [r for r in rows if r["record_id"].count("/") == 2 and r["key"] and r["ac"] in ok and roll in ok[r["ac"]]]
            acr = {r["ac"]: r for r in rows if r["record_id"].count("/") == 1 and r["ac"] in ok and roll in ok[r["ac"]]}
            have = collections.defaultdict(set)
            for r in pdf:
                have[r["ac"]].add(r["part"])
                if not parts_only or r["part"] in parts_only:
                    by_ac[r["ac"]][r["part"]][roll] = r["key"]
                if r["ac"] not in acr or not acr[r["ac"]].get("lang"):
                    m = FILE_LANG.search(r.get("file") or os.path.basename(r["key"]))
                    if m:
                        lang[r["ac"]].add(m.group(1))
            for ac, a in acr.items():
                want = {int(x) for x in (set(a.get("part_numbers") or []) | set(a.get("extra_parts") or []))
                        - set(a.get("missing") or [])}
                s["listed_parts_without_pdf"] += len(want - have.get(ac, set()))
                s["stored_not_listed"] += len(have.get(ac, set()) - want)
                for x in a.get("extra_parts") or []:
                    extra[ac][int(x)].add(roll)
                if a.get("lang"):
                    lang[ac].add(a["lang"])
        for ac in sorted(by_ac):
            ls = lang.get(ac) or set()
            if not ls:
                s["acs_lang_unknown"] += 1
                continue
            if len(ls) > 1:
                s["acs_lang_mixed"][str(ac)] = ",".join(sorted(ls))
                continue
            la = next(iter(ls))
            if la != LANG:
                s["acs_other_lang"][la] = s["acs_other_lang"].get(la, 0) + 1
                other_lang[st][la].add(ac)
                continue
            s["acs_eng"] += 1
            hk = f"{H.SSR_TEXT_PROJECT}/hints/{st}-2027-DR/{ac}.jsonl.gz" if ac in ready else None
            mset = hint_set if hk else nohint_set
            for part in sorted(by_ac[ac]):
                keys = by_ac[ac][part]
                if len(keys) < len(ok[ac]):
                    s["parts_one_roll"] += 1
                pl = {"state": st, "ac": ac, "part": part, "lang": LANG, "keys": dict(sorted(keys.items())), "hints": hk,
                      "model_set": mset, "roll_group": grp, "v": H.FORMLANG_PAYLOAD_V}
                ex = sorted(extra[ac][part] & set(keys))
                if ex:
                    pl["extra_rolls"] = ex
                pid = base + (FRANK[st] * 8 + slot(gtype, year)) * 1_000_000 + ac * 1000 + part
                s["items"] += 1
                s["pdfs"] += len(keys)
                s["sets"][mset] += 1
                if not s["held_state"]:
                    items.append({"key": f"{st}/{LANG}/{grp}/{ac}/{part}", "partition_id": pid, "payload": pl})
    for reason, by in sorted(excluded.items()):
        summ[reason] = dict(sorted(by.items()))
    return items, summ, {st: {la: sorted(a) for la, a in sorted(v.items())} for st, v in sorted(other_lang.items())}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
    dry = "--dry-run" in sys.argv
    items, summ, other = plan(set(arg("--states").split(",")) if arg("--states") else None,
                              set(arg("--types").split(",")) if arg("--types") else None, P.ints(arg("--acs")), P.ints(arg("--parts")),
                              "--no-hints" not in sys.argv, arg("--hint-set", "engD"), arg("--nohint-set", "engK11"),
                              set((arg("--release") or "").split(",")) - {""}, "--include-partial" in sys.argv, "--new-only" in sys.argv,
                              int(arg("--partition-base", "200000000")))
    print(f"{'group':20} {'name':18} {'type':4} {'ACs':>4} {'done':>4} {'w-fetch':>7} {'before':>6} {'ENG':>4} {'items':>7} {'PDFs':>7} "
          f"{'1-roll':>6} {'gaps':>5}  sets / notes")
    tot = collections.Counter()
    for k, s in summ.items():
        if "type" not in s:
            continue
        print(f"{k:20} {str(s['name'])[:18]:18} {s['type']:4} {s['acs']:4} {s['acs_done']:4} {s['acs_waiting_fetch']:7} "
              f"{s['acs_planned_before']:6} {s['acs_eng']:4} {s['items']:7} {s['pdfs']:7} {s['parts_one_roll']:6} "
              f"{s['listed_parts_without_pdf']:5}  {dict(s['sets'])}"
              + (f" | other lang ACs {s['acs_other_lang']}" if s["acs_other_lang"] else "")
              + (f" | mixed-lang ACs {s['acs_lang_mixed']}" if s["acs_lang_mixed"] else "")
              + (f" | lang unknown ACs {s['acs_lang_unknown']}" if s["acs_lang_unknown"] else "")
              + (f" | partial {s['acs_partial_planned']}" if s["acs_partial_planned"] else "")
              + ("  HELD (not in the output)" if s["held_state"] else ""))
        if not s["held_state"]:
            tot[s["type"] + " items"] += s["items"]
            tot[s["type"] + " PDFs"] += s["pdfs"]
    for k, v in summ.items():
        if "type" not in v:
            print(f"{k}: {sum(v.values())} AC rolls ({', '.join(f'{x} {n}' for x, n in v.items())})")
    print("left out, not English (ACs with done fetch, per state and language): "
          + ("; ".join(f"{st} {NAMES.get(st, '')}: " + ", ".join(f"{la} {len(a)}" for la, a in v.items()) for st, v in other.items())
             or "none"))
    if "--show-other-lang" in sys.argv:
        print(json.dumps(other))
    print(f"total items {len(items)}, PDFs {sum(len(i['payload']['keys']) for i in items)}, by set "
          f"{dict(collections.Counter(i['payload']['model_set'] for i in items))}; {dict(tot)}")
    if arg("--resets"):
        sql, n = P.resets_sql(TARGET, items)
        print(f"resets for items already queued in {TARGET}: {n or 'none'}")
        if sql and not dry:
            open(arg("--resets"), "w").write(sql)
            print("wrote", arg("--resets"))
    if out and not dry:
        summ = {k: ({x: (dict(y) if isinstance(y, collections.Counter) else y) for x, y in v.items()}) for k, v in summ.items()}
        json.dump({"items": items, "summary": summ, "other_lang": other}, open(out, "w"), ensure_ascii=False, indent=0)
        print("wrote", out)


if __name__ == "__main__":
    main()
