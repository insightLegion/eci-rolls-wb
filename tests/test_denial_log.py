"""Denial log of fetch_hi_task (owner 2026-11-29: "record every 404"): one JSON line per 404 try, with the AC context."""
import json
import os

import fetch_hi_task as T


class Hub:
    run_id = 77

    def __init__(self):
        self.m = {}

    def metric(self, k, v=1):
        self.m[k] = self.m.get(k, 0) + v

    def error(self, n=1):
        pass

    def block(self, n=1):
        pass


class R:
    def __init__(self, code, body=b'{"message":"not found"}'):
        self.status_code, self.content = code, body
        self.headers = {"Date": "Sun, 29 Nov 2026 07:00:00 GMT", "Server": "nginx", "Set-Cookie": "x", "X-Request-Id": "abc"}


def test_file_404_is_logged_per_try(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "DENIAL_DIR", str(tmp_path))
    monkeypatch.setattr(T, "_dlog", {"lock": T.threading.Lock(), "f": None})
    monkeypatch.setattr(T, "FILE_404_TRIES", 1)
    monkeypatch.setattr(T, "FILE_404_WAIT_S", 0)
    monkeypatch.setattr(T, "timed_get", lambda *a, **k: R(404))
    monkeypatch.setattr(T, "GATE", __import__("types").SimpleNamespace(wait=lambda hub: T.time.time(), bad=lambda *a: None, good=lambda: None))
    monkeypatch.setenv("ECI_PROXY_LABEL", "in-01")
    hub = Hub()
    ctx = {"state": "S01", "roll": "S01-2024-GEN-FIR", "ac": 5, "parts": [1, 2], "ids_at": T.time.time() - 3}
    assert T.get_file(hub, "FID1", ctx) == (None, None, 404)
    rows = [json.loads(x) for f in os.listdir(tmp_path) for x in open(tmp_path / f)]
    assert [r["try_n"] for r in rows] == [1, 2]
    r = rows[0]
    assert (r["kind"], r["file_id"], r["status"], r["roll"], r["ac"], r["proxy"]) == ("file_404", "FID1", 404, "S01-2024-GEN-FIR", 5, "in-01")
    assert r["headers"] == {"Date": "Sun, 29 Nov 2026 07:00:00 GMT", "Server": "nginx", "X-Request-Id": "abc"}   # no cookie
    assert r["body"] == '{"message":"not found"}' and r["id_age_s"] >= 3 and r["at"].endswith("Z")
    assert hub.m["denial_file_404"] == 2


def test_no_dir_no_log(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "DENIAL_DIR", str(tmp_path / "absent"))
    hub = Hub()
    T.denial(hub, "file_404", {})
    assert hub.m == {}


def test_cdn_path_id_goes_to_the_public_path(monkeypatch):
    monkeypatch.setenv("ECI_CDN_DIRECT", "1")
    seen = []

    def fg(hub, ep, url, **kw):
        seen.append((ep, url))
        r = R(200, b"%PDF-1.4 x %%EOF")
        r.headers = {"Content-Length": str(len(r.content))}
        return r
    monkeypatch.setattr(T, "timed_get", lambda hub, sess, url, **kw: fg(hub, "cdnfile", url) if not sess.trust_env else None)
    monkeypatch.setattr(T.E, "is_pdf", lambda b: b.startswith(b"%PDF"))
    p = "2024/s13/finalroll/rev2/1/2024-FC-EROLLGEN-S13-1-FinalRoll-Revision2-ENG-2-WI.pdf"
    b, name, err = T.get_file(Hub(), p, {})
    assert b.startswith(b"%PDF") and err == "" and name == p.rsplit("/", 1)[-1]
    assert seen == [("cdnfile", "https://voters.eci.gov.in/eroll/" + p)]


def test_lost_answer_is_not_asked_again(monkeypatch):
    import requests, types
    calls = []

    def tg(*a, **k):
        calls.append(1)
        raise requests.exceptions.ReadTimeout("read")
    monkeypatch.setattr(T, "timed_get", tg)
    monkeypatch.setattr(T, "GATE", types.SimpleNamespace(wait=lambda hub: T.time.time(), bad=lambda *a: None, good=lambda: None))
    h = Hub()
    b, name, err = T.get_file(h, "fid", {})
    assert b is None and err.startswith("lost answer") and len(calls) == 1 and h.m["file_lost_answer"] == 1
    assert h.m["ep_file_exc_readtimeout"] == 1


def test_connect_error_is_asked_again(monkeypatch):
    import requests, types
    seq = [requests.exceptions.ConnectTimeout("c"), R(200, b'{"payload": "JVBERi0xLjQK", "refId": "x-HIN-1-WI.pdf"}')]

    def tg(*a, **k):
        x = seq.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    monkeypatch.setattr(T, "timed_get", tg)
    monkeypatch.setattr(T, "GATE", types.SimpleNamespace(wait=lambda hub: T.time.time(), bad=lambda *a: None, good=lambda: None))
    monkeypatch.setattr(T.E, "is_pdf", lambda b: b.startswith(b"%PDF"))
    R.json = lambda self: __import__("json").loads(self.content)
    h = Hub()
    b, name, err = T.get_file(h, "fid", {})
    assert b.startswith(b"%PDF") and err == "" and h.m["file_retry"] == 1


def test_cdn_url_with_rev_folder():
    r = {"id": "S13-2024-GEN-FIR", "year": 2024, "ref": "FinalRoll", "gen": "FC-EROLLGEN", "rev": 2, "cdn_rev": True}
    assert T.E.roll_pdf_url(r, "S13", 100, 30, "ENG") == ("https://voters.eci.gov.in/eroll/2024/s13/finalroll/rev2/100/"
                                                           "2024-FC-EROLLGEN-S13-100-FinalRoll-Revision2-ENG-30-WI.pdf")
    r = {"id": "S03-2026-FIR", "year": 2026, "ref": "FinalRoll", "gen": "EROLLGEN", "rev": 1}
    assert T.E.roll_pdf_url(r, "S03", 50, 20, "ASM").endswith("/eroll/2026/s03/finalroll/50/2026-EROLLGEN-S03-50-FinalRoll-Revision1-ASM-20-WI.pdf")


def test_not_published_supplement_is_final(monkeypatch):
    """WB supplement lists: generate 401 'Supplement not published for this Assembly Constituency' -> NotPublished, no retry."""
    class G:
        status_code = 401
        text = '{"status":"Failed","statusCode":401,"refId":null,"message":"Supplement not published for this Assembly Constituency.","payload":null}'
        headers = {}
        content = text.encode()
        def json(self):
            return json.loads(self.text)
    class C:
        status_code = 200
        def json(self):
            return {"data": "x"}
    monkeypatch.setattr(T, "CAPTCHA_GAP_S", 0)
    monkeypatch.setattr(T, "form_get", lambda *a, **k: C())
    monkeypatch.setattr(T.E, "captcha_decode", lambda d: ("cid", b"jpg"))
    monkeypatch.setattr(T, "solve", lambda jpg, k=5: ["abcd"])
    monkeypatch.setattr(T.E, "roll_generate_request", lambda *a: ("http://x/generate", {}))
    monkeypatch.setattr(T, "form_post", lambda *a, **k: G())
    monkeypatch.setattr(T, "DENIAL_DIR", "/nonexistent")
    hub = Hub()
    try:
        T.file_ids(hub, {"id": "S25-2026-SUPP-JO-D-18"}, "S25", 7, 1, [1, 2], "BEN", {})
    except T.NotPublished as e:
        assert "not published" in str(e).lower()
    else:
        raise AssertionError("NotPublished not raised")


def _form_env(monkeypatch, absent, flaky):
    """do_form with fake generate/file calls: ids come back in part order; parts in `absent` always 404; parts in `flaky`
    answer 'no answer' in round 1 only (a 504-like error in the same round as the 404s)."""
    rounds = {"n": 0}
    stored = []

    def file_ids(hub, roll, state, ac, district, parts, lang, ctx=None):
        if ctx and ctx.get("round") == "probe":
            return []
        rounds["n"] += 1
        return [f"FID-{n}" for n in parts]

    def get_file(hub, fid, ctx=None):
        n = int(fid.split("-")[1])
        if n in absent:
            return None, None, 404
        if n in flaky and rounds["n"] == 1:
            return None, None, "no answer"
        return b"%PDF", f"2024-FC-EROLLGEN-S25-1-FinalRoll-Revision2-BEN-{n}-WI.pdf", None

    monkeypatch.setattr(T, "file_ids", file_ids)
    monkeypatch.setattr(T, "get_file", get_file)
    monkeypatch.setattr(T, "store", lambda hub, roll, state, ac, part, name, b, extra=None: stored.append(name))
    monkeypatch.setattr(T, "CHUNK", 200)
    monkeypatch.setattr(T, "DEADLINE", T.time.time() + 600)
    hub = Hub()
    hub.check_only = hub.probe_only = hub.skip_known = False
    hub.settings = {"threads": 2}
    hub.failure = lambda *a, **k: None
    return hub, stored


def test_absent_parts_found_by_position_despite_other_errors(monkeypatch):
    hub, stored = _form_env(monkeypatch, absent={3, 4}, flaky={5})
    roll = {"id": "S25-2024-GEN-FIR", "gen": "FC-EROLLGEN", "ref": "FinalRoll", "rev": 2, "year": 2024}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 7)]
    n, known, info = T.do_form(hub, roll, "S25", 1, "BEN", parts)
    assert info["missing"] == [3, 4]          # absent after 3 rounds although round 1 also had a non-404 error
    assert n == 4 and len(stored) == 4        # 1, 2, 5 (round 2), 6
    assert hub.m.get("absent_by_position", 0) >= 3


def test_no_position_counting_when_order_does_not_match(monkeypatch):
    hub, stored = _form_env(monkeypatch, absent=set(), flaky=set())
    orig = T.file_ids
    monkeypatch.setattr(T, "file_ids", lambda *a, **k: list(reversed(orig(*a, **k))))   # ids not in part order
    roll = {"id": "S25-2024-GEN-FIR", "gen": "FC-EROLLGEN", "ref": "FinalRoll", "rev": 2, "year": 2024}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 4)]
    n, known, info = T.do_form(hub, roll, "S25", 1, "BEN", parts)
    assert n == 3 and info["missing"] == [] and hub.m.get("absent_by_position", 0) == 0


def test_progress_but_unfinished_ac_is_given_back(monkeypatch):
    """Parts still missing after the round limit, but new parts stored in this run -> GiveBack (back to pending), not a failure."""
    hub, stored = _form_env(monkeypatch, absent=set(), flaky=set())
    orig = T.get_file
    monkeypatch.setattr(T, "get_file", lambda hub, fid, ctx=None: (None, None, "no answer") if fid == "FID-3" else orig(hub, fid, ctx))
    monkeypatch.setattr(T, "MAX_ROUNDS", 2)
    roll = {"id": "S06-2025-DR", "gen": "EROLLGEN", "ref": "DraftRoll", "rev": 1, "year": 2025}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 5)]
    try:
        T.do_form(hub, roll, "S25", 1, "BEN", parts)
    except T.GiveBack as e:
        assert "1 parts not fetched" in str(e) and "(3 stored)" in str(e)
    else:
        raise AssertionError("GiveBack not raised")
    assert len(stored) == 3


def test_no_progress_still_fails(monkeypatch):
    """Nothing new stored in the run -> RuntimeError (failed), so an AC that never moves cannot loop as pending."""
    hub, stored = _form_env(monkeypatch, absent=set(), flaky=set())
    monkeypatch.setattr(T, "get_file", lambda hub, fid, ctx=None: (None, None, "no answer"))
    monkeypatch.setattr(T, "MAX_ROUNDS", 2)
    roll = {"id": "S06-2025-DR", "gen": "EROLLGEN", "ref": "DraftRoll", "rev": 1, "year": 2025}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 3)]
    try:
        T.do_form(hub, roll, "S25", 1, "BEN", parts)
    except T.GiveBack:
        raise AssertionError("GiveBack without progress")
    except RuntimeError as e:
        assert "(0 stored)" in str(e)
    assert stored == []


def test_probe_404_means_no_part_not_failure(monkeypatch):
    """Form route: generate gives ids for probed numbers above the list; the file answers 404 -> no such part (no RuntimeError)."""
    hub, stored = _form_env(monkeypatch, absent=set(), flaky=set())
    calls = {"n": 0}
    monkeypatch.setattr(T, "file_ids", lambda hub, roll, state, ac, district, parts, lang, ctx=None: [f"FID-{n}" for n in parts])
    def get_file(hub, fid, ctx=None):
        n = int(fid.split("-")[1])
        if n > 3:
            calls["n"] += 1
            return None, None, 404
        return b"%PDF", f"2025-EROLLGEN-S06-1-DraftRoll-Revision1-BEN-{n}-WI.pdf", None
    monkeypatch.setattr(T, "get_file", get_file)
    roll = {"id": "S06-2025-DR", "gen": "EROLLGEN", "ref": "DraftRoll", "rev": 1, "year": 2025}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 4)]
    n, known, info = T.do_form(hub, roll, "S06", 1, "BEN", parts)
    assert n == 3 and info["extra_parts"] == [] and calls["n"] >= 1


def test_probe_lost_answer_is_retried(monkeypatch):
    """A lost answer on a probed part is tried again (up to 3 times) before the AC fails."""
    hub, stored = _form_env(monkeypatch, absent=set(), flaky=set())
    seen = {}
    monkeypatch.setattr(T, "file_ids", lambda hub, roll, state, ac, district, parts, lang, ctx=None: [f"FID-{n}" for n in parts])
    def get_file(hub, fid, ctx=None):
        n = int(fid.split("-")[1])
        if n == 4:
            seen[n] = seen.get(n, 0) + 1
            if seen[n] < 2:
                return None, None, "lost answer"
            return b"%PDF", f"2025-EROLLGEN-S06-1-DraftRoll-Revision1-BEN-{n}-WI.pdf", None
        if n > 4:
            return None, None, 404
        return b"%PDF", f"2025-EROLLGEN-S06-1-DraftRoll-Revision1-BEN-{n}-WI.pdf", None
    monkeypatch.setattr(T, "get_file", get_file)
    roll = {"id": "S06-2025-DR", "gen": "EROLLGEN", "ref": "DraftRoll", "rev": 1, "year": 2025}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 4)]
    n, known, info = T.do_form(hub, roll, "S06", 1, "BEN", parts)
    assert info["extra_parts"] == [4] and seen[4] == 2


def test_expired_link_is_not_an_absent_part(monkeypatch):
    """A part whose id expired (404 'Download Link has been Expired') is asked again, never counted absent."""
    hub, stored = _form_env(monkeypatch, absent=set(), flaky=set())
    seen = {}
    def get_file(hub, fid, ctx=None):
        n = int(fid.split("-")[1])
        seen[n] = seen.get(n, 0) + 1
        if n == 2 and seen[n] <= 3:
            return None, None, "link expired"
        return b"%PDF", f"2024-FC-EROLLGEN-S25-1-FinalRoll-Revision2-BEN-{n}-WI.pdf", None
    monkeypatch.setattr(T, "get_file", get_file)
    roll = {"id": "S25-2024-GEN-FIR", "gen": "FC-EROLLGEN", "ref": "FinalRoll", "rev": 2, "year": 2024}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 4)]
    n, known, info = T.do_form(hub, roll, "S25", 1, "BEN", parts)
    assert info["missing"] == [] and n == 3 and seen[2] == 4


def test_get_file_maps_expired_link_404(tmp_path, monkeypatch):
    class RX:
        status_code = 404
        text = '{"status":"Failed","statusCode":404,"refId":null,"message":"Download Link has been Expired","payload":null,"file":null}'
        content = text.encode()
        headers = {"Date": "x", "Server": "nginx"}
    monkeypatch.setattr(T, "DENIAL_DIR", str(tmp_path))
    monkeypatch.setattr(T, "_dlog", {"lock": T.threading.Lock(), "f": None})
    monkeypatch.setattr(T, "FILE_404_TRIES", 1)
    monkeypatch.setattr(T, "FILE_404_WAIT_S", 0)
    monkeypatch.setattr(T, "timed_get", lambda *a, **k: RX())
    monkeypatch.setattr(T, "GATE", __import__("types").SimpleNamespace(wait=lambda hub: T.time.time(), bad=lambda *a: None, good=lambda: None))
    hub = Hub()
    ctx = {"state": "S01", "roll": "S01-2024-GEN-FIR", "ac": 5, "parts": [1], "ids_at": T.time.time() - 450}
    assert T.get_file(hub, "FID1", ctx) == (None, None, "link expired")
    assert hub.m.get("file_link_expired") == 1


def test_unrecorded_finds_bucket_files_without_record():
    hub = Hub()
    hub.known = lambda ids: [i for i in ids if i.endswith("/1")]
    assert T.unrecorded(hub, {"id": "S06-2025-DR"}, 7, [1, 2, 3]) == {2, 3}
    assert hub.m["bucket_without_record"] == 2


def test_unrecorded_falls_back_when_hub_cannot_answer():
    hub = Hub()
    def boom(ids):
        raise RuntimeError("no route")
    hub.known = boom
    assert T.unrecorded(hub, {"id": "S06-2025-DR"}, 7, [1, 2]) == set()
    assert hub.m["known_check_failed"] == 1


def test_bucket_file_without_record_is_fetched_again(monkeypatch):
    """skip_known: part 1 and 2 are in the bucket, only part 1 has a hub record -> part 2 is fetched again (its record written)."""
    hub, stored = _form_env(monkeypatch, absent=set(), flaky=set())
    hub.skip_known = True
    monkeypatch.setattr(T, "in_bucket", lambda hub, keys: {k for k in keys if k.endswith(("-1-WI.pdf", "-2-WI.pdf"))})
    hub.known = lambda ids: [i for i in ids if i.endswith("/1")]
    roll = {"id": "S25-2024-GEN-FIR", "gen": "FC-EROLLGEN", "ref": "FinalRoll", "rev": 2, "year": 2024}
    parts = [{"partNumber": n, "districtCd": "D1"} for n in range(1, 4)]
    n, known, info = T.do_form(hub, roll, "S25", 1, "BEN", parts)
    names = sorted(stored)
    assert any(x.endswith("-2-WI.pdf") for x in names) and any(x.endswith("-3-WI.pdf") for x in names)
    assert not any(x.endswith("-1-WI.pdf") for x in names) and known == 1


def test_catpcha_spelling_is_a_wrong_guess(monkeypatch):
    """ECI answers HTTP 400 'Invalid Catpcha' (its spelling) for a wrong captcha: the next guess is tried, no RuntimeError."""
    class Bad:
        status_code = 400
        text = '{"status":"Failed","statusCode":400,"refId":null,"message":"Invalid Catpcha","payload":null}'
        headers = {}
        content = text.encode()
        def json(self):
            return json.loads(self.text)
    class Good:
        status_code = 200
        text = '{"payload": ["FID-1", "FID-2"]}'
        headers = {}
        content = text.encode()
        def json(self):
            return {"payload": ["FID-1", "FID-2"]}
    class C:
        status_code = 200
        def json(self):
            return {"data": "x"}
    answers = [Bad(), Good()]
    monkeypatch.setattr(T, "CAPTCHA_GAP_S", 0)
    monkeypatch.setattr(T, "form_get", lambda *a, **k: C())
    monkeypatch.setattr(T.E, "captcha_decode", lambda d: ("cid", b"jpg"))
    monkeypatch.setattr(T, "solve", lambda jpg, k=5: ["abcd", "efgh"])
    monkeypatch.setattr(T.E, "roll_generate_request", lambda *a: ("http://x/generate", {}))
    monkeypatch.setattr(T, "form_post", lambda *a, **k: answers.pop(0))
    monkeypatch.setattr(T, "DENIAL_DIR", "/nonexistent")
    hub = Hub()
    assert T.file_ids(hub, {"id": "S10-2025-FIR"}, "S10", 72, 1, [1, 2], "ENG", {}) == ["FID-1", "FID-2"]
    assert hub.m.get("captcha_wrong_guess") == 1
