"""Task `statutory`: ECI's statutory claim/objection lists (Forms 9, 10, 11, 11A, 11B) of one AC for one generation date
(owner 2026-12-01: find the submission windows of every state, fast).

Portal page voters.eci.gov.in/download-statutory-report. Per item: captcha getCaptcha/EROLL (solved offline, captcha/ model, up
to 5 guesses), then POST gateway-voters api/v1/printing-publish/download-statutory-report (body encrypted like every POST of the
portal: eci_api.enc_body) {stateCd, districtCd, acNumber, captcha, captchaId, formType, generationDate}. The answer is JSON:
'file' = base64 PDF (the list; an empty list is still a PDF) or null (no list for that date), 'refId' = the file name.
A captcha is single-use. One captcha per CAPTCHA_GAP_S per worker: each worker has its own proxy IP (project proxy "IN").

Queue item: key "<state>/<ac>/<form>/<date>", payload {"state", "dist", "ac", "form", "date"}.
Output: statutory/<state>/<ac>/<form>/<date>.pdf in the bucket (when there is a list) and one hub record per item:
{state, dist, ac, form, date, list (bool), bytes, refId}.
"""
import base64
import os
import sys
import time

import requests
from scrape_hub_client import HubClient, stop_flag

import eci_api as E

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "captcha"))
from captcha_solver import solve  # noqa: E402

PROJECT = os.environ.get("SCRAPE_POOL_PROJECT", "eci-rolls-statutory")
_BUDGET = float(os.environ.get("SCRAPE_MAX_HOURS", "1")) * 3600
DEADLINE = time.time() + _BUDGET - min(300, _BUDGET / 4)
CAPTCHA_GAP_S = float(os.environ.get("ECI_CAPTCHA_GAP_S", "40"))
URL = E.GW + "api/v1/printing-publish/download-statutory-report"


class Blocked(Exception):
    pass


def fetch(s, p, last):
    """-> (result dict, pdf bytes or None, time of the captcha)"""
    for attempt in range(3):
        wait = last + CAPTCHA_GAP_S - time.time()
        if wait > 0:
            time.sleep(wait)
        last = time.time()
        c = s.get(E.captcha_url(), headers={"appName": "VSP"}, timeout=60)
        if c.status_code in (403, 429):
            raise Blocked(f"captcha HTTP {c.status_code}")
        if c.status_code != 200:
            time.sleep(20 * (attempt + 1))
            continue
        cid, jpg = E.captcha_decode(c.json()["data"])
        for guess in solve(jpg, k=5):
            body = {"stateCd": p["state"], "districtCd": p["dist"], "acNumber": str(p["ac"]), "captcha": guess, "captchaId": cid,
                    "formType": p["form"], "generationDate": p["date"]}
            g = s.post(URL, json=E.enc_body(body), timeout=120)
            if g.status_code == 400 and "aptcha" in g.text:
                continue
            if g.status_code in (403, 429):
                raise Blocked(f"report HTTP {g.status_code}")
            if g.status_code != 200:
                raise RuntimeError(f"report HTTP {g.status_code} {g.text[:100]}")
            j = g.json()
            pdf = base64.b64decode(j["file"]) if j.get("file") else None
            if pdf is not None and not E.is_pdf(pdf):
                raise RuntimeError("answer 'file' is not a PDF")
            return {"list": pdf is not None, "bytes": len(pdf or b""), "refId": j.get("refId"), "status": j.get("status")}, pdf, last
    raise RuntimeError("no captcha accepted")


def main():
    stop = stop_flag()
    hub = HubClient(PROJECT, job_index=int(os.environ.get("SCRAPE_JOB_INDEX", 0)), total_jobs=int(os.environ.get("SCRAPE_TOTAL_JOBS", 1)))
    s = requests.Session()
    s.headers.update(E.HEADERS)
    last = 0.0
    try:
        while time.time() < DEADLINE and not stop.is_set():
            if hub.settings.get("paused"):
                time.sleep(30)
                continue
            items = hub.claim(1, steal=True, retry_failed=True)
            if not items:
                break
            it = items[0]
            p = it["payload"]
            try:
                res, pdf, last = fetch(s, p, last)
                if pdf:
                    hub.upload_many([(f"statutory/{p['state']}/{p['ac']}/{p['form']}/{p['date']}.pdf", pdf, "application/pdf")])
                hub.record(it["key"], dict(p, **res))
                hub.metric("lists" if res["list"] else "no_list")
                hub.complete([it["key"]], "done", fetched=1)
            except Blocked as e:            # the site says slow down: count it, give the item back, stop this worker
                hub.block()
                hub.complete([it["key"]], "pending", error=str(e)[:200])
                break
            except Exception as e:  # noqa: BLE001  one bad item must not stop the worker
                hub.error()
                hub.complete([it["key"]], "failed", error=f"{type(e).__name__}: {e}"[:400])
        hub.close("failed", "stopped by signal") if stop.is_set() else hub.close()
    except BaseException as e:
        hub.close("failed", f"{type(e).__name__}: {e}"[:200])
        raise


if __name__ == "__main__":
    main()
