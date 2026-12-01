"""Budget guard for trideep's Vast boxes. Runs on trideep's box in tmux:  python train_ben/vast/watchdog.py [--max-hours 12]

Every --every seconds: list the account's instances, keep those labelled trideep-ben-*, estimate spend = sum(dph_total x hours
since start) over every trideep-ben-* instance ever seen (a destroyed box keeps its last estimate, state file
~/data/vast-watchdog-state.json), read the account credit and compare it with the baseline in ~/.config/s1d/vast-budget.txt.
Destroys every trideep-ben-* instance when spend >= stop_at_usd (22) or the credit dropped >= --credit-drop (24) USD;
destroys one instance that has run longer than --max-hours. Never touches an instance without the trideep-ben- label.
Log: one JSON line per check in ~/data/vast-watchdog.log. --once: one check; --dry-run: decide and log, destroy nothing.
The API key comes from ~/.config/s1d/vast.env (VAST_API_KEY) and is never printed.
Note: the credit is the whole account's (Sarthak's boxes spend it too), so their spending also counts toward --credit-drop.
"""
import argparse, json, os, re, subprocess, sys, time

PREFIX = 'trideep-ben-'
HOME = os.path.expanduser('~')
VAST = os.path.join(HOME, '.venvs', 'eci', 'bin', 'vastai')
ENV = os.path.join(HOME, '.config', 's1d', 'vast.env')
BUDGET = os.path.join(HOME, '.config', 's1d', 'vast-budget.txt')
LOG = os.path.join(HOME, 'data', 'vast-watchdog.log')
STATE = os.path.join(HOME, 'data', 'vast-watchdog-state.json')


def mine(inst):
    return str(inst.get('label') or '').startswith(PREFIX)


def cost(inst, now):
    """Conservative: dph_total (compute + storage while running) for the whole time since start, also while stopped."""
    return float(inst.get('dph_total') or 0) * max(0.0, now - float(inst.get('start_date') or now)) / 3600


def decide(instances, seen, credit, baseline, now, stop_at, credit_drop, max_hours):
    """Pure decision. seen = {id: last cost estimate} of earlier checks. Returns kill (ids), spend, drop, reason, seen."""
    ours = [i for i in instances if mine(i)]
    seen = dict(seen)
    for i in ours:
        seen[str(i['id'])] = max(seen.get(str(i['id']), 0.0), cost(i, now))
    spend = sum(seen.values())
    drop = None if credit is None else baseline - float(credit)
    kill, reason = [], ''
    if spend >= stop_at or (drop is not None and drop >= credit_drop):
        kill = [i['id'] for i in ours]
        reason = f'spend {spend:.2f} >= {stop_at}' if spend >= stop_at else f'credit drop {drop:.2f} >= {credit_drop}'
    else:
        old = [i for i in ours if (now - float(i.get('start_date') or now)) / 3600 > max_hours]
        kill = [i['id'] for i in old]
        reason = f'running > {max_hours} hours' if old else ''
    return dict(kill=kill, spend=spend, drop=drop, reason=reason, seen=seen, ours=[i['id'] for i in ours])


def vast_env():
    env = dict(os.environ)
    for line in open(ENV):
        k, sep, v = line.strip().partition('=')
        if sep and not k.startswith('#'):
            env[k.strip()] = v.strip().strip('"\'')
    return env


def vast(args, env, timeout=60):
    r = subprocess.run([VAST, *args, '--raw'], env=env, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f'vastai {args[0]} {args[1]}: exit {r.returncode}: {r.stderr.strip()[-200:]}')
    return json.loads(r.stdout)


def budget():
    t = open(BUDGET).read()
    return float(re.search(r'baseline_credit=([\d.]+)', t).group(1)), float(re.search(r'stop_at_usd=([\d.]+)', t).group(1))


def check(a, env):
    now = time.time()
    baseline, stop_at = budget()
    seen = json.load(open(STATE)) if os.path.exists(STATE) else {}
    insts = vast(['show', 'instances'], env)
    try:
        credit = vast(['show', 'user'], env).get('credit')
    except Exception as e:   # no credit = decide on the spend estimate only
        credit, err = None, str(e)
    d = decide(insts, seen, credit, baseline, now, a.stop_at or stop_at, a.credit_drop, a.max_hours)
    json.dump(d['seen'], open(STATE + '.tmp', 'w')); os.replace(STATE + '.tmp', STATE)
    done = []
    for iid in d['kill']:
        inst = next(i for i in insts if i['id'] == iid)
        assert mine(inst)   # never a box without the prefix
        if not a.dry_run:
            r = subprocess.run([VAST, 'destroy', 'instance', str(iid), '-y'], env=env, capture_output=True, text=True, timeout=120)
            done.append(dict(id=iid, label=inst.get('label'), rc=r.returncode))
    rec = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'), ours=d['ours'], spend=round(d['spend'], 3), credit=credit,
               drop=None if d['drop'] is None else round(d['drop'], 3), kill=d['kill'], reason=d['reason'], destroyed=done,
               dry_run=a.dry_run, others=len(insts) - len(d['ours']))
    if credit is None:
        rec['credit_error'] = err[-200:]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=60); ap.add_argument('--max-hours', type=float, default=12)
    ap.add_argument('--stop-at', type=float, default=0, help='USD; default: stop_at_usd of the budget file')
    ap.add_argument('--credit-drop', type=float, default=24); ap.add_argument('--once', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    env = vast_env()
    while True:
        try:
            rec = check(a, env)
        except Exception as e:
            rec = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'), error=f'{type(e).__name__}: {e}'[-300:])
        line = json.dumps(rec)
        open(LOG, 'a').write(line + '\n'); print(line, flush=True)
        if a.once:
            sys.exit(1 if 'error' in rec else 0)
        time.sleep(a.every)


if __name__ == '__main__':
    main()
