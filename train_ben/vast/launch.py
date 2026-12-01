"""Rent one Vast GPU box for train_ben and start training in tmux. Runs on trideep's box. Costs money unless --dry-run.

  python train_ben/vast/launch.py --dry-run                         # read-only: print the offer it would rent
  python train_ben/vast/launch.py --name base1 --hours 6 --data-tar ~/data/ben.tar \
      --train "--data /root/data/ben/train --val /root/data/ben/val --size base --epochs 10 --bs 128 --amp"
Offer filter: 1 GPU of --gpus, reliability >= 0.98, inet_down >= 200 Mbps, disk >= 60 GB, dph_total <= 0.60 (with 60 GB disk),
verified, CUDA >= 12.4, not in --exclude-geo; cheapest dph_total wins. Label trideep-ben-<name> (never eci-*: the owner's
tooling destroys eci-* boxes; watchdog.py destroys trideep-ben-* boxes over budget). Refuses to rent when watchdog.py is not
running or when dph x --hours would pass the budget. Steps: create, wait for ssh, copy a git archive of --branch (train_ben/ + lbR5 models), box_setup.sh
and the data (or DATA_URL), run box_setup.sh, start `train_crnn.py --out /root/out ...` in tmux session 'train'.
Box address: ~/data/vast-boxes/<label>.env (fetch_results.sh reads it).
"""
import argparse, json, os, shlex, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watchdog as W   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
KEY = os.path.expanduser('~/.ssh/id_ed25519_vast_trideep')
BOXES = os.path.expanduser('~/data/vast-boxes')


def query(a):
    gpus = ','.join(g.strip().replace(' ', '_') for g in a.gpus.split(','))
    return (f'num_gpus=1 gpu_name in [{gpus}] reliability>={a.min_rel} inet_down>={a.min_down} disk_space>={a.disk} '
            f'dph_total<={a.max_dph} cuda_max_good>={a.min_cuda} cpu_cores_effective>={a.min_cpus} verified=true rentable=true')


def pick(offers, exclude_geo):
    ok = [o for o in offers if not any((o.get('geolocation') or '').endswith(', ' + g) for g in exclude_geo)]
    return min(ok, key=lambda o: o['dph_total']) if ok else None


def ssh_cmd(ip, port):
    return ['ssh', '-i', KEY, '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ConnectTimeout=15',
            '-o', f'UserKnownHostsFile={os.path.expanduser("~/.ssh/known_hosts_vast_trideep")}', '-p', str(port), f'root@{ip}']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--name', default='')
    ap.add_argument('--gpus', default='RTX 4090,RTX 3090,RTX A5000,RTX A6000'); ap.add_argument('--max-dph', type=float, default=0.60)
    ap.add_argument('--min-rel', type=float, default=0.98); ap.add_argument('--min-down', type=float, default=200)
    ap.add_argument('--disk', type=int, default=60); ap.add_argument('--min-cuda', type=float, default=12.4)
    ap.add_argument('--min-cpus', type=int, default=8, help='loader workers do the augmentation on the CPU')
    ap.add_argument('--exclude-geo', default='CN', help='country codes; CN hosts reach GitHub/PyPI slowly')
    ap.add_argument('--image', default='pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime')
    ap.add_argument('--hours', type=float, default=6, help='expected run time, for the budget check')
    ap.add_argument('--branch', default=''); ap.add_argument('--data-tar', default=''); ap.add_argument('--train', default='')
    ap.add_argument('--offer', type=int, default=0, help='rent this offer id (still filtered)')
    a = ap.parse_args()
    env = W.vast_env()
    offers = W.vast(['search', 'offers', query(a), '-o', 'dph_total', '--storage', str(a.disk)], env)
    if a.offer:
        offers = [o for o in offers if o['id'] == a.offer]
    o = pick(offers, [g for g in a.exclude_geo.split(',') if g])
    if not o:
        sys.exit(f'no offer matches ({len(offers)} before the geo filter)')
    print(json.dumps({k: o.get(k) for k in ('id', 'gpu_name', 'dph_total', 'geolocation', 'reliability', 'inet_down', 'disk_space',
                                            'cpu_cores_effective', 'cpu_ram', 'cuda_max_good', 'dlperf')}))
    print(f'{len(offers)} offers match; cost estimate {o["dph_total"]:.3f} USD/h x {a.hours} h = {o["dph_total"] * a.hours:.2f} USD')
    if a.dry_run:
        return
    # ---- from here on it costs money ----
    if not a.name or not a.train:
        sys.exit('--name and --train are needed to rent')
    if subprocess.run(['pgrep', '-f', 'train_ben/vast/watchdog.py'], capture_output=True).returncode:
        sys.exit('watchdog.py is not running: start it first (tmux new -d -s vastwd python train_ben/vast/watchdog.py)')
    baseline, stop_at = W.budget()
    spent = sum(json.load(open(W.STATE)).values()) if os.path.exists(W.STATE) else 0.0
    if spent + o['dph_total'] * a.hours >= stop_at:
        sys.exit(f'budget: spent ~{spent:.2f} + {o["dph_total"] * a.hours:.2f} would reach stop_at {stop_at}')
    if not (a.data_tar or os.environ.get('DATA_URL')):
        sys.exit('give --data-tar FILE or DATA_URL=<presigned URL> in the environment')
    label = W.PREFIX + a.name
    if not os.path.exists(KEY):
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', 'trideep-ben-vast', '-f', KEY], check=True)
    pk = open(KEY + '.pub').read().strip()
    onstart = (f"mkdir -p /root/.ssh; grep -q trideep-ben-vast /root/.ssh/authorized_keys 2>/dev/null || echo '{pk}' >> "
               "/root/.ssh/authorized_keys; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys")
    r = W.vast(['create', 'instance', str(o['id']), '--image', a.image, '--disk', str(a.disk), '--ssh', '--direct',
                '--label', label, '--onstart-cmd', onstart], env)
    iid = r.get('new_contract')
    if not iid:
        sys.exit(f'create failed: {str(r)[:300]}')
    print(f'{time.strftime("%T")} {label}: instance {iid}', flush=True)
    try:
        for _ in range(60):
            inst = W.vast(['show', 'instance', str(iid)], env)
            if inst.get('actual_status') == 'running':
                break
            time.sleep(10)
        else:
            raise RuntimeError(f'not running after 10 min ({inst.get("actual_status")})')
        addrs = []
        if (inst.get('ports') or {}).get('22/tcp'):
            addrs.append((inst['public_ipaddr'], inst['ports']['22/tcp'][0]['HostPort']))
        addrs.append((inst['ssh_host'], inst['ssh_port']))   # Vast's ssh proxy, when the direct port does not answer
        ip = port = None
        for _ in range(20):
            for ip_, port_ in addrs:
                if subprocess.run(ssh_cmd(ip_, port_) + ['true'], capture_output=True).returncode == 0:   # ConnectTimeout=15
                    ip, port = ip_, port_; break
            if ip:
                break
            time.sleep(10)
        if not ip:
            raise RuntimeError('ssh does not answer')
    except Exception as e:   # a box that never came up: destroy it (this script just rented it)
        print(f'{label}: {e}; destroying {iid}')
        subprocess.run([W.VAST, 'destroy', 'instance', str(iid), '-y'], env=env, capture_output=True)
        sys.exit(1)
    os.makedirs(BOXES, exist_ok=True)
    open(os.path.join(BOXES, label + '.env'), 'w').write(f'ID={iid}\nIP={ip}\nPORT={port}\n')
    branch = a.branch or subprocess.run(['git', '-C', REPO, 'branch', '--show-current'], capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory(dir=BOXES) as td:
        code = os.path.join(td, 'code.tgz')   # only what training needs (the whole tree is ~450 MB)
        subprocess.run(['git', '-C', REPO, 'archive', '--format=tar.gz', '-o', code, branch, 'train_ben',
                        'models/lang_ben_r5_half_i8', 'models/lang_ben_r5_q_i8'], check=True)
        files = [code, os.path.join(HERE, 'box_setup.sh')] + ([os.path.expanduser(a.data_tar)] if a.data_tar else [])
        scp = ['scp', '-q', '-i', KEY, '-o', 'IdentitiesOnly=yes', '-o', f'UserKnownHostsFile={os.path.expanduser("~/.ssh/known_hosts_vast_trideep")}', '-P', str(port)]
        subprocess.run(scp + files + [f'root@{ip}:/root/'], check=True)
    if a.data_tar and os.path.basename(a.data_tar) != 'data.tar':
        subprocess.run(ssh_cmd(ip, port) + [f'mv /root/{shlex.quote(os.path.basename(a.data_tar))} /root/data.tar'], check=True)
    du = os.environ.get('DATA_URL', '')
    commit = subprocess.run(['git', '-C', REPO, 'rev-parse', '--short', branch], capture_output=True, text=True).stdout.strip()
    setup = f'set -o pipefail; COMMIT={commit} DATA_URL={shlex.quote(du)} bash /root/box_setup.sh 2>&1 | tail -4'
    subprocess.run(ssh_cmd(ip, port) + [setup], check=True)
    run = f'cd /root/eci && python train_ben/train_crnn.py --out /root/out {a.train} 2>&1 | tee -a /root/out/train.out'
    subprocess.run(ssh_cmd(ip, port) + [f'tmux new -d -s train {shlex.quote(run)}'], check=True)
    print(f'{time.strftime("%T")} {label}: training started. instance {iid}')
    print('ssh: ' + ' '.join(ssh_cmd(ip, port)) + '   (tmux attach -t train; tail -f /root/out/train.jsonl)')
    print(f'results: train_ben/vast/fetch_results.sh {label}   destroy: vastai destroy instance {iid} -y')


if __name__ == '__main__':
    main()
