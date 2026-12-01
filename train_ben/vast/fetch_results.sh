#!/bin/bash
# Copy /root/out (best.pt, last.pt, train.jsonl, train.out, arch.json, charset.json) of a train_ben Vast box to this box.
#   train_ben/vast/fetch_results.sh LABEL [DEST]     LABEL = trideep-ben-<name> (address from ~/data/vast-boxes/LABEL.env)
# DEST defaults to ~/data/ben-train-runs/LABEL. Safe to re-run (rsync copies only what changed). Destroying the box is separate.
set -euo pipefail
L=$1; DEST=${2:-$HOME/data/ben-train-runs/$L}
. "$HOME/data/vast-boxes/$L.env"
mkdir -p "$DEST"
SSH="ssh -i $HOME/.ssh/id_ed25519_vast_trideep -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_vast_trideep -p $PORT"
rsync -a --partial -e "$SSH" "root@$IP:/root/out/" "$DEST/"
ls -la "$DEST" | tail -n +2
tail -n 1 "$DEST/train.jsonl" 2>/dev/null | cut -c1-300 || true
