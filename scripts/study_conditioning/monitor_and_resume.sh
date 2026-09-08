#!/usr/bin/env bash
#
# Helper script to monitor active training processes, sync sweep.db,
# and resume 07_exhaustive_conditioning.sh across all 16 GPUs.
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"

echo "=== Monitoring active training processes before resuming sweep ==="
while true; do
    active=$("${PYTHON}" -c "
import subprocess
ps = subprocess.check_output(['ps', '-ef']).decode()
lines = [l for l in ps.splitlines() if 'csc.launch.train' in l]
print(len(lines))
")
    echo "[$(date '+%H:%M:%S')] Active training processes remaining: ${active}"
    if [[ "${active}" -eq 0 ]]; then
        echo "All prior training processes finished cleanly!"
        break
    fi
    sleep 20
done

echo "=== Syncing sweep.db with on-disk DONE sentinels ==="
"${PYTHON}" -c "
import sqlite3, json, time
from pathlib import Path

con = sqlite3.connect('runs/exhaustive/sweep.db')
cur = con.cursor()
running = cur.execute('SELECT name FROM jobs WHERE status != \"done\"').fetchall()
count = 0
for name, in running:
    dones = list(Path('runs/exhaustive').glob(f'**/{name}/DONE'))
    if dones:
        run_dir = dones[0].parent
        summary_file = run_dir / 'summary.json'
        seconds = 0.0
        if summary_file.exists():
            try:
                data = json.loads(summary_file.read_text())
                seconds = data.get('wall_time_s', 0.0)
            except Exception:
                pass
        cur.execute('UPDATE jobs SET status = \"done\", returncode = 0, seconds = ?, updated_at = ? WHERE name = ?', (seconds, time.time(), name))
        count += 1
con.commit()
print(f'Synced {count} jobs to status=done in sweep.db')
"

echo "=== Resuming exhaustive conditioning sweep across all 16 GPUs ==="
GPUS=0-15 bash scripts/study_conditioning/07_exhaustive_conditioning.sh

