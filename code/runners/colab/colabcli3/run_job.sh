#!/usr/bin/env bash
# Runs the ResNet-50 20% queue on the grabbed A100 session: uploads job_${Q}.py, starts it detached on the VM,
# then every 5 minutes runs a tiny `colab exec` (status read; this also keeps the kernel active), pulls the results,
# and stops the session when the queue is done or has stopped making progress. Safe to start again (finished runs are skipped).
set -u
source /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/colabcli3/common.sh
Q=$(tr -d '\r\n ' < "$BASE/current_queue.txt" 2>/dev/null); Q=${Q:-r50_20}   # which queue this account runs (job_$Q.py)
T(){ local s=$1; shift; timeout -k 10 "$s" "$@"; }   # hard time limit for every colab call
exec > >(tee -a "$LOG/job.log") 2>&1
R=/content/btc_semi; OUTD=$BASE/results
pull(){ T 300 "$C" download -s "$SESSION" "$R/results_${Q}.csv" "$OUTD/results_${Q}.csv" >/dev/null 2>&1
        T 300 "$C" download -s "$SESSION" /content/job.log "$OUTD/job_remote.log" >/dev/null 2>&1; }
nrows(){ [ -f "$OUTD/results_${Q}.csv" ] && echo $(( $(wc -l < "$OUTD/results_${Q}.csv") - 1 )) || echo 0; }
probe(){ printf '%s\n' "import json, os, subprocess" \
  "s = json.load(open('/content/btc_semi/status.json')) if os.path.exists('/content/btc_semi/status.json') else {}" \
  "alive = subprocess.run(['pgrep', '-f', 'job_${Q}.py'], capture_output=True).returncode == 0" \
  "print('PROBE', s.get('state', 'NONE'), 'alive' if alive else 'dead', s.get('tag', ''), s.get('updated', ''))" | T 150 "$C" exec -s "$SESSION" 2>&1 | grep PROBE | tail -1; }
seed_results(){ [ -s "$OUTD/results_${Q}.csv" ] || return 0   # new VM after a lost session: finished runs are skipped
  printf '%s\n' "import os" "os.makedirs('/content/btc_semi', exist_ok=True)" | T 150 "$C" exec -s "$SESSION" >/dev/null 2>&1
  T 300 "$C" upload -s "$SESSION" "$OUTD/results_${Q}.csv" /content/seed_results.csv >/dev/null 2>&1 || return 0
  printf '%s\n' "import os, shutil" "d = '/content/btc_semi/results_${Q}.csv'" \
    "if not os.path.exists(d) and os.path.exists('/content/seed_results.csv'): shutil.copyfile('/content/seed_results.csv', d); print('seeded results')" | T 150 "$C" exec -s "$SESSION"; }
extra_uploads(){ [ -f "$BASE/uploads_${Q}.txt" ] || return 0   # large inputs the VM cannot download itself (e.g. CDD.zip), "local remote" per line
  # 12-02: one 1.4 GB upload got HTTP 500 from the runtime's contents API, so each file is sent in 16 MB parts and joined on the VM
  local PD=/tmp/colab_parts_${SESSION} n i p
  while read -r L R; do [ -n "${L:-}" ] || continue
    rm -rf "$PD"; mkdir -p "$PD"; split -b 16M -d -a 4 "$L" "$PD/part_" || return 1
    n=$(ls "$PD" | wc -l); i=0; echo "$(ts) uploading $L -> $R in $n parts"
    printf '%s\n' "import glob, os" "[print('HAVE', os.path.basename(p), os.path.getsize(p)) for p in sorted(glob.glob('$R.part_*'))]" | T 150 "$C" exec -s "$SESSION" 2>/dev/null | grep '^HAVE' > /tmp/have_${SESSION}.txt
    echo "$(ts) parts already on the VM: $(wc -l < /tmp/have_${SESSION}.txt)"
    for p in "$PD"/part_*; do i=$((i+1)); local ok=0
      grep -qx "HAVE $(basename "$R").$(basename "$p") $(stat -c %s "$p")" /tmp/have_${SESSION}.txt && continue   # resume: same name and size already uploaded
      for a in 1 2 3; do T 900 "$C" upload -s "$SESSION" "$p" "$R.$(basename "$p")" < /dev/null > /tmp/up_${SESSION}.txt 2>&1 && { ok=1; break; }
        echo "$(ts) part $i/$n attempt $a failed: $(grep -a -v '^[│╭╰ ]' /tmp/up_${SESSION}.txt | tail -2 | tr '\n' ' ' | cut -c1-300)"; sleep 60; done
      [ $ok = 1 ] || return 1; [ $((i % 10)) = 0 ] && echo "$(ts) uploaded $i/$n"
    done
    printf '%s\n' "import glob, os" "ps = sorted(glob.glob('$R.part_*'))" \
      "with open('$R', 'wb') as o:" "    for p in ps: o.write(open(p, 'rb').read())" \
      "[os.remove(p) for p in ps]" "s = os.path.getsize('$R')" "print('joined', len(ps), 'parts', s, 'bytes')" \
      "if len(ps) == $n and s == $(stat -c %s "$L"): open('$R.done', 'w').write('ok'); print('marked $R')" \
      "else: print('JOIN MISMATCH')" | T 600 "$C" exec -s "$SESSION" | tee /tmp/join_${SESSION}.txt
    grep -q "marked $R" /tmp/join_${SESSION}.txt || return 1; rm -rf "$PD"
  done < "$BASE/uploads_${Q}.txt"; }
start_job(){ seed_results; extra_uploads || return 1; T 600 "$C" upload -s "$SESSION" "$BASE/job_${Q}.py" /content/job_${Q}.py || return 1
  printf '%s\n' "import subprocess" "subprocess.Popen('nohup python3 -u /content/job_${Q}.py >> /content/job.log 2>&1 &', shell=True)" "print('started')" | T 150 "$C" exec -s "$SESSION"; }
echo "==== $(ts) job start"; echo "RUNNING $(ts)" > "$LOG/job.status"
T 120 "$C" status -s "$SESSION" || { echo "no session $SESSION"; echo "FAIL no-session $(ts)" > "$LOG/job.status"; exit 1; }
for k in 1 2 3; do P=$(probe); echo "$(ts) probe $k: $P"; [ -n "$P" ] && break; sleep 20; done
case "$P" in *alive*) echo "job already running on the VM";; *) start_job || { echo "FAIL start"; echo "FAIL start $(ts)" > "$LOG/job.status"; exit 1; }; RESTARTS=0;; esac
RESTARTS=${RESTARTS:-0}; LAST=$(date +%s); PREV=""; RESULT=""
while true; do
  sleep 300
  P=$(probe); pull; N=$(nrows)
  echo "$(ts) $P | results $N/9"; echo "RUNNING $(ts) $N/9 | $P" > "$LOG/job.status"
  [ "$P" != "$PREV" ] && { LAST=$(date +%s); PREV=$P; }
  case "$P" in
    *"PROBE DONE"*) RESULT=DONE; break;;
    *"PROBE FAIL"*) RESULT=FAIL; break;;
    *dead*) if [ "$N" -ge 9 ]; then RESULT=DONE; break; fi
            if [ $RESTARTS -lt 2 ]; then RESTARTS=$((RESTARTS + 1)); echo "job process gone; restart $RESTARTS"; start_job; else RESULT=STOPPED; break; fi;;
  esac
  if [ -z "$P" ] && [ $(( $(date +%s) - LAST )) -gt 2700 ]; then RESULT=UNREACHABLE; break; fi
done
pull; T 900 "$C" download -s "$SESSION" "$R/logs" "$OUTD/remote_logs" >/dev/null 2>&1
if [ "$RESULT" != UNREACHABLE ]; then T 300 "$C" stop -s "$SESSION"; echo "$(ts) session stopped ($RESULT)"
else mv "$LOG/GRABBED.txt" "$LOG/GRABBED_lost_$(date -u +%m%d_%H%M).txt" 2>/dev/null; echo "$(ts) session lost; GRABBED.txt moved so the grab buttons work again"; fi
echo "$RESULT $(ts) $(nrows)/9" > "$LOG/job.status"
notify "Colab 队列结束: $RESULT" "queue ${Q}: 已完成 $(nrows)/9 次。结果在 colabcli3\\results"
