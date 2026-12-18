#!/bin/bash -l
# PLAN_CN.md 2026-12-09 21:15: rerun of the stalled signed-difference WHU repeats 2-3 (Remote I/O on /scratch) and resubmission of the
# not-yet-started LEVIR control, all with job_um_signed2.sh (every write on node-local disk). Does nothing unless both WHU logs are stale.
set -u
S=$HOME/scratch/sv; cd $S; X=UniMatch/more-scenarios/remote-sensing-signed/exp
echo "==== $(date -u) signed rerun"
for T in um_signed_whu5_rep2 um_signed_whu5_rep3; do
  ls -l --time-style=+%F_%T logs/$T.log
  if [ -n "$(find logs/$T.log -mmin -30)" ]; then echo "$T.log was updated in the last 30 min: nothing done"; exit 0; fi
done
squeue -u $USER
L=$(cat um_signed_levir_job.txt 2>/dev/null)
scancel 1335714_2 1335714_3 ${L:+$L}; echo "cancelled 1335714_2 1335714_3 ${L}"; sleep 30
for T in um_signed_whu5_rep2 um_signed_whu5_rep3; do mv logs/$T.log logs/$T.fail1.log; [ -d $X/$T ] && mv $X/$T $X/$T.fail1; done
for T in um_signed_levir5_rep1 um_signed_levir5_rep2 um_signed_levir5_rep3; do [ -e logs/$T.log ] && { echo "UNEXPECTED: $T.log exists, stopping"; exit 1; }; done
J1=$(sbatch --parsable --array=2-3 -p csgpu --constraint=a100 -t 12:00:00 upload/job_um_signed2.sh whu) || { echo "sbatch whu failed"; exit 1; }
J2=$(sbatch --parsable --array=1-3 -p csgpu --constraint=a100 -t 12:00:00 upload/job_um_signed2.sh levir) || { echo "sbatch levir failed"; exit 1; }
echo "$J1" >> um_signed_job.txt; echo "$J2" > um_signed_levir_job.txt
echo "resubmitted whu 2-3 as $J1, levir 1-3 as $J2"; squeue -u $USER
