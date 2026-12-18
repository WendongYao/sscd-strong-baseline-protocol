#!/bin/bash -l
# PLAN_CN.md 2026-12-10 12:30: the three WHU 100% runs (queue lines 1, 6, 11) cannot run with job_btcnp.sh (full/whu/test was not
# copied to the node-local disk; line 1 stopped at data loading, before any training). Cancels the still-queued lines 6 and 11,
# keeps the failed log of line 1 as .fail1, and resubmits lines 1, 6, 11 with job_btcnp2.sh (only the copy step changed).
set -u
S=$HOME/scratch/sv; U=$S/upload; cd $S
echo "==== $(date -u) btcnp rerun of WHU full"
A=$(cat btcnp_array_job.txt) || { echo "no array job id"; exit 1; }
[ -f btcnp_full_rerun_job.txt ] && { echo "already resubmitted as $(cat btcnp_full_rerun_job.txt); nothing done"; exit 0; }
squeue -u $USER
scancel ${A}_6 ${A}_11; echo "cancelled ${A}_6 ${A}_11"; sleep 20
for T in whu_r50np_sup_full_s42 whu_r50np_sup_full_s43 whu_r50np_sup_full_s44; do
  [ -f logs/btcnp_res_$T.csv ] && { echo "UNEXPECTED: $T has a result line, stopping"; exit 1; }
  [ -f logs/btcnp_$T.log ] && mv logs/btcnp_$T.log logs/btcnp_$T.fail1.log && echo "kept logs/btcnp_$T.fail1.log"
done
J=$(sbatch --parsable --array=1,6,11 -p csgpu --constraint=a100 -t 12:00:00 $U/job_btcnp2.sh rep) || { echo "sbatch failed"; exit 1; }
echo $J > btcnp_full_rerun_job.txt; echo "resubmitted WHU full (queue lines 1,6,11) as $J"; squeue -u $USER
