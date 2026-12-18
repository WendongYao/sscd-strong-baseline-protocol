#!/bin/bash -l
# PLAN_CN.md 2026-12-09 12:40: counterfactual on the official UniMatch remote-sensing code. Copies remote-sensing to
# remote-sensing-signed (without exp/), removes ONLY the two .abs() of the bi-temporal difference in DeepLabV3+, checks
# that the copy differs from the original in exactly those two lines, then submits 3 WHU 5% runs (array 1-3).
set -u
S=$HOME/scratch/sv; M=$S/UniMatch/more-scenarios; O=$M/remote-sensing; N=$M/remote-sensing-signed; F=model/semseg/deeplabv3plus.py
cd $S; echo "==== $(date -u) signed setup"; (cd $S/UniMatch && $S/bin/git rev-parse HEAD)
if [ ! -d $N ]; then mkdir $N && tar -C $O --exclude=./exp -cf - . | tar -C $N -xf - || { echo "copy failed"; exit 1; }; fi
sed -i -E '42s/^( *c1 = \(c11 - c21\))\.abs\(\)$/\1/; 43s/^( *c4 = \(c14 - c24\))\.abs\(\)$/\1/' $N/$F
sed -n 40,44p $N/$F
D=$(diff -r -x exp $O $N); echo "$D"
nl=$(echo "$D" | grep -c '^[<>]'); nf=$(echo "$D" | grep -c '^diff ')
[ "$nl" = 4 ] && [ "$nf" = 1 ] && ! echo "$D" | grep -q "^Only in" && echo "$D" | grep -q "^> *c1 = (c11 - c21)$" && echo "$D" | grep -q "^> *c4 = (c14 - c24)$" \
  || { echo "UNEXPECTED DIFF: not submitted"; exit 1; }
echo "diff OK: only the two .abs() removed"
J=$(sbatch --parsable --array=1-3 -p csgpu --constraint=a100 -t 12:00:00 $S/upload/job_um_signed.sh) || { echo "sbatch failed"; exit 1; }
echo $J > $S/um_signed_job.txt; echo "submitted $J"; squeue -u $USER
