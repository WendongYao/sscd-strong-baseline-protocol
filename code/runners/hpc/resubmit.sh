#!/bin/bash -l
# 12-07: cancel every job of this account, add a git stand-in for compute nodes, then submit the smoke + repeats of
# official SemiCD-VL (WHU 5%) and official UniMatch (LEVIR/WHU 5%) on A100 only (V100 16 GB is below the >19 GB that
# both needed locally). Setup steps are not repeated: they all passed (see setup.log / um_setup.log).
S=$HOME/scratch/sv; U=$S/upload; cd $S
echo "==== $(date -u) resubmit"
scancel -u $USER; sleep 10; squeue -u $USER
mkdir -p $S/bin; cat > $S/bin/git <<'G'
#!/bin/bash
# stand-in for compute nodes without git: answers only "git rev-parse HEAD" from the .git/HEAD of the current repo
[ "$1 $2" = "rev-parse HEAD" ] || exit 1
d=$PWD; while [ "$d" != / ] && [ ! -d "$d/.git" ]; do d=$(dirname "$d"); done
h=$(cat "$d/.git/HEAD"); case $h in ref:*) cat "$d/.git/${h#ref: }";; *) echo "$h";; esac
G
chmod +x $S/bin/git; (cd $S/repo && $S/bin/git rev-parse HEAD); (cd $S/UniMatch && $S/bin/git rev-parse HEAD)
grep -rn "SLURM_JOB" $S/repo --include=*.py | head -5; grep -n "SLURM_JOB" $S/UniMatch/more-scenarios/remote-sensing/util/dist_helper.py
A='-p csgpu --constraint=a100'
J1=$(sbatch --parsable $A -t 02:00:00 $U/job_whu.sh smoke) && echo $J1 > smoke_job.txt
J2=$(sbatch --parsable --dependency=afterok:$J1 --array=1-3 $A $U/job_whu.sh rep) && echo $J2 > array_job.txt
J3=$(sbatch --parsable $A -t 02:00:00 $U/job_um.sh smoke) && echo $J3 > um_smoke_job.txt
J4=$(sbatch --parsable --dependency=afterok:$J3 --array=1-6 $A $U/job_um.sh rep) && echo $J4 > um_array_job.txt
echo "semicdvl smoke $J1 array $J2 / unimatch smoke $J3 array $J4"
echo "DONE resubmit $(date -u '+%F %T') smoke=$J1 array=$J2" > setup.status
echo "DONE resubmit $(date -u '+%F %T') smoke=$J3 array=$J4" > um_setup.status
squeue -u $USER
