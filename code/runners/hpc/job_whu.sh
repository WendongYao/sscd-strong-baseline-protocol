#!/bin/bash -l
#SBATCH -J svwhu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o logs/slurm_%x_%A_%a.out
# Official SemiCD-VL, WHU-CD 5% (exp 48), as released. $1 = smoke (1 epoch, must give exactly 1 evaluation) or rep (80 epochs).
S=$HOME/scratch/sv; cd $S/repo
export PATH=$S/bin:$S/env/bin:$PATH   # 12-07: conda activate fails in batch jobs; compute nodes have no git (bin/git answers only rev-parse HEAD)
unset SLURM_JOB_ID SLURM_JOBID   # 12-07: launch as in the local runs (torch.distributed.launch), not via the code's srun branch
export MPLBACKEND=Agg   # as locally (12-05)
nvidia-smi --query-gpu=name,memory.total --format=csv; which python git; python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
if [ "$1" = smoke ]; then TAG=semicdvl_whu5_smoke; C=configs/generated/smoke_whu5.yaml; E=1
else TAG=semicdvl_whu5_rep${SLURM_ARRAY_TASK_ID}; C=$(cat $S/c48.txt); E=80; fi
echo "$TAG on $(hostname) $(date -u)"
bash scripts/train.sh diffmatch_fixmatch "$C" 1 > $S/logs/$TAG.out 2>&1; RC=$?
N=$(python $S/upload/parse_log.py $S/logs/$TAG.out | python -c 'import json,sys; print(json.load(sys.stdin)["n_evals"])')
echo "$TAG exit $RC, evaluations $N of $E $(date -u)" | tee -a $S/logs/$TAG.out
[ "$N" = "$E" ] || exit 1   # an exit-time crash after all evaluations still counts (rule of 12-05)
