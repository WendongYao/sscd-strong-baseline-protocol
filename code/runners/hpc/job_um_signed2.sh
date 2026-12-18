#!/bin/bash -l
#SBATCH -J svs2
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o logs/slurm_%x_%A_%a.out
# PLAN_CN.md 2026-12-09 21:15: same as job_um_signed.sh / job_um_signed_levir.sh ($1 = whu | levir; array index = repeat), but every
# file the run writes (exp dir: TensorBoard + checkpoints; the training log) goes to the node's local disk, because writes to /scratch
# failed with Remote I/O errors. The log is copied back to /scratch/sv/logs every 60 s and at the end. Training is unchanged.
S=$HOME/scratch/sv; cd $S/UniMatch/more-scenarios/remote-sensing-signed
export PATH=$S/bin:$S/env/bin:$PATH   # 12-07: conda activate fails in batch jobs; compute nodes have no git (bin/git answers only rev-parse HEAD)
unset SLURM_JOB_ID SLURM_JOBID   # 12-07: launch as in the local runs (torch.distributed.launch), not via the code's srun branch
export MPLBACKEND=Agg
nvidia-smi --query-gpu=name,memory.total --format=csv; which python git; python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
D=$1; case $D in whu|levir) ;; *) echo "bad dataset $D"; exit 1;; esac
TAG=um_signed_${D}5_rep$SLURM_ARRAY_TASK_ID; C=configs/sonic_$D.yaml
sed -n 42,43p model/semseg/deeplabv3plus.py
# 12-09: three runs on sonicgpu6 stopped on "Remote I/O error" reading images from /scratch. Same run, but the data folder is
# first copied to the node's local disk and a copy of the config points data_root there. Training and splits are unchanged.
L=${TMPDIR:-/tmp}/um_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $L
DR=$(grep -E '^data_root:' $C | awk '{print $2}'); df -h $L | tail -1
cp -rL "$DR" $L/data || { echo "local copy failed"; exit 1; }
echo "copied $(find $L/data -type f | wc -l) files from $DR to $L/data"
sed -E "s#^data_root:.*#data_root: $L/data#" $C > $L/config.yaml; diff $C $L/config.yaml; C=$L/config.yaml
trap 'rm -rf $L' EXIT
E=$(grep -E '^epochs:' $C | awk '{print $2}'); SP=$L/exp/$TAG; mkdir -p $SP; PORT=$((20000 + RANDOM % 20000))
LOG=$L/$TAG.log; touch $LOG
( while sleep 60; do cp $LOG $S/logs/$TAG.log 2>/dev/null; done ) & CP=$!
echo "$TAG on $(hostname) $(date -u)"
python -m torch.distributed.launch --nproc_per_node=1 --master_addr=localhost --master_port=$PORT unimatch.py \
  --config=$C --labeled-id-path splits/$D/5%/labeled.txt --unlabeled-id-path splits/$D/5%/unlabeled.txt \
  --save-path $SP --port $PORT > $LOG 2>&1; RC=$?
kill $CP 2>/dev/null
N=$(grep -c '\*\*\*\*\* Evaluation \*\*\*\*\* >>>> Changed IoU:' $LOG)
echo "$TAG exit $RC, evaluations $N of $E $(date -u)" | tee -a $LOG
for k in 1 2 3; do cp $LOG $S/logs/$TAG.log && break; sleep 30; done
[ "$N" = "$E" ] || exit 1   # an exit-time crash after all evaluations still counts (rule of 12-05)
