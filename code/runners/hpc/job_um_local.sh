#!/bin/bash -l
#SBATCH -J svum
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o logs/slurm_%x_%A_%a.out
# Official UniMatch (remote-sensing), 5% split, as released; data read from a node-local copy (job_um.sh + local copy, 12-09). $1 = smoke (LEVIR, 1 epoch) or rep (array 1-3 LEVIR, 4-6 WHU).
S=$HOME/scratch/sv; cd $S/UniMatch/more-scenarios/remote-sensing
export PATH=$S/bin:$S/env/bin:$PATH   # 12-07: conda activate fails in batch jobs; compute nodes have no git (bin/git answers only rev-parse HEAD)
unset SLURM_JOB_ID SLURM_JOBID   # 12-07: launch as in the local runs (torch.distributed.launch), not via the code's srun branch
export MPLBACKEND=Agg
nvidia-smi --query-gpu=name,memory.total --format=csv; which python git; python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
if [ "$1" = smoke ]; then TAG=um_official_smoke; D=levir; C=configs/smoke_levir.yaml
else i=$SLURM_ARRAY_TASK_ID; if [ $i -le 3 ]; then D=levir; k=$i; else D=whu; k=$((i-3)); fi; TAG=um_official_${D}5_rep$k; C=configs/sonic_$D.yaml; fi
# 12-09: three runs on sonicgpu6 stopped on "Remote I/O error" reading images from /scratch. Same run, but the data folder is
# first copied to the node's local disk and a copy of the config points data_root there. Training and splits are unchanged.
L=${TMPDIR:-/tmp}/um_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $L
DR=$(grep -E '^data_root:' $C | awk '{print $2}'); df -h $L | tail -1
cp -rL "$DR" $L/data || { echo "local copy failed"; exit 1; }
echo "copied $(find $L/data -type f | wc -l) files from $DR to $L/data"
sed -E "s#^data_root:.*#data_root: $L/data#" $C > $L/config.yaml; diff $C $L/config.yaml; C=$L/config.yaml
trap 'rm -rf $L' EXIT
E=$(grep -E '^epochs:' $C | awk '{print $2}'); SP=exp/$TAG; mkdir -p $SP; PORT=$((20000 + RANDOM % 20000))
echo "$TAG on $(hostname) $(date -u)"
python -m torch.distributed.launch --nproc_per_node=1 --master_addr=localhost --master_port=$PORT unimatch.py \
  --config=$C --labeled-id-path splits/$D/5%/labeled.txt --unlabeled-id-path splits/$D/5%/unlabeled.txt \
  --save-path $SP --port $PORT > $S/logs/$TAG.log 2>&1; RC=$?
N=$(grep -c '\*\*\*\*\* Evaluation \*\*\*\*\* >>>> Changed IoU:' $S/logs/$TAG.log)
echo "$TAG exit $RC, evaluations $N of $E $(date -u)" | tee -a $S/logs/$TAG.log
[ "$N" = "$E" ] || exit 1   # an exit-time crash after all evaluations still counts (rule of 12-05)
