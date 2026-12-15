#!/bin/bash
# Example: ./scripts/eval.sh e_preds ckpts/BiRefNet-V2
# CPU-only evaluation, testsets in series; per-testset console (progress bars) goes to
# e_logs/{testset}_eval.log, the terminal shows stage lines + result tables.

pred_root=${1:-e_preds}
ckpt_folder=${2:-$(python3 -c "from glob import glob; import os; print(sorted(glob(os.path.join('ckpts', '*')))[-1])")}

task=$(python3 -m configs.config --print_task)
testsets=$(python3 -m configs.config --print_testsets)

testsets=(`echo ${testsets} | tr ',' ' '`) && testsets=${testsets[@]}
case "${task}" in
    'DIS5K') metrics='F+WF+MAE+S+E+HCE' ;;
    'COD') metrics='S+F+WF+E+MAE' ;;
    'HRSOD') metrics='S+F+MAE+E' ;;
    'General') metrics='F+MAE+S+mMSE' ;;
    'General-2K') metrics='F+MAE+S+mMSE' ;;
    'Matting') metrics='SAD+mMSE+MAD+GRAD+CONN' ;;
    'PolypSeg') metrics='Dice+IoU+WF+S+E+MAE' ;;
esac

# Default workers = per-2-GPU-slot CPU share minus the overlapping next run's training
# dataloaders (2 DDP procs x config.num_workers): training outranks eval. cgroup quota, not nproc.
cores=$(nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r q p < /sys/fs/cgroup/cpu.max && [ "${q}" != "max" ] && cores=$(( q / p ))
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    [ "${q}" -gt 0 ] && cores=$(( q / p ))
fi
gpus=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU'); gpus=${gpus:-0}
pairs=$(( gpus > 2 ? gpus / 2 : 1 ))
train_loaders=$(python3 -c "from configs.config import config; print(2 * config.num_workers)")
workers=$(( cores / pairs - train_loaders )); [ "${workers}" -lt 1 ] && workers=1
EVAL_WORKERS="${EVAL_WORKERS:-${workers}}"

mkdir -p e_logs
for testset in ${testsets}; do
    echo "[eval] ${testset}: ${EVAL_WORKERS} workers ($(date +%H:%M:%S))"
    python eval.py --pred_root ${pred_root} --data_lst ${testset} --metrics ${metrics} --ckpt_folder ${ckpt_folder} \
        --num_workers ${EVAL_WORKERS} > "e_logs/${testset}_eval.log" 2>&1 \
        || echo "[eval] ${testset}: eval.py exited $? (see e_logs/${testset}_eval.log)" >&2
    [ -f "e_results/${testset}_eval.log" ] && cat "e_results/${testset}_eval.log"
done

echo Evaluation finished at $(date)
