#!/bin/bash
# v3 pipeline: wide-DR demos -> LeRobot dataset -> ACT -> eval. Log: broom/run_v3.log
set -x
cd /home/gixadmin/balni_sim; export XDG_RUNTIME_DIR=/run/user/1000
B=/home/gixadmin/balni_sim/broom
PODRUN="podman run --rm --device nvidia.com/gpu=all -e NVIDIA_DRIVER_CAPABILITIES=all -e HF_HOME=/home/gixadmin/balni_sim/hf -v /home/gixadmin:/home/gixadmin -v /home/gixadmin/balni_sim:/work -w /home/gixadmin/balni_sim/broom localhost/lerobot-train:latest"
echo "== demos $(date)"
for i in 0 1 2 3; do
  BALNI_WIDE=1 .venv/bin/python $B/gen_demos.py 30 $((11000 + i * 1000)) $B/demos_v3/wide$i > $B/demos_v3_wide$i.log 2>&1 &
done
for i in 0 1; do
  .venv/bin/python $B/gen_demos.py 20 $((15000 + i * 1000)) $B/demos_v3/norm$i > $B/demos_v3_norm$i.log 2>&1 &
done
wait
grep -h DONE $B/demos_v3_*.log
echo "== convert $(date)"
podman run --rm -e HF_HOME=/work/hf -e DS_STREAM=1 -e DS_ROOT=/work/broom/lerobot_broom_v3 -e DS_REPO=local/balni_broom_v3 \
  -e DS_GLOB="/work/broom/demos_v3/*/ep_*.npz" -v $PWD:/work localhost/lerobot-train:latest python3 /work/broom/to_lerobot.py 2>&1 | grep -v "^saved" | tail -5
echo "== train $(date)"
rm -rf $B/runs/act_broom_v3
podman run --rm --name act_broom_v3 --device nvidia.com/gpu=all --shm-size=16g -e HF_HOME=/work/hf -e WANDB_MODE=disabled -v $PWD:/work localhost/lerobot-train:latest \
  lerobot-train --policy.type=act --dataset.repo_id=local/balni_broom_v3 --dataset.root=/work/broom/lerobot_broom_v3 --dataset.video_backend=pyav \
  --steps=80000 --batch_size=8 --num_workers=4 --save_freq=20000 --log_freq=1000 --output_dir=/work/broom/runs/act_broom_v3 \
  --policy.push_to_hub=false --policy.device=cuda > $B/train_v3.log 2>&1
tail -c 300 $B/train_v3.log
CK=$B/runs/act_broom_v3/checkpoints/last/pretrained_model
echo "== eval $(date)"
$PODRUN bash -c "OUT=$B/eval_v3 python3 eval_act.py $CK 20 2>&1 | grep -E 'SUCC|fail|rate' | tail -3; CK=$CK OUT=$B/eval_hard_v3 python3 eval_hard.py 10 2>&1 | grep -E '^==|DONE'"
echo "== ALL DONE $(date)"
