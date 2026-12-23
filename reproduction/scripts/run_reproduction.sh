#!/usr/bin/env bash
# UniVAD, 1-normal-shot setting (paper Table 1): component segmentation, then the authors' test_univad.py with the arguments of their test.sh
# (--round 0: the first image of train/good is the reference; ROUND=1 takes the second one).
#   DATASETS="mvtec visa" SHOTS=1 GPU=0 bash reproduction/scripts/run_reproduction.sh        SMOKE=1 = one class only
set -u
export CUDA_VISIBLE_DEVICES=${GPU:-0}; PY=${PY:-python}; K=${SHOTS:-1}; SEED=${SEED:-0}; ROUND=${ROUND:-0}; OUT=reproduction/results; mkdir -p $OUT/logs
for ds in ${DATASETS:-mvtec visa}; do
  if [ $ds = mvtec ]; then dir=./data/mvtec; one=bottle; else dir=./data/VisA_pytorch/1cls; one=candle; fi
  name=${ds}_${K}shot_seed$SEED; [ $ROUND = 0 ] || name=${name}_round$ROUND; seg=""; cls=""; [ "${SMOKE:-0}" = 1 ] && { seg="--class_name $one"; cls="--class_name $one"; name=smoke_$name; }
  grep -q "| mean" "$OUT/logs/$name/$ds/log.txt" 2>/dev/null && { echo "skip $name"; continue; }
  a="$PY reproduction/segment.py --dataset $ds --k_shot $K --round $ROUND $seg"
  b="$PY reproduction/run_univad.py --seed $SEED -- --dataset $ds --data_path $dir --round $ROUND --image_size 448 --k_shot $K --save_path ./$OUT/logs/$name $cls"
  printf '%s\n%s\n' "$a" "$b" >> $OUT/commands.txt; mkdir -p "$OUT/logs/$name"
  $a > "$OUT/logs/$name/segment.out" 2>&1 && $b > "$OUT/logs/$name/run.out" 2>&1 || { echo "FAILED $name"; continue; }
  echo "DONE $name"
done
