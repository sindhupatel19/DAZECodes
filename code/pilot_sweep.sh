#!/usr/bin/env bash
# Pilot sweep: 1-epoch DAZE variants with more weight on the detector-aware term / weaker exposure pull.
# Each config is trained, then evaluated on VD-Night-Real and VD-Dark-Alt (results/pilot_main.csv).
cd "$(dirname "$0")"
P=${PY:-python}
DATA=../datasets/VisDrone/VisDrone2019-DET-train/images
DET=../weights/visdrone/yolo11n.pt
SPLITS="../splits/VD-Night-Real/data.yaml ../splits/VD-Dark-Alt/data.yaml"

run() {  # name, extra args...
  name=$1; shift
  echo "$(date +%H:%M) START $name $*"
  $P -u train_enhancer.py --data $DATA --det $DET --out ../runs/daze/$name --epochs 1 --bs 8 --workers 2 --seed 0 "$@" \
     > ../logs/$name.log 2>&1 || { echo "$(date +%H:%M) TRAIN FAIL $name"; return; }
  $P eval_enh.py --weights $DET --enh daze:../runs/daze/$name/enhancer.pt --data $SPLITS --tag "$name" \
     --csv ../results/pilot_main.csv 2>&1 | grep "^\['" | cut -d, -f1,4,7,8
}

run t1_lam10        --lam 10
run t2_lam10_exp1   --lam 10 --w-exp 1
run t3_noexp        --lam 1 --w-exp 0
run t4_lam10_lvl04  --lam 10 --exp-level 0.4
run t5_lam30_exp1   --lam 30 --w-exp 1
echo "$(date +%H:%M) SWEEP DONE"
