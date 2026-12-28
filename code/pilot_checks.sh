#!/usr/bin/env bash
# Robustness checks for the best pilot config (t4: lam=10, exp-level=0.4):
#  (1) Zero-DCE++dagger with the same exposure target (no detector loss)
#  (2) t4 with seeds 1, 2      (3) t4 trained for 3 epochs
#  (4) every method re-scored on sequence-disjoint VD-Night-Val / VD-Night-Test (results/pilot_valtest.csv)
cd "$(dirname "$0")"
P=${PY:-python}
DATA=../datasets/VisDrone/VisDrone2019-DET-train/images
DET=../weights/visdrone/yolo11n.pt

train() {  # name, args...
  name=$1; shift
  echo "$(date +%H:%M) TRAIN $name $*"
  $P -u train_enhancer.py --data $DATA --out ../runs/daze/$name --bs 8 --workers 2 "$@" > ../logs/$name.log 2>&1 \
    || echo "$(date +%H:%M) TRAIN FAIL $name"
}

train c1_zdcepp_dagger_lvl04 --epochs 1 --seed 0 --lam 0 --exp-level 0.4
train c2_t4_s1 --det $DET --epochs 1 --seed 1 --lam 10 --exp-level 0.4
train c3_t4_s2 --det $DET --epochs 1 --seed 2 --lam 10 --exp-level 0.4
train c4_t4_ep3 --det $DET --epochs 3 --seed 0 --lam 10 --exp-level 0.4

SPLITS="../splits/VD-Night-Val/data.yaml ../splits/VD-Night-Test/data.yaml ../splits/VD-Dark-Alt/data.yaml"
ev() {  # tag, enh
  $P eval_enh.py --weights $DET --enh "$2" --data $SPLITS --tag "$1" --csv ../results/pilot_valtest.csv 2>&1 \
    | grep -E "^\['|Error" | cut -d, -f1,4,7,8
}
echo "$(date +%H:%M) EVAL"
ev "none" none
for n in pilot_y11n pilot_zdcepp_dagger t1_lam10 t2_lam10_exp1 t3_noexp t4_lam10_lvl04 t5_lam30_exp1 \
         c1_zdcepp_dagger_lvl04 c2_t4_s1 c3_t4_s2 c4_t4_ep3; do
  ev "$n" "daze:../runs/daze/$n/enhancer.pt"
done
for m in clahe zerodce zerodcepp ruas sci pairlie enlightengan; do ev "$m" "$m"; done
$P eval_enh.py --weights $DET --enh retinexformer --batch 1 --data $SPLITS --tag retinexformer \
  --csv ../results/pilot_valtest.csv 2>&1 | grep -E "^\['|Error" | cut -d, -f1,4,7,8
echo "$(date +%H:%M) CHECKS DONE"
