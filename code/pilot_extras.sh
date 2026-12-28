#!/usr/bin/env bash
# Additional measurements for the pilot study (YOLO11n, community VisDrone checkpoint):
# severity curve (VD-Dark-Syn L1-L5), daytime effect / gating, NIQE, efficiency.
cd "$(dirname "$0")"
P=${PY:-python}
DET=../weights/visdrone/yolo11n.pt
R=../runs/daze
T4=$R/t4_lam10_lvl04/enhancer.pt
SYN="../splits/VD-Dark-Syn/L1/data.yaml ../splits/VD-Dark-Syn/L2/data.yaml ../splits/VD-Dark-Syn/L3/data.yaml ../splits/VD-Dark-Syn/L4/data.yaml ../splits/VD-Dark-Syn/L5/data.yaml"

ev() {  # tag enh csv batch splits...
  tag=$1; enh=$2; csv=$3; b=$4; shift 4
  $P eval_enh.py --weights $DET --enh "$enh" --batch $b --data "$@" --tag "$tag" --csv ../results/$csv 2>&1 \
    | grep -E "^\['|Error" | cut -d, -f1,4,7,8
}
echo "$(date +%H:%M) SEVERITY"
ev "none" none severity.csv 8 $SYN
ev "DAZE" "daze:$T4" severity.csv 8 $SYN
ev "Zero-DCE++dagger(0.4)" "daze:$R/c1_zdcepp_dagger_lvl04/enhancer.pt" severity.csv 8 $SYN
ev "Zero-DCE++" zerodcepp severity.csv 8 $SYN
ev "CLAHE" clahe severity.csv 8 $SYN
ev "Retinexformer" retinexformer severity.csv 1 $SYN

echo "$(date +%H:%M) DAYTIME"
DAYS="../splits/VD-Day/data.yaml ../splits/VD-Night-Real/data.yaml"
ev "none" none daytime.csv 8 $DAYS
ev "Zero-DCE++ (always on)" zerodcepp daytime.csv 8 $DAYS
ev "DAZE (always on)" "daze:$T4" daytime.csv 8 $DAYS
ev "DAZE + gating (0.35)" "daze:$T4@gate=0.35" daytime.csv 8 $DAYS

echo "$(date +%H:%M) NIQE"
$P niqe_eval.py --enh none zerodcepp sci clahe retinexformer "daze:$R/c1_zdcepp_dagger_lvl04/enhancer.pt" \
  "daze:$R/pilot_y11n/enhancer.pt" "daze:$T4" \
  --tags Input Zero-DCE++ SCI CLAHE Retinexformer "Zero-DCE++dagger(0.4)" "DAZE (default weights)" DAZE \
  --csv ../results/niqe.csv 2>&1 | grep -E "NIQE|Error"

echo "$(date +%H:%M) BENCH"
$P bench_all.py --det $DET --daze $T4 --csv ../results/efficiency.csv 2>&1 | grep -E "^\[|Error"
echo "$(date +%H:%M) EXTRAS DONE"
