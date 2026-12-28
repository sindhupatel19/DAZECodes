# DAZE: Detection-Aware Zero-Reference Low-Light Enhancement for Nighttime UAV Object Detection

Code for the paper

> Sindhu A. S. and Malapriya S., "DAZE: Detection-Aware Zero-Reference Low-Light Enhancement for
> Nighttime UAV Object Detection," *VFAST Transactions on Software Engineering*, vol. 14, no. 4, 2026.

DAZE is a 10,561-parameter curve estimator placed in front of a frozen YOLO11n detector. It is trained
only on synthetic night versions of daytime VisDrone images (the DarkSim-UAV degradation model), with the
zero-reference losses of Zero-DCE plus a feature-space term that matches the frozen detector's multi-scale
neck features on the enhanced image to those on the clean daytime image, with extra weight on annotated
objects. Real night images are used only for model selection (VD-Night-Val) and final evaluation
(VD-Night-Test).

## Repository layout

```
code/
  daze/                 DAZE package
    darksim.py          DarkSim-UAV degradation model
    enhancer.py         curve-estimation enhancer (10,561 parameters)
    losses.py           zero-reference losses and the detection-aware feature loss
    detector_features.py  frozen-detector feature hooks
    data.py, splits.py  data loading and split writing
    enh_registry.py     common interface to DAZE and all comparator enhancers
    e2e.py              detector wrapper (needed to load checkpoints)
  baselines/
    run_official.py     runs the official comparator enhancers
    lime.py             LIME re-implementation
  plots/                figure scripts
  prepare_visdrone.py   unzip VisDrone2019-DET and convert to YOLO format
  make_splits.py        build the evaluation splits (night, day, synthetic, alternative degradation)
  tools_contact_by_luma.py  contact sheets for manual screening of night candidates
  split_night_by_sequence.py  site-disjoint VD-Night-Val / VD-Night-Test partition
  train_enhancer.py     train DAZE (and the retrained Zero-DCE++ with --lam 0)
  eval_enh.py           detector accuracy behind any enhancer (mAP50, mAP50-95, per-class AP)
  bootstrap_ci.py       paired image-level bootstrap (1,000 resamples)
  niqe_eval.py          NIQE of enhanced images
  bench_all.py          parameters, GFLOPs and latency
  summarize_pilot.py    mean +- std over seeds
  pilot_sweep.sh        loss-weighting / exposure-target sweep (model selection)
  pilot_checks.sh       final configuration: seeds, retrained Zero-DCE++, 3-epoch run, val/test scoring
  pilot_extras.sh       severity curve, daytime effect and gating, NIQE, efficiency
results/                CSV files behind every table in the paper
```

## Installation

Python 3.12. Experiments were run with PyTorch 2.14.1 and Ultralytics 8.4.170 on an NVIDIA GeForce
GTX 1060 (6 GB).

```
pip install -r requirements.txt
```

All scripts are run from `code/` and use the sibling folders `../datasets`, `../splits`, `../weights`,
`../runs`, `../logs`, `../results` and `../third_party`. The shell scripts use `python`; set `PY` to use
another interpreter, e.g. `PY=../.venv/bin/python bash pilot_checks.sh`.

## 1. Data

1. Download VisDrone2019-DET (train, val, test-dev) from https://github.com/VisDrone/VisDrone-Dataset
   into `datasets/VisDrone/`, then convert it:
   ```
   python prepare_visdrone.py ../datasets/VisDrone
   ```
2. Download the detector: `yolo11n.pt` from the Hugging Face repository
   [dronefreak/visdrone-yolo11n](https://huggingface.co/dronefreak/visdrone-yolo11n) into
   `weights/visdrone/yolo11n.pt` and check its SHA-256:
   `97d78d933f46d693f68817fca253c728444aafcec92be42c86ad703ed67d40d5`.
   It is used without modification, both as the frozen network during training and as the deployed detector.

## 2. Evaluation splits

```
V=../datasets/VisDrone
# night candidates (mean luma < 0.20) from val + test-dev, with contact sheets for screening
python make_splits.py night --src $V/VisDrone2019-DET-val/images $V/VisDrone2019-DET-test-dev/images --out ../splits/VD-Night-Real
python tools_contact_by_luma.py ../splits/VD-Night-Real 0.20
```
Screen the contact sheets and write the genuine night frames to
`../splits/VD-Night-Real/night_list_verified.txt` (366 images in the paper; two daytime false positives
were rejected). Then:
```
python make_splits.py night --src x --from-list ../splits/VD-Night-Real/night_list_verified.txt --out ../splits/VD-Night-Real
python split_night_by_sequence.py          # VD-Night-Val (298 images, 1 site) / VD-Night-Test (68 images, 11 sites)
python make_splits.py night --src x --from-list ../splits/VD-Night-Val/list.txt  --out ../splits/VD-Night-Val
python make_splits.py night --src x --from-list ../splits/VD-Night-Test/list.txt --out ../splits/VD-Night-Test
python make_splits.py day --src $V/VisDrone2019-DET-val/images --out ../splits/VD-Day        # daytime frames
python make_splits.py syn --src $V/VisDrone2019-DET-val/images --out ../splits/VD-Dark-Syn   # DarkSim levels L1-L5
python make_splits.py alt --src $V/VisDrone2019-DET-val/images --out ../splits/VD-Dark-Alt   # independent degradation
```

## 3. Comparator enhancers

Clone the official repositories and their released weights into `third_party/`:
Zero-DCE (`Li-Chongyi/Zero-DCE`), Zero-DCE++ (`Li-Chongyi/Zero-DCE_extension`), RUAS (`KarelZhang/RUAS`),
SCI (`vis-opt-group/SCI`), PairLIE (`zhenqifu/PairLIE`), Retinexformer (`caiyuanhao1998/Retinexformer`,
LOL-v1 weights) and EnlightenGAN (`arsenyinfo/EnlightenGAN-inference`). The weights and settings used
are listed at the top of `baselines/run_official.py`. CLAHE and LIME need no download.

## 4. Reproducing the paper

| Paper result | Command (from `code/`) | Output |
|---|---|---|
| Model selection (loss weight and exposure target) | `bash pilot_sweep.sh` | `results/pilot_main.csv` |
| Main comparison on VD-Night-Val / VD-Night-Test / VD-Dark-Alt, three seeds, retrained Zero-DCE++, 3-epoch run | `bash pilot_checks.sh` then `python summarize_pilot.py ../results/pilot_valtest.csv` | `results/pilot_valtest.csv` |
| Paired bootstrap confidence intervals | `python bootstrap_ci.py --weights ../weights/visdrone/yolo11n.pt --methods none=none t4_s0=daze:../runs/daze/t4_lam10_lvl04/enhancer.pt t4_s1=daze:../runs/daze/c2_t4_s1/enhancer.pt t4_s2=daze:../runs/daze/c3_t4_s2/enhancer.pt --data ../splits/VD-Night-Test/data.yaml --B 1000 --csv ../results/bootstrap_ci.csv` (add other methods as `name=spec`) | `results/bootstrap_ci.csv` |
| Robustness across darkness levels, daytime effect and gating, NIQE, efficiency | `bash pilot_extras.sh` | `results/severity.csv`, `daytime.csv`, `niqe.csv`, `efficiency.csv` |
| Severity figure | `python plots/plot_severity.py ../results/severity.csv fig_severity.pdf` | figure |

The final DAZE configuration is the run `t4_lam10_lvl04` (seed 0) with seeds 1 and 2 in `c2_t4_s1`
and `c3_t4_s2`:

```
python train_enhancer.py --data ../datasets/VisDrone/VisDrone2019-DET-train/images \
    --det ../weights/visdrone/yolo11n.pt --out ../runs/daze/t4_lam10_lvl04 \
    --epochs 1 --bs 8 --seed 0 --lam 10 --exp-level 0.4
```

Other settings are the defaults of `train_enhancer.py`: Adam, learning rate 1e-4, weight decay 1e-4,
random 640x640 crops, training images with mean luma of at least 0.20 (5,616 of 6,471), object emphasis
beta = 4, neck features. One run takes about five minutes on a GTX 1060. The retrained Zero-DCE++
comparator is the same command with `--lam 0` and no `--det`.

Any enhancer can be evaluated with `eval_enh.py`; the `--enh` specification is `none`, `daze:<checkpoint>`,
`daze:<checkpoint>@gate=0.35`, or a comparator name (`clahe`, `lime`, `zerodce`, `zerodcepp`, `ruas`,
`sci`, `pairlie`, `retinexformer`, `enlightengan`). Enhancement is applied to the letterboxed 640-pixel
detector input, and up to 1,000 detections per image are kept.

## Citation

```
@article{sindhu2026daze,
  author  = {Sindhu, A. S. and Malapriya, S.},
  title   = {{DAZE}: Detection-Aware Zero-Reference Low-Light Enhancement for Nighttime {UAV} Object Detection},
  journal = {VFAST Transactions on Software Engineering},
  volume  = {14},
  number  = {4},
  year    = {2026}
}
```
