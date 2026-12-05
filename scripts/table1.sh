#!/bin/bash
# Table 1 (CIFAR10): scripts/table1.sh <model>   with model in clip_cnn clip_vit albef tcl
set -e
MODEL=${1:?model: clip_cnn, clip_vit, albef or tcl}
CIFAR_ROOT=${CIFAR_ROOT:-data}; RESULTS=${RESULTS:-results}
ATTACKS="sep_uni co"; CKPT=""
case $MODEL in
  albef) ATTACKS="sep_uni sep_multi co"; CKPT="--checkpoint ${ALBEF_CKPT:?path of the ALBEF checkpoint}";;
  tcl)   ATTACKS="sep_uni sep_multi co"; CKPT="--checkpoint ${TCL_CKPT:?path of the TCL checkpoint}";;
esac
for A in $ATTACKS; do
  python extract_scores.py --dataset cifar10 --model $MODEL --attack $A $CKPT --data-root $CIFAR_ROOT --download --output-dir $RESULTS
done
python evaluate.py --table 1 --results-dir $RESULTS
