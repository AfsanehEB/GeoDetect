#!/bin/bash
# Table 2 (Flickr30k): scripts/table2.sh <model>
set -e
MODEL=${1:?model: clip_cnn, clip_vit, albef or tcl}
FLICKR_ROOT=${FLICKR_ROOT:-data}; ANN=${ANN:-data/flickr30k_test.json}; RESULTS=${RESULTS:-results}
ATTACKS="sep_uni co"; CKPT=""
case $MODEL in
  albef) ATTACKS="sep_uni sep_multi co"; CKPT="--checkpoint ${ALBEF_CKPT:?path of the ALBEF checkpoint}";;
  tcl)   ATTACKS="sep_uni sep_multi co"; CKPT="--checkpoint ${TCL_CKPT:?path of the TCL checkpoint}";;
esac
for A in $ATTACKS; do
  python extract_scores.py --dataset flickr30k --model $MODEL --attack $A $CKPT --data-root $FLICKR_ROOT --ann-file $ANN --output-dir $RESULTS
done
python evaluate.py --table 2 --results-dir $RESULTS
