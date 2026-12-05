#!/bin/bash
# Table 3 (Flickr30k, adaptive attacks): scripts/table3.sh <model>   (run table2.sh first)
set -e
MODEL=${1:?model: clip_cnn, clip_vit, albef or tcl}
FLICKR_ROOT=${FLICKR_ROOT:-data}; ANN=${ANN:-data/flickr30k_test.json}; RESULTS=${RESULTS:-results}
PROTOCOL=${PROTOCOL:-paper}
ATTACKS="sep_uni co"; CKPT=""
case $MODEL in
  albef) ATTACKS="sep_uni sep_multi co"; CKPT="--checkpoint ${ALBEF_CKPT:?path of the ALBEF checkpoint}";;
  tcl)   ATTACKS="sep_uni sep_multi co"; CKPT="--checkpoint ${TCL_CKPT:?path of the TCL checkpoint}";;
esac
for A in $ATTACKS; do for D in knn lid; do
  python extract_scores.py --dataset flickr30k --model $MODEL --attack $A --adaptive $D --adaptive-protocol $PROTOCOL $CKPT \
    --data-root $FLICKR_ROOT --ann-file $ANN --output-dir $RESULTS
done; done
python evaluate.py --table 3 --results-dir $RESULTS --adaptive-protocol $PROTOCOL
