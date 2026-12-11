#!/bin/bash
for pair in ssp370:train_ssp370 hist:hist_train_1932_2014 ssp126:train_ssp126 ssp585:train_ssp585; do
  tag=${pair%%:*}; f=${pair#*:}
  [ -f /Volumes/pics/kaggle/climx/full/cache/${tag}_mm.npz ] && continue
  ~/.venvs/climx/bin/python /Volumes/pics/kaggle/climx/src/split_fetch.py $f $tag 2>&1 | grep -v -i warn
done
echo ALLDONE
