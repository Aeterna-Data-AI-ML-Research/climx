#!/bin/bash
# Download full-res files one at a time from Hugging Face; cache land cells (in background, overlapping next download); delete raw.
set -u
R=/Volumes/pics/kaggle/climx/full/raw; C=/Volumes/pics/kaggle/climx/full/cache
U=https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/NorESM2-MM_r1i1p1f1_with_forcing_
cache_job() {
  tag=$1; f=$2
  ~/.venvs/climx/bin/python /Volumes/pics/kaggle/climx/src/cache_one.py $R/$f.nc $C $tag 2>&1 | grep -v -i warn | tail -2
  [ -f $C/${tag}_mm.npz ] && rm -f $R/$f.nc && echo "$(date +%T) cached+deleted $tag"
}
for pair in hist:hist_train_1932_2014 ssp370:train_ssp370 ssp126:train_ssp126 ssp585:train_ssp585; do
  tag=${pair%%:*}; f=${pair#*:}
  [ -f $C/${tag}_mm.npz ] && { echo "skip $tag"; continue; }
  # keep >=20 GB free (+33 GB for the next raw file)
  while [ $(df -g /Volumes/pics | tail -1 | awk '{print $4}') -lt 55 ]; do sleep 30; done
  echo "$(date +%T) downloading $f"
  ~/.venvs/climx/bin/python /Volumes/pics/kaggle/climx/src/pdownload.py "$U$f.nc" $R/$f.nc 4 >> /Volumes/pics/kaggle/climx/full/pdl.log 2>&1
  echo "$(date +%T) downloaded $(ls -la $R/$f.nc | awk '{print $5}')"
  wait  # only one cache job at a time
  cache_job $tag $f &
done
wait
echo ALLDONE
