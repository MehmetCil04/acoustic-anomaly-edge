#!/usr/bin/env bash
# Download and unpack the DCASE 2020 Task 2 development set for the given
# machine types (default: fan pump) from Zenodo, record 3678171.
# License of the data: CC BY-NC-SA 4.0. It is not stored in this repository.
#
#   scripts/download_dev_data.sh [fan] [pump]   (zips -> data/zips, wavs -> data/dev_data)
set -euo pipefail

declare -A MD5=(
  [fan]=649bdfc06263ae7a838963f43b6641e6
  [pump]=90e7091ef722b7238a7f1009365779cd
)
machines=("$@")
[ ${#machines[@]} -eq 0 ] && machines=(fan pump)

mkdir -p data/zips data/dev_data
for m in "${machines[@]}"; do
  zip="data/zips/dev_data_${m}.zip"
  if [ -z "${MD5[$m]:-}" ]; then echo "unknown machine type: $m" >&2; exit 1; fi
  if [ ! -f "$zip" ] || ! echo "${MD5[$m]}  $zip" | md5sum -c --status; then
    echo "downloading $m ..."
    curl -fL --retry 5 --retry-delay 10 -C - -o "$zip" \
      "https://zenodo.org/api/records/3678171/files/dev_data_${m}.zip/content"
  fi
  echo "${MD5[$m]}  $zip" | md5sum -c
  if [ ! -d "data/dev_data/$m/test" ]; then
    unzip -q -o "$zip" -d data/dev_data
  fi
  echo "$m: $(ls data/dev_data/$m/train | wc -l) train, $(ls data/dev_data/$m/test | wc -l) test files"
done
