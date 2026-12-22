#!/bin/sh
# Usage: sh examples/fetch_so101.sh NEW_FOLDER [--video]
set -eu
dest="${1:-so101}"
if [ -n "${2:-}" ] && [ "$2" != "--video" ]; then
    echo "usage: $0 NEW_FOLDER [--video]" >&2
    exit 2
fi
base=https://huggingface.co/datasets/lerobot/svla_so101_pickplace/resolve/f641879e22172be7e8161d5e6c1503c2d2feb657
mkdir "$dest"
mkdir -p "$dest/meta/episodes/chunk-000" "$dest/data/chunk-000"
for part in meta/info.json meta/tasks.parquet meta/episodes/chunk-000/file-000.parquet data/chunk-000/file-000.parquet
do
    curl --fail --location --silent --show-error --retry 2 --max-time 90 "$base/$part" -o "$dest/$part"
done
echo "Downloaded SO-101 numeric tables to $dest"
if [ "${2:-}" = "--video" ]; then
    for camera in up side; do
        part="videos/observation.images.$camera/chunk-000/file-000.mp4"
        mkdir -p "$dest/videos/observation.images.$camera/chunk-000"
        curl --fail --location --silent --show-error --retry 2 --max-time 300 "$base/$part" -o "$dest/$part"
    done
    echo "Downloaded two SO-101 video shards. Source: https://huggingface.co/datasets/lerobot/svla_so101_pickplace (Apache-2.0)"
fi
