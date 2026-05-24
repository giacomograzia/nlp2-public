#!/bin/bash
# Usage: ./extract_tars.sh <source_dir> <output_dir>
# Extracts all .tar/.tar.gz/.tar.bz2/.tgz files from source_dir into output_dir

SOURCE_DIR="/home/scur0416/brainPredicitivitySentenceEmbeddings/data/compressed"
OUTPUT_DIR="/home/scur0416/brainPredicitivitySentenceEmbeddings/data/uncompressed"

mkdir -p "$OUTPUT_DIR"

shopt -s nullglob
files=("$SOURCE_DIR"/*.tar "$SOURCE_DIR"/*.tar.gz "$SOURCE_DIR"/*.tar.bz2 "$SOURCE_DIR"/*.tar.xz "$SOURCE_DIR"/*.tgz)

if [ ${#files[@]} -eq 0 ]; then
    echo "No tar files found in $SOURCE_DIR"
    exit 1
fi

for f in "${files[@]}"; do
    echo "Extracting: $f"
    tar -xf "$f" -C "$OUTPUT_DIR"
done

echo "Done. Extracted ${#files[@]} file(s) to $OUTPUT_DIR"