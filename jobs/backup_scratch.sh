#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="/scratch-shared/scur0416"
OUTPUT_DIR="/home/scur0416/brainPredicitivitySentenceEmbeddings/results"

echo "Backing up scratch data..."
echo "From: $SOURCE_DIR"
echo "To:   $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

rsync -avh --progress \
  "$SOURCE_DIR/brainPreprocessed" \
  "$SOURCE_DIR/embeddings" \
  "$OUTPUT_DIR/"

echo "Backup complete."
echo "Saved structure:"
find "$OUTPUT_DIR" -maxdepth 3 -type f | sort