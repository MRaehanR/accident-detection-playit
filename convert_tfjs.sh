#!/usr/bin/env bash
# Simple helper to convert the saved Keras .h5 model into TensorFlow.js format
# Usage: ./convert_tfjs.sh model_kecelakaan.h5 tfjs_model_output

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <model.h5> <output_dir>"
  exit 1
fi

MODEL_H5=$1
OUT_DIR=$2

tensorflowjs_converter --input_format=keras "$MODEL_H5" "$OUT_DIR"

echo "Conversion complete. Check $OUT_DIR for model.json and weight shards."
