#!/bin/bash
# Prepare SMOT4SB dataset for SliceTrain when annotations are already in COCO format.
#
# Usage:
#   bash train/scripts/prepare_data_coco.sh COCO_TRAIN_JSON IMAGE_ROOT [OUTPUT_DIR]
#
# IMAGE_ROOT should contain sequence folders (0001/, 0002/, ...) with frame images.
# COCO_TRAIN_JSON should be the train.json with COCO format annotations.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

COCO_TRAIN_JSON="${1:?Usage: prepare_data_coco.sh COCO_TRAIN_JSON IMAGE_ROOT [OUTPUT_DIR]}"
IMAGE_ROOT="${2:?Usage: prepare_data_coco.sh COCO_TRAIN_JSON IMAGE_ROOT [OUTPUT_DIR]}"
OUTPUT_DIR="${3:-${PROJECT_ROOT}/data}"

echo "============================================="
echo "  SliceTrain Data Preparation (COCO input)"
echo "============================================="
echo "  Annotations: $COCO_TRAIN_JSON"
echo "  Images:      $IMAGE_ROOT"
echo "  Output:      $OUTPUT_DIR"
echo "============================================="

mkdir -p "${OUTPUT_DIR}/annotations"

# Step 1: Split train.json into train/val. The validation sequences are those of
# data/traj/split.json, the split every result in this repository is scored on,
# so a detector trained here is never validated or scored on its own training data.
SPLIT_JSON="${PROJECT_ROOT}/data/traj/split.json"
echo ""
echo "=== Step 1: Split annotations into train/val (validation: ${SPLIT_JSON}) ==="
python3 -c "
import json, sys
from pathlib import Path

with open('${COCO_TRAIN_JSON}') as f:
    coco = json.load(f)
with open('${SPLIT_JSON}') as f:
    val_names = set(json.load(f)['val_sequences'])

# sequence name of each image: from 'videos' when present, else the folder in file_name
video_names = {v['id']: v['name'] for v in coco.get('videos', [])}
def seq_name(img):
    if video_names:
        return video_names[img['video_id']]
    return img['file_name'].split('/')[0]

found = set(seq_name(img) for img in coco['images'])
missing = sorted(val_names - found)
if missing:
    sys.exit(f'validation sequences not found in ${COCO_TRAIN_JSON}: {missing}')

train_imgs = [img for img in coco['images'] if seq_name(img) not in val_names]
val_imgs = [img for img in coco['images'] if seq_name(img) in val_names]

train_img_ids = set(img['id'] for img in train_imgs)
val_img_ids = set(img['id'] for img in val_imgs)
train_anns = [a for a in coco['annotations'] if a['image_id'] in train_img_ids]
val_anns = [a for a in coco['annotations'] if a['image_id'] in val_img_ids]

train_coco = {'images': train_imgs, 'annotations': train_anns, 'categories': coco['categories']}
val_coco = {'images': val_imgs, 'annotations': val_anns, 'categories': coco['categories']}

with open('${OUTPUT_DIR}/annotations/train_full.json', 'w') as f:
    json.dump(train_coco, f)
with open('${OUTPUT_DIR}/annotations/val.json', 'w') as f:
    json.dump(val_coco, f)

print(f'Train: {len(train_imgs)} images, {len(train_anns)} annotations')
print(f'Val:   {len(val_imgs)} images, {len(val_anns)} annotations')
"

echo ""
echo "=== Step 2: Slice training images (1280x1280 patches, 1280x1080 from 1920x1080 frames, 20% overlap) ==="
python "${PROJECT_ROOT}/tools/slice_dataset.py" \
    --coco-json "${OUTPUT_DIR}/annotations/train_full.json" \
    --image-root "$IMAGE_ROOT" \
    --output-dir "${OUTPUT_DIR}/sliced_images" \
    --output-json "${OUTPUT_DIR}/annotations/train_sliced.json" \
    --patch-size 1280 \
    --overlap-ratio 0.2 \
    --save-images

echo ""
echo "=== Step 3: Symlink full-resolution images for validation ==="
if [ ! -e "${OUTPUT_DIR}/images" ]; then
    ln -s "$(realpath "$IMAGE_ROOT")" "${OUTPUT_DIR}/images"
    echo "Symlinked: ${OUTPUT_DIR}/images -> $IMAGE_ROOT"
else
    echo "images/ already exists, skipping symlink"
fi

echo ""
echo "============================================="
echo "  Done!"
echo "  Train (sliced): ${OUTPUT_DIR}/annotations/train_sliced.json"
echo "  Val (full-res):  ${OUTPUT_DIR}/annotations/val.json"
echo "============================================="
