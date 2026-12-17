"""Build a small BDD-format detection dataset from public COCO 2017 images.

BDD100K and KITTI need a login, so this script converts the COCO classes that
match the BDD categories used by the paper (car, truck, bus, person, bicycle ->
bike, motorcycle -> motor; COCO has no 'rider') into the layout expected by
src/retina_net/datasets/bdd/bdd_dataset_handler.py:

    <out>/images/100k/{train,val}/<name>.jpg   (resized to WIDTH x HEIGHT)
    <out>/labels/{train,val}.json               (flat list of name/category/bbox)

Usage: python3 prepare_coco_bdd.py OUT_DIR N_TRAIN N_VAL
"""
import io
import json
import os
import random
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

ANN_URL = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
IMG_URL = 'http://images.cocodataset.org/{split}2017/{name}'
COCO_TO_BDD = {'car': 'car', 'truck': 'truck', 'bus': 'bus', 'person': 'person',
               'bicycle': 'bike', 'motorcycle': 'motor'}
WIDTH = int(os.environ.get('COCO_BDD_WIDTH', '640'))
HEIGHT = int(os.environ.get('COCO_BDD_HEIGHT', '480'))
MIN_SIDE = 4.0  # drop boxes smaller than this (pixels, after resizing)


def load_annotations(out_dir, split):
    ann_zip = os.path.join(out_dir, 'annotations_trainval2017.zip')
    if not os.path.exists(ann_zip):
        print('[prep] downloading COCO 2017 annotations (241 MB)', flush=True)
        urllib.request.urlretrieve(ANN_URL, ann_zip)  # nosec B310 (fixed http URL of the official COCO mirror)
    with zipfile.ZipFile(ann_zip) as zf:
        return json.load(io.TextIOWrapper(
            zf.open('annotations/instances_{}2017.json'.format(split))))


def build_split(out_dir, coco_split, bdd_split, n_images, seed):
    coco = load_annotations(out_dir, coco_split)
    cat_names = {c['id']: c['name'] for c in coco['categories']}
    images = {im['id']: im for im in coco['images']}
    per_image = {}
    for ann in coco['annotations']:
        name = cat_names[ann['category_id']]
        if name in COCO_TO_BDD and not ann['iscrowd']:
            per_image.setdefault(ann['image_id'], []).append(ann)
    ids = sorted(per_image)
    random.Random(seed).shuffle(ids)
    ids = ids[:n_images]

    im_dir = os.path.join(out_dir, 'images', '100k', bdd_split)
    os.makedirs(im_dir, exist_ok=True)
    labels = []
    for image_id in ids:
        im = images[image_id]
        sx, sy = WIDTH / im['width'], HEIGHT / im['height']
        for ann in per_image[image_id]:
            x, y, w, h = ann['bbox']
            box = [x * sx, y * sy, (x + w) * sx, (y + h) * sy]
            if box[2] - box[0] < MIN_SIDE or box[3] - box[1] < MIN_SIDE:
                continue
            labels.append({'name': im['file_name'],
                           'category': COCO_TO_BDD[cat_names[ann['category_id']]],
                           'bbox': [round(v, 2) for v in box]})

    def fetch(image_id):
        name = images[image_id]['file_name']
        dst = os.path.join(im_dir, name)
        if os.path.exists(dst):
            return
        url = IMG_URL.format(split=coco_split, name=name)
        with urllib.request.urlopen(url, timeout=60) as resp:  # nosec B310 (fixed http URL of the official COCO mirror)
            data = resp.read()
        img = Image.open(io.BytesIO(data)).convert('RGB').resize((WIDTH, HEIGHT), Image.BILINEAR)
        img.save(dst, quality=92)

    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, _ in enumerate(pool.map(fetch, ids)):
            if (i + 1) % 1000 == 0:
                print('[prep] {} {}/{} images'.format(bdd_split, i + 1, len(ids)), flush=True)

    os.makedirs(os.path.join(out_dir, 'labels'), exist_ok=True)
    with open(os.path.join(out_dir, 'labels', bdd_split + '.json'), 'w') as f:
        json.dump(labels, f)
    print('[prep] {}: {} images, {} boxes'.format(bdd_split, len(ids), len(labels)), flush=True)


def main():
    out_dir, n_train, n_val = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(out_dir, exist_ok=True)
    build_split(out_dir, 'val', 'val', n_val, seed=0)
    if n_train > 0:
        build_split(out_dir, 'train', 'train', n_train, seed=0)


if __name__ == '__main__':
    main()
