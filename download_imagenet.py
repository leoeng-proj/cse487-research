"""Download ImageNet-1k from Hugging Face into an ImageFolder directory.

Before running:
    pip install datasets huggingface_hub pillow tqdm
    huggingface-cli login
    # Accept dataset terms at: https://huggingface.co/datasets/ILSVRC/imagenet-1k

Run:
    python download_imagenet.py
"""

import os
from datasets import load_dataset
from tqdm import tqdm

OUT_DIR = "/data/add_disk0/leeng/imagenet/train"
DATASET = "ILSVRC/imagenet-1k"
SPLIT = "train"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ds = load_dataset(DATASET, split=SPLIT, streaming=True)

    for i, sample in enumerate(tqdm(ds, total=1281167, unit="img")):
        cls_dir = os.path.join(OUT_DIR, f"{int(sample['label']):04d}")
        os.makedirs(cls_dir, exist_ok=True)
        dst = os.path.join(cls_dir, f"{i:07d}.jpg")
        if not os.path.exists(dst):
            sample["image"].convert("RGB").save(dst, format="JPEG", quality=95)

    print(f"Done! Saved ImageNet to {OUT_DIR}")


if __name__ == "__main__":
    main()
