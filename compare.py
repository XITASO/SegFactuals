"""SegFactuals and the baselines on one example, with the metrics of the paper.

python compare.py [--out results] [--methods segfactuals_prompted pgd ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from segfactuals import Inpainter, SegFactuals
from segfactuals.baselines import best_of_n, inpaint, pgd
from segfactuals.deeplab import DeepLab
from segfactuals.evaluation import LPIPS, counterfactual_iou, coverage, local_counterfactual_iou, robustness, ssim

METHODS = ["unguided", "prompt_only", "best_of_8", "prompted_best_of_8", "pgd", "segfactuals_prompt_free", "segfactuals_prompted"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    query = json.load(open("examples/queries.json"))["coco"]
    image = Image.open("examples/coco.png").convert("RGB")
    obj = np.array(Image.open("examples/coco_object.png").convert("L")) > 127
    segmenter = DeepLab().cuda().eval()          # a public segmenter, not one of the paper
    source, target = (segmenter.classes.index(query[k]) for k in ("source", "target"))
    objects, prompt, seed = range(1, len(segmenter.classes)), query["prompt"], query["seed"]

    inpainter, lpips = Inpainter(), LPIPS()
    explain = SegFactuals(inpainter, segmenter, objects)
    run = {
        "unguided": lambda: inpaint(explain, image, obj, target, "", seed),
        "prompt_only": lambda: inpaint(explain, image, obj, target, prompt, seed),
        "best_of_8": lambda: best_of_n(explain, image, obj, source, target, "", seed),
        "prompted_best_of_8": lambda: best_of_n(explain, image, obj, source, target, prompt, seed),
        "pgd": lambda: pgd(segmenter, image, obj, target, objects, seed=seed),
        "segfactuals_prompt_free": lambda: explain(image, obj, target, "", seed),
        "segfactuals_prompted": lambda: explain(image, obj, target, prompt, seed),
    }
    print(f"{'method':26}{'Cov.':>7}{'IoU_lcf':>9}{'IoU_cf':>8}{'Robust.':>9}{'SSIM':>7}{'LPIPS':>7}")
    for name in args.methods:
        result = run[name]()
        result.image.save(args.out / f"{name}.png")
        row = [100 * coverage(result.after, obj, target),
               100 * local_counterfactual_iou(result.before, result.after, obj, source, target, result.region),
               100 * counterfactual_iou(result.before, result.after, obj, source, target),
               100 * robustness(segmenter, result.image, obj, target, inpainter.pipe.vae)[0]]
        similarity = [ssim(image, result.image, result.region), lpips(image, result.image, result.region)]
        print(f"{name:26}{row[0]:7.1f}{row[1]:9.1f}{row[2]:8.1f}{row[3]:9.1f}{similarity[0]:7.2f}{similarity[1]:7.2f}", flush=True)


if __name__ == "__main__":
    main()
