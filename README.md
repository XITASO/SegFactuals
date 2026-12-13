<div align="center">

# SegFactuals: Formalising and Generating Counterfactual Explanations for Semantic Segmentation

Nikolai Röhrich<sup>1,2</sup>, Bastian Weißmüller<sup>1</sup>, Andreas Wiedholz<sup>1</sup>, Lei Wan<sup>1</sup>, Silvan Mertes<sup>3</sup>, Tobias Huber<sup>1,4</sup>

<sup>1</sup> XITASO GmbH &nbsp; <sup>2</sup> Zuse School of Excellence in Reliable AI &nbsp; <sup>3</sup> Technical University of Applied Sciences Augsburg &nbsp; <sup>4</sup> Technische Hochschule Ingolstadt

<img src="assets/teaser.png" alt="Teaser" width="100%">

</div>

**What would have to change for a segmenter to label *this* object differently?**
SegFactuals answer this with a frozen inpainter that repaints only the queried object, steered by the gradients of the explained segmenter. The method is model-agnostic and training-free.

This repository contains the method, the inpainting and PGD baselines, and the evaluation metrics. We will release the complete code as open source, including all baselines, the evaluation protocol and scripts.

## Setup

```bash
conda env create -f environment.yml
conda activate segfactuals
```

The inpainter is [FLUX.1 Fill [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev). Accept its licence on Hugging Face and log in once; the weights are downloaded on first use:

```bash
huggingface-cli login
```

A counterfactual needs a GPU with about 41 GB of free memory and takes about 90 s on an NVIDIA L40S.

## Demo

[`demo.ipynb`](demo.ipynb) walks through the method on one image. All outputs are stored, so it can be read without a GPU:

```bash
jupyter notebook demo.ipynb
```

So that it runs without our checkpoints, the notebook explains a public DeepLabV3, which is not a segmenter of the paper.

## Usage

```python
from segfactuals import Inpainter, SegFactuals

explain = SegFactuals(Inpainter(), segmenter, object_classes)
result = explain(image, obj, target, prompt="", seed=0)   # prompt="" is prompt-free
result.image, result.region, result.coverage
```

| Argument | Meaning |
|---|---|
| `segmenter` | any differentiable `f(image) -> logits`, see [`segmenter.py`](segfactuals/segmenter.py) |
| `object_classes` | classes whose neighbouring objects must not change |
| `image`, `obj` | PIL image and boolean mask of the queried object |
| `target` | index of the target class |

## Baselines and metrics

```bash
python compare.py                                  # all methods on the example of the demo, about 7 min
python compare.py --methods segfactuals_prompted pgd
```

```python
from segfactuals.baselines import inpaint, best_of_n, pgd
from segfactuals.evaluation import coverage, local_counterfactual_iou, counterfactual_iou, ssim, LPIPS, robustness, kdd, Bootstrap

result = pgd(segmenter, image, obj, target, object_classes)
coverage(result.after, obj, target)
```

Transfer is `coverage` on the prediction of an independent segmenter. KDD needs a set of generated and a set of real object crops, see [`kdd.py`](segfactuals/evaluation/kdd.py).

## Structure

| File | Content | Paper |
|---|---|---|
| [`explainer.py`](segfactuals/explainer.py) | the full method | Sec. 4 |
| [`geometry.py`](segfactuals/geometry.py) | convex hull, context crop, blending | Sec. 4.1, Supp. A |
| [`inpainter.py`](segfactuals/inpainter.py) | generative prior | Sec. 4.2 |
| [`guidance.py`](segfactuals/guidance.py) | clean estimate and velocity correction | Eq. 2, 6, 7 |
| [`losses.py`](segfactuals/losses.py) | validity and similarity loss | Eq. 3–5 |
| [`segmenter.py`](segfactuals/segmenter.py) | interface of the explained segmenter | Sec. 6.1 |
| [`baselines/`](segfactuals/baselines) | Unguided, Prompt-only, (Prompted) Best-of-8, PGD | Sec. 6.1, Supp. A |
| [`evaluation/metrics.py`](segfactuals/evaluation/metrics.py) | Coverage, IoU_lcf, IoU_cf, SSIM, LPIPS | Sec. 5.1–5.2, Supp. C |
| [`evaluation/robustness.py`](segfactuals/evaluation/robustness.py) | the four transformations | Supp. G |
| [`evaluation/kdd.py`](segfactuals/evaluation/kdd.py) | KDD | Sec. 5.3, Supp. C |
| [`evaluation/statistics.py`](segfactuals/evaluation/statistics.py) | direction-balanced means, paired bootstrap intervals, success curves | Supp. C, D |

The defaults are the settings of the paper. Results vary slightly across hardware and library versions.

## Examples

`examples/` contains three queries, each with an image and an object mask. The images belong to their owners and keep their licences: COCO 516143 ([source](http://farm8.staticflickr.com/7103/7209556862_8431c062d7_z.jpg), CC BY 2.0), COCO 219578 ([source](http://farm5.staticflickr.com/4094/4917146875_e48e614ff2_z.jpg), CC BY-NC-SA 2.0) and ISIC 2017 (`ISIC_0016002`).
