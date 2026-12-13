"""Overview figure of one counterfactual."""
import matplotlib.pyplot as plt
import numpy as np

from .geometry import context_crop


def show(image, obj, result, source, target, names=("source", "target")):
    """Original with D (dashed), counterfactual, and both predictions (blue: source class, violet: target class)."""
    def colour(prediction):
        out = np.full((*prediction.shape, 3), 225, dtype=np.uint8)
        out[prediction == source], out[prediction == target] = (31, 111, 235), (109, 40, 217)
        return out

    x0, y0, x1, y1 = context_crop(obj)
    panels = [(np.asarray(image), "Original"), (np.asarray(result.image), "SegFactuals"),
              (colour(result.before), f"Prediction: {names[0]}"),
              (colour(result.after), f"Prediction: {names[1]} ({100 * result.coverage:.0f}% of the object)")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 9 * (y1 - y0) / (x1 - x0) + 0.5), layout="constrained")
    for ax, (panel, title) in zip(axes.flat, panels):
        ax.imshow(panel[y0:y1, x0:x1])
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    axes[0, 0].contour(result.region[y0:y1, x0:x1], levels=[0.5], colors="white", linestyles="dashed", linewidths=1)
    return fig
