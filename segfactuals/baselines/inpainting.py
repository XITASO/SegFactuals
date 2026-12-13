"""Inpainting without guidance: Unguided, Prompt-only and (Prompted) Best-of-8."""
import copy

SEED_STEP = 104_729


def inpaint(explain, image, obj, target, prompt="", seed=0):
    """Unguided (prompt="") or Prompt-only: SegFactuals with correction strength and similarity weight zero."""
    unguided = copy.copy(explain)
    unguided.eta = unguided.sim_weight = 0
    return unguided(image, obj, target, prompt=prompt, seed=seed)


def best_of_n(explain, image, obj, source, target, prompt="", seed=0, n=8):
    """Best-of-8 (prompt="") or Prompted Best-of-8: highest coverage, then highest strict IoU on D, then earliest."""
    results = [inpaint(explain, image, obj, target, prompt, seed + i * SEED_STEP) for i in range(n)]
    return max(results, key=lambda r: (r.coverage, strict_iou(r, obj, source, target)))


def strict_iou(result, obj, source, target):
    """As IoU_lcf, but also counting target pixels that were there before."""
    wanted, predicted = obj & (result.before == source), result.region & (result.after == target)
    return (wanted & predicted).sum() / max(1, (wanted | predicted).sum())
