"""Editable region, context crop and blending (Sec. 4.1, Supp. A)."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

# (height, width) of the generator resolutions, all about one megapixel.
BUCKETS = [(1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216),
           (1344, 768), (768, 1344), (1536, 640), (640, 1536)]


def editable_region(obj, prediction, object_classes):
    """Convex hull D of the object O, without the other objects that the segmenter sees inside it."""
    ys, xs = np.nonzero(obj)
    points = np.stack([xs, ys], axis=1)
    canvas = Image.new("L", obj.shape[::-1])
    ImageDraw.Draw(canvas).polygon([tuple(map(int, points[i])) for i in ConvexHull(points).vertices], fill=255)
    source_class = np.bincount(prediction[obj]).argmax()
    other_objects = np.isin(prediction, list(object_classes)) & (prediction != source_class)
    return ((np.asarray(canvas) > 0) & ~other_objects) | obj


def context_crop(obj, min_margin=160, margin=0.6):
    """Box (x0, y0, x1, y1) around the object with context on every side, clipped to the image."""
    ys, xs = np.nonzero(obj)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    m = max(min_margin, int(margin * max(x1 - x0, y1 - y0)))
    height, width = obj.shape
    return int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(width, x1 + m)), int(min(height, y1 + m))


def select_bucket(height, width):
    """Generator resolution with the closest aspect ratio."""
    return min(BUCKETS, key=lambda b: abs(b[0] / b[1] - height / width))


def feather(region, radius):
    """Blending weights: 0 outside the region, rising to 1 over `radius` pixels inside it."""
    return np.clip(distance_transform_edt(region) / radius, 0, 1).astype(np.float32)
