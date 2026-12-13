"""Direction-balanced means and paired bootstrap intervals (Supp. C)."""
import numpy as np


class Bootstrap:
    """Bootstrap over objects, stratified by direction. All statistics of one instance share the resamples (paired).

    directions: {object: direction}
    """

    def __init__(self, directions, resamples=10_000, seed=0):
        rng = np.random.default_rng(seed)
        self.objects = {d: sorted(o for o, v in directions.items() if v == d) for d in sorted(set(directions.values()))}
        self.index = {d: rng.integers(0, len(o), (resamples, len(o))) for d, o in self.objects.items()}

    def mean(self, scores):
        """Mean over directions of the mean within each direction, with its 95% interval. scores: {object: value}"""
        values = {d: np.array([scores[o] for o in objects], dtype=float) for d, objects in self.objects.items()}
        samples = np.mean([values[d][self.index[d]].mean(1) for d in values], axis=0)
        return float(np.mean([v.mean() for v in values.values()])), tuple(np.quantile(samples, [0.025, 0.975]).tolist())

    def difference(self, scores, other):
        """Paired difference of two methods, with its 95% interval."""
        return self.mean({o: scores[o] - other[o] for objects in self.objects.values() for o in objects})


def success_curve(scores, directions, thresholds=np.linspace(0, 1, 101)):
    """Fraction of queries with a score of at least each threshold, averaged over directions."""
    groups = [np.array([scores[o] for o in scores if directions[o] == d]) for d in sorted(set(directions.values()))]
    return np.array([np.mean([(g >= t).mean() for g in groups]) for t in thresholds])
