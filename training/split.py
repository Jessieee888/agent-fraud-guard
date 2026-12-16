import numpy as np


def time_split(neutral, train_frac=0.7, val_frac=0.15):
    """Split rows by time into train, validation and test.

    Returns three numpy arrays of row positions (for .iloc), ordered by time.
    Rows are sorted by ts (stable) and cut at 70% and 85%. If a cut falls inside
    one second, it moves later so that second stays in the earlier part.
    The input is not changed.
    """

    ts = neutral["ts"].to_numpy()
    order = np.argsort(ts, kind="stable")
    sorted_ts = ts[order]
    n = len(ts)

    def safe_cut(cut):
        while 0 < cut < n and sorted_ts[cut - 1] == sorted_ts[cut]:
            cut += 1
        return cut

    cut1 = safe_cut(int(n * train_frac))
    cut2 = safe_cut(max(int(n * (train_frac + val_frac)), cut1))

    return order[:cut1], order[cut1:cut2], order[cut2:]
