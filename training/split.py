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


def time_folds(neutral, positions, n_folds=4):
    """Expanding-window folds over the given rows (step 3.8), oldest first.

    positions: row positions to use (train + validation; never the test rows).
    Those rows are sorted by ts (stable) and cut into n_folds + 1 equal blocks.
    Fold k trains on blocks 1..k and is checked on block k + 1, so a fold
    always learns from the past and is checked on the next period. As in
    time_split, a cut that falls inside one second moves later, so one second
    never sits on both sides. The input is not changed.

    Returns a list of n_folds (train_pos, check_pos) pairs of numpy arrays.
    """
    positions = np.asarray(positions)
    ts = neutral["ts"].to_numpy()[positions]
    order = np.argsort(ts, kind="stable")
    sorted_pos = positions[order]
    sorted_ts = ts[order]
    n = len(positions)

    cuts = []
    for k in range(1, n_folds + 1):
        cut = max(int(n * k / (n_folds + 1)), cuts[-1] if cuts else 0)
        while 0 < cut < n and sorted_ts[cut - 1] == sorted_ts[cut]:
            cut += 1
        cuts.append(cut)
    ends = [*cuts[1:], n]

    return [(sorted_pos[:cut], sorted_pos[cut:end]) for cut, end in zip(cuts, ends)]
