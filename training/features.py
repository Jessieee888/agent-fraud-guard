import numpy as np
import pandas as pd

IEEE_COLUMNS = [
    "TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
    "ProductCD", "card1", "card2", "card3", "card5", "addr1",
]
CARD_COLUMNS = ["card1", "card2", "card3", "card5", "addr1"]
ID_MODES = ["basic", "d1"]
VALID_PRODUCT_CODES = ["C", "H", "R", "S", "W"]
WINDOWS = {"count_1h": 3600, "count_24h": 86400}
VELOCITY_COLUMNS = [
    "count_1h", "count_24h", "secs_since_prev",
    "mean_prev_amount", "amount_ratio", "is_new_card",
]
FEATURE_COLUMNS = ["amount", "log_amount", *VELOCITY_COLUMNS]
BANNED = [
    "TransactionID", "isFraud", "is_fraud",
    "hour", "day", "D1",
    "product_cd", "ProductCD",
    "clean_id", "card_id", "ts",
    *CARD_COLUMNS,
]


def load_ieee(path, with_d1=False):
    """Load only the IEEE-CIS columns we use from train_transaction.csv.

    Takes the path to the CSV and returns a DataFrame with IEEE_COLUMNS.
    with_d1=True also loads D1, needed only for id_mode="d1" in ieee_to_neutral.
    """
    columns = IEEE_COLUMNS + (["D1"] if with_d1 else [])
    return pd.read_csv(path, usecols=columns)


def start_day_text(df):
    """Start day of each card as text, for the "d1" card ID.

    start day = day of the transaction (TransactionDT // 86400) - D1.
    D1 is thought to be "days since the card was first used" (community guess,
    not documented), so all rows of one real card should share a start day.
    Missing D1 gives "nan". Whole numbers are written without ".0".
    """
    d1 = df["D1"].to_numpy(dtype="float64")
    known = ~np.isnan(d1)
    if not np.all(d1[known] == np.floor(d1[known])):
        raise ValueError("D1 must be whole days")
    start = df["TransactionDT"].to_numpy(dtype="int64") // 86400 - d1
    text = np.full(len(df), "nan", dtype=object)
    text[known] = start[known].astype("int64").astype(str)
    return pd.Series(text, index=df.index)


def ieee_to_neutral(df, id_mode="basic"):
    """Turn raw IEEE-CIS rows into the neutral format used by all feature code.

    Returns a new DataFrame with card_id, ts, amount (dollars), product_cd,
    clean_id and is_fraud. The input is not changed.

    card_id joins CARD_COLUMNS with "_". Missing values become the text "nan":
    in pandas 3, astype(str) keeps NaN as missing, so fillna("nan") is needed.
    clean_id is True when no card column is missing (used only for evaluation,
    never as a feature).

    id_mode="basic" (default): card_id as above.
    id_mode="d1": card_id + "_" + start day (see start_day_text). Needs the D1
    column (load_ieee(path, with_d1=True)). D1 goes only into the ID, never into
    the features (it is in BANNED). clean_id still looks only at CARD_COLUMNS.

    ts is TransactionDT unchanged: seconds from an unknown start. Only gaps between
    ts values are used, so no conversion to real time is needed (or possible).
    """
    if id_mode not in ID_MODES:
        raise ValueError(f"unknown id_mode {id_mode!r}, expected one of {ID_MODES}")
    if id_mode == "d1" and "D1" not in df.columns:
        raise ValueError('id_mode="d1" needs the D1 column: load_ieee(path, with_d1=True)')

    card_str = df[CARD_COLUMNS].astype(str).fillna("nan")
    card_id = card_str[CARD_COLUMNS[0]].str.cat(card_str[CARD_COLUMNS[1:]], sep="_")
    if id_mode == "d1":
        card_id = card_id + "_" + start_day_text(df)

    neutral = pd.DataFrame({
        "card_id": card_id,
        "ts": df["TransactionDT"],
        "amount": df["TransactionAmt"],
        "product_cd": df["ProductCD"],
        "clean_id": df[CARD_COLUMNS].notna().all(axis=1),
        "is_fraud": df["isFraud"],
    })

    bad = set(neutral["product_cd"]) - set(VALID_PRODUCT_CODES)
    if bad:
        raise ValueError(
            f"unknown product_cd {sorted(bad)}, expected one of {VALID_PRODUCT_CODES}"
        )

    return neutral


def basic_features(neutral):
    """Basic features from the neutral table: amount and log amount.

    Returns a new DataFrame with the columns amount and log_amount,
    in the same row order as the input. The input is not changed.

    log_amount uses log1p (log of 1 + amount), so an amount of 0 gives 0
    instead of an error, and large amounts are pulled closer together.
    """
    return pd.DataFrame({
        "amount": neutral["amount"],
        "log_amount": np.log1p(neutral["amount"]),
    })


def velocity_features(neutral):
    """Card-history features from the neutral table (uses card_id, ts, amount).

    Returns a new DataFrame with VELOCITY_COLUMNS, one row per input row, same
    index and order as the input. The input is not changed and labels are never
    read.

    History of a row = rows of the same card_id with ts strictly earlier.
    Rows in the same second are not history for each other (their order is
    unknown). Window counts include earlier rows with now - window <= ts < now.
    A first-seen card gets counts 0, is_new_card 1, and empty (NaN)
    secs_since_prev, mean_prev_amount and amount_ratio.

    The same function serves training, the API and the agent: the agent passes
    "buyer history + current checkout" and reads the last row.

    How it works (fast, no loop over rows): every row gets one sortable number,
    key = card position * SPAN + time. SPAN is larger than the whole time range
    plus the longest window, so keys of different cards never overlap and a
    window that reaches back before a card's first row still stays inside that
    card's range. After sorting the keys once, np.searchsorted answers "how
    many rows of this card come before time x" for all rows at once.
    """
    if neutral["card_id"].isna().any():
        raise ValueError("card_id must not be missing")
    ts = neutral["ts"].to_numpy(dtype="float64")
    if np.isnan(ts).any() or not np.all(ts == np.floor(ts)):
        raise ValueError("ts must be whole seconds with no missing values")
    ts = ts.astype("int64")
    amount = neutral["amount"].to_numpy(dtype="float64")

    card, _ = pd.factorize(neutral["card_id"])
    card = card.astype("int64")

    t0 = ts.min() if len(ts) else 0
    span = (ts.max() - t0 if len(ts) else 0) + max(WINDOWS.values()) + 1
    key = card * span + (ts - t0)

    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    sorted_ts = ts[order]
    # running total of amounts in sorted order, with a leading 0
    cum_amount = np.concatenate([[0.0], np.cumsum(amount[order])])

    first_of_card = np.searchsorted(sorted_key, card * span, side="left")
    before_now = np.searchsorted(sorted_key, key, side="left")
    n_before = before_now - first_of_card

    out = {}
    for name, window in WINDOWS.items():
        window_start = np.searchsorted(sorted_key, key - window, side="left")
        out[name] = before_now - window_start

    has_history = n_before > 0
    prev_ts = sorted_ts[np.maximum(before_now - 1, 0)]
    out["secs_since_prev"] = np.where(has_history, ts - prev_ts, np.nan)

    sum_before = cum_amount[before_now] - cum_amount[first_of_card]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_prev = np.where(has_history, sum_before / n_before, np.nan)
        out["mean_prev_amount"] = mean_prev
        out["amount_ratio"] = np.where(mean_prev > 0, amount / mean_prev, np.nan)

    out["is_new_card"] = (~has_history).astype("int64")

    return pd.DataFrame(out, index=neutral.index)[VELOCITY_COLUMNS]


def build_features(neutral):
    """All model features for the neutral table, columns in FEATURE_COLUMNS order.

    This is the one entry point training, the API and the agent should call.
    """
    feats = pd.concat([basic_features(neutral), velocity_features(neutral)], axis=1)
    return feats[FEATURE_COLUMNS]
