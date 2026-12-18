import numpy as np
import pandas as pd

IEEE_COLUMNS = [
    "TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
    "ProductCD", "card1", "card2", "card3", "card5", "addr1",
    "card4", "card6", "P_emaildomain",
]
CARD_COLUMNS = ["card1", "card2", "card3", "card5", "addr1"]
ID_MODES = ["basic", "d1"]
VALID_PRODUCT_CODES = ["C", "H", "R", "S", "W"]
WINDOWS = {"count_1h": 3600, "count_24h": 86400}
VELOCITY_COLUMNS = [
    "count_1h", "count_24h", "secs_since_prev",
    "mean_prev_amount", "amount_ratio", "is_new_card",
]
NUMERIC_FEATURES = ["amount", "log_amount", *VELOCITY_COLUMNS]
# Added 2026-12-18 after a fixed-rule check (docs/decisions.md). Neutral names;
# IEEE-CIS card4 -> card_network, card6 -> card_type, P_emaildomain -> email_domain.
CATEGORY_COLUMNS = ["card_network", "card_type", "email_domain"]
FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORY_COLUMNS]
MISSING = "missing"
OTHER = "other"
RARE_EMAIL_MIN = 500   # email domains seen fewer times than this in train -> "other"
BANNED = [
    "TransactionID", "isFraud", "is_fraud",
    "hour", "day", "D1",
    "product_cd", "ProductCD",
    "clean_id", "card_id", "ts",
    "card4", "card6", "P_emaildomain",   # raw names: only the neutral names are features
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
    card_network, card_type, email_domain, clean_id and is_fraud. The input is
    not changed. card_network, card_type and email_domain are the raw text
    (missing stays missing); category_features encodes them.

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
        "card_network": df["card4"],
        "card_type": df["card6"],
        "email_domain": df["P_emaildomain"],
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


def _history(neutral, max_window):
    """Shared sorted-history index used by the velocity functions.

    Every row gets key = card position * span + time; span is larger than the
    whole time range plus max_window, so keys of different cards never overlap
    and a window reaching back before a card's first row stays in that card's
    range. Returns arrays for searchsorted-based counting (see velocity_features).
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
    span = (ts.max() - t0 if len(ts) else 0) + max_window + 1
    key = card * span + (ts - t0)

    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    # running total of amounts in sorted order, with a leading 0
    cum_amount = np.concatenate([[0.0], np.cumsum(amount[order])])

    first_of_card = np.searchsorted(sorted_key, card * span, side="left")
    before_now = np.searchsorted(sorted_key, key, side="left")
    return {
        "ts": ts, "amount": amount, "key": key, "sorted_key": sorted_key,
        "sorted_ts": ts[order], "cum_amount": cum_amount,
        "first_of_card": first_of_card, "before_now": before_now,
        "n_before": before_now - first_of_card,
    }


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
    h = _history(neutral, max(WINDOWS.values()))
    ts, amount, key = h["ts"], h["amount"], h["key"]
    sorted_key, sorted_ts, cum_amount = h["sorted_key"], h["sorted_ts"], h["cum_amount"]
    first_of_card, before_now, n_before = h["first_of_card"], h["before_now"], h["n_before"]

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


# Candidate aggregates for the 2026-12-18 quick check (docs/decisions.md). Not in
# FEATURE_COLUMNS unless the check adopts them.
EXTRA_VELOCITY_COLUMNS = ["count_7d", "sum_amount_1h", "sum_amount_24h", "secs_since_prev2"]
WEEK = 7 * 86400


def extra_velocity_features(neutral):
    """Extra card-history aggregates, same history rule as velocity_features.

    History = same card_id, ts strictly earlier; windows count earlier rows with
    now - window <= ts < now. count_7d: rows in the last 7 days. sum_amount_1h,
    sum_amount_24h: money spent in the last hour / 24 hours (0 if none).
    secs_since_prev2: seconds since the second-to-last earlier row (empty with
    fewer than 2 earlier rows). Labels are never read; the input is not changed.
    """
    h = _history(neutral, WEEK)
    key, sorted_key, sorted_ts = h["key"], h["sorted_key"], h["sorted_ts"]
    cum_amount, before_now, n_before = h["cum_amount"], h["before_now"], h["n_before"]

    def window_start(window):
        return np.searchsorted(sorted_key, key - window, side="left")

    start_7d, start_1h, start_24h = window_start(WEEK), window_start(3600), window_start(86400)
    prev2_ts = sorted_ts[np.maximum(before_now - 2, 0)]
    out = {
        "count_7d": before_now - start_7d,
        "sum_amount_1h": cum_amount[before_now] - cum_amount[start_1h],
        "sum_amount_24h": cum_amount[before_now] - cum_amount[start_24h],
        "secs_since_prev2": np.where(n_before >= 2, h["ts"] - prev2_ts, np.nan),
    }
    return pd.DataFrame(out, index=neutral.index)[EXTRA_VELOCITY_COLUMNS]


def _clean_text(values):
    """Missing -> "missing"; everything else as text."""
    return values.astype(object).where(values.notna(), MISSING).astype(str)


def fit_categories(train_neutral):
    """Learn the known values of each category column from TRAIN rows only.

    Returns {column: sorted list of values}, plain lists of text so they can be
    saved as JSON next to the model. Email domains seen fewer than
    RARE_EMAIL_MIN times in train are grouped as "other". "missing" counts as a
    value. Never fit this on validation or test rows.
    """
    categories = {}
    for col in CATEGORY_COLUMNS:
        values = _clean_text(train_neutral[col])
        if col == "email_domain":
            counts = values.value_counts()
            common = counts[counts >= RARE_EMAIL_MIN].index
            values = values.where(values.isin(common) | (values == MISSING), OTHER)
        categories[col] = sorted(values.unique().tolist())
    return categories


def category_features(neutral, categories):
    """Category columns as pandas categories with the train-learned values.

    Missing -> "missing". Email domains not in the learned list -> "other"
    (rare in train, or never seen). A card network or type never seen in train
    becomes an empty value, which LightGBM treats as unknown.
    """
    if set(categories) != set(CATEGORY_COLUMNS):
        raise ValueError(f"categories must have exactly {CATEGORY_COLUMNS}")
    out = {}
    for col in CATEGORY_COLUMNS:
        values = _clean_text(neutral[col])
        known = categories[col]
        if col == "email_domain":
            values = values.where(values.isin(known) | (values == MISSING), OTHER)
        values = values.where(values.isin(known))   # not learned from train -> empty
        out[col] = pd.Categorical(values, categories=known)
    return pd.DataFrame(out, index=neutral.index)


def build_features(neutral, categories):
    """All model features for the neutral table, columns in FEATURE_COLUMNS order.

    categories comes from fit_categories on train rows (training) or from the
    saved artifact (API). This is the one entry point training, the API and the
    agent should call.
    """
    feats = pd.concat([basic_features(neutral), velocity_features(neutral),
                       category_features(neutral, categories)], axis=1)
    return feats[FEATURE_COLUMNS]
