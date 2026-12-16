import numpy as np
import pandas as pd

IEEE_COLUMNS = [
    "TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
    "ProductCD", "card1", "card2", "card3", "card5", "addr1",
]
CARD_COLUMNS = ["card1", "card2", "card3", "card5", "addr1"]
VALID_PRODUCT_CODES = ["C", "H", "R", "S", "W"]
FEATURE_COLUMNS = ["amount", "log_amount"]
BANNED = [
    "TransactionID", "isFraud", "is_fraud",
    "hour", "day", "D1",
    "product_cd", "ProductCD",
    "clean_id", "card_id", "ts",
    *CARD_COLUMNS,
]


def load_ieee(path):
    """Load only the IEEE-CIS columns we use from train_transaction.csv.

    Takes the path to the CSV and returns a DataFrame with IEEE_COLUMNS.
    """
    return pd.read_csv(path, usecols=IEEE_COLUMNS)


def ieee_to_neutral(df):
    """Turn raw IEEE-CIS rows into the neutral format used by all feature code.

    Returns a new DataFrame with card_id, ts, amount (dollars), product_cd,
    clean_id and is_fraud. The input is not changed.

    card_id joins CARD_COLUMNS with "_". Missing values become the text "nan":
    in pandas 3, astype(str) keeps NaN as missing, so fillna("nan") is needed.
    clean_id is True when no card column is missing (used only for evaluation,
    never as a feature).

    ts is TransactionDT unchanged: seconds from an unknown start. Only gaps between
    ts values are used, so no conversion to real time is needed (or possible).
    """
    card_str = df[CARD_COLUMNS].astype(str).fillna("nan")
    card_id = card_str[CARD_COLUMNS[0]].str.cat(card_str[CARD_COLUMNS[1:]], sep="_")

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