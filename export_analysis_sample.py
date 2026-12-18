"""Write analysis_sample.csv, the sample the Data analysis tab reads.

Run once, from the repo root, with the project's virtual environment active:

    .\\.venv\\Scripts\\python.exe export_analysis_sample.py

What it reads:

* data/processed/splits/X_train.csv, y_train.csv, X_validation.csv, y_validation.csv
* data/processed/delivery_risk_features.csv, for the purchase date of each order
* models/final_pipeline.joblib and models/model_metadata.json, to add the model's
  own score to each row

The held-out test split is never opened: this is a dashboard sample, and the test
partition stays untouched for the final evaluation.

What it writes: analysis_sample.csv next to this script, about 3000 rows of the
18 model features plus the target, the purchase date broken out so the dashboard
can filter by month, and customer_state. It prints the row count, the file size
and the late rate so the run is visible, not assumed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SPLITS_DIR = ROOT / "data" / "processed" / "splits"
FEATURES_PATH = ROOT / "data" / "processed" / "delivery_risk_features.csv"
MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
OUTPUT_PATH = ROOT / "analysis_sample.csv"

# The 18 features the saved pipeline was fitted on, in the pipeline's order.
FEATURES: tuple[str, ...] = (
    "item_count",
    "unique_products",
    "unique_sellers",
    "unique_categories",
    "total_price",
    "total_freight_value",
    "total_product_weight",
    "average_product_weight",
    "total_product_volume",
    "average_product_volume",
    "seller_states",
    "purchase_hour",
    "purchase_day_of_week",
    "purchase_month",
    "purchase_day",
    "approval_delay_minutes",
    "estimated_delivery_days",
    "customer_state",
)

# The partitions this script is allowed to read. Test is deliberately absent.
PARTITIONS: tuple[str, ...] = ("train", "validation")

LABEL_CANDIDATES: tuple[str, ...] = ("delivery_risk", "late", "is_late", "target")
LATE_WORDS: dict[str, float] = {
    "late": 1.0, "1": 1.0, "1.0": 1.0, "true": 1.0, "yes": 1.0,
    "on-time": 0.0, "on time": 0.0, "ontime": 0.0, "0": 0.0, "0.0": 0.0,
    "false": 0.0, "no": 0.0,
}

ID_COLUMN = "order_id"
DATE_COLUMN = "order_purchase_timestamp"
SAVED_INDEX_COLUMN = "Unnamed: 0"
SAMPLE_COLUMN = "late"
PROBABILITY_COLUMN = "late_probability"
# purchase_month is one of the 18 features (1-12). The year-month label the
# dashboard filters on is a separate column, so the feature keeps its meaning.
PERIOD_COLUMN = "purchase_period"

# Rounding keeps the file small without changing any chart: money to cents,
# weights and volumes to whole units, the score to four decimals.
ROUNDING: dict[str, int] = {
    "total_price": 2,
    "total_freight_value": 2,
    "total_product_weight": 2,
    "average_product_weight": 2,
    "total_product_volume": 2,
    "average_product_volume": 2,
    "approval_delay_minutes": 1,
    "estimated_delivery_days": 1,
    PROBABILITY_COLUMN: 4,
}


def say(message: str = "") -> None:
    """Print one line. Plain ASCII, so a Windows console cannot fail on it."""
    print(message)


def read_features(partition: str) -> pd.DataFrame | None:
    """Return one partition's feature frame, or None when it is not there."""
    path = SPLITS_DIR / f"X_{partition}.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    if SAVED_INDEX_COLUMN in frame.columns:
        # A frame saved with its index gets an extra unnamed column. Keep it as a
        # candidate join key: it may hold the order ids.
        frame = frame.rename(columns={SAVED_INDEX_COLUMN: "saved_index"})
        say(f"  {path.name}: kept its saved index column as a possible order id")
    return frame


def read_labels(partition: str) -> pd.Series | None:
    """Return one partition's target as 0/1, or None when it is not there."""
    path = SPLITS_DIR / f"y_{partition}.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    if SAVED_INDEX_COLUMN in frame.columns:
        frame = frame.drop(columns=[SAVED_INDEX_COLUMN])
    for candidate in LABEL_CANDIDATES:
        if candidate in frame.columns:
            column = frame[candidate]
            break
    else:
        if frame.shape[1] != 1:
            return None
        column = frame.iloc[:, 0]
    return column.astype(str).str.strip().str.lower().map(LATE_WORDS)


def load_date_lookup() -> pd.DataFrame | None:
    """Return every order with its purchase date, keyed by id and by its own values.

    The splits may or may not carry an order id. Keeping the feature values as
    well means a split without one can still be matched on the values themselves,
    which is how a frame saved without its index is dated.
    """
    if not FEATURES_PATH.is_file():
        say(f"  {FEATURES_PATH.relative_to(ROOT)} is not there, so no purchase dates")
        return None
    wanted = {ID_COLUMN, DATE_COLUMN, *FEATURES}
    try:
        table = pd.read_csv(FEATURES_PATH, usecols=lambda name: name in wanted)
    except Exception as error:  # a file that is there but unreadable
        say(f"  {FEATURES_PATH.relative_to(ROOT)} could not be read ({error})")
        return None
    if DATE_COLUMN not in table.columns:
        say(f"  {FEATURES_PATH.relative_to(ROOT)} has no {DATE_COLUMN}")
        return None
    if ID_COLUMN in table.columns:
        table[ID_COLUMN] = table[ID_COLUMN].astype(str)
    table[DATE_COLUMN] = pd.to_datetime(table[DATE_COLUMN], errors="coerce")
    return table


def attach_dates(frame: pd.DataFrame, lookup: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    """Add a purchase_date column, and say in one line how it got there."""
    if DATE_COLUMN in frame.columns:
        dates = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
        return frame.assign(purchase_date=dates.dt.normalize()), (
            "the splits already carried the purchase timestamp"
        )
    if lookup is None:
        return frame, (
            "no purchase date: data/processed/delivery_risk_features.csv is missing, "
            "so the month filter will be off"
        )

    if ID_COLUMN in lookup.columns:
        known = set(lookup[ID_COLUMN])
        for key in (ID_COLUMN, "saved_index"):
            if key not in frame.columns:
                continue
            values = frame[key].astype(str)
            matched = float(values.isin(known).mean())
            if matched < 0.9:
                continue
            dates = lookup[[ID_COLUMN, DATE_COLUMN]]
            joined = (
                frame.assign(**{ID_COLUMN: values})
                .merge(dates, on=ID_COLUMN, how="left")
                .drop(columns=[ID_COLUMN])
            )
            return joined.assign(purchase_date=joined[DATE_COLUMN].dt.normalize()), (
                f"purchase dates joined on {key} for {matched:.1%} of rows"
            )

    # No usable id: match each row on its own 18 feature values instead. Exact
    # float equality holds when both files were written from the same frame, and
    # the match rate says whether it held.
    values = lookup.drop_duplicates(subset=list(FEATURES))
    joined = frame.merge(values[list(FEATURES) + [DATE_COLUMN]], on=list(FEATURES), how="left")
    matched = float(joined[DATE_COLUMN].notna().mean())
    if matched >= 0.9:
        return joined.assign(purchase_date=joined[DATE_COLUMN].dt.normalize()), (
            f"purchase dates matched on the 18 feature values for {matched:.1%} of rows"
        )
    return frame, (
        "no purchase date: the splits carry neither an order_id nor matching feature "
        "values, so the month filter will be off"
    )


def take_sample(frame: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    """Draw about `rows` orders, spread across the months in the sample."""
    if PERIOD_COLUMN not in frame.columns:
        return frame.sample(n=min(rows, len(frame)), random_state=seed).sort_index()
    counts = frame[PERIOD_COLUMN].value_counts()
    quota = (counts / counts.sum() * rows).round().astype(int).clip(lower=1)
    parts = []
    for month, group in frame.groupby(PERIOD_COLUMN):
        wanted = min(int(quota.get(month, 1)), len(group))
        parts.append(group.sample(n=wanted, random_state=seed))
    sample = pd.concat(parts).sort_values(PERIOD_COLUMN)
    if len(sample) > rows:
        sample = sample.sample(n=rows, random_state=seed).sort_values(PERIOD_COLUMN)
    return sample


def add_scores(sample: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Add the saved model's own score to each row, and say whether it worked."""
    if not MODEL_PATH.is_file():
        return sample, (
            f"no model scores: {MODEL_PATH.relative_to(ROOT)} is missing, so the "
            f"dashboard cannot show performance by month"
        )
    try:
        import joblib

        pipeline = joblib.load(MODEL_PATH)
        order = list(FEATURES)
        if METADATA_PATH.is_file():
            import json

            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            order = list(metadata.get("features") or FEATURES)
        scores = pipeline.predict_proba(sample[order])[:, 1]
        return sample.assign(**{PROBABILITY_COLUMN: scores}), (
            f"model scores added from {MODEL_PATH.relative_to(ROOT)}"
        )
    except Exception as error:  # a model that will not load must not stop the export
        return sample, f"no model scores: the saved pipeline could not be used ({error})"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Write analysis_sample.csv for the DeliverIQ Data analysis tab."
    )
    parser.add_argument("--rows", type=int, default=3000, help="Rows to write (default 3000).")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default 42).")
    arguments = parser.parse_args()

    say("DeliverIQ: writing the analysis sample")
    say(f"Splits folder: {SPLITS_DIR}")
    if not SPLITS_DIR.is_dir():
        say("")
        say(f"There is no {SPLITS_DIR}.")
        say("Run this from the repo root, the folder that holds app.py and streamlit_app.py,")
        say("and make sure modeling-preparation.ipynb has written the splits there.")
        return 1

    frames = []
    for partition in PARTITIONS:
        features = read_features(partition)
        labels = read_labels(partition)
        if features is None or labels is None:
            say(f"  {partition}: skipped, X_{partition}.csv or y_{partition}.csv is missing")
            continue
        if len(features) != len(labels):
            say(f"  {partition}: skipped, {len(features):,} rows of features but "
                f"{len(labels):,} labels")
            continue
        missing = [name for name in FEATURES if name not in features.columns]
        if missing:
            say(f"  {partition}: skipped, missing column(s): {', '.join(missing)}")
            continue
        frame = features.copy()
        frame[SAMPLE_COLUMN] = labels
        frame = frame.dropna(subset=[SAMPLE_COLUMN])
        frames.append(frame)
        say(f"  {partition}: {len(frame):,} rows, "
            f"{frame[SAMPLE_COLUMN].mean():.2%} late")

    if not frames:
        say("")
        say("Nothing to sample from. Nothing was written.")
        say("The test split is never read by this script, so a missing test split is fine.")
        return 1

    combined = pd.concat(frames, ignore_index=True)
    say("The held-out test split was not opened.")
    say(f"Read {len(combined):,} rows from the training and validation splits.")

    lookup = load_date_lookup()
    combined, date_note = attach_dates(combined, lookup)
    say(f"Dates: {date_note}")

    if "purchase_date" in combined.columns:
        combined[PERIOD_COLUMN] = combined["purchase_date"].dt.strftime("%Y-%m")
        combined = combined.dropna(subset=[PERIOD_COLUMN])

    if combined.empty:
        say("")
        say("Nothing to sample from. Nothing was written.")
        return 1

    sample = take_sample(combined, arguments.rows, arguments.seed)
    sample, score_note = add_scores(sample)
    say(f"Scores: {score_note}")

    # The label keeps the project's own words; `late` is the same thing as 0/1 so
    # the dashboard never has to guess what a label column means.
    sample["delivery_risk"] = sample[SAMPLE_COLUMN].map({1.0: "Late", 0.0: "On-time"})

    columns = []
    for name in ("purchase_date", PERIOD_COLUMN):
        if name in sample.columns:
            columns.append(name)
    columns.extend(FEATURES)
    columns.extend(["delivery_risk", SAMPLE_COLUMN])
    if PROBABILITY_COLUMN in sample.columns:
        columns.append(PROBABILITY_COLUMN)
    sample = sample.loc[:, columns]

    for column, places in ROUNDING.items():
        if column in sample.columns:
            sample[column] = sample[column].round(places)
    if "purchase_date" in sample.columns:
        sample["purchase_date"] = sample["purchase_date"].dt.strftime("%Y-%m-%d")

    sample.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    size_bytes = OUTPUT_PATH.stat().st_size
    late_rate = float(sample[SAMPLE_COLUMN].mean())
    late_count = int(sample[SAMPLE_COLUMN].sum())
    say("")
    say(f"Wrote {OUTPUT_PATH}")
    say(f"Rows: {len(sample):,}")
    say(f"Columns: {len(sample.columns)}")
    if PERIOD_COLUMN in sample.columns:
        months = sorted(sample[PERIOD_COLUMN].unique())
        say(f"Months covered: {months[0]} to {months[-1]} ({len(months)} months)")
    say(f"Late rate: {late_rate:.1%} ({late_count:,} late of {len(sample):,})")
    say(f"File size: {size_bytes / 1024:.0f} KB ({size_bytes:,} bytes)")
    say("")
    say("Reload the dashboard, then open the Data analysis tab.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
