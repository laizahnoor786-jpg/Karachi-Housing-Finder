
"""
Karachi Housing Finder
ETL pipeline, SQLite queries, and closest-home matcher.
"""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:

    # 1. Copy the original data so raw data stays unchanged.
    clean = raw_listings_df.copy()
    report = {"raw_listings": len(clean)}

    # 2. Remove duplicate listing IDs.
    before = len(clean)
    clean = clean.drop_duplicates(
        subset=["listing_id"], keep="first"
    ).copy()
    report["duplicates_removed"] = before - len(clean)

    # 3. Normalize neighborhood names.
    clean["area_name"] = (
        clean["area_raw"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(AREA_MAP)
    )

    # Attach area IDs using the areas table.
    area_lookup = dict(
        zip(areas_df["area_name"], areas_df["area_id"])
    )
    clean["area_id"] = clean["area_name"].map(area_lookup)

    # 4. Remove zero and negative prices.
    clean["price_crore"] = pd.to_numeric(
        clean["price_crore"], errors="coerce"
    )

    before = len(clean)
    clean = clean[clean["price_crore"] > 0].copy()
    report["negative_prices_dropped"] = before - len(clean)

    # 5. Remove extreme prices using the IQR method.
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    iqr = q3 - q1
    upper_limit = q3 + 1.5 * iqr

    before = len(clean)
    clean = clean[clean["price_crore"] <= upper_limit].copy()
    report["outlier_prices_dropped"] = before - len(clean)

    # 6. Preserve missing year_built values.
    report["missing_year_built_kept"] = int(
        clean["year_built"].isna().sum()
    )

    # 7. Keep the required columns.
    columns = [
        "listing_id",
        "title",
        "area_id",
        "area_name",
        "bedrooms",
        "baths",
        "sqft",
        "price_crore",
        "year_built",
    ]

    clean = clean[columns].reset_index(drop=True)
    report["clean_listings"] = len(clean)

    # 8. Save the cleaned tables into SQLite.
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        areas_df.to_sql(
            "areas", conn, if_exists="replace", index=False
        )
        clean.to_sql(
            "listings", conn, if_exists="replace", index=False
        )

    # 9. Save the quality report beside the database.
    report_path = db_path.parent / "quality_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    return clean, report


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Return all clean listings with neighborhood and zone."""

    sql = """
        SELECT
            l.listing_id,
            l.title,
            a.area_name,
            a.zone,
            l.bedrooms,
            l.baths,
            l.sqft,
            l.price_crore,
            l.year_built
        FROM listings AS l
        INNER JOIN areas AS a
            ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def query_area_summary(
    db_path: Path,
    min_listings: int = 1
) -> pd.DataFrame:
    """Summarize listings by neighborhood using GROUP BY and HAVING."""

    sql = """
        SELECT
            a.area_name,
            a.zone,
            COUNT(l.listing_id) AS listing_count,
            ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
            ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM listings AS l
        INNER JOIN areas AS a
            ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC
    """

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            sql, conn, params=(min_listings,)
        )


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Find neighborhoods that have zero property listings."""

    sql = """
        SELECT
            a.area_id,
            a.area_name,
            a.zone
        FROM areas AS a
        LEFT JOIN listings AS l
            ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name
    """

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """Find the closest homes using min-max scaling and Euclidean distance."""

    if listings_df.empty or top_n <= 0:
        return listings_df.head(0).copy()

    # Convert bedroom, size, and price values into a NumPy matrix.
    raw_matrix = listings_df[MATCH_FEATURE_COLS].to_numpy(
        dtype=np.float64
    )

    # Find minimum and maximum values for each feature.
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)

    # Avoid division by zero when a column has the same values.
    safe_span = np.where(
        col_max - col_min == 0,
        1.0,
        col_max - col_min,
    )

    # Scale all homes between 0 and 1.
    norm_matrix = (raw_matrix - col_min) / safe_span

    # Scale the buyer's target using the SAME minimum and span.
    target_raw = np.array(
        [
            float(target_bedrooms),
            float(target_sqft),
            float(target_price_crore),
        ],
        dtype=np.float64,
    )

    target_norm = (target_raw - col_min) / safe_span

    # Calculate Euclidean distance and match percentage.
    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    match_scores = []

    for i in range(len(norm_matrix)):
        dist = float(
            np.linalg.norm(norm_matrix[i] - target_norm)
        )

        match_pct = round(
            max(0.0, 1.0 - dist / max_dist) * 100,
            1,
        )

        match_scores.append(match_pct)

    # Add scores and rank the closest homes first.
    ranked = listings_df.copy()
    ranked["match_pct"] = match_scores

    ranked = ranked.sort_values(
        by="match_pct",
        ascending=False,
    )

    return ranked.head(top_n).reset_index(drop=True)
