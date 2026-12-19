"""Reusable data loading, cleaning, and feature-mapping helpers for Karnataka vehicle registrations."""

from pathlib import Path
import pandas as pd


def map_vehicle_category(vehicle_class: str) -> str:
    """Group detailed vehicle classes into broader transport categories."""
    v = str(vehicle_class).lower()
    if "motor cycle" in v or "scooter" in v or "moped" in v:
        return "Two Wheeler"
    if "three wheeler" in v:
        return "Three Wheeler"
    if "car" in v or "cab" in v:
        return "Four Wheeler (Car/Cab)"
    if "bus" in v:
        return "Bus"
    if "goods" in v or "truck" in v:
        return "Goods/Truck"
    if "tractor" in v:
        return "Tractor"
    return "Others"


def map_fuel_group(fuel: str) -> str:
    """Group detailed fuel labels into standardized fuel categories."""
    f = str(fuel).lower()
    if "electric" in f:
        return "Electric"
    if "hybrid" in f:
        return "Hybrid"
    if "cng" in f or "lpg" in f:
        return "CNG/LPG"
    if "diesel" in f:
        return "Diesel"
    if "petrol" in f:
        return "Petrol"
    return "Others"


def load_raw_dataset(path: str | Path, column_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Load the raw CSV dataset and optionally apply column renaming."""
    df = pd.read_csv(path)
    if column_map:
        df = df.rename(columns=column_map)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, validate, and enrich the Karnataka vehicle registration dataset."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(subset=["registrations"])
    cleaned["registrations"] = pd.to_numeric(cleaned["registrations"], errors="coerce").fillna(0).astype(int)
    cleaned = cleaned[cleaned["registrations"] >= 0]

    cleaned["date"] = pd.to_datetime(cleaned["date"])
    cleaned["year"] = cleaned["date"].dt.year
    cleaned["month_num"] = cleaned["date"].dt.month
    cleaned["month"] = cleaned["date"].dt.month_name()
    cleaned["quarter"] = cleaned["date"].dt.quarter

    for col in ["state_name", "vehicle_class", "fuel", "norms"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["vehicle_category"] = cleaned["vehicle_class"].apply(map_vehicle_category)
    cleaned["fuel_group"] = cleaned["fuel"].apply(map_fuel_group)
    return cleaned.sort_values(["date", "vehicle_class", "fuel", "norms"]).reset_index(drop=True)


def get_full_years(df: pd.DataFrame) -> list[int]:
    """Return years that contain all 12 months of data."""
    months_per_year = df.groupby("year")["month_num"].nunique()
    return sorted(months_per_year[months_per_year == 12].index.tolist())
