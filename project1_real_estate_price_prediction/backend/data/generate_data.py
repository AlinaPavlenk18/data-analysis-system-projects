from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

# City reference table: state, lat/lon, base $/sqft, income level, climate
CITIES = {
    "New York":      dict(state="NY", lat=40.7128, lon=-74.0060, base_psf=420, income=95000, warm=False),
    "Los Angeles":    dict(state="CA", lat=34.0522, lon=-118.2437, base_psf=380, income=82000, warm=True),
    "San Francisco":  dict(state="CA", lat=37.7749, lon=-122.4194, base_psf=650, income=130000, warm=True),
    "Chicago":        dict(state="IL", lat=41.8781, lon=-87.6298, base_psf=200, income=71000, warm=False),
    "Houston":        dict(state="TX", lat=29.7604, lon=-95.3698, base_psf=140, income=65000, warm=True),
    "Phoenix":        dict(state="AZ", lat=33.4484, lon=-112.0740, base_psf=190, income=68000, warm=True),
    "Philadelphia":   dict(state="PA", lat=39.9526, lon=-75.1652, base_psf=175, income=66000, warm=False),
    "San Antonio":    dict(state="TX", lat=29.4241, lon=-98.4936, base_psf=130, income=60000, warm=True),
    "San Diego":      dict(state="CA", lat=32.7157, lon=-117.1611, base_psf=470, income=88000, warm=True),
    "Dallas":         dict(state="TX", lat=32.7767, lon=-96.7970, base_psf=175, income=70000, warm=True),
    "Austin":         dict(state="TX", lat=30.2672, lon=-97.7431, base_psf=260, income=80000, warm=True),
    "Seattle":        dict(state="WA", lat=47.6062, lon=-122.3321, base_psf=390, income=95000, warm=False),
    "Denver":         dict(state="CO", lat=39.7392, lon=-104.9903, base_psf=280, income=78000, warm=False),
    "Boston":         dict(state="MA", lat=42.3601, lon=-71.0589, base_psf=430, income=92000, warm=False),
    "Miami":          dict(state="FL", lat=25.7617, lon=-80.1918, base_psf=310, income=63000, warm=True),
    "Atlanta":        dict(state="GA", lat=33.7490, lon=-84.3880, base_psf=175, income=68000, warm=True),
    "Nashville":      dict(state="TN", lat=36.1627, lon=-86.7816, base_psf=210, income=69000, warm=True),
    "Columbus":       dict(state="OH", lat=39.9612, lon=-82.9988, base_psf=140, income=62000, warm=False),
    "Charlotte":      dict(state="NC", lat=35.2271, lon=-80.8431, base_psf=165, income=67000, warm=True),
    "Detroit":        dict(state="MI", lat=42.3314, lon=-83.0458, base_psf=95, income=52000, warm=False),
}

PROPERTY_TYPES = ["single_family", "condo", "townhouse", "multi_family", "duplex"]
PROPERTY_TYPE_MULT = {"single_family": 1.00, "condo": 0.82, "townhouse": 0.90, "multi_family": 1.05, "duplex": 0.95}

CONDITIONS = ["poor", "fair", "good", "very_good", "excellent"]
CONDITION_MULT = {"poor": 0.72, "fair": 0.85, "good": 1.00, "very_good": 1.12, "excellent": 1.28}

KITCHEN_QUALITY = ["basic", "updated", "luxury"]
KITCHEN_MULT = {"basic": 0.97, "updated": 1.05, "luxury": 1.18}

HEATING_TYPES = ["gas", "electric", "oil", "none"]
COOLING_TYPES = ["central", "window", "none"]
ROOF_TYPES = ["asphalt_shingle", "metal", "tile", "slate", "flat"]
EXTERIOR_MATERIALS = ["brick", "vinyl_siding", "wood", "stucco", "fiber_cement"]
FLOORING_TYPES = ["hardwood", "carpet", "tile", "laminate", "concrete"]
ZONING_TYPES = ["residential_low", "residential_high", "mixed_use"]
SCHOOL_DISTRICT_RATING = ["A", "B", "C", "D", "F"]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = _rng(seed)
    city_names = list(CITIES.keys())
    city_choice = rng.choice(city_names, size=n)

    city_df = pd.DataFrame(
        [CITIES[c] for c in city_choice],
        columns=["state", "lat", "lon", "base_psf", "income", "warm"],
    )

    df = pd.DataFrame({"city": city_choice})
    df["state"] = city_df["state"].values
    df["latitude"] = city_df["lat"].values + rng.normal(0, 0.05, n)
    df["longitude"] = city_df["lon"].values + rng.normal(0, 0.05, n)

    df["living_area_sqft"] = np.clip(rng.gamma(shape=6.0, scale=280, size=n), 400, 8000).round(0)
    df["lot_size_sqft"] = np.clip(df["living_area_sqft"] * rng.uniform(1.2, 4.5, n) + rng.normal(0, 800, n), 800, 60000).round(0)
    df["bedrooms"] = np.clip(rng.poisson(3, n), 1, 8)
    df["bathrooms"] = np.clip((df["bedrooms"] * rng.uniform(0.5, 0.9, n) + rng.normal(0, 0.5, n)).round(0), 1, 7)
    df["stories"] = rng.choice([1, 1, 2, 2, 2, 3], size=n)
    df["total_rooms"] = np.clip(df["bedrooms"] + df["bathrooms"].astype(int) + rng.integers(1, 4, n), 3, 20)
    df["property_age_years"] = np.clip(rng.exponential(22, n), 0, 130).round(0)
    df["years_since_renovation"] = np.clip(
        np.where(rng.random(n) < 0.55, df["property_age_years"], rng.exponential(8, n)), 0, 130
    ).round(0)
    df["garage_spaces"] = rng.choice([0, 1, 2, 2, 3], size=n)
    df["lot_frontage_ft"] = np.clip(rng.normal(65, 20, n), 15, 250).round(0)
    df["basement_sqft"] = np.where(
        rng.random(n) < 0.45, np.clip(df["living_area_sqft"] * rng.uniform(0.2, 0.6, n), 0, 3000), 0
    ).round(0)
    df["porch_deck_sqft"] = np.clip(rng.exponential(60, n), 0, 900).round(0)
    df["hoa_fee_monthly"] = np.where(
        rng.random(n) < 0.35, np.clip(rng.gamma(2.0, 90, n), 20, 1200), 0
    ).round(0)
    df["days_on_market"] = np.clip(rng.exponential(35, n), 1, 400).round(0)
    df["num_photos"] = rng.integers(3, 45, n)  # noise feature, no real price effect

    df["property_type"] = rng.choice(PROPERTY_TYPES, size=n, p=[0.55, 0.18, 0.12, 0.08, 0.07])
    df["condition"] = rng.choice(CONDITIONS, size=n, p=[0.06, 0.18, 0.4, 0.24, 0.12])
    df["kitchen_quality"] = rng.choice(KITCHEN_QUALITY, size=n, p=[0.45, 0.4, 0.15])
    df["heating_type"] = rng.choice(HEATING_TYPES, size=n, p=[0.55, 0.3, 0.1, 0.05])
    df["cooling_type"] = rng.choice(COOLING_TYPES, size=n, p=[0.6, 0.3, 0.1])
    df["roof_type"] = rng.choice(ROOF_TYPES, size=n, p=[0.5, 0.15, 0.15, 0.1, 0.1])
    df["exterior_material"] = rng.choice(EXTERIOR_MATERIALS, size=n)
    df["flooring_type"] = rng.choice(FLOORING_TYPES, size=n)
    df["zoning_type"] = rng.choice(ZONING_TYPES, size=n, p=[0.6, 0.25, 0.15])
    df["school_district_rating"] = rng.choice(SCHOOL_DISTRICT_RATING, size=n, p=[0.15, 0.3, 0.3, 0.17, 0.08])

    df["has_garage"] = (df["garage_spaces"] > 0).astype(int)
    df["has_pool"] = rng.binomial(1, np.where(city_df["warm"], 0.28, 0.06))
    df["has_basement"] = (df["basement_sqft"] > 0).astype(int)
    df["has_garden"] = rng.binomial(1, 0.4, n)
    df["has_fireplace"] = rng.binomial(1, 0.35, n)
    df["has_view"] = rng.binomial(1, 0.12, n)
    df["solar_panels"] = rng.binomial(1, 0.08, n)

    df["neighborhood_quality_score"] = np.clip(rng.normal(6.2, 1.6, n), 1, 10).round(1)
    df["school_quality_score"] = np.clip(rng.normal(6.0, 1.8, n), 1, 10).round(1)
    df["safety_score"] = np.clip(rng.normal(6.5, 1.7, n), 1, 10).round(1)
    df["walkability_score"] = np.clip(rng.normal(5.5, 2.2, n), 0, 10).round(1)
    df["crime_rate_per_1000"] = np.clip(rng.exponential(12, n) - df["safety_score"] * 0.6, 0.5, 90).round(2)
    df["distance_to_city_center_miles"] = np.clip(rng.exponential(8, n), 0.2, 60).round(2)
    df["distance_to_school_miles"] = np.clip(rng.exponential(1.5, n), 0.1, 15).round(2)
    df["distance_to_highway_miles"] = np.clip(rng.exponential(2.0, n), 0.05, 20).round(2)
    df["population_density_per_sqmi"] = np.clip(rng.gamma(2.0, 2200, n), 200, 45000).round(0)
    df["energy_efficiency_rating"] = np.clip(rng.normal(6.0, 1.8, n), 1, 10).round(1)

    df["median_household_income"] = np.clip(city_df["income"].values + rng.normal(0, 9000, n), 25000, 260000).round(0)
    df["unemployment_rate_pct"] = np.clip(rng.normal(4.2, 1.1, n), 1.5, 12).round(2)
    df["mortgage_rate_pct"] = np.clip(rng.normal(6.5, 0.7, n), 3.5, 9.5).round(2)
    df["inflation_rate_pct"] = np.clip(rng.normal(3.0, 0.8, n), 0.5, 7).round(2)
    df["property_tax_rate_pct"] = np.clip(rng.normal(1.2, 0.4, n), 0.2, 3.0).round(2)

    # Price generation: nonlinear, with interactions, city effects, noise
    base_psf = city_df["base_psf"].values
    area_effect = base_psf * np.power(df["living_area_sqft"].values, 0.92) / (df["living_area_sqft"].values.mean() ** -0.08)

    type_mult = df["property_type"].map(PROPERTY_TYPE_MULT).values
    cond_mult = df["condition"].map(CONDITION_MULT).values
    kitchen_mult = df["kitchen_quality"].map(KITCHEN_MULT).values

    # bedroom x bathroom interaction (diminishing returns)
    bed_bath_interaction = 1 + 0.015 * np.log1p(df["bedrooms"].values * df["bathrooms"].values)

    # age penalty with saturation, offset by recent renovation
    age_penalty = np.exp(-df["property_age_years"].values / 90.0)
    reno_boost = 1 + 0.10 * np.exp(-df["years_since_renovation"].values / 15.0)

    # pool has a bigger effect in warm cities (interaction with climate)
    pool_effect = 1 + df["has_pool"].values * np.where(city_df["warm"].values, 0.05, 0.015)

    # neighborhood/school/safety composite (nonlinear, diminishing returns)
    quality_composite = (
        0.4 * df["neighborhood_quality_score"].values
        + 0.35 * df["school_quality_score"].values
        + 0.25 * df["safety_score"].values
    )
    quality_mult = 1 + 0.04 * np.log1p(quality_composite)

    # distance to center: closer is pricier, nonlinear decay
    location_mult = 1 + 0.18 * np.exp(-df["distance_to_city_center_miles"].values / 10.0)

    # lot size marginal contribution (sublinear)
    lot_effect = 8 * np.power(df["lot_size_sqft"].values, 0.35)

    # macro effect: higher mortgage rate softens prices slightly, income raises them
    macro_mult = (
        1
        - 0.01 * (df["mortgage_rate_pct"].values - 6.5)
        + 0.06 * np.log1p(df["median_household_income"].values / 70000.0)
    )

    other_amenities = (
        1
        + 0.015 * df["has_basement"].values
        + 0.012 * df["has_garden"].values
        + 0.015 * df["has_fireplace"].values
        + 0.035 * df["has_view"].values
        + 0.01 * df["solar_panels"].values
        + 0.008 * df["garage_spaces"].values
    )

    price = (
        (area_effect + lot_effect)
        * type_mult
        * cond_mult
        * kitchen_mult
        * bed_bath_interaction
        * age_penalty
        * reno_boost
        * pool_effect
        * quality_mult
        * location_mult
        * macro_mult
        * other_amenities
    )

    # multiplicative log-normal noise (realistic heteroscedastic-ish noise)
    noise = rng.normal(0, 0.09, n)
    price = price * np.exp(noise)

    # small fraction of outlier listings (distressed sales / luxury outliers)
    outlier_mask = rng.random(n) < 0.015
    price = np.where(outlier_mask & (rng.random(n) < 0.5), price * rng.uniform(0.4, 0.6, n), price)
    price = np.where(outlier_mask & (rng.random(n) >= 0.5), price * rng.uniform(1.8, 2.6, n), price)

    df["price"] = np.clip(price, 25000, 8_000_000).round(0)

    # Inject realistic missingness (MCAR-ish) into a handful of columns,
    # so the EDA / preprocessing pipeline has real work to do.
    for col, frac in [
        ("hoa_fee_monthly", 0.03),
        ("years_since_renovation", 0.05),
        ("walkability_score", 0.04),
        ("basement_sqft", 0.02),
        ("energy_efficiency_rating", 0.06),
        ("lot_frontage_ft", 0.03),
    ]:
        mask = rng.random(n) < frac
        df.loc[mask, col] = np.nan

    df.insert(0, "property_id", [f"PROP-{i:06d}" for i in range(1, n + 1)])

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic real-estate dataset")
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "properties.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate(args.n, args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Generated {len(df):,} rows x {df.shape[1]} columns -> {args.out}")
    print(f"Price range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}, median ${df['price'].median():,.0f}")


if __name__ == "__main__":
    main()
