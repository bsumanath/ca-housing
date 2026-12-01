import os
import os                            # read environment variables (the API key)
from pathlib import Path             # file paths that work on any OS

import numpy as np                   # numeric helpers (NaN = "missing")
import pandas as pd                  # tables of data
import requests                      # sends the API request
from dotenv import load_dotenv       # loads .env into the environment

ACS_YEAR = 2024                                      # ACS 5-year estimates, 2020-2024
API_URL = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
RAW_DIR = Path("data/raw")
OUT_FILE = RAW_DIR / "census_acs_zcta_ca.csv"

#ZCTA = ZIP Code Tabulation Area, a geographic unit used by the Census Bureau 
# to approximate the delivery area for a U.S. Postal Service ZIP code. 
# ZCTAs are generalized area representations of U.S. Postal Service (USPS) ZIP Code service areas.
# They are created by aggregating Census blocks whose addresses use a given ZIP code.

VARIABLES = {
    # 1. Population and households
    "B01003_001E": "population",
    "B01002_001E": "median_age",
    "B09001_001E": "pop_under_18",
    "B11001_001E": "households",
    "B25010_001E": "avg_household_size",
    # 2. Income and poverty
    "B19013_001E": "median_hh_income",
    "B19301_001E": "per_capita_income",
    "B19001_001E": "hh_income_total",
    "B19001_016E": "hh_income_150k_200k",
    "B19001_017E": "hh_income_200k_plus",
    "B17001_001E": "poverty_universe",
    "B17001_002E": "below_poverty",
    # 3. Education (adults 25+)
    "B15003_001E": "edu_total",
    "B15003_022E": "edu_bachelors",
    "B15003_023E": "edu_masters",
    "B15003_024E": "edu_professional",
    "B15003_025E": "edu_doctorate",
    # 4. Employment
    "B23025_003E": "labor_force",
    "B23025_005E": "unemployed",
    # 5. Commute
    "B08301_001E": "workers_total",
    "B08301_010E": "workers_transit",
    "B08301_021E": "workers_from_home",
    "B08303_001E": "commuters_total",
    "B08303_012E": "commute_60_89",
    "B08303_013E": "commute_90_plus",
    # 6. Housing stock
    "B25001_001E": "housing_units",
    "B25002_001E": "occupancy_total",
    "B25002_003E": "vacant_units",
    "B25004_006E": "vacant_seasonal",
    "B25035_001E": "median_year_built",
    "B25034_001E": "year_built_total",
    "B25034_002E": "built_2020_plus",
    "B25034_003E": "built_2010_2019",
    "B25018_001E": "median_rooms",
    "B25024_001E": "structure_total",
    "B25024_002E": "single_detached",
    "B25024_007E": "units_10_19",
    "B25024_008E": "units_20_49",
    "B25024_009E": "units_50_plus",
    "B25041_001E": "bedrooms_total",
    "B25041_005E": "bedrooms_3",
    "B25041_006E": "bedrooms_4_plus",
    # 7. Ownership and rent
    "B25003_001E": "occupied_units",
    "B25003_002E": "owner_occupied",
    "B25064_001E": "median_rent",
    "B25071_001E": "rent_burden_pct",
    "B25039_001E": "median_year_moved_in",
}


# fetch_acs() returns a list of lists, where each inner list is a row of data from the Census API.
def fetch_acs(api_key: str) -> list[list[str]]:
    """Ask the Census API for all 47 variables for every ZCTA in the US."""
    params = {
        "get": "NAME," + ",".join(VARIABLES.keys()),
        "for": "zip code tabulation area:*",
        "key": api_key,
    }
    response = requests.get(API_URL, params=params, timeout=120)
    response.raise_for_status()
    return response.json()



# to_dataframe() converts the raw data from the Census API into a pandas DataFrame.
def to_dataframe(rows: list[list[str]]) -> pd.DataFrame:
    """First row = headers, the rest = data. Rename, filter to CA, convert to numbers."""
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df = df.rename(columns={"zip code tabulation area": "zip", **VARIABLES})
    df = df.drop(columns=["NAME"])

    # California ZIP codes run from 90000 to 96199. 
    #Trivia: CA highest ZIP code is 96162. But  96163 to 96199,) are held in reserve by the USPS for future post offices.
    df = df[df["zip"].between("90000", "96199")].copy()

    # Every value arrives as text; convert to numbers
    value_columns = list(VARIABLES.values())
    df[value_columns] = df[value_columns].apply(pd.to_numeric, errors="coerce")

    # The Census uses large negative numbers (e.g. -666666666) to mean "not available"
    df[value_columns] = df[value_columns].mask(df[value_columns] < 0, np.nan)
    return df.reset_index(drop=True)


# pct() calculates a percentage, with a special case for when the denominator is zero.
def pct(part: pd.Series, whole: pd.Series) -> pd.Series:
    """part / whole * 100, with 'missing' instead of a crash when whole is 0."""
    return (part / whole.replace(0, np.nan) * 100).round(2)


# add_features() adds new columns to the DataFrame that are derived from the raw Census variables.
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df["pct_children"] = pct(df["pop_under_18"], df["population"])
    df["pct_high_income"] = pct(df["hh_income_150k_200k"] + df["hh_income_200k_plus"], df["hh_income_total"])
    df["poverty_rate"] = pct(df["below_poverty"], df["poverty_universe"])
    df["pct_bachelors_plus"] = pct(
        df["edu_bachelors"] + df["edu_masters"] + df["edu_professional"] + df["edu_doctorate"],
        df["edu_total"],
    )
    df["unemployment_rate"] = pct(df["unemployed"], df["labor_force"])
    df["pct_transit"] = pct(df["workers_transit"], df["workers_total"])
    df["pct_work_from_home"] = pct(df["workers_from_home"], df["workers_total"])
    df["pct_long_commute"] = pct(df["commute_60_89"] + df["commute_90_plus"], df["commuters_total"])
    df["vacancy_rate"] = pct(df["vacant_units"], df["occupancy_total"])
    df["pct_vacation_homes"] = pct(df["vacant_seasonal"], df["housing_units"])
    df["pct_built_since_2010"] = pct(df["built_2020_plus"] + df["built_2010_2019"], df["year_built_total"])
    df["pct_detached"] = pct(df["single_detached"], df["structure_total"])
    df["pct_large_apartments"] = pct(
        df["units_10_19"] + df["units_20_49"] + df["units_50_plus"], df["structure_total"]
    )
    df["pct_3plus_bedrooms"] = pct(df["bedrooms_3"] + df["bedrooms_4_plus"], df["bedrooms_total"])
    df["pct_owner_occupied"] = pct(df["owner_occupied"], df["occupied_units"])
    return df


# validate() checks that the DataFrame meets expectations for California ZCTAs.
def validate(df: pd.DataFrame) -> None:
    assert len(df) > 1500, f"Expected ~1,700 California ZCTAs, got {len(df)}"
    assert df["zip"].str.fullmatch(r"9\d{4}").all(), "Every CA ZIP should be 5 digits starting with 9"
    assert not df["zip"].duplicated().any(), "Duplicate ZIP codes found"
    assert df["population"].notna().all(), "Population should never be missing"
    income = df["median_hh_income"].dropna()
    assert income.between(2_499, 250_001).all(), "Median income outside the Census's reported range"
    print("All checks passed.")


# Main program: load the API key, fetch the data, process it, and save it to a CSV file.

if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("CENSUS_API_KEY")
    if not api_key:
        raise SystemExit("CENSUS_API_KEY not found. Add it to your .env file.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Requesting {len(VARIABLES)} variables for all ZCTAs ({ACS_YEAR} ACS 5-year)...")
    rows = fetch_acs(api_key)
    print(f"Received {len(rows) - 1:,} ZCTAs for the whole US")

    df = to_dataframe(rows)
    df = add_features(df)
    validate(df)
    df.to_csv(OUT_FILE, index=False)

    print(f"Saved {len(df):,} California ZCTAs and {df.shape[1]} columns to {OUT_FILE}")
    print("\nMissing values in key features:")
    key = ["median_hh_income", "median_rent", "median_year_built", "pct_bachelors_plus", "pct_owner_occupied"]
    print(df[key].isna().sum().to_string())
    print()
    print(df[["zip", "population", "median_hh_income", "pct_bachelors_plus", "median_rent"]].head().to_string())

    