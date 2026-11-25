import re                            # regular expressions: find text patterns
import time                          # pause between requests
from pathlib import Path             # file paths that work on any OS
import pandas as pd                  # tables of data (DataFrames)


import requests                      # sends web requests (downloads pages)
from bs4 import BeautifulSoup        # turns HTML text into a searchable tree

# Settings in CAPITALS = constants that don't change while the program runs
CITIES_URL = "https://en.wikipedia.org/wiki/List_of_cities_and_towns_in_California"
COUNTIES_URL = "https://en.wikipedia.org/wiki/List_of_counties_in_California"
RAW_DIR = Path("data/raw")
HEADERS = {"User-Agent": "ca-housing/0.1 (portfolio project)"}  # says who is asking


def fetch_html(url: str) -> str:
    """Download a web page and return its HTML as text."""
    response = requests.get(url, headers=HEADERS, timeout=30)  # give up after 30 s
    response.raise_for_status()      # stop with an error if status is 4xx/5xx
    return response.text             # the page's HTML as a string


def find_table(soup: BeautifulSoup, must_have: list[str]):
    """Return the first wikitable whose header row contains every word in must_have."""
    for table in soup.select("table.wikitable"):
        header_row = table.find("tr")
        header_text = header_row.get_text(" ", strip=True).lower()
        if all(word.lower() in header_text for word in must_have):
            return table
    raise ValueError(f"No table found with headers {must_have}")


def clean_text(cell) -> str:
    """Visible text of a cell, without footnotes like [1] and without extra spaces."""
    text = cell.get_text(" ", strip=True)
    text = re.sub(r"\[[^\]]*\]", "", text)   # remove [1], [a], [note 3] ...
    return re.sub(r"\s+", " ", text).strip()  # collapse repeated spaces


def to_number(text: str):
    """'38,046' -> 38046.0   '52.87 sq mi (136.9 km2)' -> 52.87   '' -> None"""
    text = text.replace("\u2212", "-")        # Wikipedia's minus sign -> normal minus
    match = re.search(r"-?[\d,]*\.?\d+", text)
    if match is None:
        return None
    return float(match.group().replace(",", ""))


def column_positions(table) -> dict:
    """Map each header label (lowercase) to its column number, e.g. {'county': 2}."""
    header_cells = table.find("tr").find_all(["th", "td"])
    return {clean_text(cell).lower(): i for i, cell in enumerate(header_cells)}


def find_column(positions: dict, starts_with: str) -> int:
    """Column number of the header that starts with the given text."""
    for label, i in positions.items():
        if label.startswith(starts_with):
            return i
    raise KeyError(f"No column starting with '{starts_with}'. Columns: {list(positions)}")


def parse_cities(table) -> pd.DataFrame:
    """Turn the cities table into a clean DataFrame, one row per city."""
    positions = column_positions(table)
    i_name = find_column(positions, "name")
    i_type = find_column(positions, "type")
    i_county = find_column(positions, "county")
    i_pop2020 = find_column(positions, "population (2020)")
    i_pop2010 = find_column(positions, "population (2010)")
    i_area = find_column(positions, "land area")
    i_incorporated = find_column(positions, "incorporated")

    records = []
    for row in table.find_all("tr")[1:]:          # [1:] skips the header row
        cells = row.find_all(["th", "td"])
        if len(cells) < len(positions):           # skip incomplete rows
            continue

        raw_name = clean_text(cells[i_name])
        records.append({
            "city": raw_name.replace("†", "").replace("‡", "").strip(),
            "is_county_seat": "†" in raw_name or "‡" in raw_name,
            "type": clean_text(cells[i_type]),
            "county": clean_text(cells[i_county]),
            "population_2020": to_number(clean_text(cells[i_pop2020])),
            "population_2010": to_number(clean_text(cells[i_pop2010])),
            "land_area_sq_mi": to_number(clean_text(cells[i_area])),
            "incorporated": clean_text(cells[i_incorporated]),
        })

    df = pd.DataFrame(records)
    df["incorporated_year"] = pd.to_datetime(df["incorporated"], errors="coerce").dt.year
    df = df.drop(columns=["incorporated"])

    df["pop_density_per_sq_mi"] = (df["population_2020"] / df["land_area_sq_mi"]).round(1)
    df["pop_growth_2010_2020_pct"] = ((df["population_2020"] / df["population_2010"] - 1) * 100).round(2)
    #df["incorporated_year"] = df["incorporated"].dt.year
    return df


def normalize_county(name: str) -> str:
    """'Alameda County' -> 'Alameda'   'City and County of San Francisco' -> 'San Francisco'"""
    name = re.sub(r"^City and County of\s+", "", name)
    name = re.sub(r"\s+County$", "", name)
    return name.strip()


def parse_counties(table) -> pd.DataFrame:
    """Turn the counties table into a clean DataFrame, one row per county."""
    positions = column_positions(table)
    i_name = find_column(positions, "county")
    i_fips = find_column(positions, "fips")
    i_seat = find_column(positions, "county seat")
    i_pop = find_column(positions, "population")
    i_area = find_column(positions, "area")

    records = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all(["th", "td"])
        if len(cells) < len(positions):
            continue
        records.append({
            "county": normalize_county(clean_text(cells[i_name])),
            "county_fips": "06" + clean_text(cells[i_fips]),   # 06 = California's state code
            "county_seat": clean_text(cells[i_seat]),
            "county_population": to_number(clean_text(cells[i_pop])),
            "county_area_sq_mi": to_number(clean_text(cells[i_area])),
        })

    df = pd.DataFrame(records)
    df["county_pop_density_per_sq_mi"] = (df["county_population"] / df["county_area_sq_mi"]).round(1)
    return df


def validate(cities: pd.DataFrame, counties: pd.DataFrame) -> None:
    """Stop the program if the scraped data looks wrong."""
    assert len(counties) == 58, f"California has 58 counties, got {len(counties)}"
    assert len(cities) > 450, f"Expected about 480 cities, got {len(cities)}"
    assert not cities["city"].duplicated().any(), "Duplicate city names found"
    assert cities.notna().all().all(), "Missing values in cities"

    unmatched = set(cities["county"]) - set(counties["county"])
    assert not unmatched, f"Cities whose county is not in the county table: {unmatched}"
    print("All checks passed.")





if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading cities page...")
    cities_soup = BeautifulSoup(fetch_html(CITIES_URL), "html.parser")
    time.sleep(1)                                  # be polite: pause between requests
    print("Downloading counties page...")
    counties_soup = BeautifulSoup(fetch_html(COUNTIES_URL), "html.parser")

    cities = parse_cities(find_table(cities_soup, ["Name", "Type", "County", "Population"]))
    counties = parse_counties(find_table(counties_soup, ["County", "FIPS", "County seat"]))

    validate(cities, counties)

    cities.to_csv(RAW_DIR / "wiki_cities.csv", index=False)
    counties.to_csv(RAW_DIR / "wiki_counties.csv", index=False)
    print(f"Saved {len(cities)} cities and {len(counties)} counties to {RAW_DIR}/")
    print(counties.head().to_string())

    



