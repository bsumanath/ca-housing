from pathlib import Path             # file paths that work on any OS

import requests                      # downloads files
import pandas as pd                 # dataframes and CSV reading/writing


ZHVI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zhvi/"
    "Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
)                                           # link address on Zillow site
RAW_DIR = Path("data/raw")
FULL_FILE = RAW_DIR / "zillow_zhvi_zip_all.csv"     # whole US, as downloaded
CA_FILE = RAW_DIR / "zillow_zhvi_zip_ca.csv"        # California state only
HEADERS = {"User-Agent": "ca-housing-ml/0.1 (portfolio project)"}
CHUNK_SIZE = 1024 * 1024                            # 1 MB


def download_file(url: str, destination: Path) -> None:
    """Download a large file in chunks, showing progress, without loading it all into memory."""
    temp_path = destination.with_suffix(".part")

    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("Content-Length", 0))
        downloaded = 0

        with open(temp_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                file.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    percent = downloaded / total_bytes * 100
                    print(f"\r  {downloaded / 1e6:6.1f} MB of {total_bytes / 1e6:.1f} MB ({percent:5.1f}%)", end="")
    print()

    temp_path.rename(destination)

def filter_california(full_path: Path) -> pd.DataFrame:
    """Read the national file and keep only California ZIP codes."""
    df = pd.read_csv(full_path, dtype={"RegionName": str})
    ca = df[df["State"] == "CA"].copy()
    ca = ca.rename(columns={
        "RegionName": "zip",
        "CountyName": "county_name",
        "City": "city",
        "Metro": "metro",
    })
    ca["zip"] = ca["zip"].str.zfill(5)
    return ca

def validate(ca: pd.DataFrame) -> None:
    """Stop if the California data looks wrong."""
    assert len(ca) > 1000, f"Expected well over 1,000 CA ZIP codes, got {len(ca)}"
    assert ca["zip"].str.fullmatch(r"9\d{4}").all(), "Every CA ZIP should be 5 digits starting with 9"
    assert not ca["zip"].duplicated().any(), "Duplicate ZIP codes found"
    print("All checks passed.")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if FULL_FILE.exists():
        print(f"Already downloaded: {FULL_FILE} (delete it to download again)")
    else:
        print("Downloading Zillow home values (about 125 MB)...")
        download_file(ZHVI_URL, FULL_FILE)

    ca = filter_california(FULL_FILE)
    validate(ca)
    ca.to_csv(CA_FILE, index=False)

    month_columns = [c for c in ca.columns if c[:2] in ("19", "20")]
    latest = month_columns[-1]
    print(f"Saved {len(ca)} California ZIP codes to {CA_FILE}")
    print(f"Months of history: {len(month_columns)} ({month_columns[0]} to {latest})")
    print(ca[["zip", "city", "county_name", "metro", latest]].head().to_string())
    print(f"\nMissing values in latest month: {ca[latest].isna().sum()}")

    