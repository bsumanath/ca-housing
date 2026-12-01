# California Home Value Prediction (ZIP level)

End-to-end ML project: predict the typical home value of a California ZIP code
from demographic and economic features, using a dataset built from public sources.

**Status:** Phase 1 (data collection) complete. Next: Phase 2 (data pipeline)

## Data sources
| Source | Method | Output | Status |
|---|---|---|---|
| Wikipedia: CA cities & counties | Web scraping (requests + BeautifulSoup) | 483 cities, 58 counties | Done |
| Zillow Research home values (ZHVI) | Streaming file download (125 MB → CA subset) | 1,590 ZIPs, monthly 2000–2026 | Done |
| US Census ACS 2024 5-year | REST API with key | 1,802 ZIPs, 47 variables + 15 derived features | Done |

## Roadmap
- [x] Phase 0: Project setup
- [x] Phase 1: Data collection (Wikipedia, Zillow, Census)
- [ ] Phase 2: Data pipeline
- [ ] Phase 3: Exploratory analysis
- [ ] Phase 4: Modeling
- [ ] Phase 5: FastAPI prediction API
- [ ] Phase 6: Tests + CI
- [ ] Phase 7: Docker + Render deployment

## Run locally (Linux / WSL)
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    echo "CENSUS_API_KEY=your_key" > .env     # free key: https://api.census.gov/data/key_signup.html
    python -m src.ingest.scrape_wiki
    python -m src.ingest.zillow
    python -m src.ingest.census
    
    