# California Home Value Prediction (ZIP level)

End-to-end ML project: predict the typical home value of a California ZIP code
from demographic and economic features, using a dataset built from public sources.

**Status:** In progress — Phase 1 (data collection)

## Data sources
| Source | Method | Status |
|---|---|---|
| Wikipedia: CA cities & counties | Web scraping (requests + BeautifulSoup) | Done |
| Zillow Research home values | File download | Done |
| US Census ACS | REST API | Next |
|               |         |     |




## Run locally (Linux / WSL)
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m src.ingest.scrape_wiki

    