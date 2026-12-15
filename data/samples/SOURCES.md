# Sample data sources

The benchmark datasets are downloaded by `python -m benchmarks.fetch_data` from the
[seaborn-data](https://github.com/mwaskom/seaborn-data) repository (URLs in `config.yaml` under
`benchmark.datasets`). They are small public teaching datasets.

| File | Rows | What it is | Origin | License |
|------|------|------------|--------|---------|
| `titanic.csv` | 891 | Titanic passengers: survival, class, sex, age, fare, embarkation | seaborn-data; derived from the widely redistributed Kaggle/Encyclopedia Titanica passenger list | Not stated in the source repository. Treated as public teaching data; check before redistributing. |
| `penguins.csv` | 344 | Palmer Archipelago penguins: species, island, bill/flipper size, body mass, sex | Palmer Station LTER, via the `palmerpenguins` package (Horst, Hill & Gorman) | CC0 1.0 |
| `flights.csv` | 144 | Monthly airline passengers, 1949-1960 | Box & Jenkins, *Time Series Analysis* (classic "AirPassengers" series) | Not stated in the source repository. Classic public-domain-style series; check before redistributing. |

The files are not edited after download. `fetch_data.py` checks that each one has the expected
columns before saving it.

## Demo data

`store_sales.csv` (144 rows: 12 months × 4 regions × 3 products) is **synthetic**. It was
generated with a fixed random seed for the README screenshots, and it is not real sales data. It
has a seasonal pattern and a November spike, so trend, group-by and chart questions have
something to find. License: MIT, like the rest of the repo.
