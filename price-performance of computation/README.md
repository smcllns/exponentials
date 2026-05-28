# Price-performance of computation, 1939–2023

Best achieved arithmetic throughput per constant US dollar, on a log scale.

## Run it

Open [`index.html`](./index.html) in a browser. The chart reads
[`data/price-performance.json`](./data/price-performance.json) via fetch, so
serve the folder over `http://` (e.g. `python3 -m http.server`) rather than
opening as `file://`.

## Rebuild the dataset

```sh
python3 scripts/build_dataset.py
```

The script reads only the CSVs under `data/sources/` — no network access
required. It auto-picks the most recent complete BLS CPI-U calendar year as
the deflation target, so re-running it next year automatically rolls forward.

## Primary sources

- **Magee et al. 2016**, *Quantitative empirical trends in technical performance*, via [`jeffalstott/technologytimeseries`](https://github.com/jeffalstott/technologytimeseries) — MIPS/$ historical baseline, 1943–2004.
- **Epoch AI machine learning hardware database**, via [`epoch-research/training-cost-trends`](https://github.com/epoch-research/training-cost-trends) — FP32 FLOPS / release price, 2000–2023.
- **BLS CPI-U** (CUUR0000SA0), via [`datasets/cpi-us`](https://github.com/datasets/cpi-us) — monthly, 1913–present, used to deflate all values to constant dollars.

Three hand-curated historical anchors (Zuse Z1 1939, Zuse Z3 1941, Cray-1 1976)
fill points that are well documented in the computing-history literature but
absent from the public CSVs. Each carries an explicit primary citation in the
build script.

## Method

1. Convert Magee MIPS/$ → ops/sec/$, treating its dollar basis as constant
   2005 USD. Base year is inferred and independently cross-checked: the
   1976 Magee row implies a Cray-1-equivalent of ~155 MIPS at ~$28M-in-2005-
   USD, matching the documented Cray-1 peak of 160 MFLOPS.
2. Deflate Epoch nominal release prices to the target year USD using annual
   mean CPI-U at the release year.
3. Per year, take the best across all sources; the envelope is the cumulative
   max ("best achieved" frontier). Flat segments are real — they mean no
   cheaper-per-op hardware shipped that year.

No rows are dropped from any primary source. Two Magee rows (2001, 2004) are
200–400× above neighbours; they carry a `caveat` field in the data but remain
in the envelope. Filtering them would have been asymmetric curve-fitting (no
equivalent filter on rows that disagree with the trend in the other direction).

Full auditable assumptions are in
[`data/price-performance.json`](./data/price-performance.json) under
`metadata.auditable_assumptions`.

## Layout

```
.
├── README.md                       this file
├── index.html                      static chart (Chart.js, single file)
├── data/
│   ├── price-performance.json      build output: per-year rows + metadata
│   └── sources/                    raw primary CSVs (committed for reproducibility)
│       ├── bls_cpi_u.csv
│       ├── epoch_chip_dataset.csv
│       ├── epoch_hardware_prices.csv
│       ├── pcdb_metadata.csv
│       └── pcdb_timeseries.csv
└── scripts/
    └── build_dataset.py            pipeline: sources → price-performance.json
```
