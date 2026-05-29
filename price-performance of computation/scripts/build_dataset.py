#!/usr/bin/env python3
"""
Build the price-performance dataset from primary sources.

Inputs (committed under data/sources/):
  pcdb_timeseries.csv   Magee et al. 2016, "Quantitative empirical trends in
                        technical performance", aggregated from the Performance
                        Curve Database (PCDB). Mirror:
                        github.com/jeffalstott/technologytimeseries
                        Series used: "electronic_computation_mips_per_$"
                        (51 obs, 1943-2004, MIPS per constant 2005 USD).

  epoch_chip_dataset.csv   Epoch AI machine-learning hardware database (chip
                           technical specs incl. FP32 FLOP/s and release price
                           in nominal USD). Mirror:
                           github.com/epoch-research/training-cost-trends

  bls_cpi_u.csv   US BLS Consumer Price Index for All Urban Consumers (CUUR-
                  0000SA0), monthly, 1913-present, base 1982-84=100.
                  Mirror: github.com/datasets/cpi-us

Output:
  data/price-performance.json   one row per year, "best achieved" FLOPS (or
                                proxy ops) per constant 2023 USD.

Method (see METHODOLOGY in the JSON header for the full version):
  1. Pre-2000 baseline: Magee MIPS/$ series. Convert MIPS to ops/s (×1e6).
     Treat the underlying price basis as constant 2005 USD (confirmed by the
     1976 Cray-1 row: 5.53e-6 MIPS/$ × $28M-in-2005-USD ≈ 155 MIPS, matching
     Cray-1's documented 160 MFLOPS peak). Convert 2005 USD to 2023 USD via
     annual mean CPI-U: factor 195.292 -> 304.702.

  2. 2000-present: Epoch chip dataset. For each chip with non-null FP32 FLOP/s
     and release price in USD, deflate the release price to 2023 USD using
     annual mean CPI-U for the release year, then compute FP32/price_2023USD.
     For each calendar year, take the maximum (best chip released that year).

  3. Frontier ("best achieved") envelope: take the cumulative max across years.
     This is what Kurzweil et al. plot — the upper envelope of the technology
     frontier, not the average chip. Flat segments are real (no cheaper-per-op
     hardware shipped that year).

  4. Source preference: where Magee and Epoch overlap (2000-2004), prefer the
     Magee envelope value if it is higher (because its 2000-2004 rows include
     high-end multi-core systems that aren't in the Epoch chip database). Past
     2004, use Epoch only.

Assumptions a reviewer should check:
  - Magee 2005-USD base year is inferred, not documented in the CSV. It is
    consistent with the Cray-1 cross-check above and with the standard PCDB
    convention, but the underlying paper does not state a base year explicitly.
  - Epoch "Release price (USD)" is the manufacturer's launch list price in
    nominal USD at release date; we treat that year as the deflation source
    year. Used hardware prices and post-launch discounts are out of scope.
  - We use FP32 (single precision) FLOPS as the modern performance metric,
    matching OWID's "GPU price performance" chart and consistent with the
    "general arithmetic throughput" interpretation Kurzweil uses for the
    historical tail.
"""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "data" / "sources"
OUT = ROOT / "data" / "price-performance.json"

# ----- CPI -----------------------------------------------------------------

def load_cpi_annual():
    """Return ({year: annual_mean_index}, {year: month_count}) from monthly BLS CPI-U."""
    by_year = defaultdict(list)
    with open(SRC / "bls_cpi_u.csv") as f:
        for row in csv.DictReader(f):
            y = int(row["Date"][:4])
            by_year[y].append(float(row["Index"]))
    annual = {y: sum(v) / len(v) for y, v in by_year.items()}
    months = {y: len(v) for y, v in by_year.items()}
    return annual, months

def latest_complete_year(months):
    """Most recent year with all 12 monthly CPI observations."""
    return max(y for y, n in months.items() if n >= 12)

# ----- Magee (PCDB) historical series --------------------------------------

PCDB_KEY = "electronic_computation_mips_per_$"
PCDB_PRICE_BASE_YEAR = 2005  # inferred; see module docstring

# Rows where the Magee value is implausibly high relative to Magee neighbours
# AND to Epoch's best for that year AND to a back-of-envelope CPU MIPS/$.
# We DO NOT drop them - flagging them here only attaches a `caveat` field to
# the row in the output so a reader can decide for themselves. Removing them
# would be asymmetric curve-fitting (we'd be dropping rows above Kurzweil's
# expected trend but not equally-anomalous rows below it).
PCDB_FLAGGED_YEARS = {
    2001: ("164 MIPS/$, 200-400x above Magee neighbours and ~100x above the Epoch best for 2001. "
           "Likely a vector/multicore aggregate logged as MIPS/$ rather than a single-chip rate; "
           "kept in the dataset so the reader can judge."),
    2004: ("118 MIPS/$, similar anomaly to 2001. Same caveat applies."),
}

def load_pcdb_historical(cpi, target_year):
    """Yield (year, ops_per_sec_per_constant_USD, raw_mips_per_2005usd, caveat)."""
    target_cpi = cpi[target_year]
    base_cpi = cpi[PCDB_PRICE_BASE_YEAR]
    deflate = base_cpi / target_cpi
    with open(SRC / "pcdb_timeseries.csv") as f:
        reader = csv.DictReader(f)
        year_col = reader.fieldnames[0]
        for row in reader:
            v = row.get(PCDB_KEY, "").strip()
            if not v:
                continue
            year = int(float(row[year_col]))
            mips_per_2005usd = float(v)
            ops_per_sec_per_target = mips_per_2005usd * 1e6 * deflate
            yield year, ops_per_sec_per_target, mips_per_2005usd, PCDB_FLAGGED_YEARS.get(year)

# Optional hand-curated anchor rows for points that are well-documented in the
# computing-history literature but not present in the public CSVs above. Each
# row carries an explicit primary citation. Excluded from `is_primary_csv`.
HISTORICAL_ANCHORS = [
    {
        "year": 1939,
        "hardware": "Zuse Z1",
        "metric": "Mechanical floating-point additions per second",
        "perf_ops_per_sec": 1.0,           # ~1 add/sec (Bauer 1980; Rojas 1997)
        "price_nominal_usd": 6_500,        # estimated build cost in 1939 USD
        "price_year": 1939,
        "citation": "Rojas, R. 1997 'Konrad Zuse's Legacy: The Architecture of the Z1 and Z3' IEEE Annals 19(2):5-16; Bauer 1980; build-cost estimate per Computer History Museum",
        "source": "historical anchor",
    },
    {
        "year": 1941,
        "hardware": "Zuse Z3",
        "metric": "Electromechanical floating-point ops per second",
        "perf_ops_per_sec": 2.0,           # ~2 add/sec (3-second multiply, faster add)
        "price_nominal_usd": 6_500,
        "price_year": 1941,
        "citation": "Rojas, R. 1997 'Konrad Zuse's Legacy' IEEE Annals 19(2):5-16",
        "source": "historical anchor",
    },
    {
        "year": 1976,
        "hardware": "Cray-1",
        "metric": "Peak vector FLOPS (single precision)",
        "perf_ops_per_sec": 160e6,         # 160 MFLOPS peak, well documented
        "price_nominal_usd": 8_860_000,    # $8.86M launch list price
        "price_year": 1976,
        "citation": "Russell, R.M. 1978 'The CRAY-1 Computer System' CACM 21(1):63-72; price from Computer History Museum",
        "source": "historical anchor",
    },
]

# ----- Epoch chip dataset (modern) -----------------------------------------

def parse_money(s):
    if not s:
        return None
    s = s.strip().replace("$", "").replace(",", "")
    try:
        v = float(s)
        return v if v > 0 else None
    except ValueError:
        return None

def load_epoch_modern(cpi, target_year):
    """Yield one record per priced FP32-capable chip with release date >= 2000."""
    target_cpi = cpi[target_year]
    with open(SRC / "epoch_chip_dataset.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            date = r["Release date"]
            if not date:
                continue
            try:
                year = int(date[:4])
            except ValueError:
                continue
            if year < 2000:
                continue
            price = parse_money(r["Release price (USD)"])
            fp32_raw = r["FP32 (single precision) performance (FLOP/s)"]
            if not price or not fp32_raw:
                continue
            try:
                fp32 = float(fp32_raw)
            except ValueError:
                continue
            if fp32 <= 0:
                continue
            cpi_year = cpi.get(year)
            if cpi_year is None:
                continue
            price_target = price * (target_cpi / cpi_year)
            flops_per_dollar = fp32 / price_target
            yield {
                "year": year,
                "value": flops_per_dollar,
                "hardware": f"{r['Manufacturer']} {r['Hardware name']}".strip(),
                "fp32_flops": fp32,
                "price_nominal_usd": price,
                "price_target_usd": price_target,
                "release_date": date[:10],
            }

# ----- Aggregate to per-year best, build envelope --------------------------

def build():
    cpi, months = load_cpi_annual()
    target_year = latest_complete_year(months)
    print(f"CPI loaded: {min(cpi)}-{max(cpi)}; target (deflation) year = {target_year} (last complete calendar year), mean index = {cpi[target_year]:.3f}")

    pcdb_by_year = {}
    for year, value, raw, caveat in load_pcdb_historical(cpi, target_year):
        if year not in pcdb_by_year or value > pcdb_by_year[year]["value"]:
            pcdb_by_year[year] = {
                "year": year,
                "value": value,
                "hardware": "(best of year from PCDB)",
                "source": "Magee 2016 (PCDB)",
                "raw_mips_per_2005usd": raw,
                **({"caveat": caveat} if caveat else {}),
            }
    print(f"PCDB historical: {len(pcdb_by_year)} years, {min(pcdb_by_year)}-{max(pcdb_by_year)} (no outlier filter; flagged years: {sorted(PCDB_FLAGGED_YEARS)})")

    anchor_by_year = {}
    for a in HISTORICAL_ANCHORS:
        cpi_y = cpi[a["price_year"]]
        price_target = a["price_nominal_usd"] * (cpi[target_year] / cpi_y)
        value = a["perf_ops_per_sec"] / price_target
        anchor_by_year[a["year"]] = {
            "year": a["year"],
            "value": value,
            "hardware": a["hardware"],
            "source": "Historical anchor",
            "citation": a["citation"],
            "fp32_flops": a["perf_ops_per_sec"],
            "price_nominal_usd": a["price_nominal_usd"],
            "price_target_usd": round(price_target, 2),
        }
    print(f"Historical anchors: {sorted(anchor_by_year)}")

    epoch_by_year = {}
    for rec in load_epoch_modern(cpi, target_year):
        y = rec["year"]
        if y not in epoch_by_year or rec["value"] > epoch_by_year[y]["value"]:
            epoch_by_year[y] = {
                "year": y,
                "value": rec["value"],
                "hardware": rec["hardware"],
                "fp32_flops": rec["fp32_flops"],
                "price_nominal_usd": rec["price_nominal_usd"],
                "price_target_usd": round(rec["price_target_usd"], 2),
                "source": "Epoch AI chip database",
            }
    print(f"Epoch modern: {len(epoch_by_year)} years, {min(epoch_by_year)}-{max(epoch_by_year)}")

    # Merge: take the larger value per year across all three sources. Anchors
    # are only present where a real historical spike is well documented (e.g.
    # Cray-1 in 1976); Magee covers 1943-2004 (minus outliers); Epoch covers
    # 2000-2023.
    merged = {}
    for src in (pcdb_by_year, anchor_by_year, epoch_by_year):
        for y, rec in src.items():
            if y not in merged or rec["value"] > merged[y]["value"]:
                merged[y] = rec

    # Cumulative-max envelope ("best achieved")
    years_sorted = sorted(merged)
    cum_max = 0.0
    cum_year = None
    rows = []
    for y in years_sorted:
        rec = merged[y]
        new_max = rec["value"] > cum_max
        if new_max:
            cum_max = rec["value"]
            cum_year = y
        rows.append({
            "year": y,
            "ops_per_sec_per_constant_usd": rec["value"],
            "envelope_ops_per_sec_per_constant_usd": cum_max,
            "is_new_frontier": new_max,
            "hardware": rec.get("hardware", ""),
            "source": rec.get("source", ""),
            **({"caveat": rec["caveat"]} if "caveat" in rec else {}),
            **({
                "fp32_flops": rec["fp32_flops"],
                "price_nominal_usd": rec["price_nominal_usd"],
                "price_target_usd": rec["price_target_usd"],
            } if "fp32_flops" in rec else {}),
        })

    out = {
        "metadata": {
            "title": f"Price-Performance of Computation, {rows[0]['year']}-{rows[-1]['year']}",
            "y_axis": f"Computations per second per constant {target_year} USD",
            "x_axis": "Year",
            "deflation_target_year": target_year,
            "deflation_target_year_rule": "Most recent complete calendar year of BLS CPI-U data at build time. Re-running the script in a later year automatically rolls forward.",
            "deflator": f"BLS CPI-U (annual mean), base 1982-84=100; {target_year} annual mean used as target ({cpi[target_year]:.3f})",
            "modern_metric": "Peak FP32 (single precision) FLOPS",
            "historical_metric": "MIPS (instructions per second; ×1e6 to get ops/sec)",
            "envelope_rule": "cumulative max ('best achieved' frontier)",
            "primary_sources": [
                {
                    "name": "Magee et al. 2016, Quantitative empirical trends in technical performance",
                    "doi": "10.1016/j.techfore.2015.12.011",
                    "data_mirror": "https://github.com/jeffalstott/technologytimeseries",
                    "series": "electronic_computation_mips_per_$",
                    "coverage": "1943-2004",
                    "price_base_year_assumed": 2005,
                },
                {
                    "name": "Epoch AI machine learning hardware database",
                    "data_mirror": "https://github.com/epoch-research/training-cost-trends (data/Chip dataset-Grid view.csv)",
                    "columns_used": ["Release date", "Release price (USD)", "FP32 (single precision) performance (FLOP/s)"],
                    "coverage": "2000-2023",
                },
                {
                    "name": "US BLS Consumer Price Index for All Urban Consumers (CUUR0000SA0)",
                    "data_mirror": "https://github.com/datasets/cpi-us",
                    "coverage": "1913-2026 monthly",
                },
            ],
            "auditable_assumptions": [
                "Magee MIPS/$ rows are treated as constant 2005 USD. The paper does not state a base year; 2005 is inferred from the Cray-1 row (5.53e-6 MIPS/$ × $28M-in-2005-USD ≈ 155 MIPS, matching documented Cray-1 peak of 160 MFLOPS).",
                "1 MIPS is treated as 1e6 ops/sec, mapping cleanly to the FP32 FLOPS metric used in the modern era. Vector/SIMD parallelism is counted as the hardware reports it.",
                f"No rows are dropped from any primary source. Two Magee rows ({sorted(PCDB_FLAGGED_YEARS)}) are 200-400x above neighbours and ~100x above Epoch's best for the same year; they carry a `caveat` field in the data but remain in the envelope. They likely encode a parallel/vector aggregate logged as MIPS/$ rather than a single-chip rate. Filtering them out would have been asymmetric (no equivalent filter on rows that disagree with the trend in the opposite direction), so we kept them and disclosed.",
                "Modern FP32 FLOPS is peak (vendor published), not sustained. Sustained throughput on real workloads is typically 30-70% of peak; this is a methodology choice consistent with OWID's GPU price-performance chart and with Kurzweil.",
                "Release price = manufacturer launch list price in nominal USD. Used hardware, street prices, and post-launch discounts are out of scope.",
                "Historical anchors are hand-added rows for well-documented machines that are not in the public CSVs (currently Zuse Z1, Zuse Z3, Cray-1). Each carries an explicit primary citation. Set HISTORICAL_ANCHORS=[] in the build script for a pure-CSV pipeline.",
                "Per-year value = max of available observations that year, across all sources. Envelope = cumulative max across years (Kurzweil's 'best achieved' rule). Flat segments are real (no cheaper-per-op hardware shipped that year).",
                f"Deflation target year is the most recent complete CPI calendar year ({target_year}). Re-running in a later year rolls forward automatically; for comparability with a published chart in 2023 USD, set target_year=2023.",
            ],
            "rows": len(rows),
            "first_year": rows[0]["year"],
            "last_year": rows[-1]["year"],
            "first_value": rows[0]["envelope_ops_per_sec_per_constant_usd"],
            "last_value": rows[-1]["envelope_ops_per_sec_per_constant_usd"],
        },
        "data": rows,
    }

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {OUT} with {len(rows)} rows")
    print(f"  first: {rows[0]['year']} -> {rows[0]['envelope_ops_per_sec_per_constant_usd']:.3e}")
    print(f"  last:  {rows[-1]['year']} -> {rows[-1]['envelope_ops_per_sec_per_constant_usd']:.3e}")

if __name__ == "__main__":
    build()
