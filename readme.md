# Futures News Feature Pipeline

A research-oriented Python project for building structured futures-market datasets from public market data and financial news.

This repository currently focuses on:

- downloading and cleaning Chinese futures continuous-contract data;
- collecting CCTV news related to commodities;
- filtering news with domain keywords;
- extracting structured event features with a local LLM server;
- aggregating article-level labels into daily features for downstream modeling.

---

## Project Motivation

Commodity futures prices are often driven by a combination of supply-demand dynamics, macro policy, weather shocks, logistics constraints, and sentiment changes in the media.  
This project aims to turn unstructured market news into machine-readable features that can later be used for:

- forecasting futures returns;
- studying news-to-price transmission;
- building event-driven trading signals;
- preparing training data for Transformer-based models.

The current codebase is designed as a data engineering and feature construction pipeline, with a strong emphasis on reproducibility and extensibility.

---

## Repository Structure

```text
.
├── requirements.txt
├── test_env.py
└── scripts/
    ├── build_news_features.py
    ├── build_news_features.sh
    └── download_futures_data.py
```

---

## Main Components

### 1. Futures Data Downloader

`download_futures_data.py` downloads Chinese continuous futures daily data from Sina via AkShare, normalizes column names and types, filters by date range, and saves:

- raw data
- cleaned data
- metadata file

It currently supports commodity continuous contracts such as soybean meal (`M0`) and can be extended to other symbols.

### 2. News Feature Builder

`build_news_features.py` builds a two-stage news processing pipeline:

1. **News collection**  
   Fetch CCTV news using AkShare.

2. **Stage-1 filtering**  
   Apply domain keyword scoring to keep commodity-relevant articles.

3. **LLM-based structured extraction**  
   Call a local `llama-server` endpoint to extract fields such as:

   - relevance  
   - sentiment score / label  
   - topic classification  
   - risk level  
   - impact direction  
   - impact horizon  
   - commodity tags  
   - short summary  

4. **Daily aggregation**  
   Aggregate article-level results into daily features for modeling.

---

## Planned Transformer Training Data

> This section is intentionally reserved for future work.

The next stage of this project will be to convert the cleaned article-level and daily-level outputs into training data for Transformer-based models.

Planned directions include:

- text-tokenized datasets  
- supervised classification labels  
- sequence modeling for market prediction  
- multi-task learning over sentiment, relevance, and price impact  
- time-aligned news-price pair construction  

---

## Features

- Commodity-specific keyword filtering  
- Structured news labeling  
- Local LLM inference support  
- Cache-based repeated inference avoidance  
- Daily feature aggregation  
- CSV and JSON output support  
- Modular script-based workflow  

---

## Environment Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

If you are using a local LLM server, make sure the server is running before executing the news feature script.

---

## Usage

### 1. Download futures data

```bash
python scripts/download_futures_data.py --symbol M0 --start 20100101 --end 20500101
```

Example with keyword mapping:

```bash
python scripts/download_futures_data.py --keyword 豆粕 --start 20100101 --end 20500101
```

### 2. Build news features

```bash
python scripts/build_news_features.py \
  --start 20240420 \
  --end 20240424 \
  --server-url http://127.0.0.1:8080 \
  --server-model-name qwen15.gguf
```

---

## Output Files

### Futures Data

- data/raw/*_daily_raw.csv  
- data/clean/*_daily_clean.csv  
- data/clean/*_daily_meta.json  

### News Feature Pipeline

- data/raw/news_cctv_all_raw.csv  
- data/raw/news_cctv_stage1_candidates.csv  
- data/clean/news/news_cctv_llm_articles.csv  
- data/clean/news/news_cctv_llm_daily.csv  
- data/clean/news/news_cctv_llm_meta.json  
- data/cache/news_cctv_llm_cache.jsonl  

---

## Reproducibility

```bash
python test_env.py
```

---

## Roadmap

- expand coverage to more futures varieties  
- add price-response labeling  
- build dataset specification  
- add Transformer training scripts  
- improve experiment tracking  

---

## License

Add a license file before public release.

---

## Contact

Author: ElizaLu  
