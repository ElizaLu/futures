# scripts/download_futures_data.py
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import akshare as ak


LOGGER = logging.getLogger("download_futures_data")

# 常用国内期货主力连续合约别名
# 你现在先做豆粕主力，默认就是 M0
ALIAS_TO_SYMBOL = {
    "豆粕": "M0",
    "豆粕连续": "M0",
    "m0": "M0",
    "M0": "M0",
    "soybean meal": "M0",
    "soybean_meal": "M0",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def normalize_symbol_text(text: str) -> str:
    return text.strip().lower().replace(" ", "").replace("_", "")


def resolve_symbol(symbol: str = "", keyword: str = "") -> str:
    """
    先用别名直接映射；如果没给 symbol，就从 AkShare 的主力连续表里找。
    """
    symbol = symbol.strip()
    keyword = keyword.strip()

    if symbol:
        return symbol.upper()

    if keyword:
        key = normalize_symbol_text(keyword)
        for alias, sym in ALIAS_TO_SYMBOL.items():
            if normalize_symbol_text(alias) == key:
                return sym

        # 再尝试从主力连续表里模糊搜索
        try:
            main_df = ak.futures_display_main_sina() # 期货日频历史数据
            if main_df is not None and not main_df.empty:
                cols = [c for c in main_df.columns if c in ["symbol", "exchange", "name"]]
                if cols:
                    text = main_df[cols].astype(str).agg(" ".join, axis=1)
                    mask = text.str.contains(keyword, case=False, na=False)
                    hit = main_df.loc[mask].copy()
                    if len(hit) == 1:
                        return str(hit.iloc[0]["symbol"]).strip().upper()
                    if len(hit) > 1:
                        print("\n匹配到多个主力连续合约，请选择一个 symbol：")
                        show_cols = [c for c in ["symbol", "exchange", "name"] if c in hit.columns]
                        print(hit[show_cols].to_string(index=False))
                        chosen = input("\n请输入你要下载的 symbol（例如 M0）: ").strip()
                        if chosen:
                            return chosen.upper()
        except Exception as e:
            LOGGER.warning("使用主力连续表搜索失败，将继续使用关键字映射/手动输入。原因：%s", e)

    raise ValueError("你必须提供 --symbol，或者提供能映射到主力连续合约的 --keyword。")


def download_futures_daily_sina(
    symbol: str,
    retries: int = 3,
    retry_sleep: float = 2.0,
) -> pd.DataFrame:
    """
    下载新浪期货日频历史数据。
    AKShare 文档里，futures_zh_daily_sina 返回的是期货日线历史行情。
    """
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            df = ak.futures_zh_daily_sina(symbol=symbol)
            if df is None or df.empty:
                raise RuntimeError(f"ak.futures_zh_daily_sina(symbol={symbol}) 返回空表")
            return df
        except Exception as e:
            last_err = e
            LOGGER.warning("第 %s/%s 次下载失败：%s", attempt, retries, e)
            if attempt < retries:
                time.sleep(retry_sleep * attempt)

    raise RuntimeError(f"下载失败，已重试 {retries} 次，最后错误：{last_err}")


def normalize_futures_hist(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    统一列名、日期格式、数值类型、排序。
    兼容 futures_zh_daily_sina 的标准输出列。
    """
    if df is None or df.empty:
        raise ValueError("输入 df 为空，无法清洗。")

    df = df.copy()

    rename_map = {
        "date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "hold": "hold",
        "settle": "settle",
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "持仓量": "hold",
        "结算价": "settle",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    required_cols = ["date", "open", "high", "low", "close"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"期货数据缺少必要列：{missing}，当前列：{list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

    # 转数值
    for col in df.columns:
        if col == "date":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 补充元信息
    df.insert(0, "symbol", symbol.upper())
    df.insert(1, "source", "akshare_futures_zh_daily_sina")

    return df


def filter_by_date(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """
    按日期过滤。start/end 格式 YYYYMMDD。
    """
    if df.empty:
        return df

    start_dt = pd.to_datetime(start, format="%Y%m%d", errors="coerce")
    end_dt = pd.to_datetime(end, format="%Y%m%d", errors="coerce")

    if pd.isna(start_dt) or pd.isna(end_dt):
        raise ValueError("start/end 必须是 YYYYMMDD 格式，例如 20150101。")

    mask = (df["date"] >= start_dt) & (df["date"] <= end_dt)
    return df.loc[mask].reset_index(drop=True)


def save_outputs(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    raw_path: Path,
    clean_path: Path,
    meta_path: Path,
    symbol: str,
    keyword: str,
    start_date: str,
    end_date: str,
) -> None:
    ensure_dir(raw_path.parent)
    ensure_dir(clean_path.parent)
    ensure_dir(meta_path.parent)

    raw_df.to_csv(raw_path, index=False, encoding="utf-8-sig")
    clean_df.to_csv(clean_path, index=False, encoding="utf-8-sig")

    meta = {
        "symbol": symbol,
        "keyword": keyword,
        "start_date": start_date,
        "end_date": end_date,
        "source": "akshare.futures_zh_daily_sina",
        "rows_raw": int(len(raw_df)),
        "rows_clean": int(len(clean_df)),
        "columns_raw": list(raw_df.columns),
        "columns_clean": list(clean_df.columns),
        "note": "M0 is soybean meal continuous futures on Sina main continuous list.",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def build_paths(base_raw_dir: Path, base_clean_dir: Path, symbol: str) -> Tuple[Path, Path, Path]:
    suffix = "daily"
    raw_path = base_raw_dir / f"{symbol}_{suffix}_raw.csv"
    clean_path = base_clean_dir / f"{symbol}_{suffix}_clean.csv"
    meta_path = base_clean_dir / f"{symbol}_{suffix}_meta.json"
    return raw_path, clean_path, meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="下载中国国内期货主力连续日线数据，并保存到 data/raw 和 data/clean。")
    parser.add_argument("--symbol", type=str, default="M0", help="期货连续合约 symbol，例如 M0、C0、RB0。默认 M0（豆粕连续）。")
    parser.add_argument("--keyword", type=str, default="", help="关键字，例如 豆粕。若提供 keyword，将优先用于解析 symbol。")
    parser.add_argument("--start", type=str, default="20100101", help="开始日期，格式 YYYYMMDD。")
    parser.add_argument("--end", type=str, default="20500101", help="结束日期，格式 YYYYMMDD。")
    parser.add_argument("--raw-dir", type=str, default="data/raw", help="原始数据保存目录。")
    parser.add_argument("--clean-dir", type=str, default="data/clean", help="清洗后数据保存目录。")
    parser.add_argument("--retries", type=int, default=3, help="下载重试次数。")
    parser.add_argument("--retry-sleep", type=float, default=2.0, help="重试等待秒数基数。")
    parser.add_argument("--log-level", type=str, default="INFO", help="日志级别，例如 INFO/DEBUG。")
    args = parser.parse_args()

    setup_logging(args.log_level)

    symbol = resolve_symbol(args.symbol, args.keyword)

    LOGGER.info("开始下载期货数据，symbol=%s", symbol)
    raw_df = download_futures_daily_sina(
        symbol=symbol,
        retries=args.retries,
        retry_sleep=args.retry_sleep,
    )
    LOGGER.info("原始下载完成，rows=%s, cols=%s", len(raw_df), list(raw_df.columns))

    clean_df = normalize_futures_hist(raw_df, symbol=symbol)
    clean_df = filter_by_date(clean_df, args.start, args.end)

    raw_dir = Path(args.raw_dir)
    clean_dir = Path(args.clean_dir)
    ensure_dir(raw_dir)
    ensure_dir(clean_dir)

    raw_path, clean_path, meta_path = build_paths(raw_dir, clean_dir, symbol)

    save_outputs(
        raw_df=raw_df,
        clean_df=clean_df,
        raw_path=raw_path,
        clean_path=clean_path,
        meta_path=meta_path,
        symbol=symbol,
        keyword=args.keyword,
        start_date=args.start,
        end_date=args.end,
    )

    LOGGER.info("下载完成")
    LOGGER.info("原始文件：%s", raw_path)
    LOGGER.info("清洗文件：%s", clean_path)
    LOGGER.info("元数据：%s", meta_path)
    LOGGER.info("清洗后行数：%s", len(clean_df))

    print("\n前 5 行预览：")
    print(clean_df.head().to_string(index=False))


if __name__ == "__main__":
    main()

"""
python scripts/download_futures_data.py --symbol M0 --start 20100101 --end 20500101
"""