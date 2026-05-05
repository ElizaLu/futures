from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import akshare as ak
import pandas as pd
import requests


LOGGER = logging.getLogger("build_news_llm_features_server")

SOYBEAN_MEAL_CORE = [
    "豆粕", "大豆", "美豆", "进口大豆", "巴西大豆", "阿根廷大豆",
    "压榨", "油厂", "开机率", "库存", "现货", "基差", "饲料",
    "生猪", "禽类", "蛋鸡", "养殖", "菜粕", "豆油", "棉粕",
    "USDA", "南美", "天气", "播种", "收割", "出口", "进口", "到港",
]

SOYBEAN_MEAL_WEIGHTS = {
    "豆粕": 5,
    "大豆": 4,
    "美豆": 4,
    "进口大豆": 5,
    "巴西大豆": 4,
    "阿根廷大豆": 4,
    "压榨": 4,
    "油厂": 3,
    "库存": 3,
    "基差": 3,
    "饲料": 3,
    "生猪": 2,
    "养殖": 2,
    "菜粕": 3,
    "豆油": 2,
    "USDA": 4,
    "天气": 2,
    "播种": 2,
    "收割": 2,
    "出口": 2,
    "进口": 2,
    "到港": 3,
}

TOPIC_CHOICES = ["macro", "policy", "supply_demand", "industry", "weather", "risk", "other"]
RISK_CHOICES = ["low", "medium", "high"]
DIRECTION_CHOICES = ["bullish", "bearish", "neutral", "unclear"]
HORIZON_CHOICES = ["intraday", "1-3d", "1-4w", "longer"]
LABEL_CHOICES = ["positive", "neutral", "negative"]
COMMODITY_CHOICES = [
    "soybean_meal", "soybean", "corn", "wheat", "cotton", "sugar",
    "hog", "egg", "crude_oil", "coal", "steel", "metals", "macro", "other",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()


def normalize_text(text: str) -> str:
    return " ".join(safe_str(text).replace("\u3000", " ").split())


def truncate_text(text: str, max_chars: int = 300) -> str:
    text = normalize_text(text)
    return text if len(text) <= max_chars else text[:max_chars]


def md5_key(title: str, content: str) -> str:
    raw = f"{normalize_text(title)}\n{normalize_text(content)}".encode("utf-8", errors="ignore")
    return hashlib.md5(raw).hexdigest()


def article_cache_key(article_key: str, server_url: str, model_name: str) -> str:
    return f"{server_url}::{model_name}::{article_key}"


def load_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if not cache_path.exists():
        return cache

    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = rec.get("cache_key")
                payload = rec.get("payload")
                if key and isinstance(payload, dict):
                    cache[key] = payload
            except Exception:
                continue
    return cache


def append_cache(cache_path: Path, cache_key: str, payload: Dict[str, Any]) -> None:
    ensure_dir(cache_path.parent)
    rec = {
        "cache_key": cache_key,
        "payload": payload,
        "ts": pd.Timestamp.now("UTC").isoformat(),
    }
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def normalize_cctv_df(df: pd.DataFrame, day: str) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame(columns=["date", "title", "content"])

    df = df.copy()
    rename_map = {"日期": "date", "标题": "title", "内容": "content"}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    for c in ["date", "title", "content"]:
        if c not in df.columns:
            raise RuntimeError(f"{day} 的新闻数据缺少列 {c}，当前列：{list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["title"] = df["title"].map(safe_str)
    df["content"] = df["content"].map(safe_str)
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    df["date"] = df["date"].dt.floor("D")

    df["content_300"] = df["content"].map(lambda x: truncate_text(x, 300))
    df["article_key"] = df.apply(lambda r: md5_key(r["title"], r["content_300"]), axis=1)
    return df[["date", "title", "content", "content_300", "article_key"]]


def fetch_news_cctv_for_day(day: pd.Timestamp, retries: int = 3, sleep_sec: float = 1.5) -> pd.DataFrame:
    day_str = day.strftime("%Y%m%d")
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            raw = ak.news_cctv(date=day_str)
            if raw is None or raw.empty:
                return pd.DataFrame(columns=["date", "title", "content", "content_300", "article_key"])
            return normalize_cctv_df(raw, day_str)
        except Exception as e:
            last_err = e
            LOGGER.warning("抓取 %s 失败，第 %s/%s 次：%s", day_str, attempt, retries, e)
            if attempt < retries:
                time.sleep(sleep_sec * attempt)

    raise RuntimeError(f"{day_str} 抓取失败，最后错误：{last_err}")


def load_all_news(start: str, end: str, retries: int, sleep_sec: float) -> pd.DataFrame:
    start_dt = pd.to_datetime(start, format="%Y%m%d")
    end_dt = pd.to_datetime(end, format="%Y%m%d")
    if start_dt > end_dt:
        raise ValueError("start 不能晚于 end。")

    all_rows: List[pd.DataFrame] = []
    for day in pd.date_range(start_dt, end_dt, freq="D"):
        day_str = day.strftime("%Y%m%d")
        LOGGER.info("抓取 CCTV 新闻：%s", day_str)
        try:
            day_df = fetch_news_cctv_for_day(day, retries=retries, sleep_sec=sleep_sec)
            if not day_df.empty:
                all_rows.append(day_df)
            else:
                LOGGER.info("%s 没有新闻。", day_str)
        except Exception as e:
            LOGGER.warning("当天抓取失败，跳过 %s，原因：%s", day_str, e)

    if not all_rows:
        return pd.DataFrame(columns=["date", "title", "content", "content_300", "article_key"])

    raw_all = pd.concat(all_rows, ignore_index=True)
    raw_all = raw_all.sort_values(["date", "article_key"]).reset_index(drop=True)
    return raw_all


def deduplicate_articles(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.drop_duplicates(subset=["article_key"]).sort_values(["date", "article_key"]).reset_index(drop=True)


def stage1_filter_for_soybean_meal(df: pd.DataFrame, min_score: int = 4) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    out["stage1_score"] = 0
    out["stage1_hit_keywords"] = ""

    def score_one(title: str, content_300: str) -> Tuple[int, str]:
        text = f"{normalize_text(title)} {normalize_text(content_300)}"
        score = 0
        hits: List[str] = []
        for kw, w in SOYBEAN_MEAL_WEIGHTS.items():
            if kw in text:
                score += w
                hits.append(kw)
        return score, ";".join(sorted(set(hits)))

    scores = out.apply(lambda r: score_one(r["title"], r["content_300"]), axis=1)
    out["stage1_score"] = scores.map(lambda x: x[0])
    out["stage1_hit_keywords"] = scores.map(lambda x: x[1])

    has_core_hit = out["stage1_hit_keywords"].map(lambda x: any(k in x for k in SOYBEAN_MEAL_CORE))
    keep = (out["stage1_score"] >= min_score) | has_core_hit

    title_hit = out["title"].map(lambda x: any(k in normalize_text(x) for k in SOYBEAN_MEAL_CORE))
    keep = keep | title_hit

    return out.loc[keep].reset_index(drop=True)


def extract_json_payload(text: str) -> Dict[str, Any]:
    text = safe_str(text).strip()
    LOGGER.info("模型原始输出前 500 字符：%r", text)
    if not text:
        raise ValueError("模型返回空文本。")

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    text = text.strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            LOGGER.error("JSON解析失败原文: %s", text)
            raise
        obj = json.loads(m.group(0))

    if isinstance(obj, list):
        obj = obj[0] if obj else {}
    if not isinstance(obj, dict):
        raise ValueError("模型输出不是 JSON object。")
    return obj


def build_model_id(server_url: str, model_name: str) -> str:
    return f"server::{server_url}::{model_name}"


def check_server(server_url: str, timeout_sec: float = 10.0) -> None:
    url = server_url.rstrip("/") + "/v1/models"
    r = requests.get(url, timeout=timeout_sec)
    r.raise_for_status()


def run_local_llm(
    server_url: str,
    model_name: str,
    prompt: str,
    timeout_sec: float = 120.0,
) -> str:
    url = server_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": "你是严格的金融新闻结构化抽取器，只输出 JSON，不要解释，不要 markdown。",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "max_tokens": 256,
    }

    r = requests.post(
        url,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer no-key",
        },
        json=payload,
        timeout=timeout_sec,
    )
    r.raise_for_status()
    data = r.json()
    return safe_str(data["choices"][0]["message"]["content"])


def llm_extract_one(
    server_url: str,
    model_name: str,
    article: Dict[str, Any],
    retries: int = 3,
    timeout_sec: float = 120.0,
) -> Dict[str, Any]:
    payload_article = {
        "article_key": article["article_key"],
        "date": str(article["date"]),
        "title": safe_str(article["title"]),
        "content_300": safe_str(article["content_300"]),
    }

    prompt = f"""只输出一个 JSON object，不要 markdown，不要解释，不要代码块。

输入是一条新闻，必须按下面字段返回：
article_key,relevance,sentiment_score,sentiment_label,topic_primary,topic_tags,risk_level,impact_direction,impact_horizon,commodity_tags,confidence,summary

规则：
1. article_key 必须原样返回。
2. relevance 只能是 high / medium / low。
3. sentiment_score 范围 -1 到 1。
4. sentiment_label 只能是 positive / neutral / negative。
5. topic_primary 只能是 macro / policy / supply_demand / industry / weather / risk / other。
6. topic_tags 是字符串数组，尽量短，0-3 个。
7. risk_level 只能是 low / medium / high。
8. impact_direction 只能是 bullish / bearish / neutral / unclear。
9. impact_horizon 只能是 intraday / 1-3d / 1-4w / longer。
10. commodity_tags 是字符串数组，必须从 {COMMODITY_CHOICES} 里选，相关就填，至少保留 soybean_meal。
11. confidence 范围 0 到 1。
12. summary 只能一句中文，尽量短。

如果不相关，统一返回：
relevance="low"
sentiment_score=0.0
sentiment_label="neutral"
topic_primary="other"
topic_tags=[]
risk_level="low"
impact_direction="unclear"
impact_horizon="1-3d"
commodity_tags=["soybean_meal"]
confidence=0.0
summary="不相关"

输入：
{json.dumps(payload_article, ensure_ascii=False, separators=(",", ":"))}
"""

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            raw_text = run_local_llm(
                server_url=server_url,
                model_name=model_name,
                prompt=prompt,
                timeout_sec=timeout_sec,
            )
            data = extract_json_payload(raw_text)

            rec = {
                "article_key": safe_str(data.get("article_key")) or payload_article["article_key"],
                "relevance": safe_str(data.get("relevance")),
                "sentiment_score": data.get("sentiment_score"),
                "sentiment_label": safe_str(data.get("sentiment_label")),
                "topic_primary": safe_str(data.get("topic_primary")),
                "topic_tags": [safe_str(x) for x in data.get("topic_tags", []) if safe_str(x)],
                "risk_level": safe_str(data.get("risk_level")),
                "impact_direction": safe_str(data.get("impact_direction")),
                "impact_horizon": safe_str(data.get("impact_horizon")),
                "commodity_tags": [safe_str(x) for x in data.get("commodity_tags", []) if safe_str(x)],
                "confidence": data.get("confidence"),
                "summary": safe_str(data.get("summary")),
            }

            if rec["relevance"] not in ["high", "medium", "low"]:
                rec["relevance"] = "low"
            if rec["sentiment_label"] not in LABEL_CHOICES:
                rec["sentiment_label"] = "neutral"
            if rec["topic_primary"] not in TOPIC_CHOICES:
                rec["topic_primary"] = "other"
            if rec["risk_level"] not in RISK_CHOICES:
                rec["risk_level"] = "low"
            if rec["impact_direction"] not in DIRECTION_CHOICES:
                rec["impact_direction"] = "unclear"
            if rec["impact_horizon"] not in HORIZON_CHOICES:
                rec["impact_horizon"] = "1-3d"

            if "soybean_meal" not in rec["commodity_tags"]:
                rec["commodity_tags"] = [*rec["commodity_tags"], "soybean_meal"] if rec["commodity_tags"] else ["soybean_meal"]

            return rec

        except Exception as e:
            last_err = e
            LOGGER.warning(
                "LLM 单条抽取失败，第 %s/%s 次：%s\n%s",
                attempt,
                retries,
                e,
                traceback.format_exc(),
            )

    raise RuntimeError(f"LLM 单条抽取失败：{last_err}")


def fill_llm_defaults(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    defaults = {
        "relevance": "low",
        "sentiment_score": 0.0,
        "sentiment_label": "neutral",
        "topic_primary": "other",
        "topic_tags": [],
        "risk_level": "low",
        "impact_direction": "unclear",
        "impact_horizon": "1-3d",
        "commodity_tags": [],
        "confidence": 0.0,
        "summary": "",
    }

    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
        else:
            if isinstance(default, list):
                out[col] = out[col].apply(lambda x: x if isinstance(x, list) else default.copy())
            else:
                out[col] = out[col].fillna(default)

    for col in ["topic_tags", "commodity_tags"]:
        out[col] = out[col].apply(lambda x: x if isinstance(x, list) else [])

    out["sentiment_score"] = pd.to_numeric(out["sentiment_score"], errors="coerce").fillna(0.0)
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
    return out


def aggregate_daily(article_df: pd.DataFrame) -> pd.DataFrame:
    if article_df.empty:
        return pd.DataFrame()

    df = article_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.floor("D")

    def cnt(series: pd.Series, value: str) -> int:
        return int((series == value).sum())

    rows = []
    for date, g in df.groupby("date"):
        row = {
            "date": date,
            "news_cnt": int(len(g)),
            "relevant_cnt": int((g["relevance"].isin(["high", "medium"])).sum()),
            "high_relevance_cnt": cnt(g["relevance"], "high"),
            "medium_relevance_cnt": cnt(g["relevance"], "medium"),
            "low_relevance_cnt": cnt(g["relevance"], "low"),
            "sentiment_mean": float(pd.to_numeric(g["sentiment_score"], errors="coerce").mean()),
            "sentiment_std": float(pd.to_numeric(g["sentiment_score"], errors="coerce").std(ddof=0)) if len(g) > 1 else 0.0,
            "positive_cnt": cnt(g["sentiment_label"], "positive"),
            "neutral_cnt": cnt(g["sentiment_label"], "neutral"),
            "negative_cnt": cnt(g["sentiment_label"], "negative"),
            "bullish_cnt": cnt(g["impact_direction"], "bullish"),
            "bearish_cnt": cnt(g["impact_direction"], "bearish"),
            "unclear_cnt": cnt(g["impact_direction"], "unclear"),
            "confidence_mean": float(pd.to_numeric(g["confidence"], errors="coerce").mean()),
            "top_topic_primary": g["topic_primary"].mode().iloc[0] if not g["topic_primary"].mode().empty else "other",
        }
        rows.append(row)

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def save_outputs(
    raw_all: pd.DataFrame,
    stage1_df: pd.DataFrame,
    article_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    raw_dir: Path,
    clean_dir: Path,
    cache_path: Path,
    start: str,
    end: str,
    model_id: str,
) -> None:
    ensure_dir(raw_dir)
    ensure_dir(clean_dir)
    ensure_dir(cache_path.parent)

    raw_all_path = raw_dir / "news_cctv_all_raw.csv"
    stage1_path = raw_dir / "news_cctv_stage1_candidates.csv"
    articles_path = clean_dir / "news_cctv_llm_articles.csv"
    daily_path = clean_dir / "news_cctv_llm_daily.csv"
    meta_path = clean_dir / "news_cctv_llm_meta.json"

    raw_all.to_csv(raw_all_path, index=False, encoding="utf-8-sig")
    stage1_df.to_csv(stage1_path, index=False, encoding="utf-8-sig")
    article_df.to_csv(articles_path, index=False, encoding="utf-8-sig")
    daily_df.to_csv(daily_path, index=False, encoding="utf-8-sig")

    meta = {
        "source": "akshare.news_cctv + llama-server",
        "start_date": start,
        "end_date": end,
        "model_id": model_id,
        "raw_all_file": str(raw_all_path),
        "stage1_file": str(stage1_path),
        "article_file": str(articles_path),
        "daily_file": str(daily_path),
        "cache_file": str(cache_path),
        "rows_raw_all": int(len(raw_all)),
        "rows_stage1": int(len(stage1_df)),
        "rows_articles": int(len(article_df)),
        "rows_daily": int(len(daily_df)),
        "columns_articles": list(article_df.columns),
        "columns_daily": list(daily_df.columns),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("已保存原始新闻：%s", raw_all_path)
    LOGGER.info("已保存第 1 阶段候选：%s", stage1_path)
    LOGGER.info("已保存文章级 LLM 结果：%s", articles_path)
    LOGGER.info("已保存日频特征：%s", daily_path)
    LOGGER.info("已保存元数据：%s", meta_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="CCTV 新闻 + llama-server 两阶段豆粕情感抽取。")
    parser.add_argument("--start", type=str, default="20240420", help="开始日期 YYYYMMDD")
    parser.add_argument("--end", type=str, default="20240424", help="结束日期 YYYYMMDD")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8080", help="llama-server 地址")
    parser.add_argument("--server-model-name", type=str, default="qwen15.gguf", help="server 里使用的模型名")
    parser.add_argument("--raw-dir", type=str, default="data/raw/news_cctv")
    parser.add_argument("--clean-dir", type=str, default="data/clean/news")
    parser.add_argument("--cache-path", type=str, default="data/cache/news_cctv_llm_cache.jsonl")
    parser.add_argument("--fetch-retries", type=int, default=3)
    parser.add_argument("--fetch-sleep", type=float, default=1.5)
    parser.add_argument("--llm-retries", type=int, default=3)
    parser.add_argument("--llm-timeout", type=float, default=120.0, help="单次 HTTP 调用超时秒数")
    parser.add_argument("--stage1-min-score", type=int, default=4, help="第1阶段筛选阈值，越大越严格")
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    server_url = args.server_url.strip()
    model_name = args.server_model_name.strip()
    model_id = build_model_id(server_url, model_name)

    LOGGER.info("检查 llama-server：%s", server_url)
    check_server(server_url)

    cache_path = Path(args.cache_path)
    cache = load_cache(cache_path)

    raw_all = load_all_news(
        start=args.start,
        end=args.end,
        retries=args.fetch_retries,
        sleep_sec=args.fetch_sleep,
    )
    if raw_all.empty:
        raise RuntimeError("没有抓到任何 CCTV 新闻。")

    raw_all = deduplicate_articles(raw_all)

    stage1_df = stage1_filter_for_soybean_meal(raw_all, min_score=args.stage1_min_score)
    stage1_df = deduplicate_articles(stage1_df)

    stage1_df = stage1_df.copy()
    stage1_df["cache_key"] = stage1_df["article_key"].map(lambda x: article_cache_key(x, server_url, model_name))

    cached_rows: List[Dict[str, Any]] = []
    pending_rows: List[Dict[str, Any]] = []

    for _, row in stage1_df.iterrows():
        ck = row["cache_key"]
        if ck in cache:
            cached_rows.append({
                **row.to_dict(),
                **cache[ck],
            })
        else:
            pending_rows.append(row.to_dict())

    llm_rows: List[Dict[str, Any]] = []

    for idx, article in enumerate(pending_rows, 1):
        LOGGER.info("LLM 抽取 %s/%s：%s", idx, len(pending_rows), article["article_key"])
        try:
            llm_out = llm_extract_one(
                server_url=server_url,
                model_name=model_name,
                article=article,
                retries=args.llm_retries,
                timeout_sec=args.llm_timeout,
            )
        except Exception as e:
            LOGGER.warning("单条调用失败，跳过 %s：%s", article["article_key"], e)
            llm_out = {
                "article_key": article["article_key"],
                "relevance": "low",
                "sentiment_score": 0.0,
                "sentiment_label": "neutral",
                "topic_primary": "other",
                "topic_tags": [],
                "risk_level": "low",
                "impact_direction": "unclear",
                "impact_horizon": "1-3d",
                "commodity_tags": ["soybean_meal"],
                "confidence": 0.0,
                "summary": "",
            }

        rec = {
            "date": pd.to_datetime(article["date"]).strftime("%Y-%m-%d"),
            "article_key": article["article_key"],
            "title": article["title"],
            "content_300": article["content_300"],
            "stage1_score": article.get("stage1_score", 0),
            "stage1_hit_keywords": article.get("stage1_hit_keywords", ""),
            **llm_out,
        }

        llm_rows.append(rec)
        append_cache(
            cache_path,
            article_cache_key(article["article_key"], server_url, model_name),
            {k: v for k, v in rec.items() if k not in ["title", "content_300", "stage1_hit_keywords"]},
        )

    if cached_rows:
        llm_rows.extend(cached_rows)

    if not llm_rows:
        raise RuntimeError("没有得到任何 LLM 抽取结果。")

    article_df = pd.DataFrame(llm_rows)
    article_df = fill_llm_defaults(article_df)
    article_df["date"] = pd.to_datetime(article_df["date"], errors="coerce").dt.floor("D")
    article_df = article_df.dropna(subset=["date"])
    article_df = article_df.sort_values(["date", "article_key"]).drop_duplicates(subset=["article_key"]).reset_index(drop=True)

    daily_df = aggregate_daily(article_df)

    raw_dir = Path(args.raw_dir)
    clean_dir = Path(args.clean_dir)
    save_outputs(
        raw_all=raw_all,
        stage1_df=stage1_df,
        article_df=article_df,
        daily_df=daily_df,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        cache_path=cache_path,
        start=args.start,
        end=args.end,
        model_id=model_id,
    )

    print("\n前 5 行文章级结果：")
    print(article_df.head().to_string(index=False))
    print("\n前 5 行日频结果：")
    print(daily_df.head().to_string(index=False))


if __name__ == "__main__":
    main()