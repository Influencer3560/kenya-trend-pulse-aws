import json
import os
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List

import boto3
import feedparser
import requests

from scorer import cluster_and_score_articles

# Curated Kenyan news & business RSS feeds with authority weights
KENYA_RSS_SOURCES: List[Dict[str, Any]] = [
    {"name": "Nation Africa", "url": "https://nation.africa/kenya/rss.xml", "weight": 1.35},
    {"name": "The Standard", "url": "https://www.standardmedia.co.ke/rss/headlines.php", "weight": 1.30},
    {"name": "Capital FM News", "url": "https://www.capitalfm.co.ke/news/feed/", "weight": 1.25},
    {"name": "Capital FM Business", "url": "https://www.capitalfm.co.ke/business/feed/", "weight": 1.25},
    {"name": "The Star Kenya", "url": "https://www.the-star.co.ke/rss", "weight": 1.20},
    {"name": "Citizen Digital", "url": "https://www.citizen.digital/rss", "weight": 1.30},
    {"name": "KBC Channel 1", "url": "https://www.kbc.co.ke/feed/", "weight": 1.15},
    {"name": "Business Daily", "url": "https://www.businessdailyafrica.com/bd/rss.xml", "weight": 1.35},
    {"name": "Techweez", "url": "https://techweez.com/feed/", "weight": 1.15},
]

HEADERS = {
    "User-Agent": "KenyaTrendPulseBot/1.0 (+https://github.com/kenya-trend-pulse-aws)"
}


def clean_html(raw_html: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", raw_html or "")
    return re.sub(r"\s+", " ", no_tags).strip()


def parse_entry_datetime(entry: Any, fallback_utc: datetime) -> datetime:
    for field in ("published", "updated"):
        raw_val = entry.get(field)
        if raw_val:
            try:
                dt = parsedate_to_datetime(raw_val)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc)
            except Exception:
                pass
    return fallback_utc


def fetch_kenyan_feeds(now_utc: datetime, max_age_hours: int = 36) -> List[Dict[str, Any]]:
    cutoff = now_utc - timedelta(hours=max_age_hours)
    collected: List[Dict[str, Any]] = []

    for src in KENYA_RSS_SOURCES:
        try:
            resp = requests.get(src["url"], headers=HEADERS, timeout=10)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)

            for entry in parsed.entries[:25]:
                title = clean_html(entry.get("title", ""))
                link = entry.get("link", "").strip()
                if not title or not link:
                    continue

                pub_dt = parse_entry_datetime(entry, now_utc)
                if pub_dt < cutoff:
                    continue

                summary = clean_html(entry.get("summary", entry.get("description", "")))
                collected.append({
                    "source": src["name"],
                    "source_weight": src["weight"],
                    "title": title,
                    "summary": summary[:400],
                    "url": link,
                    "published_dt": pub_dt,
                    "published_utc": pub_dt.isoformat(),
                })
        except Exception as exc:
            print(f"[WARN] Failed fetching {src['name']}: {exc}")

    return collected


def to_dynamodb_safe(obj: Any) -> Any:
    """Recursively converts floats to Decimal for DynamoDB compatibility."""
    if isinstance(obj, float):
        return Decimal(str(round(obj, 4)))
    if isinstance(obj, dict):
        return {k: to_dynamodb_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_dynamodb_safe(v) for v in obj]
    return obj


def write_bronze_s3(bucket_name: str, articles: List[Dict[str, Any]], now_utc: datetime) -> str:
    s3 = boto3.client("s3")
    key = now_utc.strftime("raw/%Y/%m/%d/%H%M%S.json")
    serializable = [
        {k: v for k, v in art.items() if k != "published_dt"}
        for art in articles
    ]
    s3.put_object(
        Bucket=bucket_name,
        Key=key,
        Body=json.dumps({
            "ingested_at_utc": now_utc.isoformat(),
            "article_count": len(serializable),
            "articles": serializable,
        }, ensure_ascii=False).encode("utf-8"),
        ContentType="application/json",
    )
    return key


def write_gold_dynamodb(table_name: str, clusters: List[Dict[str, Any]], top_n: int = 40) -> int:
    dynamodb: DynamoDBServiceResource = boto3.resource("dynamodb")  # type: ignore[assignment]
    table = dynamodb.Table(table_name)
    written = 0

    with table.batch_writer() as batch:
        for item in clusters[:top_n]:
            batch.put_item(Item=to_dynamodb_safe(item))
            written += 1

    return written

def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    bronze_bucket = os.environ.get("BRONZE_BUCKET_NAME", "")
    gold_table = os.environ.get("GOLD_TABLE_NAME", "KenyaTrendClustersGold")

    articles = fetch_kenyan_feeds(now_utc)
    scored_clusters = cluster_and_score_articles(articles, now_utc)

    s3_key = None
    if bronze_bucket:
        s3_key = write_bronze_s3(bronze_bucket, articles, now_utc)

    dynamo_written = 0
    if gold_table and not os.environ.get("DRY_RUN"):
        dynamo_written = write_gold_dynamodb(gold_table, scored_clusters)

    return {
        "statusCode": 200,
        "body": json.dumps({
            "timestamp_utc": now_utc.isoformat(),
            "articles_ingested": len(articles),
            "clusters_generated": len(scored_clusters),
            "s3_bronze_key": s3_key,
            "dynamodb_items_written": dynamo_written,
            "top_3_preview": [
                {
                    "headline": c["headline"],
                    "domain": c["domain"],
                    "velocity_score": c["velocity_score"],
                    "sources": c["sources"],
                }
                for c in scored_clusters[:3]
            ],
        }),
    }


if __name__ == "__main__":
    os.environ["DRY_RUN"] = "1"
    result = lambda_handler({}, None)
    print(json.dumps(json.loads(result["body"]), indent=2))