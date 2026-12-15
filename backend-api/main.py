import os
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import boto3
from boto3.dynamodb.conditions import Key
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum

if TYPE_CHECKING:
    from mypy_boto3_dynamodb import DynamoDBServiceResource

GOLD_TABLE_NAME = os.environ.get("GOLD_TABLE_NAME", "KenyaTrendClustersGold")
GSI1_NAME = os.environ.get("GSI1_NAME", "GSI1")
LOCAL_MOCK = os.environ.get("LOCAL_MOCK", "0") == "1"

VALID_DOMAINS = {
    "POLITICS",
    "ECONOMY",
    "SECURITY_COURTS",
    "TECH_INNOVATION",
    "SPORTS_CULTURE",
    "GENERAL_NEWS",
}

SAMPLE_CLUSTERS: List[Dict[str, Any]] = [
    {
        "cluster_id": "sample-001",
        "date_bucket": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "headline": "CBK Monetary Policy & Shilling Liquidity Outlook Draws Market Focus",
        "summary": "Analysts and businesses weigh interest rate stability, private-sector credit growth, and public debt pressures.",
        "lead_url": "https://www.businessdailyafrica.com",
        "domain": "ECONOMY",
        "entities": ["CBK", "Nairobi"],
        "velocity_score": 84.5,
        "mention_count": 6,
        "source_count": 4,
        "sources": ["Business Daily", "Nation Africa", "The Standard", "Capital FM Business"],
        "effective_age_hours": 2.4,
        "last_seen_utc": datetime.now(timezone.utc).isoformat(),
    },
    {
        "cluster_id": "sample-002",
        "date_bucket": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "headline": "2027 Coalition Alignments & Grassroots Mobilisation Across Counties",
        "summary": "Leaders trade remarks on candidate timelines, party structures, and development pledges.",
        "lead_url": "https://nation.africa",
        "domain": "POLITICS",
        "entities": ["William Ruto", "Rigathi Gachagua", "Edwin Sifuna"],
        "velocity_score": 76.2,
        "mention_count": 8,
        "source_count": 5,
        "sources": ["Nation Africa", "The Star Kenya", "Citizen Digital", "The Standard", "KBC Channel 1"],
        "effective_age_hours": 3.1,
        "last_seen_utc": datetime.now(timezone.utc).isoformat(),
    },
]

app = FastAPI(
    title="Kenya Trend Intelligence & Velocity API",
    version="1.0.0",
    description="Serverless API serving velocity-ranked Kenyan news clusters from DynamoDB Gold.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _normalize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Converts DynamoDB Decimals to floats/ints and strips internal keys."""
    cleaned: Dict[str, Any] = {}
    for k, v in item.items():
        if k in {"PK", "SK", "GSI1PK", "GSI1SK", "ttl"}:
            continue
        if isinstance(v, Decimal):
            cleaned[k] = int(v) if v % 1 == 0 else float(v)
        else:
            cleaned[k] = v
    return cleaned


def _get_table():
    dynamodb: DynamoDBServiceResource = boto3.resource("dynamodb")  # type: ignore[assignment]
    return dynamodb.Table(GOLD_TABLE_NAME)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "table": GOLD_TABLE_NAME,
        "local_mock": LOCAL_MOCK,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/trends")
def get_top_trends(
    date: Optional[str] = Query(default=None, description="YYYY-MM-DD (defaults to today UTC)"),
    limit: int = Query(default=20, ge=1, le=50),
) -> Dict[str, Any]:
    target_date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if LOCAL_MOCK:
        items = [c for c in SAMPLE_CLUSTERS if c["date_bucket"] == target_date] or SAMPLE_CLUSTERS
        ranked = sorted(items, key=lambda x: x["velocity_score"], reverse=True)[:limit]
        return {"date": target_date, "count": len(ranked), "trends": ranked}

    table = _get_table()
    response = table.query(
        KeyConditionExpression=Key("PK").eq(f"DATE#{target_date}")
    )
    items = [_normalize_item(row) for row in response.get("Items", [])]
    items.sort(key=lambda x: float(x.get("velocity_score", 0.0)), reverse=True)
    top_items = items[:limit]

    return {
        "date": target_date,
        "count": len(top_items),
        "trends": top_items,
    }


@app.get("/trends/domain/{domain}")
def get_trends_by_domain(
    domain: str,
    limit: int = Query(default=15, ge=1, le=50),
) -> Dict[str, Any]:
    normalized_domain = domain.upper().strip()
    if normalized_domain not in VALID_DOMAINS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid domain '{domain}'. Allowed: {sorted(VALID_DOMAINS)}",
        )

    if LOCAL_MOCK:
        filtered = [c for c in SAMPLE_CLUSTERS if c["domain"] == normalized_domain][:limit]
        return {"domain": normalized_domain, "count": len(filtered), "trends": filtered}

    table = _get_table()
    response = table.query(
        IndexName=GSI1_NAME,
        KeyConditionExpression=Key("GSI1PK").eq(f"DOMAIN#{normalized_domain}"),
        ScanIndexForward=False,
        Limit=limit,
    )
    items = [_normalize_item(row) for row in response.get("Items", [])]

    return {
        "domain": normalized_domain,
        "count": len(items),
        "trends": items,
    }


@app.get("/trends/{cluster_id}")
def get_trend_detail(
    cluster_id: str,
    date: Optional[str] = Query(default=None, description="YYYY-MM-DD (defaults to today UTC)"),
) -> Dict[str, Any]:
    target_date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if LOCAL_MOCK:
        for item in SAMPLE_CLUSTERS:
            if item["cluster_id"] == cluster_id:
                return item
        raise HTTPException(status_code=404, detail="Cluster not found")

    table = _get_table()
    response = table.get_item(
        Key={
            "PK": f"DATE#{target_date}",
            "SK": f"CLUSTER#{cluster_id}",
        }
    )
    item = response.get("Item")
    if not item:
        raise HTTPException(status_code=404, detail="Cluster not found")

    return _normalize_item(item)


handler = Mangum(app)