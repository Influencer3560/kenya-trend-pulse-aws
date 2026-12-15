import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Set, Tuple

STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "as", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "it", "its", "from", "that", "this", "after",
    "over", "amid", "says", "say", "new", "kenya", "kenyan", "kenyans",
    "nairobi", "into", "out", "up", "down", "will", "would", "could", "more"
}

DOMAIN_KEYWORDS: Dict[str, Set[str]] = {
    "POLITICS": {
        "ruto", "gachagua", "rail", "raila", "kalonzo", "sifuna", "kindiki",
        "mudavadi", "uhuru", "iebc", "senate", "parliament", "mp", "mps",
        "governor", "uda", "odm", "dcp", "election", "2027", "cabinet",
        "opposition", "coalition", "state", "house", "bill", "constitution"
    },
    "ECONOMY": {
        "ksh", "shilling", "cbk", "kra", "tax", "inflation", "debt", "imf",
        "loan", "budget", "bank", "safaricom", "mpesa", "m-pesa", "oil",
        "turkana", "tea", "coffee", "export", "import", "energy", "kplc",
        "fuel", "epra", "housing", "levy", "pension", "helb", "jobs", "nyota",
        "nse", "trade", "port", "lamu", "sgr", "infrastructure", "bridge"
    },
    "SECURITY_COURTS": {
        "police", "dci", "court", "judge", "ruling", "high", "supreme",
        "murder", "arrest", "suspect", "fraud", "eacc", "corruption",
        "kanja", "nps", "kdf", "banditry", "highway", "accident", "crash",
        "protest", "probe", "jail", "prison", "bail", "odpp", "shakahola"
    },
    "TECH_INNOVATION": {
        "ai", "artificial", "intelligence", "cyber", "fintech", "startup",
        "digital", "fibre", "optic", "data", "app", "tiktok", "youtube",
        "ev", "electric", "software", "tech", "telecom", "ecitizen", "internet"
    },
    "SPORTS_CULTURE": {
        "harambee", "stars", "starlets", "gor", "mahia", "afc", "leopards",
        "mashemeji", "derby", "fkf", "marathon", "athletics", "stadium",
        "kasarani", "nyayo", "rugby", "shujaa", "music", "festival", "concert"
    }
}

KNOWN_ENTITIES: List[str] = [
    "William Ruto", "Rigathi Gachagua", "Edwin Sifuna", "Kalonzo Musyoka",
    "Kithure Kindiki", "Musalia Mudavadi", "Uhuru Kenyatta", "Ndindi Nyoro",
    "Martha Karua", "Aden Duale", "Kipchumba Murkomen", "Douglas Kanja",
    "IEBC", "CBK", "KRA", "EACC", "DCI", "NPS", "KDF", "SHA", "HELB",
    "KNEC", "TSC", "NTSA", "EPRA", "Safaricom", "M-Pesa", "Kenya Airways",
    "JKIA", "Nyayo Stadium", "Kasarani", "Nairobi", "Mombasa", "Kisumu",
    "Turkana", "Mt. Kenya", "Jamhuri Day"
]


def tokenize(text: str) -> Set[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return {w for w in cleaned.split() if len(w) > 2 and w not in STOPWORDS}


def jaccard_similarity(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union > 0 else 0.0


def classify_domain(text: str) -> str:
    tokens = tokenize(text)
    scores: Dict[str, int] = {domain: 0 for domain in DOMAIN_KEYWORDS}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        scores[domain] = len(tokens & keywords)
    best_domain, best_score = max(scores.items(), key=lambda item: item[1])
    return best_domain if best_score > 0 else "GENERAL_NEWS"


def extract_entities(text: str) -> List[str]:
    lowered = text.lower()
    found = [entity for entity in KNOWN_ENTITIES if entity.lower() in lowered]
    return found[:8]


def compute_velocity_score(
    articles: List[Dict[str, Any]],
    now_utc: datetime
) -> Tuple[float, float]:
    """
    Computes (velocity_score, avg_age_hours) using source weights,
    cross-outlet corroboration boost, and exponential-style time decay.
    """
    weighted_mentions = 0.0
    ages_hours: List[float] = []
    unique_sources: Set[str] = set()

    for art in articles:
        weight = float(art.get("source_weight", 1.0))
        weighted_mentions += weight
        unique_sources.add(art.get("source", "unknown"))

        published_dt: datetime = art["published_dt"]
        age_hours = max(0.0, (now_utc - published_dt).total_seconds() / 3600.0)
        ages_hours.append(age_hours)

    avg_age = sum(ages_hours) / len(ages_hours) if ages_hours else 1.0
    min_age = min(ages_hours) if ages_hours else 1.0
    effective_age = 0.65 * min_age + 0.35 * avg_age

    corroboration_multiplier = 1.0 + 0.35 * math.log(max(1, len(unique_sources)))
    decay = (effective_age + 2.0) ** 1.35
    raw_velocity = (weighted_mentions * corroboration_multiplier / decay) * 100.0

    return round(raw_velocity, 2), round(effective_age, 2)


def cluster_and_score_articles(
    articles: List[Dict[str, Any]],
    now_utc: datetime,
    similarity_threshold: float = 0.28
) -> List[Dict[str, Any]]:
    """
    Groups related articles into story clusters, extracts metadata,
    and ranks them by descending Velocity Score V(t).
    """
    clusters: List[Dict[str, Any]] = []

    # Sort newest first so the freshest headline anchors each cluster
    sorted_articles = sorted(
        articles,
        key=lambda x: x["published_dt"],
        reverse=True
    )

    for art in sorted_articles:
        art_tokens = tokenize(f"{art['title']} {art.get('summary', '')}")
        matched_cluster = None
        best_sim = 0.0

        for cluster in clusters:
            sim = jaccard_similarity(art_tokens, cluster["_tokens"])
            if sim >= similarity_threshold and sim > best_sim:
                best_sim = sim
                matched_cluster = cluster

        if matched_cluster is not None:
            matched_cluster["articles"].append(art)
            matched_cluster["_tokens"] |= art_tokens
        else:
            clusters.append({
                "lead_title": art["title"],
                "lead_summary": art.get("summary", ""),
                "lead_url": art["url"],
                "_tokens": set(art_tokens),
                "articles": [art],
            })

    scored_clusters: List[Dict[str, Any]] = []
    date_bucket = now_utc.strftime("%Y-%m-%d")

    for cluster in clusters:
        cluster_articles = cluster["articles"]
        velocity_score, effective_age = compute_velocity_score(cluster_articles, now_utc)

        combined_text = " ".join(
            f"{a['title']} {a.get('summary', '')}" for a in cluster_articles
        )
        domain = classify_domain(combined_text)
        entities = extract_entities(combined_text)

        sources = sorted({a["source"] for a in cluster_articles})
        latest_dt = max(a["published_dt"] for a in cluster_articles)

        # Deterministic cluster ID for idempotent DynamoDB upserts within the day
        normalized_key = f"{date_bucket}:{'-'.join(sorted(list(cluster['_tokens']))[:6])}"
        cluster_id = hashlib.sha1(normalized_key.encode("utf-8")).hexdigest()[:16]

        scored_clusters.append({
            "PK": f"DATE#{date_bucket}",
            "SK": f"CLUSTER#{cluster_id}",
            "GSI1PK": f"DOMAIN#{domain}",
            "GSI1SK": f"VEL#{velocity_score:09.2f}#{cluster_id}",
            "cluster_id": cluster_id,
            "date_bucket": date_bucket,
            "headline": cluster["lead_title"],
            "summary": cluster["lead_summary"][:320],
            "lead_url": cluster["lead_url"],
            "domain": domain,
            "entities": entities,
            "velocity_score": velocity_score,
            "mention_count": len(cluster_articles),
            "source_count": len(sources),
            "sources": sources,
            "effective_age_hours": effective_age,
            "last_seen_utc": latest_dt.isoformat(),
            "updated_at_utc": now_utc.isoformat(),
            "ttl": int(now_utc.timestamp()) + (14 * 86400),  # 14-day retention in Gold table
        })

    scored_clusters.sort(key=lambda c: c["velocity_score"], reverse=True)
    return scored_clusters