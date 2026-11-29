"""Evaluate ML recommendation alignment with the onboarding recommendation preview."""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k
from evaluation.spring_client import SpringMLClient


def post_id(post: Dict[str, Any]) -> int | None:
    value = post.get("postId") or post.get("post_id")
    return int(value) if value else None


def fetch_preview(spring_url: str, user_id: int, preferences: Dict[str, Any],
                  limit: int, token: str | None) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    per_type = {}
    for media_type in ("movie", "tv"):
        response = requests.post(
            f"{spring_url}/api/posts/recommendations/preview",
            params={"mediaType": media_type, "limit": limit},
            json=preferences,
            headers=headers,
            timeout=60,
        )
        response.raise_for_status()
        posts = response.json()
        per_type[media_type] = {
            "ids": [pid for pid in (post_id(p) for p in posts) if pid is not None],
            "posts": posts,
        }
    ordered = per_type["movie"]["ids"] + per_type["tv"]["ids"]
    return {"perType": per_type, "orderedIds": ordered, "uniqueIds": list(dict.fromkeys(ordered))}


def invalidate_ml_cache(ml_url: str, user_id: int, service_token: str) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {service_token}", "X-Service-Role": "SERVICE"}
    response = requests.post(
        f"{ml_url}/api/internal/ml/users/{user_id}/cache/invalidate",
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def fetch_ml_recommendations(ml_url: str, user_id: int, preferences: Dict[str, Any],
                             limit: int, language: str, content_type: str,
                             hybrid: bool = False, strategy: str = "auto") -> Dict[str, Any]:
    payload = {
        "userId": user_id,
        "language": language,
        "contentType": content_type,
        "limit": limit,
        "offset": 0,
        "includeExplanations": True,
        "preferences": preferences,
    }
    if strategy != "auto":
        payload["rankingStrategy"] = strategy
    elif hybrid:
        payload["rankingStrategy"] = "hybrid"
    response = requests.post(f"{ml_url}/recommendations", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def rank_metrics(ml_ids: List[int], preview_ids: List[int], k: int) -> Dict[str, float]:
    reference = set(preview_ids)
    top = ml_ids[:k]
    overlap = [pid for pid in top if pid in reference]
    ideal_hits = min(len(reference), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    dcg = sum(1.0 / np.log2(i + 2) for i, pid in enumerate(top) if pid in reference)
    return {
        "overlapCount": len(overlap),
        "overlapRatio": len(overlap) / max(1, min(k, len(top))),
        "jaccard": len(overlap) / max(1, len(set(top) | reference)),
        "precision@k": precision_at_k(ml_ids, reference, k),
        "recall@k": recall_at_k(ml_ids, reference, k),
        "ndcg@k": ndcg_at_k(ml_ids, reference, k) if idcg == 0 else float(dcg / idcg),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--preferences", required=True, help="JSON file with UserPreferencesDto payload")
    parser.add_argument("--spring-url", default=os.environ.get("SPRING_API_URL", "http://localhost:8080"))
    parser.add_argument("--ml-url", default=os.environ.get("ML_MODEL_URL", "http://localhost:5000"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--ml-limit", type=int, default=None,
                        help="ML request/candidate depth; defaults to --limit")
    parser.add_argument("--invalidate-cache", action="store_true",
                        help="Invalidate the ML pool/cache before comparing (default: compare warm state)")
    parser.add_argument("--hybrid", action="store_true",
                        help="Use the Hybrid (preview-constrained) ranking strategy")
    parser.add_argument("--strategy", choices=("auto", "hybrid", "ml"), default="auto",
                        help="Ranking strategy sent to the ML service (default: auto stage gate)")
    parser.add_argument("--content-type", choices=("posts", "trailers"), default="posts")
    parser.add_argument("--language", default="en")
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ml_limit = args.ml_limit or args.limit
    service_token = os.environ.get("SERVICE_AUTH_TOKEN", "")
    user_token = os.environ.get("USER_AUTH_TOKEN", "")
    if not service_token:
        print("SERVICE_AUTH_TOKEN is required", file=sys.stderr)
        return 2

    with open(args.preferences, encoding="utf-8") as handle:
        preferences = json.load(handle)

    spring = SpringMLClient(base_url=args.spring_url, auth_token=service_token)
    connectivity, connectivity_detail = spring.check_connectivity()
    auth_ok, auth_detail = spring.check_auth(args.user_id)
    vector = spring.get_user_vector(args.user_id)
    vector_norm = float(np.linalg.norm(vector)) if vector is not None else 0.0
    vector_nonzero_dims = int(np.count_nonzero(np.abs(vector) > 1e-4)) if vector is not None else 0

    preview = fetch_preview(args.spring_url, args.user_id, preferences, args.limit, user_token or None)
    invalidation = (invalidate_ml_cache(args.ml_url, args.user_id, service_token)
                    if args.invalidate_cache else {"skipped": True})
    ml = fetch_ml_recommendations(args.ml_url, args.user_id, preferences, ml_limit,
                                  args.language, args.content_type,
                                  hybrid=args.hybrid, strategy=args.strategy)
    try:
        telemetry = requests.get(f"{args.ml_url}/health/recommendations", timeout=10).json()
    except Exception as telemetry_error:
        telemetry = {"error": str(telemetry_error)}
    ml_ids = [int(pid) for pid in ml.get("postIds", [])]
    ml_scores = [float(score) for score in ml.get("scores", [])]
    top_n = args.limit
    zero_score_top_n = sum(1 for score in ml_scores[:top_n] if score == 0.0)
    score_stddev = float(np.std(ml_scores[:top_n])) if ml_scores else 0.0

    report = {
        "userId": args.user_id,
        "limit": args.limit,
        "mlLimit": ml_limit,
        "contentType": args.content_type,
        "environment": {
            "springUrl": args.spring_url,
            "mlUrl": args.ml_url,
            "springConnectivity": connectivity_detail if not connectivity else "ok",
            "serviceAuth": auth_detail if not auth_ok else "ok",
        },
        "preferences": preferences,
        "userVector": {
            "present": vector is not None,
            "dimension": int(vector.size) if vector is not None else 0,
            "norm": vector_norm,
            "nonZero": vector_norm > 1e-6,
            "nonZeroDims": vector_nonzero_dims,
            "degenerate": vector_nonzero_dims < 8,
        },
        "cacheInvalidation": invalidation,
        "preview": {
            "movieIds": preview["perType"]["movie"]["ids"],
            "tvIds": preview["perType"]["tv"]["ids"],
            "combinedIds": preview["uniqueIds"],
            "movieCount": len(preview["perType"]["movie"]["ids"]),
            "tvCount": len(preview["perType"]["tv"]["ids"]),
        },
        "engine": {
            "rankingStrategy": ml.get("rankingStrategy", args.strategy),
            "stageGate": ml.get("stageGate"),
            "fallback": ml.get("fallback"),
            "supplyShortfall": ml.get("supplyShortfall"),
            "candidateDepth": ml.get("candidateDepth"),
            "eligibleDepth": ml.get("eligibleDepth"),
            "totalReturned": len(ml_ids),
            "postIds": ml_ids[:max(args.limit, 20)],
            "scores": ml_scores[:max(args.limit, 20)],
            "zeroScoreInTopN": zero_score_top_n,
            "scoreStdDevTopN": score_stddev,
            "error": ml.get("error"),
            "message": ml.get("message"),
            "processingTime": ml.get("processingTime"),
        },
        "metrics": {
            f"k={args.limit}": rank_metrics(ml_ids, preview["uniqueIds"], args.limit),
            "k=min(5,limit)": rank_metrics(ml_ids, preview["uniqueIds"], min(5, args.limit)),
            "perType": {
                "movie": rank_metrics(ml_ids, preview["perType"]["movie"]["ids"], args.limit),
                "tv": rank_metrics(ml_ids, preview["perType"]["tv"]["ids"], args.limit),
            },
        },
        "health": {
            "vectorDegenerate": vector_nonzero_dims < 8,
            "zeroScoreInTopN": zero_score_top_n > 0,
            "previewEmpty": len(preview["uniqueIds"]) == 0,
            "engineEmpty": len(ml_ids) == 0,
            "previewSupply": {"movie": len(preview["perType"]["movie"]["ids"]),
                              "tv": len(preview["perType"]["tv"]["ids"])},
            "engineSupply": len(ml_ids),
            "stageGatePassed": bool((ml.get("stageGate") or {}).get("passed")),
            "fallbackUsed": bool(ml.get("fallback")),
            "supplyShortfall": bool(ml.get("supplyShortfall")),
            "runtimeTelemetry": telemetry.get("recommendations", telemetry),
        },
    }

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
