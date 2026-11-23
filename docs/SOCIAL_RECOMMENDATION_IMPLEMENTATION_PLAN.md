# Social Recommendation Implementation Plan

Status: Implemented  
Scope: `REST-API` + `RecommendationMLModel`  
Goal: support recommendations based on what a user's friends like or have seen, improve who-to-follow suggestions, and retire the old social microservice after the replacement was validated.

Note: Section 1 records the original pre-change state. Workstreams 2 and 3 are complete; offline evaluation and staged rollout remain deployment steps.

## 1. Current state

### 1.1 `RecommendationMLModel`

- The social microservice (`services/social-recommendations/`) produces **post** recommendations, not user suggestions.
- It is off the default hot path: `enableSocial` defaults to `false` in `services/core-recommendations/core_recommendations_service.py:495`.
- When enabled, it only updates scores after top-k selection (`core_recommendations_service.py:1369-1400`) and cannot change recall or order.
- Followed-user data is fetched from Spring endpoints at `services/social-recommendations/social_recommendations_service.py:412-429` and `:446-492`.
- Follow/unfollow events are classified with weights but only logged and used for local cache invalidation (`:306-353`).
- Core `/interactions` requires `postId`, so user-to-user follow events cannot enter that path (`core_recommendations_service.py:1445-1450`).
- RL rewards do not include `follow`/`unfollow` (`services/rl-agent/RLRewardEngineer.py:85-100`).

### 1.2 `REST-API`

- A who-to-follow endpoint exists: `GET /api/users/{userId}/following/recommendations` in `postgres/src/main/kotlin/com/api/postgres/controllers/UserFollowingController.kt:304-328`.
- It delegates to `services/UserFollowing.kt:200-227` and `repositories/user/UserFollowingRepository.kt:122-163`.
- The current query is a simple 2-hop graph query:
  - connections = users the target follows or who follow the target;
  - candidates = users those connections follow;
  - exclusions = self and already-followed;
  - ranking = `COUNT(DISTINCT mutual_connection_count)` only.
- Follow/unfollow writes are persisted to `user_following` (`services/UserFollowing.kt:28-69`, `174-198`) but do not publish events, update social metrics/vectors, or invalidate suggestion caches.
- Social-vector infrastructure exists but is unreliable:
  - `SocialVectorService.kt:39-56` creates 512-d vectors while `VectorService.kt:26-28` and `user_vectors` use 64-d vectors.
  - `EnhancedUserVectorService.kt:311-342` queries `user_social_metrics`, but no current code persists that table.
  - `SocialInfluenceController.kt:381-487` and `:492-599` are N+1-heavy and feed the ML social service.

## 2. Ownership

- **REST API owns** the follow graph, follow-suggestion eligibility, social metrics/vectors, and internal ML data contracts.
- **ML repo owns** content retrieval/ranking using social context.
- The old social microservice is not the long-term home for either feature.

## 3. Workstream 1 — Improve who-to-follow in REST API

### 3.1 Baseline and instrumentation

- Add metrics for:
  - acceptance@K;
  - impression → follow rate;
  - unfollow-within-7-days;
  - suggestion diversity;
  - cold-start coverage.
- Log a reason/source for each suggested user.

### 3.2 Fix the social/vector foundation

- Standardize all user/social vectors to 64 dimensions:
  - change `SocialVectorService.kt:39-56`;
  - verify `EnhancedUserVectorService.kt:22-26`, `:241-250`, `:264-265`.
- Persist computed `SocialMetricsResult` into `user_social_metrics`, or stop querying it.
- Derive `influenceWeight` from real `interactionStrength` and `preferenceAlignment` instead of the string fallback at `SocialInfluenceController.kt:415-420`.
- Inject `UserFollowing` into `SocialInfluenceController` instead of manually instantiating it at `:405`.

### 3.3 Upgrade the follow-suggestion query

Extend `UserFollowingRepository.kt:122-163` with:

- mutual-edge count and Jaccard similarity over follower/following sets;
- recency decay on follows/interactions;
- 64-d user-vector cosine similarity using `user_vectors`;
- genre overlap via `repositories/user/UserGenresRepository.kt:27-34`;
- candidate popularity/stability features;
- deterministic tie-break: `score DESC, candidate_user_id ASC`;
- exclusions for self, already-followed, private, and blocked/muted where available;
- cursor pagination instead of raw `LIMIT`.

### 3.4 API and cache changes

- Clamp `limit`; add `cursor` and `nextCursor`.
- Return per-candidate reasons:
  - `mutualCount`
  - `tasteSimilarity`
  - `genreOverlap`
  - `reason`
- Cache suggestions with a short TTL.
- Invalidate follow-suggestion caches on `follow`, `unfollow`, and batch operations in `UserFollowing.kt:28-69`, `174-198`.

### 3.5 Tests and rollout

- Add tests for:
  - self exclusion;
  - already-followed exclusion;
  - deterministic ordering;
  - pagination;
  - cache invalidation;
  - cold-start fallback;
  - genre/vector signals absent.
- Rollout: shadow → internal → 5% → 25% → 100%.
- Compare acceptance@K against the current 2-hop baseline.

## 4. Workstream 2 — Social-aware content ranking in ML core

### 4.1 Replace broken social contracts with one batched endpoint

Add or extend the REST internal endpoint:

```http
GET /api/internal/ml/users/{userId}/social-context?contentType=POSTS&limit=40
```

Response contract:

```json
{
  "socialVector": [0.01, 0.02],
  "confidence": 0.72,
  "friendCount": 18,
  "candidates": [
    {
      "postId": 123,
      "vector": [0.02, 0.03],
      "friendLikeCount": 3,
      "friendSaveCount": 1,
      "friendViewCount": 5,
      "maxAlignment": 0.81,
      "sourceUserIds": [11, 27],
      "lastInteractionAt": "2026-11-20T10:00:00Z"
    }
  ],
  "computedAt": "2026-11-22T09:00:00Z"
}
```

Requirements:

- one batched DB query across followed users;
- 64-d vectors only;
- only interactions before request time;
- exclude the target user's own interactions;
- aggregate per post and expose only a few `sourceUserIds`;
- no TMDB metadata in social score features;
- add/repair the missing `/api/social/users/{id}/posts/{postId}/interaction` contract currently called at `social_recommendations_service.py:579`.

### 4.2 Core client and vector blend

In `services/core-recommendations/core_recommendations_service.py`:

- add a social-context fetch alongside user-vector/pool fetch at `:542-548`;
- compute `u_social` from followed-user vectors weighted by affinity and recency;
- blend: `u_final = normalize((1 - β) * u_self + β * u_social)`;
- cap `β` around `0.35`;
- fall back to `u_self` when friend count is low or the call fails;
- pass `u_final` into `_score_candidates` at `:611-616`.

### 4.3 Candidate injection

- Merge friend-interacted post vectors at `core_recommendations_service.py:586-591`.
- Apply `pool_cache.filter_shown` to injected IDs because the existing filter at `:1025` runs earlier.
- Cap social candidates to about 20% of the candidate pool.
- Preserve `nextCursor`, `hasMore`, and pagination semantics.

### 4.4 Ranking, guardrails, and explanations

- Add a capped social boost in `shared/components/MetadataEnhancer.py:288-305`, before the 60/40 heuristic blend.
- Extend `apply_diversity_reranking` at `MetadataEnhancer.py:640-687` to cap consecutive friend-sourced posts.
- Keep eligibility filtering and diversity reranking unchanged otherwise.
- Add “liked by people you follow” explanations through `_generate_explanations` at `core_recommendations_service.py:1291-1367`.
- Add response metadata such as `socialContextApplied`, `socialCandidateCount`, and `friendCount`.

### 4.5 Offline evaluation

Variants:

1. baseline;
2. social boost only;
3. social vector only;
4. social vector + candidate injection.

Metrics:

- NDCG@20;
- save/like/watch-time rate;
- Recall@20 of friend-positive held-out items;
- p95 latency;
- API calls per request;
- diversity;
- low-friend user performance;
- timestamp-leakage check.

## 5. Workstream 3 — Retire the old social microservice (completed)

### 5.1 Audit result

- Local app/client audit found no calls to `/recommendations/social`, `enableSocial=true`, or `/social/*`.
- No external client dependency on:
  - `/social/enhance`
  - `/social/recommendations`
  - `/social/following/{id}/influence`
  - `/social/interactions/update`
  - `/social/stats`
- Replacement social-context endpoint is implemented in the REST API and consumed by the core service.

### 5.2 Removal checklist

- Deleted `services/social-recommendations/`.
- Deleted `deployment/docker/Dockerfile.social-recommendations`.
- Removed core wiring from `core_recommendations_service.py`.
- Removed compose, nginx, CI, and startup/stop script references.
- Updated docs and health checks.
- Content-rec evaluation and staged rollout remain deployment steps.

## 6. Sequencing

1. **Phase 0:** baseline both features; fix 64/512 vector mismatch.
2. **Phase 1:** REST social-context endpoint and follow-suggestion query upgrade.
3. **Phase 2:** core vector blend and candidate injection; follow-suggestion rollout.
4. **Phase 3:** offline evaluation and A/B testing.
5. **Phase 4:** retire the social microservice after audit (completed).
