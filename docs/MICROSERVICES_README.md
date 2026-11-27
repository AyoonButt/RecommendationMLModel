# Recommendation System Microservices Architecture

This document describes the 2-microservice architecture for the recommendation system with optional in-core social context integration.

## Architecture Overview

The recommendation system has been refactored from a monolithic service into two specialized microservices:

1. **Core Recommendations Service** (Port 5000) - Pure ML recommendations using Two-Tower model, with optional in-core social context integration
2. **Comment Analysis Service** (Port 8082) - BERT sentiment analysis and text processing

> The former Social Recommendations Service (port 8081) has been retired. Social functionality is now integrated into the core service behind feature flags (default off).

## Services Detail

### 1. Core Recommendations Service (Port 5000)

**Responsibilities:**
- Pure ML recommendations using Two-Tower model
- Candidate fetching and base scoring
- User/post vector management and caching
- Metadata enhancement
- Optional in-core social context integration (feature-flagged, default off)

**Key Features:**
- Two-Tower neural network for user-post similarity
- Redis caching for user/post vectors
- Metadata-enhanced scoring
- Inter-service communication with the comment service and Spring API
- Cursor-based pagination support

**API Endpoints:**
```
POST /recommendations - Get recommendations (social context applied when enabled server-side)
POST /recommendations/posts - Get post recommendations  
POST /recommendations/trailers - Get trailer recommendations
POST /interactions - Record user interactions (RL learning)
GET /health - Health check
GET /stats - Service statistics (includes socialContext stats)
```

**Environment Variables:**
```
PORT=5000
SPRING_API_URL=http://localhost:8080
COMMENT_SERVICE_URL=http://localhost:8082
REDIS_HOST=localhost
REDIS_PORT=6379
USER_FEATURE_DIM=64
EMBEDDING_DIM=32
SOCIAL_CONTEXT_ENABLED=false
SOCIAL_BOOST_ENABLED=false
```

### 2. Comment Analysis Service (Port 8082)

**Responsibilities:**
- BERT-based sentiment analysis for comments and posts
- Text toxicity detection and content analysis
- Batch processing of sentiment analysis requests
- Comment aggregation and sentiment scoring
- Caching of analysis results

**Key Features:**
- BERT multilingual sentiment analysis
- Toxicity and hate speech detection
- Spam detection using pattern matching
- Batch processing capabilities
- LRU caching for performance
- GPU support for BERT inference

**API Endpoints:**
```
POST /analyze - Analyze single text sentiment
POST /analyze/batch - Batch text sentiment analysis
GET /comments/posts/{postId}/sentiment - Get post sentiment summary
POST /comments/posts/{postId}/analyze - Detailed comment analysis
POST /comments/sentiment/batch - Batch post sentiment analysis
POST /cache/clear - Clear analysis cache
GET /health - Health check
GET /stats - Service statistics
```

**Environment Variables:**
```
PORT=8082
BERT_MODEL=nlptown/bert-base-multilingual-uncased-sentiment
SENTIMENT_CACHE_SIZE=2000
CACHE_TTL=7200
SPRING_API_URL=http://localhost:8080
```

### Social Context Integration (in Core)

Social functionality is integrated into the core service (no separate social microservice), feature-flagged and default OFF.

**Responsibilities:**
- Fetch batched followed-user social context from the Spring API (SERVICE role):
  `GET /api/internal/ml/users/{userId}/social-context?contentType=POSTS&limit=40&days=30`
  returning a 64-d `socialVector`, `confidence`, `friendCount`, and per-post friend engagement candidates
- Blend the social vector into the user vector (weight capped by `SOCIAL_VECTOR_MAX_WEIGHT=0.35`, minimum `SOCIAL_MIN_FRIENDS=3`)
- Inject friend-engaged candidates before scoring (cap `SOCIAL_CANDIDATE_RATIO=0.2`, shown-filtered)
- Apply a capped behavioral boost in MetadataEnhancer (`SOCIAL_BOOST_ENABLED`, `SOCIAL_BOOST_CAP=0.10`)
- Enforce a consecutive-social diversity cap (`SOCIAL_DIVERSITY_MAX_CONSECUTIVE=2`)
- Add "Liked by people you follow" explanation factors and a `socialContext` response/stats block

**Shared Module:** `shared/components/SocialContextProcessor.py`

**Environment Variables (core service):**
```
SOCIAL_CONTEXT_ENABLED=false
SOCIAL_BOOST_ENABLED=false
SOCIAL_VECTOR_MAX_WEIGHT=0.35
SOCIAL_MIN_FRIENDS=3
SOCIAL_CANDIDATE_RATIO=0.2
SOCIAL_BOOST_CAP=0.10
SOCIAL_DIVERSITY_MAX_CONSECUTIVE=2
```

Who-to-follow user suggestions are handled by the REST API (separate repo) at `GET /api/users/{userId}/following/recommendations` (scored using mutual connections, Jaccard similarity, taste-vector cosine, genre overlap, recency, and popularity, with cursor paging), not by the ML services.

## Enhanced Social Features

Social features run inside the core service when `SOCIAL_CONTEXT_ENABLED=true` (default `false`):

1. **Social Vector Blending**: The followed-user taste vector from the Spring social-context endpoint is blended into the user vector, scaled by confidence and capped by `SOCIAL_VECTOR_MAX_WEIGHT`.

2. **Social Candidate Generation**: Posts that followed users engaged with are injected into the candidate pool before scoring (shown-filtered, capped by `SOCIAL_CANDIDATE_RATIO`).

3. **Behavioral Boost**: A capped social boost is applied in MetadataEnhancer when `SOCIAL_BOOST_ENABLED=true` (default `false`, cap `SOCIAL_BOOST_CAP=0.10`).

4. **Diversity & Explanations**: A consecutive-social diversity cap (`SOCIAL_DIVERSITY_MAX_CONSECUTIVE=2`) limits runs of socially boosted items, and explanations include "Liked by people you follow" factors.

## Service Communication

### Request Flow

1. **Standard Recommendations**:
   ```
   Client → Core Service → [Candidate Fetch] → [ML Scoring] → Response
   ```

2. **Social-Enhanced Recommendations** (when `SOCIAL_CONTEXT_ENABLED=true`):
   ```
   Client → Core Service → [Spring Social-Context Fetch] → [Vector Blend + Candidate Injection] → [ML Scoring] → Response
   ```

### Inter-Service Communication

Services communicate via HTTP REST APIs with:
- **Timeout handling**: 10-30 second timeouts depending on service
- **Fallback mechanisms**: Graceful degradation when services are unavailable
- **Error propagation**: Clear error messages between services
- **Circuit breaker pattern**: Prevents cascade failures

## Deployment Options

### Local Development

1. **Using Scripts**:
   ```bash
   # Start all services
   ./start_microservices.sh
   
   # Stop all services
   ./stop_microservices.sh
   ```

2. **Manual Start**:
   ```bash
   # Copy environment variables
   cp .env.microservices .env
   
   # Start Redis
   redis-server
   
   # Start services (in separate terminals)
   python comment_analysis_service.py
   python core_recommendations_service.py
   ```

### Docker Deployment

```bash
# Build and start all services
docker-compose -f docker-compose.microservices.yml up --build

# Start specific service
docker-compose -f docker-compose.microservices.yml up core-recommendations

# Scale services
docker-compose -f docker-compose.microservices.yml up --scale core-recommendations=2
```

### Production Deployment

For production, consider:
- **Container orchestration**: Kubernetes or Docker Swarm
- **Load balancing**: Nginx or cloud load balancers
- **Service discovery**: Consul, etcd, or cloud-native solutions
- **Monitoring**: Prometheus, Grafana, and distributed tracing
- **Secrets management**: Vault or cloud secrets services

## Monitoring and Health Checks

### Health Endpoints

Each service provides health checks at `/health`:
- **Core Service**: Checks model loading and Redis connectivity
- **Comment Service**: Checks BERT model availability and cache status

### Metrics

Services expose metrics for:
- Request rates and response times
- Cache hit/miss ratios
- Model inference times
- Inter-service communication latency
- Error rates and types

### Logging

Structured JSON logging includes:
- Request/response tracking
- Service communication events
- Error details and stack traces
- Performance metrics
- User interaction events

## Configuration Management

### Environment Variables

All services use environment variables for configuration:
- **Service URLs**: For inter-service communication
- **Cache settings**: TTL, size limits, Redis configuration
- **Model parameters**: Dimensions, paths, weights
- **Feature flags**: Enable/disable social features

### Secrets

Sensitive configuration:
- Redis passwords
- API keys
- SSL certificates
- Database credentials

## Security Considerations

### Inter-Service Communication

- **Network isolation**: Services run in isolated networks
- **Service authentication**: API keys or mutual TLS
- **Request validation**: Input sanitization and validation
- **Rate limiting**: Prevent abuse and cascade failures

### Data Protection

- **Input sanitization**: Prevent injection attacks
- **Output encoding**: Safe data transmission
- **Sensitive data**: Proper handling of user data
- **Audit logging**: Track all data access and modifications

## Performance Optimization

### Caching Strategy

- **Redis**: User/post vectors, sentiment analysis results
- **Service-level caching**: Candidate pools, metadata
- **TTL management**: Different cache lifetimes based on data type
- **Cache invalidation**: Smart invalidation on user interactions

### Scaling Recommendations

- **Horizontal scaling**: Multiple instances of each service
- **Load balancing**: Distribute requests across instances
- **Database optimization**: Indexed queries, connection pooling
- **Async processing**: Background jobs for heavy computations

## Migration Guide

### From Monolithic to Microservices

1. **Preparation**:
   - Set up Redis instance
   - Prepare environment variables
   - Build Docker images

2. **Gradual Migration**:
   - Start with comment analysis service
   - Switch core service last

3. **Testing**:
   - A/B test microservices vs monolith
   - Monitor performance metrics
   - Validate recommendation quality

4. **Rollback Plan**:
   - Keep monolithic service available
   - Database compatibility maintained
   - Quick switch capability

## API Examples

### Get Standard Recommendations

```bash
curl -X POST http://localhost:5000/recommendations \
  -H "Content-Type: application/json" \
  -d '{
    "userId": "12345",
    "contentType": "posts",
    "limit": 20
  }'
```

Social enhancement is controlled server-side via `SOCIAL_CONTEXT_ENABLED` / `SOCIAL_BOOST_ENABLED` (default off); there are no per-request social parameters.

### Analyze Comment Sentiment

```bash
curl -X POST http://localhost:8082/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This is a great post! I love it."
  }'
```

## Troubleshooting

### Common Issues

1. **Service Communication Failures**:
   - Check service URLs in environment variables
   - Verify services are running and healthy
   - Check network connectivity between containers

2. **BERT Model Loading Issues**:
   - Ensure sufficient memory (4GB+ recommended)
   - Check Transformers library version
   - Verify model cache directory permissions

3. **Redis Connection Issues**:
   - Verify Redis is running
   - Check Redis host/port configuration
   - Test connection with redis-cli

4. **Performance Issues**:
   - Monitor cache hit rates
   - Check service response times
   - Scale bottleneck services

### Debug Commands

```bash
# Check service health
curl http://localhost:5000/health
curl http://localhost:8082/health  

# Check service stats
curl http://localhost:5000/stats
curl http://localhost:8082/stats

# Test Redis connection
redis-cli ping

# Check service logs
tail -f logs/core-recommendations.log
tail -f logs/comment-analysis.log

# Test service communication
curl -X POST http://localhost:5000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"userId": "test", "limit": 5}'
```

## Contributing

### Development Setup

1. Clone repository and install dependencies
2. Copy `.env.microservices` to `.env`  
3. Start Redis: `redis-server`
4. Start services: `./start_microservices.sh`
5. Run tests: `pytest tests/`

### Code Standards

- Follow PEP 8 for Python code
- Use type hints for function signatures
- Add docstrings for all public methods
- Include error handling and logging
- Write unit tests for new features

### Service Dependencies

- **Core Service**: VectorScorer, MetadataEnhancer, MockRedis, SocialContextProcessor
- **Comment Service**: Transformers, torch, flask

This architecture provides a scalable, maintainable foundation for the recommendation system with optional in-core social context integration.