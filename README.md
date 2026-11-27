# Recommendation System Microservices

A scalable recommendation system built with microservices architecture, featuring optional social context integration in the core service.

## 🏗️ Architecture Overview

This repository contains a recommendation system divided into two specialized microservices:

1. **Core Recommendations Service** (Port 5000) - Pure ML recommendations using Two-Tower model, with optional in-core social context integration
2. **Comment Analysis Service** (Port 8082) - BERT sentiment analysis and text processing

> The former Social Recommendations Service (port 8081) has been retired. Social functionality is now integrated into the core service behind feature flags (default off).

## 📁 Repository Structure

```
RecommendationMLModel/
├── services/                          # Microservices
│   ├── core-recommendations/          # Core ML recommendations
│   │   ├── core_recommendations_service.py
│   │   └── requirements.txt
│   └── comment-analysis/              # Comment sentiment analysis
│       ├── comment_analysis_service.py
│       ├── bert_sentiment_service.py.legacy
│       └── requirements.txt
├── shared/                            # Shared components
│   ├── components/                    # Reusable components
│   │   ├── VectorScorer.py            # NumPy cosine similarity scoring
│   │   ├── MetadataEnhancer.py       # Metadata enhancement
│   │   ├── MockRedis.py              # Redis mock for testing
│   │   ├── ContentFilter.py          # Content filtering
│   │   ├── SocialSignalProcessor.py  # Social signal processing
│   │   └── SocialContextProcessor.py # In-core social context blending
│   └── utils/                         # Shared utilities
├── deployment/                        # Deployment configurations
│   ├── docker/                        # Docker configurations
│   │   ├── docker-compose.microservices.yml
│   │   ├── Dockerfile.core-recommendations
│   │   ├── Dockerfile.comment-analysis
│   │   └── nginx/                     # Load balancer config
│   └── kubernetes/                    # Kubernetes manifests
│       ├── core-recommendations-deployment.yaml
│       └── comment-analysis-deployment.yaml
├── scripts/                           # Utility scripts
│   ├── start_microservices.sh        # Start all services
│   ├── stop_microservices.sh         # Stop all services
│   └── start_bert_service.sh         # Legacy BERT service
├── docs/                              # Documentation
│   ├── MICROSERVICES_README.md       # Detailed microservices guide
│   ├── SENTIMENT_ANALYSIS_README.md  # Sentiment analysis docs
│   └── recommendation-system-spec.md # System specifications
├── logs/                              # Service logs
├── .env.microservices                # Environment configuration
└── README.md                         # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Redis
- Docker (optional)
- 4GB+ RAM (for BERT model)

### Local Development

1. **Clone and Setup**:
   ```bash
   git clone <repository-url>
   cd RecommendationMLModel
   cp .env.microservices .env
   ```

2. **Start Redis**:
   ```bash
   # macOS
   brew services start redis
   
   # Linux
   sudo systemctl start redis
   
   # Docker
   docker run -d -p 6379:6379 redis:7-alpine
   ```

3. **Start All Services**:
   ```bash
   chmod +x scripts/start_microservices.sh
   ./scripts/start_microservices.sh
   ```

4. **Verify Services**:
   ```bash
   curl http://localhost:5000/health  # Core Recommendations
   curl http://localhost:8082/health  # Comment Analysis
   ```

### Docker Deployment

```bash
cd deployment/docker
docker-compose -f docker-compose.microservices.yml up --build
```

## 📊 Service Details

### Core Recommendations Service (Port 5000)

**Purpose**: Pure ML recommendations using Two-Tower neural network model.

**Key Features**:
- Two-Tower model for user-post similarity
- Candidate fetching and scoring
- Metadata enhancement
- Redis caching for vectors
- Optional in-core social context integration (feature-flagged, default off)
- Inter-service communication

**API Endpoints**:
- `POST /recommendations` - Get recommendations (social context applied when enabled server-side)
- `POST /recommendations/posts` - Get post recommendations
- `POST /recommendations/trailers` - Get trailer recommendations
- `POST /interactions` - Record user interactions (RL learning)
- `GET /health` - Health check
- `GET /stats` - Service statistics (includes `socialContext` stats)

### Comment Analysis Service (Port 8082)

**Purpose**: BERT-based sentiment analysis and text processing.

**Key Features**:
- BERT multilingual sentiment analysis
- Toxicity detection
- Batch processing
- Post-level sentiment aggregation
- GPU support for inference

**API Endpoints**:
- `POST /analyze` - Analyze single text
- `POST /analyze/batch` - Batch text analysis
- `GET /comments/posts/{postId}/sentiment` - Post sentiment summary
- `POST /comments/sentiment/batch` - Batch post sentiment

### Social Context Integration (in Core)

**Purpose**: Optional social enhancement built into the core service, feature-flagged and default OFF. There is no separate social microservice.

**Key Features**:
- Batched social context fetch from Spring: `GET /api/internal/ml/users/{userId}/social-context?contentType=POSTS&limit=40&days=30` (SERVICE role), returning a 64-d followed-user `socialVector`, `confidence`, `friendCount`, and per-post friend engagement candidates
- Social vector blended into the user vector (weight capped by `SOCIAL_VECTOR_MAX_WEIGHT=0.35`, minimum `SOCIAL_MIN_FRIENDS=3`)
- Friend-engaged candidates injected before scoring (cap `SOCIAL_CANDIDATE_RATIO=0.2`, shown-filtered)
- Capped behavioral boost in MetadataEnhancer (`SOCIAL_BOOST_ENABLED`, `SOCIAL_BOOST_CAP=0.10`)
- Consecutive-social diversity cap (`SOCIAL_DIVERSITY_MAX_CONSECUTIVE=2`)
- "Liked by people you follow" explanation factors plus a `socialContext` response/stats block
- Shared module: `shared/components/SocialContextProcessor.py`

**Feature Flags** (both default `false`):
- `SOCIAL_CONTEXT_ENABLED`
- `SOCIAL_BOOST_ENABLED`

Who-to-follow user suggestions are handled by the REST API (separate repo) at `GET /api/users/{userId}/following/recommendations`, not by the ML services.

## 🔗 Enhanced Social Features

Social features are integrated into the core service and gated by `SOCIAL_CONTEXT_ENABLED` / `SOCIAL_BOOST_ENABLED` (both default off):

1. **Social Vector Blending**: Followed-user taste vector blended into the user vector, scaled by confidence and capped by `SOCIAL_VECTOR_MAX_WEIGHT`
2. **Social Candidate Generation**: Friend-engaged posts injected into the candidate pool before scoring (shown-filtered, ratio-capped)
3. **Behavioral Boost**: Capped social boost applied in MetadataEnhancer when `SOCIAL_BOOST_ENABLED=true`
4. **Diversity & Explanations**: Consecutive-social diversity cap plus "Liked by people you follow" explanation factors

## 🔄 Request Flow Examples

### Standard Recommendations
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

### Comment Sentiment Analysis
```bash
curl -X POST http://localhost:8082/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This is a great post! I love it."
  }'
```

## ⚙️ Configuration

### Environment Variables

Key configuration options in `.env.microservices`:

```bash
# Service Ports
CORE_SERVICE_PORT=5000
COMMENT_SERVICE_PORT=8082

# Service URLs
SPRING_API_URL=http://localhost:8080
COMMENT_SERVICE_URL=http://localhost:8082

# Social Context (in core, default OFF)
SOCIAL_CONTEXT_ENABLED=false
SOCIAL_BOOST_ENABLED=false
SOCIAL_VECTOR_MAX_WEIGHT=0.35
SOCIAL_MIN_FRIENDS=3
SOCIAL_CANDIDATE_RATIO=0.2
SOCIAL_BOOST_CAP=0.10
SOCIAL_DIVERSITY_MAX_CONSECUTIVE=2

# ML Model
USER_FEATURE_DIM=64
EMBEDDING_DIM=32

# Cache Configuration
REDIS_HOST=localhost
CACHE_TTL=1800
```

## 🐳 Docker Configuration

The system includes comprehensive Docker support:

- **Individual Dockerfiles** for each service
- **Docker Compose** for orchestration
- **Nginx** load balancer configuration
- **Redis** for caching
- **Health checks** and monitoring

### Build and Deploy
```bash
# Build all services
cd deployment/docker
docker-compose -f docker-compose.microservices.yml build

# Start all services
docker-compose -f docker-compose.microservices.yml up

# Scale specific service
docker-compose -f docker-compose.microservices.yml up --scale core-recommendations=3
```

## ☸️ Kubernetes Deployment

Kubernetes manifests are provided for production deployment:

```bash
# Deploy all services
kubectl apply -f deployment/kubernetes/

# Check deployments
kubectl get deployments
kubectl get services
kubectl get pods
```

## 📈 Monitoring and Health

### Health Checks

Each service provides health endpoints:
- Core: `GET /health` - Checks model loading and Redis connectivity
- Comment: `GET /health` - Checks BERT model and cache status

### Logging

Structured logging includes:
- Request/response tracking
- Service communication events
- Error details and stack traces
- Performance metrics

### Metrics

Services expose metrics for:
- Request rates and response times
- Cache hit/miss ratios
- Model inference times
- Inter-service communication latency

## 🔧 Development

### Adding New Features

1. **Shared Components**: Add reusable code to `shared/components/`
2. **Service-Specific**: Add to appropriate service directory
3. **Dependencies**: Update service `requirements.txt`
4. **Configuration**: Add environment variables to `.env.microservices`
5. **Documentation**: Update relevant docs

### Testing

```bash
# From the repo root, install dev/test dependencies (includes redis for the RL tests)
pip install -r requirements-dev.txt

# torch is a separate CPU-wheel install, matching the core service Dockerfile:
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.1.0

# Run the focused feedback regressions
python3 test_not_interested_feedback.py

# Run the RL integration smoke script
python3 test_rl_integration.py

# Install dependencies for each service when running them individually
cd services/core-recommendations && pip install -r requirements.txt
cd ../comment-analysis && pip install -r requirements.txt
```

## 🛠️ Troubleshooting

### Common Issues

1. **Service Communication Failures**:
   - Check service URLs in environment variables
   - Verify all services are running: `./scripts/start_microservices.sh`
   - Test connectivity: `curl http://localhost:PORT/health`

2. **BERT Model Loading**:
   - Ensure 4GB+ RAM available
   - Check model cache directory permissions
   - Verify transformers library version

3. **Redis Connection**:
   - Start Redis: `redis-server`
   - Test connection: `redis-cli ping`
   - Check Redis configuration in `.env`

4. **Import Errors**:
   - Verify shared components path in service files
   - Check Python path configuration
   - Ensure all dependencies installed

### Debug Commands

```bash
# Check service status
curl http://localhost:5000/health
curl http://localhost:8082/health

# View logs
tail -f logs/core-recommendations.log
tail -f logs/comment-analysis.log

# Test basic functionality
curl -X POST http://localhost:5000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"userId": "test", "limit": 5}'
```

## 📚 Documentation

- **[Microservices Guide](docs/MICROSERVICES_README.md)** - Detailed architecture documentation
- **[Sentiment Analysis](docs/SENTIMENT_ANALYSIS_README.md)** - Comment analysis details
- **[System Specifications](docs/recommendation-system-spec.md)** - Technical specifications

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/new-feature`
3. Make changes and test locally
4. Update documentation as needed
5. Submit pull request

### Code Standards

- Follow PEP 8 for Python code
- Use type hints for function signatures
- Add docstrings for public methods
- Include error handling and logging
- Write tests for new features

## 📄 License

[Your License Here]

## 🆘 Support

For issues and questions:
- Check the troubleshooting section above
- Review service logs in `logs/` directory
- Open an issue on GitHub
- Contact the development team

---

This microservices architecture provides a scalable, maintainable foundation for the recommendation system with optional in-core social context integration.