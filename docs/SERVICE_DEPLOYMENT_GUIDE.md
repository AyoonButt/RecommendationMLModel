# Service Deployment Guide 🚀

This guide explains how to run the recommendation system microservices and the complete system architecture.

## 🏗️ System Architecture

```mermaid
graph TB
    A[Client] --> B[Spring API :8080]
    B --> C[Core Recommendations :5000]
    C --> E[Comment Analysis :8082]
    B --> D[Social Context API]
    
    C --> F[RL Agent Embedded]
    F --> G[MetadataEnhancer]
    F --> H[RewardEngineer]
    F --> I[StateBuilder]
    
    C --> J[Two-Tower Model]
    C --> K[Redis Cache]
    E --> L[BERT Service]
    
    B --> M[PostgreSQL Database]
    B --> N[JWT Authentication]
```

## 🎯 Service Overview

| Service | Port | Purpose | Dependencies |
|---------|------|---------|--------------|
| **Spring API** | 8080 | Main backend API, data storage | PostgreSQL, JWT |
| **Core Recommendations** | 5000 | ML recommendations with RL and optional in-core social context | Redis, Two-Tower Model |
| **Comment Analysis** | 8082 | BERT sentiment analysis | BERT Service |

## 📋 Prerequisites

### 1. **System Requirements**
```bash
# Python 3.8+
python --version

# Redis Server
redis-server --version

# PostgreSQL (for Spring API)
psql --version

# Java 17+ (for Spring API)
java --version
```

### 2. **Install Dependencies**
```bash
cd /mnt/c/Users/ayoon/PycharmProjects/RecommendationMLModel

# Install Python dependencies for each service
pip install -r services/core-recommendations/requirements.txt
pip install -r services/comment-analysis/requirements.txt

# Install shared components
pip install -r bert_requirements.txt
```

## 🚀 Starting the Services

### **Option 1: Start All Services (Recommended)**

```bash
cd /mnt/c/Users/ayoon/PycharmProjects/RecommendationMLModel/scripts

# Make scripts executable
chmod +x start_microservices.sh stop_microservices.sh

# Start all services
./start_microservices.sh
```

**What this script does:**
1. ✅ Checks if Redis is running
2. ✅ Starts Comment Analysis Service (port 8082) when Spring API integration is unavailable
3. ✅ Starts Core Recommendations Service (port 5000)
4. ✅ Waits for each service to be ready
5. ✅ Provides health check URLs

### **Option 2: Start Services Individually**

#### **1. Start Redis** (Required first)
```bash
# macOS
brew services start redis

# Linux
sudo systemctl start redis

# Docker
docker run -d -p 6379:6379 redis:7-alpine

# Verify Redis is running
redis-cli ping  # Should return "PONG"
```

#### **2. Start Spring API** (External - from REST-API project)
```bash
cd /Users/ayoon/projects/REST-API
./gradlew bootRun  # Starts on port 8080
```

#### **3. Start Comment Analysis Service**
```bash
cd /mnt/c/Users/ayoon/PycharmProjects/RecommendationMLModel/services/comment-analysis
python comment_analysis_service.py
```

#### **4. Start Core Recommendations Service**
```bash
cd /mnt/c/Users/ayoon/PycharmProjects/RecommendationMLModel/services/core-recommendations
python core_recommendations_service.py
```

## ⚙️ Configuration

### **Environment Variables**

Copy and configure the environment file:
```bash
cp .env.microservices .env
```

**Key Configuration Options:**

```bash
# Service Ports
CORE_SERVICE_PORT=5000
COMMENT_SERVICE_PORT=8082

# API Integration
SPRING_API_URL=http://localhost:8080
SERVICE_AUTH_TOKEN=service_token_placeholder_for_microservices

# Social Context (in core, default OFF)
SOCIAL_CONTEXT_ENABLED=false
SOCIAL_BOOST_ENABLED=false
SOCIAL_VECTOR_MAX_WEIGHT=0.35
SOCIAL_MIN_FRIENDS=3
SOCIAL_CANDIDATE_RATIO=0.2
SOCIAL_BOOST_CAP=0.10
SOCIAL_DIVERSITY_MAX_CONSECUTIVE=2

# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
LOCAL_DEV=true

# ML Model Configuration
USER_FEATURE_DIM=64
EMBEDDING_DIM=32

# RL Configuration (NEW)
RL_COMMENT_INTEGRATION_ENABLED=true
RL_STATE_DIMENSION=160  # Updated with comment features
```

### **Service-Specific Configuration**

#### **Core Recommendations Service (Port 5000)**
- **RL Integration**: ✅ Enabled with comment analysis
- **Two-Tower Model**: ML recommendation engine
- **Redis Caching**: User/post vectors and metadata
- **API Integration**: Fetches data from Spring API

#### **Social Context Integration (in Core)**
- **Social Features**: Fetches followed-user social context from the Spring API and blends it into recommendations
- **Flagged**: `SOCIAL_CONTEXT_ENABLED` and `SOCIAL_BOOST_ENABLED` both default to `false`
- **No Separate Service**: The former social microservice has been retired

#### **Comment Analysis Service (Port 8082)**
- **BERT Integration**: Multi-language sentiment analysis
- **API Updates**: Updates Spring API with analysis results
- **Caching**: 5-minute TTL for analysis results

## 🧪 Health Checks & Testing

### **Verify All Services**
```bash
# Core Recommendations
curl http://localhost:5000/health

# Comment Analysis
curl http://localhost:8082/health

# Spring API (external)
curl http://localhost:8080/actuator/health
```

### **Test Recommendation Flow**
```bash
# Get recommendations for user
curl -X POST http://localhost:5000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"userId": "123", "limit": 10}'

# Social enhancement is controlled server-side by SOCIAL_CONTEXT_ENABLED / SOCIAL_BOOST_ENABLED

# Process user interaction (RL learning)
curl -X POST http://localhost:5000/interactions \
  -H "Content-Type: application/json" \
  -d '{"userId": "123", "postId": 456, "interactionType": "like"}'

# Get RL statistics
curl http://localhost:5000/stats
```

### **Test Comment Analysis Integration**
```bash
# Analyze post sentiment
curl http://localhost:8082/comments/posts/123/sentiment

# Run integration test
cd /mnt/c/Users/ayoon/PycharmProjects/RecommendationMLModel
python scripts/test_comment_rl_integration.py
```

## 📊 Monitoring & Logs

### **Service Logs**
```bash
# View logs for all services
tail -f logs/core-recommendations.log
tail -f logs/comment-analysis.log
```

### **Key Metrics to Monitor**
- **Response Times**: < 100ms for recommendations
- **Cache Hit Rates**: > 80% for optimal performance
- **RL Learning**: Comment analysis integration working
- **Error Rates**: < 1% for production readiness

### **Debug Common Issues**
```bash
# Check Redis connection
redis-cli ping

# Check port availability
lsof -i :5000  # Core service
lsof -i :8082  # Comment service
lsof -i :8080  # Spring API

# Check Python processes
ps aux | grep python | grep service
```

## 🛑 Stopping Services

### **Stop All Services**
```bash
cd /mnt/c/Users/ayoon/PycharmProjects/RecommendationMLModel/scripts
./stop_microservices.sh
```

### **Stop Individual Services**
```bash
# Find and kill specific service PIDs
pkill -f "core_recommendations_service.py"
pkill -f "comment_analysis_service.py"
```

## 🔄 Service Communication Flow

### **Recommendation Request Flow**
```mermaid
sequenceDiagram
    participant C as Client
    participant API as Spring API
    participant Core as Core Service
    participant Comment as Comment Service
    participant RL as RL Agent
    
    C->>API: POST /recommendations
    API->>Core: Request recommendations
    Core->>RL: Build RL state with comment features
    RL->>API: Fetch comment analysis
    API-->>RL: Comment sentiment data
    Core->>API: Fetch social context when enabled
    API-->>Core: Followed-user vector and engagement candidates
    RL->>Core: Enhanced recommendations
    Core-->>API: Final recommendations
    API-->>C: Recommendation response
```

### **Learning Flow (User Interactions)**
```mermaid
sequenceDiagram
    participant U as User
    participant API as Spring API
    participant Core as Core Service
    participant RL as RL Agent
    participant Comment as Comment Service
    
    U->>API: User interaction (like/skip)
    API->>Core: POST /interactions
    Core->>RL: Process interaction
    RL->>API: Fetch comment context
    API-->>RL: Comment analysis data
    RL->>RL: Update rewards & policy
    RL-->>Core: Learning complete
    Core-->>API: Success response
```

## 🎯 Production Deployment

### **Environment Setup**
```bash
# Production environment variables
LOCAL_DEV=false
REDIS_SSL=true
REDIS_PASSWORD=your_redis_password
SERVICE_AUTH_TOKEN=your_production_jwt_token

# Scaling configuration
REDIS_TIMEOUT=5
CACHE_TTL=3600
SENTIMENT_CACHE_SIZE=10000
```

### **Container Deployment** (Docker)
```dockerfile
# Example Dockerfile for Core Service
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "core_recommendations_service.py"]
```

### **Load Balancing Considerations**
- **Stateless Design**: All services are stateless except for Redis cache
- **Horizontal Scaling**: Multiple instances can run behind load balancer
- **Session Affinity**: Not required due to Redis-based caching

## 🎉 Ready for Production!

Your recommendation system with RL and comment analysis integration is now ready to run:

- ✅ **Complete Microservice Architecture**
- ✅ **RL-Enhanced Recommendations** with comment analysis
- ✅ **In-Core Social Context Integration** behind feature flags
- ✅ **Real-time Learning** from user interactions
- ✅ **Production-Ready** monitoring and deployment scripts

🚀 **Start the system**: `./scripts/start_microservices.sh`
🛑 **Stop the system**: `./scripts/stop_microservices.sh`

Happy recommending! 🎬✨