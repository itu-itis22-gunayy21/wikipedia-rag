# Production Deployment Recommendations

## Infrastructure & Scaling

For a production deployment, the first priority would be replacing the single-machine Ollama setup with a dedicated GPU inference cluster. The LLM serving layer should use a production-grade inference server such as vLLM or NVIDIA Triton with continuous batching, running on GPU instances (e.g., AWS g5.xlarge with A10G GPUs or GCP a2-highgpu). This would enable concurrent users, reduce per-request latency by 3–5×, and support model scaling through multi-GPU sharding. The embedding model should be served separately with its own autoscaling group, as embedding requests are smaller and more frequent than generation requests.

ChromaDB should be replaced with a production vector database such as Pinecone, Weaviate, or Qdrant running in cluster mode with replication. This provides high availability, horizontal scaling for millions of vectors, and built-in backup/restore. The SQLite database should be migrated to PostgreSQL with connection pooling (PgBouncer) for concurrent access, and the response cache should move to Redis for sub-millisecond lookups and automatic TTL-based expiration.

## Application Architecture

The Streamlit frontend should be replaced with a dedicated React/Next.js frontend backed by a FastAPI or Flask API server behind an nginx reverse proxy. This separation enables independent scaling of frontend and backend, CDN caching for static assets, and WebSocket-based streaming for real-time token delivery. The API server should be containerized with Docker and orchestrated via Kubernetes (EKS/GKE) with horizontal pod autoscaling based on request latency and queue depth.

## Data Pipeline & Freshness

The manual `ingest.py` script should evolve into an automated data pipeline using Apache Airflow or Prefect. A scheduled DAG should periodically check for Wikipedia page updates via the MediaWiki API's revision timestamps, re-ingest only changed pages, and update the vector store incrementally. This ensures data freshness without full re-ingestion. A content moderation layer should be added to filter inappropriate or vandalized Wikipedia content before storage.

## Observability & Security

Production readiness requires structured logging (JSON to stdout, shipped to a log aggregator like Datadog or CloudWatch), distributed tracing (OpenTelemetry), and Prometheus metrics for retrieval latency, generation latency, cache hit rate, and vector store query performance. Rate limiting (per-user or per-IP) and authentication (OAuth 2.0 or API keys) should be implemented to prevent abuse. All user queries should be logged for quality monitoring and fine-tuning, with PII detection and redaction applied before storage. HTTPS termination at the load balancer and network-level isolation for the inference cluster complete the security posture.

## Cost Optimization

For cost-sensitive deployments, consider using quantized models (4-bit GGUF via llama.cpp) to run on CPU-only instances, implementing aggressive response caching with semantic similarity (cache near-duplicate queries, not just exact matches), and using spot/preemptible instances for batch embedding workloads. A hybrid approach — local models for simple queries and cloud API calls for complex ones — can balance cost and quality in production.
