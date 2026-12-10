---
doc_id: rb-rds-002
service: postgresql
severity: sev1
owner: data-platform
---
# Database Connection Pool Exhausted

## Symptoms
- Application logs show `FATAL: sorry, too many clients already` or connection timeouts to RDS.
- P95 API latency spikes alongside elevated database CPU or connection count.

## Triage Steps
1. Check active connections and states (`active`, `idle`, `idle in transaction`) in PostgreSQL.
2. Check if a recent deployment increased pod replicas without adjusting connection pool limits or PgBouncer sizing.

## Resolution
- Terminate stuck `idle in transaction` queries that have exceeded safe timeout thresholds after confirming with the service owner.
- Reduce per-instance pool size or enable/tune connection pooling (e.g., PgBouncer) so total connections stay safely below `max_connections`.
