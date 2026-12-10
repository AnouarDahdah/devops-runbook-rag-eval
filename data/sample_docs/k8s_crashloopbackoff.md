---
doc_id: rb-k8s-001
service: kubernetes
severity: sev2
owner: platform-team
---
# Pod in CrashLoopBackOff

## Symptoms
- Pod status shows `CrashLoopBackOff` with increasing restart count in `kubectl get pods`.
- Service endpoints become intermittent or return `503 Service Unavailable`.

## Triage Steps
1. Inspect previous container logs: `kubectl logs <pod-name> -n <namespace> --previous`.
2. Check pod events and exit code: `kubectl describe pod <pod-name> -n <namespace>`.
   - Exit code `137` usually indicates OOMKilled (container exceeded memory limit).
   - Exit code `1` usually indicates an unhandled application error or bad startup config.

## Resolution
- If OOMKilled (`137`): verify memory leak vs. undersized `resources.limits.memory` in the Deployment manifest and roll out a controlled adjustment.
- If missing env var or secret: validate `ConfigMap` and `Secret` bindings before redeploying.
