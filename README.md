# Proactive Smart HPA — Predictive & Adaptive Kubernetes Autoscaler

[![Go Version](https://img.shields.io/badge/Go-1.25%2B-00ADD8?style=flat&logo=go)](https://golang.org)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31.0%20(CGo)-005CED?style=flat&logo=onnx)](https://onnxruntime.ai)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Gateway%20API%20%7C%20client--go-326CE5?style=flat&logo=kubernetes&logoColor=white)](https://kubernetes.io)
[![Prometheus](https://img.shields.io/badge/Telemetry-Prometheus%20%7C%20Locust-E6522C?style=flat&logo=prometheus&logoColor=white)](https://prometheus.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25698335.svg)](https://doi.org/10.5281/zenodo.25698335)

**Proactive Smart HPA** is a production-grade, closed-loop MLOps Kubernetes autoscaler written in **Go** and **Python**, synthesizing two peer-reviewed research architectures into an autonomous real-time control loop:

1. **Proactive Resource Forecasting (IEEE/ACM UCC '23):** Forecasts total cluster CPU demand **5 minutes ahead** from exogenous network workload telemetry (current rate, 1m/2m lag features, and traffic derivative) using regression exported to **ONNX**, neutralizing container startup latency (Cold Start).
2. **Adaptive Quota Borrowing (IEEE ICSA '24 — Smart HPA):** Implements hierarchical decentralized + centralized resource-balancing heuristics (`Algorithm 1` & `Algorithm 2`) so bottlenecked microservices hitting `maxReplicas` dynamically borrow spare capacity from overprovisioned services without exceeding the total cluster resource budget.
3. **Closed-Loop MLOps (In-Process CGo + Drift Detection + Hot-Reload):** Executes `model.onnx` in-process inside the Go controller at **~0.0018 ms per inference**, validates 5-minute-ahead forecasts online against Prometheus, automatically spawns a Kubernetes `batch/v1 Job` when Concept Drift exceeds `20%`, and hot-reloads the updated model with zero Pod downtime.

---

## Table of Contents

- [1. System Architecture](#1-system-architecture)
- [2. Closed-Loop Control & Retraining Lifecycle](#2-closed-loop-control--retraining-lifecycle)
- [3. Smart HPA Quota Borrowing Logic](#3-smart-hpa-quota-borrowing-logic)
- [4. Benchmark Target & Repository Structure](#4-benchmark-target--repository-structure)
- [5. Workload Generation (Locust) & Training Pipeline (Python)](#5-workload-generation-locust--training-pipeline-python)
- [6. Testing & Verification (Docker Linux CGo)](#6-testing--verification-linux-cgo-via-docker)
- [7. Kubernetes Deployment (Air-Gapped & Modular Manifests)](#7-kubernetes-deployment-air-gapped--modular-manifests)
- [8. Observed Live Cluster Results & Telemetry](#8-observed-live-cluster-results--telemetry)
- [9. Engineering Challenges & Lessons Learned](#9-engineering-challenges--lessons-learned)

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph Workload ["Load Generation & Ingress (Edge)"]
        Locust["Locust Load Generator\n(locustfile.py — Weighted User Journey)"] -->|HTTP :30080| Gateway["NGINX Gateway Fabric\n(Kubernetes Gateway API)"]
    end

    subgraph Target ["Target Application (Namespace: boutique)"]
        Gateway -->|HTTPRoute /| Frontend["frontend (Go)"]
        Frontend -->|gRPC| CoreSvcs["productcatalog, currency, cart,\nrecommendation, checkout, ad"]
        CoreSvcs -->|gRPC / TCP| LeafSvcs["payment, shipping, email, redis-cart"]
    end

    subgraph Monitoring ["Observability Layer (Namespace: monitoring)"]
        Target -->|cgroups / cAdvisor| Prom[("Prometheus TSDB\n(:9090 / NodePort :30090)")]
    end

    subgraph Controller ["Proactive Smart HPA Controller Pod (Namespace: smart-hpa-system)"]
        Prom -->|15s PromQL offset 1m/2m| Tel["pkg/telemetry\n(Prometheus Client)"]
        Tel -->|4 Exogenous Features| Pred["pkg/predictor\n(ONNX Runtime 1.31.0 via CGo)"]
        Pred -->|5m Forecast + Safety Guards| Rec["pkg/controller\n(Reactive Fallback & 45s Stabilization)"]
        Rec -->|Algorithm 1 & 2| Scaler["pkg/scaler\n(Quota Inspector & Balancer)"]
        Scaler -->|Scale Subresource| K8s["pkg/k8s\n(client-go)"]
        K8s -->|UpdateScale| Target
        Rec -->|5m Verification Queue| Drift["pkg/monitor\n(Bounded Drift + /metrics :30085)"]
    end

    subgraph MLOps ["Automated Retraining Loop (K8s batch/v1 Job)"]
        Drift -->|Drift > 20% + Cooldown| Job["Spawn Job: smart-hpa-trainer:v1"]
        Job -->|60m query_range| Prom
        Job -->|collector.py + train.py| NewONNX["Updated model.onnx"]
        NewONNX -->|PATCH binaryData| CM[("ConfigMap: smart-hpa-model")]
        CM -.->|SHA-256 Watch & Swap| Pred
    end
```

---

## 2. Closed-Loop Control & Retraining Lifecycle

Every 15 seconds, the controller executes an end-to-end MAPE-K control tick while asynchronously verifying forecasts made 5 minutes earlier:

```mermaid
sequenceDiagram
    autonumber
    participant Prom as Prometheus
    participant Go as Go Controller Pod
    participant ONNX as ONNX Runtime (C++ RAM)
    participant K8s as Kubernetes API
    participant Job as Python Retrain Job
    participant CM as ConfigMap (model.onnx)

    loop Every 15 Seconds
        Go->>Prom: Fetch traffic(t), lag(1m), lag(2m) & per-service CPU
        Go->>ONNX: Run [1,4] float32 Tensor (~0.0018ms)
        ONNX-->>Go: Predicted CPU at t+5m (mCPU)
        alt Invalid / Negative Prediction (e.g. abrupt outage)
            Go->>Go: Safety Guard -> REACTIVE_FALLBACK (growth=1.0x)
        else Valid Forecast
            Go->>Go: Smart HPA Algorithm 1 & 2 (borrow spare maxR)
        end
        Go->>K8s: PATCH Deployment /scale (skip replicas==0)
        Go->>Go: DriftMonitor.Evaluate(t, actualCPU)
    end

    Note over Go,Job: Triggered only when Rolling Drift > 20% & Cooldown (30m) elapsed
    Go->>K8s: Create batch/v1 Job (smart-hpa-retrain-*)
    activate Job
    Job->>Prom: collector.py (60m lookback query_range)
    Job->>Job: train.py (80/20 chronological split -> model.onnx)
    Job->>CM: PATCH ConfigMap binaryData["model.onnx"]
    deactivate Job
    Note over Job: Job exits Completed (TTL cleanup after 300s)

    CM-->>Go: Kubelet updates mounted /app/models/model.onnx
    Go->>ONNX: SHA-256 change detected -> Reload() + DriftMonitor.Reset()
```

---

## 3. Smart HPA Quota Borrowing Logic

When any microservice's proactive demand exceeds its configured `maxReplicas`, **Algorithm 2** dynamically redistributes unused quota from quiet microservices without violating the cluster-wide resource budget:

```mermaid
flowchart LR
    Demand["Compute DR_i = ceil(ProjectedCPU_i / TargetPodCPU)"] --> Check{"Any DR_i > maxR_i?"}
    Check -- "No (Fast Path)" --> Direct["Scale independently within baseline maxR_i"]
    Check -- "Yes (Contention)" --> Split["Split services:\nUnderprovisioned (DR > maxR)\nOverprovisioned (DR <= maxR)"]
    Split --> SortU["Sort Underprovisioned DESC\n(Most starved first)"]
    SortU --> Borrow["Allocate spare millicores\nfrom TotalOverprov pool"]
    Borrow --> Shrink["Reduce donors' effective maxR\n(UmaxR) to preserve cluster budget"]
    Shrink --> Apply["Apply UpdateScale via client-go"]
```

---

## 4. Benchmark Target & Repository Structure

### Google Online Boutique Workload Profile (11 Microservices)

| Microservice | Language | Default CPU Request / Limit | Observed Behavior Under 300-User Locust Load |
| :--- | :--- | :---: | :--- |
| **`frontend`** | Go | `100m` / `200m` | **Primary Bottleneck** — borrowed up to `+15` replicas (scaled `1 -> 20` pods) |
| **`currencyservice`** | Node.js | `100m` / `200m` | **Primary Bottleneck** — borrowed up to `+15` replicas (scaled `1 -> 20` pods) |
| **`productcatalogservice`** | Go | `100m` / `200m` | Moderate/High — scaled `1 -> 6` pods (`+1` borrowed) |
| **`recommendationservice`** | Python | `100m` / `200m` | Moderate/High — scaled `1 -> 6` pods (`+1` borrowed) |
| **`cartservice`** | C# (.NET) | `200m` / `300m` | Variable — scaled up to `4` pods, lent spare quota during peaks |
| **`adservice`** | Java | `200m` / `300m` | **Donor** — stayed at `1` pod, lent up to `4` spare replicas (`borrow=-4`) |
| **`checkoutservice`** | Go | `100m` / `200m` | **Donor** — stayed at `1` pod, lent up to `4` spare replicas (`borrow=-4`) |
| **`emailservice`** | Python | `100m` / `200m` | **Donor** — stayed at `1` pod, lent up to `4` spare replicas (`borrow=-4`) |
| **`paymentservice`** | Node.js | `100m` / `200m` | **Donor** — stayed at `1` pod, lent up to `4` spare replicas (`borrow=-4`) |
| **`shippingservice`** | Go | `100m` / `200m` | **Donor** — stayed at `1` pod, lent up to `4` spare replicas (`borrow=-4`) |
| **`redis-cart`** | Redis (C) | `70m` / `125m` | **Donor** — stayed at `1` pod, lent up to `3` spare replicas (`borrow=-3`) |
| *`loadgenerator`* | Python | *Scaled to `0`* | Intentionally disabled in-cluster; skipped by `replicas == 0` guard |

### Repository Tree

```text
.
├── cmd/
│   ├── controller/main.go          # Production K8s controller (15s loop, /metrics, Hot-Reload, Drift)
│   └── predictor-cli/main.go       # Standalone CLI tool for Prometheus -> ONNX live smoke testing
├── pkg/
│   ├── predictor/
│   │   ├── onnx.go                 # Thread-safe ONNX Runtime CGo wrapper with explicit tensor Destroy()
│   │   ├── reload.go               # SHA-256 polling watcher + onReload callback for zero-downtime swap
│   │   └── onnx_test.go            # Inference parity tests & Go benchmark
│   ├── telemetry/
│   │   ├── prometheus.go           # Concurrent PromQL client (offset 1m/2m lag features + per-service CPU)
│   │   └── prometheus_test.go      # Mocked unit tests + live Prometheus integration test
│   ├── scaler/
│   │   ├── smart_hpa.go            # Smart HPA Algorithm 1 (DR_i) & Algorithm 2 (Resource Borrowing)
│   │   └── smart_hpa_test.go       # Unit tests for normal, borrowing, and exhausted-pool scenarios
│   ├── k8s/
│   │   ├── client.go               # client-go wrapper (skips replicas==0, scales Deployments, spawns Jobs)
│   │   └── client_test.go          # Fake clientset tests verifying disabled workload exclusion
│   ├── controller/
│   │   ├── reconciler.go           # Safety Guards (Reactive Fallback, [0.25x, 4.0x] clamp, 45s Stabilization)
│   │   └── reconciler_test.go      # Unit tests for proactive borrowing, fallback, and stabilization
│   └── monitor/
│       ├── drift.go                # 5m verification buffer, bounded symmetric drift [0,1], /metrics handler
│       └── drift_test.go           # Drift trigger, cooldown, outage bounding, and Hot-Reload Reset tests
├── telemetry/
│   └── collector.py                # Prometheus query_range collector producing time-shifted dataset.csv
├── mlops/
│   ├── train.py                    # Chronological 80/20 Linear Regression trainer + ONNX exporter
│   └── retrain_and_publish.py      # In-cluster K8s Job entrypoint: collect -> train -> PATCH ConfigMap
├── deployments/
│   ├── smart-hpa/                  # Modular numbered K8s manifests (00-namespace .. 05-service)
│   └── smart-hpa-controller.yaml   # Combined all-in-one K8s manifest
├── docs/
│   └── CHALLENGES_AND_LESSONS.md   # Deep-dive post-mortem of 11 real engineering challenges & solutions
├── data/dataset.csv                # Sample telemetry dataset captured from 3-node cluster
├── models/model.onnx               # Exported baseline ONNX LinearRegressor (286 bytes)
├── locustfile.py                   # Weighted e-commerce user simulation for Online Boutique
├── Dockerfile                      # Multi-stage controller image (golang:1.25-bookworm -> debian:bookworm-slim)
├── Dockerfile.trainer              # Lightweight Python retraining Job image (python:3.12-slim)
└── Dockerfile.test                 # Linux CGo test & benchmark container
```

---

## 5. Workload Generation (Locust) & Training Pipeline (Python)

We simulate realistic e-commerce traffic using **Locust** (`locustfile.py`) routed through **NGINX Gateway Fabric** (`Gateway API`, `NodePort: 30080`):

| Action | Endpoint | Task Weight | Downstream Microservices Exercised |
| :--- | :--- | :---: | :--- |
| Browse Homepage | `GET /` | `10` | `frontend`, `recommendationservice`, `adservice`, `currencyservice` |
| View Product | `GET /product/[id]` | `6` | `productcatalogservice`, `recommendationservice` |
| View Cart | `GET /cart` | `4` | `cartservice`, `redis-cart` |
| Add to Cart | `POST /cart/add` | `3` | `cartservice`, `redis-cart` |
| Change Currency | `POST /setCurrency` | `3` | `currencyservice` |
| Checkout & Pay | `POST /cart/checkout` | `1` | `checkoutservice`, `paymentservice`, `shippingservice`, `emailservice` |

### Running Locust & Offline Training

```bash
# 1. Start Locust Web UI (http://localhost:8089) or headless (e.g., 300 users, ramp 15/s, 12m)
locust -f locustfile.py --host http://192.168.230.11:30080
# Headless alternative:
locust -f locustfile.py --headless -u 300 -r 15 -t 12m --host http://192.168.230.11:30080

# 2. Extract 15s-step time-shifted dataset from Prometheus
python telemetry/collector.py

# 3. Train Linear Regression (80/20 chronological split) & export ONNX
python mlops/train.py
```

Observed training & evaluation output from `mlops/train.py`:
```text
[*] Total paired samples: 73
[*] Train set: 58 samples | Test set: 15 samples (Unseen future)
Weights (W): [ 0.06362697  0.02231054 -0.02079271  0.04131647]
Bias / Idle CPU (b): 617.94 mCPU
Mean Squared Error (MSE): 9848.91
Root Mean Squared Error (RMSE): 99.24 mCPU
95th Percentile Error (P95 Error): 187.37 mCPU
[✓] Successfully exported model to models\model.onnx (0.28 KB)!
```

---

## 6. Testing & Verification (Linux CGo via Docker)

To keep local Windows/macOS development clean without installing MinGW/GCC or `onnxruntime.dll`, all CGo tests and benchmarks run inside a Debian Linux container (`Dockerfile.test`):

```bash
docker build -f Dockerfile.test -t smart-hpa-test .
docker run --rm -e PROMETHEUS_URL=http://192.168.230.11:30090 -v "${PWD}:/app" smart-hpa-test go test -v -bench=. ./pkg/...
```

Observed output across all 6 Go packages:
```text
ok  github.com/Masih-Ghasri/proactive-smart-hpa/pkg/controller  0.006s   # ProactiveBorrowing, SafetyFallback, StabilizationWindow
ok  github.com/Masih-Ghasri/proactive-smart-hpa/pkg/k8s         0.013s   # SkipsZeroReplicas (loadgenerator guard)
ok  github.com/Masih-Ghasri/proactive-smart-hpa/pkg/monitor     0.005s   # Healthy, Drift+Cooldown, Metrics, OutageBound+Reset
ok  github.com/Masih-Ghasri/proactive-smart-hpa/pkg/predictor   0.083s   # TestPredictMatchesModel (1038.01 mCPU), TestReload
ok  github.com/Masih-Ghasri/proactive-smart-hpa/pkg/scaler      0.005s   # Normal, Borrowing, PartialBorrowWhenExhausted
ok  github.com/Masih-Ghasri/proactive-smart-hpa/pkg/telemetry   0.083s   # Mocked PromQL + Live Cluster Prometheus->ONNX

BenchmarkPredict-12   580220   1844 ns/op   264 B/op   14 allocs/op
```

---

## 7. Kubernetes Deployment (Air-Gapped & Modular Manifests)

### Step 1: Build & Export Images Locally (No Registry Required)

```bash
docker build -t smart-hpa-controller:v1 .
docker build -f Dockerfile.trainer -t smart-hpa-trainer:v1 .
docker save -o dist/smart-hpa-images.tar smart-hpa-controller:v1 smart-hpa-trainer:v1
```

Copy `dist/smart-hpa-images.tar` to **all worker nodes** and import into `containerd`:
```bash
sudo ctr -n k8s.io images import ~/smart-hpa-images.tar
sudo crictl images | grep smart-hpa
```

### Step 2: Verify Cluster Service Discovery Before Applying

Check your cluster's exact Prometheus Service DNS (e.g., Helm release-prefixed service name) and Boutique namespace:
```bash
kubectl get svc -A | grep -i prometheus
kubectl get deploy -A | grep frontend
```
Update `--prom-url` and `--namespace` in `deployments/smart-hpa/04-deployment.yaml` if needed.

### Step 3: Apply Modular Manifests in Order

```bash
cd deployments/smart-hpa
kubectl apply -f 00-namespace.yaml
kubectl apply -f 01-serviceaccount.yaml
kubectl apply -f 02-rbac.yaml
kubectl apply -f 03-configmap.yaml    # ⚠️ Initial bootstrap ONLY!
kubectl apply -f 04-deployment.yaml
kubectl apply -f 05-service.yaml
```

> **⚠️ Critical Operational Rule (`03-configmap.yaml`):**  
> Apply `03-configmap.yaml` **only once** for initial bootstrap. During runtime, Drift-triggered retraining Jobs patch `ConfigMap/smart-hpa-model` directly in `etcd`. Re-applying `03-configmap.yaml` later will overwrite the retrained model weights with the initial v1 baseline. When updating controller flags (such as toggling `--dry-run=false`), apply **only `04-deployment.yaml`**.

### Controller CLI Flags & Prometheus Metrics

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--prom-url` | `http://monitoring-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090` | Prometheus HTTP API base URL |
| `--namespace` | `boutique` | Target Kubernetes namespace to autoscale |
| `--interval` | `15s` | Control loop & hot-reload check interval |
| `--min-replicas` / `--max-replicas` | `1` / `5` | Baseline SLA bounds per microservice |
| `--target-util` | `0.70` | Target CPU utilization ratio (`70%`) |
| `--stabilization-window` | `45s` | Scale-down cooldown preventing pod flapping |
| `--drift-threshold` | `0.20` | Rolling symmetric drift threshold (`20%`) triggering retrain |
| `--enable-retrain` | `true` | Spawn `smart-hpa-trainer:v1` Job when drift triggers |
| `--disable-proactive` | `false` | Disable ONNX forecasting (`REACTIVE_ONLY` mode for ablation) |
| `--disable-borrowing` | `false` | Disable Smart HPA Algorithm 2 quota borrowing (for ablation) |
| `--dry-run` | `true` | Log decisions without mutating Deployments (set `false` for live scaling) |

Exposed metrics at `http://<NODE_IP>:30085/metrics`:
```text
smart_hpa_actual_cpu_millicores
smart_hpa_predicted_cpu_millicores
smart_hpa_prediction_drift_ratio
smart_hpa_verified_samples_total
smart_hpa_retraining_triggered_total
smart_hpa_desired_replicas{service="..."}
smart_hpa_feasible_replicas{service="..."}
smart_hpa_borrowed_replicas{service="..."}
```

---

## 8. Observed Live Cluster Results & Telemetry

Captured directly from a 3-node Kubernetes cluster (`1 master + 2 workers`) under a **300-user Locust** stress test (`ramp-up: 15/s`):

### A. Proactive Scaling & Quota Borrowing Beyond `maxReplicas=5`

```text
2026/12/03 22:36:02 [SmartHPA] mode=PROACTIVE_ONNX actual=3256.5m pred_5m=3747.8m growth=1.15x
  -> adservice              cur=1 DR=1 feasible=1 maxR=1 borrow=-4 action=NoScale
  -> checkoutservice        cur=1 DR=1 feasible=1 maxR=1 borrow=-4 action=NoScale
  -> currencyservice        cur=19 DR=20 feasible=20 maxR=20 borrow=+15 action=ScaleUp
  -> emailservice           cur=1 DR=1 feasible=1 maxR=1 borrow=-4 action=NoScale
  -> frontend               cur=18 DR=18 feasible=18 maxR=18 borrow=+13 action=NoScale
  -> paymentservice         cur=1 DR=1 feasible=1 maxR=1 borrow=-4 action=NoScale
  -> productcatalogservice  cur=5 DR=6 feasible=6 maxR=6 borrow=+1 action=ScaleUp
  -> shippingservice        cur=1 DR=1 feasible=1 maxR=1 borrow=-4 action=NoScale
```

### B. Automated Drift Retraining (`6s` Job) & Zero-Downtime Hot-Reload

```text
2026/12/03 23:30:42 [DriftDetector] DRIFT ALERT: mean error 98.6% > 20.0% threshold!
2026/12/03 23:30:42 [DriftDetector] Spawned Kubernetes retrain Job: smart-hpa-system/smart-hpa-retrain-1796340642
...
2026/12/03 23:32:12 [HotReload] Successfully hot-reloaded model /app/models/model.onnx (sha256=03242afc12ab)
2026/12/03 23:32:12 [DriftDetector] Cleared stale forecast buffer after HotReload
2026/12/03 23:32:27 [SmartHPA] mode=PROACTIVE_ONNX actual=2549.8m pred_5m=556.3m growth=0.25x drift=0.0% (verified=0)
```

Job status on `k8s-master`:
```text
NAME                                     STATUS     COMPLETIONS   DURATION   AGE
job.batch/smart-hpa-retrain-1796340642   Complete   1/1           6s         4m48s
```

### C. Abrupt Traffic Drop Resilience (`Safety Guard -> Scale-Down`)

When Locust stopped abruptly (`300 -> 0` users), the Safety Guard intercepted negative slope extrapolations and smoothly scaled all microservices back to `1` replica:
```text
2026/12/03 23:33:57 [SAFETY GUARD] Invalid ONNX prediction (-257.89, err=<nil>); falling back to reactive CPU
2026/12/03 23:33:57 [SmartHPA] mode=REACTIVE_FALLBACK actual=33.3m pred_5m=-257.9m growth=1.00x drift=0.0%
  -> frontend               cur=6 DR=1 feasible=1 maxR=5 borrow=+0 action=ScaleDown
  -> productcatalogservice  cur=2 DR=1 feasible=1 maxR=5 borrow=+0 action=ScaleDown
  -> recommendationservice  cur=2 DR=1 feasible=1 maxR=5 borrow=+0 action=ScaleDown
```

### D. Controlled 4-Way Comparative Benchmark (6-Node HA Kubernetes + Cilium eBPF)

To rigorously isolate the impact of proactive forecasting, quota borrowing, and closed-loop MLOps, we re-evaluated the full system on a **6-node HA cluster** (`3 control planes + 3 workers`, Oracle Linux 10 UEK Kernel `6.12`, Kubernetes `v1.35.11`, `containerd 2.4.2`, **Cilium eBPF**, NGINX Gateway Fabric) under an identical **18-minute 3-wave Locust trace** (Wave 1: `200` users, Mid-day Dip: `60`, Wave 2 Flash Crowd: `300`, Abrupt Drop: `20`, Wave 3: `180`):

| Metric | **B1: Standard K8s HPA** | **B2: Reactive Smart HPA** *(ICSA '24)* | **B3: Proactive HPA** *(UCC '23)* | **P1: Proactive Smart HPA + MLOps** *(Ours)* | P1 vs. B1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Requests (Throughput)** | `74,221` (`68.7 RPS`) | `85,198` (`78.8 RPS`) | `84,766` (`78.5 RPS`) | **`85,320` (`79.0 RPS`)** | **`+15.0%`** |
| **Load-Induced HTTP Failures** | `287` | `8` | `4` | **`10`** | **`-96.5%`** |
| **Median Latency** | `180 ms` | `17 ms` | `17 ms` | **`17 ms`** | **`-90.6%`** |
| **Average Latency** | `351.2 ms` | `96.3 ms` | `105.8 ms` | **`90.2 ms`** | **`-74.3%`** |
| **P95 Latency** | `950 ms` | `300 ms` | `480 ms` | **`410 ms`** | **`-56.8%`** |
| **P99 Tail Latency** | `3,000 ms` | `1,200 ms` | `1,100 ms` | **`980 ms`** *(only system `< 1s`)* | **`-67.3%`** |
| **Controller Overhead (CPU / RAM)** | — | `0.2 mCPU / 51.7 MB` | `0.3 mCPU / 39.2 MB` | **`0.5 mCPU / 22.4 MB`** | Ultra-lightweight |

---

## 9. Engineering Challenges & Lessons Learned

Every real-world failure, architectural trade-off, and live-cluster bug discovered across both the 3-node and 6-node HA Cilium eBPF clusters—including exact OLS multicollinearity (`traffic_slope = current - lag_1m` fixed via `Ridge`), 1-pod CPU throttling bias, the `6134.7%` drift explosion, `loadgenerator` wake-up bug, `03-configmap.yaml` Base64 truncation, `cAdvisor` vs. Gateway metrics discovery, and Docker build-context bloat (`228 MB -> 33 KB`)—is documented in detail in **[docs/CHALLENGES_AND_LESSONS.md](docs/CHALLENGES_AND_LESSONS.md)**.

---

## Citation

If you use this codebase, benchmark methodology, or architecture in your research or engineering work, please cite our published preprint ([DOI: 10.5281/zenodo.25698335](https://doi.org/10.5281/zenodo.25698335)):

```bibtex
@misc{ghasri2026proactivesmarthpa,
  author       = {Ghasri, Masih},
  title        = {Proactive Smart HPA: Synthesizing Exogenous Workload Forecasting, Adaptive Quota Borrowing, and Closed-Loop MLOps for Kubernetes Microservice Autoscaling},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25698335},
  url          = {https://doi.org/10.5281/zenodo.25698335}
}
```

---

## References

1. A. Rubak and J. Taheri, *"Machine Learning for Predictive Resource Scaling of Microservices on Kubernetes Platforms,"* IEEE/ACM UCC '23.
2. H. Ahmad, C. Treude, M. Wagner, and C. Szabo, *"Smart HPA: A Resource-Efficient Horizontal Pod Auto-scaler for Microservice Architectures,"* IEEE ICSA '24.
