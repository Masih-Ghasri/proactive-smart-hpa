# Engineering Challenges, Trade-offs & Lessons Learned

This post-mortem documents every real-world ML, systems, and Kubernetes engineering challenge encountered while building and live-testing **Proactive Smart HPA** on a 3-node cluster (`1 master + 2 workers`), the alternative solutions evaluated, and the exact fixes implemented.

---

## 1. The Instantaneous CPU Utilization Trap (Endogeneity Feedback Loop)

### What Happened
Using instantaneous `CPU Utilization (%)` as an ML input feature creates a hidden feedback loop: when the autoscaler scales a Deployment from `2` to `4` replicas under constant user traffic, per-pod CPU utilization drops by half (e.g., `80% -> 40%`). A regression model trained on CPU utilization interprets that drop as falling demand, scales back down, and causes continuous pod thrashing.

### Alternatives Evaluated
* Smoothing CPU utilization over longer Prometheus windows (lags behind sudden spikes and remains structurally coupled to replica count).

### Chosen Solution
Use strictly **exogenous workload inputs** (`traffic_current`, `traffic_lag_1m`, `traffic_lag_2m`, `traffic_slope`) and predict **total physical CPU demand (millicores)** 5 minutes ahead (`target_cpu_total_5m`). The Go controller derives desired replicas independently via `ceil(ProjectedCPU / (ResReq * TargetUtil))`.

---

## 2. Missing Ingress RPS Metrics in Default Prometheus (`cAdvisor` Fallback)

### What Happened
During Phase 1 metric discovery on the live cluster, querying `nginx_gateway_fabric_http_requests_total` and `http_requests_total` in Prometheus both returned empty vectors (`[]`) because neither NGINX Gateway Fabric nor Online Boutique's application metrics were configured with `ServiceMonitor` scraping by default.

### Alternatives Evaluated
* Writing custom `ServiceMonitor` / `PodMonitor` CRDs and patching the 11 Boutique containers or Gateway Fabric deployment to expose HTTP request counters.

### Chosen Solution
Queried `container_network_receive_packets_total{namespace="boutique"}` exposed out-of-the-box by `kubelet/cAdvisor` on every Kubernetes node. Packet arrival rate is strictly exogenous (independent of replica count), correlates strongly with downstream HTTP/gRPC load (~`5,900 pkts/s` at 150 Locust users), and requires zero modifications to target applications.

---

## 3. Time-Series Data Leakage During Model Evaluation

### What Happened
Standard `train_test_split(..., shuffle=True)` leaks future system states into training data (e.g., training on `t-15s` and `t+15s` to evaluate `t`), masking overfitting and yielding unrealistically low validation errors.

### Chosen Solution
`mlops/train.py` enforces a strict **chronological 80/20 split** (`X[:split_index]` vs `X[split_index:]`) so accuracy (`RMSE = 99.24 mCPU`, `P95 Error = 187.37 mCPU`, `MAPE = 8.10%`) is always measured on an unseen future time window.

---

## 4. Linear Extrapolation vs. Negative Predictions on Abrupt Traffic Drops

### What Happened
Live testing surfaced a sharp trade-off between linear and non-linear ML models:
* Tree models (`RandomForest`, `LightGBM`) cannot extrapolate beyond the maximum load seen during training (a tree trained up to 300 users plateaus at 300-user CPU even under 1,000 users).
* Conversely, `LinearRegression` extrapolates cleanly under higher traffic, **but** when Locust was abruptly stopped (or during an upstream outage dropping traffic from `15,000` to `25 pkts/s` in seconds), `traffic_slope = current - lag_1m` became deeply negative (`≈ -15,000`), driving predictions negative (`-224.2 mCPU` to `-730.5 mCPU`).

### Alternatives Evaluated
* Replacing `LinearRegression` with `RandomForestRegressor` (breaks extrapolation above training highs and adds heavier ONNX trees).
* Clamping negative model outputs silently to `0` or `10m` (masks anomalous regime breaks instead of signaling fallback).

### Chosen Solution
Keep `LinearRegression` (preserving extrapolation and a 286-byte ONNX artifact) combined with explicit **Go Safety Guards (`pkg/controller/reconciler.go`)**:
* Any prediction `<= 0`, `NaN`, `Inf`, or `> MaxSafeClusterCPU (50,000m)` immediately triggers `[SAFETY GUARD] REACTIVE_FALLBACK` (`growthFactor = 1.0`).
* Proactive `growthFactor` is clamped to `[0.25, 4.0]`.
* Scale-downs obey a `45s` `StabilizationWindow` after any `ScaleUp`.

---

## 5. Embedded CGo ONNX Runtime (`glibc` vs. Alpine, Memory Leaks, & 404 Downloads)

### What Happened
1. **No Windows CGo Pollution:** Developing on Windows without MinGW/GCC meant local `go test` on `pkg/predictor` could not compile CGo natively.
2. **Alpine (`musl`) vs. Debian (`glibc`):** Microsoft's prebuilt `libonnxruntime.so` links against `glibc`, failing on Alpine `musl` without a 30+ minute source build.
3. **404 on GitHub Release Asset:** `yalue/onnxruntime_go v1.38.0` targets `ORT_API_VERSION 31` (`1.31.0`), whose direct GitHub `.tgz` release URL returned HTTP 404 during `Dockerfile` builds.
4. **Unmanaged C++ Heap:** Go's GC does not collect C++ ONNX tensors allocated via CGo; missing `.Destroy()` calls cause silent Pod `OOMKilled` leaks over time.

### Chosen Solution
* Isolated all CGo builds, tests, and benchmarks inside `Dockerfile.test` (`golang:1.25-bookworm`) and used a multi-stage `debian:bookworm-slim` runtime image in `Dockerfile`.
* Extracted `libonnxruntime.so.1.31.0` reliably from the official `onnxruntime==1.31.0` `manylinux_2_28_x86_64` PyPI wheel.
* Enforced immediate `defer inputTensor.Destroy()` / `defer outputTensor.Destroy()` in `pkg/predictor/onnx.go`, achieving **1,844 ns/op (0.0018 ms)** with zero memory growth.

---

## 6. Docker Build Context Bloat (`228.53 MB` -> `33.51 KB`)

### What Happened
After exporting `dist/smart-hpa-images.tar` (`~228 MB`) locally for air-gapped transfer to the worker nodes, subsequent `docker build` runs stalled transferring **228.53 MB** of build context to the Docker daemon because `dist/` was not excluded.

### Chosen Solution
Added `dist/`, `*.tar`, `data/`, `.git/`, `.idea/`, `__pycache__/`, and `*.html` to `.dockerignore`, shrinking Docker build context transfer from `228.53 MB` down to **`33.51 KB`**.

---

## 7. Air-Gapped Multi-Node Image Import & `etcd` ConfigMap Pitfalls

### What Happened
Without a private container registry, the 3-node cluster needed local images and cross-node model sharing:
1. **Node-Local Image Caching:** Worker nodes could not pull `smart-hpa-controller:v1` or `smart-hpa-trainer:v1` from Docker Hub.
2. **RWO PVC Multi-Node Lockout vs. `etcd` 1 MiB Limit:** Standard `ReadWriteOnce` PVCs cannot attach simultaneously to both the controller Pod and a retraining Job Pod scheduled on different worker nodes, while `ConfigMap` objects in `etcd` have a hard `1 MiB` ceiling.
3. **3-Byte Base64 Truncation Bug:** Hand-transcribing Base64 for `model.onnx` into `03-configmap.yaml` dropped 3 bytes (`283` vs `286`), causing `Protobuf parsing failed` and `CrashLoopBackOff` on first deploy.
4. **GitOps Overwrite Trap & YAML Formatting Errors:** Flattened newlines during terminal copy-paste caused `serviceaccount.yaml` and `role.yaml` parse errors; moreover, re-applying `03-configmap.yaml` after automated retraining overwrites updated weights in `etcd` back to v1.

### Chosen Solution
* **Air-Gapped Archive:** Exported both images via `docker save -o dist/smart-hpa-images.tar ...`, imported on every worker via `sudo ctr -n k8s.io images import`, with `imagePullPolicy: IfNotPresent`.
* **ConfigMap + Atomic Patching (`286 B << 1 MiB`):** Because `LinearRegression` ONNX stays ~286 bytes regardless of dataset size, `retrain_and_publish.py` patches `ConfigMap/smart-hpa-model` via the K8s API (for models `> 1 MiB`, MinIO/S3 or RWX NFS/Longhorn should replace ConfigMaps).
* **Programmatic ConfigMap Verification & Modular Manifests:** Regenerated `03-configmap.yaml` directly from `models/model.onnx` bytes with `onnxruntime.InferenceSession` verification, split manifests cleanly into `deployments/smart-hpa/00..05` validated by `PyYAML`, and documented the **one-time bootstrap rule** for `03-configmap.yaml`.

---

## 8. Waking Up Disabled Workloads (`loadgenerator` at `0` Replicas)

### What Happened
Running first with `--dry-run=true` revealed a real bug before any pods were mutated: Online Boutique's built-in `loadgenerator` Deployment was scaled to `0` replicas (since load came externally from Locust), yet the controller logged `loadgenerator cur=0 DR=1 action=ScaleUp` due to `--min-replicas=1`. Switching to `--dry-run=false` would have woken up the disabled generator and corrupted cluster metrics.

### Chosen Solution
Added an explicit guard in `pkg/k8s/client.go` skipping any Deployment with `currentR == 0` (and added `TestListDeploymentStates_SkipsZeroReplicas` with `k8s.io/client-go/kubernetes/fake`).

---

## 9. Unbounded Drift (`6134.7%`), Stale Post-Reload Errors & Lookback Skew

### What Happened
During the second live 300-user Locust run, stopping load abruptly exposed three subtle MLOps monitoring flaws:
1. **Unbounded Error Division:** `|Actual - Pred| / max(Actual, 50)` caused a valid peak forecast (`3800 mCPU`) followed 5 minutes later by an abrupt stop (`11 mCPU`) to yield `|11 - 3800| / 50 = 7578%`, inflating the rolling drift metric to **`6134.7%`**.
2. **Stale Error Carry-Over:** After `[HotReload]` loaded the new `model.onnx`, queued 5-minute-old predictions from the *old* model stayed in `pending` and `errorWindow`, immediately penalizing the new model.
3. **25-Minute Lookback Skew:** With `LOOKBACK_MINUTES=25`, retraining right after a sustained peak excluded prior idle periods, pulling the retrained linear intercept up to `~681 mCPU` at idle.

### Chosen Solution
1. Switched `pkg/monitor/drift.go` to a **bounded symmetric denominator** `max(Actual, Predicted, 100 mCPU)`, keeping per-sample error strictly in `[0%, 100%]`.
2. Added `DriftMonitor.Reset()` invoked via `WatchAndReload`'s `onReload` callback (`pkg/predictor/reload.go`), clearing stale `pending` and `errorWindow` entries on Hot-Reload while preserving lifetime counters and the 30-minute retrain cooldown.
3. Increased `collector.py` default `LOOKBACK_MINUTES` from `25` to `60` so retraining Jobs capture idle, ramp-up, and peak load regimes together.

---

## 10. Forgetting to Re-Apply Modified Deployment Manifests (`--dry-run=false`)

### What Happened
After editing `04-deployment.yaml` on `k8s-master` to set `--dry-run=false`, the controller Pod kept logging `cur=1` while Boutique pods stayed flat (`1/1`) because the running Pod (`AGE 17m`) had not yet received `kubectl apply -f 04-deployment.yaml`.

### Chosen Solution
Applied `04-deployment.yaml` explicitly (leaving `03-configmap.yaml` untouched), verified `dryRun=false` in startup logs, and immediately observed `frontend` and `currencyservice` scaling dynamically up to **20 replicas** via quota borrowing.

---

## 11. Custom Cluster Ingress & Helm Service Discovery Conflicts

### What Happened
1. **Gateway Port Separation:** The cluster already exposed Google Online Boutique via **NGINX Gateway Fabric** on `NodePort 30080` (`/` PathPrefix) and `30443`. Exposing controller `/metrics` on `30080` would collide with Boutique's root `HTTPRoute`.
2. **Helm Release DNS Mismatch:** Hardcoding `prometheus-kube-prometheus-prometheus` failed with `no such host` because `kube-prometheus-stack` was installed under Helm release `prometheus-stack` (`prometheus-stack-kube-prom-prometheus.monitoring.svc.cluster.local:9090`).

### Chosen Solution
Exposed controller metrics on a dedicated `NodePort: 30085` (`05-service.yaml`) and verified exact cluster service names via `kubectl get svc -A | grep -i prometheus` before deploying.

---

## 12. Exact Feature Multicollinearity in OLS (`traffic_slope = current - lag_1m`)

### What Happened
During migration and re-evaluation on a 6-node HA Kubernetes cluster (`v1.35.11`, `containerd 2.4.2`, `Cilium eBPF`), training standard Ordinary Least Squares (`LinearRegression`) on 93 paired samples caused severe numerical instability: the fitted weights exploded to `[-1320.5, +1320.6, -0.058, +1320.6]`, producing catastrophic negative predictions (`-5269 mCPU`) under small telemetry jitter.

### Root Cause
Because `traffic_slope` is defined as `traffic_current - traffic_lag_1m`, the 4-feature matrix $X$ is **rank-deficient** (exact linear dependence $x_4 = x_1 - x_2$), making $X^\top X$ singular in float32/float64 OLS.

### Chosen Solution
Replaced `LinearRegression()` with **L2-regularized Ridge Regression (`Ridge(alpha=1e4)`)** in `mlops/train.py`. Ridge eliminates multicollinearity weight explosion (`W = [0.0558, 0.0210, -0.0583, 0.0351]`), preserves linear extrapolation under unseen traffic surges, and exports to the **exact same 286-byte ONNX `LinearRegressor` artifact** with zero changes to the Go CGo inference engine.

---

## 13. Single-Replica CPU Throttling Bias During `--dry-run` Offline Collection

### What Happened
Collecting training telemetry while the controller was in `--dry-run=true` kept bottlenecked microservices (`frontend`, `currencyservice`) pinned at `1` replica with a `200m` CPU limit. Under 120–250 Locust users, total cluster CPU plateaued due to cgroups CPU throttling rather than reflecting true unthrottled demand, biasing the offline regression intercept upward.

### Chosen Solution
Collect baseline training telemetry under **unthrottled autoscaling** (e.g., during reactive scaling or pre-scaled replicas) so Prometheus captures the true physical CPU-to-network-packet slope across idle, moderate, and peak load regimes before deploying proactive forecasting.
