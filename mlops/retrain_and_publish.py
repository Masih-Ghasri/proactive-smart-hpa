import base64
import json
import os
import ssl
import sys
import urllib.request

# Ensure project root is importable
sys.path.insert(0, os.getcwd())
from telemetry import collector
from mlops import train


def publish_model_to_configmap(model_path: str, cm_name: str, cm_namespace: str) -> None:
    """Patches a Kubernetes ConfigMap's binaryData['model.onnx'] using In-Cluster ServiceAccount credentials."""
    token_path = "/var/run/secrets/kubernetes.io/serviceaccount/token"
    ca_path = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"

    if not os.path.exists(token_path):
        print("[!] Not running inside Kubernetes (no serviceaccount token); skipping ConfigMap patch.")
        return

    with open(token_path, "r", encoding="utf-8") as f:
        token = f.read().strip()

    with open(model_path, "rb") as f:
        model_b64 = base64.b64encode(f.read()).decode("ascii")

    api_host = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
    api_port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
    url = f"https://{api_host}:{api_port}/api/v1/namespaces/{cm_namespace}/configmaps/{cm_name}"

    payload = json.dumps({"binaryData": {"model.onnx": model_b64}}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="PATCH",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/strategic-merge-patch+json",
        },
    )

    ctx = ssl.create_default_context(cafile=ca_path)
    with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
        print(f"[✓] Patched ConfigMap {cm_namespace}/{cm_name} (HTTP {resp.status})")


def main() -> None:
    print("=== Step 1/3: Collecting fresh telemetry from Prometheus ===")
    collector.main()

    print("=== Step 2/3: Retraining Linear Regression & exporting ONNX ===")
    train.main()

    cm_name = os.environ.get("MODEL_CONFIGMAP_NAME", "")
    cm_ns = os.environ.get("MODEL_CONFIGMAP_NAMESPACE", "smart-hpa-system")
    if cm_name:
        print(f"=== Step 3/3: Publishing {train.MODEL_OUTPUT_PATH} to ConfigMap {cm_ns}/{cm_name} ===")
        publish_model_to_configmap(train.MODEL_OUTPUT_PATH, cm_name, cm_ns)
    else:
        print("=== Step 3/3: MODEL_CONFIGMAP_NAME not set; skipping K8s publish ===")


if __name__ == "__main__":
    main()
