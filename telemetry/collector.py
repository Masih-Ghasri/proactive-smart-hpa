import urllib.request
import urllib.parse
import json
import csv
import time
import os

# Prometheus connection settings (overridable via environment variables in-cluster)
PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://192.168.230.11:30090")
TARGET_NAMESPACE = os.environ.get("TARGET_NAMESPACE", "boutique")
LOOKBACK_MINUTES = int(os.environ.get("LOOKBACK_MINUTES", "60"))
OUTPUT_DIR = "data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "dataset.csv")

# Sliding window and forecast horizon parameters
STEP_SECONDS = 15          # Sampling interval (15 seconds)
LAG_1M_STEPS = 4           # 1 minute ago (4 * 15s)
LAG_2M_STEPS = 8           # 2 minutes ago (8 * 15s)
LOOKAHEAD_STEPS = 20       # 5 minutes ahead (20 * 15s = 300s)


def query_prometheus_range(query, start_time, end_time, step):
    """Execute a Prometheus query_range request and return the time-series result."""
    url = (
        f"{PROMETHEUS_URL}/api/v1/query_range?"
        f"query={urllib.parse.quote(query)}&"
        f"start={start_time}&end={end_time}&step={step}s"
    )
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=10) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        if result.get("status") != "success":
            raise Exception(f"Prometheus query failed: {result}")
        return result["data"]["result"]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Fetch last LOOKBACK_MINUTES of telemetry
    end_time = int(time.time())
    start_time = end_time - (LOOKBACK_MINUTES * 60)

    print(f"[*] Fetching telemetry data from Prometheus ({PROMETHEUS_URL})...")
    print(f"[*] Time window: from {start_time} to {end_time} (Step: {STEP_SECONDS}s)")

    # 1. Exogenous workload metric (network receive packet rate)
    traffic_query = f'sum(rate(container_network_receive_packets_total{{namespace="{TARGET_NAMESPACE}"}}[1m]))'
    # 2. Total cluster CPU usage in cores across target namespace
    cpu_total_query = f'sum(rate(container_cpu_usage_seconds_total{{namespace="{TARGET_NAMESPACE}", pod!="", container!="POD"}}[1m]))'
    # 3. Frontend CPU usage in cores
    cpu_frontend_query = f'sum(rate(container_cpu_usage_seconds_total{{namespace="{TARGET_NAMESPACE}", pod=~"frontend-.*", container!="POD"}}[1m]))'

    traffic_raw = query_prometheus_range(traffic_query, start_time, end_time, STEP_SECONDS)
    cpu_total_raw = query_prometheus_range(cpu_total_query, start_time, end_time, STEP_SECONDS)
    cpu_frontend_raw = query_prometheus_range(cpu_frontend_query, start_time, end_time, STEP_SECONDS)

    if not traffic_raw or not cpu_total_raw:
        print("[!] Error: No data returned from Prometheus. Make sure the cluster is running and monitored.")
        return

    # Convert time-series arrays into {timestamp: value} maps
    traffic_dict = {int(pt[0]): float(pt[1]) for pt in traffic_raw[0]["values"]}
    cpu_total_dict = {int(pt[0]): float(pt[1]) * 1000.0 for pt in cpu_total_raw[0]["values"]}  # cores -> millicores
    cpu_front_dict = {int(pt[0]): float(pt[1]) * 1000.0 for pt in cpu_frontend_raw[0]["values"]} if cpu_frontend_raw else {}

    # Align common timestamps in chronological order
    common_timestamps = sorted(list(set(traffic_dict.keys()).intersection(set(cpu_total_dict.keys()))))
    print(f"[*] Retrieved {len(common_timestamps)} raw time-series data points.")

    # Build time-shifted feature/target dataset rows
    rows = []
    for i in range(LAG_2M_STEPS, len(common_timestamps) - LOOKAHEAD_STEPS):
        t = common_timestamps[i]
        t_lag1 = common_timestamps[i - LAG_1M_STEPS]
        t_lag2 = common_timestamps[i - LAG_2M_STEPS]
        t_future = common_timestamps[i + LOOKAHEAD_STEPS]

        traffic_current = traffic_dict[t]
        traffic_lag1 = traffic_dict[t_lag1]
        traffic_lag2 = traffic_dict[t_lag2]
        traffic_slope = traffic_current - traffic_lag1

        # Target: actual CPU consumption 5 minutes ahead
        target_cpu_total = cpu_total_dict[t_future]
        target_cpu_frontend = cpu_front_dict.get(t_future, 0.0)

        rows.append({
            "timestamp": t,
            "traffic_current": round(traffic_current, 2),
            "traffic_lag_1m": round(traffic_lag1, 2),
            "traffic_lag_2m": round(traffic_lag2, 2),
            "traffic_slope": round(traffic_slope, 2),
            "cpu_current_total_m": round(cpu_total_dict[t], 2),
            "target_cpu_frontend_5m": round(target_cpu_frontend, 2),
            "target_cpu_total_5m": round(target_cpu_total, 2),
        })

    # Write aligned dataset to CSV
    fieldnames = [
        "timestamp",
        "traffic_current",
        "traffic_lag_1m",
        "traffic_lag_2m",
        "traffic_slope",
        "cpu_current_total_m",
        "target_cpu_frontend_5m",
        "target_cpu_total_5m",
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[✓] Successfully generated dataset with {len(rows)} paired samples!")
    print(f"[✓] Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
