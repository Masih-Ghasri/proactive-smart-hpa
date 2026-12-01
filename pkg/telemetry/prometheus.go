package telemetry

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ErrNoData is returned when Prometheus responds with status "success" but an empty result vector.
var ErrNoData = errors.New("prometheus returned empty result")

// TrafficFeatures holds the 4 time-series inputs expected by model.onnx.
type TrafficFeatures struct {
	Current float32
	Lag1m   float32
	Lag2m   float32
	Slope   float32
}

// PrometheusClient queries the Prometheus HTTP API v1 for cluster telemetry.
type PrometheusClient struct {
	baseURL    string
	namespace  string
	httpClient *http.Client
}

// NewPrometheusClient creates a Prometheus API client targeting the given base URL and K8s namespace.
func NewPrometheusClient(baseURL, namespace string) *PrometheusClient {
	return &PrometheusClient{
		baseURL:   baseURL,
		namespace: namespace,
		httpClient: &http.Client{
			Timeout: 5 * time.Second,
		},
	}
}

type promResponse struct {
	Status string `json:"status"`
	Error  string `json:"error,omitempty"`
	Data   struct {
		ResultType string `json:"resultType"`
		Result     []struct {
			Metric map[string]string `json:"metric"`
			Value  [2]any            `json:"value"`
		} `json:"result"`
	} `json:"data"`
}

// QueryScalar executes an instant PromQL query that returns a single scalar/vector value.
func (c *PrometheusClient) QueryScalar(ctx context.Context, promQL string) (float64, error) {
	endpoint := fmt.Sprintf("%s/api/v1/query?query=%s", c.baseURL, url.QueryEscape(promQL))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return 0, fmt.Errorf("failed to build prometheus request: %w", err)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return 0, fmt.Errorf("prometheus request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("prometheus returned HTTP %d", resp.StatusCode)
	}

	var parsed promResponse
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return 0, fmt.Errorf("failed to decode prometheus response: %w", err)
	}
	if parsed.Status != "success" {
		return 0, fmt.Errorf("prometheus query error: %s", parsed.Error)
	}
	if len(parsed.Data.Result) == 0 {
		return 0, ErrNoData
	}

	valStr, ok := parsed.Data.Result[0].Value[1].(string)
	if !ok {
		return 0, fmt.Errorf("unexpected prometheus value type: %T", parsed.Data.Result[0].Value[1])
	}
	val, err := strconv.ParseFloat(valStr, 64)
	if err != nil {
		return 0, fmt.Errorf("failed to parse prometheus float %q: %w", valStr, err)
	}
	return val, nil
}

// FetchTrafficFeatures fetches current, 1m-lag, and 2m-lag packet rates concurrently
// and computes the 1-minute traffic slope.
func (c *PrometheusClient) FetchTrafficFeatures(ctx context.Context) (TrafficFeatures, error) {
	queries := [3]string{
		fmt.Sprintf(`sum(rate(container_network_receive_packets_total{namespace=%q}[1m]))`, c.namespace),
		fmt.Sprintf(`sum(rate(container_network_receive_packets_total{namespace=%q}[1m] offset 1m))`, c.namespace),
		fmt.Sprintf(`sum(rate(container_network_receive_packets_total{namespace=%q}[1m] offset 2m))`, c.namespace),
	}

	var vals [3]float64
	var errs [3]error
	var wg sync.WaitGroup
	wg.Add(3)

	for i := 0; i < 3; i++ {
		go func(idx int) {
			defer wg.Done()
			vals[idx], errs[idx] = c.QueryScalar(ctx, queries[idx])
		}(i)
	}
	wg.Wait()

	for i, err := range errs {
		if err != nil {
			return TrafficFeatures{}, fmt.Errorf("failed to fetch traffic feature[%d]: %w", i, err)
		}
	}

	current := float32(vals[0])
	lag1m := float32(vals[1])
	lag2m := float32(vals[2])

	return TrafficFeatures{
		Current: current,
		Lag1m:   lag1m,
		Lag2m:   lag2m,
		Slope:   current - lag1m,
	}, nil
}

// FetchActualClusterCPU returns the current total CPU usage across the namespace in millicores.
func (c *PrometheusClient) FetchActualClusterCPU(ctx context.Context) (float32, error) {
	q := fmt.Sprintf(
		`sum(rate(container_cpu_usage_seconds_total{namespace=%q, pod!="", container!="POD"}[1m]))`,
		c.namespace,
	)
	cores, err := c.QueryScalar(ctx, q)
	if err != nil {
		return 0, err
	}
	return float32(cores * 1000.0), nil
}

// FetchPerServiceCPU returns current CPU usage (in millicores) aggregated by Deployment name.
func (c *PrometheusClient) FetchPerServiceCPU(ctx context.Context) (map[string]float64, error) {
	q := fmt.Sprintf(
		`sum(rate(container_cpu_usage_seconds_total{namespace=%q, pod!="", container!="POD"}[1m])) by (pod)`,
		c.namespace,
	)
	endpoint := fmt.Sprintf("%s/api/v1/query?query=%s", c.baseURL, url.QueryEscape(q))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to build prometheus request: %w", err)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("prometheus request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("prometheus returned HTTP %d", resp.StatusCode)
	}

	var parsed promResponse
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return nil, fmt.Errorf("failed to decode prometheus response: %w", err)
	}
	if parsed.Status != "success" {
		return nil, fmt.Errorf("prometheus query error: %s", parsed.Error)
	}

	perService := make(map[string]float64)
	for _, item := range parsed.Data.Result {
		podName := item.Metric["pod"]
		valStr, ok := item.Value[1].(string)
		if !ok || podName == "" {
			continue
		}
		cores, err := strconv.ParseFloat(valStr, 64)
		if err != nil {
			continue
		}
		svcName := podToDeploymentName(podName)
		perService[svcName] += cores * 1000.0
	}
	return perService, nil
}

// podToDeploymentName extracts the Deployment name from a standard K8s Pod name
// (e.g., "redis-cart-558f8d8d44-fhdg9" -> "redis-cart").
func podToDeploymentName(podName string) string {
	lastDash := strings.LastIndex(podName, "-")
	if lastDash <= 0 {
		return podName
	}
	prefix := podName[:lastDash]
	secondLastDash := strings.LastIndex(prefix, "-")
	if secondLastDash <= 0 {
		return podName
	}
	return prefix[:secondLastDash]
}
