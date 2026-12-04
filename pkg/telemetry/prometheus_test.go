package telemetry

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/predictor"
)

func TestFetchTrafficFeaturesMock(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query().Get("query")
		var val string
		switch {
		case strings.Contains(q, "offset 2m"):
			val = "4500.0"
		case strings.Contains(q, "offset 1m"):
			val = "5000.0"
		default:
			val = "5800.0"
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[{"metric":{},"value":[1795100000,"` + val + `"]}]}}`))
	}))
	defer srv.Close()

	client := NewPrometheusClient(srv.URL, "boutique")
	features, err := client.FetchTrafficFeatures(context.Background())
	if err != nil {
		t.Fatalf("FetchTrafficFeatures failed: %v", err)
	}

	if features.Current != 5800 || features.Lag1m != 5000 || features.Lag2m != 4500 || features.Slope != 800 {
		t.Fatalf("unexpected features: %+v", features)
	}
}

func TestQueryScalarEmptyReturnsErrNoData(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[]}}`))
	}))
	defer srv.Close()

	client := NewPrometheusClient(srv.URL, "boutique")
	_, err := client.QueryScalar(context.Background(), "up")
	if !errors.Is(err, ErrNoData) {
		t.Fatalf("expected ErrNoData, got %v", err)
	}
}

func TestLivePrometheusToONNX(t *testing.T) {
	promURL := os.Getenv("PROMETHEUS_URL")
	if promURL == "" {
		t.Skip("PROMETHEUS_URL not set; skipping live cluster integration test")
	}

	if err := predictor.InitEnvironment(""); err != nil {
		t.Fatalf("InitEnvironment failed: %v", err)
	}
	defer predictor.DestroyEnvironment()

	modelPath := filepath.Join("..", "..", "models", "model.onnx")
	pred, err := predictor.NewPredictor(modelPath)
	if err != nil {
		t.Fatalf("NewPredictor failed: %v", err)
	}
	defer pred.Close()

	client := NewPrometheusClient(promURL, "boutique")
	ctx := context.Background()

	features, err := client.FetchTrafficFeatures(ctx)
	if err != nil {
		t.Fatalf("FetchTrafficFeatures live failed: %v", err)
	}

	actualCPU, err := client.FetchActualClusterCPU(ctx)
	if err != nil {
		t.Fatalf("FetchActualClusterCPU live failed: %v", err)
	}

	predictedCPU, err := pred.Predict(features.Current, features.Lag1m, features.Lag2m, features.Slope)
	if err != nil {
		t.Fatalf("Predict failed: %v", err)
	}

	t.Logf("Live Traffic Features: %+v", features)
	t.Logf("Actual Cluster CPU right now: %.2f mCPU", actualCPU)
	t.Logf("Predicted Cluster CPU (t+5m): %.2f mCPU", predictedCPU)
}
