package monitor

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/scaler"
)

func TestDriftMonitor_HealthyDoesNotTrigger(t *testing.T) {
	m := NewDriftMonitor(Config{
		PredictionHorizon:  5 * time.Minute,
		WindowSize:         10,
		MinVerifiedSamples: 5,
		DriftThreshold:     0.20,
		RetrainCooldown:    30 * time.Minute,
	})

	base := time.Unix(1000, 0)
	// Record 6 predictions of 1000 mCPU
	for i := 0; i < 6; i++ {
		m.RecordSnapshot(base.Add(time.Duration(i)*15*time.Second), 950, 1000, nil)
	}

	// 5 minutes later, actual CPU is 1050 mCPU (~4.7% error < 20%)
	for i := 0; i < 6; i++ {
		evalTime := base.Add(5*time.Minute + time.Duration(i)*15*time.Second)
		_, score, triggered := m.Evaluate(evalTime, 1050)
		if triggered {
			t.Fatalf("did not expect retrain trigger on healthy error (score=%.3f)", score)
		}
	}
}

func TestDriftMonitor_DetectsDriftAndRespectsCooldown(t *testing.T) {
	m := NewDriftMonitor(Config{
		PredictionHorizon:  5 * time.Minute,
		WindowSize:         10,
		MinVerifiedSamples: 4,
		DriftThreshold:     0.20,
		RetrainCooldown:    30 * time.Minute,
	})

	base := time.Unix(2000, 0)
	for i := 0; i < 6; i++ {
		m.RecordSnapshot(base.Add(time.Duration(i)*15*time.Second), 500, 500, nil)
	}

	// 5 minutes later, actual CPU surged to 1000 mCPU while model predicted 500 -> 50% error!
	triggeredCount := 0
	for i := 0; i < 6; i++ {
		evalTime := base.Add(5*time.Minute + time.Duration(i)*15*time.Second)
		_, _, triggered := m.Evaluate(evalTime, 1000)
		if triggered {
			triggeredCount++
		}
	}

	if triggeredCount != 1 {
		t.Fatalf("expected exactly 1 retrain trigger due to 30m cooldown, got %d", triggeredCount)
	}

	_, verified, retrains := m.Status()
	if verified != 6 || retrains != 1 {
		t.Fatalf("unexpected status: verified=%d retrains=%d", verified, retrains)
	}
}

func TestDriftMonitor_MetricsHandler(t *testing.T) {
	m := NewDriftMonitor(Config{})
	m.RecordSnapshot(time.Now(), 980.5, 1040.2, []scaler.ScalingDecision{
		{Name: "frontend", DesiredReplicas: 7, FeasibleReplicas: 7, BorrowedReplicas: 2},
		{Name: "adservice", DesiredReplicas: 1, FeasibleReplicas: 1, BorrowedReplicas: -2},
	})

	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rr := httptest.NewRecorder()
	m.MetricsHandler().ServeHTTP(rr, req)

	body := rr.Body.String()
	for _, want := range []string{
		"smart_hpa_actual_cpu_millicores 980.50",
		"smart_hpa_predicted_cpu_millicores 1040.20",
		`smart_hpa_borrowed_replicas{service="frontend"} 2`,
		`smart_hpa_borrowed_replicas{service="adservice"} -2`,
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("metrics output missing %q:\n%s", want, body)
		}
	}
}

func TestDriftMonitor_BoundedOnOutageAndReset(t *testing.T) {
	m := NewDriftMonitor(Config{
		PredictionHorizon:  5 * time.Minute,
		WindowSize:         10,
		MinVerifiedSamples: 4,
		DriftThreshold:     0.20,
		RetrainCooldown:    30 * time.Minute,
	})

	base := time.Unix(3000, 0)
	// Model predicted 3800m under peak load
	for i := 0; i < 4; i++ {
		m.RecordSnapshot(base.Add(time.Duration(i)*15*time.Second), 3500, 3800, nil)
	}

	// Abrupt traffic drop to idle (11m): symmetric error must stay <= 1.0 (100%), never 6134%!
	var score float64
	for i := 0; i < 4; i++ {
		_, score, _ = m.Evaluate(base.Add(5*time.Minute+time.Duration(i)*15*time.Second), 11)
	}
	if score > 1.0 || score <= 0.9 {
		t.Fatalf("expected bounded outage drift score in (0.9, 1.0], got %.4f", score)
	}

	// Reset on HotReload must clear rolling score back to 0 while keeping lifetime counters.
	m.Reset()
	newScore, verified, retrains := m.Status()
	if newScore != 0 {
		t.Fatalf("expected drift score 0 after Reset, got %.4f", newScore)
	}
	if verified != 4 || retrains != 1 {
		t.Fatalf("expected lifetime counters preserved (verified=4, retrains=1), got verified=%d retrains=%d", verified, retrains)
	}
}
