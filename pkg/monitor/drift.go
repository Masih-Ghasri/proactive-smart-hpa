package monitor

import (
	"fmt"
	"math"
	"net/http"
	"sort"
	"sync"
	"time"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/scaler"
)

// Config defines parameters for online 5-minute prediction verification and Drift detection.
type Config struct {
	PredictionHorizon  time.Duration // How far ahead the model forecasts (default 5m)
	WindowSize         int           // Number of recent verified samples in rolling drift score (default 20)
	MinVerifiedSamples int           // Minimum verified samples required before triggering retrain (default 12)
	DriftThreshold     float64       // Mean relative error threshold (default 0.20 = 20%)
	MinActualFloor     float64       // Minimum denominator in mCPU to avoid idle division spikes (default 50.0)
	RetrainCooldown    time.Duration // Minimum time between retraining jobs (default 30m)
}

type pendingPrediction struct {
	TargetTime   time.Time
	PredictedCPU float64
}

// DriftMonitor compares 5-minute-old ONNX forecasts against live actual CPU,
// detects Concept/Data Drift, and exposes Prometheus metrics on /metrics.
type DriftMonitor struct {
	cfg             Config
	mu              sync.RWMutex
	pending         []pendingPrediction
	errorWindow     []float64
	lastActualCPU   float64
	lastPredCPU     float64
	lastDriftScore  float64
	verifiedTotal   uint64
	retrainTotal    uint64
	lastRetrainAt   time.Time
	lastDecisions   []scaler.ScalingDecision
}

// NewDriftMonitor creates a DriftMonitor with production-safe defaults.
func NewDriftMonitor(cfg Config) *DriftMonitor {
	if cfg.PredictionHorizon <= 0 {
		cfg.PredictionHorizon = 5 * time.Minute
	}
	if cfg.WindowSize <= 0 {
		cfg.WindowSize = 20
	}
	if cfg.MinVerifiedSamples <= 0 {
		cfg.MinVerifiedSamples = 12
	}
	if cfg.DriftThreshold <= 0 {
		cfg.DriftThreshold = 0.20
	}
	if cfg.MinActualFloor <= 0 {
		cfg.MinActualFloor = 100.0
	}
	if cfg.RetrainCooldown <= 0 {
		cfg.RetrainCooldown = 30 * time.Minute
	}

	return &DriftMonitor{
		cfg: cfg,
	}
}

// RecordSnapshot saves the latest control loop prediction (for verification after PredictionHorizon)
// along with the current scaling decisions for Prometheus exposition.
func (m *DriftMonitor) RecordSnapshot(now time.Time, actualCPU, predictedCPU float64, decisions []scaler.ScalingDecision) {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.lastActualCPU = actualCPU
	m.lastPredCPU = predictedCPU

	decisionsCopy := make([]scaler.ScalingDecision, len(decisions))
	copy(decisionsCopy, decisions)
	m.lastDecisions = decisionsCopy

	if predictedCPU > 0 && !math.IsNaN(predictedCPU) && !math.IsInf(predictedCPU, 0) {
		m.pending = append(m.pending, pendingPrediction{
			TargetTime:   now.Add(m.cfg.PredictionHorizon),
			PredictedCPU: predictedCPU,
		})
		// Bound pending queue memory in case of very fast ticks.
		if len(m.pending) > 500 {
			m.pending = m.pending[len(m.pending)-500:]
		}
	}
}

// Evaluate verifies any predictions whose TargetTime has arrived against actualCPU,
// updates the rolling DriftScore, and reports whether automated retraining should trigger.
func (m *DriftMonitor) Evaluate(now time.Time, actualCPU float64) (newlyVerified int, driftScore float64, triggerRetrain bool) {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.lastActualCPU = actualCPU

	remaining := m.pending[:0]
	for _, p := range m.pending {
		if !p.TargetTime.After(now) {
			// Bounded symmetric denominator keeps relative error strictly within [0, 1]
			// even during abrupt traffic drops (e.g., upstream outage or test stop).
			denom := math.Max(math.Max(actualCPU, p.PredictedCPU), m.cfg.MinActualFloor)
			relErr := math.Abs(actualCPU-p.PredictedCPU) / denom
			m.errorWindow = append(m.errorWindow, relErr)
			if len(m.errorWindow) > m.cfg.WindowSize {
				m.errorWindow = m.errorWindow[1:]
			}
			m.verifiedTotal++
			newlyVerified++
		} else {
			remaining = append(remaining, p)
		}
	}
	m.pending = remaining

	if len(m.errorWindow) == 0 {
		return newlyVerified, 0, false
	}

	var sum float64
	for _, e := range m.errorWindow {
		sum += e
	}
	m.lastDriftScore = sum / float64(len(m.errorWindow))

	if len(m.errorWindow) >= m.cfg.MinVerifiedSamples && m.lastDriftScore > m.cfg.DriftThreshold {
		if m.lastRetrainAt.IsZero() || now.Sub(m.lastRetrainAt) >= m.cfg.RetrainCooldown {
			m.lastRetrainAt = now
			m.retrainTotal++
			return newlyVerified, m.lastDriftScore, true
		}
	}

	return newlyVerified, m.lastDriftScore, false
}

// Reset clears pending predictions and the rolling error window after a model Hot-Reload
// so the newly loaded model is not judged on stale forecasts from the previous model.
// Lifetime counters and retrain cooldown timestamps are preserved.
func (m *DriftMonitor) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.pending = nil
	m.errorWindow = nil
	m.lastDriftScore = 0
}

// Status returns a consistent snapshot of current monitoring counters.
func (m *DriftMonitor) Status() (driftScore float64, verifiedTotal, retrainTotal uint64) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.lastDriftScore, m.verifiedTotal, m.retrainTotal
}

// MetricsHandler returns an HTTP handler exposing Prometheus text metrics on /metrics.
func (m *DriftMonitor) MetricsHandler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		m.mu.RLock()
		actual := m.lastActualCPU
		pred := m.lastPredCPU
		drift := m.lastDriftScore
		verified := m.verifiedTotal
		retrains := m.retrainTotal
		decisions := make([]scaler.ScalingDecision, len(m.lastDecisions))
		copy(decisions, m.lastDecisions)
		m.mu.RUnlock()

		sort.Slice(decisions, func(i, j int) bool {
			return decisions[i].Name < decisions[j].Name
		})

		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")

		fmt.Fprintln(w, "# HELP smart_hpa_actual_cpu_millicores Current measured total CPU usage across target namespace in millicores.")
		fmt.Fprintln(w, "# TYPE smart_hpa_actual_cpu_millicores gauge")
		fmt.Fprintf(w, "smart_hpa_actual_cpu_millicores %.2f\n", actual)

		fmt.Fprintln(w, "# HELP smart_hpa_predicted_cpu_millicores ONNX predicted total CPU demand 5 minutes ahead in millicores.")
		fmt.Fprintln(w, "# TYPE smart_hpa_predicted_cpu_millicores gauge")
		fmt.Fprintf(w, "smart_hpa_predicted_cpu_millicores %.2f\n", pred)

		fmt.Fprintln(w, "# HELP smart_hpa_prediction_drift_ratio Rolling mean relative prediction error ratio.")
		fmt.Fprintln(w, "# TYPE smart_hpa_prediction_drift_ratio gauge")
		fmt.Fprintf(w, "smart_hpa_prediction_drift_ratio %.4f\n", drift)

		fmt.Fprintln(w, "# HELP smart_hpa_verified_samples_total Total number of 5-minute-ahead predictions verified against actual CPU.")
		fmt.Fprintln(w, "# TYPE smart_hpa_verified_samples_total counter")
		fmt.Fprintf(w, "smart_hpa_verified_samples_total %d\n", verified)

		fmt.Fprintln(w, "# HELP smart_hpa_retraining_triggered_total Total number of automated retraining jobs triggered due to drift.")
		fmt.Fprintln(w, "# TYPE smart_hpa_retraining_triggered_total counter")
		fmt.Fprintf(w, "smart_hpa_retraining_triggered_total %d\n", retrains)

		if len(decisions) > 0 {
			fmt.Fprintln(w, "# HELP smart_hpa_desired_replicas Unconstrained desired replicas computed by Algorithm 1.")
			fmt.Fprintln(w, "# TYPE smart_hpa_desired_replicas gauge")
			for _, d := range decisions {
				fmt.Fprintf(w, "smart_hpa_desired_replicas{service=%q} %d\n", d.Name, d.DesiredReplicas)
			}

			fmt.Fprintln(w, "# HELP smart_hpa_feasible_replicas Final feasible replicas after Smart HPA quota balancing.")
			fmt.Fprintln(w, "# TYPE smart_hpa_feasible_replicas gauge")
			for _, d := range decisions {
				fmt.Fprintf(w, "smart_hpa_feasible_replicas{service=%q} %d\n", d.Name, d.FeasibleReplicas)
			}

			fmt.Fprintln(w, "# HELP smart_hpa_borrowed_replicas Net replicas borrowed (+) or lent (-) via Smart HPA Algorithm 2.")
			fmt.Fprintln(w, "# TYPE smart_hpa_borrowed_replicas gauge")
			for _, d := range decisions {
				fmt.Fprintf(w, "smart_hpa_borrowed_replicas{service=%q} %d\n", d.Name, d.BorrowedReplicas)
			}
		}
	})
}
