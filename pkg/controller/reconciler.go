package controller

import (
	"context"
	"log"
	"math"
	"time"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/scaler"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/telemetry"
)

// TelemetryProvider abstracts Prometheus metric fetching.
type TelemetryProvider interface {
	FetchTrafficFeatures(ctx context.Context) (telemetry.TrafficFeatures, error)
	FetchPerServiceCPU(ctx context.Context) (map[string]float64, error)
}

// CPUPredictor abstracts ONNX inference.
type CPUPredictor interface {
	Predict(trafficCurrent, trafficLag1m, trafficLag2m, trafficSlope float32) (float32, error)
}

// ClusterScaler abstracts Kubernetes Deployment inspection and scaling.
type ClusterScaler interface {
	ListDeploymentStates(ctx context.Context, namespace string, minR, maxR int32, targetUtil float64) ([]scaler.ServiceState, error)
	ScaleDeployment(ctx context.Context, namespace, name string, replicas int32) error
}

// Config configures the Proactive Smart HPA Reconciler and its Safety Guards.
type Config struct {
	Namespace           string
	MinReplicas         int32
	MaxReplicas         int32
	TargetUtilPct       float64
	MaxSafeClusterCPU   float64       // Upper safety ceiling in mCPU for ONNX predictions
	MinGrowthFactor     float64       // Lower clamp for proactive scaling ratio (e.g., 0.25)
	MaxGrowthFactor     float64       // Upper clamp for proactive scaling ratio (e.g., 4.0)
	StabilizationWindow time.Duration // Cooldown before allowing scale-down (e.g., 45s)
	DryRun              bool          // If true, logs decisions without mutating K8s Deployments
	DisableProactive    bool          // If true, skips ONNX forecasting (growthFactor=1.0, B2 ablation)
	DisableBorrowing    bool          // If true, disables Smart HPA Algorithm 2 quota borrowing (B3 ablation)
}

// ReconcileResult summarizes one 15-second control loop execution.
type ReconcileResult struct {
	Mode               string // "PROACTIVE_ONNX" or "REACTIVE_FALLBACK"
	PredictedTotalCPU  float64
	ActualTotalCPU     float64
	GrowthFactor       float64
	Decisions          []scaler.ScalingDecision
}

// Reconciler orchestrates telemetry, ONNX forecasting, Smart HPA balancing, and K8s scaling.
type Reconciler struct {
	cfg           Config
	telemetry     TelemetryProvider
	predictor     CPUPredictor
	cluster       ClusterScaler
	lastScaleUpAt map[string]time.Time
	nowFunc       func() time.Time
}

// NewReconciler constructs a Reconciler with default safety bounds if unset.
func NewReconciler(cfg Config, tel TelemetryProvider, pred CPUPredictor, k8s ClusterScaler) *Reconciler {
	if cfg.MinReplicas <= 0 {
		cfg.MinReplicas = 1
	}
	if cfg.MaxReplicas <= 0 {
		cfg.MaxReplicas = 5
	}
	if cfg.TargetUtilPct <= 0 {
		cfg.TargetUtilPct = 0.70
	}
	if cfg.MaxSafeClusterCPU <= 0 {
		cfg.MaxSafeClusterCPU = 50000 // 50 cores safety ceiling
	}
	if cfg.MinGrowthFactor <= 0 {
		cfg.MinGrowthFactor = 0.25
	}
	if cfg.MaxGrowthFactor <= 0 {
		cfg.MaxGrowthFactor = 4.0
	}
	if cfg.StabilizationWindow <= 0 {
		cfg.StabilizationWindow = 45 * time.Second
	}

	return &Reconciler{
		cfg:           cfg,
		telemetry:     tel,
		predictor:     pred,
		cluster:       k8s,
		lastScaleUpAt: make(map[string]time.Time),
		nowFunc:       time.Now,
	}
}

// ReconcileOnce executes a single control loop tick.
func (r *Reconciler) ReconcileOnce(ctx context.Context) (ReconcileResult, error) {
	states, err := r.cluster.ListDeploymentStates(
		ctx, r.cfg.Namespace, r.cfg.MinReplicas, r.cfg.MaxReplicas, r.cfg.TargetUtilPct,
	)
	if err != nil {
		return ReconcileResult{}, err
	}

	perSvcCPU, err := r.telemetry.FetchPerServiceCPU(ctx)
	if err != nil {
		// Safety guard: if per-service CPU cannot be fetched, do not mutate replicas blindly.
		return ReconcileResult{}, err
	}

	var actualTotal float64
	for _, s := range states {
		actualTotal += perSvcCPU[s.Name]
	}

	// Compute proactive growth factor via ONNX, with automatic Reactive Fallback on any anomaly.
	mode := "PROACTIVE_ONNX"
	growthFactor := 1.0
	var predictedTotal float64

	if r.cfg.DisableProactive {
		mode = "REACTIVE_ONLY"
		predictedTotal = actualTotal
	} else {
		features, featErr := r.telemetry.FetchTrafficFeatures(ctx)
		if featErr != nil {
			mode = "REACTIVE_FALLBACK"
			log.Printf("[SAFETY GUARD] Traffic fetch failed (%v); falling back to reactive CPU", featErr)
		} else {
			pred, predErr := r.predictor.Predict(features.Current, features.Lag1m, features.Lag2m, features.Slope)
			predictedTotal = float64(pred)
			if predErr != nil || math.IsNaN(predictedTotal) || math.IsInf(predictedTotal, 0) ||
				predictedTotal <= 0 || predictedTotal > r.cfg.MaxSafeClusterCPU {
				mode = "REACTIVE_FALLBACK"
				log.Printf("[SAFETY GUARD] Invalid ONNX prediction (%.2f, err=%v); falling back to reactive CPU", predictedTotal, predErr)
			} else if actualTotal > 10.0 {
				growthFactor = clamp(predictedTotal/actualTotal, r.cfg.MinGrowthFactor, r.cfg.MaxGrowthFactor)
			}
		}
	}

	// Project each microservice's CPU demand 5 minutes ahead.
	for i := range states {
		actualSvcCPU := perSvcCPU[states[i].Name]
		states[i].ProjectedCPU = actualSvcCPU * growthFactor
	}

	// Run Smart HPA Algorithms 1 & 2 (or Algorithm 1 only when DisableBorrowing is set).
	var decisions []scaler.ScalingDecision
	if r.cfg.DisableBorrowing {
		decisions = scaler.ReconcileWithoutBorrowing(states)
	} else {
		decisions = scaler.Reconcile(states)
	}
	now := r.nowFunc()

	for i, d := range decisions {
		if d.Action == scaler.ActionScaleUp {
			r.lastScaleUpAt[d.Name] = now
		} else if d.Action == scaler.ActionScaleDown {
			// Stabilization window guard: prevent premature scale-down right after a scale-up.
			if lastUp, ok := r.lastScaleUpAt[d.Name]; ok && now.Sub(lastUp) < r.cfg.StabilizationWindow {
				decisions[i].FeasibleReplicas = d.CurrentReplicas
				decisions[i].Action = scaler.ActionNoScale
				continue
			}
		}

		if decisions[i].Action != scaler.ActionNoScale && !r.cfg.DryRun {
			if err := r.cluster.ScaleDeployment(ctx, r.cfg.Namespace, d.Name, decisions[i].FeasibleReplicas); err != nil {
				log.Printf("[ERROR] Failed to scale %s to %d: %v", d.Name, decisions[i].FeasibleReplicas, err)
			}
		}
	}

	return ReconcileResult{
		Mode:              mode,
		PredictedTotalCPU: predictedTotal,
		ActualTotalCPU:    actualTotal,
		GrowthFactor:      growthFactor,
		Decisions:         decisions,
	}, nil
}

func clamp(v, minVal, maxVal float64) float64 {
	if v < minVal {
		return minVal
	}
	if v > maxVal {
		return maxVal
	}
	return v
}
