package controller

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/scaler"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/telemetry"
)

type mockTelemetry struct {
	features telemetry.TrafficFeatures
	featErr  error
	perSvc   map[string]float64
	svcErr   error
}

func (m *mockTelemetry) FetchTrafficFeatures(ctx context.Context) (telemetry.TrafficFeatures, error) {
	return m.features, m.featErr
}
func (m *mockTelemetry) FetchPerServiceCPU(ctx context.Context) (map[string]float64, error) {
	return m.perSvc, m.svcErr
}

type mockPredictor struct {
	val float32
	err error
}

func (m *mockPredictor) Predict(c, l1, l2, s float32) (float32, error) {
	return m.val, m.err
}

type mockCluster struct {
	states []scaler.ServiceState
	scaled map[string]int32
}

func (m *mockCluster) ListDeploymentStates(ctx context.Context, ns string, minR, maxR int32, util float64) ([]scaler.ServiceState, error) {
	out := make([]scaler.ServiceState, len(m.states))
	copy(out, m.states)
	return out, nil
}
func (m *mockCluster) ScaleDeployment(ctx context.Context, ns, name string, replicas int32) error {
	m.scaled[name] = replicas
	return nil
}

func TestReconciler_ProactiveBorrowing(t *testing.T) {
	tel := &mockTelemetry{
		features: telemetry.TrafficFeatures{Current: 6000, Lag1m: 5000, Lag2m: 4500, Slope: 1000},
		perSvc: map[string]float64{
			"frontend":  250, // actual = 250m -> at 2x growth = 500m -> DR = ceil(500/70) = 8 > 5!
			"adservice": 50,  // actual = 50m  -> at 2x growth = 100m -> DR = ceil(100/140) = 1 (4 spare!)
		},
	}
	// Actual total = 300m, ONNX predicts 600m => growthFactor = 2.0
	pred := &mockPredictor{val: 600}
	k8s := &mockCluster{
		states: []scaler.ServiceState{
			{Name: "frontend", CurrentReplicas: 4, MinReplicas: 1, MaxReplicas: 5, ResReqMillicores: 100, TargetUtilPct: 0.70},
			{Name: "adservice", CurrentReplicas: 1, MinReplicas: 1, MaxReplicas: 5, ResReqMillicores: 200, TargetUtilPct: 0.70},
		},
		scaled: make(map[string]int32),
	}

	r := NewReconciler(Config{Namespace: "boutique", MinReplicas: 1, MaxReplicas: 5, TargetUtilPct: 0.70}, tel, pred, k8s)
	res, err := r.ReconcileOnce(context.Background())
	if err != nil {
		t.Fatalf("ReconcileOnce failed: %v", err)
	}
	if res.Mode != "PROACTIVE_ONNX" || res.GrowthFactor != 2.0 {
		t.Fatalf("expected PROACTIVE_ONNX with 2.0 growth, got %+v", res)
	}
	if k8s.scaled["frontend"] != 8 {
		t.Fatalf("expected frontend scaled to 8 via borrowing, got %d", k8s.scaled["frontend"])
	}
}

func TestReconciler_SafetyFallbackOnBadPrediction(t *testing.T) {
	tel := &mockTelemetry{
		perSvc: map[string]float64{"frontend": 200},
	}
	pred := &mockPredictor{val: -999, err: errors.New("corrupt tensor")}
	k8s := &mockCluster{
		states: []scaler.ServiceState{
			{Name: "frontend", CurrentReplicas: 2, MinReplicas: 1, MaxReplicas: 5, ResReqMillicores: 100, TargetUtilPct: 0.70},
		},
		scaled: make(map[string]int32),
	}

	r := NewReconciler(Config{Namespace: "boutique"}, tel, pred, k8s)
	res, err := r.ReconcileOnce(context.Background())
	if err != nil {
		t.Fatalf("ReconcileOnce failed: %v", err)
	}
	if res.Mode != "REACTIVE_FALLBACK" || res.GrowthFactor != 1.0 {
		t.Fatalf("expected REACTIVE_FALLBACK with 1.0 growth, got %+v", res)
	}
	// Reactive: 200 / 70 = ceil(2.85) = 3
	if k8s.scaled["frontend"] != 3 {
		t.Fatalf("expected reactive scale to 3, got %d", k8s.scaled["frontend"])
	}
}

func TestReconciler_StabilizationWindow(t *testing.T) {
	now := time.Unix(1000, 0)
	tel := &mockTelemetry{perSvc: map[string]float64{"frontend": 280}}
	pred := &mockPredictor{val: 280}
	k8s := &mockCluster{
		states: []scaler.ServiceState{
			{Name: "frontend", CurrentReplicas: 2, MinReplicas: 1, MaxReplicas: 5, ResReqMillicores: 100, TargetUtilPct: 0.70},
		},
		scaled: make(map[string]int32),
	}

	r := NewReconciler(Config{Namespace: "boutique", StabilizationWindow: 45 * time.Second}, tel, pred, k8s)
	r.nowFunc = func() time.Time { return now }

	// Tick 1: Scale up from 2 -> 4
	if _, err := r.ReconcileOnce(context.Background()); err != nil {
		t.Fatal(err)
	}
	if k8s.scaled["frontend"] != 4 {
		t.Fatalf("expected scale up to 4, got %d", k8s.scaled["frontend"])
	}

	// Tick 2 (15s later): load drops, DR=1, but stabilization window must block scale-down!
	now = now.Add(15 * time.Second)
	k8s.states[0].CurrentReplicas = 4
	tel.perSvc["frontend"] = 50
	pred.val = 50
	res2, err := r.ReconcileOnce(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if res2.Decisions[0].Action != scaler.ActionNoScale || k8s.scaled["frontend"] != 4 {
		t.Fatalf("expected scale down blocked by stabilization window, got %+v", res2.Decisions[0])
	}

	// Tick 3 (50s after scale-up): stabilization window expired -> scale down to 1!
	now = now.Add(35 * time.Second)
	res3, err := r.ReconcileOnce(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if res3.Decisions[0].Action != scaler.ActionScaleDown || k8s.scaled["frontend"] != 1 {
		t.Fatalf("expected scale down to 1 after window, got %+v (scaled=%d)", res3.Decisions[0], k8s.scaled["frontend"])
	}
}

func TestReconciler_AblationDisableProactiveAndBorrowing(t *testing.T) {
	tel := &mockTelemetry{
		features: telemetry.TrafficFeatures{Current: 6000, Lag1m: 5000, Lag2m: 4500, Slope: 1000},
		perSvc: map[string]float64{
			"frontend":  250, // Reactive DR=ceil(250/70)=4; Proactive 2x DR=ceil(500/70)=8
			"adservice": 50,
		},
	}
	pred := &mockPredictor{val: 600} // 2.0x growth
	baseStates := []scaler.ServiceState{
		{Name: "frontend", CurrentReplicas: 1, MinReplicas: 1, MaxReplicas: 5, ResReqMillicores: 100, TargetUtilPct: 0.70},
		{Name: "adservice", CurrentReplicas: 1, MinReplicas: 1, MaxReplicas: 5, ResReqMillicores: 200, TargetUtilPct: 0.70},
	}

	// B2: DisableProactive=true -> REACTIVE_ONLY, growth=1.0, frontend scales to 4 (not 8).
	k8sB2 := &mockCluster{states: baseStates, scaled: make(map[string]int32)}
	rB2 := NewReconciler(Config{Namespace: "boutique", DisableProactive: true}, tel, pred, k8sB2)
	resB2, err := rB2.ReconcileOnce(context.Background())
	if err != nil {
		t.Fatalf("B2 failed: %v", err)
	}
	if resB2.Mode != "REACTIVE_ONLY" || resB2.GrowthFactor != 1.0 || k8sB2.scaled["frontend"] != 4 {
		t.Fatalf("expected B2 REACTIVE_ONLY frontend=4, got mode=%s growth=%.2f scaled=%d", resB2.Mode, resB2.GrowthFactor, k8sB2.scaled["frontend"])
	}

	// B3: DisableBorrowing=true -> PROACTIVE_ONNX, growth=2.0, DR=8, but capped strictly at maxR=5.
	k8sB3 := &mockCluster{states: baseStates, scaled: make(map[string]int32)}
	rB3 := NewReconciler(Config{Namespace: "boutique", DisableBorrowing: true}, tel, pred, k8sB3)
	resB3, err := rB3.ReconcileOnce(context.Background())
	if err != nil {
		t.Fatalf("B3 failed: %v", err)
	}
	if resB3.Mode != "PROACTIVE_ONNX" || k8sB3.scaled["frontend"] != 5 {
		t.Fatalf("expected B3 PROACTIVE_ONNX frontend capped at 5, got mode=%s scaled=%d", resB3.Mode, k8sB3.scaled["frontend"])
	}
}
