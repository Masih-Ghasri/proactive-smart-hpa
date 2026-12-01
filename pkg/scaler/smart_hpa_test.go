package scaler

import "testing"

func TestReconcile_NormalNoBorrowing(t *testing.T) {
	services := []ServiceState{
		{
			Name:             "frontend",
			CurrentReplicas:  1,
			MinReplicas:      1,
			MaxReplicas:      5,
			ResReqMillicores: 100,
			TargetUtilPct:    0.70,
			ProjectedCPU:     210, // ceil(210 / 70) = 3 <= 5
		},
		{
			Name:             "adservice",
			CurrentReplicas:  2,
			MinReplicas:      1,
			MaxReplicas:      5,
			ResReqMillicores: 200,
			TargetUtilPct:    0.70,
			ProjectedCPU:     100, // ceil(100 / 140) = 1
		},
	}

	decisions := Reconcile(services)
	if decisions[0].FeasibleReplicas != 3 || decisions[0].Action != ActionScaleUp {
		t.Fatalf("frontend expected 3 ScaleUp, got %+v", decisions[0])
	}
	if decisions[0].BorrowedReplicas != 0 {
		t.Fatalf("expected 0 borrowed replicas, got %d", decisions[0].BorrowedReplicas)
	}
	if decisions[1].FeasibleReplicas != 1 || decisions[1].Action != ActionScaleDown {
		t.Fatalf("adservice expected 1 ScaleDown, got %+v", decisions[1])
	}
}

func TestReconcile_BorrowFromOverprovisioned(t *testing.T) {
	// Total cluster budget = 5*100 + 5*100 + 5*200 = 2000m
	services := []ServiceState{
		{
			Name:             "frontend",
			CurrentReplicas:  5,
			MinReplicas:      1,
			MaxReplicas:      5,
			ResReqMillicores: 100,
			TargetUtilPct:    0.70,
			ProjectedCPU:     490, // DR = ceil(490/70) = 7 (needs +2 replicas = +200m)
		},
		{
			Name:             "cartservice",
			CurrentReplicas:  2,
			MinReplicas:      1,
			MaxReplicas:      5,
			ResReqMillicores: 100,
			TargetUtilPct:    0.70,
			ProjectedCPU:     140, // DR = 2 (has 3 spare = 300m)
		},
		{
			Name:             "adservice",
			CurrentReplicas:  1,
			MinReplicas:      1,
			MaxReplicas:      5,
			ResReqMillicores: 200,
			TargetUtilPct:    0.70,
			ProjectedCPU:     140, // DR = 1 (has 4 spare = 800m)
		},
	}

	decisions := Reconcile(services)
	if decisions[0].FeasibleReplicas != 7 || decisions[0].BorrowedReplicas != 2 || decisions[0].Action != ActionScaleUp {
		t.Fatalf("frontend expected 7 (+2 borrowed) ScaleUp, got %+v", decisions[0])
	}

	// Verify total allocated max capacity does not exceed original cluster budget (2000m).
	var totalCap float64
	for i, d := range decisions {
		totalCap += float64(d.UpdatedMaxReplicas) * services[i].ResReqMillicores
	}
	if totalCap > 2000 {
		t.Fatalf("cluster capacity exceeded budget: got %.0fm, max 2000m", totalCap)
	}
}

func TestReconcile_PartialBorrowWhenPoolExhausted(t *testing.T) {
	services := []ServiceState{
		{
			Name:             "frontend",
			CurrentReplicas:  5,
			MinReplicas:      1,
			MaxReplicas:      5,
			ResReqMillicores: 100,
			TargetUtilPct:    0.70,
			ProjectedCPU:     700, // DR = 10 (needs +5 = 500m)
		},
		{
			Name:             "cartservice",
			CurrentReplicas:  3,
			MinReplicas:      1,
			MaxReplicas:      5,
			ResReqMillicores: 100,
			TargetUtilPct:    0.70,
			ProjectedCPU:     210, // DR = 3 (only 2 spare = 200m)
		},
	}

	decisions := Reconcile(services)
	if decisions[0].FeasibleReplicas != 7 || decisions[0].BorrowedReplicas != 2 {
		t.Fatalf("frontend expected 7 (+2 partial borrow), got %+v", decisions[0])
	}
	if decisions[1].UpdatedMaxReplicas != 3 {
		t.Fatalf("cartservice expected UpdatedMaxReplicas=3 after lending 2, got %d", decisions[1].UpdatedMaxReplicas)
	}
}
