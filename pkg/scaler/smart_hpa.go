package scaler

import (
	"math"
	"sort"
)

// ScaleAction represents the scaling decision for a microservice.
type ScaleAction string

const (
	ActionScaleUp   ScaleAction = "ScaleUp"
	ActionScaleDown ScaleAction = "ScaleDown"
	ActionNoScale   ScaleAction = "NoScale"
)

// ServiceState holds the current metrics, SLA bounds, and proactive CPU forecast for one microservice.
type ServiceState struct {
	Name             string
	CurrentReplicas  int32
	MinReplicas      int32
	MaxReplicas      int32
	ResReqMillicores float64 // CPU request per replica (e.g., 100m, 200m)
	TargetUtilPct    float64 // Target utilization ratio (e.g., 0.70 for 70%)
	ProjectedCPU     float64 // Forecasted total CPU demand (millicores) at t+5m
}

// ScalingDecision is the output of Smart HPA Algorithms 1 & 2 for a single microservice.
type ScalingDecision struct {
	Name               string
	CurrentReplicas    int32
	DesiredReplicas    int32 // Unconstrained DR_i from Algorithm 1
	FeasibleReplicas   int32 // Final feasible replica count after quota balancing
	UpdatedMaxReplicas int32 // Effective maxR_i (UmaxR_i) after borrowing/lending
	BorrowedReplicas   int32 // Positive if borrowed, negative if lent, 0 if unchanged
	Action             ScaleAction
}

// ComputeDesiredReplicas implements Algorithm 1 (Microservice Manager) Step 1.
func ComputeDesiredReplicas(s ServiceState) int32 {
	if s.ResReqMillicores <= 0 || s.TargetUtilPct <= 0 {
		return maxInt32(s.CurrentReplicas, s.MinReplicas)
	}
	targetPerPod := s.ResReqMillicores * s.TargetUtilPct
	dr := int32(math.Ceil(s.ProjectedCPU / targetPerPod))
	if dr < s.MinReplicas {
		dr = s.MinReplicas
	}
	return dr
}

// ReconcileWithoutBorrowing executes Algorithm 1 only, clamping each service strictly to its
// baseline [MinReplicas, MaxReplicas] without cross-service quota borrowing (used for B3 ablation).
func ReconcileWithoutBorrowing(services []ServiceState) []ScalingDecision {
	decisions := make([]ScalingDecision, len(services))
	for i, s := range services {
		dr := ComputeDesiredReplicas(s)
		feasible := dr
		if feasible > s.MaxReplicas {
			feasible = s.MaxReplicas
		}
		decisions[i] = ScalingDecision{
			Name:               s.Name,
			CurrentReplicas:    s.CurrentReplicas,
			DesiredReplicas:    dr,
			FeasibleReplicas:   feasible,
			UpdatedMaxReplicas: s.MaxReplicas,
			BorrowedReplicas:   0,
			Action:             determineAction(s.CurrentReplicas, feasible),
		}
	}
	return decisions
}

// Reconcile executes Smart HPA Algorithm 1 (decentralized) and, when any service hits maxReplicas,
// triggers Algorithm 2 (centralized Adaptive Resource Manager) to borrow spare capacity.
func Reconcile(services []ServiceState) []ScalingDecision {
	n := len(services)
	decisions := make([]ScalingDecision, n)
	needsBalancing := false

	for i, s := range services {
		dr := ComputeDesiredReplicas(s)
		decisions[i] = ScalingDecision{
			Name:               s.Name,
			CurrentReplicas:    s.CurrentReplicas,
			DesiredReplicas:    dr,
			FeasibleReplicas:   dr,
			UpdatedMaxReplicas: s.MaxReplicas,
		}
		if dr > s.MaxReplicas {
			needsBalancing = true
		}
	}

	// Fast path: all microservices fit within their own maxReplicas.
	if !needsBalancing {
		for i := range decisions {
			decisions[i].Action = determineAction(decisions[i].CurrentReplicas, decisions[i].FeasibleReplicas)
		}
		return decisions
	}

	// Centralized path (Algorithm 2): separate into underprovisioned and overprovisioned services.
	type svcResource struct {
		index    int
		replicas int32   // RequiredR or ResidualR
		res      float64 // Millicores needed or available
	}

	var underprov []svcResource
	var overprov []svcResource
	var totalOverprov float64

	for i, s := range services {
		dr := decisions[i].DesiredReplicas
		if dr > s.MaxReplicas {
			reqR := dr - s.MaxReplicas
			reqRes := float64(reqR) * s.ResReqMillicores
			underprov = append(underprov, svcResource{index: i, replicas: reqR, res: reqRes})
		} else {
			resR := s.MaxReplicas - dr
			resVal := float64(resR) * s.ResReqMillicores
			overprov = append(overprov, svcResource{index: i, replicas: resR, res: resVal})
			totalOverprov += resVal
		}
	}

	// Sort underprovisioned descending (most resource-starved service gets priority).
	sort.Slice(underprov, func(i, j int) bool {
		return underprov[i].res > underprov[j].res
	})

	remainingPool := totalOverprov
	for _, u := range underprov {
		s := services[u.index]
		dr := decisions[u.index].DesiredReplicas
		availR := int32(0)
		if s.ResReqMillicores > 0 {
			availR = int32(math.Floor(remainingPool / s.ResReqMillicores))
		}

		var feasibleR int32
		if availR >= u.replicas {
			feasibleR = dr
		} else if availR >= 1 {
			feasibleR = s.MaxReplicas + availR
		} else {
			feasibleR = s.MaxReplicas
		}

		usedRes := float64(feasibleR-s.MaxReplicas) * s.ResReqMillicores
		remainingPool -= usedRes

		decisions[u.index].FeasibleReplicas = feasibleR
		decisions[u.index].UpdatedMaxReplicas = feasibleR
		decisions[u.index].BorrowedReplicas = feasibleR - s.MaxReplicas
	}

	// Sort overprovisioned ascending and adjust their effective maxReplicas to reflect lent capacity.
	sort.Slice(overprov, func(i, j int) bool {
		return overprov[i].res < overprov[j].res
	})

	for _, o := range overprov {
		s := services[o.index]
		dr := decisions[o.index].DesiredReplicas
		availR := int32(0)
		if s.ResReqMillicores > 0 {
			availR = int32(math.Floor(remainingPool / s.ResReqMillicores))
		}

		var umaxR int32
		if availR >= o.replicas {
			umaxR = s.MaxReplicas
		} else if availR >= 1 {
			umaxR = dr + availR
		} else {
			umaxR = dr
		}

		keptRes := float64(umaxR-dr) * s.ResReqMillicores
		remainingPool -= keptRes

		decisions[o.index].FeasibleReplicas = dr
		decisions[o.index].UpdatedMaxReplicas = umaxR
		decisions[o.index].BorrowedReplicas = umaxR - s.MaxReplicas // negative when capacity was lent
	}

	for i := range decisions {
		decisions[i].Action = determineAction(decisions[i].CurrentReplicas, decisions[i].FeasibleReplicas)
	}
	return decisions
}

func determineAction(current, feasible int32) ScaleAction {
	if feasible > current {
		return ActionScaleUp
	}
	if feasible < current {
		return ActionScaleDown
	}
	return ActionNoScale
}

func maxInt32(a, b int32) int32 {
	if a > b {
		return a
	}
	return b
}
