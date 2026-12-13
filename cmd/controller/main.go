package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os/signal"
	"syscall"
	"time"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/controller"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/k8s"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/monitor"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/predictor"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/scaler"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/telemetry"
)

func main() {
	promURL := flag.String("prom-url", "http://prometheus-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090", "Prometheus base URL")
	namespace := flag.String("namespace", "boutique", "Target Kubernetes namespace to autoscale")
	controllerNS := flag.String("controller-namespace", "smart-hpa-system", "Namespace where the controller and retrain jobs run")
	modelPath := flag.String("model", "/app/models/model.onnx", "Path to ONNX model file")
	kubeconfig := flag.String("kubeconfig", "", "Path to kubeconfig (empty uses InClusterConfig)")
	interval := flag.Duration("interval", 15*time.Second, "Reconciliation loop interval")
	minR := flag.Int("min-replicas", 1, "Default minimum replicas per microservice")
	maxR := flag.Int("max-replicas", 5, "Default maximum replicas per microservice")
	targetUtil := flag.Float64("target-util", 0.70, "Target CPU utilization ratio (0.70 = 70%)")
	stabilization := flag.Duration("stabilization-window", 45*time.Second, "Cooldown before scale-down")
	metricsAddr := flag.String("metrics-addr", ":8080", "HTTP address for Prometheus /metrics endpoint")
	driftThreshold := flag.Float64("drift-threshold", 0.20, "Relative prediction error threshold triggering retraining (0.20 = 20%)")
	enableRetrain := flag.Bool("enable-retrain", true, "Trigger K8s retrain Job automatically when drift exceeds threshold")
	trainerImage := flag.String("trainer-image", "smart-hpa-trainer:v1", "Container image for automated retraining Job")
	modelConfigMap := flag.String("model-configmap", "smart-hpa-model", "ConfigMap name storing model.onnx")
	dryRun := flag.Bool("dry-run", false, "Log scaling decisions without mutating Kubernetes Deployments")
	disableProactive := flag.Bool("disable-proactive", false, "Disable ONNX proactive forecasting (B2: Reactive Smart HPA)")
	disableBorrowing := flag.Bool("disable-borrowing", false, "Disable Smart HPA quota borrowing (B3: Proactive HPA without borrowing)")
	flag.Parse()

	if err := predictor.InitEnvironment(""); err != nil {
		log.Fatalf("init ONNX environment: %v", err)
	}
	defer predictor.DestroyEnvironment()

	pred, err := predictor.NewPredictor(*modelPath)
	if err != nil {
		log.Fatalf("load ONNX model (%s): %v", *modelPath, err)
	}
	defer pred.Close()

	k8sClient, err := k8s.NewClient(*kubeconfig)
	if err != nil {
		log.Fatalf("init kubernetes client: %v", err)
	}

	promClient := telemetry.NewPrometheusClient(*promURL, *namespace)

	reconciler := controller.NewReconciler(
		controller.Config{
			Namespace:           *namespace,
			MinReplicas:         int32(*minR),
			MaxReplicas:         int32(*maxR),
			TargetUtilPct:       *targetUtil,
			StabilizationWindow: *stabilization,
			DryRun:              *dryRun,
			DisableProactive:    *disableProactive,
			DisableBorrowing:    *disableBorrowing,
		},
		promClient,
		pred,
		k8sClient,
	)

	driftMon := monitor.NewDriftMonitor(monitor.Config{
		PredictionHorizon:  5 * time.Minute,
		WindowSize:         20,
		MinVerifiedSamples: 12,
		DriftThreshold:     *driftThreshold,
		RetrainCooldown:    30 * time.Minute,
	})

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	// Start Prometheus /metrics HTTP server.
	mux := http.NewServeMux()
	mux.Handle("/metrics", driftMon.MetricsHandler())
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	srv := &http.Server{Addr: *metricsAddr, Handler: mux}
	go func() {
		log.Printf("[Metrics] Serving /metrics on %s", *metricsAddr)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Printf("[Metrics] HTTP server error: %v", err)
		}
	}()

	// Watch model.onnx for ConfigMap/PVC updates and hot-reload without restarting Pod.
	go pred.WatchAndReload(ctx, *modelPath, *interval, func() {
		driftMon.Reset()
		log.Println("[DriftDetector] Cleared stale forecast buffer after HotReload")
	})

	log.Printf("[SmartHPA] Controller started | ns=%s | interval=%s | dryRun=%v | retrain=%v | proactive=%v | borrowing=%v | model=%s",
		*namespace, *interval, *dryRun, *enableRetrain, !*disableProactive, !*disableBorrowing, *modelPath)

	ticker := time.NewTicker(*interval)
	defer ticker.Stop()

	runTick := func() {
		tickCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()

		now := time.Now()
		res, err := reconciler.ReconcileOnce(tickCtx)
		if err != nil {
			log.Printf("[SmartHPA] Reconcile error: %v", err)
			return
		}

		// Record snapshot & verify 5-minute-old forecasts for Concept Drift.
		driftMon.RecordSnapshot(now, res.ActualTotalCPU, res.PredictedTotalCPU, res.Decisions)
		verified, driftScore, triggerRetrain := driftMon.Evaluate(now, res.ActualTotalCPU)

		log.Printf("[SmartHPA] mode=%s actual=%.1fm pred_5m=%.1fm growth=%.2fx drift=%.1f%% (verified=%d)",
			res.Mode, res.ActualTotalCPU, res.PredictedTotalCPU, res.GrowthFactor, driftScore*100, verified)

		for _, d := range res.Decisions {
			if d.Action != scaler.ActionNoScale || d.BorrowedReplicas != 0 {
				log.Printf("  -> %-22s cur=%d DR=%d feasible=%d maxR=%d borrow=%+d action=%s",
					d.Name, d.CurrentReplicas, d.DesiredReplicas, d.FeasibleReplicas,
					d.UpdatedMaxReplicas, d.BorrowedReplicas, d.Action)
			}
		}

		if triggerRetrain {
			log.Printf("[DriftDetector] DRIFT ALERT: mean error %.1f%% > %.1f%% threshold!", driftScore*100, (*driftThreshold)*100)
			if *enableRetrain {
				jobName, jobErr := k8sClient.TriggerRetrainJob(
					tickCtx, *controllerNS, *namespace, *trainerImage, *promURL, *modelConfigMap,
				)
				if jobErr != nil {
					log.Printf("[DriftDetector] Failed to trigger retrain job: %v", jobErr)
				} else {
					log.Printf("[DriftDetector] Spawned Kubernetes retrain Job: %s/%s", *controllerNS, jobName)
				}
			}
		}
	}

	runTick()
	for {
		select {
		case <-ctx.Done():
			log.Println("[SmartHPA] Shutting down gracefully...")
			shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			_ = srv.Shutdown(shutCtx)
			cancel()
			return
		case <-ticker.C:
			runTick()
		}
	}
}
