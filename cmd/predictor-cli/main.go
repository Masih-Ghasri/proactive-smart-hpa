package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"time"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/predictor"
	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/telemetry"
)

func main() {
	promURL := flag.String("prom-url", "http://192.168.230.11:30090", "Prometheus base URL")
	namespace := flag.String("namespace", "boutique", "Kubernetes namespace to monitor")
	modelPath := flag.String("model", "models/model.onnx", "Path to ONNX model file")
	flag.Parse()

	if err := predictor.InitEnvironment(""); err != nil {
		log.Fatalf("init ONNX environment: %v", err)
	}
	defer predictor.DestroyEnvironment()

	pred, err := predictor.NewPredictor(*modelPath)
	if err != nil {
		log.Fatalf("load ONNX model: %v", err)
	}
	defer pred.Close()

	prom := telemetry.NewPrometheusClient(*promURL, *namespace)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	tFetchStart := time.Now()
	features, err := prom.FetchTrafficFeatures(ctx)
	if err != nil {
		log.Fatalf("fetch traffic features: %v", err)
	}
	actualCPU, err := prom.FetchActualClusterCPU(ctx)
	if err != nil {
		log.Fatalf("fetch actual CPU: %v", err)
	}
	fetchDur := time.Since(tFetchStart)

	tInfStart := time.Now()
	predictedCPU, err := pred.Predict(features.Current, features.Lag1m, features.Lag2m, features.Slope)
	if err != nil {
		log.Fatalf("predict: %v", err)
	}
	infDur := time.Since(tInfStart)

	fmt.Printf("Traffic Features : current=%.2f, lag1m=%.2f, lag2m=%.2f, slope=%.2f\n",
		features.Current, features.Lag1m, features.Lag2m, features.Slope)
	fmt.Printf("Actual CPU (now) : %.2f mCPU\n", actualCPU)
	fmt.Printf("Predicted (t+5m) : %.2f mCPU\n", predictedCPU)
	fmt.Printf("Prometheus Fetch : %v | ONNX Inference: %v\n", fetchDur, infDur)
}
