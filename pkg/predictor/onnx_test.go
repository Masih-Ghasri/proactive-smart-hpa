package predictor

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestMain(m *testing.M) {
	if err := InitEnvironment(""); err != nil {
		panic(err)
	}
	code := m.Run()
	_ = DestroyEnvironment()
	os.Exit(code)
}

func modelPath() string {
	return filepath.Join("..", "..", "models", "model.onnx")
}

func TestPredictMatchesModel(t *testing.T) {
	p, err := NewPredictor(modelPath())
	if err != nil {
		t.Fatalf("NewPredictor failed: %v", err)
	}
	defer p.Close()

	// Exact sample: traffic_now=5800, lag1=5000, lag2=4500, slope=+800
	// Expected from 6-node Ridge model.onnx coefficients: ~1593.25 mCPU
	pred, err := p.Predict(5800, 5000, 4500, 800)
	if err != nil {
		t.Fatalf("Predict failed: %v", err)
	}

	expected := float32(1593.25)
	if math.Abs(float64(pred-expected)) > 1.0 {
		t.Fatalf("unexpected prediction: got %.4f, want ~%.2f", pred, expected)
	}
	t.Logf("Go ONNX Prediction for [5800, 5000, 4500, 800] = %.2f mCPU", pred)
}

func TestReload(t *testing.T) {
	p, err := NewPredictor(modelPath())
	if err != nil {
		t.Fatalf("NewPredictor failed: %v", err)
	}
	defer p.Close()

	if err := p.Reload(modelPath()); err != nil {
		t.Fatalf("Reload failed: %v", err)
	}

	pred, err := p.Predict(5800, 5000, 4500, 800)
	if err != nil {
		t.Fatalf("Predict after reload failed: %v", err)
	}
	if pred <= 0 {
		t.Fatalf("expected positive prediction after reload, got %.2f", pred)
	}
}

func BenchmarkPredict(b *testing.B) {
	p, err := NewPredictor(modelPath())
	if err != nil {
		b.Fatalf("NewPredictor failed: %v", err)
	}
	defer p.Close()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := p.Predict(5800, 5000, 4500, 800); err != nil {
			b.Fatalf("Predict failed: %v", err)
		}
	}
}
