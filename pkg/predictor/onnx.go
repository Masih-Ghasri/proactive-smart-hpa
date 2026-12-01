package predictor

import (
	"fmt"
	"os"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	inputName  = "float_input"
	outputName = "variable"
)

// InitEnvironment initializes the global ONNX Runtime C++ environment once per process.
func InitEnvironment(libPath string) error {
	if libPath == "" {
		libPath = os.Getenv("ONNXRUNTIME_LIB_PATH")
	}
	if libPath == "" {
		libPath = "/usr/local/lib/libonnxruntime.so"
	}
	ort.SetSharedLibraryPath(libPath)
	return ort.InitializeEnvironment()
}

// DestroyEnvironment tears down the global ONNX Runtime environment on shutdown.
func DestroyEnvironment() error {
	return ort.DestroyEnvironment()
}

// Predictor wraps an ONNX Runtime session for thread-safe, hot-reloadable CPU demand inference.
type Predictor struct {
	mu        sync.RWMutex
	session   *ort.DynamicAdvancedSession
	modelPath string
}

// NewPredictor loads an ONNX model from disk into an inference session.
func NewPredictor(modelPath string) (*Predictor, error) {
	sess, err := newSession(modelPath)
	if err != nil {
		return nil, err
	}
	return &Predictor{
		session:   sess,
		modelPath: modelPath,
	}, nil
}

func newSession(modelPath string) (*ort.DynamicAdvancedSession, error) {
	sess, err := ort.NewDynamicAdvancedSession(
		modelPath,
		[]string{inputName},
		[]string{outputName},
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create ONNX session from %s: %w", modelPath, err)
	}
	return sess, nil
}

// Predict forecasts total cluster CPU demand (in millicores) 5 minutes ahead.
func (p *Predictor) Predict(trafficCurrent, trafficLag1m, trafficLag2m, trafficSlope float32) (float32, error) {
	inputData := []float32{trafficCurrent, trafficLag1m, trafficLag2m, trafficSlope}
	inputTensor, err := ort.NewTensor(ort.NewShape(1, 4), inputData)
	if err != nil {
		return 0, fmt.Errorf("failed to create input tensor: %w", err)
	}
	defer inputTensor.Destroy()

	outputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 1))
	if err != nil {
		return 0, fmt.Errorf("failed to create output tensor: %w", err)
	}
	defer outputTensor.Destroy()

	p.mu.RLock()
	sess := p.session
	if sess == nil {
		p.mu.RUnlock()
		return 0, fmt.Errorf("predictor session is closed")
	}
	err = sess.Run([]ort.Value{inputTensor}, []ort.Value{outputTensor})
	p.mu.RUnlock()

	if err != nil {
		return 0, fmt.Errorf("ONNX inference failed: %w", err)
	}

	out := outputTensor.GetData()
	if len(out) == 0 {
		return 0, fmt.Errorf("ONNX returned empty output tensor")
	}
	return out[0], nil
}

// Reload atomically swaps the active ONNX session with a newly trained model file.
// If loading the new model fails, the existing session remains active.
func (p *Predictor) Reload(newModelPath string) error {
	if newModelPath == "" {
		newModelPath = p.modelPath
	}
	newSess, err := newSession(newModelPath)
	if err != nil {
		return err
	}

	p.mu.Lock()
	oldSess := p.session
	p.session = newSess
	p.modelPath = newModelPath
	p.mu.Unlock()

	if oldSess != nil {
		_ = oldSess.Destroy()
	}
	return nil
}

// Close releases the underlying C++ ONNX Runtime session resources.
func (p *Predictor) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.session != nil {
		err := p.session.Destroy()
		p.session = nil
		return err
	}
	return nil
}
