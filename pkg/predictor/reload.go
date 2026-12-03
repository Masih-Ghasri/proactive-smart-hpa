package predictor

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"log"
	"os"
	"time"
)

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()

	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// WatchAndReload polls modelPath at the given interval and hot-reloads the ONNX session
// whenever the file's SHA-256 digest changes (compatible with K8s ConfigMap atomic symlinks).
// If onReload is non-nil, it is invoked after a successful reload.
func (p *Predictor) WatchAndReload(ctx context.Context, modelPath string, pollInterval time.Duration, onReload func()) {
	if pollInterval <= 0 {
		pollInterval = 15 * time.Second
	}
	lastHash, err := fileSHA256(modelPath)
	if err != nil {
		log.Printf("[HotReload] initial hash read failed for %s: %v", modelPath, err)
	}

	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			newHash, err := fileSHA256(modelPath)
			if err != nil || newHash == "" || newHash == lastHash {
				continue
			}
			if err := p.Reload(modelPath); err != nil {
				log.Printf("[HotReload] failed to reload %s (keeping old model): %v", modelPath, err)
				continue
			}
			lastHash = newHash
			log.Printf("[HotReload] Successfully hot-reloaded model %s (sha256=%.12s)", modelPath, newHash)
			if onReload != nil {
				onReload()
			}
		}
	}
}
