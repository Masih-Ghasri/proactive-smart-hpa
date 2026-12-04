package k8s

import (
	"context"
	"fmt"
	"time"

	"github.com/Masih-Ghasri/proactive-smart-hpa/pkg/scaler"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
)

// Client wraps Kubernetes client-go operations for reading and scaling Deployments.
type Client struct {
	clientset kubernetes.Interface
}

// NewClient initializes a Kubernetes client. If kubeconfig is empty, it uses InClusterConfig.
func NewClient(kubeconfig string) (*Client, error) {
	var cfg *rest.Config
	var err error
	if kubeconfig != "" {
		cfg, err = clientcmd.BuildConfigFromFlags("", kubeconfig)
	} else {
		cfg, err = rest.InClusterConfig()
	}
	if err != nil {
		return nil, fmt.Errorf("failed to load kubernetes config: %w", err)
	}

	cs, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("failed to create kubernetes clientset: %w", err)
	}
	return &Client{clientset: cs}, nil
}

// ListDeploymentStates reads all Deployments in a namespace and constructs initial ServiceState entries.
func (c *Client) ListDeploymentStates(
	ctx context.Context,
	namespace string,
	minReplicas, maxReplicas int32,
	targetUtilPct float64,
) ([]scaler.ServiceState, error) {
	deps, err := c.clientset.AppsV1().Deployments(namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, fmt.Errorf("failed to list deployments in %s: %w", namespace, err)
	}

	states := make([]scaler.ServiceState, 0, len(deps.Items))
	for _, d := range deps.Items {
		var currentR int32 = 1
		if d.Spec.Replicas != nil {
			currentR = *d.Spec.Replicas
		}
		// Skip intentionally scaled-to-zero Deployments (e.g., disabled loadgenerator)
		// so Smart HPA only manages active microservices and never wakes disabled workloads.
		if currentR == 0 {
			continue
		}

		// Sum CPU requests (in millicores) across containers in the pod template.
		var reqMillicores float64
		for _, container := range d.Spec.Template.Spec.Containers {
			if cpuQty, ok := container.Resources.Requests["cpu"]; ok {
				reqMillicores += float64(cpuQty.MilliValue())
			}
		}
		if reqMillicores <= 0 {
			reqMillicores = 100 // Safe default if requests are omitted
		}

		states = append(states, scaler.ServiceState{
			Name:             d.Name,
			CurrentReplicas:  currentR,
			MinReplicas:      minReplicas,
			MaxReplicas:      maxReplicas,
			ResReqMillicores: reqMillicores,
			TargetUtilPct:    targetUtilPct,
		})
	}
	return states, nil
}

// ScaleDeployment updates the replica count of a Deployment using the Kubernetes Scale subresource.
func (c *Client) ScaleDeployment(ctx context.Context, namespace, name string, replicas int32) error {
	scale, err := c.clientset.AppsV1().Deployments(namespace).GetScale(ctx, name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("failed to get scale for %s/%s: %w", namespace, name, err)
	}
	if scale.Spec.Replicas == replicas {
		return nil
	}
	scale.Spec.Replicas = replicas
	if _, err := c.clientset.AppsV1().Deployments(namespace).UpdateScale(ctx, name, scale, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("failed to update scale for %s/%s to %d: %w", namespace, name, replicas, err)
	}
	return nil
}

// TriggerRetrainJob spawns a Kubernetes batch/v1 Job to collect fresh Prometheus data,
// retrain model.onnx, and publish it into the shared ConfigMap for Hot-Reload.
func (c *Client) TriggerRetrainJob(
	ctx context.Context,
	controllerNamespace, targetNamespace, trainerImage, promURL, modelConfigMap string,
) (string, error) {
	jobName := fmt.Sprintf("smart-hpa-retrain-%d", time.Now().Unix())
	ttl := int32(300)
	backoff := int32(1)

	job := &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:      jobName,
			Namespace: controllerNamespace,
			Labels: map[string]string{
				"app": "smart-hpa-trainer",
			},
		},
		Spec: batchv1.JobSpec{
			TTLSecondsAfterFinished: &ttl,
			BackoffLimit:            &backoff,
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					ServiceAccountName: "smart-hpa-controller",
					RestartPolicy:      corev1.RestartPolicyNever,
					Containers: []corev1.Container{
						{
							Name:            "trainer",
							Image:           trainerImage,
							ImagePullPolicy: corev1.PullIfNotPresent,
							Env: []corev1.EnvVar{
								{Name: "PROMETHEUS_URL", Value: promURL},
								{Name: "TARGET_NAMESPACE", Value: targetNamespace},
								{Name: "MODEL_CONFIGMAP_NAME", Value: modelConfigMap},
								{Name: "MODEL_CONFIGMAP_NAMESPACE", Value: controllerNamespace},
							},
						},
					},
				},
			},
		},
	}

	created, err := c.clientset.BatchV1().Jobs(controllerNamespace).Create(ctx, job, metav1.CreateOptions{})
	if err != nil {
		return "", fmt.Errorf("failed to create retrain job: %w", err)
	}
	return created.Name, nil
}
