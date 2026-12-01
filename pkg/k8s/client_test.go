package k8s

import (
	"context"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
)

func TestListDeploymentStates_SkipsZeroReplicas(t *testing.T) {
	one := int32(1)
	zero := int32(0)

	cs := fake.NewSimpleClientset(
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "frontend", Namespace: "boutique"},
			Spec: appsv1.DeploymentSpec{
				Replicas: &one,
				Template: corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{
								Name: "server",
								Resources: corev1.ResourceRequirements{
									Requests: corev1.ResourceList{
										corev1.ResourceCPU: resource.MustParse("100m"),
									},
								},
							},
						},
					},
				},
			},
		},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "loadgenerator", Namespace: "boutique"},
			Spec: appsv1.DeploymentSpec{
				Replicas: &zero,
			},
		},
	)

	c := &Client{clientset: cs}
	states, err := c.ListDeploymentStates(context.Background(), "boutique", 1, 5, 0.70)
	if err != nil {
		t.Fatalf("ListDeploymentStates failed: %v", err)
	}
	if len(states) != 1 || states[0].Name != "frontend" {
		t.Fatalf("expected only active deployment 'frontend', got %+v", states)
	}
	if states[0].ResReqMillicores != 100 {
		t.Fatalf("expected 100m CPU request, got %.1f", states[0].ResReqMillicores)
	}
}
