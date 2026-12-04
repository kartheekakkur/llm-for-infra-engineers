# KServe vLLM Deployment

This directory contains the Kubernetes manifests and commands for serving two
small language models with KServe and vLLM on CPU nodes:

- `Qwen/Qwen2.5-0.5B-Instruct`
- `HuggingFaceTB/SmolLM2-135M-Instruct`

The sample runtime is configured for an ARM64 CPU lab environment and uses the
vLLM CPU release image. No GPU is required.

## Primitives

| File | Purpose |
| --- | --- |
| `ClusterServingRuntime.yaml` | Defines the vLLM server container and CPU resource settings. |
| `ClusterStorageContainer.yaml` | Enables downloading Hugging Face models with `hf://` storage URIs. |
| `local-model-cache.yaml` | Creates local storage and caches both models on a lab node. |
| `InferenceService-Qwen2.5-0.5B-Instruct.yaml` | Deploys Qwen through KServe. |
| `InferenceService-SmolLM2-135M-Instruct.yaml` | Deploys SmolLM2 through KServe. |
| `text` | Terminal command reference for installation, forwarding, and testing. |

The local model cache is currently configured for the node named `lab-1` and
uses `/models` for storage. Update `local-model-cache.yaml` if the node name or
storage path differs in your cluster.

## Prerequisites

- A Kubernetes cluster with at least 10 GiB of storage available
- `kubectl` and Helm configured for the cluster
- ARM64 nodes when using the current vLLM CPU image
- A Hugging Face access token for private or authenticated model downloads

## Install KServe

Install the KServe custom resource definitions and controllers:

```bash
helm install kserve-crd oci://ghcr.io/kserve/charts/kserve-crd \
  --version v0.21.0 \
  --namespace kserve \
  --create-namespace

helm install kserve-localmodel-crd oci://ghcr.io/kserve/charts/kserve-localmodel-crd \
  --version v0.21.0 \
  --namespace kserve

helm install kserve-localmodel-resources oci://ghcr.io/kserve/charts/kserve-localmodel-resources \
  --version v0.21.0 \
  --namespace kserve \
  --wait

helm install kserve-resources oci://ghcr.io/kserve/charts/kserve-resources \
  --version v0.21.0 \
  --namespace kserve \
  --set kserve.controller.deploymentMode=Standard \
  --wait
```

Wait for the KServe pods to become ready before applying the manifests:

```bash
kubectl -n kserve get pods
```

## Deploy the Models

Apply the runtime and storage configuration:

```bash
kubectl apply -f ClusterServingRuntime.yaml
kubectl apply -f ClusterStorageContainer.yaml
kubectl apply -f local-model-cache.yaml
```

Create the inference namespace and Hugging Face secret:

```bash
kubectl create namespace kserve-test

kubectl create secret generic hf-secret \
  --from-literal=HF_TOKEN=<your-hugging-face-token> \
  --namespace kserve-test
```

Deploy both `InferenceService` resources:

```bash
kubectl apply -f InferenceService-Qwen2.5-0.5B-Instruct.yaml
kubectl apply -f InferenceService-SmolLM2-135M-Instruct.yaml
```

Check deployment status:

```bash
kubectl -n kserve-test get inferenceservices
kubectl -n kserve-test get pods
```

Model startup can take several minutes on CPU. Wait until both predictor pods
report `Running` and `Ready`.

## Test the OpenAI-Compatible API

Forward the Qwen predictor service:

```bash
kubectl -n kserve-test port-forward svc/qwen-llm-predictor 8080:80
```

In another terminal, send a chat completion request:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-llm",
    "messages": [
      {
        "role": "user",
        "content": "Explain Kubernetes deployment in two sentences."
      }
    ]
  }'
```

For SmolLM2, use a second local port:

```bash
kubectl -n kserve-test port-forward svc/smollm-135m-predictor 8081:80
```

Then request a completion from port 8081:

```bash
curl http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smollm-135m",
    "messages": [
      {
        "role": "user",
        "content": "Explain Kubernetes deployment in two sentences."
      }
    ]
  }'
```

Both services expose vLLM's OpenAI-compatible `/v1/chat/completions` endpoint.
The `model` value must match the served model name configured in the
`InferenceService`.

## Cleanup

Delete the inference workloads and supporting resources:

```bash
kubectl delete -f InferenceService-Qwen2.5-0.5B-Instruct.yaml
kubectl delete -f InferenceService-SmolLM2-135M-Instruct.yaml
kubectl delete -f local-model-cache.yaml
kubectl delete -f ClusterStorageContainer.yaml
kubectl delete -f ClusterServingRuntime.yaml
kubectl delete namespace kserve-test
```
