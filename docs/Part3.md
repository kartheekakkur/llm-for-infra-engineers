# Manual Deploy and KServe

Kubernetes is the standard way platform teams run workloads, and a model server is no exception. We can deploy and expose it with plain Kubernetes resources, so let us start there with a Deployment and a Service.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm
  namespace: llm
spec:
  replicas: 1
  strategy:
    type: Recreate
  selector:
    matchLabels:
      app: vllm
  template:
    metadata:
      labels:
        app: vllm
    spec:
      enableServiceLinks: false
      initContainers:
        - name: download-model
          image: python:3.12-slim
          command: ["sh", "-c"]
          args:
            - |
              pip install --no-cache-dir -q huggingface_hub && \
              python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='/mnt/models')"
          volumeMounts:
            - name: models
              mountPath: /mnt/models
      containers:
        - name: vllm
          # CPU build, not vllm/vllm-openai, since my lab environment does not support any GPUs
          image: public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo:v0.25.0
          imagePullPolicy: IfNotPresent
          args:
            - "--model=/mnt/models"
            - "--served-model-name=Qwen/Qwen2.5-0.5B-Instruct"
            - "--dtype=bfloat16"
            - "--max-model-len=4096"
            - "--max-num-seqs=4"
            - "--port=8000"
          env:
            - name: VLLM_CPU_KVCACHE_SPACE   # GiB reserved for KV cache
              value: "4"
          ports:
            - containerPort: 8000
          resources:
            requests:
              cpu: "4"
              memory: 8Gi
            limits:
              cpu: "6"
              memory: 12Gi
          startupProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 10
            failureThreshold: 60      # up to 10 min for model load on CPU
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 10
          volumeMounts:
            - name: models
              mountPath: /mnt/models
            - name: shm
              mountPath: /dev/shm
      volumes:
        - name: models
          emptyDir:
            sizeLimit: 4Gi
        - name: shm
          emptyDir:
            medium: Memory
            sizeLimit: 2Gi
---
apiVersion: v1
kind: Service
metadata:
  name: vllm
  namespace: llm
spec:
  selector:
    app: vllm
  ports:
    - port: 8000
      targetPort: 8000
```

- **Init container.** It downloads `Qwen/Qwen2.5-0.5B-Instruct` into an `emptyDir` volume before vLLM starts. This is the init container pattern from the registry section, and the catch is that every new pod downloads the model again.
- **`/dev/shm`.** A memory-backed volume mounted here gives vLLM and PyTorch enough shared memory for multiprocessing. The default is only 64MB.
- **CPU build.** My lab has no GPU, so I'm using the vLLM CPU image instead of `vllm/vllm-openai`. A 0.5B model is small enough for this to work fine.

These are the arguments passed to the vLLM server:

- `-model=/mnt/models`: Loads the model from the mounted directory.
- `-served-model-name=Qwen/Qwen2.5-0.5B-Instruct`: The name clients use in the `model` field of API requests.
- `-dtype=bfloat16`: Runs weights and compute in 16-bit brain floating point, 2 bytes per parameter, so roughly 1GB for this model.
- `-max-model-len=4096`: Caps the context length per request at 4096 tokens.
- `-max-num-seqs=4`: Allows at most 4 requests to be batched together.
- `-port=8000`: The port for the HTTP API.

```yaml
╰─$ kubectl get all
NAME                        READY   STATUS    RESTARTS   AGE
pod/vllm-5dc5d76555-jr6kg   1/1     Running   0          5m53s

NAME           TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)    AGE
service/vllm   ClusterIP   10.108.191.250   <none>        8000/TCP   7d2h

NAME                   READY   UP-TO-DATE   AVAILABLE   AGE
deployment.apps/vllm   1/1     1            1           7d2h

NAME                              DESIRED   CURRENT   READY   AGE
replicaset.apps/vllm-54f945c59c   0         0         0       7d2h
replicaset.apps/vllm-59757fcc9b   0         0         0       7d2h
replicaset.apps/vllm-5b85db4fcc   0         0         0       7d2h
replicaset.apps/vllm-5dc5d76555   1         1         1       15m
```

We can port forward to the service and execute the inference similar to our local set up previously.

```yaml
kubectl -n llm port-forward svc/vllm 8000:8000
Forwarding from 127.0.0.1:8000 -> 8000
Forwarding from [::1]:8000 -> 8000
```

```json
╰─$ curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Explain kubernetes deployment  in two sentences."}]
  }'| jq
  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                 Dload  Upload   Total   Spent    Left  Speed
100  1168  100  1022  100   146    262     37  0:00:03  0:00:03 --:--:--   299
{
  "id": "chatcmpl-8f31dc0eb56f55da",
  "object": "chat.completion",
  "created": 1796233008,
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "A Kubernetes deployment is a way to scale and manage the lifecycle of containers on a cluster. It allows you to define how many replicas of your application should run at any given time, with automatic scaling based on resource usage or other conditions. This makes it easy to handle high traffic or large-scale deployments without having to manually manage each container instance.",
        "refusal": null,
        "annotations": null,
        "audio": null,
        "function_call": null,
        "reasoning": null
      },
      "logprobs": null,
      "finish_reason": "stop",
      "stop_reason": null,
      "token_ids": null,
      "routed_experts": null
    }
  ],
  "service_tier": null,
  "system_fingerprint": "vllm-0.25.0-9ac20ce9",
  "usage": {
    "prompt_tokens": 39,
    "total_tokens": 108,
    "completion_tokens": 69,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null,
  "prompt_token_ids": null,
  "prompt_text": null,
  "kv_transfer_params": null,
  "metrics": null
}
```

As we can see, a model server runs in Kubernetes like any other workload. But the cracks show quickly once we think about running it for real:

- **Autoscaling.** CPU is a poor signal for an LLM server. The metrics that matter are the ones we saw earlier, like queue depth and KV cache usage. Scaling on them is possible, but we would have to wire up the metrics pipeline and the scaling rules ourselves, for every model.
- **Startup time.** The init container downloads the model every time a pod starts. For a 0.5B-parameter model that is a minor annoyance, but just imagine the huge models out there in the wild 🙂 Downloading tens or hundreds of GBs on every start makes scale-out slow and expensive.
- **GPU scheduling.** On GPU nodes we need node selectors, taints and tolerations so that only workloads that need a GPU land there.
- **Routing.** With one replica, a plain Service is enough. With many, we want LLM-aware routing that knows about queue depth and cached prefixes, not just round robin.
- **Growing complexity.** Every new model brings different resources, arguments and scaling needs, and the YAML multiplies.