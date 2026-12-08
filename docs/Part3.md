# LLMs for Infrastructure Engineers – Part 3

## Manual Deployment & Model Server Operator

This blog covers manual deployment to Kubernetes and using a model server operator like `kserve`.

<!--more-->

### Manual Deployment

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
- **Startup time.** The init container downloads the model every time a pod starts. For a 0.5B-parameter model, that is a minor annoyance, but just imagine the huge models out there in the wild 🙂 Downloading tens or hundreds of GBs on every start makes scale-out slow and expensive.
- **GPU scheduling.** On GPU nodes, we need node selectors, taints, and tolerations so that only workloads that need a GPU land there.
- **Routing.** With one replica, a plain Service is enough. With many, we want LLM-aware routing that knows about queue depth and cached prefixes, not just round robin.
- **Growing complexity.** Every new model brings different resources, arguments and scaling needs, and the YAML multiplies.

### Model Server Operator

Earlier, we ran a model server by hand with a Deployment and a Service. Now let's use a model serving operator instead. KServe adds custom resources that describe what we want to serve, and its controller turns them into the Kubernetes objects we wrote manually. We'll use the classic `InferenceService` API here. KServe also has a newer `LLMInferenceService` built for LLM workloads, which I'll cover separately.

You can read about the core resources here [https://kserve.github.io/website/docs/concepts/resources#clusterservingruntime--servingruntime](https://kserve.github.io/website/docs/concepts/resources#clusterservingruntime--servingruntime) 

KServe describes model serving with a few custom resources:

- **ClusterServingRuntime**: Defines how a model gets served: the container image, arguments, probes, and resources. We define it once and reuse it for many models. We can write our own or use KServe's predefined runtimes.
- **InferenceService**: Describes a model we want to run: its format, which runtime to use, and where the weights live. KServe turns each one into the pods and services we wrote by hand earlier.
- **ClusterStorageContainer**: Tells KServe which container downloads models for a given URI scheme, like hf://. In our setup it runs as a download job that fills the local model cache, so we download a model once per node, not once per pod.
- **LocalModelNodeGroup**: Describes the group of nodes and the storage on them where cached models live.
- **LocalModelCache**: Says which model to download and keep in that cache, so pods on those nodes start from local disk.

I used these to deploy two small models: `SmolLM2-135M-Instruct` and `Qwen2.5-0.5B-Instruct`.

You can refer to the GitHub repo to deploy locally [https://github.com/kartheekakkur/llm-for-infra-engineers/tree/main/deploy/kserve](https://github.com/kartheekakkur/llm-for-infra-engineers/tree/main/deploy/kserve)

```yaml

apiVersion: serving.kserve.io/v1alpha1
kind: ClusterServingRuntime #Model Runtime that is defined once.
metadata:
  name: vllm-cpu-arm64
spec:
  supportedModelFormats:
    - name: vLLM
      version: "1"
      autoSelect: false

  containers:
    - name: kserve-container
      image: public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo:v0.25.0
      imagePullPolicy: IfNotPresent

      command:
        - python
        - -m
        - vllm.entrypoints.openai.api_server

      args:
        - --model=/mnt/models
        - --port=8080
        - --served-model-name={{.Name}}
        - --dtype=bfloat16
        - --max-model-len=4096
        - --max-num-seqs=4

      env:
        - name: VLLM_CPU_KVCACHE_SPACE
          value: "1"

      ports:
        - containerPort: 8080
          name: http1
          protocol: TCP

      startupProbe:
        httpGet:
          path: /health
          port: 8080
        periodSeconds: 10
        failureThreshold: 60

      readinessProbe:
        httpGet:
          path: /health
          port: 8080
        periodSeconds: 10

      resources:
        requests:
          cpu: "2"
          memory: 2Gi
        limits:
          cpu: "6"
          memory: 12Gi

      volumeMounts:
        - name: shm
          mountPath: /dev/shm

  volumes:
    - name: shm
      emptyDir:
        medium: Memory
        sizeLimit: 2Gi
```

```yaml
apiVersion: serving.kserve.io/v1alpha1
kind: ClusterStorageContainer # Storage Intiatialzer
metadata:
  name: hf-hub
spec:
  container:
    name: storage-initializer
    image: kserve/storage-initializer:0.21.0
    resources:
      requests:
        memory: 100Mi
        cpu: 100m
      limits:
        memory: 2Gi
        cpu: "1"
  supportedUriFormats:
    - prefix: hf://
  workloadType: localModelDownloadJob
```

```yaml

apiVersion: serving.kserve.io/v1beta1
kind: InferenceService # Runs the Inference
metadata:
  name: qwen-llm
  namespace: kserve-test
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 1
    model:
      modelFormat:
        name: vLLM
      runtime: vllm-cpu-arm64
      storageUri: hf://Qwen/Qwen2.5-0.5B-Instruct
```

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService # Runs the Inference
metadata:
  name: smollm-135m
  namespace: kserve-test
spec:
  predictor:
    model:
      modelFormat:
        name: vLLM
      runtime: vllm-cpu-arm64
      storageUri: hf://HuggingFaceTB/SmolLM2-135M-Instruct
```

I have both the models running with the same cluster runtime

```yaml
NAME                                     READY   STATUS    RESTARTS   AGE
qwen-llm-predictor-6cbf4f5c4d-pqrv7      1/1     Running   0          18h
smollm-135m-predictor-7ffb47b5cb-v2b6s   1/1     Running   0          24h
```

We can run the prediction port-forwarding to the respective services:

```json
 kubectl -n kserve-test port-forward svc/smollm-135m-predictor 8081:80
```

```json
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
  }'|jq
  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                 Dload  Upload   Total   Spent    Left  Speed
100  1183  100  1017  100   166    580     94  0:00:01  0:00:01 --:--:--   675
{
  "id": "chatcmpl-a2c8b14c6da655c4",
  "object": "chat.completion",
  "created": 1796417504,
  "model": "smollm-135m",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "\"Kubernetes deployment is the process of creating, configuring, and managing virtual machines or environments on Kubernetes, a massive open source container platform responsible for managing the connectivity between microservices on an application infrastructure. This allows for the efficient deployment of both high-availability and high speed applications, as well as threat protection.\"",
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
  "system_fingerprint": "vllm-0.25.0-887a87ff",
  "usage": {
    "prompt_tokens": 39,
    "total_tokens": 106,
    "completion_tokens": 67,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null,
  "prompt_token_ids": null,
  "prompt_text": null,
  "kv_transfer_params": null,
  "metrics": null
}
```

```yaml
kubectl -n kserve-test port-forward svc/qwen-llm-predictor 8080:80
```

```json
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
  }'|jq
  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                 Dload  Upload   Total   Spent    Left  Speed
100  1124  100   961  100   163     12      2  0:01:21  0:01:18  0:00:03   293
{
  "id": "chatcmpl-b01ae5fe5d9c24d9",
  "object": "chat.completion",
  "created": 1796417580,
  "model": "qwen-llm",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Kubernetes deployment is the process of defining and managing the resources required to run a containerized application or service within an infrastructure such as a cloud platform. This involves creating, scheduling, and managing containers across multiple nodes in order to achieve optimal performance and scalability for the application.",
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
  "system_fingerprint": "vllm-0.25.0-ed2357f7",
  "usage": {
    "prompt_tokens": 37,
    "total_tokens": 92,
    "completion_tokens": 55,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null,
  "prompt_token_ids": null,
  "prompt_text": null,
  "kv_transfer_params": null,
  "metrics": null
}
```

We deployed two models on the same runtime with a few lines of YAML each, and KServe handled the download, the pod, and the service. That covers the startup and growing YAML problems from the last post. Autoscaling on queue depth and LLM-aware routing are still ahead of us, and that's where the LLMInferenceService that uses llm-d and its Gateway API integration comes in.
