# LLMs for Infrastructure Engineers Part 2

## **Model Anatomy**

A model is an algorithm trained on a specific dataset to produce inferences or predictions. As infrastructure engineers, we treat models largely as a black box. Our concern is running them reliably and at scale so end users get fast, correct predictions.

Any model consists of three components:

1. **Model Weights (Parameters):** The learned values (weights and biases) produced during training. This is the artifact we store, version, and load into memory at serving time. Its size (often GBs to hundreds of GBs for LLMs) drives most of our storage, memory, and GPU decisions.
2. **Model Architecture:** The structure that defines how the weights are organized and how data flows through them, such as the number and type of layers in a neural network. Transformers are one well-known architecture. During training, data moves forward through the layers and gradients propagate backward to update the weights. At inference time, only the forward pass runs.
3. **Model Code:** The code that implements the architecture and executes it, typically written with frameworks like PyTorch or TensorFlow. It defines the layers, loads the weights, and runs the forward pass to produce an output.

In practice, serving a model means loading the model weights into memory, running the model code on compatible hardware, and exposing the results through an API.

In the code below, the weights learned during training are saved to a file and then loaded into a fresh instance of the same architecture for serving. The served model runs only the forward pass to make an inference on new data it has never seen.

```python
import torch
import torch.nn as nn

# ---------------------------------------------------------------
# 1. MODEL ARCHITECTURE + MODEL CODE
#    The class defines the structure (layers) and the forward pass.
#    The same definition is used for both training and serving.
# ---------------------------------------------------------------
class SimpleClassifier(nn.Module):
    def __init__(self, in_features=4, hidden=16, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------------------
# TRAINING: model definition + loss, optimizer, backward pass
# ---------------------------------------------------------------
def train_and_save(path="model_weights.pt"):
    model = SimpleClassifier()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Dummy data standing in for a real dataset
    X = torch.randn(256, 4)
    y = torch.randint(0, 3, (256,))

    model.train()
    for epoch in range(20):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)   # forward pass
        loss.backward()               # backward pass (training only)
        optimizer.step()              # update weights

    # ---------------------------------------------------------------
    # 2. MODEL WEIGHTS
    #    state_dict is the learned parameters: the artifact we store,
    #    version, and ship to the serving environment.
    # ---------------------------------------------------------------
    torch.save(model.state_dict(), path)
    print(f"Saved weights to {path}")

# ---------------------------------------------------------------
# SERVING: same architecture + load weights + forward pass only
# ---------------------------------------------------------------
def load_for_serving(path="model_weights.pt"):
    model = SimpleClassifier()                     # rebuild architecture
    model.load_state_dict(torch.load(path))        # load weights
    model.eval()                                   # inference mode
    return model

def print_model_weights(model):
    for name, tensor in model.state_dict().items():
        print(f"\n{name} (shape={tuple(tensor.shape)})")
        print(tensor)

def predict(model, features):
    with torch.no_grad():                          # no gradients, no backward pass
        logits = model(torch.tensor(features).float().unsqueeze(0))
        return logits.argmax(dim=1).item()

if __name__ == "__main__":
    train_and_save()
    model = load_for_serving()
    print_model_weights(model)
    print("Prediction:", predict(model, [0.5, -1.2, 0.3, 0.8]))
```

```
Saved weights to model_weights.pt

net.0.weight (shape=(16, 4))
tensor([[-0.3677, -0.2668, -0.0592, -0.3144],
        [ 0.3622,  0.4396,  0.0295, -0.5571],
        [ 0.6182,  0.1501, -0.0661,  0.4204],
        [-0.1749,  0.2048,  0.1993, -0.0977],
        [-0.0413,  0.2366, -0.5493,  0.2882],
        [ 0.3663, -0.4740, -0.1160,  0.4280],
        [ 0.2957, -0.1824,  0.6523, -0.4098],
        [ 0.2979,  0.0617,  0.3291,  0.1062],
        [-0.0805,  0.3748, -0.3391,  0.3949],
        [-0.0892,  0.3856, -0.2310,  0.0805],
        [ 0.0939, -0.3184,  0.3950, -0.4924],
        [-0.3188,  0.1753,  0.2275,  0.1823],
        [-0.3587, -0.0047, -0.1416, -0.3231],
        [-0.0364,  0.2895, -0.3581, -0.4585],
        [-0.0269,  0.2323,  0.1952, -0.0993],
        [-0.0044, -0.1912,  0.6532,  0.0807]])

net.0.bias (shape=(16,))
tensor([-0.2265,  0.3041, -0.0228, -0.2160, -0.0965,  0.2786,  0.1155,  0.3231,
        -0.2384, -0.2419, -0.4627,  0.2210,  0.3837,  0.4480, -0.2626,  0.2409])

net.2.weight (shape=(3, 16))
tensor([[ 0.1644, -0.2713,  0.0814, -0.0721, -0.0460,  0.2249,  0.2405, -0.1266,
          0.1214,  0.1434, -0.0891, -0.1178, -0.0756,  0.0296, -0.2542,  0.1681],
        [-0.3542, -0.1043, -0.1451, -0.1913,  0.2705,  0.0491,  0.3861,  0.1494,
          0.1905, -0.0082,  0.1586,  0.1999, -0.1559, -0.1642, -0.1947,  0.3704],
        [ 0.1993,  0.1926,  0.0647, -0.1317, -0.1576, -0.0845,  0.0117,  0.0718,
         -0.1798,  0.0498, -0.1585, -0.1968,  0.1217,  0.0993,  0.1906, -0.0527]])

net.2.bias (shape=(3,))
tensor([-0.0430, -0.0112,  0.0111])
Prediction: 1
```

## Inference Serving Framework

Once a model is trained and we have the weights, architecture, and code from the model anatomy, it's time to serve it to user requests. We can use inference serving frameworks like vLLM or SGLang for this. At its core, an inference serving framework has two layers:

1. **Engine:** Loads the weights, batches incoming requests, manages the KV cache, and runs the model on the GPU.
2. **Server:** Sits on top of the engine, handles the networking, and exposes an OpenAI-compatible API so clients can talk to the engine without knowing anything about how it runs.

Together, the engine and server form the model server that handles user traffic.

## Running model server locally:

We can run vLLM locally to serve a model and make an inference. I am using `Qwen/Qwen2.5-0.5B-Instruct`, which has 0.5B parameters. At 2 bytes per parameter (bf16), that works out to roughly 1GB. That is a handy rule of thumb for bigger models too: parameters times bytes per parameter gives you the weight footprint before you account for the KV cache or anything else.

A note on my setup: I am running this on a Mac, so the logs show Metal and MLX through the vllm-metal plugin. 

```python
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash
```

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

```json
(APIServer pid=70194) INFO ... Resolved architecture: Qwen2ForCausalLM
(APIServer pid=70194) INFO ... Using max model len 32768
(EngineCore pid=70667) INFO ... Initializing a V1 LLM engine (v0.34.0) with config: model='Qwen/Qwen2.5-0.5B-Instruct', dtype=torch.bfloat16, max_seq_len=32768, tensor_parallel_size=1, enable_prefix_caching=True, enable_chunked_prefill=True ...
(EngineCore pid=70667) INFO ... MLX-LM model loaded in 26.95s: Qwen/Qwen2.5-0.5B-Instruct |  988MB /  988MB, 77.0MB/s  
(EngineCore pid=70667) INFO ... CPU KV cache size: 1,279,936 tokens, Maximum concurrency for 32,768 tokens per request: 39.06x
(EngineCore pid=70667) INFO ... init engine (profile, create kv cache, warmup model) took 7.59 s
(APIServer pid=70194) INFO ... Starting vLLM server on http://0.0.0.0:8000
(APIServer pid=70194) INFO ... Route: /v1/chat/completions, Methods: POST
(APIServer pid=70194) INFO ... Route: /v1/completions, Methods: POST
(APIServer pid=70194) INFO ... Route: /v1/models, Methods: GET
(APIServer pid=70194) INFO ... Route: /health, Methods: GET
(APIServer pid=70194) INFO ... Route: /metrics, Methods: GET
```

A few things in there map directly to what we just talked about:

- **Two processes.** `APIServer` and `EngineCore` have different PIDs. That is the server/engine split, running live.
- **Architecture resolution.** vLLM read the models config, saw `Qwen2ForCausalLM`, and matched it to code it already has. We'll come back to this in the formats section.
- **KV cache.** The engine sizes its KV cache at startup and reports how many tokens it can hold and how many concurrent full-length requests that supports. This number will matter a lot when we talk about capacity planning.
- **Routes.** `/v1/chat/completions` is the OpenAI-compatible API, `/health` is your liveness/readiness probe target, and `/metrics` is a Prometheus endpoint. As infra people, those last two are the ones we all care about most.

Now Lets send a request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Explain kubernetes deployment in two sentences."}]
  }'
```

```json
{
  "id": "chatcmpl-b7fd4c4ea9d67ecb",
  "object": "chat.completion",
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Deployment is the process of creating and managing replicas of an application's code or configuration across multiple nodes within a Kubernetes cluster to ensure that the application can scale up or down based on demand."
    },
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 39, "total_tokens": 77, "completion_tokens": 38}
}
```

The API server records the following:

```json
(APIServer pid=70194) INFO 12-01 14:02:02 [loggers.py:335] Engine 000: Avg prompt throughput: 3.9 tokens/s, Avg generation throughput: 3.8 tokens/s, Running: 0 reqs, Waiting: 0 reqs, CPU KV cache usage: 0.0%, Prefix cache hit rate: 0.0%
```

This line is a tiny dashboard, and it tells you most of what you need to know about the health of a model server:

- **Avg prompt / generation throughput:** Tokens per second, averaged over the last 10 seconds. Prompt throughput counts `prefill` tokens and generation throughput counts decode tokens. Our one request had 39 prompt tokens (`prefill`) and 38 generated tokens (`decode`), and 39 / 10s = 3.9 and 38 / 10s = 3.8. Ten seconds later, with no traffic, both read zero.
- **Running / Waiting:** Requests the engine is actively processing versus requests queued behind them. A growing Waiting count means you are out of capacity, which makes it the first signal I would look at for autoscaling.
- **KV cache usage:** The fraction of the KV cache blocks currently in use. It says "CPU" here because of my Mac setup. On an NVIDIA GPU it reads "GPU KV cache usage". When this nears 100%, the engine has to queue or preempt requests.
- **Prefix cache hit rate:** How often a new request reuses cached KV blocks from earlier requests with a shared prefix, like a common system prompt. It is 0% here because we have sent exactly one request and there was nothing to reuse.

The same numbers are exposed on the `/metrics` endpoint we saw in the routes list, so Prometheus can collect them, and you can alert on queue depth and KV cache pressure. 

Let us resend the same prompt and see what he API server records:

```json
(APIServer pid=70194) INFO 12-01 14:39:02 [loggers.py:335] Engine 000: Avg prompt throughput: 0.7 tokens/s, Avg generation throughput: 3.7 tokens/s, Running: 1 reqs, Waiting: 0 reqs, CPU KV cache usage: 0.0%, Prefix cache hit rate: 41.0%
INFO:     127.0.0.1:54023 - "POST /v1/chat/completions HTTP/1.1" 200 OK

```

**Prefix cache hit rate** jumped from 0% to 41%. The KV cache is stored in 16-token blocks; the vLLM logs show it,

```json
(EngineCore pid=70667) INFO 12-01 13:40:00 [interface.py:786] Setting kv cache block size to 16 for METAL_ATTN backend(s).
(EngineCore pid=70667) INFO 12-01 13:40:00 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=70667) INFO 12-01 13:40:00 [cache_policy.py:1266] Paged attention: using --gpu-memory-utilization=0.92
```

And our 39-token prompt fills two of them (32 tokens), with 7 left over. The second request reused those two cached blocks and only ran prefill on the last 7 tokens, which is why prompt throughput dropped from 3.9 to 0.7 tokens/s. The hit rate is 32 cached tokens out of 78 looked up across both requests, or 41%. Generation throughput barely moved, because prefix caching skips prefill work but every output token still has to be decoded.

Next:

In the next blog, let us see how we can run this in Kubernetes and explore a model server Orchestrator like KServe.