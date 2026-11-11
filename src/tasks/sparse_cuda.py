import torch
import torch.nn.functional as F

def sparse_recurrent_forward(spikes, recurrent_layer):
    """
    spikes: [batch_size, hidden_size]
    recurrent_layer: existing nn.Linear from snn.RLeaky

    Returns the same mathematical result as nn.Linear.
    """

    # Convert binary spikes to a sparse COO tensor
    sparse_spikes = spikes.to_sparse().coalesce()

    # Sparse [B, H] @ Dense [H, H]
    output = torch.sparse.mm(
        sparse_spikes,
        recurrent_layer.weight.T.contiguous()
    )

    if recurrent_layer.bias is not None:
        output = output + recurrent_layer.bias


    return output



B = 64
H = 500

device = torch.device("cuda")

spikes = (
    torch.rand(B, H, device=device) < 0.1
).float()

recurrent = torch.nn.Linear(H, H).to(device)

with torch.inference_mode():

    dense_output = recurrent(spikes)

    sparse_output = sparse_recurrent_forward(
        spikes,
        recurrent
    )

    print(
        "Max absolute difference:",
        (dense_output - sparse_output).abs().max().item()
    )





import torch
import pandas as pd
import time

def benchmark_recurrent(recurrent, batch_size=64, hidden=500):

    recurrent.eval()
    device = recurrent.weight.device
    results = []

    for activity in [0.01, 0.05, 0.10, 0.20, 0.50, 1.0]:

        spikes = (
            torch.rand(batch_size, hidden, device=device)
            < activity
        ).to(recurrent.weight.dtype)

        def dense_fn():
            return F.linear(
                spikes,
                recurrent.weight,
                recurrent.bias
            )

        def sparse_fn():
            return sparse_recurrent_forward(
                spikes,
                recurrent
            )

        # Warmup
        with torch.inference_mode():
            for _ in range(50):
                dense_fn()
                sparse_fn()

            def measure(fn, repetitions=500):

                torch.cuda.synchronize()
                start = time.perf_counter()

                for _ in range(repetitions):
                    fn()

                torch.cuda.synchronize()

                return (
                    time.perf_counter() - start
                ) / repetitions * 1000

            dense_ms = measure(dense_fn)
            sparse_ms = measure(sparse_fn)

        results.append({
            "Activity": activity,
            "Sparsity": 1 - activity,
            "Dense (ms)": dense_ms,
            "Sparse (ms)": sparse_ms,
            "Speedup": dense_ms / sparse_ms,
        })

    return results



results = benchmark_recurrent(
    recurrent,
    batch_size=64,
    hidden=500
)


print(pd.DataFrame(results).to_string(index=False))




import torch
import torch.nn.functional as F

B, H = 64, 500
device = "cuda"

spikes = (
    torch.rand(B, H, device=device) < 0.05
).float()

recurrent = torch.nn.Linear(H, H).to(device)

# Precompute outside the benchmark
sparse_spikes = spikes.to_sparse().coalesce()
weight_t = recurrent.weight.T.contiguous()

def dense_fn():
    return F.linear(
        spikes, recurrent.weight, recurrent.bias
    )

def sparse_conversion_fn():
    return spikes.to_sparse().coalesce()

def sparse_mm_fn():
    result = torch.sparse.mm(sparse_spikes, weight_t)
    return result + recurrent.bias

def sparse_full_fn():
    sparse = spikes.to_sparse().coalesce()
    result = torch.sparse.mm(sparse, weight_t)
    return result + recurrent.bias




import pandas as pd

def benchmark(fn, repetitions=1000, warmup=100):

    with torch.inference_mode():
        for _ in range(warmup):
            fn()

        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(repetitions):
            fn()

        end.record()
        torch.cuda.synchronize()

        return start.elapsed_time(end) / repetitions


results = {}

for name, fn in {
    "Dense": dense_fn,
    "Sparse conversion": sparse_conversion_fn,
    "Sparse multiplication": sparse_mm_fn,
    "Sparse full": sparse_full_fn,
}.items():

    results[name] = benchmark(fn)

df = pd.DataFrame(
    results.items(),
    columns=["Operation", "Time (ms)"]
)

print(df.to_string(index=False))

print(
    "\nSparse/Dense ratio:",
    results["Sparse full"] / results["Dense"]
)