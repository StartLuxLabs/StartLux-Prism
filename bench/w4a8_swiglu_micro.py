"""W4A8 SwiGLU + quantization on the engine's BF16 gate|up rows, one piece vs the default dispatch.

    python bench/w4a8_swiglu_micro.py [--ff 17408] [--t 1,16,64,128,384,1024,2048,4096] [--json FILE]

Median microseconds per call over alternating CUDA graph replays. No model required.
"""
import argparse
import json
import os
import statistics
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from startlux_prism.kernels import quant as KQ  # noqa: E402


def measure(ff, t, repeats, iters=20):
    gu = torch.randn(t, 2 * ff, device="cuda", dtype=torch.bfloat16)
    n = torch.tensor([t], dtype=torch.int32, device="cuda")
    q = torch.empty(t, ff, dtype=torch.int8, device="cuda")
    s = torch.empty(ff // 256, t, device="cuda")
    xs = torch.empty(ff // 256, t, 16, dtype=torch.int8, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    with torch.cuda.stream(stream):
        for split, graph in zip((False, True), graphs):
            KQ.swiglu_g(gu, q, s, xs, n, t, split=split)
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(iters):
                    KQ.swiglu_g(gu, q, s, xs, n, t, split=split)
        for _ in range(5):
            for graph in graphs:
                graph.replay()
        samples = [[], []]
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for i in range(repeats):
            for j in (i % 2, 1 - i % 2):
                start.record()
                graphs[j].replay()
                end.record()
                end.synchronize()
                samples[j].append(start.elapsed_time(end) * 1000 / iters)
    old, new = map(statistics.median, samples)
    return dict(ff=ff, t=t, one_piece_us=round(old, 3), default_us=round(new, 3), speedup=round(old / new, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff", type=int, default=17408)
    ap.add_argument("--t", default="1,16,64,128,384,1024,2048,4096")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    sizes = [int(x) for x in a.t.split(",")]
    if a.ff <= 0 or a.ff % 256 or min(sizes) <= 0 or a.repeats <= 0:
        ap.error("FF must be a positive multiple of 256 and rows and repeats must be positive")
    torch.manual_seed(42)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  triton=triton.__version__, repeats=a.repeats, rows=[])
    for t in sizes:
        row = measure(a.ff, t, a.repeats)
        result["rows"].append(row)
        print(json.dumps(row), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
