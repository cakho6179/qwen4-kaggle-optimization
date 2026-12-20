#!/usr/bin/env python3
"""Kaggle GPU microbench kernel (optimization track): measure the pieces a
fused decode engine must beat on 2x T4 (sm75), without touching the serve
system. Run via your Kaggle kernel wrapper/pusher, e.g.:
  python $S wrap opt/microbench_kernel.py acc4 qwen4-opt-bench --gpu -- --out {working}
  python $S push kaggle/kernels_generic/qwen4-opt-bench-acc4 --acc acc4 --gpu
ASCII only. Results land in {working}/results.json (kernel output, stays on Kaggle).

Measured (one JSON object per line, prefix RESULT):
  launch_overhead_us   empty-kernel launch latency on GPU0
  gemv_gbs_aggregate   grouped GEMV read bandwidth, 2 GPUs tensor-sharded rows
  gather_gpu_us        random-row gather latency, GPU-resident table
  gather_cpu_us        same gather from CPU pinned memory (today's PLE path)
  allreduce_us         2-GPU all-reduce latency for one 2048-float hidden vector
Shapes are representative (see OPTIMIZATION.md): GEMV 8192x2048 fp32,
gather rows of 16384 floats. Rates, not absolute model timings.
"""
import argparse
import glob
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/tmp/optbench")

CU_SOURCE = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDAERR %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void empty_kernel(float* x) { if (threadIdx.x == 999999u) x[0] += 1.0f; }

__global__ void gemv_kernel(const float4* __restrict__ W, const float4* __restrict__ x,
                            float* __restrict__ y, int rows, int cols4) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float4* w = W + (size_t)r * cols4;
    float acc = 0.0f;
    for (int c = 0; c < cols4; ++c) {
        float4 wv = w[c]; float4 xv = x[c];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    y[r] = acc;
}

__global__ void gather_kernel(const float* __restrict__ table, const int* __restrict__ rows,
                              float* __restrict__ out, int row_floats) {
    int g = blockIdx.x;
    const float* row = table + (size_t)rows[g] * row_floats;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < row_floats; i += blockDim.x) acc += row[i];
    __shared__ float red[256];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < (unsigned)s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[g] = red[0];
}

__global__ void add_kernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

int main() {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    printf("DEVICES %d\n", ndev);
    if (ndev < 2) { printf("RESULT {\"error\": \"need 2 GPUs\"}\n"); return 2; }
    CHECK(cudaSetDevice(0));
    int can01 = 0, can10 = 0;
    CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CHECK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    bool p2p_ok = false;
    if (can01 && can10) {
        cudaError_t e01 = cudaDeviceEnablePeerAccess(1, 0);
        if (e01 == cudaSuccess || e01 == cudaErrorPeerAccessAlreadyEnabled) {
            CHECK(cudaSetDevice(1));
            cudaError_t e10 = cudaDeviceEnablePeerAccess(0, 0);
            if (e10 == cudaSuccess || e10 == cudaErrorPeerAccessAlreadyEnabled) {
                p2p_ok = true;
            }
        }
        cudaGetLastError();
    }
    printf("RESULT {\"bench\": \"p2p\", \"can_access_0_1\": %d, \"can_access_1_0\": %d, \"enabled\": %s}\n",
           can01, can10, p2p_ok ? "true" : "false");

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // --- empty-kernel launch overhead (GPU0) ---
    CHECK(cudaSetDevice(0));
    float* dummy = nullptr;
    CHECK(cudaMalloc(&dummy, 16));
    {
        cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
        for (int i = 0; i < 200; ++i) empty_kernel<<<1, 32>>>(dummy);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(a));
        const int N = 20000;
        for (int i = 0; i < N; ++i) empty_kernel<<<1, 32>>>(dummy);
        CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
        float ms = 0; CHECK(cudaEventElapsedTime(&ms, a, b));
        printf("RESULT {\"bench\": \"launch\", \"launch_overhead_us\": %.3f}\n", ms * 1000.0 / N);
    }

    // --- grouped GEMV bandwidth, rows sharded over 2 GPUs ---
    {
        const int ROWS = 8192, COLS = 2048, COLS4 = COLS / 4, ITERS = 100;
        float *x0[2], *y0[2], *x1[2], *y1[2];
        std::vector<float> hx(COLS), hy(ROWS / 2);
        for (auto& v : hx) v = dist(rng);
        for (int d = 0; d < 2; ++d) {
            CHECK(cudaSetDevice(d));
            CHECK(cudaMalloc(&x0[d], COLS * sizeof(float)));
            CHECK(cudaMalloc(&x1[d], (size_t)(ROWS / 2) * COLS * sizeof(float)));
            CHECK(cudaMalloc(&y0[d], (ROWS / 2) * sizeof(float)));
            CHECK(cudaMalloc(&y1[d], (ROWS / 2) * sizeof(float)));
            CHECK(cudaMemcpy(x0[d], hx.data(), COLS * sizeof(float), cudaMemcpyHostToDevice));
            // fill weights with a cheap pattern kernel-side via memset-like loop host copy is slow;
            // use a small fill kernel through gemv on dummy x instead: just cudaMemset nonzero
            CHECK(cudaMemset(x1[d], 0x3f, (size_t)(ROWS / 2) * COLS * sizeof(float)));
            (void)y1[d];
        }
        float* xs[2] = {x0[0], x0[1]};
        float* ws[2] = {x1[0], x1[1]};
        float* ys[2] = {y0[0], y0[1]};
        cudaEvent_t ev0[2], ev1[2];
        for (int d = 0; d < 2; ++d) { CHECK(cudaSetDevice(d)); CHECK(cudaEventCreate(&ev0[d])); CHECK(cudaEventCreate(&ev1[d])); }
        for (int d = 0; d < 2; ++d) {
            CHECK(cudaSetDevice(d));
            CHECK(cudaEventRecord(ev0[d]));
            for (int it = 0; it < ITERS; ++it)
                gemv_kernel<<<(ROWS / 2 + 255) / 256, 256>>>(
                    (const float4*)ws[d], (const float4*)xs[d], ys[d], ROWS / 2, COLS4);
            CHECK(cudaEventRecord(ev1[d]));
        }
        double worst_ms = 0;
        for (int d = 0; d < 2; ++d) {
            CHECK(cudaSetDevice(d)); CHECK(cudaEventSynchronize(ev1[d]));
            float ms = 0; CHECK(cudaEventElapsedTime(&ms, ev0[d], ev1[d]));
            if (ms > worst_ms) worst_ms = ms;
            CHECK(cudaMemcpy(hy.data(), ys[d], (ROWS / 2) * sizeof(float), cudaMemcpyDeviceToHost));
        }
        double bytes = (double)ROWS * COLS * 4.0 * ITERS;
        printf("RESULT {\"bench\": \"gemv\", \"gemv_gbs_aggregate\": %.1f, \"gemv_ms_per_iter\": %.3f, \"checksum_y\": %.3f}\n",
               bytes / (worst_ms / 1000.0) / 1e9, worst_ms / ITERS, hy[0] + hy[ROWS / 2 - 1]);
    }

    // --- random-row gather: GPU-resident vs CPU pinned vs peer GPU ---
    {
        const int TABLE_FLOATS = 1 << 24;          // 64 MiB per shard (representative subset)
        const int ROW_FLOATS = 16384;              // 64 KiB gathered per token-row
        const int NG = 256, ITERS = 20;
        std::vector<int> rows(NG);
        std::uniform_int_distribution<int> rdist(0, TABLE_FLOATS / ROW_FLOATS - 1);
        for (auto& r : rows) r = rdist(rng);
        int* drows = nullptr; float* dout = nullptr;
        float* gpu_table = nullptr; float* peer_table = nullptr;
        float* pinned = nullptr;
        CHECK(cudaSetDevice(0));
        CHECK(cudaMalloc(&drows, NG * sizeof(int)));
        CHECK(cudaMalloc(&dout, NG * sizeof(float)));
        CHECK(cudaMemcpy(drows, rows.data(), NG * sizeof(int), cudaMemcpyHostToDevice));
        CHECK(cudaMalloc(&gpu_table, (size_t)TABLE_FLOATS * sizeof(float)));
        CHECK(cudaHostAlloc(&pinned, (size_t)TABLE_FLOATS * sizeof(float), cudaHostAllocDefault));
        std::vector<float> hchunk(1 << 20);
        for (auto& v : hchunk) v = dist(rng);
        for (size_t off = 0; off < (size_t)TABLE_FLOATS; off += hchunk.size()) {
            size_t n = std::min(hchunk.size(), (size_t)TABLE_FLOATS - off);
            CHECK(cudaMemcpy(gpu_table + off, hchunk.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            memcpy(pinned + off, hchunk.data(), n * sizeof(float));
        }
        CHECK(cudaSetDevice(1));
        CHECK(cudaMalloc(&peer_table, (size_t)TABLE_FLOATS * sizeof(float)));
        CHECK(cudaMemcpy(peer_table, pinned, (size_t)TABLE_FLOATS * sizeof(float),
                         cudaMemcpyHostToDevice));
        auto bench_gather = [&](const float* table, const char* label, bool peer) {
            CHECK(cudaSetDevice(0));
            cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
            gather_kernel<<<NG, 256>>>(table, drows, dout, ROW_FLOATS);  // warmup
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaEventRecord(a));
            for (int it = 0; it < ITERS; ++it)
                gather_kernel<<<NG, 256>>>(table, drows, dout, ROW_FLOATS);
            CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
            float ms = 0; CHECK(cudaEventElapsedTime(&ms, a, b));
            double us_per_gather = ms * 1000.0 / ITERS / NG;
            printf("RESULT {\"bench\": \"%s\", \"%s_us\": %.3f", label, label, us_per_gather);
            if (peer) printf(", \"peer\": true");
            printf("}\n");
            cudaEventDestroy(a); cudaEventDestroy(b);
            return 0;
        };
        bench_gather(gpu_table, "gather_gpu", false);
        bench_gather(pinned, "gather_cpu", false);
        // NOTE: peer-GPU gather hung the v1 binary (likely illegal peer access
        // faulting the context); dropped - allreduce below covers peer cost.
        (void)peer_table;
    }

    // --- 2-GPU all-reduce latency, one 2048-float hidden vector ---
    {
        const int N = 2048, ITERS = 200;
        float *a0 = nullptr, *a1 = nullptr, *tmp = nullptr, *host_stage = nullptr;
        CHECK(cudaSetDevice(0));
        CHECK(cudaMalloc(&a0, N * sizeof(float)));
        CHECK(cudaMalloc(&tmp, N * sizeof(float)));
        CHECK(cudaHostAlloc(&host_stage, N * sizeof(float), cudaHostAllocDefault));
        CHECK(cudaSetDevice(1));
        CHECK(cudaMalloc(&a1, N * sizeof(float)));
        CHECK(cudaSetDevice(0));
        cudaEvent_t e0, e1; CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
        CHECK(cudaEventRecord(e0));
        for (int it = 0; it < ITERS; ++it) {
            if (p2p_ok) {
                CHECK(cudaMemcpyAsync(tmp, a1, N * sizeof(float), cudaMemcpyDeviceToDevice));
            } else {
                CHECK(cudaMemcpyAsync(host_stage, a1, N * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpyAsync(tmp, host_stage, N * sizeof(float), cudaMemcpyHostToDevice));
            }
            add_kernel<<<(N + 255) / 256, 256>>>(a0, tmp, N);
        }
        CHECK(cudaEventRecord(e1)); CHECK(cudaEventSynchronize(e1));
        float ms = 0; CHECK(cudaEventElapsedTime(&ms, e0, e1));
        printf("RESULT {\"bench\": \"allreduce\", \"mode\": \"%s\", \"allreduce_us\": %.3f, \"allreduce_x112_us\": %.1f}\n",
               p2p_ok ? "p2p" : "host_staged", ms * 1000.0 / ITERS, ms * 1000.0 / ITERS * 112);
    }
    printf("DONE\n");
    return 0;
}
"""


def find_nvcc():
    found = shutil.which("nvcc")
    if found:
        return found
    for pat in ("/usr/local/cuda*/bin/nvcc", "/opt/cuda/bin/nvcc",
                "/opt/conda/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    nvcc = find_nvcc()
    results = {"nvcc": nvcc, "version": "v3-p2p-safe"}
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        results["nvidia_smi"] = (smi.stdout or smi.stderr).strip()
    except Exception as exc:
        results["nvidia_smi_error"] = str(exc)
    if not nvcc:
        results["error"] = "nvcc not found"
        (out_dir / "results.json").write_text(json.dumps(results, indent=1))
        print(json.dumps(results))
        return 2
    try:
        ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30)
        results["nvcc_version"] = (ver.stdout or ver.stderr).strip()[:400]
    except Exception as exc:
        results["nvcc_version_error"] = str(exc)
    src = WORK / "microbench.cu"
    exe = WORK / "microbench"
    src.write_text(CU_SOURCE)
    t0 = time.time()
    r = subprocess.run([nvcc, "-O3", "-std=c++17", "-arch=sm_75", "--use_fast_math",
                        str(src), "-o", str(exe)], capture_output=True, text=True, timeout=900)
    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    results["compile_secs"] = round(time.time() - t0, 1)
    results["compile_rc"] = r.returncode
    if r.returncode == 0:
        try:
            r2 = subprocess.run([str(exe)], capture_output=True, text=True, timeout=900)
            out = (r2.stdout or "") + (r2.stderr or "")
            results["run_rc"] = r2.returncode
        except subprocess.TimeoutExpired as e:
            out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes)
                   else (e.stdout or ""))
            results["run_rc"] = "timeout"
            results["timeout_partial"] = True
        print(out, flush=True)
        rows = []
        for line in out.splitlines():
            if line.startswith("RESULT "):
                try:
                    rows.append(json.loads(line[7:]))
                except Exception:
                    pass
        results["rows"] = rows
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    print("WROTE", out_dir / "results.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
