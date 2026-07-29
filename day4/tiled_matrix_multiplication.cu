#include <iostream>
#include <iomanip>
#include <random>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <cuda_runtime.h>


#define TILE    16 
#define ITERS   20

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)


// naive matmul
__global__ void matmulNaive(const float* A, const float* B, float* C, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k)
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}


// shared-memory tiled (one output per thread), with boundary checks
__global__ void matmulTiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float value = 0.0f;
    int numPhases = (N + TILE - 1) / TILE;
    for (int ph = 0; ph < numPhases; ++ph) {
        int aCol = ph * TILE + tx;
        int bRow = ph * TILE + ty;
        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) value += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = value;
}


template <typename LaunchFn>
float timeKernel(LaunchFn launch) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    launch();                                   // warmup
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(s));
    for (int i = 0; i < ITERS; ++i) launch();
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    return ms / ITERS;
}

double gflops(int N, float ms) {
    return (2.0 * double(N) * N * N) / (double(ms) / 1e3) / 1e9;
}

double maxRelError(const float* ref, const float* cand, int n) {
    double worst = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = std::fabs(double(ref[i]) - double(cand[i]));
        double r = d / (std::fabs(double(ref[i])) + 1e-6);
        if (r > worst) worst = r;
    }
    return worst;
}

int main() {
    const int N = 4096;
    const size_t size = size_t(N) * N * sizeof(float);
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, matmulTiled, TILE * TILE, 0);
    printf("blocks/SM = %d, resident threads = %d\n", blocks, blocks * TILE * TILE);
    int dev = 0; cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    std::cout << "Device: " << p.name << " (SM " << p.major << "." << p.minor
              << "), " << p.multiProcessorCount << " SMs\n";

    float* h_A   = (float*)malloc(size);
    float* h_B   = (float*)malloc(size);
    float* h_ref = (float*)malloc(size);
    float* h_out = (float*)malloc(size);

    std::mt19937 gen(1234);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    for (int i = 0; i < N * N; ++i) { h_A[i] = dis(gen); h_B[i] = dis(gen); }

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, size));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));

    dim3 blockN(16, 16);
    dim3 gridN((N + 15) / 16, (N + 15) / 16);
    dim3 blockT(TILE, TILE);
    dim3 gridT((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    std::cout << "\nBenchmarking " << N << "x" << N
              << " matmul (" << ITERS << " iters, 1 warmup)\n";
    std::cout << "-----------------------------------------------------------\n";
    std::cout << std::fixed << std::setprecision(3);

    float msNaive = timeKernel([&]{ matmulNaive<<<gridN, blockN>>>(d_A, d_B, d_C, N); });
    CUDA_CHECK(cudaMemcpy(h_ref, d_C, size, cudaMemcpyDeviceToHost));

    float msTiled = timeKernel([&]{ matmulTiled<<<gridT, blockT>>>(d_A, d_B, d_C, N); });
    CUDA_CHECK(cudaMemcpy(h_out, d_C, size, cudaMemcpyDeviceToHost));
    double eT = maxRelError(h_ref, h_out, N * N);

    auto line = [&](const char* name, float ms, double err, bool ref) {
        std::cout << std::left << std::setw(11) << name
                  << std::right << std::setw(10) << ms << " ms"
                  << std::setw(9) << gflops(N, ms) << " GFLOP/s"
                  << "  speedup " << std::setw(6) << (msNaive / ms) << "x";
        if (ref) std::cout << "  (reference)";
        else     std::cout << "  relerr " << std::scientific << err << std::fixed;
        std::cout << "\n";
    };
    line("naive",     msNaive,  0.0, true);
    line("tiled",     msTiled,  eT,  false);

    const double TOL = 1e-3;
    std::cout << "Comparison tolerance: " << TOL << "\n";
    std::cout << "-----------------------------------------------------------\n";
    std::cout << ((eT < TOL) ? "[OK] " : "[FAIL] ") << "tiled matches naive\n";

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_ref); free(h_out);
    return 0;
}
