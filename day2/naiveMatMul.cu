#include <iostream>
#include <random>
#include <cuda_runtime.h>

// Assumes square matrices of size N x N
__global__ void matmul_naive_kernel(const float* A, const float* B, float* C, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        float sum = 0.0f;
        
        // compute the dot product for C[row][col]
        for (int k = 0; k < N; ++k) {
            // A is accessed row-wise:   A[row][k] -> flattened to (row * N + k)
            // B is accessed col-wise:   B[k][col] -> flattened to (k * N + col)
            sum += A[row * N + k] * B[k * N + col];
        }
        
        //write to global memory
        C[row * N + col] = sum;
    }
}

void launch_naive_matmul(const float* d_A, const float* d_B, float* d_C, int N) {
    
    dim3 threadsPerBlock(16, 16);
    
    dim3 blocksPerGrid(
        (N + threadsPerBlock.x - 1) / threadsPerBlock.x, 
        (N + threadsPerBlock.y - 1) / threadsPerBlock.y
    );
    
    // Launch the kernel on the GPU
    matmul_naive_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    
    // Synchronize and check for errors
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Kernel Launch Error: %s\n", cudaGetErrorString(err));
    }
}

// Main function to test the execution
int main() {
    int N = 1024; // Define a 1024x1024 matrix
    size_t bytes = N * N * sizeof(float);

    
    float *h_A = new float[N * N];
    float *h_B = new float[N * N];
    float *h_C = new float[N * N];

    // initialize matrices
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    for (int i = 0; i < N * N; ++i) {
        h_A[i] = dis(gen);
        h_B[i] = dis(gen);
    }

    // device matrices
    float *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, bytes);
    cudaMalloc((void**)&d_B, bytes);
    cudaMalloc((void**)&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);


    std::cout << "Launching naive matrix multiplication for " << N << "x" << N << " matrices..." << std::endl;
    launch_naive_matmul(d_A, d_B, d_C, N);
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    std::cout << "Sample output (C[0][0]): " << h_C[0] << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return 0;
}