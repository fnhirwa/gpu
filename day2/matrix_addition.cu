#include <iostream>
#include <random>
#include <cuda_runtime.h>

__global__ void matrixAddKernel(float *mat1, float * mat2, float * mat3, int N){
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // check if the thread is within the bounds of the matrix
    if (row < N && col < N) {
        int index = row * N + col;
        mat3[index] = mat1[index] + mat2[index];
    }
}


void launchMatrixAddKernel(float *d_mat1, float * d_mat2, float * d_mat3, int N){
    dim3 threadsPerBlock(16, 16);

    // grid size determined by the size of the matrix and the number of threads per block
    int blocksPerGridX = (N + threadsPerBlock.x - 1) / threadsPerBlock.x;
    int blocksPerGridY = (N + threadsPerBlock.y - 1) / threadsPerBlock.y;
    dim3 blocksPerGrid(blocksPerGridX, blocksPerGridY, 1);

    // launch the kernel
    matrixAddKernel<<<blocksPerGrid, threadsPerBlock>>>(d_mat1, d_mat2, d_mat3, N);

    // error checking for kernel launch
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "Error launching kernel: " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
}


int main(){
    int N = 1024; // size of the matrix (N x N)
    size_t size = N * N * sizeof(float);

    // host matrices
    float *h_mat1 = new float[N * N];
    float *h_mat2 = new float[N * N];
    float *h_mat3 = new float[N * N];

    // initialize matrices
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    for (int i = 0; i < N * N; ++i) {
        h_mat1[i] = dis(gen);
        h_mat2[i] = dis(gen);
    }

    // device matrices
    float *d_mat1, *d_mat2, *d_mat3;
    cudaMalloc((void**)&d_mat1, size);
    cudaMalloc((void**)&d_mat2, size);
    cudaMalloc((void**)&d_mat3, size);

    // copy matrices from host to device
    cudaMemcpy(d_mat1, h_mat1, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mat2, h_mat2, size, cudaMemcpyHostToDevice);

    // launch the kernel
    launchMatrixAddKernel(d_mat1, d_mat2, d_mat3, N);

    // copy result matrix from device to host
    cudaMemcpy(h_mat3, d_mat3, size, cudaMemcpyDeviceToHost);

    // check the result for a few elements
    for (int i = 0; i < 5; ++i) {
        int row = i;
        int col = i;
        int index = row * N + col;
        std::cout << "Result at (" << row << ", " << col << "): " << h_mat3[index] 
                  << " (Expected: " << h_mat1[index] + h_mat2[index] << ")" << std::endl;
    }

    // free memory
    cudaFree(d_mat1);
    cudaFree(d_mat2);
    cudaFree(d_mat3);
    delete[] h_mat1;
    delete[] h_mat2;
    delete[] h_mat3;

    return 0;
}