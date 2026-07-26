#include <iostream>
#include <cuda_runtime.h>

__global__ void addArrays(int *arr1, int *arr2, int *res, int N){
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < N)
        res[i] = arr1[i] + arr2[i];
}

int main(){
    int N = 100000;
    size_t size = N * sizeof(int);

    // host arrays
    int *h_arr1 = (int*)malloc(size);
    int *h_arr2 = (int*)malloc(size);
    int *h_res = (int*)malloc(size);

    for (int i=0; i<N; i++){
        h_arr1[i] = i;
        h_arr2[i] = i * 2;
    }

    // Device arrays
    int *d_arr1, *d_arr2, *d_res;
    cudaMalloc((void **)&d_arr1, size);
    cudaMalloc((void**)&d_arr2, size);
    cudaMalloc((void**)&d_res, size);

    // move arrays form host to device
    cudaMemcpy(d_arr1, h_arr1, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_arr2, h_arr2, size, cudaMemcpyHostToDevice);

    int threadPerBlock = 256;
    int blockPerGrid = (N + threadPerBlock - 1) / threadPerBlock;

    // launch the kernel
    addArrays<<<blockPerGrid, threadPerBlock>>>(d_arr1, d_arr2, d_res, N);
    
    // move results to the host
    cudaMemcpy(h_res, d_res, size, cudaMemcpyDeviceToHost);

    // check the 10th element of the results to be 30
    std::cout << "Result at index 10: " << h_res[10] << " (Expected: 30)" << std::endl;

    // free memory
    cudaFree(d_arr1);
    cudaFree(d_arr2);
    cudaFree(d_res);
    free(h_arr1);
    free(h_arr2);
    free(h_res);

    return 0;
}