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

    // allocating in unified memory
    int *arr1, *arr2, *res;
    cudaMallocManaged(&arr1, size);
    cudaMallocManaged(&arr2, size);
    cudaMallocManaged(&res, size);

    for (int i=0; i<N; i++){
        arr1[i] = i;
        arr2[i] = i * 2;
    }

    int threadPerBlock = 256;
    int blockPerGrid = (N + threadPerBlock - 1) / threadPerBlock;

    // launch the kernel
    addArrays<<<blockPerGrid, threadPerBlock>>>(arr1, arr2, res, N);
    // synchronize to wait for the kernel to finish
    cudaDeviceSynchronize();

    // check the 10th element of the results to be 30
    std::cout << "Result at index 10: " << res[10] << " (Expected: 30)" << std::endl;

    // free memory
    cudaFree(arr1);
    cudaFree(arr2);
    cudaFree(res);

    return 0;
}