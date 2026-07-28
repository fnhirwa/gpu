#include <iostream>
#include <cuda_runtime.h>

int main() {
    int nDevices = 0;
    cudaGetDeviceCount(&nDevices);

    for (int d = 0; d < nDevices; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);

        std::cout << "Device " << d << ": " << p.name 
                  << " (SM " << p.major << "." << p.minor << ")\n";
        std::cout << "  SMs (multiprocessors):        " << p.multiProcessorCount << "\n";
        std::cout << "  Warp size:                    " << p.warpSize << "\n";
        std::cout << "  Max threads / block:          " << p.maxThreadsPerBlock << "\n";
        std::cout << "  Max threads / SM:             " << p.maxThreadsPerMultiProcessor << "\n";
        std::cout << "  Registers / block:            " << p.regsPerBlock << "\n";
        std::cout << "  Shared mem / block (bytes):   " << p.sharedMemPerBlock << "\n";
        
        std::cout << "  Max block dims:  " 
                  << p.maxThreadsDim[0] << " x " 
                  << p.maxThreadsDim[1] << " x " 
                  << p.maxThreadsDim[2] << "\n";
                  
        std::cout << "  Max grid dims:   " 
                  << p.maxGridSize[0] << " x " 
                  << p.maxGridSize[1] << " x " 
                  << p.maxGridSize[2] << "\n";
    }
    
    return 0;
}