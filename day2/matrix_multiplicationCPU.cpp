#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>
#include <omp.h>
#include <algorithm>


void naive_matrix_multiplication(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N) {
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            float sum = 0.0f;
            for (int k = 0; k < N; k++){
                sum += A[i*N + k] * B[k*N + j];
            }
            C[i*N + j] = sum;
        }
    }
}

void tiled_matrix_multiplication(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N, int tile_size){
    // We assume that N is divisible by tile_size for simplicity
    std::fill(C.begin(), C.end(), 0.0f); // Initialize C to zero
    for (int i = 0; i < N; i+=tile_size){
        for (int j = 0; j < N; j+=tile_size){
            for (int k = 0; k < N; k+=tile_size){
                // Multiply the tiles
                for (int ii = i; ii < std::min(i + tile_size, N); ii++){
                    for (int jj = j; jj < std::min(j + tile_size, N); jj++){
                        float sum = 0.0f;
                        for (int kk = k; kk < std::min(k + tile_size, N); kk++){
                            sum += A[ii*N + kk] * B[kk*N + jj];
                        }
                        C[ii*N + jj] += sum;
                    }
                }
            }
        }
    }
}


void matrix_multiplication_with_openmp(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N, int tile_size){
    // transposing B to make memory access contigous for SIMD
    std::vector<float> B_transposed(N*N);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            B_transposed[j*N + i] = B[i*N + j];
        }
    }

    std::fill(C.begin(), C.end(), 0.0f); // Initialize C to zero

    // distribute outer tile loops among threads
    // collapse(2) merges first two loops into one larger pool
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i+=tile_size){
        for (int j = 0; j < N; j += tile_size){
            for (int k = 0; k < N; k += tile_size){
                // compute the tile
                for (int ii = i; ii < std::min(i + tile_size, N); ii++){
                    for (int jj = j ; jj<std::min(j+tile_size, N); jj++){
                        float sum = 0.0f;

                        // force simd to vectorize the innermost loop
                        #pragma omp simd reduction(+:sum)
                        for(int kk = k; kk < std::min(k + tile_size, N); kk++){
                            sum += A[ii*N + kk] * B_transposed[jj*N + kk];
                        }
                        C[ii*N + jj] += sum;
                    }
                }
            }
        }
    }
}


// helper function for benchmarking
template<typename Func>
void benchmark(const std::string& name, Func func, int N, int tile_size = 0){
    auto start = std::chrono::high_resolution_clock::now();

    func();
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;

    // total floating pont operations for matrix multiplication is 2*N^3
    double gflops = (2.0 * std::pow(N, 3)) / (duration.count() * 1e9);
    std::cout << name << ": "<< duration.count() << " seconds, " << gflops << " GFLOPS" << std::endl;
}


int main(){
    int N = 2048; // Size of the matrix
    int TILE_SIZE = 32; // Size of the tile for tiled multiplication

    std::vector<float> A(N*N);
    std::vector<float> B(N*N);
    std::vector<float> C_naive(N*N, 0.0f);
    std::vector<float> C_tiled(N*N, 0.0f);
    std::vector<float> C_openmp(N*N, 0.0f);

    // Initialize matrices A and B with random values
    std::mt19937 gen(42); // Fixed seed for reproducibility
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    for (int i = 0; i < N*N; i++) {
        A[i] = dis(gen);
        B[i] = dis(gen);
    }

    std::cout << "Benchmarking " << N << "x" << N << " matrix multiplication..." << std::endl;
    std::cout << "================================================" << std::endl;

    // Run the naive version once as a baseline
    benchmark("Naive Matrix Multiplication", [&](){ naive_matrix_multiplication(A, B, C_naive, N); }, N);
    std::cout << "------------------------------------------------" << std::endl;

    // Sweep through common hardware-aligned tile sizes
    std::vector<int> tile_sizes = {16, 32, 64, 128, 256};
    
    for (int t : tile_sizes) {
        std::string name_tiled = "Tiled (T=" + std::to_string(t) + ")";
        benchmark(name_tiled, [&](){ tiled_matrix_multiplication(A, B, C_tiled, N, t); }, N, t);
        
        std::string name_omp = "OpenMP Tiled (T=" + std::to_string(t) + ")";
        benchmark(name_omp, [&](){ matrix_multiplication_with_openmp(A, B, C_openmp, N, t); }, N, t);
        std::cout << "------------------------------------------------" << std::endl;
    }

    // correctness check
    float max_error_tiled = 0.0f;
    float max_error_omp = 0.0f;

    for (int i = 0; i < N * N; i++) {
        // Check Tiled vs Naive
        max_error_tiled = std::max(max_error_tiled, std::abs(C_naive[i] - C_tiled[i]));
        
        // Check OpenMP vs Naive
        max_error_omp = std::max(max_error_omp, std::abs(C_naive[i] - C_openmp[i]));
    }

    // Print both results
    std::cout << "Maximum error (Tiled vs Naive):  " << max_error_tiled << std::endl;
    std::cout << "Maximum error (OpenMP vs Naive): " << max_error_omp << std::endl;

    return 0;
}