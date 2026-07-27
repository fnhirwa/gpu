# Day2: A deep dive into Matrix multiplication and multidimensional grids and data for CUDA

## Matrix multiplication (CPU)

### Naive implementation

A naive implementation of matrix multiplication on the CPU is slow due to how memory is moved from computer's RAM to cpu cache and registers.

Multiplying two NxN matrices requires exactly 2N^3 floating-point operations, to measure the CPU utilization and performance, let's use GFLOPS (Giga-Floating Point Operations per Second) as a metric.

Pseudocode for matrix multiplication:

```
for i in 0..N:
    for j in 0..N:
        C[i][j] = 0
        for k in 0..N:
            C[i][j] += A[i][k] * B[k][j]
```

In the inermost loop, we are accessing the elements of A and B in a specific order:

* A is accessed row-wise, which is cache-friendly.
* B is accessed column-wise, which is cache-unfriendly.

### Tiled implementation

A tiled implementation of matrix multiplication can improve cache performance by dividing the matrices into smaller blocks that fit into the CPU cache.

Pseudocode for tiled matrix multiplication:

```
for i in 0..N step TILE_SIZE:
    for j in 0..N step TILE_SIZE:
        for k in 0..N step TILE_SIZE:
            for ii in i..min(i + TILE_SIZE, N):
                for jj in j..min(j + TILE_SIZE, N):
                    for kk in k..min(k + TILE_SIZE, N):
                        C[ii][jj] += A[ii][kk] * B[kk][jj]
```

This approach reduces the number of times each element is loaded from memory, leading to better cache utilization and improved performance.

### Multithreading with OpenMP
OpenMP can be used to parallelize the matrix multiplication on the CPU. By adding OpenMP directives, we can distribute the workload across multiple threads, allowing for concurrent execution and improved performance.

### SIMD (Via Transposition)

SIMD  allows CPU to perform the same operation on multiple data points simultaneously.

However, to load 8 float into a SIMD register, these floats need to be contigous in memory.
From the previous naive example we can see that reading `B[k * N + j]` is not contiguous in memory, so we can transpose the matrix B to make it contiguous in memory.


## Multidimensional grids and data for CUDA

In CUDA, matrices are typically stored in memory as flat 1D arrays (usually in row-major order). To process a matrix, we launch
a 2D grid of 2D blocks, mapping the x dimension to columns and y dimension to rows.

Finding exact pixel (matrix element) a thread should process, is done by calculating the global row, and global column, then flatten them into a 1D index.

- Global column (x): Col = blockIdx.x * blockDim.x + threadIdx.x
- Global row (y): Row = blockIdx.y * blockDim.y + threadIdx.y
- Flat 1D index: Index = Row * N + Col

Where N is the number of columns in the matrix.

We should always check for boundary conditions, as a matrix maybe 1000x1000, but if we launch a blocks of 16x16 threads, the grid covers 1008x1008 threads, so we need to check if the thread is within the matrix bounds before processing to avoid segfaults. We did this in the tiled matrix multiplication example, where we used `min(i + TILE_SIZE, N)` to ensure we don't go out of bounds.

Today we will implement a simple matrix addition kernel, given that this operation is element-wise, each thread will be responsible for adding one element of the matrix, and we will use a 2D grid of 2D blocks to launch the kernel.

For naive matrix multiplication, the implementation is faster compared to cpu, but still not optimal, as we are not using shared memory to reduce global memory accesses, and we are not using tiling to improve cache performance.

Basically here is what each thread in each block will do:

```
Thread A calculates C[0][0]
Thread B calculates C[0][1]
```

This wraps up the introduction to matrix multiplication and multidimensional grids and data for CUDA. In the next section, we will implement a naive matrix multiplication kernel and explore how to optimize it using shared memory and tiling techniques.