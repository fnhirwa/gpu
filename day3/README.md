# Day 3: GPU architecture and scheduling

A GPU is an array of Streaming Multiprocessors (SMs). Each SM is an independent processor containing many simple cores that share control logic and on-chip memory. Cores are cheap; control logic is expensive. The whole design amortizes one control unit across many arithmetic lanes.

![GPU SM Memory Hierarchy](gpu_sm_memory_hierarchy.png)

on-chip resources (registers, shared memory) are fast but scarce and private to an SM, and global memory is abundant but hundreds of cycles away. Architecturally, the numbers depend on the compute capability.

## Block Scheduling
The launched threads are organized into blocks, which are then scheduled onto the available Streaming Multiprocessors (SMs) of the GPU. Each block can contain multiple threads, and the GPU scheduler manages how these blocks are assigned to SMs for execution.

Threads are synchronized within a block, allowing for efficient communication and data sharing. However, threads in different blocks cannot directly communicate with each other, which can lead to challenges in designing algorithms that require inter-block communication.

To synchronize threads across different blocks, developers often use global memory or atomic operations, which can introduce performance overhead. Understanding the scheduling and execution model of GPU threads is crucial for optimizing performance and ensuring that the application scales effectively across the available hardware resources.

`__syncthreads()` is a barrier synchronization function, when placed in an if statement , it will only synchronize the threads that meet the condition, which can lead to deadlocks if not all threads reach the barrier.

The rule: a `__syncthreads()` must be reached by all threads of the block, or by none. If one is inside an if-else, you need a matching barrier in both paths, and they are still two distinct barriers.

Transparent scalability is the payoff of block independence. Because blocks do not synchronize with each other and can run in any order, the same binary runs correctly on a small GPU that executes 2 blocks at a time and a large GPU that executes 40 at a time. The hardware decides the degree of parallelism; your code does not change.

## Warp and SIMD

A warp is a unit of thread scheduling in SMs, typically made of 32 threads. The GPU executes instructions for all threads in a warp simultaneously, which is known as Single Instruction, Multiple Threads (SIMT) execution. This means that if threads within a warp diverge due to conditional statements, the execution of the divergent paths will be serialized, leading to potential performance degradation.

warp index for a thread in 1D block starts from `n x 32` to `32 x (n+1) - 1` where `n` is the warp number. For example, in a block of 64 threads, the first warp (warp 0) will have threads with indices 0 to 31, and the second warp (warp 1) will have threads with indices 32 to 63.

for multiple dimensions, threads are projected into a linearized row-major layout, after mapping the thread indices to a 1D index, warp index is obtained in a way similar to the 1D case, by dividing the linearized thread index by 32. This allows for consistent warp indexing across different block dimensions.

```C++
// Linear thread id used to reason about warp membership.
int tid = threadIdx.x
        + threadIdx.y * blockDim.x
        + threadIdx.z * blockDim.x * blockDim.y;
int warpId = tid / 32;   // which warp this thread belongs to
int lane   = tid % 32;   // this thread's position within its warp
```

a block of 250 threads still consumes 8 warps (ceil(250/32)), and the last warp has 6 inactive lanes that occupy hardware but do no useful work. Block sizes that are multiples of 32 avoid wasting lanes.

SM executes all threads in a warp in lockstep, meaning that all threads in a warp execute the same instruction at the same time (SIMD).

## Control Flow Divergence

![Divergent Warps](warp_control_divergence_timeline.png)

When threads in a warp take different execution paths due to conditional statements, it leads to control flow divergence. In such cases, the GPU must serialize the execution of the divergent paths, which can result in performance penalties.

When the warps diverge (mostly when the conditon is on threadIdx), the SM will execute each branch of the divergent code path sequentially, disabling threads that are not on the current path. This can lead to underutilization of the GPU's computational resources and increased execution time.

Divergence is unavoidable in cases like boundary handling we saw in the vector addition kernel, the last warp diverges on the bounds check. That is one divergent warp out of thousands, so the cost is negligible. Do not contort code to avoid it.

```c++
__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)            // only the tail warp diverges; cost is trivial
        c[i] = a[i] + b[i];
}
```

## Latency hiding

When a warp issues a long-latency operation (a global memory load costs hundreds of cycles), that warp stalls waiting for data. Instead of idling, the SM's scheduler immediately switches to another warp that is ready to run. With enough resident warps, there is always work to issue, and the memory latency is hidden behind useful computation.

![Latency Hiding](warp_latency_hiding.png)

context switching is zero-overhead: because each warp's registers stay resident in the SM's register file for its entire lifetime, switching warps costs nothing (no save/restore).

if you only had one warp per SM, every memory stall would be exposed as dead time. The design trades abundant cheap registers for the ability to keep many warps in flight.

## Occupancy

Occupancy is the ratio of active (resident) warps on an SM to the maximum warps the SM can support. Higher occupancy generally means more latency-hiding capacity.


is bounded by whichever SM resource runs out first, partitioned dynamically across the resident blocks:

Registers per SM, shared memory per SM, the maximum number of resident blocks per SM, and the maximum number of resident threads (warps) per SM. Each block you place consumes a slice of all four. The first one to be exhausted caps how many blocks fit.

Some of the occupance clifs:

Register pressure. Suppose an SM has 65,536 registers and supports 2,048 threads. That budget allows 32 registers per thread at full occupancy. If your kernel uses 33 registers per thread, the SM can no longer host 2,048 threads; occupancy drops sharply. One extra register can push you off a cliff.

Block-size granularity. Suppose the SM caps at 2,048 threads and 32 blocks. With 64-thread blocks, 32 blocks give only 2,048... actually the block-count limit bites: 32 blocks times 64 = 2,048 threads, which is fine, but with very small blocks you can hit the block-count limit before the thread limit and leave thread slots empty. Choosing a block size that divides evenly into the SM's thread capacity avoids stranded slots.

You can ask query the runtime to know these limits for the GPU

```c++
// Compile-time register usage: nvcc --ptxas-options=-v prints
// "Used N registers" and shared memory per kernel.

// Runtime occupancy for a given kernel and block size:
int maxBlocksPerSM = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &maxBlocksPerSM, myKernel, /*blockSize=*/256, /*dynamicSMem=*/0);

// Let the runtime suggest a block size that maximizes occupancy:
int minGridSize = 0, blockSize = 0;
cudaOccupancyMaxPotentialBlockSize(
    &minGridSize, &blockSize, myKernel, /*dynamicSMem=*/0, /*maxThreads=*/0);
```

you can cap register usage with `__launch_bounds__` or `-maxrregcount`, but forcing fewer registers can cause register spilling to local memory, which is slow. Measure, do not assume.

```c++
// Tell the compiler the launch shape so it can budget registers.
__global__ void __launch_bounds__(256, 4)  // 256 threads/block, aim for 4 blocks/SM
myKernel(...) { /* ... */ }
```


## Memory Hierarchy

You might wonder: "Why do I need to write tiled code? Doesn't the GPU have L1 and L2 caches like a CPU?"

It does but here is the breakdown of the memory hierarchy:

* Global Memory (VRAM): Huge (24GB-80GB), but slow (hundreds of cycles). Accessible by all threads, but high latency.
* L2 Cache: Shared across all SMs, faster than global memory, but still relatively slow compared to on-chip memory.
* L1 Cache: Private to each SM, faster than L2, but smaller in size. It can cache global memory accesses.

**The Cache Thrashing Problem**: In naive matrix multiplication, thousands of threads are fetching overlapping data. The L1 cache is simply too small to hold all that data. As soon as a row of Matrix A is cached, another warp immediately overwrites it with a different row. This is called cache thrashing.

Solution: We bypass the unpredictable hardware L1 cache and manually allocate our data into Shared Memory. Shared Memory is essentially a programmable L1 cache. We dictate exactly what goes in it and when it gets evicted.


## Querying the GPU for its memory architecture:

Every number above (SM count, warp size, register file size, shared memory, max threads per block, max threads per SM) varies by device

You can query the GPU for its properties using the CUDA runtime API. Here's an example of how to retrieve and display some of these properties:
```c++
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
std::cout << "Shared memory per block: " << prop.sharedMemPerBlock << " bytes\n";
std::cout << "Number of registers per thread: " << prop.regsPerThread << "\n";
```

We can stop here for today, tomorrow we will deep dive into the Memory Architecture in details
and data locality. And start implementing the tiled matrix multiplication kernel.