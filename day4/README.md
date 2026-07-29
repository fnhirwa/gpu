# Day 4: Memory and Data Locality

## Memory-bound programs

- A program is **memory-bound** when its speed is limited by memory access, not by computation.
- The signal is **arithmetic intensity**: floating-point operations performed per byte read from global memory. Low intensity means memory-bound.
- Naive matrix multiplication is memory-bound. Its inner loop does 2 FLOPs (one multiply, one add) per 2 global loads of 4 bytes each, so about **0.25 FLOP/byte**.
- At that ratio the kernel can never beat `bandwidth x 0.25`, no matter how fast the cores are. The fix is not faster math, it is **fewer global memory accesses per FLOP**.

## CUDA memory types

![CUDA memory hierarchy](cuda_memory_hierarchy.png)

- **Registers**: fastest, private to one thread, very limited in number. Hold a thread's scalars and accumulators.
- **Shared memory**: on-chip, visible to all threads in a block, roughly 100x faster than global. The main tool for data reuse.
- **Global memory**: largest space, visible to all threads, persists across kernel launches, slowest. This is the tier we try to touch less.
- **Constant memory**: read-only, cached, optimized for broadcasting one value to all threads.
- **Texture memory**: read-only, optimized for 2D spatial locality (image-style access patterns).

CUDA variable declaration qualifiers choose the memory type for a variable:

| Qualifier | Memory | Scope | Lifetime |
|-----------|--------|-------|----------|
| (automatic scalar) | Register | Thread | Thread |
| (automatic array) | Local (off-chip) | Thread | Thread |
| `__shared__` | Shared | Block | Block |
| `__device__` | Global | Grid | Application |
| `__constant__` | Constant | Grid | Application |

- Note: an automatic array inside a kernel does not land in registers, it spills to **local memory** (off-chip, slow). Avoid runtime-indexed per-thread arrays.

---

## Tiling of the matmul kernel

Tiling divides the computation into small blocks (tiles) that fit in fast shared memory, so data is loaded from global memory once and then reused many times on-chip.

### The problem it solves

- In naive matmul, every element of a row of A is re-read from global memory for every output column in that row.
- Total global reads are about `2 * N^3`. Each A and B element is fetched roughly N times.
- Those repeated fetches are the memory-bound bottleneck.

### The core idea

- Compute one output tile of C at a time using a block of threads.
- To build that tile you only need one **row band** of A and one **column band** of B.
- Load those bands into shared memory in pieces, and let every thread in the block reuse them.

![Tiling overview: one output tile needs a row band of A and a column band of B](tiling_overview.png)

### How the output tile is built up

- The dot product for the tile is split along the shared dimension k into **phases**.
- Each phase loads one T x T tile of A and one T x T tile of B, multiplies them, and adds the partial result into the running accumulator.
- After all phases, the accumulator holds the final C tile value.

![Tiling phases: the C tile is the sum of A tile times B tile across all phases](tiling_phases.png)

### The algorithm, step by step

1. Split C into `T x T` output tiles. Assign one thread block per output tile, and one thread per output element.
2. Give each thread a private accumulator (a register) initialized to 0.
3. Loop over phases `p = 0 .. N/T - 1`, walking along the shared dimension k.
4. **Collaborative load**: each thread loads one element of the current A tile and one element of the current B tile from global memory into shared memory.
5. **Barrier** (`__syncthreads`): wait until the whole tile is in shared memory before anyone reads it.
6. **Compute**: each thread adds the partial dot product over the T values now sitting in shared memory.
7. **Barrier** again: wait until every thread has finished reading before the next phase overwrites shared memory.
8. After the last phase, each thread writes its accumulator to its element of C.

### Pseudocode

```
for each output tile of C (one thread block):
    acc = 0
    for phase p in 0 .. N/T - 1:
        load A_tile[p] and B_tile[p] into shared memory   # collaborative
        syncthreads()                                     # tile is ready
        for k in 0 .. T-1:
            acc += As[threadRow][k] * Bs[k][threadCol]
        syncthreads()                                     # safe to overwrite
    write acc to C
```

### CUDA kernel (with boundary checks)

```cuda
#define TILE 32

__global__ void matmulTiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int numPhases = (N + TILE - 1) / TILE;

    for (int p = 0; p < numPhases; ++p) {
        int aCol = p * TILE + tx;
        int bRow = p * TILE + ty;

        // collaborative load, zero-pad out-of-range positions
        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();                       // tile is complete

        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];
        __syncthreads();                       // safe to overwrite next phase
    }

    if (row < N && col < N)
        C[row * N + col] = acc;
}
```

Launch with a `TILE x TILE` block and a grid that covers C:

```cuda
dim3 block(TILE, TILE);
dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
matmulTiled<<<grid, block>>>(d_A, d_B, d_C, N);
```

### Why it works

- Each element loaded into a shared tile is reused by all T threads in its row or column.
- Global memory traffic drops by roughly a factor of **T** (the tile width): from about `2 * N^3` reads to about `2 * N^3 / T`.
- That raises arithmetic intensity, which is what moves the kernel off the memory-bound ceiling.
- Wider tiles mean fewer phases and fewer barriers, so `TILE = 32` generally beats `TILE = 16`, bounded by the 48 KB shared-memory limit per block.

### The two barriers are not optional

- First `__syncthreads()`: stops a thread from reading a tile before its neighbors finished writing it.
- Second `__syncthreads()`: stops a fast thread from overwriting the tile in the next phase before slow threads finished reading it.
- Remove either one and you get a data race.

### Key takeaways

- Tiling trades a little shared memory and two barriers per phase for a large cut in global memory traffic.
- Correctness rule: load, sync, compute, sync, repeat.
- Sizing rule: bigger tiles raise reuse but cost more shared memory, which can lower occupancy. Measure and balance.
- Verification tip: on a bandwidth-limited or power-capped GPU, compare **DRAM bytes read** (via `ncu`) rather than wall-clock time to see the tiling win clearly.