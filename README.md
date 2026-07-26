# gpu
Trying to write a kernel every day

## VS Code setup

This workspace includes a dedicated `.vscode` configuration for CUDA work:

- `CUDA: Build Active File (Release)` compiles the currently open `.cu` file with `nvcc` and `-lineinfo` so profiling keeps source mappings.
- `CUDA: Run Active File` builds and runs the executable for the active file.
- `CUDA: Launch Active File (Debug)` builds a debug binary and starts it under the VS Code debugger.
- `CUDA: Profile with Nsight Systems` and `CUDA: Profile with Nsight Compute` run the built program through NVIDIA profiling tools.

Requirements:

- CUDA Toolkit installed and `nvcc` available on `PATH`.
- Nsight Systems (`nsys`) and Nsight Compute (`ncu`) installed if you want the profiling tasks.
- On Windows, the debugger launch uses the Visual Studio C++ debugger (`cppvsdbg`) for host-side debugging.
