# Contributing

## Build and test

```bash
sudo apt install g++ cmake libvulkan-dev glslc spirv-tools mesa-vulkan-drivers
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_ops
```

`test_ops` compares the Vulkan backend against the CPU reference and skips the
GPU checks when no Vulkan device is available.

## Adding a kernel

1. Add `shaders/<name>.comp`. Wrap storage types in `#ifdef STORAGE_F16` and
   optional reductions in `#ifdef USE_SUBGROUP` (see `layernorm.comp`).
2. Register it in `F16_SHADERS` and, if it has a subgroup path, in
   `SG_SHADERS` in `CMakeLists.txt`.
3. Declare the op in `include/vktrain/vktrain.h`, implement it in
   `src/vk_backend.cpp` (`dispatch` / `dispatchTyped` / `dispatchReduction`) and
   `src/cpu_backend.cpp`.
4. For training, add an autograd node in `src/autograd.cpp`; allocate gradients
   with the input dtype and `keep()` any temporary that must outlive the batch.
5. Add a CPU-vs-Vulkan comparison and, where possible, a finite-difference
   gradient check to `tests/test_ops.cpp`.

## Style

- C++17, 4-space indent, `snake_case` files, `PascalCase` types.
- Keep shader push-constant structs byte-identical to their C++ counterparts.
- Run `spirv-val --target-env vulkan1.1` on new shader variants.

## Pull requests

- Keep changes focused; include a short description of what was validated
  (backend, device, numbers).
- Do not commit generated `build/`, `sample_data/`, or `.spv` files.
