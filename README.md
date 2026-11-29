# vktrain

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![Vulkan](https://img.shields.io/badge/Vulkan-1.1%2B-red)
![License](https://img.shields.io/badge/license-MIT-green)

面向移动端的 C++ 训练/推理框架：**Vulkan Compute + GLSL → SPIR-V**，围绕
GPU/CPU 共享内存（UMA）设计，带反向自动微分、AdamW、fp16 存储 + fp32 累加、
分块 flash attention、subgroup 归约、按设备 shared 内存自适应的 tile，以及
**KV cache 增量解码**。上层提供 Linear / LayerNorm / MHA / TransformerBlock。

全部管线在 Mesa **lavapipe**（软件 Vulkan 1.3）上验证；Android 只需换 NDK 工具链。
完整使用说明见 **[docs/USAGE.md](docs/USAGE.md)**；
相册+位置的手机示例见 **[docs/LOCATION_APP.md](docs/LOCATION_APP.md)**。

```
Transformer block (1575 参数, B=8 T=8 D=12, 3 heads) / 150 步
  f16 : loss 0.0002, acc 100%, 峰值 0.14 MiB, ~25 ms/step
  f32 : loss 0.0001, acc 100%, 峰值 0.26 MiB

KV cache 增量解码 (B=2 H=4 D=32)
  T=64  f16: 输出最大误差 2.4e-4, lse 9.5e-7, 0.87 ms/token
  T=256 f16: 输出最大误差 1.2e-4, 1.44 ms/token

attention 对拍: f32 vs CPU 3.6e-7；f16 5.9e-4；58 个 SPIR-V 模块
```

## 快速上手

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_ops
./build/quickstart
```

需要相册示例数据时（ImageMagick + exiftool 只在生成时使用）：

```bash
cmake --build build --target sample_data
./build/location_app --port 8090
# 手机浏览器打开 http://127.0.0.1:8090
```

## 1. 统一内存

1. 优先 `HOST_VISIBLE | DEVICE_LOCAL | HOST_COHERENT`，其次非一致 UMA。
2. 16 MiB 块预分配 + best-fit 子分配，释放后合并空洞。
3. 块创建时 `vkMapMemory` 一次；`Tensor::f32()/f16()` 就是 GPU 地址，零拷贝。
4. coherent 内存免 flush；非 coherent 时提交/回读补 flush/invalidate。
5. 算子只记录命令，`Context::end()` 一次 submit + fence wait。
6. 支持 `VK_KHR_push_descriptor` 时直推，否则回退描述符池。

## 2. fp16 存储 + fp32 累加

- `DType::F16`（2 字节）；half 转换与硬件逐位一致。
- 同一 `.comp` 编译两次，`-DSTORAGE_F16=1` 生成 `_f16.spv`；缓冲区是
  `float16_t`，读入即转 float，累加/softmax/统计量全 fp32。
- 设备启用 `storageBuffer16BitAccess`；不支持时 fp16 分配明确报错。
- `adamw`：fp16 参数/梯度 + fp32 矩；CE 固定 fp32，进 CE 前 `cast`。

## 3. 分块 attention + 自动 tile + subgroup

**分块**：前向每个 workgroup 负责 `BR` 行 query，K/V 按 `BC` 一档流式装入
shared memory；反向拆成 dQ（按行块循环 K 块）和 dK/dV（按 key 块循环 query 块），
累加器常驻 shared，**不需要原子加**。

**自动 tile**：`BR/BC` 是 GLSL 特化常量，shared 数组尺寸也由它们决定。设备初始化时
按 `maxComputeSharedMemorySize` 选最大可用组合：

- 预算 = `min(maxShared-1KiB, max(16KiB, maxShared/2), attentionSharedKB)`
- 候选 `BR ∈ {8,4,2,1}`、`BC ∈ {32,16,8,4}`，优先面积大、K/V 复用高
- 32 KiB 设备选 4×8，64 KiB 设备选 8×16；实际选择会打印在 `info()` 里
- 保留一半 shared 预算给并发的 workgroup，避免 30 KiB tile 把占用率压到 1

**subgroup 归约**：启动时查询 `VkPhysicalDeviceSubgroupProperties`；支持
`VK_SUBGROUP_FEATURE_ARITHMETIC_BIT` 时，LayerNorm、softmax_ce、reduce_sum、
attention_rowdot、decode 的 softmax 用 `subgroupAdd/Max` + 一次跨 subgroup 合并，
替代 log2(256) 轮 shared 树归约；否则自动用原树归约。两套 shader 都在构建时生成
（`_sg`、`_sg_f16`）。

## 4. KV cache 推理路径

两步解码，避免每 token 重算整段 K/V：

1. `kv_write`：把新 token 的 K/V `[B,H,S,D]` 写入 cache `[B,H,CAP,D]` 的 `pos`。
2. `attention_decode`：
   - `attn_decode_scores`：一个线程算一个 (head, cache 位置) 的 `q·k`，输出 fp32 分数。
   - `attn_decode_av`：每个 head 一个 workgroup，归约出 max/sum，再按 `d` 并行累加
     `sum_s exp(score_s - m) * V_s`。没有 per-key barrier，也没有 O(T²) 中间矩阵。

`KVCache` 封装容量、长度和 scratch：

```cpp
KVCache cache = KVCache::create(ctx, B, H, cap, D, DType::F16);
cache.append(ctx, kNew, vNew);          // [B,H,S,D]
cache.decode(ctx, q1, out, lse);        // q1 [B,H,1,D]
ctx.end();
```

`examples/decode.cpp` 与 `test_ops` 会把逐 token 解码结果和一次 full causal
attention 对拍。

## 5. 上层模块

`include/vktrain/layers.h`：

| 模块 | 说明 |
|---|---|
| `Linear` | `[.., in] -> [.., out]`，自动 reshape |
| `LayerNorm` | 最后一维归一化，fwd/bwd + dgamma/dbeta |
| `MultiHeadAttention` | QKV/输出投影 + head transpose + 分块 attention |
| `TransformerBlock` | pre-norm：LN→MHA→残差→LN→GELU MLP→残差 |
| `KVCache` | 推理容量/长度/scratch 管理 |
| `AdamW` | fp32 矩，参数 fp16/fp32 |

```cpp
TransformerBlock block = TransformerBlock::create(ctx, 12, 3, 24, DType::F16, 11);
auto h = block.forward(ctx, make_input(ctx, x));      // [B,T,D]
auto logits = head.forward(ctx, reshape(ctx, h, {B, T * 12}));
auto loss = cross_entropy(ctx, cast(ctx, logits, DType::F32), tgt);
zero_grads(params); backward(loss); opt.update(ctx, params); ctx.end();
```

## 6. 目录

```
include/vktrain/vktrain.h     公共 API / 算子 / 自动微分
include/vktrain/layers.h      模块层 + KVCache + AdamW
src/vk_backend.cpp            设备、内存池、管线、特化常量、算子
src/cpu_backend.cpp           CPU 参考实现
src/autograd.cpp              反向图与节点
src/context.cpp               Shape / Storage / half 转换
shaders/*.comp                GLSL；按需生成 _f16 / _sg / _sg_f16 变体
examples/quickstart.cpp       最小训练示例（使用手册配套）
examples/train_mlp.cpp        MLP 训练（--fp16）
examples/train_attn.cpp       transformer block 训练（--fp16 / --compare）
examples/decode.cpp           KV cache 解码 vs full attention
examples/location_app.cpp     相册位置训练台后端（HTTP + EXIF + 清洗 + 训练）
examples/location_app.html    相册位置训练台单页 UI
tests/test_ops.cpp            11 组数值/对拍/边界检查
third_party/stb_image.h       JPEG/PNG 解码
```

## 7. 构建与运行

```bash
sudo apt install g++ cmake libvulkan-dev glslc spirv-tools mesa-vulkan-drivers
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/test_ops
./build/quickstart
./build/location_app --port 8090 --data sample_data
./build/train_mlp --fp16
./build/train_attn --fp16
./build/train_attn --compare --fp16
./build/decode --fp16 --len 64
./build/decode --len 256 --dim 64
cmake --build build --target sample_data   # 可选：生成演示相册
./build/location_app --port 8090
```

Android（NDK，纯 compute）：

```bash
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DANDROID_STL=c++_shared
```
SPIR-V 已嵌入二进制；找不到 Vulkan 库时传 `-DVulkan_LIBRARY=`。

## 8. 调优

- `VulkanOptions::attentionSharedKB` 控制 tile 的 shared 预算上限（默认 32）；
  小内存设备可降到 8–16，观察 kernel 占用率。
- `info()` 会打印 `attn BRxBC | sg N`，可直接确认设备实际选择。
- 解码路径每 token 一次提交；批量请求可把多个 token/请求合批，减少 fence 开销。
- 训练仍建议 fp16 存储 + fp32 累加；当前没有 loss scaling。
- `peakBytes()` 可暴露给 UI；`memoryBlockMB` 建议 4–8 MiB。

## 9. 已知边界

- attention 头维 `D ≤ 128`；tile 由 shared 内存决定，不做运行时 autotune。
- 解码路径只处理单 token / 单 head 组，未实现 paged attention、GQA/MQA。
- `attention_decode` 每个 head 一个 workgroup，长上下文仍随 len 线性增长。
- 所有算子要求同 dtype，混合精度需显式 `cast`。
- 单队列、同步执行，未做多流 overlap。
- 未做 `maxStorageBufferRange` 上限保护。
- lavapipe 是软件实现，ms/step 与 ms/token 不代表真机 GPU。

## 10. 测试覆盖

`test_ops` 十一组：

1. CPU 有限差分 vs 解析梯度（MLP + ReLU + CE）。
2. Vulkan vs CPU 前向 loss、参数梯度、GELU。
3. 共享内存回环，零拷贝。
4. 非整块矩阵、V=1000 softmax、N=512 偏置归约。
5. half 转换与硬件 `_Float16` 逐位对比。
6. attention fwd/bwd（fp32/fp16，causal 两态）。
6b. 分块 attention T=37/S=53/D=16。
7. attention 反向有限差分。
8. fp16 matmul + cast 往返。
9. LayerNorm fwd/bwd/params。
10. head transpose 往返。
11. KV cache 逐 token 解码 vs full causal attention。

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
(stb_image is public domain / MIT). Contributions follow
[CONTRIBUTING.md](CONTRIBUTING.md).
