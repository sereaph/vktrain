# vktrain 使用手册

本手册说明如何构建、训练、推理和扩展 vktrain。API 定义见
`include/vktrain/vktrain.h`（张量/算子/自动微分）和 `include/vktrain/layers.h`
（Linear / LayerNorm / MHA / TransformerBlock / KVCache / AdamW）。

---

## 1. 环境与构建

要求：C++17、CMake ≥ 3.20、Vulkan 1.1 计算设备、`glslc`、Python 3。
fp16 需要设备支持 `storageBuffer16BitAccess`。

```bash
sudo apt install g++ cmake libvulkan-dev glslc spirv-tools mesa-vulkan-drivers
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

产物：

| 可执行文件 | 用途 |
|---|---|
| `build/quickstart` | 最小训练示例 |
| `build/train_mlp` | MLP 训练，`--fp16` / `--compare` |
| `build/train_attn` | transformer block 训练 |
| `build/decode` | KV cache 增量解码 |
| `build/test_ops` | 11 组数值/对拍检查 |

Android 用 NDK 工具链交叉编译（纯 compute，不需要 surface）：

```bash
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DANDROID_STL=c++_shared
cmake --build build-android -j
```

找不到 Vulkan 库时传 `-DVulkan_LIBRARY=<ndk sysroot>/libvulkan.so`。
SPIR-V 已嵌入可执行文件，不需要打包 shader 资源。

---

## 2. 快速开始

先跑最小示例：

```bash
./build/quickstart
# backend: Vulkan llvmpipe ... | attn 4x8 | sg 4
# step  50  loss 0.3703
# ...
# accuracy 100.0%  peak 0.12 MiB
```

对应源码 `examples/quickstart.cpp`，核心步骤：

```cpp
auto ctx = Context::createVulkan();            // 失败会抛异常
Linear l1 = Linear::create(*ctx, 8, 32);       // 8 -> 32
Linear l2 = Linear::create(*ctx, 32, 3);       // 32 -> 3
auto params = l1.params();                     // {w,b}
for (auto& p : l2.params()) params.push_back(p);

Tensor x   = ctx->alloc({128, 8});             // 共享内存，CPU 可直接写
Tensor tgt = ctx->alloc({128}, DType::I32);
std::memcpy(x.f32(), xh.data(), xh.size() * 4);

AdamW opt;
opt.cfg.lr = 5e-3f;
opt.init(*ctx, params);

for (int step = 1; step <= 200; ++step) {
    zero_grads(params);
    auto h   = relu(*ctx, l1.forward(*ctx, make_input(*ctx, x)));
    auto out = l2.forward(*ctx, h);
    auto loss = cross_entropy(*ctx, out, tgt);
    backward(loss);
    opt.update(*ctx, params);
    ctx->end();                                // 提交并等待
    logits = out->value;
}
```

---

## 3. 核心概念与四条规则

- **Context**：一个设备后端。`createVulkan()` 或 `createCPU()`，二者接口相同。
- **Tensor**：设备缓冲 + 形状 + dtype。UMA 下 `f32()/f16()` 指针就是 GPU 地址。
- **Node**：自动微分图节点。`make_param/make_input` 建叶子，算子函数建中间节点。
- **批处理**：算子只记录命令，`ctx->end()` 统一提交并等待。

必须遵守：

1. **Host 写之前先 `ctx->end()`**。`alloc` 不提交命令，但池内存可能被上一条
   命令引用；写入前确保前一批已完成。
2. **Tensor 要活到本批次提交完成**。中途 `reset()` 掉临时张量会让命令引用已释放
   的缓冲。框架内部临时量用 `ctx->keep()` 保活。
3. **同一个算子内 dtype 必须一致**。fp16 模型进 `cross_entropy` 前先 `cast` 到 f32。
4. **建参数后要 flush 再写初值**。`make_param` 会做一次 GPU 清零；直接写
   `p->value.f32()` 前调用 `ctx->end()`。`layers.h` 的 `create()` 已代劳。

```cpp
Tensor t = ctx->alloc({4, 8}, DType::F16);
ctx->end();                                   // 等之前的批次结束
for (i64 i = 0; i < t.numel(); ++i) t.f16()[i] = f32_to_f16(0.1f * i);

Tensor y = ctx->alloc({4, 8}, DType::F16);
ctx->gelu_fwd(t, y);                          // 记录使用 t 的命令
ctx->end();                                   // 提交并等待
float v = f16_to_f32(y.f16()[0]);             // 现在读回安全
```

---

## 4. 训练流程

固定五步，顺序不能乱：

```cpp
zero_grads(params);              // 1. 梯度清零（GPU）
auto y = model_forward(...);     // 2. 前向，建图
auto loss = ...;                 //    标量损失节点
backward(loss);                  // 3. 反向，梯度累加到 params
opt.update(*ctx, params);        // 4. AdamW
ctx->end();                      // 5. 提交 + fence wait
float l = loss->value.f32()[0];  //    此时读回才安全
```

- `zero_grads` 把每个参数的 `grad` 清零；不要跳过，否则梯度会跨 step 累加。
- 损失必须是标量节点（如 `cross_entropy`），`backward` 只接受标量根。
- 日志/评估读取共享内存前必须 `end()`。

手写 AdamW 也可以：

```cpp
std::vector<Tensor> m, v;
for (auto& p : params) { m.push_back(ctx->zeros(p->value.shape)); v.push_back(...); }
ctx->adamw(W->value, W->grad, m[i], v[i], AdamCfg{}, step);
```

---

## 5. fp16 存储 + fp32 累加

```cpp
auto W = make_param(*ctx, {64, 64}, DType::F16);   // 权重 fp16
auto b = make_param(*ctx, {64}, DType::F16);
ctx->end();
// 初始化写 p->value.f16()

auto logits = linear(*ctx, x, W, b);               // 激活也是 fp16
auto logits32 = cast(*ctx, logits, DType::F32);    // CE 要求 f32
auto loss = cross_entropy(*ctx, logits32, tgt);
```

- 梯度 dtype 跟随参数；AdamW 的一阶/二阶矩固定 f32。
- 设备不支持 16-bit storage 时，`alloc(..., F16)` 会抛出明确异常；可在启动时
  `try/catch` 后回退 f32 或 CPU。
- 当前未做 loss scaling，梯度极小（<1e-5）时 fp16 可能下溢；需要时可先把 loss
  乘一个 scale，反向后除回去。
- `LayerNorm`/softmax/attention 的统计量和累加器始终 fp32，只有存储是 fp16。

---

## 6. Attention

形状约定：

| 张量 | 形状 |
|---|---|
| q | `[B, H, T, D]` |
| k / v | `[B, H, S, D]` |
| out | `[B, H, T, D]` |
| lse | `[B, H, T]`，f32 |
| dQ / dK / dV | 同 q / k / v |

`D ≤ 128`，支持 causal 和 T≠S。`scale=0` 时自动取 `1/sqrt(D)`（autograd 层）。

```cpp
auto q4 = reshape(*ctx, qNode, {B, H, T, D});
auto o  = attention(*ctx, q4, k4, v4, /*scale=*/0.f, /*causal=*/true);
auto flat = reshape(*ctx, o, {B, T, H * D});
auto logits = linear(*ctx, flat, Wo, bo);
```

训练用 `attention()` 会自动建反向；推理/调试可直接调底层：

```cpp
Tensor out = ctx->alloc({B, H, T, D}, dt);
Tensor lse = ctx->alloc({B, H, T}, DType::F32);
ctx->attention_fwd(q, k, v, out, lse, 1.0f / std::sqrt((float)D), true);
ctx->attention_bwd(q, k, v, out, dout, lse, dq, dk, dv, scale, true);
ctx->end();
```

tile 尺寸（BR×BC）按设备 shared 内存自动选择，subgroup 归约在支持时自动启用；
`ctx->info()` 会打印 `attn 4x8 | sg 4`。头维超过 128 会直接报错。

---

## 7. KV cache 推理

单 token 解码：

```cpp
const int B=2, H=4, cap=256, D=32;
auto dt = DType::F16;

KVCache cache = KVCache::create(*ctx, B, H, cap, D, dt);
Tensor q1   = ctx->alloc({B, H, 1, D}, dt);       // 新 token 的 q
Tensor k1   = ctx->alloc({B, H, 1, D}, dt);       // 新 token 的 k/v
Tensor v1   = ctx->alloc({B, H, 1, D}, dt);
Tensor out1 = ctx->alloc({B, H, 1, D}, dt);
Tensor lse1 = ctx->alloc({B, H, 1}, DType::F32);

// 每个解码步（主机侧写入 q1/k1/v1 后）：
cache.append(*ctx, k1, v1);      // 写入 cache[len], len++
cache.decode(*ctx, q1, out1, lse1);
ctx->end();
```

规则：

- `cache.len` 是当前有效长度；`append` 会检查容量并在 `len+S > cap` 时报错。
- `q` 必须是 `[B,H,1,D]`；`out` 同形；`lse` 是 `[B,H,1]` f32。
- `KVCache` 内部维护 `[B,H,cap,D]` 的 K/V 和 `[B,H,cap]` 的 fp32 分数 scratch。
- 新会话调用 `cache.reset()`，不需要重新分配。
- 预填充阶段可直接用 `attention_fwd(causal=true)` 得到整段输出，再用 `kv_write`
  把整段 K/V 写进 cache。

底层两步（自定义批处理时）：

```cpp
ctx->kv_write(kNew, vNew, kCache, vCache, /*pos=*/len);
ctx->attention_decode(q, kCache, vCache, scores, out, lse, /*len=*/len + 1, scale);
```

`./build/decode --fp16 --len 64` 会把逐 token 解码结果与一次 full causal
attention 对拍并打印误差。

---

## 8. 模块层

```cpp
TransformerBlock block = TransformerBlock::create(*ctx, /*d_model=*/12,
                                                  /*heads=*/3, /*d_ff=*/24,
                                                  DType::F16, /*seed=*/11);
Linear head = Linear::create(*ctx, 8 * 12, 3, DType::F16, 51);

std::vector<NodePtr> params = block.params();
for (auto& p : head.params()) params.push_back(p);

AdamW opt;
opt.cfg.lr = 3e-3f;
opt.init(*ctx, params);

auto h = block.forward(*ctx, make_input(*ctx, x));   // [B,T,12]
auto logits = head.forward(*ctx, reshape(*ctx, h, {B, 8 * 12}));
auto loss = cross_entropy(*ctx, cast(*ctx, logits, DType::F32), tgt);
```

| 模块 | 关键参数 | 说明 |
|---|---|---|
| `Linear` | `in, out, dtype, seed, bias=true` | `[.., in] -> [.., out]` |
| `LayerNorm` | `n, dtype` | 最后一维；`eps=1e-5` |
| `MultiHeadAttention` | `d_model, heads, dtype, seed, causal` | QKV/输出投影 |
| `TransformerBlock` | `d_model, heads, d_ff, dtype, seed, causal` | pre-norm 残差块 |
| `KVCache` | `B, H, cap, D, dtype` | 推理缓存 |
| `AdamW` | `cfg` | fp32 矩 |

注意：`create()` 内部会 `ctx->end()` 一次以写入初始权重，请在构建模型时调用，
不要在一步训练的中间调用。

---

## 9. 自定义层 / 新算子

**组合现有算子**：直接用 `add/gelu/reshape/cast/layernorm/attention` 拼图，
反向自动接上。例如残差 MLP：

```cpp
auto h = add(*ctx, x, gelu(*ctx, fc1.forward(*ctx, x)));
auto y = add(*ctx, h, fc2.forward(*ctx, h));
```

**新增 GPU 算子**的步骤：

1. 在 `shaders/` 写 `.comp`，用 `#ifdef STORAGE_F16` 同时支持 f16/f32；
   需要归约时用 `#ifdef USE_SUBGROUP` 提供 subgroup 快路径。
2. 在 `CMakeLists.txt` 把名字加入 `F16_SHADERS`（和需要时的 `SG_SHADERS`）。
3. 在 `Context` 加纯虚方法；Vulkan 后端用 `dispatch`/`dispatchTyped`/
   `dispatchReduction` 实现，CPU 后端加参考实现。
4. 需要训练就加 autograd 节点（参考 `cast/reshape/add/layernorm`），
   注意梯度 dtype 跟随输入、临时量 `keep()`。
5. 在 `test_ops` 加 CPU↔Vulkan 对拍和有限差分。

---

## 10. 运行选项与调优

```cpp
VulkanOptions opt;
opt.deviceIndex = -1;            // -1 自动选 UMA/compute 设备
opt.memoryBlockMB = 16;          // 内存池块大小
opt.attentionSharedKB = 32;      // attention tile 的 shared 预算上限
opt.enablePushDescriptors = true;// 不支持时自动回退
opt.verbose = true;              // 打印设备信息
auto ctx = Context::createVulkan(opt);
```

`info()` 示例：`Vulkan llvmpipe | UMA yes | memType 0 | pushdesc yes | attn 4x8 | sg 4`。

- **tile**：32 KiB shared 设备通常选 4×8；64 KiB 可能选 8×16。占用率下降时把
  `attentionSharedKB` 调小。
- **内存**：`peakBytes()` 可暴露给 UI；移动端把 `memoryBlockMB` 设 4–8。
- **提交**：训练一步一次提交；解码每 token 一次提交，批量请求建议合批减少 fence。
- **精度**：优先 fp16 存储 + fp32 累加；CE/AdamW 矩保持 f32。

---

## 11. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| `no suitable Vulkan compute device` | 无 Vulkan 驱动；用 `--cpu` 或安装 `mesa-vulkan-drivers` |
| `fp16 storage is not supported` | 设备缺 16-bit storage；改用 f32 |
| `attention: head dim must be in 1..128` | 头维过大；拆头或换实现 |
| 训练 loss 不降 / 结果全 0 | 漏了 `zero_grads`、漏了 `end()`、host 写发生在提交前 |
| 偶发错误值 / 崩溃 | Tensor 提前释放；确保临时量活到 `end()` |
| `matmul: dtype mismatch` | 同算子混用 f16/f32；先 `cast` |
| `softmax_ce: logits must be f32` | fp16 logits 未 cast |
| 真机比预期慢 | 检查 `info()` 的 tile/sg；小模型受提交开销限制 |
| Android 链接失败 | 指定 NDK 的 `libvulkan.so`，API ≥ 26 |

验证环境是否正常：

```bash
./build/test_ops          # 11 组检查
./build/quickstart        # 最小训练
```

---

## 12. API 速查

### Context（后端）

| 方法 | 说明 |
|---|---|
| `createVulkan(opt)` / `createCPU()` | 创建后端 |
| `alloc(shape, dtype=F32)` | 分配张量 |
| `zeros(shape, dtype=F32)` | 分配并清零 |
| `end()` / `sync()` | 提交并等待 |
| `fill/copy/add_inplace` | 基础写操作 |
| `matmul(a,b,c,ta,tb,acc)` | 2D 矩阵乘 |
| `bias_add/bias_grad` | 偏置 |
| `relu_fwd/bwd, gelu_fwd/bwd` | 激活 |
| `softmax_ce(logits,targets,rowloss,loss,dlogits,B,invB)` | 融合 CE |
| `adamw(p,g,m,v,cfg,step)` | 优化器 |
| `cast(dst,src)` | f32↔f16 |
| `attention_fwd/attention_bwd` | 训练注意力 |
| `transpose_bthd(src,dst,to_bhtd)` | head 转置 |
| `layernorm_fwd/bwd/bwd_params` | LayerNorm |
| `kv_write / attention_decode` | 推理 |
| `info() / poolBytes() / peakBytes()` | 诊断 |

### 自动微分（vktrain.h）

`make_param`、`make_input`、`mm`、`linear`、`relu`、`gelu`、`cross_entropy`、
`cast`、`reshape`、`add`、`transpose_bthd`、`layernorm`、`attention`、
`backward`、`zero_grads`。

### 模块层（layers.h）

`Linear`、`LayerNorm`、`MultiHeadAttention`、`TransformerBlock`、`KVCache`、
`AdamW`；均提供 `create(...)`、`forward(...)`、`params()`（KVCache 为
`append/decode/reset`）。

---

## 13. 相册位置训练台

`examples/location_app.cpp` + `location_app.html` 是一个可在手机浏览器操作的上层示例：
扫描相册、读 GPS EXIF、清洗/切分数据、配置 MLP、后台训练并实时监控。

```bash
cmake --build build --target sample_data   # 首次生成演示相册
./build/location_app --port 8090 --data sample_data
# 手机浏览器打开 http://127.0.0.1:8090
```

完整说明（真实相册路径、API、限制）见 **[LOCATION_APP.md](LOCATION_APP.md)**。

## 14. 测试与基准

```bash
./build/test_ops
./build/train_mlp --fp16 --steps 200
./build/train_attn --fp16 --steps 150
./build/train_attn --compare --fp16
./build/decode --fp16 --len 64
./build/decode --fp16 --len 256 --dim 64
```

设计细节与实测数据见根目录 `README.md`。
