# 相册位置训练台（location_app）

一个可在手机浏览器里操作的端到端示例：

1. **扫描相册目录**，读出 JPEG 的 GPS EXIF（缺失时回退到 `manifest.csv`）。
2. **清洗数据集**：坐标边界、近重复照片、网格类别、每格最小样本、训练/验证切分。
3. **定义模型与数据管路**：隐藏层、激活、fp16/fp32、学习率、batch、epochs。
4. **训练并监控**：train/val loss、验证准确率、ms/step、图片/秒、峰值显存、日志、位置散点。

后端就是 vktrain：UMA 内存、分块 attention、fp16、AdamW 都走同一套 `Context`。

---

## 1. 启动

首次需要生成演示数据（需要 ImageMagick + exiftool）：

```bash
cmake --build build --target sample_data
```

启动：

```bash
./build/location_app --port 8090 --data sample_data
# UI: http://127.0.0.1:8090  (open in the phone browser)
```

手机浏览器（同一台设备）打开 **http://127.0.0.1:8090**。

如果浏览器访问不到 proot 内的 localhost，可改为监听局域网：

```bash
./build/location_app --host 0.0.0.0 --port 8090
# 手机浏览器打开 http://<手机 Wi-Fi IP>:8090
```

程序只依赖本地文件和 vktrain，不联网。

---

## 2. 扫描真实相册

在 DSH App 的设置里打开 **「访问手机文件」**，让 Ubuntu 环境能看到手机存储，然后：

- 在页面「照片目录」里填相册路径，例如 `/sdcard/DCIM/Camera`；
- 点「扫描目录」。

注意：

- 支持 JPEG / PNG；**HEIC 不支持**（`stb_image` 只解这两类）。如果相机存 HEIC，
  先转成 JPEG（相机设置，或 `heif-convert`）。
- 没有 EXIF GPS 的照片会被跳过；如果目录里有 `manifest.csv`（格式
  `file,lat,lon`），会用文件里的坐标兜底。
- proot 看不到相册通常是权限问题，不是程序问题。

---

## 3. 页面流程

### ① 相册与位置
显示图片总数、含 GPS 数、清洗丢弃数、训练/验证样本、网格类别数。

### ② 清洗与数据管路
- **网格 N×N**：把经纬度 bbox 等分成 N×N 个格子，每个有效格子是一个类别。
- **每格最少样本**：样本太少的格子被丢弃（避免学不会的类）。
- **验证集比例**。
- **去重精度（度）**：坐标四舍五入到该精度后相同的照片只保留一张；0 关闭。
- **坐标范围**：默认自动取数据 bbox，也可手动指定。

点「应用清洗 / 重建」后，数据管路是：

```
文件 → EXIF/manifest → 坐标过滤 → 去重 → 网格编码 → 小类丢弃
     → 随机 train/val → 22 维图像特征标准化
```

### ③ 模型结构
- 隐藏层：逗号分隔，例如 `32,32`（最多 4 层，每层 4–256）。
- 激活：ReLU / GELU。
- 精度：fp32 / fp16 存储（GPU 需支持 16-bit storage）。
- 学习率、batch、epochs、seed。

模型是一个 MLP：`22 → hidden… → 类别数`，损失为交叉熵，优化器 AdamW。

### ④ 训练监控
- 进度条与 epoch 计数；
- train/val loss、val accuracy；
- ms/step、图片/秒、峰值 MiB；
- 后端与设备信息（本机是 lavapipe 软件 Vulkan，真机 NDK 构建会用 GPU）；
- 日志面板；
- 位置散点（颜色=类别，实心=训练，空心=验证）与 loss 曲线。

训练在后台线程，页面每 0.7 秒轮询状态；「停止」会 cooperative 地在下一个 batch 退出。

---

## 4. 图像特征（为什么不用 CNN）

每条样本取缩略图的 22 维统计特征：

| 特征 | 维度 |
|---|---|
| RGB 均值 / 标准差 | 6 |
| 每通道 4-bin 直方图 | 12 |
| 亮度均值 / 标准差 | 2 |
| 宽高比（log） | 1 |
| 文件大小（log） | 1 |

这是为了在手机 CPU/集显上也能秒级训练，并把重点放在数据管路和监控上。
要换成图片→位置的视觉模型，需要补卷积/attention 图像编码器（框架已有 attention
和 fp16，但还没有 conv kernel）。

---

## 5. HTTP API

页面本身是 `/`（单文件 HTML）。所有写操作走 `application/x-www-form-urlencoded`。

| 方法 | 路径 | 参数 | 作用 |
|---|---|---|---|
| GET | `/api/status` | - | 训练状态、指标、历史、日志 |
| GET | `/api/points` | - | 清洗后的点 `[lat,lon,class,split]` |
| POST | `/api/scan` | `path` | 扫描目录并重建数据集 |
| POST | `/api/apply` | 清洗/模型参数 | 只重建数据集，不训练 |
| POST | `/api/train` | 同上 | 启动后台训练 |
| POST | `/api/stop` | - | 请求停止 |

参数：`path, gridN, minPerCell, valSplit, dedupe, autoBounds, latMin, latMax,
lonMin, lonMax, hidden, activation, lr, batch, epochs, seed, fp16`。

示例：

```bash
python3 - <<'PY'
import urllib.request, urllib.parse, json
base='http://127.0.0.1:8090'
def post(p, d):
    return json.loads(urllib.request.urlopen(urllib.request.Request(
        base+p, data=urllib.parse.urlencode(d).encode())).read())
print(post('/api/scan', {'path':'sample_data'})['summary'])
print(post('/api/train', {'hidden':'32,32','epochs':'40','lr':'0.004'})['ok'])
PY
```

---

## 6. 示例数据

`sample_data/` 是脚本生成的：3×3 共 9 个“街区”，每个街区一种颜色主题，GPS 坐标带
抖动；同时写了 `manifest.csv` 作为 EXIF 的兜底。

重新生成（需要 ImageMagick + exiftool，仅生成时需要）：

```bash
python3 tools/gen_photo_dataset.py sample_data
```

本机验证结果（126 张，9 类）：

```
扫描: 126 张，含 GPS 126，解码 126
清洗: 丢弃 12（去重），9 类，train 91 / val 23
训练: 30 epoch，val acc 91.3%，train loss 0.17，约 7 ms/step
```

真实照片不会这么容易线性可分；这里的数字只用于验证管路和监控。

---

## 7. 限制

- 只支持 JPEG/PNG，不支持 HEIC/RAW。
- 特征是全局统计，不含空间结构；不是图像定位模型。
- 网格类别依赖当前数据 bbox，换一批数据要重新训练。
- 训练与 HTTP 服务在同一进程；关闭进程会中止训练。
- 服务默认只监听 127.0.0.1；跨设备访问需 `--host 0.0.0.0`。
- 页面无鉴权，不要在有不可信设备的网络里用 `0.0.0.0` 长时间运行。

---

## 8. 文件

```
examples/location_app.cpp     HTTP 服务、EXIF、特征、清洗、训练线程
examples/location_app.html    单页 UI
tools/gen_photo_dataset.py    合成相册数据
third_party/stb_image.h       JPEG/PNG 解码（单头文件）
```
