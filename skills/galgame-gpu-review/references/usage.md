# 运行与复核

在 Skill 目录定位 scripts。下面用 Windows 语法。项目输入可用绝对路径。Python 3.11+、NumPy 和 Pillow 执行像素检查，图形窗口另需 Tk。手动打开窗口时加 `--view`，自动化默认只写本机报告。

## 输入

~~~json
{
  "root": ".",
  "radius": 12,
  "pairs": [
    ["reference/001.png", "port/001.png"],
    {
      "original": "reference/002.png",
      "port": "port/002.png",
      "expected": "人物在左侧，表情为微笑",
      "expected_id": "smile",
      "observed_id": "neutral",
      "critical": true
    }
  ]
}
~~~

相对路径从清单所在目录的 root 起算。静态 PNG、BMP、WebP 和 JPEG 以解码后的 RGBA 比较，保留全透明处的颜色差异。同名目录配对只适用于相对路径有相同语义的采集。两列数组可用于 batch，带预期状态的对象用于 review。radius 只影响平移搜索。

~~~powershell
py -3 -B scripts/prepare.py doctor
py -3 -B scripts/prepare.py pairs D:\ref D:\port D:\pairs.json
py -3 -B scripts/review.py D:\pairs.json --mechanical
py -3 -B scripts/review.py D:\pairs.json --output D:\review-01
py -3 -B scripts/review.py D:\review-01\review.json --view
~~~

默认报告保存在私有数据目录的 reports 下。指定 --output 时使用新目录。退出码 2 代表报告含缺失输入或模型运行不完整。优先读 brief.txt，必要时从 review.json 按编号读取原图路径、边界框和差异像素。窗口支持并排、空格切换、差异放大与人工标记。仅打开自己生成的可信报告。

相同像素一般跳过推理，资源 ID 冲突仍单独报告。极轻微 RGB 差异每十对抽一对优先复核。模型判断未见变化的差异图保留供复查。不要依赖模型给出的细分类。已见它将遮挡和错位归到缺字，也会漏掉平移。遇到缺字、残影或局部错位，结合脚本状态、原版帧和实际渲染确认。

## OpenCL 加速

~~~powershell
py -3 -B scripts/portgpu.py info
py -3 -B scripts/portgpu.py align D:\a.png D:\b.png --radius 16 --roi 0 0 960 540
py -3 -B scripts/portgpu.py --out D:\shifts.json batch D:\pairs.json
py -3 -B scripts/portgpu.py --out D:\neighbors.json match D:\shots
py -3 -B scripts/portgpu.py --out D:\layers.json assemble D:\scenes.json
~~~

这条路径需要 Windows OpenCL 驱动。默认查找 RX 9070，可用全局参数 --gpu 指定唯一设备名片段。默认缓冲上限 1,024 MiB，--vram-mib 可设 8 到 4,096。匹配同尺寸近邻可能需要平方级比较，按章节分组。位移右、下为正，边界框右下不含端点。保留完整原位差异，最优偏移有并列时不据此改坐标。模型与重型 GPU 作业错峰。

组装清单需要完全不透明的底图。图层从下往上，非预乘 RGBA、整数坐标、普通透明度，支持越界裁切。遇到旋转、缩放、滤镜和其他混合模式用引擎实帧验证。

~~~json
{"scenes":[{"base":"bg.png","reference":"capture.png","layers":[{"file":"sprite.png","x":20,"y":0,"opacity":255}]}]}
~~~

## 本地推理与恢复

私有数据目录依次取环境变量 VN_GPU_HOME、用户 Codex 目录内 galgame-gpu-review.json 的 data_dir 字段，最后使用该 Codex 目录下 local-data/galgame-gpu-review。路径须为绝对路径，避开公开仓库。已有 VN-GPU 时指向包含 local-model 和缓存库的父目录。

已安装的设备可用 `py -3 -B scripts/prepare.py doctor --verify` 检查哈希。新机器仅在用户同意下载、磁盘与硬件合适时执行 `py -3 -B scripts/prepare.py install-model`。从 [Qwen](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) 和 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b8500) 获取锁定版本，约 6.3 GB，按清单校验，不覆盖损坏的现有文件。仅验证过 Windows x64、Vulkan0 对应 RX 9070 且有 OpenCL 驱动的本地模型路径。启动前要求可用显存至少 10 GiB，运行时尽量保留 2 GiB，低于时中止本次推理。临时服务只绑定回环地址、随机认证、任务结束释放。

缓存包含本地判断和人工状态，不同步到 GitHub。素材哈希、模型或预期状态变化时需重算相关项。无完整证据时只报告观察，不从比较速度、模型调用量推算实际额度节省。
