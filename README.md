# 视觉小说移植画面复核 · Galgame GPU Review

让 Codex 先看几行本机简报，需要时再打开具体帧。将有相同场景和进度的原版、移植版截图放在两棵同结构目录中，即可检查缺图、像素差、透明度变化和位置偏移。可选的本地视觉模型帮助排序，人工决定哪些差异需要进一步处理。

**[Skill 入口](skills/galgame-gpu-review/SKILL.md)　·　[完整命令与清单格式](skills/galgame-gpu-review/references/usage.md)　·　[Godot 移植](https://github.com/keshi77Y/galgame-godot-port)　·　[Ren’Py 移植](https://github.com/keshi77Y/galgame-renpy-port)**

## 安装到 Codex

将本仓库的 `skills/galgame-gpu-review` 安装到 Codex 用户技能目录。可让 Codex 从本仓库安装这个子目录，也可在 Windows PowerShell 中执行下面的命令。已安装时先比较本地变更，避免覆盖已有文件。

~~~powershell
git clone --depth 1 https://github.com/keshi77Y/galgame-gpu-review.git
$base = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME '.codex' }
$target = Join-Path $base 'skills/galgame-gpu-review'
if (Test-Path -LiteralPath $target) { throw '已安装，请核对现有版本。' }
New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null
Copy-Item -LiteralPath .\galgame-gpu-review\skills\galgame-gpu-review -Destination $target -Recurse
~~~

在新会话中可以直接说「用 $galgame-gpu-review 比较这两份游戏截图，先给我需要复核的编号」。自动选用取决于当前客户端加载的技能与项目指令。单独克隆仓库不会修改全局指令。

## 从两份截图开始

在包含 SKILL.md 的目录执行。Python 3.11+ 需要 NumPy 和 Pillow，可在自己的 Python 环境安装这两个包。配对清单和报告应留在私有目录。

~~~powershell
py -3 -B scripts/prepare.py doctor
py -3 -B scripts/prepare.py pairs D:\original D:\port D:\pairs.json
py -3 -B scripts/review.py D:\pairs.json --mechanical
~~~

- **纯像素检查**不需要模型。即使某一侧缺图也会留下异常记录。打开窗口时另加 `--view`，需要 Tk。
- **OpenCL** 可查近似帧、测量平移和核对普通透明图层。Windows 上以 RX 9070 验证，其他 GPU 需单独测试。
- **本地视觉复核**为可选项。首次配置请先读[运行环境与下载说明](skills/galgame-gpu-review/references/usage.md)。当前锁定 Windows x64、RX 9070、llama.cpp Vulkan 和 Qwen3-VL 8B Q4。约 6.3 GB 依赖单独获取。脚本不会将截图发往外部服务。模型推理使用临时本机回环服务，任务结束释放资源。
- **按需交接**先读 brief.txt。review.json、截图路径、模型判断、缓存和人工标记只保存在本地。若使用 Codex 进一步复核，只选择确有必要的文本或图片。

## 证据边界

一次本地试验使用 8 张底图构造 51 对校准样本。模型独立标出了 35 处注入缺陷中的 34 处，漏掉一次平移，另有 2 次误报。像素规则在这批规则化样本上也能识别所有注入缺陷。模型对具体类别的判断不可靠，因此只提示疑点。另一次 18 对截图试跑中，16 次本地推理在相同输入下全部命中缓存。上述结果来自开发机，未随仓库分发游戏画面或私有报告。不能据此推断其他游戏的准确率、Codex 额度节省比例或整作可玩性。

开发者可从仓库根目录运行 `py -3 -B -m unittest discover -s tests`。测试只用临时合成数据，不要求显卡和模型下载。
