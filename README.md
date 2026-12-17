# LiteSVC V4 清晰度优先

LiteSVC 是本地单角色歌声转换工具。已有模型可以直接翻唱，自己的对白或歌唱录音可以训练成独立角色。WebUI 默认选择 V3.6，保留 V3.5 基础音色路径。

## 模型架构

```text
目标歌曲 ── BS-RoFormer ─┬─ 主唱 ── Whisper 内容特征 + RMVPE 基频 + 能量
                        │                         ↓
                        │              单角色声学模型 + 可选音色检索
                        │                         ↓
                        │              浅扩散细化 Mel 频谱
                        │                         ↓
                        │              PC-NSF-HiFiGAN → 翻唱人声
                        └─ 伴奏 ─────────────────────→ 混音 → WAV / MP3
```

| 模式 | 声音来源 | 适用场景 |
|---|---|---|
| V3.5 基础音色 | 单角色声学模型、浅扩散，可选角色检索库 | 对白训练、单一唱法、公开精简包 |
| V3.6 多声线 | 在同一角色底模上增加声线原型、四头余弦注意力和分组检索 | 同一歌手有多种唱法，需要切换音色和演唱细节 |

每个角色单独训练。V3.6 用同组不同片段做监督对比学习，按组平衡采样。借鉴 [VibE-SVC2](https://arxiv.org/abs/2606.17126) 的独立控制思路，分别处理基频和线性能量的慢速轮廓与快速变化。声线模块在声学解码前调整颤音、力度和检索特征，在浅扩散后补偿频谱。没有分组或选择「基础音色」时，沿用 V3.5 路径。

### V4 清晰度优先（实验版）

在 WebUI 选择 V4、已有角色及目标歌曲，使用基础音色进行预览或翻唱。V4 使用 V3.6 基础人声提供中低频音色和强弱参考，ContentVec 与 RMVPE 提供内容及音高，同角色 RVC v2 解码器生成整句波形。此路径可能减弱音高跟随，仍有辅音错读和促音偏弱的问题，详见 [#23](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/issues/23)。

需要在完整角色目录中额外提供匹配的 `articulation.pt` 和 `consonants.ts`，并准备 `checkpoints/vec-768-layer-12.onnx`。仓库只提供代码，常规训练不会自动生成这些资产，缺少资产时请选择 V3.6。V4 暂不支持分组声线或直接训练。单曲音素修正工具不自动应用到 WebUI。

## 项目架构

```text
工作目录/
├─ characters/                  可选，按角色存放训练素材
├─ music/                       可选，WebUI 自动列出这里的目标歌曲
└─ LiteSVC/
   ├─ Studio.bat                Windows 启动入口
   ├─ litesvc/
   │  ├─ __main__.py            命令行入口
   │  ├─ acoustic/              音高、声学模型、音域反馈、浅扩散和声线
   │  ├─ data/                  对白整理与切分
   │  └─ web/                   网页、任务服务、分轨、训练与混音
   ├─ requirements/             模块依赖
   ├─ checkpoints/              公共训练基础模型
   ├─ model/                    WebUI 唯一角色库，每个角色或训练版本一个子目录
   ├─ cache/
   │  ├─ webui/tracks/          歌声训练和目标翻唱共享的人声缓存
   │  ├─ stems/                 分轨模型、代码和配置
   │  └─ pcnsf2025.oudep        训练和角色打包使用的声码器
   ├─ outputs/studio/           训练中间文件、任务日志和音频
   ├─ tests/                    模块测试
   └─ ci/                       模块选择与 CI gate 检查
```

[项目规格 #1](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/issues/1) 描述了单角色训练与转换目标。音频、模型和缓存保存在本机。也可以从 WebUI 浏览其他本地目录，无需移动原文件。

## 使用指南

### 1. 配置环境

以下示例使用 Windows PowerShell、Git 和 Python 3.11。所有相对路径都从仓库根目录开始。首次安装需要联网，模型齐备后可以离线运行。

```powershell
git clone https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC.git
Set-Location LiteSVC
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
```

**CPU 环境**适合检查流程和短音频试跑。

```powershell
& $py -m pip install -r requirements/web.txt
```

**NVIDIA GPU 环境**建议用于训练和完整歌曲。跳过上面的 CPU 安装命令。按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择与显卡、驱动匹配的 CUDA 版本，在虚拟环境安装匹配的 torch 和 torchaudio。随后执行下面的命令，排除仓库为 CPU 测试固定的两个包。

```powershell
$deps = Get-Content requirements/acoustic.txt, requirements/web.txt |
  Where-Object { $_ -and $_ -notmatch '^(-|torch==|torchaudio==|#)' }
& $py -m pip install -r requirements/data.txt $deps
& $py -c "import torch, torchaudio; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

确认输出含 `True` 和显卡名称。若显示 `CPU`，请先检查驱动和虚拟环境中的 PyTorch 版本。WebUI 自动选择可用的 CUDA 设备。

### 2. 下载模型

| 使用目的 | 需要准备 |
|---|---|
| 用已有角色翻唱干声 | A 公共基础模型 + B 角色包 |
| 用自己的对白或干声训练 | A 公共基础模型 |
| 训练样本或目标曲目含伴奏 | 在上述基础上增加 C 分轨文件 |

**A · 公共基础模型**

按表中路径创建目录并保存文件。保留声码器的压缩格式。使用前请核对上游许可。

| 下载 | 本地路径 |
|---|---|
| [Whisper Small 多语言版](https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt) | `checkpoints/small.pt` |
| [RMVPE ONNX](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx) | `checkpoints/rmvpe.onnx` |
| [PC-NSF-HiFiGAN 2025.02](https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep) | `cache/pcnsf2025.oudep` |

**B · 直接使用公开角色**

从 [V3.5 Release](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/tag/v3.5) 下载 [Lan](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/download/v3.5/LiteSVC-Lan-v3.5.zip) 或 [Sakura](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/download/v3.5/LiteSVC-Sakura-v3.5.zip) 及 [SHA256SUMS.txt](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/download/v3.5/SHA256SUMS.txt)。将 ZIP 和校验文件放在仓库根目录，按下例核对并安装。安装另一个角色时改动第一行即可。

```powershell
$role = "Lan"
$zip = "LiteSVC-$role-v3.5.zip"
$expected = (Get-Content SHA256SUMS.txt | Where-Object { $_.EndsWith("  $zip") }) -split '\s+'
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected[0]) { throw "SHA256 mismatch" }
Expand-Archive -LiteralPath $zip -DestinationPath model
Copy-Item checkpoints/small.pt, checkpoints/rmvpe.onnx -Destination "model/$role/"
Copy-Item cache/pcnsf2025.oudep "model/$role/vocoder.oudep"
```

角色目录应有 `best.pt`、`diffusion.pt`、`voice.json` 和刚复制的三个文件。精简包只支持基础音色推理，WebUI 会关闭检索。公开仓库提供 V3.6 训练和推理代码，不含私人歌手权重、训练录音、检索库或续训数据。要使用多声线，请按第 5 节自行训练。

**C · 带伴奏歌曲的分轨文件**

从 [Music Source Separation Training 固定版本](https://github.com/ZFTurbo/Music-Source-Separation-Training/tree/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679) 获取下列实现和配置，另行下载 UVR 检查点。分轨会加载 Python 代码，请使用表中的固定版本。只使用对白和干声时可跳过此项。

| 下载 | 保存位置 |
|---|---|
| [bs_roformer.py](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/models/bs_roformer/bs_roformer.py) | `cache/stems/models/bs_roformer/bs_roformer.py` |
| [attend.py](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/models/bs_roformer/attend.py) | `cache/stems/models/bs_roformer/attend.py` |
| [317 配置](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml) | `cache/stems/vocals.yaml` |
| [BS-RoFormer 317 权重](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt) | `cache/stems/model_bs_roformer_ep_317_sdr_12.9755.ckpt` |

### 3. 一键启动

双击 [Studio.bat](Studio.bat)。启动器优先使用仓库中的 `.venv`，缺失时使用系统 Python。浏览器会打开 [本地工作室](http://127.0.0.1:7860/)。命令行也可以运行下面的命令，端口冲突时替换端口号。

```powershell
.\.venv\Scripts\python.exe -m litesvc webui --port 7860
```

服务只监听本机。保持终端开启，关闭网页后任务仍会继续。结束服务前请等待任务完成。配置好新角色后点「刷新列表」。

### 4. 用已有模型翻唱

1. 在「使用已有模型」选择版本、角色和声线。精简包没有独立声线。选择 V3.5 可回到基础音色。
2. 从列表或「浏览」选择目标歌曲，支持 WAV、FLAC、OGG 和 MP3。带伴奏时开启「自动分离人声与伴奏」，可先点「仅分轨」检查主唱。输入干声时关闭分轨，输出也不会自动添加伴奏。
3. 首次建议保持原调。整体移调以半音为单位，同步改变人声和伴奏。调整人声、伴奏增益时使用 dB。完整模型可以调检索强度，V3.6 声线还可以单独调颤音、力度和声线特征。
4. 选择有人声的起点，点「试听 15 秒」。检查咬字和长音，按需调整浅扩散步数、强度和八度修复。试听独立分轨，边界可能与整曲略有差异。
5. 点「生成完整翻唱」，等待「已完成」。在「试听与下载」切换音轨或打开目录。可从历史任务套用参数再次生成。

### 5. 从样本训练到完整翻唱

先准备有权使用的同一角色录音。每次只训练一个角色，避免把不同歌手放在同一个训练目录。多声线可按下面的方式组织，选择 `歌手A` 为样本根目录。

```text
characters/歌手A/
├─ 明亮/
│  ├─ 歌曲一.wav
│  └─ 歌曲二.wav
└─ 柔和/
   ├─ 歌曲三.wav
   └─ 歌曲四.wav
```

1. 选择「训练新角色」，填写角色名，浏览样本文件夹。对白选「对白 / 说话」，带伴奏的训练歌选「歌声 · 自动分轨」，已分离的人声选「歌声 · 已有干声」。
2. 使用 V3.6 歌声训练时，上例选「每个子目录一种声线」。也可以按文件名分组。至少两组，每组至少 4 段有效片段。单一唱法选「不分组」。对白直接训练基础音色。建议每种唱法准备多首录音，减少模型记住单首歌混音的风险。
3. 在「训练设置」查看片段上限和各阶段步数。默认最多选 160 段，每段最长 7 秒，过滤短于 1.8 秒或有效人声不足的片段。音域扩展要求至少 16 个有声比例超过 55% 的训练片段，每级最多尝试 3 次，通过阈值为 95%。条件不足或首级未通过时使用原调底模。
4. 选好目标歌曲，按第 4 节设置分轨和参数。点击「一键训练并翻唱」，系统依次完成样本处理、特征提取、声学训练、可选音域反馈、浅扩散、可选声线训练、目标分轨、转换和混音。多声线默认使用按名称排序的第一组。若要指定其他声线，先点「仅训练并保存模型」，再在「使用已有模型」中选择训练结果和声线。
5. 在「运行日志」查看进度。每次任务保存在独立的 `outputs/studio/<任务编号>/`。训练成功后会将完整推理包独立保存到 `model/<任务编号>/`。WebUI 只扫描 `model/` 的直接子目录，显示角色名和版本。清理任务目录不影响推理，但会删除训练过程、续训数据和试听记录。任务失败时检查 `run.log` 末尾的提示。若模型列表为空，先检查角色目录是否多嵌套了一层、六个文件是否齐全。

| 输出 | 用途 |
|---|---|
| `mix.mp3`、`mix.wav` | 翻唱成品 |
| `lead.wav`、`backing.wav` | 目标主唱与分轨伴奏，未分轨时没有伴奏文件 |
| `vocal.wav` | 转换后的人声 |
| `request.json`、`run.log` | 运行参数和日志 |
| `model/<任务编号>/`（仓库根目录下） | 独立推理包，含声学权重、检索库、浅扩散、推理依赖及可选的 `styles.pt` 和 `labels.json` |

### 6. 复用与清理分轨缓存

歌声训练、仅分轨和翻唱共用 `cache/webui/tracks/`。首次分轨会保存双声道人声，伴奏由输入减去人声得到。更换角色或调整翻唱参数时，只要解码后的音频和分轨版本相同，日志就会显示「复用分轨缓存」。15 秒试听与整曲分别缓存。无法读取或格式不符的缓存会自动重建。

1. 等待训练、分轨和翻唱任务结束，关闭 WebUI。
2. 打开仓库下的 `cache/webui/tracks/`，仅删除需要清理的哈希命名 WAV 文件。目录不存在时无需操作。旧版 `cache/studio/` 中的同名文件可在停机时移入新目录，遇到重名时保留新版文件。
3. 重新启动 WebUI。对已清理的曲目执行「仅分轨」会重建缓存，再次运行时可从日志确认复用。

请保留 `cache/stems/`、`cache/pcnsf2025.oudep` 和其他运行依赖。清理分轨缓存不会删除 `model/` 中的角色或 `outputs/studio/` 中的成品。缓存含本地人声，请勿上传。
