# LiteSVC

在本机用同一角色的对白或歌声训练模型，再让角色演唱指定歌曲。已有角色包可直接翻唱。仓库提供代码、WebUI 和测试，角色录音、私人权重和歌曲留在本机。

## 模型架构

| 版本 | 适合的任务 | 角色模型 |
|---|---|---|
| **V3.6** | 用对白训练基础音色，或为同一歌手训练可切换的多种声线 | 声学模型、检索库、浅扩散、可选声线模块 |
| **V6.5 咬字增强** | 需要保护字头、音节过渡、主旋律和无词哼唱，可用日语歌词辅助 | 独立 RVC 生成器、角色内容特征库、咬字分支和音节索引 |

### V3.6

```text
人声 ── Whisper 两层内容特征 ── 128 维内容编码 ── 角色检索与声线控制 ──┐
     └─ RMVPE 基频、清浊音、能量 ────────────────────────────────────┤
                                                  声学模型 → 梅尔谱
                                                        ↓
                                           浅扩散 → PC-NSF → 干声
```

- 声学模型使用原速和两种变速视图学习相同的发音内容，结合音高和能量预测角色梅尔谱。可选音域扩展逐级验证升调和降调后的预测，通过后再用于训练。
- 多声线训练用同一角色的分组录音做对比学习。推理时通过四头余弦注意力和分组检索控制音色、颤音和力度。每个角色单独训练，声线分组用于区分同一歌手的不同唱法。

### V6.5 咬字增强

```text
完整人声 → 主唱追踪与哼唱检测 → 基频、主唱活动和音节边界
         ├─ Whisper + ContentVec ───────────→ 角色内容特征
         ├─ 日语 CTC + 可选歌词 ────────────→ 音素与时长提示
         └─ 多速率咬字分支 + 角色内音节检索 → 辅音和相邻元音过渡
                              ↓
               角色独立的 RVC 生成器 → 干声
```

1. **主唱追踪**结合基频候选、谐波、双声道差异及前后音节，减弱错位叠唱，保护主唱收尾。识别到哼唱时降低歌词约束，保留旋律。强叠唱或很轻的字头仍可能误判。
2. **短辅音重建**用局部交叉注意力读取音素上下文，在 RVC 声学先验、解码入口和第一级上采样处调节字头。训练时使用 2.5 毫秒步长的瞬态监督和局部发音回读。
3. **咬字增强**沿用 V3.6 的 Whisper 第 6、9 层、128 维内容编码、多速率一致性与梅尔谱差分监督。从当前角色的训练集建立辅音到元音的过渡索引，按上下文余弦相似度检索最多四条过渡。缺少可靠匹配时跳过该次检索。全程由同一角色的生成器合成，无需预先训练 V3.6。

## 项目架构

```text
工作目录/
├─ characters/角色名/           可选，WebUI 自动列出训练目录
├─ music/                       可选，目标歌曲及同名歌词
└─ LiteSVC/
   ├─ Studio.bat                Windows 一键启动
   ├─ litesvc/
   │  ├─ __main__.py            命令行入口
   │  ├─ acoustic/              内容编码、声学训练、主唱检测与解码
   │  ├─ data/                  对白整理和切分
   │  └─ web/                   WebUI、任务调度、分轨、歌词处理、混音
   ├─ requirements/             各模块依赖
   ├─ tools/
   │  ├─ checkpoints/           通用特征模型与主唱判别器
   │  ├─ rvc/                   RVC 源码、配置和通用预训练权重
   │  ├─ vocoder/               V3.6 声码器
   │  └─ stems/                 BS-RoFormer 分轨工具
   ├─ model/<角色包>/           WebUI 直接扫描的角色库
   ├─ cache/webui/tracks/       训练与翻唱共享的人声分轨缓存
   ├─ outputs/studio/<任务编号>/ 参数、日志、对齐记录与输出音频
   ├─ tests/                    合成样本回归测试
   └─ ci/                       模块检查与 CI gate
```

[项目规格 #1](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/issues/1) 说明单角色训练和转换的目标。录音和歌曲也可以放在其他位置，使用 WebUI 的「浏览」选择。

## 训练与翻唱使用指南

### 1. 安装环境

以下命令使用 Windows PowerShell、Git 和 Python 3.11。在仓库根目录操作。重新打开终端后，请重新设置 `$py`。

```powershell
git clone https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC.git
Set-Location LiteSVC
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
```

**CPU 和 NVIDIA GPU 两种安装方式任选一种。**

CPU 适合短音频试跑和检查流程。

```powershell
& $py -m pip install -r requirements/web.txt
```

使用 NVIDIA GPU 训练时，先在 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择与显卡和驱动匹配的 CUDA 构建。用 `& $py -m pip install` 安装匹配的 `torch` 和 `torchaudio`，再执行下列命令，跳过 CPU 测试专用的版本固定项。

```powershell
$deps = Get-Content requirements/acoustic.txt, requirements/web.txt |
  Where-Object { $_ -and $_ -notmatch '^(-|torch==|torchaudio==|#)' }
& $py -m pip install -r requirements/data.txt $deps
& $py -c "import torch, torchaudio; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

GPU 环境应显示 `True` 和显卡名称。若显示 `CPU`，检查虚拟环境中的 PyTorch 构建及显卡驱动。直接再安装 `requirements/web.txt` 会将 PyTorch 换成 CPU 构建。

### 2. 下载模型和工具

按下表选择需要的部分。仅加载完整 V3.6 包翻唱干声时，所需的公共模型已经在包内。V6.5 的主唱判别和内容提取依赖仓库下的公共文件。

| 用途 | 需要准备 |
|---|---|
| 训练 V3.6 | A 和 B |
| 训练 V6.5 咬字增强 | A、C 和 D |
| 已有 V6.5 咬字增强包，仅翻唱 | A 和 C |
| 训练录音或目标曲目带伴奏 | 另加 E |
| V6.5 使用含汉字的日语歌词 | 另加 F |

使用有权使用的录音、模型和工具。分轨和 RVC 会加载本地 Python 代码，请核对上游来源及许可。按需创建目录，下载文件时保持表中的名称。

```powershell
New-Item -ItemType Directory -Force -Path tools/checkpoints/ja, tools/vocoder, tools/stems/models/bs_roformer, model
```

**A · 通用特征模型**

| 下载 | 保存路径 |
|---|---|
| [Whisper Small 多语言版](https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt) | `tools/checkpoints/small.pt` |
| [RMVPE](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.onnx) | `tools/checkpoints/rmvpe.onnx` |

**B · V3.6 声码器**

下载 [PC-NSF-HiFiGAN](https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep)，保存为 `tools/vocoder/pcnsf2025.oudep`，保持压缩格式。

**C · V6.5 内容、音素与主唱判别**

| 下载 | 保存路径 |
|---|---|
| [ContentVec 768 第 12 层](https://huggingface.co/ozada/onnx_rvc/resolve/73aba2944d5e02d7b64b99cb9fb6efb6d0ad0eea/vec-768-layer-12.onnx) | `tools/checkpoints/vec-768-layer-12.onnx` |
| [日语 HuBERT 音素 CTC，48 类](https://huggingface.co/air-air/japanese-hubert-base-phoneme-ctc-v4-ONNX/resolve/a36617c5fbf7cfde02caa067716961c03cf4d87e/onnx/model_q4.onnx) | `tools/checkpoints/ja/model_q4.onnx` |
| [YAMNet](https://huggingface.co/mydubber-org/yamnet-onnx/resolve/fc1697c7001385c7aead5a7411cf0474a4812a5d/yamnet.onnx) | `tools/checkpoints/yamnet.onnx` |

首次使用时按顺序生成两个通用判别器。它们用合成样本在 CPU 上训练，由所有角色共享。已有对应文件时跳过。

```powershell
if (!(Test-Path tools/checkpoints/lead-v62.pt)) { & $py -m litesvc train-lead-v62 }
if (!(Test-Path tools/checkpoints/lead-v63.pt)) { & $py -m litesvc train-lead-v63 }
```

**D · V6.5 角色声学训练**

从 [RVC 固定版本](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/2.2.231006) 获取源码。已有 `tools/rvc/` 时直接核对 `infer/lib/` 和 `configs/v1/40k.json` 是否存在。

```powershell
git clone --depth 1 --branch 2.2.231006 https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git tools/rvc
```

下载下列两份通用权重，放在 `tools/rvc/` 的顶层。程序加载前校验文件摘要。

| 下载 | 保存路径 |
|---|---|
| [RVC 生成器](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/pretrained_v2/f0G40k.pth) | `tools/rvc/f0G40k.pth` |
| [RVC 判别器](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/pretrained_v2/f0D40k.pth) | `tools/rvc/f0D40k.pth` |

**E · 带伴奏歌曲分轨**

使用 [Music Source Separation Training 固定版本](https://github.com/ZFTurbo/Music-Source-Separation-Training/tree/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679) 的实现和配置，配合 BS-RoFormer 317 权重。

| 下载 | 保存路径 |
|---|---|
| [bs_roformer.py](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/models/bs_roformer/bs_roformer.py) | `tools/stems/models/bs_roformer/bs_roformer.py` |
| [attend.py](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/models/bs_roformer/attend.py) | `tools/stems/models/bs_roformer/attend.py` |
| [317 配置](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml) | `tools/stems/vocals.yaml` |
| [BS-RoFormer 317 权重](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt) | `tools/stems/model_bs_roformer_ep_317_sdr_12.9755.ckpt` |

**F · 可选的日语汉字读音**

使用 `& $py -m pip install pyopenjtalk==0.4.1`，将 [Open JTalk 词典](https://github.com/r9y9/open_jtalk/releases/tag/v1.11.1) 解压至 `tools/checkpoints/open_jtalk_dic_utf_8-1.11/`，检查其中有 `sys.dic`。也可改用日语发音假名或音素 LAB。

### 3. 启动和识别角色包

双击 [Studio.bat](Studio.bat)，或在仓库根目录运行下面的命令。默认打开 [本地工作室](http://127.0.0.1:7860/)。端口冲突时修改 `--port`。

```powershell
& $py -m litesvc webui --port 7860
```

保持终端开启。关闭网页不会停止训练，需中止时使用「停止当前任务」。如果已拿到完整角色包，解压到 `model/` 的直接子目录，点击「刷新列表」。每个角色包独占一个目录，保留其原始文件名。

| 版本 | 角色包内的文件 |
|---|---|
| V3.6 完整包 | `voice.json`、`best.pt`、`bank.pt`、`diffusion.pt`、`small.pt`、`rmvpe.onnx`、`vocoder.oudep`。多声线包另含 `styles.pt` 和 `labels.json` |
| V6.5 咬字增强 | `base.json`、`generator.ts`、`v6.pt`、`v6.json`、`v6-role.json`、`diction36.pt`、`transitions36.pt` |

V6.5 的咬字分支和索引都绑定本角色的 `v6.pt` 摘要。请整体复制角色目录。没有角色包时，直接选择「训练新角色」。已有模型可以跳至第 6 步。

### 4. 准备训练样本

每个样本根目录只放一个角色。录音支持 WAV、FLAC、OGG 和 MP3，单声道或双声道均可。优先选择无削波、少混响、没有其他人说话或合唱的素材。训练样本和准备翻唱的曲目分开放置。

| 样本类型 | 操作 |
|---|---|
| 对白 / 说话 | 直接读取录音，适用于两版 |
| 歌声 · 自动分轨 | 输入带伴奏歌曲，先按第 2 步 E 配置分轨工具 |
| 歌声 · 已有干声 | 输入分离好的人声，跳过伴奏分离 |
| 同角色混合 · 对白与歌声干声 | 仅 V6.5，先将带伴奏的录音分轨 |

WebUI 会切片、去重并划分训练集和验证集。每组至少需要 4 个有效片段，默认最多选取 160 个片段。短于 1.8 秒或有效人声不足的素材可能被过滤。

**V3.6 多声线示例**

```text
characters/歌手A/
├─ 明亮/
│  ├─ 歌曲一.wav
│  └─ 歌曲二.wav
└─ 柔和/
   ├─ 歌曲三.wav
   └─ 歌曲四.wav
```

选择 `歌手A` 作为根目录，并选择「每个子目录一种声线」。也可选择「每首歌一种声线」。分组训练至少需要两组。只有一种唱法时使用「不分组」，对白按基础音色训练。

**V6.5 可选日语歌词**

将同名歌词放在训练录音旁，例如 `song.wav` 和 `song.lrc`，勾选「读取同名歌词，强制对齐音素」。支持日语 TXT、带时间戳的 LRC 和音素 LAB。无歌词时使用音频预测。LAB 的每行可以写起始秒、结束秒和音素，例如 `0.10 0.18 k`。

- 双语 LRC 可开启自动清洗。歌词时间有偏移时开启 Whisper 校时，时间已准确时可以关闭。清洗结果保存到任务的 `cleaned/` 目录。
- 勾选「用本地 Whisper 补全缺失的日语歌词」会在训练录音旁新建缺失的同名 LRC。自动稿可能有误，建议复核。原有歌词不会被覆盖。
- 训练歌词和目标歌曲歌词分别设置。目标歌词只引导本次翻唱。

### 5. 训练、保存与续训

1. 选择版本，点击「训练新角色」，填写角色名称、样本类型及「训练样本文件夹」。首次训练先用默认参数，确认日志中的有效片段数和样本分组。
2. 按下表设置训练流程。V6.5 新角色选择「独立训练新角色」，会从通用 RVC 权重开始。咬字分支和音节索引自动生成。
3. 点击「仅训练并保存模型」。若要训练结束后立即翻唱，先按第 6 步选择歌曲和参数，再点击「一键训练并翻唱」。V3.6 多声线一键流程默认使用排序后的第一组，指定声线时可先单独训练。
4. 在「运行日志」查看进度。成功后新包保存到 `model/<任务编号>/` 并自动选中。若任务中断，请先查看 `outputs/studio/<任务编号>/run.log` 末尾的错误。

| 阶段 | 默认设置 |
|---|---|
| V3.6 声学训练 | 3000 步。可选音域扩展需要至少 16 个高有声比例训练片段，升降调分别验证，阈值 95%，每级最多尝试 3 次 |
| V3.6 浅扩散和声线 | 浅扩散 1400 步，启用分组后额外训练声线 900 步 |
| V6.5 角色声学训练 | 独立 RVC 320 步，融合预热 400 步，联合训练 320 步。默认实际批大小 2，联合训练梯度累积 2 次 |
| V6.5 咬字增强 | 训练 1600 步，按验证损失选择权重，并从训练集建立音节索引 |

**续训 V6.5** 时输入原角色名，在「训练起点」选择同名增强包。使用相同的样本、歌词、切分和预处理设置。系统校验角色、清单和检索库后复用该角色的 RVC，跳过初始 RVC 训练并在新目录保存更新后的模型。增删素材或更换角色时选择独立训练。

### 6. 选择歌曲、试听和翻唱

1. 在「使用已有模型」选择版本和角色。V3.6 可选择基础音色或独立声线。V6.5 自动启用咬字增强。
2. 在「目标歌曲」选择曲目或浏览本地文件。带伴奏的歌曲勾选「自动分离人声与伴奏」，可以先点「仅分轨」检查人声。已有人声干轨时取消勾选。
3. 使用 V6.5 时，可在「目标歌曲 · 强制音素对齐」指定歌词，或读取同名文件。存在多份同名歌词时手动选一份。无歌词可开启 Whisper 日语转写，也可关闭对齐直接转换。听到错字时先检查歌词版本、时间戳与分轨人声。
4. 先保持原调和默认检索强度，选有人声的起点点击「试听 15 秒」。启用歌词引导时先转换整曲再截取试听，等待时间较长。对比同一段的字头、尾音、角色音色和音高衔接。
5. 在「高级翻唱设置」按需微调。只比较干声时勾选「仅导出翻唱纯人声」。点击「生成完整翻唱」，在「试听与下载」切换音轨或打开任务目录。

| 参数 | 调整建议 |
|---|---|
| 整体移调 | 以半音为单位，范围 −12 到 +12。存在伴奏时同步移调，先小幅试听 |
| 音色检索强度 | 默认 1。若连续音节听起来僵硬，逐步降低并比较角色相似度。V6.5 调到 0 仍使用咬字分支的直接预测 |
| 音高修复 | 默认开启。滑音或装饰音被过度平滑时，用同一段关闭修复做对照 |
| 浅扩散、颤音、力度与声线特征 | V3.6 可调整浅扩散步数和强度，后三项在多声线模式下可调 |
| 翻唱人声、伴奏音量 | 按 dB 调整混音平衡。评估发音时先单听 `vocal.wav` |

### 7. 查看结果与管理缓存

每次任务单独保存在 `outputs/studio/<任务编号>/`。可以在「历史任务」中查看结果和套用参数。旧任务缺少兼容模型时，请重新选择当前版本和角色。

| 文件或目录 | 用途 |
|---|---|
| `vocal.wav` | 44.1 kHz、24 位的转换干声。只导出人声时不生成混音与伴奏 |
| `lead.wav`、`backing.wav` | 分轨人声与伴奏。人声可能包含叠唱，未分轨时没有伴奏文件 |
| `mix.wav`、`mix.mp3` | 完整混音或试听片段 |
| `request.json`、`run.log` | 任务参数与日志 |
| `samples.json` | 角色训练样本清单，建议保留 |
| `cover-lyrics/`、`alignment.tsv` | 使用目标歌词时的处理记录与音素位置，按实际引导方式生成 |

歌声训练和目标翻唱共用 `cache/webui/tracks/`。输入和分轨版本一致时复用双声道人声。需要释放空间时，先等待任务结束并关闭工作室，只清理该目录下需要重建的哈希命名 WAV。保留 `tools/`、`model/`、原始录音和需要复用的任务记录。

### 8. 常见问题

| 现象 | 检查方法 |
|---|---|
| 角色列表为空 | 确认版本正确，角色目录在 `model/` 的下一层，文件齐全。V6.5 还需咬字权重和音节索引。补齐后刷新列表 |
| 训练提示有效片段不足 | 检查样本类型、分轨结果和录音时长。多声线模式逐组检查，可增加素材或提高片段上限 |
| 提示权重校验不匹配 | 重新下载对应文件，确认没有下载成网页或 Git LFS 指针。角色模型请整包恢复 |
| 歌词错位或哼唱出现多余发音 | 单听分轨人声，检查同名歌词是否来自相同编曲，复核对齐记录，并与关闭目标歌词引导的结果比较 |
| 导出后找不到混音 | 检查是否只运行了分轨、训练或纯人声导出。已有干声输入需要自行提供伴奏才能得到带伴奏的歌曲 |
