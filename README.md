# LiteSVC V6 · 主旋律追踪与音素对齐

LiteSVC 是本地单角色歌声转换工具。已有模型可以直接翻唱，自己的对白或歌唱录音可以训练成独立角色。WebUI 默认使用 V6 翻唱和训练，另保留 V3.6。

### V6 工作流

工作室选择「V6 旋律与咬字」。V6 角色有独立的融合网络、角色增量和检索库。旧版角色需要重新训练才能用于 V6。保留 `model/rin/` 的公共解码器与特征依赖。无歌词推理不需要日语 CTC。

- **翻唱**。选择 V6 角色与歌曲，在「目标歌曲」设置强制音素对齐。优先使用指定歌词，默认也能读取歌曲旁的同名日语 LRC、TXT 或 LAB。多份同名文件时请指定一份。LRC 默认清洗并运行 Whisper 交叉校时，明确指定的歌词不自动换文件。TXT 和 LAB 走直接对齐。无歌词时默认由模型预测音素，也可勾选本地转写并对齐。关闭目标歌曲对齐即可直接转换。带歌词的 15 秒试听与整曲翻唱共用整曲时间轴。任务目录的 `alignment.tsv` 为实际送入模型的音素中心和引导权重，时间相对整曲。目标歌曲校时副本、逐行报告或临时转写位于 `cover-lyrics/`，不会修改目标歌曲旁的文件。训练样本与目标歌曲的设置独立，一键训练并翻唱时分别生效。
- **训练**。输入文件夹，每次一个角色。对白选「对白 / 说话」，混音歌曲选「歌声 · 自动分轨」。可勾选「读取同名歌词」让 `example.wav` 使用同目录的 `example.lrc`、`example.txt` 或 `example.lab`，每首只用一种。先对齐完整音频再切片。只有部分录音有文字时，其余录音以较低权重使用日语识别结果。训练和翻唱用的歌词彼此独立。音素条件随机丢弃，让无歌词推理也能工作。
- **中日双语 LRC**。V6 训练勾选「读取同名歌词」后默认启用清洗，可手动关闭。同一时间优先保留含假名的唱词，过滤署名、翻译和重复注音，保留空时间戳。英文先按内置小词表替换常见词，再由 Open JTalk 估读。纯汉字、混合语言、发音特殊的歌词可能误判。原文件不变，每次训练在任务目录 `cleaned/` 下按原相对路径保存 LRC、音素中心 TSV 和逐行 JSON。清洗时默认启用「Whisper 交叉验证并校正歌词时间戳」，关闭后按原时间对齐。时间窗无效或仍无法对齐的行跳过，英文行及平均音素引导权重低于 0.5 的行标为 review，建议复核。没有可用引导的切片退回弱监督。带自动稿标记的 Whisper 文件沿用原来的低权重流程。
- **交叉校时**。使用本地 Whisper small 转写完整主唱，过滤低置信度片段，按音素序列的最小编辑路径匹配原唱词，支持一句被拆分或多句被识别成一段。匹配至少 5 个音素且覆盖率达 65% 的行，再检查整曲 CTC 音素峰和识别时间能否相互印证。通过后用首个可靠音素中心向前预留 150 毫秒，并避开前句末音。按相邻已验证行插值，首尾用邻近偏移估算。不限制移动秒数，不用转写替换已有唱词。同名歌词的验证行过少且与转写的连续五音素重合率不足 22% 时，在同目录寻找候选 LRC。仅在多句 CTC 验证明显更好且候选无明显歧义时切换。JSON 的 source 指明实际采用的歌词文件，清洗副本始终沿用音频的文件名。JSON 的 timing 分为 verified（双重验证）、inferred（推算，需复核）和 original（原时间）。offset 以秒计，负数表示提前。无可靠依据时保留原时间。校正结果只写入任务目录。
- **自动生成歌词**。在 V6 训练里先勾选「读取同名歌词」，再勾选「用本地 Whisper 补全缺失的日语歌词」。处理到的样本若缺少同名歌词，将使用本地 small.pt 转写人声，按段检查日语 CTC 对齐，再在样本目录新增 UTF-8 LRC。已有歌词优先。自动稿首行 `[by:LiteSVC Whisper ja]` 让引导权重乘以 0.3，校对全篇后可删除该行以使用正常权重。没有可靠文本的录音仍按弱监督训练。含汉字的转写需要下述本地词典。
- **文本格式**。UTF-8。纯假名按发音拼写，例如助词 は 唱作 わ 时请写 わ。含日文汉字的行调用本地 Open JTalk。读音特殊的专名宜改写为发音假名或 LAB，例如 `a g a r i`。无时间戳的 LAB 直接填写音素，符号表见 `tools/checkpoints/ja/vocab.json`。LRC 用 `[00:12.30]あがり` 标出行首，下一行或空时间戳作为结束。不要把部分歌词作为整曲 TXT 强行对齐。明显不匹配时程序报错，仍需查看低权重音素。没有配置其他语言词表，外语歌词不适合这一监督路径。
- **手工校正边界**。LAB 也支持逐行填写起始秒、结束秒和单个音素，如 `0.10 0.34 i`、`0.34 0.42 m`、`0.42 0.70 a` 分三行。时间相对输入录音，按 10 ms 取整，不能重叠，每段至少两帧。这种格式跳过自动定位，将已标时间窗的引导权重设为 1，空白区域由模型自行预测。请勿混用两种 LAB 格式。
- **汉字依赖**。可选安装 `pyopenjtalk==0.4.1`，将 [Open JTalk 1.11 词典](https://github.com/r9y9/open_jtalk/releases/tag/v1.11.1) 解压到 `tools/checkpoints/open_jtalk_dic_utf_8-1.11/` 或使用该包已安装的本地词典。推理期间不会自动下载。

**命令行**。训练清单为 JSON 数组，每项至少有相对路径 `name` 和 `split`（train 或 val）。每段 1–10 秒。可给单条记录加 `text` 或 `phones`，例如 `{"name":"a.wav","split":"train","text":"いま"}`。训练集至少两条，验证集至少一条，同一原始录音不要跨集合。以下命令使用已分离的单声道主唱。省略最后两个选项即可无歌词翻唱。

```sh
python -m litesvc train-v6 samples.json recordings model/rin outputs/rin-v6 --steps 320
python -m litesvc convert-v6 lead.wav model/rin vocal.wav --checkpoint outputs/rin-v6/v6.pt --lyrics song.lrc --alignment alignment.tsv
```

训练时可用 `--phone-weight`、`--ctc-weight`、`--adv-weight`、`--pitch-weight` 和 `--energy-weight` 分别调节音素分类、生成音素序列、音素对抗、音高动态和能量包络损失。用 `--init` 对同一角色补充文字后微调。程序校验角色、底模摘要与有序训练检索库，重新训练读音识别器并重置优化器。使用新输出目录。要在工作室使用命令行训练结果，可将选中的 `v6.pt` 放入对应角色目录，先备份已有同名文件。工作室自行训练的结果发布到独立角色目录。

**结构和训练目标**

1. RMVPE 前五个局部峰与频谱前五个谐波候选合并。60 ms 频谱窗计算六阶谐波支持，Viterbi 在有声段选择连续路径。仅对持续且频谱证据充足的声部竞争区替换原轨迹。其他位置保留原有亚频格音高，并沿用 长音控制。候选并不保证一定属于主唱。
2. Whisper 与 ContentVec 经双向 GRU 建模上下文，预测音素类别和边界。置信度控制音素嵌入和边界引导。独立时序卷积分支编码音高、速度、加速度、有声状态、可靠度、相对能量和能量变化，用仿射调制注入解码前的内容表示。NSF 保留预训练主体，联合更新角色嵌入和条件层。
3. 随机裁剪 0.64、1.28、2.56、5.12 秒，短录音回退到可用长度。保留 Mel、Mel 差分与多尺度 STFT。增加波形周期性偏移及一、二阶变化损失、能量包络损失。可微周期性损失只检查 100–1100 Hz 参考音高附近的偏移，不能替代独立的 F0 评测。
4. 训练时用真实录音的 Mel 训练轻量 CTC 读音网络，随后冻结参数，将生成音频的 CTC 损失回传给生成器。音素条件判别器区分真实匹配、真实错配、生成匹配三类样本。判别分数不参与选模。两项分别可将权重设为零关闭。无文本时使用自动音素，识别错误可能传到模型。
5. `v6.json` 每行依次记录步数、验证总损失、Mel、Mel 差分、STFT、边界、辅助重建、音素分类、音高、能量、CTC。验证不输入歌词提示，取各条中央最多 2.56 秒。验证集不参与检索库构建、识别器或判别器训练。不同版本、标注和损失权重下不能直接比较总损失。

设计参考包括 [CTC 强制对齐](https://docs.pytorch.org/audio/stable/tutorials/forced_alignment_tutorial.html)、[MELODIA 的连续候选轨迹](https://essentia.upf.edu/reference/std_PredominantPitchMelodia.html)、[Poly-SVC 的残留和声研究](https://arxiv.org/abs/2605.12310)、[SVCC 边界感知编码](https://arxiv.org/abs/2604.05526)、[VibE-SVC2 的音高与能量解耦](https://arxiv.org/abs/2606.17126)、[歌词与音高联合对齐](https://arxiv.org/abs/2202.01646)及[音素条件主唱分离](https://arxiv.org/abs/2609.06488)。本项目使用自建追踪和监督分支，不包含上述论文的完整模型。

### V6 角色训练与翻唱

在工作室选择「V6 旋律与咬字」和「训练新角色」，填写名称、样本类型与目录。至少需要 4 段不同的有效录音片段，默认最多选 160 段。工作室自动划分训练集和验证集。选择「仅训练并保存模型」，或选好目标歌曲后点击「一键训练并翻唱」。任务结束后自动选中新角色，支持 15 秒试听、检索强度、移调、八度修复、分轨与混音。V6 不使用浅扩散和声线分组。

默认预热 400 步，联合训练 320 步，联合批大小为 2，每 80 步及结束时验证。融合网络与角色的初始学习率分别为 0.00035 和 0.00012，联合音素边界和 Mel 差分权重分别为 0.2 和 0.8，随机种子为 51。验证曲线见任务目录的 `v6.json`。复用历史任务后切换至「训练新角色」可继续调整参数。

新角色的权重、检索库及描述文件单独保存在 `model/<任务编号>/`。请保留完整的 `model/rin/` 和 ContentVec，新角色依赖这套共享底模。训练还需要日语 CTC，其他语种的音素边界效果需自行试听。历史音轨仍可播放。复用旧任务时请确认已选择可用的 V6 角色。

准备完整的角色目录及匹配的 `consonants.ts`。当前实现校验本地 Rin 解码器摘要，仅适用于这套底模。将 Whisper small、ContentVec 768 第 12 层、RMVPE 和日语音素 CTC 放在 `tools/checkpoints` 下，文件名见 `litesvc/acoustic/v6_data.py`。

## V3.6 模型架构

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
| V6 旋律与咬字 | 双编码器、主旋律追踪和可选音素对齐 | 翻唱和角色训练 |
| V3.6 多声线 | 在同一角色底模上增加声线原型、四头余弦注意力和分组检索 | 同一歌手有多种唱法，需要切换音色和演唱细节 |

每个角色单独训练。V3.6 用同组不同片段做监督对比学习，按组平衡采样。借鉴 [VibE-SVC2](https://arxiv.org/abs/2606.17126) 的独立控制思路，分别处理基频和线性能量的慢速轮廓与快速变化。声线模块在声学解码前调整颤音、力度和检索特征，在浅扩散后补偿频谱。没有分组时，V3.6 使用基础音色。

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
   ├─ tools/checkpoints/        公共训练基础模型
   ├─ model/                    WebUI 唯一角色库，每个角色或训练版本一个子目录
   ├─ cache/
   │  └─ webui/tracks/          歌声训练和目标翻唱共享的人声缓存
   ├─ tools/stems/              分轨模型、代码和配置
   ├─ tools/vocoder/pcnsf2025.oudep  训练和角色打包使用的声码器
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
| [Whisper Small 多语言版](https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt) | `tools/checkpoints/small.pt` |
| [RMVPE ONNX](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx) | `tools/checkpoints/rmvpe.onnx` |
| [PC-NSF-HiFiGAN 2025.02](https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep) | `tools/vocoder/pcnsf2025.oudep` |

**B · 直接使用公开角色**

从 [V3.5 Release](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/tag/v3.5) 下载 [Lan](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/download/v3.5/LiteSVC-Lan-v3.5.zip) 或 [Sakura](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/download/v3.5/LiteSVC-Sakura-v3.5.zip) 及 [SHA256SUMS.txt](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/download/v3.5/SHA256SUMS.txt)。将 ZIP 和校验文件放在仓库根目录，按下例核对并安装。安装另一个角色时改动第一行即可。

```powershell
$role = "Lan"
$zip = "LiteSVC-$role-v3.5.zip"
$expected = (Get-Content SHA256SUMS.txt | Where-Object { $_.EndsWith("  $zip") }) -split '\s+'
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected[0]) { throw "SHA256 mismatch" }
Expand-Archive -LiteralPath $zip -DestinationPath model
Copy-Item tools/checkpoints/small.pt, tools/checkpoints/rmvpe.onnx -Destination "model/$role/"
Copy-Item tools/vocoder/pcnsf2025.oudep "model/$role/vocoder.oudep"
```

角色目录应有 `best.pt`、`diffusion.pt`、`voice.json` 和刚复制的三个文件。精简包只支持基础音色推理，WebUI 会关闭检索。公开仓库提供 V3.6 训练和推理代码，不含私人歌手权重、训练录音、检索库或续训数据。要使用多声线，请按第 5 节自行训练。

**C · 带伴奏歌曲的分轨文件**

从 [Music Source Separation Training 固定版本](https://github.com/ZFTurbo/Music-Source-Separation-Training/tree/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679) 获取下列实现和配置，另行下载 UVR 检查点。分轨会加载 Python 代码，请使用表中的固定版本。只使用对白和干声时可跳过此项。

| 下载 | 保存位置 |
|---|---|
| [bs_roformer.py](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/models/bs_roformer/bs_roformer.py) | `tools/stems/models/bs_roformer/bs_roformer.py` |
| [attend.py](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/models/bs_roformer/attend.py) | `tools/stems/models/bs_roformer/attend.py` |
| [317 配置](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml) | `tools/stems/vocals.yaml` |
| [BS-RoFormer 317 权重](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt) | `tools/stems/model_bs_roformer_ep_317_sdr_12.9755.ckpt` |

升级旧工作区前先停止任务，将原 `checkpoints/`、`cache/stems/` 和 `cache/pcnsf2025.oudep` 分别迁至 `tools/checkpoints/`、`tools/stems/` 和 `tools/vocoder/pcnsf2025.oudep`。保留 `model/` 和共享分轨缓存。

使用其他角色的 V6 权重时，同时传入角色描述文件中的名称，例如 `--checkpoint model/setsuna-v6/v6.pt --voice Setsuna`。每次选择新的输出路径以避免覆盖。

### 3. 一键启动

双击 [Studio.bat](Studio.bat)。启动器优先使用仓库中的 `.venv`，缺失时使用系统 Python。浏览器会打开 [本地工作室](http://127.0.0.1:7860/)。命令行也可以运行下面的命令，端口冲突时替换端口号。

```powershell
.\.venv\Scripts\python.exe -m litesvc webui --port 7860
```

服务只监听本机。保持终端开启，关闭网页后任务仍会继续。结束服务前请等待任务完成。配置好新角色后点「刷新列表」。

### 4. 用已有模型翻唱

1. 在「使用已有模型」选择版本、角色和声线。精简包没有独立声线。在 V3.6 的声线列表选择「基础音色」。
2. 从列表或「浏览」选择目标歌曲，支持 WAV、FLAC、OGG 和 MP3。带伴奏时开启「自动分离人声与伴奏」，可先点「仅分轨」检查主唱。输入干声时关闭分轨，输出也不会自动添加伴奏。
3. 首次建议保持原调。整体移调以半音为单位，同步改变人声和伴奏。调整人声、伴奏增益时使用 dB。完整模型可以调检索强度，V3.6 声线还可以单独调颤音、力度和声线特征。
4. 选择有人声的起点，点「试听 15 秒」。检查咬字和长音，按需调整八度修复，V3.6 还可调整浅扩散步数和强度。试听独立分轨，边界可能与整曲略有差异。
5. 点「生成完整翻唱」，等待「已完成」。在「试听与下载」切换音轨或打开目录。可从历史任务套用参数再次生成。

### 5. V3.6 从样本训练到完整翻唱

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
3. 在「样本与训练设置」查看片段上限和各阶段步数。默认最多选 160 段，每段最长 7 秒，过滤短于 1.8 秒或有效人声不足的片段。音域扩展要求至少 16 个有声比例超过 55% 的训练片段，每级最多尝试 3 次，通过阈值为 95%。条件不足或首级未通过时使用原调底模。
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

请保留 `tools/stems/`、`tools/vocoder/pcnsf2025.oudep` 和其他运行依赖。清理分轨缓存不会删除 `model/` 中的角色或 `outputs/studio/` 中的成品。缓存含本地人声，请勿上传。
