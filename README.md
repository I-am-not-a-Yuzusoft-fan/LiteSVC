# LiteSVC

[项目规格 #1](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/issues/1) · 用日语对白训练轻量级歌声转换模型。支持对白处理、单角色训练和外部日语干声转换。Lan 与 Sakura 各自训练、各自推理。

## V3.5 推理快速开始

在 [v3.5 Release](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/releases/tag/v3.5) 选择一个角色的 ZIP 和 `SHA256SUMS.txt`。核对摘要后解压到 `checkpoints/`，保留 ZIP 内的角色目录。每包只有声学权重 `best.pt`、浅扩散权重 `diffusion.pt` 和描述文件 `voice.json`。完整续训包、原始录音、特征和检索库留在本地。

用 Python 3.11 在仓库根目录安装 `python -m pip install -r requirements/acoustic.txt`（CPU 版）。另行取得以下三项，直接放到所选角色目录，与 `voice.json` 同级。文件内容会按摘要校验。

| 本地文件名 | 上游文件 |
|---|---|
| `small.pt` | [多语言 Whisper Small](https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt) |
| `rmvpe.onnx` | [RMVPE ONNX](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/rmvpe.onnx) |
| `vocoder.oudep` | [PC-NSF-HiFiGAN 2025.02](https://github.com/openvpi/vocoders/releases/tag/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02) 的原始 .oudep 包，改名后保持压缩状态。使用前请阅读上游许可。 |

准备一段自己有权使用的 10～30 秒独唱干声 `lead.wav`。以下命令任选其一，每次使用新的输出目录。

```sh
python -m litesvc convert lead.wav outputs/lan35 --bundle checkpoints/Lan --target-only --repair-octaves --diffusion checkpoints/Lan/diffusion.pt
python -m litesvc convert lead.wav outputs/sakura35 --bundle checkpoints/Sakura --target-only --repair-octaves --diffusion checkpoints/Sakura/diffusion.pt
```

试听 `converted.wav`，对照 `source.wav` 和 `conversion.json`。公开包使用 `nsf-weights-v1`，检索强度固定为 0，参考音字段为 null。清单里的 bank.pt 摘要用于核对扩散权重的训练来源，推理无需该文件。不要交换两个角色的文件。若要比较关闭扩散的效果，删去 `--diffusion` 及其路径并更换输出目录。下文的完整模型训练、参考音对照和歌曲实验依赖本地数据。

RTX 3050 Laptop 上，两套公开包分别转换同一段 20 秒独唱，均得到 882,000 帧、44.1 kHz 单声道干声。Lan 耗时 12.67 秒，Sakura 耗时 10.77 秒，PyTorch 峰值分配约 495 MiB。公开包省去了角色检索和单曲后处理，听感可能与本地实验不同。

## PR 集成

从最新 main 创建 issue-编号-主题 分支，每个 PR 关联一项任务。提交前检查暂存区，禁止提交游戏原音、歌曲、特征缓存和私人权重。CI 只能事后发现部分文件类型。使用可分发的合成样本。

每个 PR 运行公共检查和受影响模块，main 推送及手动运行执行全矩阵。检查通过且人工核对验收记录后，在可信的本地 checkout 执行 `python ci/merge.py PR编号`。需要已登录的 gh 和 squash 权限。脚本检查当前 PR、基线、GitHub Actions 运行与 CI gate，按提交 SHA 合并。若 main 已前进，更新分支重跑。请勿绕过仓库检查直接推送 main。

| 模块 | Issue | 覆盖范围 |
|---|---|---|
| data | #2 | 数据审计与划分 |
| acoustic | #3 #4 #5 #6 | 重建、特征、训练、干声转换 |
| evaluation | #7 #12 #13 | 音质、消融和跨语言 |
| audio | #8 #9 #10 | 分轨、混音、移调 |
| web | #11 | 本地试听与导出 |
| docs | #14 | 复现和课程交付 |

模块代码放在 litesvc/模块名，测试放在 tests/模块名，每套依赖写在 requirements/模块名.txt（显式包含所需上游依赖）。改动 data 会触发 acoustic，acoustic 触发 evaluation 和 audio，audio 触发 web。公共配置或未知路径全跑。新增模块代码须附可发现的 unittest 测试。未实现模块仅检查布局，docs 检查说明。路由与检查逻辑由公共测试覆盖。

## 本地验证

Python 3.11，在仓库根目录运行。声学测试使用 CPU，已有兼容 PyTorch 时无需重装。原型训练探针仅限本地 CUDA。

```sh
python -m pip install ruff==0.11.12
python -m pip install -r requirements/acoustic.txt
ruff check .
ruff format --check .
python -m unittest discover -s ci -v
python ci/check.py policy
python ci/check.py data
python ci/check.py acoustic
```

真实音频和 GPU 实验留在本机。按 #1 从统一命令行流程验收，保留数据划分、设备、耗时、峰值显存、盲听与旋律指标。CI 成功不代表训练音质达标。

## 本地对白处理

在仓库根目录运行。只做审计时安装 requirements/data.txt 即可。重建使用 [Vocos 24 kHz](https://huggingface.co/charactr/vocos-mel-24khz) 的 pytorch_model.bin，放在 checkpoints 下。程序校验权重 SHA-256。

```sh
python -m litesvc audit ../characters/lan outputs/lan
python -m litesvc review outputs/lan
python -m litesvc reconstruct ../characters/lan/aid_000001.ogg outputs/lan-001.wav --weights checkpoints/pytorch_model.bin
```

有声片段总时长不足 1 秒或有效时长不足 0.5 秒时统一标为 `short`。只有解码后所有声道采样值全为零才标为 `silent`。两类均可复听。

每次审计请使用独立输出目录。audit.json 按相对路径记录指标，source.json 记录本机原件目录。review 将可解码的异常原件复制到 listen/原因/，损坏文件见 audit.json。复核时在 review 命令末尾追加 `--keep 相对路径`、`--exclude 相对路径` 或 `--slice 相对路径`。每次重跑需提供全部决定，未处理异常留在 review。切片以原始采样点区间 [start, end) 写入 manifest.json，保留原件。停顿至少 200 ms，片段至少 1 秒。首层子目录视为章节，平铺文件使用解码摘要分组。按组近似 8/1/1 分配，有效时长按 20 ms 帧统计。

重建在 CPU 上运行，输出同名 JSON 记录 Mel 参数、耗时和进程 CPU 时间。设置环境变量 LITESVC_WEIGHTS 指向本地权重即可在 acoustic 检查中执行真实重建测试。

## 离线生成训练样本（#4）

安装 requirements/acoustic.txt。将多语言 [Whisper Small](https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt) 和 [RMVPE ONNX](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/rmvpe.onnx) 分别保存为 checkpoints/small.pt、checkpoints/rmvpe.onnx。首次计算会核对 SHA-256。CPU 环境也可用，已有匹配的 CUDA 版 torch 和 torchaudio 时可保留。模型不会自动下载。

固定 review 生成的 manifest.json 和同目录 source.json。可以复制清单并只保留选定的 items，保留原有 split 和采样点区间。review 项不参与提取。

```sh
python -m litesvc features outputs/lan/manifest.json outputs/features --models checkpoints
```

- 默认依次运行 Mel 与 RMS、RMVPE、冻结的 Whisper Small。可用 `--until mel` 或 `--until pitch` 提前停止。RMVPE 在 CPU 执行，Whisper 有 CUDA 时使用 GPU。两者均读 16 kHz 单声道。
- report.json 的 items 记录来源、时长、帧数、错误和缓存原因。按 sample 读取 NPZ，第一维均为有效帧。time 单位为秒，从切片起点每 256/24000 秒取一帧，排除填充。mel 为 100 维 Vocos 对数幅度 Mel，rms 为线性能量幅值，f0 单位为 Hz，无声帧为 0，voiced 为布尔值。音高取最近帧，768 维 content 按时间线性插值。
- stats 仅使用 train 的有效帧，按维度记录 Mel 和 RMS 的均值、总体标准差及计数。log_f0 仅统计有声帧的自然对数，无有声帧时省略。stages 记录分阶段耗时、设备和 PyTorch 峰值显存字节数。
- 使用同一输出目录重跑。命中缓存时无需加载模型。切片音频改变会重算该样本，调整 `--threshold`（默认 0.03）只更新音高和有声标记。切换清单后以当前报告为准，目录可能保留旧样本。
- 运行声学测试时设置环境变量 LITESVC_MODELS 指向上述权重目录以启用真实模型测试。CI 默认仅执行无需权重的用例。

## 训练和验证集复听（#5）

### 落地基线与对照

后续干声转换、网页和演示默认沿用最终复听的 **4 号**。四版都使用同一对 XL 和 Wide 检查点，等权平均预测 Mel。下表按最终试听页按键编号，后文的历史编号仅在各自实验中有效。

| 按键 | 用途 | 修复器 | Vocos | 额外参数 |
|---|---|---|---|---|
| 1 | 联合微调对照（原 6 号） | joint | 微调 | 无 |
| 2 | 细节增强对照（原 8 号） | joint | 微调 | `--detail` |
| 3 | 关闭源谐波的对照 | transient | 原版 | `--intermediate outputs/intermediate` |
| **4** | **原调落地基线** | transient | 原版 | `--intermediate outputs/intermediate --excitation` |

复现 1、2 号使用下文联合微调的 compare 命令。3、4 号使用「原调重建的起音与谐波实验」命令。每版指定独立输出目录。比较 3 与 4 可单独检验源谐波处理。移调时先关闭该处理，避免带回原音高。跨说话人音色和歌声仍需独立验证。

本机存档 `outputs/selected-v4/manifest.json` 记录 4 号的重放命令与摘要，`controls/manifest.json` 记录 1～3 号及其附加权重，`matched/index.html` 提供逐句响度匹配试听。原始音频、模型、缓存与试听页仅保存在本机。

### 首轮训练

先从已复听、无异常的 train 中选取 5～10 分钟，另取固定的 val，沿用原清单的采样点区间和分组。将子清单放在 source.json 旁，单独提取特征以确保统计量来自本次训练子集。首轮使用种子 42 和 Python 3.11 的 random.Random(42).shuffle 对原 items 排序，按顺序累积 train 到有效声音至少 300 秒，另取前 8 条 val。

```sh
python -m litesvc features outputs/lan/train5.json outputs/features5
python -m litesvc train outputs/features5/report.json outputs/run5 --epochs 60 --seed 42 --device cuda
python -m litesvc compare outputs/features5/report.json outputs/run5/best.pt outputs/run5/listen --source ../characters/lan --weights checkpoints/pytorch_model.bin --device cuda
```

train 和 compare 也支持 `--device cpu`。每次实验使用独立目录。训练只读取缓存，采用 128 维内容瓶颈、256 通道和 6 层残差膨胀卷积，输出 100 维归一化 Mel。AdamW 学习率 0.0003，每批 4 条，梯度范数上限 1。每轮按有效帧数加权统计 L1，验证集损失最低时更新 best.pt。training.json 记录曲线、参数量和资源占用。

compare 使用同一特征报告、原件根目录和可信的本机检查点，重载模型后依次导出 original、real 和 predicted 三种 24 kHz WAV。comparison.json 对应原件和采样点区间，记录所选轮次、耗时及 PyTorch 峰值显存。声学阶段计时包含重载和读取样本，总时间还包含声码器和写盘。复听时先对比原声与真实 Mel 重建，再用预测结果判断声学模型带来的差异。

### 可选的谐波预测

训练时追加 `--harmonic 0.6`，并指定新的输出目录。仅写 `--harmonic` 时强度为 0.6，可选范围为 0 到 1。省略该参数沿用原版。对有声帧，将基频整数倍附近的能量投影到 Mel 频带，去掉局部频谱均值后作为固定预测分量，声学网络学习剩余部分。compare 从检查点读取强度，旧检查点按 0 处理。建议同时复听持续元音、气声和尾音，过强的谐波可能引入额外嗡鸣。

### 大容量声学模型

在同一份特征上训练大模型，保留上一个实验目录。默认使用 CUDA，CPU 需另加 `--device cpu`。

```sh
python -m litesvc train outputs/features5/report.json outputs/wide5 --epochs 80 --seed 42 --wide --harmonic 0.6
python -m litesvc compare outputs/features5/report.json outputs/wide5/best.pt outputs/wide5/listen --source ../characters/lan --weights checkpoints/pytorch_model.bin
```

`--wide` 使用 192 维内容瓶颈、384 隐藏通道和 10 层残差膨胀卷积。按帧分开建模对数能量和频谱形状。启用谐波时，每个频带的增益由网络随时间调整。训练目标在有效帧 L1 上加相邻时间帧和相邻频带的一阶差分误差，各自权重为 0.25。学习率按余弦从 0.0003 降至 0.00002。曲线和选优仍使用有效帧 L1，便于和小模型比较。compare 自动读取检查点中的模型类型，未标记的旧检查点使用原版。

在 compare 命令末尾添加 `--detail` 可生成另一组预测音频。建议改用独立目录 outputs/wide5-detail/listen，保留未经增强的版本。增强在解码前适度提升谐波和局部时频对比度，保持每帧 Mel 幅度之和，并将预测 WAV 的峰值限制在 0.97 以内。增强可能加重齿音或尾音，复听时应同时比较两版。

### XL 声学模型

使用与大模型相同的 111 条训练对白及 8 条独立验证对白。保留原有输出目录，以下命令另存 XL 检查点和两种解码结果。

```sh
python -m litesvc train outputs/features5/report.json outputs/xl5 --xl --batch-size 12 --epochs 100 --seed 42 --harmonic 0.6
python -m litesvc compare outputs/features5/report.json outputs/xl5/best.pt outputs/xl5/listen --source ../characters/lan --weights checkpoints/pytorch_model.bin
python -m litesvc compare outputs/features5/report.json outputs/xl5/best.pt outputs/xl-gate/listen --source ../characters/lan --weights checkpoints/pytorch_model.bin --detail
```

`--xl` 启用 256 维内容瓶颈、512 隐藏通道和 12 层残差卷积，膨胀率按 1、2、4、8、16、32 循环两次。启用谐波预测时，网络在残差块之前也接收逐频带的谐波信息。训练时使用 0.14 的 dropout。重载时自动识别网络类型。

`--batch-size` 默认是 4，最后一个不足整批的批次仍参与计算。显存占用会随批内最长片段变化。训练报告的 peak_cuda_bytes 为 PyTorch 张量分配峰值，peak_reserved_bytes 为缓存分配器保留峰值，两者不能相加。显存不足时先降低批次大小。

对同一训练子集和谐波强度训练出的两份模型，可在 compare 加 `--ensemble` 指定第二个检查点。两个网络使用同一份输入，对预测的归一化 Mel 等权平均，再执行可选的细节增强和一次声码器解码。归一化统计或谐波强度不匹配时命令会拒绝组合。

```sh
python -m litesvc compare outputs/features5/report.json outputs/xl5/best.pt outputs/xl-mix-gate/listen --ensemble outputs/wide5/best.pt --source ../characters/lan --weights checkpoints/pytorch_model.bin --detail
```

以 XL 为主模型时，--detail 只对有声帧应用增强。根据相邻 11 帧内的有声占比调整强度，在起声和尾音处逐渐减弱。单模型和双模型均使用同一规则。

### 五折预测与声码器感知修复

固定 features5 的训练清单。crossfit 按原件划分 5 折，每次仅用另外 4 折计算归一化统计和训练 Wide 网络。使用固定轮数，留出的训练片段只用于生成预测。val 和 test 不进入修复训练。请使用独立输出目录，改变输入或特征配置时重新生成全部折。

```sh
python -m litesvc crossfit outputs/features5/report.json outputs/oof5 --epochs 36
python -m litesvc adapt outputs/features5/report.json outputs/oof5 outputs/adapter5 --source ../characters/lan --weights checkpoints/pytorch_model.bin --steps 1000
python -m litesvc compare outputs/features5/report.json outputs/xl5/best.pt outputs/adapt5/listen --source ../characters/lan --weights checkpoints/pytorch_model.bin --ensemble outputs/wide5/best.pt --adapter outputs/adapter5/adapter.pt
```

adapt 训练一个二维残差网络，输入为预测 Mel、时频局部对比、谐波先验和有声标记。随机片段中约 15% 采用真实 Mel 作输入以约束过度修复。Vocos 参数冻结，梯度通过其主干和波形输出层回传。损失由 Mel L1、512/1024/2048 点多分辨率 STFT 对数幅度与谱收敛误差、修正量惩罚组成。训练时裁掉片段边缘，不逐点比较相位。compare 可在修复后叠加 --detail，建议另存并与单独修复及原有输出盲听。仅加载可信本地权重。

### Vocos 局部微调

复用以上五折预测及其对应原声。以下命令只更新 Vocos 输入卷积和前两个 ConvNeXt 块，保留原始权重。输出 vocos.pt 只包含这三部分的参数，需要和原始 --weights 一同加载。

```sh
python -m litesvc adapt outputs/features5/report.json outputs/oof5 outputs/period5 --source ../characters/lan --weights checkpoints/pytorch_model.bin --tune-vocos --periodicity --steps 1200
python -m litesvc compare outputs/features5/report.json outputs/xl5/best.pt outputs/vp-final-2/listen --ensemble outputs/wide5/best.pt --adapter outputs/adapter5/adapter.pt --source ../characters/lan --weights checkpoints/pytorch_model.bin --vocos-tuning outputs/period5/vocos.pt
```

每批随机选取训练片段，约 30% 使用真实 Mel，其余使用五折预测。原始 Vocos 在真实 Mel 上的隐藏特征提供约束。基础版本使用多分辨率频谱损失和隐藏特征损失。额外开启 --periodicity 会约束 1024 点窗内的归一化自相关及其相邻帧变化，同时加大真实 Mel 特征约束。比较两组实验时请分开保存。compare 对 real 和 predicted 使用同一版声码器。省略 --vocos-tuning 即可恢复原版。

复现之前的三种输入时保持 --ensemble 不变。1 号仅用 --detail，2 号仅用 --adapter，3 号同时用两者。训练阶段声码器看到的是未经这些后处理的五折预测。

### 补充实验：连续周期性、残差流、联合微调与对抗训练

使用相同的交叉预测和原有 111 条训练对白。三组训练分别保存到独立目录。

```sh
python -m litesvc refine outputs/features5/report.json outputs/oof5 outputs/ref-flow --mode flow --source ../characters/lan --steps 2500
python -m litesvc refine outputs/features5/report.json outputs/oof5 outputs/ref-joint --mode joint --source ../characters/lan --adapter outputs/adapter5/adapter.pt --weights checkpoints/pytorch_model.bin --steps 1200
python -m litesvc refine outputs/features5/report.json outputs/oof5 outputs/ref-gan --mode gan --source ../characters/lan --adapter outputs/adapter5/adapter.pt --weights checkpoints/pytorch_model.bin --steps 1200
python -m litesvc compare outputs/features5/report.json outputs/xl5/best.pt outputs/new-joint/listen --ensemble outputs/wide5/best.pt --weights checkpoints/pytorch_model.bin --source ../characters/lan --refiner outputs/ref-joint
```

- 保留 1、2、3 号双模型输入的旧对照。4 号在 2 号的 compare 命令中追加 --continuous。它使用源音频短时自相关峰值控制谐波先验，每帧一个连续数值。该特征在转换新声音时也需要从输入提取。
- 5 号将 --refiner 改为 outputs/ref-flow。条件流模型从高斯噪声学习真实 Mel 与交叉预测之差，推理使用 12 步欧拉法，--flow-noise 控制初始噪声标准差，默认 0.35。0 是确定性对照。比较不同设置时同步更换输出目录。
- 6 号 joint 同时微调 Mel 修复网络和 Vocos 输入卷积及前两个块，加入幅度加权的相邻帧相位增量损失。声学预测器保持冻结。
- 7 号使用 outputs/ref-gan。训练 Mel 修复网络和局部时频判别器，Vocos 保持冻结。joint 和 gan 都用连续周期性、波形多分辨率频谱和自相关监督。不同模式一次改变多个因素，指标只比较整体方案。

### 原调重建的起音与谐波实验

```sh
python -m litesvc intermediate outputs/features5/report.json outputs/intermediate --source ../characters/lan
python -m litesvc refine outputs/features5/report.json outputs/oof5 outputs/ref-transient --source ../characters/lan --mode transient --intermediate outputs/intermediate --steps 2500 --batch-size 8
python -m litesvc compare outputs/features5/report.json outputs/xl5/best.pt outputs/excitation/listen --ensemble outputs/wide5/best.pt --source ../characters/lan --weights checkpoints/pytorch_model.bin --refiner outputs/ref-transient --intermediate outputs/intermediate --excitation
```

intermediate 缓存 Whisper Small 第 3、6、9 层，按音频摘要核对。transient 只用训练集的折外预测学习 Mel 残差。输入还包括每 128 个采样点提取的 12 个频带的相对能量和变化量，低频分支额外输入谐波先验。推理使用原版 Vocos。移除 --excitation 并另选输出目录，可以单独评估修复网络。

--excitation 从源波形提取去除平滑频谱包络后的谐波细节，按浊音掩码调整预测 Mel。只用于保留输入音高的重建，不能直接用于移调。输入可能携带原说话人的音色，同人重建结果不能代表跨说话人转换质量。

## 外部干声转换（#6）

从仓库根目录执行。输入一段单独的人声，建议使用日语对白或 10～30 秒清唱。带伴奏的歌曲需要先分轨。每次指定一个新目录，已有目录会被拒绝。

```sh
python -m litesvc convert voice.wav outputs/voice6
python -m litesvc convert singing.wav outputs/song6 --bundle outputs/selected-v4
```

默认模型目录为本机的 `outputs/selected-v4`。需要 4 号的 xl.pt、wide.pt、refiner/training.json、refiner/transient.pt、small.pt、rmvpe.onnx、vocos.bin 和 listen/01-original.wav。文件按摘要校验，权重和音频不随仓库分发。使用 CUDA（不可用时使用 CPU），按输入基频合成，移调固定为 0。源谐波回填可能保留原唱特征。参考音只用于复听，不参与预测。程序会拒绝与参考音采样率和单声道波形完全相同的输入，其他输入的说话人身份需自行核实。

输出包括原文件副本 `source.*`、Lan 留出对白 `reference.wav`、24 kHz 单声道 `converted.wav` 和配置与分阶段资源记录 `conversion.json`。临时特征随运行结束清理。设置环境变量 `LITESVC_BUNDLE` 为该模型目录即可运行带真实权重的命令行测试。

在 RTX 3050 Laptop 上用同一默认 Lan 入口复验。另一角色的固定日语对白为 2.515 秒，转换耗时 6.63 秒。《輪廻》分离主唱第 60～80 秒转换耗时 6.28 秒。两次均为零移调，输入输出等长，分别得到 60,358 和 480,000 帧，PyTorch 内容编码峰值约 394 MiB。已逐字节核对源音副本和独立 Lan 参考。静音、损坏文件、检查点不匹配和误用参考音均有错误提示。音色相似度、歌词清晰度和原唱残留仍需盲听评估。

### 歌声原调优化实验

三个选项可独立启用，省略时保留 4 号基线。对已经分轨的立体声人声可尝试以下命令。

```sh
python -m litesvc convert vocals.wav outputs/song6-trial --focus-lead --repair-octaves --selective-harmonics
```

- `--focus-lead` 按左右声道的频谱差异削弱偏离中央的人声，同时导出 `lead.wav`。只适用于主唱居中的立体声人声。中央和声可能仍会保留，偏侧的主唱也可能被削弱。单声道输入请省略本项。
- `--repair-octaves` 在前后音高接近的有声段内，检查持续 1～6 帧（约 11～64 毫秒）的倍频或半频偏移。只对命中的帧倍增或减半基频。极短的真实装饰音也可能受影响。可在 `pitch.json` 对照原始与实际使用的基频（Hz，0 表示无声），报告的 `octave_frames` 为修改帧数。
- `--selective-harmonics` 按基频倍数筛选回填频带。谐波能量占比低或基音弱时降低回填量。`conversion.json` 中的 `harmonic_strength` 是逐帧系数，尚未乘频带权重，每帧间隔 256/24000 秒。回填减弱也可能损失清晰度。

这些开关只影响推理，不更换训练权重。对比时保留相同输入并分别指定新目录，先比较干声，再听混音。基频误差与漏声率无法判断音色、金属感或自然颤音是否保留。

### 独立角色模型包

默认使用 Lan 的 4 号模型。切换角色时通过 `--bundle` 指向可信的本地模型目录。每个角色分别训练 XL、Wide 和瞬态修复网络，两个声学检查点要共用本角色的特征统计和谐波强度。下面是本机 Sakura 实验的示例。

```sh
python -m litesvc convert voice.wav outputs/sakura-trial --bundle outputs/sakura/bundle
```

在模型包根目录放置 `voice.json`，包含非空字符串 `voice` 和对象 `sha256`。后者以 `xl.pt`、`wide.pt`、`refiner/transient.pt`、`refiner/training.json`、`listen/01-original.wav` 为键，值为对应文件的十六进制 SHA-256。摘要用于发现文件混用，不能代替对模型来源的核实。未提供该清单时沿用固定的 Lan 校验值。通用的 `small.pt`、`rmvpe.onnx` 和 `vocos.bin` 仍按项目固定摘要校验。转换报告记录角色名和实际校验的角色文件摘要。参考音选自角色留出对白，仅供对比。

### Sakura 10 分钟歌声模型（nsf-v1）

此实验保留原 10 分钟模型及 60 分钟模型。在 204 条 Sakura 训练对白（600.62 秒有效语音）上重训独立的 238 万参数声学网络，固定 20 条验证对白。旧版 24 kHz 的 Vocos 和新版 44.1 kHz 的歌声声码器使用不同的 Mel 定义，不能互换检查点。

**方法与来源**

- 参考 [RVC 的特征检索和清辅音保护](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/infer/vc/pipeline.py) 与[基频驱动的生成器](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/infer/module/models.py)。LiteSVC 在自己的 128 维内容表示上检索 8 个近邻，按余弦分数加权，平滑修正量，并只在有声帧混入。字典只使用原速训练音频的非静音帧。
- 参考 [GPT-SoVITS 的内容表示和参考音色分支](https://github.com/bilibili/GPT-SoVITS/blob/main/GPT_SoVITS/module/models.py)。这里用冻结的 Whisper Small 第 6、9 层和三种重采样视图学习同一句的内容，用训练集有声、无声两类频谱均值提供音色条件。未加载两个参考项目的模型权重，未实现文本生成或零样本克隆。参考 WAV 仅用于复听。
- 解码器单独接收 RMVPE 基频、能量和有声标志，预测 128 维自然对数 Slaney Mel。取消原唱谐波回填。基频驱动在 Mel 帧中心之间做对数插值，对齐到 512 采样点一跳的起点。停顿处只延续声码器的振荡频率，声学网络仍使用原有无声标志。
- 声码器使用 [OpenVPI 2025.02 发布的 PC-NSF-HiFiGAN](https://github.com/openvpi/vocoders/releases/tag/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02)。下载原始 `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep` 并保存为 `cache/pcnsf2025.oudep`，无需解压。程序校验整个包的 SHA-256。该权重由 OpenVPI 提供，按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。模型包中含此第三方文件及其声明，只用于本地非商业实验，不随代码发布。

**本机复现**

使用现有声学依赖和带基频缓存的 features 报告。训练程序重新计算 44.1 kHz 目标谱，读取原始音频并核对摘要。模型目录需包含 small.pt 和 rmvpe.onnx。训练与转换均使用新目录。

```sh
python -m litesvc train-nsf outputs/sakura/features/report.json outputs/nsf-replay --source ../characters/sakura --models outputs/sakura/bundle --reference outputs/sakura/bundle/listen/01-original.wav --voice Sakura --vocoder cache/pcnsf2025.oudep --steps 2500 --seed 42
python -m litesvc convert vocals.wav outputs/nsf-trial --bundle outputs/nsf-replay/bundle --focus-lead --repair-octaves --retrieval 0.55
```

已有实验模型可直接选择 `--bundle outputs/nsf10/bundle`。输入为分离后的人声，单声道或主唱偏离中央时省略 `--focus-lead`。检索系数范围 0 到 1，默认 0.55，设为 0 可关闭检索。此模型与旧版的 `--selective-harmonics` 不能同时使用。建议按 10～30 秒试唱。训练使用 144 帧随机窗口、AdamW 和余弦学习率，按验证集平均逐句 Mel L1 保存最佳权重。训练产物包括训练视图、曲线、权重和 `bundle`。检索库和参考音均为本机私有素材。设置 `LITESVC_NSF` 为本机模型包目录可运行真实声码器转换测试。

**结果与限制**

RTX 3050 Laptop 上，特征准备约 90 秒，2500 步训练约 49 秒，验证 Mel L1 为 0.4291。不同声码器的 L1 不宜直接比较。20 秒歌声转换约 10 秒，PyTorch 峰值分配约 507 MiB，ONNX 声码器运行在 CPU。完整混音沿用本地分轨伴奏，整曲与独立片段的上下文、拼接以及增益处理不同。

以下是在同一首歌上按原调处理的 20 秒独立干声，两版均开启主唱增强和八度修正。旧版另开选择性源谐波修复。0:20 和 1:00 用于调试，另两段为确定参数后的复测。声纹为本地 Resemblyzer 编码器的余弦相似度，目标取留出对白，原唱取同曲另外三段。音高误差按双方有声帧的绝对音分差取中位数，漏声率为输入有声而输出无声的帧占比。

| 起点 | 音分（旧 → 新） | Sakura 相似度 | 原唱相似度 | 漏声率 |
| --- | ---: | ---: | ---: | ---: |
| 0:20 | 10.54 → 3.41 | 0.865 → 0.898 | 0.875 → 0.866 | 1.46% → 2.06% |
| 1:00 | 9.21 → 4.51 | 0.771 → 0.773 | 0.911 → 0.882 | 0.59% → 0.70% |
| 0:40 | 8.53 → 4.19 | 0.878 → 0.877 | 0.900 → 0.869 | 0.72% → 1.11% |
| 2:00 | 8.54 → 4.40 | 0.878 → 0.854 | 0.904 → 0.874 | 2.36% → 2.29% |

主歌更接近目标，高音仍偏原唱，2:00 复测段对双方的相似度都降低。合成日语对白的音高误差从 4.84 升至 6.20 音分。输入与评估使用同一基频提取器，音高误差不衡量金属感。短时频谱波动未同步下降，需盲听检查电音、吞字及音色。未做跨歌曲或听众验收。

### 已分离主唱的辅音与元音细节

对原调、伴奏和和声残留较少的主唱，可在 `convert` 中为 `nsf-v1` 开启 `--clarity`。省略该选项即沿用原有预测。已经单独分离的主唱无需再开 `--focus-lead`。

```sh
python -m litesvc convert lead.wav outputs/clarity-trial --bundle outputs/nsf10/bundle --repair-octaves --retrieval 0.55 --clarity
```

推理时对齐 44.1 kHz 原始输入和模型预测的 Mel 帧。对清辅音等无声带振动的帧，从 1.8 kHz 起逐渐引入输入的高频频谱，3.5 kHz 以上最高权重 0.9。对有声帧，在 110 Hz 标准差的频率窗口内估计对数幅度包络，限制谐波间的局部对比度修正。低于 400 Hz 及超出输入带宽的频率沿用模型预测。两路都由原声码器合成，没有混入原唱波形。输入中的嘶声、叠唱、残留乐器和少量原唱音色仍可能随频谱细节进入输出。

本机对照采用同一首歌的新分离主唱、同一 Sakura 10 分钟权重、相同音高轨迹和拼接位置。对原唱频谱直接重建时，稳定高音的谐波间能量占比接近输入。改用原模型预测的频谱后，杂散能量明显增加。因此本次在声码器前修正预测，未重训权重。两个未用于调参的片段分别约从 2:35 与 3:53 开始。取每段帧级指标中位数后等权平均，稳定元音在 1.5–4 kHz 内的谐波间能量占比从 −8.05 dB 降至 −24.29 dB，原唱为 −23.88 dB。无声带振动的高频活跃帧在 8–13 kHz 的相对能量绝对误差从 5.35 dB 降至 0.78 dB。谐波间区间指距最近谐波超过 0.24 倍基频的频点。数值用于定位问题，不能代替听感和歌词辨识。四个片段与原唱的声纹相似度均略有上升。仅在本机测试，未做跨歌曲验收。

### 角色音色校准与纯合成

`--target-only` 用原调演唱，保留输入的内容特征、音高和响度轮廓。角色解码器的音区控制与声码器的实际音高分开。只在合成音上处理频谱，关闭原唱波形和频谱回填。可选的 `--vocal-guide` 仍可修复输入主唱。请与 `--natural` 和 `--clarity` 分开使用。

```sh
python -m litesvc convert lead.wav outputs/target-trial --bundle outputs/track03v2/Sakura/bundle --repair-octaves --target-only
```

两角色继续使用各自的十分钟微调权重和 PC-NSF-HiFiGAN。默认检索量 0.80。Sakura、Lan 的音区中心分别设为 225 和 270 Hz，其他角色使用 260 Hz。稳定长音会平滑合成频谱包络。该模式可能让气声和齿音偏弱，宜对照同一时间位置的旧版干声试听。

### 原调主唱漏音与自然度实验

针对 `nsf-v1`，可将同一段分轨前的立体声总人声与主唱对齐后一起输入。这里的总人声已经去除伴奏。两者必须来自相同切点，采样率和样本数一致。示例使用本地微调包，其他 `nsf-v1` 包也能使用这两个选项。

```sh
python -m litesvc convert lead.wav outputs/natural-trial --bundle outputs/track03v2/Sakura/bundle --vocal-guide vocals.wav --repair-octaves --retrieval 0.80 --natural
```

- `--vocal-guide` 在编码之前比较主唱、中央声道和侧声道。在约 80 ms 窗口内补回中央明显衰减的部分，用 360 ms 窗口排除短暂同相的宽声场和声。输出的 `lead.wav` 可用于检查恢复是否正确。主唱偏离中央、和声也居中或两轨响度处理不同时可能选错声部。已有干净主唱时省略，不能和 `--focus-lead` 合用。
- `--natural` 包含 `--clarity`。它在 RMVPE 已判定有声的帧附近用前六个谐波校准音高，保留休止。再通过平滑的频谱包络差加强角色特征。声码器输出的低中频保留，交叉频率从清辅音约 1.1 kHz 移到有声段约 1.85 kHz。高频沿用输入的相位和经目标包络整形的细节。该选项仅适合原调，可能带入源音色、残余和声或齿音。关闭它可以复听纯声码器输出。
- 在本机的两个十分钟角色上，先冻结编码器，再让解码器用排除同句的检索特征微调。训练检索量为 0.60，评估对白按相同条件比较。歌曲在 0.35、0.60、0.80 之间试听选择了 0.80，旧版仍默认 0.55。检索训练参考 [kNN-VC](https://github.com/bshall/knn-vc)，清辅音保护参考 [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/infer/vc/pipeline.py)，高频处理借鉴[差分频谱直接波形变换](https://www.isca-archive.org/ssw_2019/huang19_ssw.html)。实现和参数为本项目本地实验。

对比时建议先听 10～30 秒的同一段干声。长歌按低能量位置切分、重叠交叉淡化后再混入伴奏。声纹、谐波间能量和清辅音频带误差都是辅助指标，不能直接代表听感。

### V3 单角色一致性训练与音色校准

每次 `train-nsf` 都从新初始化的 Singer 开始。给一个角色准备一份独立报告、一处对白目录、一条留出参考和一个空的新输出路径。按来源和音频摘要检查训练与验证重叠。训练只用 train，验证只用于选步，test 和 review 不参与。程序不能从文件名识别混入的其他人声，训练前仍需审计。

```sh
python -m litesvc train-nsf outputs/sakura/features/report.json outputs/new-solo --source ../characters/sakura --models checkpoints --vocoder cache/pcnsf2025.oudep --reference outputs/sakura/listen/01-original.wav --voice Sakura --consistent --steps 2500 --seed 42
python -m litesvc convert lead.wav outputs/new-preview --bundle outputs/new-solo/bundle --target-only --repair-octaves
```

`--consistent` 在有效帧的频谱重建和差分损失上增加权重 0.16 的余弦距离。原速分支提供停止梯度的参照，另一分支从原速、13.4 kHz 和 19 kHz 重采样视图中抽取。三者均对齐原时间轴，保持同一目标 Mel 与实际 F0。训练后用最优权重重建本人的原速检索库。在 training.json 查看 `consistent`、`best_step` 和 `dictionary_frames`。

已有本机校准文件时，按所绑定的模型使用。以下例子需要本地实验产物，不能把旧配置套到刚训练的新权重上。

```sh
python -m litesvc convert lead.wav outputs/solo-preview --bundle outputs/rinne34/shared/track03v3i/Sakura/model/bundle --target-only --repair-octaves --timbre-profile outputs/rinne34/shared/track03v3i/Sakura/calibration/natural.json
```

此模式在浊音上只检索目标库中的浊音，平滑近邻本身，清音沿用编码结果。默认 `--retrieval 1`，可降至 0 做消融。解码器另取五个对白音区的谐波模板，减去各自先验后平均，再恢复真实音高的先验。振荡器仍使用输入旋律。合成后可对输出施加有界频响和响度调整。无原唱波形、相位或幅度谱回填。省略校准文件沿用原转换路径。

配置是独立 JSON。复制对应 voice.json 的 `voice` 及 `sha256` 中的 `best.pt`、`bank.pt` 摘要，再提供 `register_mix`（0～1）、递增的 `hz` 和等长的 `gain`（幅度自然对数，范围 ±1.25）。可从 `hz=[0,22050]`、`gain=[0,0]`、`register_mix=0.3` 开始。可选 `neutral_formants=true` 关闭旧版固定共振峰偏移与倾斜，`dynamics`（0～1）控制保留合成声自身的响度起伏，默认 0。校准参数会写入 conversion.json，和参考、源音及干声一同保存。配置与本机权重、音频均不提交。

训练思路参考 [ContentVec](https://proceedings.mlr.press/v162/qian22b.html)，仅使用本地 Whisper 视图。近邻替换可对照 [kNN-VC](https://arxiv.org/abs/2305.18975) 和 [NeuCoSVC](https://github.com/thuhcsi/NeuCoSVC/blob/master/infer.py)。本机实验中的声纹校准使用了 Resemblyzer，应另用未参与梯度更新的声纹模型和同角色盲听复核。

### 单角色渐进音域训练

`train-range` 读取同一次 `train-nsf` 的 `bundle/` 与 `views.pt`。每个角色分别运行，使用独立输出目录。保存完整的原声学网络，新增 6 层 512 通道残差分支，输出层从零开始。原网络副本作为冻结参照，学生网络的原有层和新增层都参与更新。

```sh
python -m litesvc train-range outputs/new-solo outputs/range-first --voice Sakura --steps 90 --limit 4
python -m litesvc train-range outputs/new-solo outputs/range-next --voice Sakura --resume outputs/range-first/stage-4.pt --steps 90 --batch-size 6 --limit 12
```

按 ±1、2、4、6、9、12 半音逐级训练。每级抽取 16 条音频摘要不同的训练对白，在每条的浊音密集区取一段 128 帧的窗口。同一窗口分别升、降完整目标音程，共合成 32 段。PC-NSF 合成后用 Whisper 重编码，RMVPE 复测。去除首尾 6 帧，只统计目标为浊音且 RMS 大于 0.015 的帧。音高偏差小于 80 音分才算通过，漏检计失败。每个方向至少 400 个有效帧且独立通过率不低于 95%，按帧计数，不能用另一侧的高分抵消。另在固定验证集片段上要求两侧的频谱二阶差分和谐波残差指标都下降，音色包络误差增量不超过 0.07，原调重建误差增长不超过 4%。这些是筛选指标，仍需实际翻唱检验音色和听感。

首次过关后保持当前音程，用刚通过的预测特征和可靠帧掩码再训练 `max(1, steps // 10)` 步。复测通过才保存新权重和 AdamW 状态，向 `replay_bank` 追加原始内容、真实对白目标、合成重编码、可靠帧掩码、移调控制量和通过的 Mel。后续训练交替使用新预测和历次通过的反馈，从最近一级开始轮换，每次两对样本。当前预测只用于还原原调，验收过的预测另参与对应音高的频谱一致性损失，真实对白始终参与训练。

建议每轮 96 步，第二级起 48 步回放，余下 48 步用本级预测。检查 training.json 中的 replay_stages、replay_updates_per_attempt 和 attempts[].consolidated。要在每次尝试中覆盖所有历史片段，步数至少设为历史档数的 16 倍。旧版 60% 门槛的断点需从原始单角色底模重新训练。

### 有限重试与咬字训练

`--clock 3` 表示每个音程最多尝试三次，包含第一次。每次失败后，在下一轮开始前从各片段可靠帧中随机抽一半，非空片段至少保留一帧。先用该子集补训 `max(1, steps // 10)` 步，再按正常步数训练和复测。补训的移调一致性损失只在抽中帧计算。验收仍使用全部样本，不能用抽样通过率代替整档通过率。失败预测不会作为已验收样本入库。超过次数时恢复最近通过的完整权重，若连初始断点也没有则失败并留下诊断。可以从旧 95% 断点恢复，旧档的样本数量保持原样，新档按扩容规则执行。

```sh
python -m litesvc train-range outputs/rinne34/shared/track03v3i/Sakura/model outputs/clock-test --voice Sakura --resume outputs/rinne34/shared/rinne95/Sakura/stage-6.pt --steps 96 --clock 3
python -m litesvc train-diction outputs/rinne34/shared/rinne95/Sakura outputs/rinne34/shared/rinne95/lead.wav outputs/rinne34/shared/track03v3i/Sakura/model/views.pt outputs/rinne34/transcript.json outputs/diction-test --voice Sakura --steps 320 --holdout 30 60 160 240
```

上述命令依赖本地实验产物。第二条命令依次读取角色模型目录、原唱干声、对应角色缓存、Whisper 逐词时间戳 JSON 和新输出目录。模型目录提供 training.json、bundle/voice.json 和 final/dry.wav。两条干声需同长度、44.1 kHz 单声道。JSON 由原唱经 Whisper 的 word_timestamps 模式生成，每个 segments 条目包含 words，各词提供 word、start、end、probability。留出时刻以秒计，每个时刻起 10 秒，训练窗口额外避开前后各半秒。

训练一个针对当前曲目的中高频时序修正网络。输入包括合成声和原唱各频带的短时能量变化、识别置信度、文字哈希特征和发音位置。音频只对角色干声施加有界增益。输出 acoustic、text、gan 三组权重和 WAV，分别对应声学线索、加入文本、再加入局部对抗损失。判别器的真实样本只来自本角色训练集。scores.json 的 attack_error 衡量高频能量变化与原唱的距离，不能代替听感或人工歌词核对。该网络按单曲训练，不改变已有底模。

### V3.5 单角色浅扩散实验

每个角色冻结 8,886,400 参数的声学模型，另训 21,103,616 参数的扩散网络。本地完整版使用角色检索库，在 RTX 3050 Laptop 上训练 1,400 步，批量 6。下表使用整句留出对白和 440 步噪声深度，Mel 平均绝对误差越低越好。

| 角色 | 训练 / 验证句数 | 选用步数 | 耗时 / 峰值显存 | 关闭扩散 | 开启扩散 | 改善句数 |
|---|---|---|---|---|---|---|
| Lan | 207 / 18 | 20 | 163.6 秒 / 568.9 MiB | 0.46297 | 0.46320 | 8 / 18 |
| Sakura | 204 / 20 | 300 | 139.3 秒 / 567.5 MiB | 0.45665 | 0.45842 | 5 / 20 |

两名角色的整句平均误差都略有上升，因此保留扩散开关，默认关闭。短窗选出的候选不能保证改善整句音质或减少电音。

在 `train-range` 已打包的声学模型上单独训练，不更新 Singer、检索库、V3.4 咬字网络或 PC-NSF。以 Sakura 本机文件为例，Lan 须整套使用自己的路径和角色名。

```sh
python -m litesvc train-diffusion outputs/rinne34/Sakura outputs/rinne34/shared/track03v3i/Sakura/model/views.pt outputs/experiment-sakura --voice Sakura --steps 1400 --batch-size 6
python -m litesvc convert lead.wav outputs/experiment-listen --bundle outputs/rinne34/Sakura/bundle --target-only --repair-octaves --timbre-profile outputs/rinne34/shared/rinne95/Sakura/cover/profile.json --diffusion outputs/experiment-sakura/best.pt --diffusion-steps 8 --diffusion-strength 0.65
python -m litesvc train-diffusion outputs/rinne34/Sakura outputs/rinne34/shared/track03v3i/Sakura/model/views.pt outputs/experiment-next --voice Sakura --resume outputs/experiment-sakura/last.pt --steps 800
```

训练前校验角色、底模和检索库摘要、原始缓存摘要以及训练与验证摘要分离。为每条训练对白构建预测时，检索库临时排除该条自己的帧。验证用完整训练库。预测条件由粗 Mel、真实音高与响度控制、角色内容编码和时间步组成。学习目标为真实与预测 Mel 的归一化残差。用余弦噪声日程的前 440/1000，部分样本从带噪声的零残差开始，匹配转换时的输入。

每次验证使用固定的 24 个对白裁剪窗口。以 Mel 平均绝对误差加 0.25 倍相邻帧差分误差选择 `best.pt`。它仅代表本轮扩散候选中的最优值，仍需同关闭扩散对比。`last.pt` 保存末步网络、AdamW 和混合精度状态，恢复后另起学习率周期，步数累计。所有训练都要求新的输出目录。

转换时省略 `--diffusion` 维持原路径。启用时必须使用匹配底模及检索库的 `--target-only`。在音区融合后、角色校准前使用两组正负相反的初始噪声，执行确定性 DDIM 更新。修正幅度有上限，在静音处衰减。强度范围 0 至 1，步数范围 1 至 440。底模保留，实验权重不会自动加载。公开 convert 命令不含特定歌曲的咬字修正及混音。
