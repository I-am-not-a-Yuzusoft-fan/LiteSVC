# LiteSVC

[项目规格 #1](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/issues/1) · 用日语对白训练轻量级歌声转换模型。已支持对白审计、划分和真实 Mel 重建，未验证真实歌声。

## PR 集成

从最新 main 创建 issue-编号-主题 分支，每个 PR 关联一项任务。提交前检查暂存区，禁止提交游戏原音、歌曲、特征缓存和私人权重。CI 只能事后发现部分文件类型。使用可分发的合成样本。

每个 PR 运行公共检查和受影响模块，main 推送及手动运行执行全矩阵。检查通过且人工核对验收记录后，在可信的本地 checkout 执行 `python ci/merge.py PR编号`。需要已登录的 gh 和 squash 权限。脚本检查当前 PR、基线、GitHub Actions 运行与 CI gate，按提交 SHA 合并。若 main 已前进，更新分支重跑。私有仓库当前无服务端保护，直接点击合并或推送可绕过，请勿绕过。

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
