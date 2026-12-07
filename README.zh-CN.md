# LRS3-2Mix

[English](README.md) | **简体中文**

基于固定 LRS3 配对生成两说话人混合数据集，支持单通道和静态四通道，以及 min/max 两种长度。
准备好原始 WAV 并填写配置后，使用 `generate.sh` 即可生成所选集合。

## 快速生成数据

### 1. 准备输入并安装依赖

输入须为已准备好的 **16 kHz、单通道、PCM16 WAV**，目录布局和长度与 `lists/sources.csv` 一致：

```text
/PATHto/LRS3/
└── wav/pretrain/<talk>/<clip>.wav
```

原始素材由使用者自行合法获取；素材与衍生音频的授权范围见 [DATA_LICENSE.md](DATA_LICENSE.md)。
先激活 Python 3.10 环境，再在仓库根目录安装依赖：

```bash
pip install -r requirements.txt
```

生成多通道数据时，再安装空间渲染依赖；环境还需有 CUDA、CMake 和兼容的 C++ 编译器：

```bash
pip install -r requirements-spatial.txt
```

### 2. 选择配置并填写路径

| 要生成的数据 | 配置文件 | 默认输出目录占位符 |
|---|---|---|
| 单通道 | `conf/mono.yaml` | `/PATHto/lrs3_2mix/mono_min` |
| 静态四通道 | `conf/mc_static.yaml` | `/PATHto/lrs3_2mix/mc_static_min` |

编辑选定配置，把 `input.root` 和 `output.root` 中的 `/PATHto/...` 替换为实际路径。
`input.root` 是上图中包含 `wav/` 的目录；输出目录会由生成器创建。
按需要修改现有配置中的以下选项，保留其他参数：

| 选项 | 默认值 | 可选设置 |
|---|---|---|
| `mixing.length` | `min` | `max` 保留长 source，短干声尾部补零；使用独立输出目录，例如 `mono_max` 或 `mc_static_max` |
| `run.splits` | `[train, val, test]` | 较大训练集使用 `[train_large, val, test]` |
| `run.workers` | 单通道 8，多通道 1 | 并行进程数，多通道每个渲染进程使用独立 CUDA context |

### 3. 执行生成

根据所选模式，执行对应的一条命令：

```bash
# 单通道
bash generate.sh --config conf/mono.yaml
```

```bash
# 静态四通道
bash generate.sh --config conf/mc_static.yaml
```

脚本生成配置中选择的集合；多通道流程先采样并保存房间和声源位置，再渲染音频。
多通道可在命令前设置 `CUDA_VISIBLE_DEVICES` 选择 GPU。

集合和并行度也可以在命令行覆盖。例如，生成单通道 train_large 集合：

```bash
bash generate.sh --config conf/mono.yaml --splits train_large val test --workers 8
```

同样的 `--splits` 用法适用于多通道配置。
中断恢复或向同协议目录追加集合时，在原生成命令上加 `--resume`：

```bash
bash generate.sh --config conf/mono.yaml --resume
```

### 4. 获取输出

数据保存在配置的 `output.root` 下，每个选定集合有独立目录：

| 模式 | 每个集合中的音频目录 |
|---|---|
| 单通道 | `mix/`、`s1/`、`s2/` |
| 静态四通道（默认） | `mix_reverb/`、`s1_early/`、`s2_early/` |

例如单通道训练集位于 `<output.root>/train/{mix,s1,s2}/`。
每组同时保存 `metadata.csv`，根目录保存有效协议 `config.yaml`、source 映射和汇总。
多通道另有每组的 `spatial.jsonl` 及根目录的 `spatial_summary.csv`。
所有输出音频为 16 kHz PCM16；默认多通道目标是 early 分量。

## 数据划分

| 集合 | 身份目录数 | Source 数 | Mix 数 |
|---|---:|---:|---:|
| train | 1000 | 28000 | 14000 |
| train_large | 2285 | 68000 | 34000 |
| val | 150 | 6000 | 3000 |
| test | 150 | 6000 | 3000 |

`train` 是 `train_large` 的精确前缀，共有配对的参数一致。
`train_large`、`val`、`test` 的 source 和身份目录互不重叠，各集合内部不重复使用 source。
train 和 train_large 每个身份目录限制为 20–45 条 source。train 尽量均衡：
4 个目录各 27 条、992 个各 28 条、4 个各 29 条。训练 source 的原始长度仍至少为 4 秒。
身份以 LRS3 视频目录 ID 为代理，数据集按目录划分；val/test 为本数据集定义的集合。

仓库中的固定清单共同定义数据集：

- `lists/sources.csv`：source ID、speaker ID、原始采样点数、采样率和相对 WAV 路径。
- `lists/{train,train_large,val,test}.csv`：mix ID、文件名、两路 source ID、共同 min 长度、SIR 和整体增益。

生成程序基于 CSV 清单中的配对、长度、SIR 和整体增益参数完成混合。
文件名中的 SIR 保留四位小数，生成使用 CSV 中的六位小数参数。

## Source 筛选与文本标注

Source 选自 LRS3 pretrain。完整的筛选与配对规则、各集合统计及 CSV 校验值记录在
[`lists/selection_protocol.json`](lists/selection_protocol.json)。

整理数据时，我们观察到部分 LRS3 原始文本的词级时间标注不准确，数据集沿用原始标注。
部分片段以观众掌声或笑声开头。为减少这类较长的非语言起始段，筛选首个标注词起点不晚于
**2.0 秒**的 source。

训练 source 至少 **4 秒**；val/test 使用正时长的 source。Source 采用原始语句，
每对 source 来自不同身份目录，均从原始第 0 点对齐，每条 source 在一个集合内参与一次混合。
混合过程按所选的 `min` 或 `max` 规则处理长度。

文本词数按整条 `min` 混合窗口统计，词时长有超过一半落入窗口时计入统计：

| 集合 | 每 target 平均词数 | 中位数 | 最少–最多 |
|---|---:|---:|---:|
| train | 21.19 | 19 | 2–157 |
| train_large | 21.55 | 19 | 2–173 |
| val | 19.41 | 17 | 2–98 |
| test | 19.20 | 17 | 2–100 |

<details>
<summary>混合协议、空间参数与元数据（可选阅读）</summary>

## 单通道混合

定义两路共同长度为 Nmin，较长长度为 Nmax：

1. 两路从原始第 0 点对齐，在前 Nmin 点按 `RMS = sqrt(mean(x²))` 计算 RMS。
2. 清单 SIR 范围为 [-5, +5] dB，正值表示 s1 更强。两路增益为
   `g1 = 10^(SIR/40) / RMS1`、`g2 = 10^(-SIR/40) / RMS2`。
3. `min` 输出前 Nmin 点；`max` 输出 Nmax 点，较短 source 尾部补零。
4. 在当前输出范围内取 mix、s1、s2 的最大绝对峰值 peak，三路共同乘以
   `min(1, 0.95/peak) × 10^(overall_gain_db/20)`。
5. 混合使用 float64，最终通过 `rint(x × 32768)` 一次量化为 PCM16。

原始 source 在共同窗口的 RMS 下限为 -80 dBFS。
min/max 均在共同 min 窗口校准 SIR，但各自控制输出峰值，因此整体幅度可以不同。
max 整段的实测 SIR 会受单说话人尾部影响。
量化后的 min 窗口 SIR 误差不超过 0.05 dB，mix 与 s1+s2 的误差不超过 1 LSB。

整体增益位于 [-6, 0] dB：对 `lrs3_2mix-overall-gain:42:<mix_id>` 计算 SHA256，
取前 53 位并除以 `2^53` 得到 u，使用 `round(-6 + 6*u, 6)`。
清单记录最终参数；单通道生成在不同进程数和执行顺序下保持确定性。

## 静态多通道混合

`conf/mc_static.yaml` 定义房间和阵列分布。复现数据集时保留以下配置参数：

| 项目 | 配置 |
|---|---|
| 房间尺寸 | 长宽各 4–10 m，高 2.5–4 m |
| 目标 RT60 | 0.2–0.6 s |
| 麦克风阵列 | 水平四麦克风正方形，边长 4.57 cm |
| 阵列高度 | 0.5–1.5 m |
| 阵列水平旋转角 | 0–360° |
| 声源水平距离 | 距阵列中心 0.3–2.5 m |
| 声源高度 | 0.6–1.9 m |
| 墙面余量 | 0.3 m |
| early 窗口 | 各声源—麦克风直达声到达后 50 ms |

两个声源独立采样，在整条音频中保持静止；场景需要满足房间边界条件。
随机状态由空间 seed 和 mix ID 确定，共有配对在 train/train_large 中使用相同几何场景。

渲染使用 gpuRIR 完整镜像源模型，保留传播延迟：

- `min` 读取两路干声前 Nmin 点，卷积后保留前 Nmin 点。
- `max` 读取完整干声，将较短干声补零至 Nmax，卷积后保留前 Nmax 点。
  短 source 结束后的混响在此范围内保留，输出总长为 Nmax。
- 两种长度均在完整混响第一个麦克风通道的前 Nmin 点校准 RMS/SIR，
  每路 source 的同一增益应用于全部通道及 early/full 分量。
- 干声 min 窗口 RMS 下限为 -80 dBFS；混响参考通道能量须非零且有限。
- 峰值控制共同考虑当前输出范围内全部 early/full mix/source 和所有通道，
  再统一施加清单整体增益并量化为 PCM16。

默认保存四通道 `mix_reverb`、`s1_early`、`s2_early`。
其他输出可通过 `outputs` 配置选择，保存选项不改变统一增益的计算范围。

## 元数据与坐标

输出根目录的 `config.yaml` 记录有效生成协议，`sources.csv` 记录所用 source 映射，
`summary.csv` 汇总时长、SIR、增益和 source 使用量；补零不计入 source 使用时长。
各集合 `metadata.csv` 包含配对身份、文件名、SIR、整体增益及以下字段：

| 字段 | 含义 |
|---|---|
| `num_samples` | 当前输出采样点数 |
| `min_num_samples` | 两路 source 的共同窗口长度 |
| `source_1_gain` / `source_2_gain` | 含 RMS/SIR 校准、峰值缩放及整体增益的最终系数 |
| `actual_sir_db` | 单通道 source，或多通道完整混响参考通道的整段实测 SIR |
| `min_actual_sir_db` | 上述信号前 Nmin 点的实测 SIR |
| `early_sir_db` | 多通道 early 参考通道的整段实测 SIR |
| `min_early_sir_db` | 多通道 early 参考通道前 Nmin 点的实测 SIR |

最后两个字段用于多通道。完整混响参考通道的 min 窗口 SIR 与配对参数的误差不超过
0.05 dB；early、其他通道和 max 整段的实测值可以不同。

多通道 `spatial.jsonl` 每行记录一个场景：

- `source_ids`：两路 source，顺序对应 s1、s2。
- `room_dimensions_m`、`rt60_s`、`wall_reflection_coefficients`：房间及声学参数。
- `array_center_m`、`array_rotation_deg`：阵列中心和绕竖直轴的旋转角。
- `microphones_m`：麦克风在房间中的位置，顺序对应 WAV 通道。
- `trajectories`：各 source 的房间坐标，静态位置的 `sample_indices` 为 `[0]`。
- `num_samples`：当前输出长度。

坐标单位为米，房间坐标 z 轴向上。配置中的麦克风坐标属于阵列局部坐标系；
保存的声源、麦克风和阵列中心坐标属于房间坐标系。
声源减去阵列中心后，绕 z 轴逆旋转 `array_rotation_deg` 即得到阵列局部坐标。
局部 +x 对应方位角 0°，朝 +y 增大；仰角以水平面为 0°、向上为正。
`spatial_summary.csv` 汇总方向差、距离和 RT60 分布。

</details>

## 可选：检查与统计

生成完成后，使用以下命令检查文件、峰值和元数据，并汇总数据集统计：

```bash
python scripts/check.py --config conf/mono.yaml --workers 8
python scripts/check.py --config conf/mc_static.yaml --workers 8
python scripts/statistics.py --config conf/mono.yaml --splits train train_large val test
```

使用与生成时相同的配置和集合。`check.py` 默认在 CPU 上检查已保存文件；
额外指定 `--lrs3-root /PATHto/LRS3` 会从原始音频重算，多通道重算需要 GPU。
`statistics.py` 根据固定清单及已有几何记录汇总数据集统计。

## 许可证

本项目原创生成代码采用 [Apache License 2.0](LICENSE)，版权声明见 [NOTICE](NOTICE)。
LRS3 原始素材、第三方资源和生成的混合/目标音频不包含在代码授权范围内；
它们的使用与再分发须遵循原素材的适用授权，详见 [DATA_LICENSE.md](DATA_LICENSE.md)。
