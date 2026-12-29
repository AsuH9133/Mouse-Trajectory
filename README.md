# Mouse Trajectory：采集并模拟个人鼠标移动

用点击靶游戏采集自己约 1000Hz 的鼠标轨迹，训练一个**物理基线 + 残差神经网络 + 条件残差采样**的生成模型，学出「我」从 A 点移到 B 点时的运动风格（时长、峰速位置、曲率、微抖动、过冲），再在网页靶场里用**虚拟光标**演示模型生成的轨迹——全程不会移动你的真实鼠标。

## 核心思路

```
点击靶游戏采集 ──► 对齐清洗 ──► 合并数据集
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
          物理基线（Fitts + 最小 jerk）      拟合真人参数
                    │                             │
                    └──────────► 残差 TCN 学「真人 − 基线」的偏离
                                   │
                                   ▼
                   条件残差采样器（真人扰动库 + 时长抖动）
                                   │
                                   ▼
                       虚拟光标靶场演示 / 指标对比
```

1. **物理基线**：Fitts 律定时长、最小 jerk 五次多项式定骨干形状，叠加曲率、过冲、亚运动与微抖动。
2. **残差 TCN**：不直接生成整条轨迹，只学真人轨迹相对基线残差的修正，小数据量也能稳定收敛。
3. **条件残差采样器**：确定性模型只能给出「平均轨迹」，每次都一模一样；采样器按当前起终点/时长从真人扰动库中检索最相近的偏离，等比对齐后叠加，让每次生成都带真人式的随机性。
4. **评估**：无泄漏的 5 折交叉验证运动学判别器（AUC 越接近 0.5 越像真人）+ 多样性 + 各运动学指标中位比值。

## 当前效果（1178 轮数据）

| 指标 | 实测 | 真人基准 / 验收目标 |
|---|---|---|
| 判别器 AUC（5 折交叉验证，越接近 0.5 越好） | **0.474** | 0.5（目标 0.40–0.60） |
| 同条件轨迹多样性（3 次采样中点离散，均值） | **47.8 px** | ≥ 25 px |
| 端点误差 | **0 px** | 0 px |
| 峰速位置 / 路径比 / 微抖动 / 加加速度 / 曲率 中位比值 | **1.00 / 1.00 / 1.04 / 1.00 / 1.03** | 1.00（目标 0.85–1.20） |

数据集：8 批共 **1178 轮 / 550,048 点**，统一画布 2519×1336。评估集为 118 条留出测试轨迹，扰动库 1060 条（已排除测试集）。

## 目录结构

```
mouse_trajectory/
├── collect.py            # 自由鼠标采集（全局钩子，按 Enter 停止）
├── game_collect.py       # 点击靶游戏采集（主力采集工具）
├── merge_data.py         # 合并所有采集批次 → data/game_data_all.*
├── baseline.py           # 物理基线、参数拟合、运动学评估
├── train.py              # 残差 TCN 训练 / 评估 / 演示推理
├── model_effect_demo.py  # 虚拟光标靶场演示（网页）
├── data/
│   ├── game_data_<时间戳>.jsonl        # 原始鼠标点流（按批次，未入库，见 .gitignore）
│   ├── game_data_<时间戳>.meta.jsonl   # 每轮目标真值
│   ├── game_data_<时间戳>.clean.jsonl  # 仅成功命中的轮次
│   ├── game_data_all.clean.jsonl       # 合并数据集（1178 轮，入库）
│   └── game_data_all.meta.jsonl        # 合并元数据（入库）
├── models/
│   ├── model.pt / best.pt              # 当前模型（1178 轮）
│   └── archive/                        # 历史版本（v1 确定性版、770 轮版）
└── params/
    ├── params.json                     # 自由采集/默认基线参数
    ├── params_game.json                # 点击靶数据拟合参数（当前）
    └── archive/params_game_770.json    # 旧参数备份
```

## 环境要求

- **Windows 10/11**：采集（全局鼠标钩子）与演示（虚拟桌面坐标换算）用到 Win32 API，经 `ctypes` 调用。
- **采集脚本零第三方依赖**：只需标准库。
- **训练与演示**需要 Python 3.10+、`torch`（CPU 版即可）、`numpy`。实测环境：Python 3.13.12 + torch 2.16.0+cpu + numpy 2.6.0，CPU 训练 1178 条约 1.7 分钟。

```powershell
python -m pip install numpy
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> 确认当前解释器可用：`python -c "import torch, numpy; print(torch.__version__, numpy.__version__)"`。
> 如果系统里装了多个 Python，请统一用装了依赖的那个来运行本目录所有脚本。

## 快速开始

以下命令都在 `mouse_trajectory/` 目录下执行。

### 1. 采集数据（点击靶游戏）

```powershell
python game_collect.py --goal 300
```

- 自动打开 `http://127.0.0.1:8765/` 靶场页面；点击**实心圆靶**命中后切换到下一靶，**虚线圈**是下一靶预告（25% 透明度、静态，方便提前规划移动），当前靶外框旋转。
- 顶部可随时修改**本轮目标轮数**；右上角「结束并保存」可随时收尾（终端按 Enter 同样退出）。
- 达到设定轮数后会弹窗显示本轮统计，可点**「开启下一轮」继续采集**（多轮累计写入同一批文件，可边采边改下一轮轮数），或点**「结束并保存」**导出。一轮 200–300 靶约需 4–5 分钟，建议一次采 2–3 轮、分多次不同时段采集，覆盖近/中/远距离与各方向。
- 每次启动自动追加时间戳，不会覆盖历史批次：`data/game_data_<YYYYMMDD_HHMMSS>.jsonl / .meta.jsonl / .clean.jsonl`。

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--goal` | 300 | 初始目标命中轮数（页面内可改） |
| `--port` | 8765 | 本地服务端口 |
| `--out` | `data/game_data.jsonl` | 输出前缀（自动追加时间戳） |
| `--no-stamp` | 关 | 不追加时间戳，直接写 `--out` |
| `--no-browser` | 关 | 不自动打开浏览器 |

### 2. 合并所有批次

```powershell
python merge_data.py
```

扫描 `data/game_data_*.clean.jsonl`（按时间排序），把每批 `meta` 与 `clean` 按轮次顺序一一对应后重编号为全局连续 `sid`（0..N-1），输出 `data/game_data_all.clean.jsonl` 与 `data/game_data_all.meta.jsonl`。补充新数据后只需重跑这一步。

### 3. 拟合物理基线参数

```powershell
python baseline.py --data data/game_data_all.clean.jsonl --fit --params-out params/params_game.json
```

基于全量数据重新估计 Fitts 时长参数与曲率/抖动/过冲统计。当前结果：`fitts_a=0.02, fitts_b=0.1306, tremor_px=0.6174, curve_scale=0.0392, overshoot_prob=0.011`。

可选：查看基线轨迹与真人的运动学对比（连同 `--fit` 一起执行，使用拟合后的参数）：

```powershell
python baseline.py --data data/game_data_all.clean.jsonl --fit --params-out params/params_game.json --eval-baseline
```

### 4. 训练模型

```powershell
python train.py --epochs 100 --patience 15 --kl-weight 0.02
```

默认读取 `data/game_data_all.clean.jsonl` 与 `params/params_game.json`，输出 `models/best.pt`（验证集最优）与 `models/model.pt`（最终模型）。日志每个 epoch 打印训练损失、KL、验证残差 RMSE 与耗时；验证集长期无提升会自动早停。本次训练：train 942 / val 118 / test 118，val RMSE 0.023。

常用参数：`--epochs`（默认 60）、`--patience`（默认 10）、`--batch-size`（32）、`--lr`（2e-4）、`--latent-dim`（8）、`--kl-weight`（0.15）、`--seed`（42）、`--data`、`--params`、`--out`。

### 5. 评估生成效果（无泄漏）

```powershell
python train.py --eval-sampler
```

按固定随机种子 42 随机留出 10% 轨迹（118 条）作为测试集，**扰动库只使用其余轨迹构建**（避免样本自引用泄漏），再对每条留出测试轨迹评估判别器 5 折交叉验证 AUC、同条件采样 3 次的多样性与运动学中位比值。

### 6. 启动虚拟光标演示

```powershell
python model_effect_demo.py
```

自动打开 `http://127.0.0.1:8766/`。页面操作：

- **开始 / 停止**：点「开始」后虚拟光标（仿 Windows 箭头图标）沿模型生成的轨迹移动到靶心并模拟点击，不断循环；点「停止」或按 Esc 结束。
- **换一条**：同一对起终点重新采样一条轨迹，直观看到真人式随机变化。
- **真人对照**（复选框，默认开）：叠加一条从 1178 条真人轨迹中按距离/方向/时长匹配、端点对齐的紫色轨迹，直接和模型对比形状与节奏。
- **速度**：0.5x / 1.0x / 1.5x 回放倍率。
- **图例与指标**：蓝线=模型规划轨迹，紫线=真人对照，绿线=虚拟光标实际路径；左上角面板实时显示规划时长、采样点数、峰速位置、路径比、微抖动、点击误差，并列显示真人参考值。
- **不移动真实鼠标、不安装任何钩子**：仅读取虚拟桌面尺寸做坐标换算；非播放时虚拟光标跟随你的真实鼠标位置，方便选起点。

常用参数：`--model models/model.pt`、`--port 8766`、`--no-browser`。

### 补充数据后的重训流程

```powershell
python game_collect.py            # 采集新批次
python merge_data.py              # 合并（旧批次自动包含）
python baseline.py --data data/game_data_all.clean.jsonl --fit --params-out params/params_game.json
python train.py --epochs 100 --patience 15 --kl-weight 0.02
python train.py --eval-sampler    # 验证是否达标
# 重启 model_effect_demo.py，并在 model_effect_demo.py 中按新数据更新时长残差常量
```

> 数据节奏变化较大时，建议先用一段统计脚本重估"真人 Fitts 时长残差"（`log(dur / fitts_duration)` 的均值与标准差），同步更新 `model_effect_demo.py` 中 `plan_trajectory()` 的 `random.gauss(μ, σ)` 与 `train.py` 中生成逻辑保持一致。当前为 `(-0.039, 0.193)`。

## 模型训练方法

### 1. 数据采集与真值对齐

- **采样**：`collect.py` 用 `SetWindowsHookEx(WH_MOUSE_LL)` 低级鼠标钩子，独立线程收事件，约 1000Hz；`game_collect.py` 复用同一钩子，并让 HTTP 事件与钩子共享 `time.perf_counter()` 毫秒时间基准。
- **分段**：按下瞬间把当前点补入并落盘，抬起后开启新的一段（`split_by_click`），丢掉点数 < 8 的抖动段；`--gap` 静止超过 400ms 也切段。
- **真值**：页面把每靶圆心、半径、浏览器窗口偏移（`screenX - clientX`）与 DPR 一并上报，换算到物理屏幕坐标；命中时记录移动耗时 `ms` 与落点偏差 `error`。
- **对齐**：导出时把 `hit` 事件与结束时间最接近的鼠标段配对（容差 150ms），剔除距离 < 30px 或路径比 > 2.5 的异常段，生成 `meta.jsonl`（每轮一行）与 `clean.jsonl`（仅命中轮次的轨迹点）。
- **重采样**：训练前把每条轨迹按时间等间隔线性插值到 **96 点**，消除采样率抖动。

### 2. 物理基线（模型先验）

**时长（Fitts 律，Shannon 形式）**：

```
MT = max(0.08, a + b · log2(max(2D / W, 2)))
```

`a`、`b` 用全量轨迹的最小二乘拟合；`D` 为起终点直线距离，`W` 为标称目标宽度（24px）。

**轨迹形状**：沿起终点方向用**最小 jerk 五次多项式**推进：

```
s(u) = 10u³ − 15u⁴ + 6u⁵
```

按拟合统计叠加四类真人特征：横向曲率（正弦弧）、末端过冲（概率触发）、双段亚运动（前后两段最小 jerk 拼接，纠正阶段）、高斯微抖动（按 `sin(πs)^0.5` 起落）。基线轨迹同时提供位置与速度/加速度的平滑先验。

### 3. 残差 TCN

**输入**：基线 96 点的 2 通道归一化坐标序列（相对屏幕中心、除以画布尺寸），拼上重复到序列长度的 8 维条件向量：

```
[起点 x, 起点 y, 终点 x, 终点 y, 位移 dx, 位移 dy, 位移距离, 时长]
```

**网络**（`ResidualTCN`，约 12.6 万参数）：

- `1×1 Conv1d` 升维至 64 通道；
- 5 个膨胀残差块，dilation 依次 `1, 2, 4, 8, 16`，块内两层 `Conv1d(kernel=5)` + GELU + Dropout(0.1)，第一层卷积左侧 pad `4×dilation` 保证因果性，残差直连；
- `1×1 Conv1d` 输出 2 通道残差序列（零初始化，训练初期等价于纯基线）。

**损失**（`trajectory_loss`，`base + residual` 还原后计算）：

```
位置 Huber(Δ=0.01) + 0.5·速度 Huber + 0.25·加速度 Huber + 2.0·终点 MSE + 0.02·峰速位置 MSE
+ 0.005·‖残差‖² + 0.35·残差二阶差分² + 0.002·路径超额惩罚
```

位置/速度/加速度项约束形状与节奏，终点项保证落点，峰速位置项把最小 jerk 偏晚的峰速前移到真人约 0.19 区间，残差平滑项抑制高频伪影，路径超额项抑制绕行。

**训练**：AdamW（lr 2e-4，wd 0.01），5% 线性 warmup + 余弦退火，梯度裁剪 1.0，按验证 RMSE 早停并保存 `best.pt`；数据按 9:1:1 划分 train/val/test（seed 42）。

**推理后处理**：`anchor_endpoint()` 把起点/终点残差归零并用线性渐变修正中间点（落点误差 0px）；`clamp_monotonic_projection()` 把沿主方向的进度限制为单调递增，去掉模型偶发的倒退/绕圈过冲。

**关于 CVAE 潜变量**：`train.py` 中保留了 `LatentEncoder` 与 KL 退火（`--latent-dim`、`--kl-weight`），但 1178 条数据下尝试纯端到端 CVAE 时后验塌缩（KL→0，同条件多样性仅约 2px），因此推理时默认取 `z=0` 的条件均值，随机性交给下一节的采样器。

### 4. 条件残差采样器（真人式随机性）

`ConditionalResidualSampler` 直接利用真人数据注入非确定性：

1. **建库**：对每条真人轨迹，用同起终点、同时长跑一遍均值模型，记录 `真人 − 均值` 的逐点残差序列，以及该轨迹的直线距离、方向角、时长（`train.py --eval-sampler` 构建时排除测试集）。
2. **检索**：取距离代价 `1.2·|Δlog 距离| + 0.8·Δ方向角 + 0.35·|Δlog 时长|` 最小的 top-12，按温度 0.12 的 softmax 加权随机抽一条。
3. **对齐**：按当前起终点距离把扰动等比缩放并旋转到当前方向，首尾残差线性归零，保证端点仍然精确。
4. **时长抖动**：`duration = Fitts(距离, 宽度) × exp(N(μ, σ²))`，μ、σ 由真人 `log(真实时长 / Fitts 时长)` 统计得到（当前 -0.039、0.193），模拟真人的节奏起伏。

采样结果叠加到均值轨迹后再做端点锚定与单调投影，经 `generate_sampled_trajectory()` 输出 96 点 `[(x, y, t_ms), ...]`。

### 5. 评估口径与结果

- **判别器**：输入 8 维运动学特征——`log1p(时长)`、路径比、峰速位置、`log1p(加加速度)`、过冲、曲率、`log1p(微抖动)`、`log1p(峰速/距离)`；小型 MLP（8→16→1）做真假二分类。为避免小样本过拟合，默认使用 **5 折交叉验证 AUC**（`discriminator_auc()`），0.5 表示无法区分。
- **无泄漏**：扰动库构建与生成评估严格排除留出测试集；评估维度全部来自轨迹本身的运动学特征。
- **当前结果**（1178 轮，1060 条库 + 118 条测试）：

| 项目 | 实测 |
|---|---|
| 5 折 CV AUC | 0.474 |
| 同条件多样性（3 次采样） | 47.8 px |
| 峰速位置 / 路径比 / 微抖动 / 加加速度 / 曲率 比值 | 1.00 / 1.00 / 1.04 / 1.00 / 1.03 |
| 端点误差 | 0 px |

历史版本对比见 `models/archive/`：确定性 v1 模型 AUC 0.972（无随机性，多样性约 0px）；770 轮采样版 AUC 0.532、多样性 41.4px、曲率比值 1.22。补充到 1178 轮后曲率与峰速位置偏差也收敛到 1.0 附近。

## 主要接口

脚本默认路径均可直接运行，也可通过参数覆盖：

| 脚本 | 主要参数 | 默认输入 → 输出 |
|---|---|---|
| `collect.py` | `--out --gap --min-points --split-by-click` | 鼠标 → `data/data.jsonl` |
| `game_collect.py` | `--out --goal --port --no-browser --no-stamp` | 页面事件 → `data/game_data_<ts>.{,meta,clean}.jsonl` |
| `merge_data.py` | `--data-dir --clean-out --meta-out` | 各批 `.clean/.meta` → `data/game_data_all.{clean,meta}.jsonl` |
| `baseline.py` | `--data --fit --width --params-out --eval-baseline --demo` | `clean.jsonl` → `params/params.json` |
| `train.py` | `--data --params --out --epochs --patience --kl-weight --eval-sampler --demo` | `game_data_all.clean.jsonl` → `models/model.pt` |
| `model_effect_demo.py` | `--model --port --no-browser` | `models/model.pt` + 数据 → `http://127.0.0.1:8766/` |

`collect.py` 自由采集说明：运行后正常移动鼠标即可，按 Enter 停止；输出同样按 `sid` 分段，可配合 `baseline.py --fit` 使用（非点击任务，缺少目标半径真值）。

## 常见问题

**`ModuleNotFoundError: No module named 'numpy'` / `'torch'`**
用错了解释器。系统里可能有多个 Python，请换用装过依赖的那个，或按「环境要求」先安装依赖。

**端口被占用**
`game_collect.py` 默认 8765，`model_effect_demo.py` 默认 8766，被占用时换 `--port`。Windows 上旧进程未退出时可能继续抢答旧端口的请求，先关闭旧窗口或结束对应 python 进程。

**光标在游戏页消失 / 靶点与鼠标位置对不上**
采集页已设置 `cursor: default`，真实光标可见。坐标对齐依赖页面上报的 DPR 与窗口偏移，请保持浏览器缩放 100%，采集过程中不要移动浏览器窗口；多显示器/缩放场景下采集器已使用虚拟桌面坐标并在 `clean` 数据里保存实际屏幕尺寸，`load_strokes()` 会自动扩展画布。

**训练很慢 / 没有 GPU**
纯 CPU 即可：当前数据量 100 个 epoch 约 1.7 分钟（默认 batch 32）。

**补了数据，指标怎么复现**
按「补充数据后的重训流程」逐步执行；`--eval-sampler` 的测试集划分是确定性的（seed 42），AUC 目标区间 0.40–0.60。

**旧模型还能用吗**
`models/archive/` 保留了 v1 与 770 轮版本，`params/archive/` 保留了旧参数；`model_effect_demo.py --model <路径>` 可加载指定模型。注意模型权重与 `params` 是绑定的（检查点里已保存训练时参数）。

## 数据与隐私

- 只记录鼠标坐标、时间戳、按键事件与目标几何参数；**不录屏、不采集窗口标题或键盘输入内容**。
- 所有采集、训练、演示均在本机完成，不上传任何数据。
- 演示脚本不调用 `SendInput`、不移动真实鼠标、不安装全局钩子。

## 版本记录

| 版本 | 数据 | 主要变化 | 评估 |
|---|---|---|---|
| v1 | 770 轮前 | 确定性残差 TCN + 物理基线 | AUC 0.972（单一模型，无随机性） |
| v2 | 770 轮 | 引入条件残差采样器与时长抖动 | 5 折 CV AUC 0.532，多样性 41.4px，曲率比 1.22 |
| 当前 | 1178 轮（8 批） | 新增 408 轮、重拟合参数、重训模型 | 5 折 CV AUC 0.474，多样性 47.8px，各项指标比 1.00–1.04 |

## License

本项目采用 [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)，完整条款见 [`LICENSE`](LICENSE)。

该许可属于 source-available 自定义许可（非 OSI 开源，GitHub 会归类为 `Other`）：以 MIT 风格授予使用、复制、修改、合并、发布、分发、再许可与销售的权利（覆盖代码、数据、模型权重等成果），仅排除「训练通用 AI 模型后对公众施加不对称研究限制，或对前沿模型进行 VIP 圈层化访问」的机构；相关机构停止相关行为并公开可见地持续 30 天后授权自动恢复。完整定义与安全港以 `LICENSE` 原文为准。
