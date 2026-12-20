# 新平台实验交接 · Muon on CIFAR-10

给下一位执行实验的 AI：先读完本文件，再在仓库根目录执行。主分支可能仍是旧项目，请确认当前分支为 `codex/cifar-muon-study`，存在 `airbench/run.py`。交付真实日志、表格、环境记录和失败分析。不能把模板、CPU 测试、上游报告或旧 ResNet-18 数字当作本次结果。

## 1. 先明确本轮研究问题

基础实现为 [Keller Jordan 的 airbench94_muon.py](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)，许可见 airbench/LICENSE。本地上游副本仅将读取自身代码的 sys.argv[0] 换成 __file__，避免测试时读到其他程序。上游文件直接运行会做 200 次并逐轮查看测试集。本轮使用 `python -m airbench.run`。旧 train.py、study.py、STUDY.md、paper/、历史图表保留作参考。新实验不需要预训练权重。

主问题是近似极分解带来的谱变化是否有利。先看四个预先指定的干预在原始学习率下表现如何，再比较相同搜索预算下的效果。允许负结果。不要预设动态版本最好，也不要声称这些想法均为首创。

| 比较 | 控制与解释 |
|---|---|
| keller 与 rms | 相同 NS 输出，检验有限步 NS 的整体更新幅度是否影响结果 |
| qr 与 rms | 同为理想目标尺度，比较 QR 与近似极分解。QR 近秩亏时会屏蔽小主元，NS 也并非精确正交。更严格的对照是 qr 与 power 的 alpha=0 |
| fixed 与 keller | 保持同一输入下原始 NS 更新的 Frobenius 范数，检验恢复部分动量方向是否有益 |
| adaptive 与 fixed | 相同上限 0.25 时动态比例通常更小。结合表 2 的固定比例曲线和实测均值解释，不能仅凭两行就归因于动态性 |
| power 不同指数 | 可选精确 SVD 对照，查看完全平坦化与保留谱信息的折中。参考 [Muonᵖ](https://arxiv.org/abs/2606.13867) |

## 2. 环境与启动

推荐 Linux 单卡 A100/H100，支持 BF16 的 CUDA GPU，Python 3.11。上游报告使用 PyTorch 2.4.1，可配 torchvision 0.19.1。优先用平台已有兼容 GPU 环境。只需要 torch 和 torchvision 及其依赖。不要用 CPU 结果代替 GPU 计时。新机器无仓库时先执行以下命令。

```bash
git clone --branch codex/cifar-muon-study https://github.com/JiKaiHao/muon-cifar.git
cd muon-cifar
git rev-parse HEAD
nvidia-smi
python -c 'import torch,torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'
python -m unittest -v test_airbench test_study
python test_muon.py
python -m airbench.run plan
```

结果和数据放在平台持久盘。建议在 tmux 或作业调度器内运行，退出网页前确认进程存活。首次会通过 torchvision 下载 CIFAR-10，可先将官方解压目录放在 `$DATA/cifar-10-batches-py`。缓存 train.pt/test.pt 只用本次代码在可信目录生成，避免同名数据污染。默认只跑七种方法，建议先做这个版本。若 GPU 预算允许且希望同时做慢速 SVD，在首次 smoke 前给 FLAGS 数组追加 --power 并全程保留。可先单独在另一目录测 --power 的 smoke 耗时。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
OUT="$PWD/runs/airbench-v1"
DATA="$PWD/cifar10"
mkdir -p "$OUT" "$DATA"
FLAGS=(--out "$OUT" --data "$DATA")
git rev-parse HEAD > "$OUT/git.txt"
nvidia-smi > "$OUT/gpu.txt"
python -m pip freeze > "$OUT/packages.txt"
run_phase() {
  python -u -m airbench.run "$1" "${FLAGS[@]}" 2>&1 | tee -a "$OUT/$1.log"
}
run_phase smoke
```

先看 smoke。每种方法都应完成 176 步并输出有限的普通与 TTA 准确率。先查 Keller 曲线末值是否显著偏离合理分类能力、是否出现约 10% 随机猜测或非有限数。此处只有验证集，训练量更少，不要求等于上游的 94.01%。smoke 含首次编译，不能用于计时表。通过后在同一 shell 继续。

```bash
run_phase search
run_phase ablate
run_phase diagnose
run_phase report
cat "$OUT/search/selected.json"
cat "$OUT/TABLES.md"
```

检查验证结果、搜索边界、缺失和失败后再开始 final。优先按预注册网格报告有限预算结果，边界命中意味着不能声称已找到全局最优。若决定扩展，先在看测试集前固定等预算的新网格、更新 protocol.py、记录理由并换新 OUT 重跑。不得手工改 selected.json。

```bash
run_phase final
run_phase report
cat "$OUT/TABLES.md"
```

## 3. 已冻结的实验协议

CifarNet 从头训练。白化卷积由训练子集前 5000 张估计，偏置前 3 轮训练。三组通道 64/256/256，6 个卷积核由主优化器处理。白化偏置、BN 偏置、分类头使用上游 Nesterov SGD，动量 0.85，偏置 LR 0.053、头 LR 0.67。保留 GPU 数据增强、FP16、BN FP32、求和交叉熵、标签平滑 0.2、线性学习率衰减。主 Muon LR 0.24，动量 0.6，Nesterov，NS 3 步，每次更新前把权重 Frobenius 范数调至行数平方根。不要引入 Moonlight 的 0.2 缩放。普通 SGD 和 AdamW 仅替换这 6 个卷积核的优化器，使用 FP32 主权重，不做 Muon 权重归一化。SGD 动量 0.9、Nesterov、无衰减，AdamW 默认 betas、衰减 0.01。它们是配方对照，不宜据此断言所有 SGD 或 AdamW 都更差。

设 B 是 Nesterov 组合后按输出通道展开的矩阵，Q=NS(B)，u(X)=X/||X||F，k=min(m,n)。所有方法最后都乘对应学习率。代码见 airbench/updates.py。

| 代码 | 更新矩阵 |
|---|---|
| keller | Q；默认编译且非诊断时直接调用上游 Muon |
| rms | sqrt(k) u(Q) |
| qr | 宽矩阵转置后薄 QR，校正 R 对角符号，近零主元置零后转回。使用 torch.linalg.qr，不是手写施密特 |
| fixed | ||Q||F u((1−λ)u(Q)+λu(B))，λ=0.25 |
| adaptive | 同上，逐步逐层 λ=0.25×(1−clip(cos(B,Q),0,1)) |
| power | sqrt(k) u(UΣ^αVᵀ)，数值零奇异值屏蔽，主表 α=0.5。固定混合和幂次变换不是同一公式 |

| 阶段 | 数据与种子 | 默认训练次数 | 含 power |
|---|---|---:|---:|
| smoke | 验证，999 | 7 | 8 |
| search | 验证，0/1/2，每个方法 5 个 LR | 105 | 120 |
| ablate | 验证，0/1/2，独立固定 LR 0.24 | 72 | 87 |
| diagnose | 验证，0，逐步记录 | 5 | 6 |
| final | 测试，100 至 119，固定与调优重复配置复用 | 140–240 | 160–280 |

上表不含短预热。验证按种子 2026 每类留出 500 张，余下 45000 张训练。8 轮、batch 2000、每轮丢尾，共 176 步。完整训练为 50000 张、200 步。每个种子各方法重置模型和随机数。相同种子不保证跨硬件、编译器位级确定性。仅末轮评估普通准确率和上游六视图 TTA，主指标为 TTA。末轮验证 TTA 跨 3 种子均值最高者入选，平局取列表第一项。测试集不选轮次、不调参。旧项目和上游曾使用同一测试集，报告中披露。

- LR 网格：所有 Muon 系 0.12/0.18/0.24/0.30/0.36，SGD 1e-5/3e-5/1e-4/3e-4/1e-3，AdamW 3e-4/1e-3/3e-3/1e-2/3e-2。候选值未在新平台验证。
- 消融：keller 和 rms 各用 NS 1/2/3/4/5/7；fixed 比例 0/0.05/0.1/0.25/0.5/0.75/1；adaptive 上限 0.1/0.25/0.5/0.75/1；可选 power 指数 0/0.25/0.5/0.75/1。fixed=0 应复现 Keller 方向，fixed=1 保留动量方向但仍用 NS 的范数。
- 正式计时同步 CUDA，包含白化、训练及数据增强，排除加载、短预热、末轮评估和存盘。每个进程按方法与 NS 步数预热，少量重编译仍可能发生。plain_s、tta_s 分开记录。上游计时包含最终 TTA，不能直接拿 2.59 秒比较。诊断运行不计入性能表。

## 4. 恢复、检查与交付

- 同一 OUT 每次只运行一个进程。中断后重新设置相同环境和 FLAGS，重跑对应 run_phase。完整 JSON 自动跳过，未完成的单个种子从头训练。环境、源码指纹或选项变化要换 OUT。断开终端后函数需重新定义。
- 若 torch.compile 失败，在新目录全程加 --eager，注明偏离上游。显存不足优先换卡，不悄悄改 batch。出现 NaN/Inf 会停止，保存失败日志、配置和种子，查清原因再继续。不要跳过失败种子或将其填零。不要把计时和不同平台的结果混在一起。
- 每阶段 manifest.json 给出计划。每个配置和种子有独立 JSON。diagnose 的 layer_means 和 step_means 每行依次为更新 RMS、去整体尺度后的短边 Gram 残差、最终方向与 B 的余弦、混合比例。仅 fixed/adaptive 解读最后一列。step_means 可绘制 λ 随训练步数变化图。默认保存指标，不保存模型。
- report 仅汇总已启动的阶段。未完成阶段报错时不要沿用旧 TABLES.md。表 1A 固定 LR，表 1B 各自验证集选参，表 2 验证消融，附表展示完整搜索和诊断。准确率和差值分别以百分数和百分点报告，差值按相同种子相减再求均值和样本标准差，参照同表 Keller。训练时间为中位数。不要把 0.1 个百分点称为 10%。
- 最终交付 `$OUT/TABLES.md`、selected.json、原始 JSON、环境与日志、简短结论及失败说明。检查 final 的 manifest 和所有方法 n=20 后再将真实表格复制到仓库 TABLES.md。保留原始结果在持久盘，Git 仅纳入精简结果和说明，勿上传数据集、环境密钥或整份缓存。报告先描述观察，再解释假设；若差值接近波动，明确证据有限。

## 5. 协议修订 v2（2026-12-19，写于任何测试集运行之前）

v1 按第 3 节原协议在 `runs/airbench-v1` 跑了 smoke、search、ablate、diagnose，只用验证集，没有运行 final。v1 作为预实验保留，不进入结论表。它暴露了下面几个问题，v2 逐条修订，全部决定只依据验证集数据，测试集至此未被查看。

| 问题 | v1 的证据 | v2 的修订 |
|---|---|---|
| 有限性检查误报 | Keller 原配方在第 176 步被判为非有限损失。`scripts/debug_fp16_loss.py` 显示 FP16 求和损失从第 32 步起为 inf，FP64 重算为 1900–2700，logits、梯度、权重全程有限 | `engine.fit` 改为检查末步 logits 和全部权重。训练数值路径未改动 |
| 种子太少 | 3 个种子下 Keller 的 TTA 标准差约 0.06–0.09 个百分点，但配对差的 95% 区间普遍宽于 ±0.3，几乎所有比较无法判定 | search 10 个种子，ablate 20 个，diagnose 3 个，final 50 个（100–149） |
| SGD 网格触边 | 最优值 1e-3 是网格上端，且比 3e-4 高 0.95 个百分点 | SGD 网格整体上移为 3e-4/1e-3/3e-3/1e-2/3e-2 |
| AdamW 网格过粗 | 最优 3e-3，相邻的 1e-3 和 1e-2 分别低 2.0 和 4.4 个百分点，半个数量级的间隔跨过了峰 | AdamW 网格加密为 1e-3/2e-3/3e-3/5e-3/1e-2，仍是 5 个候选 |
| 缺少精确对照 | fixed 和 adaptive 只是“恢复谱信息”的近似手段；qr 与 NS 的比较混入了 NS 不精确这一因素 | 全程加 `--power`：α=0 是精确极因子，α=1 是保留全部奇异值的动量方向，α 在两者之间连续插值 |
| 只有描述统计 | 原表只给配对差的均值和标准差 | `scripts/analyze_airbench.py` 给出配对差的 95% t 区间、配对 t 检验、符号翻转置换检验和表内 Holm 校正 |

预先固定的判定规则：主指标是 TTA 准确率，主比较是表 1A（固定 LR 0.24，测试集）里四个干预和 power 对 Keller 的配对差。最小关注效应 SESOI 取 0.10 个百分点。Holm 校正后 p < 0.05 记为更好或更差；95% 区间完全落在 ±0.10 之内记为等效；其余记为未能判定。表 1B（各自选参）用同一规则，用来检查结论是否依赖学习率。表 2 的消融只在验证集上解释曲线形状。

运行不是逐位可复现的：同一种子在不同阶段、不同代码路径下结果不同（v1 中 Keller 在 search 和 ablate 的三种子均值相差 0.06 个百分点，数学上等价的 fixed mix=0 与 Keller 也不逐位相同）。因此按种子配对只能消去一部分方差。fixed mix=0 对 Keller 的差值在 v2 中当作 A/A 对照报告，用来标定纯噪声下差值的大小。

SGD 和 AdamW 仍只替换 6 个卷积核的优化器，SGD 无权重衰减。它们的结论只限于“这一配方下、这一网格内”。

v2 命令与第 2 节相同，输出目录 `runs/airbench-v2`，全程带 `--power`，GPU 为 A100 的 MIG 3g.20gb 切片（队列原因）。计时只在本目录内部比较，不与上游 2.59 秒比较。

## 6. 确认实验 v3（2026-12-19 18:04 预先登记）

登记时 v2 final 已于 18:04 开始运行，但它的任何结果、日志都还没有被查看；本节内容只依据验证集。

v2 的验证集消融（表 2，20 个种子）给出了三条原协议的测试集阶段无法检验的线索：

- power α=0（精确极因子）对 keller steps=3 的配对差为 +0.18 个百分点，表内 Holm 校正后 p=0.017；
- keller steps=4 对 steps=3 为 +0.14，未校正 p=0.018，校正后不显著；
- 原协议指出 qr 的更严格对照是 power α=0，但二者只在验证集出现，且没有直接配对比较。

原协议的 final 只含 power α=0.5，因此上面三条都没有测试集证据。v3 是针对它们的独立确认，不修改 v2 的任何结果。

- 输出目录 `runs/airbench-v3`，代码在 v2 全部结束后才改动，v2 的代码指纹保持不变。
- search2（验证集，种子 0–9）：对 keller steps=4 和 power α=0 在 0.12/0.18/0.24/0.30/0.36 上选学习率，规则同第 3 节。qr 沿用 v2 选出的 0.18。
- confirm（测试集，种子 200–249，与 v2 final 的 100–149 不重叠）：keller steps=3、keller steps=4、power α=0、qr 各在 0.24 下训练；keller steps=4、power α=0 若选出的学习率不是 0.24，再加各自选参的一组；qr 再加 0.18 一组。
- 主比较三项，固定学习率 0.24，同种子配对，Holm 校正：C1 power α=0 − keller steps=3；C2 keller steps=4 − keller steps=3；C3 qr − power α=0。判定规则和 SESOI（0.10 个百分点）同第 5 节。选参后的同三项比较作为次要结果，另成一族。
- 无论结果方向如何都报告。若 C1、C2 在测试集上不成立，结论写为“验证集上的优势未能复现”。

## 7. 独立复现 v4（2026-12-19 20:21 登记，写于看到 v3 结果之后、v4 任何结果之前）

v3 的 C1（power α=0 − keller steps=3，固定学习率 0.24，测试集，50 个种子）为 +0.049 个百分点，95% 区间 [−0.009, +0.106]：既不显著，区间上界又略超过 SESOI，按第 5 节规则记为未能判定。这是本研究的核心比较，值得单独再做一次。

直接给 v3 追加种子再合并检验属于看到结果后的可选停止，会抬高假阳性率。因此 v4 设计为一次独立复现：

- 输出目录 `runs/airbench-v4`，阶段 confirm2，只有 keller steps=3 和 power α=0 两组，学习率 0.24，测试集。
- 种子 250–399 共 150 个，此前任何阶段都没有用过。样本量按 v3 观测到的配对差标准差约 0.20 估计，区间半宽约 0.033 个百分点，足以在真实差值不超过约 0.065 时判定等效。
- 主分析只用 v4 自身的 150 个种子，单项比较，不做多重校正，判定规则同第 5 节。v3 与 v4 合并的 200 个种子只作为描述性汇总报告，不用于判定。
- 样本量固定为 150，不再追加。
