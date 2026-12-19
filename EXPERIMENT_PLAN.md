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
