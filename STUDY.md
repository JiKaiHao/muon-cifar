# CIFAR-10 上的更新方向实验

新实验用 study.py。旧 train.py 和旧结果仅供复现，旧脚本用测试集选轮次，不和新表混用。
沿用 CIFAR ResNet-18、数据增强、参数分组和 Nesterov。无需 torchvision。
论文中的 RMS 常数 0.2 是尺度约定，所有学习率均为候选值。没有预设赢家。

## 运行

在仓库根目录执行，每次新实验指定新目录。建议先用空闲 GPU 做 smoke。

```bash
python test_muon.py
python test_study.py
python study.py smoke --out runs/smoke
python study.py plan --out runs/search --seeds 0 1
python study.py search --out runs/search --seeds 0 1
python study.py final --out runs/final --selected runs/search/selected.json --seeds 10 11 12
```

- smoke 每方法一批 4 张训练、8 张验证，只检查链路。plan 只打印搜索配置。
- search 默认 8 方法 × 3 学习率 × 上面指定的 2 种子，共 48 次，每次 100 轮。每类固定留出 500 张，split seed 2026，验证无增强。按末轮验证准确率跨种子均值选每种方法的配置，平局取列表靠前者。若最优点在边界，先等预算扩展网格，再锁定方案。不要挑测试集赢家后回头调参。
- final 读取全部入选配置，忽略 CLI 的方法和训练超参，重新初始化，在完整 5 万张上训练相同轮数，每个种子末轮才评估一次测试集。3 种子共 24 次。summary.json 中 accuracy 是比例，std 是样本标准差。每次 final 保留 last.pt。旧实验已看过测试集，报告应披露这一点。
- 给原命令追加 --resume 可复用已完成的配置和种子。中断的单次训练会归档并从头跑，不恢复 epoch。保持代码和数据不变。默认遇到非有限损失即停止，记录失败设置并单独排查。
- 数据默认 data，可传 --data，目录下放 cifar-10-batches-py。无 GPU 时默认 CPU。--workers 0 可排查加载问题。
- 默认 SGD 学习率 0.03/0.1/0.3，AdamW 和各 Muon 组 0.0003/0.001/0.003。辅助 AdamW 基础学习率 --aux-lr 0.001 独立固定，同步 warmup/cosine。SGD 动量 0.9，Muon 0.95，权重衰减沿用各基线实现。主表只声称相同学习率搜索预算，不声称全局最优。
- search 可传 --muon-lrs、--adamw-lrs、--sgd-lrs、--momenta。后者只对 Muon 组做网格。若要先校准共享动量和辅助学习率，在 shape 上用不同 --aux-lr 分目录预实验，固定后再用相同设置重跑所有 Muon 组。该额外预算单独披露。

## 方法和控制变量

B 是动量处理后的信号，Q 是 NS 输出，N 为按每个矩阵自身 RMS 归一化，有极小分母保护。除 shape 外，矩阵更新统一为 0.2 N(H)，零输入返回零。学习率和解耦衰减另算。

| --methods | 定义 |
|---|---|
| sgd / adamw | 全模型常规基线 |
| shape | 旧 Moonlight 形状缩放 0.2 sqrt(max(m,n)) Q |
| rms | H=Q，直接归一化 |
| qr | H 为薄 QR 的 Q，宽矩阵先转置，校正 R 对角符号。小主元对应列屏蔽，无列主元选取，秩亏时结果依赖顺序。使用 PyTorch QR，非手写 Gram–Schmidt |
| fixed | H=(1-lambda)N(Q)+lambda N(B)，lambda=--mix，默认 0.25 |
| adaptive | 同上，lambda=--mix × (1-clip(cos(B,Q),0,1))，逐层逐步计算 |
| momentum | H=B，去掉 NS，仍有 Nesterov 和 RMS 归一化 |
| power | 额外慢速对照，FP32 薄 SVD，非零奇异值取 --alpha 次幂，默认 0.5。数值秩阈值为最大奇异值乘矩阵最大维度乘机器精度。0 为截断极因子，1 近似 momentum |

主表用各自验证集最优配置。机制表另固定同一主学习率、辅助学习率和动量，避免调参混杂。下面的数值仅示范，运行前替换成验证集选定值。

```bash
for k in 1 2 3 5; do
  python study.py search --methods shape rms --ns-steps "$k" --muon-lrs 0.001 --metrics-every 50 --seeds 0 1 --out "runs/ns$k"
done
python study.py search --methods rms qr fixed adaptive momentum --mix 0.25 --muon-lrs 0.001 --metrics-every 50 --seeds 0 1 --out runs/directions
python study.py smoke --methods power --alpha 0.5 --out runs/svd
```

history.jsonl 的 update_rms 在乘学习率和衰减前统计。ortho_residual 先去整体尺度再计算短边 Gram 残差。direction_cos 是最终方向与 B 的余弦。mix_mean 只解释 fixed/adaptive。均为采样矩阵和步的平均。默认诊断关闭，训练计时包含数据加载、首次启动和启用的诊断，不含评估和存盘。QR、SVD 可能慢，准确率与耗时分开报告。

参考 [Moonlight §3.1](https://arxiv.org/abs/2502.16982)、[Muon^p](https://arxiv.org/abs/2606.13867)。固定与动态混合是待验证的实验假设，混合不等于精确幂次。
