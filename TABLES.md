# CifarNet / CIFAR-10

准确率为百分数，配对差为百分点。均值 ± 样本标准差，时间为训练中位数。

计划模板，破折号表示待测，power 行仅在 --power 时执行。n 为计划种子数。

## 表 1A　原学习率，测试集

| 方法 | LR | n | 普通准确率 | TTA 准确率 | Δ vs Keller | 训练秒 |
|---|---:|---:|---:|---:|---:|---:|
| keller steps=3 | 0.24 | 20 | — | — | — | — |
| rms steps=3 | 0.24 | 20 | — | — | — | — |
| qr | 0.24 | 20 | — | — | — | — |
| fixed steps=3 mix=0.25 | 0.24 | 20 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 0.24 | 20 | — | — | — | — |
| power alpha=0.5 | 0.24 | 20 | — | — | — | — |

## 表 1B　各自选参，测试集

| 方法 | LR | n | 普通准确率 | TTA 准确率 | Δ vs Keller | 训练秒 |
|---|---:|---:|---:|---:|---:|---:|
| keller steps=3 | 待选 | 20 | — | — | — | — |
| rms steps=3 | 待选 | 20 | — | — | — | — |
| qr | 待选 | 20 | — | — | — | — |
| fixed steps=3 mix=0.25 | 待选 | 20 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 待选 | 20 | — | — | — | — |
| sgd | 待选 | 20 | — | — | — | — |
| adamw | 待选 | 20 | — | — | — | — |
| power alpha=0.5 | 待选 | 20 | — | — | — | — |

## 表 2　机制消融，验证集

| 方法 | LR | n | 普通准确率 | TTA 准确率 | Δ vs Keller | 训练秒 |
|---|---:|---:|---:|---:|---:|---:|
| keller steps=1 | 0.24 | 3 | — | — | — | — |
| keller steps=2 | 0.24 | 3 | — | — | — | — |
| keller steps=3 | 0.24 | 3 | — | — | — | — |
| keller steps=4 | 0.24 | 3 | — | — | — | — |
| keller steps=5 | 0.24 | 3 | — | — | — | — |
| keller steps=7 | 0.24 | 3 | — | — | — | — |
| rms steps=1 | 0.24 | 3 | — | — | — | — |
| rms steps=2 | 0.24 | 3 | — | — | — | — |
| rms steps=3 | 0.24 | 3 | — | — | — | — |
| rms steps=4 | 0.24 | 3 | — | — | — | — |
| rms steps=5 | 0.24 | 3 | — | — | — | — |
| rms steps=7 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=0.0 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=0.05 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=0.1 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=0.25 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=0.5 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=0.75 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=1.0 | 0.24 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.1 | 0.24 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 0.24 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.5 | 0.24 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.75 | 0.24 | 3 | — | — | — | — |
| adaptive steps=3 mix=1.0 | 0.24 | 3 | — | — | — | — |
| power alpha=0.0 | 0.24 | 3 | — | — | — | — |
| power alpha=0.25 | 0.24 | 3 | — | — | — | — |
| power alpha=0.5 | 0.24 | 3 | — | — | — | — |
| power alpha=0.75 | 0.24 | 3 | — | — | — | — |
| power alpha=1.0 | 0.24 | 3 | — | — | — | — |

## 附表　学习率搜索，验证集

| 方法 | LR | n | 普通准确率 | TTA 准确率 | Δ vs Keller | 训练秒 |
|---|---:|---:|---:|---:|---:|---:|
| keller steps=3 | 0.12 | 3 | — | — | — | — |
| keller steps=3 | 0.18 | 3 | — | — | — | — |
| keller steps=3 | 0.24 | 3 | — | — | — | — |
| keller steps=3 | 0.3 | 3 | — | — | — | — |
| keller steps=3 | 0.36 | 3 | — | — | — | — |
| rms steps=3 | 0.12 | 3 | — | — | — | — |
| rms steps=3 | 0.18 | 3 | — | — | — | — |
| rms steps=3 | 0.24 | 3 | — | — | — | — |
| rms steps=3 | 0.3 | 3 | — | — | — | — |
| rms steps=3 | 0.36 | 3 | — | — | — | — |
| qr | 0.12 | 3 | — | — | — | — |
| qr | 0.18 | 3 | — | — | — | — |
| qr | 0.24 | 3 | — | — | — | — |
| qr | 0.3 | 3 | — | — | — | — |
| qr | 0.36 | 3 | — | — | — | — |
| fixed steps=3 mix=0.25 | 0.12 | 3 | — | — | — | — |
| fixed steps=3 mix=0.25 | 0.18 | 3 | — | — | — | — |
| fixed steps=3 mix=0.25 | 0.24 | 3 | — | — | — | — |
| fixed steps=3 mix=0.25 | 0.3 | 3 | — | — | — | — |
| fixed steps=3 mix=0.25 | 0.36 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 0.12 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 0.18 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 0.24 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 0.3 | 3 | — | — | — | — |
| adaptive steps=3 mix=0.25 | 0.36 | 3 | — | — | — | — |
| sgd | 1e-05 | 3 | — | — | — | — |
| sgd | 3e-05 | 3 | — | — | — | — |
| sgd | 0.0001 | 3 | — | — | — | — |
| sgd | 0.0003 | 3 | — | — | — | — |
| sgd | 0.001 | 3 | — | — | — | — |
| adamw | 0.0003 | 3 | — | — | — | — |
| adamw | 0.001 | 3 | — | — | — | — |
| adamw | 0.003 | 3 | — | — | — | — |
| adamw | 0.01 | 3 | — | — | — | — |
| adamw | 0.03 | 3 | — | — | — | — |
| power alpha=0.5 | 0.12 | 3 | — | — | — | — |
| power alpha=0.5 | 0.18 | 3 | — | — | — | — |
| power alpha=0.5 | 0.24 | 3 | — | — | — | — |
| power alpha=0.5 | 0.3 | 3 | — | — | — | — |
| power alpha=0.5 | 0.36 | 3 | — | — | — | — |

## 诊断附表　单个验证种子，六层和全部更新等权平均

| 方法 | RMS | 归一化正交残差 | 与动量的余弦 | 混合比例 |
|---|---:|---:|---:|---:|
| keller steps=3 | — | — | — | — |
| rms steps=3 | — | — | — | — |
| qr | — | — | — | — |
| fixed steps=3 mix=0.25 | — | — | — | — |
| adaptive steps=3 mix=0.25 | — | — | — | — |
| power alpha=0.5 | — | — | — | — |
