# 本项目 UniMatch 式实现 vs 官方 UniMatch(遥感)逐条对照(2026-12-09,只读代码,不训练)

来源:本项目 `unimatch/unimatch_train.py`(在 `semi2/semi_train.py` 上只换训练步与未标注数据集)、BTC 配置 `configs/exp/BTC-T.yaml` 与 `models/framework.py`;官方 `UniMatch` commit 0324f3dd 的 `more-scenarios/remote-sensing/unimatch.py`、`configs/whu.yaml`、`dataset/semicd.py`、`model/semseg/deeplabv3plus.py`。
"影响崩溃?"一列只写已有证据能说的话;"未检验"就是未检验。

| 项目 | 本项目(BTC + UniMatch 式) | 官方 UniMatch(遥感) | 影响崩溃? | 证据 |
| --- | --- | --- | --- | --- |
| 双时相差分 | 带符号相减(SubDiff),4 个层级 | 取绝对值,c1 与 c4 两个层级 | 是(本项目内已证) | 本项目换绝对值:WHU 5% 38.72 → 73.80;官方去 .abs() 的反事实在跑(PLAN 12-09 12:40 / 17:58) |
| 特征扰动 | 差分特征(解码器输入)上 Dropout2d p=0.5,单独再解码一次 | 差分特征 c1、c4 上 Dropout2d p=0.5,与干净分支拼在同一次前向里解码 | 是(本项目内) | 去掉特征扰动可避免崩溃(whu/RESULT_DIAG*_CN.md) |
| 第二个强视图 | 有,权重 0.25 + 0.25 | 有,权重 0.25 + 0.25 | 是(本项目内) | 去掉第二个强视图可避免崩溃(同上) |
| 伪标签来源 | 弱视图,训练模式,不带梯度,置信度 max(p, 1−p) ≥ 0.95 | 弱视图,训练模式(与标注批同一次前向),softmax 最大值 ≥ 0.95;CutMix 伙伴的伪标签在 eval 模式下算 | 未检验 | — |
| 固定老师 vs 自训练 | 自训练(老师即当前模型) | 自训练 | 是(本项目内) | 固定老师可避免崩溃(whu/RESULT_DIAG*_CN.md) |
| CutMix 伙伴 | 同一批内滚动一位(roll 1) | 另一个独立加载的未标注批 | 未检验 | — |
| 强增强 | ColorJitter(0.5,0.5,0.5,0.25)p0.8、灰度 p0.2、高斯模糊 p0.5,两时相独立抽取 | ColorJitter 同参数 p0.8、灰度 p0.2、模糊 p0.5,两时相独立 | 基本相同 | — |
| 几何增强 | BTC 配方:上下翻转 0.3、左右翻转 0.3、旋转 ±90° 0.3 | 缩放 0.8–1.2、裁剪 256、左右翻转 0.5 | 未检验 | — |
| 输出与损失 | 单通道 sigmoid;标注:dice(BTC);未标注:带掩码 BCE | 两类 softmax;标注与未标注都是交叉熵,总损失再除以 2 | 未检验 | FixMatch 式用同一损失,未崩溃 |
| 优化器与学习率 | AdamW,base_lr 1e-4,余弦衰减(BTC) | SGD,lr 0.02,动量 0.9,poly 0.9 | 未检验 | 同一优化设置下 FixMatch 式、LEVIR、CDD 都不崩 |
| 批大小与迭代数 | 标注 32 + 未标注 32;约 6000 次迭代(WHU 5% 600 轮) | 8 + 8;80 轮 × 未标注集 / 8(WHU 5% 约 5.6 万次) | 未检验 | 官方迭代数约为本项目 9 倍,取绝对值时不崩 |
| 骨干与解码器 | ResNet-50(ImageNet)/ Swin-T / DINOv2-S + UperNet | ResNet-50(ImageNet)+ DeepLabV3+ | 是(交互作用) | 同一训练步在 Swin-T、DINOv2-S 下不崩(whu/RESULT_DIAG3_CN.md、dino/RESULT_DINO2_CN.md) |
| 选模型 | 最后一轮,测试集只评一次 | 逐轮在测试集上评测,发布最好一轮 | 不影响崩溃,影响报告值 | analysis/protocol/best_vs_last.txt |

## "崩溃有选择性"的证据汇总(放第 5 节开头)
同一份 UniMatch 式训练代码只在一种组合下崩溃:WHU + R50 + 带符号差分 + 特征扰动 + 自训练。以下设定同一代码都不崩:
- 数据集:LEVIR 5%(R50 79.03);CDD 5/10/20/40% 12/12 无漂移(cdd/RESULT_CDD_CN.md)。
- 骨干:WHU 5% Swin-T 78.63;DINOv2-S 78.68(学习率验证集选出,事后)。
- 方法:WHU 5% FixMatch 式 73.65(同一框架、同一优化设置)。
- 机理开关:绝对值差分、固定老师、去掉特征扰动或第二个强视图,任一即可避免(whu/RESULT_DIAG*_CN.md)。
一个与数据集、骨干、差分方式都相关且可被单个开关关掉的现象,很难由普通的实现错误解释;官方代码反事实(只去 .abs())是直接检验。
