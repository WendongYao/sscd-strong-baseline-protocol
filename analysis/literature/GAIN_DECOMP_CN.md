# 文献 5% 增益拆解(2026-12-09,描述性,不作判定)

数据:literature/table3_literature_verified.csv(文献原表)、r50/logs/semi_results.csv、whu/logs/main_results.csv、cdd/logs/main_results.csv、semicdvl/logs/repro_results.csv、sonic/logs/sonic_results.csv;LEVIR UniMatch 式 78.97 / 79.01 / 79.12 取自 PLAN 11-23 15:15(未从文件读)。计算结果:literature/gain_decomposition_5pct.csv。

定义(我的取法):文献自称增益 G = 文献方法 − 文献纯监督。
- A 强基线差 = 本项目同配方 R50 纯监督均值 − 文献纯监督;
- B 测试集选轮 = 原样复现测得的"最好一轮 − 最后一轮"均值,只用于已核实按测试集选轮的论文(SemiCD-VL:LEVIR 1.72、WHU 1.12);SemiCD 写明在验证集上选模型,记 0;其余论文未说明,记 0(即 B 可能被低估);
- C 剩余 = G − A − B,即文献方法(去掉选轮偏差后)高出本项目强纯监督的部分。C 里混有架构差异(DeepLabV3+ / PPM vs UperNet)与方法本身,不能全归于半监督。
- 参照:本项目在强基线上实测的半监督增益(最后一轮、同种子配对)。

要点:
- LEVIR:A 占 G 的 0.37–1.31(SemiCD、AdaSemiCD 的 A 甚至超过 G);C 为 −3.6 到 +7.1;本项目实测增益 FixMatch +2.15、UniMatch 式 +2.98。
- CDD(划分不同):A 占 0.92–1.44。
- WHU:A 只占 0.35–0.86;SemiCD-VL 与 GTPC-SSCD 的 C 仍有 17.0 / 19.3,本项目 FixMatch 式实测 +9.99。WHU 上半监督在强基线上仍有大增益,"增益大幅缩小"的主张在 WHU 上不成立,论文中应按数据集分开写。
- 注意:本项目 WHU R50 纯监督 63.66 本身不算很强(Swin-T 71.95);官方 UniMatch WHU 的 B 目前只有 2 次(第 3 次在跑)。
