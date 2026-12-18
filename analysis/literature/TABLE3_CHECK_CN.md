# Table III 文献数字核对(2026-12-09,只读,不训练)

来源:5 篇论文的 arXiv 版本原表(版本号见 table3_literature_verified.csv 的 source 列),逐行抄录 47 行(LEVIR / WHU / CDD × 5/10/20/40% 与全量)。
PLAN 中此前引用过的 27 个文献数字,逐一与原表机器比对:全部一致。SemiCD-VL 自称相对 FixMatch 的增益 +2.4(LEVIR)/ +5.3(WHU)也与其表一致。

## 需要注意的 7 点(写 Table III 与相关正文时用)
1. 72.0(LEVIR 5% 纯监督)来自 HSACNet,其骨干是 SAM2 Hiera-T + adapter,不是 ResNet-50。PLAN 11-21 一节把"文献 ResNet50 纯监督基线"写成 61.0–72.0,不准确:ResNet-50 的范围是 61.0–71.8(SemiCD / AdaSemiCD 61.0,SemiCD-VL PSPNet 67.5、DeepLabV3 69.3,GTPC-SSCD 71.8)。
2. "各论文声称增益里最小的 10.2"(11-21 读法 2 的门限 5.1 由它而来)也是 HSACNet 的。只算 ResNet-50 论文,最小自称增益是 GTPC-SSCD 的 11.4(一半为 5.7)。本项目 5% 配对增益 R50 FixMatch +2.15、Swin-T +1.59,两种门限下判定都相同,结论不变;门限不改,只在文中如实写明来源。
3. SemiCD 在 LEVIR 5% 有两个数:原文 72.5;GTPC-SSCD / HSACNet 重跑为 74.2。Table III 引原文,脚注说明。
4. 转抄:AdaSemiCD 的 LEVIR / WHU 纯监督与 AdvEnt、s4GAN、SemiCDNet、RCR 各行与 SemiCD 原文表 1 逐字相同(含全量 77.9 / 85.5);HSACNet 的基线各行与 GTPC-SSCD 表 II 相同。Table III 应引最初出处,避免重复计数。
5. 文献纯监督基线弱且不稳定:GTPC-SSCD 的 WHU 纯监督 41.4 / 55.0 / 49.3 / 65.6(随比例不单调),CDD 5% 49.7;AdaSemiCD 的 LEVIR 全量(77.9)低于其自身 20% / 40% 半监督结果(80.3 / 80.6)。
6. 选模型方式:只有 SemiCD 原文写明"在验证集上选模型、在测试集上报告";SemiCD-VL 与 UniMatch 的代码逐轮在测试集上评测,发布数字为最好一轮(本项目 11-30 19:30 与 12-08 04:10 已核实);AdaSemiCD、GTPC-SSCD、HSACNet 正文未说明。
7. 只核对了 arXiv 版本(SemiCD v3、SemiCD-VL v5、AdaSemiCD v2、GTPC-SSCD v2、HSACNet v2)。若参考文献引正式发表版(如 TGRS),投稿前需再对一次正式版的表格。

## 与本项目强基线并列时可用的值(5%,IoU^c,描述性,划分不同处注明)
- LEVIR(划分同 SemiCD-VL):文献 R50 纯监督 61.0–71.8,最好 83.2(GTPC-SSCD);本项目 R50 纯监督 76.06 / FixMatch 78.21 / UniMatch 式 79.03。
- WHU(划分同 SemiCD-VL):文献 R50 纯监督 41.4–54.1,UniMatch 78.7–80.2,最好 83.0(GTPC-SSCD);本项目 R50 63.66 / 73.65 / 38.72(崩溃),Swin-T 71.95 / 78.03 / 78.63。
- CDD(文献为随机划分,与本项目不同):文献纯监督 49.7 / 60.4,UniMatch 74.8(GTPC-SSCD 表),最好 76.4;本项目 74.37 / 74.80 / 76.24。
