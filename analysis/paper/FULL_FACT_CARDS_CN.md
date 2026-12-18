# 全文事实卡片（Section I–VI）

规则：每段四项：[目的] 短语；[图表] 编号；[数字] 数值 + `numbers.csv` 键名；[红线] 不可越过的边界。不含正文句子。
数值四舍五入到两位；以重跑 `1_paper_export.bat` 后的 `out/numbers.csv` 为准。键名中 `iou.` 可换作 `prec.` / `rec.` / `f1.` 取其他指标。
`*_val` 键 = 机理诊断，验证集评测、1–2 个种子，只进补充材料或括注。

---

## I. 引言

### I-1 文献自报增益
- [目的] SSCD 低标注增益的文献量级
- [图表] Table II；Fig. 1(a)
- [数字] LEVIR 5% 自报 G：SemiCD 11.5、SemiCD-VL 12.6、AdaSemiCD 16.7、GTPC-SSCD 11.4、CutMix-CD 12.8（`lit.levir.<paper>.r5.claimed_gain`）；范围 11.4–16.7
- [红线] 不评价文献结果“错误”；只陈述协议差异；文献值为 arXiv / 接受稿版本，正式版未核

### I-2 三个协议问题
- [目的] 弱纯监督基线；单次运行；逐轮在测试集选模
- [图表] Fig. 1(a)(c)；Table II；Table VI
- [数字] 文献 R50 纯监督 LEVIR 5%：61.0–71.8（`lit.levir.*.r5.lit_sup`）；本项目 76.06（`iou.levir.R50.signed.sup.r5`）；WHU 5% 文献 41.4–54.1，本项目 63.66（`iou.whu.R50.signed.sup.r5`）；官方 UniMatch 发布日志最好−最后最大 7.91（`published_um.whu.PSPNet.r20.best_minus_last`）
- [红线] “单次运行”只针对文中可核实的论文；SemiCD 写明在验证集选模（B = 0），不能归入测试集选轮

### I-3 本文做法
- [目的] 实验规模与协议一览
- [图表] Table I；Table III；Table IV
- [数字] 5 个数据集；2 个通用方法（FixMatch 式、UniMatch 式）；2 个移植（CutMix-CD、BTC+VL）；3 个官方原样复现（UniMatch、SemiCD-VL、CutMix-CD）；种子 42/43/44；约 6,000 次迭代；最后一轮、测试一次；事前写定判据
- [红线] “约 6,000”实为 5,500–6,052（日志）；新数据集只有 10% 一个比例

### I-4 主张（三点）
- [目的] 增益来源；依数据集的收益与翻转；崩溃与选轮掩盖
- [图表] Fig. 1(a)(b)(c)
- [数字] (A+B)/G > 0.5：9/11（`lit.count_AB_share_gt_half`）；UM−FM：LEVIR R50 5% +0.82、CDD 5% +1.44、WHU R50 5% −34.93（`paired.<ds>.R50.r5.um-fm.iou`）；官方去 .abs() WHU：最好 71.92、最后 41.69（`official_um.whu.signed.r5.best/last`）
- [红线] 不说“SSCD 无效”；不说“UniMatch 有缺陷”；崩溃只在特定组合出现（见 V）

### I-5 贡献
- [目的] 4 条贡献，与 Fig. 1 三联图对应
- [图表] Fig. 1
- [数字] 同 I-4
- [红线] 不称“首个”除非检索核实；与 BTC（监督 CD 再审视）、UniMatch V2（DINOv2 强编码器）的区别须点名

---

## II. 相关工作

### II-A SSCD 方法
- [目的] 方法谱系：对抗 / 一致性 / 伪标签 / 视觉语言
- [图表] Table II
- [数字] 纳入拆解的 6 篇：SemiCD、SemiCD-VL、AdaSemiCD、GTPC-SSCD、HSACNet（非 R50，仅参照）、CutMix-CD；另 C2F-SemiCD、LGTC 仅列名
- [红线] HSACNet 为 SAM2 Hiera-T，不进 R50 比较；AdaSemiCD 的 LEVIR/WHU 纯监督行与 SemiCD Table 1 完全相同（`table3_literature_verified.csv` 注记）——只陈述“相同”，不推断原因

### II-B 再审视与评测类工作
- [目的] 与已有再审视的区别
- [图表] Table II（UniMatch V2 行）
- [数字] UniMatch V2，LEVIR 5%：DINOv2-S 纯标注 78.1 → 82.1；DINOv2-B 79.5 → 83.3；WHU 20% 79.5 → 86.1、40% 82.6 → 87.6（`lit.levir.UniMatchV2.*`、`lit.whu.UniMatchV2.*`）
- [红线] UniMatch V2 只读了 arXiv v2 Table 14，TPAMI 版未核；不说其“未选轮”，只说“未说明”；BTC、Oliver 等（NeurIPS 2018）、ICML 2025 再审视（题目待定位）引用均待核

### II-C 自训练确认偏差
- [目的] 漂移现象的已知背景
- [图表] —
- [数字] —
- [红线] 引用待核（伪标签确认偏差的原始文献）；不把 WHU 现象直接等同于一般确认偏差，V 节有选择性证据

---

## III. 实验协议（数字详见 `SECTION_III_IV_SKELETON_CN.md`，此处只列卡片）

### III-A 数据集与划分
- [目的] 规模、变化类型、标注子集变化占比、划分来源
- [图表] Table I
- [数字] WHU 5% 标注子集变化占比 1.69%（`prior.whu_semi5`）；WHU 20% 4.44%（`prior.whu_semi20`）；LEVIR 5% 4.30%（`prior.levir_semi5`）；CDD 5% 12.00%（`prior.cdd_semi5`）
- [红线] WHU 漂移不能归因于“变化稀疏”（WHU 20% 4.44% > LEVIR 5% 4.30%，WHU 20% 仍崩溃）

### III-B 强基线
- [目的] 纯监督强、半监督绝对值低于官方实现，二者分开交代
- [图表] Table III；Table IV 下
- [数字] WHU 5% 纯监督 63.66 > 文献 R50 41.4–54.1；官方 UniMatch 最后 79.24（`official_um.whu.abs.r5.last`）、SemiCD-VL 最后 80.73（`official_semicdvl.whu.r5.last`）> 本项目半监督 73.65–75.74（`iou.whu.R50.signed.fm.r5`、`iou.whu.R50.abs.fm.r5`）；Swin-T UM 78.63（`iou.whu.Swin-T.signed.um.r5`）
- [红线] 解码器、优化器、批大小、迭代数（约 5.6 万 vs 6,000）差异只并列，未消融，不下因果结论

### III-C 至 III-G
- [目的] 方法实现、预算、统计判据、上限定义、事前写定
- [图表] S1、S3
- [数字] FixMatch 式代价 2.25–2.41×、UniMatch 式 3.90–4.29×（`table_S3_training_cost.csv`）；判据：3 个差同号且 |均值| > sd 之和
- [红线] 判据为描述性规则，不是显著性检验，不写 p 值

---

## IV. 强基线上的半监督增益（数字详见骨架文件）

### IV-A 主结果
- [目的] 增益量级与数据集依赖
- [图表] Table III；Fig. 1(b)
- [数字] FM−Sup：LEVIR R50 +2.15/+1.41/+1.08/+0.55；WHU R50 +9.99/+16.17/+3.44/+2.81；CDD +0.42/−0.20/−1.27/−1.90；CLCD +11.31；GVLM +1.06（`paired.<ds>.R50.r<ra>.fm-sup.iou`）
- [红线] CDD 20/40% FixMatch 式低于纯监督只是本配方下的结果，不推广到“半监督有害”

### IV-B 文献增益拆解
- [目的] 文献增益中强基线差 A 与选轮 B 的份额
- [图表] Table II
- [数字] (A+B)/G > 0.5：9/11；A 范围 4.26–24.67；CutMix-CD LEVIR：A 10.65、G 12.80、(A+B)/G 0.83（`lit.levir.CutMix-CD.r5.*`）；例外 GTPC-SSCD LEVIR 0.37、SemiCD-VL WHU 0.39
- [红线] A 为不同实现之间的差，不是“文献作者的错误”；CutMix-CD 无 WHU 域内结果，不补；B 只计测试集选轮（CutMix-CD 代码在验证集选轮，B = 0）

### IV-C 排序翻转
- [目的] UniMatch 式与 FixMatch 式孰优随数据集而变
- [图表] Table III（UM vs FM 列）；Fig. 1(b)
- [数字] UM−FM：LEVIR R50 5/10/20% +0.82/+0.56/+0.36；CDD +1.44/+1.41/+1.57/+1.50；WHU R50 −34.93/−8.49/−55.44/−4.32（`paired.<ds>.R50.r<ra>.um-fm.iou`）；Swin-T 两数据集与 CLCD、GVLM 不可分辨
- [红线] 不说“UniMatch 式在 WHU 一律更差”——Swin-T WHU +0.60 不可分辨（`paired.whu.Swin-T.r5.um-fm.iou`）

### IV-D 近期路线
- [目的] 专用方法移植到强基线后的位置；原样复现能否达到论文值
- [图表] Table IV
- [数字] CutMix-CD 移植：LEVIR −0.58 对 FM（`paired.levir.R50.r5.cutmixcd-fm.iou`）；WHU −10.25 对 FM、−0.26 对 Sup；BTC+VL：LEVIR −0.00、WHU +0.25 对 FM；官方 CutMix-CD LEVIR 验证集选轮 75.49 对论文 78.21；SemiCD-VL 官方最好 81.59 / 81.86 对论文 81.9 / 81.8
- [红线] 移植有两处差异（PLAN 12-14 12:30），结论写作“移植版”；CutMix-CD 官方未复现仅指本机 3 次重跑

### IV-E 可提升空间
- [目的] H 是上界而非预测量
- [图表] Fig. 2；S6
- [数字] 最大份额 0.57（WHU 10%）；CutMix-CD 移植 WHU：H 25.23、增益 −0.26（`H.whu.R50.r5`、`paired.whu.R50.r5.cutmixcd-sup.iou`）；无预训练 LEVIR 20%：H 7.62、增益 +0.27 不可分辨
- [红线] “描述性”；不拟合回归、不给预测公式；GVLM 未能检验 D2

---

## V. WHU 上的失效模式与选轮协议

### V-A 现象：UniMatch 式在 WHU R50 上的误报漂移
- [目的] 崩溃的量级、指标特征与伪标签轨迹
- [图表] Table III（WHU 行）；Fig. 3(a)；Fig. 6
- [数字]
  - WHU 5% UM：IoU 38.72、精确率 41.31、召回 86.13（`iou/prec/rec.whu.R50.signed.um.r5`）；20%：IoU 24.41、精确率 24.94（`...um.r20`）
  - 伪正类占比：5% 首轮 3.19% → 末 3 轮 9.79%（9.45–10.07）（`plpos.whu_r50_um_r5.first/last3`）；标注子集 1.69%
  - 20%：4.86% → 18.55%（15.57–21.22）（`plpos.whu_r50_um_r20.*`）；标注子集 4.44%
  - 对照不漂移：WHU 5% FM 2.61 → 3.56；Swin-T UM 3.26 → 3.81；LEVIR UM 4.67 → 4.73；CDD UM 10.88 → 10.84（`plpos.whu_r50_fm_r5.*`、`plpos.whu_t_um_r5.*`、`plpos.um_fin_r5.*`、`plpos.cdd_r50_um_r5.*`）
  - WHU 10% / 40% UM：6.32% / 6.51% 末 3 轮，IoU 68.28 / 78.09（`plpos.whu_r50_um_r10/r40.last3`）
  - Fig. 6 模型：UM 误报像素为纯监督的 16.96 倍（`fig6.um_over_sup_fp`）；Fig. 6 为单次重训模型，IoU 65.29 / 74.03 / 40.31（`fig6.*.iou_pooled`）
- [红线] 不归因于变化稀疏；不说“自训练普遍漂移”（FM、Swin-T、LEVIR、CDD 不漂移）；Fig. 6 数字是单个重训模型，不与 Table III 三种子均值混用

### V-B 机理：差分算子与训练部件
- [目的] 带符号差分 × UniMatch 式是崩溃组合；abs 差分、固定老师、去特征扰动各自可避免，去第二强视图仅部分缓解
- [图表] Table V 上；Fig. 4；Fig. 3(b)
- [数字]
  - 算子反转（配对）：Sup −3.68、FM +2.09、UM +35.09（`paired.whu.R50.r5.supabs-supsigned / fmabs-fmsigned / umabs-umsigned.iou`）
  - 修复后仍劣：UMabs − FMabs −1.93（lower）；UMabs − FMsigned +0.16（不可分辨）
  - 固定老师：72.24、精确率 94.82；对 FM −1.41（lower）；老师本身 68.77（`iou.whu.R50.signed.um_fixed_teacher.r5`、`...fixed_teacher_itself.r5`、`paired.whu.R50.r5.um_fixed_teacher-fm.iou`）
  - 被接受伪正类精确率（p ≥ 0.95，种子 42）：R50 UM 88.91 → 78.31 → 57.70 → 31.96 → 21.88（第 25/100/200/300/600 轮）；Swin-T UM 92.17–95.17；R50 纯监督 86.72–95.54（`diag3.whu_d3_*.ep*.acc_pos_prec`）
  - 补充（验证集）：去特征扰动 73.97（n = 1）；去第二强视图 50.60、精确率 55.38（n = 1）；完整 UM 41.79（n = 2）（`iou.whu.R50.signed.um_nofp/um_single/um.r5.diag2_val`）
- [红线] 去第二强视图只是“部分缓解”（验证集 50.60），不能写“避免”；诊断为验证集、1–2 种子，只作补充；“交互作用”只在本框架内成立

### V-C 排除实现错误：官方代码反事实
- [目的] 官方 UniMatch 只去 .abs() 也在 WHU 上崩溃
- [图表] Table V 下；Fig. 5(a)
- [数字] WHU 去 abs：最好 71.92 ± 4.53、最后 41.69 ± 30.73；逐次最后 15.73 / 33.72 / 75.62，最好轮次 9 / 23 / 65（`official_um.whu.signed.r5.rep*.last/best_epoch`）；保留 abs：80.84 / 79.24；LEVIR 去 abs：81.95 / 81.83 不崩溃
- [红线] 3 次中 2 次崩溃、1 次稳定（75.62）——写“可复现但非必然”；官方配置（DeepLabV3+、5.6 万次迭代）下崩溃不能推出“与迭代数无关”

### V-D 边界
- [目的] 哪些方法漂移、哪些不漂移
- [图表] Table IV 上；Table V 上（CutMix-CD 行）；Fig. 5(b)
- [数字]
  - CutMix-CD 移植 WHU：精确率 72.56 ± 4.78；逐种子 73.55 / 76.77 / 67.36（`prec.whu.R50.signed.cutmixcd.r5`）
  - 不漂移：FM 91.61、BTC+VL 91.29（`prec.whu.R50.signed.fm.r5`、`...btc_vl.r5`）
  - CutMix-CD 官方 LEVIR 验证集精确率：第 0–59 轮最高 91.71 / 92.45 / 90.24 → 末轮 84.00 / 81.89 / 80.49（`official_cutmixcd.levir.r5.rep*.val_prec_*`）
  - 微实验 ①（CutMix-CD 移植 + |f1−f2|，12-16 完成，读法见 PLAN 12-16 17:40）：IoU 68.27 ± 3.38、精确率 79.62 ± 3.90（逐种子 82.73 / 80.90 / 75.25）（`iou/prec.whu.R50.abs.cutmixcd.r5`）
  - 读法 1：对带符号 CutMix-CD +4.87，不可分辨（`paired.whu.R50.r5.cutmixcdabs-cutmixcdsigned.iou`）；读法 2：对 abs 纯监督 +8.29 高于、对 abs FixMatch 式 −7.46 低于（`paired.whu.R50.r5.cmabs-supabs/cmabs-fmabs.iou`）；读法 3：漂移“不确定”（0.75–0.83，未到 0.85、未低于 0.70）；读法 4：两种写定结论都不成立，如实描述
- [红线] 不能写“CutMix-CD 的漂移源于带符号差分”，也不能写“漂移不依赖差分方式”（读法 4 两者都不成立）；可写：改用 |f1−f2| 后三个种子 IoU、精确率都上升但配对判据不可分辨，且仍劣于同差分 FixMatch 式；CutMix-CD 无特征扰动，带符号时精确率 67.36–76.77 已低于 FixMatch 式，可作为“精确率下降不限于特征扰动”的事实陈述，但不作机制结论；CutMix-CD 官方精确率下降是验证集、LEVIR，不等同 WHU 崩溃；s42 两次中断后续跑（resumes 2），须在 S1 披露

### V-E 选轮如何抬高与掩盖
- [目的] 逐轮测试集选模的抬高量；崩溃被报告为正常量级
- [图表] Table VI；Fig. 1(c)；Fig. 5(a)
- [数字] 官方稳定：UniMatch 0.81（LEVIR）/ 1.60（WHU）、SemiCD-VL 1.72 / 1.12、CutMix-CD 3.14（验证集选轮，测试集评）（`official_*.best_minus_last`）；官方发布 PSPNet WHU 5% 6.00、20% 7.91（`published_um.whu.PSPNet.r5/r20.best_minus_last`）；去 abs WHU 30.23（`official_um.whu.signed.r5.best_minus_last`）
- [红线] PSPNet 日志是作者发布的单次运行；不推断作者论文表中报的是哪一轮；CutMix-CD 的 3.14 属验证集选轮，不归入“测试集选轮”

### V-F 早期预警
- [目的] 训练中段可预警崩溃
- [图表] S5
- [数字] 前瞻：崩溃 1/1 报警、正常 0/27 误报（`s5.prospective.collapse_warned`、`s5.prospective.normal_false_alarms`）；其中 12 次（CDD 20/40%）在首次前瞻计数（0/15）之后完成（`s5.prospective.normal_after_first_tally`）；中间结局 4 次（`s5.prospective.middle`）；回顾 9/10、0/60（PLAN 原分析，脚本未复算）
- [红线] 前瞻只有 1 次崩溃，检验力有限；不称“可靠预测器”

---

## VI. 讨论、准则与结论

### VI-A Table VII 五条准则
| # | 准则要点 | 支撑 | 效应量（键） | 违背后果 |
|---|---|---|---|---|
| 1 | 同编码器、充分调优的纯监督基线并报告 | Table II；Fig. 1(a) | A 4.26–24.67；(A+B)/G > 0.5 9/11（`lit.count_AB_share_gt_half`） | 增益被高估 |
| 2 | 固定选轮（最后一轮或验证集），禁止逐轮测试集 | Table VI；Fig. 1(c)；Fig. 5 | 0.11–3.14（官方稳定）；6.00 / 7.91（发布日志）；30.23（去 abs） | 抬高 0.8–7.9；崩溃被掩盖 |
| 3 | 多数据集 | Table III；Fig. 1(b) | UM−FM：+0.36…+1.57（LEVIR、CDD）对 −4.32…−55.44（WHU） | 排序结论翻转 |
| 4 | 多种子 + 配对判据 | Table IV | CutMix-CD WHU 对 Sup：−0.42 / +3.04 / −3.41（`paired.whu.R50.r5.cutmixcd-sup.iou`） | 单种子可得 +3.04 或 −3.41 |
| 5 | 报告同配方 100% 上限与 H，并同报精确率 / 召回 | Table III；Fig. 2；Table V | H 2.33–28.29（`H.*`）；崩溃时精确率 41.31、召回 86.13 | 增益无参照；IoU 掩盖误报型失效 |
- [红线] 准则来自本文 5 个数据集、R50 / Swin-T；不称“充分必要”；第 5 条“同报精确率”是否独立成条待定

### VI-B 局限
- [目的] 主动交代边界
- [图表] S2；Table I；Table IV
- [数字]
  - 编码器：R50、Swin-T；DINOv2-S 只作探针：配置 2 FM 79.07、UM 78.68；配置 1 失败 36.45 / 43.22 / 54.67（`iou.whu.DINOv2-S.signed.*.r5[.dino_cfg1]`）；学习率事后在验证集选定
  - WHU 半监督绝对值低于官方：73.65–75.74 对 79.24 / 80.73
  - 移植存在两处差异
  - 新数据集只有 10%
  - 跨比例跨机器：WHU 10% 纯监督 Colab 60.60 对本机 60.73 ± 4.13，差 +0.13 不可分辨（`paired.whu.R50.r10.sup_local-sup_colab.iou`）
  - Swin-T LEVIR 10–40% 无逐次 CSV，未入表
- [红线] 不说“结论适用于基础模型编码器”；UniMatch V2 的结论未在本协议下检验

### VI-C 结论
- [目的] 与 I-4 三点逐一对应，加协议建议
- [图表] —
- [数字] 只复用 I-4、IV、V 已出现的数字，不引入新数
- [红线] 不新增主张；“应当”只针对评测协议，不针对方法设计
