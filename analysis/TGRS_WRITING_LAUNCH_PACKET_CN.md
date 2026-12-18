# TGRS 写作启动包：核查、主张压力测试、图表蓝图与微实验评估

日期：2026-12-16。对标：BTC（"Be the Change You Want to See: Revisiting Remote Sensing Change Detection Practices"，TGRS 2025）。

**纪律**：本文件所有数字都由脚本从仓库文件读出（路径标在每节）。没有用记忆或估算填数。指标默认为测试集变化类 IoU（×100），最后一轮模型，种子 42/43/44；例外处单独注明。

**本次新导出的核查表**（都在 `analysis/launch_packet/`）：
- `checkA_unimatch_official_traj.csv`：官方 UniMatch 12 次运行的逐轮测试 IoU 汇总
- `checkA_cutmix_official_val.csv`：CutMix-CD 官方 3 次运行的逐轮验证集指标
- `checkB_whu5_2x2.csv`：WHU 5% 的 2×2 表与固定老师
- `ranking_um_vs_fm.csv`：16 个设定上 UniMatch 式与 FixMatch 式的配对判定

---

## 零、先看这里：核查中发现的 4 个需要修正之处

1. **“方法排序翻转”的方向此前写错了。**
   - 规划文档第 4 节 C 和 12-16 的总结文档都写成“CDD 上 UniMatch 式更好，LEVIR / WHU 上 FixMatch 式更好”。
   - 按配对判据重算后（`ranking_um_vs_fm.csv`）：
     - R50 LEVIR 5/10/20%、CDD 全部 4 个比例：UniMatch 式**优于** FixMatch 式；
     - **只有 WHU（R50，4 个比例）** FixMatch 式更好；
     - LEVIR 40%、Swin-T（LEVIR / WHU 5%）、CLCD、GVLM：不可分辨。
   - 正确表述：“UniMatch 式在 LEVIR 与 CDD 上优于 FixMatch 式，在 WHU 上劣于它”。两份文档会一并更正。
2. **“变化稀疏”不能作为 WHU 的解释。**
   - WHU 5% 标注子集的变化占比是 0.0169，确实低。
   - 但崩溃最严重的 WHU 20%，标注子集占比 0.0444，和 LEVIR 5%（0.0430）一样。
   - 整个训练集上，WHU 0.0430、LEVIR 0.0459 也几乎相同（`priors.json`）。
   - 主张里应只写“在 WHU 上”，不加“变化稀疏”。
3. **WHU 上我们的强基线不算强。**
   - 官方 UniMatch（DeepLabV3+ R50，绝对值差分，原样）在 WHU 5% 最后一轮是 79.24 ± 1.27；SemiCD-VL 官方原样最后一轮是 80.73。
   - 本项目 BTC-R50：FixMatch 式 73.65，UniMatch 式（绝对值差分）73.80。
   - 审稿人可能据此质疑“强基线”的说法。正文要主动说明：在 WHU 上，BTC-R50 配方弱于官方 DeepLabV3+ 配方；Swin-T（78.63）才接近它们。
4. **UniMatch V2（TPAMI 2025）仓库里没有收录，必须补进相关工作和 Table II。**
   - 它的 LEVIR 5% 纯监督（DINOv2-S）是 78.1，UniMatch V2 是 82.1（+4.0）。
   - 这和我们的论点同向：强编码器下纯监督本身很高。
   - 但它在强基线上仍报告了 +4.0 的增益，大于我们 R50 的 +2–3。

---

## 任务一：四项零 GPU 核查

### 核查 A：选轮协议是否掩盖后期退化——数字已齐，可以写

**A1. 官方 UniMatch（Sonic A100，80 轮，每轮都在测试集上评估）**

来源：`sonic/logs/remote/um_{official,signed}_{levir5,whu5}_rep{1,2,3}.log`

| 设定 | 最好一轮 IoU（所在轮次） | 最后一轮 IoU | 最好 − 最后 | 均值：最好 / 最后 / 差 |
|---|---|---|---|---|
| 原样 abs，LEVIR 5% | 80.81 (51) / 80.87 (52) / 79.94 (43) | 80.40 / 79.96 / 78.84 | 0.41 / 0.91 / 1.10 | 80.54 ± 0.52 / 79.73 ± 0.80 / 0.81 |
| 原样 abs，WHU 5% | 80.26 (62) / 81.91 (46) / 80.34 (50) | 79.13 / 80.56 / 78.03 | 1.13 / 1.35 / 2.31 | 80.84 ± 0.93 / 79.24 ± 1.27 / 1.60 |
| 去 `.abs()`，LEVIR 5% | 81.85 (71) / 82.00 (72) / 81.99 (77) | 81.60 / 81.91 / 81.99 | 0.25 / 0.09 / 0.00 | 81.95 ± 0.08 / 81.83 ± 0.21 / 0.11 |
| **去 `.abs()`，WHU 5%** | **67.53 (9) / 71.64 (23) / 76.58 (65)** | **15.73 / 33.72 / 75.62** | **51.80 / 37.92 / 0.96** | **71.92 ± 4.53 / 41.69 ± 30.73 / 30.23** |

- 去 `.abs()` 的 WHU 第 1、2 次：峰值出现得很早（第 9 / 23 轮）。若按“最好一轮”报告，均值是 71.92 ± 4.53，看起来只是“略差”；实际最后一轮崩到 41.69。
- 中途轨迹（第 10 / 20 / 40 / 60 轮的 IoU）：
  - 第 1 次：36.97 / 8.85 / 15.93 / 15.16
  - 第 2 次：58.36 / 69.31 / 33.90 / 34.01
  - 第 3 次：29.51 / 69.75 / 74.11 / 75.98（没有崩溃）
- UniMatch 日志不记精确率和正类比例，只记 Unchanged IoU 和 OA。崩溃的两次，从最好一轮到最后一轮：
  - Unchanged IoU：98.38 → 96.59，98.67 → 97.20
  - OA：98.44 → 96.61，98.72 → 97.24
  - 背景被吃掉，与误报增多一致。
- **补充证据：UniMatch 官方仓库自己发布的训练日志**（`analysis/protocol/best_vs_last.txt`，逐轮测试 IoU）：
  - WHU PSPNet 5%：最好 77.49（第 36 轮）→ 最后 71.49，差 6.00；
  - WHU PSPNet 20%：82.93（第 32 轮）→ 75.02，差 7.91；
  - DeepLabV3+ 16 个设定平均差 0.82（最大 2.68）；PSPNet 平均 2.57（最大 7.91）。
  - 这说明作者自己发布的结果里就存在“峰值后退化、报告峰值”的情况。

**A2. 本项目 BTC-R50 UniMatch 式（带符号差分）WHU 5% 与 20%**

- **训练中途没有测试或验证指标。** 生产脚本按协议在训练中不做任何评估，只在最后一轮测一次测试集。所以“早中期是否曾达到较高 IoU”无法用 IoU 回答，只能用下面两类过程量。
- **训练日志里的伪标签正类比例 pl_pos**（`whu/logs/main.log`；WHU 5% 标注子集的变化占比为 0.0169）：
  - 种子 42：0.033（第 25 轮）→ 0.049（100）→ 0.080（300）→ 0.109（500）→ 0.096（600）
  - 种子 43：0.033 → 0.042 → 0.089 → 0.116 → 0.084
  - 种子 44：0.030 → 0.039 → 0.080 → 0.089 → 0.090
  - 最终测试精确率 41.31 ± 2.87。
  - 对照 Swin-T 的 UniMatch 式：全程 0.031–0.048，不漂移。
- **诊断运行 f3**（PLAN 11-27 04:40）：验证集划分，种子 42，在固定的 256 对无标注块上测量。
  - 被接受的伪正类的精确率：0.889（第 25 轮）→ 0.783（100）→ 0.577（200）→ 0.320（300）→ 0.219（600）。
  - 被接受的伪正类占比：0.025 → 0.133，而真实变化占比是 0.032。
  - Swin-T（f4）同期：0.952 → 0.927，保持稳定。
  - 结论：**早期伪标签是好的（约 0.89），退化发生在第 100–300 轮**。这能支撑“先正常、后雪崩”，但依据是伪标签质量，不是测试 IoU。
- **WHU 20%**（Colab，`colabcli3/results/job_remote_whu_r50_{r20a,b1}.log`；标注子集变化占比 0.0444）：
  - pl_pos 单调上升：种子 42 为 0.045（第 10 轮）→ 0.096（50）→ 0.167（100）→ 0.186（158）；种子 44 为 0.048 → 0.107 → 0.176 → 0.218。
  - 最终测试精确率 0.227 / 0.291 / 0.230，IoU 22.27 / 28.44 / 22.51。

**A3. CutMix-CD**

- **官方原样，LEVIR 5%**（`cutmix/logs/official_rep*.log`，逐轮验证集指标）：
  - 验证集 F1 最好的一轮是第 53 / 54 / 50 轮，即第二阶段开始后的第 4 / 5 / 1 轮。当时验证集 IoU / 精确率为 77.96 / 90.0、76.23 / 88.8、74.72 / 88.5。
  - 到第 99 轮：74.12 / 84.0、70.82 / 81.9、70.93 / 80.5；召回率基本不变（85.7–86.3 → 84.0–86.3）。
  - 测试集：best.pth 77.07 / 76.20 / 73.21（精确率 0.895 / 0.891 / 0.872）→ latest.pth 74.91 / 71.50 / 70.66（精确率 0.851 / 0.824 / 0.812）。
- **移植版，WHU 5%**：训练中同样不评估。
  - pl_pos：0.028–0.032（第 75 轮）→ 0.045–0.054（第 200 轮）→ 0.043–0.046（第 600 轮）；WHU 5% 标注子集变化占比为 0.0169。
  - 最终测试精确率 0.736 / 0.768 / 0.674。

**A 的结论：能否构成统一证据表？**
- **可以，但要分清两种证据。**
  - 有逐轮 IoU 或验证集指标的（官方 UniMatch 带符号 WHU、UniMatch 官方发布日志、CutMix-CD 官方）：直接说明“报告最好一轮会截掉后期退化”。
  - 本项目生产运行（BTC-R50 UniMatch 式、CutMix-CD 移植）：只有伪标签过程量，只能说明“漂移发生在训练中后期”。
- **措辞要收窄**：可以说“逐轮取最优会把后期崩溃报告为正常量级的结果”（最好一轮均值 71.92 对最后一轮 41.69）。不要说“精确率退化被掩盖”——UniMatch 日志里没有精确率；精确率证据只来自 CutMix-CD。

### 核查 B：WHU 5% 的 2×2 表——四格齐备

来源：`whu/logs/main_results.csv`、`whu/logs/confirm_results.csv`；汇总在 `checkB_whu5_2x2.csv`。全部为 BTC-R50，600 轮 × 9 次迭代，本机。

| 格子 | IoU 各种子 | IoU 均值 ± sd | F1 | 精确率 | 召回率 |
|---|---|---|---|---|---|
| 纯监督，带符号 | 64.82 / 63.50 / 62.67 | 63.66 ± 1.08 | 77.79 ± 0.81 | 91.90 ± 0.27 | 67.45 ± 1.12 |
| 纯监督，绝对值 | 59.40 / 61.92 / 58.64 | 59.99 ± 1.71 | 74.98 ± 1.33 | 92.07 ± 0.36 | 63.25 ± 1.79 |
| FixMatch 式，带符号 | 73.04 / 73.98 / 73.92 | 73.65 ± 0.53 | 84.82 ± 0.35 | 91.61 ± 1.03 | 78.99 ± 1.36 |
| FixMatch 式，绝对值 | 76.30 / 75.44 / 75.46 | **75.74 ± 0.49** | 86.19 ± 0.32 | 91.08 ± 1.62 | 81.82 ± 0.74 |
| UniMatch 式，带符号 | 41.14 / 36.24 / 38.78 | **38.72 ± 2.45** | 55.79 ± 2.55 | 41.31 ± 2.87 | 86.13 ± 0.34 |
| UniMatch 式，绝对值 | 73.61 / 74.10 / 73.71 | **73.80 ± 0.26** | 84.93 ± 0.17 | 85.88 ± 0.94 | 84.01 ± 0.99 |
| UniMatch 式，带符号 + 固定老师（Swin-T 纯监督，68.77 ± 0.73） | 72.00 / 72.25 / 72.46 | 72.24 ± 0.23 | 83.88 ± 0.16 | 94.82 ± 0.37 | 75.20 ± 0.48 |

**配对判据**（3 个差同号且均值大于两组标准差之和）：

| 比较 | 逐种子差 | 均值 | 两组 sd 之和 | 判定 |
|---|---|---|---|---|
| UniMatch 式绝对值 − FixMatch 式绝对值 | −2.69 / −1.35 / −1.75 | −1.93 | 0.74 | **劣于** |
| UniMatch 式绝对值 − FixMatch 式带符号 | +0.57 / +0.11 / −0.21 | +0.16 | 0.79 | 不可分辨 |
| FixMatch 式：绝对值 − 带符号 | +3.26 / +1.46 / +1.54 | +2.09 | 1.02 | 绝对值更好 |
| 纯监督：绝对值 − 带符号 | −5.42 / −1.58 / −4.03 | −3.68 | 2.80 | 绝对值更差 |
| 固定老师 − FixMatch 式带符号 | −1.04 / −1.73 / −1.46 | −1.41 | 0.76 | 劣于 |

**闭环论断核实**：“改用绝对值差分消除崩溃（73.80）后，UniMatch 式在 WHU 5% 上依然不优于 FixMatch 式”——**成立，而且更强**：在同为绝对值差分的条件下，UniMatch 式**劣于** FixMatch 式（−1.93）。另外，绝对值差分让纯监督变差（−3.68），却让 FixMatch 式变好（+2.09）。这一交互需要写明，否则审稿人会问“为什么不全用绝对值差分”。

**官方 UniMatch 的 {原样 abs, 去 `.abs()`} × {WHU, LEVIR}**：最好一轮和最后一轮的均值 ± sd 见 A1 表，四格齐备。

### 核查 C：主表反常点与补充实验规格

**C1. 为什么 WHU 10% 纯监督（60.60）低于 5%（63.66）**

| 设定 | 各种子 IoU | 均值 | 轮数 × 每轮迭代 | 总迭代 | 标注对数 | 标注子集变化占比 | 精确率 / 召回率 |
|---|---|---|---|---|---|---|---|
| WHU 5%（本机） | 64.82 / 63.50 / 62.67 | 63.66 | 600 × 9 | 5,400 | 297 | 0.0169 | 0.92 / 0.67 |
| WHU 10%（Colab L4） | 61.90 / 59.49 / 60.41 | 60.60 | 316 × 18 | 5,688 | 594 | 0.0302 | 0.92 / 0.64 |
| WHU 10%（本机重跑 X1） | 61.71 / 56.19 / 64.27 | 60.73（sd 4.04） | 316 × 18 | 5,688 | 594 | 0.0302 | 0.92 / 0.64 |

来源：`whu/logs/main_results.csv`、`colabcli*/results/results_whu_r50_*.csv`、`extra/logs/extra_results.csv`、`analysis/collapse_warning/priors.json`。

建议写法（事实）：两个比例的迭代预算相同（约 5.4k–5.7k 次），精确率也相同（0.92），差距全部来自召回率。这一结果在两台机器上复现（差 +0.13），10% 的种子间波动很大（本机 sd 4.04）。文献中的纯监督在 WHU 上同样随比例不单调（GTPC-SSCD：41.4 / 55.0 / 49.3 / 65.6，`TABLE3_CHECK_CN.md` 第 5 点）。不要给出“10% 标注子集更难”之类的因果解释，我们没有检验过。

**C2. BTC+VL 与 DINOv2-S 的规格**

| 项目 | 种子 | 数据集 | 各方法均值 ± sd | 配对差 | 判定 |
|---|---|---|---|---|---|
| BTC+VL（SemiCD-VL 的 VLM 伪标签辅助头，加在 FixMatch 式上） | 42 / 43 / 44 | LEVIR 5% | 78.21 ± 0.03（精确率约 0.91） | 对 FixMatch 式：−0.07 / +0.04 / +0.02，均值 −0.00；对纯监督 +2.15 | 与 FixMatch 式不可分辨 |
| 同上 | 42 / 43 / 44 | WHU 5% | 73.89 ± 0.42（精确率 0.91–0.92） | 对 FixMatch 式：+0.54 / +0.39 / −0.19，均值 +0.25；对纯监督 +10.23 | 与 FixMatch 式不可分辨 |
| DINOv2-S 探针（主干学习率 1e-5，事后在验证集上选定） | 42 / 43 / 44 | WHU 5% | 纯监督 64.95 ± 2.96，FixMatch 式 79.07 ± 0.32，UniMatch 式 78.68 ± 0.58 | UniMatch − FixMatch：−1.28 / +0.34 / −0.22（不可分辨）；FixMatch − 纯监督：+17.22 / +14.40 / +10.73 | 未见崩溃 |
| DINOv2-S 第一组配置（默认学习率，已在测试集上跑过） | 42 / 43 / 44 | WHU 5% | 纯监督 36.45，FixMatch 式 43.22，UniMatch 式 54.67 | — | 配置失败，必须在补充材料中如实披露 |

来源：`semicdvl/btc_vl/logs/results.csv`、`dino/logs/dino_results.csv`、`dino/logs/dino2_results.csv`、`dino/logs/gate_readout.txt`。

**判断：**
- **BTC+VL 可以从“其他补充”提升到正文，和 CutMix-CD 并列**。规格相同（同机、同基线、3 种子 × 2 数据集、事前判据），而且同时有 SemiCD-VL 官方原样复现作对照（LEVIR 3 次、WHU 3 次）。
- 边界要写清：BTC+VL 只移植了 SemiCD-VL 的核心，即 VLM 伪标签辅助头，用其发布的伪标签，加在 FixMatch 式之上。它不是完整的 SemiCD-VL（官方用 DeepLabV3+），所以它的对照组是 FixMatch 式，不是纯监督。
- DINOv2-S 留在补充材料和讨论部分。两组配置都要报告。

### 核查 D：文献版本与指标完备性

**D1. 文献版本**

| 文献 | 当前核对的版本 | 正式版 | 状态 |
|---|---|---|---|
| SemiCD（Bandara & Patel） | arXiv 2204.08454v3 | — | 只核对了 arXiv |
| SemiCD-VL（Li 等，TGRS） | arXiv 2405.04788v5 | IEEE Xplore | 需核对正式版 |
| AdaSemiCD（Ran 等，TGRS 2025） | arXiv 2411.07758v2 | IEEE Xplore | 需核对正式版 |
| GTPC-SSCD（Xing 等） | arXiv 2411.18880v2 | 未确认 | 需查是否已正式发表 |
| HSACNet（Xu 等） | arXiv 2504.13428v2 | 未确认 | 需查 |
| CutMix-CD（Shu 等，TGRS 2025） | PolyU 机构库的作者接受稿（Table I：纯监督 65.41，CutMix-CD 78.21） | IEEE Xplore | 需对 Xplore 版 |
| **UniMatch V2**（Yang 等，TPAMI 2025） | **仓库未收录**；本次读了 arXiv 2410.10777v2 的 Table 14 | TPAMI | **需补入 Table II 与相关工作** |

- 以上 8 行在 `table3_literature_verified.csv` 中**一行也没有对齐正式发表版**，投稿前必须补做。
- UniMatch V2 Table 14（arXiv v2，变化类 IoU，DPT 解码器）：
  - LEVIR 5%：纯监督 DINOv2-S 78.1 → UniMatch V2 82.1；DINOv2-B 79.5 → 83.3。
  - WHU 只报告了 20% 和 40%：DINOv2-S 79.5 → 86.1、82.6 → 87.6。
  - 论文写明在变化检测上用学生网络自己生成伪标签。表格没有说明报告的是哪一轮。

**D2. 各部分能否直接导出 IoU / F1 / 精确率 / 召回率（均值 ± sd）**

| 部分 | IoU | F1 | 精确率 | 召回率 | 说明 |
|---|---|---|---|---|---|
| 主表 177 次（本项目脚本） | ✓ | ✓ | ✓ | ✓ | 原始结果 CSV 四项都有；`table2_iou_f1.csv` 只汇总了 IoU 和 F1，导出脚本需加两列 |
| CLCD / GVLM | ✓ | ✓ | ✓ | ✓ | `newds/logs/{main,full}_results.csv` |
| CutMix-CD 移植 | ✓ | ✓ | ✓ | ✓ | `cutmix/logs/port_results.csv` |
| CutMix-CD 官方 | ✓ | ✓ | ✓ | ✓ | `official_results.csv`，官方输出只到 4 位有效数字 |
| 官方 UniMatch / SemiCD-VL 原样 | ✓ | 可推导 | ✗ | ✗ | 日志只有变化类 IoU 和 OA。单类 F1 = 2·IoU / (1 + IoU) 可严格换算；精确率、召回率无法得到 |
| LEVIR R50 UniMatch 式 5% | ✓ | ✓ | ✓ | ✓ | 在 `unimatch/logs/main_results.csv`（`um_fin_r5_s4*`）。`GAIN_DECOMP_CN.md` 注明“未从文件读”，但文件其实存在，导出时改为从此文件读 |

---

## 任务二：拟定主张逐句压力测试

拟定主张按语义拆成 9 句。每句先列有张力的数字，再给修正建议。

| # | 拟定措辞 | 与数据的张力 | 修正建议 |
|---|---|---|---|
| 1 | “在相同骨干与调优充分的强基线上” | 文献用 DeepLabV3+ / PSPNet / FCN 解码器，我们用 UperNet，只有编码器（ResNet-50）相同；WHU 上 BTC-R50 弱于官方 DeepLabV3+ 配方（零-3） | 改为“在同为 ResNet-50 编码器、调优充分的强基线上” |
| 2 | “文献中…的大部分表观增益可归因于较弱的纯监督基线与逐轮选模的评测协议” | 10 个“论文 × 数据集”组合中，(A + B) / G > 0.5 的有 8 个（LEVIR：SemiCD 1.31、AdaSemiCD 0.90、SemiCD-VL 0.67、**GTPC-SSCD 0.37**；WHU：SemiCD 0.86、AdaSemiCD 0.77、GTPC-SSCD 0.54、**SemiCD-VL 0.39**；CDD 1.44、0.92）。逐轮选模（B）只在 SemiCD-VL 上核实过：1.72 / 1.12，占比很小 | “10 个论文×数据集组合中有 8 个，自报增益的一半以上可由更强的同编码器纯监督解释；逐轮选模在已核实的官方实现中再贡献 0.8–1.7 点”。不要把“大部分”归于选轮 |
| 3 | “强基线之上的真实半监督收益高度取决于数据集的可提升空间与变化类型” | **可提升空间**：CDD 5% 的 H = 19.27，但 FixMatch 式增益只有 +0.42；CutMix-CD 在 H = 25.23 的 WHU 上没有增益；干预检验在 LEVIR 上未命中。**变化类型**：LEVIR 与 WHU 同为建筑变化，结果却完全相反，说明不由变化类型决定 | 改为“取决于数据集（LEVIR、CDD 上为 −1.9 至 +3.0 点，WHU 低比例与 CLCD 上仍有 10–16 点），受可提升空间约束（≤ 0.57 H）但不能由其预测”；删去“变化类型” |
| 4 | “不仅通用一致性方法的优劣排序随数据集翻转” | 成立，但方向要写对：UniMatch 式在 LEVIR（5/10/20%）和 CDD（4 个比例）上更好，在 WHU（R50，4 个比例）上更差，其余不可分辨（零-1） | 保留，并写明方向和设定数 |
| 5 | “近期的专用混合样本特征约束方法（CutMix-CD）与外部视觉语言伪标签（SemiCD-VL）也均未能稳定超越简单的图像级一致性（FixMatch 式）” | CutMix-CD 移植：LEVIR −0.58、WHU −10.25，均为**劣于**，比“未能超越”更强。BTC+VL：−0.00、+0.25，不可分辨。但官方 SemiCD-VL 原样在 WHU 最后一轮 80.73，**高于**我们的 FixMatch 式 73.65（解码器和配方都不同） | 改为“移植到同一强基线后，CutMix-CD 劣于 FixMatch 式，SemiCD-VL 的视觉语言伪标签与 FixMatch 式不可分辨”，并限定为“在同一强基线上” |
| 6 | “在变化稀疏的 WHU 数据集上，自训练易发生误报漂移” | “变化稀疏”被 WHU 20% 推翻（零-2）。“自训练易”也过宽：FixMatch 式（精确率 91.6）和 BTC+VL（0.91）在 WHU 上不漂移 | 改为“在 WHU 上，UniMatch 式与 CutMix-CD 出现误报漂移（精确率 41.3、67–77），而 FixMatch 式不出现” |
| 7 | “带符号特征差分与 CNN 特征扰动耦合时会在自训练回路中触发灾难性崩溃” | 只在 5% 和 20% 是灾难性的（38.72、24.41）；10% 为 68.28，40% 为 78.09，比纯监督低 1.5。UniMatch 式比 FixMatch 式多的不只是特征扰动，还有双强视图。“CNN”与 Swin-T、DINOv2 不崩一致。官方实现去 `.abs()` 后 3 次中 2 次崩溃 | 改为“BTC 所用的带符号差分与 UniMatch 式（特征扰动 + 双强视图）结合时，在 WHU 5% 与 20% 上触发崩溃（官方实现去掉 .abs() 后 3 次中 2 次复现）”。不要写“监督变化检测中常用的” |
| 8 | “（即便改用绝对值差分消除崩溃，特征扰动仍无额外收益）” | 成立且更强：绝对值条件下 UniMatch 式 73.80 劣于 FixMatch 式 75.74（−1.93）。但只限 WHU：在 LEVIR、CDD 上 UniMatch 式更好 | 改为“…在 WHU 5% 上仍劣于同样用绝对值差分的 FixMatch 式（73.80 vs 75.74）” |
| 9 | “而逐轮取最优的选模协议不仅虚增了稳态增益，还会截断并掩盖自训练后期的精确率退化” | “虚增”：最好 − 最后为 0.81（UniMatch LEVIR）、1.60（UniMatch WHU）、1.72 / 1.12（SemiCD-VL）、3.14（CutMix-CD，按验证集选）。“掩盖”：官方 UniMatch 带符号 WHU，最好 71.92、最后 41.69。“精确率”：UniMatch 日志里没有，只有 CutMix-CD 的精确率证据 | 改为“逐轮取最优把报告值抬高 0.8–3.1 点；在自训练崩溃时，它会把最后一轮的 41.69 报告成 71.92” |
| 10 | “因此，半监督变化检测必须在同骨干强基线、多类型地学数据集、汇报全监督上限与固定选轮协议下进行评测” | 方向成立；“必须”是规范性措辞，在 TGRS 偏强；漏了“多种子” | 改“必须”为“应当”，并补上“多种子” |

### 修正后的主张（建议版）

> 在同为 ResNet-50 编码器、调优充分的强基线上，文献所报的半监督变化检测增益有很大一部分可由更强的纯监督基线解释（10 个论文×数据集组合中 8 个超过一半），逐轮选模在已核实的官方实现中再抬高 0.8–1.7 点；强基线之上仍有的收益取决于数据集（LEVIR、CDD 上为 −1.9 至 +3.0 点，WHU 低比例与 CLCD 上仍有 10–16 点），受同配方全监督上限约束但不能由其预测。两种通用一致性方法的优劣随数据集翻转（UniMatch 式在 LEVIR、CDD 上更好，在 WHU 上更差）；移植到同一强基线后，近期的专用方法 CutMix-CD 劣于 FixMatch 式，SemiCD-VL 的视觉语言伪标签与其不可分辨。在 WHU 上，带符号差分与 UniMatch 式的组合在自训练中触发误报崩溃（官方实现去掉 .abs() 后复现），改用绝对值差分可消除崩溃，但仍劣于同差分的 FixMatch 式；逐轮取最优会把这种崩溃报告为正常量级的结果（最后一轮 41.69 被报成 71.92）。因此，半监督变化检测应在同编码器强基线、多数据集、多种子、报告全监督上限并固定选轮的协议下评测。

图 1、摘要、引言最后一段都从这一版提炼，不必逐字使用。

---

## 任务三：图表蓝图与章节提纲

### 表格（正文 7 张，补充材料 6 张）

| 编号 | 表名 | 一句话结论 | 行 × 列 | 数据来源 | 就绪 |
|---|---|---|---|---|---|
| Table I | 数据集与划分 | 5 个数据集、4 类变化，划分全部公开 | 行：LEVIR、WHU、CDD、CLCD、GVLM；列：总对数、训练/验证/测试、各比例标注对数、标注子集变化占比、划分来源 | `analysis/collapse_warning/priors.json`、`newds/logs/build.log`、`cdd/splits/`、`whu/whu_build.py` | 数据齐，需要一个汇总脚本（90%） |
| Table II | 文献弱基线与 5% 增益拆解 | 文献自报增益的很大一部分来自弱纯监督 | 行：论文 × 数据集（10 行）+ UniMatch V2 参照行；列：编码器、文献纯监督、文献方法、自报增益 G、A（强基线差）、B（选轮）、(A+B)/G、本项目纯监督与 FixMatch / UniMatch 式增益 | `analysis/literature/gain_decomposition_5pct.csv`、`table3_literature_verified.csv`，加 UniMatch V2 Table 14 | 正式版未核对、UniMatch V2 未入库（70%） |
| Table III | 强基线主表 | 增益小且依数据集而定，排序会翻转 | 行：数据集 × 比例 × 骨干（R50 16 行 + Swin-T 2 行 + CLCD / GVLM 2 行）；列：纯监督、FixMatch 式、UniMatch 式（IoU 均值 ± sd，配对判定标记）、100% 上限、H | `analysis/tables/table2_iou_f1.csv`、`gain_by_setting.csv`、`newds/logs/*`、`analysis/launch_packet/ranking_um_vs_fm.csv` | 95%：脚本要并入 CLCD / GVLM 与判定标记 |
| Table IV | 近期路线：移植与原样复现 | 专用方法移植到强基线后不超过 FixMatch 式；原样复现也达不到论文值 | 上半部分为移植（LEVIR / WHU 5%）：行为 FixMatch 式、CutMix-CD、BTC+VL；列为 IoU ± sd、对纯监督与对 FixMatch 式的配对差和判定。下半部分为原样复现（LEVIR / WHU 5%）：行为 UniMatch、SemiCD-VL、CutMix-CD；列为论文值、最好一轮、最后一轮、选轮依据 | `cutmix/port_readout.csv`、`cutmix/logs/official_results.csv`、`semicdvl/btc_vl/logs/results.csv`、`semicdvl/logs/repro_results.csv`、`sonic/logs/sonic_results.csv` | 100% |
| Table V | WHU 5% 崩溃机理 | 带符号差分 × UniMatch 式是崩溃组合；绝对值差分可修复但不超过 FixMatch 式 | 上部为 2×2 加纯监督两行、固定老师一行：IoU、F1、精确率、召回率（± sd）。下部为官方 UniMatch {abs, 去 abs} × {WHU, LEVIR}：最好 / 最后 | `analysis/launch_packet/checkB_whu5_2x2.csv`、`checkA_unimatch_official_traj.csv` | 100% |
| Table VI | 选轮协议偏差 | 报最好一轮会抬高数字，并在崩溃时掩盖崩溃 | 行：UniMatch 官方发布日志（16 行，可压到 4 行）、本项目重跑的 UniMatch abs / 去 abs、SemiCD-VL、CutMix-CD；列：最好、轮次、最后、差、选轮所用集合（测试 / 验证） | `analysis/protocol/best_vs_last.txt`、`checkA_*.csv`、`semicdvl/logs/repro_results.csv`、`sonic/logs/sonic_results.csv`、`cutmix/logs/official_results.csv` | 100% |
| Table VII | SSCD 实验设计与评测准则（5 条） | 供社区复用 | 行：准则；列：准则、证据（表或图）、效应大小、违背时的后果 | 由上述各表汇总 | 文字待写，数据齐 |
| S1 | 事前判据与偏离记录 | — | 时间、内容、影响 | `PLAN_CN.md` | 需摘编 |
| S2 | DINOv2-S 探针（两组配置） | — | — | `dino/logs/*` | 100% |
| S3 | 训练代价 | FixMatch 式约 2.3 倍、UniMatch 式约 4 倍于纯监督 | — | `analysis/tables/training_cost.csv` | 100% |
| S4 | 全部设定的 F1 / 精确率 / 召回率 | — | — | 各结果 CSV | 需扩展导出脚本 |
| S5 | 早期预警 | 回顾 9/10 命中、0/60 误报；前瞻 1/1、0/15 | — | `analysis/collapse_warning/*` | 100% |
| S6 | 增益与可提升空间：干预检验与样本外检验 | 只作描述 | — | `analysis/gain_law/*` | 100% |

### 图（正文 7 张）

| 编号 | 图名 / 要传达的信息 | 子图、坐标轴与数据 | 状态 |
|---|---|---|---|
| Fig. 1（开篇图） | 一眼看懂三件事：弱基线虚高、选轮偏差、依数据集翻转与崩溃 | (a) LEVIR 5% IoU 阶梯：文献纯监督区间 61.0–71.8 → 本项目强纯监督 76.06 → 文献半监督区间 72.5–83.2 → 本项目 FixMatch 式 78.21 / UniMatch 式 79.03，标出“弱基线差”和“真实增益”两段（`gain_decomposition_5pct.csv`）。(b) 官方 UniMatch WHU 5% 逐轮测试 IoU：abs 3 条与去 abs 3 条，标出最好一轮与最后一轮（`sonic/logs/remote/um_*whu5*.log`）。(c) 5 个数据集最低比例下 FixMatch 式与 UniMatch 式相对纯监督的配对增益（误差棒），WHU 的 UniMatch 式落到负区（`table2_iou_f1.csv`、`newds`） | 数据齐，待画 |
| Fig. 2 | 增益与可提升空间：上界而非预测量 | 横轴 H、纵轴 FixMatch 式增益，画 `gain_by_setting.csv` 中全部有上限的设定、CLCD / GVLM 与 CutMix-CD 两点，叠加 0.57 H 线 | 已有 `fm_gain_vs_headroom.png`，需加 CLCD / GVLM / CutMix-CD 重画 |
| Fig. 3 | WHU 上的漂移过程 | (a) pl_pos 对训练进度（e/T）：WHU 5% R50 UniMatch 式 3 条、WHU 20% 3 条、Swin-T 3 条、LEVIR / CDD UniMatch 式各 1 条参照，并画出标注子集变化占比的水平线；(b) f3 / f4 诊断中被接受伪正类的精确率 | `whu/logs/main.log`、`colabcli3/results/*.log`、`cdd/logs/main.log`、`whu/logs/diag3_measure.jsonl`；需写提取脚本 |
| Fig. 4 | 机理拆分 | 2×2 分组柱（WHU 5%，IoU 和精确率）+ 固定老师 + 纯监督两条水平线 | `checkB_whu5_2x2.csv`，待画 |
| Fig. 5 | 选轮如何掩盖崩溃 | (a) 官方 UniMatch 去 abs WHU 逐轮 IoU，标出最好与最后；(b) CutMix-CD 官方逐轮验证集精确率与 IoU，标出第 50 轮阶段切换和最好一轮 | `checkA_*.csv`，待画 |
| Fig. 6 | 定性图 | 已完成（原规划中的 Fig. 7） | `whu/fig7/fig7_whu_qualitative.png` |
| Fig. 7 | 准则汇总（对标 BTC Fig. 4） | 每行一条准则加效应条 | 待设计 |

早期预警的散点图放进补充材料 S5。

### 章节提纲（Section I–VI，只列要点，不写正文）

**I. 引言**
- 第 1 段：SSCD 的价值；文献增益大（LEVIR 5% 自报 11.4–16.7 点）。
- 第 2 段：三个问题——基线弱（文献 R50 纯监督 61.0–71.8）、单次运行、逐轮在测试集上选模；BTC 已为监督变化检测指出类似问题。
- 第 3 段：本文做法——同编码器强基线、5 个数据集、3 种方法家族加 3 个官方原样复现、3 种子、事前判据、最后一轮。
- 第 4 段：主张（建议版，压缩为 3 句）。
- 第 5 段：4 条贡献，配 Fig. 1。
- 要回答审稿人：为什么需要这篇文章，与 BTC、UniMatch V2 有何不同。

**II. 相关工作**
- A. SSCD 方法：SemiCD、SemiCD-VL、AdaSemiCD、GTPC-SSCD、HSACNet、CutMix-CD、C2F-SemiCD、LGTC。
- B. 再审视与评测类工作：BTC、Oliver 等（NeurIPS 2018）、UniMatch V2（重点写：它在 DINOv2 上也看到纯监督很强，但仍报告 +4.0，且未说明选轮）、ICML 2025 那篇基础模型时代的 SSL 再审视。
- C. 自训练的确认偏差。

**III. 实验协议**（篇幅要足）
- A. 数据集与划分：Table I；划分来源和公开方式。
- B. 强基线：BTC 配方，R50 与 Swin-T；为什么不用 Swin-B + Cityscapes 预训练（计算量、与文献同编码器）；主动交代 WHU 上 BTC-R50 弱于官方 DeepLabV3+ 配方。
- C. 方法实现：FixMatch 式、UniMatch 式；两个移植（CutMix-CD、BTC+VL）与官方实现的差异表（`analysis/mechanism/IMPL_DIFF_CN.md`、PLAN 12-14 12:30）。
- D. 训练预算：约 6,000 次迭代规则、最后一轮、测试集只测一次。
- E. 统计判据：配对，3 个差同号且均值大于 sd 之和。
- F. 上限与可提升空间的定义。
- G. 事前写定与偏离记录（S1）。
- 要回答审稿人：结果可不可信、能不能复现。

**IV. 强基线上的半监督增益**
- A. 主结果：Table III。
- B. 与文献对照及增益拆解：Table II，含 UniMatch V2 行。
- C. 排序翻转：UniMatch 式在 LEVIR、CDD 上更好，在 WHU 上更差。
- D. 近期路线：Table IV。
- E. 可提升空间是上界而非预测量：Fig. 2；干预检验和样本外检验各用一句话交代，细节放 S6（措辞：“描述性”）。
- 要回答审稿人：增益到底剩多少、为什么不同数据集结论不同。

**V. WHU 上的失效模式与评测协议**
- A. 现象：Table III 的 WHU 行，Fig. 3。
- B. 机理：Table V，Fig. 4。
- C. 排除实现错误：官方代码反事实（Table V 下部）。
- D. 边界：CutMix-CD 没有特征扰动也部分漂移，FixMatch 式不漂移。
- E. 选轮如何抬高和掩盖：Table VI，Fig. 5。
- F. 早期预警：一段话，写“回顾 9/10 命中、0/60 误报；前瞻 1/1、0/15，检验力有限”，细节放 S5。
- 定性图 Fig. 6 放在本节末尾。
- 要回答审稿人：是不是 bug、能不能推广、和协议有什么关系。

**VI. 讨论、准则与结论**
- A. 5 条准则：Table VII，Fig. 7。
- B. 局限：
  - 编码器只到 R50 / Swin-T；DINOv2-S 只是探针，学习率是事后在验证集上选的，第一组配置失败，均在 S2 披露；UniMatch V2 的结论尚需在本协议下检验。
  - WHU 上基线偏弱。
  - 移植存在两处差异。
  - 新数据集只有 10% 一个比例。
  - 同一比例内同机，跨比例跨机器（X1 核对 +0.13）。
- C. 结论。

**弱证据放哪里、用什么措辞**

| 证据 | 位置 | 措辞 |
|---|---|---|
| 早期预警 | V-F 一段 + S5 | “0 误报”，前瞻只有 1 次崩溃，检验力有限 |
| DINOv2-S 探针 | VI-B + S2 | 探针性质，学习率事后选定，两组配置都报 |
| 无预训练干预 | IV-E 一句 + S6 | “规律未能外推，只作描述” |
| CutMix-CD 移植 | IV-D | 写明两处移植差异，并以原样复现作对照 |

---

## 任务四：两项可选微实验的成本评估（未启动）

| 实验 | 是否需要 | 改动量 | 本机 GPU 耗时 | 事前判据建议 |
|---|---|---|---|---|
| ① WHU 5% 移植版 CutMix-CD 改用绝对值差分，R50，种子 42/43/44 | 可选，最高优先级 | 新建 `cutmix/cutmix_abs_run.sh`：复制 `cutmix_run.sh` 中的移植部分，只把配置生成改为绝对值差分（同 `whu/whu_confirm.sh` 的 r50abs 分支：`SubDiff → SubAbsDiff`，`config_tag BTC-R50ABS`）；标签 `cm_btc_r50abs_whu_r5_s{42,43,44}`；`cutmixcd_btc.py` 不改。约 15 行 | 约 4.3 小时（已完成的 WHU 移植 3 次分别用了 4,986 / 5,114 / 5,181 秒）；冒烟约 5 分钟 | (1) 绝对值 CutMix-CD − 带符号 CutMix-CD（63.40）：配对判据；(2) 对绝对值纯监督（59.99）与绝对值 FixMatch 式（75.74）：有无可测增益、优于 / 劣于 / 不可分辨；(3) 精确率 3 个种子都 ≥ 0.85 记“漂移消失”，任一 < 0.70 记“仍漂移”，其余记“不确定”。解读时注意绝对值差分本身就让纯监督低 3.68 |
| ② WHU 5% FixMatch 式 + 绝对值差分 | **已完成**（75.74 ± 0.49，`whu/logs/confirm_results.csv`） | 无 | 0 | — |
| ③ CLCD / GVLM 10% 补 Swin-T，3 种子 | 可选，次高 | 新建 `newds/nd_swin_run.sh`：复制 `nd_run.sh`，配置生成去掉 R50 替换（直接用 BTC-T.yaml），标签前缀 `nd_t_`；约 10 行 | 按本机 Swin-T / R50 用时比（WHU 5%：每种子三方法 5.14 h vs 3.89 h，约 1.32 倍）推算：三方法加 100% 上限约 37 小时；只跑纯监督、FixMatch 式和上限约 20 小时 | 同 PLAN 12-11 13:40 的读法（配对判据、UniMatch 式是否崩溃、D1 / D2 两条描述），骨干换成 Swin-T |

**启动方式（批准后才写脚本和按钮）**：同前几次，写成 `.bat` 按钮，你双击后在 WSL 里执行 `bash .../cutmix/cutmix_abs_run.sh` 或 `bash .../newds/nd_swin_run.sh`；运行前先在 PLAN 中写定约定。

**建议**：①值得做，约 4 小时，能直接决定贡献 3 的写法（漂移是否同样源于带符号差分）。③的投入产出比偏低，除非审稿人明确要求，可以先不做。

---

## 附：本次核查用到的文件

- 官方运行日志：`sonic/logs/remote/um_{official,signed}_{levir5,whu5}_rep{1,2,3}.log`、`sonic/logs/sonic_results.csv`、`semicdvl/logs/repro_results.csv`、`analysis/protocol/best_vs_last.txt`
- 本项目结果：`whu/logs/{main,confirm}_results.csv`、`colabcli*/results/*.csv`、`extra/logs/extra_results.csv`、`unimatch/logs/main_results.csv`、`r50/logs/semi_results.csv`、`cdd/logs/main_results.csv`、`newds/logs/*.csv`、`cutmix/logs/*`
- 训练过程：`whu/logs/main.log`、`whu/logs/diag3_measure.jsonl`、`colabcli3/results/job_remote_whu_r50_{r20a,b1}.log`、`cutmix/logs/official_rep*.log`
- 文献：`analysis/literature/*`；UniMatch V2 来自 arXiv 2410.10777v2 的 Table 14
