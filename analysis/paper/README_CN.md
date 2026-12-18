# analysis/paper：全文唯一标准数字与图表导出

一键重做：双击 `1_paper_export.bat`（WSL、只用 CPU，约 1 分钟）。产出全部在 `out/`，日志 `out/export.log`。

## 文件

| 文件 | 作用 |
|---|---|
| `paper_data.py` | 读取全部结果 CSV 与官方训练日志；按 tag 规则把每次运行映射为（数据集、编码器、差分方式、方法、比例、变体）；配对判据 `paired()` 与写定的一致：3 个种子差同号且 \|均值\| > 两组 sd 之和 |
| `export_tables.py` | 生成 `numbers.csv`、`settings.csv`、`paired.csv`、Table I–VI 与 S2–S6（CSV + LaTeX）、`checks.txt` |
| `make_figures.py` | Fig. 1–5（PNG，加 `--pdf` 出矢量 PDF）。Fig. 6 定性图仍用 `whu/fig7_draw.py`，不在此重画 |
| `run_export.sh`、`1_paper_export.bat` | 依次运行上面两个脚本 |

## 约定

- 论文里每个数字都应能在 `out/numbers.csv` 中找到一行：`key, value, sd, n, unit, definition, source`。键名形如 `iou.whu.R50.abs.fm.r5`、`paired.whu.R50.r5.umabs-fmabs.iou`、`official_um.whu.signed.r5.last`、`published_um.whu.PSPNet.r20.best_minus_last`。
- 均值 ± 样本标准差（ddof=1），种子 42/43/44，最后一轮模型，测试集只评一次。官方代码的“最好一轮”来自逐轮测试集评测（CutMix-CD 为验证集选轮）。
- 文献数值只来自 `analysis/literature/*.csv` 与 `paper_data.LIT_UNIMATCH_V2`（UniMatch V2，arXiv 2410.10777v2 Table 14），并在输出中注明来源版本。
- 正文 7 表 6 图的映射：Table I 数据集；Table II 文献与增益拆解（草稿）；Table III 主表；Table IV 移植与原样复现；Table V 机理 2×2 与官方反事实；Table VI 选轮偏差；Table VII 准则（文字表，不由脚本生成）。Fig. 1 (a) LEVIR 5% 阶梯、(b) 5 个数据集配对增益、(c) 最好−最后；Fig. 2 增益与可提升空间；Fig. 3 伪标签漂移；Fig. 4 机理 2×2；Fig. 5 (a) 官方 UniMatch WHU 5% 逐轮（叠加官方发布的 PSPNet 日志）、(b) CutMix-CD 官方逐轮验证集；Fig. 6 定性图。

## 微实验 ① 的接口

`cutmix/logs/abs_results.csv` 一旦存在，重跑导出即自动出现：Table IV 中 “CutMix-CD (port) |f1−f2|” 一行（对 abs 纯监督与 abs FixMatch 式的配对差与判定）、Table V 上部末行、Fig. 4 的 CutMix-CD 斜线柱，以及 `paired.csv` 中 `cmabs-supabs`、`cmabs-fmabs`、`cutmixcdabs-cutmixcdsigned`。在此之前这些位置显示 `pending`。PLAN 12-16 11:40 写定的读法（含精确率漂移门限）仍按 PLAN 手工判定。

## 2026-12-16 午间修订

- Table II 加入 CutMix-CD（TGRS 2025，接受稿 Table I：LEVIR 5% Sup-only 65.41 → 78.21，R50 编码器）；该文无 WHU-CD 域内实验，WHU 不补。(A+B)/G > 0.5 现为 9/11。
- Table I 改为 `table*`，每个比例一列“对数（变化占比%）”，新增 Change regime、Split source（取自各构建脚本说明）。Table III 改 `table*`；LaTeX 中 ASCII 负号统一为 `$-$`、Δ 为 `$\Delta$`；Table IV/V 的 n 为整数。
- `numbers.csv` 新增：伪正类占比轨迹（`plpos.*`）、被接受伪正类精确率（`diag3.*`）、机理诊断（`*_val`，验证集，1–2 种子）、Fig. 6 模型的误报像素与比值（`fig6.*`）、早期预警计数（`s5.*`）、官方 UniMatch 逐次最好 / 最后。
- 图：Fig. 1(a) 标题与 (b) 编号不再相撞；(c) 横轴 symlog（linthresh 10），均值改为右侧独立数字列。Fig. 2 区分 Swin-T（空心）与 R50 no-PT（半填充，旁注 no-PT），加 CutMix-CD 移植两点（×）。Fig. 3(a) 加 CDD 5% 标注子集变化占比参照线（12.0%），(b) 图例注明 pred. ≥ 0.95。Fig. 4 横轴 “UniMatch (fixed teacher)”。Fig. 5(a) 官方发布 PSPNet 曲线加最好 ▲ / 末轮 ● 标记。`--pdf` 输出矢量版。
- Fig. 6：`whu/fig7_draw.py` 第 6 列标题改为 “UniMatch-style (f1−f2)”（两行），旧图备份为 `whu/fig7/fig7_whu_qualitative_v1.png`。

## 2026-12-16 下午：LaTeX 空壳与数字自查

- `sync_tex_assets.py`：把 fig1–5 的 PDF、Fig. 6 PNG、Table I–VI 的 `.tex` 复制进 `paper_tex/`（按钮会自动执行）。
- `check_tex_numbers.py`：扫描 `paper_tex/sections/*.tex` 与摘要中非注释正文的小数 / 百分数，与 `out/numbers.csv` 比对。
- Table IV、V 改为合并版 `table_IV_combined.tex`、`table_V_combined.tex`（一个 `table*`、一个总标题、(a)(b) 子标题）；Table II 新增 `table_II_literature.tex`（合并版）；Table VI 改 `table*`；长注释改为表下脚注 a–e。Table I 栏距 3pt。旧的上下分表文件仍会导出，正文只用合并版。
- Table II 的“正式版本”列：七篇文献均已查到正式出版记录（Crossref）：SemiCD → IGARSS 2026；SemiCD-VL、AdaSemiCD → TGRS 63；GTPC-SSCD、HSACNet → ICME 2025；UniMatch V2 → TPAMI 47(4)。表中数值仍读自 arXiv / 接受稿，尚未与正式版表格逐格核对（列 “Formal table checked” = False）。
- Fig. 3 参照线图例缩短为 `labelled-set prior, …`。

## 本次导出的核对结果（`out/checks.txt`）

- 65 项与既有派生文件（`gain_by_setting.csv`）和 PLAN / 启动包中已记录数字的核对全部一致（容差 0.006–0.011）。
- 1 项不一致：WHU 10% 纯监督本机重跑的 sd，此前文字写 4.04，按三个种子（61.71 / 56.19 / 64.27）重算为 4.13。以 4.13 为准，需改正此前文字。
- 早期预警（S5，已定稿用 0/27）：按 `score_prospective.py` 的冻结公式，崩溃 1/1 报警；正常结局 0/27 误报。`table_S5_early_warning_runs.csv` 的 note 列标出 12 次（CDD 20%、40%）完成于首次前瞻计数（0/15）之后。回顾部分（9/10、0/60）的集合定义在 PLAN 中，本脚本未复算。
- Table II 为草稿：文献数字全部来自 arXiv 版本，正式版（Xplore / CVF / TPAMI）尚未核对。

## 未纳入的数据

- Swin-T（Cityscapes 预训练 BTC-T）在 LEVIR 10/20/40% 的第二步结果只写在 `semi2/RESULT_CN.md` 文字里，没有逐次 CSV：按决定不进主表，Table III 保持 16 行。
- `newds` 只有 10% 一个比例，Table I 其余比例为 “—”。
