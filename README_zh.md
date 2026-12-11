# 重算 CST 后的 C3 固定九图谱对比

将 `C3_recomputed_cst_comparisons.zip` 上传到 `/data02/linzhenzong/GB2/Pan-neuro/C3_CV/supplement_TH/`，使用 `r2sn` 环境解压和运行。

```bash
cd /data02/linzhenzong/GB2/Pan-neuro/C3_CV/supplement_TH
conda activate r2sn
unzip -n C3_recomputed_cst_comparisons.zip
cd c3_recomputed_cst_comparisons
python -u run_c3_recomputed_cst_comparisons.py --check-only
python -u run_c3_recomputed_cst_comparisons.py --jobs 4 --n-bootstrap 2000
```

入口优先读取 `Pan-neuro/C3/C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed.csv`，兼容 `dinical` 拼写的文件，也可用 `--cst-csv` 显式指定。新表作为 CST 专表按患者 ID 合并。其余临床变量、三张 ABS 随访名册与 SAS 病史沿用 C3 原分析。默认基础模型为 9 项临床参数、重算 CST、mean FDC 与 mean SDC。`--baseline original` 可单独检验原来的 11 项校正口径。

各对比分别用对应分析中九图谱完整患者的交集拟合各 PC1，同一对比的每个随访时点使用相同的完整病例。OR 的单位为对应 PC1 在共同 PCA 样本中的一个标准差。

| 阶段 | 输入和分析 | 主要文件 |
|---|---|---|
| `directions` | 4S156 ABS、POS、NEG 的 Fisher Z。共同调整项中使用原 ABS mean FDC 和 4S156 mean SDC。 | `pc1_mrs_ordinal.csv`、`pca_summary.csv`、森林图 |
| `evidence` | 患者配对 bootstrap。估计 ABS/POS 的 mRS OR 比值，并比较三对方向的患者 PC1 得分和载荷。整套运行时使用本次方向对比的结果核对点估计。 | `abs_pos_equivalence.csv`、`pc1_spatial_agreement.csv`、配对重抽及证据图 |
| `modalities` | 比较病灶–NT、ABS-FDC–NT、SDC–NT 的九图谱 PC1。 | `pc1_mrs_ordinal.csv`、`pca_summary.csv`、森林图 |
| `atlases` | 默认比较 ABS-FDC 的 4S156、4S256、4S356。4S156 特征及 mean FDC 来自正式随访表，其他图谱使用各自的原生 FDC 文件；mean SDC 使用各图谱对应的文件。 | `pc1_mrs_ordinal.csv`、`pca_summary.csv`、森林图 |

默认读取 `Pan-neuro/C3/FDC_NT_ABS_POS_NEG/` 和 `Pan-neuro/C3/C3_SDC_NT/`。可用 `--fdc-root`、`--sdc-root`、`--lesion-fisher-z` 覆盖输入。病灶–NT 默认使用 `/data02/linzhenzong/c3/Lesion_NT_4S156/` 中的患者级 Fisher Z 表。三图谱的双均值分析需要 4S156、4S256、4S356 各自的 `SDC_mean_matrix_<atlas>.csv`。图谱敏感性分析可单独执行 `--stage atlases --atlas-mode SIGNED`。

每次运行在 `supplement_TH/results_recomputed_cst_comparisons/` 下创建新目录。先看 `comparison_runs.json` 确认各阶段状态，再看各阶段的 `sample_counts.csv` 和 `run_manifest.json`。可用 `--stage` 单独运行一组，例如 `python -u run_c3_recomputed_cst_comparisons.py --stage modalities`。证据分析默认 OR 等效比值界限为 `1/1.10` 至 `1.10`，可通过 `--equivalence-ratio` 显式指定。

## 统计当前分析人群的协变量

运行 `python -u run_c3_recomputed_cst_comparisons.py --check-only --covariate-report`。程序用与对应分析一致的输入和纳入规则生成以下三张汇总表，保存在新建的 `check_*` 结果根目录。若正式分析使用过输入路径或校正变量覆盖参数，统计时传入相同参数。

- `covariate_cohort_counts.csv` 汇总各分析和随访时点的有效 mRS 人数、共同特征完整人数、协变量完整人数及最终纳入人数。
- `covariate_missingness.csv` 分别列出有效 mRS 人群、有效 mRS 且共同特征完整人群、最终纳入人群中的各项缺失人数和比例。
- `covariate_descriptives.csv` 仅汇总最终纳入病例。连续变量保留原单位，报告均值、标准差、中位数和四分位数。分类变量按原始编码报告人数和比例。

方向和 Bootstrap 证据共用病例规则，与其他对比按各自的共同样本分开统计。图谱对比分列 4S156、4S256 和 4S356 的两项平均断连指标，三个图谱的最终纳入人数相同。
