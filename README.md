# SEI_ANA — sei_post 轨迹后处理与出图工具

分析 MD 混合 KMC 的轨迹。

`sei_post` 是一套面向 MLFF-MD / aKMC 模拟 SEI（solid electrolyte interphase）的**轨迹后处理与作图流水线**：
读入每个算例的 `trajectories/stage_<s>_md_<r>.extxyz`，重建化学键与反应事件，统计物种演化、
反应网络、Li 输运与晶格有序度、RDF、Steinhardt 序参量等，输出论文级 PNG(600 dpi)/PDF 图与源数据表。

当前版本：`6.26.0`（`sei_post/__init__.py`）。

## v6.30 更新

- **PaperFig5a**：两条开环的一级产物改为二维结构，均为闭壳层中性的 C₃H₄O₃ 异构体（与锁文件的化学式和电荷一致）：酰基路径为 2-甲酰氧基乙醛（O=CH–CH₂–O–CH=O，ID-004），烷基路径为乙烯基碳酸单酯（CH₂=CH–O–C(=O)–OH，ID-005）。两者保留各自开环所断键之外的连接，不画自由基。
- 结构在作图前经过价态检查（`check_structure`）；未通过或与锁文件不符时回退为化学式。`tests/test_fig5a_structures.py` 检查两个结构的价态和化学式。

## v6.29 更新

- **PaperFig5_carbonyl_first** 改为 a–d 四个子图：a 开环示意，b 开环深度，c 每条轨迹的开环数，d 开环发生的 MD + kMC 时间分布（原图 e）。
- 原图 d（各电解液的开环高度）单独生成为支撑信息图 **SI_PaperFig5d_opening_height**（SI 目录）。
- 单图 `panels/PaperFig5d.png` 为新的 d（时间）；旧的 `PaperFig5e` 单图不再生成。

## v6.28 更新

- **SEI 分区**：论文中的分区改为 z_SEI 的三等分（inner / middle / outer，各为 z_SEI/3）。组成分区（动态规划）已删除；全局 Fig 06 在有 paper 步骤结果时使用与论文相同的分区。
- **PaperFig5_carbonyl_first**：图 a 只画两条开环路径的一级产物，以化学式、电荷和 ID 表示（来自 species_registry.csv，即 species_ids_lock.csv）；箭头与路径图例统一为 acyl C–O cleavage / alkyl O–C cleavage。
- **Fig3U_all_key_products_clear**：独立的纵向排布（`network_union.key.clear_layout`：行间距 1.8 mm，压缩超过 2.2 mm 的空带，长边的折点可在空带内移动），底部色标和宽度图例放大为 7 pt。
- **已知差异**：全局层定义（Fig 08 等，`case_analysis._layers`）仍按 z_top 三等分，与论文的 z_SEI 不同，尚未统一。

## v6.26 更新

### JACS 插图规范（ACS 作者指南 Appendix 2）
- **尺寸**：单栏宽度不超过 84.6 mm（3.33 in）；双栏宽度 105.8–177.8 mm（4.167–7 in）；高度连同图注不超过 232.8 mm（9.167 in）。
  - 代码中所有图宽由 183 mm 改为 177.8 mm（双栏），单栏改为 84.6 mm。
  - 网络图页面改为 177.8 × 215 mm。
- **文字与线条**：保存时，小于 5 pt 的文字自动提升到 5 pt（ACS 要求不小于 4.5 pt），细于 0.5 pt 的线条提升到 0.5 pt。
- **格式与分辨率**：PNG 为 600 dpi，PDF 为矢量格式；`formats` 中加入 `tif` 时输出 600 dpi 的 LZW 压缩 TIFF。
- **逐图检查**：每张图的尺寸和是否合规写入 `figures/figure_size_check.csv`。

### 物种标注（`species_ids_lock.csv` 新增两列）
- **charge 列**：电荷标注，如 `-1`、`2-`、`x-`、`0`。
- **display 列**：`structure`（二维结构式）或 `formula`（只写化学式）。
- **优先级**：YAML 的 `charge_overrides` / `text_only_ids` 优先于锁文件，锁文件优先于物种字典。空白单元格在下次运行时按默认规则填写；手工修改会一直保留。
- **默认规则**：
  - 电荷：无机离子按 F⁻、O²⁻、CO₃²⁻、C₂²⁻ 等标注；有机物由二维结构推断的形式电荷决定；含义不明的无氢碎片标为 `x-`。
  - 显示：无机物、气体，以及不含氢且重原子不超过 5 个的物种（C3O、C3O2、CNO、COP、SCO……）写化学式，其余画结构式。

### 图
- **SEI 厚度统一**：Fig06a 与 PaperFig3b 现在使用同一张表 `p3_clock_series.csv` 和同一个厚度定义（z_SEI），paper 步骤结束后会重画 Fig06 和 Fig06A。
- **PaperFig3a 快照选取**：先对每 5 ps 块的 z_SEI 做平滑（5 块滑动中位数，再取 5 块均值），最终厚度取最后 20 % 的中位数，并要求达到目标比例后至少持续 50 ps（`snapshot_hold_ps`）。标题中的厚度值就是曲线上该时刻的值。
- **PaperFig5**：
  - 新增面板 e：开环发生的 MD + kMC 时间分布，acyl 在上、alkyl 在下，按 0.25 个数量级分箱。
  - 删除 c 中“acyl:alkyl 计数 / 轨迹数”的标注和 b 中 Cliff's δ 与 p 值的标注；这些数值仍保留在源数据表中。

## v6.25 更新

### 时间
- **时间戳**：所有表格和图的时间戳统一为 **MD + kMC 时间**，即 MD 时间加上此前所有 kMC 步的等待时间 τ。实现见 `sei_post/clock.py`。MD 时间只在分析内部使用（键历史、窗口、缓存）。
- **时间轴**：标为 "MD time" 的坐标轴在保存图片时自动换成 MD + kMC 时间轴，刻度为 0, 10ⁿ ps，曲线可以从 0 开始。
  - 在 kMC 等待期间，曲线保持上一段 MD 结束时的值，不在跳跃两侧连成斜线。
  - 组平均曲线在这条时间轴上等间距分箱。
- **阶段虚线**：默认关闭，可用 `stage_lines: true` 恢复。

### 物种编号（`species_ids_lock.csv`）
- **类别判断**：修复了缓存重跑时所有物种被判为 inorganic、2D 结构图全部丢失的问题。原因是 `species_registry.csv` 里的 `ID-xxx` 编号被当作字典编号读回。
- **old_id**：锁文件中的 old_id 强制生效。YAML 里的旧编号（force_ids、hide_ids、charge_overrides 等）先通过锁文件找到物种，每个编号的解析结果写入 `source_data/yaml_id_resolution.csv`。
- **丢失物种**：锁中有、本轮找不到的物种写入 `species_missing_vs_lock.csv`。
- **重新编号**：`species_ids.compact: true` 把本轮存在的物种按锁中顺序重新编号为 1..N。
  - 新旧编号对照：`species_id_renumbering.csv`。
  - 旧锁备份：`species_ids_lock_before_compact.csv`。
- **电荷**：`charge_overrides`（如 `x-`）现在同时作用于所有表格、物种标签和 paper 日志。

### 图
- **Fig06_ensemble_sei_growth**：由原 Fig06a（SEI 厚度，MD + kMC 时间）、Fig06c（各层无机比例）和原 Fig07（各电解液主要物种的最终位置）合并而成。原 Fig06b 和 Fig06d 移到 `Fig06S_ensemble_density_branching`。
- **网络图**：前驱体、有机物和中间体一律画 2D 结构式，并检查每个物种是否成功画出。
- **paper 图**：PaperFig3a 以 LiFSI 轨迹为例；PaperFig3b 中每条轨迹从 (0, 0) 出发，横轴为 0, 10ⁿ ps。

### 测试
- `python tests/run_pipeline_synthetic.py <目录>`：用合成轨迹跑完整流程两遍，第二遍走缓存。
- `python tests/paper_selftest/run_selftest.py <目录>`：paper 步骤自检。

## 目录结构

```
.
├── README.md                     # 本文件
├── requirements.txt
├── run_all.sh                    # 一键运行入口（bash run_all.sh --only paper）
├── sei_batch_input.yaml          # 主输入：groups -> 各算例目录
├── species_ids_lock.csv          # 冻结的物种编号表（保证多轮/多次出图 ID 不变）
└── sei_post/
    ├── __main__.py               # 命令行入口：python -m sei_post -i <yaml>
    ├── config.py                 # 全部参数的默认值 + YAML 覆盖
    ├── io.py / registry.py       # 算例发现、文件与缓存登记
    ├── case_analysis.py          # 单算例分析主流程（带缓存）
    ├── graph.py                  # 成键/断键事件与反应图
    ├── species_dictionary.py     # P/R/O/I/G 物种表维护
    ├── species_renumber.py       # 物种重新编号（v6.14+）
    ├── energy_align.py           # 统一能量基准（MACE vs MACE+D3）
    ├── lattice.py / order_bop.py # Li 晶格有序度、无机 SEI 的 Steinhardt 序
    ├── rdf_snap.py               # 四个时刻的 RDF 快照
    ├── events_qc.py / export.py  # 事件质控、数据导出
    ├── report.py                 # 汇总报告：调度各出图步骤
    ├── plots/                    # 各类图（cases/species/network/ensemble/si/rdf/order/...）
    │   └── fig_*.py              # 每个出图步骤一个模块；depict.py/style.py 为绘制与样式工具
    └── paper/                    # 论文正文图（Fig.3-5）与相应表格
```

## 安装

```bash
git clone https://github.com/VASPleanring/SEI_ANA.git
cd SEI_ANA
python -m pip install -r requirements.txt
```

## 运行

```bash
# 全流程（单算例分析结果有缓存，重跑只重画图）
bash run_all.sh

# 仅出某几组图
bash run_all.sh --only paper,network,species,ensemble,si

# 直接用模块方式，指定输入/并行/跳帧
python -m sei_post -i sei_batch_input.yaml -j 8 --stride 1

# 忽略缓存重建
python -m sei_post -i sei_batch_input.yaml --rebuild
```

可用的 `--only` 步骤（`sei_post/report.py: FIG_STEPS`）：

```
cases, species, network, ensemble, si, rdf, order, compare, lattice, union, paper
```

## 输入 YAML

`sei_batch_input.yaml` 中除 `groups` 外所有键均可省略（缺省值见 `sei_post/config.py: DEFAULTS`）：

```yaml
output_dir: sei_post_outputs   # 单算例缓存写在 <output_dir>/cache，重跑复用
workers: 8                    # 单算例分析的进程数
frame_stride: 1               # 每 n 帧分析一次（sei_akmc_v3 中 1 帧 = 100 fs）
formats: [png, pdf]           # PNG 固定 600 dpi，PDF/SVG 保留可编辑文字
group_order: [LiFSI, LiPF6, "LiFSI:LiPF6"]

groups:
  LiFSI:                      # 组名 -> 若干算例目录（目录内需有 trajectories/stage_*_md_*.extxyz）
    - /path/to/FSI_1
    - /path/to/FSI_2
  LiPF6:
    - /path/to/PF6_1
```

算例目录若还含模拟器写出的 `evolution_summary.json`、`neb_paths/`，会被自动读取。
示例 YAML 中的绝对路径来自原始计算环境（`/home03/alywin/...`），迁到本机后需改为自己的路径。

## 输出

```
<output_dir>/
├── cache/          # 单算例分析结果（pickle，带 root 校验）
├── figures/        # 各步骤图（PNG 600 dpi + PDF）
├── source_data/    # 图对应的 CSV 源数据
└── *.csv / *.tsv   # 物种表、事件链、统计汇总等
```

## 说明

- 成键判据、切断半径等化学定义与模拟脚本 `sei_akmc_v3.py` 保持一致（`config.py` 中标有 `(MD)` 的参数）。
- 物种编号由 `species_ids_lock.csv` 冻结（`species_ids.freeze: true`），保证跨轮次出图 ID 稳定。
- 原始部署记录（README）中提到 `sei_post_v6.24_paper.zip` 与 `install_paper.py`，本仓库为解包后的源码树，
  `install_paper.py` 未包含在内；论文图步骤已并入 `sei_post/paper/`（`--only paper`）。

### 原始部署记录

```bash
unzip sei_post_v6.24_paper.zip

cd sei_post_v6.24_paper && python install_paper.py /home03/alywin/big700test/LiPF6_First/BIG_MD_KMC/agin/RES_ALL5_claude/new_fenzhi_01/sei_post/ --zip sei_post_v*.zip

cd /home03/alywin/big700test/LiPF6_First/BIG_MD_KMC/agin/RES_ALL5_claude/new_fenzhi_01
bash run_all.sh --only paper
```
