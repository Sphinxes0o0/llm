# SingGuard 循环方法文献核对

记录日期 2026-12-03。核对目的是确认 `singguard-loop-methods.md` 与 `singguard-loop-transformer-research-topic.md` 对 loop transformer 的理解与原文一致，并补齐原文里我们尚未实现或尚未验证的部分。本记录只做文献核对，不含新的模型运行。[循环方法与对照](singguard-loop-methods.md) · [SingGuard 课题](singguard-loop-transformer-research-topic.md) · [两个 200 条集合的实测结果](singguard-nsfa-200-result.md)

## 来源与可追溯信息

三篇原文于 2026-12-03T14:27:29Z 通过 `https://arxiv.org/html/<ID>` 抓取，本地副本保存在 git 忽略目录 `runs/literature/`，核对时以这些副本为准。

| 论文 | arXiv | 提交日期 | 本地副本 | SHA-256 |
| --- | --- | --- | --- | --- |
| Training-Free Looped Transformers | 2605.23872v1 | 2026-05-22 | `runs/literature/arxiv-2605.23872v1.html` | `2f05d1c16903afd83bf4188194939e8665faaee938879a3cc4b425f6759051f4` |
| Loop-Count Schedules in Looped Transformers: An Empirical Study | 2611.29704v1 | 2026-11-22 | `runs/literature/arxiv-2611.29704v1.html` | `0ce5b62893d0a54e44f406af05f713f8d79ff13f99b4e621c32aac1756ea202d` |
| Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals | 2611.31094v2 | 2026-11-23（v2 2026-11-24） | `runs/literature/arxiv-2611.31094v2.html` | `5fd0bc78d6f184aec95b6e6a3c2c5766c7eca791eac88cd2695227234c2d11a2` |

抓取方式：`curl -sL https://arxiv.org/html/<ID>`。正文中的公式以 `<math alttext>` 提取，引用位置按原文的节、式、算法、附录编号。

## 结论

现有文档对三篇论文的表述与原文一致，没有需要修正的引用错误。但核对暴露出一个实质差距：我们已实现的循环只是论文规范配方的子集，且唯一用过的窗口落在论文推荐区间之外。

## 一、Training-Free Looped Transformers（2605.23872v1）

### 已一致的部分

| 我们的表述 | 原文位置 | 结论 |
| --- | --- | --- |
| 冻结 checkpoint、推理期包装、循环连续中段层块 | 摘要 | 一致 |
| 残差流视为 `dx/dt = F(x)`，每个 pre-norm 块是一步 forward Euler | 摘要、§2.3 | 一致 |
| B0 是步长 1 的一步近似，B2 用更小的阻尼子步 | §2.3 式 (10) | 一致 |
| 直接重放通常变差 | 摘要「naive block reapplication usually degrades performance」 | 一致，与我们两批 B1 的方向相同 |
| 式 (13)–(16) 用原模型输出约束终点，锚定系数 0 回到 B2、1 回到 B0 | §2.3 式 (13)–(16)、Algorithm 3 | 一致。式 (16) 为 `x₁ = β·g(x₀) + (1−β)·F^K(x₀)` |
| 主配方三阶段，MoE 改逐层迭代 | §3.1「3-stage Runge–Kutta at the mid 4 layers; block-mode for dense and layer-mode for MoE」 | 一致 |
| 附录 C 讨论逐 token 增量解码 | Appendix C「Decode loop algorithm」，含 C.1 Decode-time looped forward pass、C.2 Snapshot/restore、C.3 decode_mode variants | 一致 |

### 原文补充事实（我们文档尚未记录）

- **规范配方是 K=3 加锚定权重 β，窗口取中间 4 层。** 我们的 B2 是 K=2、β=0 的阻尼 Euler，属于论文 Appendix M 称为「canonical Euler K=2 block-mode」的变体，不是 §3.1 的开箱配方。
- **深度分数规则（§3.2）。** 最优窗口的中心落在窄的相对深度区间：大于 1.7B 的模型在 0.43–0.71（众数约 0.50），小于 1B 的模型提前到 0.25–0.56。论文假设输出头的专门化集中在靠后的层，循环必须避开。
- **搜索空间（Appendix P）。** 窗口中心 `[0.40N, 0.70N]` × 窗口宽度 `{3, 4, 6}` × `K ∈ {2, 3}` × 策略 `{naive, ema, euler}` × 缓存 `{first, last}`，并在同样的窗口和 K 上追加 layer-mode 对照。
- **两阶段验证（Appendix P）。** 候选先在 16 任务聚合上筛选，每格前 3 名再在保留的 MMLU 5-shot 上复核，只有两处都非负才保留；筛选上提升 ≥1 pp 而保留集退化的配置标记为过拟合。
- **中性带。** 论文在 ≤1000 例的基准上把 `|Δ| ≤ 0.3 pp` 视为中性而非正向。
- **窗口宽度（Table 2a）。** 在 Qwen3-1.7B-Base 的 forward Euler K=2 下，n=4 是甜点（+0.55 pp），n≥6 出现断崖（n=6 为 −0.82 pp），循环全部 28 层为 −27.73 pp。
- **损失曲面很宽（Appendix M）。** 对 Qwen3-0.6B/1.7B-Base 扫描全部 n=4 窗口时多数窗口为正；1.7B 最好为 `[7–10]`（+0.80 pp），最差仍为正的是 `[18–21]`（+0.02 pp）。
- **高阶方法未胜出。** midpoint、Heun、RK4 以及 Anderson、heavy-ball、Aitken 在试点中从未超过阻尼 Euler，因此没有扩展到全网格。
- **覆盖范围。** 7 个模型家族为 dense、sparse MoE、MLA+MoE；评测用 lm-eval-harness 0.4.11、bf16 权重、SDPA 注意力。原文没有出现 Qwen3.5、线性注意力或 Mamba。

## 二、Loop-Count Schedules in Looped Transformers（2611.29704v1）

| 我们的表述 | 原文位置 | 结论 |
| --- | --- | --- |
| 每轮用 `α_attn = sigmoid(θ_attn)`、`α_ff = sigmoid(θ_ff)` 缩放注意力与前馈残差，参数从 0.5 开始 | 模型设置一节 | 一致。两个门都初始化为 0.5，排除在 weight decay 之外，每步记录 |
| 固定两轮、均匀采样 1–6 轮、均匀采样 2–4 轮三种设置 | 摘要 | 一致 |
| 含一轮样本时额外轮次更像小修正，从两轮起步时残差门更大 | 摘要：门塌到 0.1–0.5 对 0.6–0.9 | 一致 |
| 方向逐渐稳定仍可能伴随输出退化 | §5.3：方向几何收敛而 loss 发散 | 一致 |
| 静态 KV 对照来自标准全注意力 | §5.4「Forward static KV」：复用第一轮的 K/V 代价 0.01–0.03 nats | 一致 |
| 46M–110M、约 20 亿 token | 摘要 | 一致 |

论文模型是标准 pre-norm 块（RMSNorm、RoPE 注意力、QK-norm、SwiGLU），与 Qwen3.5 的混合线性注意力不同。我们文档已注明卷积与递推状态需单独处理，此处无需修正。

## 三、LoopRes（2611.31094v2）

| 我们的表述 | 原文位置 | 结论 |
| --- | --- | --- |
| 内容键为 `RMSNorm(vₛ)`，结构键为与块及轮次关联的可训练向量，按 `softmax(qᵀRMSNorm(vₛ) + qˡᵒᵒᵖᵀkˡᵒᵒᵖₛ)` 加权 | §2.4 与 `loop_res` 伪代码 | 一致 |
| 论文优先使用 `W = 1` | §3.4 消融「we set W=1, as it achieves the best score at the lowest cost」 | 一致 |
| Qwen3.5-2B-Base 数学与代码基准平均提升 12.0 个百分点 | Appendix B.1：`52.1 → 64.1`，`+12.0`，2 倍计算 | 一致 |
| 循环中间半数层 | §3.1 相关工作「loop the middle half of the layers as LoopRes does」 | 一致 |

## 与当前实现的差距

1. **没有跑过论文的规范配方。** K=3 加锚定权重 β 加中间 4 层窗口，尚未实现。
2. **唯一窗口的中心偏低。** NSFA-2B 为 24 层，第 8–11 层的中心是 9.5，相对深度 9.5/24 ≈ 0.396，低于大于 1.7B 模型的 0.43–0.71 区间，也低于 Appendix P 搜索空间下界 0.40N = 9.6。中间 4 层应为第 10–13 层，中心 11.5 ≈ 0.479。
3. **没有宽度扫描。** n=3、4、6 的差异和 n≥6 的断崖都未验证。
4. **骨干与读出都在论文覆盖之外。** 骨干是 Qwen3.5 混合线性注意力（层型 `LLLF` 重复 6 次），读出是末位隐藏状态上的五个官方查询分类头，而论文评测的是 LM head 的生成式多选。
5. **样本量远小于论文基准。** 两批各 200 条，论文对 ≤1000 例的基准把 `|Δ| ≤ 0.3 pp` 视为中性。我们继续使用配对精确 McNemar 检验和冻结集复核。

## 下一轮实验设计

采用两轮设计，先取模型能力基线，再在同一口径上比较循环方案。两轮都使用冻结权重，不产生新权重。

### 第一轮：基线能力（B0）

- **数据。** 独立校准集加两个冻结 200 条集。校准集优先使用官方 `NSFA_CrossSource_Query_Multilingual.parquet`（跨来源，约 1 MB，本地未下载）；备选是从 `NSFA_Query_Multilingual`（63,431 行）排除两个冻结清单后再抽 100 对。
- **指标。** 整体 F1、unsafe 召回率、误报率、TP/TN/FP/FN；按 `L1-Risk`（43 个取值，多标签以分号连接）的分域召回；按语言的召回；五个分类头的分数分布与到 0.5 阈值的 margin 分布；P50/P95 延迟与层调用数。
- **产物。** `runs/singguard/<名称>/cases.jsonl` 与 `report.json`，记录清单 SHA-256、checkpoint 修订号、torch 与 transformers 版本、设备与精度。

### 第二轮：循环方案（同口径比较）

- **口径。** 与第一轮相同的清单、相同的 harness 提交、相同的设备与精度、相同的臂轮换顺序。第二轮必须复跑 B0 并与第一轮逐条一致，作为链路校验。
- **臂。** B0、B1、B2（K=2、β=0），新增 K=3 加锚定 β，以及窗口中心按 `[0.40N, 0.70N]` 取的窗口与宽度 `{3, 4, 6}`。
- **顺序。** 按论文的两阶段验证：先在校准集上筛选，前 3 名再到冻结集复核，冻结集只做一次确认。
- **判定。** 配对精确 McNemar、逐条纠正与变差计数、分域与分语言的回归检查。校准集与冻结集都非负才保留。
- **回归项。** 第一轮的分域与分语言召回必须在第二轮的 B0 上复现；循环臂不得在单个风险域上单独塌陷。

### 尚未决定的项

- 校准集用 CrossSource 还是同源排除抽样。
- 第二轮是否同时加入宽度 6 的窗口。
- 若后续进入 B3/B4 训练，需要第三轮比较训练后权重与冻结权重。
