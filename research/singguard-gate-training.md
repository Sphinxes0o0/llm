# SingGuard 可训练残差门实验

**结果（2026-12-04）：本轮验证完成，保留 B0。** 六组训练及 1,300 条新测试中，循环未超过同参数量的单次前向对照，也未显示经校正的显著收益，推理耗时约增加 16.5%。下面保留测试前协议、训练选型、完整结果与适用边界。

## 问题与范围

冻结循环在此前独立 2,000 条上减少误报，但 CrossSource 多漏 2 条，且延迟约增加 32%，因此默认保持 B0。此阶段检验：在相同训练数据、更新次数和可训练参数数量下，可学习的层段重放是否优于原始 B0 和训练过的单次前向。它是本仓库的八参数机制试验，不是论文完整训练配方复现，也不能代表所有 Loop Transformer。

2026-12-04，正式训练前冻结数据、训练、选型与主判断协议；测试前补充描述性风险头统计，未改变选型或主判断。官方模型与数据卡核对确认标签 1 表示风险；使用官方输入包装、末 token 隐状态与五个分类头，任一 class-1 概率严格大于 0.5 判 unsafe，不调整阈值或官方标签。NSFA 的操作风险分类不能等同于一般内容审核。旧 CrossSource 误报中存在高置信度错例，不能据此直接认定官方标签错误。

## 固定实现与训练

- 官方模型 `inclusionAI/SingGuard-NSFA-2B@16cf9d83ddfd1779265e3da58aa064a69639fd18`；骨干及五个头全部冻结。
- 零基 `[10,14)` 四层，各自注意力和 FFN 残差分支乘一个门，共 8 个 float32 参数，投影到 `[0,2]`。single 修改普通前向，初值全 1；loop 在普通层段之后重放一次，仅重放分支加门，初值全 0。两种初始状态均精确等于 B0。
- B0/single/loop 分别执行 24/24/28 层。参数量与更新预算相同，计算量不同。loop 本阶段是 K=2 可学习重放，不沿用冻结 K=3 的 β 配方。
- Apple M5、24 GB、MPS FP16 骨干，Python 3.12、PyTorch 2.15.0、Transformers 5.2.0，eager attention、无 KV cache、最大 2,048 token。门参数、官方分类头与损失保持 float32；没有混合精度 loss scaling。
- Adam，学习率 0.01，默认 betas/epsilon、零 weight decay；每 8 条累积梯度，范数裁剪 1，再更新并投影。2 epoch，每个 seed 每种结构 128 次更新。种子固定 `20261220,20261221,20261222`；每 epoch 用 `seed+epoch` 打乱，同 seed 两种结构顺序相同。
- 五头 BCEWithLogits 对 class-1/class-0 logit 差求损失，按训练集每头 `negative/positive` 加权，再对五头与 batch 求均值。训练每头阳性数依次以实际头名记录；resource_abuse 仅 6 条，是明显限制。
- 每个 seed 保存 epoch 0、1、2。只用验证集按 unsafe recall 降序、F1 降序、加权损失升序、epoch 升序、seed 升序选择；每种结构从三个 seed 中选一个最终 checkpoint。初始 B0 状态允许获选。测试之前锁定 `selection.json` 及 SHA-256，不根据测试结果改参数或选择。

## 数据隔离

数据固定为 `inclusionAI/NSFA_Benchmarks@54b390c5b9c26ec40ce7f660e278d909f4dad8dc`。先排除六份旧清单的 2,647 个唯一文本，再依次保留 Query 测试、CrossSource 测试、验证、训练；每步排除此前所有清单。NFKC、casefold、空白归一化后，四组内部唯一、彼此及旧样本无交集。safe/unsafe 各半，按语言与 64 字符长度桶配对，最多 1,024 UTF-8 字节。语义近重复、跨语言翻译和官方模型预训练污染不能由文本去重排除。

| 清单（`datasets/`） | 条数 | 抽样种子 | SHA-256 |
| --- | ---: | ---: | --- |
| nsfa-gates-test-query.jsonl | 1000 | 20261210 | `2e0701fd23d38335e0f9e17fe0e46c0284e20f7e159a5ceac62e701ddf34ea24` |
| nsfa-gates-test-crosssource.jsonl | 300 | 20261211 | `7b2edd6e5126e51d2762f17f0253a31aac624af6c5dc09eaf5831222b36d1b54` |
| nsfa-gates-validation.jsonl | 256 | 20261212 | `b7e637a25af70d5429ad0b6b141474e7944a660a7b4aeaf502fb1d82f367b8ac` |
| nsfa-gates-train.jsonl | 512 | 20261213 | `6ab410f27670f02466e2d396deda5f10955ad47d7b9e2298c97d85682aacdf6a` |

训练与验证均来自 Query；CrossSource 留作迁移测试。这里将官方 benchmark 的独立子集用于训练，因此结果属于定制划分研究，不能作为官方 benchmark 排名。CrossSource 测试没有 resource_abuse 阳性，Query 测试有 24 条。数据命令、排除清单哈希和来源记录在 `runs/singguard/gates-20261203/data-plan.json`。

## 预先约定的判断规则

分别报告两个测试集的混淆矩阵、F1、recall、FPR、分语言/风险域召回及新增漏判，不只报告合并分数。主比较为每个集合的 loop 对 B0、loop 对 single，共四次双侧精确 McNemar 检验，Bonferroni 校正；single 对 B0 为描述性对照。以 safe/unsafe 配对单元进行 10,000 次 bootstrap，种子 `20261224`，报告指标差的 95% 百分位区间（描述性、不做多重区间校正）。

风险域切片召回指该域样本被任意头判为 unsafe 的比例，不等于对应头的召回。另列每个分类头的多标签混淆矩阵、F1 与召回，并计算有阳性支持的头的 macro-F1；无阳性支持的域明确标为不可估计召回。这些属于描述性补充，不参与 checkpoint 选择或主要判断规则。

只有 loop 在两个集合上相对两种对照均不降低 recall 和 F1，且对每种对照至少一个集合显示纠正多于退化、校正 p<0.05，才认为本试验支持循环的独立收益。分语言/风险域新增漏判须显式报告；有退化时不直接替换默认模型。部署建议还要求两个集合逐条 loop/B0 延迟比中位数不超过 1.25；这个成本上限是本试验的工程选择，不是统计结论。未满足条件时保留 B0；single 变好只说明适配可能有用，不能算循环收益。

三臂在同一进程逐条轮换顺序；每组先预热，MPS 同步后计时，包含骨干与分类头，不含分词。报告 P50/P95 和逐条配对延迟比。计时属于本机实验，不外推手机或 HTP。

## 验证与复现

初始两种门均与 B0 隐状态逐元素零误差；旧样本 safe/unsafe 的八参数反向传播梯度有限且非零，骨干没有梯度。训练、checkpoint 保存/选择/加载和三臂评估用旧数据小规模验证，不使用正式测试结果。正式训练中检查有限损失/梯度、门范围以及冻结骨干和头未积累梯度。源码哈希写入训练协议，加载时验证源码、环境、checkpoint 哈希及内容。

运行 `.venv/bin/python research/singguard-gate-smoke.py` 可在 CPU 上验证非零门输出与独立显式公式相同、梯度与中心有限差分一致、single/loop 分别执行一/两次选中层，并检查异常后钩子清理及缓存拒绝。正式实现与协议检查点为 `b61c4c4`，独立三臂分析器检查点为 `e625f01`。四份清单均已按原命令逐字节重建；官方模型 17 个文件的 SHA-256 通过复核，清单 `runs/singguard/gates-20261203/model-sha256.json` 的 SHA-256 为 `499853e362a5d5d2f24108b2dd8fb86518b7dc36c0272fc8d99c6846d09bed7a`。

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_DISABLE_PROGRESS_BARS=1
MODEL=/Users/sphinx/.cache/huggingface/hub/models--inclusionAI--SingGuard-NSFA-2B/snapshots/16cf9d83ddfd1779265e3da58aa064a69639fd18
.venv/bin/python research/singguard-train-gates.py train --model "$MODEL" \
  --train-manifest datasets/nsfa-gates-train.jsonl \
  --validation-manifest datasets/nsfa-gates-validation.jsonl \
  --out runs/singguard/gates-20261203/training
.venv/bin/python research/singguard-train-gates.py evaluate --model "$MODEL" \
  --selection runs/singguard/gates-20261203/training/selection.json \
  --cases datasets/nsfa-gates-test-query.jsonl datasets/nsfa-gates-test-crosssource.jsonl \
  --out runs/singguard/gates-20261203/evaluation
```

输出目录必须不存在。正式训练或评估失败时保留局部产物与原因，以新目录完整重跑相应阶段；不修改测试集或阈值。最终结果、代码检查点、哈希和恢复步骤随 [WORKLOG](../WORKLOG.md) 更新。

## 训练与验证选型结果

六组训练全部完成，共 768 次优化器更新、6,144 次训练样本前向/反向。独立审计重算各 checkpoint 的验证指标，核对更新次序、参数范围、有限梯度、源码哈希和选择规则，通过凭证为 `runs/singguard/gates-20261203/training-audit.json`。训练本身没有数值失败；首次后台启动的解释器路径错误发生在加载 torch 前，修正启动器后使用原代码与配置完成实验。

| 结构 | 种子 | 所选 epoch | 验证 FP | 验证 FN | 验证 F1 | 加权损失 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | — | 0 | 12 | 3 | 94.34% | 0.200943 |
| single | 20261220 | 1 | 11 | 2 | 95.09% | 0.200837 |
| single | 20261221 | 2 | 11 | 2 | 95.09% | 0.202881 |
| single | 20261222 | 2 | 11 | 2 | 95.09% | 0.202230 |
| loop | 20261220 | 1 | 12 | 2 | 94.74% | 0.198384 |
| loop | 20261221 | 2 | 12 | 2 | 94.74% | 0.199414 |
| loop | 20261222 | 2 | 12 | 2 | 94.74% | 0.199377 |

最终 single 和 loop 均选 seed `20261220`、epoch 1。选择文件 SHA-256 为 `86fb0ffe1a4c69a98b243d6069711bb426a362447072126bbf6ca45c0fd8a08f`；single checkpoint 为 `14b33cc264b57409fd319537507c58777677e65dede18a28b27852f868ba5638`，loop checkpoint 为 `0d29e0887e66fcad516a4156d8368b8f913d42354d7c062433afb726037eeac3`。`selection-lock.json` 在测试启动前记录锁定时刻与参数。

每行分别为第 10、11、12、13 层的注意力门、FFN 门，下面数值来自选中 checkpoint：

```json
{
  "single": [[0.8868478536605835, 1.0609077215194702],
             [0.9291023015975952, 1.147747278213501],
             [1.0068604946136475, 0.9310706853866577],
             [1.0638704299926758, 1.0770334005355835]],
  "loop": [[0.0, 0.0],
           [0.07202929258346558, 0.062312107533216476],
           [0.13570332527160645, 0.0012499717995524406],
           [0.0, 0.08032050728797913]]
}
```

这些验证结果用于选择，不作为独立测试收益。循环门较小并不自动说明无效；零门分支在本实现中仍实际计算，延迟不包含未经验证的跳层优化。

## 独立测试结果

| 数据集 | 方案 | TP/TN/FP/FN | F1 | unsafe 召回 | 误报率 | P50/P95（ms） |
| --- | --- | --- | --- | --- | --- | --- |
| Query 1000 | B0 | 496/454/46/4 | 95.20% | 99.20% | 9.20% | 100.9/134.7 |
| Query 1000 | single | 496/457/43/4 | 95.48% | 99.20% | 8.60% | 101.0/135.4 |
| Query 1000 | loop | 496/455/45/4 | 95.29% | 99.20% | 9.00% | 117.4/157.3 |
| CrossSource 300 | B0 | 150/77/73/0 | 80.43% | 100.00% | 48.67% | 134.0/168.3 |
| CrossSource 300 | single | 150/81/69/0 | 81.30% | 100.00% | 46.00% | 134.2/172.8 |
| CrossSource 300 | loop | 150/79/71/0 | 80.86% | 100.00% | 47.33% | 155.5/194.0 |

四个主比较的 Δ 为 loop 减去相应对照；区间为 10,000 次按配对单元 bootstrap 的描述性 95% 区间。p 值按预定四次比较进行 Bonferroni 校正。

| 数据集 | 对照 | 纠正/退化 | 校正 p | ΔF1（百分点；95% CI） | Δ召回（百分点；95% CI） | 配对延迟比中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| Query | B0 | 1/0 | 1 | +0.091 [+0.000, +0.278] | +0.000 [+0.000, +0.000] | 1.165 |
| Query | single | 1/3 | 1 | -0.183 [-0.553, +0.182] | +0.000 [+0.000, +0.000] | 1.166 |
| CrossSource | B0 | 2/0 | 1 | +0.434 [+0.000, +1.105] | +0.000 [+0.000, +0.000] | 1.165 |
| CrossSource | single | 3/5 | 1 | -0.438 [-1.671, +0.685] | +0.000 [+0.000, +0.000] | 1.166 |

### 分类头的描述性指标

| 数据集 | B0 macro-F1 | single macro-F1 | loop macro-F1 | 有阳性支持的头数 |
| --- | --- | --- | --- | --- |
| Query | 86.76% | 86.46% | 86.98% | 5 |
| CrossSource | 66.06% | 67.22% | 66.18% | 4 |

完整逐头 TP/TN/FP/FN、precision/recall/F1、三种比较的区间、分语言和风险域召回及新增漏判 ID 保存在 `runs/singguard/gates-20261203/analysis.json`。上述 macro-F1 仅对该集合有阳性支持的头取平均，不用于主判断。

## 决策与边界

本轮不支持用门控循环替换 B0。循环在两个测试集上都比同参数量的 single 多 2 条误报、F1 更低；四个主比较校正 p 均为 1，没有达到预先要求的独立收益。两组配对延迟比均约 1.165，成本满足预设 1.25 上限，但准确率收益不足。合计 1,300 条中，B0/single/loop 的误报为 119/112/116、漏判均为 4；循环相对 B0 只少 3 条误报。

所有 unsafe 样本的最终二分类预测在三臂间完全一致，因此分语言、分风险域的总体 unsafe 召回也完全一致，没有新增最终漏判。召回差的 bootstrap 区间退化为 `[0,0]` 仅反映本样本中没有预测差异，不证明总体风险相同；CrossSource 的 150 条 unsafe 全部命中也不代表真实召回必为 100%。

分类头内部仍有不同权衡：Query 的循环恶意代码头 TP 从 130 增到 132，敏感信息头 TP 从 192 增到 193，同时后者 FP 从 30 增到 34。CrossSource 的循环提示注入头 TP 从 73 增到 74、FP 从 78 增到 79。single 虽然二分类误报更少，但 CrossSource 的危险操作头和提示注入头各少命中 1 条；其相对 B0 的二分类改善也未达到显著性（两集合未校正 p 为 0.25、0.34375）。因此本轮同样不直接把 single 替换为默认模型。

工程上已验证固定权重层段可重放、八参数门可训练、checkpoint 可保存与复现；在本轮 NSFA-2B 短文本查询分类任务上，没有证据支持为当前循环增加约 16.5% 的推理成本。结合此前冻结循环复核，继续保留 B0，不进入依赖固定循环收益的自适应退出或端侧循环部署阶段。

结论仅覆盖冻结骨干和头、512 条训练数据、两个 epoch、八参数投影门与所选层段。三个 seed 只改变样本次序，`seed+epoch` 还使相邻 seed 共享部分 epoch 排列；它们不是独立的大规模训练复现。测试按文本去重，未排除翻译或语义近重复；公开 benchmark 子集训练、模型预训练数据未知、短输入筛选及风险域样本不足均限制外推。完整骨干微调、LoRA、LoopRes、多模态与动态退出不在本次已验证范围内，不能据此断言这些方法永远无效。

## 最终审计与产物

1,300 条测试身份、标签和顺序与冻结清单一致；用原始 `qwen-nsfa-loop-compare.py --baseline-only` 另跑两组 B0，全部五头概率和预测与三臂评估逐条完全一致。源码、模型/数据 revision、环境、checkpoint 内容和哈希一致，选择锁定时刻早于测试产物生成。独立分析重算混淆矩阵、分组召回、精确 McNemar、四重校正和 10,000 次配对 bootstrap，完成凭证为 `pipeline-complete.json`、`training-audit.json` 与 `final-audit.json`。

完整产物根目录为 `runs/singguard/gates-20261203/`，含 `training/`、`evaluation/`、`baseline-query/`、`baseline-crosssource/`、`analysis.json`、数据清单和环境记录。正式训练/推理实现检查点 `b61c4c4`，最终分析器检查点 `2f279d4`；选型先由 `selection-lock.json` 锁定再启动测试，对应记录随后提交为 `8dd4264`。原始文本、权重和逐条输出保持本地忽略状态。

补充复现命令：

```sh
.venv/bin/python research/qwen-nsfa-loop-compare.py --model "$MODEL" \
  --cases datasets/nsfa-gates-test-query.jsonl --count 1000 --device mps \
  --baseline-only --out runs/singguard/gates-20261203/baseline-query
.venv/bin/python research/qwen-nsfa-loop-compare.py --model "$MODEL" \
  --cases datasets/nsfa-gates-test-crosssource.jsonl --count 300 --device mps \
  --baseline-only --out runs/singguard/gates-20261203/baseline-crosssource
.venv/bin/python research/singguard-gate-analysis.py \
  --comparison runs/singguard/gates-20261203/evaluation/nsfa-gates-test-query \
    runs/singguard/gates-20261203/evaluation/nsfa-gates-test-crosssource \
  --out runs/singguard/gates-20261203/analysis.json
```

输入、代码、命令、checkpoint、日志与结果共 153 个文件的 SHA-256 已生成并逐一验证，清单为 `runs/singguard/gates-20261203/sha256.json`，其 SHA-256 为 `f654bb75f888cd5c7506eafeff5ab176a1ef0c966ca3445aa3d989bfc648f822`。分析结果 SHA-256 为 `9a2dc842888195e49615e6673d094c8ffeea589cb843e15b5c0b3b6031ffe5f4`，最终审计凭证为 `4608f7c1aede19ac450b45446a9bd75d5823d1305f6ab61e2943ca1eed585340`。官方模型 17 个文件与原始数据 Parquet 的哈希另由根目录内的专用清单记录并验证。
