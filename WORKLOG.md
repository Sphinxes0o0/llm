# 实验工作记录

## 2026-12-04

- 用户要求上传 remote。已 fetch `origin` 并确认远端无新增提交，本地领先 22 个提交；跨提交 diff 检查通过，上传范围为代码、贡献指南与研究报告，权重、数据集、原始运行产物及会话导出未纳入 Git。已将 `main` 从远端 `d24474e` 快进推送至 `f5df8fb`，目标为 `https://github.com/Sphinxes0o0/llm.git`。本条作为上传留痕一并提交并推送，交接时核对远端分支与本地 HEAD 一致。

- 可训练门控阶段完成。Query 1,000 条 B0/single/loop 的 FP 为 46/43/45、FN 均为 4；CrossSource 300 条 FP 为 73/69/71、FN 均为 0。循环在两组都未超过同参数量单次前向；四个主比较 Bonferroni 校正 p 均为 1，配对耗时比中位数约 1.165。按冻结规则保留 B0，不推进依赖固定循环收益的自适应退出或端侧循环部署。single 的点估计改善也未达显著性，且部分分类头召回退化，未替换默认模型。
- 独立原始 harness 完成 1,300 条 B0，全部五头概率与三臂评估精确一致。数据隔离、清单身份/标签绑定、模型/源码/环境、checkpoint 内容与哈希、测试前选型锁定、768 次训练更新、逐条轮换、分组召回、精确配对统计和 10,000 次 bootstrap 全部审计通过。结果和六组训练完整记录见[最终报告](research/singguard-gate-training.md)，完成凭证为 `runs/singguard/gates-20261203/{pipeline-complete.json,training-audit.json,final-audit.json}`，输入/输出哈希见 `sha256.json`。正式实现 `b61c4c4`、分析器 `2f279d4`、选型锁定记录 `8dd4264`；后台训练及后续流水线均正常结束，无待恢复运行。
- 当前可行性结论仅覆盖 NSFA-2B 文本分类的冻结循环和八参数门训练；完整骨干微调、LoRA、LoopRes、多模态和动态退出没有在本轮验证。报告保留了这些边界、文本去重限制、稀少风险域、训练样本/预算和种子排列共享限制，未将否定结果外推为所有循环方法均无效。

- 六组训练全部完成；独立审计验证 768 次更新、6,144 个训练样本步、全部 checkpoint 的验证指标、参数范围、源码哈希及两级选择规则。single/loop 均选 seed `20261220`、epoch 1，选择文件 SHA-256 `86fb0ffe1a4c69a98b243d6069711bb426a362447072126bbf6ca45c0fd8a08f`。测试开始前已写 `selection-lock.json`；三臂独立测试已启动。完整训练结果与八参数值加入[训练报告](research/singguard-gate-training.md#训练与验证选型结果)，审计凭证为 `runs/singguard/gates-20261203/training-audit.json`。上一训练进度检查点 `7ab379d`。

- 前两个 seed 的 4 组训练完成，均无非有限梯度或冻结参数检查失败。seed `20261221` 的 single 与 loop 均选 epoch 2，验证 FP/FN 分别仍为 11/2 和 12/2；跨 seed 当前最优仍是 `20261220` 的 epoch 1。第三个 seed 已开始，独立测试仍由后台等待完整选型后执行。描述性风险头指标实现检查点 `2f279d4`，主规则保持不变。

- 在测试尚未执行时补充描述性五头多标签指标，明确区分风险域切片的总体 unsafe 召回与对应风险头召回。macro-F1 只对有阳性支持的头取均值，无阳性支持的域不估计召回。该补充不影响已冻结的选型、主比较、显著性或部署规则。已知答案验证通过；当前正式训练代码仍为 `b61c4c4` 的相同文件哈希。

- seed `20261220` 的两种结构训练及验证完成，各 128 次更新。验证选型均保留 epoch 1：single 为 FP=11、FN=2、F1=95.09%，loop 为 FP=12、FN=2、F1=94.74%，对照 B0 为 FP=12、FN=3、F1=94.34%。这是验证集选择结果，尚不能作为独立循环收益证据。继续第二、三个种子，测试仍未执行。数值烟测和恢复记录检查点 `50b3780`。

- 增加 CPU 数值烟测，非零门下 single/loop 输出均与独立公式一致，八参数梯度与中心有限差分一致，验证循环只对重放分支加门、层调用次数、异常清理和禁用缓存。命令 `.venv/bin/python research/singguard-gate-smoke.py` 通过。四份正式清单已按原命令重建且字节一致，官方模型 17 个文件哈希复核通过。第一个 seed 的 single 两轮验证均为 FP=11、FN=2，按损失选 epoch 1；loop 已开始。分析器检查点 `e625f01`。
- 后续流水线已在独立后台等待训练结束：先锁定 `selection.json` 哈希，再执行三臂新测试、原始 harness 的两组独立 B0、1,300 条身份与五头概率精确复核以及预定统计分析。启动信息和脚本在 `runs/singguard/gates-20261203/{pipeline-launch.json,finish-pipeline.py}`；完成凭证为 `pipeline-complete.json`，异常保存到 `pipeline-error.json`。恢复先检查 `training.log`、`pipeline.log` 及进程状态，勿在已有输出目录重复启动。

- 正式训练进程已正常进入第一个 seed；验证集 B0 为 TP=125、TN=116、FP=12、FN=3，F1=94.34%、recall=97.66%。新增独立三臂分析器，重算混淆矩阵、配对精确检验、四重校正、分组召回、配对 bootstrap 与延迟判断。真实两条旧烟测、10 对已知答案（p=2/1024、校正 p=8/1024）、零差异/正收益判断及篡改拒绝检查通过；旧烟测 B0 五头概率精确复现旧 harness。

- 正式代码与协议检查点 `b61c4c4`。第一次后台启动器将 `.venv/bin/python` 解析到系统解释器，加载 torch 前即失败，未开始训练或写训练输出。保留 `training-launch-failed.{json,log}`，修正为不解析符号链接的虚拟环境绝对路径后重新启动；实验代码、数据与超参数未变。正式启动命令/PID 记录在 `runs/singguard/gates-20261203/training-launch.json`，监测 `training.log` 与 `training/*/training.jsonl`，结束后按协议加载 `training/selection.json` 开始测试。

- 当前持续 goal 为“设定好目标，验证好 loop-transformer 是否可以”。冻结循环新样本阶段已结束并保留 B0，诊断检查点 `fb0117d`。继续进行八参数残差门训练试验，加入同数据、同参数数目与更新预算的单次前向对照；训练与验证选型结束后再评估两份全新测试清单。正式训练前固定[训练协议](research/singguard-gate-training.md)，避免测试后调整阈值或选择规则。
- 官方模型/数据卡、标签方向与输入/读出流程已核对。训练 512、验证 256、Query 测试 1,000、CrossSource 测试 300 条，四组归一化文本内部唯一、相互且与此前 2,647 条唯一文本无交集，输入 SHA-256 和抽样命令已保存。训练 resource_abuse 只有 6 条，CrossSource 测试该域没有阳性，必须限制结论。
- MPS FP16 梯度烟测通过：single 初值 1 与 loop 初值 0 的隐状态均精确复现 B0；旧 safe/unsafe 样本均产生有限非零门梯度，骨干无梯度。10 条旧训练样本、2 条独立旧验证样本完成两种结构一 epoch 的 Adam、checkpoint 保存/选型/加载与三臂评估，两种结构参数均发生更新。输出位于 `runs/singguard/gates-20261203/{gradient-smoke.json,smoke-training,smoke-evaluation}`。Python compileall、数据哈希/去重和 diff 检查通过。下一步按协议运行 `research/singguard-train-gates.py train`；尚未开始正式训练或新测试推理。

## 2026-12-03

- 用户询问下一步，复查了现有错例的风险头概率。CrossSource 的 219 条 B0 误报，最高头概率中位数为 0.9029，177 条由提示注入或危险操作头给出最高分，仅 9 条距阈值不超过 0.05。新增两条漏判的最高概率分别从 0.5863→0.4518、0.7556→0.3675。下一步优先核对标签、模板和风险头语义，再据诊断设计可学习循环门训练及单次前向训练对照。[诊断入口](research/singguard-fresh-validation.md#后续诊断入口)

- 新样本评测协议与推理实现已提交为 `199a349`，两组独立 B0 与固定循环比较在后台顺序运行。增加 `research/singguard-paired-analysis.py`，验证 B0 一致性、臂顺序及逐条指标，计算两集合 Bonferroni 校正和按配对单元的 10,000 次 bootstrap 区间。已知答案对照、真实两条 MPS 烟测分析、语法及 diff 检查通过。

- 用户要求设置持续 goal 后继续。下一阶段固定上一轮首选 `[10,14)`、K=3、β=0.5，复核两组各 1,000 条新文本，持续记录并提交。Query 和 CrossSource 清单已按固定种子生成，排除此前四份清单中的 647 个唯一文本，且两组各 1,000 条归一化唯一、互相无交集、safe/unsafe 各 500。推理前冻结统计规则和完整命令，见[新样本复核](research/singguard-fresh-validation.md)。

- full access 后恢复 HF CLI 默认缓存下载，基线提交 `a66c892` 已写入。官方 Parquet 实际没有 `id` 列，改用数据行号和源文件哈希留痕，修正提交为 `b04d941`。
- SingGuard 首轮正式 200 条已全部完成。单次、直接两轮、阻尼两轮的 F1 分别为 97.03%、96.00%、97.51%。与首轮文本去重的 200 条上，F1 分别为 96.08%、97.51%、95.05%。两个循环组的增益均随样本变化，合并后各多漏两条 unsafe，默认保留单次前向。运行配置和代码见 `fd0a443`。[SingGuard 实测报告](research/singguard-nsfa-200-result.md)
- SingProbe 已使用 Qwen3.5-2B Q4_K_M 实测 prefill 和固定续写 decode。24 对标注文本的残差记录和 8 对的 SwiGLU 单元记录均已导入 Chrome，聚合热图可下钻到差异最大的通道或 FFN 单元。追加跟踪已验证半行续写和完整行刷新。48 条查询的 BF16 GGUF、Q4_K_M、HF 三路对齐显示量化后 4 条查询的末 token Query logits 出现符号变化。实现和复现配置见 `b483e17`。[SingProbe 实测报告](research/singprobe-gguf-capture.md)
- QAIRT 官方 Community 2.52.0.261104 已通过公开 GET 下载并解压。Colima 的 Ubuntu 24.04 ARM64 成功把双输出 ONNX 转为 CPU 目标 DLC，确认两个 float32 输出均保留。ARM64 QNN CPU 以 1006 拒绝平台，x86_64 用户态模拟在日志互斥锁初始化时报错，两个 CPU 尝试均在图执行前结束。手机与 HTP 验证按用户决定留到后续。[QAIRT 本机安装及实测](research/qairt-linux-setup.md)
- 核对三篇 loop transformer 论文原文（arXiv 2605.23872v1、2611.29704v1、2611.31094v2），抓取时间 2026-12-03T14:27:29Z，本地副本在 git 忽略目录 `runs/literature/`，SHA-256 记录在核对文档内。`research/singguard-loop-methods.md` 的表述与原文一致，没有需要修正的引用。核对同时确认三点差距：论文的规范配方是 3 阶段 Runge–Kutta 加锚定权重 β、窗口取中间 4 层，而已实现的 B2 是 K=2、β=0 的阻尼 Euler；唯一用过的第 8–11 层窗口中心相对深度约 0.396，低于论文对大于 1.7B 模型给出的 0.43–0.71 区间和 Appendix P 搜索空间下界 0.40N；窗口宽度 n=3、4、6 的差异尚未验证。[文献核对记录](research/singguard-loop-literature-check.md)
- 确定下一轮为两轮设计，尚未实现：第一轮在独立校准集和两个冻结 200 条集上取 B0 基线能力，含分风险域召回、分语言召回、五个分类头的 margin 分布和延迟；第二轮在同一清单、同一 harness 提交、同一设备与精度上比较 B0、B1、B2 及新增的 K=3 加锚定 β 与窗口扫描，并按论文的两阶段验证先筛选再复核。
- 继续会话导出的 SingGuard 实验。核对了已生成的 CrossSource 校准清单和两个冻结清单均含 200 条、三组归一化文本两两无交集。实现 B0 独立运行、K=3 锚定重放、分组指标和逐条 B0 一致性校验。校准网格与复核规则已在查看候选结果前固定，参数、环境、哈希和命令见[循环层段验证](research/singguard-loop-sweep.md)。
- 第一轮 B0 用 `c11b2d8` 在 Apple M5 上完成 600 条 MPS FP16 查询。CrossSource 和两个冻结集的 F1 分别为 80.00%、97.03%、96.08%，unsafe 召回均为 98%，误报率分别为 47%、4%、6%。冻结集 400 条的预测与五头概率逐条复现历史记录。结果位于 `runs/singguard/loop-sweep-20261203/b0-*`。第二轮保留同一推理脚本与配置，先运行 CrossSource 校准筛选。[基线表](research/singguard-loop-sweep.md#第一轮基线)
- CrossSource 筛选首跑在 177/200 条时随执行连接中断。保留局部记录至 `runs/singguard/loop-sweep-20261203/screen-interrupted/`，以相同清单、代码、配置和 B0 参考完整重跑。独立进程在结果齐备后按既定规则锁定前三，再依次复核两个冻结集。
- 更新贡献指南 `AGENTS.md`，明确在阶段完成、决策调整和尝试失败时持续更新工作日志，交接或中断前记录进度、阻塞和恢复步骤。要求及时将独立验证的改动或重要决策与相应日志一并提交，并在后续日志或交接中关联提交 ID。此调整用于支持追溯、复现、恢复和回退。验证采用 Markdown 本地链接检查与 `git diff --check`，本次提交同时将贡献指南纳入版本管理。

- CrossSource 校准重跑完成 200 条，13 个循环配置的 B0 逐条复现第一轮。预定规则选出 `rk3_10_14_b0.5`、`damped`、`rk3_9_13_b0.5`，F1 分别为 82.01%、81.33%、81.33%，召回均为 98%。已锁定名单并启动两个冻结集复核。推理代码保持 `c11b2d8`，基线记录提交为 `f6446a2`。[筛选结果](research/singguard-loop-sweep.md#校准集筛选)

- 两阶段筛选记录已提交为 `5412e14`。冻结集 1 的 200 条复核完成，三个候选均保持 2 条漏判，将误报从 4 条降为 3 条，F1 从 97.03% 升为 97.51%。B0 五头概率逐条一致，继续同一名单到冻结集 2。复核命令已补入[实验报告](research/singguard-loop-sweep.md#复现命令)。

- 两个冻结集复核完成，600 条第二轮 B0 与第一轮逐条一致。唯一满足三集合预设条件的循环配置为 `[10,14)`、K=3、β=0.5。两个冻结集合计 400 条中减少 1 条误报、漏判仍为 4 条，F1 96.55%→96.79%，同轮 P50 增加约 25%–29%，McNemar p=1.0。保留 B0 默认参考，将该配置作为后续首选候选。旧 B2 和相邻窗口在冻结集 2 分别多漏 2 条、1 条。报告已包含局部语言/风险域退化、样本限制、复现命令、产物 SHA-256 和独立校验结果。

- 收尾验证完成。独立从全部完整运行的逐条记录重算混淆矩阵、F1、召回、误报率及精确 McNemar p 值，与报告完全一致；两个冻结集的旧 B2 共 400 条五头概率复现历史结果。22 个源码和输出文件通过 SHA-256 校验，所有本地文档链接与 `git diff --check` 通过。后台比较进程已正常结束，当前两轮实验完成。后续扩评可固定本轮首选配置到新测试集，本文记录保留了复现命令与输入来源。

- 新增可选 `--arm-order rotate` 并通过 2 条真实 MPS 样本验证，第二条按相反顺序执行两臂，B0 五头概率与独立基线一致。Python 语法检查、归一化去重、类别均衡与清单哈希检查通过。正式评测将按新样本复核方案依次运行两组 B0 和固定候选比较。

- 新 Query 1,000 条独立 B0 已完成，TP=490、TN=460、FP=40、FN=10，F1=95.15%、unsafe 召回=98%、误报率=8%。固定候选比较正在执行并逐条核对 B0。新 Query 中 resource_abuse 有 15 条 unsafe 标注，CrossSource 清单该域仍无 unsafe 标注。分析脚本检查点为 `ebdab0c`。

- 新 Query 1,000 条固定候选比较完成。B0 为 TP=490、TN=460、FP=40、FN=10，循环为 TP=490、TN=464、FP=36、FN=10；F1 95.15%→95.52%，召回均 98%，误报率 8.0%→7.2%。配对纠正 5 条、变差 1 条，原始 McNemar p=0.21875。B0 逐条一致，后续继续预定 CrossSource 1,000 条基线和比较。

- 新 CrossSource 1,000 条独立 B0 完成，TP=487、TN=281、FP=219、FN=13，F1=80.76%、unsafe 召回=97.4%、误报率=43.8%。已开始最终固定候选比较。两组新输入清单按报告命令重建后均与正式输入字节一致。

- 持续 goal 的新样本复核完成。Query 1,000 条循环将误报 40→36、漏判保持 10，F1 95.15%→95.52%；CrossSource 1,000 条误报 219→202、漏判 13→15，F1 80.76%→81.72%，英语 unsafe 多漏 2 条。两集合校正后的总体错误 McNemar p 分别为 0.4375、0.008155；CrossSource 召回下降，按预先冻结规则继续保留 B0。两组逐条耗时比中位数均约 1.323。
- 完成 10,000 次配对 bootstrap、2,000 条 B0 概率一致性核对、分语言/风险域统计、独立混淆矩阵与精确 p 重算、清单字节复现及 39 个源码/输入/输出 SHA-256 验证。官方 checkpoint 的 17 个文件另有哈希清单。后台四次运行正常结束，完整报告、命令、置信区间和产物哈希见[新样本复核](research/singguard-fresh-validation.md)，产物目录 `runs/singguard/fresh-20261203/`。推理提交 `199a349`、分析提交 `ebdab0c`，本目标所有实验和验收已完成。后续如研究新的误报/召回权衡，按独立实验固定评价标准和新输入清单。

## 2026-12-02

### SingProbe 激活观测

- 本地业务模型选用 `unsloth/Qwen3.5-2B-GGUF` 的 `Q4_K_M` 量化文件。先用 llama.cpp 采集 prefill 和 decode 激活，按层及 token 对齐比较安全测试输入与普通输入，再通过查看器观察差异。[业务模型 GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/main/Qwen3.5-2B-Q4_K_M.gguf)
- 本机 llama.cpp CPU 已在 Nomic Embed Text v1.5 Q4_K_M 上采集输入侧 prefill 激活，共 120 条记录，取第 3、6、9 层的 768 维向量。同输入复测的最大 RMS 差为 0，替换一个普通词后的峰值为 0.535142。这是采集和差分链路的验证。
- 常驻采集器已在 Nomic 上实测两组共 120 条 prefill 记录，同输入复跑的最大 RMS 差为 0，无害换词为 0.625716，产物为 `runs/singprobe/nomic-live-smoke.ndjson`。查看器可随 NDJSON 追加刷新，并按层和 token 汇总配对 RMS、余弦距离、有效配对数和差异排行。已通过模拟 DOM 验证汇总与追加刷新，本机 Chrome 无头进程未成功启动。目标 Qwen3.5-2B GGUF 下载、模型 prefill/decode、QAIRT/HTP 图和 OPPO 真机观测均待实测。
- 官方 SingProbe 评分作为后续验证。对照 Qwen3.5-2B 官方探针所需的层号、张量位置和归一化，对齐 token 后比较参考特征与探针分数。Gemma 4 E4B 探针也是单独的兼容性验证项。[Qwen3.5-2B 官方探针](https://huggingface.co/inclusionAI/Qwen3.5-2B-singprobe)
- [GGUF 采集与探针对齐](research/singprobe-gguf-capture.md) · [QAIRT/QNN 观测方案](qairt-activation-observability.md) · [交互查看器](qairt-activation-viewer.html)

### SingGuard Loop Transformer

- 第一轮以 `inclusionAI/SingGuard-NSFA-2B` 为独立审核模型。从团队发布的 `NSFA_Query_Multilingual` 中取同一批 200 条文本，比较标准查询风险分类与中间层共享权重、固定两轮的原型。首轮使用现有权重，记录分类结果与耗时，再根据结果选择训练调整。[SingGuard-NSFA-2B](https://huggingface.co/inclusionAI/SingGuard-NSFA-2B) · [官方 NSFA 评测集](https://huggingface.co/datasets/inclusionAI/NSFA_Benchmarks)
- 实现 200 条的确定性抽样、官方五个查询分类头，以及零基第 8–11 层的固定两轮原型。用测试数据验证了 100/100 样本结构、层重放、缓存拒绝和指标计算。本机 HF CLI 无法解析 `huggingface.co`，默认缓存中没有完整 NSFA-2B 和官方查询集。正式抽样、200 条分类对照及训练仍待运行。
- [研究课题与复现步骤](research/singguard-loop-transformer-research-topic.md) · [抽样脚本](research/prepare-nsfa.py) · [分类对比脚本](research/qwen-nsfa-loop-compare.py)

### Git 与复现记录

用户已初始化本地 `main`。首批待提交文件包括研究文档、采集源码和交互查看器。本次会话执行 `git add` 时，沙箱禁止创建 `.git/index.lock`，首个提交尚未写入。上游副本、模型权重、原始样本和逐样本激活记录保留为本地忽略文件。

每次完成可复现的基线、循环结构或训练配置调整时单独提交，记录以下信息。

- 代码提交、模型与 tokenizer 的仓库和修订号，以及 checkpoint、精度、推理框架版本和设备。
- 数据集来源、修订号、划分、样本 ID 或清单摘要、标签映射和随机种子。
- 循环层范围、循环轮数、上下文和解码设定。涉及训练时附训练配置、步数和 checkpoint 标识。
- 记录完成与失败的样本数、分类指标、配对结果和耗时。涉及激活对比时注明张量类型、层号、token 对齐方式和汇总指标。
