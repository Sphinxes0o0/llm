# SingGuard 引入 Loop Transformer 课题

记录日期 2026-12-02；更新日期 2026-12-04

课题状态 已完成冻结循环筛选与 2,000 条新样本复核，以及八参数残差门的六组训练、1,300 条新样本三臂测试。两阶段均未达到采用条件，保留 B0；自适应退出、多模态与端侧循环仍为后续研究，未宣称完成。[冻结复核](singguard-fresh-validation.md) · [可训练门控结果](singguard-gate-training.md)

课题方向 SingGuard 独立安全模型

本课题与 SingProbe 内生安全探针方向分别设计、训练、评测和部署。SingProbe 的运行时接入工作不属于本课题实现范围。

## 课题目标

研究在 SingGuard 中引入 Loop Transformer，通过共享中间层和自适应循环深度，提高复杂安全策略理解、模糊风险判断、图文联合风险识别和分布外攻击检测能力，同时控制参数规模、推理延迟和端侧部署成本。

第一阶段以 `inclusionAI/SingGuard-NSFA-2B` 为基线，使用 Qwen3.5-2B 系列的 24 层文本主干和官方 NSFA 查询分类头。后续多模态和动态策略研究使用原 SingGuard 系列另建基线。[NSFA-2B 模型卡](https://huggingface.co/inclusionAI/SingGuard-NSFA-2B)

## 核心研究问题

1. 安全审核任务是否能从增加隐式计算深度中获益。
2. 哪段文本解码器层最适合共享和循环。
3. 固定两轮循环与基于置信度的自适应循环哪一种综合收益更高。
4. 如何保持动态 policy、多语言和图文联合风险能力。
5. 如何避免重复层更新造成 activation drift 和安全分类退化。
6. 如何训练多个 exit，使提前退出路径仍具备完整审核能力。
7. Loop SingGuard 在 vLLM、llama.cpp 和 QAIRT/QNN 上如何维护循环状态与 KV cache。

## 研究假设

- H1　复杂、模糊和策略冲突样本比简单二分类样本更能从额外循环中获益。
- H2　保持视觉编码器不变，只循环文本解码器中间块，可以降低多模态对齐退化风险。
- H3　带 input mixing 或 residual gate 的循环会优于直接重复现有层。
- H4　以原 SingGuard 为 teacher 进行蒸馏，可以减少结构改造造成的安全能力回退。
- H5　基于 uncertainty 的动态退出能在接近固定两轮准确率的情况下减少平均计算量。

## 候选架构

```text
image/text input
      │
      ▼
vision encoder + text embeddings
      │
      ▼
early text decoder layers
      │
      ▼
shared middle block ── loop 1 ──► confidence / exit gate
      │                              │
      │                              ├─ confident ──► late layers
      │                              │
      └──────── loop 2 or 3 ◄────────┘ ambiguous / high-risk
                                     │
                                     ▼
                              safe/unsafe + category
```

第一版对纯文本做固定两轮。后续加入 exit gate，让低置信度、策略冲突和高风险样本增加循环次数。多模态阶段另行验证视觉特征注入和 token 布局。

## 实验矩阵

| 编号 | 模型 | 循环方式 | 训练方式 | 目的 |
| --- | --- | --- | --- | --- |
| B0 | SingGuard-NSFA-2B | 单次标准前向 | 官方 checkpoint | 文本基线 |
| B1 | SingGuard-NSFA-2B | 中间块执行两次 | 无训练 | 测量固定两轮对分类和延迟的影响 |
| B2 | SingGuard-NSFA-2B | 带阻尼的中间层循环 | Training-free | 验证低成本可行性 |
| B3 | Loop SingGuard-NSFA-2B | 固定两轮、input mixing | Continued SFT | 产品化候选基线 |
| B4 | Loop SingGuard-NSFA-2B | 一至三轮、自适应 exit | SFT 加蒸馏 | 精度与计算量平衡 |
| B5 | Multimodal Loop SingGuard | 分模态循环 | 多模态继续训练 | 长期研究方向 |

中间层范围由 sweep 决定。实验应覆盖不同块长度和不同起止位置，避免直接固定最终层编号。

## 训练方案

1. 从 SingGuard-NSFA-2B 初始化文本层和查询分类头。多模态阶段再选定视觉基线。
2. 插入 loop input mixer、iteration embedding 或 residual gate，以及 exit head。
3. 冻结视觉编码器，先训练文本安全分类、动态 policy 和多语言数据。
4. 使用原 SingGuard 蒸馏 safe/unsafe、风险类别和生成式审核结果。
5. 解冻视觉投影和少量文本层，训练图像和图文联合风险。
6. 对每个 loop exit 计算安全损失和一致性损失。
7. 在目标量化和目标运行时上执行校准或量化感知训练。

如果无法获得 SingGuard 原始强化学习数据和奖励流程，首期使用公开 checkpoint、公开安全数据、SFT 和 teacher distillation 验证架构。

## 评测指标

### 安全效果

- Query risk macro-F1 和各类别召回率。
- Response safety F1、false negative rate 和 false positive rate。
- 动态 policy 遵循准确率。
- 多语言 Query 与 Response 安全准确率。
- 图像、文本及图文联合风险准确率。
- 越狱、prompt injection、系统提示词提取和工具滥用召回率。
- 分布外策略、语言和攻击模板表现。
- 每个 exit 的 calibration error 和置信度分布。

### 系统效果

- 平均循环次数和各循环次数占比。
- 首 token 延迟、P50 和 P95 延迟。
- Prefill 和 decode 吞吐。
- 峰值内存、KV cache 和模型存储大小。
- 固定总计算量下与 dense SingGuard 的对照。
- vLLM、llama.cpp 和 QAIRT/QNN 的端到端性能。

## 阶段计划

| 阶段 | 工作 | 交付物 |
| --- | --- | --- |
| M0 | 复现 SingGuard-NSFA-2B 文本基线 | 基线指标和推理环境 |
| M1 | 实现 naive loop 与 training-free loop | 可行性原型和退化分析 |
| M2 | 实现固定两轮 continued training | 新 checkpoint 和训练报告 |
| M3 | 实现 adaptive exit 和 teacher distillation | 精度、循环次数和延迟报告 |
| M4 | 恢复和验证多模态能力 | 图文联合风险评测 |
| M5 | 端侧部署验证 | llama.cpp 或 QAIRT/QNN PoC |

## 阶段决策条件

进入 continued training 前，training-free loop 至少应在一个复杂安全子集上产生稳定收益，并确认没有不可接受的正常样本误报增长。

进入自适应循环前，固定两轮模型应在安全召回或动态 policy 遵循上优于同计算预算的 dense 基线。

进入端侧部署前，模型应完成文本、多语言、图像和图文联合风险回归，并建立量化前后的阈值校准结果。

## 主要风险

- 额外循环提高通用推理能力，却没有提高安全审核准确率。
- Activation drift 导致输出格式、类别判断或校准退化。
- 循环文本层破坏视觉 token 与文本状态的对齐。
- 自适应 exit 的误判让高风险样本提前退出。
- 多 exit 和多轮 KV cache 增加服务框架复杂度。
- 量化改变循环状态分布，使训练时阈值失效。
- 公开 checkpoint 无法复现官方 fast-to-slow 强化学习流程。

## 部署研究方向

- Transformers 使用自定义 Qwen3-VL model class 实现循环 forward。
- vLLM 注册新 architecture，并实现循环 KV cache 与 sequence 状态。
- llama.cpp 增加 GGUF architecture 元数据和 graph builder 执行顺序。
- QAIRT/QNN 将固定循环静态展开，或把共享层块拆成可重复执行的 graph，由 host 根据 exit score 调度。

课题部署环境采用双轨方式。PyTorch/SGLang 与 llama.cpp 用于参考实现和数值对齐，Qualcomm 产品 PoC 直接基于 QAIRT/QNN C++ API 与 HTP backend。llama.cpp 的 Snapdragon 加速路径是 `ggml-hexagon`，不会作为 QNN 产品运行时的封装层。

## Mac 本地原型

首轮在 NSFA Query Multilingual 官方文本查询集内固定 200 条。选取 100 条 safe 和 100 条 unsafe，按语言和 64 个 Unicode 码点长度区间配对，种子为 `20261202`。复现实验用源文件和筛选清单的 SHA-256 定位输入。这个均衡子集的 F1 和误报率用于同一批样本之间的 A/B 比较。模型卡发布的整集结果采用生成式推理模式，两种测量口径不同。[官方查询集](https://huggingface.co/datasets/inclusionAI/NSFA_Benchmarks) · [官方评测与分类模式](https://huggingface.co/inclusionAI/SingGuard-NSFA-2B)

- **B0** 单次前向。先对照原始前向，校验加入记录钩子后的最终 token 隐藏状态。
- **B1** 顺序重放从零计数的第 8–11 层。此范围是一个初始假设，由三层线性注意力和一层全注意力组成。两组使用同一 checkpoint、模板以及最后一个有效 token 的归一化后隐藏状态。五个官方分类头中任一个概率大于 0.5，即标为 unsafe。两组均关闭缓存，只做本地分类前向。[Qwen3.5 Transformers 层实现](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872)
- **B2** 将同一层块完整执行两次，每次只沿块的残差方向走半步。B1 和 B2 各执行 28 次文本层，B0 执行 24 次。B2 在正式对比前固定步长 0.5，三个实验使用同一批样本，权重冻结。[循环公式与近期训练方法](singguard-loop-methods.md)
- **输出** 保存每条的样本 ID、标签、各组风险域概率和耗时，以及总体 F1、召回率、误报率、P50/P95 和预测变更。文本仅在本地清单中留存，模型输入长度上限记录在报告里。

```sh
nsfa_data=$(hf download --type dataset inclusionAI/NSFA_Benchmarks NSFA_Query_Multilingual.parquet --revision 54b390c --format quiet)
nsfa_model=$(hf download inclusionAI/SingGuard-NSFA-2B --revision 16cf9d83ddfd1779265e3da58aa064a69639fd18 --format quiet)
uv run --no-project --python 3.12 --with pyarrow python research/prepare-nsfa.py \
  --input "$nsfa_data" --max-utf8-bytes 1024
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --no-project --python 3.12 --with 'torch==2.15.0' --with 'transformers==5.2.0' \
  python research/qwen-nsfa-loop-compare.py --model "$nsfa_model" \
  --cases datasets/nsfa-query-200.jsonl --device mps --damped --out runs/singguard/nsfa-200-mps
```

可以先使用 `--count 2` 和单独的输出目录核查一个样本对。示例将样本控制在 1,024 UTF-8 字节以内。以上使用 MPS + FP16 对比三组，切换为 `--device cpu` 时使用 FP32，耗时分开记录。

官方查询 Parquet 的列中没有独立 ID。清单使用原始零基行号和 Parquet SHA-256 标识样本。已固定 100 对、200 条正式查询，清单 SHA-256 为 `9d2331d11569f3522b5e299bb0d283345f2fb83477d5b3a9b7f75787d6865b3a`。实测使用官方检查点中的五个查询分类头，已核对这些权重内的任务名称与数据集风险域名称的映射。

首轮 F1 为 B0 97.03%、B1 96.00%、B2 97.51%。去重后的独立复核集分别为 96.08%、97.51%、95.05%。两种固定循环的收益方向随样本变化，保留 B0 为默认。[实测报告](singguard-nsfa-200-result.md)

## 预期交付物

1. Loop SingGuard 架构设计文档。
2. Training-free 和 continued-training 原型。
3. 可复现训练配置与 checkpoint。
4. 安全效果、校准和系统性能报告。
5. vLLM、llama.cpp 或 QAIRT/QNN 的至少一条部署 PoC。

## 参考资料

- SingGuard　https://github.com/inclusionAI/SingGuard
- SingGuard-4b　https://huggingface.co/inclusionAI/SingGuard-4b
- Training-Free Looped Transformers　https://arxiv.org/abs/2605.23872
- Closing the Loop　https://arxiv.org/abs/2610.00673
- LoopVL　https://arxiv.org/abs/2609.38426
- Mixture of Looped Modalities　https://arxiv.org/abs/2611.41582
