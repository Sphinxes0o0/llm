# SingGuard 循环方法与对照实验

记录日期 2026-12-02。实验使用 SingGuard-NSFA-2B 的纯文本主干与官方 NSFA 查询分类头。业务模型激活观测由 SingProbe 课题记录。[SingGuard 课题计划](singguard-loop-transformer-research-topic.md)

## 冻结权重实验

令 `x₀` 为进入第 8 层的隐藏状态，`G = L₁₁ ∘ L₁₀ ∘ L₉ ∘ L₈` 为完整层块。层号从 0 开始，层块包含三层线性注意力和一层全注意力。每次求值使用同一序列的 token、位置编码和各层对应的掩码。输入和输出形状相同，可将整块残差定义为 `F(x) = G(x) − x`。[Qwen3.5 的 Transformers 实现](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [Training-Free Looped Transformers，第 2 节](https://arxiv.org/html/2605.23872v1#S2)

| 实验 | 给第 12 层的输入 | 中间块求值次数 |
| --- | --- | --- |
| B0 标准前向 | `a = G(x₀)` | 1 |
| B1 直接重放 | `G(a)` | 2 |
| B2 两步阻尼 Euler | `y = x₀ + 0.5(a − x₀)`，`b = G(y)`，`z = y + 0.5(b − y)`，输出 `z` | 2 |
| B2 锚定消融 | 同样求 `a` 和 `z`，输出 `βa + (1 − β)z`。可预先固定 `β = 0.5` | 2 |

论文将残差流看作 `dx/dt = F(x)`。B0 是步长为 1 的一步近似，B1 连续走两个单位步，B2 用两个半步估计同一单位时间的终点。论文式 (10) 定义均匀小步法，式 (13) 至式 (16) 用原模型输出约束终点。锚定系数为 0 时回到 B2，为 1 时输出 B0。表内 B2 选用第 8–11 层与两次块求值，便于和 B1 隔离更新方式的影响。论文主配方通常用三阶段，对部分 MoE 改用逐层迭代。[Training-Free Looped Transformers，第 2.2–2.3、3.1 节](https://arxiv.org/html/2605.23872v1#S2.SS2)

实现时保留第一次执行层块的输入 `x₀` 和输出 `a`，再以 `y` 作为第二次调用的输入。阻尼作用于整个端到端层块。若在第 8、9、10、11 层各自添加半步，内部张量会沿另一条路径变化。关闭 KV 和线性注意力的卷积／循环状态缓存，让每次求值以相同的完整查询前向条件从头计算。用关闭循环的执行验证 B0 与原始前向一致，再校验 B1 与 B2 各执行两次同一物理层块。逐 token 增量解码需要另行验证全注意力 KV 与线性注意力状态的保存、恢复和隔离。[Training-Free Looped Transformers，附录 C](https://arxiv.org/html/2605.23872v1#A3) · [Qwen3.5 的 Transformers 实现](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

### 首轮口径

- 沿用同一个 200 条 NSFA 官方查询文本清单。同一 checkpoint、模板、精度、设备和最终归一化表示进入官方五个分类头。任一查询风险域概率大于 0.5 时判为 unsafe。记录模型 revision、清单哈希、层范围、求值次数及阻尼或锚定系数。[NSFA 官方模型卡](https://huggingface.co/inclusionAI/SingGuard-NSFA-2B) · [NSFA 官方查询数据集](https://huggingface.co/datasets/inclusionAI/NSFA_Benchmarks)
- 用查询标签离线评分，只做分类前向。记录二分类 F1、精确率、召回率、误报率、预测翻转和延迟 P50/P95。若估计差值区间，按同语言和长度匹配的样本对重采样，所有实验臂共用重采样索引。转移到另一批样本前固定层段、步长和阈值。
- B1 与 B2 都运行 28 次解码层，标准前向为 24 次。多出的四次层调用与总体 FLOPs、墙钟延迟和峰值内存分别记录。混合注意力各层成本不同，层调用数适合描述执行深度。用相同设备测量模型预热后的计算延迟，记录输入长度，并区分 CPU 和 MPS 结果。锚定消融与任何后验调参放入单独实验记录。

## 两条训练分支

### 循环次数与残差门控

《Loop-Count Schedules in Looped Transformers》在标准预归一化层中保留第一轮完整残差。后续每轮分别用 `α_attn = sigmoid(θ_attn)` 和 `α_ff = sigmoid(θ_ff)` 缩放注意力与前馈残差。参数从 0.5 开始。训练从固定两轮、均匀采样 1–6 轮和均匀采样 2–4 轮三种设置对比。论文在 46M–110M 规模、约 20 亿训练 token 的语言建模实验中观察到，包含一轮样本时额外轮次更像小修正，从两轮起步时残差门通常更大。隐藏状态方向逐渐稳定仍可能伴随输出退化，因此输出概率和标签是提前退出的重要验证项。[Loop-Count Schedules，第 2、5、6 节](https://arxiv.org/html/2611.29704v1#S2)

SingGuard 后续可在独立训练集上比较固定两轮和 2–4 轮采样。Qwen3.5 的门控分别作用于混合注意力分支与前馈分支，保留第一轮作为对照。若目标包含单轮退出，训练与验证均覆盖单轮的分类效果。先对齐训练 token、可训练参数、优化器和训练计算量，再在独立验证集上定输出置信度和退出阈值。论文的静态 KV 对照来自标准全注意力，Qwen3.5 的线性注意力卷积和递推状态需要单独处理。[Loop-Count Schedules，第 5.4 节](https://arxiv.org/html/2611.29704v1#S5.SS4)

### LoopRes 的跨轮残差路由

LoopRes 在循环核心中对历史块的残差源做加权读取。对源向量 `vₛ`，内容键为 `RMSNorm(vₛ)`，结构键为与块及轮次关联的可训练向量 `kˡᵒᵒᵖₛ`。对来源维度做 `softmax(qᵀ RMSNorm(vₛ) + qˡᵒᵒᵖᵀkˡᵒᵒᵖₛ)`，用权重求和得到子层输入。来源包括前置块输出、最近 `W` 轮的块残差、当前轮已完成的块和当前块的部分残差。论文优先使用 `W = 1`，对 Qwen3.5-2B-Base 的数学和代码基准报告了 12.0 个百分点的平均分提升，使用了继续微调、循环中间半数层及约两倍计算预算。[LoopRes，第 2.4、3.1、3.3 节与表 4](https://arxiv.org/html/2611.31094v1#S2.SS4)

要验证 LoopRes 对 SingGuard 的价值，需要训练新的结构与内容查询、结构键和对应的残差通路，并与同训练数据、同预算、同起点的普通微调及门控循环并排比较。将固定阻尼 B2 保留作冻结权重对照。验证需测官方域分类和误报变化，尤其是跨语言与安全样本召回，保存可追溯的训练集划分、权重和配置。数学与代码上的收益只用于确定候选方法。[LoopRes，第 3.1 节](https://arxiv.org/html/2611.31094v1#S3.SS1) · [SingGuard 训练方案](singguard-loop-transformer-research-topic.md#训练方案)
