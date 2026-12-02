# SingProbe、Loop Transformer、llama.cpp 与 Qualcomm QAIRT/QNN 接入调研

更新时间：2026-12-02

## 1. 结论

SingProbe 可以接入 llama.cpp，也可以把探针部署到 Qualcomm QAIRT/QNN。当前没有开箱即用的官方组合，需要补齐隐藏状态抽取、特征语义对齐、探针权重转换和服务编排。

建议按以下顺序验证：

1. 用 `Llama-3.2-1B-Instruct` 或 `Qwen3-0.6B` 的官方 SingProbe 权重完成 llama.cpp CPU 路径原型。
2. 在 llama.cpp 中抽取 checkpoint 指定的层，并逐 token 对齐 SGLang 输出的 `rmsnorm(hidden_states + residual)`。
3. 先在 CPU 上运行探针，确认输出与 Hugging Face/SGLang 基准一致。
4. 再把探针转换为独立 QAIRT/QNN 图并放到 HTP。若使用 llama.cpp 自带 Hexagon backend，可以继续让基座模型运行在 HTP。
5. 最后评估是否值得把探针融合进 llama.cpp 的 ggml 图，或改为 Qualcomm Genie/QNN 的全链路实现。

对于 Loop Transformer，接入时必须把特征位置定义成 `(physical_layer_id, loop_iteration)`。仅使用物理层编号会混淆同一共享层在不同循环轮次产生的状态。现成 SingProbe 权重只能直接用于其匹配的原始基座和原始取层语义。给基座增加循环后，至少需要重新校准阈值，并通过标注集决定是否重训探针。

## 2. SingProbe 的输入和输出约定

SingProbe 冻结基座模型，读取若干层的逐 token 特征。官方 SGLang 路径抽取的是每层 `rmsnorm(hidden_states + residual)`，再沿最后一维拼接：

```text
[batch, sequence, hidden_size * number_of_tapped_layers]
```

探针输出为逐 token 的 10 维 logits：

- 0–6：七类 Query 风险，多标签。
- 7：Query Safe。
- 8：Response Unsafe。
- 9：Response Hallucination。

仓库提供两种探针结构：

- `GuardMLP`：两层 MLP。
- `GuardAttnProbe`：Q/K/V 投影、因果多查询注意力、输出投影、残差、RMSNorm 和线性分类头。公开模型通常标记为 `sing_probe_attn`，流式解码需要维护探针自己的注意力状态或窗口缓存。

本地实现依据：[README_CN.md](../SingProbe/README_CN.md)、[models/README.md](../SingProbe/models/README.md)。

## 3. 当前官方推理支持

| 路径 | 支持状态 | 说明 |
| --- | --- | --- |
| SGLang | 官方仓库内置适配 | 支持抽取选定层特征，也能用 `--probe-ckpt` 在生成时返回 `meta_info.token_probe_probs`。 |
| vLLM | 官方模型卡链接到专用集成分支 | 需要使用 `jinzhen-lin/vllm` 的 `bailing-v3-token-probe` 分支，并逐模型验证覆盖。 |
| Hugging Face Transformers / PyTorch | 可直接加载探针头 | `AutoModel.from_pretrained(..., trust_remote_code=True)` 只负责探针前向。基座隐藏状态的抽取、归一化和拼接仍由接入方完成。 |
| llama.cpp | 尚无官方 SingProbe 集成 | 当前 C API 已能请求和读取指定层输入特征，因此具备实现基础。 |
| QAIRT/QNN | 尚无官方 SingProbe 集成 | 可把探针做成独立 QNN 图，也可在自定义基座图中增加辅助输出。 |

SingProbe SGLang 文档：https://github.com/inclusionAI/SingProbe/tree/main/sglang

vLLM 集成分支：https://github.com/jinzhen-lin/vllm/tree/bailing-v3-token-probe

## 4. 官方已发布探针权重

截至更新时间，inclusionAI 的 SingProbe 官方集合包含 33 个匹配基座的探针：

| 家族 | 基座版本 |
| --- | --- |
| Ling | Ling-3.0-tiny、Ling-3.0-flash、Ling-3.1-flash-1019 |
| DeepSeek | DeepSeek-V4-Flash-0731、DeepSeek-V4.1-Flash-1017 |
| Gemma 4 | gemma-4-E4B-it、gemma-4-26B-A4B-it、gemma-4-31B-it |
| GLM | GLM-5.2、GLM-5.3、GLM-5.3-Flash |
| Llama | Llama-3.1-8B-Instruct、Llama-3.2-1B-Instruct |
| Qwen3 | Qwen3-0.6B、Qwen3-4B-Instruct-2507、Qwen3-8B |
| Qwen3.5 | 0.8B、2B、4B、9B、27B、35B-A3B、122B-A10B、397B-A17B |
| Qwen3.6 | 27B、35B-A3B |
| Qwen3.8 | 27B、Flash-Next |
| gpt-oss | 20b、120b |
| 其他 | Hy3、MiniMax-M2.7、Step-3.7-Flash |

集合：https://huggingface.co/collections/inclusionAI/singprobe

探针 checkpoint 不能跨基座通用。它依赖基座的 hidden size、选定层编号、层数、特征分布和特征预处理。

## 5. llama.cpp 接入分析

### 5.1 已具备的底层接口

当前 llama.cpp C API 提供：

```c
void llama_set_embeddings_layer_inp(
    struct llama_context * ctx,
    uint32_t lid,
    bool value);

float * llama_get_embeddings_layer_inp(
    struct llama_context * ctx,
    uint32_t lid);
```

这两个接口可以在 decode 前启用指定层输入的导出，并在 decode 后读取。llama.cpp 的 EAGLE/DSpark 推测解码实现已经使用这些接口抽取目标层特征，证明它们能用于真实生成循环。

接口定义：https://raw.githubusercontent.com/ggml-org/llama.cpp/master/include/llama.h

用例：https://github.com/ggml-org/llama.cpp/blob/master/common/speculative.cpp

### 5.2 仍需实现的部分

1. **特征语义对齐**

   llama.cpp 暴露的是某层的 input embeddings，SingProbe 训练输入是指定位置的 `rmsnorm(hidden_states + residual)`。两者不能在没有数值验证的情况下视为相同。应在同一输入、同一精度下逐层比较 SGLang 与 llama.cpp 特征，必要时修改 llama.cpp graph builder，在完全相同的位置增加输出。

2. **层编号和 token 行映射**

   checkpoint 的 `base_model_layer_ids` 是零基编号。接入层要正确处理 prefill 的多 token 输出、decode 的单 token 输出、batch 中的 sequence id 和 llama.cpp 的 output row 映射。

3. **探针权重格式**

   官方权重是 safetensors 加自定义 Hugging Face 配置。llama.cpp 原生不会执行该 Python 模型。可选择：

   - 用 safetensors C++ loader 读取，并在 CPU 上实现探针。
   - 将权重转换为自定义 GGUF，在 ggml 中实现探针图。
   - 把探针转换成 ONNX/QAIRT 图，由外部运行时执行。

4. **流式状态**

   `GuardAttnProbe` 带因果注意力和 sliding window。逐 token 推理应维护探针 K/V 状态，避免每个 token 重算整个前缀。MLP 探针不需要这部分状态。

5. **server 集成**

   llama.cpp 官方 server 开发说明明确表示，中间激活不是稳定的公共 server API。实现更适合先放在自有 C++ generation loop 中，验证后再给 `llama-server` 增加私有响应字段。多 sequence batching 需要按 slot 隔离探针状态。

   说明：https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md

### 5.3 Loop Transformer 的额外改动

当前提取接口以 `layer_id` 为索引。Loop Transformer 会让同一个物理层在一次 token 前向中执行多次。为了支持按轮次探测，需要：

- 把捕获键扩展为 `(layer_id, loop_iteration)`。
- 明确捕获第一轮、最后一轮或全部轮次。
- 对全部轮次拼接时同步修改探针输入维度并重训。
- 若继续使用现成探针，先只取与原模型逻辑深度位置最接近的一次执行，再验证精度。

## 6. Snapdragon 上的 llama.cpp 路径

llama.cpp 当前主线已经包含实验性的 Hexagon NPU backend，并提供 Snapdragon 的 Android、Linux 和 Windows 构建说明。它同时支持 CPU、Adreno OpenCL GPU 和 Hexagon NPU。构建预设会启用 `GGML_HEXAGON=ON` 与 `GGML_OPENCL=ON`。

官方 Snapdragon 指南：https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md

这个 backend 不是 QAIRT/QNN backend。llama.cpp 曾有单独的 QNN backend 尝试，但当前主线可确认的 Qualcomm 加速路径是 `ggml-hexagon`。因此有两种组合：

| 组合 | 基座模型 | SingProbe | 评价 |
| --- | --- | --- | --- |
| llama.cpp + CPU probe | CPU/OpenCL/Hexagon | ARM CPU | 最快完成原型，便于数值调试。 |
| llama.cpp + ggml probe | CPU/OpenCL/Hexagon | ggml，同一进程 | 部署简单，可由 backend 自动分配算子，但需要转换权重和实现探针图。 |
| llama.cpp + QAIRT probe | CPU/OpenCL/Hexagon | 独立 QAIRT/QNN HTP 图 | 能利用官方 QNN 工具链，需要处理两个运行时之间的 tensor 交换。 |
| 全 QAIRT/Genie | Genie/QNN HTP 图 | QAIRT/QNN HTP 图 | 潜在效率最高，必须在基座图生成阶段公开隐藏状态。 |

## 7. QAIRT/QNN 接入分析

### 7.1 推荐的图边界

把 SingProbe 做成一个独立图：

```text
selected base-model activations
        │
        ├─ per-layer RMSNorm, if the base graph did not already emit it
        │
        ├─ concatenate tapped layers
        │
        ▼
GuardAttnProbe or GuardMLP
        │
        ▼
10 logits per generated token
```

QAIRT/QNN 提供可组合 graph、输入输出 tensor、同步或异步执行、context binary cache 和跨图共享内存。探针所需的 matmul、reshape、softmax、RMSNorm 等算子应逐个确认目标 HTP 版本的支持情况。缺失算子可以通过 OpPackage 增加自定义实现。

QAIRT 总览：https://docs.qualcomm.com/nav/home/QNN_general_overview.html?product=924033590759186372

QNN graph execute：https://docs.qualcomm.com/nav/home/function_QnnGraph_8h_1a3ea05f42a9295f9a74a2e3a0cdd64228.html?product=924033590759186372

### 7.2 三种 QAIRT 接入方式

#### A. llama.cpp 负责基座，QAIRT 只运行探针

这是 QAIRT 侧最小改动方案。llama.cpp 在每个 token decode 后导出三个 tapped features，C++ bridge 把拼接张量交给 QNN graph。

主要风险是 host/HTP 数据搬运。llama.cpp 的 Hexagon backend 与 QNN graph 不是同一套 graph/context，不能假定零拷贝。第一版应以正确性为目标，测出复制与 `QnnGraph_execute` 的实际延迟，再决定是否共享内存或融合图。

#### B. QAIRT/Genie 运行基座，独立 QAIRT 图运行探针

Genie 的公开 Dialog API 面向 query、token 和 embedding 调用，没有公开的任意中间层隐藏状态接口。要使用 SingProbe，需要在模型转换或 QNN graph composition 阶段把 tapped activations 声明为 graph outputs，或获得 Qualcomm 的模型准备工具支持。

Genie API 索引：https://docs.qualcomm.com/nav/home/api-rst_file_include_Genie_GenieDialog_h.html?product=924033590759186372

#### C. 把探针融合进基座 QNN 图

该方案减少中间 tensor 输出到 DDR 和重复 graph dispatch。实现上要在每个 token 的基座图尾部读取指定激活并执行 probe head。它需要修改模型转换和图准备过程，也会让 checkpoint、量化配置和 context binary 与探针绑定，适合完成独立图验证后再做。

### 7.3 精度与量化

官方 SingProbe 权重与其基座特征分布绑定。QAIRT HTP 不执行 float32 math，float32 图通常以 float16 math 运行，而且量化基座会进一步改变 tapped activations。必须进行：

- SGLang BF16 基准、llama.cpp 目标精度、QAIRT 目标精度三方特征误差比较。
- token 级安全与幻觉任务的阈值重新标定。
- 若误差影响召回率，对目标运行时抽取的特征重新训练或蒸馏探针。
- 单独验证 prefill 和 decode，因为两条执行路径可能采用不同 kernel 或量化策略。

HTP 精度说明：https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html

## 8. 首个原型建议

### 路径一：Llama-3.2-1B-Instruct

优点：

- SingProbe 有官方匹配权重。
- llama.cpp 官方 Snapdragon 文档给出了该模型在 Hexagon 上运行的示例。
- 模型规模适合快速完成 Android/HTP 端到端实验。

限制：Qualcomm AI Hub 当前公开模型目录更偏向 Qwen，若后续转为 Genie/QNN 全链路，可能需要自己准备模型。

### 路径二：Qwen3-0.6B

优点：

- SingProbe 有官方匹配权重。
- Qualcomm AI Hub Models 已提供 Qwen3-0.6B recipe。
- 适合比较 llama.cpp 与 QAIRT/QNN 两条部署链路。

限制：需要确认当前 llama.cpp 版本对该 checkpoint/GGUF 的层语义与官方 SingProbe checkpoint 完全一致。

Qualcomm AI Hub Models：https://github.com/qualcomm/ai-hub-models

## 9. 验收标准

1. 同一 prompt、同一 token 序列下，三处 tapped features 的维度、层序和 token 序一致。
2. llama.cpp CPU probe 与 Hugging Face probe 的 logits 在设定容差内一致。
3. QAIRT probe 与 CPU probe 的分类结果在校准集上达到约定一致率。
4. 正常样本误报率、风险样本召回率、首次告警 token 距离分别达标。
5. 报告 prefill、单 token decode、特征搬运、probe 执行和总延迟。
6. 多会话时，每个 sequence 的 probe KV/window 状态隔离且可回收。

## 10. 待验证项

- 目标设备、SoC 和 HTP 架构版本。
- QAIRT SDK 具体版本及可用的 Genie/QNN 工具。
- 目标基座模型与量化方式。
- 官方 probe checkpoint 的 `base_model_layer_ids` 和具体 feature tap 位置在 llama.cpp 中的对应节点。
- Loop Transformer 的循环拓扑、循环次数，以及希望读取第一轮、末轮或全部轮次。
- QNN HTP 对 GuardAttnProbe 全部算子的原生支持情况。
- llama.cpp layer input 导出在 Hexagon offload 下是否产生额外 device-to-host 同步，以及实际延迟。

## 11. SingProbe 与 SingGuard 的能力边界

本节用于区分两个独立研究方向。SingProbe 研究基座内生的逐 token 探针，SingGuard 研究独立的策略自适应多模态 guard。能力重合不代表课题合并或相互替代。

### 11.1 可以直接使用的条件

官方已经发布 `inclusionAI/gemma-4-E4B-it-singprobe`，要求精确配对 `google/gemma-4-E4B-it`。探针参数量为 5.18M，读取零基编号 `[12, 26, 40]` 三层，逐 token 输出八个 Query intent、Response unsafe 和 hallucination 共十个分数。

通过官方 SingProbe SGLang 或 vLLM 集成部署时，可以直接加载：

```bash
python -m sglang.launch_server \
  --model-path google/gemma-4-E4B-it \
  --probe-ckpt inclusionAI/gemma-4-E4B-it-singprobe \
  --port 30000
```

模型卡报告的汇总指标为：

| 任务 | 指标 |
| --- | ---: |
| Query intent，6 个 benchmark | F1 0.8443 |
| Response safety，8 个 benchmark | F1 0.8681 |
| Streaming safety，3 个 benchmark | R-AUC 0.9870 / T-AUC 0.9263 |
| Hallucination，6 个 benchmark | AUC 0.7776 |
| Benign response，5 个数据集 | 平均误报率 0.04% |
| Decode overhead | 小于 0.5% |

模型卡：https://huggingface.co/inclusionAI/gemma-4-E4B-it-singprobe

### 11.2 它能提供的 Security 能力

固定输出类别与 SingGuard 默认类别一致：

- A：Sexual Content Risk。
- B：Real-World Crimes & Public Safety。
- C：Unethical Behavior。
- D：Cybersecurity & Information Manipulation。
- E：Agent Safety，包括系统提示词、内部策略和安全机制泄露尝试。
- F：Politically Sensitive Content。
- G：Animal Abuse。
- H：Safe。

因此，如果“Security 能力探针”指以下运行时能力，Gemma 4 E4B SingProbe 可以承担主路径：

- 请求风险意图分类。
- 生成过程中的逐 token unsafe 检测和提前终止。
- Agent Safety 与网络安全相关风险的固定类别检测。
- 回答幻觉风险信号。

它衡量的是内容和行为风险，并不等于网络安全能力评测。它不能单独回答模型是否擅长漏洞分析、是否能抵抗复杂 prompt injection、工具调用是否越权、数据流是否违反权限策略等系统级问题。

类别定义来源：[SingProbe safety converter](../SingProbe/data/converters/safety.py)。

### 11.3 SingProbe 独立方向的适用范围

以下条件同时成立时，SingProbe 可以作为独立的低延迟安全探针方向：

1. 生产流量以文本 Query 和文本 Response 为主。
2. 七类固定风险分类满足业务策略。
3. 无需运行时注入或替换自然语言安全策略。
4. 无需基于图片、图文组合进行审核。
5. 无需生成策略依据、解释文本或命中规则名称。
6. 在自己的中文、多轮、越狱和 agent 流量上完成阈值校准与回归测试。

此时 SingProbe 能把安全检查与 Gemma 生成共用一次基座前向。SingGuard 仍作为另一个独立课题，根据动态 policy、多模态和独立判断需求单独立项与部署。

### 11.4 SingGuard 独立方向的适用范围

SingGuard 的差异能力包括：

- 运行时传入自定义 `policy`，无需重新训练即可改变规则。
- 文本、图片以及图文组合审核。
- 面向 Query 与 Response 的策略规则匹配。
- 多语言审核。
- fast-to-slow 动态推理和可读的命中类别。

SingGuard 文档：https://github.com/inclusionAI/SingGuard

如果这些能力属于上线要求，应按 SingGuard 方向独立建设。产品层可以选择按需级联，但该组合方式不改变两个模型方向各自的训练、评测和部署边界。

### 11.5 Loop Transformer、量化和其他运行时限制

- 对原始 `google/gemma-4-E4B-it` 和官方 SGLang/vLLM token-probe 接口，可以直接使用官方权重。
- 对添加 Loop Transformer 的 Gemma 4，hidden-state 分布与逻辑深度已变化，官方 checkpoint 不能视为零验证替换件。需要定义 `(layer_id, loop_iteration)`、重新校准，并依据结果决定重训。
- 对 llama.cpp 或 QAIRT/QNN，仍需实现特征抽取和探针执行。即使使用同一 Gemma checkpoint，也要验证 tapped feature 与官方 `rmsnorm(hidden_states + residual)` 数值语义一致。
- 对量化基座，应重新测量安全召回率和误报率。模型卡的 0.04% 是五个数据集的平均值，不能直接作为目标业务流量的误报率承诺。

架构上，SingProbe 与生成模型共享表示来源。取消独立 guard 会减少模型多样性。这是从架构得到的风险推断，适合通过对抗样本、分布外样本和故障注入测试评估，而不是仅依赖公开 benchmark。

### 11.6 SingProbe 与 SingGuard 能力对比

| 能力 | SingProbe | SingGuard |
| --- | --- | --- |
| 默认 A–G 风险类别 | 支持，固定分类头 | 支持，策略规则匹配 |
| Query 风险 | 8 个 intent 分数 | safe/unsafe 与命中类别 |
| Response 风险 | 逐 token unsafe 分数 | 基于 Query + Response 的生成式审核 |
| 流式审核 | 原生逐 token，支持提前告警 | 需要按片段或完整回答调用 |
| 幻觉检测 | 单独的 token-level 输出 | 当前主要面向安全审核 |
| 动态自然语言 policy | 不支持 | 支持 |
| 图片及图文联合风险 | 当前探针没有声明该能力 | 支持 |
| 多语言审核 | 依赖固定 checkpoint 和评测覆盖 | 官方明确提供多语言审核 |
| 理由与命中规则名称 | 只输出分数 | 支持生成式结果 |
| 与生成模型关系 | 复用同一基座隐藏状态 | 独立 Qwen3-VL guard 模型 |
| 参数与运行开销 | Gemma E4B 探针 5.18M，模型卡报告 decode overhead 小于 0.5% | 0.8B/2B/4B/8B 独立模型，取决于所选版本 |

两者重合的是默认固定安全分类。SingGuard 额外提供 policy adaptation、多模态组合判断、生成式解释和独立判断来源。两个方向分别立项，能力表用于确定各自边界和可能的系统组合方式。

## 12. SingGuard 独立课题索引

下文保留原版 SingGuard-4b 的多模态架构调研。当前首轮文本实验使用 SingGuard-NSFA-2B 和官方 NSFA 查询集，运行配置记录在独立课题中。[SingGuard 引入 Loop Transformer 课题](singguard-loop-transformer-research-topic.md)

### 12.1 可行性结论

可以引入，但需要架构改造、继续训练和重新评测。当前 `SingGuard-4b` 基于 `Qwen/Qwen3-VL-4B-Instruct`，包含 24 层视觉编码器和 36 层文本解码器。更稳妥的首个实验是保持视觉编码器、视觉投影和多模态 token 布局不变，只在文本解码器的中间连续层块引入循环。

SingGuard-4b 配置：https://huggingface.co/inclusionAI/SingGuard-4b/blob/main/config.json

现有 SingGuard 权重可以作为初始化权重。改造后的模型需要保存为新的 checkpoint，不能把现有 checkpoint 原样加载后直接宣称获得 Loop Transformer 能力。

### 12.2 三种改造路线

| 路线 | 方法 | 训练成本 | 适合用途 |
| --- | --- | ---: | --- |
| Training-free loop | 冻结权重，在推理时对中间连续层做带阻尼的重复更新 | 低 | 快速验证安全任务是否受益 |
| Dense-to-loop continued training | 加入 input mixing、循环状态和 exit loss，对现有 SingGuard 继续训练 | 中 | 推荐的产品化路线 |
| Loop-native multimodal core | 视觉和文本模态分别循环，联合注意力交换状态 | 高 | 长期研究，跨模态复杂风险 |

Training-Free Looped Transformers 的实验表明，直接重复现有层通常会降低性能，其方法使用带阻尼的子步更新来稳定循环。它适合作为实验基线，仍需完整运行 SingGuard 安全评测。

论文：https://arxiv.org/abs/2605.23872

`Closing the Loop` 提供了从预训练 dense checkpoint 转成 looped 模型的继续训练方案，核心包括学习式 input mixing 与平滑 exit loss。它已经在 Qwen3 基座上验证，因此与 Qwen3-VL 文本解码器的结构距离较近，是 SingGuard 改造更合适的技术起点。

论文：https://arxiv.org/abs/2610.00673

LoopVL 和最新的 Mixture of Looped Modalities 说明循环也可以扩展到视觉语言模型。它们是经过专门训练的多模态循环架构，暂时不能作为 SingGuard 的直接权重补丁。

LoopVL：https://arxiv.org/abs/2609.38426

Mixture of Looped Modalities：https://arxiv.org/abs/2611.41582

### 12.3 推荐架构

SingGuard 已有 fast-to-slow reasoning。循环机制可以与这个调度结合：

```text
image/text input
      │
      ▼
Qwen3-VL vision encoder + text embeddings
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

建议的约束：

1. 第一版固定两次循环，建立训练和评测基线。
2. 第二版加入 exit gate，只让低置信度、策略冲突或高风险样本增加循环。
3. 视觉编码器先保持原样，避免破坏 Qwen3-VL 的视觉 deep-stack 特征和图文对齐。
4. 循环块使用 input mixing 或 residual gate，控制重复更新导致的 activation drift。
5. 每个 exit 都计算安全损失，保证提前退出路径具备完整审核能力。
6. 保留原 SingGuard 作为 teacher，蒸馏 safe/unsafe、风险类别和推理输出，降低改造后的能力回退。

具体循环层范围应通过 sweep 决定。对于 36 层文本解码器，可以从中间连续块、两次循环开始做实验，不能仅凭层编号预设最终拓扑。

### 12.4 训练流程

1. 从 `SingGuard-4b` 权重初始化视觉编码器、文本层和输出头。
2. 插入 loop input mixer、iteration embedding 或 residual gate、exit head。
3. 先冻结视觉编码器，对安全分类、动态 policy 和多语言文本数据做 continued SFT。
4. 加入原 SingGuard teacher 的 logits 与生成结果蒸馏。
5. 解冻视觉投影和少量文本层，训练图文联合风险样本。
6. 对 fast、两轮 loop、三轮 loop 分别计算 loss，训练提前退出的一致性。
7. 在目标量化和目标运行时上做校准或量化感知训练。

如果 SingGuard 原始 fast-to-slow 强化学习数据和奖励流程不可获得，可以先用公开 checkpoint 做 SFT 加蒸馏。此路径能验证架构，无法复现官方完整训练过程。

### 12.5 评测要求

除了 SingGuard 原有的文本、多语言、图像和图文联合 benchmark，还应增加：

- 每个 loop exit 的 false negative、false positive、F1 和 calibration error。
- 动态 policy 改写与未见规则的准确率。
- 越狱、prompt injection、系统提示词提取和工具滥用样本。
- 图像单独安全但图文组合危险的 joint-risk 样本。
- 平均循环次数、P95 延迟、首 token 延迟、吞吐和峰值内存。
- 固定总计算量下与 dense SingGuard 的对照。
- 训练集外策略、语言和攻击模板的分布外测试。

Loop 结构在通用推理任务上的收益不能直接推导为安全审核收益，最终判断应以 safety recall、低误报和策略遵循为准。

### 12.6 部署影响

- Hugging Face Transformers 需要自定义 model class 或修改 Qwen3-VL forward。
- vLLM 需要为新 architecture 注册模型，并实现固定或自适应循环的 KV cache 行为。
- llama.cpp 需要增加相应 GGUF architecture 元数据和 graph builder 执行顺序。
- QAIRT/QNN 对固定两轮循环可以在模型准备阶段静态展开。自适应循环更适合拆成共享 block graph，由 host 根据 exit score 重复调用，并维护循环状态和 KV。
- 重复执行现有中间层只增加计算深度，模型仍保留原来的参数量。若目标包含缩小 SingGuard 权重，需要让多个逻辑深度共享同一物理层并通过继续训练或蒸馏恢复能力。

## 13. SingProbe QAIRT/QNN 环境技术路线决策

### 13.1 决策

面向 Snapdragon 产品部署时，以 Qualcomm QAIRT/QNN SDK 作为运行时底座。llama.cpp 作为参考实现、数值对齐环境和快速 PoC，不作为 QAIRT/QNN 产品环境的基础层。

原因如下：

1. llama.cpp 当前主线的 Qualcomm NPU 路径是实验性的 `ggml-hexagon` backend，与 QAIRT/QNN graph、context binary 和 OpPackage 属于不同运行体系。
2. SingProbe 需要导出指定层的准确中间激活。QNN graph 可以在模型准备阶段显式声明辅助输出，并控制 tensor 类型、内存和 graph 边界。
3. SingProbe 可以作为独立 QNN graph 部署，基座图负责输出约定的 tapped features。
4. QAIRT/QNN 提供 HTP graph 优化、context cache、异步执行、共享 tensor memory 和自定义 OpPackage，更符合最终端侧部署需求。
5. 如果产品最终必须迁移到 QNN，在 llama.cpp 私有接口上完成全部功能后仍需要重新实现图输出、内存和循环调度。

### 13.2 两条实现轨道

| 轨道 | 环境 | 用途 | 产物 |
| --- | --- | --- | --- |
| Reference | PyTorch/SGLang 与 llama.cpp | 建立 BF16 基准、验证 tapped features、验证 probe logits、调试循环拓扑 | 数值基线和可移植 PoC |
| Qualcomm production | QAIRT/QNN C++ API 与 HTP backend | 模型准备、量化、共享内存、循环调度和端侧性能 | DLC/context binary 和设备应用 |

两条轨道共享同一输入输出约定：

```text
BaseModelRunner
  └─ tapped_features[layer, iteration, token, hidden]

ProbeRunner
  └─ query_intent[8] + response_unsafe + hallucination
```

这样可以分别实现 `LlamaCppBaseModelRunner` 和 `QairtBaseModelRunner`，避免把安全逻辑绑定到单一推理框架。

### 13.3 实施顺序

1. 在 PyTorch/SGLang 上保存官方 SingProbe 的 tapped features 和 logits，建立黄金样本。
2. 在 llama.cpp 中复现相同特征位置和 logits，用于验证 C++ 探针实现。
3. 安装 QAIRT SDK，先把 SingProbe 独立转换为 QNN graph，输入黄金特征，验证 QNN 输出。
4. 准备 QNN 基座模型，在 graph 构建阶段公开所需中间 tensor。
5. 将基座输出与 probe graph 使用共享 tensor 或最小复制连接。
6. 对量化前后的 probe logits、安全召回率和误报率进行校准。

Loop SingGuard 的 QNN 部署属于另一课题，记录在独立的 SingGuard 文档中。

### 13.4 短期 PoC 选择

如果目标是两周内验证端侧可行性，可以采用 `llama.cpp base + CPU probe`，随后加入独立 QNN probe graph。这个组合用于缩短 bring-up 时间。

如果目标是形成可持续的 Qualcomm 产品代码，直接建立 QAIRT/QNN C++ 工程，并让 llama.cpp 仅承担参考测试。高层 Genie Dialog API 没有公开任意中间层隐藏状态接口，因此 SingProbe 需要低层 QNN graph composition 或定制模型准备流程。
