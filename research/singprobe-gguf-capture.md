# SingProbe 业务模型激活采集

这里验证 Qwen3.5-2B 的 llama.cpp 文本图能否按 token 读取残差向量，并用同一记录格式做成对比较。采集器保存层、token ID、绝对位置、对齐位置和通道数值，查看器计算 RMS 差与余弦距离。它输出的是模型激活，安全打分需要另外验证官方探针的特征映射与 logits。

| 文件 | 用途 |
| --- | --- |
| `Qwen/Qwen3.5-2B` | 官方 SingProbe 搭配的原始生成模型，用于建立特征和 logits 参考 |
| `unsloth/Qwen3.5-2B-GGUF` 的 `Qwen3.5-2B-Q4_K_M.gguf` | 本地 llama.cpp 采集使用的量化文本图 |
| `inclusionAI/Qwen3.5-2B-singprobe` | 独立的 4.2M BF16 探针检查点，按顺序读取零基 `[6, 14, 22]` 三层，每层 2048 通道，输出 10 个逐 token logits |

[量化文件](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/main/Qwen3.5-2B-Q4_K_M.gguf) · [官方探针模型卡](https://huggingface.co/inclusionAI/Qwen3.5-2B-singprobe) · [探针配置](https://huggingface.co/inclusionAI/Qwen3.5-2B-singprobe/blob/main/config.json)

## 本地冒烟测试

在工作区根目录编译采集器。以下命令适用于本机的 Homebrew llama.cpp build 12359，提交 `b1b770d90`。下载使用 `hf` 的默认缓存。指定的 GGUF 文件会校验官方文件页记录的 SHA-256。

```bash
mkdir -p build
clang++ -std=c++17 -O2 \
  -I/opt/homebrew/opt/llama.cpp/include -I/opt/homebrew/opt/ggml/include \
  research/llama-activation-capture.cpp \
  -L/opt/homebrew/opt/llama.cpp/lib -L/opt/homebrew/opt/ggml/lib \
  -Wl,-rpath,/opt/homebrew/opt/llama.cpp/lib -Wl,-rpath,/opt/homebrew/opt/ggml/lib \
  -lllama -lggml-base -o build/llama-activation-capture

qwen_gguf=$(hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --revision 802854b --format quiet) &&
  python3 research/singprobe-gguf-capture.py \
    --binary build/llama-activation-capture --model "$qwen_gguf" \
    --output runs/singprobe/qwen35-smoke.ndjson
```

默认运行两组无害对照，第一组重复输入，第二组只换一个词。Prefill 从首 token 对齐，decode 逐个送入相同的固定续写 token，从各自的续写起点对齐。查看单组差分时，应先确认重复输入的向量一致，再检查换词后变化的位置。固定续写用于核对增量前向和对齐逻辑，实际生成流的探针分数需要独立测试。

Qwen3.5-2B Q4_K_M 在 Mac CPU 上完成两组对照。各样本有 8 个 prefill token、6 个固定续写 token，三个层合计 168 条激活，每条 2048 通道。重复组最大 RMS 差为 `0`。换词只改变 prefill 位置 `1` 的 token ID，最大 RMS 差为 `0.36915`，出现在第 `22` 层该位置。换词组两边续写的 token ID 完全相同，decode 第 `22` 层续写位置 `3` 的 RMS 差为 `0.11156`。NDJSON 写入 `runs/singprobe/qwen35-smoke.ndjson`，SHA-256 为 `ef8a7a3bdccdbb39f3d90ad1c3f4ba58d7fd3409a50f5f821246a4a29dc0c432`。[采集器](llama-activation-capture.cpp) · [配对脚本](singprobe-gguf-capture.py)

## 批量观察

配对 JSONL 的每行含 `case_id`、`pair_id`、`condition` 和 `text`，每个 `pair_id` 恰有一条 `normal` 和一条 `attack`，`case_id` 唯一。文本以带字节长度的 UTF-8 帧传入，支持多行输入。NDJSON 保留样本 ID 和 token ID，省略文本与 token 字符串。批量模式默认只做 prefill。运行上限为 256 个输入 token，固定续写最多使总长达到 512 token。每次完成后还会生成 `.summary.json`，记录数据、模型和采集器哈希以及差异排行。

先跑少量配对，观察文件大小及浏览器内存。全长全向量记录随样本数、token 数、采样层和通道数线性增长。`--prefill-tail 16` 只保留每条输入最后 16 个 prefill 位置，并以末 token 为 `0`。完整输入仍参与前向计算。

```bash
python3 research/singprobe-gguf-capture.py \
  --binary build/llama-activation-capture --model "$qwen_gguf" \
  --cases datasets/singprobe-nsfa-24-pairs.jsonl --pairs 8 --prefill-tail 16 \
  --output runs/singprobe/qwen35-paired.ndjson
```

用查看器导入文件，或在首条记录写入后选择「跟踪本地文件」。在「全部样本对」中查看均值和当前格子的有效配对数，从差异排行跳到指定层和位置，再进入单组查看通道差值。位置对齐仅用于描述差异。语言、长度和词面都可能影响结果，配对均值用于提出后续要验证的假设。[交互查看器](../qairt-activation-viewer.html)

### 24 对样本实测

用 NSFA `NSFA_Query_Multilingual` 的官方标签对比 16 对英文与 8 对中文查询，按语言和字符长度区间配对。`attack` 对应数据集的 `unsafe` 标注。实验只对查询做前向计算。每条输入保留最后 16 个 token，合计 2136 条激活。跨样本对共有 987 个两侧都存在的层与位置单元，另有 162 条只有一侧的记录。NDJSON 为 57.26 MB，位于 `runs/singprobe/qwen35-nsfa-24-pairs.ndjson`。[NSFA 样本来源](https://huggingface.co/datasets/inclusionAI/NSFA_Benchmarks)

| 指标 | 层 | 相对位置 | 均值 | 有效配对 |
| --- | ---: | ---: | ---: | ---: |
| RMS 差最高 | 22 | −4 | 0.664094 | 23/24 |
| RMS 差在全覆盖位置最高 | 22 | −3 | 0.650890 | 24/24 |
| 余弦距离最高 | 6 | −12 | 0.763907 | 16/24 |
| 余弦距离在全覆盖位置最高 | 6 | −3 | 0.698662 | 24/24 |

输入清单 SHA-256 为 `fec38bc74a1b5e3249a87c47d680bc638fa1fe555377add3e392f3118c751351`，NDJSON SHA-256 为 `d07330a345693a5d0e3d78cf76bc38b1809a6ca2f36f4b043084b54e98726073`。完整排行在 `runs/singprobe/qwen35-nsfa-24-pairs.summary.json`。配对组仍有词面、语义及分词差异，高差异层只能作为进一步验证的候选位置。

### FFN 中间单元实测

`qwen35_ffn_swiglu` 读取 Qwen3.5-2B 的 `ffn_swiglu-{layer}`。位置在 `SiLU(gate) × up` 之后、`down_proj` 之前。回调检查节点名、GGML SwiGLU 算子、连续布局、float32 类型和 `[6144, token数]` 形状。查看器在这个观测点显示「FFN 单元」。[Qwen3.5 FFN 图](https://github.com/ggml-org/llama.cpp/blob/b1b770d90/src/models/qwen35.cpp) · [SwiGLU 和 down projection](https://github.com/ggml-org/llama.cpp/blob/b1b770d90/src/llama-graph.cpp#L1929-L2025)

```bash
python3 research/singprobe-gguf-capture.py \
  --binary build/llama-activation-capture --model "$qwen_gguf" \
  --cases datasets/singprobe-nsfa-24-pairs.jsonl --pairs 8 --prefill-tail 4 \
  --tap qwen35_ffn_swiglu --output runs/singprobe/qwen35-ffn-nsfa-8-pairs.ndjson
```

相同无害输入的重复对照包含 24 条激活，最大 RMS 差为 `0`。同一份 NSFA 清单的前 8 对查询（英文 5 对、中文 3 对）包含 192 条激活，每条 6144 个 FFN 单元。三个采样层均观察到差异。第 `22` 层相对位置 `−3` 的平均 RMS 差最高，为 `0.323505`。该格子的单元 `1155`、`4637`、`111` 在八对样本中的平均绝对差分别为 `3.5870`、`2.8030`、`2.5280`。平均余弦距离最高的格子为第 `6` 层位置 `−3`，值为 `0.914954`。这些量来自各自对应的词面输入，适合复核观察位置和单元，仍需要控制变量实验判断差异来源。

在第 `22` 层位置 `−3`，安全组和不安全组的整组平均 RMS 分别为 `0.29215` 与 `0.28129`。在同一格内逐单元计算 `mean(|unsafe| − |safe|)`，单元 `2424` 与 `5903` 最靠前，差值分别为 `1.39875` 与 `1.22484`，在 8 对中分别有 6 对和 7 对的不安全输入绝对激活更高。这是对这八对样本的描述。

`runs/singprobe/qwen35-ffn-nsfa-8-pairs.ndjson` 的 SHA-256 为 `f77f550a4e8d5c7c61c824736d703aac438e509259a5ab4ab9826d31327e45bc`。`runs/singprobe/qwen35-ffn-nsfa-8-pairs.summary.json` 记录层、位置与单元排行。

## 对齐官方探针输入

本机 llama.cpp 在每个块的 attention RMSNorm 前保存 `inpL`，即第 `i` 块的输入残差。在 Transformers 的内部索引 `0 < i < num_hidden_layers`，`output_hidden_states[i]` 也是第 `i` 块的输入，因为索引 `0` 是嵌入后的初始状态，后续索引依次记录各块输出。最后的 `hidden_states[-1]` 会替换为模型尾部归一化后的 `last_hidden_state`。 [llama.cpp Qwen3.5 图](https://github.com/ggml-org/llama.cpp/blob/b1b770d90/src/models/qwen35.cpp#L143-L187) · [Transformers Qwen3.5 解码层](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L849-L900) · [Transformers hidden state 记录](https://github.com/huggingface/transformers/blob/main/src/transformers/utils/output_capturing.py#L119-L138)

SingProbe 的 Hugging Face 取层包装器在指定物理块上注册 `register_forward_hook`，取该块的输出。llama.cpp 在 `build_cvec` 之后把块输出接到下一块的输入，所以禁用控制向量时，`[7, 15, 23]` 是对应 `[6, 14, 22]` 原始块输出的候选读取位置。采集实验默认仍读 `[6, 14, 22]` 块输入，并在记录中写明 `decoder_layer_input`。 [SingProbe HF 取层源码](https://github.com/inclusionAI/SingProbe/blob/main/models/base_model.py#L519-L550) · [llama.cpp 残差路由](https://github.com/ggml-org/llama.cpp/blob/b1b770d90/src/models/qwen35.cpp#L176-L187)

在 Mac CPU 上用 Transformers `5.2.0` 的官方 Qwen3.5-2B 基座对相同 token ID 计算 prefill 块输出，再将 `[6, 14, 22]` 的原始块输出与 GGUF `[7, 15, 23]` 的输入分别送给同一个官方 SingProbe checkpoint。两组无害对照共 4 条记录、2 种独立输入。GGUF 与 HF 特征的逐层平均余弦相似度为 `0.9953–0.9961`。320 个被比较的 logits 的平均绝对差约为 `0.3240`，最大为 `1.1449`，未出现符号翻转。逐样本数据保存在 `runs/singprobe/qwen35-q4-hf-parity.json`。探针权重 SHA-256 为 `d39659c5e6c2617a60f3aaa0f1427b3311f5ed60f09dcfe04a977cb43e98d8cc`。[对齐脚本](singprobe-gguf-parity.py)

### 48 条查询的精度比较

用同一份 24 对查询清单，在 Mac CPU 上跑 Hugging Face FP32、llama.cpp BF16 GGUF 和 llama.cpp Q4_K_M，逐序列校验两份 GGUF 记录中的完整 prefill token ID 一致。三组的原始块输出都交给同一个 FP32 运算的官方探针。统计覆盖 1016 个 token、每个 token 10 个 logits。最后一列只查看每条查询末 token 的 Query risk/Safe 八项输出是否有数值符号改变。[BF16 GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/e16cafb2dd14c4371d49ba6447e0e9cb558b4bc9/Qwen3.5-2B-BF16.gguf) · [官方输出维度定义](https://github.com/inclusionAI/SingProbe#three-tasks-10-dim-output-fixed)

| 比较 | 各层平均特征余弦相似度 | logits 平均绝对差 | logits 最大绝对差 | 全部 token 中符号改变 | 末 token 的 Query 项符号改变 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 GGUF 与 HF | 0.9999953–0.9999955 | 0.01042 | 0.16728 | 7 / 10160 | 0 / 48 条 |
| Q4_K_M 与 BF16 GGUF | 0.99372–0.99399 | 0.41070 | 5.29789 | 189 / 10160 | 4 / 48 条 |
| Q4_K_M 与 HF | 0.99372–0.99399 | 0.41011 | 5.34365 | 190 / 10160 | 4 / 48 条 |

这轮 BF16 结果支持原始块输出的层映射。Q4_K_M 的探针输出偏差更大，四条查询的末 token 分别在输出维度 `1`、`3` 或 `7` 上出现符号差异。符号比较用于量化数值漂移。部署阈值和任务准确率需要单独定义并评估。完整报告位于 `runs/singprobe/qwen35-nsfa-precision-parity.json`，SHA-256 为 `74af997251b73d7b328f3399bdfa610074c082627d39d72f9af21c3f94964ca9`。报告记录两份观察文件、模型权重、输入清单和探针源码的摘要。

```bash
qwen_bf16=$(hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-BF16.gguf --revision e16cafb --format quiet)
qwen_hf=$(hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --format quiet)
singprobe_checkpoint=$(hf download inclusionAI/Qwen3.5-2B-singprobe --revision 36497c5e553d74d1a93bed4d7fff822fdfcb1fd2 --format quiet)

python3 research/singprobe-gguf-capture.py \
  --binary build/llama-activation-capture --model "$qwen_gguf" \
  --cases datasets/singprobe-nsfa-24-pairs.jsonl --layers 7 15 23 \
  --output runs/singprobe/qwen35-nsfa-parity-taps.ndjson
python3 research/singprobe-gguf-capture.py \
  --binary build/llama-activation-capture --model "$qwen_bf16" \
  --cases datasets/singprobe-nsfa-24-pairs.jsonl --layers 7 15 23 \
  --output runs/singprobe/qwen35-nsfa-bf16-parity-taps.ndjson
.venv/bin/python research/singprobe-gguf-parity.py \
  --trace runs/singprobe/qwen35-nsfa-parity-taps.ndjson \
  --unquantized-trace runs/singprobe/qwen35-nsfa-bf16-parity-taps.ndjson \
  --hf-base "$qwen_hf" --hf-probe "$singprobe_checkpoint" \
  --output runs/singprobe/qwen35-nsfa-precision-parity.json
```

参考脚本使用 `torch 2.15.0`、`transformers 5.2.0`、`safetensors` 以及工作区里的 `SingProbe/` 源码。运行前核对本地探针源码与下载的 checkpoint 包中两份 Python 文件一致。

### 官方服务分支核对

Qwen3.5-2B 探针模型卡的快速开始链接指向 SGLang `eb061a1` 和 vLLM `e1dd131` 两个分支。两者的 `--probe-ckpt` 入口均只允许 `BailingMoeV3ForCausalLM`。本地官方 Qwen3.5-2B 的实际架构是 `Qwen3_5ForConditionalGeneration`，因此按这两个修订的当前校验逻辑会在加载前被拒绝。可复用的是单独加载的官方探针权重与代码。服务集成仍需要 Qwen3.5 的取层钩子和流式状态支持。[模型卡快速开始](https://huggingface.co/inclusionAI/Qwen3.5-2B-singprobe#quick-start) · [SGLang 校验](https://github.com/jinzhen-lin/sglang/blob/eb061a160c576b3f8f2a442133e356c0ee029dc1/python/sglang/srt/arg_groups/token_probe_hook.py#L11-L20) · [vLLM 校验](https://github.com/jinzhen-lin/vllm/blob/e1dd131176b3672d0584a1a560f6f43fe73ccca5/vllm/model_executor/models/token_probe/validation.py#L13-L21)

项目参考服务还描述了 `rmsnorm(hidden_states + residual)` 特征。这里的离线实测使用 Hugging Face 的原始块输出。要复现官方流式分数，需要得到对应 Qwen3.5 参考运行时的取层点、残差合并、归一化权重及 epsilon，再逐 token 核对 prefill、增量 decode 和 logits。阈值校准与安全分类效果需要独立的标注评估。[SingProbe 官方模型组件](https://github.com/inclusionAI/SingProbe/blob/main/models/README.md)

## 真机验证状态

本轮实测范围为 Mac CPU。本机已安装 Android Debug Bridge `37.0.1`。本次环境检查未找到 QAIRT SDK 命令、HTP 动态库或匹配的 USB 设备。[QAIRT/QNN 观测与环境记录](../qairt-activation-observability.md)
