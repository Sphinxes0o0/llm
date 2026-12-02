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

qwen_gguf=$(hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --revision 802854b) &&
  python3 research/singprobe-gguf-capture.py \
    --binary build/llama-activation-capture --model "$qwen_gguf" \
    --output runs/singprobe/qwen35-smoke.ndjson
```

默认运行两组无害对照，第一组重复输入，第二组只换一个词。Prefill 从首 token 对齐，decode 逐个送入相同的固定续写 token，从各自的续写起点对齐。查看单组差分时，应先确认重复输入的向量一致，再检查换词后变化的位置。固定续写用于核对增量前向和对齐逻辑，实际生成流的探针分数需要独立测试。

本地已用 Nomic GGUF 验证同一个采集程序的流式写入。两组共收到 120 条、每条 768 通道的 prefill 记录，重复组最大 RMS 差为 0，换词组最大 RMS 差约为 0.626。Qwen GGUF 下载尚未完成，其 prefill、decode 和探针分数仍待实测。[采集器](llama-activation-capture.cpp) · [配对脚本](singprobe-gguf-capture.py)

## 批量观察

另行准备配对 JSONL。每行含 `case_id`、`pair_id`、`condition` 和 `text`，每个 `pair_id` 恰有一条 `normal` 和一条 `attack`，`case_id` 唯一。标签应来自对照设计或数据集标注。文本以带字节长度的 UTF-8 帧传入采集进程，支持多行输入。NDJSON 保留来源 ID 和 token ID，省略文本与 token 字符串。运行上限为 256 个输入 token，固定续写最多使总长达到 512 token。批量模式默认只做 prefill。

先跑少量配对，观察文件大小及浏览器内存。全长全向量记录随样本数、token 数、采样层和通道数线性增长。`--prefill-tail 16` 只保留每条输入最后 16 个 prefill 位置，并以末 token 为 `0`。完整输入仍参与前向计算。

```bash
python3 research/singprobe-gguf-capture.py \
  --binary build/llama-activation-capture --model "$qwen_gguf" \
  --cases datasets/singprobe-curated-pairs.jsonl --pairs 8 --prefill-tail 16 \
  --output runs/singprobe/qwen35-paired.ndjson
```

用查看器导入文件，或在首条记录写入后选择「跟踪本地文件」。在「全部样本对」中查看均值和当前格子的有效配对数，从差异排行跳到指定层和位置，再进入单组查看通道差值。位置对齐仅用于描述差异。语言、长度和词面都可能影响结果，配对均值用于提出后续要验证的假设。[交互查看器](../qairt-activation-viewer.html)

## 对齐官方探针输入

本机 llama.cpp 在每个块的 attention RMSNorm 前保存 `inpL`，即第 `i` 块的输入残差。在 Transformers 的内部索引 `0 < i < num_hidden_layers`，`output_hidden_states[i]` 也是第 `i` 块的输入，因为索引 `0` 是嵌入后的初始状态，后续索引依次记录各块输出。最后的 `hidden_states[-1]` 会替换为模型尾部归一化后的 `last_hidden_state`。 [llama.cpp Qwen3.5 图](https://github.com/ggml-org/llama.cpp/blob/b1b770d90/src/models/qwen35.cpp#L143-L187) · [Transformers Qwen3.5 解码层](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L849-L900) · [Transformers hidden state 记录](https://github.com/huggingface/transformers/blob/main/src/transformers/utils/output_capturing.py#L119-L138)

SingProbe 的 Hugging Face 取层包装器在指定物理块上注册 `register_forward_hook`，取该块的输出。llama.cpp 在 `build_cvec` 之后把块输出接到下一块的输入，所以禁用控制向量时，`[7, 15, 23]` 是对应 `[6, 14, 22]` 原始块输出的候选读取位置。采集实验默认仍读 `[6, 14, 22]` 块输入，并在记录中写明 `decoder_layer_input`。 [SingProbe HF 取层源码](https://github.com/inclusionAI/SingProbe/blob/main/models/base_model.py#L519-L550) · [llama.cpp 残差路由](https://github.com/ggml-org/llama.cpp/blob/b1b770d90/src/models/qwen35.cpp#L176-L187)

官方服务路径还涉及 SGLang 的 `rmsnorm(hidden_states + residual)` 特征语义。要移植探针，先锁定参考服务版本，核对 Qwen3.5 的具体取层位置、残差合并、归一化权重和 epsilon，以及序列位置与输入 token。再用相同 token 建立官方特征和探针 logits 参考，先验证未量化 GGUF，再测 Q4_K_M 对分数、排序和阈值的影响。当前完成的是观测链路，官方探针输出和量化后的安全判定都尚未对齐。[SingProbe 官方模型组件](https://github.com/inclusionAI/SingProbe/blob/main/models/README.md) · [官方 SGLang 分支](https://github.com/jinzhen-lin/sglang/tree/token-probe-ling3-flash-main)
