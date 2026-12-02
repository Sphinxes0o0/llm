# QAIRT/QNN 激活与 token 观测

调研日期 2026-12-02。先用本机可运行的小型模型验证采集链路。SingProbe 的目标基线为原版 `google/gemma-4-E4B-it` 的文本路径。SingGuard 课题可单独复用记录格式和查看器。

## SDK 能读到什么

| 场景 | 能观测的数据 | 接入条件 |
| --- | --- | --- |
| QNN CPU 调试 | 已执行 QNN 算子的有效输出缓冲区 | 在建图时注册 `QNN_CPU_GRAPH_CONFIG_OPTION_OP_DEBUG_CALLBACK`。缓冲区由后端持有，需在回调内复制。算子索引要映射回模型层。 |
| 自定义 QNN HTP 图 | 图显式导出的逐层激活、logits，以及图定义公开的其他状态 | 在导出或建图时将目标张量声明为应用可读输出，再从 `QnnGraph_execute` 的输出缓冲区取值。把所有逻辑层的同类张量列为候选输出，先按小组编译和采集。 |
| 现成 HTP context binary | 已编译的图输出 | `NATIVE` 中间张量可被后端融合或优化，常规执行 API 只接受已注册的应用 I/O。要增加层输出，准备带观测点的图并重新编译。 |
| Genie Dialog | 文本流。支持相应 API 的版本可通过 `GenieDialog_tokenQuery` 及 token 回调记录 token 序列 | Dialog 的公开接口未提供按层、按 token 读取任意 hidden state 的通用接口。若需要 logits、局部注意力输出或 KV，需看低层图是否显式公开对应张量。 |
| QAIRT 调试工具 | Accuracy Debugger 的逐层数值误差、Visualizer 的图拓扑和算子性能分析 | 适合离线对比浮点与量化结果，以及定位算子或性能差异。token 位置与逻辑层的配对由实验采集器完成。 |

[QNN CPU 调试回调](https://docs.qualcomm.com/nav/home/api-rst_program_listing_file_include_QNN_CPU_QnnCpuGraph_h.html?product=924033590759186372) · [QNN 张量类型](https://docs.qualcomm.com/nav/home/api-rst_program_listing_file_include_QNN_QnnTypes_h.html?product=924033590759186372) · [QnnGraph_execute](https://docs.qualcomm.com/nav/home/function_QnnGraph_8h_1a3ea05f42a9295f9a74a2e3a0cdd64228.html?product=924033590759186372) · [Genie Dialog 接口](https://docs.qualcomm.com/nav/home/api-rst_file_include_Genie_GenieDialog_h.html?product=924033590759186372) · [QAIRT Visualizer](https://docs.qualcomm.com/bundle/publicresource/topics/80-87189-1/overview.html) · [高通逐层误差诊断指南](https://qualcomm.github.io/qidk/release-notes/model_onboarding.html)

## 最小采集方案

1. 先用框架参考实现建立同一组 prompt token 的浮点基线。通用实验先取每个 decoder block 末尾的残差向量，记作 `block_output_residual`。若要与官方 E4B SingProbe 对齐，另开一份记录采 `[12, 26, 40]` 的 checkpoint 对应张量，验证层顺序、归一化和 token 行。若要研究具体 MLP 中间单元，另开一份记录采指定层的门控后激活，并记录准确算子名。残差向量使用「通道」描述。
2. 在 QAIRT 侧准备研究用图。把指定张量加入 prefill、decode 图的输出列表，确认导出、转换、量化、HTP 编译各阶段保留的形状和张量名。先运行短文本及少量输出，核对 HTP 对这些输出的支持和与浮点参考的误差。每批增加观测层后，用相同 token 比较原图与观测图的 logits 或 top-k，并测量复制成本和 TTFT/逐 token 延迟。
3. Host 在每次执行图时记录请求、输入给这个图的 token ID、绝对位置、实际行、phase、层和循环轮次。忽略 padding 和无效行。自回归情况下，位置 `t` 的激活对应已送入图的 token `x_t`，通常同一行的 logits 用于预测 `x_{t+1}`。将输出 token 回调直接按序号拼到同一步激活上可能错位一格。首轮实验关闭推测解码和前缀复用，或明确记录已提交 token 与缓存恢复。
4. 保留解码器图版本、模型和 tokenizer revision、chat template、SoC、SDK、后端、量化 encodings、tap 名、激活原始 dtype/layout、配对策略与标签来源。在对比前按 encodings 反量化。完整激活可另存原始数组，查看器只需导入关注的层和 token 区间。示例量级为 `40 层 × 1024 tokens × 2560 通道 × 2 字节 ≈ 200 MiB`，尚未计入元数据和中间复制。

[E4B SingProbe 模型卡](https://huggingface.co/inclusionAI/gemma-4-E4B-it-singprobe) · [SingProbe 特征约定](SingProbe/models/README.md) · [HTP 精度与 profiling](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html)

## 普通输入与安全测试输入如何比较

- **输入侧先看 prefill。** 用已有、经标注的防御测试样本。每个测试样本配一个任务、模板、语言和长度接近的普通样本，再加一组表面用词相似的正常样本。共享前缀按相同 token ID 对齐。改动区以及输入末尾按显式锚点的相对位置对齐，并保留两边原始位置和 token ID。锚点对齐的位置可能对应不同 token。
- **输出侧分开测。** 先用相同的固定续写对齐 decode，控制生成词不同引入的变化。自由生成另外评估拒答和告警时间。将「含风险输入」「探针告警」和「模型行为」作为三个字段记录。第一版无需启用模型工具调用。
- **从成对差分走到泛化。** 每对、每个对齐位置、每层计算激活 RMS 差与余弦距离。选中层和位置后查看各通道的有符号差。以样本对为单位汇总和做 bootstrap 区间。若再训练线性读出，先按样本来源与模板族切分，再在验证集选择层或通道和阈值，最后用留出集报告固定误报率下的召回。用输入长度、位置、词频等简单基线复核混杂。热图提供关联证据，单通道因果结论需要单独做消融或激活干预及对照。

[配对与表面特征对照的实证研究](https://arxiv.org/abs/2606.22864) · [留出数据集上的激活探针评估](https://arxiv.org/abs/2610.02413)

## 查看器和记录格式

打开[激活与 token 查看器](qairt-activation-viewer.html)。内置合成示例可查看差分、两组各自的 RMS，以及所选位置的通道值。导入 NDJSON 可离线查看。在支持 File System Access 的 Chrome 或 Edge 环境中可以手动选择本地 NDJSON，查看器约每 500 ms 读取新增完整行。采集程序向同一文件追加并 flush，轮换文件时重新选择。实际刷新延迟还受采集、写盘和浏览器调度影响。[Chrome 文件访问 API](https://developer.chrome.com/docs/capabilities/web-apis/file-system-access)

每个文件的第一行是 `meta`，其后每行是一条 `activation`。示例里两个 token 是演示用标签，数值为合成数据。

```jsonl
{"kind":"meta","version":1,"source":"synthetic","model":"demo","runtime":"demo","precision":"float32","tap":"block_output_residual","alignment":"输入末尾为 0"}
{"kind":"activation","pair_id":"pair-01","condition":"normal","phase":"prefill","position":17,"aligned_position":0,"token_id":101,"token":"样本甲","layer":12,"iteration":0,"values":[0.1,0.2]}
{"kind":"activation","pair_id":"pair-01","condition":"attack","phase":"prefill","position":19,"aligned_position":0,"token_id":102,"token":"样本乙","layer":12,"iteration":0,"values":[0.1,0.8]}
```

- 实测文件用 `source: "capture"`。一个文件对应一个模型、运行时、精度和 tap。浮点与 HTP 采集分别保存。
- `condition` 为 `normal` 或 `attack`，`phase` 为 `prefill` 或 `decode`。`layer` 和 `iteration` 从 0 开始。没有循环时 `iteration` 填 0。
- `position` 是实际模型输入位置。`aligned_position` 是带符号的配对位置，由导出器根据锚点计算。同一个样本对、组别、阶段、对齐位置、层、轮次只能有一条记录。`values` 是反量化后的完整向量，索引即通道编号。`token` 可省略，用于显示时可脱敏。
- 归档可以另保存 `sequence_id`、`graph_id`、token 所属片段、运行开始时间、推理输出、标签来源等字段。展示由配对记录驱动，缺失一侧时差值留空。

## 当前验证状态

Mac 的 llama.cpp CPU 路径已完成 Qwen3.5-2B GGUF prefill 和固定续写 decode 的逐 token 实测。Chrome 导入了 24 对标注样本的 2,136 条残差记录和 8 对的 192 条 FFN 记录，均核对了汇总排行和下钻。Colima 的 Ubuntu 24.04 ARM64 已安装 QAIRT 2.52 并成功生成双输出 DLC。QNN CPU 运行遇到主机后端兼容性限制。HTP 真机验收按用户决定留到后续。[Qwen 采集步骤](research/singprobe-gguf-capture.md) · [QAIRT 本机安装和结果](research/qairt-linux-setup.md) · [OPPO 验收手册](research/qairt-phone-preflight.md)

## 当前环境适合的验证

本机为 Apple M5 MacBook Air，统一内存 24 GB。llama.cpp 1.0.0（build 12359，`b1b770d90`）提供 `llama_set_embeddings_layer_inp` 与 `llama_get_embeddings_layer_inp`。工作区 Python 3.12 环境已安装 PyTorch 2.15.0 和 Transformers 5.2.0。HF 默认缓存已备齐本轮 Qwen3.5-2B 基座、GGUF 与匹配探针。

**首个实验采用小型 GGUF，在 llama.cpp CPU 上验证单序列 prefill。** 用同一请求重复采集，核对 token ID、序列位置、层号及激活向量能否对应，再加入成对普通输入和安全测试输入，按共享前缀与消息末尾对齐并查看差分热图。通过留出样本复核差异的稳定性。prefill 对齐通过后，验证逐 token decode 的位置映射，再用合成 NDJSON 和实测数据分别验证查看器的增量刷新。

- **SingProbe** 在本机先验证特征抽取、归一化和逐 token 打分。Gemma 4 E4B 的端到端对齐依赖原版基座、匹配探针及参考特征。
- **SingGuard** 在独立课题中使用 SingGuard-NSFA-2B 和官方 NSFA 查询集，比较标准分类与固定两轮原型的审核判定和推理开销。[独立课题](research/singguard-loop-transformer-research-topic.md)
- **QAIRT/QNN** 将同一组输入和记录格式带到 Snapdragon。真机阶段验证观测图编译、张量导出、数值偏差、拷贝开销和端到端显示延迟。

### Mac CPU 首轮实测

用本机 LM Studio 自带的 Nomic Embed Text v1.5 Q4_K_M 权重，在 llama.cpp build 12359（`b1b770d90`）CPU 上，通过 GGML 计算回调采集第 3、6、9 层输出归一化后的 768 维激活。每个输入 10 个 token，两个配对共 120 条激活。将本地实测产物 `research/llama-cpu-activation-smoke.ndjson` 导入查看器，切换「同输入复测」和「无害词替换」查看结果。[交互查看器](qairt-activation-viewer.html)

| 对照 | 结果 |
| --- | --- |
| 相同输入运行两次 | 三层所有位置的最大 RMS 差为 0。 |
| `blue` 替换为 `red` | 仅绝对位置 2 的 token ID 改变，2630 → 2417。最大 RMS 差为 0.535142，在第 6 层、位置 2。 |

这轮实测验证了真实张量读回、位置对应、重复可复现和 NDJSON 记录。Nomic 是双向文本编码器，安全测试侧在这份记录中使用无害词替换，只用于验证差分链路。具体的安全风险相关性和自回归 decode 仍需在对应生成模型上用标注样本测量。

[C++ 采集源码](research/llama-activation-capture.cpp) · [实测配对脚本](research/llama-activation-smoke.py)

本机复现命令从工作区根目录执行。输出文件使用新的路径。

```bash
capture_dir=$(mktemp -d)
clang++ -std=c++17 -O2 \
  -I/opt/homebrew/opt/llama.cpp/include -I/opt/homebrew/opt/ggml/include \
  research/llama-activation-capture.cpp \
  -L/opt/homebrew/opt/llama.cpp/lib -L/opt/homebrew/opt/ggml/lib \
  -Wl,-rpath,/opt/homebrew/opt/llama.cpp/lib -Wl,-rpath,/opt/homebrew/opt/ggml/lib \
  -lllama -lggml-base -o "$capture_dir/capture"
python3 research/llama-activation-smoke.py \
  "$capture_dir/capture" \
  "$HOME/.lmstudio/.internal/bundled-models/nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf" \
  "$capture_dir/nomic.ndjson" --layers 3 6 9 --tap nomic_block_output_norm
```

Qwen3.5-2B 的 Unsloth Q4_K_M 文本图已通过 HF CLI 写入默认缓存，用于本轮 Mac CPU 实测。文件的 SHA-256 为 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`。[已选 GGUF 文件](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/main/Qwen3.5-2B-Q4_K_M.gguf)

本机版本的 Qwen3.5 文本图提供 layer input 导出，预定采样层为 `[6, 14, 22]`。读取位置是 attention RMSNorm 之前的残差。官方 SingProbe checkpoint 的特征语义仍需要数值对齐。用固定续写做逐 token decode 时，脚本记录实际送入模型的 token ID。[本机版本 Qwen3.5 图构建代码](https://github.com/ggml-org/llama.cpp/blob/b1b770d90/src/models/qwen35.cpp#L143-L150) · [Qwen3.5‑2B SingProbe 配置](https://huggingface.co/inclusionAI/Qwen3.5-2B-singprobe/blob/main/config.json)

```bash
qwen_gguf=$(hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --revision 802854b --format quiet) &&
  shasum -a 256 "$qwen_gguf"
python3 research/llama-activation-smoke.py \
  "$capture_dir/capture" "$qwen_gguf" "$capture_dir/qwen.ndjson" \
  --layers 6 14 22 --tap decoder_layer_input --suffix ' It is a small box.'
```

批量观测可使用常驻模型采集，从每条输入末尾保留指定 token 数，运行时让浏览器持续读取本地追加记录。[GGUF 批量采集和对齐步骤](research/singprobe-gguf-capture.md)

## OPPO Find X7 Ultra 真机验证

OPPO 官方规格为骁龙 8 Gen 3。高通将 SM8650 列为支持 `aarch64-android` 和 Hexagon HTP v75 的平台。该机型适合作为端侧验证目标。到手后记录实际 ColorOS/Android 版本、可用内存和 SDK 版本，并验证该固件下 QNN HTP 后端能成功初始化。[OPPO 官方规格](https://www.oppo.com/cn/smartphones/series-find-x/find-x7-ultra/specs/) · [高通支持设备表](https://docs.qualcomm.com/nav/home/QNN_general_overview.html?product=924033590759186372)

| 环境 | 工作 |
| --- | --- |
| Apple M5 Mac | 样本和浮点参考结果准备，USB ADB 部署和回收记录，浏览器可视化。ADB 需要能访问 USB 并启动守护进程的终端。 |
| 受支持的 Linux 环境 | 用同一版 QAIRT 准备 Android/HTP 图。首选 x86_64 Ubuntu 22.04 或 24.04。若使用 ARM64 Ubuntu 24.04，先确认所选 SDK 和工具链的支持范围，官方仅确认了 ONNX 模型转换。 |
| Find X7 Ultra | 加载匹配的 Android arm64 QAIRT 运行时和 HTP v75 组件，执行测试图，记录输出和实际后端。 |

[QAIRT Linux 工具链](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/linux_setup.html) · [高通 HTP 部署示例](https://docs.qualcomm.com/bundle/publicresource/topics/80-87189-2/on_device_inference.html)

1. 手机用数据线接入 Mac，开启 USB 调试，解锁并确认这台 Mac 的 RSA 授权。`adb devices -l` 应显示 `device`。当前 Mac 上 ADB 已正常启动，设备列表为空。SDK 安装步骤和主机准备记录在独立手册。[Android ADB 指南](https://developer.android.com/tools/adb#Enabling) · [OPPO 验收手册](research/qairt-phone-preflight.md)
2. 先在 HTP 上执行一个小型 QAIRT 图。用已知输入，分别读取模型最终输出和一个显式导出的中间张量。验收时检查运行日志或 profiling 确认执行后端为 HTP，并比较两个输出与参考值。此步骤验证 HTP、张量读回和记录通路。
3. 再用可在该 SDK 编译的小型文本模型导出一个 decoder 层的 prefill 激活，记录 token ID、位置和张量行。跑同输入复测和成对样本，将 NDJSON 回传 Mac 查看。通过后增加观测层并验证 decode 对齐与采集开销。
4. Gemma 4 E4B 是后续模型验收。先核查具体图的算子、上下文长度、量化配置和可用内存，再尝试导出官方 SingProbe 的三处特征。小图通过后可确认采集链可用。Gemma 4 E4B 的全链路和安全样本相关性以该模型的实测报告为准。
