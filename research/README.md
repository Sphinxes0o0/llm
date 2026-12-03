# 研究课题索引

## 方向一　SingProbe 内生安全探针

在业务生成模型内部采集隐藏状态，比较安全测试输入和普通输入的逐层、逐 token 激活。首轮使用 `unsloth/Qwen3.5-2B-GGUF` 的 `Q4_K_M` 文件，在 llama.cpp 验证 prefill、decode 与交互可视化，之后使用相同的记录格式验证 QAIRT/QNN 和 OPPO 真机。[业务模型 GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/main/Qwen3.5-2B-Q4_K_M.gguf)

可进一步验证官方 SingProbe checkpoint 的特征与分数对齐，再评估 Query intent、Response unsafe 和 hallucination 信号。Gemma 4 E4B 官方探针和采用循环层的业务模型状态各有独立的对齐要求。[Qwen3.5-2B 官方探针](https://huggingface.co/inclusionAI/Qwen3.5-2B-singprobe)

[GGUF 采集步骤与实测](singprobe-gguf-capture.md) · [SingProbe 与端侧推理接入调研](singprobe-loop-llamacpp-qairt.md) · [QAIRT/QNN 激活与 token 观测](../qairt-activation-observability.md) · [QAIRT 本机安装](qairt-linux-setup.md) · [OPPO 真机验收](qairt-phone-preflight.md) · [交互查看器](../qairt-activation-viewer.html)

## 方向二　SingGuard 独立安全模型

首轮在 `inclusionAI/SingGuard-NSFA-2B` 上验证 Loop Transformer，用官方 `NSFA_Query_Multilingual` 的 200 条文本样本比较标准风险分类与固定两轮原型。多模态、动态策略和自适应循环属于后续研究。[SingGuard-NSFA-2B](https://huggingface.co/inclusionAI/SingGuard-NSFA-2B) · [官方 NSFA 评测集](https://huggingface.co/datasets/inclusionAI/NSFA_Benchmarks)

[SingGuard 引入 Loop Transformer 课题](singguard-loop-transformer-research-topic.md) · [循环方法与对照](singguard-loop-methods.md) · [两个 200 条集合的实测结果](singguard-nsfa-200-result.md) · [循环方法文献核对](singguard-loop-literature-check.md) · [循环层段验证](singguard-loop-sweep.md) · [固定配置新样本复核](singguard-fresh-validation.md)

## 实验记录

[八参数循环门训练与单次前向对照](singguard-gate-training.md) 已完成六组训练与 1,300 条新测试。循环未超过单次前向训练对照，耗时约增加 16.5%，继续保留 B0。

两个方向分别定义模型、评测指标和部署路径。业务模型的激活差异记入 SingProbe，独立审核模型的分类效果及推理成本记入 SingGuard。可复现实验和训练调整随工作日志记录。[实验工作记录](../WORKLOG.md)
