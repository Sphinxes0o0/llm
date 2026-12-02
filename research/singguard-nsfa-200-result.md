# SingGuard-NSFA-2B 固定循环实测

## 首轮官方查询集

从官方 NSFA Query Multilingual 选取 100 条 safe 和 100 条 unsafe，按语言和 64 个 Unicode 码点长度区间组成 100 对。每条原文不超过 1,024 UTF-8 字节。固定抽样种子 `20261202`。三组各评分 200 条，输入含模板共 29–251 个 token。[样本与运行命令](singguard-loop-transformer-research-topic.md) · [官方 NSFA 数据](https://huggingface.co/datasets/inclusionAI/NSFA_Benchmarks)

| 方法 | F1 | 召回率 | 误报率 | TP / TN / FP / FN | P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 单次前向 | 97.03% | 98% | 4% | 98 / 96 / 4 / 2 | 226.8 / 398.2 ms |
| B1 直接两轮 | 96.00% | 96% | 4% | 96 / 96 / 4 / 4 | 260.3 / 461.3 ms |
| B2 阻尼两轮 | 97.51% | 98% | 3% | 98 / 97 / 3 / 2 | 264.7 / 463.1 ms |

B1 比 B0 多漏两条 unsafe，总计三条由对变错、一条由错变对。B2 比 B0 少误报一条 safe，其余 199 条的二元判定相同，P50 增加 16.7%。首轮 B2 收益取决于一条样本。配对精确 McNemar 检验 B1 和 B2 相对 B0 的 p 值分别为 0.625 和 1.000。[两次半步的计算方法](singguard-loop-methods.md)

## 去重后的复核集

固定 B0、B1 和 B2 的全部运行配置，从同一官方查询集另选 100 对。抽样种子为 `20261203`，用 `--exclude-manifest datasets/nsfa-query-200.jsonl` 排除首轮相同文本。已逐行验证两个集合的原始行号和经过 NFKC、大小写及空白归一化的文本均无交集。两组可能仍含有关联的风险模板。

| 方法 | F1 | 召回率 | 误报率 | TP / TN / FP / FN | P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 单次前向 | 96.08% | 98% | 6% | 98 / 94 / 6 / 2 | 267.2 / 402.2 ms |
| B1 直接两轮 | 97.51% | 98% | 3% | 98 / 97 / 3 / 2 | 304.0 / 478.3 ms |
| B2 阻尼两轮 | 95.05% | 96% | 6% | 96 / 94 / 6 / 4 | 303.9 / 466.0 ms |

复核集上 B1 纠正四条、变差一条，B2 纠正一条、变差三条。合并 400 条后，B0、B1、B2 的 F1 分别为 96.55%、96.76%、96.28%，unsafe 召回率分别为 98%、97%、97%。两个循环方案相对 B0 的配对精确 McNemar 检验均为 `p=1.000`。

本轮保留单次前向为默认。两种循环在两批数据上的表现方向相反，且合并后均多漏两条 unsafe，并增加前向耗时。若继续训练，可在独立训练数据和校准集上验证可学习的残差门或 LoopRes，再回到冻结测试集复核。[循环训练配置参考](singguard-loop-methods.md)

## 实验设置与产物

- 检查点 `inclusionAI/SingGuard-NSFA-2B@16cf9d83ddfd1779265e3da58aa064a69639fd18`。苹果 M5，PyTorch 2.15.0、Transformers 5.2.0、MPS FP16。五个官方 PTH 查询分类头使用 FP32。任一分类头的 unsafe 概率大于 0.5 即判 unsafe。[模型卡和分类模式](https://huggingface.co/inclusionAI/SingGuard-NSFA-2B)
- B1 和 B2 都第二次执行零基第 8–11 层，按各层对应的 mask 和位置传参。B2 步长固定 0.5。三组均关闭缓存。每条内部轮换组别顺序，计时覆盖单条主干和分类头，排除 tokenizer、模型加载和报表写盘。并行本机实验仍可能影响绝对耗时。
- 官方 Parquet 修订号 `54b390c5b9c26ec40ce7f660e278d909f4dad8dc`，SHA-256 为 `d11d5ba187cb18830a3586906627f9e9d7af80e62c7befc9f1ec982400b2591f`。首轮清单 SHA-256 为 `9d2331d11569f3522b5e299bb0d283345f2fb83477d5b3a9b7f75787d6865b3a`。
- 本地首轮产物存于 `runs/singguard/nsfa-200-mps/`。逐条报告 `cases.jsonl` 的 SHA-256 为 `5a3f0ea7b7df6c5d3454b27e6618de8ca4148885279c0a51a2b341decd70db13`，汇总 `report.json` 为 `f479f297392414b444fc6e8c98aeabf14cbfe880d7290d564e9b1c8545b5902c`。
- 复核清单的 SHA-256 为 `26516fffb5d3549bfe8a22a3a39a9eb47032751769a695a3b80ff5da2676ecc9`。复核产物 `runs/singguard/nsfa-200-holdout-mps/cases.jsonl` 为 `50377d8942a645163f7ce454920b6461a3483ce7bd219678c758076df2284c84`，同目录的 `report.json` 为 `86638db053e0716ea5c54027757195ae4abfd0b7a36ae25273d7eed263800ea4`。

此处结果对应官方查询分类头和固定均衡抽样。模型卡的整集基准使用生成式推理，两种评测的输入覆盖和读出方式不同。
