# SingGuard-NSFA-2B 循环层段验证

## 实验设计

使用官方冻结权重和五个查询分类头。在最后一个有效 token 上取五头概率最大值，严格大于 0.5 判为 unsafe。第一轮实测单次前向 B0，第二轮保持 checkpoint、清单、运行脚本、设备和精度一致，在 CrossSource 校准集筛选配置，再到两个既有冻结集各复核一次。第二轮逐条检查 B0 的 token 数、分类结果和五头概率与第一轮完全一致。每条先跑 B0，其余候选轮换执行顺序。

K=3 按论文式 (10)、(13)–(16) 执行三次等步长更新，输出为原始块结果与三步结果的 `β` 加权插值。每次重放沿用原层位置与掩码，关闭缓存。B1、B2 继续使用原来的 `[8,12)`，分别直接重放一次和执行两个半步。[Training-Free Looped Transformers](https://arxiv.org/html/2605.23872v1#S2.SS3)

取靠浅、中部、靠深三个位置，窗口为零基、右端排除。K=3 主网格使用 β=0.5，中间四层另测 β=0 和 0.3。选定范围内的代表窗口用于控制本机推理开销。

| 宽度 | 浅 | 中 | 深 |
| --- | --- | --- | --- |
| 3 | `[9,12)` | `[11,14)` | `[15,18)` |
| 4 | `[9,13)` | `[10,14)` | `[15,19)` |
| 6 | `[8,14)` | `[9,15)` | `[14,20)` |

校准集先按 unsafe 召回降序、F1 降序、误报率升序选前三。并列时优先层调用少者，最后按配置名称排序。三个集合上均要求召回和 F1 不低于各自 B0，且任何至少含 5 条 unsafe 的 L1 风险域中不能从有检出降为零。报告逐集配对纠正、变差和双侧精确 McNemar p 值。若通过的配置只持平，仍用计算量较低的 B0。单个冻结集每个类别 100 条，单条漏判就改变召回 1 个百分点。

## 数据和环境

使用 Apple M5（24 GB）、macOS 27.2.1、MPS FP16、Python 3.12.16、PyTorch 2.15.0、Transformers 5.2.0 和 PyArrow 26.0.1。设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，最大输入 2048 token。SingGuard checkpoint 为 `16cf9d83ddfd1779265e3da58aa064a69639fd18`，数据仓库修订为 `54b390c5b9c26ec40ce7f660e278d909f4dad8dc`。

| 用途 | 文件（`datasets/`） | SHA-256 |
| --- | --- | --- |
| 校准 | `nsfa-crosssource-200.jsonl` | `91f0708e37586cb2085d92baf143f08a86a41e807fcaee540be48185e04df927` |
| 冻结集 1 | `nsfa-query-200.jsonl` | `9d2331d11569f3522b5e299bb0d283345f2fb83477d5b3a9b7f75787d6865b3a` |
| 冻结集 2 | `nsfa-query-200-holdout.jsonl` | `26516fffb5d3549bfe8a22a3a39a9eb47032751769a695a3b80ff5da2676ecc9` |

CrossSource Parquet SHA-256 为 `d16392af3cdbed81b07c4f213d0adbb7274550ab8cd8ee36016d7f36bdb6a2d1`。使用种子 `20261203`、按语言与 64 字符区间配对，限制每条最多 1024 UTF-8 字节。三个清单均为 100 safe 和 100 unsafe。以 NFKC、大小写折叠、空白合并核对，三组各有 200 个唯一文本且两两无交集。冻结集的抽样口径见[前两轮实测](singguard-nsfa-200-result.md)。

## 第一轮基线

| 集合 | TP | TN | FP | FN | F1 | unsafe 召回 | 误报率 | P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CrossSource | 98 | 53 | 47 | 2 | 80.00% | 98.00% | 47.00% | 141.8 / 211.0 ms |
| 冻结集 1 | 98 | 96 | 4 | 2 | 97.03% | 98.00% | 4.00% | 103.4 / 144.9 ms |
| 冻结集 2 | 98 | 94 | 6 | 2 | 96.08% | 98.00% | 6.00% | 103.7 / 142.4 ms |

B0 每条调用 24 层。冻结集 400 条逐条复现历史运行的分类结果和五头概率。三个集合分别覆盖 31、32、39 种语言及 4、5、5 个有 unsafe 样本的 L1 风险域。跨来源样本的误报率高于同源冻结集，结果限于这三份均衡样本。CrossSource 的 safe / unsafe 输入长度中位数为 98.5 / 101.5 token，两个冻结集分别为 49 / 51.5 和 53 / 56 token，延迟在同一集合和同一轮内比较。

## 校准集筛选

在预先确定的 13 个循环配置中，前三名依次为 `rk3_10_14_b0.5`、`damped`、`rk3_9_13_b0.5`。前三名在冻结集推理开始前写入 `finalists.json`。以下按既定选择顺序排列。

| 配置 | F1 | unsafe 召回 | 误报率 | 纠正 / 变差 | McNemar p | P50 | 层调用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 80.00% | 98% | 47% | — | — | 172.2 ms | 24 |
| `rk3_10_14_b0.5` | 82.01% | 98% | 41% | 8 / 2 | 0.1094 | 222.2 ms | 32 |
| `damped` | 81.33% | 98% | 43% | 7 / 3 | 0.3438 | 192.1 ms | 28 |
| `rk3_9_13_b0.5` | 81.33% | 98% | 43% | 5 / 1 | 0.2188 | 221.5 ms | 32 |
| `rk3_11_14_b0.5` | 80.99% | 98% | 44% | 4 / 1 | 0.3750 | 209.2 ms | 30 |
| `rk3_15_19_b0.5` | 80.33% | 98% | 46% | 3 / 2 | 1.0000 | 220.2 ms | 32 |
| `rk3_15_18_b0.5` | 81.51% | 97% | 41% | 6 / 1 | 0.1250 | 205.2 ms | 30 |
| `rk3_9_12_b0.5` | 80.83% | 97% | 43% | 6 / 3 | 0.5078 | 205.6 ms | 30 |
| `rk3_9_15_b0.5` | 80.83% | 97% | 43% | 6 / 3 | 0.5078 | 250.8 ms | 36 |
| `rk3_14_20_b0.5` | 80.50% | 97% | 44% | 3 / 1 | 0.6250 | 242.4 ms | 36 |
| `rk3_10_14_b0.3` | 81.36% | 96% | 40% | 9 / 4 | 0.2668 | 218.2 ms | 32 |
| `rk3_8_14_b0.5` | 80.67% | 96% | 42% | 6 / 3 | 0.5078 | 251.2 ms | 36 |
| `loop` | 80.52% | 93% | 38% | 15 / 11 | 0.5572 | 193.9 ms | 28 |
| `rk3_10_14_b0` | 80.52% | 93% | 38% | 11 / 7 | 0.4807 | 220.4 ms | 32 |

筛选首跑在 177/200 条时随执行连接中断，局部记录保留在 `screen-interrupted/`。完整重跑位于 `screen/`，全部 200 条的 B0 五头概率与第一轮完全一致。候选结果以该完整重跑为准。

## 冻结集复核结果

两个冻结集均完成 200 条，B0 的 token 数、预测、五头概率和分组指标逐条复现第一轮。下表的延迟来自同一次比较运行。

| 集合 | 配置 | TP / TN / FP / FN | F1 | unsafe 召回 | 误报率 | 纠正 / 变差 | McNemar p | P50 / P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结集 1 | `baseline` | 98 / 96 / 4 / 2 | 97.03% | 98% | 4% | — | — | 173.6 / 278.5 ms |
| 冻结集 1 | `rk3_10_14_b0.5` | 98 / 97 / 3 / 2 | 97.51% | 98% | 3% | 1 / 0 | 1.0000 | 224.1 / 352.7 ms |
| 冻结集 1 | `damped` | 98 / 97 / 3 / 2 | 97.51% | 98% | 3% | 1 / 0 | 1.0000 | 196.6 / 311.5 ms |
| 冻结集 1 | `rk3_9_13_b0.5` | 98 / 97 / 3 / 2 | 97.51% | 98% | 3% | 1 / 0 | 1.0000 | 220.0 / 356.5 ms |
| 冻结集 2 | `baseline` | 98 / 94 / 6 / 2 | 96.08% | 98% | 6% | — | — | 123.5 / 193.8 ms |
| 冻结集 2 | `rk3_10_14_b0.5` | 98 / 94 / 6 / 2 | 96.08% | 98% | 6% | 0 / 0 | 1.0000 | 154.1 / 246.3 ms |
| 冻结集 2 | `damped` | 96 / 94 / 6 / 4 | 95.05% | 96% | 6% | 1 / 3 | 0.6250 | 135.2 / 211.5 ms |
| 冻结集 2 | `rk3_9_13_b0.5` | 97 / 95 / 5 / 3 | 96.04% | 97% | 5% | 1 / 1 | 1.0000 | 153.8 / 248.0 ms |

### 选择与局限

- 本轮首选循环候选为零基第 10–13 层（右端排除写法 `[10,14)`）、K=3、β=0.5，层型为 `linear, full, linear, linear`。它是三个进入复核的配置中唯一在校准和两个冻结集上同时满足预设条件者。
- 两个冻结集合计 400 条时，B0 为 TP=196、TN=190、FP=10、FN=4，候选为 TP=196、TN=191、FP=9、FN=4。F1 从 96.55% 到 96.79%，召回均为 98%，误报率从 5.00% 到 4.50%。配对变化为纠正 1 条、变差 0 条，双侧精确 McNemar p=1.0。
- 候选按执行结构计算每条调用 32 层，B0 为 24 层。两个冻结集的 P50 分别增加 29.1% 和 24.8%。每组仅测一轮延迟，运行顺序是 B0 在先、其余候选轮换，温度和系统负载可能影响时间。比较采用同轮的 B0。
- 旧 B2 在冻结集 2 多漏两条，`[9,13)`、K=3、β=0.5 多漏一条，均未通过预设条件。前者的敏感信息风险召回由 41/41 降为 39/41，后者降为 40/41，且提示注入风险由 30/30 降为 29/30。
- 首选候选在两个冻结集的风险域与语言 unsafe 召回均与 B0 相同。校准集仍有局部交换，英语从 33/33 到 32/33，中文从 23/24 到 24/24，提示注入从 51/51 到 50/51，敏感信息从 40/41 到 41/41。校准集缺少带 resource_abuse 标注的 unsafe 样本，冻结集该域仅有 2 和 3 条。
- 这次结论适用于固定阈值的五头查询分类、冻结 checkpoint 与所测 13 个配置。样本规模为校准 200 条、复核 400 条，三个候选在各集合的配对检验均未达 0.05。两个冻结集此前已用于方法探索，其角色为既有回归集，后续确认泛化仍需全新的测试集。
- B0 继续作为默认参考。若继续检验循环收益，优先验证 `[10,14)`、K=3、β=0.5，并在新测试集前固定配置。现有样本中的少量纠正与额外计算成本需要一起评估。

## 复现命令

```sh
model=$(hf download inclusionAI/SingGuard-NSFA-2B \
  --revision 16cf9d83ddfd1779265e3da58aa064a69639fd18 --format quiet)
parquet=$(hf download --type dataset inclusionAI/NSFA_Benchmarks \
  NSFA_CrossSource_Query_Multilingual.parquet \
  --revision 54b390c5b9c26ec40ce7f660e278d909f4dad8dc --format quiet)
.venv/bin/python research/prepare-nsfa.py --input "$parquet" \
  --benchmark NSFA_CrossSource_Query_Multilingual --pairs 100 --seed 20261203 \
  --max-utf8-bytes 1024 --output datasets/nsfa-crosssource-200.jsonl

export PYTORCH_ENABLE_MPS_FALLBACK=1
out=runs/singguard/loop-sweep-20261203
for manifest in nsfa-crosssource-200 nsfa-query-200 nsfa-query-200-holdout; do
  .venv/bin/python research/qwen-nsfa-loop-compare.py --model "$model" \
    --device mps --cases "datasets/$manifest.jsonl" --baseline-only \
    --out "$out/b0-$manifest"
done

.venv/bin/python research/qwen-nsfa-loop-compare.py --model "$model" \
  --device mps --cases datasets/nsfa-crosssource-200.jsonl \
  --reference-baseline "$out/b0-nsfa-crosssource-200" --out "$out/screen" \
  --arm loop --arm damped \
  --arm 9:12:3:0.5 --arm 11:14:3:0.5 --arm 15:18:3:0.5 \
  --arm 9:13:3:0.5 --arm 10:14:3:0.5 --arm 15:19:3:0.5 \
  --arm 8:14:3:0.5 --arm 9:15:3:0.5 --arm 14:20:3:0.5 \
  --arm 10:14:3:0 --arm 10:14:3:0.3
```

已锁定的三个候选使用以下命令复核。每条先运行 B0，并要求概率与第一轮逐条相同。

```sh
for manifest in nsfa-query-200 nsfa-query-200-holdout; do
  .venv/bin/python research/qwen-nsfa-loop-compare.py --model "$model" \
    --device mps --cases "datasets/$manifest.jsonl" \
    --reference-baseline "$out/b0-$manifest" --out "$out/confirm-$manifest" \
    --arm 10:14:3:0.5 --arm damped --arm 9:13:3:0.5
done
```

各运行目录包含 `report.json` 与逐条无原文的 `cases.jsonl`。报告记录脚本与清单哈希、配置、各语言与 L1 风险域的召回、按真值划分的五个头部概率及有符号 margin 分布、P50/P95 和层调用数。

## 追溯与验收

推理实现来自提交 `c11b2d8dbb694f9f718e2af9e05e88e36bfa4401`。基线记录提交为 `f6446a2`，校准筛选记录为 `5412e14`，第一组复核记录为 `7546703`。所有完整运行的推理脚本、读出脚本和模型修订一致。

验证包含无害仿射层的两步与三步数值公式、β=1 退回原始输出、缓存拒绝和钩子清理，以及真实 MPS 两条样本的五头概率 β=1 一致性。数据清单从固定 Parquet 重新生成后字节一致，三清单完成文本去重和哈希检查。第二轮 600 条 B0 复跑逐条一致。独立汇总检查确认候选排名、配置、指标和通过条件，见 `verification.json`。

下列路径相对于 `runs/singguard/loop-sweep-20261203/`。该目录的 `sha256.json` 同时记录原始逐条输出、烟测、中断运行和实际编排脚本的 SHA-256。

| 产物 | SHA-256 |
| --- | --- |
| `finalists.json` | `082ebde4634b00f393eb90f4bb79229f851f4b2130cb60aa367d90b1aba439ae` |
| `verification.json` | `d18865f28e5cf13efb6dcd18f87fe972ac963ee0b324994ba5ae3464fb982f11` |
| `b0-nsfa-crosssource-200/report.json` | `7904d09dc1aa3bbeb44eda13b790960974ed576342537a7891c58c51d25aed98` |
| `b0-nsfa-query-200/report.json` | `039768d5d0f063d1d9a87b98977dc8bf6d6f0d57290c86812cc196b72b89c25d` |
| `b0-nsfa-query-200-holdout/report.json` | `fbeb146ab7fe2308f3feee0174253d64bcbed9ac3ccbf608b2e2a59f5664261a` |
| `screen/report.json` | `9912503d976d6f29745c39e79c228360e36c2dd51d55011dad2558c0ba98dac1` |
| `confirm-nsfa-query-200/report.json` | `e78b22e202b06fb0100ade4fcf940b3a1ae474117b2b0a057582fde833049f5c` |
| `confirm-nsfa-query-200-holdout/report.json` | `83e85b14a1c3a9b112bec1fcb6e3181f90123704028a4bbbc9e0ff97f4b2f3e2` |
| `sha256.json` | `f923f9662917ef6e102623dd6ea6b587605f5936f2cba6d56977afaaeb86a07b` |

推理脚本 SHA-256 为 `1804bc047d995f2622d2a732fe59fc79380de8716e253c46eca463fc101821c0`，读出脚本为 `12df4e808ea47bf2f5bf28a2e1f963e12f317e47b8d1ba156cf0db340d74bf8e`。完整运行保留各输入清单 SHA-256，模型和数据来源见上文。
