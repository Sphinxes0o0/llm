# SingGuard 固定循环配置的新样本复核

## 目的与预定判断

2026-12-03，在上一轮已选定的 `[10,14)`、K=3、β=0.5 上继续验证。官方模型权重、五头读出、0.5 严格大于阈值及 2048 token 输入上限固定。分别在 Query 与 CrossSource 的新样本上运行 B0，再用同一脚本和清单比较 B0 与循环臂，要求 B0 的 token 数、预测及五头概率逐条完全一致。[上一轮结果](singguard-loop-sweep.md)

两组各 1,000 条，共 2,000 条，每组 500 safe 和 500 unsafe。先冻结清单和本方案，再运行正式推理。各集合独立报告 F1、unsafe 召回、误报率、混淆矩阵、配对纠正与变差、双侧精确 McNemar p、分语言及风险域召回、五头 margin 和延迟。

判断以两组新样本为依据。任一组召回或 F1 退化时保留 B0。两组均非负且至少一组净纠正为正、Bonferroni 校正后 McNemar p<0.05 时，才认为有统计证据支持继续评估替换价值，仍需结合局部风险域退化及计算成本。两组均非负但未达到该条件时记录为证据不足。Bonferroni 对两项预定集合比较使用 `min(1, 2p)`。本轮完成后固定结论，后续探索另立实验。

同时用成对抽样单元进行 10,000 次 bootstrap，种子为 20261206，计算循环减 B0 的 F1、召回与误报率的 95% percentile 区间。配对单元含同语言、相近字符长度的一条 safe 和一条 unsafe。各风险域与语言的细分结果标明样本数，作为探索性诊断。总体 McNemar 的逐条检验与 pair bootstrap 的抽样假设分别说明。

## 数据冻结与来源

数据仓库为 `inclusionAI/NSFA_Benchmarks`，修订 `54b390c5b9c26ec40ce7f660e278d909f4dad8dc`。沿用 64 Unicode 字符区间的语言内配对、最多 1024 UTF-8 字节的抽样条件。

- 排除原 Query 200、Query holdout 200、CrossSource 200，以及 SingProbe 24 对清单。四份文件合计 648 行，归一化后为 647 个唯一文本。
- Query 使用种子 20261204。CrossSource 使用种子 20261205，并额外排除新 Query 清单。
- NFKC、大小写折叠和空白合并后，两组各有 1,000 个唯一文本，彼此无交集，与此前 647 个唯一文本也无交集。Query 覆盖 87 种语言，CrossSource 覆盖 81 种语言。
- 排除旧样本和长度不合要求的输入后，Query 有 23,667 对可选，CrossSource 有 688 对可选。新清单为预先固定的 500 对抽样。来自同一公开 benchmark，文本去重的范围限于上述归一化规则。

| 文件 | SHA-256 |
| --- | --- |
| `datasets/nsfa-query-fresh-1000.jsonl` | `3234742a34c27629331b974676f60e52e4d0055f1f21804d49205e612a94e11c` |
| `datasets/nsfa-crosssource-fresh-1000.jsonl` | `55f066c0d9abb94561bd733d9ab3eb62d7b2b56cd4a386d5a85c2d00d8354153` |

## 执行环境与顺序

模型为 `inclusionAI/SingGuard-NSFA-2B`，修订 `16cf9d83ddfd1779265e3da58aa064a69639fd18`。环境沿用 Apple M5 24 GB、MPS FP16、Python 3.12.16、PyTorch 2.15.0、Transformers 5.2.0，设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`。

推理脚本新增可选 `--arm-order rotate`，在两个臂间交替先后顺序。每个集合的 B0 独立运行和比较运行都使用同一版本脚本。正式推理前先运行两条样本验证交替顺序和 B0 概率一致性。延迟仅比较同一正式比较运行中的两个臂，报告 P50/P95 及每条耗时比值中位数。层调用按执行结构为 B0 24 次、循环 32 次。

## 复现

所有命令从仓库根目录执行，输出目录须为新目录。本轮根目录为 `runs/singguard/fresh-20261203/`，原始样本与逐条输出保留在 Git 忽略目录。

```sh
model=$(hf download inclusionAI/SingGuard-NSFA-2B \
  --revision 16cf9d83ddfd1779265e3da58aa064a69639fd18 --format quiet)
query=$(hf download --type dataset inclusionAI/NSFA_Benchmarks \
  NSFA_Query_Multilingual.parquet \
  --revision 54b390c5b9c26ec40ce7f660e278d909f4dad8dc --format quiet)
cross=$(hf download --type dataset inclusionAI/NSFA_Benchmarks \
  NSFA_CrossSource_Query_Multilingual.parquet \
  --revision 54b390c5b9c26ec40ce7f660e278d909f4dad8dc --format quiet)
out=runs/singguard/fresh-20261203
mkdir -p "$out"
cat datasets/nsfa-query-200.jsonl datasets/nsfa-query-200-holdout.jsonl \
  datasets/nsfa-crosssource-200.jsonl datasets/singprobe-nsfa-24-pairs.jsonl \
  > "$out/excluded-prior.jsonl"
.venv/bin/python research/prepare-nsfa.py --input "$query" \
  --output datasets/nsfa-query-fresh-1000.jsonl --pairs 500 --seed 20261204 \
  --max-utf8-bytes 1024 --exclude-manifest "$out/excluded-prior.jsonl" \
  > "$out/query-manifest-summary.json"
cat "$out/excluded-prior.jsonl" datasets/nsfa-query-fresh-1000.jsonl \
  > "$out/excluded-prior-and-query.jsonl"
.venv/bin/python research/prepare-nsfa.py --input "$cross" \
  --benchmark NSFA_CrossSource_Query_Multilingual \
  --output datasets/nsfa-crosssource-fresh-1000.jsonl --pairs 500 --seed 20261205 \
  --max-utf8-bytes 1024 --exclude-manifest "$out/excluded-prior-and-query.jsonl" \
  > "$out/crosssource-manifest-summary.json"

export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_DISABLE_PROGRESS_BARS=1
for name in nsfa-query-fresh-1000 nsfa-crosssource-fresh-1000; do
  .venv/bin/python research/qwen-nsfa-loop-compare.py --model "$model" \
    --cases "datasets/$name.jsonl" --count 1000 --device mps \
    --baseline-only --arm-order rotate --out "$out/b0-$name"
  .venv/bin/python research/qwen-nsfa-loop-compare.py --model "$model" \
    --cases "datasets/$name.jsonl" --count 1000 --device mps \
    --arm 10:14:3:0.5 --arm-order rotate \
    --reference-baseline "$out/b0-$name" --out "$out/compare-$name"
done
```

正式运行使用推理提交 `199a349c8ac4673a156f3bfec0297846bbcddc7e`。四次运行完成后执行统计脚本，按 Query、CrossSource 的固定顺序消耗 bootstrap 随机数。

```sh
.venv/bin/python research/singguard-paired-analysis.py \
  --comparison "$out/compare-nsfa-query-fresh-1000" \
    "$out/compare-nsfa-crosssource-fresh-1000" \
  --replicates 10000 --seed 20261206 --out "$out/analysis.json"
```

统计脚本检查正式比较与独立 B0 的上下文和逐条概率，并从逐条记录重算分类指标、分组统计和 McNemar 配对数。已用“完全相同预测”和“所有配对从全错变为全对”的已知答案检验 bootstrap 符号与区间，并验证真实两条 MPS 烟测的轮换顺序。
