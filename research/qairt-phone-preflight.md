# OPPO Find X7 Ultra 的 QAIRT 验证

2026-12-02 环境核查。此流程适用于 SingProbe 的端侧激活采集验证。SingGuard 的 NSFA 分类和 Loop Transformer 对照在独立课题中记录。[激活观测与记录格式](../qairt-activation-observability.md) · [SingGuard 课题](singguard-loop-transformer-research-topic.md)

## 环境与待验证项

| 环节 | 已确认 | 下一项验收证据 |
| --- | --- | --- |
| Mac | arm64，ADB 已启动，`adb devices -l` 返回空列表。 | USB 接入后设备状态为 `device`，记录型号、Android、系统版本和 ABI。 |
| Linux | 当前 Colima 正在运行，Docker 服务端为 `linux/arm64`，虚拟机为 Ubuntu 24.04.4 LTS / aarch64 / Python 3.12.3。 | 在安装 SDK 后验证 ONNX 转换器。离线 HTP context 生成如果缺少 ARM64 工具或后端，转用 x86_64 Ubuntu 24.04。 |
| QAIRT | Mac 和 Colima 的常用路径及 `PATH` 中未发现 SDK。官方产品页的当前下载指向 Community `2.52.0.261104`，该链接在当前环境的匿名 HEAD 请求返回 HTTP 403。 | 从 Qualcomm 软件入口获取归档，记录版本和 SHA-256，在 Linux 验证主机和 Android 工具齐全。 |
| OPPO | 官方规格为骁龙 8 Gen 3。高通将 SM8650 列为 SoC model `57`、`aarch64-android`、Hexagon HTP `V75`。 | 加载目标 SDK 的 HTP 后端，取得运行日志、HTP profiling 和两个张量文件。 |

Qualcomm 的 Linux 支持表列出 x86_64 Ubuntu 22.04 / 24.04，以及 ARM64 Ubuntu 24.04。ARM64 上确认的模型转换路径是 ONNX。文档给出的离线 HTP context 生成示例使用 x86_64 工具链。ADB 可以继续在 Mac 上负责部署和取回结果。[Qualcomm SDK 产品页](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) · [SDK 下载目录](https://www.qualcomm.com/developer/software/list?displayType=SDK) · [Linux 主机支持](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/linux_setup.html) · [离线 HTP 工具](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html) · [芯片支持表](https://docs.qualcomm.com/nav/home/QNN_general_overview.html?product=924033590759186372) · [OPPO 规格](https://www.oppo.com/cn/smartphones/series-find-x/find-x7-ultra/specs/)

## 双输出验证图

使用固定形状 `[1, 4]` 的 ONNX 图。中间的 `pre_relu` 是显式图输出，同时传给 `Relu` 生成第二个输出 `result`。固定测试输入为 `[-2, -1, 2, -4]`，浮点参考分别为 `[-4, 1, 2, -2]` 和 `[0, 1, 2, 0]`。以下命令在工作区根目录运行，写入本地忽略目录 `runs/qairt/smoke/`，并先用 ONNX 参考执行器检查端口与数值。

```sh
uv run --no-project --python 3.12 --with 'onnx==1.23.2' python - <<'PY'
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

out = Path("runs/qairt/smoke")
out.mkdir(parents=True, exist_ok=True)

def value_info(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])

weights = np.diag([2, -1, 1, 0.5]).astype(np.float32)
graph = helper.make_graph(
    [helper.make_node("MatMul", ["input", "weights"], ["pre_relu"], name="affine"),
     helper.make_node("Relu", ["pre_relu"], ["result"], name="relu")],
    "activation_smoke",
    [value_info("input")],
    [value_info("pre_relu"), value_info("result")],
    [numpy_helper.from_array(weights, name="weights")],
)
model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
sample = np.array([[-2, -1, 2, -4]], dtype="<f4")
outputs = ReferenceEvaluator(model).run(None, {"input": sample})
np.testing.assert_array_equal(outputs[0], [[-4, 1, 2, -2]])
np.testing.assert_array_equal(outputs[1], [[0, 1, 2, 0]])

onnx.save(model, out / "activation-smoke.onnx")
sample.tofile(out / "input.raw")
for name, values in zip(("pre_relu", "result"), outputs):
    values.astype("<f4").tofile(out / (name + ".reference.raw"))
calibration_paths = []
for index, values in enumerate((sample, -sample, sample * 1.5)):
    raw_path = out / f"calibration-{index}.raw"
    values.astype("<f4").tofile(raw_path)
    calibration_paths.append(str(raw_path.resolve()))
(out / "calibration-linux.txt").write_text("\n".join(calibration_paths) + "\n")
print(f"ONNX {onnx.__version__}: two float32 outputs, shape [1, 4], exact match")
PY
```

本机临时目录已实测上述命令。两个参考输出的形状均为 `[1, 4]`，与预期数组逐值一致。生成的 ONNX 图为 267 字节，三个校准输入、固定输入与两个浮点参考各为 16 字节。

## Linux 转换和打包

1. 在选定 Ubuntu 主机上解压同一版 SDK，运行其 `bin/envsetup.sh`，用 `--help` 验证 `qairt-converter`、`qairt-quantizer` 和 `qnn-context-binary-generator`。如果切换 Linux 主机或挂载路径，按新的工作目录重新生成校准清单中的绝对路径。
2. 把 `activation-smoke.onnx` 转为 DLC，使用 `calibration-linux.txt` 量化，再使用 HTP 后端生成 context。生成时选择设备配置 `dsp_arch: "v75"`、`soc_id: 57`。核对图元数据或运行报告包含 `pre_relu` 和 `result` 两个输出，记录文件长度、量化配置和 SHA-256。若转换器优化后改名，保存映射。
3. 打包同一 SDK 的 Android `qnn-net-run`、`libQnnHtp.so`、`libQnnHtpV75Stub.so`、所需的 `libQnnSystem.so` 和 `libQnnHtpPrepare.so`，以及适用于该设备的 V75 skel 或 SDK 文档要求的系统驱动加载方式。先核对锁定固件要求的签名与进程域。把 context 统一命名为 `activation-smoke.bin`，随 `input.raw` 放进同一上传目录。[ONNX 到 QNN 教程](https://docs.qualcomm.com/nav/home/onnx_to_qnn_tutorial_linux_host.html?product=924033590759186372) · [HTP 设备配置与动态库加载](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html) · [Android 打包示例](https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/qualcomm/doc/LITERT_QNN_NATIVE_RUN.md#32-android-htp)

## 手机上验证

手机接入后，在确认 USB 调试授权的终端执行以下只读检查。记录型号和版本时，公开报告省略设备序列号。

```sh
adb devices -l
adb -s "<SERIAL>" shell getprop ro.product.model
adb -s "<SERIAL>" shell getprop ro.build.version.release
adb -s "<SERIAL>" shell getprop ro.build.display.id
adb -s "<SERIAL>" shell getprop ro.product.cpu.abi
```

以新建的 `/data/local/tmp/qairt-activation-smoke/` 作为本次工作目录。上传 Linux 打包产物。设备端 input list 一行写 `/data/local/tmp/qairt-activation-smoke/input.raw`。在设备端按所用 SDK 的加载方式设置 `LD_LIBRARY_PATH` 和 `ADSP_LIBRARY_PATH`。选用 `libQnnHtp.so` 执行，记录标准输出、退出状态、profiling 和两个输出。

```sh
./qnn-net-run --backend ./libQnnHtp.so --retrieve_context ./activation-smoke.bin \
  --input_list ./input-list.txt --output_dir ./out --log_level info \
  --profiling_level detailed --output_data_type float_and_native
```

1. 拉回 `out/Result_0/` 的两个浮点输出和 profiling 文件。确认 HTP 图的执行事件，再比较两个四元素向量与浮点参考的最大绝对误差。为本小图预先设定最大绝对误差上限 `0.1`，并记录原生 dtype 与 encodings，便于复核。
2. 小图通过后，优先验证与本地实验对应的 Qwen3.5 文本图中的一个 decoder 层。先固定短文本的 token ID 和 prefill 长度，在参考图和观测图分别记录最终输出变化、层向量数值、位置、拷贝耗时。Qwen3.5 的线性注意力状态和普通 KV 状态分别校验，再进入单 token decode。
3. 把经反量化的层向量写成现有 NDJSON，保留设备标识、图版本、tokenizer revision、tap、逻辑层、token 位置和量化配置。用相同输入重复、固定续写和标注配对复查文件中的连接关系。可视化记录只存实验 ID、token ID 与张量。[NDJSON 格式](../qairt-activation-observability.md#查看器和记录格式) · [HTP Profiling](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html)

如果转换保留原名，将设备 `Result_0` 中的两个浮点文件取回到 `runs/qairt/smoke/device/`，运行以下数值检查。若转换阶段重命名，先按已保存的映射调整文件名。

```sh
python3 - <<'PY'
import math
import struct
from pathlib import Path

workdir = Path("runs/qairt/smoke")
for name in ("pre_relu", "result"):
    reference = struct.unpack("<4f", (workdir / (name + ".reference.raw")).read_bytes())
    actual = struct.unpack("<4f", (workdir / "device" / (name + ".raw")).read_bytes())
    if not all(math.isfinite(value) for value in actual):
        raise SystemExit(f"{name}: non-finite output")
    error = max(abs(a - b) for a, b in zip(reference, actual))
    print(f"{name}: max absolute error {error:.6f}")
    if error > 0.1:
        raise SystemExit(f"{name}: exceeds the smoke-test tolerance")
PY
```
