# 在 Mac 的 Colima 中运行 QAIRT

本机使用 Apple Silicon Mac、Colima 和 Ubuntu 24.04 ARM64 容器。Qualcomm 的 SDK 主机工具支持 Ubuntu，文档对 ARM64 主机列出的模型转换格式为 ONNX。这里使用 Linux 原生 ARM64 工具。容器中的 `qnn-net-run --version` 已返回 `2.52.0.261104115025`。[高通 Linux 环境要求](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/linux_setup.html)

## 安装位置与版本

- 镜像为 `llm-qairt-host:ubuntu24.04`，使用 Ubuntu 24.04 和 Python 3.12。
- SDK 为 Qualcomm QAIRT Community `2.52.0.261104`，解压到工作区的 `runs/qairt/sdk/qairt/2.52.0.261104`。
- 官方 ZIP 共 3,036,597,557 字节，SHA-256 为 `e4c88416efa47eb8ed32fe2bd36fe63df58a3f4b48a347de5cf565a8c38e0961`。同一官方链接公开 GET 可下载。[Qualcomm SDK 下载页](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk)

```sh
mkdir -p runs/qairt/sdk
curl --fail --location --retry 2 \
  --output runs/qairt/sdk/qairt-2.52.0.261104.zip \
  'https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.52.0.261104/v2.52.0.261104.zip'
shasum -a 256 runs/qairt/sdk/qairt-2.52.0.261104.zip
unzip -q runs/qairt/sdk/qairt-2.52.0.261104.zip -d runs/qairt/sdk
docker build --platform linux/arm64 -t llm-qairt-host:ubuntu24.04 - < research/qairt-host.Dockerfile
```

SDK 的默认 shell 初始化选择 x86_64 路径。ARM64 容器使用 `bin/aarch64-oe-linux-gcc11.2`、`lib/aarch64-oe-linux-gcc11.2` 和 `lib/python`，并需要 Python 3.12 虚拟环境。此容器将宿主的 `runs/qairt/` 挂载为 `/qairt-work`，使用 Linux Python 处理 SDK，与 Mac Python 环境分开。

ONNX 转换环境按以下命令安装。镜像中的 `python3.12-dev` 提供 SDK 原生 Python 模块所需的共享库，`setuptools` 为 SDK 的 ONNX frontend 提供 Python 3.12 环境中的 `distutils` 兼容实现。

```sh
docker run --rm --platform linux/arm64 --volume "$PWD/runs/qairt:/qairt-work" \
  llm-qairt-host:ubuntu24.04 bash -euc '
    python3.12 -m venv /qairt-work/venv-onnx-aarch64
    source /qairt-work/venv-onnx-aarch64/bin/activate
    python -m pip install --disable-pip-version-check --only-binary=:all: \
      numpy==1.26.4 onnx==1.19.1 onnxruntime==1.23.2 onnxsim==0.6.2 \
      scipy==1.15.3 packaging==24.0 attrs==23.2.0 rich==13.9.4 mako==1.2.0 \
      pyyaml==6.0.3 safetensors==0.4.3 setuptools==80.9.0
    python -m pip check
  '
```

## ARM64 转换验收

在工作区根目录生成两个浮点输出的参考小图，再在容器内转为明确面向 CPU 的 DLC。该图把 `pre_relu` 作为显式图输出，同时保留最终输出 `result`。实测转换成功，`qairt-dlc-info` 确认两个张量均为 `APP_READ`，形状为 `[1,4]`，数据类型为 float32。同一 Linux ARM64 容器内用 ONNX Runtime 的 CPU provider 执行源 ONNX，两个输出的最大绝对误差均为 0。[主机镜像](qairt-host.Dockerfile) · [参考与数值验收脚本](qairt-smoke.py)

```sh
uv run --no-project --python 3.12 --with 'onnx==1.23.2' \
  python research/qairt-smoke.py prepare runs/qairt/smoke

docker run --rm --platform linux/arm64 --volume "$PWD/runs/qairt:/qairt-work" \
  llm-qairt-host:ubuntu24.04 bash -euc '
    sdk=/qairt-work/sdk/qairt/2.52.0.261104
    triplet=aarch64-oe-linux-gcc11.2
    source /qairt-work/venv-onnx-aarch64/bin/activate
    export QAIRT_SDK_ROOT="$sdk" QNN_SDK_ROOT="$sdk"
    export PYTHONPATH="$sdk/lib/python"
    export PATH="$sdk/bin/$triplet:$PATH"
    export LD_LIBRARY_PATH="$sdk/lib/$triplet"
    smoke=/qairt-work/smoke
    qairt-converter --target_backend CPU --input_network "$smoke/activation-smoke.onnx" \
      --output_path "$smoke/activation-smoke-cpu.dlc"
    qairt-dlc-info --input_dlc "$smoke/activation-smoke-cpu.dlc" > "$smoke/dlc-info-cpu.txt"
    printf "%s\n" "$smoke/input.raw" > "$smoke/cpu-input-list.txt"
  '
```

## CPU 后端

本机 Colima 的 Apple ARM64 客体可加载 `libQnnCpu.so` 并枚举 API。直接调用 `backendCreate` 返回 1006，SDK 定义为 `QNN_COMMON_ERROR_PLATFORM_NOT_SUPPORTED`。ARM64 Ubuntu 运行程序也在创建后端时退出。

已用 Canonical 的 Ubuntu 24.04.5 AMD64 文件系统构建 x86_64 对照容器并补齐动态链接库。在 Colima 的 QEMU 用户态模拟下，SDK x86_64 的 `qnn-net-run`、`qairt-net-run` 和 `snpe-net-run` 都在日志环形缓冲区初始化时报 `failed to init ring mutex. err 95`。两种架构的本地 CPU 测试均结束在图执行前。可将同一份 CPU 目标 DLC 带到受支持的原生 x86_64 Ubuntu 复用数值验收脚本。[Ubuntu Base 镜像](https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/) · [高通 Linux 环境要求](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/linux_setup.html)

本机留存的 `runs/qairt/smoke/activation-smoke-cpu.dlc` SHA-256 为 `4ef9c97c22142d15d38209b9539a03971758aed428b91aa62c65ca9969a6f974`。两个已保留的 float32 输出可在同目录的 `dlc-info-cpu.txt` 查看。实际的 ARM64 和 x86_64 启动日志位于 `runs/qairt/`。

OPPO 和 HTP 验收留到后续。[端侧预检手册](qairt-phone-preflight.md)
