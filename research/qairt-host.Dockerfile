FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates file unzip python3.12 python3.12-venv python-is-python3 build-essential clang cmake libgomp1 libc++1 \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update \
    && apt-get install -y --no-install-recommends flatbuffers-compiler libflatbuffers-dev rename libllvm14t64 libgl1 libglib2.0-0t64 python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /qairt-work
