# 💫 Enflame（燧原）[enflame](https://github.com/flagos-ai/FlagTree/tree/main/third_party/enflame/)3.6

- Based on Triton 3.6, x64
- Available for GCU300 (S60), GCU400 (L300/L600)

## 1. Quick start

**1.1 Use the image (GCU300|GCU400)**

Tips: You can use `apt install aria2; aria2c -c ...` instead of `wget ...` to download large files with resume support.

```shell
# GCU300
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-enflame-py312-gcu300-1.9.29-ubuntu24.04:202610-3.6-torch2.11.0-vllm0.24.0
## GCU300 Plan A: docker pull (21.9GB)
docker pull ${IMAGE}
## GCU300 Plan B: docker load (4.1GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-enflame-py312-gcu300-1.9.29-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
docker load -i flagtree-enflame-py312-gcu300-1.9.29-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
```

```shell
# GCU400
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-enflame-py312-gcu400-1.10.25-ubuntu24.04:202610-3.6-torch2.11.0-vllm0.24.0
## GCU400 Plan A: docker pull (23.4GB)
docker pull ${IMAGE}
## GCU400 Plan B: docker load (4.4GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-enflame-py312-gcu400-1.10.25-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
docker load -i flagtree-enflame-py312-gcu400-1.10.25-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
```

```shell
# host
efsmi
cat /sys/module/enflame/version  # GCU300: 1.9.29, GCU400: 4.1.6

CONTAINER=flagtree-dev-xxx
docker run -dit \
    --privileged --shm-size 32gb \
    -v /etc/localtime:/etc/localtime:ro \
    -v /home:/home -v /data:/data \
    -w /root --name ${CONTAINER} ${IMAGE} bash
docker exec -it ${CONTAINER} /bin/bash

# container
dpkg -s triton-gcu  # GCU300: 1.0.20261116.cc.1.9.29, GCU400: 1.0.20261116.cc.4.1.6
```

**1.2 Source-free Installation**

```shell
# Note: First install PyTorch, then execute the following commands
python3 -m pip uninstall -y triton --break-system-packages  # Repeat the cmd until fully uninstalled
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
python3.12 -m pip install flagtree===0.7.0+enflame3.6 --break-system-packages $RES
```

## 2. Build from Source

**2.1 Manually download the FlagTree dependencies**

If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
mkdir -p ~/.flagtree/enflame; cd ~/.flagtree/enflame
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/enflame-llvm23-fc83c68-gcc9-x64_v0.4.0.tar.gz
tar zxvf enflame-llvm23-fc83c68-gcc9-x64_v0.4.0.tar.gz
```

**2.2 Manually download the Triton dependencies**

The Triton dependencies are already downloaded and installed in the image.
If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
cd ${YOUR_CODE_DIR}/FlagTree
# For Triton 3.6 (x64)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/build-deps-triton_3.6.x-linux-x64.tar.gz
sh python/scripts/unpack_triton_build_deps.sh ./build-deps-triton_3.6.x-linux-x64.tar.gz
```

After executing the above script, the original ~/.triton directory will be renamed, and a new ~/.triton directory will be created to store the pre-downloaded packages.
Note that the script will prompt for manual confirmation during execution.

**2.3 Build Commands**

```shell
cd ${YOUR_CODE_DIR}/FlagTree
git checkout main
export FLAGTREE_BACKEND=enflame
MAX_JOBS=32 python3 -m pip install . --no-build-isolation -v --break-system-packages
```

## 3. Testing and validation

After installing `flagtree`, you can check it with:

```shell
python3 -m pip show flagtree
```

Refer to [Tests of enflame3.6 backend](https://github.com/flagos-ai/FlagTree/tree/main/.github/workflows/enflame3.6-gcu400-build-and-test.yml)

## 4. Run Qwen vLLM benchmark

**4.0 Use the image**

```shell
# GCU300
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-enflame-py312-gcu300-1.9.29-ubuntu24.04:202610-3.6-torch2.11.0-vllm0.24.0
## GCU300 Plan A: docker pull (21.9GB)
docker pull ${IMAGE}
## GCU300 Plan B: docker load (4.1GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-enflame-py312-gcu300-1.9.29-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
docker load -i flagtree-enflame-py312-gcu300-1.9.29-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
```

```shell
# GCU400
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-enflame-py312-gcu400-1.10.25-ubuntu24.04:202610-3.6-torch2.11.0-vllm0.24.0
## GCU400 Plan A: docker pull (23.4GB)
docker pull ${IMAGE}
## GCU400 Plan B: docker load (4.4GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-enflame-py312-gcu400-1.10.25-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
docker load -i flagtree-enflame-py312-gcu400-1.10.25-ubuntu24.04.202610-3.6-torch2.11.0-vllm0.24.0.tar.gz
```

**4.1 Install FlagOS**

Install flagtree as described above.

Install flag_gems and vllm-plugin-fl as follows.

```shell
git clone https://github.com/flagos-ai/FlagGems.git
cd FlagGems; git checkout v5.4.0.dev0
python3 -m pip install --no-build-isolation .
```

```shell
git clone https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL; git checkout 3a27a6fb2
python3 -m pip install --no-build-isolation .
```

**4.2 Download the model**

```shell
python3 -m modelscope.cli.cli download --model Qwen/Qwen3.6-27B \
    --local_dir ${MODEL_DIR}/Qwen3.6-27B
python3 -m modelscope.cli.cli download --model Qwen/Qwen3.6-35B-A3B \
    --local_dir ${MODEL_DIR}/Qwen3.6-35B-A3B
```

**4.3 Run the benchmark**

```shell
# ~/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3  # GCU300 * 4 for Qwen3.6-27B
export VLLM_QWEN3_PORT=7000
```

```shell
export BENCH_SCRIPT_DIR="${GIT_DIR}/FlagTree/.github/workflows/benchmark/enflame/enflame3.6-qwen3.6"
cd ${MODEL_DIR}
vim ${BENCH_SCRIPT_DIR}/start.sh  # Edit vllm serve Qwen3.6-27B or Qwen3.6-35B-A3B
bash ${BENCH_SCRIPT_DIR}/start.sh
bash ${BENCH_SCRIPT_DIR}/test.sh
vim ${BENCH_SCRIPT_DIR}/all_perf.py  # Edit TOKENIZER_PATH
bash ${BENCH_SCRIPT_DIR}/perf.sh
bash ${BENCH_SCRIPT_DIR}/stop.sh
```

Refer to [Qwen Benchmark of enflame3.6 backend](https://github.com/flagos-ai/FlagTree/tree/main/.github/workflows/enflame3.6-qwen-benchmark.yml)

---

# 💫 Enflame（燧原）[enflame](https://github.com/flagos-ai/FlagTree/tree/triton_v3.5.x/third_party/enflame/)3.5

- Based on Triton 3.5, x64
- Available for GCU300 (S60), GCU400 (L300/L600)

## 1. Quick start

**1.1 Use the image (GCU300|GCU400)**

```shell
# Plan A: docker pull (13.3GB)
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-enflame3.5-py312-torch2.9.1-ubuntu24.04:202603
docker pull ${IMAGE}
# Plan B: docker load (2.8GB)
IMAGE=flagtree-enflame3.5-py312-torch2.9.1-ubuntu24.04:202603
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-enflame3.5-py312-torch2.9.1-ubuntu24.04.202603.tar.gz
docker load -i flagtree-enflame3.5-py312-torch2.9.1-ubuntu24.04.202603.tar.gz
```

```shell
# host
CONTAINER=flagtree-dev-xxx
docker run -dit \
    --privileged \
    -v /etc/localtime:/etc/localtime:ro \
    -v /home:/home \
    -w /root --name ${CONTAINER} ${IMAGE} bash
docker cp ${CONTAINER}:/enflame enflame    # Will create ./enflame dir
bash enflame/driver/enflame-x86_64-gcc-1.7.2.14-20260302150833.run
efsmi
docker stop ${CONTAINER}
docker start ${CONTAINER}
docker exec -it ${CONTAINER} /bin/bash

# container
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/topsruntime_1.10.25-1_amd64.deb
dpkg -i topsruntime_1.10.25-1_amd64.deb    # If efsmi shows 1.10.25 on the host
```

**1.2 Source-free Installation**

```shell
# Note: First install PyTorch, then execute the following commands
python3 -m pip uninstall -y triton --break-system-packages  # Repeat the cmd until fully uninstalled
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
python3.12 -m pip install flagtree===0.5.0+enflame3.5 --break-system-packages $RES
```

## 2. Build from Source

**2.1 Manually download the FlagTree dependencies**

If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
mkdir -p ~/.flagtree/enflame; cd ~/.flagtree/enflame
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/enflame-llvm22-189e06b-gcc9-x64_v0.4.0.tar.gz
tar zxvf enflame-llvm22-189e06b-gcc9-x64_v0.4.0.tar.gz
```

**2.2 Manually download the Triton dependencies**

The Triton dependencies are already downloaded and installed in the image.
If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
cd ${YOUR_CODE_DIR}/FlagTree
# For Triton 3.5 (x64)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/build-deps-triton_3.5.x-linux-x64.tar.gz
sh python/scripts/unpack_triton_build_deps.sh ./build-deps-triton_3.5.x-linux-x64.tar.gz
```

After executing the above script, the original ~/.triton directory will be renamed, and a new ~/.triton directory will be created to store the pre-downloaded packages.
Note that the script will prompt for manual confirmation during execution.

**2.3 Build Commands**

```shell
cd ${YOUR_CODE_DIR}/FlagTree
git checkout -b triton_v3.5.x origin/triton_v3.5.x
export FLAGTREE_BACKEND=enflame
MAX_JOBS=8 python3 -m pip install . --no-build-isolation -v --break-system-packages
```

## 3. Testing and validation

After installing `flagtree`, you can check it with:

```shell
python3 -m pip show flagtree
```

Refer to [Tests of enflame3.5 backend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.5.x/.github/workflows/enflame3.5-gcu400-build-and-test.yml)

---

# 💫 Enflame（燧原）[enflame](https://github.com/flagos-ai/FlagTree/tree/triton_v3.3.x/third_party/enflame/)3.3

- Based on Triton 3.3, x64
- Available for GCU300 (S60)

## 1. Quick start

**1.1 Use the image (GCU300)**

```shell
# Plan A: docker pull (12.5GB)
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-enflame3.3-py310-torch2.7.0-ubuntu22.04:202603
docker pull ${IMAGE}
# Plan B: docker load (5.7GB)
IMAGE=flagtree-enflame3.3-py310-torch2.7.0-ubuntu22.04:202603
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-hcu-py310-torch2.9.0-ubuntu22.04.202603.tar.gz
docker load -i flagtree-hcu-py310-torch2.9.0-ubuntu22.04.202603.tar.gz
```

```shell
CONTAINER=flagtree-dev-xxx
docker run -dit \
    --privileged \
    -v /etc/localtime:/etc/localtime:ro \
    -v /home:/home \
    -w /root --name ${CONTAINER} ${IMAGE} bash
docker cp ${CONTAINER}:/enflame enflame    # Will create ./enflame dir
bash enflame/driver/enflame-x86_64-gcc-1.6.3.12-20251115104629.run
efsmi
docker stop ${CONTAINER}
docker start ${CONTAINER}
docker exec -it ${CONTAINER} /bin/bash
```

**1.2 Source-free Installation**

```shell
# Note: First install PyTorch, then execute the following commands
python3 -m pip uninstall -y triton  # Repeat the cmd until fully uninstalled
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
python3.10 -m pip install flagtree===0.4.0+enflame3.3 $RES
```

## 2. Build from Source

**2.1 Manually download the FlagTree dependencies**

If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
mkdir -p ~/.flagtree/enflame; cd ~/.flagtree/enflame
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/enflame-llvm21-d752c5b-gcc9-x64_v0.3.0.tar.gz
tar zxvf enflame-llvm21-d752c5b-gcc9-x64_v0.3.0.tar.gz
```

**2.2 Manually download the Triton dependencies**

The Triton dependencies are already downloaded and installed in the image.
If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
cd ${YOUR_CODE_DIR}/FlagTree
# For Triton 3.3 (x64)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/build-deps-triton_3.3.x-linux-x64.tar.gz
sh python/scripts/unpack_triton_build_deps.sh ./build-deps-triton_3.3.x-linux-x64.tar.gz
```

After executing the above script, the original ~/.triton directory will be renamed, and a new ~/.triton directory will be created to store the pre-downloaded packages.
Note that the script will prompt for manual confirmation during execution.

**2.3 Build Commands**

```shell
cd ${YOUR_CODE_DIR}/FlagTree/python
git checkout -b triton_v3.3.x origin/triton_v3.3.x
export FLAGTREE_BACKEND=enflame
MAX_JOBS=8 python3 -m pip install . --no-build-isolation -v
```

## 3. Testing and validation

After installing `flagtree`, you can check it with:

```shell
python3 -m pip show flagtree
```

Refer to [Tests of enflame3.3 backend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.3.x/.github/workflows/enflame-gcu300-3.3-build-and-test.yml)
