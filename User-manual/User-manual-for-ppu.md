# 💫 T-Head（平头哥）[ppu](https://github.com/flagos-ai/FlagTree/tree/main/third_party/ppu/)3.6

- Based on Triton 3.6, x64
- Available for 810E, 890P

## 1. Quick start

**1.1 Use the image (810E|890P)**

Tips: You can use `apt install aria2; aria2c -c ...` instead of `wget ...` to download large files with resume support.

```shell
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04:202608-3.6-base
## Plan A: docker pull (42.7GB)
docker pull ${IMAGE}
## Plan B: docker load (18GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04.202608-3.6-base.tar.gz
docker load -i flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04.202608-3.6-base.tar.gz
```

```shell
# host
ppu-smi  # Driver Version: 1.3.2-d7f5a2

CONTAINER=flagtree-dev-xxx
devices=(); for i in {0..15}; do devices+=(--device=/dev/alixpu_ppu$i); done
docker run -dit \
    --network=host --shm-size 32g \
    --device=/dev/alixpu --device=/dev/alixpu_ctl \
    "${devices[@]}" \
    -v /etc/localtime:/etc/localtime:ro \
    -v /data:/data -v /home:/home \
    -w /root --name ${CONTAINER} ${IMAGE} bash
docker exec -it ${CONTAINER} /bin/bash

# container
cat /usr/local/PPU_SDK/release.yaml  # version: 2.1.0-a5f865
ppu-smi  # HGGC Version: 13.0
export CUDA_VISIBLE_DEVICES=0  # Select chip
```

Image info:

```shell
## Main software packages:
torch==2.10.0, torchvision==0.25.0, torchaudio==2.10.0,
flashinfer-python==0.6.8.post1+v0.1.0.ppu2.1.0,
numpy==1.26.0, pandas==3.0.5, pybind11==3.1.0, distro==1.9.0, SQLAlchemy==2.0.52, scipy==1.11.3,
nanobind==3.0.0, setuptools==80.10.2, wheel==0.48.0

mlir==0.5.0 --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple  # For building
    export PATH=/usr/local/lib/python3.12/dist-packages/mlir/llvm_artifact/bin:${PATH}  # For TLE-Raw
```

**1.2 Source-free Installation**

```shell
# Note: First install PyTorch, then execute the following commands
python3 -m pip uninstall -y triton  # Repeat the cmd until fully uninstalled
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
python3.12 -m pip install flagtree===0.7.1+ppu3.6 $RES
```

## 2. Build from Source

**2.1 Manually download the LLVM**

If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
python3.12 -m pip install mlir $RES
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
export FLAGTREE_BACKEND=ppu
MAX_JOBS=32 python3 -m pip install . --no-build-isolation -v
```

## 3. Testing and validation

After installing `flagtree`, you can check it with:

```shell
python3 -m pip show flagtree
```

Refer to [Tests of ppu3.6 backend](https://github.com/flagos-ai/FlagTree/tree/main/.github/workflows/ppu3.6-build-and-test.yml)

## 4. Run Qwen vLLM benchmark

**4.0 Use the image (810E|890P)**

```shell
# vllm0.32.0
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04:202611-3.6-vllm0.32.0
## Plan A: docker pull (40GB)
docker pull ${IMAGE}
## Plan B: docker load (14GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04.202611-3.6-vllm0.32.0.tar.gz
docker load -i flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04.202611-3.6-vllm0.32.0.tar.gz

## Main software packages:
vllm==0.32.0+flagos, transformers==5.19.0,
torch==2.10.0+v0.1.0.ppu2.1.1, torchvision==0.25.0+v0.1.0.ppu2.1.1, torchaudio==2.10.0+v0.1.0.ppu2.1.1,
numpy==1.26.4, pandas==3.1.1, pybind11==3.1.0, distro==1.9.0, SQLAlchemy==2.0.48, scipy==1.16.0,
nanobind==3.1.0, setuptools==80.10.2, wheel==0.48.0
mlir==0.5.0 --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple  # For building
    export PATH=/usr/local/lib/python3.12/dist-packages/mlir/llvm_artifact/bin:${PATH}  # For TLE-Raw
```

```shell
# vllm0.24.0
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04:202607-3.6-vllm0.24.0
## Plan A: docker pull (42.8GB)
docker pull ${IMAGE}
## Plan B: docker load (18GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04.202607-3.6-vllm0.24.0.tar.gz
docker load -i flagtree-ppu-py312-torch2.10.0-sdk2.1.0-cu130-ubuntu24.04.202607-3.6-vllm0.24.0.tar.gz

## Main software packages:
vllm==0.24.0+empty, transformers==5.8.1,
torch==2.10.0, torchvision==0.25.0, torchaudio==2.10.0,
flashinfer-python==0.6.8.post1+v0.1.0.ppu2.1.0,
numpy==1.26.0, pandas==3.0.5, pybind11==3.1.0, distro==1.9.0, SQLAlchemy==2.0.52, scipy==1.11.3,
nanobind==3.0.0, setuptools==80.10.2, wheel==0.48.0
mlir==0.5.0 --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple  # For building
    export PATH=/usr/local/lib/python3.12/dist-packages/mlir/llvm_artifact/bin:${PATH}  # For TLE-Raw
```

**4.1 Install FlagOS**

Install flagtree as described above.

Install flag_gems, flaggems_vllm and vllm-plugin-fl as follows.

```shell
git clone https://github.com/flagos-ai/FlagGems.git
cd FlagGems
git checkout v5.4.0  # For vllm0.32.0
git checkout v5.3.4  # For vllm0.24.0
python3 -m pip install --no-build-isolation .
```

```shell
git clone https://github.com/flagos-ai/FlagGems-vllm.git
cd FlagGems-vllm
git checkout af184e5  # For vllm0.32.0
python3 -m pip install --no-build-isolation .
```

```shell
git clone https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL
git checkout 814b6d3  # For vllm0.32.0
git checkout v0.3.0-rc2.post1  # For vllm0.24.0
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
export CUDA_VISIBLE_DEVICES=0,1  # 810E * 2 for Qwen3.6-27B
export VLLM_QWEN3_PORT=7000
```

```shell
export BENCH_SCRIPT_DIR="${GIT_DIR}/FlagTree/.github/workflows/benchmark/ppu/ppu3.6-qwen3.6"
cd ${MODEL_DIR}
vim ${BENCH_SCRIPT_DIR}/start.sh  # Edit vllm serve Qwen3.6-27B or Qwen3.6-35B-A3B
bash ${BENCH_SCRIPT_DIR}/start.sh
bash ${BENCH_SCRIPT_DIR}/test.sh
vim ${BENCH_SCRIPT_DIR}/all_perf.py  # Edit TOKENIZER_PATH
bash ${BENCH_SCRIPT_DIR}/perf.sh
bash ${BENCH_SCRIPT_DIR}/stop.sh
```

Refer to [Qwen Benchmark of ppu3.6 backend](https://github.com/flagos-ai/FlagTree/tree/main/.github/workflows/ppu3.6-qwen-benchmark.yml)

