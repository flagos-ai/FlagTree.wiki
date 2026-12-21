# 💫 Huawei Ascend（华为昇腾）[ascend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.5.x/third_party/ascend)3.5

- Based on Triton 3.5, aarch64
- Available for 910B, 910C

## 1. Quick start

**1.1 Use the image (910B|910C)**

Tips: You can use `apt install aria2; aria2c -c ...` instead of `wget ...` to download large files with resume support.

```shell
# cann9.1.0, python3.12

## 910B
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ascend-910b-py312-torch2.10.0-vllm0.24.0-cann9.1.0-ubuntu22.04-aarch64:202610-3.5-shmem
### 910B Plan A: docker pull (29.2GB)
docker pull ${IMAGE}
### 910B Plan B: docker load (9.9GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ascend-910b-py312-torch2.10.0-vllm0.24.0-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-shmem.tar.gz
docker load -i flagtree-ascend-910b-py312-torch2.10.0-vllm0.24.0-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-shmem.tar.gz

## 910C
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ascend-910c-py312-torch2.10.0-vllm0.24.0-cann9.1.0-ubuntu22.04-aarch64:202610-3.5-shmem
### 910C Plan A: docker pull (29GB)
docker pull ${IMAGE}
### 910C Plan B: docker load (9.9GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ascend-910c-py312-torch2.10.0-vllm0.24.0-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-shmem.tar.gz
docker load -i flagtree-ascend-910c-py312-torch2.10.0-vllm0.24.0-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-shmem.tar.gz

## Main software packages:
vllm==0.24.0+empty, vllm_ascend==0.19.1rc2.dev1157+g6443b2a38, transformers==5.13.0,
torch==2.10.0+cpu, torch_npu==2.10.0.post2, torchvision==0.25.0+cpu, torchaudio==2.10.0+cpu,
numpy==1.26.4, pandas==3.0.6, pybind11==3.0.4, distro==1.9.0, SQLAlchemy==2.0.48, scipy==1.16.0,
nanobind==2.12.0, setuptools==80.10.2, wheel==0.48.0
cann-shmem==1.6.0 --index-url=https://ascend.devcloud.huaweicloud.com/cann/pypi/simple  # For shmem
/usr/local/Ascend/cann-9.1.0-shmem  # https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/cann-9.1.0-shmem.tar.gz
    export PATH=/usr/local/Ascend/cann-9.1.0-shmem/bin:${PATH}  # For shmem
```

```shell
# cann9.1.0, python3.11

## 910B
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ascend-910b-py311-cann9.1.0-ubuntu22.04-aarch64:202610-3.5-torch2.12.0-shmem-base
### 910B Plan A: docker pull (15.2GB)
docker pull ${IMAGE}
### 910B Plan B: docker load (5.2GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ascend-910b-py311-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-torch2.12.0-shmem-base.tar.gz
docker load -i flagtree-ascend-910b-py311-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-torch2.12.0-shmem-base.tar.gz

## 910C
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ascend-910c-py311-cann9.1.0-ubuntu22.04-aarch64:202610-3.5-torch2.12.0-shmem-base
### 910C Plan A: docker pull (15.1GB)
docker pull ${IMAGE}
### 910C Plan B: docker load (5.2GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ascend-910c-py311-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-torch2.12.0-shmem-base.tar.gz
docker load -i flagtree-ascend-910c-py311-cann9.1.0-ubuntu22.04-aarch64.202610-3.5-torch2.12.0-shmem-base.tar.gz

## Main software packages:
torch==2.12.0+cpu, torch_npu==2.12.0,
numpy==1.26.4, pandas==3.0.6, pybind11==3.1.0, distro==1.9.0, SQLAlchemy==2.0.48, scipy==1.16.0,
nanobind==2.12.0, setuptools==79.0.1, wheel==0.48.0
cann-shmem==1.6.0 --index-url=https://ascend.devcloud.huaweicloud.com/cann/pypi/simple  # For shmem
/usr/local/Ascend/cann-9.1.0-shmem  # https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/cann-9.1.0-shmem.tar.gz
    export PATH=/usr/local/Ascend/cann-9.1.0-shmem/bin:${PATH}  # For shmem
```

```shell
CONTAINER=flagtree-dev-xxx
docker run -dit -u 0 --user=root \
    --network=host --ipc=host --privileged --shm-size 32g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/sbin/:/usr/local/sbin/ \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    --device=/dev/davinci0 --device=/dev/davinci1 \
    --device=/dev/davinci2 --device=/dev/davinci3 \
    --device=/dev/davinci4 --device=/dev/davinci5 \
    --device=/dev/davinci6 --device=/dev/davinci7 \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /etc/localtime:/etc/localtime:ro \
    -v /data:/data -v /home:/home \
    -w /root --name ${CONTAINER} ${IMAGE} bash
docker exec -it ${CONTAINER} /bin/bash
```

**1.2 CANN Installation**

CANN is already installed in the image.
If you want to install CANN manually, you can register an account at https://www.hiascend.com/developer/download/community/result?module=cann and download the corresponding `cann-toolkit` and `cann-ops` for your platform.

```shell
## cann-toolkit for 910B|910C
chmod +x Ascend-cann-toolkit_9.1.0_linux-aarch64.run
./Ascend-cann-toolkit_9.1.0_linux-aarch64.run --install
## cann-ops for 910B (A2)
chmod +x Ascend-cann-910b-ops_9.1.0_linux-aarch64.run
./Ascend-cann-910b-ops_9.1.0_linux-aarch64.run --install
## cann-ops for 910C (A3)
chmod +x Ascend-cann-A3-ops_9.1.0_linux-aarch64.run
./Ascend-cann-A3-ops_9.1.0_linux-aarch64.run --install
```

CANN SHMEM is already installed in the image for TLE-DSA Communication.
If you want to install CANN SHMEM manually, you can execute the following command.

```shell
python3 -m pip install -r python/requirements-ascend.txt
cd /usr/local/Ascend
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/cann-9.1.0-shmem.tar.gz
tar zxvf cann-9.1.0-shmem.tar.gz
export PATH=/usr/local/Ascend/cann-9.1.0-shmem/bin:${PATH}
```

To use FlagTree under other CANN versions, apply the following patches.

```shell
cd /usr/local/Ascend
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/cann-9.1.0-shmem-tools.tar.gz
tar zxvf cann-9.1.0-shmem-tools.tar.gz
export CANN_TOOLS_PATH=/usr/local/Ascend/cann-9.1.0-shmem-tools/tools
export PATH=${CANN_TOOLS_PATH}/bisheng_compiler/bin:${CANN_TOOLS_PATH}/bishengir/bin:${PATH}
export LD_LIBRARY_PATH=${CANN_TOOLS_PATH}/bisheng_compiler/lib:${CANN_TOOLS_PATH}/bishengir/lib:${LD_LIBRARY_PATH}
which bisheng bishengir-compile bishengir-opt
```

**1.3 Source-free Installation**

```shell
# Note: First install PyTorch, then execute the following commands
python3 -m pip uninstall -y triton  # Repeat the cmd until fully uninstalled
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
python3.12 -m pip install flagtree===0.7.2+ascend3.5 $RES
python3.11 -m pip install flagtree===0.7.2+ascend3.5 $RES
```

It is available for `cann9.1.0` & `cann9.2.1`.

## 2. Build from Source

**2.1 Manually download the FlagTree dependencies**

If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
mkdir -p ~/.flagtree/ascend; cd ~/.flagtree/ascend
# python3.12
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/llvm-7d5de303-ubuntu-aarch64-python312-compat_v0.7.0.tar.gz
tar zxvf llvm-7d5de303-ubuntu-aarch64-python312-compat_v0.7.0.tar.gz
# python3.11
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/llvm-7d5de303-ubuntu-aarch64-python311-compat_v0.6.0.tar.gz
tar zxvf llvm-7d5de303-ubuntu-aarch64-python311-compat_v0.6.0.tar.gz
```

To check out which commit of flir & FlagPrism, please refer to https://github.com/flagos-ai/FlagTree/blob/triton_v3.5.x/python/setup_tools/utils/__init__.py

```shell
cd ${YOUR_CODE_DIR}/FlagTree/third_party
git clone https://github.com/flagos-ai/flir.git
git clone https://github.com/flagos-ai/FlagPrism.git
```

To check out which commit of AscendNPU-IR, please refer to https://github.com/flagos-ai/FlagTree/blob/triton_v3.5.x/python/setup_tools/utils/ascend.py

```shell
cd ${YOUR_CODE_DIR}/FlagTree/third_party/ascend
git clone https://github.com/flagos-ai/FlagTree-AscendNPU-IR.git
```

**2.2 Manually download the Triton dependencies**

The Triton dependencies are already downloaded and installed in the image.
If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
cd ${YOUR_CODE_DIR}/FlagTree
# For Triton 3.5 (aarch64)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/build-deps-triton_3.5.x-linux-aarch64.tar.gz
sh python/scripts/unpack_triton_build_deps.sh ./build-deps-triton_3.5.x-linux-aarch64.tar.gz
```

After executing the above script, the original ~/.triton directory will be renamed, and a new ~/.triton directory will be created to store the pre-downloaded packages.
Note that the script will prompt for manual confirmation during execution.

**2.3 Build Commands**

```shell
cd ${YOUR_CODE_DIR}/FlagTree
git checkout -b triton_v3.5.x origin/triton_v3.5.x
export PATH=~/.flagtree/ascend/llvm-7d5de303-ubuntu-aarch64-python311-compat/bin/:${PATH}  # clang
export FLAGTREE_BACKEND=ascend
MAX_JOBS=32 python3 -m pip install . --no-build-isolation -v
```

## 3. Testing and validation

After installing `flagtree`, you can check it with:

```shell
python3 -m pip show flagtree
```

Before testing, you need to execute `source /usr/local/Ascend/ascend-toolkit/set_env.sh`

Refer to [Tests of ascend3.5 backend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.5.x/.github/workflows/ascend3.5-build-and-test.yml)

## 4. Run Qwen vLLM benchmark

**4.0 Use the image (910C)**

```shell
# vllm0.32.0: cann9.1.0, python3.11, ubuntu24.04
## 910C
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ascend-910c-py311-torch2.10.0-vllm0.32.0-cann9.1.0-ubuntu24.04-aarch64:202611-3.5-base
### Plan A: docker pull (27.4GB)
docker pull ${IMAGE}
### Plan B: docker load (9.7GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ascend-910c-py311-torch2.10.0-vllm0.32.0-cann9.1.0-ubuntu24.04-aarch64.202611-3.5-base.tar.gz
docker load -i flagtree-ascend-910c-py311-torch2.10.0-vllm0.32.0-cann9.1.0-ubuntu24.04-aarch64.202611-3.5-base.tar.gz

## Main software packages:
vllm==0.32.0+empty, transformers==5.17.0,
torch==2.10.0+cpu, torch_npu==2.10.0, torchvision==0.25.0+cpu, torchaudio==2.10.0+cpu,
numpy==1.26.4, pandas==3.1.1, pybind11==3.0.3, distro==1.9.0, SQLAlchemy==2.0.48, scipy==1.16.0,
nanobind==2.12.0, setuptools==80.10.2, wheel==0.48.0
cann-shmem==1.6.0 --index-url=https://ascend.devcloud.huaweicloud.com/cann/pypi/simple  # For shmem
/usr/local/Ascend/cann-9.1.0-shmem  # https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/cann-9.1.0-shmem.tar.gz
    export PATH=/usr/local/Ascend/cann-9.1.0-shmem/bin:${PATH}  # For shmem
```

```shell
# vllm0.20.2: cann9.0.0, python3.11, ubuntu22.04
## 910C
### Plan A: docker pull (19.2GB)
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ascend3.5-910c-py311-cann9.0.0-ubuntu22.04-aarch64:202608-torch2.10.0-vllm0.20.2
docker pull ${IMAGE}
### Plan B: docker load (6.6GB)
IMAGE=flagtree-ascend3.5-910c-py311-cann9.0.0-ubuntu22.04-aarch64:202608-torch2.10.0-vllm0.20.2
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ascend3.5-910c-py311-cann9.0.0-ubuntu22.04-aarch64.202608-torch2.10.0-vllm0.20.2.tar.gz
docker load -i flagtree-ascend3.5-910c-py311-cann9.0.0-ubuntu22.04-aarch64.202608-torch2.10.0-vllm0.20.2.tar.gz

## Main software packages:
vllm==0.20.2+empty, transformers==5.5.3,
torch==2.10.0+cpu, torch_npu==2.10.0, torchvision==0.25.0+cpu, torchaudio==2.10.0+cpu,
numpy==1.26.4, pandas==3.0.5, pybind11==3.0.4, distro==1.9.0, SQLAlchemy==2.0.51, scipy==1.13.1,
nanobind==2.13.0, setuptools==79.0.1, wheel==0.47.0
```

**4.1 Install FlagOS**

Install flagtree as described above.

Install flag_gems, flaggems_vllm and vllm-plugin-fl as follows.

```shell
git clone https://github.com/flagos-ai/FlagGems.git
cd FlagGems
git checkout v5.4.0  # For vllm0.32.0
git checkout qwen-vllm_for_ascend  # For vllm0.24.0
python3 -m pip install --no-build-isolation .
```

```shell
git clone https://github.com/flagos-ai/FlagGems-vllm.git
cd FlagGems-vllm
git checkout -b codex/ascend-v2-sampling-v020 origin/codex/ascend-v2-sampling-v020  # For vllm0.32.0
python3 -m pip install --no-build-isolation .
```

```shell
git clone https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL
git checkout 01e5b60  # For vllm0.32.0
git chekout 1326a33  # For vllm0.24.0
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
export BENCH_SCRIPT_DIR="${GIT_DIR}/FlagTree/.github/workflows/benchmark/ascend/ascend3.5-qwen3.6"
cd ${MODEL_DIR}
bash ${BENCH_SCRIPT_DIR}/start.sh
bash ${BENCH_SCRIPT_DIR}/test.sh
bash ${BENCH_SCRIPT_DIR}/perf.sh
bash ${BENCH_SCRIPT_DIR}/stop.sh
```

Refer to [Qwen Benchmark of ascend3.5 backend](https://github.com/flagos-ai/FlagTree/tree/triton_v3.5.x/.github/workflows/ascend3.5-qwen-benchmark.yaml)

---

# 💫 Huawei Ascend（华为昇腾）[ascend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.2.x/third_party/ascend)3.2

- Based on Triton 3.2, aarch64
- Available for 910B, 910C

## 1. Quick start

**1.1 Use the preinstalled image (910C)**

If you use this preinstalled image, you do not need to perform the later installation steps for 910C, and for 910B you only need to perform step 2.1.

```shell
# Plan A: docker pull (26.2GB)
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-ascend-910c-py311-torch2.6.0-cann8.5.0-ubuntu22.04-aarch64:202603
docker pull ${IMAGE}
# Plan B: docker load (8.8GB)
IMAGE=flagtree-ascend-910c-py311-torch2.6.0-cann8.5.0-ubuntu22.04-aarch64:202603
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-ascend-910c-py311-torch2.6.0-cann8.5.0-ubuntu22.04-aarch64.202603.tar.gz
docker load -i flagtree-ascend-910c-py311-torch2.6.0-cann8.5.0-ubuntu22.04-aarch64.202603.tar.gz
```

```shell
CONTAINER=flagtree-dev-xxx
docker run -dit -u 0 --user=root \
    --network=host --pid=host --ipc=host --privileged \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/add-ons/:/usr/local/Ascend/add-ons/ \
    -v /usr/local/sbin/:/usr/local/sbin/ \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    --device=/dev/davinci0 --device=/dev/davinci1 \
    --device=/dev/davinci2 --device=/dev/davinci3 \
    --device=/dev/davinci4 --device=/dev/davinci5 \
    --device=/dev/davinci6 --device=/dev/davinci7 \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /etc/localtime:/etc/localtime:ro \
    -v /data:/data -v /home:/home -v /tmp:/tmp \
    -w /root --name ${CONTAINER} ${IMAGE} bash
docker exec -it ${CONTAINER} /bin/bash
```

**1.2 Source-free Installation**

```shell
# Note: First install PyTorch, then execute the following commands
python3 -m pip uninstall -y triton  # Repeat the cmd until fully uninstalled
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
python3.11 -m pip install flagtree===0.6.0+ascend3.2 $RES
```

`flagtree` is already installed in the preinstalled image.

## 2. Build from Source

**2.1 Install CANN**

- A3 CANN is already installed in the 910C image. For 910B, register an account at https://www.hiascend.com/developer/download/community/result?module=cann and download the corresponding `cann-ops` for your platform.

```shell
# cann-toolkit (A2|A3)
chmod +x Ascend-cann-toolkit_8.5.0_linux-aarch64.run
./Ascend-cann-toolkit_8.5.0_linux-aarch64.run --install
# cann-ops for 910B (A2)
chmod +x Ascend-cann-910b-ops_8.5.0_linux-aarch64.run
./Ascend-cann-910b-ops_8.5.0_linux-aarch64.run --install
# cann-ops for 910C (A3)
chmod +x Ascend-cann-A3-ops_8.5.0_linux-aarch64.run
./Ascend-cann-A3-ops_8.5.0_linux-aarch64.run --install
```

**2.2 Manually download the FlagTree dependencies**

If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
mkdir -p ~/.flagtree/ascend; cd ~/.flagtree/ascend
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/llvm-a66376b0-ubuntu-aarch64-python311-compat_v0.3.0.tar.gz
tar zxvf llvm-a66376b0-ubuntu-aarch64-python311-compat_v0.3.0.tar.gz
```

```shell
cd ${YOUR_CODE_DIR}/FlagTree/third_party
git clone https://github.com/flagos-ai/flir.git
cd flir
git checkout -b triton_v3.3.x origin/triton_v3.3.x  # For flagtree triton_v3.2.x triton_v3.3.x
```

```shell
cd ${YOUR_CODE_DIR}/FlagTree/third_party/ascend
git clone https://gitcode.com/Ascend/AscendNPU-IR.git
git checkout 5a3921f8
```

**2.3 Manually download the Triton dependencies**

The Triton dependencies are already downloaded and installed in the preinstalled image.
If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
cd ${YOUR_CODE_DIR}/FlagTree
# For Triton 3.2 (aarch64)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/build-deps-triton_3.2.x-linux-aarch64.tar.gz
sh python/scripts/unpack_triton_build_deps.sh ./build-deps-triton_3.2.x-linux-aarch64.tar.gz
```

After executing the above script, the original ~/.triton directory will be renamed, and a new ~/.triton directory will be created to store the pre-downloaded packages.
Note that the script will prompt for manual confirmation during execution.

**2.4 Build Commands**

```shell
cd ${YOUR_CODE_DIR}/FlagTree/python
git checkout -b triton_v3.2.x origin/triton_v3.2.x
export FLAGTREE_BACKEND=ascend
MAX_JOBS=32 python3 -m pip install . --no-build-isolation -v
```

## 3. Testing and validation

You can check the installed `flagtree` with:

```shell
python3 -m pip show flagtree
```

Before testing, you need to execute `source /usr/local/Ascend/ascend-toolkit/set_env.sh`

Refer to [Tests of ascend3.2 backend](https://github.com/flagos-ai/FlagTree/blob/triton_v3.2.x/.github/workflows/ascend-build-and-test.yml)
