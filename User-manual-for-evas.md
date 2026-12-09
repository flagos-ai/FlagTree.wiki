# 💫 EVAS Intelligence（奕行智能）[evas](https://github.com/flagos-ai/FlagTree/tree/main/third_party/evas/)3.6

- Based on Triton 3.6, x64
- Available for E100

## 1. Quick start

**1.1 Use the image (E100)**

Tips: You can use `apt install aria2; aria2c -c ...` instead of `wget ...` to download large files with resume support.

```shell
IMAGE=harbor.baai.ac.cn/flagtree/flagtree-evas-py310-torch2.14.1-runtime0.3.4-ubuntu22.04:202612-3.6-base
## Plan A: docker pull (17.4GB)
docker pull ${IMAGE}
## Plan B: docker load (7.3GB)
wget https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/flagtree-evas-py310-torch2.14.1-runtime0.3.4-ubuntu22.04.202612-3.6-base.tar.gz
docker load -i flagtree-evas-py310-torch2.14.1-runtime0.3.4-ubuntu22.04.202612-3.6-base.tar.gz
```

```shell
# host
ev-smi  # DRIVER_Version:2.0.4

CONTAINER=flagtree-dev-xxx
docker run -dit \
    --privileged --shm-size 32gb \
    -v /etc/localtime:/etc/localtime:ro \
    -v /home:/home -v /data:/data \
    -w /root --name ${CONTAINER} ${IMAGE} bash
docker exec -it ${CONTAINER} /bin/bash

# container
ev-smi  # Runtime_Version:0.3.4
export EV_SET_DEVICES=0  # Select chip
export EVAS_SDK_ROOT=/opt/epoch-evas_e200_sdk_ubuntu2204_x86_0.2.6.65_sp8_release
```

Image info:

```shell
## Main software packages:
torch==2.14.1, torch_c_dlpack_ext==0.1.4+lpu, torch_lpu==2.11.0+tag.cxx11.abi, torch_xla==2.7.0+gitea6692f,
numpy==2.2.6, pandas==2.3.3, pybind11==3.1.0, pybind11-stubgen==3.0.0,
distro==1.9.0, SQLAlchemy==2.0.48, scipy==1.15.3,
nanobind==3.1.0, setuptools==84.2.1, wheel==0.37.1
```

**1.2 Source-free Installation**

TODO

## 2. Build from Source

**2.1 Manually download the LLVM**

If your network connection is available, you do not need to download the dependencies which will be fetched automatically during the build.

```shell
mkdir -p ~/.flagtree/evas; cd ~/.flagtree/evas
wget https://oaitriton.blob.core.windows.net/public/llvm-builds/llvm-f6ded0be-ubuntu-x64.tar.gz
tar zxvf llvm-f6ded0be-ubuntu-x64.tar.gz
export LLVM_SYSPATH=~/.flagtree/evas/llvm-f6ded0be-ubuntu-x64
export LLVM_INCLUDE_DIRS=$LLVM_SYSPATH/include
export LLVM_LIBRARY_DIR=$LLVM_SYSPATH/lib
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
export FLAGTREE_BACKEND=evas
export TRITON_BUILD_PROTON=OFF
export MAX_JOBS=32
bash third_party/evas/scripts/build_flagtree_evas.sh
```

## 3. Testing and validation

After installing `flagtree`, you can check it with:

```shell
python3 -m pip show flagtree
```

Refer to [Tests of evas3.6 backend](https://github.com/flagos-ai/FlagTree/tree/main/.github/workflows/evas3.6-build-and-test.yml)
