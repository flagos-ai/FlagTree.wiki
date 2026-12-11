## Installation manual

### 💫 NVIDIA [nvidia](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-nvidia)

### 💫 NVIDIA [tileir](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-tileir)

### 💫 AMD [amd](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-amd)

### 💫 ARM China（安谋科技）[aipu](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-aipu)

### 💫 EVAS Intelligence（奕行智能）[evas](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-evas)

### 💫 Enflame（燧原）[enflame](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-enflame)

### 💫 Huawei Ascend（华为昇腾）[ascend](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-ascend)

### 💫 Huixi（辉羲智能）[rpu](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-rpu)

### 💫 HYGON（海光信息）[hcu](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-hcu)

### 💫 ILUVATAR（天数智芯）[iluvatar](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-iluvatar)

### 💫 MetaX（沐曦股份）[metax](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-metax)

### 💫 Moore Threads（摩尔线程）[mthreads](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-mthreads)

### 💫 SpacemiT（进迭时空）[spacemit](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-spacemit)

### 💫 Sunrise（曦望芯科）[sunrise](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-sunrise)

### 💫 T-Head（平头哥）[ppu](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-ppu)

### 💫 Tsingmicro（清微智能）[tsingmicro](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-tsingmicro)

### 💫 KLX [xpu](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-xpu)

### 💫 ARM64 [cpu](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-cpu)

---

## Source-free Installation

The best practice to avoid environment compatibility issues is to use the image mentioned in the backend documents above.

```shell
# Note: First install PyTorch, then execute the following commands
python3 -m pip uninstall -y triton  # Repeat the cmd until fully uninstalled
RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple"
```

|Backend   |Install command<br>(The version corresponds to the git tag)|Triton<br>ver.|libc.so &<br>libstdc++.so|
|:---------|:---------|:---------|:---------|
|nvidia    |python3.12 -m pip install flagtree===0.7.0 $RES                 |3.6|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|tileir    |python3.12 -m pip install flagtree===0.7.0+tileir3.6 $RES       |3.6|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|amd       |python3.12 -m pip install flagtree===0.7.1+amd3.6 $RES          |3.6|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|aipu      |python3.10 -m pip install flagtree===0.5.0+aipu3.3 $RES         |3.3|GLIBC_2.35<br>GLIBCXX_3.4.30<br>CXXABI_1.3.13|
|ascend    |python3.12 -m pip install flagtree===0.7.2+ascend3.5 $RES       |3.5|GLIBC_2.35<br>GLIBCXX_3.4.30<br>CXXABI_1.3.13|
|ascend    |python3.11 -m pip install flagtree===0.7.2+ascend3.5 $RES       |3.5|GLIBC_2.35<br>GLIBCXX_3.4.30<br>CXXABI_1.3.13|
|enflame   |python3.12 -m pip install flagtree===0.7.1+enflame3.6 $RES      |3.6|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|hcu       |python3.10 -m pip install flagtree===0.7.1a1+hcu3.6 $RES        |3.6|GLIBC_2.35<br>GLIBCXX_3.4.30<br>CXXABI_1.3.13|
|iluvatar  |python3.12 -m pip install flagtree===0.7.1a2+iluvatar3.6 $RES   |3.6|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|metax     |python3.12 -m pip install flagtree===0.7.0+metax3.6 $RES        |3.6|GLIBC_2.35<br>GLIBCXX_3.4.30<br>CXXABI_1.3.13|
|mthreads  |python3.10 -m pip install flagtree===0.7.1a2+mthreads3.6 $RES   |3.6|GLIBC_2.35<br>GLIBCXX_3.4.30<br>CXXABI_1.3.13|
|ppu       |python3.12 -m pip install flagtree===0.7.1+ppu3.6 $RES          |3.6|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|sunrise   |python3.10 -m pip install flagtree===0.7.0+sunrise3.6 $RES      |3.6|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|tsingmicro|python3.12 -m pip install flagtree===0.8.1a1+tsingmicro3.7 $RES |3.7|GLIBC_2.39<br>GLIBCXX_3.4.33<br>CXXABI_1.3.15|
|tsingmicro|python3.10 -m pip install flagtree===0.7.1+tsingmicro3.6 $RES   |3.6|GLIBC_2.30<br>GLIBCXX_3.4.28<br>CXXABI_1.3.12|
|xpu       |python3.10 -m pip install flagtree===0.7.2+xpu3.6 $RES          |3.6|GLIBC_2.35<br>GLIBCXX_3.4.30<br>CXXABI_1.3.13|

Historical versions of flagtree can be found at https://resource.flagos.net/#browse/search/pypi/=repository_name%3Dflagos-pypi-hosted%20AND%20name.raw%3Dflagtree
