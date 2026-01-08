# Introduction
Triton is an operator programming language in the form of a Python DSL. Based on the Block programming concept, it shields hardware details such as storage hierarchy, layout, pipelining, and synchronization, and achieves high-performance operators through compiler optimization. These advantages of Triton have attracted a large number of developers, forming a large community and ecosystem.

However, in recent years, the further development of Triton has encountered some difficulties. On the one hand, the adaptation progress on DSA and new GPU architectures has been relatively slow. On the other hand, compared with some emerging languages such as TileLang, Triton lacks abstractions in fine-grained control of storage hierarchy and parallel granularity, showing some performance disadvantages. 
In response to the development challenges of Triton, we have proposed TLE (Triton Language Extensions), which extends Triton at three levels to meet the urgent needs of users at different levels for operator programming languages. 

# Architecture Design
## Architecture Overview
TLE is located in the middle layer of the AI ecosystem, with the upper layer connecting to AI frameworks through graph compilers and operator libraries, and the lower layer interfacing with various hardware Runtimes.

<img alt="TLE Architecture" src="https://github.com/user-attachments/assets/db67c06d-ed56-45db-8f38-f471c0d9ba70" />

**TLE-Lite** is a lightweight extension of Triton, with all features compatible with various hardware backends , requiring only minor modifications to the original Triton kernels to achieve significant performance improvements. It is mainly targeted at algorithm engineers and scenarios of rapid performance optimization. 

**TLE-Struct** abstracts by clustering according to the hardware architecture, classifies (e.g., GPGPU, DSA) to provide extensions , meeting the needs of further Performance optimization. Developers need to have a certain understanding of the characteristics and optimization techniques of the target hardware.

**TLE-Raw** provides the most direct control over hardware and can use the native programming language of hardware manufacturers to achieve the ultimate performance. It requires developers to have in-depth knowledge of the target hardware and is mainly targeted at performance optimization experts.

Among them, TLE-Lite and TLE-Struct will ultimately be lowered to LLVM IR via FLIR, while TLE-Raw will be lowered to LLVM IR through the compilation pipeline corresponding to the language (such as the vendor's proprietary compiler). Finally, they will be linked together to jointly generate a complete kernel for the runtime to load and execute.

## TLE-Lite
**Design Philosophy:** Write once, run anywhere.

**Core Concept:** By introducing high-level semantic hints rather than mandatory constraints, it guides the compiler to perform heuristic optimization. It emphasizes backward compatibility , allowing developers to achieve cross-platform performance improvement with minimal code intrusion without disrupting the original Triton programming paradigm.

### Memory Management
#### tle.load
An extension of tl.load that supports asynchronous hints
```python
x = tle.load(..., is_async=True)
```

### Tensor Slicing
#### tle.extract_slice
```python
# x is [4,4]
y = x[0:2,:]
z = x.extract_slice([0, 0], [2, 2], [1, 1])
```
