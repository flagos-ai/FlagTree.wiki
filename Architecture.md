# Architecture

This document describes FlagTree's architecture, how it extends Triton, and the code organization.

## Brief overview of Triton

FlagTree follows Triton's existing compilation architecture and extends it without modifying the core Triton codebase. Triton's compilation system consists of three main modules that work together to transform Python kernel code into executable GPU code. These modules handle different aspects of the compilation process: understanding your code (AST Processing), compiling it for the target hardware (Backend Compilation), and managing when and how it runs (Runtime System).

- **AST Processing** (`python/triton/compiler/`, `python/triton/language/`): Converts Python kernel code to Triton IR (TTIR) in MLIR format. This module consists of:
  - **Language Definition** (`python/triton/language/`): Defines Triton's language constructs including core types (`core.py`), standard operations (`standard.py`), math functions (`math.py`), and semantic rules (`semantic.py`). These provide the building blocks that kernels use.
  - **Code Generation** (`python/triton/compiler/code_generator.py`): Transforms Python AST into TTIR operations by recognizing Triton language constructs (defined in `language/`) and generating the initial intermediate representation.
  - **Compiler Coordination** (`python/triton/compiler/compiler.py`): Orchestrates the compilation process, managing AST sources, IR sources, and coordinating with backends.

- **Backend Compilation** (`third_party/[backend]/backend/compiler.py`): Each backend defines its compilation pipeline through the `add_stages()` method, which specifies how to transform TTIR into executable code. The typical flow includes: TTIR → TTGPU IR/ Linalg IR → LLVM IR → target assembly → binary. Each backend implements these stages with hardware-specific optimizations and code generation.

- **Runtime System** (`python/triton/runtime/`): Handles JIT compilation, kernel caching, and kernel launch. The runtime compiles kernels on-demand when first called, caches compiled results to avoid recompilation, and manages kernel execution on the GPU through backend drivers.

## FlagTree Architecture

FlagTree mainly extends Triton in backend support and compiler optimizations. 

**Backend Extensions**: FlagTree follows a plugin-based architecture where each backend is self-contained in `third_party/[backend_name]/`. Each backend implements the `BaseBackend` interface, defines its compilation pipeline through `add_stages()`, and provides backend-specific optimizations and code generation. This design allows adding new backends without modifying core Triton code.

**Language & Compiler Optimization Extensions**: For existing Triton code, FlagTree uses incremental extensions for full compatibility with native Triton. Key modifications include:
- Adding `flagtree_hints` parameter to `load()` in `core.py` and `semantic.py`
- Parsing `#@hint:` comments in `jit.py` and extracting hints in `code_generator.py`
- Dispatching to TLE modules via `module_map` mechanism in `code_generator.py`
- Integrating TLE and HINTS passes in backend compilation pipelines

FlagTree maximizes separation between TLE language extensions (`python/triton/experimental/tle/`) and TLE MLIR dialect (`third_party/tle/`). TLE language constructs are defined in Python and integrated through the AST processing pipeline, while TLE dialect operations are implemented in C++/MLIR and integrated through the compilation pipeline. This separation allows language features and IR transformations to evolve independently, improving maintainability and enabling different backends to adopt TLE features at different stages of the compilation pipeline.

The following code structure shows how FlagTree organizes its extensions:

```
flagtree/
├── python/
│   ├── triton/                # Triton core (existing)
│   │   ├── compiler/              
│   │   │   ├── code_generator.py  # [EXTENDED] TLE module dispatch, HINTS extraction
│   │   │   └── compiler.py       
│   │   ├── language/              
│   │   │   ├── core.py            # [EXTENDED] HINTS
│   │   │   └── semantic.py        # [EXTENDED] HINTS
│   │   ├── runtime/               
│   │   │   └── jit.py             # [EXTENDED] HINTS
│   │   └── experimental/          # Language extensions
│   │       └── tle/               # TLE (Triton Language Extensions)
│   │           ├── language/      # TLE language definition (extends AST Processing)
│   │           │   ├── core.py    # TLE-Lite: Core TLE language features (e.g., tle.load)
│   │           │   ├── [gpu/npu]/ # TLE-Struct: GPU-specific and NPU-specific constructs
│   │           │   │   ├── core.py    
│   │           │   │   ├── semantic.py 
│   │           │   │   └── types.py   
│   │           │   └── raw/       # TLE-Raw: Raw MLIR programming interface
│   │           │       ├── core.py    
│   │           │       └── semantic.py
│   │           └── raw/           # TLE-Raw implementation (extends AST Processing)
│   │               ├── mlir/      # MLIR code generation for TLE-Raw
│   │               │   ├── codegen.py  
│   │               │   └── runtime.py 
│   │               └── runtime.py # Runtime support for TLE-Raw
│   ├── tutorials/             # Tutorials and examples (not in code path)
│   │   └── tle/                # TLE examples
│   │       ├── 01-sparse-mla.py
│   │       └── raw/            # TLE-Raw examples
│   └── test/                   # Test code (not in code path)
│       └── tle/                # TLE tests
│           ├── integration/    # Integration tests
│           │   ├── test_tle_gemm.py
│           │   ├── test_tle_local_store.py
│           │   ├── test_tle_pipeline_e2e.py
│           │   └── test_tle_tma_copy.py
│           ├── unit/           # Unit tests
│           │   └── test_tle.py
│           └── run_tests.py
│
└── third_party/              
    ├── [backend_name]/       # Backend-specific extensions
    │   ├── backend/           
    │   │   └── compiler.py    # [EXTENDED] TLE and HINTS pass dispatch
    │   ├── include/           # TTIR dialect definitions (may extend tt.load with attributes)
    │   └── lib/                            
    ├── tle/                  # TLE MLIR extensions
    │   └── dialect/           # TLE dialect implementation
    │       ├── include/IR/    
    │       ├── lib/IR/       
    │       ├── lib/Conversion/  
    │       └── lib/Transforms/
    └── flir/                 # FLIR: FlagTree-maintained common Linalg, including HINTS pass
```

**Note**: The code structure above shows only the key files and directories relevant to FlagTree's extensions. Many other files and subdirectories in the codebase are omitted for clarity.

## Backend Extensions

Please follow the [step-by-step tutorial](https://github.com/flagos-ai/docs/blob/main/course/tutorial/FlagTree/FlagTree%E5%A6%82%E4%BD%95%E6%8E%A5%E5%85%A5%E4%B8%80%E7%A7%8DAI%E8%8A%AF%E7%89%87%E5%90%8E%E7%AB%AF.pdf) for detailed instructions on adding a new backend.

## Language & Compiler Optimization Extensions

### TLE (Triton Language Extensions)
TBD

### HINTS

HINTS extends TTIR operations with attributes to enable hardware-aware optimizations. The implementation involves AST processing, TTIR attribute encoding, and backend pass distribution.

**AST Processing**: HINTS are processed in two stages:
- **Parsing** (`python/triton/runtime/jit.py`): The `parse()` method uses Python's `tokenize` module to scan source code for `#@hint:` comments, extracts hint names, and maps them to line numbers. These hints are stored in a `line_flagtree_hints` dictionary and attached to the AST function definition node.
- **Create Op** (`python/triton/compiler/code_generator.py`, `python/triton/language/core.py`, `python/triton/language/semantic.py`): During code generation, when encountering `tl.load` calls, the code generator retrieves hints from the line number mapping and passes them as the `flagtree_hints` parameter to `load()`. The semantic layer then forwards this parameter to the builder's `create_load()` method, which encodes hints as TTIR operation attributes.

**TTIR Attribute Extension**: HINTS are encoded as attributes on TTIR operations (e.g., `tt.load` operations carry hint attributes), enabling mid-end and backend passes to access and process them.

**Backend Pass Distribution**: HINTS processing passes are dispatched in backend compilers (e.g., `third_party/[backend_name]/backend/compiler.py`). Each backend registers appropriate passes based on the hints it supports (e.g., `add_process_shared_memory_hint()` for NVIDIA backend).

**Pass Implementation Locations**: HINTS processing passes are implemented in:
- **Backend-specific folders**: Each backend may implement hint-specific passes in its own directory (e.g., `third_party/nvidia/`)
- **Linalg/FLIR folders**: Common Linalg passes that process hints during structured-to-memref conversions
- **TLE folders**: TLE-related passes that may interact with hints during transformations

More information please following HINTS wiki.

### EDSL
TBD