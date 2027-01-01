cmake_minimum_required(VERSION 3.20)
project(DesireeIALocaleEngine C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(DESIREEIA_BUILD_TESTS "Build native self tests" OFF)

# Backend CUDA: OFF di default per non richiedere il CUDA Toolkit sulle
# macchine CPU-only (vedi docs/CUDAPiano.md). Quando ON, richiede
# CUDAToolkit installato e visibile a CMake (CUDAToolkit_ROOT o rilevamento
# automatico) — non ancora verificato su questa macchina di sviluppo
# (nvcc non trovato al momento in cui questo blocco e' stato scritto,
# 2026-09-14): il flag esiste e la build CPU-only resta invariata a OFF,
# ma la compilazione/misura del kernel CUDA resta da fare su una macchina
# col toolkit disponibile.
option(DESIREEIA_ENABLE_CUDA "Build the CUDA backend" OFF)
# GPU generations the DISTRIBUTED library carries kernels for. It used to be
# "native", i.e. only the GPU of the machine that ran the build: the packaged
# DLL then worked on that one card and failed with "no kernel image is
# available" on every other NVIDIA generation. The list covers what CUDA 13
# supports - Turing (75), Ampere (80, which every Ampere GPU runs, 86 included), Ada (89), Hopper (90) - and the
# plain "90" also embeds PTX, which newer GPUs compile at load time.
# -DDESIREEIA_CUDA_ARCH=native keeps the fast single-GPU build for local work.
set(DESIREEIA_CUDA_ARCH "75-real;80-real;89-real;90" CACHE STRING
    "CUDA architectures to build (release: every supported generation; dev: native)")
if(DESIREEIA_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_ARCHITECTURES ${DESIREEIA_CUDA_ARCH})
endif()

# AMD GPUs (ROCm): the same GPU sources, compiled as HIP through cuda_compat.h.
# Excludes CUDA: one library carries one GPU runtime.
option(DESIREEIA_ENABLE_HIP "Build the ROCm/HIP backend" OFF)
# RDNA2 and newer only: the kernels need a 32-lane warp.
# The generic targets run on every GPU of their family: gfx1030-1036, gfx1100-1103 with gfx1150-1153, gfx1200-1201.
set(DESIREEIA_HIP_ARCH "gfx10-3-generic;gfx11-generic;gfx12-generic"
    CACHE STRING "AMD GPU targets to build (one exact chip also works, e.g. gfx1152)")
if(DESIREEIA_ENABLE_HIP)
    if(DESIREEIA_ENABLE_CUDA)
        message(FATAL_ERROR "DESIREEIA_ENABLE_HIP and DESIREEIA_ENABLE_CUDA exclude each other")
    endif()
    set(CMAKE_HIP_ARCHITECTURES ${DESIREEIA_HIP_ARCH})
    enable_language(HIP)
    find_package(hip REQUIRED)
endif()

add_library(DesireeIALocaleEngine SHARED
    src/abi.cpp
    src/core/probe.cpp
    src/core/gpu_split.cpp
    src/core/plan.cpp
    src/core/mem_lock.cpp
    src/core/file_map.cpp
    src/core/matmul.cpp
    src/core/i8gemm_base.cpp
    src/core/i8gemm_vnni.cpp
    src/core/i8gemm_vnni512.cpp
    src/core/attn_cpu.cpp
    src/core/thread_pool.cpp
    src/core/quant.cpp
    src/core/ctx.cpp
    src/core/sampler.cpp
    src/core/tool_grammar.cpp
    src/core/json_grammar.cpp
    src/core/chat_template.cpp
    src/core/jinja.cpp
    src/core/arch_tags.cpp
    src/models/dense_forward.cpp
    src/models/moe_route.cpp
    src/models/prerouter.cpp
    src/models/ssm_forward.cpp
    src/models/hybrid_forward.cpp
    src/models/expert_tier.cpp
    src/models/dense_experts.cpp
    src/models/dsv4_forward.cpp
    src/models/gemma4_forward.cpp
    src/models/bert_forward.cpp
    src/models/decision_ops.cpp
    src/models/modernbert_forward.cpp
    src/models/decision_model.cpp
    src/tokenizer/spm_tokenizer.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/hf_bpe_tokenizer.cpp
    src/tokenizer/tokenizer.cpp
    src/gguf/gguf_reader.cpp
    src/quant/quant.cpp
    src/quant/convert.cpp
    src/safetensors/st_reader.cpp
    src/kv/kv_cache.cpp
    src/kv/kv_quant.cpp
    src/expert/expert_store.cpp
    src/ssd_tier/ssd_tier.cpp
    src/ssd_tier/mirror_manager.cpp
    src/ssd_tier/tiered_expert_store.cpp
    src/ssd_tier/hybrid_tier.cpp
    src/vision/vision_image.cpp
    src/vision/vision_clip.cpp
    src/vision/vision_gguf.cpp
    src/memory/context_memory.cpp
)

# Brotli compresses the context-memory blocks (src/memory). Built static
# from source and linked privately, so the shipped DLL carries no extra
# runtime dependency.
include(FetchContent)
set(BROTLI_DISABLE_TESTS ON CACHE BOOL "" FORCE)
set(BROTLI_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(brotli
    GIT_REPOSITORY https://github.com/google/brotli.git
    GIT_TAG v1.1.0
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(brotli)
target_link_libraries(DesireeIALocaleEngine PRIVATE brotlienc brotlidec brotlicommon)

if(DESIREEIA_ENABLE_CUDA)
    target_sources(DesireeIALocaleEngine PRIVATE src/cuda/backend_cuda.cu src/cuda/encoder_cuda.cu)
    # The two .cu files share no device code: compiled whole, the library does not carry a second, linkable copy of every kernel.
    set_target_properties(DesireeIALocaleEngine PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    # Linux carries the CUDA runtime inside the library: nothing to install or to
    # ship beside it, and it still loads on a machine without an NVIDIA driver.
    if(WIN32)
        target_link_libraries(DesireeIALocaleEngine PRIVATE CUDA::cudart)
    else()
        set_target_properties(DesireeIALocaleEngine PROPERTIES CUDA_RUNTIME_LIBRARY Static)
        target_link_libraries(DesireeIALocaleEngine PRIVATE CUDA::cudart_static)
    endif()
    target_compile_definitions(DesireeIALocaleEngine PRIVATE DESIREEIA_CUDA_ENABLED)
    # The kernels of all those GPU generations packed as small as nvcc can: about a tenth of the size, unpacked by the driver at load.
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        target_compile_options(DesireeIALocaleEngine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-compress-mode=size>)
    endif()
endif()

if(DESIREEIA_ENABLE_HIP)
    target_sources(DesireeIALocaleEngine PRIVATE src/cuda/backend_cuda.cu src/cuda/encoder_cuda.cu)
    set_source_files_properties(src/cuda/backend_cuda.cu src/cuda/encoder_cuda.cu PROPERTIES LANGUAGE HIP)
    # DESIREEIA_CUDA_ENABLED means "has the GPU backend" for the host code.
    target_compile_definitions(DesireeIALocaleEngine PRIVATE DESIREEIA_CUDA_ENABLED DESIREEIA_HIP)
    target_link_libraries(DesireeIALocaleEngine PRIVATE hip::host)
    # hipError_t is "nodiscard"; the clean-up calls ignore it on purpose, as with CUDA.
    target_compile_options(DesireeIALocaleEngine PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-value -Wno-unused-result -ferror-limit=0>)
    # The kernels of every family packed small; the ROCm runtime unpacks them at load.
    target_compile_options(DesireeIALocaleEngine PRIVATE $<$<COMPILE_LANGUAGE:HIP>:--offload-compress>)
endif()

target_include_directories(DesireeIALocaleEngine PUBLIC include)
target_include_directories(DesireeIALocaleEngine PRIVATE src)
target_compile_definitions(DesireeIALocaleEngine PRIVATE DESIREEIA_BUILD)

if(MSVC)
    # Con CUDA abilitato, questo target compila anche file .cu con nvcc: le
    # flag MSVC-style (/O2 /arch:AVX2) non sono flag nvcc valide e, non
    # prefissate da -Xcompiler, vengono scambiate per ulteriori file di
    # input ("a single input file is required"). $<COMPILE_LANGUAGE:CXX>
    # le limita ai soli sorgenti C++, lasciando nvcc libero di applicare le
    # proprie flag di ottimizzazione (gia' specificate a parte, vedi sopra).
    target_compile_options(DesireeIALocaleEngine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /arch:AVX2>)
    # Equivalente MSVC di -Wl,--export-all-symbols (ramo MinGW sotto): senza
    # questo, MSVC non esporta nulla da una DLL a meno di __declspec(dllexport)
    # esplicito ovunque, e desireeia_selftest (che chiama direttamente classi
    # interne come ExpertStore/SsdTier, non solo l'ABI C pubblica) fallisce a
    # linkare con LNK2019 su ogni simbolo interno usato dai test.
    set_target_properties(DesireeIALocaleEngine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
else()
    # Explicit instruction set, never -march=native: a shipped binary runs on
    # the users' CPUs, not on the build machine's (native on a newer build
    # host = "illegal instruction" crash elsewhere). Same x86 baseline as the
    # Windows build (/arch:AVX2); every Apple Silicon has dotprod (the int8
    # kernels use it); other ARM stays on the armv8 baseline, where the
    # kernels fall back to widening multiplies.
    set(DESIREEIA_CPU_FLAGS "" CACHE STRING "CPU code-generation flags (empty = portable default for the target)")
    if(DESIREEIA_CPU_FLAGS)
        separate_arguments(_desireeia_cpu_flags NATIVE_COMMAND "${DESIREEIA_CPU_FLAGS}")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        set(_desireeia_cpu_flags -mavx2 -mfma -mf16c)
    elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
        set(_desireeia_cpu_flags -mcpu=apple-m1)
    else()
        set(_desireeia_cpu_flags "")
    endif()
    target_compile_options(DesireeIALocaleEngine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 ${_desireeia_cpu_flags}>)
    set_target_properties(DesireeIALocaleEngine PROPERTIES OUTPUT_NAME "DesireeIALocaleEngine" PREFIX "")

    if(MINGW)
        # --export-all-symbols is a MinGW-flavored binutils flag (it mimics
        # a Windows DLL's default of exporting nothing without it). Plain
        # GNU ld on Linux/macOS does not recognize it at all — passing it
        # there is a hard link error, not a no-op, which this branch used
        # to do unconditionally for every non-MSVC toolchain including a
        # native Linux gcc build. ELF shared objects already export every
        # non-static symbol by default, which is the same effect this flag
        # achieves on Windows, so Linux/macOS need nothing extra here.
        target_link_options(DesireeIALocaleEngine PRIVATE -Wl,--export-all-symbols)
        get_filename_component(MINGW_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
        add_custom_command(TARGET DesireeIALocaleEngine POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MINGW_BIN_DIR}/libstdc++-6.dll"
                "${MINGW_BIN_DIR}/libgcc_s_seh-1.dll"
                "${MINGW_BIN_DIR}/libwinpthread-1.dll"
                $<TARGET_FILE_DIR:DesireeIALocaleEngine>)
    endif()
endif()

if(DESIREEIA_BUILD_TESTS)
    enable_testing()
    add_executable(desireeia_selftest tests/selftest.cpp)
    target_include_directories(desireeia_selftest PRIVATE src)
    target_link_libraries(desireeia_selftest PRIVATE DesireeIALocaleEngine)
    if(DESIREEIA_ENABLE_CUDA OR DESIREEIA_ENABLE_HIP)
        target_compile_definitions(desireeia_selftest PRIVATE DESIREEIA_CUDA_ENABLED)
    endif()
    add_test(NAME desireeia_selftest COMMAND desireeia_selftest)

    # Every weight format on every multiply path, against the exact product.
    add_executable(desireeia_quant_test tests/quant_test.cpp)
    target_include_directories(desireeia_quant_test PRIVATE src)
    target_link_libraries(desireeia_quant_test PRIVATE DesireeIALocaleEngine)
    if(DESIREEIA_ENABLE_CUDA OR DESIREEIA_ENABLE_HIP)
        target_compile_definitions(desireeia_quant_test PRIVATE DESIREEIA_CUDA_ENABLED)
    endif()
    add_test(NAME desireeia_quant_test COMMAND desireeia_quant_test)

    # Agentic layer without a model: tool-call constraint, Jinja chat
    # templates (vs jinja2 fixtures), context memory.
    add_executable(desireeia_agentic_test tests/agentic_test.cpp)
    target_include_directories(desireeia_agentic_test PRIVATE src)
    target_link_libraries(desireeia_agentic_test PRIVATE DesireeIALocaleEngine)
    target_compile_definitions(desireeia_agentic_test PRIVATE
        DESIREEIA_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    add_test(NAME desireeia_agentic_test COMMAND desireeia_agentic_test)

    # Sessione di conversazione (riuso del prefisso della KV cache) su un modello reale:
    #   desireeia_session_test <modello.gguf>   (senza argomento viene saltato).
    add_executable(desireeia_session_test tests/session_test.cpp)
    target_link_libraries(desireeia_session_test PRIVATE DesireeIALocaleEngine)

    # Velocita' di decode e sonde dei token su un modello reale:
    #   desireeia_probe_test <modello.gguf> [speed|stats|topk|attn|check] [token] [giri]
    add_executable(desireeia_probe_test tests/probe_test.cpp)
    target_link_libraries(desireeia_probe_test PRIVATE DesireeIALocaleEngine)
    target_compile_definitions(desireeia_probe_test PRIVATE PROBE_HAS_TOPK PROBE_HAS_ATTN PROBE_HAS_PREFIX)
    # The same source without the new probes: only uses ABI 4 symbols, so it also runs against an older engine (A/B of speed).
    add_executable(desireeia_speed_test tests/probe_test.cpp)
    target_link_libraries(desireeia_speed_test PRIVATE DesireeIALocaleEngine)

    # Microbenchmark dei soli kernel: serve a confrontare due varianti in
    # secondi invece che minuti, perche' le misure end-to-end su portatile
    # derivano del 30% per throttling termico (vedi bench/kernel_bench.cpp).
    add_executable(desireeia_kernel_bench ${CMAKE_CURRENT_SOURCE_DIR}/../../bench/kernel_bench.cpp)
    target_include_directories(desireeia_kernel_bench PRIVATE src)
    target_link_libraries(desireeia_kernel_bench PRIVATE DesireeIALocaleEngine)
    if(DESIREEIA_ENABLE_CUDA)
        target_compile_definitions(desireeia_kernel_bench PRIVATE DESIREEIA_CUDA_ENABLED)
    endif()
endif()
