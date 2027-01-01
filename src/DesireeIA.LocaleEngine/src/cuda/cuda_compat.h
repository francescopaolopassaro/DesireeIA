// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

// The GPU sources are written for CUDA. With DESIREEIA_HIP they build for AMD
// GPUs: this header renames the runtime API and supplies what HIP lacks.
#pragma once

#ifndef DESIREEIA_HIP

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#else

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeHost hipFreeHost
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncSetAttribute desireeia_func_set_attribute
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphAddChildGraphNode hipGraphAddChildGraphNode
#define cudaGraphCreate hipGraphCreate
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphNode_t hipGraphNode_t
#define cudaGraph_t hipGraph_t
#define cudaStreamQuery hipStreamQuery
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaHostAlloc hipHostAlloc
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaMalloc hipMalloc
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaSetDevice hipSetDevice
#define cudaSetDeviceFlags hipSetDeviceFlags
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

// HIP takes the kernel as an untyped address.
template <class... Args>
inline hipError_t desireeia_func_set_attribute(void (*kernel)(Args...), hipFuncAttribute what, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), what, value);
}

// CUDA 12 form: (exec, graph, flags). HIP has the longer, older signature.
template <class Exec, class Graph>
inline hipError_t desireeia_graph_instantiate(Exec* exec, Graph graph, unsigned long long = 0) {
    return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
}
template <class Exec, class Graph, class A, class B, class C>
inline hipError_t desireeia_graph_instantiate(Exec* exec, Graph graph, A a, B b, C c) {
    return hipGraphInstantiate(exec, graph, a, b, c);
}
#define cudaGraphInstantiate desireeia_graph_instantiate

#if defined(__HIPCC__) || defined(__HIP__)
// Groups of 32 threads, named by a 64-bit mask on AMD.
#define __shfl_sync(mask, ...) (__shfl_sync)((uint64_t) (mask), __VA_ARGS__)
#define __shfl_xor_sync(mask, ...) (__shfl_xor_sync)((uint64_t) (mask), __VA_ARGS__)
#define __shfl_down_sync(mask, ...) (__shfl_down_sync)((uint64_t) (mask), __VA_ARGS__)
#include "wmma_portable.h"
namespace wmma = desireeia_wmma;
namespace nvcuda {}                                 // the sources open it to reach wmma

// Four signed bytes minus four signed bytes. The bytes of `a` are below 128 and nothing overflows, so nothing saturates.
__device__ inline uint32_t __vsubss4(uint32_t a, uint32_t b) { return ((a | 0x80808080u) - b) ^ 0x80808080u; }
#endif

#endif
