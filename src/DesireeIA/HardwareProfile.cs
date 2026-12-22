// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

namespace DesireeIA;

public readonly record struct HardwareProfile(
    int CpuThreads,
    bool Avx,
    bool Avx2,
    bool Avx512,
    bool Neon,
    int CudaDeviceCount,
    ulong RamTotalMb,
    ulong RamFreeMb,
    int IntelGpuCount,
    int AxeleraDeviceCount,
    bool Metal,
    bool Vulkan,
    // The GPUs the engine can use, with total and FREE video memory at the moment of the probe. Null when not probed
    // (a profile built by hand): the planner then has no video-memory figure and keeps to the RAM budget.
    IReadOnlyList<GpuInfo>? Gpus = null);