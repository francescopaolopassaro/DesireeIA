// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

using System.Reflection;
using Xunit;

namespace DesireeIA.Tests;

/// <summary>The ROCm engine is chosen only with the hardware for it.</summary>
public sealed class AmdChoiceTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("desireeia-amd").FullName;

    private bool Present() => (bool)typeof(LocalModel).Assembly.GetType("DesireeIA.Native.AmdGpu", true)!
        .GetMethod("Present", BindingFlags.Static | BindingFlags.NonPublic, [typeof(string)])!.Invoke(null, [_root])!;

    private void Node(int version)
    {
        var node = Directory.CreateDirectory(Path.Combine(_root, "sys/class/kfd/kfd/topology/nodes/1")).FullName;
        File.WriteAllText(Path.Combine(node, "properties"), $"simd_count 8\ngfx_target_version {version}\n");
    }

    [Theory]
    [InlineData(0, false)]
    [InlineData(90012, false)]
    [InlineData(100302, true)]
    [InlineData(110502, true)]
    [InlineData(120001, true)]
    public void OnlySupportedGpus(int version, bool wanted)
    {
        Node(version);
        Assert.Equal(wanted, Present());
    }

    [Fact]
    public void NoGpuAndNvidiaFirst()
    {
        Assert.False(Present());
        Node(110502);
        Assert.True(Present());
        Directory.CreateDirectory(Path.Combine(_root, "proc/driver/nvidia"));
        File.WriteAllText(Path.Combine(_root, "proc/driver/nvidia/version"), "x");
        Assert.False(Present());
    }

    public void Dispose() => Directory.Delete(_root, true);
}
