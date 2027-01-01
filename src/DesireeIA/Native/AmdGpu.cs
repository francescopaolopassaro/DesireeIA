// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;

namespace DesireeIA.Native;

/// <summary>Picks the ROCm engine on Linux x64 with a supported AMD GPU; NVIDIA comes first.</summary>
internal static class AmdGpu
{
    private const string Engine = "DesireeIALocaleEngine";

    // Families the ROCm engine is built for, as the kernel driver writes them (110502 is gfx1152).
    private static readonly (int Low, int High)[] Supported =
        [(100300, 100306), (110000, 110003), (110500, 110503), (120000, 120001)];

    /// <summary>True when the ROCm engine fits this machine. DESIREEIA_AMD=0 turns it off.</summary>
    internal static bool Present() =>
        OperatingSystem.IsLinux() && RuntimeInformation.ProcessArchitecture == Architecture.X64
        && Environment.GetEnvironmentVariable("DESIREEIA_AMD") != "0" && Present("/");

    internal static bool Present(string root)
    {
        if (File.Exists(Path.Combine(root, "proc/driver/nvidia/version")))
            return false;
        try
        {
            foreach (var node in Directory.EnumerateDirectories(Path.Combine(root, "sys/class/kfd/kfd/topology/nodes")))
            {
                if (Supports(Path.Combine(node, "properties")))
                    return true;
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // No AMD compute driver on this machine.
        }
        return false;
    }

    private static bool Supports(string properties)
    {
        try
        {
            foreach (var line in File.ReadLines(properties))
            {
                var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 2 && parts[0] == "gfx_target_version"
                    && int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out var version))
                    return Supported.Any(f => version >= f.Low && version <= f.High);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // A node this user may not read is skipped.
        }
        return false;
    }

    /// <summary>The ROCm engine, or zero (the usual search) when it or the ROCm runtime is missing.</summary>
    internal static IntPtr Resolve(string name, Assembly assembly, DllImportSearchPath? path) =>
        name == Engine && NativeLibrary.TryLoad(Engine + "Hip", assembly, path, out var engine) ? engine : IntPtr.Zero;
}
