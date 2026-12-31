#!/usr/bin/env bash
# DesireeIA
# Copyright (c) 2026 Passaro Francesco Paolo
# Licensed under the MIT License - see LICENSE.

# Picks the engine backend for this Linux machine: cuda, then hip (ROCm), then cpu.
# Reads sysfs only, so it needs no root, no lspci and no vendor toolkit.
# Prints key=value lines:  backend=  arch=  driver=ok|missing
# SYSFS_ROOT replaces /sys (used to test the logic with a fake tree).
set -u
SYS="${SYSFS_ROOT:-/sys}"

# True when a display controller (PCI class 0x03xxxx) of this vendor is present.
has_gpu() {
    local d
    for d in "$SYS"/bus/pci/devices/*; do
        [ -r "$d/vendor" ] && [ -r "$d/class" ] || continue
        [ "$(cat "$d/vendor")" = "$1" ] || continue
        case "$(cat "$d/class")" in 0x03*) return 0 ;; esac
    done
    return 1
}

# LLVM name of the first AMD GPU the kernel driver exposes (110502 -> gfx1152).
amd_gfx() {
    local f v
    for f in "$SYS"/class/kfd/kfd/topology/nodes/*/properties; do
        [ -r "$f" ] || continue
        v=$(awk '$1 == "gfx_target_version" { print $2 }' "$f")
        [ -n "$v" ] && [ "$v" -gt 0 ] 2>/dev/null || continue
        printf 'gfx%d%x%x\n' $((v / 10000)) $((v / 100 % 100)) $((v % 100))
        return 0
    done
    return 1
}

report() { printf 'backend=%s\narch=%s\ndriver=%s\n' "$1" "$2" "$3"; }

if has_gpu 0x10de; then
    if [ -e "$SYS/module/nvidia" ]; then report cuda native ok; else report cuda native missing; fi
elif has_gpu 0x1002; then
    if gfx=$(amd_gfx); then
        # RDNA2 and newer (32-lane warp, which the kernels need); older stays on the CPU.
        case "$gfx" in
            gfx103[0-6]|gfx110[0-3]|gfx115[0-3]|gfx120[01]) report hip "$gfx" ok ;;
            *) report cpu "$gfx" ok ;;
        esac
    else
        report cpu unknown missing
    fi
else
    report cpu "$(uname -m)" ok
fi
