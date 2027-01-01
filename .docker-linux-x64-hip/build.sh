#!/usr/bin/env bash
# DesireeIA
# Copyright (c) 2026 Passaro Francesco Paolo
# Licensed under the MIT License - see LICENSE.

# Builds the linux-x64 engine for AMD GPUs inside the container and copies it to
# /out/linux-x64/native/DesireeIALocaleEngineHip.so, beside the CUDA one.
# JOBS: compile jobs (default 4; each one may need over 1 GB of memory).
set -euo pipefail
SRC=/src/src/DesireeIA.LocaleEngine
BUILD=${BUILD:-/tmp/build-linux-x64-hip}
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DDESIREEIA_BUILD_TESTS=ON -DDESIREEIA_ENABLE_HIP=ON \
    -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build "$BUILD" -j"${JOBS:-4}" --target DesireeIALocaleEngine desireeia_quant_test
SUMMARY=$(cd "$BUILD" && ./desireeia_quant_test | tail -1)
echo "linux hip quant test: $SUMMARY"
case "$SUMMARY" in *"failed=0"*) ;; *) exit 1 ;; esac
NEED=$(objdump -T "$BUILD"/DesireeIALocaleEngine.so | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)
echo "needs $NEED"
mkdir -p /out/linux-x64/native
strip --strip-unneeded -o /out/linux-x64/native/DesireeIALocaleEngineHip.so "$BUILD"/DesireeIALocaleEngine.so
ls -la /out/linux-x64/native
