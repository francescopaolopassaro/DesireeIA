# DesireeIA
# Copyright (c) 2026 Passaro Francesco Paolo
# Licensed under the MIT License - see LICENSE.

# Builds the linux-x64 engine for AMD GPUs (ROCm/HIP). Ubuntu 22.04, so that the
# library loads on glibc 2.35 and newer, like the CUDA one.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y -qq wget gpg ca-certificates g++ make cmake git >/dev/null \
 && mkdir -p /etc/apt/keyrings \
 && wget -qO- https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor > /etc/apt/keyrings/rocm.gpg \
 && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.4 jammy main" > /etc/apt/sources.list.d/rocm.list \
 && printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' > /etc/apt/preferences.d/rocm \
 && apt-get update -qq && apt-get install -y -qq --no-install-recommends hip-dev hipcc rocm-llvm rocm-device-libs hip-runtime-amd rocm-cmake >/dev/null \
 && rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
