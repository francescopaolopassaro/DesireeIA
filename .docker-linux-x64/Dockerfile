# CUDA toolkit on Ubuntu 22.04: the library then runs with glibc 2.35 or newer.
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04
RUN apt-get update -qq && apt-get install -y -qq cmake git ca-certificates g++ && rm -rf /var/lib/apt/lists/*
