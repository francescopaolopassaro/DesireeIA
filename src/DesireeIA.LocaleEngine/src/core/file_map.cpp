// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "file_map.h"
#include <cstdio>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace desireeia {

std::shared_ptr<FileMap> FileMap::open(const std::string& path) {
    std::shared_ptr<FileMap> m(new FileMap);
#ifdef _WIN32
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return nullptr;
    LARGE_INTEGER size{};
    HANDLE mapping = nullptr;
    if (GetFileSizeEx(file, &size) && size.QuadPart > 0)
        mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (!mapping) return nullptr;
    const void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping); // the view keeps the mapping alive
    if (!view) return nullptr;
    m->data_ = static_cast<const uint8_t*>(view);
    m->size_ = (uint64_t) size.QuadPart;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st {};
    void* view = MAP_FAILED;
    if (fstat(fd, &st) == 0 && st.st_size > 0)
        view = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (view == MAP_FAILED) return nullptr;
    m->data_ = static_cast<const uint8_t*>(view);
    m->size_ = (uint64_t) st.st_size;
#endif
    return m;
}

uint64_t FileMap::free_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (uint64_t) m.ullAvailPhys : 0;
#elif defined(__linux__)
    unsigned long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f) && std::sscanf(line, "MemAvailable: %llu", &kb) != 1) {}
        std::fclose(f);
    }
    return (uint64_t) kb << 10;
#else
    return 0;
#endif
}

FileMap::~FileMap() {
    if (!data_) return;
#ifdef _WIN32
    UnmapViewOfFile(data_);
#else
    munmap(const_cast<uint8_t*>(data_), (size_t) size_);
#endif
}

void FileMap::prefetch(const std::vector<std::pair<uint64_t, uint64_t>>& ranges) const {
    if (ranges.empty()) return;
#ifdef _WIN32
#if _WIN32_WINNT >= 0x0602
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(ranges.size());
    for (const auto& r : ranges)
        entries.push_back({const_cast<uint8_t*>(data_ + r.first), (SIZE_T) r.second});
    PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0);
#endif
#else
    const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    for (const auto& r : ranges) {
        const uint64_t from = r.first / page * page;
        madvise(const_cast<uint8_t*>(data_ + from), (size_t) (r.first + r.second - from), MADV_WILLNEED);
    }
#endif
}

}
