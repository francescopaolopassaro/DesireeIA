// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "file_map.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <system_error>
#include <thread>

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

std::shared_ptr<FileReader> FileReader::open(const std::string& path) {
    std::shared_ptr<FileReader> r(new FileReader);
#ifdef _WIN32
    const HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return nullptr;
    r->file_ = file;
#else
    r->file_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (r->file_ < 0) return nullptr;
#endif
    return r;
}

FileReader::~FileReader() {
#ifdef _WIN32
    if (file_) CloseHandle(file_);
#else
    if (file_ >= 0) ::close(file_);
#endif
}

bool FileReader::piece(uint64_t offset, uint8_t* to, size_t bytes) const {
    while (bytes > 0) {
#ifdef _WIN32
        OVERLAPPED at{};                                   // the position goes with the request: threads share the handle
        at.Offset = (DWORD) offset;
        at.OffsetHigh = (DWORD) (offset >> 32);
        DWORD got = 0;
        if (!ReadFile(file_, to, (DWORD) std::min<size_t>(bytes, 1u << 30), &got, &at) || got == 0) return false;
#else
        const ssize_t got = ::pread(file_, to, std::min<size_t>(bytes, 1u << 30), (off_t) offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
#endif
        offset += (uint64_t) got;
        to += got;
        bytes -= (size_t) got;
    }
    return true;
}

bool FileReader::read(uint64_t offset, void* to, size_t bytes) const {
    constexpr size_t kPiece = 2u << 20, kThreads = 8;
    uint8_t* const out = static_cast<uint8_t*>(to);
    const size_t pieces = (bytes + kPiece - 1) / kPiece;
    const size_t threads = std::min({pieces, kThreads, (size_t) std::max(1u, std::thread::hardware_concurrency())});
    if (threads < 2) return piece(offset, out, bytes);
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (size_t i; ok.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < pieces;) {
            const size_t from = i * kPiece;
            if (!piece(offset + from, out + from, std::min(kPiece, bytes - from))) ok.store(false);
        }
    };
    std::vector<std::thread> others;
    others.reserve(threads - 1);
    try {
        for (size_t i = 1; i < threads; ++i) others.emplace_back(work);
    } catch (const std::system_error&) {}                  // no more threads to be had: the ones there do the work
    work();
    for (std::thread& t : others) t.join();
    return ok.load();
}

#ifdef _WIN32
namespace {
constexpr uint64_t kPage = 4096;
constexpr size_t kRoom = 2 * kPage; // a piece may straddle two pages
}

// A handle with its own completion port and buffers, used by one thread at a time.
struct DirectReader::Lane {
    static constexpr int kDepth = 128;
    struct Op { OVERLAPPED o; size_t piece; size_t skip; };
    HANDLE file = INVALID_HANDLE_VALUE, port = nullptr;
    uint8_t* room = nullptr;
    Op ops[kDepth];

    ~Lane() {
        if (port) CloseHandle(port);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        if (room) VirtualFree(room, 0, MEM_RELEASE);
    }
    bool open(const std::string& path) {
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        port = CreateIoCompletionPort(file, nullptr, 0, 1);
        room = static_cast<uint8_t*>(VirtualAlloc(nullptr, kDepth * kRoom, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        return port && room;
    }
    bool run(const std::vector<uint64_t>& offsets, size_t bytes, const std::function<void(size_t, const uint8_t*)>& take,
             std::atomic<size_t>& next, std::atomic<bool>& failed) {
        int live = 0;
        auto start = [&](Op& op) {
            if (failed.load(std::memory_order_relaxed)) return;
            op.piece = next.fetch_add(1);
            if (op.piece >= offsets.size()) return;
            const uint64_t at = offsets[op.piece], from = at / kPage * kPage;
            op.skip = (size_t) (at - from);
            op.o = {};
            op.o.Offset = (DWORD) from;
            op.o.OffsetHigh = (DWORD) (from >> 32);
            const DWORD want = (DWORD) ((op.skip + bytes + kPage - 1) / kPage * kPage);
            // Also a read that completes at once is reported by the port.
            if (ReadFile(file, room + (size_t) (&op - ops) * kRoom, want, nullptr, &op.o) || GetLastError() == ERROR_IO_PENDING) ++live;
            else failed.store(true);
        };
        for (Op& op : ops) start(op);
        while (live > 0) {
            // Every request in flight writes into `room`: they are all waited for, whatever happens.
            DWORD got = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* done = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &got, &key, &done, INFINITE);
            if (!done) { failed.store(true); return false; }
            Op& op = *reinterpret_cast<Op*>(done);
            --live;
            if (!ok || got < op.skip + bytes) { failed.store(true); continue; }
            take(op.piece, room + (size_t) (&op - ops) * kRoom + op.skip);
            start(op);
        }
        return !failed.load();
    }
};

std::shared_ptr<DirectReader> DirectReader::open(const std::string& path) {
    std::shared_ptr<DirectReader> r(new DirectReader);
    for (int i = 0; i < 4; ++i) {
        r->lanes_.push_back(std::make_unique<Lane>());
        if (!r->lanes_.back()->open(path)) return nullptr;
    }
    return r;
}

bool DirectReader::read(const std::vector<uint64_t>& offsets, size_t bytes, const std::function<void(size_t, const uint8_t*)>& take) {
    if (bytes == 0 || bytes > kPage) return false;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    const size_t used = std::clamp<size_t>(offsets.size() / Lane::kDepth, 1, lanes_.size());
    std::vector<std::thread> others;
    for (size_t i = 1; i < used; ++i)
        others.emplace_back([&, i] { lanes_[i]->run(offsets, bytes, take, next, failed); });
    lanes_[0]->run(offsets, bytes, take, next, failed);
    for (std::thread& t : others) t.join();
    return !failed.load();
}
#else
struct DirectReader::Lane {};
std::shared_ptr<DirectReader> DirectReader::open(const std::string&) { return nullptr; }
bool DirectReader::read(const std::vector<uint64_t>&, size_t, const std::function<void(size_t, const uint8_t*)>&) { return false; }
#endif

DirectReader::~DirectReader() = default;

}
