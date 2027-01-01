// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_FILE_MAP_H
#define DESIREEIA_FILE_MAP_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace desireeia {

// A file mapped read-only. Its pages are read when first touched and the OS may
// drop them again under memory pressure, so weights behind a mapping cost no
// memory of the process's own.
class FileMap {
public:
    static std::shared_ptr<FileMap> open(const std::string& path); // null on failure
    ~FileMap();
    FileMap(const FileMap&) = delete;
    FileMap& operator=(const FileMap&) = delete;

    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }
    // Asks for these {offset, length} ranges to be read in now, together,
    // instead of one page fault at a time. Only a hint.
    // Bytes of memory that can be had without pushing anything out to disk, 0 when unknown.
    static uint64_t free_memory();
    void prefetch(const std::vector<std::pair<uint64_t, uint64_t>>& ranges) const;

private:
    FileMap() = default;
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
};

// Large pieces of a file copied into memory by several threads at once. One thread asking for one block at a time leaves
// most of an SSD's speed unused, and is slow also when the file is already in the system's cache.
class FileReader {
public:
    static std::shared_ptr<FileReader> open(const std::string& path); // null on failure
    ~FileReader();
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;

    // False unless every byte was read. Safe to call from several threads.
    bool read(uint64_t offset, void* to, size_t bytes) const;

private:
    FileReader() = default;
    bool piece(uint64_t offset, uint8_t* to, size_t bytes) const;
#ifdef _WIN32
    void* file_ = nullptr;
#else
    int file_ = -1;
#endif
};

// Thousands of small pieces scattered over a file much larger than memory, read straight from the disk with many
// requests in flight: more than twice as fast as page faults, and nothing else is pushed out of memory. Windows only
// (elsewhere the hint of FileMap::prefetch does the same), and only while this process has no mapping of the file,
// which makes such reads several times slower.
class DirectReader {
public:
    static std::shared_ptr<DirectReader> open(const std::string& path); // null where not available
    ~DirectReader();
    DirectReader(const DirectReader&) = delete;
    DirectReader& operator=(const DirectReader&) = delete;

    // Hands piece i, `bytes` (4096 at most) from offsets[i], to take(i, data), from several threads and in any order.
    // False when a read failed: some pieces may have been handed over already.
    bool read(const std::vector<uint64_t>& offsets, size_t bytes, const std::function<void(size_t, const uint8_t*)>& take);

private:
    DirectReader() = default;
    struct Lane;
    std::vector<std::unique_ptr<Lane>> lanes_;
};

}

#endif
