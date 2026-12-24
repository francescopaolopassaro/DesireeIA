// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_FILE_MAP_H
#define DESIREEIA_FILE_MAP_H

#include <cstddef>
#include <cstdint>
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

}

#endif
