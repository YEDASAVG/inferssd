#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

struct ggml_tensor;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

// Compares a native sequence's scalar format to the live writer. Tensor bytes are
// advanced over without reading the tensors, allocating their payload, or touching the context.
class llama_state_format_reader final : public llama_io_write_i {
public:
    llama_state_format_reader(FILE * file, size_t size) : file(file), limit(size) {}

    void write(const void * expected, size_t size) override;
    void write_tensor(const ggml_tensor *, size_t, size_t size) override;
    size_t n_bytes() override { return pos; }
    uint32_t next_u32();
    void cells(uint32_t count, uint32_t expected_ids, size_t extra_bytes);
private:
    void read_to(void * dst, size_t size);
    FILE * file;
    size_t limit;
    size_t pos = 0;
    size_t skipped = 0;
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual const uint8_t * read(size_t size) = 0;
    virtual void read_to(void * dst, size_t size) = 0;

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};
