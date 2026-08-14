#include "memory_pool.h"

#include <cstdlib>
#include <cstring>
#include <algorithm>

// ── 内部 chunk 元数据 ───────────────────────────────────────────────────
// chunk 以侵入式链表形式存储，便于在析构时统一释放。
// 头部位于原始分配块的起始位置，紧接着是块数据区域（已正确对齐）。

struct MemoryPool::ChunkHeader
{
    ChunkHeader *next;
    // 块数据紧跟在此头部之后。
};

// ── 辅助函数 ───────────────────────────────────────────────────────────

/// 将 `size` 向上取整到 `align` 的倍数（align 必须是 2 的幂）。
static size_t align_up(size_t size, size_t align)
{
    return (size + align - 1) & ~(align - 1);
}

/// 判断对齐是否为"基本对齐"——即 `::operator new` 能够保证的对齐。
static bool is_fundamental_alignment(size_t align) noexcept
{
    return align <= alignof(std::max_align_t);
}

// ── 构造函数 ───────────────────────────────────────────────────────────

MemoryPool::MemoryPool(const MemoryPoolConfig &cfg)
    : block_size_(align_up(std::max(cfg.block_size, sizeof(FreeNode)),
                           cfg.alignment)),
      block_count_(cfg.block_count), alignment_(cfg.alignment), growth_policy_(cfg.growth)
{
    if (block_count_ == 0)
    {
        block_count_ = 1; // 最小安全值
    }
    add_chunk();
}

// ── 析构函数 ───────────────────────────────────────────────────────────

MemoryPool::~MemoryPool()
{
    ChunkHeader *chunk = first_chunk_;
    while (chunk)
    {
        ChunkHeader *next = chunk->next;
        if (is_fundamental_alignment(alignment_))
        {
            ::operator delete(static_cast<void *>(chunk));
        }
        else
        {
            ::operator delete(static_cast<void *>(chunk),
                              std::align_val_t(alignment_));
        }
        chunk = next;
    }
}

// ── add_chunk ─────────────────────────────────────────────────────────

void MemoryPool::add_chunk()
{
    const size_t data_bytes = block_size_ * block_count_;

    // 预留空间：头部 + 对齐后的数据区域 + 对齐填充。
    const size_t alloc_bytes = sizeof(ChunkHeader) + data_bytes + alignment_;

    void *raw_mem;
    if (is_fundamental_alignment(alignment_))
    {
        raw_mem = ::operator new(alloc_bytes);
    }
    else
    {
        raw_mem = ::operator new(alloc_bytes,
                                 std::align_val_t(alignment_));
    }

    // 将此 chunk 链接到链表中。
    auto *header = static_cast<ChunkHeader *>(raw_mem);
    header->next = nullptr;

    if (!first_chunk_)
    {
        first_chunk_ = header;
    }
    if (last_chunk_)
    {
        last_chunk_->next = header;
    }
    last_chunk_ = header;

    // 块区域从头部之后开始，按对齐要求偏移。
    char *block_region = reinterpret_cast<char *>(header + 1);
    auto addr = reinterpret_cast<uintptr_t>(block_region);
    addr = align_up(addr, alignment_);
    block_region = reinterpret_cast<char *>(addr);

    // 切分块并推入空闲链表。
    for (size_t i = 0; i < block_count_; ++i)
    {
        char *block = block_region + i * block_size_;
        auto *node = reinterpret_cast<FreeNode *>(block);
        node->next = free_list_;
        free_list_ = node;
    }

    free_count_ += block_count_;
    total_blocks_ += block_count_;
    ++chunk_count_;
}

// ── allocate ──────────────────────────────────────────────────────────

void *MemoryPool::allocate()
{
    if (!free_list_)
    {
        if (growth_policy_ == PoolGrowth::ReturnNull)
        {
            return nullptr;
        }
        add_chunk();
    }

    FreeNode *node = free_list_;
    free_list_ = node->next;
    --free_count_;

    // 将块清零，使调用方获得确定性的初始状态。
    // 如果更看重速度而非安全性，可以移除此 memset。
    std::memset(static_cast<void *>(node), 0, block_size_);
    return static_cast<void *>(node);
}

// ── deallocate ────────────────────────────────────────────────────────

void MemoryPool::deallocate(void *p)
{
    if (!p)
        return;

    auto *node = static_cast<FreeNode *>(p);
    node->next = free_list_;
    free_list_ = node;//头插法
    ++free_count_;
}
