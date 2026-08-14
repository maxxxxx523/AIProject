#ifndef MEMORY_POOL_H
#define MEMORY_POOL_H

#include <cstddef>
#include <cstdint>
#include <new>

// ── 公共类型 ──────────────────────────────────────────────────────────

/// 当池中空闲块耗尽时的行为。
enum class PoolGrowth
{
    ReturnNull, ///< allocate() 返回 nullptr。
    Grow        ///< 分配一个新的内部块（不会使已有指针失效）。
};

/// MemoryPool 的构造参数。
struct MemoryPoolConfig
{
    size_t block_size = 64;    ///< 每个块的大小（字节）。
    size_t block_count = 1024; ///< 每个 chunk 中的块数量。
    size_t alignment = alignof(std::max_align_t);
    PoolGrowth growth = PoolGrowth::Grow;
};

// ── 内存池 ────────────────────────────────────────────────────────────

/**
 * 固定大小块内存池，O(1) 分配/释放。
 *
 * - 预分配一块连续内存。
 * - 将其划分为固定大小的块，通过侵入式空闲链表串联。
 * - 零额外开销：空闲链表指针存储在空闲块自身内部。
 * - 支持对齐要求。
 * - 可选择在耗尽时自动扩容（PoolGrowth::Grow）。
 * - 线程安全：否 — 如需要请使用外部锁。
 */
class MemoryPool
{
public:
    // ── 生命周期 ──────────────────────────────────────────────────────

    explicit MemoryPool(const MemoryPoolConfig &cfg = MemoryPoolConfig{});
    ~MemoryPool();

    // 不可拷贝，不可移动（原始内存块由池持有）。
    MemoryPool(const MemoryPool &) = delete;
    MemoryPool &operator=(const MemoryPool &) = delete;
    MemoryPool(MemoryPool &&) = delete;
    MemoryPool &operator=(MemoryPool &&) = delete;

    // ── 核心 API ──────────────────────────────────────────────────────

    /// 分配一个块。当池为空且增长策略为 ReturnNull 时返回 nullptr。
    void *allocate();

    /// 归还之前从 allocate() 获取的块。
    /// `p` 必须是此池分配的有效指针，或 nullptr（无操作）。
    void deallocate(void *p);

    // ── 工具方法 ──────────────────────────────────────────────────────

    size_t free_count() const noexcept { return free_count_; }
    size_t capacity() const noexcept { return total_blocks_; }
    size_t block_size() const noexcept { return block_size_; }
    size_t chunk_count() const noexcept { return chunk_count_; }

private:
    // ── 侵入式空闲链表节点 ───────────────────────────────────────────
    struct FreeNode
    {
        FreeNode *next;
    };

    // 前向声明；定义在 .cpp 文件中。
    struct ChunkHeader;

    // ── 内部辅助方法 ─────────────────────────────────────────────────
    void add_chunk();

    // ── 数据成员 ─────────────────────────────────────────────────────
    FreeNode *free_list_ = nullptr;
    ChunkHeader *first_chunk_ = nullptr; ///< chunk 链表头。
    ChunkHeader *last_chunk_ = nullptr;  ///< chunk 链表尾。

    size_t block_size_;  ///< 已向上对齐取整。
    size_t block_count_; ///< 每个 chunk 的块数。
    size_t alignment_;
    PoolGrowth growth_policy_;

    size_t free_count_ = 0;
    size_t total_blocks_ = 0;
    size_t chunk_count_ = 0;
};

#endif // MEMORY_POOL_H
