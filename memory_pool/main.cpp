#include "memory_pool.h"

#include <chrono>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

// ── 轻量级测试框架 ──────────────────────────────────────────────────────

static int tests_run    = 0;
static int tests_passed = 0;

static void test(const char* name, bool cond) {
    ++tests_run;
    if (cond) {
        ++tests_passed;
        printf("  PASS  %s\n", name);
    } else {
        printf("  FAIL  %s\n", name);
    }
}

// ── 测试用例 ────────────────────────────────────────────────────────────

static void test_allocate_deallocate() {
    printf("--- test_allocate_deallocate ---\n");

    MemoryPool pool({/*block_size=*/32, /*block_count=*/8,
                     /*alignment=*/alignof(std::max_align_t),
                     PoolGrowth::ReturnNull});

    test("初始空闲数 == 容量", pool.free_count() == pool.capacity());
    test("初始容量 == 8",    pool.capacity() == 8);

    void* ptrs[8];
    for (int i = 0; i < 8; ++i) {
        ptrs[i] = pool.allocate();
        test("分配不为空", ptrs[i] != nullptr);
    }

    test("耗尽后空闲数 == 0", pool.free_count() == 0);

    void* extra = pool.allocate();
    test("空池时 ReturnNull", extra == nullptr);

    // 全部释放
    for (int i = 0; i < 8; ++i) {
        pool.deallocate(ptrs[i]);
    }
    test("空闲数已恢复", pool.free_count() == 8);
}

static void test_reuse_lifo() {
    printf("--- test_reuse_lifo ---\n");

    MemoryPool pool({64, 4,
                     alignof(std::max_align_t),
                     PoolGrowth::ReturnNull});

    void* a = pool.allocate();
    void* b = pool.allocate();
    pool.deallocate(a);
    pool.deallocate(b);

    // LIFO：第一个回收的应该是最后释放的（b）。
    void* c = pool.allocate();
    void* d = pool.allocate();
    test("LIFO: c == b", c == b);
    test("LIFO: d == a", d == a);

    pool.deallocate(c);
    pool.deallocate(d);
}

static void test_write_and_read() {
    printf("--- test_write_and_read ---\n");

    MemoryPool pool({128, 4,
                     alignof(std::max_align_t),
                     PoolGrowth::ReturnNull});

    void* p = pool.allocate();
    std::memset(p, 0xAB, 128);
    bool all_ok = true;
    for (int i = 0; i < 128; ++i) {
        if (static_cast<unsigned char*>(p)[i] != 0xAB) { all_ok = false; break; }
    }
    test("memset 写入保留", all_ok);

    // 写入字符串并回读
    const char* msg = "Hello Memory Pool!";
    std::memcpy(p, msg, std::strlen(msg) + 1);
    test("字符串往返",
         std::strcmp(static_cast<const char*>(p), msg) == 0);

    pool.deallocate(p);
}

static void test_growth() {
    printf("--- test_growth ---\n");

    MemoryPool pool({16, 2, alignof(std::max_align_t), PoolGrowth::Grow});

    test("初始 1 个 chunk", pool.chunk_count() == 1);
    test("容量 == 2",     pool.capacity() == 2);

    void* a = pool.allocate();
    void* b = pool.allocate();
    test("空闲数 == 0", pool.free_count() == 0);

    // 这应该触发自动扩容。
    void* c = pool.allocate();
    test("扩容: chunk_count == 2", pool.chunk_count() == 2);
    test("扩容: capacity == 4",    pool.capacity() == 4);
    test("扩容: c != nullptr",     c != nullptr);

    pool.deallocate(a); pool.deallocate(b); pool.deallocate(c);
}

static void test_alignment() {
    printf("--- test_alignment ---\n");

    // 测试 8 字节对齐
    {
        MemoryPool pool({8, 8, 8, PoolGrowth::ReturnNull});

        for (int i = 0; i < 8; ++i) {
            void* p = pool.allocate();
            auto addr = reinterpret_cast<uintptr_t>(p);
            test("8 字节对齐", (addr & 7) == 0);
            pool.deallocate(p);
        }
    }

    // 测试 64 字节对齐（缓存行）
    {
        MemoryPool pool({64, 4, 64, PoolGrowth::ReturnNull});

        for (int i = 0; i < 4; ++i) {
            void* p = pool.allocate();
            auto addr = reinterpret_cast<uintptr_t>(p);
            test("64 字节对齐", (addr & 63) == 0);
            pool.deallocate(p);
        }
    }
}

static void test_unique_addresses() {
    printf("--- test_unique_addresses ---\n");

    MemoryPool pool({24, 100, alignof(std::max_align_t), PoolGrowth::Grow});

    std::set<uintptr_t> seen;
    std::vector<void*> ptrs;

    for (int i = 0; i < 200; ++i) {
        void* p = pool.allocate();
        auto addr = reinterpret_cast<uintptr_t>(p);
        test("地址唯一", seen.find(addr) == seen.end());
        seen.insert(addr);
        ptrs.push_back(p);
    }

    for (void* p : ptrs) pool.deallocate(p);
}

static void test_null_deallocate() {
    printf("--- test_null_deallocate ---\n");

    MemoryPool pool;
    pool.deallocate(nullptr);  // 不应崩溃
    test("nullptr 无操作", true);
}

// ── 性能基准测试 ─────────────────────────────────────────────────────────

static void benchmark() {
    printf("\n--- 基准测试: 1 000 000 次分配 / 释放 ---\n");

    constexpr int N = 1'000'000;

    // 内存池
    {
        MemoryPool pool({64, static_cast<size_t>(N),
                         alignof(std::max_align_t), PoolGrowth::ReturnNull});

        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; ++i) {
            void* p = pool.allocate();
            pool.deallocate(p);
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(
                       end - start)
                       .count();
        printf("  MemoryPool : %lld ms\n", static_cast<long long>(ms));
    }

    // 原生 new / delete（每次相同大小）
    {
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; ++i) {
            char* p = new char[64];
            delete[] p;
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(
                       end - start)
                       .count();
        printf("  new/delete : %lld ms\n", static_cast<long long>(ms));
    }
}

// ── 入口 ───────────────────────────────────────────────────────────────

int main() {
    test_allocate_deallocate();
    test_reuse_lifo();
    test_write_and_read();
    test_growth();
    test_alignment();
    test_unique_addresses();
    test_null_deallocate();

    printf("\n%d / %d 个测试通过\n", tests_passed, tests_run);

    if (tests_passed == tests_run) {
        printf("全部测试通过！\n");
    } else {
        printf("存在测试失败！\n");
        return 1;
    }

    benchmark();
    system("pause");
    return 0;
}
