/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/memory_pool.h"

#include <cstdlib>

namespace Dynarmic::Common {

Pool::Pool(size_t object_size, size_t initial_pool_size)
        : Pool(object_size, initial_pool_size, initial_pool_size) {}

// x86Sim: a few first slabs kept per thread for the next pool of the same size. The translator makes an IR block
// (one pool, a 26 KB first slab) per translated block and per instruction it looks at alone (A64MergeInterpretBlocks,
// the stub-link pass): a malloc + free of 26 KB each time.
namespace {
struct SlabCache {
    static constexpr size_t kMax = 4;
    size_t n = 0;
    bool dead = false;  // the thread is exiting: no more caching
    size_t bytes[kMax];
    char* slabs[kMax];
    ~SlabCache() {
        for (size_t i = 0; i < n; i++) {
            std::free(slabs[i]);
        }
        n = 0;
        dead = true;
    }
};
thread_local SlabCache t_slab_cache;
}  // namespace

Pool::Pool(size_t object_size, size_t initial_pool_size, size_t max_pool_size)
        : object_size(object_size), slab_size(initial_pool_size), max_slab_size(max_pool_size), initial_bytes(object_size * initial_pool_size) {
    // the first slab on the first Alloc (a block may stay empty)
    current_slab = nullptr;
    current_ptr = nullptr;
    remaining = 0;
}

Pool::~Pool() {
    // The first slab (slabs[0], or current_slab when there is only one) goes back to the thread's cache
    char* first = slabs.empty() ? current_slab : slabs[0];
    auto& c = t_slab_cache;
    if (first && initial_bytes > 0 && !c.dead && c.n < SlabCache::kMax) {
        c.bytes[c.n] = initial_bytes;
        c.slabs[c.n++] = first;
    } else {
        std::free(first);
    }
    if (!slabs.empty()) {
        std::free(current_slab);
        for (size_t i = 1; i < slabs.size(); i++) {
            std::free(slabs[i]);
        }
    }
}

void* Pool::Alloc() {
    if (remaining == 0) {
        if (!current_slab && initial_bytes > 0) {
            auto& c = t_slab_cache;
            for (size_t i = c.n; i-- > 0;) {
                if (c.bytes[i] == initial_bytes) {
                    current_slab = c.slabs[i];
                    c.slabs[i] = c.slabs[--c.n];
                    c.bytes[i] = c.bytes[c.n];
                    current_ptr = current_slab;
                    remaining = slab_size;
                    break;
                }
            }
            if (!current_slab && initial_bytes > 0) {
                AllocateNewSlab();
            }
            void* ret = static_cast<void*>(current_ptr);
            current_ptr += object_size;
            remaining--;
            return ret;
        }
        slabs.push_back(current_slab);
        if (slab_size < max_slab_size) {
            slab_size = slab_size * 2 < max_slab_size ? slab_size * 2 : max_slab_size;
        }
        AllocateNewSlab();
    }

    void* ret = static_cast<void*>(current_ptr);
    current_ptr += object_size;
    remaining--;

    return ret;
}

void Pool::AllocateNewSlab() {
    current_slab = static_cast<char*>(std::malloc(object_size * slab_size));
    current_ptr = current_slab;
    remaining = slab_size;
}

}  // namespace Dynarmic::Common
