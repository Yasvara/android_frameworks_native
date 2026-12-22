/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef THP_SHM_RING_H_
#define THP_SHM_RING_H_

#ifdef __cplusplus
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#define THP_SHM_ATOMIC_U64 std::atomic<uint64_t>
#define THP_SHM_ATOMIC_U32 std::atomic<uint32_t>
#define THP_SHM_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define THP_SHM_ALIGNAS(n) alignas(n)
#define THP_SHM_INLINE inline
#else
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define THP_SHM_ATOMIC_U64 _Atomic uint64_t
#define THP_SHM_ATOMIC_U32 _Atomic uint32_t
#define THP_SHM_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define THP_SHM_ALIGNAS(n) __attribute__((aligned(n)))
#define THP_SHM_INLINE static inline
#endif

/* =========================================================================
 * ABI Constants (MUST match src/lib.rs byte-for-byte)
 * ========================================================================= */

#define THP_SHM_MAGIC           0x54485053u /* "THPS" */
#define THP_SHM_VERSION         1u
#define THP_SHM_CAP             2048u
#define THP_SHM_MASK            2047u
#define THP_SHM_URGENT_RESERVE  64u
#define THP_SHM_MAX_POINTS      10u
#define THP_SHM_MMAP_BYTES      790528u     /* 193 * 4096 bytes */

/* ThpShmPoint::action */
#define THP_SHM_ACTION_NONE   0u
#define THP_SHM_ACTION_DOWN   1u
#define THP_SHM_ACTION_MOVE   2u
#define THP_SHM_ACTION_UP     3u
#define THP_SHM_ACTION_CANCEL 4u

/* ThpShmPoint::tool_type */
#define THP_SHM_TOOL_FINGER   0u
#define THP_SHM_TOOL_PALM     1u

/* ThpShmSlot::flags */
#define THP_SHM_SLOT_FLAG_URGENT_EDGE (1u << 0)
#define THP_SHM_SLOT_FLAG_FOD         (1u << 1)

/* ThpShmHeader::flags */
#define THP_SHM_HEADER_FLAG_ACTIVE    (1u << 0)
#define THP_SHM_HEADER_FLAG_SUSPENDED (1u << 1)

/* ThpShmHeader::active_profile */
#define THP_SHM_PROFILE_BALANCED 0u
#define THP_SHM_PROFILE_FPS      1u
#define THP_SHM_PROFILE_MOBA     2u

/* =========================================================================
 * ABI Structures
 * ========================================================================= */

/**
 * Single touch contact point (exact 32 bytes, 8-byte aligned).
 * Trailing 4 bytes after `reserved` are alignment padding.
 */
struct THP_SHM_ALIGNAS(8) ThpShmPoint {
    uint8_t slot;
    uint8_t action;
    uint8_t tool_type;
    uint8_t flags;
    int32_t tracking_id;
    int32_t x;
    int32_t y;
    uint16_t major;
    uint16_t minor;
    uint16_t pressure;
    int16_t orientation;
    uint32_t reserved;
};

/**
 * Single ring buffer frame slot (exact 384 bytes = 6 cache lines).
 */
struct THP_SHM_ALIGNAS(64) ThpShmSlot {
    THP_SHM_ATOMIC_U64 seq;
    uint64_t ts_ns;
    uint16_t count;
    uint16_t flags;
    uint16_t sub_step;
    uint16_t reserved;
    struct ThpShmPoint points[THP_SHM_MAX_POINTS];
    uint8_t _pad[40];
};

/**
 * Ring buffer header (exact 192 bytes = 3 cache lines).
 *   Line 0 (+0):   immutable/control metadata
 *   Line 1 (+64):  producer-written atomics
 *   Line 2 (+128): consumer-written atomics
 */
struct THP_SHM_ALIGNAS(64) ThpShmHeader {
    /* Cache line 0 (+0) */
    uint32_t magic;
    uint32_t version;
    uint32_t capacity;
    uint32_t slot_bytes;
    uint32_t generation;
    uint32_t target_rate_hz;
    uint32_t max_x;
    uint32_t max_y;
    uint32_t flags;
    uint32_t active_profile;
    uint8_t _pad0[24];

    /* Cache line 1 (+64, producer) */
    THP_SHM_ATOMIC_U64 write_seq;
    THP_SHM_ATOMIC_U64 drop_count;
    uint8_t _pad1[48];

    /* Cache line 2 (+128, consumer) */
    THP_SHM_ATOMIC_U64 read_seq;
    THP_SHM_ATOMIC_U32 consumer_sleeping;
    THP_SHM_ATOMIC_U32 consumer_attached;
    THP_SHM_ATOMIC_U64 consumer_heartbeat_ns;
    uint8_t _pad2[40];
};

/**
 * Complete shared-memory SPSC ring buffer (exact 196,800 bytes).
 */
struct THP_SHM_ALIGNAS(64) ThpShmRing {
    struct ThpShmHeader header;
    struct ThpShmSlot slots[THP_SHM_CAP];
};

/* =========================================================================
 * Compile-time ABI Assertions
 * ========================================================================= */

THP_SHM_STATIC_ASSERT(sizeof(struct ThpShmPoint) == 32, "ThpShmPoint must be 32 bytes");
THP_SHM_STATIC_ASSERT(sizeof(struct ThpShmSlot) == 384, "ThpShmSlot must be 384 bytes");
THP_SHM_STATIC_ASSERT(sizeof(struct ThpShmHeader) == 192, "ThpShmHeader must be 192 bytes");
THP_SHM_STATIC_ASSERT(sizeof(struct ThpShmRing) == 786624, "ThpShmRing must be 786624 bytes");
THP_SHM_STATIC_ASSERT(sizeof(struct ThpShmRing) <= THP_SHM_MMAP_BYTES,
                      "ThpShmRing must fit within THP_SHM_MMAP_BYTES");

THP_SHM_STATIC_ASSERT(offsetof(struct ThpShmHeader, write_seq) == 64,
                      "write_seq must start on cache line 1 (+64)");
THP_SHM_STATIC_ASSERT(offsetof(struct ThpShmHeader, read_seq) == 128,
                      "read_seq must start on cache line 2 (+128)");
THP_SHM_STATIC_ASSERT(offsetof(struct ThpShmSlot, points) == 24,
                      "ThpShmSlot::points must be at offset 24");
THP_SHM_STATIC_ASSERT(offsetof(struct ThpShmSlot, _pad) == 344,
                      "ThpShmSlot::_pad must be at offset 344");
THP_SHM_STATIC_ASSERT(offsetof(struct ThpShmRing, slots) == 192,
                      "ThpShmRing::slots must be at offset 192");

/* =========================================================================
 * Internal Atomic Shims (C11 & C++20)
 * ========================================================================= */

#ifdef __cplusplus
THP_SHM_INLINE uint64_t thp_shm_load_u64_relaxed(const THP_SHM_ATOMIC_U64* a) {
    return a->load(std::memory_order_relaxed);
}
THP_SHM_INLINE uint64_t thp_shm_load_u64_acquire(const THP_SHM_ATOMIC_U64* a) {
    return a->load(std::memory_order_acquire);
}
THP_SHM_INLINE void thp_shm_store_u64_relaxed(THP_SHM_ATOMIC_U64* a, uint64_t v) {
    a->store(v, std::memory_order_relaxed);
}
THP_SHM_INLINE void thp_shm_store_u64_release(THP_SHM_ATOMIC_U64* a, uint64_t v) {
    a->store(v, std::memory_order_release);
}
THP_SHM_INLINE uint32_t thp_shm_load_u32_relaxed(const THP_SHM_ATOMIC_U32* a) {
    return a->load(std::memory_order_relaxed);
}
THP_SHM_INLINE void thp_shm_store_u32_relaxed(THP_SHM_ATOMIC_U32* a, uint32_t v) {
    a->store(v, std::memory_order_relaxed);
}
THP_SHM_INLINE bool thp_shm_cas_u32_acq_rel(THP_SHM_ATOMIC_U32* a, uint32_t expected,
                                           uint32_t desired) {
    return a->compare_exchange_strong(expected, desired, std::memory_order_acq_rel,
                                      std::memory_order_relaxed);
}
THP_SHM_INLINE void thp_shm_fence_seq_cst(void) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
#else
THP_SHM_INLINE uint64_t thp_shm_load_u64_relaxed(const THP_SHM_ATOMIC_U64* a) {
    return atomic_load_explicit((THP_SHM_ATOMIC_U64*)a, memory_order_relaxed);
}
THP_SHM_INLINE uint64_t thp_shm_load_u64_acquire(const THP_SHM_ATOMIC_U64* a) {
    return atomic_load_explicit((THP_SHM_ATOMIC_U64*)a, memory_order_acquire);
}
THP_SHM_INLINE void thp_shm_store_u64_relaxed(THP_SHM_ATOMIC_U64* a, uint64_t v) {
    atomic_store_explicit(a, v, memory_order_relaxed);
}
THP_SHM_INLINE void thp_shm_store_u64_release(THP_SHM_ATOMIC_U64* a, uint64_t v) {
    atomic_store_explicit(a, v, memory_order_release);
}
THP_SHM_INLINE uint32_t thp_shm_load_u32_relaxed(const THP_SHM_ATOMIC_U32* a) {
    return atomic_load_explicit((THP_SHM_ATOMIC_U32*)a, memory_order_relaxed);
}
THP_SHM_INLINE void thp_shm_store_u32_relaxed(THP_SHM_ATOMIC_U32* a, uint32_t v) {
    atomic_store_explicit(a, v, memory_order_relaxed);
}
THP_SHM_INLINE bool thp_shm_cas_u32_acq_rel(THP_SHM_ATOMIC_U32* a, uint32_t expected,
                                           uint32_t desired) {
    return atomic_compare_exchange_strong_explicit(a, &expected, desired, memory_order_acq_rel,
                                                   memory_order_relaxed);
}
THP_SHM_INLINE void thp_shm_fence_seq_cst(void) {
    atomic_thread_fence(memory_order_seq_cst);
}
#endif

/* =========================================================================
 * Inline Lock-Free Producer Helpers
 * ========================================================================= */

/**
 * Initialize a freshly mapped ThpShmRing in-place before publishing to consumer.
 */
THP_SHM_INLINE void thp_shm_ring_init(struct ThpShmRing* ring, uint32_t target_rate_hz,
                                     uint32_t max_x, uint32_t max_y, uint32_t generation) {
    if (!ring) {
        return;
    }
    memset((void*)ring, 0, sizeof(*ring));
    ring->header.magic = THP_SHM_MAGIC;
    ring->header.version = THP_SHM_VERSION;
    ring->header.capacity = THP_SHM_CAP;
    ring->header.slot_bytes = (uint32_t)sizeof(struct ThpShmSlot);
    ring->header.generation = generation;
    ring->header.target_rate_hz = target_rate_hz;
    ring->header.max_x = max_x;
    ring->header.max_y = max_y;
    ring->header.flags = THP_SHM_HEADER_FLAG_ACTIVE;
    ring->header.active_profile = THP_SHM_PROFILE_BALANCED;

    thp_shm_store_u64_relaxed(&ring->header.write_seq, 0);
    thp_shm_store_u64_relaxed(&ring->header.drop_count, 0);
    thp_shm_store_u64_relaxed(&ring->header.read_seq, 0);
    thp_shm_store_u32_relaxed(&ring->header.consumer_sleeping, 0);
    thp_shm_store_u32_relaxed(&ring->header.consumer_attached, 0);
    thp_shm_store_u64_relaxed(&ring->header.consumer_heartbeat_ns, 0);
    thp_shm_fence_seq_cst();
}

/**
 * Lock-free SPSC producer push.
 *
 * Returns true if the frame was published, or false if the ring is full
 * (in which case header.drop_count is incremented).
 */
THP_SHM_INLINE bool thp_shm_ring_try_push(struct ThpShmRing* ring, uint64_t ts_ns, uint16_t flags,
                                         uint16_t sub_step, const struct ThpShmPoint* points,
                                         uint16_t count) {
    if (!ring) {
        return false;
    }

    const uint64_t w = thp_shm_load_u64_relaxed(&ring->header.write_seq);
    const uint64_t r = thp_shm_load_u64_acquire(&ring->header.read_seq);
    const uint64_t limit = ((flags & THP_SHM_SLOT_FLAG_URGENT_EDGE) != 0u)
                                   ? (uint64_t)THP_SHM_CAP
                                   : (uint64_t)(THP_SHM_CAP - THP_SHM_URGENT_RESERVE);
    if ((w - r) >= limit) {
        const uint64_t drops = thp_shm_load_u64_relaxed(&ring->header.drop_count);
        thp_shm_store_u64_relaxed(&ring->header.drop_count, drops + 1u);
        return false;
    }

    const uint16_t clamped_count =
            (count > (uint16_t)THP_SHM_MAX_POINTS) ? (uint16_t)THP_SHM_MAX_POINTS : count;
    struct ThpShmSlot* slot = &ring->slots[(size_t)(w & (uint64_t)THP_SHM_MASK)];

    slot->ts_ns = ts_ns;
    slot->count = clamped_count;
    slot->flags = flags;
    slot->sub_step = sub_step;
    slot->reserved = 0;

    if (clamped_count > 0 && points != NULL) {
        memcpy(slot->points, points, (size_t)clamped_count * sizeof(struct ThpShmPoint));
    }

    const uint64_t next_seq = w + 1u;
    thp_shm_store_u64_release(&slot->seq, next_seq);
    thp_shm_store_u64_release(&ring->header.write_seq, next_seq);
    return true;
}

/**
 * Wake-coalescing check for producer after a successful push.
 *
 * Uses a SeqCst fence paired with the consumer's sleep-preparation fence to
 * prevent lost wakeups. Atomically transitions `consumer_sleeping` from 1 -> 0
 * so a burst of pushes emits at most one wakeup signal while the consumer is
 * waking up.
 */
THP_SHM_INLINE bool thp_shm_ring_should_wake_consumer(struct ThpShmRing* ring) {
    if (!ring) {
        return false;
    }
    thp_shm_fence_seq_cst();
    if (thp_shm_load_u32_relaxed(&ring->header.consumer_sleeping) == 0u) {
        return false;
    }
    return thp_shm_cas_u32_acq_rel(&ring->header.consumer_sleeping, 1u, 0u);
}

/**
 * Convenience helper: push a frame and report whether the consumer should be woken.
 */
THP_SHM_INLINE bool thp_shm_ring_push_and_check_wake(struct ThpShmRing* ring, uint64_t ts_ns,
                                                    uint16_t flags, uint16_t sub_step,
                                                    const struct ThpShmPoint* points,
                                                    uint16_t count, bool* out_should_wake) {
    const bool pushed = thp_shm_ring_try_push(ring, ts_ns, flags, sub_step, points, count);
    if (out_should_wake != NULL) {
        *out_should_wake = pushed ? thp_shm_ring_should_wake_consumer(ring) : false;
    }
    return pushed;
}

#endif /* THP_SHM_RING_H_ */
