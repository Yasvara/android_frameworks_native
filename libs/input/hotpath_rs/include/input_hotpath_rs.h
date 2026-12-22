#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Flat NEON128 ConsumeTime Map (replaces std::unordered_map<uint32_t, int64_t>)
// ---------------------------------------------------------------------------
typedef struct InputConsumeTimeMap InputConsumeTimeMap;

typedef struct InputConsumeTimeEntry {
    uint32_t seq;
    uint32_t _pad;
    int64_t consume_time_ns;
} InputConsumeTimeEntry;

InputConsumeTimeMap* input_rs_consume_times_new(void);
void input_rs_consume_times_free(InputConsumeTimeMap* ptr);
bool input_rs_consume_times_insert(InputConsumeTimeMap* ptr, uint32_t seq, int64_t consume_time_ns);
bool input_rs_consume_times_get(const InputConsumeTimeMap* ptr, uint32_t seq,
                                int64_t* out_consume_time_ns);
bool input_rs_consume_times_remove(InputConsumeTimeMap* ptr, uint32_t seq);
size_t input_rs_consume_times_len(const InputConsumeTimeMap* ptr);
size_t input_rs_consume_times_export(const InputConsumeTimeMap* ptr, InputConsumeTimeEntry* out_ptr,
                                     size_t max_len);

// ---------------------------------------------------------------------------
// Flat NEON128 SeqChain Table (replaces O(N^2) vector erase on batched finish)
// ---------------------------------------------------------------------------
typedef struct InputSeqChainTable InputSeqChainTable;

typedef struct InputSeqChainEntry {
    uint32_t seq;
    uint32_t chain;
} InputSeqChainEntry;

InputSeqChainTable* input_rs_seq_chains_new(void);
void input_rs_seq_chains_free(InputSeqChainTable* ptr);
void input_rs_seq_chains_push(InputSeqChainTable* ptr, uint32_t seq, uint32_t chain);
size_t input_rs_seq_chains_len(const InputSeqChainTable* ptr);
size_t input_rs_seq_chains_pop_chain(InputSeqChainTable* ptr, uint32_t head_seq, uint32_t* out_ptr,
                                     size_t max_len);
size_t input_rs_seq_chains_export(const InputSeqChainTable* ptr, InputSeqChainEntry* out_ptr,
                                  size_t max_len);

// ---------------------------------------------------------------------------
// NEON128 Batch Timestamp Split & Multi-Pointer Touch Resampling (0 SVE/SVE2)
// ---------------------------------------------------------------------------
int64_t input_rs_find_sample_no_later_than(const int64_t* timestamps_ptr, size_t len,
                                           int64_t target_time_ns);
bool input_rs_compute_resample_alpha(int64_t current_time_ns, int64_t other_time_ns,
                                     int64_t sample_time_ns, bool is_future, int64_t min_delta_ns,
                                     int64_t max_delta_ns, int64_t max_prediction_ns,
                                     int64_t* out_sample_time_ns, float* out_alpha);
void input_rs_resample_xy_batch(const float* cur_xy_ptr, const float* other_xy_ptr,
                                float* out_xy_ptr, size_t pointer_count, float alpha);

#ifdef __cplusplus
}
#endif
