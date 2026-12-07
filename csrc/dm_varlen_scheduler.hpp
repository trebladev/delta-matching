/******************************************************************************
 * Route-A Block-Aligned Varlen Dynamic Persistent Tile Scheduler (Hopper SM90)
 *
 * Adapted from FlashAttention-3's VarlenDynamicPersistentTileScheduler with
 * unconditional seqlens_actual lookup so:
 *   - Q-tile count (fwd) = ceil_div(seqlens_actual[b], kBlockM)
 *   - K-tile count (bwd) = ceil_div(seqlens_actual[b], kBlockN)
 *   - seqlens_actual[b] == 0 yields 0 tiles cleanly regardless of max_seqlen.
 ******************************************************************************/
#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>
#include "cute/tensor.hpp"
#include "tile_scheduler.hpp"
#include "named_barrier.hpp"

namespace flash {

// Compute power-of-2 L2 swizzle factor in [1, max_units] keeping working set <= l2_bytes.
inline int dm_l2_swizzle_pow2(int64_t bytes_per_unit, int max_units, int64_t l2_bytes = 32LL * 1024 * 1024) {
    if (max_units <= 1) { return 1; }
    if (bytes_per_unit <= 0 || bytes_per_unit >= l2_bytes) { return 1; }
    int64_t const fit = l2_bytes / bytes_per_unit;
    int sw = 1;
    while ((sw << 1) <= fit && (sw << 1) <= max_units) { sw <<= 1; }
    return sw;
}

// Compute query-head L2 swizzle for kernels sharing per-KV-head tensors (Fwd K/V, Pass 2 Kt, Pass 0 K/V).
inline int dm_l2_kv_head_swizzle(int64_t bytes_per_kv_head, int num_heads, int num_heads_k, int64_t l2_bytes = 32LL * 1024 * 1024) {
    int const n_rep = num_heads_k > 0 ? (num_heads / num_heads_k) : 1;
    int const kv_sw = dm_l2_swizzle_pow2(bytes_per_kv_head, num_heads_k, l2_bytes);
    int const sw = kv_sw * n_rep;
    return sw < num_heads ? sw : num_heads;
}

template <
    int kBlock,
    int NumMmaThreads = 2 * cutlass::NumThreadsPerWarpGroup,
    int NumProducerThreads = cutlass::NumThreadsPerWarp,
    bool WarpSpecialized = true,
    bool LPT = false,
    bool IsBwd = false
>
class DMVarlenDynamicPersistentTileScheduler {
    static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
    static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
    using SharedStorage = int4;

protected:
    SharedStorage* const work_info_smem;

public:
    struct Params {
        int num_head;
        int num_batch;
        int qhead_per_khead;
        int swizzle;
        int* const tile_count_semaphore;
        int const* const seqlens_actual;
        int2 const* const fwd_map;
        int const* const num_valid_m_ptr;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        assert(args.tile_count_semaphore != nullptr);
        assert(args.seqused != nullptr);
        int const num_heads_k = args.qhead_per_khead > 0 ? (args.num_head / args.qhead_per_khead) : args.num_head;
        int64_t const bytes_per_kv_head =
            int64_t(args.seqlen_k) * int64_t(args.headdim + args.headdim_v) * int64_t(args.element_size);
        int const swizzle = dm_l2_kv_head_swizzle(bytes_per_kv_head, args.num_head, num_heads_k, 16LL * 1024 * 1024);
        return {
            args.num_head,
            args.num_batch,
            args.qhead_per_khead,
            swizzle,
            args.tile_count_semaphore,
            args.seqused,
            reinterpret_cast<int2 const*>(args.varlen_batch_idx_ptr),
            args.num_m_blocks_ptr
        };
    }

    static dim3
    get_grid_shape(Params const& /*params*/, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx, block, bidh, bidb;

        CUTLASS_DEVICE
        bool is_valid(Params const& params) const {
            return bidb < params.num_batch;
        }

        CUTLASS_DEVICE
        auto get_block_coord(Params const& /*params*/) const {
            if constexpr (IsBwd) {
                return cute::make_tuple(int32_t(block), int32_t(bidh), int32_t(bidb));
            } else {
                return cute::make_tuple(int32_t(block), int32_t(bidh), int32_t(bidb), int32_t(0));
            }
        }
    };

    CUTLASS_DEVICE
    explicit DMVarlenDynamicPersistentTileScheduler(SharedStorage* const smem_scheduler)
        : work_info_smem(smem_scheduler) {}

    CUTLASS_DEVICE
    WorkTileInfo
    tile_idx_to_work_tile(Params const& params, int next_tile_idx, WorkTileInfo const& current_work) const {
        if (params.fwd_map != nullptr && params.num_valid_m_ptr != nullptr) {
            int const num_valid_m = *params.num_valid_m_ptr;
            if (num_valid_m <= 0 || next_tile_idx >= num_valid_m * params.num_head) {
                return {next_tile_idx, 0, 0, params.num_batch};
            }
            int const nheads_in_l2 = params.swizzle;
            int const mh_in_l2 = nheads_in_l2 * num_valid_m;
            int const section_idx = next_tile_idx / mh_in_l2;
            int const l2_mod = next_tile_idx - section_idx * mh_in_l2;
            int const nheads_rem = params.num_head - section_idx * nheads_in_l2;
            int const nheads_sec = nheads_in_l2 <= nheads_rem ? nheads_in_l2 : nheads_rem;
            int const r = l2_mod / nheads_sec;
            int const bidh = section_idx * nheads_in_l2 + (l2_mod - r * nheads_sec);
            int2 const tm = params.fwd_map[r];
            return {next_tile_idx, tm.y, bidh, tm.x};
        }
        if (params.num_batch == 1) {
            int const actual = params.seqlens_actual[0];
            int const num_blocks = actual > 0 ? cute::ceil_div(actual, kBlock) : 0;
            if (num_blocks <= 0 || next_tile_idx >= num_blocks * params.num_head) {
                return {next_tile_idx, 0, 0, 1};
            }
            int const nheads_in_l2 = params.swizzle;
            int const mh_in_l2 = nheads_in_l2 * num_blocks;
            int const section_idx = next_tile_idx / mh_in_l2;
            int const l2_mod = next_tile_idx - section_idx * mh_in_l2;
            int const nheads_rem = params.num_head - section_idx * nheads_in_l2;
            int const nheads_sec = nheads_in_l2 <= nheads_rem ? nheads_in_l2 : nheads_rem;
            int block = l2_mod / nheads_sec;
            int const bidh = section_idx * nheads_in_l2 + (l2_mod - block * nheads_sec);
            if constexpr (LPT && !IsBwd) {
                block = num_blocks - 1 - block;
            }
            return {next_tile_idx, block, bidh, 0};
        }
        int const lane = threadIdx.x % cutlass::NumThreadsPerWarp;
        auto get_num_blocks = [&](int bidb_start) {
            int const batch_idx = lane + bidb_start;
            if (batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1) {
                int const actual = params.seqlens_actual[batch_idx];
                return actual > 0 ? cute::ceil_div(actual, kBlock) : 0;
            }
            return 0;
        };

        int num_blocks = get_num_blocks(current_work.bidb);
        int num_blocks_cum = warp_prefix_sum(num_blocks);
        int blocks_in_group = __shfl_sync(0xffffffff, num_blocks_cum, cutlass::NumThreadsPerWarp - 1);
        int group_end_tile = current_work.tile_idx + blocks_in_group * params.num_head;
        int bidb = current_work.bidb;

        while (group_end_tile <= next_tile_idx) {
            bidb += cutlass::NumThreadsPerWarp - 1;
            if (bidb >= params.num_batch) {
                return {next_tile_idx, 0, 0, params.num_batch};
            }
            num_blocks = get_num_blocks(bidb);
            num_blocks_cum = warp_prefix_sum(num_blocks);
            blocks_in_group = __shfl_sync(0xffffffff, num_blocks_cum, cutlass::NumThreadsPerWarp - 1);
            group_end_tile += blocks_in_group * params.num_head;
        }

        int group_start_tile = group_end_tile - blocks_in_group * params.num_head;
        int const batch_idx_in_group = __popc(__ballot_sync(
            0xffffffff, group_start_tile + num_blocks_cum * params.num_head <= next_tile_idx));
        bidb += batch_idx_in_group;
        num_blocks = __shfl_sync(0xffffffff, num_blocks, batch_idx_in_group);
        group_start_tile += (batch_idx_in_group == 0
            ? 0
            : __shfl_sync(0xffffffff, num_blocks_cum, batch_idx_in_group - 1)) * params.num_head;

        int const mh_block = next_tile_idx - group_start_tile;
        int block, bidh;
        if constexpr (LPT) {
            // Long-context per-sequence fallback: keep 1 KV head per L2 section to avoid thrashing L2 across long seqs.
            int const nheads_in_l2 = params.qhead_per_khead;
            int const mh_in_l2 = nheads_in_l2 * num_blocks;
            int const section_idx = mh_block / mh_in_l2;
            int const l2_mod = mh_block - section_idx * mh_in_l2;
            int const nheads_rem = params.num_head - section_idx * nheads_in_l2;
            int const nheads_sec = nheads_in_l2 <= nheads_rem ? nheads_in_l2 : nheads_rem;
            block = l2_mod / nheads_sec;
            int const bidh_res = l2_mod - block * nheads_sec;
            bidh = section_idx * nheads_in_l2 + bidh_res;
            if constexpr (!IsBwd) {
                // Causal fwd: larger m_block has more KV work, schedule descending.
                block = num_blocks - 1 - block;
            }
            // Causal bwd: smaller n_block has more Q work, schedule ascending (block as-is).
        } else {
            bidh = mh_block / num_blocks;
            block = mh_block - bidh * num_blocks;
        }
        return {group_start_tile, block, bidh, bidb};
    }

    template <bool IsProducerWarp = false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        if constexpr (IsProducerWarp) {
            WorkTileInfo work_info = tile_idx_to_work_tile(params, int(blockIdx.x), {0, 0, 0, 0});
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1);
            return work_info;
        } else {
            return get_next_work<false>(params, {0, 0, 0, 0});
        }
    }

    CUTLASS_DEVICE
    void init_consumer() const {}

    CUTLASS_DEVICE
    void prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
        if (threadIdx.x % NumProducerThreads == 0) {
            current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
        }
    }

    template <bool IsProducerWarp = false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        if constexpr (IsProducerWarp) {
            int const new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0);
            WorkTileInfo work_info = {
                __shfl_sync(0xffffffff, current_work.tile_idx, 1),
                current_work.block, current_work.bidh, current_work.bidb
            };
            work_info = tile_idx_to_work_tile(params, new_tile_idx, work_info);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0);
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1);
            return work_info;
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1);
            int4 const w = *work_info_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0);
            return WorkTileInfo{w.x, w.y, w.z, w.w};
        }
    }
};

// Locate the unique sequence b in [0, num_seqs) such that
//   cu_seqlens_padded[b] <= pos < cu_seqlens_padded[b + 1],
// handling consecutive zero-length sequences cleanly (rightmost b with cu[b] <= pos).
CUTLASS_DEVICE
int dm_varlen_locate_seq(int const* __restrict__ cu_seqlens_padded, int num_seqs, int pos) {
    int lo = 0;
    int hi = num_seqs;
    while (lo + 1 < hi) {
        int const mid = (lo + hi) >> 1;
        if (cu_seqlens_padded[mid] <= pos) { lo = mid; } else { hi = mid; }
    }
    return lo;
}

// Compact varlen dS8/psi tile counts and row offsets for ALIGN=128 sequences.
// Causal mode stores only the lower triangle (~2x smaller workspace):
//   - D=128 (kBM=64, kBN=128): row mb has (mb/2 + 1) tiles -> per-seq sum = padded^2/16384 + padded/128
//   - D=256 (kBM=64, kBN=64):  row mb has (mb + 1) tiles   -> per-seq sum = padded^2/8192  + padded/128
template <int kBM, int kBN, bool Is_causal>
CUTLASS_HOST_DEVICE
int64_t dm_varlen_ds_tiles_prefix(int64_t padded_sq_prefix, int64_t padded_tok_prefix) {
    if constexpr (Is_causal) {
        return padded_sq_prefix / (int64_t(2) * kBM * kBN) + padded_tok_prefix / 128;
    } else {
        return padded_sq_prefix / (int64_t(kBM) * kBN);
    }
}

template <int kBM, int kBN, bool Is_causal>
CUTLASS_HOST_DEVICE
int64_t dm_varlen_ds_row_offset(int mb, int nbn_seq) {
    if constexpr (Is_causal) {
        if constexpr (kBN == 2 * kBM) {
            int64_t const k = mb >> 1;
            int64_t const r = mb & 1;
            return (k + r) * (k + 1);
        } else {
            return int64_t(mb) * (mb + 1) / 2;
        }
    } else {
        return int64_t(mb) * nbn_seq;
    }
}

struct DML2SwizzleParams {
    int num_block;
    int num_head;
    int swizzle;
    int num_sec_full;
    cutlass::FastDivmod sec_divmod;
    cutlass::FastDivmod swizzle_divmod;
    cutlass::FastDivmod swizzle_rem_divmod;
};

inline DML2SwizzleParams dm_make_l2_swizzle(int num_block, int num_head, int swizzle) {
    if (swizzle < 1) { swizzle = 1; }
    if (swizzle > num_head) { swizzle = num_head; }
    int const num_sec_full = num_head / swizzle;
    int const rem = num_head % swizzle;
    return {
        num_block,
        num_head,
        swizzle,
        num_sec_full,
        cutlass::FastDivmod(swizzle * num_block),
        cutlass::FastDivmod(swizzle),
        cutlass::FastDivmod(rem > 0 ? rem : 1),
    };
}

CUTLASS_DEVICE
void dm_decode_l2_swizzle(DML2SwizzleParams const& p, int tile_idx, int& r, int& bidh) {
    int l2_mod = 0;
    int const sec = p.sec_divmod.divmod(l2_mod, tile_idx);
    int h_in_sec = 0;
    if (sec < p.num_sec_full) {
        r = p.swizzle_divmod.divmod(h_in_sec, l2_mod);
    } else {
        r = p.swizzle_rem_divmod.divmod(h_in_sec, l2_mod);
    }
    bidh = sec * p.swizzle + h_in_sec;
}

static constexpr int kDMMaxSortTiles = 4096;

// In-CTA bitonic sort ascending on s[0..P-1] where P is a power of 2 <= kDMMaxSortTiles.
CUTLASS_DEVICE
void dm_block_bitonic_sort_u32(uint32_t* s, int P, int tid) {
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < (P >> 1); idx += 256) {
                int const i = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
                int const ixj = i | j;
                uint32_t const a = s[i];
                uint32_t const b = s[ixj];
                bool const asc = (i & k) == 0;
                if (asc ? (a > b) : (a < b)) {
                    s[i] = b;
                    s[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

CUTLASS_DEVICE
int dm_next_pow2(int n) {
    int p = 1;
    while (p < n) { p <<= 1; }
    return p;
}

// 1-CTA GPU builder for varlen Forward: builds compact globally LPT-sorted fwd_map[0..total_valid-1]
// of {seq_idx, m_block} across all sequences and writes total_valid to *num_valid_m_ptr (zero host sync).
template <int kBlockM, bool Is_causal>
__global__ void __launch_bounds__(256, 1)
dm_build_fwd_tile_map_kernel(
    int const* __restrict__ cu_seqlens_padded,
    int const* __restrict__ seqlens_actual,
    int num_seqs,
    int total_p128,
    int2* __restrict__ fwd_map,
    int* __restrict__ num_valid_m_ptr
) {
    __shared__ uint32_t s[kDMMaxSortTiles];
    __shared__ int valid_cnt;
    int const tid = int(threadIdx.x);
    if (tid == 0) { valid_cnt = 0; }
    __syncthreads();
    if (fwd_map == nullptr || total_p128 <= 0 || total_p128 > kDMMaxSortTiles) {
        if (tid == 0 && num_valid_m_ptr != nullptr) { *num_valid_m_ptr = 0; }
        return;
    }
    int const P = dm_next_pow2(total_p128);
    int local_valid = 0;
    for (int idx = tid; idx < P; idx += 256) {
        uint32_t kv = 0xFFFFFFFFu;
        if (idx < total_p128) {
            int const pos = idx * 128;
            int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
            int const start = cu_seqlens_padded[b];
            int const local_m = (pos - start) / 128;
            int const actual = seqlens_actual[b];
            int const n_m = actual > 0 ? ((actual + kBlockM - 1) / kBlockM) : 0;
            if (local_m < n_m) {
                int const key_end = Is_causal ? min((local_m + 1) * kBlockM, actual) : actual;
                int const work = (key_end + 63) / 64;
                uint32_t const inv_work = 65535u - uint32_t(work < 65535 ? work : 65535);
                kv = (inv_work << 16) | uint32_t(idx);
                ++local_valid;
            }
        }
        s[idx] = kv;
    }
    if (local_valid > 0) { atomicAdd(&valid_cnt, local_valid); }
    __syncthreads();
    if (P > 1) { dm_block_bitonic_sort_u32(s, P, tid); }
    int const total_valid = valid_cnt;
    if (tid == 0 && num_valid_m_ptr != nullptr) { *num_valid_m_ptr = total_valid; }
    for (int r = tid; r < total_valid; r += 256) {
        int const g = int(s[r] & 0xFFFFu);
        int const pos = g * 128;
        int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
        int const local_m = (pos - cu_seqlens_padded[b]) / 128;
        fwd_map[r] = make_int2(b, local_m);
    }
}

// 2-CTA GPU builder for varlen backward Pass 1 (CTA 0: nb_map) and Pass 2 (CTA 1: mb_map).
// Sorts global tiles descending by causal/full work (ties: seq_idx asc, local block asc).
// For D=256 (kBlockN == 64), Pass 2 uses 2-WG 128-row CTA pairs {b, local_mb0} (total_mb == total_padded/128).
template <int kBlockN, bool Is_causal>
__global__ void __launch_bounds__(256, 1)
dm_build_bwd_tile_maps_kernel(
    int const* __restrict__ cu_seqlens_padded,
    int const* __restrict__ seqlens_actual,
    int num_seqs,
    int total_nb,
    int total_mb,
    int2* __restrict__ nb_map,
    int2* __restrict__ mb_map
) {
    __shared__ uint32_t s[kDMMaxSortTiles];
    int const tid = int(threadIdx.x);
    if (blockIdx.x == 0) {
        if (nb_map == nullptr || total_nb <= 0 || total_nb > kDMMaxSortTiles) { return; }
        int const P = dm_next_pow2(total_nb);
        for (int idx = tid; idx < P; idx += 256) {
            if (idx < total_nb) {
                int const pos = idx * kBlockN;
                int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
                int const local_nb = (pos - cu_seqlens_padded[b]) / kBlockN;
                int const actual = seqlens_actual[b];
                int work = 0;
                if (local_nb * kBlockN < actual) {
                    int const nbm_act = (actual + 63) / 64;
                    int const m_min = Is_causal ? ((local_nb * kBlockN) / 64) : 0;
                    work = nbm_act > m_min ? (nbm_act - m_min) : 0;
                }
                uint32_t const inv_work = 65535u - uint32_t(work < 65535 ? work : 65535);
                s[idx] = (inv_work << 16) | uint32_t(idx);
            } else {
                s[idx] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
        if (P > 1) { dm_block_bitonic_sort_u32(s, P, tid); }
        for (int r = tid; r < total_nb; r += 256) {
            int const g = int(s[r] & 0xFFFFu);
            int const pos = g * kBlockN;
            int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
            int local_nb = (pos - cu_seqlens_padded[b]) / kBlockN;
            if (local_nb * kBlockN >= seqlens_actual[b]) { local_nb = -1; }
            nb_map[r] = make_int2(b, local_nb);
        }
    } else {
        if (mb_map == nullptr || total_mb <= 0 || total_mb > kDMMaxSortTiles) { return; }
        constexpr int kP2Rows = (kBlockN == 64) ? 128 : 64;
        int const P = dm_next_pow2(total_mb);
        for (int idx = tid; idx < P; idx += 256) {
            if (idx < total_mb) {
                int const pos = idx * kP2Rows;
                int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
                int const local_mb0 = (pos - cu_seqlens_padded[b]) / 64;
                int const actual = seqlens_actual[b];
                int work = 0;
                if (local_mb0 * 64 < actual) {
                    int const nbn_act = (actual + kBlockN - 1) / kBlockN;
                    if constexpr (kP2Rows == 128) {
                        int const mb_last = ((local_mb0 + 1) * 64 < actual) ? (local_mb0 + 1) : local_mb0;
                        work = Is_causal ? min(mb_last + 1, nbn_act) : nbn_act;
                    } else {
                        work = Is_causal ? min(((local_mb0 + 1) * 64 - 1) / kBlockN + 1, nbn_act) : nbn_act;
                    }
                }
                uint32_t const inv_work = 65535u - uint32_t(work < 65535 ? work : 65535);
                s[idx] = (inv_work << 16) | uint32_t(idx);
            } else {
                s[idx] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
        if (P > 1) { dm_block_bitonic_sort_u32(s, P, tid); }
        for (int r = tid; r < total_mb; r += 256) {
            int const g = int(s[r] & 0xFFFFu);
            int const pos = g * kP2Rows;
            int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
            int const local_mb0 = (pos - cu_seqlens_padded[b]) / 64;
            mb_map[r] = make_int2(b, local_mb0);
        }
    }
}

// 2-CTA GPU builder for varlen D=128 Pass 0: CTA 0 builds compact LPT map4 (kNWG=4), CTA 1 builds map2 (kNWG=2).
template <bool Is_causal>
__global__ void __launch_bounds__(256, 1)
dm_build_p0_d128_tile_maps_kernel(
    int const* __restrict__ cu_seqlens_padded,
    int const* __restrict__ seqlens_actual,
    int num_seqs,
    int total_p128,
    int max_p4,
    int max_p2,
    int2* __restrict__ map4,
    int2* __restrict__ map2
) {
    __shared__ uint32_t s[kDMMaxSortTiles];
    int const tid = int(threadIdx.x);
    if (total_p128 <= 0 || total_p128 > kDMMaxSortTiles) { return; }
    int const P = dm_next_pow2(total_p128);
    if (blockIdx.x == 0) {
        if (map4 == nullptr || max_p4 <= 0) { return; }
        for (int idx = tid; idx < P; idx += 256) {
            uint32_t kv = 0xFFFFFFFFu;
            if (idx < total_p128) {
                int const pos = idx * 128;
                int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
                int const start = cu_seqlens_padded[b];
                int const padded_len = cu_seqlens_padded[b + 1] - start;
                int const local = pos - start;
                if ((local & 255) == 0 && local + 256 <= padded_len) {
                    int const actual = seqlens_actual[b];
                    int const key_end = Is_causal ? min(local + 256, actual) : actual;
                    int const nst = (key_end + 127) / 128;
                    int const work = nst > 0 ? nst : 1;
                    uint32_t const inv_work = 65535u - uint32_t(work < 65535 ? work : 65535);
                    kv = (inv_work << 16) | uint32_t(idx);
                }
            }
            s[idx] = kv;
        }
        __syncthreads();
        if (P > 1) { dm_block_bitonic_sort_u32(s, P, tid); }
        for (int r = tid; r < max_p4; r += 256) {
            uint32_t const kv = s[r];
            if (kv == 0xFFFFFFFFu) {
                map4[r] = make_int2(-1, -1);
            } else {
                int const g = int(kv & 0xFFFFu);
                int const pos = g * 128;
                int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
                int const p = (pos - cu_seqlens_padded[b]) / 256;
                map4[r] = make_int2(b, p);
            }
        }
    } else {
        if (map2 == nullptr || max_p2 <= 0) { return; }
        for (int idx = tid; idx < P; idx += 256) {
            uint32_t kv = 0xFFFFFFFFu;
            if (idx < total_p128) {
                int const pos = idx * 128;
                int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
                int const start = cu_seqlens_padded[b];
                int const padded_len = cu_seqlens_padded[b + 1] - start;
                int const local = pos - start;
                if ((local & ~255) + 256 > padded_len) {
                    int const actual = seqlens_actual[b];
                    int const key_end = Is_causal ? min(local + 128, actual) : actual;
                    int const nst = (key_end + 127) / 128;
                    int const work = nst > 0 ? nst : 1;
                    uint32_t const inv_work = 65535u - uint32_t(work < 65535 ? work : 65535);
                    kv = (inv_work << 16) | uint32_t(idx);
                }
            }
            s[idx] = kv;
        }
        __syncthreads();
        if (P > 1) { dm_block_bitonic_sort_u32(s, P, tid); }
        for (int r = tid; r < max_p2; r += 256) {
            uint32_t const kv = s[r];
            if (kv == 0xFFFFFFFFu) {
                map2[r] = make_int2(-1, -1);
            } else {
                int const g = int(kv & 0xFFFFu);
                int const pos = g * 128;
                int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
                int const p = (pos - cu_seqlens_padded[b]) / 128;
                map2[r] = make_int2(b, p);
            }
        }
    }
}

// 1-CTA GPU builder for varlen D=256 Pass 0 (DeltaV4, kGroupN=256): compact LPT map[max_g].
template <bool Is_causal>
__global__ void __launch_bounds__(256, 1)
dm_build_p0_d256_tile_map_kernel(
    int const* __restrict__ cu_seqlens_padded,
    int const* __restrict__ seqlens_actual,
    int num_seqs,
    int ngroups_128,
    int max_g,
    int2* __restrict__ map_g
) {
    __shared__ uint32_t s[kDMMaxSortTiles];
    int const tid = int(threadIdx.x);
    if (map_g == nullptr || ngroups_128 <= 0 || ngroups_128 > kDMMaxSortTiles || max_g <= 0) { return; }
    int const P = dm_next_pow2(ngroups_128);
    for (int idx = tid; idx < P; idx += 256) {
        uint32_t kv = 0xFFFFFFFFu;
        if (idx < ngroups_128) {
            int const pos = idx * 128;
            int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
            int const start = cu_seqlens_padded[b];
            int const local_128 = (pos - start) / 128;
            int const actual = seqlens_actual[b];
            if ((local_128 & 1) == 0 && local_128 * 128 < actual) {
                int const nbm_seq = (actual + 63) / 64;
                int const m_min = Is_causal ? (local_128 * 2) : 0;
                int const work = nbm_seq - m_min;
                if (work > 0) {
                    uint32_t const inv_work = 65535u - uint32_t(work < 65535 ? work : 65535);
                    kv = (inv_work << 16) | uint32_t(idx);
                }
            }
        }
        s[idx] = kv;
    }
    __syncthreads();
    if (P > 1) { dm_block_bitonic_sort_u32(s, P, tid); }
    for (int r = tid; r < max_g; r += 256) {
        uint32_t const kv = s[r];
        if (kv == 0xFFFFFFFFu) {
            map_g[r] = make_int2(-1, -1);
        } else {
            int const g = int(kv & 0xFFFFu);
            int const pos = g * 128;
            int const b = dm_varlen_locate_seq(cu_seqlens_padded, num_seqs, pos);
            int const group = (pos - cu_seqlens_padded[b]) / 256;
            map_g[r] = make_int2(b, group);
        }
    }
}

// Single-tile (non-persistent) varlen backward scheduler with L2 head swizzle + global LPT tile map.
// Eliminates persistent smem_k/v vs epilogue smem_dk/dv union races and needs no
// tile_count_semaphore memset or host sync (100% CUDA-Graph compatible).
// 1-D grid: (total_padded / kBlockN * num_head, 1, 1).
// Outer: L2 head sections of size `swizzle` (keeping active Q/dO/Qt/dOt <= 32 MB in L2);
// Middle: globally LPT-sorted key block rank r (longest causal work first across all sequences);
// Inner: heads within the L2 section (sharing KV heads and finishing in parallel).
template <int kBlockN, bool Is_causal>
class DMVarlenSingleTileBwdScheduler {
public:
    using SharedStorage = int;

    struct Params {
        int total_tiles;
        DML2SwizzleParams l2;
        int num_batch;
        int const* cu_seqlens;
        int const* seqused;
        int2 const* tile_map;   // Optional [num_block] {bidb, local_nb} in global LPT order
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        assert(args.cu_seqlens != nullptr);
        assert(args.seqused != nullptr);
        // Q, dO, Qt, dOt are 4 FP8 tensors per query head -> 4 * total_padded * D bytes/head.
        // Budget 24 MB of H200's 50 MB L2 for Q/dO/Qt/dOt (keeps swizzle=4 at 8k and avoids swizzle=1 at 32k).
        int64_t const bytes_per_head = 4LL * int64_t(args.seqlen_k) * int64_t(args.headdim);
        int const swizzle = dm_l2_swizzle_pow2(bytes_per_head, args.num_head, 24LL * 1024 * 1024);
        return {
            args.num_blocks * args.num_head,
            dm_make_l2_swizzle(args.num_blocks, args.num_head, swizzle),
            args.num_batch,
            args.cu_seqlens,
            args.seqused,
            reinterpret_cast<int2 const*>(args.varlen_batch_idx_ptr)
        };
    }

    static dim3
    get_grid_shape(Params const& params, int /*num_sm*/) {
        return {uint32_t(params.total_tiles), 1u, 1u};
    }

    struct WorkTileInfo {
        int32_t n_block;
        int32_t bidh;
        int32_t bidb;

        CUTLASS_DEVICE
        bool is_valid(Params const& /*params*/) const {
            return n_block >= 0;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& /*params*/) const {
            return {n_block, bidh, bidb, int32_t(0)};
        }
    };

    CUTLASS_DEVICE
    explicit DMVarlenSingleTileBwdScheduler(SharedStorage* const /*smem_scheduler*/) {}

    template <bool IsProducerWarp = false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        int r = 0, bidh = 0;
        dm_decode_l2_swizzle(params.l2, int(blockIdx.x), r, bidh);
        if (params.tile_map != nullptr) {
            int2 const tm = params.tile_map[r];
            return {tm.y, bidh, tm.x};
        }
        int const pos = r * kBlockN;
        int const bidb = (params.num_batch == 1) ? 0 : dm_varlen_locate_seq(params.cu_seqlens, params.num_batch, pos);
        int const local_nb = (pos - params.cu_seqlens[bidb]) / kBlockN;
        int const actual = params.seqused[bidb];
        if (local_nb * kBlockN >= actual) {
            return {-1, bidh, bidb};
        }
        return {local_nb, bidh, bidb};
    }

    CUTLASS_DEVICE
    void init_consumer() const {}

    CUTLASS_DEVICE
    void prefetch_next_work(Params const& /*params*/, WorkTileInfo& /*current_work*/) const {}

    template <bool IsProducerWarp = false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& /*params*/, WorkTileInfo const& /*current_work*/) const {
        return {-1, 0, 0};
    }
};

} // namespace flash
