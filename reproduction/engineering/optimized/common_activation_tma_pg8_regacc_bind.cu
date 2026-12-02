// Hopper PG8 kernel with shared activation layout and register accumulation:
//
//   1. one activation prelayout shared by all four MixT branches;
//   2. rank-five TMA loads of each branch's 64x32 A stage;
//   3. statically packed, accumulator-native B plus register-resident
//      cross-branch accumulation.
//
// The persistent weight format is [4,U/16,K,128].  It is a byte-for-byte
// permutation of canonical [4,K,N]: both native-N and K are reordered.  The
// activation prelayout is [T,64,K/8], also a byte-for-byte permutation of
// canonical [T,8K].  K is currently restricted to powers of two >= 256 and
// the mainloop uses BK=32 so a TMA box does not cross a private-K boundary.

#include <cuda.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <cuda_runtime_api.h>

#include <climits>
#include <cstdint>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>

#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/memory_sm80.h"
#include "cutlass/arch/mma_sm90.h"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/pipeline/sm90_pipeline.hpp"

#ifndef MIXT_COMMON_TMA_DETAIL_NAMESPACE
#define MIXT_COMMON_TMA_DETAIL_NAMESPACE common_activation_tma_pg8_regacc_detail
#endif

#ifndef MIXT_COMMON_TMA_PIPELINE_STAGES
#define MIXT_COMMON_TMA_PIPELINE_STAGES 2
#endif

#ifndef MIXT_COMMON_TMA_DEFER_COMPLETION
#define MIXT_COMMON_TMA_DEFER_COMPLETION 0
#endif

#ifndef MIXT_COMMON_TMA_B_TMA
#define MIXT_COMMON_TMA_B_TMA 0
#endif

// The all-TMA instance uses one producer warp and one aligned 128-thread
// consumer warpgroup.  The producer-copy instance uses 128 producer threads.
#ifndef MIXT_COMMON_TMA_COMPACT_PRODUCER
#define MIXT_COMMON_TMA_COMPACT_PRODUCER 0
#endif

#ifndef MIXT_COMMON_TMA_LAST_ERROR_SYMBOL
#define MIXT_COMMON_TMA_LAST_ERROR_SYMBOL \
  mixt_common_activation_tma_pg8_regacc_last_error
#endif
#ifndef MIXT_COMMON_TMA_SHARED_BYTES_SYMBOL
#define MIXT_COMMON_TMA_SHARED_BYTES_SYMBOL \
  mixt_common_activation_tma_pg8_regacc_shared_bytes
#endif
#ifndef MIXT_COMMON_TMA_PACK_ACTIVATION_SYMBOL
#define MIXT_COMMON_TMA_PACK_ACTIVATION_SYMBOL \
  mixt_common_activation_tma_pg8_regacc_pack_activation
#endif
#ifndef MIXT_COMMON_TMA_PACK_B_SYMBOL
#define MIXT_COMMON_TMA_PACK_B_SYMBOL mixt_common_activation_tma_pg8_regacc_pack_b
#endif
#ifndef MIXT_COMMON_TMA_RUN_SYMBOL
#define MIXT_COMMON_TMA_RUN_SYMBOL mixt_common_activation_tma_pg8_regacc_run
#endif

// Split only the reordered contraction axis. Each CTA accumulates all four
// branches in FP32; a separate deterministic reduction rounds to BF16 once.
// The default compilation is the original unsplit engineer implementation.
#ifndef MIXT_DECODE_SPLIT_K
#define MIXT_DECODE_SPLIT_K 1
#endif

namespace MIXT_COMMON_TMA_DETAIL_NAMESPACE {

using Element = cutlass::bfloat16_t;
#if MIXT_DECODE_SPLIT_K > 1
using OutputElement = float;
#else
using OutputElement = Element;
#endif

__device__ __forceinline__ int partition_begin(int k_extent) {
#if MIXT_DECODE_SPLIT_K > 1
  return static_cast<int>(blockIdx.z) * (k_extent / MIXT_DECODE_SPLIT_K);
#else
  return 0;
#endif
}
__device__ __forceinline__ int partition_end(int k_extent) {
#if MIXT_DECODE_SPLIT_K > 1
  return partition_begin(k_extent) + k_extent / MIXT_DECODE_SPLIT_K;
#else
  return k_extent;
#endif
}
using namespace cute;

thread_local std::string g_error;

void check_cuda(cudaError_t status, char const* where) {
  if (status != cudaSuccess) {
    std::ostringstream os;
    os << where << ": " << cudaGetErrorString(status)
       << " (status=" << static_cast<int>(status) << ")";
    throw std::runtime_error(os.str());
  }
}

void check_driver(CUresult status, char const* where) {
  if (status != CUDA_SUCCESS) {
    char const* name = nullptr;
    char const* text = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &text);
    std::ostringstream os;
    os << where << ": " << (name == nullptr ? "CU_ERROR" : name) << " ("
       << (text == nullptr ? "no description" : text) << ")";
    throw std::runtime_error(os.str());
  }
}

constexpr int kBlockT = 8;
constexpr int kBlockU = 16;
constexpr int kPlanes = 8;
constexpr int kS = 8;
constexpr int kMatrixM = kBlockT * kPlanes;
constexpr int kMatrixN = kBlockU * kPlanes;
constexpr int kStageK = 32;
constexpr int kPipelineStages = MIXT_COMMON_TMA_PIPELINE_STAGES;
constexpr bool kDeferTmaCompletion = MIXT_COMMON_TMA_DEFER_COMPLETION != 0;
constexpr int kWarpGroupThreads = 128;
constexpr bool kCompactProducer = MIXT_COMMON_TMA_COMPACT_PRODUCER != 0;
constexpr int kTokenTiles = 1;
constexpr int kCtaBlockT = kBlockT * kTokenTiles;
constexpr int kProducerThreads = kCompactProducer ? 32 : kWarpGroupThreads;
constexpr int kConsumerThreads = kWarpGroupThreads;
constexpr int kBlockThreads = kProducerThreads + kConsumerThreads;
constexpr int kAStageElements = kMatrixM * kStageK;
constexpr int kAStageStorageElements = kTokenTiles * kAStageElements;
constexpr int kBStageElements = kMatrixN * kStageK;
constexpr int kAStageBytes = kAStageElements * sizeof(Element);
constexpr int kBStageBytes = kBStageElements * sizeof(Element);
constexpr bool kUseTmaB = MIXT_COMMON_TMA_B_TMA != 0;
constexpr int kWgmmaWaitDepth = 1;
constexpr int kTmaTransactionBytes =
    kTokenTiles * kAStageBytes + (kUseTmaB ? kBStageBytes : 0);

static_assert(kMatrixM == 64);
static_assert(kMatrixN == 128);
static_assert(kAStageBytes == 4096);
static_assert(kBStageBytes == 8192);
static_assert(kPipelineStages >= 2 && kPipelineStages <= 4);
static_assert(kPipelineStages > kWgmmaWaitDepth,
              "pipeline ring must exceed retained WGMMA group depth");
static_assert(!kUseTmaB || kDeferTmaCompletion,
              "B TMA requires consumer-side deferred completion");
static_assert(!kCompactProducer || kUseTmaB,
              "compact producer is legal only when B also uses TMA");
static_assert(!kCompactProducer || kPipelineStages == 4,
              "compact producer requires four pipeline stages");

using MainloopPipeline = cutlass::PipelineAsync<kPipelineStages>;
using PipelineState = typename MainloopPipeline::PipelineState;

constexpr int kPipelineStorageBytes =
    (static_cast<int>(sizeof(typename MainloopPipeline::SharedStorage)) + 127) &
    ~127;

constexpr int dynamic_shared_bytes() {
  return kPipelineStorageBytes +
         kPipelineStages * (kAStageStorageElements + kBStageElements) *
             static_cast<int>(sizeof(Element));
}

CUTE_HOST_DEVICE constexpr int inverse_permute_u(int n) {
  return ((n >> 1) & 1) | (((n >> 2) & 1) << 1) |
         ((n & 1) << 2) | (n & 8);
}

__host__ __device__ constexpr bool is_power_of_two(int value) {
  return value > 0 && (value & (value - 1)) == 0;
}

__host__ __device__ constexpr int integer_log2(int value) {
  int result = 0;
  while ((1 << result) < value) {
    ++result;
  }
  return result;
}

__host__ __device__ constexpr int canonical_hidden_from_pre(
    int outer, int common, int log2_k) {
  return (outer & 7) | (common << 3) | ((outer >> 3) << log2_k);
}

__host__ __device__ constexpr int canonical_k_from_reordered(
    int branch, int reordered_k, int common_extent, int common_bits) {
  int const p = reordered_k / common_extent;
  int const common = reordered_k - p * common_extent;
  int const low_mask = (1 << branch) - 1;
  return (p & low_mask) | (common << branch) |
         ((p >> branch) << (branch + common_bits));
}

// Canonical [T,8K] -> common [T,outer=64,common=K/8].
__global__ void pack_activation_kernel(Element const* canonical,
                                       Element* prelayout, int tokens,
                                       int k_extent, int log2_k) {
  int const common_extent = k_extent / 8;
  int64_t const total =
      static_cast<int64_t>(tokens) * 64 * common_extent;
  for (int64_t destination =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       destination < total;
       destination += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t remainder = destination;
    int const common = static_cast<int>(remainder % common_extent);
    remainder /= common_extent;
    int const outer = static_cast<int>(remainder % 64);
    int const token = static_cast<int>(remainder / 64);
    int const hidden = canonical_hidden_from_pre(outer, common, log2_k);
    prelayout[destination] =
        canonical[static_cast<int64_t>(token) * 8 * k_extent + hidden];
  }
}

// Canonical [4,K,N] -> [4,U_tile,K_reordered,n_native].  The K permutation
// matches the common activation layout, so one WGMMA stage consumes the same
// reordered-K interval from both operands.
__global__ void pack_b_kernel(Element const* canonical, Element* packed,
                              int k_extent, int n_extent,
                              int common_bits) {
  int const common_extent = k_extent / 8;
  int const u_tiles = (n_extent / kPlanes) / kBlockU;
  int64_t const total = static_cast<int64_t>(4) * k_extent * n_extent;
  for (int64_t packed_index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       packed_index < total;
       packed_index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    int64_t remainder = packed_index;
    int const n_native = static_cast<int>(remainder % kMatrixN);
    remainder /= kMatrixN;
    int const reordered_k = static_cast<int>(remainder % k_extent);
    remainder /= k_extent;
    int const u_tile = static_cast<int>(remainder % u_tiles);
    int const branch = static_cast<int>(remainder / u_tiles);

    int const h_extent = 1 << branch;
    int const r_extent = kPlanes >> branch;
    int const y_bits = n_native >> 4;
    int const u_offset = inverse_permute_u(n_native & 15);
    int const p = y_bits % r_extent;
    int const h = y_bits / r_extent;
    int const u_extent = n_extent / kPlanes;
    int const u = u_tile * kBlockU + u_offset;
    int const canonical_col = (p * u_extent + u) * h_extent + h;
    int const canonical_k = canonical_k_from_reordered(
        branch, reordered_k, common_extent, common_bits);
    int64_t const canonical_index =
        (static_cast<int64_t>(branch) * k_extent + canonical_k) * n_extent +
        canonical_col;
    packed[packed_index] = canonical[canonical_index];
  }
}

template <int LaneBit, int SlotBit, int Pair = 0, class Accumulator>
__device__ __forceinline__ void transpose_lane_slot(Accumulator& accum) {
  if constexpr (Pair < 32) {
    constexpr int LowMask = (1 << SlotBit) - 1;
    constexpr int LowSlot = (Pair & LowMask) | ((Pair & ~LowMask) << 1);
    constexpr int HighSlot = LowSlot | (1 << SlotBit);
    bool const lane_one =
        ((static_cast<int>(threadIdx.x) >> LaneBit) & 1) != 0;
    float const outgoing = lane_one ? accum(LowSlot) : accum(HighSlot);
    float const incoming =
        __shfl_xor_sync(0xffffffffu, outgoing, 1 << LaneBit, 32);
    if (lane_one) {
      accum(LowSlot) = incoming;
    } else {
      accum(HighSlot) = incoming;
    }
    transpose_lane_slot<LaneBit, SlotBit, Pair + 1>(accum);
  }
}

template <class TensorB>
__device__ __forceinline__ void copy_b_stage_impl(
    Element const* packed_b, TensorB const& sB, int branch, int k_start,
    int k_extent, int n_extent, int u_tile, int producer_thread) {
  constexpr int ElementsPerCopy = 16 / static_cast<int>(sizeof(Element));
  constexpr int ColumnChunks = kMatrixN / ElementsPerCopy;
  int const u_tiles = (n_extent / kPlanes) / kBlockU;
  for (int index = producer_thread; index < ColumnChunks * kStageK;
       index += kWarpGroupThreads) {
    int const column_chunk = index % ColumnChunks;
    int const k_inner = index / ColumnChunks;
    int const matrix_col = column_chunk * ElementsPerCopy;
    int const k_value = k_start + k_inner;
    bool const guard = k_value < k_extent;
    int64_t const source = guard
        ? (((static_cast<int64_t>(branch) * u_tiles + u_tile) * k_extent +
            k_value) * kMatrixN + matrix_col)
        : 0;
    cutlass::arch::cp_async_zfill<
        16, cutlass::arch::CacheOperation::Always>(
        &sB(matrix_col, k_inner), packed_b + source, guard);
  }
}

template <int Branch>
__device__ __forceinline__ void producer_load_stage(
    CUtensorMap const& tensor_map,
    CUtensorMap const* b_tensor_map,
    cuda::barrier<cuda::thread_scope_block>* tma_barriers,
    Element const* packed_b, Element* stage_a, Element* stage_b, int stage,
    int k_start, int k_extent, int n_extent, int token_start, int u_tile,
    int producer_thread) {
  auto sB_layout = tile_to_shape(
      GMMA::Layout_MN_SW128_Atom<Element>{},
      make_shape(Int<kMatrixN>{}, Int<kStageK>{}));
  Tensor sB = make_tensor(
      make_smem_ptr(stage_b + stage * kBStageElements), sB_layout);
  Element* stage_a_destination =
      stage_a + stage * kAStageStorageElements;

  // A uses TMA while B uses either producer copies or TMA.  With deferred
  // completion, the consumer waits on the stage's TMA-barrier parity before
  // issuing WGMMA; otherwise the producer waits before publishing the stage.
  if (producer_thread == 0) {
    int const common_extent = k_extent / 8;
    int const private_k = k_start / common_extent;
    int const common_start = k_start - private_k * common_extent;
    auto& tma_barrier = tma_barriers[stage];
    auto token =
        cuda::device::barrier_arrive_tx(
            tma_barrier, 1, kTmaTransactionBytes);
    CUTE_UNROLL
    for (int token_tile = 0; token_tile < kTokenTiles; ++token_tile) {
      int32_t const coordinates[5] = {
          common_start, 0, private_k, 0,
          token_start + token_tile * kBlockT};
      cuda::ptx::cp_async_bulk_tensor(
          cuda::ptx::space_cluster, cuda::ptx::space_global,
          static_cast<void*>(
              stage_a_destination + token_tile * kAStageElements),
          static_cast<void const*>(&tensor_map), coordinates,
          cuda::device::barrier_native_handle(tma_barrier));
    }
    if constexpr (kUseTmaB) {
      int const u_tiles = (n_extent / kPlanes) / kBlockU;
      int const folded_outer =
          k_start / 8 + (k_extent / 8) * (Branch * u_tiles + u_tile);
      int32_t const b_coordinates[4] = {0, 0, 0, folded_outer};
      cuda::ptx::cp_async_bulk_tensor(
          cuda::ptx::space_cluster, cuda::ptx::space_global,
          static_cast<void*>(stage_b + stage * kBStageElements),
          static_cast<void const*>(b_tensor_map), b_coordinates,
          cuda::device::barrier_native_handle(tma_barrier));
    } else {
      copy_b_stage_impl(packed_b, sB, Branch, k_start, k_extent, n_extent,
                        u_tile, producer_thread);
    }
    if constexpr (kDeferTmaCompletion) {
      // Completion flips this stage barrier's parity.  Stage reuse cannot
      // re-arm it until PipelineAsync producer_acquire observes the consumer's
      // lagging release, which itself occurs only after the matching parity
      // wait and WGMMA completion.
      (void)token;
    } else {
      tma_barrier.wait(cuda::std::move(token));
    }
  } else if constexpr (!kUseTmaB) {
    copy_b_stage_impl(packed_b, sB, Branch, k_start, k_extent, n_extent,
                      u_tile, producer_thread);
  }
}

template <int Branch>
__device__ __forceinline__ void producer_branch(
    MainloopPipeline& pipeline, PipelineState& write_state,
    CUtensorMap const& tensor_map,
    CUtensorMap const* b_tensor_map,
    cuda::barrier<cuda::thread_scope_block>* tma_barriers,
    Element const* packed_b, Element* stage_a, Element* stage_b,
    int k_extent, int n_extent, int token_start, int u_tile,
    int producer_thread) {
  for (int k_start = partition_begin(k_extent);
         k_start < partition_end(k_extent); k_start += kStageK) {
    pipeline.producer_acquire(write_state);
    producer_load_stage<Branch>(
        tensor_map, b_tensor_map, tma_barriers, packed_b, stage_a, stage_b,
        static_cast<int>(write_state.index()), k_start, k_extent, n_extent,
        token_start, u_tile, producer_thread);
    if constexpr (kUseTmaB) {
      // No cp.async operations remain in the all-TMA stage.  A normal
      // PipelineAsync arrival publishes that leader has issued both TMAs;
      // their byte completion is tracked separately by tma_barriers[stage].
      pipeline.producer_commit(write_state);
    } else {
      pipeline.producer_commit(write_state,
                               cutlass::arch::cpasync_barrier_arrive);
    }
    ++write_state;
  }
}

// Keep GMMA descriptor construction in a small, explicitly device-only
// helper.  With CUDA 12.9/CuTe, instantiating make_fragment_A/B directly in
// the larger templated consumer can trigger a spurious host pass through
// make_gmma_desc and reject its device-only shared-pointer cast.
template <class TiledMma, class ThreadMma, class TensorA, class TensorB,
          class Accumulator>
__device__ __forceinline__ void issue_wgmma_stage(
    TiledMma const& tiled_mma, ThreadMma const& thr_mma,
    TensorA const& sA, TensorB const& sB, Accumulator& accum) {
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCrA = thr_mma.make_fragment_A(tCsA);
  Tensor tCrB = thr_mma.make_fragment_B(tCsB);
  warpgroup_fence_operand(accum);
  warpgroup_arrive();
  gemm(tiled_mma, tCrA, tCrB, accum);
  warpgroup_commit_batch();
}

template <class Accumulator>
__device__ __forceinline__ void consumer_branch(
    MainloopPipeline& pipeline, PipelineState& read_state,
    cuda::barrier<cuda::thread_scope_block>* tma_barriers,
    Accumulator& accum, Element* stage_a, Element* stage_b, int k_extent,
    int consumer_thread) {
  auto sA_layout = tile_to_shape(
      GMMA::Layout_K_SW64_Atom<Element>{},
      make_shape(Int<kMatrixM>{}, Int<kStageK>{}));
  auto sB_layout = tile_to_shape(
      GMMA::Layout_MN_SW128_Atom<Element>{},
      make_shape(Int<kMatrixN>{}, Int<kStageK>{}));
  auto tiled_mma = make_tiled_mma(
      SM90_64x128x16_F32BF16BF16_SS<GMMA::Major::K,
                                     GMMA::Major::MN>{});
  auto thr_mma = tiled_mma.get_thread_slice(consumer_thread);

  PipelineState release_state = read_state;
  if constexpr (kWgmmaWaitDepth == 1) {
    // Retain at most one committed WGMMA group and release stages one group behind.
    bool has_pending_group = false;
    for (int k_start = partition_begin(k_extent);
         k_start < partition_end(k_extent); k_start += kStageK) {
      pipeline.consumer_wait(read_state);
      int const stage = static_cast<int>(read_state.index());
      if constexpr (kDeferTmaCompletion) {
        tma_barriers[stage].wait_parity(
            static_cast<bool>(read_state.phase()));
      }
      Tensor sA = make_tensor(
          make_smem_ptr(stage_a + stage * kAStageElements), sA_layout);
      Tensor sB = make_tensor(
          make_smem_ptr(stage_b + stage * kBStageElements), sB_layout);
      issue_wgmma_stage(tiled_mma, thr_mma, sA, sB, accum);
      ++read_state;

      warpgroup_wait<1>();
      warpgroup_fence_operand(accum);
      if (has_pending_group) {
        pipeline.consumer_release(release_state);
        ++release_state;
      }
      has_pending_group = true;
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(accum);
    if (has_pending_group) {
      pipeline.consumer_release(release_state);
      ++release_state;
    }
  }
}

#if MIXT_COMMON_TMA_COMPACT_PRODUCER
__global__ __launch_bounds__(kBlockThreads, 4) void tma_regacc_kernel(
#else
__global__ __launch_bounds__(kBlockThreads) void tma_regacc_kernel(
#endif
    __grid_constant__ CUtensorMap const map0,
    __grid_constant__ CUtensorMap const map1,
    __grid_constant__ CUtensorMap const map2,
    __grid_constant__ CUtensorMap const map3,
#if MIXT_COMMON_TMA_B_TMA
    __grid_constant__ CUtensorMap const map_b,
#endif
    Element const* packed_b,
    OutputElement* out, int tokens, int k_extent, int n_extent) {
  extern __shared__ __align__(128) unsigned char shared_raw[];
  auto& pipeline_storage =
      *reinterpret_cast<typename MainloopPipeline::SharedStorage*>(shared_raw);
  Element* stage_a =
      reinterpret_cast<Element*>(shared_raw + kPipelineStorageBytes);
  Element* stage_b =
      stage_a + kPipelineStages * kAStageStorageElements;

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block>
      tma_barriers[kPipelineStages];

  int const thread = static_cast<int>(threadIdx.x);
#if MIXT_COMMON_TMA_COMPACT_PRODUCER
  // Keep the WGMMA consumer in aligned warpgroup 0.  Producer warp 4 has
  // local lanes 0..31; only local lane 0 issues the two bulk tensor loads.
  bool const is_producer = thread >= kConsumerThreads;
  int const local_thread = is_producer ? thread - kConsumerThreads : thread;
#else
  bool const is_producer = thread < kProducerThreads;
  int const local_thread = thread % kWarpGroupThreads;
#endif
  int const token_start = static_cast<int>(blockIdx.x) * kCtaBlockT;
  int const u_tile = static_cast<int>(blockIdx.y);
  int const u_start = u_tile * kBlockU;
  int const u_extent = n_extent / kPlanes;

#if MIXT_COMMON_TMA_B_TMA
  CUtensorMap const* b_tensor_map = &map_b;
#else
  CUtensorMap const* b_tensor_map = nullptr;
#endif

  constexpr int TmaInitializerThread =
      kCompactProducer ? kConsumerThreads : 0;
  if (thread == TmaInitializerThread) {
    CUTE_UNROLL
    for (int stage = 0; stage < kPipelineStages; ++stage) {
      init(&tma_barriers[stage], 1);
    }
  }

  typename MainloopPipeline::Params params;
  params.role = is_producer
      ? MainloopPipeline::ThreadCategory::Producer
      : MainloopPipeline::ThreadCategory::Consumer;
  params.producer_arv_count = kProducerThreads;
  params.consumer_arv_count = kConsumerThreads;
  params.initializing_warp = kCompactProducer ? 4 : 0;
  MainloopPipeline pipeline(pipeline_storage, params);
  __syncthreads();

  if (is_producer) {
    PipelineState write_state =
        cutlass::make_producer_start_state<MainloopPipeline>();
    producer_branch<0>(pipeline, write_state, map0, b_tensor_map,
                       tma_barriers, packed_b, stage_a, stage_b, k_extent,
                       n_extent, token_start, u_tile, local_thread);
    producer_branch<1>(pipeline, write_state, map1, b_tensor_map,
                       tma_barriers, packed_b, stage_a, stage_b, k_extent,
                       n_extent, token_start, u_tile, local_thread);
    producer_branch<2>(pipeline, write_state, map2, b_tensor_map,
                       tma_barriers, packed_b, stage_a, stage_b, k_extent,
                       n_extent, token_start, u_tile, local_thread);
    producer_branch<3>(pipeline, write_state, map3, b_tensor_map,
                       tma_barriers, packed_b, stage_a, stage_b, k_extent,
                       n_extent, token_start, u_tile, local_thread);
    pipeline.producer_tail(write_state);
  } else {
    auto tiled_mma = make_tiled_mma(
        SM90_64x128x16_F32BF16BF16_SS<GMMA::Major::K,
                                       GMMA::Major::MN>{});
    auto thr_mma = tiled_mma.get_thread_slice(local_thread);
    Tensor cC = make_identity_tensor(
        make_shape(Int<kMatrixM>{}, Int<kMatrixN>{}));
    Tensor tCcC = thr_mma.partition_C(cC);
    Tensor tCrC = thr_mma.make_fragment_C(tCcC);
    clear(tCrC);
    warpgroup_fence_operand(tCrC);

    PipelineState read_state;
    consumer_branch(pipeline, read_state, tma_barriers, tCrC, stage_a,
                    stage_b, k_extent, local_thread);
    transpose_lane_slot<4, 5>(tCrC);
    warpgroup_fence_operand(tCrC);
    consumer_branch(pipeline, read_state, tma_barriers, tCrC, stage_a,
                    stage_b, k_extent, local_thread);
    transpose_lane_slot<3, 4>(tCrC);
    warpgroup_fence_operand(tCrC);
    consumer_branch(pipeline, read_state, tma_barriers, tCrC, stage_a,
                    stage_b, k_extent, local_thread);
    transpose_lane_slot<2, 3>(tCrC);
    warpgroup_fence_operand(tCrC);
    consumer_branch(pipeline, read_state, tma_barriers, tCrC, stage_a,
                    stage_b, k_extent, local_thread);

    CUTE_UNROLL
    for (int index = 0; index < size(tCrC); ++index) {
      auto coordinate = tCcC(index);
      int const m = static_cast<int>(get<0>(coordinate));
      int const n = static_cast<int>(get<1>(coordinate));
      int const token_offset = m >> 3;
      int const output_plane = m & 7;
      int const s = n >> 4;
      int const u_offset = inverse_permute_u(n & 15);
      int const token = token_start + token_offset;
      int const u = u_start + u_offset;
      if (token < tokens && u < u_extent) {
        int64_t const destination =
            static_cast<int64_t>(token) * n_extent * kS +
            static_cast<int64_t>(output_plane * u_extent + u) * kS + s;
#if MIXT_DECODE_SPLIT_K > 1
        int64_t const partial_offset = static_cast<int64_t>(blockIdx.z) *
            tokens * n_extent * kS;
        out[partial_offset + destination] = OutputElement(tCrC(index) * 0.25f);
#else
        out[destination] = Element(tCrC(index) * 0.25f);
#endif
      }
    }
  }
}

void validate_shape(int64_t k_extent, int64_t n_extent) {
  if (k_extent < 256 || k_extent > INT_MAX ||
      !is_power_of_two(static_cast<int>(k_extent)) ||
      (k_extent / 8) % kStageK != 0 || n_extent <= 0 ||
      n_extent > INT_MAX || n_extent % (kPlanes * kBlockU) != 0) {
    throw std::invalid_argument(
        "common-TMA PG8 requires power-of-two K>=256 with (K/8)%32==0 "
        "and positive N%128==0");
  }
}

CUtensorMap encode_tensor_map(Element* prelayout, int tokens, int k_extent,
                              int branch) {
  int const common_extent = k_extent / 8;
  int const h_extent = 1 << branch;
  int const r_extent = kPlanes >> branch;
  cuuint64_t const global_dims[5] = {
      static_cast<cuuint64_t>(common_extent),
      static_cast<cuuint64_t>(r_extent), 8,
      static_cast<cuuint64_t>(h_extent),
      static_cast<cuuint64_t>(tokens)};
  cuuint64_t const global_strides[4] = {
      2ull * static_cast<cuuint64_t>(common_extent),
      2ull * static_cast<cuuint64_t>(common_extent) * r_extent,
      16ull * static_cast<cuuint64_t>(common_extent) * r_extent,
      16ull * static_cast<cuuint64_t>(common_extent) * r_extent * h_extent};
  cuuint32_t const box_dims[5] = {
      kStageK, static_cast<cuuint32_t>(r_extent), 1,
      static_cast<cuuint32_t>(h_extent), kBlockT};
  cuuint32_t const element_strides[5] = {1, 1, 1, 1, 1};

  CUtensorMap result{};
  check_driver(
      cuTensorMapEncodeTiled(
          &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, prelayout,
          global_dims, global_strides, box_dims, element_strides,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled(common activation)");
  return result;
}

// Fold the existing row-major packed B allocation [ub,K,n=128] into a legal
// rank-four TMA view whose fastest box mode is 64 BF16 (128 bytes):
//
//   n = nlo + 64*nhi,  k = kin + 8*ko,
//   z = ko + (K/8)*ub.
//
// Source element offset:
//   nlo + 128*kin + 64*nhi + 1024*z
// = n + 128*k + 128*K*ub.
//
// The box's unswizzled destination order is
//   nlo + 64*(kin + 8*nhi + 16*ko),
// exactly the blocked N64xK8 order underlying Layout_MN_SW128 for 128x32.
CUtensorMap encode_b_tensor_map(Element* packed_b, int k_extent,
                                int n_extent) {
  int const u_tiles = (n_extent / kPlanes) / kBlockU;
  int const folded_outer_extent = (k_extent / 8) * (4 * u_tiles);
  cuuint64_t const global_dims[4] = {
      64, 8, 2, static_cast<cuuint64_t>(folded_outer_extent)};
  cuuint64_t const global_strides[3] = {256, 128, 2048};
  cuuint32_t const box_dims[4] = {64, 8, 2, 4};
  cuuint32_t const element_strides[4] = {1, 1, 1, 1};

  CUtensorMap result{};
  check_driver(
      cuTensorMapEncodeTiled(
          &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, packed_b,
          global_dims, global_strides, box_dims, element_strides,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled(folded packed B)");
  return result;
}

int pack_activation_entry(void const* raw_canonical, void* raw_prelayout,
                          int64_t tokens, int64_t k_extent,
                          uintptr_t raw_stream) {
  g_error.clear();
  try {
    if (raw_canonical == nullptr || raw_prelayout == nullptr) {
      throw std::invalid_argument("null pointer passed to activation packer");
    }
    if (tokens <= 0 || tokens > INT_MAX) {
      throw std::invalid_argument("tokens must be a positive int-sized value");
    }
    validate_shape(k_extent, 128);
    int const k = static_cast<int>(k_extent);
    int64_t const total = tokens * 8 * k_extent;
    int const threads = 256;
    int const blocks = static_cast<int>((total + threads - 1) / threads);
    pack_activation_kernel<<<blocks, threads, 0,
                             reinterpret_cast<cudaStream_t>(raw_stream)>>>(
        static_cast<Element const*>(raw_canonical),
        static_cast<Element*>(raw_prelayout), static_cast<int>(tokens), k,
        integer_log2(k));
    check_cuda(cudaPeekAtLastError(), "activation packer launch");
    return 0;
  } catch (std::exception const& exc) {
    g_error = exc.what();
    return -1;
  }
}

int pack_b_entry(void const* raw_canonical, void* raw_packed,
                 int64_t k_extent, int64_t n_extent, uintptr_t raw_stream) {
  g_error.clear();
  try {
    if (raw_canonical == nullptr || raw_packed == nullptr) {
      throw std::invalid_argument("null pointer passed to B packer");
    }
    validate_shape(k_extent, n_extent);
    int const k = static_cast<int>(k_extent);
    int64_t const total = 4 * k_extent * n_extent;
    int const threads = 256;
    int const blocks = static_cast<int>((total + threads - 1) / threads);
    pack_b_kernel<<<blocks, threads, 0,
                    reinterpret_cast<cudaStream_t>(raw_stream)>>>(
        static_cast<Element const*>(raw_canonical),
        static_cast<Element*>(raw_packed), k, static_cast<int>(n_extent),
        integer_log2(k / 8));
    check_cuda(cudaPeekAtLastError(), "B packer launch");
    return 0;
  } catch (std::exception const& exc) {
    g_error = exc.what();
    return -1;
  }
}

int run_entry(void* raw_prelayout, void const* raw_packed_b, void* raw_out,
              int64_t tokens, int64_t k_extent, int64_t n_extent,
              uintptr_t raw_stream) {
  g_error.clear();
  try {
    if (raw_prelayout == nullptr || raw_packed_b == nullptr ||
        raw_out == nullptr) {
      throw std::invalid_argument("null pointer passed to common-TMA PG8");
    }
    if (tokens <= 0 || tokens > INT_MAX) {
      throw std::invalid_argument("tokens must be a positive int-sized value");
    }
    validate_shape(k_extent, n_extent);
    if (k_extent % (MIXT_DECODE_SPLIT_K * kStageK) != 0) {
      throw std::invalid_argument("split-K partition must align to 32 elements");
    }
    auto* prelayout = static_cast<Element*>(raw_prelayout);
    CUtensorMap const map0 = encode_tensor_map(
        prelayout, static_cast<int>(tokens), static_cast<int>(k_extent), 0);
    CUtensorMap const map1 = encode_tensor_map(
        prelayout, static_cast<int>(tokens), static_cast<int>(k_extent), 1);
    CUtensorMap const map2 = encode_tensor_map(
        prelayout, static_cast<int>(tokens), static_cast<int>(k_extent), 2);
    CUtensorMap const map3 = encode_tensor_map(
        prelayout, static_cast<int>(tokens), static_cast<int>(k_extent), 3);
#if MIXT_COMMON_TMA_B_TMA
    CUtensorMap const map_b = encode_b_tensor_map(
        const_cast<Element*>(static_cast<Element const*>(raw_packed_b)),
        static_cast<int>(k_extent), static_cast<int>(n_extent));
#endif

    constexpr int SharedBytes = dynamic_shared_bytes();
#if MIXT_COMMON_TMA_COMPACT_PRODUCER
    // Request Hopper's maximum shared-memory carveout for four
    // 50,432-byte CTAs of the 160-thread, eight-token kernel.
    check_cuda(
        cudaFuncSetAttribute(
            tma_regacc_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            static_cast<int>(cudaSharedmemCarveoutMaxShared)),
        "cudaFuncSetAttribute(compact PG8 shared carveout)");
#endif
    check_cuda(
        cudaFuncSetAttribute(tma_regacc_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             SharedBytes),
        "cudaFuncSetAttribute(common-TMA PG8 shared memory)");
    int const u_tiles =
        (static_cast<int>(n_extent) / kPlanes) / kBlockU;
    dim3 const grid((static_cast<int>(tokens) + kCtaBlockT - 1) / kCtaBlockT,
                    u_tiles, MIXT_DECODE_SPLIT_K);
    tma_regacc_kernel<<<grid, kBlockThreads, SharedBytes,
                        reinterpret_cast<cudaStream_t>(raw_stream)>>>(
        map0, map1, map2, map3,
#if MIXT_COMMON_TMA_B_TMA
        map_b,
#endif
        static_cast<Element const*>(raw_packed_b),
        static_cast<OutputElement*>(raw_out), static_cast<int>(tokens),
        static_cast<int>(k_extent), static_cast<int>(n_extent));
    check_cuda(cudaPeekAtLastError(), "common-TMA PG8 kernel launch");
    return 0;
  } catch (std::exception const& exc) {
    g_error = exc.what();
    return -1;
  }
}

extern "C" {

char const* MIXT_COMMON_TMA_LAST_ERROR_SYMBOL() {
  return g_error.c_str();
}

int MIXT_COMMON_TMA_SHARED_BYTES_SYMBOL() {
  return dynamic_shared_bytes();
}

int MIXT_COMMON_TMA_PACK_ACTIVATION_SYMBOL(
    void const* raw_canonical, void* raw_prelayout, int64_t tokens,
    int64_t k_extent, uintptr_t raw_stream) {
  return pack_activation_entry(raw_canonical, raw_prelayout, tokens,
                               k_extent, raw_stream);
}

int MIXT_COMMON_TMA_PACK_B_SYMBOL(
    void const* raw_canonical, void* raw_packed, int64_t k_extent,
    int64_t n_extent, uintptr_t raw_stream) {
  return pack_b_entry(raw_canonical, raw_packed, k_extent, n_extent,
                      raw_stream);
}

int MIXT_COMMON_TMA_RUN_SYMBOL(
    void* raw_prelayout, void const* raw_packed_b, void* raw_out,
    int64_t tokens, int64_t k_extent, int64_t n_extent,
    uintptr_t raw_stream) {
  return run_entry(raw_prelayout, raw_packed_b, raw_out, tokens, k_extent,
                   n_extent, raw_stream);
}

}  // extern "C"

}  // namespace MIXT_COMMON_TMA_DETAIL_NAMESPACE
