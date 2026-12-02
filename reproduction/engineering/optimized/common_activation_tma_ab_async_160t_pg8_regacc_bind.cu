// All-TMA A+B PG8 kernel with a compact producer warp.
//
// Consumer threads 0..127 form aligned WGMMA warpgroup 0.  Producer threads
// 128..159 form warp 4; only producer lane 0 issues the rank-five A and
// rank-four B TMA loads.  The shared implementation is also compiled
// separately for the activation and weight packing entrypoints.

#ifndef MIXT_COMMON_TMA_DETAIL_NAMESPACE
#define MIXT_COMMON_TMA_DETAIL_NAMESPACE \
  common_activation_tma_ab_async_160t_pg8_regacc_detail
#endif
#define MIXT_COMMON_TMA_PIPELINE_STAGES 4
#define MIXT_COMMON_TMA_DEFER_COMPLETION 1
#define MIXT_COMMON_TMA_B_TMA 1
#define MIXT_COMMON_TMA_COMPACT_PRODUCER 1
#ifndef MIXT_COMMON_TMA_LAST_ERROR_SYMBOL
#define MIXT_COMMON_TMA_LAST_ERROR_SYMBOL \
  mixt_common_activation_tma_ab_async_160t_pg8_regacc_last_error
#endif
#ifndef MIXT_COMMON_TMA_SHARED_BYTES_SYMBOL
#define MIXT_COMMON_TMA_SHARED_BYTES_SYMBOL \
  mixt_common_activation_tma_ab_async_160t_pg8_regacc_shared_bytes
#endif
#ifndef MIXT_COMMON_TMA_PACK_ACTIVATION_SYMBOL
#define MIXT_COMMON_TMA_PACK_ACTIVATION_SYMBOL \
  mixt_common_activation_tma_ab_async_160t_pg8_regacc_pack_activation
#endif
#ifndef MIXT_COMMON_TMA_PACK_B_SYMBOL
#define MIXT_COMMON_TMA_PACK_B_SYMBOL \
  mixt_common_activation_tma_ab_async_160t_pg8_regacc_pack_b
#endif
#ifndef MIXT_COMMON_TMA_RUN_SYMBOL
#define MIXT_COMMON_TMA_RUN_SYMBOL \
  mixt_common_activation_tma_ab_async_160t_pg8_regacc_run
#endif

#include "common_activation_tma_pg8_regacc_bind.cu"
