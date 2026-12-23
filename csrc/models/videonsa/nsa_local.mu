#include "nsa_local.muh"
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <stdexcept>

namespace {
constexpr int kHeadDim = 128;
constexpr int kWarp = 32;
constexpr int kMaxSpan = 256;

__device__ float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// Four warps distribute independent dot products, then each lane owns
// one output dimension. K/V are kept in their native GQA layout.
template <bool Compression>
__global__ void local_attention(const __mt_bfloat16 *q, const __mt_bfloat16 *k,
                                const __mt_bfloat16 *v, __mt_bfloat16 *out,
                                float *lse, size_t heads, size_t groups,
                                size_t span, float scale) {
    __shared__ float scores[kMaxSpan];
    __shared__ float weights[kMaxSpan];
    const size_t row = blockIdx.x;
    const size_t query = row / heads;
    const size_t group = (row % heads) / (heads / groups);
    const int dim = threadIdx.x;
    const int lane = dim % kWarp;
    const int warp = dim / kWarp;
    const size_t start = Compression || query + 1 <= span ? 0 : query + 1 - span;
    const size_t count = Compression ? (query + 1) / span : query + 1 - start;
    const size_t qbase = row * kHeadDim;
    if (count == 0) {
        out[qbase + dim] = __float2bfloat16_rn(0.0f);
        if (dim == 0) lse[row] = 0.0f;
        return;
    }

    float query_values[4];
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        float value = __bfloat162float(q[qbase + lane + index * kWarp]);
        query_values[index] = Compression ? round_bf16(value * scale) : value;
    }
    for (size_t pos = warp; pos < count; pos += 4) {
        const size_t base = ((start + pos) * groups + group) * kHeadDim;
        float dot = 0.0f;
        #pragma unroll
        for (int index = 0; index < 4; ++index) {
            dot = fmaf(query_values[index], __bfloat162float(k[base + lane + index * kWarp]), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset, kWarp);
        if (lane == 0) scores[pos] = Compression ? dot : dot * scale;
    }
    __syncthreads();

    // Warp zero computes the normalizer while the other warps wait for it.
    if (warp == 0) {
        float max_score = -INFINITY;
        for (size_t pos = lane; pos < count; pos += kWarp)
            max_score = fmaxf(max_score, scores[pos]);
        for (int offset = 16; offset > 0; offset >>= 1)
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset, kWarp));
        max_score = __shfl_sync(0xffffffff, max_score, 0, kWarp);
        float norm = 0.0f;
        for (size_t pos = lane; pos < count; pos += kWarp) {
            weights[pos] = expf(scores[pos] - max_score);
            norm += weights[pos];
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            norm += __shfl_down_sync(0xffffffff, norm, offset, kWarp);
        norm = __shfl_sync(0xffffffff, norm, 0, kWarp);
        if (Compression && lane == 0) lse[row] = max_score + logf(norm);
        for (size_t pos = lane; pos < count; pos += kWarp) {
            weights[pos] /= norm;
        }
    }
    __syncthreads();

    float result = 0.0f;
    for (size_t pos = 0; pos < count; ++pos) {
        const size_t base = ((start + pos) * groups + group) * kHeadDim;
        result = fmaf(weights[pos], __bfloat162float(v[base + dim]), result);
    }
    out[qbase + dim] = __float2bfloat16_rn(result);
}
} // namespace

void launch_videonsa_local(const void *q, const void *k, const void *v,
                          void *out, float *lse, size_t seq, size_t heads,
                          size_t groups, size_t block_or_window, float scale,
                          musaStream_t stream) {
    if (!block_or_window || !groups || heads % groups ||
        (lse ? seq / block_or_window : block_or_window) > kMaxSpan) {
        throw std::invalid_argument("VideoNSA local attention shape exceeds kernel contract");
    }
    auto query = static_cast<const __mt_bfloat16 *>(q);
    auto key = static_cast<const __mt_bfloat16 *>(k);
    auto value = static_cast<const __mt_bfloat16 *>(v);
    auto result = static_cast<__mt_bfloat16 *>(out);
    if (lse) {
        local_attention<true><<<seq * heads, kHeadDim, 0, stream>>>(
            query, key, value, result, lse, heads, groups, block_or_window, scale);
    } else {
        local_attention<false><<<seq * heads, kHeadDim, 0, stream>>>(
            query, key, value, result, nullptr, heads, groups, block_or_window, scale);
    }
    const auto error = musaGetLastError();
    if (error != musaSuccess) throw std::runtime_error(musaGetErrorString(error));
}
