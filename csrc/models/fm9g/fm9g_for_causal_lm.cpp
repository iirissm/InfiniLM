#include "fm9g_for_causal_lm.hpp"
#include "../../layers/attention/attention_checks.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include "../models_registry.hpp"
#include <infini/ops.h>

#if __has_include(<base/scaled_dot_product_attention.h>)
#include <base/scaled_dot_product_attention.h>
#endif

namespace infinilm::models::fm9g {
namespace {

constexpr size_t kMateFmhaImplementation = 16;

#ifdef INFINI_OPS_BASE_SCALED_DOT_PRODUCT_ATTENTION_H_
constexpr size_t kDenseAttentionImplementation = 3;
#endif

void mate_projection_into(runtime::Runtime &runtime, const runtime::Tensor &input,
                          const runtime::Tensor &weight, const runtime::Tensor &output) {
    auto config = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    config.set_implementation_index(kMateGemmImplementation);
    execution::submit<infini::ops::Gemm>(
        runtime, execution::RecordingPolicy::DeviceOnly, config, input, weight->permute({1, 0}),
        std::optional<runtime::Tensor>{}, std::optional<float>{1.0f}, std::optional<float>{0.0f},
        std::optional<int>{}, std::optional<int>{}, output);
    INFINILM_TRACE_OP(Gemm, output);
}

runtime::Tensor mate_projection(runtime::Runtime &runtime, const runtime::Tensor &input, const runtime::Tensor &weight) {
    auto output = runtime::Tensor::empty(runtime, {input->size(0), weight->size(0)}, input->dtype());
    mate_projection_into(runtime, input, weight, output);
    return output;
}

} // namespace

runtime::Tensor FM9GMLP::forward(runtime::Runtime &runtime, const runtime::Tensor &hidden_states) const {
    if (packed_prefill_activation_ && hidden_states->ndim() == 3 && hidden_states->size(1) > 1) {
        auto input = hidden_states;
        auto gate_up = gate_up_proj_->forward(runtime, input);
        auto shape = gate_up->shape();
        shape.back() /= 2;
        auto activation = runtime::Tensor::empty(runtime, shape, gate_up->dtype());
        auto config = infini::ops::SiluAndMul::DefaultConfig(runtime.device().type());
        config.set_implementation_index(kPackedSiluAndMulImplementation);
        if (infini::ops::SiluAndMul::CanMake(config, execution::detail::view(gate_up), execution::detail::view(activation))) {
            execution::submit<infini::ops::SiluAndMul>(runtime, execution::RecordingPolicy::DeviceOnly, config, gate_up, activation);
            INFINILM_TRACE_OP(SiluAndMul, activation);
        } else {
            layers::mlp::packed_activation_into(runtime, activation, gate_up);
        }
        return down_proj_->forward(runtime, activation);
    }
    if (!mate_decode_ || hidden_states->ndim() != 3 || hidden_states->size(1) != 1 || hidden_states->size(0) > 16) {
        return MLP::forward(runtime, hidden_states);
    }

    const auto gate_up_weight = gate_up_proj_->weight();
    const auto down_weight = down_proj_->weight();
    if (gate_up_weight->size(1) != hidden_states->size(2) || down_weight->size(1) * 2 != gate_up_weight->size(0)) {
        return MLP::forward(runtime, hidden_states);
    }

    const auto rows = hidden_states->size(0);
    auto input = hidden_states->contiguous(runtime)->view({rows, hidden_states->size(2)});
    auto activation = runtime::Tensor::empty(runtime, {rows, down_weight->size(1)}, input->dtype());
    bool fused = false;
#ifdef INFINI_OPS_BASE_INTERNAL_GATE_UP_SWIGLU_H_
    using infini::ops::internal::GateUpSwiglu;
    const auto config = infini::ops::Config::Automatic();
    fused = GateUpSwiglu::CanMake(config, execution::detail::view(input), execution::detail::view(gate_up_weight),
                                  execution::detail::view(activation));
    if (fused) {
        execution::submit<GateUpSwiglu>(
            runtime, execution::RecordingPolicy::DeviceOnly, config, input, gate_up_weight, activation);
        INFINILM_TRACE_OP(GateUpSwiGLU, activation);
    }
#endif
    if (!fused) {
        auto gate_up = mate_projection(runtime, input, gate_up_weight);
        layers::mlp::packed_activation_into(runtime, activation, gate_up);
    }
    auto output = mate_projection(runtime, activation, down_weight)->view(hidden_states->shape());
    if (comm_) {
        engine::distributed::allreduce_(runtime, output, output, infinicclSum, comm_);
    }
    return output;
}

InfinilmModel::Output FM9GForCausalLM::forward(
    const Input &input, global_state::ForwardContext &context) const {
    if (mate_lm_head_ && !input.sample_all_positions && context.runtime && input.input_ids
        && (*input.input_ids)->ndim() == 2 && (*input.input_ids)->size(1) == 1 && (*input.input_ids)->size(0) <= 16) {
        auto &runtime = *context.runtime;
        auto hidden = model_->forward(input, context);
        const auto batch = hidden->size(0);
        auto rows = hidden->contiguous(runtime)->view({batch, hidden->size(2)});
        if (head_weight_shard_) {
            const auto vocabulary = lm_head_->weight()->size(0);
            const auto width = head_weight_shard_->size(0);
            auto local = mate_projection(runtime, rows, head_weight_shard_);
            auto logits = runtime::Tensor::empty(runtime, {batch, vocabulary}, local->dtype());
            execution::submit<infini::ops::Fill>(
                runtime, execution::RecordingPolicy::DeviceOnly, infini::ops::Fill::DefaultConfig(runtime.device().type()),
                logits, 0.0, logits);
            const auto begin = head_rank_ * width;
            const auto valid = std::min(width, vocabulary - std::min(begin, vocabulary));
            if (valid) {
                logits->narrow({{1, begin, valid}})->copy_from(runtime, local->narrow({{1, 0, valid}}));
            }
            // Each vocabulary entry has one owner; summing the disjoint shards restores the full logits.
            engine::distributed::allreduce_(runtime, logits, logits, infinicclSum, head_comm_);
            return {logits->view({batch, 1, vocabulary}), hidden};
        }
        auto logits = mate_projection(runtime, rows, lm_head_->weight());
        return {logits->view({batch, 1, logits->size(1)}), hidden};
    }
    const auto &prefill = context.attn_metadata.static_prefill_host;
    if (!prefill || input.sample_all_positions || !input.input_offsets || !lm_head_ || !context.runtime) {
        return TextCausalLM<FM9GModel>::forward(input, context);
    }

    auto &runtime = *context.runtime;
    auto hidden = model_->forward(input, context);
    auto last = hidden->narrow({{1, prefill->query_length - 1, 1}})->contiguous(runtime);
    return {logits_from_hidden(runtime, last), hidden};
}

void FM9GForCausalLM::process_weights_after_loading(runtime::Runtime &runtime, bool pre_transpose) {
    InfinilmModel::process_weights_after_loading(runtime, pre_transpose);
    mate_lm_head_ = false;
    head_weight_shard_ = {};
    if (!pre_transpose && lm_head_ && runtime.device().type() == runtime::Device::Type::kMoore
        && lm_head_->output_dtype() == runtime::DataType::kBFloat16 && lm_head_->alpha() == 1.0f
        && model_config_->get<std::string>("model_type") != "minicpm") {
        const auto providers = infini::ops::Gemm::active_implementation_indices(runtime.device().type());
        mate_lm_head_ = std::find(providers.begin(), providers.end(), kMateGemmImplementation) != providers.end();
    }
    if (mate_lm_head_ && head_comm_ && head_ranks_ > 1) {
        const auto weight = lm_head_->weight();
        const auto vocabulary = weight->size(0);
        constexpr size_t alignment = 16;
        const auto group = head_ranks_ * alignment;
        const auto width = (vocabulary + group - 1) / group * alignment;
        const auto begin = head_rank_ * width;
        const auto rows = std::min(width, vocabulary - std::min(begin, vocabulary));
        if (rows == width) {
            head_weight_shard_ = weight->narrow({{0, begin, width}});
        } else {
            auto padded = runtime::Tensor::empty_parameter(runtime, {width, weight->size(1)}, weight->dtype());
            runtime.setDeviceMemory(padded->data(), 0, padded->nbytes());
            if (rows) {
                padded->narrow({{0, 0, rows}})->copy_from(runtime, weight->narrow({{0, begin, rows}}));
            }
            runtime.syncStream();
            head_weight_shard_ = padded;
        }
    }
}

void FM9GAttention::process_weights_after_loading(runtime::Runtime &runtime, bool pre_transpose) {
    if (!direct_prefill_) {
        return;
    }
    const auto device = runtime.device().type();
#ifdef INFINI_OPS_BASE_SCALED_DOT_PRODUCT_ATTENTION_H_
    const auto attention_providers = infini::ops::ScaledDotProductAttention::active_implementation_indices(device);
    dense_prefill_attention_ = std::find(attention_providers.begin(), attention_providers.end(),
                                         kDenseAttentionImplementation)
                            != attention_providers.end();
#endif
#ifdef INFINI_OPS_BASE_LINEAR_H_
    fused_qkv_bias_ = false;
    if (!pre_transpose && qkv_proj_->has_bias() && qkv_proj_->alpha() == 1.0f
        && qkv_proj_->get_quantization()->get_quant_scheme() == quantization::QuantScheme::NONE
        && !infini::ops::Linear::active_implementation_indices(device).empty()) {
        const auto weight = execution::detail::view(qkv_proj_->weight());
        const std::optional<infini::ops::Tensor> bias{execution::detail::view(qkv_proj_->bias())};
        const infini::ops::Tensor input{nullptr, {1, weight.size(1)}, weight.dtype(), runtime.device()};
        const infini::ops::Tensor output{nullptr, {1, weight.size(0)}, weight.dtype(), runtime.device()};
        const auto config = infini::ops::Linear::DefaultConfig(device);
        fused_qkv_bias_ = infini::ops::Linear::CanMake(config, input, weight, bias, output)
                       && infini::ops::Linear::Make(config, input, weight, bias, output)->capture_safe();
    }
#endif
    if (!pre_transpose && o_proj_->alpha() == 1.0f && !o_proj_->has_bias()
        && o_proj_->get_quantization()->get_quant_scheme() == quantization::QuantScheme::NONE) {
        const auto providers = infini::ops::Gemm::active_implementation_indices(device);
        mate_output_projection_ = std::find(providers.begin(), providers.end(), kMateGemmImplementation) != providers.end();
    }
}

runtime::Tensor FM9GAttention::forward_strided_decode(const runtime::Tensor &q, const runtime::Tensor &k,
                                                      const runtime::Tensor &v, global_state::ForwardContext &context,
                                                      const runtime::Tensor &projection_input,
                                                      const runtime::Tensor &positions) const {
    const auto &metadata = context.attn_metadata;
    if (q->is_contiguous() || !metadata.static_decode_host || !metadata.past_sequence_lengths) {
        return {};
    }

    auto &runtime = *context.runtime;
    auto pages = context.kv_cache_vec.at(layer_idx_)->permute({0, 1, 3, 2, 4});
    auto k_cache = pages->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache = pages->narrow({{0, 1, 1}})->squeeze(0);
    const auto cache_rows = (*metadata.block_tables)->view({q->size(0)});
    const bool fused_append = static_cast<bool>(projection_input);
#ifndef INFINI_OPS_BASE_INTERNAL_BIAS_ROPE_AND_CACHE_H_
    if (fused_append) {
        return {};
    }
#endif

    auto out = runtime::Tensor::empty(runtime, q->shape(), q->dtype());
    const auto &window = attn_->window_size();
    const auto bound = layers::attention::detail::check_kvcache(
        runtime, out, q, k_cache, v_cache, *metadata.total_sequence_lengths, *metadata.block_tables,
        std::nullopt, window[0] >= 0 ? metadata.logical_kv_upper_bound : 0);
    infini::ops::FlashAttnWithKvcacheConfig config(bound);
    config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const std::optional<runtime::Tensor> none;
    // The fused write uses the past lengths. Attention reads the resulting cache at the total lengths.
    const auto args = std::make_tuple(q, k_cache, v_cache, fused_append ? none : std::optional{k},
                                      fused_append ? none : std::optional{v}, none, none,
                                      fused_append ? metadata.total_sequence_lengths : metadata.past_sequence_lengths,
                                      std::optional{cache_rows}, none, none, none, std::optional<double>{scale}, true,
                                      window, 0.0, true, int64_t{0}, false, out, none);
    if (!std::apply([&](const auto &...a) {
            return infini::ops::FlashAttnWithKvcache::CanMake(config, execution::detail::view(a)...);
        },
                    args)) {
        return {};
    }

#ifdef INFINI_OPS_BASE_INTERNAL_BIAS_ROPE_AND_CACHE_H_
    if (fused_append) {
        using infini::ops::internal::BiasRopeAndCache;
        const auto rows = projection_input->view({q->size(0), projection_input->size(2)});
        const auto weight = qkv_proj_->weight();
        const auto accumulation = runtime::Tensor::empty(runtime, {rows->size(0), weight->size(0)}, runtime::DataType::kFloat32);
        const auto append_config = infini::ops::Config::Automatic();
        const auto append_args = std::make_tuple(accumulation, qkv_proj_->bias(), rotary_emb_->cos_cache(), rotary_emb_->sin_cache(),
                                                 positions, *metadata.past_sequence_lengths, cache_rows, q, k_cache, v_cache);
        if (!std::apply([&](const auto &...a) {
                return BiasRopeAndCache::CanMake(append_config, execution::detail::view(a)...);
            },
                        append_args)) {
            return {};
        }
        mate_projection_into(runtime, rows, weight, accumulation);
        std::apply([&](const auto &...a) {
            execution::submit<BiasRopeAndCache>(runtime, execution::RecordingPolicy::DeviceOnly, append_config, a...);
        },
                   append_args);
    }
#endif
    std::apply([&](const auto &...a) {
        execution::submit<infini::ops::FlashAttnWithKvcache>(runtime, execution::RecordingPolicy::DeviceOnly, config, a...);
    },
               args);
    INFINILM_TRACE_OP(MhaKVCache, out);
    return out->view({q->size(0), 1, num_attention_heads_ * head_dim_});
}

runtime::Tensor FM9GAttention::project_decode(runtime::Runtime &runtime, const runtime::Tensor &attended,
                                              const runtime::Shape &shape) const {
    const auto rows = attended->view({shape[0], num_attention_heads_ * head_dim_});
    auto output = mate_projection(runtime, rows, o_proj_->weight())->view(shape);
    if (comm_) {
        engine::distributed::allreduce_(runtime, output, output, infinicclSum, comm_);
    }
    return output;
}

runtime::Tensor FM9GAttention::forward(const runtime::Tensor &positions, const runtime::Tensor &hidden_states,
                                       global_state::ForwardContext &context) const {
    const auto &metadata = context.attn_metadata;
    const auto &prefill = metadata.static_prefill_host;
    if (!direct_prefill_ || context.runtime != construction_owner_
        || positions->ndim() != 2
        || positions->size(0) != hidden_states->size(0) || positions->size(1) != hidden_states->size(1)) {
        return Attention::forward(positions, hidden_states, context);
    }
    auto &runtime = *context.runtime;
    const auto batch = hidden_states->size(0);
    const auto length = hidden_states->size(1);
    const bool mate_decode = mate_output_projection_ && length == 1 && batch <= 16;
    if (!mate_decode && (!prefill || prefill->past != 0 || !metadata.input_offsets || !metadata.cu_seqlens || runtime.isGraphRecording())) {
        return Attention::forward(positions, hidden_states, context);
    }
    const auto q_heads = num_attention_heads_;
    const auto kv_heads = num_key_value_heads_;
    auto input = hidden_states;
    const auto rope_positions = positions->contiguous(runtime);
    if (mate_decode && fused_qkv_bias_ && metadata.static_decode_host && input->is_contiguous()
        && input->dtype() == runtime::DataType::kBFloat16 && q_heads == kv_heads
        && rotary_emb_->algo() == layers::RoPE::Algo::GPT_NEOX && rotary_emb_->rotary_dim() == head_dim_) {
        auto query = runtime::Tensor::empty(runtime, {batch, 1, 3 * q_heads, head_dim_}, input->dtype())
                         ->narrow({{2, 0, q_heads}});
        if (auto attended = forward_strided_decode(query, {}, {}, context, input, rope_positions)) {
            return project_decode(runtime, attended, hidden_states->shape());
        }
    }
    runtime::Tensor packed;
#ifdef INFINI_OPS_BASE_LINEAR_H_
    if (fused_qkv_bias_ && input->is_contiguous()) {
        const auto weight = qkv_proj_->weight();
        const auto rows = input->view({batch * length, input->size(2)});
        const auto config = infini::ops::Linear::DefaultConfig(runtime.device().type());
        const std::optional<runtime::Tensor> bias{qkv_proj_->bias()};
        packed = runtime::Tensor::empty(runtime, {rows->size(0), weight->size(0)}, input->dtype());
        execution::submit<infini::ops::Linear>(runtime, execution::RecordingPolicy::DeviceOnly,
                                               config, rows, weight, bias, packed);
        INFINILM_TRACE_OP(Linear, packed);
    }
#endif
    if (!packed) {
        packed = qkv_proj_->forward(runtime, input);
    }
    packed = packed->view({batch, length, q_heads + 2 * kv_heads, head_dim_});
    // Q and K occupy consecutive heads and use the same position for each token.
    auto qk = packed->narrow({{2, 0, q_heads + kv_heads}});
    rotary_emb_->forward(runtime, qk, rope_positions, true);
    auto q = packed->narrow({{2, 0, q_heads}});
    auto k = packed->narrow({{2, q_heads, kv_heads}});
    auto v = packed->narrow({{2, q_heads + kv_heads, kv_heads}});
    if (mate_decode) {
        auto attended = forward_strided_decode(q, k, v, context);
        if (!attended) {
            attended = attn_->forward(q, k, v, context);
        }
        return project_decode(runtime, attended, hidden_states->shape());
    }
    const auto tokens = batch * length;
    auto flat_q = q->view({tokens, q_heads, head_dim_});
    auto flat_k = k->view({tokens, kv_heads, head_dim_});
    auto flat_v = v->view({tokens, kv_heads, head_dim_});
    auto output = runtime::Tensor::empty(runtime, flat_q->shape(), q->dtype());
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const std::optional<runtime::Tensor> none;
    auto config = infini::ops::Config::Automatic();
    config.set_implementation_index(kMateFmhaImplementation);
    const auto args = std::make_tuple(flat_q, flat_k, flat_v, *metadata.input_offsets, *metadata.cu_seqlens,
                                      none, none, static_cast<int64_t>(length), static_cast<int64_t>(length),
                                      0.0, std::optional<double>{scale}, true, attn_->window_size(), 0.0,
                                      false, false, output, none, none);
    const bool supported = std::apply([&](const auto &...a) {
        return infini::ops::FlashAttnVarlenFunc::CanMake(config, execution::detail::view(a)...);
    },
                                      args);
    if (!supported) {
        auto fallback = attn_->forward(q, k, v, context);
        return o_proj_->forward(runtime, fallback);
    }
    // The validated initial prefix already contains every visible key and value.
    // Populate the selected cache rows for decode, then consume the projections directly.
    auto rows = context.kv_cache_vec.at(layer_idx_)->narrow({{1, prefill->physical_row, batch}});
    layers::attention::backends::StaticAttentionImpl cache_writer(
        q_heads, head_dim_, scale, kv_heads, layer_idx_, quantization::KVQuantAlgo::NONE);
    cache_writer.do_kv_cache_update(*attn_, k->permute({0, 2, 1, 3}), v->permute({0, 2, 1, 3}), rows, 0, runtime);
#ifdef INFINI_OPS_BASE_SCALED_DOT_PRODUCT_ATTENTION_H_
    const auto &window = attn_->window_size();
    if (dense_prefill_attention_ && window[0] == -1 && window[1] == -1) {
        const auto permuted_out = output->view({batch, length, q_heads, head_dim_})->permute({0, 2, 1, 3});
        auto dense_config = infini::ops::Config::Automatic();
        dense_config.set_implementation_index(kDenseAttentionImplementation);
        const auto dense_args = std::make_tuple(q->permute({0, 2, 1, 3}), k->permute({0, 2, 1, 3}),
                                                v->permute({0, 2, 1, 3}), none, 0.0, true,
                                                std::optional<double>{scale}, false, permuted_out);
        if (std::apply([&](const auto &...a) {
                return infini::ops::ScaledDotProductAttention::CanMake(dense_config, execution::detail::view(a)...);
            },
                       dense_args)) {
            std::apply([&](const auto &...a) {
                execution::submit<infini::ops::ScaledDotProductAttention>(
                    runtime, execution::RecordingPolicy::DeviceOnly, dense_config, a...);
            },
                       dense_args);
            INFINILM_TRACE_OP(ScaledDotProductAttention, output);
            auto attended = output->view({batch, length, q_heads * head_dim_});
            return o_proj_->forward(runtime, attended);
        }
    }
#endif
    std::apply([&](const auto &...a) {
        execution::submit<infini::ops::FlashAttnVarlenFunc>(runtime, execution::RecordingPolicy::DeviceOnly, config, a...);
    },
               args);
    INFINILM_TRACE_OP(MultiheadAttentionVarlen, output);
    output = output->view({batch, length, q_heads * head_dim_});
    return o_proj_->forward(runtime, output);
}

std::shared_ptr<infinilm::config::ModelConfig> create_fm9g_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    nlohmann::json &config_json = model_config->get_config_json();
    if (!config_json.contains("head_dim")) {
        size_t head_dim = model_config->get<size_t>("hidden_size") / model_config->get<size_t>("num_attention_heads");
        config_json["head_dim"] = head_dim;
    }
    return model_config;
}

} // namespace infinilm::models::fm9g

namespace {

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    fm9g,
    infinilm::models::fm9g::FM9GForCausalLM,
    infinilm::models::fm9g::create_fm9g_model_config);

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    fm9g7b,
    infinilm::models::fm9g::FM9GForCausalLM,
    infinilm::models::fm9g::create_fm9g_model_config);

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    minicpm,
    infinilm::models::fm9g::FM9GForCausalLM,
    infinilm::models::fm9g::create_fm9g_model_config);

} // namespace
