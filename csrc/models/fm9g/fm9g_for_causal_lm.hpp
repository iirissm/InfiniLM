#pragma once

#include "../../layers/common_modules.hpp"
#include <algorithm>
#include <base/gemm.h>
#include <cmath>
#include <exception>
#include <memory>

namespace infinilm::models::fm9g {

inline constexpr size_t kMateGemmImplementation = 16;
inline constexpr size_t kPackedSiluAndMulImplementation = 1;

// FM9GAttention: extends shared Attention, sets MuP alpha on o_proj
class FM9GAttention : public infinilm::layers::attention::Attention {
public:
    FM9GAttention(infinilm::runtime::Runtime &runtime,
                  std::shared_ptr<infinilm::config::ModelConfig> model_config,
                  size_t layer_idx,
                  const engine::distributed::RankInfo &rank_info,
                  backends::AttentionBackend attention_backend,
                  const layers::moe::EPConfig &ep_config)
        : Attention(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config),
          direct_prefill_(runtime.device().type() == runtime::Device::Type::kMoore
                          && attention_backend == backends::AttentionBackend::STATIC_ATTN
                          && model_config->get_kv_quant_scheme() == quantization::KVQuantAlgo::NONE
                          && model_config->get_dtype() == runtime::DataType::kBFloat16
                          && model_config->get<std::string>("model_type") != "minicpm"),
          comm_(rank_info.tp_size > 1 ? rank_info.comm : nullptr) {
        try {
            float scale_depth = model_config->get_or<float>("scale_depth", 1.0f);
            if (scale_depth != 1.0f) {
                size_t num_hidden_layers = model_config->get<size_t>("num_hidden_layers");
                float scale_output = scale_depth / std::sqrt(static_cast<float>(num_hidden_layers));
                o_proj_->set_alpha(scale_output);
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
    runtime::Tensor forward(const runtime::Tensor &positions, const runtime::Tensor &hidden_states,
                            global_state::ForwardContext &context) const;
    void process_weights_after_loading(runtime::Runtime &runtime, bool pre_transpose) override;

private:
    runtime::Tensor forward_strided_decode(const runtime::Tensor &q, const runtime::Tensor &k,
                                           const runtime::Tensor &v, global_state::ForwardContext &context,
                                           const runtime::Tensor &projection_input = {},
                                           const runtime::Tensor &positions = {}) const;
    runtime::Tensor project_decode(runtime::Runtime &runtime, const runtime::Tensor &attended,
                                   const runtime::Shape &shape) const;

    bool direct_prefill_;
    bool dense_prefill_attention_ = false;
    infinicclComm_t comm_;
    bool mate_output_projection_ = false;
    bool fused_qkv_bias_ = false;
};

// FM9GMLP: extends shared MLP, sets MuP alpha on down_proj
class FM9GMLP : public infinilm::layers::mlp::MLP {
public:
    FM9GMLP(infinilm::runtime::Runtime &runtime,
            std::shared_ptr<infinilm::config::ModelConfig> model_config,
            size_t layer_idx,
            const engine::distributed::RankInfo &rank_info,
            backends::AttentionBackend attention_backend,
            const layers::moe::EPConfig &ep_config)
        : MLP(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config),
          comm_(rank_info.tp_size > 1 ? rank_info.comm : nullptr) {
        try {
            float scale_depth = model_config->get_or<float>("scale_depth", 1.0f);
            if (scale_depth != 1.0f) {
                size_t num_hidden_layers = model_config->get<size_t>("num_hidden_layers");
                float scale_down = scale_depth / std::sqrt(static_cast<float>(num_hidden_layers));
                down_proj_->set_alpha(scale_down);
            }
            if (runtime.device().type() == runtime::Device::Type::kMoore
                && attention_backend == backends::AttentionBackend::STATIC_ATTN
                && model_config->get_dtype() == runtime::DataType::kBFloat16
                && model_config->get<std::string>("model_type") != "minicpm") {
                const auto providers = infini::ops::SiluAndMul::active_implementation_indices(runtime.device().type());
                packed_prefill_activation_ = std::find(providers.begin(), providers.end(), kPackedSiluAndMulImplementation) != providers.end();
            }
            if (runtime.device().type() == runtime::Device::Type::kMoore
                && !use_bias_ && down_proj_->alpha() == 1.0f
                && model_config->get_dtype() == runtime::DataType::kBFloat16
                && gate_up_proj_->get_quantization()->get_quant_scheme() == quantization::QuantScheme::NONE
                && model_config->get<std::string>("model_type") != "minicpm") {
                const auto providers = infini::ops::Gemm::active_implementation_indices(runtime.device().type());
                mate_decode_ = std::find(providers.begin(), providers.end(), kMateGemmImplementation) != providers.end();
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }

    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &hidden_states) const;

private:
    infinicclComm_t comm_;
    bool packed_prefill_activation_ = false;
    bool mate_decode_ = false;
};

using FM9GDecoderLayer = infinilm::layers::causal_lm_templates::TextDecoderLayer<FM9GAttention, FM9GMLP>;

using FM9GModel = infinilm::layers::causal_lm_templates::TextModel<FM9GDecoderLayer, true>;

// FM9GForCausalLM: extends TextCausalLM, sets MuP alpha on lm_head
class FM9GForCausalLM : public infinilm::layers::causal_lm_templates::TextCausalLM<FM9GModel> {
public:
    Output forward(const Input &input, global_state::ForwardContext &context) const override;
    void process_weights_after_loading(runtime::Runtime &runtime, bool pre_transpose) override;

    FM9GForCausalLM(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config)
        : TextCausalLM<FM9GModel>(runtime, model_config, rank_info, attention_backend, ep_config),
          head_rank_(rank_info.tp_rank), head_ranks_(rank_info.tp_size),
          head_comm_(rank_info.pp_size == 1 ? rank_info.comm : nullptr) {
        try {
            if (model_config->get_config_json().contains("dim_model_base")) {
                float dim_model_base = model_config->get<float>("dim_model_base");
                size_t hidden_size = model_config->get<size_t>("hidden_size");
                float scale_lm_head = dim_model_base / static_cast<float>(hidden_size);
                if (this->lm_head_) {
                    this->lm_head_->set_alpha(scale_lm_head);
                }
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }

private:
    bool mate_lm_head_ = false;
    const size_t head_rank_;
    const size_t head_ranks_;
    const infinicclComm_t head_comm_;
    runtime::Tensor head_weight_shard_;
};

} // namespace infinilm::models::fm9g

namespace infinilm::models::fm9g {

std::shared_ptr<infinilm::config::ModelConfig> create_fm9g_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::fm9g
