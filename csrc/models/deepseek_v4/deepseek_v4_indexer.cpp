#include "deepseek_v4_indexer.hpp"
#include "deepseek_v4_decode_graph.hpp"
#include "deepseek_v4_ops.hpp"

namespace infinilm::models::deepseek_v4 {
DeepseekV4Indexer::DeepseekV4Indexer(Runtime &runtime, const config::ModelConfig &config)
    : heads_(config.get<size_t>("index_n_heads")), topk_(config.get<size_t>("index_topk")) {
    wq_b_ = bind_child("wq_b", std::make_shared<nn::BaseLinear>(runtime, config.get<size_t>("q_lora_rank"), heads_ * 128,
                                                                config.get_quantization_method(), false, DataType::kBFloat16));
    weights_proj_ = bind_weight("weights_proj.weight", weights::Weight(runtime, {heads_, config.get<size_t>("hidden_size")}, DataType::kBFloat16));
    float factors[] = {static_cast<float>(std::pow(128.0, -0.5)), static_cast<float>(std::pow(static_cast<double>(heads_), -0.5))};
    factors_ = Tensor::empty(runtime, {2}, DataType::kFloat32);
    factors_->copy_from(runtime, Tensor::from_blob(factors, {2}, DataType::kFloat32, {runtime::Device::Type::kCpu, 0}));
    compressor_ = bind_child("compressor", std::make_shared<DeepseekV4Compressor>(runtime, config, 4, 128, true));
}

DeepseekV4Indexer::Projection DeepseekV4Indexer::project(Runtime &runtime, const Tensor &x, const Tensor &qr,
                                                         const Tensor &positions, const Tensor &table, bool select) const {
    Projection out;
    out.compressed = compressor_->project(runtime, x);
    if (select) {
        auto query_input = qr;
        auto query = cast(runtime, wq_b_->forward(runtime, query_input), DataType::kFloat32)->view({x->size(0), heads_, 128});
        rope(runtime, query, positions, table);
        out.query = Tensor::empty(runtime, query->shape(), DataType::kUInt8);
        auto scales = Tensor::empty(runtime, {x->size(0), heads_, 1}, DataType::kFloat32);
        const auto type = runtime.device().type();
        execution::submit<infini::ops::BlockQuant>(runtime, infini::ops::BlockQuant::DefaultConfig(type),
                                                   query, int64_t{128}, out.query, scales);
        out.weights = cast(runtime, deepseek_v4::project(runtime, x, weights_proj_), DataType::kFloat32);
        execution::submit<infini::ops::Mul>(runtime, infini::ops::Mul::DefaultConfig(type), out.weights, scales->view({x->size(0), heads_}), out.weights);
        execution::submit<infini::ops::Mul>(runtime, infini::ops::Mul::DefaultConfig(type), out.weights, factors_->narrow({{0, 0, 1}}), out.weights);
        execution::submit<infini::ops::Mul>(runtime, infini::ops::Mul::DefaultConfig(type), out.weights, factors_->narrow({{0, 1, 1}}), out.weights);
    }
    return out;
}

std::vector<Tensor> DeepseekV4Indexer::forward(Runtime &runtime, const std::vector<Projection> &projections,
                                               const std::vector<size_t> &starts,
                                               const std::vector<cache::DeepseekV4LayerState *> &states,
                                               const Tensor &table) const {
    std::vector<Tensor> compressed;
    std::vector<Tensor> selected_rows;
    std::vector<cache::DeepseekV4CompressState *> pool_states;
    for (size_t i = 0; i < projections.size(); ++i) {
        compressed.push_back(projections[i].compressed);
        pool_states.push_back(&states[i]->index_compressor);
    }
    auto added = compressor_->forward(runtime, compressed, starts, pool_states, table);
    const auto config = runtime.device().type();
    if (added->size(0)) {
        auto bytes = Tensor::empty(runtime, added->shape(), DataType::kUInt8);
        auto scales = Tensor::empty(runtime, {added->size(0), 1}, DataType::kFloat32);
        execution::submit<infini::ops::BlockQuant>(runtime, infini::ops::BlockQuant::DefaultConfig(config),
                                                   added, int64_t{128}, bytes, scales);
        std::vector<Tensor> sources, targets;
        size_t offset = 0;
        for (size_t i = 0; i < projections.size(); ++i) {
            const auto first = starts[i] / 4;
            const auto count = (starts[i] + projections[i].compressed->size(0)) / 4 - first;
            if (!count) {
                continue;
            }
            sources.push_back(bytes->narrow({{0, offset, count}}));
            targets.push_back(states[i]->index_keys->narrow({{0, first, count}}));
            sources.push_back(scales->narrow({{0, offset, count}})->view({count}));
            targets.push_back(states[i]->index_scales->narrow({{0, first, count}}));
            offset += count;
        }
        execution::submit<infini::ops::CopyBatch>(runtime, infini::ops::CopyBatch::DefaultConfig(config), sources, targets);
    }
    for (size_t i = 0; i < projections.size(); ++i) {
        const auto &projection = projections[i];
        const auto start = starts[i], tokens = projection.compressed->size(0), count = (start + tokens) / 4;
        auto &state = *states[i];
        // No explicit selection is needed when every completed group is visible.
        if (count <= topk_) {
            selected_rows.push_back(Tensor::empty(runtime, {tokens, 0}, DataType::kInt32));
            continue;
        }
        auto selected = Tensor::empty(runtime, {tokens, topk_}, DataType::kInt32);
        selected_rows.push_back(selected);
        auto ranges = Tensor::empty(runtime, {tokens}, DataType::kInt32);
        auto ends = state.index_row_ends->narrow({{0, start, tokens}});
        auto score_ends = Tensor::empty(runtime, {tokens}, DataType::kInt32);
        // Score the full cache segment and apply causality during selection.
        fill(runtime, ranges, 0);
        fill(runtime, score_ends, count);
        auto scores = Tensor::empty(runtime, {tokens, count}, DataType::kFloat32);
        execution::submit<infini::ops::Fp8MqaLogits>(runtime, infini::ops::Fp8MqaLogits::DefaultConfig(config), projection.query,
                                                     state.index_keys->narrow({{0, 0, count}}), state.index_scales->narrow({{0, 0, count}}),
                                                     projection.weights, ranges, score_ends, false, int64_t{0}, scores);
        execution::submit<infini::ops::SparseIndexerTopk>(runtime, infini::ops::SparseIndexerTopk::DefaultConfig(config),
                                                          scores, ranges, ends, static_cast<int64_t>(topk_), selected);
    }
    return selected_rows;
}
Tensor DeepseekV4Indexer::forward_prepared(Runtime &runtime, const Projection &p,
                                           DecodeGraphPlan &plan, size_t layer, const Tensor &table) const {
    const auto type = runtime.device().type();
    const auto &cache = plan.storage->layers[layer];
    const auto batch = plan.tokens->size(0), count = plan.tokens->size(1);
    auto added = compressor_->forward_prepared(runtime, p.compressed, plan.starts, plan.slots,
                                               cache.index_pool_kv, cache.index_pool_score, plan.storage->capacity / 4, table);
    plan.projections[layer][1] = {p.compressed, compressor_->ape()};
    auto bytes = Tensor::empty(runtime, added.values->shape(), DataType::kUInt8);
    auto scales = Tensor::empty(runtime, {added.values->size(0), 1}, DataType::kFloat32);
    execution::submit<infini::ops::BlockQuant>(runtime, infini::ops::BlockQuant::DefaultConfig(type),
                                               added.values, int64_t{128}, bytes, scales);
    execution::submit<infini::ops::CopyBatch>(runtime, infini::ops::CopyBatch::DefaultConfig(type),
                                              std::vector<Tensor>{bytes, scales}, added.slots,
                                              std::vector<Tensor>{cache.index_keys, cache.index_scales->view({cache.index_scales->numel(), 1})});
    if (!plan.mqa_scores) {
        return Tensor::empty(runtime, {batch, count, 0}, DataType::kInt32);
    }
    const auto padded = (count + 1) / 2 * 2;
    auto query = Tensor::empty(runtime, {batch, padded, heads_, 128}, DataType::kUInt8);
    auto weights = Tensor::empty(runtime, {batch, padded, heads_}, DataType::kFloat32);
    fill(runtime, query, 0);
    fill(runtime, weights, 0);
    copy(runtime, p.query->view({batch, count, heads_, 128}), query->narrow({{1, 0, count}}));
    copy(runtime, p.weights->view({batch, count, heads_}), weights->narrow({{1, 0, count}}));
    execution::submit<infini::ops::Fp8MqaLogits>(runtime, infini::ops::Fp8MqaLogits::DefaultConfig(type),
                                                 query->view({batch * padded, heads_, 128}), cache.index_keys, cache.index_scales,
                                                 weights->view({batch * padded, heads_}), plan.mqa_starts, plan.mqa_ends, false, int64_t{0}, plan.mqa_scores);
    auto selected = Tensor::empty(runtime, {batch * padded, topk_}, DataType::kInt32);
    execution::submit<infini::ops::SparseIndexerTopk>(runtime, infini::ops::SparseIndexerTopk::DefaultConfig(type),
                                                      plan.mqa_scores, plan.mqa_starts, plan.mqa_ends, static_cast<int64_t>(topk_), selected);
    return selected->view({batch, padded, topk_})->narrow({{1, 0, count}})->contiguous(runtime);
}
} // namespace infinilm::models::deepseek_v4
