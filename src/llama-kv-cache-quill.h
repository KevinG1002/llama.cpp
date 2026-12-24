#pragma once

#include "llama-kv-cache.h"

#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <vector>

//
// llama_kv_cache_quill
//

// KV cache with per-head eviction, ref: https://arxiv.org/abs/2612.08713
//
// each stream has n_budget + n_chunk cells:
//   - [0, n_budget)                   retained: each KV head keeps its own tokens, so a cell holds different tokens in different heads
//   - [n_budget, n_budget + n_chunk)  chunk:    a cell holds the same token in all heads
//
// when a stream is full, each head scores its pairs and keeps the best n_budget of them
// a retained pair is older than any token of the chunk, so one mask is correct for all heads

class llama_kv_cache_quill : public llama_kv_cache {
public:
    llama_kv_cache_quill(
            const llama_model & model,
            const llama_cparams & cparams,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    ~llama_kv_cache_quill() = default;

    // cells for the retained pairs of each head, 0 if the whole context fits without eviction
    static uint32_t get_n_budget(const llama_cparams & cparams);

    // throws if the model or the context cannot use the eviction
    static void check_support(const llama_model & model, const llama_cparams & cparams, ggml_type type_k, ggml_type type_v);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    // returns false if the range has evicted tokens and is not the whole sequence
    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    // the first position that seq_rm can remove, the older ones are not complete
    llama_pos seq_pos_min(llama_seq_id seq_id) const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache_quill specific API
    //

    uint32_t get_n_budget() const { return n_budget; }
    uint32_t get_n_evict(uint32_t strm) const { return streams[strm].n_evict; }

    ggml_tensor * get_v_storage(int32_t il) const;
    ggml_tensor * get_q_sum_storage(int32_t il) const;
    ggml_tensor * get_q_cov_storage(int32_t il) const;

    // positions of the pairs in the retained cells of a KV head, empty before the first eviction
    std::vector<llama_pos> get_retained_pos(uint32_t strm, int32_t il, uint32_t ih) const;

    // add the queries of the ubatch to the statistics of the chunk
    //   q_cur   [n_embd_head, n_head, n_tokens]: the queries as the attention uses them
    //   neg_pos [n_tokens], weight [1, 1, n_tokens], keep [1, 1, 1, n_stream]: see llm_graph_input_kv_quill
    void build_query_stats(
            ggml_context * ctx,
             ggml_cgraph * gf,
             ggml_tensor * q_cur,
             ggml_tensor * neg_pos,
             ggml_tensor * weight,
             ggml_tensor * keep,
                   float   kq_scale,
                 int32_t   il,
         const slot_info & sinfo);

    // weight of a token in the statistics
    float get_query_weight(uint32_t cell, llama_pos pos) const;

    // run the eviction step of a stream
    bool evict(uint32_t strm);

    // account for the tokens that a ubatch adds to the chunk
    // returns false if the statistics have to restart with this ubatch
    bool add_queries(uint32_t strm, const std::vector<uint32_t> & idxs);

private:
    struct quill_layer {
        // sum of q and q*q^T over the chunk, for the queries without RoPE
        ggml_tensor * q_sum; // F32 [n_embd_head,           1, n_head_kv, n_stream]
        ggml_tensor * q_cov; // F32 [n_embd_head, n_embd_head, n_head_kv, n_stream]

        float kq_scale = 0.0f;

        uint32_t ih0 = 0; // index of the first head of the layer in the per-head arrays
    };

    struct quill_stream {
        uint32_t n_evict   = 0; // eviction steps since the stream was empty
        uint32_t n_queries = 0; // tokens in the query statistics

        llama_pos pos_chunk = 0; // position of the first token after the last eviction

        std::vector<llama_pos> pos;    // [n_heads][n_budget] positions of the retained pairs
        std::vector<float>     spread; // [n_heads] set by the first eviction
    };

    const llama_cparams & cparams;

    const uint32_t n_budget;
    const uint32_t n_chunk;
    const uint32_t n_sink;

    uint32_t n_heads = 0; // KV heads of all layers

    std::vector<quill_layer>  qlayers;
    std::vector<quill_stream> streams;

    // the backends of the context, set by init_update()
    llama_context * lctx = nullptr;

    // separate from the scheduler of the context, so that an eviction does not invalidate its graph
    ggml_backend_sched_ptr sched;

    // fixed random draws, by head size
    std::map<int64_t, std::vector<float>> rnd_normal; // [n_dim][n_embd_head_k]
    std::map<int64_t, std::vector<float>> rnd_sign;   // [n_embd_head_v, n_dim]
    std::vector<float>                    rnd_phase;  // [n_dim]

    static constexpr size_t MAX_NODES = 16384;

    using set_inputs_cb = std::function<void()>;

    bool compute(ggml_cgraph * gf, const set_inputs_cb & set_inputs);

    // average of the RoPE over the next positions, as a matrix for queries from q_cov
    // res[il] is set for each layer, layers with the same RoPE share the data
    bool calc_future_rope(llama_pos pos, std::vector<std::shared_ptr<std::vector<double>>> & res);

    // roots[ih]: L with L*L^T = covariance of the queries in the basis of the stored keys, [n_embd_head][n_embd_head]
    bool calc_query_roots(uint32_t strm, std::vector<std::vector<float>> & roots);

    // variance of the projections of the keys on the query roots
    bool calc_spread(uint32_t strm, uint32_t n_kv, const std::vector<std::vector<float>> & roots);

    // scores[ih]: scores of the pairs in the cells [n_sink, n_kv)
    bool calc_scores(uint32_t strm, uint32_t n_kv, const std::vector<std::vector<float>> & roots, std::vector<std::vector<float>> & scores);

    // keep the best pairs of each head: the pairs of the chunk move into the cells of the evicted ones
    bool compact(uint32_t strm, uint32_t n_kv, const std::vector<std::vector<float>> & scores);

    ggml_tensor * view_head(ggml_context * ctx, ggml_tensor * t, int64_t n_head, int64_t ih, uint32_t strm, uint32_t n_kv) const;

    void state_write_stream(llama_io_write_i & io, uint32_t strm) const;
    void state_read_stream (llama_io_read_i  & io, uint32_t strm);

    bool can_rm(uint32_t strm, llama_pos p0, llama_pos p1) const;

    void reset_stream(uint32_t strm);
    void reset_empty_streams();
};

class llama_kv_cache_quill_context : public llama_kv_cache_context {
public:
    using llama_kv_cache_context::llama_kv_cache_context;

    // full-cache context
    llama_kv_cache_quill_context(llama_kv_cache_quill * kv);

    // batch processing context
    // evict: for each ubatch, the streams that need an eviction step before it
    llama_kv_cache_quill_context(
            llama_kv_cache_quill * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches,
            std::vector<std::vector<uint32_t>> evict);

    bool apply() override;

    const std::vector<llama_ubatch> & get_ubatches() const { return ubatches; }

    void build_query_stats(
            ggml_context * ctx,
             ggml_cgraph * gf,
             ggml_tensor * q_cur,
             ggml_tensor * neg_pos,
             ggml_tensor * weight,
             ggml_tensor * keep,
                   float   kq_scale,
                 int32_t   il) const;

    uint32_t get_n_stream_ubatch() const;

    void set_input_query_stats(ggml_tensor * neg_pos, ggml_tensor * weight, ggml_tensor * keep, const llama_ubatch * ubatch) const;

private:
    llama_kv_cache_quill * kv_quill = nullptr;

    std::vector<std::vector<uint32_t>> evict;

    std::vector<float> keep; // [n_stream] of the current ubatch
};
