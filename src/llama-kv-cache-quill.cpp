#include "llama-kv-cache-quill.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

// limits of the per-head bandwidth, from the reference implementation: https://github.com/nguyenngocbaocmt02/QUILL
static constexpr double QUILL_BANDWIDTH_MIN = 0.03;
static constexpr double QUILL_BANDWIDTH_MAX = 0.60;

static constexpr uint32_t QUILL_STATE_VERSION = 1;

static void parallel_for(size_t n, int n_threads, const std::function<void(size_t)> & fn) {
    const size_t n_workers = std::min<size_t>(n, std::max(1, n_threads));

    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i = next++; i < n; i = next++) {
            fn(i);
        }
    };

    std::vector<std::thread> workers;
    for (size_t i = 1; i < n_workers; ++i) {
        workers.emplace_back(work);
    }
    work();
    for (auto & w : workers) {
        w.join();
    }
}

// in-place Cholesky factor of a row-major matrix, only the lower triangle is used
static bool cholesky(std::vector<double> & a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        double * ai = a.data() + i*n;
        for (size_t j = 0; j <= i; ++j) {
            const double * aj = a.data() + j*n;
            double sum = ai[j];
            for (size_t k = 0; k < j; ++k) {
                sum -= ai[k]*aj[k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    return false;
                }
                ai[i] = std::sqrt(sum);
            } else {
                ai[j] = sum/aj[j];
            }
        }
    }
    return true;
}

// factor of a + jitter*I, with the smallest jitter that works
static bool cholesky_jitter(std::vector<double> & a, size_t n) {
    double scale = 0.0;
    for (size_t i = 0; i < n; ++i) {
        scale = std::max(scale, std::fabs(a[i*n + i]));
    }
    scale = std::max(scale, 1e-12);

    for (const double jitter : { 0.0, 1e-8, 1e-6, 1e-4, 1e-2 }) {
        std::vector<double> l = a;
        for (size_t i = 0; i < n; ++i) {
            l[i*n + i] += jitter*scale;
        }
        if (cholesky(l, n)) {
            a = std::move(l);
            return true;
        }
    }
    return false;
}

// inverse of a lower triangular matrix
static std::vector<double> tri_inverse(const std::vector<double> & l, size_t n) {
    std::vector<double> res(n*n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double * ri = res.data() + i*n;
        for (size_t k = 0; k < i; ++k) {
            const double   f  = l[i*n + k];
            const double * rk = res.data() + k*n;
            for (size_t j = 0; j <= k; ++j) {
                ri[j] -= f*rk[j];
            }
        }
        ri[i] = 1.0;
        const double d = 1.0/l[i*n + i];
        for (size_t j = 0; j <= i; ++j) {
            ri[j] *= d;
        }
    }
    return res;
}

// scale of the queries at a position, see llm_graph_input_attn_temp
static float attn_temp_scale(const llama_hparams & hparams, llama_pos pos) {
    if (hparams.f_attn_temp_scale == 0.0f) {
        return 1.0f;
    }
    return std::log(std::floor((pos + hparams.f_attn_temp_offset)/hparams.n_attn_temp_floor_scale) + 1.0f)*hparams.f_attn_temp_scale + 1.0f;
}

static ggml_context_ptr init_ctx(size_t n_nodes) {
    ggml_init_params params = {
        /*.mem_size   =*/ 2*n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context for the KV eviction");
    }
    return ctx;
}

static ggml_tensor * new_input(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
    ggml_set_input(t);
    return t;
}

static ggml_tensor * mul_mat_f32(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    ggml_tensor * res = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(res, GGML_PREC_F32);
    ggml_prec_set_src(res, GGML_PREC_F32, 1);
    return res;
}

template <typename T>
static void set_input(ggml_tensor * t, const std::vector<T> & data) {
    GGML_ASSERT(ggml_nbytes(t) == data.size()*sizeof(T));
    // an input that no backend reads is not allocated
    if (t->buffer) {
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
}

static std::vector<float> get_output(const ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    std::vector<float> res(ggml_nelements(t));
    ggml_backend_tensor_get(t, res.data(), 0, ggml_nbytes(t));
    return res;
}

//
// llama_kv_cache_quill
//

uint32_t llama_kv_cache_quill::get_n_budget(const llama_cparams & cparams) {
    const auto & params = cparams.kv_evict;

    const uint64_t n_budget = params.budget > 0 ? params.budget : (uint64_t) ((double) params.budget_ratio*cparams.n_ctx_seq);

    return n_budget + params.chunk >= cparams.n_ctx_seq ? 0 : n_budget;
}

[[noreturn]] static void fail(const std::string & msg) {
    throw std::runtime_error("KV eviction: " + msg);
}

void llama_kv_cache_quill::check_support(const llama_model & model, const llama_cparams & cparams, ggml_type type_k, ggml_type type_v) {
    const auto & params  = cparams.kv_evict;
    const auto & hparams = model.hparams;

    if (params.budget == 0 && !(params.budget_ratio > 0.0f && params.budget_ratio <= 1.0f)) {
        fail("the budget has to be a number of tokens or a fraction in (0, 1]");
    }
    if (params.chunk == 0 || params.quill_dim == 0 || params.quill_future == 0 || !(params.quill_ridge > 0.0f) || !(params.quill_bandwidth >= 0.0f)) {
        fail("invalid parameters");
    }

    // the archs that were checked: softmax attention over one KV cache for the non-SWA layers and at most one RoPE position per token
    switch (model.arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_GEMMA4:
            break;
        default:
            fail(std::string("not supported for architecture ") + llm_arch_name(model.arch));
    }

    if (!cparams.flash_attn) {
        fail("flash attention is required (-fa on)");
    }
    if (cparams.kv_unified && cparams.n_seq_max > 1) {
        fail("each sequence needs its own cells, disable the unified KV cache (--no-kv-unified) or use one sequence (-np 1)");
    }
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || cparams.ctx_other) {
        fail("not supported for draft contexts");
    }
    if (!cparams.causal_attn) {
        fail("causal attention is required");
    }
    if (!cparams.kv_offload_dir.empty()) {
        fail("not compatible with a KV offload dir");
    }
    if (hparams.is_mla() ||
        hparams.attn_soft_cap || hparams.f_max_alibi_bias != 0.0f || hparams.attn_temp_pow || hparams.n_pos_per_embd() > 1) {
        fail("the attention type of the model is not supported");
    }

    for (const ggml_type type : { type_k, type_v }) {
        // a move between cells goes through F32, it is lossless for these types
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16 && type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q4_0) {
            fail(std::string("not supported for cache type ") + ggml_type_name(type));
        }
    }

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        // the cache of a SWA layer has a fixed size, it needs no eviction
        if (hparams.is_swa(il)) {
            continue;
        }

        if (hparams.n_embd_head_k(il) % ggml_blck_size(type_k) != 0 || hparams.n_embd_head_v(il) % ggml_blck_size(type_v) != 0) {
            fail("the head size is not a multiple of the block size of the cache type");
        }

        const auto rp = model.get_rope_params(cparams, il);
        if (rp.n_offs != 0 || rp.k_norm) {
            fail("the RoPE of the model is not supported");
        }
    }

    const uint32_t n_budget = get_n_budget(cparams);
    if (n_budget > 0 && n_budget <= params.quill_sink) {
        fail(format("the budget (%u) has to be larger than the number of tokens that are always kept (%u)", n_budget, params.quill_sink));
    }
}

llama_kv_cache_quill::llama_kv_cache_quill(
        const llama_model & model,
        const llama_cparams & cparams,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse) :
    llama_kv_cache(
            model, no_alloc, model.hparams, type_k, type_v,
            /* v_trans   */ false,
            /* offload   */ cparams.offload_kqv,
            /* unified   */ false,
            /* kv_size   */ get_n_budget(cparams) + cparams.kv_evict.chunk,
            /* n_seq_max */ cparams.n_seq_max,
            /* n_swa     */ 0,
            /* swa_type  */ LLAMA_SWA_TYPE_NONE,
            nullptr, filter, reuse, nullptr),
    cparams(cparams),
    n_budget(get_n_budget(cparams)),
    n_chunk(cparams.kv_evict.chunk),
    n_sink(cparams.kv_evict.quill_sink) {
    GGML_ASSERT(n_budget > n_sink);

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;

    std::mt19937 rng(cparams.kv_evict.seed);

    const int64_t n_dim = cparams.kv_evict.quill_dim;

    {
        std::uniform_real_distribution<float> dist(0.0f, 6.283185307f);
        rnd_phase.resize(n_dim);
        std::generate(rnd_phase.begin(), rnd_phase.end(), [&]() { return dist(rng); });
    }

    qlayers.reserve(layers.size());

    for (const auto & layer : layers) {
        const int64_t n_head_kv     = hparams.n_head_kv(layer.il);
        const int64_t n_embd_head_k = hparams.n_embd_head_k(layer.il);
        const int64_t n_embd_head_v = hparams.n_embd_head_v(layer.il);

        const auto buft = ggml_backend_buffer_get_type(layer.k->buffer);

        auto & ctx = ctx_map[buft];
        if (!ctx) {
            ctx = init_ctx(2*layers.size());
        }

        quill_layer qlayer;
        qlayer.q_sum = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, n_embd_head_k,             1, n_head_kv, n_stream);
        qlayer.q_cov = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, n_embd_head_k, n_embd_head_k, n_head_kv, n_stream);
        qlayer.ih0   = n_heads;

        ggml_format_name(qlayer.q_sum, "quill_q_sum_l%d", layer.il);
        ggml_format_name(qlayer.q_cov, "quill_q_cov_l%d", layer.il);

        qlayers.push_back(qlayer);

        n_heads += n_head_kv;

        if (auto & rnd = rnd_normal[n_embd_head_k]; rnd.empty()) {
            std::normal_distribution<float> dist;
            rnd.resize(n_dim*n_embd_head_k);
            std::generate(rnd.begin(), rnd.end(), [&]() { return dist(rng); });
        }
        if (auto & rnd = rnd_sign[n_embd_head_v]; rnd.empty()) {
            rnd.resize(n_dim*n_embd_head_v);
            std::generate(rnd.begin(), rnd.end(), [&]() { return rng() & 1 ? 1.0f : -1.0f; });
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = ctxs_bufs.emplace(std::move(ctx), buft, "KV eviction statistics");

        LLAMA_LOG_INFO("%s: %10s statistics buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    streams.resize(n_stream);

    LLAMA_LOG_INFO("%s: n_budget = %u, n_chunk = %u, n_sink = %u, n_dim = %u, n_ctx_seq = %u\n", __func__,
            n_budget, n_chunk, n_sink, cparams.kv_evict.quill_dim, cparams.n_ctx_seq);
}

void llama_kv_cache_quill::reset_stream(uint32_t strm) {
    streams[strm] = {};
    v_heads[strm] = 0;
}

void llama_kv_cache_quill::reset_empty_streams() {
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (v_cells[s].get_used() == 0) {
            reset_stream(s);
        } else if (streams[s].n_evict > 0 && v_cells[s].used_max_p1() <= n_budget) {
            streams[s].n_queries = 0;
        }
    }
}

//
// batches
//

llama_memory_context_ptr llama_kv_cache_quill::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    auto fail = []() {
        return std::make_unique<llama_kv_cache_quill_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    };

    // tokens of the batch that are not in a ubatch yet, by stream
    std::vector<uint32_t> n_left(n_stream, 0);

    const auto & batch = balloc.get_batch();
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        // a stream has the cells of a single sequence
        if (batch.n_seq_id[i] != 1 || (uint32_t) batch.seq_id[i][0] >= n_stream) {
            LLAMA_LOG_ERROR("%s: each token must have a single sequence in [0, %u) with the KV eviction\n", __func__, n_stream);
            return fail();
        }
        n_left[batch.seq_id[i][0]]++;
    }

    std::vector<std::vector<uint32_t>> cells_free(n_stream);

    for (uint32_t s = 0; s < n_stream; ++s) {
        if (n_left[s] == 0) {
            continue;
        }

        const auto & cells = v_cells[s];
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i)) {
                cells_free[s].push_back(i);
            }
        }

        // do not split a small batch: it can have draft tokens, and these cannot be removed after an eviction
        const bool is_small = n_left[s] <= n_chunk/8;

        if ((is_small || embd_all) && cells_free[s].size() < n_left[s] &&
            cells.used_max_p1() == cells.get_used() && cells.get_used() > n_budget) {
            cells_free[s].clear();
        }

        if (embd_all && n_left[s] > (cells_free[s].empty() ? n_chunk : cells_free[s].size())) {
            LLAMA_LOG_ERROR("%s: a batch that cannot be split does not fit in the chunk (%u tokens)\n", __func__, n_chunk);
            return fail();
        }
    }

    balloc.split_reset();

    slot_info_vec_t                    sinfos;
    std::vector<llama_ubatch>          ubatches;
    std::vector<std::vector<uint32_t>> evict;

    while (true) {
        // a ubatch never crosses the end of a chunk
        uint32_t n_max = n_ubatch;
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (n_left[s] > 0) {
                n_max = std::min<uint32_t>(n_max, cells_free[s].empty() ? n_chunk : cells_free[s].size());
            }
        }

        auto ubatch = n_stream == 1 ? balloc.split_simple(n_max) : embd_all ? balloc.split_seq(n_max) : balloc.split_equal(n_max, true, 0);
        if (ubatch.n_tokens == 0) {
            break;
        }

        const uint32_t n_seqs = n_stream == 1 ? 1 : ubatch.n_seqs_unq;
        const uint32_t n_tps  = ubatch.n_tokens/n_seqs;

        slot_info sinfo;
        sinfo.s0 = LLAMA_MAX_SEQ;
        sinfo.s1 = 0;
        sinfo.resize(n_seqs);

        evict.emplace_back();

        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t strm = ubatch.seq_id_unq[s];

            auto & cur = cells_free[strm];
            if (cur.empty()) {
                evict.back().push_back(strm);

                cur.resize(n_chunk);
                std::iota(cur.begin(), cur.end(), n_budget);
            }
            GGML_ASSERT(cur.size() >= n_tps);

            sinfo.s0 = std::min(sinfo.s0, strm);
            sinfo.s1 = std::max(sinfo.s1, strm);
            sinfo.strm[s] = strm;
            sinfo.idxs[s].assign(cur.begin(), cur.begin() + n_tps);

            cur.erase(cur.begin(), cur.begin() + n_tps);
            n_left[strm] -= n_tps;
        }

        sinfos.push_back(std::move(sinfo));
        ubatches.push_back(std::move(ubatch)); // NOLINT
    }

    if (ubatches.empty() || balloc.get_n_used() < balloc.get_n_tokens()) {
        return fail();
    }

    return std::make_unique<llama_kv_cache_quill_context>(this, std::move(sinfos), std::move(ubatches), std::move(evict));
}

llama_memory_context_ptr llama_kv_cache_quill::init_full() {
    return std::make_unique<llama_kv_cache_quill_context>(this);
}

llama_memory_context_ptr llama_kv_cache_quill::init_update(llama_context * lctx, bool optimize) {
    this->lctx = lctx;

    if (!sc_info.empty()) {
        ggml_backend_sched_synchronize(lctx->get_sched());

        std::vector<uint8_t> buf;
        for (size_t i = 0; i < sc_info.ssrc.size(); ++i) {
            for (const auto & qlayer : qlayers) {
                for (ggml_tensor * t : { qlayer.q_sum, qlayer.q_cov }) {
                    buf.resize(t->nb[3]);
                    ggml_backend_tensor_get(t, buf.data(), sc_info.ssrc[i]*t->nb[3], t->nb[3]);
                    ggml_backend_tensor_set(t, buf.data(), sc_info.sdst[i]*t->nb[3], t->nb[3]);
                }
            }
        }
    }

    return llama_kv_cache::init_update(lctx, optimize);
}

//
// sequences
//

bool llama_kv_cache_quill::get_can_shift() const {
    // the positions of a retained cell are not the same in all heads
    return false;
}

void llama_kv_cache_quill::clear(bool data) {
    llama_kv_cache::clear(data);

    for (uint32_t s = 0; s < n_stream; ++s) {
        reset_stream(s);
    }
}

bool llama_kv_cache_quill::can_rm(uint32_t strm, llama_pos p0, llama_pos p1) const {
    const auto & stream = streams[strm];

    if (stream.n_evict == 0 || p0 >= stream.pos_chunk) {
        return true;
    }

    return p0 <= 0 && (p1 < 0 || p1 > v_cells[strm].seq_pos_max(strm));
}

bool llama_kv_cache_quill::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    for (uint32_t s = 0; s < n_stream; ++s) {
        if ((seq_id == -1 || seq_to_stream[seq_id] == s) && !can_rm(s, p0, p1)) {
            return false;
        }
    }

    const bool res = llama_kv_cache::seq_rm(seq_id, p0, p1);

    reset_empty_streams();

    return res;
}

void llama_kv_cache_quill::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    const auto s0 = seq_to_stream.at(seq_id_src);
    const auto s1 = seq_to_stream.at(seq_id_dst);

    if (s0 == s1) {
        LLAMA_LOG_ERROR("%s: sequences cannot share cells with the KV eviction\n", __func__);
        return;
    }

    llama_kv_cache::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    streams[s1] = streams[s0];
}

void llama_kv_cache_quill::seq_keep(llama_seq_id seq_id) {
    llama_kv_cache::seq_keep(seq_id);

    reset_empty_streams();
}

void llama_kv_cache_quill::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);

    if (shift != 0) {
        LLAMA_LOG_ERROR("%s: cannot shift the positions of sequence %d with the KV eviction\n", __func__, seq_id);
    }
}

void llama_kv_cache_quill::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);

    if (d != 1) {
        LLAMA_LOG_ERROR("%s: cannot change the positions of sequence %d with the KV eviction\n", __func__, seq_id);
    }
}

llama_pos llama_kv_cache_quill::seq_pos_min(llama_seq_id seq_id) const {
    const auto & stream = streams[seq_to_stream.at(seq_id)];

    if (stream.n_evict == 0) {
        return llama_kv_cache::seq_pos_min(seq_id);
    }

    // the chunk is empty if all of its tokens were removed
    return std::min(stream.pos_chunk, seq_pos_max(seq_id));
}

ggml_tensor * llama_kv_cache_quill::get_v_storage(int32_t il) const {
    return layers[map_layer_ids.at(il)].v;
}

ggml_tensor * llama_kv_cache_quill::get_q_sum_storage(int32_t il) const {
    return qlayers[map_layer_ids.at(il)].q_sum;
}

ggml_tensor * llama_kv_cache_quill::get_q_cov_storage(int32_t il) const {
    return qlayers[map_layer_ids.at(il)].q_cov;
}

std::vector<llama_pos> llama_kv_cache_quill::get_retained_pos(uint32_t strm, int32_t il, uint32_t ih) const {
    const auto & stream = streams[strm];
    if (stream.n_evict == 0) {
        return {};
    }

    const auto beg = stream.pos.begin() + (size_t) (qlayers[map_layer_ids.at(il)].ih0 + ih)*n_budget;

    return { beg, beg + n_budget };
}

//
// query statistics
//

float llama_kv_cache_quill::get_query_weight(uint32_t cell, llama_pos pos) const {
    // the statistics are for the queries of the chunk, at a scale of 1
    return cell < n_budget ? 0.0f : 1.0f/attn_temp_scale(hparams, pos);
}

bool llama_kv_cache_quill::add_queries(uint32_t strm, const std::vector<uint32_t> & idxs) {
    auto & stream = streams[strm];

    const bool res = stream.n_queries > 0;

    stream.n_queries += std::count_if(idxs.begin(), idxs.end(), [&](uint32_t idx) { return idx >= n_budget; });

    return res;
}

void llama_kv_cache_quill::build_query_stats(
        ggml_context * ctx,
         ggml_cgraph * gf,
         ggml_tensor * q_cur,
         ggml_tensor * neg_pos,
         ggml_tensor * weight,
         ggml_tensor * keep,
               float   kq_scale,
             int32_t   il,
     const slot_info & sinfo) {
    auto & qlayer = qlayers[map_layer_ids.at(il)];

    qlayer.kq_scale = kq_scale;

    const int64_t n_embd_head = q_cur->ne[0];
    const int64_t n_head_kv   = hparams.n_head_kv(il);
    const int64_t n_group     = q_cur->ne[1]/n_head_kv;
    const int64_t n_tokens    = q_cur->ne[2];
    const int64_t ns          = sinfo.s1 - sinfo.s0 + 1;

    ggml_tensor * q = q_cur;

    // average over the query heads that share a KV head
    if (n_group > 1) {
        q = ggml_reshape_4d(ctx, q, n_embd_head, n_group, n_head_kv, n_tokens);
        q = ggml_cont(ctx, ggml_permute(ctx, q, 1, 0, 2, 3));
        q = ggml_mean(ctx, q);
        q = ggml_reshape_3d(ctx, q, n_embd_head, n_head_kv, n_tokens);
    }

    // undo the RoPE
    const auto rp = model.get_rope_params(cparams, il);
    if (rp.n_rot > 0) {
        q = ggml_rope_ext(ctx, q, neg_pos, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    q = ggml_mul(ctx, q, weight);
    q = ggml_reshape_4d(ctx, q, n_embd_head, n_head_kv, n_tokens/ns, ns);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 1, 2, 0, 3)); // [n_tokens/ns, n_embd_head, n_head_kv, ns]

    ggml_tensor * q_sum = ggml_reshape_4d(ctx, ggml_sum_rows(ctx, q), n_embd_head, 1, n_head_kv, ns);
    ggml_tensor * q_cov = mul_mat_f32(ctx, q, q);

    auto accumulate = [&](ggml_tensor * dst, ggml_tensor * cur) {
        dst = ggml_view_4d(ctx, dst, dst->ne[0], dst->ne[1], dst->ne[2], ns, dst->nb[1], dst->nb[2], dst->nb[3], sinfo.s0*dst->nb[3]);
        cur = ggml_add(ctx, ggml_mul(ctx, dst, keep), cur);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, cur, dst));
    };

    accumulate(qlayer.q_sum, q_sum);
    accumulate(qlayer.q_cov, q_cov);
}

//
// eviction
//

bool llama_kv_cache_quill::compute(ggml_cgraph * gf, const set_inputs_cb & set_inputs) {
    if (!sched) {
        auto * sched_ctx = lctx->get_sched();

        std::vector<ggml_backend_t> backends;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched_ctx); ++i) {
            backends.push_back(ggml_backend_sched_get_backend(sched_ctx, i));
        }

        sched.reset(ggml_backend_sched_new(backends.data(), nullptr, backends.size(), MAX_NODES, false, cparams.op_offload));
    }

    ggml_backend_sched_reset(sched.get());

    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        LLAMA_LOG_ERROR("%s: failed to allocate the graph\n", __func__);
        return false;
    }

    set_inputs();

    return ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS;
}

ggml_tensor * llama_kv_cache_quill::view_head(ggml_context * ctx, ggml_tensor * t, int64_t n_head, int64_t ih, uint32_t strm, uint32_t n_kv) const {
    const int64_t n_embd_head = t->ne[0]/n_head;

    return ggml_view_2d(ctx, t, n_embd_head, n_kv - n_sink, t->nb[1],
            strm*t->nb[2] + n_sink*t->nb[1] + ih*ggml_row_size(t->type, n_embd_head));
}

bool llama_kv_cache_quill::calc_future_rope(llama_pos pos, std::vector<std::shared_ptr<std::vector<double>>> & res) {
    const int64_t n_future = cparams.kv_evict.quill_future;
    const int64_t n_step   = 64;

    res.assign(layers.size(), nullptr);

    for (size_t i = 0; i < layers.size(); ++i) {
        const int64_t n_embd_head = hparams.n_embd_head_k(layers[i].il);
        const auto    rp          = model.get_rope_params(cparams, layers[i].il);

        for (size_t j = 0; j < i && !res[i]; ++j) {
            const auto rj = model.get_rope_params(cparams, layers[j].il);
            if (n_embd_head == hparams.n_embd_head_k(layers[j].il) &&
                rp.n_rot == rj.n_rot && rp.type == rj.type && rp.factors == rj.factors &&
                rp.freq_base == rj.freq_base && rp.freq_scale == rj.freq_scale) {
                res[i] = res[j];
            }
        }
        if (res[i]) {
            continue;
        }

        auto ctx = init_ctx(1024 + 16*(n_future/n_step + 1));
        auto * gf = ggml_new_graph_custom(ctx.get(), 1024 + 16*(n_future/n_step + 1), false);

        ggml_tensor * eye = new_input(ctx.get(), GGML_TYPE_F32, n_embd_head, n_embd_head);

        std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> inp_pos;
        std::vector<std::pair<ggml_tensor *, std::vector<float>>>   inp_scale;

        auto rope = [&](llama_pos p0, int64_t n) {
            std::vector<int32_t> data(n);
            std::iota(data.begin(), data.end(), p0);
            inp_pos.emplace_back(new_input(ctx.get(), GGML_TYPE_I32, n), data);

            ggml_tensor * cur = ggml_repeat_4d(ctx.get(), eye, n_embd_head, n_embd_head, n, 1);
            if (rp.n_rot > 0) {
                cur = ggml_rope_ext(ctx.get(), cur, inp_pos.back().first, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                        rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
            }
            return cur;
        };

        // the RoPE can also scale the rotated dims, the statistics have this scale twice
        ggml_tensor * rope_0 = rope(0, 1);
        ggml_set_output(rope_0);
        ggml_build_forward_expand(gf, rope_0);

        ggml_tensor * sum = nullptr;
        for (int64_t i0 = 0; i0 < n_future; i0 += n_step) {
            const int64_t n = std::min(n_step, n_future - i0);

            std::vector<float> scale(n);
            for (int64_t k = 0; k < n; ++k) {
                scale[k] = attn_temp_scale(hparams, pos + i0 + k)/n_future;
            }
            inp_scale.emplace_back(new_input(ctx.get(), GGML_TYPE_F32, 1, 1, n), scale);

            ggml_tensor * cur = ggml_mul(ctx.get(), rope(pos + i0, n), inp_scale.back().first);
            cur = ggml_sum_rows(ctx.get(), ggml_cont(ctx.get(), ggml_permute(ctx.get(), cur, 1, 2, 0, 3)));
            sum = sum ? ggml_add(ctx.get(), sum, cur) : cur;
        }
        ggml_set_output(sum);
        ggml_build_forward_expand(gf, sum);

        const bool ok = compute(gf, [&]() {
            std::vector<float> data(n_embd_head*n_embd_head, 0.0f);
            for (int64_t k = 0; k < n_embd_head; ++k) {
                data[k*n_embd_head + k] = 1.0f;
            }
            set_input(eye, data);
            for (const auto & [t, data] : inp_pos) {
                set_input(t, data);
            }
            for (const auto & [t, data] : inp_scale) {
                set_input(t, data);
            }
        });
        if (!ok) {
            return false;
        }

        const auto data_0   = get_output(rope_0);
        const auto data_sum = get_output(sum);

        // row-major, column k is the image of the basis vector k
        res[i] = std::make_shared<std::vector<double>>(n_embd_head*n_embd_head);
        for (int64_t k = 0; k < n_embd_head; ++k) {
            const double scale = data_0[k*n_embd_head + k];
            for (int64_t r = 0; r < n_embd_head; ++r) {
                (*res[i])[r*n_embd_head + k] = data_sum[k*n_embd_head + r]/(scale*scale);
            }
        }
    }

    return true;
}

bool llama_kv_cache_quill::calc_query_roots(uint32_t strm, std::vector<std::vector<float>> & roots) {
    const auto & stream = streams[strm];

    std::vector<std::shared_ptr<std::vector<double>>> rope;
    if (!calc_future_rope(stream.pos_chunk, rope)) {
        return false;
    }

    roots.assign(n_heads, {});

    std::atomic<bool> ok{true};

    std::vector<std::pair<size_t, uint32_t>> heads; // layer, head
    std::vector<std::vector<float>> q_sum(layers.size());
    std::vector<std::vector<float>> q_cov(layers.size());

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & qlayer = qlayers[i];

        q_sum[i].resize(qlayer.q_sum->nb[3]/sizeof(float));
        q_cov[i].resize(qlayer.q_cov->nb[3]/sizeof(float));

        ggml_backend_tensor_get(qlayer.q_sum, q_sum[i].data(), strm*qlayer.q_sum->nb[3], qlayer.q_sum->nb[3]);
        ggml_backend_tensor_get(qlayer.q_cov, q_cov[i].data(), strm*qlayer.q_cov->nb[3], qlayer.q_cov->nb[3]);

        for (uint32_t ih = 0; ih < hparams.n_head_kv(layers[i].il); ++ih) {
            heads.emplace_back(i, ih);
        }
    }

    parallel_for(heads.size(), cparams.n_threads_batch, [&](size_t idx) {
        const auto [i, ih] = heads[idx];

        const size_t n  = hparams.n_embd_head_k(layers[i].il);
        const double nq = std::max(1u, stream.n_queries);
        const double sq = (double) qlayers[i].kq_scale*qlayers[i].kq_scale;

        const float * sum = q_sum[i].data() + ih*n;
        const float * cov = q_cov[i].data() + ih*n*n;

        // cur = rope * cov * rope^T
        std::vector<double> tmp(n*n, 0.0);
        std::vector<double> cur(n*n, 0.0);

        const auto & r = *rope[i];
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = 0; b < n; ++b) {
                const double f = r[a*n + b];
                // most entries are zero, the RoPE only mixes pairs of dims
                if (f == 0.0) {
                    continue;
                }
                for (size_t c = 0; c < n; ++c) {
                    tmp[a*n + c] += f*(cov[b*n + c]/nq - (sum[b]/nq)*(sum[c]/nq));
                }
            }
        }
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = 0; b < n; ++b) {
                const double f = r[a*n + b];
                if (f == 0.0) {
                    continue;
                }
                for (size_t c = 0; c < n; ++c) {
                    cur[c*n + a] += f*tmp[c*n + b];
                }
            }
        }

        double mean = 0.0;
        for (size_t a = 0; a < n; ++a) {
            mean += cur[a*n + a]/n;
        }
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = 0; b < n; ++b) {
                cur[a*n + b] *= sq;
            }
            cur[a*n + a] += 1e-5*std::max(mean*sq, 1e-12);
        }

        if (!cholesky_jitter(cur, n)) {
            ok = false;
            return;
        }

        auto & root = roots[idx];
        root.assign(n*n, 0.0f);

        // the keys of a quantized cache are rotated
        const size_t n_rot = layers[i].k_rot ? n_rot_k : 1;
        const float * rot  = layers[i].k_rot ? attn_rot_hadamard.at(n_rot).data() : nullptr;

        for (size_t a = 0; a < n; ++a) {
            const size_t a0 = a - a%n_rot;
            for (size_t k = 0; k < n_rot; ++k) {
                const double f = rot ? rot[(a - a0)*n_rot + k] : 1.0;
                for (size_t b = 0; b <= a0 + k; ++b) {
                    root[a*n + b] += f*cur[(a0 + k)*n + b];
                }
            }
        }
    });

    if (!ok) {
        LLAMA_LOG_ERROR("%s: the covariance of the queries is not valid\n", __func__);
    }

    return ok;
}

bool llama_kv_cache_quill::calc_spread(uint32_t strm, uint32_t n_kv, const std::vector<std::vector<float>> & roots) {
    auto ctx = init_ctx(MAX_NODES);
    auto * gf = ggml_new_graph_custom(ctx.get(), MAX_NODES, false);

    std::vector<ggml_tensor *> inp(n_heads);
    std::vector<ggml_tensor *> out_1(n_heads);
    std::vector<ggml_tensor *> out_2(n_heads);

    for (size_t i = 0; i < layers.size(); ++i) {
        const int64_t n_head_kv   = hparams.n_head_kv(layers[i].il);
        const int64_t n_embd_head = hparams.n_embd_head_k(layers[i].il);

        for (int64_t ih = 0; ih < n_head_kv; ++ih) {
            const size_t idx = qlayers[i].ih0 + ih;

            inp[idx] = new_input(ctx.get(), GGML_TYPE_F32, n_embd_head, n_embd_head);

            ggml_tensor * cur = mul_mat_f32(ctx.get(), view_head(ctx.get(), layers[i].k, n_head_kv, ih, strm, n_kv), inp[idx]);

            out_1[idx] = ggml_mean(ctx.get(), cur);
            out_2[idx] = ggml_mean(ctx.get(), ggml_sqr(ctx.get(), cur));

            for (auto * t : { out_1[idx], out_2[idx] }) {
                ggml_set_output(t);
                ggml_build_forward_expand(gf, t);
            }
        }
    }

    const bool ok = compute(gf, [&]() {
        for (size_t idx = 0; idx < n_heads; ++idx) {
            const size_t n = inp[idx]->ne[0];

            std::vector<float> data(n*n);
            for (size_t a = 0; a < n; ++a) {
                for (size_t b = 0; b < n; ++b) {
                    data[b*n + a] = roots[idx][a*n + b];
                }
            }
            set_input(inp[idx], data);
        }
    });
    if (!ok) {
        return false;
    }

    auto & spread = streams[strm].spread;
    spread.assign(n_heads, 0.0f);

    for (size_t idx = 0; idx < n_heads; ++idx) {
        const auto m1 = get_output(out_1[idx]);
        const auto m2 = get_output(out_2[idx]);
        for (size_t k = 0; k < m1.size(); ++k) {
            spread[idx] += std::max(0.0f, m2[k] - m1[k]*m1[k]);
        }
    }

    return true;
}

bool llama_kv_cache_quill::calc_scores(uint32_t strm, uint32_t n_kv, const std::vector<std::vector<float>> & roots, std::vector<std::vector<float>> & scores) {
    const auto & params = cparams.kv_evict;

    const int64_t n_dim = params.quill_dim;
    const float   scale = std::sqrt(2.0f/n_dim);

    scores.assign(n_heads, {});

    // a group of layers at a time, to limit the size of the graphs
    const size_t n_heads_max = 64;

    for (size_t i0 = 0, i1 = 0; i0 < layers.size(); i0 = i1) {
        std::vector<std::pair<size_t, int64_t>> heads; // layer, head
        for (i1 = i0; i1 < layers.size() && (i1 == i0 || heads.size() + hparams.n_head_kv(layers[i1].il) <= n_heads_max); ++i1) {
            for (uint32_t ih = 0; ih < hparams.n_head_kv(layers[i1].il); ++ih) {
                heads.emplace_back(i1, ih);
            }
        }

        const size_t idx0 = qlayers[i0].ih0;

        // omega = sqrt(bandwidth) * root * normal
        std::vector<std::vector<float>> omega(heads.size());
        parallel_for(heads.size(), cparams.n_threads_batch, [&](size_t k) {
            const size_t n = hparams.n_embd_head_k(layers[heads[k].first].il);

            const auto & root = roots[idx0 + k];
            const auto & rnd  = rnd_normal.at(n);

            const double bandwidth = params.quill_bandwidth > 0.0f ?
                std::clamp<double>((double) params.quill_bandwidth*streams[strm].spread[idx0 + k], QUILL_BANDWIDTH_MIN, QUILL_BANDWIDTH_MAX) : 1.0;
            const float f = std::sqrt(bandwidth);

            omega[k].resize(n_dim*n);
            for (int64_t r = 0; r < n_dim; ++r) {
                for (size_t a = 0; a < n; ++a) {
                    float sum = 0.0f;
                    for (size_t b = 0; b < n; ++b) {
                        sum += root[a*n + b]*rnd[r*n + b];
                    }
                    omega[k][r*n + a] = f*sum;
                }
            }
        });

        std::vector<ggml_tensor *> inp_omega(heads.size());
        std::map<int64_t, ggml_tensor *> inp_sign;
        ggml_tensor * inp_phase = nullptr;

        auto new_graph = [&](ggml_context * ctx) {
            inp_sign.clear();
            inp_phase = new_input(ctx, GGML_TYPE_F32, 1, n_dim);
            return ggml_new_graph_custom(ctx, MAX_NODES, false);
        };

        // [n_kv - n_sink, n_dim]
        auto build_features = [&](ggml_context * ctx, size_t k) {
            const auto [i, ih] = heads[k];
            const auto & layer = layers[i];

            const int64_t n_head_kv     = hparams.n_head_kv(layer.il);
            const int64_t n_embd_head_v = hparams.n_embd_head_v(layer.il);

            inp_omega[k] = new_input(ctx, GGML_TYPE_F32, hparams.n_embd_head_k(layer.il), n_dim);

            auto & sign = inp_sign[n_embd_head_v];
            if (!sign) {
                sign = new_input(ctx, GGML_TYPE_F32, n_embd_head_v, n_dim);
            }

            ggml_tensor * cur_k = mul_mat_f32(ctx, view_head(ctx, layer.k, n_head_kv, ih, strm, n_kv), inp_omega[k]);
            ggml_tensor * cur_v = mul_mat_f32(ctx, view_head(ctx, layer.v, n_head_kv, ih, strm, n_kv), sign);

            return ggml_scale(ctx, ggml_mul(ctx, ggml_cos(ctx, ggml_add(ctx, cur_k, inp_phase)), cur_v), scale);
        };

        auto set_inputs = [&]() {
            set_input(inp_phase, rnd_phase);
            for (const auto & [n, t] : inp_sign) {
                set_input(t, rnd_sign.at(n));
            }
            for (size_t k = 0; k < heads.size(); ++k) {
                set_input(inp_omega[k], omega[k]);
            }
        };

        // the inverse Cholesky factor of Z*Z^T + lambda*I
        std::vector<std::vector<float>> inv(heads.size());
        {
            auto   ctx = init_ctx(MAX_NODES);
            auto * gf  = new_graph(ctx.get());

            std::vector<ggml_tensor *> out(heads.size());
            for (size_t k = 0; k < heads.size(); ++k) {
                ggml_tensor * z = build_features(ctx.get(), k);

                out[k] = mul_mat_f32(ctx.get(), z, z);
                ggml_set_output(out[k]);
                ggml_build_forward_expand(gf, out[k]);
            }

            if (!compute(gf, set_inputs)) {
                return false;
            }

            std::vector<std::vector<float>> gram(heads.size());
            for (size_t k = 0; k < heads.size(); ++k) {
                gram[k] = get_output(out[k]);
            }

            std::atomic<bool> ok{true};
            parallel_for(heads.size(), cparams.n_threads_batch, [&](size_t k) {
                std::vector<double> cur(gram[k].begin(), gram[k].end());

                double lambda = 0.0;
                for (int64_t r = 0; r < n_dim; ++r) {
                    lambda += cur[r*n_dim + r];
                }
                lambda *= params.quill_ridge/(n_kv - n_sink);

                for (int64_t r = 0; r < n_dim; ++r) {
                    cur[r*n_dim + r] += lambda;
                }

                if (!cholesky_jitter(cur, n_dim)) {
                    ok = false;
                    return;
                }

                const auto res = tri_inverse(cur, n_dim);
                inv[k].assign(res.begin(), res.end());
            });

            if (!ok) {
                LLAMA_LOG_ERROR("%s: the features are not valid\n", __func__);
                return false;
            }
        }

        // z^T * (Z*Z^T + lambda*I)^-1 * z = |inv * z|^2
        {
            auto   ctx = init_ctx(MAX_NODES);
            auto * gf  = new_graph(ctx.get());

            std::vector<ggml_tensor *> inp_inv(heads.size());
            std::vector<ggml_tensor *> out    (heads.size());
            for (size_t k = 0; k < heads.size(); ++k) {
                ggml_tensor * z = build_features(ctx.get(), k);

                inp_inv[k] = new_input(ctx.get(), GGML_TYPE_F32, n_dim, n_dim);

                ggml_tensor * cur = mul_mat_f32(ctx.get(), inp_inv[k], ggml_cont(ctx.get(), ggml_transpose(ctx.get(), z)));

                out[k] = ggml_sum_rows(ctx.get(), ggml_sqr(ctx.get(), cur));
                ggml_set_output(out[k]);
                ggml_build_forward_expand(gf, out[k]);
            }

            const bool ok = compute(gf, [&]() {
                set_inputs();
                for (size_t k = 0; k < heads.size(); ++k) {
                    set_input(inp_inv[k], inv[k]);
                }
            });
            if (!ok) {
                return false;
            }

            for (size_t k = 0; k < heads.size(); ++k) {
                scores[idx0 + k] = get_output(out[k]);
            }
        }
    }

    for (const auto & cur : scores) {
        if (!std::all_of(cur.begin(), cur.end(), [](float x) { return std::isfinite(x); })) {
            LLAMA_LOG_ERROR("%s: the scores are not finite\n", __func__);
            return false;
        }
    }

    return true;
}

bool llama_kv_cache_quill::compact(uint32_t strm, uint32_t n_kv, const std::vector<std::vector<float>> & scores) {
    auto & stream = streams[strm];
    auto & cells  = v_cells[strm];

    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> moves(n_heads); // src cell, dst cell

    parallel_for(n_heads, cparams.n_threads_batch, [&](size_t idx) {
        const auto & score = scores[idx];

        std::vector<uint32_t> order(n_kv - n_sink);
        std::iota(order.begin(), order.end(), 0);
        std::nth_element(order.begin(), order.begin() + (n_budget - n_sink), order.end(), [&](uint32_t a, uint32_t b) {
            return score[a] != score[b] ? score[a] > score[b] : a < b;
        });

        std::vector<bool> keep(n_kv, false);
        std::fill(keep.begin(), keep.begin() + n_sink, true);
        for (uint32_t k = 0; k < n_budget - n_sink; ++k) {
            keep[n_sink + order[k]] = true;
        }

        uint32_t dst = 0;
        for (uint32_t src = n_budget; src < n_kv; ++src) {
            if (!keep[src]) {
                continue;
            }
            while (keep[dst]) {
                ++dst;
            }
            moves[idx].emplace_back(src, dst++);
        }
    });

    auto ctx = init_ctx(MAX_NODES);
    auto * gf = ggml_new_graph_custom(ctx.get(), MAX_NODES, false);

    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> inputs;

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];

        const int64_t n_head_kv = hparams.n_head_kv(layer.il);

        // the pairs of the heads are consecutive rows
        std::vector<int32_t> src;
        std::vector<int32_t> dst;
        for (int64_t ih = 0; ih < n_head_kv; ++ih) {
            for (const auto & [cell_src, cell_dst] : moves[qlayers[i].ih0 + ih]) {
                src.push_back(((int64_t) strm*get_size() + cell_src)*n_head_kv + ih);
                dst.push_back(((int64_t) strm*get_size() + cell_dst)*n_head_kv + ih);
            }
        }
        if (src.empty()) {
            continue;
        }

        ggml_tensor * inp_src = new_input(ctx.get(), GGML_TYPE_I32, src.size());
        ggml_tensor * inp_dst = new_input(ctx.get(), GGML_TYPE_I32, dst.size());

        inputs.emplace_back(inp_src, std::move(src));
        inputs.emplace_back(inp_dst, std::move(dst));

        for (ggml_tensor * t : { layer.k, layer.v }) {
            ggml_tensor * rows = ggml_reshape_2d(ctx.get(), t, t->ne[0]/n_head_kv, n_head_kv*t->ne[1]*t->ne[2]);

            ggml_build_forward_expand(gf, ggml_set_rows(ctx.get(), rows, ggml_get_rows(ctx.get(), rows, inp_src), inp_dst));
        }
    }

    if (!inputs.empty()) {
        const bool ok = compute(gf, [&]() {
            for (const auto & [t, data] : inputs) {
                set_input(t, data);
            }
        });
        if (!ok) {
            return false;
        }
    }

    if (stream.n_evict == 0) {
        stream.pos.resize((size_t) n_heads*n_budget);
        for (size_t idx = 0; idx < n_heads; ++idx) {
            for (uint32_t c = 0; c < n_budget; ++c) {
                stream.pos[idx*n_budget + c] = cells.pos_get(c);
            }
        }
    }
    for (size_t idx = 0; idx < n_heads; ++idx) {
        for (const auto & [src, dst] : moves[idx]) {
            stream.pos[idx*n_budget + dst] = cells.pos_get(src);
        }
    }

    // the heads do not agree on the position of a retained cell, any position before the chunk gives the correct mask
    // use the last ones, so that the last position of the sequence does not change
    for (uint32_t c = 0; c < n_kv; ++c) {
        cells.rm(c);
    }
    for (uint32_t c = 0; c < n_budget; ++c) {
        cells.pos_set(c, stream.pos_chunk - n_budget + c);
        cells.seq_add(c, strm);
    }
    v_heads[strm] = n_budget;

    return true;
}

bool llama_kv_cache_quill::evict(uint32_t strm) {
    GGML_ASSERT(lctx && "the memory was not updated before the batch");

    auto & stream = streams[strm];

    const auto & cells = v_cells[strm];

    const uint32_t n_kv = cells.get_used();
    GGML_ASSERT(n_kv > n_budget && n_kv == cells.used_max_p1());

    ggml_backend_sched_synchronize(lctx->get_sched());

    const int64_t t_start_us = ggml_time_us();

    stream.pos_chunk = cells.seq_pos_max(strm) + 1;

    std::vector<std::vector<float>> roots;
    if (!calc_query_roots(strm, roots)) {
        return false;
    }

    const int64_t t_roots_us = ggml_time_us();

    if (stream.n_evict == 0 && !calc_spread(strm, n_kv, roots)) {
        return false;
    }

    std::vector<std::vector<float>> scores;
    if (!calc_scores(strm, n_kv, roots, scores)) {
        return false;
    }

    const int64_t t_scores_us = ggml_time_us();

    if (!compact(strm, n_kv, scores)) {
        return false;
    }

    const int64_t t_end_us = ggml_time_us();

    stream.n_evict++;
    stream.n_queries = 0;

    LLAMA_LOG_DEBUG("%s: stream %u, step %u: %u -> %u pairs per head, next pos = %d, %.2f ms (queries %.2f, scores %.2f, moves %.2f)\n", __func__,
            strm, stream.n_evict, n_kv, n_budget, stream.pos_chunk, (t_end_us - t_start_us)/1000.0,
            (t_roots_us - t_start_us)/1000.0, (t_scores_us - t_roots_us)/1000.0, (t_end_us - t_scores_us)/1000.0);

    return true;
}

//
// state
//

void llama_kv_cache_quill::state_write_stream(llama_io_write_i & io, uint32_t strm) const {
    const auto & stream = streams[strm];

    io.write(&stream.n_evict,   sizeof(stream.n_evict));
    io.write(&stream.n_queries, sizeof(stream.n_queries));
    io.write(&stream.pos_chunk, sizeof(stream.pos_chunk));

    if (stream.n_evict > 0) {
        io.write(stream.pos.data(),    stream.pos.size()*sizeof(llama_pos));
        io.write(stream.spread.data(), stream.spread.size()*sizeof(float));
    }

    if (stream.n_queries > 0) {
        for (const auto & qlayer : qlayers) {
            io.write_tensor(qlayer.q_sum, strm*qlayer.q_sum->nb[3], qlayer.q_sum->nb[3]);
            io.write_tensor(qlayer.q_cov, strm*qlayer.q_cov->nb[3], qlayer.q_cov->nb[3]);
        }
    }
}

void llama_kv_cache_quill::state_read_stream(llama_io_read_i & io, uint32_t strm) {
    quill_stream stream;

    io.read(&stream.n_evict,   sizeof(stream.n_evict));
    io.read(&stream.n_queries, sizeof(stream.n_queries));
    io.read(&stream.pos_chunk, sizeof(stream.pos_chunk));

    if (stream.n_evict > 0) {
        // the retained cells are the first ones
        if (v_cells[strm].get_used() < n_budget || v_cells[strm].used_max_p1() != v_cells[strm].get_used()) {
            throw std::runtime_error("failed to restore the KV eviction state: the retained cells are missing");
        }

        stream.pos.resize((size_t) n_heads*n_budget);
        stream.spread.resize(n_heads);

        io.read(stream.pos.data(),    stream.pos.size()*sizeof(llama_pos));
        io.read(stream.spread.data(), stream.spread.size()*sizeof(float));
    }

    if (stream.n_queries > 0) {
        for (const auto & qlayer : qlayers) {
            io.read_tensor(qlayer.q_sum, strm*qlayer.q_sum->nb[3], qlayer.q_sum->nb[3]);
            io.read_tensor(qlayer.q_cov, strm*qlayer.q_cov->nb[3], qlayer.q_cov->nb[3]);
        }
    }

    streams[strm] = std::move(stream);
}

void llama_kv_cache_quill::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        return;
    }

    for (const uint32_t val : { QUILL_STATE_VERSION, n_budget, n_chunk, n_sink, n_heads }) {
        io.write(&val, sizeof(val));
    }

    llama_kv_cache::state_write(io, seq_id, flags);

    if (io.layout_only()) {
        return;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        if (seq_id == -1 || seq_to_stream[seq_id] == s) {
            state_write_stream(io, s);
        }
    }
}

void llama_kv_cache_quill::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        return;
    }

    for (const uint32_t ref : { QUILL_STATE_VERSION, n_budget, n_chunk, n_sink, n_heads }) {
        uint32_t val;
        io.read(&val, sizeof(val));
        if (val != ref) {
            throw std::runtime_error("the KV eviction parameters do not match the saved state");
        }
    }

    llama_kv_cache::state_read(io, seq_id, flags);

    try {
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (seq_id == -1 || seq_to_stream[seq_id] == s) {
                state_read_stream(io, s);
            }
        }
    } catch (...) {
        state_clear(seq_id);
        reset_empty_streams();
        throw;
    }
}

//
// llama_kv_cache_quill_context
//

llama_kv_cache_quill_context::llama_kv_cache_quill_context(llama_kv_cache_quill * kv) :
    llama_kv_cache_context(kv), kv_quill(kv) {
}

llama_kv_cache_quill_context::llama_kv_cache_quill_context(
        llama_kv_cache_quill * kv,
        slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches,
        std::vector<std::vector<uint32_t>> evict) :
    llama_kv_cache_context(kv, std::move(sinfos), std::move(ubatches)), kv_quill(kv), evict(std::move(evict)) {
}

bool llama_kv_cache_quill_context::apply() {
    for (const uint32_t strm : evict[i_cur]) {
        if (!kv_quill->evict(strm)) {
            return false;
        }
    }

    const auto & sinfo = sinfos[i_cur];

    keep.resize(sinfo.n_stream());
    for (size_t s = 0; s < sinfo.n_stream(); ++s) {
        keep[s] = kv_quill->add_queries(sinfo.strm[s], sinfo.idxs[s]) ? 1.0f : 0.0f;
    }

    return llama_kv_cache_context::apply();
}

void llama_kv_cache_quill_context::build_query_stats(
        ggml_context * ctx,
         ggml_cgraph * gf,
         ggml_tensor * q_cur,
         ggml_tensor * neg_pos,
         ggml_tensor * weight,
         ggml_tensor * keep,
               float   kq_scale,
             int32_t   il) const {
    kv_quill->build_query_stats(ctx, gf, q_cur, neg_pos, weight, keep, kq_scale, il, sinfos[i_cur]);
}

uint32_t llama_kv_cache_quill_context::get_n_stream_ubatch() const {
    return sinfos[i_cur].s1 - sinfos[i_cur].s0 + 1;
}

void llama_kv_cache_quill_context::set_input_query_stats(ggml_tensor * neg_pos, ggml_tensor * weight, ggml_tensor * keep, const llama_ubatch * ubatch) const {
    const auto & sinfo = sinfos[i_cur];

    std::vector<int32_t> data_pos   (ubatch->n_tokens);
    std::vector<float>   data_weight(ubatch->n_tokens);

    for (size_t s = 0; s < sinfo.n_stream(); ++s) {
        for (size_t ii = 0; ii < sinfo.size(); ++ii) {
            const size_t i = s*sinfo.size() + ii;

            data_pos   [i] = -ubatch->pos[i];
            data_weight[i] = kv_quill->get_query_weight(sinfo.idxs[s][ii], ubatch->pos[i]);
        }
    }

    set_input(neg_pos, data_pos);
    set_input(weight,  data_weight);
    set_input(keep,    this->keep);
}
