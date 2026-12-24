// tests for the KV cache with per-head eviction, on small models with random weights

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "common.h"
#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-kv-cache-quill.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

static constexpr uint32_t N_VOCAB   = 128;
static constexpr uint32_t N_EMBD    = 256;
static constexpr uint32_t N_HEAD    = 4;
static constexpr uint32_t N_HEAD_KV = 2;
static constexpr uint32_t N_HEAD_SZ = N_EMBD/N_HEAD;
static constexpr uint32_t N_CTX     = 1024;

static constexpr uint32_t N_BUDGET = 128;
static constexpr uint32_t N_CHUNK  = 64;
static constexpr uint32_t N_SINK   = 16;
static constexpr uint32_t N_FUTURE = 96;

static int n_fail = 0;

// layers with a cache that evicts pairs
static std::vector<uint32_t> evict_layers;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            printf(__VA_ARGS__);                            \
            printf("\n");                                   \
            n_fail++;                                       \
        }                                                   \
    } while (0)

static void set_tensor_data(ggml_tensor * tensor, void * userdata) {
    std::mt19937 gen(std::hash<std::string>{}(tensor->name));
    std::normal_distribution<float> dis(0.0f, 1.0f);

    // a norm has weights around 1, the other tensors keep the variance of their input
    const bool  is_norm = ggml_nrows(tensor) == 1;
    const float stdev   = is_norm ? 0.1f : 1.0f/std::sqrt((float) tensor->ne[0]);

    std::vector<float> data(ggml_nelements(tensor));
    for (float & v : data) {
        v = (is_norm ? 1.0f : 0.0f) + stdev*dis(gen);
    }

    // Gemma 4 does not scale the attention, the trained weights do it
    if (*(const llm_arch *) userdata == LLM_ARCH_GEMMA4 && strstr(tensor->name, "attn_q_norm")) {
        for (float & v : data) {
            v /= std::sqrt((float) N_HEAD_SZ);
        }
    }

    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

static llama_model_ptr make_model(llm_arch arch, ggml_backend_dev_t dev) {
    gguf_context_ptr gguf(gguf_init_empty());

    auto key = [&](llm_kv kv) { return llama_arch_kv_name(arch, kv); };
    auto u32 = [&](llm_kv kv, uint32_t v) { gguf_set_val_u32(gguf.get(), key(kv).c_str(), v); };
    auto f32 = [&](llm_kv kv, float v)    { gguf_set_val_f32(gguf.get(), key(kv).c_str(), v); };

    gguf_set_val_str(gguf.get(), key(LLM_KV_GENERAL_ARCHITECTURE).c_str(), llm_arch_name(arch));

    u32(LLM_KV_VOCAB_SIZE,                  N_VOCAB);
    u32(LLM_KV_CONTEXT_LENGTH,              N_CTX);
    u32(LLM_KV_EMBEDDING_LENGTH,            N_EMBD);
    u32(LLM_KV_BLOCK_COUNT,                 arch == LLM_ARCH_GEMMA4 ? 6 : 2);
    u32(LLM_KV_FEED_FORWARD_LENGTH,         384);
    u32(LLM_KV_ATTENTION_HEAD_COUNT,        N_HEAD);
    u32(LLM_KV_ATTENTION_HEAD_COUNT_KV,     N_HEAD_KV);
    f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);

    if (arch == LLM_ARCH_MISTRAL3) {
        gguf_set_val_str(gguf.get(), key(LLM_KV_ROPE_SCALING_TYPE).c_str(), "yarn");
        f32(LLM_KV_ROPE_SCALING_FACTOR,         16.0f);
        f32(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,   1.0f);
        u32(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,   64);
        f32(LLM_KV_ATTENTION_TEMPERATURE_SCALE, 0.1f);
    }

    evict_layers = { 0, 1 };

    if (arch == LLM_ARCH_GEMMA4) {
        // SWA and full attention layers, the last two layers use the KV pairs of the layers 2 and 3
        const std::vector<uint32_t> pattern = { 1, 0, 1, 0, 1, 0 };
        evict_layers = { 1, 3 };

        gguf_set_arr_data(gguf.get(), key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_UINT32, pattern.data(), pattern.size());
        u32(LLM_KV_ATTENTION_SLIDING_WINDOW,   64);
        u32(LLM_KV_ATTENTION_SHARED_KV_LAYERS, 2);
        u32(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, 0);
        u32(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   N_HEAD_SZ);
        u32(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, N_HEAD_SZ);
        f32(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
    }

    std::vector<std::string> tokens(N_VOCAB);
    std::vector<const char *> tokens_ptr(N_VOCAB);
    std::vector<float> scores(N_VOCAB, 0.0f);
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
        tokens_ptr[i] = tokens[i].c_str();
    }
    gguf_set_val_str (gguf.get(), key(LLM_KV_TOKENIZER_MODEL).c_str(), "test");
    gguf_set_arr_str (gguf.get(), key(LLM_KV_TOKENIZER_LIST).c_str(), tokens_ptr.data(), N_VOCAB);
    gguf_set_arr_data(gguf.get(), key(LLM_KV_TOKENIZER_SCORES).c_str(), GGUF_TYPE_FLOAT32, scores.data(), N_VOCAB);

    ggml_backend_dev_t devs[] = { dev, nullptr };

    auto params = llama_model_default_params();
    params.devices      = devs;
    params.n_gpu_layers = 99;

    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &arch, params));
    GGML_ASSERT(model);

    return model;
}

static llama_context_params make_params(ggml_type type) {
    auto params = llama_context_default_params();
    params.n_ctx           = N_CTX;
    params.n_batch         = N_CTX;
    params.n_ubatch        = 48;
    params.n_seq_max       = 1;
    params.n_threads       = 4;
    params.n_threads_batch = 4;
    params.type_k          = type;
    params.type_v          = type;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    params.kv_evict.type         = LLAMA_KV_EVICT_TYPE_QUILL;
    params.kv_evict.budget       = N_BUDGET;
    params.kv_evict.chunk        = N_CHUNK;
    params.kv_evict.quill_future = N_FUTURE;
    params.kv_evict.quill_sink   = N_SINK;

    return params;
}

static llama_context_ptr make_ctx(const llama_model_ptr & model, const llama_context_params & params) {
    llama_context_ptr ctx(llama_init_from_model(model.get(), params));
    GGML_ASSERT(ctx);
    return ctx;
}

static llama_kv_cache_quill * get_cache(const llama_context_ptr & ctx) {
    auto * mem = llama_get_memory(ctx.get());
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        mem = iswa->get_base();
    }
    auto * res = dynamic_cast<llama_kv_cache_quill *>(mem);
    return res;
}

static std::vector<llama_token> make_tokens(size_t n, uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<llama_token> res(n);
    for (auto & t : res) {
        t = gen() % N_VOCAB;
    }
    return res;
}

// returns the logits of the last token
static std::vector<float> decode(const llama_context_ptr & ctx, const llama_token * tokens, size_t n, llama_pos pos, llama_seq_id seq_id = 0) {
    common_batch batch(ctx.get());
    for (size_t i = 0; i < n; ++i) {
        batch.add(tokens[i], pos + i, seq_id, i == n - 1);
    }

    const int ret = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    GGML_ASSERT(ret == 0);

    const float * logits = llama_get_logits_ith(ctx.get(), -1);
    return { logits, logits + N_VOCAB };
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err += (a[i] - b[i])*(a[i] - b[i]);
        sum += a[i]*a[i];
    }
    return err/sum;
}

static std::vector<uint8_t> get_data(const ggml_tensor * t) {
    std::vector<uint8_t> res(ggml_nbytes(t));
    ggml_backend_tensor_get(t, res.data(), 0, res.size());
    return res;
}

static std::vector<llama_pos> get_all_pos(const llama_kv_cache_quill * kv, uint32_t strm) {
    std::vector<llama_pos> res;
    for (const uint32_t il : evict_layers) {
        for (uint32_t ih = 0; ih < N_HEAD_KV; ++ih) {
            const auto cur = kv->get_retained_pos(strm, il, ih);
            res.insert(res.end(), cur.begin(), cur.end());
        }
    }
    return res;
}

// part of the retained pairs that are the same
static double calc_overlap(const std::vector<llama_pos> & a, const std::vector<llama_pos> & b) {
    GGML_ASSERT(a.size() == b.size());
    size_t n_same = 0;
    for (size_t i = 0; i < a.size(); i += N_BUDGET) {
        const std::set<llama_pos> s(a.begin() + i, a.begin() + i + N_BUDGET);
        n_same += std::count_if(b.begin() + i, b.begin() + i + N_BUDGET, [&](llama_pos p) { return s.count(p) > 0; });
    }
    return (double) n_same/a.size();
}

//
// exact scores
//

// queries without RoPE, [n_embd_head, n_head, n_tokens] for each layer
struct query_capture {
    std::vector<uint8_t> last;
    std::map<int, std::vector<float>> data;
};

static bool capture_queries(ggml_tensor * t, bool ask, void * user_data) {
    if (strncmp(t->name, "Qcur", 4) != 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }

    auto & capture = *(query_capture *) user_data;

    // the RoPE can overwrite its input, so use the data from before it
    if (t->op == GGML_OP_ROPE) {
        const int il = atoi(strrchr(t->name, '-') + 1);
        GGML_ASSERT(capture.last.size() == ggml_nbytes(t));

        auto & dst = capture.data[il];
        const size_t n = dst.size();
        dst.resize(n + ggml_nelements(t));
        memcpy(dst.data() + n, capture.last.data(), capture.last.size());
    } else if (ggml_is_contiguous(t)) {
        capture.last = get_data(t);
    }

    return true;
}

// each vector at each of the positions [p0, p0 + n_pos)
static std::vector<float> apply_rope(const llama_model & model, const llama_cparams & cparams, int il, const std::vector<float> & x, llama_pos p0, int64_t n_pos) {
    const int64_t n_x = x.size()/N_HEAD_SZ;

    ggml_init_params ip = { 256*1024*1024, nullptr, false };
    ggml_context_ptr ctx(ggml_init(ip));

    ggml_tensor * inp = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_HEAD_SZ, n_x, 1);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_pos);
    memcpy(inp->data, x.data(), ggml_nbytes(inp));
    for (int64_t i = 0; i < n_pos; ++i) {
        ((int32_t *) pos->data)[i] = p0 + i;
    }

    const auto rp = model.get_rope_params(cparams, il);

    ggml_tensor * factors = nullptr;
    if (rp.factors) {
        factors = ggml_dup_tensor(ctx.get(), rp.factors);
        ggml_backend_tensor_get(rp.factors, factors->data, 0, ggml_nbytes(factors));
    }

    ggml_tensor * out = ggml_rope_ext(ctx.get(), ggml_repeat_4d(ctx.get(), inp, N_HEAD_SZ, n_x, n_pos, 1), pos, factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx.get(), gf, 4) == GGML_STATUS_SUCCESS);

    const float * data = (const float *) out->data;
    return { data, data + ggml_nelements(out) };
}

// average of each query over the next positions, as the attention would use it there
static std::vector<float> calc_future_queries(const llama_model & model, const llama_cparams & cparams, int il, const std::vector<float> & q, llama_pos p0) {
    const auto data = apply_rope(model, cparams, il, q, p0, N_FUTURE);

    std::vector<float> res(q.size(), 0.0f);
    for (uint32_t i = 0; i < N_FUTURE; ++i) {
        const auto & hp = model.hparams;

        const float scale = hp.f_attn_temp_scale == 0.0f ? 1.0f :
            1.0f + hp.f_attn_temp_scale*std::log(1.0f + std::floor((float) (p0 + i)/hp.n_attn_temp_floor_scale));

        for (size_t j = 0; j < q.size(); ++j) {
            res[j] += scale*data[i*q.size() + j]/N_FUTURE;
        }
    }
    return res;
}

// the accumulated statistics are the ones of the queries q
static void check_query_stats(const std::vector<float> & q, float rope_scale, const float * q_sum, const float * q_cov) {
    const size_t d  = N_HEAD_SZ;
    const size_t nq = q.size()/d;

    std::vector<float> sum(d, 0.0f);
    std::vector<float> cov(d*d, 0.0f);
    for (size_t t = 0; t < nq; ++t) {
        for (size_t a = 0; a < d; ++a) {
            sum[a] += q[t*d + a]*rope_scale;
            for (size_t b = 0; b < d; ++b) {
                cov[a*d + b] += q[t*d + a]*q[t*d + b]*rope_scale*rope_scale;
            }
        }
    }

    const double err_sum = nmse(sum, { q_sum, q_sum + d });
    const double err_cov = nmse(cov, { q_cov, q_cov + d*d });
    CHECK(err_sum < 1e-8 && err_cov < 1e-8, "nmse = %.2e, %.2e", err_sum, err_cov);
}

// ridge leverage scores with the kernel that the random features approximate
static std::vector<double> calc_exact_scores(const std::vector<float> & k, const std::vector<float> & v, const std::vector<float> & q, float kq_scale, float ridge, float bandwidth) {
    const size_t d  = N_HEAD_SZ;
    const size_t n  = k.size()/d;
    const size_t nq = q.size()/d;

    std::vector<double> mean(d, 0.0);
    for (size_t t = 0; t < nq; ++t) {
        for (size_t a = 0; a < d; ++a) {
            mean[a] += q[t*d + a]/(double) nq;
        }
    }

    // projections of the keys on the centered queries
    std::vector<double> proj(n*nq);
    for (size_t i = 0; i < n; ++i) {
        for (size_t t = 0; t < nq; ++t) {
            double sum = 0.0;
            for (size_t a = 0; a < d; ++a) {
                sum += k[i*d + a]*(q[t*d + a] - mean[a]);
            }
            proj[i*nq + t] = kq_scale*sum/std::sqrt((double) nq);
        }
    }

    double spread = 0.0;
    for (size_t t = 0; t < nq; ++t) {
        double m1 = 0.0;
        double m2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            m1 += proj[i*nq + t]/n;
            m2 += proj[i*nq + t]*proj[i*nq + t]/n;
        }
        spread += m2 - m1*m1;
    }
    const double gamma = bandwidth > 0.0f ? std::min(0.6, std::max(0.03, bandwidth*spread)) : 1.0;

    std::vector<double> h(n*n);
    double lambda = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double dist = 0.0;
            for (size_t t = 0; t < nq; ++t) {
                const double x = proj[i*nq + t] - proj[j*nq + t];
                dist += x*x;
            }
            double dot = 0.0;
            for (size_t a = 0; a < d; ++a) {
                dot += (double) v[i*d + a]*v[j*d + a];
            }
            h[i*n + j] = std::exp(-0.5*gamma*dist)*dot;
        }
        lambda += ridge*h[i*n + i]/n;
    }

    // diag(H*(H + lambda*I)^-1) = 1 - lambda*diag((H + lambda*I)^-1), with Gauss-Jordan
    std::vector<double> a = h;
    std::vector<double> inv(n*n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        a[i*n + i] += lambda;
        inv[i*n + i] = 1.0;
    }
    for (size_t c = 0; c < n; ++c) {
        const double p = 1.0/a[c*n + c];
        for (size_t j = 0; j < n; ++j) {
            a  [c*n + j] *= p;
            inv[c*n + j] *= p;
        }
        for (size_t i = 0; i < n; ++i) {
            const double f = a[i*n + c];
            if (i == c || f == 0.0) {
                continue;
            }
            for (size_t j = 0; j < n; ++j) {
                a  [i*n + j] -= f*a  [c*n + j];
                inv[i*n + j] -= f*inv[c*n + j];
            }
        }
    }

    std::vector<double> res(n);
    for (size_t i = 0; i < n; ++i) {
        res[i] = 1.0 - lambda*inv[i*n + i];
    }
    return res;
}

// the retained pairs have the best exact scores
static void test_selection(const llama_model_ptr & model, float bandwidth) {
    query_capture queries;

    auto params = make_params(GGML_TYPE_F32);
    params.kv_evict.quill_dim       = 1024; // the scores converge to the exact ones
    params.kv_evict.quill_bandwidth = bandwidth;
    params.cb_eval                  = capture_queries;
    params.cb_eval_user_data        = &queries;

    auto   ctx = make_ctx(model, params);
    auto * kv  = get_cache(ctx);
    GGML_ASSERT(kv);

    const uint32_t n_full = N_BUDGET + N_CHUNK;
    const auto     tokens = make_tokens(n_full + 1, 1);

    decode(ctx, tokens.data(), n_full, 0);

    std::map<uint32_t, std::vector<uint8_t>> k_data;
    std::map<uint32_t, std::vector<uint8_t>> v_data;
    for (const uint32_t il : evict_layers) {
        k_data[il] = get_data(kv->get_k_storage(il));
        v_data[il] = get_data(kv->get_v_storage(il));
    }
    const auto q_data = queries.data;

    std::map<uint32_t, std::vector<uint8_t>> q_sum;
    std::map<uint32_t, std::vector<uint8_t>> q_cov;
    for (const uint32_t il : evict_layers) {
        q_sum[il] = get_data(kv->get_q_sum_storage(il));
        q_cov[il] = get_data(kv->get_q_cov_storage(il));
    }

    decode(ctx, &tokens[n_full], 1, n_full);
    CHECK(kv->get_n_evict(0) == 1, "n_evict = %u", kv->get_n_evict(0));

    const uint32_t n_keep = N_BUDGET - N_SINK;
    const uint32_t n_pool = n_full   - N_SINK;

    double overlap_sum = 0.0;

    for (const uint32_t il : evict_layers) {
        const uint32_t n_group = N_HEAD/N_HEAD_KV;

        for (uint32_t ih = 0; ih < N_HEAD_KV; ++ih) {
            std::vector<float> k(n_pool*N_HEAD_SZ);
            std::vector<float> v(n_pool*N_HEAD_SZ);
            for (uint32_t i = 0; i < n_pool; ++i) {
                const size_t offs = ((N_SINK + i)*N_HEAD_KV + ih)*N_HEAD_SZ;
                memcpy(&k[i*N_HEAD_SZ], (const float *) k_data[il].data() + offs, N_HEAD_SZ*sizeof(float));
                memcpy(&v[i*N_HEAD_SZ], (const float *) v_data[il].data() + offs, N_HEAD_SZ*sizeof(float));
            }

            std::vector<float> q(N_CHUNK*N_HEAD_SZ, 0.0f);
            const auto & src = q_data.at(il);
            GGML_ASSERT(src.size() == (size_t) n_full*N_EMBD);
            for (uint32_t t = 0; t < N_CHUNK; ++t) {
                for (uint32_t g = 0; g < n_group; ++g) {
                    for (uint32_t a = 0; a < N_HEAD_SZ; ++a) {
                        q[t*N_HEAD_SZ + a] += src[((N_BUDGET + t)*N_HEAD + ih*n_group + g)*N_HEAD_SZ + a]/n_group;
                    }
                }
            }

            // the RoPE can scale the queries, once in the attention and once when it is undone
            const float rope_scale = apply_rope(*model, ctx->get_cparams(), il, std::vector<float>(N_HEAD_SZ, 1.0f), 0, 1)[0];
            check_query_stats(q, rope_scale*rope_scale,
                    (const float *) q_sum[il].data() + ih*N_HEAD_SZ, (const float *) q_cov[il].data() + ih*N_HEAD_SZ*N_HEAD_SZ);

            q = calc_future_queries(*model, ctx->get_cparams(), il, q, n_full);

            const auto scores = calc_exact_scores(k, v, q, model->arch == LLM_ARCH_GEMMA4 ? 1.0f : 1.0f/std::sqrt((float) N_HEAD_SZ), params.kv_evict.quill_ridge, bandwidth);

            std::vector<uint32_t> order(n_pool);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

            const auto pos = kv->get_retained_pos(0, il, ih);
            const std::set<llama_pos> kept(pos.begin(), pos.end());

            uint32_t n_same = 0;
            for (uint32_t i = 0; i < n_keep; ++i) {
                n_same += kept.count(N_SINK + order[i]);
            }
            const double overlap = (double) n_same/n_keep;
            overlap_sum += overlap;

            printf("  bandwidth %.2f, layer %u, head %u: overlap with the exact selection = %.3f (random: %.3f), scores in [%.3f, %.3f]\n",
                    bandwidth, il, ih, overlap, (double) n_keep/n_pool, scores[order.back()], scores[order.front()]);
        }
    }

    CHECK(overlap_sum/(evict_layers.size()*N_HEAD_KV) >= 0.9, "average overlap = %.3f", overlap_sum/(evict_layers.size()*N_HEAD_KV));
}

// each retained cell has the data of the token that it claims to have
static void test_compaction(const llama_model_ptr & model, ggml_type type) {
    auto   ctx = make_ctx(model, make_params(type));
    auto * kv  = get_cache(ctx);

    const uint32_t n_full = N_BUDGET + N_CHUNK;
    const auto     tokens = make_tokens(N_CTX, 2);

    // rows of all tokens, by [il][k or v][ih][pos]
    std::map<std::vector<uint32_t>, std::vector<uint8_t>> rows;

    auto visit = [&](auto && fn) {
        for (const uint32_t il : evict_layers) {
            for (uint32_t iv = 0; iv < 2; ++iv) {
                const ggml_tensor * t = iv ? kv->get_v_storage(il) : kv->get_k_storage(il);

                const auto   data = get_data(t);
                const size_t size = ggml_row_size(type, N_HEAD_SZ);
                for (uint32_t ih = 0; ih < N_HEAD_KV; ++ih) {
                    fn(il, iv, ih, [&, size, ih](uint32_t c) {
                        const auto * ptr = data.data() + c*t->nb[1] + ih*size;
                        return std::vector<uint8_t>(ptr, ptr + size);
                    });
                }
            }
        }
    };

    uint32_t n_past = 0;
    for (uint32_t step = 0; step < 4; ++step) {
        const uint32_t n = step == 0 ? n_full : N_CHUNK - 1;
        decode(ctx, &tokens[n_past], n, n_past);

        visit([&](uint32_t il, uint32_t iv, uint32_t ih, auto && get_row) {
            for (uint32_t i = 0; i < n; ++i) {
                rows[{il, iv, ih, n_past + i}] = get_row(n_full - n + i);
            }
        });
        n_past += n;

        // the stream is full, this token starts the next chunk
        decode(ctx, &tokens[n_past], 1, n_past);
        CHECK(kv->get_n_evict(0) == step + 1, "n_evict = %u", kv->get_n_evict(0));

        uint32_t n_bad = 0;
        visit([&](uint32_t il, uint32_t iv, uint32_t ih, auto && get_row) {
            const auto pos = kv->get_retained_pos(0, il, ih);
            GGML_ASSERT(pos.size() == N_BUDGET);

            const std::set<llama_pos> uniq(pos.begin(), pos.end());
            CHECK(uniq.size() == N_BUDGET && *uniq.rbegin() < (llama_pos) n_past, "duplicate or invalid positions");

            for (uint32_t c = 0; c < N_BUDGET; ++c) {
                CHECK(c >= N_SINK || pos[c] == (llama_pos) c, "the first tokens must stay in place");
                n_bad += get_row(c) != rows.at({il, iv, ih, (uint32_t) pos[c]});
            }
            rows[{il, iv, ih, n_past}] = get_row(N_BUDGET);
        });
        CHECK(n_bad == 0, "%u rows of type %s are not the same after step %u", n_bad, ggml_type_name(type), step + 1);

        n_past++;
    }

    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == (llama_pos) n_past - 1, "wrong last position");
}

// the order of the retained pairs of a head does not matter
static void test_permutation(const llama_model_ptr & model) {
    const auto tokens = make_tokens(N_CTX, 3);

    std::vector<std::vector<float>> logits;
    for (const bool permute : { false, true }) {
        auto   ctx = make_ctx(model, make_params(GGML_TYPE_F16));
        auto * kv  = get_cache(ctx);

        decode(ctx, tokens.data(), 300, 0);

        if (permute) {
            std::mt19937 gen(4);
            for (const uint32_t il : evict_layers) {
                auto data_k = get_data(kv->get_k_storage(il));
                auto data_v = get_data(kv->get_v_storage(il));
                const size_t size = ggml_row_size(GGML_TYPE_F16, N_HEAD_SZ);

                for (uint32_t ih = 0; ih < N_HEAD_KV; ++ih) {
                    std::vector<uint32_t> order(N_BUDGET);
                    std::iota(order.begin(), order.end(), 0);
                    std::shuffle(order.begin(), order.end(), gen);

                    for (auto * data : { &data_k, &data_v }) {
                        const auto src = *data;
                        for (uint32_t c = 0; c < N_BUDGET; ++c) {
                            memcpy(data->data() + (c*N_HEAD_KV + ih)*size, src.data() + (order[c]*N_HEAD_KV + ih)*size, size);
                        }
                    }
                }
                ggml_backend_tensor_set(kv->get_k_storage(il), data_k.data(), 0, data_k.size());
                ggml_backend_tensor_set(kv->get_v_storage(il), data_v.data(), 0, data_v.size());
            }
        }

        logits.push_back(decode(ctx, &tokens[300], 4, 300));
    }

    const double err = nmse(logits[0], logits[1]);
    printf("  permutation: nmse = %.2e\n", err);
    CHECK(err < 1e-6, "nmse = %.2e", err);
}

// no change before the first eviction, and a change after it
static void test_baseline(const llama_model_ptr & model) {
    const auto tokens = make_tokens(N_CTX, 5);

    auto params = make_params(GGML_TYPE_F16);
    auto ctx    = make_ctx(model, params);
    params.kv_evict.type = LLAMA_KV_EVICT_TYPE_NONE;
    auto ctx_ref = make_ctx(model, params);

    const uint32_t n_full = N_BUDGET + N_CHUNK;

    const double err_0 = nmse(decode(ctx_ref, tokens.data(),        n_full, 0),      decode(ctx, tokens.data(),        n_full, 0));
    const double err_1 = nmse(decode(ctx_ref, tokens.data()+n_full, 8,      n_full), decode(ctx, tokens.data()+n_full, 8,      n_full));

    printf("  baseline: nmse = %.2e before the eviction, %.2e after\n", err_0, err_1);
    CHECK(err_0 < 1e-6, "nmse = %.2e", err_0);
    CHECK(err_1 > 1e-6 && err_1 < 1.0, "nmse = %.2e", err_1);

    // a budget for the whole context does not use the cache with eviction
    params = make_params(GGML_TYPE_F16);
    params.kv_evict.budget = N_CTX;
    CHECK(get_cache(make_ctx(model, params)) == nullptr, "eviction must be off");
}

static void test_state(const llama_model_ptr & model) {
    const auto tokens = make_tokens(N_CTX, 6);

    const uint32_t n_past = 300;

    auto ctx_0 = make_ctx(model, make_params(GGML_TYPE_Q8_0));
    auto ctx_1 = make_ctx(model, make_params(GGML_TYPE_Q8_0));
    decode(ctx_0, tokens.data(), n_past, 0);

    for (const bool full : { true, false }) {
        std::vector<uint8_t> state(full ? llama_state_get_size(ctx_0.get()) : llama_state_seq_get_size(ctx_0.get(), 0));
        if (full) {
            CHECK(llama_state_get_data(ctx_0.get(), state.data(), state.size()) == state.size(), "failed to save");
            CHECK(llama_state_set_data(ctx_1.get(), state.data(), state.size()) == state.size(), "failed to load");
        } else {
            CHECK(llama_state_seq_get_data(ctx_0.get(), state.data(), state.size(), 0) == state.size(), "failed to save");
            CHECK(llama_state_seq_set_data(ctx_1.get(), state.data(), state.size(), 0) == state.size(), "failed to load");
        }
        CHECK(get_all_pos(get_cache(ctx_0), 0) == get_all_pos(get_cache(ctx_1), 0), "the retained positions are not the same");

        // continue over two more evictions
        const uint32_t p0     = full ? n_past : n_past + 150;
        const uint32_t n_next = 150;
        const auto     res_0  = decode(ctx_0, &tokens[p0], n_next, p0);
        const auto     res_1  = decode(ctx_1, &tokens[p0], n_next, p0);

        const double err     = nmse(res_0, res_1);
        const double overlap = calc_overlap(get_all_pos(get_cache(ctx_0), 0), get_all_pos(get_cache(ctx_1), 0));
        if (model->hparams.is_swa_any()) {
            // a load changes the order of the cells in the SWA cache, and so the rounding
            CHECK(err < 1e-3 && overlap > 0.98, "nmse = %.2e, overlap = %.3f after a load (full = %d)", err, overlap, full);
        } else {
            CHECK(err == 0.0 && overlap == 1.0, "nmse = %.2e, overlap = %.3f after a load (full = %d)", err, overlap, full);
        }
    }

    // a state of a cache with another budget
    auto params = make_params(GGML_TYPE_Q8_0);
    params.kv_evict.budget = N_BUDGET/2;
    auto ctx_2 = make_ctx(model, params);

    std::vector<uint8_t> state(llama_state_seq_get_size(ctx_0.get(), 0));
    llama_state_seq_get_data(ctx_0.get(), state.data(), state.size(), 0);
    CHECK(llama_state_seq_set_data(ctx_2.get(), state.data(), state.size(), 0) == 0, "must not load");
    decode(ctx_2, tokens.data(), 250, 0);
}

static void test_sequences(const llama_model_ptr & model) {
    const auto tokens_0 = make_tokens(N_CTX, 7);
    const auto tokens_1 = make_tokens(N_CTX, 8);

    auto ctx_0 = make_ctx(model, make_params(GGML_TYPE_F16));
    auto ctx_1 = make_ctx(model, make_params(GGML_TYPE_F16));

    decode(ctx_0, tokens_0.data(), 300, 0);
    decode(ctx_1, tokens_1.data(), 230, 0);

    auto params = make_params(GGML_TYPE_F16);
    params.n_seq_max  = 3;
    params.n_ctx      = 3*N_CTX;
    params.kv_unified = false;
    auto   ctx = make_ctx(model, params);
    auto * kv  = get_cache(ctx);
    auto * mem = llama_get_memory(ctx.get());

    // both sequences in one batch, with evictions at different times
    common_batch batch(ctx.get());
    for (int i = 0; i < 300; ++i) {
        batch.add(tokens_0[i], i, 0, false);
        if (i < 230) {
            batch.add(tokens_1[i], i, 1, false);
        }
    }
    CHECK(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "failed to decode");

    CHECK(kv->get_n_evict(0) == 2 && kv->get_n_evict(1) == 1, "n_evict = %u, %u", kv->get_n_evict(0), kv->get_n_evict(1));

    // rounding depends on the ubatches, so a pair at the limit can change
    const double overlap_0 = calc_overlap(get_all_pos(kv, 0), get_all_pos(get_cache(ctx_0), 0));
    const double overlap_1 = calc_overlap(get_all_pos(kv, 1), get_all_pos(get_cache(ctx_1), 0));
    printf("  sequences: overlap with single sequences = %.3f, %.3f\n", overlap_0, overlap_1);
    CHECK(overlap_0 > 0.98 && overlap_1 > 0.98, "the sequences are not independent");

    // copy
    llama_memory_seq_cp(mem, 0, 2, -1, -1);
    const auto res_0 = decode(ctx, &tokens_0[300], 100, 300, 0);
    const auto res_2 = decode(ctx, &tokens_0[300], 100, 300, 2);
    CHECK(nmse(res_0, res_2) < 1e-6, "nmse = %.2e after a copy", nmse(res_0, res_2));
    CHECK(kv->get_n_evict(2) == kv->get_n_evict(0), "n_evict = %u", kv->get_n_evict(2));

    // tokens of the chunk can be removed, the older ones cannot
    const llama_pos p_min = N_BUDGET + 4*N_CHUNK;
    const llama_pos p_ref = model->hparams.is_swa_any() ? p_min - (llama_pos) model->hparams.n_swa + 1 : p_min;
    CHECK(llama_memory_seq_pos_min(mem, 0) == p_ref, "pos_min = %d", llama_memory_seq_pos_min(mem, 0));
    CHECK( llama_memory_seq_rm(mem, 0, p_min + 8, -1), "must remove tokens of the chunk");
    CHECK(llama_memory_seq_pos_max(mem, 0) == p_min + 7, "pos_max = %d", llama_memory_seq_pos_max(mem, 0));
    CHECK(!llama_memory_seq_rm(mem, 0, p_min - 1, -1), "must not remove a part of the older tokens");
    CHECK(!llama_memory_seq_rm(mem, 0, 0, 10),         "must not remove a part of the older tokens");
    CHECK(!llama_memory_can_shift(mem),                "must not shift");

    // decode the removed tokens again
    decode(ctx, &tokens_0[p_min + 8], 400 - p_min - 8, p_min + 8, 0);

    // the whole sequence can be removed, the other sequences do not change
    const auto pos_1 = get_all_pos(kv, 1);
    CHECK(llama_memory_seq_rm(mem, 0, -1, -1), "must remove the whole sequence");
    CHECK(llama_memory_seq_pos_max(mem, 0) == -1, "the sequence is not empty");
    CHECK(kv->get_n_evict(0) == 0, "the stream is not reset");
    CHECK(get_all_pos(kv, 1) == pos_1, "the other sequence changed");

    const auto res_a = decode(ctx,   tokens_1.data(), 230, 0, 0);
    llama_memory_clear(llama_get_memory(ctx_1.get()), false);
    const auto res_b = decode(ctx_1, tokens_1.data(), 230, 0, 0);
    CHECK(nmse(res_b, res_a) < 1e-6, "nmse = %.2e after a reset", nmse(res_b, res_a));
}

// usage: test-kv-cache-quill [device]
int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL || (argc > 1 && strcmp(argv[1], ggml_backend_dev_name(dev)) != 0)) {
            continue;
        }

        for (const llm_arch arch : { LLM_ARCH_LLAMA, LLM_ARCH_MISTRAL3, LLM_ARCH_QWEN2, LLM_ARCH_QWEN3, LLM_ARCH_GEMMA4 }) {
            printf("%s, %s\n", ggml_backend_dev_name(dev), llm_arch_name(arch));

            const auto model = make_model(arch, dev);

            test_selection(model, 0.05f);
            test_selection(model, 0.0f);
            for (const ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
                test_compaction(model, type);
            }
            test_permutation(model);
            test_baseline(model);
            test_state(model);
            test_sequences(model);
        }
    }

    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
