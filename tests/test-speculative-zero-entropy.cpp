// Tests for (monotone) zero-entropy speculative decoding: the random tape, the tree score, the tree construction and the tree verification

#include "arg.h"
#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { LOG_ERR("%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static std::vector<double> softmax(const std::vector<double> & logits) {
    double sum = 0.0;
    for (const double l : logits) {
        sum += std::exp(l);
    }
    std::vector<double> result;
    for (const double l : logits) {
        result.push_back(std::exp(l)/sum);
    }
    return result;
}

static std::vector<double> random_logits(int n, double scale, std::mt19937 & rng) {
    std::normal_distribution<double> dist(0.0, scale);
    std::vector<double> result(n);
    for (auto & l : result) {
        l = dist(rng);
    }
    return result;
}

// the tape sampler must follow the target distribution, and a lookup must not depend on the order of the candidates
static void test_tape() {
    const int n_vocab = 12;
    const int n_draws = 50000;

    std::mt19937 rng(1);

    auto logits = random_logits(n_vocab, 1.5, rng);
    logits[3] = -INFINITY;
    const auto p = softmax(logits);

    llama_sampler_ptr smpl(common_sampler_init_tape(42));

    std::vector<llama_token_data> cands;
    for (int i = 0; i < n_vocab; ++i) {
        cands.push_back({ i, (float) logits[i], 0.0f });
    }

    const common_sampler_tape tape = { 42, 0 };

    std::vector<int> counts(n_vocab, 0);
    for (int t = 0; t < n_draws; ++t) {
        std::shuffle(cands.begin(), cands.end(), rng);

        llama_token_data_array cur_p = { cands.data(), cands.size(), -1, false };
        llama_sampler_apply(smpl.get(), &cur_p);
        CHECK(cur_p.selected >= 0);

        const llama_token id = cur_p.data[cur_p.selected].id;

        int best = -1;
        double best_score = -INFINITY;
        for (int i = 0; i < n_vocab; ++i) {
            const double log_u = tape.log_u(t, i);
            CHECK(std::isfinite(log_u) && log_u < 0.0);
            if (p[i] > 0.0 && log_u/p[i] > best_score) {
                best       = i;
                best_score = log_u/p[i];
            }
        }
        CHECK(id == best);

        counts[id]++;
        llama_sampler_accept(smpl.get(), id);
    }

    CHECK(counts[3] == 0);
    for (int i = 0; i < n_vocab; ++i) {
        const double tol = 5.0*std::sqrt(p[i]*(1.0 - p[i])/n_draws);
        CHECK(std::fabs((double) counts[i]/n_draws - p[i]) <= tol);
    }

    // the state of a clone is independent, a reset goes back to the first position
    llama_sampler_ptr clone(llama_sampler_clone(smpl.get()));
    llama_sampler_reset(smpl.get());

    const auto draw = [&](llama_sampler * s) {
        llama_token_data_array cur_p = { cands.data(), cands.size(), -1, false };
        llama_sampler_apply(s, &cur_p);
        return cur_p.data[cur_p.selected].id;
    };
    llama_sampler_ptr other(common_sampler_init_tape(43));
    int n_diff = 0;
    for (int t = 0; t < 100; ++t) {
        n_diff += draw(smpl.get()) != draw(other.get());
        llama_sampler_accept(smpl.get(),  0);
        llama_sampler_accept(other.get(), 0);
    }
    CHECK(n_diff > 0);

    llama_sampler_copy(smpl.get(), clone.get());
    for (int t = 0; t < 20; ++t) {
        CHECK(draw(smpl.get()) == draw(clone.get()));
        llama_sampler_accept(smpl.get(),  0);
        llama_sampler_accept(clone.get(), 0);
    }
}

// phi is a distribution whose largest entry is the token that the exponential race selects from q
static void test_log_phi() {
    std::mt19937 rng(2);

    for (const double beta : { 0.01, 0.25, 1.0, 10.0 }) {
        for (int t = 0; t < 2000; ++t) {
            const int n = 1 + t % 16;

            auto logits = random_logits(n, 3.0, rng);
            if (n > 1) {
                logits[t % n] = -INFINITY;
            }
            const auto q = softmax(logits);

            const common_sampler_tape tape = { 7, 0 };
            std::vector<double> log_u(n);
            for (int i = 0; i < n; ++i) {
                log_u[i] = tape.log_u(t, 10*i);
            }

            const auto log_phi = common_speculative_ze_log_phi(q, log_u, beta);

            int best_race = -1;
            int best_phi  = -1;
            double sum = 0.0;
            for (int i = 0; i < n; ++i) {
                if (q[i] == 0.0) {
                    CHECK(log_phi[i] == -INFINITY);
                    continue;
                }
                sum += std::exp(log_phi[i]);
                if (best_race < 0 || log_u[i]/q[i] > log_u[best_race]/q[best_race]) {
                    best_race = i;
                }
                if (best_phi < 0 || log_phi[i] > log_phi[best_phi]) {
                    best_phi = i;
                }
            }
            CHECK(best_race == best_phi);
            CHECK(std::fabs(sum - 1.0) < 1e-9);
        }
    }
}

static void test_build_tree() {
    llama_tokens tokens;
    std::vector<int32_t> parents;

    // scores per depth, conditioned on the previous candidate, token id = 10*(depth + 1) + candidate
    const std::vector<std::vector<std::vector<double>>> lattice = {
        { { 0.6, 0.4 } },
        { { 0.5, 0.5 }, { 0.9, 0.1 } },
        { { 1.0, 0.0 }, { 0.3, 0.7 } },
    };
    const auto expand = [&](int32_t state, int32_t depth, std::vector<common_speculative_cand> & cands) {
        const auto & row = lattice[depth][state];
        for (int32_t k = 0; k < (int32_t) row.size(); ++k) {
            cands.push_back({ 10*(depth + 1) + k, k, std::log(row[k]) });
        }
    };

    // path scores: 10 (0.6), 11 (0.4), 11-20 (0.36), 11-20-30 (0.36), 10-20 (0.3), 10-21 (0.3), 10-20-30 (0.3), 10-21-31 (0.21), ...
    const llama_tokens         exp_tokens  = { 10, 11, 20, 30, 20, 21, 30, 31 };
    const std::vector<int32_t> exp_parents = { -1, -1,  1,  2,  0,  0,  4,  5 };

    for (int32_t n_max = 0; n_max <= (int32_t) exp_tokens.size(); ++n_max) {
        common_speculative_build_tree(n_max, 3, expand, tokens, parents);
        CHECK(tokens  == llama_tokens        (exp_tokens.begin(),  exp_tokens.begin()  + n_max));
        CHECK(parents == std::vector<int32_t>(exp_parents.begin(), exp_parents.begin() + n_max));
    }

    // all candidates with a score > 0 are added once: 2 + 4 + 2*(1 + 2)
    common_speculative_build_tree(100, 3, expand, tokens, parents);
    CHECK(tokens.size() == 12);

    common_speculative_build_tree(100, 1, expand, tokens, parents);
    CHECK((tokens == llama_tokens { 10, 11 }));

    // candidates that are left out have no descendants
    common_speculative_build_tree(100, 3, [&](int32_t state, int32_t depth, std::vector<common_speculative_cand> & cands) {
        expand(state, depth, cands);
        cands.erase(std::remove_if(cands.begin(), cands.end(), [](const auto & c) { return c.id == 10 || c.id == 20; }), cands.end());
    }, tokens, parents);
    CHECK((tokens  == llama_tokens         { 11, 21, 31, 30 }));
    CHECK((parents == std::vector<int32_t> { -1,  0,  1,  1 }));
}

struct draft_tree {
    llama_tokens         tokens;
    std::vector<int32_t> parents;
};

struct gen_stats {
    int n_rounds   = 0;
    int n_accepted = 0;
    int n_branched = 0;
    int n_empty    = 0; // rounds where the first token is not in the tree
    int n_eog      = 0; // rounds where an EOG token was accepted from the tree
};

static bool decode(llama_context * ctx, common_batch & batch) {
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static common_sampler_ptr init_sampler(llama_context * ctx, common_params_sampling sparams, const llama_tokens & prompt) {
    common_sampler_ptr smpl(common_sampler_init(llama_get_model(ctx), sparams));
    CHECK(smpl);
    for (const llama_token id : prompt) {
        common_sampler_accept(smpl.get(), id, false);
    }
    return smpl;
}

static llama_tokens generate_sequential(llama_context * ctx, const common_params_sampling & sparams, const llama_tokens & prompt, int n_predict) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    llama_memory_clear(llama_get_memory(ctx), true);

    auto smpl = init_sampler(ctx, sparams, prompt);

    llama_tokens result;

    common_batch batch(ctx);
    for (size_t i = 0; i < prompt.size(); ++i) {
        batch.add(prompt[i], i, 0, i + 1 == prompt.size());
    }

    while ((int) result.size() < n_predict) {
        CHECK(decode(ctx, batch));

        const llama_token id = common_sampler_sample(smpl.get(), ctx, batch.size() - 1);
        common_sampler_accept(smpl.get(), id, true);
        result.push_back(id);

        if (llama_vocab_is_eog(vocab, id)) {
            break;
        }

        batch.clear();
        batch.add(id, prompt.size() + result.size() - 1, 0, true);
    }

    return result;
}

struct monotone_ref {
    std::vector<int32_t> path;
    llama_tokens         result;
};

// probability of the token in the last distribution that was sampled
static double prob_of(common_sampler * smpl, llama_token id) {
    const auto * cands = common_sampler_get_candidates(smpl, false);
    for (size_t i = 0; i < cands->size; ++i) {
        if (cands->data[i].id == id) {
            return cands->data[i].p;
        }
    }
    return 0.0;
}

// reference for common_sampler_sample_and_accept_tree_monotone(): replays the path to each node with a new clone of the sampler
static monotone_ref verify_monotone_ref(common_sampler * smpl_root, llama_context * ctx, const std::vector<int32_t> & idxs, const draft_tree & tree) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    monotone_ref res;

    for (int32_t i = -1; i < (int32_t) tree.tokens.size(); ++i) {
        std::vector<int32_t> path;
        for (int32_t cur = i; cur >= 0; cur = tree.parents[cur]) {
            path.insert(path.begin(), cur);
        }

        common_sampler_ptr smpl(common_sampler_clone(smpl_root));

        bool ok  = true;
        bool eog = false;
        int  idx = idxs[0];

        for (const int32_t cur : path) {
            const llama_token a = tree.tokens[cur];

            // with grammar_first, a token that the grammar rejects has no probability
            common_sampler_ptr smpl_grm(common_sampler_clone(smpl.get()));
            common_sampler_sample(smpl_grm.get(), ctx, idx, true);

            const llama_token z = common_sampler_sample(smpl.get(), ctx, idx);

            if (eog || prob_of(smpl_grm.get(), a) == 0.0 || prob_of(smpl.get(), a) < prob_of(smpl.get(), z)) {
                ok = false;
                break;
            }

            common_sampler_accept(smpl.get(), a, true);
            eog = llama_vocab_is_eog(vocab, a);
            idx = idxs[cur + 1];
        }

        if (!ok || (i >= 0 && path.size() <= res.path.size())) {
            continue;
        }

        res.path = path;
        res.result.clear();
        for (const int32_t cur : path) {
            res.result.push_back(tree.tokens[cur]);
        }
        if (!eog) {
            res.result.push_back(common_sampler_sample(smpl.get(), ctx, idx));
        }
    }

    return res;
}

// check p(x) >= p(z) for each token x of the output, where z is the draw of the target after the tokens before x
// returns the number of tokens that differ from z, or -1 if the check fails
static int check_certificate(llama_context * ctx, const common_params_sampling & sparams, const llama_tokens & prompt, const llama_tokens & output) {
    llama_memory_clear(llama_get_memory(ctx), true);

    auto smpl = init_sampler(ctx, sparams, prompt);

    common_batch batch(ctx);
    for (size_t i = 0; i < prompt.size(); ++i) {
        batch.add(prompt[i], i, 0, i + 1 == prompt.size());
    }

    const common_sampler_tape tape = { sparams.seed, 0 };

    int n_diff = 0;

    for (size_t t = 0; t < output.size(); ++t) {
        CHECK(decode(ctx, batch));

        const llama_token id = common_sampler_sample(smpl.get(), ctx, batch.size() - 1);

        // compute p and the race again, the tape position is the position in the whole sequence
        const auto * cands = common_sampler_get_candidates(smpl.get(), false);

        std::vector<double> logits;
        double max_l = -INFINITY;
        for (size_t k = 0; k < cands->size; ++k) {
            logits.push_back(cands->data[k].logit);
            max_l = std::max(max_l, logits.back());
        }
        for (auto & l : logits) {
            l -= max_l;
        }
        const auto p = softmax(logits);

        double p_x  = 0.0;
        double p_z  = 0.0;
        double best = -INFINITY;
        llama_token z = -1;
        for (size_t k = 0; k < cands->size; ++k) {
            const llama_token cur = cands->data[k].id;
            if (cur == output[t]) {
                p_x = p[k];
            }
            if (p[k] > 0.0 && tape.log_u(prompt.size() + t, cur)/p[k] > best) {
                best = tape.log_u(prompt.size() + t, cur)/p[k];
                p_z  = p[k];
                z    = cur;
            }
        }
        CHECK(z == id);

        // the logits depend slightly on the batch, so leave some room for tokens with the same probability
        if (p_x < p_z*(1.0 - 1e-4)) {
            return -1;
        }
        n_diff += output[t] != z;

        common_sampler_accept(smpl.get(), output[t], true);

        batch.clear();
        batch.add(output[t], prompt.size() + t, 0, true);
    }

    return n_diff;
}

// generate with the trees returned by draft(smpl, output so far, n_max)
// process(batch, idxs) is called after each decode with the entries that are part of the output
static llama_tokens generate_tree(
        llama_context * ctx, const common_params_sampling & sparams, const llama_tokens & prompt, int n_predict, int n_tree, bool monotone,
        const std::function<draft_tree(const common_sampler *, const llama_tokens &, int)> & draft,
        const std::function<void(const common_batch &, const std::vector<int32_t> &)> & process,
        gen_stats & stats) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    auto * mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);

    auto smpl = init_sampler(ctx, sparams, prompt);

    llama_tokens result;

    common_batch batch(ctx);
    std::vector<int32_t> idxs;
    for (size_t i = 0; i < prompt.size(); ++i) {
        idxs.push_back(batch.add(prompt[i], i, 0, i + 1 == prompt.size()));
    }
    CHECK(decode(ctx, batch));
    process(batch, idxs);

    result.push_back(common_sampler_sample(smpl.get(), ctx, batch.size() - 1));
    common_sampler_accept(smpl.get(), result.back(), true);

    common_speculative_tree_seqs seqs(ctx, 0, 1, n_tree - 1);

    while ((int) result.size() < n_predict && !llama_vocab_is_eog(vocab, result.back())) {
        const llama_pos pos0 = prompt.size() + result.size() - 1;

        const auto tree = draft(smpl.get(), result, std::min(n_tree, n_predict - (int) result.size() - 1));

        const auto seq_ids = seqs.begin(tree.parents);

        batch.clear();
        idxs = { batch.add(result.back(), pos0, seq_ids[0], true) };

        std::vector<llama_pos> depth;
        for (size_t i = 0; i < tree.tokens.size(); ++i) {
            depth.push_back(tree.parents[i] < 0 ? 1 : depth[tree.parents[i]] + 1);
            idxs.push_back(batch.add(tree.tokens[i], pos0 + depth[i], seq_ids[i + 1], true));
        }
        CHECK(decode(ctx, batch));

        std::vector<int32_t> path;
        llama_tokens ids;
        if (monotone) {
            const auto ref = verify_monotone_ref(smpl.get(), ctx, idxs, tree);

            ids = common_sampler_sample_and_accept_tree_monotone(smpl.get(), ctx, idxs, tree.tokens, tree.parents, path);

            CHECK(path == ref.path);
            CHECK(ids  == ref.result);
        } else {
            ids = common_sampler_sample_and_accept_tree(smpl.get(), ctx, idxs, tree.tokens, tree.parents, path);
        }

        const bool ends_with_eog = monotone && !path.empty() && llama_vocab_is_eog(vocab, tree.tokens[path.back()]);

        CHECK(ids.size() == path.size() + !ends_with_eog);
        std::vector<int32_t> idxs_path = { idxs[0] };
        for (size_t i = 0; i < path.size(); ++i) {
            CHECK(tree.tokens[path[i]] == ids[i]);
            CHECK(tree.parents[path[i]] == (i == 0 ? -1 : path[i - 1]));
            idxs_path.push_back(idxs[path[i] + 1]);
        }
        process(batch, idxs_path);

        seqs.end(path, pos0);

        CHECK(llama_memory_seq_pos_max(mem, 0) == pos0 + (llama_pos) path.size());
        for (int s = 1; s < n_tree; ++s) {
            CHECK(llama_memory_seq_pos_max(mem, s) <= pos0);
        }

        result.insert(result.end(), ids.begin(), ids.end());

        stats.n_rounds++;
        stats.n_accepted += path.size();
        stats.n_empty    += path.empty();
        stats.n_eog      += ends_with_eog;
        for (size_t i = 0; i < tree.parents.size(); ++i) {
            if (tree.parents[i] != (int32_t) i - 1) {
                stats.n_branched++;
                break;
            }
        }
    }

    seqs.clear();
    for (int s = 1; s < n_tree; ++s) {
        CHECK(llama_memory_seq_pos_max(mem, s) == -1);
    }

    return result;
}

// verification must reproduce the sequential rollout for any tree
static void test_verify(llama_context * ctx, const common_params_sampling & sparams, const llama_tokens & prompt, int n_predict, int n_tree) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    const auto expected = generate_sequential(ctx, sparams, prompt, n_predict);

    std::mt19937 rng(3);
    gen_stats stats;

    const auto draft = [&](const common_sampler *, const llama_tokens & output, int n_max) {
        draft_tree tree;

        // random trees, with the expected tokens on some of the branches
        for (int i = 0; i < n_max; ++i) {
            const int32_t parent = (int32_t) (rng() % (i + 1)) - 1;

            std::vector<int32_t> path;
            for (int32_t cur = parent; cur >= 0; cur = tree.parents[cur]) {
                path.insert(path.begin(), cur);
            }

            bool on_path = output.size() + path.size() < expected.size();
            for (size_t j = 0; j < path.size() && on_path; ++j) {
                on_path = tree.tokens[path[j]] == expected[output.size() + j];
            }

            const llama_token id = on_path && rng() % 4 != 0 ? expected[output.size() + path.size()] : (llama_token) (rng() % llama_vocab_n_tokens(vocab));

            tree.tokens.push_back(id);
            tree.parents.push_back(parent);
        }
        return tree;
    };

    const auto result = generate_tree(ctx, sparams, prompt, n_predict, n_tree, false, draft, [](const auto &, const auto &) {}, stats);

    LOG_INF("%s: %zu tokens, %d rounds, %d accepted, %d with branches, %d without a match\n", __func__,
            result.size(), stats.n_rounds, stats.n_accepted, stats.n_branched, stats.n_empty);

    CHECK(result == expected);
    CHECK(stats.n_accepted > 0 && stats.n_branched > 0 && stats.n_empty > 0);
    CHECK(check_certificate(ctx, sparams, prompt, result) == 0);
}

// monotone verification of random trees with the tokens in vocab_tree
static void test_verify_monotone(const char * name, llama_context * ctx, const common_params_sampling & sparams, const llama_tokens & prompt,
        const llama_tokens & vocab_tree, int n_predict, int n_tree) {
    std::mt19937 rng(5);
    gen_stats stats;

    const auto draft = [&](const common_sampler *, const llama_tokens &, int n_max) {
        draft_tree tree;
        for (int i = 0; i < n_max; ++i) {
            tree.tokens.push_back(vocab_tree[rng() % vocab_tree.size()]);
            tree.parents.push_back((int32_t) (rng() % (i + 1)) - 1);
        }
        return tree;
    };

    const auto result = generate_tree(ctx, sparams, prompt, n_predict, n_tree, true, draft, [](const auto &, const auto &) {}, stats);

    const int n_diff = check_certificate(ctx, sparams, prompt, result);

    LOG_INF("%s: %s: %zu tokens, %d differ from the draw of the target, %d rounds, %d accepted, %d with branches, %d with an empty path\n", __func__, name,
            result.size(), n_diff, stats.n_rounds, stats.n_accepted, stats.n_branched, stats.n_empty);

    CHECK((int) result.size() == n_predict);
    CHECK(n_diff > 0);
    CHECK(stats.n_accepted > 0 && stats.n_branched > 0 && stats.n_empty > 0);

    // the check must reject an output with a token that is less probable than the draw
    bool rejected = false;
    for (size_t i = 0; i < vocab_tree.size() && !rejected; ++i) {
        auto bad = result;
        bad.resize(10 + i);
        bad.back() = vocab_tree[i];
        rejected = check_certificate(ctx, sparams, prompt, bad) == -1;
    }
    CHECK(rejected);
}

// monotone verification with known probabilities: p is proportional to exp(level) for the given tokens, at every position
static void test_monotone_rules(llama_context * ctx, const llama_tokens & prompt, llama_token id_eog) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    CHECK(llama_vocab_is_eog(vocab, id_eog));

    // A and B have the same probability
    const llama_token A = 10, B = 11, C = 12, D = 13, E = id_eog, X = 20;

    const auto make_sparams = [&](std::vector<std::pair<llama_token, int>> levels, uint32_t seed) {
        common_params_sampling sparams;
        sparams.seed     = seed;
        sparams.temp     = 16.0f;
        sparams.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
        sparams.tape     = true;

        // a float near 2^27 is a multiple of 8, so the logits of the model are rounded away
        for (const auto & [id, level] : levels) {
            sparams.logit_bias.push_back({ id, 134217728.0f + 16.0f*level });
        }
        return sparams;
    };

    std::vector<int32_t> path;

    // one round after the prompt
    const auto verify = [&](const common_params_sampling & sparams, const draft_tree & tree) {
        auto * mem = llama_get_memory(ctx);
        llama_memory_clear(mem, true);

        auto smpl = init_sampler(ctx, sparams, prompt);

        common_batch batch(ctx);
        for (size_t i = 0; i + 1 < prompt.size(); ++i) {
            batch.add(prompt[i], i, 0, false);
        }
        CHECK(decode(ctx, batch));

        const bool is_chain = tree.parents.empty();

        auto parents = tree.parents;
        for (size_t i = 0; is_chain && i < tree.tokens.size(); ++i) {
            parents.push_back((int32_t) i - 1);
        }

        common_speculative_tree_seqs seqs(ctx, 0, 1, 14);
        const auto seq_ids = seqs.begin(parents);

        const llama_pos pos0 = prompt.size() - 1;

        batch.clear();
        std::vector<int32_t> idxs = { batch.add(prompt.back(), pos0, seq_ids[0], true) };
        std::vector<llama_pos> depth;
        for (size_t i = 0; i < tree.tokens.size(); ++i) {
            depth.push_back(parents[i] < 0 ? 1 : depth[parents[i]] + 1);
            idxs.push_back(batch.add(tree.tokens[i], pos0 + depth[i], seq_ids[i + 1], true));
        }
        CHECK(decode(ctx, batch));

        const auto ids = common_sampler_sample_and_accept_tree_monotone(smpl.get(), ctx, idxs, tree.tokens, tree.parents, path);

        // the sampler moves by the number of output tokens, on every branch
        common_sampler_tape tape;
        CHECK(common_sampler_get_tape(smpl.get(), tape));
        CHECK(tape.pos == (int64_t) (prompt.size() + ids.size()));
        CHECK(common_sampler_last(smpl.get()) == ids.back());

        return ids;
    };

    const auto is_path = [&](const std::vector<int32_t> & expected) { return path == expected; };

    // draw of the target at the given depth
    const auto draw = [&](const std::vector<std::pair<llama_token, int>> & levels, uint32_t seed, int depth) {
        const common_sampler_tape tape = { seed, 0 };
        std::pair<llama_token, int> res = { -1, 0 };
        double best = -INFINITY;
        for (const auto & cur : levels) {
            const double score = tape.log_u(prompt.size() + depth, cur.first)/std::exp((double) cur.second);
            if (score > best) {
                best = score;
                res  = cur;
            }
        }
        return res;
    };

    // all tokens are equally probable: equality is accepted, the deepest path wins, then the lowest index
    for (uint32_t seed = 0; seed < 20; ++seed) {
        const std::vector<std::pair<llama_token, int>> levels = { { A, 0 }, { B, 0 }, { C, 0 } };
        const auto sparams = make_sparams(levels, seed);

        auto ids = verify(sparams, { { A, B, C, A, B }, { -1, -1, 0, 1, 1 } });
        CHECK(is_path({ 0, 2 }));
        CHECK((ids == llama_tokens { A, C, draw(levels, seed, 2).first }));

        // node 3 is as deep as node 2, but was added later
        ids = verify(sparams, { { A, B, C, A }, { -1, -1, 1, 0 } });
        CHECK(is_path({ 1, 2 }));
        CHECK((ids == llama_tokens { B, C, draw(levels, seed, 2).first }));

        // a deeper path wins over one that was added first
        ids = verify(sparams, { { A, B, C, A, B }, { -1, 0, -1, 2, 3 } });
        CHECK(is_path({ 2, 3, 4 }));
        CHECK((ids == llama_tokens { C, A, B, draw(levels, seed, 3).first }));

        // a token without probability is not accepted
        ids = verify(sparams, { { X, A, A }, { -1, 0, 1 } });
        CHECK(is_path({}));
        CHECK((ids == llama_tokens { draw(levels, seed, 0).first }));

        // no draft
        ids = verify(sparams, {});
        CHECK(is_path({}));
        CHECK((ids == llama_tokens { draw(levels, seed, 0).first }));

        // no parents: each token follows the previous one
        ids = verify(sparams, { { C, B, X, A }, {} });
        CHECK(is_path({ 0, 1 }));
        CHECK((ids == llama_tokens { C, B, draw(levels, seed, 2).first }));
    }

    // EOG ends the path: no token after it, and nothing below it is accepted
    for (uint32_t seed = 0; seed < 20; ++seed) {
        const std::vector<std::pair<llama_token, int>> levels = { { A, 0 }, { B, 0 }, { E, 0 } };
        const auto sparams = make_sparams(levels, seed);

        auto ids = verify(sparams, { { E, A, E, A, B }, { -1, -1, 1, 0, 3 } });
        CHECK(is_path({ 1, 2 }));
        CHECK((ids == llama_tokens { A, E }));

        ids = verify(sparams, { { E }, { -1 } });
        CHECK(is_path({ 0 }));
        CHECK((ids == llama_tokens { E }));

        // a deeper path wins over one that ends with EOG
        ids = verify(sparams, { { E, A, B }, { -1, -1, 1 } });
        CHECK(is_path({ 1, 2 }));
        CHECK((ids == llama_tokens { A, B, draw(levels, seed, 2).first }));
    }

    // a token is accepted exactly when its level is at least the one of the draw
    const std::vector<std::pair<llama_token, int>> levels = { { A, 2 }, { B, 2 }, { C, 1 }, { D, 0 }, { E, 0 } };
    const draft_tree tree = { { D, C, B, A, A, B, D, C, A }, { -1, -1, -1, 1, 2, 2, 0, 4, 3 } };

    int n_empty = 0;
    int n_tie   = 0; // accepted tokens with the probability of the draw
    int n_more  = 0; // accepted tokens with a higher one
    int n_first = 0; // rounds where several paths are the longest

    for (uint32_t seed = 0; seed < 300; ++seed) {
        const auto level_of = [&](llama_token id) {
            return std::find_if(levels.begin(), levels.end(), [&](const auto & l) { return l.first == id; })->second;
        };

        std::vector<int>  depth;
        std::vector<bool> accepted;
        int best = -1;
        int n_best = 0;
        for (size_t i = 0; i < tree.tokens.size(); ++i) {
            const int parent = tree.parents[i];
            depth.push_back(parent < 0 ? 1 : depth[parent] + 1);
            accepted.push_back((parent < 0 || accepted[parent]) && level_of(tree.tokens[i]) >= draw(levels, seed, depth[i] - 1).second);
            if (accepted[i] && (best < 0 || depth[i] > depth[best])) {
                best   = i;
                n_best = 0;
            }
            n_best += accepted[i] && depth[i] == depth[best];
        }

        std::vector<int32_t> expected;
        for (int i = best; i >= 0; i = tree.parents[i]) {
            expected.insert(expected.begin(), i);
        }

        const auto ids = verify(make_sparams(levels, seed), tree);
        CHECK(path == expected);
        CHECK(ids.size() == path.size() + 1);
        CHECK(ids.back() == draw(levels, seed, path.size()).first);

        n_empty += path.empty();
        n_first += n_best > 1;
        for (size_t i = 0; i < path.size(); ++i) {
            const auto z = draw(levels, seed, i);
            n_tie  += ids[i] != z.first && level_of(ids[i]) == z.second;
            n_more += level_of(ids[i]) > z.second;
        }
    }

    LOG_INF("%s: %d empty paths, %d ties, %d more probable, %d with several longest paths\n", __func__, n_empty, n_tie, n_more, n_first);

    // B is always accepted as the first token, so this tree never gives an empty path
    CHECK(n_empty == 0 && n_tie > 0 && n_more > 0 && n_first > 0);

    // the same without B at the root: the path is empty when the draw is A or B
    for (uint32_t seed = 0; seed < 50; ++seed) {
        const auto ids = verify(make_sparams(levels, seed), { { D, C }, { -1, -1 } });
        const auto z   = draw(levels, seed, 0);
        CHECK(path == (z.second == 0 ? std::vector<int32_t> { 0 } : z.second == 1 ? std::vector<int32_t> { 1 } : std::vector<int32_t> {}));
        n_empty += path.empty();
        CHECK(ids.size() == path.size() + 1);
    }
    CHECK(n_empty > 0);
}

// a DFlash2 draft model with random weights for the given target, it only knows the tokens in vocab_draft
static void save_dflash2(const std::string & path_tgt, const std::string & path, int64_t n_embd, int64_t n_vocab, const std::vector<int64_t> & vocab_draft, int32_t block_size) {
    const int64_t n_head = 4;
    const int64_t n_ff   = 64;
    const int64_t rank   = 8;
    const int64_t kernel = 2;
    const int64_t group  = 64;
    const int64_t top_k  = vocab_draft.size();

    gguf_context_ptr src(gguf_init_from_file(path_tgt.c_str(), { true, nullptr }));
    gguf_context_ptr dst(gguf_init_empty());
    CHECK(src && dst);

    // the tokenizer is the one of the target
    gguf_set_kv(dst.get(), src.get());

    const std::vector<int32_t> target_layers = { 0, 1 };

    gguf_set_val_str(dst.get(), "general.architecture", "dflash");
    gguf_set_val_u32(dst.get(), "tokenizer.ggml.mask_token_id", 0);
    gguf_set_val_u32(dst.get(), "dflash.vocab_size", n_vocab);
    gguf_set_val_u32(dst.get(), "dflash.context_length", 1024);
    gguf_set_val_u32(dst.get(), "dflash.embedding_length", n_embd);
    gguf_set_val_u32(dst.get(), "dflash.block_count", 1);
    gguf_set_val_u32(dst.get(), "dflash.feed_forward_length", n_ff);
    gguf_set_val_u32(dst.get(), "dflash.attention.head_count", n_head);
    gguf_set_val_f32(dst.get(), "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(dst.get(), "dflash.block_size", block_size);
    gguf_set_val_u32(dst.get(), "dflash.conv_kernel_size", kernel);
    gguf_set_val_u32(dst.get(), "dflash.conv_group_size", group);
    gguf_set_val_u32(dst.get(), "dflash.selector_rank", rank);
    gguf_set_val_u32(dst.get(), "dflash.selector_top_k", top_k);
    gguf_set_arr_data(dst.get(), "dflash.target_layers", GGUF_TYPE_INT32, target_layers.data(), target_layers.size());

    ggml_context_ptr ctx(ggml_init({ 16*1024*1024, nullptr, false }));

    std::mt19937 rng(4);

    const auto add = [&](const char * name, float mean, float scale, std::vector<int64_t> ne) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, ne.size(), ne.data());
        std::normal_distribution<float> dist(mean, scale);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = scale > 0.0f ? dist(rng) : mean;
        }
        ggml_set_name(t, name);
        gguf_add_tensor(dst.get(), t);
    };

    const int64_t n_embd_head = n_embd/n_head;

    add("fc.weight",                   0.0f, 0.05f, { (int64_t) target_layers.size()*n_embd, n_embd });
    add("enc.output_norm.weight",      1.0f, 0.0f,  { n_embd });
    add("output_norm.weight",          1.0f, 0.0f,  { n_embd });
    add("output.weight",               0.0f, 0.02f, { n_embd, top_k });
    add("selector_predecessor.weight", 0.0f, 0.5f,  { rank, n_vocab });
    add("selector_successor.weight",   0.0f, 0.5f,  { rank, n_vocab });
    add("selector_hidden.weight",      0.0f, 0.05f, { n_embd, rank });
    add("blk.0.attn_norm.weight",      1.0f, 0.0f,  { n_embd });
    add("blk.0.attn_q.weight",         0.0f, 0.05f, { n_embd, n_embd });
    add("blk.0.attn_k.weight",         0.0f, 0.05f, { n_embd, n_embd });
    add("blk.0.attn_v.weight",         0.0f, 0.05f, { n_embd, n_embd });
    add("blk.0.attn_output.weight",    0.0f, 0.05f, { n_embd, n_embd });
    add("blk.0.attn_q_norm.weight",    1.0f, 0.0f,  { n_embd_head });
    add("blk.0.attn_k_norm.weight",    1.0f, 0.0f,  { n_embd_head });
    add("blk.0.ffn_norm.weight",       1.0f, 0.0f,  { n_embd });
    add("blk.0.ffn_gate.weight",       0.0f, 0.05f, { n_embd, n_ff });
    add("blk.0.ffn_down.weight",       0.0f, 0.05f, { n_ff, n_embd });
    add("blk.0.ffn_up.weight",         0.0f, 0.05f, { n_embd, n_ff });
    add("blk.0.attn_conv_base",        0.5f, 0.1f,  { n_embd, kernel, 2 });
    add("blk.0.attn_conv_proj.weight", 0.0f, 0.01f, { n_embd, 2*kernel*(n_embd/group) });
    add("blk.0.ffn_conv_base",         0.5f, 0.1f,  { n_embd, kernel, 2 });
    add("blk.0.ffn_conv_proj.weight",  0.0f, 0.01f, { n_embd, 2*kernel*(n_embd/group) });

    ggml_tensor * d2t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, top_k);
    std::copy(vocab_draft.begin(), vocab_draft.end(), (int64_t *) d2t->data);
    ggml_set_name(d2t, "d2t");
    gguf_add_tensor(dst.get(), d2t);

    CHECK(gguf_write_to_file(dst.get(), path.c_str(), false));
}

struct dflash2_result {
    int n_tokens;
    int n_diff; // tokens that differ from the draw of the target
    int n_eog;  // EOG tokens in the trees
    gen_stats stats;
};

// drafts from the DFlash2 lattice
static dflash2_result test_dflash2(common_params params, llama_model * model, llama_context * ctx, const common_params_sampling & sparams,
        const std::string & path_dft, const llama_tokens & prompt, int n_predict, int n_tree, bool monotone) {
    params.speculative.types                = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    params.speculative.draft.mparams.path   = path_dft;
    params.speculative.draft.n_max          = n_tree;
    params.speculative.draft.sampling       = monotone ? COMMON_SPECULATIVE_SAMPLING_MONOTONE_ZERO_ENTROPY : COMMON_SPECULATIVE_SAMPLING_ZERO_ENTROPY;

    auto params_dft = common_base_params_to_speculative(params);
    CHECK(params_dft.n_seq_extra == 0);

    auto init = common_speculative_init_from_params(params_dft, model, ctx);
    CHECK(init->context());

    params.speculative.draft.ctx_tgt = ctx;
    params.speculative.draft.ctx_dft = init->context();

    common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
    CHECK(spec);
    CHECK(common_speculative_n_max(spec.get()) == n_tree);

    auto * mem_dft = llama_get_memory(init->context());

    const llama_vocab * vocab = llama_model_get_vocab(model);

    const auto expected = generate_sequential(ctx, sparams, prompt, n_predict);

    gen_stats stats;

    int n_eog = 0; // EOG tokens in the trees

    // a sampler with another tape
    auto sparams_other = sparams;
    sparams_other.seed++;
    auto smpl_other = init_sampler(ctx, sparams_other, prompt);

    const auto draft = [&](const common_sampler * smpl, const llama_tokens & output, int n_max) {
        draft_tree tree;
        if (n_max <= 0) {
            return tree;
        }

        const llama_pos pos0 = prompt.size() + output.size() - 1;

        // only the accepted tokens may reach the draft context
        CHECK(llama_memory_seq_pos_max(mem_dft, 0) == pos0 - 1);

        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp = {};
        dp.drafting       = true;
        dp.n_max          = n_max;
        dp.pos0           = pos0;
        dp.id_last        = output.back();
        dp.prompt         = &prompt;
        dp.result         = &tree.tokens;
        dp.temp           = sparams.temp;
        dp.result_parents = &tree.parents;
        dp.smpl           = smpl;

        common_speculative_draft(spec.get());
        CHECK(llama_memory_seq_rm(mem_dft, 0, pos0, -1));

        CHECK((int) tree.tokens.size() <= n_max);
        for (size_t i = 0; i < tree.tokens.size(); ++i) {
            if (!monotone) {
                CHECK(!llama_vocab_is_eog(vocab, tree.tokens[i]));
            }
            n_eog += llama_vocab_is_eog(vocab, tree.tokens[i]);
        }
        for (const int32_t parent : tree.parents) {
            CHECK(parent < 0 || !llama_vocab_is_eog(vocab, tree.tokens[parent]));
        }

        // a monotone tree depends on the draft model only, not on the tape
        if (monotone) {
            draft_tree other;
            dp.drafting       = true;
            dp.result         = &other.tokens;
            dp.result_parents = &other.parents;
            dp.smpl           = smpl_other.get();

            common_speculative_draft(spec.get());
            CHECK(llama_memory_seq_rm(mem_dft, 0, pos0, -1));

            CHECK(other.tokens == tree.tokens && other.parents == tree.parents);
        }

        // a plain draft has no parents
        if (tree.parents.empty()) {
            for (size_t i = 0; i < tree.tokens.size(); ++i) {
                tree.parents.push_back((int32_t) i - 1);
            }
        }
        return tree;
    };

    const auto process = [&](const common_batch & batch, const std::vector<int32_t> & idxs) {
        bool is_tree = false;
        for (const auto & t : batch.tokens) {
            is_tree = is_tree || !t.seq_ids_extra.empty();
        }

        CHECK(common_speculative_process(spec.get(), batch));
        if (is_tree) {
            // skipped by the call above
            CHECK(llama_memory_seq_pos_max(mem_dft, 0) == batch.tokens[idxs[0]].pos[0] - 1);
            CHECK(common_speculative_process_path(spec.get(), batch, 0, idxs));
        }
        CHECK(llama_memory_seq_rm(mem_dft, 0, batch.tokens[idxs.back()].pos[0] + 1, -1));
    };

    const auto result = generate_tree(ctx, sparams, prompt, n_predict, n_tree, monotone, draft, process, stats);

    LOG_INF("%s: %s: %zu tokens, %d rounds, %d accepted, %d with branches, %d without a match, %d EOG tokens in the trees\n", __func__, monotone ? "monotone" : "exact",
            result.size(), stats.n_rounds, stats.n_accepted, stats.n_branched, stats.n_empty, n_eog);

    const int n_diff = check_certificate(ctx, sparams, prompt, result);

    if (monotone) {
        CHECK(n_diff >= 0);
        return { (int) result.size(), n_diff, n_eog, stats };
    }

    CHECK(result == expected);
    CHECK(n_diff == 0);
    CHECK(stats.n_branched > 0);
    // about 0.5 tokens per round with the wrong tape positions, 1.9 with the right ones
    CHECK(stats.n_accepted > stats.n_rounds);

    return { (int) result.size(), n_diff, n_eog, stats };
}

int main(int argc, char ** argv) {
    common_init();

    test_tape();
    test_log_phi();
    test_build_tree();

    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    const int n_tree = 15;

    params.fit_params    = false;
    params.warmup        = false;
    params.n_ctx         = 1024;
    params.n_batch       = 256;
    params.n_parallel    = 1;
    params.n_seq_extra   = n_tree - 1;
    params.n_outputs_max = params.n_batch;
    params.kv_unified    = true;
    params.swa_full      = true;

    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    CHECK(model && ctx);
    CHECK(common_context_can_branch(ctx));

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    const llama_tokens prompt = { 1, 2, 3, 1, 2, 5, 8 };

    common_params_sampling sparams;
    sparams.seed     = 11;
    sparams.temp     = 1.0f;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sparams.tape     = true;

    llama_tokens vocab_tree;
    for (llama_token id = 0; id < n_vocab; ++id) {
        vocab_tree.push_back(id);
    }

    test_verify(ctx, sparams, prompt, 200, n_tree);
    test_verify_monotone("temperature", ctx, sparams, prompt, vocab_tree, 200, n_tree);

    // a less uniform distribution
    {
        auto sparams_low = sparams;
        sparams_low.temp = 0.2f;

        test_verify_monotone("low temperature", ctx, sparams_low, prompt, vocab_tree, 200, n_tree);
    }

    // a sampler that depends on the tokens accepted before
    {
        auto sparams_pen = sparams;
        sparams_pen.samplers        = { COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
        sparams_pen.penalty_repeat  = 1.5f;
        sparams_pen.penalty_last_n  = 32;
        sparams_pen.penalty_present = 2.0f;
        sparams_pen.top_k           = 20;

        test_verify(ctx, sparams_pen, prompt, 200, n_tree);
        test_verify_monotone("penalties", ctx, sparams_pen, prompt, vocab_tree, 200, n_tree);
    }

    // a sampler with a random state that moves with each call
    {
        auto sparams_xtc = sparams;
        sparams_xtc.samplers        = { COMMON_SAMPLER_TYPE_XTC, COMMON_SAMPLER_TYPE_TEMPERATURE };
        sparams_xtc.xtc_probability = 0.5f;
        sparams_xtc.xtc_threshold   = 0.01f;

        test_verify_monotone("xtc", ctx, sparams_xtc, prompt, vocab_tree, 200, n_tree);
    }

    // a token is written as its id in hex, so this alternates between 3x and 4x
    {
        auto sparams_grm = sparams;
        sparams_grm.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= ([3] [0-7] [4] [0-9a-f])+" };

        test_verify_monotone("grammar", ctx, sparams_grm, prompt, llama_tokens(vocab_tree.begin() + 0x30, vocab_tree.begin() + 0x50), 200, n_tree);
    }

    // the draft model knows 15 tokens, restrict the target to the same ones so that some drafts match
    std::vector<int64_t> vocab_draft;
    for (int i = 0; i < 15; ++i) {
        vocab_draft.push_back(20 + 3*i);
    }
    for (llama_token id = 0; id < n_vocab; ++id) {
        if (std::find(vocab_draft.begin(), vocab_draft.end(), id) == vocab_draft.end()) {
            sparams.logit_bias.push_back({ id, -INFINITY });
        }
    }

    const std::string path_dft = params.model.path + ".dflash2";
    save_dflash2(params.model.path, path_dft, llama_model_n_embd(model), n_vocab, vocab_draft, 8);

    test_dflash2(params, model, ctx, sparams, path_dft, prompt, 300, n_tree, false);

    {
        const auto res = test_dflash2(params, model, ctx, sparams, path_dft, prompt, 300, n_tree, true);
        CHECK(res.n_tokens == 300);
        CHECK(res.n_diff > 0);
        CHECK(res.stats.n_branched > 0);
        CHECK(res.stats.n_accepted > res.stats.n_rounds);
    }

    // same with an EOG token that is drawn from time to time
    {
        auto params_eog = params;

        llama_model_kv_override ov = {};
        ov.tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
        ov.val_i64 = vocab_draft[4];
        snprintf(ov.key, sizeof(ov.key), "tokenizer.ggml.eos_token_id");
        params_eog.kv_overrides.push_back(ov);
        params_eog.kv_overrides.push_back({});

        auto init_eog = common_init_from_params(params_eog);
        CHECK(init_eog->context());
        CHECK(llama_vocab_is_eog(llama_model_get_vocab(init_eog->model()), vocab_draft[4]));

        for (uint32_t seed = 0; seed < 5; ++seed) {
            sparams.seed = seed;
            const auto expected = generate_sequential(init_eog->context(), sparams, prompt, 300);
            CHECK(expected.size() < 300 && expected.back() == vocab_draft[4]);

            gen_stats stats;
            const auto result = generate_tree(init_eog->context(), sparams, prompt, 300, n_tree, false, [&](const common_sampler *, const llama_tokens & output, int n_max) {
                // the expected path up to and including EOG, then a token after it that must not be reached
                draft_tree tree;
                for (size_t i = output.size(); i <= expected.size() && (int) tree.tokens.size() < n_max; ++i) {
                    tree.tokens.push_back(i < expected.size() ? expected[i] : vocab_draft[0]);
                    tree.parents.push_back((int32_t) tree.tokens.size() - 2);
                }
                return tree;
            }, [](const auto &, const auto &) {}, stats);
            CHECK(result == expected);
        }

        test_monotone_rules(init_eog->context(), prompt, vocab_draft[4]);

        // the output can end with an EOG token from the tree, or with one that the target samples
        int n_eog_draft  = 0;
        int n_eog_tree   = 0;
        int n_eog_target = 0;
        sparams.logit_bias.push_back({ (llama_token) vocab_draft[4], 1.0f });
        for (uint32_t seed = 0; seed < 20; ++seed) {
            sparams.seed = seed;
            const auto res = test_dflash2(params_eog, init_eog->model(), init_eog->context(), sparams, path_dft, prompt, 300, n_tree, true);
            CHECK(res.n_tokens < 300);
            n_eog_draft  += res.n_eog;
            n_eog_tree   += res.stats.n_eog;
            n_eog_target += 1 - res.stats.n_eog;
        }
        LOG_INF("%d outputs end with EOG from the tree, %d with EOG from the target\n", n_eog_tree, n_eog_target);
        CHECK(n_eog_draft > 0 && n_eog_tree > 0 && n_eog_target > 0);
    }

    std::remove(path_dft.c_str());

    LOG_INF("all tests passed\n");

    return 0;
}
