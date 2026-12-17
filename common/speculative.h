#pragma once

#include "llama.h"
#include "common.h"

#include <functional>

struct common_speculative;
struct common_sampler;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

// a draft tree is a list of tokens and the index of the parent of each one, -1 for the children of the root
// the root is the last sampled token and is not part of the list, parents always come before their children

// candidate for a child of a tree node
struct common_speculative_cand {
    llama_token id;
    int32_t     state; // passed back to expand() if the candidate is added to the tree
    double      score; // log score of the step from the parent
};

// depth is the depth of the node to expand, 0 for the root (which has state 0)
using common_speculative_expand_fn = std::function<void(int32_t state, int32_t depth, std::vector<common_speculative_cand> & cands)>;

// best-first tree: repeatedly add the candidate with the highest sum of scores along its path, up to n_max nodes and a depth of n_depth
// ties go to the parent that was added first, then to the lowest token id
void common_speculative_build_tree(
        int32_t n_max, int32_t n_depth, const common_speculative_expand_fn & expand,
        llama_tokens & tokens, std::vector<int32_t> & parents);

// zero-entropy score of each candidate: log softmax_i(beta*log(u_i)/q_i), -INFINITY where q_i is 0
// the largest one is the token that the draft distribution q selects with the tape values log_u
std::vector<double> common_speculative_ze_log_phi(const std::vector<double> & q, const std::vector<double> & log_u, double beta);

// sequences for decoding a draft tree in one batch of the target context
// each leaf has its own sequence, and these share the cells of their common prefix
struct common_speculative_tree_seqs {
    common_speculative_tree_seqs() = default;
    common_speculative_tree_seqs(llama_context * ctx, llama_seq_id seq_id, llama_seq_id seq_id_extra, int32_t n_extra);

    // prepare the memory to decode the tree after the main sequence
    // returns the sequences of each batch entry: entry 0 is the root, entry i + 1 is node i
    std::vector<std::vector<llama_seq_id>> begin(const std::vector<int32_t> & parents);

    // keep only the root (at pos0) and the accepted path (node indices) in the memory
    void end(const std::vector<int32_t> & path, llama_pos pos0);

    // drop the extra sequences, required when the main sequence changes in any other way than by appending to it
    void clear();

private:
    llama_context * ctx = nullptr;

    std::vector<llama_seq_id> seq_ids; // the main sequence, then the extra ones
    std::vector<llama_seq_id> leaf_of; // sequence that contains the path to node i, set by begin()
};

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash (DFlash2 only) sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // set both to draft a tree with zero-entropy sampling, if the sampler of the target has a tape
    // result_parents stays empty if the draft is not a tree: then each token follows the previous one
    std::vector<int32_t>        * result_parents = nullptr;
    const struct common_sampler * smpl           = nullptr;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
// sequences that decoded a tree are skipped, they need common_speculative_process_path() after verification
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// process the entries idxs of the batch, which are the root and the accepted path of the tree of seq_id
// call it before the next decode of the target context
bool common_speculative_process_path(common_speculative * spec, const common_batch & batch, llama_seq_id seq_id, const std::vector<int32_t> & idxs);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
