/* Routed-expert budget expansion for the Qwen4 MoE families.
 *
 * A sparse MoE router keeps only the native top-K experts per token.  The
 * expansion runs the layer with up to N slots instead and decides, per token,
 * how many of them to actually use, straight from the router probabilities:
 *
 *   Static (threshold > 0): keep experts while their probability stays above
 *   threshold * p(rank N/2), never below a floor of N/4, never above N.  This
 *   makes the count adaptive: dense tokens route to ~N experts, peaked tokens
 *   to fewer.
 *
 *   Liquid (liquid != 0): grow the budget one rank at a time while a
 *   router-indecision index stays above a threshold - t0 for the first check
 *   at the native budget, tn afterwards - up to the band's cap.  The budget
 *   never drops below the native top-K.
 *
 * When the budget exceeds the native top-K, ranks above K enter with a
 * linearly decaying influence, 0.99 for the first extra rank down to
 * decay_end for the last one (computed against the layer's slot count, so a
 * rank's factor does not jump when the cut point moves).  The decay applies
 * to the raw probability BEFORE the kept weights are renormalized: the routed
 * output keeps its scale and the model-trained top-K keep their relative
 * weight.  Dropped slots carry weight 0 and mirror slot 0's expert id, so
 * downstream kernels always read valid data and skip slots by a zero-weight
 * test.
 *
 * This header is the single source of truth for the rule; the GPU router
 * kernels implement the same math in parallel form and are tested against
 * ds4_moe_select_experts(). */

#ifndef DS4_MOE_EXPANSION_H
#define DS4_MOE_EXPANSION_H

#include "ds4.h"

#include <stdbool.h>
#include <stdint.h>

/* Router slot limit the expansion budgets against: the CUDA/ROCm router
 * validates n_used <= 32; the Metal kernel is raised to the same cap. */
#define DS4_MOE_ROUTER_SLOT_CAP 32

/* Selection plan for one layer - the fields the router kernels consume.
 * An inactive layer carries n_slots == k_native, threshold 0 and liquid 0,
 * which reduces every step below to the stock top-K path. */
typedef struct {
    uint32_t n_slots;      /* slots the layer runs with (== k_native when off) */
    uint32_t k_native;     /* the model's native top-K */
    float threshold;       /* 0 = fixed n_slots */
    float decay_end;       /* influence of the last extra rank (linear 0.99..D) */
    uint32_t no_decay;     /* extra ranks at full influence */
    uint32_t liquid;       /* 0 static, otherwise ds4_moe_liquid_index + 1 */
    float liquid_t0;       /* first ladder check, at the native budget */
    float liquid_tn;       /* checks at every budget above the native one */
} ds4_moe_route_cfg;

/* One liquid band: an inclusive decoder-layer range with its ladder
 * thresholds and budget cap. */
typedef struct {
    uint32_t start, end;
    float t0, tn;
    uint32_t top;          /* cap of the ladder (>= k_native) */
} ds4_moe_band;

/* Validate and install the startup configuration for a qwen4 model with
 * n_layer decoder blocks.  slot_cap is the backend's router slot limit.
 * Returns NULL and fills err (bounded by err_size) when the options are
 * inconsistent; the message starts with "ds4:" and is safe to print.
 * opts == NULL or an all-disabled opts is a no-op. */
const char *ds4_moe_expansion_configure(const ds4_moe_options *opts,
                                        uint32_t n_layer, uint32_t n_expert,
                                        uint32_t k_native, uint32_t slot_cap,
                                        char *err, uint32_t err_size);

/* True when an expansion configuration is installed. */
bool ds4_moe_expansion_active(void);

/* Slot count a layer runs with under the installed configuration: the largest
 * budget any layer can reach (native top-K when the expansion is off).  The
 * graph scratch buffers are sized from this. */
uint32_t ds4_moe_expansion_max_slots(void);

/* Resolve the selection plan of decoder layer il.  linear_attn is the layer's
 * attention type (ds4_qwen4_layer_is_linear); prefill marks a prompt-sized
 * batch (the expansion pauses there under no_prefill); stats reports whether
 * the layer contributes to the experts/token accumulator. */
ds4_moe_route_cfg ds4_moe_plan_for_layer(uint32_t il, bool linear_attn,
                                         bool prefill, bool *stats);

/* The selection rule, host form.  probs is the full softmax over n_expert
 * experts and sums to 1.  Fills rank-ordered ids and weights for exactly
 * cfg->n_slots slots (dropped slots get weight 0 and slot 0's id) and returns
 * the kept count.  Deterministic: ties break to the lowest expert id. */
uint32_t ds4_moe_select_experts(const float *probs, uint32_t n_expert,
                                const ds4_moe_route_cfg *cfg,
                                uint32_t *sel, float *w);

/* Experts/token stats.  The router kernels accumulate kept counts into a
 * device buffer; the host feeds the read-back windows through here and prints
 * them on its own reporting interval. */
bool ds4_moe_expansion_stats_on(void);
void ds4_moe_expansion_stats_note(uint32_t il, uint32_t kept_sum);
void ds4_moe_expansion_stats_note_tokens(uint32_t tokens);
uint32_t ds4_moe_expansion_stats_tokens(void); /* tokens since the last reset */
double ds4_moe_expansion_stats_layer_avg(uint32_t il); /* -1 before the first window */
void ds4_moe_expansion_stats_reset(void);

#endif /* DS4_MOE_EXPANSION_H */
