/* Routed-expert budget expansion for the Qwen4 MoE families.
 * See ds4_moe_expansion.h for the selection rule and the flag semantics. */

#include "ds4_moe_expansion.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DS4_MOE_MAX_BANDS 8
#define DS4_MOE_DECAY_START 0.99f
#define DS4_MOE_DECAY_END_DEFAULT 0.50f

static struct {
    bool on;
    uint32_t n_layer, n_expert, k_native;
    uint32_t layer_start, layer_end;   /* static-expansion layer range */
    int attn_filter;
    int liquid_index;                  /* ds4_moe_liquid_index */
    bool no_prefill;
    bool liquid;
    float threshold, decay_end;
    bool no_decay;
    ds4_moe_band bands[DS4_MOE_MAX_BANDS];
    uint32_t band_count;
    uint32_t max_slots;
    /* Experts/token accounting, fed from the host's read-back windows. */
    bool stats_on;
    double *kept;                      /* n_layer entries */
    uint64_t tokens;
} g_moe;

const char *ds4_moe_expansion_configure(const ds4_moe_options *opts,
                                        uint32_t n_layer, uint32_t n_expert,
                                        uint32_t k_native, uint32_t slot_cap,
                                        char *err, uint32_t err_size) {
    memset(&g_moe, 0, sizeof(g_moe));
    if (!opts || (!opts->experts && !opts->liquid)) return NULL;
    /* Validate.  Every message names the flag that must change. */
    if (opts->experts && (opts->experts < 2 || opts->experts > slot_cap)) {
        snprintf(err, err_size, "ds4: --moe-experts must be between 2 and %u (backend slot limit)",
                 slot_cap);
        return err;
    }
    if (opts->expert_threshold < 0.0f || opts->expert_threshold > 10.0f) {
        snprintf(err, err_size, "ds4: --moe-expert-threshold must be in (0, 10], 0 disables the cut");
        return err;
    }
    if (opts->layer_start > opts->layer_end || opts->layer_end >= n_layer) {
        snprintf(err, err_size, "ds4: --moe-expert-layer-start/end must be a range within the %u decoder layers",
                 n_layer);
        return err;
    }
    g_moe.on = true;
    g_moe.n_layer = n_layer;
    g_moe.n_expert = n_expert;
    g_moe.k_native = k_native;
    g_moe.layer_start = opts->layer_start;
    g_moe.layer_end = opts->layer_end;
    g_moe.attn_filter = opts->attn_filter;
    g_moe.liquid_index = opts->liquid_index;
    g_moe.no_prefill = opts->no_prefill;
    g_moe.liquid = opts->liquid;
    g_moe.threshold = opts->expert_threshold;
    g_moe.no_decay = opts->no_expert_decay;
    g_moe.decay_end = opts->expert_decay_end > 0.0f && opts->expert_decay_end < 0.99f
        ? opts->expert_decay_end : DS4_MOE_DECAY_END_DEFAULT;
    g_moe.kept = calloc(n_layer, sizeof(double));
    if (!g_moe.kept) {
        snprintf(err, err_size, "ds4: --moe-experts: out of memory");
        return err;
    }
    g_moe.max_slots = k_native;
    if (opts->experts) g_moe.max_slots = opts->experts;
    if (opts->liquid) {
        /* Bands are required: "start-end:t0:tn:topE,..." over the decoder
         * layers; layers outside every band keep the native top-K. */
        const char *p = opts->liquid_rules;
        while (*p) {
            unsigned start, end, top;
            float t0, tn;
            if (sscanf(p, "%u-%u:%f:%f:%u", &start, &end, &t0, &tn, &top) != 5 ||
                start > end || end >= n_layer || t0 <= 0.0f || t0 > 1.0f ||
                tn <= 0.0f || tn > 1.0f || top < k_native || top > slot_cap) {
                snprintf(err, err_size,
                         "ds4: --moe-liquid-rules wants \"start-end:t0:tn:topE,...\" with 0<t<=1 and topE in [%u..%u]",
                         k_native, slot_cap);
                return err;
            }
            if (g_moe.band_count == DS4_MOE_MAX_BANDS) {
                snprintf(err, err_size, "ds4: --moe-liquid-rules: at most %d bands",
                         DS4_MOE_MAX_BANDS);
                return err;
            }
            ds4_moe_band *b = &g_moe.bands[g_moe.band_count++];
            b->start = start; b->end = end; b->t0 = t0; b->tn = tn; b->top = top;
            if (top > g_moe.max_slots) g_moe.max_slots = top;
            while (*p && *p != ',') p++;
            if (*p == ',') p++;
        }
        if (!g_moe.band_count) {
            snprintf(err, err_size, "ds4: --moe-liquid needs --moe-liquid-rules");
            return err;
        }
    }
    g_moe.stats_on = true;
    g_moe.tokens = 0;
    return NULL;
}

bool ds4_moe_expansion_active(void) { return g_moe.on; }

uint32_t ds4_moe_expansion_max_slots(void) {
    if (g_moe.on) return g_moe.max_slots;
    /* Without configure() k_native is 0: fall back to the Qwen4 native top-8
     * so the stock path allocates and routes exactly like upstream. */
    return g_moe.k_native ? g_moe.k_native : 8u;
}

static const ds4_moe_band *moe_band_for(uint32_t il) {
    for (uint32_t i = 0; i < g_moe.band_count; i++)
        if (il >= g_moe.bands[i].start && il <= g_moe.bands[i].end) return &g_moe.bands[i];
    return NULL;
}

ds4_moe_route_cfg ds4_moe_plan_for_layer(uint32_t il, bool linear_attn,
                                         bool prefill, bool *stats) {
    const uint32_t kn = g_moe.k_native ? g_moe.k_native : 8u;
    ds4_moe_route_cfg cfg = {kn, kn, 0.0f, 0.0f, 0, 0, 0.0f, 0.0f};
    if (stats) *stats = false;
    if (!g_moe.on) return cfg;   /* cfg already carries k_native fallback */
    if (il >= g_moe.n_layer ||
        (g_moe.attn_filter == DS4_MOE_ATTN_LINEAR && !linear_attn) ||
        (g_moe.attn_filter == DS4_MOE_ATTN_FULL && linear_attn) ||
        (prefill && g_moe.no_prefill)) return cfg;
    if (g_moe.liquid) {
        const ds4_moe_band *b = moe_band_for(il);
        if (!b) return cfg;
        cfg.n_slots = b->top;
        cfg.liquid = (uint32_t)g_moe.liquid_index + 1;
        cfg.liquid_t0 = b->t0;
        cfg.liquid_tn = b->tn;
        if (stats) *stats = true;
        return cfg;
    }
    if (il < g_moe.layer_start || il > g_moe.layer_end || !g_moe.max_slots ||
        g_moe.max_slots == g_moe.k_native) return cfg;
    cfg.n_slots = g_moe.max_slots;
    cfg.threshold = g_moe.threshold;
    cfg.decay_end = g_moe.decay_end;
    cfg.no_decay = g_moe.no_decay;
    if (stats) *stats = true;
    return cfg;
}

uint32_t ds4_moe_select_experts(const float *probs, uint32_t n_expert,
                                const ds4_moe_route_cfg *cfg,
                                uint32_t *sel, float *w) {
    const uint32_t ns = cfg->n_slots, k = cfg->k_native;
    /* Rank the top ns experts by probability, ties to the lowest id: a strict
     * scan over a copy with chosen entries poisoned. */
    float p[512];
    if (n_expert > 512) return 0;
    memcpy(p, probs, n_expert * sizeof(float));
    for (uint32_t s = 0; s < ns; s++) {
        float best = -1.0f;
        uint32_t id = 0;
        for (uint32_t e = 0; e < n_expert; e++)
            if (p[e] > best) { best = p[e]; id = e; }
        sel[s] = id;
        w[s] = best;
        p[id] = -1.0f;
    }
    uint32_t c;
    if (cfg->liquid) {
        /* Ladder: start at the native budget and add one rank while the
         * indecision index of the current budget stays above the threshold.
         * t0 judges the first check, tn every later one. */
        const int index = (int)cfg->liquid - 1;
        float kept = 0, entropy = -1.0f;
        if (index == DS4_MOE_LIQUID_ENTROPY) {
            /* Cut-independent: H(full router) / ln(n_expert). */
            double h = 0;
            for (uint32_t e = 0; e < n_expert; e++)
                if (probs[e] > 0.0f) h -= (double)probs[e] * log((double)probs[e]);
            entropy = (float)(h / log((double)n_expert));
        }
        for (uint32_t j = 0; j < k; j++) kept += w[j];
        c = k;
        for (;;) {
            float idx;
            if (index == DS4_MOE_LIQUID_ENTROPY) idx = entropy;
            else if (index == DS4_MOE_LIQUID_TAIL) idx = 1.0f - kept;
            else {
                idx = w[c - 1] > 0.0f ? (1.0f - kept) / w[c - 1] : 1.0f;
                if (idx > 1.0f) idx = 1.0f;
            }
            const float thr = c == k ? cfg->liquid_t0 : cfg->liquid_tn;
            if (idx <= thr || c >= ns) break;
            kept += w[c];
            c++;
        }
    } else if (cfg->threshold > 0.0f) {
        /* Keep while the probability stays above threshold * p(rank ns/2);
         * the top ns/4 ranks are the floor every token retains. */
        const uint32_t k_ref = ns / 2;
        const float p_ref = w[k_ref - 1];
        c = ns / 4 ? ns / 4 : 1;
        while (c < ns && w[c] >= cfg->threshold * p_ref) c++;
    } else {
        c = ns;
    }
    /* Extra ranks fade in: linear influence 0.99..decay_end across the full
     * slot count, applied before the caller renormalizes the kept weights. */
    if (ns > k && k && !cfg->no_decay)
        for (uint32_t j = k; j < c; j++) {
            const float t = ns - k > 1 ? (float)(j - k) / (float)(ns - k - 1) : 0.5f;
            w[j] *= DS4_MOE_DECAY_START + (cfg->decay_end - DS4_MOE_DECAY_START) * t;
        }
    /* Dropped slots mirror slot 0's expert at weight 0: downstream kernels
     * always read valid data and skip slots with a zero-weight test. */
    for (uint32_t j = c; j < ns; j++) {
        w[j] = 0.0f;
        sel[j] = sel[0];
    }
    return c;
}

bool ds4_moe_expansion_stats_on(void) { return g_moe.on && g_moe.stats_on; }

void ds4_moe_expansion_stats_note(uint32_t il, uint32_t kept_sum) {
    if (g_moe.kept && il < g_moe.n_layer) g_moe.kept[il] += kept_sum;
}

void ds4_moe_expansion_stats_note_tokens(uint32_t tokens) { g_moe.tokens += tokens; }

uint32_t ds4_moe_expansion_stats_tokens(void) { return (uint32_t)g_moe.tokens; }

double ds4_moe_expansion_stats_layer_avg(uint32_t il) {
    return g_moe.tokens && g_moe.kept && il < g_moe.n_layer
        ? g_moe.kept[il] / (double)g_moe.tokens : -1.0;
}

void ds4_moe_expansion_stats_reset(void) {
    if (g_moe.kept) memset(g_moe.kept, 0, g_moe.n_layer * sizeof(double));
    g_moe.tokens = 0;
}
