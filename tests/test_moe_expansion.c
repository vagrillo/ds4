/* Golden cases for the routed-expert expansion selection rule
 * (ds4_moe_expansion.h).  CPU only: the GPU router kernels are held to the
 * same rule by the kernel-vs-reference tests; this file pins the rule
 * itself.  Run with `make test-moe`. */

#include "../ds4_moe_expansion.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        failures++; \
        printf("FAIL %s:%d ", __FILE__, __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
    } \
} while (0)

static void fill_power_law(float *p, uint32_t n) {
    /* A realistic router shape: fast decay after a few ranks. */
    double z = 0;
    for (uint32_t e = 0; e < n; e++) z += 1.0 / (double)(e + 1);
    for (uint32_t e = 0; e < n; e++) p[e] = (float)(1.0 / (double)(e + 1) / z);
}

int main(void) {
    float probs[512];
    uint32_t sel[DS4_MOE_ROUTER_SLOT_CAP];
    float w[DS4_MOE_ROUTER_SLOT_CAP];
    ds4_moe_route_cfg cfg;

    /* All-off cfg: plain top-K with raw probabilities. */
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_slots = cfg.k_native = 8;
    fill_power_law(probs, 256);
    uint32_t kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept == 8, "all-off kept %u != 8", kept);
    for (uint32_t i = 0; i < 8; i++) {
        CHECK(fabsf(w[i] - probs[sel[i]]) < 1e-6f, "all-off rank %u decayed", i);
        CHECK(i == 0 || w[i - 1] >= w[i], "all-off not descending at %u", i);
    }

    /* Ties break to the lowest expert id. */
    memset(probs, 0, sizeof(probs));
    probs[5] = 0.3f; probs[3] = 0.3f; probs[9] = 0.4f;
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept == 8 && sel[0] == 9 && sel[1] == 3 && sel[2] == 5,
          "tie order %u %u %u", sel[0], sel[1], sel[2]);

    /* Fixed expansion N=20: every slot kept, decay 0.99 -> 0.50 by rank. */
    fill_power_law(probs, 256);
    cfg.n_slots = 20; cfg.k_native = 8; cfg.decay_end = 0.50f;
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept == 20, "fixed N kept %u != 20", kept);
    for (uint32_t j = 8; j < 20; j++) {
        const float t = (float)(j - 8) / 11.0f;
        const float want = 0.99f + (0.50f - 0.99f) * t;
        CHECK(fabsf(w[j] - probs[sel[j]] * want) < 1e-6f,
              "fixed N rank %u factor %.4f != %.4f", j, w[j] / probs[sel[j]], want);
    }
    /* The decay does not jump when the cut point moves: rank factors depend
     * on the slot count, not on the kept count. */
    cfg.threshold = 0.8f;
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept >= 5 && kept <= 20, "threshold kept %u outside [5,20]", kept);
    for (uint32_t j = 8; j < kept; j++) {
        const float t = (float)(j - 8) / 11.0f;
        const float want = 0.99f + (0.50f - 0.99f) * t;
        CHECK(fabsf(w[j] - probs[sel[j]] * want) < 1e-6f,
              "threshold rank %u factor wrong", j);
    }
    for (uint32_t j = kept; j < 20; j++)
        CHECK(w[j] == 0.0f && sel[j] == sel[0], "dropped slot %u not zeroed/mirrored", j);

    /* Aggressive threshold: everything below the reference drops to the floor. */
    cfg.threshold = 10.0f;
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept == 5, "threshold 10 kept %u != floor 5", kept);
    cfg.threshold = 0.0f;
    cfg.no_decay = 1;
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept == 20 && fabsf(w[19] - probs[sel[19]]) < 1e-6f, "no_decay ignored");
    cfg.no_decay = 0;

    /* Single extra rank gets the midpoint factor. */
    cfg.n_slots = 9; cfg.threshold = 0.0f;
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept == 9 && fabsf(w[8] - probs[sel[8]] * 0.745f) < 1e-6f,
          "single extra factor %.4f != 0.745", w[8] / probs[sel[8]]);

    /* Custom decay end: first extra 0.99, last 0.30. */
    cfg.n_slots = 20; cfg.decay_end = 0.30f;
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(fabsf(w[8] / probs[sel[8]] - 0.99f) < 1e-5f, "D=0.30 first extra");
    CHECK(fabsf(w[19] / probs[sel[19]] - 0.30f) < 1e-5f, "D=0.30 last extra");

    /* Liquid ladder, tail_rel: hand-computed on a 16-expert router. */
    {
        float q[16] = {0.4f, 0.3f, 0.12f, 0.08f, 0.05f, 0.03f, 0.01f, 0.005f};
        for (uint32_t e = 8; e < 16; e++) q[e] = 0.0001f;
        memset(&cfg, 0, sizeof(cfg));
        cfg.k_native = 2; cfg.n_slots = 4; cfg.liquid = DS4_MOE_LIQUID_TAIL_REL + 1;
        cfg.liquid_t0 = 0.8f; cfg.liquid_tn = 0.4f;
        kept = ds4_moe_select_experts(q, 16, &cfg, sel, w);
        /* idx(2) = 0.30/0.30 = 1 > 0.8 -> 3; idx(3) = 0.18/0.12 > 0.4 -> cap 4. */
        CHECK(kept == 4, "tail_rel ladder kept %u != 4", kept);
        cfg.liquid_t0 = 1.0f;
        kept = ds4_moe_select_experts(q, 16, &cfg, sel, w);
        /* idx(2) = 1.0 <= t0 1.0 -> stop at the native budget. */
        CHECK(kept == 2, "tail_rel stop kept %u != 2", kept);
        cfg.liquid = DS4_MOE_LIQUID_TAIL + 1;
        cfg.liquid_t0 = 0.25f; cfg.liquid_tn = 0.15f;
        kept = ds4_moe_select_experts(q, 16, &cfg, sel, w);
        /* tail(2) = 0.30 > 0.25 -> 3; tail(3) = 0.18 > 0.15 -> cap 4. */
        CHECK(kept == 4, "tail ladder kept %u != 4", kept);
        cfg.liquid = DS4_MOE_LIQUID_ENTROPY + 1;
        cfg.liquid_t0 = 0.99f; cfg.liquid_tn = 0.99f;
        kept = ds4_moe_select_experts(q, 16, &cfg, sel, w);
        /* Peaked router: H/ln(16) ~ 0.55 <= t0 -> stop at the native budget. */
        CHECK(kept == 2, "entropy peaked kept %u != 2", kept);
        /* Uniform distribution: H = 1 exactly, above t0 0.99 -> cap. */
        for (uint32_t e = 0; e < 16; e++) q[e] = 1.0f / 16.0f;
        kept = ds4_moe_select_experts(q, 16, &cfg, sel, w);
        CHECK(kept == 4, "uniform entropy kept %u != 4", kept);
    }

    /* Liquid never drops below the native budget; a saturated threshold
     * (idx <= t0 at the first check) stops the ladder at the native top-K. */
    memset(&cfg, 0, sizeof(cfg));
    cfg.k_native = 8; cfg.n_slots = 20; cfg.liquid = DS4_MOE_LIQUID_TAIL_REL + 1;
    cfg.liquid_t0 = 1.0f; cfg.liquid_tn = 1.0f;
    fill_power_law(probs, 256);
    kept = ds4_moe_select_experts(probs, 256, &cfg, sel, w);
    CHECK(kept == 8, "saturated threshold kept %u != native 8", kept);
    CHECK(w[8] == 0.0f, "unused slot not zeroed under liquid");

    printf(failures ? "moe-expansion: %d FAILURES\n" : "moe-expansion: all golden cases pass\n",
           failures);
    return failures != 0;
}
