// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <math.h>

// Caller-owned, fixed-size, one normal scheduler graph scope. No GPU waits or
// command retention. Compute graph command categories are conservative node
// ranges, not isolated kernel timing. "extra" includes blits AND event commands.
#define GGML_SSD_MAIN_MAX_INTERVALS 128
enum ggml_ssd_main_kind {
    GGML_SSD_MAIN_OTHER = 1,
    GGML_SSD_MAIN_LAYOUT_ONLY = 2,
    GGML_SSD_MAIN_MIXED = 4,
    GGML_SSD_MAIN_EXTRA = 8,
    GGML_SSD_MAIN_GRAPH = 7,
    GGML_SSD_MAIN_ALL = 15
};
// Distinct bit values for graph dependency regions, not operation clocks.
// Layout-only is an actual explicit-copy node-range category. Unknown includes
// any mixed, ambiguous or unlabelled range; extras may be blits or events.
enum ggml_ssd_main_phase {
    GGML_SSD_PHASE_QKV=1, GGML_SSD_PHASE_FLASH_PATH=2,
    GGML_SSD_PHASE_PROJECTION_TAIL=4, GGML_SSD_PHASE_MHC=8,
    GGML_SSD_PHASE_FFN=16, GGML_SSD_PHASE_LAYOUT=32,
    GGML_SSD_PHASE_UNKNOWN=64, GGML_SSD_PHASE_EXTRA=128
};
typedef unsigned (*ggml_ssd_main_phase_lookup)(const void * env, const void * tensor);
struct ggml_ssd_main_interval {
    double begin, end;
    unsigned kind, phase;
};
struct ggml_ssd_main_receipt {
    struct ggml_ssd_main_interval intervals[GGML_SSD_MAIN_MAX_INTERVALS];
    unsigned count;
    uint64_t graphs, finalized_graphs, graph_commands, graph_timed;
    uint64_t extra_commands, extra_timed, layout_nodes, other_nodes;
    bool graph_overflow, extra_overflow, incomplete_scope;
    // For one live caller-owned graph only. Never retained beyond end.
    const void * phase_env;
    ggml_ssd_main_phase_lookup phase_lookup;
};

static inline void ggml_ssd_main_record_phase(struct ggml_ssd_main_receipt * out,
        unsigned kind, unsigned phase, bool complete, double begin, double end) {
    const bool extra = kind == GGML_SSD_MAIN_EXTRA;
    if (extra) { ++out->extra_commands; } else { ++out->graph_commands; }
    if (!complete || !isfinite(begin) || !isfinite(end) || begin <= 0 || end <= begin) { return; }
    if (out->count >= GGML_SSD_MAIN_MAX_INTERVALS) {
        if (extra) { out->extra_overflow = true; } else { out->graph_overflow = true; }
        return;
    }
    const struct ggml_ssd_main_interval interval = { begin, end, kind, phase };
    out->intervals[out->count++] = interval;
    if (extra) { ++out->extra_timed; } else { ++out->graph_timed; }
}
static inline void ggml_ssd_main_record(struct ggml_ssd_main_receipt * out,
        unsigned kind, bool complete, double begin, double end) {
    ggml_ssd_main_record_phase(out,kind,kind==GGML_SSD_MAIN_EXTRA?GGML_SSD_PHASE_EXTRA:GGML_SSD_PHASE_UNKNOWN,
        complete,begin,end);
}
// Every substantive node must have one identical phase. Any disagreement,
// including layout+math, is a mixed/unknown command.
static inline unsigned ggml_ssd_main_merge_phase(unsigned current, unsigned next) {
    if (!current) { return next; }
    return current==next ? current : GGML_SSD_PHASE_UNKNOWN;
}
static inline bool ggml_ssd_main_graph_complete(const struct ggml_ssd_main_receipt * out) {
    return !out->incomplete_scope && !out->graph_overflow && out->graphs > 0 &&
        out->graphs == out->finalized_graphs && out->graph_commands > 0 &&
        out->graph_commands == out->graph_timed;
}
static inline bool ggml_ssd_main_all_complete(const struct ggml_ssd_main_receipt * out) {
    return ggml_ssd_main_graph_complete(out) && !out->extra_overflow &&
        out->extra_commands == out->extra_timed;
}
// Union observed GPUStartTime/GPUEndTime intervals in a common Metal clock.
// Independent category unions can overlap. This is not device occupancy.
static inline double ggml_ssd_main_union_us(const struct ggml_ssd_main_receipt * out, unsigned mask) {
    struct ggml_ssd_main_interval sorted[GGML_SSD_MAIN_MAX_INTERVALS];
    unsigned n = 0;
    for (unsigned i = 0; i < out->count; ++i) {
        const struct ggml_ssd_main_interval r = out->intervals[i];
        if (!(mask & r.kind)) { continue; }
        unsigned j = n++;
        while (j && sorted[j-1].begin > r.begin) { sorted[j] = sorted[j-1]; --j; }
        sorted[j] = r;
    }
    if (!n) { return 0; }
    double start = sorted[0].begin, end = sorted[0].end, sum = 0;
    for (unsigned i = 1; i < n; ++i) {
        if (sorted[i].begin > end) {
            sum += end - start;
            start = sorted[i].begin; end = sorted[i].end;
        } else if (sorted[i].end > end) {
            end = sorted[i].end;
        }
    }
    return (sum + end - start) * 1e6;
}
