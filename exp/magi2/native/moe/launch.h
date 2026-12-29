#pragma once
#include <stdint.h>

// Private host bridge. The public descriptor is owned by magi2-core. CUDA
// copies this compact launch view into parameter space on the caller's stream.
struct Head {
    const uint8_t *gate_q, *gate_s, *down_q, *down_s;
    const float *router, *bias;
};
struct Span {
    const uint16_t *input;
    uint16_t *output;
    uint32_t rows;
    uint32_t reserved;
};
struct Wave {
    Span spans[2];
    Head weights[16]; // in ascending global head order
    uint32_t heads;
    uint32_t rows;
};
struct Task {
    uint32_t expert, start, count;
};
struct Status {
    uint32_t error, tiny, tasks[16];
};
struct Scratch {
    Status *status;
    uint32_t *bits, *offset, *base, *indices, *source, *inverse;
    Task *tasks;
    float *prob, *outer;
    uint8_t *aq, *as, *zq, *zs;
    uint16_t *pair;
    uint32_t groups, limit;
};
struct Args {
    Wave wave;
    Scratch tmp;
};
static_assert(sizeof(Wave) == 824 && sizeof(Status) == 72 && sizeof(Args) < 4096);
