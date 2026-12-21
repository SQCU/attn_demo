/* The generators link exactly one public interpreter and a byte array.
 * Compile twice. Implicit dispatch reads the next sequential record and a
 * FIFO of open paths. Explicit dispatch reads two PC edges and uses a stack.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if EXPLICIT
#define INTERPRET interpret_explicit
#define MAGIC "EX01"
#else
#define INTERPRET interpret_implicit
#define MAGIC "IN01"
#endif

extern const unsigned char enclosure_bytecode[];
extern const uint64_t enclosure_size;

enum { ADD = 1, MUL, CONSTANT, SUM, DIFF, HAAR };
enum { HEADER = 10, TABLE = 18, RECORD = 11 };
#define NONE UINT32_MAX

typedef struct {
    uint64_t path;
    uint32_t pc, parent;
    int32_t x, y[2];
    uint8_t op, ready;
} Frame;

static uint32_t u16(const unsigned char *p) { return p[0] | ((uint32_t)p[1] << 8); }
static uint32_t u32(const unsigned char *p) { return u16(p) | (u16(p+2) << 16); }
static int32_t s16(const unsigned char *p) {
    uint32_t u = u16(p);
    return (int32_t)u - (u >= 32768 ? 65536 : 0);
}
static int32_t s32(const unsigned char *p) {
    uint32_t u = u32(p);
    return (int32_t)((int64_t)u - (u > INT32_MAX ? INT64_C(4294967296) : 0));
}
static int32_t checked(int64_t v) {
    if (v < INT32_MIN || v > INT32_MAX) {
        fputs("VM signed i32 overflow\n", stderr);
        exit(3);
    }
    return (int32_t)v;
}

static int32_t join(const Frame *f) {
    const int64_t a = f->y[0], b = f->y[1];
    if (f->op == HAAR) return (int32_t)((a + b) / 2);
    return checked(f->op == DIFF ? a - b : a + b);
}

/* A result carries its port. Return order cannot exchange operands. */
static void settle(Frame *frames, uint32_t id, int32_t value, int32_t *next) {
    while (frames[id].parent != NONE) {
        unsigned side = frames[id].path & 1;
        id = frames[id].parent;
        Frame *parent = frames + id;
        parent->y[side] = value;
        parent->ready |= (1u << side);
        if (parent->ready != 3) return;
        value = join(parent);
    }
    *next = value;
}

#if defined(STACK_HISTORY)
/* Every interpreter activation and the returned register, before reuse. */
#define TRACE_ARGUMENT , uint8_t *stack, size_t capacity
#define OPEN(path) ((void)0)
#define TERMINAL(path, v) ((void)0)
#define RETURNED(x) ((void)0)
#elif defined(LIVE_CAPTURE)
/* One prevalidated, single-tick SUM/DIFF guest. Same dispatch, distinct sink. */
#define TRACE_ARGUMENT , int32_t *trace, uint8_t *stack
#define OPEN(path) (trace[0] = (trace[0] << 4) | (int32_t)(path))
#define TERMINAL(path, v) (trace[(path) - 1] = (v))
#define RETURNED(x) (trace[3] = (x))
#else
#define TRACE_ARGUMENT
#define OPEN(path) printf("O %u %" PRIu64 " %u %d %u %d\n", t, path, op, arg, mask, f->x)
#define TERMINAL(path, v) printf("T %u %" PRIu64 " %d\n", t, path, v)
#define RETURNED(x) printf("S %u %d\n", t, x)
#endif

__attribute__((noinline))
int INTERPRET(const unsigned char *code, uint64_t size TRACE_ARGUMENT) {
    if (size < HEADER || memcmp(code, MAGIC, 4)) return 2;
    int32_t state = s32(code + 4);
    uint32_t ticks = u16(code + 8);
    if (!ticks) return 2;
#if EXPLICIT
    if (size < TABLE) return 2;
    uint32_t root = u32(code + HEADER);
    uint32_t limit = u32(code + HEADER + 4);
    if (size != TABLE + (uint64_t)RECORD * limit || root >= limit) return 2;
#else
    if (size == HEADER || size - HEADER >= NONE) return 2;
    uint32_t root = 0, limit = (uint32_t)(size - HEADER);
#endif
    Frame *frames = calloc(limit, sizeof(Frame));
    uint32_t *work = calloc(limit, sizeof(uint32_t));
    unsigned char *visited = NULL;
#if EXPLICIT
    visited = calloc(limit, 1);
    if (!visited) goto bad;
#endif
    if (!frames || !work) goto bad;
    for (uint32_t t = 0; t < ticks; ++t) {
        uint32_t used = 1, end = 1;
        work[0] = 0;
        frames[0] = (Frame){.path = 1, .parent = NONE, .x = state, .pc = root};
#if EXPLICIT
        memset(visited, 0, limit);
        while (end) {
            uint32_t id = work[--end];                   /* LIFO */
#else
        uint64_t offset = HEADER;
        uint32_t start = 0;
        while (start < end) {
            uint32_t id = work[start++];                 /* FIFO */
#endif
            Frame *f = frames + id;
            uint32_t child[2] = { NONE, NONE };
            uint32_t op, mask;
            int32_t arg = 0;
#if EXPLICIT
            if (f->pc >= limit || visited[f->pc]) goto bad;
            visited[f->pc] = 1;
            const unsigned char *row = code + TABLE + (uint64_t)RECORD * f->pc;
            op = row[0];
            arg = s16(row + 1);
            child[0] = u32(row + 3);
            child[1] = u32(row + 7);
            mask = (child[0] != NONE) | ((child[1] != NONE) << 1);
#else
            if (offset >= size) goto bad;
            uint32_t tag = code[offset++];
            op = tag >> 2;
            mask = tag & 3;
            if (op != SUM && op != DIFF) {
                if (size - offset < 2) goto bad;
                arg = s16(code + offset);
                offset += 2;
            }
#endif
            if ((op < SUM && mask) || ((op == SUM || op == DIFF) && arg)) goto bad;
            f->op = (uint8_t)op;
            OPEN(f->path);
            int32_t v;
            switch (op) {
            case ADD: v = checked((int64_t)f->x + arg); break;
            case MUL: v = checked((int64_t)f->x * arg); break;
            case CONSTANT: v = arg; break;
            case SUM:
            case DIFF:
            case HAAR:
                if (mask && f->path >= (UINT64_C(1) << 60)) goto bad;
                for (unsigned j = 0; j < 2; ++j) {
                    int32_t x = checked((int64_t)f->x + (j ? -arg : arg));
                    uint64_t path = 2*f->path + j;
                    if (mask & (1u << j)) {
                        if (used >= limit || end >= limit) goto bad;
                        frames[used] = (Frame){.path = path, .parent = id,
                                               .x = x, .pc = child[j]};
                        work[end++] = used++;
                    } else {
                        f->y[j] = x;
                        f->ready |= (1u << j);
                        TERMINAL(path, x);
                    }
                }
                if (f->ready == 3) settle(frames, id, join(f), &state);
                continue;
            default: goto bad;
            }
            TERMINAL(f->path, v);
            settle(frames, id, v, &state);
        }
#if EXPLICIT
        if (used != limit) goto bad;
#else
        if (offset != size) goto bad;
#endif
#if defined(LIVE_CAPTURE) || defined(STACK_HISTORY)
        /* Copy through the final ready byte, excluding tail padding. */
        if (stack) {
            const size_t n = (uint8_t *)(&frames->ready + 1) - (uint8_t *)frames;
#ifdef STACK_HISTORY
            const size_t stride = n*used + sizeof(state);
            if (capacity < stride) goto bad;
#endif
            for (uint32_t j=0; j<used; ++j) memcpy(stack+n*j, frames+j, n);
#ifdef STACK_HISTORY
            memcpy(stack+n*used, &state, sizeof(state));
            stack += stride;
            capacity -= stride;
#endif
        }
#endif
        RETURNED(state);
    }
    free(frames); free(visited); free(work);
    return 0;
bad:
    free(frames); free(visited); free(work);
    fputs("malformed bytecode\n", stderr);
    return 2;
}

#if !defined(LIVE_CAPTURE) && !defined(STACK_HISTORY)
int main(void) { return INTERPRET(enclosure_bytecode, enclosure_size); }
#endif
