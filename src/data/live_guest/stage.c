/* Fixed audiovisual host for the small loaded IN01 guest. No JIT or native
 * execution of a sampled controller. Its three-byte instructions are data. */
#define EXPLICIT 0
#define LIVE_CAPTURE
#include "interpreter.c"

enum { LANES = 16, NS = 320, NX = 64, NY = 32, SITES = 5 };
static int signbit_at(uint32_t x, unsigned bit) { return ((x >> bit) & 1) ? 1 : -1; }

static void project(uint32_t v, int *presentation, int8_t *events) {
    events[0] = (v & 31) == 0;
    events[1] = ((v >> 5) & 31) == 0;
    *presentation ^= events[1];
    int r = ((v >> 10) & 7) ? 0 : signbit_at(v,13);
    int a = r ? r * (((v>>24)&7) ? 1 : -1) : signbit_at(v,30);
    if (((v >> 14) & 31) >= (r ? 28 : 1)) a = 0;
    int b = a ? a * (*presentation ? -1 : 1) * (((v>>27)&7) ? 1 : -1) : signbit_at(v,31);
    if (((v >> 19) & 31) >= (a ? 28 : 1)) b = 0;
    events[2] = r; events[3] = a; events[4] = b;
}

void independent_words(const uint32_t *words, int n, int8_t *events) {
    int g = 0;
    for (int i=0; i<n; ++i) project(words[i], &g, events+i*SITES);
}

/* State is the oldest-first delay line. Rotation is implicit in tick % l.
 * A layer reads a snapshot, including when a slot reads another slot's port. */
void perform(int w, int l, int width, int depth, const int8_t *code,
             uint8_t *ring, int tick, int count, int8_t *events, uint8_t *history,
             int *presentation) {
    uint8_t stage[2][LANES];
    for (int t = tick; t < tick + count; ++t, events += SITES, history += w) {
        uint8_t *old = ring + w * (t % l);
        const uint8_t *x = ring + w * ((t+l-1) % l), *prev = x;
        const int8_t *op = code;
        int m = w;
        for (int d=0; d<depth; ++d) {
            uint8_t *next = stage[d & 1];
            for (int j=0; j<width; ++j, op+=3) {
                int u = prev[j % m], v = prev[(j + op[1]) % m];
                switch (op[0]) {
                    case 0: u += v; break;
                    case 1: u -= v; break;
                    case 2: u += v < 128 ? v : 256-v; break;
                    case 3: u += 3*(v >= 128); break;
                }
                next[j] = (uint8_t)(u + op[2]);
            }
            prev = next;
            m = width;
        }
        for (int j=0; j<w; ++j) {
            int y = old[j] + x[j] + prev[j % width];
            for (int k=j+w; k<width; k+=w) y += prev[k];
            old[j] = history[j] = (uint8_t)y;
        }
        uint32_t v = 0;
        for (int j=0; j<4; ++j) v |= (uint32_t)old[(4*(t%w)+j) % w] << (8*j);
        project(v, presentation, events);
    }
}

/* Observe loaded code before each dispatch. Record FIFO path order, the two
 * terminal values, the root return, the post-write register and presentation. */
static int dispatch_ticks(uint8_t *code, int *g, const int8_t *events, int n,
                          int32_t *trace, uint8_t *stack) {
    for (int i=0; i<n; ++i, events+=SITES, trace+=6) {
        code[15] ^= events[0];
        *g ^= events[1];
        trace[0] = 0;
        if (interpret_implicit(code, 17, trace, stack)) return 1;
        if (stack) stack+=90;
        code[4] = (uint8_t)(trace[3] + events[2]);
        trace[4] = code[4];
        trace[5] = *g;
    }
    return 0;
}

int guest_ticks(uint8_t *code, int *g, const int8_t *events, int n, int32_t *trace) {
    return dispatch_ticks(code,g,events,n,trace,NULL);
}

/* The same ordered supports implement synthesis and the signed residual
 * projection. In analysis the buffers are observations, never overwritten. */
int present(int phase, const int32_t *trace, int n, int8_t *events,
            int16_t *pcm, uint8_t *image, int analyze) {
    for (int t=0; t<n; ++t, trace+=6, events+=SITES, pcm+=NS, image+=NX*NY) {
        int x=trace[4], g=trace[5], jump=512+32*(x%16)+256*g;
        int sample=32*(x%10), left=8*(x%8), top=8*((x/8)%4);
        int ar=0, vr=0;
        for (int i=0; i<NS; ++i) {
            int v = 16384 - abs(phase-32768);
            int u = i-sample;
            int sign = (unsigned)u >= 32 ? 0 : (u < 16 ? 1 : -1);
            if (analyze) ar += sign * (pcm[i]-v);
            else pcm[i] = (int16_t)(v+2048*sign*events[3]);
            phase = (phase+jump) & 65535;
        }
        for (int j=0; j<NY; ++j) {
            int v=80+32*(((j+x/2)&31)<4)+16*g;
            int sign = (unsigned)(j-top) >= 8 ? 0 : (j-top < 4 ? 1 : -1);
            for (int i=0; i<NX; ++i) {
                int b=v+64*(((i+NX-x%NX)&63)<8);
                int s=(unsigned)(i-left)<8 ? sign : 0;
                if (analyze) vr += s*(image[NX*j+i]-b);
                else image[NX*j+i]=(uint8_t)(b+16*s*events[4]);
            }
        }
        if (analyze) {
            events[3] = (int8_t)(ar/(32*2048));
            events[4] = (int8_t)(vr/(64*16));
        }
    }
    return phase;
}
