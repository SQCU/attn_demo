// Own the query derivative at i and the key/value derivatives at i.
// Revisit probabilities in each direction, never accumulate through atomics.
uint lane = thread_position_in_grid.x & 31u;
uint r = thread_position_in_grid.x >> 5;
uint t = qkv_shape[2], i = r % t;
uint base = r-i, stride = H*t*D;
constexpr int L = D/32;
float scale = rsqrt(float(D));
float dq[L], dk[L], dv[L];
for (int u=0; u<L; ++u) dq[u] = dk[u] = dv[u] = 0;
for (uint j=edges[2*i]; j<edges[2*i+1]; ++j) {
    uint a = base+max(i,j), b = base+min(i,j);
    uint q = a*D+lane, k = stride+b*D+lane, v = k+stride;
    uint o = a*(D+1)+lane;
    float dot = 0, delta = 0;
    for (int u=0; u<L; ++u) {
        uint p = u*32;
        dot += float(qkv[q+p])*float(qkv[k+p]);
        delta += dy[o+p]*(float(qkv[v+p])-state[o+p]);
    }
    float prob = exp(simd_sum(dot)*scale-state[a*(D+1)+D]);
    float ds = simd_sum(delta)*prob*scale;
    for (int u=0; u<L; ++u) {
        uint p = u*32;
        if (j<=i) dq[u] += ds*float(qkv[k+p]);
        if (j>=i) {
            dk[u] += ds*float(qkv[q+p]);
            dv[u] += prob*dy[o+p];
        }
    }
}
for (int u=0; u<L; ++u) {
    uint k = r*D+lane+u*32;
    result[k] = bfloat(dq[u]);
    result[k+stride] = bfloat(dk[u]);
    result[k+2*stride] = bfloat(dv[u]);
}
