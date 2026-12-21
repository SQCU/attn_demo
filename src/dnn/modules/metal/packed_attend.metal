// One SIMD group per head and query. Only the enclosing span is visible.
uint lane = thread_position_in_grid.x & 31u;
uint r = thread_position_in_grid.x >> 5;
uint t = qkv_shape[2], i = r % t;
uint base = r-i, stride = H*t*D;
constexpr int L = D/32;
float scale = rsqrt(float(D));
float q[L], y[L];
for (int u=0; u<L; ++u) {
    q[u] = float(qkv[r*D + lane + u*32]);
    y[u] = 0;
}
float maximum = -INFINITY, mass = 0;
for (uint j=edges[i*2]; j<=i; ++j) {
    uint p = (base+j)*D + lane;
    float sum = 0;
    for (int u=0; u<L; ++u) sum += q[u]*float(qkv[stride+p+u*32]);
    float score = simd_sum(sum)*scale;
    float top = max(maximum,score);
    float old = exp(maximum-top), add = exp(score-top);
    mass = mass*old + add;
    for (int u=0; u<L; ++u) y[u] = y[u]*old + add*float(qkv[2*stride+p+u*32]);
    maximum = top;
}
for (int u=0; u<L; ++u) state[r*(D+1)+lane+u*32] = y[u]/mass;
if (!lane) state[r*(D+1)+D] = maximum + log(mass);
