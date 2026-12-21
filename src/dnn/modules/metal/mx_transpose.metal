// Each simdgroup owns 32 adjacent entries of a transposed contraction.
// A power-of-two scale covers the largest magnitude without clipping.
// The residual in E4M3 ULPs is the probability of rounding up.
uint i = thread_position_in_grid.x;
float x = float(values[i]);
float peak = simd_max(abs(x));
int e = peak == 0 ? 0 : clamp(int(ceil(log2(peak/448.0f))),-127,127);
if ((i&31u)==0) scales[i/32] = uchar(e+127);
float v = min(448.f,ldexp(abs(x),-e));
int shift = max(-9,int(floor(log2(max(v,0x1p-9f)))));
shift = max(-9,shift-3);
float u = ldexp(v,-shift);
uint z = i + seed[0];
z = (z ^ (z >> 16))*0x7feb352du;
z = (z ^ (z >> 15))*0x846ca68bu;
z ^= z >> 16;
float noise = float(z >> 8)*0x1p-24f;
uint q = uint(floor(u)) + uint(noise < u-floor(u));
codes[i] = uchar((x<0 ? 128 : 0) + 8*(shift+9) + q);
