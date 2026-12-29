# Demuxing, Perceptual Reference Stream-Reencoding, Unified $(T, R, C)$ Chirplet Stage-Shells, and Closure-Causal Remuxing

## 1. Corpus Tokenization as Configured Demuxing, Stream-Reencoding, and Remuxing

Dataset tokenization over real multi-modal archives is **not** passive byte wrapping of legacy transport containers. Preserving raw uncompressed `.wav` PCM, high-bitrate `.mp3`/`.m4a`/`.ogg` entropy streams, `.mp4`/`.webm` packet muxes, or zlib-wrapped `.swf` containers as opaque `SPEC_U8` byte blobs injects arbitrary entropy-coder noise into sequence continuation while destroying closure-causal coarse-to-fine structure.

Every corpus cast to tokens is therefore parameterized by an explicit **`MuxReencodeConfig`** (`src.data.header.MuxReencodeConfig`), executing four deterministic maps:

$$\text{Container Octets} \xrightarrow{\text{Demux}} \{\text{Elementary Streams}\} \xrightarrow{\text{Reference Transcode}} \{\text{Sampled }(T, R, C)\text{ Fields}\} \xrightarrow{\mathcal{C}_{T,R,C}} \{\text{CC01 Stage-Shells}\} \xrightarrow{\text{Remux} \circ \text{CCV1}} (\text{ids\_u16}, \text{scopes\_u16})$$

Different `MuxReencodeConfig` instances may be selected within or across uses of a corpus (for example, low-latency interactive `HIGHSTREAMING_MUX_CONFIG` vs archival coarse-to-fine `LOWSTREAMING_MUX_CONFIG`, or `16 kbps` vs `24 kbps` Opus perceptual reference bitrates) without changing a single kernel or downstream `clodtok` / `ccctok` decoder contract.

---

## 2. Perceptual `> 95%`-Compression Opus Reference Law for Audio

Following [docs/metadata-access-SPEC.md](docs/metadata-access-SPEC.md) (Q24) and [docs/audio-opus-donor-dataset.md](docs/audio-opus-donor-dataset.md), audio streams are never tokenized as raw uncompressed PCM or legacy MP3 Huffman bitstreams. Instead, every audio stream—whether standalone (`.wav`, `.mp3`, `.ogg`, `.oga`, `.m4a`, `.flac`, `.aac`, `.opus`, `.mpga`), demuxed from video (`.mp4`, `.webm`, `.flv`, `.mov`, `.wmv`), or demuxed from Flash `DefineSound` / `SoundStreamBlock` tags (`.swf`)—passes through the declared perceptual **`libopus`** reference channel:

1. **Perceptual Reference Compression (`> 95%` compression ratio)**:
   - Default `audio_opus_bitrate_bps = 24000` (`24 kbps` VBR `libopus`, `20 ms` frames, `24 kHz` super-wideband reference grid).
   - Against standard stereo CD PCM (`44.1 kHz × 16-bit × 2 = 1,411.2 kbps`), `24 kbps` achieves a **`98.30%` compression ratio (`58.8×`)** (and against `44.1 kHz` mono PCM `705.6 kbps`, **`96.60%` compression**, strictly exceeding `95%` in all configurations).
   - Perceptually masked psychoacoustic noise and inaudible phase jitter are stripped *before* basis projection, yielding dramatic structural sparsity in the chirplet domain.
2. **50%-Overlapped Periodic $\sqrt{\text{Hann}}$ Tight-Frame COLA Framing**:
   - The decoded `24 kHz` reference waveform $x[n]$ is framed into 50%-overlapped windows of length $M \in \{16, 32\}$ (hop $H = M / 2$) using the periodic $\sqrt{\text{Hann}}$ analysis/synthesis window:
     $$w[n] = \sin\!\left(\frac{\pi(n + 1/2)}{M}\right), \qquad w^2[n] + w^2[n + M/2] \equiv 1 \quad \forall n \in [0, M/2).$$
   - Because $w^2[n] + w^2[n + M/2] \equiv 1$ holds identically at every sample, applying $w[n]$ on analysis and $w[n]$ on overlap-add synthesis (`synthesize_ola_chirplet_stream`) forms a **unitary tight frame** that eliminates boundary clicks even when high-frequency chirplet stage-shells are truncated at an arbitrary byte prefix.

---

## 3. Single Modality-Agnostic $(T, R, C)$ Unitary Chirplet + Spatial-Haar Operator

All sampled fields—stills, animated GIFs, video motion tracks, Opus-reference audio, and multi-channel numeric time series—share **one** $(T, R, C)$ transform in `nd_haar_fold` ([src/data/air/emit_fused.ml](../src/data/air/emit_fused.ml)) and `read_cc01_field` ([src/data/ccctok.py](../src/data/ccctok.py)), matching `FiniteProductChirpletFunctional`:

$$Y[\omega, x_s] = \operatorname{Haar}_{[T, R)}\!\left(\frac{1}{\sqrt{m}} \sum_{t=0}^{m-1} X[t, x_s]\, \exp\!\left(-2\pi i \left[\frac{k(\omega)\, t}{m} + r\, u_t^2\right]\right)\right), \qquad u_t = \frac{t + 1/2}{m} - \frac{1}{2}$$

where:
- **Signed Frequency Bijection** ($\omega \in [0, m) \leftrightarrow k(\omega) \in \mathbb{Z}/m\mathbb{Z}$, valid for every integer $m \ge 1$, even, odd, or prime):
  $$q(\omega) = \left\lfloor \frac{\omega + 1}{2} \right\rfloor, \qquad k(\omega) = \begin{cases} q(\omega) \bmod m & \omega \text{ odd} \\ (m - q(\omega)) \bmod m & \omega \text{ even.} \end{cases}$$
- **Temporal Dyadic Octave Stage**:
  $$d_t(\omega) = \begin{cases} 0 & \omega = 0 \\ \left\lceil \log_2(q(\omega) + 1) \right\rceil & \omega > 0 \end{cases} \implies 0 \le d_t(\omega) \le \lceil \log_2 m \rceil \quad \forall m \ge 1.$$
  Conjugate / forward-backward pairs $+q$ and $-q$ share the exact same $q(\omega)$ and therefore always inhabit the **same closure-causal stage enclosure** $s = \max(d_t(\omega), d_s)$. Any prefix cut retains a symmetric frequency ball $\{|k| \le Q(s)\}$ whose inverse transform is real and free of directional phase tearing.
- **Quadrature Lane Doubling**:
  When $T = 1$ (`act_chirp = 1`), each input channel $c \in [0, C)$ maps to interleaved $(\operatorname{Re}, \operatorname{Im})$ lanes $(2c, 2c + 1)$ (`c_eff = 2C`), precomputed in Q13 fixed-point (`_M_CHIRP` inside `_OFF_META`) so GPU, ANE, and CPU execute pure integer bit-deterministic arithmetic with zero transcendental drift.

### Realizations by $(T, R)$ Geometry (Zero Modality Branches)

| Modality / Stream | Geometry $(T, R)$ | Fast Temporal Axis $[0, T)$ | Spatial / Slow Envelope Axes $[T, R)$ | Wire / Mux Closure |
| :--- | :---: | :--- | :--- | :--- |
| **Still Images & Rasters** (`.png`, `.jpg`, `.webp`, `.bmp`, `.ico`, `.dds`, 1-frame `.gif`, SWF `DefineBits*`) | $(0, 2)$ | $m = 1$ (none) | 2D Lifting Haar across full canvas $(H, W)$ (`ll_grid` top-fold above $32\times 32$) | `CC01` |
| **Animated GIFs & Motion Tracks** (multi-frame `.gif`, demuxed `.mp4`/`.webm`/`.flv`/`.mov`/`.wmv` video) | $(1, 3)$ | Unitary quadratic-chirp DFT over $m \in [2, 32]$ frames (`2C` quadrature lanes) | 2D Lifting Haar across full canvas $(H, W)$ (`YCoCg-R` + dirty-tile skip) | `CC01` / `MUX1` |
| **Perceptual Audio** (`.wav`, `.mp3`, `.ogg`, `.oga`, `.m4a`, `.flac`, `.opus`, video/SWF audio via `libopus` `>95%`) | $(1, 1)$ | Unitary quadratic-chirp DFT within $M=32$ $\sqrt{\text{Hann}}$ COLA window | 1D Lifting Haar across $B$ hopped window envelopes (2D time-frequency quadtree) | `CC01` / `AUD1` |
| **Numeric Time Series** (`.csv`, `.tsv`, trajectory logs) | $(1, 1)$ | Unitary quadratic-chirp DFT within $M \le 32$ $\sqrt{\text{Hann}}$ COLA window | 1D Lifting Haar across $B$ hopped window envelopes + invertible affine chart | `TSR1` (`CC01` children) |
| **Flash Interactive Media** (`.swf` `FWS`/`CWS`/`ZWS`) | Compound | Timeline `SoundStreamBlock` + `DefineSound` → `libopus >95%` → $(1,1)$ Chirplets | `DefineBits*` → $(0,2)$ Haar `CC01`; bytecode → `AVM1`/`AVM2`; scene graph → `VGPH` | `SWF1` |

---

## 4. Recovering Closure-Causal Time-Series Structure: `highstreaminguinely` vs `lowstreaminguinely`

As established in [docs/metadata-access-SPEC.md](docs/metadata-access-SPEC.md) (Q6, Q22) and [docs/metadata-canonicalization-checklist.md](docs/metadata-canonicalization-checklist.md):

Let an arrival history be $A = (a_1, a_2, \dots, a_K)$, where each arrival $a_i$ spans $m_i$ temporal frames (for motion) or $B_i$ hopped COLA windows of length $M$ (for audio and time series). The stateful canonical transducer $F_m$ satisfies the prefix-extension law:

$$(\Gamma_i, \Delta_i) = F_m(\Gamma_{i-1}, a_i), \qquad P_i = P_{i-1} \Vert \Delta_i$$

1. **Global Causal Monotonicity Across Arrivals**: $\Delta_i$ depends solely on the causal state $\Gamma_{i-1}$ and current arrival $a_i$—never on future arrivals $a_{j > i}$.
2. **Local Coarse-to-Fine Closure Causality Within Each Arrival $\Delta_i$**: Inside $\Delta_i$, coefficients are partitioned into value-blind `CCA3` stage-shell enclosures ordered monotonically by $\text{lid} = (2 \cdot \max(d_t(\omega), d_s)) \mid \text{im}$, emitting sparse 64-ary support pyramids before nonzero zigzag values.
3. **Why Both Polling Regimes Are Necessary and Supported Parametrically**:
   - **`HIGHSTREAMING_MUX_CONFIG` (`highstreaminguinely`, $m = 4, B = 8$)**: Minimizes lookahead latency (~`68 ms` audio / `333 ms` motion) for live interactive/agentic closed-loop trajectories, trading away ultra-low-frequency cross-arrival consolidation.
   - **`LOWSTREAMING_MUX_CONFIG` (`lowstreaminguinely`, $m = 32, B = 1024$)**: Maximizes multi-second temporal-frequency compression and global coarse-to-fine prefix decodability across long musical phrases and camera pans, at the cost of waiting for the full polling window before emitting $\Delta_i$'s DC/fundamental stage.
   - **`DEFAULT_MUX_REENCODE_CONFIG` (`balanced`, $m = 16, B = 256$)**: Balances ~`1.33 s` motion / ~`1.7 s` audio causal arrival cadence with 5-octave temporal chirplet + 9-level envelope Haar sparsity.
   Because `CC01` records the exact realized arrival count $m_i$ in each arrival enclosure's metadata header (`am[0] = m_i`) and `(is_chirp, r_idx, no_anc)` in the 16-byte `CC01` stream prologue, **a single `read_cc01_field` / `clodtok` decoder inverts every polling schedule—including variable/adaptive arrival lengths within the same stream—unambiguously and without out-of-band configuration**.
