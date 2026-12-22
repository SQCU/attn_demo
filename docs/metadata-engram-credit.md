# When does a repeated Engram key help?

[Question 24](metadata-access-SPEC.md#q24--what-the-serialization-is-for) · [Which evidence is admitted](metadata-query-evidence.md) · [Engram neighborhoods](metadata-engram-neighborhoods.md) · [Vocabulary gradients](metadata-vocabulary-gradients.md)

**A useful repetition brings compatible predictions to the same
parameters.** A hot address can also bring exactly opposite updates
to those parameters. One can separate these effects with a closed
calculation at fixed target frequencies, vocabulary, sequence length
and rank-frequency curve.

This is an analysis of the proposal in the conversation. The numerical
examples below are consequences of specified probability laws. They
are independent of any measured optimizer or model speed.

## What a key means at prediction time

Fix a population of source draws and questions. Condition on a
public question type and an agreed prediction deadline. Write $H$ for
the admitted history just before the answer $Y$. For example, the
reader may already know the site, the containing field, its inherited
units and the live alternatives, while its value is still unknown.
Use a common answer space, including termination where needed.

| Observation of $H$ | What can recur |
|---|---|
| Serial key $K_s$ | A suffix of actual admitted bytes. A placement followed by two values can span a million absent coordinates. |
| Enclosure key $K_e$ | The role of this question in a binding or support, and the permitted operands it inherits. A change of unrelated siblings can preserve it. |
| Mixed key $K_m$ | A particular serial pattern in a particular kind of enclosure. |
| Effective address | The row or rows reached **after** hashing and any routing. Distinct logical keys can collide. |

A key derived from a value at commitment becomes a candidate for
the **next** prediction. Use the [eight-byte example](metadata-query-evidence.md#a-one-bit-distinction-in-eight-bytes)
to see why a shift of one matters. A structural label can also be
inadmissible if obtained from the answer or an excluded header field.

There are three different reasons to identify occurrences.

1. The **decoder** can forget a difference only if it preserves the
   promised observations and continuation behavior. This is the
   [receiver's equivalence](metadata-access-relations.md#the-receivers-equivalence).
2. A **one-step predictor** can pool histories at zero ideal log-loss
   cost if their conditional laws on the consistently named next
   outcomes agree. Equality of sets of legal outcomes alone is weaker.
3. A **memory table** can share an update profitably even across
   somewhat different laws. There can be a statistical tradeoff between
   lower variance and the cost of pooling. The exact inverse still has
   access to its full typed state.

For a deterministic key $K=f(H)$, the best unrestricted predictor using
only $K$ pays $H(Y\mid K)-H(Y\mid H)=I(Y;H\mid K)$ extra bits. Here
$H(\cdot)$ denotes entropy. With cheap baseline features $B_0$, the
maximum gain from adding $K$ is $I(Y;K\mid B_0)$ bits for an unrestricted
fit of those features. Taking $B_0$ to be the whole history makes this
gain zero. A computationally limited predictor can still benefit from
a different presentation. This is the distinction studied by
[Xu et al. on predictive information under computational constraints](https://arxiv.org/abs/2002.10689).
For a particular model family compare its best risks or matched
held-out losses. Neither is automatically an estimate of Shannon
mutual information.

## What the frequency curve buys

[Engram, sections 2 and 2.5](https://arxiv.org/html/2601.07372v2)
uses short language patterns and discusses exploiting skew in their
access frequencies. Every new grammar induces its own distribution.
The special byte `00` may answer a gap, a length, a measured zero or
a field edit. Frequency of that byte alone cannot tell us how often
the same prediction recurs.

For a logical key with masses $p_k$, sorted as $p_{(r)}$, report

$$
\begin{aligned}
M_m &= \sum_{r\le m} p_{(r)},\\
C_2 &= \sum_k p_k^2,\\
U_n &= \sum_k p_k [1-(1-p_k)^n].
\end{aligned}
$$

These are respectively the mass covered by the most frequent $m$ keys,
the chance of an equal key on two independent draws, and the expected
mass seen at least once in $n$ independent draws. A static top-$m$
cache under the same law covers $M_m$. A real access sequence has
order, correlations and a replacement policy. Repeat the analysis
for actual table addresses. A hash collision can increase apparent
reuse without adding any repeated semantic event.

For an exact finite Zipf law $p_{(r)}=r^{-\alpha}/H_{n,\alpha}$,
where $H_{n,\alpha}=\sum_{i=1}^n i^{-\alpha}$, the first two are
$H_{m,\alpha}/H_{n,\alpha}$ and $H_{n,2\alpha}/H_{n,\alpha}^2$.
Neither needs a fitted exponent on real data. Estimate frequencies
and held-out coverage directly. [Clauset, Shalizi and Newman](https://arxiv.org/abs/0706.1062)
explain why a straight log-log plot is weak evidence for a power law.

## From repeat probability to a gradient

Use a deliberately restricted model for one lookup. Key $k$
selects a column of logits added to a common baseline.
At the evaluation point all columns are zero and the reference
probability $r$ has full support. Let $\pi_k=\Pr(Y=\cdot\mid K=k)$.
With $e$ denoting one-hot vectors and natural-log loss,

$$
g=(r-e_Y)e_K^\top,\qquad
\mathbb E[g]_{:,k}=p_k(r-\pi_k).
$$

Define signal power $A$ and second moment $T$. For $B$ independent
examples, vector power SNR uses the trace of the gradient covariance.

$$
\begin{aligned}
A &= \|\mathbb E g\|_F^2
   = \sum_k p_k^2\|\pi_k-r\|^2,\\
T &= \mathbb E\|g\|_F^2
   = \sum_k p_k(1-2r^\top\pi_k+\|r\|^2),\\
\mathcal S_B &= B\,\frac{A}{T-A}.
\end{aligned}
$$

The denominator follows by subtracting the squared mean and dividing
the covariance of an average by $B$. The formula requires positive
variance. A scalar direction uses the same calculation after projecting
each gradient. The inverse relationship to the simple gradient noise
scale is discussed by [McCandlish et al.](https://arxiv.org/abs/1812.06162).

For an independent copy $(K',Y')$,

$$
A=\mathbb E\left[{\bf 1}_{K=K'}
       \langle r-e_Y,r-e_{Y'}\rangle\right].
$$

This is repeat probability times average agreement **given** a repeat.
With $r=\Pr(Y=\cdot)$, $T=1-\|r\|^2$ and

$$
A=\|P_{Y,K}-P_Y P_K^\top\|_F^2 .
$$

This is the population [Hilbert-Schmidt independence criterion](https://www.gatsby.ucl.ac.uk/~gretton/papers/GreBouSmoSch05.pdf#page=5)
with equality kernels, since it is the squared norm of the
cross-covariance of the two one-hot vectors. It weights departures
from independence differently from mutual information. Independent
cross-pairs avoid counting a gradient's product with itself as signal.

### The cost of merging two addresses

Pool keys $a,b$ into one column and leave the remaining keys unchanged.
Hold the target spelling, examples, reference and per-column metric
fixed. Let $p=p_a+p_b$, $\lambda=p_a/p$ and
$\bar\pi=\lambda\pi_a+(1-\lambda)\pi_b$.

| Quantity | After minus before |
|---|---|
| Probability of a repeated key | $2p_a p_b$ |
| Squared mean gradient $A$ | $2p_a p_b\langle\pi_a-r,\pi_b-r\rangle$ |
| Optimal log loss using only the key, in bits | $p_a D_{\mathrm{KL}}(\pi_a\Vert\bar\pi)+p_b D_{\mathrm{KL}}(\pi_b\Vert\bar\pi)$ |

Here the KL divergences use base-two logarithms. The last
row is $p$ times the weighted Jensen–Shannon divergence. Expand the
entropy difference $pH(\bar\pi)-p_aH(\pi_a)-p_bH(\pi_b)$ to get it.
This is the merge cost in [Slonim and Tishby's agglomerative information
bottleneck](https://proceedings.neurips.cc/paper_files/paper/1999/file/be3e9d3f7d70537357c67bb3f4086846-Paper.pdf#page=4).
The middle row comes from squaring the sum of the two mean columns.
$T$ stays fixed. It is possible to gain initial gradient SNR while
losing predictive information. Identical nonbaseline laws improve
reuse and SNR with zero information cost. Equal masses with opposite
errors lose the entire pair's first-order signal.

These are statements about **pooling predictor addresses**. A shared
predictor row never authorizes removing a distinction needed by the
inverse. If a role or gate remains visible elsewhere, perform the
information comparison conditional on that retained context.

### A spurious gain on the archived bytes

In the [endpoint records](metadata-query-evidence.md#a-one-bit-distinction-in-eight-bytes)
let $U$ be the fair hidden location bit and the last rank be
$Y=U\mathbin{\mathrm{xor}}N$, with independent noise
$\Pr(N=1)=\epsilon$. Those four full rows and their two restricted
rows suffice. Immediately before the target, the full suffix identifies
$U$. The endpoint suffix is constant. The full suffix buys
$1-h_2(\epsilon)$ bits, where $h_2$ is binary entropy. Under a
uniform baseline, the two full keys have masses $1/2$ and squared
deviations $(1-2\epsilon)^2/2$. Thus

$$
\mathcal S_{\rm full}/B =
\frac{(1-2\epsilon)^2}{2-(1-2\epsilon)^2},\qquad
\mathcal S_{\rm endpoints}/B=0.
$$

At zero noise the full key saves a bit and gives unit per-example
SNR. That is legitimate for full-stream prediction. Crediting the
same gain to an endpoint-only reader would reward the disclosure of
an excluded placement. At noise $1/2$ the gain vanishes but the
unpermitted bit is **still visible**. Predictive measurements alone
cannot establish the view law.

## The same Zipf law can give zero or positive credit

Suppose the admitted prefix identifies a serial pattern $K$ and
an independently fair enclosure bit $S$. An enclosure has two ports.
The bit says whether the mapping between local and global port
numbers is reversed. Define a local answer $J$ and its global name
$Y=J\mathbin{\mathrm{xor}} S$. Both presentations are exactly
reversible using the same already known $S$. Each takes one binary
decision. Compare independent queries with identical preceding bytes.

Let $\Pr(K=i)=1/(iH_n)$ for $1\le i\le n$, $n\ge2$ and
$H_n=\sum_{i=1}^n 1/i$. Draw $J$ independently of $S$ given $K$.

| Serial pattern | $\Pr(J=1\mid K)$ | $\Pr(Y=1\mid K)$ |
|---|---:|---:|
| 1 | $3/4$ | $1/2$ |
| 2 | $0$ | $1/2$ |
| 3 through $n$ | $1/2$ | $1/2$ |

The first pattern has exactly twice the mass of the second. Its bias
of $+1/4$ cancels the other's $-1/2$ in the marginal. Both target
histograms are uniform. Both keys individually are independent of
$Y$. The pair is informative. With $h_2$ the binary entropy,

$$
I(Y;K)=I(Y;S)=0,\qquad
I(Y;K\mid S)=I(J;K)=\frac{3/2-h_2(3/4)}{H_n}.
$$

An additive logit table $b_K+c_S$ for $Y$ has zero population gradient
at uniform predictions in **both** tables. The loss is convex in these
parameters, so the uniform prediction is optimal in this family.
A mixed table can recover the conditional distribution. For $J$ the
serial table alone can recover it. A deterministic probability zero
is attained as a limit for finite softmax logits. A nonlinear gate or
a backbone with access to both inputs can also learn interactions.

Apply the previous calculation at $r=(1/2,1/2)$. The squared deviations
of the first two local conditional laws are $1/8$ and $1/2$. Hence
$A_J=(1/8+1/8)/H_n^2$. Splitting each pattern by $S$ gives two
columns of half the mass and the same deviation norm. In each
single-table case $T=1/2$.

| Answer and table | $A$ | $\mathcal S_B/B$ | At $n=2$ |
|---|---:|---:|---:|
| Global $Y$, serial $K$ | $0$ | $0$ | $0$ |
| Global $Y$, mixed $(K,S)$ | $1/(8H_n^2)$ | $1/(4H_n^2-1)$ | $1/8$ |
| Local $J$, serial $K$ | $1/(4H_n^2)$ | $1/(2H_n^2-1)$ | $2/7$ |

For $n=2$ the same $2:1$ serial frequencies buy zero or approximately
0.459 bits of predictive information for the serial table. The two
serial comparisons even have the same number of parameters. The
mixed table has twice as many columns. No choice here changes
$H(Y\mid K,S)=H(J\mid K,S)$. The representation changes which learner
can exploit the dependence. The position of $S$ in the public past is
essential. If it is still unknown, a private convention would destroy
the inverse. If its value is excluded, using it violates the query.

### What order alone can do at the same frequencies

Let $Z$ be another retained field, independent of $S,K,J$ and drawn
from the same distribution as $K$. Give $K,Z$ the same fixed-width
code, for instance two possible three-byte words for $n=2$.
Each has a stable identity and its own use. Both must arrive before
the last answer in this task. Their relative order has no meaning.
Two public format choices for the same facts are

```text
S   K   Z   answer
S   Z   K   answer
```

The last three bytes before the answer have exactly the same law
in both formats. They are independent of the answer in the first.
In the second they expose $K$. The reader knows the role of each
word from the public order. At $n=2$ the ideal information gain over
the marginal predictor at that decision is

| Last word | Suffix alone for global $Y$ | Suffix and $S$ jointly for global $Y$ | Suffix alone for local $J$ |
|---|---:|---:|---:|
| $Z$ | 0 bits | 0 bits | 0 bits |
| $K$ | 0 bits | 0.459 bits | 0.459 bits |

This separates two legal changes. Moving a related field next to
the answer can help a mixed predictor. Giving that answer a local
name can make the very same dependence usable by a serial predictor.
Both orders retain every field. The full-history optimum is identical.

This example isolates one decision. Recoding a whole stream changes
later suffixes too. One must count those changes before attributing a
whole-corpus effect to this mechanism. An actual [Engram block](metadata-engram-neighborhoods.md#isolating-the-tokenizer-contribution)
uses learned projections, gates and later computations. The table above
is a special model of its possible supervision.

## Reading the three training arguments separately

### Choosing the evidence

For the supplied majority example, let $L$ be the sum of the three
independent fair signed active operations. Then $|L|$ is 3 with
probability $1/4$ and 1 otherwise. Its mean is $1.5$ and variance
$0.75$. Multiplication of each independent exterior sign by the label
preserves its zero mean and unit variance. Under the specified scalar
readout an active logit bonus $\beta$ scales each exterior contribution
relative to an active one by $e^{-\beta}$. The common deterministic
normalization cancels from power SNR.

$$
\mathcal S(N,\beta)=
\frac{2.25}{0.75+(N-3)e^{-2\beta}}.
$$

The hard selection gives 3. Its ratios to the diffuse initial
readouts at $N=192,24,3$ are $253,29,1$. The last comparison is the
control. If the graph mask gives exactly the same computation on the
same active arguments, it gives exactly the same readout gradient.
Physical omission can still remove storage, reads and differentiation.
Matching a final attention mask alone does not establish that earlier
states, routing features and positions agree.

The dynamic invocation path is useful when it is already available for
the question. Predicting which invocation fails from an earlier state
is a different task. If $H$ is the intended evidence and $R$ its beam,
the ideal predictive cost of discarding facts is $I(Y;H\mid R)$ bits
for $R=f(H)$. A path can omit a necessary write and a completed
traceback can disclose an answer. Both cases must be distinguished
from the variance calculation. The SGD counts in the supplied account
have not been independently reproduced here.

### Choosing a local alphabet

At a fixed known environment $s$, one decision can name any of the
$m_s$ live outcomes using an alphabet of size $\max_s m_s$ by a
public injection and its inverse. This is minimal for a uniform
one-symbol budget by counting. Singleton decisions can be silent when
the continuation is known. A learned association cannot stand in for
the public inverse. Enumerating a Cartesian product of environments
and outcomes is unnecessary once the environment is known.

With a common set of $V$ targets, initial uniform predictions
$u$, balanced labels and centered input features $h$, the softmax
weight gradient is $g_W=(u-e_Y)h^\top$. Its mean row $y$ is
$-\mathbb E[h\mid Y=y]/V$. Writing
$\eta=\mathbb E\|\mathbb E[h\mid Y]\|^2/\mathbb E\|h\|^2$ gives

$$
 A_W=\frac{\eta}{V}\mathbb E\|h\|^2,\qquad
 T_W=(1-1/V)\mathbb E\|h\|^2,\qquad
 \mathcal S_{W,B}=\frac{B\eta}{V-1-\eta}.
$$

With nonuniform labels, centered features and the same uniform
reference, $A_W=\sum_y p_y^2\|\mathbb E[h\mid y]\|^2$.
This is why target frequency and feature alignment must be recorded
together. A fixed byte vocabulary can change the latter substantially.
A live set of two among 256 bytes does not, by itself, shrink a dense
256-row head.

### Choosing a gradient path

The [LM head calculation](metadata-vocabulary-gradients.md#reading-the-gradient-bottleneck-paper)
concerns the map $W^\top(p-e_Y)$. For isotropic errors in the contrast
space with projector $P=I-\mathbf1\mathbf1^\top/V$, the expected
fraction of energy in the column space of $W$ is
$\operatorname{tr}(P\Pi_W)/(V-1)$ with $\Pi_W$ the column projector.
The estimate $\min(1,D/(V-1))$ assumes maximal correctly aligned
contrast rank. The simplex construction $WW^\top=P$ is possible at
$D\ge V-1$ by using an orthonormal basis for the contrast space and
padding columns if necessary. It preserves the norm of every
zero-sum logit error. This is a geometric statement. Across examples
those gradients can still cancel.

For example, stack $M$ heads $U_s=UR_s$ with $K$ rows, $UU^\top$
the $K$-way contrast projector and $R_s$ orthogonal. Use the supplied
balanced scope and cue model. A fair coin selects either the uniform
cue $x$ itself as the local target or an independent uniform category.
At $h=Ae_x=0$ the global head gives
$g_A=-U_s^\top e_J e_x^\top$. Define $\bar U=\mathbb E_s U_s$ and
$a=\|\bar U\|_F^2/\|U\|_F^2$. Then

$$
\mathbb E g_A=-\bar U^\top/(2K),\qquad
\mathbb E\|g_A\|_F^2=(K-1)/K,\qquad
\mathcal S_{A,1}=a/(4K-a).
$$

The global column rank stays $K-1$ and each target has projected
energy fraction $(K-1)/(MK-1)$. Pairwise negated orientations can
make $a=0$. Aligned orientations give $a=1$. Even identical projection
losses permit different first-order learning signals.

[Godey and Artzi](https://arxiv.org/html/2603.10145v1) report a 16-fold
difference in tokens to one loss threshold in a particular rank
comparison. Their 95–99% null-space figure concerns a **norm** fraction.
[Murugan](https://arxiv.org/html/2608.16671v1) separates forward and
backward changes and adds never-correct classes as a control.
[Copy-Paste Language Models](https://arxiv.org/html/2610.19247v1)
introduces a separate learned route for copying. Referencing an
inherited fact by a deterministic rank does not itself implement that
gradient route. None of these measurements supplies a multiplier for
this serialization.

## What to settle on the same sources

Start with the [existing comparison of legal traversals](metadata-engram-neighborhoods.md#isolating-the-tokenizer-contribution).
Hold the source, query, release history, promised cuts, exact inverse,
target and public side information fixed. Compare only explicitly
declared canonical alternatives. One grammar and one input must still
produce one result.

1. **Authorize the histories.** Establish the [two directions of the
   view law](metadata-query-evidence.md#an-exact-view-and-a-sparse-way-to-obtain-it).
   Make one comparison for full-stream prediction and another for an
   independently requested beam. Record the admitted input and target
   before the first unknown digit. Include header questions.
2. **Isolate order.** Hold token spelling fixed where possible and
   vary the public ordering of independent facts. If gaps or lengths
   change, record the resulting positions and align semantic questions
   by occurrence. Compare ordinary serial lookup under each order.
   No enclosure-specific lookup is required for this comparison.
3. **Isolate naming and sharing.** At the same decisions compare global
   and inherited names. Report key mass, chance of recurrence, held-out
   coverage, conditional answer laws and the pooling cost before and
   after hashing. Keep serial, enclosure, additive and mixed results
   distinct. Weigh source draws explicitly so long records do not
   quietly redefine the question. Keep all views of one draw on one
   side of any split.
4. **Separate selection and work.** Use full evidence where permitted,
   the same computation with exactly the beam's dependencies, and the
   physically sparse beam. Compare answers and effective histories
   before comparing gradients. If the admitted tasks differ, state
   the missing evidence and the risk of changing the target.

A training claim would need the actual derivative with respect to a
named common parameter block or direction. For independent draws $x,x'$
with gradients $G,G'$, the signal is $\mathbb E\langle G,G'\rangle$.
In the simple table the derivative inner product vanishes for different
keys. In a real Engram it can include shared projections, gates and
other updates. [The gate derivative](metadata-engram-neighborhoods.md#a-shared-gate-already-couples-the-neighborhoods)
explains how one head can change another's gradient. A measured
frequency histogram alone supplies none of those terms.

For an independent **source and question** draw aggregate all its
weighted positions into $G$, retaining their covariances. With constant
cost $C$ per draw, fixed parameters and a budget of $F$ FLOPs, the
SNR of an average over $\lfloor F/C\rfloor$ such draws is

$$
\left\lfloor F/C\right\rfloor
\frac{\|\mathbb E G\|^2}{\mathbb E\|G\|^2-\|\mathbb E G\|^2}.
$$

Multiple beams of one draw can be correlated. Group them before
claiming more independent evidence. Include actual parsing, index,
memory, routing, attention, output and backward costs at their
appropriate units. FLOPs alone cannot price traffic. Report time
and bytes separately. A dense output estimate of $6DV$ FLOPs per
position assumes three full matrix products with two FLOPs per
multiply-add. It changes only if the actual projection changes.

The useful optimization question is which exact presentation, at the
same source coverage and permitted evidence, makes the same target
predictable with less work. A gradient SNR comparison is informative
at a specified training point and parameterization. Also compare the
achievable loss and time to a matched held-out loss. Pooling can improve
a gradient statistic even while destroying a necessary distinction.
The sequence, selection and output effects cannot be multiplied as
independent measured gains.
