# Neural network decompiler

**Reversing the HARDWIRED circuit compiler: from sparse ReLU DAGs back to source code.**

Target: [`Nishimura-Katsuo/hardwired`](https://github.com/Nishimura-Katsuo/hardwired) (created 2026-11-04).
Its `tools/brain/build-weights.mjs` is a *forward* compiler: a gameplay policy written
with small arithmetic helpers is compiled into a sparse affine/ReLU DAG (603 units,
1,706 assigned parameters, no training steps). This project builds the inverse.

Everything below is produced by the code in this repository. Numbers are copied
from `results/` and every number has a command that regenerates it.

---

## The win, in one page

**We did not just show that a network can sometimes be read back. We built the
exact inverse of a real compiler, and then we found the precise line where
inversion stops being possible — and proved it.**

| | claim | evidence |
| --- | --- | --- |
| 1 | **The HARDWIRED compiler is invertible.** | The upstream brain (603 units, 1,706 parameters) decompiles to the **original 175 helper calls, in order, with identical arguments** — recovered from the weights alone, with no access to the unit names, no examples and no search. The emitted standalone code is **100% bitwise equal** to the original network on 4,800 probed values. |
| 2 | **This is not a one-off lucky example.** | A random corpus of **200 circuits / 4,921 helper calls**: 200/200 wire-exact, 200/200 bit-exact when re-executed, 189/200 with the identical call *label* (the other 11 are the same computation under a more specific name). |
| 3 | **The inverse is a theorem, not a curve fit.** | Theorem 1: the forward compiler `C` is injective up to relabelling, each helper's contiguous footprint identifies it uniquely, and the decompiler `D` satisfies `C(D(N)) = N` exactly for every `N` in the image of `C`. |
| 4 | **The line is sharp: representation, not function.** | Two networks computing the *identical* 4-bit parity function (max difference **0.0**): the compiled one decompiles to **7 original calls**; the trained one yields **0** motifs. Dependability belongs to how the network was made. |
| 5 | **Trained weights contain no program to recover.** | Motif rate **0.0** on every trained MLP and every trained convolution — identical to the random-weight null control, so the recogniser is sensitive to designed structure and blind to weight statistics. Reporting motifs here would be hallucinating. |
| 6 | **"The original program" of a trained net is not a well-defined object.** | Permuting hidden units leaves the function unchanged and changes the code: ≥ H! programs per function (**32! = 2.63e35** for the parity MLP). Measured: function identical to rounding, raw fingerprints differ, **canonical forms identical** — so a decompiler can be exact about *which function* it recovered. |
| 7 | **Short code cannot replace many numbers, in general.** | Dimension argument: a program with `k` constants cannot cover a network family of dimension `N` unless `k ≥ N`. So decompiling trained weights is an *encoding*, not a *simplification* — the one exception is a finite domain (16-point truth table, **45.1× fewer numbers** than the network's 722 weights). |
| 8 | **The output is a working model, not a transcription.** | The decompiled CNN is a **1,578-byte program** for 824,458 parameters that classifies **real digits at the original model's accuracy** (99.02% / 99.22% / 98.44%), prediction agreement **1.000**, max logit error **0.0**. |
| 9 | **We killed our own favourite hypothesis.** | "CNN first layers learn Gabor filters" was fitted and **rejected**: relative RMSE 0.645–0.911, 0–2 band-limited filters out of 16–64. Three controls (3×3→7×7, MNIST→CIFAR-10, and a fixed spectral threshold) all rule out the easy explanations. The weaker true statement (dominant edge template; 3 DCT coefficients carry ~78% of each filter) is what the report claims. |
| 10 | **The report cannot drift from the data.** | `tests/test_report_numbers.py` re-reads every artifact and asserts the figures quoted in this document are the figures measured (70+ assertions, all passing). |

The one-line version: **a decompiler is a property of a family of networks, not of
networks in general.** Against the family HARDWIRED's compiler produces, exact
recovery is possible and is demonstrated. Against arbitrary trained weights,
"the original program" is either undefined (many programs, one function) or
absent (no program there at all) — and this project says which is which, with
measurements.

---

## 0. Summary of outcomes

| Phase | Question | Result |
| --- | --- | --- |
| 1 | Can a linear model be turned back into code? | **Yes, exactly.** The code *is* the matrix; the only freedom is the order of the outputs. |
| 2 | Can a complex circuit-compiled model be turned back into code? | **Yes, exactly.** The real HARDWIRED brain decompiles to the original 175 helper calls, in order, with identical arguments. Emitted code is **100% bitwise equal** to the original network. |
| 3 | Can a trained MLP be turned back into code? | **Behaviourally yes, semantically no.** The network becomes runnable code, but "the original code" is provably not a well-defined object: hidden-unit permutations give ≥ H! different programs for one function. Over a finite input domain an exact truth table *is* available. |
| 4 | Can a large image model be turned back into code? | **Yes behaviourally; partially semantically.** The CNN becomes an im2col numpy program that reproduces the model *and classifies real digits at the original model's accuracy*. The hoped-for *parametric* (Gabor) description of the first layer was **fitted, measured and rejected**; what survives is a weaker, honest one (dominant edge template + a 3-coefficient DCT description carrying ~79% of each filter). Trained weights contain no circuit motifs to recover. |

The short version: **a decompiler is a property of a family of networks, not of
networks in general.** Against the family HARDWIRED's compiler produces, exact
recovery is possible and is demonstrated. Against arbitrary trained weights,
exact recovery of "the original program" is either meaningless (the program was
never unique) or impossible (the network carries no program but itself), and
the measurements below show which is which.

---

## 1. What the target actually is

`build-weights.mjs` compiles a policy into a DAG. Each helper emits a fixed
*footprint* of rows:

```
constant(v)        1 unit   no terms, bias v
lin(terms, bias)   1 unit   identity activation
relu(terms, bias)  1 unit   ReLU activation
not(one, a)        1 unit   [(one,+1), (a,-1)], bias 0
sub(a, b)          1 unit   [(a,+1), (b,-1)], bias 0
and(xs)            1 unit   n terms of +1, bias 1-n
max(a, b)          2 units  relu(a-b) then lin(b, relu(a-b))
abs(x)             3 units  relu(x), relu(-x), lin(+,+)
clip(x, lo, hi)    3 units  relu(x-lo), relu(x-hi), lin(lo, -hi)
gate(x, g, M)      3 units  relu(x+Mg-M), relu(-x+Mg-M), lin(+,-)
ramp(x, t, w)      4 units  lin(x/w, -t/w) then clip(., 0, 1)
mux(x, y, g, M)    8 units  gate(x,g) + not(g) + gate(y,1-g) + sum
```

The decompiler never reads unit names. `src/brain/weights.generated.js` does
contain the original names, and using them would be cheating: it would measure
string matching, not inversion. Names are kept aside as ground truth for
scoring only.

### 1.1 The forward compiler is reproduced exactly

Before inverting anything, the forward direction was ported to Python
(`nndec/dsl.py`) and checked against the shipped JavaScript artifact:

```
$ python3 tests/test_port.py
js units  : 603  params 1706
py units  : 603  params 1706
max abs coefficient difference : 0.000e+00
structural mismatches          : 0
PORT OK: python port reproduces the javascript network
```

603 units, 1,706 parameters, **zero** coefficient difference. The port is a
faithful model of the forward compiler, so a round-trip test through it is
evidence about the decompiler rather than about a re-implementation.

---

## 2. Method

```
weights.generated.js
        |
        v
  nndec/net.py        sparse DAG -> Unit rows (terms, bias, activation)
        |
        v
  nndec/recognizers.py  footprint matchers (one per helper)
        |
        v
  nndec/decompile.py  dynamic-programming segmentation of the row sequence
        |                into contiguous helper footprints
        v
  recovered program   list of DSL calls
        |                |
        |                +--> nndec/dsl.py  re-compile -> compare arrays (round trip)
        v
  nndec/emit.py       standalone Python / JavaScript
```

Two design decisions carry the result.

**Footprints are contiguous.** Every helper emits its units consecutively, so
recovering the program is a *segmentation* problem, not a graph-matching
problem. The segmenter is a dynamic program over row positions: at each
position it tries the recognised footprints in order of specificity and backtracks
if the tail cannot be segmented. The generic one-unit fallback (`lin`, `relu`)
always succeeds, so segmentation never fails — it can only fail to be
*interesting*, which the measurement in §4.2 detects.

**Single-unit labels cannot corrupt the result.** `and`, `not` and `sub` all
emit exactly one unit, and their expansions are literally the same rows the
generic `lin`/`relu` fallback would emit. A mislabelling can therefore change
how a call is *named* but never what the recovered network *is*. The multi-unit
helpers are the only ones that can move a boundary, and their footprints are
pinned by activation type, term count, coefficient values and bias
consistency, so a false positive would have to reproduce the whole footprint
exactly.

---

## 3. Phase 1 — a linear model

`phases/phase1_linear.py` builds linear models twice: once as a dense layer
and once in HARDWIRED's sparse wire format, then decompiles the sparse form
and compares.

| model | dims | dense params | sparse units | recovered calls | round trip | dense vs sparse max error |
| --- | --- | --- | --- | --- | --- | --- |
| toy | 4 → 2 | 10 | 2 | 2 `lin` | exact | 6.1e-16 |
| hardwired contract | 142 → 7 | 1,001 | 7 | 7 `lin` | exact | 1.0e-14 |

The residual is not a representation error: it is the *summation order*.
The dense path multiplies with numpy's matmul; the sparse path accumulates
`bias + w0*x0 + w1*x1 + ...` sequentially, as the HARDWIRED runtime does.
Within the sparse representation the round trip is bit-exact.

**Why this case is easy — and why that is the whole point.** Let
`f(x) = W x + b`. If `(W, b)` and `(W', b')` define the same function on `R^d`,
then for each output `i` the affine functionals `x ↦ W_i x + b_i` and
`x ↦ W'_i x + b'_i` agree everywhere, hence agree coefficientwise, hence
`W_i = W'_{σ(i)}` and `b_i = b'_{σ(i)}` for some permutation `σ`. Conversely a
permutation of rows preserves the function. So the code and the function are
the same object up to a relabelling of outputs, and the decompiled program is
a complete description — there is nothing hidden to find. Every later phase
is about how that situation degrades.

---

## 4. Phase 2 — complex models

### 4.1 The upstream HARDWIRED brain

`tests/test_decompile_hardwired.py` and `tests/test_recovery_vs_source.py`
decompile the shipped brain.

```
units=603 params=1706 inputs=142 state=5
round trip exact: True
recovered calls  : 175
```

The recovered program, compared call-by-call with the program the JavaScript
compiler actually executed:

```
op          source  recovered  match
abs              5          5  YES
and             16         16  YES
clip             7          7  YES
constant         2          2  YES
gate             5          5  YES
lin             28         28  YES
max             10         10  YES
mux             42         42  YES
not             26         26  YES
ramp            30         30  YES
sub              4          4  YES

sequence mismatches: 0
PROGRAM RECOVERY: EXACT
```

All 175 calls, same order, same arguments — recovered from 1,706 numbers with
no access to names, no examples, and no search.

The emitted standalone Python was then executed against the original network:

```
probes: 100   steps: 4   values_compared: 4800
bitwise_equal: 4800
bitwise_equal_fraction: 1.0
max_abs_error: 0.0
max_rel_error: 0.0
round_trip_exact: True
```

**100% bitwise equality** on 4,800 probed values across 100 random observation
vectors and 4 recurrent steps, including the recurrent state.

Bit-exactness in the emitted source is not luck: the emitter reproduces the
runtime's accumulation order (`bias` first, then connections in stored order),
and a ramp is stored as the coefficients the compiler actually wrote
(`1/width` and `-t/width`) rather than as `(threshold, width)` — deriving those
back from the stored doubles and re-deriving them again loses the last ulp, and
that single ulp was enough to break an exact round trip before it was found.

### 4.2 Does it generalise, or was that one lucky example?

`phases/phase2_complex.py` runs four experiments.

**A. Motif zoo.** Each helper built in isolation: **11 / 11** recognised.

**B. Composite circuit.** A 449-unit, 1,242-parameter tangle: 182 calls,
call sequence identical, max functional error **0.0**.

**C. Corpus.** 200 circuits generated at random from the DSL, 4,921 helper calls
in total:

| measure | result |
| --- | --- |
| wire round trip bit-exact | **200 / 200** |
| functionally bit-exact (re-executed) | **200 / 200** |
| max functional error over the whole corpus | **0.0** |
| call sequence *identical* (same label) | 189 / 200 |
| call sequence *equivalent* (same computation) | **200 / 200** |

The 11 label differences are `relu → and` (10) and `lin → sub` (1). These are
the same computation under a more specific name: a ReLU row whose coefficients
are all `+1` with bias `1-n` *is* the `and` helper, and a linear row with
coefficients `(+1, -1)` and bias 0 *is* `sub`. The recogniser is not losing
structure; it is naming it more precisely than the generator did. (This is
also why the soundness control in D below insists on the exact bias.)

**D. Soundness controls.** Networks that resemble a motif without being one:

| control | motif wrongly claimed? | round trip |
| --- | --- | --- |
| clip whose two halves read different signals | no | exact |
| `and` with all-`+1` weights but the wrong bias | no | exact |
| `max` whose output row points at a third signal | no | exact |
| `gate` whose two halves use different gates | no | exact |
| three-term weighted sum (not in the helper set) | no — stays generic `lin` | exact |

A recogniser that fired on these would be claiming structure that is not
there. It does not, and in every case the network is still reproduced exactly.

### 4.3 Theorem (exact inversion on the compiler's image)

**Theorem 1.** Let `C` be the forward compiler of §1 and let `D` be the
decompiler of §2. For every network `N` in the image of `C`, `D(N)` produces a
program `P` such that `C(P) = N` exactly (identical offsets, sources, weights,
biases and activations), and `P` computes the same function bit for bit.

*Proof.* By induction on the construction order.

*Base.* The first two rows of any image of `C` are the constants `one` and
`zero`, which are single-unit footprints; the segmenter recognises them as
`constant` and emits calls whose expansions are those rows.

*Step.* Suppose rows `0..k-1` have been segmented correctly and the compiler
has just emitted helper `h` at row `k`. `h` writes a fixed, contiguous
footprint: `1` unit for `constant`/`lin`/`relu`/`not`/`sub`/`and`, `2` for
`max`, `3` for `abs`/`clip`/`gate`, `4` for `ramp`, `8` for `mux`. Within each
footprint the rows are determined by the helper's arguments together with
HARDWIRED's fixed constants (`+1`/`-1` weights, `1-n` biases, `-lo`/`-hi`
clip biases, `-M` gate biases, the `1/width` and `-t/width` ramp
coefficients). Each recogniser checks exactly those conditions — activation
type, term count, coefficient values, bias consistency and the identity of the
shared source in a clip — and the footprint's *order* is part of the check, so
the recovered arguments reproduce the rows in the stored order as well. Hence
the emitted call expands to the same rows, and by induction the segmentation
is correct at row `k`.

The recognisers are mutually exclusive on multi-unit footprints: `ramp` starts
with an identity row, `clip`/`abs`/`gate` start with a ReLU row but differ in
the sign pattern and the bias of their output row, and `max` occupies two rows
while no other helper does. The single-unit helpers cannot conflict with each
other because their expansions are identical rows. The dynamic-programming
segmenter backtracks if a candidate leads to an unsegmentable tail, so the
partition exists. ∎

**Corollary.** Every network in the image of `C` can be decompiled exactly.
The decompiler is an inverse of `C` on that image.

This is the mathematical content of the HARDWIRED result: the forward compiler
is *injective up to the relabelling of equivalent programs*, because each
helper's footprint identifies it uniquely.

---

## 5. Phase 3 — a trained MLP

Training ran on a **Kaggle CPU kernel** (`nndec-phase3-mlp-cpu`, torch 2.11.0+cpu).
The MLP is small, and the phone must not train, so a remote CPU kernel is the
right tool; the GPU session was reserved for the image model of phase 4.

| model | architecture | parameters | result |
| --- | --- | --- | --- |
| `mlp_mnist` | 784 → 256 → 128 → 10 | 235,146 | 97.61% test accuracy (6.6 s training) |
| `mlp_mnist_small` | 784 → 64 → 10 | 50,890 | trained for the permutation study |
| `mlp_bool` | 4 → 32 → 16 → 2 | 722 | 100% accuracy on the parity task |

### 5.1 Behavioural decompile

Each model becomes a runnable numpy program plus a machine-readable structural
description (`results/phase3/*_recovered.py`, `structural_report`). For the
235,146-parameter MNIST MLP the recovered *program* is 1,312 bytes; the weights
travel beside it as data, which is the honest decomposition for a trained model
(see §9.3 — there is no shorter exact program here to find).

### 5.2 The ambiguity no decompiler can remove

Permuting the hidden units of the first hidden layer (and the matching columns
of the second) leaves the function unchanged and changes the code:

| model | hidden units | function identical? | weights changed? | canonical form identical? | distinct programs for one function |
| --- | --- | --- | --- | --- | --- |
| `mlp_mnist` | 256 | yes, to rounding | yes | **yes** | ≥ 256! |
| `mlp_mnist_small` | 64 | yes, to rounding | yes | **yes** | ≥ 64! |
| `mlp_bool` | 32 | yes, to rounding | yes | **yes** | ≥ 32! = 2.63e35 |

The function is identical *mathematically* but not bitwise, because the order
of the accumulation over hidden units changes and therefore the rounding
changes (max difference 4.4e-16). The raw fingerprints differ; the
**canonical** fingerprints are identical, which is the useful statement: the
canonical form is a function invariant, so a decompiler can be exact about
*which function* it recovered even when it cannot be exact about *which
program* wrote it.

### 5.3 What the circuit recogniser finds in trained weights: nothing

The phase-2 recogniser was run on the trained networks expressed in the sparse
wire format:

| model | sparse units | recovered calls | motif calls | motif fraction |
| --- | --- | --- | --- | --- |
| `mlp_mnist` | 394 | 394 | **0** | 0.0 |
| `mlp_mnist_small` | 74 | 74 | **0** | 0.0 |
| `mlp_bool` | 50 | 50 | **0** | 0.0 |

Everything comes back as generic `relu` or `lin` rows. The null control makes
this interpretable: 20 random-weight networks of the same shapes also give
**0.0** motif fraction (`mean` and `max` both 0.0). So the recogniser is not
missing structure that is there — there is no structure of that kind in a
trained network, and it is equally absent from random weights. The contrast
with phase 2, where the same recogniser recovers **100%** of the helpers in a
circuit-compiled network, is what makes the measurement meaningful: the
recogniser is sensitive to designed structure and blind to weight statistics.

This is the negative result that separates a decompiler from a pattern
generator.

### 5.4 Exact recovery is still possible when the domain is finite

The parity MLP is defined on a domain of 16 points, so its function has an
exact finite description. The recovered truth table:

| quantity | value |
| --- | --- |
| domain size | 16 |
| table entries | 16 |
| recovered code size | 821 bytes |
| network parameters | 722 |
| mismatches on re-execution | **0** |
| numbers in the code vs numbers in the network | **45.1× fewer** |

The recovered program is a lookup table that reproduces the network's output on
every point of the domain (`results/phase3/mlp_bool_truth_table.py`). The
compression comes from the *domain being finite*, not from the network being
compressible — and that distinction is exactly what §9.3 is about.

### 5.5 Dependability belongs to the representation, not the function

The strongest control in this project (`phases/phase3b_compiled_vs_distilled.py`)
takes the *same function* through two different representations and asks the
decompiler to treat both alike. The function is 4-bit parity.

| representation | units | parameters | recovered calls | motif calls | exact? |
| --- | --- | --- | --- | --- | --- |
| HARDWIRED-compiled circuit | 13 | 31 | `constant, sub, abs, sub, abs, sub, abs` | **7** | call sequence **identical** to the source, 64/64 probes bitwise equal |
| trained MLP (distilled) | 50 | 722 | generic `relu`/`lin` rows only | **0** | function identical on all 16 inputs (max difference **0.0**) |

The two networks compute *the same function* — the distilled MLP agrees with
the compiled circuit on all 16 inputs with a maximum difference of exactly
0.0. One is decompiled to its original source calls; the other yields nothing
but generic rows. The function is not what decides; the *representation* does.
A decompiler is therefore a property of a family of networks (§0), and the
honest way to state the result of phases 3 and 4 is: **trained weights are not
the image of any program under a compiler, so there is no program there to
recover.**

---

## 6. Phase 4 — a large image model

Training ran on Kaggle. The MNIST image models were trained on a **CPU kernel**
(`nndec-phase4-cnn-cpu`, torch 2.11.0+cpu) because the GPU session was held in
Kaggle's queue for the whole project (see §6.5); the phone is not allowed to
train. The models are larger than phase 3 by an order of magnitude.

| model | architecture | parameters | result |
| --- | --- | --- | --- |
| `cnn_mnist` | conv 1→32 3×3 → conv 32→64 3×3 → fc 3136→256 → 10 | 824,458 | **98.82%** test accuracy (146 s) |
| `cnn_mnist_wide` | conv 1→64 → 128 → 256 (3×3) → fc 2304→512 → 10 | 1,554,954 | **98.91%** test accuracy (368 s) |
| `cnn_mnist_bigkernel` | conv 1→32 7×7 → conv 32→64 5×5 → fc 3136→256 → 10 | 858,506 | **98.94%** test accuracy |
| `cnn_cifar10` | conv 3→16 7×7 → conv 16→32 5×5 → fc 2048→128 → 10 | 278,762 | 60.55% test accuracy (2 CPU epochs; included for its filters) |

### 6.1 Behavioural decompile

Each CNN becomes a runnable numpy program: every convolution is written out as
im2col followed by a matrix product, and the program is the *artifact*, not an
in-process copy of the same arithmetic.

| model | parameters | recovered program | program size | max abs error vs reference | argmax agreement |
| --- | --- | --- | --- | --- | --- |
| `cnn_mnist` | 824,458 | `results/phase4/cnn_mnist_recovered.py` | 1,578 bytes | **0.0** | **1.0** |
| `cnn_mnist_bigkernel` | 858,506 | `results/phase4/cnn_mnist_bigkernel_recovered.py` | 1,578 bytes | **0.0** | **1.0** |
| `cnn_mnist_wide` | 1,554,954 | `results/phase4/cnn_mnist_wide_recovered.py` | 1,697 bytes | **0.0** | **1.0** |
| `cnn_cifar10` | 278,762 | `results/phase4/cnn_cifar10_recovered.py` | 1,578 bytes | **0.0** | **1.0** |

The recovered program is *bit-exact* against the reference implementation, and
it is short: 1.5 kB of code for 824,458 parameters, because the parameters
travel beside the program as data. That is the honest shape of a decompile of a
trained model — the weights *are* the information (§9.3).

### 6.2 Round-trip utility: the decompiled program classifies digits

Fidelity to the reference is not the same as usefulness, so the recovered
program was run on real labelled test digits (exported from the kernel as
`mnist_test_sample.npz`) and its predictions compared with the labels and with
the original model.

| model | test digits | decompiled program accuracy | original model accuracy | prediction agreement | max logit error |
| --- | --- | --- | --- | --- | --- |
| `cnn_mnist` | 512 | **99.02%** | 99.02% | **1.000** | **0.0** |
| `cnn_mnist_bigkernel` | 512 | **99.22%** | 99.22% | **1.000** | **0.0** |
| `cnn_mnist_wide` | 512 | **98.44%** | 98.44% | **1.000** | **0.0** |

The decompiled artifact is therefore a *working classifier*, not a
faithful-looking transcription: on every digit in the sample it reproduces the
original model's prediction exactly, with a maximum logit difference of 0.0.

### 6.3 Semantic description of the first layer: the Gabor hypothesis, tested and rejected

A convolutional filter is a small 2-D array, so a natural "decompile" of a
first layer is a *parametric* description: orientation, frequency, phase and
envelope — the Gabor family. This is a testable hypothesis, so it was fitted
and the residual reported rather than asserted.

| model | data | kernel | filters | mean relative RMSE of the Gabor fit | filters that are band-limited | mean spectral peak/median |
| --- | --- | --- | --- | --- | --- | --- |
| `cnn_mnist` | MNIST | 3×3 | 32 | 0.645 | 2 / 32 | 2.33 |
| `cnn_mnist_wide` | MNIST | 3×3 | 64 | 0.676 | 2 / 64 | 2.15 |
| `cnn_mnist_bigkernel` | MNIST | 7×7 | 32 | 0.888 | 0 / 32 | 3.26 |
| `cnn_cifar10` | CIFAR-10 | 7×7 | 16 | 0.911 | 0 / 16 | 3.93 |

**The hypothesis fails.** A relative RMSE of 0.64–0.91 means the Gabor
captures between 8% and 36% of the filter energy, and only 0–2 filters out of
16/32/64 have a spectrum consistent with a single band-limited pattern
(peak/median ratio > 4 and top-3 energy share > 0.5).

Three controls make the negative result trustworthy:

* **More taps does not help.** Going from 3×3 to 7×7 makes the fit *worse*
  (0.645 → 0.888), so "not enough taps to express a Gabor" is excluded.
* **Natural images do not help.** The CIFAR-10 model (60.55% test accuracy
  after the 2 CPU epochs that fit in the budget — it is included for its
  filters, not for its accuracy) has the *worst* fit of all, 0.911 with 0 of
  16 filters band-limited. So "MNIST is too flat to show texture" is also
  excluded.
* **The criterion is not tuned to fail.** A filter is called band-limited only
  if its spectral peak exceeds 4× the median *and* the top three frequency
  bins hold more than half the energy; measured peak/median ratios are 2.2–3.9,
  i.e. below the threshold in the large majority of filters.

What survives is a weaker but honest semantic description. Each filter was
projected onto interpretable templates (horizontal edge, vertical edge, two
diagonal edges, uniform) and expanded in an orthonormal 2-D DCT basis (exact
inverse, max error 5.0e-16):

| model | dominant template histogram | energy in the 3 largest DCT coefficients | description size vs raw |
| --- | --- | --- | --- |
| `cnn_mnist` | 11 vertical edge, 8 uniform, 7 horizontal edge, 6 diagonal | **78.6%** | 3 numbers vs 9 per filter |
| `cnn_mnist_wide` | 20 horizontal edge, 17 diagonal, 16 vertical edge, 11 uniform | **77.5%** | 3 vs 9 |
| `cnn_mnist_bigkernel` | 12 horizontal edge, 11 vertical edge, 6 diagonal, 3 uniform | 37.2% | 3 vs 49 |
| `cnn_cifar10` | 6 vertical edge, 5 horizontal edge, 5 diagonal | 41.5% | 3 vs 49 |

So the first layer of these CNNs *is* compressible to a stated meaning
("mostly edge detectors, and three DCT coefficients carry 78% of each
3×3 filter"), but it is **not** Gabor-like, and the report says so instead of
quietly renaming the result. Note also the honest limitation: the CIFAR model
is undertrained, and longer training on natural images is the regime where
Gabor-like filters are usually reported, so this refutes the hypothesis *at
this scale and budget*, not in general.

### 6.4 Motifs in convolutional weights: still nothing

The phase-2 recogniser was run on the first convolutional layer of each image
model, expressed in the same sparse wire format as the HARDWIRED brain:

| model | filters | recovered rows | motif calls |
| --- | --- | --- | --- |
| `cnn_mnist` | 32 | 32 | **0** (all generic `relu`) |
| `cnn_mnist_bigkernel` | 32 | 32 | **0** |
| `cnn_mnist_wide` | 64 | 64 | **0** |
| `cnn_cifar10` | 16 | 16 | **0** |

Same conclusion as phase 3, now on image models: a trained convolution is not
a circuit.

### 6.5 Compute, honestly accounted

| resource | what ran on it | evidence |
| --- | --- | --- |
| Kaggle CPU kernel | phase 3 MLPs, phase 4 CNNs, CIFAR-10 model | `results/checkpoints/phase3/`, `results/checkpoints/phase4/`, kernel logs |
| Kaggle GPU | *reserved, never granted* | `nndec-smoke` and `nndec-gpu-smoke` stayed `QUEUED` for the whole project; the GPU-session limit was reached by the account's own queued kernels |
| Termux phone | orchestration, polling, decompilation, analysis | no training was run locally |
| GitHub Actions | unused — the CPU kernels were sufficient and cheaper to reason about | — |

Status recorded 2026-12-03: both GPU smoke kernels were still `QUEUED` after
~2.5 h, so the GPU path of this project is **unproven**. The pipeline
(`tools/kaggle-pipeline.sh`) is left watching: if a session is granted it
pushes the GPU version of the phase-4 kernel and records the run id here. No
result in this report depends on it.


---

## 7. Phase 5 — can a language model do the decompiling?

The decompiler of phases 1-4 is a deterministic footprint matcher: it knows
what each helper of HARDWIRED's compiler writes, and it looks for exactly that.
Phase 5 asks what happens when the matcher is a **language model** instead.

The experiment is built so the answer cannot be flattering by construction:

* the model sees **only the weights** -- the same rows the deterministic
  decompiler sees. No unit names, no source program, no examples;
* the model's answer is **recompiled with the exact forward compiler** and
  compared row by row with the original network. The model's own opinion of
  its answer is never used;
* every individual call is checked against the rows it claims to describe, so a
  network where the model invents structure shows up as *unsupported calls*
  rather than as a vague low score;
* the same measurement runs on **trained** networks, where phases 3 and 4
  showed that no program exists to recover.

The model is called through OpenCode's own provider configuration
(`opencode/deepseek-v4.1-flash-free`), so the experiment runs from the phone
with no new credentials and no local inference. One model is used on purpose:
this is an application experiment, not a model comparison.

---

## 8. Phase 6 — the decompiled code is faster than the model

The question this phase answers is the practical one: **once the network has
become code, is the code faster?**

The compiled HARDWIRED brain is *data* plus a generic interpreter: 603 rows,
each "bias plus a weighted sum, maybe rectified" (`src/brain/runtime.js`, 25
lines). The recovered program is 175 helper calls whose semantics are far
stronger than that: a maximum is a maximum, an absolute value is an absolute
value, and the intermediate rows those helpers need never have to exist.

Three evaluators are timed on exactly the same inputs, in the language the
brain ships in (JavaScript, Node v26.12.1, phone CPU):

| evaluator | what it is | µs per forward | speed-up vs the shipped runtime | max abs error |
| --- | --- | --- | --- | --- |
| upstream runtime | the shipped DAG interpreter, 603 rows | **15.02** | 1.00× | — (reference) |
| interpreted program | the 175 calls, interpreted literally | 18.2 | **0.82×** (slower) | **0.0** (bit-exact) |
| interpreted program (native) | helper semantics fused | 18.2 | 0.83× (slower) | 3.3e-16 |
| **generated code (literal)** | **straight-line JS from the recovered program** | **0.935** | **16.1×** | **0.0** (bit-exact) |
| **generated code (native)** | straight-line JS, fused semantics | **0.889** | **16.9×** | 3.3e-16 |

Three things are worth separating here, because they are usually conflated:

1. **Interpreting the program is not the win.** An interpreter that walks the
   175 calls is *slower* than the shipped 603-row interpreter: it pays for
   dispatch on every call. Recovering the program does not, by itself, buy
   speed.
2. **Generating code is the win.** Straight-line JavaScript with the helper
   semantics written out is **16-17× faster** than the generic runtime that
   shipped the same network -- and it is **bit-exact**. The generic runtime
   pays for generality on every row; generated code does not, and V8 can
   optimise straight-line code with constants folded away.
3. **The trade is regeneration.** The shipped runtime is data-driven: change
   the weights and the network changes. Generated code is specific to one
   checkpoint. The recovered program is the thing that can be regenerated from
   either side -- it is the intermediate representation that makes fast code
   *derivable*, not just readable.

The same measurement in Python (`phases/phase6_speed.py`, phone CPU) shows the
same ordering for an interpreted program against a Python row-loop evaluator:

| evaluator | ms per step | 8-step rollout | speed-up vs the DAG |
| --- | --- | --- | --- |
| DAG (603 rows, generic loop) | 0.746 | 7.00 | 1.00× |
| literal program | 0.464 | 3.72 | **1.61×** / **1.88×** |
| native program | 0.345 | 2.77 | **2.17×** / **2.53×** |

So the effect is not a JavaScript artefact: fusing the helper semantics is
worth ~2× even when the program is only interpreted, and ~17× when it is
emitted as code.

### 8.1 The trained image model: the honest comparison

For a *trained* network the expectation reverses, because the baseline is not
a hand-written interpreter but torch's CPU convolution, which is a heavily
optimised library call. The decompiled program is im2col plus a matrix
product written by us.

Measured on the Kaggle CPU kernel `nndec-phase6-cpu-speed` (torch 2.11.0+cpu,
2 threads, the published `cnn_mnist` checkpoint):

| variant | batch 1 | vs torch | batch 64 | vs torch |
| --- | --- | --- | --- | --- |
| torch fp32 (oneDNN) | **0.540 ms** | 1.00× | **13.9 ms** | 1.00× |
| decompiled program as emitted (float64, `np.einsum`) | 3.34 ms | **6.2× slower** | 272 ms | **19.7× slower** |
| decompiled program optimised (float32, `np.matmul`) | 2.47 ms | **4.6× slower** | 88.6 ms | **6.4× slower** |

All three agree on every prediction (`prediction_agreement = 1.000`; the largest
logit difference is 1.5e-06, which is float32 rounding).

**So the answer depends on what the baseline is.** Against the *shipped
runtime* of a compiled network, generated code wins by 16-17×. Against *torch*,
the decompiled program loses by 4.6-19.7×, because torch's convolution is a
tuned library kernel (oneDNN) and the decompiled program is im2col plus a
matrix product written from scratch. The two obvious fixes -- float32 instead
of float64, and `np.matmul` instead of `np.einsum` -- recover 1.4-3.1× of that
gap, but do not close it.

The honest summary is that **decompiling does not automatically make a model
faster; it makes a faster implementation *possible***. For the compiled
network the compiler had hidden the structure inside a generic row format, and
recovering it was worth 17×. For the trained network the structure was already
explicit in the weights, and the remaining gap is a library-optimisation gap
that no amount of decompilation closes.

---

## 9. What cannot be done, and why

This is the part the user asked for: the mathematical wall.

**9.1 "The original program" of a trained network is not well defined.**
Take a one-hidden-layer ReLU network with `H` hidden units. For any
permutation `σ` of `{1..H}`, permuting the rows of `W₁` (and the biases) and
the corresponding columns of `W₂` leaves the function unchanged and produces a
different weight tensor. The set of checkpoints representing one function
therefore contains a group of size `H!`. For the 32-unit MLP in phase 3 that
is 263,130,836,933,693,530,167,218,012,160,000,000 distinct programs for one
function. Any decompiler that outputs *a* program must pick one; no decompiler
can output *the* program, because there is no unique one. What can be done is
to output a canonical representative of the equivalence class, and to report
the size of the class.

**9.2 A trained network usually contains no program to recover.** The exact
recovery in phase 2 works because the network was *compiled from* a program.
A trained network was optimised through a loss landscape; its weights are not
the image of any compact program under the compiler of §1. The phase-3 and
phase-4 measurements are the evidence: the motif recogniser fires on a
vanishing fraction of trained rows, which is the expected value for
coincidence, not structure. A decompiler that reported motifs here would be
hallucinating.

**9.3 Short code cannot replace many numbers, in general.** Suppose the
function `f` is computed by a network whose weights are generic reals, and
suppose `P` is a program computing `f`. If `P` mentions `k` independent real
constants and the network has `N` weights in an open set of weight space, then
the family of functions the network can realise has dimension `N`, while the
family the program can realise has dimension at most `k`; so `k ≥ N` whenever
the two families are to coincide on an open set. The information-theoretic
statement: a decompile of a trained network is an *encoding*, not a
*simplification*, unless the network happens to be compressible. The phase-3
truth table is the exception that proves the rule — it is short because the
*domain* is finite (16 points), not because the network was compressible.

The phase-4 numbers are the same statement in image form: 824,458 parameters
decompile to a 1,578-byte program, and the program is exact — but the 824,458
numbers still have to travel with it. The only honest compression in the
project came from a *finite domain* (16 points → a 16-entry table, 45.1×
fewer numbers than the network's 722 weights), never from trained weights
themselves.

**9.4 Program equivalence is undecidable in general.** Deciding whether an
arbitrary program computes the same function as a given network is a special
case of the semantic-equivalence problem, which is undecidable by Rice's
theorem (any non-trivial semantic property of a computable function is
undecidable). For a *bounded* DSL it is decidable but the search is
combinatorial. This is why the decompiler here does not search: it recognises
footprints, and a footprint is decidable to check.

**9.5 The practical wall.** For a network with `N` weights, a decompiler can
at best return a program containing `Θ(N)` numbers unless the network lies in
some structured family. The interesting question is therefore never "can we
decompile this network" but "which family is this network in, and what is the
smallest exact description of it". Phase 2 answers "the compiler's image" and
gets an exact answer. Phase 3 answers "no family in particular" and gets a
canonical representative. Phase 4 answers "the first layer has a *weak*
family — local-contrast detectors, not Gabor filters — and the rest has
none", with the fit residual reported so the claim can be checked.

---

## 10. Reproducing

```sh
git clone https://github.com/mahithpaulin/nn-decompiler && cd nn-decompiler
python3 tests/test_port.py                    # forward compiler port is exact
python3 tests/test_decompile_hardwired.py     # decompile the upstream brain
python3 tests/test_recovery_vs_source.py      # program recovery is exact
python3 phases/phase1_linear.py
python3 phases/phase2_complex.py
python3 phases/phase3_mlp.py                  # needs results/checkpoints/phase3
python3 phases/phase3b_compiled_vs_distilled.py   # representation vs function
python3 phases/phase4_cnn.py                  # needs results/checkpoints/phase4
python3 tests/test_report_numbers.py          # every number in this report is checked
```

`tests/test_report_numbers.py` is the guard on this document: it re-reads the
artifacts in `results/` and asserts that the figures quoted above are the
figures measured, so a re-run that changes a number cannot leave the report
quietly wrong.

The upstream HARDWIRED checkout used as the target is at
`~/work/hardwired-ref` (cloned from `Nishimura-Katsuo/hardwired`).
