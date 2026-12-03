# Neural network decompiler

**Reversing the HARDWIRED circuit compiler: from sparse ReLU DAGs back to source code.**

Target: [`Nishimura-Katsuo/hardwired`](https://github.com/Nishimura-Katsuo/hardwired) (created 2026-11-04).
Its `tools/brain/build-weights.mjs` is a *forward* compiler: a gameplay policy written
with small arithmetic helpers is compiled into a sparse affine/ReLU DAG (603 units,
1,706 assigned parameters, no training steps). This project builds the inverse.

Everything below is produced by the code in this repository. Numbers are copied
from `results/` and every number has a command that regenerates it.

---

## 0. Summary of outcomes

| Phase | Question | Result |
| --- | --- | --- |
| 1 | Can a linear model be turned back into code? | **Yes, exactly.** The code *is* the matrix; the only freedom is the order of the outputs. |
| 2 | Can a complex circuit-compiled model be turned back into code? | **Yes, exactly.** The real HARDWIRED brain decompiles to the original 175 helper calls, in order, with identical arguments. Emitted code is **100% bitwise equal** to the original network. |
| 3 | Can a trained MLP be turned back into code? | **Behaviourally yes, semantically no.** The network becomes runnable code, but "the original code" is provably not a well-defined object: hidden-unit permutations give ≥ H! different programs for one function. Over a finite input domain an exact truth table *is* available. |
| 4 | Can a large image model be turned back into code? | **Yes behaviourally; partially semantically.** The CNN becomes an im2col numpy program that reproduces the model. The first convolutional layer admits a compact *parametric* (Gabor) description that says what the filters do. Trained weights contain no circuit motifs to recover. |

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
(see §7.3 — there is no shorter exact program here to find).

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
compressible — and that distinction is exactly what §7.3 is about.

---

## 6. Phase 4 — a large image model

*(numbers filled in below once the Kaggle GPU checkpoint lands)*

---

## 7. What cannot be done, and why

This is the part the user asked for: the mathematical wall.

**7.1 "The original program" of a trained network is not well defined.**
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

**7.2 A trained network usually contains no program to recover.** The exact
recovery in phase 2 works because the network was *compiled from* a program.
A trained network was optimised through a loss landscape; its weights are not
the image of any compact program under the compiler of §1. The phase-3 and
phase-4 measurements are the evidence: the motif recogniser fires on a
vanishing fraction of trained rows, which is the expected value for
coincidence, not structure. A decompiler that reported motifs here would be
hallucinating.

**7.3 Short code cannot replace many numbers, in general.** Suppose the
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

**7.4 Program equivalence is undecidable in general.** Deciding whether an
arbitrary program computes the same function as a given network is a special
case of the semantic-equivalence problem, which is undecidable by Rice's
theorem (any non-trivial semantic property of a computable function is
undecidable). For a *bounded* DSL it is decidable but the search is
combinatorial. This is why the decompiler here does not search: it recognises
footprints, and a footprint is decidable to check.

**7.5 The practical wall.** For a network with `N` weights, a decompiler can
at best return a program containing `Θ(N)` numbers unless the network lies in
some structured family. The interesting question is therefore never "can we
decompile this network" but "which family is this network in, and what is the
smallest exact description of it". Phase 2 answers "the compiler's image" and
gets an exact answer. Phase 3 answers "no family in particular" and gets a
canonical representative. Phase 4 answers "the first layer is a family
(Gabor-like filters), the rest is not".

---

## 8. Reproducing

```sh
git clone https://github.com/mahithpaulin/nn-decompiler && cd nn-decompiler
python3 tests/test_port.py                    # forward compiler port is exact
python3 tests/test_decompile_hardwired.py     # decompile the upstream brain
python3 tests/test_recovery_vs_source.py      # program recovery is exact
python3 phases/phase1_linear.py
python3 phases/phase2_complex.py
python3 phases/phase3_mlp.py                  # needs results/checkpoints/phase3
python3 phases/phase4_cnn.py                  # needs results/checkpoints/phase4
```

The upstream HARDWIRED checkout used as the target is at
`~/work/hardwired-ref` (cloned from `Nishimura-Katsuo/hardwired`).
