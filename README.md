# sml-tensor

[![CI](https://github.com/sjqtentacles/sml-tensor/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-tensor/actions/workflows/ci.yml)

N-dimensional dense **tensors** of reals in pure Standard ML (Basis library
only): shapes and row-major strides, NumPy-style broadcasting, reshape /
transpose / permute, slicing and indexing, concat / stack / split / tile /
pad, axis and whole-tensor reductions, masks and stable softmax, batched
matrix multiply, tensordot / outer / kron, and a general little **einsum**.

No FFI, no threads, no clock, no randomness: the same inputs always produce the
same outputs under **MLton** and **Poly/ML**. Arithmetic is pure `+ - * /`
(the few functions that call `Math`, namely `normFro`, `std`, `norm`, `pow`,
`sigmoid`, `softmax` and `logSumExp`, defer to the same `libm` on both
compilers), reals are compared with an epsilon, and values are printed through a
fixed-point `fmtReal` (a decimal point whenever `d >= 1`, leading `-` never `~`), so
assets are byte-identical across the two compilers.

A `Tensor.t` is an immutable, contiguous, row-major `real vector` plus its
integer shape. A rank-0 tensor (shape `[]`) is a scalar.

## API

```sml
signature TENSOR =
sig
  type t
  exception Shape of string

  (* construction *)
  val fromList  : int list -> real list -> t
  val fromArray : int list -> real array -> t
  val scalar    : real -> t
  val fill      : int list -> real -> t
  val zeros     : int list -> t
  val ones      : int list -> t
  val fromRows  : real list list -> t
  val tabulate  : int list -> (int list -> real) -> t
  val arange    : int -> t                    (* 0.0 .. n-1 *)
  val linspace  : real * real * int -> t      (* both endpoints included *)
  val eye       : int -> t

  (* introspection *)
  val shape : t -> int list   val rank : t -> int   val numel : t -> int
  val toList : t -> real list  val toArray : t -> real array
  val toRows : t -> real list list   val sub : t -> int list -> real
  val strides : t -> int list

  (* shape transforms; reshape infers one ~1 dimension *)
  val reshape : int list -> t -> t   val flatten : t -> t
  val transpose : t -> t   val permute : int list -> t -> t
  val broadcastTo : int list -> t -> t
  val swapAxes : int -> int -> t -> t   val moveAxis : int -> int -> t -> t
  val squeeze : t -> t   val squeezeAxis : int -> t -> t
  val expandDims : int -> t -> t

  (* indexing and slicing *)
  val slice : (int * int * int) list -> t -> t   (* (start, stop, step) per leading axis *)
  val index : int -> int -> t -> t               (* axis, position; drops the axis *)
  val take  : int -> int list -> t -> t          (* axis, positions *)
  val flip  : int -> t -> t
  val roll  : int -> int -> t -> t               (* axis, shift *)

  (* joining and repeating *)
  val concat : int -> t list -> t   val stack : int -> t list -> t
  val split  : int -> int -> t -> t list         (* axis, number of equal parts *)
  val tile   : int list -> t -> t   val repeat : int -> int -> t -> t
  val pad    : (int * int) list -> real -> t -> t  (* (before, after) per leading axis *)

  (* elementwise (binary ops broadcast) *)
  val map : (real -> real) -> t -> t
  val mapi : (int list * real -> real) -> t -> t
  val map2 : (real * real -> real) -> t -> t -> t
  val add : t -> t -> t   val sub' : t -> t -> t
  val mul : t -> t -> t   val divide : t -> t -> t
  val neg : t -> t   val scale : real -> t -> t   val addScalar : real -> t -> t
  val maximum : t -> t -> t   val minimum : t -> t -> t
  val clip : real * real -> t -> t
  val lt : t -> t -> t   val le : t -> t -> t   val gt : t -> t -> t
  val ge : t -> t -> t   val eq : t -> t -> t    (* 1.0 / 0.0 masks *)
  val where' : t -> t -> t -> t                  (* mask, if non-zero, otherwise *)
  val any : t -> bool   val all : t -> bool
  val pow : real -> t -> t   val relu : t -> t   val sigmoid : t -> t

  (* reductions over all elements *)
  val sumAll : t -> real   val prodAll : t -> real
  val maxAll : t -> real   val minAll : t -> real
  val meanAll : t -> real
  val argmaxAll : t -> int   val argminAll : t -> int

  (* reductions along one axis (the axis is removed) *)
  val sum : int -> t -> t  val mean : int -> t -> t  val prod : int -> t -> t
  val maxAxis : int -> t -> t   val minAxis : int -> t -> t
  val variance : int -> t -> t  val std : int -> t -> t   (* population *)
  val argmaxAxis : int -> t -> int list   val argminAxis : int -> t -> int list
  val norm : real -> int -> t -> t               (* p >= 1, or Real.posInf *)
  val sumAxes : int list -> t -> t
  val reduceAxis : (real list -> real) -> int -> t -> t
  val logSumExp : int -> t -> t

  (* along one axis, shape preserved *)
  val cumsum : int -> t -> t   val cumprod : int -> t -> t
  val softmax : int -> t -> t

  (* matrix structure *)
  val diag : t -> t   val diagonal : t -> t   val trace : t -> real
  val tril : int -> t -> t   val triu : int -> t -> t

  (* linear algebra; matmul broadcasts leading axes for rank >= 3 *)
  val matmul : t -> t -> t   val dot : t -> t -> real   val normFro : t -> real
  val tensordot : int -> t -> t -> t
  val outer : t -> t -> t   val kron : t -> t -> t

  (* einsum-lite: "ij,jk->ik", "ij->ji", "ii->", "i,i->", ... *)
  val einsum : string -> t list -> t

  (* traversal *)
  val foldl : (real * 'a -> 'a) -> 'a -> t -> 'a
  val app : (real -> unit) -> t -> unit

  (* comparison & formatting *)
  val approxEq : real -> t -> t -> bool          (* absolute tolerance *)
  val relEq : real -> t -> t -> bool             (* relative tolerance *)
  val equal : t -> t -> bool                     (* Real.== elementwise *)
  val fmtReal : int -> real -> string
  val toString : int -> t -> string              (* header + one flat line *)
  val pretty : int -> t -> string                (* header + nested rows *)
end
```

Broadcasting follows NumPy: operand shapes are right-aligned and, per axis, the
sizes must be equal or one of them must be 1 (which is stretched). `matmul`
accepts `2-D*2-D`, `1-D*2-D`, `2-D*1-D` and `1-D*1-D` (the last yields a
scalar). `einsum` sums repeated indices that do not appear in the output, so it
expresses transpose, trace, dot, outer product, matmul, and axis sums uniformly.
Indices must be ASCII letters or digits, and none may be repeated in the output. Maxima and
minima skip NaN elements.

Every `axis` argument may be negative and then counts from the end (`~1` is
the last axis). `slice` takes one `(start, stop, step)` range per leading axis
with Python's rules: negative bounds count from the end and out-of-range
bounds are clamped; because `~1` means "the last position", a backwards range
that should reach position 0 needs a stop of `~(d+1)` or lower on an axis of
size `d`. `reshape` infers a single `~1` dimension. Reductions remove their
axis; compose with `expandDims` to keep it (`expandDims axis (sum axis t)`).
`matmul` on operands of rank 3 or more multiplies the matrices in the last two
axes and broadcasts the leading ones. `where'` carries a prime because `where`
is a reserved word in Standard ML.

Edge cases: on an empty tensor `sumAll` is 0.0, `prodAll` is 1.0 and the means
are NaN, while the maximum and minimum functions raise `Shape`. `norm`
propagates NaN; `maximum`, `minimum` and the `max`/`min`/`arg` reductions skip
it. `softmax` and `logSumExp` subtract the lane maximum first and `sigmoid`
branches on the sign, so none of them overflow. `fmtReal d` prints no decimal
point for `d = 0` and spells the specials `nan`, `inf` and `-inf`.

Where the compilers or the standards disagree, the newer functions pin one
answer and it is the same under MLton and Poly/ML:

- `maximum`, `minimum` and `minAxis` follow IEEE 754-2019 `maximumNumber` /
  `minimumNumber`: NaN is skipped and `~0.0` orders below `0.0`, so
  `maximum` of the two zeros is `0.0` and `minimum` is `~0.0` in either order.
- `pow` follows IEEE 754-2019 (and NumPy) where the Basis Library says NaN:
  anything to the power `0.0` is `1.0`, `1.0` to any power is `1.0`, and
  `~1.0` to the power `+-inf` is `1.0`.
- `clip (lo, hi)` is `min (max (x, lo), hi)`, so `hi` wins when `lo > hi`.
- `softmax` on a lane containing `+inf` gives each such element `1/k` (k of
  them) and the rest `0.0`; a lane with a NaN, or of nothing but `~inf`, is
  all NaN. `logSumExp` of such lanes is `+inf`, NaN and `~inf`.
- `cumsum` and `cumprod` copy the first element of each lane, so a leading
  `~0.0` survives.
- `pretty` prints negative zero as `-0.0`, NaN as `nan` and the infinities as
  `inf` / `-inf`, with the same column widths; it raises `Shape` for a digit
  count below 0 or above 200.

Known compiler differences in the older functions, kept for compatibility:
`fmtReal` and `toString` print negative zero as `0.0` under MLton and `-0.0`
under Poly/ML, raise `Size` (not `Shape`) for a negative digit count, and
under Poly/ML also for more than 200 digits; `maxAll`, `minAll` and `maxAxis`
may return either zero when `0.0` and `~0.0` tie. `sum` of a lane of `~0.0` is
`0.0`.

## Example

```sml
val a = Tensor.fromRows [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
val b = Tensor.fromRows [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
val ab = Tensor.matmul a b                       (* [[22,28],[49,64]] *)
val s0 = Tensor.sum 0 a                           (* [5,7,9] *)
val rowsq = Tensor.einsum "ij,ij->i" [a, a]       (* [14,77] *)

val t = Tensor.reshape [2, ~1, 4] (Tensor.arange 24)       (* shape [2,3,4] *)
val blk = Tensor.index 0 1 t                               (* shape [3,4] *)
val part = Tensor.slice [(0, 2, 1), (0, 4, 2)] blk         (* rows 0..1, columns 0 and 2 *)
val wide = Tensor.concat 1 [a, Tensor.ones [2, 1]]         (* shape [2,4] *)
val probs = Tensor.softmax ~1 a                            (* each row sums to 1 *)
val big = Tensor.where' (Tensor.gt a (Tensor.scalar 3.0)) a (Tensor.scalar 0.0)
val bm = Tensor.matmul (Tensor.stack 0 [a, a]) b           (* shape [2,2,2] *)
val () = print (Tensor.pretty 2 probs ^ "\n")
```

Running [`examples/demo.sml`](examples/demo.sml) with `make example` prints:

```
A (2x3):
  [ 1.00 2.00 3.00 ]
  [ 4.00 5.00 6.00 ]
B (3x2):
  [ 1.00 2.00 ]
  [ 3.00 4.00 ]
  [ 5.00 6.00 ]

A @ B  (matmul) (2x2):
  [ 22.00 28.00 ]
  [ 49.00 64.00 ]
A^T    (transpose) (3x2):
  [ 1.00 4.00 ]
  [ 2.00 5.00 ]
  [ 3.00 6.00 ]

sum A axis 0 = [5.00, 7.00, 9.00]
sum A axis 1 = [6.00, 15.00]
mean A axis 0 = [2.50, 3.50, 4.50]
sum all A    = 21.00
max all A    = 6.00

A + [10,20,30]  (broadcast) (2x3):
  [ 11.00 22.00 33.00 ]
  [ 14.00 25.00 36.00 ]

einsum ij,ij->i (row sumsq) = [14.00, 77.00]
einsum ij,ij-> (sumsq of A) = 91.00
Frobenius norm of [3,4] = 5.0000

reshape [2,~1,4] (arange 24) has shape [2,3,4]
tensor(shape=[2,3,4])
[[[ 0,  1,  2,  3],
  [ 4,  5,  6,  7],
  [ 8,  9, 10, 11]],

 [[12, 13, 14, 15],
  [16, 17, 18, 19],
  [20, 21, 22, 23]]]

index 0 1 t  (second block) (3x4):
  [ 12.00 13.00 14.00 15.00 ]
  [ 16.00 17.00 18.00 19.00 ]
  [ 20.00 21.00 22.00 23.00 ]
slice rows 0..1, every other column (2x2):
  [ 0.00 2.00 ]
  [ 4.00 6.00 ]
take axis 0 [2,0,2] of [10,20,30] = [30.00, 10.00, 30.00]
concat 0 [A, bias row] (3x3):
  [ 1.00 2.00 3.00 ]
  [ 4.00 5.00 6.00 ]
  [ 10.00 20.00 30.00 ]
stack 1 [bias, bias] (3x2):
  [ 10.00 10.00 ]
  [ 20.00 20.00 ]
  [ 30.00 30.00 ]
flip 1 A (2x3):
  [ 3.00 2.00 1.00 ]
  [ 6.00 5.00 4.00 ]
roll 1 1 A (2x3):
  [ 3.00 1.00 2.00 ]
  [ 6.00 4.00 5.00 ]
pad [(1,0),(0,1)] 0 A (3x4):
  [ 0.00 0.00 0.00 0.00 ]
  [ 1.00 2.00 3.00 0.00 ]
  [ 4.00 5.00 6.00 0.00 ]
tril 0 (A @ A^T + eye 2) (2x2):
  [ 15.00 0.00 ]
  [ 32.00 78.00 ]

prod A axis ~1 = [6.00, 120.00]
variance A axis 0 = [2.25, 2.25, 2.25]
cumsum A axis 1 (2x3):
  [ 1.00 3.00 6.00 ]
  [ 4.00 9.00 15.00 ]
argmaxAxis 1 of [[1,9,3],[7,7,2]] = [1,0]
norm 2 along axis 1 of [[3,4],[5,12]] = [5.00, 13.00]

gt A 3  (mask) (2x3):
  [ 0.00 0.00 0.00 ]
  [ 1.00 1.00 1.00 ]
where' (gt A 3) A 0 (2x3):
  [ 0.00 0.00 0.00 ]
  [ 4.00 5.00 6.00 ]
clip (2,5) A (2x3):
  [ 2.00 2.00 3.00 ]
  [ 4.00 5.00 5.00 ]
softmax ~1 A:
tensor(shape=[2,3])
[[0.090, 0.245, 0.665],
 [0.090, 0.245, 0.665]]
logSumExp 1 of [[1000,1000]] - 1000 = [0.69]

batched matmul [2,2,3] @ [3,2]:
tensor(shape=[2,2,2])
[[[ 22,  28],
  [ 49,  64]],

 [[ 44,  56],
  [ 98, 128]]]
outer [1,2] [3,4,5] (2x3):
  [ 3.00 4.00 5.00 ]
  [ 6.00 8.00 10.00 ]
kron (eye 2) [[1,2],[3,4]] (4x4):
  [ 1.00 2.00 0.00 0.00 ]
  [ 3.00 4.00 0.00 0.00 ]
  [ 0.00 0.00 1.00 2.00 ]
  [ 0.00 0.00 3.00 4.00 ]
tensordot 2 A A (sum of squares) = 91.00
a long axis is abbreviated: tensor(shape=[11])
[0.0, 0.1, 0.2, ..., 0.8, 0.9, 1.0]

maximum [0,-0] [-0,0]: tensor(shape=[2])
[0.0, 0.0]
minimum [0,-0] [-0,0]: tensor(shape=[2])
[-0.0, -0.0]
pow inf [1,-1,0.5,2]: tensor(shape=[4])
[1.0, 1.0, 0.0, inf]
softmax [inf,0,inf]: tensor(shape=[3])
[0.50, 0.00, 0.50]
clip (5,2) [1,3,7]: tensor(shape=[3])
[2, 2, 2]
```

## Build & test

Requires [MLton](http://mlton.org/) and/or [Poly/ML](https://polyml.org/).

```sh
make test        # build + run the suite under MLton
make test-poly   # run the suite under Poly/ML
make all-tests   # both
make example     # build + run the demo
make clean
```

## Installing with smlpkg

```sh
smlpkg add github.com/sjqtentacles/sml-tensor
smlpkg sync
```

Reference `lib/github.com/sjqtentacles/sml-tensor/sml-tensor.mlb` from your own
`.mlb` (MLton / MLKit), or feed `test/sources.mlb` to `tools/polybuild` for
Poly/ML.

## Layout

```
sml.pkg                                       smlpkg manifest (dep-free)
Makefile                                      MLton + Poly/ML targets
.github/workflows/ci.yml                      CI: MLton + Poly/ML 5.9.1 (from source)
lib/github.com/sjqtentacles/sml-tensor/
  tensor.sig    TENSOR signature
  tensor.sml    Tensor implementation
  sources.mlb   flat source list (Basis + sig + sml)
  sml-tensor.mlb  public basis
examples/
  demo.sml      matmul / reductions / broadcasting / einsum / slicing / softmax walkthrough
test/
  harness.sml   shared assertion harness
  test.sml      golden vectors, sub-based oracles and laws (987 checks)
  entry.sml / main.sml
tools/polybuild  Poly/ML build wrapper
```

## Tests

987 deterministic checks: NumPy-derived golden values for matmul (square and
non-square, matrix/vector), transpose and 3-D permute, broadcasting (row and
column stretch), whole-tensor and per-axis reductions, `dot`/`normFro`, and
`einsum` (matmul, transpose, trace, dot, outer, row-sum), plus shape-error
cases and byte-stable `fmtReal` rendering. The slicing, joining, reduction,
mask and product functions are checked against hand-computed goldens, against
an oracle that rebuilds the expected tensor element by element through `sub`,
and against the equivalent `einsum` spec; laws such as "permute then its
inverse", "concat of split", "flip twice" and "softmax lanes sum to 1" run
over tensors filled by an integer recurrence, so most comparisons are exact.
Every documented failure is asserted to raise `Shape` specifically.
`make all-tests` verifies identical output under both compilers.

## License

MIT. See [LICENSE](LICENSE).
