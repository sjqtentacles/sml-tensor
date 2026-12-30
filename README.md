# sml-tensor

[![CI](https://github.com/sjqtentacles/sml-tensor/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-tensor/actions/workflows/ci.yml)

N-dimensional dense **tensors** of reals in pure Standard ML (Basis library
only): shapes and row-major strides, NumPy-style broadcasting, reshape /
transpose / permute, axis and whole-tensor reductions, matrix multiply, and a
general little **einsum**.

No FFI, no threads, no clock, no randomness: the same inputs always produce the
same outputs under **MLton** and **Poly/ML**. Arithmetic is pure `+ - * /`
(plus one `Math.sqrt` in `normFro`, which both compilers defer to the same
`libm`), reals are compared with an epsilon, and values are printed through a
forced-decimal `fmtReal` (always a decimal point, leading `-` never `~`), so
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

  (* introspection *)
  val shape : t -> int list   val rank : t -> int   val numel : t -> int
  val toList : t -> real list  val toArray : t -> real array
  val toRows : t -> real list list   val sub : t -> int list -> real

  (* shape transforms *)
  val reshape : int list -> t -> t   val flatten : t -> t
  val transpose : t -> t   val permute : int list -> t -> t
  val broadcastTo : int list -> t -> t

  (* elementwise (binary ops broadcast) *)
  val map : (real -> real) -> t -> t
  val map2 : (real * real -> real) -> t -> t -> t
  val add : t -> t -> t   val sub' : t -> t -> t
  val mul : t -> t -> t   val divide : t -> t -> t
  val neg : t -> t   val scale : real -> t -> t   val addScalar : real -> t -> t

  (* reductions *)
  val sumAll : t -> real   val prodAll : t -> real
  val maxAll : t -> real   val minAll : t -> real
  val meanAll : t -> real  val argmaxAll : t -> int
  val sum : int -> t -> t  val mean : int -> t -> t  val maxAxis : int -> t -> t

  (* linear algebra *)
  val matmul : t -> t -> t   val dot : t -> t -> real   val normFro : t -> real

  (* einsum-lite: "ij,jk->ik", "ij->ji", "ii->", "i,i->", ... *)
  val einsum : string -> t list -> t

  (* comparison & formatting *)
  val approxEq : real -> t -> t -> bool
  val fmtReal : int -> real -> string
  val toString : int -> t -> string
end
```

Broadcasting follows NumPy: operand shapes are right-aligned and, per axis, the
sizes must be equal or one of them must be 1 (which is stretched). `matmul`
accepts `2-D*2-D`, `1-D*2-D`, `2-D*1-D` and `1-D*1-D` (the last yields a
scalar). `einsum` sums repeated indices that do not appear in the output, so it
expresses transpose, trace, dot, outer product, matmul, and axis sums uniformly.
Indices must be ASCII letters or digits, and none may be repeated in the output. Maxima and
minima skip NaN elements.

## Example

```sml
val a = Tensor.fromRows [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
val b = Tensor.fromRows [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
val ab = Tensor.matmul a b                       (* [[22,28],[49,64]] *)
val s0 = Tensor.sum 0 a                           (* [5,7,9] *)
val rowsq = Tensor.einsum "ij,ij->i" [a, a]       (* [14,77] *)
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
  demo.sml      matmul / reductions / broadcasting / einsum walkthrough
test/
  harness.sml   shared assertion harness
  test.sml      NumPy-derived golden vectors (120 checks)
  entry.sml / main.sml
tools/polybuild  Poly/ML build wrapper
```

## Tests

120 deterministic checks: NumPy-derived golden values for matmul (square and
non-square, matrix/vector), transpose and 3-D permute, broadcasting (row and
column stretch), whole-tensor and per-axis reductions, `dot`/`normFro`, and
`einsum` (matmul, transpose, trace, dot, outer, row-sum), plus shape-error
cases and byte-stable `fmtReal` rendering. `make all-tests` verifies identical
output under both compilers.

## License

MIT. See [LICENSE](LICENSE).
