(* Tests for sml-tensor.

   Reference values are NumPy-derived (matmul/transpose/reductions/broadcasting/
   einsum) or hand-computed. Reals are compared with an absolute epsilon and
   the forced-decimal `fmtReal` rendering is checked for byte-stable output. *)

structure Tests =
struct
  open Harness
  structure T = Tensor

  val eps = 1e~9
  fun approx (a, b) = Real.abs (a - b) <= eps

  fun checkReal name (expected, actual) =
    if approx (expected, actual) then check name true
    else (print ("    expected " ^ T.fmtReal 6 expected ^ " got "
                 ^ T.fmtReal 6 actual ^ "\n");
          check name false)

  (* shape equality *)
  fun checkShape name (expected, t) =
    checkIntList name (expected, T.shape t)

  (* flattened element equality within epsilon *)
  fun checkData name (expected, t) =
    let
      val got = T.toList t
      val ok = length expected = length got
               andalso ListPair.all approx (expected, got)
      fun show xs = "[" ^ String.concatWith "," (List.map (T.fmtReal 4) xs) ^ "]"
    in
      if ok then check name true
      else (print ("    expected " ^ show expected ^ " got " ^ show got ^ "\n");
            check name false)
    end

  (* both shape and data *)
  fun checkTensor name (eshape, edata, t) =
    (checkShape (name ^ " [shape]") (eshape, t);
     checkData (name ^ " [data]") (edata, t))

  (* raises Shape specifically, not Size, Overflow or Subscript *)
  fun checkShapeError name f =
    check name ((ignore (f ()); false) handle T.Shape _ => true | _ => false)

  fun runAll () =
    let
      (* ---------- construction & introspection ---------- *)
      val () = section "construction"
      val a23 = T.fromList [2,3] [1.0,2.0,3.0,4.0,5.0,6.0]
      val () = checkShape "fromList shape" ([2,3], a23)
      val () = checkInt  "rank" (2, T.rank a23)
      val () = checkInt  "numel" (6, T.numel a23)
      val () = checkData "toList" ([1.0,2.0,3.0,4.0,5.0,6.0], a23)
      val () = checkReal "sub [1,2]=6" (6.0, T.sub a23 [1,2])
      val () = checkReal "sub [0,0]=1" (1.0, T.sub a23 [0,0])
      val () = checkReal "scalar value" (3.5, T.sub (T.scalar 3.5) [])
      val () = checkInt  "scalar numel" (1, T.numel (T.scalar 3.5))
      val () = checkData "zeros" ([0.0,0.0,0.0,0.0], T.zeros [2,2])
      val () = checkData "ones"  ([1.0,1.0,1.0], T.ones [3])
      val () = checkData "fill"  ([7.0,7.0], T.fill [2] 7.0)
      val () = checkTensor "fromRows"
                 ([2,2], [1.0,2.0,3.0,4.0], T.fromRows [[1.0,2.0],[3.0,4.0]])
      val () = checkRaises "fromRows ragged raises"
                 (fn () => T.fromRows [[1.0,2.0],[3.0]])
      val () = checkRaises "fromList wrong size raises"
                 (fn () => T.fromList [2,2] [1.0,2.0,3.0])

      (* ---------- invalid shapes ---------- *)
      val () = section "invalid shapes"
      val () = checkShapeError "fromList negative dims"
                 (fn () => T.fromList [~2,~3] [1.0,2.0,3.0,4.0,5.0,6.0])
      val () = checkShapeError "fromArray negative dims"
                 (fn () => T.fromArray [~1,~2] (Array.fromList [1.0,2.0]))
      val () = checkShapeError "fill negative dim" (fn () => T.fill [~1] 0.0)
      val () = checkShapeError "zeros negative with zero dim" (fn () => T.zeros [0,~1])
      val () = checkShapeError "reshape negative dims"
                 (fn () => T.reshape [~2,~3] a23)
      val () = checkShapeError "broadcastTo negative dims"
                 (fn () => T.broadcastTo [~2,~2] (T.scalar 1.0))
      val () = checkShapeError "zeros 2^32 elements" (fn () => T.zeros [65536,65536])
      val () = checkShapeError "zeros 2^31 elements" (fn () => T.zeros [65536,32768])
      val () = checkShapeError "zeros oversized with trailing 0"
                 (fn () => T.zeros [65536,65536,0])
      val () = checkShapeError "zeros oversized with leading 0"
                 (fn () => T.zeros [0,65536,65536])
      val () = checkShapeError "matmul result too large"
                 (fn () => T.matmul (T.zeros [65536,0]) (T.zeros [0,65536]))
      val () = checkTensor "empty tensor still allowed" ([2,0,3], [], T.zeros [2,0,3])
      val () = checkShape "largest dim with a 0" ([2147483647,0], T.zeros [2147483647,0])

      (* ---------- shape transforms ---------- *)
      val () = section "shape transforms"
      val () = checkTensor "reshape 2x3 -> 3x2"
                 ([3,2], [1.0,2.0,3.0,4.0,5.0,6.0], T.reshape [3,2] a23)
      val () = checkTensor "flatten"
                 ([6], [1.0,2.0,3.0,4.0,5.0,6.0], T.flatten a23)
      (* numpy: transpose of [[1,2,3],[4,5,6]] = [[1,4],[2,5],[3,6]] *)
      val () = checkTensor "transpose 2x3"
                 ([3,2], [1.0,4.0,2.0,5.0,3.0,6.0], T.transpose a23)
      (* permute identity *)
      val () = checkTensor "permute [1,0]"
                 ([3,2], [1.0,4.0,2.0,5.0,3.0,6.0], T.permute [1,0] a23)
      (* 3-D permute: shape [2,1,3] axes (2,0,1) -> [3,2,1] *)
      val a213 = T.fromList [2,1,3] [1.0,2.0,3.0,4.0,5.0,6.0]
      val () = checkTensor "permute 3-D [2,0,1]"
                 ([3,2,1], [1.0,4.0,2.0,5.0,3.0,6.0], T.permute [2,0,1] a213)
      val () = checkRaises "permute bad perm raises"
                 (fn () => T.permute [0,0] a23)

      (* ---------- broadcasting ---------- *)
      val () = section "broadcasting"
      (* [[1,2,3],[4,5,6]] + [10,20,30] = [[11,22,33],[14,25,36]] *)
      val row = T.fromList [3] [10.0,20.0,30.0]
      val () = checkTensor "matrix + row vector"
                 ([2,3], [11.0,22.0,33.0,14.0,25.0,36.0], T.add a23 row)
      (* column vector broadcast: [[1],[2]] + [[10,20]] -> [[11,21],[12,22]] *)
      val col = T.fromList [2,1] [1.0,2.0]
      val r2  = T.fromList [1,2] [10.0,20.0]
      val () = checkTensor "col + row outer broadcast"
                 ([2,2], [11.0,21.0,12.0,22.0], T.add col r2)
      val () = checkTensor "broadcastTo [2,3]"
                 ([2,3], [10.0,20.0,30.0,10.0,20.0,30.0], T.broadcastTo [2,3] row)
      val () = checkRaises "incompatible broadcast raises"
                 (fn () => T.add a23 (T.fromList [2] [1.0,2.0]))

      (* ---------- elementwise ---------- *)
      val () = section "elementwise"
      val () = checkData "scale 0.5" ([0.5,1.0,1.5,2.0,2.5,3.0], T.scale 0.5 a23)
      val () = checkData "neg" ([~1.0,~2.0,~3.0,~4.0,~5.0,~6.0], T.neg a23)
      val () = checkData "addScalar 10" ([11.0,12.0,13.0,14.0,15.0,16.0], T.addScalar 10.0 a23)
      val () = checkData "map square" ([1.0,4.0,9.0,16.0,25.0,36.0], T.map (fn x => x*x) a23)
      val () = checkData "sub'" ([0.0,0.0,0.0,0.0,0.0,0.0], T.sub' a23 a23)
      val () = checkData "mul elementwise" ([1.0,4.0,9.0,16.0,25.0,36.0], T.mul a23 a23)
      val () = checkData "divide elementwise" ([1.0,1.0,1.0,1.0,1.0,1.0], T.divide a23 a23)

      (* ---------- reductions over all ---------- *)
      val () = section "reductions (all)"
      val () = checkReal "sumAll" (21.0, T.sumAll a23)
      val () = checkReal "prodAll" (720.0, T.prodAll a23)
      val () = checkReal "maxAll" (6.0, T.maxAll a23)
      val () = checkReal "minAll" (1.0, T.minAll a23)
      val () = checkReal "meanAll" (3.5, T.meanAll a23)
      val () = checkInt  "argmaxAll" (5, T.argmaxAll a23)

      (* ---------- NaN is skipped by every max/min ---------- *)
      val () = section "NaN in max/min"
      val nan = 0.0 / 0.0
      val n1 = T.fromList [2] [nan, 1.0]
      val () = checkInt  "argmaxAll skips leading NaN" (1, T.argmaxAll n1)
      val () = checkReal "maxAll skips NaN" (1.0, T.maxAll n1)
      val () = checkReal "minAll skips NaN" (1.0, T.minAll n1)
      val () = checkReal "maxAxis skips NaN" (1.0, T.sub (T.maxAxis 0 n1) [])
      val n2 = T.fromList [6] [nan, 1.0, nan, 3.0, nan, 3.0]
      val () = checkInt  "argmaxAll first maximum among NaNs" (3, T.argmaxAll n2)
      val () = checkInt  "argmaxAll trailing NaN" (0, T.argmaxAll (T.fromList [2] [1.0, nan]))
      val () = checkInt  "argmaxAll all NaN" (0, T.argmaxAll (T.fromList [2] [nan, nan]))
      val () = checkBool "maxAll all NaN" (true, Real.isNan (T.maxAll (T.fromList [2] [nan, nan])))

      (* ---------- reductions along an axis ---------- *)
      val () = section "reductions (axis)"
      (* numpy sum axis 0 of [[1,2,3],[4,5,6]] = [5,7,9] *)
      val () = checkTensor "sum axis 0" ([3], [5.0,7.0,9.0], T.sum 0 a23)
      (* sum axis 1 = [6,15] *)
      val () = checkTensor "sum axis 1" ([2], [6.0,15.0], T.sum 1 a23)
      (* mean axis 0 = [2.5,3.5,4.5] *)
      val () = checkTensor "mean axis 0" ([3], [2.5,3.5,4.5], T.mean 0 a23)
      (* max axis 1 = [3,6] *)
      val () = checkTensor "maxAxis 1" ([2], [3.0,6.0], T.maxAxis 1 a23)
      val () = checkRaises "axis out of range raises"
                 (fn () => T.sum 5 a23)

      (* ---------- linear algebra ---------- *)
      val () = section "linear algebra"
      val m1 = T.fromRows [[1.0,2.0],[3.0,4.0]]
      val m2 = T.fromRows [[5.0,6.0],[7.0,8.0]]
      (* numpy matmul: [[19,22],[43,50]] *)
      val () = checkTensor "matmul 2x2"
                 ([2,2], [19.0,22.0,43.0,50.0], T.matmul m1 m2)
      (* non-square: [2,3] * [3,2] -> [2,2] *)
      val b32 = T.fromList [3,2] [1.0,2.0,3.0,4.0,5.0,6.0]
      (* numpy: [[1,2,3],[4,5,6]] @ [[1,2],[3,4],[5,6]] = [[22,28],[49,64]] *)
      val () = checkTensor "matmul 2x3 * 3x2"
                 ([2,2], [22.0,28.0,49.0,64.0], T.matmul a23 b32)
      (* matrix * vector: [[1,2],[3,4]] @ [1,1] = [3,7] *)
      val () = checkTensor "matrix * vector"
                 ([2], [3.0,7.0], T.matmul m1 (T.fromList [2] [1.0,1.0]))
      (* vector * matrix: [1,1] @ [[1,2],[3,4]] = [4,6] *)
      val () = checkTensor "vector * matrix"
                 ([2], [4.0,6.0], T.matmul (T.fromList [2] [1.0,1.0]) m1)
      val () = checkReal "dot" (32.0, T.dot (T.fromList [3] [1.0,2.0,3.0])
                                            (T.fromList [3] [4.0,5.0,6.0]))
      (* Frobenius norm of [[3,4]] = 5 *)
      val () = checkReal "normFro" (5.0, T.normFro (T.fromList [2] [3.0,4.0]))
      val () = checkRaises "matmul inner mismatch raises"
                 (fn () => T.matmul m1 (T.fromList [3,2] [1.0,2.0,3.0,4.0,5.0,6.0]))

      (* ---------- einsum-lite ---------- *)
      val () = section "einsum"
      val () = checkTensor "einsum matmul ij,jk->ik"
                 ([2,2], [19.0,22.0,43.0,50.0], T.einsum "ij,jk->ik" [m1, m2])
      val () = checkTensor "einsum transpose ij->ji"
                 ([3,2], [1.0,4.0,2.0,5.0,3.0,6.0], T.einsum "ij->ji" [a23])
      (* trace of [[1,2],[3,4]] = 5 *)
      val () = checkTensor "einsum trace ii->"
                 ([], [5.0], T.einsum "ii->" [m1])
      (* sum all *)
      val () = checkTensor "einsum sum ij->"
                 ([], [21.0], T.einsum "ij->" [a23])
      (* dot *)
      val () = checkTensor "einsum dot i,i->"
                 ([], [32.0], T.einsum "i,i->" [T.fromList [3] [1.0,2.0,3.0],
                                                T.fromList [3] [4.0,5.0,6.0]])
      (* outer product i,j->ij of [1,2] and [3,4,5] = [[3,4,5],[6,8,10]] *)
      val () = checkTensor "einsum outer i,j->ij"
                 ([2,3], [3.0,4.0,5.0,6.0,8.0,10.0],
                  T.einsum "i,j->ij" [T.fromList [2] [1.0,2.0],
                                      T.fromList [3] [3.0,4.0,5.0]])
      (* batched-ish: row sum ij->i = [6,15] *)
      val () = checkTensor "einsum row sum ij->i"
                 ([2], [6.0,15.0], T.einsum "ij->i" [a23])
      val () = checkRaises "einsum bad spec raises"
                 (fn () => T.einsum "ij,jk" [m1, m2])

      val v3 = T.fromList [3] [1.0,2.0,3.0]
      val () = checkShapeError "einsum repeated output index"
                 (fn () => T.einsum "i->ii" [v3])
      val () = checkShapeError "einsum repeated output index, two inputs"
                 (fn () => T.einsum "ij,jk->iki" [m1, m2])
      val () = checkTensor "einsum digit index" ([], [14.0], T.einsum "1,1->" [v3, v3])
      val () = checkTensor "einsum digit matmul"
                 ([2,2], [19.0,22.0,43.0,50.0], T.einsum "12,23->13" [m1, m2])
      (* NumPy's ellipsis is not supported; it must not be read as an index *)
      val () = checkShapeError "einsum '.' index"
                 (fn () => T.einsum "...->" [T.zeros [2,2,2]])
      val () = checkShapeError "einsum '-' index" (fn () => T.einsum "-->" [v3])
      val () = checkTensor "einsum upper-case index" ([3], [1.0,2.0,3.0], T.einsum "I->I" [v3])

      (* ---------- fmtReal formatting (byte-stable) ---------- *)
      val () = section "fmtReal"
      val () = checkString "fmtReal positive" ("3.140000", T.fmtReal 6 3.14)
      val () = checkString "fmtReal negative dash" ("-2.500000", T.fmtReal 6 (~2.5))
      val () = checkString "fmtReal integer" ("5.00", T.fmtReal 2 5.0)
      val () = checkString "fmtReal 3 digits" ("0.333", T.fmtReal 3 (1.0/3.0))

      (* ---------- approxEq ---------- *)
      val () = section "approxEq"
      val () = checkBool "approxEq self" (true, T.approxEq eps a23 a23)
      val () = checkBool "approxEq shape diff" (false, T.approxEq eps a23 (T.flatten a23))
      val () = checkBool "approxEq value diff"
                 (false, T.approxEq eps a23 (T.addScalar 1.0 a23))
    in () end

  (* ====================================================================
     Added checks. Goldens are hand-computed; the oracle checks rebuild the
     expected tensor element by element through `T.sub` with index
     arithmetic written out here, independently of the library's kernels.
     ==================================================================== *)

  (* all multi-indices of a shape, row-major *)
  fun coords [] = [[]]
    | coords (d :: ds) =
        let val rest = coords ds
        in List.concat (List.tabulate (d, fn i => List.map (fn c => i :: c) rest)) end

  fun fromFn shape f = T.fromList shape (List.map f (coords shape))

  (* exact: same shape and the same elements under Real.== *)
  fun same (a, b) =
    T.shape a = T.shape b
    andalso ListPair.allEq Real.== (T.toList a, T.toList b)
  fun checkSame name (expected, got) =
    if same (expected, got) then check name true
    else (print ("    expected " ^ T.toString 3 expected ^ "\n    got " ^ T.toString 3 got ^ "\n");
          check name false)

  fun checkClose tol name (expected, got) =
    check name (T.approxEq tol expected got)

  fun numelOf shape = List.foldl (op * ) 1 shape

  (* integer-valued, so sums and products of a few of them are exact *)
  fun gen shape seed =
    T.fromList shape
      (List.tabulate (numelOf shape, fn i => real (((i * 37 + seed * 11) mod 19) - 9)))
  fun iota shape = T.fromList shape (List.tabulate (numelOf shape, real))

  fun ints xs = "[" ^ String.concatWith "," (List.map Int.toString xs) ^ "]"

  val a23 = T.fromList [2,3] [1.0,2.0,3.0,4.0,5.0,6.0]
  val m1 = T.fromRows [[1.0,2.0],[3.0,4.0]]
  val m2 = T.fromRows [[5.0,6.0],[7.0,8.0]]
  val v3 = T.fromList [3] [1.0,2.0,3.0]
  val t234 = iota [2,3,4]
  val nan = 0.0 / 0.0
  val inf = 1.0 / 0.0

  (* ---------- fmtReal contract ---------- *)
  fun testFmt () =
    let
      val () = section "fmtReal edge cases"
      val () = checkString "fmtReal 0 digits has no point" ("5", T.fmtReal 0 5.0)
      val () = checkString "fmtReal 0 digits negative" ("-7", T.fmtReal 0 (~7.0))
      val () = checkString "fmtReal 1 digit" ("5.0", T.fmtReal 1 5.0)
      val () = checkString "fmtReal NaN" ("nan", T.fmtReal 2 nan)
      val () = checkString "fmtReal +inf" ("inf", T.fmtReal 2 inf)
      val () = checkString "fmtReal -inf" ("-inf", T.fmtReal 2 (~inf))
      val () = checkString "fmtReal rounds to -0.00" ("-0.00", T.fmtReal 2 (~0.001))
      val () = checkString "fmtReal rounds up" ("1.24", T.fmtReal 2 1.2375)
      val () = check "fmtReal negative digits raises Size, as it always did"
                 ((ignore (T.fmtReal (~1) 1.0); false) handle Size => true | _ => false)
    in () end

  (* ---------- gaps in the original checks ---------- *)
  fun testGaps () =
    let
      val () = section "array and row conversion"
      val arr = Array.fromList [1.0,2.0,3.0,4.0]
      val fa = T.fromArray [2,2] arr
      val () = checkTensor "fromArray" ([2,2], [1.0,2.0,3.0,4.0], fa)
      val () = Array.update (arr, 0, 99.0)
      val () = checkReal "fromArray copies its argument" (1.0, T.sub fa [0,0])
      val out = T.toArray fa
      val () = checkInt "toArray length" (4, Array.length out)
      val () = checkReal "toArray element" (3.0, Array.sub (out, 2))
      val () = Array.update (out, 2, 77.0)
      val () = checkReal "toArray result is a copy" (3.0, T.sub fa [1,0])
      val () = checkShapeError "fromArray wrong size"
                 (fn () => T.fromArray [3] (Array.fromList [1.0]))
      val rows = T.toRows a23
      val () = checkInt "toRows row count" (2, length rows)
      val () = check "toRows contents"
                 (List.map (List.map (T.fmtReal 0)) rows = [["1","2","3"],["4","5","6"]])
      val () = check "toRows of 0x3" (null (T.toRows (T.zeros [0,3])))
      val () = checkSame "fromRows (toRows t) = t" (a23, T.fromRows (T.toRows a23))
      val () = checkString "toString rank 2"
                 ("tensor(shape=[2,3])\n[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]", T.toString 1 a23)
      val () = checkString "toString scalar" ("tensor(shape=[])\n[-2.50]", T.toString 2 (T.scalar (~2.5)))
      val () = checkString "toString empty" ("tensor(shape=[0])\n[]", T.toString 2 (T.zeros [0]))

      val () = section "documented failures raise Shape"
      val () = checkShapeError "fromRows ragged" (fn () => T.fromRows [[1.0,2.0],[3.0]])
      val () = checkShapeError "fromList wrong size" (fn () => T.fromList [2,2] [1.0,2.0,3.0])
      val () = checkShapeError "sub wrong rank" (fn () => T.sub a23 [1])
      val () = checkShapeError "sub index too large" (fn () => T.sub a23 [2,0])
      val () = checkShapeError "sub negative index" (fn () => T.sub a23 [0,~1])
      val () = checkShapeError "reshape size mismatch" (fn () => T.reshape [4,2] a23)
      val () = checkShapeError "permute wrong length" (fn () => T.permute [0] a23)
      val () = checkShapeError "permute repeated axis" (fn () => T.permute [0,0] a23)
      val () = checkShapeError "permute axis out of range" (fn () => T.permute [0,2] a23)
      val () = checkShapeError "toRows on rank 3" (fn () => T.toRows t234)
      val () = checkShapeError "toRows on rank 1" (fn () => T.toRows v3)
      val () = checkShapeError "broadcastTo smaller rank" (fn () => T.broadcastTo [3] a23)
      val () = checkShapeError "broadcastTo incompatible" (fn () => T.broadcastTo [2,4] a23)
      val () = checkShapeError "add incompatible" (fn () => T.add a23 (T.fromList [2] [1.0,2.0]))
      val () = checkShapeError "maxAll empty" (fn () => T.maxAll (T.zeros [0]))
      val () = checkShapeError "minAll empty" (fn () => T.minAll (T.zeros [2,0]))
      val () = checkShapeError "argmaxAll empty" (fn () => T.argmaxAll (T.zeros [0]))
      val () = checkShapeError "maxAxis empty axis" (fn () => T.maxAxis 1 (T.zeros [2,0]))
      val () = checkShapeError "sum axis out of range" (fn () => T.sum 2 a23)
      val () = checkShapeError "dot on rank 2" (fn () => T.dot m1 m1)
      val () = checkShapeError "dot unequal lengths" (fn () => T.dot v3 (T.ones [2]))
      val () = checkShapeError "matmul inner mismatch" (fn () => T.matmul m1 (T.zeros [3,2]))
      val () = checkShapeError "matmul vector length mismatch" (fn () => T.matmul v3 (T.ones [2]))
      val () = checkShapeError "matmul scalar operand" (fn () => T.matmul (T.scalar 2.0) m1)
      val () = checkShapeError "einsum missing arrow" (fn () => T.einsum "ij,jk" [m1, m2])
      val () = checkShapeError "einsum operand count" (fn () => T.einsum "ij,jk->ik" [m1])
      val () = checkShapeError "einsum operand rank" (fn () => T.einsum "ijk->" [m1])
      val () = checkShapeError "einsum inconsistent size" (fn () => T.einsum "ij,jk->ik" [a23, a23])
      val () = checkShapeError "einsum output index absent" (fn () => T.einsum "ij->k" [m1])

      val () = section "untested paths of the original API"
      val () = checkData "sub' distinct operands"
                 ([9.0,18.0,27.0,6.0,15.0,24.0], T.sub' (T.fromList [3] [10.0,20.0,30.0]) a23)
      val () = checkData "divide distinct operands"
                 ([2.0,1.0,0.5], T.divide (T.fromList [3] [2.0,2.0,2.0]) (T.fromList [3] [1.0,2.0,4.0]))
      val () = checkSame "permute identity [0,1]" (a23, T.permute [0,1] a23)
      val () = checkTensor "matmul 1-D by 1-D" ([], [14.0], T.matmul v3 v3)
      val () = checkTensor "map2 scalar with scalar" ([], [5.0], T.add (T.scalar 2.0) (T.scalar 3.0))
      val () = checkTensor "map2 scalar with matrix"
                 ([2,3], [11.0,12.0,13.0,14.0,15.0,16.0], T.add (T.scalar 10.0) a23)
      val () = checkTensor "reshape scalar to [1,1]" ([1,1], [4.0], T.reshape [1,1] (T.scalar 4.0))
      val () = checkTensor "reshape [1] to scalar" ([], [4.0], T.reshape [] (T.fromList [1] [4.0]))
      val () = checkTensor "permute [] on scalar" ([], [4.0], T.permute [] (T.scalar 4.0))
      val () = checkTensor "transpose scalar" ([], [4.0], T.transpose (T.scalar 4.0))
      val () = checkTensor "einsum -> on scalar" ([], [3.0], T.einsum "->" [T.scalar 3.0])
      val () = checkTensor "einsum scalar times vector" ([3], [2.0,4.0,6.0], T.einsum ",i->i" [T.scalar 2.0, v3])
      val () = checkTensor "sum over a size-0 axis" ([3], [0.0,0.0,0.0], T.sum 0 (T.zeros [0,3]))
      val () = checkTensor "sum leaving a size-0 axis" ([0], [], T.sum 1 (T.zeros [0,3]))
      val mz = T.mean 0 (T.zeros [0,2])
      val () = checkShape "mean over a size-0 axis [shape]" ([2], mz)
      val () = check "mean over a size-0 axis is NaN" (List.all Real.isNan (T.toList mz))
      val () = check "meanAll of empty is NaN" (Real.isNan (T.meanAll (T.zeros [0])))
      val () = checkReal "sumAll of empty" (0.0, T.sumAll (T.zeros [0]))
      val () = checkReal "prodAll of empty" (1.0, T.prodAll (T.zeros [0]))
      val () = checkTensor "maxAxis leaving a size-0 axis" ([0], [], T.maxAxis 1 (T.zeros [0,3]))
      val () = checkTensor "broadcastTo a size-0 axis" ([0,3], [], T.broadcastTo [0,3] (T.ones [1,3]))
      val () = checkTensor "broadcastTo scalar to [2,0]" ([2,0], [], T.broadcastTo [2,0] (T.scalar 1.0))
      val () = checkTensor "map2 with a size-0 axis" ([0,3], [], T.add (T.zeros [0,3]) (T.ones [1,3]))
      val () = checkTensor "matmul through a size-0 inner axis"
                 ([2,3], [0.0,0.0,0.0,0.0,0.0,0.0], T.matmul (T.zeros [2,0]) (T.zeros [0,3]))
      val () = checkTensor "matmul with no rows" ([0,2], [], T.matmul (T.zeros [0,3]) (T.zeros [3,2]))
      val () = checkInt "argmaxAll first of ties" (1, T.argmaxAll (T.fromList [4] [1.0,5.0,5.0,5.0]))
      val () = checkTensor "mean axis 1" ([2], [2.0,5.0], T.mean 1 a23)
      val () = checkTensor "maxAxis 0" ([3], [4.0,5.0,6.0], T.maxAxis 0 a23)
      val () = checkTensor "einsum diagonal ii->i" ([2], [1.0,4.0], T.einsum "ii->i" [m1])
      val () = checkTensor "einsum three operands ij,jk,kl->il"
                 ([2,2], [85.0,126.0,193.0,286.0], T.einsum "ij,jk,kl->il" [m1, m2, m1])
      val () = checkTensor "einsum ignores spaces"
                 ([2,2], [19.0,22.0,43.0,50.0], T.einsum " ij , jk -> ik " [m1, m2])
    in () end

  (* ---------- indexing and slicing ---------- *)
  fun testSlicing () =
    let
      val () = section "slice"
      val v5 = iota [5]
      val () = checkTensor "slice rows and columns" ([2,2], [2.0,3.0,5.0,6.0], T.slice [(0,2,1),(1,3,1)] a23)
      val () = checkTensor "slice leading axis only" ([1,3], [4.0,5.0,6.0], T.slice [(1,2,1)] a23)
      val () = checkSame "slice [] is the identity" (a23, T.slice [] a23)
      val () = checkTensor "slice step 2" ([3], [0.0,2.0,4.0], T.slice [(0,5,2)] v5)
      val () = checkTensor "slice step 3 from 1" ([2], [1.0,4.0], T.slice [(1,5,3)] v5)
      val () = checkTensor "slice reversed whole axis" ([5], [4.0,3.0,2.0,1.0,0.0], T.slice [(~1,~6,~1)] v5)
      val () = checkTensor "slice negative step stops before stop" ([3], [3.0,2.0,1.0], T.slice [(3,0,~1)] v5)
      val () = checkTensor "slice negative step 2" ([2], [4.0,2.0], T.slice [(4,0,~2)] v5)
      val () = checkTensor "slice negative step, stop ~1 is the last position" ([0], [], T.slice [(4,~1,~1)] v5)
      val () = checkTensor "slice negative start" ([2], [3.0,4.0], T.slice [(~2,100,1)] v5)
      val () = checkTensor "slice clamps a low start" ([2], [0.0,1.0], T.slice [(~100,2,1)] v5)
      val () = checkTensor "slice negative stop" ([3], [1.0,2.0,3.0], T.slice [(1,~1,1)] v5)
      val () = checkTensor "slice empty when start >= stop" ([0], [], T.slice [(4,1,1)] v5)
      val () = checkTensor "slice empty with wrong-way negative step" ([0], [], T.slice [(1,4,~1)] v5)
      val () = checkTensor "slice start past the end" ([0], [], T.slice [(7,9,1)] v5)
      val () = checkTensor "slice clamps a high start for a negative step" ([2], [4.0,3.0], T.slice [(99,2,~1)] v5)
      val () = checkTensor "slice with a huge step" ([1], [1.0], T.slice [(1,5,1000000000)] v5)
      val () = checkTensor "slice keeps other axes of an empty result" ([0,3], [], T.slice [(1,1,1)] a23)
      val () = checkShapeError "slice zero step" (fn () => T.slice [(0,5,0)] v5)
      val () = checkShapeError "slice more ranges than axes" (fn () => T.slice [(0,1,1),(0,1,1)] v5)
      val () = checkShapeError "slice on a scalar" (fn () => T.slice [(0,1,1)] (T.scalar 1.0))
      (* oracle: [i,j,k] reads t234 [i, 2 - j, 1 + 2k] *)
      val () = checkSame "slice 3 axes against sub"
                 (fromFn [2,2,2] (fn [i,j,k] => T.sub t234 [i, 2 - j, 1 + 2 * k] | _ => 0.0),
                  T.slice [(0,2,1),(2,0,~1),(1,4,2)] t234)
      val () = checkSame "slice middle axis against sub"
                 (fromFn [2,2,4] (fn [i,j,k] => T.sub t234 [i, 2 * j, k] | _ => 0.0),
                  T.slice [(0,2,1),(0,3,2)] t234)

      val () = section "index and take"
      val () = checkTensor "index row" ([3], [4.0,5.0,6.0], T.index 0 1 a23)
      val () = checkTensor "index column from the end" ([2], [3.0,6.0], T.index 1 (~1) a23)
      val () = checkTensor "index negative axis" ([2], [1.0,4.0], T.index (~1) 0 a23)
      val () = checkTensor "index to a scalar" ([], [2.0], T.index 0 1 v3)
      val () = checkSame "index middle axis against sub"
                 (fromFn [2,4] (fn [i,k] => T.sub t234 [i,2,k] | _ => 0.0), T.index 1 2 t234)
      val () = checkShapeError "index out of range" (fn () => T.index 0 2 a23)
      val () = checkShapeError "index below range" (fn () => T.index 0 (~3) a23)
      val () = checkShapeError "index on a scalar" (fn () => T.index 0 0 (T.scalar 1.0))
      val () = checkTensor "take columns with a repeat" ([2,3], [3.0,1.0,3.0,6.0,4.0,6.0], T.take 1 [2,0,2] a23)
      val () = checkTensor "take negative position" ([1,3], [4.0,5.0,6.0], T.take 0 [~1] a23)
      val () = checkTensor "take nothing" ([0,3], [], T.take 0 [] a23)
      val () = checkTensor "take grows the axis" ([5], [1.0,1.0,2.0,2.0,3.0], T.take 0 [0,0,1,1,2] v3)
      val () = checkSame "take all positions is the identity" (t234, T.take 1 [0,1,2] t234)
      val () = checkShapeError "take out of range" (fn () => T.take 1 [0,3] a23)
      val () = checkShapeError "take bad axis" (fn () => T.take 2 [0] a23)

      val () = section "squeeze, expandDims, reshape ~1"
      val z131 = T.zeros [1,3,1]
      val () = checkShape "squeeze" ([3], T.squeeze z131)
      val () = checkShape "squeeze all ones to a scalar" ([], T.squeeze (T.ones [1,1]))
      val () = checkShape "squeeze keeps size-0 axes" ([0], T.squeeze (T.zeros [1,0]))
      val () = checkShape "squeezeAxis 0" ([3,1], T.squeezeAxis 0 z131)
      val () = checkShape "squeezeAxis ~1" ([1,3], T.squeezeAxis (~1) z131)
      val () = checkShapeError "squeezeAxis on a size-3 axis" (fn () => T.squeezeAxis 1 z131)
      val () = checkShapeError "squeezeAxis bad axis" (fn () => T.squeezeAxis 3 z131)
      val () = checkTensor "expandDims 0" ([1,2,3], [1.0,2.0,3.0,4.0,5.0,6.0], T.expandDims 0 a23)
      val () = checkShape "expandDims 1" ([2,1,3], T.expandDims 1 a23)
      val () = checkShape "expandDims at the end" ([2,3,1], T.expandDims 2 a23)
      val () = checkShape "expandDims ~1 appends" ([2,3,1], T.expandDims (~1) a23)
      val () = checkShape "expandDims ~3 prepends" ([1,2,3], T.expandDims (~3) a23)
      val () = checkShape "expandDims on a scalar" ([1], T.expandDims 0 (T.scalar 1.0))
      val () = checkShapeError "expandDims past the end" (fn () => T.expandDims 3 a23)
      val () = checkShapeError "expandDims below the start" (fn () => T.expandDims (~4) a23)
      val () = checkTensor "reshape [~1,2]" ([3,2], [1.0,2.0,3.0,4.0,5.0,6.0], T.reshape [~1,2] a23)
      val () = checkShape "reshape [3,~1]" ([3,2], T.reshape [3,~1] a23)
      val () = checkShape "reshape [~1]" ([6], T.reshape [~1] a23)
      val () = checkShape "reshape [1,~1,1,3]" ([1,2,1,3], T.reshape [1,~1,1,3] a23)
      val () = checkShape "reshape [~1] on a scalar" ([1], T.reshape [~1] (T.scalar 1.0))
      val () = checkShape "reshape [~1,3] of an empty tensor" ([0,3], T.reshape [~1,3] (T.zeros [0,3]))
      val () = checkShapeError "reshape [~1,4] does not divide" (fn () => T.reshape [~1,4] a23)
      val () = checkShapeError "reshape two ~1" (fn () => T.reshape [~1,~1] a23)
      val () = checkShapeError "reshape ~1 next to 0" (fn () => T.reshape [~1,0] (T.zeros [0,3]))
      val () = checkShapeError "reshape ~2 is not a wildcard" (fn () => T.reshape [~2,3] a23)

      val () = section "negative axes"
      val () = checkTensor "sum ~1" ([2], [6.0,15.0], T.sum (~1) a23)
      val () = checkTensor "sum ~2" ([3], [5.0,7.0,9.0], T.sum (~2) a23)
      val () = checkTensor "mean ~1" ([2], [2.0,5.0], T.mean (~1) a23)
      val () = checkTensor "maxAxis ~2" ([3], [4.0,5.0,6.0], T.maxAxis (~2) a23)
      val () = checkShapeError "sum ~3 on rank 2" (fn () => T.sum (~3) a23)
      val () = checkShapeError "sum on a scalar" (fn () => T.sum 0 (T.scalar 1.0))
      val () = checkShapeError "mean axis out of range" (fn () => T.mean 2 a23)
    in () end

  (* ---------- joining and rearranging ---------- *)
  fun testJoining () =
    let
      val () = section "concat, stack, split"
      val col = T.fromList [2,1] [7.0,8.0]
      val () = checkTensor "concat rows" ([4,3], [1.0,2.0,3.0,4.0,5.0,6.0,1.0,2.0,3.0,4.0,5.0,6.0], T.concat 0 [a23, a23])
      val () = checkTensor "concat columns" ([2,4], [1.0,2.0,3.0,7.0,4.0,5.0,6.0,8.0], T.concat 1 [a23, col])
      val () = checkTensor "concat ~1" ([2,4], [7.0,1.0,2.0,3.0,8.0,4.0,5.0,6.0], T.concat (~1) [col, a23])
      val () = checkTensor "concat three with an empty one"
                 ([3], [1.0,2.0,3.0], T.concat 0 [T.fromList [2] [1.0,2.0], T.zeros [0], T.fromList [1] [3.0]])
      val () = checkSame "concat of one is the identity" (a23, T.concat 0 [a23])
      val () = checkTensor "concat of empties" ([0,3], [], T.concat 0 [T.zeros [0,3], T.zeros [0,3]])
      val () = checkShapeError "concat empty list" (fn () => T.concat 0 [])
      val () = checkShapeError "concat mismatched other axis" (fn () => T.concat 0 [a23, col])
      val () = checkShapeError "concat mismatched rank" (fn () => T.concat 0 [a23, v3])
      val () = checkShapeError "concat scalars" (fn () => T.concat 0 [T.scalar 1.0, T.scalar 2.0])
      val () = checkShapeError "concat bad axis" (fn () => T.concat 2 [a23, a23])
      val w3 = T.fromList [3] [4.0,5.0,6.0]
      val () = checkTensor "stack 0" ([2,3], [1.0,2.0,3.0,4.0,5.0,6.0], T.stack 0 [v3, w3])
      val () = checkTensor "stack 1" ([3,2], [1.0,4.0,2.0,5.0,3.0,6.0], T.stack 1 [v3, w3])
      val () = checkTensor "stack ~1" ([3,2], [1.0,4.0,2.0,5.0,3.0,6.0], T.stack (~1) [v3, w3])
      val () = checkTensor "stack scalars" ([2], [1.0,2.0], T.stack 0 [T.scalar 1.0, T.scalar 2.0])
      val () = checkShape "stack matrices in the middle" ([2,3,3], T.stack 1 [a23, a23, a23])
      val () = checkShapeError "stack empty list" (fn () => T.stack 0 [])
      val () = checkShapeError "stack different shapes" (fn () => T.stack 0 [v3, T.ones [2]])
      val () = checkShapeError "stack bad axis" (fn () => T.stack 2 [v3, w3])
      val parts = T.split 1 3 a23
      val () = checkInt "split part count" (3, length parts)
      val () = checkTensor "split first part" ([2,1], [1.0,4.0], hd parts)
      val () = checkTensor "split last part" ([2,1], [3.0,6.0], List.last parts)
      val () = checkTensor "split rows" ([1,3], [4.0,5.0,6.0], List.nth (T.split 0 2 a23, 1))
      val () = checkShapeError "split does not divide" (fn () => T.split 1 2 a23)
      val () = checkShapeError "split into 0 parts" (fn () => T.split 0 0 a23)
      val () = checkShapeError "split negative parts" (fn () => T.split 0 (~1) a23)
      val () = List.app
                 (fn (axis, k) =>
                    checkSame ("concat (split) axis " ^ Int.toString axis ^ " parts " ^ Int.toString k)
                              (t234, T.concat axis (T.split axis k t234)))
                 [(0,1),(0,2),(1,3),(1,1),(2,2),(2,4),(~1,2)]
      val () = checkSame "stack (index) rebuilds the tensor"
                 (t234, T.stack 1 (List.tabulate (3, fn j => T.index 1 j t234)))

      val () = section "tile and repeat"
      val () = checkTensor "tile vector" ([6], [1.0,2.0,3.0,1.0,2.0,3.0], T.tile [2] v3)
      val () = checkTensor "tile adds a leading axis" ([2,3], [1.0,2.0,3.0,1.0,2.0,3.0], T.tile [2,1] v3)
      val () = checkTensor "tile short reps applies to the last axis"
                 ([2,6], [1.0,2.0,3.0,1.0,2.0,3.0,4.0,5.0,6.0,4.0,5.0,6.0], T.tile [2] a23)
      val () = checkTensor "tile both axes"
                 ([4,4], [1.0,2.0,1.0,2.0,3.0,4.0,3.0,4.0,1.0,2.0,1.0,2.0,3.0,4.0,3.0,4.0], T.tile [2,2] m1)
      val () = checkTensor "tile zero times" ([0], [], T.tile [0] v3)
      val () = checkSame "tile [] is the identity" (a23, T.tile [] a23)
      val () = checkTensor "tile a scalar" ([2,2], [5.0,5.0,5.0,5.0], T.tile [2,2] (T.scalar 5.0))
      val () = checkShapeError "tile negative count" (fn () => T.tile [~1] v3)
      val () = checkShapeError "tile too large" (fn () => T.tile [65536,65536] v3)
      val () = checkTensor "repeat vector" ([4], [1.0,1.0,2.0,2.0], T.repeat 0 2 (T.fromList [2] [1.0,2.0]))
      val () = checkTensor "repeat columns"
                 ([2,6], [1.0,1.0,2.0,2.0,3.0,3.0,4.0,4.0,5.0,5.0,6.0,6.0], T.repeat 1 2 a23)
      val () = checkTensor "repeat rows"
                 ([4,3], [1.0,2.0,3.0,1.0,2.0,3.0,4.0,5.0,6.0,4.0,5.0,6.0], T.repeat (~2) 2 a23)
      val () = checkTensor "repeat zero times" ([0,3], [], T.repeat 0 0 a23)
      val () = checkSame "repeat once is the identity" (a23, T.repeat 1 1 a23)
      val () = checkShapeError "repeat negative count" (fn () => T.repeat 0 (~1) a23)
      val () = checkShapeError "repeat too large" (fn () => T.repeat 0 2147483647 a23)

      val () = section "flip, roll, swapAxes, moveAxis"
      val () = checkTensor "flip rows" ([2,3], [4.0,5.0,6.0,1.0,2.0,3.0], T.flip 0 a23)
      val () = checkTensor "flip columns" ([2,3], [3.0,2.0,1.0,6.0,5.0,4.0], T.flip 1 a23)
      val () = checkTensor "flip ~1" ([2,3], [3.0,2.0,1.0,6.0,5.0,4.0], T.flip (~1) a23)
      val () = List.app (fn ax => checkSame ("flip twice axis " ^ Int.toString ax)
                                            (t234, T.flip ax (T.flip ax t234))) [0,1,2]
      val () = checkSame "flip equals a reversed slice"
                 (T.slice [(0,2,1),(~1,~4,~1)] t234, T.flip 1 t234)
      val () = checkShapeError "flip bad axis" (fn () => T.flip 2 a23)
      val v4 = T.fromList [4] [1.0,2.0,3.0,4.0]
      val () = checkTensor "roll by 1" ([4], [4.0,1.0,2.0,3.0], T.roll 0 1 v4)
      val () = checkTensor "roll by ~1" ([4], [2.0,3.0,4.0,1.0], T.roll 0 (~1) v4)
      val () = checkTensor "roll wraps" ([4], [4.0,1.0,2.0,3.0], T.roll 0 5 v4)
      val () = checkTensor "roll by ~7" ([4], [4.0,1.0,2.0,3.0], T.roll 0 (~7) v4)
      val () = checkSame "roll by 0" (v4, T.roll 0 0 v4)
      val () = checkSame "roll by the axis size" (v4, T.roll 0 4 v4)
      val () = checkTensor "roll columns" ([2,3], [3.0,1.0,2.0,6.0,4.0,5.0], T.roll 1 1 a23)
      val () = checkTensor "roll an empty axis" ([0], [], T.roll 0 3 (T.zeros [0]))
      val () = checkSame "roll there and back" (t234, T.roll 2 (~3) (T.roll 2 3 t234))
      val () = checkSame "swapAxes on a matrix is transpose" (T.transpose a23, T.swapAxes 0 1 a23)
      val () = checkSame "swapAxes 0 2" (T.permute [2,1,0] t234, T.swapAxes 0 2 t234)
      val () = checkSame "swapAxes ~1 ~3" (T.permute [2,1,0] t234, T.swapAxes (~1) (~3) t234)
      val () = checkSame "swapAxes same axis" (t234, T.swapAxes 1 1 t234)
      val () = checkShapeError "swapAxes bad axis" (fn () => T.swapAxes 0 3 t234)
      val () = checkShape "moveAxis 0 2 [shape]" ([3,4,2], T.moveAxis 0 2 t234)
      val () = checkSame "moveAxis 0 2" (T.permute [1,2,0] t234, T.moveAxis 0 2 t234)
      val () = checkSame "moveAxis 2 0" (T.permute [2,0,1] t234, T.moveAxis 2 0 t234)
      val () = checkSame "moveAxis ~1 0" (T.permute [2,0,1] t234, T.moveAxis (~1) 0 t234)
      val () = checkSame "moveAxis 0 1" (T.permute [1,0,2] t234, T.moveAxis 0 1 t234)
      val () = checkSame "moveAxis to itself" (t234, T.moveAxis 1 1 t234)
      val () = checkShapeError "moveAxis bad axis" (fn () => T.moveAxis 3 0 t234)

      val () = section "pad"
      val () = checkTensor "pad vector" ([4], [0.0,1.0,2.0,0.0], T.pad [(1,1)] 0.0 (T.fromList [2] [1.0,2.0]))
      val () = checkTensor "pad matrix unevenly"
                 ([3,3], [9.0,1.0,2.0,9.0,3.0,4.0,9.0,9.0,9.0], T.pad [(0,1),(1,0)] 9.0 m1)
      val () = checkTensor "pad leading axis only"
                 ([3,3], [0.0,0.0,0.0,1.0,2.0,3.0,4.0,5.0,6.0], T.pad [(1,0)] 0.0 a23)
      val () = checkSame "pad [] is the identity" (a23, T.pad [] 0.0 a23)
      val () = checkSame "pad by zero widths" (a23, T.pad [(0,0),(0,0)] 1.0 a23)
      val () = checkTensor "pad an empty tensor" ([3], [7.0,7.0,7.0], T.pad [(2,1)] 7.0 (T.zeros [0]))
      val () = checkSame "slice undoes pad"
                 (t234, T.slice [(1,3,1),(0,3,1),(2,6,1)] (T.pad [(1,2),(0,1),(2,3)] 5.0 t234))
      val () = checkReal "pad sum is the original sum plus the border"
                 (T.sumAll t234 + 5.0 * real (5 * 4 * 9 - 24), T.sumAll (T.pad [(1,2),(0,1),(2,3)] 5.0 t234))
      val () = checkShapeError "pad negative width" (fn () => T.pad [(~1,0)] 0.0 a23)
      val () = checkShapeError "pad more pairs than axes" (fn () => T.pad [(0,0),(0,0),(0,0)] 0.0 a23)
    in () end

  (* ---------- constructors and matrix structure ---------- *)
  fun testConstructors () =
    let
      val () = section "tabulate, arange, linspace, eye"
      val () = checkTensor "tabulate"
                 ([2,3], [0.0,1.0,2.0,10.0,11.0,12.0],
                  T.tabulate [2,3] (fn [i,j] => real (10 * i + j) | _ => ~1.0))
      val () = checkTensor "tabulate scalar" ([], [7.0], T.tabulate [] (fn _ => 7.0))
      val () = checkTensor "tabulate empty" ([0,2], [], T.tabulate [0,2] (fn _ => 1.0))
      val order = ref ([] : int list list)
      val _ = T.tabulate [2,2] (fn idx => (order := idx :: !order; 0.0))
      val () = check "tabulate calls in row-major order" (rev (!order) = [[0,0],[0,1],[1,0],[1,1]])
      val () = checkSame "tabulate sub is the identity" (t234, T.tabulate [2,3,4] (T.sub t234))
      val () = checkShapeError "tabulate negative dimension" (fn () => T.tabulate [~1] (fn _ => 0.0))
      val () = checkTensor "arange" ([4], [0.0,1.0,2.0,3.0], T.arange 4)
      val () = checkTensor "arange 0" ([0], [], T.arange 0)
      val () = checkShapeError "arange negative" (fn () => T.arange (~1))
      val () = checkTensor "linspace" ([5], [0.0,0.25,0.5,0.75,1.0], T.linspace (0.0, 1.0, 5))
      val () = checkTensor "linspace descending" ([3], [1.0,0.5,0.0], T.linspace (1.0, 0.0, 3))
      val () = checkTensor "linspace one point" ([1], [2.0], T.linspace (2.0, 3.0, 1))
      val () = checkTensor "linspace two points" ([2], [2.0,3.0], T.linspace (2.0, 3.0, 2))
      val () = checkTensor "linspace no points" ([0], [], T.linspace (0.0, 1.0, 0))
      val ls = T.linspace (0.1, 0.7, 4)
      val () = check "linspace ends exactly on hi" (Real.== (0.7, T.sub ls [3]))
      val () = check "linspace starts exactly on lo" (Real.== (0.1, T.sub ls [0]))
      val () = checkData "linspace inexact interior" ([0.1,0.3,0.5,0.7], ls)
      val () = checkShapeError "linspace negative count" (fn () => T.linspace (0.0, 1.0, ~1))
      val () = checkTensor "eye 3" ([3,3], [1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0], T.eye 3)
      val () = checkTensor "eye 1" ([1,1], [1.0], T.eye 1)
      val () = checkTensor "eye 0" ([0,0], [], T.eye 0)
      val () = checkShapeError "eye negative" (fn () => T.eye (~1))
      val () = checkSame "eye is a matmul identity" (m1, T.matmul (T.eye 2) m1)

      val () = section "diag, diagonal, trace, tril, triu"
      val () = checkTensor "diag" ([3,3], [1.0,0.0,0.0,0.0,2.0,0.0,0.0,0.0,3.0], T.diag v3)
      val () = checkTensor "diag of empty" ([0,0], [], T.diag (T.zeros [0]))
      val () = checkShapeError "diag of a matrix" (fn () => T.diag m1)
      val () = checkTensor "diagonal wide" ([2], [1.0,5.0], T.diagonal a23)
      val () = checkTensor "diagonal tall" ([2], [1.0,5.0], T.diagonal (T.transpose a23))
      val () = checkSame "diagonal (diag v) = v" (v3, T.diagonal (T.diag v3))
      val () = checkShapeError "diagonal of a vector" (fn () => T.diagonal v3)
      val () = checkReal "trace" (5.0, T.trace m1)
      val () = checkReal "trace non-square" (6.0, T.trace a23)
      val () = checkReal "trace of 0x0" (0.0, T.trace (T.eye 0))
      val () = checkReal "trace equals einsum ii->" (T.sub (T.einsum "ii->" [m2]) [], T.trace m2)
      val () = checkShapeError "trace of a vector" (fn () => T.trace v3)
      val n33 = T.fromList [3,3] [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0]
      val () = checkData "tril 0" ([1.0,0.0,0.0,4.0,5.0,0.0,7.0,8.0,9.0], T.tril 0 n33)
      val () = checkData "tril 1" ([1.0,2.0,0.0,4.0,5.0,6.0,7.0,8.0,9.0], T.tril 1 n33)
      val () = checkData "tril ~1" ([0.0,0.0,0.0,4.0,0.0,0.0,7.0,8.0,0.0], T.tril (~1) n33)
      val () = checkData "triu 0" ([1.0,2.0,3.0,0.0,5.0,6.0,0.0,0.0,9.0], T.triu 0 n33)
      val () = checkData "triu 1" ([0.0,2.0,3.0,0.0,0.0,6.0,0.0,0.0,0.0], T.triu 1 n33)
      val () = checkData "triu ~1" ([1.0,2.0,3.0,4.0,5.0,6.0,0.0,8.0,9.0], T.triu (~1) n33)
      val () = checkData "tril non-square" ([1.0,0.0,0.0,4.0,5.0,0.0], T.tril 0 a23)
      val () = checkData "triu non-square" ([1.0,2.0,3.0,0.0,5.0,6.0], T.triu 0 a23)
      val () = checkSame "tril 0 + triu 1 = original" (n33, T.add (T.tril 0 n33) (T.triu 1 n33))
      val () = checkTensor "tril on a stack of matrices"
                 ([2,2,2], [1.0,0.0,3.0,4.0,5.0,0.0,7.0,8.0],
                  T.tril 0 (T.fromList [2,2,2] [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]))
      val () = checkShapeError "tril of a vector" (fn () => T.tril 0 v3)
      val () = checkShapeError "triu of a scalar" (fn () => T.triu 0 (T.scalar 1.0))
    in () end

  (* ---------- per-axis reductions ---------- *)
  fun testReductions () =
    let
      val () = section "prod, minAxis, variance, std"
      val () = checkTensor "prod axis 0" ([3], [4.0,10.0,18.0], T.prod 0 a23)
      val () = checkTensor "prod axis 1" ([2], [6.0,120.0], T.prod 1 a23)
      val () = checkTensor "prod over a size-0 axis" ([2], [1.0,1.0], T.prod 1 (T.zeros [2,0]))
      val () = checkTensor "minAxis 0" ([3], [1.0,2.0,3.0], T.minAxis 0 a23)
      val () = checkTensor "minAxis 1" ([2], [1.0,4.0], T.minAxis 1 a23)
      val () = checkTensor "minAxis skips NaN" ([], [1.0], T.minAxis 0 (T.fromList [3] [nan,1.0,2.0]))
      val () = checkShapeError "minAxis empty axis" (fn () => T.minAxis 0 (T.zeros [0,2]))
      val () = checkTensor "variance axis 0" ([3], [2.25,2.25,2.25], T.variance 0 a23)
      val () = checkTensor "variance axis 1" ([2], [2.0/3.0,2.0/3.0], T.variance 1 a23)
      val () = checkTensor "variance of a constant" ([], [0.0], T.variance 0 (T.fill [4] 3.0))
      val () = checkTensor "std axis 0" ([3], [1.5,1.5,1.5], T.std 0 a23)
      val () = checkTensor "std of [2,4,4,4,5,5,7,9]" ([], [2.0],
                 T.std 0 (T.fromList [8] [2.0,4.0,4.0,4.0,5.0,5.0,7.0,9.0]))
      val () = check "variance over a size-0 axis is NaN"
                 (List.all Real.isNan (T.toList (T.variance 0 (T.zeros [0,2]))))

      val () = section "argmaxAxis, argminAxis, argminAll"
      val q = T.fromRows [[1.0,9.0,3.0],[7.0,7.0,2.0]]
      val () = checkIntList "argmaxAxis 1 (first of ties)" ([1,0], T.argmaxAxis 1 q)
      val () = checkIntList "argminAxis 1" ([0,2], T.argminAxis 1 q)
      val () = checkIntList "argmaxAxis 0" ([1,0,0], T.argmaxAxis 0 q)
      val () = checkIntList "argminAxis 0" ([0,1,1], T.argminAxis 0 q)
      val () = checkIntList "argmaxAxis ~1" ([1,0], T.argmaxAxis (~1) q)
      val () = checkIntList "argmaxAxis skips NaN" ([1,0], T.argmaxAxis 1 (T.fromRows [[nan,1.0],[nan,nan]]))
      val () = checkIntList "argminAxis skips NaN" ([2], T.argminAxis 0 (T.fromList [3] [nan,5.0,1.0]))
      val () = checkIntList "argmaxAxis on rank 1" ([2], T.argmaxAxis 0 v3)
      val () = checkIntList "argmaxAxis with no lanes" ([], T.argmaxAxis 1 (T.zeros [0,3]))
      val () = checkShapeError "argmaxAxis empty axis" (fn () => T.argmaxAxis 1 (T.zeros [2,0]))
      val () = checkShapeError "argminAxis empty axis" (fn () => T.argminAxis 0 (T.zeros [0,2]))
      val g = gen [3,4,5] 2
      val () = List.app
                 (fn ax =>
                    check ("argmaxAxis picks the maxAxis value, axis " ^ Int.toString ax)
                      (ListPair.allEq Real.==
                         (T.toList (T.maxAxis ax g),
                          ListPair.map
                            (fn (idx, j) =>
                               T.sub g (List.take (idx, ax) @ [j] @ List.drop (idx, ax)))
                            (coords (T.shape (T.maxAxis ax g)), T.argmaxAxis ax g))))
                 [0,1,2]
      val () = checkInt "argminAll" (0, T.argminAll a23)
      val () = checkInt "argminAll first of ties" (1, T.argminAll (T.fromList [3] [3.0,1.0,1.0]))
      val () = checkInt "argminAll skips NaN" (2, T.argminAll (T.fromList [3] [nan,5.0,1.0]))
      val () = checkInt "argminAll all NaN" (0, T.argminAll (T.fromList [2] [nan,nan]))
      val () = checkShapeError "argminAll empty" (fn () => T.argminAll (T.zeros [0]))

      val () = section "cumsum, cumprod"
      val () = checkTensor "cumsum axis 1" ([2,3], [1.0,3.0,6.0,4.0,9.0,15.0], T.cumsum 1 a23)
      val () = checkTensor "cumsum axis 0" ([2,3], [1.0,2.0,3.0,5.0,7.0,9.0], T.cumsum 0 a23)
      val () = checkTensor "cumprod axis 1" ([2,3], [1.0,2.0,6.0,4.0,20.0,120.0], T.cumprod 1 a23)
      val () = checkTensor "cumprod axis ~2" ([2,3], [1.0,2.0,3.0,4.0,10.0,18.0], T.cumprod (~2) a23)
      val () = checkTensor "cumsum of empty" ([0,2], [], T.cumsum 0 (T.zeros [0,2]))
      val () = checkSame "last cumsum slice is the sum"
                 (T.sum 1 t234, T.index 1 (~1) (T.cumsum 1 t234))
      val () = checkShapeError "cumsum bad axis" (fn () => T.cumsum 2 a23)

      val () = section "norm, sumAxes, reduceAxis"
      val pq = T.fromRows [[3.0,~4.0],[5.0,12.0]]
      val () = checkTensor "norm 1" ([2], [7.0,17.0], T.norm 1.0 1 pq)
      val () = checkTensor "norm 2" ([2], [5.0,13.0], T.norm 2.0 1 pq)
      val () = checkTensor "norm inf" ([2], [4.0,12.0], T.norm inf 1 pq)
      val () = checkClose 1E~12 "norm 2 along axis 0"
                 (T.fromList [2] [Math.sqrt 34.0, Math.sqrt 160.0], T.norm 2.0 0 pq)
      val () = checkClose 1E~12 "norm 3" (T.scalar 2.080083823051904, T.norm 3.0 0 (T.fromList [2] [1.0,~2.0]))
      val () = checkTensor "norm over a size-0 axis" ([2], [0.0,0.0], T.norm inf 1 (T.zeros [2,0]))
      val () = check "norm inf propagates NaN"
                 (Real.isNan (T.sub (T.norm inf 0 (T.fromList [3] [1.0,nan,2.0])) []))
      val () = checkShapeError "norm p below 1" (fn () => T.norm 0.5 0 v3)
      val () = checkShapeError "norm p NaN" (fn () => T.norm nan 0 v3)
      val () = checkTensor "sumAxes [0,2]" ([3], [60.0,92.0,124.0], T.sumAxes [0,2] t234)
      val () = checkTensor "sumAxes in any order" ([3], [60.0,92.0,124.0], T.sumAxes [~1,0] t234)
      val () = checkTensor "sumAxes all axes" ([], [276.0], T.sumAxes [1,0,2] t234)
      val () = checkSame "sumAxes [] is the identity" (t234, T.sumAxes [] t234)
      val () = checkShapeError "sumAxes repeated axis" (fn () => T.sumAxes [0,~3] t234)
      val () = checkShapeError "sumAxes bad axis" (fn () => T.sumAxes [3] t234)
      val () = checkTensor "reduceAxis sees each lane in order"
                 ([2], [123.0,456.0],
                  T.reduceAxis (List.foldl (fn (x, acc) => acc * 10.0 + x) 0.0) 1 a23)
      val () = checkTensor "reduceAxis lane length" ([3], [2.0,2.0,2.0], T.reduceAxis (real o length) 0 a23)
      val () = checkTensor "reduceAxis on a size-0 axis" ([2], [0.0,0.0],
                 T.reduceAxis (real o length) 1 (T.zeros [2,0]))
      val () = List.app
                 (fn ax =>
                    (checkSame ("reduceAxis sum = sum, axis " ^ Int.toString ax)
                       (T.reduceAxis (List.foldl (op +) 0.0) ax g, T.sum ax g);
                     checkSame ("reduceAxis min = minAxis, axis " ^ Int.toString ax)
                       (T.reduceAxis (fn xs => List.foldl Real.min (hd xs) xs) ax g, T.minAxis ax g);
                     checkSame ("reduceAxis product = prod, axis " ^ Int.toString ax)
                       (T.reduceAxis (List.foldl (op * ) 1.0) ax (T.slice [(0,3,1),(0,3,1),(0,3,1)] g),
                        T.prod ax (T.slice [(0,3,1),(0,3,1),(0,3,1)] g))))
                 [0,1,2]
      val () = checkShape "keepDims by composing with expandDims" ([2,1], T.expandDims 1 (T.sum 1 a23))
      val () = checkSame "mean subtraction with a kept axis"
                 (T.fromRows [[~1.0,0.0,1.0],[~1.0,0.0,1.0]],
                  T.sub' a23 (T.expandDims 1 (T.mean 1 a23)))
    in () end

  (* ---------- elementwise ---------- *)
  fun testElementwise () =
    let
      val () = section "maximum, minimum, clip, comparisons"
      val x = T.fromList [3] [1.0,5.0,3.0]
      val y = T.fromList [3] [4.0,2.0,3.0]
      val () = checkTensor "maximum" ([3], [4.0,5.0,3.0], T.maximum x y)
      val () = checkTensor "minimum" ([3], [1.0,2.0,3.0], T.minimum x y)
      val () = checkTensor "maximum broadcasts" ([2,3], [3.5,3.5,3.5,4.0,5.0,6.0], T.maximum a23 (T.scalar 3.5))
      val () = checkTensor "maximum skips NaN" ([2], [1.0,2.0],
                 T.maximum (T.fromList [2] [nan,2.0]) (T.fromList [2] [1.0,nan]))
      val () = checkTensor "clip" ([2,3], [2.0,2.0,3.0,4.0,5.0,5.0], T.clip (2.0, 5.0) a23)
      val () = check "clip keeps NaN" (Real.isNan (T.sub (T.clip (0.0, 1.0) (T.scalar nan)) []))
      val three = T.scalar 3.0
      val () = checkTensor "lt" ([2,3], [1.0,1.0,0.0,0.0,0.0,0.0], T.lt a23 three)
      val () = checkTensor "le" ([2,3], [1.0,1.0,1.0,0.0,0.0,0.0], T.le a23 three)
      val () = checkTensor "gt" ([2,3], [0.0,0.0,0.0,1.0,1.0,1.0], T.gt a23 three)
      val () = checkTensor "ge" ([2,3], [0.0,0.0,1.0,1.0,1.0,1.0], T.ge a23 three)
      val () = checkTensor "eq" ([2,3], [0.0,0.0,1.0,0.0,0.0,0.0], T.eq a23 three)
      val () = checkTensor "comparisons with NaN are false" ([5], [0.0,0.0,0.0,0.0,0.0],
                 T.concat 0 (List.map (fn f => f (T.fromList [1] [nan]) (T.fromList [1] [nan]))
                                      [T.lt, T.le, T.gt, T.ge, T.eq]))
      val () = checkShapeError "lt incompatible" (fn () => T.lt a23 (T.ones [2]))

      val () = section "where', any, all"
      val () = checkTensor "where' with scalars" ([2,3], [0.0,0.0,0.0,4.0,5.0,6.0],
                 T.where' (T.gt a23 three) a23 (T.scalar 0.0))
      val () = checkTensor "where' three-way broadcast" ([2,3], [1.0,2.0,3.0,9.0,9.0,9.0],
                 T.where' (T.fromList [2,1] [1.0,0.0]) v3 (T.scalar 9.0))
      val () = checkTensor "where' treats any non-zero as true" ([3], [1.0,2.0,9.0],
                 T.where' (T.fromList [3] [~2.0,0.5,0.0]) v3 (T.scalar 9.0))
      val () = checkSame "where' rebuilds maximum" (T.maximum x y, T.where' (T.gt x y) x y)
      val () = checkShapeError "where' incompatible" (fn () => T.where' (T.ones [2]) v3 v3)
      val () = checkBool "any of zeros" (false, T.any (T.zeros [2,2]))
      val () = checkBool "any with one non-zero" (true, T.any (T.fromList [2] [0.0,2.0]))
      val () = checkBool "any of empty" (false, T.any (T.zeros [0]))
      val () = checkBool "any of NaN" (true, T.any (T.scalar nan))
      val () = checkBool "any of ~0.0" (false, T.any (T.scalar (~0.0)))
      val () = checkBool "all non-zero" (true, T.all a23)
      val () = checkBool "all with a zero" (false, T.all (T.fromList [2] [1.0,0.0]))
      val () = checkBool "all of empty" (true, T.all (T.zeros [0]))

      val () = section "pow, relu, sigmoid"
      val () = checkClose 1E~12 "pow 2" (T.fromList [3] [1.0,4.0,9.0], T.pow 2.0 v3)
      val () = checkClose 1E~12 "pow 0.5" (T.fromList [2] [2.0,3.0], T.pow 0.5 (T.fromList [2] [4.0,9.0]))
      val () = checkClose 1E~12 "pow ~1" (T.fromList [2] [0.5,0.25], T.pow (~1.0) (T.fromList [2] [2.0,4.0]))
      val () = checkTensor "relu" ([4], [0.0,0.0,0.0,2.0], T.relu (T.fromList [4] [~1.0,~0.5,0.0,2.0]))
      val () = check "relu keeps NaN" (Real.isNan (T.sub (T.relu (T.scalar nan)) []))
      val sg = T.sigmoid (T.fromList [5] [0.0, 1000.0, ~1000.0, Math.ln 3.0, ~ (Math.ln 3.0)])
      val () = checkClose 1E~12 "sigmoid values, including huge arguments"
                 (T.fromList [5] [0.5, 1.0, 0.0, 0.75, 0.25], sg)
      val () = check "sigmoid never yields NaN or inf" (List.all Real.isFinite (T.toList sg))
      val xs = T.linspace (~8.0, 8.0, 33)
      val () = checkClose 1E~12 "sigmoid x + sigmoid (~x) = 1"
                 (T.ones [33], T.add (T.sigmoid xs) (T.sigmoid (T.neg xs)))
      val () = check "sigmoid is increasing"
                 (let val l = T.toList (T.sigmoid xs)
                  in ListPair.all (op <) (l, tl l) end)

      val () = section "softmax, logSumExp"
      val sm = T.softmax 1 (T.fromRows [[0.0,0.0],[0.0,Math.ln 3.0]])
      val () = checkShape "softmax shape" ([2,2], sm)
      val () = checkClose 1E~12 "softmax values" (T.fromList [2,2] [0.5,0.5,0.25,0.75], sm)
      val () = checkClose 1E~12 "softmax of huge equal values"
                 (T.fromList [2] [0.5,0.5], T.softmax 0 (T.fromList [2] [1000.0,1000.0]))
      val () = checkClose 1E~12 "softmax of huge negative values"
                 (T.fromList [2] [0.25,0.75], T.softmax 0 (T.fromList [2] [~1000.0, ~1000.0 + Math.ln 3.0]))
      val () = checkClose 1E~9 "softmax along axis 0"
                 (T.fromList [2,3] [0.04742587317756678,0.04742587317756678,0.04742587317756678,
                                    0.9525741268224334,0.9525741268224334,0.9525741268224334],
                  T.softmax 0 a23)
      val g = gen [3,4,5] 5
      val () = List.app
                 (fn ax => checkClose 1E~12 ("softmax lanes sum to 1, axis " ^ Int.toString ax)
                             (T.ones (T.shape (T.sum ax g)), T.sum ax (T.softmax ax g)))
                 [0,1,2,~1]
      val () = checkClose 1E~12 "softmax is shift-invariant"
                 (T.softmax 2 g, T.softmax 2 (T.addScalar 100.0 g))
      val () = checkClose 1E~12 "softmax with a ~inf entry"
                 (T.fromList [3] [0.0,0.5,0.5], T.softmax 0 (T.fromList [3] [~inf,2.0,2.0]))
      val () = checkTensor "softmax of an empty axis" ([2,0], [], T.softmax 1 (T.zeros [2,0]))
      val () = checkShapeError "softmax bad axis" (fn () => T.softmax 3 g)
      val () = checkClose 1E~12 "logSumExp"
                 (T.scalar (Math.ln 6.0), T.logSumExp 0 (T.fromList [3] [0.0, Math.ln 2.0, Math.ln 3.0]))
      val () = checkClose 1E~9 "logSumExp of huge values"
                 (T.scalar (1000.0 + Math.ln 2.0), T.logSumExp 0 (T.fromList [2] [1000.0,1000.0]))
      val () = checkClose 1E~9 "logSumExp of huge negative values"
                 (T.scalar (~1000.0 + Math.ln 2.0), T.logSumExp 0 (T.fromList [2] [~1000.0,~1000.0]))
      val () = checkShape "logSumExp removes the axis" ([3,5], T.logSumExp 1 g)
      val () = checkClose 1E~9 "logSumExp = ln (sum (exp))"
                 (T.map Math.ln (T.sum 1 (T.map Math.exp g)), T.logSumExp 1 g)
      val () = checkClose 1E~9 "softmax = exp (x - logSumExp)"
                 (T.softmax 1 g, T.map Math.exp (T.sub' g (T.expandDims 1 (T.logSumExp 1 g))))
      val lse = T.toList (T.logSumExp 0 (T.fromList [2,3] [~inf,0.0,inf, ~inf,0.0,1.0]))
      val () = check "logSumExp of all ~inf is ~inf"
                 (case lse of [a, _, _] => a < 0.0 andalso not (Real.isFinite a) | _ => false)
      val () = check "logSumExp with +inf is +inf"
                 (case lse of [_, _, c] => c > 0.0 andalso not (Real.isFinite c) | _ => false)
      val () = check "logSumExp over a size-0 axis is ~inf"
                 (List.all (fn v => v < 0.0 andalso not (Real.isFinite v))
                           (T.toList (T.logSumExp 1 (T.zeros [2,0]))))
    in () end

  (* ---------- products beyond rank 2 ---------- *)
  fun testProducts () =
    let
      val () = section "batched matmul"
      val stack12 = T.stack 0 [m1, m2]
      val () = checkTensor "stack of matrices times one matrix"
                 ([2,2,2], [19.0,22.0,43.0,50.0,67.0,78.0,91.0,106.0], T.matmul stack12 m2)
      val () = checkTensor "one matrix times a stack"
                 ([2,2,2], [7.0,10.0,15.0,22.0,19.0,22.0,43.0,50.0], T.matmul m1 stack12)
      val a = gen [2,3,4] 1
      val b = gen [2,4,2] 2
      val () = checkSame "batch by batch = einsum bij,bjk->bik"
                 (T.einsum "bij,bjk->bik" [a, b], T.matmul a b)
      val a4 = T.reshape [2,1,3,4] a
      val b5 = gen [5,4,2] 3
      val bb = T.matmul a4 b5
      val () = checkShape "broadcast batch axes [shape]" ([2,5,3,2], bb)
      val () = checkSame "broadcast batch axes = einsum aij,bjk->abik"
                 (T.einsum "aij,bjk->abik" [a, b5], bb)
      val v4 = gen [4] 4
      val () = checkSame "stack times vector = einsum bij,j->bi"
                 (T.einsum "bij,j->bi" [a, v4], T.matmul a v4)
      val w3 = gen [3] 6
      val () = checkSame "vector times stack = einsum i,bij->bj"
                 (T.einsum "i,bij->bj" [w3, a], T.matmul w3 a)
      val () = checkSame "each batch entry is the 2-D product"
                 (T.matmul (T.index 0 1 a) (T.index 0 1 b), T.index 0 1 (T.matmul a b))
      val () = checkTensor "empty batch" ([0,2,2], [], T.matmul (T.zeros [0,2,3]) (T.zeros [3,2]))
      val () = checkTensor "batch with an empty inner axis"
                 ([2,1,2], [0.0,0.0,0.0,0.0], T.matmul (T.zeros [2,1,0]) (T.zeros [0,2]))
      val () = checkShapeError "batched inner mismatch" (fn () => T.matmul a (T.zeros [2,3,2]))
      val () = checkShapeError "batch axes do not broadcast" (fn () => T.matmul a (T.zeros [3,4,2]))
      val () = checkShapeError "batched with a scalar" (fn () => T.matmul a (T.scalar 1.0))
      val () = checkShapeError "stack times vector length mismatch" (fn () => T.matmul a w3)

      val () = section "tensordot, outer, kron"
      val () = checkSame "tensordot 1 on matrices is matmul" (T.matmul m1 m2, T.tensordot 1 m1 m2)
      val () = checkTensor "tensordot 2 on matrices" ([], [70.0], T.tensordot 2 m1 m2)
      val c = gen [3,4,5] 7
      val () = checkSame "tensordot 2 = einsum ijk,jkl->il"
                 (T.einsum "ijk,jkl->il" [a, c], T.tensordot 2 a c)
      val () = checkSame "tensordot 1 = einsum ijk,kl->ijl"
                 (T.einsum "ijk,kl->ijl" [a, T.index 0 0 (gen [1,4,5] 8)],
                  T.tensordot 1 a (T.index 0 0 (gen [1,4,5] 8)))
      val () = checkSame "tensordot 0 = einsum ij,k->ijk"
                 (T.einsum "ij,k->ijk" [m1, v3], T.tensordot 0 m1 v3)
      val () = checkTensor "tensordot 1 on vectors is dot" ([], [14.0], T.tensordot 1 v3 v3)
      val () = checkTensor "tensordot over a size-0 axis" ([2,2], [0.0,0.0,0.0,0.0],
                 T.tensordot 1 (T.zeros [2,0]) (T.zeros [0,2]))
      val () = checkShapeError "tensordot mismatched sizes" (fn () => T.tensordot 2 a a)
      val () = checkShapeError "tensordot too many axes" (fn () => T.tensordot 3 m1 m2)
      val () = checkShapeError "tensordot negative count" (fn () => T.tensordot (~1) m1 m2)
      val () = checkTensor "outer" ([2,3], [3.0,4.0,5.0,6.0,8.0,10.0],
                 T.outer (T.fromList [2] [1.0,2.0]) (T.fromList [3] [3.0,4.0,5.0]))
      val () = checkSame "outer = einsum i,j->ij" (T.einsum "i,j->ij" [w3, v4], T.outer w3 v4)
      val () = checkTensor "outer with an empty operand" ([0,3], [], T.outer (T.zeros [0]) v3)
      val () = checkShapeError "outer of a matrix" (fn () => T.outer m1 v3)
      val sw = T.fromRows [[0.0,1.0],[1.0,0.0]]
      val () = checkTensor "kron"
                 ([4,4], [0.0,1.0,0.0,2.0, 1.0,0.0,2.0,0.0, 0.0,3.0,0.0,4.0, 3.0,0.0,4.0,0.0],
                  T.kron m1 sw)
      val () = checkTensor "kron with the identity on the left"
                 ([4,4], [1.0,2.0,0.0,0.0, 3.0,4.0,0.0,0.0, 0.0,0.0,1.0,2.0, 0.0,0.0,3.0,4.0],
                  T.kron (T.eye 2) m1)
      val k1 = gen [2,3] 9
      val k2 = gen [4,2] 10
      val () = checkShape "kron non-square [shape]" ([8,6], T.kron k1 k2)
      val () = checkSame "kron = einsum ij,kl->ikjl reshaped"
                 (T.reshape [8,6] (T.einsum "ij,kl->ikjl" [k1, k2]), T.kron k1 k2)
      val () = checkShapeError "kron of a vector" (fn () => T.kron v3 m1)
    in () end

  (* ---------- fast paths of the rewritten kernels ---------- *)
  fun testKernels () =
    let
      val () = section "map2 paths"
      val calls = ref ([] : string list)
      fun spy (x, y) = (calls := (T.fmtReal 0 x ^ "," ^ T.fmtReal 0 y) :: !calls; x - y)
      val () = checkTensor "equal shapes" ([2,2], [~4.0,~4.0,~4.0,~4.0], T.map2 spy m1 m2)
      val () = checkStringList "equal shapes call order" (["1,5","2,6","3,7","4,8"], rev (!calls))
      val () = calls := []
      val () = checkTensor "scalar on the left" ([3], [9.0,8.0,7.0], T.map2 spy (T.scalar 10.0) v3)
      val () = checkStringList "scalar on the left call order" (["10,1","10,2","10,3"], rev (!calls))
      val () = calls := []
      val () = checkTensor "scalar on the right" ([3], [~9.0,~8.0,~7.0], T.map2 spy v3 (T.scalar 10.0))
      val () = checkStringList "scalar on the right call order" (["1,10","2,10","3,10"], rev (!calls))
      val () = calls := []
      val () = checkTensor "general broadcast" ([2,2], [~9.0,~19.0,~8.0,~18.0],
                 T.map2 spy (T.fromList [2,1] [1.0,2.0]) (T.fromList [2] [10.0,20.0]))
      val () = checkStringList "general broadcast call order" (["1,10","1,20","2,10","2,20"], rev (!calls))
      val () = checkTensor "one-element [1,1] with a vector takes the wider rank"
                 ([1,3], [11.0,12.0,13.0], T.add (T.fromList [1,1] [10.0]) v3)
      val () = checkTensor "vector with one-element [1,1]" ([1,3], [11.0,12.0,13.0],
                 T.add v3 (T.fromList [1,1] [10.0]))
      val () = checkTensor "one-element [1] with a matrix" ([2,3], [2.0,4.0,6.0,8.0,10.0,12.0],
                 T.mul (T.fromList [1] [2.0]) a23)
      val p = gen [2,1,3] 1
      val q = gen [4,1] 2
      val () = checkSame "mixed rank against sub"
                 (fromFn [2,4,3] (fn [i,j,k] => T.sub p [i,0,k] - T.sub q [j,0] | _ => 0.0),
                  T.sub' p q)
      val () = checkShapeError "broadcast result too large"
                 (fn () => T.add (T.zeros [65536,1,0]) (T.zeros [1,65536,1]))

      val () = section "larger tensors"
      val big = T.tabulate [40,30,20] (fn [i,j,k] => real ((i * 7 + j * 3 + k) mod 13) | _ => 0.0)
      val pb = T.permute [2,0,1] big
      val () = checkShape "permute 24000 elements [shape]" ([20,40,30], pb)
      val () = checkReal "permute keeps the sum" (T.sumAll big, T.sumAll pb)
      val () = checkReal "permute spot check" (T.sub big [31,17,5], T.sub pb [5,31,17])
      val () = checkSame "permute round trip" (big, T.permute [1,2,0] pb)
      val () = checkReal "axis sums keep the total"
                 (T.sumAll big, T.sumAll (T.sum 0 (T.sum 1 big)))
      val () = checkSame "add then subtract a broadcast row"
                 (big, T.sub' (T.add big (T.arange 20)) (T.arange 20))
      val () = checkSame "broadcastTo then sum"
                 (T.scale 40.0 (T.arange 20), T.sum 0 (T.broadcastTo [40,20] (T.arange 20)))
      val sq = T.tabulate [60,60] (fn [i,j] => real ((i + 2 * j) mod 5) | _ => 0.0)
      val () = checkSame "matmul 60x60 by the identity" (sq, T.matmul sq (T.eye 60))
      val () = checkSame "matmul 60x60 = einsum" (T.einsum "ij,jk->ik" [sq, sq], T.matmul sq sq)
    in () end

  (* ---------- pretty ---------- *)
  fun testPretty () =
    let
      val () = section "pretty"
      val () = checkString "pretty scalar" ("tensor(shape=[])\n3.50", T.pretty 2 (T.scalar 3.5))
      val () = checkString "pretty vector aligns cells"
                 ("tensor(shape=[3])\n[ 1.0, -2.5, 10.0]",
                  T.pretty 1 (T.fromList [3] [1.0,~2.5,10.0]))
      val () = checkString "pretty matrix"
                 ("tensor(shape=[2,3])\n[[1, 2, 3],\n [4, 5, 6]]", T.pretty 0 a23)
      val () = checkString "pretty matrix with negatives"
                 ("tensor(shape=[2,2])\n[[ -1.50,   2.00],\n [100.25,  -0.00]]",
                  T.pretty 2 (T.fromRows [[~1.5,2.0],[100.25,~0.001]]))
      val () = checkString "pretty rank 3 separates blocks"
                 ("tensor(shape=[2,2,2])\n[[[0, 1],\n  [2, 3]],\n\n [[4, 5],\n  [6, 7]]]",
                  T.pretty 0 (iota [2,2,2]))
      val () = checkString "pretty rank 4"
                 ("tensor(shape=[1,2,1,2])\n[[[[0, 1]],\n\n  [[2, 3]]]]",
                  T.pretty 0 (iota [1,2,1,2]))
      val () = checkString "pretty empty vector" ("tensor(shape=[0])\n[]", T.pretty 2 (T.zeros [0]))
      val () = checkString "pretty empty rows" ("tensor(shape=[2,0])\n[[],\n []]", T.pretty 2 (T.zeros [2,0]))
      val () = checkString "pretty 8 items is not truncated"
                 ("tensor(shape=[8])\n[0, 1, 2, 3, 4, 5, 6, 7]", T.pretty 0 (T.arange 8))
      val () = checkString "pretty 9 items is truncated"
                 ("tensor(shape=[9])\n[0, 1, 2, ..., 6, 7, 8]", T.pretty 0 (T.arange 9))
      val () = checkString "pretty width ignores hidden cells"
                 ("tensor(shape=[12])\n[ 0,  1,  2, ...,  9, 10, 11]", T.pretty 0 (T.arange 12))
      val () = checkString "pretty truncates rows"
                 ("tensor(shape=[9,2])\n[[ 0,  1],\n [ 2,  3],\n [ 4,  5],\n ...,\n [12, 13],\n [14, 15],\n [16, 17]]",
                  T.pretty 0 (iota [9,2]))
      val () = checkString "pretty NaN and infinity"
                 ("tensor(shape=[3])\n[ nan,  inf, -inf]", T.pretty 1 (T.fromList [3] [nan, inf, ~inf]))
      val () = checkShapeError "pretty negative digits" (fn () => T.pretty (~1) a23)
    in () end

  (* ---------- traversal and comparison ---------- *)
  fun testTraversal () =
    let
      val () = section "mapi, foldl, app, strides"
      val () = checkTensor "mapi"
                 ([2,3], [1.0,12.0,23.0,104.0,115.0,126.0],
                  T.mapi (fn ([i,j], x) => x + real (100 * i + 10 * j) | (_, x) => x) a23)
      val () = checkTensor "mapi on a scalar" ([], [2.0], T.mapi (fn (idx, x) => x + real (length idx) + 1.0) (T.scalar 1.0))
      val () = checkSame "mapi index agrees with sub"
                 (T.zeros [2,3,4], T.mapi (fn (idx, x) => x - T.sub t234 idx) t234)
      val () = checkReal "foldl sum" (21.0, T.foldl (op +) 0.0 a23)
      val () = checkInt "foldl count" (24, T.foldl (fn (_, n) => n + 1) 0 t234)
      val () = checkString "foldl is row-major"
                 ("123456", T.foldl (fn (x, s) => s ^ T.fmtReal 0 x) "" a23)
      val () = checkInt "foldl on empty" (7, T.foldl (fn (_, n) => n + 1) 7 (T.zeros [0,3]))
      val seen = ref ""
      val () = T.app (fn x => seen := !seen ^ T.fmtReal 0 x) a23
      val () = checkString "app is row-major" ("123456", !seen)
      val () = checkIntList "strides" ([20,5,1], T.strides (T.zeros [3,4,5]))
      val () = checkIntList "strides of a vector" ([1], T.strides v3)
      val () = checkIntList "strides of a scalar" ([], T.strides (T.scalar 1.0))
      val () = checkReal "strides locate an element"
                 (T.sub t234 [1,2,3],
                  List.nth (T.toList t234,
                            ListPair.foldl (fn (s, i, acc) => acc + s * i) 0 (T.strides t234, [1,2,3])))

      val () = section "equal, relEq"
      val () = checkBool "equal same" (true, T.equal a23 (T.fromRows [[1.0,2.0,3.0],[4.0,5.0,6.0]]))
      val () = checkBool "equal different shape" (false, T.equal a23 (T.flatten a23))
      val () = checkBool "equal different value" (false, T.equal a23 (T.addScalar 1E~12 a23))
      val () = checkBool "equal NaN differs from itself" (false, T.equal (T.scalar nan) (T.scalar nan))
      val () = checkBool "equal 0.0 and ~0.0" (true, T.equal (T.scalar 0.0) (T.scalar (~0.0)))
      val () = checkBool "equal empties" (true, T.equal (T.zeros [0,2]) (T.zeros [0,2]))
      val () = checkBool "equal empties of different shape" (false, T.equal (T.zeros [0,2]) (T.zeros [2,0]))
      val big1 = T.fromList [2] [1E6, 1.0]
      val big2 = T.fromList [2] [1E6 + 1.0, 1.0]
      val () = checkBool "relEq large values" (true, T.relEq 1E~5 big1 big2)
      val () = checkBool "approxEq rejects the same pair" (false, T.approxEq 1E~5 big1 big2)
      val () = checkBool "relEq tight tolerance" (false, T.relEq 1E~7 big1 big2)
      val () = checkBool "relEq tiny values are not absolutely close"
                 (false, T.relEq 1E~3 (T.scalar 1E~10) (T.scalar 2E~10))
      val () = checkBool "relEq zero against non-zero" (false, T.relEq 0.5 (T.scalar 0.0) (T.scalar 1E~300))
      val () = checkBool "relEq equal infinities" (true, T.relEq 1E~9 (T.scalar inf) (T.scalar inf))
      val () = checkBool "relEq NaN" (false, T.relEq 1E~9 (T.scalar nan) (T.scalar nan))
      val () = checkBool "relEq different shape" (false, T.relEq 1.0 a23 (T.flatten a23))
      val () = checkBool "relEq zero tolerance on equal tensors" (true, T.relEq 0.0 a23 a23)
    in () end

  (* ---------- laws over the original API ---------- *)
  fun testLaws () =
    let
      val () = section "laws: permute and transpose"
      fun inverse p = List.tabulate (length p, fn i =>
                        let fun find (k, x :: xs) = if x = i then k else find (k + 1, xs)
                              | find (_, []) = ~1
                        in find (0, p) end)
      val g = gen [2,3,4] 3
      val perms = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]]
      val () = List.app
                 (fn p =>
                    (checkSame ("permute " ^ ints p ^ " then its inverse")
                               (g, T.permute (inverse p) (T.permute p g));
                     checkSame ("permute " ^ ints p ^ " against sub")
                               (fromFn (List.map (fn a => List.nth ([2,3,4], a)) p)
                                       (fn idx => T.sub g (List.map (fn a => List.nth (idx, a)) (inverse p))),
                                T.permute p g)))
                 perms
      val g4 = gen [2,3,1,4] 4
      val () = checkSame "permute rank 4 then its inverse"
                 (g4, T.permute (inverse [3,1,0,2]) (T.permute [3,1,0,2] g4))
      val () = List.app
                 (fn s => checkSame ("transpose twice, shape " ^ ints s)
                                    (gen s 5, T.transpose (T.transpose (gen s 5))))
                 [[], [5], [2,3], [2,3,4], [2,1,3,2]]
      val () = checkSame "transpose against sub"
                 (fromFn [4,3,2] (fn [k,j,i] => T.sub g [i,j,k] | _ => 0.0), T.transpose g)

      val () = section "laws: sums"
      (* sum a (permute p t) = permute p' (sum (nth p a) t), where p' is p
         without entry a, renumbered over the remaining axes *)
      val () = List.app
                 (fn p =>
                    List.app
                      (fn a =>
                         let
                           val removed = List.nth (p, a)
                           val p' = List.map (fn x => if x > removed then x - 1 else x)
                                             (List.take (p, a) @ List.drop (p, a + 1))
                         in
                           checkSame ("sum " ^ Int.toString a ^ " of permute " ^ ints p)
                                     (T.permute p' (T.sum removed g), T.sum a (T.permute p g))
                         end)
                      [0,1,2])
                 perms
      val () = List.app
                 (fn a => (checkReal ("sumAll (sum " ^ Int.toString a ^ ") = sumAll") (T.sumAll g, T.sumAll (T.sum a g));
                           checkSame ("sum " ^ Int.toString a ^ " against sub")
                             (fromFn (List.take ([2,3,4], a) @ List.drop ([2,3,4], a + 1))
                                (fn idx => List.foldl (op +) 0.0
                                   (List.tabulate (List.nth ([2,3,4], a), fn j =>
                                      T.sub g (List.take (idx, a) @ [j] @ List.drop (idx, a))))),
                              T.sum a g);
                           checkSame ("mean " ^ Int.toString a ^ " = sum / n")
                             (T.map (fn x => x / real (List.nth ([2,3,4], a))) (T.sum a g), T.mean a g)))
                 [0,1,2]

      val () = section "laws: einsum"
      val x = gen [3,4] 6
      val y = gen [4,5] 7
      val sqm = gen [4,4] 8
      val u = gen [3] 9
      val w = gen [5] 10
      val () = checkSame "einsum ij,jk->ik = matmul" (T.matmul x y, T.einsum "ij,jk->ik" [x, y])
      val () = checkSame "einsum ij->ji = transpose" (T.transpose x, T.einsum "ij->ji" [x])
      val () = checkReal "einsum ii-> = diagonal sum"
                 (List.foldl (op +) 0.0 (List.tabulate (4, fn i => T.sub sqm [i,i])),
                  T.sub (T.einsum "ii->" [sqm]) [])
      val () = checkSame "einsum i,j->ij = broadcast mul"
                 (T.mul (T.reshape [3,1] u) (T.reshape [1,5] w), T.einsum "i,j->ij" [u, w])
      val () = checkSame "einsum ijk->kji = transpose" (T.transpose g, T.einsum "ijk->kji" [g])
      val () = checkSame "einsum ijk->ik = sum 1" (T.sum 1 g, T.einsum "ijk->ik" [g])
      val () = checkSame "einsum ij,j->i = matmul with a vector" (T.matmul y w, T.einsum "ij,j->i" [y, w])

      val () = section "laws: broadcasting"
      (* brute force: pad both index lists on the left, and read a size-1 axis at 0 *)
      fun bshape (s1, s2) =
        let
          val n = Int.max (length s1, length s2)
          fun padTo s = List.tabulate (n - length s, fn _ => 1) @ s
        in ListPair.map Int.max (padTo s1, padTo s2) end
      fun pick (s, idx) =
        let val own = List.drop (idx, length idx - length s)
        in ListPair.map (fn (d, i) => if d = 1 then 0 else i) (s, own) end
      val cases =
        [([3],[3]), ([3],[1]), ([1],[3]), ([2,3],[3]), ([2,1],[1,3]), ([2,3],[2,1]),
         ([4],[2,3,4]), ([2,1,4],[3,1]), ([2,3,4],[2,3,4]), ([1,3,1],[2,1,4]),
         ([2,1,3,1],[4,1,5]), ([1,1,1,2],[3,2,1,1]), ([],[2,3]), ([2,3],[]), ([1,1],[2,1,2])]
      val () = List.app
                 (fn (s1, s2) =>
                    let
                      val p = gen s1 11 and q = gen s2 12
                      val bs = bshape (s1, s2)
                      val name = ints s1 ^ " with " ^ ints s2
                    in
                      checkSame ("map2 against sub, " ^ name)
                        (fromFn bs (fn idx => T.sub p (pick (s1, idx)) * 3.0 - T.sub q (pick (s2, idx))),
                         T.map2 (fn (a, b) => a * 3.0 - b) p q);
                      checkSame ("broadcastTo against sub, " ^ name)
                        (fromFn bs (fn idx => T.sub p (pick (s1, idx))), T.broadcastTo bs p);
                      checkSame ("broadcastTo is idempotent, " ^ name)
                        (T.broadcastTo bs p, T.broadcastTo bs (T.broadcastTo bs p))
                    end)
                 cases
    in () end

  (* ---------- review round: signed zeros, specials, pinned contracts ---------- *)

  (* a list of reals as bit-exact text: the sign is shown for zeros too, and
     every NaN is "nan" *)
  fun bitsOf (x : real) =
    if Real.isNan x then "nan"
    else if not (Real.isFinite x) then (if x > 0.0 then "+inf" else "-inf")
    else (if Real.signBit x then "-" else "+")
         ^ Real.fmt (StringCvt.FIX (SOME 3)) (Real.abs x)
  fun bitsList t = String.concatWith " " (List.map bitsOf (T.toList t))
  fun checkBits name (expected, t) = checkString name (expected, bitsList t)
  fun raisesSize f = (ignore (f ()); false) handle Size => true | _ => false
  val nz = ~0.0

  fun testSignedZero () =
    let
      val () = section "pretty is the same text under both compilers"
      val () = checkString "pretty negative zero, 1 digit"
                 ("tensor(shape=[2])\n[-0.0, -0.0]", T.pretty 1 (T.neg (T.zeros [2])))
      val x = T.fromList [3] [~2.0,0.0,3.0]
      val () = checkString "pretty masked product keeps -0.0"
                 ("tensor(shape=[3])\n[-0.0,  0.0,  3.0]",
                  T.pretty 1 (T.mul (T.gt x (T.scalar 0.0)) x))
      val () = checkString "pretty relu keeps -0.0"
                 ("tensor(shape=[3])\n[ 0.0, -0.0,  3.0]",
                  T.pretty 1 (T.relu (T.fromList [3] [~2.0,nz,3.0])))
      val () = checkString "pretty negative zero, 0 digits"
                 ("tensor(shape=[2])\n[-0,  0]", T.pretty 0 (T.fromList [2] [nz,0.0]))
      val () = checkString "pretty negative zero scalar" ("tensor(shape=[])\n-0.00", T.pretty 2 (T.scalar nz))
      val () = checkString "pretty rounds to -0.00"
                 ("tensor(shape=[2])\n[-0.00,  0.00]", T.pretty 2 (T.fromList [2] [~0.001,0.001]))
      val () = checkString "pretty NaN of either sign"
                 ("tensor(shape=[4])\n[ nan,  nan,  inf, -inf]",
                  T.pretty 3 (T.fromList [4] [nan, ~nan, inf, ~inf]))
      val () = checkString "pretty -0.0 sets the column width"
                 ("tensor(shape=[2,2])\n[[-0.0,  1.0],\n [ 2.0,  3.0]]",
                  T.pretty 1 (T.fromList [2,2] [nz,1.0,2.0,3.0]))
      val () = checkShapeError "pretty negative digits on an empty tensor"
                 (fn () => T.pretty (~1) (T.zeros [0]))
      val () = checkShapeError "pretty negative digits on a scalar"
                 (fn () => T.pretty (~3) (T.scalar 1.0))
      val () = checkShapeError "pretty more than 200 digits" (fn () => T.pretty 201 (T.scalar 1.5))
      val () = checkShapeError "pretty more than 200 digits on an empty tensor"
                 (fn () => T.pretty 201 (T.zeros [0]))
      val () = checkInt "pretty 200 digits" (17 + 202, String.size (T.pretty 200 (T.scalar 1.5)))

      val () = section "fmtReal and toString keep their first-release exceptions"
      val () = check "fmtReal negative digits raises Size" (raisesSize (fn () => T.fmtReal (~1) 1.0))
      val () = check "fmtReal negative digits raises Size for NaN too"
                 (raisesSize (fn () => T.fmtReal (~5) nan))
      val () = check "toString negative digits raises Size" (raisesSize (fn () => T.toString (~1) a23))
      val () = checkString "toString negative digits on an empty tensor formats nothing"
                 ("tensor(shape=[0])\n[]", T.toString (~1) (T.zeros [0]))
      val () = checkString "toString NaN and infinities"
                 ("tensor(shape=[3])\n[nan, inf, -inf]", T.toString 1 (T.fromList [3] [nan, inf, ~inf]))

      val () = section "maximum, minimum, minAxis on a zero tie (IEEE 754-2019)"
      val pz = T.fromList [2] [0.0, nz] and zp = T.fromList [2] [nz, 0.0]
      val () = checkBits "maximum of 0.0 and ~0.0 is 0.0, either order" ("+0.000 +0.000", T.maximum pz zp)
      val () = checkBits "minimum of 0.0 and ~0.0 is ~0.0, either order" ("-0.000 -0.000", T.minimum pz zp)
      val () = checkBits "maximum of two ~0.0" ("-0.000", T.maximum (T.scalar nz) (T.scalar nz))
      val () = checkBits "minimum of two 0.0" ("+0.000", T.minimum (T.scalar 0.0) (T.scalar 0.0))
      val () = checkBits "maximum then reciprocal" ("+inf +inf", T.divide (T.scalar 1.0) (T.maximum pz zp))
      val () = checkBits "minimum then reciprocal" ("-inf -inf", T.divide (T.scalar 1.0) (T.minimum pz zp))
      val () = checkBits "minAxis zero tie, ~0.0 last" ("-0.000", T.minAxis 0 pz)
      val () = checkBits "minAxis zero tie, ~0.0 first" ("-0.000", T.minAxis 0 zp)
      val () = checkBits "minAxis zero tie per column" ("-0.000 -0.000",
                 T.minAxis 0 (T.fromList [3,2] [0.0,nz, nz,0.0, 0.0,0.0]))
      val () = checkBits "maximum ordinary values" ("+2.000 -1.000 +inf",
                 T.maximum (T.fromList [3] [2.0,~1.0,inf]) (T.fromList [3] [1.0,~3.0,~inf]))
      val () = checkBits "minimum ordinary values" ("+1.000 -3.000 -inf",
                 T.minimum (T.fromList [3] [2.0,~1.0,inf]) (T.fromList [3] [1.0,~3.0,~inf]))
      val an = T.fromList [4] [nan, 1.0, nan, nz] and bn = T.fromList [4] [2.0, nan, nan, nan]
      val () = checkBits "maximum skips NaN on either side" ("+2.000 +1.000 nan -0.000", T.maximum an bn)
      val () = checkBits "minimum skips NaN on either side" ("+2.000 +1.000 nan -0.000", T.minimum an bn)
      val () = checkBits "minimum skips NaN in the second operand"
                 ("+5.000", T.minimum (T.scalar 5.0) (T.scalar nan))
      val () = checkBits "minimum skips NaN in the first operand"
                 ("+5.000", T.minimum (T.scalar nan) (T.scalar 5.0))
      val () = checkBits "minAxis skips NaN" ("+1.000 +4.000",
                 T.minAxis 0 (T.fromList [3,2] [nan,4.0, 1.0,nan, 3.0,9.0]))

      val () = section "pow special cases (IEEE 754-2019 9.2.1)"
      val ones = T.fromList [2] [1.0, ~1.0]
      val () = checkBits "pow +inf on a base of 1 and ~1" ("+1.000 +1.000", T.pow inf ones)
      val () = checkBits "pow -inf on a base of 1 and ~1" ("+1.000 +1.000", T.pow (~inf) ones)
      val () = checkBits "pow NaN on a base of 1 is 1, on ~1 is NaN" ("+1.000 nan", T.pow nan ones)
      val sp = T.fromList [6] [nan, inf, ~inf, 0.0, nz, ~2.5]
      val () = checkBits "pow 0.0 is 1 for every base" ("+1.000 +1.000 +1.000 +1.000 +1.000 +1.000", T.pow 0.0 sp)
      val () = checkBits "pow ~0.0 is 1 for every base" ("+1.000 +1.000 +1.000 +1.000 +1.000 +1.000", T.pow nz sp)
      val mags = T.fromList [4] [0.5, ~0.5, 2.0, ~2.0]
      val () = checkBits "pow +inf by magnitude" ("+0.000 +0.000 +inf +inf", T.pow inf mags)
      val () = checkBits "pow -inf by magnitude" ("+inf +inf +0.000 +0.000", T.pow (~inf) mags)
      val () = checkBits "pow 3 keeps the sign" ("nan +inf -inf +0.000 -0.000 -15.625", T.pow 3.0 sp)
      val () = checkBits "pow 2 drops the sign" ("nan +inf +inf +0.000 +0.000 +6.250", T.pow 2.0 sp)
      val () = checkBits "pow ~1 of zeros is a signed infinity" ("+inf -inf", T.pow (~1.0) (T.fromList [2] [0.0, nz]))
      val () = checkBits "pow 0.5 of a negative is NaN" ("nan +3.000", T.pow 0.5 (T.fromList [2] [~4.0, 9.0]))
      val () = checkBits "pow NaN of an ordinary base is NaN" ("nan nan", T.pow nan (T.fromList [2] [2.0, 0.0]))
      val () = checkBits "pow 1 is the identity" ("+1.000 -1.000 +0.500 -0.000", T.pow 1.0 (T.fromList [4] [1.0,~1.0,0.5,nz]))
    in () end

  fun testReviewGaps () =
    let
      val () = section "contracts pinned after review"
      (* ties *)
      val tie = T.fromList [2,3] [1.0,1.0,3.0, 5.0,2.0,2.0]
      val () = checkIntList "argminAxis takes the first of a tie" ([0,1], T.argminAxis 1 tie)
      val () = checkIntList "argmaxAxis takes the first of a tie" ([0,1,0],
                 T.argmaxAxis 0 (T.fromList [2,3] [5.0,1.0,3.0, 5.0,2.0,3.0]))
      val () = checkIntList "argminAxis tie across rows" ([0,0,1],
                 T.argminAxis 0 (T.fromList [3,3] [1.0,2.0,9.0, 1.0,2.0,3.0, 1.0,2.0,3.0]))
      val () = checkInt "argminAll takes the first of a tie" (1, T.argminAll (T.fromList [4] [3.0,1.0,1.0,1.0]))
      (* linspace: 0.0 + 3 * (1.8 / 3) is not 1.8 in floating point *)
      val ls = T.linspace (0.0, 1.8, 4)
      val naive = 0.0 + 3.0 * ((1.8 - 0.0) / 3.0)
      val () = check "the computed last point would miss hi" (not (Real.== (naive, 1.8)))
      val () = check "linspace last element is exactly hi" (Real.== (1.8, T.sub ls [3]))
      val ls2 = T.linspace (0.1, 1.0, 7)
      val () = check "linspace last element is exactly hi (7 points)" (Real.== (1.0, T.sub ls2 [6]))
      (* relEq scales by the larger magnitude *)
      val () = checkBool "relEq uses max (|x|, |y|)" (true, T.relEq 0.5 (T.scalar 1.0) (T.scalar 1.8))
      val () = checkBool "relEq uses max (|x|, |y|), swapped" (true, T.relEq 0.5 (T.scalar 1.8) (T.scalar 1.0))
      val () = checkBool "relEq just outside" (false, T.relEq 0.4 (T.scalar 1.0) (T.scalar 1.8))
      (* pretty: the width comes from the cells that are shown *)
      val wide = T.tabulate [10] (fn [4] => 12345.0 | [i] => real i | _ => 0.0)
      val () = checkString "pretty width ignores a wide hidden cell"
                 ("tensor(shape=[10])\n[0, 1, 2, ..., 7, 8, 9]", T.pretty 0 wide)
      val wide2 = T.tabulate [9,2] (fn [4,1] => ~777.5 | [i,j] => real (i + j) | _ => 0.0)
      val () = checkString "pretty width ignores a wide hidden row"
                 ("tensor(shape=[9,2])\n[[0.0, 1.0],\n [1.0, 2.0],\n [2.0, 3.0],\n ...,\n [6.0, 7.0],\n [7.0, 8.0],\n [8.0, 9.0]]",
                  T.pretty 1 wide2)
      (* same element count, different shape *)
      val () = checkShapeError "concat off-axis sizes differ with equal product"
                 (fn () => T.concat 0 [T.zeros [1,2,3], T.zeros [1,3,2]])
      val () = checkShapeError "concat off-axis sizes differ with equal product, axis 1"
                 (fn () => T.concat 1 [T.zeros [2,1,6], T.zeros [3,1,4]])
      val () = checkShapeError "stack shapes differ with equal element count"
                 (fn () => T.stack 0 [T.zeros [2,3], T.zeros [3,2]])
      val () = checkShapeError "stack shapes differ with equal element count, last axis"
                 (fn () => T.stack ~1 [T.zeros [6], T.zeros [2,3]])
      val () = checkString "stack reports the mismatch itself" ("stack: shapes differ",
                 (ignore (T.stack 0 [T.zeros [2,3], T.zeros [3,2]]); "no exception")
                 handle T.Shape m => m)
      val () = checkShapeError "tensordot contracted sizes differ with equal product"
                 (fn () => T.tensordot 2 (T.zeros [4,2,3]) (T.zeros [3,2,5]))
      val () = checkShape "tensordot contracted sizes agree"
                 ([4,5], T.tensordot 2 (T.zeros [4,2,3]) (T.zeros [2,3,5]))

      val () = section "clip, softmax, cumsum edge cases"
      val c = T.fromList [3] [1.0,3.0,7.0]
      val () = checkBits "clip with lo > hi gives hi (NumPy)" ("+2.000 +2.000 +2.000", T.clip (5.0,2.0) c)
      val () = checkBits "clip with lo = hi" ("+3.000 +3.000 +3.000", T.clip (3.0,3.0) c)
      val () = checkBits "clip ordinary" ("+2.000 +3.000 +5.000", T.clip (2.0,5.0) c)
      val () = checkBits "clip keeps NaN and a zero inside the range" ("nan -0.000 +0.000 +1.000",
                 T.clip (0.0,1.0) (T.fromList [4] [nan, nz, ~3.0, inf]))
      val () = checkBits "clip with infinite bounds is the identity" ("-inf +inf -2.000",
                 T.clip (~inf,inf) (T.fromList [3] [~inf, inf, ~2.0]))
      val () = checkBits "clip with a NaN bound leaves that side open" ("-5.000 +2.000",
                 T.clip (nan,2.0) (T.fromList [2] [~5.0, 9.0]))
      val () = checkBits "softmax with one +inf" ("+1.000 +0.000 +0.000",
                 T.softmax 0 (T.fromList [3] [inf,0.0,1.0]))
      val () = checkBits "softmax with several +inf" ("+0.500 +0.000 +0.000 +0.500",
                 T.softmax 0 (T.fromList [4] [inf,~inf,1E300,inf]))
      val () = checkBits "softmax +inf lane next to an ordinary one" ("+0.000 +0.500 +1.000 +0.500",
                 T.softmax 0 (T.fromList [2,2] [3.0,1.0, inf,1.0]))
      val () = checkBits "softmax with +inf and NaN is all NaN" ("nan nan nan",
                 T.softmax 0 (T.fromList [3] [inf,nan,1.0]))
      val () = checkBits "softmax with NaN is all NaN" ("nan nan", T.softmax 0 (T.fromList [2] [nan,1.0]))
      val () = checkBits "softmax with -inf" ("+0.000 +1.000", T.softmax 0 (T.fromList [2] [~inf,0.0]))
      val () = checkBits "softmax of all -inf is NaN" ("nan nan", T.softmax 0 (T.fromList [2] [~inf,~inf]))
      val () = checkBits "softmax of huge finite values" ("+0.500 +0.500", T.softmax 0 (T.fromList [2] [1E308,1E308]))
      val () = checkBits "logSumExp with +inf" ("+inf", T.logSumExp 0 (T.fromList [3] [inf,0.0,~inf]))
      val () = checkBits "logSumExp of all -inf" ("-inf", T.logSumExp 0 (T.fromList [2] [~inf,~inf]))
      val () = checkBits "cumsum keeps a leading ~0.0" ("-0.000 -0.000 +1.000",
                 T.cumsum 0 (T.fromList [3] [nz,nz,1.0]))
      val () = checkBits "cumsum ~0.0 + 0.0" ("-0.000 +0.000", T.cumsum 0 (T.fromList [2] [nz,0.0]))
      val () = checkBits "cumsum along axis 0 keeps ~0.0" ("-0.000 +2.000 -0.000 +5.000",
                 T.cumsum 0 (T.fromList [2,2] [nz,2.0, nz,3.0]))
      val () = checkBits "cumprod keeps signed zeros" ("-0.000 -0.000 +0.000",
                 T.cumprod 0 (T.fromList [3] [nz,2.0,~1.0]))
      val () = checkBits "cumsum of NaN" ("+1.000 nan nan", T.cumsum 0 (T.fromList [3] [1.0,nan,2.0]))
      val () = checkShape "cumsum of an empty axis" ([2,0], T.cumsum 1 (T.zeros [2,0]))
      val () = checkShape "arange 0" ([0], T.arange 0)
      val () = checkShapeError "arange negative" (fn () => T.arange (~1))
    in () end

  fun run () =
    (reset (); runAll ();
     testFmt (); testGaps (); testSlicing (); testJoining (); testConstructors ();
     testReductions (); testElementwise (); testProducts (); testKernels ();
     testPretty (); testTraversal (); testLaws ();
     testSignedZero (); testReviewGaps ();
     Harness.run ())
end
