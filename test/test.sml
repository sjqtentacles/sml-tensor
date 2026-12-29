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

  fun run () = (reset (); runAll (); Harness.run ())
end
