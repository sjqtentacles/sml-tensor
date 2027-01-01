(* demo.sml - a deterministic walkthrough of sml-tensor.

   Every printed value is an exact result of +,-,*,/ over small integer-valued
   tensors (or an exact decimal), rendered through the forced-decimal `fmtReal`,
   so the output is byte-identical under MLton and Poly/ML. *)

structure T = Tensor

fun line s = print (s ^ "\n")

fun showMat name t =
  let
    val rows = T.toRows t
    val (r, c) = case T.shape t of [r, c] => (r, c) | _ => (0, 0)
  in
    line (name ^ " (" ^ Int.toString r ^ "x" ^ Int.toString c ^ "):");
    List.app
      (fn row =>
         line ("  [ " ^ String.concatWith " " (List.map (T.fmtReal 2) row) ^ " ]"))
      rows
  end

fun showVec name t =
  line (name ^ " = [" ^ String.concatWith ", " (List.map (T.fmtReal 2) (T.toList t)) ^ "]")

val a = T.fromRows [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
val b = T.fromRows [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

val () = showMat "A" a
val () = showMat "B" b
val () = line ""
val () = showMat "A @ B  (matmul)" (T.matmul a b)
val () = showMat "A^T    (transpose)" (T.transpose a)
val () = line ""

val () = showVec "sum A axis 0" (T.sum 0 a)
val () = showVec "sum A axis 1" (T.sum 1 a)
val () = showVec "mean A axis 0" (T.mean 0 a)
val () = line ("sum all A    = " ^ T.fmtReal 2 (T.sumAll a))
val () = line ("max all A    = " ^ T.fmtReal 2 (T.maxAll a))
val () = line ""

(* broadcasting: add a row vector to every row *)
val bias = T.fromList [3] [10.0, 20.0, 30.0]
val () = showMat "A + [10,20,30]  (broadcast)" (T.add a bias)
val () = line ""

(* einsum: batched dot of rows with themselves -> squared row norms *)
val () = showVec "einsum ij,ij->i (row sumsq)" (T.einsum "ij,ij->i" [a, a])
val () = line ("einsum ij,ij-> (sumsq of A) = "
               ^ T.fmtReal 2 (T.sub (T.einsum "ij,ij->" [a, a]) []))
val () = line ("Frobenius norm of [3,4] = " ^ T.fmtReal 4 (T.normFro (T.fromList [2] [3.0, 4.0])))
val () = line ""

(* ---- slicing, joining and rearranging ---- *)
val t = T.reshape [2, ~1, 4] (T.arange 24)          (* ~1 is inferred: [2,3,4] *)
val () = line ("reshape [2,~1,4] (arange 24) has shape ["
               ^ String.concatWith "," (List.map Int.toString (T.shape t)) ^ "]")
val () = line (T.pretty 0 t)
val () = line ""
val () = showMat "index 0 1 t  (second block)" (T.index 0 1 t)
val () = showMat "slice rows 0..1, every other column" (T.slice [(0, 2, 1), (0, 4, 2)] (T.index 0 0 t))
val () = showVec "take axis 0 [2,0,2] of [10,20,30]" (T.take 0 [2, 0, 2] bias)
val () = showMat "concat 0 [A, bias row]" (T.concat 0 [a, T.expandDims 0 bias])
val () = showMat "stack 1 [bias, bias]" (T.stack 1 [bias, bias])
val () = showMat "flip 1 A" (T.flip 1 a)
val () = showMat "roll 1 1 A" (T.roll 1 1 a)
val () = showMat "pad [(1,0),(0,1)] 0 A" (T.pad [(1, 0), (0, 1)] 0.0 a)
val () = showMat "tril 0 (A @ A^T + eye 2)" (T.tril 0 (T.add (T.matmul a (T.transpose a)) (T.eye 2)))
val () = line ""

(* ---- more reductions; negative axes count from the end ---- *)
val () = showVec "prod A axis ~1" (T.prod (~1) a)
val () = showVec "variance A axis 0" (T.variance 0 a)
val () = showMat "cumsum A axis 1" (T.cumsum 1 a)
val () = line ("argmaxAxis 1 of [[1,9,3],[7,7,2]] = ["
               ^ String.concatWith "," (List.map Int.toString
                   (T.argmaxAxis 1 (T.fromRows [[1.0, 9.0, 3.0], [7.0, 7.0, 2.0]]))) ^ "]")
val () = showVec "norm 2 along axis 1 of [[3,4],[5,12]]"
           (T.norm 2.0 1 (T.fromRows [[3.0, 4.0], [5.0, 12.0]]))
val () = line ""

(* ---- masks and activations ---- *)
val () = showMat "gt A 3  (mask)" (T.gt a (T.scalar 3.0))
val () = showMat "where' (gt A 3) A 0" (T.where' (T.gt a (T.scalar 3.0)) a (T.scalar 0.0))
val () = showMat "clip (2,5) A" (T.clip (2.0, 5.0) a)
val () = line ("softmax ~1 A:\n" ^ T.pretty 3 (T.softmax (~1) a))
val () = showVec "logSumExp 1 of [[1000,1000]] - 1000"
           (T.addScalar (~1000.0) (T.logSumExp 1 (T.fromRows [[1000.0, 1000.0]])))
val () = line ""

(* ---- products beyond rank 2 ---- *)
val batch = T.stack 0 [a, T.scale 2.0 a]              (* shape [2,2,3] *)
val () = line ("batched matmul [2,2,3] @ [3,2]:\n" ^ T.pretty 0 (T.matmul batch b))
val () = showMat "outer [1,2] [3,4,5]"
           (T.outer (T.fromList [2] [1.0, 2.0]) (T.fromList [3] [3.0, 4.0, 5.0]))
val () = showMat "kron (eye 2) [[1,2],[3,4]]"
           (T.kron (T.eye 2) (T.fromRows [[1.0, 2.0], [3.0, 4.0]]))
val () = line ("tensordot 2 A A (sum of squares) = "
               ^ T.fmtReal 2 (T.sub (T.tensordot 2 a a) []))
val () = line ("a long axis is abbreviated: " ^ T.pretty 1 (T.linspace (0.0, 1.0, 11)))
val () = line ""

(* ---- signed zeros and special values: the same text under both compilers ---- *)
val zs = T.fromList [2] [0.0, ~0.0] and sz = T.fromList [2] [~0.0, 0.0]
val () = line ("maximum [0,-0] [-0,0]: " ^ T.pretty 1 (T.maximum zs sz))
val () = line ("minimum [0,-0] [-0,0]: " ^ T.pretty 1 (T.minimum zs sz))
val () = line ("pow inf [1,-1,0.5,2]: "
               ^ T.pretty 1 (T.pow (1.0 / 0.0) (T.fromList [4] [1.0, ~1.0, 0.5, 2.0])))
val () = line ("softmax [inf,0,inf]: "
               ^ T.pretty 2 (T.softmax 0 (T.fromList [3] [1.0 / 0.0, 0.0, 1.0 / 0.0])))
val () = line ("clip (5,2) [1,3,7]: " ^ T.pretty 0 (T.clip (5.0, 2.0) (T.fromList [3] [1.0, 3.0, 7.0])))
