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
