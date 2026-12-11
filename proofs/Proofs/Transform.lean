import Mathlib

/-!
# The decoder's integer inverse transform never overflows 32 bits

Model of `inverse8x8` in `crates/sprung/src/transform.rs`. Each of its two
stages computes, for every output, `∑ₖ M8[k][n] · x[k] + r` with a rounding
constant `r ∈ {64, 2048}` and inputs `x` that are already in the i16 range:
the first stage's inputs are dequantized coefficients (clamped to ±32767 by
`dequant`), the second stage's are first-stage outputs clipped to i16.

`stage_fits_i32` shows every such sum lies strictly inside the i32 range, for
all inputs, so the Rust code (which uses `i32`) can neither wrap nor panic.
-/

namespace Sprung

/-- sprung's 8x8 integer transform matrix (`M8` in the Rust code). -/
def M8 : Fin 8 → Fin 8 → ℤ :=
  ![![64, 64, 64, 64, 64, 64, 64, 64],
    ![89, 75, 50, 18, -18, -50, -75, -89],
    ![83, 36, -36, -83, -83, -36, 36, 83],
    ![75, -18, -89, -50, 50, 89, 18, -75],
    ![64, -64, -64, 64, 64, -64, -64, 64],
    ![50, -89, 18, 75, -75, -18, 89, -50],
    ![36, -83, 83, -36, -36, 83, -83, 36],
    ![18, -50, 75, -89, 89, -75, 50, -18]]

/-- Every column of `M8` has absolute sum at most 512 (the largest is 479). -/
theorem col_abs_sum_le (n : Fin 8) : ∑ k, |M8 k n| ≤ 512 := by
  fin_cases n <;> decide

/-- **No overflow.** For any i16-range inputs and either rounding constant,
each stage's accumulator stays within `[-2^31, 2^31 - 1]`. -/
theorem stage_fits_i32 (x : Fin 8 → ℤ) (hx : ∀ k, |x k| ≤ 32768) (n : Fin 8)
    (r : ℤ) (hr : 0 ≤ r ∧ r ≤ 2048) :
    -2 ^ 31 ≤ ∑ k, M8 k n * x k + r ∧ ∑ k, M8 k n * x k + r ≤ 2 ^ 31 - 1 := by
  have hbound : |∑ k, M8 k n * x k| ≤ 512 * 32768 := by
    calc |∑ k, M8 k n * x k| ≤ ∑ k, |M8 k n * x k| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ k, |M8 k n| * |x k| := by simp [abs_mul]
      _ ≤ ∑ k, |M8 k n| * 32768 :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hx k) (abs_nonneg _)
      _ = (∑ k, |M8 k n|) * 32768 := by rw [Finset.sum_mul]
      _ ≤ 512 * 32768 := by
          have := col_abs_sum_le n
          nlinarith
  have := abs_le.mp hbound
  constructor <;> norm_num at * <;> omega

/-- `M8` is *nearly* orthogonal, with explicit bounds: every row has squared
norm between 32740 and 32768 (`= 64² · 8`), and distinct rows have dot
product at most 50 in magnitude (0.15% of the norm; the pairs (1,3), (1,5),
(3,7), (5,7) are not exactly orthogonal). This bounds how far the encoder's
float forward transform (basis `M8 / (64√8)`) is from inverting the integer
inverse. An earlier draft claimed exact orthogonality; Lean refuted it. -/
theorem rows_nearly_orthogonal (a b : Fin 8) :
    (a = b → 32740 ≤ ∑ k, M8 a k * M8 b k ∧ ∑ k, M8 a k * M8 b k ≤ 32768) ∧
    (a ≠ b → |∑ k, M8 a k * M8 b k| ≤ 50) := by
  fin_cases a <;> fin_cases b <;> decide

end Sprung
