import Mathlib

/-!
# Reverse water-filling is optimal

The rate bounds in `docs/bounds.md` split a source into independent components
(transform coefficients). Component `i` has variance `s i`; at distortion
`d i` it costs `rG (s i) (d i) = max 0 (½ log (s i / d i))` nats, the
rate–distortion function of a Gaussian of that variance.

*Assumption, not proved here:* that this is the Gaussian R(D), and that a
Gaussian has the largest R(D) among sources of equal variance. Both are
classical (Shannon; Cover & Thomas, Thm 10.3.2 and 10.3.3) but need continuous
mutual information, which Mathlib does not have yet. This file proves the
part the bound computation actually performs: the allocation of a total
distortion budget across components.

**Theorem** (`waterfill_optimal`). For any water level `θ > 0`, giving each
component the distortion `min θ (s i)` minimizes the total rate among all
allocations that use no more total distortion.

The same theorem with entropy powers in place of variances is the Shannon
lower bound allocation (`slb` in `bounds.rs`).
-/

open Finset

namespace Sprung

/-- Rate (nats) of a Gaussian component with variance `s` at distortion `d`. -/
noncomputable def rG (s d : ℝ) : ℝ := max 0 ((1 / 2) * Real.log (s / d))

/-- Supporting-line inequality: the rate at any distortion `d` is at least the
rate at the water-filling point plus the slope `1/(2θ)` times the saved
distortion. -/
theorem rG_support {s θ d : ℝ} (hs : 0 < s) (hθ : 0 < θ) (hd : 0 < d) :
    rG s (min θ s) + (min θ s - d) / (2 * θ) ≤ rG s d := by
  unfold rG
  rcases le_total θ s with h | h
  · -- Below the water level: the component is coded at distortion θ.
    rw [min_eq_left h]
    have hlog : Real.log (s / d) = Real.log (s / θ) + Real.log (θ / d) := by
      rw [← Real.log_mul (by positivity) (by positivity)]
      congr 1
      field_simp
    have hkey : 1 - d / θ ≤ Real.log (θ / d) := by
      have := Real.one_sub_inv_le_log_of_pos (x := θ / d) (by positivity)
      simpa [inv_div] using this
    have h0 : 0 ≤ (1 / 2) * Real.log (s / θ) := by
      have : 1 ≤ s / θ := (one_le_div hθ).mpr h
      have := Real.log_nonneg this
      linarith
    rw [max_eq_right h0]
    have hfrac : (θ - d) / (2 * θ) = (1 / 2) * (1 - d / θ) := by
      field_simp
    calc (1 / 2) * Real.log (s / θ) + (θ - d) / (2 * θ)
        ≤ (1 / 2) * Real.log (s / d) := by rw [hfrac, hlog]; linarith
      _ ≤ max 0 ((1 / 2) * Real.log (s / d)) := le_max_right _ _
  · -- Above the water level: the component gets zero rate (distortion s).
    rw [min_eq_right h, div_self hs.ne', Real.log_one, mul_zero, max_self, zero_add]
    rcases le_total s d with hsd | hsd
    · -- Spending more distortion than the variance: left side ≤ 0.
      have : (s - d) / (2 * θ) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)
      exact this.trans (le_max_left _ _)
    · have hkey : 1 - d / s ≤ Real.log (s / d) := by
        have := Real.one_sub_inv_le_log_of_pos (x := s / d) (by positivity)
        simpa [inv_div] using this
      have hslope : (s - d) / (2 * θ) ≤ (s - d) / (2 * s) :=
        div_le_div_of_nonneg_left (by linarith) (by positivity) (by linarith)
      have hfrac : (s - d) / (2 * s) = (1 / 2) * (1 - d / s) := by
        field_simp
      calc (s - d) / (2 * θ) ≤ (1 / 2) * (1 - d / s) := hfrac ▸ hslope
        _ ≤ (1 / 2) * Real.log (s / d) := by linarith
        _ ≤ max 0 ((1 / 2) * Real.log (s / d)) := le_max_right _ _

/-- **Reverse water-filling is optimal.** Among all positive distortion
allocations `d` whose total does not exceed the water-filling total
`∑ min θ (s i)`, none has a smaller total rate than water-filling. -/
theorem waterfill_optimal {ι : Type*} (I : Finset ι) (s d : ι → ℝ) {θ : ℝ}
    (hs : ∀ i ∈ I, 0 < s i) (hθ : 0 < θ) (hd : ∀ i ∈ I, 0 < d i)
    (hbudget : ∑ i ∈ I, d i ≤ ∑ i ∈ I, min θ (s i)) :
    ∑ i ∈ I, rG (s i) (min θ (s i)) ≤ ∑ i ∈ I, rG (s i) (d i) := by
  have hsum : ∑ i ∈ I, (rG (s i) (min θ (s i)) + (min θ (s i) - d i) / (2 * θ))
      ≤ ∑ i ∈ I, rG (s i) (d i) :=
    sum_le_sum fun i hi => rG_support (hs i hi) hθ (hd i hi)
  have hslack : 0 ≤ ∑ i ∈ I, (min θ (s i) - d i) / (2 * θ) := by
    rw [← sum_div, sum_sub_distrib]
    exact div_nonneg (by linarith) (by positivity)
  rw [sum_add_distrib] at hsum
  linarith

/-- The water level for any achievable budget exists: for `0 < D ≤ ∑ s i`
there is `θ > 0` with `∑ min θ (s i) = D`. Together with `waterfill_optimal`,
water-filling at that level solves the allocation problem the bound
computation bisects for. -/
theorem waterlevel_exists {ι : Type*} (I : Finset ι) (s : ι → ℝ)
    (hs : ∀ i ∈ I, 0 < s i) {D : ℝ} (hD : 0 < D) (hDle : D ≤ ∑ i ∈ I, s i) :
    ∃ θ > 0, ∑ i ∈ I, min θ (s i) = D := by
  set M := ∑ i ∈ I, s i
  have hI : I.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    simp [M, h] at hDle
    linarith
  have hM : 0 < M := sum_pos hs hI
  -- f(θ) = ∑ min θ sᵢ is continuous, f(D / card) ≤ D, and f(M) = M ≥ D.
  set f : ℝ → ℝ := fun θ => ∑ i ∈ I, min θ (s i)
  have hcont : Continuous f := by
    simp only [f]
    fun_prop
  set a := D / I.card
  have hcard : (0 : ℝ) < I.card := by exact_mod_cast hI.card_pos
  have ha : 0 < a := div_pos hD hcard
  have hfa : f a ≤ D := by
    calc f a ≤ ∑ _i ∈ I, a := sum_le_sum fun i _ => min_le_left _ _
      _ = D := by simp [a]; field_simp
  have hfM : D ≤ f M := by
    have : f M = M := by
      apply sum_congr rfl
      intro i hi
      exact min_eq_right (single_le_sum (fun j hj => (hs j hj).le) hi)
    rw [this]; exact hDle
  have haM : a ≤ M := by
    calc a ≤ D := div_le_self hD.le (by exact_mod_cast hI.card_pos)
      _ ≤ M := hDle
  obtain ⟨θ, ⟨hθa, _⟩, hθ⟩ :=
    intermediate_value_Icc haM hcont.continuousOn ⟨hfa, hfM⟩
  exact ⟨θ, lt_of_lt_of_le ha hθa, hθ⟩

end Sprung
