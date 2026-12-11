import Mathlib

/-!
# Entropy is the floor for lossless coding

The bounds study reports "ideal ECSQ": quantized levels charged at their
empirical entropy. This file proves that no prefix-free binary code (every
codeword decodable as soon as it ends, like the output of any practical
entropy coder applied symbol by symbol) has a smaller expected length than the
Shannon entropy of the symbols:

* `kraft`: a prefix-free set of binary words satisfies `∑ 2^(-|w|) ≤ 1`.
* `gibbs`: if `∑ qᵢ ≤ 1` then `∑ pᵢ (-log pᵢ) ≤ ∑ pᵢ (-log qᵢ)`.
* `entropy_le_expected_length`: `H(p) ≤ ∑ pᵢ |c i|` (bits) for every
  prefix-free code `c`.
-/

open Finset

namespace Sprung

/-- No word of `S` is a proper prefix of another. -/
def PrefixFree (S : Finset (List Bool)) : Prop :=
  ∀ u ∈ S, ∀ v ∈ S, u <+: v → u = v

private lemma eq_cons_of_head? {w : List Bool} {b : Bool} (h : w.head? = some b) :
    w = b :: w.tail := by
  cases w with
  | nil => simp at h
  | cons a t => simp at h; simp [h]

/-- Words of `S` starting with bit `b`: their Kraft sum is half that of their tails. -/
private lemma sum_head (S : Finset (List Bool)) (b : Bool) :
    ∑ w ∈ S.filter (fun w => w.head? = some b), (1 / 2 : ℝ) ^ w.length =
      (1 / 2) * ∑ w ∈ (S.filter (fun w => w.head? = some b)).image List.tail,
        (1 / 2 : ℝ) ^ w.length := by
  rw [sum_image, mul_sum]
  · apply sum_congr rfl
    intro w hw
    have hw' := eq_cons_of_head? (mem_filter.mp hw).2
    conv_lhs => rw [hw']
    rw [List.length_cons, pow_succ, mul_comm]
  · intro x hx y hy hxy
    rw [eq_cons_of_head? (mem_filter.mp hx).2, eq_cons_of_head? (mem_filter.mp hy).2, hxy]

private lemma tails_prefixFree {S : Finset (List Bool)} (hS : PrefixFree S) (b : Bool) :
    PrefixFree ((S.filter (fun w => w.head? = some b)).image List.tail) := by
  intro u hu v hv huv
  obtain ⟨u0, hu0, rfl⟩ := mem_image.mp hu
  obtain ⟨v0, hv0, rfl⟩ := mem_image.mp hv
  have hu1 := eq_cons_of_head? (mem_filter.mp hu0).2
  have hv1 := eq_cons_of_head? (mem_filter.mp hv0).2
  have hp : u0 <+: v0 := by
    rw [hu1, hv1]; exact (List.prefix_cons_inj b).mpr huv
  rw [hS u0 (mem_filter.mp hu0).1 v0 (mem_filter.mp hv0).1 hp]

/-- **Kraft's inequality** for prefix-free binary codes. -/
theorem kraft (S : Finset (List Bool)) (hS : PrefixFree S) :
    ∑ w ∈ S, (1 / 2 : ℝ) ^ w.length ≤ 1 := by
  -- Induct on a bound on the word lengths.
  suffices h : ∀ n : ℕ, ∀ S : Finset (List Bool), PrefixFree S →
      (∀ w ∈ S, w.length ≤ n) → ∑ w ∈ S, (1 / 2 : ℝ) ^ w.length ≤ 1 by
    exact h (S.sup List.length) S hS fun w hw => le_sup (f := List.length) hw
  intro n
  induction n with
  | zero =>
    intro S _ hlen
    have hsub : S ⊆ {[]} := by
      intro w hw
      simpa [List.length_eq_zero_iff] using hlen w hw
    calc ∑ w ∈ S, (1 / 2 : ℝ) ^ w.length ≤ ∑ w ∈ ({[]} : Finset (List Bool)), (1 / 2 : ℝ) ^ w.length :=
          sum_le_sum_of_subset_of_nonneg hsub fun _ _ _ => by positivity
      _ = 1 := by simp
  | succ n ih =>
    intro S hS hlen
    by_cases hnil : [] ∈ S
    · -- The empty word is a prefix of everything, so it is the only word.
      have : S = {[]} := by
        ext w
        constructor
        · intro hw; simp [(hS [] hnil w hw (List.nil_prefix)).symm]
        · intro hw; simp at hw; rw [hw]; exact hnil
      rw [this]; simp
    · -- Split by first bit; each half is a prefix-free set of shorter tails.
      have hsplit := sum_filter_add_sum_filter_not S (fun w => w.head? = some true)
        (fun w => (1 / 2 : ℝ) ^ w.length)
      have hnot : S.filter (fun w => ¬ w.head? = some true) =
          S.filter (fun w => w.head? = some false) := by
        apply filter_congr
        intro w hw
        cases w with
        | nil => exact absurd hw hnil
        | cons a t => cases a <;> simp
      rw [hnot, sum_head, sum_head] at hsplit
      have hb : ∀ b, ∑ w ∈ (S.filter (fun w => w.head? = some b)).image List.tail,
          (1 / 2 : ℝ) ^ w.length ≤ 1 := by
        intro b
        apply ih _ (tails_prefixFree hS b)
        intro w hw
        obtain ⟨w0, hw0, rfl⟩ := mem_image.mp hw
        have := hlen w0 (mem_filter.mp hw0).1
        rw [List.length_tail]
        omega
      rw [← hsplit]
      linarith [hb true, hb false]

/-- **Gibbs' inequality** (natural log), for sub-probability `q`. -/
theorem gibbs {ι : Type*} (I : Finset ι) (p q : ι → ℝ)
    (hp : ∀ i ∈ I, 0 ≤ p i) (hp1 : ∑ i ∈ I, p i = 1)
    (hq : ∀ i ∈ I, 0 < q i) (hq1 : ∑ i ∈ I, q i ≤ 1) :
    ∑ i ∈ I, -(p i) * Real.log (p i) ≤ ∑ i ∈ I, -(p i) * Real.log (q i) := by
  have hterm : ∀ i ∈ I, -(p i) * Real.log (p i) ≤
      -(p i) * Real.log (q i) + (q i - p i) := by
    intro i hi
    rcases (hp i hi).eq_or_lt with h0 | hpos
    · rw [← h0]; simp; exact (hq i hi).le
    · have := Real.log_le_sub_one_of_pos (div_pos (hq i hi) hpos)
      rw [Real.log_div (hq i hi).ne' hpos.ne'] at this
      have h2 : p i * (Real.log (q i) - Real.log (p i)) ≤ p i * (q i / p i - 1) :=
        mul_le_mul_of_nonneg_left this hpos.le
      have h3 : p i * (q i / p i - 1) = q i - p i := by field_simp
      rw [h3, mul_sub] at h2
      linarith
  have := sum_le_sum hterm
  rw [sum_add_distrib, sum_sub_distrib, hp1] at this
  linarith

/-- **Source coding bound.** For a probability distribution `p` on a finite
alphabet `I` and any prefix-free binary code `c` (distinct symbols get
codewords that are not prefixes of each other), the expected codeword length
is at least the entropy in bits. -/
theorem entropy_le_expected_length {ι : Type*} (I : Finset ι) (p : ι → ℝ)
    (c : ι → List Bool) (hp : ∀ i ∈ I, 0 ≤ p i) (hp1 : ∑ i ∈ I, p i = 1)
    (hpf : ∀ i ∈ I, ∀ j ∈ I, c i <+: c j → i = j) :
    ∑ i ∈ I, -(p i) * Real.logb 2 (p i) ≤ ∑ i ∈ I, p i * (c i).length := by
  have hinj : Set.InjOn c I := fun i hi j hj hij =>
    hpf i hi j hj (hij ▸ List.prefix_refl _)
  -- Kraft on the codeword set, transported to the alphabet.
  have hS : PrefixFree (I.image c) := by
    intro u hu v hv huv
    obtain ⟨i, hi, rfl⟩ := mem_image.mp hu
    obtain ⟨j, hj, rfl⟩ := mem_image.mp hv
    rw [hpf i hi j hj huv]
  have hk : ∑ i ∈ I, (1 / 2 : ℝ) ^ (c i).length ≤ 1 := by
    have := kraft _ hS
    rwa [sum_image fun i hi j hj h => hinj hi hj h] at this
  have hg := gibbs I p (fun i => (1 / 2 : ℝ) ^ (c i).length) hp hp1
    (fun i _ => by positivity) hk
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  -- -log(2^-ℓ) = ℓ log 2.
  have hq : ∀ i, -(p i) * Real.log ((1 / 2 : ℝ) ^ (c i).length) =
      p i * (c i).length * Real.log 2 := by
    intro i
    rw [Real.log_pow, one_div, Real.log_inv]
    ring
  simp only [hq] at hg
  rw [← sum_mul] at hg
  have : ∑ i ∈ I, -(p i) * Real.logb 2 (p i) = (∑ i ∈ I, -(p i) * Real.log (p i)) / Real.log 2 := by
    rw [sum_div]
    apply sum_congr rfl
    intro i _
    rw [Real.logb]
    ring
  rw [this, div_le_iff₀ hlog2]
  exact hg

end Sprung
