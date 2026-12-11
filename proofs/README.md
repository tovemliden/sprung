# sprung proofs (Lean 4 + Mathlib)

Machine-checked proofs of the mathematical steps behind sprung's rate bounds
([docs/bounds.md](../docs/bounds.md)) and of decoder arithmetic safety.

| file | theorem | what it establishes |
|---|---|---|
| `Proofs/WaterFilling.lean` | `waterfill_optimal`, `waterlevel_exists` | Reverse water-filling is the optimal split of a distortion budget across independent Gaussian-rate components, and a water level exists for every achievable budget. |
| `Proofs/Entropy.lean` | `kraft`, `gibbs`, `entropy_le_expected_length` | Kraft's inequality for prefix-free binary codes; no such code has expected length below the Shannon entropy. |
| `Proofs/Transform.lean` | `stage_fits_i32`, `rows_nearly_orthogonal` | Both stages of the decoder's integer inverse transform stay within i32 for all i16-range inputs; the transform matrix is nearly orthogonal (row norms² 32740–32768, cross terms ≤ 50). |

All theorems depend only on Lean's standard axioms (`propext`,
`Classical.choice`, `Quot.sound`); there is no `sorry`.

**Assumed, not proved:** that `½ log(σ²/D)` is the rate–distortion function of
a Gaussian, and that a Gaussian has the largest R(D) among sources of equal
variance. Both are classical results (Cover & Thomas, Thm 10.3.2–10.3.3) but
need continuous mutual information, which Mathlib does not have yet.
`Transform.lean` models the Rust code's arithmetic; it does not verify the
Rust code itself.

A note on value: an earlier draft of `Transform.lean` claimed the matrix rows
were exactly orthogonal. Lean refuted it (rows 1/3, 1/5, 3/7 and 5/7 have dot
product ±50), and the theorem now states the true bounds.

## Building

```sh
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
cd proofs
lake exe cache get   # prebuilt Mathlib (several GB)
lake build
```
