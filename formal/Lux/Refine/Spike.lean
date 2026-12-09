import Lux.Rust.LuxVerifiedCore

/-!
R0-B spike: specifications of the Aeneas-extracted `Lux.Rust.spike_add_u64` / `spike_div_rem_u64`.

How the extracted code is handled:
- A Rust `fn(..) -> T` becomes `.. → Result T`; `ok` is success, `fail` a panic (overflow,
  division by zero), `div` divergence. `Option`/tuples stay Lean `Option`/`×`.
- `u64` is `Std.U64` (`UScalar .U64`); `x.val : Nat` is its value, `Std.U64.max = 2^64 - 1`.
  Every `+ - * / %` is itself a `Result` that fails out of range, hence the `do`/`←` chains.
- `f x ⦃ r => P r ⦄` says "`f x` is `ok r` and `P r`". `step*` discharges it with the `@[step]`
  specs of the Aeneas standard library; `scalar_tac` does not unfold `U64.rMax` (the value of
  `core.num.U64.MAX`), so `simp_all only [U64.rMax, UScalar.ofNatCore_val_eq]` comes first.
- `eq_ok_of_spec` turns such a triple into the plain equation `f x = ok r`.
-/

open Aeneas Aeneas.Std Result

namespace Lux.Refine.Spike

theorem eq_ok_of_spec {α : Type} {x : Result α} {P : α → Prop} (h : x ⦃ r => P r ⦄) :
    ∃ r, x = ok r ∧ P r := by
  cases x <;> simp_all

/-- Without overflow the extracted addition returns the exact sum. -/
theorem spike_add_u64_ok (a b : Std.U64) (h : a.val + b.val ≤ Std.U64.max) :
    ∃ c : Std.U64, Lux.Rust.spike_add_u64 a b = ok (some c) ∧ c.val = a.val + b.val := by
  have hs : Lux.Rust.spike_add_u64 a b ⦃ r => ∃ c : Std.U64, r = some c ∧ c.val = a.val + b.val ⦄ := by
    unfold Lux.Rust.spike_add_u64
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hr, c, rfl, hc⟩ := eq_ok_of_spec hs
  exact ⟨c, hr, hc⟩

/-- On overflow it returns `none` and does not panic. -/
theorem spike_add_u64_overflow (a b : Std.U64) (h : Std.U64.max < a.val + b.val) :
    Lux.Rust.spike_add_u64 a b = ok none := by
  have hs : Lux.Rust.spike_add_u64 a b ⦃ r => r = none ⦄ := by
    unfold Lux.Rust.spike_add_u64
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hr, rfl⟩ := eq_ok_of_spec hs
  exact hr

/-- With a non-zero divisor it returns the Euclidean quotient and remainder. -/
theorem spike_div_rem_u64_ok (n d : Std.U64) (h : d.val ≠ 0) :
    ∃ q m : Std.U64, Lux.Rust.spike_div_rem_u64 n d = ok (some (q, m)) ∧
      q.val = n.val / d.val ∧ m.val = n.val % d.val := by
  have hs : Lux.Rust.spike_div_rem_u64 n d
      ⦃ r => ∃ q m : Std.U64, r = some (q, m) ∧ q.val = n.val / d.val ∧ m.val = n.val % d.val ⦄ := by
    unfold Lux.Rust.spike_div_rem_u64
    step*
  obtain ⟨_, hr, q, m, rfl, hq, hm⟩ := eq_ok_of_spec hs
  exact ⟨q, m, hr, hq, hm⟩

/-- Division by zero returns `none` and does not panic. -/
theorem spike_div_rem_u64_zero (n d : Std.U64) (h : d.val = 0) :
    Lux.Rust.spike_div_rem_u64 n d = ok none := by
  have hs : Lux.Rust.spike_div_rem_u64 n d ⦃ r => r = none ⦄ := by
    unfold Lux.Rust.spike_div_rem_u64
    step*
  obtain ⟨_, hr, rfl⟩ := eq_ok_of_spec hs
  exact hr

end Lux.Refine.Spike
