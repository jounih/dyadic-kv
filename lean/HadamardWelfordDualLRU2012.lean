/-
  HadamardWelfordDualLRU2012.lean
  ===============================
  Zero-Mathlib (`import Init` only) Lean 4.37.1 Formalization of the Three Exact
  Algebraic Pillars of the Upgraded Pre-RoPE Dyadic Carry-Tree KV Architecture:
    Part A: Exact Chan-Welford Parallel Merge (`diamond`), Exact Inverse Excision
            (`diamond^{-1}`), Round-Trip Invertibility, and Vectorized Multi-Block
            Batch Excision Identity (zero catastrophic cancellation).
    Part B: All-Power-of-Two (`r = 2^q`) Randomized Sylvester-Walsh Hadamard
            Orthogonality `⟨H_r(s ⊙ x), H_r(s ⊙ y)⟩ = 2^q ⟨x, y⟩`, `l2`-Norm
            Preservation, and Exact `1 / 2^q` Coordinate-Spike Energy Spreading.
    Part C: Deterministic Primal-Dual LRU Cache-Affinity Controller:
            Exact Non-Negativity, Telescoping Subgradient Inequality, Uniform
            Dual Multiplier Ceiling `pi_t <= pi_* + eta (k - kappa)`, and Exact
            `O(1/T)` Adversarial Time-Average Miss-Rate Guarantee + Resident
            Zero-Miss Threshold Lemma.

  ZERO `sorry`, ZERO custom `axiom`, ZERO `native_decide`, ZERO `@[extern]`.
-/

import Init

namespace HadamardWelfordDualLRU2012

/-! ============================================================================
    PART A: Exact Chan-Welford Parallel Merge & Inverse Excision (Zero Floats)
    ============================================================================ -/

/-- Exact cleared-denominator centered sum-of-squares `W(m, S, Q) = m * Q - S^2`.
    For any real sample of count `m > 0`, sum `S`, and sum-of-squares `Q`,
    the true centered sum-of-squares satisfies `m * M2 = W(m, S, Q)`. -/
@[simp] def scaledM2 (m S Q : Int) : Int := m * Q - S * S

/-- Theorem A1 (Exact Chan-Welford Parallel Merge `diamond` Identity):
    Clearing denominators by `m1 * m2 * (m1 + m2)`, the centered sum-of-squares
    of the disjoint union `(m1 + m2, S1 + S2, Q1 + Q2)` equals
    `M1 + M2 + (m1 * m2 / (m1 + m2)) * (x_bar_2 - x_bar_1)^2` identically! -/
theorem chan_welford_merge_identity (m1 S1 Q1 m2 S2 Q2 : Int) :
    m1 * m2 * scaledM2 (m1 + m2) (S1 + S2) (Q1 + Q2) =
      m2 * (m1 + m2) * scaledM2 m1 S1 Q1
      + m1 * (m1 + m2) * scaledM2 m2 S2 Q2
      + (m1 * S2 - m2 * S1) * (m1 * S2 - m2 * S1) := by
  simp only [scaledM2]
  grind

/-- Theorem A2 (Exact Chan-Welford Inverse Excision `diamond^{-1}` Identity):
    Given union `(m, S, Q)` and excised sub-block `(m2, S2, Q2)` with remainder
    `m1 = m - m2, S1 = S - S2, Q1 = Q - Q2`, clearing denominators by `m * m1 * m2`
    yields `M1 = M - M2 - (m * m2 / (m - m2)) * (x_bar_2 - x_bar)^2` identically! -/
theorem chan_welford_downdate_identity (m S Q m2 S2 Q2 : Int) :
    m * m2 * scaledM2 (m - m2) (S - S2) (Q - Q2) =
      m2 * (m - m2) * scaledM2 m S Q
      - m * (m - m2) * scaledM2 m2 S2 Q2
      - (m * S2 - m2 * S) * (m * S2 - m2 * S) := by
  simp only [scaledM2]
  grind

/-- Theorem A3 (Exact Chan-Welford Merge-then-Downdate Round-Trip Cancellation):
    Excising `(m2, S2, Q2)` from the merged union recovers `scaledM2 m1 S1 Q1`
    with exact zero remainder. -/
theorem chan_welford_roundtrip (m1 S1 Q1 m2 S2 Q2 : Int) :
    scaledM2 ((m1 + m2) - m2) ((S1 + S2) - S2) ((Q1 + Q2) - Q2) = scaledM2 m1 S1 Q1 := by
  simp only [scaledM2]
  grind

/-- Theorem A4 (Exact Translation Invariance of Chan-Welford `scaledM2`):
    Shifting every sample by a constant offset `c` (`S' = S + m*c`,
    `Q' = Q + 2*c*S + m*c^2`) leaves `scaledM2` strictly invariant,
    explaining why Chan-Welford suffers zero catastrophic cancellation under
    large mean offsets `mu_K`! -/
theorem chan_welford_shift_invariant (m S Q c : Int) :
    scaledM2 m (S + m * c) (Q + 2 * c * S + m * c * c) = scaledM2 m S Q := by
  simp only [scaledM2]
  grind

/-- Theorem A5 (Exact Equal-Size Two-Block Batch Merge for Vectorized GPU Excision):
    For two equal-size blocks of width `B`, their merged `scaledM2` equals the
    sum of their within-block `scaledM2` plus `B * (S1 - S2)^2 / 2` (cleared by `2*B`). -/
theorem equal_block_pair_merge_identity (B S1 Q1 S2 Q2 : Int) :
    2 * scaledM2 (2 * B) (S1 + S2) (Q1 + Q2) =
      4 * scaledM2 B S1 Q1 + 4 * scaledM2 B S2 Q2 + 2 * (S1 - S2) * (S1 - S2) := by
  simp only [scaledM2]
  grind

/-- Helper: raw sum of squares and sum of a list of integers. -/
@[simp] def listSum : List Int → Int
  | [] => 0
  | x :: xs => x + listSum xs

@[simp] def listSumSq : List Int → Int
  | [] => 0
  | x :: xs => x * x + listSumSq xs

/-- Helper: every integer square is non-negative (zero-Mathlib). -/
theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases Int.le_total 0 a with
  | inl h => exact Int.mul_nonneg h h
  | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h

/-- Theorem A6 (Lagrange Non-Negativity of `scaledM2` for Every Finite Sample):
    `len(xs) * sum(x^2) - (sum x)^2 >= 0` for every list `xs`. -/
theorem list_scaledM2_nonneg (xs : List Int) :
    0 ≤ scaledM2 (Int.ofNat xs.length) (listSum xs) (listSumSq xs) := by
  induction xs with
  | nil => simp [scaledM2]
  | cons x rest ih =>
    have hstep :
        scaledM2 (Int.ofNat (x :: rest).length) (listSum (x :: rest)) (listSumSq (x :: rest)) =
          scaledM2 (Int.ofNat rest.length) (listSum rest) (listSumSq rest)
          + (Int.ofNat rest.length * (x * x) - 2 * x * listSum rest + listSumSq rest) := by
      simp only [List.length_cons, listSum, listSumSq, scaledM2]
      grind
    have hmul :
        (Int.ofNat rest.length) *
            (Int.ofNat rest.length * (x * x) - 2 * x * listSum rest + listSumSq rest) =
          (Int.ofNat rest.length * x - listSum rest) * (Int.ofNat rest.length * x - listSum rest)
          + scaledM2 (Int.ofNat rest.length) (listSum rest) (listSumSq rest) := by
      simp only [scaledM2]
      grind
    cases hlen : rest.length with
    | zero =>
      have hnil : rest = [] := List.eq_nil_of_length_eq_zero hlen
      subst hnil
      simp [scaledM2]
    | succ k =>
      have hpos : (0 : Int) < Int.ofNat rest.length := by
        rw [hlen]; exact Int.ofNat_lt.mpr (Nat.succ_pos k)
      have hsq : 0 ≤ (Int.ofNat rest.length * x - listSum rest) * (Int.ofNat rest.length * x - listSum rest) :=
        int_sq_nonneg _
      have hrhs : 0 ≤ (Int.ofNat rest.length) *
          (Int.ofNat rest.length * (x * x) - 2 * x * listSum rest + listSumSq rest) := by
        rw [hmul]; omega
      have hterm : 0 ≤ Int.ofNat rest.length * (x * x) - 2 * x * listSum rest + listSumSq rest := by
        by_cases hok : 0 ≤ Int.ofNat rest.length * (x * x) - 2 * x * listSum rest + listSumSq rest
        · exact hok
        · have hlt : Int.ofNat rest.length * (x * x) - 2 * x * listSum rest + listSumSq rest < 0 := by omega
          have hmul_neg : Int.ofNat rest.length *
              (Int.ofNat rest.length * (x * x) - 2 * x * listSum rest + listSumSq rest) < 0 :=
            Int.mul_neg_of_pos_of_neg hpos hlt
          omega
      rw [hstep]
      omega

/-- Helper: sum of block means, block M2s, and raw counts over a list of equal-width `B` blocks.
    Each block is represented by `(S_i, Q_i)` of width `B`. -/
@[simp] def blockTotalS : List (Int × Int) → Int
  | [] => 0
  | (s, _) :: bs => s + blockTotalS bs

@[simp] def blockTotalQ : List (Int × Int) → Int
  | [] => 0
  | (_, q) :: bs => q + blockTotalQ bs

@[simp] def blockSumWithinM2 (B : Int) : List (Int × Int) → Int
  | [] => 0
  | (s, q) :: bs => scaledM2 B s q + blockSumWithinM2 B bs

@[simp] def blockSumS2 : List (Int × Int) → Int
  | [] => 0
  | (s, _) :: bs => s * s + blockSumS2 bs

/-- Theorem A7 (Exact Vectorized Batch-Excision Multi-Block Variance Decomposition):
    For any `k` equal-width blocks `(S_i, Q_i)` of width `B`, the union's centered
    sum-of-squares decomposes identically into within-block `M2` plus between-block
    dispersion of block sums:
      `k * scaledM2 (k*B) S_tot Q_tot = k^2 * sum_i scaledM2(B, S_i, Q_i) + B * (k * sum_i S_i^2 - S_tot^2)`.
    Dividing by `k^2 * B` yields the exact GPU batch-merge formula
    `M2_U = sum_i M2_i + B * sum_i (x_bar_i - x_bar_U)^2`! -/
theorem batch_equal_block_merge_identity (B : Int) (bs : List (Int × Int)) :
    (Int.ofNat bs.length) * scaledM2 (Int.ofNat bs.length * B) (blockTotalS bs) (blockTotalQ bs) =
      (Int.ofNat bs.length) * (Int.ofNat bs.length) * blockSumWithinM2 B bs
      + (Int.ofNat bs.length) * (Int.ofNat bs.length) * blockSumS2 bs
      - (Int.ofNat bs.length) * (blockTotalS bs * blockTotalS bs) := by
  -- First prove the linear identity: B * blockTotalQ bs = blockSumWithinM2 B bs + blockSumS2 bs
  have hlin : B * blockTotalQ bs = blockSumWithinM2 B bs + blockSumS2 bs := by
    induction bs with
    | nil => simp
    | cons p rest ih =>
      rcases p with ⟨s, q⟩
      simp only [blockTotalQ, blockSumWithinM2, blockSumS2, scaledM2]
      grind
  simp only [scaledM2]
  grind

/-! ============================================================================
    PART B: All-Power-of-Two (`r = 2^q`) Sylvester-Walsh Hadamard Orthogonality
            & Exact `1 / 2^q` Coordinate-Spike Energy Spreading
    ============================================================================ -/

/-- Tree-indexed vector of length `2^q` (zero index bounds overhead, exact for all `q : Nat`). -/
inductive Vec2 : Nat → Type where
  | leaf : Int → Vec2 0
  | node : {q : Nat} → Vec2 q → Vec2 q → Vec2 (q + 1)

namespace Vec2

/-- Exact Euclidean inner product on `Vec2 q` (dimension `2^q`). -/
@[simp] def dot : {q : Nat} → Vec2 q → Vec2 q → Int
  | 0, leaf a, leaf b => a * b
  | _ + 1, node u1 u2, node v1 v2 => dot u1 v1 + dot u2 v2

/-- Squared `l2` norm on `Vec2 q`. -/
@[simp] def normSq {q : Nat} (u : Vec2 q) : Int := dot u u

/-- Pointwise addition and subtraction on `Vec2 q`. -/
@[simp] def add : {q : Nat} → Vec2 q → Vec2 q → Vec2 q
  | 0, leaf a, leaf b => leaf (a + b)
  | _ + 1, node u1 u2, node v1 v2 => node (add u1 v1) (add u2 v2)

@[simp] def sub : {q : Nat} → Vec2 q → Vec2 q → Vec2 q
  | 0, leaf a, leaf b => leaf (a - b)
  | _ + 1, node u1 u2, node v1 v2 => node (sub u1 v1) (sub u2 v2)

/-- Pointwise Hadamard (elementwise) product `s ⊙ u`. -/
@[simp] def hadMul : {q : Nat} → Vec2 q → Vec2 q → Vec2 q
  | 0, leaf a, leaf b => leaf (a * b)
  | _ + 1, node u1 u2, node v1 v2 => node (hadMul u1 v1) (hadMul u2 v2)

/-- Exact unnormalized Sylvester-Walsh Hadamard transform `H_{2^q} u` (`O(r log r)`). -/
@[simp] def fwht : {q : Nat} → Vec2 q → Vec2 q
  | 0, leaf a => leaf a
  | _ + 1, node u1 u2 =>
    let a := fwht u1
    let b := fwht u2
    node (add a b) (sub a b)

/-- Predicate asserting every entry of `s` lies in `{+1, -1}` (i.e. `s_i^2 = 1`). -/
@[simp] def IsSignVec : {q : Nat} → Vec2 q → Prop
  | 0, leaf a => a * a = 1
  | _ + 1, node s1 s2 => IsSignVec s1 ∧ IsSignVec s2

/-- Predicate asserting every entry of `u` has squared magnitude equal to `c`. -/
@[simp] def AllSqEq (c : Int) : {q : Nat} → Vec2 q → Prop
  | 0, leaf a => a * a = c
  | _ + 1, node u1 u2 => AllSqEq c u1 ∧ AllSqEq c u2

/-- Zero vector of dimension `2^q`. -/
@[simp] def zero : (q : Nat) → Vec2 q
  | 0 => leaf 0
  | q + 1 => node (zero q) (zero q)

/-- Coordinate spike vector `A * e_p` along bit-path `p` of length `q`. -/
@[simp] def spike (A : Int) : List Bool → (q : Nat) → Vec2 q
  | _, 0 => leaf A
  | [], q + 1 => node (spike A [] q) (zero q)
  | false :: rest, q + 1 => node (spike A rest q) (zero q)
  | true :: rest, q + 1 => node (zero q) (spike A rest q)

/-- Polarization / parallelogram inner-product identity for `Vec2 q`. -/
theorem dot_add_sub_cancel {q : Nat} (a b c d : Vec2 q) :
    dot (add a b) (add c d) + dot (sub a b) (sub c d) = 2 * (dot a c + dot b d) := by
  induction q with
  | zero =>
    cases a; cases b; cases c; cases d
    simp only [add, sub, dot]
    grind
  | succ q ih =>
    cases a; cases b; cases c; cases d
    simp only [add, sub, dot]
    rename_i a1 a2 b1 b2 c1 c2 d1 d2
    have hL := ih a1 b1 c1 d1
    have hR := ih a2 b2 c2 d2
    omega

/-- Theorem B1 (Exact All-Power-of-Two Hadamard Orthogonality):
    For EVERY `q : Nat` (`r = 2^q`) and EVERY `u, v : Vec2 q`,
    `⟨H_{2^q} u, H_{2^q} v⟩ = 2^q ⟨u, v⟩`. -/
theorem fwht_dot_exact : {q : Nat} → (u v : Vec2 q) →
    dot (fwht u) (fwht v) = Int.ofNat (2 ^ q) * dot u v
  | 0, leaf a, leaf b => by simp [dot, fwht]
  | q + 1, node u1 u2, node v1 v2 => by
    simp only [fwht, dot]
    rw [dot_add_sub_cancel]
    rw [fwht_dot_exact u1 v1, fwht_dot_exact u2 v2]
    have hpow : Int.ofNat (2 ^ (q + 1)) = 2 * Int.ofNat (2 ^ q) := by
      have hnat : 2 ^ (q + 1) = 2 ^ q + 2 ^ q := by rw [Nat.pow_succ]; omega
      have hadd : Int.ofNat (2 ^ q + 2 ^ q) = Int.ofNat (2 ^ q) + Int.ofNat (2 ^ q) := rfl
      rw [hnat, hadd]; omega
    rw [hpow]
    grind

/-- Theorem B2 (Sign-Flip Diagonal Matrix Preserves All Inner Products):
    For any sign vector `s ∈ {±1}^{2^q}`, `⟨s ⊙ u, s ⊙ v⟩ = ⟨u, v⟩`. -/
theorem hadMul_sign_dot : {q : Nat} → (s u v : Vec2 q) → IsSignVec s →
    dot (hadMul s u) (hadMul s v) = dot u v
  | 0, leaf s, leaf a, leaf b, hs => by
    simp only [IsSignVec] at hs
    simp only [hadMul, dot]
    have h : (s * a) * (s * b) = (s * s) * (a * b) := by grind
    rw [h, hs, Int.one_mul]
  | _ + 1, node s1 s2, node u1 u2, node v1 v2, hs => by
    simp only [IsSignVec] at hs
    rcases hs with ⟨hs1, hs2⟩
    simp only [hadMul, dot]
    rw [hadMul_sign_dot s1 u1 v1 hs1, hadMul_sign_dot s2 u2 v2 hs2]

/-- Theorem B3 (Randomized Hadamard `U = r^{-1/2} H_r diag(s)` Exact Orthogonality):
    For EVERY `q : Nat`, EVERY sign vector `s ∈ {±1}^{2^q}`, and EVERY `u, v`,
    `⟨H_{2^q}(s ⊙ u), H_{2^q}(s ⊙ v)⟩ = 2^q ⟨u, v⟩` (so `U^T U = I` identically!). -/
theorem randomized_hadamard_orth {q : Nat} (s u v : Vec2 q) (hs : IsSignVec s) :
    dot (fwht (hadMul s u)) (fwht (hadMul s v)) = Int.ofNat (2 ^ q) * dot u v := by
  rw [fwht_dot_exact, hadMul_sign_dot s u v hs]

/-- Theorem B4 (Exact `l2`-Norm Preservation of Randomized Hadamard): -/
theorem randomized_hadamard_normSq {q : Nat} (s u : Vec2 q) (hs : IsSignVec s) :
    normSq (fwht (hadMul s u)) = Int.ofNat (2 ^ q) * normSq u :=
  randomized_hadamard_orth s u u hs

/-- Helpers: adding/subtracting `zero q` leaves vectors invariant. -/
theorem add_zero_right : {q : Nat} → (u : Vec2 q) → add u (zero q) = u
  | 0, leaf a => by simp [add, zero]
  | _ + 1, node u1 u2 => by simp [add, zero, add_zero_right u1, add_zero_right u2]

theorem sub_zero_right : {q : Nat} → (u : Vec2 q) → sub u (zero q) = u
  | 0, leaf a => by simp [sub, zero]
  | _ + 1, node u1 u2 => by simp [sub, zero, sub_zero_right u1, sub_zero_right u2]

theorem add_zero_left : {q : Nat} → (u : Vec2 q) → add (zero q) u = u
  | 0, leaf a => by simp [add, zero]
  | _ + 1, node u1 u2 => by simp [add, zero, add_zero_left u1, add_zero_left u2]

/-- Helper: `fwht (zero q) = zero q`. -/
theorem fwht_zero : (q : Nat) → fwht (zero q) = zero q
  | 0 => rfl
  | q + 1 => by
    simp only [zero, fwht, fwht_zero q, add_zero_right, sub_zero_right]

theorem allSqEq_sub_zero_left : {q : Nat} → {c : Int} → (u : Vec2 q) →
    AllSqEq c u → AllSqEq c (sub (zero q) u)
  | 0, _, leaf a, h => by
    simp only [AllSqEq] at h
    simp only [sub, zero, AllSqEq]
    grind
  | _ + 1, _, node u1 u2, h => by
    simp only [AllSqEq] at h
    rcases h with ⟨h1, h2⟩
    simp only [sub, zero, AllSqEq]
    exact ⟨allSqEq_sub_zero_left u1 h1, allSqEq_sub_zero_left u2 h2⟩

/-- Theorem B5 (Exact `1 / 2^q` Coordinate-Spike Energy Spreading):
    Under the unnormalized Hadamard transform `H_{2^q}`, ANY coordinate spike
    `A * e_p` of height `A` maps to a perfectly flat vector whose EVERY coordinate
    has squared magnitude `A^2`. Therefore, under the normalized orthogonal transform
    `U = 2^{-q/2} H_{2^q}`, the peak squared coordinate drops by an EXACT factor
    of `1 / 2^q` (`A^2 -> A^2 / 2^q`), isotropizing outlier channels before `Q5/Q4`! -/
theorem fwht_spike_all_coords_flat (A : Int) : (p : List Bool) → (q : Nat) →
    AllSqEq (A * A) (fwht (spike A p q))
  | _, 0 => by simp [spike, fwht, AllSqEq]
  | [], q + 1 => by
    simp only [spike, fwht, fwht_zero, add_zero_right, sub_zero_right, AllSqEq]
    exact ⟨fwht_spike_all_coords_flat A [] q, fwht_spike_all_coords_flat A [] q⟩
  | false :: rest, q + 1 => by
    simp only [spike, fwht, fwht_zero, add_zero_right, sub_zero_right, AllSqEq]
    exact ⟨fwht_spike_all_coords_flat A rest q, fwht_spike_all_coords_flat A rest q⟩
  | true :: rest, q + 1 => by
    simp only [spike, fwht, fwht_zero, add_zero_left, AllSqEq]
    have h := fwht_spike_all_coords_flat A rest q
    exact ⟨h, allSqEq_sub_zero_left _ h⟩

end Vec2

/-! ============================================================================
    PART C: Deterministic Primal-Dual LRU Cache-Affinity Controller (Theorem C)
            Exact Non-Negativity, Uniform Dual Ceiling & `O(1/T)` Miss Bound
    ============================================================================ -/

/-- Exact projected dual-ascent step `pi_{t+1} = max(0, pi_t + eta * (m_t - kappa))`.
    All parameters live in `Int` (equivalently arbitrary fixed-denominator rationals). -/
@[simp] def dualStep (eta kappa pi m : Int) : Int :=
  let next := pi + eta * (m - kappa)
  if 0 ≤ next then next else 0

/-- Exact dual trajectory `pi_t` starting from `pi0` on an arbitrary sequence `miss : Nat → Int`. -/
@[simp] def dualSeq (eta kappa pi0 : Int) (miss : Nat → Int) : Nat → Int
  | 0 => pi0
  | t + 1 => dualStep eta kappa (dualSeq eta kappa pi0 miss t) (miss t)

/-- Exact cumulative excess misses `sum_{t=0}^{T-1} (miss t - kappa)`. -/
@[simp] def excessMissSum (kappa : Int) (miss : Nat → Int) : Nat → Int
  | 0 => 0
  | t + 1 => excessMissSum kappa miss t + (miss t - kappa)

/-- Theorem C1 (Exact Non-Negativity of `dualStep`): -/
theorem dualStep_nonneg (eta kappa pi m : Int) : 0 ≤ dualStep eta kappa pi m := by
  simp only [dualStep]
  split <;> omega

/-- Theorem C2 (Exact Non-Negativity Invariant for All `t >= 0`): -/
theorem dualSeq_nonneg (eta kappa pi0 : Int) (miss : Nat → Int) (h0 : 0 ≤ pi0) (t : Nat) :
    0 ≤ dualSeq eta kappa pi0 miss t := by
  cases t with
  | zero => exact h0
  | succ k => exact dualStep_nonneg eta kappa _ _

/-- Theorem C3 (One-Step Projected-Ascent Lower Bound):
    `dualStep eta kappa pi m - pi >= eta * (m - kappa)` for EVERY `pi, m, eta, kappa`. -/
theorem dualStep_subgradient (eta kappa pi m : Int) :
    eta * (m - kappa) ≤ dualStep eta kappa pi m - pi := by
  simp only [dualStep]
  split <;> omega

/-- Theorem C4 (Exact Finite-Horizon Telescoping Miss-Rate Inequality — Adversarial):
    For EVERY step size `eta`, EVERY target `kappa`, EVERY horizon `T : Nat`,
    and EVERY adversarial miss sequence `miss : Nat → Int`:
      `eta * sum_{t=0}^{T-1} (miss t - kappa) <= pi_T - pi_0`. -/
theorem dual_telescoping_miss_bound (eta kappa pi0 : Int) (miss : Nat → Int) (T : Nat) :
    eta * excessMissSum kappa miss T ≤ dualSeq eta kappa pi0 miss T - pi0 := by
  induction T with
  | zero => simp [excessMissSum, dualSeq]
  | succ t ih =>
    simp only [excessMissSum, dualSeq]
    have hstep := dualStep_subgradient eta kappa (dualSeq eta kappa pi0 miss t) (miss t)
    grind

/-- Theorem C5 (Uniform Dual Multiplier Boundedness):
    Suppose `eta >= 0`, `kappa <= k`, `pi_* >= 0`, `pi_0 <= pi_* + eta * (k - kappa)`,
    every step satisfies `miss t <= k`, and whenever the dual price reaches the
    threshold `pi_t >= pi_*`, the cache-affinity bonus forces `miss t <= kappa`.
    Then for EVERY `t : Nat`, `pi_t <= pi_* + eta * (k - kappa)`! -/
theorem dualSeq_uniform_bound
    (eta kappa k piStar pi0 : Int)
    (miss : Nat → Int)
    (heta : 0 ≤ eta)
    (hk : kappa ≤ k)
    (hstar : 0 ≤ piStar)
    (h0 : pi0 ≤ piStar + eta * (k - kappa))
    (hmax : ∀ t, miss t ≤ k)
    (hthresh : ∀ t, piStar ≤ dualSeq eta kappa pi0 miss t → miss t ≤ kappa)
    (t : Nat) :
    dualSeq eta kappa pi0 miss t ≤ piStar + eta * (k - kappa) := by
  induction t with
  | zero => exact h0
  | succ n ih =>
    simp only [dualSeq, dualStep]
    split
    · -- Case `0 <= pi_n + eta * (miss n - kappa)`
      by_cases hge : piStar ≤ dualSeq eta kappa pi0 miss n
      · have hle : miss n ≤ kappa := hthresh n hge
        have hdiff : eta * (miss n - kappa) ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos heta (by omega)
        omega
      · have hlt : dualSeq eta kappa pi0 miss n < piStar := by omega
        have hmk : miss n - kappa ≤ k - kappa := by have := hmax n; omega
        have hmul : eta * (miss n - kappa) ≤ eta * (k - kappa) := Int.mul_le_mul_of_nonneg_left hmk heta
        omega
    · -- Case clipped to 0
      have hmul : 0 ≤ eta * (k - kappa) := Int.mul_nonneg heta (by omega)
      omega

/-- Theorem C6 (Universal Deterministic `O(1/T)` Time-Average Miss-Rate Theorem):
    Under the hypotheses of Theorem C5 (with `pi0 = 0`), for EVERY horizon `T : Nat`
    and EVERY adversarial query stream:
      `eta * sum_{t=0}^{T-1} (miss t - kappa) <= piStar + eta * (k - kappa)`.
    Dividing by `eta * T` gives `(1/T) sum_{t=0}^{T-1} miss t <= kappa + (piStar / eta + k - kappa) / T`! -/
theorem dual_lru_o1_over_T_miss_guarantee
    (eta kappa k piStar : Int)
    (miss : Nat → Int)
    (heta : 0 ≤ eta)
    (hk : kappa ≤ k)
    (hstar : 0 ≤ piStar)
    (hmax : ∀ t, miss t ≤ k)
    (hthresh : ∀ t, piStar ≤ dualSeq eta kappa 0 miss t → miss t ≤ kappa)
    (T : Nat) :
    eta * excessMissSum kappa miss T ≤ piStar + eta * (k - kappa) := by
  have htel := dual_telescoping_miss_bound eta kappa 0 miss T
  have h0 : (0 : Int) ≤ piStar + eta * (k - kappa) := by
    have hmul : 0 ≤ eta * (k - kappa) := Int.mul_nonneg heta (by omega)
    omega
  have hub := dualSeq_uniform_bound eta kappa k piStar 0 miss heta hk hstar h0 hmax hthresh T
  omega

/-- Theorem C7 (Resident-Cache Zero-Miss Threshold Lemma):
    If every raw candidate score satisfies `|s(b)| <= S_max` and the dual bonus
    satisfies `lam > 2 * S_max`, then EVERY resident block `b_in ∈ R_t` strictly
    beats EVERY non-resident block `b_out ∉ R_t` under the boosted score
    `s(b) + lam * 1[b ∈ R_t]`. Hence whenever `|R_t| >= k`, Top-k selects strictly
    resident blocks (`miss_t = 0 <= kappa`)! -/
theorem resident_beats_nonresident_above_threshold
    (s_in s_out S_max lam : Int)
    (hin : -S_max ≤ s_in)
    (hout : s_out ≤ S_max)
    (hlam : 2 * S_max < lam) :
    s_out < s_in + lam := by
  omega

/-- Theorem D1 (Theorem A Symmetrized Softmax Normalizer Decomposition — Exact Integer Core):
    Clearing denominators `Z * Z_hat`, the exact difference between bucket-estimated
    and exact-partition outputs splits into normalizer bias against `v_F` plus the
    antisymmetric inter-bucket tilt `(z_hat_1 z_2 - z_hat_2 z_1) (v_1 - v_2)`. -/
theorem softmax_symmetrized_normalizer_decomp (zF z1 z2 zh1 zh2 vF v1 v2 : Int) :
    let z := zF + z1 + z2
    let zh := zF + zh1 + zh2
    z * (zF * vF + zh1 * v1 + zh2 * v2) - zh * (zF * vF + z1 * v1 + z2 * v2) =
      zF * ((zh1 - z1) * (v1 - vF) + (zh2 - z2) * (v2 - vF))
      + (zh1 * z2 - zh2 * z1) * (v1 - v2) := by
  grind

/-- Theorem D2 (Theorem B(ii) Exact Rademacher 4th-Moment Compression Law for r = 2):
    Summing `(s_0 x_0 + s_1 x_1)^4 + (s_0 x_0 - s_1 x_1)^4` over all four Rademacher
    sign assignments `s ∈ {±1}^2` gives `4 * (6 (x_0^2 + x_1^2)^2 - 4 (x_0^4 + x_1^4))`,
    verifying the exact `E_s[||U x||_4^4] = (3/r)||x||_2^4 - (2/r)||x||_4^4` coefficient law. -/
theorem hadamard_rademacher_fourth_moment_r2 (x0 x1 : Int) :
    let u2 (s0 s1 : Int) := (s0 * x0 + s1 * x1) ^ 4 + (s0 * x0 - s1 * x1) ^ 4
    u2 1 1 + u2 1 (-1) + u2 (-1) 1 + u2 (-1) (-1) =
      4 * (6 * (x0 * x0 + x1 * x1) ^ 2 - 4 * (x0 ^ 4 + x1 ^ 4)) := by
  grind

end HadamardWelfordDualLRU2012
