-- =============================================================================
-- Standalone Zero-Import Lean v4.37.1 Proof of:
--   1. Structurally-Recursive O(log e) Binary `powMod` (`powMod_eq`)
--   2. Fermat's Little Theorem (`fermat_little`, `fermat_pow_pred`)
--   3. Euler's Criterion Non-Residue Refutation (`euler_non_residue_refute`)
--   4. Pocklington's 1914 Primality Theorem (`isPrime_of_pocklington_prime`)
-- ZERO imports, ZERO extra axioms!
-- =============================================================================
set_option maxRecDepth 4096

/-- Structurally-recursive O(log e) binary modular exponentiation (reduces instantly in `decide`!). -/
def powModFuel (a e m : Nat) : Nat → Nat
  | 0 => 1 % m
  | f + 1 =>
    if e == 0 then 1 % m
    else
      let half := powModFuel a (e / 2) m f
      let sq := (half * half) % m
      if e % 2 == 0 then sq else (sq * (a % m)) % m

theorem powModFuel_eq (a m : Nat) :
    ∀ (fuel e : Nat), e < 2 ^ fuel → powModFuel a e m fuel = (a ^ e) % m
  | 0, e, he => by
      have h0 : e = 0 := by simp at he; omega
      subst h0; rfl
  | f + 1, e, he => by
      unfold powModFuel
      by_cases h0 : e = 0
      · subst h0; rfl
      · have hne : (e == 0) = false := by
          cases e with | zero => contradiction | succ _ => rfl
        simp only [hne, Bool.false_eq_true, ↓reduceIte]
        have hlt : e / 2 < 2 ^ f := by
          have : 2 ^ (f + 1) = 2 ^ f * 2 := Nat.pow_succ 2 f
          omega
        rw [powModFuel_eq a m f (e / 2) hlt]
        have hsq : ((a ^ (e / 2) % m) * (a ^ (e / 2) % m)) % m = (a ^ (e / 2 + e / 2)) % m := by
          rw [← Nat.mul_mod, ← Nat.pow_add]
        rw [hsq]
        by_cases hev : e % 2 = 0
        · have hbe : (e % 2 == 0) = true := beq_iff_eq.mpr hev
          simp only [hbe, ↓reduceIte]
          have heq : e / 2 + e / 2 = e := by omega
          rw [heq]
        · have hbe : (e % 2 == 0) = false := by
            cases h : (e % 2 == 0)
            · rfl
            · exact False.elim (hev (beq_iff_eq.mp h))
          simp only [hbe, Bool.false_eq_true, ↓reduceIte]
          rw [← Nat.mul_mod, ← Nat.pow_succ]
          have heq : (e / 2 + e / 2) + 1 = e := by omega
          change (a ^ ((e / 2 + e / 2) + 1)) % m = (a ^ e) % m
          rw [heq]

def powMod (a e m : Nat) : Nat := powModFuel a e m 64

theorem powMod_eq {a e m : Nat} (he : e < 2 ^ 64) : powMod a e m = (a ^ e) % m :=
  powModFuel_eq a m 64 e he

/-- Basic primality predicate in pure core Lean (no Mathlib). -/
def IsPrime (p : Nat) : Prop :=
  1 < p ∧ ∀ d : Nat, d ∣ p → d = 1 ∨ d = p

/-- Core Euclid's Lemma: if p is prime and p ∣ a * b, then p ∣ a ∨ p ∣ b. -/
theorem prime_dvd_mul {p a b : Nat} (hp : IsPrime p) (h : p ∣ a * b) : p ∣ a ∨ p ∣ b := by
  by_cases ha : p ∣ a
  · exact Or.inl ha
  · right
    have hgcd : Nat.gcd p a = 1 := by
      rcases hp.2 _ (Nat.gcd_dvd_left p a) with h1 | h2
      · exact h1
      · exfalso; exact ha (h2 ▸ Nat.gcd_dvd_right p a)
    exact Nat.Coprime.dvd_of_dvd_mul_left hgcd h

def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_zero_of_lt : ∀ (x y : Nat), x < y → binom x y = 0
  | 0, 0, h => by omega
  | 0, _ + 1, _ => rfl
  | x + 1, 0, h => by omega
  | x + 1, y + 1, h => by
      unfold binom
      rw [binom_zero_of_lt x y (by omega), binom_zero_of_lt x (y + 1) (by omega)]

theorem binom_diag : ∀ n : Nat, binom n n = 1
  | 0 => rfl
  | n + 1 => by
      unfold binom
      rw [binom_diag n, binom_zero_of_lt n (n + 1) (by omega)]

theorem binom_succ_mul (n k : Nat) : (k + 1) * binom (n + 1) (k + 1) = (n + 1) * binom n k := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => rfl
    | succ k' => simp [binom]
  | succ n ih =>
    cases k with
    | zero =>
      have h1 : binom n 0 = 1 := by cases n <;> rfl
      have h2 := ih 0
      change 1 * binom (n + 1) 1 = (n + 1) * binom n 0 at h2
      change 1 * (binom (n + 1) 0 + binom (n + 1) 1) = (n + 2) * binom (n + 1) 0
      have h3 : binom (n + 1) 0 = 1 := rfl
      rw [h1] at h2
      rw [h3]
      omega
    | succ k' =>
      have h1 := ih k'
      have h2 := ih (k' + 1)
      have hrec1 : binom (n + 1 + 1) (k' + 1 + 1) = binom (n + 1) (k' + 1) + binom (n + 1) (k' + 2) := rfl
      have hrec2 : binom (n + 1) (k' + 1) = binom n k' + binom n (k' + 1) := rfl
      rw [hrec1]
      have hl : (k' + 1 + 1) * (binom (n + 1) (k' + 1) + binom (n + 1) (k' + 2))
              = (k' + 1) * binom (n + 1) (k' + 1) + binom (n + 1) (k' + 1) + (k' + 1 + 1) * binom (n + 1) (k' + 2) := by
        rw [Nat.mul_add]
        have : (k' + 1 + 1) * binom (n + 1) (k' + 1) = (k' + 1) * binom (n + 1) (k' + 1) + binom (n + 1) (k' + 1) := by
          rw [Nat.add_mul, Nat.one_mul]
        omega
      rw [hl, h1]
      have h2' : (k' + 1 + 1) * binom (n + 1) (k' + 2) = (n + 1) * binom n (k' + 1) := h2
      rw [h2', hrec2]
      have hr : (n + 1 + 1) * (binom n k' + binom n (k' + 1))
              = (n + 1) * binom n k' + (n + 1) * binom n (k' + 1) + (binom n k' + binom n (k' + 1)) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_add]
      omega

theorem prime_dvd_binom {p k : Nat} (hp : IsPrime p) (hk0 : 0 < k) (hkp : k < p) : p ∣ binom p k := by
  cases p with
  | zero => exact False.elim (Nat.not_lt_zero 1 hp.1)
  | succ n =>
    cases k with
    | zero => exact False.elim (Nat.lt_irrefl 0 hk0)
    | succ k' =>
      have hmul := binom_succ_mul n k'
      have hdvd : (n + 1) ∣ (k' + 1) * binom (n + 1) (k' + 1) := by
        rw [hmul]; exact Nat.dvd_mul_right (n + 1) (binom n k')
      rcases prime_dvd_mul hp hdvd with hleft | hright
      · exfalso; have hle := Nat.le_of_dvd hk0 hleft; omega
      · exact hright

def sumBinom (a n : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => sumBinom a n k + binom n k * a ^ k

theorem sumBinom_dvd_middle {p a : Nat} (hp : IsPrime p) :
    ∀ k : Nat, k ≤ p → (sumBinom a p k) % p = (if k = 0 then 0 else 1) % p := by
  intro k
  induction k with
  | zero => intro _; simp [sumBinom]
  | succ k ih =>
    intro hle
    by_cases hk0 : k = 0
    · subst hk0
      simp only [sumBinom, Nat.zero_add, Nat.pow_zero, Nat.mul_one]
      have hb : binom p 0 = 1 := by cases p <;> rfl
      rw [hb]; rfl
    · have hlt : k < p := Nat.lt_of_succ_le hle
      have hpos : 0 < k := Nat.pos_of_ne_zero hk0
      have hd : p ∣ binom p k := prime_dvd_binom hp hpos hlt
      have hd2 : p ∣ binom p k * a ^ k := Nat.dvd_trans hd (Nat.dvd_mul_right _ _)
      have hmod0 : (binom p k * a ^ k) % p = 0 := Nat.mod_eq_zero_of_dvd hd2
      simp only [sumBinom]
      rw [Nat.add_mod, ih (Nat.le_of_lt hlt), hmod0]
      simp [hk0]

theorem sumBinom_eq_pow (a n : Nat) : sumBinom a n (n + 1) = (a + 1) ^ n := by
  induction n with
  | zero => simp [sumBinom, binom]
  | succ n ih =>
    have hsplit : ∀ k : Nat, k ≤ n + 1 →
        sumBinom a (n + 1) (k + 1) = sumBinom a n (k + 1) + a * sumBinom a n k := by
      intro k
      induction k with
      | zero => intro _; simp [sumBinom, binom]
      | succ k ihk =>
        intro hle
        have hprev := ihk (Nat.le_of_lt hle)
        have hs1 : sumBinom a (n + 1) (k + 2) = sumBinom a (n + 1) (k + 1) + binom (n + 1) (k + 1) * a ^ (k + 1) := rfl
        have hs2 : sumBinom a n (k + 2) = sumBinom a n (k + 1) + binom n (k + 1) * a ^ (k + 1) := rfl
        have hs3 : sumBinom a n (k + 1) = sumBinom a n k + binom n k * a ^ k := rfl
        rw [hs1, hs2, hprev]
        have hbn : binom (n + 1) (k + 1) = binom n k + binom n (k + 1) := rfl
        rw [hbn, Nat.add_mul]
        have hmul : a * sumBinom a n (k + 1) = a * sumBinom a n k + binom n k * a ^ (k + 1) := by
          rw [hs3, Nat.mul_add, Nat.pow_succ]
          have h1 : a * (binom n k * a ^ k) = binom n k * (a ^ k * a) := by
            rw [Nat.mul_comm a, Nat.mul_assoc, Nat.mul_comm (a ^ k) a]
          omega
        omega
    have htop := hsplit (n + 1) (Nat.le_refl _)
    have hb0 : binom n (n + 1) = 0 := binom_zero_of_lt n (n + 1) (by omega)
    have hs_last : sumBinom a n (n + 2) = sumBinom a n (n + 1) := by
      simp only [sumBinom, hb0, Nat.zero_mul, Nat.add_zero]
    rw [htop, hs_last, ih, Nat.pow_succ, Nat.mul_add, Nat.mul_one]
    have hcomm : a * (a + 1) ^ n = (a + 1) ^ n * a := Nat.mul_comm a _
    rw [hcomm, Nat.add_comm]

theorem fermat_little {p : Nat} (hp : IsPrime p) (a : Nat) : (a ^ p) % p = a % p := by
  induction a with
  | zero =>
    have hpos : 0 < p := Nat.lt_trans (by decide : 0 < 1) hp.1
    rw [Nat.zero_pow hpos]
  | succ a ih =>
    have hexp : (a + 1) ^ p = sumBinom a p p + binom p p * a ^ p := by
      rw [← sumBinom_eq_pow]; rfl
    rw [hexp, binom_diag p, Nat.one_mul, Nat.add_mod, sumBinom_dvd_middle hp p (Nat.le_refl p), ih]
    have hp0 : p ≠ 0 := by have := hp.1; omega
    simp only [hp0, ↓reduceIte]
    rw [← Nat.add_mod, Nat.add_comm]

theorem fermat_pow_pred {p a : Nat} (hp : IsPrime p) (ha : a % p ≠ 0) : (a ^ (p - 1)) % p = 1 := by
  have hfl : (a ^ p) % p = a % p := fermat_little hp a
  have hsub : (p - 1) + 1 = p := by have := hp.1; omega
  have hmul : (a * a ^ (p - 1)) % p = (a * 1) % p := by
    rw [Nat.mul_one, Nat.mul_comm a, ← Nat.pow_succ]
    change (a ^ ((p - 1) + 1)) % p = a % p
    rw [hsub]
    exact hfl
  have hpos_a : 0 < a := by
    cases a with
    | zero => exact False.elim (ha (Nat.zero_mod p))
    | succ _ => exact Nat.succ_pos _
  have hpos_pow : 1 ≤ a ^ (p - 1) := Nat.one_le_pow _ _ hpos_a
  have hle : a * 1 ≤ a * a ^ (p - 1) := Nat.mul_le_mul_left a hpos_pow
  have hmod0 : (a * a ^ (p - 1) - a * 1) % p = 0 := by
    have hq := Nat.div_add_mod (a * a ^ (p - 1)) p
    have hq2 := Nat.div_add_mod (a * 1) p
    have : a * a ^ (p - 1) - a * 1 = p * (a * a ^ (p - 1) / p - a * 1 / p) := by
      rw [Nat.mul_sub_left_distrib]; omega
    rw [this, Nat.mul_mod_right]
  have hdvd : p ∣ a * (a ^ (p - 1) - 1) := by
    rw [Nat.mul_sub_left_distrib]
    exact Nat.dvd_of_mod_eq_zero hmod0
  have hndvd : ¬ (p ∣ a) := fun h => ha (Nat.mod_eq_zero_of_dvd h)
  rcases prime_dvd_mul hp hdvd with hpa | hp1
  · exact False.elim (hndvd hpa)
  · obtain ⟨k, hk⟩ := hp1
    have : a ^ (p - 1) = p * k + 1 := by omega
    rw [this, Nat.add_mod, Nat.mul_mod_right, Nat.zero_add, Nat.mod_mod]
    exact Nat.mod_eq_of_lt hp.1

/-- EULER'S CRITERION REFUTATION THEOREM (ARBITRARY ODD PRIME p < 2^64, O(log p) KERNEL CHECK!). -/
theorem euler_non_residue_refute {p r : Nat}
    (hp : IsPrime p) (hodd : p % 2 = 1) (hr_lt : r < p) (hlim : (p - 1) / 2 < 2 ^ 64)
    (heuler : powMod r ((p - 1) / 2) p = p - 1) :
    ¬ (∃ n : Nat, (n * n) % p = r) := by
  rintro ⟨n, hn⟩
  have hr_nz : r ≠ 0 := by
    intro hr0
    subst hr0
    rw [powMod_eq hlim] at heuler
    have hpos : 0 < (p - 1) / 2 := by have := hp.1; omega
    rw [Nat.zero_pow hpos, Nat.zero_mod] at heuler
    have := hp.1; omega
  have hn_nz : n % p ≠ 0 := by
    intro hz
    have h0 : (n * n) % p = 0 := by rw [Nat.mul_mod, hz]; simp
    rw [h0] at hn
    exact hr_nz hn.symm
  have h1 : (n ^ (p - 1)) % p = 1 := fermat_pow_pred hp hn_nz
  have h2 : (n ^ (p - 1)) % p = (r ^ ((p - 1) / 2)) % p := by
    have heq : p - 1 = 2 * ((p - 1) / 2) := by omega
    have hpow_mod : ∀ (x y k : Nat), x % p = y % p → (x ^ k) % p = (y ^ k) % p := by
      intro x y k hxy
      induction k with
      | zero => rfl
      | succ k ih => rw [Nat.pow_succ, Nat.pow_succ, Nat.mul_mod, Nat.mul_mod (y ^ k), ih, hxy]
    have hsq : (n ^ 2) % p = r % p := by
      rw [Nat.pow_two, hn, Nat.mod_eq_of_lt hr_lt]
    have hstep1 : (n ^ (p - 1)) % p = ((n ^ 2) ^ ((p - 1) / 2)) % p := by
      rw [← Nat.pow_mul, ← heq]
    rw [hstep1]
    exact hpow_mod (n ^ 2) r ((p - 1) / 2) hsq
  rw [powMod_eq hlim] at heuler
  rw [h2, heuler] at h1
  have := hp.1
  omega

/-- Fast O(sqrt(p)) primality checker proven sound in pure core Lean. -/
def noDivUpTo (p d : Nat) : Nat → Bool
  | 0 => true
  | f + 1 =>
    if d * d > p then true
    else if p % d == 0 then false
    else noDivUpTo p (d + 1) f

theorem noDivUpTo_sound (p d fuel : Nat) (h : noDivUpTo p d fuel = true) :
    ∀ k : Nat, d ≤ k → k < d + fuel → k * k ≤ p → ¬ (k ∣ p) := by
  induction fuel generalizing d with
  | zero => intro k hk1 hk2; omega
  | succ f ih =>
    intro k hk1 hk2 hsq hdvd
    unfold noDivUpTo at h
    by_cases hgt : d * d > p
    · have : d * d ≤ k * k := Nat.mul_le_mul hk1 hk1
      omega
    · simp only [hgt, ↓reduceIte] at h
      by_cases hmod : p % d = 0
      · have hbm : (p % d == 0) = true := beq_iff_eq.mpr hmod
        simp only [hbm, ↓reduceIte] at h
        contradiction
      · have hbm : (p % d == 0) = false := by
          cases hb : (p % d == 0)
          · rfl
          · exact False.elim (hmod (beq_iff_eq.mp hb))
        simp only [hbm, Bool.false_eq_true, ↓reduceIte] at h
        by_cases hkd : k = d
        · subst hkd
          exact hmod (Nat.mod_eq_zero_of_dvd hdvd)
        · exact ih (d + 1) h k (by omega) (by omega) hsq hdvd

theorem isPrime_of_noDiv (p fuel : Nat) (hp1 : 1 < p) (hf : p < (2 + fuel) * (2 + fuel))
    (hcheck : noDivUpTo p 2 fuel = true) : IsPrime p := by
  refine ⟨hp1, fun d hdvd => ?_⟩
  by_cases hd1 : d = 1
  · exact Or.inl hd1
  · by_cases hdp : d = p
    · exact Or.inr hdp
    · exfalso
      have hd_pos : 0 < d := by
        cases d with
        | zero => obtain ⟨q, hq⟩ := hdvd; simp at hq; omega
        | succ _ => exact Nat.succ_pos _
      have hd_ge2 : 2 ≤ d := by omega
      obtain ⟨q, hq⟩ := hdvd
      have hq_ge2 : 2 ≤ q := by
        cases q with
        | zero => simp at hq; omega
        | succ q' =>
          cases q' with
          | zero => simp at hq; omega
          | succ _ => omega
      by_cases hdsq : d * d ≤ p
      · have hlt : d < 2 + fuel := by
          by_cases hge : d < 2 + fuel
          · exact hge
          · exfalso
            have h1 : (2 + fuel) * (2 + fuel) ≤ d * d := Nat.mul_le_mul (by omega) (by omega)
            omega
        exact noDivUpTo_sound p 2 fuel hcheck d hd_ge2 hlt hdsq ⟨q, hq⟩
      · have hqsq : q * q ≤ p := by
          have hqd : q < d := by
            by_cases h : q < d
            · exact h
            · exfalso
              have : d * d ≤ d * q := Nat.mul_le_mul_left d (by omega)
              omega
          have : q * q ≤ d * q := Nat.mul_le_mul_right q (by omega)
          omega
        have hlt : q < 2 + fuel := by
          by_cases h : q < 2 + fuel
          · exact h
          · exfalso
            have : (2 + fuel) * (2 + fuel) ≤ q * q := Nat.mul_le_mul (by omega) (by omega)
            omega
        exact noDivUpTo_sound p 2 fuel hcheck q hq_ge2 hlt hqsq ⟨d, by rw [Nat.mul_comm]; exact hq⟩

-- =============================================================================
-- POCKLINGTON'S PRIMALITY THEOREM (1914) IN PURE CORE LEAN v4.37.1!
-- =============================================================================
theorem exists_prime_dvd {n : Nat} (hn : 1 < n) : ∃ r : Nat, IsPrime r ∧ r ∣ n := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases hp : IsPrime n
    · exact ⟨n, hp, Nat.dvd_refl n⟩
    · have hnot : ¬ (∀ d : Nat, d ∣ n → d = 1 ∨ d = n) := fun h => hp ⟨hn, h⟩
      have hex : ∃ d : Nat, d ∣ n ∧ d ≠ 1 ∧ d ≠ n :=
        Classical.byContradiction fun hno => hnot fun d hd =>
          if h1 : d = 1 then Or.inl h1
          else if h2 : d = n then Or.inr h2
          else False.elim (hno ⟨d, hd, h1, h2⟩)
      rcases hex with ⟨d, hd, hd1, hdn⟩
      have hd_pos : 0 < d := by
        cases d with
        | zero => obtain ⟨k, hk⟩ := hd; simp at hk; omega
        | succ _ => exact Nat.succ_pos _
      have hd_le : d ≤ n := Nat.le_of_dvd (by omega) hd
      rcases ih d (by omega) (by omega) with ⟨r, hrp, hrd⟩
      exact ⟨r, hrp, Nat.dvd_trans hrd hd⟩

theorem pow_mod_dvd {a e n r : Nat} (hr : r ∣ n) (h : (a ^ e) % n = 1) (hr1 : 1 < r) :
    (a ^ e) % r = 1 := by
  obtain ⟨k, hk⟩ := hr
  have hdm := Nat.div_add_mod (a ^ e) n
  have h1 : a ^ e = r * (k * (a ^ e / n)) + 1 := by
    rw [← Nat.mul_assoc, ← hk]; omega
  rw [h1, Nat.add_mod, Nat.mul_mod_right, Nat.zero_add, Nat.mod_mod]
  exact Nat.mod_eq_of_lt hr1

theorem pow_mod_gcd_one {a x y r : Nat} (hr : 1 < r)
    (hx : (a ^ x) % r = 1) (hy : (a ^ y) % r = 1) : (a ^ Nat.gcd x y) % r = 1 := by
  induction x, y using Nat.gcd.induction with
  | H0 y => simpa using hy
  | H1 x y hxpos ih =>
    have hmod_pow : (a ^ (y % x)) % r = 1 := by
      have hdiv : y = x * (y / x) + y % x := (Nat.div_add_mod y x).symm
      have h1 : (a ^ (x * (y / x))) % r = 1 := by
        rw [Nat.pow_mul]
        have hpow1 : ∀ k : Nat, ((a ^ x) ^ k) % r = 1 := by
          intro k
          induction k with
          | zero => exact Nat.mod_eq_of_lt hr
          | succ k ihk =>
            rw [Nat.pow_succ, Nat.mul_mod, ihk, hx, Nat.one_mul]
            exact Nat.mod_eq_of_lt hr
        exact hpow1 (y / x)
      have h2 : (a ^ y) % r = (a ^ (y % x)) % r := by
        have hy_eq : a ^ y = a ^ (x * (y / x)) * a ^ (y % x) := by
          rw [← Nat.pow_add, ← hdiv]
        rw [hy_eq, Nat.mul_mod, h1, Nat.one_mul, Nat.mod_mod]
      omega
    rw [Nat.gcd_rec]
    exact ih hmod_pow hx

theorem isPrime_of_pocklington_prime {n q a : Nat}
    (hn : 1 < n) (hq : IsPrime q) (hdvd : (n - 1) % q = 0) (hsq : n < q * q)
    (hlim1 : n - 1 < 2 ^ 64) (hlim2 : (n - 1) / q < 2 ^ 64)
    (hfermat : powMod a (n - 1) n = 1)
    (hcop : Nat.gcd (powMod a ((n - 1) / q) n - 1) n = 1) : IsPrime n := by
  have hfermat_pow : (a ^ (n - 1)) % n = 1 := by rw [← powMod_eq hlim1]; exact hfermat
  have hprime_gt : ∀ r : Nat, IsPrime r → r ∣ n → q < r := by
    intro r hr hrn
    have hr_fermat : (a ^ (n - 1)) % r = 1 := pow_mod_dvd hrn hfermat_pow hr.1
    have ha_nz : a % r ≠ 0 := by
      intro hz
      have hnpos : 0 < n - 1 := by omega
      have h0 : (a ^ (n - 1)) % r = 0 := by
        have hstep : ∀ k : Nat, 0 < k → (a ^ k) % r = 0 := by
          intro k hk
          cases k with
          | zero => omega
          | succ k' => rw [Nat.pow_succ, Nat.mul_mod, hz]; simp
        exact hstep (n - 1) hnpos
      omega
    have hr_flt : (a ^ (r - 1)) % r = 1 := fermat_pow_pred hr ha_nz
    have hq_dvd_rm1 : q ∣ (r - 1) := Classical.byContradiction fun hnd => by
      have hg_pow : (a ^ Nat.gcd (n - 1) (r - 1)) % r = 1 :=
        pow_mod_gcd_one hr.1 hr_fermat hr_flt
      have hn1_eq : n - 1 = q * ((n - 1) / q) := by
        have := Nat.div_add_mod (n - 1) q; omega
      have hg_dvd_nm1 : Nat.gcd (n - 1) (r - 1) ∣ q * ((n - 1) / q) := by
        rw [← hn1_eq]; exact Nat.gcd_dvd_left (n - 1) (r - 1)
      have hg_cop_q : Nat.gcd (Nat.gcd (n - 1) (r - 1)) q = 1 := by
        rcases hq.2 _ (Nat.gcd_dvd_right _ q) with h1 | h2
        · exact h1
        · exfalso
          have hqg : q ∣ Nat.gcd (n - 1) (r - 1) := h2 ▸ Nat.gcd_dvd_left _ q
          exact hnd (Nat.dvd_trans hqg (Nat.gcd_dvd_right (n - 1) (r - 1)))
      have hg_dvd_m : Nat.gcd (n - 1) (r - 1) ∣ (n - 1) / q :=
        Nat.Coprime.dvd_of_dvd_mul_left hg_cop_q hg_dvd_nm1
      obtain ⟨t, ht⟩ := hg_dvd_m
      have hm_pow : (a ^ ((n - 1) / q)) % r = 1 := by
        rw [ht, Nat.pow_mul]
        have hpow1 : ∀ k : Nat, ((a ^ Nat.gcd (n - 1) (r - 1)) ^ k) % r = 1 := by
          intro k
          induction k with
          | zero => exact Nat.mod_eq_of_lt hr.1
          | succ k ihk =>
            rw [Nat.pow_succ, Nat.mul_mod, ihk, hg_pow, Nat.one_mul]
            exact Nat.mod_eq_of_lt hr.1
        exact hpow1 t
      have hpm_mod_r : (powMod a ((n - 1) / q) n) % r = 1 := by
        rw [powMod_eq hlim2]
        obtain ⟨k, hk⟩ := hrn
        have hdm := Nat.div_add_mod (a ^ ((n - 1) / q)) n
        have hsplit : a ^ ((n - 1) / q) = r * (k * (a ^ ((n - 1) / q) / n)) + a ^ ((n - 1) / q) % n := by
          rw [← Nat.mul_assoc, ← hk]; omega
        have h1 : (a ^ ((n - 1) / q)) % r = (a ^ ((n - 1) / q) % n) % r := by
          calc (a ^ ((n - 1) / q)) % r
              = (r * (k * (a ^ ((n - 1) / q) / n)) + a ^ ((n - 1) / q) % n) % r := congrArg (· % r) hsplit
            _ = (a ^ ((n - 1) / q) % n) % r := by rw [Nat.add_mod, Nat.mul_mod_right, Nat.zero_add, Nat.mod_mod]
        omega
      have hr_dvd_sub : r ∣ (powMod a ((n - 1) / q) n - 1) := by
        have hdm := Nat.div_add_mod (powMod a ((n - 1) / q) n) r
        refine ⟨powMod a ((n - 1) / q) n / r, ?_⟩
        omega
      have hr_dvd_gcd : r ∣ Nat.gcd (powMod a ((n - 1) / q) n - 1) n :=
        Nat.dvd_gcd hr_dvd_sub hrn
      rw [hcop] at hr_dvd_gcd
      have hle1 : r ≤ 1 := Nat.le_of_dvd (by decide) hr_dvd_gcd
      have hr1 : 1 < r := hr.1
      omega
    have hr_ge : q ≤ r - 1 := Nat.le_of_dvd (by have hr1 := hr.1; omega) hq_dvd_rm1
    have hr1 : 1 < r := hr.1
    omega
  refine ⟨hn, fun d hd => ?_⟩
  by_cases hd1 : d = 1
  · exact Or.inl hd1
  · by_cases hdn : d = n
    · exact Or.inr hdn
    · exfalso
      obtain ⟨k, hk⟩ := hd
      have hd_gt1 : 1 < d := by
        cases d with | zero => simp at hk; omega | succ _ => omega
      have hk_gt1 : 1 < k := by
        cases k with
        | zero => simp at hk; omega
        | succ k' =>
          cases k' with | zero => simp at hk; omega | succ _ => omega
      rcases exists_prime_dvd hd_gt1 with ⟨r1, hr1p, hr1d⟩
      rcases exists_prime_dvd hk_gt1 with ⟨r2, hr2p, hr2k⟩
      have h1 : q < r1 := hprime_gt r1 hr1p (Nat.dvd_trans hr1d ⟨k, hk⟩)
      have h2 : q < r2 := hprime_gt r2 hr2p (Nat.dvd_trans hr2k ⟨d, by rw [Nat.mul_comm]; exact hk⟩)
      have hr1_le : r1 ≤ d := Nat.le_of_dvd (by omega) hr1d
      have hr2_le : r2 ≤ k := Nat.le_of_dvd (by omega) hr2k
      have hqq : q * q < d * k := Nat.mul_lt_mul'' (by omega) (by omega)
      omega

-- Verify 11 primes spanning Paper 2's p=113..163 all the way to 10-digit p=1,000,000,007!
theorem euler_refute_p113_r3 : ¬ (∃ n : Nat, (n * n) % 113 = 3) :=
  euler_non_residue_refute (isPrime_of_noDiv 113 12 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p127_r3 : ¬ (∃ n : Nat, (n * n) % 127 = 3) :=
  euler_non_residue_refute (isPrime_of_noDiv 127 13 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p131_r2 : ¬ (∃ n : Nat, (n * n) % 131 = 2) :=
  euler_non_residue_refute (isPrime_of_noDiv 131 13 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p163_r2 : ¬ (∃ n : Nat, (n * n) % 163 = 2) :=
  euler_non_residue_refute (isPrime_of_noDiv 163 14 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p173_r2 : ¬ (∃ n : Nat, (n * n) % 173 = 2) :=
  euler_non_residue_refute (isPrime_of_noDiv 173 15 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p509_r2 : ¬ (∃ n : Nat, (n * n) % 509 = 2) :=
  euler_non_residue_refute (isPrime_of_noDiv 509 24 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p1009_r11 : ¬ (∃ n : Nat, (n * n) % 1009 = 11) :=
  euler_non_residue_refute (isPrime_of_noDiv 1009 33 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p4099_r2 : ¬ (∃ n : Nat, (n * n) % 4099 = 2) :=
  euler_non_residue_refute (isPrime_of_noDiv 4099 66 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p10007_r5 : ¬ (∃ n : Nat, (n * n) % 10007 = 5) :=
  euler_non_residue_refute (isPrime_of_noDiv 10007 102 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p65537_r3 : ¬ (∃ n : Nat, (n * n) % 65537 = 3) :=
  euler_non_residue_refute (isPrime_of_noDiv 65537 258 (by decide) (by decide) (by decide)) (by decide) (by decide) (by decide) (by decide)

-- 2-Step Pocklington Primality Certificate + Euler Refutation for 10-digit prime p = 1,000,000,007!
theorem prime_148721 : IsPrime 148721 :=
  isPrime_of_noDiv 148721 388 (by decide) (by decide) (by decide)

theorem prime_500000003 : IsPrime 500000003 :=
  isPrime_of_pocklington_prime (a := 2) (q := 148721)
    (by decide) prime_148721 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)

theorem prime_1000000007 : IsPrime 1000000007 :=
  isPrime_of_pocklington_prime (a := 5) (q := 500000003)
    (by decide) prime_500000003 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p1000000007_r5 : ¬ (∃ n : Nat, (n * n) % 1000000007 = 5) :=
  euler_non_residue_refute prime_1000000007 (by decide) (by decide) (by decide) (by decide)

-- 3-Step Pocklington Primality Certificate + Euler Refutation for 19-DIGIT (> 10^18) prime!
-- Chain: 148,721 -> 500,000,003 (a=2) -> 3,000,000,019 (a=2) -> 1,000,000,026,333,333,461 (a=2)
theorem prime_3000000019 : IsPrime 3000000019 :=
  isPrime_of_pocklington_prime (a := 2) (q := 500000003)
    (by decide) prime_500000003 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)

theorem prime_1000000026333333461 : IsPrime 1000000026333333461 :=
  isPrime_of_pocklington_prime (a := 2) (q := 3000000019)
    (by decide) prime_3000000019 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)

theorem euler_refute_p1000000026333333461_r2 :
    ¬ (∃ n : Nat, (n * n) % 1000000026333333461 = 2) :=
  euler_non_residue_refute prime_1000000026333333461 (by decide) (by decide) (by decide) (by decide)
