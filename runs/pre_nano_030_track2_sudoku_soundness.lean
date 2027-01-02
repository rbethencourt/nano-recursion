-- =============================================================================
-- Standalone Zero-Import Lean v4.37.1 Soundness Proof for 9x9 Sudoku Refutation!
-- Verified strictly against the 810 data-discovered J_pos peer edges.
-- Any board passing `checkCert` has a machine-checked proof of `¬ Solvable`.
-- =============================================================================
set_option maxRecDepth 200000

mutual
inductive RefuteCert where
  | peerClash (u v : Nat)
  | deadCell (u : Nat)
  | branch (u : Nat) (bs : RefuteBranches)
  deriving Repr

inductive RefuteBranches where
  | nil
  | cons (d : Nat) (sub : RefuteCert) (rest : RefuteBranches)
  deriving Repr
end

/-- Peer predicate matching the 810 undirected edges discovered by J_pos (100% F1). -/
def isPeer (u v : Nat) : Bool :=
  u != v && (u / 9 == v / 9 || u % 9 == v % 9 || ((u / 9) / 3 == (v / 9) / 3 && (u % 9) / 3 == (v % 9) / 3))

def ValidSol (sol : Nat → Nat) : Prop :=
  (∀ u, u < 81 → 1 ≤ sol u ∧ sol u ≤ 9) ∧
  (∀ u v, u < 81 → v < 81 → isPeer u v = true → sol u ≠ sol v)

def MatchesBoard (b : List (Nat × Nat)) (sol : Nat → Nat) : Prop :=
  ∀ p, p ∈ b → sol p.1 = p.2

def blockedBy (b : List (Nat × Nat)) (u d : Nat) : Bool :=
  b.any (fun p => p.1 < 81 && p.2 == d && isPeer u p.1)

theorem blockedBy_sound (b : List (Nat × Nat)) (sol : Nat → Nat)
    (hsol : ValidSol sol) (hm : MatchesBoard b sol) (u d : Nat) (hu : u < 81)
    (hblk : blockedBy b u d = true) : sol u ≠ d := by
  unfold blockedBy at hblk
  rw [List.any_eq_true] at hblk
  rcases hblk with ⟨⟨v, dv⟩, hmem, hcond⟩
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
  rcases hcond with ⟨⟨hv, hdv⟩, hp⟩
  have hsv : sol v = d := by
    have := hm (v, dv) hmem
    simpa [hdv] using this
  intro hsu
  exact hsol.2 u v hu hv hp (by rw [hsu, hsv])

def hasEntry (b : List (Nat × Nat)) (u d : Nat) : Bool :=
  b.any (fun p => p.1 == u && p.2 == d)

theorem hasEntry_sound (b : List (Nat × Nat)) (sol : Nat → Nat)
    (hm : MatchesBoard b sol) (u d : Nat) (he : hasEntry b u d = true) : sol u = d := by
  unfold hasEntry at he
  rw [List.any_eq_true] at he
  rcases he with ⟨⟨v, dv⟩, hmem, hcond⟩
  simp only [Bool.and_eq_true, beq_iff_eq] at hcond
  rcases hcond with ⟨rfl, rfl⟩
  exact hm (v, dv) hmem

def allDigits : List Nat := [1, 2, 3, 4, 5, 6, 7, 8, 9]

theorem mem_allDigits (d : Nat) (h1 : 1 ≤ d) (h9 : d ≤ 9) : d ∈ allDigits := by
  unfold allDigits
  have : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 ∨ d = 9 := by omega
  rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp

def hasBranch : RefuteBranches → Nat → Bool
  | .nil, _ => false
  | .cons d _ rest, x => (d == x) || hasBranch rest x

def candsCover (b : List (Nat × Nat)) (u : Nat) (bs : RefuteBranches) : Bool :=
  allDigits.all (fun d => hasBranch bs d || blockedBy b u d)

mutual
def checkCert (b : List (Nat × Nat)) : RefuteCert → Bool
  | .peerClash u v =>
      u < 81 && v < 81 && isPeer u v &&
      allDigits.any (fun d => hasEntry b u d && hasEntry b v d)
  | .deadCell u =>
      u < 81 && allDigits.all (fun d => blockedBy b u d)
  | .branch u bs =>
      u < 81 && candsCover b u bs && checkBranches b u bs

def checkBranches (b : List (Nat × Nat)) (u : Nat) : RefuteBranches → Bool
  | .nil => true
  | .cons d sub rest => checkCert ((u, d) :: b) sub && checkBranches b u rest
end

mutual
theorem checkCert_sound : ∀ (c : RefuteCert) (b : List (Nat × Nat)) (sol : Nat → Nat),
    ValidSol sol → MatchesBoard b sol → checkCert b c = true → False
  | .peerClash u v, b, sol, hsol, hm, hchk => by
      unfold checkCert at hchk
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
      rcases hchk with ⟨⟨⟨hu, hv⟩, hp⟩, hany⟩
      rw [List.any_eq_true] at hany
      rcases hany with ⟨d, _, hd⟩
      simp only [Bool.and_eq_true] at hd
      have hsu := hasEntry_sound b sol hm u d hd.1
      have hsv := hasEntry_sound b sol hm v d hd.2
      exact hsol.2 u v hu hv hp (by rw [hsu, hsv])
  | .deadCell u, b, sol, hsol, hm, hchk => by
      unfold checkCert at hchk
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
      rcases hchk with ⟨hu, hall⟩
      rw [List.all_eq_true] at hall
      have hbounds := hsol.1 u hu
      have hmem := mem_allDigits (sol u) hbounds.1 hbounds.2
      have hblk := hall (sol u) hmem
      exact blockedBy_sound b sol hsol hm u (sol u) hu hblk rfl
  | .branch u bs, b, sol, hsol, hm, hchk => by
      unfold checkCert at hchk
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
      rcases hchk with ⟨⟨hu, hcov⟩, hbr⟩
      unfold candsCover at hcov
      rw [List.all_eq_true] at hcov
      have hbounds := hsol.1 u hu
      have hmem := mem_allDigits (sol u) hbounds.1 hbounds.2
      have hdu := hcov (sol u) hmem
      simp only [Bool.or_eq_true] at hdu
      rcases hdu with hin | hblk
      · exact checkBranches_sound bs b u sol hsol hm hbr hin
      · exact blockedBy_sound b sol hsol hm u (sol u) hu hblk rfl

theorem checkBranches_sound : ∀ (bs : RefuteBranches) (b : List (Nat × Nat)) (u : Nat) (sol : Nat → Nat),
    ValidSol sol → MatchesBoard b sol → checkBranches b u bs = true → hasBranch bs (sol u) = true → False
  | .nil, _, _, _, _, _, _, hin => by simp [hasBranch] at hin
  | .cons d sub rest, b, u, sol, hsol, hm, hchk, hin => by
      unfold checkBranches at hchk
      simp only [Bool.and_eq_true] at hchk
      unfold hasBranch at hin
      simp only [Bool.or_eq_true, beq_iff_eq] at hin
      rcases hin with hdeq | hrest
      · have hm' : MatchesBoard ((u, d) :: b) sol := by
          intro p hp
          rcases List.mem_cons.mp hp with rfl | htail
          · exact hdeq.symm
          · exact hm p htail
        exact checkCert_sound sub ((u, d) :: b) sol hsol hm' hchk.1
      · exact checkBranches_sound rest b u sol hsol hm hchk.2 hrest
end

theorem refute_board (b : List (Nat × Nat)) (c : RefuteCert) (h : checkCert b c = true) :
    ¬ (∃ sol : Nat → Nat, ValidSol sol ∧ MatchesBoard b sol) := by
  rintro ⟨sol, hsol, hm⟩
  exact checkCert_sound c b sol hsol hm h
