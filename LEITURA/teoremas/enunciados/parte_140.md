<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v417 -->
# The statements of the kernel · os enunciados do kernel — part 140 of 147 · parte 140 de 147

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_139.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_141.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.CertificateProjectionTM2` · v417 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CertificateProjectionTM2.lean)

**abbrev** `GoalPNP.CertificateProjection.Phase`

```lean
private abbrev Phase := Option Bool
```

**abbrev** `GoalPNP.CertificateProjection.scan`

```lean
private abbrev scan : Phase := none
```

**abbrev** `GoalPNP.CertificateProjection.discard`

```lean
private abbrev discard : Phase := some false
```

**abbrev** `GoalPNP.CertificateProjection.restore`

```lean
private abbrev restore : Phase := some true
```

**abbrev** `GoalPNP.CertificateProjection.Statement`

```lean
private abbrev Statement (γ : Type) := TM2.Stmt (fun _ : Bool => γ) Phase (Option γ)
```

**def** `GoalPNP.CertificateProjection.next`

```lean
private def next (l : Phase) : Statement Γ := load (fun _ => none) (goto fun _ => l)
```

**def** `GoalPNP.CertificateProjection.machine`

> Save the prefix, consume the entire certificate, then restore the input word.

```lean
def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ := fun _ => Γ
  Λ := Phase
  main := scan
  σ := Option Γ
  initialState := none
  m
    | none => pop false (fun _ s => s) (branch Option.isSome
        (branch (fun s => decide (s.getD sep = sep)) (next discard)
          (push true (fun s => s.getD sep) (next scan)))
        (next restore))
    | some false => pop false (fun _ s => s)
        (branch Option.isSome (next discard) (next restore))
    | some true => pop true (fun _ s => s) (branch Option.isSome
        (push false (fun s => s.getD sep) (next restore)) halt)
```

**abbrev** `GoalPNP.CertificateProjection.Config`

```lean
private abbrev Config (γ : Type) := TM2.Cfg (fun _ : Bool => γ) Phase (Option γ)
```

**def** `GoalPNP.CertificateProjection.cfg`

```lean
private def cfg (l : Option Phase) (w a : List Γ) : Config Γ :=
  ⟨l, none, fun k => cond k a w⟩
```

**theorem** `GoalPNP.CertificateProjection.scan_cell` (proof elided · prova elidida)

```lean
private theorem scan_cell {x : Γ} (hx : x ≠ sep) (w a : List Γ) :
    (machine sep).step (cfg (some scan) (x :: w) a) = some (cfg (some scan) w (x :: a)) := …
```

**theorem** `GoalPNP.CertificateProjection.scan_sep` (proof elided · prova elidida)

```lean
private theorem scan_sep (w a : List Γ) :
    (machine sep).step (cfg (some scan) (sep :: w) a) = some (cfg (some discard) w a) := …
```

**theorem** `GoalPNP.CertificateProjection.discard_cell` (proof elided · prova elidida)

```lean
private theorem discard_cell (x : Γ) (w a : List Γ) :
    (machine sep).step (cfg (some discard) (x :: w) a) = some (cfg (some discard) w a) := …
```

**theorem** `GoalPNP.CertificateProjection.discard_end` (proof elided · prova elidida)

```lean
private theorem discard_end (a : List Γ) :
    (machine sep).step (cfg (some discard) [] a) = some (cfg (some restore) [] a) := …
```

**theorem** `GoalPNP.CertificateProjection.restore_cell` (proof elided · prova elidida)

```lean
private theorem restore_cell (x : Γ) (w a : List Γ) :
    (machine sep).step (cfg (some restore) w (x :: a)) = some (cfg (some restore) (x :: w) a) := …
```

**theorem** `GoalPNP.CertificateProjection.restore_end` (proof elided · prova elidida)

```lean
private theorem restore_end (w : List Γ) :
    (machine sep).step (cfg (some restore) w []) = some (cfg none w []) := …
```

**def** `GoalPNP.CertificateProjection.tick`

```lean
private def tick (q : Option (Config Γ)) : Option (Config Γ) := q.bind (machine sep).step
```

**theorem** `GoalPNP.CertificateProjection.tick_some` (proof elided · prova elidida)

```lean
private theorem tick_some (c : Config Γ) : tick sep (some c) = (machine sep).step c := …
```

**theorem** `GoalPNP.CertificateProjection.scan_run` (proof elided · prova elidida)

```lean
private theorem scan_run (p w a : List Γ) (h : sep ∉ p) :
    (tick sep)^[p.length + 1] (some (cfg (some scan) (p ++ sep :: w) a)) =
      some (cfg (some discard) w (p.reverse ++ a)) := …
```

**theorem** `GoalPNP.CertificateProjection.discard_run` (proof elided · prova elidida)

```lean
private theorem discard_run (w a : List Γ) :
    (tick sep)^[w.length + 1] (some (cfg (some discard) w a)) =
      some (cfg (some restore) [] a) := …
```

**theorem** `GoalPNP.CertificateProjection.restore_run` (proof elided · prova elidida)

```lean
private theorem restore_run (a w : List Γ) :
    (tick sep)^[a.length + 1] (some (cfg (some restore) w a)) =
      some (cfg none (a.reverse ++ w) []) := …
```

**theorem** `GoalPNP.CertificateProjection.enter` (proof elided · prova elidida)

```lean
private theorem enter (w : List Γ) : initList (machine sep) w = cfg (some scan) w [] := …
```

**theorem** `GoalPNP.CertificateProjection.leave` (proof elided · prova elidida)

```lean
private theorem leave (w : List Γ) : haltList (machine sep) w = cfg none w [] := …
```

**def** `GoalPNP.CertificateProjection.outputs`

> Read every cell of the suffix, including any extra separator in the suffix itself.

```lean
def outputs (p w : List Γ) (h : sep ∉ p) :
    TM2OutputsInTime (machine sep) (p ++ sep :: w) (some p)
      (2 * (p ++ sep :: w).length + 1) := by
  refine ⟨⟨(p.length + 1) + ((w.length + 1) + (p.length + 1)), ?_⟩, ?_⟩
  · change (tick sep)^[_] (some (initList (machine sep) _)) = some (haltList (machine sep) p)
    rw [enter, leave, Function.iterate_add_apply _ (p.length + 1) _,
      Function.iterate_add_apply _ (w.length + 1) (p.length + 1),
      scan_run sep p w [] h, List.append_nil, discard_run]
    have hr := restore_run sep p.reverse []
    rw [List.length_reverse, List.reverse_reverse, List.append_nil] at hr
    exact hr
  · simp only [List.length_append, List.length_cons]
    omega
```

**def** `GoalPNP.CertificateProjection.projection`

```lean
noncomputable def projection {α : Type} (ea : α → List Γ) (bit : Bool → Γ)
    (h : ∀ a, sep ∉ ea a) : TM2ComputableInPolyTime (juntaNaFita ea sep bit) ea Prod.fst where
  tm := machine sep
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 1
  outputsFun := by
    intro q
    change TM2OutputsInTime (machine sep) ((juntaNaFita ea sep bit q).map id)
      (some ((ea q.1).map id)) _
    simpa [juntaNaFita, List.append_assoc] using outputs sep (ea q.1) (q.2.map bit) (h q.1)
```

### `TGLExt.ClassicalContractCheckpoint` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClassicalContractCheckpoint.lean)

**def** `TGLExt.AFechoCompletoIALD.EmP`

```lean
def EmP {α Γ : Type} (ea : α → List Γ) (A : α → Prop) : Prop :=
  ∃ d : α → Bool,
    Nonempty (Turing.TM2ComputableInPolyTime ea (fun b : Bool => [b]) d) ∧
      ∀ a, A a ↔ d a = true
```

**def** `TGLExt.AFechoCompletoIALD.CodificacaoAdmissivel`

```lean
def CodificacaoAdmissivel {α Γ : Type} (ea : α → List Γ) (sep : Γ) (bit : Bool → Γ) : Prop :=
  (∀ a, sep ∉ ea a) ∧ bit false ≠ bit true ∧ sep ≠ bit false ∧ sep ≠ bit true
```

**def** `TGLExt.AFechoCompletoIALD.PIgualNPClassico`

```lean
def PIgualNPClassico : Prop :=
  ∀ (α Γ : Type) (ea : α → List Γ) (sep : Γ) (bit : Bool → Γ) (A : α → Prop),
    CodificacaoAdmissivel ea sep bit → (EmP ea A ↔ EmNP ea sep bit A)
```

### `TGLExt.ClassicalFrontierBridge` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClassicalFrontierBridge.lean)

**theorem** `GoalPNP.ClassicalFrontierBridge.formula_encoding_admissible` (proof elided · prova elidida)

> The composition proof used here is the CLRS-Lean Composition module,
>     upstream commit 9352a92ba9b1d44ad1349f9e57ac31c858ec81b8, built on Lean 4.31.

```lean
theorem formula_encoding_admissible :
    CodificacaoAdmissivel codificaFormula .sep bitNaFita := …
```

**theorem** `GoalPNP.ClassicalFrontierBridge.sat_iff_bit` (proof elided · prova elidida)

```lean
private theorem sat_iff_bit (p : FormulaCrua) : SATcru p ↔ decideSAT p = true := …
```

**theorem** `GoalPNP.ClassicalFrontierBridge.sat_on_formula_iff_frontier` (proof elided · prova elidida)

```lean
theorem sat_on_formula_iff_frontier : EmP codificaFormula SATcru ↔ AFronteira := …
```

**theorem** `GoalPNP.ClassicalFrontierBridge.NP_subset_P_of_frontier` (proof elided · prova elidida)

```lean
theorem NP_subset_P_of_frontier (cl : CookLevin) (front : AFronteira)
    {α Γ : Type} (ea : α → List Γ) (sep : Γ) (bit : Bool → Γ) (A : α → Prop) :
    EmNP ea sep bit A → EmP ea A := …
```

**theorem** `GoalPNP.ClassicalFrontierBridge.frontier_of_equality` (proof elided · prova elidida)

```lean
theorem frontier_of_equality (h : PIgualNPClassico) : AFronteira := …
```

**theorem** `GoalPNP.ClassicalFrontierBridge.equality_iff_frontier` (proof elided · prova elidida)

> Only Cook-Levin is taken as a hypothesis about reductions. All machine compositions
> and the easy inclusion are implemented for these exact encodings.

```lean
theorem equality_iff_frontier (cl : CookLevin) : PIgualNPClassico ↔ AFronteira := …
```

**theorem** `GoalPNP.ClassicalFrontierBridge.equality_iff_fixed_unit_reader` (proof elided · prova elidida)

```lean
theorem equality_iff_fixed_unit_reader (cl : CookLevin) :
    PIgualNPClassico ↔ Nonempty GuardedComposition.FixedUnitReader := …
```

**theorem** `GoalPNP.ClassicalFrontierBridge.equality_from_machines` (proof elided · prova elidida)

```lean
theorem equality_from_machines (writer : CookLevinMachineBridge.BoundedTableauConstruction)
    (reader : GuardedComposition.FixedUnitReader) : PIgualNPClassico := …
```

### `TGLExt.ClauseContinuation` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClauseContinuation.lean)

**abbrev** `ClauseContinuation.Assignment`

```lean
abbrev Assignment := Nat → Bool
```

**abbrev** `ClauseContinuation.Clause`

```lean
abbrev Clause := List (Nat × Bool)
```

**def** `ClauseContinuation.holds`

```lean
def holds (a : Assignment) (c : Clause) : Prop :=
  ∃ l ∈ c, a l.1 = l.2
```

**def** `ClauseContinuation.models`

```lean
def models (a : Assignment) (p : FormulaCrua) : Prop :=
  ∀ c ∈ p, holds a c
```

**def** `ClauseContinuation.veto`

> A suffix of unit clauses fixing every literal of the given clause to false.

```lean
def veto (c : Clause) : FormulaCrua :=
  c.map fun l => [(l.1, !l.2)]
```

**theorem** `ClauseContinuation.models_append` (proof elided · prova elidida)

```lean
theorem models_append (a : Assignment) (p s : FormulaCrua) :
    models a (p ++ s) ↔ models a p ∧ models a s := …
```

**theorem** `ClauseContinuation.models_veto` (proof elided · prova elidida)

```lean
theorem models_veto (a : Assignment) (c : Clause) :
    models a (veto c) ↔ ¬ holds a c := …
```

**theorem** `ClauseContinuation.sat_append_veto` (proof elided · prova elidida)

```lean
theorem sat_append_veto (p : FormulaCrua) (c : Clause) :
    SATcru (p ++ veto c) ↔ ∃ a, models a p ∧ ¬ holds a c := …
```

**theorem** `ClauseContinuation.member_veto_unsat` (proof elided · prova elidida)

```lean
theorem member_veto_unsat {p : FormulaCrua} {c : Clause} (hc : c ∈ p) :
    ¬ SATcru (p ++ veto c) := …
```

**def** `ClauseContinuation.impliesEachClause`

> Queries only use clauses literally present in the opposite prefix.

```lean
def impliesEachClause (p q : FormulaCrua) : Prop :=
  ∀ c ∈ q, ¬ SATcru (p ++ veto c)
```

**theorem** `ClauseContinuation.impliesEachClause_iff` (proof elided · prova elidida)

```lean
theorem impliesEachClause_iff (p q : FormulaCrua) :
    impliesEachClause p q ↔ ∀ a, models a p → models a q := …
```

**theorem** `ClauseContinuation.context_equivalence` (proof elided · prova elidida)

> Exactly when a pruning decision preserves the SAT bit after every continuation.

```lean
theorem context_equivalence (p q : FormulaCrua) :
    (∀ s, SATcru (p ++ s) ↔ SATcru (q ++ s)) ↔
      impliesEachClause p q ∧ impliesEachClause q p := …
```

**theorem** `ClauseContinuation.three_unit_suffixes_suffice` (proof elided · prova elidida)

> For width-three CNF every observable distinction has a suffix of at most
> three unit clauses. Empty clauses, tautologies and repetitions are allowed.

```lean
theorem three_unit_suffixes_suffice (p q : FormulaCrua)
    (wp : ∀ c ∈ p, c.length ≤ 3) (wq : ∀ c ∈ q, c.length ≤ 3) :
    (∀ s, SATcru (p ++ s) ↔ SATcru (q ++ s)) ↔
    (∀ s : FormulaCrua, s.length ≤ 3 → (∀ u ∈ s, u.length = 1) →
      (SATcru (p ++ s) ↔ SATcru (q ++ s))) := …
```

**theorem** `ClauseContinuation.empty_clause_query` (proof elided · prova elidida)

> This exact specification already contains the decision problem for the
> empty clause. A veto profile is useful only with a costed way to produce it.

```lean
theorem empty_clause_query (p : FormulaCrua) :
    impliesEachClause p [[]] ↔ ¬ SATcru p := …
```

### `TGLExt.ClauseCostTape` · v417 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClauseCostTape.lean)

**def** `GoalPNP.ClauseCostTape.rawCost`

> Number of clauses rejected by the concrete witness on the tape.

```lean
def rawCost (f : List (List (Nat × Bool))) (bs : List Bool) : Nat :=
  f.countP fun c => !(c.any fun p => bs[p.1]? == some p.2)
```

**theorem** `GoalPNP.ClauseCostTape.rawCost_eq_custoCNF` (proof elided · prova elidida)

```lean
theorem rawCost_eq_custoCNF {n : ℕ} (φ : CNF n) (x : Fin n → Bool) :
    rawCost (aFormulaNaFita φ) (aAtribuicaoNaFita x) = custoCNF φ x := …
```

**theorem** `GoalPNP.ClauseCostTape.jones_coordinate_from_tape` (proof elided · prova elidida)

> A single assignment's coefficient of the Jones product, read from its integral tape cost.

```lean
theorem jones_coordinate_from_tape {n : ℕ} (φ : CNF n) (s : ℝ)
    (v : ClauseJonesProduct.State n) (x : Fin n → Bool) :
    WithLp.ofLp (ClauseJonesProduct.product φ s v) x =
      ((Real.exp (-(s * (rawCost (aFormulaNaFita φ) (aAtribuicaoNaFita x) : ℝ))) : ℝ) : ℂ)
        * WithLp.ofLp v x := …
```

**def** `GoalPNP.ClauseCostTape.unary`

```lean
def unary (n : ℕ) : Word := List.replicate n .um
```

**def** `GoalPNP.ClauseCostTape.program`

```lean
def program : RawTotalSAT.Label → RawTotalSAT.Stmt
  | .inr .limparFormula =>
    .peek (.inr .formula) (fun v x => (v.1, x == some .fimC, v.2.2))
      (.branch (fun v => v.2.1)
        (.pop (.inr .formula) (fun v _ => v) (.push (.inl .count) (fun _ => .um)
          (.goto (fun _ => .inr .lerClausula))))
        (.pop (.inr .formula) (fun v _ => v) (.goto (fun _ => .inr .limparEntrada))))
  | .inr .escrever => .load (fun _ => RawTotalSAT.z) .halt
  | .inr l => RawTotalSAT.liftVerifier (oPrograma l)
  | .inl _ => .halt
```

**def** `GoalPNP.ClauseCostTape.machine`

```lean
def machine : FinTM2 := { RawTotalSAT.machine with
  k₁ := .inl .count
  main := .inr .preparar
  m := program }
```

**def** `GoalPNP.ClauseCostTape.marked`

```lean
def marked (n : ℕ) := RawTotalSAT.embedded [] (unary n) []
```

**def** `GoalPNP.ClauseCostTape.R`

```lean
def R (n : ℕ) (a b : RawTotalSAT.Cfg) : Prop :=
  Nonempty (StateTransition.EvalsToInTime machine.step a (some b) n)
```

**theorem** `GoalPNP.ClauseCostTape.R.one` (proof elided · prova elidida)

```lean
theorem one (h : machine.step a = some b) : R 1 a b := …
```

**theorem** `GoalPNP.ClauseCostTape.R.trans` (proof elided · prova elidida)

```lean
theorem trans (h : R n a b) (g : R m b c) : R (n+m) a c := …
```

**theorem** `GoalPNP.ClauseCostTape.R.mono` (proof elided · prova elidida)

```lean
theorem mono (h : R n a b) (e : n ≤ m) : R m a b := …
```

**def** `GoalPNP.ClauseCostTape.good`

```lean
def good : Option Rotulo → Bool
  | none | some .limparFormula | some .limparEntrada | some .escrever => false
  | _ => true
```

**theorem** `GoalPNP.ClauseCostTape.good_before` (proof elided · prova elidida)

```lean
private theorem good_before {a b : Config} (step : aMaquinaTM2.step a = some b)
    (hb : good b.l = true) : good a.l = true := …
```

**theorem** `GoalPNP.ClauseCostTape.bankUpdate` (proof elided · prova elidida)

```lean
private theorem bankUpdate (m : ℕ) (s : ∀ k, List (stackAlphabet k)) (k : PilhaK)
    (v : List (stackAlphabet k)) :
    Function.update (banks [] (unary m) [] s) (.inr k) v =
      banks [] (unary m) [] (Function.update s k v) := …
```

**theorem** `GoalPNP.ClauseCostTape.lifted` (proof elided · prova elidida)

```lean
private theorem lifted (m : ℕ) (q : aMaquinaTM2.Stmt) (v : Estado)
    (s : ∀ k, List (stackAlphabet k)) :
    TM2.stepAux (liftVerifier q) v (banks [] (unary m) [] s) = marked m (TM2.stepAux q v s) := …
```

**theorem** `GoalPNP.ClauseCostTape.sameStep` (proof elided · prova elidida)

```lean
private theorem sameStep (m : ℕ) {a b : Config} (step : aMaquinaTM2.step a = some b)
    (h : good a.l = true) : machine.step (marked m a) = some (marked m b) := …
```

**theorem** `GoalPNP.ClauseCostTape.liftSteps` (proof elided · prova elidida)

```lean
private theorem liftSteps (m k : ℕ) {a b : Config}
    (h : (flip bind aMaquinaTM2.step)^[k] (some a) = some b) (hb : good b.l = true) :
    (flip bind machine.step)^[k] (some (marked m a)) = some (marked m b) := …
```

**theorem** `GoalPNP.ClauseCostTape.liftGood` (proof elided · prova elidida)

```lean
theorem liftGood {n : ℕ} {a b : Config} (m : ℕ) (seg : Runs n a b) (h : good b.l = true) :
    R n (marked m a) (marked m b) := …
```

**def** `GoalPNP.ClauseCostTape.hit`

```lean
def hit (bs : List Bool) (p : ℕ × Bool) : Bool := bs[p.1]? == some p.2
```

**def** `GoalPNP.ClauseCostTape.clauseCost`

```lean
def clauseCost (c : List (ℕ × Bool)) : ℕ :=
  4 * (c.map Prod.fst).sum + 10 * c.length + (codificaClausula c).length + 1
```

**theorem** `GoalPNP.ClauseCostTape.encC_cons` (proof elided · prova elidida)

```lean
private theorem encC_cons (p : ℕ × Bool) (c : List (ℕ × Bool)) :
    codificaClausula (p :: c) = codificaLiteral p ++ codificaClausula c := …
```

**theorem** `GoalPNP.ClauseCostTape.costC_cons` (proof elided · prova elidida)

```lean
private theorem costC_cons (p : ℕ × Bool) (c : List (ℕ × Bool)) :
    clauseCost (p :: c) = 4*p.1 + 10 + (codificaLiteral p).length + clauseCost c := …
```

**theorem** `GoalPNP.ClauseCostTape.safeTail` (proof elided · prova elidida)

```lean
private theorem safeTail (c : List (ℕ × Bool)) (tail : Word) :
    (codificaClausula c ++ tail).head? ≠ some Simbolo.tick := …
```

**theorem** `GoalPNP.ClauseCostTape.clause_run` (proof elided · prova elidida)

> Process one clause, keep the entire witness, and charge one mark precisely upon rejection.

```lean
theorem clause_run (c : List (ℕ × Bool)) (tail : Word) (bs : List Bool) (s : Estado)
    (entry : Rotulo) (he : entry = .lerClausula ∨ entry = .proximoLiteralCheck) (m : ℕ) :
    ∃ t : Estado, R (clauseCost c)
      (marked m (cfg entry s (codificaBits bs) (codificaClausula c ++ tail) [] []))
      (marked (if c.any (hit bs) then m else m+1) (cfg .lerClausula t (codificaBits bs) tail [] [])) := …
```

**theorem** `GoalPNP.ClauseCostTape.cleanInput` (proof elided · prova elidida)

```lean
private theorem cleanInput (i : Word) (s : Estado) (m : ℕ) :
    R (i.length+2) (marked m (cfg .limparEntrada s i [] [] [])) (haltList machine (unary m)) := …
```

**def** `GoalPNP.ClauseCostTape.formulaCost`

```lean
private def formulaCost (f : List (List (ℕ × Bool))) : ℕ :=
  4*(f.flatten.map Prod.fst).sum + 10*f.flatten.length + (codificaFormula f).length + f.length
```

**theorem** `GoalPNP.ClauseCostTape.encF_cons` (proof elided · prova elidida)

```lean
private theorem encF_cons (c : List (ℕ × Bool)) (f : List (List (ℕ × Bool))) :
    codificaFormula (c::f) = codificaClausula c ++ codificaFormula f := …
```

**theorem** `GoalPNP.ClauseCostTape.costF_cons` (proof elided · prova elidida)

```lean
private theorem costF_cons (c : List (ℕ × Bool)) (f : List (List (ℕ × Bool))) :
    formulaCost (c::f) = clauseCost c + formulaCost f := …
```

**theorem** `GoalPNP.ClauseCostTape.formula_run` (proof elided · prova elidida)

```lean
private theorem formula_run (f : List (List (ℕ × Bool))) (bs : List Bool) (s : Estado) (m : ℕ) :
    R (formulaCost f + bs.length + 3) (marked m (cfg .lerClausula s (codificaBits bs) (codificaFormula f) [] []))
      (haltList machine (unary (m + rawCost f bs))) := …
```

**def** `GoalPNP.ClauseCostTape.readCost`

```lean
def readCost (p : List (List (ℕ × Bool)) × List Bool) : ℕ := rawCost p.1 p.2
```

**theorem** `GoalPNP.ClauseCostTape.outputs` (proof elided · prova elidida)

```lean
theorem outputs (f : List (List (ℕ × Bool))) (bs : List Bool) :
    Nonempty (TM2OutputsInTime machine (codificaEntrada (f,bs)) (some (unary (rawCost f bs)))
      (20*(codificaEntrada (f,bs)).length+5)) := …
```

**def** `GoalPNP.ClauseCostTape.reader`

```lean
noncomputable def reader : TM2ComputableInPolyTime codificaEntrada unary readCost where
  tm := machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.C 20 * Polynomial.X + Polynomial.C 5
  outputsFun := by
    rintro ⟨f,bs⟩
    change TM2OutputsInTime machine ((codificaEntrada (f,bs)).map id) (some ((unary (rawCost f bs)).map id)) _
    simpa only [List.map_id,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_C]
      using (Classical.choice (outputs f bs))
```

**theorem** `GoalPNP.ClauseCostTape.outputs_custoCNF` (proof elided · prova elidida)

```lean
theorem outputs_custoCNF {n : ℕ} (φ : CNF n) (x : Fin n → Bool) :
    let tape := …
```

**theorem** `GoalPNP.ClauseCostTape.jones_of_output` (proof elided · prova elidida)

> Any observed clean output supplies the exact exponent for the selected coordinate.

```lean
theorem jones_of_output {n : ℕ} (φ : CNF n) (x : Fin n → Bool) (s : ℝ)
    (v : ClauseJonesProduct.State n) {out : Word} {steps : ℕ}
    (run : TM2OutputsInTime machine (codificaEntrada (aFormulaNaFita φ,aAtribuicaoNaFita x))
      (some out) steps) :
    WithLp.ofLp (ClauseJonesProduct.product φ s v) x =
      ((Real.exp (-(s * (out.length : ℝ))) : ℝ) : ℂ) * WithLp.ofLp v x := …
```

### `TGLExt.ClauseCoverDP` · v417 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClauseCoverDP.lean)

**abbrev** `GoalPNP.ClauseCoverDP.Mask`

```lean
abbrev Mask (m : ℕ) := Finset (Fin m)
```

**abbrev** `GoalPNP.ClauseCoverDP.Frontier`

```lean
abbrev Frontier (m : ℕ) := Finset (Mask m)
```

**abbrev** `GoalPNP.ClauseCoverDP.peel`

```lean
abbrev peel := UnaryColumns.peel
```

**abbrev** `GoalPNP.ClauseCoverDP.peelClause`

```lean
abbrev peelClause := UnaryColumns.peelClause
```

**abbrev** `GoalPNP.ClauseCoverDP.hits`

```lean
abbrev hits := UnaryColumns.hits
```

**def** `GoalPNP.ClauseCoverDP.row`

```lean
def row (p : FormulaCrua) (i : Fin m) : Clause := p[i.val]?.getD []
```

**def** `GoalPNP.ClauseCoverDP.present`

```lean
def present (m : ℕ) (p : FormulaCrua) : Mask m := Finset.univ.filter (fun i => i.val < p.length)
```

**def** `GoalPNP.ClauseCoverDP.initial`

```lean
def initial (m : ℕ) (p : FormulaCrua) : Frontier m := {present m p}
```

**def** `GoalPNP.ClauseCoverDP.advance`

> Histories with the same remaining clauses have a common successor.

```lean
def advance (f : Frontier m) (hf ht : Mask m) : Frontier m :=
  f.image (· \ hf) ∪ f.image (· \ ht)
```

**theorem** `GoalPNP.ClauseCoverDP.mem_advance` (proof elided · prova elidida)

```lean
theorem mem_advance (f : Frontier m) (hf ht z : Mask m) :
    z ∈ advance f hf ht ↔ ∃ s ∈ f, ∃ b : Bool, z = s \ (if b then ht else hf) := …
```

**theorem** `GoalPNP.ClauseCoverDP.mem_peelClause` (proof elided · prova elidida)

```lean
private theorem mem_peelClause (c : Clause) (i : ℕ) (b : Bool) :
    (i,b) ∈ peelClause c ↔ (i+1,b) ∈ c := …
```

**theorem** `GoalPNP.ClauseCoverDP.peel_row` (proof elided · prova elidida)

```lean
private theorem peel_row (p : FormulaCrua) (i : Fin m) :
    row (peel p) i = peelClause (row p i) := …
```

**def** `GoalPNP.ClauseCoverDP.prepend`

```lean
private def prepend (b : Bool) (x : Assignment) : Assignment
  | 0 => b
  | i+1 => x i
```

**theorem** `GoalPNP.ClauseCoverDP.read_row` (proof elided · prova elidida)

```lean
private theorem read_row (p : FormulaCrua) (i : Fin m) (b : Bool) (x : Assignment) :
    holds (prepend b x) (row p i) ↔ i ∈ hits m p b ∨ holds x (row (peel p) i) := …
```

**def** `GoalPNP.ClauseCoverDP.Outcome`

> A mask is the exact collection of failed clauses for one history and assignment.

```lean
def Outcome (p : FormulaCrua) (f : Frontier m) (z : Mask m) : Prop :=
  ∃ s ∈ f, ∃ x : Assignment, ∀ i, i ∈ z ↔ i ∈ s ∧ ¬ holds x (row p i)
```

**theorem** `GoalPNP.ClauseCoverDP.step_outcome` (proof elided · prova elidida)

```lean
theorem step_outcome (p : FormulaCrua) (f : Frontier m) (z : Mask m) :
    Outcome (peel p) (advance f (hits m p false) (hits m p true)) z ↔ Outcome p f z := …
```

**def** `GoalPNP.ClauseCoverDP.Viable`

```lean
def Viable (p : FormulaCrua) (f : Frontier m) : Prop := Outcome p f ∅
```

**theorem** `GoalPNP.ClauseCoverDP.step_iff` (proof elided · prova elidida)

```lean
theorem step_iff (p : FormulaCrua) (f : Frontier m) :
    Viable (peel p) (advance f (hits m p false) (hits m p true)) ↔ Viable p f := …
```

**theorem** `GoalPNP.ClauseCoverDP.viable_models` (proof elided · prova elidida)

```lean
theorem viable_models (p : FormulaCrua) (f : Frontier m) :
    Viable p f ↔ ∃ s ∈ f, ∃ x : Assignment, ∀ i ∈ s, holds x (row p i) := …
```

**theorem** `GoalPNP.ClauseCoverDP.initial_iff` (proof elided · prova elidida)

```lean
theorem initial_iff (p : FormulaCrua) (cap : p.length ≤ m) :
    Viable p (initial m p) ↔ SATcru p := …
```

**theorem** `GoalPNP.ClauseCoverDP.terminal_outcome` (proof elided · prova elidida)

```lean
theorem terminal_outcome (p : FormulaCrua) (f : Frontier m) (z : Mask m)
    (empty : ∀ c ∈ p, c = []) : Outcome p f z ↔ z ∈ f := …
```

**theorem** `GoalPNP.ClauseCoverDP.terminal_iff` (proof elided · prova elidida)

```lean
theorem terminal_iff (p : FormulaCrua) (f : Frontier m) (empty : ∀ c ∈ p, c = []) :
    Viable p f ↔ ∅ ∈ f := …
```

**theorem** `GoalPNP.ClauseCoverDP.frontier_size` (proof elided · prova elidida)

```lean
theorem frontier_size (f : Frontier m) : f.card ≤ 2^m := …
```

### `TGLExt.ClauseCoverDigit` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClauseCoverDigit.lean)

**def** `GoalPNP.ClauseCoverDigit.ok`

```lean
private def ok (x : Assignment) (c : Clause) : Bool := c.any fun l => x l.1 == l.2
```

**def** `GoalPNP.ClauseCoverDigit.rawCost`

```lean
private def rawCost (p : FormulaCrua) (x : Assignment) := p.countP fun c => !(ok x c)
```

**def** `GoalPNP.ClauseCoverDigit.failed`

```lean
private def failed (m : ℕ) (p : FormulaCrua) (x : Assignment) : Mask m :=
  Finset.univ.filter (fun i => i.val < p.length ∧ ok x (row p i) = false)
```

**theorem** `GoalPNP.ClauseCoverDigit.failed_card` (proof elided · prova elidida)

```lean
private theorem failed_card (m : ℕ) (p : FormulaCrua) (x : Assignment) (cap : p.length ≤ m) :
    (failed m p x).card = rawCost p x := …
```

**theorem** `GoalPNP.ClauseCoverDigit.failed_mem` (proof elided · prova elidida)

```lean
private theorem failed_mem (p : FormulaCrua) (x : Assignment) (i : Fin m) :
    i ∈ failed m p x ↔ i ∈ present m p ∧ ¬ holds x (row p i) := …
```

**theorem** `GoalPNP.ClauseCoverDigit.outcome_initial` (proof elided · prova elidida)

```lean
private theorem outcome_initial (p : FormulaCrua) (z : Mask m) :
    Outcome p (initial m p) z ↔ ∃ x : Assignment, z = failed m p x := …
```

**def** `GoalPNP.ClauseCoverDigit.lifted`

```lean
private def lifted (p : FormulaCrua) (y : Fin (nomesDaFita p) → Bool) (i : ℕ) :=
  y (comoNome _ (nomesDaFita_pos p) i)
```

**theorem** `GoalPNP.ClauseCoverDigit.typed_raw` (proof elided · prova elidida)

```lean
private theorem typed_raw (p : FormulaCrua) (y : Fin (nomesDaFita p) → Bool) :
    custoCNF (paraCNF p) y = rawCost p (lifted p y) := …
```

**theorem** `GoalPNP.ClauseCoverDigit.witness_raw` (proof elided · prova elidida)

```lean
private theorem witness_raw (p : FormulaCrua) (x : Assignment) :
    custoCNF (paraCNF p) (fun i => x i.val) = rawCost p x := …
```

**theorem** `GoalPNP.ClauseCoverDigit.initial_cost_iff` (proof elided · prova elidida)

```lean
theorem initial_cost_iff (p : FormulaCrua) (cap : p.length ≤ m) (j : ℕ) :
    (∃ z : Mask m, Outcome p (initial m p) z ∧ z.card ≤ j) ↔
      ∃ x, custoCNF (paraCNF p) x ≤ j := …
```

**def** `GoalPNP.ClauseCoverDigit.within`

```lean
def within (f : Frontier m) (j : ℕ) : Bool := decide ((f.filter (fun s => s.card ≤ j)).Nonempty)
```

**theorem** `GoalPNP.ClauseCoverDigit.within_iff` (proof elided · prova elidida)

```lean
private theorem within_iff (f : Frontier m) (j : ℕ) :
    within f j = true ↔ ∃ s ∈ f, s.card ≤ j := …
```

**def** `GoalPNP.ClauseCoverDigit.terminalDigit`

```lean
def terminalDigit (f : Frontier m) : Fin 5 :=
  if within f 0 then 4 else if within f 1 then 2 else if within f 3 then 1 else 0
```

**theorem** `GoalPNP.ClauseCoverDigit.digit_of_outcomes` (proof elided · prova elidida)

```lean
theorem digit_of_outcomes (p : FormulaCrua) (cap : p.length ≤ m) (f : Frontier m)
    (complete : ∀ z, z ∈ f ↔ Outcome p (initial m p) z) :
    terminalDigit f = FactorPeakReader.digit p := …
```

### `TGLExt.ClauseCoverWidth` · v417 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClauseCoverWidth.lean)

**def** `GoalPNP.ClauseCoverWidth.units`

> One positive and one negative unit clause per variable, numbered from one.

```lean
def units (r : ℕ) : FormulaCrua := List.ofFn fun j : Fin (r+r) =>
  if j.val < r then [(j.val+1,true)] else [(j.val-r+1,false)]
```

**def** `GoalPNP.ClauseCoverWidth.extension`

```lean
private def extension {r : ℕ} (x : Fin r → Bool) (v : ℕ) : Bool :=
  if h : v-1 < r then x ⟨v-1,h⟩ else false
```

**def** `GoalPNP.ClauseCoverWidth.failed`

```lean
private noncomputable def failed {r : ℕ} (x : Fin r → Bool) : Mask (r+r) := by
  classical
  exact Finset.univ.filter fun j => ¬ holds (extension x) (row (units r) j)
```

**theorem** `GoalPNP.ClauseCoverWidth.positive_mem` (proof elided · prova elidida)

```lean
private theorem positive_mem {r : ℕ} (x : Fin r → Bool) (i : Fin r) :
    (⟨i.val,by omega⟩ : Fin (r+r)) ∈ failed x ↔ x i = false := …
```

**theorem** `GoalPNP.ClauseCoverWidth.negative_mem` (proof elided · prova elidida)

```lean
private theorem negative_mem {r : ℕ} (x : Fin r → Bool) (i : Fin r) :
    (⟨r+i.val,by omega⟩ : Fin (r+r)) ∈ failed x ↔ x i = true := …
```

**theorem** `GoalPNP.ClauseCoverWidth.subset_rigid` (proof elided · prova elidida)

```lean
private theorem subset_rigid {r : ℕ} (x y : Fin r → Bool) (h : failed x ⊆ failed y) :
    x = y := …
```

**theorem** `GoalPNP.ClauseCoverWidth.failed_injective` (proof elided · prova elidida)

```lean
private theorem failed_injective (r : ℕ) : Function.Injective (@failed r) := …
```

**theorem** `GoalPNP.ClauseCoverWidth.failed_outcome` (proof elided · prova elidida)

```lean
private theorem failed_outcome {r : ℕ} (x : Fin r → Bool) :
    Outcome (units r) (initial (r+r) (units r)) (failed x) := …
```

**theorem** `GoalPNP.ClauseCoverWidth.every_outcome` (proof elided · prova elidida)

```lean
private theorem every_outcome {r : ℕ} (z : Mask (r+r))
    (hz : Outcome (units r) (initial (r+r) (units r)) z) :
    ∃ x : Fin r → Bool, failed x = z := …
```

**theorem** `GoalPNP.ClauseCoverWidth.attainable_width` (proof elided · prova elidida)

> Every full assignment leaves a different exact mask of failed clauses.

```lean
theorem attainable_width (r : ℕ) (f : Frontier (r+r))
    (complete : ∀ z, z ∈ f ↔ Outcome (units r) (initial (r+r) (units r)) z) :
    2^r ≤ f.card := …
```

**theorem** `GoalPNP.ClauseCoverWidth.attainable_antichain` (proof elided · prova elidida)

> The attained masks form a full antichain. No additional attainable mask can dominate one.

```lean
theorem attainable_antichain (r : ℕ) (f : Frontier (r+r))
    (complete : ∀ z, z ∈ f ↔ Outcome (units r) (initial (r+r) (units r)) z) :
    ∃ e : (Fin r → Bool) ≃ ↥f, ∀ x y, (e x).val ⊆ (e y).val → x = y := …
```

**theorem** `GoalPNP.ClauseCoverWidth.tape_bound` (proof elided · prova elidida)

> Both signs use at most r unary ticks, plus a sign and a clause separator.

```lean
theorem tape_bound (r : ℕ) :
    (codificaSoFormula (units r)).length ≤ (r+r)*(r+2)+2 := …
```

### `TGLExt.ClauseJonesProduct` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClauseJonesProduct.lean)

**abbrev** `GoalPNP.ClauseJonesProduct.State`

```lean
abbrev State (n : ℕ) := EuclideanSpace ℂ (Fin n → Bool)
```

**abbrev** `GoalPNP.ClauseJonesProduct.Op`

```lean
abbrev Op (n : ℕ) := State n →L[ℂ] State n
```

**def** `GoalPNP.ClauseJonesProduct.projection`

```lean
def projection (c : (Fin n → Bool) → ℕ) : Op n :=
  Matrix.toEuclideanCLM (𝕜 := ℂ) (nomeDasSolucoes c).P
```

**theorem** `GoalPNP.ClauseJonesProduct.projection_idem` (proof elided · prova elidida)

```lean
theorem projection_idem (c : (Fin n → Bool) → ℕ) : projection c * projection c = projection c := …
```

**theorem** `GoalPNP.ClauseJonesProduct.projection_selfAdjoint` (proof elided · prova elidida)

```lean
theorem projection_selfAdjoint (c : (Fin n → Bool) → ℕ) : IsSelfAdjoint (projection c) := …
```

**theorem** `GoalPNP.ClauseJonesProduct.projection_coordinate` (proof elided · prova elidida)

```lean
private theorem projection_coordinate (c : (Fin n → Bool) → ℕ) (v : State n) (x : Fin n → Bool) :
    WithLp.ofLp (projection c v) x = if c x = 0 then WithLp.ofLp v x else 0 := …
```

**def** `GoalPNP.ClauseJonesProduct.factor`

```lean
def factor (D : Clausula n) (s : ℝ) : Op n := jonesU (projection (oIf D)) 1 s
```

**theorem** `GoalPNP.ClauseJonesProduct.factor_coordinate` (proof elided · prova elidida)

```lean
private theorem factor_coordinate (D : Clausula n) (s : ℝ) (v : State n) (x : Fin n → Bool) :
    WithLp.ofLp (factor D s v) x =
      ((if satisfeita D x then (1 : ℝ) else Real.exp (-s) : ℝ) : ℂ) * WithLp.ofLp v x := …
```

**def** `GoalPNP.ClauseJonesProduct.product`

> The product acts on the complete assignment space before applying the inscription.

```lean
def product (φ : CNF n) (s : ℝ) : Op n := (φ.map (factor · s)).prod
```

**theorem** `GoalPNP.ClauseJonesProduct.product_eq_travaOp` (proof elided · prova elidida)

```lean
theorem product_eq_travaOp (φ : CNF n) (s : ℝ) :
    product φ s = travaOp (custoCNF φ) s := …
```

**theorem** `GoalPNP.ClauseJonesProduct.solution_component` (proof elided · prova elidida)

> The projected component stays exactly the solution projection for all finite times,
> including on unsatisfiable formulas and on the empty conjunction.

```lean
theorem solution_component (φ : CNF n) (s : ℝ) :
    projection (custoCNF φ) * product φ s = projection (custoCNF φ) := …
```

**theorem** `GoalPNP.ClauseJonesProduct.component_eq_Jones_return` (proof elided · prova elidida)

> This is the same component as the stationary single-projection Jones return,
> after transporting the matrix to the assignment Hilbert space.

```lean
theorem component_eq_Jones_return (φ : CNF n) (s r t : ℝ) :
    let P := …
```

**theorem** `GoalPNP.ClauseJonesProduct.inscribed_product` (proof elided · prova elidida)

```lean
theorem inscribed_product (φ : CNF n) (s : ℝ) :
    (inscricao C).comp ((product φ s).comp (ContinuousLinearMap.adjoint (inscricao C))) =
      travaInscrita C (custoCNF φ) s := …
```

**theorem** `GoalPNP.ClauseJonesProduct.read_inscribed_product` (proof elided · prova elidida)

```lean
theorem read_inscribed_product (φ : CNF n) (s : ℝ) :
    TheKeyIsTheReader.reader C
      ((inscricao C).comp ((product φ s).comp (ContinuousLinearMap.adjoint (inscricao C)))) =
      ((particao (custoCNF φ) s / (2 : ℝ)^n : ℝ) : ℂ) := …
```

### `TGLExt.CleanClockedOutput` · v417 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CleanClockedOutput.lean)

**abbrev** `GoalPNP.CleanClockedOutput.Banks`

```lean
private abbrev Banks := (k : M.K) → List (M.Γ k)
```

**abbrev** `GoalPNP.CleanClockedOutput.Reg`

```lean
private abbrev Reg := Bool × Bool × M.σ
```

**abbrev** `GoalPNP.CleanClockedOutput.Phase`

```lean
private abbrev Phase := Option (Option M.Λ)
```

**abbrev** `GoalPNP.CleanClockedOutput.Stmt`

```lean
private abbrev Stmt := TM2.Stmt M.Γ (Phase M) (Reg M)
```

**abbrev** `GoalPNP.CleanClockedOutput.Config`

```lean
private abbrev Config := TM2.Cfg M.Γ (Phase M) (Reg M)
```

**def** `GoalPNP.CleanClockedOutput.lift`

```lean
private def lift : M.Stmt → Stmt M
  | .push k f q => push k (fun r => f r.2.2) (lift q)
  | .pop k f q => pop k (fun r x => (false, false, f r.2.2 x)) (lift q)
  | .peek k f q => peek k (fun r x => (false, false, f r.2.2 x)) (lift q)
  | .load f q => load (fun r => (false, false, f r.2.2)) (lift q)
  | .branch b q t => branch (fun r => b r.2.2) (lift q) (lift t)
  | .goto f => goto (fun r => some (some (f r.2.2)))
  | .halt => goto (fun _ => some none)
```

**def** `GoalPNP.CleanClockedOutput.embed`

```lean
def embed (c : M.Cfg) : Config M := ⟨some (some c.l), (false,false,c.var), c.stk⟩
```

**def** `GoalPNP.CleanClockedOutput.drain`

```lean
private def drain : List M.K → Stmt M
  | [] => push M.k₁ (fun r => out.symm r.2.1)
      (load (fun _ => (false,false,M.initialState)) halt)
  | k :: ks => pop k (fun r a => (a.isSome,r.2))
      (branch Prod.fst (load (fun _ => (false,false,M.initialState)) (goto fun _ => none))
          (drain ks))
```

**def** `GoalPNP.CleanClockedOutput.machine`

> Each cleanup jump removes one symbol from the first nonempty bank. A complete
> scan of empty banks writes the verdict and resets the finite register.

```lean
noncomputable def machine : FinTM2 where
  K := M.K
  k₀ := M.k₀
  k₁ := M.k₁
  Γ := M.Γ
  Γk₀Fin := M.Γk₀Fin
  Λ := Phase M
  main := some (some M.main)
  σ := Reg M
  initialState := (false,false,M.initialState)
  m
    | some (some l) => lift M (M.m l)
    | some none => pop M.k₁
        (fun r a => (false, ready r.2.2 && (a.map out == some true), M.initialState))
        (goto fun _ => none)
    | none => drain M out (Finset.univ : Finset M.K).toList
```

**def** `GoalPNP.CleanClockedOutput.tick`

```lean
private def tick (c : Option (Config M)) := c.bind (machine M out ready).step
```

**theorem** `GoalPNP.CleanClockedOutput.lift_aux` (proof elided · prova elidida)

```lean
private theorem lift_aux (q : M.Stmt) (v : M.σ) (s : Banks M) :
    TM2.stepAux (lift M q) (false,false,v) s = embed M (TM2.stepAux q v s) := …
```

**theorem** `GoalPNP.CleanClockedOutput.sim_step` (proof elided · prova elidida)

```lean
private theorem sim_step {c d : M.Cfg} (h : M.step c = some d) :
    tick M out ready (some (embed M c)) = some (embed M d) := …
```

**theorem** `GoalPNP.CleanClockedOutput.sim_run` (proof elided · prova elidida)

```lean
private theorem sim_run (n : ℕ) (c d : M.Cfg)
    (h : (fun z : Option M.Cfg => z.bind M.step)^[n] (some c) = some d) :
    (tick M out ready)^[n] (some (embed M c)) = some (embed M d) := …
```

**def** `GoalPNP.CleanClockedOutput.banksMass`

```lean
private def banksMass (s : Banks M) : ℕ := ∑ k, (s k).length
```

**def** `GoalPNP.CleanClockedOutput.popFirst`

```lean
private def popFirst : List M.K → Banks M → Option (Banks M)
  | [], _ => none
  | k :: ks, s => if (s k).isEmpty then popFirst ks s
      else some (Function.update s k (s k).tail)
```

**theorem** `GoalPNP.CleanClockedOutput.popFirst_none` (proof elided · prova elidida)

```lean
private theorem popFirst_none (ks : List M.K) (s : Banks M) :
    popFirst M ks s = none ↔ ∀ k ∈ ks, s k = [] := …
```

**theorem** `GoalPNP.CleanClockedOutput.mass_strict` (proof elided · prova elidida)

```lean
private theorem mass_strict {ks : List M.K} {s t : Banks M} (h : popFirst M ks s = some t) :
    banksMass M t < banksMass M s := …
```

**def** `GoalPNP.CleanClockedOutput.cleaning`

```lean
private def cleaning (b : Bool) (s : Banks M) : Config M :=
  ⟨some none,(false,b,M.initialState),s⟩
```

**def** `GoalPNP.CleanClockedOutput.written`

```lean
private def written (b : Bool) (s : Banks M) : Config M :=
  ⟨none,(false,false,M.initialState),Function.update s M.k₁ (out.symm b :: s M.k₁)⟩
```

**theorem** `GoalPNP.CleanClockedOutput.drain_spec` (proof elided · prova elidida)

```lean
private theorem drain_spec (ks : List M.K) (b : Bool) (s : Banks M) :
    TM2.stepAux (drain M out ks) (false,b,M.initialState) s =
      match popFirst M ks s with
      | none => written M out b s
      | some t => cleaning M false t := …
```

**def** `GoalPNP.CleanClockedOutput.keys`

```lean
private def keys := (Finset.univ : Finset M.K).toList
```

**theorem** `GoalPNP.CleanClockedOutput.none_iff` (proof elided · prova elidida)

```lean
private theorem none_iff (s : Banks M) : popFirst M (keys M) s = none ↔ ∀ k, s k = [] := …
```

**def** `GoalPNP.CleanClockedOutput.allEmpty`

```lean
private def allEmpty (s : Banks M) : Bool := (keys M).all (fun k => (s k).isEmpty)
```

**theorem** `GoalPNP.CleanClockedOutput.empty_iff` (proof elided · prova elidida)

```lean
private theorem empty_iff (s : Banks M) : allEmpty M s = true ↔ ∀ k, s k = [] := …
```

**theorem** `GoalPNP.CleanClockedOutput.written_clean` (proof elided · prova elidida)

```lean
private theorem written_clean (s : Banks M) (b : Bool) (h : ∀ k, s k = []) :
    written M out b s = haltList (machine M out ready) [out.symm b] := …
```

**theorem** `GoalPNP.CleanClockedOutput.drain_run` (proof elided · prova elidida)

```lean
private theorem drain_run (b : Bool) (s : Banks M) :
    ∃ n ≤ banksMass M s + 1, (tick M out ready)^[n] (some (cleaning M b s)) =
      some (haltList (machine M out ready) [out.symm (b && allEmpty M s)]) := …
```

**def** `GoalPNP.CleanClockedOutput.remaining`

```lean
private def remaining (s : Banks M) := Function.update s M.k₁ (s M.k₁).tail
```

**def** `GoalPNP.CleanClockedOutput.before`

```lean
private def before (v : M.σ) (s : Banks M) := ready v && ((s M.k₁).head?.map out == some true)
```

**theorem** `GoalPNP.CleanClockedOutput.cleanup` (proof elided · prova elidida)

> Read the status register, test the output head, then drain *all* banks.
> A stray work symbol or output tail flips the verdict to false.

```lean
theorem cleanup (v : M.σ) (s : Banks M) :
    ∃ n ≤ banksMass M (remaining M s) + 2,
      (tick M out ready)^[n] (some (embed M ⟨none,v,s⟩)) =
        some (haltList (machine M out ready)
          [out.symm (before M out ready v s && allEmpty M (remaining M s))]) := …
```

**theorem** `GoalPNP.CleanClockedOutput.banks_legal` (proof elided · prova elidida)

```lean
private theorem banks_legal (s : Banks M) (v : M.σ) :
    (before M out ready v s && allEmpty M (remaining M s)) = true ↔
      ready v = true ∧ s = (haltList M [out.symm true]).stk := …
```

**theorem** `GoalPNP.CleanClockedOutput.remaining_le` (proof elided · prova elidida)

```lean
private theorem remaining_le (s : Banks M) (k : M.K) :
    ((remaining M s) k).length ≤ (s k).length := …
```

**theorem** `GoalPNP.CleanClockedOutput.mass_le` (proof elided · prova elidida)

```lean
private theorem mass_le (s : Banks M) (h : ℕ) (hs : ∀ k, (s k).length ≤ h) :
    banksMass M (remaining M s) ≤ Fintype.card M.K * h := …
```

**abbrev** `GoalPNP.CleanClockedOutput.clock`

```lean
abbrev clock := ClockedVerifierTM2.machine D.tm
```

**def** `GoalPNP.CleanClockedOutput.readyClock`

```lean
def readyClock (v : (clock D).σ) : Bool :=
  v.1 && decide (v.2 = D.tm.initialState)
```

**def** `GoalPNP.CleanClockedOutput.totalMachine`

```lean
noncomputable def totalMachine := machine (clock D) D.outputAlphabet (readyClock D)
```

**def** `GoalPNP.CleanClockedOutput.loaded`

> The loader fills only the distinguished unary bank besides the ordinary input.
> All finite control fields equal the entry point of the total machine.

```lean
def loaded (input : List Γ) (fuel : ℕ) : (totalMachine D).Cfg :=
  embed (clock D) (ClockedVerifierTM2.prepared D.tm (List.replicate fuel ())
    (initList D.tm (input.map D.inputAlphabet.symm)))
```

**def** `GoalPNP.CleanClockedOutput.atDeadline`

```lean
private def atDeadline (c : D.tm.Cfg) : (clock D).Cfg :=
  ⟨none, (c.l.isNone,c.var),fun k => match k with | .inl _ => [] | .inr i => c.stk i⟩
```

**theorem** `GoalPNP.CleanClockedOutput.raw_deadline` (proof elided · prova elidida)

```lean
private theorem raw_deadline (fuel : ℕ) (c : D.tm.Cfg) :
    (ClockedVerifierTM2.tick D.tm)^[fuel+1]
      (some (ClockedVerifierTM2.prepared D.tm (List.replicate fuel ()) c)) =
      some (atDeadline D ((stutterStep D.tm)^[fuel] c)) := …
```

**theorem** `GoalPNP.CleanClockedOutput.correct_bit` (proof elided · prova elidida)

```lean
private theorem correct_bit (c : D.tm.Cfg) :
    (before (clock D) D.outputAlphabet (readyClock D) (atDeadline D c).var (atDeadline D c).stk
      && allEmpty (clock D) (remaining (clock D) (atDeadline D c).stk)) =
        ClockedVerifierSemantics.clean D c := …
```

**theorem** `GoalPNP.CleanClockedOutput.total_from_loaded` (proof elided · prova elidida)

> Total physical output, for a preloaded input, on every byte word including
> unhalted, malformed, or dirty verifier runs. The cleanup budget counts every bank.

```lean
theorem total_from_loaded (input : List Γ) (fuel : ℕ) :
    ∃ steps ≤ fuel + 3 + Fintype.card (clock D).K * (input.length + fuel * maxPushesPerStep D.tm),
      (fun z : Option (totalMachine D).Cfg => z.bind (totalMachine D).step)^[steps]
        (some (loaded D input fuel)) = some (haltList (totalMachine D)
          [D.outputAlphabet.symm (ClockedVerifierSemantics.runBit D input fuel)]) := …
```

### `TGLExt.ClockInputLoader` · v417 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClockInputLoader.lean)

**def** `GoalPNP.ClockInputLoader.machine`

> All packed cells are first reversed; the second pass sends each cell to its
> own machine stack. The relative order of all data is restored, even if the
> unary fuel cells and input cells occur interleaved.

```lean
def machine : FinTM2 where
  K := Sum Bool M.K
  k₀ := .inl false
  k₁ := .inr M.k₁
  Γ := Cell M (Option Γ)
  Λ := Label M
  main := .inl none
  σ := Reg M (Option Γ)
  initialState := (none, M.initialState)
  m
    | .inr l => liftCode M (Option Γ) (M.m l)
    | .inl none => pop (.inl false) (fun r s => (s, r.2))
        (branch (fun r => r.1.isSome)
          (push (.inl true) (fun r => r.1.getD none) (again M none))
          (again M (some true)))
    | .inl (some _) => pop (.inl true) (fun r s => (s, r.2))
        (branch (fun r => r.1.isSome)
          (branch (fun r => (r.1.getD none).isSome)
            (push (.inr M.k₀) (fun r => read ((r.1.getD none).getD fallback)) (again M (some true)))
            (push (.inr fuel) (fun _ => mark) (again M (some true))))
          (goto fun _ => .inr M.main))
```

**def** `GoalPNP.ClockInputLoader.ticks`

```lean
def ticks (w : List (Option Γ)) := (w.filter Option.isNone).length
```

**def** `GoalPNP.ClockInputLoader.contents`

```lean
def contents (f : ℕ) (w : List (M.Γ M.k₀)) : ∀ k, List (M.Γ k) :=
  Function.update (Function.update (fun _ => []) fuel (List.replicate f mark)) M.k₀ w
```

**def** `GoalPNP.ClockInputLoader.entry`

```lean
def entry (f : ℕ) (w : List (M.Γ M.k₀)) : M.Cfg :=
  ⟨some M.main, M.initialState, contents M fuel mark f w⟩
```

**def** `GoalPNP.ClockInputLoader.stage`

```lean
private def stage (p : Option Bool) (raw temp : List (Option Γ))
    (f : ℕ) (w : List (M.Γ M.k₀)) : Config M (Option Γ) :=
  ⟨some (.inl p), (none, M.initialState), banks M raw temp (contents M fuel mark f w)⟩
```

**theorem** `GoalPNP.ClockInputLoader.raw_update` (proof elided · prova elidida)

```lean
private theorem raw_update (a b a' : List (Option Γ)) (s : ∀ k, List (M.Γ k)) :
    Function.update (banks M a b s) (.inl false) a' = banks M a' b s := …
```

**theorem** `GoalPNP.ClockInputLoader.temp_update` (proof elided · prova elidida)

```lean
private theorem temp_update (a b b' : List (Option Γ)) (s : ∀ k, List (M.Γ k)) :
    Function.update (banks M a b s) (.inl true) b' = banks M a b' s := …
```

**theorem** `GoalPNP.ClockInputLoader.fresh_tick` (proof elided · prova elidida)

```lean
private theorem fresh_tick (h : fuel ≠ M.k₀) (f : ℕ) (w : List (M.Γ M.k₀)) :
    Function.update (contents M fuel mark f w) fuel (mark :: contents M fuel mark f w fuel) =
      contents M fuel mark (f+1) w := …
```

**theorem** `GoalPNP.ClockInputLoader.fresh_data` (proof elided · prova elidida)

```lean
private theorem fresh_data (v : M.Γ M.k₀) (f : ℕ) (w : List (M.Γ M.k₀)) :
    Function.update (contents M fuel mark f w) M.k₀ (v :: contents M fuel mark f w M.k₀) =
      contents M fuel mark f (v :: w) := …
```

**abbrev** `GoalPNP.ClockInputLoader.step`

```lean
abbrev step (c : Option (Config M (Option Γ))) : Option (Config M (Option Γ)) :=
  c.bind (machine M fuel mark fallback read).step
```

**theorem** `GoalPNP.ClockInputLoader.scan` (proof elided · prova elidida)

```lean
private theorem scan (s : Option Γ) (w a : List (Option Γ)) :
    step M fuel mark fallback read (some (stage M fuel mark none (s :: w) a 0 [])) =
      some (stage M fuel mark none w (s :: a) 0 []) := …
```

**theorem** `GoalPNP.ClockInputLoader.scan_end` (proof elided · prova elidida)

```lean
private theorem scan_end (a : List (Option Γ)) :
    step M fuel mark fallback read (some (stage M fuel mark none [] a 0 [])) =
      some (stage M fuel mark (some true) [] a 0 []) := …
```

**theorem** `GoalPNP.ClockInputLoader.read_mark` (proof elided · prova elidida)

```lean
private theorem read_mark (h : fuel ≠ M.k₀) (a : List (Option Γ)) (f : ℕ) (w : List (M.Γ M.k₀)) :
    step M fuel mark fallback read (some (stage M fuel mark (some true) [] (none :: a) f w)) =
      some (stage M fuel mark (some true) [] a (f+1) w) := …
```

**theorem** `GoalPNP.ClockInputLoader.read_data` (proof elided · prova elidida)

```lean
private theorem read_data (x : Γ) (a : List (Option Γ)) (f : ℕ) (w : List (M.Γ M.k₀)) :
    step M fuel mark fallback read (some (stage M fuel mark (some true) [] (some x :: a) f w)) =
      some (stage M fuel mark (some true) [] a f (read x :: w)) := …
```

**theorem** `GoalPNP.ClockInputLoader.read_end` (proof elided · prova elidida)

```lean
private theorem read_end (f : ℕ) (w : List (M.Γ M.k₀)) :
    step M fuel mark fallback read (some (stage M (Γ := Γ) fuel mark (some true) [] [] f w)) =
      some (embed M (Option Γ) (entry M fuel mark f w)) := …
```

**theorem** `GoalPNP.ClockInputLoader.scan_run` (proof elided · prova elidida)

```lean
private theorem scan_run (w a : List (Option Γ)) :
    (step M fuel mark fallback read)^[w.length+1] (some (stage M fuel mark none w a 0 [])) =
      some (stage M fuel mark (some true) [] (w.reverse ++ a) 0 []) := …
```

**theorem** `GoalPNP.ClockInputLoader.read_run` (proof elided · prova elidida)

```lean
private theorem read_run (h : fuel ≠ M.k₀) (a : List (Option Γ)) (f : ℕ) (w : List (M.Γ M.k₀)) :
    (step M fuel mark fallback read)^[a.length+1]
      (some (stage M fuel mark (some true) [] a f w)) =
      some (embed M (Option Γ)
        (entry M fuel mark (ticks a + f) ((a.filterMap id).reverse.map read ++ w))) := …
```

**theorem** `GoalPNP.ClockInputLoader.starts` (proof elided · prova elidida)

```lean
private theorem starts (packed : List (Option Γ)) :
    initList (machine M fuel mark fallback read) packed = stage M fuel mark none packed [] 0 [] := …
```

**theorem** `GoalPNP.ClockInputLoader.prepared` (proof elided · prova elidida)

> An actual TM2 loads any packed word and starts the supplied machine in
> exactly two passes plus the two end-of-pass moves.

```lean
theorem prepared (h : fuel ≠ M.k₀) (packed : List (Option Γ)) :
    (step M fuel mark fallback read)^[2*packed.length+2]
      (some (initList (machine M fuel mark fallback read) packed)) =
      some (embed M (Option Γ)
        (entry M fuel mark (ticks packed) ((packed.filterMap id).map read))) := …
```

**theorem** `GoalPNP.ClockInputLoader.embedded_step` (proof elided · prova elidida)

```lean
private theorem embedded_step (c : Option M.Cfg) :
    step M fuel mark fallback read (c.map (embed M (Option Γ))) =
      (c.bind M.step).map (embed M (Option Γ)) := …
```

**theorem** `GoalPNP.ClockInputLoader.embedded_steps` (proof elided · prova elidida)

```lean
private theorem embedded_steps (n : ℕ) (c : Option M.Cfg) :
    (step M fuel mark fallback read)^[n] (c.map (embed M (Option Γ))) =
      ((fun o : Option M.Cfg => o.bind M.step)^[n] c).map (embed M (Option Γ)) := …
```

**theorem** `GoalPNP.ClockInputLoader.ends` (proof elided · prova elidida)

```lean
private theorem ends (out : List (M.Γ M.k₁)) :
    haltList (machine M fuel mark fallback read) out = embed M (Option Γ) (haltList M out) := …
```

**def** `GoalPNP.ClockInputLoader.outputs`

> Glue any exact run from the prepared configuration to the loading run,
> with a standard input, clean output and the full cost of loading included.

```lean
def outputs (h : fuel ≠ M.k₀) (packed : List (Option Γ)) (out : List (M.Γ M.k₁)) (t : ℕ)
    (run : ((fun o : Option M.Cfg => o.bind M.step)^[t]
      (some (entry M fuel mark (ticks packed) ((packed.filterMap id).map read)))) =
        some (haltList M out)) :
    TM2OutputsInTime (machine M fuel mark fallback read) packed (some out)
      (2*packed.length+2+t) := by
  refine ⟨⟨t+(2*packed.length+2), ?_⟩, ?_⟩
  swap
  · change t+(2*packed.length+2) ≤ 2*packed.length+2+t
    omega
  change (step M fuel mark fallback read)^[_] (some (initList (machine M fuel mark fallback read) packed)) = some (haltList (machine M fuel mark fallback read) out)
  rw [Function.iterate_add_apply, prepared M fuel mark fallback read h, ends]
  exact (embedded_steps M fuel mark fallback read t
    (some (entry M fuel mark (ticks packed) ((packed.filterMap id).map read)))).trans
      (by rw [run]; rfl)
```

**theorem** `GoalPNP.ClockInputLoader.clock_entry` (proof elided · prova elidida)

```lean
private theorem clock_entry (input : List Γ) (q : ℕ) :
    entry (totalMachine D) (.inl ()) () q (input.map D.inputAlphabet.symm) = loaded D input q := …
```

**def** `GoalPNP.ClockInputLoader.reader`

> Every packed word receives the verdict of its data with precisely its own number of unary ticks.

```lean
noncomputable def reader (fallback : Γ) :
    TM2ComputableInPolyTime id (fun b : Bool => [b])
      (fun packed : List (Option Γ) => ClockedVerifierSemantics.runBit D (packed.filterMap id) (ticks packed)) where …
```

**theorem** `GoalPNP.ClockInputLoader.read_prefix` (proof elided · prova elidida)

```lean
theorem read_prefix (q : ℕ) (input : List Γ) :
    ClockedVerifierSemantics.runBit D
      ((List.replicate q none ++ input.map some).filterMap id)
      (ticks (List.replicate q none ++ input.map some)) =
      ClockedVerifierSemantics.runBit D input q := …
```

### `TGLExt.ClockedVerifierSemantics` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClockedVerifierSemantics.lean)

**def** `GoalPNP.ClockedVerifierSemantics.clean`

> Test the complete clean accepting configuration. Scratch stacks need only report
> emptiness, including when their ambient alphabets do not have decidable equality.

```lean
def clean [DecidableEq D.tm.σ] (c : D.tm.Cfg) : Bool :=
  letI := D.tm.kFin
  c.l.isNone && decide (c.var = D.tm.initialState) &&
    decide ((c.stk D.tm.k₁).map D.outputAlphabet = [true]) &&
    decide (∀ k, k ≠ D.tm.k₁ → (c.stk k).isEmpty = true)
```

**theorem** `GoalPNP.ClockedVerifierSemantics.clean_iff` (proof elided · prova elidida)

```lean
theorem clean_iff [DecidableEq D.tm.σ] (c : D.tm.Cfg) :
    clean D c = true ↔ c = haltList D.tm [D.outputAlphabet.symm true] := …
```

**def** `GoalPNP.ClockedVerifierSemantics.runBit`

> A total word-level bit for every horizon, including zero. The imported transition
> stutters at a halted configuration, preserving all its tape and register contents.

```lean
def runBit [DecidableEq D.tm.σ] (word : List Γ) (horizon : ℕ) : Bool :=
  clean D ((stutterStep D.tm)^[horizon]
    (initList D.tm (word.map D.inputAlphabet.symm)))
```

**theorem** `GoalPNP.ClockedVerifierSemantics.runBit_iff` (proof elided · prova elidida)

```lean
theorem runBit_iff [DecidableEq D.tm.σ] (word : List Γ) (horizon : ℕ) :
    runBit D word horizon = true ↔ Nonempty (TM2OutputsInTime D.tm
      (word.map D.inputAlphabet.symm) (some [D.outputAlphabet.symm true]) horizon) := …
```

**theorem** `GoalPNP.ClockedVerifierSemantics.bounded_language` (proof elided · prova elidida)

```lean
theorem bounded_language [DecidableEq D.tm.σ] (p q : Polynomial ℕ)
    (sep : Γ) (bit : Bool → Γ) (input : List Γ) :
    GoalPNP.CookLevinMachineBridge.boundedLanguage D p q sep bit input ↔
      ∃ w : List Bool, w.length ≤ p.eval input.length ∧
        let word := …
```

**theorem** `GoalPNP.ClockedVerifierSemantics.on_encoding` (proof elided · prova elidida)

> On each valid abstract pair, the totalized word bit agrees with the original
> verifier on both accepted and rejected inputs, including any collisions of the encoding.

```lean
theorem on_encoding {α : Type} {ea : α → List Γ} {sep : Γ} {bit : Bool → Γ}
    {V : α × List Bool → Bool}
    (P : TM2ComputableInPolyTime (TGLExt.PonteCookLevin.juntaNaFita ea sep bit)
      (fun b : Bool => [b]) V) [DecidableEq P.tm.σ] (a : α × List Bool) :
    let word := …
```

### `TGLExt.ClockedVerifierTM2` · v417 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClockedVerifierTM2.lean)

**abbrev** `GoalPNP.ClockedVerifierTM2.Cell`

```lean
abbrev Cell : Unit ⊕ M.K → Type
  | .inl _ => Unit
  | .inr k => M.Γ k
```

**abbrev** `GoalPNP.ClockedVerifierTM2.Code`

```lean
abbrev Code := TM2.Stmt (Cell M) (Option M.Λ) (Bool × M.σ)
```

**abbrev** `GoalPNP.ClockedVerifierTM2.Config`

```lean
abbrev Config := TM2.Cfg (Cell M) (Option M.Λ) (Bool × M.σ)
```

**def** `GoalPNP.ClockedVerifierTM2.lift`

```lean
private def lift : M.Stmt → Code M
  | .push k f q => push (.inr k) (fun r => f r.2) (lift q)
  | .pop k f q => pop (.inr k) (fun r x => (true, f r.2 x)) (lift q)
  | .peek k f q => peek (.inr k) (fun r x => (true, f r.2 x)) (lift q)
  | .load f q => load (fun r => (true, f r.2)) (lift q)
  | .branch b q r => branch (fun v => b v.2) (lift q) (lift r)
  | .goto f => goto (fun r => some (f r.2))
  | .halt => goto (fun _ => none)
```

**def** `GoalPNP.ClockedVerifierTM2.machine`

> Fuel is a distinguished unary stack. One fuel symbol buys exactly one original
> outer step, or a stutter if the original program has already halted. On exhaustion
> the finite register records whether the original program actually halted.

```lean
def machine : FinTM2 where
  K := Unit ⊕ M.K
  k₀ := .inr M.k₀
  k₁ := .inr M.k₁
  Γ := Cell M
  Γk₀Fin := M.Γk₀Fin
  Λ := Option M.Λ
  main := some M.main
  σ := Bool × M.σ
  initialState := (true, M.initialState)
  m := fun l => pop (.inl ()) (fun r fuel => (fuel.isSome, r.2))
    (branch Prod.fst
      (match l with | none => goto (fun _ => none) | some s => lift M (M.m s))
      (load (fun r => (l.isNone, r.2)) halt))
```

**def** `GoalPNP.ClockedVerifierTM2.banks`

```lean
private def banks (fuel : List Unit) (s : ∀ k, List (M.Γ k)) : ∀ i, List (Cell M i)
  | .inl _ => fuel
  | .inr k => s k
```

**theorem** `GoalPNP.ClockedVerifierTM2.write_fuel` (proof elided · prova elidida)

```lean
private theorem write_fuel (a b : List Unit) (s : ∀ k, List (M.Γ k)) :
    Function.update (banks M a s) (.inl ()) b = banks M b s := …
```

**theorem** `GoalPNP.ClockedVerifierTM2.write_stack` (proof elided · prova elidida)

```lean
private theorem write_stack (fuel : List Unit) (s : ∀ k, List (M.Γ k))
    (k : M.K) (w : List (M.Γ k)) :
    Function.update (banks M fuel s) (.inr k) w = banks M fuel (Function.update s k w) := …
```

**def** `GoalPNP.ClockedVerifierTM2.prepared`

```lean
def prepared (fuel : List Unit) (c : M.Cfg) : Config M :=
  ⟨some c.l, (true, c.var), banks M fuel c.stk⟩
```

**def** `GoalPNP.ClockedVerifierTM2.finished`

```lean
private def finished (c : M.Cfg) : Config M := ⟨none, (c.l.isNone, c.var), banks M [] c.stk⟩
```

**theorem** `GoalPNP.ClockedVerifierTM2.lift_aux` (proof elided · prova elidida)

```lean
private theorem lift_aux (q : M.Stmt) (fuel : List Unit) (v : M.σ) (s : ∀ k, List (M.Γ k)) :
    TM2.stepAux (lift M q) (true, v) (banks M fuel s) = prepared M fuel (TM2.stepAux q v s) := …
```

**def** `GoalPNP.ClockedVerifierTM2.tick`

```lean
def tick (c : Option (Config M)) := c.bind (machine M).step
```

**theorem** `GoalPNP.ClockedVerifierTM2.fuel_step` (proof elided · prova elidida)

```lean
theorem fuel_step (fuel : List Unit) (c : M.Cfg) :
    tick M (some (prepared M (() :: fuel) c)) = some (prepared M fuel (stutterStep M c)) := …
```

**theorem** `GoalPNP.ClockedVerifierTM2.fuel_empty` (proof elided · prova elidida)

```lean
private theorem fuel_empty (c : M.Cfg) :
    tick M (some (prepared M [] c)) = some (finished M c) := …
```

**theorem** `GoalPNP.ClockedVerifierTM2.physical_horizon` (proof elided · prova elidida)

```lean
private theorem physical_horizon (fuel : ℕ) (c : M.Cfg) :
    (tick M)^[fuel + 1] (some (prepared M (List.replicate fuel ()) c)) =
      some (finished M ((stutterStep M)^[fuel] c)) := …
```

**theorem** `GoalPNP.ClockedVerifierTM2.finished_halt` (proof elided · prova elidida)

```lean
private theorem finished_halt (out : List (M.Γ M.k₁)) :
    finished M (haltList M out) = haltList (machine M) out := …
```

**theorem** `GoalPNP.ClockedVerifierTM2.finished_clean` (proof elided · prova elidida)

```lean
private theorem finished_clean (c : M.Cfg) (out : List (M.Γ M.k₁)) :
    finished M c = haltList (machine M) out ↔ c = haltList M out := …
```

**theorem** `GoalPNP.ClockedVerifierTM2.run_clean_iff` (proof elided · prova elidida)

> Exact physical clean accepting run from a prepared configuration. A wrong output,
> an unhalted label, dirty work tapes, or a dirty register prevent equality at the deadline.

```lean
theorem run_clean_iff (input : List (M.Γ M.k₀)) (out : List (M.Γ M.k₁)) (fuel : ℕ) :
    (tick M)^[fuel + 1] (some (prepared M (List.replicate fuel ()) (initList M input))) =
        some (haltList (machine M) out) ↔ Nonempty (TM2OutputsInTime M input (some out) fuel) := …
```

### `TGLExt.ColumnCoverMachine` · v417 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ColumnCoverMachine.lean)

**def** `GoalPNP.ColumnCoverMachine.next`

```lean
def next {m : ℕ} (p : FormulaCrua) (f : Frontier m) :=
  advance f (hits m p false) (hits m p true)
```

**def** `GoalPNP.ColumnCoverMachine.finalMasks`

> The extra pass sees only clause delimiters and returns the attained masks.

```lean
def finalMasks {m : ℕ} : ℕ → FormulaCrua → Frontier m → Frontier m
  | 0, _, f => f
  | fuel+1, p, f =>
    if p.flatten.isEmpty then f else finalMasks fuel (peel p) (next p f)
```

**theorem** `GoalPNP.ColumnCoverMachine.empty_clauses` (proof elided · prova elidida)

```lean
private theorem empty_clauses {p : FormulaCrua} (h : p.flatten.isEmpty = true) :
    ∀ c ∈ p, c = [] := …
```

**theorem** `GoalPNP.ColumnCoverMachine.final_spec` (proof elided · prova elidida)

```lean
theorem final_spec {m : ℕ} (fuel : ℕ) (p : FormulaCrua) (f : Frontier m)
    (large : mass p ≤ fuel) (z : Mask m) : z ∈ finalMasks fuel p f ↔ Outcome p f z := …
```

**def** `GoalPNP.ColumnCoverMachine.finalFor`

```lean
def finalFor (m : ℕ) (p : FormulaCrua) := finalMasks (mass p) p (initial m p)
```

**def** `GoalPNP.ColumnCoverMachine.satDisplay`

```lean
def satDisplay {m : ℕ} (f : Frontier m) : Bool := decide (∅ ∈ f)
```

**theorem** `GoalPNP.ColumnCoverMachine.verdict` (proof elided · prova elidida)

```lean
theorem verdict (m : ℕ) (p : FormulaCrua) (cap : p.length ≤ m) :
    satDisplay (finalFor m p) = decideSAT p := …
```

**abbrev** `GoalPNP.ColumnCoverMachine.Control`

```lean
abbrev Control (m : ℕ) := Option (Frontier m) × UnaryColumnPass.State m
```

**def** `GoalPNP.ColumnCoverMachine.beginPass`

```lean
def beginPass (m : ℕ) (f : Option (Frontier m)) : Control m := (f,UnaryColumnPass.start m)
```

**def** `GoalPNP.ColumnCoverMachine.driver`

```lean
def driver {m : ℕ} {A : Type} (display : Frontier m → A) :
    RepeatedSweepTM2.Driver (Control m) A where
  start := beginPass m none
  transition s a :=
    let t := UnaryColumnPass.step s.2 a
    ((s.1,t.1),t.2)
  finish s :=
    let f := s.1.getD {Finset.univ.filter fun i : Fin m => i.val < s.2.cursor.val}
    if s.2.live then .inr (beginPass m (some (advance f (s.2.hits false) (s.2.hits true))))
    else .inl (display f)
```

**theorem** `GoalPNP.ColumnCoverMachine.pass_eq` (proof elided · prova elidida)

```lean
private theorem pass_eq {m : ℕ} {A : Type} (display : Frontier m → A) (prior : Option (Frontier m))
    (state : UnaryColumnPass.State m) (w : List Simbolo) :
    (driver display).pass (prior,state) w =
      let t := …
```

**def** `GoalPNP.ColumnCoverMachine.execution`

```lean
private def execution {m : ℕ} {A : Type} (display : Frontier m → A) (fuel : ℕ)
    (p : FormulaCrua) (prior : Option (Frontier m)) (cap : p.length ≤ m) (large : mass p ≤ fuel) :
    Σ n : {i : ℕ // i ≤ fuel+1},
      (driver display).Runs (beginPass m prior) (codificaSoFormula p)
        (display (finalMasks fuel p (prior.getD (initial m p)))) n.val := …
```

**def** `GoalPNP.ColumnCoverMachine.time`

```lean
noncomputable def time : Polynomial ℕ := (Polynomial.X+1)*(2*Polynomial.X+2)
```

**def** `GoalPNP.ColumnCoverMachine.outputs`

> One concrete machine per fixed capacity, with no width or witness supplied on the tape.

```lean
def outputs {m : ℕ} {A : Type} [Fintype A] (display : Frontier m → A) (p : FormulaCrua)
    (cap : p.length ≤ m) :
    TM2OutputsInTime (driver display).machine (codificaSoFormula p)
      (some [display (finalFor m p)]) (time.eval (codificaSoFormula p).length) := by
  obtain ⟨n,run⟩ := execution display (mass p) p none cap le_rfl
  have h := (driver display).outputs run
  refine ⟨h.toEvalsTo,h.steps_le_m.trans ?_⟩
  have limit : mass p ≤ (codificaSoFormula p).length := by rw [UnaryColumnBudget.tape_length]; omega
  simp only [time,Polynomial.eval_mul,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_one,
    Polynomial.eval_ofNat]
  exact Nat.mul_le_mul_right _ (n.property.trans (Nat.succ_le_succ limit))
```

**abbrev** `GoalPNP.ColumnCoverMachine.Bounded`

```lean
abbrev Bounded (m : ℕ) := {p : FormulaCrua // p.length ≤ m}
```

**def** `GoalPNP.ColumnCoverMachine.poly`

```lean
noncomputable def poly (m : ℕ) :
    TM2ComputableInPolyTime (fun q : Bounded m => codificaSoFormula q.val)
      codificaSaida (fun q => decideSAT q.val) where
  tm := (driver (@satDisplay m)).machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := time
  outputsFun q := by
    change TM2OutputsInTime (driver (@satDisplay m)).machine ((codificaSoFormula q.val).map id)
      (some ((codificaSaida (decideSAT q.val)).map id)) _
    simp only [List.map_id, codificaSaida]
    rw [← verdict m q.val q.property]
    exact outputs (@satDisplay m) q.val q.property
```

### `TGLExt.ColumnCoverObstruction` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ColumnCoverObstruction.lean)

**theorem** `GoalPNP.ColumnCoverObstruction.sample_units` (proof elided · prova elidida)

> Opposite units on nonzero names defeat the first scan for every positive width.

```lean
theorem sample_units (r : ℕ) (pos : 0 < r) : sample (units r) = none := …
```

**theorem** `GoalPNP.ColumnCoverObstruction.final_width` (proof elided · prova elidida)

```lean
theorem final_width (r : ℕ) : 2^r ≤ (finalFor (r+r) (units r)).card := …
```

**theorem** `GoalPNP.ColumnCoverObstruction.exceeds_on_misses` (proof elided · prova elidida)

> Explicitly materializing all attained masks is superpolynomial on actual scan misses.

```lean
theorem exceeds_on_misses (q : Polynomial ℕ) :
    ∃ r, 0 < r ∧ sample (units r) = none ∧
      q.eval (codificaSoFormula (units r)).length < (finalFor (r+r) (units r)).card := …
```

**theorem** `GoalPNP.ColumnCoverObstruction.family_bit` (proof elided · prova elidida)

```lean
theorem family_bit (k : ℕ) (pos : 0 < k) :
    decideSAT (DominanceFallback.family k) = true := …
```

**def** `GoalPNP.ColumnCoverObstruction.family_outputs`

> One machine of capacity three writes true for every positive member of this family.

```lean
def family_outputs (k : ℕ) (pos : 0 < k) :
    TM2OutputsInTime (driver (@satDisplay 3)).machine (codificaSoFormula (DominanceFallback.family k))
      (some [true]) (ColumnCoverMachine.time.eval (codificaSoFormula (DominanceFallback.family k)).length) := by
  have cap : (DominanceFallback.family k).length ≤ 3 := by rfl
  have run := ColumnCoverMachine.outputs (@satDisplay 3) _ cap
  rwa [ColumnCoverMachine.verdict 3 _ cap,family_bit k pos] at run
```

### `TGLExt.ColumnCoverPipeline` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ColumnCoverPipeline.lean)

**def** `GoalPNP.ColumnCoverPipeline.effective`

```lean
def effective (p : FormulaCrua) : FormulaCrua :=
  match ProjectedDigitBounds.sample p with
  | none => p
  | some d => if AttractorPeakTape.digitBit d then [] else [[]]
```

**theorem** `GoalPNP.ColumnCoverPipeline.effective_bit` (proof elided · prova elidida)

```lean
theorem effective_bit (p : FormulaCrua) : decideSAT (effective p) = decideSAT p := …
```

**def** `GoalPNP.ColumnCoverPipeline.boundedReturn`

```lean
def boundedReturn (m : ℕ) (q : Bounded (m+1)) : Bounded (m+1) :=
  ⟨effective q.val,by
    unfold effective
    split
    · exact q.property
    · split <;> simp⟩
```

**def** `GoalPNP.ColumnCoverPipeline.pipeline`

> The previous reader, tag decoder and column continuation run on the same original input.

```lean
noncomputable def pipeline (m : ℕ) :
    TM2ComputableInPolyTime (fun q : Bounded (m+1) => codificaSoFormula q.val)
      codificaSaida (fun q => decideSAT q.val) := …
```

**def** `GoalPNP.ColumnCoverPipeline.digit`

> The scale is computed from the original clauses even when the first bit reader settles.

```lean
def digit (p : FormulaCrua) := ClauseCoverDigit.terminalDigit (finalFor p.length p)
```

**theorem** `GoalPNP.ColumnCoverPipeline.bounded_digit` (proof elided · prova elidida)

```lean
theorem bounded_digit (m : ℕ) (p : FormulaCrua) (room : p.length ≤ m) :
    ClauseCoverDigit.terminalDigit (finalFor m p) = FactorPeakReader.digit p := …
```

**theorem** `GoalPNP.ColumnCoverPipeline.raw_return` (proof elided · prova elidida)

```lean
theorem raw_return (c : TGLCoupling) (p : FormulaCrua) :
    |((digit p).val : ℝ) / 4 - AttractorPeakTape.rawPeak c p| < 1/6 ∧
      AttractorPeakTape.digitBit (digit p) = decideSAT p := …
```

**def** `GoalPNP.ColumnCoverPipeline.digitOutputs`

```lean
def digitOutputs (m : ℕ) (p : FormulaCrua) (room : p.length ≤ m) :
    TM2OutputsInTime (ColumnCoverMachine.driver (@ClauseCoverDigit.terminalDigit m)).machine
      (codificaSoFormula p) (some [digit p]) (ColumnCoverMachine.time.eval (codificaSoFormula p).length) := by
  simpa only [digit,bounded_digit m p room,bounded_digit p.length p le_rfl]
    using ColumnCoverMachine.outputs (@ClauseCoverDigit.terminalDigit m) p room
```

**theorem** `GoalPNP.ColumnCoverPipeline.verdict_echo` (proof elided · prova elidida)

> Reading false also leaves an observable bit at a definite, bounded step.

```lean
theorem verdict_echo (m : ℕ) (p : FormulaCrua) (room : p.length ≤ m) :
    ∃ j ≤ ColumnCoverMachine.time.eval (codificaSoFormula p).length, ∀ k,
      FirstReadEcho.echo (ColumnCoverMachine.driver (@ColumnCoverMachine.satDisplay m)).machine
        (codificaSoFormula p) k = if k = j then some [decideSAT p] else none := …
```

