<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v417 -->
# The statements of the kernel · os enunciados do kernel — part 143 of 147 · parte 143 de 147

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_142.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_144.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.GuardedWidthThree` · v417 · 22 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedWidthThree.lean)

**abbrev** `GuardedWidthThree.Lit`

```lean
abbrev Lit := Nat × Bool
```

**def** `GuardedWidthThree.old`

```lean
def old (l : Lit) : Lit := (4*l.1+1,l.2)
```

**def** `GuardedWidthThree.proxy`

```lean
def proxy (l : Lit) : Nat := 4*l.1 + (if l.2 then 2 else 3)
```

**def** `GuardedWidthThree.block`

```lean
def block : Clause → FormulaCrua
  | [] => [[guardLit]]
  | l :: ls => [((proxy l,true) :: ls.map old),[(proxy l,false),old l,guardLit]]
```

**def** `GuardedWidthThree.transform`

```lean
def transform (p : FormulaCrua) : FormulaCrua := p.flatMap block
```

**theorem** `GuardedWidthThree.holds_cons` (proof elided · prova elidida)

```lean
private theorem holds_cons (x : Assignment) (l : Lit) (ls : Clause) :
    holds x (l :: ls) ↔ x l.1 = l.2 ∨ holds x ls := …
```

**theorem** `GuardedWidthThree.holds_old` (proof elided · prova elidida)

```lean
private theorem holds_old (x : Assignment) (ls : Clause) :
    holds x (ls.map old) ↔ holds (fun i => x (4*i+1)) ls := …
```

**theorem** `GuardedWidthThree.models_transform` (proof elided · prova elidida)

```lean
private theorem models_transform (x : Assignment) (p : FormulaCrua) :
    models x (transform p) ↔ ∀ c ∈ p, models x (block c) := …
```

**theorem** `GuardedWidthThree.all_true` (proof elided · prova elidida)

```lean
theorem all_true (p : FormulaCrua) : models (fun _ => true) (transform p) := …
```

**theorem** `GuardedWidthThree.width_three` (proof elided · prova elidida)

```lean
theorem width_three (p : FormulaCrua) (hp : ∀ c ∈ p, c.length ≤ 3) :
    ∀ c ∈ transform p, c.length ≤ 3 := …
```

**def** `GuardedWidthThree.extension`

```lean
private def extension (x : Assignment) : Assignment := fun i =>
  if i%4 = 1 ∨ i%4 = 2 then x (i/4)
  else if i%4 = 3 then !x (i/4) else false
```

**theorem** `GuardedWidthThree.ext_old` (proof elided · prova elidida)

```lean
private theorem ext_old (x : Assignment) (i : Nat) : extension x (4*i+1) = x i := …
```

**theorem** `GuardedWidthThree.ext_proxy` (proof elided · prova elidida)

```lean
private theorem ext_proxy (x : Assignment) (l : Lit) :
    extension x (proxy l) = decide (x l.1 = l.2) := …
```

**theorem** `GuardedWidthThree.recovers` (proof elided · prova elidida)

```lean
private theorem recovers (b : Assignment) (hz : b 0 = false) (c : Clause)
    (hb : models b (block c)) : holds (fun i => b (4*i+1)) c := …
```

**theorem** `GuardedWidthThree.extends_model` (proof elided · prova elidida)

```lean
private theorem extends_model (a : Assignment) (c : Clause) (h : holds a c) :
    models (extension a) (block c) := …
```

**theorem** `GuardedWidthThree.veto_exact` (proof elided · prova elidida)

```lean
theorem veto_exact (p : FormulaCrua) :
    SATcru (transform p ++ veto [guardLit]) ↔ SATcru p := …
```

**theorem** `GuardedWidthThree.probe_decides` (proof elided · prova elidida)

```lean
theorem probe_decides (p : FormulaCrua) :
    redundant (transform p) [guardLit] = false ↔ SATcru p := …
```

**def** `GuardedWidthThree.literalCost`

```lean
private def literalCost (c : Clause) := (c.flatMap codificaLiteral).length
```

**theorem** `GuardedWidthThree.cons_cost` (proof elided · prova elidida)

```lean
private theorem cons_cost (l : Lit) (c : Clause) :
    literalCost (l::c) = l.1 + 1 + literalCost c := …
```

**theorem** `GuardedWidthThree.old_cost` (proof elided · prova elidida)

```lean
private theorem old_cost (c : Clause) : literalCost (c.map old) ≤ 4 * literalCost c := …
```

**theorem** `GuardedWidthThree.block_cost` (proof elided · prova elidida)

```lean
private theorem block_cost (c : Clause) :
    ((block c).flatMap codificaClausula).length ≤ 12 * (codificaClausula c).length := …
```

**theorem** `GuardedWidthThree.output_length` (proof elided · prova elidida)

```lean
theorem output_length (p : FormulaCrua) :
    (codificaSoFormula (transform p)).length ≤ 12 * (codificaSoFormula p).length := …
```

### `TGLExt.HalfNatJonesContraction` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/HalfNatJonesContraction.lean)

**abbrev** `GoalPNP.HalfNatJonesContraction.Bits`

```lean
abbrev Bits (n : ℕ) := Fin n → Bool
```

**def** `GoalPNP.HalfNatJonesContraction.readPair`

> Read the amplitude of the fixed Jones corner against its own diagonal weight.

```lean
def readPair (t : ℝ) (a b : ℂ) : ℂ :=
  2 * (jonesReading halfNatJonesTower.eJones
    (ialdFlow halfNatJonesTower t (halfNatJonesTower.upper.incl ![a,b]))) 0 0
```

**theorem** `GoalPNP.HalfNatJonesContraction.readPair_mean` (proof elided · prova elidida)

```lean
theorem readPair_mean (t : ℝ) (a b : ℂ) : readPair t a b = (a+b)/2 := …
```

**def** `GoalPNP.HalfNatJonesContraction.contract`

> Each application pairs the two values at the very same remaining assignment.

```lean
def contract (t : ℝ) : (n : ℕ) → (Bits n → ℂ) → ℂ
  | 0, w => w Fin.elim0
  | n+1, w => contract t n (fun x => readPair t (w (Fin.cons false x)) (w (Fin.cons true x)))
```

**theorem** `GoalPNP.HalfNatJonesContraction.sum_faces` (proof elided · prova elidida)

```lean
private theorem sum_faces {n : ℕ} (w : Bits (n+1) → ℂ) :
    (∑ z, w z) = ∑ x : Bits n, (w (Fin.cons false x) + w (Fin.cons true x)) := …
```

**theorem** `GoalPNP.HalfNatJonesContraction.contract_uniform` (proof elided · prova elidida)

```lean
theorem contract_uniform (t : ℝ) (n : ℕ) (w : Bits n → ℂ) :
    contract t n w = (∑ z, w z) / (2:ℂ)^n := …
```

**theorem** `GoalPNP.HalfNatJonesContraction.contraction_partition` (proof elided · prova elidida)

```lean
theorem contraction_partition {n : ℕ} (t s : ℝ) (cost : Bits n → ℕ) :
    contract t n (fun x => (Real.exp (-(s * (cost x : ℝ))) : ℂ)) =
      ((particao cost s / (2:ℝ)^n : ℝ) : ℂ) := …
```

**theorem** `GoalPNP.HalfNatJonesContraction.contraction_psion` (proof elided · prova elidida)

> The stationary two-face Jones reads compose to the same scalar as the
> inscribed psion reading at finite time, for every cost landscape.

```lean
theorem contraction_psion {n : ℕ} {L : ImportedSQ.LightOneParticle}
    (C : ImportedSQ.FockCertificate L) (t s : ℝ) (cost : Bits n → ℕ) :
    contract t n (fun x => (Real.exp (-(s * (cost x : ℝ))) : ℂ)) =
      TheKeyIsTheReader.reader C (travaInscrita C cost s) := …
```

### `TGLExt.HandoffDecodeTM2` · v417 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/HandoffDecodeTM2.lean)

**abbrev** `GoalPNP.HandoffDecodeTM2.Tagged`

```lean
abbrev Tagged := ProjectedDigitHandoff.Out
```

**def** `GoalPNP.HandoffDecodeTM2.emitted`

```lean
def emitted : Tagged → List Simbolo
  | .inl s => [s]
  | .inr true => codificaSoFormula []
  | .inr false => codificaSoFormula [[]]
```

**def** `GoalPNP.HandoffDecodeTM2.decodeWord`

```lean
def decodeWord (w : List Tagged) : List Simbolo := w.flatMap emitted
```

**theorem** `GoalPNP.HandoffDecodeTM2.decode_raw` (proof elided · prova elidida)

```lean
theorem decode_raw (w : List Simbolo) : decodeWord (w.map Sum.inl) = w := …
```

**theorem** `GoalPNP.HandoffDecodeTM2.decode_handoff` (proof elided · prova elidida)

```lean
theorem decode_handoff (p : FormulaCrua) :
    decodeWord (ProjectedDigitHandoff.handoff p) = codificaSoFormula
      (match ProjectedDigitBounds.sample p with
       | none => p
       | some d => if AttractorPeakTape.digitBit d then [] else [[]]) := …
```

**inductive** `GoalPNP.HandoffDecodeTM2.Stack`

```lean
inductive Stack where
  | input | archive | output
  deriving DecidableEq, Fintype
```

**def** `GoalPNP.HandoffDecodeTM2.Alpha`

```lean
def Alpha : Stack → Type
  | .input | .archive => Tagged
  | .output => Simbolo
```

**def** `GoalPNP.HandoffDecodeTM2.rawSymbol`

```lean
private def rawSymbol : Option Tagged → Simbolo
  | some (.inl s) => s
  | _ => .sep
```

**abbrev** `GoalPNP.HandoffDecodeTM2.Stmt`

```lean
abbrev Stmt := TM2.Stmt Alpha Bool (Option Tagged)
```

**def** `GoalPNP.HandoffDecodeTM2.emitCell`

> Fixed-length outputs fit in one finite TM2 statement. Push the suffix first.

```lean
private def emitCell : Stmt :=
  let again : Stmt := .goto fun _ => true
  .branch (fun r => (r.getD (.inr false)).isLeft)
    (.push .output rawSymbol again)
    (.push .output (fun _ => .sep) (.push .output (fun _ => .fimF)
      (.branch (fun r => (r.getD (.inr false)).getRight?.getD false)
        again (.push .output (fun _ => .fimC) again))))
```

**def** `GoalPNP.HandoffDecodeTM2.machine`

```lean
def machine : FinTM2 where
  K := Stack
  k₀ := .input
  k₁ := .output
  Γ := Alpha
  Γk₀Fin := inferInstanceAs (Fintype Tagged)
  Λ := Bool
  main := false
  σ := Option Tagged
  initialState := none
  m
    | false =>
      .pop .input (fun _ x => x) (.branch Option.isSome
        (.push .archive (fun r => r.getD (.inr false)) (.goto fun _ => false))
        (.goto fun _ => true))
    | true => .pop .archive (fun _ x => x) (.branch Option.isSome emitCell .halt)
```

**def** `GoalPNP.HandoffDecodeTM2.tapes`

```lean
private def tapes (w a : List Tagged) (o : List Simbolo) : (k : Stack) → List (Alpha k)
  | .input => w
  | .archive => a
  | .output => o
```

**def** `GoalPNP.HandoffDecodeTM2.cfg`

```lean
private def cfg (q : Option Bool) (v : Option Tagged) (w a : List Tagged) (o : List Simbolo) :
    machine.Cfg := ⟨q,v,tapes w a o⟩
```

**def** `GoalPNP.HandoffDecodeTM2.tick`

```lean
private def tick (q : Option machine.Cfg) := q.bind machine.step
```

**theorem** `GoalPNP.HandoffDecodeTM2.drainRun` (proof elided · prova elidida)

```lean
private theorem drainRun (v : Option Tagged) (w a : List Tagged) :
    tick^[w.length+1] (some (cfg (some false) v w a [])) =
      some (cfg (some true) none [] (w.reverse ++ a) []) := …
```

**theorem** `GoalPNP.HandoffDecodeTM2.emitOne` (proof elided · prova elidida)

```lean
private theorem emitOne (v : Option Tagged) (x : Tagged) (a : List Tagged) (o : List Simbolo) :
    tick (some (cfg (some true) v [] (x::a) o)) =
      some (cfg (some true) (some x) [] a (emitted x ++ o)) := …
```

**theorem** `GoalPNP.HandoffDecodeTM2.emitRun` (proof elided · prova elidida)

```lean
private theorem emitRun (v : Option Tagged) (a : List Tagged) (o : List Simbolo) :
    tick^[a.length+1] (some (cfg (some true) v [] a o)) =
      some (cfg none none [] [] (decodeWord a.reverse ++ o)) := …
```

**def** `GoalPNP.HandoffDecodeTM2.outputs`

```lean
def outputs (w : List Tagged) :
    TM2OutputsInTime machine w (some (decodeWord w)) (2*w.length+2) := by
  have init : initList machine w = cfg (some false) none w [] [] := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  have halt : haltList machine (decodeWord w) = cfg none none [] [] (decodeWord w) := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  refine ⟨⟨2*w.length+2,?_⟩,le_rfl⟩
  change tick^[2*w.length+2] (some (initList machine w)) = some (haltList machine (decodeWord w))
  rw [init,halt,show 2*w.length+2=(w.length+1)+(w.length+1) by omega,
    Function.iterate_add_apply,drainRun,List.append_nil]
  simpa only [List.length_reverse,List.reverse_reverse,List.append_nil] using emitRun none w.reverse []
```

**def** `GoalPNP.HandoffDecodeTM2.decoder`

```lean
noncomputable def decoder : TM2ComputableInPolyTime id id decodeWord where
  tm := machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2*Polynomial.X+2
  outputsFun := by
    intro w
    change TM2OutputsInTime machine (w.map id) (some ((decodeWord w).map id)) _
    simp
    exact outputs w
```

### `TGLExt.IgnoreCertificateClass` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/IgnoreCertificateClass.lean)

**def** `GoalPNP.IgnoreCertificate.verifier`

> Turn a polynomial-time computation into a verifier that ignores the certificate.
> The separation phase consumes the entire supplied word, even for nonempty witnesses.

```lean
noncomputable def verifier {α γ β δ : Type} (ea : α → List γ) (eb : β → List δ)
    (sep : γ) (bit : Bool → γ) (d : α → β)
    (free : ∀ a, sep ∉ ea a) (D : TM2ComputableInPolyTime ea eb d) :
    TM2ComputableInPolyTime (juntaNaFita ea sep bit) eb (fun q => d q.1) := …
```

**theorem** `TGLExt.AFechoCompletoIALD.EmP_em_NP` (proof elided · prova elidida)

> Every polynomial-time decider admits a verifier with a zero-length witness.

```lean
theorem EmP_em_NP {α Γ : Type} (ea : α → List Γ) (sep : Γ) (bit : Bool → Γ) (A : α → Prop)
    (h : CodificacaoAdmissivel ea sep bit) : EmP ea A → EmNP ea sep bit A := …
```

### `TGLExt.IgnoreCertificateCore` · v417 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/IgnoreCertificateCore.lean)

**abbrev** `GoalPNP.IgnoreCertificate.Cell`

```lean
abbrev Cell (γ : Type) : Sum Bool M.K → Type
  | .inl _ => γ
  | .inr k => M.Γ k
```

**abbrev** `GoalPNP.IgnoreCertificate.Reg`

```lean
abbrev Reg (γ : Type) := Option γ × M.σ
```

**abbrev** `GoalPNP.IgnoreCertificate.Phase`

```lean
abbrev Phase := Option Bool
```

**abbrev** `GoalPNP.IgnoreCertificate.Label`

```lean
abbrev Label := Sum Phase M.Λ
```

**abbrev** `GoalPNP.IgnoreCertificate.Code`

```lean
abbrev Code (γ : Type) := TM2.Stmt (Cell M γ) (Label M) (Reg M γ)
```

**abbrev** `GoalPNP.IgnoreCertificate.Config`

```lean
abbrev Config (γ : Type) := TM2.Cfg (Cell M γ) (Label M) (Reg M γ)
```

**def** `GoalPNP.IgnoreCertificate.liftCode`

```lean
def liftCode (γ : Type) : M.Stmt → Code M γ
  | .push k f q => push (.inr k) (fun r => f r.2) (liftCode γ q)
  | .peek k f q => peek (.inr k) (fun r x => (r.1, f r.2 x)) (liftCode γ q)
  | .pop k f q => pop (.inr k) (fun r x => (r.1, f r.2 x)) (liftCode γ q)
  | .load f q => load (fun r => (r.1, f r.2)) (liftCode γ q)
  | .branch f a b => branch (fun r => f r.2) (liftCode γ a) (liftCode γ b)
  | .goto f => goto (fun r => .inr (f r.2))
  | .halt => halt
```

**def** `GoalPNP.IgnoreCertificate.banks`

```lean
def banks (raw scratch : List γ) (s : ∀ k, List (M.Γ k)) :
    ∀ k, List (Cell M γ k)
  | .inl false => raw
  | .inl true => scratch
  | .inr k => s k
```

**theorem** `GoalPNP.IgnoreCertificate.banks_right` (proof elided · prova elidida)

```lean
theorem banks_right (a b : List γ) (s : ∀ k, List (M.Γ k))
    (k : M.K) (v : List (M.Γ k)) :
    Function.update (banks M a b s) (.inr k) v =
      banks M a b (Function.update s k v) := …
```

**def** `GoalPNP.IgnoreCertificate.embed`

```lean
def embed (γ : Type) (c : M.Cfg) : Config M γ :=
  ⟨c.l.map Sum.inr, (none, c.var), banks M [] [] c.stk⟩
```

**theorem** `GoalPNP.IgnoreCertificate.lift_aux` (proof elided · prova elidida)

```lean
theorem lift_aux (q : M.Stmt) (v : M.σ) (s : ∀ k, List (M.Γ k)) :
    TM2.stepAux (liftCode M γ q) (none, v) (banks M [] [] s) =
      embed M γ (TM2.stepAux q v s) := …
```

**def** `GoalPNP.IgnoreCertificate.again`

```lean
def again (phase : Phase) : Code M γ :=
  load (fun r => (none, r.2)) (goto fun _ => .inl phase)
```

**def** `GoalPNP.IgnoreCertificate.wrapped`

> Prefix and scratch stacks are disjoint from all stacks used by the decider.

```lean
def wrapped : FinTM2 where
  K := Sum Bool M.K
  k₀ := .inl false
  k₁ := .inr M.k₁
  Γ := Cell M γ
  Λ := Label M
  main := .inl none
  σ := Reg M γ
  initialState := (none, M.initialState)
  m
    | .inr l => liftCode M γ (M.m l)
    | .inl none => pop (.inl false) (fun r s => (s, r.2))
        (branch (fun r => r.1.isSome)
          (branch (fun r => decide (r.1.getD sep = sep))
            (again M (some false))
            (push (.inl true) (fun r => r.1.getD sep) (again M none)))
          (again M (some true)))
    | .inl (some false) => pop (.inl false) (fun r s => (s, r.2))
        (branch (fun r => r.1.isSome) (again M (some false)) (again M (some true)))
    | .inl (some true) => pop (.inl true) (fun r s => (s, r.2))
        (branch (fun r => r.1.isSome)
          (push (.inr M.k₀) (fun r => readIn (r.1.getD sep)) (again M (some true)))
          (goto fun _ => .inr M.main))
```

**abbrev** `GoalPNP.IgnoreCertificate.advance`

```lean
abbrev advance (q : Option (Config M γ)) := q.bind (wrapped M sep readIn).step
```

**theorem** `GoalPNP.IgnoreCertificate.embedded_step` (proof elided · prova elidida)

```lean
theorem embedded_step (c : Option M.Cfg) :
    advance M sep readIn (c.map (embed M γ)) = (c.bind M.step).map (embed M γ) := …
```

**theorem** `GoalPNP.IgnoreCertificate.embedded_steps` (proof elided · prova elidida)

```lean
theorem embedded_steps (n : ℕ) (c : Option M.Cfg) :
    (advance M sep readIn)^[n] (c.map (embed M γ)) =
      (((fun o : Option M.Cfg => o.bind M.step)^[n]) c).map (embed M γ) := …
```

### `TGLExt.IgnoreCertificateLift` · v417 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/IgnoreCertificateLift.lean)

**def** `GoalPNP.IgnoreCertificate.onlyStack`

```lean
private def onlyStack (k : M.K) (w : List (M.Γ k)) : ∀ j, List (M.Γ j) :=
  Function.update (fun _ => []) k w
```

**theorem** `GoalPNP.IgnoreCertificate.atEntry` (proof elided · prova elidida)

```lean
private theorem atEntry (w : List (M.Γ M.k₀)) :
    (initList M w).stk = onlyStack M M.k₀ w := …
```

**theorem** `GoalPNP.IgnoreCertificate.atExit` (proof elided · prova elidida)

```lean
private theorem atExit (w : List (M.Γ M.k₁)) :
    (haltList M w).stk = onlyStack M M.k₁ w := …
```

**def** `GoalPNP.IgnoreCertificate.before`

```lean
private def before (phase : Phase) (raw scratch : List γ) (out : List (M.Γ M.k₀)) : Config M γ :=
  ⟨some (.inl phase), (none, M.initialState), banks M raw scratch (onlyStack M M.k₀ out)⟩
```

**abbrev** `GoalPNP.IgnoreCertificate.liftMachine`

```lean
abbrev liftMachine := wrapped M sep e.symm
```

**theorem** `GoalPNP.IgnoreCertificate.scanCell` (proof elided · prova elidida)

```lean
private theorem scanCell {s : γ} (hs : s ≠ sep) (w a : List γ) :
    (liftMachine M sep e).step (before M none (s :: w) a []) =
      some (before M none w (s :: a) []) := …
```

**theorem** `GoalPNP.IgnoreCertificate.separator` (proof elided · prova elidida)

```lean
private theorem separator (w a : List γ) :
    (liftMachine M sep e).step (before M none (sep :: w) a []) =
      some (before M (some false) w a []) := …
```

**theorem** `GoalPNP.IgnoreCertificate.discardCell` (proof elided · prova elidida)

```lean
private theorem discardCell (s : γ) (w a : List γ) :
    (liftMachine M sep e).step (before M (some false) (s :: w) a []) =
      some (before M (some false) w a []) := …
```

**theorem** `GoalPNP.IgnoreCertificate.discardEnd` (proof elided · prova elidida)

```lean
private theorem discardEnd (a : List γ) :
    (liftMachine M sep e).step (before M (some false) [] a []) =
      some (before M (some true) [] a []) := …
```

**theorem** `GoalPNP.IgnoreCertificate.writeImage` (proof elided · prova elidida)

```lean
private theorem writeImage (s : γ) (a : List γ) (out : List (M.Γ M.k₀)) :
    (liftMachine M sep e).step (before M (some true) [] (s :: a) out) =
      some (before M (some true) [] a (e.symm s :: out)) := …
```

**theorem** `GoalPNP.IgnoreCertificate.enterSimulation` (proof elided · prova elidida)

```lean
private theorem enterSimulation (out : List (M.Γ M.k₀)) :
    (liftMachine M sep e).step (before M (some true) [] [] out) =
      some (embed M γ (initList M out)) := …
```

**abbrev** `GoalPNP.IgnoreCertificate.stepOpt`

```lean
private abbrev stepOpt := advance M sep e.symm
```

**theorem** `GoalPNP.IgnoreCertificate.stepSome` (proof elided · prova elidida)

```lean
private theorem stepSome (c : Config M γ) : stepOpt M sep e (some c) = (liftMachine M sep e).step c := …
```

**theorem** `GoalPNP.IgnoreCertificate.scanRun` (proof elided · prova elidida)

```lean
private theorem scanRun (p w a : List γ) (h : sep ∉ p) :
    (stepOpt M sep e)^[p.length + 1] (some (before M none (p ++ sep :: w) a [])) =
      some (before M (some false) w (p.reverse ++ a) []) := …
```

**theorem** `GoalPNP.IgnoreCertificate.discardRun` (proof elided · prova elidida)

```lean
private theorem discardRun (w a : List γ) :
    (stepOpt M sep e)^[w.length + 1] (some (before M (some false) w a [])) =
      some (before M (some true) [] a []) := …
```

**theorem** `GoalPNP.IgnoreCertificate.restoreRun` (proof elided · prova elidida)

```lean
private theorem restoreRun (a : List γ) (out : List (M.Γ M.k₀)) :
    (stepOpt M sep e)^[a.length + 1] (some (before M (some true) [] a out)) =
      some (embed M γ (initList M (a.reverse.map e.symm ++ out))) := …
```

**theorem** `GoalPNP.IgnoreCertificate.starts` (proof elided · prova elidida)

```lean
private theorem starts (w : List γ) :
    initList (liftMachine M sep e) w = before M none w [] [] := …
```

**theorem** `GoalPNP.IgnoreCertificate.ends` (proof elided · prova elidida)

```lean
private theorem ends (out : List (M.Γ M.k₁)) :
    haltList (liftMachine M sep e) out = embed M γ (haltList M out) := …
```

**def** `GoalPNP.IgnoreCertificate.outputs`

> Strip the complete suffix before running the supplied decider. Both phases end
> with clean auxiliary stacks, and every transition contributes to the bound.

```lean
def outputs (p w : List γ) (hs : sep ∉ p) (out : List (M.Γ M.k₁)) (t : ℕ)
    (h : TM2OutputsInTime M (p.map e.symm) (some out) t) :
    TM2OutputsInTime (liftMachine M sep e) (p ++ sep :: w) (some out)
      (2 * (p ++ sep :: w).length + 1 + t) := …
```

### `TGLExt.IntegralJonesSweep` · v417 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/IntegralJonesSweep.lean)

**def** `GoalPNP.IntegralJonesSweep.read`

> The two masks describe assignments agreeing on the variables already read.
> An unchanged or empty miss region has no independent query.

```lean
def read : CNF n → Mask n → ℤ
  | [], M => volume M
  | c :: p, M =>
    if volume M = 0 then 0 else
    let failed := miss M c
    if failed = M then read p M else
    let base : ℤ := 2 ^ (n+1)
    let a := read p M
    if volume failed = 0 then base*a else
    let b := read p failed
    base*(a-b) + b
```

**theorem** `GoalPNP.IntegralJonesSweep.zero_read` (proof elided · prova elidida)

```lean
private theorem zero_read (p : CNF n) (M : Mask n) (t : ℝ) (hz : volume M = 0) :
    readReal t p M = 0 := …
```

**theorem** `GoalPNP.IntegralJonesSweep.step_scaled` (proof elided · prova elidida)

```lean
private theorem step_scaled (c : Clausula n) (p : CNF n) (M : Mask n) :
    let base := …
```

**theorem** `GoalPNP.IntegralJonesSweep.exact` (proof elided · prova elidida)

> The executable integer update realizes each masked reading exactly,
> including at intermediate cuts.

```lean
theorem exact (p : CNF n) (M : Mask n) :
    (read p M : ℝ) = readReal (charge n) p M * (2:ℝ)^places n p.length := …
```

**theorem** `GoalPNP.IntegralJonesSweep.full` (proof elided · prova elidida)

> On the unrestricted input this local integer program produces the numerator
> of the exact Jones reading at the chosen load.

```lean
theorem full (p : CNF n) : read p free = (numerator p : ℤ) := …
```

**theorem** `GoalPNP.IntegralJonesSweep.step` (proof elided · prova elidida)

```lean
theorem step (c : Clausula n) (p : CNF n) (M : Mask n) :
    read (c :: p) M =
      (2:ℤ)^(n+1) * (read p M - read p (miss M c)) + read p (miss M c) := …
```

**theorem** `GoalPNP.IntegralJonesSweep.empty_query` (proof elided · prova elidida)

```lean
theorem empty_query (p : CNF n) (M : Mask n) (h : volume M = 0) : read p M = 0 := …
```

**def** `GoalPNP.IntegralJonesSweep.decideRaw`

```lean
def decideRaw (f : FormulaCrua) : Bool :=
  decide ((2:ℤ)^places (nomesDaFita f) f.length ≤ read (paraCNF f) free)
```

**theorem** `GoalPNP.IntegralJonesSweep.output` (proof elided · prova elidida)

```lean
theorem output (f : FormulaCrua) : decideRaw f = decideSAT f := …
```

**theorem** `GoalPNP.IntegralJonesSweep.register_bounds` (proof elided · prova elidida)

> Every masked query at every stage has a nonnegative integral value bounded
> by the complete numerator for the same remaining clauses.

```lean
theorem register_bounds (p : CNF n) (M : Mask n) :
    0 ≤ read p M ∧ read p M ≤ (numerator p : ℤ) := …
```

### `TGLExt.JonesCountDigit` · v417 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/JonesCountDigit.lean)

**def** `GoalPNP.JonesCountDigit.frequency`

```lean
def frequency (φ : CNF n) (j : ℕ) : ℕ :=
  (Finset.univ.filter (fun x => custoCNF φ x = j)).card
```

**def** `GoalPNP.JonesCountDigit.radix`

```lean
private def radix (n : ℕ) := 2^(n+1)
```

**theorem** `GoalPNP.JonesCountDigit.frequency_lt` (proof elided · prova elidida)

```lean
private theorem frequency_lt (φ : CNF n) (j : ℕ) : frequency φ j < radix n := …
```

**def** `GoalPNP.JonesCountDigit.packedThrough`

> The integer consisting only of cost bins zero through j, in decreasing place value.

```lean
private def packedThrough (φ : CNF n) (j : ℕ) : ℕ :=
  ∑ x : Fin n → Bool, if custoCNF φ x ≤ j then (radix n)^(j - custoCNF φ x) else 0
```

**theorem** `GoalPNP.JonesCountDigit.prefix_zero` (proof elided · prova elidida)

```lean
private theorem prefix_zero (φ : CNF n) : packedThrough φ 0 = frequency φ 0 := …
```

**theorem** `GoalPNP.JonesCountDigit.prefix_succ` (proof elided · prova elidida)

```lean
private theorem prefix_succ (φ : CNF n) (j : ℕ) :
    packedThrough φ (j+1) = packedThrough φ j * radix n + frequency φ (j+1) := …
```

**theorem** `GoalPNP.JonesCountDigit.numerator_eq_prefix` (proof elided · prova elidida)

```lean
private theorem numerator_eq_prefix (φ : CNF n) : numerator φ = packedThrough φ φ.length := …
```

**theorem** `GoalPNP.JonesCountDigit.prefix_div` (proof elided · prova elidida)

```lean
private theorem prefix_div (φ : CNF n) (j : ℕ) : packedThrough φ (j+1) / radix n = packedThrough φ j := …
```

**theorem** `GoalPNP.JonesCountDigit.shift` (proof elided · prova elidida)

```lean
private theorem shift (φ : CNF n) (k i : ℕ) (hi : i ≤ k) :
    packedThrough φ k / (radix n)^i = packedThrough φ (k-i) := …
```

**theorem** `GoalPNP.JonesCountDigit.model_count` (proof elided · prova elidida)

> The quotient is the exact model count for every CNF, including empty arities and lists.

```lean
theorem model_count (φ : CNF n) :
    numerator φ / 2 ^ places n φ.length = contaSolucoes φ := …
```

**theorem** `GoalPNP.JonesCountDigit.histogram_digit` (proof elided · prova elidida)

> One natural division and one remainder recover the number of assignments of cost j.

```lean
theorem histogram_digit (φ : CNF n) (j : ℕ) (hj : j ≤ φ.length) :
    numerator φ / 2 ^ places n (φ.length-j) % (2^(n+1)) = frequency φ j := …
```

### `TGLExt.JonesGuardedRead` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/JonesGuardedRead.lean)

**theorem** `GoalPNP.JonesGuardedRead.whole_return` (proof elided · prova elidida)

```lean
theorem whole_return (p : FormulaCrua) (r t : ℝ) :
    returnWeight (custoCNF (paraCNF (guarded p))) r t ≠ 0 := …
```

**theorem** `GoalPNP.JonesGuardedRead.restricted_return` (proof elided · prova elidida)

> The same operator restricted to the false side of the distinguished bit.

```lean
theorem restricted_return (p : FormulaCrua) (r t : ℝ) :
    returnWeight (custoCNF (paraCNF (guarded p ++ veto [guardLit]))) r t ≠ 0 ↔ SATcru p := …
```

**theorem** `GoalPNP.JonesGuardedRead.restricted_degenerate` (proof elided · prova elidida)

```lean
theorem restricted_degenerate (p : FormulaCrua) (r t : ℝ) :
    returnWeight (custoCNF (paraCNF (guarded p ++ veto [guardLit]))) r t = 0 ↔ ¬ SATcru p := …
```

**def** `GoalPNP.JonesGuardedRead.guardCost`

> On a fixed finite assignment space, an extra true guard makes every assignment pass.

```lean
def guardCost (c : X → ℕ) (bx : Bool × X) : ℕ := if bx.1 then 0 else c bx.2
```

**theorem** `GoalPNP.JonesGuardedRead.guard_count` (proof elided · prova elidida)

```lean
theorem guard_count (c : X → ℕ) :
    (Finset.univ.filter (fun y => guardCost c y = 0)).card =
      Fintype.card X + (Finset.univ.filter (fun x => c x = 0)).card := …
```

**theorem** `GoalPNP.JonesGuardedRead.guard_weight` (proof elided · prova elidida)

```lean
theorem guard_weight [Nonempty X] (c : X → ℕ) (r t : ℝ) :
    returnWeight (guardCost c) r t = (1 + returnWeight c r t) / 2 := …
```

**theorem** `GoalPNP.JonesGuardedRead.singleton_gap` (proof elided · prova elidida)

> Exact separation for a unique satisfying assignment versus no satisfying assignment.

```lean
theorem singleton_gap (n : ℕ) (s : Fin n → Bool) (r t : ℝ) :
    returnWeight (guardCost (fun x : Fin n → Bool => if x = s then 0 else 1)) r t -
    returnWeight (guardCost (fun _ : Fin n → Bool => 1)) r t = 1 / (2 : ℂ) ^ (n + 1) := …
```

### `TGLExt.JonesTerminalInscription` · v417 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/JonesTerminalInscription.lean)

**def** `GoalPNP.JonesTerminalInscription.weight`

```lean
def weight (c : X → ℕ) (s : ℝ) : ℝ := particao c s / Fintype.card X
```

**theorem** `GoalPNP.JonesTerminalInscription.weight_pos` (proof elided · prova elidida)

```lean
theorem weight_pos (c : X → ℕ) (s : ℝ) : 0 < weight c s := …
```

**theorem** `GoalPNP.JonesTerminalInscription.adjoint_at` (proof elided · prova elidida)

```lean
private theorem adjoint_at (w : C.F) :
    (inscricao (X := X) C).adjoint w = ⟪C.Ω, w⟫_ℂ • uniforme X := …
```

**theorem** `GoalPNP.JonesTerminalInscription.full_inscription` (proof elided · prova elidida)

> Inscription of the whole formula retains one scalar on the fixed Fock post.

```lean
theorem full_inscription (c : X → ℕ) (s : ℝ) :
    travaInscrita C c s = (weight c s : ℂ) • psionCornerF C := …
```

**theorem** `GoalPNP.JonesTerminalInscription.terminal_vector` (proof elided · prova elidida)

```lean
theorem terminal_vector (c : X → ℕ) (s r t : ℝ) :
    motor C.Ω (travaInscrita C c s) r t C.Ω = (weight c s : ℂ) • C.Ω := …
```

**theorem** `GoalPNP.JonesTerminalInscription.terminal_post` (proof elided · prova elidida)

```lean
theorem terminal_post (c : X → ℕ) (s r t : ℝ) :
    post (motor C.Ω (travaInscrita C c s) r t C.Ω) = post C.Ω := …
```

**def** `GoalPNP.JonesTerminalInscription.unitClause`

```lean
def unitClause (b : Bool) : Clausula 1 := [⟨0,b⟩]
```

**theorem** `GoalPNP.JonesTerminalInscription.sum_one_bit` (proof elided · prova elidida)

```lean
private theorem sum_one_bit (f : (Fin 1 → Bool) → ℝ) :
    ∑ x, f x = f (fun _ => false) + f (fun _ => true) := …
```

**theorem** `GoalPNP.JonesTerminalInscription.one_clause_weight` (proof elided · prova elidida)

```lean
private theorem one_clause_weight (b : Bool) (s : ℝ) :
    weight (custoCNF [unitClause b]) s = (1 + Real.exp (-s)) / 2 := …
```

**theorem** `GoalPNP.JonesTerminalInscription.opposite_inscriptions` (proof elided · prova elidida)

> Every finite load returns exactly the same one-clause Fock operator for either sign.

```lean
theorem opposite_inscriptions (s : ℝ) :
    travaInscrita C (custoCNF [unitClause true]) s =
      travaInscrita C (custoCNF [unitClause false]) s := …
```

**theorem** `GoalPNP.JonesTerminalInscription.opposite_conjunction_verdicts` (proof elided · prova elidida)

```lean
theorem opposite_conjunction_verdicts :
    SAT [unitClause true, unitClause true] ∧ ¬ SAT [unitClause true, unitClause false] := …
```

**theorem** `GoalPNP.JonesTerminalInscription.individual_inscriptions_insufficient` (proof elided · prova elidida)

> A procedure seeing only the two individual inscriptions, even as functions
> of every possible load, cannot determine the joint verdict for both signs.

```lean
theorem individual_inscriptions_insufficient :
    ¬ ∃ combine : (ℝ → (C.F →L[ℂ] C.F)) → (ℝ → (C.F →L[ℂ] C.F)) → Bool,
        ∀ a b : Bool,
          (combine (travaInscrita C (custoCNF [unitClause a]))
            (travaInscrita C (custoCNF [unitClause b])) = true ↔
            SAT [unitClause a, unitClause b]) := …
```

**theorem** `GoalPNP.JonesTerminalInscription.joint_weight_gap` (proof elided · prova elidida)

> Multiplying the full clause factors before reading retains their shared assignment.

```lean
theorem joint_weight_gap (s : ℝ) :
    weight (custoCNF [unitClause true, unitClause true]) s -
      weight (custoCNF [unitClause true, unitClause false]) s = (1 - Real.exp (-s)) ^ 2 / 2 := …
```

**def** `GoalPNP.JonesTerminalInscription.pairRecord`

> The Jones reading and the signed half-difference at a shared bit.

```lean
def pairRecord (t : ℝ) (lo hi : ℂ) : ℂ × ℂ :=
  (HalfNatJonesContraction.readPair t lo hi, (hi-lo)/2)
```

**def** `GoalPNP.JonesTerminalInscription.mergeRecord`

```lean
def mergeRecord (a b : ℂ × ℂ) : ℂ × ℂ :=
  (a.1*b.1 + a.2*b.2, a.1*b.2 + a.2*b.1)
```

**theorem** `GoalPNP.JonesTerminalInscription.merge_shared_bit` (proof elided · prova elidida)

> An exact two-coordinate update on a common bit, with arbitrary remaining
> context. The first coordinate includes the correlation of the signed contrasts.

```lean
theorem merge_shared_bit (t : ℝ) (a₀ a₁ b₀ b₁ : ℂ) :
    mergeRecord (pairRecord t a₀ a₁) (pairRecord t b₀ b₁) =
      pairRecord t (a₀*b₀) (a₁*b₁) := …
```

**theorem** `GoalPNP.JonesTerminalInscription.recover_pair` (proof elided · prova elidida)

```lean
theorem recover_pair (t : ℝ) (lo hi : ℂ) :
    let z := …
```

### `TGLExt.JonesTowerZ` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/JonesTowerZ.lean)

> # A torre de Jones produz Z
>
> A operação atômica é a esperança condicional booleana: eliminar o primeiro bit
> pela média das suas duas fibras. Esta é a operação de Jones de peso Markov 1/2
> e índice 2. Iterá-la produz a soma normalizada sobre os 2^n Nomes; multiplicar
> pelo índice acumulado 2^n devolve a soma sem normalização.
>
> O peso booleano 1/2 não é identificado com β_TGL. O acoplamento entra somente
> no peso diagonal `(1 - β)^(k*c(x))`, mantido como parâmetro: nenhum valor de β
> é escrito como literal neste módulo.
>
> O que é provado:
> 1. um degrau satisfaz `sum E(f) = (sum f)/2`;
> 2. n degraus produzem `(sum f)/(2^n)`;
> 3. o índice acumulado `2^n` recupera `sum f`;
> 4. para toda função de custo `c`, isso produz `Z(q) = Σ_x q^(c(x))`;
> 5. em particular, a torre produz a soma do relógio `(1 - β)^k` para qualquer
>    função de custo, qualquer β e qualquer k.
>
> O que NÃO é provado: uma aproximação racional executável, uma representação
> polinomial dos resíduos para toda CNF, uma FinTM2 concreta, um polinômio de
> transições ou `AFronteira`. Uma esperança condicional sobre uma função global
> não vale como uma transição elementar da máquina de fita. Este módulo é uma
> ponte algébrica autônoma, sem `sorry` e sem axioma novo.

**def** `TGLExt.JonesTowerZ.bitExpectation`

> A esperança condicional booleana: elimina o primeiro bit pela média das
>     duas fibras. É a operação atômica da torre de Jones de peso 1/2.

```lean
noncomputable def bitExpectation {n : ℕ}
    (f : (Fin (n + 1) → Bool) → ℝ) : (Fin n → Bool) → ℝ :=
  fun x => (f (Fin.cons false x) + f (Fin.cons true x)) / 2
```

**def** `TGLExt.JonesTowerZ.jonesRead`

> A iteração da esperança condicional até o canto escalar.

```lean
noncomputable def jonesRead : (n : ℕ) → ((Fin n → Bool) → ℝ) → ℝ
  | 0, f => f Fin.elim0
  | n + 1, f => jonesRead n (bitExpectation f)
```

**theorem** `TGLExt.JonesTowerZ.sum_bitExpectation` (proof elided · prova elidida)

> Uma projeção de Jones divide a soma global pelo índice 2.

```lean
theorem sum_bitExpectation {n : ℕ} (f : (Fin (n + 1) → Bool) → ℝ) :
    (∑ x : Fin n → Bool, bitExpectation f x) =
      (∑ y : Fin (n + 1) → Bool, f y) / 2 := …
```

**theorem** `TGLExt.JonesTowerZ.jonesRead_eq_normalized` (proof elided · prova elidida)

> A torre inteira produz a média sobre os 2^n Nomes; nenhum termo é perdido.

```lean
theorem jonesRead_eq_normalized (n : ℕ) (f : (Fin n → Bool) → ℝ) :
    jonesRead n f = (∑ x : Fin n → Bool, f x) / (2 : ℝ) ^ n := …
```

**theorem** `TGLExt.JonesTowerZ.two_pow_mul_jonesRead` (proof elided · prova elidida)

> O índice acumulado 2^n recupera a soma não normalizada.

```lean
theorem two_pow_mul_jonesRead (n : ℕ) (f : (Fin n → Bool) → ℝ) :
    (2 : ℝ) ^ n * jonesRead n f = ∑ x : Fin n → Bool, f x := …
```

**theorem** `TGLExt.JonesTowerZ.jones_produces_Z` (proof elided · prova elidida)

> A torre produz a função de partição de QUALQUER custo finito.

```lean
theorem jones_produces_Z (n : ℕ) (c : (Fin n → Bool) → ℕ) (q : ℝ) :
    (2 : ℝ) ^ n * jonesRead n (fun x => q ^ (c x)) =
      ∑ x : Fin n → Bool, q ^ (c x) := …
```

**theorem** `TGLExt.JonesTowerZ.jones_produces_normalized_Z` (proof elided · prova elidida)

> Forma normalizada da produção de Z pela torre.

```lean
theorem jones_produces_normalized_Z (n : ℕ) (c : (Fin n → Bool) → ℕ) (q : ℝ) :
    jonesRead n (fun x => q ^ (c x)) =
      (∑ x : Fin n → Bool, q ^ (c x)) / (2 : ℝ) ^ n := …
```

**theorem** `TGLExt.JonesTowerZ.jones_produces_beta_Z` (proof elided · prova elidida)

> A leitura do relógio β é produzida pela torre, sem literal e sem
>     hipótese sobre a existência de uma solução.

```lean
theorem jones_produces_beta_Z (n : ℕ) (c : (Fin n → Bool) → ℕ)
    (β : ℝ) (k : ℕ) :
    (2 : ℝ) ^ n * jonesRead n (fun x => (1 - β) ^ (k * c x)) =
      ∑ x : Fin n → Bool, (1 - β) ^ (k * c x) := …
```

**theorem** `TGLExt.JonesTowerZ.jones_produces_normalized_beta_Z` (proof elided · prova elidida)

> A mesma leitura β na escala normalizada usada pelo relógio.

```lean
theorem jones_produces_normalized_beta_Z (n : ℕ) (c : (Fin n → Bool) → ℕ)
    (β : ℝ) (k : ℕ) :
    jonesRead n (fun x => (1 - β) ^ (k * c x)) =
      (∑ x : Fin n → Bool, (1 - β) ^ (k * c x)) / (2 : ℝ) ^ n := …
```

### `TGLExt.MaskSupportJones` · v417 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/MaskSupportJones.lean)

**def** `GoalPNP.MaskSupportJones.project`

> All masks with the same letters on the active names share this query.

```lean
def project (S : Finset (Fin n)) (M : Mask n) : Mask n :=
  fun i => if i ∈ S then M i else .left
```

**def** `GoalPNP.MaskSupportJones.width`

```lean
def width (a : Letter) : ℕ := (if (bits a).1 then 1 else 0) + (if (bits a).2 then 1 else 0)
```

**def** `GoalPNP.MaskSupportJones.outside`

> Each omitted coordinate contributes its own number of allowed values.

```lean
def outside (S : Finset (Fin n)) (M : Mask n) : ℕ := ∏ i, if i ∈ S then 1 else width (M i)
```

**theorem** `GoalPNP.MaskSupportJones.volume_width` (proof elided · prova elidida)

```lean
private theorem volume_width (M : Mask n) : volume M = ∏ i, width (M i) := …
```

**theorem** `GoalPNP.MaskSupportJones.volume_factor` (proof elided · prova elidida)

```lean
theorem volume_factor (S : Finset (Fin n)) (M : Mask n) :
    volume M = outside S M * volume (project S M) := …
```

**theorem** `GoalPNP.MaskSupportJones.ban_off` (proof elided · prova elidida)

```lean
private theorem ban_off (M : Mask n) (l : Literal n) (i : Fin n) (h : i ≠ l.var) :
    ban M l i = M i := …
```

**theorem** `GoalPNP.MaskSupportJones.ban_project` (proof elided · prova elidida)

```lean
private theorem ban_project (S : Finset (Fin n)) (M : Mask n) (l : Literal n) (hl : l.var ∈ S) :
    ban (project S M) l = project S (ban M l) := …
```

**theorem** `GoalPNP.MaskSupportJones.miss_off` (proof elided · prova elidida)

```lean
private theorem miss_off (M : Mask n) (c : Clausula n) (i : Fin n)
    (away : ∀ l ∈ c, i ≠ l.var) : miss M c i = M i := …
```

**theorem** `GoalPNP.MaskSupportJones.miss_project` (proof elided · prova elidida)

```lean
private theorem miss_project (S : Finset (Fin n)) (M : Mask n) (c : Clausula n)
    (hc : ∀ l ∈ c, l.var ∈ S) : miss (project S M) c = project S (miss M c) := …
```

**theorem** `GoalPNP.MaskSupportJones.outside_miss` (proof elided · prova elidida)

```lean
private theorem outside_miss (S : Finset (Fin n)) (M : Mask n) (c : Clausula n)
    (hc : ∀ l ∈ c, l.var ∈ S) : outside S (miss M c) = outside S M := …
```

**theorem** `GoalPNP.MaskSupportJones.read_factor` (proof elided · prova elidida)

> The Jones reading of the remaining formula factors through its active coordinates.
>     An incompatible omitted coordinate correctly gives a zero factor.

```lean
theorem read_factor (S : Finset (Fin n)) (p : CNF n) (M : Mask n) (t : ℝ)
    (support : varsDas p ⊆ S) :
    readReal t p M = (outside S M : ℝ) * readReal t p (project S M) := …
```

**theorem** `GoalPNP.MaskSupportJones.same_project` (proof elided · prova elidida)

```lean
theorem same_project (S : Finset (Fin n)) (M N : Mask n)
    (agree : ∀ i ∈ S, M i = N i) : project S M = project S N := …
```

**theorem** `GoalPNP.MaskSupportJones.merged_step` (proof elided · prova elidida)

> Collapse two branches before either suffix query is evaluated, paying their exact multiplicities.

```lean
theorem merged_step (S : Finset (Fin n)) (p : CNF n) (c : Clausula n) (M : Mask n) (t : ℝ)
    (support : varsDas p ⊆ S) (agree : ∀ i ∈ S, miss M c i = M i) :
    readReal t (c :: p) M =
      ((outside S M : ℝ) + (Real.exp (-t)-1) * outside S (miss M c)) * readReal t p (project S M) := …
```

**theorem** `GoalPNP.MaskSupportJones.project_miss_disjoint` (proof elided · prova elidida)

```lean
theorem project_miss_disjoint (p : CNF n) (c : Clausula n) (M : Mask n)
    (h : Disjoint (varsDas p) (varsClausula c)) :
    project (varsDas p) (miss M c) = project (varsDas p) M := …
```

**theorem** `GoalPNP.MaskSupportJones.merge_disjoint` (proof elided · prova elidida)

```lean
theorem merge_disjoint (p : CNF n) (c : Clausula n) (M : Mask n) (t : ℝ)
    (disjoint : Disjoint (varsDas p) (varsClausula c)) :
    readReal t (c :: p) M =
      ((outside (varsDas p) M : ℝ) + (Real.exp (-t)-1) * outside (varsDas p) (miss M c)) *
        readReal t p (project (varsDas p) M) := …
```

### `TGLExt.MinSweep` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/MinSweep.lean)

**def** `GoalPNP.MinSweep.sweep`

> Apply each binary elimination step once, in the supplied order.

```lean
def sweep (pivot : Fin n → F → F) (vs : List (Fin n)) (f : F) : F :=
  vs.foldl (fun current v => pivot v current) f
```

**theorem** `GoalPNP.MinSweep.threshold` (proof elided · prova elidida)

> Every threshold is reached exactly when an assignment extending the fixed
> coordinates reaches it. Repeated pivots and an empty sweep are allowed.

```lean
theorem threshold (vs : List (Fin n)) (f : F) (x : Fin n → Bool) (k : ℕ) :
    score (sweep pivot vs f) x ≤ k ↔
      ∃ y, (∀ i, i ∉ vs → y i = x i) ∧ score f y ≤ k := …
```

**theorem** `GoalPNP.MinSweep.optimum` (proof elided · prova elidida)

```lean
theorem optimum (f : F) :
    let k := …
```

### `TGLExt.MirrorFieldScale` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/MirrorFieldScale.lean)

**def** `GoalPNP.MirrorFieldScale.maximum`

```lean
private def maximum {ι : Type} [Fintype ι] [Nonempty ι] (f : ι → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty f
```

**theorem** `GoalPNP.MirrorFieldScale.maximum_map` (proof elided · prova elidida)

```lean
private theorem maximum_map {ι : Type} [Fintype ι] [Nonempty ι]
    (f : ι → ℝ) (u : ℝ → ℝ)
    (preserves : ∀ i j, f i ≤ f j → u (f i) ≤ u (f j)) :
    maximum (fun i => u (f i)) = u (maximum f) := …
```

**abbrev** `GoalPNP.MirrorFieldScale.Assignment`

```lean
abbrev Assignment (p : FormulaCrua) := Fin (nomesDaFita p) → Bool
```

**def** `GoalPNP.MirrorFieldScale.field`

> The real, unit-initial-amplitude field at half a nat, before normalization.

```lean
def field (p : FormulaCrua) (x : Assignment p) : ℝ :=
  Real.exp (-(custoCNF (paraCNF p) x : ℝ) / 2)
```

**def** `GoalPNP.MirrorFieldScale.gMax`

> The real scale calculation of REFLECT on the supplied field. It ranges over
> every assignment; its definition makes no complexity claim for producing the field.

```lean
def gMax (p : FormulaCrua) : ℝ := maximum (fun x => Real.sqrt |field p x|)
```

**theorem** `GoalPNP.MirrorFieldScale.field_maximum` (proof elided · prova elidida)

```lean
theorem field_maximum (c : TGLCoupling) (p : FormulaCrua) :
    maximum (field p) = rawPeak c p := …
```

**theorem** `GoalPNP.MirrorFieldScale.gMax_squared` (proof elided · prova elidida)

```lean
theorem gMax_squared (c : TGLCoupling) (p : FormulaCrua) :
    gMax p ^ 2 = rawPeak c p := …
```

**def** `GoalPNP.MirrorFieldScale.guardedMaximum`

```lean
def guardedMaximum (p : FormulaCrua) : ℝ :=
  maximum (fun x : Assignment p => (pack (pairAt (guarded (paraCNF p)) meioTom x)).1 ^ 2)
```

**theorem** `GoalPNP.MirrorFieldScale.guarded_maximum_eq` (proof elided · prova elidida)

```lean
theorem guarded_maximum_eq (c : TGLCoupling) (p : FormulaCrua) :
    guardedMaximum p = 1 + rawPeak c p ^ 2 := …
```

### `TGLExt.MonotoneSupport` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/MonotoneSupport.lean)

**def** `GoalPNP.MonotoneSupport.readMarked`

> Refuse an inconsistent list of required literals as soon as it occurs.
> The counter charges every consistency query, including the initial, terminal
> and refused queries. The imported firstSuccess skips the remaining alternatives
> as soon as one succeeds.

```lean
def readMarked {n : Nat} : CNF n → List (Literal n) → Bool × Nat
  | [], marks => (consistent marks, 1)
  | c :: p, marks =>
    if consistent marks then
      let answer := firstSuccess (fun l => readMarked p (l :: marks)) c
      (answer.1, 1 + answer.2)
    else (false, 1)
```

**theorem** `GoalPNP.MonotoneSupport.inconsistent_search` (proof elided · prova elidida)

```lean
private theorem inconsistent_search {n : Nat} (p : CNF n) (marks : List (Literal n))
    (h : consistent marks = false) : search p marks = false := …
```

**theorem** `GoalPNP.MonotoneSupport.readMarked_eq_search` (proof elided · prova elidida)

```lean
theorem readMarked_eq_search {n : Nat} (p : CNF n) (marks : List (Literal n)) :
    (readMarked p marks).1 = search p marks := …
```

**theorem** `GoalPNP.MonotoneSupport.readMarked_correct` (proof elided · prova elidida)

```lean
theorem readMarked_correct {n : Nat} (p : CNF n) :
    (readMarked p []).1 = true ↔ SAT p := …
```

**def** `GoalPNP.MonotoneSupport.units`

> A family containing only singleton clauses in its given order.

```lean
def units {n : Nat} (ls : List (Literal n)) : CNF n := ls.map fun l => [l]
```

**theorem** `GoalPNP.MonotoneSupport.firstSingleton` (proof elided · prova elidida)

```lean
private theorem firstSingleton {α : Type} (visit : α → Bool × Nat) (a : α) :
    firstSuccess visit [a] = visit a := …
```

**theorem** `GoalPNP.MonotoneSupport.linear_checks_unit` (proof elided · prova elidida)

> Holds on both answers, with arbitrary initial marks. Conflicts can only
> shorten this scan. This counts consistency queries, not TM2 movements.

```lean
theorem linear_checks_unit {n : Nat} (ls marks : List (Literal n)) :
    (readMarked (units ls) marks).2 ≤ ls.length + 1 := …
```

**theorem** `GoalPNP.MonotoneSupport.support_pair_does_not_determine_clause` (proof elided · prova elidida)

> If two subquery counts are replaced by their nonzero bits, even the bit
> of the difference is lost. Both pairs below come from actual one-variable
> CNFs and the same new positive unit clause.

```lean
theorem support_pair_does_not_determine_clause :
    ¬ ∃ merge : Bool → Bool → Bool, ∀ (p : CNF 1) (c : Clausula 1),
      merge (decide (0 < (Codex.LabeledQueries.run p Codex.LabeledQueries.free).1))
        (decide (0 < (Codex.LabeledQueries.run p
          (Codex.LabeledQueries.miss Codex.LabeledQueries.free c)).1)) =
      decide (0 < (Codex.LabeledQueries.run (c :: p) Codex.LabeledQueries.free).1) := …
```

### `TGLExt.MonotoneSupportCost` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/MonotoneSupportCost.lean)

**def** `GoalPNP.MonotoneSupport.AllPositive`

```lean
private def AllPositive (ms : List (Literal 3)) : Prop := ∀ l ∈ ms, l.pos = true
```

**theorem** `GoalPNP.MonotoneSupport.pos_cons` (proof elided · prova elidida)

```lean
private theorem pos_cons (i : Fin 3) {ms : List (Literal 3)} (h : AllPositive ms) :
    AllPositive (pos i :: ms) := …
```

**theorem** `GoalPNP.MonotoneSupport.consistent_pos` (proof elided · prova elidida)

```lean
private theorem consistent_pos (ms : List (Literal 3)) (h : AllPositive ms) :
    consistent ms = true := …
```

**theorem** `GoalPNP.MonotoneSupport.conflict` (proof elided · prova elidida)

```lean
private theorem conflict (ms : List (Literal 3)) :
    consistent (neg 2 :: pos 2 :: ms) = false := …
```

**theorem** `GoalPNP.MonotoneSupport.hard_checks_from_positive` (proof elided · prova elidida)

> Each unsuccessful node visits both positive children. At the bottom, the
> two unit clauses and their rejected leaf contribute three consistency checks.

```lean
theorem hard_checks_from_positive (k : Nat) (ms : List (Literal 3))
    (h : ∀ l ∈ ms, l.pos = true) :
    readMarked (hard k) ms = (false, 4 * 2^k - 1) := …
```

**theorem** `GoalPNP.MonotoneSupport.hard_checks_and_input` (proof elided · prova elidida)

```lean
theorem hard_checks_and_input (k : Nat) :
    readMarked (hard k) [] = (false, 4 * 2^k - 1) ∧ (original (hard k)).length = 4*k + 8 := …
```

### `TGLExt.NoReaderlessMachine` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/NoReaderlessMachine.lean)

> # Impossibilidade da máquina sem leitor — dualidade da luz no XOR-psibit
>
> Prova que nenhuma máquina que leia apenas o estado pós-colapso (`diagExpect`)
> ou apenas o peso (`weight`) pode realizar `XOR`. O leitor separante na fronteira
> (`readVerb`) é matematicamente necessário.

**theorem** `TGLExt.NoReaderlessMachine.no_post_collapse_xor_machine` (proof elided · prova elidida)

> ★ NÃO EXISTE MÁQUINA PÓS-COLAPSO PARA XOR:
>     se a leitura acontece depois da dissipação (`diagExpect`), `false = true`.

```lean
theorem no_post_collapse_xor_machine :
    ¬ ∃ M : Matrix (Fin 2) (Fin 2) ℂ → Bool, ∀ a b : Bool,
      M (diagExpect (rhoOut (transportedAngle a b))) = Bool.xor a b := …
```

**theorem** `TGLExt.NoReaderlessMachine.no_weight_only_xor_machine` (proof elided · prova elidida)

> ★ NÃO EXISTE MÁQUINA SOMENTE-PESO PARA XOR:
>     o peso `1/2` é idêntico nos dois bits; sem o Verbo (`readVerb`), `XOR` não fecha.

```lean
theorem no_weight_only_xor_machine :
    ¬ ∃ M : ℝ → Bool, ∀ a b : Bool,
      M (codeAmp (transportedAngle a b)).weight = Bool.xor a b := …
```

**theorem** `TGLExt.NoReaderlessMachine.light_duality_xor` (proof elided · prova elidida)

> Síntese da dualidade da luz no nível de porta:
>     a leitura de fronteira decide `XOR`, enquanto o colapso e o peso sozinhos não decidem.

```lean
theorem light_duality_xor :
    (∀ a b : Bool, readVerb (codeAmp (transportedAngle a b)) = Bool.xor a b) ∧
    (¬ ∃ M : Matrix (Fin 2) (Fin 2) ℂ → Bool, ∀ a b : Bool,
      M (diagExpect (rhoOut (transportedAngle a b))) = Bool.xor a b) ∧
    (¬ ∃ M : ℝ → Bool, ∀ a b : Bool,
      M (codeAmp (transportedAngle a b)).weight = Bool.xor a b) := …
```

### `TGLExt.OBitDoSentido` · v417 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OBitDoSentido.lean)

> # O bit do sentido
>
> O kernel tem que a leitura da partição decide toda fórmula de `n` variáveis exatamente quando
> o tempo passa da carga de `n` bits (`a_contagem_e_a_carga_para_formulas`). Este módulo fixa a
> folga em um bit: no tempo `(n + 1)·ln 2`,
>
> * `a_verdade_le_pelo_menos_um`: a fórmula com solução lê pelo menos `1`;
> * `★ a_mentira_le_no_maximo_meio`: a fórmula sem solução lê no máximo `1/2`;
> * `o_bit_do_sentido`: os dois vereditos ficam separados por um fator dois, isto é, por um bit;
> * `a_mentira_le_no_maximo_a_folga`: com folga `m` acima da carga, a mentira lê no máximo `e^{-m}`;
> * `★★ a_meia_nat_separa_o_sentido`: com meia nat de folga, a verdade lê pelo menos `1` e a mentira
>   lê no máximo `e^{-1/2}`, o inverso da raiz de `e` (`a_meia_nat_e_o_inverso_da_raiz_de_e`);
> * `nenhum_passo_e_de_graca`: se cada passo paga `β > 0`, mais um passo paga estritamente mais;
> * `★ o_relogio_de_quem_paga_o_minimo`: a corrida que paga no máximo o tempo do sentido dá no
>   máximo esse tempo dividido por `β` passos. A hipótese, uma corrida que paga só isso, não é
>   demonstrada aqui.
>
> É o relógio do leitor, contado em nats: um bit por variável e um bit para o veredito.
> O que NÃO está aqui: o número de passos de uma máquina de fita que produza essa leitura.
> `AFronteira` segue `[OPEN]`.

**def** `TGLExt.OBitDoSentido.tempoDoSentido`

> O tempo da leitura com um bit de folga: a carga de `n` bits e mais um bit.

```lean
noncomputable def tempoDoSentido (n : ℕ) : ℝ := ((n : ℝ) + 1) * Real.log 2
```

**theorem** `TGLExt.OBitDoSentido.tempoDoSentido_eq` (proof elided · prova elidida)

> O tempo do sentido passa da carga de `n` bits por exatamente um bit.

```lean
theorem tempoDoSentido_eq (n : ℕ) : tempoDoSentido n = (n : ℝ) * Real.log 2 + Real.log 2 := …
```

**theorem** `TGLExt.OBitDoSentido.tempoDoSentido_gt_carga` (proof elided · prova elidida)

```lean
theorem tempoDoSentido_gt_carga (n : ℕ) : (n : ℝ) * Real.log 2 < tempoDoSentido n := …
```

**theorem** `TGLExt.OBitDoSentido.a_verdade_le_pelo_menos_um` (proof elided · prova elidida)

> A fórmula com solução lê pelo menos `1` no tempo do sentido.

```lean
theorem a_verdade_le_pelo_menos_um (n : ℕ) (φ : CNF n) (h : SAT φ) :
    1 ≤ particao (custoCNF φ) (tempoDoSentido n) := …
```

**theorem** `TGLExt.OBitDoSentido.a_mentira_le_no_maximo_meio` (proof elided · prova elidida)

> ★ A fórmula sem solução lê no máximo `1/2` no tempo do sentido.

```lean
theorem a_mentira_le_no_maximo_meio (n : ℕ) (φ : CNF n) (h : ¬ SAT φ) :
    particao (custoCNF φ) (tempoDoSentido n) ≤ 1 / 2 := …
```

**theorem** `TGLExt.OBitDoSentido.o_bit_do_sentido` (proof elided · prova elidida)

> ★★ O bit do sentido: no tempo `(n + 1)·ln 2` a verdade lê pelo menos `1` e a mentira lê no
>     máximo `1/2`. Os dois vereditos ficam separados por um bit.

```lean
theorem o_bit_do_sentido (n : ℕ) (φ : CNF n) :
    (SAT φ → 1 ≤ particao (custoCNF φ) (tempoDoSentido n)) ∧
      (¬ SAT φ → particao (custoCNF φ) (tempoDoSentido n) ≤ 1 / 2) := …
```

**theorem** `TGLExt.OBitDoSentido.o_sentido_se_le_acima_de_meio` (proof elided · prova elidida)

> A leitura no tempo do sentido decide: há solução exatamente quando ela passa de `1/2`.

```lean
theorem o_sentido_se_le_acima_de_meio (n : ℕ) (φ : CNF n) :
    SAT φ ↔ 1 / 2 < particao (custoCNF φ) (tempoDoSentido n) := …
```

**theorem** `TGLExt.OBitDoSentido.a_mentira_le_no_maximo_a_folga` (proof elided · prova elidida)

> A lei da folga: no tempo `n·ln 2 + m`, com `m ≥ 0`, a fórmula sem solução lê no máximo
>     `e^{-m}`. A folga acima da carga é o que a mentira perde.

```lean
theorem a_mentira_le_no_maximo_a_folga (n : ℕ) (φ : CNF n) (h : ¬ SAT φ) {m : ℝ} (hm : 0 ≤ m) :
    particao (custoCNF φ) ((n : ℝ) * Real.log 2 + m) ≤ Real.exp (-m) := …
```

**def** `TGLExt.OBitDoSentido.tempoDaMeiaNat`

> O tempo da leitura com meia nat de folga acima da carga de `n` bits.

```lean
noncomputable def tempoDaMeiaNat (n : ℕ) : ℝ := (n : ℝ) * Real.log 2 + 1 / 2
```

**theorem** `TGLExt.OBitDoSentido.a_meia_nat_separa_o_sentido` (proof elided · prova elidida)

> ★★ A meia nat separa o sentido: com meia nat de folga acima da carga, a verdade lê pelo
>     menos `1` e a mentira lê no máximo `e^{-1/2}`.

```lean
theorem a_meia_nat_separa_o_sentido (n : ℕ) (φ : CNF n) :
    (SAT φ → 1 ≤ particao (custoCNF φ) (tempoDaMeiaNat n)) ∧
      (¬ SAT φ → particao (custoCNF φ) (tempoDaMeiaNat n) ≤ Real.exp (-(1 / 2))) := …
```

**theorem** `TGLExt.OBitDoSentido.a_meia_nat_e_o_inverso_da_raiz_de_e` (proof elided · prova elidida)

> O que a mentira lê com meia nat de folga é o inverso da raiz de `e`: a razão entre os dois
>     vereditos é pelo menos `√e`.

```lean
theorem a_meia_nat_e_o_inverso_da_raiz_de_e :
    Real.exp (-(1 / 2)) = (Real.sqrt (Real.exp 1))⁻¹ := …
```

**def** `TGLExt.OBitDoSentido.pagamento`

> O pagamento de uma corrida: cada passo paga `β`.

```lean
noncomputable def pagamento (β : ℝ) (passos : ℕ) : ℝ := β * (passos : ℝ)
```

**theorem** `TGLExt.OBitDoSentido.sem_passo_nao_ha_pagamento` (proof elided · prova elidida)

> Sem passo não há pagamento.

```lean
theorem sem_passo_nao_ha_pagamento (β : ℝ) : pagamento β 0 = 0 := …
```

**theorem** `TGLExt.OBitDoSentido.nenhum_passo_e_de_graca` (proof elided · prova elidida)

> Nenhum passo é de graça: com `β > 0`, mais um passo paga estritamente mais.

```lean
theorem nenhum_passo_e_de_graca {β : ℝ} (hβ : 0 < β) (t : ℕ) :
    pagamento β t < pagamento β (t + 1) := …
```

**theorem** `TGLExt.OBitDoSentido.o_relogio_de_quem_paga_o_minimo` (proof elided · prova elidida)

> ★ O relógio de quem paga o mínimo: se a corrida paga no máximo o tempo do sentido (a carga
>     de `n` bits e mais um bit), o número de passos é no máximo esse tempo dividido por `β`.

```lean
theorem o_relogio_de_quem_paga_o_minimo {β : ℝ} (hβ : 0 < β) (n passos : ℕ)
    (h : pagamento β passos ≤ tempoDoSentido n) :
    (passos : ℝ) ≤ tempoDoSentido n / β := …
```

### `TGLExt.OCertificadoDoPoco` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCertificadoDoPoco.lean)

> # O certificado do poço — a contagem que mata a fórmula dos pombos
>
> O certificado do poço recusa ou certifica uma fórmula pela
> forma do seu contorno: `p` blocos positivos disjuntos e `b` componentes negativas em que
> dois Nomes da mesma componente nunca valem juntos. Se `b < p`, a fórmula morre.
>
> Este módulo tipa a correção desse certificado:
>
> * `o_poco_mata`: a contagem pura. Cada bloco pede um Nome verdadeiro, os blocos são
>   disjuntos, e cada componente admite no máximo um Nome verdadeiro. Com `b < p` não há
>   atribuição.
> * `o_poco_mata_a_formula`: o mesmo sobre a `CNF` da casa. Se a fórmula contém os `p`
>   blocos positivos e, para cada par de Nomes distintos da mesma componente, a cláusula
>   binária negativa, então `¬ SAT φ`.
>
> Alcance: é a correção do certificado para as fórmulas que TÊM essa forma (a família dos
> pombos, com os Nomes em qualquer ordem). Não diz que toda fórmula insatisfazível tem um
> certificado curto, não constrói máquina e não toca `AFronteira`.

**theorem** `TGLExt.OCertificadoDoPoco.o_poco_mata` (proof elided · prova elidida)

> A contagem do poço: `p` blocos disjuntos que pedem um verdadeiro cada, `b` componentes
>     que admitem no máximo um verdadeiro cada, e `b < p`: não há atribuição.

```lean
theorem o_poco_mata {V : Type*} {p b : ℕ} (x : V → Bool) (bloco : Fin p → Set V)
    (comp : V → Fin b)
    (hpos : ∀ i, ∃ v, v ∈ bloco i ∧ x v = true)
    (hdisj : ∀ i j v, v ∈ bloco i → v ∈ bloco j → i = j)
    (hneg : ∀ u v, comp u = comp v → x u = true → x v = true → u = v)
    (h : b < p) : False := …
```

**theorem** `TGLExt.OCertificadoDoPoco.o_poco_mata_a_formula` (proof elided · prova elidida)

> O certificado do poço sobre a `CNF` da casa: blocos positivos disjuntos presentes na
>     fórmula, cláusulas binárias negativas entre Nomes distintos da mesma componente, e
>     menos componentes do que blocos. A fórmula não é satisfazível.

```lean
theorem o_poco_mata_a_formula {n p b : ℕ} (φ : CNF n) (bloco : Fin p → Clausula n)
    (comp : Fin n → Fin b)
    (hmem : ∀ i, bloco i ∈ φ)
    (hpositivo : ∀ i, ∀ l ∈ bloco i, l.pos = true)
    (hdisj : ∀ i j, ∀ l ∈ bloco i, ∀ l' ∈ bloco j, l.var = l'.var → i = j)
    (hneg : ∀ u v : Fin n, u ≠ v → comp u = comp v →
        ([⟨u, false⟩, ⟨v, false⟩] : Clausula n) ∈ φ)
    (h : b < p) : ¬ SAT φ := …
```

### `TGLExt.OConfinamentoAoResiduo` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OConfinamentoAoResiduo.lean)

> # O confinamento ao resíduo aplicado — a colisão no XOR e o controle da fita crua
>
> O lema geral está em `TGLExt.ObstrucaoDinamicaResiduo` (namespace `TGL.V417.Residuo`):
> se o passo confina ao resíduo, a máquina não é
> um leitor lento; não distingue as duas inscrições por mais passos que dê.
>
> Este módulo liga o lema ao kernel:
>
> * `colisao_xor`: `(0,0)` e `(1,0)` têm a mesma diagonal (o resíduo depois do
>   `diagExpect`) e bits opostos;
> * `xor_confinada_nao_emite`: toda máquina confinada a esse resíduo nunca emite
>   `false` numa e `true` na outra, com qualquer orçamento de passos;
> * `a_fita_crua_nao_colide` (controle): sob o resíduo da própria fita
>   (`codificaSoFormula`, injetiva) duas fórmulas de mesmo resíduo têm o
>   mesmo veredito. O lema não se aplica à máquina que vê a fita inteira.
>
> O ELO QUE FALTA para SAT, e que aqui NÃO se afirma: exibir uma projeção de resíduo
> com um par de fórmulas de vereditos opostos e provar que as transições e a saída da
> classe de máquinas em questão a respeitam. A ausência de Palavra na entrada,
> sozinha, não dá esse invariante. `AFronteiraNaLinguaClassica.AFronteira` não é
> tocada e segue [OPEN].

**def** `TGLExt.OConfinamentoAoResiduo.residuoXor`

> O resíduo do XOR: a diagonal depois do `diagExpect`.

```lean
noncomputable def residuoXor (p : Bool × Bool) : Matrix (Fin 2) (Fin 2) ℂ :=
  diagExpect (rhoOut (transportedAngle p.1 p.2))
```

**theorem** `TGLExt.OConfinamentoAoResiduo.colisao_xor` (proof elided · prova elidida)

> ★ A COLISÃO: `(0,0)` e `(1,0)` têm o mesmo resíduo e bits opostos.

```lean
theorem colisao_xor :
    residuoXor (false, false) = residuoXor (true, false) ∧
      Bool.xor false false ≠ Bool.xor true false := …
```

**theorem** `TGLExt.OConfinamentoAoResiduo.xor_confinada_nao_emite` (proof elided · prova elidida)

> ★★ NO XOR, A MÁQUINA CONFINADA AO RESÍDUO NUNCA EMITE OS DOIS BITS CERTOS:
>     `xor 0 0 = 0` numa execução e `xor 1 0 = 1` na outra, por mais passos que dê.

```lean
theorem xor_confinada_nao_emite (T : Bool × Bool → Bool × Bool)
    (hT : Confina residuoXor T)
    (le : Matrix (Fin 2) (Fin 2) ℂ → Option Bool) :
    ¬ ∃ i j : Nat,
      (∀ k : Nat, i ≤ k → le (residuoXor (evolui T k (false, false))) = some false) ∧
      (∀ k : Nat, j ≤ k → le (residuoXor (evolui T k (true, false))) = some true) := …
```

**theorem** `TGLExt.OConfinamentoAoResiduo.a_fita_crua_nao_colide` (proof elided · prova elidida)

> ★ A FITA CRUA NÃO COLIDE (controle): sob o resíduo da própria fita, duas
>     fórmulas de mesmo resíduo têm o mesmo veredito.

```lean
theorem a_fita_crua_nao_colide (f g : List (List (ℕ × Bool)))
    (h : codificaSoFormula f = codificaSoFormula g) : decideSAT f = decideSAT g := …
```

