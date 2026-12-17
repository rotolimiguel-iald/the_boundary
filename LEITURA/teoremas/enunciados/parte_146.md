<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v418 -->
# The statements of the kernel · os enunciados do kernel — part 146 of 157 · parte 146 de 157

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_145.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_147.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.PublicCNFToRaw` · v417 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PublicCNFToRaw.lean)

**def** `GoalPNP.PublicCNFToRaw.symbol`

```lean
def symbol : CNFSym → Option Simbolo
  | .clauseMark => some .fimC
  | .posMark => some .litT
  | .negMark => some .litF
  | .varMark => none
  | .endMark => some .tick
```

**def** `GoalPNP.PublicCNFToRaw.literal`

```lean
def literal : Literal → ℕ × Bool
  | .pos i => (i+1,true)
  | .neg i => (i+1,false)
```

**def** `GoalPNP.PublicCNFToRaw.formula`

> Reserve variable zero for the leading unit. Every assignment extends by setting it true.

```lean
def formula (f : CNF) : FormulaCrua := [(0,true)] :: f.map (List.map literal)
```

**theorem** `GoalPNP.PublicCNFToRaw.literal_word` (proof elided · prova elidida)

```lean
private theorem literal_word (l : Literal) :
    (encLit l).filterMap symbol = codificaLiteral (literal l) := …
```

**theorem** `GoalPNP.PublicCNFToRaw.clause_word` (proof elided · prova elidida)

```lean
private theorem clause_word (c : CLRS.Chapter34.Clause) :
    (encClause c).filterMap symbol = .fimC :: (c.map literal).flatMap codificaLiteral := …
```

**theorem** `GoalPNP.PublicCNFToRaw.clause_boundaries` (proof elided · prova elidida)

```lean
private theorem clause_boundaries (f : CNF) (s : List Simbolo) :
    (encCNF f).filterMap symbol ++ (.fimC :: s) =
      .fimC :: ((f.map (List.map literal)).flatMap codificaClausula ++ s) := …
```

**theorem** `GoalPNP.PublicCNFToRaw.encoded` (proof elided · prova elidida)

```lean
theorem encoded (f : CNF) :
    UnaryCNFWriter.translate symbol (encCNF f) = codificaFormula (formula f) := …
```

**theorem** `GoalPNP.PublicCNFToRaw.reads_literal` (proof elided · prova elidida)

```lean
private theorem reads_literal (a : ℕ → Bool) (l : Literal) :
    a (literal l).1 = (literal l).2 ↔ evalLit (fun i => a (i+1)) l := …
```

**theorem** `GoalPNP.PublicCNFToRaw.reads_clause` (proof elided · prova elidida)

```lean
private theorem reads_clause (a : ℕ → Bool) (c : CLRS.Chapter34.Clause) :
    ClauseContinuation.holds a (c.map literal) ↔ evalClause (fun i => a (i+1)) c := …
```

**theorem** `GoalPNP.PublicCNFToRaw.preserves_sat` (proof elided · prova elidida)

```lean
theorem preserves_sat (f : CNF) : SATcru (formula f) ↔ CnfSatisfiable f := …
```

**theorem** `GoalPNP.PublicCNFToRaw.preserves_width_three` (proof elided · prova elidida)

```lean
theorem preserves_width_three (f : CNF) (w : IsThreeCNF f) :
    ∀ c ∈ formula f, c.length ≤ 3 := …
```

**def** `GoalPNP.PublicCNFToRaw.writer`

> Uses the original public input encoding and the unmodified output encoding of the order.

```lean
noncomputable def writer : TM2ComputableInPolyTime encCNF codificaFormula formula where
  tm := UnaryCNFWriter.machine symbol
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2*Polynomial.X+2
  outputsFun f := by
    change TM2OutputsInTime (UnaryCNFWriter.machine symbol) ((encCNF f).map id)
      (some ((codificaFormula (formula f)).map id)) _
    simpa [encoded] using UnaryCNFWriter.outputs symbol (encCNF f)
```

### `TGLExt.PublicCookLevin` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PublicCookLevin.lean)

**theorem** `GoalPNP.PublicCookLevin.cookLevin` (proof elided · prova elidida)

```lean
theorem cookLevin : CookLevin := …
```

**theorem** `GoalPNP.PublicCookLevin.equality_iff_frontier` (proof elided · prova elidida)

> In the definitions, the polynomial raw SAT machine is exactly
> the remaining obligation for equality of the two classes.

```lean
theorem equality_iff_frontier : PIgualNPClassico ↔ AFronteira := …
```

### `TGLExt.PublicSATToRaw` · v417 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PublicSATToRaw.lean)

**def** `GoalPNP.PublicSATToRaw.tseitin`

```lean
def tseitin (x : List FormulaSym) : CNF := to3CNF_len (decode x) x.length
```

**def** `GoalPNP.PublicSATToRaw.publicWriter`

> The public machine already writes the exact encoding of this structured CNF.

```lean
noncomputable def publicWriter : _root_.Turing.TM2ComputableInPolyTime id encCNF tseitin :=
  let m := satTo3CNFComputableInPolyTime
  { tm := m.tm, inputAlphabet := m.inputAlphabet, outputAlphabet := m.outputAlphabet,
    time := m.time, outputsFun := fun x => m.outputsFun x }
```

**def** `GoalPNP.PublicSATToRaw.formula`

```lean
def formula (x : List FormulaSym) : FormulaCrua := PublicCNFToRaw.formula (tseitin x)
```

**def** `GoalPNP.PublicSATToRaw.machine`

```lean
noncomputable def machine : _root_.Turing.TM2ComputableInPolyTime id codificaFormula formula where
  tm := compMachine publicWriter PublicCNFToRaw.writer
  inputAlphabet := compInputAlphabet publicWriter PublicCNFToRaw.writer
  outputAlphabet := compOutputAlphabet publicWriter PublicCNFToRaw.writer
  time := compTime publicWriter PublicCNFToRaw.writer
  outputsFun := comp_outputsFun publicWriter PublicCNFToRaw.writer
```

**theorem** `GoalPNP.PublicSATToRaw.four_pushes` (proof elided · prova elidida)

```lean
private theorem four_pushes : _root_.Turing.TM2Comp.maxPushCount₁ publicWriter = 4 := …
```

**theorem** `GoalPNP.PublicSATToRaw.machine_time` (proof elided · prova elidida)

> The bound for both writers is quadratic, including the intermediate tape.

```lean
theorem machine_time (n : ℕ) : machine.time.eval n =
    7200 * n ^ 2 + 27002 * n + 18002 := …
```

**theorem** `GoalPNP.PublicSATToRaw.writer` (proof elided · prova elidida)

```lean
theorem writer : Nonempty (_root_.Turing.TM2ComputableInPolyTime id codificaFormula formula) := …
```

**theorem** `GoalPNP.PublicSATToRaw.correct` (proof elided · prova elidida)

```lean
theorem correct (x : List FormulaSym) : x ∈ CLRS.Chapter34.SAT ↔ SATcru (formula x) := …
```

**theorem** `GoalPNP.PublicSATToRaw.width_three` (proof elided · prova elidida)

```lean
theorem width_three (x : List FormulaSym) : ∀ c ∈ formula x, c.length ≤ 3 := …
```

**theorem** `GoalPNP.PublicSATToRaw.reduce` (proof elided · prova elidida)

> Compose a physical writer into public formula-SAT with the physical local encoder.

```lean
theorem reduce {α Γ : Type} {ea : α → List Γ} {A : α → Prop} {g : α → List FormulaSym}
    (m : _root_.Turing.TM2ComputableInPolyTime ea id g)
    (hg : ∀ a, A a ↔ g a ∈ CLRS.Chapter34.SAT) : ReduzASAT ea A := …
```

**theorem** `GoalPNP.PublicSATToRaw.of_public_reduction` (proof elided · prova elidida)

> The source encoding need only represent the language on its actual inputs.

```lean
theorem of_public_reduction {α Γ : Type} (ea : α → List Γ) (A : α → Prop)
    (L : CLRS.Chapter34.Language Γ) (represents : ∀ a, A a ↔ ea a ∈ L)
    (r : PolyTimeReducible L CLRS.Chapter34.SAT) : ReduzASAT ea A := …
```

### `TGLExt.PublicVerifierAdapter` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PublicVerifierAdapter.lean)

**def** `GoalPNP.PublicVerifierAdapter.source`

```lean
private def source (q : List Γ × α) := publicPair q.1 (ea q.2)
```

**def** `GoalPNP.PublicVerifierAdapter.translate`

```lean
private def translate [DecidableEq Γ] (q : List Γ × α) : α × List Bool :=
  (q.2, q.1.map (decodeBit bit))
```

**def** `GoalPNP.PublicVerifierAdapter.prepare`

```lean
private noncomputable def prepare [Fintype Γ] [DecidableEq Γ] :
    TM2ComputableInPolyTime (source ea) (juntaNaFita ea sep bit) (translate bit) where
  tm := (conversion sep (bit ∘ decodeBit bit)).tm
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := by
    intro q
    change TM2OutputsInTime (machine sep (bit ∘ decodeBit bit)) ((publicPair q.1 (ea q.2)).map id)
      (some ((juntaNaFita ea sep bit (translate bit q)).map id)) _
    simpa [juntaNaFita, translate, List.map_map, List.append_assoc, source]
      using outputs sep (bit ∘ decodeBit bit) q.1 (ea q.2)
```

**theorem** `GoalPNP.PublicVerifierAdapter.identical_inputs` (proof elided · prova elidida)

> The old verifier makes the same decision on any two physically identical encodings,
> including collisions of the two Boolean letters.

```lean
private theorem identical_inputs (D : TM2ComputableInPolyTime (juntaNaFita ea sep bit)
    (fun b : Bool => [b]) V) (a : α) (u v : List Bool) (h : u.map bit = v.map bit) :
    V (a, u) = V (a, v) := …
```

**theorem** `GoalPNP.PublicVerifierAdapter.represented` (proof elided · prova elidida)

```lean
private theorem represented (D : TM2ComputableInPolyTime (juntaNaFita ea sep bit)
    (fun b : Bool => [b]) V) (a : α) (w : List Bool) :
    V (a, (w.map bit).map (decodeBit bit)) = V (a, w) := …
```

**theorem** `GoalPNP.PublicVerifierAdapter.witness_spec` (proof elided · prova elidida)

> The public certificate may use the full input alphabet. The original Boolean
> certificate still gives a public witness, and every public witness decodes to a
> Boolean witness of exactly the same length.

```lean
theorem witness_spec {A : α → Prop} (p : Polynomial ℕ)
    (D : TM2ComputableInPolyTime (juntaNaFita ea sep bit) (fun b : Bool => [b]) V)
    (spec : ∀ a, A a ↔ ∃ w : List Bool, w.length ≤ p.eval (ea a).length ∧ V (a, w) = true)
    (a : α) : A a ↔ ∃ c : List Γ, c.length ≤ p.eval (ea a).length ∧
      V (a, c.map (decodeBit bit)) = true := …
```

**theorem** `GoalPNP.PublicVerifierAdapter.public_verifier` (proof elided · prova elidida)

> A single actual verifier on the public pair encoding, with a polynomial bound
> on every encoded input, for every certificate over the source alphabet.

```lean
theorem public_verifier
    (D : TM2ComputableInPolyTime (juntaNaFita ea sep bit) (fun b : Bool => [b]) V) :
    Nonempty (TM2ComputableInPolyTime (fun q : List Γ × α => publicPair q.1 (ea q.2))
      (fun b : Bool => [b]) (fun q => V (q.2, q.1.map (decodeBit bit)))) := …
```

### `TGLExt.RawEchoGuard` · v417 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/RawEchoGuard.lean)

**def** `GoalPNP.RawEchoGuard.guardResult`

```lean
def guardResult (p : FormulaCrua) : Option Bool :=
  if p.any List.isEmpty then some false else if p.all (fun c => c.any Prod.snd) then some true else none
```

**theorem** `GoalPNP.RawEchoGuard.reject_empty` (proof elided · prova elidida)

```lean
theorem reject_empty (p : FormulaCrua) (h : p.any List.isEmpty = true) :
    decideSAT p = false := …
```

**theorem** `GoalPNP.RawEchoGuard.accept_positive` (proof elided · prova elidida)

```lean
theorem accept_positive (p : FormulaCrua) (h : p.all (fun c => c.any Prod.snd) = true) :
    decideSAT p = true := …
```

**theorem** `GoalPNP.RawEchoGuard.guardResult_sound` (proof elided · prova elidida)

```lean
theorem guardResult_sound (p : FormulaCrua) (b : Bool) (h : guardResult p = some b) :
    decideSAT p = b := …
```

**structure** `GoalPNP.RawEchoGuard.Scan`

```lean
structure Scan where
  emptySeen : Bool
  everyPositive : Bool
  seenLiteral : Bool
  seenPositive : Bool
  deriving DecidableEq, Fintype
```

**def** `GoalPNP.RawEchoGuard.start`

```lean
def start : Scan := ⟨false,true,false,false⟩
```

**def** `GoalPNP.RawEchoGuard.advance`

```lean
def advance (s : Scan) : Simbolo → Scan
  | .litT => {s with seenLiteral := true, seenPositive := true}
  | .litF => {s with seenLiteral := true}
  | .fimC => ⟨s.emptySeen || !s.seenLiteral,s.everyPositive && s.seenPositive,false,false⟩
  | _ => s
```

**def** `GoalPNP.RawEchoGuard.verdict`

```lean
def verdict (s : Scan) : Option Bool :=
  if s.emptySeen then some false else if s.everyPositive then some true else none
```

**def** `GoalPNP.RawEchoGuard.code`

```lean
def code (v : Option Bool) : List Bool := v.toList
```

**theorem** `GoalPNP.RawEchoGuard.ticks` (proof elided · prova elidida)

```lean
private theorem ticks (n : ℕ) (s : Scan) : (List.replicate n .tick).foldl advance s = s := …
```

**theorem** `GoalPNP.RawEchoGuard.literals` (proof elided · prova elidida)

```lean
private theorem literals (c : List (ℕ × Bool)) (s : Scan) :
    (c.flatMap codificaLiteral).foldl advance s =
      ⟨s.emptySeen,s.everyPositive,s.seenLiteral || !c.isEmpty,s.seenPositive || c.any Prod.snd⟩ := …
```

**theorem** `GoalPNP.RawEchoGuard.clause` (proof elided · prova elidida)

```lean
private theorem clause (c : List (ℕ × Bool)) (e a : Bool) :
    (codificaClausula c).foldl advance ⟨e,a,false,false⟩ =
      ⟨e || c.isEmpty,a && c.any Prod.snd,false,false⟩ := …
```

**theorem** `GoalPNP.RawEchoGuard.clauses` (proof elided · prova elidida)

```lean
private theorem clauses (p : FormulaCrua) (e a : Bool) :
    (p.flatMap codificaClausula).foldl advance ⟨e,a,false,false⟩ =
      ⟨e || p.any List.isEmpty,a && p.all (fun c => c.any Prod.snd),false,false⟩ := …
```

**theorem** `GoalPNP.RawEchoGuard.scan_correct` (proof elided · prova elidida)

```lean
theorem scan_correct (p : FormulaCrua) :
    verdict ((codificaSoFormula p).foldl advance start) = guardResult p := …
```

**abbrev** `GoalPNP.RawEchoGuard.Alphabet`

```lean
abbrev Alphabet : Bool → Type
  | false => Simbolo
  | true => Bool
```

**def** `GoalPNP.RawEchoGuard.finish`

```lean
private def finish (v : Option Bool) : TM2.Stmt Alphabet Scan (Option Simbolo) :=
  match v with
  | none => .halt
  | some b => .push true (fun _ => b) .halt
```

**def** `GoalPNP.RawEchoGuard.machine`

```lean
def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := true
  Γ := Alphabet
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  Λ := Scan
  main := start
  σ := Option Simbolo
  initialState := none
  m s := .pop false (fun _ x => x) (.branch Option.isSome
    (.goto (fun r => advance s (r.getD .sep))) (finish (verdict s)))
```

**def** `GoalPNP.RawEchoGuard.tapes`

```lean
private def tapes (w : List Simbolo) (o : List Bool) : (k : Bool) → List (Alphabet k)
  | false => w
  | true => o
```

**def** `GoalPNP.RawEchoGuard.cfg`

```lean
private def cfg (l : Option Scan) (v : Option Simbolo) (w : List Simbolo) (o : List Bool) :
    machine.Cfg := ⟨l,v,tapes w o⟩
```

**theorem** `GoalPNP.RawEchoGuard.consume` (proof elided · prova elidida)

```lean
private theorem consume (s : Scan) (v : Option Simbolo) (a : Simbolo) (w : List Simbolo) :
    machine.step (cfg (some s) v (a::w) []) = some (cfg (some (advance s a)) (some a) w []) := …
```

**theorem** `GoalPNP.RawEchoGuard.stop` (proof elided · prova elidida)

```lean
private theorem stop (s : Scan) (v : Option Simbolo) :
    machine.step (cfg (some s) v [] []) = some (cfg none none [] (code (verdict s))) := …
```

**def** `GoalPNP.RawEchoGuard.tick`

```lean
private def tick (c : Option machine.Cfg) := c.bind machine.step
```

**theorem** `GoalPNP.RawEchoGuard.runWord` (proof elided · prova elidida)

```lean
private theorem runWord (s : Scan) (v : Option Simbolo) (w : List Simbolo) :
    tick^[w.length+1] (some (cfg (some s) v w [])) =
      some (cfg none none [] (code (verdict (w.foldl advance s)))) := …
```

**def** `GoalPNP.RawEchoGuard.outputs`

```lean
def outputs (p : FormulaCrua) :
    TM2OutputsInTime machine (codificaSoFormula p) (some (code (guardResult p)))
      ((codificaSoFormula p).length+1) := by
  let w := codificaSoFormula p
  have init : initList machine w = cfg (some start) none w [] := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  have halt : haltList machine (code (guardResult p)) = cfg none none [] (code (guardResult p)) := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  refine ⟨⟨w.length+1,?_⟩,le_rfl⟩
  change tick^[w.length+1] (some (initList machine w)) = some (haltList machine (code (guardResult p)))
  rw [init,runWord,halt,scan_correct]
```

**def** `GoalPNP.RawEchoGuard.classifier`

```lean
noncomputable def classifier : TM2ComputableInPolyTime codificaSoFormula code guardResult where
  tm := machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.X + 1
  outputsFun := by
    intro p
    change TM2OutputsInTime machine ((codificaSoFormula p).map id) (some ((code (guardResult p)).map id)) _
    simpa only [List.map_id,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_one] using outputs p
```

**theorem** `GoalPNP.RawEchoGuard.continuation_iff` (proof elided · prova elidida)

```lean
theorem continuation_iff (p : FormulaCrua) :
    guardResult p = none ↔ p.any List.isEmpty = false ∧ p.all (fun c => c.any Prod.snd) = false := …
```

**def** `GoalPNP.RawEchoGuard.outputs_decided`

```lean
def outputs_decided (p : FormulaCrua) (b : Bool) (hit : guardResult p = some b) :
    TM2OutputsInTime machine (codificaSoFormula p) (some (codificaSaida (decideSAT p)))
      ((codificaSoFormula p).length+1) := by
  rw [guardResult_sound p b hit]
  simpa only [hit,code,Option.toList_some,codificaSaida] using outputs p
```

**def** `GoalPNP.RawEchoGuard.outputs_continue`

```lean
def outputs_continue (p : FormulaCrua) (unresolved : guardResult p = none) :
    TM2OutputsInTime machine (codificaSoFormula p) (some [])
      ((codificaSoFormula p).length+1) := by
  have run := outputs p
  rw [unresolved] at run
  exact run
```

**theorem** `GoalPNP.RawEchoGuard.first_echo` (proof elided · prova elidida)

> The empty continuation is itself an observable output of the completed pass.

```lean
theorem first_echo (p : FormulaCrua) (j : ℕ) :
    FirstReadEcho.echo machine (codificaSoFormula p) j =
      if j = (codificaSoFormula p).length+1 then some (code (guardResult p)) else none := …
```

### `TGLExt.RawSupportCost` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/RawSupportCost.lean)

**def** `GoalPNP.RawSupportCost.rawFamily`

> Raw clauses in exactly the order read by the direct reader.

```lean
def rawFamily : Nat → FormulaCrua
  | 0 => [[(2,true)],[(2,false)]]
  | k+1 => [(0,true),(1,true)] :: rawFamily k
```

**theorem** `GoalPNP.RawSupportCost.tape_length` (proof elided · prova elidida)

```lean
theorem tape_length (k : Nat) :
    (codificaSoFormula (rawFamily k)).length = 4 * k + 10 := …
```

**def** `GoalPNP.RawSupportCost.atArity`

> A fixed map permits induction on k even though paraCNF computes a new
> ambient arity from the length of each complete input tape.

```lean
private def atArity {n : Nat} (label : Nat → Fin n) (p : FormulaCrua) : CNF n :=
  p.map fun c => c.map fun q => (⟨label q.1, q.2⟩ : Literal n)
```

**theorem** `GoalPNP.RawSupportCost.keep_positive` (proof elided · prova elidida)

```lean
private theorem keep_positive {n : Nat} (j : Fin n) (ms : List (Literal n))
    (h : ∀ l ∈ ms, l.pos = true) :
    ∀ l ∈ (⟨j,true⟩ : Literal n) :: ms, l.pos = true := …
```

**theorem** `GoalPNP.RawSupportCost.positive_consistent` (proof elided · prova elidida)

```lean
private theorem positive_consistent {n : Nat} (ms : List (Literal n))
    (h : ∀ l ∈ ms, l.pos = true) :
    consistent ms = true := …
```

**theorem** `GoalPNP.RawSupportCost.conflicting` (proof elided · prova elidida)

```lean
private theorem conflicting {n : Nat} (j : Fin n) (ms : List (Literal n)) :
    consistent (⟨j,false⟩ :: ⟨j,true⟩ :: ms) = false := …
```

**theorem** `GoalPNP.RawSupportCost.checks_at_arity` (proof elided · prova elidida)

```lean
private theorem checks_at_arity {n : Nat} (label : Nat → Fin n) (k : Nat)
    (ms : List (Literal n)) (h : ∀ l ∈ ms, l.pos = true) :
    readMarked (atArity label (rawFamily k)) ms = (false, 4 * 2^k - 1) := …
```

**theorem** `GoalPNP.RawSupportCost.direct_reader_and_actual_input` (proof elided · prova elidida)

> The actual input word and the monitored direct reader on that same input.

```lean
theorem direct_reader_and_actual_input (k : Nat) :
    readMarked (paraCNF (rawFamily k)) [] = (false, 4*2^k - 1) ∧
    (codificaSoFormula (rawFamily k)).length = 4*k + 10 := …
```

### `TGLExt.RawSupportReader` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/RawSupportReader.lean)

**def** `GoalPNP.MonotoneSupport.readRaw`

> Each raw index is represented in the finite space of the existing tape
> encoding. The executable search starts with no required literals.

```lean
def readRaw (p : FormulaCrua) : Bool := (readMarked (paraCNF p) []).1
```

**theorem** `GoalPNP.MonotoneSupport.readRaw_correct` (proof elided · prova elidida)

```lean
theorem readRaw_correct (p : FormulaCrua) : readRaw p = true ↔ SATcru p := …
```

### `TGLExt.RawTotalSAT` · v417 · 56 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/RawTotalSAT.lean)

**def** `GoalPNP.RawTotalSAT.Yes`

```lean
def Yes (p : FormulaCrua) (k : ℕ) (s : List Bool) : Prop :=
  ∃ low : List Bool, low.length = k ∧ verificaNaFita p (low ++ s).reverse = true
```

**theorem** `GoalPNP.RawTotalSAT.yes_zero` (proof elided · prova elidida)

```lean
theorem yes_zero (p : FormulaCrua) (s : List Bool) :
    Yes p 0 s ↔ verificaNaFita p s.reverse = true := …
```

**theorem** `GoalPNP.RawTotalSAT.yes_succ` (proof elided · prova elidida)

```lean
theorem yes_succ (p : FormulaCrua) (k : ℕ) (s : List Bool) :
    Yes p (k+1) s ↔ Yes p k (false :: s) ∨ Yes p k (true :: s) := …
```

**theorem** `GoalPNP.RawTotalSAT.yes_root` (proof elided · prova elidida)

```lean
theorem yes_root (p : FormulaCrua) : Yes p (codificaSoFormula p).length [] ↔ satisfazivel p := …
```

**inductive** `GoalPNP.RawTotalSAT.PrivateStack`

```lean
inductive PrivateStack | archive | count | scratch deriving DecidableEq, Fintype
```

**inductive** `GoalPNP.RawTotalSAT.Phase`

```lean
inductive Phase
  | start | copy (archive : Bool) | restore (archive : Bool) | answer | carry | rebuild
  | wipeA (b : Bool) | wipeC (b : Bool) | wipeT (b : Bool)
  deriving DecidableEq, Fintype
```

**abbrev** `GoalPNP.RawTotalSAT.Stack`

```lean
abbrev Stack := PrivateStack ⊕ PilhaK
```

**abbrev** `GoalPNP.RawTotalSAT.Label`

```lean
abbrev Label := Phase ⊕ Rotulo
```

**abbrev** `GoalPNP.RawTotalSAT.Alpha`

```lean
abbrev Alpha : Stack → Type
  | .inl _ => Simbolo
  | .inr k => stackAlphabet k
```

**abbrev** `GoalPNP.RawTotalSAT.Stmt`

```lean
abbrev Stmt := TM2.Stmt Alpha Label Estado
```

**abbrev** `GoalPNP.RawTotalSAT.Cfg`

```lean
abbrev Cfg := TM2.Cfg Alpha Label Estado
```

**abbrev** `GoalPNP.RawTotalSAT.z`

```lean
abbrev z : Estado := (none,false,false)
```

**def** `GoalPNP.RawTotalSAT.sel`

```lean
def sel (b : Bool) : Stack := .inl (if b then .archive else .count)
```

**def** `GoalPNP.RawTotalSAT.jump`

```lean
def jump (l : Label) : Stmt := .load (fun _ => z) (.goto (fun _ => l))
```

**def** `GoalPNP.RawTotalSAT.go`

```lean
def go (q : Phase) := jump (.inl q)
```

**def** `GoalPNP.RawTotalSAT.getSymbol`

```lean
def getSymbol (s : Estado) := s.1.getD .zero
```

**def** `GoalPNP.RawTotalSAT.popWord`

```lean
def popWord (k : Stack) (h : Alpha k = Simbolo) (yes no : Stmt) : Stmt :=
  .pop k (fun _ x => (x.map (cast h),false,false)) (.branch (fun s => s.1.isSome) yes no)
```

**def** `GoalPNP.RawTotalSAT.privatePop`

```lean
def privatePop (k : PrivateStack) := popWord (.inl k) rfl
```

**def** `GoalPNP.RawTotalSAT.sym`

```lean
def sym (b : Bool) : Simbolo := if b then .um else .zero
```

**def** `GoalPNP.RawTotalSAT.W`

```lean
def W (bs : List Bool) := codificaBits bs
```

**def** `GoalPNP.RawTotalSAT.liftVerifier`

```lean
def liftVerifier : aMaquinaTM2.Stmt → Stmt
  | .push k f q => .push (.inr k) f (liftVerifier q)
  | .pop k f q => .pop (.inr k) f (liftVerifier q)
  | .peek k f q => .peek (.inr k) f (liftVerifier q)
  | .load f q => .load f (liftVerifier q)
  | .branch h a b => .branch h (liftVerifier a) (liftVerifier b)
  | .goto l => .goto (fun v => .inr (l v))
  | .halt => .goto (fun _ => .inl .answer)
```

**def** `GoalPNP.RawTotalSAT.controller`

```lean
def controller : Phase → Stmt
  | .start => popWord (.inr .entrada) rfl
      (.push (.inl .archive) getSymbol (.push (.inl .count) (fun _ => .zero) (go .start)))
      (go (.copy false))
  | .copy b => popWord (sel b) (by cases b <;> rfl)
      (.push (.inl .scratch) getSymbol (.push (.inr .entrada) getSymbol (go (.copy b))))
      (go (.restore b))
  | .restore b => privatePop .scratch
      (.push (sel b) (fun s => cast (by cases b <;> rfl) (getSymbol s)) (go (.restore b)))
      (if b then jump (.inr .preparar) else go (.copy true))
  | .answer => .pop (.inr .saida) (fun _ x => (none,x.getD false,false))
      (.branch (fun s => s.2.1) (go (.wipeA true)) (go .carry))
  | .carry => privatePop .count
      (.branch (fun s => match s.1 with | some .um => true | _ => false)
        (.push (.inl .scratch) (fun _ => .zero) (go .carry))
        (.push (.inl .count) (fun _ => .um) (go .rebuild)))
      (go (.wipeA false))
  | .rebuild => privatePop .scratch
      (.push (.inl .count) (fun _ => .zero) (go .rebuild)) (go (.copy false))
  | .wipeA b => privatePop .archive (go (.wipeA b)) (go (.wipeC b))
  | .wipeC b => privatePop .count (go (.wipeC b)) (go (.wipeT b))
  | .wipeT b => privatePop .scratch (go (.wipeT b))
      (.push (.inr .saida) (fun _ => b) (.load (fun _ => z) .halt))
```

**def** `GoalPNP.RawTotalSAT.machine`

```lean
def machine : FinTM2 where
  K := Stack
  k₀ := .inr .entrada
  k₁ := .inr .saida
  Γ := Alpha
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  Λ := Label
  main := .inl .start
  σ := Estado
  initialState := z
  m | .inl phase => controller phase | .inr l => liftVerifier (oPrograma l)
```

**def** `GoalPNP.RawTotalSAT.banks`

```lean
def banks (a count tmp : List Simbolo) (cs : ∀ k, List (stackAlphabet k)) : ∀ k, List (Alpha k)
  | .inl .archive => a | .inl .count => count | .inl .scratch => tmp | .inr k => cs k
```

**def** `GoalPNP.RawTotalSAT.ctrl`

```lean
def ctrl (q : Phase) (a c t input : List Simbolo) (out : List Bool := []) : Cfg :=
  ⟨some (.inl q), z, banks a c t (TGLExt.SimTM2.tapes input [] [] [] out)⟩
```

**def** `GoalPNP.RawTotalSAT.embedded`

```lean
def embedded (a count tmp : List Simbolo) (v : aMaquinaTM2.Cfg) : Cfg :=
  ⟨some (v.l.elim (.inl .answer) Sum.inr), v.var, banks a count tmp v.stk⟩
```

**def** `GoalPNP.RawTotalSAT.Goes`

```lean
def Goes (a b : Cfg) : Prop := Nonempty (StateTransition.EvalsTo machine.step a (some b))
```

**theorem** `GoalPNP.RawTotalSAT.Goes.one` (proof elided · prova elidida)

```lean
theorem Goes.one {a b : Cfg} (h : machine.step a = some b) : Goes a b := …
```

**theorem** `GoalPNP.RawTotalSAT.Goes.trans` (proof elided · prova elidida)

```lean
theorem Goes.trans {a b c : Cfg} (u : Goes a b) (v : Goes b c) : Goes a c := …
```

**def** `GoalPNP.RawTotalSAT.cpPhase`

```lean
private def cpPhase (q : Phase) (b : Bool) (src other tmp input : List Simbolo) : Cfg :=
  if b then ctrl q src other tmp input else ctrl q other src tmp input
```

**def** `GoalPNP.RawTotalSAT.cpDone`

```lean
private def cpDone (b : Bool) (src other input : List Simbolo) : Cfg :=
  if b then embedded src other [] (initList aMaquinaTM2 input)
  else ctrl (.copy true) other src [] input
```

**theorem** `GoalPNP.RawTotalSAT.cpDrain` (proof elided · prova elidida)

```lean
private theorem cpDrain (b : Bool) (src other tmp input : List Simbolo) :
    Goes (cpPhase (.copy b) b src other tmp input)
      (cpPhase (.restore b) b [] other (src.reverse ++ tmp) (src.reverse ++ input)) := …
```

**theorem** `GoalPNP.RawTotalSAT.cpInitVerifier` (proof elided · prova elidida)

```lean
private theorem cpInitVerifier (input : List Simbolo) :
    initList aMaquinaTM2 input =
      (⟨some .preparar,z,TGLExt.SimTM2.tapes input [] [] [] []⟩ : aMaquinaTM2.Cfg) := …
```

**theorem** `GoalPNP.RawTotalSAT.cpRestore` (proof elided · prova elidida)

```lean
private theorem cpRestore (b : Bool) (tmp src other input : List Simbolo) :
    Goes (cpPhase (.restore b) b src other tmp input)
      (cpDone b (tmp.reverse ++ src) other input) := …
```

**theorem** `GoalPNP.RawTotalSAT.cpRound` (proof elided · prova elidida)

```lean
private theorem cpRound (b : Bool) (src other input : List Simbolo) :
    Goes (cpPhase (.copy b) b src other [] input) (cpDone b src other (src.reverse ++ input)) := …
```

**theorem** `GoalPNP.RawTotalSAT.cpStart` (proof elided · prova elidida)

```lean
private theorem cpStart (w a c : List Simbolo) :
    Goes (ctrl .start a c [] w)
      (ctrl (.copy false) (w.reverse ++ a) (List.replicate w.length .zero ++ c) [] []) := …
```

**theorem** `GoalPNP.RawTotalSAT.initial_copy` (proof elided · prova elidida)

```lean
theorem initial_copy (w : List Simbolo) :
    Goes (initList machine w) (ctrl (.copy false) w.reverse (W (List.replicate w.length false)) [] []) := …
```

**theorem** `GoalPNP.RawTotalSAT.prepare_again` (proof elided · prova elidida)

```lean
theorem prepare_again (w : List Simbolo) (bs : List Bool) :
    Goes (ctrl (.copy false) w.reverse (W bs) [] [])
      (embedded w.reverse (W bs) [] (initList aMaquinaTM2 (w ++ W bs.reverse))) := …
```

**theorem** `GoalPNP.RawTotalSAT.update_inner` (proof elided · prova elidida)

```lean
private theorem update_inner (a c t : List Simbolo) (s : ∀ k, List (stackAlphabet k))
    (k : PilhaK) (w : List (stackAlphabet k)) :
    Function.update (banks a c t s) (.inr k) w = banks a c t (Function.update s k w) := …
```

**theorem** `GoalPNP.RawTotalSAT.lift_aux` (proof elided · prova elidida)

```lean
private theorem lift_aux (a c t : List Simbolo) (q : aMaquinaTM2.Stmt) (v : Estado)
    (s : ∀ k, List (stackAlphabet k)) :
    TM2.stepAux (liftVerifier q) v (banks a c t s) = embedded a c t (TM2.stepAux q v s) := …
```

**theorem** `GoalPNP.RawTotalSAT.saved_verifier` (proof elided · prova elidida)

> An actual call returns its verdict without touching the caller's saved original and counter.

```lean
theorem saved_verifier (p : FormulaCrua) (bs : List Bool) (a c : List Simbolo) :
    Goes (embedded a c [] (initList aMaquinaTM2 (codificaEntrada (p,bs))))
      (ctrl .answer a c [] [] [verificaNaFita p bs]) := …
```

**theorem** `GoalPNP.RawTotalSAT.answer_true` (proof elided · prova elidida)

```lean
private theorem answer_true (a c : List Simbolo) :
    Goes (ctrl .answer a c [] [] [true]) (ctrl (.wipeA true) a c [] []) := …
```

**theorem** `GoalPNP.RawTotalSAT.answer_false` (proof elided · prova elidida)

```lean
private theorem answer_false (a c : List Simbolo) :
    Goes (ctrl .answer a c [] [] [false]) (ctrl .carry a c [] []) := …
```

**def** `GoalPNP.RawTotalSAT.zeros`

```lean
private def zeros (n : ℕ) : List Simbolo := List.replicate n .zero
```

**theorem** `GoalPNP.RawTotalSAT.carry0` (proof elided · prova elidida)

```lean
private theorem carry0 (a : List Simbolo) (bs : List Bool) (k : ℕ) :
    Goes (ctrl .carry a (W (false::bs)) (zeros k) [] )
      (ctrl .rebuild a (W (true::bs)) (zeros k) []) := …
```

**theorem** `GoalPNP.RawTotalSAT.carry1` (proof elided · prova elidida)

```lean
private theorem carry1 (a : List Simbolo) (bs : List Bool) (k : ℕ) :
    Goes (ctrl .carry a (W (true::bs)) (zeros k) [] )
      (ctrl .carry a (W bs) (zeros (k+1)) []) := …
```

**theorem** `GoalPNP.RawTotalSAT.full_carry` (proof elided · prova elidida)

```lean
private theorem full_carry (a : List Simbolo) (k : ℕ) :
    Goes (ctrl .carry a [] (zeros k) []) (ctrl (.wipeA false) a [] (zeros k) []) := …
```

**theorem** `GoalPNP.RawTotalSAT.rebuild` (proof elided · prova elidida)

```lean
private theorem rebuild (a c : List Simbolo) (k : ℕ) :
    Goes (ctrl .rebuild a c (zeros k) []) (ctrl (.copy false) a (zeros k ++ c) [] []) := …
```

**theorem** `GoalPNP.RawTotalSAT.wipeT` (proof elided · prova elidida)

```lean
private theorem wipeT (t : List Simbolo) (b : Bool) :
    Goes (ctrl (.wipeT b) [] [] t []) (haltList machine [b]) := …
```

**theorem** `GoalPNP.RawTotalSAT.wipeC` (proof elided · prova elidida)

```lean
private theorem wipeC (c t : List Simbolo) (b : Bool) :
    Goes (ctrl (.wipeC b) [] c t []) (haltList machine [b]) := …
```

**theorem** `GoalPNP.RawTotalSAT.finish` (proof elided · prova elidida)

```lean
private theorem finish (a c t : List Simbolo) (b : Bool) :
    Goes (ctrl (.wipeA b) a c t []) (haltList machine [b]) := …
```

**def** `GoalPNP.RawTotalSAT.startBlock`

```lean
private def startBlock (p : FormulaCrua) (k : ℕ) (s : List Bool) : Cfg :=
  ctrl (.copy false) (codificaSoFormula p).reverse (W (List.replicate k false ++ s)) [] []
```

**def** `GoalPNP.RawTotalSAT.exhausted`

```lean
private def exhausted (p : FormulaCrua) (k : ℕ) (s : List Bool) : Cfg :=
  ctrl .carry (codificaSoFormula p).reverse (W s) (zeros k) []
```

**theorem** `GoalPNP.RawTotalSAT.block` (proof elided · prova elidida)

> The low bits visit their entire block, stopping as soon as a witness is found.
>     On refusal the carry returns exactly to the unvisited higher bits.

```lean
private theorem block (p : FormulaCrua) (k : ℕ) (s : List Bool) :
    (Yes p k s → Goes (startBlock p k s) (haltList machine [true])) ∧
    (¬ Yes p k s → Goes (startBlock p k s) (exhausted p k s)) := …
```

**theorem** `GoalPNP.RawTotalSAT.total_outputs` (proof elided · prova elidida)

```lean
theorem total_outputs (p : FormulaCrua) :
    Nonempty (TM2Outputs machine (codificaSoFormula p) (some (codificaSaida (decideSAT p)))) := …
```

**def** `GoalPNP.RawTotalSAT.total`

> A deterministic TM2 with a clean Boolean output on every encoded raw formula.

```lean
noncomputable def total : TM2Computable codificaSoFormula codificaSaida decideSAT where
  tm := machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  outputsFun p := by
    change TM2Outputs machine ((codificaSoFormula p).map id)
      (some ((codificaSaida (decideSAT p)).map id))
    simpa only [List.map_id] using (Classical.choice (total_outputs p))
```

### `TGLExt.RepeatedSweepTM2` · v417 · 22 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/RepeatedSweepTM2.lean)

**structure** `GoalPNP.RepeatedSweepTM2.Driver`

> At each input symbol the controller retains at most one symbol for the next pass.

```lean
structure Driver (S A : Type) where
  start : S
  transition : S → Simbolo → S × Option Simbolo
  finish : S → A ⊕ S
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.pass`

> The final control state and the next word in its original orientation.

```lean
def pass (d : Driver S A) (s : S) : List Simbolo → S × List Simbolo
  | [] => (s, [])
  | x :: xs =>
    let (s', keep) := d.transition s x
    let (s'', rest) := pass d s' xs
    (s'', keep.toList ++ rest)
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.pass_length` (proof elided · prova elidida)

```lean
theorem pass_length (s : S) (w : List Simbolo) : (d.pass s w).2.length ≤ w.length := …
```

**inductive** `GoalPNP.RepeatedSweepTM2.Driver.Runs`

> An execution specifies exactly which words each successive pass consumes.

```lean
inductive Runs : S → List Simbolo → A → ℕ → Type where
  | stop {s w ans} (h : d.finish (d.pass s w).1 = .inl ans) : Runs s w ans 1
  | more {s w ans n nextState} (h : d.finish (d.pass s w).1 = .inr nextState)
      (tail : Runs nextState (d.pass s w).2 ans n) : Runs s w ans (n+1)
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.Runs.cost`

```lean
def Runs.cost {s w ans n} : d.Runs s w ans n → ℕ
  | .stop _ => w.length + (d.pass s w).2.length + 2
  | .more _ tail => w.length + (d.pass s w).2.length + 2 + tail.cost
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.Runs.bound` (proof elided · prova elidida)

```lean
theorem Runs.bound {s w ans n} (h : d.Runs s w ans n) :
    h.cost ≤ n*(2*w.length+2) := …
```

**inductive** `GoalPNP.RepeatedSweepTM2.Driver.Stack`

```lean
inductive Stack where
  | input | archive | output
  deriving DecidableEq, Fintype
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.Alpha`

```lean
def Alpha (A : Type) : Stack → Type
  | .input | .archive => Simbolo
  | .output => A
```

**inductive** `GoalPNP.RepeatedSweepTM2.Driver.Phase`

```lean
inductive Phase (S A : Type) where
  | scan (s : S)
  | restore (s : S)
  | wipe (out : A)
  deriving DecidableEq, Fintype
```

**abbrev** `GoalPNP.RepeatedSweepTM2.Driver.Stmt`

```lean
abbrev Stmt (S A : Type) := TM2.Stmt (Alpha A) (Phase S A) (Option Simbolo)
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.leave`

```lean
private def leave (s : S) : Phase S A :=
  match d.finish s with
  | .inl answer => .wipe answer
  | .inr next => .restore next
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.machine`

```lean
def machine : FinTM2 where …
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.tapes`

```lean
private def tapes (w a : List Simbolo) (o : List A) : (k : Stack) → List (Alpha A k)
  | .input => w
  | .archive => a
  | .output => o
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.cfg`

```lean
private def cfg (q : Option (Phase S A)) (v : Option Simbolo) (w a : List Simbolo) (o : List A) :
    d.machine.Cfg := ⟨q,v,tapes w a o⟩
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.tick`

```lean
private def tick (q : Option d.machine.Cfg) := q.bind d.machine.step
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.scanCell` (proof elided · prova elidida)

```lean
private theorem scanCell (s : S) (v : Option Simbolo) (x : Simbolo) (w a : List Simbolo) :
    d.machine.step (d.cfg (some (.scan s)) v (x :: w) a []) =
      some (d.cfg (some (.scan (d.transition s x).1)) (some x) w ((d.transition s x).2.toList ++ a) []) := …
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.scanEnd` (proof elided · prova elidida)

```lean
private theorem scanEnd (s : S) (v : Option Simbolo) (a : List Simbolo) :
    d.machine.step (d.cfg (some (.scan s)) v [] a []) =
      some (d.cfg (some (d.leave s)) none [] a []) := …
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.scanRun` (proof elided · prova elidida)

```lean
private theorem scanRun (s : S) (v : Option Simbolo) (w a : List Simbolo) :
    d.tick^[w.length+1] (some (d.cfg (some (.scan s)) v w a [])) =
      some (d.cfg (some (d.leave (d.pass s w).1)) none [] ((d.pass s w).2.reverse ++ a) []) := …
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.restoreRun` (proof elided · prova elidida)

```lean
private theorem restoreRun (s : S) (v : Option Simbolo) (w a : List Simbolo) :
    d.tick^[a.length+1] (some (d.cfg (some (.restore s)) v w a [])) =
      some (d.cfg (some (.scan s)) none (a.reverse ++ w) [] []) := …
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.wipeRun` (proof elided · prova elidida)

```lean
private theorem wipeRun (ans : A) (v : Option Simbolo) (a : List Simbolo) :
    d.tick^[a.length+1] (some (d.cfg (some (.wipe ans)) v [] a [])) =
      some (d.cfg none none [] [] [ans]) := …
```

**theorem** `GoalPNP.RepeatedSweepTM2.Driver.run_correct` (proof elided · prova elidida)

```lean
private theorem run_correct {s w ans n} (h : d.Runs s w ans n) :
    d.tick^[h.cost] (some (d.cfg (some (.scan s)) none w [] [])) =
      some (d.cfg none none [] [] [ans]) := …
```

**def** `GoalPNP.RepeatedSweepTM2.Driver.outputs`

> The bound includes every input pop, every restore/wipe pop and both end markers.

```lean
def outputs {w ans n} (h : d.Runs d.start w ans n) :
    TM2OutputsInTime d.machine w (some [ans]) (n*(2*w.length+2)) := by
  have init : initList d.machine w = d.cfg (some (.scan d.start)) none w [] [] := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  have halt : haltList d.machine [ans] = d.cfg none none [] [] [ans] := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  refine ⟨⟨h.cost,?_⟩,h.bound⟩
  change d.tick^[h.cost] (some (initList d.machine w)) = some (haltList d.machine [ans])
  rw [init,halt,d.run_correct h]
```

### `TGLExt.ResidualScaleDecision` · v417 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ResidualScaleDecision.lean)

**inductive** `GoalPNP.ResidualScaleDecision.Inspection`

```lean
inductive Inspection (n : ℕ) where
  | answer (b : Bool)
  | pivot (i : Fin n)
```

**def** `GoalPNP.ResidualScaleDecision.inspect`

> An empty clause anywhere refutes the entire residual before another split.
> Otherwise the first literal supplies an address already present on the tape.

```lean
def inspect : CNF n → Inspection n
  | [] => .answer true
  | [] :: _ => .answer false
  | (l :: _) :: rest =>
    if rest.any List.isEmpty then .answer false else .pivot l.var
```

**theorem** `GoalPNP.ResidualScaleDecision.empty_clause_refutes` (proof elided · prova elidida)

```lean
private theorem empty_clause_refutes (p : CNF n) (h : ([] : Clausula n) ∈ p) : ¬ SAT p := …
```

**theorem** `GoalPNP.ResidualScaleDecision.inspect_spec` (proof elided · prova elidida)

```lean
theorem inspect_spec (p : CNF n) :
    match inspect p with
    | .answer b => b = true ↔ SAT p
    | .pivot i => i ∈ varsDas p := …
```

**theorem** `GoalPNP.ResidualScaleDecision.occurs` (proof elided · prova elidida)

```lean
theorem occurs {p : CNF n} {i : Fin n} :
    i ∈ varsDas p → ∃ c ∈ p, ∃ l ∈ c, l.var = i := …
```

**theorem** `GoalPNP.ResidualScaleDecision.restricted_support` (proof elided · prova elidida)

```lean
theorem restricted_support (p : CNF n) (i : Fin n) (b : Bool) :
    varsDas (restrictVar i b p) ⊆ (varsDas p).erase i := …
```

**def** `GoalPNP.ResidualScaleDecision.run`

> The second component counts only terminal reads actually executed. A positive
> left branch returns immediately. Each local formula scan and restriction has its
> own cost and is outside this leaf count.

```lean
def run : ℕ → CNF n → Bool × ℕ
  | 0, p => (p.isEmpty, 1)
  | fuel+1, p =>
    match inspect p with
    | .answer b => (b, 1)
    | .pivot i =>
      let left := run fuel (restrictVar i false p)
      if left.1 then left else
        let right := run fuel (restrictVar i true p)
        (right.1, left.2 + right.2)
```

**theorem** `GoalPNP.ResidualScaleDecision.no_names` (proof elided · prova elidida)

```lean
private theorem no_names (p : CNF n) (h : (varsDas p).card = 0) :
    p.isEmpty = true ↔ SAT p := …
```

**theorem** `GoalPNP.ResidualScaleDecision.run_correct` (proof elided · prova elidida)

```lean
private theorem run_correct (fuel : ℕ) (p : CNF n) (enough : (varsDas p).card ≤ fuel) :
    (run fuel p).1 = true ↔ SAT p := …
```

**theorem** `GoalPNP.ResidualScaleDecision.leaf_bound` (proof elided · prova elidida)

```lean
theorem leaf_bound (fuel : ℕ) (p : CNF n) : (run fuel p).2 ≤ 2 ^ fuel := …
```

**def** `GoalPNP.ResidualScaleDecision.decideResidual`

```lean
def decideResidual (p : CNF n) : Bool × ℕ := run (varsDas p).card p
```

**theorem** `GoalPNP.ResidualScaleDecision.decide_spec` (proof elided · prova elidida)

```lean
theorem decide_spec (p : CNF n) :
    ((decideResidual p).1 = true ↔ SAT p) ∧ (decideResidual p).2 ≤ 2^(varsDas p).card := …
```

**theorem** `GoalPNP.ResidualScaleDecision.zero_names_one_read` (proof elided · prova elidida)

```lean
theorem zero_names_one_read (p : CNF n) (h : (varsDas p).card = 0) :
    decideResidual p = (p.isEmpty,1) := …
```

**theorem** `GoalPNP.ResidualScaleDecision.empty_clause_one_read` (proof elided · prova elidida)

```lean
theorem empty_clause_one_read (p : CNF n) (h : ([] : Clausula n) ∈ p) :
    decideResidual p = (false,1) := …
```

**theorem** `GoalPNP.ResidualScaleDecision.original_scale` (proof elided · prova elidida)

> The threshold refers to the original formula even if preprocessing changes
> arity and labels. Only equisatisfiability is required of that preprocessing.

```lean
theorem original_scale {m : ℕ} (original : CNF m) (residual : CNF n)
    (preserve : SAT residual ↔ SAT original) :
    (decideResidual residual).1 = true ↔
      ∃ x : Fin m → Bool, (3:ℝ)/2 < (pack (pairAt (guarded original) meioTom x)).1 ^ 2 := …
```

### `TGLExt.ReturnThreshold` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ReturnThreshold.lean)

**def** `ReturnThreshold.octaveTime`

> A carga da fórmula, acrescida de uma oitava.

```lean
noncomputable def octaveTime (n : ℕ) : ℝ := ((n : ℝ) + 1) * Real.log 2
```

**theorem** `ReturnThreshold.background_at_octave` (proof elided · prova elidida)

```lean
private theorem background_at_octave (n : ℕ) :
    (Fintype.card (Fin n → Bool) : ℝ) * Real.exp (-octaveTime n) = 1 / 2 := …
```

**def** `ReturnThreshold.solutionCount`

> Multiplicidade de atribuições de custo zero.

```lean
def solutionCount {n : ℕ} (φ : CNF n) : ℕ :=
  (Finset.univ.filter (fun x => custoCNF φ x = 0)).card
```

**theorem** `ReturnThreshold.octave_partition_band` (proof elided · prova elidida)

> A soma exata fica no intervalo fechado entre K e K+1/2.

```lean
theorem octave_partition_band {n : ℕ} (φ : CNF n) :
    (solutionCount φ : ℝ) ≤ particao (custoCNF φ) (octaveTime n) ∧
    particao (custoCNF φ) (octaveTime n) ≤ (solutionCount φ : ℝ) + 1 / 2 := …
```

**theorem** `ReturnThreshold.octave_partition_gap` (proof elided · prova elidida)

> A oitava extra separa as duas partições por meia unidade, inclusive para n=0.

```lean
theorem octave_partition_gap {n : ℕ} (φ : CNF n) :
    (¬ SAT φ → particao (custoCNF φ) (octaveTime n) ≤ 1 / 2) ∧
    (SAT φ → 1 ≤ particao (custoCNF φ) (octaveTime n)) := …
```

**theorem** `ReturnThreshold.octave_read_correct` (proof elided · prova elidida)

> O corte estrito é válido para qualquer aproximação dentro da margem aberta.

```lean
theorem octave_read_correct {n : ℕ} (φ : CNF n) (r : ℝ)
    (hr : |r - particao (custoCNF φ) (octaveTime n)| < 1 / 4) :
    SAT φ ↔ 3 / 4 < r := …
```

**theorem** `ReturnThreshold.normalized_octave_read_correct` (proof elided · prova elidida)

> A leitura média divide o limiar e a precisão pelo mesmo número de atribuições.

```lean
theorem normalized_octave_read_correct {n : ℕ} (φ : CNF n) (r : ℝ)
    (hr : |r - particao (custoCNF φ) (octaveTime n) / (2 : ℝ)^n| <
      (1 / 4) / (2 : ℝ)^n) :
    SAT φ ↔ (3 / 4) / (2 : ℝ)^n < r := …
```

**theorem** `ReturnThreshold.approximate_partition_recovers_count` (proof elided · prova elidida)

> Uma aproximação dessa soma recupera por arredondamento a contagem inteira.

```lean
theorem approximate_partition_recovers_count {n : ℕ} (φ : CNF n) (r : ℝ)
    (hr : |r - particao (custoCNF φ) (octaveTime n)| < 1 / 4) :
    ⌊r + 1 / 4⌋ = (solutionCount φ : ℤ) := …
```

**theorem** `ReturnThreshold.saturated_octave_read_correct` (proof elided · prova elidida)

> Saturar a soma em um conserva o bit e identifica todas as multiplicidades positivas.

```lean
theorem saturated_octave_read_correct {n : ℕ} (φ : CNF n) (r : ℝ)
    (hr : |r - min 1 (particao (custoCNF φ) (octaveTime n))| < 1 / 4) :
    SAT φ ↔ 3 / 4 < r := …
```

### `TGLExt.Scale415Attractor` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Scale415Attractor.lean)

**theorem** `GoalPNP.Scale415Attractor.pixel_is_brightness` (proof elided · prova elidida)

> Both formulas use the same per-assignment unit-amplitude convention and the same cost.

```lean
theorem pixel_is_brightness (φ : CNF n) (e : Fin m ≃ (Fin n → Bool)) (β t : ℝ) (i : Fin m) :
    diagFlow β (energy φ e) t (fun _ => 1) i = L.brilho (custoCNF φ (e i)) (t*β) := …
```

**theorem** `GoalPNP.Scale415Attractor.brightness_half` (proof elided · prova elidida)

```lean
theorem brightness_half (k : ℕ) : L.brilho k (1/2) = LeiDoDiminuto.meioTom ^ k := …
```

**theorem** `GoalPNP.Scale415Attractor.packed_brightness` (proof elided · prova elidida)

> For any Boolean context, decoding the stored scale and direction returns the
> two brightnesses of the reader at precisely half a nat.

```lean
theorem packed_brightness (φ : CNF (n+1)) (x : Fin n → Bool) :
    unpack (pack (pairAt φ LeiDoDiminuto.meioTom x)) =
      (L.brilho (custoCNF φ (Fin.cases false x)) (1/2),
       L.brilho (custoCNF φ (Fin.cases true x)) (1/2)) := …
```

**theorem** `GoalPNP.Scale415Attractor.average_and_peak` (proof elided · prova elidida)

> The canonical reader averages these same components. The statistic used for the
> constant-gap certificate takes their maximum; both operations are named explicitly.

```lean
theorem average_and_peak (φ : CNF n) (e : Fin m ≃ (Fin n → Bool)) (β t : ℝ) :
    (L.leitura (custoCNF φ) (t*β) =
      (((Fintype.card (Fin n → Bool) : ℝ)⁻¹ *
        ∑ x, L.brilho (custoCNF φ x) (t*β) : ℝ) : ℂ)) ∧
    peak φ e β t = Finset.univ.sup' ⟨e.symm (fun _ => false),Finset.mem_univ _⟩
      (fun i => L.brilho (custoCNF φ (e i)) (t*β)) := …
```

### `TGLExt.Scale415Reader` · v417 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Scale415Reader.lean)

**theorem** `GoalPNP.Scale415Reader.word_iff_scale` (proof elided · prova elidida)

> The finite reader and the pre-normalization scale give the same verdict
> on the raw formula. Only the right-hand side takes a Boolean context.

```lean
theorem word_iff_scale (p : FormulaCrua) :
    word (paraCNF p) = true ↔ ∃ x : Fin (nomesDaFita p) → Bool,
      (3 : ℝ) / 2 < (pack (pairAt (guarded (paraCNF p)) meioTom x)).1 ^ 2 := …
```

### `TGLExt.SelectionCost` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SelectionCost.lean)

> # O custo da seleção condicional — não coincidir consigo mesmo
>
> `selectionCost E x = ‖x − E x‖`: zero exatamente quando a inscrição já coincide
> com a sua leitura. `ContractionLaw` exige, como campo a demonstrar, a contração
> por `1−β` entre seleções sucessivas. O teorema por indução fornece a cota
> geométrica `C_k ≤ C_0·(1−β)^k` sem afirmar que toda implementação a satisfaz.
>
> O controlo `Pi_contracao_medida.json` encontra crescimento de nós vivos numa
> instância dos pombos; portanto a hipótese não é promovida aqui. Nenhum enunciado
> deste módulo afirma P=NP ou uma cota polinomial para SAT.

**def** `TGLExt.SelectionCost.selectionCost`

> O custo de não coincidir com a própria leitura pela projeção `E`.

```lean
noncomputable def selectionCost {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    (E : X →L[ℝ] X) (x : X) : ℝ := ‖x - E x‖
```

**theorem** `TGLExt.SelectionCost.selectionCost_nonneg` (proof elided · prova elidida)

> O custo não é negativo.

```lean
theorem selectionCost_nonneg {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    (E : X →L[ℝ] X) (x : X) : 0 ≤ selectionCost E x := …
```

**theorem** `TGLExt.SelectionCost.selectionCost_eq_zero_iff` (proof elided · prova elidida)

> O custo é zero exatamente quando a inscrição já está no Posto do leitor.

```lean
theorem selectionCost_eq_zero_iff {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    (E : X →L[ℝ] X) (x : X) :
    selectionCost E x = 0 ↔ x = E x := …
```

**structure** `TGLExt.SelectionCost.ContractionLaw`

> Uma sequência de seleções com contração geométrica explícita.

```lean
structure ContractionLaw (X : Type*) [NormedAddCommGroup X] [NormedSpace ℝ X] where
  E : ℕ → X →L[ℝ] X
  x : ℕ → X
  beta : ℝ
  beta_pos : 0 < beta
  beta_lt_one : beta < 1
  contracts : ∀ k : ℕ,
    selectionCost (E (k + 1)) (x (k + 1)) ≤
      (1 - beta) * selectionCost (E k) (x k)
```

**def** `TGLExt.SelectionCost.costAt`

> O custo na seleção `k`, lido por uma lei de contração.

```lean
noncomputable def costAt {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    (L : ContractionLaw X) (k : ℕ) : ℝ := selectionCost (L.E k) (L.x k)
```

**theorem** `TGLExt.SelectionCost.contraction_bound` (proof elided · prova elidida)

> ★ COTA GEOMÉTRICA: se a seleção contrai por `1−β`, então `C_k ≤ C_0·(1−β)^k`.

```lean
theorem contraction_bound {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    (L : ContractionLaw X) (k : ℕ) :
    costAt L k ≤ costAt L 0 * (1 - L.beta) ^ k := …
```

### `TGLExt.SharedDispatchTM2` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SharedDispatchTM2.lean)

**def** `GoalPNP.SharedDispatchTM2.extend`

```lean
private def extend {d : ℕ} (a : Fin d → Bool) : Fin (d+1) → Bool := Fin.snoc a false
```

**def** `GoalPNP.SharedDispatchTM2.witness`

> Full raw-index witness for one assignment to the occurring names.

```lean
def witness (p : FormulaCrua) (a : Fin (names p).card → Bool) : List Bool :=
  List.ofFn (fun i : Fin (nomesDaFita p) => extend a (slot (names p) i.val))
```

**theorem** `GoalPNP.SharedDispatchTM2.read_witness` (proof elided · prova elidida)

```lean
private theorem read_witness (p : FormulaCrua) (a : Fin (names p).card → Bool)
    {l : ℕ × Bool} {c : List (ℕ × Bool)} (hc : c ∈ p) (hl : l ∈ c) :
    (witness p a)[l.1]? = some (extend a (slot (names p) l.1)) := …
```

**theorem** `GoalPNP.SharedDispatchTM2.leaf_bit` (proof elided · prova elidida)

> The original unary formula is reused on the verifier input at every leaf.

```lean
theorem leaf_bit (p : FormulaCrua) (a : Fin (names p).card → Bool) :
    verificaNaFita p (witness p a) =
      (IALD.RotulosCompartilhados.run (emit (dense (names p) p)) (Fin.snoc a false)).1 := …
```

**theorem** `GoalPNP.SharedDispatchTM2.safe_suffix` (proof elided · prova elidida)

```lean
private theorem safe_suffix (c : List (ℕ × Bool)) (tail : Word) :
    (codificaClausula c ++ tail).head? ≠ some .tick := …
```

**theorem** `GoalPNP.SharedDispatchTM2.test_dispatch` (proof elided · prova elidida)

> One emitted test, from either clause-entry label. On success the physical jump goes to the
> next clause. On failure it stays at the next literal. Both scratch stacks return empty.

```lean
theorem test_dispatch (l : ℕ × Bool) (c : List (ℕ × Bool)) (tail : Word) (bits : List Bool)
    (s : Estado) (entry : Rotulo) (he : entry = .lerClausula ∨ entry = .proximoLiteralCheck) :
    let remainder := …
```

**theorem** `GoalPNP.SharedDispatchTM2.dispatch_budget` (proof elided · prova elidida)

> Uniform price of any test actually present. The bound uses the full raw frontier input
> with its separator, including when the test succeeds and jumps over the entire suffix.

```lean
theorem dispatch_budget (p : FormulaCrua) (before : List (ℕ × Bool)) (l : ℕ × Bool)
    (after : List (ℕ × Bool)) (hm : before ++ l :: after ∈ p) (hit : Bool) :
    4*l.1 + 10 + (if hit then (codificaClausula after).length else 0) ≤
      5*(codificaSoFormula p).length + 10 := …
```

**theorem** `GoalPNP.SharedDispatchTM2.test_in_leaf` (proof elided · prova elidida)

> A test in the compact shared program takes the same branch as the physical verifier on
> the original formula and supplied leaf witness, within a single uniform movement bound.

```lean
theorem test_in_leaf (p : FormulaCrua) (a : Fin (names p).card → Bool)
    (before : List (ℕ × Bool)) (l : ℕ × Bool) (after : List (ℕ × Bool))
    (hm : before ++ l :: after ∈ p) (tail : Word) (s : Estado) (entry : Rotulo)
    (he : entry = .lerClausula ∨ entry = .proximoLiteralCheck) :
    let lit : Literal ((names p).card+1) := …
```

**theorem** `GoalPNP.SharedDispatchTM2.leaf_machine` (proof elided · prova elidida)

> Complete physical run of the existing verifier, from its canonical initial configuration
> to clean single-bit halt, for one supplied witness. N is the length of the frontier input.

```lean
theorem leaf_machine (p : FormulaCrua) (a : Fin (names p).card → Bool) :
    Nonempty (Turing.TM2OutputsInTime aMaquinaTM2 (codificaEntrada (p, witness p a))
      (some [(IALD.RotulosCompartilhados.run (emit (dense (names p) p)) (Fin.snoc a false)).1])
      (40 * (codificaSoFormula p).length + 5)) := …
```

### `TGLExt.SharedResidualBudget` · v417 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SharedResidualBudget.lean)

**def** `GoalPNP.SharedResidualBudget.names`

```lean
def names (p : FormulaCrua) : Finset ℕ := (p.flatten.map Prod.fst).toFinset
```

**theorem** `GoalPNP.SharedResidualBudget.present` (proof elided · prova elidida)

```lean
private theorem present {p : FormulaCrua} {c : List (ℕ × Bool)} {l : ℕ × Bool}
    (hc : c ∈ p) (hl : l ∈ c) : l.1 ∈ names p := …
```

**def** `GoalPNP.SharedResidualBudget.slot`

> Only used labels are assigned branch bits. The default slot is unreachable on literals
> of the input and is fixed to false without branching, including on a variable-free input.

```lean
def slot (s : Finset ℕ) (i : ℕ) : Fin (s.card + 1) :=
  if h : i ∈ s then ((s.orderIsoOfFin rfl).symm ⟨i,h⟩).castSucc else Fin.last _
```

**def** `GoalPNP.SharedResidualBudget.dense`

```lean
def dense (s : Finset ℕ) (p : FormulaCrua) : CNF (s.card + 1) :=
  p.map fun c => c.map fun l => ⟨slot s l.1, l.2⟩
```

**theorem** `GoalPNP.SharedResidualBudget.compatible` (proof elided · prova elidida)

```lean
private theorem compatible (p : FormulaCrua) (a : Fin ((names p).card+1) → Bool) :
    passes (dense (names p) p) a = true ↔
      ∀ c ∈ p, ∃ l ∈ c, a (slot (names p) l.1) = l.2 := …
```

**theorem** `GoalPNP.SharedResidualBudget.sat_dense` (proof elided · prova elidida)

```lean
private theorem sat_dense (p : FormulaCrua) :
    SATcru p ↔ ∃ a : Fin (names p).card → Bool,
      passes (dense (names p) p) (Fin.snoc a false) = true := …
```

**theorem** `GoalPNP.SharedResidualBudget.triangular` (proof elided · prova elidida)

```lean
private theorem triangular (s : Finset ℕ) : s.card * (s.card + 1) ≤ 2 * ∑ i ∈ s, (i+1) := …
```

**theorem** `GoalPNP.SharedResidualBudget.occurrence_budget` (proof elided · prova elidida)

```lean
private theorem occurrence_budget (l : List ℕ) :
    ∑ i ∈ l.toFinset, (i+1) ≤ l.sum + l.length := …
```

**theorem** `GoalPNP.SharedResidualBudget.distinct_name_budget` (proof elided · prova elidida)

```lean
theorem distinct_name_budget (p : FormulaCrua) :
    (names p).card * ((names p).card + 1) ≤ 2 * (codificaFormula p).length := …
```

**def** `GoalPNP.SharedResidualBudget.visit`

> Short-circuit traversal with a charge for each internal branch and for every branch-program
> dispatch actually executed in a leaf. The underlying code is identical for every assignment.

```lean
def visit : (d : ℕ) → ((Fin d → Bool) → Bool × ℕ) → Bool × ℕ
  | 0, f => f Fin.elim0
  | d+1, f =>
    let left := visit d (fun a => f (Fin.cases false a))
    if left.1 then (true, left.2 + 1) else
      let right := visit d (fun a => f (Fin.cases true a))
      (right.1, left.2 + right.2 + 1)
```

**theorem** `GoalPNP.SharedResidualBudget.visit_answer` (proof elided · prova elidida)

```lean
private theorem visit_answer (d : ℕ) (f : (Fin d → Bool) → Bool × ℕ) :
    (visit d f).1 = search d (fun a => (f a).1) := …
```

**theorem** `GoalPNP.SharedResidualBudget.visit_cost` (proof elided · prova elidida)

```lean
private theorem visit_cost (d B : ℕ) (f : (Fin d → Bool) → Bool × ℕ) (bound : ∀ a, (f a).2 ≤ B) :
    (visit d f).2 + 1 ≤ (B+1)*2^d := …
```

**def** `GoalPNP.SharedResidualBudget.solver`

```lean
def solver (p : FormulaCrua) : Bool × ℕ :=
  let code := emit (dense (names p) p)
  visit (names p).card (fun a => run code (Fin.snoc a false))
```

**theorem** `GoalPNP.SharedResidualBudget.code_length` (proof elided · prova elidida)

```lean
private theorem code_length (s : Finset ℕ) (p : FormulaCrua) :
    (emit (dense s p)).length = p.flatten.length + p.length := …
```

**theorem** `GoalPNP.SharedResidualBudget.all_inputs` (proof elided · prova elidida)

> A bound for every raw formula, in terms of its actual unary tape. The charged units
> are branch visits and shared-program instruction dispatches, excluding physical tape travel.

```lean
theorem all_inputs (p : FormulaCrua) :
    ((solver p).1 = true ↔ SATcru p) ∧
      (solver p).2 + 1 ≤ ((codificaFormula p).length + 1) * 2 ^ (2*(codificaFormula p).length).sqrt := …
```

**theorem** `GoalPNP.SharedResidualBudget.frontier_length` (proof elided · prova elidida)

> The frontier tape appends one separator after the formula terminator.

```lean
theorem frontier_length (p : FormulaCrua) :
    (codificaSoFormula p).length = (codificaFormula p).length + 1 := …
```

**theorem** `GoalPNP.SharedResidualBudget.all_frontier_inputs` (proof elided · prova elidida)

> Exact transport to the length of the tape in `AFronteira`.

```lean
theorem all_frontier_inputs (p : FormulaCrua) :
    ((solver p).1 = true ↔ SATcru p) ∧
      (solver p).2 + 1 ≤ (codificaSoFormula p).length *
        2 ^ (2 * ((codificaSoFormula p).length - 1)).sqrt := …
```

### `TGLExt.SharedResidualRefusal` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SharedResidualRefusal.lean)

**theorem** `GoalPNP.SharedResidualRefusal.refusal_visits` (proof elided · prova elidida)

> A refusal from this evaluator has completed both recursive calls at every
> internal node, regardless of the program or its cost at individual leaves.

```lean
theorem refusal_visits (d : ℕ) (f : (Fin d → Bool) → Bool × ℕ)
    (no : (visit d f).1 = false) : 2 ^ d ≤ (visit d f).2 + 1 := …
```

**theorem** `GoalPNP.SharedResidualRefusal.all_unsatisfiable` (proof elided · prova elidida)

```lean
theorem all_unsatisfiable (p : FormulaCrua) (no : ¬ SATcru p) :
    2 ^ (names p).card ≤ (solver p).2 + 1 := …
```

**def** `GoalPNP.SharedResidualRefusal.rejected`

```lean
private def rejected : ℕ → FormulaCrua
  | 0 => [[]]
  | k+1 => [(k,true)] :: rejected k
```

**theorem** `GoalPNP.SharedResidualRefusal.no_model` (proof elided · prova elidida)

```lean
private theorem no_model (k : ℕ) : ¬ SATcru (rejected k) := …
```

**theorem** `GoalPNP.SharedResidualRefusal.labels` (proof elided · prova elidida)

```lean
private theorem labels (k : ℕ) : names (rejected k) = Finset.range k := …
```

**theorem** `GoalPNP.SharedResidualRefusal.short_tape` (proof elided · prova elidida)

```lean
private theorem short_tape (k : ℕ) : (codificaSoFormula (rejected k)).length ≤ k^2+2*k+3 := …
```

**theorem** `GoalPNP.SharedResidualRefusal.no_polynomial_dispatch_bound` (proof elided · prova elidida)

> Even on the unary encoding, no polynomial bounds the dispatch count
> of this specific shared-code evaluator. This assertion does not quantify over other machines.

```lean
theorem no_polynomial_dispatch_bound :
    ¬ ∃ q : Polynomial ℕ, ∀ p : FormulaCrua, (solver p).2 ≤ q.eval (codificaSoFormula p).length := …
```

### `TGLExt.SubsumingMerge` · v417 · 33 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SubsumingMerge.lean)

**instance** `(instance)`

```lean
local instance : DecidableEq (Literal n) := fun a b => by
  rcases a with ⟨i,s⟩; rcases b with ⟨j,t⟩
  exact decidable_of_iff (i=j ∧ s=t) (by simp)
```

**def** `GoalPNP.SubsumingMerge.scan`

> A short-circuiting scan, charging each predicate invocation plus its nested work.

```lean
def scan {α : Type} (stop : Bool) (test : α → Bool × Nat) : List α → Bool × Nat
  | [] => (!stop,0)
  | a::as =>
    let hit := test a
    if hit.1 = stop then (stop,hit.2+1) else
      let rest := scan stop test as
      (rest.1,hit.2+1+rest.2)
```

**theorem** `GoalPNP.SubsumingMerge.scan_view` (proof elided · prova elidida)

```lean
private theorem scan_view {α : Type} (stop : Bool) (t : α → Bool × Nat) (l : List α) :
    (scan stop t l).1 =
      if stop then l.any (fun a => (t a).1) else l.all (fun a => (t a).1) := …
```

**theorem** `GoalPNP.SubsumingMerge.scan_cons_cost` (proof elided · prova elidida)

```lean
private theorem scan_cons_cost {α : Type} (stop : Bool) (t : α → Bool × Nat) (a : α) (l : List α) :
    (scan stop t (a::l)).2 ≤ (t a).2+1+(scan stop t l).2 := …
```

**def** `GoalPNP.SubsumingMerge.member`

```lean
def member (l : Literal n) := scan true (fun k : Literal n => (decide (l=k),0))
```

**def** `GoalPNP.SubsumingMerge.subsumes`

```lean
def subsumes (c d : Clausula n) := scan false (fun l => member l d) c
```

**def** `GoalPNP.SubsumingMerge.covered`

```lean
def covered (p : CNF n) (c : Clausula n) := scan true (fun a => subsumes a c) p
```

**def** `GoalPNP.SubsumingMerge.impliesBySubsumption`

```lean
def impliesBySubsumption (p q : CNF n) := scan false (covered p) q
```

**def** `GoalPNP.SubsumingMerge.mass`

```lean
def mass : CNF n → Nat
  | [] => 0
  | c::p => c.length+1+mass p
```

**theorem** `GoalPNP.SubsumingMerge.member_cost` (proof elided · prova elidida)

```lean
private theorem member_cost (l : Literal n) (c : Clausula n) : (member l c).2 ≤ c.length := …
```

**theorem** `GoalPNP.SubsumingMerge.subsumes_cost` (proof elided · prova elidida)

```lean
private theorem subsumes_cost (c d : Clausula n) :
    (subsumes c d).2 ≤ c.length*(d.length+1) := …
```

**theorem** `GoalPNP.SubsumingMerge.covered_cost` (proof elided · prova elidida)

```lean
private theorem covered_cost (p : CNF n) (d : Clausula n) :
    (covered p d).2 ≤ mass p*(d.length+1) := …
```

**theorem** `GoalPNP.SubsumingMerge.comparison_cost` (proof elided · prova elidida)

> The bound charges all levels of the nested searches, including literal comparisons.

```lean
theorem comparison_cost (p q : CNF n) :
    (impliesBySubsumption p q).2 ≤ (mass p+1)*mass q := …
```

**theorem** `GoalPNP.SubsumingMerge.implication_test` (proof elided · prova elidida)

```lean
private theorem implication_test (p q : CNF n) :
    (impliesBySubsumption p q).1 = true ↔ ∀ c ∈ q, ∃ a ∈ p, ∀ l ∈ a, l ∈ c := …
```

**theorem** `GoalPNP.SubsumingMerge.implication_sound` (proof elided · prova elidida)

```lean
private theorem implication_sound (p q : CNF n) (x : Fin n → Bool)
    (h : (impliesBySubsumption p q).1 = true) (accepted : passes p x = true) :
    passes q x = true := …
```

**def** `GoalPNP.SubsumingMerge.shared`

```lean
def shared (p q : CNF n) := p.filter (fun c => decide (c ∈ q))
```

**def** `GoalPNP.SubsumingMerge.difference`

```lean
def difference (p q : CNF n) := p.filter (fun c => decide (c ∉ q))
```

**def** `GoalPNP.SubsumingMerge.factor`

> A shared clause is emitted once per left occurrence, outside the Cartesian product.

```lean
def factor (p q : CNF n) :=
  shared p q ++ merge (difference p q,difference q p)
```

**theorem** `GoalPNP.SubsumingMerge.factored_read` (proof elided · prova elidida)

```lean
private theorem factored_read (p q : CNF n) (x : Fin n → Bool) :
    passes (factor p q) x = (passes p x || passes q x) := …
```

**def** `GoalPNP.SubsumingMerge.assemble`

> The second component counts pairs actually expanded into resolvent clauses.

```lean
def assemble (p q : CNF n) : CNF n × Nat :=
  if (impliesBySubsumption p q).1 then (q,0)
  else if (impliesBySubsumption q p).1 then (p,0)
  else (factor p q,(difference p q).length*(difference q p).length)
```

**theorem** `GoalPNP.SubsumingMerge.assemble_read` (proof elided · prova elidida)

```lean
theorem assemble_read (p q : CNF n) (x : Fin n → Bool) :
    passes (assemble p q).1 x = (passes p x || passes q x) := …
```

**theorem** `GoalPNP.SubsumingMerge.generated_pairs` (proof elided · prova elidida)

```lean
theorem generated_pairs (p q : CNF n) :
    (assemble p q).2 ≤ (difference p q).length*(difference q p).length := …
```

**theorem** `GoalPNP.SubsumingMerge.factor_size` (proof elided · prova elidida)

```lean
theorem factor_size (p q : CNF n) :
    (factor p q).length = (shared p q).length +
      (difference p q).length*(difference q p).length := …
```

**theorem** `GoalPNP.SubsumingMerge.empty_branch_skips_pairs` (proof elided · prova elidida)

```lean
theorem empty_branch_skips_pairs (p q : CNF n) (h : [] ∈ p ∨ [] ∈ q) : (assemble p q).2 = 0 := …
```

**def** `GoalPNP.SubsumingMerge.project`

```lean
def project (f : CNF (n+1)) : CNF n :=
  let pair := summarize f
  (assemble pair.1 pair.2).1
```

**theorem** `GoalPNP.SubsumingMerge.project_read` (proof elided · prova elidida)

```lean
theorem project_read (f : CNF (n+1)) (x : Fin n → Bool) :
    passes (project f) x = passes (eliminateIALD f) x := …
```

**theorem** `GoalPNP.SubsumingMerge.extend_mem` (proof elided · prova elidida)

```lean
private theorem extend_mem (b : Bool) (d : Clausula n) (a : Clausula (n+1)) (s : Summary n) :
    d ∈ branch b (update s a) ↔ d ∈ branch b s ∨ restrictClause b a = some d := …
```

**theorem** `GoalPNP.SubsumingMerge.collect_mem` (proof elided · prova elidida)

```lean
private theorem collect_mem (b : Bool) (d : Clausula n) (f : CNF (n+1)) (s : Summary n) :
    d ∈ branch b (f.foldl update s) ↔
      d ∈ branch b s ∨ ∃ a ∈ f, restrictClause b a = some d := …
```

**theorem** `GoalPNP.SubsumingMerge.forced_pivot` (proof elided · prova elidida)

> A unit on the actual pivot forces one arm before any pair is built.

```lean
theorem forced_pivot (f : CNF (n+1)) (sign : Bool) (h : [⟨0,sign⟩] ∈ f) :
    (assemble (summarize f).1 (summarize f).2).2 = 0 := …
```

**def** `GoalPNP.SubsumingMerge.solve`

```lean
def solve : (n : Nat) → CNF n → Bool
  | 0,f => passes f Fin.elim0
  | n+1,f => solve n (project f)
```

**theorem** `GoalPNP.SubsumingMerge.solver_eq` (proof elided · prova elidida)

```lean
theorem solver_eq (n : Nat) (f : CNF n) : solve n f = solveIALD n f := …
```

**def** `GoalPNP.SubsumingMerge.decideRaw`

```lean
def decideRaw (f : FormulaCrua) : Bool := solve (nomesDaFita f) (paraCNF f)
```

**theorem** `GoalPNP.SubsumingMerge.raw_output` (proof elided · prova elidida)

```lean
theorem raw_output (f : FormulaCrua) : decideRaw f = decideSAT f := …
```

### `TGLExt.TM2WordBudget` · v417 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2WordBudget.lean)

**def** `GoalPNP.WordBudget.pushes`

> Each jump is one outer TM2 step. Branch alternatives contribute a maximum.

```lean
def pushes : M.Stmt → ℕ
  | .push _ _ q => pushes q + 1
  | .peek _ _ q | .pop _ _ q | .load _ q => pushes q
  | .branch _ q r => max (pushes q) (pushes r)
  | .goto _ | .halt => 0
```

**def** `GoalPNP.WordBudget.maxPushes`

```lean
def maxPushes : ℕ := Finset.univ.sup (fun l => pushes M (M.m l))
```

**theorem** `GoalPNP.WordBudget.pushed` (proof elided · prova elidida)

```lean
private theorem pushed (s : ∀ i, List (M.Γ i)) (i k : M.K) (x : M.Γ i) :
    ((Function.update s i (x :: s i)) k).length ≤ (s k).length + 1 := …
```

**theorem** `GoalPNP.WordBudget.popped` (proof elided · prova elidida)

```lean
private theorem popped (s : ∀ i, List (M.Γ i)) (i k : M.K) :
    ((Function.update s i (s i).tail) k).length ≤ (s k).length := …
```

**theorem** `GoalPNP.WordBudget.instr_growth` (proof elided · prova elidida)

```lean
theorem instr_growth (q : M.Stmt) (v : M.σ) (s : ∀ k, List (M.Γ k)) (k : M.K) :
    ((TM2.stepAux q v s).stk k).length ≤ (s k).length + pushes M q := …
```

**theorem** `GoalPNP.WordBudget.step_growth` (proof elided · prova elidida)

```lean
theorem step_growth (c d : M.Cfg) (h : M.step c = some d) (k : M.K) :
    (d.stk k).length ≤ (c.stk k).length + maxPushes M := …
```

**def** `GoalPNP.WordBudget.tick`

```lean
private def tick (c : Option M.Cfg) : Option M.Cfg := c.bind M.step
```

**theorem** `GoalPNP.WordBudget.stopped` (proof elided · prova elidida)

```lean
private theorem stopped (t : ℕ) : (tick M)^[t] none = none := …
```

**theorem** `GoalPNP.WordBudget.run_growth` (proof elided · prova elidida)

```lean
theorem run_growth (t : ℕ) (c d : M.Cfg) (h : (tick M)^[t] (some c) = some d) (k : M.K) :
    (d.stk k).length ≤ (c.stk k).length + t * maxPushes M := …
```

**theorem** `GoalPNP.WordBudget.output_length` (proof elided · prova elidida)

> Includes machines whose input and output use the same physical stack.

```lean
theorem output_length (input : List (M.Γ M.k₀)) (out : List (M.Γ M.k₁)) (t : ℕ)
    (h : TM2OutputsInTime M input (some out) t) :
    out.length ≤ input.length + t * maxPushes M := …
```

**theorem** `GoalPNP.WordBudget.eval_mono` (proof elided · prova elidida)

```lean
theorem eval_mono (p : Polynomial ℕ) : Monotone (fun n => p.eval n) := …
```

**def** `GoalPNP.WordBudget.wordBound`

> A fixed polynomial for the size of the intermediate word in any reduction proved on FinTM2.

```lean
noncomputable def wordBound {α β Γ Δ : Type} {ea : α → List Γ} {eb : β → List Δ} {f : α → β}
    (D : TM2ComputableInPolyTime ea eb f) : Polynomial ℕ :=
  Polynomial.X + D.time * Polynomial.C (maxPushes D.tm)
```

**theorem** `GoalPNP.WordBudget.wordBound_spec` (proof elided · prova elidida)

```lean
theorem wordBound_spec {α β Γ Δ : Type} {ea : α → List Γ} {eb : β → List Δ} {f : α → β}
    (D : TM2ComputableInPolyTime ea eb f) (a : α) :
    (eb (f a)).length ≤ (wordBound D).eval (ea a).length := …
```

### `TGLExt.TableLengthGrowth` · v417 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TableLengthGrowth.lean)

**theorem** `GoalPNP.TableLengthGrowth.exceeds` (proof elided · prova elidida)

> A table with `2^k` entries outgrows any polynomial in the encoded input length.

```lean
theorem exceeds (p : Polynomial ℕ) :
    ∃ k : ℕ, 0 < k ∧ p.eval ((k + 1) * (k + 2) + 6) < 2 ^ k := …
```

### `TGLExt.TetelestaiStop` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TetelestaiStop.lean)

> # TetelestaiStop — a parada não circular da leitura
>
> `stopTime` inclui a carga `n·ln 2`, o excesso Tetelestai `ln((1−β)/β)` e uma
> folga estritamente positiva `δ`. Para `0 < β ≤ 1/2`, o excesso é não negativo.
>
> * `stop_decides`: para TODA fórmula de n variáveis, SAT ↔ 1 ≤ Z(stopTime).
>   Não assume que exista solução.
> * `stop_controls_residual`: sob a hipótese explícita de existência de solução,
>   a parte do Nome é pelo menos `1−β` e o resíduo é no máximo `β`.
>
> Nenhum teorema deste módulo afirma que produzir `particao` em uma TM2 tenha custo
> polinomial, nem P=NP. O tempo da leitura e os passos da fita continuam separados.

**def** `TGLExt.TetelestaiStop.stopTime`

> Tempo de parada: carga + excesso Tetelestai + folga estrita.

```lean
noncomputable def stopTime (n : ℕ) (β δ : ℝ) : ℝ :=
  (n : ℝ) * Real.log 2 + Real.log ((1 - β) / β) + δ
```

**theorem** `TGLExt.TetelestaiStop.log_tetelestai_excess_nonneg` (proof elided · prova elidida)

> Para `β ≤ 1/2`, a razão `(1−β)/β` é pelo menos um e seu log é não negativo.

```lean
theorem log_tetelestai_excess_nonneg {β : ℝ} (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) :
    0 ≤ Real.log ((1 - β) / β) := …
```

**theorem** `TGLExt.TetelestaiStop.stopTime_gt_charge` (proof elided · prova elidida)

> A parada ultrapassa estritamente a carga de n bits.

```lean
theorem stopTime_gt_charge (n : ℕ) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) :
    (n : ℝ) * Real.log 2 < stopTime n β δ := …
```

**theorem** `TGLExt.TetelestaiStop.stopTime_nonneg` (proof elided · prova elidida)

> O tempo de parada é não negativo.

```lean
theorem stopTime_nonneg (n : ℕ) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) :
    0 ≤ stopTime n β δ := …
```

**theorem** `TGLExt.TetelestaiStop.stop_decides` (proof elided · prova elidida)

> ★ PARADA NÃO CIRCULAR: para TODA fórmula, o valor lido no tempo de parada decide SAT.

```lean
theorem stop_decides (n : ℕ) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) (φ : CNF n) :
    SAT φ ↔ 1 ≤ particao (custoCNF φ) (stopTime n β δ) := …
```

**theorem** `TGLExt.TetelestaiStop.stop_controls_residual` (proof elided · prova elidida)

> ★ CONTROLE DO TETELESTAI: no domínio COM solução, o Nome lê pelo menos `1−β`
>     e a cauda restante é no máximo a fração `β` da leitura.

```lean
theorem stop_controls_residual (n : ℕ) (c : (Fin n → Bool) → ℕ)
    (hsol : ∃ x, c x = 0) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ)
    (L : LeitorDoFundo (Fin n → Bool)) :
    (1 - β) * particao c (stopTime n β δ)
        ≤ ((Finset.univ.filter (fun y => c y = 0)).card : ℝ)
      ∧ particao c (stopTime n β δ) - ((Finset.univ.filter (fun y => c y = 0)).card : ℝ)
        ≤ β * particao c (stopTime n β δ) := …
```

