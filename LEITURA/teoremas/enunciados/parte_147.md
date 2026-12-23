<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 147 of 179 · parte 147 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_146.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_148.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ThreeClauseProfile` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ThreeClauseProfile.lean)

**def** `ClauseContinuation.probeWords`

> The literal alphabet is obtained by reading the two prefixes. Repeated
> symbols only enlarge this upper bound, so deduplication is optional.

```lean
def probeWords (literals : List (Nat × Bool)) : Nat → List Clause
  | 0 => [[]]
  | k + 1 => literals.flatMap fun l => (probeWords literals k).map (l :: ·)
```

**theorem** `ClauseContinuation.length_prepend_all` (proof elided · prova elidida)

```lean
private theorem length_prepend_all (xs : List (Nat × Bool)) (ws : List Clause) :
    (xs.flatMap fun l => ws.map (l :: ·)).length = xs.length * ws.length := …
```

**theorem** `ClauseContinuation.probeWords_length` (proof elided · prova elidida)

```lean
theorem probeWords_length (xs : List (Nat × Bool)) (k : Nat) :
    (probeWords xs k).length = xs.length ^ k := …
```

**theorem** `ClauseContinuation.in_probeWords` (proof elided · prova elidida)

```lean
private theorem in_probeWords (xs : List (Nat × Bool)) (c : Clause)
    (hc : ∀ l ∈ c, l ∈ xs) : c ∈ probeWords xs c.length := …
```

**def** `ClauseContinuation.profileQueries`

```lean
def profileQueries (xs : List (Nat × Bool)) : List Clause :=
  probeWords xs 0 ++ probeWords xs 1 ++ probeWords xs 2 ++ probeWords xs 3
```

**theorem** `ClauseContinuation.profile_size` (proof elided · prova elidida)

```lean
theorem profile_size (xs : List (Nat × Bool)) :
    (profileQueries xs).length = 1 + xs.length + xs.length^2 + xs.length^3 := …
```

**theorem** `ClauseContinuation.in_profile` (proof elided · prova elidida)

```lean
private theorem in_profile (xs : List (Nat × Bool)) (c : Clause)
    (h : ∀ l ∈ c, l ∈ xs) (w : c.length ≤ 3) : c ∈ profileQueries xs := …
```

**theorem** `ClauseContinuation.profile_exact` (proof elided · prova elidida)

> Equality of the answers to a polynomial number of explicitly listed
> queries is necessary and sufficient for universal continuation equivalence.
> Producing the answers has its own cost.

```lean
theorem profile_exact (p q : FormulaCrua)
    (wp : ∀ c ∈ p, c.length ≤ 3) (wq : ∀ c ∈ q, c.length ≤ 3) :
    (∀ s, SATcru (p ++ s) ↔ SATcru (q ++ s)) ↔
    (∀ c ∈ profileQueries (p ++ q).flatten, SATcru (p ++ veto c) ↔ SATcru (q ++ veto c)) := …
```

### `TGLExt.TotalWordVerifier` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TotalWordVerifier.lean)

**theorem** `GoalPNP.TotalWordVerifier.public_word_language` (proof elided · prova elidida)

> On raw words the verifier may be undefined outside the original encoding.
> The bounded machine admits those words as inputs as well.

```lean
theorem public_word_language {Γ : Type} (D : TM2ComputableAux Γ Bool)
    [DecidableEq D.tm.σ] (p q : Polynomial ℕ) (sep : Γ) (bit : Bool → Γ)
    (total : TM2ComputableInPolyTime id (fun b : Bool => [b])
      (fun w : List Γ => runBit D w (q.eval w.length))) :
    CLRS.Chapter34.PolyTimeVerifiable {u | boundedLanguage D p q sep bit u} := …
```

**def** `GoalPNP.TotalWordVerifier.machine`

> The complete clocked machine starts from the raw word alone. The finite
> alphabet includes the separator, which supplies a default register value.

```lean
noncomputable def machine {Γ : Type} (D : TM2ComputableAux Γ Bool)
    [DecidableEq D.tm.σ] (sep : Γ) (q : Polynomial ℕ) :
    TM2ComputableInPolyTime id (fun b : Bool => [b])
      (fun w : List Γ => runBit D w (q.eval w.length)) := by
  letI := D.tm.Γk₀Fin
  letI : Fintype Γ := Fintype.ofEquiv _ D.inputAlphabet
  let joined := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (PolynomialFuelInput.writer Γ q) (ClockInputLoader.reader D sep))
  refine { joined with outputsFun := ?_ }
  intro w
  have out := joined.outputsFun w
  have e := ClockInputLoader.read_prefix D (q.eval w.length) w
  simpa only [Function.comp_apply, PolynomialFuelInput.pack, e] using out
```

**theorem** `GoalPNP.TotalWordVerifier.all_encodings` (proof elided · prova elidida)

> Every locally encoded NP problem is represented by an ordinary language
> of words in public verifier NP, including nonsurjective and colliding encodings.

```lean
theorem all_encodings {α Γ : Type} (ea : α → List Γ) (sep : Γ) (bit : Bool → Γ)
    (A : α → Prop) (hn : EmNP ea sep bit A) :
    ∃ L : CLRS.Chapter34.Language Γ, CLRS.Chapter34.PolyTimeVerifiable L ∧
      ∀ a, A a ↔ ea a ∈ L := …
```

**theorem** `GoalPNP.TotalWordVerifier.cookLevin_of_public_hardness` (proof elided · prova elidida)

> Transport the public SAT-hardness statement itself across both concrete
> tape conventions, without a local tableau premise or any encoding hypothesis.

```lean
theorem cookLevin_of_public_hardness (hard : CLRS.Chapter34.NPHard CLRS.Chapter34.SAT) :
    CookLevin := …
```

### `TGLExt.UnaryCNFWriterTM2` · v417 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/UnaryCNFWriterTM2.lean)

**def** `GoalPNP.UnaryCNFWriter.Alphabet`

```lean
private def Alphabet (γ : Type) : Option Bool → Type
  | none => γ
  | some _ => Simbolo
```

**abbrev** `GoalPNP.UnaryCNFWriter.State`

```lean
private abbrev State (γ : Type) := Option γ × Option Simbolo
```

**abbrev** `GoalPNP.UnaryCNFWriter.Stmt`

```lean
private abbrev Stmt (γ : Type) := TM2.Stmt (Alphabet γ) Bool (State γ)
```

**def** `GoalPNP.UnaryCNFWriter.next`

```lean
private def next (phase : Bool) : Stmt γ := load (fun _ => (none, none)) (goto fun _ => phase)
```

**def** `GoalPNP.UnaryCNFWriter.machine`

> Three stacks: consume the source word, collect retained symbols, restore in output order.

```lean
def machine : FinTM2 where
  K := Option Bool
  k₀ := none
  k₁ := some true
  Γ := Alphabet γ
  Γk₀Fin := inferInstanceAs (Fintype γ)
  Λ := Bool
  main := false
  σ := State γ
  initialState := (none, none)
  m
    | false => pop none (fun _ x => (x, x.bind convert))
        (branch (fun s => s.1.isSome)
          (branch (fun s => s.2.isSome)
            (push (some false) (fun s => s.2.getD .fimF) (next false)) (next false))
          (push (some true) (fun _ => Simbolo.fimF)
            (push (some true) (fun _ => Simbolo.fimC) (next true))))
    | true => pop (some false) (fun _ x => (none, x))
        (branch (fun s => s.2.isSome)
          (push (some true) (fun s => s.2.getD .fimF) (next true))
          (push (some true) (fun _ => Simbolo.litT) (load (fun _ => (none, none)) halt)))
```

**abbrev** `GoalPNP.UnaryCNFWriter.Config`

```lean
private abbrev Config (γ : Type) := TM2.Cfg (Alphabet γ) Bool (State γ)
```

**def** `GoalPNP.UnaryCNFWriter.cfg`

```lean
private def cfg (l : Option Bool) (input : List γ) (scratch out : List Simbolo) : Config γ :=
  ⟨l, (none, none), fun | none => input | some false => scratch | some true => out⟩
```

**theorem** `GoalPNP.UnaryCNFWriter.consume` (proof elided · prova elidida)

```lean
private theorem consume (x : γ) (w : List γ) (a : List Simbolo) :
    (machine convert).step (cfg (some false) (x :: w) a []) =
      some (cfg (some false) w ((convert x).toList ++ a) []) := …
```

**theorem** `GoalPNP.UnaryCNFWriter.switch` (proof elided · prova elidida)

```lean
private theorem switch (a : List Simbolo) :
    (machine convert).step (cfg (some false) [] a []) =
      some (cfg (some true) [] a [.fimC, .fimF]) := …
```

**theorem** `GoalPNP.UnaryCNFWriter.restore` (proof elided · prova elidida)

```lean
private theorem restore (x : Simbolo) (a out : List Simbolo) :
    (machine convert).step (cfg (some true) [] (x :: a) out) =
      some (cfg (some true) [] a (x :: out)) := …
```

**theorem** `GoalPNP.UnaryCNFWriter.finish` (proof elided · prova elidida)

```lean
private theorem finish (out : List Simbolo) :
    (machine convert).step (cfg (some true) [] [] out) =
      some (cfg none [] [] (.litT :: out)) := …
```

**def** `GoalPNP.UnaryCNFWriter.tick`

```lean
private def tick (c : Option (Config γ)) : Option (Config γ) := c.bind (machine convert).step
```

**theorem** `GoalPNP.UnaryCNFWriter.tick_some` (proof elided · prova elidida)

```lean
private theorem tick_some (c : Config γ) : tick convert (some c) = (machine convert).step c := …
```

**theorem** `GoalPNP.UnaryCNFWriter.consume_run` (proof elided · prova elidida)

```lean
private theorem consume_run (w : List γ) (a : List Simbolo) :
    (tick convert)^[w.length+1] (some (cfg (some false) w a [])) =
      some (cfg (some true) [] ((w.filterMap convert).reverse ++ a) [.fimC, .fimF]) := …
```

**theorem** `GoalPNP.UnaryCNFWriter.restore_run` (proof elided · prova elidida)

```lean
private theorem restore_run (a out : List Simbolo) :
    (tick convert)^[a.length+1] (some (cfg (some true) [] a out)) =
      some (cfg none [] [] (.litT :: (a.reverse ++ out))) := …
```

**def** `GoalPNP.UnaryCNFWriter.translate`

```lean
def translate (w : List γ) : List Simbolo :=
  .litT :: (w.filterMap convert ++ [.fimC, .fimF])
```

**def** `GoalPNP.UnaryCNFWriter.outputs`

> Counts one step for each input cell, one for each retained cell, and two boundary steps.

```lean
def outputs (w : List γ) :
    TM2OutputsInTime (machine convert) w (some (translate convert w)) (2*w.length+2) := …
```

**def** `GoalPNP.UnaryCNFWriter.writer`

```lean
noncomputable def writer : TM2ComputableInPolyTime id id (translate convert) where
  tm := machine convert
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2*Polynomial.X+2
  outputsFun w := by
    change TM2OutputsInTime (machine convert) (w.map id) (some ((translate convert w).map id)) _
    simpa using outputs convert w
```

### `TGLExt.UnaryColumnBudget` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/UnaryColumnBudget.lean)

**def** `GoalPNP.UnaryColumnBudget.clauseMass`

> Number of literal markers and unary index ticks still present.

```lean
def clauseMass : Clause → ℕ
  | [] => 0
  | (i,_) :: ls => i+1 + clauseMass ls
```

**def** `GoalPNP.UnaryColumnBudget.mass`

```lean
def mass : FormulaCrua → ℕ
  | [] => 0
  | c::cs => clauseMass c + mass cs
```

**theorem** `GoalPNP.UnaryColumnBudget.peel_clause` (proof elided · prova elidida)

```lean
private theorem peel_clause (c : Clause) :
    clauseMass (peelClause c) + c.length = clauseMass c := …
```

**theorem** `GoalPNP.UnaryColumnBudget.peel_mass` (proof elided · prova elidida)

```lean
theorem peel_mass (p : FormulaCrua) : mass (peel p) + p.flatten.length = mass p := …
```

**theorem** `GoalPNP.UnaryColumnBudget.peel_smaller` (proof elided · prova elidida)

```lean
theorem peel_smaller (p : FormulaCrua) (live : p.flatten.isEmpty = false) :
    mass (peel p) < mass p := …
```

**theorem** `GoalPNP.UnaryColumnBudget.clause_letters` (proof elided · prova elidida)

```lean
private theorem clause_letters (c : Clause) :
    (c.flatMap codificaLiteral).length = clauseMass c := …
```

**theorem** `GoalPNP.UnaryColumnBudget.tape_length` (proof elided · prova elidida)

```lean
theorem tape_length (p : FormulaCrua) :
    (codificaSoFormula p).length = mass p + p.length + 2 := …
```

### `TGLExt.UnaryColumnPass` · v417 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/UnaryColumnPass.lean)

**structure** `GoalPNP.UnaryColumnPass.State`

```lean
@[ext] structure State (m : ℕ) where
  cursor : Fin (m+1)
  marked : Fin m → Bool → Bool
  pending : Option Bool
  live : Bool
  deriving DecidableEq, Fintype
```

**def** `GoalPNP.UnaryColumnPass.State.hits`

```lean
def State.hits {m : ℕ} (s : State m) (b : Bool) : Finset (Fin m) :=
  Finset.univ.filter fun i => s.marked i b
```

**def** `GoalPNP.UnaryColumnPass.start`

```lean
def start (m : ℕ) : State m := ⟨0,fun _ _ => false,none,false⟩
```

**def** `GoalPNP.UnaryColumnPass.effective`

```lean
private def effective {m : ℕ} (s : State m) (i : Fin m) (b : Bool) : Bool :=
  s.marked i b || ((i.val == s.cursor.val) && (s.pending == some b))
```

**def** `GoalPNP.UnaryColumnPass.bump`

```lean
private def bump {m : ℕ} (i : Fin (m+1)) : Fin (m+1) := ⟨min m (i.val+1),by omega⟩
```

**def** `GoalPNP.UnaryColumnPass.signState`

```lean
private def signState {m : ℕ} (s : State m) (b : Bool) : State m :=
  ⟨s.cursor,effective s,some b,true⟩
```

**def** `GoalPNP.UnaryColumnPass.signSymbol`

```lean
private def signSymbol (b : Bool) : Simbolo := if b then .litT else .litF
```

**def** `GoalPNP.UnaryColumnPass.step`

> A sign is pending until its first tick. An index-zero occurrence disappears from
> the next word and marks its clause; a positive index keeps its sign and loses one tick.

```lean
def step {m : ℕ} (s : State m) : Simbolo → State m × Option Simbolo
  | .litF => (signState s false,none)
  | .litT => (signState s true,none)
  | .tick => match s.pending with
      | none => (s,some .tick)
      | some sign => ({s with pending := none},some (signSymbol sign))
  | .fimC => (⟨bump s.cursor,effective s,none,s.live⟩,some .fimC)
  | a => (s,some a)
```

**def** `GoalPNP.UnaryColumnPass.run`

```lean
def run {m : ℕ} (s : State m) : List Simbolo → State m × List Simbolo
  | [] => (s, [])
  | a :: w =>
    let t := step s a
    let tail := run t.1 w
    (tail.1,t.2.toList ++ tail.2)
```

**theorem** `GoalPNP.UnaryColumnPass.run_append` (proof elided · prova elidida)

```lean
private theorem run_append {m : ℕ} (s : State m) (u v : List Simbolo) :
    run s (u++v) = ((run (run s u).1 v).1,(run s u).2 ++ (run (run s u).1 v).2) := …
```

**theorem** `GoalPNP.UnaryColumnPass.ticks` (proof elided · prova elidida)

```lean
private theorem ticks {m : ℕ} (s : State m) (h : s.pending = none) (n : ℕ) :
    run s (List.replicate n Simbolo.tick) = (s,List.replicate n .tick) := …
```

**theorem** `GoalPNP.UnaryColumnPass.literal` (proof elided · prova elidida)

```lean
private theorem literal {m : ℕ} (s : State m) (i : ℕ) (b : Bool) :
    let t := …
```

**theorem** `GoalPNP.UnaryColumnPass.literals` (proof elided · prova elidida)

```lean
private theorem literals {m : ℕ} (s : State m) (c : Clause) :
    let t := …
```

**def** `GoalPNP.UnaryColumnPass.afterClause`

```lean
private def afterClause {m : ℕ} (s : State m) (c : Clause) : State m :=
  ⟨bump s.cursor, fun j b => effective s j b || ((j.val == s.cursor.val) && c.contains (0,b)),
   none, s.live || !c.isEmpty⟩
```

**theorem** `GoalPNP.UnaryColumnPass.clause` (proof elided · prova elidida)

```lean
private theorem clause {m : ℕ} (s : State m) (c : Clause) :
    run s (codificaClausula c) = (afterClause s c,codificaClausula (peelClause c)) := …
```

**def** `GoalPNP.UnaryColumnPass.summary`

```lean
private def summary (m : ℕ) (p : FormulaCrua) : State m :=
  ⟨⟨min m p.length,by omega⟩,fun j b => (p[j.val]?.getD []).contains (0,b),none,!p.flatten.isEmpty⟩
```

**theorem** `GoalPNP.UnaryColumnPass.summary_snoc` (proof elided · prova elidida)

```lean
private theorem summary_snoc (m : ℕ) (p : FormulaCrua) (c : Clause) (h : p.length < m) :
    afterClause (summary m p) c = summary m (p++[c]) := …
```

**theorem** `GoalPNP.UnaryColumnPass.rows` (proof elided · prova elidida)

```lean
private theorem rows (m : ℕ) (p : FormulaCrua) (room : p.length ≤ m) :
    run (start m) (p.flatMap codificaClausula) = (summary m p,(peel p).flatMap codificaClausula) := …
```

**theorem** `GoalPNP.UnaryColumnPass.run_spec` (proof elided · prova elidida)

```lean
theorem run_spec (m : ℕ) (p : FormulaCrua) (room : p.length ≤ m) :
    let t := …
```

### `TGLExt.UnaryColumns` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/UnaryColumns.lean)

**abbrev** `GoalPNP.UnaryColumns.Clause`

```lean
abbrev Clause := List (ℕ × Bool)
```

**def** `GoalPNP.UnaryColumns.peelLit`

```lean
def peelLit : ℕ × Bool → Option (ℕ × Bool)
  | (0, _) => none
  | (i+1, b) => some (i,b)
```

**def** `GoalPNP.UnaryColumns.peelClause`

```lean
def peelClause (c : Clause) : Clause := c.filterMap peelLit
```

**def** `GoalPNP.UnaryColumns.peel`

```lean
def peel (p : FormulaCrua) : FormulaCrua := p.map peelClause
```

**def** `GoalPNP.UnaryColumns.hits`

```lean
def hits (m : ℕ) (p : FormulaCrua) (b : Bool) : Finset (Fin m) :=
  Finset.univ.filter fun i => ((p[i.val]?).getD []).contains (0,b)
```

**theorem** `GoalPNP.UnaryColumns.mem_hits` (proof elided · prova elidida)

```lean
@[simp] theorem mem_hits {m : ℕ} (p : FormulaCrua) (b : Bool) (i : Fin m) :
    i ∈ hits m p b ↔ (0,b) ∈ (p[i.val]?).getD [] := …
```

### `TGLExt.UnitDominance` · v417 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/UnitDominance.lean)

**def** `GoalPNP.UnitDominance.forced`

> A nonempty clause containing only copies of the indicated literal.

```lean
def forced (v : Fin n) (b : Bool) (c : Clausula n) : Bool :=
  hit v b c && !hit v (!b) c && (cut v c).isEmpty
```

**def** `GoalPNP.UnitDominance.risk`

> A clause that can become newly satisfied by choosing the other polarity.

```lean
def risk (v : Fin n) (b : Bool) (c : Clausula n) : Bool :=
  hit v (!b) c && !hit v b c
```

**def** `GoalPNP.UnitDominance.dominates`

```lean
def dominates (v : Fin n) (b : Bool) (p : CNF n) : Bool :=
  decide (p.countP (risk v b) ≤ p.countP (forced v b))
```

**theorem** `GoalPNP.UnitDominance.read_cut` (proof elided · prova elidida)

```lean
private theorem read_cut (v : Fin n) (b : Bool) (c : Clausula n) (x : Assignment n) :
    satisfeita c (Function.update x v b) = (hit v b c || satisfeita (cut v c) x) := …
```

**theorem** `GoalPNP.UnitDominance.one_vote` (proof elided · prova elidida)

```lean
private theorem one_vote (v : Fin n) (b : Bool) (c : Clausula n) (x : Assignment n) :
    (if satisfeita c (Function.update x v b) then 0 else 1) + (forced v b c).toNat ≤
      (if satisfeita c (Function.update x v (!b)) then 0 else 1) + (risk v b c).toNat := …
```

**theorem** `GoalPNP.UnitDominance.vote_bound` (proof elided · prova elidida)

> One unit voucher pays for at most one clause gained by flipping the pivot.

```lean
theorem vote_bound (v : Fin n) (b : Bool) (p : CNF n) (x : Assignment n) :
    custoCNF p (Function.update x v b) + p.countP (forced v b) ≤
      custoCNF p (Function.update x v (!b)) + p.countP (risk v b) := …
```

**theorem** `GoalPNP.UnitDominance.condition_cost` (proof elided · prova elidida)

```lean
theorem condition_cost (v : Fin n) (b : Bool) (p : CNF n) (x : Assignment n) :
    custoCNF (restrictVar v b p) x = custoCNF p (Function.update x v b) := …
```

**theorem** `GoalPNP.UnitDominance.dominant_exact` (proof elided · prova elidida)

> Exact minimum for each fixed assignment to the remaining variables.

```lean
theorem dominant_exact (v : Fin n) (b : Bool) (p : CNF n) (x : Assignment n)
    (enough : dominates v b p = true) :
    custoCNF (restrictVar v b p) x =
      min (custoCNF p (Function.update x v false)) (custoCNF p (Function.update x v true)) := …
```

**def** `GoalPNP.UnitDominance.choose`

```lean
def choose (v : Fin n) (p : CNF n) : Option Bool :=
  if dominates v false p then some false else if dominates v true p then some true else none
```

**theorem** `GoalPNP.UnitDominance.choice_ok` (proof elided · prova elidida)

```lean
private theorem choice_ok (v : Fin n) (p : CNF n) (b : Bool) (choice : choose v p = some b) :
    dominates v b p = true := …
```

**def** `GoalPNP.UnitDominance.clauses?`

> Convert only the incident factors. Arbitrary outside tables are retained.

```lean
def clauses? : List (Factor n) → Option (CNF n)
  | [] => some []
  | .clause c :: fs => (clauses? fs).map (c :: ·)
  | .table _ _ :: _ => none
```

**theorem** `GoalPNP.UnitDominance.clauses_roundtrip` (proof elided · prova elidida)

```lean
theorem clauses_roundtrip (p : CNF n) : clauses? (p.map Factor.clause) = some p := …
```

**theorem** `GoalPNP.UnitDominance.clauses_ok` (proof elided · prova elidida)

```lean
private theorem clauses_ok (fs : List (Factor n)) (p : CNF n) (ok : clauses? fs = some p) :
    p.map Factor.clause = fs := …
```

**def** `GoalPNP.UnitDominance.step?`

```lean
def step? (v : Fin n) (bag : List (Factor n)) : Option (List (Factor n)) := do
  let p ← clauses? bag
  let b ← choose v p
  return (restrictVar v b p).map Factor.clause
```

**def** `GoalPNP.UnitDominance.pivot`

```lean
def pivot (v : Fin n) (fs : List (Factor n)) :=
  match step? v (active v fs) with
  | some kept => kept ++ outside v fs
  | none => CompactCappedPivot.pivot v fs
```

**theorem** `GoalPNP.UnitDominance.clause_sum` (proof elided · prova elidida)

```lean
private theorem clause_sum (p : CNF n) (x : Assignment n) :
    sumCost (p.map Factor.clause) x = custoCNF p x := …
```

**theorem** `GoalPNP.UnitDominance.append_sum` (proof elided · prova elidida)

```lean
private theorem append_sum (a b : List (Factor n)) (x : Assignment n) :
    sumCost (a++b) x = sumCost a x + sumCost b x := …
```

**theorem** `GoalPNP.UnitDominance.step_exact` (proof elided · prova elidida)

```lean
private theorem step_exact (v : Fin n) (bag kept : List (Factor n)) (x : Assignment n)
    (h : step? v bag = some kept) :
    sumCost kept x = min (sumCost bag (Function.update x v false))
      (sumCost bag (Function.update x v true)) := …
```

**theorem** `GoalPNP.UnitDominance.law` (proof elided · prova elidida)

```lean
theorem law (v : Fin n) (fs : List (Factor n)) (x : Assignment n) :
    score (pivot v fs) x = min (score fs (Function.update x v false))
      (score fs (Function.update x v true)) := …
```

**theorem** `GoalPNP.UnitDominance.selected_step` (proof elided · prova elidida)

> On the selected branch, the clause tape contracts in the representation.

```lean
theorem selected_step (v : Fin n) (fs : List (Factor n)) (p : CNF n) (b : Bool)
    (bag : clauses? (active v fs) = some p) (choice : choose v p = some b) :
    pivot v fs = (restrictVar v b p).map Factor.clause ++ outside v fs ∧
      (Codex.PolinomioPorEscolha.original (restrictVar v b p)).length ≤
      (Codex.PolinomioPorEscolha.original p).length := …
```

**theorem** `GoalPNP.UnitDominance.selected_no_tables` (proof elided · prova elidida)

```lean
theorem selected_no_tables (v : Fin n) (fs : List (Factor n)) (p : CNF n) (b : Bool)
    (bag : clauses? (active v fs) = some p) (choice : choose v p = some b) :
    CompactCappedPivot.tableCells (pivot v fs) = CompactCappedPivot.tableCells (outside v fs) := …
```

### `TGLExt.VerdictClausePruning` · v417 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/VerdictClausePruning.lean)

**abbrev** `GoalPNP.VerdictClausePruning.Clause`

```lean
private abbrev Clause := List (ℕ × Bool)
```

**def** `GoalPNP.VerdictClausePruning.scan`

> The second component counts the actual clause-equality tests.

```lean
def scan (c : Clause) : FormulaCrua → Bool × ℕ
  | [] => (false, 0)
  | d :: ds =>
    if c = d then (true, 1)
    else
      let next := scan c ds
      (next.1, next.2 + 1)
```

**theorem** `GoalPNP.VerdictClausePruning.scan_spec` (proof elided · prova elidida)

```lean
private theorem scan_spec (c : Clause) (f : FormulaCrua) :
    ((scan c f).1 = true ↔ c ∈ f) ∧ (scan c f).2 ≤ f.length := …
```

**def** `GoalPNP.VerdictClausePruning.prune`

> Keep the last occurrence of each raw clause before the Jones decision.

```lean
def prune : FormulaCrua → FormulaCrua × ℕ
  | [] => ([], 0)
  | c :: cs =>
    let tail := prune cs
    let seen := scan c tail.1
    (if seen.1 then tail.1 else c :: tail.1, tail.2 + seen.2)
```

**theorem** `GoalPNP.VerdictClausePruning.prune_spec` (proof elided · prova elidida)

```lean
theorem prune_spec (f : FormulaCrua) :
    (prune f).1 = f.dedup ∧ 2 * (prune f).2 + f.length ≤ f.length ^ 2 := …
```

**theorem** `GoalPNP.VerdictClausePruning.preserves_verification` (proof elided · prova elidida)

```lean
theorem preserves_verification (f : FormulaCrua) (bits : List Bool) :
    verificaNaFita (prune f).1 bits = verificaNaFita f bits := …
```

**theorem** `GoalPNP.VerdictClausePruning.preserves_verdict` (proof elided · prova elidida)

```lean
theorem preserves_verdict (f : FormulaCrua) : decideSAT (prune f).1 = decideSAT f := …
```

**def** `GoalPNP.VerdictClausePruning.read`

> Recompute both the integral and its threshold on the reduced input.

```lean
def read (f : FormulaCrua) : Bool := ProjectedJonesRead.decideRaw (prune f).1
```

**theorem** `GoalPNP.VerdictClausePruning.output` (proof elided · prova elidida)

```lean
theorem output (f : FormulaCrua) : read f = decideSAT f := …
```

**theorem** `GoalPNP.VerdictClausePruning.comparisons_on_tape` (proof elided · prova elidida)

> The original tape accounts for at least one symbol per clause.

```lean
theorem comparisons_on_tape (f : FormulaCrua) :
    2 * (prune f).2 + f.length ≤ (codificaSoFormula f).length ^ 2 := …
```

**theorem** `GoalPNP.VerdictClausePruning.remaining_leaves` (proof elided · prova elidida)

```lean
theorem remaining_leaves (k : ℕ) :
    (ProjectedJonesRead.run (paraCNF (prune (ProjectedReadGrowth.doubleUnits k)).1)
      Codex.LabeledQueries.free).2 = 1 := …
```

**theorem** `GoalPNP.VerdictClausePruning.agrees_with_echo` (proof elided · prova elidida)

> A decision on the pruned formula predicts exactly the terminal reading
> of the original tape on the existing total machine.

```lean
theorem agrees_with_echo (f : FormulaCrua) (b : Bool) :
    read f = b ↔ ∃ k, FirstReadEcho.echo RawTotalSAT.machine (codificaSoFormula f) k =
      some (codificaSaida b) := …
```

### `TGLExt.WordNPAdapter` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/WordNPAdapter.lean)

**theorem** `GoalPNP.WordNPAdapter.raw_verifiable` (proof elided · prova elidida)

> On the literal word domain the local verifier already halts on every word.
> This exports it as the actual upstream NP witness, including non-injective bit maps.

```lean
theorem raw_verifiable {Γ : Type} (sep : Γ) (bit : Bool → Γ) (L : CLRS.Chapter34.Language Γ)
    (h : EmNP id sep bit (fun x => x ∈ L)) : PolyTimeVerifiable L := …
```

**theorem** `GoalPNP.WordNPAdapter.verifier_respects_encoding` (proof elided · prova elidida)

```lean
private theorem verifier_respects_encoding {α Γ : Type} {ea : α → List Γ}
    {sep : Γ} {bit : Bool → Γ} {V : α × List Bool → Bool}
    (D : TM2ComputableInPolyTime (juntaNaFita ea sep bit) (fun b : Bool => [b]) V)
    {a b : α} (he : ea a = ea b) (w : List Bool) : V (a, w) = V (b, w) := …
```

**theorem** `GoalPNP.WordNPAdapter.of_surjective_encoding` (proof elided · prova elidida)

> The representative is used only in the specification. Surjectivity supplies
> every raw-word halting proof for the very same machine, at its same cost.

```lean
theorem of_surjective_encoding {α Γ : Type} (ea : α → List Γ) (surj : Function.Surjective ea)
    (sep : Γ) (bit : Bool → Γ) (A : α → Prop) (hn : EmNP ea sep bit A) :
    ∃ L : CLRS.Chapter34.Language Γ, PolyTimeVerifiable L ∧ ∀ a, A a ↔ ea a ∈ L := …
```

### `TGLExt.XorPsibit` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/XorPsibit.lean)

> # XOR lido pelo psibit — prova local
>
> Codificação: `0 ↦ +π/4`, `1 ↦ −π/4`; o bit de controle `b` age por
> `θ ↦ −θ` quando `b = 1`. A leitura acontece no código separante, antes do
> colapso. Nenhum enunciado deste módulo afirma uma cota polinomial para SAT.

**def** `TGLExt.XorPsibit.bitAngle`

> O representante angular de um bit.

```lean
noncomputable def bitAngle (a : Bool) : ℝ :=
  if a then -(Real.pi / 4) else Real.pi / 4
```

**def** `TGLExt.XorPsibit.reflect`

> A reflexão controlada: `b = 1` inverte o ângulo.

```lean
noncomputable def reflect (b : Bool) (θ : ℝ) : ℝ :=
  if b then -θ else θ
```

**def** `TGLExt.XorPsibit.transportedAngle`

> Transporte de `a`, condicionado por `b`.

```lean
noncomputable def transportedAngle (a b : Bool) : ℝ :=
  reflect b (bitAngle a)
```

**def** `TGLExt.XorPsibit.readVerb`

> O psibit lê o bit pelo Verbo: nos dois representantes, `0 ↦ −1` e `1 ↦ +1`.

```lean
def readVerb (c : Code) : Bool := c.verb == 1
```

**theorem** `TGLExt.XorPsibit.transportedAngle_eq` (proof elided · prova elidida)

> A reflexão controlada realiza exatamente XOR nos representantes.

```lean
theorem transportedAngle_eq (a b : Bool) :
    transportedAngle a b = bitAngle (Bool.xor a b) := …
```

**theorem** `TGLExt.XorPsibit.weight_reflect` (proof elided · prova elidida)

> A reflexão conserva o peso do código.

```lean
theorem weight_reflect (b : Bool) (θ : ℝ) :
    (codeAmp (reflect b θ)).weight = (codeAmp θ).weight := …
```

**theorem** `TGLExt.XorPsibit.sqrt_two_div_two_sq` (proof elided · prova elidida)

> A identidade aritmética usada pelos dois representantes.

```lean
theorem sqrt_two_div_two_sq : (Real.sqrt 2 / 2) ^ 2 = (1 / 2 : ℝ) := …
```

**theorem** `TGLExt.XorPsibit.weight_bit` (proof elided · prova elidida)

> Os dois bits têm o mesmo peso: meio.

```lean
theorem weight_bit (a : Bool) :
    (codeAmp (bitAngle a)).weight = 1 / 2 := …
```

**theorem** `TGLExt.XorPsibit.transported_is_unit` (proof elided · prova elidida)

> A norma é conservada: o transporte permanece na órbita unitária.

```lean
theorem transported_is_unit (a b : Bool) :
    (v (transportedAngle a b)).1 ^ 2 + (v (transportedAngle a b)).2 ^ 2 = 1 := …
```

**theorem** `TGLExt.XorPsibit.readVerb_bitAngle` (proof elided · prova elidida)

> O Verbo lê corretamente o representante de cada bit.

```lean
theorem readVerb_bitAngle (a : Bool) :
    readVerb (codeAmp (bitAngle a)) = a := …
```

**theorem** `TGLExt.XorPsibit.xor_read_by_psibit` (proof elided · prova elidida)

> ★ XOR LIDO PELO PSIBIT: preparar, refletir e ler devolve `a XOR b`.

```lean
theorem xor_read_by_psibit (a b : Bool) :
    readVerb (codeAmp (transportedAngle a b)) = Bool.xor a b := …
```

**theorem** `TGLExt.XorPsibit.decodeAmp_transported` (proof elided · prova elidida)

> A decodificação da amplitude é exata depois do transporte.

```lean
theorem decodeAmp_transported (a b : Bool) :
    decodeAmp (codeAmp (transportedAngle a b)) = v (bitAngle (Bool.xor a b)) := …
```

**theorem** `TGLExt.XorPsibit.codeAmp_bits_distinct` (proof elided · prova elidida)

> O código separa os dois bits: amplitudes diferentes não têm o mesmo código.

```lean
theorem codeAmp_bits_distinct :
    codeAmp (bitAngle false) ≠ codeAmp (bitAngle true) := …
```

**theorem** `TGLExt.XorPsibit.collapse_bits_collapse_together` (proof elided · prova elidida)

> Controle de fronteira: depois do colapso, os dois bits ficam indistinguíveis.

```lean
theorem collapse_bits_collapse_together :
    diagExpect (rhoOut (bitAngle false)) = diagExpect (rhoOut (bitAngle true)) := …
```

### `TGLExt.ABaseDeBellEmH4` · v418 · 37 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ABaseDeBellEmH4.lean)

> # A base de Bell em H4 = ℂ² ⊗ ℂ²
>
> Continua `OPsibitEmH4` e `AParidadeDoPsibitEmH4`.
>
> 1. `H4` COMO PRODUTO: `tensor a b` (a Palavra num fator, o Verbo no outro), com
>    `⟪a ⊗ b, c ⊗ d⟫ = ⟪a, c⟫ · ⟪b, d⟫` (`o_produto_interno_do_produto`) e todo ket é um produto
>    (`todo_ket_e_produto`).
> 2. A BASE DE BELL: `bell (c, s)`, com `c = false` para Φ, `c = true` para Ψ, e `s` o sinal
>    relativo. `★ a_base_de_bell_e_ortonormal`; `baseDeBell` é base ortonormal de `H4`
>    (`a_base_de_bell_e_completa`: `∑ ⟪bell i, x⟫ • bell i = x`, a completude da medição).
> 3. EMARANHAMENTO: nenhum vetor de Bell é um produto (`★ nenhum_bell_e_produto`), logo
>    nenhum ket é vetor de Bell (`nenhum_ket_e_de_bell`). A base dos kets e a base de Bell são
>    DUAS bases do mesmo `H4`, não a mesma.
> 4. O QUE AS DISTINGUE: os kets são lidos pelo par `(sinal da Palavra, sinal do Verbo)`;
>    os vetores de Bell são lidos pelo par `(paridade, espelho)`, onde `espelho` inverte os
>    dois sinais de uma vez (`L ↦ −L`, `∂L ↦ −∂L`). `★ o_bell_e_lido_pela_paridade_e_pelo_espelho`,
>    `o_par_paridade_espelho_separa_os_quatro`, e a unicidade
>    `★ o_autovetor_comum_e_o_vetor_de_bell`.
> 5. A PAREDE DA DEGENERESCÊNCIA (o teorema do artigo «Degenerescência da base de Bell no
>    Piso de Hilbert», que lá só tem esboço): se os QUATRO vetores de Bell são autovetores de
>    um operador `A` com o MESMO autovalor `lam`, então `A = lam • 1`
>    (`a_degenerescencia_total_e_escalar`); e se além disso `A` anticomuta com um operador
>    não nulo `Q` (no artigo, a paridade), então `lam = 0`
>    (`★ a_degenerescencia_total_nao_convive_com_a_anticomutacao`). Logo, em `H4`, não existe
>    operador que anticomute com a paridade e tenha os quatro vetores de Bell degenerados com
>    autovalor `betatgl > 0` (`nao_ha_tal_operador_com_betatgl`). O enunciado do artigo, lido
>    em `H4` como está escrito, NÃO fecha; fica declarado ABERTO o que ele quer dizer
>    («restrito ao setor de ligação» precisa de definição).
>    O que é verdade e está aqui: para `−V₀ • espelho` (a troca `+ ↔ −` nos dois fatores), o
>    nível de baixo `−V₀` é DUPLO, gerado por Φ⁺ e Ψ⁺ (`o_nivel_de_baixo_do_espelho_e_duplo`).
>
> `betatgl` entra só como parâmetro positivo. Nada aqui move `AFronteira` ([OPEN]).
> Sem sorry, sem axiom.

**abbrev** `TGLExt.ABaseDeBellEmH4.H2`

> O espaço de um bit.

```lean
abbrev H2 : Type := EuclideanSpace ℂ Bool
```

**def** `TGLExt.ABaseDeBellEmH4.ket2`

> O ket de um bit.

```lean
noncomputable def ket2 (b : Bool) : H2 := EuclideanSpace.single b (1 : ℂ)
```

**def** `TGLExt.ABaseDeBellEmH4.tensor`

> O produto de dois vetores de um bit, como vetor de `H4`.

```lean
noncomputable def tensor (a b : H2) : H4 := WithLp.toLp 2 (fun p => a p.1 * b p.2)
```

**theorem** `TGLExt.ABaseDeBellEmH4.tensor_apply` (proof elided · prova elidida)

```lean
@[simp] theorem tensor_apply (a b : H2) (p : Bool × Bool) : tensor a b p = a p.1 * b p.2 := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_produto_interno_do_produto` (proof elided · prova elidida)

```lean
theorem o_produto_interno_do_produto (a b c d : H2) :
    ⟪tensor a b, tensor c d⟫_ℂ = ⟪a, c⟫_ℂ * ⟪b, d⟫_ℂ := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.todo_ket_e_produto` (proof elided · prova elidida)

```lean
theorem todo_ket_e_produto (p : Bool × Bool) : ket p = tensor (ket2 p.1) (ket2 p.2) := …
```

**def** `TGLExt.ABaseDeBellEmH4.det`

> O determinante 2×2 das quatro amplitudes: zero nos produtos.

```lean
def det (x : H4) : ℂ := x (false, false) * x (true, true) - x (false, true) * x (true, false)
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_produto_tem_determinante_zero` (proof elided · prova elidida)

```lean
theorem o_produto_tem_determinante_zero (a b : H2) : det (tensor a b) = 0 := …
```

**def** `TGLExt.ABaseDeBellEmH4.espelho`

> O espelho: troca `L ↦ −L` e `∂L ↦ −∂L` (inverte os dois bits).

```lean
noncomputable def espelho : H4 →ₗ[ℂ] H4 where
  toFun x := WithLp.toLp 2 (fun p => x (!p.1, !p.2))
  map_add' x y := by ext p; simp
  map_smul' c x := by ext p; simp
```

**theorem** `TGLExt.ABaseDeBellEmH4.espelho_apply` (proof elided · prova elidida)

```lean
@[simp] theorem espelho_apply (x : H4) (p : Bool × Bool) : espelho x p = x (!p.1, !p.2) := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_espelho_no_ket` (proof elided · prova elidida)

```lean
theorem o_espelho_no_ket (p : Bool × Bool) : espelho (ket p) = ket (!p.1, !p.2) := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_espelho_e_involucao` (proof elided · prova elidida)

```lean
theorem o_espelho_e_involucao (x : H4) : espelho (espelho x) = x := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_espelho_e_autoadjunto` (proof elided · prova elidida)

```lean
theorem o_espelho_e_autoadjunto (x y : H4) : ⟪espelho x, y⟫_ℂ = ⟪x, espelho y⟫_ℂ := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_espelho_comuta_com_a_paridade` (proof elided · prova elidida)

> O espelho comuta com a paridade (inverter os dois sinais não muda o produto).

```lean
theorem o_espelho_comuta_com_a_paridade (x : H4) :
    espelho (paridade x) = paridade (espelho x) := …
```

**def** `TGLExt.ABaseDeBellEmH4.r`

> `1/√2`.

```lean
noncomputable def r : ℂ := ((Real.sqrt 2)⁻¹ : ℝ)
```

**theorem** `TGLExt.ABaseDeBellEmH4.r_mul_r` (proof elided · prova elidida)

```lean
theorem r_mul_r : r * r = 1 / 2 := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.conj_r` (proof elided · prova elidida)

```lean
theorem conj_r : conj r = r := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.r_ne_zero` (proof elided · prova elidida)

```lean
theorem r_ne_zero : r ≠ 0 := …
```

**def** `TGLExt.ABaseDeBellEmH4.sg`

> O sinal relativo.

```lean
def sg (s : Bool) : ℂ := if s then -1 else 1
```

**def** `TGLExt.ABaseDeBellEmH4.bell`

> Os quatro vetores de Bell: `bell (false, s) = (|00⟩ ± |11⟩)/√2` (Φ±) e
>     `bell (true, s) = (|01⟩ ± |10⟩)/√2` (Ψ±), com `s = false` para `+`.

```lean
noncomputable def bell (i : Bool × Bool) : H4 :=
  r • (ket (false, i.1) + sg i.2 • ket (true, !i.1))
```

**theorem** `TGLExt.ABaseDeBellEmH4.inner_comb` (proof elided · prova elidida)

```lean
theorem inner_comb (k1 k2 k3 k4 : H4) (a b : ℂ) :
    ⟪r • (k1 + a • k2), r • (k3 + b • k4)⟫_ℂ
      = r * r * (⟪k1, k3⟫_ℂ + b * ⟪k1, k4⟫_ℂ + conj a * ⟪k2, k3⟫_ℂ
          + conj a * b * ⟪k2, k4⟫_ℂ) := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_produto_dos_bell` (proof elided · prova elidida)

```lean
theorem o_produto_dos_bell (i j : Bool × Bool) :
    ⟪bell i, bell j⟫_ℂ = if i = j then (1 : ℂ) else 0 := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.a_base_de_bell_e_ortonormal` (proof elided · prova elidida)

> ★ A base de Bell é ortonormal.

```lean
theorem a_base_de_bell_e_ortonormal : Orthonormal ℂ bell := …
```

**def** `TGLExt.ABaseDeBellEmH4.baseDeBell`

> A base de Bell, como base ortonormal de `H4`.

```lean
noncomputable def baseDeBell : OrthonormalBasis (Bool × Bool) ℂ H4 :=
  OrthonormalBasis.mk a_base_de_bell_e_ortonormal
    (a_base_de_bell_e_ortonormal.linearIndependent.span_eq_top_of_card_eq_finrank'
      (by rw [dim_H4]; rfl)).ge
```

**theorem** `TGLExt.ABaseDeBellEmH4.baseDeBell_apply` (proof elided · prova elidida)

```lean
@[simp] theorem baseDeBell_apply (i : Bool × Bool) : baseDeBell i = bell i := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.a_base_de_bell_e_completa` (proof elided · prova elidida)

> A completude da medição nos quatro vértices de Bell.

```lean
theorem a_base_de_bell_e_completa (x : H4) : ∑ i, ⟪bell i, x⟫_ℂ • bell i = x := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_bell_tem_determinante_nao_nulo` (proof elided · prova elidida)

```lean
theorem o_bell_tem_determinante_nao_nulo (i : Bool × Bool) : det (bell i) ≠ 0 := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.nenhum_bell_e_produto` (proof elided · prova elidida)

> ★ Nenhum vetor de Bell é um produto: os dois sinais estão emaranhados.

```lean
theorem nenhum_bell_e_produto (i : Bool × Bool) (a b : H2) : tensor a b ≠ bell i := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.nenhum_ket_e_de_bell` (proof elided · prova elidida)

> Nenhum ket é vetor de Bell: são duas bases distintas do mesmo `H4`.

```lean
theorem nenhum_ket_e_de_bell (p i : Bool × Bool) : ket p ≠ bell i := …
```

**def** `TGLExt.ABaseDeBellEmH4.eP`

> O autovalor da paridade no vetor de Bell: `−1` em Φ (bits iguais), `+1` em Ψ.

```lean
def eP (i : Bool × Bool) : ℂ := if i.1 then 1 else -1
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_bell_e_lido_pela_paridade_e_pelo_espelho` (proof elided · prova elidida)

> ★ Os vetores de Bell são os autovetores comuns da paridade e do espelho.

```lean
theorem o_bell_e_lido_pela_paridade_e_pelo_espelho (i : Bool × Bool) :
    paridade (bell i) = eP i • bell i ∧ espelho (bell i) = sg i.2 • bell i := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_par_paridade_espelho_separa_os_quatro` (proof elided · prova elidida)

> O par de autovalores `(paridade, espelho)` separa os quatro vetores de Bell.

```lean
theorem o_par_paridade_espelho_separa_os_quatro (i j : Bool × Bool)
    (h1 : eP i = eP j) (h2 : sg i.2 = sg j.2) : i = j := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_autovetor_comum_e_o_vetor_de_bell` (proof elided · prova elidida)

> ★ Unicidade: um vetor que a paridade e o espelho leem com os autovalores de `bell i` é
>     um múltiplo de `bell i`.

```lean
theorem o_autovetor_comum_e_o_vetor_de_bell (i : Bool × Bool) (x : H4)
    (hP : paridade x = eP i • x) (hF : espelho x = sg i.2 • x) :
    x = ⟪bell i, x⟫_ℂ • bell i := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.a_degenerescencia_total_e_escalar` (proof elided · prova elidida)

> Se os quatro vetores de Bell são autovetores de `A` com o mesmo autovalor, `A` é esse
>     escalar em todo o `H4`.

```lean
theorem a_degenerescencia_total_e_escalar (A : H4 →ₗ[ℂ] H4) (lam : ℂ)
    (h : ∀ i, A (bell i) = lam • bell i) (x : H4) : A x = lam • x := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.a_degenerescencia_total_nao_convive_com_a_anticomutacao` (proof elided · prova elidida)

> ★ A parede: degenerescência total na base de Bell, com anticomutação com um operador
>     não nulo `Q`, força o autovalor zero.

```lean
theorem a_degenerescencia_total_nao_convive_com_a_anticomutacao (A Q : H4 →ₗ[ℂ] H4) (lam : ℂ)
    (h : ∀ i, A (bell i) = lam • bell i) (hQ : ∃ x, Q x ≠ 0)
    (hanti : ∀ x, A (Q x) + Q (A x) = 0) : lam = 0 := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.nao_ha_tal_operador_com_betatgl` (proof elided · prova elidida)

> Em `H4` não há operador que anticomute com a paridade e tenha os quatro vetores de Bell
>     degenerados com autovalor `betatgl > 0`.

```lean
theorem nao_ha_tal_operador_com_betatgl (betatgl : ℝ) (hb : 0 < betatgl) :
    ¬ ∃ A : H4 →ₗ[ℂ] H4, (∀ i, A (bell i) = (betatgl : ℂ) • bell i)
        ∧ (∀ x, A (paridade x) + paridade (A x) = 0) := …
```

**theorem** `TGLExt.ABaseDeBellEmH4.o_nivel_de_baixo_do_espelho_e_duplo` (proof elided · prova elidida)

> O que vale: para `−V₀ • espelho`, o nível `−V₀` é duplo, gerado por Φ⁺ e Ψ⁺, e o nível
>     `+V₀` é duplo, gerado por Φ⁻ e Ψ⁻.

```lean
theorem o_nivel_de_baixo_do_espelho_e_duplo (V0 : ℂ) (c : Bool) :
    ((-V0) • espelho) (bell (c, false)) = (-V0) • bell (c, false)
    ∧ ((-V0) • espelho) (bell (c, true)) = V0 • bell (c, true) := …
```

### `TGLExt.ACaudaContaOsFalsos` · v418 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACaudaContaOsFalsos.lean)

> # A cauda conta os falsos
>
> Leitura [ONTO]: o número de falsos é a cauda.
>
> O termo selado é `OTempoEACauda.cauda c s = Z(s) − (número de soluções)`: a soma, sobre as
> leituras falsas, de `e^{−s·c(x)}`. O kernel selado prova que ela não é negativa, que morre
> quando `s` cresce, e que fica abaixo de uma unidade para todo custo se e somente se
> `s > n·ln 2` (`o_tetelestai_e_a_cauda_abaixo_de_um`).
>
> Este módulo liga esse termo à contagem:
>
> * `★ a_cauda_no_zero_conta_os_falsos`: em `s = 0` a cauda é exatamente o número de
>   leituras falsas.
> * `a_cauda_no_zero_pode_ser_o_todo`: na fórmula em que toda leitura é falsa, a cauda em
>   `s = 0` é `2^n`.
>
> Como ler junto com o termo selado: o limiar `n·ln 2` é linear em `n`, mas é o valor do
> parâmetro `s` (o amortecimento), não um número de passos de máquina. `n·ln 2 = ln 2^n`: é o
> amortecimento que faz `2^n` falsos pesarem menos que uma unidade. A soma `Z(s)` continua
> tendo `2^n` parcelas. O que NÃO está aqui nem no termo selado: máquina que leia `Z(s)` da
> fórmula em tempo polinomial; cota polinomial para o número de falsos (ele pode ser `2^n`).
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**theorem** `TGLExt.ACaudaContaOsFalsos.a_cauda_no_zero_conta_os_falsos` (proof elided · prova elidida)

> ★ Em `s = 0` a cauda é o número de leituras falsas.

```lean
theorem a_cauda_no_zero_conta_os_falsos (c : X → ℕ) :
    cauda c 0 = ((Finset.univ.filter (fun y => ¬ c y = 0)).card : ℝ) := …
```

**theorem** `TGLExt.ACaudaContaOsFalsos.a_cauda_no_zero_pode_ser_o_todo` (proof elided · prova elidida)

> Na fórmula em que toda leitura é falsa, a cauda em `s = 0` é o todo, `2^n`.

```lean
theorem a_cauda_no_zero_pode_ser_o_todo (n : ℕ) :
    cauda (fun _ : Fin n → Bool => 1) 0 = (2 : ℝ) ^ n := …
```

### `TGLExt.AConjugacaoDasDuasProjecoes` · v418 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConjugacaoDasDuasProjecoes.lean)

> # A conjugação das duas projeções
>
> Sétima pedra da rota de Rieffel e van Daele: a ponte entre a leitura real e a complexa, e
> a montagem. Num espaço de Hilbert complexo `H`, seja `P` um operador ℝ-linear contínuo,
> simétrico na leitura real (`Re ⟨P x, y⟩ = Re ⟨x, P y⟩`); no uso, a projeção real sobre `K`.
> A projeção sobre `iK` é `Q x = -i P (i x)`, e `D = P - Q` é `dif P x = P x + i P (i x)`.
>
> * `smul_pela_parte_real`, `antilinearDe`, `linearDe`: um mapa ℝ-linear que anticomuta
>   (comuta) com `i` é anti-linear (linear) sobre `ℂ`;
> * `simetrico_pelo_real`: um mapa ℂ-linear simétrico na parte real é simétrico;
> * `dif_anti`: `D (i x) = -i D x`; `dif_sim`: `D` é simétrico na leitura real;
> * `★ a_conjugacao_das_duas_projecoes`: se `D` é injetivo, existem `T ≥ 0` ℂ-linear com
>   `T (T x) = D (D x)` e uma anti-isometria `J` com `D x = J (T x)`.
>
> Com `AsDuasProjecoesReais` (que dá a injetividade de `D` em posição padrão), isto é o
> `J` e o `T = |P - Q|` de um subespaço real fechado em posição padrão. O que isto NÃO é:
> ainda não prova `J² = 1`, nem `J M J = M′`, nem constrói `Δ^{it}`. Não conta passos de
> máquina; `AFronteira` segue aberta.

**theorem** `TGLExt.AConjugacaoDasDuasProjecoes.smul_pela_parte_real` (proof elided · prova elidida)

```lean
theorem smul_pela_parte_real (c : ℂ) (x : H) :
    c • x = c.re • x + c.im • (Complex.I • x) := …
```

**def** `TGLExt.AConjugacaoDasDuasProjecoes.antilinearDe`

> Um mapa ℝ-linear que anticomuta com `i` é anti-linear.

```lean
def antilinearDe (f : H →ₗ[ℝ] H) (hf : ∀ x, f (Complex.I • x) = -(Complex.I • f x)) :
    H →ₛₗ[starRingEnd ℂ] H where
  toFun := f
  map_add' := f.map_add
  map_smul' := by
    intro c x
    show f (c • x) = (starRingEnd ℂ c) • f x
    rw [smul_pela_parte_real c x, map_add, map_smul, map_smul, hf,
      smul_pela_parte_real (starRingEnd ℂ c) (f x), Complex.conj_re, Complex.conj_im,
      neg_smul, smul_neg]
```

**def** `TGLExt.AConjugacaoDasDuasProjecoes.linearDe`

> Um mapa ℝ-linear que comuta com `i` é ℂ-linear.

```lean
def linearDe (g : H →ₗ[ℝ] H) (hg : ∀ x, g (Complex.I • x) = Complex.I • g x) :
    H →ₗ[ℂ] H where
  toFun := g
  map_add' := g.map_add
  map_smul' := by
    intro c x
    show g (c • x) = c • g x
    rw [smul_pela_parte_real c x, map_add, map_smul, map_smul, hg,
      ← smul_pela_parte_real c (g x)]
```

**theorem** `TGLExt.AConjugacaoDasDuasProjecoes.re_inner_I_left` (proof elided · prova elidida)

```lean
theorem re_inner_I_left (a b : H) :
    (inner ℂ (Complex.I • a) b).re = (inner ℂ a b).im := …
```

**theorem** `TGLExt.AConjugacaoDasDuasProjecoes.re_inner_I_right` (proof elided · prova elidida)

```lean
theorem re_inner_I_right (a b : H) :
    (inner ℂ a (Complex.I • b)).re = -(inner ℂ a b).im := …
```

**theorem** `TGLExt.AConjugacaoDasDuasProjecoes.simetrico_pelo_real` (proof elided · prova elidida)

> Um mapa ℂ-linear simétrico na parte real é simétrico.

```lean
theorem simetrico_pelo_real (g : H →ₗ[ℂ] H)
    (hs : ∀ x y, (inner ℂ (g x) y).re = (inner ℂ x (g y)).re) (x y : H) :
    inner ℂ (g x) y = inner ℂ x (g y) := …
```

**def** `TGLExt.AConjugacaoDasDuasProjecoes.dif`

> `D = P - Q`, com `Q x = -i P (i x)`: `D x = P x + i P (i x)`.

```lean
def dif (P : H →L[ℝ] H) (x : H) : H := P x + Complex.I • P (Complex.I • x)
```

**def** `TGLExt.AConjugacaoDasDuasProjecoes.difReal`

> `D` como mapa ℝ-linear.

```lean
def difReal (P : H →L[ℝ] H) : H →ₗ[ℝ] H where
  toFun := dif P
  map_add' := by
    intro x y
    show P (x + y) + Complex.I • P (Complex.I • (x + y)) =
      (P x + Complex.I • P (Complex.I • x)) + (P y + Complex.I • P (Complex.I • y))
    rw [smul_add, map_add, map_add, smul_add]
    abel
  map_smul' := by
    intro r x
    show P (r • x) + Complex.I • P (Complex.I • (r • x)) =
      r • (P x + Complex.I • P (Complex.I • x))
    rw [← smul_comm r Complex.I x, map_smul, map_smul,
      ← smul_comm r Complex.I (P (Complex.I • x)), smul_add]
```

**theorem** `TGLExt.AConjugacaoDasDuasProjecoes.dif_anti` (proof elided · prova elidida)

> `D` anticomuta com `i`.

```lean
theorem dif_anti (P : H →L[ℝ] H) (x : H) :
    dif P (Complex.I • x) = -(Complex.I • dif P x) := …
```

**theorem** `TGLExt.AConjugacaoDasDuasProjecoes.dif_sim` (proof elided · prova elidida)

> `D` é simétrico na leitura real.

```lean
theorem dif_sim (P : H →L[ℝ] H)
    (hsym : ∀ x y, (inner ℂ (P x) y).re = (inner ℂ x (P y)).re) (x y : H) :
    (inner ℂ (dif P x) y).re = (inner ℂ x (dif P y)).re := …
```

**theorem** `TGLExt.AConjugacaoDasDuasProjecoes.a_conjugacao_das_duas_projecoes` (proof elided · prova elidida)

> ★ A conjugação e o módulo de `D = P - Q`.

```lean
theorem a_conjugacao_das_duas_projecoes (P : H →L[ℝ] H)
    (hsym : ∀ x y, (inner ℂ (P x) y).re = (inner ℂ x (P y)).re)
    (hinj : ∀ x, dif P x = 0 → x = 0) :
    ∃ (T : H →L[ℂ] H) (J : H →SL[starRingEnd ℂ] H),
      0 ≤ T ∧ (∀ x, T (T x) = dif P (dif P x)) ∧ (∀ x, J (T x) = dif P x) ∧
        ∀ y, ‖J y‖ = ‖y‖ := …
```

### `TGLExt.AConjugacaoTrocaACunhaPelaOposta` · v418 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConjugacaoTrocaACunhaPelaOposta.lean)

> # A conjugação modular troca a cunha pela oposta
>
> A conjugação `J` do par (álgebra da cunha direita, vácuo), que o kernel identifica como a
> conjugação de Tomita desse par (`pair_tomita`), age GEOMETRICAMENTE sobre a álgebra: leva a álgebra
> de Weyl da cunha direita exatamente na álgebra de Weyl da cunha esquerda.
>
> * `R_por_bijecao_multiplicativa` (geral): uma bijeção multiplicativa `Φ` dos operadores que leva
>   os geradores de Weyl de `K` nos de `K'` leva a álgebra gerada `R K` na álgebra gerada `R K'`.
> * `espelho`: `x ↦ J x J⁻¹` com `J = canonicalFockJ`; `espelho_W`: `J W(f) J⁻¹ = W(−j f)`.
> * `★ a_conjugacao_troca_a_cunha_pela_oposta`: `x ∈ R(W_R) ↔ J x J⁻¹ ∈ R(W_L)`.
> * `a_metade_local`: `R(W_L) ⊆ R(W_R)′` (localidade; peça já selada, aqui em forma de comutante).
> * `★ a_dualidade_das_cunhas_sse_tomita` (a PAREDE, em teorema): a dualidade de Haag das cunhas,
>   `R(W_R)′ = R(W_L)`, vale SE E SÓ SE a conjugação leva a álgebra no comutante,
>   `x ∈ R(W_R) ↔ J x J⁻¹ ∈ R(W_R)′`. O lado direito é o teorema de Tomita para este par.
>
> O que NÃO está aqui. NÃO se prova a dualidade de Haag nem `J M J = M′` para a cunha: o módulo
> prova que as duas afirmações são a mesma. As regiões são as cunhas direita e esquerda padrão, com
> o subespaço `localized` (testes de Schwartz com suporte na região). Minkowski plano, Maxwell livre.
> `β_TGL` não aparece. Nada aqui toca `AFronteira`. O gate não se move; sem sorry, sem axiom.

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.R_por_bijecao_multiplicativa` (proof elided · prova elidida)

> Uma bijeção multiplicativa dos operadores que leva os geradores de `K` nos de `K'` leva a
>     álgebra gerada por uns na álgebra gerada pelos outros. Não se pede que `Φ` seja ℂ-linear:
>     serve para a conjugação por um antiunitário.

```lean
theorem R_por_bijecao_multiplicativa (W : H → (F →L[ℂ] F)) (hstar : ∀ f, star (W f) = W (-f))
    (Φ Ψ : (F →L[ℂ] F) → (F →L[ℂ] F)) (hmul : ∀ x y, Φ (x * y) = Φ x * Φ y)
    (hΨΦ : ∀ x, Ψ (Φ x) = x) (hΦΨ : ∀ x, Φ (Ψ x) = x)
    (j : H → H) (hW : ∀ f, Φ (W f) = W (j f))
    (K K' : Submodule ℝ H) (hK : ∀ f, f ∈ K → j f ∈ K')
    (hK' : ∀ f', f' ∈ K' → ∃ f, f ∈ K ∧ j f = f')
    (x : F →L[ℂ] F) :
    x ∈ F1Fecho.WeylNet.R W K ↔ Φ x ∈ F1Fecho.WeylNet.R W K' := …
```

**def** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.espelho`

> O ESPELHO: a conjugação de um operador pela conjugação modular do Fock, `x ↦ J x J⁻¹`.

```lean
def espelho (T : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F :=
  antiunitaryConjugate canonicalFockJ T
```

**def** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.espelhoInv`

> a volta do espelho: `x ↦ J⁻¹ x J`.

```lean
def espelhoInv (T : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F :=
  antiunitaryConjugate canonicalFockJ.symm T
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.espelho_mul` (proof elided · prova elidida)

```lean
theorem espelho_mul (x y : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    espelho (x * y) = espelho x * espelho y := …
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.espelhoInv_espelho` (proof elided · prova elidida)

```lean
theorem espelhoInv_espelho (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    espelhoInv (espelho x) = x := …
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.espelho_espelhoInv` (proof elided · prova elidida)

```lean
theorem espelho_espelhoInv (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    espelho (espelhoInv x) = x := …
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.espelho_W` (proof elided · prova elidida)

> O espelho leva o operador de Weyl de `f` no de `−j f` (`j` a conjugação de uma partícula).

```lean
theorem espelho_W (f : H1) :
    espelho (F1Fecho.FieldWeyl.W f) = F1Fecho.FieldWeyl.W (-(Jcandidate f)) := …
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.a_conjugacao_troca_a_cunha_pela_oposta` (proof elided · prova elidida)

> ★ A CONJUGAÇÃO TROCA A CUNHA PELA OPOSTA: um operador está na álgebra de Weyl da cunha direita
>     se e só se o seu espelho `J x J⁻¹` está na álgebra de Weyl da cunha esquerda.

```lean
theorem a_conjugacao_troca_a_cunha_pela_oposta
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    x ∈ F1Fecho.FieldWeyl.R (localized physicalRightWedge) ↔
      espelho x ∈ F1Fecho.FieldWeyl.R (localized physicalLeftWedge) := …
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.a_conjugacao_troca_a_cunha_pela_oposta_compacta` (proof elided · prova elidida)

> O mesmo, com a cunha direita na rede de testes compactos.

```lean
theorem a_conjugacao_troca_a_cunha_pela_oposta_compacta
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    x ∈ F1Fecho.FieldWeyl.R (compactLocalized physicalRightWedge) ↔
      espelho x ∈ F1Fecho.FieldWeyl.R (localized physicalLeftWedge) := …
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.a_metade_local` (proof elided · prova elidida)

> A METADE LOCAL da dualidade: a álgebra da cunha esquerda está no comutante da da direita.

```lean
theorem a_metade_local (y : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F)
    (hy : y ∈ F1Fecho.FieldWeyl.R (localized physicalLeftWedge)) :
    y ∈ (F1Fecho.FieldWeyl.R (localized physicalRightWedge)).commutant := …
```

**theorem** `TGLExt.AConjugacaoTrocaACunhaPelaOposta.a_dualidade_das_cunhas_sse_tomita` (proof elided · prova elidida)

> ★ A PAREDE, EM TEOREMA: a dualidade de Haag das cunhas, `R(W_R)′ = R(W_L)`, vale se e só se a
>     conjugação modular leva a álgebra da cunha no seu comutante, `x ∈ R(W_R) ↔ J x J⁻¹ ∈ R(W_R)′`
>     (o teorema de Tomita para este par). Nenhum dos dois lados é provado aqui.

```lean
theorem a_dualidade_das_cunhas_sse_tomita :
    (F1Fecho.FieldWeyl.R (localized physicalRightWedge)).commutant =
        F1Fecho.FieldWeyl.R (localized physicalLeftWedge) ↔
      ∀ x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F,
        x ∈ F1Fecho.FieldWeyl.R (localized physicalRightWedge) ↔
          espelho x ∈ (F1Fecho.FieldWeyl.R (localized physicalRightWedge)).commutant := …
```

### `TGLExt.ADerivadaEOPolinomio` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADerivadaEOPolinomio.lean)

> # A derivada é o polinômio, a integral é a identidade
>
> Leitura [ONTO]: a integral é a identidade e a derivada é o polinômio;
> uma está para outra e alimenta a bijeção.
>
> Sobre as leituras (palavras de bits) e as funções `g : List Bool → Bool`, `mob g` é a
> derivada booleana letra a letra: na letra `false` fica o valor em `false`; na letra `true`
> fica a diferença `g(false…) ⊕ g(true…)`. Sobre as palavras de `n` letras, `mob g w` é o
> coeficiente, no polinômio de `g` sobre o corpo de dois elementos, do monômio das letras
> `true` de `w`.
>
> * `mob_e_linear`: a derivada respeita a soma (`xor`).
> * `★ a_derivada_e_a_integral_sao_a_mesma_bijecao`: `mob (mob g) = g`. Derivar duas vezes
>   devolve a função: a integral é a própria derivada, e as duas são uma bijeção.
> * `mob_e_bijecao`: a transformada é injetora e sobrejetora.
> * `o_polinomio_nulo_e_a_funcao_nula`: o polinômio é nulo se e somente se a função é nula.
> * `★ o_zero_absoluto_e_o_polinomio_nulo`: a fórmula não é satisfazível se e somente se o
>   polinômio da sua leitura é o polinômio nulo; é satisfazível se e somente se algum
>   coeficiente é `true`.
>
> O que NÃO está aqui: que o polinômio seja curto, nem máquina que o escreva em tempo
> polinomial. A bijeção é entre `2^n` valores e `2^n` coeficientes: decidir se o polinômio é
> nulo é, por este teorema, o mesmo problema que decidir a fórmula. O tamanho dos polinômios
> intermediários é medido fora do kernel, não provado. `AFronteira` segue
> `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.ADerivadaEOPolinomio.mob`

> A derivada booleana letra a letra (a transformada de Möbius sobre o corpo de dois).

```lean
def mob : (List Bool → Bool) → List Bool → Bool
  | g, [] => g []
  | g, false :: t => mob (fun u => g (false :: u)) t
  | g, true :: t => mob (fun u => xor (g (false :: u)) (g (true :: u))) t
```

**theorem** `TGLExt.ADerivadaEOPolinomio.mob_nil` (proof elided · prova elidida)

```lean
theorem mob_nil (g : List Bool → Bool) : mob g [] = g [] := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.mob_false` (proof elided · prova elidida)

```lean
theorem mob_false (g : List Bool → Bool) (t : List Bool) :
    mob g (false :: t) = mob (fun u => g (false :: u)) t := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.mob_true` (proof elided · prova elidida)

```lean
theorem mob_true (g : List Bool → Bool) (t : List Bool) :
    mob g (true :: t) = mob (fun u => xor (g (false :: u)) (g (true :: u))) t := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.xor_quatro` (proof elided · prova elidida)

```lean
theorem xor_quatro (p q r s : Bool) : xor (xor p q) (xor r s) = xor (xor p r) (xor q s) := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.xor_volta` (proof elided · prova elidida)

```lean
theorem xor_volta (p q : Bool) : xor p (xor p q) = q := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.mob_e_linear` (proof elided · prova elidida)

> A derivada respeita a soma.

```lean
theorem mob_e_linear : ∀ (w : List Bool) (a b : List Bool → Bool),
    mob (fun v => xor (a v) (b v)) w = xor (mob a w) (mob b w)
  | [], a, b => by
      rw [mob_nil, mob_nil, mob_nil]
  | false :: t, a, b => by
      rw [mob_false, mob_false, mob_false]
      exact mob_e_linear t (fun u => a (false :: u)) (fun u => b (false :: u))
  | true :: t, a, b => by
      rw [mob_true, mob_true, mob_true]
      rw [← mob_e_linear t (fun u => xor (a (false :: u)) (a (true :: u)))
        (fun u => xor (b (false :: u)) (b (true :: u)))]
      have h : (fun u => xor (xor (a (false :: u)) (b (false :: u)))
            (xor (a (true :: u)) (b (true :: u)))) =
          (fun v => xor ((fun u => xor (a (false :: u)) (a (true :: u))) v)
            ((fun u => xor (b (false :: u)) (b (true :: u))) v)) := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.mob_mob` (proof elided · prova elidida)

> ★ Derivar duas vezes devolve a função: a integral é a própria derivada.

```lean
theorem mob_mob : ∀ (w : List Bool) (g : List Bool → Bool), mob (mob g) w = g w
  | [], g => by
      rw [mob_nil, mob_nil]
  | false :: t, g => by
      rw [mob_false]
      have h : (fun u => mob g (false :: u)) = mob (fun v => g (false :: v)) := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.a_derivada_e_a_integral_sao_a_mesma_bijecao` (proof elided · prova elidida)

```lean
theorem a_derivada_e_a_integral_sao_a_mesma_bijecao (g : List Bool → Bool) :
    mob (mob g) = g := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.mob_e_bijecao` (proof elided · prova elidida)

```lean
theorem mob_e_bijecao : Function.Bijective mob := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.mob_do_nulo`

```lean
theorem mob_do_nulo : ∀ w : List Bool, mob (fun _ => false) w = false
  | [] => by
      rw [mob_nil]
  | false :: t => by
      rw [mob_false]
      exact mob_do_nulo t
  | true :: t => by
      rw [mob_true]
      exact mob_do_nulo t
```

**theorem** `TGLExt.ADerivadaEOPolinomio.o_polinomio_nulo_e_a_funcao_nula` (proof elided · prova elidida)

> O polinômio é nulo se e somente se a função é nula.

```lean
theorem o_polinomio_nulo_e_a_funcao_nula (g : List Bool → Bool) :
    (∀ w, mob g w = false) ↔ (∀ w, g w = false) := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.o_zero_absoluto_e_o_polinomio_nulo` (proof elided · prova elidida)

> ★ O zero absoluto é o polinômio nulo.

```lean
theorem o_zero_absoluto_e_o_polinomio_nulo (f : List (List (ℕ × Bool))) :
    ¬ satisfazivel f ↔ ∀ w, mob (verificaNaFita f) w = false := …
```

**theorem** `TGLExt.ADerivadaEOPolinomio.o_sentido_e_um_coeficiente` (proof elided · prova elidida)

> A fórmula tem Nome se e somente se o seu polinômio tem algum coeficiente.

```lean
theorem o_sentido_e_um_coeficiente (f : List (List (ℕ × Bool))) :
    satisfazivel f ↔ ∃ w, mob (verificaNaFita f) w = true := …
```

### `TGLExt.ADerivadaNoZeroELocal` · v418 · 37 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADerivadaNoZeroELocal.lean)

> # A derivada no zero é local
>
> Leitura [ONTO]: É a leitura da derivada do zero que opera com a impressão do gerador que
> satisfaz o relógio; toda leitura é local.
>
> O traço do passo da fórmula é `∑ₓ (1 − t)^custo(x)`. O que está provado aqui, para toda fórmula.
>
> 1. ★ `a_derivada_no_zero_e_local`: a derivada em `t = 0` é menos a soma, cláusula a cláusula, do volume que a
>    cláusula proíbe; cada parcela é função de uma cláusula só (`Cube418.volume`: produto, letra a letra, do
>    número de faces que a cláusula deixa).
> 2. `momento φ j = ∑ₓ C(custo(x), j)` e ★ `o_momento_e_local`: o momento de ordem `j` é a soma, sobre as escolhas
>    de `j` cláusulas, do volume da cláusula que as junta. `as_parcelas_da_ordem`: são `C(m, j)` parcelas.
> 3. ★ `o_traco_e_o_polinomio_dos_momentos`: `∑ₓ (1 − t)^custo(x) = ∑ⱼ (−t)ʲ · momento j`, com `j ≤ m`: o momento
>    de ordem `j` é o coeficiente de ordem `j` em zero (a derivada de ordem `j` dividida por `j!`, com o sinal).
>    `a_leitura_no_passo`: o mesmo em `t = β`.
> 4. ★ `a_parcial_e_os_nomes_mais_o_resto`: a soma alternada dos momentos até a ordem `J` é o número de Nomes
>    mais `(−1)ᴶ` vezes um resto não negativo. Daí `a_parcial_impar_fica_abaixo`, `a_parcial_par_fica_acima`,
>    `na_ordem_m_a_parcial_e_exata`.
> 5. **A regra de parada pelas ordens.** `para`: ordem ímpar com parcial positiva (V), ordem par com parcial não
>    positiva (F), ou ordem `m`. `corteDasOrdens` é a primeira ordem em que se para. ★ `tetelestai_das_ordens`:
>    para até a ordem `m` e responde certo. `abaixo_de_um_a_primeira_ordem_decide`: se a derivada no zero,
>    normalizada, é menor que um, o corte vem na ordem um e a resposta é V.
> 6. ★ PAREDE `a_primeira_ordem_nao_decide`: duas fórmulas com a mesma derivada no zero, uma com Nome e a outra
>    sem. `o_custo_da_ordem`: a ordem `j` tem `C(m, j)` parcelas; todas as ordens juntas, `2ᵐ`.
>
> O que NÃO está aqui: cota inferior do número de ordens necessárias para toda fórmula (só está provado que a
> primeira não basta e que `m` bastam); máquina com relógio de fita. `AFronteira` segue [OPEN].

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_derivada_no_zero_e_local` (proof elided · prova elidida)

> ★ **A DERIVADA NO ZERO É LOCAL.** A derivada do traço em zero é menos a soma, por cláusula, do volume
> proibido; cada parcela lê uma cláusula só.

```lean
theorem a_derivada_no_zero_e_local (φ : CNF n) :
    HasDerivAt (fun t : ℝ => ∑ x : Assignment n, (1 - t) ^ custoCNF φ x)
      (-(((φ.map volume).sum : ℕ) : ℝ)) 0 := …
```

**def** `TGLExt.ADerivadaNoZeroELocal.viol`

> Todas as cláusulas da escolha estão violadas em `x`.

```lean
def viol (s : CNF n) (x : Assignment n) : Bool := s.all fun C => !satisfeita C x
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.viol_junta` (proof elided · prova elidida)

```lean
theorem viol_junta (s : CNF n) (x : Assignment n) : viol s x = !satisfeita s.flatten x := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_parcela_e_um_volume` (proof elided · prova elidida)

> A parcela de uma escolha de cláusulas é o volume da cláusula que as junta.

```lean
theorem a_parcela_e_um_volume (s : CNF n) :
    (univ.filter fun x : Assignment n => viol s x = true).card = volume s.flatten := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.escolhe` (proof elided · prova elidida)

> Em cada palavra, `C(custo, j)` conta as escolhas de `j` cláusulas todas violadas.

```lean
theorem escolhe (x : Assignment n) : ∀ (φ : CNF n) (j : ℕ),
    (custoCNF φ x).choose j = (φ.sublistsLen j).countP fun s => viol s x
  | [], 0 => by simp [custoCNF, viol]
  | [], j + 1 => by simp [custoCNF]
  | C :: φ, 0 => by simp [viol]
  | C :: φ, j + 1 => by
    rw [List.sublistsLen_succ_cons, List.countP_append, List.countP_map, custoCNF_cons]
    by_cases h : satisfeita C x = true
    · have e : ((fun s => viol s x) ∘ List.cons C) = fun _ : CNF n => false := …
```

**def** `TGLExt.ADerivadaNoZeroELocal.momento`

> O momento de ordem `j`.

```lean
def momento (φ : CNF n) (j : ℕ) : ℕ := ∑ x : Assignment n, (custoCNF φ x).choose j
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.troca`

```lean
theorem troca {α : Type} (p : α → Assignment n → Bool) : ∀ l : List α,
    (∑ x : Assignment n, l.countP fun s => p s x) =
      (l.map fun s => (univ.filter fun x : Assignment n => p s x = true).card).sum
  | [] => by simp
  | s :: l => by
    simp only [List.countP_cons, Finset.sum_add_distrib, troca p l, List.map_cons, List.sum_cons]
    rw [Finset.card_filter, Nat.add_comm]
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.o_momento_e_local` (proof elided · prova elidida)

> ★ **O MOMENTO É LOCAL.** O momento de ordem `j` é a soma, sobre as escolhas de `j` cláusulas, do volume da
> cláusula que as junta.

```lean
theorem o_momento_e_local (φ : CNF n) (j : ℕ) :
    momento φ j = ((φ.sublistsLen j).map fun s => volume s.flatten).sum := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.as_parcelas_da_ordem` (proof elided · prova elidida)

> São `C(m, j)` parcelas na ordem `j`.

```lean
theorem as_parcelas_da_ordem (φ : CNF n) (j : ℕ) :
    (φ.sublistsLen j).length = φ.length.choose j := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.o_momento_zero` (proof elided · prova elidida)

```lean
theorem o_momento_zero (φ : CNF n) : momento φ 0 = 2 ^ n := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.o_momento_um` (proof elided · prova elidida)

> A primeira ordem é a derivada no zero.

```lean
theorem o_momento_um (φ : CNF n) : momento φ 1 = total φ := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.o_custo_cabe` (proof elided · prova elidida)

```lean
theorem o_custo_cabe (φ : CNF n) (x : Assignment n) : custoCNF φ x ≤ φ.length := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.binomio` (proof elided · prova elidida)

```lean
theorem binomio (t : ℝ) (c m : ℕ) (h : c ≤ m) :
    (1 - t) ^ c = ∑ j ∈ range (m + 1), (-t) ^ j * (c.choose j : ℝ) := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.o_traco_e_o_polinomio_dos_momentos` (proof elided · prova elidida)

> ★ **O TRAÇO É O POLINÔMIO DOS MOMENTOS.**

```lean
theorem o_traco_e_o_polinomio_dos_momentos (φ : CNF n) (t : ℝ) :
    (∑ x : Assignment n, (1 - t) ^ custoCNF φ x) =
      ∑ j ∈ range (φ.length + 1), (-t) ^ j * (momento φ j : ℝ) := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_leitura_no_passo` (proof elided · prova elidida)

> A leitura no passo `1 − β` é o mesmo polinômio, em `t = β`.

```lean
theorem a_leitura_no_passo (φ : CNF n) (β : ℝ) (k : ℕ) (hk : k = 1) :
    AMargemEOAcoplamento.feixe φ (1 - β) k =
      ∑ j ∈ range (φ.length + 1), (-β) ^ j * (momento φ j : ℝ) := …
```

**def** `TGLExt.ADerivadaNoZeroELocal.nomes`

> O número de Nomes.

```lean
def nomes (φ : CNF n) : ℕ := ∑ x : Assignment n, if custoCNF φ x = 0 then 1 else 0
```

**def** `TGLExt.ADerivadaNoZeroELocal.resto`

> O resto da ordem `J`.

```lean
def resto (φ : CNF n) (J : ℕ) : ℕ :=
  ∑ x : Assignment n, if custoCNF φ x = 0 then 0 else (custoCNF φ x - 1).choose J
```

**def** `TGLExt.ADerivadaNoZeroELocal.parcial`

> A soma alternada dos momentos até a ordem `J`.

```lean
def parcial (φ : CNF n) (J : ℕ) : ℤ := ∑ j ∈ range (J + 1), (-1 : ℤ) ^ j * (momento φ j : ℤ)
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.alterna`

```lean
theorem alterna (d : ℕ) : ∀ J : ℕ,
    (∑ j ∈ range (J + 1), (-1 : ℤ) ^ j * ((d + 1).choose j : ℤ)) = (-1) ^ J * (d.choose J : ℤ)
  | 0 => by simp
  | J + 1 => by
    rw [Finset.sum_range_succ, alterna d J, Nat.choose_succ_succ]
    push_cast
    ring
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.alterna_zero` (proof elided · prova elidida)

```lean
theorem alterna_zero (J : ℕ) :
    (∑ j ∈ range (J + 1), (-1 : ℤ) ^ j * ((0 : ℕ).choose j : ℤ)) = 1 := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_parcial_e_os_nomes_mais_o_resto` (proof elided · prova elidida)

> ★ **A PARCIAL É OS NOMES MAIS O RESTO.**

```lean
theorem a_parcial_e_os_nomes_mais_o_resto (φ : CNF n) (J : ℕ) :
    parcial φ J = (nomes φ : ℤ) + (-1) ^ J * (resto φ J : ℤ) := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_parcial_impar_fica_abaixo` (proof elided · prova elidida)

```lean
theorem a_parcial_impar_fica_abaixo (φ : CNF n) (J : ℕ) (h : Odd J) :
    parcial φ J ≤ (nomes φ : ℤ) := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_parcial_par_fica_acima` (proof elided · prova elidida)

```lean
theorem a_parcial_par_fica_acima (φ : CNF n) (J : ℕ) (h : Even J) :
    (nomes φ : ℤ) ≤ parcial φ J := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.na_ordem_m_o_resto_e_zero` (proof elided · prova elidida)

```lean
theorem na_ordem_m_o_resto_e_zero (φ : CNF n) : resto φ φ.length = 0 := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.na_ordem_m_a_parcial_e_exata` (proof elided · prova elidida)

> Na ordem `m` a parcial é exatamente o número de Nomes.

```lean
theorem na_ordem_m_a_parcial_e_exata (φ : CNF n) : parcial φ φ.length = (nomes φ : ℤ) := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.ha_nome_sse_nomes` (proof elided · prova elidida)

```lean
theorem ha_nome_sse_nomes (φ : CNF n) : SAT φ ↔ 0 < nomes φ := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.as_ordens_ate_m_decidem` (proof elided · prova elidida)

> As ordens até `m`, lidas localmente, decidem.

```lean
theorem as_ordens_ate_m_decidem (φ : CNF n) : SAT φ ↔ 0 < parcial φ φ.length := …
```

**def** `TGLExt.ADerivadaNoZeroELocal.para`

> **A REGRA DE PARADA PELAS ORDENS.** Para-se na ordem ímpar de parcial positiva, na ordem par de parcial não
> positiva, ou na ordem `m`.

```lean
def para (φ : CNF n) (J : ℕ) : Prop :=
  (Odd J ∧ 0 < parcial φ J) ∨ (Even J ∧ parcial φ J ≤ 0) ∨ J = φ.length
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.para_em_m` (proof elided · prova elidida)

```lean
theorem para_em_m (φ : CNF n) : ∃ J, para φ J := …
```

**def** `TGLExt.ADerivadaNoZeroELocal.corteDasOrdens`

> A primeira ordem em que se para.

```lean
noncomputable def corteDasOrdens (φ : CNF n) : ℕ := Nat.find (para_em_m φ)
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.o_corte_das_ordens_cabe_em_m` (proof elided · prova elidida)

```lean
theorem o_corte_das_ordens_cabe_em_m (φ : CNF n) : corteDasOrdens φ ≤ φ.length := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.onde_para_responde_certo` (proof elided · prova elidida)

> Onde a regra para, a resposta é a certa.

```lean
theorem onde_para_responde_certo (φ : CNF n) (J : ℕ) (h : para φ J) : SAT φ ↔ 0 < parcial φ J := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.tetelestai_das_ordens` (proof elided · prova elidida)

> ★ **TETELESTAI DAS ORDENS.** A regra para até a ordem `m` e responde certo para toda fórmula.

```lean
theorem tetelestai_das_ordens (φ : CNF n) :
    corteDasOrdens φ ≤ φ.length ∧ (SAT φ ↔ 0 < parcial φ (corteDasOrdens φ)) := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_parcial_um` (proof elided · prova elidida)

```lean
theorem a_parcial_um (φ : CNF n) : parcial φ 1 = (2 : ℤ) ^ n - (total φ : ℤ) := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.abaixo_de_um_a_primeira_ordem_decide` (proof elided · prova elidida)

> Abaixo de um, a primeira ordem decide: o corte vem na ordem um, no máximo, e há Nome.

```lean
theorem abaixo_de_um_a_primeira_ordem_decide (φ : CNF n) (h : total φ < 2 ^ n) :
    corteDasOrdens φ ≤ 1 ∧ SAT φ := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.a_primeira_ordem_nao_decide` (proof elided · prova elidida)

> ★ **PAREDE.** A derivada no zero não decide: duas fórmulas com a mesma derivada no zero (a mesma soma por
> cláusula), uma com Nome e a outra sem.

```lean
theorem a_primeira_ordem_nao_decide :
    total ORelogioDoPareamento.semPar = total ORelogioDoPareamento.comPar ∧
    SAT ORelogioDoPareamento.comPar ∧ ¬ SAT ORelogioDoPareamento.semPar := …
```

**theorem** `TGLExt.ADerivadaNoZeroELocal.o_custo_da_ordem` (proof elided · prova elidida)

> O custo da ordem `j`, em parcelas: `C(m, j) ≤ mʲ`; todas as ordens juntas, `2ᵐ`.

```lean
theorem o_custo_da_ordem (φ : CNF n) :
    (∀ j, (φ.sublistsLen j).length ≤ φ.length ^ j) ∧
    (∑ j ∈ range (φ.length + 1), (φ.sublistsLen j).length) = 2 ^ φ.length := …
```

### `TGLExt.ADiferencaLevaOComutanteNaAlgebra` · v418 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADiferencaLevaOComutanteNaAlgebra.lean)

> # A diferença leva o comutante na álgebra
>
> Décima terceira pedra da rota de Rieffel e van Daele. Com `P` a projeção real sobre
> `Kpar M Ω` e `Q x = -i P (i x)` a projeção sobre `i Kpar M Ω`:
>
> * `Q_mata`: para `a′ ∈ M′` auto-adjunto, `P (i a′ Ω) = 0` (o vetor `a′ Ω` é real-ortogonal
>   a `i K`), isto é, `Q a′ Ω = 0`;
> * `★ a_diferenca_leva_o_comutante_na_algebra`: para `a′ ∈ M′` com `0 ≤ a′ ≤ 1`,
>   `D a′ Ω = (P - Q) a′ Ω = h Ω` com `h ∈ M` contração positiva. Como `D = J T`, isto diz
>   `J T a′ Ω ∈ M Ω`.
>
> O que isto NÃO é: não é ainda `J M J ⊆ M′`, nem constrói `Δ^{it}`. Não conta passos de
> máquina; `AFronteira` segue aberta.

**theorem** `TGLExt.ADiferencaLevaOComutanteNaAlgebra.Q_mata` (proof elided · prova elidida)

> `Q a′ Ω = 0` para `a′ ∈ M′` auto-adjunto.

```lean
theorem Q_mata (M : VonNeumannAlgebra H) (Ω : H) (a : H →L[ℂ] H) (ha : a ∈ M.commutant)
    (hsa : star a = a) :
    (Kpar M.toStarSubalgebra Ω).starProjection (Complex.I • a Ω) = 0 := …
```

**theorem** `TGLExt.ADiferencaLevaOComutanteNaAlgebra.a_diferenca_leva_o_comutante_na_algebra` (proof elided · prova elidida)

> ★ `D a′ Ω = h Ω` com `h ∈ M` contração positiva.

```lean
theorem a_diferenca_leva_o_comutante_na_algebra (M : VonNeumannAlgebra H) (Ω : H)
    (hd : DenseRange (noVetor (comut M) Ω)) (a : H →L[ℂ] H) (ha : a ∈ M.commutant)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    ∃ h ∈ M, star h = h ∧ (∀ y, 0 ≤ (inner ℂ (h y) y).re) ∧ (∀ y, ‖h y‖ ≤ ‖y‖) ∧
      dif (Kpar M.toStarSubalgebra Ω).starProjection (a Ω) = h Ω := …
```

