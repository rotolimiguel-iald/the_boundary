<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v417 -->
# The statements of the kernel · os enunciados do kernel — part 147 of 147 · parte 147 de 147

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_146.md · next · seguinte: — · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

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

