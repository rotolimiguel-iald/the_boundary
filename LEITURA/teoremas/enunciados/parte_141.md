<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v418 -->
# The statements of the kernel · os enunciados do kernel — part 141 of 157 · parte 141 de 157

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_140.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_142.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.CompactCappedPivot` · v417 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CompactCappedPivot.lean)

**def** `GoalPNP.CompactCappedPivot.opposite`

```lean
def opposite (v : Fin n) (c d : Clausula n) : Bool :=
  (hit v true c && !hit v false c && hit v false d && !hit v true d) ||
  (hit v false c && !hit v true c && hit v true d && !hit v false d)
```

**def** `GoalPNP.CompactCappedPivot.resolvent`

```lean
def resolvent (v : Fin n) (c d : Clausula n) := cut v c ++ cut v d
```

**def** `GoalPNP.CompactCappedPivot.taut`

```lean
def taut (c : Clausula n) : Bool := c.any fun l => hit l.var (!l.pos) c
```

**theorem** `GoalPNP.CompactCappedPivot.taut_sound` (proof elided · prova elidida)

```lean
private theorem taut_sound (c : Clausula n) (x : Assignment n) (h : taut c = true) :
    satisfeita c x = true := …
```

**theorem** `GoalPNP.CompactCappedPivot.cut_value` (proof elided · prova elidida)

```lean
private theorem cut_value (v : Fin n) (b : Bool) (c : Clausula n) (x : Assignment n) :
    satisfeita c (Function.update x v b) = (hit v b c || satisfeita (cut v c) x) := …
```

**theorem** `GoalPNP.CompactCappedPivot.two_clause_min` (proof elided · prova elidida)

> Exact unsaturated minimum: the two clauses together can have optimum zero or one.

```lean
theorem two_clause_min (v : Fin n) (c d : Clausula n) (x : Assignment n)
    (h : opposite v c d = true) :
    min (sumCost [.clause c,.clause d] (Function.update x v false))
        (sumCost [.clause c,.clause d] (Function.update x v true)) =
    (Factor.clause (resolvent v c d)).eval x := …
```

**def** `GoalPNP.CompactCappedPivot.compact`

```lean
def compact (v : Fin n) : List (Factor n) → Option (List (Factor n))
  | [.clause c,.clause d] =>
      if opposite v c d then
        let r := resolvent v c d
        some (if taut r then [] else [.clause r])
      else none
  | _ => none
```

**def** `GoalPNP.CompactCappedPivot.uniformArm`

```lean
def uniformArm (v : Fin n) (b : Bool) (bag : List (Factor n)) : Bool :=
  bag.all (fun | .clause c => hit v b c | .table _ _ => false)
```

**theorem** `GoalPNP.CompactCappedPivot.uniform_zero` (proof elided · prova elidida)

```lean
private theorem uniform_zero (v : Fin n) (b : Bool) (bag : List (Factor n)) (x : Assignment n)
    (yes : uniformArm v b bag = true) : sumCost bag (Function.update x v b) = 0 := …
```

**def** `GoalPNP.CompactCappedPivot.pivot`

```lean
def pivot (v : Fin n) (fs : List (Factor n)) :=
  match compact v (active v fs) with
  | some localFactors => localFactors ++ outside v fs
  | none =>
    if uniformArm v false (active v fs) || uniformArm v true (active v fs)
    then outside v fs else CappedFactors.pivot v fs
```

**theorem** `GoalPNP.CompactCappedPivot.append_sum` (proof elided · prova elidida)

```lean
private theorem append_sum (a b : List (Factor n)) (x : Assignment n) :
    sumCost (a ++ b) x = sumCost a x + sumCost b x := …
```

**theorem** `GoalPNP.CompactCappedPivot.compact_exact` (proof elided · prova elidida)

```lean
private theorem compact_exact (v : Fin n) (bag terms : List (Factor n)) (x : Assignment n)
    (ok : compact v bag = some terms) :
    sumCost terms x =
      min (sumCost bag (Function.update x v false)) (sumCost bag (Function.update x v true)) := …
```

**theorem** `GoalPNP.CompactCappedPivot.replace_law` (proof elided · prova elidida)

```lean
private theorem replace_law (v : Fin n) (fs terms : List (Factor n)) (x : Assignment n)
    (m : sumCost terms x = min (sumCost (active v fs) (Function.update x v false))
      (sumCost (active v fs) (Function.update x v true))) :
    score (terms ++ outside v fs) x =
      min (score fs (Function.update x v false)) (score fs (Function.update x v true)) := …
```

**theorem** `GoalPNP.CompactCappedPivot.law` (proof elided · prova elidida)

> The replacement has exactly the general pivot's min-plus law on arbitrary factors.

```lean
theorem law (v : Fin n) (fs : List (Factor n)) (x : Assignment n) :
    score (pivot v fs) x =
      min (score fs (Function.update x v false)) (score fs (Function.update x v true)) := …
```

**theorem** `GoalPNP.CompactCappedPivot.uniform_step` (proof elided · prova elidida)

```lean
theorem uniform_step (v : Fin n) (fs : List (Factor n)) (b : Bool)
    (notPair : compact v (active v fs) = none) (hitAll : uniformArm v b (active v fs) = true) :
    pivot v fs = outside v fs := …
```

**theorem** `GoalPNP.CompactCappedPivot.opposite_step` (proof elided · prova elidida)

> The fast path creates at most one clause and leaves outside factors in place.

```lean
theorem opposite_step (v : Fin n) (fs : List (Factor n)) (c d : Clausula n)
    (bag : active v fs = [.clause c,.clause d]) (h : opposite v c d = true) :
    pivot v fs = (if taut (resolvent v c d) then outside v fs
      else .clause (resolvent v c d) :: outside v fs) := …
```

**def** `GoalPNP.CompactCappedPivot.tableCells`

```lean
def tableCells : List (Factor n) → Nat
  | [] => 0
  | .clause _ :: rest => tableCells rest
  | .table _ t :: rest => t.cells + tableCells rest
```

**theorem** `GoalPNP.CompactCappedPivot.zero_new_tables` (proof elided · prova elidida)

```lean
theorem zero_new_tables (v : Fin n) (fs : List (Factor n)) (c d : Clausula n)
    (bag : active v fs = [.clause c,.clause d]) (h : opposite v c d = true) :
    tableCells (pivot v fs) = tableCells (outside v fs) := …
```

**theorem** `GoalPNP.CompactCappedPivot.resolvent_size` (proof elided · prova elidida)

```lean
theorem resolvent_size (v : Fin n) (c d : Clausula n) :
    (resolvent v c d).length ≤ c.length+d.length := …
```

### `TGLExt.CompactCappedWidth` · v417 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CompactCappedWidth.lean)

**def** `GoalPNP.CompactCappedWidth.triple`

```lean
private def triple (is : List (Fin n)) (v : Fin n) : CNF n :=
  [column is true, column is false, [⟨v, false⟩]]
```

**theorem** `GoalPNP.CompactCappedWidth.keys` (proof elided · prova elidida)

```lean
private theorem keys (is : List (Fin n)) (b : Bool) :
    (Factor.clause (column is b)).keys = is := …
```

**theorem** `GoalPNP.CompactCappedWidth.miss_sign` (proof elided · prova elidida)

```lean
private theorem miss_sign (is : List (Fin n)) (v : Fin n) (b : Bool) :
    hit v (!b) (column is b) = false := …
```

**theorem** `GoalPNP.CompactCappedWidth.triple_cells` (proof elided · prova elidida)

> All three factors are active at the specified pivot. Both choices leave a mixed bag,
> so the compact implementation builds the table over the remaining names.

```lean
theorem triple_cells (is : List (Fin n)) (v : Fin n) (nd : is.Nodup) (hv : v ∈ is) :
    2 ^ (is.length - 1) ≤ firstCells (CompactCappedPivot.pivot v ((triple is v).map Factor.clause)) := …
```

**def** `GoalPNP.CompactCappedWidth.family`

```lean
def family (k : ℕ) : FormulaCrua := CappedFactorWidth.family k ++ [[(0,false)]]
```

**def** `GoalPNP.CompactCappedWidth.rawCol`

```lean
private def rawCol (k : ℕ) (b : Bool) := (List.range (k+1)).map (·,b)
```

**theorem** `GoalPNP.CompactCappedWidth.family_eq` (proof elided · prova elidida)

```lean
private theorem family_eq (k : ℕ) : family k = [rawCol k true, rawCol k false, [(0,false)]] := …
```

**theorem** `GoalPNP.CompactCappedWidth.distinct` (proof elided · prova elidida)

```lean
theorem distinct (k : ℕ) (hk : 0 < k) : (family k).Nodup := …
```

**theorem** `GoalPNP.CompactCappedWidth.residual` (proof elided · prova elidida)

```lean
theorem residual (k : ℕ) : RawEchoGuard.guardResult (family k) = none := …
```

**theorem** `GoalPNP.CompactCappedWidth.tape_length` (proof elided · prova elidida)

```lean
theorem tape_length (k : ℕ) : (codificaSoFormula (family k)).length = (k+1)*(k+2)+6 := …
```

**theorem** `GoalPNP.CompactCappedWidth.raw_cells` (proof elided · prova elidida)

> Leaf cells of the actual first factor on the ordinary unannotated formula tape.

```lean
theorem raw_cells (k : ℕ) :
    2 ^ k ≤ firstCells (CompactCappedPivot.pivot (firstName (family k))
      ((paraCNF (family k)).map Factor.clause)) := …
```

### `TGLExt.ComponentUnitReader` · v417 · 39 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ComponentUnitReader.lean)

**def** `ComponentUnitReader.vars`

```lean
def vars (c : Clause) : Finset Nat := (c.map Prod.fst).toFinset
```

**def** `ComponentUnitReader.varsOf`

```lean
def varsOf (p : FormulaCrua) : Finset Nat := p.toFinset.biUnion vars
```

**def** `ComponentUnitReader.touches`

```lean
def touches (c : Clause) (s : Finset Nat) : Bool := decide (¬Disjoint (vars c) s)
```

**def** `ComponentUnitReader.project`

```lean
def project (p : FormulaCrua) (s : Finset Nat) := p.filter (touches · s)
```

**def** `ComponentUnitReader.expand`

```lean
def expand (p : FormulaCrua) (s : Finset Nat) : Finset Nat := s ∪ varsOf (project p s)
```

**def** `ComponentUnitReader.rounds`

```lean
def rounds (p : FormulaCrua) (s : Finset Nat) : Nat → Finset Nat
  | 0 => s
  | t+1 => let v := expand p s
           if v = s then s else rounds p v t
```

**def** `ComponentUnitReader.component`

```lean
def component (p : FormulaCrua) (z : Nat) : Finset Nat :=
  rounds p {z} (varsOf p).card
```

**def** `ComponentUnitReader.Closed`

```lean
def Closed (p : FormulaCrua) (s : Finset Nat) : Prop :=
  ∀ c ∈ p, touches c s = true → vars c ⊆ s
```

**theorem** `ComponentUnitReader.var_mem` (proof elided · prova elidida)

```lean
private theorem var_mem {c : Clause} {l : Nat × Bool} (hl : l ∈ c) : l.1 ∈ vars c := …
```

**theorem** `ComponentUnitReader.vars_mem` (proof elided · prova elidida)

```lean
private theorem vars_mem {p : FormulaCrua} {c : Clause} (hc : c ∈ p) : vars c ⊆ varsOf p := …
```

**theorem** `ComponentUnitReader.grows` (proof elided · prova elidida)

```lean
private theorem grows (p : FormulaCrua) (s : Finset Nat) : s ⊆ expand p s := …
```

**theorem** `ComponentUnitReader.expand_bounds` (proof elided · prova elidida)

```lean
private theorem expand_bounds {p : FormulaCrua} {s u : Finset Nat} (hs : s ⊆ u)
    (hp : varsOf p ⊆ u) : expand p s ⊆ u := …
```

**theorem** `ComponentUnitReader.fixed_closed` (proof elided · prova elidida)

```lean
theorem fixed_closed {p : FormulaCrua} {s : Finset Nat} (h : expand p s = s) : Closed p s := …
```

**theorem** `ComponentUnitReader.closed_fixed` (proof elided · prova elidida)

```lean
theorem closed_fixed {p : FormulaCrua} {s : Finset Nat} (h : Closed p s) : expand p s = s := …
```

**theorem** `ComponentUnitReader.rounds_closed` (proof elided · prova elidida)

```lean
private theorem rounds_closed (p : FormulaCrua) (u : Finset Nat) (hp : varsOf p ⊆ u)
    (n : Nat) (s : Finset Nat) (hs : s ⊆ u) (hn : u.card ≤ s.card+n) :
    Closed p (rounds p s n) := …
```

**theorem** `ComponentUnitReader.component_closed` (proof elided · prova elidida)

```lean
theorem component_closed (p : FormulaCrua) (z : Nat) : Closed p (component p z) := …
```

**theorem** `ComponentUnitReader.rounds_extend` (proof elided · prova elidida)

```lean
private theorem rounds_extend (p : FormulaCrua) (s : Finset Nat) (n : Nat) : s ⊆ rounds p s n := …
```

**theorem** `ComponentUnitReader.seed_mem` (proof elided · prova elidida)

```lean
theorem seed_mem (p : FormulaCrua) (i : Nat) : i ∈ component p i := …
```

**theorem** `ComponentUnitReader.restrict_model` (proof elided · prova elidida)

```lean
private theorem restrict_model {p : FormulaCrua} {s : Finset Nat} {a : Assignment} (h : models a p) :
    models a (project p s) := …
```

**theorem** `ComponentUnitReader.veto_local` (proof elided · prova elidida)

```lean
theorem veto_local {p : FormulaCrua} (hp : SATcru p) (l : Nat × Bool) {s : Finset Nat}
    (hz : l.1 ∈ s) (cut : Closed p s) :
    SATcru (p ++ veto [l]) ↔ SATcru (project p s ++ veto [l]) := …
```

**def** `ComponentUnitReader.unitReader`

```lean
def unitReader (p : FormulaCrua) (l : Nat × Bool) : Bool :=
  redundant (project p (component p l.1)) [l]
```

**theorem** `ComponentUnitReader.unitReader_correct` (proof elided · prova elidida)

```lean
theorem unitReader_correct {p : FormulaCrua} (hp : SATcru p) (l : Nat × Bool) :
    unitReader p l = redundant p [l] := …
```

**theorem** `ComponentUnitReader.stays` (proof elided · prova elidida)

```lean
private theorem stays {p : FormulaCrua} {s t : Finset Nat} (h : s ⊆ t) (ht : Closed p t) :
    expand p s ⊆ t := …
```

**theorem** `ComponentUnitReader.rounds_stay` (proof elided · prova elidida)

```lean
private theorem rounds_stay {p : FormulaCrua} {t : Finset Nat} (ht : Closed p t)
    (n : Nat) {s : Finset Nat} (hs : s ⊆ t) : rounds p s n ⊆ t := …
```

**theorem** `ComponentUnitReader.component_least` (proof elided · prova elidida)

```lean
theorem component_least {p : FormulaCrua} {z : Nat} {t : Finset Nat}
    (ht : Closed p t) (hz : z ∈ t) : component p z ⊆ t := …
```

**abbrev** `ComponentUnitReader.seed`

```lean
private abbrev seed : Nat × Bool := (0,true)
```

**abbrev** `ComponentUnitReader.cutSet`

```lean
private abbrev cutSet : Finset Nat := {0,1}
```

**abbrev** `ComponentUnitReader.base`

```lean
private abbrev base : FormulaCrua := [[seed,(1,false)],[seed,(1,true)]]
```

**def** `ComponentUnitReader.prefixAt`

```lean
private def prefixAt (k : Nat) := pruneFrom [] (GuardedPruningCost.stream k)
```

**def** `ComponentUnitReader.fresh`

```lean
private def fresh (k : Nat) : Clause := [(2*k+2,true),(2*k+3,true)]
```

**theorem** `ComponentUnitReader.pref_zero` (proof elided · prova elidida)

```lean
private theorem pref_zero : prefixAt 0 = base := …
```

**theorem** `ComponentUnitReader.pref_succ` (proof elided · prova elidida)

```lean
private theorem pref_succ (k : Nat) : prefixAt (k+1) = fresh k :: prefixAt k := …
```

**theorem** `ComponentUnitReader.freshMiss` (proof elided · prova elidida)

```lean
private theorem freshMiss (k : Nat) : touches (fresh k) cutSet = false := …
```

**theorem** `ComponentUnitReader.pref_cut` (proof elided · prova elidida)

```lean
private theorem pref_cut (k : Nat) : Closed (prefixAt k) cutSet := …
```

**theorem** `ComponentUnitReader.anchor_mem` (proof elided · prova elidida)

```lean
private theorem anchor_mem (k : Nat) : [seed,(1,true)] ∈ prefixAt k := …
```

**theorem** `ComponentUnitReader.pref_component` (proof elided · prova elidida)

```lean
private theorem pref_component (k : Nat) : component (prefixAt k) 0 = cutSet := …
```

**theorem** `ComponentUnitReader.projected_family` (proof elided · prova elidida)

```lean
theorem projected_family (k : Nat) :
    project (pruneFrom [] (GuardedPruningCost.stream k))
      (component (pruneFrom [] (GuardedPruningCost.stream k)) 0) =
      [[(0,true),(1,false)],[(0,true),(1,true)]] := …
```

**theorem** `ComponentUnitReader.projected_family_checks` (proof elided · prova elidida)

> Checks in the expensive final query, after the incidence projection has been computed.

```lean
theorem projected_family_checks (k : Nat) :
    GuardedPruningCost.clauseChecks
      (project (pruneFrom [] (GuardedPruningCost.stream k))
        (component (pruneFrom [] (GuardedPruningCost.stream k)) 0)) [(0,true)] = 10 := …
```

**theorem** `ComponentUnitReader.project_guarded` (proof elided · prova elidida)

> Every guarded clause meets the distinguished variable even before closure.

```lean
theorem project_guarded (p : FormulaCrua) :
    project (GuardedUnit.guarded p) (component (GuardedUnit.guarded p) 0) =
      GuardedUnit.guarded p := …
```

### `TGLExt.CompressionRetainsAssignment` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CompressionRetainsAssignment.lean)

**def** `GoalPNP.CompressionRetainsAssignment.unitClause`

```lean
def unitClause (i : Fin n) (b : Bool) : Clausula n := [⟨i,b⟩]
```

**def** `GoalPNP.CompressionRetainsAssignment.cube`

```lean
def cube (a : Fin n → Bool) : CNF n := List.ofFn (fun i => unitClause i (a i))
```

**theorem** `GoalPNP.CompressionRetainsAssignment.reads` (proof elided · prova elidida)

```lean
private theorem reads (a : Fin n → Bool) (i : Fin n) (b : Bool) :
    satisfeita (unitClause i b) a = true ↔ a i = b := …
```

**theorem** `GoalPNP.CompressionRetainsAssignment.model_cube` (proof elided · prova elidida)

```lean
theorem model_cube (a x : Fin n → Bool) :
    (∀ C ∈ cube a, satisfeita C x = true) ↔ x = a := …
```

**theorem** `GoalPNP.CompressionRetainsAssignment.append_unit` (proof elided · prova elidida)

```lean
theorem append_unit (a : Fin n → Bool) (i : Fin n) (b : Bool) :
    SAT (cube a ++ [unitClause i b]) ↔ a i = b := …
```

**theorem** `GoalPNP.CompressionRetainsAssignment.distinguishes_posts` (proof elided · prova elidida)

> An online summary that can answer just one more unit clause already identifies
> every completely specified assignment. The encoding and update rule are arbitrary.

```lean
theorem distinguishes_posts {S : Type} (save : CNF n → S) (read : S → Fin n → Bool → Bool)
    (correct : ∀ p i b, read (save p) i b = true ↔ SAT (p ++ [unitClause i b])) :
    Function.Injective (fun a => save (cube a)) := …
```

**theorem** `GoalPNP.CompressionRetainsAssignment.number_of_posts` (proof elided · prova elidida)

```lean
theorem number_of_posts {S : Type} [Fintype S] (save : CNF n → S)
    (read : S → Fin n → Bool → Bool)
    (correct : ∀ p i b, read (save p) i b = true ↔ SAT (p ++ [unitClause i b])) :
    2^n ≤ Fintype.card S := …
```

### `TGLExt.ConditionalPrefixReader` · v417 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConditionalPrefixReader.lean)

**def** `GoalPNP.ConditionalPrefixReader.allowed`

```lean
def allowed : Option Bool → Bool → Bool
  | none, _ => true
  | some v, b => v == b
```

**def** `GoalPNP.ConditionalPrefixReader.viable`

```lean
def viable (p : FormulaCrua) (bits : List Bool) : Bool :=
  p.all fun c => c.any fun l => allowed bits[l.1]? l.2
```

**theorem** `GoalPNP.ConditionalPrefixReader.denied` (proof elided · prova elidida)

```lean
private theorem denied (v : Option Bool) (b : Bool) :
    allowed v b = false ↔ v = some (!b) := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.refused_iff` (proof elided · prova elidida)

```lean
theorem refused_iff (p : FormulaCrua) (bits : List Bool) :
    viable p bits = false ↔ ∃ c ∈ p, ∀ l ∈ c, bits[l.1]? = some (!l.2) := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.allowed_prefix` (proof elided · prova elidida)

```lean
private theorem allowed_prefix {bits ext : List Bool} {i : ℕ} {b : Bool}
    (ok : allowed ((bits ++ ext)[i]?) b = true) : allowed (bits[i]?) b = true := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.viable_prefix` (proof elided · prova elidida)

```lean
theorem viable_prefix (p : FormulaCrua) (bits ext : List Bool) :
    viable p (bits ++ ext) = true → viable p bits = true := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.full_read` (proof elided · prova elidida)

```lean
private theorem full_read (p : FormulaCrua) (bits : List Bool) (full : nomesDaFita p ≤ bits.length) :
    viable p bits = verificaNaFita p bits := …
```

**def** `GoalPNP.ConditionalPrefixReader.rail`

> Positive-only encoding. Both rails are on when the variable is still free.
> The encoded formula is independent of the current branch.

```lean
def rail (l : ℕ × Bool) : ℕ × Bool := (2*l.1 + (if l.2 then 1 else 0), true)
```

**def** `GoalPNP.ConditionalPrefixReader.railFormula`

```lean
def railFormula (p : FormulaCrua) : FormulaCrua := p.map (List.map rail)
```

**def** `GoalPNP.ConditionalPrefixReader.firstMark`

```lean
def firstMark : Simbolo → Simbolo
  | .litF => .litT
  | s => s
```

**def** `GoalPNP.ConditionalPrefixReader.extraMark`

```lean
def extraMark : Simbolo → Option Simbolo
  | .tick | .litT => some .tick
  | _ => none
```

**abbrev** `GoalPNP.ConditionalPrefixReader.image`

```lean
private abbrev image := GoalPNP.PairRewrite.image firstMark extraMark
```

**theorem** `GoalPNP.ConditionalPrefixReader.double_ticks` (proof elided · prova elidida)

```lean
private theorem double_ticks (k : ℕ) :
    (List.replicate k Simbolo.tick).flatMap image = List.replicate (2*k) Simbolo.tick := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.encode_literal` (proof elided · prova elidida)

```lean
private theorem encode_literal (l : ℕ × Bool) :
    (codificaLiteral l).flatMap image = codificaLiteral (rail l) := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.encode_clause` (proof elided · prova elidida)

```lean
private theorem encode_clause (c : List (ℕ × Bool)) :
    (codificaClausula c).flatMap image = codificaClausula (c.map rail) := …
```

**def** `GoalPNP.ConditionalPrefixReader.compile_formula`

> Physical one-time rail compilation on the exact canonical frontier input.

```lean
def compile_formula (p : FormulaCrua) :
    Turing.TM2OutputsInTime (GoalPNP.PairRewrite.machine firstMark extraMark)
      (codificaSoFormula p) (some (codificaSoFormula (railFormula p)))
      (2*(codificaSoFormula p).length + 2) := …
```

**def** `GoalPNP.ConditionalPrefixReader.railBits`

```lean
def railBits (n : ℕ) (bits : List Bool) : List Bool :=
  List.ofFn (fun j : Fin (2*n) => allowed bits[j.val/2]? (j.val%2 == 1))
```

**theorem** `GoalPNP.ConditionalPrefixReader.rail_read` (proof elided · prova elidida)

```lean
private theorem rail_read (n : ℕ) (bits : List Bool) (l : ℕ × Bool) (hl : l.1 < n) :
    ((railBits n bits)[(rail l).1]? == some (rail l).2) = allowed bits[l.1]? l.2 := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.same_scan` (proof elided · prova elidida)

```lean
theorem same_scan (p : FormulaCrua) (bits : List Bool) :
    verificaNaFita (railFormula p) (railBits (nomesDaFita p) bits) = viable p bits := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.literal_size` (proof elided · prova elidida)

```lean
private theorem literal_size (c : List (ℕ × Bool)) :
    ((c.map rail).flatMap codificaLiteral).length ≤ 2*(c.flatMap codificaLiteral).length := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.clauses_size` (proof elided · prova elidida)

```lean
private theorem clauses_size (p : FormulaCrua) :
    ((railFormula p).flatMap codificaClausula).length ≤ 2*(p.flatMap codificaClausula).length := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.tm2_guard` (proof elided · prova elidida)

> One prepared guard input, including the complete witness and a clean one-bit output.

```lean
theorem tm2_guard (p : FormulaCrua) (bits : List Bool) :
    Nonempty (Turing.TM2OutputsInTime aMaquinaTM2
      (codificaEntrada (railFormula p, railBits (nomesDaFita p) bits))
      (some [viable p bits]) (80*(codificaSoFormula p).length + 5)) := …
```

**def** `GoalPNP.ConditionalPrefixReader.walk`

> The guard runs before either child. The second component counts every guard invocation,
> including the final node. A successful left branch short-circuits the right branch.

```lean
def walk (p : FormulaCrua) (bits : List Bool) : ℕ → Bool × ℕ
  | 0 => (viable p bits,1)
  | n+1 => if viable p bits then
      let left := walk p (bits ++ [false]) n
      if left.1 then (true,left.2+1) else
        let right := walk p (bits ++ [true]) n
        (right.1,left.2+right.2+1)
    else (false,1)
```

**theorem** `GoalPNP.ConditionalPrefixReader.pruned_at_node` (proof elided · prova elidida)

```lean
theorem pruned_at_node (p : FormulaCrua) (bits : List Bool) (n : ℕ)
    (bad : ∃ c ∈ p, ∀ l ∈ c, bits[l.1]? = some (!l.2)) : walk p bits n = (false,1) := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.walk_spec` (proof elided · prova elidida)

```lean
theorem walk_spec (p : FormulaCrua) (bits : List Bool) (n : ℕ) :
    (walk p bits n).1 = true ↔ ∃ t : List Bool, t.length = n ∧ viable p (bits++t) = true := …
```

**theorem** `GoalPNP.ConditionalPrefixReader.root_exact` (proof elided · prova elidida)

```lean
theorem root_exact (p : FormulaCrua) : (walk p [] (nomesDaFita p)).1 = true ↔ SATcru p := …
```

### `TGLExt.ContradictionCertificate` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContradictionCertificate.lean)

> # O observador no ponto de contradição — certificado explícito de UNSAT
>
> A leitura negativa não pode ser o silêncio de uma busca que ainda não terminou.
> Ela precisa trazer uma prova: nenhuma atribuição tem custo zero. O certificado
> é esse objeto de prova; sua existência não é afirmada nem produzida por este
> módulo. A produção polinomial desse objeto é a dívida computacional restante.

**structure** `TGLExt.ContradictionCertificate.ContradictionCertificate`

> Um observador inscrito no ponto de contradição: toda atribuição falha.

```lean
structure ContradictionCertificate {n : ℕ} (φ : CNF n) where
  /-- A refutação cobre toda a fronteira; não é uma busca inconclusa. -/
  no_zero_cost : ∀ x : Fin n → Bool, custoCNF φ x ≠ 0
```

**theorem** `TGLExt.ContradictionCertificate.certificate_gives_unsat` (proof elided · prova elidida)

> O certificado produz a leitura negativa: a fórmula não tem solução.

```lean
theorem certificate_gives_unsat {n : ℕ} {φ : CNF n}
    (C : ContradictionCertificate φ) : ¬ SAT φ := …
```

**theorem** `TGLExt.ContradictionCertificate.certificate_of_unsat` (proof elided · prova elidida)

> Reciprocamente, a não satisfatibilidade fornece a refutação ponto a ponto.

```lean
theorem certificate_of_unsat {n : ℕ} {φ : CNF n}
    (h : ¬ SAT φ) : ContradictionCertificate φ := …
```

**theorem** `TGLExt.ContradictionCertificate.certificate_iff_unsat` (proof elided · prova elidida)

> A leitura negativa e o certificado são logicamente equivalentes.

```lean
theorem certificate_iff_unsat {n : ℕ} (φ : CNF n) :
    Nonempty (ContradictionCertificate φ) ↔ ¬ SAT φ := …
```

### `TGLExt.CookLevinMachineBridge` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CookLevinMachineBridge.lean)

**def** `GoalPNP.CookLevinMachineBridge.tick`

```lean
private def tick (M : FinTM2) (q : Option M.Cfg) := q.bind M.step
```

**theorem** `GoalPNP.CookLevinMachineBridge.afterStop` (proof elided · prova elidida)

```lean
private theorem afterStop (M : FinTM2) (n : ℕ) : (tick M)^[n] none = none := …
```

**theorem** `GoalPNP.CookLevinMachineBridge.compareStops` (proof elided · prova elidida)

```lean
private theorem compareStops (M : FinTM2) {i x y : M.Cfg} {s t : ℕ} (hle : s ≤ t)
    (hx : (tick M)^[s] (some i) = some x) (hstop : M.step x = none)
    (hy : (tick M)^[t] (some i) = some y) : x = y := …
```

**theorem** `GoalPNP.CookLevinMachineBridge.output_unique` (proof elided · prova elidida)

```lean
theorem output_unique (M : FinTM2) {i : List (M.Γ M.k₀)} {x y : List (M.Γ M.k₁)}
    {s t : ℕ} (hx : TM2OutputsInTime M i (some x) s) (hy : TM2OutputsInTime M i (some y) t) :
    x = y := …
```

**def** `GoalPNP.CookLevinMachineBridge.boundedLanguage`

> Recognition on raw words, with the exact input and clean one-symbol output convention
> of the Mathlib verifier. The certificate has length budget p and the machine has time q.

```lean
def boundedLanguage {Γ : Type} (D : TM2ComputableAux Γ Bool) (p q : Polynomial ℕ)
    (sep : Γ) (bit : Bool → Γ) (input : List Γ) : Prop :=
  ∃ w : List Bool, w.length ≤ p.eval input.length ∧
    let raw := input ++ [sep] ++ w.map bit
    Nonempty (TM2OutputsInTime D.tm (raw.map D.inputAlphabet.invFun)
      (some [D.outputAlphabet.invFun true]) (q.eval raw.length))
```

**theorem** `GoalPNP.CookLevinMachineBridge.encoded_language` (proof elided · prova elidida)

> The abstract problem depends only on the input word presented to the verifier.

```lean
theorem encoded_language {α Γ : Type} {ea : α → List Γ} {sep : Γ} {bit : Bool → Γ}
    {A : α → Prop} {V : α × List Bool → Bool} (p : Polynomial ℕ)
    (D : TM2ComputableInPolyTime (juntaNaFita ea sep bit) (fun b : Bool => [b]) V)
    (spec : ∀ a, A a ↔ ∃ w : List Bool, w.length ≤ p.eval (ea a).length ∧ V (a, w) = true)
    (a : α) : A a ↔ boundedLanguage D.toTM2ComputableAux p D.time sep bit (ea a) := …
```

**def** `GoalPNP.CookLevinMachineBridge.BoundedTableauConstruction`

> The substantive bounded-tableau premise, formulated entirely for raw words.
> For each fixed machine and polynomials it requires an actual polynomial-time CNF writer,
> and equivalence with an accepting bounded computation on every raw input.

```lean
def BoundedTableauConstruction : Prop :=
  ∀ (Γ : Type) (D : TM2ComputableAux Γ Bool) (p q : Polynomial ℕ) (sep : Γ) (bit : Bool → Γ),
    ∃ g : List Γ → FormulaCrua,
      Nonempty (TM2ComputableInPolyTime id codificaFormula g) ∧
      ∀ input, boundedLanguage D p q sep bit input ↔ SATcru (g input)
```

**def** `GoalPNP.CookLevinMachineBridge.restrictInput`

> A raw-word machine already has the required input when the encoding is ea.

```lean
def restrictInput {α β Γ Δ : Type} (ea : α → List Γ) {eb : β → List Δ} {g : List Γ → β}
    (M : TM2ComputableInPolyTime id eb g) : TM2ComputableInPolyTime ea eb (fun a => g (ea a)) :=
  { M with outputsFun := fun a => M.outputsFun (ea a) }
```

**theorem** `GoalPNP.CookLevinMachineBridge.cookLevin_of_boundedTableau` (proof elided · prova elidida)

```lean
theorem cookLevin_of_boundedTableau (tableau : BoundedTableauConstruction) : CookLevin := …
```

### `TGLExt.DominanceFallback` · v417 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DominanceFallback.lean)

**def** `GoalPNP.DominanceFallback.rawRow`

> The tails all use the names 1 through k. Polarity at zero is independent.

```lean
def rawRow (k : ℕ) (head tail : Bool) : List (ℕ × Bool) :=
  (0,head) :: (List.range k).map (fun i => (i+1,tail))
```

**def** `GoalPNP.DominanceFallback.family`

```lean
def family (k : ℕ) : FormulaCrua :=
  [rawRow k true true, rawRow k false false, rawRow k true false]
```

**theorem** `GoalPNP.DominanceFallback.optimistic` (proof elided · prova elidida)

```lean
private theorem optimistic (k : ℕ) (pos : 0 < k) (b h t : Bool) :
    (rawRow k h t).any (lowerLit b) = true := …
```

**theorem** `GoalPNP.DominanceFallback.actual` (proof elided · prova elidida)

```lean
private theorem actual (k : ℕ) (pos : 0 < k) (b h t : Bool) :
    (rawRow k h t).any (upperLit b) = ((b == h) || t) := …
```

**theorem** `GoalPNP.DominanceFallback.sample_miss` (proof elided · prova elidida)

```lean
theorem sample_miss (k : ℕ) (pos : 0 < k) : sample (family k) = none := …
```

**def** `GoalPNP.DominanceFallback.row`

```lean
private def row (v : Fin n) (js : List (Fin n)) (h t : Bool) : Clausula n :=
  ⟨v,h⟩ :: column js t
```

**theorem** `GoalPNP.DominanceFallback.row_hit` (proof elided · prova elidida)

```lean
private theorem row_hit (v : Fin n) (js : List (Fin n)) (fresh : v ∉ js) (b h t : Bool) :
    hit v b (row v js h t) = (h == b) := …
```

**theorem** `GoalPNP.DominanceFallback.row_keeps_tail` (proof elided · prova elidida)

```lean
private theorem row_keeps_tail (v : Fin n) (js : List (Fin n)) (fresh : v ∉ js)
    (nonempty : js ≠ []) (h t : Bool) : (cut v (row v js h t)).isEmpty = false := …
```

**def** `GoalPNP.DominanceFallback.rows`

```lean
private def rows (v : Fin n) (js : List (Fin n)) : CNF n :=
  [row v js true true, row v js false false, row v js true false]
```

**theorem** `GoalPNP.DominanceFallback.typed_cells` (proof elided · prova elidida)

```lean
private theorem typed_cells (v : Fin n) (js : List (Fin n)) (fresh : v ∉ js)
    (nonempty : js ≠ []) (nd : js.Nodup) :
    2 ^ js.length ≤ firstCells (UnitDominance.pivot v ((rows v js).map Factor.clause)) := …
```

**theorem** `GoalPNP.DominanceFallback.first_table` (proof elided · prova elidida)

```lean
theorem first_table (k : ℕ) (pos : 0 < k) :
    2 ^ k ≤ firstCells (UnitDominance.pivot (firstName (family k))
      ((paraCNF (family k)).map Factor.clause)) := …
```

**theorem** `GoalPNP.DominanceFallback.tape_size` (proof elided · prova elidida)

```lean
theorem tape_size (k : ℕ) :
    2 * (codificaSoFormula (family k)).length = 3*(k+1)*(k+2)+10 := …
```

**theorem** `GoalPNP.DominanceFallback.no_polynomial_on_misses` (proof elided · prova elidida)

> No polynomial bounds even the first table of the fallback on all scan misses.

```lean
theorem no_polynomial_on_misses :
    ¬ ∃ q : Polynomial ℕ, ∀ p : FormulaCrua, sample p = none →
      firstCells (UnitDominance.pivot (firstName p) ((paraCNF p).map Factor.clause)) ≤
        q.eval (codificaSoFormula p).length := …
```

### `TGLExt.DominanceReader` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DominanceReader.lean)

**def** `GoalPNP.DominanceReader.fullDigit`

```lean
def fullDigit (p : FormulaCrua) : Fin 5 :=
  CappedPeakReturn.digit (FactorPeakReader.costWith UnitDominance.pivot (paraCNF p))
```

**theorem** `GoalPNP.DominanceReader.full_correct` (proof elided · prova elidida)

```lean
theorem full_correct (p : FormulaCrua) : fullDigit p = FactorPeakReader.digit p := …
```

**def** `GoalPNP.DominanceReader.reader`

> Compute the fallback only when the first scan cannot certify a digit.

```lean
def reader (p : FormulaCrua) : Fin 5 :=
  match ProjectedDigitBounds.sample p with
  | some d => d
  | none => fullDigit p
```

**theorem** `GoalPNP.DominanceReader.read_hit` (proof elided · prova elidida)

```lean
theorem read_hit (p : FormulaCrua) (d : Fin 5) (h : ProjectedDigitBounds.sample p = some d) :
    reader p = d := …
```

**theorem** `GoalPNP.DominanceReader.read_miss` (proof elided · prova elidida)

```lean
theorem read_miss (p : FormulaCrua) (h : ProjectedDigitBounds.sample p = none) :
    reader p = fullDigit p := …
```

**theorem** `GoalPNP.DominanceReader.reader_correct` (proof elided · prova elidida)

```lean
theorem reader_correct (p : FormulaCrua) : reader p = FactorPeakReader.digit p := …
```

**theorem** `GoalPNP.DominanceReader.output` (proof elided · prova elidida)

```lean
theorem output (c : TGLCoupling) (p : FormulaCrua) :
    |((reader p).val : ℝ)/4 - AttractorPeakTape.rawPeak c p| < 1/6 ∧
      AttractorPeakTape.digitBit (reader p) = decideSAT p := …
```

### `TGLExt.EchoResidual` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EchoResidual.lean)

**theorem** `GoalPNP.EchoResidual.reduction` (proof elided · prova elidida)

> Every input reduces to a formula with nonempty clauses and a negative unit.
> The output bit is preserved and the bound counts letters in the encoding.

```lean
theorem reduction (p : FormulaCrua) :
    let q := …
```

**theorem** `GoalPNP.EchoResidual.continuation` (proof elided · prova elidida)

> Both tests in the physical guard request continuation on every reduced input.

```lean
theorem continuation (p : FormulaCrua) :
    RawEchoGuard.guardResult (guarded p ++ veto [guardLit]) = none := …
```

### `TGLExt.EchoResidualTM2` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EchoResidualTM2.lean)

**def** `GoalPNP.EchoResidualTM2.prependUnit`

```lean
def prependUnit (p : FormulaCrua) : FormulaCrua := [(0,false)] :: p
```

**def** `GoalPNP.EchoResidualTM2.reduce`

```lean
def reduce (p : FormulaCrua) : FormulaCrua := prependUnit (guarded p)
```

**def** `GoalPNP.EchoResidualTM2.prefixMachine`

> Input and output are the same stack. One TM2 statement prepends the two symbols.

```lean
def prefixMachine : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ := fun _ => Simbolo
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  σ := Unit
  initialState := ()
  Λ := Unit
  main := ()
  m _ := .push () (fun _ => .fimC) (.push () (fun _ => .litF) .halt)
```

**def** `GoalPNP.EchoResidualTM2.prefixRun`

```lean
def prefixRun (w : List Simbolo) :
    TM2OutputsInTime prefixMachine w (some (.litF :: .fimC :: w)) 1 := by
  refine ⟨⟨1,?_⟩,le_rfl⟩
  change some (TM2.stepAux (prefixMachine.m ()) () (initList prefixMachine w).stk) =
    some (haltList prefixMachine (.litF :: .fimC :: w))
  apply congrArg some
  apply (TM2.Cfg.mk.injEq ..).mpr
  refine ⟨rfl, rfl, funext ?_⟩
  intro k
  cases k
  rfl
```

**def** `GoalPNP.EchoResidualTM2.prefixWriter`

```lean
noncomputable def prefixWriter :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula prependUnit where
  tm := prefixMachine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun := by
    intro p
    change TM2OutputsInTime prefixMachine ((codificaSoFormula p).map id)
      (some ((Simbolo.litF :: .fimC :: codificaSoFormula p).map id)) _
    simp only [List.map_id_fun, Polynomial.eval_one]
    exact prefixRun (codificaSoFormula p)
```

**def** `GoalPNP.EchoResidualTM2.reductionOnTape`

```lean
noncomputable def reductionOnTape :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula reduce :=
  Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch guardOnTape prefixWriter)
```

**theorem** `GoalPNP.EchoResidualTM2.reduction_spec` (proof elided · prova elidida)

```lean
theorem reduction_spec (p : FormulaCrua) :
    ([] : Clause) ∉ reduce p ∧ [(0,false)] ∈ reduce p ∧
      decideSAT (reduce p) = decideSAT p ∧
      (codificaSoFormula (reduce p)).length ≤ 2 * (codificaSoFormula p).length + 2 := …
```

**theorem** `GoalPNP.EchoResidualTM2.guard_defers` (proof elided · prova elidida)

```lean
theorem guard_defers (p : FormulaCrua) : RawEchoGuard.guardResult (reduce p) = none := …
```

**abbrev** `GoalPNP.EchoResidualTM2.Residual`

> A promised reader receives only the formula tape and proves its running
> time on every formula the guard sends to its continuation.

```lean
abbrev Residual := {p : FormulaCrua // RawEchoGuard.guardResult p = none}
```

**def** `GoalPNP.EchoResidualTM2.residualTape`

```lean
def residualTape (q : Residual) := codificaSoFormula q.val
```

**def** `GoalPNP.EchoResidualTM2.residualBit`

```lean
noncomputable def residualBit (q : Residual) := decideSAT q.val
```

**def** `GoalPNP.EchoResidualTM2.toResidual`

```lean
def toResidual (p : FormulaCrua) : Residual := ⟨reduce p, guard_defers p⟩
```

**def** `GoalPNP.EchoResidualTM2.promisedWriter`

```lean
noncomputable def promisedWriter :
    TM2ComputableInPolyTime codificaSoFormula residualTape toResidual :=
  { reductionOnTape with outputsFun := reductionOnTape.outputsFun }
```

**theorem** `GoalPNP.EchoResidualTM2.frontier_of_residual_reader` (proof elided · prova elidida)

```lean
theorem frontier_of_residual_reader
    (d : TM2ComputableInPolyTime residualTape codificaSaida residualBit) : AFronteira := …
```

### `TGLExt.EncodedReturn` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EncodedReturn.lean)

**def** `EncodedReturn.bit`

> All operations on the execution path act on finite data from the input.

```lean
def bit (p : FormulaCrua) : Bool := readRaw (pruneFrom [] p)
```

**def** `EncodedReturn.run`

```lean
def run (input : List Simbolo) : Option (List Bool) :=
  match decodificaEntrada input with
  | some (p, []) => some (codificaSaida (bit p))
  | _ => none
```

**theorem** `EncodedReturn.bit_correct` (proof elided · prova elidida)

```lean
theorem bit_correct (p : FormulaCrua) : bit p = true ↔ SATcru p := …
```

**theorem** `EncodedReturn.bit_eq_decideSAT` (proof elided · prova elidida)

```lean
theorem bit_eq_decideSAT (p : FormulaCrua) : bit p = decideSAT p := …
```

**theorem** `EncodedReturn.run_formula` (proof elided · prova elidida)

```lean
theorem run_formula (p : FormulaCrua) :
    run (codificaSoFormula p) = some (codificaSaida (decideSAT p)) := …
```

**theorem** `EncodedReturn.bit_reads_jones` (proof elided · prova elidida)

```lean
theorem bit_reads_jones (p : FormulaCrua) (r t : ℝ) :
    bit p = true ↔ returnWeight (custoCNF (paraCNF p)) r t ≠ 0 := …
```

**theorem** `EncodedReturn.false_reads_jones` (proof elided · prova elidida)

```lean
theorem false_reads_jones (p : FormulaCrua) (r t : ℝ) :
    bit p = false ↔ returnWeight (custoCNF (paraCNF p)) r t = 0 := …
```

### `TGLExt.ExactReturnInteger` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ExactReturnInteger.lean)

**def** `GoalPNP.ExactReturnInteger.charge`

```lean
noncomputable def charge (n : ℕ) : ℝ := ((n + 1 : ℕ) : ℝ) * Real.log 2
```

**def** `GoalPNP.ExactReturnInteger.places`

```lean
def places (n m : ℕ) := (n + 1) * m
```

**def** `GoalPNP.ExactReturnInteger.numerator`

> Reference numerator for the complete field. Summing its terms is only a
> semantic specification of the classical register.

```lean
def numerator {n : ℕ} (φ : CNF n) : ℕ :=
  ∑ x : Fin n → Bool, 2 ^ places n (φ.length - custoCNF φ x)
```

**theorem** `GoalPNP.ExactReturnInteger.weight_scaled` (proof elided · prova elidida)

```lean
theorem weight_scaled (n m k : ℕ) (hk : k ≤ m) :
    Real.exp (-(charge n * k)) * (2 : ℝ) ^ places n m = (2 : ℝ) ^ places n (m - k) := …
```

**theorem** `GoalPNP.ExactReturnInteger.partition_scaled` (proof elided · prova elidida)

```lean
theorem partition_scaled {n : ℕ} (φ : CNF n) :
    particao (custoCNF φ) (charge n) * (2 : ℝ) ^ places n φ.length = numerator φ := …
```

**theorem** `GoalPNP.ExactReturnInteger.verdict` (proof elided · prova elidida)

> One comparison of natural numbers suffices at the selected load.

```lean
theorem verdict {n : ℕ} (φ : CNF n) :
    SAT φ ↔ 2 ^ places n φ.length ≤ numerator φ := …
```

**theorem** `GoalPNP.ExactReturnInteger.numerator_fits` (proof elided · prova elidida)

> The register fits in n + (n+1)m + 1 bits including both endpoints.

```lean
theorem numerator_fits {n : ℕ} (φ : CNF n) :
    numerator φ < 2 ^ (n + places n φ.length + 1) := …
```

**theorem** `GoalPNP.ExactReturnInteger.exact_contraction` (proof elided · prova elidida)

```lean
theorem exact_contraction {n : ℕ} (t : ℝ) (φ : CNF n) :
    HalfNatJonesContraction.contract t n (fun x =>
      (Real.exp (-(charge n * (custoCNF φ x : ℝ))) : ℂ)) =
      (numerator φ : ℂ) / (2 : ℂ) ^ (n + places n φ.length) := …
```

**theorem** `GoalPNP.ExactReturnInteger.raw_register` (proof elided · prova elidida)

> Size and final comparison on the raw input. The space to write the
> answer register and the time to obtain its value are separate quantities.

```lean
theorem raw_register (f : FormulaCrua) :
    let φ := …
```

### `TGLExt.FactorPeakCost` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FactorPeakCost.lean)

**theorem** `GoalPNP.FactorPeakCost.order_starts_zero` (proof elided · prova elidida)

```lean
private theorem order_starts_zero (n : ℕ) (positive : 0 < n) :
    List.finRange n = (⟨0,positive⟩ : Fin n) :: (List.finRange n).tail := …
```

**def** `GoalPNP.FactorPeakCost.firstFactors`

```lean
def firstFactors (p : FormulaCrua) :=
  CompactCappedPivot.pivot (CappedFactorWidth.firstName p) ((paraCNF p).map Factor.clause)
```

**theorem** `GoalPNP.FactorPeakCost.after_first` (proof elided · prova elidida)

> The counted object is the first accumulator of the executable sweep.

```lean
theorem after_first (p : FormulaCrua) :
    FactorPeakReader.costWith CompactCappedPivot.pivot (paraCNF p) =
      CappedFactors.score (MinSweep.sweep CompactCappedPivot.pivot
        (List.finRange (nomesDaFita p)).tail (firstFactors p)) (fun _ => false) := …
```

**theorem** `GoalPNP.FactorPeakCost.no_polynomial_table_size` (proof elided · prova elidida)

> Even on inputs deferred by the tape guard, this materialized first table
> has no polynomial size bound in the number of input symbols.

```lean
theorem no_polynomial_table_size :
    ¬ ∃ q : Polynomial ℕ, ∀ p : FormulaCrua, RawEchoGuard.guardResult p = none →
      CappedFactorWidth.firstCells (firstFactors p) ≤ q.eval (codificaSoFormula p).length := …
```

### `TGLExt.FactorPeakReader` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FactorPeakReader.lean)

**abbrev** `GoalPNP.FactorPeakReader.Pivot`

```lean
abbrev Pivot (n : ℕ) := Fin n → List (Factor n) → List (Factor n)
```

**def** `GoalPNP.FactorPeakReader.costWith`

```lean
def costWith (step : Pivot n) (p : CNF n) : ℕ :=
  score (MinSweep.sweep step (List.finRange n) (p.map Factor.clause)) (fun _ => false)
```

**theorem** `GoalPNP.FactorPeakReader.optimum` (proof elided · prova elidida)

```lean
theorem optimum (step : Pivot n)
    (law : ∀ v fs x, score (step v fs) x =
      min (score fs (Function.update x v false)) (score fs (Function.update x v true)))
    (p : CNF n) :
    (∀ x, costWith step p ≤ min 4 (custoCNF p x)) ∧
      ∃ x, min 4 (custoCNF p x) = costWith step p := …
```

**def** `GoalPNP.FactorPeakReader.digit`

> Compute a return digit directly from the clauses on the raw input.

```lean
def digit (p : FormulaCrua) : Fin 5 :=
  CappedPeakReturn.digit (costWith CompactCappedPivot.pivot (paraCNF p))
```

**theorem** `GoalPNP.FactorPeakReader.output` (proof elided · prova elidida)

```lean
theorem output (c : TGLCoupling) (p : FormulaCrua) :
    |((digit p).val : ℝ)/4 - AttractorPeakTape.rawPeak c p| < 1/6 ∧
      AttractorPeakTape.digitBit (digit p) = decideSAT p := …
```

**theorem** `GoalPNP.FactorPeakReader.same_digit` (proof elided · prova elidida)

```lean
theorem same_digit (p : FormulaCrua) : digit p = PrunedScalePipeline.digit p := …
```

### `TGLExt.FinTM2Base` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2Base.lean)

**def** `TGLExt.initCfg`

> Configuração inicial canônica de uma `Turing.FinTM2` real do Mathlib:
>     controle em `some tm.main`, registrador em `tm.initialState`,
>     pilha `tm.k₀` carregada com `l` e demais pilhas vazias.

```lean
def initCfg (tm : Turing.FinTM2) (l : List (tm.Γ tm.k₀)) :
    Turing.TM2.Cfg tm.Γ tm.Λ tm.σ :=
  ⟨some tm.main, tm.initialState, fun k => if h : k = tm.k₀ then h ▸ l else []⟩
```

**inductive** `TGLExt.HaltsInSteps`

> Execução exata em `n` transições de `Turing.TM2.step tm.m` até parada (`step = none`).

```lean
inductive HaltsInSteps (tm : Turing.FinTM2) :
    Turing.TM2.Cfg tm.Γ tm.Λ tm.σ → Turing.TM2.Cfg tm.Γ tm.Λ tm.σ → ℕ → Prop
  | halted (c : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ)
      (h : Turing.TM2.step tm.m c = none) :
      HaltsInSteps tm c c 0
  | step {c c' c_end : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {n : ℕ}
      (hstep : Turing.TM2.step tm.m c = some c')
      (hrest : HaltsInSteps tm c' c_end n) :
      HaltsInSteps tm c c_end (n + 1)
```

**theorem** `TGLExt.zero_passos_impossivel` (proof elided · prova elidida)

> Espelho de `OZeroModularCustaUmPasso`: nenhuma `FinTM2` entrega saída em 0 passos.

```lean
theorem zero_passos_impossivel (tm : Turing.FinTM2) (l : List (tm.Γ tm.k₀))
    (c_end : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ) :
    ¬ HaltsInSteps tm (initCfg tm l) c_end 0 := …
```

**theorem** `TGLExt.custo_minimo_um_passo` (proof elided · prova elidida)

> Todo habitante que para paga ao menos 1 passo (`1 ≤ n`).

```lean
theorem custo_minimo_um_passo {tm : Turing.FinTM2} {l : List (tm.Γ tm.k₀)}
    {c_end : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {n : ℕ}
    (h : HaltsInSteps tm (initCfg tm l) c_end n) : 1 ≤ n := …
```

**def** `TGLExt.PolyOutputs`

> Contrato polinomial honesto de saída de `FinTM2` (com garantia explícita `1 ≤ n`).

```lean
def PolyOutputs (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁))
    (p : Polynomial ℕ) : Prop :=
  ∀ l : List (tm.Γ tm.k₀),
    ∃ n c_end,
      HaltsInSteps tm (initCfg tm l) c_end n ∧
      c_end.stk tm.k₁ = spec l ∧
      1 ≤ n ∧
      n ≤ p.eval l.length
```

### `TGLExt.FinTM2ContratoDoMathlib` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2ContratoDoMathlib.lean)

> # Do `HaltsInSteps` ao contrato do Mathlib
>
> `FinTM2Base` define a execução `HaltsInSteps` e o contrato `PolyOutputs`. O
> contrato que `AFronteira` pede é outro: `Turing.TM2OutputsInTime`, do Mathlib, que exige
> que a configuração final seja exatamente `Turing.haltList tm saída` (rótulo `none`,
> registrador de volta ao estado inicial, só a pilha de saída ocupada).
>
> Este módulo liga os dois, sem `sorry`:
>
> * `haltsInSteps_itera`: `HaltsInSteps tm c c_fim n` dá a iteração do Mathlib em `n` passos.
> * `initCfg_eq_initList`: a configuração inicial de `FinTM2Base` é a do Mathlib.
> * `saida_no_contrato_do_mathlib`: se a execução termina em `haltList tm saída` dentro de
>   `m` passos, então há `TM2OutputsInTime tm l (some saída) m`.
>
> O que falta a uma máquina com `PolyOutputs` para servir à fronteira fica, assim, exato:
> terminar em `haltList` (limpar as pilhas de trabalho e devolver o registrador ao estado
> inicial) e ter os alfabetos equivalentes aos da casa. Nada aqui habita `AFronteira`.

**theorem** `TGLExt.haltsInSteps_itera` (proof elided · prova elidida)

> A execução de `FinTM2Base` é a iteração do Mathlib.

```lean
theorem haltsInSteps_itera {tm : Turing.FinTM2}
    {c c_fim : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {n : ℕ}
    (h : HaltsInSteps tm c c_fim n) :
    (flip bind tm.step)^[n] (some c) = some c_fim := …
```

**theorem** `TGLExt.initCfg_eq_initList` (proof elided · prova elidida)

> A configuração inicial de `FinTM2Base` é a do Mathlib.

```lean
theorem initCfg_eq_initList (tm : Turing.FinTM2) (l : List (tm.Γ tm.k₀)) :
    initCfg tm l = Turing.initList tm l := …
```

**theorem** `TGLExt.saida_no_contrato_do_mathlib` (proof elided · prova elidida)

> Terminar em `haltList` dentro de `m` passos é o contrato do Mathlib.

```lean
theorem saida_no_contrato_do_mathlib (tm : Turing.FinTM2) (l : List (tm.Γ tm.k₀))
    (saida : List (tm.Γ tm.k₁)) (n m : ℕ)
    (h : HaltsInSteps tm (initCfg tm l) (Turing.haltList tm saida) n) (hn : n ≤ m) :
    Nonempty (Turing.TM2OutputsInTime tm l (some saida) m) := …
```

### `TGLExt.FinTM2Poco` · v417 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2Poco.lean)

**inductive** `TGLExt.PocoK`

> Pilhas de `FinTM2_Poco`.

```lean
inductive PocoK : Type
  | entrada
  | saida
  | pombos
  | buracos
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.TokPoco`

> Alfabeto da fita do contorno de `J` para o certificado do poço.

```lean
inductive TokPoco : Type
  | blocoPombo
  | cliqueBuraco
  | foraForma
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PocoΓ`

```lean
@[reducible] def PocoΓ : PocoK → Type
  | .entrada => TokPoco
  | .saida   => Bool
  | .pombos  => Unit
  | .buracos => Unit
```

**inductive** `TGLExt.PocoΛ`

> Rótulos de controle da máquina do poço.

```lean
inductive PocoΛ : Type
  | scan
  | compare
  | emit
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.ScanTag`

```lean
inductive ScanTag : Type
  | pombo
  | buraco
  | fora
  | fim
  deriving DecidableEq, Fintype
```

**structure** `TGLExt.Pocoσ`

```lean
structure Pocoσ : Type where
  valid     : Bool
  hasPombo  : Bool
  hasBuraco : Bool
  verdict   : Bool
  tag       : ScanTag
  deriving DecidableEq
```

**def** `TGLExt.pocoσEquiv`

```lean
def pocoσEquiv : Pocoσ ≃ Bool × Bool × Bool × Bool × ScanTag where
  toFun s := (s.valid, s.hasPombo, s.hasBuraco, s.verdict, s.tag)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2⟩
  left_inv s := by cases s; rfl
  right_inv _ := rfl
```

**instance** `(instance)`

```lean
instance : Fintype Pocoσ := Fintype.ofEquiv _ pocoσEquiv.symm
```

**def** `TGLExt.pocoInit`

```lean
def pocoInit : Pocoσ := ⟨true, false, false, true, .fim⟩
```

**def** `TGLExt.pocoM`

> Programa real `TM2.Stmt` de `FinTM2_Poco`.

```lean
def pocoM : PocoΛ → Turing.TM2.Stmt PocoΓ PocoΛ Pocoσ
  | .scan =>
      Turing.TM2.Stmt.pop .entrada
        (fun s o => match o with
          | some .blocoPombo   => { s with tag := .pombo }
          | some .cliqueBuraco => { s with tag := .buraco }
          | some .foraForma    => { s with valid := false, tag := .fora }
          | none               => { s with tag := .fim })
        (Turing.TM2.Stmt.branch (fun s => decide (s.tag = .pombo))
          (Turing.TM2.Stmt.push .pombos (fun _ => ()) (Turing.TM2.Stmt.goto (fun _ => .scan)))
          (Turing.TM2.Stmt.branch (fun s => decide (s.tag = .buraco))
            (Turing.TM2.Stmt.push .buracos (fun _ => ()) (Turing.TM2.Stmt.goto (fun _ => .scan)))
            (Turing.TM2.Stmt.branch (fun s => decide (s.tag = .fora))
              (Turing.TM2.Stmt.goto (fun _ => .scan))
              (Turing.TM2.Stmt.branch (fun s => s.valid)
                (Turing.TM2.Stmt.goto (fun _ => .compare))
                (Turing.TM2.Stmt.load (fun s => { s with verdict := true })
                  (Turing.TM2.Stmt.goto (fun _ => .emit)))))))
  | .compare =>
      Turing.TM2.Stmt.pop .pombos (fun s o => { s with hasPombo := o.isSome })
        (Turing.TM2.Stmt.pop .buracos (fun s o => { s with hasBuraco := o.isSome })
          (Turing.TM2.Stmt.branch (fun s => s.hasPombo && !s.hasBuraco)
            (Turing.TM2.Stmt.load (fun s => { s with verdict := false })
              (Turing.TM2.Stmt.goto (fun _ => .emit)))
            (Turing.TM2.Stmt.branch (fun s => !s.hasPombo)
              (Turing.TM2.Stmt.load (fun s => { s with verdict := true })
                (Turing.TM2.Stmt.goto (fun _ => .emit)))
              (Turing.TM2.Stmt.goto (fun _ => .compare)))))
  | .emit =>
      Turing.TM2.Stmt.push .saida (fun s => s.verdict) Turing.TM2.Stmt.halt
```

**def** `TGLExt.finTM2_Poco`

> Instância real de `Turing.FinTM2` do Mathlib para o Certificado do Poço.

```lean
@[reducible] def finTM2_Poco : Turing.FinTM2 where
  K := PocoK
  k₀ := .entrada
  k₁ := .saida
  Γ := PocoΓ
  Λ := PocoΛ
  main := .scan
  σ := Pocoσ
  initialState := pocoInit
  m := pocoM
  Γk₀Fin := inferInstanceAs (Fintype TokPoco)
```

**def** `TGLExt.pocoStk`

```lean
def pocoStk (xs : List TokPoco) (out : List Bool) (ps bs : List Unit) :
    ∀ k : PocoK, List (PocoΓ k)
  | .entrada => xs
  | .saida   => out
  | .pombos  => ps
  | .buracos => bs
```

**lemma** `TGLExt.update_pocoStk_entrada` (proof elided · prova elidida)

```lean
private lemma update_pocoStk_entrada (xs xs' : List TokPoco) (out : List Bool) (ps bs : List Unit) :
    Function.update (pocoStk xs out ps bs) .entrada xs' = pocoStk xs' out ps bs := …
```

**lemma** `TGLExt.update_pocoStk_saida` (proof elided · prova elidida)

```lean
private lemma update_pocoStk_saida (xs : List TokPoco) (out out' : List Bool) (ps bs : List Unit) :
    Function.update (pocoStk xs out ps bs) .saida out' = pocoStk xs out' ps bs := …
```

**lemma** `TGLExt.update_pocoStk_pombos` (proof elided · prova elidida)

```lean
private lemma update_pocoStk_pombos (xs : List TokPoco) (out : List Bool) (ps ps' bs : List Unit) :
    Function.update (pocoStk xs out ps bs) .pombos ps' = pocoStk xs out ps' bs := …
```

**lemma** `TGLExt.update_pocoStk_buracos` (proof elided · prova elidida)

```lean
private lemma update_pocoStk_buracos (xs : List TokPoco) (out : List Bool) (ps bs bs' : List Unit) :
    Function.update (pocoStk xs out ps bs) .buracos bs' = pocoStk xs out ps bs' := …
```

**lemma** `TGLExt.initCfg_poco` (proof elided · prova elidida)

```lean
private lemma initCfg_poco (xs : List TokPoco) :
    initCfg finTM2_Poco xs = ⟨some .scan, pocoInit, pocoStk xs [] [] []⟩ := …
```

**def** `TGLExt.pocoCountP`

> Contadores estruturais puros da especificação do poço.

```lean
def pocoCountP : List TokPoco → ℕ
  | [] => 0
  | .blocoPombo :: ts => pocoCountP ts + 1
  | _ :: ts => pocoCountP ts
```

**def** `TGLExt.pocoCountH`

```lean
def pocoCountH : List TokPoco → ℕ
  | [] => 0
  | .cliqueBuraco :: ts => pocoCountH ts + 1
  | _ :: ts => pocoCountH ts
```

**def** `TGLExt.pocoAllValid`

```lean
def pocoAllValid : List TokPoco → Bool
  | [] => true
  | .foraForma :: _ => false
  | _ :: ts => pocoAllValid ts
```

**def** `TGLExt.pocoSpecBool`

> `false` = `UNSAT` certificado pelo poço (`valid ∧ H < P`); `true` = fora do poço / aberto.

```lean
def pocoSpecBool (xs : List TokPoco) : Bool :=
  !(pocoAllValid xs && decide (pocoCountH xs < pocoCountP xs))
```

**def** `TGLExt.pocoSpec`

```lean
def pocoSpec (xs : List TokPoco) : List Bool := [pocoSpecBool xs]
```

**lemma** `TGLExt.pocoCountP_le_length` (proof elided · prova elidida)

```lean
private lemma pocoCountP_le_length (xs : List TokPoco) : pocoCountP xs ≤ xs.length := …
```

**lemma** `TGLExt.poco_emit_halts` (proof elided · prova elidida)

```lean
private lemma poco_emit_halts (s : Pocoσ) (ps bs : List Unit) :
    HaltsInSteps finTM2_Poco
      ⟨some .emit, s, pocoStk [] [] ps bs⟩
      ⟨none, s, pocoStk [] [s.verdict] ps bs⟩ 1 := …
```

**lemma** `TGLExt.poco_compare_halts` (proof elided · prova elidida)

> Fase 2 (`compare`): decide `H < P` em exatamente `min P H + 2` passos.

```lean
lemma poco_compare_halts (ps bs : List Unit) (s : Pocoσ) :
    ∃ c_end,
      HaltsInSteps finTM2_Poco ⟨some .compare, s, pocoStk [] [] ps bs⟩ c_end
        (min ps.length bs.length + 2) ∧
      c_end.stk .saida = [!(decide (bs.length < ps.length))] := …
```

**lemma** `TGLExt.poco_scan_halts` (proof elided · prova elidida)

> Fase 1 (`scan`) + Fase 2 (`compare`): execução integral de `finTM2_Poco`.

```lean
lemma poco_scan_halts (xs : List TokPoco) (ps bs : List Unit) (s : Pocoσ) :
    ∃ n c_end,
      HaltsInSteps finTM2_Poco ⟨some .scan, s, pocoStk xs [] ps bs⟩ c_end n ∧
      c_end.stk .saida =
        [!((s.valid && pocoAllValid xs) &&
           decide (bs.length + pocoCountH xs < ps.length + pocoCountP xs))] ∧
      1 ≤ n ∧
      n ≤ xs.length + min (ps.length + pocoCountP xs) (bs.length + pocoCountH xs) + 3 := …
```

**def** `TGLExt.pocoPoly`

> Polinômio de tempo de `FinTM2_Poco`: `p(X) = 2X + 3` (nunca 0).

```lean
noncomputable def pocoPoly : Polynomial ℕ := Polynomial.C 2 * Polynomial.X + Polynomial.C 3
```

**theorem** `TGLExt.finTM2_Poco_polyOutputs` (proof elided · prova elidida)

> Teorema do Degrau 1B: `finTM2_Poco` decide o certificado do poço em `1 ≤ n ≤ 2L + 3`.

```lean
theorem finTM2_Poco_polyOutputs :
    PolyOutputs finTM2_Poco pocoSpec pocoPoly := …
```

**theorem** `TGLExt.poco_verdict_false_implies_unsat` (proof elided · prova elidida)

> Correção matemática (ponte com `OCertificadoDoPoco`):
>     sempre que `finTM2_Poco` emite `false`, não existe injeção dos pombos nos buracos (`UNSAT`).

```lean
theorem poco_verdict_false_implies_unsat (xs : List TokPoco)
    (h : pocoSpecBool xs = false) :
    pocoAllValid xs = true ∧
    ¬ ∃ f : Fin (pocoCountP xs) → Fin (pocoCountH xs), Function.Injective f := …
```

### `TGLExt.FinTM2PonteOutputsFunDe` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2PonteOutputsFunDe.lean)

> # Ponte `OutputsFunDe` — `HaltsInSteps` / `PolyOutputs` → a propriedade
> exata exigida por `OZeroModularCustaUmPasso`.
>
> O que este módulo faz (construção honesta):
>   1. Define `OutputsFunDe` na forma do contrato polinomial exigido:
>      para toda entrada `l`, existe execução em `n` transições até a saída
>      `spec l`, com `1 ≤ n` e `n ≤ p.eval l.length`, `p ≠ 0`.
>   2. Prova a ponte: `PolyOutputs tm spec p` implica `OutputsFunDe tm spec p`
>      (a forma já é a mesma — a ponte é por definição, sem `sorry`).
>   3. Exibe instâncias verificadas para as três máquinas reais do Degrau
>      1–2 (`finTM2_Verificador`, `finTM2_Poco`, `finTM2_VerificadorCru`),
>      cada uma com polinômio não nulo e pagamento de pelo menos 1 passo.
>
> O que este módulo NÃO faz:
>   - Não prova P = NP nem P ≠ NP. `AFronteira` segue `[OPEN]`.

**def** `TGLExt.OutputsFunDe`

> O predicado exato `OutputsFunDe`, na forma do contrato polinomial
>     com garantia de passo mínimo (o zero modular custa 1 absoluto).

```lean
def OutputsFunDe (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁))
    (p : Polynomial ℕ) : Prop :=
  ∀ l : List (tm.Γ tm.k₀),
    ∃ n c_end,
      HaltsInSteps tm (initCfg tm l) c_end n ∧
      c_end.stk tm.k₁ = spec l ∧
      1 ≤ n ∧
      n ≤ p.eval l.length
```

**theorem** `TGLExt.polyOutputs_implica_outputsFunDe` (proof elided · prova elidida)

> A ponte: `PolyOutputs` e `OutputsFunDe` são a mesma propriedade por
>     definição — a conversão é direta, sem `sorry`.

```lean
theorem polyOutputs_implica_outputsFunDe (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁))
    (p : Polynomial ℕ)
    (h : PolyOutputs tm spec p) : OutputsFunDe tm spec p := …
```

**theorem** `TGLExt.outputsFunDe_finTM2_Verificador` (proof elided · prova elidida)

> Instância verificada do Degrau 1A: `finTM2_Verificador` paga
>     `1 ≤ n ≤ L + 2` (polinômio `X + 2 ≠ 0`).

```lean
theorem outputsFunDe_finTM2_Verificador :
    OutputsFunDe finTM2_Verificador verifSpec verifPoly := …
```

**theorem** `TGLExt.outputsFunDe_finTM2_Poco` (proof elided · prova elidida)

> Instância verificada do Degrau 1B: `finTM2_Poco` paga
>     `1 ≤ n ≤ 2L + 3` (polinômio `2X + 3 ≠ 0`).

```lean
theorem outputsFunDe_finTM2_Poco :
    OutputsFunDe finTM2_Poco pocoSpec pocoPoly := …
```

**theorem** `TGLExt.outputsFunDe_finTM2_VerificadorCru` (proof elided · prova elidida)

> Instância verificada do Degrau 2: `finTM2_VerificadorCru` paga
>     `1 ≤ n ≤ L² + 4L + 4` (polinômio `X² + 4X + 4 ≠ 0`).

```lean
theorem outputsFunDe_finTM2_VerificadorCru :
    OutputsFunDe finTM2_VerificadorCru cruSpec cruPoly := …
```

**def** `TGLExt.outputsFun_integral_aberta`

> A testemunha aberta da integral: a propriedade universal `OutputsFunDe`
>     para a máquina que decide SAT sem testemunha. `AFronteira` segue
>     `[OPEN]`; este módulo não a habita e não a coroa.
>     Os dois alfabetos entram como em `exactTM2Witness`; sem eles
>     `codificaSoFormula φf : List Simbolo` não é entrada de uma máquina genérica.

```lean
def outputsFun_integral_aberta : Prop :=
  ∃ (tm : Turing.FinTM2) (inputAlphabet : tm.Γ tm.k₀ ≃ TGLExt.APonteAoTM2.Simbolo)
    (outputAlphabet : tm.Γ tm.k₁ ≃ Bool) (p : Polynomial ℕ), p ≠ 0 ∧
    ∀ φf : List (List (ℕ × Bool)),
      ∃ n c_end,
        HaltsInSteps tm
          (initCfg tm (List.map inputAlphabet.invFun
            (TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula φf)))
          c_end n ∧
        c_end.stk tm.k₁ =
          List.map outputAlphabet.invFun
            (TGLExt.APonteAoTM2.codificaSaida
              (TGLExt.AFronteiraNaLinguaClassica.decideSAT φf)) ∧
        1 ≤ n ∧
        n ≤ p.eval (TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula φf).length
```

### `TGLExt.FinTM2Verificador` · v417 · 28 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2Verificador.lean)

**inductive** `TGLExt.VerifK`

> Pilhas de `FinTM2_Verificador`.

```lean
inductive VerifK : Type
  | entrada
  | saida
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.TokVerif`

> Alfabeto da fita de entrada: literais pareados à testemunha `w` + fim de cláusula.

```lean
inductive TokVerif : Type
  | litTrue
  | litFalse
  | fimClaus
  deriving DecidableEq, Fintype
```

**def** `TGLExt.VerifΓ`

> Alfabeto por pilha.

```lean
@[reducible] def VerifΓ : VerifK → Type
  | .entrada => TokVerif
  | .saida   => Bool
```

**inductive** `TGLExt.VerifΛ`

> Rótulos de controle da máquina.

```lean
inductive VerifΛ : Type
  | scan
  | emit
  deriving DecidableEq, Fintype
```

**structure** `TGLExt.Verifσ`

> Estado interno finito do verificador.

```lean
structure Verifσ : Type where
  clauseSat : Bool
  allSat    : Bool
  eof       : Bool
  deriving DecidableEq
```

**def** `TGLExt.verifσEquiv`

```lean
def verifσEquiv : Verifσ ≃ Bool × Bool × Bool where
  toFun s := (s.clauseSat, s.allSat, s.eof)
  invFun p := ⟨p.1, p.2.1, p.2.2⟩
  left_inv s := by cases s; rfl
  right_inv _ := rfl
```

**instance** `(instance)`

```lean
instance : Fintype Verifσ := Fintype.ofEquiv _ verifσEquiv.symm
```

**def** `TGLExt.verifInit`

```lean
def verifInit : Verifσ := ⟨false, true, false⟩
```

**def** `TGLExt.verifUpdate`

```lean
def verifUpdate (s : Verifσ) : Option TokVerif → Verifσ
  | some .litTrue  => { s with clauseSat := true }
  | some .litFalse => s
  | some .fimClaus => { clauseSat := false, allSat := s.allSat && s.clauseSat, eof := false }
  | none           => { s with eof := true }
```

**def** `TGLExt.verifM`

> Programa real `TM2.Stmt` de `FinTM2_Verificador`.

```lean
def verifM : VerifΛ → Turing.TM2.Stmt VerifΓ VerifΛ Verifσ
  | .scan =>
      Turing.TM2.Stmt.pop .entrada verifUpdate
        (Turing.TM2.Stmt.branch (fun s => s.eof)
          (Turing.TM2.Stmt.goto (fun _ => .emit))
          (Turing.TM2.Stmt.goto (fun _ => .scan)))
  | .emit =>
      Turing.TM2.Stmt.push .saida (fun s => s.allSat) Turing.TM2.Stmt.halt
```

**def** `TGLExt.finTM2_Verificador`

> Instância real de `Turing.FinTM2` do Mathlib para o Verificador.

```lean
@[reducible] def finTM2_Verificador : Turing.FinTM2 where
  K := VerifK
  k₀ := .entrada
  k₁ := .saida
  Γ := VerifΓ
  Λ := VerifΛ
  main := .scan
  σ := Verifσ
  initialState := verifInit
  m := verifM
  Γk₀Fin := inferInstanceAs (Fintype TokVerif)
```

**def** `TGLExt.verifStk`

> Construção explícita das duas pilhas.

```lean
def verifStk (xs : List TokVerif) (out : List Bool) : ∀ k : VerifK, List (VerifΓ k)
  | .entrada => xs
  | .saida   => out
```

**lemma** `TGLExt.update_verifStk_entrada` (proof elided · prova elidida)

```lean
private lemma update_verifStk_entrada (xs xs' : List TokVerif) (out : List Bool) :
    Function.update (verifStk xs out) .entrada xs' = verifStk xs' out := …
```

**lemma** `TGLExt.update_verifStk_saida` (proof elided · prova elidida)

```lean
private lemma update_verifStk_saida (xs : List TokVerif) (out out' : List Bool) :
    Function.update (verifStk xs out) .saida out' = verifStk xs out' := …
```

**lemma** `TGLExt.initCfg_verificador` (proof elided · prova elidida)

```lean
private lemma initCfg_verificador (xs : List TokVerif) :
    initCfg finTM2_Verificador xs = ⟨some .scan, verifInit, verifStk xs []⟩ := …
```

**def** `TGLExt.verifFold`

> Especificação funcional do dobramento de tokens.

```lean
def verifFold (s : Verifσ) : List TokVerif → Verifσ
  | []      => s
  | t :: ts => verifFold (verifUpdate s (some t)) ts
```

**def** `TGLExt.verifSpec`

```lean
def verifSpec (xs : List TokVerif) : List Bool :=
  [(verifFold verifInit xs).allSat]
```

**lemma** `TGLExt.verif_step_scan_cons` (proof elided · prova elidida)

> Um passo de `scan` sobre um token: consome o token e volta a `scan`.

```lean
private lemma verif_step_scan_cons (t : TokVerif) (ts : List TokVerif) (s : Verifσ)
    (heof : (verifUpdate s (some t)).eof = false) :
    Turing.TM2.step verifM
        (⟨some VerifΛ.scan, s, verifStk (t :: ts) []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) =
      some ⟨some VerifΛ.scan, verifUpdate s (some t), verifStk ts []⟩ := …
```

**lemma** `TGLExt.verif_step_scan_nil` (proof elided · prova elidida)

> Um passo de `scan` sobre a fita vazia: marca o fim e vai a `emit`.

```lean
private lemma verif_step_scan_nil (s : Verifσ) :
    Turing.TM2.step verifM
        (⟨some VerifΛ.scan, s, verifStk [] []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) =
      some ⟨some VerifΛ.emit, { s with eof := true }, verifStk [] []⟩ := …
```

**lemma** `TGLExt.verif_step_emit` (proof elided · prova elidida)

> O passo de `emit`: escreve o veredito e para.

```lean
private lemma verif_step_emit (s : Verifσ) :
    Turing.TM2.step verifM
        (⟨some VerifΛ.emit, s, verifStk [] []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) =
      some ⟨none, s, verifStk [] [s.allSat]⟩ := …
```

**lemma** `TGLExt.verificador_scan_halts` (proof elided · prova elidida)

> Lema central de execução: `scan` consome `xs` e para em `xs.length + 2` passos exatos.

```lean
lemma verificador_scan_halts (xs : List TokVerif) (s : Verifσ) (hs : s.eof = false) :
    HaltsInSteps finTM2_Verificador
      (⟨some VerifΛ.scan, s, verifStk xs []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ)
      (⟨none, { verifFold s xs with eof := true }, verifStk [] [(verifFold s xs).allSat]⟩ :
        Turing.TM2.Cfg VerifΓ VerifΛ Verifσ)
      (xs.length + 2) := …
```

**def** `TGLExt.verifPoly`

> Polinômio de tempo do Verificador: `p(X) = X + 2` (nunca 0).

```lean
noncomputable def verifPoly : Polynomial ℕ := Polynomial.X + Polynomial.C 2
```

**theorem** `TGLExt.finTM2_Verificador_polyOutputs` (proof elided · prova elidida)

> Teorema do Degrau 1A: `finTM2_Verificador` decide em tempo polinomial `L + 2 ≥ 1`.

```lean
theorem finTM2_Verificador_polyOutputs :
    PolyOutputs finTM2_Verificador verifSpec verifPoly := …
```

**def** `TGLExt.encodePairedCNF`

> Codificação de uma CNF já pareada com a testemunha (`List (List Bool)`).

```lean
def encodePairedCNF (φ : List (List Bool)) : List TokVerif :=
  φ.flatMap (fun cl => cl.map (fun b => if b then .litTrue else .litFalse) ++ [.fimClaus])
```

**lemma** `TGLExt.verifFold_append` (proof elided · prova elidida)

```lean
private lemma verifFold_append (s : Verifσ) (xs ys : List TokVerif) :
    verifFold s (xs ++ ys) = verifFold (verifFold s xs) ys := …
```

**lemma** `TGLExt.verifFold_clause` (proof elided · prova elidida)

```lean
private lemma verifFold_clause (c a : Bool) (cl : List Bool) :
    verifFold ⟨c, a, false⟩ (cl.map (fun b => if b then .litTrue else .litFalse)) =
      ⟨c || cl.any id, a, false⟩ := …
```

**lemma** `TGLExt.verifFold_encodePairedCNF` (proof elided · prova elidida)

```lean
private lemma verifFold_encodePairedCNF (a : Bool) (φ : List (List Bool)) :
    verifFold ⟨false, a, false⟩ (encodePairedCNF φ) =
      ⟨false, a && φ.all (fun cl => cl.any id), false⟩ := …
```

**theorem** `TGLExt.verifSpec_encodePairedCNF` (proof elided · prova elidida)

> Correção semântica: a saída de `finTM2_Verificador` coincide com a avaliação da CNF.

```lean
theorem verifSpec_encodePairedCNF (φ : List (List Bool)) :
    verifSpec (encodePairedCNF φ) = [φ.all (fun cl => cl.any id)] := …
```

