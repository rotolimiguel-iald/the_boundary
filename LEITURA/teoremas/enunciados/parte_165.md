<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 165 of 180 · parte 165 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_164.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_166.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fatoracao418.Majority` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/Majority.lean)

> Pair compression in all finite arities. Empty relations and zero variables
>     have separate support via the explicit feasibility bit.

**def** `Factored418.majBit`

```lean
def majBit (a b c : Bool) := (a && b) || (a && c) || (b && c)
```

**abbrev** `Factored418.Word`

```lean
abbrev Word (I : Type) := I → Bool
```

**def** `Factored418.vote`

```lean
def vote (a b c : Word I) : Word I := fun i => majBit (a i) (b i) (c i)
```

**def** `Factored418.Closed3`

```lean
def Closed3 (R : Word I → Prop) : Prop :=
  ∀ a b c, R a → R b → R c → R (vote a b c)
```

**def** `Factored418.shadow`

```lean
def shadow (R : Word I → Prop) (x : Word I) : Prop :=
  (∃ w, R w) ∧ ∀ i j, ∃ w, R w ∧ w i = x i ∧ w j = x j
```

**theorem** `Factored418.vote_rules` (proof elided · prova elidida)

```lean
theorem vote_rules : ∀ a b : Bool,
    majBit a a b = a ∧ majBit a b a = a ∧ majBit b a a = a := …
```

**theorem** `Factored418.shared_voter` (proof elided · prova elidida)

```lean
theorem shared_voter : ∀ a b c d e f : Bool,
    (a = majBit a b c ∧ d = majBit d e f) ∨
    (b = majBit a b c ∧ e = majBit d e f) ∨
    (c = majBit a b c ∧ f = majBit d e f) := …
```

**theorem** `Factored418.fits_pairs` (proof elided · prova elidida)

```lean
theorem fits_pairs {R : Word I → Prop} {x : Word I} (h : R x) : shadow R x := …
```

**theorem** `Factored418.majority_fits` (proof elided · prova elidida)

```lean
theorem majority_fits {R : Word I → Prop} {a b c : Word I}
    (ha : R a) (hb : R b) (hc : R c) : shadow R (vote a b c) := …
```

**theorem** `Factored418.lift_agreement` (proof elided · prova elidida)

```lean
theorem lift_agreement {R : Word I → Prop} {x : Word I} (h : Closed3 R)
    (hx : shadow R x) (n : Nat) (is : List I) (hn : is.length ≤ n) :
    ∃ w, R w ∧ ∀ i ∈ is, w i = x i := …
```

**theorem** `Factored418.pair_exact_iff` (proof elided · prova elidida)

```lean
theorem pair_exact_iff (R : Word I → Prop) (ids : List I) (all : ∀ i, i ∈ ids) :
    (∀ x, R x ↔ shadow R x) ↔ Closed3 R := …
```

**theorem** `Factored418.positive_or_not_closed` (proof elided · prova elidida)

```lean
theorem positive_or_not_closed :
    ¬Closed3 (fun w : Word (Fin 3) => w 0 || w 1 || w 2) := …
```

### `TGLExt.Fatoracao418.OneEntry` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/OneEntry.lean)

> A globally feasible CNF. The support of ONE prescribed pair encodes
>     arbitrary SAT. Preprocessing cannot be charged as a single table lookup.

**def** `Factored418.guardRow`

```lean
def guardRow (c : Cl) : Cl :=
  (0,false) :: (1,false) :: liftRow (liftRow c)
```

**def** `Factored418.guarded`

```lean
def guarded (f : Fm) := f.map guardRow
```

**theorem** `Factored418.guarded_read` (proof elided · prova elidida)

```lean
theorem guarded_read (f : Fm) (a b : Bool) (w : List Bool) :
    verificaNaFita (guarded f) (a::b::w) =
      (!a || !b || verificaNaFita f w) := …
```

**def** `Factored418.pairEntry`

```lean
def pairEntry (g : Fm) (a b : Bool) : Prop :=
  ∃ w : List Bool, verificaNaFita g (a::b::w) = true
```

**theorem** `Factored418.pair_support` (proof elided · prova elidida)

```lean
theorem pair_support (f : Fm) (a b : Bool) :
    pairEntry (guarded f) a b ↔ a = false ∨ b = false ∨ satisfazivel f := …
```

**theorem** `Factored418.guarded_feasible` (proof elided · prova elidida)

```lean
theorem guarded_feasible (f : Fm) : satisfazivel (guarded f) := …
```

**theorem** `Factored418.pair_decides` (proof elided · prova elidida)

```lean
theorem pair_decides (f : Fm) :
    pairEntry (guarded f) true true ↔ decideSAT f = true := …
```

**theorem** `Factored418.guard_charge` (proof elided · prova elidida)

```lean
theorem guard_charge (c : Cl) : (codificaClausula (guardRow c)).length =
    (codificaClausula c).length + 2*c.length + 3 := …
```

**theorem** `Factored418.guard_mass` (proof elided · prova elidida)

```lean
theorem guard_mass (f : Fm) :
    mass (guarded f) = mass f + 2*f.flatten.length + 3*f.length := …
```

**theorem** `Factored418.input_symbols` (proof elided · prova elidida)

```lean
theorem input_symbols (f : Fm) : f.flatten.length + f.length ≤ mass f := …
```

**theorem** `Factored418.guarded_linear` (proof elided · prova elidida)

```lean
theorem guarded_linear (f : Fm) : size (guarded f) ≤ 4*size f := …
```

**theorem** `Factored418.one_entry_reduction` (proof elided · prova elidida)

```lean
theorem one_entry_reduction (f : Fm) :
    satisfazivel (guarded f) ∧ size (guarded f) ≤ 4 * size f ∧
    (pairEntry (guarded f) true true ↔ decideSAT f = true) := …
```

### `TGLExt.Fatoracao418.PairProjection` · v419 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/PairProjection.lean)

> # Size of the exact CNF projection of an OR of pairs
>
> The cost is the number of written clauses, including repeated clauses.
> Negative literals are allowed. The lower bound applies to exact pointwise
> equivalence on the original variables. An existential encoding and a direct
> pair scan give contrasting upper bounds for two different tasks.

**abbrev** `TGLExt.PairProjection418.Clause`

```lean
abbrev Clause (A : Type) := List (A × Bool)
```

**abbrev** `TGLExt.PairProjection418.CNF`

```lean
abbrev CNF (A : Type) := List (Clause A)
```

**abbrev** `TGLExt.PairProjection418.Var`

```lean
abbrev Var (k : ℕ) := Fin k × Bool
```

**abbrev** `TGLExt.PairProjection418.Input`

```lean
abbrev Input (k : ℕ) := Var k → Bool
```

**def** `TGLExt.PairProjection418.hit`

> A sign bit true denotes a positive literal.

```lean
def hit (x : A → Bool) (C : Clause A) : Prop := ∃ p ∈ C, x p.1 = p.2
```

**def** `TGLExt.PairProjection418.sat`

```lean
def sat (x : A → Bool) (f : CNF A) : Prop := ∀ C ∈ f, hit x C
```

**def** `TGLExt.PairProjection418.target`

```lean
def target (x : Input k) : Prop := ∃ i, x (i,false) = true ∧ x (i,true) = true
```

**def** `TGLExt.PairProjection418.boundary`

```lean
def boundary (u : Fin k → Bool) : Input k :=
  fun p => if p.2 then !(u p.1) else u p.1
```

**def** `TGLExt.PairProjection418.merge`

```lean
def merge (x y : A → Bool) : A → Bool := fun i => x i || y i
```

**theorem** `TGLExt.PairProjection418.boundary_rejected` (proof elided · prova elidida)

```lean
theorem boundary_rejected (u : Fin k → Bool) : ¬ target (boundary u) := …
```

**theorem** `TGLExt.PairProjection418.merge_hit` (proof elided · prova elidida)

```lean
theorem merge_hit (x y : A → Bool) (C : Clause A) (h : hit (merge x y) C) :
    hit x C ∨ hit y C := …
```

**theorem** `TGLExt.PairProjection418.merge_accepted` (proof elided · prova elidida)

```lean
theorem merge_accepted (u v : Fin k → Bool) (h : u ≠ v) :
    target (merge (boundary u) (boundary v)) := …
```

**theorem** `TGLExt.PairProjection418.auxiliary_free_lower` (proof elided · prova elidida)

> Any equivalent signed CNF on the original 2k variables needs 2^k clauses.

```lean
theorem auxiliary_free_lower (f : CNF (Var k)) (spec : ∀ x, sat x f ↔ target x) :
    2 ^ k ≤ f.length := …
```

**def** `TGLExt.PairProjection418.choiceClause`

```lean
def choiceClause (u : Fin k → Bool) : Clause (Var k) :=
  (List.finRange k).map fun i => ((i,u i),true)
```

**def** `TGLExt.PairProjection418.flat`

```lean
noncomputable def flat (k : ℕ) : CNF (Var k) :=
  (Finset.univ : Finset (Fin k → Bool)).toList.map choiceClause
```

**theorem** `TGLExt.PairProjection418.flat_size` (proof elided · prova elidida)

```lean
theorem flat_size (k : ℕ) : (flat k).length = 2 ^ k := …
```

**theorem** `TGLExt.PairProjection418.flat_spec` (proof elided · prova elidida)

```lean
theorem flat_spec (x : Input k) : sat x (flat k) ↔ target x := …
```

**abbrev** `TGLExt.PairProjection418.Lifted`

```lean
abbrev Lifted (k : ℕ) := Sum (Var k) (Fin k)
```

**def** `TGLExt.PairProjection418.assign`

```lean
def assign (x : Input k) (z : Fin k → Bool) : Lifted k → Bool := Sum.elim x z
```

**def** `TGLExt.PairProjection418.selector`

```lean
def selector (k : ℕ) : Clause (Lifted k) :=
  (List.finRange k).map fun i => (Sum.inr i,true)
```

**def** `TGLExt.PairProjection418.guard`

```lean
def guard (s : Bool) (i : Fin k) : Clause (Lifted k) :=
  [(Sum.inr i,false),(Sum.inl (i,s),true)]
```

**def** `TGLExt.PairProjection418.named`

```lean
def named (k : ℕ) : CNF (Lifted k) :=
  selector k :: ((List.finRange k).map (guard false) ++ (List.finRange k).map (guard true))
```

**theorem** `TGLExt.PairProjection418.named_size` (proof elided · prova elidida)

```lean
theorem named_size (k : ℕ) : (named k).length = 2*k + 1 := …
```

**theorem** `TGLExt.PairProjection418.guard_literals` (proof elided · prova elidida)

```lean
theorem guard_literals (s : Bool) (is : List (Fin k)) :
    (is.map (guard s)).flatten.length = 2 * is.length := …
```

**theorem** `TGLExt.PairProjection418.named_literals` (proof elided · prova elidida)

```lean
theorem named_literals (k : ℕ) : (named k).flatten.length = 5*k := …
```

**theorem** `TGLExt.PairProjection418.selector_hit` (proof elided · prova elidida)

```lean
theorem selector_hit (x : Input k) (z : Fin k → Bool) :
    hit (assign x z) (selector k) ↔ ∃ i, z i = true := …
```

**theorem** `TGLExt.PairProjection418.guard_hit` (proof elided · prova elidida)

```lean
theorem guard_hit (x : Input k) (z : Fin k → Bool) (s : Bool) (i : Fin k) :
    hit (assign x z) (guard s i) ↔ (z i = true → x (i,s) = true) := …
```

**theorem** `TGLExt.PairProjection418.named_spec` (proof elided · prova elidida)

```lean
theorem named_spec (x : Input k) (z : Fin k → Bool) :
    sat (assign x z) (named k) ↔
    (∃ i, z i = true) ∧ (∀ i, z i = true → x (i,false) = true) ∧
      (∀ i, z i = true → x (i,true) = true) := …
```

**theorem** `TGLExt.PairProjection418.existential_bridge` (proof elided · prova elidida)

```lean
theorem existential_bridge (x : Input k) :
    (∃ z, sat (assign x z) (named k)) ↔ target x := …
```

**def** `TGLExt.PairProjection418.scan`

```lean
def scan (x : Input k) : List (Fin k) → Bool × ℕ
  | [] => (false,0)
  | i :: is =>
    if x (i,false) && x (i,true) then (true,1)
    else let rest := scan x is; (rest.1,rest.2+1)
```

**theorem** `TGLExt.PairProjection418.scan_spec` (proof elided · prova elidida)

```lean
theorem scan_spec (x : Input k) (is : List (Fin k)) :
    ((scan x is).1 = true ↔ ∃ i ∈ is, x (i,false) = true ∧ x (i,true) = true) ∧
    (scan x is).2 ≤ is.length := …
```

**theorem** `TGLExt.PairProjection418.decide_pairs` (proof elided · prova elidida)

```lean
theorem decide_pairs (x : Input k) :
    ((scan x (List.finRange k)).1 = true ↔ target x) ∧
    (scan x (List.finRange k)).2 ≤ k := …
```

### `TGLExt.Fatoracao418.ParityProjection` · v419 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/ParityProjection.lean)

> # Exact parity projections and elimination of one shared bit
>
> The support is any finite set of variables. A formula may use signed
> literals. Equivalence here is pointwise on every assignment, with no
> existentially hidden inputs. The bound does not concern SAT decision time.

**def** `TGLExt.ParityProjection418.bit`

```lean
def bit (n : ℕ) : Bool := decide (n % 2 = 1)
```

**def** `TGLExt.ParityProjection418.parity`

```lean
def parity (s : Finset A) (x : A → Bool) : Bool :=
  bit (∑ i ∈ s, (x i).toNat)
```

**theorem** `TGLExt.ParityProjection418.bit_add` (proof elided · prova elidida)

```lean
theorem bit_add (m n : ℕ) : bit (m+n) = (bit m ^^ bit n) := …
```

**theorem** `TGLExt.ParityProjection418.bit_bool` (proof elided · prova elidida)

```lean
theorem bit_bool (b : Bool) : bit b.toNat = b := …
```

**theorem** `TGLExt.ParityProjection418.split_at` (proof elided · prova elidida)

```lean
theorem split_at {s : Finset A} {i : A} (hi : i ∈ s) (x : A → Bool) :
    parity s x = (x i ^^ parity (s.erase i) x) := …
```

**theorem** `TGLExt.ParityProjection418.update_at` (proof elided · prova elidida)

```lean
theorem update_at {s : Finset A} {i : A} (hi : i ∈ s) (x : A → Bool) (v : Bool) :
    parity s (Function.update x i v) = (v ^^ parity (s.erase i) x) := …
```

**theorem** `TGLExt.ParityProjection418.change_bit` (proof elided · prova elidida)

```lean
theorem change_bit {s : Finset A} {i : A} (hi : i ∈ s) (x : A → Bool) (v : Bool)
    (ne : x i ≠ v) : parity s (Function.update x i v) = !(parity s x) := …
```

**theorem** `TGLExt.ParityProjection418.mix_hit` (proof elided · prova elidida)

> Mixing one coordinate cannot make a signed clause true if both endpoints fail it.

```lean
theorem mix_hit (x y : A → Bool) (C : Clause A) (i : A)
    (h : hit (Function.update x i (y i)) C) : hit x C ∨ hit y C := …
```

**theorem** `TGLExt.ParityProjection418.one_rejection` (proof elided · prova elidida)

> A clause which is valid at the requested parity can miss at most one
> assignment on the active support.

```lean
theorem one_rejection {s : Finset A} {r : Bool} {C : Clause A}
    (valid : ∀ x, parity s x = r → hit x C)
    (x y : A → Bool) (hx : parity s x = !r) (mx : ¬ hit x C) (my : ¬ hit y C) :
    ∀ i ∈ s, x i = y i := …
```

**def** `TGLExt.ParityProjection418.fill`

```lean
def fill (s : Finset A) (u : (↑s : Type) → Bool) : A → Bool :=
  fun j => if h : j ∈ s then u ⟨j,h⟩ else false
```

**def** `TGLExt.ParityProjection418.rejected`

> An arbitrary assignment on all but the pivot bit has a unique parity completion.
> This definition chooses the rejecting completion.

```lean
def rejected (s : Finset A) (pivot : A) (r : Bool)
    (u : (↑(s.erase pivot) : Type) → Bool) : A → Bool :=
  let x := fill (s.erase pivot) u
  Function.update x pivot ((!r) ^^ parity (s.erase pivot) x)
```

**theorem** `TGLExt.ParityProjection418.rejected_parity` (proof elided · prova elidida)

```lean
theorem rejected_parity (s : Finset A) (pivot : A) (hp : pivot ∈ s) (r : Bool)
    (u : (↑(s.erase pivot) : Type) → Bool) : parity s (rejected s pivot r u) = !r := …
```

**theorem** `TGLExt.ParityProjection418.rejected_reads` (proof elided · prova elidida)

```lean
theorem rejected_reads (s : Finset A) (pivot : A) (r : Bool)
    (u : (↑(s.erase pivot) : Type) → Bool) (i : (↑(s.erase pivot) : Type)) :
    rejected s pivot r u i.val = u i := …
```

**theorem** `TGLExt.ParityProjection418.parity_lower` (proof elided · prova elidida)

> Every auxiliary-free CNF for either parity on h+1 active bits has ≥ 2^h clauses.

```lean
theorem parity_lower (s : Finset A) (r : Bool) (f : CNF A) (h : ℕ)
    (card : s.card = h + 1) (spec : ∀ x, sat x f ↔ parity s x = r) :
    2^h ≤ f.length := …
```

**theorem** `TGLExt.ParityProjection418.full_parity_lower` (proof elided · prova elidida)

```lean
theorem full_parity_lower (h : ℕ) (r : Bool) (f : CNF (Fin (h+1)))
    (spec : ∀ x, sat x f ↔ parity Finset.univ x = r) : 2^h ≤ f.length := …
```

**def** `TGLExt.ParityProjection418.survivors`

```lean
def survivors (s t : Finset A) : Finset A := (s ∪ t) \ (s ∩ t)
```

**theorem** `TGLExt.ParityProjection418.survivors_parity` (proof elided · prova elidida)

```lean
theorem survivors_parity (s t : Finset A) (x : A → Bool) :
    parity (survivors s t) x = (parity s x ^^ parity t x) := …
```

**theorem** `TGLExt.ParityProjection418.erase_shared` (proof elided · prova elidida)

```lean
theorem erase_shared {s t : Finset A} {i : A} (hs : i ∈ s) (ht : i ∈ t) :
    survivors (s.erase i) (t.erase i) = survivors s t := …
```

**theorem** `TGLExt.ParityProjection418.fuse_bits` (proof elided · prova elidida)

```lean
theorem fuse_bits (a b r q : Bool) :
    (∃ z : Bool, (z ^^ a) = r ∧ (z ^^ b) = q) ↔ (a ^^ b) = (r ^^ q) := …
```

**theorem** `TGLExt.ParityProjection418.fuse_shared` (proof elided · prova elidida)

> Eliminate the shared variable by existential projection.

```lean
theorem fuse_shared {s t : Finset A} {i : A} (hs : i ∈ s) (ht : i ∈ t)
    (x : A → Bool) (r q : Bool) :
    (∃ z : Bool, parity s (Function.update x i z) = r ∧
      parity t (Function.update x i z) = q) ↔ parity (survivors s t) x = (r ^^ q) := …
```

**theorem** `TGLExt.ParityProjection418.fused_lower` (proof elided · prova elidida)

> The projection cannot be replaced pointwise by a shorter signed CNF.

```lean
theorem fused_lower {s t : Finset A} {i : A} (hs : i ∈ s) (ht : i ∈ t)
    (r q : Bool) (f : CNF A) (h : ℕ) (card : (survivors s t).card = h+1)
    (spec : ∀ x, sat x f ↔ ∃ z : Bool, parity s (Function.update x i z) = r ∧
       parity t (Function.update x i z) = q) :
    2^h ≤ f.length := …
```

### `TGLExt.Fatoracao418.Trap` · v419 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/Trap.lean)

> A compact family forcing exponentially many paid splits in the fixed order.
>     No statement about the lower complexity of deciding SAT.

**def** `Factored418.high`

```lean
def high (k : ℕ) (f : Fm) := ∀ c ∈ f, ∀ p ∈ c, k ≤ p.1
```

**def** `Factored418.liftRow`

```lean
def liftRow (c : Cl) : Cl := c.map fun p => (p.1+1,p.2)
```

**def** `Factored418.liftAll`

```lean
def liftAll (f : Fm) : Fm := f.map liftRow
```

**def** `Factored418.walls`

```lean
def walls (k : ℕ) : Fm := [[(k,true),(k+1,true)],[(k,false),(k+1,false)]]
```

**def** `Factored418.gadget`

```lean
def gadget (k : ℕ) : Fm :=
  [[(0,true),(k,true),(k+1,false)],[(0,true),(k,false),(k+1,true)],
   [(0,true),(k,false),(k+1,false)],[(0,false),(k,true),(k+1,true)],
   [(0,false),(k,true),(k+1,false)],[(0,false),(k,false),(k+1,true)]]
```

**def** `Factored418.bunch`

```lean
def bunch : ℕ → Fm
  | 0 => []
  | k+1 => gadget (k+1) ++ liftAll (bunch k)
```

**def** `Factored418.trap`

```lean
def trap (k : ℕ) := walls k ++ bunch k
```

**theorem** `Factored418.side_add` (proof elided · prova elidida)

```lean
theorem side_add (b : Bool) (f g : Fm) :
    side b (f ++ g) = side b f ++ side b g := …
```

**theorem** `Factored418.fixed_add` (proof elided · prova elidida)

```lean
theorem fixed_add (b : Bool) (f g : Fm) :
    fixa b (f ++ g) = fixa b f ++ fixa b g := …
```

**theorem** `Factored418.lift_high` (proof elided · prova elidida)

```lean
theorem lift_high (f : Fm) : high 1 (liftAll f) := …
```

**theorem** `Factored418.no_side` (proof elided · prova elidida)

```lean
theorem no_side (k : ℕ) (b : Bool) (f : Fm) (hf : high (k+1) f) :
    side b f = [] := …
```

**theorem** `Factored418.high_down` (proof elided · prova elidida)

```lean
theorem high_down (k : ℕ) (b : Bool) (f : Fm) (hf : high (k+1) f) :
    high k (fixa b f) := …
```

**theorem** `Factored418.shift_back` (proof elided · prova elidida)

```lean
theorem shift_back (b : Bool) (f : Fm) : fixa b (liftAll f) = f := …
```

**theorem** `Factored418.fixed_gadget` (proof elided · prova elidida)

```lean
theorem fixed_gadget (k : ℕ) (b : Bool) : high k (fixa b (gadget (k+1))) := …
```

**theorem** `Factored418.branch_gadget` (proof elided · prova elidida)

```lean
theorem branch_gadget (k : ℕ) (b : Bool) :
    (side b (gadget (k+1))).length = 3 := …
```

**theorem** `Factored418.trap_forced` (proof elided · prova elidida)

```lean
theorem trap_forced (k : ℕ) (pad : Fm) (h : high k pad) :
    forced k (pad ++ bunch k) := …
```

**theorem** `Factored418.trap_length` (proof elided · prova elidida)

```lean
theorem trap_length (k : ℕ) : (trap k).length = 2 + 6*k := …
```

**theorem** `Factored418.trap_cost` (proof elided · prova elidida)

```lean
theorem trap_cost (k : ℕ) :
    2^k ≤ (readRaw (trap k)).leaves ∧ 2^k ≤ (readRaw (trap k)).cost := …
```

**theorem** `Factored418.trap_unsat` (proof elided · prova elidida)

```lean
theorem trap_unsat (k : ℕ) : decideSAT (trap (k+1)) = false := …
```

**theorem** `Factored418.lift_charge` (proof elided · prova elidida)

```lean
theorem lift_charge (c : Cl) : (codificaClausula (liftRow c)).length =
    (codificaClausula c).length + c.length := …
```

**theorem** `Factored418.lift_mass` (proof elided · prova elidida)

```lean
theorem lift_mass (f : Fm) : mass (liftAll f) = mass f + f.flatten.length := …
```

**theorem** `Factored418.plus_mass` (proof elided · prova elidida)

```lean
theorem plus_mass (f g : Fm) : mass (f ++ g) = mass f + mass g := …
```

**theorem** `Factored418.bunch_units` (proof elided · prova elidida)

```lean
theorem bunch_units (k : ℕ) : (bunch k).flatten.length = 18*k := …
```

**theorem** `Factored418.bunch_mass` (proof elided · prova elidida)

```lean
theorem bunch_mass (k : ℕ) : mass (bunch k) = 15*k^2 + 27*k := …
```

**theorem** `Factored418.tape_size` (proof elided · prova elidida)

```lean
theorem tape_size (k : ℕ) : size (trap k) = 15*k^2+31*k+10 := …
```

**def** `Factored418.swapFirst`

```lean
def swapFirst (k i : ℕ) : ℕ := if i = k then 0 else if i = 0 then k else i
```

**def** `Factored418.relabel`

```lean
def relabel (k : ℕ) (f : Fm) : Fm :=
  f.map fun c => c.map fun p => (swapFirst k p.1,p.2)
```

**theorem** `Factored418.involution` (proof elided · prova elidida)

```lean
theorem involution (k i : ℕ) : swapFirst k (swapFirst k i) = i := …
```

**theorem** `Factored418.pull_back` (proof elided · prova elidida)

```lean
theorem pull_back (k : ℕ) (f : Fm) (h : satisfazivel (relabel k f)) :
    satisfazivel f := …
```

**theorem** `Factored418.swap_preserves` (proof elided · prova elidida)

```lean
theorem swap_preserves (k : ℕ) (f : Fm) : decideSAT (relabel k f) = decideSAT f := …
```

**theorem** `Factored418.common_letter` (proof elided · prova elidida)

```lean
theorem common_letter (k : ℕ) (c : Cl) (hc : c ∈ bunch k) :
    c.length = 3 ∧ ∃ b, (k,b) ∈ c := …
```

**theorem** `Factored418.trap_first_hits` (proof elided · prova elidida)

```lean
theorem trap_first_hits (k : ℕ) : FirstHits (relabel k (trap k)) := …
```

**theorem** `Factored418.trap_expensive` (proof elided · prova elidida)

```lean
theorem trap_expensive (k : ℕ) :
    cheapTest (relabel (k+1) (trap (k+1))) = false := …
```

**theorem** `Factored418.two_orders` (proof elided · prova elidida)

```lean
theorem two_orders (k : ℕ) :
    let f := …
```

### `TGLExt.Fatoracao418.Woven` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/Woven.lean)

**def** `Factored418.nae`

> A positive triple and the same triple with all literals negated.

```lean
def nae (a b c : Bool) : Bool :=
  (a || b || c) && (!a || !b || !c)
```

**def** `Factored418.packet`

```lean
def packet (a b c d e f g : Bool) : Bool :=
  nae b d f && nae b e g && nae a d e &&
  nae a f g && nae c d g && nae c e f
```

**theorem** `Factored418.packet_locally` (proof elided · prova elidida)

```lean
theorem packet_locally : ∀ a b c d e f g : Bool,
    packet a b c d e f g = true → a = b ∧ b = c := …
```

**theorem** `Factored418.packet_extension` (proof elided · prova elidida)

```lean
theorem packet_extension : ∀ a : Bool,
    packet a a a (!a) (!a) (!a) (!a) = true := …
```

**theorem** `Factored418.block_projection` (proof elided · prova elidida)

```lean
theorem block_projection (a b c : Bool) :
    (∃ d e f g, packet a b c d e f g = true) ↔ a = b ∧ b = c := …
```

**def** `Factored418.wovenLink`

```lean
def wovenLink (a x : Bool) : Prop :=
  ∃ b c d e f g, packet a b c d e f g = true ∧ nae b c x = true
```

**theorem** `Factored418.woven_link` (proof elided · prova elidida)

```lean
theorem woven_link (a x : Bool) : wovenLink a x ↔ x = !a := …
```

**def** `Factored418.wovenChain`

```lean
def wovenChain : Nat → Bool → Bool → Prop
  | 0, a, x => x = a
  | n+1, a, x => ∃ b, wovenLink a b ∧ wovenChain n b x
```

**theorem** `Factored418.paired_steps` (proof elided · prova elidida)

```lean
theorem paired_steps (n : Nat) (a x : Bool) :
    wovenChain (n+2) a x ↔ wovenChain n a x := …
```

**theorem** `Factored418.woven_even` (proof elided · prova elidida)

```lean
theorem woven_even (k : Nat) (a : Bool) : wovenChain (2*k) a a := …
```

**theorem** `Factored418.woven_odd` (proof elided · prova elidida)

```lean
theorem woven_odd (k : Nat) (a : Bool) : ¬wovenChain (2*k+1) a a := …
```

### `TGLExt.Fecho418.Bridge` · v419 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fecho418/Bridge.lean)

> Check four signed clauses before learning an XOR row. Sum the discovered
>     equations by cancelling equal indices. Only an odd closed sum emits ⊥.
>     This is one sufficient certificate, not an exhaustive Gaussian solver.

**structure** `ParityBridge418.Triple`

```lean
structure Triple where
  i : ℕ
  j : ℕ
  k : ℕ
  rhs : Bool
```

**def** `ParityBridge418.block`

```lean
def block (t : Triple) := vertex t.rhs t.i t.j t.k
```

**def** `ParityBridge418.propose`

```lean
def propose (c : Row) : Option Triple :=
  match c with
  | [(i,true),(j,true),(k,b)] => some ⟨i,j,k,b⟩
  | _ => none
```

**def** `ParityBridge418.candidates`

```lean
def candidates : Formula → List Triple
  | [] => []
  | c :: f => match propose c with
    | none => candidates f
    | some t => t :: candidates f
```

**def** `ParityBridge418.extract`

```lean
def extract (f : Formula) : List Triple :=
  (candidates f).filter fun t => (block t).all fun c => f.contains c
```

**def** `ParityBridge418.bitAt`

```lean
def bitAt (w : List Bool) (i : ℕ) := w[i]?.getD false
```

**def** `ParityBridge418.holds`

```lean
def holds (w : List Bool) (t : Triple) : Prop :=
  ((bitAt w t.i ^^ bitAt w t.j) ^^ bitAt w t.k) = t.rhs
```

**theorem** `ParityBridge418.extraction` (proof elided · prova elidida)

```lean
theorem extraction (w : List Bool) (f : Formula) (hw : verificaNaFita f w = true) :
    ∀ t ∈ extract f, holds w t := …
```

**def** `ParityBridge418.toggle`

```lean
def toggle (x : ℕ) : List ℕ → List ℕ
  | [] => [x]
  | y::ys => if x = y then ys else y :: toggle x ys
```

**def** `ParityBridge418.value`

```lean
def value (w : List Bool) : List ℕ → Bool
  | [] => false
  | y::ys => bitAt w y ^^ value w ys
```

**theorem** `ParityBridge418.cancel_bit` (proof elided · prova elidida)

```lean
theorem cancel_bit : ∀ a b : Bool, (a ^^ (a ^^ b)) = b := …
```

**theorem** `ParityBridge418.commute_bit` (proof elided · prova elidida)

```lean
theorem commute_bit : ∀ a b c : Bool, (a ^^ (b ^^ c)) = (b ^^ (a ^^ c)) := …
```

**theorem** `ParityBridge418.associate_bit` (proof elided · prova elidida)

```lean
theorem associate_bit : ∀ a b c d : Bool,
    (a ^^ (b ^^ (c ^^ d))) = (((a ^^ b) ^^ c) ^^ d) := …
```

**theorem** `ParityBridge418.toggle_value` (proof elided · prova elidida)

```lean
theorem toggle_value (w : List Bool) (x : ℕ) (xs : List ℕ) :
    value w (toggle x xs) = (bitAt w x ^^ value w xs) := …
```

**def** `ParityBridge418.support`

```lean
def support : List Triple → List ℕ
  | [] => []
  | t::ts => toggle t.i (toggle t.j (toggle t.k (support ts)))
```

**def** `ParityBridge418.charge`

```lean
def charge : List Triple → Bool
  | [] => false
  | t::ts => t.rhs ^^ charge ts
```

**theorem** `ParityBridge418.sum_equations` (proof elided · prova elidida)

```lean
theorem sum_equations (w : List Bool) (ts : List Triple)
    (h : ∀ t ∈ ts, holds w t) : value w (support ts) = charge ts := …
```

**def** `ParityBridge418.signal`

```lean
def signal (f : Formula) : Bool :=
  let ts := extract f
  (support ts).isEmpty && charge ts
```

**theorem** `ParityBridge418.signal_sound` (proof elided · prova elidida)

```lean
theorem signal_sound (f : Formula) (h : signal f = true) : ¬ satisfazivel f := …
```

**def** `ParityBridge418.step`

> Stop the ordinary round as soon as the checked certificate closes.

```lean
def step (k n : ℕ) (f : Formula) : Formula :=
  if signal f then [] :: f else passoK k n f
```

**def** `ParityBridge418.iterate`

```lean
def iterate (k n : ℕ) : ℕ → Formula → Formula
  | 0, f => f
  | t+1, f => step k n (iterate k n t f)
```

**theorem** `ParityBridge418.step_models` (proof elided · prova elidida)

```lean
theorem step_models (k n : ℕ) (f : Formula) (w : List Bool) :
    verificaNaFita (step k n f) w = true ↔ verificaNaFita f w = true := …
```

**theorem** `ParityBridge418.iterate_models` (proof elided · prova elidida)

```lean
theorem iterate_models (k n t : ℕ) (f : Formula) (w : List Bool) :
    verificaNaFita (iterate k n t f) w = true ↔ verificaNaFita f w = true := …
```

**theorem** `ParityBridge418.iterate_sound` (proof elided · prova elidida)

```lean
theorem iterate_sound (k n t : ℕ) (f : Formula) (he : [] ∈ iterate k n t f) :
    ¬ satisfazivel f := …
```

**theorem** `ParityBridge418.tetra_certificate` (proof elided · prova elidida)

```lean
theorem tetra_certificate : (extract (tetra true)).length = 4 ∧
    support (extract (tetra true)) = [] ∧ charge (extract (tetra true)) = true ∧
    signal (tetra true) = true ∧ signal (tetra false) = false := …
```

**theorem** `ParityBridge418.strict_gain` (proof elided · prova elidida)

```lean
theorem strict_gain :
    ([] : Row) ∈ iterate 3 6 1 (tetra true) ∧
    (∀ t, ([] : Row) ∉ sucK 3 6 t (tetra true)) ∧
    (∀ t, ([] : Row) ∉ iterate 3 6 t (tetra false)) := …
```

**def** `ParityBridge418.budget`

> Counting unit: row comparison, index scan or list step. Every search
>     reserves the entire corresponding list, even on a successful early stop.

```lean
def budget (f : Formula) : ℕ :=
  f.length + 4 * (candidates f).length * f.length +
  (extract f).length * (3 * (3 * (extract f).length + 1) + 1) + 1
```

**theorem** `ParityBridge418.candidates_bound` (proof elided · prova elidida)

```lean
theorem candidates_bound (f : Formula) : (candidates f).length ≤ f.length := …
```

**theorem** `ParityBridge418.budget_bound` (proof elided · prova elidida)

```lean
theorem budget_bound (f : Formula) : budget f ≤ 13*f.length^2 + 5*f.length + 1 := …
```

**theorem** `ParityBridge418.toggle_length` (proof elided · prova elidida)

```lean
theorem toggle_length (i : ℕ) (xs : List ℕ) :
    (toggle i xs).length ≤ xs.length + 1 := …
```

**theorem** `ParityBridge418.support_length` (proof elided · prova elidida)

```lean
theorem support_length (ts : List Triple) :
    (support ts).length ≤ 3 * ts.length := …
```

**theorem** `ParityBridge418.tetra_price` (proof elided · prova elidida)

```lean
theorem tetra_price : budget (tetra true) = 433 := …
```

### `TGLExt.Fecho418.Covered` · v419 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fecho418/Covered.lean)

> A sufficient finite closure test. Implicit upward closure includes all tautologies.
>     It is used only in the proof. The concrete test scans the input pairs.

**def** `Covered418.raised`

```lean
def raised (f : Form) : Set Row :=
  {c | (∃ a ∈ f, a ⊆ c) ∨ (∃ i : ℕ, (i,true) ∈ c ∧ (i,false) ∈ c)}
```

**def** `Covered418.covered`

```lean
def covered (n : ℕ) (f : Form) : Prop :=
  ∀ i < n, ∀ a ∈ f, ∀ b ∈ f, (i,true) ∈ a → (i,false) ∈ b →
    resolvente i a b ∈ raised f
```

**def** `Covered418.bounded`

```lean
def bounded (n : ℕ) (f : Form) : Prop := ∀ a ∈ f, ∀ x ∈ a, x.1 < n
```

**theorem** `Covered418.up` (proof elided · prova elidida)

```lean
theorem up (hc : c ∈ raised f) (sub : c ⊆ d) : d ∈ raised f := …
```

**theorem** `Covered418.self` (proof elided · prova elidida)

```lean
theorem self (ha : a ∈ f) : a ∈ raised f := …
```

**theorem** `Covered418.keep_left` (proof elided · prova elidida)

```lean
theorem keep_left {x : ℕ × Bool} (hx : x ∈ c) (hn : x ≠ (i,true)) :
    x ∈ resolvente i c d := …
```

**theorem** `Covered418.keep_right` (proof elided · prova elidida)

```lean
theorem keep_right {x : ℕ × Bool} (hx : x ∈ d) (hn : x ≠ (i,false)) :
    x ∈ resolvente i c d := …
```

**theorem** `Covered418.monotone_resolve` (proof elided · prova elidida)

```lean
theorem monotone_resolve (i : ℕ) (ac : a ⊆ c) (bd : b ⊆ d) :
    resolvente i a b ⊆ resolvente i c d := …
```

**theorem** `Covered418.base_resolve` (proof elided · prova elidida)

```lean
theorem base_resolve (h : covered n f) (hi : i < n) (ha : a ∈ f) (hb : b ∈ f) :
    resolvente i a b ∈ raised f := …
```

**theorem** `Covered418.raised_saturated` (proof elided · prova elidida)

```lean
theorem raised_saturated (h : covered n f) : saturado n (raised f) := …
```

**theorem** `Covered418.model_of_covered` (proof elided · prova elidida)

```lean
theorem model_of_covered (hb : bounded n f) (h : covered n f) (hne : ([] : Row) ∉ f) :
    ∃ w : List Bool, w.length = n ∧ verificaNaFita f w = true := …
```

**theorem** `Covered418.decision` (proof elided · prova elidida)

```lean
theorem decision (hb : bounded n f) (h : covered n f) :
    satisfazivel f ↔ ([] : Row) ∉ f := …
```

**theorem** `Covered418.units_covered` (proof elided · prova elidida)

```lean
theorem units_covered (n : ℕ) : covered n (units n) := …
```

**theorem** `Covered418.positive_decided` (proof elided · prova elidida)

```lean
theorem positive_decided (n : ℕ) :
    ∃ w : List Bool, w.length = n ∧ verificaNaFita (units n) w = true := …
```

**def** `Covered418.checkRow`

```lean
def checkRow (g : Form) (r : Row) : Bool :=
  (g.any fun p => p.all fun x => r.contains x) ||
  (r.any fun x => r.contains (x.1,true) && r.contains (x.1,false))
```

**theorem** `Covered418.row_spec` (proof elided · prova elidida)

```lean
theorem row_spec : checkRow f c = true ↔ c ∈ raised f := …
```

**def** `Covered418.check`

```lean
def check (m : ℕ) (g : Form) : Bool :=
  (List.range m).all fun j => g.all fun p => g.all fun q =>
    if (j,true) ∈ p ∧ (j,false) ∈ q then checkRow g (resolvente j p q) else true
```

**theorem** `Covered418.check_spec` (proof elided · prova elidida)

```lean
theorem check_spec : check n f = true ↔ covered n f := …
```

**theorem** `Covered418.units_pass` (proof elided · prova elidida)

```lean
theorem units_pass (n : ℕ) : check n (units n) = true := …
```

### `TGLExt.Fecho418.NoCut` · v419 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fecho418/NoCut.lean)

> # O fecho é completo onde o truncamento não corta
>
> Resposta em teorema à pergunta «o fecho truncado é completo onde?».
>
> * `saturado n S`: `S` é sucessor de si mesmo, isto é, já contém a seta entre duas cláusulas
>   suas em toda letra abaixo de `n`.
> * `★ o_saturado_sem_vazia_tem_leitura`: um conjunto saturado que não contém a cláusula
>   vazia tem uma leitura de `n` letras que cumpre todas as suas cláusulas sobre as `n`
>   primeiras letras. A leitura é construída letra por letra (`um_passo`).
> * `★ o_fecho_e_completo_onde_nao_corta`: se o truncamento em largura `k` não corta nenhuma
>   seta ao longo da sucessão, e a fórmula não tem Nome, a cláusula vazia aparece em alguma
>   sucessão.
> * `★ a_resposta_esta_na_sucessao`: nessa condição, a cláusula vazia aparece na sucessão se e
>   somente se a fórmula não tem Nome.
>
> O que NÃO está aqui: que o truncamento em largura pequena não corte. A hipótese `hnc` é
> exatamente a parede: ela vale quando `k` é grande o bastante para toda seta que aparece, e o
> número de cláusulas de largura até `k` é `(2n + 1)^k` (`OFechoComoProjecao`). Não há aqui
> cota do número de sucessões nem do custo de cada uma. `AFronteira` segue `[OPEN]`; sem
> sorry, sem axiom.

**theorem** `TGLExt.OFechoCompleto.Fecho418.cumpre_de_letra` (proof elided · prova elidida)

```lean
theorem cumpre_de_letra (w : List Bool) (C : Cl) (p : ℕ × Bool) (hp : p ∈ C)
    (h : w[p.1]? = some p.2) : cumpre w C = true := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.letra_de_cumpre` (proof elided · prova elidida)

```lean
theorem letra_de_cumpre (w : List Bool) (C : Cl) (h : cumpre w C = true) :
    ∃ p, p ∈ C ∧ w[p.1]? = some p.2 := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.ultima` (proof elided · prova elidida)

```lean
theorem ultima (w : List Bool) (b : Bool) (m : ℕ) (hm : w.length = m) :
    (w ++ [b])[m]? = some b := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.antes` (proof elided · prova elidida)

```lean
theorem antes (w : List Bool) (b : Bool) (i : ℕ) (hi : i < w.length) :
    (w ++ [b])[i]? = w[i]? := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.mem_tira` (proof elided · prova elidida)

```lean
theorem mem_tira (i : ℕ) (b : Bool) (C : Cl) (p : ℕ × Bool) (h : p ∈ tira i b C) :
    p ∈ C ∧ ¬ (p.1 = i ∧ p.2 = b) := …
```

**def** `TGLExt.OFechoCompleto.Fecho418.saturado`

> `S` é sucessor de si mesmo nas letras abaixo de `n`.

```lean
def saturado (n : ℕ) (S : Set Cl) : Prop :=
  ∀ i, i < n → ∀ C, C ∈ S → ∀ D, D ∈ S → resolvente i C D ∈ S
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.um_passo` (proof elided · prova elidida)

> A leitura ganha uma letra.

```lean
theorem um_passo (n : ℕ) (S : Set Cl) (hsat : saturado n S) (m : ℕ) (hm : m < n)
    (w : List Bool) (hw : w.length = m)
    (ih : ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m) → cumpre w C = true) :
    ∃ b : Bool, ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m + 1) → cumpre (w ++ [b]) C = true := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.ate_m` (proof elided · prova elidida)

```lean
theorem ate_m (n : ℕ) (S : Set Cl) (hsat : saturado n S) (hv : ([] : Cl) ∉ S) :
    ∀ m : ℕ, m ≤ n → ∃ w : List Bool, w.length = m ∧
      ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m) → cumpre w C = true
  | 0, _ => by
      refine ⟨[], rfl, ?_⟩
      intro C hC hl
      cases C with
      | nil => exact absurd hC hv
      | cons p t => exact absurd (hl p List.mem_cons_self) (Nat.not_lt_zero _)
  | m + 1, hm => by
      obtain ⟨w, hw, ih⟩ := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.o_saturado_sem_vazia_tem_leitura` (proof elided · prova elidida)

> ★ O saturado sem a cláusula vazia tem leitura.

```lean
theorem o_saturado_sem_vazia_tem_leitura (n : ℕ) (S : Set Cl) (hsat : saturado n S)
    (hv : ([] : Cl) ∉ S) :
    ∃ w : List Bool, w.length = n ∧ ∀ C, C ∈ S → (∀ p ∈ C, p.1 < n) → cumpre w C = true := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.sucK_cresce` (proof elided · prova elidida)

```lean
theorem sucK_cresce (k n : ℕ) (f : Fm) (C : Cl) :
    ∀ (t d : ℕ), C ∈ sucK k n t f → C ∈ sucK k n (t + d) f
  | _, 0, h => h
  | t, d + 1, h => by
      have ih := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.mem_resolventes_intro` (proof elided · prova elidida)

```lean
theorem mem_resolventes_intro (n : ℕ) (g : Fm) (i : ℕ) (hi : i < n) (C D : Cl)
    (hC : C ∈ g) (hD : D ∈ g) : resolvente i C D ∈ resolventes n g := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.o_fecho_e_completo_onde_nao_corta` (proof elided · prova elidida)

> ★ O fecho é completo onde o truncamento não corta.

```lean
theorem o_fecho_e_completo_onde_nao_corta (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k)
    (hns : ¬ satisfazivel f) : ∃ t : ℕ, ([] : Cl) ∈ sucK k n t f := …
```

**theorem** `TGLExt.OFechoCompleto.Fecho418.a_resposta_esta_na_sucessao` (proof elided · prova elidida)

> ★ Onde o truncamento não corta, a resposta está na sucessão.

```lean
theorem a_resposta_esta_na_sucessao (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k) :
    (∃ t : ℕ, ([] : Cl) ∈ sucK k n t f) ↔ ¬ satisfazivel f := …
```

**abbrev** `NoCut418.Row`

```lean
abbrev Row := List (ℕ × Bool)
```

**abbrev** `NoCut418.Form`

```lean
abbrev Form := List Row
```

**def** `NoCut418.units`

```lean
def units (n : ℕ) : Form := (List.range n).map fun i => [(i,true)]
```

**def** `NoCut418.NoCut`

```lean
def NoCut (k n : ℕ) (f : Form) : Prop :=
  ∀ t : ℕ, ∀ e ∈ resolventes n (sucK k n t f), e.length ≤ k
```

**theorem** `NoCut418.insert_bit` (proof elided · prova elidida)

```lean
theorem insert_bit (i x : ℕ) (c : Row) :
    (x,true) ∈ resolvente i c [(i,true)] ↔ x = i ∨ (x,true) ∈ c := …
```

**theorem** `NoCut418.unit_at` (proof elided · prova elidida)

```lean
theorem unit_at (n i : ℕ) (hi : i < n) :
    [(i,true)] ∈ units n := …
```

**theorem** `NoCut418.add_letter` (proof elided · prova elidida)

```lean
theorem add_letter (hu : ∀ i < n, [(i,true)] ∈ f) (h : NoCut k n f)
    (i : ℕ) (hi : i < n) (t : ℕ) (c : Row) (hc : c ∈ sucK k n t f) :
    let d := …
```

**theorem** `NoCut418.realize` (proof elided · prova elidida)

> The repeated initial unit makes the length bound apply even when k is zero.

```lean
theorem realize (hu : ∀ i < n, [(i,true)] ∈ f) (h : NoCut k n f)
    (a : ℕ) (ha : a < n) (s : List ℕ) (hs : ∀ i ∈ s, i < n) :
    ∃ c ∈ sucK k n (s.length+1) f, c.length ≤ k ∧
      ∀ x, (x,true) ∈ c ↔ x = a ∨ x ∈ s := …
```

**theorem** `NoCut418.width_lower` (proof elided · prova elidida)

```lean
theorem width_lower (hu : ∀ i < n, [(i,true)] ∈ f) (h : NoCut k n f) :
    n ≤ k := …
```

**theorem** `NoCut418.positive_units_force_width` (proof elided · prova elidida)

```lean
theorem positive_units_force_width (n k : ℕ) (h : NoCut k n (units n)) : n ≤ k := …
```

### `TGLExt.Fecho418.ReadPR` · v419 · 31 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fecho418/ReadPR.lean)

> # O fecho como projeção
>
> Leitura [ONTO]: Inscrita uma fórmula há uma projeção sobre si mesma de
> ordem sucessória (leitura) e isso é a resposta; a leitura da projeção (matriz) inscrita como
> sucessora de si mesma.
>
> ## 1. A projeção
>
> `fecho S`: as cláusulas que toda leitura que cumpre `S` também cumpre.
>
> * `o_fecho_e_extensivo`, `o_fecho_e_monotono`, `★ o_fecho_e_projecao` (aplicar de novo não
>   muda), `o_fecho_guarda_os_modelos`.
> * `★ a_resposta_esta_no_ponto_fixo`: a cláusula vazia está no fecho da fórmula inscrita se e
>   somente se a fórmula não tem Nome.
> * `o_fecho_do_zero_absoluto_e_tudo`: sem Nome, o fecho é o todo.
>
> ## 2. A ordem sucessória
>
> `suc T k s`: o operador `T` aplicado `k` vezes em sucessão a partir de `s`.
>
> * `★ a_sucessao_para`: todo operador extensivo sobre um universo finito de `N` cláusulas é
>   sucessor de si mesmo depois de `N + 1` sucessões.
> * `a_sucessao_sa_guarda_os_modelos`, `★ a_resposta_lida_na_sucessao`: se cada sucessão só
>   acrescenta consequências, a cláusula sem leitura em qualquer sucessão prova que não há
>   Nome.
> * `as_clausulas_de_largura_k_sao_poucas`: as cláusulas de largura até `k` sobre `n` letras
>   são `(2n + 1)^k`. `★ a_sucessao_de_largura_k_para`: todo fecho truncado em largura `k` para
>   em `(2n + 1)^k + 1` sucessões.
>
> ## O que NÃO está aqui
>
> * Que o fecho truncado em largura `k` seja completo: é correto sempre (segunda estrela da
>   parte 2); que a cláusula vazia apareça nele sempre que não há Nome não está provado nem é
>   afirmado. Para largura 2 a completude está em `OTrianguloAberto.a_regra_da_seta_le_o_sentido`.
> * O custo de cada sucessão. A cota conta sucessões.
> * Sem truncar, o universo das cláusulas sobre `n` letras não é polinomial em `n`.
>
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OFechoComoProjecao.Fecho418.cumpre`

> A leitura `w` cumpre a cláusula `C`.

```lean
def cumpre (w : List Bool) (C : Cl) : Bool := C.any fun p => (w[p.1]? == some p.2)
```

**def** `TGLExt.OFechoComoProjecao.Fecho418.modelo`

> A leitura `w` cumpre todas as cláusulas de `S`.

```lean
def modelo (S : Set Cl) (w : List Bool) : Prop := ∀ C, C ∈ S → cumpre w C = true
```

**def** `TGLExt.OFechoComoProjecao.Fecho418.fecho`

> O fecho: o que toda leitura que cumpre `S` também cumpre.

```lean
def fecho (S : Set Cl) : Set Cl := {C | ∀ w, modelo S w → cumpre w C = true}
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.o_fecho_e_extensivo` (proof elided · prova elidida)

```lean
theorem o_fecho_e_extensivo (S : Set Cl) : S ⊆ fecho S := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.o_fecho_e_monotono` (proof elided · prova elidida)

```lean
theorem o_fecho_e_monotono {S T : Set Cl} (h : S ⊆ T) : fecho S ⊆ fecho T := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.o_fecho_guarda_os_modelos` (proof elided · prova elidida)

```lean
theorem o_fecho_guarda_os_modelos (S : Set Cl) (w : List Bool) :
    modelo (fecho S) w ↔ modelo S w := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.o_fecho_e_projecao` (proof elided · prova elidida)

> ★ O fecho é projeção: aplicado de novo, não muda.

```lean
theorem o_fecho_e_projecao (S : Set Cl) : fecho (fecho S) = fecho S := …
```

**def** `TGLExt.OFechoComoProjecao.Fecho418.inscrita`

> A fórmula inscrita, como conjunto de cláusulas.

```lean
def inscrita (f : Fm) : Set Cl := {C | C ∈ f}
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.modelo_inscrita` (proof elided · prova elidida)

```lean
theorem modelo_inscrita (f : Fm) (w : List Bool) :
    modelo (inscrita f) w ↔ verificaNaFita f w = true := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.a_resposta_esta_no_ponto_fixo` (proof elided · prova elidida)

> ★ A resposta está no ponto fixo: a cláusula vazia está no fecho se e somente se a
> fórmula não tem Nome.

```lean
theorem a_resposta_esta_no_ponto_fixo (f : Fm) :
    ([] : Cl) ∈ fecho (inscrita f) ↔ ¬ satisfazivel f := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.o_fecho_do_zero_absoluto_e_tudo` (proof elided · prova elidida)

> Sem Nome, o fecho é o todo.

```lean
theorem o_fecho_do_zero_absoluto_e_tudo (f : Fm) (h : ¬ satisfazivel f) :
    fecho (inscrita f) = Set.univ := …
```

**def** `TGLExt.OFechoComoProjecao.Fecho418.suc`

> O operador aplicado `k` vezes em sucessão.

```lean
def suc (T : Finset α → Finset α) : ℕ → Finset α → Finset α
  | 0, s => s
  | k + 1, s => T (suc T k s)
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.ponto_fixo_fica`

```lean
theorem ponto_fixo_fica (T : Finset α → Finset α) (s : Finset α) (j : ℕ)
    (hj : T (suc T j s) = suc T j s) : ∀ d : ℕ, suc T (j + d) s = suc T j s
  | 0 => rfl
  | d + 1 => by
      show T (suc T (j + d) s) = suc T j s
      rw [ponto_fixo_fica T s j hj d, hj]
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.para_ou_cresce` (proof elided · prova elidida)

```lean
theorem para_ou_cresce (T : Finset α → Finset α) (hT : ∀ s, s ⊆ T s) (s : Finset α) :
    ∀ k : ℕ, (∃ j, j ≤ k ∧ T (suc T j s) = suc T j s) ∨ k ≤ (suc T k s).card
  | 0 => Or.inr (Nat.zero_le _)
  | k + 1 => by
      rcases para_ou_cresce T hT s k with ⟨j, hj, hf⟩ | hc
      · exact Or.inl ⟨j, Nat.le_succ_of_le hj, hf⟩
      · by_cases hf : T (suc T k s) = suc T k s
        · exact Or.inl ⟨k, Nat.le_succ k, hf⟩
        · right
          have hss : suc T k s ⊂ T (suc T k s) := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.a_sucessao_para` (proof elided · prova elidida)

> ★ A sucessão para: depois de `N + 1` sucessões o operador é sucessor de si mesmo.

```lean
theorem a_sucessao_para [Fintype α] (T : Finset α → Finset α) (hT : ∀ s, s ⊆ T s)
    (s : Finset α) :
    T (suc T (Fintype.card α + 1) s) = suc T (Fintype.card α + 1) s := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.a_sucessao_sa_guarda_os_modelos`

> A sucessão que só acrescenta consequências guarda os modelos.

```lean
theorem a_sucessao_sa_guarda_os_modelos {W : Type} (sat : W → α → Prop)
    (T : Finset α → Finset α)
    (hs : ∀ (s : Finset α) (w : W), (∀ c ∈ s, sat w c) → ∀ c ∈ T s, sat w c)
    (s : Finset α) (w : W) (hw : ∀ c ∈ s, sat w c) : ∀ k : ℕ, ∀ c ∈ suc T k s, sat w c
  | 0 => hw
  | k + 1 => hs _ w (a_sucessao_sa_guarda_os_modelos sat T hs s w hw k)
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.a_resposta_lida_na_sucessao` (proof elided · prova elidida)

> ★ A resposta lida na sucessão: a cláusula sem leitura em qualquer sucessão prova que
> não há leitura que cumpra o ponto de partida.

```lean
theorem a_resposta_lida_na_sucessao {W : Type} (sat : W → α → Prop)
    (T : Finset α → Finset α)
    (hs : ∀ (s : Finset α) (w : W), (∀ c ∈ s, sat w c) → ∀ c ∈ T s, sat w c)
    (s : Finset α) (z : α) (hz : ∀ w, ¬ sat w z) (k : ℕ) (h : z ∈ suc T k s) :
    ¬ ∃ w, ∀ c ∈ s, sat w c := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.as_clausulas_de_largura_k_sao_poucas` (proof elided · prova elidida)

> As cláusulas de largura até `k` sobre `n` letras são `(2n + 1)^k`.

```lean
theorem as_clausulas_de_largura_k_sao_poucas (n k : ℕ) :
    Fintype.card (Fin k → Option (Fin n × Bool)) = (n * 2 + 1) ^ k := …
```

**theorem** `TGLExt.OFechoComoProjecao.Fecho418.a_sucessao_de_largura_k_para` (proof elided · prova elidida)

> ★ Todo fecho truncado em largura `k` para em `(2n + 1)^k + 1` sucessões.

```lean
theorem a_sucessao_de_largura_k_para (n k : ℕ)
    (T : Finset (Fin k → Option (Fin n × Bool)) → Finset (Fin k → Option (Fin n × Bool)))
    (hT : ∀ s, s ⊆ T s) (s : Finset (Fin k → Option (Fin n × Bool))) :
    T (suc T ((n * 2 + 1) ^ k + 1) s) = suc T ((n * 2 + 1) ^ k + 1) s := …
```

**def** `TGLExt.OFechoTruncado.Fecho418.tira`

> A cláusula sem a letra `i` no sinal `b`.

```lean
def tira (i : ℕ) (b : Bool) (C : Cl) : Cl := C.filter fun p => !(p.1 == i && p.2 == b)
```

**def** `TGLExt.OFechoTruncado.Fecho418.resolvente`

> O resolvente de `C` e `D` na letra `i`, sem letra repetida.

```lean
def resolvente (i : ℕ) (C D : Cl) : Cl := (tira i true C ++ tira i false D).dedup
```

**theorem** `TGLExt.OFechoTruncado.Fecho418.o_resolvente_e_consequencia` (proof elided · prova elidida)

> ★ O resolvente é consequência.

```lean
theorem o_resolvente_e_consequencia (w : List Bool) (i : ℕ) (C D : Cl)
    (hC : cumpre w C = true) (hD : cumpre w D = true) :
    cumpre w (resolvente i C D) = true := …
```

**theorem** `TGLExt.OFechoTruncado.Fecho418.a_largura_do_resolvente` (proof elided · prova elidida)

```lean
theorem a_largura_do_resolvente (i : ℕ) (C D : Cl) :
    (resolvente i C D).length ≤ C.length + D.length := …
```

**def** `TGLExt.OFechoTruncado.Fecho418.resolventes`

> Todos os resolventes, nas letras de `0` a `n − 1`.

```lean
def resolventes (n : ℕ) (f : Fm) : Fm :=
  (List.range n).flatMap fun i => f.flatMap fun C => f.map fun D => resolvente i C D
```

**def** `TGLExt.OFechoTruncado.Fecho418.passoK`

> Uma sucessão do fecho truncado em largura `k`.

```lean
def passoK (k n : ℕ) (f : Fm) : Fm :=
  f ++ (resolventes n f).filter fun C => decide (C.length ≤ k)
```

**theorem** `TGLExt.OFechoTruncado.Fecho418.ver_sse` (proof elided · prova elidida)

```lean
theorem ver_sse (f : Fm) (w : List Bool) :
    verificaNaFita f w = true ↔ ∀ C ∈ f, cumpre w C = true := …
```

**theorem** `TGLExt.OFechoTruncado.Fecho418.mem_resolventes` (proof elided · prova elidida)

```lean
theorem mem_resolventes (n : ℕ) (f : Fm) (E : Cl) (h : E ∈ resolventes n f) :
    ∃ i C D, C ∈ f ∧ D ∈ f ∧ E = resolvente i C D := …
```

**theorem** `TGLExt.OFechoTruncado.Fecho418.o_passo_guarda_as_leituras` (proof elided · prova elidida)

> Uma sucessão não ganha nem perde leitura.

```lean
theorem o_passo_guarda_as_leituras (k n : ℕ) (f : Fm) (w : List Bool) :
    verificaNaFita (passoK k n f) w = true ↔ verificaNaFita f w = true := …
```

**def** `TGLExt.OFechoTruncado.Fecho418.sucK`

> O fecho truncado em `t` sucessões.

```lean
def sucK (k n : ℕ) : ℕ → Fm → Fm
  | 0, f => f
  | t + 1, f => passoK k n (sucK k n t f)
```

**theorem** `TGLExt.OFechoTruncado.Fecho418.a_sucessao_guarda_o_sentido` (proof elided · prova elidida)

> Depois de `t` sucessões o sentido é o mesmo.

```lean
theorem a_sucessao_guarda_o_sentido (k n : ℕ) :
    ∀ (t : ℕ) (f : Fm), satisfazivel (sucK k n t f) ↔ satisfazivel f
  | 0, _ => Iff.rfl
  | t + 1, f => by
      have h1 : satisfazivel (passoK k n (sucK k n t f)) ↔ satisfazivel (sucK k n t f) := …
```

**theorem** `TGLExt.OFechoTruncado.Fecho418.o_fecho_truncado_e_correto` (proof elided · prova elidida)

> ★ O fecho truncado é correto: a cláusula vazia em alguma sucessão prova que a fórmula
> não tem Nome.

```lean
theorem o_fecho_truncado_e_correto (k n t : ℕ) (f : Fm)
    (h : ([] : Cl) ∈ sucK k n t f) : ¬ satisfazivel f := …
```

### `TGLExt.Fecho418.Supports` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fecho418/Supports.lean)

**def** `NoCut418.choices`

> Omitted indices are padded with the seed 0, so all words are realized
>     in the same round and have distinct sets of positive literals.

```lean
def choices {m : ℕ} (x : Fin m → Bool) : List ℕ :=
  (List.finRange m).map fun i => if x i then i.val+1 else 0
```

**theorem** `NoCut418.choices_mem` (proof elided · prova elidida)

```lean
theorem choices_mem {m : ℕ} (x : Fin m → Bool) (i : Fin m) :
    i.val+1 ∈ choices x ↔ x i = true := …
```

**theorem** `NoCut418.many_supports` (proof elided · prova elidida)

```lean
theorem many_supports (m : ℕ) (h : NoCut k (m+1) (units (m+1))) :
    2^m ≤ (sucK k (m+1) (m+1) (units (m+1))).toFinset.card := …
```

### `TGLExt.Fecho418.Tetra` · v419 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fecho418/Tetra.lean)

> An invariant of the concrete width-three list operator on an inconsistent
>     CNF with no empty clause. All four vertex constraints are parity checks.

**abbrev** `LocalPR418.Row`

```lean
abbrev Row := List (ℕ × Bool)
```

**abbrev** `LocalPR418.Formula`

```lean
abbrev Formula := List Row
```

**def** `LocalPR418.vertex`

> Exclude four words. The charge chooses the required parity of the vertex.

```lean
def vertex (p : Bool) (i j k : ℕ) : Formula :=
  [[(i,true),(j,true),(k,p)],[(i,true),(j,false),(k,!p)],
   [(i,false),(j,true),(k,!p)],[(i,false),(j,false),(k,p)]]
```

**def** `LocalPR418.tetra`

```lean
def tetra (p : Bool) : Formula :=
  vertex p 0 1 2 ++ vertex false 0 3 4 ++ vertex false 1 3 5 ++ vertex false 2 4 5
```

**def** `LocalPR418.checkBit`

```lean
def checkBit (s : Bool) (x y z : Option Bool) : Bool :=
  let row := fun (a b c : Bool) =>
    ((x == some a) || ((y == some b) || ((z == some c) || false)))
  row true true s && (row true false (!s) && (row false true (!s) &&
    (row false false s && true)))
```

**theorem** `LocalPR418.vertex_read` (proof elided · prova elidida)

```lean
theorem vertex_read (w : List Bool) (s : Bool) (i j k : ℕ) :
    verificaNaFita (vertex s i j k) w = checkBit s w[i]? w[j]? w[k]? := …
```

**theorem** `LocalPR418.parity_bit` (proof elided · prova elidida)

```lean
theorem parity_bit : ∀ (s : Bool) (x y z : Option Bool), checkBit s x y z = true →
    ((x.getD false ^^ y.getD false) ^^ z.getD false) = s := …
```

**theorem** `LocalPR418.incompatible` (proof elided · prova elidida)

```lean
theorem incompatible : ∀ a b c d e f : Bool,
    ((a ^^ b) ^^ c) = true → ((a ^^ d) ^^ e) = false →
    ((b ^^ d) ^^ f) = false → ((c ^^ e) ^^ f) = false → False := …
```

**theorem** `LocalPR418.tetra_unsat` (proof elided · prova elidida)

```lean
theorem tetra_unsat : ¬ satisfazivel (tetra true) := …
```

**theorem** `LocalPR418.tetra_sat` (proof elided · prova elidida)

```lean
theorem tetra_sat : satisfazivel (tetra false) := …
```

**def** `LocalPR418.Taut`

```lean
def Taut (c : Row) : Prop := ∃ i : ℕ, (i,true) ∈ c ∧ (i,false) ∈ c
```

**def** `LocalPR418.Allowed`

```lean
def Allowed (c : Row) : Prop :=
  (∃ a ∈ tetra true, a ⊆ c) ∨ Taut c
```

**def** `LocalPR418.hasPair`

```lean
def hasPair (c : Row) : Bool :=
  c.any fun p => (c.contains (p.1,true)) && (c.contains (p.1,false))
```

**def** `LocalPR418.baseTest`

> Check just the genuinely opposite pivots of the input.

```lean
def baseTest : Bool := (List.range 6).all fun i =>
  (tetra true).all fun a => !(a.contains (i,true)) ||
    (tetra true).all fun b => !(b.contains (i,false)) ||
      let r := resolvente i a b
      decide (3 < r.length) || hasPair r
```

**theorem** `LocalPR418.base_ok` (proof elided · prova elidida)

```lean
theorem base_ok : baseTest = true := …
```

**theorem** `LocalPR418.base_pair` (proof elided · prova elidida)

```lean
theorem base_pair {a b : Row} {i : ℕ} (hi : i ∈ List.range 6)
    (ha : a ∈ tetra true) (hb : b ∈ tetra true)
    (pa : (i,true) ∈ a) (pb : (i,false) ∈ b) :
    3 < (resolvente i a b).length ∨ Taut (resolvente i a b) := …
```

**theorem** `LocalPR418.allowed_up` (proof elided · prova elidida)

```lean
theorem allowed_up {c d : Row} (h : Allowed c) (s : c ⊆ d) : Allowed d := …
```

**theorem** `LocalPR418.left_kept` (proof elided · prova elidida)

```lean
theorem left_kept {i : ℕ} {c d : Row} (x : ℕ × Bool)
    (hx : x ∈ c) (hne : x ≠ (i,true)) : x ∈ resolvente i c d := …
```

**theorem** `LocalPR418.right_kept` (proof elided · prova elidida)

```lean
theorem right_kept {i : ℕ} {c d : Row} (x : ℕ × Bool)
    (hx : x ∈ d) (hne : x ≠ (i,false)) : x ∈ resolvente i c d := …
```

**theorem** `LocalPR418.recover_parent` (proof elided · prova elidida)

```lean
theorem recover_parent {c r : Row} {i : ℕ} {b : Bool}
    (hc : Allowed c) (hr : ¬Allowed r) (hn : (i,!b) ∉ c)
    (keep : ∀ x ∈ c, x ≠ (i,b) → x ∈ r) :
    ∃ a ∈ tetra true, a ⊆ c ∧ (i,b) ∈ a := …
```

**theorem** `LocalPR418.stays_allowed` (proof elided · prova elidida)

```lean
theorem stays_allowed {c d : Row} {i : ℕ} (hi : i ∈ List.range 6)
    (hc : Allowed c) (hd : Allowed d) (hw : (resolvente i c d).length ≤ 3) :
    Allowed (resolvente i c d) := …
```

**theorem** `LocalPR418.invariant` (proof elided · prova elidida)

```lean
theorem invariant (t : ℕ) : ∀ c ∈ sucK 3 6 t (tetra true), Allowed c := …
```

**theorem** `LocalPR418.exact_gap` (proof elided · prova elidida)

```lean
theorem exact_gap :
    ([] : Row) ∈ fecho (inscrita (tetra true)) ∧
    (∀ t, ([] : Row) ∉ sucK 3 6 t (tetra true)) := …
```

### `TGLExt.Fronteira418.AsSetasComOsNomes` · v419 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/AsSetasComOsNomes.lean)

> # As setas com os Nomes, na fita, com relógio
>
> As setas e os nomes são os da pedra `APedraDaMaquina` (`nomeDoPar`, `nomeia`, `paresDe`,
> `curtaDe`, `paresDaFormula`, `setasDaFormula`). A forma com os nomes de uma fórmula é
> `formaComNomes m f`: as setas da fórmula (cláusulas de até dois lados) com as três cláusulas de
> cada nome.
>
> O que este módulo prova:
>
> 1. A forma com os nomes tem até três lados em toda cláusula
>    (`as_setas_com_os_nomes_tem_ate_tres_lados`): dois nas setas, dois ou três nos nomes.
> 2. O kernel já tem uma máquina que dá nomes com relógio: a redução de Cook–Levin do kernel
>    (`CLRS.Chapter34.SAT_npHard`) seguida da escrita pelo circuito
>    (`GoalPNP.PublicSATToRaw.machine`, que dá um nome a cada porta e escreve até três lados) leva,
>    na fita e com relógio polinomial, toda fórmula a uma fórmula de até três lados com o mesmo
>    sentido (`a_escrita_de_tres_lados`). Os nomes dela não são os de `paresDe`; qualquer escrita
>    com relógio serve.
> 3. ★★ `ler_as_setas_com_os_nomes_e_a_fronteira`: haver máquina polinomial que, recebendo só a
>    fórmula, responde o sentido de toda fórmula de até três lados (`LeSetasComNomes`) é o mesmo que
>    `AFronteira`. Quem lê três lados lê toda forma com os nomes
>    (`quem_le_tres_lados_le_as_formas_com_nomes`).
> 4. Parede: a máquina das setas, que tem relógio polinomial e lê o sentido de toda fórmula de até
>    dois lados, não lê os nomes. Na forma com os nomes de `duplaSobXZero` ela responde que não há
>    Nome, e há (`a_maquina_das_setas_nao_le_os_nomes`); logo ela não lê três lados
>    (`a_maquina_das_setas_nao_le_tres_lados`). O degrau de dois a três lados é a fronteira inteira
>    (`de_dois_a_tres_lados`).
>
> Estatuto: ler as setas junto com os nomes, na fita e com relógio, não é um ponto a mais ao lado de
> `AFronteira`: é ela, com a mesma resposta. `AFronteira` segue [OPEN].

**def** `Fronteira418.SetasComNomes.formaComNomes`

> A forma com os nomes: as setas da fórmula com as cláusulas de todos os nomes.

```lean
def formaComNomes (m : ℕ) (f : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) :=
  nomeia (paresDaFormula m f) m (setasDaFormula m f)
```

**theorem** `Fronteira418.SetasComNomes.o_nome_tem_ate_tres_lados` (proof elided · prova elidida)

> As três cláusulas de um nome têm até três lados.

```lean
theorem o_nome_tem_ate_tres_lados (m : ℕ) (p q : ℕ × Bool) :
    ∀ C ∈ nomeDoPar m p q, C.length ≤ 3 := …
```

**theorem** `Fronteira418.SetasComNomes.os_nomes_tem_ate_tres_lados`

> Dar nomes não passa de três lados.

```lean
theorem os_nomes_tem_ate_tres_lados :
    ∀ (ns : List ((ℕ × Bool) × (ℕ × Bool))) (m : ℕ) (f : List (List (ℕ × Bool))),
      (∀ C ∈ f, C.length ≤ 3) → ∀ C ∈ nomeia ns m f, C.length ≤ 3
  | [], _, _, hf => hf
  | pq :: ns, m, f, hf => by
      refine os_nomes_tem_ate_tres_lados ns (m + 1) (nomeDoPar m pq.1 pq.2 ++ f) ?_
      intro C hC
      rcases List.mem_append.mp hC with hC' | hC'
      · exact o_nome_tem_ate_tres_lados m pq.1 pq.2 C hC'
      · exact hf C hC'
```

**theorem** `Fronteira418.SetasComNomes.as_setas_com_os_nomes_tem_ate_tres_lados` (proof elided · prova elidida)

> ★ A forma com os nomes tem até três lados em toda cláusula.

```lean
theorem as_setas_com_os_nomes_tem_ate_tres_lados (m : ℕ) (f : List (List (ℕ × Bool))) :
    ∀ C ∈ formaComNomes m f, C.length ≤ 3 := …
```

**theorem** `Fronteira418.SetasComNomes.sat_sse_bit` (proof elided · prova elidida)

> O bit do sentido é o sim da fórmula crua.

```lean
theorem sat_sse_bit (p : List (List (ℕ × Bool))) : SATcru p ↔ decideSAT p = true := …
```

**theorem** `Fronteira418.SetasComNomes.a_escrita_de_tres_lados` (proof elided · prova elidida)

> ★ A escrita de três lados com relógio: há uma máquina polinomial da fita na fita que leva toda
> fórmula a uma fórmula de até três lados com o mesmo sentido (a redução de Cook–Levin do kernel
> seguida da escrita pelo circuito).

```lean
theorem a_escrita_de_tres_lados :
    ∃ g : List (List (ℕ × Bool)) → List (List (ℕ × Bool)),
      Nonempty (Turing.TM2ComputableInPolyTime codificaFormula codificaFormula g) ∧
        (∀ p, ∀ C ∈ g p, C.length ≤ 3) ∧ (∀ p, SATcru p ↔ SATcru (g p)) := …
```

**def** `Fronteira418.SetasComNomes.LeSetasComNomes`

> Ler as setas junto com os nomes, na fita, com relógio: uma máquina polinomial que, recebendo só
> a fórmula, responde o sentido de toda fórmula de até três lados.

```lean
def LeSetasComNomes : Prop :=
  ∃ d : List (List (ℕ × Bool)) → Bool,
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida d) ∧
      ∀ f, (∀ C ∈ f, C.length ≤ 3) → d f = decideSAT f
```

**theorem** `Fronteira418.SetasComNomes.a_fronteira_le_as_setas_com_os_nomes` (proof elided · prova elidida)

> Quem habita a fronteira lê as setas com os nomes.

```lean
theorem a_fronteira_le_as_setas_com_os_nomes (h : AFronteira) : LeSetasComNomes := …
```

**theorem** `Fronteira418.SetasComNomes.quem_le_as_setas_com_os_nomes_habita_a_fronteira` (proof elided · prova elidida)

> ★ Quem lê as setas com os nomes habita a fronteira: compõe a escrita de três lados com a
> leitura.

```lean
theorem quem_le_as_setas_com_os_nomes_habita_a_fronteira (h : LeSetasComNomes) : AFronteira := …
```

**theorem** `Fronteira418.SetasComNomes.ler_as_setas_com_os_nomes_e_a_fronteira` (proof elided · prova elidida)

> ★★ **LER AS SETAS COM OS NOMES É A FRONTEIRA.** Haver máquina polinomial que, recebendo só a
> fórmula, responde o sentido de toda fórmula de até três lados é o mesmo que `AFronteira`.

```lean
theorem ler_as_setas_com_os_nomes_e_a_fronteira : AFronteira ↔ LeSetasComNomes := …
```

**theorem** `Fronteira418.SetasComNomes.quem_le_tres_lados_le_as_formas_com_nomes` (proof elided · prova elidida)

> Quem lê três lados lê toda forma com os nomes.

```lean
theorem quem_le_tres_lados_le_as_formas_com_nomes (h : LeSetasComNomes) :
    ∃ d : List (List (ℕ × Bool)) → Bool,
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida d) ∧
        ∀ m f, d (formaComNomes m f) = decideSAT (formaComNomes m f) := …
```

**def** `Fronteira418.SetasComNomes.duplaSobXZero`

> A dupla sob `x₀`: com `x₀`, as quatro cláusulas dão as quatro setas de `x₁`, `x₂`, que fecham;
> sem `x₀`, tudo passa.

```lean
def duplaSobXZero : List (List (ℕ × Bool)) :=
  [[(0, false), (1, true), (2, true)], [(0, false), (1, true), (2, false)],
    [(0, false), (1, false), (2, true)], [(0, false), (1, false), (2, false)]]
```

**theorem** `Fronteira418.SetasComNomes.a_dupla_tem_nome` (proof elided · prova elidida)

> A dupla sob `x₀` tem Nome: a palavra toda falsa.

```lean
theorem a_dupla_tem_nome : decideSAT duplaSobXZero = true := …
```

**theorem** `Fronteira418.SetasComNomes.a_forma_da_dupla_tem_nome` (proof elided · prova elidida)

> A forma com os nomes da dupla sob `x₀` tem Nome: a palavra toda falsa.

```lean
theorem a_forma_da_dupla_tem_nome : decideSAT (formaComNomes 3 duplaSobXZero) = true := …
```

**theorem** `Fronteira418.SetasComNomes.as_setas_leem_a_dupla_sem_nome` (proof elided · prova elidida)

> A máquina das setas responde que a dupla sob `x₀` não tem Nome.

```lean
theorem as_setas_leem_a_dupla_sem_nome : TGLExt.ALeituraDasSetas.leSetas duplaSobXZero = false := …
```

**theorem** `Fronteira418.SetasComNomes.as_setas_leem_a_forma_sem_nome` (proof elided · prova elidida)

> A máquina das setas responde que a forma com os nomes da dupla sob `x₀` não tem Nome.

```lean
theorem as_setas_leem_a_forma_sem_nome :
    TGLExt.ALeituraDasSetas.leSetas (formaComNomes 3 duplaSobXZero) = false := …
```

**theorem** `Fronteira418.SetasComNomes.a_maquina_das_setas_nao_le_os_nomes` (proof elided · prova elidida)

> ★ **PAREDE: A MÁQUINA DAS SETAS NÃO LÊ OS NOMES.** Na forma com os nomes da dupla sob `x₀`
> (e na própria dupla), a máquina das setas responde que não há Nome, e há.

```lean
theorem a_maquina_das_setas_nao_le_os_nomes :
    TGLExt.ALeituraDasSetas.leSetas (formaComNomes 3 duplaSobXZero) = false ∧
      decideSAT (formaComNomes 3 duplaSobXZero) = true ∧
      TGLExt.ALeituraDasSetas.leSetas duplaSobXZero = false ∧
      decideSAT duplaSobXZero = true := …
```

**theorem** `Fronteira418.SetasComNomes.a_maquina_das_setas_nao_le_tres_lados` (proof elided · prova elidida)

> A máquina das setas não lê três lados.

```lean
theorem a_maquina_das_setas_nao_le_tres_lados :
    ¬ ∀ f : List (List (ℕ × Bool)), (∀ C ∈ f, C.length ≤ 3) →
      TGLExt.ALeituraDasSetas.leSetas f = decideSAT f := …
```

**theorem** `Fronteira418.SetasComNomes.de_dois_a_tres_lados` (proof elided · prova elidida)

> ★★ **DE DOIS A TRÊS LADOS.** A máquina das setas tem relógio polinomial e lê o sentido de toda
> fórmula de até dois lados; não lê três lados; e ler três lados com relógio é `AFronteira`.

```lean
theorem de_dois_a_tres_lados :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
        TGLExt.ALeituraDasSetas.leSetas) ∧
      (∀ f : List (List (ℕ × Bool)), (∀ C ∈ f, C.length ≤ 2) →
        TGLExt.ALeituraDasSetas.leSetas f = decideSAT f) ∧
      (¬ ∀ f : List (List (ℕ × Bool)), (∀ C ∈ f, C.length ≤ 3) →
        TGLExt.ALeituraDasSetas.leSetas f = decideSAT f) ∧
      (AFronteira ↔ LeSetasComNomes) := …
```

### `TGLExt.Fronteira418.AsSetasComOsNomesNaFita` · v419 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/AsSetasComOsNomesNaFita.lean)

> # Regressão na fita: a máquina das setas não lê os Nomes
>
> O módulo `AsSetasComOsNomes` prova a falha da função `leSetas`. Aqui a mesma
> falha é observada na execução concreta de `setTM`, com sua saída e seu relógio.

**theorem** `Fronteira418.SetasComNomes.a_parede_dos_nomes_na_fita` (proof elided · prova elidida)

> Na forma satisfazível com os Nomes, `setTM` para e escreve `false` dentro
>  do relógio polinomial, enquanto `decideSAT` responde `true`.

```lean
theorem a_parede_dos_nomes_na_fita :
    Nonempty (Turing.TM2OutputsInTime setTM
      (codificaSoFormula (formaComNomes 3 duplaSobXZero))
      (some (codificaSaida false))
      (relogio.eval (codificaSoFormula (formaComNomes 3 duplaSobXZero)).length)) ∧
      decideSAT (formaComNomes 3 duplaSobXZero) = true := …
```

### `TGLExt.Fronteira418.AsTresDobras` · v419 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/AsTresDobras.lean)

> # As três dobras: cortes, toro e meio-tempo, até a borda
>
> O desenho: a máquina negativa aplica cortes em semigrupo até que reste a borda, o semigrupo
> composto identificável, onde o seletor opera; o tempo tem três dobras: os cortes (tempos), o toro
> (um tempo) e o meio-tempo (a entropia gravando no semigrupo); e o que sai é `decideSAT`.
>
> Leitura usada aqui [ONTO]: o corte é o passo `r = 1 − β` sobre cada cláusula violada (o peso da
> palavra `x` depois de `k` cortes é `r^(k·custo x)`); a borda é o conjunto das palavras de custo
> zero, os Nomes, onde o semigrupo fica parado (o projetor nos Nomes); o toro é o cubo das `2ⁿ`
> palavras, lido num só tempo pela soma dos pesos (`feixe`); o meio-tempo é `ln 2 / β`, e cada
> meio-tempo grava um bit de entropia.
>
> O que este módulo prova:
>
> 1. Os cortes formam semigrupo (`os_cortes_sao_semigrupo`); na borda o corte não tira nada
>    (`na_borda_o_corte_nao_tira`); fora dela cada tempo tira ao menos o fator `r`
>    (`fora_da_borda_o_corte_tira`).
> 2. O toro tem `2ⁿ` pontos e o feixe é a leitura dele num tempo (`o_toro_tem_dois_a_n_pontos`,
>    `o_toro_num_tempo`).
> 3. O meio-tempo divide ao meio (`o_meio_tempo_divide_ao_meio`), e `n + 1` meios-tempos pagam a
>    entropia das `2ⁿ` palavras: `2ⁿ·(1 − β)ᵏ < 1` (`o_meio_tempo_paga_a_entropia`).
> 4. ★★ `as_tres_dobras`: com `n + 1` meios-tempos, o feixe passa de um se e só se há Nome, e a
>    parte inteira dele é o número exato de Nomes: a borda é identificável.
> 5. Parede, exata: a leitura «o feixe passa de um» acerta toda fórmula de `n` letras se e só se
>    `2ⁿ·rᵏ < 1` (`o_meio_tempo_e_exato`); com menos, a cláusula vazia, que não tem Nome, passa da
>    leitura (`sem_a_entropia_paga_a_leitura_erra`). A entropia `n ln 2` não se dispensa.
> 6. Parede da fita: o toro é lido somando `2ⁿ` pesos; fazer a mesma leitura na máquina de fita com
>    relógio polinomial, recebendo só a fórmula, é exatamente `AFronteira`
>    (`as_tres_dobras_na_fita_e_a_fronteira`, que é `OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira`).
>
> Estatuto: as três dobras decidem e identificam a borda com um número de cortes linear em `n`;
> o custo de fita de ler o toro num tempo é a fronteira. `AFronteira` segue [OPEN].

**def** `Fronteira418.TresDobras.peso`

> O peso da palavra `x` depois de `k` cortes de fator `r`: cada cláusula violada corta.

```lean
def peso (φ : CNF n) (r : ℝ) (k : ℕ) (x : Fin n → Bool) : ℝ := r ^ (k * custoCNF φ x)
```

**theorem** `Fronteira418.TresDobras.os_cortes_sao_semigrupo` (proof elided · prova elidida)

> ★ Os cortes formam semigrupo: `j` cortes e depois `k` cortes são `j + k` cortes.

```lean
theorem os_cortes_sao_semigrupo (φ : CNF n) (r : ℝ) (j k : ℕ) (x : Fin n → Bool) :
    peso φ r j x * peso φ r k x = peso φ r (j + k) x := …
```

**theorem** `Fronteira418.TresDobras.nenhum_corte` (proof elided · prova elidida)

> Zero cortes não tiram nada.

```lean
theorem nenhum_corte (φ : CNF n) (r : ℝ) (x : Fin n → Bool) : peso φ r 0 x = 1 := …
```

**theorem** `Fronteira418.TresDobras.na_borda_o_corte_nao_tira` (proof elided · prova elidida)

> Na borda (custo zero) o corte não tira nada.

```lean
theorem na_borda_o_corte_nao_tira (φ : CNF n) (r : ℝ) (k : ℕ) (x : Fin n → Bool)
    (h : custoCNF φ x = 0) : peso φ r k x = 1 := …
```

**theorem** `Fronteira418.TresDobras.fora_da_borda_o_corte_tira` (proof elided · prova elidida)

> Fora da borda, `k` cortes tiram ao menos o fator `rᵏ`.

```lean
theorem fora_da_borda_o_corte_tira (φ : CNF n) (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ)
    (x : Fin n → Bool) (h : custoCNF φ x ≠ 0) : peso φ r k x ≤ r ^ k := …
```

**theorem** `Fronteira418.TresDobras.o_toro_tem_dois_a_n_pontos` (proof elided · prova elidida)

> O toro das palavras tem `2ⁿ` pontos.

```lean
theorem o_toro_tem_dois_a_n_pontos : Fintype.card (Fin n → Bool) = 2 ^ n := …
```

**theorem** `Fronteira418.TresDobras.o_toro_num_tempo` (proof elided · prova elidida)

> O feixe é a leitura do toro num só tempo: a soma dos pesos de todas as palavras.

```lean
theorem o_toro_num_tempo (φ : CNF n) (r : ℝ) (k : ℕ) :
    TGLExt.AMargemEOAcoplamento.feixe φ r k = ∑ x : Fin n → Bool, peso φ r k x := …
```

**def** `Fronteira418.TresDobras.meioTempo`

> O meio-tempo do corte de taxa `β`.

```lean
noncomputable def meioTempo (β : ℝ) : ℝ := Real.log 2 / β
```

**theorem** `Fronteira418.TresDobras.o_meio_tempo_divide_ao_meio` (proof elided · prova elidida)

> O meio-tempo divide ao meio: `exp(−β·ln 2/β) = 1/2`.

```lean
theorem o_meio_tempo_divide_ao_meio (β : ℝ) (hb : 0 < β) :
    Real.exp (-(β * meioTempo β)) = 1 / 2 := …
```

**theorem** `Fronteira418.TresDobras.os_meios_tempos_em_cortes` (proof elided · prova elidida)

> `n + 1` meios-tempos, ditos em cortes: `(n + 1)·ln 2 ≤ β·k` é o mesmo que `k ≥ (n + 1)·meioTempo β`.

```lean
theorem os_meios_tempos_em_cortes (β : ℝ) (hb : 0 < β) (k : ℕ) :
    ((n : ℝ) + 1) * meioTempo β ≤ k ↔ ((n : ℝ) + 1) * Real.log 2 ≤ β * k := …
```

**theorem** `Fronteira418.TresDobras.o_meio_tempo_paga_a_entropia` (proof elided · prova elidida)

> ★ `n + 1` meios-tempos pagam a entropia das `2ⁿ` palavras: `2ⁿ·(1 − β)ᵏ < 1`.

```lean
theorem o_meio_tempo_paga_a_entropia (β : ℝ) (h1 : β ≤ 1) (k : ℕ)
    (hk : ((n : ℝ) + 1) * Real.log 2 ≤ β * k) : (2 : ℝ) ^ n * (1 - β) ^ k < 1 := …
```

**theorem** `Fronteira418.TresDobras.as_tres_dobras` (proof elided · prova elidida)

> ★★ **AS TRÊS DOBRAS.** Com `n + 1` meios-tempos de cortes, o feixe do toro passa de um se e só
> se há Nome, e a parte inteira dele é o número exato de Nomes: a borda é identificável.

```lean
theorem as_tres_dobras (β : ℝ) (hb : 0 < β) (h1 : β ≤ 1) (k : ℕ)
    (hk : ((n : ℝ) + 1) * Real.log 2 ≤ β * k) (φ : CNF n) :
    (1 ≤ TGLExt.AMargemEOAcoplamento.feixe φ (1 - β) k ↔ SAT φ) ∧
      ⌊TGLExt.AMargemEOAcoplamento.feixe φ (1 - β) k⌋₊ = nomes φ := …
```

**theorem** `Fronteira418.TresDobras.o_custo_da_clausula_vazia` (proof elided · prova elidida)

> O custo da cláusula vazia é um em toda palavra.

```lean
theorem o_custo_da_clausula_vazia (x : Fin n → Bool) : custoCNF ([[]] : CNF n) x = 1 := …
```

**theorem** `Fronteira418.TresDobras.a_clausula_vazia_nao_tem_nome` (proof elided · prova elidida)

> A cláusula vazia não tem Nome.

```lean
theorem a_clausula_vazia_nao_tem_nome : ¬ SAT ([[]] : CNF n) := …
```

**theorem** `Fronteira418.TresDobras.o_feixe_da_clausula_vazia` (proof elided · prova elidida)

> O feixe da cláusula vazia é `2ⁿ·rᵏ`.

```lean
theorem o_feixe_da_clausula_vazia (r : ℝ) (k : ℕ) :
    TGLExt.AMargemEOAcoplamento.feixe ([[]] : CNF n) r k = (2 : ℝ) ^ n * r ^ k := …
```

**theorem** `Fronteira418.TresDobras.sem_a_entropia_paga_a_leitura_erra` (proof elided · prova elidida)

> Parede: sem a entropia paga, a leitura erra. Se `2ⁿ·rᵏ ≥ 1`, a cláusula vazia, que não tem
> Nome, passa da leitura.

```lean
theorem sem_a_entropia_paga_a_leitura_erra (r : ℝ) (k : ℕ) (h : 1 ≤ (2 : ℝ) ^ n * r ^ k) :
    1 ≤ TGLExt.AMargemEOAcoplamento.feixe ([[]] : CNF n) r k ∧ ¬ SAT ([[]] : CNF n) := …
```

**theorem** `Fronteira418.TresDobras.o_meio_tempo_e_exato` (proof elided · prova elidida)

> ★ **O MEIO-TEMPO É EXATO.** A leitura «o feixe passa de um» acerta toda fórmula de `n` letras
> se e só se `2ⁿ·rᵏ < 1`.

```lean
theorem o_meio_tempo_e_exato (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ) :
    (∀ φ : CNF n, 1 ≤ TGLExt.AMargemEOAcoplamento.feixe φ r k ↔ SAT φ) ↔
      (2 : ℝ) ^ n * r ^ k < 1 := …
```

**theorem** `Fronteira418.TresDobras.as_tres_dobras_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★★ **AS TRÊS DOBRAS NA FITA SÃO A FRONTEIRA.** Fazer a leitura das três dobras na máquina de fita,
> com relógio polinomial e recebendo só a fórmula, é exatamente `AFronteira`.

```lean
theorem as_tres_dobras_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

