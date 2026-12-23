<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 176 of 179 · parte 176 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_175.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_177.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Paridade418.Bill` · v419 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Bill.lean)

> A single input-size bound for grouped formulas.
>     Abstract units refer to Boolean cells and row comparisons.

**def** `Affine418.weight`

```lean
def weight (g : Group n) :=
  1 + g.support.length + g.blocked.length + g.blocked.flatten.length
```

**def** `Affine418.mass`

```lean
def mass : List (Group n) → Nat
  | [] => 0
  | g::gs => weight g + mass gs
```

**def** `Affine418.size`

```lean
def size (gs : List (Group n)) := n + 1 + mass gs
```

**theorem** `Affine418.length_forbid` (proof elided · prova elidida)

```lean
theorem length_forbid (g : System n) (w : Output) :
    (forbid g w).length ≤ g.length + 1 := …
```

**theorem** `Affine418.length_many` (proof elided · prova elidida)

```lean
theorem length_many (g : System n) (ws : List Output) :
    (ws.map (forbid g)).flatten.length ≤ ws.length * (g.length+1) := …
```

**theorem** `Affine418.equation_count` (proof elided · prova elidida)

```lean
theorem equation_count (gs : List (Group n)) : (equations gs).length ≤ mass gs := …
```

**theorem** `Affine418.residual_size` (proof elided · prova elidida)

```lean
theorem residual_size (gs : List (Group n)) (s : Nat) (hs : mass gs ≤ s) :
    (remaining gs).length ≤ mass gs ∧
    (remaining gs).flatten.length ≤ mass gs * s := …
```

**def** `Affine418.prep`

> Dense reservation for one input group. Includes all pairwise duplicate
>     comparisons, word scans, count checks, row additions and clause writes.

```lean
def prep (g : Group n) :=
  (weight g + 1) * (weight g + 1) * (8*(weight g+n+1))
```

**def** `Affine418.preparation`

```lean
def preparation : List (Group n) → Nat
  | [] => 0
  | g::gs => prep g + preparation gs
```

**def** `Affine418.blockFee`

```lean
def blockFee (s : Nat) := (s+1)*(s+1)*(8*s)
```

**theorem** `Affine418.prep_le` (proof elided · prova elidida)

```lean
theorem prep_le (gs : List (Group n)) (s : Nat) (hs : size gs ≤ s) :
    preparation gs ≤ mass gs * blockFee s := …
```

**def** `Affine418.outer`

```lean
def outer (s : Nat) :=
  (s+1)*sweep s (s+s*s) + 4*(1+s+s*s)
```

**theorem** `Affine418.outer_le` (proof elided · prova elidida)

```lean
theorem outer_le (gs : List (Group n)) :
    polynomial (equations gs) (remaining gs) ≤ outer (size gs) := …
```

**def** `Affine418.recorded`

```lean
def recorded (gs : List (Group n)) :=
  preparation gs + total (equations gs) (remaining gs)
```

**def** `Affine418.cap`

```lean
def cap (s : Nat) := s * blockFee s + outer s
```

**def** `Affine418.residualRank`

```lean
def residualRank (gs : List (Group n)) := rank (equations gs) (remaining gs).flatten
```

**theorem** `Affine418.complete_bill` (proof elided · prova elidida)

```lean
theorem complete_bill (gs : List (Group n)) :
    (decideGroups gs = true ↔ ∃ x, accepts gs x) ∧
    recorded gs ≤ cap (size gs) * (1+2^residualRank gs) := …
```

### `TGLExt.Paridade418.Count` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Count.lean)

> A counting certificate for overlapping NAE triples. No parity
>     substitution, permutation search, or enumeration of Boolean words.

**abbrev** `Affine418.Triple`

```lean
abbrev Triple := Nat × Nat × Nat
```

**abbrev** `Affine418.Edge`

```lean
abbrev Edge := Nat × Nat
```

**abbrev** `Affine418.Color`

```lean
abbrev Color := Nat → Bool
```

**def** `Affine418.edges`

```lean
def edges (t : Triple) : List Edge :=
  [(t.1,t.2.1),(t.1,t.2.2),(t.2.1,t.2.2)]
```

**def** `Affine418.different`

```lean
def different (x : Color) (e : Edge) : Bool := x e.1 != x e.2
```

**def** `Affine418.nae`

```lean
def nae (x : Color) (t : Triple) : Bool :=
  (x t.1 || x t.2.1 || x t.2.2) && (!x t.1 || !x t.2.1 || !x t.2.2)
```

**theorem** `Affine418.two_edges` (proof elided · prova elidida)

```lean
theorem two_edges (x : Color) (t : Triple) (h : nae x t = true) :
    ((edges t).filter (different x)).length = 2 := …
```

**theorem** `Affine418.demanded` (proof elided · prova elidida)

```lean
theorem demanded (x : Color) (ts : List Triple) (h : ∀ t ∈ ts, nae x t = true) :
    ((ts.flatMap edges).filter (different x)).length = 2*ts.length := …
```

**def** `Affine418.ordered`

```lean
def ordered (a b : Nat) : Edge := if a < b then (a,b) else (b,a)
```

**def** `Affine418.cross`

```lean
def cross (zero one : List Nat) := zero.flatMap fun a => one.map (ordered a)
```

**theorem** `Affine418.cross_size` (proof elided · prova elidida)

```lean
theorem cross_size (zero one : List Nat) : (cross zero one).length = zero.length * one.length := …
```

**def** `Affine418.certificate`

```lean
def certificate (vs : List Nat) (ts : List Triple) : Bool :=
  let es := ts.flatMap edges
  decide es.Nodup &&
  es.all (fun e => decide (e.1 < e.2) && vs.contains e.1 && vs.contains e.2) &&
  (List.range (vs.length+1)).all (fun z => decide (z*(vs.length-z) < 2*ts.length))
```

**theorem** `Affine418.insufficient_pairs` (proof elided · prova elidida)

```lean
theorem insufficient_pairs (vs : List Nat) (ts : List Triple)
    (h : certificate vs ts = true) (x : Color) : ¬∀ t ∈ ts, nae x t = true := …
```

**def** `Affine418.plane`

```lean
def plane : List Triple :=
  [(1,2,3),(1,4,5),(1,6,7),(2,4,6),(2,5,7),(3,4,7),(3,5,6)]
```

**theorem** `Affine418.plane_certificate` (proof elided · prova elidida)

```lean
theorem plane_certificate : certificate [1,2,3,4,5,6,7] plane = true := …
```

**theorem** `Affine418.plane_impossible` (proof elided · prova elidida)

```lean
theorem plane_impossible (x : Color) : ¬∀ t ∈ plane, nae x t = true := …
```

### `TGLExt.Paridade418.Distinct` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Distinct.lean)

> Exact enumeration without repetitions.

**theorem** `Affine418.pivot_member` (proof elided · prova elidida)

```lean
theorem pivot_member (g : System (n+1)) (hg : active g = true) :
    Row.col true (pivot g) ∈ g := …
```

**theorem** `Affine418.chosen_observation` (proof elided · prova elidida)

```lean
theorem chosen_observation (f g : System (n+1)) (z : Output)
    (hz : z ∈ imageRows (lower (chooseRow f g) f) (lower (chooseRow f g) g)) :
    ∃ x : Bits n, observe g (.push (value (chooseRow f g) x) x) = z := …
```

**theorem** `Affine418.unflip` (proof elided · prova elidida)

```lean
theorem unflip (g : System (n+1)) (b : Bool) (x : Bits n) :
    flipBy (directions g) (flipBy (directions g) (observe g (.push b x))) =
      observe g (.push b x) := …
```

**theorem** `Affine418.separates` (proof elided · prova elidida)

```lean
theorem separates (f g : System (n+1)) (hv : visible f g = true) (x y : Bits n) :
    observe g (.push (value (chooseRow f g) x) x) ≠
      observe g (.push (!value (chooseRow f g) y) y) := …
```

**theorem** `Affine418.no_repeats` (proof elided · prova elidida)

```lean
theorem no_repeats (f g : System n) : (imageRows f g).Nodup := …
```

**theorem** `Affine418.distinct_power` (proof elided · prova elidida)

```lean
theorem distinct_power (f g : System n) (ok : solve f = true) :
    (imageRows f g).Nodup ∧ (imageRows f g).length = 2^rank f g ∧
    (∀ z, z ∈ imageRows f g ↔ ∃ x, models f x ∧ observe g x = z) := …
```

### `TGLExt.Paridade418.Groups` · v419 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Groups.lean)

> A complete class of forbidden words is recognized by counting distinct
>     words of one parity on a common support. The class list exists only in
>     the proof. The executable test does not generate that list.

**def** `Affine418.parity`

```lean
def parity : Output → Bool
  | [] => false
  | a::w => a ^^ parity w
```

**def** `Affine418.fiber`

> For the proof only. The represented width is k+1.

```lean
def fiber : Nat → Bool → List Output
  | 0, b => [[b]]
  | k+1, b => (fiber k b).map (false :: ·) ++ (fiber k (!b)).map (true :: ·)
```

**theorem** `Affine418.fiber_length` (proof elided · prova elidida)

```lean
theorem fiber_length (k : Nat) (b : Bool) : (fiber k b).length = 2^k := …
```

**theorem** `Affine418.fiber_simple` (proof elided · prova elidida)

```lean
theorem fiber_simple (k : Nat) (b : Bool) : (fiber k b).Nodup := …
```

**theorem** `Affine418.fiber_spec` (proof elided · prova elidida)

```lean
theorem fiber_spec (k : Nat) (b : Bool) (w : Output) :
    w ∈ fiber k b ↔ w.length = k+1 ∧ parity w = b := …
```

**def** `Affine418.hitClass`

```lean
def hitClass (k : Nat) (b : Bool) (ws : List Output) : Bool :=
  decide (ws.dedup.length = 2^k) &&
    ws.all (fun w => w.length == k+1 && parity w == b)
```

**theorem** `Affine418.by_count` (proof elided · prova elidida)

```lean
theorem by_count (k : Nat) (b : Bool) (ws : List Output)
    (h : hitClass k b ws = true) (y : Output) (hy : y.length = k+1) :
    y ∈ ws ↔ parity y = b := …
```

**def** `Affine418.sumRows`

```lean
def sumRows : System n → Row n
  | [] => constRow n false
  | r::rs => add r (sumRows rs)
```

**theorem** `Affine418.sum_correct` (proof elided · prova elidida)

```lean
theorem sum_correct (g : System n) (x : Bits n) :
    value (sumRows g) x = parity (observe g x) := …
```

**structure** `Affine418.Group`

```lean
structure Group (n : Nat) where
  support : System n
  blocked : List Output
  charge : Bool
```

**def** `Affine418.recognized`

```lean
def recognized (g : Group n) :=
  match g.support.length with
  | 0 => false
  | k+1 => hitClass k g.charge g.blocked
```

**def** `Affine418.equation`

```lean
def equation (g : Group n) :=
  add (sumRows g.support) (constRow n (!g.charge))
```

**theorem** `Affine418.extract_iff` (proof elided · prova elidida)

```lean
theorem extract_iff (g : Group n) (x : Bits n) (hr : recognized g = true) :
    value (equation g) x = false ↔ observe g.support x ∉ g.blocked := …
```

**def** `Affine418.forbid`

> One forbidden word is the clause asserting some differing bit.
>     Words of a wrong length can match no observation and are harmless.

```lean
def forbid : System n → Output → System n
  | [], [] => []
  | r::rs, b::bs => add r (constRow n b) :: forbid rs bs
  | [], _::_ => [constRow n true]
  | _::_, [] => [constRow n true]
```

**theorem** `Affine418.forbid_iff` (proof elided · prova elidida)

```lean
theorem forbid_iff (g : System n) (w : Output) (x : Bits n) :
    (observe (forbid g w) x).any id = true ↔ observe g x ≠ w := …
```

**def** `Affine418.equations`

```lean
def equations (gs : List (Group n)) := (gs.filter recognized).map equation
```

**def** `Affine418.remaining`

```lean
def remaining (gs : List (Group n)) :=
  (gs.filter fun g => !recognized g).flatMap fun g => g.blocked.map (forbid g.support)
```

**def** `Affine418.accepts`

```lean
def accepts (gs : List (Group n)) (x : Bits n) :=
  ∀ g ∈ gs, observe g.support x ∉ g.blocked
```

**theorem** `Affine418.compile_iff` (proof elided · prova elidida)

```lean
theorem compile_iff (gs : List (Group n)) (x : Bits n) :
    (models (equations gs) x ∧ passes (remaining gs) x = true) ↔ accepts gs x := …
```

**def** `Affine418.decideGroups`

```lean
def decideGroups (gs : List (Group n)) := mixed (equations gs) (remaining gs)
```

**theorem** `Affine418.groups_decide` (proof elided · prova elidida)

```lean
theorem groups_decide (gs : List (Group n)) :
    decideGroups gs = true ↔ ∃ x, accepts gs x := …
```

### `TGLExt.Paridade418.Holes` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Holes.lean)

> The missing subsets test. The powersets occur only in the proof.
>     No enumeration of them is required by capacityCheck.

**abbrev** `Affine418.Nodes`

```lean
abbrev Nodes := Finset Nat
```

**abbrev** `Affine418.Rows`

```lean
abbrev Rows := Finset Nodes
```

**def** `Affine418.uniform`

```lean
def uniform (v : Nodes) (k : Nat) (f : Rows) : Prop := ∀ c ∈ f, c ⊆ v ∧ c.card = k
```

**def** `Affine418.missing`

```lean
def missing (n k count : Nat) := Nat.choose n k - count
```

**theorem** `Affine418.hole_bound` (proof elided · prova elidida)

```lean
theorem hole_bound (v s : Nodes) (k : Nat) (f : Rows)
    (hu : uniform v k f) (hs : s ⊆ v) (ha : ∀ c ∈ f, ¬c ⊆ s) :
    Nat.choose s.card k ≤ missing v.card k f.card := …
```

**def** `Affine418.capacityCheck`

```lean
def capacityCheck (n a b p q : Nat) : Bool :=
  (List.range (n+1)).all fun z =>
    decide (missing n a p < Nat.choose z a ∨ missing n b q < Nat.choose (n-z) b)
```

**def** `Affine418.realizes`

```lean
def realizes (_v : Nodes) (pos neg : Rows) (x : Nat → Bool) : Prop :=
  (∀ c ∈ pos, ∃ i ∈ c, x i = true) ∧ (∀ c ∈ neg, ∃ i ∈ c, x i = false)
```

**theorem** `Affine418.no_split` (proof elided · prova elidida)

```lean
theorem no_split (v : Nodes) (a b : Nat) (pos neg : Rows)
    (hp : uniform v a pos) (hn : uniform v b neg)
    (h : capacityCheck v.card a b pos.card neg.card = true) :
    ¬∃ x, realizes v pos neg x := …
```

**theorem** `Affine418.seven_four` (proof elided · prova elidida)

```lean
theorem seven_four : capacityCheck 7 4 4 35 35 = true := …
```

**theorem** `Affine418.nine_with_holes` (proof elided · prova elidida)

```lean
theorem nine_with_holes : capacityCheck 9 4 4 124 124 = true := …
```

### `TGLExt.Paridade418.Image` · v419 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Image.lean)

> Elimination computes the complete image of the remaining affine forms
>     on the solution set. Only visible directions double the image.

**abbrev** `Affine418.Output`

```lean
abbrev Output := List Bool
```

**def** `Affine418.observe`

```lean
def observe (g : System n) (x : Bits n) : Output := g.map fun r => value r x
```

**def** `Affine418.flipBy`

```lean
def flipBy (mask y : Output) : Output := List.zipWith (fun a b => a ^^ b) mask y
```

**def** `Affine418.directions`

```lean
def directions (g : System (n+1)) := g.map head
```

**theorem** `Affine418.observe_lower` (proof elided · prova elidida)

```lean
theorem observe_lower (p : Row n) (g : System (n+1)) (x : Bits n) :
    observe (lower p g) x = observe g (.push (value p x) x) := …
```

**theorem** `Affine418.flip_bit` (proof elided · prova elidida)

```lean
theorem flip_bit : ∀ a b c : Bool, (a ^^ ((a && b) ^^ c)) = ((a && !b) ^^ c) := …
```

**theorem** `Affine418.flip_observe` (proof elided · prova elidida)

```lean
theorem flip_observe (g : System (n+1)) (b : Bool) (x : Bits n) :
    flipBy (directions g) (observe g (.push b x)) = observe g (.push (!b) x) := …
```

**theorem** `Affine418.observe_free` (proof elided · prova elidida)

```lean
theorem observe_free (g : System (n+1)) (a b : Bool) (x : Bits n)
    (h : active g = false) :
    observe g (.push a x) = observe g (.push b x) := …
```

**def** `Affine418.chooseRow`

```lean
def chooseRow (f g : System (n+1)) : Row n :=
  if active f then pivot f else pivot g
```

**def** `Affine418.visible`

```lean
def visible (f g : System (n+1)) := (!active f) && active g
```

**def** `Affine418.liftImage`

```lean
def liftImage (f g : System (n+1)) (ys : List Output) : List Output :=
  if visible f g then ys ++ ys.map (flipBy (directions g)) else ys
```

**def** `Affine418.imageRows`

```lean
def imageRows : {n : Nat} → System n → System n → List Output
  | 0, f, g => if solve f then [observe g .nil] else []
  | _+1, f, g =>
    let p := chooseRow f g
    liftImage f g (imageRows (lower p f) (lower p g))
```

**def** `Affine418.rank`

```lean
def rank : {n : Nat} → System n → System n → Nat
  | 0, _, _ => 0
  | _+1, f, g =>
    let p := chooseRow f g
    rank (lower p f) (lower p g) + (visible f g).toNat
```

**theorem** `Affine418.chosen_valid` (proof elided · prova elidida)

```lean
theorem chosen_valid (f g : System (n+1)) (x : Bits n) (b : Bool)
    (h : models f (.push b x)) :
    models f (.push (value (chooseRow f g) x) x) := …
```

**theorem** `Affine418.lift_iff` (proof elided · prova elidida)

```lean
theorem lift_iff (f g : System (n+1)) (z : Output) (ys : List Output) :
    z ∈ liftImage f g ys ↔ z ∈ ys ∨
      (visible f g = true ∧ ∃ y ∈ ys, flipBy (directions g) y = z) := …
```

**theorem** `Affine418.image_exact` (proof elided · prova elidida)

```lean
theorem image_exact (f g : System n) (z : Output) :
    z ∈ imageRows f g ↔ ∃ x, models f x ∧ observe g x = z := …
```

**theorem** `Affine418.rank_bound` (proof elided · prova elidida)

```lean
theorem rank_bound (f g : System n) : rank f g ≤ n := …
```

**theorem** `Affine418.image_count` (proof elided · prova elidida)

```lean
theorem image_count (f g : System n) :
    (imageRows f g).length = if solve f then 2^rank f g else 0 := …
```

### `TGLExt.Paridade418.Lower` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Lower.lean)

> A family forcing full image size on a single, easily satisfiable clause.
>     The lower bound concerns full image materialization, not SAT itself.

**def** `Affine418.coordinates`

```lean
def coordinates : (n : Nat) → System n
  | 0 => []
  | n+1 => .col true (constRow n false) :: (coordinates n).map (.col false)
```

**def** `Affine418.padding`

```lean
def padding (n m : Nat) : System n := List.replicate m (constRow n false)
```

**theorem** `Affine418.add_zero` (proof elided · prova elidida)

```lean
theorem add_zero {n : Nat} (r : Row n) : add r (constRow n false) = r := …
```

**theorem** `Affine418.coordinates_length` (proof elided · prova elidida)

```lean
theorem coordinates_length (n : Nat) : (coordinates n).length = n := …
```

**theorem** `Affine418.scan_pad` (proof elided · prova elidida)

```lean
theorem scan_pad (n m : Nat) :
    active (padding (n+1) m ++ coordinates (n+1)) = true ∧
    pivot (padding (n+1) m ++ coordinates (n+1)) = constRow n false := …
```

**theorem** `Affine418.advance_pad` (proof elided · prova elidida)

```lean
theorem advance_pad (n m : Nat) :
    lower (constRow n false) (padding (n+1) m ++ coordinates (n+1)) =
      padding n (m+1) ++ coordinates n := …
```

**theorem** `Affine418.full_rank` (proof elided · prova elidida)

```lean
theorem full_rank (n m : Nat) :
    rank [] (padding n m ++ coordinates n) = n := …
```

**theorem** `Affine418.forbid_zero` (proof elided · prova elidida)

```lean
theorem forbid_zero {n : Nat} (g : System n) :
    forbid g (List.replicate g.length false) = g := …
```

**def** `Affine418.oneClause`

```lean
def oneClause (n : Nat) : Group n :=
  ⟨coordinates n,[List.replicate n false],false⟩
```

**theorem** `Affine418.incomplete_class` (proof elided · prova elidida)

```lean
theorem incomplete_class (k : Nat) : recognized (oneClause (k+2)) = false := …
```

**theorem** `Affine418.inputs_size` (proof elided · prova elidida)

```lean
theorem inputs_size (n : Nat) : size [oneClause n] = 3*n+3 := …
```

**theorem** `Affine418.easy_exponential` (proof elided · prova elidida)

```lean
theorem easy_exponential (k : Nat) :
    let gs := …
```

### `TGLExt.Paridade418.Mixed` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Mixed.lean)

> A mixed conjunction of affine equations and disjunctions of affine
>     literals. The logical answer uses only the attainable list of literal
>     values. Charges include all generated lists, even if any stops early.

**abbrev** `Affine418.Conditions`

```lean
abbrev Conditions (n : Nat) := List (System n)
```

**def** `Affine418.passes`

```lean
def passes (g : Conditions n) (x : Bits n) : Bool :=
  g.all fun c => (observe c x).any id
```

**def** `Affine418.readGroups`

```lean
def readGroups : List Nat → Output → Bool
  | [], _ => true
  | m::ms, y => (y.take m).any id && readGroups ms (y.drop m)
```

**theorem** `Affine418.grouped` (proof elided · prova elidida)

```lean
theorem grouped (g : Conditions n) (x : Bits n) :
    readGroups (g.map List.length) (observe g.flatten x) = passes g x := …
```

**def** `Affine418.mixed`

```lean
def mixed (f : System n) (g : Conditions n) :=
  (imageRows f g.flatten).any (readGroups (g.map List.length))
```

**theorem** `Affine418.mixed_iff` (proof elided · prova elidida)

```lean
theorem mixed_iff (f : System n) (g : Conditions n) :
    mixed f g = true ↔ ∃ x, models f x ∧ passes g x = true := …
```

**def** `Affine418.sweep`

> One dense sweep with both tables, and a sweep for the flips and copies
>     of each resulting word. Includes empty inputs.

```lean
def sweep (n m : Nat) := charge n m + 4*(m+1)
```

**def** `Affine418.debit`

```lean
def debit : {n : Nat} → System n → System n → Nat
  | 0, f, g => sweep 0 (f.length+g.length)
  | n+1, f, g =>
    let p := chooseRow f g
    debit (lower p f) (lower p g) +
      sweep (n+1) (f.length+g.length) * (1 + (imageRows f g).length)
```

**theorem** `Affine418.sweep_le` (proof elided · prova elidida)

```lean
theorem sweep_le {a b : Nat} (h : a ≤ b) (m : Nat) :
    sweep a m ≤ sweep b m := …
```

**theorem** `Affine418.list_limit` (proof elided · prova elidida)

```lean
theorem list_limit (f g : System n) : (imageRows f g).length ≤ 2^rank f g := …
```

**theorem** `Affine418.debit_bound` (proof elided · prova elidida)

```lean
theorem debit_bound (f g : System n) (N R : Nat) (hn : n ≤ N) (hr : rank f g ≤ R) :
    debit f g ≤ (n+1) * (sweep N (f.length+g.length) * (1+2^R)) := …
```

**def** `Affine418.readFee`

```lean
def readFee (g : Conditions n) := 4*(1+g.length+g.flatten.length)
```

**def** `Affine418.total`

```lean
def total (f : System n) (g : Conditions n) :=
  debit f g.flatten + readFee g * (1+(imageRows f g.flatten).length)
```

**def** `Affine418.polynomial`

```lean
def polynomial (f : System n) (g : Conditions n) :=
  (n+1) * sweep n (f.length+g.flatten.length) + readFee g
```

**theorem** `Affine418.paid_mixed` (proof elided · prova elidida)

```lean
theorem paid_mixed (f : System n) (g : Conditions n) :
    (mixed f g = true ↔ ∃ x, models f x ∧ passes g x = true) ∧
    total f g ≤ polynomial f g * (1+2^rank f g.flatten) := …
```

**theorem** `Affine418.paid_small_rank` (proof elided · prova elidida)

```lean
theorem paid_small_rank (f : System n) (g : Conditions n) (bound : Nat)
    (h : 2^rank f g.flatten ≤ bound) :
    total f g ≤ polynomial f g * (1+bound) := …
```

### `TGLExt.PombosNaFita418.ACasaForaDoBalde` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/ACasaForaDoBalde.lean)

> # A casa dos pombos sem a diagonal não mora no balde logarítmico
>
> `TGLExt.AMaquinaDasMortesDecide.a_largura_logaritmica_esta_em_P` decide `decideSAT` na fita, com
> relógio polinomial, nas fórmulas que têm largura induzida `w` com `2^(w+1) ≤ L^c`
> (`LarguraLogaritmica c`, `L` o comprimento da entrada). A pergunta aqui é se a casa dos pombos
> verdadeira (pares `u ≠ v`, sem a diagonal; `ParedeDasMortes418.aEntradaDosPombos b`, com `b + 1`
> pombos e `b` buracos) mora nesse balde para algum `c` fixo.
>
> * `os_buracos_cabem`: `b ≤ L` na entrada da casa.
> * ★★ `a_casa_nao_mora_no_balde_logaritmico`: para todo `c` há `b` tal que a casa não tem
>   largura induzida `w` nenhuma com `2^(w+1) ≤ L^c`.
> * ★ `a_casa_fora_do_balde`: para todo `c` há uma casa que não é fórmula de `LarguraLogaritmica c`.
>   Nenhum balde logarítmico fixo guarda a família inteira.
>
> A prova junta duas peças já fechadas: a cota das rodadas pela largura
> (`AMaquinaDasMortesDecide.a_sombra_da_maquina_pela_largura`: toda rodada tem no máximo
> `L·4^(w+1) + 1` vetores) e a parede das rodadas na casa
> (`ParedeDasMortes418.a_maior_rodada_nao_e_polinomial`).
>
> Limite: é a largura na ordem das letras desta máquina. Não é a cota de Haken (resolução em geral,
> [KNOWN], fora do kernel). Na família, o bit é `p ≤ b` e se decide por outra via; isso não toca
> `AFronteira`, que segue [OPEN].
>
> Sem sorry, sem axioma novo.

**theorem** `ParedeDasMortes418.os_buracos_cabem` (proof elided · prova elidida)

> O número de buracos não passa do comprimento da entrada da casa.

```lean
theorem os_buracos_cabem (b : ℕ) : b ≤ (codificaSoFormula (aEntradaDosPombos b)).length := …
```

**theorem** `ParedeDasMortes418.a_casa_nao_mora_no_balde_logaritmico` (proof elided · prova elidida)

> ★★ **A CASA NÃO MORA NO BALDE LOGARÍTMICO.** Para todo expoente `c` há uma casa dos pombos
> verdadeira (`b + 1` pombos, `b` buracos, sem a diagonal) sem largura induzida `w` com
> `2^(w+1) ≤ L^c`.

```lean
theorem a_casa_nao_mora_no_balde_logaritmico (c : ℕ) :
    ∃ b, ¬ ∃ w, ALarguraInduzida.LarguraInduzida (AMaquinaDasMortesDecide.cnf (aEntradaDosPombos b)) w ∧
      2 ^ (w + 1) ≤ (codificaSoFormula (aEntradaDosPombos b)).length ^ c := …
```

**theorem** `ParedeDasMortes418.a_casa_fora_do_balde` (proof elided · prova elidida)

> ★ **A CASA FORA DO BALDE.** Para todo `c` há uma casa dos pombos verdadeira que não é fórmula de
> `AMaquinaDasMortesDecide.LarguraLogaritmica c`.

```lean
theorem a_casa_fora_do_balde (c : ℕ) :
    ∃ b, ∀ F : AMaquinaDasMortesDecide.LarguraLogaritmica c, F.1 ≠ aEntradaDosPombos b := …
```

### `TGLExt.PombosNaFita418.ADiagonalDosNegativos` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/ADiagonalDosNegativos.lean)

> # A diagonal dos negativos
>
> A parte negativa de `phpCNF p b` (e portanto a saída da máquina dos negativos,
> `negativosComFinal`) percorre **todos** os pares `(u, v)` com o mesmo buraco, inclusive
> `u = v`. O par diagonal `[(u, false), (u, false)]` é a cláusula `¬u ∨ ¬u = ¬u`: cada
> variável, em conflito só consigo mesma, é devolvida como falsa.
>
> * `a_diagonal_esta_nos_negativos`: para todo `u < p·b`, o par diagonal está nos negativos.
> * ★ `php_sem_nome_para_todo_b`: com `p ≥ 1`, a fórmula é sem Nome para **todo** `b`,
>   inclusive `b ≥ p` (há buracos de sobra): basta o primeiro bloco e a diagonal.
> * `um_pombo_num_buraco`: `phpCNF 1 1` é `[[x₀], [¬x₀, ¬x₀]]`, sem Nome, enquanto
>   `sem_a_diagonal_um_pombo_cabe` (`[[x₀]]`) tem Nome.
>
> Leitura franca: a família tipada não é a casa dos pombos de Haken; é refutada já pelas cláusulas unitárias da diagonal com o bloco de um pombo. A parede de resolução (Haken [KNOWN]) vale para a PHP sem a diagonal (pares `u ≠ v`), com `n + 1` pombos em `n` buracos (`PHP_formula`). O reconhecimento e a parede de `AParedeDaFamilia` não
> mudam; `AFronteira` segue [OPEN].

**theorem** `Fronteira418.a_diagonal_esta_nos_negativos` (proof elided · prova elidida)

> Para todo `u < p·b`, o par diagonal `¬u ∨ ¬u` está nos negativos.

```lean
theorem a_diagonal_esta_nos_negativos (p b u : ℕ) (hu : u < p * b) :
    [(u, false), (u, false)] ∈ negativosPHPSerial p b := …
```

**theorem** `Fronteira418.o_primeiro_bloco_esta_na_formula` (proof elided · prova elidida)

> O bloco do primeiro pombo está na fórmula.

```lean
theorem o_primeiro_bloco_esta_na_formula (p b : ℕ) (hp : 1 ≤ p) :
    blocoPHPSerial b 0 ∈ aFormulaNaFita (phpCNF p b) := …
```

**theorem** `Fronteira418.php_sem_nome_para_todo_b` (proof elided · prova elidida)

> ★ Com pelo menos um pombo, a fórmula é sem Nome para todo número de buracos.

```lean
theorem php_sem_nome_para_todo_b (p b : ℕ) (hp : 1 ≤ p) :
    decideSAT (aFormulaNaFita (phpCNF p b)) = false := …
```

**theorem** `Fronteira418.um_pombo_num_buraco_forma` (proof elided · prova elidida)

> Um pombo e um buraco: a fórmula tipada é `[[x₀], [¬x₀, ¬x₀]]`.

```lean
theorem um_pombo_num_buraco_forma :
    aFormulaNaFita (phpCNF 1 1) = [[(0, true)], [(0, false), (0, false)]] := …
```

**theorem** `Fronteira418.um_pombo_num_buraco` (proof elided · prova elidida)

> …e ela é sem Nome, embora um pombo caiba num buraco.

```lean
theorem um_pombo_num_buraco : decideSAT (aFormulaNaFita (phpCNF 1 1)) = false := …
```

**theorem** `Fronteira418.sem_a_diagonal_um_pombo_cabe` (proof elided · prova elidida)

> Sem a diagonal, `[[x₀]]` tem Nome.

```lean
theorem sem_a_diagonal_um_pombo_cabe : decideSAT [[(0, true)]] = true := …
```

### `TGLExt.PombosNaFita418.AParedeDaFamilia` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/AParedeDaFamilia.lean)

> # A parede da família: o que o reconhecimento na fita fecha, e o que não fecha
>
> A cadeia dos pombos fecha a cota de uma maneira: um reconhecedor `R` na fita, polinomial,
> que só diz `true` em fórmula sem Nome (`ReconhecedorSeguro`). A família PHP é o primeiro exemplo (`reconhecePHP_naFita`); aqui, PHP nomeia a família tipada `phpCNF`, com a diagonal, e a casa dos pombos de Haken é `PHP_formula` (`Fronteira418.QWEN.PombosFechamento`). Aqui, em teorema geral, até onde essa maneira vai:
>
> * ★ `a_parede_das_familias`: existe um reconhecedor na fita, seguro e **completo** (diz
>   `true` em toda fórmula sem Nome) se e somente se vale `AFronteira`. Cobrir por
>   reconhecimento todas as fórmulas sem Nome é a própria fronteira, nem mais nem menos.
> * `o_reconhecedor_PHP_e_seguro`: o PHP está na fita e é seguro.
> * Parede do PHP: `a_escrita_exata_nao_e_fechada_por_permutacao` (para todo `b < p` com
>   `b ≥ 1`, trocar a ordem dos dois grupos de cláusulas dá uma fórmula sem Nome, permutação
>   da PHP, que o reconhecedor não vê) e `o_reconhecedor_PHP_nao_e_completo`.
>
> Leitura franca: o reconhecimento pela escrita exata não generaliza sozinho; o passo
> seguinte por esta via é reconhecer famílias maiores (por exemplo, a PHP a menos de ordem
> e de nomes), e qualquer família que cubra todas as fórmulas sem Nome é `AFronteira`
> [OPEN].

**def** `Fronteira418.ReconhecedorSeguro`

> Um reconhecedor seguro: só diz `true` em fórmula sem Nome.

```lean
def ReconhecedorSeguro (R : List (List (ℕ × Bool)) → Bool) : Prop :=
  ∀ f, R f = true → decideSAT f = false
```

**def** `Fronteira418.ReconhecedorCompleto`

> Um reconhecedor completo: diz `true` em toda fórmula sem Nome.

```lean
def ReconhecedorCompleto (R : List (List (ℕ × Bool)) → Bool) : Prop :=
  ∀ f, decideSAT f = false → R f = true
```

**def** `Fronteira418.ReconhecedorNaFita`

> O reconhecedor está na fita, no contrato polinomial do Mathlib.

```lean
def ReconhecedorNaFita (R : List (List (ℕ × Bool)) → Bool) : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida R)
```

**theorem** `Fronteira418.seguro_e_completo_e_o_complemento` (proof elided · prova elidida)

> Seguro e completo é exatamente o complemento do bit.

```lean
theorem seguro_e_completo_e_o_complemento {R : List (List (ℕ × Bool)) → Bool}
    (hs : ReconhecedorSeguro R) (hc : ReconhecedorCompleto R) :
    ∀ f, R f = !decideSAT f := …
```

**theorem** `Fronteira418.a_parede_das_familias` (proof elided · prova elidida)

> ★ A parede das famílias: um reconhecedor na fita, seguro e completo, existe se e
> somente se vale `AFronteira`.

```lean
theorem a_parede_das_familias :
    (∃ R, ReconhecedorNaFita R ∧ ReconhecedorSeguro R ∧ ReconhecedorCompleto R) ↔
      AFronteira := …
```

**theorem** `Fronteira418.o_reconhecedor_PHP_e_seguro` (proof elided · prova elidida)

> O reconhecedor PHP está na fita e é seguro.

```lean
theorem o_reconhecedor_PHP_e_seguro :
    ReconhecedorNaFita reconhecePHP ∧ ReconhecedorSeguro reconhecePHP := …
```

**theorem** `Fronteira418.verifica_perm` (proof elided · prova elidida)

> A verificação não depende da ordem das cláusulas.

```lean
theorem verifica_perm {g h : List (List (ℕ × Bool))} (hp : g.Perm h) (bs : List Bool) :
    verificaNaFita g bs = verificaNaFita h bs := …
```

**theorem** `Fronteira418.decideSAT_perm` (proof elided · prova elidida)

> O bit não depende da ordem das cláusulas.

```lean
theorem decideSAT_perm {g h : List (List (ℕ × Bool))} (hp : g.Perm h) :
    decideSAT g = decideSAT h := …
```

**def** `Fronteira418.phpTrocada`

> A PHP com os dois grupos de cláusulas trocados: negativos primeiro.

```lean
def phpTrocada (p b : ℕ) : List (List (ℕ × Bool)) :=
  negativosPHPSerial p b ++ positivosPHPSerial p b
```

**theorem** `Fronteira418.phpTrocada_perm` (proof elided · prova elidida)

```lean
theorem phpTrocada_perm (p b : ℕ) : (phpTrocada p b).Perm (aFormulaNaFita (phpCNF p b)) := …
```

**theorem** `Fronteira418.phpTrocada_sem_nome` (proof elided · prova elidida)

```lean
theorem phpTrocada_sem_nome (p b : ℕ) (h : b < p) : decideSAT (phpTrocada p b) = false := …
```

**theorem** `Fronteira418.par_zero_nos_negativos` (proof elided · prova elidida)

> Com um pombo e um buraco, há o par negativo da variável zero.

```lean
theorem par_zero_nos_negativos (p b : ℕ) (hp : 1 ≤ p) (hb : 1 ≤ b) :
    [((0 : ℕ), false), ((0 : ℕ), false)] ∈ negativosPHPSerial p b := …
```

**theorem** `Fronteira418.phpTrocada_escapa` (proof elided · prova elidida)

> O reconhecedor não vê a PHP com os grupos trocados.

```lean
theorem phpTrocada_escapa (p b : ℕ) (hbp : b < p) (hb : 1 ≤ b) :
    reconhecePHP (phpTrocada p b) = false := …
```

**theorem** `Fronteira418.a_escrita_exata_nao_e_fechada_por_permutacao` (proof elided · prova elidida)

> Parede: para todo `b < p` com `b ≥ 1` há uma permutação das cláusulas da PHP, sem Nome,
> que o reconhecedor pela escrita exata não vê.

```lean
theorem a_escrita_exata_nao_e_fechada_por_permutacao (p b : ℕ) (hbp : b < p) (hb : 1 ≤ b) :
    ∃ g : List (List (ℕ × Bool)), g.Perm (aFormulaNaFita (phpCNF p b)) ∧
      decideSAT g = false ∧ reconhecePHP g = false := …
```

**theorem** `Fronteira418.o_reconhecedor_PHP_nao_e_completo` (proof elided · prova elidida)

> Parede: o reconhecedor PHP não é completo.

```lean
theorem o_reconhecedor_PHP_nao_e_completo : ¬ ReconhecedorCompleto reconhecePHP := …
```

### `TGLExt.PombosNaFita418.AParedeDaMaquinaDasMortes` · v419 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/AParedeDaMaquinaDasMortes.lean)

> # A parede da máquina das mortes na casa dos pombos
>
> A máquina das mortes (`AMaquinaDasMortesNaFita.mortesTM`) escreve `decideSAT f` para toda fórmula
> (`AMaquinaDasMortesDecide.a_ponte`), e o seu prazo é polinomial na entrada e na maior rodada
> (`a_saida_com`, `tempo_poli`). Aqui a maior rodada é medida, em teorema, na casa dos pombos
> verdadeira (`phpVerdadeira (b + 1) b`, pares `u ≠ v`, sem a diagonal):
>
> * `invariante_dos_pombos`: matando as letras `0, …, k − 1` do primeiro pombo, na ordem da máquina,
>   a sombra contém, para toda escolha `t` de um outro pombo em cada buraco já morto, a face
>   `{x₀ⱼ : k ≤ j < b} ∪ {¬x_{t(j), j} : j < k}`.
> * `a_sombra_cresce`: depois das `b` primeiras mortes a sombra tem ao menos `q^b` faces
>   (`q` = número de outros pombos).
> * ★ `a_rodada_dos_pombos`: a rodada `b` da máquina, na entrada da casa dos pombos com `b + 1`
>   pombos e `b` buracos, tem ao menos `b^b` vetores.
> * `o_comprimento_dos_pombos`: essa entrada tem comprimento `L ≤ 8 (b + 1)^7`.
> * ★★ `a_maior_rodada_nao_e_polinomial`: para todo `c` há `b` com `L^c` menor que a rodada `b`.
>   Nenhuma potência do comprimento da entrada cota a maior rodada desta máquina.
>
> Limite: é a parede desta máquina, nesta ordem das letras. Não é a cota de Haken (resolução em
> geral, [KNOWN], fora do kernel), não é cota inferior de passos de TM, e não diz nada sobre outras
> máquinas. A rota do relógio pela maior rodada não dá prazo polinomial em toda fórmula;
> `AFronteira` segue [OPEN].
>
> Sem sorry, sem axioma novo.

**def** `ParedeDasMortes418.aLetraDaSombra`

> A letra `v` entre as `n` letras da sombra (a mesma redução da máquina, `v % n`).

```lean
def aLetraDaSombra {n : ℕ} (hn : 0 < n) (v : ℕ) : Fin n := ⟨v % n, Nat.mod_lt _ hn⟩
```

**theorem** `ParedeDasMortes418.aLetraDaSombra_val` (proof elided · prova elidida)

```lean
theorem aLetraDaSombra_val {n : ℕ} (hn : 0 < n) {v : ℕ} (hv : v < n) :
    (aLetraDaSombra hn v).val = v := …
```

**theorem** `ParedeDasMortes418.aLetraDaSombra_inj` (proof elided · prova elidida)

```lean
theorem aLetraDaSombra_inj {n : ℕ} (hn : 0 < n) {v w : ℕ} (hv : v < n) (hw : w < n)
    (h : aLetraDaSombra hn v = aLetraDaSombra hn w) : v = w := …
```

**def** `ParedeDasMortes418.aLetraDoOutro`

> A letra do pombo `o + 1` no buraco `j` (o pombo `0` tem as letras `0, …, b − 1`).

```lean
def aLetraDoOutro (b o j : ℕ) : ℕ := j + b * (o + 1)
```

**theorem** `ParedeDasMortes418.aLetraDoOutro_ge` (proof elided · prova elidida)

```lean
theorem aLetraDoOutro_ge (b o j : ℕ) : b ≤ aLetraDoOutro b o j := …
```

**theorem** `ParedeDasMortes418.aLetraDoOutro_inj` (proof elided · prova elidida)

```lean
theorem aLetraDoOutro_inj {b o o' j j' : ℕ} (hj : j < b) (hj' : j' < b)
    (h : aLetraDoOutro b o j = aLetraDoOutro b o' j') : o = o' ∧ j = j' := …
```

**def** `ParedeDasMortes418.aFaceDoResto`

> A face que sobra depois de `k` mortes: as letras vivas do pombo `0` afirmadas, e em cada
> buraco morto `j < k` a negação do outro pombo `t j`.

```lean
def aFaceDoResto {n : ℕ} (hn : 0 < n) (b k : ℕ) (t : ℕ → ℕ) : Finset (Fin n × Bool) :=
  (Finset.Ico k b).image (fun j => (aLetraDaSombra hn j, true)) ∪
    (Finset.range k).image (fun j => (aLetraDaSombra hn (aLetraDoOutro b (t j) j), false))
```

**def** `ParedeDasMortes418.aFaceDoPar`

> A face do par: `¬x₀ⱼ ∨ ¬x_{o+1, j}`.

```lean
def aFaceDoPar {n : ℕ} (hn : 0 < n) (b o j : ℕ) : Finset (Fin n × Bool) :=
  {(aLetraDaSombra hn j, false), (aLetraDaSombra hn (aLetraDoOutro b o j), false)}
```

**theorem** `ParedeDasMortes418.mem_aFaceDoResto` (proof elided · prova elidida)

```lean
theorem mem_aFaceDoResto {n : ℕ} (hn : 0 < n) (b k : ℕ) (t : ℕ → ℕ) (p : Fin n × Bool) :
    p ∈ aFaceDoResto hn b k t ↔
      (∃ j, (k ≤ j ∧ j < b) ∧ (aLetraDaSombra hn j, true) = p) ∨
        (∃ j, j < k ∧ (aLetraDaSombra hn (aLetraDoOutro b (t j) j), false) = p) := …
```

**theorem** `ParedeDasMortes418.mem_aFaceDoPar` (proof elided · prova elidida)

```lean
theorem mem_aFaceDoPar {n : ℕ} (hn : 0 < n) (b o j : ℕ) (p : Fin n × Bool) :
    p ∈ aFaceDoPar hn b o j ↔
      p = (aLetraDaSombra hn j, false) ∨ p = (aLetraDaSombra hn (aLetraDoOutro b o j), false) := …
```

**theorem** `ParedeDasMortes418.os_sinais_diferem` (proof elided · prova elidida)

```lean
theorem os_sinais_diferem {n : ℕ} {a c : Fin n} (e : (a, true) = (c, false)) : False := …
```

**theorem** `ParedeDasMortes418.a_morte_da_letra` (proof elided · prova elidida)

> A morte da letra `k` junta a face do resto com a face do par do buraco `k`: sai a face do resto
> com `k + 1` buracos mortos.

```lean
theorem a_morte_da_letra {n : ℕ} (hn : 0 < n) (b q k : ℕ) (hk : k < b) (t : ℕ → ℕ)
    (ht : ∀ j < k + 1, t j < q) (hO : ∀ o < q, ∀ j < b, aLetraDoOutro b o j < n) (hb : b ≤ n)
    (S : Finset (Finset (Fin n × Bool)))
    (hR : aFaceDoResto hn b k t ∈ S) (hP : aFaceDoPar hn b (t k) k ∈ S) :
    aFaceDoResto hn b (k + 1) t ∈ AMaquinaDasMortes.morteS (aLetraDaSombra hn k) S := …
```

**theorem** `ParedeDasMortes418.o_par_sobrevive` (proof elided · prova elidida)

> A face do par de um buraco ainda vivo sobrevive à morte de outra letra do pombo `0`.

```lean
theorem o_par_sobrevive {n : ℕ} (hn : 0 < n) (b o j k : ℕ) (hjk : j ≠ k) (hk : k < b) (hj : j < b)
    (hb : b ≤ n) (hO : aLetraDoOutro b o j < n) (S : Finset (Finset (Fin n × Bool)))
    (hS : aFaceDoPar hn b o j ∈ S) :
    aFaceDoPar hn b o j ∈ AMaquinaDasMortes.morteS (aLetraDaSombra hn k) S := …
```

**theorem** `ParedeDasMortes418.invariante_dos_pombos` (proof elided · prova elidida)

> O invariante das mortes do pombo `0`: depois de `k` mortes, todas as faces do resto com
> buracos mortos escolhidos estão na sombra, e os pares dos buracos vivos também.

```lean
theorem invariante_dos_pombos {n : ℕ} (hn : 0 < n) (b q : ℕ) (hb : b ≤ n)
    (hO : ∀ o < q, ∀ j < b, aLetraDoOutro b o j < n)
    (S₀ : Finset (Finset (Fin n × Bool)))
    (h0 : ∀ t : ℕ → ℕ, aFaceDoResto hn b 0 t ∈ S₀)
    (hP : ∀ o < q, ∀ j < b, aFaceDoPar hn b o j ∈ S₀) :
    ∀ k, k ≤ b → ∀ t : ℕ → ℕ, (∀ j < k, t j < q) →
      aFaceDoResto hn b k t ∈ AMaquinaDasMortes.mortesS ((List.finRange n).take k) S₀ ∧
        ∀ o < q, ∀ j, k ≤ j → j < b →
          aFaceDoPar hn b o j ∈ AMaquinaDasMortes.mortesS ((List.finRange n).take k) S₀
  | 0, _, t, _ => by
    rw [List.take_zero]
    exact ⟨h0 t, fun o ho j _ hj => hP o ho j hj⟩
  | k + 1, hk, t, ht => by
    obtain ⟨hR, hPk⟩ := …
```

**def** `ParedeDasMortes418.aEscolha`

> Uma escolha de outro pombo por buraco, estendida a `ℕ`.

```lean
def aEscolha {b q : ℕ} (g : Fin b → Fin q) (j : ℕ) : ℕ := if h : j < b then (g ⟨j, h⟩).val else 0
```

**theorem** `ParedeDasMortes418.aEscolha_val` (proof elided · prova elidida)

```lean
theorem aEscolha_val {b q : ℕ} (g : Fin b → Fin q) (j : Fin b) : aEscolha g j.val = (g j).val := …
```

**theorem** `ParedeDasMortes418.aEscolha_lt` (proof elided · prova elidida)

```lean
theorem aEscolha_lt {b q : ℕ} (g : Fin b → Fin q) (j : ℕ) (hj : j < b) : aEscolha g j < q := …
```

**def** `ParedeDasMortes418.aFaceDaEscolha`

> A face final de uma escolha.

```lean
def aFaceDaEscolha {n : ℕ} (hn : 0 < n) (b : ℕ) {q : ℕ} (g : Fin b → Fin q) : Finset (Fin n × Bool) :=
  aFaceDoResto hn b b (aEscolha g)
```

**theorem** `ParedeDasMortes418.a_sombra_cresce` (proof elided · prova elidida)

> ★ **A SOMBRA CRESCE.** Depois das `b` mortes do pombo `0`, a sombra tem ao menos `q^b` faces:
> uma por escolha de outro pombo em cada buraco.

```lean
theorem a_sombra_cresce {n : ℕ} (hn : 0 < n) (b q : ℕ) (hb : b ≤ n)
    (hO : ∀ o < q, ∀ j < b, aLetraDoOutro b o j < n)
    (S₀ : Finset (Finset (Fin n × Bool)))
    (h0 : ∀ t : ℕ → ℕ, aFaceDoResto hn b 0 t ∈ S₀)
    (hP : ∀ o < q, ∀ j < b, aFaceDoPar hn b o j ∈ S₀) :
    q ^ b ≤ (AMaquinaDasMortes.mortesS ((List.finRange n).take b) S₀).card := …
```

**def** `ParedeDasMortes418.aEntradaDosPombos`

> A entrada crua da casa dos pombos verdadeira com `b + 1` pombos e `b` buracos.

```lean
def aEntradaDosPombos (b : ℕ) : List (List (ℕ × Bool)) :=
  aFormulaNaFita (Fronteira418.QWEN.phpVerdadeira (b + 1) b)
```

**theorem** `ParedeDasMortes418.o_valor_do_pombo` (proof elided · prova elidida)

```lean
theorem o_valor_do_pombo {p b : ℕ} (i : Fin p) (j : Fin b) :
    (Fronteira418.varPHP i j).val = j.val + b * i.val := …
```

**def** `ParedeDasMortes418.oBlocoDoPrimeiro`

> O bloco do pombo `0`, cru.

```lean
def oBlocoDoPrimeiro (b : ℕ) : List (ℕ × Bool) :=
  (Fronteira418.blocoPHP (p := b + 1) (b := b) ⟨0, Nat.succ_pos b⟩).map fun l => (l.var.val, l.pos)
```

**theorem** `ParedeDasMortes418.mem_oBlocoDoPrimeiro` (proof elided · prova elidida)

```lean
theorem mem_oBlocoDoPrimeiro (b v : ℕ) (s : Bool) : (v, s) ∈ oBlocoDoPrimeiro b ↔ s = true ∧ v < b := …
```

**theorem** `ParedeDasMortes418.oBlocoDoPrimeiro_na_entrada` (proof elided · prova elidida)

```lean
theorem oBlocoDoPrimeiro_na_entrada (b : ℕ) : oBlocoDoPrimeiro b ∈ aEntradaDosPombos b := …
```

**def** `ParedeDasMortes418.oParCru`

> O par cru `¬x₀ⱼ ∨ ¬x_{o+1, j}`.

```lean
def oParCru (b o j : ℕ) : List (ℕ × Bool) := [(j, false), (aLetraDoOutro b o j, false)]
```

**theorem** `ParedeDasMortes418.oParCru_na_entrada` (proof elided · prova elidida)

```lean
theorem oParCru_na_entrada (b o j : ℕ) (ho : o < b) (hj : j < b) :
    oParCru b o j ∈ aEntradaDosPombos b := …
```

**theorem** `ParedeDasMortes418.mem_marca_da_sombra` (proof elided · prova elidida)

```lean
theorem mem_marca_da_sombra {n : ℕ} (hn : 0 < n) (C : List (ℕ × Bool)) (p : Fin n × Bool) :
    p ∈ OLimiteComoSombra.marca (AMaquinaDasMortesDecide.comoC n hn C) ↔
      ∃ q ∈ C, (aLetraDaSombra hn q.1, q.2) = p := …
```

**theorem** `ParedeDasMortes418.a_marca_esta_na_sombra` (proof elided · prova elidida)

```lean
theorem a_marca_esta_na_sombra {n : ℕ} (hn : 0 < n) (f : List (List (ℕ × Bool)))
    (C : List (ℕ × Bool)) (hC : C ∈ f) :
    OLimiteComoSombra.marca (AMaquinaDasMortesDecide.comoC n hn C) ∈
      OLimiteComoSombra.sombra (AMaquinaDasMortesDecide.comoCNF n hn f) := …
```

**theorem** `ParedeDasMortes418.a_face_do_bloco` (proof elided · prova elidida)

```lean
theorem a_face_do_bloco {n : ℕ} (hn : 0 < n) (b : ℕ) (f : List (List (ℕ × Bool)))
    (hB : oBlocoDoPrimeiro b ∈ f) (t : ℕ → ℕ) :
    aFaceDoResto hn b 0 t ∈ OLimiteComoSombra.sombra (AMaquinaDasMortesDecide.comoCNF n hn f) := …
```

**theorem** `ParedeDasMortes418.a_face_do_par` (proof elided · prova elidida)

```lean
theorem a_face_do_par {n : ℕ} (hn : 0 < n) (b o j : ℕ) (f : List (List (ℕ × Bool)))
    (hP : oParCru b o j ∈ f) :
    aFaceDoPar hn b o j ∈ OLimiteComoSombra.sombra (AMaquinaDasMortesDecide.comoCNF n hn f) := …
```

**theorem** `ParedeDasMortes418.a_rodada_dos_pombos` (proof elided · prova elidida)

> ★ **A RODADA DOS POMBOS.** Na entrada da casa dos pombos verdadeira com `b + 1` pombos e `b`
> buracos, a rodada `b` da máquina das mortes tem ao menos `b^b` vetores.

```lean
theorem a_rodada_dos_pombos (b : ℕ) :
    b ^ b ≤ (AMaquinaDasMortesNaFita.rodada^[b] (AMaquinaDasMortesNaFita.inicial
      (codificaSoFormula (aEntradaDosPombos b)).length (aEntradaDosPombos b))).length := …
```

**theorem** `ParedeDasMortes418.comprimento_flatMap_le` (proof elided · prova elidida)

```lean
theorem comprimento_flatMap_le {α β : Type} (g : α → List β) (M : ℕ) :
    ∀ l : List α, (∀ a ∈ l, (g a).length ≤ M) → (l.flatMap g).length ≤ l.length * M
  | [], _ => by simp
  | a :: l, h => by
    rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.add_mul, Nat.one_mul]
    have h1 := …
```

**theorem** `ParedeDasMortes418.comprimento_da_entrada` (proof elided · prova elidida)

```lean
theorem comprimento_da_entrada (f : List (List (ℕ × Bool))) :
    (codificaSoFormula f).length = (f.flatMap codificaClausula).length + 2 := …
```

**theorem** `ParedeDasMortes418.comprimento_cota` (proof elided · prova elidida)

```lean
theorem comprimento_cota (f : List (List (ℕ × Bool))) (W N : ℕ)
    (hW : ∀ C ∈ f, C.length ≤ W) (hN : ∀ C ∈ f, ∀ q ∈ C, q.1 < N) :
    (codificaSoFormula f).length ≤ f.length * (W * N + 1) + 2 := …
```

**theorem** `ParedeDasMortes418.indices_da_entrada` (proof elided · prova elidida)

```lean
theorem indices_da_entrada (b : ℕ) : ∀ C ∈ aEntradaDosPombos b, ∀ q ∈ C, q.1 < (b + 1) * b := …
```

**theorem** `ParedeDasMortes418.clausula_curta` (proof elided · prova elidida)

```lean
theorem clausula_curta (b : ℕ) (hb : 1 ≤ b) : ∀ C ∈ aEntradaDosPombos b, C.length ≤ b + 1 := …
```

**theorem** `ParedeDasMortes418.quantas_clausulas` (proof elided · prova elidida)

```lean
theorem quantas_clausulas (b : ℕ) :
    (aEntradaDosPombos b).length ≤ (b + 1) + ((b + 1) * b) * ((b + 1) * b) := …
```

**theorem** `ParedeDasMortes418.o_comprimento_dos_pombos` (proof elided · prova elidida)

> O comprimento da entrada da casa dos pombos é polinomial em `b`: `L ≤ 8 (b + 1)^7`.

```lean
theorem o_comprimento_dos_pombos (b : ℕ) (hb : 1 ≤ b) :
    (codificaSoFormula (aEntradaDosPombos b)).length ≤ 8 * (b + 1) ^ 7 := …
```

**theorem** `ParedeDasMortes418.a_maior_rodada_nao_e_polinomial` (proof elided · prova elidida)

> ★★ **A MAIOR RODADA NÃO É POLINOMIAL.** Para todo expoente `c` há uma casa dos pombos
> verdadeira cuja rodada `b` na máquina das mortes excede `L^c`, `L` o comprimento da entrada.
> É a parede desta máquina (nesta ordem das letras); não é Haken e não é cota de passos de TM.

```lean
theorem a_maior_rodada_nao_e_polinomial (c : ℕ) :
    ∃ b, (codificaSoFormula (aEntradaDosPombos b)).length ^ c <
      (AMaquinaDasMortesNaFita.rodada^[b] (AMaquinaDasMortesNaFita.inicial
        (codificaSoFormula (aEntradaDosPombos b)).length (aEntradaDosPombos b))).length := …
```

**theorem** `ParedeDasMortes418.nenhum_polinomio_cota_as_rodadas` (proof elided · prova elidida)

> Corolário: nenhum expoente `c` cota todas as rodadas da máquina por `L^c` na casa dos pombos.

```lean
theorem nenhum_polinomio_cota_as_rodadas (c : ℕ) :
    ¬ ∀ b, (AMaquinaDasMortesNaFita.rodada^[b] (AMaquinaDasMortesNaFita.inicial
        (codificaSoFormula (aEntradaDosPombos b)).length (aEntradaDosPombos b))).length ≤
        (codificaSoFormula (aEntradaDosPombos b)).length ^ c := …
```

### `TGLExt.PombosNaFita418.Busca` · v419 · 63 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/Busca.lean)

> # A leitura de `(p, b)` na fita, por contagem
>
> Peça da cadeia dos pombos (`TGLExt.Fronteira418`). Aqui, PHP nomeia a família tipada `phpCNF`, com a diagonal; a casa dos pombos de Haken é `PHP_formula` (`Fronteira418.QWEN.PombosFechamento`). A
> montagem `montaCandidatoPHP` recebe a entrada unária `marcadosPHP p b`; aqui a fita
> da fórmula crua dá essa entrada numa única passada, sem a busca em `L²` pares de
> `encontraPHP`:
>
> * `p` conta as cláusulas que não começam por `litF`;
> * `b` conta os literais da primeira cláusula;
> * `buscaAjusta` devolve `(p, b)` quando `b < p`; senão um par cujo candidato nunca é a
>   própria fita (`(p, b+1)` se `p ≥ 1`, `(1, 1)` se `p = 0`).
>
> Teoremas: `busca_na_fita_PHP` (para toda fórmula PHP com `p ≥ 1` a passada lê
> exatamente `(p, b)`), `buscaPar_PHP` (com `b < p` o par lido é o da fórmula),
> `busca_execucao` (a máquina para em `haltCfg` com a saída certa em ≤ 20L + 40 passos,
> para toda lista de símbolos) e `buscaPar_TM2 : TM2ComputableInPolyTime
> codificaSoFormula entradaPHP buscaPar`.
>
> Não decide SAT de fórmula nenhuma: só lê os dois números da escrita.

**inductive** `Fronteira418.FaseBusca`

> Fases da passada: início da primeira cláusula, dentro dela, início de uma
> cláusula seguinte, dentro dela, e o resto depois de `fimF`.

```lean
inductive FaseBusca
  | ini0 | prim | ini | dentro | drena
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.buscaNf`

> Próxima fase.

```lean
def buscaNf : FaseBusca → Simbolo → FaseBusca
  | .ini0, .fimC => .ini
  | .ini0, .fimF => .drena
  | .ini0, _ => .prim
  | .prim, .fimC => .ini
  | .prim, .fimF => .drena
  | .prim, _ => .prim
  | .ini, .fimF => .drena
  | .ini, .fimC => .ini
  | .ini, _ => .dentro
  | .dentro, .fimC => .ini
  | .dentro, .fimF => .drena
  | .dentro, _ => .dentro
  | .drena, _ => .drena
```

**def** `Fronteira418.buscaDp`

> Incremento de `p`: uma cláusula que não começa por `litF`.

```lean
def buscaDp : FaseBusca → Simbolo → ℕ
  | .ini0, .litF => 0
  | .ini0, .fimF => 0
  | .ini0, _ => 1
  | .ini, .fimF => 0
  | .ini, .litF => 0
  | .ini, _ => 1
  | _, _ => 0
```

**def** `Fronteira418.buscaDb`

> Incremento de `b`: um literal da primeira cláusula.

```lean
def buscaDb : FaseBusca → Simbolo → ℕ
  | .ini0, .litT => 1
  | .ini0, .litF => 1
  | .prim, .litT => 1
  | .prim, .litF => 1
  | _, _ => 0
```

**def** `Fronteira418.buscaConta`

> A contagem.

```lean
def buscaConta : FaseBusca → List Simbolo → ℕ → ℕ → ℕ × ℕ
  | _, [], p, b => (p, b)
  | f, s :: r, p, b => buscaConta (buscaNf f s) r (p + buscaDp f s) (b + buscaDb f s)
```

**def** `Fronteira418.buscaFase`

> A fase ao fim de um trecho.

```lean
def buscaFase : FaseBusca → List Simbolo → FaseBusca
  | f, [] => f
  | f, s :: r => buscaFase (buscaNf f s) r
```

**def** `Fronteira418.buscaPassos`

> Passos da máquina na passada (um por símbolo, mais os incrementos, mais o
> teste da fita vazia).

```lean
def buscaPassos : FaseBusca → List Simbolo → ℕ
  | _, [] => 1
  | f, s :: r => buscaPassos (buscaNf f s) r + (1 + buscaDp f s + buscaDb f s)
```

**def** `Fronteira418.buscaAjusta`

> O par devolvido.

```lean
def buscaAjusta (q : ℕ × ℕ) : ℕ × ℕ :=
  if q.2 < q.1 then q else if 1 ≤ q.1 then (q.1, q.2 + 1) else (1, 1)
```

**def** `Fronteira418.buscaPar`

> A leitura de `(p, b)` na fita da fórmula crua.

```lean
def buscaPar (f : List (List (ℕ × Bool))) : ℕ × ℕ :=
  buscaAjusta (buscaConta .ini0 (codificaSoFormula f) 0 0)
```

**def** `Fronteira418.buscaLista`

> A mesma leitura, sobre listas de símbolos.

```lean
def buscaLista (x : List Simbolo) : List Bool :=
  marcadosPHP (buscaAjusta (buscaConta .ini0 x 0 0)).1 (buscaAjusta (buscaConta .ini0 x 0 0)).2
```

**theorem** `Fronteira418.buscaAjusta_menor` (proof elided · prova elidida)

```lean
theorem buscaAjusta_menor (p b : ℕ) (h : b < p) : buscaAjusta (p, b) = (p, b) := …
```

**theorem** `Fronteira418.buscaAjusta_maior` (proof elided · prova elidida)

```lean
theorem buscaAjusta_maior (p b : ℕ) (h : ¬ b < p) (hp : 1 ≤ p) :
    buscaAjusta (p, b) = (p, b + 1) := …
```

**theorem** `Fronteira418.buscaAjusta_zero` (proof elided · prova elidida)

```lean
theorem buscaAjusta_zero (b : ℕ) : buscaAjusta (0, b) = (1, 1) := …
```

**theorem** `Fronteira418.busca_dp_le` (proof elided · prova elidida)

```lean
theorem busca_dp_le (f : FaseBusca) (s : Simbolo) : buscaDp f s ≤ 1 := …
```

**theorem** `Fronteira418.busca_db_le` (proof elided · prova elidida)

```lean
theorem busca_db_le (f : FaseBusca) (s : Simbolo) : buscaDb f s ≤ 1 := …
```

**theorem** `Fronteira418.busca_conta_le` (proof elided · prova elidida)

```lean
theorem busca_conta_le (x : List Simbolo) : ∀ (f : FaseBusca) (p b : ℕ),
    (buscaConta f x p b).1 ≤ p + x.length ∧ (buscaConta f x p b).2 ≤ b + x.length := …
```

**theorem** `Fronteira418.busca_passos_le` (proof elided · prova elidida)

```lean
theorem busca_passos_le (x : List Simbolo) : ∀ (f : FaseBusca),
    buscaPassos f x ≤ 3 * x.length + 1 := …
```

**def** `Fronteira418.buscaComecaNeg`

> A cláusula começa por um literal negativo.

```lean
def buscaComecaNeg : List (ℕ × Bool) → Bool
  | [] => false
  | (_, pol) :: _ => !pol
```

**theorem** `Fronteira418.busca_ticks` (proof elided · prova elidida)

```lean
theorem busca_ticks (v : ℕ) (f : FaseBusca) (hf : f = .prim ∨ f = .dentro)
    (R : List Simbolo) (p b : ℕ) :
    buscaConta f (List.replicate v Simbolo.tick ++ R) p b = buscaConta f R p b ∧
      buscaFase f (List.replicate v Simbolo.tick ++ R) = buscaFase f R := …
```

**theorem** `Fronteira418.busca_literal_prim` (proof elided · prova elidida)

```lean
theorem busca_literal_prim (l : ℕ × Bool) (R : List Simbolo) (p b : ℕ) :
    buscaConta .prim (codificaLiteral l ++ R) p b = buscaConta .prim R p (b + 1) ∧
      buscaFase .prim (codificaLiteral l ++ R) = buscaFase .prim R := …
```

**theorem** `Fronteira418.busca_literal_dentro` (proof elided · prova elidida)

```lean
theorem busca_literal_dentro (l : ℕ × Bool) (R : List Simbolo) (p b : ℕ) :
    buscaConta .dentro (codificaLiteral l ++ R) p b = buscaConta .dentro R p b ∧
      buscaFase .dentro (codificaLiteral l ++ R) = buscaFase .dentro R := …
```

**theorem** `Fronteira418.busca_literais_prim` (proof elided · prova elidida)

```lean
theorem busca_literais_prim (C : List (ℕ × Bool)) (R : List Simbolo) : ∀ (p b : ℕ),
    buscaConta .prim (C.flatMap codificaLiteral ++ R) p b =
      buscaConta .prim R p (b + C.length) ∧
      buscaFase .prim (C.flatMap codificaLiteral ++ R) = buscaFase .prim R := …
```

**theorem** `Fronteira418.busca_literais_dentro` (proof elided · prova elidida)

```lean
theorem busca_literais_dentro (C : List (ℕ × Bool)) (R : List Simbolo) : ∀ (p b : ℕ),
    buscaConta .dentro (C.flatMap codificaLiteral ++ R) p b = buscaConta .dentro R p b ∧
      buscaFase .dentro (C.flatMap codificaLiteral ++ R) = buscaFase .dentro R := …
```

**theorem** `Fronteira418.busca_clausula_forma` (proof elided · prova elidida)

```lean
theorem busca_clausula_forma (v : ℕ) (pol : Bool) (C : List (ℕ × Bool)) (R : List Simbolo) :
    codificaClausula ((v, pol) :: C) ++ R =
      (if pol then Simbolo.litT else Simbolo.litF) ::
        (List.replicate v Simbolo.tick ++ (C.flatMap codificaLiteral ++ (Simbolo.fimC :: R))) := …
```

**theorem** `Fronteira418.busca_clausula_ini` (proof elided · prova elidida)

> Uma cláusula lida no início de uma cláusula seguinte.

```lean
theorem busca_clausula_ini (C : List (ℕ × Bool)) (R : List Simbolo) (p b : ℕ) :
    buscaConta .ini (codificaClausula C ++ R) p b =
      buscaConta .ini R (p + (if buscaComecaNeg C then 0 else 1)) b ∧
      buscaFase .ini (codificaClausula C ++ R) = buscaFase .ini R := …
```

**theorem** `Fronteira418.busca_clausulas_ini` (proof elided · prova elidida)

> Uma lista de cláusulas lida a partir do início de uma cláusula seguinte.

```lean
theorem busca_clausulas_ini (Cs : List (List (ℕ × Bool))) (R : List Simbolo) : ∀ (p b : ℕ),
    buscaConta .ini (Cs.flatMap codificaClausula ++ R) p b =
      buscaConta .ini R (p + Cs.countP (fun C => !buscaComecaNeg C)) b ∧
      buscaFase .ini (Cs.flatMap codificaClausula ++ R) = buscaFase .ini R := …
```

**theorem** `Fronteira418.busca_primeira` (proof elided · prova elidida)

> A primeira cláusula, quando não começa por `litF`.

```lean
theorem busca_primeira (C : List (ℕ × Bool)) (hC : buscaComecaNeg C = false)
    (R : List Simbolo) (p b : ℕ) :
    buscaConta .ini0 (codificaClausula C ++ R) p b = buscaConta .ini R (p + 1) (b + C.length) ∧
      buscaFase .ini0 (codificaClausula C ++ R) = buscaFase .ini R := …
```

**theorem** `Fronteira418.buscaComecaNeg_bloco` (proof elided · prova elidida)

```lean
theorem buscaComecaNeg_bloco (b base : ℕ) : buscaComecaNeg (blocoPHPSerial b base) = false := …
```

**theorem** `Fronteira418.buscaComecaNeg_negativo` (proof elided · prova elidida)

```lean
theorem buscaComecaNeg_negativo (p b : ℕ) :
    ∀ C ∈ negativosPHPSerial p b, buscaComecaNeg C = true := …
```

**theorem** `Fronteira418.busca_fim` (proof elided · prova elidida)

```lean
theorem busca_fim (P B : ℕ) :
    buscaConta .ini ([Simbolo.fimF] ++ ([Simbolo.sep] ++ codificaBits [])) P B = (P, B) := …
```

**theorem** `Fronteira418.busca_na_fita_PHP` (proof elided · prova elidida)

> ★ Para toda fórmula PHP com pelo menos um pombo, a passada lê `(p, b)`.

```lean
theorem busca_na_fita_PHP (p b : ℕ) (hp : 1 ≤ p) :
    buscaConta .ini0 (codificaSoFormula (aFormulaNaFita (phpCNF p b))) 0 0 = (p, b) := …
```

**theorem** `Fronteira418.buscaPar_PHP` (proof elided · prova elidida)

> Com `b < p`, o par lido é o da fórmula.

```lean
theorem buscaPar_PHP (p b : ℕ) (h : b < p) :
    buscaPar (aFormulaNaFita (phpCNF p b)) = (p, b) := …
```

**inductive** `Fronteira418.BuscaLabel`

> Rótulos do construtor.

```lean
inductive BuscaLabel
  | le (f : FaseBusca)
  | incP (f : FaseBusca)
  | incB (f : FaseBusca)
  | incPB (f : FaseBusca)
  | cmp | bMov | cmpP | pMov | bZero | menorMov
  | menorT | menorTp | menorF1 | menorF1p | menorF2 | menorF2p
  | maior | maiorRe | maiorT0 | maiorT1 | maiorT1p | maiorT2 | maiorT2p | maiorF | maiorFp
  | um1 | um2 | um3 | um4
  | fim
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.buscaProx`

> O rótulo depois de ler um símbolo (a tabela de `buscaNf`, `buscaDp`, `buscaDb`).

```lean
def buscaProx : FaseBusca → Simbolo → BuscaLabel
  | .ini0, .litF => .incB .prim
  | .ini0, .litT => .incPB .prim
  | .ini0, .fimC => .incP .ini
  | .ini0, .fimF => .le .drena
  | .ini0, _ => .incP .prim
  | .prim, .litT => .incB .prim
  | .prim, .litF => .incB .prim
  | .prim, .fimC => .le .ini
  | .prim, .fimF => .le .drena
  | .prim, _ => .le .prim
  | .ini, .fimF => .le .drena
  | .ini, .litF => .le .dentro
  | .ini, .fimC => .incP .ini
  | .ini, _ => .incP .dentro
  | .dentro, .fimC => .le .ini
  | .dentro, .fimF => .le .drena
  | .dentro, _ => .le .dentro
  | .drena, _ => .le .drena
```

**def** `Fronteira418.buscaProgram`

> O programa: passada com `p` no contador 1 e `b` no contador 2; comparação
> movendo as unidades para as pilhas de trabalho; emissão dos `true` e depois
> dos `false` (a pilha de saída fica `false^p' ++ true^b'`).

```lean
def buscaProgram : CLRS.Chapter34.Turing.PolyBuilder.Program Simbolo Bool where …
```

**def** `Fronteira418.buscaCfg`

> Configuração do construtor (o contador 3 não é usado).

```lean
def buscaCfg (l : BuscaLabel) (b1 b2 : Option Simbolo) (t : Bool) (inp : List Simbolo)
    (out : List Bool) (w1 w2 : List Simbolo) (c1 c2 : List Unit) :
    CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg buscaProgram where
  label := some l
  buffer₁ := b1
  buffer₂ := b2
  test := t
  input := inp
  output := out
  work₁ := w1
  work₂ := w2
  counter₁ := c1
  counter₂ := c2
  counter₃ := []
```

**abbrev** `Fronteira418.buscaAvanca`

> Um passo do construtor.

```lean
abbrev buscaAvanca : Option (CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg buscaProgram) →
    Option (CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg buscaProgram) :=
  flip Option.bind (CLRS.Chapter34.Turing.PolyBuilder.step buscaProgram)
```

**abbrev** `Fronteira418.buscaTicks`

> Pilha de `k` marcas.

```lean
abbrev buscaTicks (k : ℕ) : List Simbolo := List.replicate k Simbolo.tick
```

**theorem** `Fronteira418.busca_itera` (proof elided · prova elidida)

```lean
theorem busca_itera {m n : ℕ}
    {a b c : Option (CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg buscaProgram)}
    (h1 : buscaAvanca^[m] a = b) (h2 : buscaAvanca^[n] b = c) : buscaAvanca^[n + m] a = c := …
```

**theorem** `Fronteira418.busca_rep_succ` (proof elided · prova elidida)

```lean
theorem busca_rep_succ {α : Type} (k : ℕ) (a : α) (l : List α) :
    List.replicate (k + 1) a ++ l = List.replicate k a ++ a :: l := …
```

**theorem** `Fronteira418.busca_um_simbolo` (proof elided · prova elidida)

```lean
theorem busca_um_simbolo (f : FaseBusca) (s : Simbolo) (r : List Simbolo)
    (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool) (w1 w2 : List Simbolo) (p b : ℕ) :
    buscaAvanca^[1 + buscaDp f s + buscaDb f s] (some (buscaCfg (.le f) b1 b2 t (s :: r) out w1 w2
      (List.replicate p ()) (List.replicate b ()))) =
    some (buscaCfg (.le (buscaNf f s)) (some s) b2 t r out w1 w2
      (List.replicate (p + buscaDp f s) ()) (List.replicate (b + buscaDb f s) ())) := …
```

**theorem** `Fronteira418.busca_varre` (proof elided · prova elidida)

> A passada inteira.

```lean
theorem busca_varre (x : List Simbolo) : ∀ (f : FaseBusca) (b1 b2 : Option Simbolo) (t : Bool)
    (out : List Bool) (w1 w2 : List Simbolo) (p b : ℕ),
    buscaAvanca^[buscaPassos f x] (some (buscaCfg (.le f) b1 b2 t x out w1 w2
      (List.replicate p ()) (List.replicate b ()))) =
    some (buscaCfg .cmp none b2 t [] out w1 w2
      (List.replicate (buscaConta f x p b).1 ()) (List.replicate (buscaConta f x p b).2 ())) := …
```

**theorem** `Fronteira418.busca_ciclo` (proof elided · prova elidida)

> A comparação: `k` rodadas tiram uma unidade de cada contador.

```lean
theorem busca_ciclo (k : ℕ) : ∀ (p b : ℕ) (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w1 w2 : List Simbolo), ∃ t' : Bool,
    buscaAvanca^[4 * k] (some (buscaCfg .cmp b1 b2 t [] out w1 w2
      (List.replicate (p + k) ()) (List.replicate (b + k) ()))) =
    some (buscaCfg .cmp b1 b2 t' [] out (buscaTicks k ++ w1) (buscaTicks k ++ w2)
      (List.replicate p ()) (List.replicate b ())) := …
```

**theorem** `Fronteira418.busca_sai_menor` (proof elided · prova elidida)

```lean
theorem busca_sai_menor (q : ℕ) (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w1 w2 : List Simbolo) :
    buscaAvanca^[3] (some (buscaCfg .cmp b1 b2 t [] out w1 w2 (List.replicate (q + 1) ()) [])) =
    some (buscaCfg .menorT b1 b2 true [] out w1 (.tick :: w2) (List.replicate q ()) []) := …
```

**theorem** `Fronteira418.busca_sai_igual` (proof elided · prova elidida)

```lean
theorem busca_sai_igual (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w1 w2 : List Simbolo) :
    buscaAvanca^[2] (some (buscaCfg .cmp b1 b2 t [] out w1 w2 [] [])) =
    some (buscaCfg .maior b1 b2 false [] out w1 w2 [] []) := …
```

**theorem** `Fronteira418.busca_sai_maior` (proof elided · prova elidida)

```lean
theorem busca_sai_maior (q : ℕ) (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w1 w2 : List Simbolo) :
    buscaAvanca^[3] (some (buscaCfg .cmp b1 b2 t [] out w1 w2 [] (List.replicate (q + 1) ()))) =
    some (buscaCfg .maior b1 b2 false [] out (.tick :: w1) w2 [] (List.replicate q ())) := …
```

**theorem** `Fronteira418.busca_menorT` (proof elided · prova elidida)

```lean
theorem busca_menorT (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w2 : List Simbolo) (c1 : List Unit),
    buscaAvanca^[2 * k + 1] (some (buscaCfg .menorT b1 b2 t [] out (buscaTicks k) w2 c1 [])) =
    some (buscaCfg .menorF1 none b2 t [] (List.replicate k true ++ out) [] w2 c1 []) := …
```

**theorem** `Fronteira418.busca_menorF1` (proof elided · prova elidida)

```lean
theorem busca_menorF1 (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (c1 : List Unit),
    buscaAvanca^[2 * k + 1] (some (buscaCfg .menorF1 b1 b2 t [] out [] (buscaTicks k) c1 [])) =
    some (buscaCfg .menorF2 b1 none t [] (List.replicate k false ++ out) [] [] c1 []) := …
```

**theorem** `Fronteira418.busca_menorF2` (proof elided · prova elidida)

```lean
theorem busca_menorF2 (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool),
    buscaAvanca^[2 * k + 1] (some (buscaCfg .menorF2 b1 b2 t [] out [] []
      (List.replicate k ()) [])) =
    some (buscaCfg .fim b1 b2 false [] (List.replicate k false ++ out) [] [] [] []) := …
```

**theorem** `Fronteira418.busca_maiorT1` (proof elided · prova elidida)

```lean
theorem busca_maiorT1 (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w2 : List Simbolo) (c2 : List Unit),
    buscaAvanca^[2 * k + 1] (some (buscaCfg .maiorT1 b1 b2 t [] out (buscaTicks k) w2 [] c2)) =
    some (buscaCfg .maiorT2 none b2 t [] (List.replicate k true ++ out) [] w2 [] c2) := …
```

**theorem** `Fronteira418.busca_maiorT2` (proof elided · prova elidida)

```lean
theorem busca_maiorT2 (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w2 : List Simbolo),
    buscaAvanca^[2 * k + 1] (some (buscaCfg .maiorT2 b1 b2 t [] out [] w2 []
      (List.replicate k ()))) =
    some (buscaCfg .maiorF b1 b2 false [] (List.replicate k true ++ out) [] w2 [] []) := …
```

**theorem** `Fronteira418.busca_maiorF` (proof elided · prova elidida)

```lean
theorem busca_maiorF (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool),
    buscaAvanca^[2 * k + 1] (some (buscaCfg .maiorF b1 b2 t [] out [] (buscaTicks k) [] [])) =
    some (buscaCfg .fim b1 none t [] (List.replicate k false ++ out) [] [] [] []) := …
```

**theorem** `Fronteira418.busca_um3` (proof elided · prova elidida)

```lean
theorem busca_um3 (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (c2 : List Unit),
    buscaAvanca^[k + 1] (some (buscaCfg .um3 b1 b2 t [] out (buscaTicks k) [] [] c2)) =
    some (buscaCfg .um4 none b2 t [] out [] [] [] c2) := …
```

**theorem** `Fronteira418.busca_um4` (proof elided · prova elidida)

```lean
theorem busca_um4 (k : ℕ) : ∀ (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool),
    buscaAvanca^[k + 1] (some (buscaCfg .um4 b1 b2 t [] out [] [] [] (List.replicate k ()))) =
    some (buscaCfg .fim b1 b2 false [] out [] [] [] []) := …
```

**theorem** `Fronteira418.busca_entra_maior` (proof elided · prova elidida)

```lean
theorem busca_entra_maior (q : ℕ) (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w1 : List Simbolo) (c2 : List Unit) :
    buscaAvanca^[3] (some (buscaCfg .maior b1 b2 t [] out w1 (buscaTicks (q + 1)) [] c2)) =
    some (buscaCfg .maiorT1 b1 (some .tick) t [] (true :: out) w1 (buscaTicks (q + 1)) [] c2) := …
```

**theorem** `Fronteira418.busca_entra_um` (proof elided · prova elidida)

```lean
theorem busca_entra_um (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool)
    (w1 : List Simbolo) (c2 : List Unit) :
    buscaAvanca^[3] (some (buscaCfg .maior b1 b2 t [] out w1 [] [] c2)) =
    some (buscaCfg .um3 b1 none t [] (false :: true :: out) w1 [] [] c2) := …
```

**theorem** `Fronteira418.busca_para` (proof elided · prova elidida)

```lean
theorem busca_para (b1 b2 : Option Simbolo) (t : Bool) (out : List Bool) :
    buscaAvanca^[1] (some (buscaCfg .fim b1 b2 t [] out [] [] [] [])) =
    some (CLRS.Chapter34.Turing.PolyBuilder.haltCfg buscaProgram out) := …
```

**def** `Fronteira418.buscaSteps`

> Cota de passos.

```lean
def buscaSteps (x : List Simbolo) : ℕ := 20 * x.length + 40
```

**theorem** `Fronteira418.busca_execucao` (proof elided · prova elidida)

> ★ Execução exata, para toda lista de símbolos: termina em `haltCfg` com
> `buscaLista x`, dentro da cota.

```lean
theorem busca_execucao (x : List Simbolo) :
    ∃ n, n ≤ buscaSteps x ∧
      buscaAvanca^[n] (some (CLRS.Chapter34.Turing.PolyBuilder.initialCfg buscaProgram x)) =
        some (CLRS.Chapter34.Turing.PolyBuilder.haltCfg buscaProgram (buscaLista x)) := …
```

**theorem** `Fronteira418.busca_builderOutputs` (proof elided · prova elidida)

```lean
theorem busca_builderOutputs :
    CLRS.Chapter34.Turing.PolyBuilder.BuilderOutputs buscaProgram buscaLista buscaSteps := …
```

**def** `Fronteira418.busca_polyBound`

```lean
noncomputable def busca_polyBound : CLRS.Chapter34.Turing.PolyBuilder.PolyBound buscaSteps where
  polynomial := 20 * Polynomial.X + 40
  bound x := by
    simp [buscaSteps, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
```

**def** `Fronteira418.buscaLista_TM2`

> A leitura sobre listas de símbolos, no contrato polinomial do Mathlib.

```lean
noncomputable def buscaLista_TM2 : Turing.TM2ComputableInPolyTime id id buscaLista :=
  CLRS.Chapter34.Turing.PolyBuilder.ComputableInPolyTime buscaProgram buscaLista buscaSteps
    (CLRS.Chapter34.Turing.PolyBuilder.Outputs.of_builder_run busca_builderOutputs)
    busca_polyBound
```

**def** `Fronteira418.buscaPar_TM2`

> ★ A leitura de `(p, b)` na fita da fórmula crua, no contrato polinomial.

```lean
noncomputable def buscaPar_TM2 :
    Turing.TM2ComputableInPolyTime codificaSoFormula entradaPHP buscaPar where
  tm := buscaLista_TM2.tm
  inputAlphabet := buscaLista_TM2.inputAlphabet
  outputAlphabet := buscaLista_TM2.outputAlphabet
  time := buscaLista_TM2.time
  outputsFun f := by
    simpa [entradaPHP, buscaPar, buscaLista] using
      buscaLista_TM2.outputsFun (codificaSoFormula f)
```

### `TGLExt.PombosNaFita418.Fechamento` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/Fechamento.lean)

> # O reconhecedor PHP na fita, sem hipótese
>
> A máquina dos negativos (`negativosPHP_TM2`, em `TGLExt.Fronteira418.NegativosPHP`)
> é exatamente a hipótese `M₂` de `reconhecePHP_TM2` (módulo `Reconhecedor`). Com ela:
>
> * ★ `reconhecePHP_naFita : TM2ComputableInPolyTime codificaSoFormula codificaSaida
>   reconhecePHP`: uma TM2 polinomial lê **qualquer** fórmula crua na fita e diz se ela é
>   literalmente `phpCNF p b` com `b < p`;
> * `PHPInput_sse`: pertencer ao subtipo `PHPInput` de `PombosFechamento` é exatamente
>   `reconhecePHP f = true`; a promessa do contrato `phpDecide_TM2` passa a ser verificável
>   na fita;
> * `a_familia_PHP_na_fita`: a família com `b < p`, como linguagem, decidida na fita para toda fórmula, sem falso positivo (`decideSAT = false`) e completa na escrita exata.
>
> Aqui, PHP nomeia a família tipada `phpCNF`, com a diagonal; a casa dos pombos de Haken é `PHP_formula` (`Fronteira418.QWEN.PombosFechamento`).
>
> Parede franca, em teorema: `no_subtipo_o_bit_e_constante` (no subtipo PHP o bit público
> é sempre `false`). O conteúdo está no reconhecimento, não no bit. Não decide fórmula
> fora da família; `AFronteira` segue [OPEN].

**def** `Fronteira418.reconhecePHP_naFita`

> ★ O reconhecedor PHP na fita, no contrato polinomial do Mathlib, sem hipótese.

```lean
noncomputable def reconhecePHP_naFita :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida reconhecePHP :=
  reconhecePHP_TM2 negativosPHP_TM2
```

**theorem** `Fronteira418.PHPInput_sse` (proof elided · prova elidida)

> Pertencer ao subtipo `PHPInput` é ser reconhecido.

```lean
theorem PHPInput_sse (f : List (List (ℕ × Bool))) :
    (∃ p b : ℕ, b < p ∧ f = aFormulaNaFita (phpCNF p b)) ↔ reconhecePHP f = true := …
```

**theorem** `Fronteira418.a_familia_PHP_na_fita` (proof elided · prova elidida)

> A família PHP como linguagem: decidida na fita para toda fórmula, sem falso positivo
> e completa.

```lean
theorem a_familia_PHP_na_fita :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida reconhecePHP) ∧
      (∀ f, reconhecePHP f = true → decideSAT f = false) ∧
      (∀ p b, b < p → reconhecePHP (aFormulaNaFita (phpCNF p b)) = true) := …
```

**theorem** `Fronteira418.no_subtipo_o_bit_e_constante` (proof elided · prova elidida)

> Parede: no subtipo PHP o bit público é constante.

```lean
theorem no_subtipo_o_bit_e_constante (v : PHPInput) : decideSAT v.1 = false := …
```

