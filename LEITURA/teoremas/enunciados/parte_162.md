<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 162 of 179 · parte 162 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_161.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_163.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Compressao418.ExplicitSignedCNF` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/ExplicitSignedCNF.lean)

> # Separate violation indicators for all 2t ordinary CNF clauses
>
> The t NAE constraints split into t triples of positive literals and t
> triples of negative literals. Each term is indexed by an arbitrary pair
> of subsets, one for each polarity. A single assignment slice kills every
> term using a negative clause. The positive terms still span all profiles.

**def** `TGLExt.ExplicitIntersections.posBad`

```lean
def posBad (x y : Fin t → Bool) (z : Bool) : Finset (Fin t) :=
  Finset.univ.filter fun i => (x i || y i || z) = false
```

**def** `TGLExt.ExplicitIntersections.negBad`

```lean
def negBad (x y : Fin t → Bool) (z : Bool) : Finset (Fin t) :=
  Finset.univ.filter fun i => (!x i || !y i || !z) = false
```

**theorem** `TGLExt.ExplicitIntersections.pos_slice` (proof elided · prova elidida)

```lean
theorem pos_slice (S : Finset (Fin t)) :
    posBad (slice S) (fun _ => false) false = S := …
```

**theorem** `TGLExt.ExplicitIntersections.neg_slice` (proof elided · prova elidida)

```lean
theorem neg_slice (S : Finset (Fin t)) :
    negBad (slice S) (fun _ => false) false = ∅ := …
```

**def** `TGLExt.ExplicitIntersections.signedExpansion`

> Slots in a sum of intersections of individual clause violations.
> Both index sets may be empty, giving a constant slot.

```lean
def signedExpansion (pos neg : Fin n → Finset (Fin t)) (weight : Fin n → R)
    (P N : Finset (Fin t)) : R :=
  ∑ j, if pos j ⊆ P ∧ neg j ⊆ N then weight j else 0
```

**theorem** `TGLExt.ExplicitIntersections.signed_restriction` (proof elided · prova elidida)

```lean
theorem signed_restriction (pos neg : Fin n → Finset (Fin t)) (weight : Fin n → R)
    (S : Finset (Fin t)) :
    signedExpansion pos neg weight S ∅ =
      expanded pos (fun j => if neg j = ∅ then weight j else 0) S := …
```

**theorem** `TGLExt.ExplicitIntersections.signed_cnf_lower` (proof elided · prova elidida)

> At least 2^t slots for the assignment truth function of a CNF
> with exactly 2t ordinary clauses, each containing three literals.

```lean
theorem signed_cnf_lower [Nontrivial R] (pos neg : Fin n → Finset (Fin t))
    (weight : Fin n → R)
    (exact_on_cnf : ∀ (x y : Fin t → Bool) (z : Bool),
      signedExpansion pos neg weight (posBad x y z) (negBad x y z) =
        if (∀ i, nae (x i) (y i) z = true) then 1 else 0) :
    2 ^ t ≤ n := …
```

### `TGLExt.Compressao418.Factor` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Factor.lean)

> A factorized evaluator for the full raw tape, without a sum over words.
>     Each local test scans at most one clause.

**def** `Residual418.localMask`

```lean
def localMask (f : Formula) (c : ClauseId f) (i : Fin (size f)) (b : Bool) : ℚ :=
  if (f.get c).any (fun p => (p.1 == i.val) && (p.2 == b)) then 0 else 1
```

**theorem** `Residual418.mask_product` (proof elided · prova elidida)

```lean
theorem mask_product (f : Formula) (c : ClauseId f) (x : Word f) :
    ∏ i, localMask f c i (x i) = (loss f c x : ℚ) := …
```

**def** `Residual418.row`

```lean
def row (f : Formula) (c : Option (ClauseId f)) (i : Fin (size f)) (b : Bool) : ℚ :=
  c.elim 1 (fun k => localMask f k i b)
```

**theorem** `Residual418.row_product` (proof elided · prova elidida)

```lean
theorem row_product (f : Formula) (c : Option (ClauseId f)) (x : Word f) :
    ∏ i, row f c i (x i) = c.elim 1 (fun k => (loss f k x : ℚ)) := …
```

**def** `Residual418.slice`

```lean
def slice (f : Formula) (d : ℕ) (s : Slot f d) (i : Fin (size f)) (b : Bool) : ℚ :=
  ∏ k, row f (s k) i b
```

**theorem** `Residual418.slice_product` (proof elided · prova elidida)

```lean
theorem slice_product (f : Formula) (d : ℕ) (s : Slot f d) (x : Word f) :
    ∏ i, slice f d s i (x i) = feature f d s x := …
```

**def** `Residual418.term`

```lean
def term (f : Formula) (d : ℕ) (j : Job f d) (i : Fin (size f)) (b : Bool) : ℚ :=
  row f j.2.2 i b * (slice f d j.1 i b * slice f d j.2.1 i b)
```

**def** `Residual418.compressed`

```lean
def compressed (f : Formula) (d : ℕ) (j : Job f d) : ℚ :=
  ∏ i, ∑ b, term f d j i b
```

**theorem** `Residual418.factorization` (proof elided · prova elidida)

```lean
theorem factorization (f : Formula) (d : ℕ) (j : Job f d) :
    compressed f d j = entry f d j := …
```

**abbrev** `Residual418.Calls`

```lean
abbrev Calls (f : Formula) (d : ℕ) :=
  Job f d × Fin (size f) × Bool × Fin (2*d+1)
```

**theorem** `Residual418.mask_calls` (proof elided · prova elidida)

```lean
theorem mask_calls (f : Formula) (d : ℕ) :
    Fintype.card (Calls f d) ≤ (size f + 1)^(2*d+1) * (size f * (2 * (2*d+1))) := …
```

**theorem** `Residual418.compressed_verdict` (proof elided · prova elidida)

```lean
theorem compressed_verdict (f : Formula) (d : ℕ) (a b : Slot f d → ℚ)
    (ha : a (fun _ => none) = 1) (hb : b (fun _ => none) = 1) :
    (quadratic a (fun i j => compressed f d (i,j,none)) < 1 → decideSAT f = false) ∧
    (0 < quadratic b (fun i j => compressed f d (i,j,none) -
      ∑ k : ClauseId f, compressed f d (i,j,some k)) → decideSAT f = true) := …
```

### `TGLExt.Compressao418.Obstruction` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Obstruction.lean)

**def** `Residual418.testScore`

```lean
def testScore (r : (Fin t → Bool) → ℚ) : ℚ :=
  ∑ b, prob b * (1 - ∑ i, (if b i then (1:ℚ) else 0)) * (r b)^2
```

**def** `Residual418.readPolynomial`

```lean
def readPolynomial (a : Node t d → ℚ) (b : Fin t → Bool) : ℚ :=
  ∑ s, a s * binaryMonomial s b
```

**theorem** `Residual418.four_times` (proof elided · prova elidida)

```lean
theorem four_times (b : Fin t → Bool) :
    (∑ i, if b i then (4:ℚ) else 0) = 4 * ∑ i, if b i then (1:ℚ) else 0 := …
```

**theorem** `Residual418.nonpositive_score` (proof elided · prova elidida)

```lean
theorem nonpositive_score (ht : 4 * (d+1) ≤ t) (a : Node t d → ℚ) :
    testScore (readPolynomial a) ≤ 0 := …
```

**theorem** `Residual418.necessary_degree` (proof elided · prova elidida)

```lean
theorem necessary_degree (a : Node t d → ℚ)
    (accepted : 0 < testScore (readPolynomial a)) : t < 4 * (d+1) := …
```

**theorem** `Residual418.paired_nonpositive` (proof elided · prova elidida)

```lean
theorem paired_nonpositive (ht : 4 * (d+1) ≤ t) (a b : Node t d → ℚ) :
    (testScore (readPolynomial a) + testScore (readPolynomial b)) / 2 ≤ 0 := …
```

### `TGLExt.Compressao418.Refutation` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Refutation.lean)

**def** `Residual418.bitValue`

```lean
def bitValue (w : List Bool) (i : ℕ) : ℤ := if w[i]? = some true then 1 else 0
```

**def** `Residual418.bad`

```lean
def bad (x : ℕ → ℤ) : List (ℕ × Bool) → ℤ
  | [] => 1
  | (i,true) :: c => (1 - x i) * bad x c
  | (i,false) :: c => x i * bad x c
```

**theorem** `Residual418.vanish` (proof elided · prova elidida)

```lean
theorem vanish (w : List Bool) (c : List (ℕ × Bool))
    (h : c.any (fun p => w[p.1]? == some p.2) = true) : bad (bitValue w) c = 0 := …
```

**def** `Residual418.control`

```lean
def control : List (List (ℕ × Bool)) := …
```

**def** `Residual418.correction`

```lean
def correction (x : ℕ → ℤ) : ℤ :=
  (-1) * x 0 * x 1 * x 6 +
  (-1) * x 0 * x 2 +
  (-1) * x 0 * x 2 * x 4 * x 5 +
  (1) * x 0 * x 2 * x 5 +
  (1) * x 0 * x 2 * x 6 +
  (1) * x 0 * x 3 +
  (-1) * x 0 * x 3 * x 6 +
  (1) * x 0 * x 6 * x 7 +
  (1) * x 1 +
  (-1) * x 1 * x 4 +
  (1) * x 1 * x 4 * x 6 +
  (-1) * x 1 * x 6 * x 7 +
  (1) * x 2 +
  (-1) * x 2 * x 3 +
  (1) * x 2 * x 3 * x 6 +
  (-1) * x 2 * x 6
```

**theorem** `Residual418.odd_sum` (proof elided · prova elidida)

```lean
theorem odd_sum (x : ℕ → ℤ) :
    bad x [(0, true), (1, false), (4, true)] +
    bad x [(0, false), (2, false), (3, true)] +
    bad x [(0, false), (2, true), (5, true)] +
    bad x [(0, true), (2, false), (6, true)] +
    bad x [(0, true), (3, true), (6, true)] +
    bad x [(0, false), (4, true), (5, false)] +
    bad x [(0, true), (6, false), (7, true)] +
    bad x [(1, false), (4, true), (6, true)] +
    bad x [(1, true), (6, false), (7, false)] +
    bad x [(2, true), (3, false), (6, true)] +
    x 0 * bad x [(1, false), (2, false), (3, false)] +
    x 0 * bad x [(1, false), (4, true), (6, true)] +
    x 0 * bad x [(1, true), (6, false), (7, false)] +
    x 0 * bad x [(2, true), (3, false), (6, true)] +
    x 0 * bad x [(2, true), (4, false), (5, false)] +
    x 1 * bad x [(0, true), (4, false), (6, false)] +
    x 1 * bad x [(0, true), (6, false), (7, true)] +
    x 2 * bad x [(0, false), (1, true), (3, false)] +
    x 2 * bad x [(0, true), (3, true), (6, true)] +
    x 2 * bad x [(0, false), (4, true), (5, false)] =
    1 + 2 * correction x := …
```

**theorem** `Residual418.impossible_control` (proof elided · prova elidida)

```lean
theorem impossible_control : decideSAT control = false := …
```

### `TGLExt.Compressao418.Residual` · v419 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Residual.lean)

> Rational tests on the raw CNF tape. Finite sums specify the values.
>     The contraction below allows evaluating them through intersections.

**abbrev** `Residual418.Formula`

```lean
abbrev Formula := List (List (ℕ × Bool))
```

**abbrev** `Residual418.Word`

```lean
abbrev Word (f : Formula) := Fin (size f) → Bool
```

**def** `Residual418.ok`

```lean
def ok (f : Formula) (x : Word f) : Bool := verificaNaFita f (List.ofFn x)
```

**theorem** `Residual418.tape_bridge` (proof elided · prova elidida)

```lean
theorem tape_bridge (f : Formula) :
    decideSAT f = true ↔ ∃ x : Word f, ok f x = true := …
```

**def** `Residual418.count`

```lean
def count (good : X → Bool) : ℚ :=
  ↑(Finset.univ.filter (fun x => good x = true)).card
```

**def** `Residual418.upper`

```lean
def upper (r : X → ℚ) : ℚ := ∑ x, (r x)^2
```

**def** `Residual418.lower`

```lean
def lower (energy : X → ℕ) (r : X → ℚ) : ℚ :=
  ∑ x, (1 - (energy x : ℚ)) * (r x)^2
```

**theorem** `Residual418.sandwich` (proof elided · prova elidida)

```lean
theorem sandwich (good : X → Bool) (energy : X → ℕ) (r : X → ℚ)
    (zero : ∀ x, energy x = 0 ↔ good x = true)
    (unit : ∀ x, good x = true → r x = 1) :
    lower energy r ≤ count good ∧ count good ≤ upper r := …
```

**theorem** `Residual418.exists_iff` (proof elided · prova elidida)

```lean
theorem exists_iff (good : X → Bool) :
    (∃ x, good x = true) ↔ 1 ≤ count good := …
```

**theorem** `Residual418.raw_verdict` (proof elided · prova elidida)

```lean
theorem raw_verdict (f : Formula) (e : Word f → ℕ) (r : Word f → ℚ)
    (zero : ∀ x, e x = 0 ↔ ok f x = true)
    (unit : ∀ x, ok f x = true → r x = 1) :
    (upper r < 1 → decideSAT f = false) ∧
    (0 < lower e r → decideSAT f = true) := …
```

**def** `Residual418.mix`

```lean
def mix (a : J → ℚ) (v : J → X → ℚ) (x : X) : ℚ :=
  ∑ i, a i * v i x
```

**def** `Residual418.block`

```lean
def block (w : X → ℚ) (v : J → X → ℚ) (i j : J) : ℚ :=
  ∑ x, w x * (v i x * v j x)
```

**def** `Residual418.quadratic`

```lean
def quadratic (a : J → ℚ) (g : J → J → ℚ) : ℚ :=
  ∑ i, ∑ j, a i * a j * g i j
```

**theorem** `Residual418.contract` (proof elided · prova elidida)

```lean
theorem contract (w : X → ℚ) (a : J → ℚ) (v : J → X → ℚ) :
    (∑ x, w x * (mix a v x)^2) = quadratic a (block w v) := …
```

**theorem** `Residual418.matrix_verdict` (proof elided · prova elidida)

```lean
theorem matrix_verdict (f : Formula) (e : Word f → ℕ) (a : J → ℚ) (v : J → Word f → ℚ)
    (zero : ∀ x, e x = 0 ↔ ok f x = true)
    (unit : ∀ x, ok f x = true → mix a v x = 1) :
    (quadratic a (block (fun _ => 1) v) < 1 → decideSAT f = false) ∧
    (0 < quadratic a (block (fun x => 1 - (e x : ℚ)) v) → decideSAT f = true) := …
```

**theorem** `Residual418.block_expand` (proof elided · prova elidida)

```lean
theorem block_expand {I : Type} [Fintype I] (bad : I → X → ℚ)
    (v : J → X → ℚ) (i j : J) :
    block (fun x => 1 - ∑ k, bad k x) v i j =
    block (fun _ => 1) v i j - ∑ k, block (bad k) v i j := …
```

**theorem** `Residual418.projection_min` (proof elided · prova elidida)

```lean
theorem projection_min (a b : J → ℚ) (v : J → X → ℚ)
    (h : ∀ i, ∑ x, (1 - mix a v x) * v i x = 0) :
    upper (fun x => 1 - mix a v x) ≤ upper (fun x => 1 - mix b v x) := …
```

**abbrev** `Residual418.ClauseId`

```lean
abbrev ClauseId (f : Formula) := Fin f.length
```

**def** `Residual418.pass`

```lean
def pass (f : Formula) (i : ClauseId f) (x : Word f) : Bool :=
  (f.get i).any fun p => ((List.ofFn x)[p.1]? == some p.2)
```

**def** `Residual418.loss`

```lean
def loss (f : Formula) (i : ClauseId f) (x : Word f) : ℕ :=
  if pass f i x then 0 else 1
```

**def** `Residual418.energy`

```lean
def energy (f : Formula) (x : Word f) : ℕ := ∑ i, loss f i x
```

**theorem** `Residual418.all_pass` (proof elided · prova elidida)

```lean
theorem all_pass (f : Formula) (x : Word f) :
    ok f x = true ↔ ∀ i, pass f i x = true := …
```

**theorem** `Residual418.energy_spec` (proof elided · prova elidida)

```lean
theorem energy_spec (f : Formula) (x : Word f) :
    energy f x = 0 ↔ ok f x = true := …
```

**abbrev** `Residual418.Slot`

```lean
abbrev Slot (f : Formula) (d : ℕ) := Fin d → Option (ClauseId f)
```

**def** `Residual418.feature`

```lean
def feature (f : Formula) (d : ℕ) (s : Slot f d) (x : Word f) : ℚ :=
  ∏ k, (s k).elim 1 (fun i => (loss f i x : ℚ))
```

**theorem** `Residual418.feature_at_good` (proof elided · prova elidida)

```lean
theorem feature_at_good (f : Formula) (d : ℕ) (s : Slot f d)
    (x : Word f) (hx : ok f x = true) :
    feature f d s x = if (∀ k, s k = none) then 1 else 0 := …
```

**abbrev** `Residual418.Job`

```lean
abbrev Job (f : Formula) (d : ℕ) := Slot f d × Slot f d × Option (ClauseId f)
```

**theorem** `Residual418.slot_count` (proof elided · prova elidida)

```lean
theorem slot_count (f : Formula) (d : ℕ) :
    Fintype.card (Slot f d) = (f.length+1)^d := …
```

**theorem** `Residual418.job_count` (proof elided · prova elidida)

```lean
theorem job_count (f : Formula) (d : ℕ) :
    Fintype.card (Job f d) = (f.length+1)^(2*d+1) := …
```

**theorem** `Residual418.polynomial_jobs` (proof elided · prova elidida)

```lean
theorem polynomial_jobs (f : Formula) (d : ℕ) :
    Fintype.card (Job f d) ≤ (size f + 1)^(2*d+1) := …
```

**def** `Residual418.entry`

```lean
def entry (f : Formula) (d : ℕ) (job : Job f d) : ℚ :=
  block (fun x => job.2.2.elim 1 (fun k => (loss f k x : ℚ)))
    (feature f d) job.1 job.2.1
```

**theorem** `Residual418.certified` (proof elided · prova elidida)

```lean
theorem certified (f : Formula) (d : ℕ) (a b : Slot f d → ℚ)
    (ha : a (fun _ => none) = 1) (hb : b (fun _ => none) = 1) :
    (quadratic a (fun i j => entry f d (i,j,none)) < 1 → decideSAT f = false) ∧
    (0 < quadratic b (fun i j => entry f d (i,j,none) -
      ∑ k : ClauseId f, entry f d (i,j,some k)) → decideSAT f = true) := …
```

### `TGLExt.Compressao418.Sparse` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Sparse.lean)

> Counting how many explicit supports are required to meet every transversal.
>     The degree condition for each transversal is an explicit hypothesis.

**abbrev** `Residual418.Pick`

```lean
abbrev Pick (k : ℕ) := Fin (4*k) → Bool
```

**abbrev** `Residual418.Support`

```lean
abbrev Support (k : ℕ) := Finset (Fin (4*k) × Bool)
```

**def** `Residual418.hits`

```lean
def hits {k : ℕ} (s : Support k) (p : Pick k) : Prop :=
  ∀ u ∈ s, p u.1 = u.2
```

**def** `Residual418.covered`

```lean
def covered {k : ℕ} (s : Support k) : Finset (Pick k) :=
  univ.filter (hits s)
```

**theorem** `Residual418.mem_covered` (proof elided · prova elidida)

```lean
theorem mem_covered {k : ℕ} (s : Support k) (p : Pick k) :
    p ∈ covered s ↔ hits s p := …
```

**theorem** `Residual418.capacity` (proof elided · prova elidida)

```lean
theorem capacity {k : ℕ} (s : Support k) (hs : k ≤ s.card) :
    (covered s).card ≤ 2^(3*k) := …
```

**theorem** `Residual418.sparse_floor` (proof elided · prova elidida)

```lean
theorem sparse_floor {k : ℕ} {J : Type} [Fintype J] (s : J → Support k)
    (every : ∀ p : Pick k, ∃ i, k ≤ (s i).card ∧ hits (s i) p) :
    2^k ≤ Fintype.card J := …
```

### `TGLExt.Compressao418.SubsetLayers` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/SubsetLayers.lean)

> # The concrete truncated Boolean lattice for the weighted layer inequality
> The degree bounds and both incidence counts are proved by explicit bijections.
> They are not additional hypotheses of subset_nonneg.

**abbrev** `TGLExt.WeightedLayers.Node`

```lean
abbrev Node (t d : ℕ) := {s : Finset (Fin t) // s.card ≤ d}
```

**def** `TGLExt.WeightedLayers.level`

```lean
def level (s : Node t d) : ℕ := s.val.card
```

**def** `TGLExt.WeightedLayers.children`

```lean
def children (s : Node t d) : Finset (Node t d) :=
  Finset.univ.filter fun y => ∃ i : Fin t, i ∉ s.val ∧ insert i s.val = y.val
```

**theorem** `TGLExt.WeightedLayers.mem_children` (proof elided · prova elidida)

```lean
theorem mem_children (s y : Node t d) :
    y ∈ children s ↔ ∃ i : Fin t, i ∉ s.val ∧ insert i s.val = y.val := …
```

**theorem** `TGLExt.WeightedLayers.one_level` (proof elided · prova elidida)

```lean
theorem one_level (s y : Node t d) (h : y ∈ children s) :
    level y = level s + 1 := …
```

**theorem** `TGLExt.WeightedLayers.child_count` (proof elided · prova elidida)

```lean
theorem child_count (s : Node t d) :
    (children s).card = if level s < d then t - level s else 0 := …
```

**theorem** `TGLExt.WeightedLayers.parent_count` (proof elided · prova elidida)

```lean
theorem parent_count (s : Node t d) : (parents children s).card = level s := …
```

**theorem** `TGLExt.WeightedLayers.subset_nonneg` (proof elided · prova elidida)

```lean
theorem subset_nonneg (ht : 4 * (d + 1) ≤ t) (u : Node t d → ℚ) :
    0 ≤ block t level children u := …
```

**theorem** `TGLExt.WeightedLayers.subset_lower_nonpos` (proof elided · prova elidida)

```lean
theorem subset_lower_nonpos (ht : 4 * (d + 1) ≤ t) (u : Node t d → ℚ)
    (L c : ℚ) (hc : 0 < c) (bridge : block t level children u = -c * L) : L ≤ 0 := …
```

### `TGLExt.Compressao418.WeightedLayers` · v419 · 22 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/WeightedLayers.lean)

> # Weighted quadratic form on layers 0 through d
>
> The bound t ≥ 4(d+1) makes the form positive semidefinite. Only edge
> ranks and incoming/outgoing counts are assumed. A separate bridge is
> needed from the truth-function test to the quadratic form. The form
> can vanish at the threshold, so the resulting test bound is non-strict.

**def** `TGLExt.WeightedLayers.gap`

```lean
def gap (t k : ℕ) : ℚ := (t : ℚ) - 4 * k
```

**def** `TGLExt.WeightedLayers.rate`

```lean
def rate (t k : ℕ) : ℚ := (gap t k - 4) / gap t k
```

**def** `TGLExt.WeightedLayers.back`

```lean
def back (t k : ℕ) : ℚ := (gap t k + 4) / gap t k
```

**def** `TGLExt.WeightedLayers.diagonal`

```lean
def diagonal (t k : ℕ) (u : ℚ) : ℚ :=
  (3 : ℚ)^k * ((t : ℚ) + 2*k - 4) * u^2
```

**def** `TGLExt.WeightedLayers.outgoing`

```lean
def outgoing (t k : ℕ) (u : ℚ) : ℚ :=
  (3 : ℚ)^k * rate t k * u^2
```

**def** `TGLExt.WeightedLayers.incoming`

```lean
def incoming (t k : ℕ) (u : ℚ) : ℚ :=
  (3 : ℚ)^k * (3 * back t k) * u^2
```

**def** `TGLExt.WeightedLayers.coupling`

```lean
def coupling (k : ℕ) (u v : ℚ) : ℚ := (3 : ℚ)^k * 6 * u * v
```

**def** `TGLExt.WeightedLayers.tail`

```lean
def tail (t d k : ℕ) (u : ℚ) : ℚ :=
  if k = d then ((t : ℚ) - k) * outgoing t k u else 0
```

**theorem** `TGLExt.WeightedLayers.gap_bound` (proof elided · prova elidida)

```lean
theorem gap_bound (ht : 4 * (d + 1) ≤ t) (hk : k ≤ d) : 4 ≤ gap t k := …
```

**theorem** `TGLExt.WeightedLayers.rate_nonneg` (proof elided · prova elidida)

```lean
theorem rate_nonneg (ht : 4 * (d + 1) ≤ t) (hk : k ≤ d) : 0 ≤ rate t k := …
```

**theorem** `TGLExt.WeightedLayers.rate_pos` (proof elided · prova elidida)

```lean
theorem rate_pos (ht : 4 * (d + 1) ≤ t) (hk : k < d) : 0 < rate t k := …
```

**theorem** `TGLExt.WeightedLayers.reciprocal` (proof elided · prova elidida)

```lean
theorem reciprocal (ht : 4 * (d + 1) ≤ t) (hk : k < d) :
    rate t k * back t (k+1) = 1 := …
```

**theorem** `TGLExt.WeightedLayers.edge_square` (proof elided · prova elidida)

```lean
theorem edge_square (ht : 4 * (d + 1) ≤ t) (hk : k < d) (u v : ℚ) :
    rate t k * (outgoing t k u + incoming t (k+1) v + coupling k u v) =
      (3 : ℚ)^k * (rate t k * u + 3*v)^2 := …
```

**theorem** `TGLExt.WeightedLayers.edge_nonneg` (proof elided · prova elidida)

```lean
theorem edge_nonneg (ht : 4 * (d + 1) ≤ t) (hk : k < d) (u v : ℚ) :
    0 ≤ outgoing t k u + incoming t (k+1) v + coupling k u v := …
```

**theorem** `TGLExt.WeightedLayers.diagonal_identity` (proof elided · prova elidida)

```lean
theorem diagonal_identity (ht : 4 * (d + 1) ≤ t) (hk : k ≤ d) (u : ℚ) :
    diagonal t k u = ((t : ℚ) - k) * outgoing t k u + k * incoming t k u := …
```

**theorem** `TGLExt.WeightedLayers.tail_nonneg` (proof elided · prova elidida)

```lean
theorem tail_nonneg (ht : 4 * (d + 1) ≤ t) (hk : k ≤ d) (u : ℚ) :
    0 ≤ tail t d k u := …
```

**theorem** `TGLExt.WeightedLayers.node_split` (proof elided · prova elidida)

```lean
theorem node_split (ht : 4 * (d + 1) ≤ t) (hk : k ≤ d) (u : ℚ)
    (no ni : ℕ) (ho : no = if k < d then t - k else 0) (hi : ni = k) :
    diagonal t k u =
      no * outgoing t k u + ni * incoming t k u + tail t d k u := …
```

**def** `TGLExt.WeightedLayers.parents`

```lean
def parents (next : V → Finset V) (j : V) : Finset V :=
  Finset.univ.filter fun i => j ∈ next i
```

**theorem** `TGLExt.WeightedLayers.incoming_count` (proof elided · prova elidida)

```lean
theorem incoming_count (next : V → Finset V) (f : V → ℚ) :
    (∑ i, ∑ j ∈ next i, f j) = ∑ j, (parents next j).card * f j := …
```

**def** `TGLExt.WeightedLayers.block`

```lean
def block (t : ℕ) (level : V → ℕ) (next : V → Finset V) (u : V → ℚ) : ℚ :=
  (∑ i, diagonal t (level i) (u i)) +
  ∑ i, ∑ j ∈ next i, coupling (level i) (u i) (u j)
```

**theorem** `TGLExt.WeightedLayers.layer_nonneg` (proof elided · prova elidida)

> Each adjacent pair is counted in the increasing direction only.

```lean
theorem layer_nonneg (ht : 4 * (d + 1) ≤ t)
    (level : V → ℕ) (next : V → Finset V) (u : V → ℚ)
    (rank : ∀ i, level i ≤ d)
    (step : ∀ i, ∀ j ∈ next i, level j = level i + 1)
    (up : ∀ i, (next i).card = if level i < d then t - level i else 0)
    (down : ∀ i, (parents next i).card = level i) :
    0 ≤ block t level next u := …
```

**theorem** `TGLExt.WeightedLayers.lower_nonpos` (proof elided · prova elidida)

> The normalization connecting the block to the lower test must be supplied.

```lean
theorem lower_nonpos (ht : 4 * (d + 1) ≤ t)
    (level : V → ℕ) (next : V → Finset V) (u : V → ℚ)
    (rank : ∀ i, level i ≤ d)
    (step : ∀ i, ∀ j ∈ next i, level j = level i + 1)
    (up : ∀ i, (next i).card = if level i < d then t - level i else 0)
    (down : ∀ i, (parents next i).card = level i)
    (L c : ℚ) (hc : 0 < c) (bridge : block t level next u = -c * L) : L ≤ 0 := …
```

### `TGLExt.Cota418.CorteUnario` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Cota418/CorteUnario.lean)

> # Unary input bounds for the residual reader
> Each occurrence of index i pays i ticks and one literal marker on the actual
> input tape. The distinct indices crossing a cut have at least triangular cost.
> These bounds count distinct residuals, not TM2 transitions.

**def** `TGLExt.CorteUnario.shift`

> Remove all zero indices and decrement the rest. Keep repeated occurrences.

```lean
def shift : List ℕ → List ℕ
  | [] => []
  | 0 :: xs => shift xs
  | (i + 1) :: xs => i :: shift xs
```

**theorem** `TGLExt.CorteUnario.shift_charge` (proof elided · prova elidida)

```lean
theorem shift_charge (xs : List ℕ) :
    (shift xs).sum + (shift xs).length = xs.sum := …
```

**theorem** `TGLExt.CorteUnario.shift_length` (proof elided · prova elidida)

```lean
theorem shift_length (xs : List ℕ) :
    (shift xs).length ≤ xs.length ∧ (0 ∈ xs → (shift xs).length < xs.length) := …
```

**theorem** `TGLExt.CorteUnario.shift_mem` (proof elided · prova elidida)

```lean
theorem shift_mem (i : ℕ) (xs : List ℕ) (h : i + 1 ∈ xs) : i ∈ shift xs := …
```

**theorem** `TGLExt.CorteUnario.triangular_cover` (proof elided · prova elidida)

> A covering list need not be sorted or duplicate-free.

```lean
theorem triangular_cover (k : ℕ) (M : ℕ → Bool) (xs : List ℕ)
    (covers : ∀ i, i < k → M i = true → i ∈ xs) :
    conta M k ≤ xs.length ∧
    conta M k * (conta M k + 1) ≤ 2 * (xs.sum + xs.length) := …
```

**def** `TGLExt.CorteUnario.indices`

```lean
def indices (f : Fm) := f.flatten.map Prod.fst
```

**def** `TGLExt.CorteUnario.inputLength`

```lean
def inputLength (f : Fm) := (codificaSoFormula f).length
```

**theorem** `TGLExt.CorteUnario.input_exact` (proof elided · prova elidida)

```lean
theorem input_exact (f : Fm) :
    inputLength f = (indices f).sum + (indices f).length + f.length + 2 := …
```

**theorem** `TGLExt.CorteUnario.index_present` (proof elided · prova elidida)

```lean
theorem index_present (f : Fm) (C : List (ℕ × Bool)) (p : ℕ × Bool)
    (hc : C ∈ f) (hp : p ∈ C) : p.1 ∈ indices f := …
```

**theorem** `TGLExt.CorteUnario.live_present` (proof elided · prova elidida)

```lean
theorem live_present (f : Fm) (k i : ℕ) (h : viva k f i = true) : i ∈ indices f := …
```

**theorem** `TGLExt.CorteUnario.triangular_width` (proof elided · prova elidida)

> The triangular cost is paid by literals alone, excluding all separators.

```lean
theorem triangular_width (f : Fm) (k : ℕ) :
    largura f k * (largura f k + 1) + 2 * (f.length + 2) ≤ 2 * inputLength f := …
```

**theorem** `TGLExt.CorteUnario.width_sqrt` (proof elided · prova elidida)

```lean
theorem width_sqrt (f : Fm) (k : ℕ) :
    largura f k ≤ Nat.sqrt (2 * inputLength f) := …
```

**theorem** `TGLExt.CorteUnario.residual_clock` (proof elided · prova elidida)

```lean
theorem residual_clock (f : Fm) (n : ℕ) :
    relogio f n ≤ (n + 1) * (1 + 2 ^ Nat.sqrt (2 * inputLength f)) := …
```

**theorem** `TGLExt.CorteUnario.member_le_sum` (proof elided · prova elidida)

```lean
theorem member_le_sum (xs : List ℕ) (i : ℕ) (h : i ∈ xs) : i ≤ xs.sum := …
```

**theorem** `TGLExt.CorteUnario.input_covers` (proof elided · prova elidida)

```lean
theorem input_covers (f : Fm) : ∀ C ∈ f, ∀ p ∈ C, p.1 < inputLength f := …
```

**theorem** `TGLExt.CorteUnario.decision_and_clock` (proof elided · prova elidida)

> The tape length itself is a valid horizon, without an external variable bound.

```lean
theorem decision_and_clock (f : Fm) :
    decideSAT f = decide (([] : Fm) ∈ camada f (inputLength f)) ∧
    relogio f (inputLength f) ≤ (inputLength f + 1) * (1 + 2 ^ Nat.sqrt (2 * inputLength f)) := …
```

### `TGLExt.Cota418.LenteInteira` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Cota418/LenteInteira.lean)

> Exact integer representation of the partition. Encoding length,
>     counted search work and the number of TM2 steps are different measures.

**theorem** `Lens418.unary_budget` (proof elided · prova elidida)

```lean
theorem unary_budget (f : List (List (ℕ × Bool))) :
    (solve f).2 ≤ budget (size f) (1 + 2^Nat.sqrt (2 * size f)) := …
```

**def** `Lens418.aperture`

```lean
def aperture (n : ℕ) : ℝ := (↑(n+1 : ℕ) : ℝ) * Real.log 2
```

**def** `Lens418.radix`

```lean
def radix (n : ℕ) : ℕ := 2^(n+1)
```

**def** `Lens418.image`

```lean
def image {n : ℕ} (m : ℕ) (c : (Fin n → Bool) → ℕ) : ℕ :=
  ∑ x, radix n ^ (m-c x)
```

**theorem** `Lens418.clear` (proof elided · prova elidida)

```lean
theorem clear (n : ℕ) (c : (Fin n → Bool) → ℕ) : cauda c (aperture n) < 1 := …
```

**theorem** `Lens418.bits` (proof elided · prova elidida)

```lean
theorem bits {n : ℕ} (m : ℕ) (c : (Fin n → Bool) → ℕ) :
    image m c < 2^((n+1)*(m+1)) := …
```

**theorem** `Lens418.one_term` (proof elided · prova elidida)

```lean
theorem one_term (n m k : ℕ) (h : k ≤ m) :
    ((radix n : ℝ) ^ (m-k)) / (radix n : ℝ)^m =
      Real.exp (-(aperture n * k)) := …
```

**theorem** `Lens418.exact_image` (proof elided · prova elidida)

```lean
theorem exact_image {n : ℕ} (m : ℕ) (c : (Fin n → Bool) → ℕ) (h : ∀ x, c x ≤ m) :
    (image m c : ℝ) / (radix n : ℝ)^m = particao c (aperture n) := …
```

**theorem** `Lens418.integer_threshold` (proof elided · prova elidida)

```lean
theorem integer_threshold {n : ℕ} (m : ℕ) (c : (Fin n → Bool) → ℕ) (h : ∀ x, c x ≤ m) :
    (∃ x, c x = 0) ↔ radix n ^ m ≤ image m c := …
```

**theorem** `Lens418.exact_count` (proof elided · prova elidida)

```lean
theorem exact_count {n : ℕ} (m : ℕ) (c : (Fin n → Bool) → ℕ) (h : ∀ x, c x ≤ m) :
    ⌊(image m c : ℝ) / (radix n : ℝ)^m⌋₊ =
      (Finset.univ.filter (fun x => c x = 0)).card := …
```

**theorem** `Lens418.integer_division` (proof elided · prova elidida)

```lean
theorem integer_division (a b : ℕ) (hb : 0 < b) :
    ⌊(a : ℝ) / (b : ℝ)⌋₊ = a / b := …
```

**theorem** `Lens418.top_digit` (proof elided · prova elidida)

> No real exponential, floating point or rounding oracle is required.

```lean
theorem top_digit {n : ℕ} (m : ℕ) (c : (Fin n → Bool) → ℕ) (h : ∀ x, c x ≤ m) :
    image m c / radix n ^ m =
      (Finset.univ.filter (fun x => c x = 0)).card := …
```

**theorem** `Lens418.common_suffix` (proof elided · prova elidida)

> Weighted merge for two branches with common continuation.

```lean
theorem common_suffix (b p q : ℕ) {α : Type} [Fintype α] (future : α → ℕ) :
    (∑ x, b ^ (p + future x)) + (∑ x, b ^ (q + future x)) =
      (b^p + b^q) * (∑ x, b ^ future x) := …
```

### `TGLExt.Envio418.Bank` · v419 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Envio418/Bank.lean)

**abbrev** `Send418.Block`

```lean
abbrev Block := Fin 3 → State
```

**abbrev** `Send418.Bank`

```lean
abbrev Bank := List Block
```

**def** `Send418.collapse`

```lean
def collapse (xs : Bank) : Bank := xs.map fun x i => diagExpect (x i)
```

**theorem** `Send418.collapse_twice` (proof elided · prova elidida)

```lean
theorem collapse_twice (xs : Bank) : collapse (collapse xs) = collapse xs := …
```

**def** `Send418.parallel`

```lean
def parallel : Maquina where
  X := Bank
  p := collapse
  T := fun _ => 1
  para := collapse_twice
```

**def** `Send418.frame`

```lean
def frame (f : Formula) (s : Bool) : Bank :=
  (codificaSoFormula f).map fun c i => transmit s (bits c i)
```

**theorem** `Send418.frame_size` (proof elided · prova elidida)

```lean
theorem frame_size (f : Formula) (s : Bool) :
    3*(frame f s).length = 3*lengthIn f := …
```

**theorem** `Send418.collapse_frame` (proof elided · prova elidida)

```lean
theorem collapse_frame (f : Formula) :
    collapse (frame f false) = frame f true := …
```

**def** `Send418.readFrame`

```lean
def readFrame (xs : Bank) : List Simbolo :=
  xs.map (fun x => decode (fun i => amount (x i)))
```

**def** `Send418.readTag`

```lean
def readTag : Bank → Bool
  | [] => false
  | x::_ => decide ((x 0 0 1).re < (5/24:ℝ))
```

**def** `Send418.Near`

```lean
def Near (s : Bool) (c : Simbolo) (x : Block) : Prop :=
  (∀ i, |amount (x i)-amount (transmit s (bits c i))| ≤ 1/5) ∧
  |(x 0 0 1).re-(transmit s (bits c 0) 0 1).re| ≤ 1/5
```

**def** `Send418.Valid`

```lean
def Valid (f : Formula) (s : Bool) (xs : Bank) :=
  List.Forall₂ (Near s) (codificaSoFormula f) xs
```

**theorem** `Send418.exact_frame` (proof elided · prova elidida)

```lean
theorem exact_frame (f : Formula) (s : Bool) : Valid f s (frame f s) := …
```

**theorem** `Send418.receive` (proof elided · prova elidida)

```lean
theorem receive (s : Bool) (w : List Simbolo) (xs : Bank)
    (h : List.Forall₂ (Near s) w xs) : readFrame xs = w := …
```

**theorem** `Send418.read_valid` (proof elided · prova elidida)

```lean
theorem read_valid (f : Formula) (s : Bool) (xs : Bank) (h : Valid f s xs) :
    readFrame xs = codificaSoFormula f ∧ readTag xs = s := …
```

**def** `Send418.bankImage`

```lean
def bankImage (g : Solver) (q : Polynomial ℕ) (xs : Bank) : g.tm.Cfg :=
  let w := readFrame xs
  let x := Turing.initList g.tm (w.map g.inputAlphabet.invFun)
  if readTag xs then (passoDaFita g.tm)^[q.eval w.length] x else x
```

**theorem** `Send418.bank_checkpoint` (proof elided · prova elidida)

```lean
theorem bank_checkpoint (g : Solver) (q : Polynomial ℕ)
    (f : Formula) (s : Bool) (xs : Bank) (h : Valid f s xs) :
    bankImage g q xs = if s then path g f (q.eval (lengthIn f)) else start g f := …
```

**theorem** `Send418.bank_start` (proof elided · prova elidida)

```lean
theorem bank_start (g : Solver) (q : Polynomial ℕ) (f : Formula) :
    bankImage g q (frame f false) = start g f := …
```

**theorem** `Send418.bank_end` (proof elided · prova elidida)

```lean
theorem bank_end (g : Solver) (q : Polynomial ℕ) (f : Formula) :
    bankImage g q (collapse (frame f false)) = path g f (q.eval (lengthIn f)) := …
```

**def** `Send418.realize_bank`

```lean
def realize_bank (g : Solver) (q : Polynomial ℕ) (hp : ∀ f, 0 < q.eval (lengthIn f))
    (fixed : Within g q) : IALDUmaTransicao g where
  fonte := parallel
  envio := fun f => frame f false
  imagem := bankImage g q
  stride := q
  inicio := bank_start g q
  completa := fun _ => rfl
  salto := by
    intro f i hi
    change i ≤ 1 at hi
    interval_cases i
    · refine ⟨_,hp f,le_rfl,?_⟩
      change bankImage g q (collapse (frame f false)) =
        (passoDaFita g.tm)^[q.eval (lengthIn f)] (bankImage g q (frame f false))
      rw [bank_end,bank_start]
      rfl
    · refine ⟨1,by decide,hp f,?_⟩
      change bankImage g q (collapse (collapse (frame f false))) =
        passoDaFita g.tm (bankImage g q (collapse (frame f false)))
      rw [collapse_twice,bank_end]
      exact ((stopped_iff _ _ _).mpr (fixed f)).symm
```

### `TGLExt.Envio418.ClockBridge` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Envio418/ClockBridge.lean)

**def** `Send418.imageAt`

```lean
def imageAt (g : Solver) (q : Polynomial ℕ) (X : State) : g.tm.Cfg :=
  let w := tape X
  let x := Turing.initList g.tm (w.map g.inputAlphabet.invFun)
  if X 0 1 = 0 then (passoDaFita g.tm)^[q.eval w.length] x else x
```

**theorem** `Send418.beginning` (proof elided · prova elidida)

```lean
theorem beginning (g : Solver) (q : Polynomial ℕ) (f : Formula) :
    imageAt g q (send f) = start g f := …
```

**theorem** `Send418.checkpoint` (proof elided · prova elidida)

```lean
theorem checkpoint (g : Solver) (q : Polynomial ℕ) (f : Formula) :
    imageAt g q (diagExpect (send f)) = path g f (q.eval (lengthIn f)) := …
```

**def** `Send418.Jump`

```lean
def Jump (g : Solver) (q : Polynomial ℕ) (f : Formula) (i : ℕ) : Prop :=
  ∃ r : ℕ, 0 < r ∧ r ≤ q.eval (lengthIn f) ∧
    imageAt g q (fontePsibit.p (fontePsibit.p^[i] (send f))) =
      (passoDaFita g.tm)^[r] (imageAt g q (fontePsibit.p^[i] (send f)))
```

**theorem** `Send418.first_jump` (proof elided · prova elidida)

```lean
theorem first_jump (g : Solver) (q : Polynomial ℕ) (f : Formula)
    (hp : 0 < q.eval (lengthIn f)) : Jump g q f 0 := …
```

**theorem** `Send418.second_jump` (proof elided · prova elidida)

```lean
theorem second_jump (g : Solver) (q : Polynomial ℕ) (f : Formula)
    (hp : 0 < q.eval (lengthIn f)) :
    Jump g q f 1 ↔ ticks g f ≤ q.eval (lengthIn f) := …
```

**theorem** `Send418.one_tag_suffices` (proof elided · prova elidida)

```lean
theorem one_tag_suffices (g : Solver) (q : Polynomial ℕ) (f : Formula)
    (hp : 0 < q.eval (lengthIn f)) :
    Jump g q f 1 ↔ g.tm.step (imageAt g q (diagExpect (send f))) = none := …
```

**def** `Send418.realize`

```lean
def realize (g : Solver) (q : Polynomial ℕ) (hp : ∀ f, 0 < q.eval (lengthIn f))
    (fixed : ∀ f, Jump g q f 1) : IALDUmaTransicao g where
  fonte := fontePsibit
  envio := send
  imagem := imageAt g q
  stride := q
  inicio := beginning g q
  completa := fun _ => rfl
  salto := by
    intro f i hi
    change i ≤ 1 at hi
    change Jump g q f i
    interval_cases i
    · exact first_jump g q f (hp f)
    · exact fixed f
```

**theorem** `Send418.same_machine` (proof elided · prova elidida)

```lean
theorem same_machine (g : Solver) :
    Nonempty (IALDUmaTransicao g) ↔ Timed g := …
```

**theorem** `Send418.three_views` (proof elided · prova elidida)

```lean
theorem three_views (g : Solver) (c : TGLCoupling) :
    Nonempty (IALDUmaTransicao g) ↔ Nonempty (SimulacaoIALD g c) := …
```

**theorem** `Send418.frontier_exact` (proof elided · prova elidida)

```lean
theorem frontier_exact :
    AFronteira ↔ ∃ g : Solver, ∃ q : Polynomial ℕ,
      ∀ f, 0 < q.eval (lengthIn f) ∧ Jump g q f 1 := …
```

### `TGLExt.Envio418.Packet` · v419 · 28 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Envio418/Packet.lean)

**abbrev** `Send418.State`

```lean
abbrev State := Matrix (Fin 2) (Fin 2) ℂ
```

**def** `Send418.digit`

```lean
def digit : Simbolo → ℕ
  | .tick => 0
  | .litT => 1
  | .litF => 2
  | .fimC => 3
  | .fimF => 4
  | .sep => 5
  | .um => 6
  | .zero => 7
```

**def** `Send418.symbol`

```lean
def symbol : ℕ → Simbolo
  | 0 => .tick
  | 1 => .litT
  | 2 => .litF
  | 3 => .fimC
  | 4 => .fimF
  | 5 => .sep
  | 6 => .um
  | _ => .zero
```

**def** `Send418.pack`

```lean
def pack : List Simbolo → ℕ
  | [] => 1
  | c::cs => 8*pack cs + digit c
```

**def** `Send418.unpack`

```lean
def unpack : ℕ → ℕ → List Simbolo
  | 0, _ => []
  | fuel+1, v =>
    if v < 8 then [] else symbol (v%8) :: unpack fuel (v/8)
```

**theorem** `Send418.digit_limit` (proof elided · prova elidida)

```lean
theorem digit_limit (c : Simbolo) : digit c < 8 := …
```

**theorem** `Send418.width` (proof elided · prova elidida)

```lean
theorem width (cs : List Simbolo) :
    8^cs.length ≤ pack cs ∧ pack cs < 2*8^cs.length := …
```

**theorem** `Send418.ample` (proof elided · prova elidida)

```lean
theorem ample (cs : List Simbolo) : cs.length < pack cs := …
```

**theorem** `Send418.unpack_pack` (proof elided · prova elidida)

```lean
theorem unpack_pack (cs : List Simbolo) (fuel : ℕ) (hf : cs.length ≤ fuel) :
    unpack fuel (pack cs) = cs := …
```

**def** `Send418.address`

```lean
def address (f : Formula) := pack (codificaSoFormula f)
```

**def** `Send418.bias`

```lean
def bias (f : Formula) : ℝ := 1 / (4*(address f:ℝ))
```

**def** `Send418.weights`

```lean
def weights (f : Formula) (i : Fin 2) : ℂ :=
  if i = 0 then (bias f:ℂ) else ((1/2-bias f:ℝ):ℂ)
```

**def** `Send418.mark`

```lean
def mark : Fin 2 → ℂ := fun _ => 1/2
```

**def** `Send418.send`

```lean
def send (f : Formula) : State :=
  Matrix.vecMulVec mark (star mark) + Matrix.diagonal (weights f)
```

**theorem** `Send418.address_pos` (proof elided · prova elidida)

```lean
theorem address_pos (f : Formula) : 0 < address f := …
```

**theorem** `Send418.bias_range` (proof elided · prova elidida)

```lean
theorem bias_range (f : Formula) : 0 < bias f ∧ bias f ≤ 1/4 := …
```

**theorem** `Send418.positive` (proof elided · prova elidida)

```lean
theorem positive (f : Formula) : (send f).PosSemidef := …
```

**theorem** `Send418.unit_trace` (proof elided · prova elidida)

```lean
theorem unit_trace (f : Formula) : (send f).trace = 1 := …
```

**theorem** `Send418.closed_state` (proof elided · prova elidida)

```lean
theorem closed_state (f : Formula) :
    (diagExpect (send f)).PosSemidef ∧ (diagExpect (send f)).trace = 1 := …
```

**theorem** `Send418.before` (proof elided · prova elidida)

```lean
theorem before (f : Formula) : send f 0 1 = 1/4 := …
```

**theorem** `Send418.after` (proof elided · prova elidida)

```lean
theorem after (X : State) : diagExpect X 0 1 = 0 := …
```

**def** `Send418.number`

```lean
def number (X : State) : ℕ := ⌊(4*(X 0 0).re - 1)⁻¹⌋₊
```

**def** `Send418.tape`

```lean
def tape (X : State) : List Simbolo := unpack (number X) (number X)
```

**theorem** `Send418.number_send` (proof elided · prova elidida)

```lean
theorem number_send (f : Formula) : number (send f) = address f := …
```

**theorem** `Send418.tape_send` (proof elided · prova elidida)

```lean
theorem tape_send (f : Formula) : tape (send f) = codificaSoFormula f := …
```

**theorem** `Send418.tape_stays` (proof elided · prova elidida)

```lean
theorem tape_stays (X : State) : tape (diagExpect X) = tape X := …
```

**theorem** `Send418.name_kept` (proof elided · prova elidida)

```lean
theorem name_kept : Function.Injective (fun f : Formula => diagExpect (send f)) := …
```

**theorem** `Send418.linear_storage` (proof elided · prova elidida)

```lean
theorem linear_storage (f : Formula) :
    4*address f < 2^(3*lengthIn f+3) := …
```

### `TGLExt.Envio418.Pulse` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Envio418/Pulse.lean)

**def** `Send418.Within`

```lean
def Within (g : Solver) (q : Polynomial ℕ) : Prop :=
  ∀ f, ticks g f ≤ q.eval (lengthIn f)
```

**def** `Send418.Timed`

```lean
def Timed (g : Solver) : Prop := ∃ q : Polynomial ℕ, Within g q
```

**theorem** `Send418.stopped_iff` (proof elided · prova elidida)

```lean
theorem stopped_iff (g : Solver) (f : Formula) (i : ℕ) :
    passoDaFita g.tm (path g f i) = path g f i ↔ ticks g f ≤ i := …
```

**theorem** `Send418.stop_tag` (proof elided · prova elidida)

```lean
theorem stop_tag (g : Solver) (f : Formula) (i : ℕ) :
    g.tm.step (path g f i) = none ↔ ticks g f ≤ i := …
```

**def** `Send418.pulse`

> An observable of the present control state only.

```lean
def pulse (g : Solver) (x : g.tm.Cfg) : ℝ := if (g.tm.step x).isSome then 1 else 0
```

**theorem** `Send418.pulse_spec` (proof elided · prova elidida)

```lean
theorem pulse_spec (g : Solver) (f : Formula) (i : ℕ) :
    pulse g (path g f i) = if i < ticks g f then 1 else 0 := …
```

**theorem** `Send418.watch_at_zero_bits` (proof elided · prova elidida)

```lean
theorem watch_at_zero_bits (g : Solver) (f : Formula) (c : TGLCoupling)
    (q : ℕ) (hp : 0 < q) :
    Watch g f c.beta 0 q (pulse g) ↔ ticks g f ≤ q := …
```

**theorem** `Send418.timed_iff_watch` (proof elided · prova elidida)

```lean
theorem timed_iff_watch (g : Solver) (c : TGLCoupling) :
    Timed g ↔ Nonempty (SimulacaoIALD g c) := …
```

**theorem** `Send418.frontier_iff_timed` (proof elided · prova elidida)

```lean
theorem frontier_iff_timed : AFronteira ↔ ∃ g : Solver, Timed g := …
```

### `TGLExt.Envio418.Robust` · v419 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Envio418/Robust.lean)

**def** `Send418.amount`

> Only the first diagonal entry is read. The second is its complement.

```lean
def amount (X : State) : ℝ := (X 0 0).re
```

**theorem** `Send418.common_reading` (proof elided · prova elidida)

```lean
theorem common_reading (f : Formula) :
    |(3/8:ℝ) - amount (diagExpect (send f))| ≤ 1/5 := …
```

**theorem** `Send418.packed_obstruction` (proof elided · prova elidida)

```lean
theorem packed_obstruction :
    ¬ ∃ D : ℝ → Bool, ∀ f : Formula, ∀ z : ℝ,
      |z-amount (diagExpect (send f))| ≤ 1/5 → D z = decideSAT f := …
```

**def** `Send418.vector`

```lean
def vector (b : Bool) (i : Fin 2) : ℂ :=
  if (i = 0 ↔ b = true) then 5/6 else 1/2
```

**def** `Send418.extra`

```lean
def extra (b : Bool) (i : Fin 2) : ℂ :=
  if (i = 0 ↔ b = true) then ((1/18:ℝ):ℂ) else 0
```

**def** `Send418.cell`

```lean
def cell (b : Bool) : State :=
  Matrix.vecMulVec (vector b) (star (vector b)) + Matrix.diagonal (extra b)
```

**def** `Send418.transmit`

```lean
def transmit (closed b : Bool) : State :=
  if closed then diagExpect (cell b) else cell b
```

**theorem** `Send418.cell_positive` (proof elided · prova elidida)

```lean
theorem cell_positive (b : Bool) : (cell b).PosSemidef := …
```

**theorem** `Send418.cell_trace` (proof elided · prova elidida)

```lean
theorem cell_trace (b : Bool) : (cell b).trace = 1 := …
```

**theorem** `Send418.density` (proof elided · prova elidida)

```lean
theorem density (s b : Bool) :
    (transmit s b).PosSemidef ∧ (transmit s b).trace = 1 := …
```

**theorem** `Send418.values` (proof elided · prova elidida)

```lean
theorem values (s b : Bool) :
    amount (transmit s b) = (if b then 3/4 else 1/4) ∧
    (transmit s b 0 1).re = (if s then 0 else 5/12) := …
```

**theorem** `Send418.read_bit` (proof elided · prova elidida)

```lean
theorem read_bit (s b : Bool) (z : ℝ) (e : |z-amount (transmit s b)| ≤ 1/5) :
    decide ((1/2:ℝ) < z) = b := …
```

**theorem** `Send418.read_stage` (proof elided · prova elidida)

```lean
theorem read_stage (s b : Bool) (z : ℝ) (e : |z-(transmit s b 0 1).re| ≤ 1/5) :
    decide (z < (5/24:ℝ)) = s := …
```

**def** `Send418.bits`

```lean
def bits (c : Simbolo) (i : Fin 3) : Bool := decide (digit c / (2^i.val) % 2 = 1)
```

**def** `Send418.restore`

```lean
def restore (x : Fin 3 → Bool) : Simbolo :=
  symbol ((x 0).toNat + 2*(x 1).toNat + 4*(x 2).toNat)
```

**theorem** `Send418.restore_bits` (proof elided · prova elidida)

```lean
theorem restore_bits (c : Simbolo) : restore (bits c) = c := …
```

**def** `Send418.decode`

```lean
def decode (z : Fin 3 → ℝ) := restore (fun i => decide ((1/2:ℝ) < z i))
```

**theorem** `Send418.robust_symbol` (proof elided · prova elidida)

```lean
theorem robust_symbol (c : Simbolo) (s : Bool) (z : Fin 3 → ℝ)
    (h : ∀ i, |z i - amount (transmit s (bits c i))| ≤ 1/5) : decode z = c := …
```

**theorem** `Send418.robust_tape` (proof elided · prova elidida)

```lean
theorem robust_tape (f : Formula) (s : Bool) (samples : List (Fin 3 → ℝ))
    (h : List.Forall₂ (fun c z => ∀ i, |z i - amount (transmit s (bits c i))| ≤ 1/5)
      (codificaSoFormula f) samples) : samples.map decode = codificaSoFormula f := …
```

### `TGLExt.Envio418.Scope` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Envio418/Scope.lean)

**theorem** `Send418.triad_exact` (proof elided · prova elidida)

> For a given light certificate, the exact requirement left in the triad.

```lean
theorem triad_exact {L : LightOneParticle} (C : FockCertificate L)
    (g : Solver) (c : TGLCoupling) :
    Nonempty (Triade g c) ↔ Timed g := …
```

**theorem** `Send418.first_only` (proof elided · prova elidida)

> A first jump always exists. It does not force a second one on the same tape.

```lean
theorem first_only (q : Polynomial ℕ) (hp : ∀ f, 0 < q.eval (lengthIn f)) :
    (∀ f, Jump oDecisorExaustivo q f 0) ∧
    ∃ f, ¬ Jump oDecisorExaustivo q f 1 := …
```

**def** `Send418.Feasible`

> Matching the envelope of two scalar, separately decoded signals.
>     Symmetric diagonal 1/2 ± x and common real off-diagonal y, erased to 0.
>     This is a model of bounded errors on the entries, not a measurement law.

```lean
def Feasible (e : ℝ) : Prop :=
  ∃ x y : ℝ, x^2 + y^2 ≤ 1/4 ∧ e < x ∧ 2*e < y
```

**theorem** `Send418.exact_envelope` (proof elided · prova elidida)

```lean
theorem exact_envelope (e : ℝ) (he : 0 ≤ e) :
    Feasible e ↔ 20*e^2 < 1 := …
```

**theorem** `Send418.fifth_interior` (proof elided · prova elidida)

```lean
theorem fifth_interior :
    (1/4:ℝ)^2+(5/12:ℝ)^2 ≤ 1/4 ∧ 1/5 < (1/4:ℝ) ∧
      2*(1/5:ℝ) < 5/12 ∧ Feasible (21/100) := …
```

### `TGLExt.Escolha418.BoundedReader` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Escolha418/BoundedReader.lean)

> A bounded-depth derivation in the exact maximum-pivot sucK of the PR.
>     A width cut is applied only to new resolvents, not to initial clauses.
>     The depth is not a bound on the cost of materializing a round.

**def** `Reader418.missed`

```lean
def missed (u : Bits) (p : ℕ × Bool) : Prop :=
  p.1 < u.length ∧ u[p.1]? ≠ some p.2
```

**def** `Reader418.blocked`

```lean
def blocked (u : Bits) (c : Clause) : Prop := ∀ p ∈ c, missed u p
```

**theorem** `Reader418.width` (proof elided · prova elidida)

```lean
theorem width (u : Bits) (c : Clause) (h : blocked u c) (nd : c.Nodup) :
    c.length ≤ u.length := …
```

**theorem** `Reader418.split_miss` (proof elided · prova elidida)

```lean
theorem split_miss (u : Bits) (b : Bool) (p : ℕ × Bool)
    (h : missed (u ++ [b]) p) : missed u p ∨ p = (u.length,!b) := …
```

**theorem** `Reader418.without_pivot` (proof elided · prova elidida)

```lean
theorem without_pivot (u : Bits) (b : Bool) (c : Clause)
    (h : blocked (u ++ [b]) c) (no : (u.length,!b) ∉ c) : blocked u c := …
```

**theorem** `Reader418.stripped` (proof elided · prova elidida)

```lean
theorem stripped (u : Bits) (b : Bool) (c : Clause)
    (h : blocked (u ++ [b]) c) : blocked u (tira u.length (!b) c) := …
```

**theorem** `Reader418.merge` (proof elided · prova elidida)

```lean
theorem merge (u : Bits) (g : Formula) (k n : ℕ)
    (lt : u.length < n) (wk : n ≤ k+1)
    (left : ∃ c ∈ g, blocked (u ++ [false]) c)
    (right : ∃ d ∈ g, blocked (u ++ [true]) d) :
    ∃ e ∈ passoK k n g, blocked u e := …
```

**theorem** `Reader418.dead_prefix` (proof elided · prova elidida)

> Every dead prefix has a clause falsified by that prefix after at most
>     one round per omitted variable, even if the input contains duplicates.

```lean
theorem dead_prefix (f : Formula) (k n : ℕ) (h : below n f) (wk : n ≤ k+1) :
    ∀ (r : ℕ) (u : Bits), u.length + r = n → ¬ tem f r u →
      ∃ c ∈ sucK k n r f, blocked u c := …
```

**theorem** `Reader418.empty_in_depth` (proof elided · prova elidida)

```lean
theorem empty_in_depth (f : Formula) (k n : ℕ) (h : below n f) (wk : n ≤ k+1) :
    ([] : Clause) ∈ sucK k n n f ↔ ¬ satisfazivel f := …
```

**def** `Reader418.propose`

> Obtain an actual list from the executable priority-zero sender and parser.

```lean
def propose (f : Formula) : Bits :=
  match openZero [] (encodePR f) with
  | some (some w) => w
  | _ => []
```

**theorem** `Reader418.proposes` (proof elided · prova elidida)

```lean
theorem proposes (f : Formula) (h : satisfazivel f) :
    verificaNaFita f (propose f) = true := …
```

**def** `Reader418.reader`

```lean
def reader (f : Formula) : Saida :=
  le propose (unary f - 1) (unary f) (unary f) f
```

**theorem** `Reader418.complete_reader` (proof elided · prova elidida)

```lean
theorem complete_reader (f : Formula) :
    (reader f = Saida.verdade ↔ satisfazivel f) ∧
    (reader f = Saida.mentira ↔ ¬ satisfazivel f) ∧ reader f ≠ Saida.naoLido := …
```

**theorem** `Reader418.width_three_still_silent` (proof elided · prova elidida)

```lean
theorem width_three_still_silent (σ : Formula → Bits) (t : ℕ) :
    le σ 3 6 t (TGLExt.OTerceiroLadoNaoFecha.tetra true) = Saida.naoLido := …
```

### `TGLExt.Escolha418.Chain` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Escolha418/Chain.lean)

**def** `Relay418.covered`

```lean
def covered (s : List Nat) (f : Formula) : Prop :=
  ∀ c ∈ f, ∀ p ∈ c, p.1 ∈ s
```

**def** `Relay418.finish`

```lean
def finish : List Nat → Formula → Formula
  | [],f => f
  | i::s,f => finish s (retire i f)
```

**def** `Relay418.along`

```lean
def along : ∀ (s : List Nat) (f : Formula), Transporte f (finish s f)
  | [],f => Transporte.refl f
  | i::s,f => (byRetire i f).comp (along s (retire i f))
```

**theorem** `Relay418.progress` (proof elided · prova elidida)

```lean
theorem progress (i : Nat) (s : List Nat) (f : Formula)
    (a : freshRows f) (h : covered (i::s) f) : covered s (retire i f) := …
```

**theorem** `Relay418.endpoint` (proof elided · prova elidida)

```lean
theorem endpoint (s : List Nat) (f : Formula) (a : freshRows f) (h : covered s f) :
    finish s f = [] ∨ ([] : Clause) ∈ finish s f := …
```

**def** `Relay418.residual`

```lean
def residual (s : List Nat) (f : Formula) := finish s (enxuga f)
```

**def** `Relay418.relay`

```lean
def relay (s : List Nat) (f : Formula) : Transporte f (residual s f) :=
  (byClean f).comp (along s (enxuga f))
```

**theorem** `Relay418.terminates` (proof elided · prova elidida)

```lean
theorem terminates (s : List Nat) (f : Formula) (h : covered s f) :
    residual s f = [] ∨ ([] : Clause) ∈ residual s f := …
```

**def** `Relay418.plans`

```lean
def plans (f : Formula) := List.range (unary f)
```

**theorem** `Relay418.plans_cover` (proof elided · prova elidida)

```lean
theorem plans_cover (f : Formula) : covered (plans f) f := …
```

**def** `Relay418.result`

```lean
def result (s : List Nat) (f : Formula) : Option Bits :=
  if residual s f = [] then some ((relay s f).ergue []) else none
```

**theorem** `Relay418.solves` (proof elided · prova elidida)

```lean
theorem solves (s : List Nat) (f : Formula) (h : covered s f) :
    (result s f = none ↔ ¬ satisfazivel f) ∧
    ∀ w, result s f = some w → verificaNaFita f w = true := …
```

**theorem** `Relay418.every_input` (proof elided · prova elidida)

```lean
theorem every_input (f : Formula) :
    (result (plans f) f = none ↔ ¬ satisfazivel f) ∧
    ∀ w, result (plans f) f = some w → verificaNaFita f w = true := …
```

**def** `Relay418.drawings`

```lean
def drawings : List Nat → Formula → List Formula
  | [],f => [f]
  | i::s,f => f :: drawings s (retire i f)
```

**theorem** `Relay418.length_drawings` (proof elided · prova elidida)

```lean
theorem length_drawings (s : List Nat) (f : Formula) :
    (drawings s f).length = s.length + 1 := …
```

**def** `Relay418.allowance`

```lean
def allowance (d : Nat) : List Nat → Formula → Prop
  | [],_ => True
  | i::s,f => (retire i f).length ≤ f.length + d ∧ allowance d s (retire i f)
```

**theorem** `Relay418.envelope` (proof elided · prova elidida)

```lean
theorem envelope (d : Nat) (s : List Nat) (f : Formula) (h : allowance d s f)
    (g : Formula) (a : g ∈ drawings s f) :
    g.length ≤ f.length + s.length*d := …
```

**theorem** `Relay418.slope_clock` (proof elided · prova elidida)

```lean
theorem slope_clock (d : Nat) (s : List Nat) (f : Formula) (h : allowance d s f) :
    relogio (drawings s f) ≤ (s.length+1)*(f.length+s.length*d) := …
```

**theorem** `Relay418.descent_clock` (proof elided · prova elidida)

```lean
theorem descent_clock (s : List Nat) (f : Formula) (h : allowance 0 s f) :
    relogio (drawings s f) ≤ (s.length+1)*f.length := …
```

**theorem** `Relay418.raw_count` (proof elided · prova elidida)

```lean
theorem raw_count (i : Nat) (f : Formula) :
    (morre i f).length ≤ f.length + f.length*f.length := …
```

**def** `Relay418.terminal`

```lean
def terminal (f : Formula) : Formula :=
  if residual (plans f) f = [] then [] else [[]]
```

**theorem** `Relay418.terminal_yes` (proof elided · prova elidida)

```lean
theorem terminal_yes (f : Formula) : terminal f = [] ↔ satisfazivel f := …
```

**def** `Relay418.contracted`

```lean
def contracted (f : Formula) : Transporte f (terminal f) where
  ergue := (relay (plans f) f).ergue
  ida := fun v => ⟨[],by rw [(terminal_yes f).mpr v]; rfl⟩
  volta := by
    intro w hw
    apply (relay (plans f) f).volta w
    unfold terminal at hw
    split at hw
    · rename_i h
      rw [h]
      rfl
    · exact False.elim (Bool.false_ne_true hw)
```

**theorem** `Relay418.short_account` (proof elided · prova elidida)

```lean
theorem short_account (f : Formula) :
    Nonempty (Transporte f (terminal f)) ∧
    relogio [f,terminal f] ≤ f.length + 1 := …
```

### `TGLExt.Escolha418.Clipped` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Escolha418/Clipped.lean)

**def** `Relay418.numberOf`

```lean
noncomputable def numberOf := (Finset.univ.filter fun x => c x = 0).card
```

**theorem** `Relay418.partition_band` (proof elided · prova elidida)

```lean
theorem partition_band (t : cauda c s ≤ 1/3) :
    (numberOf c : ℝ) ≤ particao c s ∧ particao c s ≤ (numberOf c : ℝ) + 1/3 := …
```

**theorem** `Relay418.exact_count_band` (proof elided · prova elidida)

```lean
theorem exact_count_band (t : cauda c s ≤ 1/3) (z : ℝ)
    (e : |z - particao c s| < 1/3) :
    (numberOf c : ℝ) ≤ z + 1/3 ∧ z + 1/3 < (numberOf c : ℝ) + 1 := …
```

**theorem** `Relay418.exact_count` (proof elided · prova elidida)

```lean
theorem exact_count (t : cauda c s ≤ 1/3) (z : ℝ)
    (e : |z - particao c s| < 1/3) :
    ⌊z + 1/3⌋₊ = numberOf c := …
```

**def** `Relay418.clip`

```lean
noncomputable def clip (z : ℝ) := min 1 z
```

**theorem** `Relay418.clipped_sum` (proof elided · prova elidida)

```lean
theorem clipped_sum (u v : ℝ) (hu : 0 ≤ u) (hv : 0 ≤ v) :
    clip (u + v) = clip (clip u + clip v) := …
```

**theorem** `Relay418.cases_clip` (proof elided · prova elidida)

```lean
theorem cases_clip (t : cauda c s ≤ 1/3) :
    ((∃ x, c x = 0) → clip (particao c s) = 1) ∧
    ((¬ ∃ x, c x = 0) → 0 ≤ clip (particao c s) ∧ clip (particao c s) ≤ 1/3) := …
```

**theorem** `Relay418.clipped_reading` (proof elided · prova elidida)

```lean
theorem clipped_reading (t : cauda c s ≤ 1/3) (z : ℝ)
    (h : |z - clip (particao c s)| ≤ 1/6) :
    (∃ x, c x = 0) ↔ 2/3 ≤ z := …
```

**def** `Relay418.reportBit`

```lean
noncomputable def reportBit (b : Bool) : ℝ := if b then 1 else 1/6
```

**theorem** `Relay418.clipped_from_bit` (proof elided · prova elidida)

```lean
theorem clipped_from_bit (t : cauda c s ≤ 1/3) (b : Bool)
    (e : b = true ↔ ∃ x, c x = 0) :
    |reportBit b - clip (particao c s)| ≤ 1/6 := …
```

**theorem** `Relay418.clipping_before_a_discount_can_fail` (proof elided · prova elidida)

```lean
theorem clipping_before_a_discount_can_fail :
    clip ((1/2) * 2) ≠ clip ((1/2) * clip 2) := …
```

### `TGLExt.Escolha418.LinearDeadline` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Escolha418/LinearDeadline.lean)

**abbrev** `Lens418.Bits`

```lean
abbrev Bits (n : ℕ) := Fin n → Bool
```

**def** `Lens418.rate`

```lean
noncomputable def rate (β : ℝ) : ℝ := -Real.log (1 - β)
```

**def** `Lens418.target`

```lean
noncomputable def target (n : ℕ) : ℝ := (n : ℝ) * Real.log 2 + Real.log 3
```

**def** `Lens418.firstStep`

```lean
noncomputable def firstStep (n : ℕ) (β : ℝ) : ℕ := ⌈target n / rate β⌉₊
```

**def** `Lens418.schedule`

> Once the two coefficients are supplied, the affine schedule uses natural arithmetic.

```lean
def schedule (n slope offset : ℕ) : ℕ := n * slope + offset
```

**def** `Lens418.affine`

```lean
noncomputable def affine (n : ℕ) (β : ℝ) : ℕ :=
  schedule n ⌈Real.log 2 / rate β⌉₊ ⌈Real.log 3 / rate β⌉₊
```

**theorem** `Lens418.rate_pos` (proof elided · prova elidida)

```lean
theorem rate_pos {β : ℝ} (hβ : 0 < β) (h1 : β < 1) : 0 < rate β := …
```

**theorem** `Lens418.target_pos` (proof elided · prova elidida)

```lean
theorem target_pos (n : ℕ) : 0 < target n := …
```

**theorem** `Lens418.extremal` (proof elided · prova elidida)

```lean
theorem extremal (n : ℕ) (s : ℝ) :
    cauda (fun _ : Bits n => 1) s = (2 : ℝ)^n * Real.exp (-s) := …
```

**theorem** `Lens418.tail_bound` (proof elided · prova elidida)

```lean
theorem tail_bound {n : ℕ} (c : Bits n → ℕ) {s : ℝ} (hs : 0 ≤ s) :
    cauda c s ≤ (2 : ℝ)^n * Real.exp (-s) := …
```

**theorem** `Lens418.threshold` (proof elided · prova elidida)

```lean
theorem threshold (n : ℕ) (s : ℝ) :
    (2 : ℝ)^n * Real.exp (-s) ≤ 1/3 ↔ target n ≤ s := …
```

**theorem** `Lens418.universal_threshold` (proof elided · prova elidida)

```lean
theorem universal_threshold (n : ℕ) (s : ℝ) :
    (∀ c : Bits n → ℕ, cauda c s ≤ 1/3) ↔ target n ≤ s := …
```

**theorem** `Lens418.minimum_step` (proof elided · prova elidida)

```lean
theorem minimum_step (n k : ℕ) {β : ℝ} (hβ : 0 < β) (h1 : β < 1) :
    (∀ c : Bits n → ℕ, cauda c ((k : ℝ) * rate β) ≤ 1/3) ↔ firstStep n β ≤ k := …
```

**theorem** `Lens418.affine_sufficient` (proof elided · prova elidida)

```lean
theorem affine_sufficient (n : ℕ) {β : ℝ} (hβ : 0 < β) (h1 : β < 1) :
    firstStep n β ≤ affine n β := …
```

**theorem** `Lens418.deadline_reader` (proof elided · prova elidida)

```lean
theorem deadline_reader {n : ℕ} (φ : CNF n) {β ε z : ℝ} (hβ : 0 < β) (h1 : β < 1)
    {k : ℕ} (hk : firstStep n β ≤ k) (hε : 0 ≤ ε) (he : ε < 1/2)
    (hz : |z - ∑ x : Bits n, (1 - β) ^ (k * custoCNF φ x)| ≤
      ε * ∑ x : Bits n, (1 - β) ^ (k * custoCNF φ x)) :
    (∃ x, custoCNF φ x = 0) ↔ 1 - ε ≤ z := …
```

**theorem** `Lens418.additive_reader` (proof elided · prova elidida)

```lean
theorem additive_reader {n : ℕ} (φ : CNF n) {β z : ℝ} (hβ : 0 < β) (h1 : β < 1)
    {k : ℕ} (hk : firstStep n β ≤ k)
    (hz : |z - ∑ x : Bits n, (1 - β) ^ (k * custoCNF φ x)| < 1/3) :
    (∃ x, custoCNF φ x = 0) ↔ 2/3 ≤ z := …
```

### `TGLExt.Escolha418.Peak` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Escolha418/Peak.lean)

**theorem** `Relay418.branch` (proof elided · prova elidida)

```lean
theorem branch (f : Formula) (i : Nat) (x : Word) (b : Bool) (a : freshRows f)
    (m : model f (put x i b)) : model (retire i f) x := …
```

**theorem** `Relay418.local_exact` (proof elided · prova elidida)

```lean
theorem local_exact (f : Formula) (i : Nat) (x : Word) (a : freshRows f) :
    model (retire i f) x ↔ model f (put x i false) ∨ model f (put x i true) := …
```

**theorem** `Relay418.strict_drop` (proof elided · prova elidida)

```lean
theorem strict_drop (j : Nat) (f : Formula) (a : freshRows f) (h : below (j+1) f) :
    below j (retire j f) := …
```

**def** `Relay418.high`

```lean
def high (n : Nat) : Nat → List Nat
  | 0 => []
  | k+1 => (2*n+k)::high n k
```

**theorem** `Relay418.high_projection` (proof elided · prova elidida)

```lean
theorem high_projection (n k : Nat) (f : Formula) (a : freshRows f)
    (h : below (2*n+k) f) (x : Word) :
    model (finish (high n k) f) x ↔ ∃ y, model f (combine n x y) := …
```

**theorem** `Relay418.large_cut` (proof elided · prova elidida)

```lean
theorem large_cut (n : Nat) :
    2^n ≤ (residual (high n n) (selectors n)).length := …
```

**theorem** `Relay418.pay_at_cut` (proof elided · prova elidida)

```lean
theorem pay_at_cut (s t : List Nat) (f : Formula) :
    (finish s f).length ≤ relogio (drawings (s++t) f) := …
```

**theorem** `Relay418.original_clock_lower` (proof elided · prova elidida)

```lean
theorem original_clock_lower (n : Nat) (t : List Nat) :
    2^n ≤ relogio (drawings (high n n ++ t) (enxuga (selectors n))) := …
```

**theorem** `Relay418.growing_bill` (proof elided · prova elidida)

```lean
theorem growing_bill (n : Nat) :
    unary (selectors n) ≤ 2*n+1+5*n*(2*n+n) ∧
    2^n ≤ relogio (drawings (high n n ++ List.range (2*n)) (enxuga (selectors n))) ∧
    (∀ x, model (selectors n) (combine n x (probe n x)) ↔ accepts n x) := …
```

**def** `Relay418.peaks`

```lean
def peaks (s : List Nat) (f : Formula) :=
  (drawings s (enxuga f)).map List.length
```

**def** `Relay418.concreteOrder`

```lean
def concreteOrder : List Nat := [3,4,6,1,7,0,2,5,8,9]
```

### `TGLExt.Escolha418.RawVolume` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Escolha418/RawVolume.lean)

> Real row multiplicity in the raw maximum-pivot list. The witness is
>     UNSAT, with four distinct non-tautological input clauses. The empty
>     clause already appears at round one. No early exit is assumed here.

**def** `Raw418.family`

```lean
def family (i : ℕ) : Formula := pair ++ [[(i+2,true)],[(i+2,false)]]
```

**theorem** `Raw418.input_size` (proof elided · prova elidida)

```lean
theorem input_size (i : ℕ) : Exist418.unary (family i) = 2*i+16 := …
```

**theorem** `Raw418.encoded_size` (proof elided · prova elidida)

```lean
theorem encoded_size (i : ℕ) : (codificaSoFormula (family i)).length = 2*i+18 := …
```

**theorem** `Raw418.axis_any` (proof elided · prova elidida)

```lean
theorem axis_any (f : Formula) (n : ℕ) (hn : 2 ≤ n) :
    copies f * copies f ≤ copies (resolventes n f) := …
```

**theorem** `Raw418.raw_step` (proof elided · prova elidida)

```lean
theorem raw_step (f : Formula) (k n : ℕ) (hk : 2 ≤ k) (hn : 2 ≤ n) :
    copies f + copies f * copies f ≤ copies (passoK k n f) := …
```

**theorem** `Raw418.positive` (proof elided · prova elidida)

```lean
theorem positive (f : Formula) (h : seed ∈ f) : 1 ≤ copies f := …
```

**theorem** `Raw418.first` (proof elided · prova elidida)

```lean
theorem first (i k n : ℕ) (hk : 2 ≤ k) (hn : i+2 < n) :
    seed ∈ sucK k n 1 (family i) ∧ ([] : Row) ∈ sucK k n 1 (family i) := …
```

**theorem** `Raw418.full_run` (proof elided · prova elidida)

```lean
theorem full_run (i k n t : ℕ) (hk : 2 ≤ k) (hn : i+2 < n) :
    2^(2^t) ≤ copies (sucK k n (t+2) (family i)) := …
```

**theorem** `Raw418.actual_schedule` (proof elided · prova elidida)

> Exactly the width and round count used by Reader418.reader.

```lean
theorem actual_schedule (i : ℕ) :
    let f := …
```

