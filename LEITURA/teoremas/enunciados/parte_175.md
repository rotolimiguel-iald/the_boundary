<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 175 of 180 · parte 175 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_174.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_176.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.PalavraCNF418.Budget` · v419 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Budget.lean)

**theorem** `Word418.mass_cons` (proof elided · prova elidida)

```lean
theorem mass_cons (c : Clause) (f : Formula) : unary (c::f) = 1 + sizeC c + unary f := …
```

**theorem** `Word418.mass_append` (proof elided · prova elidida)

```lean
theorem mass_append (a b : Formula) : unary (a++b) = unary a + unary b := …
```

**theorem** `Word418.charge_once` (proof elided · prova elidida)

```lean
theorem charge_once (i : Nat) (f : Formula) :
    unary (freeAt i f) + unary (wing i false f) + unary (wing i true f) ≤ unary f := …
```

**theorem** `Word418.half` (proof elided · prova elidida)

```lean
theorem half (i : Nat) (f : Formula) :
    unary (freeAt i f) + 2*unary (post i f).tails ≤ unary f := …
```

**theorem** `Word418.shorter` (proof elided · prova elidida)

```lean
theorem shorter (f : Formula) : unary (dedup f) ≤ unary f := …
```

**theorem** `Word418.shrink_clause` (proof elided · prova elidida)

```lean
theorem shrink_clause (c : Clause) : sizeC (dedup c) ≤ sizeC c := …
```

**theorem** `Word418.shrink` (proof elided · prova elidida)

```lean
theorem shrink (f : Formula) : unary (compact f) ≤ unary f := …
```

**def** `Word418.created`

```lean
def created (i : Nat) (f : Formula) :=
  unary (product (wing i false f) (wing i true f))
```

**theorem** `Word418.local_bill` (proof elided · prova elidida)

```lean
theorem local_bill (i : Nat) (f : Formula) :
    2*unary (post i f).tails + unary (advance i f) ≤ unary f + created i f := …
```

**def** `Word418.generated`

```lean
def generated : Nat → Formula → Nat
  | 0, _ => 0
  | k+1, f => created k f + generated k (advance k f)
```

**def** `Word418.stored`

```lean
def stored (rs : List Frame) := (rs.map fun r => unary r.tails).sum
```

**def** `Word418.last`

```lean
def last : Nat → Formula → Formula
  | 0, f => f
  | k+1, f => last k (advance k f)
```

**theorem** `Word418.total_bill` (proof elided · prova elidida)

```lean
theorem total_bill (n : Nat) (f : Formula) :
    2*stored (send n f).2 + unary (last n f) ≤ unary f + generated n f := …
```

**theorem** `Word418.number_length` (proof elided · prova elidida)

```lean
theorem number_length (i : Nat) : (numeral i).length = i+1 := …
```

**theorem** `Word418.clause_length` (proof elided · prova elidida)

```lean
theorem clause_length (c : Clause) : (encList literal c).length ≤ 1+3*sizeC c := …
```

**theorem** `Word418.formula_length` (proof elided · prova elidida)

```lean
theorem formula_length (f : Formula) : (spellF f).length ≤ 1+3*unary f := …
```

**theorem** `Word418.wire_length` (proof elided · prova elidida)

```lean
theorem wire_length (t : List Frame) :
    (encList letter (t.map key)).length ≤ 1 + 3*t.length + 3*stored t := …
```

**theorem** `Word418.packet_bound` (proof elided · prova elidida)

```lean
theorem packet_bound (n : Nat) (f : Formula) :
    2*(packet (send n f)).length + 3*unary (last n f) ≤
      4 + 6*n + 3*(unary f + generated n f) := …
```

### `TGLExt.PalavraCNF418.Check` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Check.lean)

**def** `Word418.options2`

```lean
def options2 : List Bits := [[false,false],[false,true],[true,false],[true,true]]
```

**def** `Word418.oracle2`

```lean
def oracle2 (f : Formula) : Bool := options2.any (checks f)
```

**def** `Word418.exercise`

```lean
def exercise (f : Formula) : Bool :=
  match readPacket (packet (send 2 f)) with
  | some (some w) => (w.length == 2) && checks f w && oracle2 f
  | some none => !oracle2 f
  | none => false
```

**def** `Word418.clauses2`

```lean
def clauses2 : Formula :=
  [[],[(0,true)],[(0,false)],[(1,true)],[(1,false)],[(0,true),(1,true)],
   [(0,true),(1,false)],[(0,false),(1,true)],[(0,false),(1,false)]]
```

**def** `Word418.subsets`

```lean
def subsets : Formula → List Formula
  | [] => [[]]
  | c::f => let a := subsets f; a ++ a.map (c :: ·)
```

**def** `Word418.cases2`

```lean
def cases2 := subsets clauses2
```

### `TGLExt.PalavraCNF418.Choice` · v419 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Choice.lean)

**theorem** `Word418.prefix_bound` (proof elided · prova elidida)

```lean
theorem prefix_bound (f : Formula) (u : Bits) (r : Nat)
    (h : below (u.length+(r+1)) f) (b : Bool) :
    below ((u++[b]).length+r) f := …
```

**theorem** `Word418.meaning` (proof elided · prova elidida)

```lean
theorem meaning (f : Formula) (r : Nat) (u : Bits) (h : below (u.length+r) f) :
    tem f r u ↔ model (traceZero u.length r f).1 (readBits u) := …
```

**theorem** `Word418.reference_exact` (proof elided · prova elidida)

```lean
theorem reference_exact (f : Formula) (r : Nat) (u : Bits) (h : below (u.length+(r+1)) f)
    (t : tem f (r+1) u) :
    bitZero (wing u.length false (traceZero (u.length+1) r f).1) u = referencia f r u := …
```

**theorem** `Word418.same_word` (proof elided · prova elidida)

```lean
theorem same_word (f : Formula) (r : Nat) (u : Bits) (h : below (u.length+r) f)
    (t : tem f r u) :
    raiseZero (traceZero u.length r f).2 u = ergue f r u := …
```

**theorem** `Word418.pr_packet` (proof elided · prova elidida)

```lean
theorem pr_packet (f : Formula) (r : Nat) (u : Bits) (h : below (u.length+r) f) :
    let b := …
```

**theorem** `Word418.tem_all` (proof elided · prova elidida)

```lean
theorem tem_all (f : Formula) : tem f (unary f) [] ↔ finiteSAT f := …
```

**def** `Word418.encodePR`

```lean
def encodePR (f : Formula) := rawZero 0 (unary f) f []
```

**theorem** `Word418.all_pr` (proof elided · prova elidida)

```lean
theorem all_pr (f : Formula) :
    (openZero [] (encodePR f) = some none ↔ ¬ satisfazivel f) ∧
    (satisfazivel f →
      openZero [] (encodePR f) = some (some (ergue f (unary f) [])) ∧
      verificaNaFita f (ergue f (unary f) []) = true) := …
```

**theorem** `Word418.shield_right` (proof elided · prova elidida)

```lean
theorem shield_right (f : Formula) : tem (shield f) (unary f) [true] := …
```

**theorem** `Word418.shield_lives` (proof elided · prova elidida)

```lean
theorem shield_lives (f : Formula) : tem (shield f) (unary f+1) [] := …
```

**theorem** `Word418.shield_left` (proof elided · prova elidida)

```lean
theorem shield_left (f : Formula) : tem (shield f) (unary f) [false] ↔ satisfazivel f := …
```

**theorem** `Word418.tie_is_sat` (proof elided · prova elidida)

```lean
theorem tie_is_sat (f : Formula) :
    (tem (shield f) (unary f) [false] ∧ tem (shield f) (unary f) [true]) ↔
    satisfazivel f := …
```

**theorem** `Word418.first_is_sat` (proof elided · prova elidida)

```lean
theorem first_is_sat (f : Formula) :
    referencia (shield f) (unary f) [] = false ↔ satisfazivel f := …
```

**theorem** `Word418.any_bit_on_tie` (proof elided · prova elidida)

```lean
theorem any_bit_on_tie (f : Formula) (a : satisfazivel f) (b : Bool) :
    tem (shield f) (unary f) [b] := …
```

**def** `Word418.firstBit`

```lean
def firstBit (f : Formula) :=
  bitZero (wing 0 false (traceZero 1 (unary f) (shield f)).1) []
```

**theorem** `Word418.executable_first` (proof elided · prova elidida)

```lean
theorem executable_first (f : Formula) :
    firstBit f = false ↔ satisfazivel f := …
```

**theorem** `Word418.bounded_reduction` (proof elided · prova elidida)

```lean
theorem bounded_reduction (f : Formula) :
    (codificaSoFormula (shield f)).length ≤ 2*(codificaSoFormula f).length ∧
    tem (shield f) (unary f+1) [] ∧
    (firstBit f = false ↔ satisfazivel f) := …
```

**abbrev** `Word418.Policy`

```lean
abbrev Policy := Formula → Nat → Bits → Bool
```

**def** `Word418.keeps`

```lean
def keeps (p : Policy) := ∀ f r u, tem f (r+1) u → tem f r (u ++ [p f r u])
```

**def** `Word418.buildWord`

```lean
def buildWord (p : Policy) (f : Formula) : Nat → Bits → Bits
  | 0,u => u
  | r+1,u => buildWord p f r (u++[p f r u])
```

**theorem** `Word418.must_agree` (proof elided · prova elidida)

```lean
theorem must_agree (p : Policy) (hp : keeps p) (f : Formula) (r : Nat) (u : Bits)
    (t : tem f (r+1) u) (a : ¬ (tem f r (u++[false]) ∧ tem f r (u++[true]))) :
    p f r u = referencia f r u := …
```

**theorem** `Word418.policy_sound` (proof elided · prova elidida)

```lean
theorem policy_sound (p : Policy) (hp : keeps p) (f : Formula) (r : Nat) (u : Bits)
    (t : tem f r u) : verificaNaFita f (buildWord p f r u) = true := …
```

**theorem** `Word418.policy_decides` (proof elided · prova elidida)

```lean
theorem policy_decides (p : Policy) (hp : keeps p) (f : Formula) :
    verificaNaFita f (buildWord p f (unary f) []) = true ↔ satisfazivel f := …
```

### `TGLExt.PalavraCNF418.Delivery` · v419 · 22 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Delivery.lean)

**def** `Word418.dedup`

```lean
def dedup {α : Type} [DecidableEq α] : List α → List α
  | [] => []
  | c::f => if c ∈ f then dedup f else c :: dedup f
```

**theorem** `Word418.occurs` (proof elided · prova elidida)

```lean
theorem occurs {α : Type} [DecidableEq α] (f : List α) (c : α) :
    c ∈ dedup f ↔ c ∈ f := …
```

**def** `Word418.compact`

```lean
def compact (f : Formula) : Formula := dedup (f.map dedup)
```

**def** `Word418.advance`

```lean
def advance (i : Nat) (f : Formula) := compact (image i f)
```

**theorem** `Word418.compact_ok` (proof elided · prova elidida)

```lean
theorem compact_ok (f : Formula) (x : Word) : model (compact f) x ↔ model f x := …
```

**theorem** `Word418.step_ok` (proof elided · prova elidida)

```lean
theorem step_ok (i : Nat) (f : Formula) (x : Word) :
    model (advance i f) x ↔ model f (restore (post i f) x) := …
```

**theorem** `Word418.step_sat` (proof elided · prova elidida)

```lean
theorem step_sat (i : Nat) (f : Formula) : finiteSAT (advance i f) ↔ finiteSAT f := …
```

**def** `Word418.below`

```lean
def below (k : Nat) (f : Formula) := ∀ c ∈ f, ∀ p ∈ c, p.1 < k
```

**theorem** `Word418.descends` (proof elided · prova elidida)

```lean
theorem descends (k : Nat) (f : Formula) (h : below (k+1) f) :
    below k (advance k f) := …
```

**def** `Word418.blank`

```lean
def blank : Word := fun _ => false
```

**theorem** `Word418.end_signal` (proof elided · prova elidida)

```lean
theorem end_signal (f : Formula) (h : below 0 f) :
    valid f blank = true ↔ finiteSAT f := …
```

**def** `Word418.send`

```lean
def send : Nat → Formula → Bool × List Frame
  | 0, f => (valid f blank,[])
  | k+1, f =>
    let t := send k (advance k f)
    (t.1,post k f :: t.2)
```

**def** `Word418.recover`

```lean
def recover : List Frame → Word
  | [] => blank
  | r::rs => restore r (recover rs)
```

**theorem** `Word418.exact_transfer` (proof elided · prova elidida)

```lean
theorem exact_transfer (n : Nat) (f : Formula) :
    (send n f).1 = true ↔ model f (recover (send n f).2) := …
```

**theorem** `Word418.complete` (proof elided · prova elidida)

```lean
theorem complete (n : Nat) (f : Formula) (h : below n f) :
    (send n f).1 = true ↔ finiteSAT f := …
```

**theorem** `Word418.frames` (proof elided · prova elidida)

```lean
theorem frames (n : Nat) (f : Formula) : (send n f).2.length = n := …
```

**def** `Word418.spell`

```lean
def spell (n : Nat) (x : Word) : List Bool := List.ofFn fun i : Fin n => x i.val
```

**def** `Word418.receive`

```lean
def receive (s : Bool × List Frame) : Option (List Bool) :=
  if s.1 then some (spell s.2.length (recover s.2)) else none
```

**def** `Word418.checks`

```lean
def checks (f : Formula) (w : List Bool) :=
  f.all fun c => c.any fun p => w[p.1]? == some p.2
```

**theorem** `Word418.spelling` (proof elided · prova elidida)

```lean
theorem spelling (n : Nat) (f : Formula) (x : Word) (h : below n f) (a : model f x) :
    checks f (spell n x) = true := …
```

**theorem** `Word418.reconstruction` (proof elided · prova elidida)

```lean
theorem reconstruction (n : Nat) (f : Formula) (h : below n f) :
    (receive (send n f) = none ↔ ¬ finiteSAT f) ∧
    (∀ w, receive (send n f) = some w → w.length = n ∧ checks f w = true) := …
```

**theorem** `Word418.all_cnf` (proof elided · prova elidida)

```lean
theorem all_cnf (f : Formula) :
    let p := …
```

### `TGLExt.PalavraCNF418.Forced` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Forced.lean)

**def** `Word418.stopAt`

```lean
def stopAt (n : Nat) : Nat → Formula → Formula
  | 0, f => f
  | k+1, f => stopAt n k (advance (2*n+k) f)
```

**theorem** `Word418.outside` (proof elided · prova elidida)

```lean
theorem outside (n : Nat) (f : Formula) (hf : below (2*n) f) (x y : Word) :
    model f (combine n x y) ↔ model f x := …
```

**theorem** `Word418.shift_bit` (proof elided · prova elidida)

```lean
theorem shift_bit (n k : Nat) (x y : Word) (b : Bool) :
    put (combine n x y) (2*n+k) b = combine n x (put y k b) := …
```

**theorem** `Word418.prefix_projection` (proof elided · prova elidida)

```lean
theorem prefix_projection (n k : Nat) (f : Formula) (h : below (2*n+k) f) (x : Word) :
    model (stopAt n k f) x ↔ ∃ y, model f (combine n x y) := …
```

**theorem** `Word418.legal_selectors` (proof elided · prova elidida)

```lean
theorem legal_selectors (n : Nat) : below (2*n+n) (selectors n) := …
```

**theorem** `Word418.sender_lower` (proof elided · prova elidida)

```lean
theorem sender_lower (n : Nat) : 2^n ≤ (stopAt n n (selectors n)).length := …
```

**theorem** `Word418.spent` (proof elided · prova elidida)

```lean
theorem spent (n k : Nat) (f : Formula) :
    unary (stopAt n k f) ≤ unary f + generated (2*n+k) f := …
```

**theorem** `Word418.one_each` (proof elided · prova elidida)

```lean
theorem one_each (f : Formula) : f.length ≤ unary f := …
```

**theorem** `Word418.forced_bill` (proof elided · prova elidida)

```lean
theorem forced_bill (n : Nat) :
    2^n ≤ unary (selectors n) + generated (2*n+n) (selectors n) := …
```

**theorem** `Word418.cost_by_count` (proof elided · prova elidida)

```lean
theorem cost_by_count (k : Nat) (f : Formula) (h : below k f) :
    unary f ≤ f.length + (f.map List.length).sum * k := …
```

**theorem** `Word418.occurrences` (proof elided · prova elidida)

```lean
theorem occurrences (n : Nat) : ((selectors n).map List.length).sum = 5*n := …
```

**theorem** `Word418.small_source` (proof elided · prova elidida)

```lean
theorem small_source (n : Nat) :
    unary (selectors n) ≤ 2*n+1+5*n*(2*n+n) := …
```

**theorem** `Word418.bill_separation` (proof elided · prova elidida)

```lean
theorem bill_separation (n : Nat) :
    2^n ≤ (2*n+1+5*n*(2*n+n)) + generated (2*n+n) (selectors n) := …
```

### `TGLExt.PalavraCNF418.Lift` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Lift.lean)

**def** `Word418.readBits`

```lean
def readBits (u : Bits) : Word := fun j => u[j]?.getD false
```

**theorem** `Word418.extend` (proof elided · prova elidida)

```lean
theorem extend (u : Bits) (b : Bool) :
    readBits (u++[b]) = put (readBits u) u.length b := …
```

**theorem** `Word418.at_leaf` (proof elided · prova elidida)

```lean
theorem at_leaf (f : Formula) (u : Bits) (h : below u.length f) :
    checks f u = true ↔ model f (readBits u) := …
```

**def** `Word418.traceZero`

```lean
def traceZero : Nat → Nat → Formula → Formula × List Formula
  | _, 0, f => (f,[])
  | k, r+1, f =>
    let t := traceZero (k+1) r f
    (advance k t.1,wing k false t.1 :: t.2)
```

**def** `Word418.bitZero`

```lean
def bitZero (c : Formula) (u : Bits) : Bool := !(valid c (readBits u))
```

**def** `Word418.raiseZero`

```lean
def raiseZero : List Formula → Bits → Bits
  | [], u => u
  | c::s, u => raiseZero s (u++[bitZero c u])
```

**theorem** `Word418.countZero` (proof elided · prova elidida)

```lean
theorem countZero (k r : Nat) (f : Formula) : (traceZero k r f).2.length = r := …
```

**theorem** `Word418.rootZero` (proof elided · prova elidida)

```lean
theorem rootZero (k r : Nat) (f : Formula) :
    (traceZero k (r+1) f).1 = (traceZero k r (advance (k+r) f)).1 := …
```

**theorem** `Word418.same_projection` (proof elided · prova elidida)

```lean
theorem same_projection (k r : Nat) (f : Formula) :
    (traceZero (2*k) r f).1 = stopAt k r f := …
```

**theorem** `Word418.zero_sender_lower` (proof elided · prova elidida)

```lean
theorem zero_sender_lower (n : Nat) : 2^n ≤ (traceZero (2*n) n (selectors n)).1.length := …
```

**def** `Word418.rawZero`

```lean
def rawZero (k r : Nat) (f : Formula) (u : Bits) : Bits :=
  let t := traceZero k r f
  if valid t.1 (readBits u) then true :: encList spellF t.2 else [false]
```

**def** `Word418.openZero`

```lean
def openZero (u : Bits) : Bits → Option (Option Bits)
  | [false] => some none
  | true::s =>
    match listD readF s with
    | some (rows,[]) => some (some (raiseZero rows u))
    | _ => none
  | _ => none
```

**theorem** `Word418.intactZero` (proof elided · prova elidida)

```lean
theorem intactZero (k r : Nat) (f : Formula) (u : Bits) :
    openZero u (rawZero k r f u) =
    some (if valid (traceZero k r f).1 (readBits u)
      then some (raiseZero (traceZero k r f).2 u) else none) := …
```

### `TGLExt.PalavraCNF418.MessageBound` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/MessageBound.lean)

**theorem** `Reference418.pr_witness` (proof elided · prova elidida)

```lean
theorem pr_witness (z w : Bits n) :
    verificaNaFita (units z) (List.ofFn w) = true ↔ w = z := …
```

**theorem** `Reference418.pr_decision` (proof elided · prova elidida)

```lean
theorem pr_decision (z : Bits n) : decideSAT (units z) = true := …
```

**theorem** `Reference418.same_input_length` (proof elided · prova elidida)

```lean
theorem same_input_length (z w : Bits n) :
    (codificaSoFormula (units z)).length = (codificaSoFormula (units w)).length := …
```

**theorem** `Reference418.alphabet_bound` (proof elided · prova elidida)

```lean
theorem alphabet_bound {S : Type} [Fintype S]
    {send : Formula → S} {decode : S → Bits n} (h : recovers send decode) :
    2^n ≤ Fintype.card S := …
```

**theorem** `Reference418.exponent_bound` (proof elided · prova elidida)

```lean
theorem exponent_bound {m : Nat} (h : 2^n ≤ 2^m) : n ≤ m := …
```

**theorem** `Reference418.short_signal_impossible` (proof elided · prova elidida)

```lean
theorem short_signal_impossible {send : Formula → Bits b}
    {decode : Bits b → Bits n} (h : recovers send decode) : n ≤ b := …
```

**theorem** `Reference418.exact_minimum` (proof elided · prova elidida)

```lean
theorem exact_minimum (n : Nat) :
    (∃ (send : Formula → Bits n) (decode : Bits n → Bits n), recovers send decode) ∧
    ∀ (b : Nat) (send : Formula → Bits b) (decode : Bits b → Bits n),
      recovers send decode → n ≤ b := …
```

**theorem** `Reference418.reference_budget` (proof elided · prova elidida)

```lean
theorem reference_budget {send : Formula → Bits b} {side : Formula → Bits r}
    {decode : Bits b → Bits r → Bits n}
    (h : ∀ z : Bits n, valid (units z) (decode (send (units z)) (side (units z)))) :
    n ≤ b + r := …
```

**theorem** `Reference418.existence_is_free` (proof elided · prova elidida)

```lean
theorem existence_is_free {send : Formula → Bits b}
    {decode : Bits b → Bool → Bits n}
    (h : ∀ z : Bits n, valid (units z) (decode (send (units z)) (answer (units z)))) :
    n ≤ b := …
```

### `TGLExt.PalavraCNF418.Pieces` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Pieces.lean)

**def** `Reference418.headPart`

```lean
def headPart (b r : Nat) (x : Bits (b+r)) : Bits b :=
  fun i => x ⟨i.val, by omega⟩
```

**def** `Reference418.tailPart`

```lean
def tailPart (b r : Nat) (x : Bits (b+r)) : Bits r :=
  fun i => x ⟨b+i.val, by omega⟩
```

**def** `Reference418.joinParts`

```lean
def joinParts {b r : Nat} (u : Bits b) (v : Bits r) : Bits (b+r) :=
  fun i => if h : i.val < b then u ⟨i.val,h⟩ else v ⟨i.val-b, by omega⟩
```

**theorem** `Reference418.reassemble` (proof elided · prova elidida)

```lean
theorem reassemble (b r : Nat) (x : Bits (b+r)) :
    joinParts (headPart b r x) (tailPart b r x) = x := …
```

**theorem** `Reference418.split_suffices` (proof elided · prova elidida)

```lean
theorem split_suffices (b r : Nat) :
    ∃ (send : Formula → Bits b) (side : Formula → Bits r)
      (decode : Bits b → Bits r → Bits (b+r)),
      ∀ z : Bits (b+r), valid (units z) (decode (send (units z)) (side (units z))) := …
```

### `TGLExt.PalavraCNF418.Post` · v419 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Post.lean)

**def** `Word418.valid`

```lean
def valid (f : Formula) (x : Word) := f.all (litOK x)
```

**theorem** `Word418.valid_iff` (proof elided · prova elidida)

```lean
theorem valid_iff (f : Formula) (x : Word) : valid f x = true ↔ model f x := …
```

**def** `Word418.freeAt`

```lean
def freeAt (i : Nat) (f : Formula) :=
  f.filter fun c => !(hit i false c || hit i true c)
```

**def** `Word418.wing`

```lean
def wing (i : Nat) (b : Bool) (f : Formula) :=
  (f.filter fun c => !(hit i b c) && hit i (!b) c).map (cut [i])
```

**theorem** `Word418.free_literal` (proof elided · prova elidida)

```lean
theorem free_literal (i : Nat) (c : Clause)
    (a : hit i false c = false) (b : hit i true c = false) :
    cut [i] c = c := …
```

**theorem** `Word418.split_at` (proof elided · prova elidida)

```lean
theorem split_at (i : Nat) (b : Bool) (f : Formula) (x : Word) :
    model f (put x i b) ↔ model (freeAt i f) x ∧ model (wing i b f) x := …
```

**def** `Word418.product`

```lean
def product (a b : Formula) : Formula :=
  a.flatMap fun c => b.map fun d => c ++ d
```

**theorem** `Word418.product_ok` (proof elided · prova elidida)

```lean
theorem product_ok (a b : Formula) (x : Word) :
    model (product a b) x ↔ model a x ∨ model b x := …
```

**def** `Word418.image`

```lean
def image (i : Nat) (f : Formula) :=
  freeAt i f ++ product (wing i false f) (wing i true f)
```

**theorem** `Word418.image_ok` (proof elided · prova elidida)

```lean
theorem image_ok (i : Nat) (f : Formula) (x : Word) :
    model (image i f) x ↔ model f (put x i false) ∨ model f (put x i true) := …
```

**structure** `Word418.Frame`

```lean
structure Frame where
  pivot : Nat
  preferred : Bool
  tails : Formula
```

**def** `Word418.atBit`

```lean
def atBit (i : Nat) (b : Bool) (f : Formula) : Frame := ⟨i,b,wing i b f⟩
```

**def** `Word418.pick`

```lean
def pick (i : Nat) (f : Formula) := decide (unary (wing i true f) < unary (wing i false f))
```

**def** `Word418.post`

```lean
def post (i : Nat) (f : Formula) := atBit i (pick i f) f
```

**def** `Word418.restore`

```lean
def restore (r : Frame) (x : Word) : Word :=
  put x r.pivot (if valid r.tails x then r.preferred else !r.preferred)
```

**theorem** `Word418.restore_any` (proof elided · prova elidida)

```lean
theorem restore_any (i : Nat) (b : Bool) (f : Formula) (x : Word) :
    model (image i f) x ↔ model f (restore (atBit i b f) x) := …
```

**theorem** `Word418.transfer` (proof elided · prova elidida)

```lean
theorem transfer (i : Nat) (f : Formula) (x : Word) :
    model (image i f) x ↔ model f (restore (post i f) x) := …
```

### `TGLExt.PalavraCNF418.Priority` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Priority.lean)

**def** `Word418.trial`

```lean
def trial (f : Formula) := openZero [] (rawZero 0 2 f [])
```

**def** `Word418.ordered`

```lean
def ordered (f : Formula) := options2.find? (checks f)
```

**def** `Word418.twoAnswers`

```lean
def twoAnswers : Formula := [[(1,true),(0,false)]]
```

**theorem** `Word418.two_priorities` (proof elided · prova elidida)

```lean
theorem two_priorities :
    readPacket (packet (send 2 twoAnswers)) = some (some [false,true]) ∧
    trial twoAnswers = some (some [false,false]) ∧
    checks twoAnswers [false,true] = true ∧ checks twoAnswers [false,false] = true := …
```

### `TGLExt.PalavraCNF418.Reference` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Reference.lean)

**abbrev** `Reference418.Bits`

```lean
abbrev Bits (n : Nat) := Fin n → Bool
```

**def** `Reference418.units`

```lean
def units {n : Nat} (z : Bits n) : Formula :=
  List.ofFn (fun i : Fin n => [(i.val, z i)])
```

**def** `Reference418.valid`

```lean
def valid {n : Nat} (f : Formula) (w : Bits n) : Prop :=
  (f.all fun c => c.any fun p => (List.ofFn w)[p.1]? == some p.2) = true
```

**def** `Reference418.signs`

```lean
def signs (n : Nat) (f : Formula) : Bits n := fun i =>
  match f[i.val]? with
  | some ((_, b) :: _) => b
  | _ => false
```

**theorem** `Reference418.shape` (proof elided · prova elidida)

```lean
theorem shape (z : Bits n) :
    (units z).length = n ∧ ∀ c ∈ units z, c.length = 1 := …
```

**theorem** `Reference418.unique` (proof elided · prova elidida)

```lean
theorem unique (z w : Bits n) : valid (units z) w ↔ w = z := …
```

**theorem** `Reference418.exists_bit` (proof elided · prova elidida)

```lean
theorem exists_bit (z : Bits n) : answer (units z) = true := …
```

**theorem** `Reference418.exact_read` (proof elided · prova elidida)

```lean
theorem exact_read (z : Bits n) : signs n (units z) = z := …
```

**theorem** `Reference418.formula_as_reference` (proof elided · prova elidida)

```lean
theorem formula_as_reference (z : Bits n) :
    valid (units z) (signs n (units z)) := …
```

**def** `Reference418.recovers`

```lean
def recovers {S : Type} (send : Formula → S) (decode : S → Bits n) : Prop :=
  ∀ z : Bits n, valid (units z) (decode (send (units z)))
```

**theorem** `Reference418.separate` (proof elided · prova elidida)

```lean
theorem separate {S : Type} {send : Formula → S} {decode : S → Bits n}
    (h : recovers send decode) (z w : Bits n)
    (he : send (units z) = send (units w)) : z = w := …
```

**theorem** `Reference418.no_existence_decoder` (proof elided · prova elidida)

```lean
theorem no_existence_decoder (hn : 0 < n) (decode : Bool → Bits n) :
    ¬ recovers answer decode := …
```

**theorem** `Reference418.signs_suffice` (proof elided · prova elidida)

```lean
theorem signs_suffice (n : Nat) : recovers (signs n) (id : Bits n → Bits n) := …
```

**theorem** `Reference418.no_message_with_reference` (proof elided · prova elidida)

```lean
theorem no_message_with_reference (n : Nat) :
    ∃ decode : Formula → Bits 0 → Bits n,
      ∀ (z : Bits n) (empty : Bits 0), valid (units z) (decode (units z) empty) := …
```

### `TGLExt.PalavraCNF418.Selectors` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Selectors.lean)

**def** `Word418.selectors`

```lean
def selectors (n : Nat) : Formula :=
  (List.ofFn fun i : Fin n => (2*n+i.val,true)) ::
  ((List.ofFn fun i : Fin n => [(2*n+i.val,false),(i.val,true)]) ++
   (List.ofFn fun i : Fin n => [(2*n+i.val,false),(n+i.val,true)]))
```

**def** `Word418.combine`

```lean
def combine (n : Nat) (x y : Word) : Word :=
  fun j => if j < 2*n then x j else y (j-2*n)
```

**def** `Word418.probe`

```lean
def probe (n : Nat) (x : Word) (j : Nat) := x j && x (n+j)
```

**def** `Word418.accepts`

```lean
def accepts (n : Nat) (x : Word) := ∃ i : Fin n, probe n x i.val = true
```

**theorem** `Word418.input_size` (proof elided · prova elidida)

```lean
theorem input_size (n : Nat) : (selectors n).length = 2*n+1 := …
```

**theorem** `Word418.selector_semantics` (proof elided · prova elidida)

```lean
theorem selector_semantics (n : Nat) (x y : Word) :
    model (selectors n) (combine n x y) ↔
    (∃ i : Fin n, y i.val = true) ∧
    (∀ i : Fin n, y i.val = true → x i.val = true) ∧
    (∀ i : Fin n, y i.val = true → x (n+i.val) = true) := …
```

**theorem** `Word418.restore_selectors` (proof elided · prova elidida)

```lean
theorem restore_selectors (n : Nat) (x : Word) :
    model (selectors n) (combine n x (probe n x)) ↔ accepts n x := …
```

**theorem** `Word418.exact_projection` (proof elided · prova elidida)

```lean
theorem exact_projection (n : Nat) (x : Word) :
    (∃ y, model (selectors n) (combine n x y)) ↔ accepts n x := …
```

**def** `Word418.blocker`

```lean
def blocker {n : Nat} (z : Fin n → Bool) : Word := fun j =>
  if h : j < n then z ⟨j,h⟩
  else if t : j-n < n then !(z ⟨j-n,t⟩) else false
```

**def** `Word418.unionAt`

```lean
def unionAt (x y : Word) : Word := fun j => x j || y j
```

**theorem** `Word418.blocked` (proof elided · prova elidida)

```lean
theorem blocked {n : Nat} (z : Fin n → Bool) (i : Fin n) :
    blocker z i.val = z i ∧ blocker z (n+i.val) = !z i := …
```

**theorem** `Word418.rejects` (proof elided · prova elidida)

```lean
theorem rejects {n : Nat} (z : Fin n → Bool) : ¬ accepts n (blocker z) := …
```

**theorem** `Word418.union_separates` (proof elided · prova elidida)

```lean
theorem union_separates {n : Nat} (z w : Fin n → Bool)
    (h : ¬ accepts n (unionAt (blocker z) (blocker w))) : z = w := …
```

**theorem** `Word418.same_rejection` (proof elided · prova elidida)

```lean
theorem same_rejection (x y : Word) (c : Clause)
    (a : litOK x c ≠ true) (b : litOK y c ≠ true) :
    litOK (unionAt x y) c ≠ true := …
```

**theorem** `Word418.projection_lower` (proof elided · prova elidida)

```lean
theorem projection_lower (n : Nat) (f : Formula)
    (hf : ∀ x, model f x ↔ ∃ y, model (selectors n) (combine n x y)) :
    2^n ≤ f.length := …
```

### `TGLExt.PalavraCNF418.Shield` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Shield.lean)

**def** `Word418.suffixLit`

```lean
def suffixLit (p : Nat × Bool) := (p.1 + 1,p.2)
```

**def** `Word418.shield`

```lean
def shield (f : Formula) : Formula := f.map fun c => (0,true) :: c.map suffixLit
```

**theorem** `Word418.weight_shift` (proof elided · prova elidida)

```lean
theorem weight_shift (c : Clause) :
    sizeC (c.map suffixLit) = sizeC c + c.length := …
```

**theorem** `Word418.weight_shield` (proof elided · prova elidida)

```lean
theorem weight_shield (f : Formula) :
    unary (shield f) = unary f + (f.map List.length).sum + f.length := …
```

**theorem** `Word418.twice_input` (proof elided · prova elidida)

```lean
theorem twice_input (f : Formula) : unary (shield f) ≤ 2*unary f := …
```

**theorem** `Word418.shield_depth` (proof elided · prova elidida)

```lean
theorem shield_depth (f : Formula) : below (unary f + 1) (shield f) := …
```

**theorem** `Word418.easy` (proof elided · prova elidida)

```lean
theorem easy (f : Formula) (w : Bits) : checks (shield f) (true::w) = true := …
```

**theorem** `Word418.hard` (proof elided · prova elidida)

```lean
theorem hard (f : Formula) (w : Bits) :
    checks (shield f) (false::w) = true ↔ checks f w = true := …
```

### `TGLExt.PalavraCNF418.StarBridge` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/StarBridge.lean)

> Relate the H4 gate to the two cofactor answers of ClockStar and to the
>     distinct complementary-witness evaluation of the literal star.

**theorem** `Hilbert418.odd_is_xor` (proof elided · prova elidida)

```lean
theorem odd_is_xor (a b : Bool) : oddBit a b = xor a b := …
```

**theorem** `Hilbert418.joint_as_inner` (proof elided · prova elidida)

```lean
theorem joint_as_inner (a b : Bool) :
    ⟪gate (ket (a,b)),ket (true,false)⟫_ℂ =
      if joint (encode a b) then (1 : ℂ) else 0 := …
```

**theorem** `Hilbert418.both_channels` (proof elided · prova elidida)

```lean
theorem both_channels (a b : Bool) :
    gate (ket (a,b)) = ket (a,oddBit a b) ∧
    gate (ket (a,oddBit a b)) = ket (a,b) ∧
    commonBit a b = joint (encode a b) ∧
    (commonBit a b || oddBit a b) = (a || b) := …
```

**def** `Hilbert418.pairState`

```lean
def pairState (i : Nat) (f : Exist418.Formula) : H4 :=
  ket (face i f false,face i f true)
```

**def** `Hilbert418.difference`

```lean
def difference (i : Nat) (f : Exist418.Formula) : Bool :=
  oddBit (face i f false) (face i f true)
```

**theorem** `Hilbert418.cofactor_bridge` (proof elided · prova elidida)

```lean
theorem cofactor_bridge (i : Nat) (f : Exist418.Formula) :
    gate (pairState i f) = ket (face i f false,difference i f) ∧
    gate (ket (face i f false,difference i f)) = pairState i f ∧
    readName f = (face i f false || difference i f) ∧
    (readName f = joint (encode (face i f false) (face i f true)) ↔
      difference i f = false) := …
```

**theorem** `Hilbert418.matched_state` (proof elided · prova elidida)

```lean
theorem matched_state (i : Nat) (f : Exist418.Formula) (h : matchPair i f) :
    gate (pairState i f) = ket (readName f,false) := …
```

**theorem** `Hilbert418.difference_no_reader` (proof elided · prova elidida)

> The two concrete formulas without clauses and with one empty clause
>     have equal difference but opposite answers.

```lean
theorem difference_no_reader (i : Nat) (d : Bool → Bool) :
    ¬ (∀ f : Exist418.Formula, d (difference i f) = readName f) := …
```

**theorem** `Hilbert418.star_as_inner` (proof elided · prova elidida)

> For the star evaluated at complementary tapes, the unique marked
>     slot becomes the (true,false) coordinate after the same gate.

```lean
theorem star_as_inner (f : StarLift418.Formula) (w : List Bool) :
    ⟪gate (ket (verificaNaFita f w,verificaNaFita f (w.map not))),
      ket (true,false)⟫_ℂ =
      if verificaNaFita (estrela f) w then (1 : ℂ) else 0 := …
```

### `TGLExt.PalavraCNF418.UnitaryPair` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/UnitaryPair.lean)

> The reversible difference of two already available Booleans on the
>     four-dimensional space of the PR. No circuit or physical dynamics assumed.

**abbrev** `Hilbert418.Pair`

```lean
abbrev Pair := Bool × Bool
```

**def** `Hilbert418.recode`

```lean
def recode (p : Pair) : Pair := (p.1, xor p.1 p.2)
```

**theorem** `Hilbert418.twice` (proof elided · prova elidida)

```lean
theorem twice : Function.Involutive recode := …
```

**def** `Hilbert418.perm`

```lean
def perm : Equiv.Perm Pair := ⟨recode,recode,twice,twice⟩
```

**def** `Hilbert418.gate`

```lean
def gate : H4 ≃ₗᵢ[ℂ] H4 :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ perm
```

**theorem** `Hilbert418.on_kets` (proof elided · prova elidida)

```lean
theorem on_kets (a b : Bool) :
    gate (ket (a,b)) = ket (a,xor a b) := …
```

**theorem** `Hilbert418.inverse` (proof elided · prova elidida)

```lean
theorem inverse : gate.symm = gate := …
```

**theorem** `Hilbert418.restores` (proof elided · prova elidida)

```lean
theorem restores (x : H4) : gate (gate x) = x := …
```

**theorem** `Hilbert418.preserves_inner` (proof elided · prova elidida)

```lean
theorem preserves_inner (x y : H4) :
    ⟪gate x,gate y⟫_ℂ = ⟪x,y⟫_ℂ := …
```

**theorem** `Hilbert418.unitary_matrix` (proof elided · prova elidida)

```lean
theorem unitary_matrix (basis : OrthonormalBasis Pair ℂ H4) :
    gate.toMatrix basis.toBasis basis.toBasis ∈ Matrix.unitaryGroup Pair ℂ := …
```

**theorem** `Hilbert418.recoded_orthonormal` (proof elided · prova elidida)

```lean
theorem recoded_orthonormal : Orthonormal ℂ (fun p => ket (recode p)) := …
```

**theorem** `Hilbert418.xor_collision` (proof elided · prova elidida)

```lean
theorem xor_collision :
    (recode (false,false)).2 = (recode (true,true)).2 ∧
    ⟪gate (ket (false,false)),gate (ket (true,true))⟫_ℂ = 0 := …
```

**theorem** `Hilbert418.xor_no_decoder` (proof elided · prova elidida)

```lean
theorem xor_no_decoder (d : Bool → H4) :
    ¬ (∀ a b, d (xor a b) = ket (a,b)) := …
```

**theorem** `Hilbert418.answer_with_reference` (proof elided · prova elidida)

```lean
theorem answer_with_reference (a b : Bool) :
    (a || xor a b) = (a || b) := …
```

**theorem** `Hilbert418.xor_no_answer` (proof elided · prova elidida)

```lean
theorem xor_no_answer (d : Bool → Bool) :
    ¬ (∀ a b, d (xor a b) = (a || b)) := …
```

### `TGLExt.PalavraCNF418.Wire` · v419 · 28 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PalavraCNF418/Wire.lean)

**abbrev** `Word418.Bits`

```lean
abbrev Bits := List Bool
```

**abbrev** `Word418.Decoder`

```lean
abbrev Decoder (α : Type) := Bits → Option (α × Bits)
```

**def** `Word418.roundtrip`

```lean
def roundtrip {α : Type} (e : α → Bits) (d : Decoder α) :=
  ∀ x t, d (e x ++ t) = some (x,t)
```

**def** `Word418.numeral`

```lean
def numeral : Nat → Bits
  | 0 => [false]
  | i+1 => true :: numeral i
```

**def** `Word418.number`

```lean
def number : Decoder Nat
  | [] => none
  | false::t => some (0,t)
  | true::t => (number t).map (fun p => (p.1+1,p.2))
```

**theorem** `Word418.number_ok` (proof elided · prova elidida)

```lean
theorem number_ok : roundtrip numeral number := …
```

**def** `Word418.encList`

```lean
def encList {α : Type} (e : α → Bits) : List α → Bits
  | [] => [false]
  | x::l => true :: (e x ++ encList e l)
```

**def** `Word418.parse`

```lean
def parse {α : Type} (d : Decoder α) : Nat → Decoder (List α)
  | 0, _ => none
  | _+1, [] => none
  | _+1, false::t => some ([],t)
  | n+1, true::t => do
    let (x,u) ← d t
    let (xs,r) ← parse d n u
    return (x::xs,r)
```

**def** `Word418.listD`

```lean
def listD {α : Type} (d : Decoder α) : Decoder (List α) := fun t => parse d t.length t
```

**theorem** `Word418.parse_ok` (proof elided · prova elidida)

```lean
theorem parse_ok {α : Type} {e : α → Bits} {d : Decoder α} (a : roundtrip e d)
    (l : List α) (t : Bits) (n : Nat) (h : l.length < n) :
    parse d n (encList e l ++ t) = some (l,t) := …
```

**theorem** `Word418.list_ok` (proof elided · prova elidida)

```lean
theorem list_ok {α : Type} {e : α → Bits} {d : Decoder α} (a : roundtrip e d) :
    roundtrip (encList e) (listD d) := …
```

**def** `Word418.literal`

```lean
def literal (p : Nat × Bool) : Bits := p.2 :: numeral p.1
```

**def** `Word418.literalD`

```lean
def literalD : Decoder (Nat × Bool)
  | [] => none
  | b::t => (number t).map fun p => ((p.1,b),p.2)
```

**theorem** `Word418.literal_ok` (proof elided · prova elidida)

```lean
theorem literal_ok : roundtrip literal literalD := …
```

**def** `Word418.spellF`

```lean
def spellF : Formula → Bits := encList (encList literal)
```

**def** `Word418.readF`

```lean
def readF : Decoder Formula := listD (listD literalD)
```

**theorem** `Word418.f_ok` (proof elided · prova elidida)

```lean
theorem f_ok : roundtrip spellF readF := …
```

**abbrev** `Word418.Record`

```lean
abbrev Record := Bool × Formula
```

**def** `Word418.key`

```lean
def key (r : Frame) : Record := (r.preferred,r.tails)
```

**def** `Word418.letter`

```lean
def letter (p : Record) := p.1 :: spellF p.2
```

**def** `Word418.letterD`

```lean
def letterD : Decoder Record
  | [] => none
  | b::t => (readF t).map fun p => ((b,p.1),p.2)
```

**theorem** `Word418.letter_ok` (proof elided · prova elidida)

```lean
theorem letter_ok : roundtrip letter letterD := …
```

**def** `Word418.reindex`

```lean
def reindex : List Record → List Frame
  | [] => []
  | (b,f)::t => ⟨t.length,b,f⟩ :: reindex t
```

**theorem** `Word418.recover_posts` (proof elided · prova elidida)

```lean
theorem recover_posts (n : Nat) (f : Formula) :
    reindex ((send n f).2.map key) = (send n f).2 := …
```

**def** `Word418.packet`

```lean
def packet (p : Bool × List Frame) : Bits :=
  if p.1 then true :: encList letter (p.2.map key) else [false]
```

**def** `Word418.readPacket`

```lean
def readPacket : Bits → Option (Option Bits)
  | [false] => some none
  | true::t =>
    match listD letterD t with
    | some (rs,[]) => some (receive (true,reindex rs))
    | _ => none
  | _ => none
```

**theorem** `Word418.wire_ok` (proof elided · prova elidida)

```lean
theorem wire_ok (n : Nat) (f : Formula) :
    readPacket (packet (send n f)) = some (receive (send n f)) := …
```

**theorem** `Word418.verified` (proof elided · prova elidida)

```lean
theorem verified (f : Formula) :
    let t := …
```

### `TGLExt.Pareamento418.AllCuts` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/AllCuts.lean)

**theorem** `Pair418.lock_mass` (proof elided · prova elidida)

```lean
theorem lock_mass (n i : ℕ) (hi : i < n) :
    mass (lockPair n i) ≤ 2*(n*n+4*n+4) := …
```

**def** `Pair418.envelope`

```lean
def envelope (n : ℕ) := n*n*(2*(n*n+4*n+4))+2+n*(2*(n*n+4*n+4))
```

**theorem** `Pair418.protected_size` (proof elided · prova elidida)

```lean
theorem protected_size (n : ℕ) : size (protectedNet n) ≤ envelope n := …
```

**theorem** `Pair418.every_order` (proof elided · prova elidida)

```lean
theorem every_order (t : ℕ) (ht : 0 < t) (e : ℕ ≃ ℕ) :
    let f := …
```

**theorem** `Pair418.pr_wall` (proof elided · prova elidida)

```lean
theorem pr_wall (t : ℕ) (ht : 0 < t) (n : ℕ) :
    ParedeEmTodaOrdem n (protectedNet (2*t)) (2^t) := …
```

**def** `Pair418.polySize`

```lean
noncomputable def polySize : Polynomial ℕ :=
  let n := C 2*X
  n*n*(C 2*(n*n+C 4*n+C 4))+C 2+n*(C 2*(n*n+C 4*n+C 4))
```

**theorem** `Pair418.poly_size_eval` (proof elided · prova elidida)

```lean
theorem poly_size_eval (t : ℕ) : polySize.eval t = envelope (2*t) := …
```

**theorem** `Pair418.monotone_cost` (proof elided · prova elidida)

```lean
theorem monotone_cost (p : Polynomial ℕ) (i j : ℕ) (le : i ≤ j) :
    p.eval i ≤ p.eval j := …
```

**theorem** `Pair418.exceeds` (proof elided · prova elidida)

```lean
theorem exceeds (p : Polynomial ℕ) :
    ∃ t : ℕ, 0 < t ∧ p.eval (size (protectedNet (2*t))) < 2^t := …
```

**theorem** `Pair418.no_order` (proof elided · prova elidida)

```lean
theorem no_order : ¬ AlvoEmAlgumaOrdem := …
```

**theorem** `Pair418.clock_obstruction` (proof elided · prova elidida)

```lean
theorem clock_obstruction (p : Polynomial ℕ) :
    ∃ g : Fm, ∀ e : ℕ ≃ ℕ, let f := …
```

### `TGLExt.Pareamento418.Compare` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Compare.lean)

**theorem** `Pair418.pr_cut` (proof elided · prova elidida)

```lean
theorem pr_cut (f : Fm) (n : ℕ) (limit : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    corteNaFita f n = if decideSAT f then n else hit f := …
```

**theorem** `Pair418.both_cuts` (proof elided · prova elidida)

```lean
theorem both_cuts (f : Fm) (n : ℕ) (limit : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    hit f ≤ corteNaFita f n ∧
    (readLive (runLive f (hit f)) = some false ↔ PontoDeContradicao f (corteNaFita f n)) := …
```

**theorem** `Pair418.four_readings` (proof elided · prova elidida)

```lean
theorem four_readings (f : Fm) (k K : ℕ) {β δ : ℝ}
    (h0 : 0 < β) (hh : β ≤ 1/2) (hd : 0 < δ)
    (paid : (2:ℝ)^(nomesDaFita f) * (1-β)^K ≤ β/2) :
    let φ := …
```

### `TGLExt.Pareamento418.DigitalGuard` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/DigitalGuard.lean)

**def** `Pair418.digital`

```lean
def digital (n k D B A : ℕ) : Option Bool :=
  if D < A+B then some true
  else if 2^n*A^(k+1) < D^(k+1) then some false else none
```

**theorem** `Pair418.cross_power` (proof elided · prova elidida)

```lean
theorem cross_power (n k D A : ℕ) (hd : 0 < D) :
    2^n*A^(k+1) < D^(k+1) ↔ (2:ℝ)^n * ((A:ℝ)/D)^(k+1) < 1 := …
```

**theorem** `Pair418.grid_cut` (proof elided · prova elidida)

```lean
theorem grid_cut (D B A : ℕ) (hd : 0 < D) :
    D < A+B ↔ 1-(B:ℝ)/D < (A:ℝ)/D := …
```

**theorem** `Pair418.digital_correct` (proof elided · prova elidida)

```lean
theorem digital_correct {n : ℕ} (φ : CNF n) (β : ℝ) (h0 : 0 < β) (h1 : β < 1)
    (k D B A : ℕ) (hd : 0 < D) (gap : (B:ℝ)/D ≤ β/2)
    (lo : razao φ (1-β) k ≤ (A:ℝ)/D)
    (hi : (A:ℝ)/D ≤ razao φ (1-β) k + β/2)
    (b : Bool) (ans : digital n k D B A = some b) : b = true ↔ SAT φ := …
```

**theorem** `Pair418.digital_stops` (proof elided · prova elidida)

```lean
theorem digital_stops (n k D B A : ℕ) (hb : 0 < B) (hd : B < D)
    (hk : (n:ℝ)*Real.log 2 < ((k:ℝ)+1)*((B:ℝ)/D)) :
    digital n k D B A ≠ none := …
```

**theorem** `Pair418.register_limit` (proof elided · prova elidida)

```lean
theorem register_limit (n k D B A w : ℕ) (dw : D ≤ 2^w) (test : ¬ D < A+B) :
    2^n*A^(k+1) ≤ 2^(n+w*(k+1)) ∧ D^(k+1) ≤ 2^(w*(k+1)) := …
```

**theorem** `Pair418.quantize` (proof elided · prova elidida)

```lean
theorem quantize (r z β : ℝ) (pos : 0 < r) (D : ℕ) (hd : 0 < D)
    (step : 1/(D:ℝ) ≤ β/4) (hz : |z-r| < β/8) :
    let a := …
```

### `TGLExt.Pareamento418.Integrated` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Integrated.lean)

**theorem** `Pair418.integer_ceiling` (proof elided · prova elidida)

```lean
theorem integer_ceiling (n D B : ℕ) (hb : 0 < B) (hd : B < D) (A : ℕ) :
    digital n (n*D) D B A ≠ none := …
```

**theorem** `Pair418.one_index` (proof elided · prova elidida)

```lean
theorem one_index {n : ℕ} (φ : CNF n) (β : ℝ) (h0 : 0 < β) (h1 : β < 1)
    (D B A : ℕ) (hb : 0 < B) (hd : B < D) (gap : (B:ℝ)/D ≤ β/2)
    (lo : razao φ (1-β) (n*D) ≤ (A:ℝ)/D)
    (hi : (A:ℝ)/D ≤ razao φ (1-β) (n*D) + β/2) :
    SAT φ ↔ D < A+B := …
```

**theorem** `Pair418.pairing_clock` (proof elided · prova elidida)

```lean
theorem pairing_clock (f : FormulaCrua) {β δ : ℝ}
    (h0 : 0 < β) (hh : β ≤ 1/2) (hdlt : 0 < δ)
    (D B : ℕ) (hb : 0 < B) (hd : B < D) (gap : (B:ℝ)/D ≤ β/2)
    (A : ℕ → ℕ)
    (cal : ∀ k ≤ nomesDaFita f * D, let r := razao (paraCNF f) (1-β) k
      r ≤ (A k:ℝ)/D ∧ (A k:ℝ)/D ≤ r + β/2) :
    let n := …
```

### `TGLExt.Pareamento418.Network` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Network.lean)

**def** `Pair418.tag`

```lean
def tag (n i j : ℕ) := n + i*n+j
```

**def** `Pair418.edge`

```lean
def edge (n i j : ℕ) : Fm :=
  [[(tag n i j,true),(i,true),(j,false)],[(tag n i j,true),(i,false),(j,true)]]
```

**def** `Pair418.network`

```lean
def network (n : ℕ) : Fm :=
  (List.range n).flatMap fun i => (List.range n).flatMap fun j => edge n i j
```

### `TGLExt.Pareamento418.Pairing` · v419 · 46 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Pairing.lean)

> Bound the encoded input length by charging both clauses of every ordered pair.

**theorem** `Pair418.range_mass` (proof elided · prova elidida)

```lean
theorem range_mass (n budget : ℕ) (f : ℕ → Fm)
    (h : ∀ i, i < n → mass (f i) ≤ budget) :
    mass ((List.range n).flatMap f) ≤ n * budget := …
```

**theorem** `Pair418.edge_mass` (proof elided · prova elidida)

```lean
theorem edge_mass (n i j : ℕ) (hi : i < n) (hj : j < n) :
    mass (edge n i j) ≤ 2 * (n*n + 4*n + 4) := …
```

**theorem** `Pair418.network_bound` (proof elided · prova elidida)

```lean
theorem network_bound (n : ℕ) :
    PaidCut418.size (network n) ≤ n*n*(2*(n*n + 4*n + 4)) + 2 := …
```

**def** `Pair418.lockPair`

```lean
def lockPair (n i : ℕ) : Fm :=
  [[(i,true),(tag n i i,false)],[(i,false),(tag n i i,true)]]
```

**def** `Pair418.protectedNet`

```lean
def protectedNet (n : ℕ) : Fm :=
  network n ++ (List.range n).flatMap (lockPair n)
```

**def** `Pair418.liveEdge`

```lean
def liveEdge (e : ℕ ≃ ℕ) (w : List Bool) (n i j : ℕ) : Prop :=
  (w[e (tag n i j)]? = some true ∨ w[e i]? = some true ∨ w[e j]? = some false) ∧
  (w[e (tag n i j)]? = some true ∨ w[e i]? = some false ∨ w[e j]? = some true)
```

**def** `Pair418.linked`

```lean
def linked (e : ℕ ≃ ℕ) (w : List Bool) (n i : ℕ) : Prop :=
  (w[e i]? = some true ∨ w[e (tag n i i)]? = some false) ∧
  (w[e i]? = some false ∨ w[e (tag n i i)]? = some true)
```

**theorem** `Pair418.net_iff` (proof elided · prova elidida)

```lean
theorem net_iff (e : ℕ ≃ ℕ) (w : List Bool) (n : ℕ) :
    verificaNaFita (renameAll e (protectedNet n)) w = true ↔
      (∀ i < n, ∀ j < n, liveEdge e w n i j) ∧ (∀ i < n, linked e w n i) := …
```

**theorem** `Pair418.cannot_finish` (proof elided · prova elidida)

```lean
theorem cannot_finish (n : ℕ) (e : ℕ ≃ ℕ) (w : List Bool) (hw :
    verificaNaFita (renameAll e (protectedNet n)) w = true) (i : ℕ) (hi : i < n) :
    e i < w.length := …
```

**theorem** `Pair418.wire_bound` (proof elided · prova elidida)

```lean
theorem wire_bound (e : ℕ ≃ ℕ) (n i j : ℕ) (hi : i < n) (hj : j < n) :
    e i < size (renameAll e (protectedNet n)) ∧
    e (tag n i j) < size (renameAll e (protectedNet n)) := …
```

**def** `Pair418.control`

```lean
noncomputable def control (n : ℕ) (v : ℕ → Bool) (pair : ℕ → ℕ → Prop) (p : ℕ) : Bool :=
  if p < n then v p else
  let i := (p-n)/n
  let j := (p-n)%n
  if i=j then v i else if pair i j then false else true
```

**theorem** `Pair418.read_tag` (proof elided · prova elidida)

```lean
theorem read_tag (n i j : ℕ) (hj : j < n) (v : ℕ → Bool) (pair : ℕ → ℕ → Prop) :
    control n v pair (tag n i j) =
      (if i=j then v i else @ite Bool (pair i j) (Classical.propDecidable _) false true) := …
```

**def** `Pair418.chunk`

```lean
def chunk (k l : ℕ) (f : ℕ → Bool) : List Bool :=
  (List.range l).map fun i => f (k+i)
```

**theorem** `Pair418.chunk_len` (proof elided · prova elidida)

```lean
theorem chunk_len (k l : ℕ) (f : ℕ → Bool) : (chunk k l f).length = l := …
```

**theorem** `Pair418.chunk_get` (proof elided · prova elidida)

```lean
theorem chunk_get (k l : ℕ) (f : ℕ → Bool) (i : ℕ) (hi : i < l) :
    (chunk k l f)[i]? = some (f (k+i)) := …
```

**theorem** `Pair418.splice` (proof elided · prova elidida)

```lean
theorem splice (k l : ℕ) (f g : ℕ → Bool) (i : ℕ) (hi : i < l) :
    (chunk 0 k f ++ chunk k l g)[i]? = some (if i < k then f i else g i) := …
```

**def** `Pair418.connects`

```lean
def connects (a b : Fin t → ℕ) (i j : ℕ) : Prop := ∃ r, a r = i ∧ b r = j
```

**def** `Pair418.color`

```lean
noncomputable def color (a b : Fin t → ℕ) (x : Fin t → Bool) (i : ℕ) : Bool :=
  if ∃ r, (a r = i ∨ b r = i) ∧ x r = true then true else false
```

**theorem** `Pair418.colors` (proof elided · prova elidida)

```lean
theorem colors (a b : Fin t → ℕ) (ha : Function.Injective a) (hb : Function.Injective b)
    (sep : ∀ i j, a i ≠ b j) (x : Fin t → Bool) (r : Fin t) :
    color a b x (a r) = x r ∧ color a b x (b r) = x r := …
```

**def** `Pair418.paint`

```lean
noncomputable def paint (n : ℕ) (e : ℕ ≃ ℕ) (a b : Fin t → ℕ)
    (x : Fin t → Bool) (i : ℕ) :=
  control n (color a b x) (connects a b) (e.symm i)
```

**def** `Pair418.leftPart`

```lean
noncomputable def leftPart (n k : ℕ) (e : ℕ ≃ ℕ) (a b : Fin t → ℕ) (x : Fin t → Bool) :=
  chunk 0 k (paint n e a b x)
```

**def** `Pair418.rightPart`

```lean
noncomputable def rightPart (n k : ℕ) (e : ℕ ≃ ℕ) (a b : Fin t → ℕ) (x : Fin t → Bool) :=
  chunk k (size (renameAll e (protectedNet n))) (paint n e a b x)
```

**def** `Pair418.word`

```lean
noncomputable def word (n k : ℕ) (e : ℕ ≃ ℕ) (a b : Fin t → ℕ) (x y : Fin t → Bool) :=
  leftPart n k e a b x ++ rightPart n k e a b y
```

**theorem** `Pair418.at_key` (proof elided · prova elidida)

```lean
theorem at_key (n k : ℕ) (e : ℕ ≃ ℕ) (a b : Fin t → ℕ) (x y : Fin t → Bool)
    (i : ℕ) (h : e i < size (renameAll e (protectedNet n))) :
    (word n k e a b x y)[e i]? = some
      (if e i < k then control n (color a b x) (connects a b) i
       else control n (color a b y) (connects a b) i) := …
```

**theorem** `Pair418.diagonal` (proof elided · prova elidida)

```lean
theorem diagonal (n k : ℕ) (e : ℕ ≃ ℕ) (a b : Fin t → ℕ)
    (ha : Function.Injective a) (hb : Function.Injective b) (sep : ∀ i j, a i ≠ b j)
    (x : Fin t → Bool) :
    verificaNaFita (renameAll e (protectedNet n)) (word n k e a b x x) = true := …
```

**theorem** `Pair418.exact_pair` (proof elided · prova elidida)

```lean
theorem exact_pair (n k : ℕ) (e : ℕ ≃ ℕ) (a b : Fin t → ℕ)
    (ha : Function.Injective a) (hb : Function.Injective b)
    (hl : ∀ i, a i < n ∧ e (a i) < k) (hr : ∀ i, b i < n ∧ k ≤ e (b i))
    (x y : Fin t → Bool) :
    verificaNaFita (renameAll e (protectedNet n)) (word n k e a b x y) = true ↔ x = y := …
```

**def** `Pair418.verdict`

```lean
def verdict (l : List Fm) : Option Bool :=
  if [] ∈ l then some true else if l.all (fun g => g == [[]]) then some false else none
```

**def** `Pair418.tick`

```lean
def tick (l : List Fm) : List Fm :=
  if (verdict l).isSome then l else (advance l).1
```

**theorem** `Pair418.yes_iff` (proof elided · prova elidida)

```lean
theorem yes_iff (f : Fm) (k : ℕ) :
    verdict (camada f k) = some true ↔
      ∃ w : List Bool, w.length = k ∧ verificaNaFita f w = true := …
```

**theorem** `Pair418.no_iff` (proof elided · prova elidida)

```lean
theorem no_iff (f : Fm) (k : ℕ) :
    verdict (camada f k) = some false ↔ PontoDeContradicao f k := …
```

**theorem** `Pair418.sound` (proof elided · prova elidida)

```lean
theorem sound (f : Fm) (k : ℕ) (v : Bool) (h : verdict (camada f k) = some v) :
    decideSAT f = v := …
```

**theorem** `Pair418.by_depth` (proof elided · prova elidida)

```lean
theorem by_depth (f : Fm) (n : ℕ) (bound : ∀ c ∈ f, ∀ p ∈ c, p.1 < n) :
    verdict (camada f n) ≠ none := …
```

**theorem** `Pair418.always_stops` (proof elided · prova elidida)

```lean
theorem always_stops (f : Fm) : ∃ k, verdict (camada f k) ≠ none := …
```

**def** `Pair418.hit`

```lean
noncomputable def hit (f : Fm) := Nat.find (always_stops f)
```

**theorem** `Pair418.hit_le` (proof elided · prova elidida)

```lean
theorem hit_le (f : Fm) (n : ℕ) (bound : ∀ c ∈ f, ∀ p ∈ c, p.1 < n) :
    hit f ≤ n := …
```

**theorem** `Pair418.at_hit` (proof elided · prova elidida)

```lean
theorem at_hit (f : Fm) : verdict (camada f (hit f)) = some (decideSAT f) := …
```

**theorem** `Pair418.before` (proof elided · prova elidida)

```lean
theorem before (f : Fm) (k : ℕ) (h : k < hit f) : verdict (camada f k) = none := …
```

**theorem** `Pair418.walk` (proof elided · prova elidida)

```lean
theorem walk (f : Fm) (k : ℕ) :
    tick^[k] [norm f] = camada f (min k (hit f)) := …
```

**theorem** `Pair418.first_fixed` (proof elided · prova elidida)

```lean
theorem first_fixed (f : Fm) (k : ℕ) :
    tick (tick^[k] [norm f]) = tick^[k] [norm f] ↔ hit f ≤ k := …
```

**theorem** `Pair418.rerun` (proof elided · prova elidida)

```lean
theorem rerun (f : Fm) (k : ℕ) :
    verdict (tick^[k] [norm f]) = if hit f ≤ k then some (decideSAT f) else none := …
```

**theorem** `Pair418.zero_one` (proof elided · prova elidida)

```lean
theorem zero_one (f : Fm) (k : ℕ) (fixed : tick (tick^[k] [norm f]) = tick^[k] [norm f]) :
    (verdict (tick^[k] [norm f]) = some true ↔ satisfazivel f) ∧
    (verdict (tick^[k] [norm f]) = some false ↔ PontoDeContradicao f (hit f)) := …
```

**def** `Pair418.bill`

```lean
def bill (l : List Fm) := 2*l.length + (if (verdict l).isSome then 0 else (advance l).2)
```

**theorem** `Pair418.unit_price` (proof elided · prova elidida)

```lean
theorem unit_price (l : List Fm) :
    2*l.length ≤ bill l ∧ bill l ≤ 4*l.length + 2*l.length*l.length := …
```

**def** `Pair418.ledger`

```lean
def ledger (f : Fm) : ℕ → ℕ
  | 0 => bill (camada f 0)
  | k+1 => ledger f k + bill (camada f (k+1))
```

**theorem** `Pair418.ledger_lower` (proof elided · prova elidida)

```lean
theorem ledger_lower (f : Fm) (k d : ℕ) (le : k ≤ d) :
    2*(camada f k).length ≤ ledger f d := …
```

**theorem** `Pair418.ledger_upper` (proof elided · prova elidida)

```lean
theorem ledger_upper (f : Fm) (d r : ℕ) (w : ∀ k ≤ d, (camada f k).length ≤ r) :
    ledger f d ≤ (d+1)*(4*r+2*r*r) := …
```

### `TGLExt.Pareamento418.Pay` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Pay.lean)

**theorem** `Pair418.live_read` (proof elided · prova elidida)

```lean
theorem live_read (f : Fm) (k : ℕ) :
    readLive (runLive f k) = if hit f ≤ k then some (decideSAT f) else none := …
```

**theorem** `Pair418.live_clock` (proof elided · prova elidida)

```lean
theorem live_clock (f : Fm) (jump n : ℕ) (limit : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    IsLeast {r : ℕ | pruneStep (runLive f (jump+r)) = runLive f (jump+r)}
      (hit f - jump) ∧ hit f ≤ n ∧
    readLive (runLive f (jump+(hit f - jump))) = some (decideSAT f) := …
```

**theorem** `Pair418.live_paired` (proof elided · prova elidida)

```lean
theorem live_paired (f : Fm) (k : ℕ) {β δ : ℝ}
    (h0 : 0 < β) (hh : β ≤ 1/2) (hd : 0 < δ) :
    let z := …
```

**theorem** `Pair418.crossing_live` (proof elided · prova elidida)

```lean
theorem crossing_live {α : Type} [Fintype α] (f : Fm) (k : ℕ) (early : k < hit f)
    (left right : α → List Bool) (len : ∀ i, (left i).length = k)
    (matchOnly : ∀ i j, verificaNaFita f (left i ++ right j) = true ↔ i = j) :
    Fintype.card α ≤ (runLive f k).length := …
```

**theorem** `Pair418.pruned_cut` (proof elided · prova elidida)

```lean
theorem pruned_cut (t : ℕ) (ht : 0 < t) (e : ℕ ≃ ℕ) :
    let f := …
```

**def** `Pair418.cells`

```lean
def cells (M : FinTM2) (c : M.Cfg) := ∑ j : M.K, (c.stk j).length
```

**def** `Pair418.outer`

```lean
def outer (M : FinTM2) (c : Option M.Cfg) := c.bind M.step
```

**def** `Pair418.rate`

```lean
def rate (M : FinTM2) := Fintype.card M.K * maxPushes M
```

**theorem** `Pair418.tape_growth` (proof elided · prova elidida)

```lean
theorem tape_growth (M : FinTM2) (i : ℕ) (c d : M.Cfg)
    (h : (outer M)^[i] (some c) = some d) :
    cells M d ≤ cells M c + i * rate M := …
```

**theorem** `Pair418.tape_wall` (proof elided · prova elidida)

```lean
theorem tape_wall (M : FinTM2) (p : Polynomial ℕ) :
    ∃ g : Fm, ∀ e : ℕ ≃ ℕ, let f := …
```

### `TGLExt.Pareamento418.PhysicalStop` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/PhysicalStop.lean)

> The tape stops when its current configuration does not change under a step.
> Its output and the partition test agree on the bit. This does not equate
> the two clocks or bound the cost of evaluating the real partition.

**def** `Pair418.noChange`

> Local test on the current tape state, with no time budget.

```lean
def noChange (F : FormulaCrua) (i : ℕ) : Prop :=
  passoDaFita solver.tm (path solver F i) = path solver F i
```

**theorem** `Pair418.no_change_iff_halt` (proof elided · prova elidida)

> On this run, the local test is equivalent to the machine's halt tag.

```lean
theorem no_change_iff_halt (F : FormulaCrua) (i : ℕ) :
    noChange F i ↔ solver.tm.step (path solver F i) = none := …
```

**theorem** `Pair418.first_no_change` (proof elided · prova elidida)

> The first passing index is exactly the step count of the actual solver.

```lean
theorem first_no_change (F : FormulaCrua) (i : ℕ) :
    IsLeast {j : ℕ | noChange F j} i ↔ i = ticks solver F := …
```

**theorem** `Pair418.tape_partition` (proof elided · prova elidida)

> The raw tape formula and its translated CNF have the same decision.

```lean
theorem tape_partition (F : FormulaCrua) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) :
    decideSAT F = true ↔
      1 ≤ particao (custoCNF (paraCNF F)) (stopTime (nomesDaFita F) β δ) := …
```

**theorem** `Pair418.terminal_partition` (proof elided · prova elidida)

> Read the output at any stationary index, including the first one.
> Equality at the threshold belongs to the true branch.

```lean
theorem terminal_partition (F : FormulaCrua) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ)
    (i : ℕ) (hi : noChange F i) :
    (output F i = [true] ↔
      1 ≤ particao (custoCNF (paraCNF F)) (stopTime (nomesDaFita F) β δ)) ∧
    (output F i = [false] ↔
      particao (custoCNF (paraCNF F)) (stopTime (nomesDaFita F) β δ) < 1) := …
```

### `TGLExt.Pareamento418.Pruning` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Pruning.lean)

**def** `Pair418.keepLive`

```lean
def keepLive (l : List Fm) := l.filter fun g => decide (g ≠ [[]])
```

**def** `Pair418.pack`

```lean
def pack (l : List Fm) : List Fm := if [] ∈ l then [[]] else keepLive l
```

**def** `Pair418.pruneStep`

```lean
def pruneStep (l : List Fm) : List Fm :=
  if l = [] then [] else if [] ∈ l then [[]] else pack (passo l)
```

**def** `Pair418.runLive`

```lean
def runLive (f : Fm) (k : ℕ) := pruneStep^[k] (pack [norm f])
```

**theorem** `Pair418.keep_mem` (proof elided · prova elidida)

```lean
theorem keep_mem (g : Fm) (l : List Fm) :
    g ∈ keepLive l ↔ g ∈ l ∧ g ≠ [[]] := …
```

**theorem** `Pair418.gone` (proof elided · prova elidida)

```lean
theorem gone (l : List Fm) :
    keepLive l = [] ↔ l.all (fun g => g == [[]]) = true := …
```

**theorem** `Pair418.trim_dedup` (proof elided · prova elidida)

```lean
theorem trim_dedup (l : List Fm) : keepLive l.dedup = (keepLive l).dedup := …
```

**theorem** `Pair418.skip_dead` (proof elided · prova elidida)

```lean
theorem skip_dead (l : List Fm) : keepLive (passo (keepLive l)) = keepLive (passo l) := …
```

**theorem** `Pair418.pack_advance` (proof elided · prova elidida)

```lean
theorem pack_advance (l : List Fm) : pack (passo (keepLive l)) = pack (passo l) := …
```

**theorem** `Pair418.intertwine` (proof elided · prova elidida)

```lean
theorem intertwine (l : List Fm) : pruneStep (pack l) = pack (tick l) := …
```

**theorem** `Pair418.live_trace` (proof elided · prova elidida)

```lean
theorem live_trace (f : Fm) (k : ℕ) : runLive f k = pack (tick^[k] [norm f]) := …
```

**def** `Pair418.readLive`

```lean
def readLive (l : List Fm) : Option Bool :=
  if l = [] then some false else if [] ∈ l then some true else none
```

**theorem** `Pair418.read_pack` (proof elided · prova elidida)

```lean
theorem read_pack (l : List Fm) : readLive (pack l) = verdict l := …
```

**theorem** `Pair418.settled` (proof elided · prova elidida)

```lean
theorem settled (f : Fm) (k : ℕ) (h : hit f ≤ k) :
    runLive f k = if decideSAT f then [[]] else [] := …
```

**theorem** `Pair418.live_fixed` (proof elided · prova elidida)

```lean
theorem live_fixed (f : Fm) (k : ℕ) :
    pruneStep (runLive f k) = runLive f k ↔ hit f ≤ k := …
```

**theorem** `Pair418.live_count` (proof elided · prova elidida)

```lean
theorem live_count (f : Fm) (k : ℕ) (h : k < hit f) :
    (camada f k).length ≤ (runLive f k).length+1 := …
```

### `TGLExt.Pareamento418.RatioGuard` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/RatioGuard.lean)

**theorem** `Pair418.ratio_mul` (proof elided · prova elidida)

```lean
theorem ratio_mul (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) :
    razao φ r k * feixe φ r k = feixe φ r (k+1) := …
```

**theorem** `Pair418.ratio_up` (proof elided · prova elidida)

```lean
theorem ratio_up (φ : CNF n) (r : ℝ) (hr : 0 < r) : Monotone (razao φ r) := …
```

**theorem** `Pair418.mass_bound` (proof elided · prova elidida)

```lean
theorem mass_bound (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) :
    feixe φ r (k+1) ≤ (2 : ℝ)^n * (razao φ r k)^(k+1) := …
```

**def** `Pair418.inspectRatio`

```lean
def inspectRatio (n k : ℕ) (β z : ℝ) : Option Bool :=
  if 1 - 3*β/4 < z then some true
  else if (2 : ℝ)^n * (z + β/4)^(k+1) < 1 then some false else none
```

**theorem** `Pair418.positive_safe` (proof elided · prova elidida)

```lean
theorem positive_safe (φ : CNF n) (β : ℝ) (h0 : 0 < β) (h1 : β < 1)
    (k : ℕ) (z : ℝ) (cal : |z - razao φ (1-β) k| < β/4)
    (yes : 1 - 3*β/4 < z) : SAT φ := …
```

**theorem** `Pair418.negative_safe` (proof elided · prova elidida)

```lean
theorem negative_safe (φ : CNF n) (β : ℝ) (h1 : β < 1)
    (k : ℕ) (z : ℝ) (cal : |z - razao φ (1-β) k| < β/4)
    (no : (2 : ℝ)^n * (z + β/4)^(k+1) < 1) : ¬ SAT φ := …
```

**theorem** `Pair418.ratio_correct` (proof elided · prova elidida)

```lean
theorem ratio_correct (φ : CNF n) (β : ℝ) (h0 : 0 < β) (h1 : β < 1)
    (k : ℕ) (z : ℝ) (cal : |z - razao φ (1-β) k| < β/4)
    (b : Bool) (ans : inspectRatio n k β z = some b) : b = true ↔ SAT φ := …
```

**theorem** `Pair418.ratio_deadline` (proof elided · prova elidida)

```lean
theorem ratio_deadline (n k : ℕ) (β : ℝ) (h0 : 0 < β) (h1 : β < 1)
    (hk : (n : ℝ) * Real.log 2 < ((k : ℝ)+1)*(β/2)) :
    (2 : ℝ)^n * (1-β/2)^(k+1) < 1 := …
```

**theorem** `Pair418.ratio_ready` (proof elided · prova elidida)

```lean
theorem ratio_ready (φ : CNF n) (β : ℝ) (h0 : 0 < β) (h1 : β < 1)
    (k : ℕ) (z : ℝ) (cal : |z - razao φ (1-β) k| < β/4)
    (hk : (n : ℝ) * Real.log 2 < ((k : ℝ)+1)*(β/2)) :
    inspectRatio n k β z ≠ none := …
```

**def** `Pair418.lastIndex`

```lean
def lastIndex (n : ℕ) (β : ℝ) := ⌊(n:ℝ)*Real.log 2/(β/2)⌋₊
```

**theorem** `Pair418.last_index_ok` (proof elided · prova elidida)

```lean
theorem last_index_ok (n : ℕ) (β : ℝ) (h0 : 0 < β) :
    (n : ℝ)*Real.log 2 < ((lastIndex n β : ℝ)+1)*(β/2) := …
```

**theorem** `Pair418.adaptive_ratio` (proof elided · prova elidida)

```lean
theorem adaptive_ratio (φ : CNF n) (β : ℝ) (h0 : 0 < β) (h1 : β < 1)
    (z : ℕ → ℝ) (cal : ∀ k, |z k - razao φ (1-β) k| < β/4) :
    ∃ d, IsLeast {k | inspectRatio n k β (z k) ≠ none} d ∧ d ≤ lastIndex n β ∧
      ∃ b, inspectRatio n d β (z d) = some b ∧ (b = true ↔ SAT φ) := …
```

### `TGLExt.Pareamento418.Split` · v419 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Split.lean)

**theorem** `Pair418.split_order` (proof elided · prova elidida)

> Split the first twice t indices at the median rank of their images.

```lean
theorem split_order (t : ℕ) (ht : 0 < t) (e : ℕ ≃ ℕ) :
    ∃ k : ℕ, ∃ a b : Fin t → ℕ,
      Function.Injective a ∧ Function.Injective b ∧
      (∀ i, a i < 2 * t ∧ e (a i) < k) ∧
      (∀ i, b i < 2 * t ∧ k ≤ e (b i)) := …
```

### `TGLExt.Pareamento418.Tetelestai` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Pareamento418/Tetelestai.lean)

**theorem** `Pair418.time_after` (proof elided · prova elidida)

```lean
theorem time_after (F : Fm) (jump : ℕ) :
    IsLeast {r : ℕ | tick (tick^[jump+r] [norm F]) = tick^[jump+r] [norm F]}
      (hit F - jump) := …
```

**theorem** `Pair418.first_close` (proof elided · prova elidida)

```lean
theorem first_close (F : Fm) :
    hit F ≤ nomesDaFita F ∧
    (∀ k, k < hit F → tick (tick^[k] [norm F]) ≠ tick^[k] [norm F]) := …
```

**theorem** `Pair418.terminal_value` (proof elided · prova elidida)

```lean
theorem terminal_value (F : Fm) :
    verdict (tick^[hit F] [norm F]) = some (decideSAT F) := …
```

**theorem** `Pair418.contradiction_time` (proof elided · prova elidida)

```lean
theorem contradiction_time (F : Fm) (h : ¬ satisfazivel F) :
    IsLeast {d | PontoDeContradicao F d} (hit F) := …
```

**theorem** `Pair418.success_time` (proof elided · prova elidida)

```lean
theorem success_time (F : Fm) (h : satisfazivel F) :
    IsLeast {d | ∃ w : List Bool, w.length = d ∧ verificaNaFita F w = true} (hit F) := …
```

**def** `Pair418.signal`

```lean
noncomputable def signal (F : Fm) (k : ℕ) :=
  (poco (referenteDe F) 0)^[k+1] (fun _ => (1 : ℝ))
```

**theorem** `Pair418.signal_done` (proof elided · prova elidida)

```lean
theorem signal_done (F : Fm) (k : ℕ) :
    signal F k = signal F 0 := …
```

**theorem** `Pair418.paired_reading` (proof elided · prova elidida)

```lean
theorem paired_reading (F : Fm) (k : ℕ) {β δ : ℝ}
    (h0 : 0 < β) (hh : β ≤ 1/2) (hd : 0 < δ) :
    let z := …
```

**theorem** `Pair418.tape_time_after` (proof elided · prova elidida)

```lean
theorem tape_time_after (F : Fm) (jump : ℕ) :
    IsLeast {r : ℕ | noChange F (jump+r)} (Basin418.ticks Active418.solver F - jump) := …
```

**theorem** `Pair418.tape_cost_per_observation` (proof elided · prova elidida)

```lean
theorem tape_cost_per_observation (F : Fm) (h : ¬ satisfazivel F) (jump : ℕ) :
    2^Active418.width F - jump ≤ Basin418.ticks Active418.solver F - jump ∧
    Basin418.ticks Active418.solver F - jump ≤
      Active418.cost (Active418.lengthOf F) (Active418.width F) - jump := …
```

### `TGLExt.Paridade418.Affine` · v419 · 30 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Paridade418/Affine.lean)

> Affine elimination over GF(2). An equation r is satisfied when its
>     evaluation is false. A leading coefficient and a tail form make a row.
>     No supplied pivot, solution, oracle, or proof is an input to solve.

**inductive** `Affine418.Bits`

```lean
inductive Bits : Nat → Type
  | nil : Bits 0
  | push {n : Nat} (b : Bool) (x : Bits n) : Bits (n+1)
```

**inductive** `Affine418.Row`

```lean
inductive Row : Nat → Type
  | base (c : Bool) : Row 0
  | col {n : Nat} (a : Bool) (r : Row n) : Row (n+1)
```

**def** `Affine418.value`

```lean
def value : {n : Nat} → Row n → Bits n → Bool
  | 0, .base c, .nil => c
  | _+1, .col a r, .push b x => (a && b) ^^ value r x
```

**def** `Affine418.add`

```lean
def add : {n : Nat} → Row n → Row n → Row n
  | 0, .base c, .base d => .base (c ^^ d)
  | _+1, .col a r, .col b s => .col (a ^^ b) (add r s)
```

**def** `Affine418.constRow`

```lean
def constRow : (n : Nat) → Bool → Row n
  | 0, b => .base b
  | n+1, b => .col false (constRow n b)
```

**def** `Affine418.head`

```lean
def head : Row (n+1) → Bool | .col a _ => a
```

**def** `Affine418.tail`

```lean
def tail : Row (n+1) → Row n | .col _ r => r
```

**theorem** `Affine418.eval_const` (proof elided · prova elidida)

```lean
theorem eval_const (b : Bool) (x : Bits n) : value (constRow n b) x = b := …
```

**theorem** `Affine418.bit_rule` (proof elided · prova elidida)

```lean
theorem bit_rule : ∀ a b c d t : Bool,
    (((a ^^ b) && t) ^^ (c ^^ d)) = (((a && t) ^^ c) ^^ ((b && t) ^^ d)) := …
```

**theorem** `Affine418.eval_add` (proof elided · prova elidida)

```lean
theorem eval_add (r s : Row n) (x : Bits n) :
    value (add r s) x = (value r x ^^ value s x) := …
```

**def** `Affine418.substRow`

```lean
def substRow (p : Row n) (r : Row (n+1)) : Row n :=
  if head r then add p (tail r) else tail r
```

**theorem** `Affine418.eval_subst` (proof elided · prova elidida)

```lean
theorem eval_subst (p : Row n) (r : Row (n+1)) (x : Bits n) :
    value (substRow p r) x = value r (.push (value p x) x) := …
```

**abbrev** `Affine418.System`

```lean
abbrev System (n : Nat) := List (Row n)
```

**def** `Affine418.models`

```lean
def models (f : System n) (x : Bits n) : Prop := ∀ r ∈ f, value r x = false
```

**def** `Affine418.pivot`

```lean
def pivot : System (n+1) → Row n
  | [] => constRow n false
  | r::rs => if head r then tail r else pivot rs
```

**def** `Affine418.active`

```lean
def active (f : System (n+1)) := f.any head
```

**def** `Affine418.lower`

```lean
def lower (p : Row n) (f : System (n+1)) := f.map (substRow p)
```

**def** `Affine418.project`

```lean
def project (f : System (n+1)) := lower (pivot f) f
```

**theorem** `Affine418.pivot_forced` (proof elided · prova elidida)

```lean
theorem pivot_forced (f : System (n+1)) (b : Bool) (x : Bits n)
    (h : models f (.push b x)) (ha : active f = true) :
    value (pivot f) x = b := …
```

**theorem** `Affine418.inactive_free` (proof elided · prova elidida)

```lean
theorem inactive_free (f : System (n+1)) (a b : Bool) (x : Bits n)
    (ha : active f = false) (h : models f (.push a x)) :
    models f (.push b x) := …
```

**theorem** `Affine418.lower_iff` (proof elided · prova elidida)

```lean
theorem lower_iff (p : Row n) (f : System (n+1)) (x : Bits n) :
    models (lower p f) x ↔ models f (.push (value p x) x) := …
```

**theorem** `Affine418.project_iff` (proof elided · prova elidida)

```lean
theorem project_iff (f : System (n+1)) (x : Bits n) :
    models (project f) x ↔ ∃ b, models f (.push b x) := …
```

**def** `Affine418.solve`

```lean
def solve : {n : Nat} → System n → Bool
  | 0, f => f.all fun r => !(value r .nil)
  | _+1, f => solve (project f)
```

**theorem** `Affine418.solve_iff` (proof elided · prova elidida)

```lean
theorem solve_iff (f : System n) : solve f = true ↔ ∃ x, models f x := …
```

**def** `Affine418.charge`

> Ledger for a dense sweep. Probe each leading bit, write each tail cell
>     and reserve an XOR per cell. Include the default pivot and row controls.

```lean
def charge (n m : Nat) := (m+1)*(4*(n+1)+4)
```

**def** `Affine418.bill`

```lean
def bill : {n : Nat} → System n → Nat
  | 0, f => f.length+1
  | n+1, f => charge (n+1) f.length + bill (project f)
```

**theorem** `Affine418.row_count` (proof elided · prova elidida)

```lean
theorem row_count (f : System (n+1)) : (project f).length = f.length := …
```

**theorem** `Affine418.charge_mono` (proof elided · prova elidida)

```lean
theorem charge_mono {a b : Nat} (h : a ≤ b) (m : Nat) :
    charge a m ≤ charge b m := …
```

**theorem** `Affine418.bounded_bill` (proof elided · prova elidida)

```lean
theorem bounded_bill (f : System n) (N : Nat) (h : n ≤ N) :
    bill f ≤ f.length + 1 + n * charge N f.length := …
```

**theorem** `Affine418.paid_affine` (proof elided · prova elidida)

```lean
theorem paid_affine (f : System n) :
    (solve f = true ↔ ∃ x, models f x) ∧
    bill f ≤ f.length + 1 + n * ((f.length+1)*(4*(n+1)+4)) := …
```

