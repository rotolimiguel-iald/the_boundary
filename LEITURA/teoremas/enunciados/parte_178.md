<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 178 of 179 · parte 178 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_177.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_179.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Residuo418.Quick` · v419 · 44 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Quick.lean)

**inductive** `Simbolo`

```lean
inductive Simbolo where
  | litT | litF | tick | fimC | fimF | sep | um | zero
```

**def** `Quick418.fixaC`

```lean
def fixaC : List (ℕ × Bool) → List (ℕ × Bool)
  | [] => []
  | (0, _) :: C => fixaC C
  | (k + 1, s) :: C => (k, s) :: fixaC C
```

**def** `Quick418.fixa`

```lean
def fixa (b : Bool) : List (List (ℕ × Bool)) → List (List (ℕ × Bool))
  | [] => []
  | C :: f =>
      if (C.any fun p => p.1 == 0 && p.2 == b) = true then fixa b f
      else fixaC C :: fixa b f
```

**def** `Quick418.verificaNaFita`

```lean
def verificaNaFita (φf : List (List (ℕ × Bool))) (bits : List Bool) : Bool :=
  φf.all fun C => C.any fun p => (bits[p.1]? == some p.2)
```

**def** `Quick418.codificaLiteral`

```lean
def codificaLiteral (p : ℕ × Bool) : List Simbolo :=
  (if p.2 then Simbolo.litT else Simbolo.litF) :: List.replicate p.1 Simbolo.tick
```

**def** `Quick418.codificaClausula`

```lean
def codificaClausula (C : List (ℕ × Bool)) : List Simbolo :=
  C.flatMap codificaLiteral ++ [Simbolo.fimC]
```

**def** `Quick418.codificaFormula`

```lean
def codificaFormula (φf : List (List (ℕ × Bool))) : List Simbolo :=
  φf.flatMap codificaClausula ++ [Simbolo.fimF]
```

**def** `Quick418.codificaBits`

```lean
def codificaBits (bits : List Bool) : List Simbolo :=
  bits.map fun b => if b then Simbolo.um else Simbolo.zero
```

**def** `Quick418.codificaEntrada`

```lean
def codificaEntrada (p : List (List (ℕ × Bool)) × List Bool) : List Simbolo :=
  codificaFormula p.1 ++ [Simbolo.sep] ++ codificaBits p.2
```

**def** `Quick418.codificaSoFormula`

```lean
def codificaSoFormula (f : List (List (ℕ × Bool))) : List Simbolo := codificaEntrada (f, [])
```

**def** `Quick418.temVazia`

```lean
def temVazia (f : List (List (ℕ × Bool))) : Bool := decide (([] : List (ℕ × Bool)) ∈ f)
```

**def** `Quick418.podada`

```lean
def podada : ℕ → List (List (ℕ × Bool)) → Bool × ℕ × ℕ
  | 0, f => bif verificaNaFita f [] then (true, 1, 0) else (false, 1, 1)
  | n + 1, f =>
      bif temVazia f then (false, 1, 1)
      else bif (podada n (fixa true f)).1 then
        (true, (podada n (fixa true f)).2.1 + 1, (podada n (fixa true f)).2.2)
      else
        ((podada n (fixa false f)).1,
          (podada n (fixa true f)).2.1 + (podada n (fixa false f)).2.1 + 1,
          (podada n (fixa true f)).2.2 + (podada n (fixa false f)).2.2)
```

**abbrev** `Quick418.Formula`

```lean
abbrev Formula := List (List (ℕ × Bool))
```

**def** `Quick418.taut`

```lean
def taut (i : ℕ) : List (ℕ × Bool) := [(i,true), (i,false)]
```

**def** `Quick418.opposite`

```lean
def opposite (i : ℕ) (t : Formula) : Formula := [(i,true)] :: [(i,false)] :: t
```

**def** `Quick418.cover`

```lean
def cover : ℕ → Formula
  | 0 => []
  | n+1 => taut n :: cover n
```

**def** `Quick418.immediate`

```lean
def immediate (n : ℕ) : Formula := [] :: taut 0 :: taut n :: cover (n+1)
```

**def** `Quick418.early`

```lean
def early (n : ℕ) : Formula := opposite 0 (taut n :: cover (n+1))
```

**def** `Quick418.late`

```lean
def late (n : ℕ) : Formula := opposite n (taut 0 :: cover (n+1))
```

**def** `Quick418.Padding`

```lean
def Padding (t : Formula) : Prop := ∀ C ∈ t, ∃ i, C = taut i
```

**theorem** `Quick418.add_pad` (proof elided · prova elidida)

```lean
theorem add_pad (i : ℕ) (t : Formula) (h : Padding t) : Padding (taut i :: t) := …
```

**theorem** `Quick418.cover_pad` (proof elided · prova elidida)

```lean
theorem cover_pad (n : ℕ) : Padding (cover n) := …
```

**theorem** `Quick418.stable` (proof elided · prova elidida)

```lean
theorem stable (b : Bool) (t : Formula) (h : Padding t) : Padding (fixa b t) := …
```

**theorem** `Quick418.not_stopped` (proof elided · prova elidida)

```lean
theorem not_stopped (i : ℕ) (t : Formula) (h : Padding t) :
    temVazia (opposite i t) = false := …
```

**theorem** `Quick418.stopped` (proof elided · prova elidida)

```lean
theorem stopped (n : ℕ) (t : Formula) : podada n ([] :: t) = (false,1,1) := …
```

**theorem** `Quick418.step_zero` (proof elided · prova elidida)

```lean
theorem step_zero (b : Bool) (t : Formula) :
    fixa b (opposite 0 t) = [] :: fixa b t := …
```

**theorem** `Quick418.step_next` (proof elided · prova elidida)

```lean
theorem step_next (b : Bool) (i : ℕ) (t : Formula) :
    fixa b (opposite (i+1) t) = opposite i (fixa b t) := …
```

**def** `Quick418.nodes`

```lean
def nodes : ℕ → ℕ
  | 0 => 3
  | d+1 => nodes d + nodes d + 1
```

**theorem** `Quick418.nodes_size` (proof elided · prova elidida)

```lean
theorem nodes_size (d : ℕ) : nodes d + 1 = 2^(d+2) := …
```

**theorem** `Quick418.run_depth` (proof elided · prova elidida)

```lean
theorem run_depth (d k : ℕ) (t : Formula) (h : Padding t) :
    podada (k+d+1) (opposite d t) = (false,nodes d,2^(d+1)) := …
```

**theorem** `Quick418.clocks` (proof elided · prova elidida)

```lean
theorem clocks (n : ℕ) :
    podada (n+1) (immediate n) = (false,1,1) ∧
    podada (n+1) (early n) = (false,3,2) ∧
    podada (n+1) (late n) = (false,2^(n+2)-1,2^(n+1)) := …
```

**def** `Quick418.misses`

```lean
def misses (w : List Bool) : Formula → ℕ
  | [] => 0
  | C :: t => (if C.any (fun p => w[p.1]? == some p.2) then 0 else 1) + misses w t
```

**theorem** `Quick418.taut_cost` (proof elided · prova elidida)

```lean
theorem taut_cost (i : ℕ) (w : List Bool) (hi : i < w.length) (t : Formula) :
    misses w (taut i :: t) = misses w t := …
```

**theorem** `Quick418.cover_cost` (proof elided · prova elidida)

```lean
theorem cover_cost (n : ℕ) (w : List Bool) (hn : n ≤ w.length) :
    misses w (cover n) = 0 := …
```

**theorem** `Quick418.opposite_cost` (proof elided · prova elidida)

```lean
theorem opposite_cost (i : ℕ) (w : List Bool) (hi : i < w.length) (t : Formula) :
    misses w (opposite i t) = 1 + misses w t := …
```

**theorem** `Quick418.costs` (proof elided · prova elidida)

```lean
theorem costs (n : ℕ) (w : List Bool) (hw : w.length = n+1) :
    misses w (immediate n) = 1 ∧ misses w (early n) = 1 ∧ misses w (late n) = 1 := …
```

**def** `Quick418.size`

```lean
def size (f : Formula) : ℕ := (codificaSoFormula f).length
```

**theorem** `Quick418.taut_size` (proof elided · prova elidida)

```lean
theorem taut_size (i : ℕ) (f : Formula) :
    size (taut i :: f) = 2*i+3+size f := …
```

**theorem** `Quick418.opposite_size` (proof elided · prova elidida)

```lean
theorem opposite_size (i : ℕ) (f : Formula) :
    size (opposite i f) = 2*i+4+size f := …
```

**theorem** `Quick418.empty_size` (proof elided · prova elidida)

```lean
theorem empty_size (f : Formula) :
    size ([] :: f) = 1+size f := …
```

**theorem** `Quick418.cover_size` (proof elided · prova elidida)

```lean
theorem cover_size (n : ℕ) : size (cover n) = n*n+2*n+2 := …
```

**theorem** `Quick418.sizes` (proof elided · prova elidida)

```lean
theorem sizes (n : ℕ) :
    size (immediate n) = n*n+6*n+12 ∧ size (early n) = n*n+6*n+12 ∧
    size (late n) = n*n+6*n+12 := …
```

**def** `Quick418.cost`

```lean
def cost (m : ℕ) (f : Formula) (a : Fin m → Bool) : ℕ := misses (List.ofFn a) f
```

**theorem** `Quick418.identical_cost` (proof elided · prova elidida)

```lean
theorem identical_cost (n : ℕ) :
    cost (n+1) (immediate n) = (fun _ => 1) ∧
    cost (n+1) (early n) = (fun _ => 1) ∧
    cost (n+1) (late n) = (fun _ => 1) := …
```

### `TGLExt.Residuo418.Reader` · v419 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Reader.lean)

**def** `Basin418.heads`

```lean
def heads : Formula → List Nat
  | [] => []
  | (p::_::_::_)::f => p.1 :: heads f
  | _::f => heads f
```

**def** `Basin418.thin`

```lean
def thin : List Nat → List Nat
  | [] => []
  | i::g => if i ∈ g then thin g else i :: thin g
```

**theorem** `Basin418.thin_small` (proof elided · prova elidida)

```lean
theorem thin_small (g : List Nat) : (thin g).length ≤ g.length := …
```

**def** `Basin418.plan`

```lean
def plan (f : Formula) : List Nat :=
  let h := (thin (heads f))
  if binary (dropVars h f) then h else guards f
```

**theorem** `Basin418.plan_good` (proof elided · prova elidida)

```lean
theorem plan_good (f : Formula) : low (plan f) f := …
```

**def** `Basin418.prism`

```lean
def prism (f : Formula) := folded smallRead (plan f) f
```

**theorem** `Basin418.decide_fold` (proof elided · prova elidida)

```lean
theorem decide_fold (f : Formula) : (prism f).answer = true ↔ satisfazivel f := …
```

**theorem** `Basin418.exact_double` (proof elided · prova elidida)

```lean
theorem exact_double (f : Formula) :
    (prism f).nodes = 2*(prism f).forks+(prism f).singles+1 ∧
    (prism f).nodes ≤ ((plan f).length+1)*2^(prism f).depth := …
```

**theorem** `Basin418.heads_small` (proof elided · prova elidida)

```lean
theorem heads_small (f : Formula) : (heads f).length ≤ f.length := …
```

**theorem** `Basin418.plan_small` (proof elided · prova elidida)

```lean
theorem plan_small (f : Formula) : (plan f).length ≤ 3*unary f := …
```

**def** `Basin418.perNode`

```lean
def perNode (m : Nat) := 4*(m+1)*scan m + binaryReserve m
```

**def** `Basin418.prismBill`

```lean
def prismBill (f : Formula) :=
  (unary f+1)*scan (unary f)*8 + (prism f).nodes * perNode (unary f)
```

**theorem** `Basin418.prism_bound` (proof elided · prova elidida)

```lean
theorem prism_bound (f : Formula) (a : Nat)
    (h : 2^(prism f).depth ≤ (unary f+1)^a) :
    prismBill f ≤ (unary f+1)*scan (unary f)*8 +
      ((3*unary f+1)*(unary f+1)^a) * perNode (unary f) := …
```

**def** `Basin418.profile`

```lean
def profile (r : Outcome) := (r.singles,r.forks,r.depth,r.nodes)
```

**theorem** `Basin418.shape_fixed` (proof elided · prova elidida)

```lean
theorem shape_fixed (a b : Formula → Bool) (g : List Nat) (f : Formula) :
    profile (folded a g f) = profile (folded b g f) := …
```

**def** `Basin418.plain`

```lean
def plain : Nat → Formula
  | 0 => conflict
  | n+1 => block n true :: plain n
```

**def** `Basin418.shape`

```lean
def shape (f : Formula) :=
  let r := folded (fun _ => false) (plan f) f
  ((plan f).length,r.singles,r.forks,r.depth,r.nodes)
```

### `TGLExt.Residuo418.Returns` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Returns.lean)

**abbrev** `Basin418.delta`

```lean
abbrev delta := Turing.TM2.step decM
```

**def** `Basin418.checkpoint`

```lean
def checkpoint (f : Formula) (d : List Bool) (sg : Bool) :=
  cf .dec none none sg false (verificaNaFita f d) [Simbolo.sep] (codificaFormula f).reverse [] d
```

**def** `Basin418.reaches`

```lean
def reaches (f : Formula) (L j : ℕ) (a : Cf) : Prop :=
  ∃ (d : List Bool) (sg : Bool), d.length = L ∧ val d = j ∧
    Nonempty (EvalsTo delta a (some (checkpoint f d sg)))
```

**theorem** `Basin418.extend_reach` (proof elided · prova elidida)

```lean
theorem extend_reach {f : Formula} {L j p : ℕ} {a b : Cf} (h : Runs p a b)
    (g : reaches f L j b) : reaches f L j a := …
```

**theorem** `Basin418.seek` (proof elided · prova elidida)

```lean
theorem seek (f : Formula) (hu : ¬ satisfazivel f) (L j : ℕ) (hj : j < 2^L) (n : ℕ) :
    ∀ (d : List Bool) (sg : Bool), d.length = L → val d + n = j →
      reaches f L j (checkpoint f d sg) := …
```

**def** `Basin418.initial`

```lean
def initial (f : Formula) := Turing.initList decTM (codificaSoFormula f)
```

**theorem** `Basin418.every_counter` (proof elided · prova elidida)

```lean
theorem every_counter (f : Formula) (hu : ¬ satisfazivel f) (j : ℕ) (hj : j < 2^lengthIn f) :
    reaches f (lengthIn f) j (initial f) := …
```

**def** `Basin418.frame`

```lean
def frame (f : Formula) (k : ℕ) : Option Cf :=
  (flip bind delta)^[k] (some (initial f))
```

**def** `Basin418.footprint`

```lean
def footprint (c : Cf) := (c.l, (c.stk DK.ent).length, (c.stk DK.sai).length,
  (c.stk DK.rev).length, (c.stk DK.esq).length, (c.stk DK.dir).length)
```

**def** `Basin418.target`

```lean
def target (f : Formula) :=
  (some DΛ.dec,1,0,(codificaFormula f).length,0,lengthIn f)
```

**def** `Basin418.zone`

```lean
def zone (f : Formula) (k : ℕ) : ℕ :=
  if (frame f k).map footprint = some (target f) then 1 else 0
```

**def** `Basin418.value`

```lean
def value (f : Formula) (k : ℕ) : ℕ :=
  ((frame f k).map fun c => val (c.stk DK.dir)).getD 0
```

**theorem** `Basin418.at_zone` (proof elided · prova elidida)

```lean
theorem at_zone (f : Formula) (hu : ¬ satisfazivel f) (out : List Bool)
    (run : EvalsTo delta (initial f) (some (Turing.haltList decTM out)))
    (j : ℕ) (hj : j < 2 ^ lengthIn f) :
    ∃ k < run.steps, zone f k = 1 ∧ value f k = j := …
```

**theorem** `Basin418.exponential_visits` (proof elided · prova elidida)

```lean
theorem exponential_visits (f : Formula) (hu : ¬ satisfazivel f) (out : List Bool)
    (run : EvalsTo delta (initial f) (some (Turing.haltList decTM out))) :
    2 ^ lengthIn f ≤ visits run.steps (zone f) 1 := …
```

**theorem** `Basin418.two_bins` (proof elided · prova elidida)

```lean
theorem two_bins (f : Formula) (t : ℕ) : (field t (zone f)).card ≤ 2 := …
```

### `TGLExt.Residuo418.Schedule` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Schedule.lean)

**theorem** `Basin418.old_heads` (proof elided · prova elidida)

```lean
theorem old_heads (b : Bool) (n : Nat) (i : Nat) (h : i ∈ heads (groups b n)) : i < 3*n+2 := …
```

**theorem** `Basin418.thin_groups` (proof elided · prova elidida)

```lean
theorem thin_groups (b : Bool) (n : Nat) : thin (heads (groups b n)) = select n := …
```

**theorem** `Basin418.delete_first` (proof elided · prova elidida)

```lean
theorem delete_first (g : List Nat) (c : Clause) (i : Nat) (s : Bool)
    (r : i ∈ g) (h : c.length ≤ 2) : (cut g ((i,s)::c)).length ≤ 2 := …
```

**theorem** `Basin418.order_cover` (proof elided · prova elidida)

```lean
theorem order_cover (b : Bool) (n : Nat) (g : List Nat) (hg : select n ⊆ g) :
    low g (groups b n) := …
```

**theorem** `Basin418.automatic_order` (proof elided · prova elidida)

```lean
theorem automatic_order (b : Bool) (n : Nat) : plan (groups b n) = select n := …
```

**theorem** `Basin418.count_twins` (proof elided · prova elidida)

```lean
theorem count_twins (n : Nat) :
    (prism (groups true n)).nodes = n+1 ∧
    (prism (groups false n)).nodes + 1 = 2^(n+1) := …
```

**theorem** `Basin418.size_plain` (proof elided · prova elidida)

```lean
theorem size_plain (n : Nat) : 2*unary (groups false n) = 9*n*n+17*n+32 := …
```

### `TGLExt.Residuo418.Space` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Space.lean)

> Stack space in every configuration reached by the fixed exhaustive reader.
>     Includes malformed input and the default push on empty input in tiq.

**def** `Space418.tick`

> A leading tick in vol or lit permits one extra input cell. On entering
>     lit this tick is discarded, so the allowance cannot accumulate.

```lean
def tick : List Simbolo → ℕ
  | .tick :: _ => 1
  | _ => 0
```

**def** `Space418.extra`

```lean
def extra : Option DΛ → List Simbolo → ℕ
  | some .vol, e => tick e
  | some .lit, e => tick e
  | _, _ => 0
```

**def** `Space418.reserve`

```lean
def reserve : Option DΛ → List Simbolo → ℕ
  | some .ini, e => e.length
  | _, _ => 0
```

**def** `Space418.output`

```lean
def output : Option DΛ → ℕ
  | none => 1
  | _ => 0
```

**def** `Space418.Check`

```lean
def Check (L : ℕ) (q : Option DΛ) (e : List Simbolo) (s : List Bool)
    (r : List Simbolo) (l d : List Bool) : Prop :=
  e.length + r.length ≤ L + extra q e ∧
  l.length + d.length + reserve q e ≤ L ∧ s.length ≤ output q
```

**def** `Space418.Bounded`

```lean
def Bounded (L : ℕ) (c : Cf) : Prop :=
  Check L c.l (c.stk .ent) (c.stk .sai) (c.stk .rev) (c.stk .esq) (c.stk .dir)
```

**def** `Space418.cells`

```lean
def cells (c : Cf) : ℕ :=
  (c.stk .ent).length + (c.stk .rev).length + (c.stk .esq).length +
  (c.stk .dir).length + (c.stk .sai).length
```

**theorem** `Space418.allowance` (proof elided · prova elidida)

```lean
theorem allowance (q : Option DΛ) (e : List Simbolo) :
    extra q e + output q ≤ 1 := …
```

**theorem** `Space418.total` (proof elided · prova elidida)

```lean
theorem total (L : ℕ) (c : Cf) (h : Bounded L c) :
    cells c ≤ 2*L+1 := …
```

**theorem** `Space418.active_step` (proof elided · prova elidida)

```lean
theorem active_step (L : ℕ) (q : DΛ) (v : Dσ) (e : List Simbolo) (s : List Bool)
    (r : List Simbolo) (l d : List Bool) (h : Check L (some q) e s r l d) :
    Bounded L (Turing.TM2.stepAux (decM q) v (pil e s r l d)) := …
```

**theorem** `Space418.step` (proof elided · prova elidida)

```lean
theorem step (L : ℕ) (a b : Cf) (ha : Bounded L a)
    (hab : Turing.TM2.step decM a = some b) : Bounded L b := …
```

**def** `Space418.trace`

```lean
def trace (w : List Simbolo) (k : ℕ) : Option Cf :=
  (flip bind (Turing.TM2.step decM))^[k] (some (Turing.initList decTM w))
```

**theorem** `Space418.invariant` (proof elided · prova elidida)

```lean
theorem invariant (w : List Simbolo) (k : ℕ) (c : Cf) (h : trace w k = some c) :
    Bounded w.length c := …
```

**theorem** `Space418.space_bound` (proof elided · prova elidida)

```lean
theorem space_bound (w : List Simbolo) (k : ℕ) (c : Cf) (h : trace w k = some c) :
    cells c ≤ 2*w.length+1 := …
```

**theorem** `Space418.reaches_double` (proof elided · prova elidida)

> Every input actually reaches twice its length in stack symbols during
>     initialization, even if the formula later accepts immediately.

```lean
theorem reaches_double (w : List Simbolo) :
    ∃ k c, k ≤ w.length+1 ∧ trace w k = some c ∧ cells c = 2*w.length := …
```

### `TGLExt.Residuo418.Stable` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Stable.lean)

**def** `Basin418.core`

```lean
def core (f : Formula) := peeled (orient f)
```

**def** `Basin418.decideName`

```lean
def decideName (f : Formula) := readName (core f)
```

**def** `Basin418.preparation`

```lean
def preparation (m : Nat) := 2*(m+1)*scan m
```

**def** `Basin418.fullBill`

```lean
def fullBill (f : Formula) := preparation (unary f) + reserveName (core f)
```

**def** `Basin418.cap`

```lean
def cap (m leaves : Nat) := preparation m + bound m (binaryReserve m) leaves
```

**theorem** `Basin418.core_iff` (proof elided · prova elidida)

```lean
theorem core_iff (f : Formula) : finiteSAT (core f) ↔ finiteSAT f := …
```

**theorem** `Basin418.correct` (proof elided · prova elidida)

```lean
theorem correct (f : Formula) : decideName f = true ↔ satisfazivel f := …
```

**theorem** `Basin418.stable_cost` (proof elided · prova elidida)

```lean
theorem stable_cost (v : Word) (f : Formula) :
    core (recolor v f) = core f ∧ decideName (recolor v f) = decideName f ∧
    fullBill (recolor v f) = fullBill f := …
```

**theorem** `Basin418.core_size` (proof elided · prova elidida)

```lean
theorem core_size (f : Formula) : unary (core f) ≤ unary f := …
```

**theorem** `Basin418.inherit_cover` (proof elided · prova elidida)

```lean
theorem inherit_cover (f : Formula) (h : List Nat) (a : low h f) : low h (core f) := …
```

**theorem** `Basin418.bounded` (proof elided · prova elidida)

```lean
theorem bounded (f : Formula) (h : List Nat) (a : low h (core f)) (t : Nat)
    (small : 2^(3*h.length) ≤ t) : fullBill f ≤ cap (unary f) t := …
```

**theorem** `Basin418.polynomial_window` (proof elided · prova elidida)

```lean
theorem polynomial_window (f : Formula) (a : Nat) (h : List Nat) (ok : low h (core f))
    (small : 2^h.length ≤ (unary f+1)^a) :
    fullBill f ≤ cap (unary f) (((unary f+1)^a)^3) := …
```

**theorem** `Basin418.stripe_payment` (proof elided · prova elidida)

```lean
theorem stripe_payment (f : Formula) (k : Nat) (h : k ≤ unary f)
    (a : (orient f).all (safe k stripe) = true) :
    fullBill f ≤ cap (unary f) 1 := …
```

**theorem** `Basin418.dense_payment` (proof elided · prova elidida)

```lean
theorem dense_payment (n : Nat) : fullBill (triples n) ≤ cap (unary (triples n)) 8 := …
```

**theorem** `Basin418.twins` (proof elided · prova elidida)

```lean
theorem twins (n : Nat) :
    fullBill (mirrored n) = fullBill (difficult (n+1)) ∧
    fullBill (difficult (n+1)) ≤ cap (unary (difficult (n+1))) 1 := …
```

**theorem** `Basin418.remaining` (proof elided · prova elidida)

```lean
theorem remaining (n : Nat) :
    unary (hard n) = 9*n*n+17*n+36 ∧ decideName (hard n) = false ∧
    2^n ≤ fullBill (hard n) + 1 := …
```

### `TGLExt.Residuo418.Tail` · v419 · 35 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Tail.lean)

**abbrev** `Tail418.Formula`

```lean
abbrev Formula := List (List (ℕ × Bool))
```

**def** `Tail418.taut`

```lean
def taut (i : ℕ) : List (ℕ × Bool) := [(i,true), (i,false)]
```

**def** `Tail418.opposite`

```lean
def opposite (i : ℕ) (t : Formula) : Formula := [(i,true)] :: [(i,false)] :: t
```

**def** `Tail418.cover`

```lean
def cover : ℕ → Formula
  | 0 => []
  | n+1 => taut n :: cover n
```

**def** `Tail418.immediate`

```lean
def immediate (n : ℕ) : Formula := [] :: taut 0 :: taut n :: cover (n+1)
```

**def** `Tail418.early`

```lean
def early (n : ℕ) : Formula := opposite 0 (taut n :: cover (n+1))
```

**def** `Tail418.late`

```lean
def late (n : ℕ) : Formula := opposite n (taut 0 :: cover (n+1))
```

**def** `Tail418.Padding`

```lean
def Padding (t : Formula) : Prop := ∀ C ∈ t, ∃ i, C = taut i
```

**theorem** `Tail418.add_pad` (proof elided · prova elidida)

```lean
theorem add_pad (i : ℕ) (t : Formula) (h : Padding t) : Padding (taut i :: t) := …
```

**theorem** `Tail418.cover_pad` (proof elided · prova elidida)

```lean
theorem cover_pad (n : ℕ) : Padding (cover n) := …
```

**theorem** `Tail418.stable` (proof elided · prova elidida)

```lean
theorem stable (b : Bool) (t : Formula) (h : Padding t) : Padding (fixa b t) := …
```

**theorem** `Tail418.not_stopped` (proof elided · prova elidida)

```lean
theorem not_stopped (i : ℕ) (t : Formula) (h : Padding t) :
    temVazia (opposite i t) = false := …
```

**theorem** `Tail418.stopped` (proof elided · prova elidida)

```lean
theorem stopped (n : ℕ) (t : Formula) : podada n ([] :: t) = (false,1,1) := …
```

**theorem** `Tail418.step_zero` (proof elided · prova elidida)

```lean
theorem step_zero (b : Bool) (t : Formula) :
    fixa b (opposite 0 t) = [] :: fixa b t := …
```

**theorem** `Tail418.step_next` (proof elided · prova elidida)

```lean
theorem step_next (b : Bool) (i : ℕ) (t : Formula) :
    fixa b (opposite (i+1) t) = opposite i (fixa b t) := …
```

**def** `Tail418.nodes`

```lean
def nodes : ℕ → ℕ
  | 0 => 3
  | d+1 => nodes d + nodes d + 1
```

**theorem** `Tail418.nodes_size` (proof elided · prova elidida)

```lean
theorem nodes_size (d : ℕ) : nodes d + 1 = 2^(d+2) := …
```

**theorem** `Tail418.run_depth` (proof elided · prova elidida)

```lean
theorem run_depth (d k : ℕ) (t : Formula) (h : Padding t) :
    podada (k+d+1) (opposite d t) = (false,nodes d,2^(d+1)) := …
```

**theorem** `Tail418.clocks` (proof elided · prova elidida)

```lean
theorem clocks (n : ℕ) :
    podada (n+1) (immediate n) = (false,1,1) ∧
    podada (n+1) (early n) = (false,3,2) ∧
    podada (n+1) (late n) = (false,2^(n+2)-1,2^(n+1)) := …
```

**def** `Tail418.misses`

```lean
def misses (w : List Bool) : Formula → ℕ
  | [] => 0
  | C :: t => (if C.any (fun p => w[p.1]? == some p.2) then 0 else 1) + misses w t
```

**theorem** `Tail418.taut_cost` (proof elided · prova elidida)

```lean
theorem taut_cost (i : ℕ) (w : List Bool) (hi : i < w.length) (t : Formula) :
    misses w (taut i :: t) = misses w t := …
```

**theorem** `Tail418.cover_cost` (proof elided · prova elidida)

```lean
theorem cover_cost (n : ℕ) (w : List Bool) (hn : n ≤ w.length) :
    misses w (cover n) = 0 := …
```

**theorem** `Tail418.opposite_cost` (proof elided · prova elidida)

```lean
theorem opposite_cost (i : ℕ) (w : List Bool) (hi : i < w.length) (t : Formula) :
    misses w (opposite i t) = 1 + misses w t := …
```

**theorem** `Tail418.costs` (proof elided · prova elidida)

```lean
theorem costs (n : ℕ) (w : List Bool) (hw : w.length = n+1) :
    misses w (immediate n) = 1 ∧ misses w (early n) = 1 ∧ misses w (late n) = 1 := …
```

**def** `Tail418.size`

```lean
def size (f : Formula) : ℕ := (codificaSoFormula f).length
```

**theorem** `Tail418.taut_size` (proof elided · prova elidida)

```lean
theorem taut_size (i : ℕ) (f : Formula) :
    size (taut i :: f) = 2*i+3+size f := …
```

**theorem** `Tail418.opposite_size` (proof elided · prova elidida)

```lean
theorem opposite_size (i : ℕ) (f : Formula) :
    size (opposite i f) = 2*i+4+size f := …
```

**theorem** `Tail418.empty_size` (proof elided · prova elidida)

```lean
theorem empty_size (f : Formula) :
    size ([] :: f) = 1+size f := …
```

**theorem** `Tail418.cover_size` (proof elided · prova elidida)

```lean
theorem cover_size (n : ℕ) : size (cover n) = n*n+2*n+2 := …
```

**theorem** `Tail418.sizes` (proof elided · prova elidida)

```lean
theorem sizes (n : ℕ) :
    size (immediate n) = n*n+6*n+12 ∧ size (early n) = n*n+6*n+12 ∧
    size (late n) = n*n+6*n+12 := …
```

**def** `Tail418.cost`

```lean
def cost (m : ℕ) (f : Formula) (a : Fin m → Bool) : ℕ := misses (List.ofFn a) f
```

**theorem** `Tail418.identical_cost` (proof elided · prova elidida)

```lean
theorem identical_cost (n : ℕ) :
    cost (n+1) (immediate n) = (fun _ => 1) ∧
    cost (n+1) (early n) = (fun _ => 1) ∧
    cost (n+1) (late n) = (fun _ => 1) := …
```

**theorem** `Tail418.spectra` (proof elided · prova elidida)

```lean
theorem spectra (n : ℕ) (s : ℝ) :
    particao (cost (n+1) (immediate n)) s = particao (cost (n+1) (late n)) s ∧
    particao (cost (n+1) (early n)) s = particao (cost (n+1) (late n)) s ∧
    cauda (cost (n+1) (immediate n)) s = cauda (cost (n+1) (late n)) s ∧
    cauda (cost (n+1) (early n)) s = cauda (cost (n+1) (late n)) s := …
```

**theorem** `Tail418.constant_spectrum` (proof elided · prova elidida)

```lean
theorem constant_spectrum (n : ℕ) (s : ℝ) :
    cauda (cost (n+1) (late n)) s = (2 : ℝ)^(n+1) * Real.exp (-s) ∧
    particao (cost (n+1) (late n)) s = (2 : ℝ)^(n+1) * Real.exp (-s) := …
```

**theorem** `Tail418.residual_not_determined` (proof elided · prova elidida)

```lean
theorem residual_not_determined (n : ℕ) :
    ¬ ∃ read : ℕ → ((Fin (n+1) → Bool) → ℕ) → ℕ,
      ∀ f : Formula, read (size f) (cost (n+1) f) = (podada (n+1) f).2.2 := …
```

### `TGLExt.Residuo418.Two` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Two.lean)

**def** `Basin418.groups`

```lean
def groups (b : Bool) : Nat → Formula
  | 0 => conflict
  | n+1 => block n true :: (if b then [block n false] else []) ++ groups b n
```

**def** `Basin418.select`

```lean
def select : Nat → List Nat
  | 0 => []
  | n+1 => (3*n+2)::select n
```

**def** `Basin418.tailPair`

```lean
def tailPair (n : Nat) (b : Bool) : Clause := [(3*n+3,b),(3*n+4,b)]
```

**def** `Basin418.high`

```lean
def high (p : Formula) (n : Nat) : Prop := ∀ c ∈ p, ∀ x ∈ c, 3*n+2 ≤ x.1
```

**theorem** `Basin418.down` (proof elided · prova elidida)

```lean
theorem down (p : Formula) (n : Nat) (h : high p (n+1)) : high p n := …
```

**theorem** `Basin418.more` (proof elided · prova elidida)

```lean
theorem more (p : Formula) (n : Nat) (h : high p (n+1)) (s : Bool) :
    high (p ++ [tailPair n s]) n := …
```

**theorem** `Basin418.subset_blocks` (proof elided · prova elidida)

```lean
theorem subset_blocks (b : Bool) (n : Nat) : groups b n ⊆ difficult n := …
```

**theorem** `Basin418.untouched` (proof elided · prova elidida)

```lean
theorem untouched (f : Formula) (i : Nat) (b : Bool)
    (a : ∀ c ∈ f, ∀ p ∈ c, p.1 ≠ i) : fixAt i b f = f := …
```

**theorem** `Basin418.untouched_sign` (proof elided · prova elidida)

```lean
theorem untouched_sign (f : Formula) (v : Word)
    (a : ∀ c ∈ f, ∀ p ∈ c, v p.1 = true) : recolor v f = f := …
```

**theorem** `Basin418.sides` (proof elided · prova elidida)

```lean
theorem sides (p : Formula) (n : Nat) (h : high p (n+1)) (b s : Bool) :
    fixAt (3*n+2) s (p ++ groups b (n+1)) =
      (p ++ (if s then (if b then [tailPair n false] else []) else [tailPair n true])) ++
        groups b n := …
```

**theorem** `Basin418.pair_step` (proof elided · prova elidida)

```lean
theorem pair_step (p : Formula) (n : Nat) (h : high p (n+1)) :
    matchPair (3*n+2) (p ++ groups true (n+1)) := …
```

**theorem** `Basin418.plain_step` (proof elided · prova elidida)

```lean
theorem plain_step (p : Formula) (n : Nat) (h : high p (n+1)) :
    ¬ matchPair (3*n+2) (p ++ groups false (n+1)) := …
```

**theorem** `Basin418.paired_nodes` (proof elided · prova elidida)

```lean
theorem paired_nodes (leaf : Formula → Bool) (n : Nat) (p : Formula) (h : high p n) :
    (folded leaf (select n) (p ++ groups true n)).nodes = n+1 := …
```

**theorem** `Basin418.plain_nodes` (proof elided · prova elidida)

```lean
theorem plain_nodes (leaf : Formula → Bool) (n : Nat) (p : Formula) (h : high p n) :
    (folded leaf (select n) (p ++ groups false n)).nodes + 1 = 2^(n+1) := …
```

### `TGLExt.TM2Ativa418.Barrier` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Barrier.lean)

**theorem** `Active418.costly` (proof elided · prova elidida)

```lean
theorem costly (F : Raw) (hu : ¬ satisfazivel F) :
    Prefix (Turing.initList decTM (codificaSoFormula F)) (2^width F) := …
```

**theorem** `Active418.clock_lower` (proof elided · prova elidida)

```lean
theorem clock_lower (F : Raw) (hu : ¬ satisfazivel F) :
    2^width F ≤ ticks solver F := …
```

**theorem** `Active418.tight_on_unsat` (proof elided · prova elidida)

```lean
theorem tight_on_unsat (F : Raw) (hu : ¬ satisfazivel F) :
    2^width F ≤ ticks solver F ∧ ticks solver F ≤ cost (lengthOf F) (width F) := …
```

**theorem** `Active418.no_polynomial` (proof elided · prova elidida)

```lean
theorem no_polynomial (p : Polynomial ℕ) :
    ∃ n, p.eval (lengthIn (pairs n)) < ticks solver (pairs n) := …
```

**theorem** `Active418.no_uniform_stationarity` (proof elided · prova elidida)

```lean
theorem no_uniform_stationarity (p : Polynomial ℕ) :
    ∃ n, passoDaFita solver.tm (path solver (pairs n) (p.eval (lengthIn (pairs n)))) ≠
      path solver (pairs n) (p.eval (lengthIn (pairs n))) := …
```

**theorem** `Active418.no_second_jump` (proof elided · prova elidida)

```lean
theorem no_second_jump (p : Polynomial ℕ) (hp : ∀ f, 0 < p.eval (lengthIn f)) :
    ∃ n, Send418.Jump solver p (pairs n) 0 ∧ ¬ Send418.Jump solver p (pairs n) 1 := …
```

**theorem** `Active418.no_realization` (proof elided · prova elidida)

```lean
theorem no_realization : ¬ Nonempty (IALDUmaTransicao solver) := …
```

### `TGLExt.TM2Ativa418.Bench` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Bench.lean)

**def** `Active418.evaluate`

```lean
def evaluate : ℕ → Cf → ℕ → ℕ → Option (ℕ × ℕ × List Bool)
  | 0, _, _, _ => none
  | k+1, x, t, v =>
    match Turing.TM2.step decM x with
    | none => some (t,v,x.stk .sai)
    | some y => evaluate k y (t+1) (if x.l = some .dec then v+1 else v)
```

**def** `Active418.demo`

```lean
def demo (F : Raw) :=
  let w := codificaSoFormula F
  (w.length,evaluate 20000 (cf .ini none none false false true w [] [] []) 0 0)
```

**def** `Active418.sample`

```lean
def sample : ℕ → Raw
  | 0 => []
  | n+1 => [(n,true)]::[(n,false)]::sample n
```

### `TGLExt.TM2Ativa418.Capacity` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Capacity.lean)

**def** `Active418.kind`

```lean
def kind (ps : List Lit) (i : ℕ) : Slot :=
  if (i,true) ∈ ps then (if (i,false) ∈ ps then lo else pos)
  else if (i,false) ∈ ps then neg else blank
```

**theorem** `Active418.kind_cons` (proof elided · prova elidida)

```lean
theorem kind_cons (p : Lit) (ps : List Lit) (i : ℕ) :
    kind (p::ps) i = if i = p.1 then mark (kind ps i) p.2 else kind ps i := …
```

**theorem** `Active418.get_adjust` (proof elided · prova elidida)

```lean
theorem get_adjust (d : List Slot) (p : Lit) (i : ℕ) :
    (adjust d p)[i]? = if i = p.1 then d[i]?.map (fun z => mark z p.2) else d[i]? := …
```

**theorem** `Active418.table_at` (proof elided · prova elidida)

```lean
theorem table_at (F : Raw) (i : ℕ) (h : i < (codificaSoFormula F).length) :
    (table F)[i]? = some (kind F.flatten i) := …
```

**theorem** `Active418.no_high` (proof elided · prova elidida)

```lean
theorem no_high (F : Raw) : hi ∉ table F := …
```

**theorem** `Active418.ready` (proof elided · prova elidida)

```lean
theorem ready (d : List Slot) (h : hi ∉ d) : d.map reset = d ∧ rank d = 0 := …
```

**def** `Active418.fillOne`

```lean
def fillOne (a : Slot) (b : Bool) : Slot := if a = lo ∧ b then hi else a
```

**def** `Active418.fill`

```lean
def fill : List Slot → List Bool → List Slot
  | [], _ => []
  | d, [] => d
  | a::d, b::bs => fillOne a b :: fill d bs
```

**theorem** `Active418.fill_reset` (proof elided · prova elidida)

```lean
theorem fill_reset (d : List Slot) (bs : List Bool) :
    (fill d bs).map reset = d.map reset := …
```

**theorem** `Active418.fill_at` (proof elided · prova elidida)

```lean
theorem fill_at (d : List Slot) (bs : List Bool) (i : ℕ) (a : Slot) (b : Bool)
    (hd : d[i]? = some a) (hx : bs[i]? = some b) :
    (fill d bs)[i]? = some (fillOne a b) := …
```

**theorem** `Active418.pure_preserves` (proof elided · prova elidida)

```lean
theorem pure_preserves (ps : List Lit) (i : ℕ) (b : Bool) (h : (i,b) ∈ ps) :
    value (fillOne (kind ps i) b) = b := …
```

**theorem** `Active418.complete` (proof elided · prova elidida)

```lean
theorem complete (F : Raw) (sat : satisfazivel F) :
    ∃ d : List Slot, d.map reset = table F ∧ verificaNaFita F (d.map value) = true := …
```

**theorem** `Active418.count_at` (proof elided · prova elidida)

```lean
theorem count_at (d : List Slot) (start : ℕ) (s : Finset ℕ)
    (hs : ∀ j ∈ s, start ≤ j)
    (h : ∀ i, start+i ∈ s ↔ d[i]? = some lo ∨ d[i]? = some hi) :
    count d = s.card := …
```

**theorem** `Active418.mixed_bound` (proof elided · prova elidida)

```lean
theorem mixed_bound (F : Raw) (i : ℕ) (h : i ∈ mixedSet F) :
    i < (codificaSoFormula F).length := …
```

**theorem** `Active418.count_eq` (proof elided · prova elidida)

```lean
theorem count_eq (F : Raw) : count (table F) = (mixedSet F).card := …
```

**theorem** `Active418.capacity` (proof elided · prova elidida)

```lean
theorem capacity (F : Raw) : (mixedSet F).card ≤ Nat.sqrt (codificaSoFormula F).length := …
```

### `TGLExt.TM2Ativa418.Cells` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Cells.lean)

**abbrev** `Active418.Lit`

```lean
abbrev Lit := ℕ × Bool
```

**abbrev** `Active418.Raw`

```lean
abbrev Raw := List (List Lit)
```

**inductive** `Active418.Slot`

```lean
inductive Slot where
  | blank | pos | neg | lo | hi
  deriving DecidableEq, Fintype
```

**def** `Active418.value`

```lean
def value : Slot → Bool
  | pos | hi => true
  | _ => false
```

**def** `Active418.reset`

```lean
def reset : Slot → Slot
  | hi => lo
  | x => x
```

**def** `Active418.mark`

```lean
def mark : Slot → Bool → Slot
  | blank, true => pos
  | blank, false => neg
  | pos, true => pos
  | neg, false => neg
  | _, _ => lo
```

**def** `Active418.adjust`

```lean
def adjust : List Slot → Lit → List Slot
  | [], _ => []
  | x::xs, (0,b) => mark x b :: xs
  | x::xs, (i+1,b) => x :: adjust xs (i,b)
```

**def** `Active418.table`

```lean
def table (F : Raw) :=
  F.flatten.foldr (fun p d => adjust d p) (List.replicate (codificaSoFormula F).length blank)
```

**def** `Active418.count`

```lean
def count : List Slot → ℕ
  | [] => 0
  | lo :: t | hi :: t => 1 + count t
  | _ :: t => count t
```

**def** `Active418.rank`

```lean
def rank : List Slot → ℕ
  | [] => 0
  | lo :: t => 2 * rank t
  | hi :: t => 1 + 2*rank t
  | _ :: t => rank t
```

**theorem** `Active418.rank_lt` (proof elided · prova elidida)

```lean
theorem rank_lt (d : List Slot) : rank d < 2 ^ count d := …
```

**theorem** `Active418.count_reset` (proof elided · prova elidida)

```lean
theorem count_reset (d : List Slot) : count (d.map reset) = count d := …
```

**theorem** `Active418.rank_id` (proof elided · prova elidida)

```lean
theorem rank_id (u v : List Slot) (hm : u.map reset = v.map reset)
    (hv : rank u = rank v) : u = v := …
```

**theorem** `Active418.adjust_length` (proof elided · prova elidida)

```lean
theorem adjust_length (d : List Slot) (p : Lit) : (adjust d p).length = d.length := …
```

**theorem** `Active418.table_length` (proof elided · prova elidida)

```lean
theorem table_length (F : Raw) : (table F).length = (codificaSoFormula F).length := …
```

### `TGLExt.TM2Ativa418.Checkpoints` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Checkpoints.lean)

**def** `Active418.budget`

```lean
noncomputable def budget (k : ℕ) : Polynomial ℕ :=
  (X + 1)^k * (C 6 * X + C 4) + C 8 * X + C 10
```

**theorem** `Active418.evaluation` (proof elided · prova elidida)

```lean
theorem evaluation (k L : ℕ) :
    (budget k).eval L = (L+1)^k*(6*L+4)+8*L+10 := …
```

**theorem** `Active418.universal_stationarity` (proof elided · prova elidida)

```lean
theorem universal_stationarity (F : Raw) :
    passoDaFita solver.tm (path solver F (tempo (lengthIn F))) =
      path solver F (tempo (lengthIn F)) := …
```

**theorem** `Active418.bounded_ticks` (proof elided · prova elidida)

```lean
theorem bounded_ticks (k : ℕ) (F : Raw) (hw : 2^width F ≤ (lengthIn F+1)^k) :
    ticks solver F ≤ (budget k).eval (lengthIn F) := …
```

**theorem** `Active418.polynomial_checkpoint` (proof elided · prova elidida)

```lean
theorem polynomial_checkpoint (k : ℕ) (F : Raw) (hw : 2^width F ≤ (lengthIn F+1)^k) :
    Send418.Jump solver (budget k) F 0 ∧ Send418.Jump solver (budget k) F 1 ∧
    passoDaFita solver.tm (path solver F ((budget k).eval (lengthIn F))) =
      path solver F ((budget k).eval (lengthIn F)) := …
```

**def** `Active418.output`

```lean
noncomputable def output (F : Raw) (i : ℕ) : List Bool :=
  (path solver F i).stk DK.sai
```

**theorem** `Active418.result_at` (proof elided · prova elidida)

```lean
theorem result_at (F : Raw) (i : ℕ) (h : ticks solver F ≤ i) :
    output F i = [decideSAT F] := …
```

**theorem** `Active418.absolute_output` (proof elided · prova elidida)

```lean
theorem absolute_output (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m : ℝ)) (F : Raw) (i : ℕ) (h : ticks solver F ≤ i) :
    output F i = [true] ↔ 2 ≤ respostaPsibitFormula c m F := …
```

**theorem** `Active418.ratio_output` (proof elided · prova elidida)

```lean
theorem ratio_output (c : TGLCoupling) (m : ℕ) (hm : (1-c.beta)^m ≤ 1/2)
    (F : Raw) (z : ℝ) (err : |z-razaoPsibitFormula c m F| ≤ 2*c.beta/5)
    (i : ℕ) (h : ticks solver F ≤ i) :
    output F i = [true] ↔ 1-3*c.beta/5 < z := …
```

### `TGLExt.TM2Ativa418.Criterion` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Criterion.lean)

**theorem** `Active418.early_mono` (proof elided · prova elidida)

```lean
theorem early_mono (F : Raw) {u v : ℕ} (hu : u ≤ v) (h : early F u) : early F v := …
```

**def** `Active418.allowance`

```lean
noncomputable def allowance (p : Polynomial ℕ) := p*(C 6*X+C 4)+C 8*X+C 10
```

**theorem** `Active418.allowance_eq` (proof elided · prova elidida)

```lean
theorem allowance_eq (p : Polynomial ℕ) (L : ℕ) :
    (allowance p).eval L = work L (p.eval L) := …
```

**theorem** `Active418.criterion` (proof elided · prova elidida)

```lean
theorem criterion (domain : Raw → Prop) :
    (∃ q : Polynomial ℕ, ∀ F, domain F →
      0 < q.eval (lengthIn F) ∧ Send418.Jump solver q F 1) ↔
    (∃ p : Polynomial ℕ, ∀ F, domain F → early F (p.eval (lengthIn F))) := …
```

**theorem** `Active418.first_success` (proof elided · prova elidida)

```lean
theorem first_success (F : Raw)
    (h : verificaNaFita F ((table F).map value) = true) :
    ticks solver F ≤ 14*lengthIn F+14 := …
```

### `TGLExt.TM2Ativa418.Early` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Early.lean)

**abbrev** `Active418.deciding`

```lean
abbrev deciding (F : Raw) (d : List Slot) (sg : Bool) :=
  cf .dec none none sg false (verificaNaFita F (d.map value)) [Simbolo.sep]
    (codificaFormula F).reverse [] d
```

**def** `Active418.early`

```lean
def early (F : Raw) (u : ℕ) : Prop :=
  2^width F ≤ u ∨ ∃ x : List Slot, x.map reset = table F ∧
    rank x < u ∧ verificaNaFita F (x.map value) = true
```

**theorem** `Active418.advance` (proof elided · prova elidida)

```lean
theorem advance (F : Raw) (d : List Slot) (sg : Bool)
    (hl : d.length = lengthOf F) (hr : rank d + 1 < 2^count d)
    (bad : verificaNaFita F (d.map value) = false) :
    ∃ v : List Slot, ∃ sg' : Bool, v.map reset = d.map reset ∧ rank v = rank d + 1 ∧
      Runs (6*lengthOf F+4) (deciding F d sg) (deciding F v sg') ∧
      ∀ n, Prefix (deciding F v sg') n → Prefix (deciding F d sg) (n+1) := …
```

**theorem** `Active418.near` (proof elided · prova elidida)

```lean
theorem near (F : Raw) (x : List Slot) (hit : verificaNaFita F (x.map value) = true) (n : ℕ) :
    ∀ (d : List Slot) (sg : Bool), d.length = lengthOf F → x.map reset = d.map reset →
      rank d + n = rank x →
      Runs ((n+1)*(6*lengthOf F+4)+2*lengthOf F+5)
        (deciding F d sg) (Turing.haltList decTM [true]) := …
```

**def** `Active418.work`

```lean
def work (L u : ℕ) := u*(6*L+4)+8*L+10
```

**theorem** `Active418.early_upper` (proof elided · prova elidida)

```lean
theorem early_upper (F : Raw) (u : ℕ) (h : early F u) :
    (solver.outputsFun F).toEvalsTo.steps ≤ work (lengthOf F) u := …
```

**theorem** `Active418.late` (proof elided · prova elidida)

```lean
theorem late (F : Raw) (u : ℕ) (h : ¬early F u) (n : ℕ) :
    ∀ (d : List Slot) (sg : Bool), d.map reset = table F → rank d+n = u →
      Prefix (deciding F d sg) n := …
```

**theorem** `Active418.early_necessary` (proof elided · prova elidida)

```lean
theorem early_necessary (F : Raw) :
    early F ((solver.outputsFun F).toEvalsTo.steps+1) := …
```

### `TGLExt.TM2Ativa418.Family` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Family.lean)

**abbrev** `Active418.Input`

```lean
abbrev Input := List (List (ℕ × Bool))
```

**def** `Active418.pairs`

```lean
def pairs : ℕ → Input
  | 0 => [[(0,true)],[(0,false)]]
  | n+1 => [(n+1,true)]::[(n+1,false)]::pairs n
```

**theorem** `Active418.contradictory` (proof elided · prova elidida)

```lean
theorem contradictory (n : ℕ) : ¬ satisfazivel (pairs n) := …
```

**theorem** `Active418.occur` (proof elided · prova elidida)

```lean
theorem occur (n i : ℕ) (b : Bool) : (i,b) ∈ (pairs n).flatten ↔ i ≤ n := …
```

**theorem** `Active418.all_mixed` (proof elided · prova elidida)

```lean
theorem all_mixed (n : ℕ) : (mixedSet (pairs n)).card = n+1 := …
```

**theorem** `Active418.pair_cost` (proof elided · prova elidida)

```lean
theorem pair_cost (n : ℕ) : (codificaSoFormula (pairs n)).length = n^2 + 5*n + 6 := …
```

**theorem** `Active418.beats` (proof elided · prova elidida)

```lean
theorem beats (p : Polynomial ℕ) :
    ∃ n, p.eval (codificaSoFormula (pairs n)).length < 2^(mixedSet (pairs n)).card := …
```

### `TGLExt.TM2Ativa418.Lower` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Lower.lean)

**abbrev** `Active418.machine`

```lean
abbrev machine := Turing.TM2.step decM
```

**def** `Active418.Prefix`

> Some real prefix of the deterministic computation is at least this long.

```lean
def Prefix (a : Cf) (n : ℕ) : Prop :=
  ∃ b : Cf, ∃ h : EvalsTo machine a (some b), n ≤ h.steps
```

**theorem** `Active418.start` (proof elided · prova elidida)

```lean
theorem start (a : Cf) : Prefix a 0 := …
```

**theorem** `Active418.join` (proof elided · prova elidida)

```lean
theorem join {a b : Cf} {n p : ℕ} (h : Runs p a b) (q : Prefix b n) :
    Prefix a n := …
```

**theorem** `Active418.charge` (proof elided · prova elidida)

> A change of control label costs at least one actual step even if the
>     inherited proof of reachability provides only an upper bound.

```lean
theorem charge {a b : Cf} {n p : ℕ} (h : Runs p a b) (hne : a.l ≠ b.l)
    (q : Prefix b n) : Prefix a (n+1) := …
```

**theorem** `Active418.long_search` (proof elided · prova elidida)

```lean
theorem long_search (F : Raw) (hu : ¬ satisfazivel F) (n : ℕ) :
    ∀ (d : List Slot) (sg : Bool), rank d + n = 2^count d →
    Prefix (cf .dec none none sg false (verificaNaFita F (d.map value))
      [Simbolo.sep] (codificaFormula F).reverse [] d) n := …
```

**theorem** `Active418.prefix_le_halt` (proof elided · prova elidida)

```lean
theorem prefix_le_halt {a b : Cf} {n : ℕ} (q : Prefix a n) (stop : machine b = none)
    (run : EvalsTo machine a (some b)) : n ≤ run.steps := …
```

### `TGLExt.TM2Ativa418.Machine` · v419 · 61 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Machine.lean)

**inductive** `Active418.DK`

```lean
inductive DK : Type
  | ent | sai | rev | esq | dir
  deriving DecidableEq, Fintype
```

**def** `Active418.DΓ`

```lean
@[reducible] def DΓ : DK → Type
  | .ent => Simbolo
  | .sai => Bool
  | .rev => Simbolo
  | .esq => Slot
  | .dir => Slot
```

**inductive** `Active418.DΛ`

```lean
inductive DΛ : Type
  | ini | survey | back | rst | lit | tiq | vol | dec | inc | vol2 | lim1 | lim2 | lim3 | lim4 | fim
  deriving DecidableEq, Fintype
```

**structure** `Active418.Dσ`

```lean
structure Dσ : Type where
  sym : Option Simbolo
  bit : Option Slot
  sign : Bool
  cs : Bool
  ok : Bool
```

**def** `Active418.dσEquiv`

```lean
def dσEquiv : Dσ ≃ Option Simbolo × Option Slot × Bool × Bool × Bool where
  toFun s := (s.sym, s.bit, s.sign, s.cs, s.ok)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2⟩
  left_inv s := by cases s; rfl
  right_inv _ := rfl
```

**instance** `(instance)`

```lean
instance : Fintype Dσ := Fintype.ofEquiv _ dσEquiv.symm
```

**def** `Active418.dInit`

```lean
def dInit : Dσ := ⟨none, none, false, false, true⟩
```

**def** `Active418.ehTick`

```lean
def ehTick : Option Simbolo → Bool
  | some .tick => true
  | _ => false
```

**def** `Active418.ehLitT`

```lean
def ehLitT : Option Simbolo → Bool
  | some .litT => true
  | _ => false
```

**def** `Active418.ehLitF`

```lean
def ehLitF : Option Simbolo → Bool
  | some .litF => true
  | _ => false
```

**def** `Active418.ehFimC`

```lean
def ehFimC : Option Simbolo → Bool
  | some .fimC => true
  | _ => false
```

**def** `Active418.ehFimF`

```lean
def ehFimF : Option Simbolo → Bool
  | some .fimF => true
  | _ => false
```

**def** `Active418.bate`

```lean
def bate (x : Option Slot) (b : Bool) := x.map value == some b
```

**def** `Active418.canFlip`

```lean
def canFlip : Option Slot → Bool
  | some lo => true
  | _ => false
```

**def** `Active418.decM`

```lean
def decM : DΛ → Turing.TM2.Stmt DΓ DΛ Dσ
  | .ini =>
      Turing.TM2.Stmt.pop DK.ent (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => s.sym.isSome)
          (Turing.TM2.Stmt.push DK.rev (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.push DK.dir (fun _ => Slot.blank)
              (Turing.TM2.Stmt.goto fun _ => DΛ.ini)))
          (Turing.TM2.Stmt.goto fun _ => DΛ.survey))

  | .survey =>
    pop DK.rev (fun s x => {s with sym := x})
      (branch (fun s => s.sym.isSome)
        (push DK.ent (fun s => s.sym.getD Simbolo.tick)
          (branch (fun s => ehTick s.sym)
            (pop DK.dir (fun s x => {s with bit := x})
              (branch (fun s => s.bit.isSome)
                (push DK.esq (fun s => s.bit.getD blank) (goto fun _ => DΛ.survey))
                (goto fun _ => DΛ.survey)))
            (branch (fun s => ehLitT s.sym || ehLitF s.sym)
              (pop DK.dir (fun s x => {s with bit := x})
                (branch (fun s => s.bit.isSome)
                  (push DK.dir (fun s => mark (s.bit.getD blank) (ehLitT s.sym))
                    (load (fun _ => dInit) (goto fun _ => DΛ.back)))
                  (load (fun _ => dInit) (goto fun _ => DΛ.back))))
              (load (fun _ => dInit) (goto fun _ => DΛ.survey)))))
        (load (fun _ => dInit) (goto fun _ => DΛ.lit)))
  | .back =>
    pop DK.esq (fun s x => {s with bit := x})
      (branch (fun s => s.bit.isSome)
        (push DK.dir (fun s => s.bit.getD blank) (goto fun _ => DΛ.back))
        (goto fun _ => DΛ.survey))
  | .rst =>
      Turing.TM2.Stmt.pop DK.rev (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => s.sym.isSome)
          (Turing.TM2.Stmt.push DK.ent (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.goto fun _ => DΛ.rst))
          (Turing.TM2.Stmt.load (fun s => ⟨none, none, s.sign, false, true⟩)
            (Turing.TM2.Stmt.goto fun _ => DΛ.lit)))
  | .lit =>
      Turing.TM2.Stmt.pop DK.ent (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => ehLitT s.sym)
          (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.litT)
            (Turing.TM2.Stmt.load (fun s => ⟨none, none, true, s.cs, s.ok⟩)
              (Turing.TM2.Stmt.goto fun _ => DΛ.tiq)))
          (Turing.TM2.Stmt.branch (fun s => ehLitF s.sym)
            (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.litF)
              (Turing.TM2.Stmt.load (fun s => ⟨none, none, false, s.cs, s.ok⟩)
                (Turing.TM2.Stmt.goto fun _ => DΛ.tiq)))
            (Turing.TM2.Stmt.branch (fun s => ehFimC s.sym)
              (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.fimC)
                (Turing.TM2.Stmt.load (fun s => ⟨none, none, s.sign, false, s.cs && s.ok⟩)
                  (Turing.TM2.Stmt.goto fun _ => DΛ.lit)))
              (Turing.TM2.Stmt.branch (fun s => ehFimF s.sym)
                (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.fimF)
                  (Turing.TM2.Stmt.load (fun s => ⟨none, none, s.sign, s.cs, s.ok⟩)
                    (Turing.TM2.Stmt.goto fun _ => DΛ.dec)))
                (Turing.TM2.Stmt.goto fun _ => DΛ.dec)))))
  | .tiq =>
      Turing.TM2.Stmt.pop DK.ent (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => ehTick s.sym)
          (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.tick)
            (Turing.TM2.Stmt.pop DK.dir (fun s o => { s with bit := o })
              (Turing.TM2.Stmt.branch (fun s => s.bit.isSome)
                (Turing.TM2.Stmt.push DK.esq (fun s => s.bit.getD blank)
                  (Turing.TM2.Stmt.goto fun _ => DΛ.tiq))
                (Turing.TM2.Stmt.goto fun _ => DΛ.tiq))))
          (Turing.TM2.Stmt.push DK.ent (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.peek DK.dir (fun s o => ⟨none, none, s.sign, bate o s.sign || s.cs, s.ok⟩)
              (Turing.TM2.Stmt.goto fun _ => DΛ.vol))))
  | .vol =>
      Turing.TM2.Stmt.pop DK.esq (fun s o => { s with bit := o })
        (Turing.TM2 …
```

**def** `Active418.decTM`

```lean
@[reducible] def decTM : Turing.FinTM2 where
  K := DK
  k₀ := DK.ent
  k₁ := DK.sai
  Γ := DΓ
  Λ := DΛ
  main := DΛ.ini
  σ := Dσ
  initialState := dInit
  m := decM
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
```

**abbrev** `Active418.Cf`

```lean
abbrev Cf := Turing.TM2.Cfg DΓ DΛ Dσ
```

**def** `Active418.pil`

```lean
def pil (e : List Simbolo) (s : List Bool) (r : List Simbolo) (l d : List Slot) :
    ∀ k : DK, List (DΓ k)
  | .ent => e
  | .sai => s
  | .rev => r
  | .esq => l
  | .dir => d
```

**def** `Active418.cf`

```lean
@[reducible] def cf (lb : DΛ) (sy : Option Simbolo) (bi : Option Slot) (sg c o : Bool)
    (e r : List Simbolo) (l d : List Slot) : Cf :=
  ⟨some lb, ⟨sy, bi, sg, c, o⟩, pil e [] r l d⟩
```

**def** `Active418.Runs`

```lean
def Runs (n : ℕ) (a b : Cf) : Prop :=
  Nonempty (StateTransition.EvalsToInTime (Turing.TM2.step decM) a (some b) n)
```

**theorem** `Active418.Runs.refl` (proof elided · prova elidida)

```lean
theorem refl (a : Cf) : Runs 0 a a := …
```

**theorem** `Active418.Runs.one` (proof elided · prova elidida)

```lean
theorem one (h : Turing.TM2.step decM a = some b) : Runs 1 a b := …
```

**theorem** `Active418.Runs.trans` (proof elided · prova elidida)

```lean
theorem trans (h : Runs n a b) (g : Runs m b c) : Runs (n + m) a c := …
```

**theorem** `Active418.Runs.mono` (proof elided · prova elidida)

```lean
theorem mono (h : Runs n a b) (le : n ≤ m) : Runs m a b := …
```

**theorem** `Active418.Runs.conv` (proof elided · prova elidida)

```lean
theorem conv {a' b' : Cf} (h : Runs n a b) (ha : a = a') (hb : b = b') (le : n ≤ m) :
    Runs m a' b' := …
```

**theorem** `Active418.cfg_eq` (proof elided · prova elidida)

```lean
theorem cfg_eq {c : Cf} {l' : Option DΛ} {s' : Dσ} {S' : ∀ k, List (DΓ k)}
    (hl : c.l = l') (hs : c.var = s') (hS : ∀ k, c.stk k = S' k) : c = ⟨l', s', S'⟩ := …
```

**theorem** `Active418.um` (proof elided · prova elidida)

```lean
theorem um {lb : DΛ} {s : Dσ} {S : ∀ k, List (DΓ k)} {l' : Option DΛ} {s' : Dσ}
    {S' : ∀ k, List (DΓ k)}
    (hl : (Turing.TM2.stepAux (decM lb) s S).l = l')
    (hs : (Turing.TM2.stepAux (decM lb) s S).var = s')
    (hS : ∀ k, (Turing.TM2.stepAux (decM lb) s S).stk k = S' k) :
    Runs 1 (⟨some lb, s, S⟩ : Cf) ⟨l', s', S'⟩ := …
```

**theorem** `Active418.cf_congr` (proof elided · prova elidida)

```lean
theorem cf_congr {lb : DΛ} {sy : Option Simbolo} {bi : Option Slot} {sg : Bool}
    {c c' o o' : Bool} {e e' r r' : List Simbolo} {l l' d d' : List Slot}
    (hc : c = c') (ho : o = o') (he : e = e') (hr : r = r') (hl : l = l') (hd : d = d') :
    cf lb sy bi sg c o e r l d = cf lb sy bi sg c' o' e' r' l' d' := …
```

**theorem** `Active418.rep_passa` (proof elided · prova elidida)

```lean
theorem rep_passa {α : Type} (j : ℕ) (a : α) (r : List α) :
    List.replicate (j + 1) a ++ r = List.replicate j a ++ (a :: r) := …
```

**theorem** `Active418.rev_passa` (proof elided · prova elidida)

```lean
theorem rev_passa {α : Type} (b : α) (t l : List α) :
    (b :: t).reverse ++ l = t.reverse ++ (b :: l) := …
```

**theorem** `Active418.cabeca_drop`

```lean
theorem cabeca_drop : ∀ (d : List Slot) (i : ℕ), (d.drop i).head? = d[i]?
  | [], i => by simp
  | b :: r, 0 => by simp
  | b :: r, i + 1 => by simp
```

**theorem** `Active418.ou3` (proof elided · prova elidida)

```lean
theorem ou3 (a b c : Bool) : (b || (a || c)) = ((a || b) || c) := …
```

**theorem** `Active418.e3` (proof elided · prova elidida)

```lean
theorem e3 (a b c : Bool) : (b && (a && c)) = ((a && b) && c) := …
```

**theorem** `Active418.verifica_eq` (proof elided · prova elidida)

```lean
theorem verifica_eq (F : Raw) (bs : List Slot) :
    verificaNaFita F (bs.map value) = F.all (fun C => C.any (fun p => bate bs[p.1]? p.2)) := …
```

**theorem** `Active418.ini_laco` (proof elided · prova elidida)

```lean
theorem ini_laco (w : List Simbolo) : ∀ (sy : Option Simbolo) (r : List Simbolo) (d : List Slot),
    Runs (w.length + 1) (cf .ini sy none false false true w r [] d)
      (cf .survey none none false false true [] (w.reverse ++ r) []
        (List.replicate w.length blank ++ d)) := …
```

**theorem** `Active418.rst_laco` (proof elided · prova elidida)

```lean
theorem rst_laco (r : List Simbolo) : ∀ (sy : Option Simbolo) (sg c o : Bool) (e : List Simbolo)
    (d : List Slot),
    Runs (r.length + 1) (cf .rst sy none sg c o e r [] d)
      (cf .lit none none sg false true (r.reverse ++ e) [] [] d) := …
```

**theorem** `Active418.lit_C` (proof elided · prova elidida)

```lean
theorem lit_C (sg c o : Bool) (e r : List Simbolo) (d : List Slot) :
    Runs 1 (cf .lit none none sg c o (Simbolo.fimC :: e) r [] d)
      (cf .lit none none sg false (c && o) e (Simbolo.fimC :: r) [] d) := …
```

**theorem** `Active418.lit_Fim` (proof elided · prova elidida)

```lean
theorem lit_Fim (sg c o : Bool) (e r : List Simbolo) (d : List Slot) :
    Runs 1 (cf .lit none none sg c o (Simbolo.fimF :: e) r [] d)
      (cf .dec none none sg c o e (Simbolo.fimF :: r) [] d) := …
```

**theorem** `Active418.tiq_laco` (proof elided · prova elidida)

```lean
theorem tiq_laco (j : ℕ) : ∀ (sy : Option Simbolo) (bi : Option Slot) (x : Simbolo)
    (_ : ehTick (some x) = false) (e r : List Simbolo) (l d : List Slot) (sg c o : Bool),
    Runs (j + 1) (cf .tiq sy bi sg c o (List.replicate j Simbolo.tick ++ x :: e) r l d)
      (cf .vol none none sg (bate (d.drop j).head? sg || c) o (x :: e)
        (List.replicate j Simbolo.tick ++ r) ((d.take j).reverse ++ l) (d.drop j)) := …
```

**theorem** `Active418.vol_laco` (proof elided · prova elidida)

```lean
theorem vol_laco (l : List Slot) : ∀ (bi : Option Slot) (d : List Slot) (sg c o : Bool)
    (e r : List Simbolo),
    Runs (l.length + 1) (cf .vol none bi sg c o e r l d)
      (cf .lit none none sg c o e r [] (l.reverse ++ d)) := …
```

**theorem** `Active418.lit_bloco` (proof elided · prova elidida)

```lean
theorem lit_bloco (i : ℕ) (s : Bool) (x : Simbolo) (hx : ehTick (some x) = false)
    (e r : List Simbolo) (d : List Slot) (sg c o : Bool) :
    Runs (3 * i + 3) (cf .lit none none sg c o (codificaLiteral (i, s) ++ x :: e) r [] d)
      (cf .lit none none s (bate d[i]? s || c) o (x :: e)
        ((codificaLiteral (i, s)).reverse ++ r) [] d) := …
```

**theorem** `Active418.prox_nao_tick` (proof elided · prova elidida)

```lean
theorem prox_nao_tick (C : List (ℕ × Bool)) (e : List Simbolo) :
    ∃ x e', C.flatMap codificaLiteral ++ Simbolo.fimC :: e = x :: e' ∧
      ehTick (some x) = false := …
```

**theorem** `Active418.comp_literal` (proof elided · prova elidida)

```lean
theorem comp_literal (q : ℕ × Bool) : (codificaLiteral q).length = q.1 + 1 := …
```

**theorem** `Active418.lits_bloco` (proof elided · prova elidida)

```lean
theorem lits_bloco (C : List (ℕ × Bool)) : ∀ (e r : List Simbolo) (d : List Slot) (sg c o : Bool),
    ∃ sg' : Bool, Runs (3 * (C.flatMap codificaLiteral).length)
      (cf .lit none none sg c o (C.flatMap codificaLiteral ++ Simbolo.fimC :: e) r [] d)
      (cf .lit none none sg' (C.any (fun p => bate d[p.1]? p.2) || c) o (Simbolo.fimC :: e)
        ((C.flatMap codificaLiteral).reverse ++ r) [] d) := …
```

**theorem** `Active418.comp_clausula` (proof elided · prova elidida)

```lean
theorem comp_clausula (C : List (ℕ × Bool)) :
    (codificaClausula C).length = (C.flatMap codificaLiteral).length + 1 := …
```

**theorem** `Active418.clausula_bloco` (proof elided · prova elidida)

```lean
theorem clausula_bloco (C : List (ℕ × Bool)) (e r : List Simbolo) (d : List Slot) (sg o : Bool) :
    ∃ sg' : Bool, Runs (3 * (codificaClausula C).length)
      (cf .lit none none sg false o (codificaClausula C ++ e) r [] d)
      (cf .lit none none sg' false (C.any (fun p => bate d[p.1]? p.2) && o) e
        ((codificaClausula C).reverse ++ r) [] d) := …
```

**theorem** `Active418.clausulas_bloco` (proof elided · prova elidida)

```lean
theorem clausulas_bloco (F : List (List (ℕ × Bool))) : ∀ (e r : List Simbolo) (d : List Slot)
    (sg o : Bool),
    ∃ sg' : Bool, Runs (3 * (F.flatMap codificaClausula).length)
      (cf .lit none none sg false o (F.flatMap codificaClausula ++ e) r [] d)
      (cf .lit none none sg' false
        (F.all (fun C => C.any (fun p => bate d[p.1]? p.2)) && o) e
        ((F.flatMap codificaClausula).reverse ++ r) [] d) := …
```

**theorem** `Active418.comp_formula` (proof elided · prova elidida)

```lean
theorem comp_formula (F : List (List (ℕ × Bool))) :
    (codificaFormula F).length = (F.flatMap codificaClausula).length + 1 := …
```

**theorem** `Active418.varredura` (proof elided · prova elidida)

```lean
theorem varredura (F : List (List (ℕ × Bool))) (d : List Slot) (sg : Bool) :
    ∃ sg' : Bool, Runs (3 * (codificaFormula F).length)
      (cf .lit none none sg false true (codificaFormula F ++ [Simbolo.sep]) [] [] d)
      (cf .dec none none sg' false (verificaNaFita F (d.map value)) [Simbolo.sep]
        (codificaFormula F).reverse [] d) := …
```

**theorem** `Active418.rodada` (proof elided · prova elidida)

```lean
theorem rodada (F : List (List (ℕ × Bool))) (d : List Slot) (sg c o : Bool)
    (e r : List Simbolo) (he : r.reverse ++ e = codificaFormula F ++ [Simbolo.sep]) :
    ∃ sg' : Bool, Runs (r.length + 1 + 3 * (codificaFormula F).length)
      (cf .rst none none sg c o e r [] d)
      (cf .dec none none sg' false (verificaNaFita F (d.map value)) [Simbolo.sep]
        (codificaFormula F).reverse [] d) := …
```

**theorem** `Active418.dec_sim` (proof elided · prova elidida)

```lean
theorem dec_sim (sg c : Bool) (e r : List Simbolo) (l d : List Slot) :
    Runs 1 (cf .dec none none sg c true e r l d) (cf .lim1 none none sg c true e r l d) := …
```

**theorem** `Active418.dec_nao` (proof elided · prova elidida)

```lean
theorem dec_nao (sg c : Bool) (e r : List Simbolo) (l d : List Slot) :
    Runs 1 (cf .dec none none sg c false e r l d) (cf .inc none none sg c false e r l d) := …
```

**theorem** `Active418.vol2_laco` (proof elided · prova elidida)

```lean
theorem vol2_laco (l : List Slot) : ∀ (bi : Option Slot) (d : List Slot) (sg c o : Bool)
    (e r : List Simbolo),
    Runs (l.length + 1) (cf .vol2 none bi sg c o e r l d)
      (cf .rst none none sg c o e r [] (l.reverse ++ d)) := …
```

**theorem** `Active418.lim1_laco` (proof elided · prova elidida)

```lean
theorem lim1_laco (e : List Simbolo) : ∀ (sy : Option Simbolo) (r : List Simbolo)
    (l d : List Slot) (sg c o : Bool),
    Runs (e.length + 1) (cf .lim1 sy none sg c o e r l d)
      (cf .lim2 none none sg c o [] r l d) := …
```

**theorem** `Active418.lim2_laco` (proof elided · prova elidida)

```lean
theorem lim2_laco (r : List Simbolo) : ∀ (sy : Option Simbolo) (l d : List Slot)
    (sg c o : Bool),
    Runs (r.length + 1) (cf .lim2 sy none sg c o [] r l d)
      (cf .lim3 none none sg c o [] [] l d) := …
```

**theorem** `Active418.lim3_laco` (proof elided · prova elidida)

```lean
theorem lim3_laco (d : List Slot) : ∀ (bi : Option Slot) (l : List Slot) (sg c o : Bool),
    Runs (d.length + 1) (cf .lim3 none bi sg c o [] [] l d)
      (cf .lim4 none none sg c o [] [] l []) := …
```

**theorem** `Active418.lim4_laco` (proof elided · prova elidida)

```lean
theorem lim4_laco (l : List Slot) : ∀ (bi : Option Slot) (sg c o : Bool),
    Runs (l.length + 1) (cf .lim4 none bi sg c o [] [] l [])
      (cf .fim none none sg c o [] [] [] []) := …
```

**theorem** `Active418.fim_passo` (proof elided · prova elidida)

```lean
theorem fim_passo (sg c o : Bool) :
    Runs 1 (cf .fim none none sg c o [] [] [] []) (⟨none, dInit, pil [] [o] [] [] []⟩ : Cf) := …
```

**theorem** `Active418.limpeza` (proof elided · prova elidida)

```lean
theorem limpeza (e r : List Simbolo) (l d : List Slot) (sg c o : Bool) :
    Runs (e.length + r.length + d.length + l.length + 5) (cf .lim1 none none sg c o e r l d)
      (⟨none, dInit, pil [] [o] [] [] []⟩ : Cf) := …
```

**theorem** `Active418.init_eq` (proof elided · prova elidida)

```lean
theorem init_eq (w : List Simbolo) :
    Turing.initList decTM w = cf .ini none none false false true w [] [] [] := …
```

**theorem** `Active418.halt_eq` (proof elided · prova elidida)

```lean
theorem halt_eq (out : List Bool) :
    Turing.haltList decTM out = (⟨none, dInit, pil [] out [] [] []⟩ : Cf) := …
```

### `TGLExt.TM2Ativa418.MassBound` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/MassBound.lean)

**def** `Active418.signedIndices`

```lean
def signedIndices (b : Bool) : List (ℕ × Bool) → Finset ℕ
  | [] => ∅
  | (i,c)::xs => if c = b then insert i (signedIndices b xs) else signedIndices b xs
```

**theorem** `Active418.mem_signedIndices` (proof elided · prova elidida)

```lean
theorem mem_signedIndices (b : Bool) (xs : List (ℕ × Bool)) (i : ℕ) :
    i ∈ signedIndices b xs ↔ (i,b) ∈ xs := …
```

**def** `Active418.mixedSet`

```lean
def mixedSet (F : List (List (ℕ × Bool))) : Finset ℕ :=
  signedIndices true F.flatten ∩ signedIndices false F.flatten
```

**theorem** `Active418.mem_mixed` (proof elided · prova elidida)

```lean
theorem mem_mixed (F : List (List (ℕ × Bool))) (i : ℕ) :
    i ∈ mixedSet F ↔ (i,true) ∈ F.flatten ∧ (i,false) ∈ F.flatten := …
```

**def** `Active418.indexMass`

```lean
def indexMass (s : Finset ℕ) : ℕ := ∑ i ∈ s, (i+1)
```

**theorem** `Active418.indexMass_mono` (proof elided · prova elidida)

```lean
theorem indexMass_mono {s t : Finset ℕ} (h : s ⊆ t) : indexMass s ≤ indexMass t := …
```

**theorem** `Active418.indexMass_insert` (proof elided · prova elidida)

```lean
theorem indexMass_insert (i : ℕ) (s : Finset ℕ) :
    indexMass (insert i s) ≤ i + 1 + indexMass s := …
```

**theorem** `Active418.signed_mass` (proof elided · prova elidida)

```lean
theorem signed_mass (xs : List (ℕ × Bool)) :
    indexMass (signedIndices true xs) + indexMass (signedIndices false xs) ≤
      (xs.map Prod.fst).sum + xs.length := …
```

**theorem** `Active418.triangular_mass` (proof elided · prova elidida)

```lean
theorem triangular_mass (s : Finset ℕ) :
    s.card * (s.card + 1) ≤ 2 * indexMass s := …
```

**theorem** `Active418.mixed_weight` (proof elided · prova elidida)

```lean
theorem mixed_weight (F : List (List (ℕ × Bool))) :
    (mixedSet F).card * ((mixedSet F).card + 1) ≤ (codificaSoFormula F).length := …
```

### `TGLExt.TM2Ativa418.Reader` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Reader.lean)

**def** `Active418.lengthOf`

```lean
def lengthOf (F : Raw) := (codificaSoFormula F).length
```

**def** `Active418.width`

```lean
def width (F : Raw) := (mixedSet F).card
```

**def** `Active418.cost`

```lean
def cost (L b : ℕ) := 2^b * (6*L+4) + 8*L+10
```

**def** `Active418.tempo`

```lean
def tempo (L : ℕ) := cost L (Nat.sqrt L)
```

**theorem** `Active418.wire` (proof elided · prova elidida)

```lean
theorem wire (F : Raw) : codificaSoFormula F = codificaFormula F ++ [Simbolo.sep] := …
```

**theorem** `Active418.first_scan` (proof elided · prova elidida)

```lean
theorem first_scan (F : Raw) :
    ∃ sg : Bool, Runs (6 * lengthOf F + 2) (Turing.initList decTM (codificaSoFormula F))
      (cf .dec none none sg false (verificaNaFita F ((table F).map value)) [Simbolo.sep]
        (codificaFormula F).reverse [] (table F)) := …
```

**theorem** `Active418.execution` (proof elided · prova elidida)

```lean
theorem execution (F : Raw) :
    Runs (cost (lengthOf F) (width F)) (Turing.initList decTM (codificaSoFormula F))
      (Turing.haltList decTM [decideSAT F]) := …
```

**theorem** `Active418.uniform` (proof elided · prova elidida)

```lean
theorem uniform (F : Raw) : cost (lengthOf F) (width F) ≤ tempo (lengthOf F) := …
```

**def** `Active418.instanceRun`

```lean
noncomputable def instanceRun (F : Raw) :
    Turing.TM2OutputsInTime decTM (List.map id (codificaSoFormula F))
      (some (List.map id (codificaSaida (decideSAT F)))) (cost (lengthOf F) (width F)) := by
  rw [List.map_id,List.map_id]
  exact Classical.choice (execution F)
```

**def** `Active418.solver`

```lean
noncomputable def solver :
    Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT where
  tm := decTM
  inputAlphabet := Equiv.refl Simbolo
  outputAlphabet := Equiv.refl Bool
  time := tempo
  outputsFun := fun F => ⟨(instanceRun F).toEvalsTo,(instanceRun F).steps_le_m.trans (uniform F)⟩
```

**theorem** `Active418.clock_upper` (proof elided · prova elidida)

```lean
theorem clock_upper (F : Raw) :
    (solver.outputsFun F).toEvalsTo.steps ≤ cost (lengthOf F) (width F) := …
```

### `TGLExt.TM2Ativa418.Search` · v419 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Search.lean)

**theorem** `Active418.carry` (proof elided · prova elidida)

```lean
theorem carry (d : List Slot) :
    ∀ (l : List Slot) (bi : Option Slot) (sg c o : Bool) (e r : List Simbolo),
    (∃ a rest v : List Slot, a.length+rest.length = l.length+d.length ∧
      Runs (d.length+1) (cf .inc none bi sg c o e r l d)
        (cf .vol2 none (some lo) sg c o e r a rest) ∧
      a.reverse ++ rest = l.reverse ++ v ∧ v.map reset = d.map reset ∧ rank v = rank d + 1) ∨
    (∃ a : List Slot, a.length = l.length+d.length ∧
      Runs (d.length+1) (cf .inc none bi sg c o e r l d)
        (cf .lim1 none none sg c o e r a []) ∧ rank d + 1 = 2 ^ count d) := …
```

**theorem** `Active418.search` (proof elided · prova elidida)

```lean
theorem search (F : Raw) (L R : ℕ)
    (hR : 4 * (codificaFormula F).length + 2 * L + 4 ≤ R) :
    ∀ (n : ℕ) (d : List Slot) (sg : Bool), d.length = L → rank d + n = 2 ^ count d →
      ∃ (b sg' : Bool) (l' d' : List Slot), l'.length + d'.length = L ∧
        Runs (n * R)
          (cf .dec none none sg false (verificaNaFita F (d.map value)) [Simbolo.sep]
            (codificaFormula F).reverse [] d)
          (cf .lim1 none none sg' false b [Simbolo.sep] (codificaFormula F).reverse l' d') ∧
        (b = true → satisfazivel F) ∧
        (b = false → ∀ x : List Slot, x.map reset = d.map reset → rank d ≤ rank x →
          verificaNaFita F (x.map value) = false) := …
```

### `TGLExt.TM2Ativa418.Survey` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Survey.lean)

**theorem** `Active418.back_laco` (proof elided · prova elidida)

```lean
theorem back_laco (l : List Slot) : ∀ (bi : Option Slot) (d : List Slot) (sg c o : Bool)
    (e r : List Simbolo),
    Runs (l.length + 1) (cf .back none bi sg c o e r l d)
      (cf .survey none none sg c o e r [] (l.reverse ++ d)) := …
```

**abbrev** `Active418.scan`

```lean
abbrev scan (e r : List Simbolo) (d : List Slot) := cf .survey none none false false true e r [] d
```

**def** `Active418.sign`

```lean
def sign (s : Bool) := if s then Simbolo.litT else Simbolo.litF
```

**theorem** `Active418.seek` (proof elided · prova elidida)

```lean
theorem seek (i : ℕ) (s : Bool) :
    ∀ (sy : Option Simbolo) (bi : Option Slot) (e r : List Simbolo) (l d : List Slot),
    Runs (2*i+l.length+2)
      (cf .survey sy bi false false true e (List.replicate i Simbolo.tick ++ sign s::r) l d)
      (scan ((sign s :: List.replicate i Simbolo.tick) ++ e) r (l.reverse ++ adjust d (i,s))) := …
```

**def** `Active418.Block`

```lean
def Block (w : List Simbolo) (f : List Slot → List Slot) :=
  ∀ e r d, Runs (2*w.length) (scan e (w.reverse ++ r) d) (scan (w++e) r (f d))
```

**theorem** `Active418.splice` (proof elided · prova elidida)

```lean
theorem splice {w v : List Simbolo} {f g : List Slot → List Slot}
    (h : Block w f) (k : Block v g) : Block (w++v) (fun d => f (g d)) := …
```

**theorem** `Active418.skip_symbol` (proof elided · prova elidida)

```lean
theorem skip_symbol (s : Simbolo) (hs : s = .fimC ∨ s = .fimF ∨ s = .sep) :
    Block [s] id := …
```

**theorem** `Active418.single` (proof elided · prova elidida)

```lean
theorem single (p : Lit) : Block (codificaLiteral p) (fun d => adjust d p) := …
```

**def** `Active418.applyAll`

```lean
def applyAll (ps : List Lit) (d : List Slot) := ps.foldr (fun p t => adjust t p) d
```

**theorem** `Active418.literals` (proof elided · prova elidida)

```lean
theorem literals (ps : List Lit) : Block (ps.flatMap codificaLiteral) (applyAll ps) := …
```

**theorem** `Active418.clauses` (proof elided · prova elidida)

```lean
theorem clauses (F : Raw) : Block (F.flatMap codificaClausula) (applyAll F.flatten) := …
```

**theorem** `Active418.survey_result` (proof elided · prova elidida)

```lean
theorem survey_result (F : Raw) :
    Runs (2*(codificaSoFormula F).length+1)
      (scan [] (codificaSoFormula F).reverse (List.replicate (codificaSoFormula F).length blank))
      (cf .lit none none false false true (codificaSoFormula F) [] [] (table F)) := …
```

### `TGLExt.TM2Ativa418.Twins` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2Ativa418/Twins.lean)

**def** `Active418.twin`

```lean
def twin (s : Bool) : ℕ → Raw
  | 0 => [[(0,s)]]
  | n+1 => [(n+1,s)]::[(n+1,!s),(0,s)]::twin s n
```

**theorem** `Active418.twin_length` (proof elided · prova elidida)

```lean
theorem twin_length (s : Bool) (n : ℕ) :
    lengthOf (twin s n) = n^2 + 6*n + 4 := …
```

**theorem** `Active418.twin_occurs` (proof elided · prova elidida)

```lean
theorem twin_occurs (s : Bool) (n i : ℕ) (b : Bool) :
    (i,b) ∈ (twin s n).flatten ↔ (i = 0 ∧ b = s) ∨ (0 < i ∧ i ≤ n) := …
```

**theorem** `Active418.twin_width` (proof elided · prova elidida)

```lean
theorem twin_width (s : Bool) (n : ℕ) : width (twin s n) = n := …
```

**theorem** `Active418.twin_valid` (proof elided · prova elidida)

```lean
theorem twin_valid (s : Bool) (n : ℕ) (w : List Bool) :
    verificaNaFita (twin s n) w = true ↔ ∀ i ≤ n, w[i]? = some s := …
```

**theorem** `Active418.twin_sat` (proof elided · prova elidida)

```lean
theorem twin_sat (s : Bool) (n : ℕ) : satisfazivel (twin s n) := …
```

**theorem** `Active418.low_success` (proof elided · prova elidida)

```lean
theorem low_success (n : ℕ) :
    verificaNaFita (twin false n) ((table (twin false n)).map value) = true := …
```

**theorem** `Active418.at_top` (proof elided · prova elidida)

```lean
theorem at_top (x : List Slot) (h : lo ∉ x) : rank x + 1 = 2^count x := …
```

**theorem** `Active418.high_success` (proof elided · prova elidida)

```lean
theorem high_success (n : ℕ) (x : List Slot) (hm : x.map reset = table (twin true n))
    (h : verificaNaFita (twin true n) (x.map value) = true) : rank x + 1 = 2^n := …
```

**theorem** `Active418.high_cost` (proof elided · prova elidida)

```lean
theorem high_cost (n : ℕ) : 2^n ≤ ticks solver (twin true n)+1 := …
```

**theorem** `Active418.orientation` (proof elided · prova elidida)

```lean
theorem orientation (n : ℕ) :
    satisfazivel (twin false n) ∧ satisfazivel (twin true n) ∧
    lengthIn (twin false n) = lengthIn (twin true n) ∧
    width (twin false n) = n ∧ width (twin true n) = n ∧
    ticks solver (twin false n) ≤ 14*lengthIn (twin false n)+14 ∧
    2^n ≤ ticks solver (twin true n)+1 := …
```

**theorem** `Active418.sat_alone_loses` (proof elided · prova elidida)

```lean
theorem sat_alone_loses (p : Polynomial ℕ) :
    ∃ n, satisfazivel (twin true n) ∧
      p.eval (lengthIn (twin true n)) < ticks solver (twin true n) := …
```

