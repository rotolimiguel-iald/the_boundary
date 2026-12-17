<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v418 -->
# The statements of the kernel · os enunciados do kernel — part 151 of 157 · parte 151 de 157

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_150.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_152.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Espelho418.EspelhamentoNoKernel` · v418 · 111 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Espelho418/EspelhamentoNoKernel.lean)

> # Espelhamento contra o kernel
>
> Nada aqui move `AFronteira` ([OPEN]).

**def** `Mirror418.ix`

> The computational frame is an explicit choice, not an identification of axes by name.

```lean
def ix (b : Bool) : Fin 2 := if b then 1 else 0
```

**def** `Mirror418.lift2`

```lean
def lift2 (a : Matrix (Fin 2) (Fin 2) ℂ) : H4 :=
  esq (fun i j => a (ix i) (ix j)) Ω
```

**theorem** `Mirror418.entry` (proof elided · prova elidida)

```lean
theorem entry (a : Matrix (Fin 2) (Fin 2) ℂ) (i j : Bool) :
    lift2 a (i,j) = r * a (ix i) (ix j) := …
```

**theorem** `Mirror418.lift_faithful` (proof elided · prova elidida)

```lean
theorem lift_faithful : Function.Injective lift2 := …
```

**theorem** `Mirror418.lift_adjoint` (proof elided · prova elidida)

```lean
theorem lift_adjoint (a : Matrix (Fin 2) (Fin 2) ℂ) :
    J (lift2 a) = lift2 a.conjTranspose := …
```

**def** `Mirror418.primitive`

```lean
def primitive : H4 := lift2 lightJonesTower.eJones
```

**theorem** `Mirror418.primitive_pair` (proof elided · prova elidida)

```lean
theorem primitive_pair :
    primitive = lift2 ((1 / 2 : ℂ) • Matrix.vecMulVec lightPlus (fun i => star (lightPlus i))) := …
```

**theorem** `Mirror418.primitive_ladder` (proof elided · prova elidida)

```lean
theorem primitive_ladder :
    primitive = lift2 ((1 / 4 : ℂ) • (rootPlus * rootMinus)) := …
```

**theorem** `Mirror418.J_keeps_the_pair` (proof elided · prova elidida)

```lean
theorem J_keeps_the_pair : J primitive = primitive := …
```

**theorem** `Mirror418.mirror_completes` (proof elided · prova elidida)

```lean
theorem mirror_completes : primitive + espelho primitive = Ω := …
```

**theorem** `Mirror418.single_not_fixed` (proof elided · prova elidida)

```lean
theorem single_not_fixed : espelho primitive ≠ primitive := …
```

**theorem** `Mirror418.mirror_mate_unique` (proof elided · prova elidida)

```lean
theorem mirror_mate_unique (z : H4) :
    primitive + z = Ω ↔ z = espelho primitive := …
```

**theorem** `Mirror418.balanced_iff` (proof elided · prova elidida)

```lean
theorem balanced_iff (a b : ℂ) :
    NoSetorDeLigacao (a • primitive + b • espelho primitive) ↔ a = b := …
```

**theorem** `Mirror418.unique_completion` (proof elided · prova elidida)

```lean
theorem unique_completion (b : ℂ) (β V : ℝ) (hV : V ≠ 0) :
    Hlig β V (primitive + b • espelho primitive) =
      (β : ℂ) • (primitive + b • espelho primitive) ↔ b = 1 := …
```

**theorem** `Mirror418.square_is_not_the_mixed_pair` (proof elided · prova elidida)

```lean
theorem square_is_not_the_mixed_pair :
    J (lift2 rootPlus) = lift2 rootMinus ∧
    espelho (lift2 rootPlus) = -lift2 rootMinus ∧
    lift2 rootPlus - lift2 rootMinus = (2 * Complex.I) • bell (true,false) := …
```

**theorem** `Mirror418.primitive_and_phase_generate` (proof elided · prova elidida)

```lean
theorem primitive_and_phase_generate (x : H4) (hx : NoSetorDeLigacao x) :
    ∃ a b : ℂ, x = a • (primitive + espelho primitive) +
      b • (lift2 rootPlus - lift2 rootMinus) := …
```

**def** `Mirror418.readLin`

```lean
def readLin : H4 →ₗ[ℂ] H4 := (2⁻¹ : ℂ) • (LinearMap.id + espelho)
```

**def** `Mirror418.readMirror`

```lean
def readMirror : H4 →L[ℝ] H4 := readLin.toContinuousLinearMap.restrictScalars ℝ
```

**theorem** `Mirror418.read_formula` (proof elided · prova elidida)

```lean
theorem read_formula (x : H4) :
    readMirror x = (2⁻¹ : ℂ) • (x + espelho x) := …
```

**theorem** `Mirror418.read_lands` (proof elided · prova elidida)

```lean
theorem read_lands (x : H4) : NoSetorDeLigacao (readMirror x) := …
```

**theorem** `Mirror418.read_fixed` (proof elided · prova elidida)

```lean
theorem read_fixed (x : H4) : readMirror x = x ↔ NoSetorDeLigacao x := …
```

**theorem** `Mirror418.reread` (proof elided · prova elidida)

```lean
theorem reread (x : H4) : readMirror (readMirror x) = readMirror x := …
```

**theorem** `Mirror418.read_invariant` (proof elided · prova elidida)

```lean
theorem read_invariant (x : H4) : readMirror (espelho x) = readMirror x := …
```

**theorem** `Mirror418.necessary_reader` (proof elided · prova elidida)

```lean
theorem necessary_reader (T : H4 →ₗ[ℂ] H4)
    (hinv : ∀ x, T (espelho x) = T x)
    (hkeep : ∀ x, NoSetorDeLigacao x → T x = x) (x : H4) :
    T x = readMirror x := …
```

**theorem** `Mirror418.index_of_the_signal` (proof elided · prova elidida)

```lean
theorem index_of_the_signal :
    ∃ rep : H4 → H4, (∀ x, readMirror (rep (readMirror x)) = readMirror x) ∧
      ∀ x, readMirror x = rep (readMirror x) := …
```

**theorem** `Mirror418.cost_iff_image` (proof elided · prova elidida)

```lean
theorem cost_iff_image (x : H4) :
    selectionCost readMirror x = 0 ↔ ∃ y, x = readMirror y := …
```

**theorem** `Mirror418.cost_iff_bound` (proof elided · prova elidida)

```lean
theorem cost_iff_bound (x : H4) :
    selectionCost readMirror x = 0 ↔ NoSetorDeLigacao x := …
```

**theorem** `Mirror418.image_iff_floor` (proof elided · prova elidida)

```lean
theorem image_iff_floor (x : H4) (β V : ℝ) (hV : V ≠ 0) :
    (∃ y, x = readMirror y) ↔ Hlig β V x = (β : ℂ) • x := …
```

**theorem** `Mirror418.read_many` (proof elided · prova elidida)

```lean
theorem read_many (x : H4) (n : ℕ) :
    (readMirror^[n+1]) x = readMirror x := …
```

**theorem** `Mirror418.fixed_line` (proof elided · prova elidida)

```lean
theorem fixed_line (x : H4) (h : selectionCost readMirror x = 0)
    (hp : paridade x = -x) : x = ⟪Ω, x⟫_ℂ • Ω := …
```

**abbrev** `Mirror418.Site`

```lean
abbrev Site := Bool × Bool
```

**abbrev** `Mirror418.State4`

```lean
abbrev State4 := Matrix Site Site ℂ
```

**def** `Mirror418.pureState`

```lean
def pureState (x : H4) : State4 := fun p q => x p * conj (x q)
```

**def** `Mirror418.blocks`

```lean
def blocks (k : Site → ℝ) (ρ : State4) : State4 :=
  fun p q => if k p = k q then ρ p q else 0
```

**theorem** `Mirror418.blocks_idem` (proof elided · prova elidida)

```lean
theorem blocks_idem (k : Site → ℝ) (ρ : State4) :
    blocks k (blocks k ρ) = blocks k ρ := …
```

**theorem** `Mirror418.actual_image` (proof elided · prova elidida)

```lean
theorem actual_image (β : ℝ) (k : Site → ℝ) (hb : 0 < β) (hk : ∀ p, 0 ≤ k p)
    (ρ : State4) : gerador β k ρ = 0 ↔ ∃ σ, ρ = blocks k σ := …
```

**theorem** `Mirror418.pure_criterion` (proof elided · prova elidida)

```lean
theorem pure_criterion (β : ℝ) (k : Site → ℝ) (hb : 0 < β) (hk : ∀ p, 0 ≤ k p)
    (x : H4) : gerador β k (pureState x) = 0 ↔
      ∀ p q, x p ≠ 0 → x q ≠ 0 → k p = k q := …
```

**theorem** `Mirror418.support_bell` (proof elided · prova elidida)

```lean
theorem support_bell (c s : Bool) (p : Site) :
    bell (c,s) p ≠ 0 ↔ p = (false,c) ∨ p = (true,!c) := …
```

**theorem** `Mirror418.bell_criterion` (proof elided · prova elidida)

```lean
theorem bell_criterion (β : ℝ) (k : Site → ℝ) (hb : 0 < β) (hk : ∀ p, 0 ≤ k p)
    (c s : Bool) : gerador β k (pureState (bell (c,s))) = 0 ↔
      k (false,c) = k (true,!c) := …
```

**theorem** `Mirror418.word_test` (proof elided · prova elidida)

```lean
theorem word_test (β : ℝ) (h : Bool → ℝ) (hb : 0 < β) (hh : ∀ a, 0 ≤ h a)
    (c s : Bool) : gerador β (kDaBorda h) (pureState (bell (c,s))) = 0 ↔
      h false = h true := …
```

**theorem** `Mirror418.parity_forced` (proof elided · prova elidida)

```lean
theorem parity_forced (β : ℝ) (k : Site → ℝ) (hb : 0 < β) (hk : ∀ p, 0 ≤ k p) :
    (∀ c, gerador β k (pureState (bell (c,false))) = 0) ↔
    ∃ w : Bool → ℝ, ∀ p : Site, k p = w (xor p.1 p.2) := …
```

**theorem** `Mirror418.no_diagonal_selector` (proof elided · prova elidida)

```lean
theorem no_diagonal_selector (β : ℝ) (k : Site → ℝ) (hb : 0 < β) (hk : ∀ p, 0 ≤ k p) :
    ¬ ∀ x : H4, gerador β k (pureState x) = 0 ↔ NoSetorDeLigacao x := …
```

**theorem** `Mirror418.all_superpositions` (proof elided · prova elidida)

```lean
theorem all_superpositions (β : ℝ) (k : Site → ℝ) (hb : 0 < β) (hk : ∀ p, 0 ≤ k p) :
    (∀ x, NoSetorDeLigacao x → gerador β k (pureState x) = 0) ↔ ∀ p q, k p = k q := …
```

**theorem** `Mirror418.decay_of_the_cross_term` (proof elided · prova elidida)

```lean
theorem decay_of_the_cross_term (β : ℝ) (hb : 0 ≤ β) (n : ℕ) :
    ((passo β (doisQ (fun p : Site => p.1)))^[n] (pureState Ω)) (false,false) (true,true)
      = (((1 - β) ^ n : ℝ) : ℂ) * (1/2 : ℂ) := …
```

**abbrev** `Mirror418.Label`

```lean
abbrev Label := Bool × Bool
```

**abbrev** `Mirror418.Density`

```lean
abbrev Density := Matrix Label Label ℂ
```

**def** `Mirror418.keep`

> Bell indices (parity label, mirror label). False in the second slot means '+'.

```lean
def keep : Density := fun p q => if p = q ∧ p.2 = false then 1 else 0
```

**def** `Mirror418.jump`

```lean
def jump : Density := fun p q =>
  if p.1 = q.1 ∧ p.2 = false ∧ q.2 = true then 1 else 0
```

**theorem** `Mirror418.jump_from_word` (proof elided · prova elidida)

```lean
theorem jump_from_word (p q : Label) :
    jump p q = ⟪bell p, sinalDaPalavra ((2⁻¹ : ℂ) • (bell q - espelho (bell q)))⟫_ℂ := …
```

**theorem** `Mirror418.keep_from_mirror` (proof elided · prova elidida)

```lean
theorem keep_from_mirror (p q : Label) :
    keep p q = ⟪bell p, (2⁻¹ : ℂ) • (bell q + espelho (bell q))⟫_ℂ := …
```

**def** `Mirror418.transfer`

```lean
def transfer (ρ : Density) : Density := keep * ρ * keepᴴ + jump * ρ * jumpᴴ
```

**theorem** `Mirror418.complete` (proof elided · prova elidida)

```lean
theorem complete : keepᴴ * keep + jumpᴴ * jump = (1 : Density) := …
```

**theorem** `Mirror418.transfer_positive` (proof elided · prova elidida)

```lean
theorem transfer_positive (ρ : Density) (h : ρ.PosSemidef) : (transfer ρ).PosSemidef := …
```

**theorem** `Mirror418.transfer_trace` (proof elided · prova elidida)

```lean
theorem transfer_trace (ρ : Density) : (transfer ρ).trace = ρ.trace := …
```

**theorem** `Mirror418.transfer_entry` (proof elided · prova elidida)

```lean
theorem transfer_entry (ρ : Density) (p q : Label) :
    transfer ρ p q = if p.2 = false ∧ q.2 = false then
       ρ (p.1,false) (q.1,false) + ρ (p.1,true) (q.1,true) else 0 := …
```

**def** `Mirror418.supported`

```lean
def supported (ρ : Density) : Prop := ∀ p q : Label, p.2 = true ∨ q.2 = true → ρ p q = 0
```

**theorem** `Mirror418.supported_after` (proof elided · prova elidida)

```lean
theorem supported_after (ρ : Density) : supported (transfer ρ) := …
```

**theorem** `Mirror418.transfer_fixed` (proof elided · prova elidida)

```lean
theorem transfer_fixed (ρ : Density) : transfer ρ = ρ ↔ supported ρ := …
```

**theorem** `Mirror418.transfer_idempotent` (proof elided · prova elidida)

```lean
theorem transfer_idempotent (ρ : Density) : transfer (transfer ρ) = transfer ρ := …
```

**def** `Mirror418.lind`

```lean
def lind (a ρ : Density) : Density :=
  a * ρ * aᴴ - (2⁻¹ : ℂ) • (aᴴ * a * ρ + ρ * (aᴴ * a))
```

**def** `Mirror418.driver`

```lean
def driver (ρ : Density) := lind keep ρ + lind jump ρ
```

**theorem** `Mirror418.driver_formula` (proof elided · prova elidida)

```lean
theorem driver_formula (ρ : Density) : driver ρ = transfer ρ - ρ := …
```

**theorem** `Mirror418.stationary_image` (proof elided · prova elidida)

```lean
theorem stationary_image (ρ : Density) : driver ρ = 0 ↔ ∃ σ, ρ = transfer σ := …
```

**def** `Mirror418.bellState`

```lean
def bellState (x : H4) : Density :=
  fun p q => ⟪bell p, x⟫_ℂ * conj ⟪bell q, x⟫_ℂ
```

**theorem** `Mirror418.bound_support` (proof elided · prova elidida)

```lean
theorem bound_support (x : H4) : supported (bellState x) ↔ NoSetorDeLigacao x := …
```

**theorem** `Mirror418.stationary_iff_bound` (proof elided · prova elidida)

```lean
theorem stationary_iff_bound (x : H4) : driver (bellState x) = 0 ↔ NoSetorDeLigacao x := …
```

**def** `Mirror418.restore`

```lean
def restore (x : H4) : H4 := x + espelho x
```

**theorem** `Mirror418.restore_is_twice` (proof elided · prova elidida)

```lean
theorem restore_is_twice (x : H4) : restore x = (2 : ℂ) • readMirror x := …
```

**theorem** `Mirror418.restore_again` (proof elided · prova elidida)

```lean
theorem restore_again (x : H4) : restore (restore x) = (2 : ℂ) • restore x := …
```

**theorem** `Mirror418.full_signal` (proof elided · prova elidida)

```lean
theorem full_signal (A : Matrix (Fin 2) (Fin 2) ℂ) :
    restore (lift2 A) = A.trace • Ω + (A 0 1 + A 1 0) • bell (true,false) := …
```

**theorem** `Mirror418.only_trace_iff` (proof elided · prova elidida)

```lean
theorem only_trace_iff (A : Matrix (Fin 2) (Fin 2) ℂ) :
    restore (lift2 A) = A.trace • Ω ↔ A 0 1 + A 1 0 = 0 := …
```

**theorem** `Mirror418.return_signal` (proof elided · prova elidida)

```lean
theorem return_signal (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    restore (lift2 (ler ρ)) = (ler ρ).trace • Ω := …
```

**theorem** `Mirror418.repeated_return` (proof elided · prova elidida)

```lean
theorem repeated_return (ρ : Matrix (Fin 2) (Fin 2) ℂ) (n : ℕ) :
    restore (lift2 (ler^[n+1] ρ)) = (ler^[n+1] ρ).trace • Ω := …
```

**def** `Mirror418.output`

```lean
def output (β : ℝ) (n : ℕ) : H4 :=
  restore (lift2 (ler^[n+1] (rhoOut (thetaMiguel β))))
```

**theorem** `Mirror418.probe_to_pair` (proof elided · prova elidida)

```lean
theorem probe_to_pair {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (n : ℕ) :
    output β n = (β : ℂ) • (primitive + espelho primitive) := …
```

**theorem** `Mirror418.probe_to_Bell` (proof elided · prova elidida)

```lean
theorem probe_to_Bell {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (n : ℕ) :
    output β n = (β : ℂ) • Ω := …
```

**theorem** `Mirror418.probe_cost` (proof elided · prova elidida)

```lean
theorem probe_cost (β : ℝ) (n : ℕ) : selectionCost readMirror (output β n) = 0 := …
```

**theorem** `Mirror418.probe_reread` (proof elided · prova elidida)

```lean
theorem probe_reread {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (n m : ℕ) :
    readMirror^[m+1] (output β n) = (β : ℂ) • Ω := …
```

**theorem** `Mirror418.primitive_coefficient` (proof elided · prova elidida)

```lean
theorem primitive_coefficient (x : H4) (h : selectionCost readMirror x = 0)
    (hP : paridade x = -x) (b : ℂ) : x (false,false) = b * r ↔ x = b • Ω := …
```

**def** `Mirror418.coherence`

> Twice the real off-diagonal coherence. The factor 2 compensates the Bell input.

```lean
def coherence (β : ℝ) (n : ℕ) : ℝ :=
  2 * (((passo β (doisQ (fun p : Site => p.1)))^[n] (pureState Ω))
    (false,false) (true,true)).re
```

**theorem** `Mirror418.coherence_value` (proof elided · prova elidida)

```lean
theorem coherence_value (β : ℝ) (hb : 0 ≤ β) (n : ℕ) :
    coherence β n = (1 - β) ^ n := …
```

**def** `Mirror418.signalSum`

```lean
def signalSum {n : ℕ} (φ : CNF n) (β : ℝ) (k : ℕ) : ℝ :=
  ∑ x : Fin n → Bool, coherence β (k * custoCNF φ x)
```

**theorem** `Mirror418.signal_sum_value` (proof elided · prova elidida)

```lean
theorem signal_sum_value {n : ℕ} (φ : CNF n) (β : ℝ) (hb : 0 ≤ β) (k : ℕ) :
    signalSum φ β k = ∑ x : Fin n → Bool, (1 - β) ^ (k * custoCNF φ x) := …
```

**theorem** `Mirror418.step_and_end` (proof elided · prova elidida)

```lean
theorem step_and_end {n : ℕ} (φ : CNF n) (β : ℝ) (hb : 0 ≤ β) (h1 : β < 1) (k : ℕ) :
    signalSum φ β k = particao (custoCNF φ) ((k : ℝ) * (-Real.log (1 - β))) := …
```

**theorem** `Mirror418.discriminant` (proof elided · prova elidida)

```lean
theorem discriminant (n : ℕ) (β : ℝ) (hb : 0 ≤ β) (h1 : β < 1) (k : ℕ) :
    (∀ φ : CNF n, SAT φ ↔ 1 ≤ signalSum φ β k) ↔
      (n : ℝ) * Real.log 2 < (k : ℝ) * (-Real.log (1 - β)) := …
```

**theorem** `Mirror418.same_coordinates` (proof elided · prova elidida)

```lean
theorem same_coordinates (A : M) : lift2 A = esq (emBool A) Ω := …
```

**theorem** `Mirror418.lift_one` (proof elided · prova elidida)

```lean
theorem lift_one : lift2 1 = Ω := …
```

**theorem** `Mirror418.lift_add` (proof elided · prova elidida)

```lean
theorem lift_add (A B : M) : lift2 (A + B) = lift2 A + lift2 B := …
```

**theorem** `Mirror418.lift_scale` (proof elided · prova elidida)

```lean
theorem lift_scale (z : ℂ) (A : M) : lift2 (z • A) = z • lift2 A := …
```

**theorem** `Mirror418.complement` (proof elided · prova elidida)

```lean
theorem complement : projPlus + projMinus = (1 : M) := …
```

**theorem** `Mirror418.mirror_is_the_other_corner` (proof elided · prova elidida)

```lean
theorem mirror_is_the_other_corner : lift2 projMinus = espelho primitive := …
```

**def** `Mirror418.silent`

```lean
def silent (a b : ℝ) (ρ : M) : Prop :=
  ∀ p q, HasDerivAt (fun s : ℝ => fluxoDe projPlus a b s ρ p q) 0 0
```

**theorem** `Mirror418.silent_iff_reading` (proof elided · prova elidida)

```lean
theorem silent_iff_reading (a b : ℝ) (hne : a ≠ b) (ρ : M) :
    silent a b ρ ↔ ρ = leituraDe projPlus ρ := …
```

**theorem** `Mirror418.balanced_at_rest` (proof elided · prova elidida)

```lean
theorem balanced_at_rest (a b : ℝ) (hne : a ≠ b) (ρ : M) (h : silent a b ρ) :
    selectionCost readMirror (lift2 ρ) = 0 ↔
      (projPlus * ρ).trace = (projMinus * ρ).trace := …
```

**theorem** `Mirror418.sum_of_weights` (proof elided · prova elidida)

```lean
theorem sum_of_weights (ρ : M) :
    (projPlus * ρ).trace + (projMinus * ρ).trace = ρ.trace := …
```

**theorem** `Mirror418.scalar_reading` (proof elided · prova elidida)

```lean
theorem scalar_reading (c : ℂ) :
    leituraDe projPlus (c • (1 : M)) = c • (1 : M) := …
```

**theorem** `Mirror418.intersection` (proof elided · prova elidida)

> The stationary plane and the mirror image meet in exactly one line.

```lean
theorem intersection (a b : ℝ) (hne : a ≠ b) (ρ : M) :
    (silent a b ρ ∧ selectionCost readMirror (lift2 ρ) = 0) ↔
      ρ = (ρ.trace / 2) • (1 : M) := …
```

**theorem** `Mirror418.return_weights` (proof elided · prova elidida)

```lean
theorem return_weights (ρ : M) :
    (projPlus * ler ρ).trace = (ler ρ).trace / 2 ∧
    (projMinus * ler ρ).trace = (ler ρ).trace / 2 := …
```

**theorem** `Mirror418.returns_are_balanced` (proof elided · prova elidida)

```lean
theorem returns_are_balanced (ρ : M) :
    leituraDe projPlus (ler ρ) = ((ler ρ).trace / 2) • (1 : M) := …
```

**theorem** `Mirror418.probe_convergence` (proof elided · prova elidida)

```lean
theorem probe_convergence (a b : ℝ) (hne : a ≠ b) {β : ℝ} (h0 : 0 ≤ β)
    (h1 : β ≤ 1) (n : ℕ) (p q : Fin 2) :
    Tendsto (fun t : ℝ => fluxoDe projPlus a b t
      (ler^[n+1] (rhoOut (thetaMiguel β))) p q) atTop
      (𝓝 ((((β : ℂ) / 2) • (1 : M)) p q)) := …
```

**theorem** `Mirror418.same_reading` (proof elided · prova elidida)

```lean
theorem same_reading (ρ : M) :
    lift2 (leituraDe projPlus (ler ρ)) = readMirror (lift2 (ler ρ)) := …
```

**theorem** `Mirror418.same_clock` (proof elided · prova elidida)

```lean
theorem same_clock {n : ℕ} (φ : CNF n) (β : ℝ) (hb : 0 ≤ β) (k : ℕ) :
    ((passoDaFormula β φ)^[k] 1).trace = (signalSum φ β k : ℂ) := …
```

**theorem** `Mirror418.separate_channel` (proof elided · prova elidida)

```lean
theorem separate_channel (x : H4) :
    driver (bellState x) = 0 ↔ selectionCost readMirror x = 0 := …
```

**theorem** `Mirror418.no_second_jump` (proof elided · prova elidida)

```lean
theorem no_second_jump : jump * jump = 0 ∧ jump * keep = 0 ∧ keep * jump = jump := …
```

**theorem** `Mirror418.lift_sub` (proof elided · prova elidida)

```lean
theorem lift_sub (A B : M) : lift2 (A - B) = lift2 A - lift2 B := …
```

**theorem** `Mirror418.read_during_flow` (proof elided · prova elidida)

> Exact for every finite time. This statement concerns the readout, not the raw state.

```lean
theorem read_during_flow (a b t : ℝ) (ρ : M) :
    readMirror (lift2 (fluxoDe projPlus a b t (ler ρ))) =
      lift2 (leituraDe projPlus (ler ρ)) := …
```

**theorem** `Mirror418.finite_signal` (proof elided · prova elidida)

```lean
theorem finite_signal (a b t : ℝ) {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (n m : ℕ) :
    readMirror^[m+1] (lift2 (fluxoDe projPlus a b t
      (ler^[n+1] (rhoOut (thetaMiguel β))))) = ((β : ℂ) / 2) • Ω := …
```

**theorem** `Mirror418.nonzero_return_differs` (proof elided · prova elidida)

```lean
theorem nonzero_return_differs (ρ : M) (h : (ler ρ).trace ≠ 0) :
    ler ρ ≠ leituraDe projPlus (ler ρ) := …
```

**theorem** `Mirror418.raw_flow_not_at_limit` (proof elided · prova elidida)

```lean
theorem raw_flow_not_at_limit (a b t : ℝ) {β : ℝ} (h0 : 0 < β) (h1 : β ≤ 1) :
    fluxoDe projPlus a b t (sonda (thetaMiguel β)) ≠
      leituraDe projPlus (sonda (thetaMiguel β)) := …
```

**theorem** `Mirror418.after_both_readings` (proof elided · prova elidida)

> On any input, first taking both Jones corners and then reading the mirror
>     retains exactly the trace, including for non-states.

```lean
theorem after_both_readings (ρ : M) :
    readMirror (lift2 (leituraDe projPlus ρ)) = (ρ.trace / 2) • Ω := …
```

**theorem** `Mirror418.single_is_already_stationary` (proof elided · prova elidida)

```lean
theorem single_is_already_stationary (a b : ℝ) (hne : a ≠ b) :
    silent a b projPlus ∧ selectionCost readMirror primitive ≠ 0 := …
```

### `TGLExt.Fatoracao418.Binary` · v418 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/Binary.lean)

> The full reader and its polynomial row budget for every binary CNF.
>     A positive and a negative incidence leave at most one literal per side.
>     Short and empty clauses and repeated literals are allowed.

**def** `Factored418.Binary`

```lean
def Binary (f : Fm) := ∀ c ∈ f, c.length ≤ 2
```

**theorem** `Factored418.shift_length` (proof elided · prova elidida)

```lean
theorem shift_length (c : Cl) : (fixaC c).length ≤ c.length := …
```

**theorem** `Factored418.drop_length` (proof elided · prova elidida)

```lean
theorem drop_length (b : Bool) (c : Cl) (h : hit b c = true) :
    (fixaC c).length < c.length := …
```

**theorem** `Factored418.short_side` (proof elided · prova elidida)

```lean
theorem short_side (f : Fm) (h : Binary f) (b : Bool) (c : Cl) (hc : c ∈ side b f) :
    c.length ≤ 1 := …
```

**theorem** `Factored418.binary_closed` (proof elided · prova elidida)

```lean
theorem binary_closed (f : Fm) (h : Binary f) : Binary (project f) := …
```

**def** `Factored418.letters`

```lean
def letters (n : ℕ) : Cl := (List.range n).flatMap fun i => [(i,true),(i,false)]
```

**def** `Factored418.book`

```lean
def book (n : ℕ) : Fm :=
  [] :: (letters n).flatMap fun a => [a] :: (letters n).map (fun b => [a,b])
```

**theorem** `Factored418.letters_length` (proof elided · prova elidida)

```lean
theorem letters_length (n : ℕ) : (letters n).length = 2*n := …
```

**theorem** `Factored418.letters_cover` (proof elided · prova elidida)

```lean
theorem letters_cover (n : ℕ) (p : ℕ × Bool) (h : p.1 < n) : p ∈ letters n := …
```

**theorem** `Factored418.book_length` (proof elided · prova elidida)

```lean
theorem book_length (n : ℕ) : (book n).length = 1 + 2*n*(2*n+1) := …
```

**theorem** `Factored418.book_covers` (proof elided · prova elidida)

```lean
theorem book_covers (n : ℕ) (f : Fm) (hf : Binary f) (hn : Bounded n f) : f ⊆ book n := …
```

**theorem** `Factored418.short_projection` (proof elided · prova elidida)

```lean
theorem short_projection (n : ℕ) (f : Fm) (hf : Binary f) (hn : Bounded (n+1) f) :
    (project f).length ≤ 1+2*n*(2*n+1) := …
```

**def** `Factored418.perRound`

```lean
def perRound (m : ℕ) := m + (m + m*m) + (m + m*m)^2
```

**theorem** `Factored418.step_bound` (proof elided · prova elidida)

```lean
theorem step_bound (m : ℕ) (f : Fm) (hm : f.length ≤ m) :
    work f ≤ perRound m := …
```

**theorem** `Factored418.binary_cost` (proof elided · prova elidida)

```lean
theorem binary_cost (n m : ℕ) (f : Fm) (hf : Binary f) (hn : Bounded n f)
    (hm : f.length ≤ m) (hb : 1 + 2*n*(2*n+1) ≤ m) :
    (run n f).2 ≤ 1 + n * perRound m := …
```

**theorem** `Factored418.input_rows` (proof elided · prova elidida)

```lean
theorem input_rows (f : Fm) : f.length ≤ size f := …
```

**def** `Factored418.poly`

```lean
def poly (n : ℕ) := 1 + n * perRound (n + (1 + 2*n*(2*n+1)))
```

**theorem** `Factored418.all_binary` (proof elided · prova elidida)

```lean
theorem all_binary (f : Fm) (h : Binary f) :
    (solve f).1 = decideSAT f ∧ (solve f).2 ≤ poly (size f) := …
```

### `TGLExt.Fatoracao418.Dense` · v418 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/Dense.lean)

> A lower bound for the two-branch reader under every fixed variable order.
>     Each triple forbids the six assignments which are not constant.
>     The witness clauses may be in any row order. The last two entries may swap.
>     This is a bound on paid enumeration, not a lower bound on SAT.

**def** `Factored418.forkRow`

```lean
def forkRow (i j k : ℕ) (s : Bool) : Cl := [(i,s),(j,!s),(k,!s)]
```

**def** `Factored418.Dense`

```lean
def Dense (n : ℕ) (f : Fm) : Prop :=
  ∀ i j k : ℕ, i < n → j < n → k < n → i ≠ j → i ≠ k → j ≠ k →
  ∀ s : Bool, forkRow i j k s ∈ f ∨ forkRow i k j s ∈ f
```

**def** `Factored418.renameAll`

```lean
def renameAll (e : ℕ ≃ ℕ) (f : Fm) : Fm :=
  f.map fun c => c.map fun p => (e p.1,p.2)
```

**theorem** `Factored418.dense_rename` (proof elided · prova elidida)

```lean
theorem dense_rename {n : ℕ} {f : Fm} (h : Dense n f)
    (e : ℕ ≃ ℕ) (he : ∀ i, i < n → e.symm i < n) : Dense n (renameAll e f) := …
```

**theorem** `Factored418.retain_fork` (proof elided · prova elidida)

```lean
theorem retain_fork (i j k : ℕ) (s b : Bool) (f : Fm)
    (hx : forkRow (i+1) (j+1) (k+1) s ∈ f) :
    forkRow i j k s ∈ fixa b f := …
```

**theorem** `Factored418.dense_down` (proof elided · prova elidida)

```lean
theorem dense_down {n : ℕ} {f : Fm} (h : Dense (n+1) f) (b : Bool) :
    Dense n (fixa b f) := …
```

**def** `Factored418.bucket`

```lean
def bucket (b : Bool) (f : Fm) := f.filter fun c => touched c && !(hit b c)
```

**theorem** `Factored418.three_rows` (proof elided · prova elidida)

```lean
theorem three_rows {n : ℕ} {f : Fm} (hn : 4 ≤ n) (h : Dense n f) (b : Bool) :
    3 ≤ (side b f).length := …
```

**theorem** `Factored418.dense_forced` (proof elided · prova elidida)

```lean
theorem dense_forced (k : ℕ) (f : Fm) (h : Dense (k+3) f) : forced k f := …
```

**theorem** `Factored418.every_order_paid` (proof elided · prova elidida)

```lean
theorem every_order_paid {k : ℕ} {f : Fm} (h : Dense (k+3) f)
    (e : ℕ ≃ ℕ) (he : ∀ i, i < k+3 → e.symm i < k+3) :
    let g := …
```

### `TGLExt.Fatoracao418.Eliminate` · v418 · 31 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/Eliminate.lean)

> Existential projection with shared clauses factored out.
>     All input and output objects are raw formulas from the tape model.
>     The counter counts row scans, generated rows and a reserved square of comparisons.

**abbrev** `Factored418.Cl`

```lean
abbrev Cl := List (ℕ × Bool)
```

**abbrev** `Factored418.Fm`

```lean
abbrev Fm := List Cl
```

**def** `Factored418.hit`

```lean
def hit (b : Bool) (c : Cl) : Bool := c.any fun p => p.1 == 0 && p.2 == b
```

**def** `Factored418.touched`

```lean
def touched (c : Cl) : Bool := hit true c || hit false c
```

**def** `Factored418.keep`

```lean
def keep (f : Fm) : Fm := (f.filter fun c => !(touched c)).map fixaC
```

**def** `Factored418.side`

```lean
def side (b : Bool) (f : Fm) : Fm :=
  (f.filter fun c => touched c && !(hit b c)).map fixaC
```

**def** `Factored418.clauseOK`

```lean
def clauseOK (w : List Bool) (c : Cl) : Bool :=
  c.any fun p => w[p.1]? == some p.2
```

**def** `Factored418.pairs`

```lean
def pairs (u v : Fm) : Fm :=
  u.flatMap fun a => v.map fun b => (a ++ b).dedup
```

**def** `Factored418.rows`

```lean
def rows (f : Fm) : Fm := keep f ++ pairs (side true f) (side false f)
```

**def** `Factored418.project`

```lean
def project (f : Fm) : Fm := (rows f).dedup
```

**theorem** `Factored418.fixed_partition` (proof elided · prova elidida)

```lean
theorem fixed_partition (b : Bool) (f : Fm) (w : List Bool) :
    verificaNaFita (fixa b f) w =
      (verificaNaFita (keep f) w && verificaNaFita (side b f) w) := …
```

**theorem** `Factored418.pairs_ok` (proof elided · prova elidida)

```lean
theorem pairs_ok (u v : Fm) (w : List Bool) :
    verificaNaFita (pairs u v) w = (verificaNaFita u w || verificaNaFita v w) := …
```

**theorem** `Factored418.project_iff` (proof elided · prova elidida)

```lean
theorem project_iff (f : Fm) (w : List Bool) :
    verificaNaFita (project f) w = true ↔
    verificaNaFita (fixa true f) w = true ∨ verificaNaFita (fixa false f) w = true := …
```

**theorem** `Factored418.preserves` (proof elided · prova elidida)

```lean
theorem preserves (f : Fm) : satisfazivel (project f) ↔ satisfazivel f := …
```

**def** `Factored418.Bounded`

```lean
def Bounded (n : ℕ) (f : Fm) := ∀ c ∈ f, ∀ p ∈ c, p.1 < n
```

**theorem** `Factored418.lowers` (proof elided · prova elidida)

```lean
theorem lowers (n : ℕ) (f : Fm) (h : Bounded (n+1) f) : Bounded n (project f) := …
```

**def** `Factored418.work`

```lean
def work (f : Fm) : ℕ := f.length + (rows f).length + (rows f).length^2
```

**def** `Factored418.run`

```lean
def run : ℕ → Fm → Bool × ℕ
  | 0, f => (f.isEmpty,1)
  | n+1, f =>
      let out := run n (project f)
      (out.1,work f + out.2)
```

**theorem** `Factored418.run_ok` (proof elided · prova elidida)

```lean
theorem run_ok (n : ℕ) (f : Fm) (h : Bounded n f) :
    (run n f).1 = true ↔ satisfazivel f := …
```

**def** `Factored418.solve`

```lean
def solve (f : Fm) := run (size f) f
```

**theorem** `Factored418.correct` (proof elided · prova elidida)

```lean
theorem correct (f : Fm) : (solve f).1 = decideSAT f := …
```

**theorem** `Factored418.rows_count` (proof elided · prova elidida)

```lean
theorem rows_count (f : Fm) :
    (rows f).length = (keep f).length + (side true f).length * (side false f).length := …
```

**theorem** `Factored418.partition_bound` (proof elided · prova elidida)

```lean
theorem partition_bound (f : Fm) :
    (keep f).length + (side true f).length + (side false f).length ≤ f.length := …
```

**def** `Factored418.Cheap`

```lean
def Cheap (f : Fm) := (side true f).length * (side false f).length ≤
  (side true f).length + (side false f).length
```

**theorem** `Factored418.nonexpanding` (proof elided · prova elidida)

```lean
theorem nonexpanding (f : Fm) (h : Cheap f) : (rows f).length ≤ f.length := …
```

**def** `Factored418.stable`

```lean
def stable : ℕ → Fm → Prop
  | 0,_ => True
  | n+1,f => Cheap f ∧ stable n (project f)
```

**theorem** `Factored418.stable_paid` (proof elided · prova elidida)

```lean
theorem stable_paid (n m : ℕ) (f : Fm) (hm : f.length ≤ m) (hs : stable n f) :
    (run n f).2 ≤ 1 + n * (m + m + m^2) := …
```

**def** `Factored418.extra`

```lean
def extra (f : Fm) := (rows f).length - f.length
```

**def** `Factored418.excess`

```lean
def excess : ℕ → Fm → ℕ
  | 0, _ => 0
  | n+1, f => extra f + excess n (project f)
```

**theorem** `Factored418.paid` (proof elided · prova elidida)

```lean
theorem paid (n m : ℕ) (f : Fm) (h : f.length + excess n f ≤ m) :
    (run n f).2 ≤ 1 + n * (m+m+m^2) := …
```

**theorem** `Factored418.paid_raw` (proof elided · prova elidida)

```lean
theorem paid_raw (f : Fm) :
    (solve f).1 = decideSAT f ∧
    (solve f).2 ≤ 1 + size f * ((f.length + excess (size f) f) +
      (f.length + excess (size f) f) + (f.length + excess (size f) f)^2) := …
```

### `TGLExt.Fatoracao418.Hybrid` · v418 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/Hybrid.lean)

> A total reader on raw CNF. Eliminate a non-expanding bucket, use the
>     polynomial binary subroutine, or pay for both restrictions.

**structure** `Factored418.Reading`

```lean
structure Reading where
  answer : Bool
  cost : ℕ
  leaves : ℕ
  depth : ℕ
```

**def** `Factored418.binaryTest`

```lean
def binaryTest (f : Fm) : Bool := f.all fun c => decide (c.length ≤ 2)
```

**def** `Factored418.cheapTest`

```lean
def cheapTest (f : Fm) : Bool :=
  decide ((side true f).length * (side false f).length ≤
    (side true f).length + (side false f).length)
```

**def** `Factored418.fee`

```lean
def fee (m : ℕ) := 1+8*m
```

**def** `Factored418.hybrid`

```lean
def hybrid : ℕ → Fm → Reading
  | 0, f => ⟨f.isEmpty,1,1,0⟩
  | n+1, f =>
      let charge := fee f.length
      if binaryTest f then
        let res := run (n+1) f
        ⟨res.1,charge+res.2,1,0⟩
      else if cheapTest f then
        let r := hybrid n (project f)
        ⟨r.answer,charge + work f + r.cost,r.leaves,r.depth⟩
      else
        let a := hybrid n (fixa true f)
        let b := hybrid n (fixa false f)
        ⟨a.answer || b.answer,charge + (a.cost + b.cost),
          a.leaves+b.leaves,max a.depth b.depth + 1⟩
```

**theorem** `Factored418.decision` (proof elided · prova elidida)

```lean
theorem decision (n : ℕ) (f : Fm) (h : Bounded n f) :
    (hybrid n f).answer = true ↔ satisfazivel f := …
```

**theorem** `Factored418.fixed_rows` (proof elided · prova elidida)

```lean
theorem fixed_rows (b : Bool) (f : Fm) : (fixa b f).length ≤ f.length := …
```

**theorem** `Factored418.cheap_pass` (proof elided · prova elidida)

```lean
theorem cheap_pass (f : Fm) (h : cheapTest f = true) : Cheap f := …
```

**theorem** `Factored418.binary_pass` (proof elided · prova elidida)

```lean
theorem binary_pass (f : Fm) (h : binaryTest f = true) : Binary f := …
```

**theorem** `Factored418.depth_count` (proof elided · prova elidida)

```lean
theorem depth_count (n : ℕ) (f : Fm) :
    1 ≤ (hybrid n f).leaves ∧ (hybrid n f).leaves ≤ 2^(hybrid n f).depth ∧
    (hybrid n f).depth ≤ n := …
```

**def** `Factored418.layer`

```lean
def layer (m : ℕ) := fee m + perRound m
```

**def** `Factored418.path`

```lean
def path (n m : ℕ) := 1 + n * layer m
```

**theorem** `Factored418.next_path` (proof elided · prova elidida)

```lean
theorem next_path (n m : ℕ) : path (n+1) m = layer m + path n m := …
```

**theorem** `Factored418.add_charge` (proof elided · prova elidida)

```lean
theorem add_charge (n m s r : ℕ) (h : 1 ≤ s) (hr : r ≤ s * path n m) :
    layer m + r ≤ s * path (n+1) m := …
```

**theorem** `Factored418.hybrid_paid` (proof elided · prova elidida)

```lean
theorem hybrid_paid (n m : ℕ) (f : Fm) (h : Bounded n f) (hm : f.length ≤ m)
    (hb : 1+2*n*(2*n+1) ≤ m) :
    (hybrid n f).cost ≤ (hybrid n f).leaves * path n m := …
```

**def** `Factored418.readRaw`

```lean
def readRaw (f : Fm) := hybrid (size f) f
```

**def** `Factored418.allowance`

```lean
def allowance (l : ℕ) := path l (l+(1+2*l*(2*l+1)))
```

**theorem** `Factored418.charged_decision` (proof elided · prova elidida)

```lean
theorem charged_decision (f : Fm) :
    (readRaw f).answer = decideSAT f ∧
    (readRaw f).cost ≤ (readRaw f).leaves * allowance (size f) ∧
    (readRaw f).leaves ≤ 2^(readRaw f).depth := …
```

**theorem** `Factored418.logarithmic_budget` (proof elided · prova elidida)

```lean
theorem logarithmic_budget (f : Fm) (a : ℕ)
    (h : 2^(readRaw f).depth ≤ (size f + 1)^a) :
    (readRaw f).cost ≤ (size f + 1)^a * allowance (size f) := …
```

**def** `Factored418.forced`

```lean
def forced : ℕ → Fm → Prop
  | 0, _ => True
  | k+1,f => binaryTest f = false ∧ cheapTest f = false ∧
      forced k (fixa true f) ∧ forced k (fixa false f)
```

**theorem** `Factored418.forced_cost` (proof elided · prova elidida)

```lean
theorem forced_cost (k n : ℕ) (f : Fm) (h : forced k f) (hn : k ≤ n) :
    2^k ≤ (hybrid n f).leaves ∧ 2^k ≤ (hybrid n f).cost := …
```

### `TGLExt.Gravity418.Commutation` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Gravity418/Commutation.lean)

**theorem** `Gravity418.pr_identification` (proof elided · prova elidida)

```lean
theorem pr_identification (i j k l : Bool) :
    Ppar (i,j) (k,l) =
    pairRecord (if i then 1 else 0,if j then 1 else 0) (if k then 1 else 0,if l then 1 else 0) := …
```

**theorem** `Gravity418.paired_modular_transport` (proof elided · prova elidida)

```lean
theorem paired_modular_transport (ρ : M2) (t : ℝ) :
    transport (modPow ρ t) PsionCanto.bellVec = PsionCanto.bellVec := …
```

**theorem** `Gravity418.record_idem` (proof elided · prova elidida)

```lean
theorem record_idem : pairRecord * pairRecord = pairRecord := …
```

**theorem** `Gravity418.block_flow` (proof elided · prova elidida)

```lean
theorem block_flow (P : SiteProfile) (t : ℝ) (X Y : Record) :
    flowLevel P t 1 (leituraDe X Y) =
      leituraDe (flowLevel P t 1 X) (flowLevel P t 1 Y) := …
```

**theorem** `Gravity418.quarter_turn` (proof elided · prova elidida)

```lean
theorem quarter_turn (P : SiteProfile) (h : gap P ≠ 0) :
    let t := …
```

**theorem** `Gravity418.reading_iff_balance` (proof elided · prova elidida)

```lean
theorem reading_iff_balance (P : SiteProfile) :
    (∀ (t : ℝ) (X : Record), flowLevel P t 1 (leituraDe pairRecord X) =
      leituraDe pairRecord (flowLevel P t 1 X)) ↔ P.w 0 + P.w 1 = 1 := …
```

**theorem** `Gravity418.two_expectations` (proof elided · prova elidida)

```lean
theorem two_expectations (P : SiteProfile) :
    (∀ (t : ℝ) (X : TowerHilbert P →L[ℂ] TowerHilbert P),
      modularConjugation P t (towerExpectation P 1 X) =
        towerExpectation P 1 (modularConjugation P t X)) ∧
    ((∀ (t : ℝ) (X : Record), modularConjugation P t
        (towerPi P (N := 1) (leituraDe pairRecord X)) =
        towerPi P (N := 1) (leituraDe pairRecord (flowLevel P t 1 X))) ↔
      P.w 0 + P.w 1 = 1) := …
```

### `TGLExt.Gravity418.GravitonParity` · v418 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Gravity418/GravitonParity.lean)

**abbrev** `Gravity418.Bit`

```lean
abbrev Bit := Fin 2
```

**abbrev** `Gravity418.Pair`

```lean
abbrev Pair := Bit × Bit
```

**def** `Gravity418.equality`

```lean
def equality (x : Vec4) : Vec4 := fun p => if p.1 = p.2 then x p else 0
```

**def** `Gravity418.reverseBoth`

```lean
def reverseBoth (x : Vec4) : Vec4 := fun p => x (1-p.1,1-p.2)
```

**def** `Gravity418.samePhase`

```lean
def samePhase (x : Vec4) : Vec4 := fun p => (x p + reverseBoth x p) / 2
```

**theorem** `Gravity418.reverse_twice` (proof elided · prova elidida)

```lean
theorem reverse_twice (x : Vec4) : reverseBoth (reverseBoth x) = x := …
```

**theorem** `Gravity418.projections_commute` (proof elided · prova elidida)

```lean
theorem projections_commute (x : Vec4) :
    samePhase (equality x) = equality (samePhase x) := …
```

**theorem** `Gravity418.joint_projector` (proof elided · prova elidida)

```lean
theorem joint_projector (x : Vec4) :
    equality (samePhase x) = bellProjectorR.mulVec x := …
```

**theorem** `Gravity418.equality_alone` (proof elided · prova elidida)

```lean
theorem equality_alone :
    equality (bsign 1) = bsign 1 ∧ bsign 1 ≠ 0 ∧
    bellProjectorR.mulVec (bsign 1) = 0 := …
```

**theorem** `Gravity418.joint_fixed` (proof elided · prova elidida)

```lean
theorem joint_fixed (x : Vec4) :
    bellProjectorR.mulVec x = x ↔ equality x = x ∧ reverseBoth x = x := …
```

**theorem** `Gravity418.fixed_flow` (proof elided · prova elidida)

```lean
theorem fixed_flow {β g : ℝ} (hb : 0 < β) (hg : 0 < g) (x : Vec4) :
    (∀ t, psionFlow β g t x = x) ↔ equality x = x ∧ reverseBoth x = x := …
```

**theorem** `Gravity418.limit_flow` (proof elided · prova elidida)

```lean
theorem limit_flow {β g : ℝ} (hb : 0 < β) (hg : 0 < g) (x : Vec4) :
    Filter.Tendsto (fun t : ℝ => psionFlow β g t x) Filter.atTop
      (nhds (equality (samePhase x))) := …
```

**theorem** `Gravity418.pair_readout` (proof elided · prova elidida)

```lean
theorem pair_readout (x : Vec4) :
    canonicalGravitonShadow.PG.mulVec (fun q => (x q : ℂ)) =
      fun p => ((equality (samePhase x) p : ℝ) : ℂ) := …
```

**abbrev** `Gravity418.M2`

```lean
abbrev M2 := Matrix Bit Bit ℂ
```

**def** `Gravity418.transport`

```lean
def transport (U : M2) (v : Pair → ℂ) : Pair → ℂ := fun p =>
  ∑ i : Bit, ∑ j : Bit, U p.1 i * star (U p.2 j) * v (i,j)
```

**theorem** `Gravity418.conjugate_transport` (proof elided · prova elidida)

```lean
theorem conjugate_transport (U : M2) (hu : U * Uᴴ = 1) :
    transport U bellVec = bellVec := …
```

**theorem** `Gravity418.transported_corner` (proof elided · prova elidida)

```lean
theorem transported_corner (U : M2) (hu : U * Uᴴ = 1) :
    cornerOf (transport U bellVec) = canonicalGravitonShadow.PG := …
```

### `TGLExt.Gravity418.GravitonTower` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Gravity418/GravitonTower.lean)

**abbrev** `Gravity418.SitePair`

```lean
abbrev SitePair := chainIdx 1
```

**abbrev** `Gravity418.Record`

```lean
abbrev Record := Matrix SitePair SitePair ℂ
```

**def** `Gravity418.pairRecord`

```lean
def pairRecord : Record := canonicalGravitonShadow.PG
```

**def** `Gravity418.pairOperator`

```lean
def pairOperator (P : SiteProfile) := towerPi P (N := 1) pairRecord
```

**theorem** `Gravity418.record_entries` (proof elided · prova elidida)

```lean
theorem record_entries (i j : SitePair) :
    pairRecord i j = if i.1 = i.2 ∧ j.1 = j.2 then (2⁻¹ : ℂ) else 0 := …
```

**theorem** `Gravity418.level_faithful` (proof elided · prova elidida)

```lean
theorem level_faithful (P : SiteProfile) {x y : Record}
    (eq : towerPi P (N := 1) x = towerPi P (N := 1) y) : x = y := …
```

**theorem** `Gravity418.expectation_at_every_time` (proof elided · prova elidida)

```lean
theorem expectation_at_every_time (P : SiteProfile) (t : ℝ) :
    towerExpectation P 1 (modularConjugation P t (pairOperator P)) =
      modularConjugation P t (pairOperator P) := …
```

**theorem** `Gravity418.expectation_inhabited` (proof elided · prova elidida)

```lean
theorem expectation_inhabited (P : SiteProfile) :
    towerExpectation P 1 (pairOperator P) = pairOperator P ∧ pairOperator P ≠ 0 := …
```

**def** `Gravity418.gap`

```lean
def gap (P : SiteProfile) :=
  Real.log (towerW P 1 (0,0)) - Real.log (towerW P 1 (1,1))
```

**theorem** `Gravity418.gap_iff` (proof elided · prova elidida)

```lean
theorem gap_iff (P : SiteProfile) :
    gap P = 0 ↔ P.w 0 + P.w 1 = 1 := …
```

**theorem** `Gravity418.coherence` (proof elided · prova elidida)

```lean
theorem coherence (P : SiteProfile) (t : ℝ) :
    flowLevel P t 1 pairRecord (0,0) (1,1) =
      modularPhase t (gap P) * (2⁻¹ : ℂ) := …
```

**theorem** `Gravity418.nonzero_gap_moves_pair` (proof elided · prova elidida)

```lean
theorem nonzero_gap_moves_pair (P : SiteProfile) (h : gap P ≠ 0) :
    modularConjugation P (Real.pi / gap P) (pairOperator P) ≠ pairOperator P := …
```

**theorem** `Gravity418.fixed_if_balanced` (proof elided · prova elidida)

```lean
theorem fixed_if_balanced (P : SiteProfile) (h : gap P = 0) (t : ℝ) :
    flowLevel P t 1 pairRecord = pairRecord := …
```

**theorem** `Gravity418.stationary_iff` (proof elided · prova elidida)

```lean
theorem stationary_iff (P : SiteProfile) :
    (∀ t, modularConjugation P t (pairOperator P) = pairOperator P) ↔
      P.w 0 + P.w 1 = 1 := …
```

### `TGLExt.Gravity418.StateDefect` · v418 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Gravity418/StateDefect.lean)

**theorem** `Gravity418.sum_four` (proof elided · prova elidida)

```lean
theorem sum_four (f : SitePair → ℂ) :
    ∑ i, f i = f (0,0) + f (0,1) + (f (1,0) + f (1,1)) := …
```

**theorem** `Gravity418.product_four` (proof elided · prova elidida)

```lean
theorem product_four (A B : Record) (i j : SitePair) :
    (A*B) i j = A i (0,0)*B (0,0) j + A i (0,1)*B (0,1) j +
      (A i (1,0)*B (1,0) j + A i (1,1)*B (1,1) j) := …
```

**theorem** `Gravity418.state_four` (proof elided · prova elidida)

```lean
theorem state_four (P : SiteProfile) (A : Record) :
    tState P 1 A =
      ((towerW P 1 (0,0) : ℝ) : ℂ) * A (0,0) (0,0) +
      ((towerW P 1 (0,1) : ℝ) : ℂ) * A (0,1) (0,1) +
      (((towerW P 1 (1,0) : ℝ) : ℂ) * A (1,0) (1,0) +
       ((towerW P 1 (1,1) : ℝ) : ℂ) * A (1,1) (1,1)) := …
```

**theorem** `Gravity418.read_diagonal` (proof elided · prova elidida)

```lean
theorem read_diagonal (X : Record) :
    let Y := …
```

**theorem** `Gravity418.state_defect` (proof elided · prova elidida)

```lean
theorem state_defect (P : SiteProfile) (X : Record) :
    tState P 1 (leituraDe pairRecord X) - tState P 1 X =
    ((P.w 0 + P.w 1 - 1 : ℝ) : ℂ) / 2 * (X (1,1) (1,1) - X (0,0) (0,0)) := …
```

**def** `Gravity418.read11`

```lean
def read11 : Record := Matrix.of fun i j => if i = (1,1) ∧ j = (1,1) then 1 else 0
```

**theorem** `Gravity418.one_test` (proof elided · prova elidida)

```lean
theorem one_test (P : SiteProfile) :
    tState P 1 (leituraDe pairRecord read11) - tState P 1 read11 =
    ((P.w 0 + P.w 1 - 1 : ℝ) : ℂ) / 2 := …
```

**theorem** `Gravity418.preserves_iff_balance` (proof elided · prova elidida)

```lean
theorem preserves_iff_balance (P : SiteProfile) :
    (∀ X : Record, tState P 1 (leituraDe pairRecord X) = tState P 1 X) ↔
      P.w 0 + P.w 1 = 1 := …
```

**theorem** `Gravity418.during_state` (proof elided · prova elidida)

```lean
theorem during_state (P : SiteProfile) (β : ℝ) (hb : 0 ≤ β) (n : ℕ) (X : Record) :
    tState P 1 ((passo pairRecord β)^[n] X) - tState P 1 X =
    (1-(((1-β)^n : ℝ) : ℂ)) * (((P.w 0 + P.w 1 - 1 : ℝ) : ℂ) / 2 *
      (X (1,1) (1,1) - X (0,0) (0,0))) := …
```

**theorem** `Gravity418.one_test_and_flow` (proof elided · prova elidida)

```lean
theorem one_test_and_flow (P : SiteProfile) :
    (tState P 1 (leituraDe pairRecord read11) = tState P 1 read11 ↔
      ∀ t, modularConjugation P t (pairOperator P) = pairOperator P) ∧
    ((∀ X : Record, tState P 1 (leituraDe pairRecord X) = tState P 1 X) ↔
      ∀ (t : ℝ) (X : Record), flowLevel P t 1 (leituraDe pairRecord X) =
        leituraDe pairRecord (flowLevel P t 1 X)) ∧
    ((∃ y, Tendsto (fun t : ℝ => modularFlow P t (pairState P)) atTop (nhds y)) ↔
      P.w 0 + P.w 1 = 1) := …
```

### `TGLExt.Gravity418.Traversal` · v418 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Gravity418/Traversal.lean)

**def** `Gravity418.complementary`

```lean
def complementary (r : ℝ) (lo : 0 < r) (hi : r < 1) : SiteProfile where
  w n := if n = 0 then r else 1-r
  pos := by intro n;split <;> linarith
  lt_one := by intro n;split <;> linarith
```

**theorem** `Gravity418.complementary_balance` (proof elided · prova elidida)

```lean
theorem complementary_balance (r : ℝ) (lo : 0 < r) (hi : r < 1) :
    (complementary r lo hi).w 0 + (complementary r lo hi).w 1 = 1 := …
```

**def** `Gravity418.otherPair`

```lean
def otherPair : Record := Matrix.of fun i j =>
  if i.1 ≠ i.2 ∧ j.1 ≠ j.2 then (2⁻¹:ℂ) else 0
```

**theorem** `Gravity418.genuine_flow` (proof elided · prova elidida)

```lean
theorem genuine_flow (r : ℝ) (lo : 0 < r) (hi : r < 1) (mid : r ≠ 1/2) :
    let P := …
```

**theorem** `Gravity418.during_traversal` (proof elided · prova elidida)

```lean
theorem during_traversal (P : SiteProfile) (bal : P.w 0 + P.w 1 = 1)
    (β : ℝ) (hb : 0 ≤ β) (t : ℝ) (n : ℕ) (X : Record) :
    flowLevel P t 1 ((passo pairRecord β)^[n] X) =
      (passo pairRecord β)^[n] (flowLevel P t 1 X) := …
```

**theorem** `Gravity418.expectation_limit_after_transport` (proof elided · prova elidida)

```lean
theorem expectation_limit_after_transport (P : SiteProfile) (t : ℝ)
    (X : TowerHilbert P →L[ℂ] TowerHilbert P) :
    Tendsto (fun N => modularConjugation P t (towerExpectation P N X) (hOmega P))
      atTop (nhds (modularConjugation P t X (hOmega P))) := …
```

### `TGLExt.Gravity418.TwoClocks` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Gravity418/TwoClocks.lean)

**theorem** `Gravity418.orbit_limit_fixed` (proof elided · prova elidida)

```lean
theorem orbit_limit_fixed {P : SiteProfile} {x y : TowerHilbert P}
    (h : Tendsto (fun t : ℝ => modularFlow P t x) atTop (𝓝 y)) (s : ℝ) :
    modularFlow P s x = x := …
```

**def** `Gravity418.pairState`

```lean
def pairState (P : SiteProfile) := pairOperator P (hOmega P)
```

**theorem** `Gravity418.pair_covariance` (proof elided · prova elidida)

```lean
theorem pair_covariance (P : SiteProfile) (t : ℝ) :
    modularFlow P t (pairState P) = levelEmbedding P 1 (flowLevel P t 1 pairRecord) := …
```

**theorem** `Gravity418.infinite_time_iff` (proof elided · prova elidida)

```lean
theorem infinite_time_iff (P : SiteProfile) :
    (∃ y, Tendsto (fun t : ℝ => modularFlow P t (pairState P)) atTop (𝓝 y)) ↔
      P.w 0 + P.w 1 = 1 := …
```

**abbrev** `Gravity418.BoolRecord`

```lean
abbrev BoolRecord := Matrix (Bool × Bool) (Bool × Bool) ℂ
```

**def** `Gravity418.within`

```lean
def within (β ε : ℝ) (ρ : BoolRecord) (k : ℕ) :=
  ∀ p q, dist (((passo Ppar β)^[k] ρ) p q) (leituraDe Ppar ρ p q) < ε
```

**theorem** `Gravity418.finite_observation` (proof elided · prova elidida)

```lean
theorem finite_observation {β ε : ℝ} (hb : 0 < β) (h1 : β < 1)
    (he : 0 < ε) (ρ : BoolRecord) (hρ : leituraDe Ppar ρ ≠ ρ) :
    ∃ d, IsLeast {k : ℕ | within β ε ρ k} d ∧
      (passo Ppar β)^[d] ρ ≠ leituraDe Ppar ρ ∧
      leituraDe Ppar ((passo Ppar β)^[d] ρ) = leituraDe Ppar ρ := …
```

### `TGLExt.OACEAEsperancaCondicional` · v418 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OACEAEsperancaCondicional.lean)

> # O A_C e a esperança condicional
>
> Leitura [ONTO]: então o funcional mínimo de energia é o operador da esperança condicional.
>
> `H` é o operador do custo (`A_C = −H`, kernel selado `MinimoFuncionalDeEnergia`); `E` é a esperança condicional,
> o projetor nos Nomes (`OProjetorNosNomes.projetor`). Os dois são diagonais na mesma base; os enunciados abaixo
> são sobre as suas diagonais, `custo(x)` e `[custo(x) = 0]`.
>
> **Derivado.**
>
> 1. `o_a_c_anula_a_esperanca`: `H·E = 0`: a energia é zero em tudo o que a esperança guarda.
> 2. ★ `o_passo_tende_a_esperanca`: em cada palavra, `0 ≤ r^(k·custo) − E ≤ rᵏ`: a esperança é o limite do passo
>    que o `A_C` gera.
> 3. ★ `a_identificacao_exata`: `H = 1 − E` (isto é, `A_C = E − 1`) se e só se nenhuma palavra viola mais de uma
>    cláusula. `o_a_c_fica_abaixo`: em geral `1 − E ≤ H`.
> 4. ★ `onde_o_a_c_e_a_esperanca_a_energia_local_decide`: onde a identificação é exata, `posto + derivada no
>    zero = 2ⁿ`, e há Nome se e só se a soma por cláusula é menor que `2ⁿ`: a leitura local decide.
>    `num_grupo_so_a_derivada_no_zero_decide`: condição lida do traço (cláusulas duas a duas com uma letra em
>    faces opostas).
> 5. ★ `a_esperanca_e_polinomio_do_custo`: em geral, `E = ∏_{j=1..J} (1 − H/j)` sempre que nenhuma palavra viola
>    mais de `J` cláusulas: a esperança é um polinômio de grau `J` no `A_C`.
>
> **Onde para.** ★ PAREDE `fora_da_identificacao_a_energia_local_erra`: numa fórmula em que uma palavra viola
> duas cláusulas, a soma por cláusula chega a `2ⁿ` e há Nome. O grau do polinômio do item 5 é o maior número de
> cláusulas violadas por uma palavra, e o traço da potência `j` de `H` tem `mʲ` parcelas.
>
> `AFronteira` segue [OPEN].

**def** `TGLExt.OACEAEsperancaCondicional.H`

> O operador do custo, na base das palavras (`A_C = −H`).

```lean
noncomputable def H (φ : CNF n) : Matrix (Assignment n) (Assignment n) ℝ :=
  Matrix.diagonal fun x => (custoCNF φ x : ℝ)
```

**theorem** `TGLExt.OACEAEsperancaCondicional.o_a_c_anula_a_esperanca` (proof elided · prova elidida)

> `H·E = 0`.

```lean
theorem o_a_c_anula_a_esperanca (φ : CNF n) : H φ * projetor φ = 0 := …
```

**theorem** `TGLExt.OACEAEsperancaCondicional.o_passo_tende_a_esperanca` (proof elided · prova elidida)

> ★ **O PASSO TENDE À ESPERANÇA**, palavra a palavra.

```lean
theorem o_passo_tende_a_esperanca (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k c : ℕ) :
    0 ≤ r ^ (k * c) - (if c = 0 then (1 : ℝ) else 0) ∧
    r ^ (k * c) - (if c = 0 then (1 : ℝ) else 0) ≤ r ^ k := …
```

**theorem** `TGLExt.OACEAEsperancaCondicional.o_a_c_fica_abaixo` (proof elided · prova elidida)

> Em geral, `1 − E ≤ H`.

```lean
theorem o_a_c_fica_abaixo (c : ℕ) : 1 - (if c = 0 then (1 : ℝ) else 0) ≤ (c : ℝ) := …
```

**theorem** `TGLExt.OACEAEsperancaCondicional.a_identificacao_exata` (proof elided · prova elidida)

> ★ **A IDENTIFICAÇÃO EXATA.** `H = 1 − E` se e só se nenhuma palavra viola mais de uma cláusula.

```lean
theorem a_identificacao_exata (φ : CNF n) :
    (∀ x : Assignment n,
      (custoCNF φ x : ℝ) = 1 - (if custoCNF φ x = 0 then (1 : ℝ) else 0)) ↔
    ∀ x : Assignment n, custoCNF φ x ≤ 1 := …
```

**theorem** `TGLExt.OACEAEsperancaCondicional.onde_o_a_c_e_a_esperanca_a_energia_local_decide` (proof elided · prova elidida)

> ★ **ONDE O A_C É A ESPERANÇA, A ENERGIA LOCAL DECIDE.**

```lean
theorem onde_o_a_c_e_a_esperanca_a_energia_local_decide (φ : CNF n)
    (h : ∀ x : Assignment n, custoCNF φ x ≤ 1) :
    nomes φ + total φ = 2 ^ n ∧ (SAT φ ↔ total φ < 2 ^ n) := …
```

**theorem** `TGLExt.OACEAEsperancaCondicional.num_grupo_so_a_derivada_no_zero_decide` (proof elided · prova elidida)

> Condição lida do traço: cláusulas duas a duas com uma letra em faces opostas.

```lean
theorem num_grupo_so_a_derivada_no_zero_decide (φ : CNF n) (hg : φ.Pairwise conflitam) :
    SAT φ ↔ total φ < 2 ^ n := …
```

**theorem** `TGLExt.OACEAEsperancaCondicional.a_esperanca_e_polinomio_do_custo` (proof elided · prova elidida)

> ★ **A ESPERANÇA É UM POLINÔMIO DO CUSTO**, de grau o maior número de cláusulas violadas.

```lean
theorem a_esperanca_e_polinomio_do_custo (J c : ℕ) (h : c ≤ J) :
    (∏ j ∈ range J, (1 - (c : ℝ) / ((j : ℝ) + 1))) = if c = 0 then 1 else 0 := …
```

**theorem** `TGLExt.OACEAEsperancaCondicional.fora_da_identificacao_a_energia_local_erra` (proof elided · prova elidida)

> ★ **PAREDE.** Fora da identificação a energia local erra: a soma por cláusula chega a `2ⁿ` e há Nome.

```lean
theorem fora_da_identificacao_a_energia_local_erra :
    SAT ORelogioDoPareamento.comPar ∧ ¬ total ORelogioDoPareamento.comPar < 2 ^ 2 := …
```

### `TGLExt.OAlvoDaCota` · v418 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OAlvoDaCota.lean)

> # O alvo da cota, com o Nome sendo a fórmula
>
> [INPUT] Fórmula = custo da aplicação de um ato conservado; a fórmula dá a palavra; NOME = fórmula.
>
> O alvo, na forma do sinal transportado: os restos distintos que atravessam cada corte nunca passam de um
> polinômio do tamanho da fórmula.
>
> 1. `AlvoPelosRestos`: o alvo na ordem da fita. `AlvoEmAlgumaOrdem`: o alvo com a ordem escolhida para cada fórmula.
> 2. `do_alvo_ao_relogio`: o alvo dá o leitor por camadas correto com trabalho polinomial (em unidades do leitor, não
>    em transições da TM2).
> 3. `a_ordem_da_fita_serve`: o alvo na ordem da fita dá o alvo em alguma ordem.
> 4. ★ PAREDE `os_restos_do_igual`: a fórmula `igual t` (2t letras, 2t cláusulas de duas letras: as duas metades
>    da palavra coincidem) tem pelo menos `2ᵗ` restos distintos no corte `t`, na ordem da fita.
>    `o_leitor_paga_no_igual`: o leitor por camadas paga `2·2ᵗ` nela.
>
> O que NÃO está aqui: `AlvoEmAlgumaOrdem` não está provado nem refutado neste kernel. A parede acima é de uma ordem
> (a da fita); na ordem que alterna as duas metades o mesmo conteúdo tem poucos restos. `AFronteira` segue [OPEN].

**def** `TGLExt.OAlvoDaCota.AlvoPelosRestos`

> O alvo, na ordem da fita: os restos de cada corte cabem em um polinômio do tamanho da fórmula.

```lean
def AlvoPelosRestos : Prop :=
  ∃ c : ℕ, ∀ f : Fm, ∀ k, k ≤ size f → (camada f k).length ≤ (size f + 1) ^ c
```

**def** `TGLExt.OAlvoDaCota.AlvoEmAlgumaOrdem`

> O alvo com a ordem lida de cada fórmula. O polinômio é do tamanho da fórmula original.

```lean
def AlvoEmAlgumaOrdem : Prop :=
  ∃ c : ℕ, ∀ f : Fm, ∃ e : ℕ ≃ ℕ,
    ∀ k, k ≤ size (renameAll e f) → (camada (renameAll e f) k).length ≤ (size f + 1) ^ c
```

**theorem** `TGLExt.OAlvoDaCota.do_alvo_ao_relogio` (proof elided · prova elidida)

> Do alvo ao relógio do leitor por camadas.

```lean
theorem do_alvo_ao_relogio (h : AlvoPelosRestos) :
    ∃ c : ℕ, ∀ f : Fm,
      (PaidCut418.solve f).1 = decideSAT f ∧ (PaidCut418.solve f).2 ≤ budget (size f) ((size f + 1) ^ c) := …
```

**theorem** `TGLExt.OAlvoDaCota.renomear_pela_identidade` (proof elided · prova elidida)

```lean
theorem renomear_pela_identidade (f : Fm) : renameAll (Equiv.refl ℕ) f = f := …
```

**theorem** `TGLExt.OAlvoDaCota.a_ordem_da_fita_serve` (proof elided · prova elidida)

```lean
theorem a_ordem_da_fita_serve (h : AlvoPelosRestos) : AlvoEmAlgumaOrdem := …
```

**def** `TGLExt.OAlvoDaCota.igual`

> As duas metades da palavra coincidem, letra a letra.

```lean
def igual (t : ℕ) : Fm :=
  (List.range t).flatMap fun i => [[(i, true), (t + i, false)], [(i, false), (t + i, true)]]
```

**theorem** `TGLExt.OAlvoDaCota.le_igual` (proof elided · prova elidida)

```lean
theorem le_igual (t : ℕ) (w : List Bool) :
    verificaNaFita (igual t) w = true ↔
      ∀ i, i < t → (w[i]? = some true ∨ w[t + i]? = some false) ∧
        (w[i]? = some false ∨ w[t + i]? = some true) := …
```

**theorem** `TGLExt.OAlvoDaCota.so_casa_consigo` (proof elided · prova elidida)

```lean
theorem so_casa_consigo (t : ℕ) (u v : List Bool) (hu : u.length = t) (hv : v.length = t) :
    verificaNaFita (igual t) (u ++ v) = true ↔ u = v := …
```

**theorem** `TGLExt.OAlvoDaCota.os_restos_do_igual` (proof elided · prova elidida)

> ★ **PAREDE (ordem da fita).** No corte do meio, o `igual t` tem pelo menos `2ᵗ` restos distintos.

```lean
theorem os_restos_do_igual (t : ℕ) : 2 ^ t ≤ (camada (igual t) t).length := …
```

**theorem** `TGLExt.OAlvoDaCota.o_igual_e_curto` (proof elided · prova elidida)

```lean
theorem o_igual_e_curto (t : ℕ) : ∀ C ∈ igual t, C.length = 2 ∧ ∀ p ∈ C, p.1 < 2 * t := …
```

**theorem** `TGLExt.OAlvoDaCota.o_leitor_paga_no_igual` (proof elided · prova elidida)

> O leitor por camadas paga a parede.

```lean
theorem o_leitor_paga_no_igual (t : ℕ) (ht : 0 < t) : 2 * 2 ^ t ≤ (PaidCut418.solve (igual t)).2 := …
```

### `TGLExt.OChaoDoEspectro` · v418 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OChaoDoEspectro.lean)

> # O chão do espectro
>
> Leitura [ONTO]: O relógio e a fronteira; é o espectro do vazio; é o chão
> de Hilbert; é o assento do firmamento, o útero do cosmos; a mãe.
>
> Este módulo tipa o chão sobre as fórmulas da casa. A energia de uma leitura
> (`OJNoZeroEOZeroDeZ.energia`) é o número de cláusulas que ela não cumpre; `chao n f` é a
> menor energia entre as leituras de `n` letras.
>
> * `o_chao_esta_abaixo_de_toda_leitura`: `chao n f ≤ energia f x` para toda leitura de `n`
>   letras. `o_chao_e_atingido`: alguma leitura de `n` letras tem exatamente a energia do chão.
> * `o_chao_nao_passa_do_numero_de_clausulas`.
> * `★ o_chao_e_zero_sse_tem_nome`: numa fórmula sobre as `n` primeiras variáveis, o chão é
>   zero se e somente se a fórmula tem Nome. `o_bit_do_sentido_e_o_chao`: `decideSAT f` é o
>   bit «o chão é zero».
> * `o_zero_absoluto_e_o_chao_levantado`: o zero absoluto é o chão acima de zero.
> * `★ cada_clausula_levanta_o_chao_no_maximo_um_degrau`: acrescentar uma cláusula não baixa o
>   chão e o levanta no máximo de um.
>
> O que NÃO está aqui: cota. `chao` é definido como mínimo sobre as `2^n` leituras
> (`a_enumeracao_paga_tudo`); os teoremas dizem o que o chão é, não quanto custa achá-lo.
> Saber se o chão é zero é o sentido; saber a altura do chão é pergunta pelo menos tão cara.
> Não há aqui ligação provada entre o chão e o resíduo da regra podada
> (`OResiduoEORelogio`). `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OChaoDoEspectro.piso`

> O menor valor de `g` numa lista de leituras, com teto `B`.

```lean
def piso (g : List Bool → ℕ) (B : ℕ) (L : List (List Bool)) : ℕ :=
  L.foldr (fun x m => min (g x) m) B
```

**theorem** `TGLExt.OChaoDoEspectro.piso_cons` (proof elided · prova elidida)

```lean
theorem piso_cons (g : List Bool → ℕ) (B : ℕ) (y : List Bool) (L : List (List Bool)) :
    piso g B (y :: L) = min (g y) (piso g B L) := …
```

**theorem** `TGLExt.OChaoDoEspectro.piso_le_mem`

```lean
theorem piso_le_mem (g : List Bool → ℕ) (B : ℕ) :
    ∀ (L : List (List Bool)) (x : List Bool), x ∈ L → piso g B L ≤ g x
  | [], x, h => by simp at h
  | y :: L, x, h => by
      rw [piso_cons]
      rcases List.mem_cons.mp h with h1 | h1
      · rw [h1]
        exact Nat.min_le_left _ _
      · exact Nat.le_trans (Nat.min_le_right _ _) (piso_le_mem g B L x h1)
```

**theorem** `TGLExt.OChaoDoEspectro.piso_le_teto`

```lean
theorem piso_le_teto (g : List Bool → ℕ) (B : ℕ) :
    ∀ L : List (List Bool), piso g B L ≤ B
  | [] => Nat.le_refl _
  | y :: L => by
      rw [piso_cons]
      exact Nat.le_trans (Nat.min_le_right _ _) (piso_le_teto g B L)
```

**theorem** `TGLExt.OChaoDoEspectro.piso_atingido`

```lean
theorem piso_atingido (g : List Bool → ℕ) (B : ℕ) :
    ∀ L : List (List Bool), piso g B L = B ∨ ∃ x ∈ L, piso g B L = g x
  | [] => Or.inl rfl
  | y :: L => by
      rw [piso_cons]
      rcases Nat.le_total (g y) (piso g B L) with h | h
      · right
        exact ⟨y, List.mem_cons_self, Nat.min_eq_left h⟩
      · rw [Nat.min_eq_right h]
        rcases piso_atingido g B L with h1 | ⟨x, hx, h1⟩
        · left
          exact h1
        · right
          exact ⟨x, List.mem_cons_of_mem _ hx, h1⟩
```

**def** `TGLExt.OChaoDoEspectro.chao`

> O chão: a menor energia entre as leituras de `n` letras.

```lean
def chao (n : ℕ) (f : List (List (ℕ × Bool))) : ℕ :=
  piso (energia f) f.length (palavras n)
```

**theorem** `TGLExt.OChaoDoEspectro.energia_le` (proof elided · prova elidida)

```lean
theorem energia_le (f : List (List (ℕ × Bool))) (x : List Bool) : energia f x ≤ f.length := …
```

**theorem** `TGLExt.OChaoDoEspectro.o_chao_esta_abaixo_de_toda_leitura` (proof elided · prova elidida)

> O chão está abaixo de toda leitura.

```lean
theorem o_chao_esta_abaixo_de_toda_leitura (n : ℕ) (f : List (List (ℕ × Bool)))
    (x : List Bool) (hx : x.length = n) : chao n f ≤ energia f x := …
```

**theorem** `TGLExt.OChaoDoEspectro.o_chao_nao_passa_do_numero_de_clausulas` (proof elided · prova elidida)

> O chão não passa do número de cláusulas.

```lean
theorem o_chao_nao_passa_do_numero_de_clausulas (n : ℕ) (f : List (List (ℕ × Bool))) :
    chao n f ≤ f.length := …
```

**theorem** `TGLExt.OChaoDoEspectro.o_chao_e_atingido` (proof elided · prova elidida)

> O chão é atingido por alguma leitura de `n` letras.

```lean
theorem o_chao_e_atingido (n : ℕ) (f : List (List (ℕ × Bool))) :
    ∃ x : List Bool, x.length = n ∧ chao n f = energia f x := …
```

**theorem** `TGLExt.OChaoDoEspectro.o_chao_e_zero_sse_tem_nome` (proof elided · prova elidida)

> ★ O chão é zero se e somente se a fórmula tem Nome.

```lean
theorem o_chao_e_zero_sse_tem_nome (f : List (List (ℕ × Bool))) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : chao n f = 0 ↔ satisfazivel f := …
```

**theorem** `TGLExt.OChaoDoEspectro.o_bit_do_sentido_e_o_chao` (proof elided · prova elidida)

> O bit do sentido é o bit «o chão é zero».

```lean
theorem o_bit_do_sentido_e_o_chao (f : List (List (ℕ × Bool))) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : decideSAT f = (chao n f == 0) := …
```

**theorem** `TGLExt.OChaoDoEspectro.o_zero_absoluto_e_o_chao_levantado` (proof elided · prova elidida)

> O zero absoluto é o chão levantado.

```lean
theorem o_zero_absoluto_e_o_chao_levantado (f : List (List (ℕ × Bool))) (n : ℕ) :
    zeroAbsoluto f n ↔ 0 < chao n f := …
```

**theorem** `TGLExt.OChaoDoEspectro.energia_cons` (proof elided · prova elidida)

```lean
theorem energia_cons (C : List (ℕ × Bool)) (f : List (List (ℕ × Bool))) (x : List Bool) :
    energia f x ≤ energia (C :: f) x ∧ energia (C :: f) x ≤ energia f x + 1 := …
```

**theorem** `TGLExt.OChaoDoEspectro.cada_clausula_levanta_o_chao_no_maximo_um_degrau` (proof elided · prova elidida)

> ★ Cada cláusula levanta o chão no máximo um degrau, e nunca o baixa.

```lean
theorem cada_clausula_levanta_o_chao_no_maximo_um_degrau (n : ℕ) (C : List (ℕ × Bool))
    (f : List (List (ℕ × Bool))) :
    chao n f ≤ chao n (C :: f) ∧ chao n (C :: f) ≤ chao n f + 1 := …
```

### `TGLExt.OContornoEOReferente` · v418 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OContornoEOReferente.lean)

> # A leitura é do contorno; o peso é referente
>
> Leitura [ONTO]: Mas a leitura não tem que ser do peso, é do contorno, o
> peso é referente.
>
> Leitura: o contorno é a passagem, por uma só
> letra, de uma palavra bloqueada a uma palavra livre. O referente é o número de cláusulas que
> bloqueiam a palavra; o seu zero é o lado livre.
>
> * `referente u f` e `★ o_zero_do_referente_e_o_lado_livre`: `referente u f = 0` se e somente
>   se a palavra `u` lê a fórmula.
> * `★ toda_letra_da_clausula_e_uma_saida`: pôr no posto de uma letra da cláusula a face que ela
>   pede cumpre a cláusula. O contorno de UMA cláusula se lê do traço: são as suas letras.
> * `ponte v u t`: as primeiras `t` letras de `v`, o resto de `u`.
>   `a_ponte_muda_uma_letra`: `ponte v u (t+1)` e `ponte v u t` só podem diferir no posto `t`.
> * `★ do_bloqueio_ao_nome_atravessa_se_o_contorno`: se `u` está bloqueada e `v` é Nome (mesmo
>   comprimento), há um posto `t` em que `ponte v u t` está bloqueada e `ponte v u (t+1)` é
>   Nome. Havendo bloqueio, há Nome se e somente se há contorno, e ele fica a no máximo `n`
>   letras de qualquer palavra bloqueada.
>
> ## A parede, em teorema
>
> * `★ a_descida_local_do_referente_para_sem_nome`: há uma fórmula com Nome (`poco`, 3 letras,
>   6 cláusulas) e uma palavra bloqueada (`fundo`) em que virar qualquer letra faz o referente
>   subir. A palavra está bloqueada, nenhuma vizinha é Nome, e a descida local para ali.
>
> O que isto não prova: o contorno existe, mas o teorema da travessia parte de um Nome já dado
> (`v`); nenhum teorema aqui acha o posto do contorno em relógio polinomial a partir só da
> fórmula. `AFronteira` segue [OPEN].

**abbrev** `TGLExt.OContornoEOReferente.Clau`

```lean
abbrev Clau := List (ℕ × Bool)
```

**abbrev** `TGLExt.OContornoEOReferente.Form`

```lean
abbrev Form := List Clau
```

**def** `TGLExt.OContornoEOReferente.referente`

> O referente: quantas cláusulas bloqueiam a palavra.

```lean
def referente (u : List Bool) (f : Form) : ℕ := (f.filter fun C => !cumpre u C).length
```

**theorem** `TGLExt.OContornoEOReferente.referente_nil` (proof elided · prova elidida)

```lean
theorem referente_nil (u : List Bool) : referente u [] = 0 := …
```

**theorem** `TGLExt.OContornoEOReferente.referente_cons` (proof elided · prova elidida)

```lean
theorem referente_cons (u : List Bool) (C : Clau) (f : Form) :
    referente u (C :: f) = (if cumpre u C = true then 0 else 1) + referente u f := …
```

**theorem** `TGLExt.OContornoEOReferente.o_zero_do_referente_e_o_lado_livre` (proof elided · prova elidida)

> ★ O zero do referente é o lado livre do contorno.

```lean
theorem o_zero_do_referente_e_o_lado_livre (u : List Bool) (f : Form) :
    referente u f = 0 ↔ verificaNaFita f u = true := …
```

**theorem** `TGLExt.OContornoEOReferente.toda_letra_da_clausula_e_uma_saida` (proof elided · prova elidida)

> ★ Toda letra da cláusula é uma saída do bloqueio dela.

```lean
theorem toda_letra_da_clausula_e_uma_saida (u : List Bool) (C : Clau) (p : ℕ × Bool)
    (hp : p ∈ C) (hl : p.1 < u.length) : cumpre (u.set p.1 p.2) C = true := …
```

**theorem** `TGLExt.OContornoEOReferente.a_travessia` (proof elided · prova elidida)

> A travessia: de um lado ao outro, há um passo em que se atravessa.

```lean
theorem a_travessia (P : ℕ → Prop) : ∀ n, ¬ P 0 → P n → ∃ t, t < n ∧ ¬ P t ∧ P (t + 1)
  | 0, h0, hn => absurd hn h0
  | n + 1, h0, hn => by
      by_cases h : P n
      · obtain ⟨t, ht, a, b⟩ := …
```

**def** `TGLExt.OContornoEOReferente.ponte`

> As primeiras `t` letras de `v`, o resto de `u`.

```lean
def ponte (v u : List Bool) (t : ℕ) : List Bool := v.take t ++ u.drop t
```

**theorem** `TGLExt.OContornoEOReferente.ponte_zero` (proof elided · prova elidida)

```lean
theorem ponte_zero (v u : List Bool) : ponte v u 0 = u := …
```

**theorem** `TGLExt.OContornoEOReferente.ponte_fim` (proof elided · prova elidida)

```lean
theorem ponte_fim (v u : List Bool) (h : v.length = u.length) : ponte v u u.length = v := …
```

**theorem** `TGLExt.OContornoEOReferente.ponte_get` (proof elided · prova elidida)

```lean
theorem ponte_get (v u : List Bool) (t j : ℕ) (ht : t ≤ v.length) :
    (ponte v u t)[j]? = if j < t then v[j]? else u[j]? := …
```

**theorem** `TGLExt.OContornoEOReferente.a_ponte_muda_uma_letra` (proof elided · prova elidida)

> Um passo da ponte só muda a letra do posto `t`.

```lean
theorem a_ponte_muda_uma_letra (v u : List Bool) (t j : ℕ) (ht : t < v.length) (hj : j ≠ t) :
    (ponte v u (t + 1))[j]? = (ponte v u t)[j]? := …
```

**theorem** `TGLExt.OContornoEOReferente.do_bloqueio_ao_nome_atravessa_se_o_contorno` (proof elided · prova elidida)

> ★ Do bloqueio ao Nome atravessa-se o contorno, em um posto.

```lean
theorem do_bloqueio_ao_nome_atravessa_se_o_contorno (f : Form) (u v : List Bool)
    (hl : v.length = u.length) (hu : verificaNaFita f u = false)
    (hv : verificaNaFita f v = true) :
    ∃ t, t < u.length ∧ verificaNaFita f (ponte v u t) = false ∧
      verificaNaFita f (ponte v u (t + 1)) = true := …
```

**def** `TGLExt.OContornoEOReferente.poco`

> Fórmula com Nome em que a descida local do referente para.

```lean
def poco : Form :=
  [[(0, true), (2, true)], [(1, true), (2, true)], [(0, false), (2, true)],
   [(0, false), (2, false)], [(0, true), (1, false), (2, true)],
   [(0, false), (1, false), (2, false)]]
```

**def** `TGLExt.OContornoEOReferente.fundo`

> A palavra bloqueada onde a descida para.

```lean
def fundo : List Bool := [true, true, false]
```

**def** `TGLExt.OContornoEOReferente.vira`

> Virar a letra do posto `i`.

```lean
def vira (i : ℕ) (u : List Bool) : List Bool := u.set i (!(u.getD i false))
```

**theorem** `TGLExt.OContornoEOReferente.o_poco_tem_nome` (proof elided · prova elidida)

```lean
theorem o_poco_tem_nome : satisfazivel poco := …
```

**theorem** `TGLExt.OContornoEOReferente.o_fundo_esta_bloqueado` (proof elided · prova elidida)

```lean
theorem o_fundo_esta_bloqueado : verificaNaFita poco fundo = false := …
```

**theorem** `TGLExt.OContornoEOReferente.no_fundo_toda_virada_sobe` (proof elided · prova elidida)

```lean
theorem no_fundo_toda_virada_sobe :
    ∀ i, i < fundo.length → referente fundo poco < referente (vira i fundo) poco := …
```

**theorem** `TGLExt.OContornoEOReferente.a_descida_local_do_referente_para_sem_nome` (proof elided · prova elidida)

> ★ A parede: a descida local do referente para em palavra bloqueada, havendo Nome.

```lean
theorem a_descida_local_do_referente_para_sem_nome :
    ∃ (f : Form) (u : List Bool), satisfazivel f ∧ verificaNaFita f u = false ∧
      ∀ i, i < u.length → referente u f < referente (vira i u) f := …
```

### `TGLExt.OCorteDaIgualdadeNaFita` · v418 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCorteDaIgualdadeNaFita.lean)

> # O corte da fórmula da igualdade é o vetor do traço
>
> Instância de `OPostoDoCorte` na fórmula `equalCNF n` de `CorrelacoesDistintas` (2n cláusulas de
> dois literais, «a palavra da direita coincide com a da esquerda»).
>
> * `o_resto_e_a_igualdade`: o resto `residual u v` da fórmula é `u = v`.
> * `a_matriz_do_corte_da_formula`: a matriz do corte da fórmula é a identidade.
> * `★ o_posto_do_corte_da_formula`: o posto é `2^n`.
> * `o_leitor_de_ordem_fixa_paga_o_posto`: todo leitor de ordem fixa tem pelo menos `2^n`
>   estados. É `fixed_order_width`, agora como consequência do posto.
> * `★ o_vetor_do_corte_da_formula_e_ciclico_e_separante`: como vetor sobre o qual as matrizes
>   agem pela esquerda, o corte da fórmula é cíclico e separante.
>
> O que NÃO está aqui: custo de máquina, relógio polinomial, `AFronteira` (segue `[OPEN]`). A
> ordem intercalada da mesma fórmula, com 4 estados, é `interleaved_reader`, já tipado. Sem
> sorry, sem axiom.

**theorem** `TGLExt.OCorteDaIgualdadeNaFita.o_resto_e_a_igualdade` (proof elided · prova elidida)

> O resto da fórmula da igualdade é a igualdade das duas palavras.

```lean
theorem o_resto_e_a_igualdade {n : ℕ} (u v : Fin n → Bool) :
    residual u v = decide (u = v) := …
```

**theorem** `TGLExt.OCorteDaIgualdadeNaFita.a_matriz_do_corte_da_formula` (proof elided · prova elidida)

> A matriz do corte da fórmula da igualdade é a identidade.

```lean
theorem a_matriz_do_corte_da_formula (n : ℕ) :
    matrizDoCorte (residual (n := n)) = 1 := …
```

**theorem** `TGLExt.OCorteDaIgualdadeNaFita.o_posto_do_corte_da_formula` (proof elided · prova elidida)

> ★ O posto do corte da fórmula da igualdade é `2^n`.

```lean
theorem o_posto_do_corte_da_formula (n : ℕ) :
    (matrizDoCorte (residual (n := n))).rank = 2 ^ n := …
```

**theorem** `TGLExt.OCorteDaIgualdadeNaFita.o_leitor_de_ordem_fixa_paga_o_posto` (proof elided · prova elidida)

> Todo leitor de ordem fixa da fórmula tem pelo menos `2^n` estados: o posto.

```lean
theorem o_leitor_de_ordem_fixa_paga_o_posto {n : ℕ} {S : Type} [Fintype S] [DecidableEq S]
    (afterLeft : (Fin n → Bool) → S) (finish : S → (Fin n → Bool) → Bool)
    (correct : ∀ u v, finish (afterLeft u) v = residual u v) :
    2 ^ n ≤ Fintype.card S := …
```

**theorem** `TGLExt.OCorteDaIgualdadeNaFita.o_vetor_do_corte_da_formula_e_ciclico_e_separante` (proof elided · prova elidida)

> ★ O vetor do corte da fórmula é cíclico e separante para as matrizes agindo pela esquerda.

```lean
theorem o_vetor_do_corte_da_formula_e_ciclico_e_separante (n : ℕ) :
    (∀ x : Matrix (Fin n → Bool) (Fin n → Bool) ℂ,
        x * matrizDoCorte (residual (n := n)) = 0 → x = 0) ∧
      (∀ y : Matrix (Fin n → Bool) (Fin n → Bool) ℂ,
        ∃ x : Matrix (Fin n → Bool) (Fin n → Bool) ℂ,
          x * matrizDoCorte (residual (n := n)) = y) := …
```

