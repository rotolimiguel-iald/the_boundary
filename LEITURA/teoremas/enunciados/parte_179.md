<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 179 of 179 · parte 179 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_178.md · next · seguinte: — · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Vao418.Adaptive` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/Adaptive.lean)

**structure** `Gap418.Watch`

> A local obligation on the reachable configurations, including the actual
>     input encoding. The stride is allowed to depend on the configuration.
>     Neither a clock nor a time-to-halt function is provided to observe.

```lean
structure Watch (g : Solver) (f : Formula) (b : ℝ) (bits q : ℕ)
    (observe : g.tm.Cfg → ℝ) : Prop where
  stride : 0 < q
  head : observe (start g f) ≤ (2:ℝ)^bits
  localStep : ∀ i, let x := path g f i
    passoDaFita g.tm x ≠ x → 1 ≤ observe x ∧
    ∃ r : ℕ, 0 < r ∧ r ≤ q ∧
      observe ((passoDaFita g.tm)^[r] x) ≤ (1-b) * observe x
```

**theorem** `Gap418.moving` (proof elided · prova elidida)

```lean
theorem moving (g : Solver) (f : Formula) (i : ℕ) :
    passoDaFita g.tm (path g f i) ≠ path g f i ↔ i < ticks g f := …
```

**theorem** `Gap418.adaptive_bound` (proof elided · prova elidida)

```lean
theorem adaptive_bound (g : Solver) (f : Formula) {b : ℝ} {bits q m : ℕ}
    {observe : g.tm.Cfg → ℝ} (hb : 0 < 1-b) (hm : (1-b)^m ≤ 1/2)
    (w : Watch g f b bits q observe) : ticks g f ≤ (bits+1)*m*q := …
```

**theorem** `Gap418.bounded_machine` (proof elided · prova elidida)

```lean
theorem bounded_machine (g : Solver) (b : ℝ) (m : ℕ) (hb : 0 < 1-b)
    (hm : (1-b)^m ≤ 1/2) (p q : Polynomial ℕ) (observe : Formula → g.tm.Cfg → ℝ)
    (h : ∀ f, Watch g f b (p.eval (lengthIn f)) (q.eval (lengthIn f)) (observe f)) :
    ∃ a : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT,
      a.toTM2ComputableAux = g.toTM2ComputableAux ∧
      a.time = (p+1)*Polynomial.C m*q := …
```

**theorem** `Gap418.conditional_frontier` (proof elided · prova elidida)

```lean
theorem conditional_frontier (g : Solver) (c : TGLCoupling)
    (p q : Polynomial ℕ) (observe : Formula → g.tm.Cfg → ℝ)
    (h : ∀ f, Watch g f c.beta (p.eval (lengthIn f)) (q.eval (lengthIn f)) (observe f)) :
    AFronteira := …
```

### `TGLExt.Vao418.Digital` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/Digital.lean)

**theorem** `Gap418.power_lip` (proof elided · prova elidida)

```lean
theorem power_lip {a b : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2)
    (hb : 0 ≤ b) (hb2 : b ≤ 1/2) (k : ℕ) : |a^k-b^k| ≤ |a-b| := …
```

**theorem** `Gap418.sample_lip` (proof elided · prova elidida)

```lean
theorem sample_lip (φ : CNF n) {a b : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2)
    (hb : 0 ≤ b) (hb2 : b ≤ 1/2) (k : ℕ) :
    |sampleAt φ a k - sampleAt φ b k| ≤ (2:ℝ)^n * |a-b| := …
```

**theorem** `Gap418.finite_calibration` (proof elided · prova elidida)

```lean
theorem finite_calibration (φ : CNF n) {a b : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2)
    (hb : 0 ≤ b) (hb2 : b ≤ 1/2) (close : |a-b| ≤ 1/(2:ℝ)^(n+7))
    (d : ℕ) (budget : n+3 ≤ tri d) (f : ℕ → ℝ)
    (err : ∀ i, i ≤ d → |f i - sampleAt φ a i| ≤ 1/128) :
    ⌊sieve b f d 0 + 1/2⌋₊ = models φ := …
```

**def** `Gap418.denom`

> Integer triangle with one common denominator per row.

```lean
def denom (B p : ℤ) : ℕ → ℤ
  | 0 => 128
  | j+1 => denom B p j * (B^(j+1)-p^(j+1))
```

**def** `Gap418.top`

```lean
def top (B p : ℤ) (v : ℕ → ℤ) : ℕ → ℕ → ℤ
  | 0, i => v i
  | j+1, i => B^(j+1)*top B p v j (i+1) - p^(j+1)*top B p v j i
```

**theorem** `Gap418.quotient_row` (proof elided · prova elidida)

```lean
theorem quotient_row (B p : ℤ) (hB : 0 < B) (v : ℕ → ℤ) (d i : ℕ) :
    sieve ((p:ℝ)/B) (fun k => (v k:ℝ)/128) d i =
    (top B p v d i:ℝ)/(denom B p d:ℝ) := …
```

**theorem** `Gap418.integer_count` (proof elided · prova elidida)

```lean
theorem integer_count (φ : CNF n) {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2)
    (B p : ℤ) (hB : 0 < B) (hb : 0 ≤ (p:ℝ)/B) (hb2 : (p:ℝ)/B ≤ 1/2)
    (close : |a-(p:ℝ)/B| ≤ 1/(2:ℝ)^(n+7))
    (d : ℕ) (budget : n+3 ≤ tri d) (v : ℕ → ℤ)
    (err : ∀ i, i ≤ d → |(v i:ℝ)/128 - sampleAt φ a i| ≤ 1/128) :
    ⌊(top B p v d 0:ℝ)/(denom B p d:ℝ) + 1/2⌋₊ = models φ := …
```

### `TGLExt.Vao418.Gain` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/Gain.lean)

**def** `Gap418.amplified`

```lean
def amplified (b : ℝ) (m : ℕ) := 1 - (1-b)^m
```

**theorem** `Gap418.gain_identity` (proof elided · prova elidida)

```lean
theorem gain_identity (b : ℝ) (m : ℕ) :
    amplified b m = b * ∑ j ∈ Finset.range m, (1-b)^j := …
```

**theorem** `Gap418.half_block` (proof elided · prova elidida)

```lean
theorem half_block (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m:ℝ)) : (1-c.beta)^m < 1/2 := …
```

**theorem** `Gap418.exact_fifth` (proof elided · prova elidida)

```lean
theorem exact_fifth (b : ℝ) (m : ℕ) :
    (2/5:ℝ)*amplified b m = 1/5 ↔ (1-b)^m = 1/2 := …
```

**theorem** `Gap418.integer_margin` (proof elided · prova elidida)

```lean
theorem integer_margin (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m:ℝ)) :
    1/5 < (2/5:ℝ)*amplified c.beta m := …
```

**theorem** `Gap418.geometric_clock` (proof elided · prova elidida)

```lean
theorem geometric_clock (b : ℝ) (m n : ℕ) (hp : 0 < 1-b)
    (hm : (1-b)^m ≤ 1/2) :
    (2:ℝ)^n * (1-b)^(clock m n) ≤ ((1-b)^m)^2 := …
```

### `TGLExt.Vao418.Jumps` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/Jumps.lean)

**def** `Gap418.start`

```lean
def start (g : Solver) (f : Formula) : g.tm.Cfg :=
  Turing.initList g.tm ((codificaSoFormula f).map g.inputAlphabet.invFun)
```

**def** `Gap418.path`

```lean
def path (g : Solver) (f : Formula) (k : ℕ) : g.tm.Cfg :=
  (passoDaFita g.tm)^[k] (start g f)
```

**theorem** `Gap418.path_add` (proof elided · prova elidida)

```lean
theorem path_add (g : Solver) (f : Formula) (i j : ℕ) :
    path g f (i+j) = (passoDaFita g.tm)^[j] (path g f i) := …
```

**theorem** `Gap418.path_trace` (proof elided · prova elidida)

```lean
theorem path_trace (g : Solver) (f : Formula) (i : ℕ) (hi : i ≤ ticks g f) :
    Basin418.trace g f i = some (path g f i) := …
```

**theorem** `Gap418.halted` (proof elided · prova elidida)

```lean
theorem halted (g : Solver) (f : Formula) (i : ℕ) (hi : ticks g f ≤ i) :
    path g f i = path g f (ticks g f) := …
```

**theorem** `Gap418.first_repeat` (proof elided · prova elidida)

> A repeated configuration on the stopped orbit pins down the real halt.
>     Termination is required only for the designated input.

```lean
theorem first_repeat (g : Solver) (f : Formula) (i j : ℕ) (lt : i < j) :
    path g f i = path g f j ↔ ticks g f ≤ i := …
```

**theorem** `Gap418.simulation_time` (proof elided · prova elidida)

> One source step can have variable, positive tape cost. Only the image
>     of the source orbit through its first certified fixed point is used.

```lean
theorem simulation_time (g : Solver) (f : Formula) (M : Maquina) (x : M.X)
    (Y : M.X → g.tm.Cfg) (q : ℕ) (init : Y x = start g f)
    (jump : ∀ i, i ≤ M.T x → ∃ r : ℕ, 0 < r ∧ r ≤ q ∧
      Y (M.p (M.p^[i] x)) = (passoDaFita g.tm)^[r] (Y (M.p^[i] x))) :
    ticks g f ≤ M.T x * q := …
```

### `TGLExt.Vao418.ReadBeta` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/ReadBeta.lean)

**def** `Gap418.reading`

> Two evaluations of one trace. m sets the preparation slope, r the delay.

```lean
def reading (φ : CNF n) (b : ℝ) (m r : ℕ) :=
  mass φ ((1-b)^(clock m n+r)) / mass φ ((1-b)^clock m n)
```

**theorem** `Gap418.factor_delay` (proof elided · prova elidida)

```lean
theorem factor_delay (φ : CNF n) (b : ℝ) (m r : ℕ) :
    reading φ b m r = retention φ ((1-b)^clock m n) ((1-b)^r) := …
```

**theorem** `Gap418.sensitivity` (proof elided · prova elidida)

```lean
theorem sensitivity (φ : CNF n) (c : TGLCoupling) (m r : ℕ)
    (hm : (1-c.beta)^m ≤ 1/2) (hr : 0 < r) :
    (SAT φ → (1-reading φ c.beta m r)/amplified c.beta r < 1/5) ∧
    (¬SAT φ → 1 ≤ (1-reading φ c.beta m r)/amplified c.beta r) := …
```

**theorem** `Gap418.first_difference` (proof elided · prova elidida)

```lean
theorem first_difference (φ : CNF n) (c : TGLCoupling) (m : ℕ)
    (hm : (1-c.beta)^m ≤ 1/2) :
    (SAT φ → 1-reading φ c.beta m 1 < c.beta/5) ∧
    (¬SAT φ → c.beta ≤ 1-reading φ c.beta m 1) := …
```

**theorem** `Gap418.block_readout` (proof elided · prova elidida)

```lean
theorem block_readout (φ : CNF n) (b : ℝ) (m : ℕ) (hb : 0 < 1-b)
    (hm : (1-b)^m ≤ 1/2) (z : ℝ) (err : |z-reading φ b m m| ≤ 1/5) :
    SAT φ ↔ 7/10 < z := …
```

**theorem** `Gap418.variable_cut` (proof elided · prova elidida)

```lean
theorem variable_cut (φ : CNF n) (c : TGLCoupling) (m r : ℕ)
    (hm : (1-c.beta)^m ≤ 1/2) (hr : 0 < r) (z : ℝ)
    (err : |z-reading φ c.beta m r| ≤ (2/5)*amplified c.beta r) :
    SAT φ ↔ 1-(3/5)*amplified c.beta r < z := …
```

**theorem** `Gap418.tape_block` (proof elided · prova elidida)

```lean
theorem tape_block (f : Formula) (b : ℝ) (m : ℕ) (hb : 0 < 1-b)
    (hm : (1-b)^m ≤ 1/2) (z : ℝ)
    (err : |z-reading (typed f) b m m| ≤ 1/5) :
    decideSAT f = true ↔ 7/10 < z := …
```

**theorem** `Gap418.one_block_for_every_input` (proof elided · prova elidida)

```lean
theorem one_block_for_every_input (c : TGLCoupling) :
    ∃ m : ℕ, ∀ f : Formula, ∀ z : ℝ,
      |z-reading (typed f) c.beta m m| ≤ 1/5 → (decideSAT f = true ↔ 7/10 < z) := …
```

### `TGLExt.Vao418.Response` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/Response.lean)

**def** `Gap418.mass`

```lean
def mass (φ : CNF n) (t : ℝ) := ∑ x : Fin n → Bool, t^custoCNF φ x
```

**def** `Gap418.retention`

```lean
def retention (φ : CNF n) (t a : ℝ) := mass φ (t*a) / mass φ t
```

**theorem** `Gap418.mass_pos` (proof elided · prova elidida)

```lean
theorem mass_pos (φ : CNF n) {t : ℝ} (ht : 0 < t) : 0 < mass φ t := …
```

**theorem** `Gap418.no_survivor` (proof elided · prova elidida)

```lean
theorem no_survivor (φ : CNF n) {t a : ℝ} (ht : 0 < t) (ha : 0 ≤ a)
    (ha1 : a < 1) (h : ¬SAT φ) : retention φ t a ≤ a := …
```

**theorem** `Gap418.one_cost` (proof elided · prova elidida)

```lean
theorem one_cost {t a u : ℝ} (ht : 0 < t) (ht1 : t ≤ 1/4)
    (ha : 0 ≤ a) (ha1 : a < 1) (hu : 0 ≤ u) (hu1 : u ≤ 1/4) (c : ℕ) :
    (1+a*u)*t^c - (1+u)*(t*a)^c ≤ (1-a)*t := …
```

**theorem** `Gap418.survives` (proof elided · prova elidida)

```lean
theorem survives (φ : CNF n) {t a u : ℝ} (ht : 0 < t) (ha : 0 ≤ a)
    (ha1 : a < 1) (hu1 : u ≤ 1/4) (size : (2:ℝ)^n*t ≤ u) (hs : SAT φ) :
    (1+a*u)/(1+u) < retention φ t a := …
```

**theorem** `Gap418.normalized` (proof elided · prova elidida)

```lean
theorem normalized (φ : CNF n) {t a : ℝ} (ht : 0 < t) (ha : 0 ≤ a)
    (ha1 : a < 1) (size : (2:ℝ)^n*t ≤ 1/4) :
    (SAT φ → (1-retention φ t a)/(1-a) < 1/5) ∧
    (¬SAT φ → 1 ≤ (1-retention φ t a)/(1-a)) := …
```

**theorem** `Gap418.fixed_cut` (proof elided · prova elidida)

```lean
theorem fixed_cut (φ : CNF n) {t a : ℝ} (ht : 0 < t) (ha : 0 ≤ a)
    (ha1 : a ≤ 1/2) (size : (2:ℝ)^n*t ≤ a^2) (z : ℝ)
    (err : |z-retention φ t a| ≤ 1/5) : SAT φ ↔ 7/10 < z := …
```

### `TGLExt.Vao418.SharpPR` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/SharpPR.lean)

**theorem** `Gap418.same_beam` (proof elided · prova elidida)

```lean
theorem same_beam (φ : CNF n) (r : ℝ) (k : ℕ) :
    feixe φ r k = mass φ (r^k) := …
```

**theorem** `Gap418.same_ratio` (proof elided · prova elidida)

```lean
theorem same_ratio (φ : CNF n) (r : ℝ) (k : ℕ) :
    razao φ r k = retention φ (r^k) r := …
```

**theorem** `Gap418.same_samples` (proof elided · prova elidida)

```lean
theorem same_samples (φ : CNF n) (r : ℝ) (m i : ℕ) :
    feixe φ r (m*i) = mass φ ((r^m)^i) := …
```

**theorem** `Gap418.finite_floor` (proof elided · prova elidida)

```lean
theorem finite_floor (φ : CNF n) {t a u : ℝ} (ht : 0 < t) (ha : 0 ≤ a)
    (ha1 : a < 1) (hu1 : u ≤ 1/4) (ht1 : t ≤ 1/4) (size : ((2:ℝ)^n-1)*t ≤ u) (hs : SAT φ) :
    (1+a*u)/(1+u) ≤ retention φ t a := …
```

**theorem** `Gap418.pr_gain` (proof elided · prova elidida)

```lean
theorem pr_gain (φ : CNF n) (b : ℝ) (hb : 0 < b) (h1 : b < 1) (k : ℕ)
    (tail : (2:ℝ)^n * (1-b)^k ≤ 1/4) (z : ℝ)
    (err : |z-razao φ (1-b) k| ≤ 2*b/5) :
    SAT φ ↔ 1-3*b/5 < z := …
```

**theorem** `Gap418.pr_finite` (proof elided · prova elidida)

```lean
theorem pr_finite (φ : CNF n) (b : ℝ) (hb : 0 < b) (h1 : b < 1) (k : ℕ)
    (tail : (2:ℝ)^n * (1-b)^k ≤ 1/4) (hs : SAT φ) :
    1-b + b/(1+((2:ℝ)^n-1)*(1-b)^k) ≤ razao φ (1-b) k := …
```

**theorem** `Gap418.pr_midpoint_impossible` (proof elided · prova elidida)

```lean
theorem pr_midpoint_impossible (n k : ℕ) (b : ℝ) (hb : 0 < b) (h1 : b < 1) :
    ¬ ∃ readBit : ℝ → Prop, ∀ φ : CNF n, ∀ z : ℝ,
      |z-razao φ (1-b) k| ≤ b/2 → (SAT φ ↔ readBit z) := …
```

**theorem** `Gap418.pr_integer_count` (proof elided · prova elidida)

> The integer reconstruction directly consumes the beam from the PR.
>     Its hypothesis is the remaining acquisition problem.

```lean
theorem pr_integer_count (φ : CNF n) (b : ℝ) (m : ℕ)
    (hp : 0 < 1-b) (half : (1-b)^m ≤ 1/2)
    (B p : ℤ) (hB : 0 < B) (hb : 0 ≤ (p:ℝ)/B) (hb2 : (p:ℝ)/B ≤ 1/2)
    (close : |(1-b)^m-(p:ℝ)/B| ≤ 1/(2:ℝ)^(n+7))
    (d : ℕ) (budget : n+3 ≤ tri d) (v : ℕ → ℤ)
    (err : ∀ i, i ≤ d → |(v i:ℝ)/128 - feixe φ (1-b) (m*i)| ≤ 1/128) :
    ⌊(top B p v d 0:ℝ)/(denom B p d:ℝ) + 1/2⌋₊ = models φ := …
```

### `TGLExt.Vao418.Sieve` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/Sieve.lean)

**def** `Gap418.tri`

```lean
def tri : ℕ → ℕ
  | 0 => 0
  | d+1 => tri d + d
```

**theorem** `Gap418.tri_formula` (proof elided · prova elidida)

```lean
theorem tri_formula (d : ℕ) : 2*tri d + d = d*d := …
```

**def** `Gap418.kernel`

```lean
def kernel (a : ℝ) (c : ℕ) : ℕ → ℝ
  | 0 => 1
  | d+1 => (a^c-a^(d+1))/(1-a^(d+1)) * kernel a c d
```

**def** `Gap418.sieve`

```lean
def sieve (a : ℝ) (f : ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0, i => f i
  | d+1, i => (sieve a f d (i+1) - a^(d+1)*sieve a f d i)/(1-a^(d+1))
```

**def** `Gap418.sampleAt`

```lean
def sampleAt (φ : CNF n) (a : ℝ) (i : ℕ) := mass φ (a^i)
```

**def** `Gap418.count`

```lean
def count (φ : CNF n) : ℝ :=
  ∑ x : Fin n → Bool, if custoCNF φ x = 0 then (1:ℝ) else 0
```

**theorem** `Gap418.diagonal` (proof elided · prova elidida)

```lean
theorem diagonal (φ : CNF n) (a : ℝ) (d i : ℕ) :
    sieve a (sampleAt φ a) d i =
    ∑ x : Fin n → Bool, kernel a (custoCNF φ x) d * (a^i)^custoCNF φ x := …
```

**theorem** `Gap418.upper_power` (proof elided · prova elidida)

```lean
theorem upper_power {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2) (d : ℕ) :
    a^(d+1) ≤ 1/2 := …
```

**theorem** `Gap418.keep_zero` (proof elided · prova elidida)

```lean
theorem keep_zero {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2) (d : ℕ) :
    kernel a 0 d = 1 := …
```

**theorem** `Gap418.discard` (proof elided · prova elidida)

```lean
theorem discard (a : ℝ) (c d : ℕ) (hc : 0 < c) (hd : c ≤ d) :
    kernel a c d = 0 := …
```

**theorem** `Gap418.factor_bound` (proof elided · prova elidida)

```lean
theorem factor_bound {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2) (d c : ℕ)
    (h : d+1 ≤ c) :
    (2:ℝ)^d * |(a^c-a^(d+1))/(1-a^(d+1))| ≤ 1 := …
```

**theorem** `Gap418.residual` (proof elided · prova elidida)

```lean
theorem residual {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2) (d c : ℕ) (hc : 0 < c) :
    (2:ℝ)^tri d * |kernel a c d| ≤ 1 := …
```

**theorem** `Gap418.count_error` (proof elided · prova elidida)

```lean
theorem count_error (φ : CNF n) {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2) (d : ℕ)
    (budget : n+3 ≤ tri d) :
    |sieve a (sampleAt φ a) d 0 - count φ| ≤ 1/8 := …
```

### `TGLExt.Vao418.Stable` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Vao418/Stable.lean)

**theorem** `Gap418.envelope` (proof elided · prova elidida)

```lean
theorem envelope (x y : ℝ) (_hx : 0 ≤ x) (hx1 : x ≤ 1/2)
    (_hy : 0 ≤ y) (hy1 : y ≤ x/2) :
    (1-x)^2*(1+y) ≤ (1-y)^3 := …
```

**def** `Gap418.cap`

```lean
def cap (a : ℝ) : ℕ → ℝ
  | 0 => 1
  | d+1 => 12*(1-a^(d+1))^2
```

**theorem** `Gap418.cap_step` (proof elided · prova elidida)

```lean
theorem cap_step {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2) (d : ℕ) :
    cap a d * (1+a^(d+1)) ≤ cap a (d+1) * (1-a^(d+1)) := …
```

**theorem** `Gap418.stable` (proof elided · prova elidida)

```lean
theorem stable {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2) (f g : ℕ → ℝ)
    (d i : ℕ) (err : ∀ k, i ≤ k → k ≤ i+d → |f k - g k| ≤ 1/64) :
    |sieve a f d i - sieve a g d i| ≤ cap a d / 64 := …
```

**theorem** `Gap418.count_from_samples` (proof elided · prova elidida)

```lean
theorem count_from_samples (φ : CNF n) {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2)
    (d : ℕ) (budget : n+3 ≤ tri d) (f : ℕ → ℝ)
    (err : ∀ i, i ≤ d → |f i - sampleAt φ a i| ≤ 1/64) :
    |sieve a f d 0 - count φ| ≤ 5/16 := …
```

**def** `Gap418.models`

```lean
def models (φ : CNF n) := (Finset.univ.filter (fun x : Fin n → Bool =>
    custoCNF φ x = 0)).card
```

**theorem** `Gap418.real_models` (proof elided · prova elidida)

```lean
theorem real_models (φ : CNF n) : count φ = (models φ : ℝ) := …
```

**theorem** `Gap418.recover` (proof elided · prova elidida)

```lean
theorem recover (φ : CNF n) {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2)
    (d : ℕ) (budget : n+3 ≤ tri d) (f : ℕ → ℝ)
    (err : ∀ i, i ≤ d → |f i - sampleAt φ a i| ≤ 1/64) :
    ⌊sieve a f d 0 + 1/2⌋₊ = models φ := …
```

**theorem** `Gap418.decide_on_tape` (proof elided · prova elidida)

```lean
theorem decide_on_tape (u : Formula) {a : ℝ} (ha : 0 ≤ a) (ha2 : a ≤ 1/2)
    (d : ℕ) (budget : lengthIn u + 3 ≤ tri d) (f : ℕ → ℝ)
    (err : ∀ i, i ≤ d → |f i - sampleAt (typed u) a i| ≤ 1/64) :
    decideSAT u = true ↔ 1/2 < sieve a f d 0 := …
```

### `TGLExt.Verbo418.BinaryCost` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/BinaryCost.lean)

**def** `Verbo418.numerator`

```lean
def numerator (φ : CNF n) (k : ℕ) : ℕ :=
  ∑ x : Fin n → Bool, 2^(k*(φ.length - custoCNF φ x))
```

**theorem** `Verbo418.cost_le` (proof elided · prova elidida)

```lean
theorem cost_le (φ : CNF n) (x : Fin n → Bool) : custoCNF φ x ≤ φ.length := …
```

**theorem** `Verbo418.int_bound` (proof elided · prova elidida)

```lean
theorem int_bound (φ : CNF n) (k : ℕ) :
    numerator φ k ≤ 2^(n+k*φ.length) := …
```

**theorem** `Verbo418.clear_denominator` (proof elided · prova elidida)

```lean
theorem clear_denominator (φ : CNF n) (k : ℕ) :
    (numerator φ k : ℝ) = (2:ℝ)^(k*φ.length) * beam φ k := …
```

**theorem** `Verbo418.int_decision` (proof elided · prova elidida)

```lean
theorem int_decision (φ : CNF n) :
    SAT φ ↔ 7*2^φ.length*numerator φ (n+2) < 10*numerator φ (n+2+1) := …
```

### `TGLExt.Verbo418.Grid` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/Grid.lean)

**structure** `Verbo418.GridRun`

> Exact sampling on one fixed grid per input. No nonzero threshold is
>     imposed on future readings. Only the initial sample has to be positive.

```lean
structure GridRun (d : ℕ → ℕ) (T b q : ℕ) : Prop where
  pos : 0 < q
  seed : 0 < d 0
  range : d 0 ≤ 2^b
  law : ∀ k, k+q ≤ T → 2*d (k+q) = d k
```

**theorem** `Verbo418.exact_count` (proof elided · prova elidida)

```lean
theorem exact_count {d : ℕ → ℕ} {T b q : ℕ} (h : GridRun d T b q)
    (j : ℕ) (hj : j*q ≤ T) : 2^j * d (j*q) = d 0 := …
```

**theorem** `Verbo418.paid_bits` (proof elided · prova elidida)

```lean
theorem paid_bits {d : ℕ → ℕ} {T b q : ℕ} (h : GridRun d T b q) :
    T < (b+1)*q := …
```

**def** `Verbo418.digitTrace`

```lean
def digitTrace (g : Solver) (f : Formula) (digit : g.tm.Cfg → ℕ) (k : ℕ) : ℕ :=
  ((Basin418.trace g f k).map digit).getD 0
```

**def** `Verbo418.GridTracks`

```lean
def GridTracks (g : Solver) (p q : Polynomial ℕ) (digit : Formula → g.tm.Cfg → ℕ) : Prop :=
  ∀ f, GridRun (digitTrace g f (digit f)) (ticks g f)
    (p.eval (lengthIn f)) (q.eval (lengthIn f))
```

**theorem** `Verbo418.grid_machine` (proof elided · prova elidida)

```lean
theorem grid_machine (g : Solver) (p q : Polynomial ℕ) (digit : Formula → g.tm.Cfg → ℕ)
    (h : GridTracks g p q digit) :
    ∃ a : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT,
      a.toTM2ComputableAux = g.toTM2ComputableAux ∧ a.time = (p+1)*q := …
```

**theorem** `Verbo418.grid_exhaustive_obstruction` (proof elided · prova elidida)

```lean
theorem grid_exhaustive_obstruction (p q : Polynomial ℕ)
    (digit : Formula → oDecisorExaustivo.tm.Cfg → ℕ) :
    ¬ GridTracks oDecisorExaustivo p q digit := …
```

**theorem** `Verbo418.odd_stop` (proof elided · prova elidida)

> The odd part of a nonzero grid reading cannot pay for any further halving.

```lean
theorem odd_stop {d : ℕ → ℕ} {T b q : ℕ} (h : GridRun d T b q)
    (k : ℕ) (odd : d k % 2 = 1) : T < k+q := …
```

### `TGLExt.Verbo418.Margin` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/Margin.lean)

**theorem** `Verbo418.one_word` (proof elided · prova elidida)

```lean
theorem one_word (n c : ℕ) :
    9*(1/2:ℝ)^((n+2)*c) - 10*(1/2:ℝ)^((n+2+1)*c) ≤ 4*(1/2:ℝ)^(n+2) := …
```

**theorem** `Verbo418.survives_strong` (proof elided · prova elidida)

```lean
theorem survives_strong (φ : CNF n) (hs : SAT φ) : 9/10 < ratio φ := …
```

**theorem** `Verbo418.constant_margin` (proof elided · prova elidida)

```lean
theorem constant_margin (φ : CNF n) (z : ℝ) (h : |z-ratio φ| ≤ 1/5) :
    SAT φ ↔ 7/10 < z := …
```

**theorem** `Verbo418.open_discriminant` (proof elided · prova elidida)

```lean
theorem open_discriminant {ι : Type} [Fintype ι] [DecidableEq ι] (φ : CNF n)
    (P : Matrix ι ι ℂ) (h : P * P = P) (i j : ι)
    (a b τ : ℝ) (cal : τ*((a-b)^2/2) = Real.log 2)
    (state : ℕ → Matrix ι ι ℂ) (motion : ∀ k, state (k+1) = fluxoDe P a b τ (state k))
    (seed : gap P (state 0) i j ≠ 0) (z : ℝ)
    (precision : |z - response φ (fun k => gap P (state k) i j) (n+2+1) /
      response φ (fun k => gap P (state k) i j) (n+2)| ≤ 1/5) :
    SAT φ ↔ 7/10 < z := …
```

### `TGLExt.Verbo418.Meter` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/Meter.lean)

**structure** `Verbo418.Meter`

> A finite dynamic range, with at least one unit left before every live
>     transition. The inequality only compares configurations q steps apart.

```lean
structure Meter (d : ℕ → ℝ) (T b q : ℕ) : Prop where
  pos : 0 < q
  head : d 0 ≤ (2:ℝ)^b
  live : ∀ k, k < T → 1 ≤ d k
  drop : ∀ k, k+q < T → 2 * d (k+q) ≤ d k
```

**theorem** `Verbo418.accumulated` (proof elided · prova elidida)

```lean
theorem accumulated {d : ℕ → ℝ} {T b q : ℕ} (h : Meter d T b q)
    (j : ℕ) (hj : j*q < T) : (2:ℝ)^j * d (j*q) ≤ d 0 := …
```

**theorem** `Verbo418.elapsed` (proof elided · prova elidida)

```lean
theorem elapsed {d : ℕ → ℝ} {T b q : ℕ} (h : Meter d T b q) :
    T ≤ (b+1)*q := …
```

**def** `Verbo418.series`

> Cost of a monitor on actual machine configurations. No access to future
>     configurations is supplied to observe.

```lean
def series (g : Solver) (f : Formula) (observe : g.tm.Cfg → ℝ) (i : ℕ) : ℝ :=
  ((Basin418.trace g f i).map observe).getD 0
```

**def** `Verbo418.Tracks`

```lean
def Tracks (g : Solver) (p q : Polynomial ℕ) (observe : Formula → g.tm.Cfg → ℝ) : Prop :=
  ∀ f, Meter (series g f (observe f)) (ticks g f)
    (p.eval (lengthIn f)) (q.eval (lengthIn f))
```

**theorem** `Verbo418.retain_machine` (proof elided · prova elidida)

```lean
theorem retain_machine (g : Solver) (p q : Polynomial ℕ) (observe : Formula → g.tm.Cfg → ℝ)
    (h : Tracks g p q observe) :
    ∃ a : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT,
      a.toTM2ComputableAux = g.toTM2ComputableAux ∧ a.time = (p+1)*q := …
```

**theorem** `Verbo418.frontier_of_meter` (proof elided · prova elidida)

```lean
theorem frontier_of_meter (g : Solver) (p q : Polynomial ℕ) (observe : Formula → g.tm.Cfg → ℝ)
    (h : Tracks g p q observe) : AFronteira := …
```

**theorem** `Verbo418.exhaustive_obstruction` (proof elided · prova elidida)

```lean
theorem exhaustive_obstruction (p q : Polynomial ℕ)
    (observe : Formula → oDecisorExaustivo.tm.Cfg → ℝ) :
    ¬ Tracks oDecisorExaustivo p q observe := …
```

**theorem** `Verbo418.at_halt` (proof elided · prova elidida)

> The halt marker is in the actual next step.

```lean
theorem at_halt (g : Solver) (f : Formula) :
    Basin418.trace g f (ticks g f + 1) = none := …
```

**theorem** `Verbo418.before_halt` (proof elided · prova elidida)

```lean
theorem before_halt (g : Solver) (f : Formula) (i : ℕ) :
    Basin418.trace g f i ≠ none ↔ i ≤ ticks g f := …
```

**theorem** `Verbo418.no_fold` (proof elided · prova elidida)

> A quotient which propagates deterministically and sees termination
>     already separates every pair of times on the terminating path.

```lean
theorem no_fold {Y : Type} (g : Solver) (f : Formula) (readout : ℕ → Y)
    (moves : ∀ i j, readout i = readout j → readout (i+1) = readout (j+1))
    (ends : ∀ i j, readout i = readout j →
      (Basin418.trace g f i ≠ none ↔ Basin418.trace g f j ≠ none))
    (i j : ℕ) (hi : i ≤ ticks g f) (hj : j ≤ ticks g f)
    (he : readout i = readout j) : i = j := …
```

### `TGLExt.Verbo418.OpenFlow` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/OpenFlow.lean)

**theorem** `Verbo418.other_idem` (proof elided · prova elidida)

```lean
theorem other_idem {P : Mat} (h : P * P = P) : (1-P)*(1-P) = 1-P := …
```

**theorem** `Verbo418.trace_corner` (proof elided · prova elidida)

```lean
theorem trace_corner {P : Mat} (h : P * P = P) (x : Mat) :
    (jonesReading P x).trace = (P*x).trace := …
```

**theorem** `Verbo418.pair_trace` (proof elided · prova elidida)

```lean
theorem pair_trace {P : Mat} (h : P * P = P) (x : Mat) :
    (leituraDe P x).trace = x.trace := …
```

**theorem** `Verbo418.flow_trace` (proof elided · prova elidida)

```lean
theorem flow_trace {P : Mat} (h : P * P = P) (x : Mat) (a b t : ℝ) :
    (fluxoDe P a b t x).trace = x.trace := …
```

**theorem** `Verbo418.first_stationary` (proof elided · prova elidida)

```lean
theorem first_stationary {P : Mat} (h : P * P = P) (x : Mat) (a b t : ℝ) :
    jonesReading P (fluxoDe P a b t x) = jonesReading P x := …
```

**theorem** `Verbo418.second_stationary` (proof elided · prova elidida)

```lean
theorem second_stationary {P : Mat} (h : P * P = P) (x : Mat) (a b t : ℝ) :
    jonesReading (1-P) (fluxoDe P a b t x) = jonesReading (1-P) x := …
```

**def** `Verbo418.gap`

```lean
def gap (P x : Mat) (i j : ι) : ℝ := ‖(x - leituraDe P x) i j‖
```

**theorem** `Verbo418.gap_law` (proof elided · prova elidida)

```lean
theorem gap_law {P : Mat} (h : P * P = P) (x : Mat) (a b t : ℝ) (i j : ι) :
    gap P (fluxoDe P a b t x) i j = Real.exp (-(t*((a-b)^2/2))) * gap P x i j := …
```

**theorem** `Verbo418.identifiable` (proof elided · prova elidida)

> One nonzero calibrated cross reading identifies the squared gap
>     within the two-eigenvalue dephasing family, not its sign.

```lean
theorem identifiable {P : Mat} (h : P * P = P) (x : Mat) (a b c d t : ℝ)
    (i j : ι) (seed : gap P x i j ≠ 0) (ht : t ≠ 0) :
    gap P (fluxoDe P a b t x) i j = gap P (fluxoDe P c d t x) i j ↔
      (a-b)^2 = (c-d)^2 := …
```

**theorem** `Verbo418.half_life` (proof elided · prova elidida)

```lean
theorem half_life {P : Mat} (h : P * P = P) (x : Mat) (a b t : ℝ)
    (i j : ι) (ht : t*((a-b)^2/2) = Real.log 2) :
    2 * gap P (fluxoDe P a b t x) i j = gap P x i j := …
```

### `TGLExt.Verbo418.RawClock` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/RawClock.lean)

**def** `Verbo418.leftRegister`

```lean
def leftRegister (f : Formula) : ℕ :=
  7 * 2^(typed f).length * numerator (typed f) (lengthIn f + 2)
```

**def** `Verbo418.rightRegister`

```lean
def rightRegister (f : Formula) : ℕ :=
  10 * numerator (typed f) (lengthIn f + 2 + 1)
```

**def** `Verbo418.compareResponse`

```lean
def compareResponse (f : Formula) : Bool := decide (leftRegister f < rightRegister f)
```

**theorem** `Verbo418.same_output` (proof elided · prova elidida)

```lean
theorem same_output : compareResponse = decideSAT := …
```

**theorem** `Verbo418.count_bound` (proof elided · prova elidida)

```lean
theorem count_bound (f : Formula) : (typed f).length ≤ lengthIn f := …
```

**theorem** `Verbo418.common_budget` (proof elided · prova elidida)

```lean
theorem common_budget (f : Formula) :
    16 * (2:ℕ)^(lengthIn f + (lengthIn f + 2 + 1) * (typed f).length) ≤
      2^((lengthIn f+2)^2) := …
```

**theorem** `Verbo418.register_bits` (proof elided · prova elidida)

```lean
theorem register_bits (f : Formula) :
    leftRegister f < 2^((lengthIn f + 2)^2) ∧
    rightRegister f < 2^((lengthIn f + 2)^2) := …
```

**theorem** `Verbo418.exact_target` (proof elided · prova elidida)

> This equality changes only the specification of the output bit.

```lean
theorem exact_target : AFronteira ↔
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida compareResponse) := …
```

### `TGLExt.Verbo418.TapeResponse` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/TapeResponse.lean)

**theorem** `Verbo418.tape_length` (proof elided · prova elidida)

```lean
theorem tape_length (f : Formula) : lengthIn f = (f.flatMap codificaClausula).length + 2 := …
```

**theorem** `Verbo418.in_bounds` (proof elided · prova elidida)

```lean
theorem in_bounds (f : Formula) : ∀ C ∈ f, ∀ l ∈ C, l.1 < lengthIn f := …
```

**def** `Verbo418.convertLit`

```lean
def convertLit (f : Formula) (p : ℕ × Bool) : Literal (lengthIn f) :=
  ⟨⟨p.1 % lengthIn f, Nat.mod_lt _ (by rw [tape_length]; omega)⟩,p.2⟩
```

**def** `Verbo418.typed`

```lean
def typed (f : Formula) : CNF (lengthIn f) := f.map (List.map (convertLit f))
```

**theorem** `Verbo418.tape_roundtrip` (proof elided · prova elidida)

```lean
theorem tape_roundtrip (f : Formula) : aFormulaNaFita (typed f) = f := …
```

**theorem** `Verbo418.tape_sat` (proof elided · prova elidida)

```lean
theorem tape_sat (f : Formula) : satisfazivel f ↔ SAT (typed f) := …
```

**def** `Verbo418.bitOfEighths`

```lean
def bitOfEighths (d : Formula → ℕ) (f : Formula) := decide (6 ≤ d f)
```

**theorem** `Verbo418.correct_digit` (proof elided · prova elidida)

```lean
theorem correct_digit (f : Formula) (d : Formula → ℕ)
    (precision : |(d f:ℝ)/8 - ratio (typed f)| ≤ 1/5) :
    bitOfEighths d f = decideSAT f := …
```

**theorem** `Verbo418.output_from_response` (proof elided · prova elidida)

```lean
theorem output_from_response (d : Formula → ℕ)
    (precision : ∀ f, |(d f:ℝ)/8 - ratio (typed f)| ≤ 1/5) :
    bitOfEighths d = decideSAT := …
```

### `TGLExt.Verbo418.TwoReadings` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/TwoReadings.lean)

**def** `Verbo418.beam`

> Here k counts calibrated half-lives. The factor 1/2 is not a value for beta.

```lean
def beam (φ : CNF n) (k : ℕ) : ℝ :=
  ∑ x : Fin n → Bool, (1/2:ℝ)^(k*custoCNF φ x)
```

**theorem** `Verbo418.beam_pos` (proof elided · prova elidida)

```lean
theorem beam_pos (φ : CNF n) (k : ℕ) : 0 < beam φ k := …
```

**theorem** `Verbo418.zero_survives` (proof elided · prova elidida)

```lean
theorem zero_survives (φ : CNF n) (k : ℕ) (h : SAT φ) : 1 ≤ beam φ k := …
```

**theorem** `Verbo418.no_name_contracts` (proof elided · prova elidida)

```lean
theorem no_name_contracts (φ : CNF n) (k : ℕ) (h : ¬ SAT φ) :
    beam φ (k+1) ≤ 1/2 * beam φ k := …
```

**theorem** `Verbo418.one_block_change` (proof elided · prova elidida)

```lean
theorem one_block_change (φ : CNF n) :
    beam φ (n+2) - beam φ (n+2+1) ≤ 1/4 := …
```

**def** `Verbo418.ratio`

```lean
def ratio (φ : CNF n) : ℝ := beam φ (n+2+1) / beam φ (n+2)
```

**theorem** `Verbo418.two_readings` (proof elided · prova elidida)

```lean
theorem two_readings (φ : CNF n) :
    (SAT φ → 4/5 ≤ ratio φ) ∧ (¬ SAT φ → ratio φ ≤ 1/2) := …
```

**theorem** `Verbo418.robust_reading` (proof elided · prova elidida)

```lean
theorem robust_reading (φ : CNF n) (z : ℝ) (h : |z-ratio φ| < 3/20) :
    SAT φ ↔ 13/20 < z := …
```

**def** `Verbo418.response`

> A common amplitude cancels. All words still occur in the definition.

```lean
def response (φ : CNF n) (d : ℕ → ℝ) (k : ℕ) : ℝ :=
  ∑ x : Fin n → Bool, d (k*custoCNF φ x)
```

**theorem** `Verbo418.response_law` (proof elided · prova elidida)

```lean
theorem response_law (φ : CNF n) (d : ℕ → ℝ) (fold : ∀ k, 2*d (k+1) = d k) (k : ℕ) :
    response φ d k = d 0 * beam φ k := …
```

**theorem** `Verbo418.relative_reading` (proof elided · prova elidida)

```lean
theorem relative_reading (φ : CNF n) (d : ℕ → ℝ) (seed : d 0 ≠ 0)
    (fold : ∀ k, 2*d (k+1) = d k) :
    response φ d (n+2+1) / response φ d (n+2) = ratio φ := …
```

**theorem** `Verbo418.dynamic_decision` (proof elided · prova elidida)

```lean
theorem dynamic_decision (φ : CNF n) (P : Mat) (h : P * P = P) (i j : ι)
    (a b τ : ℝ) (cal : τ*((a-b)^2/2) = Real.log 2)
    (state : ℕ → Mat) (motion : ∀ k, state (k+1) = fluxoDe P a b τ (state k))
    (seed : gap P (state 0) i j ≠ 0) (z : ℝ)
    (precision : |z - response φ (fun k => gap P (state k) i j) (n+2+1) /
      response φ (fun k => gap P (state k) i j) (n+2)| < 3/20) :
    SAT φ ↔ 13/20 < z := …
```

### `TGLExt.Verbo418.VerboClock` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Verbo418/VerboClock.lean)

**def** `Verbo418.pairProbe`

> The actual two components of the PR, followed by forgetting the fixed-point proofs.

```lean
def pairProbe (P : Mat) (h : P * P = P) (x : Mat) : Mat :=
  (show Mat from ((aTorreSendoLida P h).f x).1) +
  (show Mat from ((aTorreSendoLida (1-P) (other_idem h)).f x).1)
```

**theorem** `Verbo418.probe_eq` (proof elided · prova elidida)

```lean
theorem probe_eq (P : Mat) (h : P * P = P) (x : Mat) :
    pairProbe P h x = leituraDe P x := …
```

**theorem** `Verbo418.probe_invariant` (proof elided · prova elidida)

```lean
theorem probe_invariant (P : Mat) (h : P * P = P) (x : Mat) (a b t : ℝ) :
    pairProbe P h (fluxoDe P a b t x) = pairProbe P h x := …
```

**theorem** `Verbo418.probe_complete` (proof elided · prova elidida)

```lean
theorem probe_complete (P : Mat) (h : P * P = P) (x : Mat) (a b t : ℝ) :
    fluxoDe P a b t x = pairProbe P h x +
      ((Real.exp (-(t*((a-b)^2/2))) : ℝ) : ℂ) • (x - pairProbe P h x) := …
```

**theorem** `Verbo418.identify_rate` (proof elided · prova elidida)

```lean
theorem identify_rate (P : Mat) (h : P * P = P) (x : Mat) (a b t : ℝ)
    (i j : ι) (seed : gap P x i j ≠ 0) (ht : t ≠ 0) :
    -Real.log (gap P (fluxoDe P a b t x) i j / gap P x i j) / t = (a-b)^2/2 := …
```

**theorem** `Verbo418.fixed_cannot_time` (proof elided · prova elidida)

> The fixed part alone cannot indicate the first halt on a nonempty run.

```lean
theorem fixed_cannot_time (P : Mat) (h : P * P = P) (x : Mat) (a b : ℝ)
    (t : ℕ → ℝ) (g : Solver) (f : Formula) (long : 0 < ticks g f) (halt : Mat → Prop) :
    ¬ ∀ k, k ≤ ticks g f → (halt (pairProbe P h (fluxoDe P a b (t k) x)) ↔ k = ticks g f) := …
```

**structure** `Verbo418.Coupling`

> A local rule on configurations, measured in integer units. It requires
>     an embedding into the flowing state, not an evaluation of decideSAT.

```lean
structure Coupling (g : Solver) (f : Formula) (P : Mat) (i j : ι)
    (a b τ scale : ℝ) (bits stride : ℕ) (state : g.tm.Cfg → Mat)
    (code : g.tm.Cfg → ℕ) : Prop where
  projection : P * P = P
  interval : τ*((a-b)^2/2) = Real.log 2
  resolution : 0 < scale
  positive : 0 < stride
  start : 0 < digitTrace g f code 0
  cap : digitTrace g f code 0 ≤ 2^bits
  sample : ∀ c, gap P (state c) i j = scale * (code c:ℝ)
  evolve : ∀ k c c', Basin418.trace g f k = some c →
    Basin418.trace g f (k+stride) = some c' →
      state c' = fluxoDe P a b τ (state c)
```

**theorem** `Verbo418.from_flow` (proof elided · prova elidida)

```lean
theorem from_flow {g : Solver} {f : Formula} {P : Mat} {i j : ι}
    {a b τ scale : ℝ} {bits stride : ℕ} {state : g.tm.Cfg → Mat}
    {code : g.tm.Cfg → ℕ}
    (u : Coupling g f P i j a b τ scale bits stride state code) :
    GridRun (digitTrace g f code) (ticks g f) bits stride := …
```

**theorem** `Verbo418.clock_from_flow` (proof elided · prova elidida)

```lean
theorem clock_from_flow {g : Solver} {f : Formula} {P : Mat} {i j : ι}
    {a b τ scale : ℝ} {bits stride : ℕ} {state : g.tm.Cfg → Mat}
    {code : g.tm.Cfg → ℕ}
    (u : Coupling g f P i j a b τ scale bits stride state code) :
    ticks g f < (bits+1)*stride := …
```

**theorem** `Verbo418.frontier_from_flow` (proof elided · prova elidida)

```lean
theorem frontier_from_flow (g : Solver) (p q : Polynomial ℕ)
    (P : Mat) (i j : ι) (a b τ : ℝ)
    (scale : Formula → ℝ) (state : Formula → g.tm.Cfg → Mat)
    (code : Formula → g.tm.Cfg → ℕ)
    (u : ∀ f, Coupling g f P i j a b τ (scale f)
      (p.eval (lengthIn f)) (q.eval (lengthIn f)) (state f) (code f)) :
    AFronteira := …
```

