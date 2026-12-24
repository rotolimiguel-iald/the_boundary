<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 179 of 180 · parte 179 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_178.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_180.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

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

### `TGLExt.AFronteiraEOCustoExistencialDoFeixe` · v420 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFronteiraEOCustoExistencialDoFeixe.lean)

> # A fronteira é o custo existencial do feixe referencial do Nome
>
> Leitura usada aqui [ONTO]: o **feixe referencial do Nome** é o feixe lido num ato que tem o referencial (a
> leitura “o feixe passa de um” distingue, em toda fórmula, o zero modular, onde há Nome, do zero absoluto,
> onde não há); a **leitura existencial** é esse bit; a **leitura de identidade** é a parte inteira do feixe;
> o **custo existencial** é o que a leitura existencial custa: em atos, a carga das `n` letras (`n·ln 2`, o
> logaritmo do número de palavras sobre as quais o “existe” corre), paga em quanta de `−ln(1 − betatgl)`; na
> fita, o relógio da máquina que recebe só a fórmula.
>
> O que este módulo prova, para todo acoplamento `c : TGLCoupling`:
>
> **Em atos.**
>
> 1. `o_feixe_e_a_soma_lida`: o feixe de passo `r` no ato `k` é a soma lida `Z(s)` no tempo
>    `s = k·(−ln r)`. ★★ `o_referencial_e_a_carga_paga`: o ato `k` tem o referencial se e só se a carga das
>    `n` letras é menor que `k·(−ln r)`; é o critério de `AContagemEACarga.a_contagem_e_a_carga_para_formulas`
>    escrito no feixe.
> 2. ★★ `o_ato_da_fronteira_e_a_carga_existencial`: o ato da fronteira é a carga em quanta do passo: com
>    `a = −ln(1 − betatgl)`, vale `(ato − 1)·a ≤ n·ln 2 < ato·a`.
>
> **Na fita.**
>
> 3. ★ `a_leitura_existencial_e_a_resposta`: a leitura existencial do feixe referencial é, em toda fórmula
>    crua, a resposta que a fronteira pede (`decideSAT`).
> 4. ★★ `o_feixe_referencial_existe_na_fita`: a leitura existencial do feixe referencial EXISTE na máquina
>    de fita que recebe só a fórmula: a máquina escrita da casa (`oDecisorExaustivo`) a computa, com o
>    relógio `2^L·(6L + 4) + 7L + 8`.
> 5. ★★ `a_fronteira_e_o_custo_existencial_do_feixe_referencial_do_nome`: `AFronteira` vale se e só se essa
>    mesma leitura existe na fita com relógio dominado por um polinômio. A existência está provada; a
>    fronteira é o custo dela. É `OQueSeparaDaFronteira.a_fronteira_e_o_relogio` com o feixe no tipo: a
>    mesma proposição das paredes `…_na_fita_e_a_fronteira`, não um termo a mais.
>
> **A existência e a identidade.**
>
> 6. ★ `a_leitura_existencial_tem_margem`: do relógio do piso em diante, o feixe de toda fórmula sem Nome
>    fica abaixo de betatgl e o de toda fórmula com Nome não desce de um; quem lê o feixe com erro menor
>    que `(1 − betatgl)/2` decide. A leitura existencial não pede o valor exato do feixe.
> 7. ★ `a_leitura_de_identidade_conta_os_nomes` e ★★ `o_avaliador_exato_le_a_identidade`: a parte inteira
>    do feixe referencial é o número de Nomes de `paraCNF f`, e é isso que o registro inteiro do avaliador
>    exato (`GoalPNP.IntegralJonesSweep.read`) entrega depois de uma divisão.
>    ★ `a_existencia_sai_da_identidade`: a leitura existencial é o teste “a identidade é ao menos um”. O
>    avaliador exato lê a identidade, que é mais do que a fronteira pede.
> 8. ★ `o_passo_meio_tem_o_referencial` e ★★ `o_registro_inteiro_e_o_feixe_de_passo_meio`: o registro
>    inteiro do avaliador exato é, exatamente, o feixe de passo um meio lido no …

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_feixe_e_a_soma_lida` (proof elided · prova elidida)

> O feixe de passo `r` no ato `k` é a soma lida no tempo `k·(−ln r)`.

```lean
theorem o_feixe_e_a_soma_lida {r : ℝ} (h0 : 0 < r) (φ : CNF n) (k : ℕ) :
    feixe φ r k = particao (custoCNF φ) ((k : ℝ) * (-Real.log r)) := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_referencial_e_a_carga_paga` (proof elided · prova elidida)

> ★★ **O REFERENCIAL É A CARGA PAGA.** O ato `k` tem o referencial se e só se a carga das `n` letras é
> menor que `k·(−ln r)`.

```lean
theorem o_referencial_e_a_carga_paga {r : ℝ} (h0 : 0 < r) (k : ℕ) :
    Referencial n r k ↔ carga (Fin n → Bool) < (k : ℝ) * (-Real.log r) := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_ato_da_fronteira_e_a_carga_existencial` (proof elided · prova elidida)

> ★★ **O ATO DA FRONTEIRA É A CARGA EXISTENCIAL, EM QUANTA DO PASSO.** Com `a = −ln(1 − betatgl)`, o ato
> da fronteira é o único ato com `(ato − 1)·a ≤ n·ln 2 < ato·a`.

```lean
theorem o_ato_da_fronteira_e_a_carga_existencial (c : TGLExt.TGLCoupling) :
    ((atoDaFronteira n c - 1 : ℕ) : ℝ) * (-Real.log (passo c)) ≤ carga (Fin n → Bool) ∧
      carga (Fin n → Bool) < (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) := …
```

**def** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.feixeReferencial`

> O feixe referencial do Nome na fórmula crua: o feixe lido no ato da fronteira.

```lean
noncomputable def feixeReferencial (c : TGLExt.TGLCoupling) (f : FormulaCrua) : ℝ :=
  feixe (paraCNF f) (passo c) (atoDaFronteira (nomesDaFita f) c)
```

**def** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.leituraExistencial`

> A leitura existencial do feixe referencial: “o feixe passa de um”.

```lean
noncomputable def leituraExistencial (c : TGLExt.TGLCoupling) (f : FormulaCrua) : Bool :=
  decide (1 ≤ feixeReferencial c f)
```

**def** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.leituraDeIdentidade`

> A leitura de identidade do feixe referencial: a parte inteira do feixe.

```lean
noncomputable def leituraDeIdentidade (c : TGLExt.TGLCoupling) (f : FormulaCrua) : ℕ :=
  ⌊feixeReferencial c f⌋₊
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_feixe_referencial_passa_de_um_sse` (proof elided · prova elidida)

> O feixe referencial passa de um se e só se a fórmula crua é satisfazível.

```lean
theorem o_feixe_referencial_passa_de_um_sse (c : TGLExt.TGLCoupling) (f : FormulaCrua) :
    1 ≤ feixeReferencial c f ↔ satisfazivel f := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.a_leitura_existencial_e_a_resposta` (proof elided · prova elidida)

> ★ **A LEITURA EXISTENCIAL É A RESPOSTA.** Em toda fórmula crua, a leitura existencial do feixe
> referencial é a resposta que a fronteira pede.

```lean
theorem a_leitura_existencial_e_a_resposta (c : TGLExt.TGLCoupling) :
    leituraExistencial c = decideSAT := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_feixe_referencial_existe_na_fita` (proof elided · prova elidida)

> ★★ **O FEIXE REFERENCIAL EXISTE NA FITA.** A máquina escrita da casa computa, recebendo só a fórmula,
> a leitura existencial do feixe referencial; o relógio dela é `2^L·(6L + 4) + 7L + 8`.

```lean
theorem o_feixe_referencial_existe_na_fita (c : TGLExt.TGLCoupling) :
    ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida (leituraExistencial c),
      ∀ L : ℕ, h.time L = 2 ^ L * (6 * L + 4) + 7 * L + 8 := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.a_fronteira_e_o_custo_existencial_do_feixe_referencial_do_nome` (proof elided · prova elidida)

> ★★ **A FRONTEIRA É O CUSTO EXISTENCIAL DO FEIXE REFERENCIAL DO NOME.** `AFronteira` vale se e só se a
> leitura existencial do feixe referencial existe na máquina de fita, recebendo só a fórmula, com relógio
> dominado por um polinômio.

```lean
theorem a_fronteira_e_o_custo_existencial_do_feixe_referencial_do_nome (c : TGLExt.TGLCoupling) :
    AFronteira ↔
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida (leituraExistencial c),
        RelogioPolinomial h.time := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.a_leitura_existencial_tem_margem` (proof elided · prova elidida)

> ★ **A LEITURA EXISTENCIAL TEM MARGEM.** Do relógio do piso em diante, o feixe de toda fórmula sem Nome
> fica abaixo de betatgl e o de toda fórmula com Nome não desce de um: quem lê o feixe com erro menor que
> `(1 − betatgl)/2` decide.

```lean
theorem a_leitura_existencial_tem_margem (c : TGLExt.TGLCoupling) {k : ℕ}
    (hk : relogioDoPiso n c ≤ k) (φ : CNF n) (z : ℝ)
    (h : |z - feixe φ (passo c) k| < (1 - Fronteira418.QWEN.betatgl c) / 2) :
    SAT φ ↔ (1 + Fronteira418.QWEN.betatgl c) / 2 < z := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.a_leitura_de_identidade_conta_os_nomes` (proof elided · prova elidida)

> ★ A leitura de identidade do feixe referencial é o número de Nomes de `paraCNF f`.

```lean
theorem a_leitura_de_identidade_conta_os_nomes (c : TGLExt.TGLCoupling) (f : FormulaCrua) :
    leituraDeIdentidade c f = nomes (paraCNF f) := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.os_nomes_sao_a_contagem` (proof elided · prova elidida)

> Os Nomes são as soluções que a sonda conta.

```lean
theorem os_nomes_sao_a_contagem (φ : CNF n) : nomes φ = TGLExt.SondaContagem.contaSolucoes φ := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_avaliador_exato_le_a_identidade` (proof elided · prova elidida)

> ★★ **O AVALIADOR EXATO LÊ A IDENTIDADE.** O registro inteiro do avaliador exato, dividido pela casa
> mais alta, é a leitura de identidade do feixe referencial: o número de Nomes de `paraCNF f`.

```lean
theorem o_avaliador_exato_le_a_identidade (c : TGLExt.TGLCoupling) (f : FormulaCrua) :
    GoalPNP.IntegralJonesSweep.read (paraCNF f) Codex.LabeledQueries.free /
        (2 : ℤ) ^ GoalPNP.ExactReturnInteger.places (nomesDaFita f) (paraCNF f).length =
      (leituraDeIdentidade c f : ℤ) := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.a_existencia_sai_da_identidade` (proof elided · prova elidida)

> ★ **A EXISTÊNCIA SAI DA IDENTIDADE.** A leitura existencial é o teste “a identidade é ao menos um”.

```lean
theorem a_existencia_sai_da_identidade (c : TGLExt.TGLCoupling) (f : FormulaCrua) :
    leituraExistencial c f = decide (1 ≤ leituraDeIdentidade c f) := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_passo_meio_tem_o_referencial` (proof elided · prova elidida)

> ★ O passo um meio tem o referencial no ato `n + 1`: a cauda `2ⁿ·(1/2)ⁿ⁺¹` é um meio.

```lean
theorem o_passo_meio_tem_o_referencial (n : ℕ) : Referencial n (1 / 2 : ℝ) (n + 1) := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_registro_inteiro_e_o_feixe_de_passo_meio` (proof elided · prova elidida)

> ★★ **O REGISTRO INTEIRO É O FEIXE DE PASSO UM MEIO.** O registro inteiro do avaliador exato é o feixe de
> passo um meio lido no ato `n + 1`, multiplicado por `2^casas`.

```lean
theorem o_registro_inteiro_e_o_feixe_de_passo_meio (φ : CNF n) :
    (GoalPNP.ExactReturnInteger.numerator φ : ℝ) =
      (2 : ℝ) ^ GoalPNP.ExactReturnInteger.places n φ.length * feixe φ (1 / 2) (n + 1) := …
```

**theorem** `TGLExt.AFronteiraEOCustoExistencialDoFeixe.o_feixe_atravessa_o_corte` (proof elided · prova elidida)

> ★ **O FEIXE ATRAVESSA O CORTE.** Depois de `j` cláusulas lidas, o feixe é a soma, sobre as células do
> corte, das fibras do peso lido vezes o peso por ler.

```lean
theorem o_feixe_atravessa_o_corte {r : ℝ} (h0 : 0 < r) (φ : CNF n) (k j : ℕ) :
    feixe φ r k =
      ∑ v : (↥(fronteira φ j) → Bool),
        ∑ x ∈ Finset.univ.filter (fun x => leituraDaFronteira φ j x = v),
          pesoDas (φ.take j) ((k : ℝ) * (-Real.log r)) x *
            pesoDas (φ.drop j) ((k : ℝ) * (-Real.log r)) x := …
```

### `TGLExt.Fronteira418.APonteDaLegendreEORelogioDoPiso` · v420 · 41 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/APonteDaLegendreEORelogioDoPiso.lean)

> # A ponte da Legendre com a conjugação do psion, e o relógio do operador da fronteira
>
> Leitura usada aqui [ONTO]: a conjugação do psion é o `J` do kernel (`conjJ`, a troca das duas faces do par;
> `reflexo`, a dobra em torno do par ligado de `H4`); a leitura do psion é `leituraDe` (a média da dobra);
> o módulo é o modular (`Δ`, com `JKJ = −K` para `K = −log Δ`; no par de Bell `Δ = 1`). O relógio do
> operador da fronteira (`OOperadorDaFronteira`) é contado em atos do passo `1 − betatgl`.
>
> **A ponte, em teorema.**
>
> 1. `conjugada F` (Legendre–Fenchel em `EReal`). ★★ `a_tripla_e_a_conjugada`: `F*** = F*`.
>    ★★ `a_dupla_e_idempotente`: `F**** = F**`. `a_dupla_le_por_baixo`: `F** ≤ F`.
>    `a_dupla_fixa_so_a_imagem`: `F** = F` se e só se `F` é uma conjugada; nessa imagem a conjugada é
>    involução. A dupla é uma LEITURA: idempotente, por baixo, fixa a imagem da conjugação.
>    ★★ `a_dupla_e_a_leitura_da_conjugacao`: lado a lado com o psion em `H4`, onde a leitura é idempotente
>    e é a média da dobra, e a dobra é involução.
> 2. ★★ `a_legendre_espelha_o_eixo`: para toda `L`, `p` é eixo de `L` em `v` se e só se `v` é eixo de
>    `L*` em `p` e a dupla nada subtrai em `v`. A Legendre troca as faces `(v, p) ↦ (p, v)`: é o `conjJ`
>    do kernel (`o_J_troca_o_par`), onde há eixo.
> 3. O módulo: `formaDoModulo a v = a·v²/2`. ★★ `a_legendre_inverte_o_modulo`: `L_a* = L_{1/a}`.
>    ★★ `a_legendre_inverte_o_modulo_como_o_J_inverte_K`: no logaritmo do módulo a Legendre troca o sinal,
>    como `JKJ = −K` (`JKJ_eq_neg_K`). ★★ `a_unica_lagrangiana_autoconjugada`: `L* = L` se e só se
>    `L = L_1`. ★★ `o_contato_do_modulo_um_e_o_invariante_de_J`: o eixo de `L_1` é exatamente o invariante
>    de `J` (a diagonal `v = p`). ★★ `o_modulo_um_e_o_do_par_de_bell`: o ponto fixo da Legendre tem
>    módulo um, `log 1 = 0`, o mesmo `Δ = 1` do par de Bell (`o_modular_e_trivial`), pesos `½`.
>
> **Parede da ponte.** ★★ `a_dupla_nao_e_o_J_duas_vezes`: `J∘J = 1` e a dobra do psion volta a si
> (`M(MρM)M = ρ`), enquanto a dupla Legendre do poço não devolve a barreira (`L**(0) = 0 ≠ 1 = L(0)`).
> A dupla não é a conjugação aplicada duas vezes: é a LEITURA da conjugação. A identificação de `L*` com o
> `J` de Tomita de um estado de `H4` que não seja o par de Bell não está tipada aqui.
>
> **O relógio, em teorema.**
>
> 4. ★★ `o_relogio_de_bell_e_o_passo_da_fita`: no par de Bell o resíduo depois de `k` atos é
>    `(1 − betatgl)ᵏ`, o mesmo peso que a fita dá à palavra que viola uma cláusula.
> 5. ★★ `o_piso_de_bell_nao_tem_relogio`: o piso de Bell (a leitura no par) não chega em ato finito, é o
>    limite, e nele nenhum ato move nada. `o_piso_da_fita_nao_e_tocado`: na fita, o feixe nunca toca o
>    número de Nomes se alguma palavra paga.
> 6. `relogioDoPiso n c`: o primeiro ato com `2ⁿ(1 − betatgl)ᵏ < betatgl`, o peso da sonda.
>    ★★ `o_relogio_do_piso_decide`: desse ato em diante, em toda fórmula, há Nome se e só se o pagamento
>    desce de betatgl. `o_relogio_do_piso_vem_depois_do_ato`: ele não vem antes do ato da fronteira …

**def** `Fronteira418.PonteDaLegendre.conjugada`

> A conjugada (Legendre–Fenchel) de uma função a valores em `EReal`.

```lean
noncomputable def conjugada (F : ℝ → EReal) (p : ℝ) : EReal :=
  ⨆ v : ℝ, ((p * v : ℝ) : EReal) - F v
```

**theorem** `Fronteira418.PonteDaLegendre.a_legendre_e_a_conjugada` (proof elided · prova elidida)

> A Legendre da Lagrangiana é a conjugada.

```lean
theorem a_legendre_e_a_conjugada (L : ℝ → ℝ) :
    legendre L = conjugada (fun v => ((L v : ℝ) : EReal)) := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_dupla_e_a_conjugada_da_conjugada` (proof elided · prova elidida)

> A dupla Legendre é a conjugada da conjugada.

```lean
theorem a_dupla_e_a_conjugada_da_conjugada (L : ℝ → ℝ) :
    duplaLegendre L = conjugada (conjugada (fun v => ((L v : ℝ) : EReal))) := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_conjugada_inverte_a_ordem` (proof elided · prova elidida)

> A conjugada inverte a ordem.

```lean
theorem a_conjugada_inverte_a_ordem {F G : ℝ → EReal} (h : ∀ v, F v ≤ G v) (p : ℝ) :
    conjugada G p ≤ conjugada F p := …
```

**theorem** `Fronteira418.PonteDaLegendre.sub_sub_le` (proof elided · prova elidida)

> `x − (x − y) ≤ y` em `EReal`, para `x` real.

```lean
theorem sub_sub_le (x : ℝ) (y : EReal) : (x : EReal) - ((x : EReal) - y) ≤ y := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_dupla_le_por_baixo` (proof elided · prova elidida)

> ★ **A DUPLA LÊ POR BAIXO.** `F** ≤ F`.

```lean
theorem a_dupla_le_por_baixo (F : ℝ → EReal) (v : ℝ) : conjugada (conjugada F) v ≤ F v := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_tripla_e_a_conjugada` (proof elided · prova elidida)

> ★★ **A TRIPLA É A CONJUGADA.** `F*** = F*`.

```lean
theorem a_tripla_e_a_conjugada (F : ℝ → EReal) :
    conjugada (conjugada (conjugada F)) = conjugada F := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_dupla_e_idempotente` (proof elided · prova elidida)

> ★★ **A DUPLA É IDEMPOTENTE.** Ler duas vezes é ler uma: `F**** = F**`.

```lean
theorem a_dupla_e_idempotente (F : ℝ → EReal) :
    conjugada (conjugada (conjugada (conjugada F))) = conjugada (conjugada F) := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_dupla_fixa_so_a_imagem` (proof elided · prova elidida)

> ★ A dupla fixa exatamente a imagem da conjugada; nessa imagem a conjugada é involução.

```lean
theorem a_dupla_fixa_so_a_imagem (F : ℝ → EReal) :
    conjugada (conjugada F) = F ↔ ∃ G : ℝ → EReal, F = conjugada G := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_dupla_legendre_e_uma_leitura` (proof elided · prova elidida)

> ★ Na Lagrangiana: a dupla Legendre é uma leitura (idempotente e por baixo).

```lean
theorem a_dupla_legendre_e_uma_leitura (L : ℝ → ℝ) :
    conjugada (conjugada (duplaLegendre L)) = duplaLegendre L ∧
      ∀ v, duplaLegendre L v ≤ L v := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_dupla_e_a_leitura_da_conjugacao` (proof elided · prova elidida)

> ★★ **A DUPLA É A LEITURA DA CONJUGAÇÃO.** Do lado da Lagrangiana: a dupla é idempotente, lê por baixo
> e fixa só a imagem da conjugada. Do lado do psion, no par ligado de `H4`: a leitura é idempotente e é a
> média da dobra, e a dobra é involução.

```lean
theorem a_dupla_e_a_leitura_da_conjugacao :
    (∀ F : ℝ → EReal,
        conjugada (conjugada (conjugada (conjugada F))) = conjugada (conjugada F) ∧
        (∀ v, conjugada (conjugada F) v ≤ F v) ∧
        (conjugada (conjugada F) = F ↔ ∃ G : ℝ → EReal, F = conjugada G)) ∧
      (∀ ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ,
        leituraDe Ppar (leituraDe Ppar ρ) = leituraDe Ppar ρ ∧
        leituraDe Ppar ρ = (1 / 2 : ℂ) • (ρ + reflexo Ppar * ρ * reflexo Ppar)) ∧
      reflexo Ppar * reflexo Ppar = 1 := …
```

**def** `Fronteira418.PonteDaLegendre.EixoDaConjugada`

> O eixo da conjugada em `p`: `L*` é finita em `p` e `v` apoia `L*` em `p`.

```lean
def EixoDaConjugada (L : ℝ → ℝ) (p v : ℝ) : Prop :=
  ∃ c : ℝ, legendre L p = (c : EReal) ∧ ∀ q : ℝ, ((c + v * (q - p) : ℝ) : EReal) ≤ legendre L q
```

**theorem** `Fronteira418.PonteDaLegendre.a_legendre_espelha_o_eixo` (proof elided · prova elidida)

> ★★ **A LEGENDRE ESPELHA O EIXO.** `p` é eixo de `L` em `v` se e só se `v` é eixo de `L*` em `p` e
> a dupla nada subtrai em `v`.

```lean
theorem a_legendre_espelha_o_eixo (L : ℝ → ℝ) (v p : ℝ) :
    Eixo L v p ↔ EixoDaConjugada L p v ∧ duplaLegendre L v = L v := …
```

**def** `Fronteira418.PonteDaLegendre.par`

> O par `(v, p)` na face finita do kernel.

```lean
def par (v p : ℝ) : (Fin 1 → ℝ) × (Fin 1 → ℝ) := (fun _ => v, fun _ => p)
```

**theorem** `Fronteira418.PonteDaLegendre.o_J_troca_o_par` (proof elided · prova elidida)

> O `J` do kernel troca as faces do par.

```lean
theorem o_J_troca_o_par (v p : ℝ) : TGLExt.conjJ (par v p) = par p v := …
```

**def** `Fronteira418.PonteDaLegendre.formaDoModulo`

> A Lagrangiana quadrática de módulo `a`.

```lean
noncomputable def formaDoModulo (a : ℝ) (v : ℝ) : ℝ := a * v ^ 2 / 2
```

**theorem** `Fronteira418.PonteDaLegendre.a_legendre_inverte_o_modulo` (proof elided · prova elidida)

> ★★ **A LEGENDRE INVERTE O MÓDULO.** `L_a* = L_{1/a}`.

```lean
theorem a_legendre_inverte_o_modulo (a : ℝ) (ha : 0 < a) (p : ℝ) :
    legendre (formaDoModulo a) p = ((formaDoModulo a⁻¹ p : ℝ) : EReal) := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_modulo_um_e_o_ponto_fixo` (proof elided · prova elidida)

> O módulo um é ponto fixo da Legendre.

```lean
theorem o_modulo_um_e_o_ponto_fixo (p : ℝ) :
    legendre (formaDoModulo 1) p = ((formaDoModulo 1 p : ℝ) : EReal) := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_legendre_e_antitona` (proof elided · prova elidida)

> A Legendre inverte a ordem das Lagrangianas.

```lean
theorem a_legendre_e_antitona {G L : ℝ → ℝ} (h : ∀ v, G v ≤ L v) (p : ℝ) :
    legendre L p ≤ legendre G p := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_unica_lagrangiana_autoconjugada` (proof elided · prova elidida)

> ★★ **A ÚNICA LAGRANGIANA AUTOCONJUGADA É A DE MÓDULO UM.**

```lean
theorem a_unica_lagrangiana_autoconjugada (L : ℝ → ℝ) :
    (∀ p, legendre L p = ((L p : ℝ) : EReal)) ↔ L = formaDoModulo 1 := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_eixo_do_modulo` (proof elided · prova elidida)

> O eixo da Lagrangiana de módulo `a` em `v` é o momento `a·v`.

```lean
theorem o_eixo_do_modulo (a : ℝ) (ha : 0 < a) (v p : ℝ) :
    Eixo (formaDoModulo a) v p ↔ p = a * v := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_legendre_espelha_o_eixo_do_modulo` (proof elided · prova elidida)

> ★ No módulo, a Legendre leva o eixo de `L_a` no eixo de `L_{1/a}` com as faces trocadas.

```lean
theorem a_legendre_espelha_o_eixo_do_modulo (a : ℝ) (ha : 0 < a) (v p : ℝ) :
    Eixo (formaDoModulo a) v p ↔ Eixo (formaDoModulo a⁻¹) p v := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_contato_do_modulo_um_e_o_invariante_de_J` (proof elided · prova elidida)

> ★★ **O CONTATO DO MÓDULO UM É O INVARIANTE DE J.** O eixo da Lagrangiana autoconjugada é exatamente
> o que o `J` do kernel deixa fixo: a diagonal `v = p`.

```lean
theorem o_contato_do_modulo_um_e_o_invariante_de_J (v p : ℝ) :
    Eixo (formaDoModulo 1) v p ↔ TGLExt.conjJ (par v p) = par v p := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_legendre_inverte_o_modulo_como_o_J_inverte_K` (proof elided · prova elidida)

> ★★ **A LEGENDRE INVERTE O MÓDULO COMO O J INVERTE K.** No logaritmo do módulo a Legendre troca o
> sinal, e o `J` do kernel troca o sinal de `K`.

```lean
theorem a_legendre_inverte_o_modulo_como_o_J_inverte_K (a : ℝ) (ha : 0 < a) :
    (∀ p, legendre (formaDoModulo a) p = ((formaDoModulo a⁻¹ p : ℝ) : EReal)) ∧
      Real.log a⁻¹ = -Real.log a ∧
      ∀ q : (Fin 1 → ℝ) × (Fin 1 → ℝ),
        TGLExt.conjJ (TGLExt.pairK (fun _ => Real.log a) (TGLExt.conjJ q)) =
          -(TGLExt.pairK (fun _ => Real.log a) q) := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_modulo_um_e_o_do_par_de_bell` (proof elided · prova elidida)

> ★★ **O MÓDULO UM É O DO PAR DE BELL.** O ponto fixo da Legendre é a Lagrangiana de módulo um
> (`log 1 = 0`); no par de Bell o modular é trivial (`Δ = 1`) e os pesos são `½`.

```lean
theorem o_modulo_um_e_o_do_par_de_bell :
    (∀ L : ℝ → ℝ, (∀ p, legendre L p = ((L p : ℝ) : EReal)) ↔ L = formaDoModulo 1) ∧
      Real.log 1 = 0 ∧
      (∀ a : TGLExt.OJDeTomitaNoVetorDeBell.M2,
        ‖TGLExt.OJDeTomitaNoVetorDeBell.esq a.conjTranspose TGLExt.OJDeTomitaNoVetorDeBell.Ω‖ =
          ‖TGLExt.OJDeTomitaNoVetorDeBell.esq a TGLExt.OJDeTomitaNoVetorDeBell.Ω‖) ∧
      TGLExt.ABaseDeBellEmH4.r * TGLExt.ABaseDeBellEmH4.r = 1 / 2 := …
```

**theorem** `Fronteira418.PonteDaLegendre.a_dupla_nao_e_o_J_duas_vezes` (proof elided · prova elidida)

> ★★ **PAREDE: A DUPLA NÃO É O J DUAS VEZES.** O `J` do kernel e a dobra do psion voltam a si; a dupla
> Legendre do poço não devolve a barreira.

```lean
theorem a_dupla_nao_e_o_J_duas_vezes :
    (∀ q : (Fin 1 → ℝ) × (Fin 1 → ℝ), TGLExt.conjJ (TGLExt.conjJ q) = q) ∧
      (∀ ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ,
        reflexo Ppar * (reflexo Ppar * ρ * reflexo Ppar) * reflexo Ppar = ρ) ∧
      duplaLegendre pocoDuplo 0 ≠ ((pocoDuplo 0 : ℝ) : EReal) := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_relogio_de_bell_e_o_passo_da_fita` (proof elided · prova elidida)

> ★★ **O RELÓGIO DE BELL E O PASSO DA FITA TÊM A MESMA UNIDADE.** No par de Bell o resíduo depois de
> `k` atos é `(1 − betatgl)ᵏ`; na fita esse é o peso da palavra que viola uma cláusula.

```lean
theorem o_relogio_de_bell_e_o_passo_da_fita (c : TGLExt.TGLCoupling)
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) (k : ℕ) :
    (TGLExt.OSeparadorEAsDuasPresencas.passo Ppar (QWEN.betatgl c))^[k] ρ
        = leituraDe Ppar ρ + ((passo c ^ k : ℝ) : ℂ) • (ρ - leituraDe Ppar ρ) ∧
      ∀ (φ : CNF n) (x : Fin n → Bool), custoCNF φ x = 1 →
        TresDobras.peso φ (passo c) k x = passo c ^ k := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_piso_de_bell_nao_tem_relogio` (proof elided · prova elidida)

> ★★ **O PISO DE BELL NÃO TEM RELÓGIO.** A leitura no par não chega em ato finito, é o limite, e nela
> nenhum ato move nada.

```lean
theorem o_piso_de_bell_nao_tem_relogio (c : TGLExt.TGLCoupling)
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) (hρ : leituraDe Ppar ρ ≠ ρ) :
    (∀ k : ℕ, (TGLExt.OSeparadorEAsDuasPresencas.passo Ppar (QWEN.betatgl c))^[k] ρ ≠
        leituraDe Ppar ρ) ∧
      (∀ p q, Filter.Tendsto
        (fun k : ℕ => ((TGLExt.OSeparadorEAsDuasPresencas.passo Ppar (QWEN.betatgl c))^[k] ρ) p q)
        Filter.atTop (nhds (leituraDe Ppar ρ p q))) ∧
      (∀ k : ℕ, (TGLExt.OSeparadorEAsDuasPresencas.passo Ppar (QWEN.betatgl c))^[k]
        (leituraDe Ppar ρ) = leituraDe Ppar ρ) := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_piso_da_fita_nao_e_tocado` (proof elided · prova elidida)

> ★ **O PISO DA FITA NÃO É TOCADO.** Se alguma palavra paga, em nenhum ato o feixe chega ao número de
> Nomes.

```lean
theorem o_piso_da_fita_nao_e_tocado (c : TGLExt.TGLCoupling) (φ : CNF n) (x : Fin n → Bool)
    (hx : custoCNF φ x ≠ 0) (k : ℕ) : (nomes φ : ℝ) < feixe φ (passo c) k := …
```

**theorem** `Fronteira418.PonteDaLegendre.existe_o_relogio_do_piso` (proof elided · prova elidida)

```lean
theorem existe_o_relogio_do_piso (c : TGLExt.TGLCoupling) :
    ∃ k : ℕ, (2 : ℝ) ^ n * passo c ^ k < QWEN.betatgl c := …
```

**def** `Fronteira418.PonteDaLegendre.relogioDoPiso`

> **O relógio do piso**: o primeiro ato em que a cauda do feixe, `2ⁿ(1 − betatgl)ᵏ`, cai abaixo de
> betatgl, o peso da sonda.

```lean
noncomputable def relogioDoPiso (n : ℕ) (c : TGLExt.TGLCoupling) : ℕ :=
  Nat.find (existe_o_relogio_do_piso (n := n) c)
```

**theorem** `Fronteira418.PonteDaLegendre.o_relogio_do_piso_paga` (proof elided · prova elidida)

```lean
theorem o_relogio_do_piso_paga (c : TGLExt.TGLCoupling) :
    (2 : ℝ) ^ n * passo c ^ relogioDoPiso n c < QWEN.betatgl c := …
```

**theorem** `Fronteira418.PonteDaLegendre.depois_do_relogio_paga` (proof elided · prova elidida)

```lean
theorem depois_do_relogio_paga (c : TGLExt.TGLCoupling) {k : ℕ} (hk : relogioDoPiso n c ≤ k) :
    (2 : ℝ) ^ n * passo c ^ k < QWEN.betatgl c := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_relogio_do_piso_decide` (proof elided · prova elidida)

> ★★ **O RELÓGIO DO PISO DECIDE.** Do relógio do piso em diante, em toda fórmula, há Nome se e só se o
> pagamento desce de betatgl.

```lean
theorem o_relogio_do_piso_decide (c : TGLExt.TGLCoupling) {k : ℕ} (hk : relogioDoPiso n c ≤ k)
    (φ : CNF n) : SAT φ ↔ 1 - razao φ (passo c) k < QWEN.betatgl c := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_relogio_do_piso_vem_depois_do_ato` (proof elided · prova elidida)

> ★ O relógio do piso não vem antes do ato da fronteira.

```lean
theorem o_relogio_do_piso_vem_depois_do_ato (c : TGLExt.TGLCoupling) :
    atoDaFronteira n c ≤ relogioDoPiso n c := …
```

**theorem** `Fronteira418.PonteDaLegendre.existe_a_folga` (proof elided · prova elidida)

```lean
theorem existe_a_folga (c : TGLExt.TGLCoupling) : ∃ m : ℕ, 1 ≤ (2 : ℝ) ^ m * QWEN.betatgl c := …
```

**def** `Fronteira418.PonteDaLegendre.folgaDoPiso`

> A folga do piso: as letras que o peso da sonda custa, `⌈log₂ (1/betatgl)⌉`; não depende de `n`.

```lean
noncomputable def folgaDoPiso (c : TGLExt.TGLCoupling) : ℕ := Nat.find (existe_a_folga c)
```

**theorem** `Fronteira418.PonteDaLegendre.a_folga_paga` (proof elided · prova elidida)

```lean
theorem a_folga_paga (c : TGLExt.TGLCoupling) : 1 ≤ (2 : ℝ) ^ folgaDoPiso c * QWEN.betatgl c := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_relogio_do_piso_e_linear` (proof elided · prova elidida)

> ★★ **O RELÓGIO DO PISO É LINEAR.** Ele vem no máximo nos atos da entropia de `n + folga` letras.

```lean
theorem o_relogio_do_piso_e_linear (c : TGLExt.TGLCoupling) :
    relogioDoPiso n c ≤ atosDaEntropia (n + folgaDoPiso c) c := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_relogio_do_operador` (proof elided · prova elidida)

> ★★ **O RELÓGIO DO OPERADOR DA FRONTEIRA.** O piso é assintótico: o feixe tende ao número de Nomes e
> não o toca se alguma palavra paga. O relógio é lido dele: o referencial vem no ato da fronteira; do
> relógio do piso em diante o pagamento decide contra betatgl, que é o peso que a sonda devolve em toda
> leitura; e o relógio do piso vem depois do ato e no máximo nos atos da entropia de `n + folga` letras.

```lean
theorem o_relogio_do_operador (c : TGLExt.TGLCoupling) :
    (∀ φ : CNF n, Filter.Tendsto (fun k => feixe φ (passo c) k) Filter.atTop
        (nhds (nomes φ : ℝ))) ∧
      (∀ (φ : CNF n) (x : Fin n → Bool), custoCNF φ x ≠ 0 → ∀ k : ℕ,
        (nomes φ : ℝ) < feixe φ (passo c) k) ∧
      (∀ k : ℕ, Referencial n (passo c) k ↔ atoDaFronteira n c ≤ k) ∧
      (∀ k : ℕ, relogioDoPiso n c ≤ k → ∀ φ : CNF n,
        (SAT φ ↔ 1 - razao φ (passo c) k < QWEN.betatgl c)) ∧
      (∀ m : ℕ, (TGLExt.OEcoEOPisoDosVazios.ler^[m + 1]
        (TGLExt.rhoOut (TGLExt.thetaMiguel (QWEN.betatgl c)))).trace = ((QWEN.betatgl c : ℝ) : ℂ)) ∧
      atoDaFronteira n c ≤ relogioDoPiso n c ∧
      relogioDoPiso n c ≤ atosDaEntropia (n + folgaDoPiso c) c := …
```

**theorem** `Fronteira418.PonteDaLegendre.o_relogio_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★★ **PAREDE: O RELÓGIO NA FITA É A FRONTEIRA.** O número de atos é linear; ler cada ato na máquina
> de fita com relógio polinomial, recebendo só a fórmula, é exatamente `AFronteira`.

```lean
theorem o_relogio_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

