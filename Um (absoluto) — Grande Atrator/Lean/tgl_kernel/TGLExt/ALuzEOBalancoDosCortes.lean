import TGLExt.ALuzEAContencaoTotal

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A luz é o balanço dos cortes: a parede do decaimento, exata

Em `ALuzEAContencaoTotal`, os cortes de leitura fixam a luz e o decaimento `σ⁻` não
(`o_decaimento_leva_ao_chao_e_nao_a_luz`). O que decide não é a normalidade de cada corte, é o
BALANÇO de todos eles,

  `balanco L = Σ_k (L_k L_kᴴ − L_kᴴ L_k)`.

## O que se tipa (em toda dimensão finita)

* ★★★ `lind_da_luz`: `lind H L (c·1) = c · balanco L`, com qualquer Hamiltoniano.
* ★★★★ `a_luz_e_estacionaria_sse_o_balanco_e_nulo`: `c·1` (`c ≠ 0`) é estacionária SE E
  SOMENTE SE `balanco L = 0` (o fluxo é unital). A normalidade de cada corte é suficiente
  (`o_corte_normal_nao_desbalanca`), não necessária (`o_balanco_nao_pede_normalidade`).
* ★★★★ `no_balanco_os_estacionarios_sao_o_comutante`: com `Hᴴ = H` e balanço nulo, `σ` é
  estacionário SE E SOMENTE SE `σ` comuta com `H`, com cada `L_k` e cada `L_kᴴ` (`NoComutante`).
* ★★★★★ `a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo`: com `Hᴴ = H`, `(1/d)·1` é estacionário
  e é o ÚNICO estacionário de traço um SE E SOMENTE SE o balanço é nulo E o comutante de `H` e
  dos cortes é `ℂ·1`.

## O decaimento e o bombeio (o psíon)

Com o decaimento `σ⁻ = |0⟩⟨1|` à taxa `a` e o bombeio `σ⁺ = |1⟩⟨0|` à taxa `b`:

* ★★★ `o_balanco_do_decaimento_e_do_bombeio`: `balanco = (a − b)·σ_z`.
* ★★★★ `o_atrator_do_decaimento_e_do_bombeio`: para `a + b > 0`, o único estacionário de traço
  um é `diag(a, b)/(a + b)` (populações na razão `b : a`, coerências nulas).
* ★★★★ `o_decaimento_leva_so_ao_chao`: sem bombeio (`b = 0`, `a > 0`), o único estacionário de
  traço um é o chão `Pz`.
* ★★★★ `o_decaimento_compensado_e_a_luz`: a luz `½·1` é estacionária SE E SOMENTE SE `a = b`
  (balanço nulo). Com o preço `betatgl` nos dois sentidos, `√betatgl·σ⁻` e `√betatgl·σ⁺`, o
  único estacionário de traço um é a luz (`o_preco_igual_nos_dois_sentidos_e_a_luz`).

## Síntese e parede

A luz é o único estacionário de traço um exatamente quando o balanço é nulo e não há
esconderijo. O decaimento puro é o caso `b = 0` da família de estacionários `diag(a, b)/(a+b)`,
e a luz é o ponto `a = b` dessa família. Nos nomes deste módulo, atrator é o único
estacionário de traço um. A convergência das soluções ao estacionário, quando ele é fiel e não há
esconderijo, é teorema em `TGLExt.OConvergenciaDeFrigerio` (saltos quaisquer). [OPEN]: a
convergência ao estacionário não fiel (o decaimento puro, `b = 0`) não é tipada.

O acoplamento é `betatgl`. `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.
-/

namespace TGLExt.ALuzEOBalancoDosCortes

open Matrix
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ALuzEAContencaoTotal
open scoped ComplexOrder

noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 1. O balanço dos cortes -/

/-- O balanço dos cortes: `Σ_k (L_k L_kᴴ − L_kᴴ L_k)`. -/
def balanco (L : Fin m → Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ∑ k, (L k * (L k)ᴴ - (L k)ᴴ * L k)

theorem geradorDe_da_luz (L : Matrix ι ι ℂ) (c : ℂ) :
    geradorDe L (c • 1) = c • (L * Lᴴ - Lᴴ * L) := by
  unfold geradorDe
  simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul]
  module

/-- ★★★ `lind H L (c·1) = c · balanco L`. -/
theorem lind_da_luz (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (c : ℂ) :
    lind H L (c • 1) = c • balanco L := by
  unfold lind balanco
  have h1 : H * (c • (1 : Matrix ι ι ℂ)) - (c • (1 : Matrix ι ι ℂ)) * H = 0 := by
    rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul, sub_self]
  rw [h1, smul_zero, zero_add, Finset.smul_sum]
  exact Finset.sum_congr rfl (fun k _ => geradorDe_da_luz (L k) c)

/-- ★★★★ A LUZ É ESTACIONÁRIA SE E SOMENTE SE O BALANÇO É NULO. -/
theorem a_luz_e_estacionaria_sse_o_balanco_e_nulo (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    {c : ℂ} (hc : c ≠ 0) : lind H L (c • 1) = 0 ↔ balanco L = 0 := by
  rw [lind_da_luz, smul_eq_zero]
  exact ⟨fun h => h.resolve_left hc, fun h => Or.inr h⟩

/-- Cortes normais não desbalançam. -/
theorem o_corte_normal_nao_desbalanca (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ * L k = L k * (L k)ᴴ) : balanco L = 0 := by
  unfold balanco
  exact Finset.sum_eq_zero (fun k _ => by rw [hL k, sub_self])

/-- O bombeio `σ⁺ = |1⟩⟨0|`, o adjunto do decaimento. -/
def bombeio : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = true ∧ j = false then 1 else 0)

theorem bombeio_eq : bombeio = decaimentoᴴ := by
  ext i j
  cases i <;> cases j <;> simp [bombeio, decaimento, conjTranspose_apply]

/-- O `σ_z` na base do psíon (`false` = chão). -/
def sz : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = j then (if i = false then 1 else -1) else 0)

/-- ★★★ O BALANÇO DO DECAIMENTO E DO BOMBEIO: com taxas `a, b ≥ 0`,
    `balanco ![√a·σ⁻, √b·σ⁺] = (a − b)·σ_z`. -/
theorem o_balanco_do_decaimento_e_do_bombeio {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    balanco ![((Real.sqrt a : ℝ) : ℂ) • decaimento, ((Real.sqrt b : ℝ) : ℂ) • bombeio]
      = ((a - b : ℝ) : ℂ) • sz := by
  have hsa : ((Real.sqrt a : ℝ) : ℂ) * ((Real.sqrt a : ℝ) : ℂ) = (a : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt ha]
  have hsb : ((Real.sqrt b : ℝ) : ℂ) * ((Real.sqrt b : ℝ) : ℂ) = (b : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt hb]
  have hsa2 : ((Real.sqrt a : ℝ) : ℂ) ^ 2 = (a : ℂ) := by rw [sq, hsa]
  have hsb2 : ((Real.sqrt b : ℝ) : ℂ) ^ 2 = (b : ℂ) := by rw [sq, hsb]
  unfold balanco
  rw [Fin.sum_univ_two]
  ext i j
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, conjTranspose_smul,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply,
    smul_eq_mul, Complex.star_def, Complex.conj_ofReal]
  cases i <;> cases j <;>
    simp [Matrix.mul_apply, decaimento, bombeio, sz, conjTranspose_apply, hsa, hsb] <;>
    ring_nf

/-- ★★★ O BALANÇO NÃO PEDE NORMALIDADE: o decaimento e o bombeio, à mesma taxa, não são normais,
    e o balanço é nulo; a luz é estacionária. -/
theorem o_balanco_nao_pede_normalidade {a : ℝ} (ha : 0 < a) :
    let L := ![((Real.sqrt a : ℝ) : ℂ) • decaimento, ((Real.sqrt a : ℝ) : ℂ) • bombeio]
    (∀ k, (L k)ᴴ * L k ≠ L k * (L k)ᴴ) ∧ balanco L = 0 ∧ lind 0 L umAbsoluto = 0 := by
  intro L
  have hs : ((Real.sqrt a : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (Real.sqrt_pos.mpr ha).ne'
  have hss : ((Real.sqrt a : ℝ) : ℂ) * ((Real.sqrt a : ℝ) : ℂ) ≠ 0 := mul_ne_zero hs hs
  have hbal : balanco L = 0 := by
    have h := o_balanco_do_decaimento_e_do_bombeio ha.le ha.le
    rw [sub_self, Complex.ofReal_zero, zero_smul] at h
    exact h
  refine ⟨fun k => ?_, hbal, ?_⟩
  · intro h
    have h' := congrFun (congrFun h false) false
    fin_cases k <;>
      simp [L, Matrix.mul_apply, decaimento, bombeio, conjTranspose_apply,
        Complex.conj_ofReal] at h' <;>
      exact hss (by simp_all)
  · rw [umAbsoluto, lind_da_luz, hbal, smul_zero]

/-! ## 2. No balanço, os estacionários são o comutante -/

/-- ★★★★ NO BALANÇO, OS ESTACIONÁRIOS SÃO O COMUTANTE: com `Hᴴ = H` e balanço nulo, `σ` é
    estacionário se e somente se comuta com `H`, com cada `L_k` e cada `L_kᴴ`. -/
theorem no_balanco_os_estacionarios_sao_o_comutante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hb : balanco L = 0) (σ : Matrix ι ι ℂ) :
    lind H L σ = 0 ↔ NoComutante H L σ := by
  have hst : lind H L 1 = 0 := by
    have h := lind_da_luz H L 1
    rw [one_smul, one_smul, hb] at h
    exact h
  constructor
  · intro hσ
    obtain ⟨X, hX, hσX⟩ :=
      (o_atrator_e_o_que_a_contencao_nao_exclui H hH L 1 Matrix.PosDef.one hst σ).mp hσ
    rw [Matrix.mul_one] at hσX
    rw [hσX]
    exact hX
  · intro hσ
    have h := o_comutante_leva_estacionario_em_estacionario H L σ 1 hσ
    rw [Matrix.mul_one, hst, Matrix.mul_zero] at h
    exact h

/-- O estado de máxima mistura `(1/d)·1`. -/
def luzDe (ι : Type*) [Fintype ι] [DecidableEq ι] : Matrix ι ι ℂ :=
  ((1 / (Fintype.card ι : ℝ) : ℝ) : ℂ) • 1

theorem luzDe_posDef [Nonempty ι] : (luzDe ι).PosDef := by
  have hd : (0 : ℝ) < 1 / (Fintype.card ι : ℝ) := by
    have : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
    positivity
  unfold luzDe
  rw [show (((1 / (Fintype.card ι : ℝ) : ℝ) : ℂ) • (1 : Matrix ι ι ℂ))
      = (1 / (Fintype.card ι : ℝ) : ℝ) • (1 : Matrix ι ι ℂ) from by
    rw [← Complex.coe_smul]]
  exact Matrix.PosDef.one.smul hd

theorem luzDe_traco [Nonempty ι] : trace (luzDe ι) = 1 := by
  unfold luzDe
  rw [trace_smul, trace_one, smul_eq_mul]
  have : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  push_cast
  field_simp

/-- ★★★★★ A LUZ É O ATRATOR SE E SOMENTE SE A CONTENÇÃO É BALANCEADA E SEM ESCONDERIJO:
    com `Hᴴ = H`, `(1/d)·1` é estacionário e é o único estacionário de traço um se e somente se
    o balanço é nulo e todo `X` que comuta com `H`, `L_k`, `L_kᴴ` é múltiplo de `1`. -/
theorem a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo [Nonempty ι] (H : Matrix ι ι ℂ)
    (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    (lind H L (luzDe ι) = 0 ∧
        ∀ σ : Matrix ι ι ℂ, lind H L σ = 0 → trace σ = 1 → σ = luzDe ι) ↔
      (balanco L = 0 ∧ ∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • 1) := by
  have hc : ((1 / (Fintype.card ι : ℝ) : ℝ) : ℂ) ≠ 0 := by
    have : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    exact Complex.ofReal_ne_zero.mpr (one_div_ne_zero this)
  constructor
  · rintro ⟨hst, huniq⟩
    have hb : balanco L = 0 := (a_luz_e_estacionaria_sse_o_balanco_e_nulo H L hc).mp hst
    exact ⟨hb, (o_atrator_e_unico_sse_nao_ha_esconderijo H hH L (luzDe ι) luzDe_posDef
      luzDe_traco hst).mp huniq⟩
  · rintro ⟨hb, hcom⟩
    have hst : lind H L (luzDe ι) = 0 := (a_luz_e_estacionaria_sse_o_balanco_e_nulo H L hc).mpr hb
    exact ⟨hst, (o_atrator_e_unico_sse_nao_ha_esconderijo H hH L (luzDe ι) luzDe_posDef
      luzDe_traco hst).mpr hcom⟩

/-! ## 3. O decaimento e o bombeio no psíon -/

/-- O fluxo do decaimento à taxa `a` e do bombeio à taxa `b`, sem Hamiltoniano. -/
def cortesDB (a b : ℝ) : Fin 2 → Matrix Bool Bool ℂ :=
  ![((Real.sqrt a : ℝ) : ℂ) • decaimento, ((Real.sqrt b : ℝ) : ℂ) • bombeio]

/-- As entradas do gerador do decaimento e do bombeio. -/
theorem lind_DB_apply {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (σ : Matrix Bool Bool ℂ) :
    lind 0 (cortesDB a b) σ false false = a * σ true true - b * σ false false ∧
    lind 0 (cortesDB a b) σ true true = b * σ false false - a * σ true true ∧
    lind 0 (cortesDB a b) σ false true = -((a + b) / 2) * σ false true ∧
    lind 0 (cortesDB a b) σ true false = -((a + b) / 2) * σ true false := by
  have hsa : ((Real.sqrt a : ℝ) : ℂ) * ((Real.sqrt a : ℝ) : ℂ) = (a : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt ha]
  have hsb : ((Real.sqrt b : ℝ) : ℂ) * ((Real.sqrt b : ℝ) : ℂ) = (b : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt hb]
  have hsa2 : ((Real.sqrt a : ℝ) : ℂ) ^ 2 = (a : ℂ) := by rw [sq, hsa]
  have hsb2 : ((Real.sqrt b : ℝ) : ℂ) ^ 2 = (b : ℂ) := by rw [sq, hsb]
  unfold lind cortesDB geradorDe
  simp only [Matrix.zero_mul, Matrix.mul_zero, sub_zero, smul_zero, Fin.sum_univ_two,
    Matrix.cons_val_zero, Matrix.cons_val_one, conjTranspose_smul,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply,
    smul_eq_mul, Complex.star_def, Complex.conj_ofReal]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp [Matrix.mul_apply, decaimento, bombeio, conjTranspose_apply] <;>
    (ring_nf; try simp only [hsa2, hsb2]; try ring_nf)

/-- ★★★★ O ATRATOR DO DECAIMENTO E DO BOMBEIO: para `a, b ≥ 0` com `a + b > 0`, `σ` é
    estacionário de traço um se e somente se `σ = diag(a, b)/(a + b)` (o chão `false` com peso
    `a`, o excitado `true` com peso `b`, coerências nulas). -/
theorem o_atrator_do_decaimento_e_do_bombeio {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hab : 0 < a + b) (σ : Matrix Bool Bool ℂ) :
    (lind 0 (cortesDB a b) σ = 0 ∧ trace σ = 1) ↔
      σ = Matrix.diagonal (fun i => if i = false then ((a / (a + b) : ℝ) : ℂ)
        else ((b / (a + b) : ℝ) : ℂ)) := by
  obtain ⟨h00, h11, h01, h10⟩ := lind_DB_apply ha hb σ
  have habc : ((a + b : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hab.ne'
  have habc' : (a : ℂ) + b ≠ 0 := by exact_mod_cast habc
  have hab2 : -(((a : ℂ) + b) / 2) ≠ 0 := by
    intro h
    apply habc'
    linear_combination -2 * h
  constructor
  · rintro ⟨hst, htr⟩
    have e00 := congrFun (congrFun hst false) false
    have e01 := congrFun (congrFun hst false) true
    have e10 := congrFun (congrFun hst true) false
    rw [h00] at e00
    rw [h01] at e01
    rw [h10] at e10
    simp only [Matrix.zero_apply] at e00 e01 e10
    have q01 : σ false true = 0 := (mul_eq_zero.mp e01).resolve_left hab2
    have q10 : σ true false = 0 := (mul_eq_zero.mp e10).resolve_left hab2
    have htr' : σ true true + σ false false = 1 := by
      simpa [Matrix.trace, Fintype.sum_bool] using htr
    ext i j
    cases i <;> cases j <;> simp [Matrix.diagonal, q01, q10]
    · field_simp
      linear_combination (a : ℂ) * htr' - e00
    · field_simp
      linear_combination (b : ℂ) * htr' + e00
  · rintro rfl
    refine ⟨?_, ?_⟩
    · ext i j
      have hh := lind_DB_apply ha hb (Matrix.diagonal (fun i => if i = false
        then ((a / (a + b) : ℝ) : ℂ) else ((b / (a + b) : ℝ) : ℂ)))
      obtain ⟨g00, g11, g01, g10⟩ := hh
      cases i <;> cases j
      · rw [g00]; simp [Matrix.diagonal]; field_simp; ring
      · rw [g01]; simp [Matrix.diagonal]
      · rw [g10]; simp [Matrix.diagonal]
      · rw [g11]; simp [Matrix.diagonal]; field_simp; ring
    · simp [Matrix.trace, Matrix.diagonal]
      field_simp
      ring

/-- ★★★★ O DECAIMENTO LEVA SÓ AO CHÃO: sem bombeio (`b = 0`, `a > 0`), o único estacionário de
    traço um é o chão `Pz`. -/
theorem o_decaimento_leva_so_ao_chao {a : ℝ} (ha : 0 < a) (σ : Matrix Bool Bool ℂ) :
    (lind 0 (cortesDB a 0) σ = 0 ∧ trace σ = 1) ↔ σ = Pz := by
  rw [o_atrator_do_decaimento_e_do_bombeio ha.le le_rfl (by linarith)]
  have hP : Matrix.diagonal (fun i => if i = false then ((a / (a + 0) : ℝ) : ℂ)
      else ((0 / (a + 0) : ℝ) : ℂ)) = Pz := by
    ext i j
    cases i <;> cases j <;> simp [Matrix.diagonal, Pz, ha.ne']
  rw [hP]

/-- ★★★★ O DECAIMENTO COMPENSADO É A LUZ: para `a, b ≥ 0`, a luz `½·1` é estacionária do
    decaimento e do bombeio se e somente se `a = b`; e `a = b` se e somente se o balanço é nulo. -/
theorem o_decaimento_compensado_e_a_luz {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    ((lind 0 (cortesDB a b) umAbsoluto = 0) ↔ a = b) ∧
      (a = b ↔ balanco (cortesDB a b) = 0) := by
  have hbal := o_balanco_do_decaimento_e_do_bombeio ha hb
  have hsz : sz ≠ 0 := by
    intro h
    have := congrFun (congrFun h false) false
    simp [sz] at this
  have key : a = b ↔ balanco (cortesDB a b) = 0 := by
    unfold cortesDB
    rw [hbal, smul_eq_zero, Complex.ofReal_eq_zero, sub_eq_zero]
    exact ⟨Or.inl, fun h => h.resolve_right hsz⟩
  refine ⟨?_, key⟩
  rw [umAbsoluto, a_luz_e_estacionaria_sse_o_balanco_e_nulo 0 _ (by norm_num), ← key]

/-- ★★★★ O PREÇO IGUAL NOS DOIS SENTIDOS É A LUZ: com `√betatgl·σ⁻` e `√betatgl·σ⁺`
    (`betatgl > 0`), o único estacionário de traço um é a luz `½·1`. -/
theorem o_preco_igual_nos_dois_sentidos_e_a_luz (betatgl : ℝ) (hb : 0 < betatgl)
    (σ : Matrix Bool Bool ℂ) :
    (lind 0 (cortesDB betatgl betatgl) σ = 0 ∧ trace σ = 1) ↔ σ = umAbsoluto := by
  rw [o_atrator_do_decaimento_e_do_bombeio hb.le hb.le (by linarith)]
  have hU : Matrix.diagonal (fun i => if i = false then ((betatgl / (betatgl + betatgl) : ℝ) : ℂ)
      else ((betatgl / (betatgl + betatgl) : ℝ) : ℂ)) = umAbsoluto := by
    have h2 : betatgl / (betatgl + betatgl) = 1 / 2 := by field_simp; ring
    ext i j
    cases i <;> cases j <;> simp [Matrix.diagonal, umAbsoluto, h2]
  rw [hU]

/-! ## 4. A síntese -/

/-- ★★★★★ A PAREDE DO DECAIMENTO, EXATA, no psíon (matrizes de índice `Bool`, dois cortes).
    (1) Para dois cortes quaisquer: `c·1` (`c ≠ 0`) é estacionária ⇔ balanço nulo; com `Hᴴ = H`,
    a luz é estacionária e é o único estacionário de traço um ⇔ balanço nulo e sem esconderijo.
    (2) No decaimento e no bombeio: sem bombeio (`a > 0`) o único estacionário de traço um é o
    chão `Pz`; para `a, b ≥ 0` com `a + b > 0`, a luz é estacionária ⇔ `a = b`; com o preço
    `betatgl > 0` igual nos dois sentidos, o único estacionário de traço um é a luz. Os
    enunciados em toda dimensão finita são `a_luz_e_estacionaria_sse_o_balanco_e_nulo` e
    `a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo`. -/
theorem a_parede_do_decaimento_e_exata :
    (∀ (H : Matrix Bool Bool ℂ) (L : Fin 2 → Matrix Bool Bool ℂ) (c : ℂ), c ≠ 0 →
      (lind H L (c • 1) = 0 ↔ balanco L = 0)) ∧
    (∀ (H : Matrix Bool Bool ℂ), Hᴴ = H → ∀ (L : Fin 2 → Matrix Bool Bool ℂ),
      ((lind H L (luzDe Bool) = 0 ∧
          ∀ σ, lind H L σ = 0 → trace σ = 1 → σ = luzDe Bool) ↔
        (balanco L = 0 ∧ ∀ X, NoComutante H L X → ∃ c : ℂ, X = c • 1))) ∧
    (∀ a : ℝ, 0 < a → ∀ σ, (lind 0 (cortesDB a 0) σ = 0 ∧ trace σ = 1) ↔ σ = Pz) ∧
    (∀ a b : ℝ, 0 ≤ a → 0 ≤ b → 0 < a + b →
      ((lind 0 (cortesDB a b) umAbsoluto = 0) ↔ a = b)) ∧
    (∀ betatgl : ℝ, 0 < betatgl → ∀ σ,
      (lind 0 (cortesDB betatgl betatgl) σ = 0 ∧ trace σ = 1) ↔ σ = umAbsoluto) :=
  ⟨fun H L _ hc => a_luz_e_estacionaria_sse_o_balanco_e_nulo H L hc,
   fun H hH L => a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo H hH L,
   fun _ ha σ => o_decaimento_leva_so_ao_chao ha σ,
   fun _ _ ha hb _ => (o_decaimento_compensado_e_a_luz ha hb).1,
   fun b hb σ => o_preco_igual_nos_dois_sentidos_e_a_luz b hb σ⟩

end

end TGLExt.ALuzEOBalancoDosCortes
