import TGLExt.OAtratorSemEsconderijo

/-!
# O corte é autocontrole: `C² = C` e a perda controlada

Leitura [ONTO], palavras do operador (28/12/2026, «Luz: a contenção é a condição do poder»):

«`C = 1 − P_reflexo`, com `C² = C`. A idempotência é a forma algébrica do autocontrole: não reler
o que já foi lido. […] O corte poderia ser não-idempotente (reler e mudar de novo, e de novo), e
aí o semigrupo divergiria. `C² = C` é o que impede a leitura de virar ruído. O Lindblad com
`L = √betatgl · C` é perda controlada, não perda qualquer. […] A perda controlada é o mecanismo —
não o acidente — da convergência ao atrator.»

Esta pedra tipa a proposição 2 sobre o kernel selado (`OSemigrupoDeLindbladDaFronteira.geradorDe`,
`OGravitonEAImagemDaLeitura.leituraDe`, `fluxoDe`) e o atrator do PR 17
(`OAtratorSemEsconderijo`).

* ★★★ `a_perda_controlada_sse_o_corte_e_idempotente`: para `C` autoadjunto e `s ≠ 0`, o Lindblad
  do salto `L = s·C` é uma LEITURA COM TAXA (`geradorDe L ρ = κ·(leitura_C ρ − ρ)` com `κ ≠ 0`,
  para todo `ρ`) SE E SOMENTE SE `C² = C`. Com o corte idempotente, `κ = s²/2`; com
  `s = √betatgl`, `κ = betatgl/2`.
* ★ `o_autocontrole`: `leitura_C (leitura_C ρ) = leitura_C ρ` (reler não muda).
* ★★★ PAREDE da releitura, `sem_idempotencia_a_releitura_diverge_ou_apaga`: no corte escalar
  `C = c·1` a releitura é `ρ ↦ (c² + (1 − c)²)·ρ`; ela só não muda ao reler se `c² = c`
  (`o_corte_escalar_so_releu_sem_mudar_se_idempotente`), e sem idempotência o fator `≠ 1` faz o
  traço das releituras divergir (`c ∉ [0, 1]`) ou apagar-se (`0 < c < 1`).
* ★★ `o_lindblad_preserva_o_traco`: `tr(geradorDe L ρ) = 0` para TODO salto `L`, idempotente ou
  não. A correção ao texto: o que diverge sem idempotência é a releitura iterada (o semigrupo
  discreto); o semigrupo de Lindblad nunca diverge no traço.
* ★★★ `a_perda_controlada_converge_ao_atrator`: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, o
  transporte do salto `√betatgl·C` parte de `ρ`, resolve a equação mestra em todo tempo, é
  `leitura_C ρ + e^{−t·betatgl/2}·(ρ − leitura_C ρ)`, tende à leitura, e a leitura é estacionária.
* ★★ `a_perda_e_so_da_coerencia` e `o_outro_canto_fica`: os dois cantos `C ρ C` e
  `(1 − C) ρ (1 − C)` não se movem em tempo nenhum: a perda é só a coerência entre eles.

As duas leituras do psíon (o atrator único do PR 17) agora CONVERGEM:

* ★★★★ `as_duas_leituras_convergem_ao_um_absoluto`: com `betatgl > 0` e `tr ρ = 1`, o transporte
  explícito `fluxoDasDuas` do gerador `gerImp P_z + gerImp P_x` parte de `ρ`, resolve a equação
  mestra em todo tempo, tende a `½·1` em cada entrada, e `½·1` é o único estacionário de traço um.
  As coordenadas `σ_z`, `σ_x` decaem com `e^{−betatgl·t}` e a coordenada antissimétrica com
  `e^{−2·betatgl·t}`. Era a lacuna declarada de `OAtratorSemEsconderijo` («a convergência não é
  tipada»), aqui fechada no psíon.

O que NÃO está aqui: a unicidade da solução da equação mestra (o transporte é exibido e verificado,
como no kernel selado); a convergência em dimensão qualquer com muitos saltos (só um corte, ou as
duas leituras do psíon). `AFronteira` segue [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OCorteEAPerdaControlada

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OGravitonEAImagemDaLeitura
open TGLExt.AMaquinaEOGeradorImpresso TGLExt.OParLigadoEOSuperoperadorDeLeitura
open TGLExt.OAtratorSemEsconderijo

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ## 1. O corte e o seu Lindblad -/

/-- O SALTO DO CORTE: `L = √betatgl · C`. -/
noncomputable def saltoDoCorte (betatgl : ℝ) (C : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ((Real.sqrt betatgl : ℝ) : ℂ) • C

/-- O salto do corte é o salto de dois níveis do kernel, com `a = √betatgl` e `b = 0`. -/
theorem o_salto_do_corte_e_o_do_kernel (betatgl : ℝ) (C : Matrix ι ι ℂ) :
    saltoDoCorte betatgl C = saltoDe C (Real.sqrt betatgl) 0 := by
  simp [saltoDoCorte, saltoDe]

/-- Um corte autoadjunto com taxa real é autoadjunto. -/
theorem o_salto_real_e_autoadjunto (C : Matrix ι ι ℂ) (hH : Cᴴ = C) (s : ℝ) :
    ((s : ℂ) • C)ᴴ = (s : ℂ) • C := by
  simp [conjTranspose_smul, hH]

/-- O Lindblad do salto `s·C`, com `C` autoadjunto. -/
theorem o_gerador_do_corte (C : Matrix ι ι ℂ) (hH : Cᴴ = C) (s : ℝ) (ρ : Matrix ι ι ℂ) :
    geradorDe ((s : ℂ) • C) ρ
      = ((s ^ 2 : ℝ) : ℂ) • (C * ρ * C - (1 / 2 : ℂ) • (C * C * ρ + ρ * (C * C))) := by
  unfold geradorDe
  rw [o_salto_real_e_autoadjunto C hH s]
  simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  push_cast
  module

/-- A leitura menos o estado, para qualquer `C`. -/
theorem a_leitura_menos_o_estado (C ρ : Matrix ι ι ℂ) :
    leituraDe C ρ - ρ = (2 : ℂ) • (C * ρ * C) - (C * ρ + ρ * C) := by
  unfold leituraDe
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]
  module

/-- O corte autoadjunto nunca move a identidade. -/
theorem o_corte_nao_move_a_identidade (C : Matrix ι ι ℂ) (hH : Cᴴ = C) (s : ℝ) :
    geradorDe ((s : ℂ) • C) 1 = 0 := by
  rw [o_gerador_do_corte C hH s]
  simp only [Matrix.mul_one, Matrix.one_mul]
  module

/-- A leitura da identidade mede o defeito de idempotência: `leitura_C 1 − 1 = 2·(C² − C)`. -/
theorem a_leitura_da_identidade (C : Matrix ι ι ℂ) :
    leituraDe C 1 - 1 = (2 : ℂ) • (C * C - C) := by
  rw [a_leitura_menos_o_estado]
  simp only [Matrix.mul_one, Matrix.one_mul]
  module

/-- Com o corte idempotente, o Lindblad é a leitura com a taxa `s²/2`. -/
theorem o_gerador_do_corte_idempotente (C : Matrix ι ι ℂ) (hC : C * C = C) (hH : Cᴴ = C)
    (s : ℝ) (ρ : Matrix ι ι ℂ) :
    geradorDe ((s : ℂ) • C) ρ = ((s ^ 2 / 2 : ℝ) : ℂ) • (leituraDe C ρ - ρ) := by
  rw [o_gerador_do_corte C hH s, a_leitura_menos_o_estado, hC]
  push_cast
  module

/-- ★★★ A PERDA CONTROLADA É O CORTE IDEMPOTENTE: o Lindblad de `s·C` (`C` autoadjunto, `s ≠ 0`)
    é uma leitura com taxa não nula se e somente se `C² = C`. -/
theorem a_perda_controlada_sse_o_corte_e_idempotente (C : Matrix ι ι ℂ) (hH : Cᴴ = C)
    (s : ℝ) (hs : s ≠ 0) :
    (∃ κ : ℂ, κ ≠ 0 ∧ ∀ ρ, geradorDe ((s : ℂ) • C) ρ = κ • (leituraDe C ρ - ρ)) ↔
      C * C = C := by
  constructor
  · rintro ⟨κ, hκ, h⟩
    have h1 := h 1
    rw [o_corte_nao_move_a_identidade C hH s, a_leitura_da_identidade, smul_smul] at h1
    rcases smul_eq_zero.mp h1.symm with h3 | h3
    · exact absurd h3 (mul_ne_zero hκ two_ne_zero)
    · exact sub_eq_zero.mp h3
  · intro hCC
    refine ⟨((s ^ 2 / 2 : ℝ) : ℂ), ?_, fun ρ => o_gerador_do_corte_idempotente C hCC hH s ρ⟩
    have : s ^ 2 / 2 ≠ 0 := div_ne_zero (pow_ne_zero 2 hs) two_ne_zero
    exact_mod_cast this

/-- ★ O AUTOCONTROLE: reler o que já foi lido não muda nada. -/
theorem o_autocontrole (C : Matrix ι ι ℂ) (hC : C * C = C) (ρ : Matrix ι ι ℂ) :
    leituraDe C (leituraDe C ρ) = leituraDe C ρ :=
  a_leitura_pelos_cantos_e_idempotente C hC ρ

/-! ## 2. Parede: sem idempotência, a releitura diverge ou apaga -/

/-- A leitura do corte escalar `c·1` multiplica o estado por `c² + (1 − c)²`. -/
theorem a_leitura_do_corte_escalar (c : ℝ) (ρ : Matrix ι ι ℂ) :
    leituraDe ((c : ℂ) • (1 : Matrix ι ι ℂ)) ρ = ((c ^ 2 + (1 - c) ^ 2 : ℝ) : ℂ) • ρ := by
  unfold leituraDe
  have h : (1 : Matrix ι ι ℂ) - (c : ℂ) • 1 = ((1 - c : ℝ) : ℂ) • 1 := by
    push_cast
    rw [sub_smul, one_smul]
  rw [h]
  simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, smul_smul]
  push_cast
  module

/-- A releitura do corte escalar, `k` vezes. -/
theorem a_releitura_do_corte_escalar (c : ℝ) (ρ : Matrix ι ι ℂ) (k : ℕ) :
    (leituraDe ((c : ℂ) • (1 : Matrix ι ι ℂ)))^[k] ρ
      = (((c ^ 2 + (1 - c) ^ 2) ^ k : ℝ) : ℂ) • ρ := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, a_leitura_do_corte_escalar, smul_smul]
    congr 1
    push_cast
    ring

/-- O traço da releitura escalar: `(c² + (1 − c)²)ᵏ · tr ρ`. -/
theorem o_traco_da_releitura (c : ℝ) (ρ : Matrix ι ι ℂ) (k : ℕ) :
    trace ((leituraDe ((c : ℂ) • (1 : Matrix ι ι ℂ)))^[k] ρ)
      = (((c ^ 2 + (1 - c) ^ 2) ^ k : ℝ) : ℂ) * trace ρ := by
  rw [a_releitura_do_corte_escalar, Matrix.trace_smul, smul_eq_mul]

/-- O fator da releitura escalar é sempre positivo. -/
theorem o_fator_e_positivo (c : ℝ) : 0 < c ^ 2 + (1 - c) ^ 2 := by
  nlinarith [sq_nonneg (2 * c - 1)]

/-- ★★ O corte escalar só relê sem mudar se for idempotente. -/
theorem o_corte_escalar_so_releu_sem_mudar_se_idempotente [Nonempty ι] (c : ℝ) :
    (∀ ρ : Matrix ι ι ℂ, leituraDe ((c : ℂ) • 1) (leituraDe ((c : ℂ) • 1) ρ)
        = leituraDe ((c : ℂ) • 1) ρ) ↔ c * c = c := by
  constructor
  · intro h
    have h1 := h 1
    rw [a_leitura_do_corte_escalar, a_leitura_do_corte_escalar, smul_smul] at h1
    obtain ⟨i⟩ := ‹Nonempty ι›
    have h2 := congrFun (congrFun h1 i) i
    simp only [Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one] at h2
    have h3 : (c ^ 2 + (1 - c) ^ 2) * (c ^ 2 + (1 - c) ^ 2) = c ^ 2 + (1 - c) ^ 2 := by
      exact_mod_cast h2
    have h4 : c ^ 2 + (1 - c) ^ 2 = 1 :=
      mul_left_cancel₀ (o_fator_e_positivo c).ne' (h3.trans (mul_one _).symm)
    linear_combination h4 / 2
  · intro hc ρ
    have hC : ((c : ℂ) • (1 : Matrix ι ι ℂ)) * ((c : ℂ) • 1) = (c : ℂ) • 1 := by
      simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul]
      congr 1
      exact_mod_cast hc
    exact a_leitura_pelos_cantos_e_idempotente _ hC ρ

/-- ★★★ PAREDE: SEM IDEMPOTÊNCIA A RELEITURA DIVERGE OU APAGA. Com `c² ≠ c`, o fator das
    releituras é `≠ 1`: ou maior que um e as releituras explodem, ou menor que um e se apagam. -/
theorem sem_idempotencia_a_releitura_diverge_ou_apaga (c : ℝ) (hc : c * c ≠ c) :
    (1 < c ^ 2 + (1 - c) ^ 2 ∧
        Tendsto (fun k : ℕ => (c ^ 2 + (1 - c) ^ 2) ^ k) atTop atTop) ∨
      (c ^ 2 + (1 - c) ^ 2 < 1 ∧
        Tendsto (fun k : ℕ => (c ^ 2 + (1 - c) ^ 2) ^ k) atTop (𝓝 0)) := by
  have hq := o_fator_e_positivo c
  have hne : c ^ 2 + (1 - c) ^ 2 ≠ 1 := by
    intro h
    apply hc
    linear_combination h / 2
  rcases lt_or_gt_of_ne hne with h | h
  · exact Or.inr ⟨h, tendsto_pow_atTop_nhds_zero_of_lt_one hq.le h⟩
  · exact Or.inl ⟨h, tendsto_pow_atTop_atTop_of_one_lt h⟩

/-- ★★ O LINDBLAD PRESERVA O TRAÇO, idempotente ou não: o semigrupo contínuo não diverge no
    traço; o que diverge sem idempotência é a releitura iterada. -/
theorem o_lindblad_preserva_o_traco (L ρ : Matrix ι ι ℂ) : trace (geradorDe L ρ) = 0 := by
  unfold geradorDe
  rw [Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_add, Matrix.trace_mul_cycle L ρ Lᴴ,
    Matrix.trace_mul_comm ρ (Lᴴ * L), smul_eq_mul]
  ring

/-! ## 3. A perda controlada converge ao atrator -/

/-- ★★★ A PERDA CONTROLADA CONVERGE AO ATRATOR: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, o
    transporte do salto `√betatgl · C` parte de `ρ`, resolve a equação mestra em todo tempo, decai
    com `e^{−t·betatgl/2}`, tende à leitura, e a leitura é estacionária. -/
theorem a_perda_controlada_converge_ao_atrator (C : Matrix ι ι ℂ) (hC : C * C = C)
    (hH : Cᴴ = C) (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix ι ι ℂ) :
    fluxoDe C (Real.sqrt betatgl) 0 0 ρ = ρ ∧
      (∀ (t : ℝ) (p q : ι), HasDerivAt (fun s => fluxoDe C (Real.sqrt betatgl) 0 s ρ p q)
        (geradorDe (saltoDoCorte betatgl C) (fluxoDe C (Real.sqrt betatgl) 0 t ρ) p q) t) ∧
      (∀ t : ℝ, fluxoDe C (Real.sqrt betatgl) 0 t ρ
        = leituraDe C ρ + ((Real.exp (-(t * (betatgl / 2))) : ℝ) : ℂ) • (ρ - leituraDe C ρ)) ∧
      (∀ p q : ι, Tendsto (fun t => fluxoDe C (Real.sqrt betatgl) 0 t ρ p q) atTop
        (𝓝 (leituraDe C ρ p q))) ∧
      geradorDe (saltoDoCorte betatgl C) (leituraDe C ρ) = 0 := by
  have hab : Real.sqrt betatgl ≠ 0 := (Real.sqrt_pos.mpr hb).ne'
  refine ⟨o_fluxo_no_tempo_zero C _ 0 ρ, fun t p q => ?_, fun t => ?_,
    fun p q => o_fluxo_tende_a_leitura C _ 0 hab ρ p q, ?_⟩
  · rw [o_salto_do_corte_e_o_do_kernel]
    exact o_gerador_e_a_derivada_do_fluxo C hC hH _ 0 ρ t p q
  · simp only [fluxoDe, sub_zero, Real.sq_sqrt hb.le]
  · rw [o_salto_do_corte_e_o_do_kernel]
    exact (o_atrator_do_idempotente C hC hH _ 0 hab (leituraDe C ρ)).mpr
      (a_leitura_pelos_cantos_e_idempotente C hC ρ)

/-- ★★ A PERDA É SÓ DA COERÊNCIA: o canto `C ρ C` não se move em tempo nenhum. -/
theorem a_perda_e_so_da_coerencia (C : Matrix ι ι ℂ) (hC : C * C = C) (a b t : ℝ)
    (ρ : Matrix ι ι ℂ) : C * fluxoDe C a b t ρ * C = C * ρ * C := by
  rw [← o_canto_da_leitura C hC, a_leitura_do_fluxo C hC, o_canto_da_leitura C hC]

/-- ★★ O outro canto `(1 − C) ρ (1 − C)` também não se move. -/
theorem o_outro_canto_fica (C : Matrix ι ι ℂ) (hC : C * C = C) (a b t : ℝ)
    (ρ : Matrix ι ι ℂ) :
    (1 - C) * fluxoDe C a b t ρ * (1 - C) = (1 - C) * ρ * (1 - C) := by
  have hC' := TGLExt.AResolucaoDoPsibitEmH4.o_complemento_e_idempotente C hC
  rw [← o_canto_da_leitura (1 - C) hC' (fluxoDe C a b t ρ),
    a_leitura_nao_distingue_o_par_do_complemento, a_leitura_do_fluxo C hC,
    ← a_leitura_nao_distingue_o_par_do_complemento C ρ, o_canto_da_leitura (1 - C) hC']

/-! ## 4. As duas leituras do psíon convergem ao Um Absoluto -/

/-- `σ_z`. -/
noncomputable def sz : Matrix Bool Bool ℂ :=
  Matrix.of (fun i j => if i = j then (if i = false then 1 else -1) else 0)

/-- `σ_x`. -/
noncomputable def sx : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = j then 0 else 1)

/-- A parte antissimétrica `i·σ_y`. -/
noncomputable def sa : Matrix Bool Bool ℂ :=
  Matrix.of (fun i j => if i = j then 0 else (if i = false then 1 else -1))

/-- A coordenada `σ_z`. -/
noncomputable def cz (ρ : Matrix Bool Bool ℂ) : ℂ := (ρ false false - ρ true true) / 2

/-- A coordenada `σ_x`. -/
noncomputable def cx (ρ : Matrix Bool Bool ℂ) : ℂ := (ρ false true + ρ true false) / 2

/-- A coordenada antissimétrica. -/
noncomputable def ca (ρ : Matrix Bool Bool ℂ) : ℂ := (ρ false true - ρ true false) / 2

/-- Todo estado do psíon é a luz mais as três coordenadas. -/
theorem decomposicao (ρ : Matrix Bool Bool ℂ) :
    ρ = (trace ρ / 2) • (1 : Matrix Bool Bool ℂ) + cz ρ • sz + cx ρ • sx + ca ρ • sa := by
  ext i j
  cases i <;> cases j <;>
    simp [sz, sx, sa, cz, cx, ca, Matrix.trace, Fintype.sum_bool, Matrix.one_apply] <;> ring

/-- O gerador das duas leituras em coordenadas: `σ_z` e `σ_x` decaem com `betatgl`, a parte
    antissimétrica com `2·betatgl`. -/
theorem o_gerador_das_duas_leituras (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix Bool Bool ℂ) :
    gerImp Pz betatgl ρ + gerImp Px betatgl ρ
      = (-(betatgl : ℂ) * cz ρ) • sz + (-(betatgl : ℂ) * cx ρ) • sx
        + (-(2 * (betatgl : ℂ)) * ca ρ) • sa := by
  rw [o_gerador_impresso_e_a_leitura_com_a_taxa Pz Pz_idem Pz_herm betatgl hb,
    o_gerador_impresso_e_a_leitura_com_a_taxa Px Px_idem Px_herm betatgl hb]
  ext i j
  cases i <;> cases j <;>
    simp [leituraDe, Pz, Px, sz, sx, sa, cz, cx, ca, Matrix.mul_apply, Fintype.sum_bool,
      Matrix.one_apply] <;> ring

/-- O transporte explícito das duas leituras. -/
noncomputable def fluxoDasDuas (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) : Matrix Bool Bool ℂ :=
  (trace ρ / 2) • (1 : Matrix Bool Bool ℂ)
    + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • (cz ρ • sz + cx ρ • sx)
    + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) • (ca ρ • sa)

theorem fluxoDasDuas_apply (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) (i j : Bool) :
    fluxoDasDuas betatgl t ρ i j
      = trace ρ / 2 * (1 : Matrix Bool Bool ℂ) i j
        + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * (cz ρ * sz i j + cx ρ * sx i j)
        + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) * (ca ρ * sa i j) := by
  simp only [fluxoDasDuas, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]

theorem fluxoDasDuas_zero (betatgl : ℝ) (ρ : Matrix Bool Bool ℂ) : fluxoDasDuas betatgl 0 ρ = ρ := by
  ext i j
  cases i <;> cases j <;>
    simp [fluxoDasDuas, sz, sx, sa, cz, cx, ca, Matrix.trace, Fintype.sum_bool,
      Matrix.one_apply] <;> ring

theorem cz_fluxo (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) :
    cz (fluxoDasDuas betatgl t ρ) = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * cz ρ := by
  simp only [cz, fluxoDasDuas_apply]
  simp [sz, sx, sa, Matrix.one_apply] <;> ring

theorem cx_fluxo (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) :
    cx (fluxoDasDuas betatgl t ρ) = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * cx ρ := by
  simp only [cx, fluxoDasDuas_apply]
  simp [sz, sx, sa, Matrix.one_apply] <;> ring

theorem ca_fluxo (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) :
    ca (fluxoDasDuas betatgl t ρ) = ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) * ca ρ := by
  simp only [ca, fluxoDasDuas_apply]
  simp [sz, sx, sa, Matrix.one_apply] <;> ring

/-- A derivada do decaimento exponencial. -/
theorem deriv_exp_neg (c t : ℝ) :
    HasDerivAt (fun s : ℝ => ((Real.exp (-(c * s)) : ℝ) : ℂ))
      (((Real.exp (-(c * t)) * -c : ℝ)) : ℂ) t := by
  have h0 : HasDerivAt (fun s : ℝ => -(c * s)) (-c) t := by
    have h := HasDerivAt.neg (HasDerivAt.const_mul c (hasDerivAt_id t))
    simp only [mul_one] at h
    exact h
  exact h0.exp.ofReal_comp

/-- O decaimento exponencial tende a zero. -/
theorem tende_exp (c : ℝ) (hc : 0 < c) :
    Tendsto (fun s : ℝ => ((Real.exp (-(c * s)) : ℝ) : ℂ)) atTop (𝓝 0) := by
  have h1 : Tendsto (fun s : ℝ => Real.exp (-(c * s))) atTop (𝓝 0) := by
    have h := Real.tendsto_exp_atBot.comp
      (tendsto_neg_atTop_atBot.comp (Tendsto.const_mul_atTop hc tendsto_id))
    exact h
  have h2 := (Complex.continuous_ofReal.tendsto 0).comp h1
  rw [Complex.ofReal_zero] at h2
  exact h2

/-- ★★ O transporte das duas leituras resolve a equação mestra em todo tempo. -/
theorem o_fluxo_das_duas_resolve (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix Bool Bool ℂ)
    (t : ℝ) (i j : Bool) :
    HasDerivAt (fun s => fluxoDasDuas betatgl s ρ i j)
      ((gerImp Pz betatgl (fluxoDasDuas betatgl t ρ)
        + gerImp Px betatgl (fluxoDasDuas betatgl t ρ)) i j) t := by
  have e1 := deriv_exp_neg betatgl t
  have e2 := deriv_exp_neg (2 * betatgl) t
  have hd := ((e1.mul_const (cz ρ * sz i j + cx ρ * sx i j)).const_add
      (trace ρ / 2 * (1 : Matrix Bool Bool ℂ) i j)).add (e2.mul_const (ca ρ * sa i j))
  have hf : (fun s => fluxoDasDuas betatgl s ρ i j) = fun s =>
      trace ρ / 2 * (1 : Matrix Bool Bool ℂ) i j
        + ((Real.exp (-(betatgl * s)) : ℝ) : ℂ) * (cz ρ * sz i j + cx ρ * sx i j)
        + ((Real.exp (-(2 * betatgl * s)) : ℝ) : ℂ) * (ca ρ * sa i j) := by
    funext s
    exact fluxoDasDuas_apply betatgl s ρ i j
  rw [hf]
  convert hd using 1
  rw [o_gerador_das_duas_leituras betatgl hb, cz_fluxo, cx_fluxo, ca_fluxo]
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  push_cast
  ring

/-- ★★ O transporte das duas leituras tende à luz `(tr ρ / 2)·1`. -/
theorem as_duas_leituras_tendem_a_luz (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix Bool Bool ℂ)
    (i j : Bool) :
    Tendsto (fun t => fluxoDasDuas betatgl t ρ i j) atTop
      (𝓝 (((trace ρ / 2) • (1 : Matrix Bool Bool ℂ)) i j)) := by
  have h1 := tende_exp betatgl hb
  have h2 := tende_exp (2 * betatgl) (by linarith)
  have h := ((h1.mul_const (cz ρ * sz i j + cx ρ * sx i j)).const_add
      (trace ρ / 2 * (1 : Matrix Bool Bool ℂ) i j)).add (h2.mul_const (ca ρ * sa i j))
  simp only [zero_mul, add_zero] at h
  rw [Matrix.smul_apply, smul_eq_mul]
  exact Tendsto.congr (fun s => (fluxoDasDuas_apply betatgl s ρ i j).symm) h

/-- ★★★★ AS DUAS LEITURAS CONVERGEM AO UM ABSOLUTO: com `betatgl > 0` e `tr ρ = 1`, o transporte
    das duas leituras parte de `ρ`, resolve a equação mestra em todo tempo, tende a `½·1`, e
    `½·1` é o único estacionário de traço um. -/
theorem as_duas_leituras_convergem_ao_um_absoluto (betatgl : ℝ) (hb : 0 < betatgl)
    (ρ : Matrix Bool Bool ℂ) (hρ : trace ρ = 1) :
    fluxoDasDuas betatgl 0 ρ = ρ ∧
      (∀ (t : ℝ) (i j : Bool), HasDerivAt (fun s => fluxoDasDuas betatgl s ρ i j)
        ((gerImp Pz betatgl (fluxoDasDuas betatgl t ρ)
          + gerImp Px betatgl (fluxoDasDuas betatgl t ρ)) i j) t) ∧
      (∀ i j : Bool, Tendsto (fun t => fluxoDasDuas betatgl t ρ i j) atTop
        (𝓝 (umAbsoluto i j))) ∧
      (∀ σ : Matrix Bool Bool ℂ, gerImp Pz betatgl σ + gerImp Px betatgl σ = 0 →
        trace σ = 1 → σ = umAbsoluto) := by
  refine ⟨fluxoDasDuas_zero betatgl ρ,
    fun t i j => o_fluxo_das_duas_resolve betatgl hb.le ρ t i j, fun i j => ?_,
    fun σ hσ hσt => o_um_absoluto_do_psion betatgl hb σ hσ hσt⟩
  have h := as_duas_leituras_tendem_a_luz betatgl hb ρ i j
  rw [hρ] at h
  exact h

end TGLExt.OCorteEAPerdaControlada
