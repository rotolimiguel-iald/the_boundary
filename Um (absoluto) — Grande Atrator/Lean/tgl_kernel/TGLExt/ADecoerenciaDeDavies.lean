import TGLExt.OsSaltosNaoAutoadjuntos
import TGLExt.OsMultiplicadoresDeLegendre

/-!
# A decoerência de Davies: os saltos de Lindblad levam ao Gibbs, e os multiplicadores saem das taxas

Leitura [ONTO]: assim que o estado decoere e os operadores de Lindblad atuam, a incidência da
decoerência gera os multiplicadores positivos.
Leitura [INPUT]: o banho é dado por taxas `w x y ≥ 0` de transição de `x` para `y` numa base finita
de configurações; cada transição é um salto de Lindblad `√(w x y)·|y⟩⟨x|` (`salto`), e o
Hamiltoniano é diagonal nessa base (`hamiltoniano e`). É o gerador de Davies de espectro simples.
O gerador `lind`, a equação mestra `Solucao`, `SemEsconderijo`, o balanço dos saltos e a
convergência de Frigerio são os do kernel (`OAtratorSemEsconderijo`, `ABaseDaConvergencia`,
`OConvergenciaDeFrigerio`, `OsSaltosNaoAutoadjuntos`); nada disso é refeito aqui.

**1. O gerador, entrada a entrada.** ★★★ `a_entrada_do_gerador_de_davies`: para todo estado `ρ`,
`(lind ρ)_{pq} = −i(e_p − e_q)ρ_{pq} + [p = q]·Σₓ w x p·ρ_{xx} − ½(saída p + saída q)·ρ_{pq}`.

* ★★★ `a_decoerencia_apaga_as_coerencias`: fora da diagonal (`p ≠ q`) o gerador só multiplica a
  coerência: ela gira com `e_p − e_q` e decai com a taxa `½(saída p + saída q)`.
* ★★★ `as_populacoes_seguem_a_equacao_de_pauli`: na diagonal, as populações seguem a equação
  mestra clássica `ṗ_p = Σₓ w x p·p_x − saída p·p_p`.

**2. O balanço detalhado faz do Gibbs o atrator.**

* ★★★★ `o_gibbs_e_estacionario`: com `w x y·π_x = w y x·π_y` (balanço detalhado, a condição KMS do
  banho), o estado diagonal `π` é estacionário.
* ★★★ `sem_esconderijo_com_todas_as_transicoes`: com toda transição aberta (`w x y > 0` para
  `x ≠ y`), não há esconderijo.
* ★★★★★ `a_decoerencia_vai_ao_estado_de_balanco`: com toda transição aberta, balanço detalhado e `π`
  fiel de soma um, TODA solução da equação mestra tende a `tr σ(0)·π` (Frigerio–Spohn do kernel).
  As coerências vão a zero (`as_coerencias_morrem`).

**3. Os multiplicadores saem das taxas.** Com `π = gibbs H μ` (o estado de Gibbs de cargas `Hₖ` e
multiplicadores `μₖ`, de `OsMultiplicadoresDeLegendre`):

* ★★★ `o_balanco_do_gibbs`: o balanço com o Gibbs é `w x y·e^{−μ·H(x)} = w y x·e^{−μ·H(y)}`;
* ★★★★ `os_multiplicadores_sao_o_logaritmo_da_razao_das_taxas`: em toda transição aberta (o
  balanço abre então a volta), `Σₖ μₖ·(Hₖ(y) − Hₖ(x)) = log(w y x / w x y)`. Os multiplicadores são lidos nas taxas dos
  saltos: são o logaritmo da razão entre descer e subir;
* ★★★★ `taxasKMS` e `todo_gibbs_e_o_fim_de_uma_decoerencia`: para todas as cargas e todos os
  multiplicadores, as taxas `w x y = e^{(μ·H(x) − μ·H(y))/2}` abrem toda transição, cumprem o
  balanço com `gibbs H μ`, e a decoerência leva TODO estado ao Gibbs de multiplicadores `μ`.
* ★★★ `betatgl_e_o_relogio_da_decoerencia`: multiplicar todas as taxas por `betatgl > 0` não muda
  o balanço nem o atrator, e multiplica por `betatgl` a taxa de morte de cada coerência. O
  acoplamento dá o relógio da decoerência; os multiplicadores são as razões das taxas.

**4. Parede: a decoerência que não distingue subir de descer não gera multiplicadores.**

* ★★★★ `com_balanco_nulo_o_atrator_e_uniforme`: se o balanço dos saltos `Σ(LLᴴ − LᴴL)` é nulo (em
  particular com saltos autoadjuntos, como o salto `√betatgl·√K` da fronteira), com toda transição
  aberta e balanço detalhado com `π`, então `π` é o estado uniforme: o Gibbs de multiplicador zero.
  Multiplicadores não nulos pedem um banho que suba e desça com taxas diferentes.

Dimensão finita. `AFronteira` não é tocada aqui. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ADecoerenciaDeDavies

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.OConvergenciaDeFrigerio TGLExt.OsSaltosNaoAutoadjuntos
open TGLExt.OsMultiplicadoresDeLegendre
open scoped ComplexOrder

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ## 0. O banho de Davies -/

/-- O salto de `x` para `y` com taxa `w x y`: `√(w x y)·|y⟩⟨x|`. -/
noncomputable def salto (w : ι → ι → ℝ) (x y : ι) : Matrix ι ι ℂ :=
  ((Real.sqrt (w x y) : ℝ) : ℂ) • Matrix.single y x (1 : ℂ)

/-- Os saltos de todas as transições, indexados por `Fin` (a forma de `lind`). -/
noncomputable def saltos (w : ι → ι → ℝ) : Fin (Fintype.card (ι × ι)) → Matrix ι ι ℂ :=
  fun k => salto w ((Fintype.equivFin (ι × ι)).symm k).1 ((Fintype.equivFin (ι × ι)).symm k).2

/-- O Hamiltoniano diagonal das energias `e`. -/
noncomputable def hamiltoniano (e : ι → ℝ) : Matrix ι ι ℂ := Matrix.diagonal fun x => (e x : ℂ)

/-- O estado diagonal de pesos `π`. -/
noncomputable def estadoDiagonal (π : ι → ℝ) : Matrix ι ι ℂ := Matrix.diagonal fun x => (π x : ℂ)

/-- A taxa de saída da configuração `p`. -/
def saida (w : ι → ι → ℝ) (p : ι) : ℝ := ∑ y, w p y

/-- A taxa de entrada na configuração `p` vinda do estado de pesos `π`. -/
def entrada (w : ι → ι → ℝ) (π : ι → ℝ) (p : ι) : ℝ := ∑ x, w x p * π x

/-- Balanço detalhado (a condição KMS do banho) com respeito aos pesos `π`. -/
def BalancoDetalhado (w : ι → ι → ℝ) (π : ι → ℝ) : Prop := ∀ x y, w x y * π x = w y x * π y

/-- Toda transição aberta: `w x y > 0` sempre que `x ≠ y`. -/
def TodasAbertas (w : ι → ι → ℝ) : Prop := ∀ x y, x ≠ y → 0 < w x y

/-! ## 1. O gerador, entrada a entrada -/

/-- O gerador de um salto, como matriz. -/
theorem o_gerador_de_um_salto (w : ι → ι → ℝ) (hw : ∀ x y, 0 ≤ w x y) (x y : ι)
    (ρ : Matrix ι ι ℂ) :
    geradorDe (salto w x y) ρ = ((w x y : ℝ) : ℂ) •
      (Matrix.single y y (ρ x x) - (1 / 2 : ℂ) •
        (Matrix.single x x (1 : ℂ) * ρ + ρ * Matrix.single x x (1 : ℂ))) := by
  have hc : ((Real.sqrt (w x y) : ℝ) : ℂ) * ((Real.sqrt (w x y) : ℝ) : ℂ) = ((w x y : ℝ) : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (hw x y)]
  have hstar : star ((Real.sqrt (w x y) : ℝ) : ℂ) = ((Real.sqrt (w x y) : ℝ) : ℂ) :=
    Complex.conj_ofReal _
  unfold geradorDe salto
  simp only [conjTranspose_smul, conjTranspose_single, star_one, hstar, Matrix.smul_mul,
    Matrix.mul_smul, smul_smul, single_mul_mul_single, single_mul_single_same, one_mul, mul_one, hc]
  module

/-- A entrada do gerador de um salto. -/
theorem entrada_do_gerador_de_um_salto (w : ι → ι → ℝ) (hw : ∀ x y, 0 ≤ w x y) (x y : ι)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    geradorDe (salto w x y) ρ p q = ((w x y : ℝ) : ℂ) *
      ((if y = p ∧ y = q then ρ x x else 0) -
        (1 / 2 : ℂ) * ((if x = p then ρ x q else 0) + (if x = q then ρ p x else 0))) := by
  rw [o_gerador_de_um_salto w hw]
  simp only [Matrix.smul_apply, Matrix.sub_apply, Matrix.add_apply, smul_eq_mul, single_apply]
  congr 2
  congr 2
  · by_cases hxp : x = p
    · subst hxp
      simp
    · rw [single_mul_apply_of_ne _ _ _ _ _ (Ne.symm hxp)]
      simp [hxp]
  · by_cases hxq : x = q
    · subst hxq
      simp
    · rw [mul_single_apply_of_ne _ _ _ _ _ (Ne.symm hxq)]
      simp [hxq]

/-- A soma sobre os saltos indexados é a soma sobre os pares `(x, y)`. -/
theorem soma_dos_saltos (f : Matrix ι ι ℂ → ℂ) (w : ι → ι → ℝ) :
    ∑ k, f (saltos w k) = ∑ x, ∑ y, f (salto w x y) := by
  rw [← Fintype.sum_prod_type']
  exact (Fintype.equivFin (ι × ι)).symm.sum_comp (fun z => f (salto w z.1 z.2))

/-- ★★★ A ENTRADA DO GERADOR DE DAVIES. -/
theorem a_entrada_do_gerador_de_davies (e : ι → ℝ) (w : ι → ι → ℝ) (hw : ∀ x y, 0 ≤ w x y)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    lind (hamiltoniano e) (saltos w) ρ p q =
      (-Complex.I) * (((e p : ℝ) : ℂ) - ((e q : ℝ) : ℂ)) * ρ p q +
      (if p = q then ∑ x, ((w x p : ℝ) : ℂ) * ρ x x else 0) -
      (1 / 2 : ℂ) * (((saida w p : ℝ) : ℂ) + ((saida w q : ℝ) : ℂ)) * ρ p q := by
  unfold lind
  rw [Matrix.add_apply, Matrix.sum_apply]
  have hsum := soma_dos_saltos (fun L => geradorDe L ρ p q) w
  rw [hsum]
  simp_rw [entrada_do_gerador_de_um_salto w hw]
  have hH : (((-Complex.I) • (hamiltoniano e * ρ - ρ * hamiltoniano e) : Matrix ι ι ℂ) p q) =
      (-Complex.I) * (((e p : ℝ) : ℂ) - ((e q : ℝ) : ℂ)) * ρ p q := by
    rw [Matrix.smul_apply, Matrix.sub_apply]
    simp only [hamiltoniano, Matrix.diagonal_mul, Matrix.mul_diagonal, smul_eq_mul]
    ring
  rw [hH]
  -- as três somas
  have h1 : ∑ x, ∑ y, ((w x y : ℝ) : ℂ) * (if y = p ∧ y = q then ρ x x else 0) =
      if p = q then ∑ x, ((w x p : ℝ) : ℂ) * ρ x x else 0 := by
    by_cases hpq : p = q
    · subst hpq
      simp only [and_self, if_true, mul_ite, mul_zero]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Finset.sum_ite_eq' Finset.univ p]
      simp
    · rw [if_neg hpq]
      refine Finset.sum_eq_zero fun x _ => Finset.sum_eq_zero fun y _ => ?_
      have : ¬ (y = p ∧ y = q) := fun h => hpq (h.1.symm.trans h.2)
      simp [this]
  have h2 : ∑ x, ∑ y, ((w x y : ℝ) : ℂ) * (if x = p then ρ x q else 0) =
      ((saida w p : ℝ) : ℂ) * ρ p q := by
    simp only [mul_ite, mul_zero]
    rw [Finset.sum_comm]
    simp only [Finset.sum_ite_eq' Finset.univ p, Finset.mem_univ, if_true]
    unfold saida
    push_cast
    rw [Finset.sum_mul]
  have h3 : ∑ x, ∑ y, ((w x y : ℝ) : ℂ) * (if x = q then ρ p x else 0) =
      ((saida w q : ℝ) : ℂ) * ρ p q := by
    simp only [mul_ite, mul_zero]
    rw [Finset.sum_comm]
    simp only [Finset.sum_ite_eq' Finset.univ q, Finset.mem_univ, if_true]
    unfold saida
    push_cast
    rw [Finset.sum_mul]
  have hsplit : ∀ x y, ((w x y : ℝ) : ℂ) * ((if y = p ∧ y = q then ρ x x else 0) -
      (1 / 2 : ℂ) * ((if x = p then ρ x q else 0) + (if x = q then ρ p x else 0))) =
      ((w x y : ℝ) : ℂ) * (if y = p ∧ y = q then ρ x x else 0) -
      (1 / 2 : ℂ) * (((w x y : ℝ) : ℂ) * (if x = p then ρ x q else 0) +
        ((w x y : ℝ) : ℂ) * (if x = q then ρ p x else 0)) := fun x y => by ring
  simp_rw [hsplit, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_add_distrib]
  rw [h1, h2, h3]
  ring

/-- ★★★ A DECOERÊNCIA APAGA AS COERÊNCIAS: fora da diagonal o gerador só multiplica a coerência
`ρ_{pq}`; ela gira com `e_p − e_q` e decai com a taxa `½(saída p + saída q)`. -/
theorem a_decoerencia_apaga_as_coerencias (e : ι → ℝ) (w : ι → ι → ℝ) (hw : ∀ x y, 0 ≤ w x y)
    (ρ : Matrix ι ι ℂ) {p q : ι} (hpq : p ≠ q) :
    lind (hamiltoniano e) (saltos w) ρ p q =
      ((-Complex.I) * (((e p : ℝ) : ℂ) - ((e q : ℝ) : ℂ)) -
        (1 / 2 : ℂ) * (((saida w p : ℝ) : ℂ) + ((saida w q : ℝ) : ℂ))) * ρ p q := by
  rw [a_entrada_do_gerador_de_davies e w hw, if_neg hpq]
  ring

/-- ★★★ AS POPULAÇÕES SEGUEM A EQUAÇÃO DE PAULI: `ṗ_p = Σₓ w x p·p_x − saída p·p_p`. -/
theorem as_populacoes_seguem_a_equacao_de_pauli (e : ι → ℝ) (w : ι → ι → ℝ)
    (hw : ∀ x y, 0 ≤ w x y) (ρ : Matrix ι ι ℂ) (p : ι) :
    lind (hamiltoniano e) (saltos w) ρ p p =
      ∑ x, ((w x p : ℝ) : ℂ) * ρ x x - ((saida w p : ℝ) : ℂ) * ρ p p := by
  rw [a_entrada_do_gerador_de_davies e w hw, if_pos rfl]
  ring

/-! ## 2. O balanço detalhado faz do estado de balanço o atrator -/

/-- ★★★★ O ESTADO DE BALANÇO É ESTACIONÁRIO: com balanço detalhado, `lind π = 0`. -/
theorem o_gibbs_e_estacionario (e : ι → ℝ) (w : ι → ι → ℝ) (hw : ∀ x y, 0 ≤ w x y)
    (π : ι → ℝ) (hb : BalancoDetalhado w π) :
    lind (hamiltoniano e) (saltos w) (estadoDiagonal π) = 0 := by
  ext p q
  rw [Matrix.zero_apply]
  by_cases hpq : p = q
  · subst hpq
    rw [as_populacoes_seguem_a_equacao_de_pauli e w hw]
    simp only [estadoDiagonal, Matrix.diagonal_apply_eq]
    unfold saida
    push_cast
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_eq_zero fun x _ => ?_
    have h := hb x p
    have h' : ((w x p : ℝ) : ℂ) * ((π x : ℝ) : ℂ) = ((w p x : ℝ) : ℂ) * ((π p : ℝ) : ℂ) := by
      exact_mod_cast h
    rw [h', sub_self]
  · rw [a_decoerencia_apaga_as_coerencias e w hw _ hpq]
    simp [estadoDiagonal, Matrix.diagonal_apply_ne _ hpq]

/-- Um salto de uma transição aberta é um múltiplo não nulo da unidade de matriz. -/
theorem o_salto_aberto (w : ι → ι → ℝ) {x y : ι} (hxy : 0 < w x y) :
    ((Real.sqrt (w x y) : ℝ) : ℂ) ≠ 0 := by
  rw [Complex.ofReal_ne_zero]
  exact (Real.sqrt_pos.mpr hxy).ne'

/-- ★★★ Com toda transição aberta não há esconderijo. -/
theorem sem_esconderijo_com_todas_as_transicoes (e : ι → ℝ) (w : ι → ι → ℝ)
    (hw : TodasAbertas w) : SemEsconderijo (hamiltoniano e) (saltos w) := by
  intro X hX
  have hcomm : Pairwise fun i j => Commute (Matrix.single i j (1 : ℂ)) X := by
    intro i j hij
    -- o salto de `j` para `i` é `√(w j i)·|i⟩⟨j|`
    have hk := (hX.2 (Fintype.equivFin (ι × ι) (j, i))).1
    simp only [saltos, Equiv.symm_apply_apply, salto, Matrix.mul_smul, Matrix.smul_mul] at hk
    have hne := o_salto_aberto w (hw j i (Ne.symm hij))
    exact (smul_right_injective _ hne hk).symm
  obtain ⟨r, hr⟩ := Matrix.mem_range_scalar_of_commute_single hcomm
  refine ⟨r, ?_⟩
  rw [← hr]
  ext a b
  by_cases hab : a = b
  · subst hab
    simp
  · simp [hab]

theorem o_hamiltoniano_e_autoadjunto (e : ι → ℝ) : (hamiltoniano e)ᴴ = hamiltoniano e := by
  unfold hamiltoniano
  rw [Matrix.diagonal_conjTranspose]
  congr 1
  funext x
  simp

theorem o_estado_diagonal_e_fiel (π : ι → ℝ) (hπ : ∀ x, 0 < π x) :
    (estadoDiagonal π).PosDef := by
  unfold estadoDiagonal
  rw [Matrix.posDef_diagonal_iff]
  intro x
  exact Complex.zero_lt_real.mpr (hπ x)

theorem o_traco_do_estado_diagonal (π : ι → ℝ) (hs : ∑ x, π x = 1) :
    trace (estadoDiagonal π) = 1 := by
  unfold estadoDiagonal
  rw [Matrix.trace_diagonal]
  exact_mod_cast hs

/-- ★★★★★ A DECOERÊNCIA VAI AO ESTADO DE BALANÇO: com toda transição aberta, balanço detalhado e
`π` fiel de soma um, toda solução da equação mestra tende a `tr σ(0)·π`, entrada a entrada. -/
theorem a_decoerencia_vai_ao_estado_de_balanco (e : ι → ℝ) (w : ι → ι → ℝ)
    (hw0 : ∀ x y, 0 ≤ w x y) (hw : TodasAbertas w) (π : ι → ℝ) (hπ : ∀ x, 0 < π x)
    (hs : ∑ x, π x = 1) (hb : BalancoDetalhado w π) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao (hamiltoniano e) (saltos w) σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • estadoDiagonal π) p q)) :=
  frigerio_spohn (hamiltoniano e) (o_hamiltoniano_e_autoadjunto e) (saltos w)
    (sem_esconderijo_com_todas_as_transicoes e w hw) (estadoDiagonal π)
    (o_estado_diagonal_e_fiel π hπ) (o_traco_do_estado_diagonal π hs)
    (o_gibbs_e_estacionario e w hw0 π hb) σ hσ p q

/-- ★★★★ AS COERÊNCIAS MORREM: nas mesmas hipóteses, toda coerência `σ_{pq}(t)`, `p ≠ q`, vai a
zero, e cada população vai a `tr σ(0)·π_p`. -/
theorem as_coerencias_morrem (e : ι → ℝ) (w : ι → ι → ℝ)
    (hw0 : ∀ x y, 0 ≤ w x y) (hw : TodasAbertas w) (π : ι → ℝ) (hπ : ∀ x, 0 < π x)
    (hs : ∑ x, π x = 1) (hb : BalancoDetalhado w π) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao (hamiltoniano e) (saltos w) σ) :
    (∀ p q, p ≠ q → Tendsto (fun t => σ t p q) atTop (𝓝 0)) ∧
    (∀ p, Tendsto (fun t => σ t p p) atTop (𝓝 (trace (σ 0) * ((π p : ℝ) : ℂ)))) := by
  constructor
  · intro p q hpq
    have h := a_decoerencia_vai_ao_estado_de_balanco e w hw0 hw π hπ hs hb σ hσ p q
    simpa [estadoDiagonal, Matrix.diagonal_apply_ne _ hpq] using h
  · intro p
    have h := a_decoerencia_vai_ao_estado_de_balanco e w hw0 hw π hπ hs hb σ hσ p p
    simpa [estadoDiagonal] using h

/-! ## 3. Os multiplicadores saem das taxas -/

section Multiplicadores

variable {κ : Type*} [Fintype κ]

/-- ★★★ O balanço com o Gibbs: a partição se cancela. -/
theorem o_balanco_do_gibbs [Nonempty ι] (w : ι → ι → ℝ) (H : κ → ι → ℝ) (μ : κ → ℝ) :
    BalancoDetalhado w (gibbs H μ) ↔
      ∀ x y, w x y * OsMultiplicadoresDeLegendre.peso H μ x =
        w y x * OsMultiplicadoresDeLegendre.peso H μ y := by
  have hZ := (particao_pos H μ).ne'
  unfold BalancoDetalhado gibbs
  refine forall₂_congr fun x y => ?_
  constructor
  · intro h
    have := congrArg (· * particao H μ) h
    field_simp at this
    linarith
  · intro h
    rw [← mul_div_assoc, ← mul_div_assoc, h]

/-- ★★★★ OS MULTIPLICADORES SÃO O LOGARITMO DA RAZÃO DAS TAXAS: em toda transição aberta (o
balanço abre então a volta), `Σₖ μₖ·(Hₖ(y) − Hₖ(x)) = log(w y x / w x y)`. -/
theorem os_multiplicadores_sao_o_logaritmo_da_razao_das_taxas [Nonempty ι] (w : ι → ι → ℝ)
    (H : κ → ι → ℝ) (μ : κ → ℝ) (hb : BalancoDetalhado w (gibbs H μ)) {x y : ι}
    (hxy : 0 < w x y) :
    ∑ k, μ k * (H k y - H k x) = Real.log (w y x / w x y) := by
  have h := ((o_balanco_do_gibbs w H μ).mp hb) x y
  unfold OsMultiplicadoresDeLegendre.peso at h
  have hdiff : ∑ k, μ k * (H k y - H k x) = expoente H μ y - expoente H μ x := by
    unfold expoente
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  rw [hdiff]
  have hratio : w y x / w x y = Real.exp (expoente H μ y - expoente H μ x) := by
    rw [div_eq_iff hxy.ne', Real.exp_sub]
    have hey := Real.exp_pos (expoente H μ y)
    have hex : Real.exp (-(expoente H μ x)) = (Real.exp (expoente H μ x))⁻¹ := Real.exp_neg _
    have hey' : Real.exp (-(expoente H μ y)) = (Real.exp (expoente H μ y))⁻¹ := Real.exp_neg _
    rw [hex, hey'] at h
    field_simp at h ⊢
    linarith
  rw [hratio, Real.log_exp]

/-- As taxas KMS de cargas `H` e multiplicadores `μ`: `w x y = e^{(μ·H(x) − μ·H(y))/2}`. -/
noncomputable def taxasKMS (H : κ → ι → ℝ) (μ : κ → ℝ) (x y : ι) : ℝ :=
  Real.exp ((expoente H μ x - expoente H μ y) / 2)

theorem as_taxas_KMS_sao_positivas (H : κ → ι → ℝ) (μ : κ → ℝ) (x y : ι) :
    0 < taxasKMS H μ x y := Real.exp_pos _

/-- As taxas KMS cumprem o balanço com o Gibbs. -/
theorem as_taxas_KMS_cumprem_o_balanco [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) :
    BalancoDetalhado (taxasKMS H μ) (gibbs H μ) := by
  rw [o_balanco_do_gibbs]
  intro x y
  unfold taxasKMS OsMultiplicadoresDeLegendre.peso
  rw [← Real.exp_add, ← Real.exp_add]
  congr 1
  ring

/-- ★★★★ TODO GIBBS É O FIM DE UMA DECOERÊNCIA: para todas as cargas e todos os multiplicadores,
a decoerência de Davies com as taxas KMS leva toda solução ao Gibbs de multiplicadores `μ`. -/
theorem todo_gibbs_e_o_fim_de_uma_decoerencia [Nonempty ι] (e : ι → ℝ) (H : κ → ι → ℝ)
    (μ : κ → ℝ) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao (hamiltoniano e) (saltos (taxasKMS H μ)) σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 ((trace (σ 0) • estadoDiagonal (gibbs H μ)) p q)) :=
  a_decoerencia_vai_ao_estado_de_balanco e (taxasKMS H μ)
    (fun x y => (as_taxas_KMS_sao_positivas H μ x y).le)
    (fun x y _ => as_taxas_KMS_sao_positivas H μ x y) (gibbs H μ) (gibbs_pos H μ)
    (gibbs_soma_um H μ) (as_taxas_KMS_cumprem_o_balanco H μ) σ hσ p q

end Multiplicadores

/-- ★★★ BETATGL É O RELÓGIO DA DECOERÊNCIA: multiplicar todas as taxas por `betatgl > 0` não muda
o balanço (nem o atrator, nem os multiplicadores) e multiplica por `betatgl` a taxa de morte de cada
coerência. -/
theorem betatgl_e_o_relogio_da_decoerencia (w : ι → ι → ℝ) (π : ι → ℝ) (betatgl : ℝ)
    (hb : 0 < betatgl) :
    (BalancoDetalhado (fun x y => betatgl * w x y) π ↔ BalancoDetalhado w π) ∧
    ∀ p q, (1 / 2 : ℝ) * (saida (fun x y => betatgl * w x y) p +
        saida (fun x y => betatgl * w x y) q) =
      betatgl * ((1 / 2 : ℝ) * (saida w p + saida w q)) := by
  constructor
  · unfold BalancoDetalhado
    refine forall₂_congr fun x y => ?_
    constructor
    · intro h
      have h' : betatgl * (w x y * π x) = betatgl * (w y x * π y) := by linarith
      exact mul_left_cancel₀ hb.ne' h'
    · intro h
      rw [mul_assoc, h, mul_assoc]
  · intro p q
    unfold saida
    rw [← Finset.mul_sum, ← Finset.mul_sum]
    ring

/-! ## 4. Parede: sem assimetria entre subir e descer, não há multiplicadores -/

/-- ★★★★ COM BALANÇO NULO O ATRATOR É UNIFORME: se o balanço dos saltos `Σ(LLᴴ − LᴴL)` é nulo, com
toda transição aberta e balanço detalhado com `π` fiel de soma um, então `π` é o estado uniforme
(o Gibbs de multiplicador zero). -/
theorem com_balanco_nulo_o_atrator_e_uniforme [Nonempty ι] (e : ι → ℝ) (w : ι → ι → ℝ)
    (hw0 : ∀ x y, 0 ≤ w x y) (hw : TodasAbertas w) (π : ι → ℝ) (hπ : ∀ x, 0 < π x)
    (hs : ∑ x, π x = 1) (hb : BalancoDetalhado w π) (hB : balanco (saltos w) = 0) (x : ι) :
    π x = 1 / Fintype.card ι := by
  -- a solução constante no centro
  have hcentro : lind (hamiltoniano e) (saltos w) (centro ι) = 0 :=
    (o_centro_e_estacionario_sse_balanco_nulo (hamiltoniano e) (saltos w)).mpr hB
  have hsol : Solucao (hamiltoniano e) (saltos w) (fun _ => centro ι) := by
    intro s _ p q
    rw [hcentro, Matrix.zero_apply]
    exact hasDerivAt_const s _
  have h := a_decoerencia_vai_ao_estado_de_balanco e w hw0 hw π hπ hs hb _ hsol x x
  rw [o_traco_do_centro, one_smul] at h
  have hlim := tendsto_nhds_unique tendsto_const_nhds h
  simp only [estadoDiagonal, Matrix.diagonal_apply_eq, centro, Matrix.smul_apply,
    Matrix.one_apply_eq, smul_eq_mul, mul_one] at hlim
  have hc : ((π x : ℝ) : ℂ) = (((1 / Fintype.card ι : ℝ)) : ℂ) := by
    rw [← hlim]
    push_cast
    ring
  exact_mod_cast hc

#print axioms a_entrada_do_gerador_de_davies
#print axioms o_gibbs_e_estacionario
#print axioms a_decoerencia_vai_ao_estado_de_balanco
#print axioms os_multiplicadores_sao_o_logaritmo_da_razao_das_taxas
#print axioms todo_gibbs_e_o_fim_de_uma_decoerencia
#print axioms com_balanco_nulo_o_atrator_e_uniforme

end TGLExt.ADecoerenciaDeDavies
