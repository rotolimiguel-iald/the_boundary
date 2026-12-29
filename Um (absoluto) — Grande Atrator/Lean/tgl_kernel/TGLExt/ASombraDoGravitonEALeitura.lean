import TGLExt.Par
import TGLExt.SpinorObstruction

set_option autoImplicit false

/-!
# A SOMBRA DO GRÁVITON É A LEITURA DE UM LADO DO PAR, NÃO A PROJEÇÃO DA AMPLITUDE
  [TGLExt — candidato da v421, 24/12/2026; conferência do `TGL_Clifford.lean` do pacote do Qwen
   (repositório QWEN, PR 1) contra o selado]

O pacote do Qwen propõe fechar o aberto «setor do elétron» (v368) com o mapa de sombra
`π(h) = h_{μν} γ^μ γ^ν` de `Sym²(ℝ^{1,3})` em `End(S)` e o elétron `ψ = π(h)·χ`, pondo como axiomas
`shadowMap_is_intertwiner` e `electron_has_spin_half`, com as gamas e o próprio `π` como `0` provisório.
O operador (24/12/2026): «o qwen provavelmente não viu o todo e se confundiu em algum módulo».

Esta pedra mostra onde está a confusão e põe a forma certa em teorema, só com termos que o kernel já tinha
(`TGL.GravitonShadow`, v29; `TGLExt.Par`, v407; `TGLExt.LinearizedSpin2`, v75; `TGLExt.SpinorObstruction`, v368).

O que esta pedra PROVA (sem sorry, sem axiom):

* §1 ★★ `o_mapa_de_sombra_le_so_o_traco`: para TODA família `γ` que cumpre a relação de Clifford na
  assinatura do kernel (`eta4`) e todo `h` simétrico, `π(h) = (η^{μν} h_{μν})·1`. O mapa do pacote é
  entrelaçante, mas porque só lê o traço: é a parte de spin 0 de `h`.
* §1 ★★ `o_graviton_tt_nao_tem_sombra`: nas duas polarizações do gráviton do kernel (`ePlus`, `eCross`,
  hélice ±2), `π(a·e₊ + b·e×) = 0`. O spin 2 não passa pelo mapa. `o_mapa_ve_o_escalar`: `π(η) = 4·1`.
* §1 ★ `o_eletron_do_pacote_e_o_espinor_de_referencia`: o «elétron» do pacote é `(η^{μν}h_{μν})·χ`,
  o espinor de referência vezes um número; o spin ½ vem de `χ`, não de `h`, e no gráviton TT é `0`.
* §1 `as_gamas_de_dirac`: a relação de Clifford tem habitante (as gamas de Dirac em `ℂ² ⊗ ℂ²`), e
  `o_zero_nao_e_clifford`: as gamas provisórias do pacote (`0`) não a cumprem.
* §2 ★★ `a_leitura_de_um_lado_comuta`: a leitura de um lado do par (o traço parcial `ptr` do kernel)
  comuta com os giros: `ptr((U ⊗ V) X (Uᴴ ⊗ Vᴴ)) = U (ptr X) Uᴴ` quando `Vᴴ V = 1`;
  `a_leitura_preserva_o_traco`; `a_leitura_do_par_e_o_meio`: na sombra finita do gráviton
  (o projetor de Bell) a leitura é `½·1`, não nula.
* §2 ★ `a_volta_no_par_e_a_identidade`: a volta de 2π age em cada psíon como `−1` e no par como
  `(−1) ⊗ (−1) = 1`: o par de dois psíons tem spin inteiro; `a_volta_nao_mexe_na_leitura`: na leitura
  de um psíon a volta age como `1`.
* §3 PAREDE `a_amplitude_nao_tem_sombra`: toda projeção ℝ-linear das amplitudes do par
  (`Fin 2 × Fin 2 → ℂ`) nas de um psíon (`Fin 2 → ℂ`) que entrelace a volta de 2π é nula (o selado
  `no_linear_map_integer_to_half_spin`, aplicado aqui).
* ★★★ `a_sombra_do_graviton_e_a_leitura`: a conjunção.

Onde o pacote se confundiu, dito em uma linha: procurou o psíon como imagem LINEAR da amplitude do gráviton
(proibido desde a v368), quando o kernel já tinha o psíon como FATOR do par e a sombra como a LEITURA de um
lado (o traço parcial, que existe, entrelaça e dá `½·1`). A obstrução vale nas amplitudes; na leitura a volta
de 2π age como `1` dos dois lados e a hipótese `c ≠ 1` da obstrução não se cumpre.

O que esta pedra NÃO afirma: não constrói o elétron físico (carga, massa e estatística seguem [OPEN]); a
identificação do psíon com o elétron é [ONTO]; o espaço do par (`Fin 2 × Fin 2`, ℂ) e o setor TT
(`Fin 4`, ℝ) seguem espaços distintos (como em `TGLExt.Par`). Não move o gate. Validade não é creditação.
-/

noncomputable section

namespace TGLExt.ASombraDoGraviton

open Matrix TGL.GravitonShadow
open scoped Kronecker

/-! ## 1. O mapa de sombra do pacote lê só o traço -/

section MapaDoPacote

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- A relação de Clifford na assinatura do kernel: `γ^μ γ^ν + γ^ν γ^μ = 2 η^{μν} · 1`. -/
def Clifford (γ : Fin 4 → Matrix n n ℂ) : Prop :=
  ∀ μ ν : Fin 4, γ μ * γ ν + γ ν * γ μ = (2 * (eta4 μ ν : ℂ)) • (1 : Matrix n n ℂ)

/-- O mapa de sombra do pacote: `π(h) = Σ h_{μν} γ^μ γ^ν`. -/
def mapaDeSombra (γ : Fin 4 → Matrix n n ℂ) (h : Matrix (Fin 4) (Fin 4) ℝ) : Matrix n n ℂ :=
  ∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ μ * γ ν)

/-- O traço de `h` na métrica do kernel: `η^{μν} h_{μν}`. -/
def tracoEta (h : Matrix (Fin 4) (Fin 4) ℝ) : ℝ :=
  ∑ μ : Fin 4, ∑ ν : Fin 4, eta4 μ ν * h μ ν

/-- ★★ **O MAPA DO PACOTE LÊ SÓ O TRAÇO.** Pela relação de Clifford, a parte simétrica de `γ^μ γ^ν` é
`η^{μν}·1`; contra um `h` simétrico só ela conta. -/
theorem o_mapa_de_sombra_le_so_o_traco (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ)
    (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) :
    mapaDeSombra γ h = ((tracoEta h : ℝ) : ℂ) • (1 : Matrix n n ℂ) := by
  have hsym : ∀ μ ν : Fin 4, h ν μ = h μ ν := fun μ ν => by
    have e := congrFun (congrFun hs μ) ν
    rw [Matrix.transpose_apply] at e
    exact e
  have hswap : mapaDeSombra γ h = ∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ ν * γ μ) := by
    unfold mapaDeSombra
    conv_lhs => rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    rw [hsym a b]
  have hdois : mapaDeSombra γ h + mapaDeSombra γ h
      = ∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ μ * γ ν + γ ν * γ μ) := by
    have e : mapaDeSombra γ h + mapaDeSombra γ h
        = mapaDeSombra γ h + ∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ ν * γ μ) := by
      rw [← hswap]
    rw [e]
    unfold mapaDeSombra
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun μ _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun ν _ => ?_
    rw [smul_add]
  have hcl : ∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ μ * γ ν + γ ν * γ μ)
      = ((2 : ℂ) * ((tracoEta h : ℝ) : ℂ)) • (1 : Matrix n n ℂ) := by
    have e1 : ∀ μ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ μ * γ ν + γ ν * γ μ)
        = (((h μ ν : ℝ) : ℂ) * (2 * (eta4 μ ν : ℂ))) • (1 : Matrix n n ℂ) := by
      intro μ ν
      rw [hγ μ ν, smul_smul]
    calc ∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ μ * γ ν + γ ν * γ μ)
        = ∑ μ : Fin 4, ∑ ν : Fin 4,
            (((h μ ν : ℝ) : ℂ) * (2 * (eta4 μ ν : ℂ))) • (1 : Matrix n n ℂ) :=
          Finset.sum_congr rfl fun μ _ => Finset.sum_congr rfl fun ν _ => e1 μ ν
      _ = (∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) * (2 * (eta4 μ ν : ℂ)))
            • (1 : Matrix n n ℂ) := by
          rw [Finset.sum_smul]
          refine Finset.sum_congr rfl fun μ _ => ?_
          rw [Finset.sum_smul]
      _ = ((2 : ℂ) * ((tracoEta h : ℝ) : ℂ)) • (1 : Matrix n n ℂ) := by
          congr 1
          simp only [tracoEta, Complex.ofReal_sum, Complex.ofReal_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun μ _ => Finset.sum_congr rfl fun ν _ => ?_
          ring
  have h2 : (2 : ℂ) • mapaDeSombra γ h = (2 : ℂ) • (((tracoEta h : ℝ) : ℂ) • (1 : Matrix n n ℂ)) := by
    rw [two_smul ℂ (mapaDeSombra γ h), hdois, hcl, smul_smul]
  calc mapaDeSombra γ h = (2⁻¹ : ℂ) • ((2 : ℂ) • mapaDeSombra γ h) := by
        rw [smul_smul, inv_mul_cancel₀ two_ne_zero, one_smul]
    _ = ((tracoEta h : ℝ) : ℂ) • (1 : Matrix n n ℂ) := by
        rw [h2, smul_smul, inv_mul_cancel₀ two_ne_zero, one_smul]

/-- O traço na métrica é linear. -/
theorem tracoEta_linear (a b : ℝ) (A B : Matrix (Fin 4) (Fin 4) ℝ) :
    tracoEta (a • A + b • B) = a * tracoEta A + b * tracoEta B := by
  simp only [tracoEta, Fin.sum_univ_four, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  ring

theorem ePlus_simetrica : ePlusᵀ = ePlus := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [ePlus]

theorem eCross_simetrica : eCrossᵀ = eCross := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [eCross]

theorem tracoEta_ePlus : tracoEta ePlus = 0 := by
  simp [tracoEta, eta4, ePlus, Fin.sum_univ_four, Matrix.diagonal_apply]

theorem tracoEta_eCross : tracoEta eCross = 0 := by
  simp [tracoEta, eta4, eCross, Fin.sum_univ_four, Matrix.diagonal_apply]

theorem tracoEta_eta4 : tracoEta eta4 = 4 := by
  simp [tracoEta, eta4, Fin.sum_univ_four, Matrix.diagonal_apply]
  norm_num

/-- ★★ **O GRÁVITON TT NÃO TEM SOMBRA PELO MAPA DO PACOTE.** As duas polarizações de hélice ±2 do
kernel têm traço zero na métrica; o mapa as leva a `0`. -/
theorem o_graviton_tt_nao_tem_sombra (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ) (a b : ℝ) :
    mapaDeSombra γ (a • ePlus + b • eCross) = 0 := by
  have hs : (a • ePlus + b • eCross)ᵀ = a • ePlus + b • eCross := by
    rw [Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_smul, ePlus_simetrica,
      eCross_simetrica]
  rw [o_mapa_de_sombra_le_so_o_traco γ hγ _ hs, tracoEta_linear, tracoEta_ePlus, tracoEta_eCross]
  simp

/-- ★ O mapa do pacote vê o escalar: na métrica, `π(η) = 4·1`. -/
theorem o_mapa_ve_o_escalar (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ) :
    mapaDeSombra γ eta4 = (4 : ℂ) • (1 : Matrix n n ℂ) := by
  rw [o_mapa_de_sombra_le_so_o_traco γ hγ eta4 eta4_symm, tracoEta_eta4]
  norm_num

/-- O «elétron» do pacote: `ψ = π(h)·χ`, com `χ` o espinor de referência. -/
def eletronDoPacote (γ : Fin 4 → Matrix n n ℂ) (h : Matrix (Fin 4) (Fin 4) ℝ) (χ : n → ℂ) : n → ℂ :=
  mapaDeSombra γ h *ᵥ χ

/-- ★ **O ELÉTRON DO PACOTE É O ESPINOR DE REFERÊNCIA VEZES UM NÚMERO.** -/
theorem o_eletron_do_pacote_e_o_espinor_de_referencia (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ)
    (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) (χ : n → ℂ) :
    eletronDoPacote γ h χ = ((tracoEta h : ℝ) : ℂ) • χ := by
  rw [eletronDoPacote, o_mapa_de_sombra_le_so_o_traco γ hγ h hs, Matrix.smul_mulVec,
    Matrix.one_mulVec]

/-- No gráviton TT o «elétron» do pacote é nulo, qualquer que seja `χ`. -/
theorem o_eletron_do_pacote_no_graviton_tt (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ) (a b : ℝ)
    (χ : n → ℂ) : eletronDoPacote γ (a • ePlus + b • eCross) χ = 0 := by
  rw [eletronDoPacote, o_graviton_tt_nao_tem_sombra γ hγ a b, Matrix.zero_mulVec]

/-- As gamas provisórias do pacote (`0`) não cumprem a relação de Clifford. -/
theorem o_zero_nao_e_clifford [Nonempty n] : ¬ Clifford (fun _ : Fin 4 => (0 : Matrix n n ℂ)) := by
  intro hc
  obtain ⟨i⟩ := (inferInstance : Nonempty n)
  have e := congrFun (congrFun (hc 0 0) i) i
  simp [eta4] at e

end MapaDoPacote

/-! ### As gamas de Dirac em `ℂ² ⊗ ℂ²`: a relação de Clifford tem habitante -/

/-- `σ₃`. -/
def sZ : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
/-- `σ₁`. -/
def sX : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]
/-- `σ₂`. -/
def sY : Matrix (Fin 2) (Fin 2) ℂ := !![0, -Complex.I; Complex.I, 0]
/-- `iσ₂`, de quadrado `−1`. -/
def sE : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; -1, 0]

@[simp] theorem sZ_00 : sZ 0 0 = 1 := by simp [sZ]
@[simp] theorem sZ_01 : sZ 0 1 = 0 := by simp [sZ]
@[simp] theorem sZ_10 : sZ 1 0 = 0 := by simp [sZ]
@[simp] theorem sZ_11 : sZ 1 1 = -1 := by simp [sZ]
@[simp] theorem sX_00 : sX 0 0 = 0 := by simp [sX]
@[simp] theorem sX_01 : sX 0 1 = 1 := by simp [sX]
@[simp] theorem sX_10 : sX 1 0 = 1 := by simp [sX]
@[simp] theorem sX_11 : sX 1 1 = 0 := by simp [sX]
@[simp] theorem sY_00 : sY 0 0 = 0 := by simp [sY]
@[simp] theorem sY_01 : sY 0 1 = -Complex.I := by simp [sY]
@[simp] theorem sY_10 : sY 1 0 = Complex.I := by simp [sY]
@[simp] theorem sY_11 : sY 1 1 = 0 := by simp [sY]
@[simp] theorem sE_00 : sE 0 0 = 0 := by simp [sE]
@[simp] theorem sE_01 : sE 0 1 = 1 := by simp [sE]
@[simp] theorem sE_10 : sE 1 0 = -1 := by simp [sE]
@[simp] theorem sE_11 : sE 1 1 = 0 := by simp [sE]

/-- As gamas de Dirac: `γ⁰ = σ₃ ⊗ 1`, `γᵏ = (iσ₂) ⊗ σₖ`. -/
def gama : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  ![sZ ⊗ₖ 1, sE ⊗ₖ sX, sE ⊗ₖ sY, sE ⊗ₖ sZ]

set_option maxHeartbeats 4000000 in
/-- ★ **AS GAMAS DE DIRAC CUMPREM A RELAÇÃO DE CLIFFORD** na assinatura do kernel. -/
theorem as_gamas_de_dirac : Clifford gama := by
  intro μ ν
  ext ⟨a, b⟩ ⟨c, d⟩
  fin_cases μ <;> fin_cases ν <;> fin_cases a <;> fin_cases b <;> fin_cases c <;> fin_cases d <;>
    norm_num [gama, eta4, Matrix.diagonal_apply, Matrix.mul_apply, Fintype.sum_prod_type,
      Fin.sum_univ_two, Matrix.kronecker_apply, Matrix.one_apply]

/-! ## 2. A sombra certa: a leitura de um lado do par -/

/-- ★★ **A LEITURA DE UM LADO COMUTA COM OS GIROS DOS DOIS LADOS.** Se `D·B = 1` no lado lido fora,
`ptr((A ⊗ B) X (C ⊗ D)) = A (ptr X) C`. -/
theorem a_leitura_de_um_lado_comuta (A B C D : Matrix (Fin 2) (Fin 2) ℂ)
    (X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) (hDB : D * B = 1) :
    ptr ((A ⊗ₖ B) * X * (C ⊗ₖ D)) = A * ptr X * C := by
  have e := fun a b : Fin 2 => congrFun (congrFun hDB a) b
  have h00 : D 0 0 * B 0 0 + D 0 1 * B 1 0 = 1 := by
    simpa [Matrix.mul_apply, Fin.sum_univ_two] using e 0 0
  have h01 : D 0 0 * B 0 1 + D 0 1 * B 1 1 = 0 := by
    simpa [Matrix.mul_apply, Fin.sum_univ_two] using e 0 1
  have h10 : D 1 0 * B 0 0 + D 1 1 * B 1 0 = 0 := by
    simpa [Matrix.mul_apply, Fin.sum_univ_two] using e 1 0
  have h11 : D 1 0 * B 0 1 + D 1 1 * B 1 1 = 1 := by
    simpa [Matrix.mul_apply, Fin.sum_univ_two] using e 1 1
  ext i j
  simp only [ptr, Matrix.of_apply, Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_two,
    Matrix.kronecker_apply]
  linear_combination
    (A i 0 * X (0, 0) (0, 0) * C 0 j + A i 0 * X (0, 0) (1, 0) * C 1 j
      + A i 1 * X (1, 0) (0, 0) * C 0 j + A i 1 * X (1, 0) (1, 0) * C 1 j) * h00
    + (A i 0 * X (0, 1) (0, 0) * C 0 j + A i 0 * X (0, 1) (1, 0) * C 1 j
      + A i 1 * X (1, 1) (0, 0) * C 0 j + A i 1 * X (1, 1) (1, 0) * C 1 j) * h01
    + (A i 0 * X (0, 0) (0, 1) * C 0 j + A i 0 * X (0, 0) (1, 1) * C 1 j
      + A i 1 * X (1, 0) (0, 1) * C 0 j + A i 1 * X (1, 0) (1, 1) * C 1 j) * h10
    + (A i 0 * X (0, 1) (0, 1) * C 0 j + A i 0 * X (0, 1) (1, 1) * C 1 j
      + A i 1 * X (1, 1) (0, 1) * C 0 j + A i 1 * X (1, 1) (1, 1) * C 1 j) * h11

/-- ★ Com giros unitários no lado lido fora: `ptr((U ⊗ V) X (Uᴴ ⊗ Vᴴ)) = U (ptr X) Uᴴ`. -/
theorem a_leitura_comuta_com_os_giros (U V : Matrix (Fin 2) (Fin 2) ℂ) (hV : Vᴴ * V = 1)
    (X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
    ptr ((U ⊗ₖ V) * X * (Uᴴ ⊗ₖ Vᴴ)) = U * ptr X * Uᴴ :=
  a_leitura_de_um_lado_comuta U V Uᴴ Vᴴ X hV

/-- A leitura de um lado preserva o traço (leva estado a estado). -/
theorem a_leitura_preserva_o_traco (X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
    Matrix.trace (ptr X) = Matrix.trace X := by
  simp [Matrix.trace, ptr, Matrix.diag, Fintype.sum_prod_type]

/-- ★ Na sombra finita do gráviton (o projetor de Bell) a leitura de um lado é `½·1`, não nula. -/
theorem a_leitura_do_par_e_o_meio :
    ptr bellProjector = (2⁻¹ : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧ ptr bellProjector ≠ 0 := by
  refine ⟨bell_reduced_half, fun h0 => ?_⟩
  have ht : Matrix.trace (ptr bellProjector) = 1 := by
    rw [a_leitura_preserva_o_traco, bell_trace_one]
  rw [h0, Matrix.trace_zero] at ht
  exact zero_ne_one ht

/-- ★ **A VOLTA DE 2π NO PAR É A IDENTIDADE**: `(−1) ⊗ (−1) = 1`. O par de dois psíons tem spin inteiro. -/
theorem a_volta_no_par_e_a_identidade :
    ((-1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ (-1 : Matrix (Fin 2) (Fin 2) ℂ)) = 1 := by
  ext ⟨a, b⟩ ⟨c, d⟩
  by_cases h1 : a = c <;> by_cases h2 : b = d <;>
    simp [Matrix.one_apply, h1, h2]

/-- Na leitura de um psíon a volta de 2π age como `1`. -/
theorem a_volta_nao_mexe_na_leitura (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    (-1 : Matrix (Fin 2) (Fin 2) ℂ) * ρ * (-1) = ρ := by
  simp

/-! ## 3. A parede: a amplitude não tem sombra -/

/-- **PAREDE.** Toda projeção ℝ-linear das amplitudes do par nas de um psíon que entrelace a volta
de 2π (`(−1) ⊗ (−1)` no par, `−1` no psíon) é nula: o selado `no_linear_map_integer_to_half_spin`. -/
theorem a_amplitude_nao_tem_sombra (proj : (Fin 2 × Fin 2 → ℂ) →ₗ[ℝ] (Fin 2 → ℂ))
    (hint : ∀ v, proj (((-1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ (-1 : Matrix (Fin 2) (Fin 2) ℂ)) *ᵥ v)
      = -proj v) :
    proj = 0 := by
  refine TGLExt.SpinorObstruction.no_linear_map_integer_to_half_spin proj LinearMap.id
    ((-1 : ℝ) • LinearMap.id) rfl rfl ?_
  apply LinearMap.ext
  intro v
  have h := hint v
  rw [a_volta_no_par_e_a_identidade, Matrix.one_mulVec] at h
  simp only [LinearMap.comp_apply, LinearMap.smul_apply, LinearMap.id_apply, neg_one_smul]
  exact h.symm

/-! ## 4. A conjunção -/

/-- ★★★ **A SOMBRA DO GRÁVITON É A LEITURA DE UM LADO DO PAR.** O mapa do pacote só lê o traço e não vê
o gráviton TT; a relação de Clifford tem habitante; a amplitude não tem sombra; a leitura de um lado
existe, comuta com os giros e na sombra finita do gráviton dá `½·1`. -/
theorem a_sombra_do_graviton_e_a_leitura :
    (∀ (γ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ), Clifford γ →
      ∀ h : Matrix (Fin 4) (Fin 4) ℝ, hᵀ = h → mapaDeSombra γ h = ((tracoEta h : ℝ) : ℂ) • 1)
    ∧ (∀ (γ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ), Clifford γ →
      ∀ a b : ℝ, mapaDeSombra γ (a • ePlus + b • eCross) = 0)
    ∧ Clifford gama
    ∧ (∀ proj : (Fin 2 × Fin 2 → ℂ) →ₗ[ℝ] (Fin 2 → ℂ),
      (∀ v, proj (((-1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ (-1 : Matrix (Fin 2) (Fin 2) ℂ)) *ᵥ v)
        = -proj v) → proj = 0)
    ∧ (∀ (U V : Matrix (Fin 2) (Fin 2) ℂ), Vᴴ * V = 1 →
      ∀ X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ,
        ptr ((U ⊗ₖ V) * X * (Uᴴ ⊗ₖ Vᴴ)) = U * ptr X * Uᴴ)
    ∧ (ptr bellProjector = (2⁻¹ : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧ ptr bellProjector ≠ 0) :=
  ⟨fun γ hγ h hs => o_mapa_de_sombra_le_so_o_traco γ hγ h hs,
   fun γ hγ a b => o_graviton_tt_nao_tem_sombra γ hγ a b,
   as_gamas_de_dirac,
   fun proj hint => a_amplitude_nao_tem_sombra proj hint,
   fun U V hV X => a_leitura_comuta_com_os_giros U V hV X,
   a_leitura_do_par_e_o_meio⟩

end TGLExt.ASombraDoGraviton

end


/-! ## A sombra é exatamente o traço -/

namespace TGLExt.ASombraDoGraviton

open Matrix

/-- Duas sombras coincidem exatamente quando os traços métricos coincidem,
mesmo usando representações de Clifford distintas. -/
theorem a_sombra_do_pacote_e_exatamente_o_traco
    (γ δ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ)
    (hγ : Clifford γ) (hδ : Clifford δ)
    (h k : Matrix (Fin 4) (Fin 4) ℝ)
    (hs : hᵀ = h) (ks : kᵀ = k) :
    mapaDeSombra γ h = mapaDeSombra δ k ↔ tracoEta h = tracoEta k := by
  rw [o_mapa_de_sombra_le_so_o_traco γ hγ h hs,
    o_mapa_de_sombra_le_so_o_traco δ hδ k ks]
  constructor
  · intro he
    have he' : ((tracoEta h : ℝ) : ℂ) = ((tracoEta k : ℝ) : ℂ) := by
      simpa using congrFun (congrFun he (0, 0)) (0, 0)
    exact_mod_cast he'
  · intro ht
    rw [ht]

/-- A sombra de uma mesma matriz não depende da representação de Clifford. -/
theorem a_sombra_nao_depende_da_representacao
    (γ δ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ)
    (hγ : Clifford γ) (hδ : Clifford δ)
    (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) :
    mapaDeSombra γ h = mapaDeSombra δ h :=
  (a_sombra_do_pacote_e_exatamente_o_traco γ δ hγ hδ h h hs hs).mpr rfl

/-- O núcleo da sombra, nas matrizes simétricas, é exatamente o traço nulo. -/
theorem a_sombra_e_zero_sse_o_traco_e_zero
    (γ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ)
    (hγ : Clifford γ) (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) :
    mapaDeSombra γ h = 0 ↔ tracoEta h = 0 := by
  have hz : (0 : Matrix (Fin 4) (Fin 4) ℝ)ᵀ = 0 := by simp
  have hmain := a_sombra_do_pacote_e_exatamente_o_traco γ γ hγ hγ h 0 hs hz
  simpa [mapaDeSombra, tracoEta] using hmain

end TGLExt.ASombraDoGraviton

#print axioms TGLExt.ASombraDoGraviton.a_sombra_do_pacote_e_exatamente_o_traco
#print axioms TGLExt.ASombraDoGraviton.a_sombra_nao_depende_da_representacao
#print axioms TGLExt.ASombraDoGraviton.a_sombra_e_zero_sse_o_traco_e_zero
