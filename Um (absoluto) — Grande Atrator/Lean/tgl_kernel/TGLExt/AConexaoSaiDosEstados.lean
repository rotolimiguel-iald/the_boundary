import TGLExt.ALeiDeCampoPelasDuasOrdens

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A conexão sai dos estados

Em `AParedeDoTransporte`, uma perna de estado em cada ponto não decide o transporte. Aqui o dado é
outro: uma aplicação lisa `X : ℝ⁴ → ℝ^ι` num aberto `U` e uma forma simétrica `B` em `ℝ^ι`, com
`G` lisa e `G·g = 1` para a métrica lida `g = Jᵀ B J`. Leitura [INPUT/ONTO]: `X^A(x)` são as
componentes do relógio `K(x) = Σ_A X^A(x) P_A` de UMA família de estados `x ↦ ρ(x) = e^{−K(x)}`,
com todos os relógios na mesma álgebra; os enunciados são sobre `X` e `B`. A regra de transporte é
uma definição: a projeção, por `B`, sobre os relógios tangentes. [KNOWN]: a métrica e a conexão
induzidas por uma imersão num espaço plano com forma `B`, e a equação de Gauss.

* `metrica B X = Jᵀ B J` (com `J = ∂X`), `conexaoDosEstados B X G` (o pé da variação do relógio tangente): definições.
* ★★★ `o_pe_e_o_unico_ortogonal`, `o_pe_e_o_mais_proximo`: a regra é a do relógio mais próximo.
* ★★★★ `a_conexao_dos_estados_nao_tem_torcao` (derivadas segundas comutam) e `a_conexao_dos_estados_guarda_a_metrica`.
* ★★★★★ `a_conexao_sai_dos_estados`: a conexão dos estados é a de Levi-Civita da métrica dos estados.
* ★★★★★ `a_curvatura_pelos_estados`: a curvatura é só o que sai do plano dos relógios tangentes (equação de Gauss).
* ★★★★ `quatro_relogios_sao_planos`: com quatro relógios só, a geometria é plana.

## Estatuto

A forma `B` e a escolha da família são dados. Qual família a natureza usa segue [OPEN]. `AFronteira` não se move.
Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.AConexaoSaiDosEstados

open Matrix Filter Topology ChatgptAudit
open TGLExt.ATetradaEAConexaoDeSpin TGLExt.ATorcaoEACurvaturaPeloCociclo TGLExt.ALeiDeCampoPelasDuasOrdens

open scoped ContDiff

noncomputable section

/-! ## 1. Derivada de matrizes retangulares -/

section Derivada

variable {m k n : Type} [Fintype k]

/-- [DEF] `∂_i A`, entrada a entrada. -/
def parcial (A : Coordinate4 → Matrix m n ℝ) (x : Coordinate4) (i : Fin 4) : Matrix m n ℝ :=
  fun a b => coordinatePartial (fun y => A y a b) x i

/-- [DEF] Suave no aberto, entrada a entrada. -/
def Suave (U : Set Coordinate4) (A : Coordinate4 → Matrix m n ℝ) : Prop :=
  ∀ a b, ContDiffOn ℝ ∞ (fun y => A y a b) U

theorem Suave.derivavel {U : Set Coordinate4} (hU : IsOpen U) {A : Coordinate4 → Matrix m n ℝ} (hA : Suave U A)
    {x : Coordinate4} (hx : x ∈ U) (a : m) (b : n) : DifferentiableAt ℝ (fun y => A y a b) x :=
  ((hA a b).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)

theorem Suave.mul {U : Set Coordinate4} {A : Coordinate4 → Matrix m k ℝ} {C : Coordinate4 → Matrix k n ℝ}
    (hA : Suave U A) (hC : Suave U C) : Suave U fun y => A y * C y := by
  intro a b
  simp only [Matrix.mul_apply]
  exact ContDiffOn.sum fun j _ => (hA a j).mul (hC j b)

theorem Suave.transposta {U : Set Coordinate4} {A : Coordinate4 → Matrix m n ℝ} (hA : Suave U A) :
    Suave U fun y => (A y)ᵀ := fun a b => hA b a

theorem suave_const (U : Set Coordinate4) (C : Matrix m n ℝ) : Suave U fun _ => C := fun _ _ => contDiffOn_const

theorem Suave.parcial {U : Set Coordinate4} (hU : IsOpen U) {A : Coordinate4 → Matrix m n ℝ} (hA : Suave U A)
    (i : Fin 4) : Suave U fun y => parcial A y i := fun a b => coordinatePartial_smooth U hU _ (hA a b) i

theorem parcial_mul {U : Set Coordinate4} (hU : IsOpen U) {A : Coordinate4 → Matrix m k ℝ}
    {C : Coordinate4 → Matrix k n ℝ} (hA : Suave U A) (hC : Suave U C) {x : Coordinate4} (hx : x ∈ U) (i : Fin 4) :
    parcial (fun y => A y * C y) x i = parcial A x i * C x + A x * parcial C x i := by
  ext a b
  have hd : ∀ j, HasFDerivAt (fun y => A y a j * C y j b)
      (A x a j • fderiv ℝ (fun y => C y j b) x + C x j b • fderiv ℝ (fun y => A y a j) x) x := fun j =>
    (hA.derivavel hU hx a j).hasFDerivAt.mul (hC.derivavel hU hx j b).hasFDerivAt
  have hs := HasFDerivAt.fun_sum (u := Finset.univ) fun j _ => hd j
  show fderiv ℝ (fun y => (A y * C y) a b) x (Pi.single i 1) = _
  simp only [Matrix.mul_apply, Matrix.add_apply]
  rw [hs.fderiv, ← Finset.sum_add_distrib]
  simp only [_root_.sum_apply, _root_.add_apply, _root_.smul_apply, smul_eq_mul]
  exact Finset.sum_congr rfl fun j _ => by unfold parcial coordinatePartial; ring

theorem parcial_transposta (A : Coordinate4 → Matrix m n ℝ) (x : Coordinate4) (i : Fin 4) :
    parcial (fun y => (A y)ᵀ) x i = (parcial A x i)ᵀ := rfl

theorem parcial_const (C : Matrix m n ℝ) (x : Coordinate4) (i : Fin 4) : parcial (fun _ => C) x i = 0 := by
  ext a b
  simp [parcial, coordinatePartial]

end Derivada

/-! ## 2. Uma família global de relógios -/

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- [DEF] O RELÓGIO TANGENTE: `J = (∂_μ X^A)`, as derivadas dos relógios `X^A` da família de estados. -/
def tangente (X : Coordinate4 → ι → ℝ) (x : Coordinate4) : Matrix ι (Fin 4) ℝ :=
  fun A μ => coordinatePartial (fun y => X y A) x μ

/-- [DEF] A MÉTRICA LIDA DOS ESTADOS: `g = Jᵀ B J`, com `B` a forma no espaço dos relógios. -/
def metrica (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) : TensorField4 := fun x =>
  (tangente X x)ᵀ * B * tangente X x

/-- [DEF] O PÉ DO RELÓGIO: `G Jᵀ B c`, as componentes tangentes do relógio `c` em `x`. -/
def pe (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) (x : Coordinate4) : Matrix (Fin 4) ι ℝ :=
  G x * ((tangente X x)ᵀ * B)

/-- [DEF] A CONEXÃO DOS ESTADOS: `Γ_i = G Jᵀ B ∂_i J`, o pé da variação do relógio tangente. Nada é dado além da família. -/
def conexaoDosEstados (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) : ConnectionField4 :=
  fun x i => pe B X G x * parcial (tangente X) x i

/-- [DEF] A PARTE NORMAL: o que sobra de um relógio depois de tirado o pé, `1 − J G Jᵀ B`. -/
def normal (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) (x : Coordinate4) : Matrix ι ι ℝ :=
  1 - tangente X x * pe B X G x

section Familia

variable {U : Set Coordinate4} (hU : IsOpen U) (B : Matrix ι ι ℝ) (hB : Bᵀ = B) {X : Coordinate4 → ι → ℝ}
  (hX : ∀ A, ContDiffOn ℝ ∞ (fun y => X y A) U) {G : TensorField4} (hG : SmoothMatrixOn U G)
  (hGg : ∀ x ∈ U, G x * metrica B X x = 1)

include hU hX in
theorem suave_tangente : Suave U (tangente X) := fun A μ => coordinatePartial_smooth U hU _ (hX A) μ

include hU hX in
theorem suave_metrica : SmoothMatrixOn U (metrica B X) :=
  ((suave_tangente hU hX).transposta.mul (suave_const U B)).mul (suave_tangente hU hX)

include hU hX hG in
theorem suave_pe : Suave U (pe B X G) :=
  Suave.mul (fun a b => hG a b) ((suave_tangente hU hX).transposta.mul (suave_const U B))

include hU hX hG in
theorem suave_conexaoDosEstados : SmoothConnectionOn U (conexaoDosEstados B X G) := fun i =>
  (suave_pe hU B hX hG).mul ((suave_tangente hU hX).parcial hU i)

include hU hX in
/-- A família é uma só: as segundas derivadas dos relógios comutam. -/
theorem a_segunda_derivada_comuta {x : Coordinate4} (hx : x ∈ U) (A : ι) (i j : Fin 4) :
    parcial (tangente X) x i A j = parcial (tangente X) x j A i :=
  coordinate_partials_commute _ x ((hX A).contDiffAt (hU.mem_nhds hx)) i j

include hB in
theorem metrica_simetrica (x : Coordinate4) : (metrica B X x)ᵀ = metrica B X x := by
  unfold metrica
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hB, Matrix.mul_assoc]

include hGg in
theorem pe_tangente {x : Coordinate4} (hx : x ∈ U) : pe B X G x * tangente X x = 1 := by
  unfold pe
  rw [Matrix.mul_assoc]
  exact hGg x hx

include hGg in
theorem metrica_G {x : Coordinate4} (hx : x ∈ U) : metrica B X x * G x = 1 :=
  mul_eq_one_comm.mp (hGg x hx)

include hB hGg in
theorem G_simetrica {x : Coordinate4} (hx : x ∈ U) : (G x)ᵀ = G x :=
  inverse_symmetric_of_symmetric _ _ (metrica_simetrica B hB x) (hGg x hx)

/-! ## 3. A regra: o relógio mais próximo -/

include hB hGg in
/-- ★★★ A REGRA DE TRANSPORTE É DERIVADA: o pé do relógio `c` é o único relógio tangente em `x` cuja diferença a `c` é
ortogonal a todos os tangentes. -/
theorem o_pe_e_o_unico_ortogonal {x : Coordinate4} (hx : x ∈ U) (c : ι → ℝ) (z : Coordinate4) :
    (∀ w : Coordinate4, (tangente X x *ᵥ w) ⬝ᵥ (B *ᵥ (c - tangente X x *ᵥ z)) = 0) ↔ z = pe B X G x *ᵥ c := by
  have e : ∀ w : Coordinate4, (tangente X x *ᵥ w) ⬝ᵥ (B *ᵥ (c - tangente X x *ᵥ z)) =
      w ⬝ᵥ (((tangente X x)ᵀ * B) *ᵥ c - metrica B X x *ᵥ z) := by
    intro w
    rw [← Matrix.vecMul_transpose, ← Matrix.dotProduct_mulVec, Matrix.mulVec_sub, Matrix.mulVec_sub, metrica]
    simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
  simp only [e]
  constructor
  · intro h
    have h0 : ((tangente X x)ᵀ * B) *ᵥ c - metrica B X x *ᵥ z = 0 := by
      funext i
      have := h (Pi.single i 1)
      simpa using this
    have h1 := congrArg (fun q => G x *ᵥ q) (sub_eq_zero.mp h0)
    simp only [Matrix.mulVec_mulVec] at h1
    rw [hGg x hx, Matrix.one_mulVec] at h1
    exact h1.symm
  · intro h w
    rw [h, pe, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, metrica_G B hGg hx, Matrix.one_mul, sub_self,
      dotProduct_zero]

include hB hGg in
/-- ★★★ QUANDO A FORMA É POSITIVA, É O MAIS PRÓXIMO: nenhum relógio tangente está mais perto de `c` que o pé. -/
theorem o_pe_e_o_mais_proximo (hp : ∀ c : ι → ℝ, 0 ≤ c ⬝ᵥ (B *ᵥ c)) {x : Coordinate4} (hx : x ∈ U) (c : ι → ℝ)
    (z : Coordinate4) :
    (c - tangente X x *ᵥ (pe B X G x *ᵥ c)) ⬝ᵥ (B *ᵥ (c - tangente X x *ᵥ (pe B X G x *ᵥ c))) ≤
      (c - tangente X x *ᵥ z) ⬝ᵥ (B *ᵥ (c - tangente X x *ᵥ z)) := by
  set p := pe B X G x *ᵥ c with hpdef
  set r := c - tangente X x *ᵥ p with hr
  set q := tangente X x *ᵥ (p - z) with hq
  have h1 : c - tangente X x *ᵥ z = r + q := by rw [hr, hq, Matrix.mulVec_sub]; abel
  have h2 : q ⬝ᵥ (B *ᵥ r) = 0 := (o_pe_e_o_unico_ortogonal B hB hGg hx c p).mpr hpdef (p - z)
  have h3 : r ⬝ᵥ (B *ᵥ q) = 0 := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hB, dotProduct_comm]
    exact h2
  rw [h1, Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, h2, h3]
  have := hp q
  linarith

/-! ## 4. A conexão dos estados é a de Levi-Civita -/

include hU hX in
/-- ★★★★ A PRIMEIRA ORDEM NULA É TEOREMA: a conexão dos estados não tem torção, porque a família é uma só. -/
theorem a_conexao_dos_estados_nao_tem_torcao {x : Coordinate4} (hx : x ∈ U) (i j l : Fin 4) :
    conexaoDosEstados B X G x i l j = conexaoDosEstados B X G x j l i := by
  unfold conexaoDosEstados
  simp only [Matrix.mul_apply]
  exact Finset.sum_congr rfl fun A _ => by rw [a_segunda_derivada_comuta hU hX hx A i j]

include hU hX in
theorem parcial_metrica {x : Coordinate4} (hx : x ∈ U) (i : Fin 4) :
    parcial (metrica B X) x i = (parcial (tangente X) x i)ᵀ * B * tangente X x +
      (tangente X x)ᵀ * B * parcial (tangente X) x i := by
  have hJ := suave_tangente hU hX
  have h1 := parcial_mul hU (hJ.transposta.mul (suave_const U B)) hJ hx i
  have h2 := parcial_mul hU hJ.transposta (suave_const U B) hx i
  rw [parcial_const, Matrix.mul_zero, add_zero, parcial_transposta] at h2
  rw [h2] at h1
  exact h1

include hU hB hX hGg in
/-- ★★★★ A MÉTRICA É GUARDADA: `∇g = 0`, também teorema. -/
theorem a_conexao_dos_estados_guarda_a_metrica :
    MetricCompatibleOn U (metrica B X) (conexaoDosEstados B X G) := by
  intro x hx i
  have h1 : metrica B X x * conexaoDosEstados B X G x i = (tangente X x)ᵀ * B * parcial (tangente X) x i := by
    unfold conexaoDosEstados pe
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, metrica_G B hGg hx, Matrix.one_mul]
  have h2 : (conexaoDosEstados B X G x i)ᵀ * metrica B X x = (parcial (tangente X) x i)ᵀ * B * tangente X x := by
    have := congrArg Matrix.transpose h1
    rw [Matrix.transpose_mul, metrica_simetrica B hB, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, hB, ← Matrix.mul_assoc] at this
    exact this
  unfold covariantTensorJet
  rw [h1, h2, show tensorFieldJet (metrica B X) x i = _ from parcial_metrica hU B hX hx i]
  abel

include hU hB hX hGg in
/-- ★★★★★ **A CONEXÃO SAI DOS ESTADOS**: a regra do relógio mais próximo, aplicada a uma família global de estados, é a
conexão de Levi-Civita da métrica lida dos mesmos estados. -/
theorem a_conexao_sai_dos_estados {x : Coordinate4} (hx : x ∈ U) :
    conexaoDosEstados B X G x = leviCivitaField (metrica B X) G x :=
  levi_civita_e_unica (metrica B X x) (G x) (tensorFieldJet (metrica B X) x) _ (metrica_simetrica B hB x) (hGg x hx)
    (a_conexao_dos_estados_guarda_a_metrica hU B hB hX hGg x hx)
    fun i j l => a_conexao_dos_estados_nao_tem_torcao hU B hX hx i j l

/-! ## 5. A curvatura é o que sai do plano dos quatro relógios -/

include hU hB hX hG hGg in
theorem parcial_pe {x : Coordinate4} (hx : x ∈ U) (i : Fin 4) :
    parcial (pe B X G) x i = G x * ((parcial (tangente X) x i)ᵀ * B) * normal B X G x -
      conexaoDosEstados B X G x i * pe B X G x := by
  have hJ := suave_tangente hU hX
  have hp := suave_pe hU B hX hG
  have h2 := parcial_mul hU hJ.transposta (suave_const U B) hx i
  rw [parcial_const, Matrix.mul_zero, add_zero, parcial_transposta] at h2
  have h1 : parcial (pe B X G) x i = parcial G x i * ((tangente X x)ᵀ * B) + G x * ((parcial (tangente X) x i)ᵀ * B) := by
    have := parcial_mul hU (A := G) (fun a b => hG a b) (hJ.transposta.mul (suave_const U B)) hx i
    rw [h2] at this
    exact this
  have hGd : parcial G x i = -(G x * parcial (metrica B X) x i * G x) := by
    have e : ∀ y ∈ U, G y * metrica B X y = 1 := hGg
    have h := parcial_mul hU (A := G) (C := metrica B X) (fun a b => hG a b) (suave_metrica hU B hX) hx i
    have z : parcial (fun y => G y * metrica B X y) x i = 0 := by
      have := tensorFieldJet_congr_on U hU (fun y => G y * metrica B X y) (fun _ => 1) e x hx
      have h0 := congrFun this i
      rw [show tensorFieldJet (fun _ => (1 : Tensor4)) x i = 0 from parcial_const 1 x i] at h0
      exact h0
    rw [z] at h
    have k := congrArg (fun M => M * G x) h
    simp only [Matrix.zero_mul, Matrix.add_mul, Matrix.mul_assoc] at k
    rw [metrica_G B hGg hx, Matrix.mul_one] at k
    rw [Matrix.mul_assoc]
    exact eq_neg_of_add_eq_zero_left k.symm
  rw [h1, hGd, parcial_metrica hU B hX hx i]
  unfold conexaoDosEstados normal pe
  simp only [Matrix.mul_sub, Matrix.mul_one, Matrix.neg_mul, Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
  abel

include hU hB hX hG hGg in
/-- ★★★★★ **A CURVATURA PELOS ESTADOS** (a equação de Gauss): `R_ij = G·(∂_iJᵀ B N ∂_jJ − ∂_jJᵀ B N ∂_iJ)`, com `N` a parte
normal. Só entra o que a variação dos relógios tem FORA do espaço tangente. -/
theorem a_curvatura_pelos_estados {x : Coordinate4} (hx : x ∈ U) (i j : Fin 4) :
    coordinateCurvature (conexaoDosEstados B X G) x i j =
      G x * ((parcial (tangente X) x i)ᵀ * B) * normal B X G x * parcial (tangente X) x j -
      G x * ((parcial (tangente X) x j)ᵀ * B) * normal B X G x * parcial (tangente X) x i := by
  have hJ := suave_tangente hU hX
  have hp := suave_pe hU B hX hG
  have d : ∀ i j, tensorFieldJet (fun y => conexaoDosEstados B X G y j) x i =
      parcial (pe B X G) x i * parcial (tangente X) x j +
        pe B X G x * parcial (fun y => parcial (tangente X) y j) x i := fun i j =>
    parcial_mul hU hp (hJ.parcial hU j) hx i
  have s : ∀ i j, parcial (fun y => parcial (tangente X) y j) x i = parcial (fun y => parcial (tangente X) y i) x j := by
    intro i j
    ext A μ
    exact coordinate_partials_commute _ x ((hJ A μ).contDiffAt (hU.mem_nhds hx)) i j
  unfold coordinateCurvature connectionFirstJet connectionCurvatureJet
  simp only [d, s j i, parcial_pe hU B hB hX hG hGg hx]
  rw [show conexaoDosEstados B X G x i * conexaoDosEstados B X G x j =
      conexaoDosEstados B X G x i * pe B X G x * parcial (tangente X) x j from by
    rw [Matrix.mul_assoc]; rfl, show conexaoDosEstados B X G x j * conexaoDosEstados B X G x i =
      conexaoDosEstados B X G x j * pe B X G x * parcial (tangente X) x i from by
    rw [Matrix.mul_assoc]; rfl]
  simp only [Matrix.sub_mul]
  abel

include hU hB hX hG hGg in
/-- ★★★★ QUATRO RELÓGIOS NÃO CURVAM: se a variação dos relógios não sai do espaço tangente (em particular, se só há quatro
relógios), a curvatura é zero. A curvatura pede um quinto relógio. -/
theorem sem_parte_normal_nao_ha_curvatura {x : Coordinate4} (hx : x ∈ U)
    (hN : ∀ j, normal B X G x * parcial (tangente X) x j = 0) (i j : Fin 4) :
    coordinateCurvature (conexaoDosEstados B X G) x i j = 0 := by
  rw [a_curvatura_pelos_estados hU B hB hX hG hGg hx, Matrix.mul_assoc _ (normal B X G x),
    Matrix.mul_assoc _ (normal B X G x), hN, hN, Matrix.mul_zero, Matrix.mul_zero, sub_self]

end Familia

/-- ★★★★ Com exatamente quatro relógios a parte normal é zero, e a geometria lida dos estados é plana. -/
theorem quatro_relogios_sao_planos {U : Set Coordinate4} (hU : IsOpen U) (B : Tensor4) (hB : Bᵀ = B)
    {X : Coordinate4 → Fin 4 → ℝ} (hX : ∀ A, ContDiffOn ℝ ∞ (fun y => X y A) U) {G : TensorField4}
    (hG : SmoothMatrixOn U G) (hGg : ∀ x ∈ U, G x * metrica B X x = 1) {x : Coordinate4} (hx : x ∈ U) (i j : Fin 4) :
    coordinateCurvature (conexaoDosEstados B X G) x i j = 0 := by
  refine sem_parte_normal_nao_ha_curvatura hU B hB hX hG hGg hx (fun j => ?_) i j
  have h : tangente X x * pe B X G x = 1 := mul_eq_one_comm.mp (pe_tangente B hGg hx)
  unfold normal
  rw [h, sub_self, Matrix.zero_mul]

end

end TGLExt.AConexaoSaiDosEstados
