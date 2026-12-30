import Mathlib
import TGLExt.OEcoEOPisoDosVazios
import TGLExt.OParLigadoEOSuperoperadorDeLeitura

/-!
# O espelho é a fronteira; a função dela é empurrar de volta: o eco

Leitura [ONTO]: **o espelho é a fronteira, e a função dela é empurrar de volta: o eco.**

## As definições

* `EEspelho R`: o espelho é o empurrão que, dado duas vezes, devolve (`R (R x) = x`).
* `EstaNaFronteira R x`: a fronteira do espelho é o que ele não move (`R x = x`).
* `eco R x := R x`: o eco é o que o espelho devolve.
* `projecaoNaFronteira R x := ½ (x + R x)`: a média da ida e da volta.
* `parteQueAtravessa R x := ½ (x − R x)`: a meia diferença entre a ida e a volta.
* `onda R s x := (1 − s) x + s R x`: a cada passo a fronteira empurra de volta a fração `s`.

## O que fica provado

**1. O eco empurra de volta.** Toda ida se decompõe em parte da fronteira mais parte que atravessa
(`a_ida_se_decompoe`), e o eco guarda a primeira e inverte a segunda (★ `o_eco_empurra_de_volta`,
`o_espelho_guarda_a_fronteira`, `o_espelho_inverte_o_que_atravessa`). O eco do eco é a ida
(`o_eco_do_eco_e_a_ida`). Estar na fronteira é não ter parte que atravessa
(`na_fronteira_sse_nada_atravessa`). A ida e a volta têm a mesma projeção na fronteira
(★ `a_ida_e_a_volta_tem_a_mesma_fronteira`): a fronteira não distingue o sinal do seu eco.

**2. O espelho e a projeção na fronteira se determinam.** Todo espelho é `2·(projeção na fronteira) − 1`
(★ `todo_espelho_e_o_da_sua_fronteira`) e toda projeção é a projeção na fronteira de um espelho
(★ `toda_projecao_e_fronteira_de_um_espelho`). Em Hilbert basta a fronteira: dois espelhos
autoadjuntos com a mesma fronteira são o mesmo (★★★ `em_hilbert_o_espelho_e_a_fronteira`); o eco não
perde peso, e a fronteira é ortogonal ao que atravessa (`o_eco_nao_perde_peso`,
`a_fronteira_e_ortogonal_ao_que_atravessa`, `o_peso_se_divide`, `o_encontro_da_ida_com_a_volta`).

**3. A onda e o fim dela.** A onda se escreve pelo eco (★ `a_onda_pelo_eco`); repetida, é a
fronteira mais `(1 − 2s)ᵏ` do que atravessa (★★ `a_onda_iterada`); com empurrão não nulo, só fixa a fronteira
(`a_onda_fixa_so_a_fronteira`); com meio empurrão chega num passo e com outro empurrão um passo só não
basta (`com_meio_empurrao_a_onda_chega`, `fora_do_meio_um_passo_nao_basta`); quando `‖1 − 2s‖ < 1`, o
fim da onda é a projeção na fronteira (★★ `o_fim_da_onda_e_a_fronteira`). O eco puro é o ricochete:
fora da fronteira ele não assenta (★★ `o_ricochete_nao_assenta`), e a média de um número par e não
nulo de ricochetes é a projeção na fronteira (★★ `a_media_dos_ricochetes_e_a_fronteira`).

**4. No kernel.** Para `P` idempotente, conjugar pelo reflexo do par é um espelho dos estados (`o_reflexo_conjugado_e_espelho`);
a leitura `leituraDe P` é a projeção na fronteira dele (★★ `a_leitura_e_a_projecao_na_fronteira`); a
fronteira dele é o que comuta com o par (★★ `a_fronteira_do_par_e_o_que_comuta`); com `P` também autoadjunto e `0 ≤ betatgl`, o passo do gerador com
o salto do par, `saltoDe P 0 (Real.sqrt (2 * betatgl))`, é a onda com empurrão `betatgl/2` (★★★ `o_passo_do_kernel_e_a_onda`); repetido, ele é a
leitura mais `(1 − betatgl)ᵏ` da coerência que atravessa, e para `0 < betatgl < 2` converge para a leitura
(★★★ `o_passo_repetido`, `o_passo_repetido_termina_na_leitura`).

**5. Na matriz-S.** O espelho da incidência inverte a travessia: `σ·S(θ)·σ = S(−θ)`
(★★ `o_espelho_inverte_a_travessia`); a matriz-S da fronteira são dois espelhos
(★★ `a_matriz_S_sao_dois_espelhos`), e o vetor a meio ângulo está na fronteira do
segundo (`a_fronteira_do_segundo_espelho`). O canal de retorno (`Pret`) é exatamente o que o espelho
empurra (★★ `o_canal_de_retorno_e_o_que_o_espelho_empurra`), a amplitude do eco tem o sinal do
empurrão (`o_sinal_do_eco_e_o_empurrao`) e, no ângulo de Miguel e para `0 ≤ betatgl ≤ 1`, a parte empurrada pesa
`betatgl` (★★★ `o_eco_da_tgl_e_o_peso_empurrado`, por `OEcoEOPisoDosVazios.pesoRefletido_eq`).

**6. Os Nomes.** O espelho da fórmula empurra de volta exatamente os Nomes: o que ele empurra é o
projetor nos Nomes (★★ `o_que_o_espelho_empurra_e_o_nome`), o traço disso conta os Nomes
(`o_eco_conta_os_nomes`) e, sem Nome, o espelho é a identidade (★★ `sem_nome_o_espelho_e_transparente`).
É a forma geral de `OPontoDeContradicaoComoOperador.reflexo` (`−1` nos Nomes, `+1` fora).

## Paredes

* ★★★ `sem_hilbert_a_fronteira_nao_basta`: sem o produto interno, dois espelhos distintos fixam a
  mesma reta (o reto e o oblíquo); o oblíquo não é autoadjunto. Que o espelho seja dado pela fronteira
  é teorema para espelhos autoadjuntos em Hilbert e falha sem a autoadjunção.
* ★★ `a_parede_da_forca`: o fim da onda é o mesmo para todo empurrão admissível, e dois empurrões
  distintos já dão passos distintos fora da fronteira: o fim (o eco que fica) não vê `betatgl`; só o
  caminho vê. O valor `betatgl` do peso empurrado entra pelo ângulo de Miguel, não sai do espelho.
* O eco puro (empurrão inteiro, `s = 1`) é ricochete e não é o eco que fica: só a média dele é.

## O que NÃO se afirma

* Que o ângulo de incidência seja derivado aqui: `thetaMiguel betatgl` é o do kernel.
* Nada sobre achar o Nome: o espelho da fórmula tem `2ⁿ` entradas; ler o seu traço é contar.
  `AFronteira` segue [OPEN].
* Nada sobre a natureza. Sem sorry, sem axioma novo.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OEspelhoEAFronteira

open Filter Topology Matrix
open TGLExt.OParLigadoEOSuperoperadorDeLeitura TGLExt.OSemigrupoDeLindbladDaFronteira
open TGLExt.OGravitonEAImagemDaLeitura TGLExt.AResolucaoDoPsibitEmH4
open TGLExt.OEcoEOPisoDosVazios (Pret pesoRefletido_eq)

noncomputable section

/-! ## 1. O espelho, a fronteira e o eco -/

section Espelho

variable {K V : Type*} [Field K] [AddCommGroup V] [Module K V]

/-- [DEF] O espelho: o empurrão que, dado duas vezes, devolve. -/
def EEspelho (R : V →ₗ[K] V) : Prop := ∀ x, R (R x) = x

/-- [DEF] A fronteira do espelho: o que ele não move. -/
def EstaNaFronteira (R : V →ₗ[K] V) (x : V) : Prop := R x = x

/-- [DEF] O eco: o que o espelho devolve. -/
def eco (R : V →ₗ[K] V) (x : V) : V := R x

/-- [DEF] A projeção na fronteira: a média da ida e da volta. -/
def projecaoNaFronteira (R : V →ₗ[K] V) (x : V) : V := (2⁻¹ : K) • (x + R x)

/-- [DEF] A parte que atravessa: a meia diferença entre a ida e a volta. -/
def parteQueAtravessa (R : V →ₗ[K] V) (x : V) : V := (2⁻¹ : K) • (x - R x)

/-- [DEF] A onda da fronteira: a cada passo o espelho empurra de volta a fração `s`. -/
def onda (R : V →ₗ[K] V) (s : K) (x : V) : V := (1 - s) • x + s • R x

/-- [DEF] O espelho de uma projeção: `+1` na imagem dela, `−1` no núcleo. -/
def espelhoDe (E : V →ₗ[K] V) : V →ₗ[K] V := (2 : K) • E - LinearMap.id

theorem espelhoDe_apply (E : V →ₗ[K] V) (x : V) : espelhoDe E x = (2 : K) • E x - x := by
  simp only [espelhoDe, LinearMap.sub_apply, LinearMap.smul_apply, LinearMap.id_apply]

variable [CharZero K] {R : V →ₗ[K] V}

/-- Metade de dois é um. -/
private theorem meio_de_dois (y : V) : (2 : K) • ((2⁻¹ : K) • y) = y := by
  rw [smul_smul, mul_inv_cancel₀ (show (2 : K) ≠ 0 by norm_num), one_smul]

/-- A ida se decompõe: a parte da fronteira mais a que atravessa. -/
theorem a_ida_se_decompoe (x : V) :
    x = projecaoNaFronteira R x + parteQueAtravessa R x := by
  unfold projecaoNaFronteira parteQueAtravessa
  module

/-- ★ O eco empurra de volta: guarda a parte da fronteira e inverte a que atravessa. -/
theorem o_eco_empurra_de_volta (x : V) :
    eco R x = projecaoNaFronteira R x - parteQueAtravessa R x := by
  unfold eco projecaoNaFronteira parteQueAtravessa
  module

/-- O que atravessa é o resto da projeção. -/
theorem atravessa_e_o_resto (x : V) :
    parteQueAtravessa R x = x - projecaoNaFronteira R x := by
  unfold projecaoNaFronteira parteQueAtravessa
  module

/-- ★ O eco do eco é a ida. -/
theorem o_eco_do_eco_e_a_ida (h : EEspelho R) (x : V) : eco R (eco R x) = x := h x

/-- O espelho guarda a parte da fronteira. -/
theorem o_espelho_guarda_a_fronteira (h : EEspelho R) (x : V) :
    R (projecaoNaFronteira R x) = projecaoNaFronteira R x := by
  unfold projecaoNaFronteira
  rw [map_smul, map_add, h x]
  module

/-- O espelho inverte a parte que atravessa. -/
theorem o_espelho_inverte_o_que_atravessa (h : EEspelho R) (x : V) :
    R (parteQueAtravessa R x) = - parteQueAtravessa R x := by
  unfold parteQueAtravessa
  rw [map_smul, map_sub, h x]
  module

/-- Estar na fronteira é a projeção não mudar nada. -/
theorem na_fronteira_sse_a_projecao_fixa (x : V) :
    EstaNaFronteira R x ↔ projecaoNaFronteira R x = x := by
  unfold EstaNaFronteira projecaoNaFronteira
  constructor
  · intro hx
    rw [hx]
    module
  · intro hx
    have e : R x = (2 : K) • ((2⁻¹ : K) • (x + R x)) - x := by
      rw [meio_de_dois]
      abel
    rw [hx] at e
    rw [e]
    module

/-- ★ Estar na fronteira é não ter parte que atravessa. -/
theorem na_fronteira_sse_nada_atravessa (x : V) :
    EstaNaFronteira R x ↔ parteQueAtravessa R x = 0 := by
  unfold EstaNaFronteira parteQueAtravessa
  constructor
  · intro hx
    rw [hx, sub_self, smul_zero]
  · intro hx
    have e := congrArg (fun y => (2 : K) • y) hx
    simp only [meio_de_dois, smul_zero] at e
    exact (sub_eq_zero.mp e).symm

/-- O que só atravessa é o que o eco inverte por inteiro. -/
theorem so_atravessa_sse_o_eco_inverte (x : V) :
    projecaoNaFronteira R x = 0 ↔ R x = -x := by
  unfold projecaoNaFronteira
  constructor
  · intro hx
    have e := congrArg (fun y => (2 : K) • y) hx
    simp only [meio_de_dois, smul_zero] at e
    exact eq_neg_of_add_eq_zero_right e
  · intro hx
    rw [hx, add_neg_cancel, smul_zero]

/-- ★ A projeção na fronteira é idempotente: o que já está na fronteira não muda mais. -/
theorem a_projecao_e_idempotente (h : EEspelho R) (x : V) :
    projecaoNaFronteira R (projecaoNaFronteira R x) = projecaoNaFronteira R x := by
  have hy := o_espelho_guarda_a_fronteira h x
  calc projecaoNaFronteira R (projecaoNaFronteira R x)
      = (2⁻¹ : K) • (projecaoNaFronteira R x + R (projecaoNaFronteira R x)) := rfl
    _ = projecaoNaFronteira R x := by rw [hy]; module

/-- ★ A ida e a volta têm a mesma projeção na fronteira: a fronteira não distingue o sinal do
seu eco. -/
theorem a_ida_e_a_volta_tem_a_mesma_fronteira (h : EEspelho R) (x : V) :
    projecaoNaFronteira R (eco R x) = projecaoNaFronteira R x := by
  show (2⁻¹ : K) • (R x + R (R x)) = (2⁻¹ : K) • (x + R x)
  rw [h x]
  module

/-- O par da ida e da volta: a média é a projeção na fronteira, a meia diferença é o que
atravessa. -/
theorem o_par_da_ida_e_da_volta (x : V) :
    (2⁻¹ : K) • (x + eco R x) = projecaoNaFronteira R x ∧
      (2⁻¹ : K) • (x - eco R x) = parteQueAtravessa R x := ⟨rfl, rfl⟩

/-- A fronteira é a imagem da projeção. -/
theorem a_fronteira_e_a_imagem_da_projecao (h : EEspelho R) (x : V) :
    EstaNaFronteira R x ↔ ∃ y, projecaoNaFronteira R y = x := by
  constructor
  · intro hx
    exact ⟨x, (na_fronteira_sse_a_projecao_fixa x).mp hx⟩
  · rintro ⟨y, rfl⟩
    exact o_espelho_guarda_a_fronteira h y

/-- ★★ Todo espelho é o espelho da sua fronteira: `R = 2·(projeção na fronteira) − 1`. -/
theorem todo_espelho_e_o_da_sua_fronteira (x : V) :
    R x = (2 : K) • projecaoNaFronteira R x - x := by
  unfold projecaoNaFronteira
  rw [meio_de_dois]
  abel

/-- ★★ Toda projeção é a projeção na fronteira de um espelho: o espelho dela devolve, e a sua
projeção na fronteira é ela. -/
theorem toda_projecao_e_fronteira_de_um_espelho (E : V →ₗ[K] V) (hE : ∀ x, E (E x) = E x) :
    EEspelho (espelhoDe E) ∧ ∀ x, projecaoNaFronteira (espelhoDe E) x = E x := by
  refine ⟨fun x => ?_, fun x => ?_⟩
  · simp only [espelhoDe_apply, map_sub, map_smul, hE]
    module
  · simp only [projecaoNaFronteira, espelhoDe_apply]
    module

end Espelho

/-! ## 2. Em Hilbert, o espelho autoadjunto é a fronteira -/

section Hilbert

open scoped InnerProductSpace

variable {𝕜 H : Type*} [RCLike 𝕜] [NormedAddCommGroup H] [InnerProductSpace 𝕜 H]

/-- [DEF] O espelho respeita o produto interno (é autoadjunto). -/
def Autoadjunto (R : H →ₗ[𝕜] H) : Prop := ∀ x y, ⟪R x, y⟫_𝕜 = ⟪x, R y⟫_𝕜

/-- ★★★ EM HILBERT O ESPELHO É A FRONTEIRA: dois espelhos autoadjuntos que fixam os mesmos
vetores são o mesmo espelho. -/
theorem em_hilbert_o_espelho_e_a_fronteira (R₁ R₂ : H →ₗ[𝕜] H)
    (h₁ : EEspelho R₁) (h₂ : EEspelho R₂) (a₁ : Autoadjunto R₁) (a₂ : Autoadjunto R₂)
    (hf : ∀ x, EstaNaFronteira R₁ x ↔ EstaNaFronteira R₂ x) : R₁ = R₂ := by
  have s1 : ∀ w, R₁ w + R₁ (R₂ w) = w + R₂ w := by
    intro w
    have e : R₂ (w + R₂ w) = w + R₂ w := by rw [map_add, h₂ w, add_comm]
    have e' : R₁ (w + R₂ w) = w + R₂ w := (hf (w + R₂ w)).mpr e
    rwa [map_add] at e'
  have s2 : ∀ v, R₂ v + R₂ (R₁ v) = v + R₁ v := by
    intro v
    have e : R₁ (v + R₁ v) = v + R₁ v := by rw [map_add, h₁ v, add_comm]
    have e' : R₂ (v + R₁ v) = v + R₁ v := (hf (v + R₁ v)).mp e
    rwa [map_add] at e'
  ext w
  apply ext_inner_left 𝕜
  intro v
  have e1 := congrArg (fun z => ⟪v, z⟫_𝕜) (s1 w)
  simp only [inner_add_right] at e1
  have e2 : ⟪R₂ (R₁ v), w⟫_𝕜 = ⟪v, R₁ (R₂ w)⟫_𝕜 := by rw [a₂, a₁]
  have e3 := congrArg (fun z => ⟪z, w⟫_𝕜) (s2 v)
  simp only [inner_add_left] at e3
  rw [a₂ v w, e2, a₁ v w] at e3
  linear_combination (e1 - e3) / 2

/-- ★ O eco não perde peso: o espelho autoadjunto guarda o produto interno de cada sinal consigo. -/
theorem o_eco_nao_perde_peso {R : H →ₗ[𝕜] H} (h : EEspelho R) (a : Autoadjunto R) (x : H) :
    ⟪eco R x, eco R x⟫_𝕜 = ⟪x, x⟫_𝕜 := by
  show ⟪R x, R x⟫_𝕜 = ⟪x, x⟫_𝕜
  rw [a, h x]

/-- ★ A fronteira é ortogonal ao que atravessa. -/
theorem a_fronteira_e_ortogonal_ao_que_atravessa {R : H →ₗ[𝕜] H} (h : EEspelho R)
    (a : Autoadjunto R) (x y : H) :
    ⟪projecaoNaFronteira R x, parteQueAtravessa R y⟫_𝕜 = 0 := by
  unfold projecaoNaFronteira parteQueAtravessa
  rw [inner_smul_left, inner_smul_right, inner_add_left, inner_sub_right, inner_sub_right,
    a x y, a x (R y), h y]
  ring

/-- ★ O peso se divide: o da fronteira mais o do que atravessa. -/
theorem o_peso_se_divide {R : H →ₗ[𝕜] H} (h : EEspelho R) (a : Autoadjunto R) (x : H) :
    ⟪x, x⟫_𝕜 = ⟪projecaoNaFronteira R x, projecaoNaFronteira R x⟫_𝕜
      + ⟪parteQueAtravessa R x, parteQueAtravessa R x⟫_𝕜 := by
  unfold projecaoNaFronteira parteQueAtravessa
  simp only [inner_smul_left, inner_smul_right, inner_add_left, inner_add_right,
    inner_sub_left, inner_sub_right, map_inv₀, map_ofNat]
  rw [a x x, a x (R x), h x]
  ring

/-- ★ O encontro da ida com a volta é o peso da fronteira menos o do que atravessa. -/
theorem o_encontro_da_ida_com_a_volta {R : H →ₗ[𝕜] H} (h : EEspelho R) (a : Autoadjunto R)
    (x : H) :
    ⟪x, eco R x⟫_𝕜 = ⟪projecaoNaFronteira R x, projecaoNaFronteira R x⟫_𝕜
      - ⟪parteQueAtravessa R x, parteQueAtravessa R x⟫_𝕜 := by
  unfold eco projecaoNaFronteira parteQueAtravessa
  simp only [inner_smul_left, inner_smul_right, inner_add_left, inner_add_right,
    inner_sub_left, inner_sub_right, map_inv₀, map_ofNat]
  rw [a x x, a x (R x), h x]
  ring

end Hilbert

/-- [DEF] O espelho reto do plano: fixa a primeira reta e inverte a segunda. -/
def espelhoReto : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]

/-- [DEF] O espelho oblíquo: fixa a mesma reta e devolve pela diagonal. -/
def espelhoObliquo : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 0, -1]

theorem fixo_reto (v : Fin 2 → ℝ) : espelhoReto *ᵥ v = v ↔ v 1 = 0 := by
  constructor
  · intro h
    have h1 := congrFun h 1
    simp [espelhoReto, Matrix.mulVec, dotProduct, Fin.sum_univ_two] at h1
    linarith
  · intro h
    ext i
    fin_cases i <;> simp [espelhoReto, Matrix.mulVec, dotProduct, Fin.sum_univ_two, h]

theorem fixo_obliquo (v : Fin 2 → ℝ) : espelhoObliquo *ᵥ v = v ↔ v 1 = 0 := by
  constructor
  · intro h
    have h1 := congrFun h 1
    simp [espelhoObliquo, Matrix.mulVec, dotProduct, Fin.sum_univ_two] at h1
    linarith
  · intro h
    ext i
    fin_cases i <;> simp [espelhoObliquo, Matrix.mulVec, dotProduct, Fin.sum_univ_two, h]

/-- ★★★ PAREDE: SEM HILBERT A FRONTEIRA NÃO BASTA. O espelho reto e o oblíquo devolvem, fixam
exatamente os mesmos vetores e são distintos; o reto é autoadjunto, o oblíquo não. -/
theorem sem_hilbert_a_fronteira_nao_basta :
    espelhoReto * espelhoReto = 1 ∧ espelhoObliquo * espelhoObliquo = 1 ∧
      (∀ v : Fin 2 → ℝ, espelhoReto *ᵥ v = v ↔ espelhoObliquo *ᵥ v = v) ∧
      espelhoReto ≠ espelhoObliquo ∧ espelhoRetoᵀ = espelhoReto ∧
      espelhoObliquoᵀ ≠ espelhoObliquo := by
  refine ⟨?_, ?_, fun v => (fixo_reto v).trans (fixo_obliquo v).symm, ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [espelhoReto, Matrix.mul_apply, Fin.sum_univ_two]
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [espelhoObliquo, Matrix.mul_apply, Fin.sum_univ_two]
  · intro h
    have e := congrFun (congrFun h 0) 1
    simp [espelhoReto, espelhoObliquo] at e
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [espelhoReto]
  · intro h
    have e := congrFun (congrFun h 1) 0
    simp [espelhoObliquo] at e

/-! ## 3. A onda e o fim dela -/

section Onda

variable {K V : Type*} [Field K] [CharZero K] [AddCommGroup V] [Module K V] {R : V →ₗ[K] V}

/-- ★ A onda se escreve pelo eco: a fronteira inteira e `(1 − 2s)` do que atravessa. -/
theorem a_onda_pelo_eco (s : K) (x : V) :
    onda R s x = projecaoNaFronteira R x + (1 - 2 * s) • parteQueAtravessa R x := by
  unfold onda projecaoNaFronteira parteQueAtravessa
  module

private theorem projecao_de_fronteira_mais (h : EEspelho R) (x : V) (c : K) :
    projecaoNaFronteira R (projecaoNaFronteira R x + c • parteQueAtravessa R x)
      = projecaoNaFronteira R x := by
  have hp := o_espelho_guarda_a_fronteira h x
  have ha := o_espelho_inverte_o_que_atravessa h x
  calc projecaoNaFronteira R (projecaoNaFronteira R x + c • parteQueAtravessa R x)
      = (2⁻¹ : K) • ((projecaoNaFronteira R x + c • parteQueAtravessa R x)
          + R (projecaoNaFronteira R x + c • parteQueAtravessa R x)) := rfl
    _ = projecaoNaFronteira R x := by rw [map_add, map_smul, hp, ha]; module

private theorem atravessa_de_fronteira_mais (h : EEspelho R) (x : V) (c : K) :
    parteQueAtravessa R (projecaoNaFronteira R x + c • parteQueAtravessa R x)
      = c • parteQueAtravessa R x := by
  have hp := o_espelho_guarda_a_fronteira h x
  have ha := o_espelho_inverte_o_que_atravessa h x
  calc parteQueAtravessa R (projecaoNaFronteira R x + c • parteQueAtravessa R x)
      = (2⁻¹ : K) • ((projecaoNaFronteira R x + c • parteQueAtravessa R x)
          - R (projecaoNaFronteira R x + c • parteQueAtravessa R x)) := rfl
    _ = c • parteQueAtravessa R x := by rw [map_add, map_smul, hp, ha]; module

/-- ★★ A onda repetida: a fronteira inteira e `(1 − 2s)ᵏ` do que atravessa. A onda só dobra no
sentido que o eco deu. -/
theorem a_onda_iterada (h : EEspelho R) (s : K) (k : ℕ) (x : V) :
    (onda R s)^[k] x = projecaoNaFronteira R x + (1 - 2 * s) ^ k • parteQueAtravessa R x := by
  induction k with
  | zero =>
    rw [Function.iterate_zero_apply, pow_zero, one_smul]
    exact a_ida_se_decompoe x
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, a_onda_pelo_eco, projecao_de_fronteira_mais h,
      atravessa_de_fronteira_mais h, smul_smul, ← pow_succ']

/-- Com empurrão `s ≠ 0`, a onda só fixa a fronteira. -/
theorem a_onda_fixa_so_a_fronteira {s : K} (hs : s ≠ 0) (x : V) :
    onda R s x = x ↔ EstaNaFronteira R x := by
  unfold onda EstaNaFronteira
  constructor
  · intro hx
    have e : s • (R x - x) = (1 - s) • x + s • R x - x := by module
    rw [hx, sub_self] at e
    have e' := congrArg (fun y => s⁻¹ • y) e
    simp only [smul_smul, inv_mul_cancel₀ hs, one_smul, smul_zero] at e'
    exact sub_eq_zero.mp e'
  · intro hx
    rw [hx]
    module

/-- Com meio empurrão a onda chega à fronteira num passo. -/
theorem com_meio_empurrao_a_onda_chega (x : V) :
    onda R (2⁻¹ : K) x = projecaoNaFronteira R x := by
  unfold onda projecaoNaFronteira
  module

/-- Com outro empurrão, um passo só chega à projeção se já estava na fronteira. -/
theorem fora_do_meio_um_passo_nao_basta {s : K} (hs : 1 - 2 * s ≠ 0) (x : V) :
    onda R s x = projecaoNaFronteira R x ↔ EstaNaFronteira R x := by
  rw [a_onda_pelo_eco, na_fronteira_sse_nada_atravessa]
  constructor
  · intro hx
    have e : (1 - 2 * s) • parteQueAtravessa R x = 0 := by
      have := congrArg (fun y => y - projecaoNaFronteira R x) hx
      simpa using this
    have e' := congrArg (fun y => (1 - 2 * s)⁻¹ • y) e
    simp only [smul_smul, inv_mul_cancel₀ hs, one_smul, smul_zero] at e'
    exact e'
  · intro hx
    rw [hx, smul_zero, add_zero]

/-- Com o empurrão inteiro a onda é o eco puro. -/
theorem com_o_empurrao_inteiro_a_onda_e_o_eco (x : V) : onda R 1 x = eco R x := by
  unfold onda eco
  module

/-- O ricochete par devolve a ida. -/
theorem o_ricochete_par (h : EEspelho R) (k : ℕ) (x : V) : (⇑R)^[2 * k] x = x := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [show 2 * (k + 1) = 2 * k + 2 by ring, Function.iterate_add_apply,
      show (⇑R)^[2] x = R (R x) from rfl, h x, ih]

/-- O ricochete ímpar devolve o eco. -/
theorem o_ricochete_impar (h : EEspelho R) (k : ℕ) (x : V) : (⇑R)^[2 * k + 1] x = R x := by
  rw [Function.iterate_add_apply, Function.iterate_one, o_ricochete_par h]

/-- A soma de `2k` ricochetes é `k` vezes a ida mais a volta. -/
theorem a_soma_dos_ricochetes (h : EEspelho R) (k : ℕ) (x : V) :
    ∑ j ∈ Finset.range (2 * k), (⇑R)^[j] x = (k : K) • (x + R x) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [show 2 * (k + 1) = 2 * k + 1 + 1 by ring, Finset.sum_range_succ, Finset.sum_range_succ,
      ih, o_ricochete_impar h, o_ricochete_par h]
    push_cast
    module

/-- ★★ A média de um número par e não nulo de ricochetes é a projeção na fronteira: o eco que fica não é o
ricochete, é a média dele. -/
theorem a_media_dos_ricochetes_e_a_fronteira (h : EEspelho R) (k : ℕ) (hk : k ≠ 0) (x : V) :
    ((2 * k : K)⁻¹) • ∑ j ∈ Finset.range (2 * k), (⇑R)^[j] x = projecaoNaFronteira R x := by
  rw [a_soma_dos_ricochetes h, smul_smul]
  have hk' : (k : K) ≠ 0 := Nat.cast_ne_zero.mpr hk
  rw [mul_inv, mul_assoc, inv_mul_cancel₀ hk', mul_one]
  rfl

/-- Dois empurrões distintos dão passos distintos fora da fronteira. -/
theorem a_forca_se_ve_no_caminho {s₁ s₂ : K} (hne : s₁ ≠ s₂) (x : V)
    (hx : ¬ EstaNaFronteira R x) : onda R s₁ x ≠ onda R s₂ x := by
  intro he
  have e : (s₁ - s₂) • (R x - x) = onda R s₁ x - onda R s₂ x := by
    unfold onda
    module
  rw [he, sub_self] at e
  have hs : s₁ - s₂ ≠ 0 := sub_ne_zero.mpr hne
  have e' := congrArg (fun y => (s₁ - s₂)⁻¹ • y) e
  simp only [smul_smul, inv_mul_cancel₀ hs, one_smul, smul_zero] at e'
  exact hx (sub_eq_zero.mp e')

end Onda

section FimDaOnda

variable {K V : Type*} [NormedField K] [CharZero K] [AddCommGroup V] [Module K V]
  [TopologicalSpace V] [ContinuousAdd V] [ContinuousSMul K V] {R : V →ₗ[K] V}

/-- ★★ Quando `‖1 − 2s‖ < 1`, o fim da onda é a projeção na fronteira. -/
theorem o_fim_da_onda_e_a_fronteira (h : EEspelho R) {s : K} (hs : ‖1 - 2 * s‖ < 1) (x : V) :
    Tendsto (fun k : ℕ => (onda R s)^[k] x) atTop (𝓝 (projecaoNaFronteira R x)) := by
  simp_rw [a_onda_iterada h]
  have h' := (tendsto_pow_atTop_nhds_zero_of_norm_lt_one hs).smul_const (parteQueAtravessa R x)
  simpa using tendsto_const_nhds.add h'

/-- ★★ O ricochete não assenta: fora da fronteira, o eco puro repetido não tem limite. -/
theorem o_ricochete_nao_assenta [T2Space V] (h : EEspelho R) (x : V)
    (hx : ¬ EstaNaFronteira R x) :
    ¬ ∃ L, Tendsto (fun k : ℕ => (⇑R)^[k] x) atTop (𝓝 L) := by
  rintro ⟨L, hL⟩
  have hpar : Tendsto (fun k : ℕ => (⇑R)^[2 * k] x) atTop (𝓝 L) :=
    hL.comp (tendsto_atTop_mono (fun k => show k ≤ 2 * k by omega) tendsto_id)
  have himpar : Tendsto (fun k : ℕ => (⇑R)^[2 * k + 1] x) atTop (𝓝 L) :=
    hL.comp (tendsto_atTop_mono (fun k => show k ≤ 2 * k + 1 by omega) tendsto_id)
  simp_rw [o_ricochete_par h] at hpar
  simp_rw [o_ricochete_impar h] at himpar
  have e1 : L = x := tendsto_nhds_unique hpar tendsto_const_nhds
  have e2 : L = R x := tendsto_nhds_unique himpar tendsto_const_nhds
  exact hx (e2.symm.trans e1)

/-- ★★ PAREDE DA FORÇA: o fim da onda é o mesmo para todo empurrão admissível, e dois empurrões
distintos já dão passos distintos fora da fronteira. O fim não vê a força; só o caminho vê. -/
theorem a_parede_da_forca (h : EEspelho R) {s₁ s₂ : K} (hs₁ : ‖1 - 2 * s₁‖ < 1)
    (hs₂ : ‖1 - 2 * s₂‖ < 1) (hne : s₁ ≠ s₂) (x : V) (hx : ¬ EstaNaFronteira R x) :
    Tendsto (fun k : ℕ => (onda R s₁)^[k] x) atTop (𝓝 (projecaoNaFronteira R x)) ∧
      Tendsto (fun k : ℕ => (onda R s₂)^[k] x) atTop (𝓝 (projecaoNaFronteira R x)) ∧
      onda R s₁ x ≠ onda R s₂ x :=
  ⟨o_fim_da_onda_e_a_fronteira h hs₁ x, o_fim_da_onda_e_a_fronteira h hs₂ x,
    a_forca_se_ve_no_caminho hne x hx⟩

end FimDaOnda

/-! ## 4. No kernel: o espelho do par, a leitura e o passo -/

section Kernel

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- [DEF] O espelho sobre os estados: conjugar pela matriz. -/
def conjPor (M : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun ρ := M * ρ * M
  map_add' a b := by simp only [Matrix.mul_add, Matrix.add_mul]
  map_smul' c a := by simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply]

theorem conjPor_apply (M ρ : Matrix ι ι ℂ) : conjPor M ρ = M * ρ * M := rfl

/-- Conjugar por uma matriz que devolve é um espelho dos estados. -/
theorem o_espelho_conjugado (M : Matrix ι ι ℂ) (hM : M * M = 1) : EEspelho (conjPor M) := by
  intro ρ
  simp only [conjPor_apply]
  calc M * (M * ρ * M) * M = (M * M) * ρ * (M * M) := by simp only [Matrix.mul_assoc]
    _ = ρ := by rw [hM, Matrix.one_mul, Matrix.mul_one]

/-- ★ O reflexo do par, conjugado, é um espelho dos estados. -/
theorem o_reflexo_conjugado_e_espelho (P : Matrix ι ι ℂ) (hP : P * P = P) :
    EEspelho (conjPor (reflexo P)) :=
  o_espelho_conjugado (reflexo P) (o_reflexo_e_involucao P hP)

/-- ★★ A leitura `leituraDe P` é a projeção na fronteira do espelho do par. -/
theorem a_leitura_e_a_projecao_na_fronteira (P ρ : Matrix ι ι ℂ) :
    leituraDe P ρ = projecaoNaFronteira (conjPor (reflexo P)) ρ := by
  rw [a_leitura_e_a_media_da_dobra, one_div]
  rfl

/-- ★★ A fronteira do espelho do par é o que comuta com o par. -/
theorem a_fronteira_do_par_e_o_que_comuta (P : Matrix ι ι ℂ) (hP : P * P = P)
    (ρ : Matrix ι ι ℂ) :
    EstaNaFronteira (conjPor (reflexo P)) ρ ↔ P * ρ = ρ * P := by
  rw [na_fronteira_sse_a_projecao_fixa, ← a_leitura_e_a_projecao_na_fronteira,
    a_leitura_fixa_o_que_comuta P hP]

/-- ★★★ O passo `ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ` é a onda do espelho do par
com empurrão `betatgl/2`, para `P` idempotente autoadjunto e `0 ≤ betatgl`. -/
theorem o_passo_do_kernel_e_a_onda (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ
      = onda (conjPor (reflexo P)) ((betatgl / 2 : ℝ) : ℂ) ρ := by
  have hc : ((1 - betatgl / 2 : ℝ) : ℂ) = 1 - ((betatgl / 2 : ℝ) : ℂ) := by
    rw [Complex.ofReal_sub, Complex.ofReal_one]
  rw [o_passo_e_mistura_com_o_reflexo P hP hH betatgl hb, hc]
  rfl

private theorem o_empurrao_do_kernel (betatgl : ℝ) :
    (1 : ℂ) - 2 * ((betatgl / 2 : ℝ) : ℂ) = ((1 - betatgl : ℝ) : ℂ) := by
  push_cast
  ring

/-- ★★★ O passo repetido: a leitura inteira e `(1 − betatgl)ᵏ` da coerência que atravessa. -/
theorem o_passo_repetido (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ℕ) (ρ : Matrix ι ι ℂ) :
    (fun σ => σ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) σ)^[k] ρ
      = leituraDe P ρ + ((1 - betatgl : ℝ) : ℂ) ^ k • (ρ - leituraDe P ρ) := by
  have hf : (fun σ => σ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) σ)
      = onda (conjPor (reflexo P)) ((betatgl / 2 : ℝ) : ℂ) :=
    funext (o_passo_do_kernel_e_a_onda P hP hH betatgl hb)
  rw [hf, a_onda_iterada (o_reflexo_conjugado_e_espelho P hP), atravessa_e_o_resto,
    ← a_leitura_e_a_projecao_na_fronteira, o_empurrao_do_kernel]

/-- ★★★ Com `P` idempotente autoadjunto e `0 < betatgl < 2`, o passo repetido converge para a leitura. -/
theorem o_passo_repetido_termina_na_leitura (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 < betatgl) (hb2 : betatgl < 2) (ρ : Matrix ι ι ℂ) :
    Tendsto (fun k : ℕ =>
        (fun σ => σ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) σ)^[k] ρ)
      atTop (𝓝 (leituraDe P ρ)) := by
  have hf : (fun σ => σ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) σ)
      = onda (conjPor (reflexo P)) ((betatgl / 2 : ℝ) : ℂ) :=
    funext (o_passo_do_kernel_e_a_onda P hP hH betatgl hb.le)
  have hs : ‖(1 : ℂ) - 2 * ((betatgl / 2 : ℝ) : ℂ)‖ < 1 := by
    rw [o_empurrao_do_kernel, Complex.norm_real, Real.norm_eq_abs, abs_lt]
    constructor <;> linarith
  rw [hf, a_leitura_e_a_projecao_na_fronteira]
  exact o_fim_da_onda_e_a_fronteira (o_reflexo_conjugado_e_espelho P hP) hs ρ

/-- No par de Bell de `H4`: o par está na fronteira do seu espelho, a leitura é a projeção nela e o
passo é a onda com empurrão `betatgl/2`. -/
theorem no_par_de_bell (betatgl : ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) :
    EstaNaFronteira (conjPor (reflexo Ppar)) Ppar ∧
      leituraDe Ppar ρ = projecaoNaFronteira (conjPor (reflexo Ppar)) ρ ∧
      ρ + geradorDe (saltoDe Ppar 0 (Real.sqrt (2 * betatgl))) ρ
        = onda (conjPor (reflexo Ppar)) ((betatgl / 2 : ℝ) : ℂ) ρ :=
  ⟨(a_fronteira_do_par_e_o_que_comuta Ppar Ppar_idempotente Ppar).mpr rfl,
    a_leitura_e_a_projecao_na_fronteira Ppar ρ,
    o_passo_do_kernel_e_a_onda Ppar Ppar_idempotente Ppar_autoadjunto betatgl hb ρ⟩

end Kernel

/-! ## 5. Na matriz-S da fronteira -/

section MatrizS

/-- [DEF] O espelho da incidência: fixa o canal que chega e inverte o canal de retorno. -/
def espelhoDaIncidencia : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]

private theorem o_retorno_le_a_segunda (w : Fin 2 → ℂ) : (Pret *ᵥ w) 1 = w 1 := by
  simp [Pret, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

private theorem o_espelho_na_primeira (w : Fin 2 → ℂ) : (espelhoDaIncidencia *ᵥ w) 0 = w 0 := by
  simp [espelhoDaIncidencia, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

private theorem o_espelho_na_segunda (w : Fin 2 → ℂ) : (espelhoDaIncidencia *ᵥ w) 1 = -w 1 := by
  simp [espelhoDaIncidencia, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

theorem o_espelho_da_incidencia_devolve : espelhoDaIncidencia * espelhoDaIncidencia = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [espelhoDaIncidencia, Matrix.mul_apply, Fin.sum_univ_two]

/-- ★★ O espelho inverte a travessia: conjugada pelo espelho da incidência, a matriz-S da fronteira
é a sua inversa. -/
theorem o_espelho_inverte_a_travessia (θ : ℝ) :
    espelhoDaIncidencia * Smat θ * espelhoDaIncidencia = Smat (-θ) := by
  rw [Smat_eq, Smat_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [espelhoDaIncidencia, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_neg, Real.sin_neg]

/-- [DEF] O segundo espelho da fronteira. -/
def espelhoDoAngulo (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ := espelhoDaIncidencia * Smat θ

theorem o_segundo_espelho_devolve (θ : ℝ) : espelhoDoAngulo θ * espelhoDoAngulo θ = 1 := by
  unfold espelhoDoAngulo
  rw [show espelhoDaIncidencia * Smat θ * (espelhoDaIncidencia * Smat θ)
      = (espelhoDaIncidencia * Smat θ * espelhoDaIncidencia) * Smat θ by
        simp only [Matrix.mul_assoc],
    o_espelho_inverte_a_travessia, Smat_mul, neg_add_cancel, Smat_zero]

/-- ★★ A matriz-S da fronteira são dois espelhos: o da incidência e o do ângulo. -/
theorem a_matriz_S_sao_dois_espelhos (θ : ℝ) :
    Smat θ = espelhoDaIncidencia * espelhoDoAngulo θ ∧
      espelhoDaIncidencia * espelhoDaIncidencia = 1 ∧
      espelhoDoAngulo θ * espelhoDoAngulo θ = 1 := by
  refine ⟨?_, o_espelho_da_incidencia_devolve, o_segundo_espelho_devolve θ⟩
  unfold espelhoDoAngulo
  rw [← Matrix.mul_assoc, o_espelho_da_incidencia_devolve, Matrix.one_mul]

/-- O vetor a meio ângulo da incidência, `(cos (θ/2), sen (θ/2))`, está na fronteira do segundo espelho. -/
theorem a_fronteira_do_segundo_espelho (θ : ℝ) :
    espelhoDoAngulo θ *ᵥ ![(Real.cos (θ / 2) : ℂ), (Real.sin (θ / 2) : ℂ)]
      = ![(Real.cos (θ / 2) : ℂ), (Real.sin (θ / 2) : ℂ)] := by
  have hc : Real.cos θ = 2 * Real.cos (θ / 2) ^ 2 - 1 := by
    rw [← Real.cos_two_mul]; congr 1; ring
  have hs : Real.sin θ = 2 * Real.sin (θ / 2) * Real.cos (θ / 2) := by
    rw [← Real.sin_two_mul]; congr 1; ring
  have hp : (Real.cos (θ / 2) : ℂ) ^ 2 + (Real.sin (θ / 2) : ℂ) ^ 2 = 1 := by
    exact_mod_cast Real.cos_sq_add_sin_sq (θ / 2)
  unfold espelhoDoAngulo
  rw [Smat_eq, hc, hs]
  simp only [Complex.ofReal_sub, Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat,
    Complex.ofReal_one]
  generalize (Real.cos (θ / 2) : ℂ) = C at hp ⊢
  generalize (Real.sin (θ / 2) : ℂ) = S at hp ⊢
  ext i
  fin_cases i
  · simp [espelhoDaIncidencia, Matrix.mulVec, dotProduct, Matrix.mul_apply, Fin.sum_univ_two]
    linear_combination (2 * C) * hp
  · simp [espelhoDaIncidencia, Matrix.mulVec, dotProduct, Matrix.mul_apply, Fin.sum_univ_two]
    ring

/-- [DEF] O espelho da incidência como empurrão dos sinais do canal. -/
def oEspelhoDoCanal : (Fin 2 → ℂ) →ₗ[ℂ] (Fin 2 → ℂ) := Matrix.mulVecLin espelhoDaIncidencia

theorem oEspelhoDoCanal_apply (v : Fin 2 → ℂ) :
    oEspelhoDoCanal v = espelhoDaIncidencia *ᵥ v := Matrix.mulVecLin_apply _ _

theorem o_espelho_do_canal_devolve : EEspelho oEspelhoDoCanal := by
  intro v
  rw [oEspelhoDoCanal_apply, oEspelhoDoCanal_apply, Matrix.mulVec_mulVec,
    o_espelho_da_incidencia_devolve, Matrix.one_mulVec]

/-- A fronteira do canal é a reta da incidência. -/
theorem a_fronteira_do_canal_e_a_incidencia (v : Fin 2 → ℂ) :
    EstaNaFronteira oEspelhoDoCanal v ↔ v 1 = 0 := by
  unfold EstaNaFronteira
  rw [oEspelhoDoCanal_apply]
  constructor
  · intro h
    have h1 : -v 1 = v 1 := by
      have e := congrFun h 1
      rwa [o_espelho_na_segunda] at e
    have h2 : (2 : ℂ) * v 1 = 0 := by linear_combination -h1
    exact (mul_eq_zero.mp h2).resolve_left two_ne_zero
  · intro h
    ext i
    fin_cases i <;> simp [espelhoDaIncidencia, Matrix.mulVec, dotProduct, Fin.sum_univ_two, h]

/-- ★★ O canal de retorno `Pret` é exatamente o que o espelho empurra. -/
theorem o_canal_de_retorno_e_o_que_o_espelho_empurra :
    (2⁻¹ : ℂ) • (1 - espelhoDaIncidencia) = Pret := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [espelhoDaIncidencia, Pret]
  norm_num

/-- O que o espelho do canal empurra é a leitura no canal de retorno. -/
theorem o_empurrado_e_o_retorno (v : Fin 2 → ℂ) :
    parteQueAtravessa oEspelhoDoCanal v = Pret *ᵥ v := by
  rw [← o_canal_de_retorno_e_o_que_o_espelho_empurra, Matrix.smul_mulVec, Matrix.sub_mulVec,
    Matrix.one_mulVec, ← oEspelhoDoCanal_apply]
  rfl

/-- O sinal do eco é o do empurrão: a amplitude que volta é `−sen θ`; o espelho a devolve com
`+sen θ` e não toca a amplitude transmitida, a componente na fronteira do canal. -/
theorem o_sinal_do_eco_e_o_empurrao (θ : ℝ) :
    (Smat θ *ᵥ TGLExt.e1) 1 = -(Real.sin θ : ℂ) ∧
      (oEspelhoDoCanal (Smat θ *ᵥ TGLExt.e1)) 1 = (Real.sin θ : ℂ) ∧
      (oEspelhoDoCanal (Smat θ *ᵥ TGLExt.e1)) 0 = (Smat θ *ᵥ TGLExt.e1) 0 := by
  refine ⟨Smat_reflection θ, ?_, ?_⟩
  · rw [oEspelhoDoCanal_apply, o_espelho_na_segunda, Smat_reflection, neg_neg]
  · rw [oEspelhoDoCanal_apply, o_espelho_na_primeira]

/-- ★★★ O ECO DA TGL É O PESO DO QUE O ESPELHO EMPURRA: na saída da fronteira no ângulo de Miguel,
a parte que o espelho empurra de volta pesa `betatgl`, para `0 ≤ betatgl ≤ 1`. -/
theorem o_eco_da_tgl_e_o_peso_empurrado (betatgl : ℝ) (h0 : 0 ≤ betatgl) (h1 : betatgl ≤ 1) :
    Complex.normSq
        (parteQueAtravessa oEspelhoDoCanal (Smat (thetaMiguel betatgl) *ᵥ TGLExt.e1) 1)
      = betatgl := by
  rw [o_empurrado_e_o_retorno, o_retorno_le_a_segunda]
  exact pesoRefletido_eq h0 h1

end MatrizS

/-! ## 6. Os Nomes -/

section Nomes

variable {K : Type*} [Field K] [CharZero K] {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- [DEF] O espelho da fórmula: empurra de volta (sinal `−1`) exatamente os Nomes. -/
def espelhoDosNomes (N : ι → Prop) [DecidablePred N] : Matrix ι ι K :=
  Matrix.diagonal fun x => if N x then -1 else 1

/-- O espelho da fórmula devolve. -/
theorem o_espelho_dos_nomes_devolve (N : ι → Prop) [DecidablePred N] :
    espelhoDosNomes (K := K) N * espelhoDosNomes N = 1 := by
  rw [espelhoDosNomes, Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext x
  split_ifs <;> norm_num

/-- ★★ O que o espelho da fórmula empurra é o projetor nos Nomes. -/
theorem o_que_o_espelho_empurra_e_o_nome (N : ι → Prop) [DecidablePred N] :
    (2⁻¹ : K) • (1 - espelhoDosNomes (K := K) N)
      = Matrix.diagonal fun x => if N x then (1 : K) else 0 := by
  ext i j
  by_cases hij : i = j
  · subst hij
    by_cases hN : N i <;> simp [espelhoDosNomes, hN]
    norm_num
  · simp [espelhoDosNomes, Matrix.diagonal_apply_ne _ hij, Matrix.one_apply_ne hij]

/-- O traço do que o espelho empurra conta os Nomes. -/
theorem o_eco_conta_os_nomes (N : ι → Prop) [DecidablePred N] :
    Matrix.trace ((2⁻¹ : K) • (1 - espelhoDosNomes (K := K) N))
      = ((Finset.univ.filter N).card : K) := by
  rw [o_que_o_espelho_empurra_e_o_nome, Matrix.trace_diagonal, Finset.sum_boole]

/-- ★★ Sem Nome o espelho é transparente: o eco devolve tudo como veio. -/
theorem sem_nome_o_espelho_e_transparente (N : ι → Prop) [DecidablePred N] :
    espelhoDosNomes (K := K) N = 1 ↔ ∀ x, ¬ N x := by
  constructor
  · intro h x hx
    have e := congrFun (congrFun h x) x
    simp [espelhoDosNomes, hx] at e
    norm_num at e
  · intro h
    rw [espelhoDosNomes, ← Matrix.diagonal_one]
    congr 1
    funext x
    simp [h x]

end Nomes

end

end TGLExt.OEspelhoEAFronteira
