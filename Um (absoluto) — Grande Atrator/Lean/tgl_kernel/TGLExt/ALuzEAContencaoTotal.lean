import TGLExt.AFitaEARessonancia
import TGLExt.OMeioDaContencao
import TGLExt.OChaoEOConfinamento

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A luz é a contenção total; o atrator é o que a contenção não exclui   [TGLExt — v421]

Texto do operador (28/12/2026), seções 4 a 6: «a ressonância é contenção … a luz,
`spec(Δ) = {1}`, é a contenção total: o nome é o estado»; «o atrator é o que o sistema recusa
ser … unicidade = maximalidade da contenção»; síntese: «a contenção é a condição do poder — e o
poder é o que ela torna possível».

## O que se tipa

* ★★★ `o_atrator_e_o_que_a_contencao_nao_exclui`: com um estacionário fiel `ρ`, os
  estacionários são EXATAMENTE `X·ρ` com `X` no comutante dos cortes `{H, L_k, L_kᴴ}`. O
  comutante é o esconderijo (o que nenhum corte separa); o atrator é o que sobra dele.
* ★★ `mais_cortes_menos_esconderijo` e ★★★ `a_unicidade_e_herdada_por_mais_contencao`: pôr
  cortes só encolhe o comutante; se uma família de cortes já fixa o atrator, toda família maior
  também. Com o teorema do PR 17 (`o_atrator_e_unico_sse_nao_ha_esconderijo`), único ⇔
  comutante = ℂ·1: unicidade = contenção máxima (nenhum esconderijo).
* ★★★ `a_luz_nao_paga_corte_normal`: `c·1` é estacionária para TODO Lindblad de cortes
  normais (`LᴴL = LLᴴ`), com qualquer Hamiltoniano — a luz é contida por todo corte.
* ★★★ `so_a_luz_nao_paga_os_dois_cortes`: no psíon, um estado fixo pelos dois cortes
  `√betatgl·Pz` e `√betatgl·Px` é múltiplo de `1` — e só ele.
* ★★★★ `a_luz_e_a_contencao_total`: para `ρ` fiel de traço um no psíon, são equivalentes:
  (i) `ρ` é o atrator das duas leituras; (ii) `Δ_ρ = id` (`spec(Δ) = {1}`: a fita não anda);
  (iii) `ρ = ½·1`. Na luz, todo `y ≠ 0` é linha, e a linha é `1`: o nome é o estado.
* ★★ `a_luz_nao_custa_nada`: o fluxo de todo corte idempotente e o fluxo das duas leituras
  deixam `c·1` parada em todo tempo.

## Paredes (ditas)

* ★★★ `o_decaimento_leva_ao_chao_e_nao_a_luz`: a luz é contenção total SÓ para cortes normais.
  O salto de decaimento `σ⁻ = |0⟩⟨1|` (não normal) não fixa `½·1`; o que ele fixa é o chão
  `Pz = |0⟩⟨0|`. «A luz é o atrator» é teorema para os cortes de leitura, não para todo corte.
* A unicidade como contenção máxima é tipada como MONOTONIA (mais cortes ⇒ menos comutante) e
  pelo critério do PR 17; a forma de bicomutante («os cortes geram toda a álgebra») não é
  tipada aqui.

## A síntese

★★★★ `a_contencao_e_a_condicao_do_poder` junta, num só enunciado, os quatro módulos: o nome
pede chão E discreto (o chão sozinho não basta); corte idempotente ⇔ perda controlada; as duas
leituras convergem à luz; sem preço não há atrator, com preço o atrator é único, e a taxa some
nos dois extremos de `betatgl` e é máxima no meio; único ⇔ sem esconderijo; a luz é a
contenção total.

O acoplamento é sempre `betatgl`. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.ALuzEAContencaoTotal

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OGravitonEAImagemDaLeitura
open TGLExt.AMaquinaEOGeradorImpresso TGLExt.OParLigadoEOSuperoperadorDeLeitura
open TGLExt.OAtratorSemEsconderijo TGLExt.OCorteEAPerdaControlada TGLExt.OMeioDaContencao
open TGLExt.OChaoEOConfinamento TGLExt.AFitaEARessonancia
open scoped ComplexOrder

noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 1. O atrator é o que a contenção não exclui -/

/-- ★★★ O ATRATOR É O QUE A CONTENÇÃO NÃO EXCLUI: havendo um estacionário fiel `ρ`, um estado é
    estacionário se e somente se é `X·ρ` com `X` no comutante de `{H, L_k, L_kᴴ}`. -/
theorem o_atrator_e_o_que_a_contencao_nao_exclui (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (σ : Matrix ι ι ℂ) :
    lind H L σ = 0 ↔ ∃ X : Matrix ι ι ℂ, NoComutante H L X ∧ σ = X * ρ := by
  have hfix : ∀ X : LinearMap.ker (lindDualL H L), NoComutante H L X.1 := by
    intro X
    have hX : lindDual H L X.1 = 0 := X.2
    exact (os_fixos_do_dual_sao_o_comutante H hH L ρ hρ hst X.1).mp hX
  have hmem : ∀ X : LinearMap.ker (lindDualL H L), X.1 * ρ ∈ LinearMap.ker (lindL H L) := by
    intro X
    rw [LinearMap.mem_ker, lindL_apply,
      o_comutante_leva_estacionario_em_estacionario H L X.1 ρ (hfix X), hst, Matrix.mul_zero]
  constructor
  · intro hσ
    let φ : LinearMap.ker (lindDualL H L) →ₗ[ℂ] LinearMap.ker (lindL H L) :=
      { toFun := fun X => ⟨X.1 * ρ, hmem X⟩
        map_add' := fun X Y => Subtype.ext (by simp [Matrix.add_mul])
        map_smul' := fun c X => Subtype.ext (by simp [Matrix.smul_mul]) }
    have hinj : Function.Injective φ := by
      intro X Y hXY
      have h : X.1 * ρ = Y.1 * ρ := congrArg Subtype.val hXY
      exact Subtype.ext ((hρ.isUnit.mul_left_inj).mp h)
    have hdim : Module.finrank ℂ (LinearMap.ker (lindDualL H L))
        = Module.finrank ℂ (LinearMap.ker (lindL H L)) :=
      (os_nucleos_tem_a_mesma_dimensao (lindL H L) (lindDualL H L)
        (fun X ρ => o_dual_e_o_transposto_pelo_traco H L X ρ)).symm
    have hsurj := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hdim).mp hinj
    obtain ⟨X, hX⟩ := hsurj ⟨σ, LinearMap.mem_ker.mpr hσ⟩
    exact ⟨X.1, hfix X, (congrArg Subtype.val hX).symm⟩
  · rintro ⟨X, hX, rfl⟩
    rw [o_comutante_leva_estacionario_em_estacionario H L X ρ hX, hst, Matrix.mul_zero]

/-- ★★ MAIS CORTES, MENOS ESCONDERIJO: o que comuta com uma família maior de cortes comuta com
    toda subfamília. -/
theorem mais_cortes_menos_esconderijo {m' : ℕ} (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (e : Fin m' → Fin m) (X : Matrix ι ι ℂ) (h : NoComutante H L X) :
    NoComutante H (L ∘ e) X :=
  ⟨h.1, fun k => h.2 (e k)⟩

/-- ★★★ A UNICIDADE É HERDADA POR MAIS CONTENÇÃO: se uma subfamília de cortes já não deixa
    esconderijo, a família inteira também não. -/
theorem a_unicidade_e_herdada_por_mais_contencao {m' : ℕ} (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (e : Fin m' → Fin m)
    (h : ∀ X : Matrix ι ι ℂ, NoComutante H (L ∘ e) X → ∃ c : ℂ, X = c • 1) :
    ∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • 1 :=
  fun X hX => h X (mais_cortes_menos_esconderijo H L e X hX)

/-- ★★★ UNICIDADE = CONTENÇÃO MÁXIMA: com um estacionário fiel de traço um, o atrator é único
    se e somente se o esconderijo é o mínimo possível (só `ℂ·1`), e então todo estacionário de
    traço um é `ρ`, por qualquer família maior de cortes que ainda fixe `ρ`. -/
theorem unicidade_e_contencao_maxima {m' : ℕ} (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (e : Fin m' → Fin m) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) (hst' : lind H (L ∘ e) ρ = 0)
    (huniq : ∀ σ : Matrix ι ι ℂ, lind H (L ∘ e) σ = 0 → trace σ = 1 → σ = ρ) :
    ∀ σ : Matrix ι ι ℂ, lind H L σ = 0 → trace σ = 1 → σ = ρ := by
  have hsub := (o_atrator_e_unico_sse_nao_ha_esconderijo H hH (L ∘ e) ρ hρ hρt hst').mp huniq
  exact (o_atrator_e_unico_sse_nao_ha_esconderijo H hH L ρ hρ hρt hst).mpr
    (a_unicidade_e_herdada_por_mais_contencao H L e hsub)

/-! ## 2. A luz não paga corte algum -/

/-- ★★★ A LUZ NÃO PAGA CORTE NORMAL: com cortes normais (`LᴴL = LLᴴ`) e qualquer Hamiltoniano,
    `c·1` é estacionária. -/
theorem a_luz_nao_paga_corte_normal (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ * L k = L k * (L k)ᴴ) (c : ℂ) : lind H L (c • 1) = 0 := by
  unfold lind
  have h1 : H * (c • (1 : Matrix ι ι ℂ)) - (c • (1 : Matrix ι ι ℂ)) * H = 0 := by
    rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul, sub_self]
  have h2 : ∀ k, geradorDe (L k) (c • 1) = 0 := by
    intro k
    unfold geradorDe
    rw [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.one_mul, hL k]
    module
  rw [h1, Finset.sum_eq_zero (fun k _ => h2 k), smul_zero, add_zero]

/-- Um corte autoadjunto é normal. -/
theorem o_corte_autoadjunto_e_normal (C : Matrix ι ι ℂ) (hH : Cᴴ = C) : Cᴴ * C = C * Cᴴ := by
  rw [hH]

/-- O gerador de um corte idempotente se anula exatamente no que comuta com o corte. -/
theorem o_corte_fixa_o_que_comuta (C : Matrix ι ι ℂ) (hC : C * C = C) (hH : Cᴴ = C) (s : ℝ)
    (hs : s ≠ 0) (σ : Matrix ι ι ℂ) :
    geradorDe ((s : ℂ) • C) σ = 0 ↔ C * σ = σ * C := by
  rw [o_gerador_do_corte_idempotente C hC hH s σ, ← a_leitura_fixa_o_que_comuta C hC σ]
  have hk : ((s ^ 2 / 2 : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (div_ne_zero (pow_ne_zero 2 hs) two_ne_zero)
  rw [smul_eq_zero, sub_eq_zero]
  exact ⟨fun h => h.resolve_left hk, fun h => Or.inr h⟩

/-- ★★★ SÓ A LUZ NÃO PAGA OS DOIS CORTES: no psíon, um estado é fixo pelos cortes `s·Pz` e
    `s·Px` (`s ≠ 0`; no kernel `s = √betatgl`) se e somente se é múltiplo de `1`. -/
theorem so_a_luz_nao_paga_os_dois_cortes (s : ℝ) (hs : s ≠ 0) (σ : Matrix Bool Bool ℂ) :
    (geradorDe ((s : ℂ) • Pz) σ = 0 ∧ geradorDe ((s : ℂ) • Px) σ = 0) ↔
      ∃ c : ℂ, σ = c • 1 := by
  rw [o_corte_fixa_o_que_comuta Pz Pz_idem Pz_herm s hs,
    o_corte_fixa_o_que_comuta Px Px_idem Px_herm s hs]
  constructor
  · rintro ⟨hz, hx⟩
    exact duas_leituras_sem_esconderijo σ hz.symm hx.symm
  · rintro ⟨c, rfl⟩
    constructor <;> simp [Matrix.mul_smul, Matrix.smul_mul]

/-! ## 3. A luz é a contenção total: `spec(Δ) = {1}`, o nome é o estado -/

/-- O traço fixa o múltiplo: `tr(c·1) = 1` no psíon dá `c = ½`. -/
theorem o_traco_fixa_a_luz (c : ℂ) (h : trace (c • (1 : Matrix Bool Bool ℂ)) = 1) :
    c • (1 : Matrix Bool Bool ℂ) = umAbsoluto := by
  simp only [Matrix.trace, Matrix.diag, Fintype.sum_bool, Matrix.smul_apply,
    Matrix.one_apply_eq, smul_eq_mul, mul_one] at h
  have hc : c = 1 / 2 := by linear_combination h / 2
  rw [hc]
  rfl

/-- Na luz o modular é a identidade. -/
theorem na_luz_o_modular_e_a_identidade (y : Matrix Bool Bool ℂ) :
    TGLExt.Delta umAbsoluto y = y := by
  have h := na_luz_a_fita_e_constante (n := Bool) (c := (1 / 2 : ℂ)) (by norm_num) y 1
  simpa [travessia, umAbsoluto] using h

/-- Um estado fiel cujo modular é a identidade comuta com tudo. -/
theorem o_modular_trivial_comuta_com_tudo (ρ : Matrix Bool Bool ℂ) (hρ : ρ.PosDef)
    (h : ∀ y, TGLExt.Delta ρ y = y) (y : Matrix Bool Bool ℂ) : ρ * y = y * ρ := by
  have hdet : IsUnit ρ.det := (Matrix.isUnit_iff_isUnit_det ρ).mp hρ.isUnit
  have hy : ρ * y * ρ⁻¹ = y := h y
  calc ρ * y = ρ * y * (ρ⁻¹ * ρ) := by rw [Matrix.nonsing_inv_mul ρ hdet, Matrix.mul_one]
    _ = ρ * y * ρ⁻¹ * ρ := by rw [Matrix.mul_assoc (ρ * y)]
    _ = y * ρ := by rw [hy]

/-- ★★★★ A LUZ É A CONTENÇÃO TOTAL. Para `ρ` fiel de traço um no psíon (e `betatgl > 0`), são
    equivalentes: (i) `ρ` é estacionário das duas leituras; (ii) o modular de `ρ` é a
    identidade (`spec(Δ) = {1}`, a fita não anda); (iii) `ρ = ½·1`. E na luz todo `y ≠ 0` é uma
    linha, sempre com o nome `1`: o nome é o estado. -/
theorem a_luz_e_a_contencao_total (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix Bool Bool ℂ)
    (hρ : ρ.PosDef) (hρt : trace ρ = 1) :
    ((gerImp Pz betatgl ρ + gerImp Px betatgl ρ = 0) ↔ ρ = umAbsoluto) ∧
      ((∀ y, TGLExt.Delta ρ y = y) ↔ ρ = umAbsoluto) ∧
      (∀ y : Matrix Bool Bool ℂ, y ≠ 0 → Linha umAbsoluto 1 y) ∧
      (∀ (lam : ℂ) (y : Matrix Bool Bool ℂ), Linha umAbsoluto lam y → lam = 1) := by
  refine ⟨⟨fun h => o_um_absoluto_do_psion betatgl hb ρ h hρt, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩
  · rintro rfl
    rw [← lind_das_duas_leituras]
    exact umAbsoluto_estacionario betatgl
  · intro h
    have hcom := o_modular_trivial_comuta_com_tudo ρ hρ h
    obtain ⟨c, hc⟩ := duas_leituras_sem_esconderijo ρ (hcom Pz) (hcom Px)
    rw [hc] at hρt ⊢
    exact o_traco_fixa_a_luz c hρt
  · rintro rfl
    exact na_luz_o_modular_e_a_identidade
  · intro y hy
    exact ⟨hy, by rw [na_luz_o_modular_e_a_identidade, one_smul]⟩
  · intro lam y hl
    have h1 : TGLExt.Delta umAbsoluto y = (1 : ℂ) • y := by
      rw [na_luz_o_modular_e_a_identidade, one_smul]
    exact a_linha_e_unica hl.nao_nula hl.autovetor h1

/-- ★★ A LUZ NÃO CUSTA NADA: o fluxo de todo corte idempotente deixa `c·1` parada. -/
theorem a_luz_nao_custa_nada (C : Matrix ι ι ℂ) (hC : C * C = C) (a b t : ℝ) (c : ℂ) :
    fluxoDe C a b t (c • 1) = c • 1 := by
  have h : leituraDe C (c • 1) = c • 1 :=
    (a_leitura_fixa_o_que_comuta C hC (c • 1)).mpr (by
      rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul])
  unfold fluxoDe
  rw [h, sub_self, smul_zero, add_zero]

/-- ★★ E o fluxo das duas leituras também deixa `c·1` parada, em todo tempo. -/
theorem as_duas_leituras_nao_movem_a_luz (betatgl t : ℝ) (c : ℂ) :
    fluxoDasDuas betatgl t (c • 1) = c • 1 := by
  ext i j
  rw [fluxoDasDuas_apply]
  cases i <;> cases j <;>
    simp [cz, cx, ca, Matrix.trace, Fintype.sum_bool, sz, sx, sa] <;> ring

/-! ## 4. Parede: a luz é contenção total só para cortes normais -/

/-- O salto de decaimento `σ⁻ = |0⟩⟨1|` (leva `true` em `false`). -/
def decaimento : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = false ∧ j = true then 1 else 0)

/-- ★★★ PAREDE: O DECAIMENTO LEVA AO CHÃO E NÃO À LUZ. O salto `σ⁻` não é normal; o seu gerador
    não fixa `½·1` (nem `c·1`, `c ≠ 0`), e fixa o chão `Pz = |0⟩⟨0|`. -/
theorem o_decaimento_leva_ao_chao_e_nao_a_luz :
    decaimentoᴴ * decaimento ≠ decaimento * decaimentoᴴ ∧
      (∀ c : ℂ, c ≠ 0 → geradorDe decaimento (c • 1) ≠ 0) ∧
      geradorDe decaimento Pz = 0 ∧ geradorDe decaimento umAbsoluto ≠ 0 := by
  have hgen : ∀ c : ℂ, geradorDe decaimento (c • 1) false false = c := by
    intro c
    simp [geradorDe, decaimento, Matrix.mul_apply, Fintype.sum_bool, conjTranspose_apply]
  have hluz : ∀ c : ℂ, c ≠ 0 → geradorDe decaimento (c • 1) ≠ 0 := by
    intro c hc h
    have h1 := hgen c
    rw [h] at h1
    exact hc (by simpa using h1.symm)
  refine ⟨?_, hluz, ?_, hluz (1 / 2) (by norm_num)⟩
  · intro h
    have := congrFun (congrFun h false) false
    simp [decaimento, Matrix.mul_apply, Fintype.sum_bool, conjTranspose_apply] at this
  · ext i j
    cases i <;> cases j <;>
      simp [geradorDe, decaimento, Pz, Matrix.mul_apply, Fintype.sum_bool, conjTranspose_apply]

/-! ## 5. A síntese -/

/-- ★★★★ A CONTENÇÃO É A CONDIÇÃO DO PODER. (1) O nome pede chão e discreto; o chão sozinho
    não basta. (2) Corte autoadjunto `s·C`, `s ≠ 0`: perda controlada ⇔ `C² = C`. (3) As duas
    leituras levam todo estado de traço um à luz. (4) Sem preço não há atrator; com preço
    `betatgl > 0` o atrator é único; a taxa some nos dois extremos e é máxima no meio
    (`betatgl = 4ω`). (5) Com estacionário fiel, único ⇔ sem esconderijo, e o atrator é o que a
    contenção não exclui. (6) A luz é a contenção total: `Δ = id`, o nome é o estado. -/
theorem a_contencao_e_a_condicao_do_poder (ω : ℝ) (hω : 0 < ω) :
    -- (1) o chão
    (∀ E : ℕ → ℝ, Confinado E ↔ TemChao E ∧ Discreto E) ∧
    (∀ E : ℕ → ℝ, Confinado E → TemNomeMinimo E) ∧
    (∃ E : ℕ → ℝ, TemChao E ∧ ¬ Discreto E ∧ ¬ TemNomeMinimo E) ∧
    -- (2) o corte
    (∀ C : Matrix Bool Bool ℂ, Cᴴ = C → ∀ s : ℝ, s ≠ 0 →
      ((∃ κ : ℂ, κ ≠ 0 ∧ ∀ ρ, geradorDe ((s : ℂ) • C) ρ = κ • (leituraDe C ρ - ρ)) ↔
        C * C = C)) ∧
    -- (3) a convergência à luz
    (∀ b : ℝ, 0 < b → ∀ ρ : Matrix Bool Bool ℂ, trace ρ = 1 → ∀ i j : Bool,
      Tendsto (fun t => fluxoDasDuas b t ρ i j) atTop (𝓝 (umAbsoluto i j))) ∧
    -- (4) o preço
    (lindPsion 0 ω Px = 0 ∧ Px ≠ umAbsoluto ∧ trace Px = 1) ∧
    (∀ b : ℝ, 0 < b → ∀ σ : Matrix Bool Bool ℂ, lindPsion b ω σ = 0 → trace σ = 1 →
      σ = umAbsoluto) ∧
    Tendsto (fun b => lacuna b ω) (𝓝[>] 0) (𝓝 0) ∧
    Tendsto (fun b => lacuna b ω) atTop (𝓝 0) ∧
    lacuna (4 * ω) ω = ω ∧ (∀ b : ℝ, 0 ≤ b → b ≠ 4 * ω → lacuna b ω < ω) ∧
    -- (5) o atrator
    (∀ (H : Matrix Bool Bool ℂ), Hᴴ = H → ∀ (L : Fin 2 → Matrix Bool Bool ℂ)
      (ρ : Matrix Bool Bool ℂ), ρ.PosDef → trace ρ = 1 → lind H L ρ = 0 →
      ((∀ σ, lind H L σ = 0 → trace σ = 1 → σ = ρ) ↔
        (∀ X, NoComutante H L X → ∃ c : ℂ, X = c • 1)) ∧
      (∀ σ, lind H L σ = 0 ↔ ∃ X, NoComutante H L X ∧ σ = X * ρ)) ∧
    -- (6) a luz
    (∀ y : Matrix Bool Bool ℂ, TGLExt.Delta umAbsoluto y = y) ∧
    (∀ (lam : ℂ) (y : Matrix Bool Bool ℂ), Linha umAbsoluto lam y → lam = 1) := by
  obtain ⟨hp1, hp2, -, hp4, hp5, hp6, hp7⟩ := o_preco_da_contencao ω hω
  obtain ⟨hn1, hn2, hn3, -⟩ := o_nome_pede_as_duas_contencoes
  refine ⟨hn1, hn2, hn3, ?_, ?_, hp1, hp2, hp4, hp5, hp6, hp7, ?_, ?_, ?_⟩
  · intro C hH s hs
    exact a_perda_controlada_sse_o_corte_e_idempotente C hH s hs
  · intro b hb ρ hρ
    exact (as_duas_leituras_convergem_ao_um_absoluto b hb ρ hρ).2.2.1
  · intro H hH L ρ hρ hρt hst
    exact ⟨o_atrator_e_unico_sse_nao_ha_esconderijo H hH L ρ hρ hρt hst,
      fun σ => o_atrator_e_o_que_a_contencao_nao_exclui H hH L ρ hρ hst σ⟩
  · exact na_luz_o_modular_e_a_identidade
  · intro lam y hl
    exact (a_luz_e_a_contencao_total 1 one_pos umAbsoluto umAbsoluto_posDef
      umAbsoluto_traco).2.2.2 lam y hl

end

end TGLExt.ALuzEAContencaoTotal
