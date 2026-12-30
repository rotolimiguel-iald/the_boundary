import TGLExt.OSinalDoTempoSaiDoFluxo
import TGLExt.AAssinaturaEOGrupoDasCunhas

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# Os fluxos modulares das cunhas da luz dão o tempo e a métrica

`OSinalDoTempoSaiDoFluxo` parte da matriz do impulso. Aqui a matriz não é dada: os objetos são só os operadores do kernel no
Fock da luz, o fluxo modular `fluxoDaCunha g` de cada cunha (Bisognano–Wichmann, `bisognano_wichmann_em_toda_cunha`) e as
translações `UF a`.

* ★★★ `o_fluxo_da_cunha_move_o_deslocamento`: `Δ_W^{it} U(a) = U(Λ_W(t) a) Δ_W^{it}`, para toda cunha.
* ★★★★★ `a_metrica_sai_dos_fluxos_modulares`: uma forma nos deslocamentos é guardada pelos fluxos modulares de todas as cunhas
  de um ponto (dito só com os operadores) se e só se é `c·η`. Leitura [ONTO]: o sinal do tempo é lido na teoria modular.
* ★★★★ `o_cociclo_entre_cunhas_transladadas`: `Δ_{W+x}^{it} Δ_{W+y}^{−it} = U((1 − Λ_W(t))(x − y))`: a família do vácuo só lê a
  diferença, e o que ela lê fica no plano da cunha.
* ★★★★★ `o_tempo_e_o_que_as_tres_cunhas_leem`: os deslocamentos lidos pelos cociclos das três cunhas de uma moldura `Λ` são a
  reta de `Λ e_0`. Essa é a perna do tempo.

## Estatuto

Maxwell livre no Minkowski plano: a rede das cunhas é construída com `η`, e os enunciados recuperam
`η`, a menos de escala, só dos operadores [KNOWN: Bisognano e Wichmann, 1975; Buchholz, Dreyer,
Florig e Summers, 2000]. Os fluxos de cunhas diferentes são de álgebras diferentes: `o_cociclo_entre_cunhas_transladadas`
compara dois grupos modulares, não é o cociclo de Connes de dois estados numa álgebra. A escala `c` é a unidade. `AFronteira` não
se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OSinalDoTempoNasCunhasDaLuz

open Matrix ChatgptAudit
open TGLExt.ImportedSQ F1Fecho.MaxwellGlobal F1Fecho.MaxwellLocalization F1Fecho.OrbitalSpatial F1Fecho.OrbitalScreen
open F1Fecho.SpacetimeLorentz TGLExt.CunhasCovariantes
open TGLExt.OImpulsoDaCunha TGLExt.OFluxoModularEOImpulso F1Rede.BosonicFock F1Rede.BosonicFockGroupActions
open TGLExt.OSinalDoTempoSaiDoFluxo

noncomputable section

/-! ## 1. O fluxo de cada cunha move os deslocamentos -/

/-- [DEF] A matriz com que o fluxo modular da cunha `g` move os deslocamentos no tempo `t`: `Λ_g(2πt)`. -/
def matrizDaCunha (g : PoincareEl) (t : ℝ) : Tensor4 := (lorentzDoImpulso g (2 * Real.pi * t)).val.val

theorem unitario_move (h : PoincareEl) (a : Fin 4 → ℝ) :
    (U1 a).trans h.unitary = h.unitary.trans (U1 (h.M.val.val *ᵥ a)) := by
  apply LinearIsometryEquiv.ext
  intro f
  show U1 (fun i => h.b i) (helicityUnitary h.M (U1 a f)) =
    U1 (h.M.val.val *ᵥ a) (U1 (fun i => h.b i) (helicityUnitary h.M f))
  rw [helicityUnitary_U1]
  have e : ∀ u w : Fin 4 → ℝ, ∀ x, U1 u (U1 w x) = U1 (u + w) x := fun u w x => by rw [U1_add]; rfl
  rw [e, e, add_comm]

/-- ★★★ **O FLUXO MODULAR DE CADA CUNHA MOVE OS DESLOCAMENTOS**: `Δ^{it} U(a) = U(Λ(t) a) Δ^{it}`. -/
theorem o_fluxo_da_cunha_move_o_deslocamento (g : PoincareEl) (t : ℝ) (a : Fin 4 → ℝ) (v : F) :
    fluxoDaCunha g t (UF a v) = UF (matrizDaCunha g t *ᵥ a) (fluxoDaCunha g t v) := by
  have h := congrArg gamma (unitario_move (impulso g (2 * Real.pi * t)) a)
  rw [gamma_trans, gamma_trans, ← fluxo_e_impulso] at h
  exact congrArg (fun e : F ≃ₗᵢ[ℂ] F => e v) h

/-- As translações do Fock são distintas para deslocamentos distintos. -/
theorem translacao_injetiva {a b : Fin 4 → ℝ} (h : ∀ v, UF a v = UF b v) : a = b := by
  refine ChatgptAudit.WignerRapidityMeasure016.orbitalTranslation_injective (E := Fib) 0 le_rfl ?_
  apply ContinuousLinearMap.ext
  intro f
  have h1 := h (oneParticle f)
  have h2 : oneParticle (U1 a f) = oneParticle (U1 b f) :=
    (gamma_oneParticle (U1 a) f).symm.trans (h1.trans (gamma_oneParticle (U1 b) f))
  exact oneParticle.injective h2

/-- A matriz da cunha é a única que o fluxo modular admite. -/
theorem a_matriz_e_do_fluxo (g : PoincareEl) (t : ℝ) (a a' : Fin 4 → ℝ) :
    (∀ v, fluxoDaCunha g t (UF a v) = UF a' (fluxoDaCunha g t v)) ↔ a' = matrizDaCunha g t *ᵥ a := by
  constructor
  · intro h
    refine translacao_injetiva fun v => ?_
    have h1 := h ((fluxoDaCunha g t).symm v)
    have h2 := o_fluxo_da_cunha_move_o_deslocamento g t a ((fluxoDaCunha g t).symm v)
    rw [LinearIsometryEquiv.apply_symm_apply] at h1 h2
    exact h1.symm.trans h2
  · rintro rfl v
    exact o_fluxo_da_cunha_move_o_deslocamento g t a v

/-! ## 2. As três cunhas de uma moldura -/

/-- [DEF] A troca do eixo `1` com o eixo `i + 1`. -/
def troca (i : Fin 3) : Tensor4 := fun a b => if a = Equiv.swap 1 i.succ b then 1 else 0

theorem troca_lorentz (i : Fin 3) : IsLorentz (troca i) := by
  unfold IsLorentz
  ext a b
  fin_cases i <;> fin_cases a <;> fin_cases b <;>
    simp [troca, eta4, Matrix.mul_apply, Matrix.diagonal_apply, Equiv.swap_apply_def]

theorem troca_troca (i : Fin 3) : troca i * troca i = 1 := by
  ext a b
  fin_cases i <;> fin_cases a <;> fin_cases b <;>
    simp [troca, Matrix.mul_apply, Equiv.swap_apply_def]

/-- [DEF] A troca como elemento do grupo das cunhas. -/
def trocaDasCunhas (i : Fin 3) : generatedLorentz :=
  ⟨⟨troca i, troca_lorentz i⟩, (TGLExt.AAssinaturaEOGrupoDasCunhas.o_grupo_das_cunhas_e_o_ortocrono _).mpr (by
    show 0 < troca i 0 0
    fin_cases i <;> simp [troca, Equiv.swap_apply_def])⟩

/-- [DEF] A CUNHA do eixo `i` da moldura `Λ` com vértice em `x`. -/
def cunhaDaMoldura (Λ : generatedLorentz) (x : Spacetime) (i : Fin 3) : PoincareEl := ⟨Λ * trocaDasCunhas i, x⟩

theorem troca_do_impulso (i : Fin 3) (χ : ℝ) : troca i * boostMat χ = impulsoNoEixo i χ * troca i := by
  ext a b
  fin_cases i <;> fin_cases a <;> fin_cases b <;>
    simp [troca, impulsoNoEixo, boostMat, Matrix.mul_apply, Fin.sum_univ_four, Equiv.swap_apply_def]

/-- O fluxo modular da cunha `i` da moldura `Λ` é o impulso do eixo `i`, na moldura: `Λ_W(t) Λ = Λ·impulso_i(2πt)`. -/
theorem matriz_na_moldura (Λ : generatedLorentz) (x : Spacetime) (i : Fin 3) (t : ℝ) :
    matrizDaCunha (cunhaDaMoldura Λ x i) t * Λ.val.val = Λ.val.val * impulsoNoEixo i (2 * Real.pi * t) := by
  have h : matrizDaCunha (cunhaDaMoldura Λ x i) t * (Λ.val.val * troca i) =
      (Λ.val.val * troca i) * boostMat (2 * Real.pi * t) :=
    congrArg (fun L : generatedLorentz => L.val.val) (lorentzDoImpulso_mul (cunhaDaMoldura Λ x i) (2 * Real.pi * t))
  calc _ = matrizDaCunha (cunhaDaMoldura Λ x i) t * (Λ.val.val * troca i) * troca i := by
        rw [Matrix.mul_assoc _ _ (troca i), Matrix.mul_assoc _ (troca i), troca_troca, Matrix.mul_one]
    _ = _ := by
        rw [h, Matrix.mul_assoc _ (troca i) (boostMat _), troca_do_impulso, Matrix.mul_assoc _ _ (troca i),
          Matrix.mul_assoc _ (troca i), troca_troca, Matrix.mul_one]

/-! ## 3. A métrica sai dos fluxos modulares -/

/-- [DEF] A FORMA `B` É GUARDADA PELOS FLUXOS MODULARES das cunhas com vértice em `x`. O enunciado só fala dos operadores: se o
fluxo modular de uma cunha leva `U(a)` em `U(a')` e `U(c)` em `U(c')`, então `B(a',c') = B(a,c)`. -/
def GuardadaPelosFluxosModulares (x : Spacetime) (B : Tensor4) : Prop :=
  ∀ (g : PoincareEl), g.b = x → ∀ (t : ℝ) (a a' c c' : Fin 4 → ℝ),
    (∀ v, fluxoDaCunha g t (UF a v) = UF a' (fluxoDaCunha g t v)) →
    (∀ v, fluxoDaCunha g t (UF c v) = UF c' (fluxoDaCunha g t v)) → a' ⬝ᵥ (B *ᵥ c') = a ⬝ᵥ (B *ᵥ c)

/-- ★★★★★ **A MÉTRICA SAI DOS FLUXOS MODULARES.** Em cada ponto, as formas nos deslocamentos guardadas pelos fluxos modulares das
cunhas da luz são exatamente `c·η`, com `c` real. Leitura [ONTO]: o sinal do tempo é lido no vácuo e nas
álgebras das cunhas; a rede das cunhas é a do Minkowski plano, e o enunciado recupera `η`. -/
theorem a_metrica_sai_dos_fluxos_modulares (x : Spacetime) (B : Tensor4) :
    GuardadaPelosFluxosModulares x B ↔ ∃ c : ℝ, B = c • eta4 := by
  constructor
  · intro h
    refine (tres_cunhas_dao_a_metrica B).mp fun i χ => ?_
    have hm : matrizDaCunha (cunhaDaMoldura 1 x i) (χ / (2 * Real.pi)) = impulsoNoEixo i χ := by
      have h1 := matriz_na_moldura 1 x i (χ / (2 * Real.pi))
      have e : ((1 : generatedLorentz).val.val : Tensor4) = 1 := rfl
      rw [e, Matrix.mul_one, Matrix.one_mul, mul_div_cancel₀ _ (by positivity)] at h1
      exact h1
    have k : ∀ a c : Fin 4 → ℝ, (impulsoNoEixo i χ *ᵥ a) ⬝ᵥ (B *ᵥ (impulsoNoEixo i χ *ᵥ c)) = a ⬝ᵥ (B *ᵥ c) := fun a c => by
      rw [← hm]
      exact h (cunhaDaMoldura 1 x i) rfl _ a _ c _ (o_fluxo_da_cunha_move_o_deslocamento _ _ a)
        (o_fluxo_da_cunha_move_o_deslocamento _ _ c)
    ext a b
    have h1 := k (Pi.single a 1) (Pi.single b 1)
    rw [← Matrix.vecMul_transpose, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec] at h1
    rw [← na_base (_ * _) a b, ← na_base B a b, ← h1, Matrix.mul_assoc]
  · rintro ⟨c, rfl⟩ g _ t a a' u u' ha hu
    rw [(a_matriz_e_do_fluxo g t a a').mp ha, (a_matriz_e_do_fluxo g t u u').mp hu]
    refine guarda ?_ a u
    have h1 : (matrizDaCunha g t)ᵀ * eta4 * matrizDaCunha g t = eta4 := (lorentzDoImpulso g (2 * Real.pi * t)).val.2
    rw [Matrix.mul_smul, Matrix.smul_mul, h1]

/-! ## 4. A perna do tempo -/

/-- ★★★★ **O COCICLO ENTRE CUNHAS TRANSLADADAS** só lê a diferença dos pontos: `Δ_{W+x}^{it} Δ_{W+y}^{−it} = U((1 − Λ_W(t))(x − y))`.
A família do vácuo é plana: o deslocamento lido não depende do ponto. -/
theorem o_cociclo_entre_cunhas_transladadas (N : generatedLorentz) (x y : Spacetime) (t : ℝ) (v : F) :
    fluxoDaCunha ⟨N, x⟩ t ((fluxoDaCunha ⟨N, y⟩ t).symm v) =
      UF ((fun i => x i - y i) - matrizDaCunha ⟨N, y⟩ t *ᵥ fun i => x i - y i) v := by
  set d : Fin 4 → ℝ := fun i => x i - y i with hd
  have hu : (PoincareEl.mk N x).unitary = (PoincareEl.mk N y).unitary.trans (U1 d) := by
    apply LinearIsometryEquiv.ext
    intro f
    show U1 (fun i => x i) (helicityUnitary N f) = U1 d (U1 (fun i => y i) (helicityUnitary N f))
    rw [show (fun i => x i) = d + fun i => y i from funext fun i => (sub_add_cancel (x i) (y i)).symm, U1_add]
    rfl
  have hg : gamma (PoincareEl.mk N x).unitary = (gamma (PoincareEl.mk N y).unitary).trans (UF d) := by
    rw [hu, gamma_trans]; rfl
  have hf : ∀ w, fluxoDaCunha ⟨N, x⟩ t w = UF d (fluxoDaCunha ⟨N, y⟩ t ((UF d).symm w)) := fun w => by
    unfold fluxoDaCunha
    rw [hg]
    rfl
  rw [hf, ← UF_neg, o_fluxo_da_cunha_move_o_deslocamento, LinearIsometryEquiv.apply_symm_apply, Matrix.mulVec_neg,
    sub_eq_add_neg, UF_add]
  rfl

/-- ★★★★★ **O TEMPO É O QUE AS TRÊS CUNHAS LEEM.** Os deslocamentos `v` cuja translação `U(v)` é cociclo entre fluxos modulares de
cunhas transladadas, para cada um dos três eixos da moldura `Λ`, são a reta de `Λ e_0`. A perna do tempo não é escolhida entre os
relógios: é a única direção que as três cunhas da moldura leem. -/
theorem o_tempo_e_o_que_as_tres_cunhas_leem (Λ : generatedLorentz) (v : Fin 4 → ℝ) :
    (∀ i, ∃ (t : ℝ) (x y : Spacetime), ∀ ψ,
      fluxoDaCunha (cunhaDaMoldura Λ x i) t ((fluxoDaCunha (cunhaDaMoldura Λ y i) t).symm ψ) = UF v ψ) ↔
      ∃ r : ℝ, v = r • (Λ.val.val *ᵥ Pi.single 0 1) := by
  set D : Tensor4 := (Λ⁻¹).val.val with hD
  have hDL : D * Λ.val.val = 1 := congrArg (fun L : generatedLorentz => L.val.val) (inv_mul_cancel Λ)
  have hLD : Λ.val.val * D = 1 := congrArg (fun L : generatedLorentz => L.val.val) (mul_inv_cancel Λ)
  have hm : ∀ y i t, matrizDaCunha (cunhaDaMoldura Λ y i) t = Λ.val.val * impulsoNoEixo i (2 * Real.pi * t) * D := fun y i t => by
    rw [← matriz_na_moldura Λ y i t, Matrix.mul_assoc, hLD, Matrix.mul_one]
  have hl : ∀ (i : Fin 3) (t : ℝ) (x y : Spacetime) (ψ : F),
      fluxoDaCunha (cunhaDaMoldura Λ x i) t ((fluxoDaCunha (cunhaDaMoldura Λ y i) t).symm ψ) =
        UF ((fun j => x j - y j) - matrizDaCunha (cunhaDaMoldura Λ y i) t *ᵥ fun j => x j - y j) ψ := fun i t x y ψ =>
    o_cociclo_entre_cunhas_transladadas (Λ * trocaDasCunhas i) x y t ψ
  have key : (∀ i, ∃ (t : ℝ) (x y : Spacetime), ∀ ψ,
      fluxoDaCunha (cunhaDaMoldura Λ x i) t ((fluxoDaCunha (cunhaDaMoldura Λ y i) t).symm ψ) = UF v ψ) ↔
      ∀ i, Movido i (D *ᵥ v) := by
    refine forall_congr' fun i => ?_
    constructor
    · rintro ⟨t, x, y, h⟩
      have h1 := translacao_injetiva fun ψ => (hl i t x y ψ).symm.trans (h ψ)
      refine ⟨2 * Real.pi * t, -(D *ᵥ fun j => x j - y j), ?_⟩
      rw [← h1, hm, Matrix.mulVec_sub, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hDL, Matrix.one_mul,
        Matrix.mulVec_neg, Matrix.mulVec_mulVec]
      abel
    · rintro ⟨χ, w, hw⟩
      refine ⟨χ / (2 * Real.pi), WithLp.toLp 2 (-(Λ.val.val *ᵥ w)), 0, fun ψ => ?_⟩
      rw [hl]
      congr 2
      have e : (fun j => (WithLp.toLp 2 (-(Λ.val.val *ᵥ w)) : Spacetime) j - (0 : Spacetime) j) = -(Λ.val.val *ᵥ w) := by
        funext j
        show (-(Λ.val.val *ᵥ w)) j - 0 = _
        rw [sub_zero]
      have hv : v = Λ.val.val *ᵥ (D *ᵥ v) := by rw [Matrix.mulVec_mulVec, hLD, Matrix.one_mulVec]
      rw [e, hv, hw, hm, mul_div_cancel₀ _ (by positivity), Matrix.mulVec_neg, Matrix.mulVec_mulVec, Matrix.mul_assoc _ D,
        hDL, Matrix.mul_one, Matrix.mulVec_sub, Matrix.mulVec_mulVec]
      abel
  rw [key, o_tempo_e_a_reta_que_as_tres_movem]
  constructor
  · rintro ⟨r, hr⟩
    refine ⟨r, ?_⟩
    have h1 := congrArg (Λ.val.val *ᵥ ·) hr
    simpa only [Matrix.mulVec_mulVec, hLD, Matrix.one_mulVec, Matrix.mulVec_smul] using h1
  · rintro ⟨r, rfl⟩
    exact ⟨r, by rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec, hDL, Matrix.one_mulVec]⟩

/-! ## 5. O sentido do tempo -/

/-- ★★★ O SENTIDO DO TEMPO: na reta `r·Λ e_0`, a metade `r ≥ 0` tem energia positiva no vácuo da luz (a condição espectral do
kernel). -/
theorem o_sentido_do_tempo (Λ : generatedLorentz) {r : ℝ} (hr : 0 ≤ r) (f : H1) :
    ∃ G : ℂ → ℂ, DiffContOnCl ℂ G TGLExt.ContratoQGv31.upperHalf ∧
      (∃ C : ℝ, ∀ z : ℂ, 0 ≤ z.im → ‖G z‖ ≤ C) ∧
      ∀ t : ℝ, G t = inner ℂ f (U1 (t • r • (Λ.val.val *ᵥ Pi.single 0 1)) f) := by
  refine oneParticle_positive_energy _ ?_ f
  have h0 : ∀ i, (Λ.val.val *ᵥ Pi.single 0 1) i = Λ.val.val i 0 := fun i => by simp
  have hp : 0 < Λ.val.val 0 0 := (TGLExt.AAssinaturaEOGrupoDasCunhas.o_grupo_das_cunhas_e_o_ortocrono Λ.val).mp Λ.2
  have hc := congrFun (congrFun (show (Λ.val.val)ᵀ * eta4 * Λ.val.val = eta4 from Λ.val.2) 0) 0
  simp [eta4, Matrix.mul_apply, Fin.sum_univ_four, Matrix.diagonal_apply, Matrix.transpose_apply] at hc
  refine ⟨?_, ?_⟩
  · show 0 ≤ (r • (Λ.val.val *ᵥ Pi.single 0 1)) 0
    rw [Pi.smul_apply, h0, smul_eq_mul]; positivity
  · unfold TGL.SpecificAQFT.minkowskiSq
    simp only [Pi.smul_apply, h0, smul_eq_mul]
    nlinarith [sq_nonneg r]

end

end TGLExt.OSinalDoTempoNasCunhasDaLuz
