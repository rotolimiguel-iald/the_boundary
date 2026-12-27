import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Order
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic.Module
import TGLExt.AMaquinaEOGeradorImpresso

/-!
# O atrator sem esconderijo (o Um Absoluto como teorema de Spohn–Frigerio, em dimensão finita)

Leitura [ONTO]: «a unicidade do fim vem da ausência de esconderijo». O Grande Atrator do kernel
(`TheGreatAttractor`) é o observador único: todo estado é entregue à leitura de um mesmo
observador. Este módulo responde à pergunta seguinte: quando o ESTADO final é um só, o mesmo
para todo estado inicial?

Gerador de Lindblad com Hamiltoniano `H = Hᴴ` e saltos `L k` (`k : Fin m`), escrito com o
dissipador do kernel (`OSemigrupoDeLindbladDaFronteira.geradorDe`):
`lind H L ρ = −i[H, ρ] + Σ_k geradorDe (L k) ρ`, e o seu dual pelo traço
`lindDual H L X = i[H, X] + Σ_k (L_kᴴ X L_k − ½{L_kᴴ L_k, X})`.

* `o_dual_e_o_transposto_pelo_traco`: `tr(X · lind ρ) = tr(lindDual X · ρ)`.
* `a_dissipacao_e_um_quadrado`: `lindDual(XᴴX) − Xᴴ lindDual X − lindDual(Xᴴ) X =
  Σ_k [L_k, X]ᴴ [L_k, X]`.
* `o_estado_fiel_nao_ve_um_quadrado_nulo`: `ρ` positivo definido e `tr(C ρ Cᴴ) = 0` ⇒ `C = 0`.
* ★★ `os_fixos_do_dual_sao_o_comutante` (Frigerio, finito): havendo um estado estacionário FIEL,
  `lindDual X = 0` ⇔ `X` comuta com `H`, com cada `L_k` e com cada `L_kᴴ`.
* `os_nucleos_tem_a_mesma_dimensao`: o núcleo de `lind` e o de `lindDual` têm a mesma dimensão.
* ★★★ `o_atrator_e_unico_sse_nao_ha_esconderijo`: havendo um estado estacionário fiel `ρ` de
  traço um, TODO `σ` com `lind σ = 0` e `tr σ = 1` é igual a `ρ` SE E SOMENTE SE todo `X` que
  comuta com `H`, `L_k`, `L_kᴴ` é múltiplo da identidade.
* `o_comutante_leva_estacionario_em_estacionario`: `X` no comutante e `ρ` estacionário ⇒ `X ρ`
  estacionário (de onde sai o «somente se»).

Fiação com o gerador impresso (`AMaquinaEOGeradorImpresso.gerImp`, salto `√(2·betatgl)·(1 − P)`):

* `o_gerador_impresso_e_um_lindblad`: `gerImp P betatgl = lind 0 ![saltoDe P 0 √(2·betatgl)]`.
* ★★ `a_leitura_do_par_sozinha_tem_esconderijo`: com `P` idempotente autoadjunto, `P` está no
  comutante do gerador impresso; `P` e `1 − P` são ambos estacionários. Com `0 ≠ P ≠ 1` o fim
  NÃO é único: há um atrator por setor de `P`.
* Em `M2` (um psíon): a leitura do bit `Pz` e a leitura da fase `Px`. ★★ `duas_leituras_sem_esconderijo`:
  o comutante de `{Pz, Px}` só tem múltiplos da identidade. ★★★ `o_um_absoluto_do_psion`: o
  gerador `gerImp Pz betatgl + gerImp Px betatgl` (betatgl > 0) tem UM só estado estacionário
  de traço um, e ele é `½·1`.
* ★★★ `o_um_absoluto_e_o_par_ligado_visto_de_um_lado`: `½·1` é o estado do vetor `Ω = Φ⁺`
  (`OJDeTomitaNoVetorDeBell`) restrito à álgebra de um lado: `⟪Ω, (a ⊗ 1) Ω⟫ = tr(½·1 · a)`.

O que NÃO está aqui. A convergência (todo estado inicial TENDE ao estado único) pede o espectro
de `lind` no eixo imaginário e não é tipada; o que está provado é a unicidade do estacionário
(e, pela fiação, o caso do gerador impresso, cujo fluxo explícito o kernel já tem). O caso de
dimensão infinita (`K` não limitado) não é tocado. Que `Pz` e `Px` sejam as leituras da
natureza é leitura, não teorema. [KNOWN: Spohn 1977; Frigerio 1978.] `AFronteira` segue
[OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false

namespace TGLExt.OAtratorSemEsconderijo

open Matrix
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OGravitonEAImagemDaLeitura
open TGLExt.AMaquinaEOGeradorImpresso
open scoped ComplexOrder

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 1. O gerador e o seu dual -/

/-- O dissipador dual de um salto: `Lᴴ X L − ½ (Lᴴ L X + X Lᴴ L)`. -/
noncomputable def dualDe (L X : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Lᴴ * X * L - (1 / 2 : ℂ) • (Lᴴ * L * X + X * (Lᴴ * L))

/-- O gerador de Lindblad com Hamiltoniano `H` e saltos `L k`. -/
noncomputable def lind (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    Matrix ι ι ℂ :=
  (-Complex.I) • (H * ρ - ρ * H) + ∑ k, geradorDe (L k) ρ

/-- O dual do gerador (imagem de Heisenberg). -/
noncomputable def lindDual (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (X : Matrix ι ι ℂ) :
    Matrix ι ι ℂ :=
  Complex.I • (H * X - X * H) + ∑ k, dualDe (L k) X

theorem geradorDe_add (L ρ σ : Matrix ι ι ℂ) :
    geradorDe L (ρ + σ) = geradorDe L ρ + geradorDe L σ := by
  unfold geradorDe
  simp only [Matrix.mul_add, Matrix.add_mul]
  module

theorem geradorDe_smul (L ρ : Matrix ι ι ℂ) (c : ℂ) :
    geradorDe L (c • ρ) = c • geradorDe L ρ := by
  unfold geradorDe
  simp only [Matrix.mul_smul, Matrix.smul_mul]
  module

theorem dualDe_add (L X Y : Matrix ι ι ℂ) : dualDe L (X + Y) = dualDe L X + dualDe L Y := by
  unfold dualDe
  simp only [Matrix.mul_add, Matrix.add_mul]
  module

theorem dualDe_smul (L X : Matrix ι ι ℂ) (c : ℂ) : dualDe L (c • X) = c • dualDe L X := by
  unfold dualDe
  simp only [Matrix.mul_smul, Matrix.smul_mul]
  module

/-- `lind` como mapa linear. -/
noncomputable def lindL (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun := lind H L
  map_add' ρ σ := by
    unfold lind
    simp only [geradorDe_add, Finset.sum_add_distrib, Matrix.mul_add, Matrix.add_mul]
    module
  map_smul' c ρ := by
    unfold lind
    simp only [geradorDe_smul, ← Finset.smul_sum, Matrix.mul_smul, Matrix.smul_mul,
      RingHom.id_apply]
    module

/-- `lindDual` como mapa linear. -/
noncomputable def lindDualL (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun := lindDual H L
  map_add' X Y := by
    unfold lindDual
    simp only [dualDe_add, Finset.sum_add_distrib, Matrix.mul_add, Matrix.add_mul]
    module
  map_smul' c X := by
    unfold lindDual
    simp only [dualDe_smul, ← Finset.smul_sum, Matrix.mul_smul, Matrix.smul_mul,
      RingHom.id_apply]
    module

@[simp] theorem lindL_apply (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    lindL H L ρ = lind H L ρ := rfl

@[simp] theorem lindDualL_apply (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) : lindDualL H L X = lindDual H L X := rfl

/-- Um salto: o dissipador e o seu dual são transpostos pelo traço. -/
theorem traco_do_salto (L X ρ : Matrix ι ι ℂ) :
    trace (X * geradorDe L ρ) = trace (dualDe L X * ρ) := by
  unfold geradorDe dualDe
  have e1 : trace (X * (L * ρ * Lᴴ)) = trace (Lᴴ * X * L * ρ) := by
    rw [show X * (L * ρ * Lᴴ) = (X * L * ρ) * Lᴴ by simp only [Matrix.mul_assoc],
      Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  have e2 : trace (X * (Lᴴ * L * ρ)) = trace (X * (Lᴴ * L) * ρ) := by
    simp only [Matrix.mul_assoc]
  have e3 : trace (X * (ρ * (Lᴴ * L))) = trace (Lᴴ * L * X * ρ) := by
    rw [show X * (ρ * (Lᴴ * L)) = (X * ρ) * (Lᴴ * L) by simp only [Matrix.mul_assoc],
      Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_add,
    Matrix.add_mul, Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_add, smul_eq_mul]
  rw [e1, e2, e3]
  ring

/-- O Hamiltoniano: `−i[H, ·]` e `i[H, ·]` são transpostos pelo traço. -/
theorem traco_do_hamiltoniano (H X ρ : Matrix ι ι ℂ) :
    trace (X * ((-Complex.I) • (H * ρ - ρ * H))) = trace ((Complex.I • (H * X - X * H)) * ρ) := by
  have e1 : trace (X * (ρ * H)) = trace (H * X * ρ) := by
    rw [show X * (ρ * H) = (X * ρ) * H by simp only [Matrix.mul_assoc], Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  have e2 : trace (X * (H * ρ)) = trace (X * H * ρ) := by simp only [Matrix.mul_assoc]
  simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul, Matrix.trace_smul,
    Matrix.trace_sub, smul_eq_mul]
  rw [e1, e2]
  ring

/-- ★ O dual é o transposto pelo traço: `tr(X · lind ρ) = tr(lindDual X · ρ)`. -/
theorem o_dual_e_o_transposto_pelo_traco (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X ρ : Matrix ι ι ℂ) : trace (X * lind H L ρ) = trace (lindDual H L X * ρ) := by
  unfold lind lindDual
  rw [Matrix.mul_add, Matrix.add_mul, Matrix.trace_add, Matrix.trace_add,
    traco_do_hamiltoniano, Matrix.mul_sum, Matrix.sum_mul, Matrix.trace_sum, Matrix.trace_sum]
  congr 1
  exact Finset.sum_congr rfl (fun k _ => traco_do_salto (L k) X ρ)

/-! ## 2. A dissipação é um quadrado -/

theorem a_dissipacao_de_um_salto (L X : Matrix ι ι ℂ) :
    dualDe L (Xᴴ * X) - Xᴴ * dualDe L X - dualDe L Xᴴ * X
      = (L * X - X * L)ᴴ * (L * X - X * L) := by
  unfold dualDe
  simp only [conjTranspose_sub, conjTranspose_mul, Matrix.mul_sub, Matrix.sub_mul,
    Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_assoc]
  module

theorem a_dissipacao_do_hamiltoniano (H X : Matrix ι ι ℂ) :
    Complex.I • (H * (Xᴴ * X) - Xᴴ * X * H) - Xᴴ * (Complex.I • (H * X - X * H))
      - Complex.I • (H * Xᴴ - Xᴴ * H) * X = 0 := by
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_assoc]
  module

/-- ★ `lindDual(XᴴX) − Xᴴ lindDual X − lindDual(Xᴴ) X = Σ_k [L_k, X]ᴴ [L_k, X]`. -/
theorem a_dissipacao_e_um_quadrado (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) :
    lindDual H L (Xᴴ * X) - Xᴴ * lindDual H L X - lindDual H L Xᴴ * X
      = ∑ k, (L k * X - X * L k)ᴴ * (L k * X - X * L k) := by
  have hH := a_dissipacao_do_hamiltoniano H X
  have hk : ∀ k, dualDe (L k) (Xᴴ * X) - Xᴴ * dualDe (L k) X - dualDe (L k) Xᴴ * X
      = (L k * X - X * L k)ᴴ * (L k * X - X * L k) := fun k => a_dissipacao_de_um_salto (L k) X
  rw [← Finset.sum_congr rfl (fun k _ => hk k)]
  unfold lindDual
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Matrix.mul_add, Matrix.add_mul,
    Matrix.mul_sum, Matrix.sum_mul]
  rw [← sub_eq_zero] at hH ⊢
  rw [sub_zero] at hH
  calc _ = (Complex.I • (H * (Xᴴ * X) - Xᴴ * X * H) - Xᴴ * (Complex.I • (H * X - X * H))
              - Complex.I • (H * Xᴴ - Xᴴ * H) * X) := by abel
    _ = 0 := hH

/-- O dual guarda o adjunto quando `H` é autoadjunto. -/
theorem o_dual_guarda_o_adjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) : lindDual H L Xᴴ = (lindDual H L X)ᴴ := by
  have hhalf : star (1 / 2 : ℂ) = 1 / 2 := by
    rw [star_div₀, star_one, star_ofNat]
  unfold lindDual dualDe
  simp only [conjTranspose_add, conjTranspose_sum, conjTranspose_smul, conjTranspose_sub,
    conjTranspose_mul, conjTranspose_conjTranspose, hH, Complex.star_def, Complex.conj_I, hhalf,
    Matrix.mul_assoc]
  congr 1
  · module
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [show (starRingEnd ℂ) (1 / 2 : ℂ) = 1 / 2 from hhalf]
    module

/-! ## 3. O estado fiel não vê um quadrado nulo -/

/-- ★ Com `ρ` positivo definido, `tr(C ρ Cᴴ) = 0` obriga `C = 0`. -/
theorem o_estado_fiel_nao_ve_um_quadrado_nulo {ρ C : Matrix ι ι ℂ} (hρ : ρ.PosDef)
    (h : trace (C * ρ * Cᴴ) = 0) : C = 0 := by
  have hS : (C * ρ * Cᴴ).PosSemidef := hρ.posSemidef.mul_mul_conjTranspose_same C
  have h0 : C * ρ * Cᴴ = 0 := hS.trace_eq_zero_iff.mp h
  have hv : ∀ v : ι → ℂ, Cᴴ *ᵥ v = 0 := by
    intro v
    by_contra hne
    have hpos := hρ.dotProduct_mulVec_pos hne
    have key : star (Cᴴ *ᵥ v) ⬝ᵥ (ρ *ᵥ (Cᴴ *ᵥ v)) = star v ⬝ᵥ ((C * ρ * Cᴴ) *ᵥ v) := by
      rw [star_mulVec, conjTranspose_conjTranspose, ← dotProduct_mulVec, mulVec_mulVec,
        mulVec_mulVec]
    rw [key, h0, zero_mulVec, dotProduct_zero] at hpos
    exact lt_irrefl _ hpos
  have hC : Cᴴ = 0 := by
    ext i j
    have := congrFun (hv (Pi.single j 1)) i
    simpa [mulVec_single_one] using this
  simpa using congrArg conjTranspose hC

/-- `tr(CᴴC ρ) = tr(C ρ Cᴴ)`. -/
theorem traco_do_quadrado (C ρ : Matrix ι ι ℂ) : trace (Cᴴ * C * ρ) = trace (C * ρ * Cᴴ) := by
  rw [Matrix.mul_assoc, Matrix.trace_mul_comm]
  simp only [Matrix.mul_assoc]

/-! ## 4. Os fixos do dual são o comutante (Frigerio, finito) -/

/-- `X` comuta com `H`, com cada salto e com o adjunto de cada salto. -/
def NoComutante (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (X : Matrix ι ι ℂ) : Prop :=
  X * H = H * X ∧ ∀ k, X * L k = L k * X ∧ X * (L k)ᴴ = (L k)ᴴ * X

theorem o_comutante_anula_o_dual (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) (hX : NoComutante H L X) : lindDual H L X = 0 := by
  obtain ⟨hXH, hXL⟩ := hX
  unfold lindDual
  have hk : ∀ k, dualDe (L k) X = 0 := by
    intro k
    obtain ⟨h1, h2⟩ := hXL k
    unfold dualDe
    have a1 : (L k)ᴴ * X * L k = (L k)ᴴ * L k * X := by
      rw [Matrix.mul_assoc, h1, ← Matrix.mul_assoc]
    have a2 : X * ((L k)ᴴ * L k) = (L k)ᴴ * L k * X := by
      rw [← Matrix.mul_assoc, h2, Matrix.mul_assoc, h1, ← Matrix.mul_assoc]
    rw [a1, a2]
    module
  rw [Finset.sum_eq_zero (fun k _ => hk k), hXH]
  simp

/-- ★★ FRIGERIO (finito): havendo um estado estacionário fiel, os fixos do dual são
    exatamente o comutante de `{H, L_k, L_kᴴ}`. -/
theorem os_fixos_do_dual_sao_o_comutante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (X : Matrix ι ι ℂ) : lindDual H L X = 0 ↔ NoComutante H L X := by
  refine ⟨fun hX => ?_, o_comutante_anula_o_dual H L X⟩
  -- passo comum: um fixo do dual comuta com todo salto
  have passo : ∀ Y : Matrix ι ι ℂ, lindDual H L Y = 0 → lindDual H L Yᴴ = 0 →
      ∀ k, L k * Y - Y * L k = 0 := by
    intro Y hY hY' k
    have hsq := a_dissipacao_e_um_quadrado H L Y
    rw [hY, hY', Matrix.mul_zero, Matrix.zero_mul, sub_zero, sub_zero] at hsq
    have htr : trace (lindDual H L (Yᴴ * Y) * ρ) = 0 := by
      rw [← o_dual_e_o_transposto_pelo_traco, hst, Matrix.mul_zero, Matrix.trace_zero]
    rw [hsq, Matrix.sum_mul, Matrix.trace_sum] at htr
    have hnn : ∀ j ∈ Finset.univ,
        0 ≤ trace ((L j * Y - Y * L j)ᴴ * (L j * Y - Y * L j) * ρ) := by
      intro j _
      rw [traco_do_quadrado]
      exact (hρ.posSemidef.mul_mul_conjTranspose_same _).trace_nonneg
    have hz := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp htr k (Finset.mem_univ k)
    rw [traco_do_quadrado] at hz
    exact o_estado_fiel_nao_ve_um_quadrado_nulo hρ hz
  have hX' : lindDual H L Xᴴ = 0 := by
    rw [o_dual_guarda_o_adjunto H hH, hX, conjTranspose_zero]
  have hXX : lindDual H L Xᴴᴴ = 0 := by rw [conjTranspose_conjTranspose]; exact hX
  have c1 := passo X hX hX'
  have c2 := passo Xᴴ hX' hXX
  have hXL : ∀ k, X * L k = L k * X ∧ X * (L k)ᴴ = (L k)ᴴ * X := by
    intro k
    refine ⟨(sub_eq_zero.mp (c1 k)).symm, ?_⟩
    have := congrArg conjTranspose (sub_eq_zero.mp (c2 k))
    simpa [conjTranspose_mul] using this.symm
  have hd : ∀ k, dualDe (L k) X = 0 := by
    intro k
    have h := o_comutante_anula_o_dual 0 (fun _ : Fin 1 => L k) X
      ⟨by simp, fun _ => hXL k⟩
    unfold lindDual at h
    simpa using h
  refine ⟨?_, hXL⟩
  have hc := hX
  unfold lindDual at hc
  rw [Finset.sum_eq_zero (fun k _ => hd k), add_zero] at hc
  have hI : (H * X - X * H) = 0 := by
    have := congrArg (fun M => (-Complex.I) • M) hc
    simpa [smul_smul] using this
  exact (sub_eq_zero.mp hI).symm

/-! ## 5. A dimensão dos núcleos -/

/-- O traço como pareamento: `X ↦ (ρ ↦ tr(X ρ))`. -/
noncomputable def pareamento : Matrix ι ι ℂ →ₗ[ℂ] Module.Dual ℂ (Matrix ι ι ℂ) :=
  (LinearMap.mul ℂ (Matrix ι ι ℂ)).compr₂ (Matrix.traceLinearMap ι ℂ ℂ)

@[simp] theorem pareamento_apply (X ρ : Matrix ι ι ℂ) :
    pareamento X ρ = trace (X * ρ) := rfl

/-- ★ Dois mapas transpostos pelo traço têm núcleos da mesma dimensão. -/
theorem os_nucleos_tem_a_mesma_dimensao (f g : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (h : ∀ X ρ, trace (X * f ρ) = trace (g X * ρ)) :
    Module.finrank ℂ (LinearMap.ker f) = Module.finrank ℂ (LinearMap.ker g) := by
  have hτ : LinearMap.ker (pareamento (ι := ι)) = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro X hX
    ext i j
    have := LinearMap.congr_fun hX (Matrix.single j i 1)
    simpa [pareamento_apply, Matrix.trace_mul_single] using this
  have hτi : Function.Injective (pareamento (ι := ι)) := LinearMap.ker_eq_bot.mp hτ
  have hτs : Function.Surjective (pareamento (ι := ι)) :=
    (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
      (Subspace.dual_finrank_eq).symm).mp hτi
  let e := LinearEquiv.ofBijective (pareamento (ι := ι)) ⟨hτi, hτs⟩
  have hcomm : (pareamento (ι := ι)) ∘ₗ g = f.dualMap ∘ₗ (pareamento (ι := ι)) := by
    refine LinearMap.ext (fun X => LinearMap.ext (fun ρ => ?_))
    simp only [LinearMap.comp_apply, pareamento_apply, LinearMap.dualMap_apply]
    exact (h X ρ).symm
  have h1 : LinearMap.ker g = LinearMap.ker ((pareamento (ι := ι)) ∘ₗ g) :=
    (LinearMap.ker_comp_of_ker_eq_bot g hτ).symm
  have h2 : LinearMap.ker (f.dualMap ∘ₗ (pareamento (ι := ι)))
      = (LinearMap.ker f.dualMap).comap (pareamento (ι := ι)) := LinearMap.ker_comp _ _
  have h3 : Module.finrank ℂ ((LinearMap.ker f.dualMap).comap (pareamento (ι := ι)))
      = Module.finrank ℂ (LinearMap.ker f.dualMap) := by
    have hce : (LinearMap.ker f.dualMap).comap (pareamento (ι := ι))
        = (LinearMap.ker f.dualMap).map (e.symm : Module.Dual ℂ (Matrix ι ι ℂ) →ₗ[ℂ] _) := by
      ext x
      simp only [Submodule.mem_comap, Submodule.mem_map]
      constructor
      · intro hx
        exact ⟨pareamento x, hx, LinearEquiv.ofBijective_symm_apply_apply _ x⟩
      · rintro ⟨y, hy, rfl⟩
        simpa only [LinearEquiv.coe_coe, LinearEquiv.apply_ofBijective_symm_apply] using hy
    rw [hce, LinearEquiv.finrank_map_eq]
  have h4 := LinearMap.finrank_range_add_finrank_ker f
  have h5 := LinearMap.finrank_range_add_finrank_ker f.dualMap
  rw [LinearMap.finrank_range_dualMap_eq_finrank_range, Subspace.dual_finrank_eq] at h5
  rw [h1, hcomm, h2, h3]
  omega

/-! ## 6. O atrator é único se e somente se não há esconderijo -/

theorem lind_um_dual_da_identidade (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    lindDual H L 1 = 0 :=
  o_comutante_anula_o_dual H L 1 ⟨by simp, fun k => ⟨by simp, by simp⟩⟩

/-- ★ O comutante leva estacionário em estacionário: `lind (X ρ) = X · lind ρ`. -/
theorem o_comutante_leva_estacionario_em_estacionario (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (X ρ : Matrix ι ι ℂ) (hX : NoComutante H L X) :
    lind H L (X * ρ) = X * lind H L ρ := by
  obtain ⟨hXH, hXL⟩ := hX
  unfold lind
  rw [Matrix.mul_add, Matrix.mul_sum, Matrix.mul_smul]
  congr 1
  · congr 1
    rw [Matrix.mul_sub, ← Matrix.mul_assoc, ← hXH, Matrix.mul_assoc, Matrix.mul_assoc,
      Matrix.mul_assoc]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    obtain ⟨h1, h2⟩ := hXL k
    unfold geradorDe
    have a1 : L k * (X * ρ) * (L k)ᴴ = X * (L k * ρ * (L k)ᴴ) := by
      rw [← Matrix.mul_assoc, ← h1]; simp only [Matrix.mul_assoc]
    have a2 : (L k)ᴴ * L k * (X * ρ) = X * ((L k)ᴴ * L k * ρ) := by
      rw [← Matrix.mul_assoc, Matrix.mul_assoc (L k)ᴴ, ← h1, ← Matrix.mul_assoc, ← h2]
      simp only [Matrix.mul_assoc]
    have a3 : X * ρ * ((L k)ᴴ * L k) = X * (ρ * ((L k)ᴴ * L k)) := by
      simp only [Matrix.mul_assoc]
    rw [a1, a2, a3, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_add]

/-- ★★★ O ATRATOR É ÚNICO SE E SOMENTE SE NÃO HÁ ESCONDERIJO. Havendo um estado estacionário
    fiel `ρ` de traço um: todo estacionário de traço um é `ρ` ⇔ o comutante de
    `{H, L_k, L_kᴴ}` só tem múltiplos da identidade. -/
theorem o_atrator_e_unico_sse_nao_ha_esconderijo (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    (∀ σ : Matrix ι ι ℂ, lind H L σ = 0 → trace σ = 1 → σ = ρ) ↔
      (∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • 1) := by
  constructor
  · intro huniq X hX
    have hXρ := o_comutante_leva_estacionario_em_estacionario H L X ρ hX
    rw [hst, Matrix.mul_zero] at hXρ
    have hs : lind H L (ρ + (X * ρ - trace (X * ρ) • ρ)) = 0 := by
      have h1 := (lindL H L).map_add ρ (X * ρ - trace (X * ρ) • ρ)
      have h2 := (lindL H L).map_sub (X * ρ) (trace (X * ρ) • ρ)
      have h3 := (lindL H L).map_smul (trace (X * ρ)) ρ
      simp only [lindL_apply] at h1 h2 h3
      rw [h1, h2, h3, hXρ, hst]
      simp
    have ht : trace (ρ + (X * ρ - trace (X * ρ) • ρ)) = 1 := by
      rw [Matrix.trace_add, Matrix.trace_sub, Matrix.trace_smul, hρt, smul_eq_mul, mul_one]
      ring
    have heq := huniq _ hs ht
    have h0 : X * ρ - trace (X * ρ) • ρ = 0 := add_left_cancel (heq.trans (add_zero ρ).symm)
    have hXρ' : X * ρ = (trace (X * ρ) • (1 : Matrix ι ι ℂ)) * ρ := by
      rw [Matrix.smul_mul, Matrix.one_mul]
      exact sub_eq_zero.mp h0
    exact ⟨trace (X * ρ), (hρ.isUnit.mul_left_inj).mp hXρ'⟩
  · intro hcom σ hσ hσt
    have hι : Nonempty ι := by
      by_contra hne
      rw [not_nonempty_iff] at hne
      rw [Matrix.trace, Finset.univ_eq_empty, Finset.sum_empty] at hρt
      exact zero_ne_one hρt
    -- o núcleo do dual é a reta da identidade
    have hne1 : (⟨1, LinearMap.mem_ker.mpr (lind_um_dual_da_identidade H L)⟩ :
        LinearMap.ker (lindDualL H L)) ≠ 0 := by
      intro h
      have h' := congrArg Subtype.val h
      simp only [ZeroMemClass.coe_zero] at h'
      exact one_ne_zero h'
    have hdual : Module.finrank ℂ (LinearMap.ker (lindDualL H L)) = 1 := by
      rw [finrank_eq_one_iff_of_nonzero' _ hne1]
      intro w
      have hw : lindDual H L w.1 = 0 := w.2
      obtain ⟨c, hc⟩ := hcom w.1
        ((os_fixos_do_dual_sao_o_comutante H hH L ρ hρ hst w.1).mp hw)
      exact ⟨c, Subtype.ext (by simp [hc])⟩
    have hprim : Module.finrank ℂ (LinearMap.ker (lindL H L)) = 1 := by
      rw [os_nucleos_tem_a_mesma_dimensao (lindL H L) (lindDualL H L)
        (fun X ρ => o_dual_e_o_transposto_pelo_traco H L X ρ)]
      exact hdual
    have hρne : (⟨ρ, LinearMap.mem_ker.mpr hst⟩ : LinearMap.ker (lindL H L)) ≠ 0 := by
      intro h
      have := congrArg Subtype.val h
      simp only [ZeroMemClass.coe_zero] at this
      rw [this, Matrix.trace_zero] at hρt
      exact zero_ne_one hρt
    obtain ⟨c, hc⟩ := (finrank_eq_one_iff_of_nonzero' _ hρne).mp hprim
      ⟨σ, LinearMap.mem_ker.mpr hσ⟩
    have hcσ : c • ρ = σ := congrArg Subtype.val hc
    have hc1 : c = 1 := by
      have := congrArg trace hcσ
      rw [Matrix.trace_smul, hρt, hσt, smul_eq_mul, mul_one] at this
      exact this
    rw [← hcσ, hc1, one_smul]

/-! ## 7. Fiação: o gerador impresso é um Lindblad, e a leitura do par sozinha tem esconderijo -/

/-- O gerador impresso é o `lind` sem Hamiltoniano com o salto do kernel. -/
theorem o_gerador_impresso_e_um_lindblad (P : Matrix ι ι ℂ) (betatgl : ℝ) (ρ : Matrix ι ι ℂ) :
    gerImp P betatgl ρ = lind 0 ![saltoDe P 0 (Real.sqrt (2 * betatgl))] ρ := by
  simp [lind, gerImp]

theorem o_salto_comuta_com_o_par (P : Matrix ι ι ℂ) (hP : P * P = P) (a b : ℝ) :
    P * saltoDe P a b = saltoDe P a b * P := by
  unfold saltoDe
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub,
    Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, hP]

/-- ★★ A LEITURA DO PAR SOZINHA TEM ESCONDERIJO: `P` está no comutante do gerador impresso, e
    `P` e `1 − P` são ambos estacionários. -/
theorem a_leitura_do_par_sozinha_tem_esconderijo (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    NoComutante 0 ![saltoDe P 0 (Real.sqrt (2 * betatgl))] P ∧
      gerImp P betatgl P = 0 ∧ gerImp P betatgl (1 - P) = 0 := by
  have hs : (saltoDe P 0 (Real.sqrt (2 * betatgl)))ᴴ = saltoDe P 0 (Real.sqrt (2 * betatgl)) :=
    o_salto_e_autoadjunto P hH 0 _
  refine ⟨⟨by simp, fun k => ?_⟩, ?_, ?_⟩
  · rw [Matrix.cons_val_fin_one]
    refine ⟨o_salto_comuta_com_o_par P hP 0 _, ?_⟩
    rw [hs]; exact o_salto_comuta_com_o_par P hP 0 _
  · rw [o_gerador_impresso_e_a_leitura_com_a_taxa P hP hH betatgl hb,
      (a_leitura_fixa_o_que_comuta P hP P).mpr rfl, sub_self, smul_zero]
  · rw [o_gerador_impresso_e_a_leitura_com_a_taxa P hP hH betatgl hb,
      (a_leitura_fixa_o_que_comuta P hP (1 - P)).mpr (by
        simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul]),
      sub_self, smul_zero]

/-! ## 8. Um psíon com duas leituras: o Um Absoluto -/

/-- As matrizes de um psíon (`M2` do kernel). -/
abbrev M2 : Type := Matrix Bool Bool ℂ

/-- A leitura do bit: o projetor em `false`. -/
noncomputable def Pz : M2 := Matrix.of (fun i j => if i = false ∧ j = false then 1 else 0)

/-- A leitura da fase: o projetor em `(|false⟩ + |true⟩)/√2`. -/
noncomputable def Px : M2 := Matrix.of (fun _ _ => (1 / 2 : ℂ))

theorem Pz_idem : Pz * Pz = Pz := by
  ext i j; cases i <;> cases j <;> simp [Pz, Matrix.mul_apply, Fintype.sum_bool]

theorem Px_idem : Px * Px = Px := by
  ext i j; cases i <;> cases j <;> simp [Px, Matrix.mul_apply, Fintype.sum_bool] <;> norm_num

theorem Pz_herm : Pzᴴ = Pz := by
  ext i j; cases i <;> cases j <;> simp [Pz, conjTranspose_apply]

theorem Px_herm : Pxᴴ = Px := by
  ext i j; cases i <;> cases j <;> simp [Px, conjTranspose_apply]

/-- Os dois saltos: a leitura do bit e a leitura da fase, com a taxa `betatgl`. -/
noncomputable def duasLeituras (betatgl : ℝ) : Fin 2 → M2 :=
  ![saltoDe Pz 0 (Real.sqrt (2 * betatgl)), saltoDe Px 0 (Real.sqrt (2 * betatgl))]

theorem lind_das_duas_leituras (betatgl : ℝ) (ρ : M2) :
    lind 0 (duasLeituras betatgl) ρ = gerImp Pz betatgl ρ + gerImp Px betatgl ρ := by
  simp [lind, duasLeituras, gerImp, Fin.sum_univ_two]

/-- Quem comuta com um salto não nulo de `P` comuta com `P`. -/
theorem comuta_com_o_par_do_salto (P X : M2) (s : ℝ) (hs : s ≠ 0)
    (h : X * saltoDe P 0 s = saltoDe P 0 s * X) : X * P = P * X := by
  unfold saltoDe at h
  simp only [Complex.ofReal_zero, zero_smul, zero_add, Matrix.mul_smul, Matrix.smul_mul,
    Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul] at h
  have hs' : (s : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hs
  have h2 : X - X * P = X - P * X := smul_right_injective _ hs' h
  exact sub_right_injective h2

/-- ★★ DUAS LEITURAS SEM ESCONDERIJO: só os múltiplos da identidade comutam com `Pz` e `Px`. -/
theorem duas_leituras_sem_esconderijo (X : M2) (hz : X * Pz = Pz * X) (hx : X * Px = Px * X) :
    ∃ c : ℂ, X = c • 1 := by
  have hXPz : ∀ i j, (X * Pz) i j = if j = false then X i false else 0 := by
    intro i j; cases j <;> simp [Pz, Matrix.mul_apply, Fintype.sum_bool]
  have hPzX : ∀ i j, (Pz * X) i j = if i = false then X false j else 0 := by
    intro i j; cases i <;> simp [Pz, Matrix.mul_apply, Fintype.sum_bool]
  have hXPx : ∀ i j, (X * Px) i j = (1 / 2 : ℂ) * (X i false + X i true) := by
    intro i j; simp [Px, Matrix.mul_apply, Fintype.sum_bool]; ring
  have hPxX : ∀ i j, (Px * X) i j = (1 / 2 : ℂ) * (X false j + X true j) := by
    intro i j; simp [Px, Matrix.mul_apply, Fintype.sum_bool]; ring
  have x01 : X false true = 0 := by
    have h := congrFun (congrFun hz false) true
    rw [hXPz, hPzX] at h
    simpa using h.symm
  have x10 : X true false = 0 := by
    have h := congrFun (congrFun hz true) false
    rw [hXPz, hPzX] at h
    simpa using h
  have hd : X true true = X false false := by
    have h := congrFun (congrFun hx false) true
    rw [hXPx, hPxX] at h
    linear_combination (-2 : ℂ) * h
  refine ⟨X false false, ?_⟩
  ext i j
  cases i <;> cases j <;> simp [x01, x10, hd, Matrix.one_apply]

theorem o_salto_nao_e_nulo (betatgl : ℝ) (hb : 0 < betatgl) : Real.sqrt (2 * betatgl) ≠ 0 := by
  have : 0 < 2 * betatgl := by linarith
  exact (Real.sqrt_pos.mpr this).ne'

/-- O estado `½·1`. -/
noncomputable def umAbsoluto : M2 := (1 / 2 : ℂ) • 1

theorem umAbsoluto_posDef : umAbsoluto.PosDef := by
  have h : umAbsoluto = Matrix.diagonal (fun _ => (1 / 2 : ℂ)) := by
    ext i j; by_cases hij : i = j <;> simp [umAbsoluto, hij, Matrix.one_apply]
  rw [h, Matrix.posDef_diagonal_iff]
  intro _
  norm_num

theorem umAbsoluto_traco : trace umAbsoluto = 1 := by
  simp [umAbsoluto, Matrix.trace_one]
  norm_num

theorem umAbsoluto_estacionario (betatgl : ℝ) : lind 0 (duasLeituras betatgl) umAbsoluto = 0 := by
  have hz := Pz_idem; have hx := Px_idem
  have key : ∀ P : M2, P * P = P → Pᴴ = P → ∀ s : ℝ, geradorDe (saltoDe P 0 s) umAbsoluto = 0 := by
    intro P hP hH s
    have hs : (saltoDe P 0 s)ᴴ = saltoDe P 0 s := o_salto_e_autoadjunto P hH 0 s
    unfold geradorDe umAbsoluto
    rw [hs]
    simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul]
    module
  simp [lind, duasLeituras, Fin.sum_univ_two, key Pz Pz_idem Pz_herm, key Px Px_idem Px_herm]

/-- ★★★ O UM ABSOLUTO DO PSÍON: com as duas leituras e `betatgl > 0`, há UM só estado
    estacionário de traço um, e ele é `½·1`. -/
theorem o_um_absoluto_do_psion (betatgl : ℝ) (hb : 0 < betatgl) (σ : M2)
    (hσ : gerImp Pz betatgl σ + gerImp Px betatgl σ = 0) (hσt : trace σ = 1) :
    σ = umAbsoluto := by
  have huniq := (o_atrator_e_unico_sse_nao_ha_esconderijo 0 (by simp) (duasLeituras betatgl)
    umAbsoluto umAbsoluto_posDef umAbsoluto_traco (umAbsoluto_estacionario betatgl)).mpr (by
      intro X hX
      obtain ⟨_, hXL⟩ := hX
      have h0 := (hXL 0).1
      have h1 := (hXL 1).1
      simp only [duasLeituras, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_fin_one] at h0 h1
      exact duas_leituras_sem_esconderijo X
        (comuta_com_o_par_do_salto Pz X _ (o_salto_nao_e_nulo betatgl hb) h0)
        (comuta_com_o_par_do_salto Px X _ (o_salto_nao_e_nulo betatgl hb) h1))
  exact huniq σ (by rw [lind_das_duas_leituras]; exact hσ) hσt

/-- ★★ Com UMA só leitura (a do bit) o fim não é único: `Pz` e `1 − Pz` são dois estacionários
    de traço um, distintos. -/
theorem com_uma_leitura_ha_dois_fins (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    gerImp Pz betatgl Pz = 0 ∧ gerImp Pz betatgl (1 - Pz) = 0 ∧
      trace Pz = 1 ∧ trace (1 - Pz) = 1 ∧ Pz ≠ 1 - Pz := by
  obtain ⟨_, h1, h2⟩ := a_leitura_do_par_sozinha_tem_esconderijo Pz Pz_idem Pz_herm betatgl hb
  refine ⟨h1, h2, ?_, ?_, ?_⟩
  · simp [Pz, Matrix.trace, Fintype.sum_bool]
  · simp [Pz, Matrix.trace, Fintype.sum_bool, Matrix.one_apply]
  · intro h
    have := congrFun (congrFun h false) false
    simp [Pz] at this

/-- ★★★ O UM ABSOLUTO É O PAR LIGADO VISTO DE UM LADO: o estado do vetor `Ω = Φ⁺` na álgebra
    de um lado é `tr(½·1 · a)`. -/
theorem o_um_absoluto_e_o_par_ligado_visto_de_um_lado (a : M2) :
    inner ℂ TGLExt.OJDeTomitaNoVetorDeBell.Ω (TGLExt.OJDeTomitaNoVetorDeBell.esq a
      TGLExt.OJDeTomitaNoVetorDeBell.Ω) = trace (umAbsoluto * a) := by
  have hr : (starRingEnd ℂ) TGLExt.ABaseDeBellEmH4.r = TGLExt.ABaseDeBellEmH4.r := by
    simp [TGLExt.ABaseDeBellEmH4.r]
  have hrr := TGLExt.ABaseDeBellEmH4.r_mul_r
  simp only [PiLp.inner_apply, Fintype.sum_prod_type, Fintype.sum_bool, RCLike.inner_apply,
    TGLExt.OJDeTomitaNoVetorDeBell.esq_Omega, TGLExt.OJDeTomitaNoVetorDeBell.Omega_apply]
  simp only [umAbsoluto, Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, Matrix.trace,
    Matrix.diag, Fintype.sum_bool, smul_eq_mul]
  simp only [if_true, Bool.false_eq_true, if_false, map_zero, zero_mul, add_zero, zero_add, hr]
  linear_combination (a false false + a true true) * hrr

end TGLExt.OAtratorSemEsconderijo
