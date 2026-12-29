import TGLExt.OH2PorTermoDaLuz
import TGLExt.MaxwellLiteratureBridge
import TGLExt.LightHelicityWigner
import TGLExt.F1Fecho394.ScreenChargeConjugationR2
import TGLExt.F1Fecho394.WeylVacuumCoefficientR2

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 2000000

/-!
# A HELICIDADE DA LUZ DA v406 É TEOREMA, E A PAREDE DE MAXWELL DESCE PARA UMA PARTÍCULA   [TGLExt — v421, 29/12/2026]

Pergunta do operador (29/12/2026): «com isso a gente fecha a helicidade?».

## 1. A helicidade (o que este módulo PROVA)

No contrato, a helicidade é um RÓTULO: `ContratoH2v32.photon_helicity : W.helicity = 1 ∨ W.helicity = -1`, e o certificado de
Fock da v406 (`physicalFockCertificate`) tem rótulo 1 (`o_rotulo_da_luz_da_v406`). A lacuna que o um.py registra desde a v373
(«a helicidade é rótulo no grupo do contrato»; «helicidade sem rotações/PCT no tipo») é que nada ligava o rótulo à ação.

Esta pedra liga. No MESMO `H1 = L²(órbita sem massa, ℂ²)` do certificado, o kernel já tinha (v406, `F1Fecho394`) a
representação de Wigner `helicityUnitary` do grupo de Lorentz gerado, que ESTENDE o boost e as translações do certificado
(`a_representacao_estende_o_certificado`) e age em diagonal na base circular. Aqui se prova:
* ★★★★ `a_helicidade_da_luz_e_mais_menos_um`: para toda transformação própria L, a componente + gira pelo caractere de
  helicidade χ₊₁ = (a + b i)¹ do giro de Wigner (a, b) da tela, e a componente − por χ₋₁ = (a + b i)⁻¹;
* ★★★★ `o_rotulo_e_o_expoente`: o expoente da componente + é o rótulo do certificado;
* ★★★ `o_expoente_da_helicidade_e_unico`: se χ_h = χ₁ em todo giro, h = 1 (rótulo 0 é escalar, 2 é o gráviton: outro caractere);
* ★★ `a_conjugacao_troca_as_helicidades`: a conjugação Θ do kernel (a face PCT na fibra) comuta com a ação e χ₊₁ ↦ χ₋₁.
A covariância da rede física pelo Γ desta representação, no Fock, já estava selada (`K07.Horizon.canonical_one_particle_covariance`,
`K07.Horizon.observer_and_wedge_algebra`). Com isto a helicidade ±1 do fóton é TEOREMA sobre o certificado da v406, não rótulo.
O que NÃO fecha: a localização global (igualdade da cunha e localidade causal da rede compacta, ditas abertas na própria
`PhysicalCompactNetCovarianceR1`) e o tensor de Maxwell: o `MaxwellCertificate` não pede helicidade, pede o tensor.

## 2. A parede de Maxwell desce do Fock para uma partícula

Os estados coerentes W(g)Ω do Fock da v406 (`FieldWeyl.W`, `vacuum_two_weyl`):
* `o_coerente_e_unitario` (‖W(g)Ω‖ = 1), `os_coerentes_separam` (W(g)Ω = W(h)Ω ⇒ g = h), `o_coerente_e_covariante`
  (Γ(u)W(g)Ω = W(ug)Ω), `o_coerente_sente_o_unitario` (⟪W(g)Ω, Γ(u)W(g)Ω⟫ = exp(−‖g‖² + ⟪g, ug⟫));
* ★★★★ `a_energia_modular_do_coerente_e_a_de_uma_particula`: a energia modular do coerente no Fock (`HasModularEnergy` com
  Δ^{it} = Γ(B0(−2πt))) é EXATAMENTE a derivada de ⟪g, B0(−2πt) g⟫ em UMA partícula.
* ★★★★ `o_maxwell_de_uma_particula_da_o_certificado`: toda `MaxwellDeUmaParticula` (uma classe S ⊆ H1 com 0, invariante por
  translações e boosts; um tensor T(g) em S simétrico, conservado, covariante; o elo da carga EM UMA PARTÍCULA,
  2π∫∫λ T(g)_nn = energia de boost de g; e um g com carga ≠ 0) dá um `MaxwellCertificate physicalFockCertificate` cujo
  domínio são os coerentes W(g)Ω, g ∈ S, e cujo tensor neles é T(g) (`o_tensor_no_coerente_e_o_de_uma_particula`); daí
  ★★★★ `o_H3_por_termo_pede_so_maxwell_de_uma_particula` (H3, H3v32 e o import por termo).
A parede que resta é CLÁSSICA, de uma partícula: o tensor de Maxwell da solução clássica de g e a identidade da carga
nula para ela [Casini–Teste–Torroba 2017; Wall 2011, a parte clássica], com um g de carga não nula [Longo 2019]. O tipo
`MaxwellDeUmaParticula` ainda não amarra T à fórmula de Maxwell do campo clássico de g: um T ajustado o habitaria sem ser
o de Maxwell. Por isso os nomes reservados de H3 NÃO são cunhados aqui.

Acoplamento: a helicidade e o domínio de Maxwell são escala-livres; a escala que o acoplamento betatgl fixa no H2 (o
relógio N) passa intacta pelo H3 construído. Sem sorry, sem axiom. PROVADA ≠ CONFIRMADA.
-/

noncomputable section
namespace TGLExt.AHelicidadeEOCoerenteDaLuz
open TGL.SpecificAQFT TGL.ModularRealization TGLExt.ContratoQGv31 TGLExt.ContratoQGv32
open TGLExt.ImportedSQ ChatgptAudit.WignerOrbit016 ChatgptAudit.WignerRapidityMeasure016
open F1Fecho.OrbitalSpatial F1Fecho.OrbitalScreen ORDEM016.D1prime TGLExt.LightHelicity
open F1Fecho.CanonicalFockModularCoreInputR1 (physicalFockCertificate)
open MeasureTheory Filter Matrix Complex Set
open scoped InnerProductSpace

/-! ## 1. A helicidade da luz da v406 -/

/-- o rótulo de helicidade do certificado de Fock da v406. -/
theorem o_rotulo_da_luz_da_v406 : (lightNet physicalFockCertificate).helicity = 1 := rfl

/-- o primeiro coeficiente do giro de Wigner da tela no ponto p (a parte real da fase). -/
def giroA (L : generatedLorentz) (p : MomentumCoordinates) : ℝ :=
  screenCoefficient (lorentzLinear L.val) (inverseRapidityChart 0 (shellAction (L⁻¹).val p))
    (inverseRapidityChart 0 p) 0 0

/-- o segundo coeficiente do giro de Wigner da tela no ponto p (a parte imaginária da fase). -/
def giroB (L : generatedLorentz) (p : MomentumCoordinates) : ℝ :=
  screenCoefficient (lorentzLinear L.val) (inverseRapidityChart 0 (shellAction (L⁻¹).val p))
    (inverseRapidityChart 0 p) 0 1

/-- a fase de transporte do kernel é a fase do fóton do giro de Wigner. -/
theorem a_fase_e_o_giro (L : generatedLorentz) (p : MomentumCoordinates) :
    transportPhase L p = photonPhase (giroA L p) (giroB L p) := rfl

/-- ★★★★ **A HELICIDADE DA LUZ DA v406 É ±1**: no H1 do certificado, para toda transformação de Lorentz própria do grupo
    gerado, a componente + gira pelo caractere χ₊₁ do giro de Wigner da tela e a componente − por χ₋₁. -/
theorem a_helicidade_da_luz_e_mais_menos_um (L : generatedLorentz) (hd : L.val.val.det = 1) (f : H1) :
    helicityUnitary L f =ᵐ[orbitalMeasure 0] fun p =>
      matrixFiberOperator (Matrix.diagonal ![helicityChar 1 (giroA L p) (giroB L p),
        helicityChar (-1) (giroA L p) (giroB L p)]) (f (shellAction (L⁻¹).val p)) := by
  filter_upwards [helicityUnitary_diagonal_ae L hd f, transportPhase_unit_ae L hd] with p hp hu
  refine hp.trans ?_
  have hu' : giroA L p * giroA L p + giroB L p * giroB L p = 1 := by
    rw [a_fase_e_o_giro] at hu
    simpa [photonPhase, Complex.normSq_apply] using hu
  have h1 : helicityChar 1 (giroA L p) (giroB L p) = transportPhase L p := by
    rw [a_fase_e_o_giro]
    unfold helicityChar
    exact zpow_one _
  have h2 : helicityChar (-1) (giroA L p) (giroB L p) = star (transportPhase L p) := by
    rw [← helicity_char_conjugation 1 _ _ hu', h1]
  show matrixFiberOperator (phaseMatrix (transportPhase L p)) (f (shellAction (L⁻¹).val p)) =
    matrixFiberOperator (Matrix.diagonal ![helicityChar 1 (giroA L p) (giroB L p),
      helicityChar (-1) (giroA L p) (giroB L p)]) (f (shellAction (L⁻¹).val p))
  rw [h1, h2]
  rfl

/-- ★★★★ **O RÓTULO É O EXPOENTE**: a componente + gira pelo caractere cujo expoente é o rótulo do certificado, e a
    componente − pelo do rótulo oposto. -/
theorem o_rotulo_e_o_expoente (L : generatedLorentz) (hd : L.val.val.det = 1) (f : H1) :
    helicityUnitary L f =ᵐ[orbitalMeasure 0] fun p =>
      matrixFiberOperator (Matrix.diagonal
        ![helicityChar (lightNet physicalFockCertificate).helicity (giroA L p) (giroB L p),
          helicityChar (-(lightNet physicalFockCertificate).helicity) (giroA L p) (giroB L p)])
        (f (shellAction (L⁻¹).val p)) := by
  rw [o_rotulo_da_luz_da_v406]
  exact a_helicidade_da_luz_e_mais_menos_um L hd f

/-- ★★★ **O EXPOENTE É ÚNICO**: se o caractere de helicidade h coincide com o de helicidade 1 em todo giro, h = 1. -/
theorem o_expoente_da_helicidade_e_unico (h : ℤ)
    (hh : ∀ a b : ℝ, a * a + b * b = 1 → helicityChar h a b = helicityChar 1 a b) : h = 1 := by
  by_contra hne
  have hn : h - 1 ≠ 0 := sub_ne_zero.mpr hne
  have hc : (((h - 1 : ℤ) : ℝ) : ℂ) ≠ 0 := by exact_mod_cast hn
  set θ : ℝ := Real.pi / ((h - 1 : ℤ) : ℝ) with hθ
  have hu : Real.cos θ * Real.cos θ + Real.sin θ * Real.sin θ = 1 := by
    rw [← sq, ← sq, Real.cos_sq_add_sin_sq]
  have hz : photonPhase (Real.cos θ) (Real.sin θ) = Complex.exp ((θ : ℂ) * I) := by
    rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    rfl
  have key := hh _ _ hu
  unfold helicityChar at key
  rw [hz] at key
  have hne0 : Complex.exp ((θ : ℂ) * I) ≠ 0 := Complex.exp_ne_zero _
  have k2 : Complex.exp ((θ : ℂ) * I) ^ (h - 1) = 1 := by
    rw [zpow_sub₀ hne0, key, div_self (zpow_ne_zero _ hne0)]
  rw [← Complex.exp_int_mul] at k2
  have harg : ((h - 1 : ℤ) : ℂ) * ((θ : ℂ) * I) = (Real.pi : ℂ) * I := by
    rw [hθ, Complex.ofReal_div, Complex.ofReal_intCast]
    have hc' : ((h - 1 : ℤ) : ℂ) ≠ 0 := by exact_mod_cast hn
    field_simp
  rw [harg, Complex.exp_pi_mul_I] at k2
  norm_num at k2

/-- ★★ os controles: o rótulo 0 tem caractere trivial (escalar), e o da luz não (± i no quarto de volta). -/
theorem os_controles_da_helicidade :
    (∀ a b : ℝ, helicityChar 0 a b = 1) ∧ helicityChar 1 0 1 = Complex.I ∧ helicityChar 2 0 1 = -1 := by
  refine ⟨fun a b => by simp [helicityChar], ?_, ?_⟩
  · unfold helicityChar; rw [quarter_turn_phase]; simp
  · unfold helicityChar; rw [quarter_turn_phase]
    norm_num [zpow_ofNat, Complex.I_sq]

/-- ★★★ a representação de Wigner ESTENDE o certificado: no boost da cunha é o boost B0 do certificado, entrelaça as
    translações U1 do certificado e é fortemente contínua. -/
theorem a_representacao_estende_o_certificado :
    (∀ (s : ℝ) (f : H1), helicityUnitary (generatedBoost s) f = B0 s f) ∧
    (∀ (L : generatedLorentz) (a : Fin 4 → ℝ) (f : H1),
      helicityUnitary L (U1 a f) = U1 (L.val.val.mulVec a) (helicityUnitary L f)) ∧
    (∀ f : H1, Continuous (fun L : generatedLorentz => helicityUnitary L f)) :=
  ⟨helicityUnitary_boost, helicityUnitary_U1, helicityUnitary_strongly_continuous⟩

/-- ★★ a conjugação Θ do kernel (a face PCT na fibra) comuta com a ação própria e troca os caracteres χ₊₁ ↔ χ₋₁. -/
theorem a_conjugacao_troca_as_helicidades :
    (∀ (L : generatedLorentz), L.val.val.det = 1 → ∀ f : H1,
      Theta (helicityUnitary L f) = helicityUnitary L (Theta f)) ∧
    (∀ a b : ℝ, a * a + b * b = 1 → star (helicityChar 1 a b) = helicityChar (-1) a b) :=
  ⟨fun L hd f => Theta_helicity L hd f, light_helicities_exchanged_by_conjugation⟩

/-! ## 2. Os coerentes do Fock da v406 -/

/-- o estado coerente W(g)Ω no Fock da v406. -/
def coerente (g : H1) : physicalFockCertificate.F :=
  F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum

theorem coerente_def (g : H1) :
    coerente g = F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum := rfl

/-- ⟪W(g)Ω, W(h)Ω⟫ = exp(−‖g‖²/2 − ‖h‖²/2 + ⟪g, h⟫). -/
theorem o_produto_dos_coerentes (g h : H1) :
    inner ℂ (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum) (F1Fecho.FieldWeyl.W h F1Rede.BosonicFock.vacuum) =
      Complex.exp (-((‖g‖ : ℂ) ^ 2) / 2 - ((‖h‖ : ℂ) ^ 2) / 2 + inner ℂ g h) := by
  rw [← ContinuousLinearMap.adjoint_inner_right, ← ContinuousLinearMap.star_eq_adjoint,
    F1Fecho.FieldWeyl.W_star]
  have e := F1Fecho.WeylVacuumCoefficient.vacuum_two_weyl (LinearIsometryEquiv.refl ℂ H1) (-g) h
  rw [F1Rede.BosonicFock.gamma_refl] at e
  simp only [LinearIsometryEquiv.coe_refl, id_eq] at e
  rw [e, norm_neg, inner_neg_left]
  congr 1
  ring

/-- ⟪W(g)Ω, Γ(u)W(g)Ω⟫ = exp(−‖g‖² + ⟪g, ug⟫). -/
theorem o_coerente_sente_o_unitario (u : H1 ≃ₗᵢ[ℂ] H1) (g : H1) :
    inner ℂ (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum)
        (F1Rede.BosonicFock.gamma u (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum)) =
      Complex.exp (-((‖g‖ : ℂ) ^ 2) + inner ℂ g (u g)) := by
  rw [← ContinuousLinearMap.adjoint_inner_right, ← ContinuousLinearMap.star_eq_adjoint,
    F1Fecho.FieldWeyl.W_star, F1Fecho.WeylVacuumCoefficient.vacuum_two_weyl, norm_neg, inner_neg_left]
  congr 1
  ring

/-- ★ o coerente é unitário: ‖W(g)Ω‖ = 1. -/
theorem o_coerente_e_unitario (g : H1) : ‖F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum‖ = 1 := by
  have e := o_produto_dos_coerentes g g
  have hg : inner ℂ g g = ((‖g‖ : ℝ) : ℂ) ^ 2 := by
    rw [inner_self_eq_norm_sq_to_K]
    rfl
  have hψ : inner ℂ (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum) (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum) =
      ((‖F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum‖ : ℝ) : ℂ) ^ 2 := by
    rw [inner_self_eq_norm_sq_to_K]
    rfl
  rw [hψ, hg] at e
  have e2 : ((‖F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum‖ : ℝ) : ℂ) ^ 2 = 1 := by
    rw [e]
    have : -((‖g‖ : ℂ) ^ 2) / 2 - ((‖g‖ : ℂ) ^ 2) / 2 + (‖g‖ : ℂ) ^ 2 = 0 := by ring
    rw [this, Complex.exp_zero]
  have e3 : ‖F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum‖ ^ 2 = 1 := by exact_mod_cast e2
  have e4 : (‖F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum‖ - 1) *
      (‖F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum‖ + 1) = 0 := by
    ring_nf; linarith
  rcases mul_eq_zero.mp e4 with h | h
  · linarith
  · have := norm_nonneg (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum)
    linarith

/-- ★★ **os coerentes separam**: W(g)Ω = W(h)Ω ⇒ g = h. -/
theorem os_coerentes_separam (g h : H1)
    (e : F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum = F1Fecho.FieldWeyl.W h F1Rede.BosonicFock.vacuum) :
    g = h := by
  have k := o_produto_dos_coerentes g h
  rw [← e, inner_self_eq_norm_sq_to_K, o_coerente_e_unitario] at k
  have k1 : Complex.exp (-((‖g‖ : ℂ) ^ 2) / 2 - ((‖h‖ : ℂ) ^ 2) / 2 + inner ℂ g h) = 1 := by
    rw [← k]; simp
  obtain ⟨n, hn⟩ := Complex.exp_eq_one_iff.mp k1
  have hre := congrArg Complex.re hn
  have hL : (-((‖g‖ : ℂ) ^ 2) / 2 - ((‖h‖ : ℂ) ^ 2) / 2 + inner ℂ g h).re =
      -(‖g‖ ^ 2) / 2 - ‖h‖ ^ 2 / 2 + (inner ℂ g h).re := by
    have : (-((‖g‖ : ℂ) ^ 2) / 2 - ((‖h‖ : ℂ) ^ 2) / 2 + inner ℂ g h) =
        (((-(‖g‖ ^ 2) / 2 - ‖h‖ ^ 2 / 2 : ℝ)) : ℂ) + inner ℂ g h := by
      push_cast; ring
    rw [this, Complex.add_re, Complex.ofReal_re]
  have hR : ((n : ℂ) * (2 * Real.pi * I)).re = 0 := by simp
  rw [hL, hR] at hre
  have hs : ‖g - h‖ ^ 2 = 0 := by
    rw [norm_sub_sq (𝕜 := ℂ) g h, RCLike.re_to_complex]
    linarith
  have h0 : ‖g - h‖ = 0 := pow_eq_zero_iff two_ne_zero |>.mp hs
  exact sub_eq_zero.mp (norm_eq_zero.mp h0)

/-- ★★ **o coerente é covariante**: Γ(u) W(g)Ω = W(ug)Ω. -/
theorem o_coerente_e_covariante (u : H1 ≃ₗᵢ[ℂ] H1) (g : H1) :
    F1Rede.BosonicFock.gamma u (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum) =
      F1Fecho.FieldWeyl.W (u g) F1Rede.BosonicFock.vacuum := by
  have h2 : ((F1Rede.BosonicFock.gamma u).conjStarAlgEquiv (F1Fecho.FieldWeyl.W g)) F1Rede.BosonicFock.vacuum =
      F1Fecho.FieldWeyl.W (u g) F1Rede.BosonicFock.vacuum := by
    rw [F1Fecho.FieldWeyl.W_covariance]
  rw [LinearIsometryEquiv.conjStarAlgEquiv_apply_apply] at h2
  have hv : (F1Rede.BosonicFock.gamma u).symm F1Rede.BosonicFock.vacuum = F1Rede.BosonicFock.vacuum :=
    (F1Rede.BosonicFock.gamma u).symm_apply_eq.mpr (F1Rede.BosonicFock.gamma_vacuum u).symm
  rw [hv] at h2
  exact h2

/-- o vácuo é o coerente de 0. -/
theorem o_vacuo_e_coerente : physicalFockCertificate.Ω = coerente 0 := by
  show F1Rede.BosonicFock.vacuum = F1Fecho.FieldWeyl.W 0 F1Rede.BosonicFock.vacuum
  rw [F1Fecho.FieldWeyl.W_zero]
  rfl

/-- a amplitude modular do coerente: ⟪W(g)Ω, Δ^{it} W(g)Ω⟫ = exp(−‖g‖² + ⟪g, B0(−2πt) g⟫). -/
theorem a_amplitude_modular_do_coerente (g : H1) (t : ℝ) :
    inner ℂ (coerente g) (lightDelta physicalFockCertificate t (coerente g)) =
      Complex.exp (-((‖g‖ : ℂ) ^ 2) + inner ℂ g (B0 (-(2 * Real.pi * t)) g)) :=
  o_coerente_sente_o_unitario (B0 (-(2 * Real.pi * t))) g

/-- a energia de boost de UMA partícula, derivada da amplitude de boost em t = 0. -/
theorem a_energia_modular_do_coerente (g : H1) (d : ℂ)
    (hφ : HasDerivAt (fun t : ℝ => inner ℂ g (B0 (-(2 * Real.pi * t)) g)) d 0) :
    HasDerivAt (fun t : ℝ => inner ℂ (coerente g) (lightDelta physicalFockCertificate t (coerente g))) d 0 := by
  have e : (fun t : ℝ => inner ℂ (coerente g) (lightDelta physicalFockCertificate t (coerente g))) =
      fun t : ℝ => Complex.exp (-((‖g‖ : ℂ) ^ 2) + inner ℂ g (B0 (-(2 * Real.pi * t)) g)) :=
    funext fun t => a_amplitude_modular_do_coerente g t
  rw [e]
  have h0 : inner ℂ g (B0 (-(2 * Real.pi * 0)) g) = (‖g‖ : ℂ) ^ 2 := by
    rw [mul_zero, neg_zero, B0_zero, LinearIsometryEquiv.coe_refl, id_eq, inner_self_eq_norm_sq_to_K]
    rfl
  have k := (hφ.const_add (-((‖g‖ : ℂ) ^ 2))).cexp
  rw [h0, neg_add_cancel, Complex.exp_zero, one_mul] at k
  exact k

/-- ★★★★ **A ENERGIA MODULAR DO COERENTE É A DE UMA PARTÍCULA**: no Fock da v406, W(g)Ω tem energia modular k se e só se a
    derivada da amplitude de boost de g em UMA partícula é −i k. -/
theorem a_energia_modular_do_coerente_e_a_de_uma_particula (g : H1) (d : ℂ)
    (hφ : HasDerivAt (fun t : ℝ => inner ℂ g (B0 (-(2 * Real.pi * t)) g)) d 0) (k : ℝ) :
    HasModularEnergy (lightDelta physicalFockCertificate) (coerente g) k ↔ d = -(I * (k : ℂ)) := by
  unfold HasModularEnergy
  constructor
  · intro hk
    exact (a_energia_modular_do_coerente g d hφ).unique hk
  · intro hd
    rw [← hd]
    exact a_energia_modular_do_coerente g d hφ

/-! ## 3. Maxwell de uma partícula ⇒ o certificado de Maxwell sobre o Fock da v406 -/

/-- a densidade nula de um tensor de uma partícula. -/
def energiaNulaUm (T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ) (g : H1) (x : Fin 4 → ℝ) : ℝ :=
  pairing (T g x) nullDir nullDir

/-- a carga nula bilateral de uma partícula: ∫∫ λ T(g)_nn(λn + y) dλ d²y. -/
def cargaNulaUm (T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ) (g : H1) : ℝ :=
  ∫ p : ℝ × (Fin 2 → ℝ), p.1 * energiaNulaUm T g (p.1 • nullDir + screenEmbed p.2)

/-- a regularidade de uma partícula (as cláusulas analíticas de `Regular`, sobre T(g)). -/
def RegularUm (T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ) (g : H1) : Prop :=
  (∀ x, Integrable (fun p : ℝ × (Fin 2 → ℝ) => p.1 * energiaNulaUm T g (x + (p.1 • nullDir + screenEmbed p.2)))) ∧
  (∀ x, Continuous (fun u : ℝ => energiaNulaUm T g (x + u • nullDir))) ∧
  (∀ x l, IntegrableOn (fun u : ℝ => energiaNulaUm T g (x + u • nullDir)) (Ioi l)) ∧
  (∀ x l, IntegrableOn (fun u : ℝ => u * energiaNulaUm T g (x + u • nullDir)) (Ioi l))

/-- **MaxwellDeUmaParticula** — o tensor de Maxwell e o elo da carga EM UMA PARTÍCULA, sobre o H1 da v406. A parede
    clássica: T(g) deve ser o tensor de Maxwell da solução clássica de g, e `carga` é a identidade da carga nula para ela
    [Casini–Teste–Torroba 2017; Wall 2011]; `nao_trivial` é um g de carga não nula [Longo 2019]. -/
structure MaxwellDeUmaParticula where
  S : Set H1
  S_zero : (0 : H1) ∈ S
  S_translate : ∀ (b : Fin 4 → ℝ) (g : H1), U1 b g ∈ S ↔ g ∈ S
  S_boost : ∀ (s : ℝ) (g : H1), B0 s g ∈ S ↔ g ∈ S
  T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ
  T_zero : ∀ x : Fin 4 → ℝ, T 0 x = 0
  T_covariant : ∀ (a : Fin 4 → ℝ) (g : H1) (x : Fin 4 → ℝ), g ∈ S → T (U1 a g) x = T g (x - a)
  T_symmetric : ∀ (g : H1) (x : Fin 4 → ℝ), g ∈ S → (T g x).transpose = T g x
  T_test_integrable : ∀ (g : H1), g ∈ S → ∀ (ν μ : Fin 4) (f : (Fin 4 → ℝ) → ℝ),
    ContDiff ℝ (⊤ : ℕ∞) f → HasCompactSupport f →
    Integrable (fun x => metricSignV32 μ * T g x μ ν * testDerivativeV32 f μ x)
  T_conserved : ∀ (g : H1), g ∈ S → ∀ (ν : Fin 4) (f : (Fin 4 → ℝ) → ℝ),
    ContDiff ℝ (⊤ : ℕ∞) f → HasCompactSupport f →
    (∑ μ : Fin 4, ∫ x : Fin 4 → ℝ, metricSignV32 μ * T g x μ ν * testDerivativeV32 f μ x) = 0
  T_boost_covariant : ∀ (s : ℝ) (g : H1) (x : Fin 4 → ℝ), g ∈ S →
    T (B0 s g) x = (TGLExt.boostMat (-s)).transpose * T g (wedgeBoostMap (-s) x) * TGLExt.boostMat (-s)
  /-- ★ o elo da carga em uma partícula: a energia de boost de g é 2π vezes a carga nula de T(g). -/
  carga : ∀ (g : H1), g ∈ S → RegularUm T g →
    HasDerivAt (fun t : ℝ => inner ℂ g (B0 (-(2 * Real.pi * t)) g))
      (-(I * (((2 * Real.pi * cargaNulaUm T g : ℝ)) : ℂ))) 0
  /-- um g regular de carga não nula. -/
  nao_trivial : ∃ g : H1, g ∈ S ∧ RegularUm T g ∧ cargaNulaUm T g ≠ 0

namespace MaxwellDeUmaParticula

variable (M : MaxwellDeUmaParticula)

/-- o domínio no Fock: os coerentes W(g)Ω com g ∈ S. -/
def Dom : Set physicalFockCertificate.F := {ψ | ∃ g ∈ M.S, ψ = coerente g}

open Classical in
/-- o tensor no Fock: T(g) no coerente de g (bem definido porque os coerentes separam), zero fora. -/
def Q : physicalFockCertificate.F → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ :=
  fun ψ => if h : ∃ g ∈ M.S, ψ = coerente g then M.T (Classical.choose h) else 0

theorem Q_coerente (g : H1) (hg : g ∈ M.S) : M.Q (coerente g) = M.T g := by
  classical
  have h : ∃ g' ∈ M.S, coerente g = coerente g' := ⟨g, hg, rfl⟩
  show (if h : ∃ g' ∈ M.S, coerente g = coerente g' then M.T (Classical.choose h) else 0) = M.T g
  rw [dif_pos h]
  have e : g = Classical.choose h := os_coerentes_separam _ _ (Classical.choose_spec h).2
  rw [← e]

theorem gamma_coerente (u : H1 ≃ₗᵢ[ℂ] H1) (g : H1) :
    physicalFockCertificate.Γ u (coerente g) = coerente (u g) :=
  o_coerente_e_covariante u g

theorem Dom_unitario (u : H1 ≃ₗᵢ[ℂ] H1) (hS : ∀ g, u g ∈ M.S ↔ g ∈ M.S) (ψ : physicalFockCertificate.F) :
    physicalFockCertificate.Γ u ψ ∈ M.Dom ↔ ψ ∈ M.Dom := by
  constructor
  · rintro ⟨g, hg, e⟩
    refine ⟨u.symm g, (hS _).mp (by rw [LinearIsometryEquiv.apply_symm_apply]; exact hg), ?_⟩
    apply (physicalFockCertificate.Γ u).injective
    rw [e, gamma_coerente, LinearIsometryEquiv.apply_symm_apply]
  · rintro ⟨g, hg, rfl⟩
    exact ⟨u g, (hS g).mpr hg, gamma_coerente u g⟩

/-- ★★★ a forma de Maxwell no Fock da v406, construída dos coerentes. -/
def formaQuadratica : TGLExt.MaxwellBridge.MaxwellQuadraticForm physicalFockCertificate where
  Dom := M.Dom
  Dom_vac := ⟨0, M.S_zero, o_vacuo_e_coerente⟩
  Dom_translate := fun b ψ => M.Dom_unitario (U1 b) (M.S_translate b) ψ
  Dom_boost := fun s ψ => M.Dom_unitario (B0 s) (M.S_boost s) ψ
  Q := M.Q
  Q_vac := fun x => by rw [o_vacuo_e_coerente, M.Q_coerente 0 M.S_zero, M.T_zero x]
  Q_covariant := fun a ψ x hψ => by
    obtain ⟨g, hg, rfl⟩ := hψ
    rw [gamma_coerente, M.Q_coerente _ ((M.S_translate a g).mpr hg), M.Q_coerente g hg,
      M.T_covariant a g x hg]
  Q_symmetric := fun ψ x hψ => by
    obtain ⟨g, hg, rfl⟩ := hψ
    rw [M.Q_coerente g hg]
    exact M.T_symmetric g x hg
  Q_test_integrable := fun ψ hψ ν μ f hf hc => by
    obtain ⟨g, hg, rfl⟩ := hψ
    rw [M.Q_coerente g hg]
    exact M.T_test_integrable g hg ν μ f hf hc
  Q_conserved := fun ψ hψ ν f hf hc => by
    obtain ⟨g, hg, rfl⟩ := hψ
    rw [M.Q_coerente g hg]
    exact M.T_conserved g hg ν f hf hc
  Q_boost_covariant := fun s ψ x hψ => by
    obtain ⟨g, hg, rfl⟩ := hψ
    rw [gamma_coerente, M.Q_coerente _ ((M.S_boost s g).mpr hg), M.Q_coerente g hg,
      M.T_boost_covariant s g x hg]

theorem tensor_coerente (g : H1) (hg : g ∈ M.S) :
    (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData.T (coerente g) = M.T g := by
  have hd : coerente g ∈ M.formaQuadratica.Dom := ⟨g, hg, rfl⟩
  rw [show (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData.T (coerente g) =
    M.formaQuadratica.Q (coerente g) from TGLExt.MaxwellBridge.toStress_on_dom M.formaQuadratica hd]
  exact M.Q_coerente g hg

theorem energia_coerente (g : H1) (hg : g ∈ M.S) :
    nullEnergy (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData (coerente g) =
      energiaNulaUm M.T g := by
  funext y
  show pairing ((TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData.T (coerente g) y)
    nullDir nullDir = pairing (M.T g y) nullDir nullDir
  rw [M.tensor_coerente g hg]

theorem carga_coerente (g : H1) (hg : g ∈ M.S) :
    nullPlaneCharge (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData (coerente g) =
      cargaNulaUm M.T g := by
  unfold nullPlaneCharge cargaNulaUm
  rw [M.energia_coerente g hg]

theorem elo_da_carga : ∀ ψ, Regular M.formaQuadratica.Dom
      (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData ψ → ∀ k : ℝ,
    HasModularEnergy (lightDelta physicalFockCertificate) ψ k →
      k = 2 * Real.pi * nullPlaneCharge (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData ψ := by
  intro ψ hreg k hk
  obtain ⟨g, hg, rfl⟩ := hreg.1
  obtain ⟨_, h1, _, h2, h3, h4⟩ := hreg
  rw [M.energia_coerente g hg] at h1 h2 h3 h4
  have hU : RegularUm M.T g := ⟨h1, h2, h3, h4⟩
  have heq := (a_energia_modular_do_coerente_e_a_de_uma_particula g _ (M.carga g hg hU) k).mp hk
  have e1 : I * (((2 * Real.pi * cargaNulaUm M.T g : ℝ)) : ℂ) = I * (k : ℂ) := neg_injective heq
  have e2 : (((2 * Real.pi * cargaNulaUm M.T g : ℝ)) : ℂ) = (k : ℂ) := mul_left_cancel₀ Complex.I_ne_zero e1
  have e3 : 2 * Real.pi * cargaNulaUm M.T g = k := Complex.ofReal_injective e2
  rw [M.carga_coerente g hg]
  exact e3.symm

theorem nao_trivial_no_fock : ∃ ψ, Regular M.formaQuadratica.Dom
      (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData ψ ∧
    ∃ k : ℝ, HasModularEnergy (lightDelta physicalFockCertificate) ψ k ∧ k ≠ 0 := by
  obtain ⟨g, hg, hU, hc⟩ := M.nao_trivial
  refine ⟨coerente g, ?_, 2 * Real.pi * cargaNulaUm M.T g, ?_, ?_⟩
  · unfold Regular
    rw [M.energia_coerente g hg]
    exact ⟨⟨g, hg, rfl⟩, hU.1, o_coerente_e_unitario g, hU.2.1, hU.2.2.1, hU.2.2.2⟩
  · exact (a_energia_modular_do_coerente_e_a_de_uma_particula g _ (M.carga g hg hU) _).mpr rfl
  · exact mul_ne_zero (mul_ne_zero two_ne_zero Real.pi_ne_zero) hc

/-- ★★★★ **O MAXWELL DE UMA PARTÍCULA DÁ O CERTIFICADO**: toda `MaxwellDeUmaParticula` dá um certificado de Maxwell
    sobre o Fock da v406, com domínio = os coerentes. -/
def certificado : MaxwellCertificate physicalFockCertificate :=
  TGLExt.MaxwellBridge.toCertificate M.formaQuadratica M.elo_da_carga M.nao_trivial_no_fock

end MaxwellDeUmaParticula

/-- ★★★★ o certificado construído não inventa: o domínio são os coerentes de S e, em cada um, o tensor é o de uma
    partícula. -/
theorem o_tensor_no_coerente_e_o_de_uma_particula (M : MaxwellDeUmaParticula) (g : H1) (hg : g ∈ M.S) :
    coerente g ∈ M.certificado.Dom ∧ M.certificado.T.toStressTensorData.T (coerente g) = M.T g :=
  ⟨⟨g, hg, rfl⟩, M.tensor_coerente g hg⟩

/-- ★★★★ **O MAXWELL DE UMA PARTÍCULA DÁ O CERTIFICADO**: existência. -/
theorem o_maxwell_de_uma_particula_da_o_certificado (M : MaxwellDeUmaParticula) :
    Nonempty (MaxwellCertificate physicalFockCertificate) := ⟨M.certificado⟩

/-- ★★★★ **O H3 POR TERMO PEDE SÓ MAXWELL DE UMA PARTÍCULA**: com uma `MaxwellDeUmaParticula`, H3, H3v32 e o import por
    termo saem sobre o Fock da v406, para todo relógio N e todo G > 0. -/
theorem o_H3_por_termo_pede_so_maxwell_de_uma_particula (M : MaxwellDeUmaParticula)
    (N : KillingNormalization) (G : ℝ) (hG : 0 < G) :
    Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        M.certificado.T.toStressTensorData) ∧
    Nonempty (ContratoH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.certificado.T) ∧
    Nonempty (ContratoImportH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.certificado.T (lightH2v32 physicalFockCertificate N)) :=
  TGLExt.OH2PorTermoDaLuz.o_H3_por_termo_pede_so_maxwell M.certificado N G hG

end TGLExt.AHelicidadeEOCoerenteDaLuz
