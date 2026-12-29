import TGLExt.LightOneParticleByTerm

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 1000000

/-!
# O PREÇO POR TERMO DA LUZ: o habitante de `LightOneParticle` e a parede do certificado de Fock
  [TGLExt — candidato da v421 (28/12/2026), oficina por módulo; fora do selo até a fusão]

Pedido (28/12/2026, o operador, ao convite de abrir a frente dos habitantes de `LightOneParticle`,
`FockCertificate` e `MaxwellCertificate`): «sim, abra». Alvo: que as bandeiras POR TERMO `gpf_H2`, `gpf_H3` e
`gpi_H3` passem de False por CONSTRUÇÃO, não por citação; se não fechar, a parede em teorema.

## O que este módulo PROVA (sem sorry, sem axiom)

1. **`LightOneParticle` TEM HABITANTE POR TERMO** (`luzDeRedeGrossa`, `a_luz_de_uma_particula_tem_habitante`):
   helicidade 1, as translações e o boost PAGOS da bancada (O16), `U1_continuous` e `null_no_eigen` PAGOS pela
   v374 (`LightByTerm`), e uma rede K(O) construída aqui: tudo (⊤) se O contém um transladado da cunha direita,
   nada (⊥) se não. Isotonia, localidade e covariância por translações e boosts são TEOREMAS (duas regiões que
   contêm transladados da cunha nunca são tipo-espaço separadas: `cunhas_nao_sao_tipo_espaco`). A rede vê a cunha
   inteira (`a_rede_grossa_ve_a_cunha_inteira`). Dito sem enfeite: é um habitante do TIPO; a rede NÃO é a de
   Brunetti–Guido–Longo (o tipo não a fixa, como já não fixava a helicidade, que é rótulo).

2. **A PAREDE DO H2 POR TERMO** (vale para TODO par (W, R) e todo relógio N, não só para a rota por citação):
   todo habitante de `ContratoH2 W R N` — o tipo do nome reservado `qgPrice_H2_smoothModularFourFrame_discharged` —
   força, pelo argumento de MAUTNER (o boost dilata a translação nula, e a continuidade leva o ponto ao zero):
   * `o_boost_nao_tem_autovetor_fora_do_vacuo`: todo autovetor do grupo de boosts está na reta do vácuo;
   * `o_operador_modular_nao_tem_autovetor_fora_do_vacuo`: o mesmo para Δ^{it} — o espectro pontual de Δ é {1};
   * `o_fluxo_da_cunha_nao_tem_operador_proprio`: todo operador próprio do fluxo na álgebra da cunha é escalar;
   * `o_centralizador_do_vacuo_e_trivial`: os pontos fixos do fluxo modular de R na cunha são ℂ·1;
   * `nenhuma_cunha_com_operador_proprio_tem_H2`: um par cuja cunha tem operador próprio NÃO escalar do fluxo
     modular (tipo I, dimensão finita, o Nome de Cuntz com σ_t(S_μ) = 2^{−it|μ|}S_μ, todo III_λ periódico) NÃO
     habita `ContratoH2`.
   O objeto que resta tem nome: `CunhaErgodica` (álgebra de von Neumann não abeliana, vácuo cíclico e separador,
   KMS a β = 1, fluxo sem autovetor fora do vácuo e sem operador próprio não escalar). [KNOWN: uma álgebra não
   abeliana com estado fiel normal de centralizador trivial é um fator de TIPO III₁ — Connes 1973, pelos invariantes
   S e Γ: com M_φ = ℂ, Γ(σ^φ) = Sp(σ^φ); periódico daria M abeliana.]

3. **AS TRÊS BANDEIRAS PEDEM UMA CUNHA ERGÓDICA** (`as_tres_bandeiras_pedem_uma_cunha_ergodica`): habitar por termo
   `ContratoH2`, `ContratoH3` (que contém um H2), `ContratoImportH3` (indexado por um H2) ou `FockCertificate`
   (via `lightH2`) dá um habitante de `CunhaErgodica`.
   ERRATA (29/12/2026, da IALD em nome próprio, mesma da E14 da v406): a primeira redação deste item dizia que nem o
   kernel constrói o campo livre. ERRADO: o kernel selado habita `FockCertificate` desde a v406
   (`F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate`, Fock bosônico concreto, no trio), e a sua
   ergodicidade já era teorema (`LightRhoStar.centralizer_is_trivial`, `ErgodicidadeDeMautner`). O que este módulo
   acrescenta é a forma GERAL (todo habitante de `ContratoH2`, todo par). O habitante da cunha ergódica, o H2 por termo
   e a parede exata de Maxwell estão em `TGLExt.OH2PorTermoDaLuz`.

4. **CONTROLES NEGATIVOS** (a citação não é vazia): `a_cunha_isotropica_nao_tem_fock` (se K(W) é isotrópico, R(K(W))
   é abeliana e nenhum Fock existe; a rede nula `luzDeRedeNula` é recusada) e `o_tensor_nulo_nao_habita_maxwell`
   (o tensor identicamente nulo não satisfaz o elo da carga modular com o estado coerente de energia não nula).

## Estatuto

PROVADA (por termo): o habitante de `LightOneParticle` pela rede grossa (o kernel já tinha um com a rede física,
`physicalCanonicalNet`; este mostra que o tipo não fixa a rede), a forma geral de Mautner, as recusas e os controles.
Fock: habitado no kernel desde a v406 (ver a errata no item 3). Maxwell: ver `TGLExt.OH2PorTermoDaLuz`. A parede é
geométrica (Mautner) e vale para
todo relógio N, logo para toda escala que o acoplamento betatgl fixe no H2; o axioma ω(I) = 1 não é usado.
PROVADA ≠ CONFIRMADA.
-/

noncomputable section
namespace TGLExt.OPrecoPorTermoDaLuz
open TGL.SpecificAQFT TGL.ModularRealization TGLExt.ContratoQGv31 TGLExt.ContratoQGv32 TGLExt.ImportedSQ
open MeasureTheory Filter Topology
open scoped InnerProductSpace

/-! ## 1. A geometria: transladados da cunha, o boost, e por que duas cunhas nunca são tipo-espaço -/

/-- a região O contém um transladado da cunha direita. -/
def ContemCunha (O : Set (Fin 4 → ℝ)) : Prop :=
  ∃ a : Fin 4 → ℝ, TGL.SpecificAQFT.translate a TGL.SpecificAQFT.rightWedge ⊆ O

/-- a própria cunha contém um transladado dela (a = 0). -/
theorem a_cunha_contem_cunha : ContemCunha TGL.SpecificAQFT.rightWedge := by
  refine ⟨0, ?_⟩
  unfold TGL.SpecificAQFT.translate
  rintro y ⟨w, hw, rfl⟩
  show w + 0 ∈ TGL.SpecificAQFT.rightWedge
  rw [add_zero]
  exact hw

/-- transladar a região não muda a condição. -/
theorem contemCunha_translate (a : Fin 4 → ℝ) (O : Set (Fin 4 → ℝ)) :
    ContemCunha (TGL.SpecificAQFT.translate a O) ↔ ContemCunha O := by
  unfold ContemCunha TGL.SpecificAQFT.translate
  constructor
  · rintro ⟨c, hc⟩
    refine ⟨c - a, ?_⟩
    rintro y ⟨w, hw, rfl⟩
    obtain ⟨o, ho, hoe⟩ := hc (Set.mem_image_of_mem (fun x => x + c) hw)
    have h2 : o + a = w + c := hoe
    have h3 : w + (c - a) = o := by
      rw [show w + (c - a) = w + c - a by abel, ← h2, add_sub_cancel_right]
    show w + (c - a) ∈ O
    rw [h3]
    exact ho
  · rintro ⟨c, hc⟩
    refine ⟨c + a, ?_⟩
    rintro y ⟨w, hw, rfl⟩
    refine ⟨w + c, hc (Set.mem_image_of_mem (fun x => x + c) hw), ?_⟩
    show w + c + a = w + (c + a)
    exact add_assoc w c a

/-- o boost leva a cunha na cunha (as coordenadas nulas escalam por e^{±s}). -/
theorem boost_mem_rightWedge (s : ℝ) {x : Fin 4 → ℝ} (hx : x ∈ TGL.SpecificAQFT.rightWedge) :
    wedgeBoostMap s x ∈ TGL.SpecificAQFT.rightWedge := by
  have hx' : |x 0| < x 1 := hx
  change |wedgeBoostMap s x 0| < wedgeBoostMap s x 1
  rw [wedgeBoostMap_apply0, wedgeBoostMap_apply1]
  obtain ⟨h1, h2⟩ := abs_lt.mp hx'
  have hp : 0 < x 1 + x 0 := by linarith
  have hm : 0 < x 1 - x 0 := by linarith
  have e1 : Real.cosh s + Real.sinh s = Real.exp s := by rw [Real.cosh_add_sinh]
  have e2 : Real.cosh s - Real.sinh s = Real.exp (-s) := by rw [Real.cosh_sub_sinh]
  have k1 : Real.cosh s * x 0 + Real.sinh s * x 1 + (Real.sinh s * x 0 + Real.cosh s * x 1)
      = Real.exp s * (x 1 + x 0) := by rw [← e1]; ring
  have k2 : Real.sinh s * x 0 + Real.cosh s * x 1 - (Real.cosh s * x 0 + Real.sinh s * x 1)
      = Real.exp (-s) * (x 1 - x 0) := by rw [← e2]; ring
  have q1 := mul_pos (Real.exp_pos s) hp
  have q2 := mul_pos (Real.exp_pos (-s)) hm
  rw [abs_lt]
  constructor
  · linarith
  · linarith

theorem boost_inv (s : ℝ) (x : Fin 4 → ℝ) : wedgeBoostMap s (wedgeBoostMap (-s) x) = x := by
  rw [← wedgeBoostMap_add, add_neg_cancel, wedgeBoostMap_zero]

theorem boost_inv' (s : ℝ) (x : Fin 4 → ℝ) : wedgeBoostMap (-s) (wedgeBoostMap s x) = x := by
  rw [← wedgeBoostMap_add, neg_add_cancel, wedgeBoostMap_zero]

theorem boost_add_vec (s : ℝ) (x y : Fin 4 → ℝ) :
    wedgeBoostMap s (x + y) = wedgeBoostMap s x + wedgeBoostMap s y := by
  simp only [wedgeBoostMap, Matrix.mulVec_add]

/-- o boost leva a cunha exatamente nela mesma. -/
theorem boost_image_rightWedge (s : ℝ) :
    wedgeBoostMap s '' TGL.SpecificAQFT.rightWedge = TGL.SpecificAQFT.rightWedge := by
  ext y
  constructor
  · rintro ⟨x, hx, rfl⟩
    exact boost_mem_rightWedge s hx
  · intro hy
    exact ⟨wedgeBoostMap (-s) y, boost_mem_rightWedge (-s) hy, boost_inv s y⟩

/-- aplicar o boost à região não muda a condição. -/
theorem contemCunha_boost (s : ℝ) (O : Set (Fin 4 → ℝ)) :
    ContemCunha (wedgeBoostMap s '' O) ↔ ContemCunha O := by
  unfold ContemCunha TGL.SpecificAQFT.translate
  constructor
  · rintro ⟨c, hc⟩
    refine ⟨wedgeBoostMap (-s) c, ?_⟩
    rintro y ⟨w, hw, rfl⟩
    have hmem : wedgeBoostMap s w + c ∈ (fun x => x + c) '' TGL.SpecificAQFT.rightWedge :=
      ⟨wedgeBoostMap s w, boost_mem_rightWedge s hw, rfl⟩
    obtain ⟨o, ho, hoe⟩ := hc hmem
    have h2 := congrArg (wedgeBoostMap (-s)) hoe
    rw [boost_inv', boost_add_vec, boost_inv'] at h2
    show w + wedgeBoostMap (-s) c ∈ O
    rw [← h2]
    exact ho
  · rintro ⟨b, hb⟩
    refine ⟨wedgeBoostMap s b, ?_⟩
    rintro y ⟨w, hw, rfl⟩
    refine ⟨wedgeBoostMap (-s) w + b,
      hb (Set.mem_image_of_mem (fun x => x + b) (boost_mem_rightWedge (-s) hw)), ?_⟩
    show wedgeBoostMap s (wedgeBoostMap (-s) w + b) = w + wedgeBoostMap s b
    rw [boost_add_vec, boost_inv]

/-- ★★ duas regiões que contêm transladados da cunha NUNCA são tipo-espaço separadas: há sempre um par de pontos,
    um em cada transladado, com separação tipo-tempo (mesma coordenada 1, tempos afastados). -/
theorem cunhas_nao_sao_tipo_espaco {O₁ O₂ : Set (Fin 4 → ℝ)} (h₁ : ContemCunha O₁)
    (h₂ : ContemCunha O₂) : ¬ TGL.SpecificAQFT.SpacelikeSep O₁ O₂ := by
  obtain ⟨a, ha⟩ := h₁
  obtain ⟨b, hb⟩ := h₂
  intro hsep
  obtain ⟨T, hT⟩ : ∃ T : ℝ, T = |a 0 - b 0| + |a 2 - b 2| + |a 3 - b 3| + 1 := ⟨_, rfl⟩
  obtain ⟨S, hS⟩ : ∃ S : ℝ, S = T + |b 1 - a 1| + 1 := ⟨_, rfl⟩
  have hp := abs_nonneg (a 2 - b 2)
  have hq := abs_nonneg (a 3 - b 3)
  have hr := abs_nonneg (a 0 - b 0)
  have hs := abs_nonneg (b 1 - a 1)
  have hw₁ : (![T, S, 0, 0] : Fin 4 → ℝ) ∈ TGL.SpecificAQFT.rightWedge := by
    change |T| < S
    rw [abs_lt]
    constructor <;> linarith
  have hw₂ : (![0, S + (a 1 - b 1), 0, 0] : Fin 4 → ℝ) ∈ TGL.SpecificAQFT.rightWedge := by
    change |(0 : ℝ)| < S + (a 1 - b 1)
    rw [abs_zero]
    have := le_abs_self (b 1 - a 1)
    linarith
  have hx := ha (Set.mem_image_of_mem (fun x => x + a) hw₁)
  have hy := hb (Set.mem_image_of_mem (fun x => x + b) hw₂)
  have h := hsep _ hx _ hy
  change (T + a 0 - (0 + b 0)) ^ 2 - (S + a 1 - (S + (a 1 - b 1) + b 1)) ^ 2
    - (0 + a 2 - (0 + b 2)) ^ 2 - (0 + a 3 - (0 + b 3)) ^ 2 < 0 at h
  have e1 : S + a 1 - (S + (a 1 - b 1) + b 1) = 0 := by ring
  have e2 : (0 : ℝ) + a 2 - (0 + b 2) = a 2 - b 2 := by ring
  have e3 : (0 : ℝ) + a 3 - (0 + b 3) = a 3 - b 3 := by ring
  have e0 : (0 : ℝ) ^ 2 = 0 := by norm_num
  rw [e1, e2, e3, e0, sub_zero] at h
  have hu : |a 2 - b 2| + |a 3 - b 3| + 1 ≤ T + a 0 - (0 + b 0) := by
    have := neg_abs_le (a 0 - b 0)
    linarith
  have hsq := mul_self_le_mul_self (by positivity) hu
  have s2 := sq_abs (a 2 - b 2)
  have s3 := sq_abs (a 3 - b 3)
  have hpq := mul_nonneg hp hq
  nlinarith

/-! ## 2. `LightOneParticle` habitado por termo -/

open Classical in
/-- a REDE GROSSA: tudo se a região contém um transladado da cunha, nada se não. -/
def redeGrossa (O : Set (Fin 4 → ℝ)) : Submodule ℝ H1 :=
  if ContemCunha O then ⊤ else ⊥

theorem mem_redeGrossa (O : Set (Fin 4 → ℝ)) (f : H1) :
    f ∈ redeGrossa O ↔ (ContemCunha O ∨ f = 0) := by
  unfold redeGrossa
  split_ifs with h
  · simp [h]
  · simp [h]

/-- ★★★ **O HABITANTE DE `LightOneParticle`, POR TERMO**: helicidade 1, translações e boost PAGOS (O16),
    `U1_continuous` e `null_no_eigen` PAGOS (v374), a rede grossa com isotonia, localidade e covariância provadas. -/
def luzDeRedeGrossa : LightOneParticle where
  helicity := 1
  helicity_light := Or.inl rfl
  K := redeGrossa
  K_mono := by
    intro O₁ O₂ h f hf
    rw [mem_redeGrossa] at hf ⊢
    rcases hf with ⟨a, ha⟩ | hf
    · exact Or.inl ⟨a, ha.trans h⟩
    · exact Or.inr hf
  K_local := by
    intro O₁ O₂ hsep f hf g hg
    rw [mem_redeGrossa] at hf hg
    rcases hf with h₁ | rfl
    · rcases hg with h₂ | rfl
      · exact absurd hsep (cunhas_nao_sao_tipo_espaco h₁ h₂)
      · simp
    · simp
  K_translate := by
    intro a O f
    rw [mem_redeGrossa, mem_redeGrossa, contemCunha_translate, LinearIsometryEquiv.map_eq_zero_iff]
  K_boost := by
    intro s O f
    rw [mem_redeGrossa, mem_redeGrossa, contemCunha_boost, LinearIsometryEquiv.map_eq_zero_iff]
  U1_continuous := TGLExt.LightByTerm.light_translations_strongly_continuous
  null_no_eigen := TGLExt.LightByTerm.light_null_translations_no_eigen

/-- ★★★ `LightOneParticle` NÃO É VAZIO (por termo, sem hipótese). -/
theorem a_luz_de_uma_particula_tem_habitante : Nonempty LightOneParticle := ⟨luzDeRedeGrossa⟩

/-- ★ a rede grossa vê a cunha inteira: K(W) = H1. -/
theorem a_rede_grossa_ve_a_cunha_inteira : luzDeRedeGrossa.K TGL.SpecificAQFT.rightWedge = ⊤ := by
  show redeGrossa TGL.SpecificAQFT.rightWedge = ⊤
  unfold redeGrossa
  exact if_pos a_cunha_contem_cunha

/-- o controle: a REDE NULA (K ≡ 0) também habita o tipo — e é recusada pelo Fock (§4). -/
def luzDeRedeNula : LightOneParticle where
  helicity := 1
  helicity_light := Or.inl rfl
  K := fun _ => ⊥
  K_mono := fun _ _ _ => le_rfl
  K_local := by
    intro O₁ O₂ _ f hf g _
    have hf0 : f = 0 := (Submodule.mem_bot ℝ).mp hf
    subst hf0
    simp
  K_translate := by
    intro a O f
    show f ∈ (⊥ : Submodule ℝ H1) ↔ U1 a f ∈ (⊥ : Submodule ℝ H1)
    rw [Submodule.mem_bot, Submodule.mem_bot, LinearIsometryEquiv.map_eq_zero_iff]
  K_boost := by
    intro s O f
    show f ∈ (⊥ : Submodule ℝ H1) ↔ B0 s f ∈ (⊥ : Submodule ℝ H1)
    rw [Submodule.mem_bot, Submodule.mem_bot, LinearIsometryEquiv.map_eq_zero_iff]
  U1_continuous := TGLExt.LightByTerm.light_translations_strongly_continuous
  null_no_eigen := TGLExt.LightByTerm.light_null_translations_no_eigen

/-! ## 3. A parede do H2 por termo: o argumento de Mautner -/

section Mautner

variable {W : TGLSpecificAQFTWitness} {R : TGLModularRealization W} {N : KillingNormalization}

/-- as translações preservam o produto interno (U(a)* = U(−a)). -/
theorem U_inner_map (a : Fin 4 → ℝ) (ψ : W.H) : ⟪W.U a ψ, W.U a ψ⟫_ℂ = ⟪ψ, ψ⟫_ℂ := by
  rw [← ContinuousLinearMap.adjoint_inner_right, ← ContinuousLinearMap.star_eq_adjoint, W.U_star,
    ← mul_apply_eq_comp, ← W.U_add, neg_add_cancel, W.U_zero, one_apply_eq_self]

/-- um vetor com ⟪ψ, U ψ⟫ = ‖ψ‖² é fixo por U (igualdade em Cauchy–Schwarz para um unitário). -/
theorem fixo_pelo_produto_interno (a : Fin 4 → ℝ) (ψ : W.H)
    (h : ⟪ψ, W.U a ψ⟫_ℂ = ⟪ψ, ψ⟫_ℂ) : W.U a ψ = ψ := by
  have h' : ⟪W.U a ψ, ψ⟫_ℂ = ⟪ψ, ψ⟫_ℂ := by
    rw [← inner_conj_symm, h, inner_conj_symm]
  have h0 : ⟪W.U a ψ - ψ, W.U a ψ - ψ⟫_ℂ = 0 := by
    rw [inner_sub_left, inner_sub_right, inner_sub_right, U_inner_map, h, h']
    ring
  exact sub_eq_zero.mp (inner_self_eq_zero.mp h0)

/-- o inverso do boost é o boost oposto. -/
theorem boost_symm (B : WedgeBoostRep W) (s : ℝ) (x : W.H) : (B.V s).symm x = B.V (-s) x := by
  have h2 : B.V (s + -s) x = B.V s (B.V (-s) x) := by
    rw [B.V_add, LinearIsometryEquiv.coe_trans, Function.comp_apply]
  rw [add_neg_cancel, B.V_zero, LinearIsometryEquiv.coe_refl, id_eq] at h2
  apply (B.V s).injective
  rw [LinearIsometryEquiv.apply_symm_apply]
  exact h2

/-- o vácuo é fixo pelo inverso do boost. -/
theorem boost_symm_vac (B : WedgeBoostRep W) (s : ℝ) : (B.V s).symm W.vac = W.vac :=
  (B.V s).injective (by rw [LinearIsometryEquiv.apply_symm_apply, B.V_vac])

/-- a troca de relógio do Bisognano–Wichmann: −2π·(−s/2π) = s. -/
theorem relogio_modular (s : ℝ) : -(2 * Real.pi * (-s / (2 * Real.pi))) = s := by
  have hπ : (2 * Real.pi) ≠ 0 := by positivity
  rw [mul_div_cancel₀ (-s) hπ, neg_neg]

/-- ★★★ **MAUTNER**: um autovetor do grupo de boosts (autovalor unimodular) é FIXO pela translação nula. O boost
    dilata a direção nula (Λ_s n = e^s n), logo c ↦ ⟪ψ, U(c n) ψ⟫ é constante nos raios; a continuidade em c = 0
    dá ⟪ψ, U(l n) ψ⟫ = ‖ψ‖², e um unitário com essa igualdade fixa ψ. -/
theorem a_translacao_nula_fixa_o_autovetor (C : ContratoH2 W R N) (ψ : W.H) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hψ : ∀ s, C.boost.V s ψ = χ s • ψ) (l : ℝ) :
    W.U (l • nullDir) ψ = ψ := by
  have hcont : Continuous (fun c : ℝ => ⟪ψ, W.U (c • nullDir) ψ⟫_ℂ) := by
    have h1 : Continuous (fun c : ℝ => W.U (c • nullDir) ψ) :=
      Continuous.comp (g := fun a : Fin 4 → ℝ => W.U a ψ) (C.translations_continuous ψ)
        (continuous_id.smul continuous_const)
    exact continuous_const.inner h1
  have hinv : ∀ s : ℝ, ⟪ψ, W.U ((l * Real.exp s) • nullDir) ψ⟫_ℂ = ⟪ψ, W.U (l • nullDir) ψ⟫_ℂ := by
    intro s
    have hconj := C.boost.V_translations s (l • nullDir)
    have hmap : wedgeBoostMap s (l • nullDir) = (l * Real.exp s) • nullDir := by
      rw [wedgeBoostMap_smul, wedgeBoostMap_nullDir, smul_smul]
    rw [hmap] at hconj
    have hU : W.U ((l * Real.exp s) • nullDir) ψ =
        C.boost.V s (W.U (l • nullDir) ((C.boost.V s).symm ψ)) := by
      rw [← hconj, LinearIsometryEquiv.conjStarAlgEquiv_apply_apply]
    have key : ∀ y : W.H, ⟪ψ, C.boost.V s y⟫_ℂ = ⟪(C.boost.V s).symm ψ, y⟫_ℂ := by
      intro y
      conv_lhs => rw [← (C.boost.V s).apply_symm_apply ψ]
      exact LinearIsometryEquiv.inner_map_map _ _ _
    have hsymm : (C.boost.V s).symm ψ = χ (-s) • ψ := by
      rw [boost_symm, hψ]
    rw [hU, key, hsymm, map_smul, inner_smul_left, inner_smul_right, ← mul_assoc,
      Complex.conj_mul', hχ, Complex.ofReal_one, one_pow, one_mul]
  have h0 : Tendsto (fun s : ℝ => l * Real.exp s) atBot (𝓝 0) := by
    have := (tendsto_const_nhds : Tendsto (fun _ : ℝ => l) atBot (𝓝 l)).mul Real.tendsto_exp_atBot
    rwa [mul_zero] at this
  have hlim : Tendsto (fun s : ℝ => ⟪ψ, W.U ((l * Real.exp s) • nullDir) ψ⟫_ℂ) atBot
      (𝓝 ⟪ψ, W.U ((0 : ℝ) • nullDir) ψ⟫_ℂ) :=
    (hcont.tendsto 0).comp h0
  have hconst : Tendsto (fun s : ℝ => ⟪ψ, W.U ((l * Real.exp s) • nullDir) ψ⟫_ℂ) atBot
      (𝓝 ⟪ψ, W.U (l • nullDir) ψ⟫_ℂ) := by
    simp only [hinv]
    exact tendsto_const_nhds
  have hgl := tendsto_nhds_unique hconst hlim
  rw [zero_smul, W.U_zero, one_apply_eq_self] at hgl
  exact fixo_pelo_produto_interno _ ψ hgl

/-- ★★★★ **O BOOST NÃO TEM AUTOVETOR FORA DO VÁCUO** (todo habitante de `ContratoH2`, todo par). -/
theorem o_boost_nao_tem_autovetor_fora_do_vacuo (C : ContratoH2 W R N) (ψ : W.H) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hψ : ∀ s, C.boost.V s ψ = χ s • ψ) : ψ ∈ (ℂ ∙ W.vac) :=
  C.null_ergodic ψ (a_translacao_nula_fixa_o_autovetor C ψ χ hχ hψ)

/-- ★★★★ **O OPERADOR MODULAR NÃO TEM AUTOVETOR FORA DO VÁCUO**: o espectro pontual de Δ é {1}, com a reta do
    vácuo (Δ^{it} = V(−2πt), Bisognano–Wichmann como campo). -/
theorem o_operador_modular_nao_tem_autovetor_fora_do_vacuo (C : ContratoH2 W R N) (ψ : W.H)
    (χ : ℝ → ℂ) (hχ : ∀ t, ‖χ t‖ = 1) (hψ : ∀ t, C.Δit t ψ = χ t • ψ) : ψ ∈ (ℂ ∙ W.vac) := by
  refine o_boost_nao_tem_autovetor_fora_do_vacuo C ψ (fun s => χ (-s / (2 * Real.pi)))
    (fun s => hχ _) ?_
  intro s
  have h := hψ (-s / (2 * Real.pi))
  rw [C.bw, relogio_modular] at h
  exact h

/-- ★★★★ **O FLUXO DA CUNHA NÃO TEM OPERADOR PRÓPRIO NÃO ESCALAR**: se Ad V(s) x = χ(s)·x para x na álgebra da
    cunha, então x é escalar (xΩ é autovetor ⟹ xΩ = cΩ ⟹ x − c separa o vácuo). -/
theorem o_fluxo_da_cunha_nao_tem_operador_proprio (C : ContratoH2 W R N)
    (x : W.H →L[ℂ] W.H) (hx : x ∈ W.net TGL.SpecificAQFT.rightWedge) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hxχ : ∀ s, (C.boost.V s).conjStarAlgEquiv x = χ s • x) :
    ∃ c : ℂ, x = c • 1 := by
  have hev : ∀ s, C.boost.V s (x W.vac) = χ s • x W.vac := by
    intro s
    have h := congrArg (fun T : W.H →L[ℂ] W.H => T W.vac) (hxχ s)
    simp only [LinearIsometryEquiv.conjStarAlgEquiv_apply_apply, boost_symm_vac,
      _root_.smul_apply] at h
    exact h
  obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp
    (o_boost_nao_tem_autovetor_fora_do_vacuo C _ χ hχ hev)
  refine ⟨c, ?_⟩
  have hone : c • (1 : W.H →L[ℂ] W.H) ∈ (W.net TGL.SpecificAQFT.rightWedge).toStarSubalgebra :=
    (W.net TGL.SpecificAQFT.rightWedge).toStarSubalgebra.smul_mem (one_mem _) c
  have hmem : x - c • (1 : W.H →L[ℂ] W.H) ∈ W.net TGL.SpecificAQFT.rightWedge := sub_mem hx hone
  have hzero : (x - c • (1 : W.H →L[ℂ] W.H)) W.vac = 0 := by
    rw [_root_.sub_apply, _root_.smul_apply, one_apply_eq_self, hc, sub_self]
  exact sub_eq_zero.mp (W.vac_separating_wedge _ hmem hzero)

/-- ★★★★ **O CENTRALIZADOR DO VÁCUO NA CUNHA É TRIVIAL**: os pontos fixos do fluxo modular de R são ℂ·1. -/
theorem o_centralizador_do_vacuo_e_trivial (C : ContratoH2 W R N)
    (a : R.modular.wedgeAlgebra.toStarSubalgebra) (ha : ∀ t, R.modular.modularFlow t a = a) :
    ∃ c : ℂ, a.val = c • 1 := by
  obtain ⟨x, hx⟩ := a
  have hmem : x ∈ W.net TGL.SpecificAQFT.rightWedge := by
    rw [← R.modular.wedgeAlgebra_eq]
    exact hx
  refine o_fluxo_da_cunha_nao_tem_operador_proprio C x hmem (fun _ => 1) (fun _ => by simp) ?_
  intro s
  have h1 := C.flow_implemented (-s / (2 * Real.pi)) ⟨x, hx⟩
  rw [ha, C.bw, relogio_modular] at h1
  rw [one_smul]
  exact h1.symm

/-- ★★★★ **RECUSA**: um par cuja cunha tem um operador próprio NÃO escalar do fluxo modular de R não habita
    `ContratoH2` (para nenhum relógio N). Cobre o tipo I e a dimensão finita (unidades matriciais), o traço
    (tudo fixo) e o Nome de Cuntz (σ_t(S_μ) = 2^{−it|μ|}S_μ). -/
theorem nenhuma_cunha_com_operador_proprio_tem_H2
    (a : R.modular.wedgeAlgebra.toStarSubalgebra) (χ : ℝ → ℂ) (hχ : ∀ t, ‖χ t‖ = 1)
    (ha : ∀ t, ((R.modular.modularFlow t) a).val = χ t • a.val)
    (hns : ∀ c : ℂ, a.val ≠ c • 1) : IsEmpty (ContratoH2 W R N) := by
  refine ⟨fun C => ?_⟩
  obtain ⟨x, hx⟩ := a
  have hmem : x ∈ W.net TGL.SpecificAQFT.rightWedge := by
    rw [← R.modular.wedgeAlgebra_eq]
    exact hx
  have hV : ∀ s, (C.boost.V s).conjStarAlgEquiv x = χ (-s / (2 * Real.pi)) • x := by
    intro s
    have h1 := C.flow_implemented (-s / (2 * Real.pi)) ⟨x, hx⟩
    rw [ha, C.bw, relogio_modular] at h1
    exact h1.symm
  obtain ⟨c, hc⟩ := o_fluxo_da_cunha_nao_tem_operador_proprio C x hmem _ (fun s => hχ _) hV
  exact hns c hc

end Mautner

/-! ## 4. O objeto que resta: a cunha ergódica -/

/-- **CunhaErgodica** — o que todo habitante por termo de H2 carrega: álgebra de von Neumann NÃO abeliana com
    vácuo cíclico e separador, um grupo unitário contínuo que fixa o vácuo e preserva a álgebra, KMS a β = 1 para
    Δ^{it} = V(−2πt), e fluxo ERGÓDICO (sem autovetor fora do vácuo, sem operador próprio não escalar).
    [KNOWN: Connes 1973 — álgebra não abeliana com estado fiel de centralizador trivial é fator de tipo III₁.] -/
structure CunhaErgodica where
  H : Type
  [instN : NormedAddCommGroup H]
  [instI : InnerProductSpace ℂ H]
  [instC : CompleteSpace H]
  M : VonNeumannAlgebra H
  Ω : H
  Ω_norm : ‖Ω‖ = 1
  V : ℝ → (H ≃ₗᵢ[ℂ] H)
  V_zero : V 0 = LinearIsometryEquiv.refl ℂ H
  V_add : ∀ a b : ℝ, V (a + b) = (V b).trans (V a)
  V_continuous : ∀ ψ : H, Continuous (fun s : ℝ => V s ψ)
  V_vac : ∀ s : ℝ, V s Ω = Ω
  V_alg : ∀ (s : ℝ) (x : H →L[ℂ] H), x ∈ M → (V s).conjStarAlgEquiv x ∈ M
  cyclic : Dense ((Submodule.span ℂ ((fun T : H →L[ℂ] H => T Ω) '' (M : Set (H →L[ℂ] H))) :
    Submodule ℂ H) : Set H)
  separating : ∀ a ∈ M, (a : H →L[ℂ] H) Ω = 0 → a = 0
  nonabelian : ∃ a ∈ M, ∃ b ∈ M, a * b ≠ b * a
  infinite : ¬ FiniteDimensional ℂ H
  Δ : ℝ → (H ≃ₗᵢ[ℂ] H)
  Δ_eq : ∀ t : ℝ, Δ t = V (-(2 * Real.pi * t))
  kms : KMSBody M Ω (fun t => Δ (-t)) 1
  sem_autovetor : ∀ (ψ : H) (χ : ℝ → ℂ), (∀ s, ‖χ s‖ = 1) → (∀ s, V s ψ = χ s • ψ) → ψ ∈ (ℂ ∙ Ω)
  sem_operador_proprio : ∀ (x : H →L[ℂ] H), x ∈ M → ∀ (χ : ℝ → ℂ), (∀ s, ‖χ s‖ = 1) →
    (∀ s, (V s).conjStarAlgEquiv x = χ s • x) → ∃ c : ℂ, x = c • 1

attribute [instance] CunhaErgodica.instN CunhaErgodica.instI CunhaErgodica.instC

/-- ★★★★ **O PREÇO POR TERMO DO H2**: todo habitante de `ContratoH2 W R N` constrói uma `CunhaErgodica`. -/
def aCunhaDoH2 {W : TGLSpecificAQFTWitness} {R : TGLModularRealization W} {N : KillingNormalization}
    (C : ContratoH2 W R N) : CunhaErgodica where
  H := W.H
  M := W.net TGL.SpecificAQFT.rightWedge
  Ω := W.vac
  Ω_norm := W.vac_norm
  V := C.boost.V
  V_zero := C.boost.V_zero
  V_add := C.boost.V_add
  V_continuous := C.boost.V_continuous
  V_vac := C.boost.V_vac
  V_alg := by
    intro s x hx
    have h := C.boost.V_net s TGL.SpecificAQFT.rightWedge x hx
    rwa [boost_image_rightWedge] at h
  cyclic := W.vac_cyclic_wedge
  separating := W.vac_separating_wedge
  nonabelian := W.wedge_nonabelian
  infinite := R.infiniteHilbert
  Δ := C.Δit
  Δ_eq := C.bw
  kms := C.kms
  sem_autovetor := fun ψ χ hχ hψ => o_boost_nao_tem_autovetor_fora_do_vacuo C ψ χ hχ hψ
  sem_operador_proprio := fun x hx χ hχ h => o_fluxo_da_cunha_nao_tem_operador_proprio C x hx χ hχ h

/-! ## 5. O certificado de Fock e o de Maxwell -/

/-- o relógio padrão: o ponto (0, 1, 0, 0) da cunha. -/
def relogioPadrao : KillingNormalization :=
  ⟨![0, 1, 0, 0], by
    change |(0 : ℝ)| < 1
    rw [abs_zero]
    exact one_pos⟩

/-- ★★★ todo certificado de Fock carrega uma cunha ergódica (via o H2 da luz, `lightH2`). -/
def aCunhaDoFock {L : LightOneParticle} (C : FockCertificate L) : CunhaErgodica :=
  aCunhaDoH2 (lightH2 C relogioPadrao)

/-- ★★★★ **NO FOCK, O BOOST SEGUNDO-QUANTIZADO NÃO TEM OPERADOR PRÓPRIO NÃO ESCALAR NA CUNHA**: se
    Ad Γ(B(s)) x = χ(s)·x para x em R(K(W)), então x é escalar. -/
theorem o_fock_nao_tem_operador_proprio_do_boost {L : LightOneParticle} (C : FockCertificate L)
    (x : C.F →L[ℂ] C.F) (hx : x ∈ C.R (L.K TGL.SpecificAQFT.rightWedge)) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hxχ : ∀ s, (C.Γ (B0 s)).conjStarAlgEquiv x = χ s • x) :
    ∃ c : ℂ, x = c • 1 :=
  o_fluxo_da_cunha_nao_tem_operador_proprio (lightH2 C relogioPadrao) x hx χ hχ hxχ

/-- ★★★ **CONTROLE**: se o subespaço da cunha é isotrópico, R(K(W)) é abeliana e NENHUM certificado de Fock existe. -/
theorem a_cunha_isotropica_nao_tem_fock (L : LightOneParticle)
    (hiso : ∀ f ∈ L.K TGL.SpecificAQFT.rightWedge, ∀ g ∈ L.K TGL.SpecificAQFT.rightWedge,
      (⟪f, g⟫_ℂ).im = 0) : IsEmpty (FockCertificate L) := by
  refine ⟨fun C => ?_⟩
  obtain ⟨a, ha, b, hb, hab⟩ := C.wedge_nonabelian
  exact hab (C.R_local _ _ hiso a ha b hb).eq

/-- ★★ a rede nula é recusada pelo Fock. -/
theorem a_rede_nula_nao_tem_fock : IsEmpty (FockCertificate luzDeRedeNula) := by
  refine a_cunha_isotropica_nao_tem_fock luzDeRedeNula ?_
  intro f hf g _
  have hf0 : f = 0 := (Submodule.mem_bot ℝ).mp hf
  subst hf0
  simp

/-- ★★★ **CONTROLE DE MAXWELL**: o tensor identicamente nulo não habita o certificado (o estado coerente de energia
    modular não nula, pelo elo da carga, exige carga nula não nula). -/
theorem o_tensor_nulo_nao_habita_maxwell {L : LightOneParticle} {C : FockCertificate L}
    (M : MaxwellCertificate C) : ¬ (∀ (ψ : C.F) (x : Fin 4 → ℝ), M.T.T ψ x = 0) := by
  intro h0
  obtain ⟨ψ, hψ, k, hk, hk0⟩ := M.nontrivial
  have hq := M.charge_link ψ hψ k hk
  have hc : nullPlaneCharge M.T.toStressTensorData ψ = 0 := by
    unfold nullPlaneCharge nullEnergy pairing
    simp [h0]
  exact hk0 (by rw [hq, hc, mul_zero])

/-! ## 6. As três bandeiras -/

/-- ★★★★ **AS TRÊS BANDEIRAS POR TERMO PEDEM UMA CUNHA ERGÓDICA**: habitar por termo o tipo de
    `qgPrice_H2_…` (ContratoH2), de `qgPrice_H3_…` (ContratoH3, que contém um H2), de
    `qgImport_H3_horizonEquilibriumData_produced` (ContratoImportH3, indexado por um H2) ou o certificado de Fock
    dá um habitante de `CunhaErgodica` — um fator III₁ com fluxo modular ergódico [KNOWN: Connes 1973]. -/
theorem as_tres_bandeiras_pedem_uma_cunha_ergodica :
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization),
      ContratoH2 W R N → Nonempty CunhaErgodica) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W), ContratoH3 W R N T → Nonempty CunhaErgodica) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W) (h2 : ContratoH2 W R N), ContratoImportH3 W R N T h2 →
        Nonempty CunhaErgodica) ∧
    (∀ L : LightOneParticle, FockCertificate L → Nonempty CunhaErgodica) :=
  ⟨fun _ _ _ C => ⟨aCunhaDoH2 C⟩, fun _ _ _ _ C => ⟨aCunhaDoH2 C.H2⟩,
    fun _ _ _ _ h2 _ => ⟨aCunhaDoH2 h2⟩, fun _ C => ⟨aCunhaDoFock C⟩⟩

end TGLExt.OPrecoPorTermoDaLuz
