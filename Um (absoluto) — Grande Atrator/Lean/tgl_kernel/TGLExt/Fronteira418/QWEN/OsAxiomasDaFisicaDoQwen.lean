import TGLExt.OInvarianteDeConnesDeCuntz
import TGLExt.OTomitaDeCuntz
import TGLExt.SpinorObstruction
import TGLExt.ASombraDoGravitonEALeitura
import TGLExt.AEntropiaRelativa
import TGLExt.BisognanoWichmann
import TGLExt.OTauEstrelaEAEscalaDaCunha
import TGLExt.AOrdemDosOperadores
import TGLExt.TheImportedSecondQuantization
import TGLExt.ErgodicidadeDeMautner

set_option autoImplicit false

/-!
# Os axiomas de física do Qwen: o que o kernel já prova, o que é parede, o que fica fora

Operador (31/12/2026): «precisamos provar os teoremas do qwen tb». Os módulos de 24/12 do pacote do Qwen
(PR 1 do repositório QWEN) declaram cerca de cinquenta `axiom`, quase todos com conclusão `True`. Aqui cada
um recebe, sem axioma novo:

* o teorema selado do kernel que prova o conteúdo dele na álgebra do Nome (a álgebra de Cuntz na
  representação GNS do estado KMS), reexportado com nome próprio; ou
* uma parede em teorema, quando o enunciado dele é falso como está; ou
* a marca «fora», quando nem o kernel nem o Mathlib têm a estrutura (a lista está no fim).

| axioma do Qwen | aqui |
|---|---|
| `StandardSubspace.exists_cyclic_separating_vector` | `o_vacuo_e_ciclico`, `o_vacuo_e_separador` |
| `tomita_theorem` | `tomita_no_nome` (`J M J ⊆ M′`) |
| `takesaki_theorem` | `takesaki_no_nome` (`Δ^{it} = U₋ₜ`, `Sp(Δ) = {0} ∪ {2ᵏ}`) |
| `kms_condition`, `vacuum_is_kms_for_modular_flow` | `kms_no_nome`, `o_vacuo_e_kms_no_fecho` |
| `araki_woods_uniqueness` | `o_kms_e_unico_no_nome` |
| `vacuum_is_kms_for_boosts`, `bisognano_wichmann_theorem` | `a_luz_e_kms_no_fluxo_modular`, `o_fluxo_do_gibbs_e_o_impulso` |
| `typeIII_1_characterization`, `qft_local_algebras_are_III_1`, `h2_implies_local_algebra_is_III_1` | parede `o_nome_nao_e_III_1` |
| `IsTypeIII_1` (axioma opaco), `typeIII_1_implies_typeIII` | `o_invariante_de_connes_no_nome`, `o_tipo_III_do_nome` |
| `factor_classification_exhaustive` (o Nome é fator) | `o_nome_e_fator` |
| `unruh_temperature_in_TGL`, `unruh_temperature_from_BW`, `unruh_temperature_equals_beta_TGL` | paredes `a_cunha_nao_fixa_o_segundo`, `todo_tempo_e_de_uma_cunha`, `a_lei_de_maio_nao_e_o_gerador` |
| `CCR` (com operadores limitados) | paredes `wielandt`, `a_ccr_do_qwen_e_falsa`; no finito `a_ordem_importa` |
| `CAR` | `a_car_de_um_modo` |
| `arakiRelativeEntropy` (em dimensão finita) | `a_entropia_relativa_nao_e_negativa`, `a_entropia_relativa_so_zera_no_proprio` |
| vácuo único (`fock_certificate_of_light`, parte) | `o_vacuo_e_o_unico_fixo_do_impulso` |
| `shadowMap_is_intertwiner`, `electron_has_spin_half`, `electron_is_shadow_of_graviton` | paredes `nenhuma_projecao_leva_spin_inteiro_a_meio`, `a_sombra_le_so_o_traco` |

Fora (nem o kernel nem o Mathlib têm a estrutura; não se finge prova): BRST e Kugo–Ojima, a equação mestra
quântica, a ausência de anomalia, a completude no UV; o produto cruzado de von Neumann, a dualidade de
Takesaki e o subespaço padrão contínuo; a classificação de Murray–von Neumann; as leis de área (rede com
lacuna, campo livre, gravitacional, geral, densidade modular, pela cunha, pelo produto cruzado, até a
pêntada); `H3 ↔ KMS` e o canto de Breuer; os operadores de criação e aniquilação no Fock (`a(f)Ω = 0`,
`N Ω = 0`, `dΓ(1) = N`); a periodicidade de Bott.

Quatro línguas, uma linha cada:
* TGL: o Nome é tipo III com `S(M) ⊆ {0} ∪ {2ᵏ}`, não III₁; o resto do que o Qwen pediu vale nele.
* Linguística: o Qwen escreveu os títulos dos teoremas; o kernel já tinha as frases.
* Teológica: o que não se pode comutar (`[a, a†] = 1`) não cabe em vaso limitado.
* Jurídica: o que está selado se cita; o que é falso se refuta; o que não tem estrutura fica fora dos autos.
-/

namespace TGLExt.OsAxiomasDaFisicaDoQwen

open scoped InnerProductSpace

/-! ## 1. Tomita–Takesaki na álgebra do Nome -/

/-- O vácuo é cíclico para o fecho de von Neumann `M` das isometrias de Cuntz. -/
alias o_vacuo_e_ciclico := TGLExt.OInvarianteDeConnesDeCuntz.ciclico_vacuo

/-- O vácuo é separador para `M`. -/
alias o_vacuo_e_separador := TGLExt.OInvarianteDeConnesDeCuntz.separador_vacuo

/-- `tomita_theorem`: `J` é involução antiunitária, fixa `Ω`, e `J M J ⊆ M′`. -/
alias tomita_no_nome := TGLExt.OConjugacaoModularDeCuntz.o_J_de_tomita_de_cuntz

/-- `takesaki_theorem`: o fecho do operador de Tomita é `J Δ^{1/2}`, `Δ^{it} = U₋ₜ` (o grupo modular é o
calibre), `Sp(Δ) = {0} ∪ {2ᵏ}` e `λ = 1/2`. -/
alias takesaki_no_nome := TGLExt.OTomitaDeCuntz.o_tomita_de_cuntz

/-- `kms_condition`: o estado do Nome é KMS em todos os monômios. -/
alias kms_no_nome := TGLExt.OEstadoKMSDeCuntz.estadoKMS_e_KMS

/-- A relação KMS vale em todo o fecho `M`. -/
alias o_vacuo_e_kms_no_fecho := TGLExt.OFatorDeCuntz.kms_em_M

/-- `araki_woods_uniqueness`: o estado KMS é único. -/
alias o_kms_e_unico_no_nome := TGLExt.OEstadoKMSDeCuntz.o_estado_kms_e_unico

/-- `factor_classification_exhaustive`, na parte que se aplica: `M` é fator (`M ∩ M′ = ℂ·1`). -/
alias o_nome_e_fator := TGLExt.OFatorDeCuntz.o_fator_de_cuntz

/-- `typeIII_1_implies_typeIII`, na parte que se aplica: no Nome não há traço nem representação em matrizes,
e a condição KMS só vale em `β = ln 2`. -/
alias o_tipo_III_do_nome := TGLExt.OTipoIIIDeCuntz.o_tipo_III_do_nome

/-- O invariante de Connes do Nome, sem condição: `0, 1 ∈ S(M) ⊆ {0} ∪ {2ᵏ}`. -/
alias o_invariante_de_connes_no_nome := TGLExt.OInvarianteDeConnesDeCuntz.o_invariante_de_connes_de_cuntz

theorem dois_zpow_ne_tres (k : ℤ) : (2 : ℝ) ^ k ≠ 3 := by
  intro h
  rcases le_or_gt k 1 with hk | hk
  · have h2 : (2 : ℝ) ^ k ≤ (2 : ℝ) ^ (1 : ℤ) := zpow_le_zpow_right₀ (by norm_num) hk
    rw [h, zpow_one] at h2
    norm_num at h2
  · have h2 : (2 : ℝ) ^ (2 : ℤ) ≤ (2 : ℝ) ^ k := zpow_le_zpow_right₀ (by norm_num) (by omega)
    rw [h] at h2
    norm_num at h2

/-- ★ PAREDE (`typeIII_1_characterization`, `qft_local_algebras_are_III_1`): o Nome NÃO é III₁. III₁ pede
`S(M) = [0, ∞)`; no Nome `3 ∉ S(M)`, porque `S(M) ⊆ {0} ∪ {2ᵏ}`. -/
theorem o_nome_nao_e_III_1 :
    ¬ ∀ r : ℝ, 0 ≤ r →
      ((r : ℝ) : ℂ) ∈ TGLExt.OTomitaDeCadaEstado.invarianteS TGLExt.OGNSDeCuntz.M := by
  intro h
  have h3 := TGLExt.OInvarianteDeConnesDeCuntz.o_invariante_de_connes_de_cuntz.2.2 (h 3 (by norm_num))
  rcases (Set.mem_union _ _ _).mp h3 with h0 | ⟨k, hk⟩
  · have h0' : ((3 : ℝ) : ℂ) = 0 := Set.mem_singleton_iff.mp h0
    norm_num at h0'
  · have hk' : (((2 : ℝ) ^ k : ℝ) : ℂ) = ((3 : ℝ) : ℂ) := hk
    exact dois_zpow_ne_tres k (Complex.ofReal_injective hk')

/-! ## 2. KMS dos impulsos e Bisognano–Wichmann -/

/-- `vacuum_is_kms_for_boosts`: na rede da luz do kernel, o vácuo é KMS para o fluxo modular em `β = 1`. -/
alias a_luz_e_kms_no_fluxo_modular := TGLExt.ImportedSQ.light_kms

/-- `bisognano_wichmann_theorem`, em dimensão finita: o fluxo modular do estado de Gibbs de `K` é a
conjugação pelo grupo de `K` à velocidade `2π`. -/
alias o_fluxo_do_gibbs_e_o_impulso := TGLExt.sigma_gibbs_boost

/-- O vácuo é o único vetor fixo de um só impulso da luz (Mautner). -/
alias o_vacuo_e_o_unico_fixo_do_impulso :=
  TGLExt.ErgodicidadeDeMautner.o_fixo_de_um_so_boost_da_luz_e_o_vacuo

/-! ## 3. A temperatura de Unruh e betatgl: a parede da escala -/

/-- PAREDE (`unruh_temperature_in_TGL`, `unruh_temperature_equals_beta_TGL`): mudar a unidade da
aceleração muda τ★; a estrutura modular não fixa o segundo. -/
alias a_cunha_nao_fixa_o_segundo :=
  TGLExt.OTauEstrelaEAEscalaDaCunha.a_estrutura_modular_nao_fixa_o_segundo

/-- PAREDE: todo tempo positivo é o τ★ de alguma cunha. -/
alias todo_tempo_e_de_uma_cunha :=
  TGLExt.OTauEstrelaEAEscalaDaCunha.todo_tempo_e_o_tau_estrela_de_uma_cunha

/-- PAREDE: a lei de maio (com κ) não é a constante do gerador (com betatgl). -/
alias a_lei_de_maio_nao_e_o_gerador :=
  TGLExt.OTauEstrelaEAEscalaDaCunha.a_lei_de_maio_nao_e_a_constante_do_gerador

/-! ## 4. CCR e CAR -/

/-- O comutador com as potências: de `[A, B] = c` sai `[A, Bⁿ⁺¹] = (n + 1) c Bⁿ`. -/
theorem comutador_potencia {R : Type*} [Ring R] [Algebra ℂ R] (A B : R) (c : ℂ)
    (h : A * B - B * A = c • (1 : R)) (n : ℕ) :
    A * B ^ (n + 1) - B ^ (n + 1) * A = (((n : ℂ) + 1) * c) • B ^ n := by
  induction n with
  | zero => simpa using h
  | succ n ih =>
    have e : A * B ^ (n + 1 + 1) - B ^ (n + 1 + 1) * A =
        (A * B ^ (n + 1) - B ^ (n + 1) * A) * B + B ^ (n + 1) * (A * B - B * A) := by
      rw [pow_succ B (n + 1)]
      generalize B ^ (n + 1) = X
      noncomm_ring
    rw [e, ih, h, smul_mul_assoc, ← pow_succ, mul_smul_comm, mul_one, ← add_smul]
    congr 1
    push_cast
    ring

/-- ★ PAREDE (Wielandt): numa álgebra normada não trivial, `[A, B] = c·1` força `c = 0`. -/
theorem wielandt {R : Type*} [NormedRing R] [NormedAlgebra ℂ R] [Nontrivial R] (A B : R) (c : ℂ)
    (h : A * B - B * A = c • (1 : R)) : c = 0 := by
  by_contra hc
  have hpow : ∀ n : ℕ, B ^ n ≠ 0 := by
    intro n
    induction n with
    | zero =>
      rw [pow_zero]
      exact one_ne_zero
    | succ n ih =>
      intro hz
      have e := comutador_potencia A B c h n
      rw [hz, mul_zero, zero_mul, sub_zero] at e
      have h2 : ((n : ℂ) + 1) * c ≠ 0 := mul_ne_zero (Nat.cast_add_one_ne_zero n) hc
      have hk : (((n : ℂ) + 1) * c)⁻¹ • ((((n : ℂ) + 1) * c) • B ^ n) = B ^ n := by
        rw [smul_smul, inv_mul_cancel₀ h2, one_smul]
      rw [← e, smul_zero] at hk
      exact ih hk.symm
  have hbound : ∀ n : ℕ, ((n : ℝ) + 1) * ‖c‖ ≤ 2 * (‖A‖ * ‖B‖) := by
    intro n
    have e := comutador_potencia A B c h n
    have hn : 0 < ‖B ^ n‖ := norm_pos_iff.mpr (hpow n)
    have hn1 : ‖((n : ℂ) + 1)‖ = (n : ℝ) + 1 := by
      exact_mod_cast Complex.norm_natCast (n + 1)
    have hb : ‖B ^ (n + 1)‖ ≤ ‖B ^ n‖ * ‖B‖ := by
      rw [pow_succ]
      exact norm_mul_le _ _
    have h1 : ‖A * B ^ (n + 1) - B ^ (n + 1) * A‖ ≤ 2 * (‖A‖ * ‖B‖) * ‖B ^ n‖ := by
      have hs := norm_sub_le (A * B ^ (n + 1)) (B ^ (n + 1) * A)
      have ha := norm_mul_le A (B ^ (n + 1))
      have hb' := norm_mul_le (B ^ (n + 1)) A
      have hA := mul_le_mul_of_nonneg_left hb (norm_nonneg A)
      have hA' := mul_le_mul_of_nonneg_right hb (norm_nonneg A)
      nlinarith
    rw [e, norm_smul, norm_mul, hn1] at h1
    exact le_of_mul_le_mul_right h1 hn
  have hc' : 0 < ‖c‖ := norm_pos_iff.mpr hc
  obtain ⟨n, hn⟩ := exists_nat_gt (2 * (‖A‖ * ‖B‖) / ‖c‖)
  rw [div_lt_iff₀ hc'] at hn
  have h3 := hbound n
  have e3 : ((n : ℝ) + 1) * ‖c‖ = (n : ℝ) * ‖c‖ + ‖c‖ := by ring
  linarith

/-- ★ PAREDE (`CCR` como o Qwen a escreveu, com operadores limitados `H₁ →L[ℂ] H₁`): para `f ≠ 0` não há
`a(f)`, `a†(g)` limitados com `a(f) a†(g) − a†(g) a(f) = ⟪f, g⟫·1` para todo `g`. A CCR só vive com
operadores ilimitados. -/
theorem a_ccr_do_qwen_e_falsa {H R : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    [NormedRing R] [NormedAlgebra ℂ R] [Nontrivial R] (a ad : H → R) (f : H) (hf : f ≠ 0) :
    ¬ ∀ g : H, a f * ad g - ad g * a f = ⟪f, g⟫_ℂ • (1 : R) := by
  intro h
  exact hf (inner_self_eq_zero.mp (wielandt (a f) (ad f) _ (h f)))

/-- No finito: a ordem dos operadores importa, e `[a, a†] = s` força `s = 0`. -/
alias a_ordem_importa := TGLExt.AOrdemDosOperadores.a_ordem_dos_operadores_importa

/-- [DEF] O modo fermiônico em `ℂ²`: `b = |0⟩⟨1|`. -/
noncomputable def bFermion : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 0, 0]

/-- [DEF] O seu adjunto escrito: `b† = |1⟩⟨0|`. -/
noncomputable def bFermionAdj : Matrix (Fin 2) (Fin 2) ℂ := !![0, 0; 1, 0]

theorem bFermion_conj : bFermion.conjTranspose = bFermionAdj := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [bFermion, bFermionAdj]

/-- ★ **A CAR de um modo** (`CAR`): `b b† + b† b = 1` e `b² = 0`. -/
theorem a_car_de_um_modo :
    bFermion * bFermion.conjTranspose + bFermion.conjTranspose * bFermion = 1 ∧
      bFermion * bFermion = 0 := by
  rw [bFermion_conj]
  simp only [bFermion, bFermionAdj, Matrix.mul_fin_two, Matrix.one_fin_two]
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;> simp
  · ext i j
    fin_cases i <;> fin_cases j <;> simp

/-! ## 5. A entropia relativa (Araki, em dimensão finita) -/

/-- `arakiRelativeEntropy`: a entropia relativa não é negativa. -/
alias a_entropia_relativa_nao_e_negativa := TGLExt.AEntropiaRelativa.a_entropia_relativa_nao_e_negativa

/-- …e só se anula no próprio estado. -/
alias a_entropia_relativa_so_zera_no_proprio :=
  TGLExt.AEntropiaRelativa.a_entropia_relativa_so_se_anula_no_proprio

/-! ## 6. A sombra do gráviton e o spin ½ -/

/-- PAREDE (`shadowMap_is_intertwiner`, `electron_has_spin_half`): nenhuma projeção linear entrelaçante
leva spin inteiro a spin ½. -/
alias nenhuma_projecao_leva_spin_inteiro_a_meio :=
  TGLExt.SpinorObstruction.no_linear_map_integer_to_half_spin

/-- PAREDE (`electron_is_shadow_of_graviton`): a sombra do gráviton lê só o traço; os modos TT não têm
sombra. -/
alias a_sombra_le_so_o_traco := TGLExt.ASombraDoGraviton.a_sombra_do_graviton_e_a_leitura

end TGLExt.OsAxiomasDaFisicaDoQwen
