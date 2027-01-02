import TGLExt.F1Fecho394.CanonicalFockModularCoreInputR1
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Complex.Basic
import Mathlib.LinearAlgebra.Prod

set_option autoImplicit false

/-!
# O que ficou fora da física do Qwen: o que agora é teorema, o que segue fora

Operador (02/01/2027): «absorva tudo» — o PR 1 do repositório QWEN. O PR 46
(`OsAxiomasDaFisicaDoQwen`) deu teorema ou parede a cerca de cinquenta axiomas de física dos módulos de
24/12, e deixou fora o que nem o kernel nem o Mathlib tinham. Aqui o que desse resto cabe em teorema
honesto (finito, ou algébrico sem norma), e o que sobrou da `TGL_KernelBridge`.

| axioma do Qwen | aqui |
|---|---|
| `Fock.CCR` (com operadores, sem norma) | `a_ccr_no_fock_algebrico` (`[a, a†] = 1` exata no Fock algébrico de um modo) |
| `Fock.vacuum_annihilated` | `o_vacuo_e_aniquilado` |
| `Fock.vacuum_has_zero_particles` | `o_vacuo_nao_tem_particula`, `o_numero_e_cria_aniquila` |
| `Fock.secondQuantization_of_identity_is_number` | `a_segunda_quantizacao_da_identidade_e_o_numero` |
| `KernelBridge.psion_lives_in_fock_space` | `o_fock_da_luz_e_habitado` (o kernel habita `FockCertificate` desde a v406) |
| `BRST`: cohomologia `ker Q / im Q` | `a_imagem_de_q_mora_no_nucleo` |
| `BRST.kugo_ojima_theorem` (mecanismo do quarteto) | `o_dublete_nao_tem_cohomologia` (em miniatura) |
| `Factor.factor_classification_exhaustive` | parede (leitura) `a_classificacao_do_qwen_e_tautologia` |
| `KernelBridge.breuer_corner_is_modular_gap` | `o_canto_de_breuer_pelo_log` (com `|x|`); parede `o_canto_de_um_lado_so_e_falso`; `a_lacuna_modular_do_nome` |
| `KernelBridge.area_law_implies_pentad_last_term` | `o_ultimo_termo_da_pentada` (álgebra de Clausius) |
| leis de área (parte finita) | `a_entropia_nao_passa_do_log`, `a_cota_do_corte` (`k` letras guardam `≤ k·ln 2`) |

Segue fora (não se finge prova): a cohomologia BRST da própria TGL (`H¹(Q_TGL) = 0`, equação mestra
quântica, completude no UV — o kernel não define `Q_TGL`); o produto cruzado de von Neumann, a dualidade
de Takesaki e o subespaço padrão contínuo; o teorema de comparação de Murray–von Neumann; as leis de área
físicas (rede com lacuna, campo livre, gravitacional, densidade modular); `H3 ↔ KMS`; a periodicidade de
Bott; a criação e aniquilação em `ℱ(H₁)` para `H₁` qualquer (aqui só um modo). `GateUpdater` e
`ProofSketches` do Qwen são texto (mapa de bandeiras do um.py e roteiros), sem enunciado a provar.

Quatro línguas, uma linha cada:
* TGL: a CCR vive onde não há norma; com norma, é a parede `wielandt` (PR 46).
* Linguística: «exaustivo» por definição não é classificação, é dicionário.
* Teológica: o dublete se anula a si mesmo; só o que não é par fica como estado.
* Jurídica: o último termo da pêntada é consequência aritmética das três premissas; a premissa da
  área é que segue fora dos autos.
-/

namespace TGLExt.OQueFicouForaDaFisicaDoQwen

/-! ## 1. O Fock algébrico de um modo: a CCR exata onde não há norma -/

/-- [DEF] O aniquilador no Fock algébrico de um modo: `(a ψ)(n) = √(n+1) ψ(n+1)`. -/
noncomputable def aniquila (ψ : ℕ → ℂ) : ℕ → ℂ := fun n => (Real.sqrt (n + 1) : ℂ) * ψ (n + 1)

/-- [DEF] O criador: `(a† ψ)(0) = 0`, `(a† ψ)(n+1) = √(n+1) ψ(n)`. -/
noncomputable def cria (ψ : ℕ → ℂ) : ℕ → ℂ
  | 0 => 0
  | n + 1 => (Real.sqrt (n + 1) : ℂ) * ψ n

/-- [DEF] O número: `(N ψ)(n) = n ψ(n)`. -/
def numero (ψ : ℕ → ℂ) : ℕ → ℂ := fun n => (n : ℂ) * ψ n

/-- [DEF] O vácuo `|0⟩`. -/
def vacuo : ℕ → ℂ := fun n => if n = 0 then 1 else 0

/-- [DEF] A segunda quantização de um operador `c·1` do espaço de uma partícula `ℂ`:
`(dΓ(c) ψ)(n) = n·c·ψ(n)`. -/
def segundaQuantizacao (c : ℂ) (ψ : ℕ → ℂ) : ℕ → ℂ := fun n => (n : ℂ) * c * ψ n

theorem raiz_vezes_raiz (n : ℕ) : (Real.sqrt (n + 1) : ℂ) * (Real.sqrt (n + 1) : ℂ) = (n : ℂ) + 1 := by
  rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by positivity)]
  push_cast
  ring

/-- ★★ A CCR `[a, a†] = 1` vale exatamente no Fock algébrico (sequências, sem norma). É a outra face
da parede `wielandt` do PR 46: com operadores limitados ela é impossível; aqui o criador não é
limitado e ela vale. -/
theorem a_ccr_no_fock_algebrico (ψ : ℕ → ℂ) : aniquila (cria ψ) - cria (aniquila ψ) = ψ := by
  funext n
  cases n with
  | zero => simp [aniquila, cria]
  | succ m =>
    simp only [Pi.sub_apply, aniquila, cria]
    rw [← mul_assoc, ← mul_assoc, raiz_vezes_raiz, raiz_vezes_raiz]
    push_cast
    ring

/-- ★ O número é `a† a`. -/
theorem o_numero_e_cria_aniquila (ψ : ℕ → ℂ) : cria (aniquila ψ) = numero ψ := by
  funext n
  cases n with
  | zero => simp [cria, numero]
  | succ m =>
    simp only [cria, aniquila, numero]
    rw [← mul_assoc, raiz_vezes_raiz]
    push_cast
    ring

/-- ★ `a Ω = 0` (`vacuum_annihilated`). -/
theorem o_vacuo_e_aniquilado : aniquila vacuo = 0 := by
  funext n
  simp [aniquila, vacuo]

/-- ★ `N Ω = 0` (`vacuum_has_zero_particles`). -/
theorem o_vacuo_nao_tem_particula : numero vacuo = 0 := by
  funext n
  by_cases h : n = 0 <;> simp [numero, vacuo, h]

/-- ★ `dΓ(1) = N` (`secondQuantization_of_identity_is_number`), em um modo. -/
theorem a_segunda_quantizacao_da_identidade_e_o_numero : segundaQuantizacao 1 = numero := by
  funext ψ n
  simp [segundaQuantizacao, numero]

/-! ## 2. BRST em miniatura -/

/-- ★ Com `Q² = 0`, a imagem de `Q` mora no núcleo: a cohomologia `ker Q / im Q` está definida. -/
theorem a_imagem_de_q_mora_no_nucleo {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (Q : M →ₗ[R] M) (hQ : Q ∘ₗ Q = 0) : LinearMap.range Q ≤ LinearMap.ker Q := by
  rintro _ ⟨m, rfl⟩
  simpa using congrArg (fun F => F m) hQ

/-- [DEF] O dublete BRST: `Q (a, b) = (0, a)`. -/
def dublete : (ℝ × ℝ) →ₗ[ℝ] (ℝ × ℝ) :=
  LinearMap.inr ℝ ℝ ℝ ∘ₗ LinearMap.fst ℝ ℝ ℝ

/-- ★ O mecanismo de Kugo–Ojima em miniatura: o dublete tem `Q² = 0` e núcleo igual à imagem — não
leva estado físico. -/
theorem o_dublete_nao_tem_cohomologia :
    dublete ∘ₗ dublete = 0 ∧ LinearMap.ker dublete = LinearMap.range dublete := by
  refine ⟨LinearMap.ext fun v => by simp [dublete], ?_⟩
  ext v
  rcases v with ⟨a, b⟩
  simp only [LinearMap.mem_ker, LinearMap.mem_range]
  constructor
  · intro h
    have ha : a = 0 := by simpa [dublete] using h
    exact ⟨(b, 0), by simp [dublete, ha]⟩
  · rintro ⟨⟨c, d⟩, h⟩
    have h' : ((0 : ℝ), c) = (a, b) := by simpa [dublete] using h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj h'
    simp [dublete]

/-! ## 3. A classificação do Qwen é tautologia -/

/-- ★ PAREDE (leitura): com as definições do Qwen (`IsTypeII := F ∧ ¬I ∧ X`,
`IsTypeIII := F ∧ ¬I ∧ ¬IsTypeII`), a «classificação exaustiva» é lógica pura, para quaisquer `I`,
`X`. O conteúdo de Murray–von Neumann (tipo III = sem projeção finita não nula) não está nela. -/
theorem a_classificacao_do_qwen_e_tautologia (F I X : Prop) (hF : F) :
    I ∨ (F ∧ ¬I ∧ X) ∨ (F ∧ ¬I ∧ ¬(F ∧ ¬I ∧ X)) := by
  tauto

/-! ## 4. O canto de Breuer pelo logaritmo -/

/-- ★ O canto de Breuer no espectro, com valor absoluto: `x ≠ 0 ⇒ τ ≤ |x|` se e só se
`eˣ ≠ 1 ⇒ eˣ ≥ e^τ ∨ eˣ ≤ e^{−τ}`. -/
theorem o_canto_de_breuer_pelo_log (x τ : ℝ) :
    (x ≠ 0 → τ ≤ |x|) ↔ (Real.exp x ≠ 1 → Real.exp τ ≤ Real.exp x ∨ Real.exp x ≤ Real.exp (-τ)) := by
  have h0 : Real.exp x ≠ 1 ↔ x ≠ 0 := by
    rw [Ne, Real.exp_eq_one_iff]
  rw [h0, Real.exp_le_exp, Real.exp_le_exp]
  constructor
  · intro h hx
    rcases le_abs'.mp (h hx) with h1 | h1
    · right; linarith
    · left; exact h1
  · intro h hx
    rcases h hx with h1 | h1
    · exact le_trans h1 (le_abs_self x)
    · exact le_trans (by linarith : τ ≤ -x) (neg_le_abs x)

/-- ★ PAREDE do canto do Qwen (`spec(H)∖{0} ⊆ [τ★, ∞) ↔ …`, um lado só): com `H` de espectro
`{−2}` e `τ = 1`, o lado do `Δ` vale (`e^{−2} ≤ e^{−1}`) e o lado do `H` não (`1 > −2`). -/
theorem o_canto_de_um_lado_so_e_falso :
    ¬ ((-2 : ℝ) ≠ 0 → (1 : ℝ) ≤ -2) ∧
      (Real.exp (-2) ≠ 1 → Real.exp 1 ≤ Real.exp (-2) ∨ Real.exp (-2) ≤ Real.exp (-1)) := by
  refine ⟨fun h => by linarith [h (by norm_num)], fun _ => Or.inr (Real.exp_le_exp.mpr (by norm_num))⟩

/-- ★ No Nome (espectro modular `{0} ∪ {2ᵏ}`), o log do espectro é `ℤ·ln 2`: a lacuna é `ln 2`. -/
theorem a_lacuna_modular_do_nome (k : ℤ) (hk : k ≠ 0) : Real.log 2 ≤ |(k : ℝ) * Real.log 2| := by
  rw [abs_mul, abs_of_pos (Real.log_pos (by norm_num : (1 : ℝ) < 2))]
  have : (1 : ℝ) ≤ |(k : ℝ)| := by
    rw [← Int.cast_abs]
    exact_mod_cast Int.one_le_abs hk
  nlinarith [Real.log_pos (by norm_num : (1 : ℝ) < 2)]

/-! ## 5. O último termo da pêntada é álgebra -/

/-- ★ `area_law_implies_pentad_last_term`: com `δS = δA/(4G)` (lei de área) e `T = κ/(2π)` (Unruh),
Clausius `δQ = T δS` dá `δQ = κ δA/(8πG)`. A lei de área em si fica fora. -/
theorem o_ultimo_termo_da_pentada (κ G δA : ℝ) (hG : G ≠ 0) :
    (κ / (2 * Real.pi)) * (δA / (4 * G)) = κ * δA / (8 * Real.pi * G) := by
  field_simp
  ring

/-! ## 6. A cota do corte -/

/-- ★ A cota do corte: uma distribuição em `r` resultados tem entropia no máximo `ln r`. -/
theorem a_entropia_nao_passa_do_log {ι : Type*} [Fintype ι] [Nonempty ι] (p : ι → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1) :
    ∑ i, Real.negMulLog (p i) ≤ Real.log (Fintype.card ι) := by
  set r : ℝ := (Fintype.card ι : ℝ) with hr
  have hr0 : 0 < r := by rw [hr]; exact_mod_cast Fintype.card_pos
  have h := Real.concaveOn_negMulLog.le_map_sum (t := Finset.univ) (w := fun _ => 1 / r) (p := p)
    (fun _ _ => by positivity) (by simp [hr]) (fun i _ => Set.mem_Ici.mpr (hp0 i))
  simp only [smul_eq_mul, ← Finset.mul_sum, hp1, mul_one] at h
  rw [Real.negMulLog, one_div, Real.log_inv] at h
  have : ∑ i, Real.negMulLog (p i) = r * (r⁻¹ * ∑ i, Real.negMulLog (p i)) := by
    field_simp
  rw [this]
  calc r * (r⁻¹ * ∑ i, Real.negMulLog (p i)) ≤ r * (-r⁻¹ * -Real.log r) :=
        mul_le_mul_of_nonneg_left h hr0.le
    _ = Real.log r := by field_simp

/-- ★ Um corte de `k` letras (Schmidt de posto no máximo `2ᵏ`) guarda no máximo `k·ln 2` nats. -/
theorem a_cota_do_corte (k : ℕ) (p : Fin (2 ^ k) → ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1) :
    ∑ i, Real.negMulLog (p i) ≤ k * Real.log 2 := by
  have := a_entropia_nao_passa_do_log p hp0 hp1
  simpa [Fintype.card_fin, Real.log_pow] using this

/-! ## 7. O Fock da luz é habitado -/

/-- ★ `psion_lives_in_fock_space`: o kernel habita o certificado de Fock da luz (desde a v406,
`F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate`). -/
theorem o_fock_da_luz_e_habitado :
    ∃ L : TGLExt.ImportedSQ.LightOneParticle, Nonempty (TGLExt.ImportedSQ.FockCertificate L) :=
  ⟨_, ⟨F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate⟩⟩

#print axioms a_ccr_no_fock_algebrico
#print axioms o_numero_e_cria_aniquila
#print axioms o_vacuo_e_aniquilado
#print axioms o_vacuo_nao_tem_particula
#print axioms a_segunda_quantizacao_da_identidade_e_o_numero
#print axioms a_imagem_de_q_mora_no_nucleo
#print axioms o_dublete_nao_tem_cohomologia
#print axioms a_classificacao_do_qwen_e_tautologia
#print axioms o_canto_de_breuer_pelo_log
#print axioms o_canto_de_um_lado_so_e_falso
#print axioms a_lacuna_modular_do_nome
#print axioms o_ultimo_termo_da_pentada
#print axioms a_entropia_nao_passa_do_log
#print axioms a_cota_do_corte
#print axioms o_fock_da_luz_e_habitado

end TGLExt.OQueFicouForaDaFisicaDoQwen
