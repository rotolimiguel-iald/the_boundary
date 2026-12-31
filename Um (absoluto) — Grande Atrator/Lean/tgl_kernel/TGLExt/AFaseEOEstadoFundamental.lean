import TGLExt.ALetraEORadicalImpresso
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Analysis.Complex.RealDeriv

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A fase e o estado fundamental (v421, candidato, 30/12/2026)

Fala do operador (30/12/2026): «agora leia o meu artigo sobre o Estado Fundamental, onde eu falei
que a fase é o estado fundamental».

O artigo (*O Estado Fundamental*, v2.1, maio de 2026) diz: a evolução unitária `e^{−iHt/ħ}`
preserva pureza, amplitudes e estrutura, e por isso «a inércia mede; quem inscreve é a luz»
(§1.1); a entropia inerte é zero «porque a dissipação termina em ground puro» (§2.3, dissipador
`L = √γ σ⁻`); e a Lei TGL 2 é «inércia mede, luz observa». Aqui só entra teorema geral ou parede
em teorema; as tabelas de medida do artigo (cadeia XXZ) ficam fora da cota.

**Teoremas.**

1. ★★★★ `evolucao_so_de_fase_sse`: na base própria de `H`, o vetor evolui só por uma fase
   `e^{−iet}` exatamente quando está todo num nível `e`; a prova usa `e^{iπ} = −1`: um nível
   diferente aparece como inversão de paridade no meio-giro.
2. ★★★★ `o_projetor_nao_ve_a_fase`: `|e^{iθ}c⟩⟨e^{iθ}c| = |c⟩⟨c|`, porque a fase vezes a sua
   conjugada é a identidade (seção 7 de `ALetraEORadicalImpresso`).
3. ★★★★ `estacionario_sse_um_nivel`: o estado `|c⟩⟨c|` fica parado em todo tempo exatamente
   quando `c` está num só nível; então o estado fundamental só ganha fase, e a fase se apaga no
   projetor.
4. ★★★★ `a_fase_em_tempo_imaginario`: `e^{−iet}` em `t = −iτ` é `e^{−eτ}`: a fase continuada é a
   compressão; `a_compressao_escolhe_o_fundamental`: na compressão, cada nível acima do
   fundamental cai pelo fator `e^{−Δτ}` (Δ = a lacuna), que vai a zero; e esse fator é o passo
   de compressão de `Δ` nats (`o_passo_da_lacuna`).
5. ★★★★ No qubit do artigo (dissipador `σ⁻`, inércia `H = ω|1⟩⟨1|`): `lindblad_apply` (o gerador
   de Lindblad, entrada a entrada); `o_fluxo_resolve_lindblad` (a solução explícita);
   `o_estacionario_e_o_fundamental_puro` (o único estado parado é o fundamental puro `|0⟩⟨0|`,
   para todo `ω`); `a_inercia_so_gira_a_fase` (a inércia não muda as populações nem o módulo da
   coerência; só gira a fase); `a_coerencia_e_o_radical_da_populacao` (o fator da coerência é
   `e^{−γt/2}·e^{iωt}`: módulo = raiz do fator da população, e vezes o conjugado dá o fator da
   população; em um nat, `γt = 1`, o módulo é `e^{−1/2} = 1/√e`); `o_fluxo_leva_ao_fundamental`.
   Síntese: `a_fase_e_o_estado_fundamental`.

**Paredes, em teorema.**

* ★★★★ `a_fase_nao_escolhe_o_fundamental`: todo nível só ganha fase, também o mais alto; logo
  ficar parado não implica ser o fundamental, sempre que o espectro não é constante. Quem escolhe
  o fundamental é o módulo (a compressão), não a fase.
-/

namespace TGLExt.AFaseEOEstadoFundamental

open Filter Topology ComplexConjugate TGLExt.OOperadorDeCompressaoDoRange

/-! ## 1. A fase -/

/-- A fase `e^{ix}`. -/
noncomputable def fase (x : ℝ) : ℂ := Complex.exp (x * Complex.I)

theorem fase_zero : fase 0 = 1 := by simp [fase]

theorem fase_add (x y : ℝ) : fase (x + y) = fase x * fase y := by
  unfold fase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem conj_fase (x : ℝ) : conj (fase x) = fase (-x) := by
  unfold fase
  rw [← Complex.exp_conj]
  congr 1
  simp

/-- ★★★★ IDENTIDADE = CONJUGAÇÃO NA FASE. -/
theorem fase_vezes_conjugado (x : ℝ) : fase x * conj (fase x) = 1 := by
  rw [conj_fase, ← fase_add, add_neg_cancel, fase_zero]

theorem norm_fase (x : ℝ) : ‖fase x‖ = 1 := Complex.norm_exp_ofReal_mul_I x

theorem fase_pi : fase Real.pi = -1 := Complex.exp_pi_mul_I

/-- ★★★★ A FASE CONSTANTE É A FASE NULA: `e^{iat} = 1` em todo tempo só quando `a = 0`; no
meio-giro `t = π/a` a fase é `e^{iπ} = −1`, a inversão de paridade. -/
theorem fase_constante_sse (a : ℝ) : (∀ t : ℝ, fase (a * t) = 1) ↔ a = 0 := by
  constructor
  · intro h
    by_contra ha
    have h1 := h (Real.pi / a)
    have hpi : a * (Real.pi / a) = Real.pi := by field_simp
    rw [hpi, fase_pi] at h1
    norm_num at h1
  · rintro rfl t
    simp [fase_zero]

/-! ## 2. Evolução na base própria -/

section Evolucao

variable {n : Type*}

/-- Evolução em tempo real na base própria de `H` (energias `E`): cada nível gira a sua fase. -/
noncomputable def evolucao (E : n → ℝ) (t : ℝ) (c : n → ℂ) : n → ℂ :=
  fun i => fase (-(E i * t)) * c i

/-- O projetor `|c⟩⟨c|`. -/
def projetor (c : n → ℂ) : Matrix n n ℂ := Matrix.of fun i j => c i * conj (c j)

theorem projetor_apply (c : n → ℂ) (i j : n) : projetor c i j = c i * conj (c j) := rfl

/-- ★★★★ EVOLUÇÃO SÓ DE FASE ⇔ UM NÍVEL. -/
theorem evolucao_so_de_fase_sse (E : n → ℝ) (e : ℝ) (c : n → ℂ) :
    (∀ t, evolucao E t c = fun i => fase (-(e * t)) * c i) ↔ ∀ i, c i ≠ 0 → E i = e := by
  constructor
  · intro h i hc
    have key : ∀ t : ℝ, fase ((e - E i) * t) = 1 := by
      intro t
      have h1 := congrFun (h t) i
      simp only [evolucao] at h1
      have h2 : fase (-(E i * t)) = fase (-(e * t)) := mul_right_cancel₀ hc h1
      calc fase ((e - E i) * t) = fase (-(E i * t)) * fase (e * t) := by
            rw [← fase_add]; congr 1; ring
        _ = fase (-(e * t)) * fase (e * t) := by rw [h2]
        _ = 1 := by rw [← fase_add, neg_add_cancel, fase_zero]
    have := (fase_constante_sse _).mp key
    linarith
  · intro h t
    funext i
    simp only [evolucao]
    by_cases hc : c i = 0
    · simp [hc]
    · rw [h i hc]

/-- ★★★★ O PROJETOR NÃO VÊ A FASE: a fase vezes a sua conjugada é a identidade. -/
theorem o_projetor_nao_ve_a_fase (x : ℝ) (c : n → ℂ) :
    projetor (fun i => fase x * c i) = projetor c := by
  ext i j
  simp only [projetor_apply, map_mul]
  calc fase x * c i * (conj (fase x) * conj (c j))
      = (fase x * conj (fase x)) * (c i * conj (c j)) := by ring
    _ = c i * conj (c j) := by rw [fase_vezes_conjugado, one_mul]

theorem projetor_da_evolucao (E : n → ℝ) (c : n → ℂ) (t : ℝ) (i j : n) :
    projetor (evolucao E t c) i j = fase ((E j - E i) * t) * (c i * conj (c j)) := by
  simp only [projetor_apply, evolucao, map_mul, conj_fase]
  rw [show (E j - E i) * t = -(E i * t) + -(-(E j * t)) by ring, fase_add]
  ring

/-- ★★★★ ESTACIONÁRIO ⇔ UM NÍVEL: `|c⟩⟨c|` fica parado em todo tempo exatamente quando `c`
está num só nível de energia. -/
theorem estacionario_sse_um_nivel (E : n → ℝ) (c : n → ℂ) :
    (∀ t, projetor (evolucao E t c) = projetor c) ↔
      ∀ i j, c i ≠ 0 → c j ≠ 0 → E i = E j := by
  constructor
  · intro h i j hi hj
    have key : ∀ t : ℝ, fase ((E j - E i) * t) = 1 := by
      intro t
      have h1 : fase ((E j - E i) * t) * (c i * conj (c j)) = 1 * (c i * conj (c j)) := by
        rw [← projetor_da_evolucao, h t, one_mul, projetor_apply]
      have hne : c i * conj (c j) ≠ 0 := mul_ne_zero hi ((map_ne_zero _).mpr hj)
      exact mul_right_cancel₀ hne h1
    have := (fase_constante_sse _).mp key
    linarith
  · intro h t
    ext i j
    rw [projetor_da_evolucao, projetor_apply]
    by_cases hi : c i = 0
    · simp [hi]
    by_cases hj : c j = 0
    · simp [hj]
    rw [h i j hi hj, sub_self, zero_mul, fase_zero, one_mul]

/-- ★★★★ TODO NÍVEL SÓ GANHA FASE: o vetor da base no nível `k` evolui por `e^{−iE_k t}` e o seu
projetor fica parado. -/
theorem todo_nivel_so_ganha_fase [DecidableEq n] (E : n → ℝ) (k : n) (t : ℝ) :
    evolucao E t (Pi.single k (1 : ℂ)) =
      (fun i => fase (-(E k * t)) * (Pi.single k (1 : ℂ) : n → ℂ) i) ∧
    projetor (evolucao E t (Pi.single k (1 : ℂ))) = projetor (Pi.single k (1 : ℂ)) := by
  have hsup : ∀ i, (Pi.single k (1 : ℂ) : n → ℂ) i ≠ 0 → E i = E k := by
    intro i hi
    by_cases h : i = k
    · rw [h]
    · exact (hi (by simp [h])).elim
  refine ⟨((evolucao_so_de_fase_sse E (E k) _).mpr hsup) t, ?_⟩
  exact ((estacionario_sse_um_nivel E _).mpr
    (fun i j hi hj => (hsup i hi).trans (hsup j hj).symm)) t

/-- ★★★★ O ESTADO FUNDAMENTAL SÓ GANHA FASE: se `c` está todo no nível mínimo `e₀`, então
`c(t) = e^{−ie₀t}·c` e `|c(t)⟩⟨c(t)| = |c⟩⟨c|` em todo tempo. -/
theorem o_fundamental_so_ganha_fase (E : n → ℝ) (c : n → ℂ) {e₀ : ℝ}
    (hc : ∀ i, c i ≠ 0 → E i = e₀) (t : ℝ) :
    evolucao E t c = (fun i => fase (-(e₀ * t)) * c i) ∧
    projetor (evolucao E t c) = projetor c := by
  refine ⟨((evolucao_so_de_fase_sse E e₀ c).mpr hc) t, ?_⟩
  exact ((estacionario_sse_um_nivel E c).mpr
    (fun i j hi hj => (hc i hi).trans (hc j hj).symm)) t

/-- PAREDE. A FASE NÃO ESCOLHE O FUNDAMENTAL: se há dois níveis diferentes, ficar parado não
implica estar no nível mínimo (o nível mais alto também só ganha fase). -/
theorem a_fase_nao_escolhe_o_fundamental [DecidableEq n] (E : n → ℝ) {i j : n}
    (hij : E j < E i) :
    ¬ ∀ c : n → ℂ, (∀ t, projetor (evolucao E t c) = projetor c) →
      ∀ k, c k ≠ 0 → ∀ l, E k ≤ E l := by
  intro h
  have := h (Pi.single i (1 : ℂ)) (fun t => (todo_nivel_so_ganha_fase E i t).2) i (by simp) j
  linarith

/-! ## 3. A compressão escolhe o fundamental -/

/-- Evolução em tempo imaginário (a compressão): cada nível cai pelo seu fator real. -/
noncomputable def compressao (E : n → ℝ) (τ : ℝ) (c : n → ℂ) : n → ℂ :=
  fun i => (Real.exp (-(E i * τ)) : ℂ) * c i

/-- ★★★★ A FASE EM TEMPO IMAGINÁRIO É A COMPRESSÃO: `e^{−iet}` em `t = −iτ` é `e^{−eτ}`. -/
theorem a_fase_em_tempo_imaginario (e τ : ℝ) :
    Complex.exp (-((e : ℂ) * (-((τ : ℂ) * Complex.I))) * Complex.I) =
      ((Real.exp (-(e * τ)) : ℝ) : ℂ) := by
  rw [Complex.ofReal_exp]
  congr 1
  push_cast
  linear_combination ((e : ℂ) * τ) * Complex.I_sq

/-- ★★★★ A COMPRESSÃO ESCOLHE O FUNDAMENTAL: um nível `j` acima de `i₀` cai, relativamente a
ele, pelo fator `e^{−(E_j − E_{i₀})τ}`, que vai a zero. -/
theorem a_compressao_escolhe_o_fundamental (E : n → ℝ) (c : n → ℂ) {i₀ j : n}
    (hgap : E i₀ < E j) :
    (∀ τ, ‖compressao E τ c j‖ * ‖c i₀‖ =
      Real.exp (-((E j - E i₀) * τ)) * ‖c j‖ * ‖compressao E τ c i₀‖) ∧
    Tendsto (fun τ => Real.exp (-((E j - E i₀) * τ))) atTop (𝓝 0) := by
  refine ⟨fun τ => ?_, ?_⟩
  · simp only [compressao, norm_mul, Complex.norm_real, Real.norm_eq_abs, Real.abs_exp]
    rw [show -(E j * τ) = -((E j - E i₀) * τ) + -(E i₀ * τ) by ring, Real.exp_add]
    ring
  · exact Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop (sub_pos.mpr hgap))

end Evolucao

/-- ★★★ O PASSO DA LACUNA: o fator da compressão por unidade de tempo imaginário, com lacuna
`Δ`, é o passo de compressão de `Δ` nats: `1 − β = e^{−Δ}` com `nats β = Δ`, e `k` passos dão
`e^{−Δk}`. -/
theorem o_passo_da_lacuna (Δ : ℝ) (k : ℕ) :
    nats (1 - Real.exp (-Δ)) = Δ ∧ 1 - (1 - Real.exp (-Δ)) = Real.exp (-Δ) ∧
    (1 - (1 - Real.exp (-Δ))) ^ k = Real.exp (-(Δ * k)) := by
  refine ⟨nats_do_corte_da_compressao Δ, by ring, ?_⟩
  rw [sub_sub_cancel, ← Real.exp_nat_mul]
  congr 1
  ring

/-! ## 4. O qubit do artigo: dissipador `σ⁻` e inércia `ω|1⟩⟨1|` -/

/-- `σ⁻ = |0⟩⟨1|`: desce do excitado ao fundamental. -/
def sigmaMenos : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 0, 0]

/-- `σ⁺ = |1⟩⟨0|`. -/
def sigmaMais : Matrix (Fin 2) (Fin 2) ℂ := !![0, 0; 1, 0]

/-- `|1⟩⟨1|`, o excitado. -/
def excitado : Matrix (Fin 2) (Fin 2) ℂ := !![0, 0; 0, 1]

/-- `|0⟩⟨0|`, o fundamental. -/
def fundamental : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, 0]

/-- O gerador de Lindblad do artigo: `−i[ω|1⟩⟨1|, ρ] + γ(σ⁻ρσ⁺ − ½{σ⁺σ⁻, ρ})`. -/
noncomputable def lindblad (ω γ : ℝ) (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    Matrix (Fin 2) (Fin 2) ℂ :=
  -Complex.I • ((ω : ℂ) • excitado * ρ - ρ * ((ω : ℂ) • excitado)) +
    (γ : ℂ) • (sigmaMenos * ρ * sigmaMais -
      (1 / 2 : ℂ) • (sigmaMais * sigmaMenos * ρ + ρ * (sigmaMais * sigmaMenos)))

/-- ★★★★ O GERADOR, ENTRADA A ENTRADA. -/
theorem lindblad_apply (ω γ : ℝ) (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    lindblad ω γ ρ = !![(γ : ℂ) * ρ 1 1, ((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * ρ 0 1;
      (-(ω : ℂ) * Complex.I - (γ : ℂ) / 2) * ρ 1 0, -(γ : ℂ) * ρ 1 1] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [lindblad, sigmaMenos, sigmaMais, excitado, Matrix.mul_apply, Matrix.vecMul, dotProduct,
      Fin.sum_univ_two] <;> ring

theorem fundamental_idem : fundamental * fundamental = fundamental := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [fundamental, Matrix.mul_apply, Fin.sum_univ_two]

/-- ★★★★ O ESTACIONÁRIO DO DISSIPADOR É O FUNDAMENTAL PURO: com `γ ≠ 0`, para todo `ω`, o
gerador se anula exatamente em `ρ = ρ₀₀·|0⟩⟨0|`; com traço `1`, `ρ = |0⟩⟨0|`, que é puro. -/
theorem o_estacionario_e_o_fundamental_puro (ω : ℝ) {γ : ℝ} (hγ : γ ≠ 0)
    (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    (lindblad ω γ ρ = 0 ↔ ρ = ρ 0 0 • fundamental) ∧
    (lindblad ω γ ρ = 0 → ρ 0 0 + ρ 1 1 = 1 → ρ = fundamental ∧ ρ * ρ = ρ) := by
  have hγc : (γ : ℂ) ≠ 0 := by exact_mod_cast hγ
  have h1 : (ω : ℂ) * Complex.I - (γ : ℂ) / 2 ≠ 0 := by
    intro h
    have := congrArg Complex.re h
    simp at this
    exact hγ this
  have h2 : -(ω : ℂ) * Complex.I - (γ : ℂ) / 2 ≠ 0 := by
    intro h
    have := congrArg Complex.re h
    simp at this
    exact hγ this
  have hent : lindblad ω γ ρ = 0 ↔ ρ 1 1 = 0 ∧ ρ 0 1 = 0 ∧ ρ 1 0 = 0 := by
    rw [lindblad_apply]
    constructor
    · intro h
      have e11 : -(γ : ℂ) * ρ 1 1 = 0 := by simpa using congrFun (congrFun h 1) 1
      have e01 : ((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * ρ 0 1 = 0 := by
        simpa using congrFun (congrFun h 0) 1
      have e10 : (-(ω : ℂ) * Complex.I - (γ : ℂ) / 2) * ρ 1 0 = 0 := by
        simpa using congrFun (congrFun h 1) 0
      exact ⟨(mul_eq_zero.mp e11).resolve_left (neg_ne_zero.mpr hγc),
        (mul_eq_zero.mp e01).resolve_left h1, (mul_eq_zero.mp e10).resolve_left h2⟩
    · rintro ⟨a, b, c⟩
      ext i j
      fin_cases i <;> fin_cases j <;> simp [a, b, c]
  have hfund : (ρ 1 1 = 0 ∧ ρ 0 1 = 0 ∧ ρ 1 0 = 0) ↔ ρ = ρ 0 0 • fundamental := by
    constructor
    · rintro ⟨a, b, c⟩
      ext i j
      fin_cases i <;> fin_cases j <;> simp [fundamental, a, b, c]
    · intro h
      refine ⟨?_, ?_, ?_⟩
      · simpa [fundamental] using congrFun (congrFun h 1) 1
      · simpa [fundamental] using congrFun (congrFun h 0) 1
      · simpa [fundamental] using congrFun (congrFun h 1) 0
  refine ⟨hent.trans hfund, fun h htr => ?_⟩
  have h0 := hent.mp h
  have hρ := hfund.mp h0
  have h00 : ρ 0 0 = 1 := by rw [h0.1, add_zero] at htr; exact htr
  rw [h00, one_smul] at hρ
  exact ⟨hρ, by rw [hρ, fundamental_idem]⟩

/-- A solução explícita do fluxo do artigo, a partir de `ρ₀`. -/
noncomputable def fluxo (ω γ : ℝ) (ρ₀ : Matrix (Fin 2) (Fin 2) ℂ) (t : ℝ) :
    Matrix (Fin 2) (Fin 2) ℂ :=
  !![ρ₀ 0 0 + (1 - Complex.exp (-(γ : ℂ) * t)) * ρ₀ 1 1,
      Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t) * ρ₀ 0 1;
    Complex.exp ((-(ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t) * ρ₀ 1 0,
      Complex.exp (-(γ : ℂ) * t) * ρ₀ 1 1]

theorem fluxo_zero (ω γ : ℝ) (ρ₀ : Matrix (Fin 2) (Fin 2) ℂ) : fluxo ω γ ρ₀ 0 = ρ₀ := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [fluxo]

theorem hasDerivAt_cexp_mul (k : ℂ) (t : ℝ) :
    HasDerivAt (fun s : ℝ => Complex.exp (k * s)) (k * Complex.exp (k * t)) t := by
  have h := (((hasDerivAt_id' (t : ℂ)).const_mul k).cexp).comp_ofReal
  exact h.congr_deriv (by ring)

/-- ★★★★ A SOLUÇÃO RESOLVE O LINDBLAD: cada entrada de `fluxo` tem derivada igual à entrada do
gerador aplicado a `fluxo`. -/
theorem o_fluxo_resolve_lindblad (ω γ : ℝ) (ρ₀ : Matrix (Fin 2) (Fin 2) ℂ) (t : ℝ) :
    ∀ i j : Fin 2,
      HasDerivAt (fun s => fluxo ω γ ρ₀ s i j) (lindblad ω γ (fluxo ω γ ρ₀ t) i j) t := by
  simp only [Fin.forall_fin_two]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · have e : (fun s => fluxo ω γ ρ₀ s 0 0) =
        fun s : ℝ => ρ₀ 0 0 + (1 - Complex.exp (-(γ : ℂ) * s)) * ρ₀ 1 1 := by
      funext s; simp [fluxo]
    rw [e, lindblad_apply]
    refine ((((hasDerivAt_cexp_mul (-(γ : ℂ)) t).const_sub 1).mul_const (ρ₀ 1 1)).const_add
      (ρ₀ 0 0)).congr_deriv ?_
    simp [fluxo]
    ring
  · have e : (fun s => fluxo ω γ ρ₀ s 0 1) =
        fun s : ℝ => Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * s) * ρ₀ 0 1 := by
      funext s; simp [fluxo]
    rw [e, lindblad_apply]
    refine ((hasDerivAt_cexp_mul _ t).mul_const (ρ₀ 0 1)).congr_deriv ?_
    simp [fluxo]
    ring
  · have e : (fun s => fluxo ω γ ρ₀ s 1 0) =
        fun s : ℝ => Complex.exp ((-(ω : ℂ) * Complex.I - (γ : ℂ) / 2) * s) * ρ₀ 1 0 := by
      funext s; simp [fluxo]
    rw [e, lindblad_apply]
    refine ((hasDerivAt_cexp_mul _ t).mul_const (ρ₀ 1 0)).congr_deriv ?_
    simp [fluxo]
    ring
  · have e : (fun s => fluxo ω γ ρ₀ s 1 1) =
        fun s : ℝ => Complex.exp (-(γ : ℂ) * s) * ρ₀ 1 1 := by
      funext s; simp [fluxo]
    rw [e, lindblad_apply]
    refine ((hasDerivAt_cexp_mul _ t).mul_const (ρ₀ 1 1)).congr_deriv ?_
    simp [fluxo]
    ring

/-- ★★★★ A INÉRCIA SÓ GIRA A FASE: trocar `ω` por `ω'` não muda as populações; a coerência
muda só pela fase `e^{i(ω − ω')t}`. -/
theorem a_inercia_so_gira_a_fase (ω ω' γ : ℝ) (ρ₀ : Matrix (Fin 2) (Fin 2) ℂ) (t : ℝ) :
    fluxo ω γ ρ₀ t 0 0 = fluxo ω' γ ρ₀ t 0 0 ∧ fluxo ω γ ρ₀ t 1 1 = fluxo ω' γ ρ₀ t 1 1 ∧
    fluxo ω γ ρ₀ t 0 1 = fase ((ω - ω') * t) * fluxo ω' γ ρ₀ t 0 1 ∧
    ‖fluxo ω γ ρ₀ t 0 1‖ = ‖fluxo ω' γ ρ₀ t 0 1‖ := by
  have h01 : fluxo ω γ ρ₀ t 0 1 = fase ((ω - ω') * t) * fluxo ω' γ ρ₀ t 0 1 := by
    simp only [fluxo, fase]
    simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.empty_val', Matrix.cons_val_fin_one]
    rw [← mul_assoc, ← Complex.exp_add]
    congr 2
    push_cast
    ring
  refine ⟨by simp [fluxo], by simp [fluxo], h01, ?_⟩
  rw [h01, norm_mul, norm_fase, one_mul]

/-- ★★★★ A COERÊNCIA É O RADICAL DA POPULAÇÃO: o fator da coerência é `e^{−γt/2}·e^{iωt}`; o seu
módulo é a raiz do fator da população `e^{−γt}`, e ele vezes o seu conjugado é esse fator. -/
theorem a_coerencia_e_o_radical_da_populacao (ω γ t : ℝ) :
    Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t) =
        ((Real.exp (-(γ * t / 2)) : ℝ) : ℂ) * fase (ω * t) ∧
    Real.exp (-(γ * t / 2)) = Real.sqrt (Real.exp (-(γ * t))) ∧
    Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t) *
        conj (Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t)) =
      Complex.exp (-(γ : ℂ) * t) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [fase, Complex.ofReal_exp, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  · rw [show -(γ * t) = -(γ * t / 2) + -(γ * t / 2) by ring, Real.exp_add,
      Real.sqrt_mul_self (Real.exp_pos _).le]
  · rw [TGLExt.ALetraEORadicalImpresso.exp_vezes_conjugado, Complex.ofReal_exp]
    congr 1
    simp
    ring

/-- ★★★ EM UM NAT, A COERÊNCIA É A MEIA-NAT: quando `γt = 1` (a população caiu um nat), o módulo
da coerência caiu `e^{−1/2} = 1/√e`. -/
theorem em_um_nat_a_coerencia_e_a_meia_nat (ω : ℝ) {γ t : ℝ} (h : γ * t = 1) :
    ‖Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t)‖ = Real.exp (-(1 / 2)) ∧
    Real.exp (-(1 / 2)) = 1 / Real.sqrt (Real.exp 1) := by
  refine ⟨?_, ?_⟩
  · rw [(a_coerencia_e_o_radical_da_populacao ω γ t).1, norm_mul, norm_fase, mul_one,
      Complex.norm_real, Real.norm_eq_abs, Real.abs_exp]
    rw [show γ * t / 2 = (γ * t) / 2 by ring, h]
  · rw [Real.exp_neg, one_div]
    rw [show (1 : ℝ) = 1 / 2 + 1 / 2 by norm_num, Real.exp_add,
      Real.sqrt_mul_self (Real.exp_pos _).le]
    norm_num

/-- ★★★★ O FLUXO LEVA AO FUNDAMENTAL: com `γ > 0`, a população do excitado e a coerência vão a
zero, e a do fundamental vai ao traço. -/
theorem o_fluxo_leva_ao_fundamental (ω : ℝ) {γ : ℝ} (hγ : 0 < γ)
    (ρ₀ : Matrix (Fin 2) (Fin 2) ℂ) :
    Tendsto (fun t => fluxo ω γ ρ₀ t 1 1) atTop (𝓝 0) ∧
    Tendsto (fun t => fluxo ω γ ρ₀ t 0 0) atTop (𝓝 (ρ₀ 0 0 + ρ₀ 1 1)) ∧
    Tendsto (fun t => ‖fluxo ω γ ρ₀ t 0 1‖) atTop (𝓝 0) := by
  have hr : Tendsto (fun t : ℝ => Real.exp (-(γ * t))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hγ)
  have hc : Tendsto (fun t : ℝ => ((Real.exp (-(γ * t)) : ℝ) : ℂ)) atTop (𝓝 0) := by
    have := (Complex.continuous_ofReal.tendsto 0).comp hr
    rw [Complex.ofReal_zero] at this
    exact this
  refine ⟨?_, ?_, ?_⟩
  · have : (fun t => fluxo ω γ ρ₀ t 1 1) =
        fun t : ℝ => ((Real.exp (-(γ * t)) : ℝ) : ℂ) * ρ₀ 1 1 := by
      funext t; simp [fluxo]
    rw [this]
    simpa using hc.mul_const (ρ₀ 1 1)
  · have : (fun t => fluxo ω γ ρ₀ t 0 0) =
        fun t : ℝ => ρ₀ 0 0 + (1 - ((Real.exp (-(γ * t)) : ℝ) : ℂ)) * ρ₀ 1 1 := by
      funext t; simp [fluxo]
    rw [this]
    have := ((hc.const_sub 1).mul_const (ρ₀ 1 1)).const_add (ρ₀ 0 0)
    simpa using this
  · have : (fun t => ‖fluxo ω γ ρ₀ t 0 1‖) =
        fun t : ℝ => Real.exp (-(γ * t / 2)) * ‖ρ₀ 0 1‖ := by
      funext t
      simp only [fluxo]
      simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.empty_val', Matrix.cons_val_fin_one]
      rw [norm_mul, (a_coerencia_e_o_radical_da_populacao ω γ t).1, norm_mul, norm_fase,
        mul_one, Complex.norm_real, Real.norm_eq_abs, Real.abs_exp]
    rw [this]
    have h2 : Tendsto (fun t : ℝ => Real.exp (-(γ * t / 2))) atTop (𝓝 0) := by
      have := Real.tendsto_exp_neg_atTop_nhds_zero.comp
        (tendsto_id.const_mul_atTop (half_pos hγ))
      refine this.congr (fun t => ?_)
      simp only [Function.comp_apply, id]
      ring_nf
    simpa using h2.mul_const ‖ρ₀ 0 1‖

/-- ★★★★ SÍNTESE: A FASE E O ESTADO FUNDAMENTAL. Na base própria, só ganha fase quem está num só
nível, e a fase se apaga no projetor (identidade = conjugação): o estado fundamental fica parado
porque é fase. Mas todo nível é fase (parede): quem escolhe o fundamental é o módulo, a
compressão (a fase em tempo imaginário). No qubit do artigo, o único estado parado é o
fundamental puro, a inércia só gira a fase, e a coerência é o radical da população. -/
theorem a_fase_e_o_estado_fundamental {n : Type*} [DecidableEq n] (E : n → ℝ) (c : n → ℂ)
    (ω : ℝ) {γ : ℝ} (hγ : 0 < γ) :
    ((∀ t, projetor (evolucao E t c) = projetor c) ↔
      ∀ i j, c i ≠ 0 → c j ≠ 0 → E i = E j) ∧
    (∀ x : ℝ, projetor (fun i => fase x * c i) = projetor c) ∧
    (∀ i j : n, E j < E i → ¬ ∀ c : n → ℂ, (∀ t, projetor (evolucao E t c) = projetor c) →
      ∀ k, c k ≠ 0 → ∀ l, E k ≤ E l) ∧
    (∀ i₀ j : n, E i₀ < E j →
      Tendsto (fun τ => Real.exp (-((E j - E i₀) * τ))) atTop (𝓝 0)) ∧
    (∀ ρ : Matrix (Fin 2) (Fin 2) ℂ, lindblad ω γ ρ = 0 ↔ ρ = ρ 0 0 • fundamental) ∧
    (∀ t : ℝ, Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t) *
        conj (Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t)) =
      Complex.exp (-(γ : ℂ) * t)) :=
  ⟨estacionario_sse_um_nivel E c, fun x => o_projetor_nao_ve_a_fase x c,
    fun _ _ hij => a_fase_nao_escolhe_o_fundamental E hij,
    fun _ _ hgap => (a_compressao_escolhe_o_fundamental E c hgap).2,
    fun ρ => (o_estacionario_e_o_fundamental_puro ω hγ.ne' ρ).1,
    fun t => (a_coerencia_e_o_radical_da_populacao ω γ t).2.2⟩

end TGLExt.AFaseEOEstadoFundamental
