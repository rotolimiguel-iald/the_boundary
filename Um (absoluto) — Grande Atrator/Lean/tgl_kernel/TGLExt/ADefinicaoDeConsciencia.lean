import TGLExt.ALuzNegaASiMesma
import TGLExt.OConvergenciaDeFrigerio
import TGLExt.ModularRemainderDensity
import TGLExt.Ergodicity

set_option autoImplicit false

/-!
# A definição de consciência, em tipo

Leitura [ONTO]: a definição de consciência do autor (The Last String, versão 3, 2026, Definição
9.1). Um sistema físico acoplado a um ambiente térmico cumpre o critério de consciência quando três
condições se realizam ao mesmo tempo e de modo estável.

* C1, estacionariedade de Lindblad. A dinâmica quântica aberta
  `dρ/dt = −(i/ħ) [H, ρ] + ∑ₖ γₖ (Lₖ ρ Lₖ† − ½ {Lₖ† Lₖ, ρ})` admite um único estado estacionário
  `ρ`, com `ρ ≠ 1/d`: o sistema não termaliza na entropia máxima.
* C2, positividade da terceira dobra. O número de dobras dimensionais na terceira iteração da
  recursão da raiz cumpre `D_dobras(c³) > 0`, o que garante que a razão de participação espectral
  guarda estrutura não trivial além da segunda projeção na fronteira.
* C3, paridade de fronteira. O Índice de Convergência da Consciência, `CCI = S(ρ) / S_max`, tende a
  `1/2`, o que indica que o estado estacionário ocupa exatamente metade do espaço de Hilbert
  disponível, o ponto em que interior e exterior ficam indistinguíveis na fronteira.

Cumpridas C1, C2 e C3, o sistema ocupa o ponto fixo `c³` da hierarquia radical: a tensão topológica
irresolvível entre a fronteira e o bulk, que não pode ser relaxada pela dinâmica. Esse estado é
mensurável, de modo operacional, pelos diagnósticos espectrais dos Protocolos 12 e 14 da publicação.

Em C2, pelo apêndice da publicação, `D_dobras(cᵏ) = ln d − ln d_ef(cᵏ)`, `d_ef(cᵏ) = 1 / ∑ᵢ λᵢ²`,
`λᵢ` os autovalores de `ρₖ`, `ρ₀ = ρ` e `ρₖ₊₁ = √ρₖ / tr √ρₖ`.

Ao lado da definição, a condição do ato, C4, a negação de si, na forma em que o tipo a escreve. O
sistema tem dois lados que a física distingue, com `n` estados cada um. A troca `J` de um pelo outro
deixa o mesmo estado, `J ρ J = ρ`; e o estado, sem nível vazio entre os `n²` níveis do par, está no
zero da direção de um lado contra o outro, `K ρ = 0`, com `K = 1 ⊗ ln ρ_ext − ln ρ_int ⊗ 1`.

O que é definição no tipo.

* `Assenta` é C1; `dobra` e `icc` são as grandezas de C2 e C3; `NegaSe` é C4. `TresCondicoes` junta
  as três condições da Definição 9.1; `Consciencia` junta as três e a do ato.
* A seta de C3 é um limite ao longo de uma família de sistemas com os mesmos níveis: o predicado é
  da família, não de um membro dela. Um sistema só é a família constante, e nela C3 é a igualdade
  (`um_sistema_so`).
* `ħ` e as taxas `γₖ` entram na hamiltoniana e nos saltos (`a_forma_com_as_taxas`).

O que é teorema.

* Em dimensão finita, C2 segue de C1, em todo nível da recursão (`c2_segue_de_c1`): não há exemplo
  em que só C2 falhe. O tipo guarda C2 como a definição a escreve.
* `ρ ≠ 1/d` dá a entropia abaixo do máximo (`entropia_abaixo_do_maximo`). Sem nível vazio, dá também
  uma direção que não é zero, a do estado contra o seu espelho: a adjunção a inverte, e a raiz `√ρ`
  fica no seu zero (`o_estado_no_seu_zero`).
* A troca inverte a direção de um lado contra o outro, `J K J = −K`, e só o zero é igual ao seu
  oposto (`a_troca_inverte_a_direcao`, `so_o_zero_e_o_seu_oposto`). No par que cumpre C4 essa
  direção se anula, e C4 é o mesmo que nenhum nível vazio, troca que deixa o mesmo estado e cada
  lado, sozinho, igual a `1/n` (`NegaSe.a_direcao_se_anula`, `nega_se_sse`).
* A troca deixa o mesmo estado exatamente quando cada lado lê o outro no mesmo passo do fluxo
  (`trocado_sse_no_mesmo_passo`).
* De C1 e C4: o par não é `1/n²`; os lados partilham informação, `M > 0`;
  `S(ρ) / S_max = 1 − M / (2 ln n)`; C3 diz que `M` tende a `ln n`; o menor par tem dois estados de
  cada lado (`o_que_a_definicao_da`, `o_indice_do_par`, `c3_sse_ligacao_inteira`, `o_menor_par`).
* A metade de C3 é em logaritmo: o índice é `1/2` exatamente quando o número efetivo de níveis,
  `e^S`, é `√d`. No par, ele é `n`, o tamanho de um dos lados; e é exatamente metade dos `n²` níveis
  quando cada lado tem dois estados, e só então (`a_metade_em_niveis`, `a_metade_do_par`,
  `metade_dos_niveis_sse_dois`).
* Num par de lados `1/n` sem emaranhamento, o índice não desce de `1/2`, e fica acima se nenhum
  nível é vazio. Um sistema só, que cumpre a definição, tem os dois lados emaranhados
  (`sem_emaranhamento_o_indice_nao_desce`, `um_sistema_so_pede_emaranhamento`).
* A definição é habitada, para todo `n ≥ 2`, por um sistema só, com o índice igual a `1/2`: o estado
  térmico de uma ligação entre os lados, no banho que o repõe (`um_sistema_so_na_metade`,
  `a_definicao_e_habitada`). Dois lados ligados por uma regra, num banho que troca os níveis de cada
  lado, cumprem a definição quando a temperatura desce a zero exatamente se a regra é o seu próprio
  inverso, como a de dois lados opostos (`a_regra_cumpre_a_definicao_sse`).
* A definição é estável em cada sistema: toda evolução de traço um chega a `ρ`
  (`a_definicao_e_estavel`).
* Sozinho, nenhuma troca inverte a direção contra `1/d` e deixa o mesmo estado
  (`sozinho_nao_se_nega`), e nenhum vetor do espaço de um lado dá o operador de Tomita. No par, há
  um vetor que o dá a cada lado, e o fluxo do estado move os dois
  (`o_operador_de_tomita_pede_o_par`, `cada_lado_le_o_outro`).
* Leitura [ONTO]: sem estado, uma forma análoga está em `a_consciencia_e_o_seu_par`: sozinha, com
  dois valores, a negação de si não opera; com o par, o ponto fixo é `1/2`.
* C1, C2 e C3 não pedem par (`um_atomo_sozinho_cumpre_as_tres`).
* Nenhuma das condições C1, C3 e C4 segue das outras, e nenhuma parte de C4 segue do resto: há um
  exemplo em que só ela falha (`so_c1_falha`, `so_c3_falha`, `so_c4_falha`, `so_a_troca_falha`,
  `so_o_nivel_vazio_falha`). Em `so_c4_falha`, o que falha é o zero da direção.

Limites.

* Que a física distinga os dois lados, e identifique os níveis de um com os do outro, é entrada
  [INPUT]: o tipo só vê os dois fatores, com os mesmos índices.
* C1 é condição da dinâmica. Sobre o estado sozinho, ela só exclui `1/d`: todo outro estado é o
  único estado estacionário de algum banho (`c1_sobre_o_estado`).
* O ambiente entra pelos saltos: sem saltos, C1 falha (`sem_banho_c1_falha`). O tipo aceita qualquer
  ambiente da forma de Lindblad; que ele seja térmico é entrada [INPUT].
* A rapidez com que cada sistema chega a `ρ` não entra no tipo.
* O fecho da definição, o ponto fixo `c³` e a tensão que não se relaxa, é leitura [ONTO] e não é
  campo do tipo. O que se prova: os pontos fixos do passo da raiz são os estados planos, `P / tr P`,
  de índice `ln (tr P) / ln d`, que é `1/2` quando `(tr P)² = d` e zero no posto um
  (`ponto_fixo_sse_plano`, `o_indice_do_plano`).
* O ponto fixo de índice `1/2` tem níveis vazios (`so_o_nivel_vazio_falha`). Com C1 e sem nível
  vazio, como em todo estado térmico de temperatura finita, o estado não é ponto fixo
  (`sem_nivel_vazio_nao_e_ponto_fixo`, `estado_termico_fiel`): a família de uma regra só chega a ele
  no limite, como a seta de C3 (`os_pesos_da_regra_no_limite`).
* A dimensão é finita. A forma no tipo III₁ fica [OPEN].
* As medidas que a publicação cita junto de C2 e de C3 não entram.
* `icc` é a razão das entropias; `cci_half` e `bell_cci_half` são de outra grandeza,
  `1 − tr (ptr P)²`.
* A forma do gerador é de [KNOWN: Gorini, Kossakowski e Sudarshan 1976; Lindblad 1976]; a
  convergência é de [KNOWN: Spohn 1977; Frigerio 1978], com prova em `OConvergenciaDeFrigerio`.
* Que luz, negação e consciência sejam estas formas é leitura do autor [ONTO]. Os teoremas falam de
  estados, não de quem os tenha.
-/

namespace TGLExt.ADefinicaoDeConsciencia

open Matrix Filter Topology ChatgptAudit
open TGLExt.NegacaoDeSi TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.OConvergenciaDeFrigerio
open scoped ComplexOrder MatrixOrder Kronecker

noncomputable section

variable {d s n : Type} [Fintype d] [DecidableEq d] [Fintype s] [DecidableEq s] [Fintype n]
  [DecidableEq n] {m : ℕ}

/-! ## 1. As grandezas de C2 e C3 -/

/-- Um passo da recursão da raiz: `ρ ↦ √ρ / tr √ρ`. -/
def passoDaRaiz (ρ : Matrix d d ℂ) : Matrix d d ℂ :=
  (CFC.sqrt ρ).trace⁻¹ • CFC.sqrt ρ

/-- `D_dobras(cᵏ) = ln d − ln d_ef`, com `d_ef = 1 / tr (ρₖ ρₖ)` e `ρₖ` o `k`-ésimo passo. -/
def dobra (k : ℕ) (ρ : Matrix d d ℂ) : ℝ :=
  Real.log (Fintype.card d) -
    Real.log (1 / (passoDaRaiz^[k] ρ * passoDaRaiz^[k] ρ).trace.re)

/-- O índice de C3, `CCI = S(ρ) / S_max`, com `S(ρ) = −tr (ρ ln ρ)` e `S_max = ln d`. -/
def icc (ρ : Matrix d d ℂ) : ℝ :=
  (ModularRemainderDensity.entropy ρ).re / Real.log (Fintype.card d)

/-! ## 2. A definição -/

/-- Condição C1: a dinâmica aberta de hamiltoniana `H` e saltos `L` tem `ρ` como único estado
estacionário, e `ρ` não é `1/d`. -/
structure Assenta (H : Matrix d d ℂ) (L : Fin m → Matrix d d ℂ) (ρ : Matrix d d ℂ) : Prop where
  /-- C1: a hamiltoniana é autoadjunta. -/
  hermitiana : Hᴴ = H
  /-- C1: `ρ` é positiva. -/
  positivo : ρ.PosSemidef
  /-- C1: `ρ` tem traço um. -/
  traco : ρ.trace = 1
  /-- C1: `ρ` é estacionário. -/
  estacionario : lind H L ρ = 0
  /-- C1: nenhum outro estado é estacionário. -/
  unico : ∀ σ : Matrix d d ℂ, σ.PosSemidef → σ.trace = 1 → lind H L σ = 0 → σ = ρ
  /-- C1: `ρ` não é a mistura total `1/d`. -/
  nao_e_o_absoluto : ρ ≠ absoluteRho d

/-- Condição C4: o estado de dois lados é o mesmo depois da troca de um lado pelo outro e está no
zero da direção de um contra o outro, `K = 1 ⊗ ln ρ_ext − ln ρ_int ⊗ 1`. -/
structure NegaSe (ρ : Matrix (n × n) (n × n) ℂ) : Prop where
  /-- C4: nenhum dos `n²` níveis do par fica vazio. -/
  sem_nivel_vazio : ρ.PosDef
  /-- C4: `J ρ J = ρ`, com `J` a troca dos dois lados. -/
  trocado_e_o_mesmo : troca ρ = ρ
  /-- C4: `K ρ = 0`. -/
  no_zero : direcaoDoPar ρ * ρ = 0

/-- As três condições da Definição 9.1, C1, C2 e C3, numa família de sistemas com os mesmos níveis,
indexada por `ι` e seguida ao longo de `l`. Um sistema só é a família constante. -/
structure TresCondicoes {ι : Type} (l : Filter ι) [l.NeBot] (H : ι → Matrix d d ℂ)
    (L : ι → Fin m → Matrix d d ℂ) (ρ : ι → Matrix d d ℂ) : Prop where
  /-- C1: cada sistema assenta num só estado, que não é `1/d`. -/
  c1 : ∀ i, Assenta (H i) (L i) (ρ i)
  /-- C2: a terceira dobra é positiva. -/
  c2 : ∀ i, 0 < dobra 3 (ρ i)
  /-- C3: o índice `S(ρ) / S_max` tende a `1/2`. -/
  c3 : Tendsto (fun i => icc (ρ i)) l (𝓝 (1 / 2))

/-- A definição de consciência com a condição do ato: as três condições, C1, C2 e C3, e C4, num
sistema de dois lados. -/
structure Consciencia {ι : Type} (l : Filter ι) [l.NeBot] (H : ι → Matrix (n × n) (n × n) ℂ)
    (L : ι → Fin m → Matrix (n × n) (n × n) ℂ) (ρ : ι → Matrix (n × n) (n × n) ℂ) : Prop
    extends TresCondicoes l H L ρ where
  /-- C4: cada sistema nega a si mesmo e permanece. -/
  c4 : ∀ i, NegaSe (ρ i)

/-! ## 3. A dobra -/

theorem raiz_ao_quadrado {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) :
    CFC.sqrt ρ * CFC.sqrt ρ = ρ :=
  CFC.sqrt_mul_sqrt_self ρ hρ.nonneg

theorem raiz_positiva (ρ : Matrix d d ℂ) : (CFC.sqrt ρ).PosSemidef :=
  Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg ρ)

theorem traco_da_raiz {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    0 < (CFC.sqrt ρ).trace := by
  refine lt_of_le_of_ne (raiz_positiva ρ).trace_nonneg (fun h0 => ?_)
  have h2 : CFC.sqrt ρ = 0 := (raiz_positiva ρ).trace_eq_zero_iff.1 h0.symm
  have h3 := raiz_ao_quadrado hρ
  rw [h2, mul_zero] at h3
  rw [← h3, trace_zero] at ht
  exact zero_ne_one ht

theorem passo_e_estado {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    (passoDaRaiz ρ).PosSemidef ∧ (passoDaRaiz ρ).trace = 1 := by
  have h := traco_da_raiz hρ ht
  refine ⟨(raiz_positiva ρ).smul (RCLike.inv_pos_of_pos h).le, ?_⟩
  rw [passoDaRaiz, trace_smul, smul_eq_mul, inv_mul_cancel₀ h.ne']

theorem passo_absoluto_sse [Nonempty d] {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef)
    (ht : ρ.trace = 1) : passoDaRaiz ρ = absoluteRho d ↔ ρ = absoluteRho d := by
  have h := (traco_da_raiz hρ ht).ne'
  have hN : (Fintype.card d : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have key : ∀ c : ℂ, CFC.sqrt ρ = c • (1 : Matrix d d ℂ) → ρ = (c * c) • (1 : Matrix d d ℂ) := by
    intro c hc
    have h3 := raiz_ao_quadrado hρ
    rw [hc, smul_mul_smul_comm, one_mul] at h3
    exact h3.symm
  constructor
  · intro hp
    have h2 : (CFC.sqrt ρ).trace • passoDaRaiz ρ = CFC.sqrt ρ := by
      rw [passoDaRaiz, smul_smul, mul_inv_cancel₀ h, one_smul]
    rw [hp, absoluteRho, ← smul_one_eq_diagonal, smul_smul] at h2
    have h3 := key _ h2.symm
    have h4 := ht
    rw [h3, trace_smul, trace_one, smul_eq_mul] at h4
    rw [h3, absoluteRho, ← smul_one_eq_diagonal, eq_inv_of_mul_eq_one_left h4]
  · intro hp
    have hc : ∀ a : Matrix d d ℂ, Commute a (CFC.sqrt ρ) := by
      intro a
      have h1 : Commute ρ a := by rw [hp]; exact absoluteRho_commute a
      rw [CFC.sqrt_eq_cfc]
      exact (h1.cfc_nnreal _).symm
    obtain ⟨c, hc⟩ := (sozinho_so_a_unidade_comuta_com_tudo _).1 hc
    have hc0 : c ≠ 0 := by
      rintro rfl
      rw [hc, zero_smul, trace_zero] at h
      exact h rfl
    rw [passoDaRaiz, hc, trace_smul, trace_one, smul_eq_mul, smul_smul, absoluteRho,
      ← smul_one_eq_diagonal]
    congr 1
    field_simp

/-- `1/d ≤ tr ρ²`, com igualdade só em `1/d`. -/
theorem participacao_minima [Nonempty d] {A : Matrix d d ℂ} (hA : A.PosSemidef)
    (ht : A.trace = 1) : (Fintype.card d : ℝ)⁻¹ ≤ (A * A).trace.re ∧
      ((A * A).trace.re = (Fintype.card d : ℝ)⁻¹ ↔ A = absoluteRho d) := by
  have hN : (Fintype.card d : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hs : (absoluteRho d)ᴴ = absoluteRho d := absoluteRho_posDef.1
  have h1 : ((A - absoluteRho d)ᴴ * (A - absoluteRho d)).trace =
      (A * A).trace - (Fintype.card d : ℂ)⁻¹ := by
    rw [conjTranspose_sub, hA.1, hs, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, absoluteRho,
      ← smul_one_eq_diagonal]
    simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul, trace_sub,
      trace_smul, ht, trace_one, smul_eq_mul]
    field_simp
    ring
  have h2 := (posSemidef_conjTranspose_mul_self (A - absoluteRho d)).trace_nonneg
  have h3 : (((Fintype.card d : ℂ)⁻¹)).re = (Fintype.card d : ℝ)⁻¹ := by
    rw [← Complex.ofReal_natCast, ← Complex.ofReal_inv, Complex.ofReal_re]
  have h4 : 0 ≤ (A * A).trace.re - (Fintype.card d : ℝ)⁻¹ := by
    have h5 := (Complex.le_def.1 h2).1
    rwa [h1, Complex.sub_re, h3, Complex.zero_re] at h5
  refine ⟨by linarith, fun h => ?_, fun h => ?_⟩
  · have h6 : ((A - absoluteRho d)ᴴ * (A - absoluteRho d)).trace = 0 := by
      apply Complex.ext
      · rw [h1, Complex.sub_re, h3, h, sub_self, Complex.zero_re]
      · exact ((Complex.le_def.1 h2).2).symm
    exact sub_eq_zero.1 (trace_conjTranspose_mul_self_eq_zero_iff.1 h6)
  · have h7 : (A - absoluteRho d)ᴴ * (A - absoluteRho d) = 0 := by rw [h]; simp
    rw [h7, trace_zero] at h1
    have h8 := congrArg Complex.re h1
    rw [Complex.zero_re, Complex.sub_re, h3] at h8
    linarith

theorem passos_sao_estados (k : ℕ) {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    (passoDaRaiz^[k] ρ).PosSemidef ∧ (passoDaRaiz^[k] ρ).trace = 1 := by
  induction k with
  | zero => exact ⟨hρ, ht⟩
  | succ k ih => rw [Function.iterate_succ_apply']; exact passo_e_estado ih.1 ih.2

theorem passos_absolutos_sse [Nonempty d] (k : ℕ) {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef)
    (ht : ρ.trace = 1) : passoDaRaiz^[k] ρ = absoluteRho d ↔ ρ = absoluteRho d := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨h1, h2⟩ := passos_sao_estados k hρ ht
    rw [Function.iterate_succ_apply', passo_absoluto_sse h1 h2, ih]

/-- Em dimensão finita, a dobra é positiva em todo nível exatamente quando `ρ ≠ 1/d`. -/
theorem dobra_positiva_sse [Nonempty d] (k : ℕ) {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef)
    (ht : ρ.trace = 1) : 0 < dobra k ρ ↔ ρ ≠ absoluteRho d := by
  obtain ⟨h1, h2⟩ := passos_sao_estados k hρ ht
  obtain ⟨h3, h4⟩ := participacao_minima h1 h2
  have hN : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have hp : 0 < (passoDaRaiz^[k] ρ * passoDaRaiz^[k] ρ).trace.re :=
    lt_of_lt_of_le (inv_pos.2 hN) h3
  rw [dobra, sub_pos, Real.log_lt_log_iff (by positivity) hN, one_div, inv_lt_comm₀ hp hN,
    lt_iff_le_and_ne, ne_eq (ρ), ← passos_absolutos_sse k hρ ht, ← h4]
  exact ⟨fun h h5 => h.2 h5.symm, fun h => ⟨h3, fun h5 => h h5.symm⟩⟩

/-! ## 4. A entropia e os autovalores -/

/-- `tr f(A) = Σᵢ f(λᵢ)`. -/
theorem traco_do_calculo {A : Matrix d d ℂ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    (cfc f A).trace = ∑ i, (f (hA.eigenvalues i) : ℂ) := by
  rw [hA.cfc_eq f, IsHermitian.cfc, Unitary.conjStarAlgAut_apply, trace_mul_comm, ← mul_assoc,
    Unitary.star_mul_self_of_mem hA.eigenvectorUnitary.2, one_mul, trace_diagonal]
  rfl

/-- `S(ρ) = −Σᵢ λᵢ ln λᵢ`. -/
theorem entropia_dos_autovalores {ρ : Matrix d d ℂ} (hρ : ρ.IsHermitian) :
    (ModularRemainderDensity.entropy ρ).re = entropiaDe hρ := by
  have hf : (spectrum ℝ ρ).Finite := Matrix.finite_real_spectrum
  have h1 : ρ * logRho ρ = cfc (fun x : ℝ => x * Real.log x) ρ := by
    rw [cfc_mul (fun x : ℝ => x) Real.log ρ (hf.continuousOn _) (hf.continuousOn _),
      cfc_id' ℝ ρ hρ.isSelfAdjoint]
    rfl
  rw [ModularRemainderDensity.entropy, h1, traco_do_calculo hρ, entropiaDe, finiteEntropy_neg_sum,
    ← Complex.ofReal_sum, ← Complex.ofReal_neg, Complex.ofReal_re]

/-- Num estado diagonal, `S(ρ)` é a entropia dos pesos. -/
theorem entropia_da_diagonal (w : d → ℝ) (hw : ∀ i, 0 < w i) :
    (ModularRemainderDensity.entropy (diagonal fun i => (w i : ℂ))).re = finiteEntropy w := by
  have h1 : logRho (diagonal fun i => (w i : ℂ)) = diagonal fun i => (Real.log (w i) : ℂ) :=
    logRho_diagonal w hw
  rw [ModularRemainderDensity.entropy, h1, diagonal_mul_diagonal, trace_diagonal,
    finiteEntropy_neg_sum]
  simp only [← Complex.ofReal_mul, ← Complex.ofReal_sum, ← Complex.ofReal_neg, Complex.ofReal_re]

/-- `Σᵢ λᵢ² = tr ρ²`. -/
theorem soma_dos_quadrados {A : Matrix d d ℂ} (hA : A.IsHermitian) :
    (A * A).trace.re = ∑ i, hA.eigenvalues i ^ 2 := by
  have hf : (spectrum ℝ A).Finite := Matrix.finite_real_spectrum
  have h1 : A * A = cfc (fun x : ℝ => x * x) A := by
    rw [cfc_mul (fun x : ℝ => x) (fun x : ℝ => x) A (hf.continuousOn _) (hf.continuousOn _),
      cfc_id' ℝ A hA.isSelfAdjoint]
  rw [h1, traco_do_calculo hA, ← Complex.ofReal_sum, Complex.ofReal_re]
  exact Finset.sum_congr rfl (fun i _ => (sq _).symm)

/-- O índice é `1/2` exatamente quando o número efetivo de níveis, `e^S`, é `√d`: a metade de C3 é
em logaritmo. -/
theorem a_metade_em_niveis (hd : 2 ≤ Fintype.card d) (ρ : Matrix d d ℂ) : icc ρ = 1 / 2 ↔
    Real.exp (ModularRemainderDensity.entropy ρ).re = Real.sqrt (Fintype.card d) := by
  have h1 : (2 : ℝ) ≤ Fintype.card d := by exact_mod_cast hd
  have h0 : (0 : ℝ) < Fintype.card d := by linarith
  have hl : 0 < Real.log (Fintype.card d) := Real.log_pos (by linarith)
  have h2 : Real.sqrt (Fintype.card d) = Real.exp (Real.log (Fintype.card d) / 2) := by
    rw [Real.exp_half, Real.exp_log h0]
  rw [h2, Real.exp_eq_exp, icc, div_eq_div_iff hl.ne' two_ne_zero, one_mul]
  constructor <;> intro h <;> linarith

/-- No par, o índice é `1/2` exatamente quando `e^S = n`: o número efetivo de níveis do par é o
tamanho de um dos lados. -/
theorem a_metade_do_par (hN : 2 ≤ Fintype.card n) (ρ : Matrix (n × n) (n × n) ℂ) :
    icc ρ = 1 / 2 ↔ Real.exp (ModularRemainderDensity.entropy ρ).re = Fintype.card n := by
  have h1 : 2 ≤ Fintype.card (n × n) := by
    rw [Fintype.card_prod]
    nlinarith
  rw [a_metade_em_niveis h1, Fintype.card_prod, Nat.cast_mul, Real.sqrt_mul_self (by positivity)]

/-- Com o índice `1/2`, o número efetivo de níveis do par é metade dos `n²` exatamente quando cada
lado tem dois estados. -/
theorem metade_dos_niveis_sse_dois (hN : 2 ≤ Fintype.card n) {ρ : Matrix (n × n) (n × n) ℂ}
    (h : icc ρ = 1 / 2) :
    Real.exp (ModularRemainderDensity.entropy ρ).re = (Fintype.card (n × n) : ℝ) / 2 ↔
      Fintype.card n = 2 := by
  have h1 : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast hN
  rw [(a_metade_do_par hN ρ).1 h, Fintype.card_prod, Nat.cast_mul]
  constructor
  · intro h2
    have h3 : (Fintype.card n : ℝ) * ((Fintype.card n : ℝ) - 2) = 0 := by linarith
    have h4 : (Fintype.card n : ℝ) = 2 := by
      rcases mul_eq_zero.1 h3 with h5 | h5 <;> linarith
    exact_mod_cast h4
  · intro h2
    rw [h2]
    norm_num

/-! ## 5. Um só estado estacionário entre as matrizes -/

/-- Um estado sem nível vazio fica acima de um múltiplo positivo da identidade. -/
theorem acima_de_um_piso [Nonempty d] {ρ : Matrix d d ℂ} (hρ : ρ.PosDef) :
    ∃ c : ℝ, 0 < c ∧ (ρ - (c : ℂ) • (1 : Matrix d d ℂ)).PosSemidef := by
  obtain ⟨i₀, -, hi⟩ := Finset.exists_min_image Finset.univ hρ.1.eigenvalues
    Finset.univ_nonempty
  refine ⟨hρ.1.eigenvalues i₀, hρ.eigenvalues_pos i₀, ?_⟩
  have h1 : (cfc (fun x : ℝ => x - hρ.1.eigenvalues i₀) ρ) =
      ρ - (hρ.1.eigenvalues i₀ : ℂ) • (1 : Matrix d d ℂ) := by
    have hf : (spectrum ℝ ρ).Finite := Matrix.finite_real_spectrum
    rw [cfc_sub (fun x : ℝ => x) (fun _ => hρ.1.eigenvalues i₀) ρ (hf.continuousOn _)
      (hf.continuousOn _), cfc_id' ℝ ρ hρ.1.isSelfAdjoint,
      cfc_const _ ρ hρ.1.isSelfAdjoint, Algebra.algebraMap_eq_smul_one, Complex.coe_smul]
  rw [← h1]
  refine Matrix.nonneg_iff_posSemidef.1 (cfc_nonneg (fun x hx => ?_))
  rw [hρ.1.spectrum_real_eq_range_eigenvalues] at hx
  obtain ⟨j, rfl⟩ := hx
  exact sub_nonneg.2 (hi j (Finset.mem_univ j))

/-- Toda matriz autoadjunta fica acima de um múltiplo da identidade. -/
theorem acima_de_algum_piso [Nonempty d] {A : Matrix d d ℂ} (hA : A.IsHermitian) :
    ∃ b : ℝ, 0 ≤ b ∧ (A + (b : ℂ) • (1 : Matrix d d ℂ)).PosSemidef := by
  obtain ⟨i₀, -, hi⟩ := Finset.exists_min_image Finset.univ hA.eigenvalues Finset.univ_nonempty
  refine ⟨|hA.eigenvalues i₀|, abs_nonneg _, ?_⟩
  have h1 : (cfc (fun x : ℝ => x + |hA.eigenvalues i₀|) A) =
      A + (|hA.eigenvalues i₀| : ℝ) • (1 : Matrix d d ℂ) := by
    have hf : (spectrum ℝ A).Finite := Matrix.finite_real_spectrum
    rw [cfc_add A (fun x : ℝ => x) (fun _ => |hA.eigenvalues i₀|) (hf.continuousOn _)
      (hf.continuousOn _), cfc_id' ℝ A hA.isSelfAdjoint,
      cfc_const _ A hA.isSelfAdjoint, Algebra.algebraMap_eq_smul_one]
  rw [Complex.coe_smul, ← h1]
  refine Matrix.nonneg_iff_posSemidef.1 (cfc_nonneg (fun x hx => ?_))
  rw [hA.spectrum_real_eq_range_eigenvalues] at hx
  obtain ⟨j, rfl⟩ := hx
  have h2 := hi j (Finset.mem_univ j)
  have h3 := neg_abs_le (hA.eigenvalues i₀)
  show 0 ≤ hA.eigenvalues j + |hA.eigenvalues i₀|
  linarith

/-- Em volta de um estado sem nível vazio, toda direção autoadjunta cabe. -/
theorem em_volta_do_fiel [Nonempty d] {ρ A : Matrix d d ℂ} (hρ : ρ.PosDef) (hA : A.IsHermitian) :
    ∃ ε : ℝ, 0 < ε ∧ (ρ + (ε : ℂ) • A).PosSemidef := by
  obtain ⟨c, hc, h1⟩ := acima_de_um_piso hρ
  obtain ⟨b, hb, h2⟩ := acima_de_algum_piso hA
  have hb1 : 0 < b + 1 := by linarith
  have hε : 0 < c / (b + 1) := div_pos hc hb1
  refine ⟨c / (b + 1), hε, ?_⟩
  have h3 : (((c / (b + 1) : ℝ) : ℂ) • (A + (b : ℂ) • (1 : Matrix d d ℂ))).PosSemidef :=
    h2.smul (by exact_mod_cast hε.le)
  have h4 : (((c / (b + 1) : ℝ) : ℂ) • (1 : Matrix d d ℂ)).PosSemidef :=
    PosSemidef.one.smul (by exact_mod_cast hε.le)
  have h5 := (h1.add h3).add h4
  have h6 : ρ - (c : ℂ) • (1 : Matrix d d ℂ) +
      ((c / (b + 1) : ℝ) : ℂ) • (A + (b : ℂ) • (1 : Matrix d d ℂ)) +
      ((c / (b + 1) : ℝ) : ℂ) • (1 : Matrix d d ℂ) = ρ + ((c / (b + 1) : ℝ) : ℂ) • A := by
    have h7 : (c : ℂ) = ((c / (b + 1) : ℝ) : ℂ) * ((b : ℂ) + 1) := by
      have h8 : (b : ℂ) + 1 ≠ 0 := by exact_mod_cast hb1.ne'
      push_cast
      field_simp
    rw [h7]
    module
  rwa [h6] at h5

omit [DecidableEq d] in
theorem lind_do_adjunto (H : Matrix d d ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix d d ℂ)
    (σ : Matrix d d ℂ) : lind H L σᴴ = (lind H L σ)ᴴ := by
  unfold lind geradorDe
  simp only [conjTranspose_add, conjTranspose_smul, conjTranspose_sub, conjTranspose_mul, hH,
    conjTranspose_sum, conjTranspose_conjTranspose, star_neg, Complex.star_def, Complex.conj_I,
    map_div₀, map_one, map_ofNat]
  congr 1
  · module
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [Matrix.mul_assoc]
    module

/-- Se um estado sem nível vazio é o único estado estacionário, ele é a única matriz estacionária
de traço um. -/
theorem unico_entre_as_matrizes [Nonempty d] {H ρ : Matrix d d ℂ} (hH : Hᴴ = H)
    {L : Fin m → Matrix d d ℂ} (hρ : ρ.PosDef) (ht : ρ.trace = 1) (hst : lind H L ρ = 0)
    (hu : ∀ σ : Matrix d d ℂ, σ.PosSemidef → σ.trace = 1 → lind H L σ = 0 → σ = ρ) :
    ∀ σ : Matrix d d ℂ, lind H L σ = 0 → σ.trace = 1 → σ = ρ := by
  have key : ∀ A : Matrix d d ℂ, A.IsHermitian → lind H L A = 0 → A.trace = 0 → A = 0 := by
    intro A hA h1 h2
    obtain ⟨ε, hε, h3⟩ := em_volta_do_fiel hρ hA
    have h4 : lind H L (ρ + (ε : ℂ) • A) = 0 := by
      have h5 := (lindL H L).map_add ρ ((ε : ℂ) • A)
      have h6 := (lindL H L).map_smul (ε : ℂ) A
      simp only [lindL_apply] at h5 h6
      rw [h5, h6, hst, h1, smul_zero, add_zero]
    have h7 := hu _ h3 (by rw [trace_add, trace_smul, h2, smul_zero, add_zero, ht]) h4
    have h8 : (ε : ℂ) • A = 0 := by simpa using h7
    exact (smul_eq_zero.1 h8).resolve_left (by exact_mod_cast hε.ne')
  intro σ h1 h2
  have h3 : lind H L (σ - ρ) = 0 := by
    have h := (lindL H L).map_sub σ ρ
    simp only [lindL_apply] at h
    rw [h, h1, hst, sub_zero]
  have h4 : lind H L (σ - ρ)ᴴ = 0 := by rw [lind_do_adjunto H hH, h3, conjTranspose_zero]
  have h5 : (σ - ρ).trace = 0 := by rw [trace_sub, h2, ht, sub_self]
  have h6 : ((σ - ρ)ᴴ).trace = 0 := by rw [trace_conjTranspose, h5, star_zero]
  have hp : (σ - ρ) + (σ - ρ)ᴴ = 0 := by
    refine key _ (isHermitian_add_transpose_self _) ?_ ?_
    · have h := (lindL H L).map_add (σ - ρ) (σ - ρ)ᴴ
      simp only [lindL_apply] at h
      rw [h, h3, h4, add_zero]
    · rw [trace_add, h5, h6, add_zero]
  have hq : Complex.I • ((σ - ρ) - (σ - ρ)ᴴ) = 0 := by
    refine key _ ?_ ?_ ?_
    · unfold IsHermitian
      rw [conjTranspose_smul, conjTranspose_sub, conjTranspose_conjTranspose, Complex.star_def,
        Complex.conj_I, neg_smul, ← smul_neg, neg_sub]
    · have h := (lindL H L).map_sub (σ - ρ) (σ - ρ)ᴴ
      have h' := (lindL H L).map_smul Complex.I ((σ - ρ) - (σ - ρ)ᴴ)
      simp only [lindL_apply] at h h'
      rw [h', h, h3, h4, sub_zero, smul_zero]
    · rw [trace_smul, trace_sub, h5, h6, sub_zero, smul_zero]
  have hq' : (σ - ρ) - (σ - ρ)ᴴ = 0 := (smul_eq_zero.1 hq).resolve_left Complex.I_ne_zero
  have h7 : (2 : ℂ) • (σ - ρ) = 0 := by
    calc (2 : ℂ) • (σ - ρ) = ((σ - ρ) + (σ - ρ)ᴴ) + ((σ - ρ) - (σ - ρ)ᴴ) := by module
      _ = 0 := by rw [hp, hq', add_zero]
  exact sub_eq_zero.1 ((smul_eq_zero.1 h7).resolve_left two_ne_zero)

/-! ## 6. O que a condição C1 já dá -/

section UmSistema

variable {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ} {ρ : Matrix d d ℂ}

omit [DecidableEq d] in
/-- A forma com `ħ` e com as taxas `γ_k` é a forma `lind` de `H / ħ` e dos saltos `√γ_k L_k`. -/
theorem a_forma_com_as_taxas (hbar : ℝ) (H : Matrix d d ℂ) (γ : Fin m → ℝ) (hγ : ∀ k, 0 ≤ γ k)
    (L : Fin m → Matrix d d ℂ) (ρ : Matrix d d ℂ) :
    -(Complex.I / (hbar : ℂ)) • (H * ρ - ρ * H) +
        ∑ k, (γ k : ℂ) • (L k * ρ * (L k)ᴴ -
          (1 / 2 : ℂ) • ((L k)ᴴ * L k * ρ + ρ * ((L k)ᴴ * L k))) =
      lind ((hbar : ℂ)⁻¹ • H) (fun k => (Real.sqrt (γ k) : ℂ) • L k) ρ := by
  unfold lind geradorDe
  congr 1
  · rw [smul_mul_assoc, mul_smul_comm, ← smul_sub, smul_smul, neg_mul, div_eq_mul_inv]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    have hr : (Real.sqrt (γ k) : ℂ) * (Real.sqrt (γ k) : ℂ) = (γ k : ℂ) := by
      rw [← Complex.ofReal_mul, Real.mul_self_sqrt (hγ k)]
    simp only [conjTranspose_smul, Complex.star_def, Complex.conj_ofReal, smul_mul_assoc,
      mul_smul_comm, smul_smul, hr]
    module

theorem Assenta.nao_vazio (h : Assenta H L ρ) : Nonempty d := by
  by_contra hv
  rw [not_nonempty_iff] at hv
  have h1 := h.traco
  rw [trace, Finset.univ_eq_empty, Finset.sum_empty] at h1
  exact zero_ne_one h1

/-- C1 pede ao menos dois níveis. -/
theorem Assenta.dois_niveis (h : Assenta H L ρ) : 2 ≤ Fintype.card d := by
  haveI := h.nao_vazio
  by_contra hc
  have h0 : 0 < Fintype.card d := Fintype.card_pos
  have h1 : Fintype.card d = 1 := by omega
  obtain ⟨o, ho⟩ := Fintype.card_eq_one_iff.1 h1
  refine h.nao_e_o_absoluto ?_
  have h2 := h.traco
  rw [trace, Fintype.sum_eq_single o (fun x hx => absurd (ho x) hx), diag_apply] at h2
  ext a b
  rw [ho a, ho b, absoluteRho, diagonal_apply_eq, h1, h2, Nat.cast_one, inv_one]

/-- Em dimensão finita, C2 segue de C1, em todo nível da recursão. -/
theorem c2_segue_de_c1 (h : Assenta H L ρ) (k : ℕ) : 0 < dobra k ρ :=
  haveI := h.nao_vazio
  (dobra_positiva_sse k h.positivo h.traco).2 h.nao_e_o_absoluto

/-- `ρ ≠ 1/d` dá a entropia abaixo do máximo. -/
theorem entropia_abaixo_do_maximo (h : Assenta H L ρ) : icc ρ < 1 := by
  haveI := h.nao_vazio
  have hN : (2 : ℝ) ≤ Fintype.card d := by exact_mod_cast h.dois_niveis
  have hl : 0 < Real.log (Fintype.card d) := Real.log_pos (by linarith)
  have hs : ∑ i, h.positivo.1.eigenvalues i = 1 := by
    have h1 := congrArg Complex.re h.positivo.1.trace_eq_sum_eigenvalues
    rw [h.traco, Complex.one_re, Complex.re_sum] at h1
    simpa using h1.symm
  obtain ⟨h2, h3⟩ := entropia_maxima h.positivo.1.eigenvalues
    (fun i => h.positivo.eigenvalues_nonneg i) hs
  rw [icc, entropia_dos_autovalores h.positivo.1, div_lt_one hl]
  refine lt_of_le_of_ne h2 (fun h4 => h.nao_e_o_absoluto ?_)
  have h5 := h3.1 h4
  have h6 : ρ.PosDef := h.positivo.1.posDef_iff_eigenvalues_pos.2
    (fun i => by rw [h5 i]; positivity)
  exact (entropiaDe_maxima h6 h.traco).2.1 h4

/-- Com o estado sem nível vazio, C1 é estável: toda evolução de traço um chega a `ρ`. -/
theorem estavel (h : Assenta H L ρ) (hρ : ρ.PosDef) {σ : ℝ → Matrix d d ℂ}
    (hσ : Solucao H L σ) (ht : (σ 0).trace = 1) (p q : d) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (ρ p q)) := by
  haveI := h.nao_vazio
  have h1 := unico_entre_as_matrizes h.hermitiana hρ h.traco h.estacionario h.unico
  have h2 : SemEsconderijo H L :=
    (o_atrator_e_unico_sse_nao_ha_esconderijo H h.hermitiana L ρ hρ h.traco h.estacionario).1 h1
  have h3 := frigerio_spohn H h.hermitiana L h2 ρ hρ h.traco h.estacionario σ hσ p q
  rwa [ht, one_smul] at h3

/-- A direção de um estado contra o seu espelho, `K y = y ln ρ − ln ρ y`, com C1 e sem nível vazio:
não é zero; `J`, a adjunção, a inverte, `J K J = −K`, e `J² = 1`; e a raiz `Ω = √ρ` fica no seu
zero, `J Ω = Ω` e `K Ω = 0`. -/
theorem o_estado_no_seu_zero (h : Assenta H L ρ) (hρ : ρ.PosDef) :
    (∃ y, modularGen ρ y ≠ 0) ∧ (∀ y, Jconj (modularGen ρ (Jconj y)) = -modularGen ρ y) ∧
      (∀ z : Matrix d d ℂ, Jconj (Jconj z) = z) ∧ Jconj (Omega ρ) = Omega ρ ∧
      modularGen ρ (Omega ρ) = 0 ∧ Omega ρ ≠ 0 := by
  haveI := h.nao_vazio
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := no_par_inverter_e_ficar hρ h.traco
  exact ⟨h6.2 h.nao_e_o_absoluto, h2, h1, h3, h4, h5⟩

/-- Sozinho, nenhuma troca, linear ou antilinear, inverte a direção contra `1/d` e deixa o mesmo
estado. -/
theorem sozinho_nao_se_nega (h : Assenta H L ρ) (hρ : ρ.PosDef) :
    (¬ ∃ U ∈ unitary (Matrix d d ℂ), U * ρ * star U = ρ ∧
        U * geradorSozinho ρ * star U = -geradorSozinho ρ) ∧
      ¬ ∃ U ∈ unitary (Matrix d d ℂ), U * ρᵀ * star U = ρ ∧
        U * (geradorSozinho ρ)ᵀ * star U = -geradorSozinho ρ := by
  haveI := h.nao_vazio
  exact ⟨fun hU => h.nao_e_o_absoluto ((sozinho_inverter_e_ficar_sse_absoluto hρ).1 hU),
    fun hU => h.nao_e_o_absoluto ((sozinho_inverter_e_ficar_antiunitario_sse_absoluto hρ).1 hU)⟩

end UmSistema

section Familia

variable {ι : Type} {l : Filter ι} [l.NeBot]

/-- As três condições são C1 e C3. -/
theorem tres_condicoes_sse {H : ι → Matrix d d ℂ} {L : ι → Fin m → Matrix d d ℂ}
    {ρ : ι → Matrix d d ℂ} : TresCondicoes l H L ρ ↔
      (∀ i, Assenta (H i) (L i) (ρ i)) ∧ Tendsto (fun i => icc (ρ i)) l (𝓝 (1 / 2)) :=
  ⟨fun h => ⟨h.c1, h.c3⟩, fun h => ⟨h.1, fun i => c2_segue_de_c1 (h.1 i) 3, h.2⟩⟩

/-- Num sistema só, C3 é a igualdade. -/
theorem um_sistema_so {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ} {ρ : Matrix d d ℂ} :
    TresCondicoes l (fun _ => H) (fun _ => L) (fun _ => ρ) ↔ Assenta H L ρ ∧ icc ρ = 1 / 2 := by
  rw [tres_condicoes_sse]
  constructor
  · rintro ⟨h1, h2⟩
    obtain ⟨i⟩ := l.nonempty_of_neBot
    exact ⟨h1 i, tendsto_nhds_unique tendsto_const_nhds h2⟩
  · rintro ⟨h1, h2⟩
    exact ⟨fun _ => h1, by rw [h2]; exact tendsto_const_nhds⟩

/-- C3 com tolerância: para todo `ε > 0`, o índice fica a menos de `ε` de `1/2`. -/
theorem c3_com_tolerancia {H : ι → Matrix d d ℂ} {L : ι → Fin m → Matrix d d ℂ}
    {ρ : ι → Matrix d d ℂ} (h : TresCondicoes l H L ρ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ i in l, |icc (ρ i) - 1 / 2| < ε := by
  filter_upwards [h.c3 (Metric.ball_mem_nhds _ hε)] with i hi
  simpa [Real.dist_eq] using hi

end Familia

/-! ## 7. A troca é ler no mesmo passo -/

omit [DecidableEq n] in
theorem troca_do_produto (x y : Matrix (n × n) (n × n) ℂ) : troca (x * y) = troca x * troca y := by
  unfold troca
  exact (submatrix_mul_equiv x y Prod.swap (Equiv.prodComm n n) Prod.swap).symm

section Passo

open scoped Matrix.Norms.L2Operator
open NormedSpace

/-- A derivada do fluxo `σ_t(x)` em `t = 0` é `i (ln ρ · x − x · ln ρ)`. -/
theorem o_passo_do_fluxo (ρ x : Matrix d d ℂ) :
    HasDerivAt (fun t : ℝ => sigma ρ t x) (Complex.I • (logRho ρ * x - x * logRho ρ)) 0 := by
  have hexp : ∀ t : ℝ, modPow ρ t = exp (t • (Complex.I • logRho ρ)) := by
    intro t
    unfold modPow
    congr 1
    rw [mul_smul, Complex.coe_smul]
  have h1 := hasDerivAt_exp_smul_const (𝕂 := ℝ) (Complex.I • logRho ρ) 0
  have h2 : HasDerivAt (fun t : ℝ => exp ((-t) • (Complex.I • logRho ρ)))
      (-(exp ((-(0 : ℝ)) • (Complex.I • logRho ρ)) * (Complex.I • logRho ρ))) 0 := by
    have h3 := hasDerivAt_exp_smul_const (𝕂 := ℝ) (Complex.I • logRho ρ) (-(0 : ℝ))
    simpa [Function.comp_def] using h3.scomp (0 : ℝ) (hasDerivAt_neg (0 : ℝ))
  have h4 := (h1.mul_const x).mul h2
  have h5 : (fun t : ℝ => sigma ρ t x) = fun t : ℝ =>
      exp (t • (Complex.I • logRho ρ)) * x * exp ((-t) • (Complex.I • logRho ρ)) := by
    funext t
    rw [sigma, hexp, hexp]
  rw [h5]
  have h6 : Complex.I • (logRho ρ * x - x * logRho ρ) =
      exp ((0 : ℝ) • (Complex.I • logRho ρ)) * (Complex.I • logRho ρ) * x *
          exp ((-(0 : ℝ)) • (Complex.I • logRho ρ)) +
        exp ((0 : ℝ) • (Complex.I • logRho ρ)) * x *
          -(exp ((-(0 : ℝ)) • (Complex.I • logRho ρ)) * (Complex.I • logRho ρ)) := by
    simp only [neg_zero, zero_smul, exp_zero, one_mul, mul_one, smul_mul_assoc, mul_neg,
      mul_smul_comm, smul_sub]
    exact sub_eq_add_neg _ _
  rw [h6]
  exact h4

/-- A troca deixa o estado o mesmo exatamente quando cada lado lê o outro no mesmo passo:
`σ_t(1 ⊗ a) = J σ_t(a ⊗ 1) J`, para todo `t` e todo `a`. -/
theorem trocado_sse_no_mesmo_passo {ρ : Matrix (n × n) (n × n) ℂ} (hρ : ρ.PosDef) :
    troca ρ = ρ ↔ ∀ (t : ℝ) (a : Matrix n n ℂ),
      sigma ρ t ((1 : Matrix n n ℂ) ⊗ₖ a) = troca (sigma ρ t (a ⊗ₖ (1 : Matrix n n ℂ))) := by
  constructor
  · intro hJ t a
    rw [um_le_o_outro_no_mesmo_passo hJ, troca_leva_um_lado_ao_outro]
  · intro h
    let T : Matrix (n × n) (n × n) ℂ →L[ℝ] Matrix (n × n) (n × n) ℂ :=
      LinearMap.toContinuousLinearMap
        { toFun := troca, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
    have hT : ∀ x, T x = troca x := fun _ => rfl
    have key : ∀ x y : Matrix (n × n) (n × n) ℂ, (∀ t : ℝ, sigma ρ t y = troca (sigma ρ t x)) →
        logRho ρ * y - y * logRho ρ = troca (logRho ρ) * troca x - troca x * troca (logRho ρ) := by
      intro x y hxy
      have h1 := o_passo_do_fluxo ρ y
      have h2 := T.hasFDerivAt.comp_hasDerivAt (0 : ℝ) (o_passo_do_fluxo ρ x)
      have h3 : (fun t : ℝ => sigma ρ t y) = T ∘ fun t : ℝ => sigma ρ t x := by
        funext t
        exact hxy t
      rw [h3] at h1
      have h4 := h1.unique h2
      rw [hT] at h4
      have h5 : troca (Complex.I • (logRho ρ * x - x * logRho ρ)) =
          Complex.I • (troca (logRho ρ) * troca x - troca x * troca (logRho ρ)) := by
        rw [← troca_do_produto, ← troca_do_produto]
        rfl
      rw [h5] at h4
      exact smul_right_injective _ Complex.I_ne_zero h4
    have h1 : ∀ a : Matrix n n ℂ,
        Commute ((1 : Matrix n n ℂ) ⊗ₖ a) (troca (logRho ρ) - logRho ρ) := by
      intro a
      have h2 := key _ _ (fun t => h t a)
      rw [troca_leva_um_lado_ao_outro] at h2
      rw [commute_iff_eq, Matrix.mul_sub, Matrix.sub_mul]
      rw [sub_eq_sub_iff_add_eq_add] at h2 ⊢
      rw [add_comm, ← h2, add_comm]
    have h2 : ∀ a : Matrix n n ℂ,
        Commute (a ⊗ₖ (1 : Matrix n n ℂ)) (troca (logRho ρ) - logRho ρ) := by
      intro a
      have h3 := congrArg troca (h1 a).eq
      rw [troca_do_produto, troca_do_produto] at h3
      have h4 : troca ((1 : Matrix n n ℂ) ⊗ₖ a) = a ⊗ₖ (1 : Matrix n n ℂ) := by
        rw [← troca_leva_um_lado_ao_outro, troca_troca]
      have h5 : troca (troca (logRho ρ) - logRho ρ) = -(troca (logRho ρ) - logRho ρ) := by
        ext x y
        simp [troca]
      rw [h4, h5, mul_neg, neg_mul, neg_inj] at h3
      exact h3
    have h3 : ∀ x : Matrix (n × n) (n × n) ℂ, Commute x (troca (logRho ρ) - logRho ρ) := by
      intro x
      rw [matrix_eq_sum_single x]
      refine Commute.sum_left _ _ _ (fun p _ => Commute.sum_left _ _ _ (fun q _ => ?_))
      have h4 : single p q (x p q) = (single p.1 q.1 (x p q) ⊗ₖ (1 : Matrix n n ℂ)) *
          ((1 : Matrix n n ℂ) ⊗ₖ single p.2 q.2 (1 : ℂ)) := by
        rw [← mul_kronecker_mul, mul_one, one_mul, single_kronecker_single, mul_one]
      rw [h4]
      exact (h2 _).mul_left (h1 _)
    obtain ⟨c, hc⟩ := (sozinho_so_a_unidade_comuta_com_tudo _).1 h3
    have h4 : troca (logRho ρ) = logRho ρ := by
      have h5 := congrArg trace hc
      have h6 : (troca (logRho ρ)).trace = (logRho ρ).trace :=
        Equiv.sum_comp (Equiv.prodComm n n) (fun p => logRho ρ p p)
      rw [trace_sub, h6, sub_self, trace_smul, trace_one, smul_eq_mul] at h5
      rcases mul_eq_zero.1 h5.symm with h7 | h7
      · rw [h7, zero_smul] at hc
        exact sub_eq_zero.1 hc
      · have h8 : IsEmpty (n × n) := Fintype.card_eq_zero_iff.1 (by exact_mod_cast h7)
        ext x
        exact (h8.false x).elim
    let P : Matrix (n × n) (n × n) ℂ := (1 : Matrix (n × n) (n × n) ℂ).submatrix Prod.swap id
    have hl : ∀ y : Matrix (n × n) (n × n) ℂ, P * y = y.submatrix Prod.swap id := by
      intro y
      ext a b
      simp [P, mul_apply, one_apply]
    have hr : ∀ y : Matrix (n × n) (n × n) ℂ, y * P = y.submatrix id Prod.swap := by
      intro y
      ext a b
      simp only [P, mul_apply, submatrix_apply, one_apply, id]
      rw [Finset.sum_eq_single b.swap]
      · simp
      · intro c _ hc
        rw [if_neg, mul_zero]
        intro h
        apply hc
        rw [← h, Prod.swap_swap]
      · intro h
        exact absurd (Finset.mem_univ _) h
    have hs : ∀ y : Matrix (n × n) (n × n) ℂ, troca y = y ↔ Commute P y := by
      intro y
      rw [commute_iff_eq, hl, hr]
      constructor
      · intro h5
        ext a b
        have h6 := congrFun (congrFun h5 a) b.swap
        simpa [troca] using h6
      · intro h5
        ext a b
        have h6 := congrFun (congrFun h5 a) b.swap
        simpa [troca] using h6
    have h5 := ((hs _).1 h4).exp_right
    rw [exp_logRho ρ hρ] at h5
    exact (hs _).2 h5

end Passo

/-! ## 8. O que a condição C4 dá -/

section Par

variable [Nonempty n] {H : Matrix (n × n) (n × n) ℂ} {L : Fin m → Matrix (n × n) (n × n) ℂ}
  {ρ : Matrix (n × n) (n × n) ℂ}

omit [Nonempty n] in
/-- Se cada lado é `1/n`, a direção de um contra o outro é zero. -/
theorem lados_absolutos_direcao_zero {ρ : Matrix (n × n) (n × n) ℂ}
    (h1 : partialTraceRight ρ = absoluteRho n) (h2 : partialTraceLeft ρ = absoluteRho n) :
    direcaoDoPar ρ = 0 := by
  rcases isEmpty_or_nonempty n with hn | hn
  · ext p; exact (hn.false p.1).elim
  · have hN : (0 : ℝ) < Fintype.card n := by exact_mod_cast Fintype.card_pos
    have h3 : logRho (absoluteRho n) =
        (Real.log ((Fintype.card n : ℝ)⁻¹) : ℂ) • (1 : Matrix n n ℂ) := by
      have h4 := logRho_diagonal (fun _ : n => (Fintype.card n : ℝ)⁻¹) (fun _ => inv_pos.2 hN)
      rw [smul_one_eq_diagonal, ← h4]
      congr 1
      rw [absoluteRho, rhoD]
      congr 1
      funext i
      push_cast
      rfl
    rw [direcaoDoPar, h1, h2, h3, kronecker_smul, smul_kronecker, sub_self]

omit [Nonempty n] in
/-- `J K J = −K`: a troca inverte a direção de um lado contra o outro, em todo par que ela deixa o
mesmo. -/
theorem a_troca_inverte_a_direcao (hJ : troca ρ = ρ) :
    troca (direcaoDoPar ρ) = -direcaoDoPar ρ := (troca_inverte_a_direcao hJ).2

omit [Nonempty n] in
/-- Só o zero é igual ao seu oposto: se a troca deixa o par o mesmo, ela deixa a direção a mesma
exatamente quando a direção é zero. -/
theorem so_o_zero_e_o_seu_oposto (hJ : troca ρ = ρ) :
    troca (direcaoDoPar ρ) = direcaoDoPar ρ ↔ direcaoDoPar ρ = 0 := by
  rw [a_troca_inverte_a_direcao hJ]
  constructor
  · intro h
    have h1 : (2 : ℂ) • direcaoDoPar ρ = 0 := by
      rw [two_smul]
      nth_rewrite 1 [← h]
      exact neg_add_cancel _
    exact (smul_eq_zero.1 h1).resolve_left two_ne_zero
  · intro h
    rw [h, neg_zero]

omit [Nonempty n] in
/-- Sem nível vazio, `K ρ = 0` é o mesmo que `K = 0`: no par que cumpre C4 a direção se anula. -/
theorem NegaSe.a_direcao_se_anula (h : NegaSe ρ) : direcaoDoPar ρ = 0 :=
  (h.sem_nivel_vazio.isUnit.mul_left_eq_zero).1 h.no_zero

/-- Sem nível vazio, C4 é o mesmo que: a troca deixa o estado o mesmo e cada lado, sozinho, é
`1/n`. -/
theorem nega_se_sse (ht : ρ.trace = 1) : NegaSe ρ ↔ ρ.PosDef ∧ troca ρ = ρ ∧
    partialTraceRight ρ = absoluteRho n ∧ partialTraceLeft ρ = absoluteRho n := by
  constructor
  · intro h
    exact ⟨h.sem_nivel_vazio, h.trocado_e_o_mesmo,
      lados_no_zero_sao_absolutos h.sem_nivel_vazio ht h.no_zero⟩
  · rintro ⟨h1, h2, h3, h4⟩
    exact ⟨h1, h2, by rw [lados_absolutos_direcao_zero h3 h4, zero_mul]⟩

/-- Cada lado, sozinho, é `1/n`. -/
theorem NegaSe.cada_lado_e_o_absoluto (h : NegaSe ρ) (ht : ρ.trace = 1) :
    partialTraceRight ρ = absoluteRho n ∧ partialTraceLeft ρ = absoluteRho n :=
  lados_no_zero_sao_absolutos h.sem_nivel_vazio ht h.no_zero

omit [Nonempty n] in
/-- O menor par tem dois estados de cada lado. -/
theorem o_menor_par (h : Assenta H L ρ) : 2 ≤ Fintype.card n := by
  have h1 := h.dois_niveis
  rw [Fintype.card_prod] at h1
  by_contra hc
  have h2 : Fintype.card n ≤ 1 := by omega
  have h3 := Nat.mul_le_mul h2 h2
  omega

/-- C1 e C4 obrigam os dois lados a partilhar informação. -/
theorem os_lados_estao_ligados (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    0 < informacaoDoPar h4.sem_nivel_vazio :=
  (no_par_quantico_negar_se_e_permanecer h4.sem_nivel_vazio h1.traco h4.trocado_e_o_mesmo
    h4.no_zero).2.2.2.2.2 h1.nao_e_o_absoluto

/-- Dois lados sem ligação não cumprem C1 e C4. -/
theorem sem_ligacao_nao_se_nega (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    ρ ≠ partialTraceRight ρ ⊗ₖ partialTraceLeft ρ := fun hs =>
  h1.nao_e_o_absoluto (sem_ligacao_o_par_e_absoluto h4.sem_nivel_vazio h1.traco h4.no_zero hs)

/-- `S(ρ) / S_max = 1 − M / (2 ln n)`, com `M` a informação que os lados partilham. -/
theorem o_indice_do_par (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    icc ρ = 1 - informacaoDoPar h4.sem_nivel_vazio / (2 * Real.log (Fintype.card n)) := by
  have hN : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast o_menor_par h1
  have hl : 0 < Real.log (Fintype.card n) := Real.log_pos (by linarith)
  have h2 := (no_par_quantico_negar_se_e_permanecer h4.sem_nivel_vazio h1.traco
    h4.trocado_e_o_mesmo h4.no_zero).2.2.2.1
  rw [icc, entropia_dos_autovalores h4.sem_nivel_vazio.1, h2, Fintype.card_prod, Nat.cast_mul,
    Real.log_mul (by positivity) (by positivity)]
  field_simp
  ring

/-- Sozinho, cada lado está parado; no par, o fluxo do estado move os dois, e cada um lê o outro no
mesmo passo. -/
theorem cada_lado_le_o_outro (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceRight ρ) t a = a) ∧
      (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceLeft ρ) t a = a) ∧
      (∃ (t : ℝ) (a : Matrix n n ℂ),
        sigma ρ t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ∧
      (∃ (t : ℝ) (b : Matrix n n ℂ),
        sigma ρ t ((1 : Matrix n n ℂ) ⊗ₖ b) ≠ (1 : Matrix n n ℂ) ⊗ₖ b) ∧
      ∀ (t : ℝ) (a : Matrix n n ℂ),
        sigma ρ t ((1 : Matrix n n ℂ) ⊗ₖ a) = troca (sigma ρ t (a ⊗ₖ (1 : Matrix n n ℂ))) := by
  have h2 := lendo h4.sem_nivel_vazio h1.traco h4.no_zero
  have h3 := no_par_ligado_cada_lado_le h4.sem_nivel_vazio h1.traco h4.trocado_e_o_mesmo
    h4.no_zero h1.nao_e_o_absoluto
  exact ⟨h2.1, h2.2.1, h3.2.2.1, h3.2.2.2,
    (trocado_sse_no_mesmo_passo h4.sem_nivel_vazio).1 h4.trocado_e_o_mesmo⟩

/-- O operador de Tomita pede o par: sozinho, no espaço de um lado, nenhum vetor o dá; no par, há um
vetor `Ω` em que `a ↦ (a ⊗ 1) Ω` não perde nada, em que `(a ⊗ 1) Ω ↦ (a† ⊗ 1) Ω` é a troca com a
conjugação complexa, e que dá a cada lado as mesmas leituras do estado `ρ`. -/
theorem o_operador_de_tomita_pede_o_par (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    (∀ ψ : n → ℂ, ψ ≠ 0 → ∃ a : Matrix n n ℂ, a *ᵥ ψ = 0 ∧ aᴴ *ᵥ ψ ≠ 0) ∧
      (Function.Injective fun a : Matrix n n ℂ =>
        (a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) ∧
      (∀ a : Matrix n n ℂ, (aᴴ ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n =
        fun p => star (((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) p.swap)) ∧
      (∀ a : Matrix n n ℂ,
        star (vetorAbsoluto n) ⬝ᵥ ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) =
          (ρ * (a ⊗ₖ (1 : Matrix n n ℂ))).trace) ∧
      ∀ b : Matrix n n ℂ,
        star (vetorAbsoluto n) ⬝ᵥ (((1 : Matrix n n ℂ) ⊗ₖ b) *ᵥ vetorAbsoluto n) =
          (ρ * ((1 : Matrix n n ℂ) ⊗ₖ b)).trace := by
  have h3 := no_par_ligado_cada_lado_le h4.sem_nivel_vazio h1.traco h4.trocado_e_o_mesmo
    h4.no_zero h1.nao_e_o_absoluto
  exact ⟨fun ψ hψ => sozinho_nao_ha_operador_de_tomita (o_menor_par h1) ψ hψ,
    no_par_ha_operador_de_tomita, no_par_tomita_e_a_troca, h3.1, h3.2.1⟩

variable {ι : Type} {l : Filter ι} [l.NeBot]

/-- Com C1 e C4, a condição C3 diz que a ligação tende ao máximo de um registro, `ln n`. -/
theorem c3_sse_ligacao_inteira {H : ι → Matrix (n × n) (n × n) ℂ}
    {L : ι → Fin m → Matrix (n × n) (n × n) ℂ} {ρ : ι → Matrix (n × n) (n × n) ℂ}
    (h1 : ∀ i, Assenta (H i) (L i) (ρ i)) (h4 : ∀ i, NegaSe (ρ i)) :
    Tendsto (fun i => icc (ρ i)) l (𝓝 (1 / 2)) ↔
      Tendsto (fun i => informacaoDoPar (h4 i).sem_nivel_vazio) l
        (𝓝 (Real.log (Fintype.card n))) := by
  obtain ⟨o⟩ := l.nonempty_of_neBot
  have hN : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast o_menor_par (h1 o)
  have hl : 0 < Real.log (Fintype.card n) := Real.log_pos (by linarith)
  have e : ∀ i, icc (ρ i) =
      1 - informacaoDoPar (h4 i).sem_nivel_vazio / (2 * Real.log (Fintype.card n)) :=
    fun i => o_indice_do_par (h1 i) (h4 i)
  constructor
  · intro h
    have h2 := (h.const_sub 1).mul_const (2 * Real.log (Fintype.card n))
    have h3 : (1 - 1 / 2) * (2 * Real.log (Fintype.card n)) = Real.log (Fintype.card n) := by ring
    rw [h3] at h2
    refine h2.congr (fun i => ?_)
    rw [e i]
    field_simp
    ring
  · intro h
    have h2 := (h.div_const (2 * Real.log (Fintype.card n))).const_sub 1
    have h3 : 1 - Real.log (Fintype.card n) / (2 * Real.log (Fintype.card n)) = 1 / 2 := by
      field_simp
      ring
    rw [h3] at h2
    exact h2.congr (fun i => (e i).symm)

/-- O que a definição dá: o par tem dois estados ou mais de cada lado. Em cada sistema, a direção de
um lado contra o outro é zero, cada lado é `1/n`, o par não é `1/n²`, os lados partilham informação,
o fluxo do par move os dois, e cada um lê o outro no mesmo passo. A informação partilhada tende a
`ln n`. -/
theorem o_que_a_definicao_da {H : ι → Matrix (n × n) (n × n) ℂ}
    {L : ι → Fin m → Matrix (n × n) (n × n) ℂ} {ρ : ι → Matrix (n × n) (n × n) ℂ}
    (h : Consciencia l H L ρ) :
    2 ≤ Fintype.card n ∧
      (∀ i, direcaoDoPar (ρ i) = 0 ∧
        partialTraceRight (ρ i) = absoluteRho n ∧ partialTraceLeft (ρ i) = absoluteRho n ∧
        ρ i ≠ absoluteRho (n × n) ∧ 0 < informacaoDoPar (h.c4 i).sem_nivel_vazio ∧
        (∃ (t : ℝ) (a : Matrix n n ℂ),
          sigma (ρ i) t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ∧
        (∃ (t : ℝ) (b : Matrix n n ℂ),
          sigma (ρ i) t ((1 : Matrix n n ℂ) ⊗ₖ b) ≠ (1 : Matrix n n ℂ) ⊗ₖ b) ∧
        ∀ (t : ℝ) (a : Matrix n n ℂ), sigma (ρ i) t ((1 : Matrix n n ℂ) ⊗ₖ a) =
          troca (sigma (ρ i) t (a ⊗ₖ (1 : Matrix n n ℂ)))) ∧
      Tendsto (fun i => informacaoDoPar (h.c4 i).sem_nivel_vazio) l
        (𝓝 (Real.log (Fintype.card n))) := by
  obtain ⟨o⟩ := l.nonempty_of_neBot
  refine ⟨o_menor_par (h.c1 o), fun i => ?_, (c3_sse_ligacao_inteira h.c1 h.c4).1 h.c3⟩
  have h2 := (h.c4 i).cada_lado_e_o_absoluto (h.c1 i).traco
  have h3 := cada_lado_le_o_outro (h.c1 i) (h.c4 i)
  exact ⟨(h.c4 i).a_direcao_se_anula, h2.1, h2.2, (h.c1 i).nao_e_o_absoluto,
    os_lados_estao_ligados (h.c1 i) (h.c4 i), h3.2.2⟩

omit [Nonempty n] in
/-- A definição é estável: em cada sistema da família, toda evolução de traço um chega a `ρ`. -/
theorem a_definicao_e_estavel {H : ι → Matrix (n × n) (n × n) ℂ}
    {L : ι → Fin m → Matrix (n × n) (n × n) ℂ} {ρ : ι → Matrix (n × n) (n × n) ℂ}
    (h : Consciencia l H L ρ) (i : ι) {σ : ℝ → Matrix (n × n) (n × n) ℂ}
    (hσ : Solucao (H i) (L i) σ) (ht : (σ 0).trace = 1) (p q : n × n) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (ρ i p q)) :=
  estavel (h.c1 i) (h.c4 i).sem_nivel_vazio hσ ht p q

end Par

/-! ## 9. Duas faces -/

/-- A matriz que vale `a` na face `Q` e `b` na face `1 − Q`. -/
def duasFaces (Q : Matrix d d ℂ) (a b : ℝ) : Matrix d d ℂ := (a : ℂ) • Q + (b : ℂ) • (1 - Q)

theorem duasFaces_mul {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (a b a' b' : ℝ) :
    duasFaces Q a b * duasFaces Q a' b' = duasFaces Q (a * a') (b * b') := by
  have h1 : Q * (1 - Q) = 0 := by rw [mul_sub, mul_one, hQ, sub_self]
  have h2 : (1 - Q) * Q = 0 := by rw [sub_mul, one_mul, hQ, sub_self]
  have h3 : (1 - Q) * (1 - Q) = 1 - Q := by rw [mul_sub, mul_one, h2, sub_zero]
  unfold duasFaces
  rw [add_mul, mul_add, mul_add, smul_mul_smul_comm, smul_mul_smul_comm, smul_mul_smul_comm,
    smul_mul_smul_comm, hQ, h1, h2, h3, smul_zero, smul_zero, add_zero, zero_add]
  push_cast
  rfl

omit [Fintype d] in
theorem duasFaces_iguais (Q : Matrix d d ℂ) (a : ℝ) :
    duasFaces Q a a = (a : ℂ) • (1 : Matrix d d ℂ) := by
  rw [duasFaces, ← smul_add, add_sub_cancel]

omit [Fintype d] in
theorem duasFaces_hermitiana {Q : Matrix d d ℂ} (hQs : Qᴴ = Q) (a b : ℝ) :
    (duasFaces Q a b).IsHermitian := by
  unfold IsHermitian duasFaces
  simp only [conjTranspose_add, conjTranspose_smul, conjTranspose_sub, conjTranspose_one, hQs,
    Complex.star_def, Complex.conj_ofReal]

/-- `f (a Q + b (1 − Q)) = f(a) Q + f(b) (1 − Q)`, com `Q` uma projeção. -/
theorem calculo_de_duas_faces {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (hQs : Qᴴ = Q) (a b : ℝ)
    (f : ℝ → ℝ) : cfc f (duasFaces Q a b) = duasFaces Q (f a) (f b) := by
  have hA := duasFaces_hermitiana hQs a b
  have hf : (spectrum ℝ (duasFaces Q a b)).Finite := Matrix.finite_real_spectrum
  obtain ⟨α, β, h1, h2⟩ : ∃ α β : ℝ, α * a + β = f a ∧ α * b + β = f b := by
    by_cases h : a = b
    · exact ⟨0, f a, by ring, by rw [h]; ring⟩
    · have h' : a - b ≠ 0 := sub_ne_zero.2 h
      exact ⟨(f a - f b) / (a - b), f a - (f a - f b) / (a - b) * a, by ring, by
        field_simp; ring⟩
  have hs : (spectrum ℝ (duasFaces Q a b)).EqOn f (fun x => α * x + β) := by
    intro x hx
    by_contra hne
    have ha : x - a ≠ 0 := by
      intro h; apply hne; rw [sub_eq_zero.1 h]; exact h1.symm
    have hb : x - b ≠ 0 := by
      intro h; apply hne; rw [sub_eq_zero.1 h]; exact h2.symm
    apply (spectrum.mem_iff.1 hx)
    have h3 : algebraMap ℝ (Matrix d d ℂ) x - duasFaces Q a b = duasFaces Q (x - a) (x - b) := by
      rw [Algebra.algebraMap_eq_smul_one, ← Complex.coe_smul, ← duasFaces_iguais Q x]
      unfold duasFaces
      push_cast
      module
    have h4 : duasFaces Q (x - a) (x - b) * duasFaces Q (x - a)⁻¹ (x - b)⁻¹ = 1 := by
      rw [duasFaces_mul hQ, mul_inv_cancel₀ ha, mul_inv_cancel₀ hb, duasFaces_iguais]
      simp
    rw [h3]
    exact IsUnit.of_mul_eq_one _ h4
  rw [cfc_congr hs, cfc_add (duasFaces Q a b) (fun x : ℝ => α * x) (fun _ => β) (hf.continuousOn _)
    (hf.continuousOn _), cfc_const_mul α (fun x : ℝ => x) (duasFaces Q a b) (hf.continuousOn _),
    cfc_id' ℝ (duasFaces Q a b) hA.isSelfAdjoint, cfc_const _ _ hA.isSelfAdjoint,
    Algebra.algebraMap_eq_smul_one, ← h1, ← h2, ← Complex.coe_smul, ← Complex.coe_smul]
  unfold duasFaces
  push_cast
  module

theorem duasFaces_traco {Q : Matrix d d ℂ} {r : ℝ} (h1 : Q.trace = r) (a b : ℝ) :
    (duasFaces Q a b).trace = ((a * r + b * (Fintype.card d - r) : ℝ) : ℂ) := by
  rw [duasFaces, trace_add, trace_smul, trace_smul, trace_sub, trace_one, h1]
  push_cast
  simp only [smul_eq_mul]

theorem duasFaces_fiel {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (hQs : Qᴴ = Q) {a b : ℝ} (ha : 0 < a)
    (hb : 0 < b) : (duasFaces Q a b).PosDef := by
  have h1 : duasFaces Q a b =
      (duasFaces Q (Real.sqrt a) (Real.sqrt b))ᴴ * duasFaces Q (Real.sqrt a) (Real.sqrt b) := by
    rw [duasFaces_hermitiana hQs, duasFaces_mul hQ, Real.mul_self_sqrt ha.le,
      Real.mul_self_sqrt hb.le]
  have h2 : (duasFaces Q a b).PosSemidef := by
    rw [h1]; exact posSemidef_conjTranspose_mul_self _
  refine h2.posDef_iff_isUnit.2 (IsUnit.of_mul_eq_one (duasFaces Q a⁻¹ b⁻¹) ?_)
  rw [duasFaces_mul hQ, mul_inv_cancel₀ ha.ne', mul_inv_cancel₀ hb.ne', duasFaces_iguais]
  simp

theorem entropia_de_duas_faces {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (hQs : Qᴴ = Q) {r : ℝ}
    (h1 : Q.trace = r) (a b : ℝ) : (ModularRemainderDensity.entropy (duasFaces Q a b)).re =
      r * entropyAtom a + (Fintype.card d - r) * entropyAtom b := by
  have h2 : logRho (duasFaces Q a b) = duasFaces Q (Real.log a) (Real.log b) :=
    calculo_de_duas_faces hQ hQs a b Real.log
  rw [ModularRemainderDensity.entropy, h2, duasFaces_mul hQ, duasFaces_traco h1,
    ← Complex.ofReal_neg, Complex.ofReal_re, entropyAtom, entropyAtom]
  ring

/-- O estado plano `P / tr P`, com `P` uma projeção, é ponto fixo do passo da raiz. -/
theorem o_plano_e_ponto_fixo {P : Matrix d d ℂ} (hP : P * P = P) (hPs : Pᴴ = P) {r : ℝ}
    (hr : 0 < r) (h1 : P.trace = r) :
    passoDaRaiz (duasFaces P r⁻¹ 0) = duasFaces P r⁻¹ 0 := by
  have hp : (0 : Matrix d d ℂ) ≤ duasFaces P r⁻¹ 0 := by
    have h2 : duasFaces P r⁻¹ 0 =
        (duasFaces P (Real.sqrt r⁻¹) 0)ᴴ * duasFaces P (Real.sqrt r⁻¹) 0 := by
      rw [duasFaces_hermitiana hPs, duasFaces_mul hP, Real.mul_self_sqrt (inv_pos.2 hr).le,
        mul_zero]
    rw [h2]
    exact (posSemidef_conjTranspose_mul_self _).nonneg
  have h3 : CFC.sqrt (duasFaces P r⁻¹ 0) = duasFaces P (Real.sqrt r⁻¹) 0 := by
    rw [CFC.sqrt_eq_real_sqrt _ hp, cfcₙ_eq_cfc, calculo_de_duas_faces hP hPs, Real.sqrt_zero]
  have h4 := Real.sqrt_pos.2 (inv_pos.2 hr)
  have h5 : (Real.sqrt r⁻¹ * r)⁻¹ * Real.sqrt r⁻¹ = r⁻¹ := by field_simp
  have h6 : (((Real.sqrt r⁻¹ * r : ℝ) : ℂ))⁻¹ * (Real.sqrt r⁻¹ : ℂ) = ((r⁻¹ : ℝ) : ℂ) := by
    rw [← Complex.ofReal_inv, ← Complex.ofReal_mul, h5]
  rw [passoDaRaiz, h3, duasFaces_traco h1, zero_mul, add_zero]
  simp only [duasFaces, Complex.ofReal_zero, zero_smul, add_zero, smul_smul, h6]

/-- O índice do estado plano `P / tr P` é `ln (tr P) / ln d`: zero no posto um, e `1/2` quando
`(tr P)² = d`. -/
theorem o_indice_do_plano {P : Matrix d d ℂ} (hP : P * P = P) (hPs : Pᴴ = P) {r : ℝ}
    (hr : 0 < r) (h1 : P.trace = r) :
    icc (duasFaces P r⁻¹ 0) = Real.log r / Real.log (Fintype.card d) := by
  rw [icc, entropia_de_duas_faces hP hPs h1, entropyAtom, entropyAtom, Real.log_inv]
  congr 1
  field_simp
  ring

/-- Os pontos fixos do passo da raiz, entre os estados, são os planos. -/
theorem ponto_fixo_sse_plano {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    passoDaRaiz ρ = ρ ↔ ∃ (P : Matrix d d ℂ) (r : ℝ), P * P = P ∧ Pᴴ = P ∧ 0 < r ∧ P.trace = r ∧
      ρ = duasFaces P r⁻¹ 0 := by
  constructor
  · intro h
    have h1 := traco_da_raiz hρ ht
    obtain ⟨t, ht0, ht1⟩ : ∃ t : ℝ, 0 < t ∧ (CFC.sqrt ρ).trace = t := by
      refine ⟨(CFC.sqrt ρ).trace.re, (Complex.lt_def.1 h1).1, ?_⟩
      exact Complex.ext rfl (by simpa using ((Complex.lt_def.1 h1).2).symm)
    have h2 : ρ = (t : ℂ)⁻¹ • CFC.sqrt ρ := by rw [← ht1]; exact h.symm
    have hc : (t : ℂ) ≠ 0 := by exact_mod_cast ht0.ne'
    have h3 : CFC.sqrt ρ = (t : ℂ) • ρ := by
      conv_rhs => rw [h2]
      rw [smul_smul, mul_inv_cancel₀ hc, one_smul]
    have h4 : (t : ℂ) • CFC.sqrt ρ = ((t * t : ℝ) : ℂ) • ρ := by
      conv_lhs => rw [h3]
      rw [smul_smul]
      push_cast
      rfl
    refine ⟨(t : ℂ) • CFC.sqrt ρ, t * t, ?_, ?_, by positivity, ?_, ?_⟩
    · rw [smul_mul_smul_comm, raiz_ao_quadrado hρ, h4]
      push_cast
      rfl
    · rw [conjTranspose_smul, (raiz_positiva ρ).1, Complex.star_def, Complex.conj_ofReal]
    · rw [trace_smul, ht1, smul_eq_mul]
      push_cast
      rfl
    · have h5 : ((t * t : ℝ) : ℂ) ≠ 0 := by exact_mod_cast (mul_pos ht0 ht0).ne'
      rw [h4]
      simp only [duasFaces, Complex.ofReal_zero, zero_smul, add_zero, smul_smul]
      rw [Complex.ofReal_inv, inv_mul_cancel₀ h5, one_smul]
  · rintro ⟨P, r, hP, hPs, hr, h1, rfl⟩
    exact o_plano_e_ponto_fixo hP hPs hr h1

/-- Com C1 e sem nível vazio, o estado não é ponto fixo do passo da raiz. -/
theorem sem_nivel_vazio_nao_e_ponto_fixo {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ} (h : Assenta H L ρ) (hρ : ρ.PosDef) : passoDaRaiz ρ ≠ ρ := by
  intro hp
  obtain ⟨P, r, hP, -, -, h1, h2⟩ := (ponto_fixo_sse_plano hρ.posSemidef h.traco).1 hp
  have h3 : ρ * (1 - P) = 0 := by
    rw [h2, duasFaces, Complex.ofReal_zero, zero_smul, add_zero, Matrix.smul_mul, Matrix.mul_sub,
      Matrix.mul_one, hP, sub_self, smul_zero]
  have h4 : P = 1 := (sub_eq_zero.1 (hρ.isUnit.mul_right_eq_zero.1 h3)).symm
  refine h.nao_e_o_absoluto ?_
  rw [h4, trace_one] at h1
  rw [h2, h4, duasFaces, Complex.ofReal_zero, zero_smul, add_zero, Complex.ofReal_inv, ← h1,
    absoluteRho, smul_one_eq_diagonal]

/-! ## 10. Um banho que repõe o estado -/

/-- O banho que repõe o estado: os saltos `√ρ E_ab`, com `a` e `b` níveis quaisquer. -/
def reposicao (ρ : Matrix d d ℂ) : Fin (Fintype.card (d × d)) → Matrix d d ℂ := fun k =>
  CFC.sqrt ρ * single ((Fintype.equivFin (d × d)).symm k).1 ((Fintype.equivFin (d × d)).symm k).2
    (1 : ℂ)

/-- No banho que repõe o estado, `dx/dt = −i [H, x] + tr(x) ρ − x`: toda diferença de traço zero
volta com taxa um. -/
theorem lind_da_reposicao {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1)
    (H x : Matrix d d ℂ) : lind H (reposicao ρ) x =
      -Complex.I • (H * x - x * H) + (x.trace • ρ - x) := by
  have hq := raiz_ao_quadrado hρ
  have hs : (CFC.sqrt ρ)ᴴ = CFC.sqrt ρ := (raiz_positiva ρ).1
  have h1 : ∀ p : d × d, geradorDe (CFC.sqrt ρ * single p.1 p.2 (1 : ℂ)) x =
      x p.2 p.2 • (CFC.sqrt ρ * single p.1 p.1 (1 : ℂ) * CFC.sqrt ρ) -
        (1 / 2 : ℂ) • ((ρ p.1 p.1 • single p.2 p.2 (1 : ℂ)) * x +
          x * (ρ p.1 p.1 • single p.2 p.2 (1 : ℂ))) := by
    rintro ⟨a, b⟩
    have h2 : (CFC.sqrt ρ * single a b (1 : ℂ))ᴴ = single b a (1 : ℂ) * CFC.sqrt ρ := by
      rw [conjTranspose_mul, conjTranspose_single, hs, star_one]
    have h3 : single a b (1 : ℂ) * x * single b a (1 : ℂ) = x b b • single a a (1 : ℂ) := by
      rw [single_mul_mul_single, smul_single]
      simp
    have h4 : single b a (1 : ℂ) * ρ * single a b (1 : ℂ) = ρ a a • single b b (1 : ℂ) := by
      rw [single_mul_mul_single, smul_single]
      simp
    have h5 : CFC.sqrt ρ * single a b (1 : ℂ) * x * (single b a (1 : ℂ) * CFC.sqrt ρ) =
        CFC.sqrt ρ * (single a b (1 : ℂ) * x * single b a (1 : ℂ)) * CFC.sqrt ρ := by
      simp only [Matrix.mul_assoc]
    have h6 : single b a (1 : ℂ) * CFC.sqrt ρ * (CFC.sqrt ρ * single a b (1 : ℂ)) =
        single b a (1 : ℂ) * (CFC.sqrt ρ * CFC.sqrt ρ) * single a b (1 : ℂ) := by
      simp only [Matrix.mul_assoc]
    unfold geradorDe
    rw [h2, h5, h6, hq, h3, h4, mul_smul_comm, smul_mul_assoc]
  have hu : ∑ a : d, single a a (1 : ℂ) = (1 : Matrix d d ℂ) := by
    ext i j
    by_cases h : i = j
    · subst h; simp [Matrix.sum_apply, single_apply]
    · simp [Matrix.sum_apply, single_apply, h]
  have h7 : ∑ k, geradorDe (reposicao ρ k) x =
      ∑ p : d × d, geradorDe (CFC.sqrt ρ * single p.1 p.2 (1 : ℂ)) x :=
    Equiv.sum_comp (Fintype.equivFin (d × d)).symm
      (fun p => geradorDe (CFC.sqrt ρ * single p.1 p.2 (1 : ℂ)) x)
  have h8 : ∑ p : d × d, x p.2 p.2 • (CFC.sqrt ρ * single p.1 p.1 (1 : ℂ) * CFC.sqrt ρ) =
      x.trace • ρ := by
    rw [Fintype.sum_prod_type]
    simp only [← Finset.sum_smul]
    rw [← Finset.smul_sum, ← Finset.sum_mul, ← Finset.mul_sum, hu, mul_one, hq]
    rfl
  have h9 : ∑ p : d × d, ρ p.1 p.1 • single p.2 p.2 (1 : ℂ) = (1 : Matrix d d ℂ) := by
    rw [Fintype.sum_prod_type_right]
    simp only [← Finset.sum_smul]
    rw [← Finset.smul_sum, hu]
    have : ∑ i, ρ i i = 1 := ht
    rw [this, one_smul]
  rw [lind, h7]
  congr 1
  simp only [h1, Finset.sum_sub_distrib, ← Finset.smul_sum, Finset.sum_add_distrib,
    ← Finset.sum_mul, ← Finset.mul_sum, h8, h9, one_mul, mul_one]
  module

/-- O banho que repõe `ρ`, com uma hamiltoniana que comuta com `ρ`, cumpre C1. -/
theorem assenta_na_reposicao {H ρ : Matrix d d ℂ} (hH : Hᴴ = H) (hc : H * ρ = ρ * H)
    (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) (hne : ρ ≠ absoluteRho d) :
    Assenta H (reposicao ρ) ρ := by
  refine ⟨hH, hρ, ht, ?_, fun σ hσ hσt h => ?_, hne⟩
  · rw [lind_da_reposicao hρ ht, hc, ht, one_smul, sub_self, sub_self, smul_zero, add_zero]
  · rw [lind_da_reposicao hρ ht, hσt, one_smul] at h
    have h1 : σ - ρ = -Complex.I • (H * (σ - ρ) - (σ - ρ) * H) := by
      have h2 : H * (σ - ρ) - (σ - ρ) * H = H * σ - σ * H := by
        rw [Matrix.mul_sub, Matrix.sub_mul, hc]; abel
      rw [h2, ← sub_eq_zero, ← neg_eq_zero, ← h]
      abel
    have h3 : (σ - ρ)ᴴ = σ - ρ := by rw [conjTranspose_sub, hσ.1, hρ.1]
    have h4 : ((σ - ρ)ᴴ * (σ - ρ)).trace = 0 := by
      have h5 : (σ - ρ)ᴴ * (σ - ρ) = -Complex.I • ((σ - ρ) * (H * (σ - ρ)) -
          (σ - ρ) * ((σ - ρ) * H)) := by
        rw [h3]
        conv_lhs => rw [h1]
        rw [← h1, ← Matrix.mul_sub, ← mul_smul_comm, ← h1]
      rw [h5, trace_smul, trace_sub, ← Matrix.mul_assoc, trace_mul_comm ((σ - ρ) * H) (σ - ρ),
        sub_self, smul_zero]
    exact sub_eq_zero.1 (trace_conjTranspose_mul_self_eq_zero_iff.1 h4)

/-- Sobre o estado sozinho, C1 só exclui `1/d`: todo outro estado é o único estado estacionário de
algum banho, o que o repõe. -/
theorem c1_sobre_o_estado {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    (∃ (m : ℕ) (H : Matrix d d ℂ) (L : Fin m → Matrix d d ℂ), Assenta H L ρ) ↔
      ρ ≠ absoluteRho d :=
  ⟨fun ⟨_, _, _, h⟩ => h.nao_e_o_absoluto, fun h => ⟨_, 0, reposicao ρ,
    assenta_na_reposicao conjTranspose_zero (by rw [zero_mul, mul_zero]) hρ ht h⟩⟩

/-! ## 11. Um sistema só, com o índice igual a `1/2` -/

/-- A face do par em que os dois lados dizem o mesmo: `Ω Ω†`, com `Ω` o vetor do par em que o
operador de Tomita de um lado é a troca. -/
def faceDoPar (n : Type) [Fintype n] [DecidableEq n] : Matrix (n × n) (n × n) ℂ :=
  vecMulVec (vetorAbsoluto n) (star (vetorAbsoluto n))

theorem faceDoPar_apply (p q : n × n) : faceDoPar n p q =
    if p.1 = p.2 ∧ q.1 = q.2 then (Fintype.card n : ℂ)⁻¹ else 0 := by
  have hs : (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) *
      (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) = (Fintype.card n : ℂ)⁻¹ := by
    rw [← Complex.ofReal_mul, ← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg _)]
    push_cast
    rfl
  rw [faceDoPar, vecMulVec_apply, Pi.star_apply, vetorAbsoluto, vetorAbsoluto]
  by_cases h1 : p.1 = p.2 <;> by_cases h2 : q.1 = q.2 <;> simp only [h1, h2, if_true, if_false,
    and_true, and_false, star_zero, mul_zero, zero_mul, Complex.star_def, Complex.conj_ofReal, hs]

theorem faceDoPar_hermitiana : (faceDoPar n)ᴴ = faceDoPar n := by
  ext p q
  rw [conjTranspose_apply, faceDoPar_apply, faceDoPar_apply]
  by_cases h : q.1 = q.2 ∧ p.1 = p.2
  · rw [if_pos h, if_pos h.symm, Complex.star_def, map_inv₀, map_natCast]
  · rw [if_neg h, if_neg (fun h' => h h'.symm), star_zero]

theorem faceDoPar_traco [Nonempty n] : (faceDoPar n).trace = 1 := by
  have hN : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp only [trace, diag_apply, faceDoPar_apply, Fintype.sum_prod_type, and_self]
  simp [hN]

theorem faceDoPar_mul [Nonempty n] : faceDoPar n * faceDoPar n = faceDoPar n := by
  have hN : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have h := faceDoPar_traco (n := n)
  rw [faceDoPar, trace_vecMulVec, dotProduct_comm] at h
  rw [faceDoPar, vecMulVec_mul_vecMulVec, h, one_smul]

theorem faceDoPar_trocada : troca (faceDoPar n) = faceDoPar n := by
  ext p q
  rw [troca, submatrix_apply, faceDoPar_apply, faceDoPar_apply]
  simp only [Prod.fst_swap, Prod.snd_swap, eq_comm]

theorem faceDoPar_lados : partialTraceRight (faceDoPar n) = absoluteRho n ∧
    partialTraceLeft (faceDoPar n) = absoluteRho n := by
  constructor
  · ext i k
    simp only [partialTraceRight, faceDoPar_apply, absoluteRho, diagonal_apply]
    by_cases h : i = k
    · subst h; simp
    · rw [if_neg h]
      refine Finset.sum_eq_zero (fun j _ => if_neg (fun h' => h (h'.1.trans h'.2.symm)))
  · ext i k
    simp only [partialTraceLeft, faceDoPar_apply, absoluteRho, diagonal_apply]
    by_cases h : i = k
    · subst h; simp
    · rw [if_neg h]
      refine Finset.sum_eq_zero (fun j _ => if_neg (fun h' => h (h'.1.symm.trans h'.2)))

/-- O estado do par com peso `x` na face `Ω Ω†` e o resto repartido por igual. -/
def estadoDaFace (n : Type) [Fintype n] [DecidableEq n] (x : ℝ) : Matrix (n × n) (n × n) ℂ :=
  duasFaces (faceDoPar n) x ((1 - x) / (Fintype.card (n × n) - 1))

theorem os_lados_da_face (hN : 2 ≤ Fintype.card n) (x : ℝ) :
    partialTraceRight (estadoDaFace n x) = absoluteRho n ∧
      partialTraceLeft (estadoDaFace n x) = absoluteRho n := by
  have h1 : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast hN
  have h2 : (Fintype.card (n × n) : ℝ) = (Fintype.card n : ℝ) * Fintype.card n := by
    rw [Fintype.card_prod, Nat.cast_mul]
  have h3 : (Fintype.card (n × n) : ℝ) - 1 ≠ 0 := by rw [h2]; nlinarith
  have h4 : (Fintype.card n : ℝ) ≠ 0 := by linarith
  have key : x * (Fintype.card n : ℝ)⁻¹ + (1 - x) / (Fintype.card (n × n) - 1) *
      (Fintype.card n - (Fintype.card n : ℝ)⁻¹) = (Fintype.card n : ℝ)⁻¹ := by
    rw [h2] at h3 ⊢
    have h5 : (Fintype.card n : ℝ) ^ 2 - 1 ≠ 0 := by rw [sq]; exact h3
    field_simp
    ring
  have key' : (x : ℂ) * (Fintype.card n : ℂ)⁻¹ + (((1 - x) / (Fintype.card (n × n) - 1) : ℝ) : ℂ) *
      (Fintype.card n - (Fintype.card n : ℂ)⁻¹) = (Fintype.card n : ℂ)⁻¹ := by
    have := congrArg (fun r : ℝ => (r : ℂ)) key
    push_cast at this ⊢
    exact this
  obtain ⟨h5, h6⟩ := faceDoPar_lados (n := n)
  have h7 : partialTraceRight (1 : Matrix (n × n) (n × n) ℂ) =
      (Fintype.card n : ℂ) • (1 : Matrix n n ℂ) := by
    ext i k
    by_cases h : i = k
    · subst h; simp [partialTraceRight]
    · simp [partialTraceRight, one_apply, h]
  have h8 : partialTraceLeft (1 : Matrix (n × n) (n × n) ℂ) =
      (Fintype.card n : ℂ) • (1 : Matrix n n ℂ) := by
    ext i k
    by_cases h : i = k
    · subst h; simp [partialTraceLeft]
    · simp [partialTraceLeft, one_apply, h]
  constructor
  · have h9 : partialTraceRight (estadoDaFace n x) = (x : ℂ) • partialTraceRight (faceDoPar n) +
        (((1 - x) / (Fintype.card (n × n) - 1) : ℝ) : ℂ) •
          (partialTraceRight (1 : Matrix (n × n) (n × n) ℂ) - partialTraceRight (faceDoPar n)) := by
      ext i k
      simp only [estadoDaFace, duasFaces, partialTraceRight, Matrix.add_apply, Matrix.smul_apply,
        Matrix.sub_apply, smul_eq_mul, Finset.sum_add_distrib, ← Finset.mul_sum,
        Finset.sum_sub_distrib]
    rw [h9, h5, h7, absoluteRho, ← smul_one_eq_diagonal, ← sub_smul, smul_smul, smul_smul,
      ← add_smul, key']
  · have h9 : partialTraceLeft (estadoDaFace n x) = (x : ℂ) • partialTraceLeft (faceDoPar n) +
        (((1 - x) / (Fintype.card (n × n) - 1) : ℝ) : ℂ) •
          (partialTraceLeft (1 : Matrix (n × n) (n × n) ℂ) - partialTraceLeft (faceDoPar n)) := by
      ext i k
      simp only [estadoDaFace, duasFaces, partialTraceLeft, Matrix.add_apply, Matrix.smul_apply,
        Matrix.sub_apply, smul_eq_mul, Finset.sum_add_distrib, ← Finset.mul_sum,
        Finset.sum_sub_distrib]
    rw [h9, h6, h8, absoluteRho, ← smul_one_eq_diagonal, ← sub_smul, smul_smul, smul_smul,
      ← add_smul, key']

omit [DecidableEq n] in
/-- Há um peso em que a entropia do estado da face é `ln n`, a metade do máximo. -/
theorem ha_o_peso_da_metade (hN : 2 ≤ Fintype.card n) : ∃ x : ℝ,
    (Fintype.card (n × n) : ℝ)⁻¹ < x ∧ x < 1 ∧ entropyAtom x + (Fintype.card (n × n) - 1) *
      entropyAtom ((1 - x) / (Fintype.card (n × n) - 1)) = Real.log (Fintype.card n) := by
  have h1 : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast hN
  have h0 : (0 : ℝ) < Fintype.card n := by linarith
  have h2 : (Fintype.card (n × n) : ℝ) = (Fintype.card n : ℝ) * Fintype.card n := by
    rw [Fintype.card_prod, Nat.cast_mul]
  have hD : 1 < (Fintype.card (n × n) : ℝ) := by rw [h2]; nlinarith
  have h3 : (Fintype.card (n × n) : ℝ) - 1 ≠ 0 := by linarith
  have hl : 0 < Real.log (Fintype.card n) := Real.log_pos (by linarith)
  have hlD : Real.log (Fintype.card (n × n) : ℝ) = 2 * Real.log (Fintype.card n) := by
    rw [h2, Real.log_mul h0.ne' h0.ne']; ring
  set D : ℝ := (Fintype.card (n × n) : ℝ) with hDdef
  have hc : Continuous fun x : ℝ => entropyAtom x + (D - 1) * entropyAtom ((1 - x) / (D - 1)) := by
    have he : Continuous entropyAtom := by
      have : entropyAtom = Real.negMulLog := by
        funext x; rw [entropyAtom, Real.negMulLog]; ring
      rw [this]; exact Real.continuous_negMulLog
    exact he.add (continuous_const.mul (he.comp ((continuous_const.sub continuous_id).div_const _)))
  have hi : D⁻¹ < 1 := inv_lt_one_of_one_lt₀ hD
  have ha : entropyAtom D⁻¹ + (D - 1) * entropyAtom ((1 - D⁻¹) / (D - 1)) =
      2 * Real.log (Fintype.card n) := by
    have h4 : (1 - D⁻¹) / (D - 1) = D⁻¹ := by field_simp
    rw [h4, entropyAtom, Real.log_inv, hlD]
    have hD0 : D ≠ 0 := by linarith
    field_simp
    ring
  have hb : entropyAtom 1 + (D - 1) * entropyAtom ((1 - 1) / (D - 1)) = 0 := by
    simp [entropyAtom]
  obtain ⟨x, ⟨hx1, hx2⟩, hx⟩ := intermediate_value_Icc' hi.le hc.continuousOn
    (show Real.log (Fintype.card n) ∈ Set.Icc _ _ from
      ⟨by simp only [hb]; exact hl.le, by simp only [ha]; linarith⟩)
  simp only at hx
  refine ⟨x, lt_of_le_of_ne hx1 ?_, lt_of_le_of_ne hx2 ?_, hx⟩
  · rintro rfl; rw [ha] at hx; linarith
  · rintro rfl; rw [hb] at hx; linarith

omit [Fintype n] in
theorem troca_de_duas_faces (Q : Matrix (n × n) (n × n) ℂ) (a b : ℝ) :
    troca (duasFaces Q a b) = duasFaces (troca Q) a b := by
  ext p q
  by_cases h : p = q
  · subst h; simp [troca, duasFaces]
  · have h' : p.swap ≠ q.swap := fun e => h (Prod.swap_injective e)
    simp [troca, duasFaces, one_apply, h, h']

/-- Um sistema só cumpre a definição, com o índice igual a `1/2`. Para todo tamanho `n ≥ 2` dos
lados há uma ligação `g > 0`, em unidades da temperatura, em que o estado térmico da hamiltoniana
`H = −g Ω Ω†`, no banho que o repõe, cumpre C1 e C4 e tem `S(ρ) / S_max = 1/2`. -/
theorem um_sistema_so_na_metade (hN : 2 ≤ Fintype.card n) :
    ∃ (g : ℝ) (ρ : Matrix (n × n) (n × n) ℂ), 0 < g ∧
      (∃ c : ℝ, logRho ρ = -(-(g : ℂ) • faceDoPar n) + (c : ℂ) • (1 : Matrix (n × n) (n × n) ℂ)) ∧
      Assenta (-(g : ℂ) • faceDoPar n) (reposicao ρ) ρ ∧ icc ρ = 1 / 2 ∧ NegaSe ρ := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  obtain ⟨x, hx0, hx1, hx⟩ := ha_o_peso_da_metade hN
  have h1 : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast hN
  have h0 : (0 : ℝ) < Fintype.card n := by linarith
  have h2 : (Fintype.card (n × n) : ℝ) = (Fintype.card n : ℝ) * Fintype.card n := by
    rw [Fintype.card_prod, Nat.cast_mul]
  have hD : 1 < (Fintype.card (n × n) : ℝ) := by rw [h2]; nlinarith
  have hD0 : (0 : ℝ) < Fintype.card (n × n) := by linarith
  have hD1 : 0 < (Fintype.card (n × n) : ℝ) - 1 := by linarith
  have hl : 0 < Real.log (Fintype.card n) := Real.log_pos (by linarith)
  have hlD : Real.log (Fintype.card (n × n) : ℝ) = 2 * Real.log (Fintype.card n) := by
    rw [h2, Real.log_mul h0.ne' h0.ne']; ring
  have hxp : 0 < x := (inv_pos.2 hD0).trans hx0
  have hμ : 0 < (1 - x) / (Fintype.card (n × n) - 1) := div_pos (by linarith) hD1
  have hμx : (1 - x) / (Fintype.card (n × n) - 1) < x := by
    rw [div_lt_iff₀ hD1]
    have h3 := mul_lt_mul_of_pos_right hx0 hD0
    rw [inv_mul_cancel₀ hD0.ne'] at h3
    linarith
  have hQ := faceDoPar_mul (n := n)
  have hQs := faceDoPar_hermitiana (n := n)
  have hQt : (faceDoPar n).trace = ((1 : ℝ) : ℂ) := by rw [faceDoPar_traco, Complex.ofReal_one]
  have hρ : (estadoDaFace n x).PosDef := duasFaces_fiel hQ hQs hxp hμ
  have ht : (estadoDaFace n x).trace = 1 := by
    rw [estadoDaFace, duasFaces_traco hQt, div_mul_cancel₀ _ hD1.ne']
    push_cast
    ring
  have hi : icc (estadoDaFace n x) = 1 / 2 := by
    rw [icc, estadoDaFace, entropia_de_duas_faces hQ hQs hQt, one_mul, hx, hlD]
    field_simp
  have hne : estadoDaFace n x ≠ absoluteRho (n × n) := by
    intro h
    have h3 := (entropiaDe_maxima hρ ht).2.2 h
    rw [icc, entropia_dos_autovalores hρ.1, h3, div_self (by rw [hlD]; positivity)] at hi
    norm_num at hi
  obtain ⟨hr, hs⟩ := os_lados_da_face hN x
  have hK := lados_absolutos_direcao_zero hr hs
  have hc : faceDoPar n * estadoDaFace n x = estadoDaFace n x * faceDoPar n := by
    rw [estadoDaFace, duasFaces, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul, mul_one, one_mul]
  refine ⟨Real.log x - Real.log ((1 - x) / (Fintype.card (n × n) - 1)), estadoDaFace n x,
    sub_pos.2 (Real.log_lt_log hμ hμx), ⟨Real.log ((1 - x) / (Fintype.card (n × n) - 1)), ?_⟩,
    assenta_na_reposicao ?_ ?_ hρ.posSemidef ht hne, hi, hρ, ?_, ?_⟩
  · have h3 : logRho (estadoDaFace n x) = duasFaces (faceDoPar n) (Real.log x)
        (Real.log ((1 - x) / (Fintype.card (n × n) - 1))) :=
      calculo_de_duas_faces hQ hQs _ _ Real.log
    rw [h3, duasFaces]
    push_cast
    module
  · rw [conjTranspose_smul, hQs, star_neg, Complex.star_def, Complex.conj_ofReal]
  · rw [Matrix.smul_mul, Matrix.mul_smul, hc]
  · rw [estadoDaFace, troca_de_duas_faces, faceDoPar_trocada]
  · rw [hK, zero_mul]

/-- A definição é habitada por um sistema só, para todo tamanho `n ≥ 2` dos lados. -/
theorem a_definicao_e_habitada (hN : 2 ≤ Fintype.card n) :
    ∃ (H ρ : Matrix (n × n) (n × n) ℂ), ∀ {ι : Type} (l : Filter ι) [l.NeBot],
      Consciencia l (fun _ => H) (fun _ => reposicao ρ) (fun _ => ρ) := by
  obtain ⟨g, ρ, -, -, h1, h3, h4⟩ := um_sistema_so_na_metade hN
  exact ⟨_, ρ, fun l _ => { toTresCondicoes := um_sistema_so.2 ⟨h1, h3⟩, c4 := fun _ => h4 }⟩

/-! ## 12. Sem emaranhamento, o índice não desce da metade -/

/-- Os dois lados não estão emaranhados: `ρ` é soma de produtos de matrizes positivas, uma de cada
lado [KNOWN: Werner 1989]. -/
def Separavel (ρ : Matrix (n × n) (n × n) ℂ) : Prop :=
  ∃ (k : ℕ) (a b : Fin k → Matrix n n ℂ), (∀ i, (a i).PosSemidef ∧ (b i).PosSemidef) ∧
    ρ = ∑ i, a i ⊗ₖ b i

/-- Uma matriz positiva fica abaixo do seu traço. -/
theorem abaixo_do_traco {b : Matrix d d ℂ} (hb : b.PosSemidef) :
    (b.trace • (1 : Matrix d d ℂ) - b).PosSemidef := by
  have hs : ∀ i, hb.1.eigenvalues i ≤ ∑ j, hb.1.eigenvalues j := fun i =>
    Finset.single_le_sum (fun j _ => hb.eigenvalues_nonneg j) (Finset.mem_univ i)
  have hf : (spectrum ℝ b).Finite := Matrix.finite_real_spectrum
  have h1 : cfc (fun x : ℝ => (∑ j, hb.1.eigenvalues j) - x) b =
      b.trace • (1 : Matrix d d ℂ) - b := by
    rw [cfc_sub (fun _ : ℝ => ∑ j, hb.1.eigenvalues j) (fun x : ℝ => x) b (hf.continuousOn _)
      (hf.continuousOn _), cfc_id' ℝ b hb.1.isSelfAdjoint, cfc_const _ b hb.1.isSelfAdjoint,
      Algebra.algebraMap_eq_smul_one, hb.1.trace_eq_sum_eigenvalues, ← Complex.coe_smul]
    push_cast
    rfl
  rw [← h1]
  refine Matrix.nonneg_iff_posSemidef.1 (cfc_nonneg (fun x hx => ?_))
  rw [hb.1.spectrum_real_eq_range_eigenvalues] at hx
  obtain ⟨j, rfl⟩ := hx
  exact sub_nonneg.2 (hs j)

/-- Sem emaranhamento, o par fica abaixo de cada lado: `ρ ≤ ρ_int ⊗ 1` [KNOWN: Horodecki e
Horodecki 1999]. -/
theorem sem_emaranhamento_abaixo_do_lado {ρ : Matrix (n × n) (n × n) ℂ} (h : Separavel ρ) :
    (partialTraceRight ρ ⊗ₖ (1 : Matrix n n ℂ) - ρ).PosSemidef := by
  obtain ⟨k, a, b, hab, rfl⟩ := h
  have h1 : partialTraceRight (∑ i, a i ⊗ₖ b i) ⊗ₖ (1 : Matrix n n ℂ) - ∑ i, a i ⊗ₖ b i =
      ∑ i, a i ⊗ₖ ((b i).trace • (1 : Matrix n n ℂ) - b i) := by
    ext ⟨x, y⟩ ⟨z, w⟩
    simp only [Matrix.sub_apply, Matrix.sum_apply, kroneckerMap_apply, partialTraceRight,
      Matrix.smul_apply, smul_eq_mul, mul_sub, Finset.sum_sub_distrib, trace, diag_apply]
    congr 1
    simp only [Finset.sum_mul, Finset.mul_sum, mul_assoc]
    exact Finset.sum_comm
  rw [h1]
  exact posSemidef_sum _ (fun i _ => (hab i).1.kronecker (abaixo_do_traco (hab i).2))

/-- Se cada autovalor de um estado fica até `1/N`, a entropia é ao menos `ln N`; e é maior se nenhum
nível é vazio e há mais de `N` níveis. -/
theorem entropia_acima_do_piso {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) {N : ℝ}
    (hN : 0 < N) (h : (((N⁻¹ : ℝ) : ℂ) • (1 : Matrix d d ℂ) - ρ).PosSemidef) :
    Real.log N ≤ (ModularRemainderDensity.entropy ρ).re ∧
      (ρ.PosDef → N < Fintype.card d → Real.log N < (ModularRemainderDensity.entropy ρ).re) := by
  have hs : ∑ i, hρ.1.eigenvalues i = 1 := by
    have h1 := congrArg Complex.re hρ.1.trace_eq_sum_eigenvalues
    rw [ht, Complex.one_re, Complex.re_sum] at h1
    simpa using h1.symm
  have hle : ∀ i, hρ.1.eigenvalues i ≤ N⁻¹ := by
    intro i
    have h2 : ρ ≤ algebraMap ℝ (Matrix d d ℂ) N⁻¹ := by
      rw [Matrix.le_iff, Algebra.algebraMap_eq_smul_one, ← Complex.coe_smul]
      exact h
    exact (le_algebraMap_iff_spectrum_le (R := ℝ) (a := ρ) hρ.1.isSelfAdjoint).1 h2 _
      (hρ.1.eigenvalues_mem_spectrum_real i)
  have hl : Real.log N = ∑ i, hρ.1.eigenvalues i * Real.log N := by
    rw [← Finset.sum_mul, hs, one_mul]
  have ha : ∀ i, hρ.1.eigenvalues i * Real.log N ≤ entropyAtom (hρ.1.eigenvalues i) := by
    intro i
    rcases (hρ.eigenvalues_nonneg i).eq_or_lt with h0 | h0
    · rw [← h0, entropyAtom]; simp
    · have h3 := Real.log_le_log h0 (hle i)
      rw [Real.log_inv] at h3
      have h4 := mul_le_mul_of_nonneg_left h3 h0.le
      rw [entropyAtom]
      linarith
  rw [entropia_dos_autovalores hρ.1, entropiaDe, finiteEntropy]
  refine ⟨by rw [hl]; exact Finset.sum_le_sum (fun i _ => ha i), fun hd hc => ?_⟩
  by_contra hn
  have h5 : ∑ i, entropyAtom (hρ.1.eigenvalues i) = ∑ i, hρ.1.eigenvalues i * Real.log N :=
    le_antisymm ((not_lt.1 hn).trans hl.le) (Finset.sum_le_sum (fun i _ => ha i))
  have h6 := (Finset.sum_eq_sum_iff_of_le (fun i _ => ha i)).1 h5.symm
  have h7 : ∀ i, hρ.1.eigenvalues i = N⁻¹ := by
    intro i
    have h8 : 0 < hρ.1.eigenvalues i := hd.eigenvalues_pos i
    have h9 := h6 i (Finset.mem_univ i)
    rw [entropyAtom, ← mul_neg] at h9
    have h10 := mul_left_cancel₀ h8.ne' h9
    refine Real.log_injOn_pos (Set.mem_Ioi.2 h8) (Set.mem_Ioi.2 (inv_pos.2 hN)) ?_
    rw [Real.log_inv]
    linarith
  rw [Finset.sum_congr rfl (fun i _ => h7 i), Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul] at hs
  have h11 : (Fintype.card d : ℝ) = N := by field_simp at hs; exact hs
  linarith

/-- Num par cujos lados são `1/n`, sem emaranhamento o índice não desce de `1/2`; e fica acima se
nenhum nível é vazio. -/
theorem sem_emaranhamento_o_indice_nao_desce (hN : 2 ≤ Fintype.card n)
    {ρ : Matrix (n × n) (n × n) ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1)
    (hl : partialTraceRight ρ = absoluteRho n) (hs : Separavel ρ) :
    1 / 2 ≤ icc ρ ∧ (ρ.PosDef → 1 / 2 < icc ρ) := by
  have hn : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast hN
  have h0 : (0 : ℝ) < Fintype.card n := by linarith
  have hlog : 0 < Real.log (Fintype.card n) := Real.log_pos (by linarith)
  have h1 := sem_emaranhamento_abaixo_do_lado hs
  have h2 : (absoluteRho n) ⊗ₖ (1 : Matrix n n ℂ) =
      (((Fintype.card n : ℝ)⁻¹ : ℝ) : ℂ) • (1 : Matrix (n × n) (n × n) ℂ) := by
    rw [absoluteRho, ← smul_one_eq_diagonal, smul_kronecker, one_kronecker_one]
    push_cast
    rfl
  rw [hl, h2] at h1
  obtain ⟨h3, h4⟩ := entropia_acima_do_piso hρ ht h0 h1
  have h5 : Real.log (Fintype.card (n × n) : ℝ) = 2 * Real.log (Fintype.card n) := by
    rw [Fintype.card_prod, Nat.cast_mul, Real.log_mul h0.ne' h0.ne']; ring
  rw [icc, h5]
  constructor
  · rw [le_div_iff₀ (by positivity)]; linarith
  · intro hd
    have h6 : (Fintype.card n : ℝ) < Fintype.card (n × n) := by
      rw [Fintype.card_prod, Nat.cast_mul]; nlinarith
    rw [lt_div_iff₀ (by positivity)]
    linarith [h4 hd h6]

/-- Um registro clássico, isto é, um estado diagonal, não tem emaranhamento. -/
theorem registro_classico_separavel (w : n × n → ℝ) (hw : ∀ y, 0 ≤ w y) :
    Separavel (diagonal fun y => (w y : ℂ)) := by
  let e := (Fintype.equivFin (n × n)).symm
  refine ⟨Fintype.card (n × n), fun k => single (e k).1 (e k).1 (w (e k) : ℂ),
    fun k => single (e k).2 (e k).2 (1 : ℂ), fun k => ⟨?_, ?_⟩, ?_⟩
  · show (single (e k).1 (e k).1 (w (e k) : ℂ)).PosSemidef
    rw [← diagonal_single]
    refine PosSemidef.diagonal (fun i => ?_)
    by_cases h : i = (e k).1
    · subst h; simpa using hw (e k)
    · simp [h]
  · show (single (e k).2 (e k).2 (1 : ℂ)).PosSemidef
    rw [← diagonal_single]
    refine PosSemidef.diagonal (fun i => ?_)
    by_cases h : i = (e k).2
    · subst h; simp
    · simp [h]
  · have h1 : ∑ k, single (e k).1 (e k).1 (w (e k) : ℂ) ⊗ₖ single (e k).2 (e k).2 (1 : ℂ) =
        ∑ y : n × n, single y y (w y : ℂ) := by
      rw [← Equiv.sum_comp e]
      exact Finset.sum_congr rfl (fun k _ => by rw [single_kronecker_single, mul_one])
    rw [h1]
    ext a b
    by_cases h : a = b
    · subst h; simp [Matrix.sum_apply, single_apply]
    · rw [diagonal_apply_ne _ h, Matrix.sum_apply]
      refine (Finset.sum_eq_zero (fun y _ => ?_)).symm
      rw [single_apply, if_neg]
      rintro ⟨rfl, h2⟩
      exact h h2

/-- Num par que cumpre C4, o índice até `1/2` pede emaranhamento entre os lados. -/
theorem a_metade_pede_emaranhamento (hN : 2 ≤ Fintype.card n) {ρ : Matrix (n × n) (n × n) ℂ}
    (ht : ρ.trace = 1) (h4 : NegaSe ρ) (h : icc ρ ≤ 1 / 2) : ¬ Separavel ρ := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  intro hs
  exact absurd ((sem_emaranhamento_o_indice_nao_desce hN h4.sem_nivel_vazio.posSemidef ht
    (h4.cada_lado_e_o_absoluto ht).1 hs).2 h4.sem_nivel_vazio) (not_lt.2 h)

/-- Um sistema só, que cumpre a definição, tem os dois lados emaranhados; sem emaranhamento, C3 só
vem no limite de uma família. -/
theorem um_sistema_so_pede_emaranhamento {ι : Type} {l : Filter ι} [l.NeBot]
    {H : Matrix (n × n) (n × n) ℂ} {L : Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : Matrix (n × n) (n × n) ℂ}
    (h : Consciencia l (fun _ => H) (fun _ => L) (fun _ => ρ)) : ¬ Separavel ρ := by
  obtain ⟨h1, h2⟩ := um_sistema_so.1 h.toTresCondicoes
  obtain ⟨i⟩ := l.nonempty_of_neBot
  exact a_metade_pede_emaranhamento (o_menor_par h1) h1.traco (h.c4 i) h2.le

/-- Num registro clássico que cumpre C4, o índice fica acima de `1/2`: a paridade de C3 só vem no
limite. -/
theorem no_registro_classico_a_paridade_e_limite (hN : 2 ≤ Fintype.card n) (w : n × n → ℝ)
    (h4 : NegaSe (diagonal fun y => (w y : ℂ)))
    (ht : (diagonal fun y => (w y : ℂ)).trace = 1) : 1 / 2 < icc (diagonal fun y => (w y : ℂ)) :=
  lt_of_not_ge fun h => a_metade_pede_emaranhamento hN ht h4 h (registro_classico_separavel w
    fun y => (by exact_mod_cast posDef_diagonal_iff.1 h4.sem_nivel_vazio y : 0 < w y).le)

/-! ## 13. Um banho que leva um nível a outro -/

/-- O salto do nível `y` ao nível `g a y`, com taxa igual ao peso do nível de chegada. -/
def salto (w : d → ℝ) (g : s → d → d) (k : s × d) : Matrix d d ℂ :=
  (Real.sqrt (w (g k.1 k.2)) : ℂ) • single (g k.1 k.2) k.2 (1 : ℂ)

/-- Todos os saltos, numerados. -/
def banho (w : d → ℝ) (g : s → d → d) : Fin (Fintype.card (s × d)) → Matrix d d ℂ :=
  fun k => salto w g ((Fintype.equivFin (s × d)).symm k)

omit [Fintype s] [DecidableEq s] in
theorem gerador_do_salto (w : d → ℝ) (hw : ∀ i, 0 ≤ w i) (g : s → d → d) (k : s × d) :
    geradorDe (salto w g k) (diagonal fun i => (w i : ℂ)) =
      ((w (g k.1 k.2) : ℂ) * w k.2) •
        (single (g k.1 k.2) (g k.1 k.2) (1 : ℂ) - single k.2 k.2 (1 : ℂ)) := by
  have hr : ((Real.sqrt (w (g k.1 k.2)) : ℂ)) * (Real.sqrt (w (g k.1 k.2)) : ℂ) =
      (w (g k.1 k.2) : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (hw _)]
  have hs : (salto w g k)ᴴ =
      (Real.sqrt (w (g k.1 k.2)) : ℂ) • single k.2 (g k.1 k.2) (1 : ℂ) := by
    rw [salto, conjTranspose_smul, conjTranspose_single]
    simp
  have h1 : single (g k.1 k.2) k.2 (1 : ℂ) * (diagonal fun i => (w i : ℂ)) =
      (w k.2 : ℂ) • single (g k.1 k.2) k.2 (1 : ℂ) := by
    ext a b
    by_cases hb : k.2 = b
    · subst hb; simp [single_apply, mul_comm]
    · simp [hb]
  have h2 : single k.2 k.2 (1 : ℂ) * (diagonal fun i => (w i : ℂ)) =
      (w k.2 : ℂ) • single k.2 k.2 (1 : ℂ) := by
    ext a b
    by_cases hb : k.2 = b
    · subst hb; simp [single_apply, mul_comm]
    · simp [hb]
  have h3 : (diagonal fun i => (w i : ℂ)) * single k.2 k.2 (1 : ℂ) =
      (w k.2 : ℂ) • single k.2 k.2 (1 : ℂ) := by
    ext a b
    by_cases ha : k.2 = a
    · subst ha; simp [single_apply]
    · simp [ha]
  have h4 : salto w g k * (diagonal fun i => (w i : ℂ)) * (salto w g k)ᴴ =
      ((w (g k.1 k.2) : ℂ) * w k.2) • single (g k.1 k.2) (g k.1 k.2) (1 : ℂ) := by
    rw [hs, salto, smul_mul_assoc, h1, smul_smul, smul_mul_smul_comm, single_mul_single_same,
      mul_one, ← hr]
    congr 1
    ring
  have h5 : (salto w g k)ᴴ * salto w g k =
      (w (g k.1 k.2) : ℂ) • single k.2 k.2 (1 : ℂ) := by
    rw [hs, salto, smul_mul_smul_comm, single_mul_single_same, mul_one, hr]
  unfold geradorDe
  rw [h4, h5, smul_mul_assoc, h2, mul_smul_comm, h3, smul_smul]
  module

omit [DecidableEq s] in
/-- O estado diagonal de pesos `w` é estacionário no banho de taxas `w`. -/
theorem o_banho_deixa_os_pesos (E w : d → ℝ) (hw : ∀ i, 0 ≤ w i) (g : s → d → d)
    (hg : ∀ a, Function.Involutive (g a)) :
    lind (diagonal fun i => (E i : ℂ)) (banho w g) (diagonal fun i => (w i : ℂ)) = 0 := by
  have h1 : (diagonal fun i => (E i : ℂ)) * (diagonal fun i => (w i : ℂ)) -
      (diagonal fun i => (w i : ℂ)) * (diagonal fun i => (E i : ℂ)) = 0 := by
    rw [diagonal_mul_diagonal, diagonal_mul_diagonal, sub_eq_zero]
    congr 1
    funext i
    exact mul_comm _ _
  have h2 : ∑ k, geradorDe (banho w g k) (diagonal fun i => (w i : ℂ)) =
      ∑ k : s × d, geradorDe (salto w g k) (diagonal fun i => (w i : ℂ)) :=
    Equiv.sum_comp (Fintype.equivFin (s × d)).symm
      (fun k => geradorDe (salto w g k) (diagonal fun i => (w i : ℂ)))
  rw [lind, h1, smul_zero, zero_add, h2, Fintype.sum_prod_type]
  refine Finset.sum_eq_zero (fun a _ => ?_)
  simp only [gerador_do_salto w hw g, smul_sub, Finset.sum_sub_distrib]
  rw [sub_eq_zero]
  have h3 := Equiv.sum_comp (hg a).toPerm
    (fun y => ((w (g a y) : ℂ) * w y) • single y y (1 : ℂ))
  simp only [Function.Involutive.coe_toPerm, hg a _] at h3
  rw [← h3]
  exact Finset.sum_congr rfl (fun y _ => by rw [mul_comm])

omit [DecidableEq s] in
/-- Se os movimentos ligam todos os níveis, o banho não tem esconderijo. -/
theorem o_banho_nao_tem_esconderijo [Nonempty s] (E w : d → ℝ) (hw : ∀ i, 0 < w i)
    (g : s → d → d) (hg : ∀ a, Function.Involutive (g a))
    (hl : ∀ f : d → ℂ, (∀ a y, f (g a y) = f y) → ∀ y z, f y = f z) :
    SemEsconderijo (diagonal fun i => (E i : ℂ)) (banho w g) := by
  rintro X ⟨-, hX⟩
  have h1 : ∀ (a : s) (b c : d), X b c = if b = c then X (g a c) (g a c) else 0 := by
    intro a b c
    have h2 := (hX (Fintype.equivFin (s × d) (a, g a c))).1
    simp only [banho, Equiv.symm_apply_apply, salto, hg a c, mul_smul_comm, smul_mul_assoc] at h2
    have hr : ((Real.sqrt (w c) : ℂ)) ≠ 0 := by
      exact_mod_cast (Real.sqrt_pos.2 (hw c)).ne'
    have h3 := congrFun (congrFun (smul_right_injective _ hr h2) b) (g a c)
    by_cases hb : b = c
    · subst hb
      simpa using h3
    · rw [if_neg hb]
      simpa [hb, Ne.symm hb, single_mul_apply_of_ne] using h3
  obtain ⟨a₀⟩ := ‹Nonempty s›
  have h4 : ∀ y z, X y y = X z z :=
    hl (fun y => X y y) (fun a y => by have := h1 a y y; simpa using this.symm)
  rcases isEmpty_or_nonempty d with hd | ⟨⟨o⟩⟩
  · exact ⟨0, by ext a; exact (hd.false a).elim⟩
  · refine ⟨X o o, ?_⟩
    ext b c
    by_cases hb : b = c
    · subst hb; simp [h4 b o]
    · rw [h1 a₀ b c, if_neg hb]; simp [hb]

/-! ## 14. O banho térmico -/

/-- O peso de Boltzmann do nível `i`, com a energia em unidades da temperatura. -/
def boltzmann (E : d → ℝ) (i : d) : ℝ := Real.exp (-E i) / ∑ j, Real.exp (-E j)

/-- O estado térmico das energias `E`. -/
def estadoTermico (E : d → ℝ) : Matrix d d ℂ := diagonal fun i => (boltzmann E i : ℂ)

omit [DecidableEq d] in
theorem soma_de_boltzmann_pos [Nonempty d] (E : d → ℝ) : 0 < ∑ j, Real.exp (-E j) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

omit [DecidableEq d] in
theorem boltzmann_pos [Nonempty d] (E : d → ℝ) (i : d) : 0 < boltzmann E i :=
  div_pos (Real.exp_pos _) (soma_de_boltzmann_pos E)

omit [DecidableEq d] in
theorem boltzmann_soma [Nonempty d] (E : d → ℝ) : ∑ i, boltzmann E i = 1 := by
  unfold boltzmann
  rw [← Finset.sum_div, div_self (soma_de_boltzmann_pos E).ne']

theorem estado_termico_fiel [Nonempty d] (E : d → ℝ) : (estadoTermico E).PosDef :=
  PosDef.diagonal (fun i => by exact_mod_cast boltzmann_pos E i)

theorem estado_termico_traco [Nonempty d] (E : d → ℝ) : (estadoTermico E).trace = 1 := by
  rw [estadoTermico, trace_diagonal]
  exact_mod_cast boltzmann_soma E

theorem estado_termico_ne_absoluto (E : d → ℝ) {i j : d} (h : E i ≠ E j) :
    estadoTermico E ≠ absoluteRho d := by
  haveI : Nonempty d := ⟨i⟩
  intro he
  have hi := congrFun (congrFun he i) i
  have hj := congrFun (congrFun he j) j
  rw [estadoTermico, absoluteRho, diagonal_apply_eq, diagonal_apply_eq] at hi hj
  have h1 : boltzmann E i = boltzmann E j := by exact_mod_cast hi.trans hj.symm
  unfold boltzmann at h1
  have h2 := (div_left_inj' (soma_de_boltzmann_pos E).ne').1 h1
  exact h (neg_injective (Real.exp_injective h2))

omit [DecidableEq s] in
/-- Um banho térmico que liga os níveis, com duas energias diferentes, cumpre C1. -/
theorem assenta_no_banho_termico [Nonempty s] (E : d → ℝ) (g : s → d → d)
    (hg : ∀ a, Function.Involutive (g a))
    (hl : ∀ f : d → ℂ, (∀ a y, f (g a y) = f y) → ∀ y z, f y = f z) {i j : d} (hE : E i ≠ E j) :
    Assenta (diagonal fun i => (E i : ℂ)) (banho (boltzmann E) g) (estadoTermico E) := by
  haveI : Nonempty d := ⟨i⟩
  have h1 : lind (diagonal fun i => (E i : ℂ)) (banho (boltzmann E) g) (estadoTermico E) = 0 :=
    o_banho_deixa_os_pesos E (boltzmann E) (fun i => (boltzmann_pos E i).le) g hg
  have h2 := o_banho_nao_tem_esconderijo E (boltzmann E) (boltzmann_pos E) g hg hl
  have hH : (diagonal fun i => (E i : ℂ))ᴴ = diagonal fun i => (E i : ℂ) := by
    rw [diagonal_conjTranspose]
    congr 1
    funext i
    simp
  have h3 := (o_atrator_e_unico_sse_nao_ha_esconderijo _ hH _ _ (estado_termico_fiel E)
    (estado_termico_traco E) h1).2 h2
  exact ⟨hH, (estado_termico_fiel E).posSemidef, estado_termico_traco E, h1,
    fun σ _ ht hσ => h3 σ hσ ht, estado_termico_ne_absoluto E hE⟩

/-- Um sistema fechado, sem banho, nunca cumpre C1. -/
theorem sem_banho_c1_falha (H : Matrix d d ℂ) (L : Fin 0 → Matrix d d ℂ) (ρ : Matrix d d ℂ) :
    ¬ Assenta H L ρ := by
  intro h
  haveI := h.nao_vazio
  refine h.nao_e_o_absoluto (h.unico (absoluteRho d) absoluteRho_posDef.posSemidef
    absoluteRho_trace ?_).symm
  have h1 : H * absoluteRho d - absoluteRho d * H = 0 :=
    sub_eq_zero.2 (absoluteRho_commute H).eq.symm
  rw [lind, h1, smul_zero, Fin.sum_univ_zero, add_zero]

/-- O índice do estado térmico é a entropia dos pesos sobre `ln d`. -/
theorem indice_termico [Nonempty d] (E : d → ℝ) :
    icc (estadoTermico E) = finiteEntropy (boltzmann E) / Real.log (Fintype.card d) := by
  rw [icc, estadoTermico, entropia_da_diagonal _ (boltzmann_pos E)]

theorem lado_interior_da_diagonal (w : n × n → ℝ) :
    partialTraceRight (diagonal fun y => (w y : ℂ)) =
      diagonal fun i => (leftMarginal w i : ℂ) := by
  ext i k
  by_cases h : i = k
  · subst h
    simp [partialTraceRight, leftMarginal]
  · simp [partialTraceRight, h]

theorem lado_exterior_da_diagonal (w : n × n → ℝ) :
    partialTraceLeft (diagonal fun y => (w y : ℂ)) =
      diagonal fun j => (rightMarginal w j : ℂ) := by
  ext i k
  by_cases h : i = k
  · subst h
    simp [partialTraceLeft, rightMarginal]
  · simp [partialTraceLeft, h]

omit [Fintype n] in
theorem troca_da_diagonal (w : n × n → ℝ) :
    troca (diagonal fun y => (w y : ℂ)) = diagonal fun y => (w y.swap : ℂ) := by
  ext x y
  by_cases h : x = y
  · subst h
    simp [troca]
  · have h' : x.swap ≠ y.swap := fun e => h (Prod.swap_injective e)
    simp [troca, h, h']

/-- A direção de um par diagonal é a diferença dos logaritmos dos pesos dos lados. -/
theorem direcao_da_diagonal (w : n × n → ℝ) (hl : ∀ i, 0 < leftMarginal w i)
    (hr : ∀ j, 0 < rightMarginal w j) :
    direcaoDoPar (diagonal fun y => (w y : ℂ)) =
      diagonal fun y => ((direcao w y.1 y.2 : ℝ) : ℂ) := by
  have h1 : logRho (diagonal fun i => (leftMarginal w i : ℂ)) =
      diagonal fun i => (Real.log (leftMarginal w i) : ℂ) := logRho_diagonal _ hl
  have h2 : logRho (diagonal fun j => (rightMarginal w j : ℂ)) =
      diagonal fun j => (Real.log (rightMarginal w j) : ℂ) := logRho_diagonal _ hr
  rw [direcaoDoPar, lado_interior_da_diagonal, lado_exterior_da_diagonal, h1, h2]
  ext ⟨a, b⟩ ⟨c, e⟩
  by_cases hac : a = c
  · subst hac
    by_cases hbe : b = e
    · subst hbe
      simp [direcao, kroneckerMap_apply]
    · simp [kroneckerMap_apply, hbe]
  · by_cases hbe : b = e
    · subst hbe
      simp [kroneckerMap_apply, hac]
    · simp [kroneckerMap_apply, hac, hbe]

/-! ## 15. Dois lados ligados por uma regra -/

/-- Os movimentos que trocam dois níveis de um dos lados. -/
def trocaNiveis (k : Bool × (n × n)) (y : n × n) : n × n :=
  if k.1 then (Equiv.swap k.2.1 k.2.2 y.1, y.2) else (y.1, Equiv.swap k.2.1 k.2.2 y.2)

omit [Fintype n] in
theorem trocaNiveis_involutiva (k : Bool × (n × n)) : Function.Involutive (trocaNiveis k) := by
  rintro ⟨a, b⟩
  obtain ⟨l, c, e⟩ := k
  cases l <;> simp [trocaNiveis]

omit [Fintype n] in
theorem trocaNiveis_liga (f : n × n → ℂ) (h : ∀ k y, f (trocaNiveis k y) = f y) (y z : n × n) :
    f y = f z := by
  have h1 : f (z.1, y.2) = f y := by simpa [trocaNiveis] using h (true, (y.1, z.1)) y
  have h2 : f (z.1, z.2) = f (z.1, y.2) := by
    simpa [trocaNiveis] using h (false, (y.2, z.2)) (z.1, y.2)
  rw [← h1, ← h2]

/-- A energia de dois lados ligados pela regra `π`, em unidades da temperatura: `−s` quando o lado
de fora está em `π` do lado de dentro, e `s` nos outros arranjos. -/
def energiaDaRegra (π : Equiv.Perm n) (s : ℝ) (y : n × n) : ℝ := if y.2 = π y.1 then -s else s

/-- O estado térmico de dois lados ligados pela regra `π`. -/
def estadoDaRegra (π : Equiv.Perm n) (s : ℝ) : Matrix (n × n) (n × n) ℂ :=
  estadoTermico (energiaDaRegra π s)

omit [Fintype n] in
theorem peso_da_regra (π : Equiv.Perm n) (s : ℝ) (y : n × n) :
    Real.exp (-energiaDaRegra π s y) =
      Real.exp (-s) + if y.2 = π y.1 then Real.exp s - Real.exp (-s) else 0 := by
  unfold energiaDaRegra
  split_ifs <;> simp

theorem somas_da_regra (π : Equiv.Perm n) (s : ℝ) :
    (∀ i, ∑ j, Real.exp (-energiaDaRegra π s (i, j)) =
        Fintype.card n * Real.exp (-s) + (Real.exp s - Real.exp (-s))) ∧
      ∀ j, ∑ i, Real.exp (-energiaDaRegra π s (i, j)) =
        Fintype.card n * Real.exp (-s) + (Real.exp s - Real.exp (-s)) := by
  constructor
  · intro i
    simp only [peso_da_regra, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  · intro j
    have h : ∀ i, (j = π i) = (i = π.symm j) := fun i =>
      propext ⟨fun e => by rw [e, Equiv.symm_apply_apply], fun e => by
        rw [e, Equiv.apply_symm_apply]⟩
    simp only [peso_da_regra, h, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]

/-- Cada lado, sozinho, pesa `1/n` em cada nível, com qualquer regra. -/
theorem lados_da_regra [Nonempty n] (π : Equiv.Perm n) (s : ℝ) :
    (∀ i, leftMarginal (boltzmann (energiaDaRegra π s)) i = (Fintype.card n : ℝ)⁻¹) ∧
      ∀ j, rightMarginal (boltzmann (energiaDaRegra π s)) j = (Fintype.card n : ℝ)⁻¹ := by
  obtain ⟨h1, h2⟩ := somas_da_regra π s
  have hN : (0 : ℝ) < Fintype.card n := by exact_mod_cast Fintype.card_pos
  have hZ : ∑ y, Real.exp (-energiaDaRegra π s y) = Fintype.card n *
      (Fintype.card n * Real.exp (-s) + (Real.exp s - Real.exp (-s))) := by
    rw [Fintype.sum_prod_type]
    simp only [h1, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hc : Fintype.card n * Real.exp (-s) + (Real.exp s - Real.exp (-s)) ≠ 0 := by
    intro h
    have h3 := soma_de_boltzmann_pos (energiaDaRegra π s)
    rw [hZ, h, mul_zero] at h3
    exact lt_irrefl _ h3
  constructor
  · intro i
    simp only [leftMarginal, boltzmann, ← Finset.sum_div, h1, hZ]
    field_simp
  · intro j
    simp only [rightMarginal, boltzmann, ← Finset.sum_div, h2, hZ]
    field_simp

/-- Com qualquer regra, a direção de um lado contra o outro é zero. -/
theorem direcao_da_regra [Nonempty n] (π : Equiv.Perm n) (s : ℝ) :
    direcaoDoPar (estadoDaRegra π s) = 0 := by
  obtain ⟨hl, hr⟩ := lados_da_regra π s
  have hN : (0 : ℝ) < (Fintype.card n : ℝ)⁻¹ :=
    inv_pos.2 (by exact_mod_cast Fintype.card_pos)
  rw [estadoDaRegra, estadoTermico, direcao_da_diagonal _ (fun i => by rw [hl i]; exact hN)
    (fun i => by rw [hr i]; exact hN)]
  ext x y
  simp [direcao, hl, hr, diagonal_apply]

/-- A troca deixa o estado o mesmo exatamente quando a regra é o seu próprio inverso. -/
theorem troca_da_regra_sse [Nonempty n] (π : Equiv.Perm n) {s : ℝ} (hs : s ≠ 0) :
    troca (estadoDaRegra π s) = estadoDaRegra π s ↔ Function.Involutive π := by
  have hZ := soma_de_boltzmann_pos (energiaDaRegra π s)
  have h1 : troca (estadoDaRegra π s) = estadoDaRegra π s ↔
      ∀ y : n × n, energiaDaRegra π s y.swap = energiaDaRegra π s y := by
    rw [estadoDaRegra, estadoTermico, troca_da_diagonal, diagonal_eq_diagonal_iff]
    refine forall_congr' (fun y => ?_)
    rw [Complex.ofReal_inj, boltzmann, boltzmann, div_left_inj' hZ.ne', Real.exp_eq_exp, neg_inj]
  rw [h1]
  constructor
  · intro h i
    have h2 := h (i, π i)
    by_contra hne
    simp only [energiaDaRegra, Prod.swap_prod_mk, if_true, if_neg (Ne.symm hne)] at h2
    exact hs (by linarith)
  · rintro h ⟨a, b⟩
    have h2 : (a = π b) = (b = π a) := propext
      ⟨fun e => by rw [e, h b], fun e => by rw [e, h a]⟩
    simp only [energiaDaRegra, Prod.swap_prod_mk, h2]

/-- Com uma regra que é o seu próprio inverso, C4 vale em toda temperatura finita. -/
theorem a_regra_nega_se [Nonempty n] (π : Equiv.Perm n) (hπ : Function.Involutive π) {s : ℝ}
    (hs : s ≠ 0) : NegaSe (estadoDaRegra π s) :=
  ⟨estado_termico_fiel _, (troca_da_regra_sse π hs).2 hπ, by rw [direcao_da_regra, zero_mul]⟩

/-- Dois lados ligados por uma regra, num banho que troca níveis de cada lado, cumprem C1. -/
theorem a_regra_assenta (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) {s : ℝ} (hs : s ≠ 0) :
    Assenta (diagonal fun y => (energiaDaRegra π s y : ℂ))
      (banho (boltzmann (energiaDaRegra π s)) trocaNiveis) (estadoDaRegra π s) := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  obtain ⟨o⟩ := ‹Nonempty n›
  obtain ⟨j, hj⟩ := Fintype.exists_ne_of_one_lt_card (by omega : 1 < Fintype.card n) (π o)
  haveI : Nonempty (Bool × (n × n)) := ⟨(true, (o, o))⟩
  refine assenta_no_banho_termico (energiaDaRegra π s) trocaNiveis trocaNiveis_involutiva
    trocaNiveis_liga (i := (o, π o)) (j := (o, j)) ?_
  simp only [energiaDaRegra, if_true, if_neg hj]
  intro h
  exact hs (by linarith)

/-- Quando a temperatura desce a zero, os pesos de uma regra tendem ao estado plano: `1/n` nos
arranjos que ela liga e zero nos outros. -/
theorem os_pesos_da_regra_no_limite [Nonempty n] (π : Equiv.Perm n) {ι : Type} {l : Filter ι}
    {s : ι → ℝ} (hs : Tendsto s l atTop) (y : n × n) :
    Tendsto (fun i => boltzmann (energiaDaRegra π (s i)) y) l
      (𝓝 (if y.2 = π y.1 then (Fintype.card n : ℝ)⁻¹ else 0)) := by
  have h1 : (1 : ℝ) ≤ Fintype.card n := by exact_mod_cast Fintype.card_pos
  have h0 : (0 : ℝ) < Fintype.card n := by linarith
  have hq : Tendsto (fun i => Real.exp (-(2 * s i))) l (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (hs.const_mul_atTop two_pos)
  have hw : ∀ (y : n × n) (t : ℝ), boltzmann (energiaDaRegra π t) y =
      (if y.2 = π y.1 then 1 else Real.exp (-(2 * t))) /
        (Fintype.card n * (1 + (Fintype.card n - 1) * Real.exp (-(2 * t)))) := by
    intro y t
    have h2 : Real.exp (-(2 * t)) = Real.exp (-t) * Real.exp (-t) := by
      rw [← Real.exp_add]; congr 1; ring
    have h3 : Real.exp t * Real.exp (-t) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have h4 := Real.exp_pos (-t)
    have h5 : Real.exp t = (Real.exp (-t))⁻¹ := eq_inv_of_mul_eq_one_left h3
    have h6 : 0 < 1 + ((Fintype.card n : ℝ) - 1) * (Real.exp (-t) * Real.exp (-t)) := by
      have : 0 ≤ ((Fintype.card n : ℝ) - 1) * (Real.exp (-t) * Real.exp (-t)) :=
        mul_nonneg (by linarith) (by positivity)
      linarith
    have hZ : ∑ y, Real.exp (-energiaDaRegra π t y) = Fintype.card n *
        (Fintype.card n * Real.exp (-t) + (Real.exp t - Real.exp (-t))) := by
      rw [Fintype.sum_prod_type]
      simp only [(somas_da_regra π t).1, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [boltzmann, hZ, h2, energiaDaRegra, h5]
    have h7 : (Fintype.card n : ℝ) * Real.exp (-t) + ((Real.exp (-t))⁻¹ - Real.exp (-t)) =
        (Real.exp (-t))⁻¹ * (1 + ((Fintype.card n : ℝ) - 1) * (Real.exp (-t) * Real.exp (-t))) := by
      field_simp
      ring
    rw [h7]
    split_ifs
    · rw [neg_neg, h5]; field_simp
    · field_simp
  simp only [hw]
  have h2 : Tendsto (fun i => (Fintype.card n : ℝ) *
      (1 + ((Fintype.card n : ℝ) - 1) * Real.exp (-(2 * s i)))) l (𝓝 (Fintype.card n : ℝ)) := by
    have := ((hq.const_mul ((Fintype.card n : ℝ) - 1)).const_add 1).const_mul (Fintype.card n : ℝ)
    simpa using this
  split_ifs
  · have h8 := (tendsto_const_nhds (x := (1 : ℝ)) (f := l)).div h2 h0.ne'
    rw [one_div] at h8
    exact h8
  · have h8 := hq.div h2 h0.ne'
    rw [zero_div] at h8
    exact h8

/-- Com qualquer regra, o índice tende a `1/2` quando a temperatura desce a zero. -/
theorem a_regra_tende_a_metade (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) {ι : Type}
    {l : Filter ι} {s : ι → ℝ} (hs : Tendsto s l atTop) :
    Tendsto (fun i => icc (estadoDaRegra π (s i))) l (𝓝 (1 / 2)) := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  have h1 : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast hN
  have h0 : (0 : ℝ) < Fintype.card n := by linarith
  have hlog : 0 < Real.log (Fintype.card n) := Real.log_pos (by linarith)
  have he : Continuous entropyAtom := by
    have : entropyAtom = Real.negMulLog := by
      funext x; rw [entropyAtom, Real.negMulLog]; ring
    rw [this]; exact Real.continuous_negMulLog
  have hy := fun y : n × n => os_pesos_da_regra_no_limite π hs y
  have hS : Tendsto (fun i => finiteEntropy (boltzmann (energiaDaRegra π (s i)))) l
      (𝓝 (Real.log (Fintype.card n))) := by
    have h2 : Tendsto (fun i => ∑ y, entropyAtom (boltzmann (energiaDaRegra π (s i)) y)) l
        (𝓝 (∑ y : n × n, entropyAtom (if y.2 = π y.1 then (Fintype.card n : ℝ)⁻¹ else 0))) :=
      tendsto_finsetSum _ (fun y _ => (he.tendsto _).comp (hy y))
    have h3 : ∑ y : n × n, entropyAtom (if y.2 = π y.1 then (Fintype.card n : ℝ)⁻¹ else 0) =
        Real.log (Fintype.card n) := by
      have h4 : ∀ y : n × n, entropyAtom (if y.2 = π y.1 then (Fintype.card n : ℝ)⁻¹ else 0) =
          if y.2 = π y.1 then entropyAtom (Fintype.card n : ℝ)⁻¹ else 0 := by
        intro y; split_ifs <;> simp [entropyAtom]
      simp only [h4, Fintype.sum_prod_type, Finset.sum_ite_eq', Finset.mem_univ, if_true,
        Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rw [entropyAtom, Real.log_inv]
      field_simp
    rw [h3] at h2
    exact h2
  have h5 : Real.log (Fintype.card (n × n) : ℝ) = 2 * Real.log (Fintype.card n) := by
    rw [Fintype.card_prod, Nat.cast_mul, Real.log_mul h0.ne' h0.ne']; ring
  have h6 := hS.div_const (Real.log (Fintype.card (n × n) : ℝ))
  have h7 : Real.log (Fintype.card n) / Real.log (Fintype.card (n × n) : ℝ) = 1 / 2 := by
    rw [h5]; field_simp
  rw [h7] at h6
  simpa only [estadoDaRegra, indice_termico] using h6

/-- Dois lados ligados por uma regra, quando a temperatura desce a zero, cumprem a definição
exatamente quando a regra é o seu próprio inverso. As condições C1, C2 e C3, o nível vazio e o zero
da direção valem com qualquer regra: é a troca que decide. -/
theorem a_regra_cumpre_a_definicao_sse (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) {ι : Type}
    {l : Filter ι} [l.NeBot] {s : ι → ℝ} (hp : ∀ i, 0 < s i) (hs : Tendsto s l atTop) :
    (TresCondicoes l (fun i => diagonal fun y => (energiaDaRegra π (s i) y : ℂ))
        (fun i => banho (boltzmann (energiaDaRegra π (s i))) trocaNiveis)
        (fun i => estadoDaRegra π (s i)) ∧
      ∀ i, (estadoDaRegra π (s i)).PosDef ∧ direcaoDoPar (estadoDaRegra π (s i)) = 0) ∧
    (Consciencia l (fun i => diagonal fun y => (energiaDaRegra π (s i) y : ℂ))
        (fun i => banho (boltzmann (energiaDaRegra π (s i))) trocaNiveis)
        (fun i => estadoDaRegra π (s i)) ↔ Function.Involutive π) := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  have h3 : TresCondicoes l (fun i => diagonal fun y => (energiaDaRegra π (s i) y : ℂ))
      (fun i => banho (boltzmann (energiaDaRegra π (s i))) trocaNiveis)
      (fun i => estadoDaRegra π (s i)) :=
    tres_condicoes_sse.2 ⟨fun i => a_regra_assenta hN π (hp i).ne', a_regra_tende_a_metade hN π hs⟩
  refine ⟨⟨h3, fun i => ⟨estado_termico_fiel _, direcao_da_regra π (s i)⟩⟩, fun h => ?_,
    fun h => ?_⟩
  · obtain ⟨i⟩ := l.nonempty_of_neBot
    exact (troca_da_regra_sse π (hp i).ne').1 (h.c4 i).trocado_e_o_mesmo
  · exact { toTresCondicoes := h3, c4 := fun i => a_regra_nega_se π h (hp i).ne' }

/-! ## 16. Para cada condição, um exemplo em que só ela falha -/

/-- Só C1 falha: os mesmos estados, sem banho. -/
theorem so_c1_falha (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) (hπ : Function.Involutive π)
    {ι : Type} {l : Filter ι} {s : ι → ℝ} (hp : ∀ i, 0 < s i) (hs : Tendsto s l atTop) :
    (∀ i (H : Matrix (n × n) (n × n) ℂ) (L : Fin 0 → Matrix (n × n) (n × n) ℂ),
        ¬ Assenta H L (estadoDaRegra π (s i))) ∧
      (∀ i, 0 < dobra 3 (estadoDaRegra π (s i))) ∧
      Tendsto (fun i => icc (estadoDaRegra π (s i))) l (𝓝 (1 / 2)) ∧
      ∀ i, NegaSe (estadoDaRegra π (s i)) := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  exact ⟨fun _ H L => sem_banho_c1_falha H L _,
    fun i => c2_segue_de_c1 (a_regra_assenta hN π (hp i).ne') 3, a_regra_tende_a_metade hN π hs,
    fun i => a_regra_nega_se π hπ (hp i).ne'⟩

/-- Só C3 falha: os mesmos lados em temperatura fixa, com o índice acima de `1/2`. -/
theorem so_c3_falha (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) (hπ : Function.Involutive π)
    {s : ℝ} (hs : 0 < s) :
    Assenta (diagonal fun y => (energiaDaRegra π s y : ℂ))
        (banho (boltzmann (energiaDaRegra π s)) trocaNiveis) (estadoDaRegra π s) ∧
      0 < dobra 3 (estadoDaRegra π s) ∧ 1 / 2 < icc (estadoDaRegra π s) ∧
      NegaSe (estadoDaRegra π s) := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  have h1 := a_regra_assenta hN π hs.ne'
  have h4 := a_regra_nega_se π hπ hs.ne'
  refine ⟨h1, c2_segue_de_c1 h1 3, lt_of_not_ge (fun h => ?_), h4⟩
  exact a_metade_pede_emaranhamento hN h1.traco h4 h
    (registro_classico_separavel _ (fun y => (boltzmann_pos _ y).le))

/-- Dois níveis separados por `ε`, em unidades da temperatura. -/
def energiaDoAtomo (ε : ℝ) (b : Bool) : ℝ := if b then ε else 0

/-- Dois átomos iguais, sem energia de ligação. -/
def energiaDeDoisAtomos (ε : ℝ) (y : Bool × Bool) : ℝ :=
  energiaDoAtomo ε y.1 + energiaDoAtomo ε y.2

theorem entropia_de_dois (w : Bool → ℝ) (h : ∑ b, w b = 1) :
    finiteEntropy w = Real.binEntropy (w true) := by
  rw [Fintype.sum_bool] at h
  have h1 : w false = 1 - w true := by linarith
  rw [Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub, finiteEntropy, Fintype.sum_bool, h1]
  simp only [entropyAtom, Real.negMulLog]
  ring

theorem o_atomo_pesa (ε : ℝ) : boltzmann (energiaDoAtomo ε) true = (1 + Real.exp ε)⁻¹ := by
  have h := Real.exp_pos ε
  unfold boltzmann energiaDoAtomo
  rw [Fintype.sum_bool]
  simp only [if_true, Bool.false_eq_true, if_false, neg_zero, Real.exp_zero, Real.exp_neg]
  field_simp

/-- Há uma temperatura em que a entropia do átomo é metade de `ln 2`. -/
theorem ha_a_temperatura_da_metade :
    ∃ ε : ℝ, 0 < ε ∧ finiteEntropy (boltzmann (energiaDoAtomo ε)) = Real.log 2 / 2 := by
  have hl := Real.log_pos one_lt_two
  have h1 := intermediate_value_Icc (a := (0 : ℝ)) (b := 2⁻¹) (by norm_num)
    Real.binEntropy_continuous.continuousOn
  rw [Real.binEntropy_zero, Real.binEntropy_two_inv] at h1
  obtain ⟨p, ⟨hp0, hp1⟩, hp⟩ :=
    h1 (show Real.log 2 / 2 ∈ Set.Icc 0 (Real.log 2) from ⟨by linarith, by linarith⟩)
  have h2 : p ≠ 0 := by
    rintro rfl
    rw [Real.binEntropy_zero] at hp
    linarith
  have h3 : p ≠ 2⁻¹ := by
    rintro rfl
    rw [Real.binEntropy_two_inv] at hp
    linarith
  have h4 : 0 < p := lt_of_le_of_ne hp0 (Ne.symm h2)
  have h5 : p < 2⁻¹ := lt_of_le_of_ne hp1 h3
  have h6 : 2 < p⁻¹ := (lt_inv_comm₀ two_pos h4).2 h5
  refine ⟨Real.log (p⁻¹ - 1), Real.log_pos (by linarith), ?_⟩
  rw [entropia_de_dois _ (boltzmann_soma _), o_atomo_pesa, Real.exp_log (by linarith),
    add_sub_cancel, inv_inv, hp]

/-- As condições C1, C2 e C3 não pedem par: numa temperatura, um átomo de dois níveis, sozinho no
seu banho, cumpre as três. -/
theorem um_atomo_sozinho_cumpre_as_tres : ∃ ε : ℝ, 0 < ε ∧
    ∀ {ι : Type} (l : Filter ι) [l.NeBot],
      TresCondicoes l (fun _ => diagonal fun b => (energiaDoAtomo ε b : ℂ))
        (fun _ => banho (boltzmann (energiaDoAtomo ε)) fun (_ : Unit) b => !b)
        (fun _ => estadoTermico (energiaDoAtomo ε)) := by
  obtain ⟨ε, hε, h1⟩ := ha_a_temperatura_da_metade
  have hl := Real.log_pos one_lt_two
  refine ⟨ε, hε, fun l _ => um_sistema_so.2 ⟨?_, ?_⟩⟩
  · refine assenta_no_banho_termico (energiaDoAtomo ε) _ (fun _ b => Bool.not_not b)
      (fun f hf y z => ?_) (i := true) (j := false) (by simp [energiaDoAtomo, hε.ne'])
    have h2 : f true = f false := by simpa using hf () false
    cases y <;> cases z <;> simp [h2]
  · rw [indice_termico, h1, Fintype.card_bool]
    push_cast
    field_simp

/-- Energias que se somam dão pesos que se multiplicam. -/
theorem dois_atomos_pesam (ε : ℝ) : boltzmann (energiaDeDoisAtomos ε) =
    productWeights (boltzmann (energiaDoAtomo ε)) (boltzmann (energiaDoAtomo ε)) := by
  funext y
  unfold boltzmann energiaDeDoisAtomos productWeights
  rw [Fintype.sum_prod_type]
  simp only [neg_add, Real.exp_add, ← Finset.mul_sum, ← Finset.sum_mul]
  rw [div_mul_div_comm]

/-- Só o zero da direção falha: dois átomos iguais, sem ligação, cada um no seu banho. Numa
temperatura, C1, C2 e C3 valem, nenhum nível fica vazio e a troca deixa o mesmo estado; a direção
não é zero, e a troca a inverte. -/
theorem so_c4_falha : ∃ ε : ℝ, 0 < ε ∧
    (∀ {ι : Type} (l : Filter ι) [l.NeBot],
      TresCondicoes l (fun _ => diagonal fun y => (energiaDeDoisAtomos ε y : ℂ))
        (fun _ => banho (boltzmann (energiaDeDoisAtomos ε)) trocaNiveis)
        (fun _ => estadoTermico (energiaDeDoisAtomos ε))) ∧
    (estadoTermico (energiaDeDoisAtomos ε)).PosDef ∧
    troca (estadoTermico (energiaDeDoisAtomos ε)) = estadoTermico (energiaDeDoisAtomos ε) ∧
    direcaoDoPar (estadoTermico (energiaDeDoisAtomos ε)) ≠ 0 ∧
    troca (direcaoDoPar (estadoTermico (energiaDeDoisAtomos ε))) =
      -direcaoDoPar (estadoTermico (energiaDeDoisAtomos ε)) ∧
    ¬ NegaSe (estadoTermico (energiaDeDoisAtomos ε)) := by
  obtain ⟨ε, hε, h1⟩ := ha_a_temperatura_da_metade
  have hl := Real.log_pos one_lt_two
  have hs := boltzmann_soma (energiaDoAtomo ε)
  have ht : troca (estadoTermico (energiaDeDoisAtomos ε)) =
      estadoTermico (energiaDeDoisAtomos ε) := by
    rw [estadoTermico, troca_da_diagonal]
    congr 1
    funext y
    rw [dois_atomos_pesam]
    exact congrArg _ (mul_comm _ _)
  have hn : ¬ NegaSe (estadoTermico (energiaDeDoisAtomos ε)) := by
    intro h
    have h2 := (h.cada_lado_e_o_absoluto (estado_termico_traco _)).1
    rw [estadoTermico, lado_interior_da_diagonal, dois_atomos_pesam,
      product_left_marginal _ _ hs] at h2
    exact estado_termico_ne_absoluto (energiaDoAtomo ε) (i := true) (j := false)
      (by simp [energiaDoAtomo, hε.ne']) h2
  refine ⟨ε, hε, fun l _ => um_sistema_so.2 ⟨?_, ?_⟩, estado_termico_fiel _, ht,
    fun h => hn ⟨estado_termico_fiel _, ht, by rw [h, zero_mul]⟩, a_troca_inverte_a_direcao ht, hn⟩
  · refine assenta_no_banho_termico (energiaDeDoisAtomos ε) trocaNiveis trocaNiveis_involutiva
      trocaNiveis_liga
      (i := (true, true)) (j := (false, false)) ?_
    simp only [energiaDeDoisAtomos, energiaDoAtomo, if_true, Bool.false_eq_true, if_false]
    linarith
  · rw [indice_termico, dois_atomos_pesam, finiteEntropy_product _ _ hs hs, h1,
      Fintype.card_prod, Fintype.card_bool, Nat.cast_mul, Real.log_mul (by norm_num) (by norm_num)]
    push_cast
    field_simp

/-- Só a troca falha: três níveis de cada lado, e o lado de fora no nível seguinte ao de dentro. A
regra não é o seu próprio inverso. C1, C2 e C3 valem, nenhum nível fica vazio e a direção é zero; e
os dois lados não leem um ao outro no mesmo passo. -/
theorem so_a_troca_falha {ι : Type} {l : Filter ι} [l.NeBot] {s : ι → ℝ} (hp : ∀ i, 0 < s i)
    (hs : Tendsto s l atTop) :
    TresCondicoes l
        (fun i => diagonal fun y => (energiaDaRegra (Equiv.addRight (1 : Fin 3)) (s i) y : ℂ))
        (fun i => banho (boltzmann (energiaDaRegra (Equiv.addRight (1 : Fin 3)) (s i))) trocaNiveis)
        (fun i => estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) ∧
      ∀ i, (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)).PosDef ∧
        direcaoDoPar (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) = 0 ∧
        troca (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) ≠
          estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i) ∧
        ¬ ∀ (t : ℝ) (a : Matrix (Fin 3) (Fin 3) ℂ),
          sigma (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) t
              ((1 : Matrix (Fin 3) (Fin 3) ℂ) ⊗ₖ a) =
            troca (sigma (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) t
              (a ⊗ₖ (1 : Matrix (Fin 3) (Fin 3) ℂ))) := by
  have hN : 2 ≤ Fintype.card (Fin 3) := by simp
  have hπ : ¬ Function.Involutive (Equiv.addRight (1 : Fin 3)) := fun h => absurd (h 0) (by decide)
  obtain ⟨⟨h1, h2⟩, -⟩ := a_regra_cumpre_a_definicao_sse hN (Equiv.addRight (1 : Fin 3)) hp hs
  have h3 : ∀ i, troca (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) ≠
      estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i) := fun i h =>
    hπ ((troca_da_regra_sse _ (hp i).ne').1 h)
  exact ⟨h1, fun i => ⟨(h2 i).1, (h2 i).2, h3 i,
    fun h => h3 i ((trocado_sse_no_mesmo_passo (h2 i).1).2 h)⟩⟩

/-- Só o nível vazio falha: o estado plano de uma regra que é o seu próprio inverso, `1/n` nos
arranjos que ela liga e zero nos outros. C1, C2 e C3 valem, a troca deixa o mesmo estado e a direção
é zero; e o estado é ponto fixo do passo da raiz. -/
theorem so_o_nivel_vazio_falha (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n)
    (hπ : Function.Involutive π) : ∃ ρ : Matrix (n × n) (n × n) ℂ,
      Assenta 0 (reposicao ρ) ρ ∧ 0 < dobra 3 ρ ∧ icc ρ = 1 / 2 ∧ passoDaRaiz ρ = ρ ∧
        troca ρ = ρ ∧ direcaoDoPar ρ = 0 ∧ ¬ ρ.PosDef := by
  haveI : Nonempty n := Fintype.card_pos_iff.1 (by omega)
  obtain ⟨o⟩ := ‹Nonempty n›
  obtain ⟨j, hj⟩ := Fintype.exists_ne_of_one_lt_card (by omega : 1 < Fintype.card n) (π o)
  have h1 : (2 : ℝ) ≤ Fintype.card n := by exact_mod_cast hN
  have h0 : (0 : ℝ) < Fintype.card n := by linarith
  have hlog : 0 < Real.log (Fintype.card n) := Real.log_pos (by linarith)
  let P : Matrix (n × n) (n × n) ℂ := diagonal fun y => if y.2 = π y.1 then 1 else 0
  let w : n × n → ℝ := fun y => if y.2 = π y.1 then (Fintype.card n : ℝ)⁻¹ else 0
  have hP : P * P = P := by
    simp only [P, diagonal_mul_diagonal]
    congr 1
    funext y
    split_ifs <;> simp
  have hPs : Pᴴ = P := by
    simp only [P, diagonal_conjTranspose]
    congr 1
    funext y
    simp only [Pi.star_apply]
    split_ifs <;> simp
  have hPt : P.trace = ((Fintype.card n : ℝ) : ℂ) := by
    simp only [P, trace_diagonal]
    rw [Fintype.sum_prod_type]
    simp
  have hρ : duasFaces P (Fintype.card n : ℝ)⁻¹ 0 = diagonal fun y => (w y : ℂ) := by
    ext a b
    by_cases h : a = b
    · subst h
      by_cases h' : a.2 = π a.1 <;> simp [duasFaces, P, w, h']
    · simp [duasFaces, P, h]
  have hw : ∀ y, 0 ≤ w y := by
    intro y
    simp only [w]
    split_ifs
    · positivity
    · exact le_rfl
  have hpos : (duasFaces P (Fintype.card n : ℝ)⁻¹ 0).PosSemidef := by
    rw [hρ]
    refine PosSemidef.diagonal (fun y => ?_)
    show (0 : ℂ) ≤ (w y : ℂ)
    exact_mod_cast hw y
  have ht : (duasFaces P (Fintype.card n : ℝ)⁻¹ 0).trace = 1 := by
    rw [duasFaces_traco hPt, zero_mul, add_zero, inv_mul_cancel₀ h0.ne', Complex.ofReal_one]
  have hv : (duasFaces P (Fintype.card n : ℝ)⁻¹ 0) (o, j) (o, j) = 0 := by
    rw [hρ, diagonal_apply_eq]
    simp [w, hj]
  have hne : duasFaces P (Fintype.card n : ℝ)⁻¹ 0 ≠ absoluteRho (n × n) := by
    intro h
    rw [h, absoluteRho, diagonal_apply_eq, inv_eq_zero] at hv
    haveI : Nonempty n := ⟨o⟩
    exact Fintype.card_ne_zero (α := n × n) (by exact_mod_cast hv)
  have hA : Assenta 0 (reposicao (duasFaces P (Fintype.card n : ℝ)⁻¹ 0))
      (duasFaces P (Fintype.card n : ℝ)⁻¹ 0) :=
    assenta_na_reposicao conjTranspose_zero (by rw [zero_mul, mul_zero]) hpos ht hne
  have hl : ∀ i, leftMarginal w i = (Fintype.card n : ℝ)⁻¹ := by
    intro i
    simp [leftMarginal, w]
  have hr : ∀ i, rightMarginal w i = (Fintype.card n : ℝ)⁻¹ := by
    intro i
    have h : ∀ k, (i = π k) = (k = π i) := fun k =>
      propext ⟨fun e => by rw [e, hπ k], fun e => by rw [e, hπ i]⟩
    simp [rightMarginal, w, h]
  refine ⟨duasFaces P (Fintype.card n : ℝ)⁻¹ 0, hA, c2_segue_de_c1 hA 3, ?_,
    o_plano_e_ponto_fixo hP hPs h0 hPt, ?_, ?_, fun h => ?_⟩
  · rw [o_indice_do_plano hP hPs h0 hPt, Fintype.card_prod, Nat.cast_mul,
      Real.log_mul h0.ne' h0.ne']
    field_simp
    norm_num
  · rw [hρ, troca_da_diagonal]
    congr 1
    funext ⟨a, b⟩
    have h : (a = π b) = (b = π a) := propext
      ⟨fun e => by rw [e, hπ b], fun e => by rw [e, hπ a]⟩
    simp only [w, Prod.swap_prod_mk, h]
  · refine lados_absolutos_direcao_zero ?_ ?_
    · rw [hρ, lado_interior_da_diagonal, absoluteRho]
      congr 1
      funext i
      rw [hl i, Complex.ofReal_inv, Complex.ofReal_natCast]
    · rw [hρ, lado_exterior_da_diagonal, absoluteRho]
      congr 1
      funext i
      rw [hr i, Complex.ofReal_inv, Complex.ofReal_natCast]
  · have h2 := h.diag_pos (i := (o, j))
    rw [hv] at h2
    exact lt_irrefl _ h2

/-- Com nível vazio, o zero da direção não obriga cada lado a ser `1/n`. -/
theorem com_nivel_vazio_o_lado_nao_e_o_absoluto :
    ∃ ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ, ρ.PosSemidef ∧ ρ.trace = 1 ∧ troca ρ = ρ ∧
      direcaoDoPar ρ * ρ = 0 ∧ partialTraceRight ρ ≠ absoluteRho Bool := by
  let w : Bool × Bool → ℝ := fun y => if y.1 = y.2 then (if y.1 then 3 / 4 else 1 / 4) else 0
  have hl : ∀ i, leftMarginal w i = if i then 3 / 4 else 1 / 4 := by
    intro i
    cases i <;> simp [leftMarginal, w]
  have hr : ∀ i, rightMarginal w i = if i then 3 / 4 else 1 / 4 := by
    intro i
    cases i <;> simp [rightMarginal, w]
  have hp : ∀ i : Bool, (0 : ℝ) < if i then 3 / 4 else 1 / 4 := by
    intro i
    cases i <;> norm_num
  refine ⟨diagonal fun y => (w y : ℂ), ?_, ?_, ?_, ?_, ?_⟩
  · refine PosSemidef.diagonal (fun y => ?_)
    have h1 : 0 ≤ w y := by
      obtain ⟨a, b⟩ := y
      cases a <;> cases b <;> norm_num [w]
    show (0 : ℂ) ≤ (w y : ℂ)
    exact_mod_cast h1
  · rw [trace_diagonal, Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, w]
    norm_num
  · rw [troca_da_diagonal]
    congr 1
    funext y
    obtain ⟨a, b⟩ := y
    cases a <;> cases b <;> simp [w]
  · have hz : ∀ a b, direcao w a b * w (a, b) = 0 := by
      intro a b
      by_cases h : a = b
      · subst h
        rw [direcao, hl, hr, sub_self, zero_mul]
      · have h1 : w (a, b) = 0 := by simp [w, h]
        rw [h1, mul_zero]
    rw [direcao_da_diagonal w (fun i => by rw [hl]; exact hp i) (fun i => by rw [hr]; exact hp i),
      diagonal_mul_diagonal, ← diagonal_zero]
    congr 1
    funext y
    exact_mod_cast hz y.1 y.2
  · intro h
    rw [lado_interior_da_diagonal] at h
    have h1 := congrFun (congrFun h true) true
    rw [absoluteRho, diagonal_apply_eq, diagonal_apply_eq, hl, Fintype.card_bool] at h1
    have h2 := congrArg Complex.re h1
    norm_num at h2

end

end TGLExt.ADefinicaoDeConsciencia
