import TGLExt.TheLightInterface
import TGLExt.TheVerbalCoupling

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

/-!
# O operador da fronteira e o projetor de posto um (candidato, 31/12/2026)

Mural do operador (teoriadagravitacaoluminodinamica.com/mural, «O operador da fronteira»), palavras dele:
«Na língua da matemática: um projetor de posto 1.» «Na língua da física: por dentro, um estado misto;
por fora, um estado puro.» «De cada 83 partes que chegam à borda, 82 passam e uma volta ao miolo.» O
gráviton é operador, não partícula, e traz muitas direções para uma; óculos polarizados deixam passar
metade da luz sem polarização.

**O choque com o que já está tipado.** No PR 40 (`AFronteiraEAEsferaDeBloch`), o gráviton é a escada
`h₊ = rootPlus` entre os polos da luz, nilpotente (`the_roots_are_nilpotent`, selado), e a parede
`o_graviton_nao_e_ponto_da_esfera` diz que ele não é estado. Ora, um projetor de posto um É um ponto da
esfera: um Nome. No selado `GravitonPolarization`, o gráviton fundamental é a identidade e o observável é a
parte sem traço (`polPlus`, `polCross`; aqui `hPlusC`, `hCrossC`, de `TheLightInterface`).

Este módulo mostra que as três leituras são uma, em três níveis, e que a parede do PR 40 fica.

1. ★★★ O projetor de posto um é o miolo mais o gráviton (`o_projetor_e_o_miolo_mais_o_graviton`): o
   polarizador linear de direção `(c, s)`, `c² + s² = 1`, é `½·1 + ½((c² − s²)·h₊ + 2cs·h×)`. O `½·1` é o
   miolo (o centro da bola, o Um absoluto); a parte sem traço (`o_graviton_nao_tem_traco`) é o gráviton
   observável do selado. Girar o polarizador por `φ` gira o gráviton por `2φ`
   (`o_angulo_do_polarizador_dobra`).
2. ★★★ A lei de Malus e a metade (`a_lei_de_malus`, `a_lei_de_malus_no_angulo`,
   `a_luz_sem_polarizacao_passa_metade`): `tr(P_a P_b) = cos²(a − b)`, e do miolo passa a metade. No ângulo
   de Miguel (`thetaMiguel betatgl`, selado em `TheVerbalCoupling`), passa `1 − betatgl` e volta `betatgl`
   (`no_angulo_de_miguel_passa_um_menos_betatgl`): o «82 de 83» do mural, agora pelo projetor.
3. ★★★★ O operador que traz muitas direções para uma: com os dois operadores de Kraus `P₊` (o projetor do
   polo, selado) e `½h₊` (a escada), `𝓕(ρ) = P₊ρP₊ + ¼h₊ρh₋ = tr(ρ)·P₊`
   (`o_operador_da_fronteira_leva_tudo_ao_polo`). `𝓕` é um projetor de posto um no espaço dos estados:
   idempotente, imagem = a reta de `P₊`, fixa `P₊`, preserva o traço
   (`o_operador_da_fronteira_e_projetor_de_posto_um`), com Kraus completo (`os_kraus_fecham`, `h₋ = h₊ᴴ`
   em `a_escada_de_descida_e_a_adjunta`). O miolo misto vai ao Nome puro (`o_miolo_vira_o_nome`). O projetor
   guarda o que já está no polo (`o_projetor_guarda_o_polo`); a escada traz o que está no polo oposto
   (`a_escada_traz_o_polo_oposto`).

**Paredes, em teorema.**

* ★★★ `so_a_escada_e_nilpotente`: a escada sozinha, como operação nos estados, é nilpotente (`𝓔∘𝓔 = 0`) e
  apaga o próprio polo (`a_escada_apaga_o_proprio_polo`): o gráviton sozinho não projeta, e continua não
  sendo ponto da esfera.
* ★★★ `so_o_projetor_perde_o_polo_oposto`: o projetor sozinho apaga o polo oposto, e o traço se perde.
  Só os dois juntos fazem o projetor de posto um que preserva o traço (`a_fronteira_e_o_projetor_de_posto_um`).

Leitura: o «projetor de posto 1» do mural é o operador da fronteira nos ESTADOS (`𝓕`); o gráviton é a metade
dele que muda o polo (a escada); o projetor de `ℂ²` é o Nome em que tudo cai.

O que NÃO está aqui: dinâmica (a escada como salto de Lindblad e o limite do fluxo); o valor de `betatgl`
(entra pelo ângulo de Miguel, não sai deste módulo). Na cota, o projetor de posto um sobre os Nomes, o
isolamento por paridade e o leitor do posto um já estão selados (`ONomeProprioEAPlacaAjustada`,
`OLeitorDoNomeProprio`), com a parede `OLeitorDoPostoUm.cada_letra_e_uma_decisao`. Este módulo não fala de
fita, máquina nem prazo: `AFronteira` segue [OPEN] e não se move.

Sem axioma novo. Sem sorry.
-/

namespace TGLExt.OOperadorDaFronteiraEOProjetorDePostoUm

open Matrix Complex

noncomputable section

/-- conta entrada a entrada em `Fin 2`, com `I² = −1` à mão (a mesma forma de `duas` e `faces`). -/
macro "contas" : tactic =>
  `(tactic| (ext i j; fin_cases i <;> fin_cases j <;>
      simp [genK, projPlus, projMinus, hPlusC, hCrossC, rootPlus, rootMinus, Matrix.mul_apply,
            Fin.sum_univ_two, Matrix.one_apply, Matrix.add_apply, Matrix.sub_apply,
            Matrix.smul_apply, Matrix.zero_apply, Matrix.trace_fin_two, Matrix.conjTranspose_apply,
            Matrix.vecMul, dotProduct, smul_eq_mul, Complex.ext_iff, Complex.I_re, Complex.I_im] <;>
      (repeat' constructor) <;> ring1))

/-! ## 1. O projetor de posto um é o miolo mais o gráviton -/

/-- O polarizador linear de direção `(c, s)`: o projetor `|v⟩⟨v|`, com `v = (c, s)` real. -/
def polarizador (c s : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(c : ℂ) * c, (c : ℂ) * s; (c : ℂ) * s, (s : ℂ) * s]

@[simp] theorem polarizador_00 (c s : ℝ) : polarizador c s 0 0 = (c : ℂ) * c := rfl
@[simp] theorem polarizador_01 (c s : ℝ) : polarizador c s 0 1 = (c : ℂ) * s := rfl
@[simp] theorem polarizador_10 (c s : ℝ) : polarizador c s 1 0 = (c : ℂ) * s := rfl
@[simp] theorem polarizador_11 (c s : ℝ) : polarizador c s 1 1 = (s : ℂ) * s := rfl

/-- `c² + s² = 1` lido em `ℂ`. -/
theorem a_direcao_e_unitaria {c s : ℝ} (h : c ^ 2 + s ^ 2 = 1) : (c : ℂ) * c + (s : ℂ) * s = 1 := by
  exact_mod_cast (show c * c + s * s = 1 by linear_combination h)

/-- ★★ O polarizador é um projetor de posto um: idempotente e de traço um. -/
theorem o_polarizador_e_projetor_de_posto_um {c s : ℝ} (h : c ^ 2 + s ^ 2 = 1) :
    polarizador c s * polarizador c s = polarizador c s ∧ (polarizador c s).trace = 1 := by
  have hC := a_direcao_e_unitaria h
  refine ⟨?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [polarizador, Matrix.mul_apply, Fin.sum_univ_two, -mul_eq_mul_left_iff,
        -mul_eq_mul_right_iff]
    · linear_combination (c : ℂ) * c * hC
    · linear_combination (c : ℂ) * s * hC
    · linear_combination (c : ℂ) * s * hC
    · linear_combination (s : ℂ) * s * hC
  · rw [Matrix.trace_fin_two, polarizador_00, polarizador_11]
    exact hC

/-- ★★★ **O PROJETOR DE POSTO UM É O MIOLO MAIS O GRÁVITON.** O polarizador é
`½·1 + ½((c² − s²)·h₊ + 2cs·h×)`: o miolo `½·1` mais a metade do gráviton observável. -/
theorem o_projetor_e_o_miolo_mais_o_graviton {c s : ℝ} (h : c ^ 2 + s ^ 2 = 1) :
    polarizador c s = (1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)
      + (1 / 2 : ℂ) • (((c ^ 2 - s ^ 2 : ℝ) : ℂ) • hPlusC + ((2 * c * s : ℝ) : ℂ) • hCrossC) := by
  have hC := a_direcao_e_unitaria h
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [polarizador, hPlusC, hCrossC, Matrix.one_apply, Matrix.add_apply, Matrix.smul_apply,
      smul_eq_mul, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff]
  all_goals first | ring1 | linear_combination (1 / 2 : ℂ) * hC

/-- ★★ A parte do gráviton não tem traço: todo o traço do projetor está no miolo. -/
theorem o_graviton_nao_tem_traco (a b : ℝ) :
    ((a : ℂ) • hPlusC + (b : ℂ) • hCrossC).trace = 0 := by
  simp [Matrix.trace_fin_two, hPlusC, hCrossC]

/-- ★★★ **O ÂNGULO DOBRA.** No polarizador de ângulo `φ`, o gráviton tem o ângulo `2φ`. -/
theorem o_angulo_do_polarizador_dobra (φ : ℝ) :
    polarizador (Real.cos φ) (Real.sin φ) = (1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)
      + (1 / 2 : ℂ) • ((Real.cos (2 * φ) : ℂ) • hPlusC + (Real.sin (2 * φ) : ℂ) • hCrossC) := by
  have h1 : Real.cos φ ^ 2 - Real.sin φ ^ 2 = Real.cos (2 * φ) := by
    rw [Real.cos_two_mul]
    linarith [Real.sin_sq_add_cos_sq φ]
  have h2 : 2 * Real.cos φ * Real.sin φ = Real.sin (2 * φ) := by
    rw [Real.sin_two_mul]
    ring
  rw [o_projetor_e_o_miolo_mais_o_graviton (Real.cos_sq_add_sin_sq φ), h1, h2]

/-! ## 2. A lei de Malus, a metade e o ângulo de Miguel -/

/-- ★★★ **A LEI DE MALUS.** `tr(P(c,s)·P(c',s')) = (cc' + ss')²`. -/
theorem a_lei_de_malus (c s c' s' : ℝ) :
    (polarizador c s * polarizador c' s').trace = (((c * c' + s * s') ^ 2 : ℝ) : ℂ) := by
  simp only [Matrix.trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, polarizador_00,
    polarizador_01, polarizador_10, polarizador_11]
  push_cast
  ring

/-- ★★★ Malus nos ângulos: `tr(P_a P_b) = cos²(a − b)`. -/
theorem a_lei_de_malus_no_angulo (a b : ℝ) :
    (polarizador (Real.cos a) (Real.sin a) * polarizador (Real.cos b) (Real.sin b)).trace
      = ((Real.cos (a - b) ^ 2 : ℝ) : ℂ) := by
  rw [a_lei_de_malus, Real.cos_sub]

/-- ★★ **DO MIOLO PASSA A METADE** (os óculos polarizados do mural): `tr(P·½·1) = ½`. -/
theorem a_luz_sem_polarizacao_passa_metade {c s : ℝ} (h : c ^ 2 + s ^ 2 = 1) :
    (polarizador c s * ((1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ))).trace = 1 / 2 := by
  rw [Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul, (o_polarizador_e_projetor_de_posto_um h).2,
    smul_eq_mul, mul_one]

/-- ★★★ **NO ÂNGULO DE MIGUEL PASSA `1 − betatgl` E VOLTA `betatgl`.** O polarizador no ângulo
`θ_M = arcsin √betatgl` deixa passar `1 − betatgl` da luz polarizada no eixo e devolve `betatgl` (o que cai
no eixo ortogonal). -/
theorem no_angulo_de_miguel_passa_um_menos_betatgl {betatgl : ℝ} (h0 : 0 ≤ betatgl)
    (h1 : betatgl ≤ 1) :
    (polarizador (Real.cos (thetaMiguel betatgl)) (Real.sin (thetaMiguel betatgl))
        * polarizador 1 0).trace = ((1 - betatgl : ℝ) : ℂ)
    ∧ (polarizador (Real.cos (thetaMiguel betatgl)) (Real.sin (thetaMiguel betatgl))
        * polarizador 0 1).trace = ((betatgl : ℝ) : ℂ) := by
  have hs : Real.sin (thetaMiguel betatgl) ^ 2 = betatgl := by
    rw [sin_thetaMiguel h0 h1, Real.sq_sqrt h0]
  have hc : Real.cos (thetaMiguel betatgl) ^ 2 = 1 - betatgl := by
    linarith [Real.sin_sq_add_cos_sq (thetaMiguel betatgl)]
  refine ⟨?_, ?_⟩
  · rw [a_lei_de_malus, mul_one, mul_zero, add_zero, hc]
  · rw [a_lei_de_malus, mul_zero, mul_one, zero_add, hs]

/-! ## 3. O operador que traz muitas direções para uma -/

/-- O projetor sozinho: `ρ ↦ P₊ρP₊`. -/
def guarda (ρ : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ := projPlus * ρ * projPlus

/-- A escada sozinha: `ρ ↦ (½h₊)ρ(½h₋)`. -/
def escada (ρ : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
  ((1 / 2 : ℂ) • rootPlus) * ρ * ((1 / 2 : ℂ) • rootMinus)

/-- O operador da fronteira: os dois juntos. -/
def operadorDaFronteira (ρ : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
  guarda ρ + escada ρ

/-- `h₋` é a adjunta de `h₊`: os dois lados da escada são um par de Kraus. -/
theorem a_escada_de_descida_e_a_adjunta : rootPlusᴴ = rootMinus := by
  contas

/-- ★★ Os operadores de Kraus fecham: `P₊ᴴP₊ + (½h₊)ᴴ(½h₊) = 1` (`P₊ᴴ = P₊`, `h₊ᴴ = h₋`). -/
theorem os_kraus_fecham :
    projPlus * projPlus + ((1 / 2 : ℂ) • rootMinus) * ((1 / 2 : ℂ) • rootPlus) = 1 := by
  contas

/-- O polo oposto não tem parte no polo: `P₋P₊ = 0`. -/
theorem os_polos_sao_ortogonais : projMinus * projPlus = 0 := by
  contas

/-- O polo é estado: traço um. -/
theorem o_polo_tem_traco_um : projPlus.trace = 1 ∧ projMinus.trace = 1 := by
  refine ⟨?_, ?_⟩ <;> norm_num [Matrix.trace_fin_two, projPlus, projMinus, genK]

/-- ★★★ O projetor guarda o que já está no polo: `P₊ρP₊ = tr(P₊ρ)·P₊`. -/
theorem o_projetor_guarda_o_polo (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    guarda ρ = (projPlus * ρ).trace • projPlus := by
  unfold guarda
  contas

/-- ★★★ **A ESCADA TRAZ O POLO OPOSTO:** `(½h₊)ρ(½h₋) = tr(P₋ρ)·P₊`. -/
theorem a_escada_traz_o_polo_oposto (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    escada ρ = (projMinus * ρ).trace • projPlus := by
  unfold escada
  contas

/-- ★★★★ **O OPERADOR DA FRONTEIRA LEVA TUDO AO POLO:** `𝓕(ρ) = tr(ρ)·P₊`. -/
theorem o_operador_da_fronteira_leva_tudo_ao_polo (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    operadorDaFronteira ρ = ρ.trace • projPlus := by
  rw [operadorDaFronteira, o_projetor_guarda_o_polo, a_escada_traz_o_polo_oposto, ← add_smul,
    ← Matrix.trace_add, ← Matrix.add_mul, spectral_projections_split_the_identity.1, Matrix.one_mul]

/-- ★★★★ **O OPERADOR DA FRONTEIRA É UM PROJETOR DE POSTO UM** no espaço dos estados: idempotente,
toda imagem na reta de `P₊`, fixa `P₊`, e preserva o traço. -/
theorem o_operador_da_fronteira_e_projetor_de_posto_um :
    (∀ ρ, operadorDaFronteira (operadorDaFronteira ρ) = operadorDaFronteira ρ)
    ∧ (∀ ρ, ∃ z : ℂ, operadorDaFronteira ρ = z • projPlus)
    ∧ operadorDaFronteira projPlus = projPlus
    ∧ (∀ ρ, (operadorDaFronteira ρ).trace = ρ.trace) := by
  have hP := o_polo_tem_traco_um.1
  refine ⟨fun ρ => ?_, fun ρ => ⟨ρ.trace, o_operador_da_fronteira_leva_tudo_ao_polo ρ⟩, ?_,
    fun ρ => ?_⟩
  · rw [o_operador_da_fronteira_leva_tudo_ao_polo, o_operador_da_fronteira_leva_tudo_ao_polo,
      Matrix.trace_smul, hP, smul_eq_mul, mul_one]
  · rw [o_operador_da_fronteira_leva_tudo_ao_polo, hP, one_smul]
  · rw [o_operador_da_fronteira_leva_tudo_ao_polo, Matrix.trace_smul, hP, smul_eq_mul, mul_one]

/-- ★★★ **POR DENTRO MISTO, POR FORA PURO:** o miolo `½·1` vai ao Nome puro `P₊`. -/
theorem o_miolo_vira_o_nome :
    operadorDaFronteira ((1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)) = projPlus := by
  rw [o_operador_da_fronteira_leva_tudo_ao_polo, Matrix.trace_smul, Matrix.trace_one]
  norm_num

/-! ## Paredes -/

/-- ★★★ PAREDE: **A ESCADA SOZINHA É NILPOTENTE.** Como operação nos estados, `𝓔∘𝓔 = 0`: o gráviton
sozinho não projeta (a parede do PR 40 fica). -/
theorem so_a_escada_e_nilpotente (ρ : Matrix (Fin 2) (Fin 2) ℂ) : escada (escada ρ) = 0 := by
  rw [a_escada_traz_o_polo_oposto (escada ρ), a_escada_traz_o_polo_oposto ρ, Matrix.mul_smul,
    os_polos_sao_ortogonais, smul_zero, Matrix.trace_zero, zero_smul]

/-- ★★ PAREDE: a escada sozinha apaga o próprio polo: `𝓔(P₊) = 0`. -/
theorem a_escada_apaga_o_proprio_polo : escada projPlus = 0 := by
  rw [a_escada_traz_o_polo_oposto, os_polos_sao_ortogonais, Matrix.trace_zero, zero_smul]

/-- ★★★ PAREDE: **O PROJETOR SOZINHO PERDE O POLO OPOSTO.** `P₊P₋P₊ = 0`, e o traço um do polo oposto
se perde. -/
theorem so_o_projetor_perde_o_polo_oposto :
    guarda projMinus = 0 ∧ (guarda projMinus).trace ≠ projMinus.trace := by
  have hG : guarda projMinus = 0 := by
    rw [o_projetor_guarda_o_polo, spectral_projections_split_the_identity.2, Matrix.trace_zero,
      zero_smul]
  refine ⟨hG, ?_⟩
  rw [hG, Matrix.trace_zero, o_polo_tem_traco_um.2]
  exact zero_ne_one

/-- ★★★★ **A FRONTEIRA É O PROJETOR DE POSTO UM** (síntese). O projetor de posto um de `ℂ²` é o miolo mais o
gráviton; o operador da fronteira, feito do projetor e da escada, é o projetor de posto um nos estados e leva
o miolo ao Nome; a escada sozinha é nilpotente e o projetor sozinho perde o polo oposto. -/
theorem a_fronteira_e_o_projetor_de_posto_um :
    (∀ φ : ℝ, polarizador (Real.cos φ) (Real.sin φ) = (1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)
      + (1 / 2 : ℂ) • ((Real.cos (2 * φ) : ℂ) • hPlusC + (Real.sin (2 * φ) : ℂ) • hCrossC))
    ∧ (∀ ρ, operadorDaFronteira ρ = ρ.trace • projPlus)
    ∧ (∀ ρ, operadorDaFronteira (operadorDaFronteira ρ) = operadorDaFronteira ρ)
    ∧ operadorDaFronteira ((1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)) = projPlus
    ∧ (∀ ρ, escada (escada ρ) = 0)
    ∧ guarda projMinus = 0 :=
  ⟨o_angulo_do_polarizador_dobra, o_operador_da_fronteira_leva_tudo_ao_polo,
    o_operador_da_fronteira_e_projetor_de_posto_um.1, o_miolo_vira_o_nome, so_a_escada_e_nilpotente,
    so_o_projetor_perde_o_polo_oposto.1⟩

end

end TGLExt.OOperadorDaFronteiraEOProjetorDePostoUm
