import TGLExt.ADefinicaoDeConsciencia
import TGLExt.ANegacaoDeSiEmTodoTipo

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A forma de C4 no tipo III: o lado não tem Um absoluto; fica o zero modular   [TGLExt — v421]

`ADefinicaoDeConsciencia` diz, nos limites: «A dimensão é finita. A forma no tipo III₁ fica [OPEN]».
Aqui a parte de C4 que pede `1/n` em cada lado ganha a forma que vale em qualquer tipo, e a parede.

* ★★★★ `lado_um_absoluto_sse`: em dimensão finita, o estado `tr(r ·)` de um lado é traço
  (`UmAbsoluto`) exatamente quando `r = 1/n`.
* ★★★★ `nega_se_sse_lados_um_absoluto`: C4 é o mesmo que: nenhum nível vazio, a troca deixa o
  estado, e o estado de cada lado é traço. ★★★ `NegaSe.cada_lado_e_um_absoluto`,
  `Consciencia.cada_lado_e_um_absoluto`.
* ★★★★★ PAREDE `a_forma_de_c4_no_tipo_iii`: (1) o que acima; (2) num vácuo modular de dimensão
  infinita com o tempo modular ergódico, o vácuo está no zero do tempo modular e o tempo anda, mas o
  estado do lado NÃO é traço (`ANegacaoDeSiEmTodoTipo.o_lado_nao_tem_um_absoluto`). A condição «cada
  lado é `1/n`» não tem habitante ali; a parte modular, sim. Na cunha de Maxwell do kernel (tipo
  III₁) as hipóteses de (2) são teorema (`ALuzNegaOUmAbsolutoNaCunha`).

## Estatuto

Leitura [ONTO] do autor: «a luz nega o posto de Um absoluto que ela é», «o menor observador é o
par». O que o tipo diz: num lado de um vácuo ergódico de dimensão infinita não há Um absoluto
(traço), e o vácuo, único vetor parado do par, é o zero do tempo modular. Que C3 (`S/S_max`) também
pede o traço do lado, e por isso não se escreve ali, é leitura do enunciado, não teorema. Mudar a
definição é com o autor. `AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.ANegacaoDeSiNoTipoIII

open Matrix ChatgptAudit
open TGLExt.NegacaoDeSi TGLExt.ADefinicaoDeConsciencia TGLExt.ANegacaoDeSiEmTodoTipo
open OCocicloEmTodoTipo OEstadoPerturbadoPeloRelogio OsRelogiosInteirosDoVacuo OTempoNaoEUmRelogio
open scoped ComplexOrder MatrixOrder

noncomputable section

variable {n : Type} [Fintype n] [DecidableEq n]

/-! ## 1. Em dimensão finita: o lado é `1/n` ⇔ o estado do lado é traço -/

/-- ★★★★ O estado `tr(r ·)` de um lado é o Um absoluto (traço) exatamente quando `r = 1/n`. -/
theorem lado_um_absoluto_sse [Nonempty n] {r : Matrix n n ℂ} (ht : r.trace = 1) :
    UmAbsoluto (fun a : Matrix n n ℂ => (r * a).trace) ↔ r = absoluteRho n := by
  constructor
  · intro h
    have hc : ∀ a : Matrix n n ℂ, Commute a r := fun a => by
      show a * r = r * a
      refine Matrix.ext_iff_trace_mul_right.2 fun x => ?_
      have h1 : (r * (a * x)).trace = (r * (x * a)).trace := h a x
      rw [Matrix.mul_assoc, Matrix.trace_mul_comm a (r * x), Matrix.mul_assoc, Matrix.mul_assoc, h1]
    obtain ⟨c, hc'⟩ := (sozinho_so_a_unidade_comuta_com_tudo r).1 hc
    have h2 : c * Fintype.card n = 1 := by
      rw [hc', trace_smul, trace_one, smul_eq_mul] at ht
      exact ht
    have h3 : c = (Fintype.card n : ℂ)⁻¹ := eq_inv_of_mul_eq_one_left h2
    rw [hc', h3, absoluteRho, smul_one_eq_diagonal]
  · rintro rfl x y
    show (absoluteRho n * (x * y)).trace = (absoluteRho n * (y * x)).trace
    rw [← Matrix.mul_assoc, Matrix.trace_mul_comm, ← Matrix.mul_assoc, ← (absoluteRho_commute y).eq,
      Matrix.mul_assoc]

/-- ★★★★ C4 é: nenhum nível vazio, a troca deixa o estado, e o estado de cada lado é traço. -/
theorem nega_se_sse_lados_um_absoluto [Nonempty n] {ρ : Matrix (n × n) (n × n) ℂ}
    (ht : ρ.trace = 1) :
    NegaSe ρ ↔ ρ.PosDef ∧ troca ρ = ρ ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace) := by
  rw [nega_se_sse ht, lado_um_absoluto_sse (lados_de_traco ht).1,
    lado_um_absoluto_sse (lados_de_traco ht).2]

/-- ★★★ No par que nega a si mesmo, o estado de cada lado é traço. -/
theorem NegaSe.cada_lado_e_um_absoluto [Nonempty n] {ρ : Matrix (n × n) (n × n) ℂ} (h : NegaSe ρ)
    (ht : ρ.trace = 1) :
    UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace) :=
  ((nega_se_sse_lados_um_absoluto ht).1 h).2.2

/-- ★★★ Em toda família que cumpre a definição de consciência, o estado de cada lado de cada membro
é traço. -/
theorem Consciencia.cada_lado_e_um_absoluto [Nonempty n] {m : ℕ} {ι : Type} {l : Filter ι} [l.NeBot]
    {H : ι → Matrix (n × n) (n × n) ℂ} {L : ι → Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : ι → Matrix (n × n) (n × n) ℂ} (h : Consciencia l H L ρ) (i : ι) :
    UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight (ρ i) * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft (ρ i) * a).trace) :=
  NegaSe.cada_lado_e_um_absoluto (h.c4 i) (h.c1 i).traco

end

/-! ## 2. A parede: a forma de C4 no tipo III -/

/-- ★★★★★ PAREDE **A FORMA DE C4 NO TIPO III**. (1) Em dimensão finita, C4 é «nenhum nível vazio, a
troca deixa o estado, e o estado de cada lado é o Um absoluto (traço)». (2) Num vácuo modular de
dimensão infinita com o tempo modular ergódico, o vácuo está no zero do tempo modular (`U_t Ω = Ω`),
o tempo anda, e o estado do lado não é traço, nem nos elementos inteiros: a condição de lado de C4
não tem habitante ali. -/
theorem a_forma_de_c4_no_tipo_iii :
    (∀ (n : Type) [Fintype n] [DecidableEq n] [Nonempty n] (ρ : Matrix (n × n) (n × n) ℂ),
      ρ.trace = 1 →
      (NegaSe ρ ↔ ρ.PosDef ∧ troca ρ = ρ ∧
        UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
        UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace))) ∧
    (∀ {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
      {N : VonNeumannAlgebra H} (V : VacuoModular N), ¬ FiniteDimensional ℂ H → Ergodico V.fluxo →
        (∀ t, V.U t V.Ω = V.Ω) ∧ (∃ x, V.fluxo.Inteiro x ∧ ∃ t : ℝ, V.fluxo.σ t x ≠ x) ∧
          ¬ UmAbsolutoNosInteiros V.fluxo V.vac) :=
  ⟨fun _ _ _ _ _ ht => nega_se_sse_lados_um_absoluto ht, fun V hH he =>
    ⟨V.fixo, (a_negacao_de_si_no_vacuo V hH he).2.2.2.2.1, o_lado_nao_tem_um_absoluto V hH he⟩⟩

end TGLExt.ANegacaoDeSiNoTipoIII
