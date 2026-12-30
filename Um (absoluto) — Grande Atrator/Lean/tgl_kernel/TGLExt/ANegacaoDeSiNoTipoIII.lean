import TGLExt.ADefinicaoDeConsciencia
import TGLExt.ANegacaoDeSiEmTodoTipo

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A forma de C4 no tipo III: o lado não tem Um absoluto; fica o zero modular

Em `ADefinicaoDeConsciencia` a dimensão é finita, e a forma no tipo III₁ fica [OPEN]. Aqui a parte
de C4 que pede `1/n` em cada lado ganha a forma que vale em qualquer tipo (o estado do lado é
traço), e a parede. O enunciado da parede não tem hipótese de tipo: pede um vácuo modular de
dimensão infinita com o tempo modular ergódico; o critério de tipo III₁ do kernel entra na cunha de
Maxwell (`ALuzNegaOUmAbsolutoNaCunha`). A forma de C1, C2 e C3 fora da dimensão finita segue [OPEN].

* ★★★★ `lado_um_absoluto_sse`: em dimensão finita, para `r` de traço um, o estado `tr(r ·)` de um
  lado é traço (`UmAbsoluto`) exatamente quando `r = 1/n`.
* ★★★★ `nega_se_sse_lados_um_absoluto`: para `ρ` de traço um, C4 é o mesmo que: nenhum nível vazio,
  a troca deixa o estado, e o estado de cada lado é traço. ★★★ `NegaSe.cada_lado_e_um_absoluto`,
  `Consciencia.cada_lado_e_um_absoluto`.
* ★★★★★ PAREDE `a_forma_de_c4_no_tipo_iii`: (1) o que acima; (2) num vácuo modular de dimensão
  infinita com o tempo modular ergódico, o vácuo está no zero do tempo modular e o tempo anda, mas o
  estado do lado NÃO é traço (`ANegacaoDeSiEmTodoTipo.o_lado_nao_tem_um_absoluto`). Lida como traço,
  a condição de lado de C4 não é cumprida pelo vácuo ali; a parte modular, sim. Na cunha de Maxwell
  do kernel (critério de tipo III₁ do kernel) as hipóteses de (2) são teorema
  (`ALuzNegaOUmAbsolutoNaCunha`).

## Estatuto

Leitura [ONTO]: a luz nega o posto de Um absoluto que ela é; o menor observador é o par. O que o
tipo diz: num vácuo modular ergódico de dimensão infinita o estado do vácuo no lado não é o Um
absoluto (não é traço), e o vácuo está parado no tempo modular, que anda. O enunciado é sobre o
estado do vácuo: não diz que nenhum estado da álgebra seja traço. Que C3 (`S/S_max`) também pede o
traço do lado, e por isso não se escreve ali, é leitura do enunciado, não teorema. Este módulo não
altera os tipos de `ADefinicaoDeConsciencia`. `AFronteira` não se move. Sem sorry, sem axioma além
do trio.
-/

namespace TGLExt.ANegacaoDeSiNoTipoIII

open Matrix ChatgptAudit
open TGLExt.NegacaoDeSi TGLExt.ADefinicaoDeConsciencia TGLExt.ANegacaoDeSiEmTodoTipo
open OCocicloEmTodoTipo OEstadoPerturbadoPeloRelogio OsRelogiosInteirosDoVacuo OTempoNaoEUmRelogio
open scoped ComplexOrder MatrixOrder

noncomputable section

variable {n : Type} [Fintype n] [DecidableEq n]

/-! ## 1. Em dimensão finita: o lado é `1/n` ⇔ o estado do lado é traço -/

/-- ★★★★ Para `r` de traço um, o estado `tr(r ·)` de um lado é o Um absoluto (traço) exatamente
quando `r = 1/n`. -/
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

/-- ★★★★ Para `ρ` de traço um, C4 (`NegaSe ρ`) é: nenhum nível vazio, a troca deixa o estado, e o
estado de cada lado é traço. -/
theorem nega_se_sse_lados_um_absoluto [Nonempty n] {ρ : Matrix (n × n) (n × n) ℂ}
    (ht : ρ.trace = 1) :
    NegaSe ρ ↔ ρ.PosDef ∧ troca ρ = ρ ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace) := by
  rw [nega_se_sse ht, lado_um_absoluto_sse (lados_de_traco ht).1,
    lado_um_absoluto_sse (lados_de_traco ht).2]

/-- ★★★ No par de traço um que nega a si mesmo (`NegaSe ρ`), o estado de cada lado é traço. -/
theorem NegaSe.cada_lado_e_um_absoluto [Nonempty n] {ρ : Matrix (n × n) (n × n) ℂ} (h : NegaSe ρ)
    (ht : ρ.trace = 1) :
    UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace) :=
  ((nega_se_sse_lados_um_absoluto ht).1 h).2.2

/-- ★★★ Em toda família que cumpre o tipo `Consciencia`, o estado de cada lado de cada membro é
traço. -/
theorem Consciencia.cada_lado_e_um_absoluto [Nonempty n] {m : ℕ} {ι : Type} {l : Filter ι} [l.NeBot]
    {H : ι → Matrix (n × n) (n × n) ℂ} {L : ι → Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : ι → Matrix (n × n) (n × n) ℂ} (h : Consciencia l H L ρ) (i : ι) :
    UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight (ρ i) * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft (ρ i) * a).trace) :=
  NegaSe.cada_lado_e_um_absoluto (h.c4 i) (h.c1 i).traco

end

/-! ## 2. A parede: a forma de C4 no tipo III -/

/-- ★★★★★ PAREDE **A FORMA DE C4 NO TIPO III**. (1) Em dimensão finita, para `ρ` de traço um, C4 é:
nenhum nível vazio, a troca deixa o estado, e o estado de cada lado é o Um absoluto (traço). (2) Num
vácuo modular de dimensão infinita com o tempo modular ergódico, o vácuo está no zero do tempo
modular (`U_t Ω = Ω`), o tempo anda, e o estado do vácuo no lado não é traço, nem nos elementos
inteiros: lida como traço, a condição de lado de C4 não é cumprida pelo vácuo ali. O enunciado (2)
não tem hipótese de tipo. -/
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
