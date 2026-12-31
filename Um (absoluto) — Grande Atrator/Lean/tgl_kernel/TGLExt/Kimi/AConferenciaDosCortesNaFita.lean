import TGLExt.AOrdemFielNaFita
import TGLExt.ARealimentacaoDaRodada
import TGLExt.Fronteira418.GuardaResposta
import TGLExt.AEscolhaDaOrdemNaoMoveAFronteira

set_option autoImplicit false

/-!
# A conferência dos cortes por iteração

O estado contém a entrada original `(f,w,σ)`, a resposta parcial e o índice `k` do próximo corte.
A entrada original permanece intacta; cada passo confere `inverteAsPrimeiras w σ k`, acrescenta `k`
por um e faz a disjunção com a resposta anterior. A repetição de índices em `σ` não altera essa
semântica, pois cada palavra é calculada diretamente por `σ.take k`.

A codificação do estado é a guarda binária, seguida de `codificaConferencia` e de `k` marcas. Cada
passo acrescenta exatamente uma marca. Depois do corte `|σ|`, todos os candidatos repetem o corte
final, e portanto a resposta não muda.
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- O tipo da entrada da conferência. -/
abbrev EntradaConferencia := FormulaCrua × (List Bool × List ℕ)

/-- O estado da conferência: guarda, entrada preservada e próximo índice. -/
abbrev EstadoConferencia := Bool × (EntradaConferencia × ℕ)

/-- A guarda, a entrada e as marcas unárias do próximo índice. -/
def codificaEstadoConferencia (s : EstadoConferencia) : List Simbolo :=
  (codificaSaida s.1).map bitParaSimbolo ++
    codificaConferencia s.2.1 ++ List.replicate s.2.2 Simbolo.tick

/-- A palavra do corte `k` da entrada preservada. -/
def palavraDoCorte (p : EntradaConferencia) (k : ℕ) : List Bool :=
  inverteAsPrimeiras p.2.1 p.2.2 k

/-- A resposta parcial dos cortes anteriores a `k`. -/
def respostaDaConferenciaAte (p : EntradaConferencia) (k : ℕ) : Bool :=
  (List.range k).any fun j => verificaNaFita p.1 (palavraDoCorte p j)

/-- O estado inicial tem guarda falsa e próximo índice zero. -/
def estadoInicialConferencia (p : EntradaConferencia) : EstadoConferencia :=
  (false, (p, 0))

/-- O estado esperado depois de `k` iterações. -/
def estadoConferenciaApos (p : EntradaConferencia) (k : ℕ) : EstadoConferencia :=
  (respostaDaConferenciaAte p k, (p, k))

/-- O passo confere o corte atual, acumula a resposta e incrementa o próximo índice. -/
def passoDaConferencia (s : EstadoConferencia) : EstadoConferencia :=
  let p := s.2.1
  let k := s.2.2
  (s.1 || verificaNaFita p.1 (palavraDoCorte p k), (p, k + 1))

/-- A iteração do passo produz o estado com a resposta parcial e o índice correspondentes. -/
theorem iterado_passoDaConferencia (p : EntradaConferencia) (k : ℕ) :
    passoDaConferencia^[k] (estadoInicialConferencia p) = estadoConferenciaApos p k := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply', ih]
      simp [passoDaConferencia, estadoConferenciaApos, respostaDaConferenciaAte,
        List.range_succ]

/-- O passo acrescenta exatamente uma célula à codificação do estado. -/
theorem codificaEstadoConferencia_passo_length (s : EstadoConferencia) :
    (codificaEstadoConferencia (passoDaConferencia s)).length ≤
      (codificaEstadoConferencia s).length + 1 := by
  simp [codificaEstadoConferencia, passoDaConferencia, codificaSaida,
    List.length_append]
  omega

/-- Se `k` ultrapassa o comprimento de `σ`, o corte é o corte final. -/
theorem palavraDoCorte_ge (p : EntradaConferencia) {k : ℕ} (hk : p.2.2.length ≤ k) :
    palavraDoCorte p k = palavraDoCorte p p.2.2.length := by
  unfold palavraDoCorte inverteAsPrimeiras
  rw [List.take_of_length_le hk, List.take_length]

/-- A resposta depois dos `|σ| + 1` cortes é `confereOsCortes`. -/
theorem respostaDaConferenciaAte_final (p : EntradaConferencia) :
    respostaDaConferenciaAte p (p.2.2.length + 1) = confereOsCortes p.1 p.2.1 p.2.2 := by
  rfl

/-- Acrescentar cortes depois do corte final não altera a resposta da conferência. -/
theorem respostaDaConferenciaAte_de_numero_maior (p : EntradaConferencia) {m : ℕ}
    (hm : p.2.2.length + 1 ≤ m) :
    respostaDaConferenciaAte p m = confereOsCortes p.1 p.2.1 p.2.2 := by
  rw [← respostaDaConferenciaAte_final p]
  apply Bool.eq_iff_iff.mpr
  simp only [respostaDaConferenciaAte, List.any_eq_true, List.mem_range]
  constructor
  · rintro ⟨j, hj, hver⟩
    by_cases hjσ : j < p.2.2.length + 1
    · exact ⟨j, hjσ, hver⟩
    · have hjle : p.2.2.length ≤ j := by omega
      refine ⟨p.2.2.length, by omega, ?_⟩
      rw [← palavraDoCorte_ge p hjle]
      exact hver
  · rintro ⟨j, hj, hver⟩
    exact ⟨j, lt_of_lt_of_le hj hm, hver⟩

/-- A lista codificada de índices tem pelo menos uma célula por índice. -/
theorem codificaIndices_length_inferior (σ : List ℕ) :
    σ.length ≤ (codificaIndices σ).length := by
  induction σ with
  | nil => rfl
  | cons i σ ih =>
      rw [codificaIndices_cons, List.length_append]
      simp only [List.length_cons, List.length_replicate]
      omega

/-- A codificação da entrada tem pelo menos uma célula por índice de `σ`. -/
theorem codificaConferencia_length_inferior (p : EntradaConferencia) :
    p.2.2.length ≤ (codificaConferencia p).length := by
  obtain ⟨f, w, σ⟩ := p
  rw [codificaConferencia_em_partes]
  simp only [List.length_append, List.length_cons, List.length_nil]
  have h := codificaIndices_length_inferior σ
  omega

/-- O estado inicial tem uma célula a mais que a entrada. -/
theorem codificaEstadoConferencia_inicial_length (p : EntradaConferencia) :
    (codificaEstadoConferencia (estadoInicialConferencia p)).length =
      (codificaConferencia p).length + 1 := by
  simp [codificaEstadoConferencia, estadoInicialConferencia, codificaSaida]

/-- A inicialização é o empilhamento de uma célula `zero` antes da entrada. -/
noncomputable def inicializadorDaConferencia :
    TM2ComputableInPolyTime codificaConferencia codificaEstadoConferencia
      estadoInicialConferencia where
  tm := TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo [Simbolo.zero]
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun p := by
    have h := TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo_run
      [Simbolo.zero] (codificaConferencia p)
    change TM2OutputsInTime
      (TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo [Simbolo.zero])
      ((codificaConferencia p).map id)
      (some ((codificaEstadoConferencia (estadoInicialConferencia p)).map id)) _
    simp only [List.map_id_fun, Polynomial.eval_one]
    simpa [codificaEstadoConferencia, estadoInicialConferencia, codificaSaida,
      bitParaSimbolo] using h

/-- Uma guarda booleana permanece inalterada durante o restante da varredura. -/
theorem guarda_preservada (b : Bool) (w : List Simbolo) :
    (guardaDriver.pass (some b) w).1 = some b := by
  induction w with
  | nil => rfl
  | cons _ w ih => exact ih

/-- A varredura do estado lê a guarda escrita na primeira célula. -/
theorem guardaDriver_pass_estado (s : EstadoConferencia) :
    (guardaDriver.pass guardaDriver.start (codificaEstadoConferencia s)).1 = some s.1 := by
  obtain ⟨b, p, k⟩ := s
  cases b <;> exact guarda_preservada _ _

/-- A execução da varredura do estado termina na guarda. -/
def guarda_estado_run (s : EstadoConferencia) :
    guardaDriver.Runs guardaDriver.start (codificaEstadoConferencia s) s.1 1 := by
  apply GoalPNP.RepeatedSweepTM2.Driver.Runs.stop
  rw [guardaDriver_pass_estado]
  rfl

/-- A leitura da guarda do estado é polinomial. -/
noncomputable def guardaDoEstadoConferencia :
    TM2ComputableInPolyTime codificaEstadoConferencia Turing.TM2Comp.boolEncoding Prod.fst where
  tm := guardaDriver.machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun s := by
    have run := GoalPNP.RepeatedSweepTM2.Driver.outputs (d := guardaDriver)
      (guarda_estado_run s)
    change TM2OutputsInTime guardaDriver.machine
      (List.map id (codificaEstadoConferencia s))
      (some (List.map id (Turing.TM2Comp.boolEncoding s.1))) _
    simp only [List.map_id]
    refine { run with steps_le_m := ?_ }
    simpa [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
      Polynomial.eval_ofNat] using run.steps_le_m

/-- A realização do passo da conferência sobre a codificação de guarda, entrada e contador. -/
def MaquinaDoPassoDaConferencia : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaEstadoConferencia codificaEstadoConferencia
    passoDaConferencia)

/-- Com a máquina do passo, a iteração genérica e a leitura da guarda realizam a conferência. -/
theorem conferencia_dos_cortes_com_passo
    (hM : MaquinaDoPassoDaConferencia) : ConferenciaDosCortesNaFita := by
  obtain ⟨M⟩ := hM
  have hc : ∀ s : EstadoConferencia,
      (codificaEstadoConferencia (passoDaConferencia s)).length ≤
        (codificaEstadoConferencia s).length + 1 :=
    codificaEstadoConferencia_passo_length
  obtain ⟨L⟩ := TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    M Simbolo.sep 1 hc
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch inicializadorDaConferencia L
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ guardaDoEstadoConferencia
  refine ⟨trocaSaida C₂ (fun p => ?_)⟩
  simp only [Function.comp_def]
  rw [iterado_passoDaConferencia]
  have hm : p.2.2.length + 1 ≤
      (codificaEstadoConferencia (estadoInicialConferencia p)).length + 1 := by
    rw [codificaEstadoConferencia_inicial_length]
    have h := codificaConferencia_length_inferior p
    omega
  change [respostaDaConferenciaAte p
    ((codificaEstadoConferencia (estadoInicialConferencia p)).length + 1)] =
      [confereOsCortes p.1 p.2.1 p.2.2]
  rw [respostaDaConferenciaAte_de_numero_maior p hm]

#print axioms iterado_passoDaConferencia
#print axioms respostaDaConferenciaAte_de_numero_maior
#print axioms codificaConferencia_length_inferior
#print axioms inicializadorDaConferencia
#print axioms guardaDoEstadoConferencia
#print axioms conferencia_dos_cortes_com_passo

end TGLExt.AOrdemFielNaFita
