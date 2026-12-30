import TGLExt.OLacoDoPomboDadoOPasso

set_option autoImplicit false

/-!
# A tabela do veredito na fita

O controle lê no máximo seis símbolos e retém apenas seus seis bits de positividade.
Prefixos curtos produzem `sep`; entradas completas são avaliadas pela tabela pura e
têm o sufixo drenado antes da parada.
-/

namespace TGLExt.TabelaDoVeredito

open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open CLRS.Chapter34.Turing.PolyBuilder

/-- O único símbolo emitido pela tabela, extraído do codec já existente. -/
def simboloDaTabela (a f v o d e : Bool) : Simbolo :=
  (codificaVeredito (tabelaDoVeredito a f v o d e)).headD Simbolo.sep

/-- Os seis bits são todo o estado de controle variável. -/
inductive TabelaLabel : Type
  | l0
  | l1 (a : Bool)
  | l2 (a f : Bool)
  | l3 (a f v : Bool)
  | l4 (a f v o : Bool)
  | l5 (a f v o d : Bool)
  | emite (a f v o d e : Bool)
  | drena | fim | curto
  deriving DecidableEq, Fintype

/-- Máquina de controle finito da tabela; nenhum símbolo cru é guardado. -/
def tabelaProgram : Program Simbolo Simbolo where
  Label := TabelaLabel
  main := .l0
  op
    | .l0 => .popInput .curto (fun a => .l1 (sinalPositivo a))
    | .l1 a => .popInput .curto (fun f => .l2 a (sinalPositivo f))
    | .l2 a f => .popInput .curto (fun v => .l3 a f (sinalPositivo v))
    | .l3 a f v => .popInput .curto (fun o => .l4 a f v (sinalPositivo o))
    | .l4 a f v o => .popInput .curto (fun d => .l5 a f v o (sinalPositivo d))
    | .l5 a f v o d => .popInput .curto (fun e => .emite a f v o d (sinalPositivo e))
    | .emite a f v o d e => .pushOutput (simboloDaTabela a f v o d e) .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .curto => .pushOutput .sep .fim

/-- Configuração sem trabalho nem contadores auxiliares. -/
def tabelaCfg (rotulo : TabelaLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg tabelaProgram :=
  { initialCfg tabelaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem tabela_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- A drenagem consome todo o sufixo e termina com o buffer limpo. -/
private theorem tabela_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step tabelaProgram))^[entrada.length + 1]
      (some (tabelaCfg .drena entrada saida buffer)) =
      some (tabelaCfg .fim [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 =
        (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step tabelaProgram))^[1]
          (some (tabelaCfg .drena (a :: entrada) saida buffer)) =
          some (tabelaCfg .drena entrada saida (some a)) := by rfl
      exact tabela_compor (flip Option.bind (step tabelaProgram)) h1 (ih (some a))

/-- Execução de uma entrada completa.  A prova final analisa apenas os seis bits,
não os oito símbolos possíveis em cada posição. -/
def tabelaNaFita_run_suffix (a f v o d e : Simbolo) (rest : List Simbolo) :
    EvalsToInTime (step tabelaProgram)
      (initialCfg tabelaProgram (a :: f :: v :: o :: d :: e :: rest))
      (some (haltCfg tabelaProgram (tabelaNaFita (a :: f :: v :: o :: d :: e :: rest))))
      (rest.length + 9) := by
  have h7 : (flip Option.bind (step tabelaProgram))^[7]
      (some (initialCfg tabelaProgram (a :: f :: v :: o :: d :: e :: rest))) =
      some (tabelaCfg .drena rest
        [simboloDaTabela (sinalPositivo a) (sinalPositivo f) (sinalPositivo v)
          (sinalPositivo o) (sinalPositivo d) (sinalPositivo e)] (some e)) := by rfl
  have hD := tabela_drena_eval rest
    [simboloDaTabela (sinalPositivo a) (sinalPositivo f) (sinalPositivo v)
      (sinalPositivo o) (sinalPositivo d) (sinalPositivo e)] (some e)
  have hZ : (flip Option.bind (step tabelaProgram))^[1]
      (some (tabelaCfg .fim []
        [simboloDaTabela (sinalPositivo a) (sinalPositivo f) (sinalPositivo v)
          (sinalPositivo o) (sinalPositivo d) (sinalPositivo e)] none)) =
      some (haltCfg tabelaProgram
        [simboloDaTabela (sinalPositivo a) (sinalPositivo f) (sinalPositivo v)
          (sinalPositivo o) (sinalPositivo d) (sinalPositivo e)]) := by rfl
  have h := tabela_compor (flip Option.bind (step tabelaProgram))
    (tabela_compor (flip Option.bind (step tabelaProgram)) h7 hD) hZ
  have hclock : 1 + (rest.length + 1 + 7) = rest.length + 9 := by omega
  rw [hclock] at h
  refine ⟨⟨rest.length + 9, ?_⟩, le_rfl⟩
  cases ha : sinalPositivo a <;>
    cases hf : sinalPositivo f <;>
    cases hv : sinalPositivo v <;>
    cases ho : sinalPositivo o <;>
    cases hd : sinalPositivo d <;>
    cases he : sinalPositivo e <;>
    simpa [tabelaNaFita, simboloDaTabela, tabelaDoVeredito, codificaVeredito,
      ha, hf, hv, ho, hd, he] using h

/-- Relógio uniforme: os prefixos curtos usam `n+3`; os completos também, pois
seis leituras, emissão, drenagem e parada custam `|rest|+9`. -/
def tabelaNaFitaSteps (entrada : List Simbolo) : ℕ := entrada.length + 3

/-- Execução em toda palavra, inclusive todos os prefixos com menos de seis itens. -/
def tabelaNaFita_run_all (entrada : List Simbolo) :
    EvalsToInTime (step tabelaProgram)
      (initialCfg tabelaProgram entrada)
      (some (haltCfg tabelaProgram (tabelaNaFita entrada)))
      (tabelaNaFitaSteps entrada) := by
  cases entrada with
  | nil => exact ⟨⟨3, by rfl⟩, le_rfl⟩
  | cons a rest =>
      cases rest with
      | nil => exact ⟨⟨4, by rfl⟩, le_rfl⟩
      | cons f rest =>
          cases rest with
          | nil => exact ⟨⟨5, by rfl⟩, le_rfl⟩
          | cons v rest =>
              cases rest with
              | nil => exact ⟨⟨6, by rfl⟩, le_rfl⟩
              | cons o rest =>
                  cases rest with
                  | nil => exact ⟨⟨7, by rfl⟩, le_rfl⟩
                  | cons d rest =>
                      cases rest with
                      | nil => exact ⟨⟨8, by rfl⟩, le_rfl⟩
                      | cons e rest =>
                          simpa [tabelaNaFitaSteps] using tabelaNaFita_run_suffix a f v o d e rest

/-- O relógio escolhido é exatamente a cota linear declarada. -/
theorem tabelaNaFitaSteps_le (entrada : List Simbolo) :
    tabelaNaFitaSteps entrada ≤ entrada.length + 3 := by
  rfl

/-- TM2 de tempo polinomial de uma palavra `w` a `tabelaNaFita w`, com a identidade nas duas
pontas. -/
noncomputable def tabelaNaFita_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id TGLExt.OLacoDoPomboDadoOPasso.tabelaNaFita := by
  let tempo : Polynomial ℕ := Polynomial.X + 3
  refine
    { tm := compile tabelaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro entrada
  have h := compile_evalsToInTime tabelaProgram (tabelaNaFita_run_all entrada)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile tabelaProgram)
      entrada (some (tabelaNaFita entrada)) (tabelaNaFitaSteps entrada) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_ofNat, Polynomial.eval_X] using
    tabelaNaFitaSteps_le entrada

end TGLExt.TabelaDoVeredito
