import TGLExt.Kimi.AExecutoraSerialGF2

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Inicialização e recolha da executora serial GF(2)

A inicialização é um prefixo constante.  A recolha lê apenas a fase e o quarto símbolo (`ok`) com uma
máquina de controle finito independente da dimensão.
-/

namespace TGLExt.Kimi.AControladorSerialGF2

open Turing StateTransition
open TGLExt TGLExt.APonteAoTM2
open TGLExt.AMaquinaDoEscalonado
open TGLExt.AMorteEARessurreicao
open TGLExt.OSolverGF2
open TGLExt.Kimi.AEspectroDaFormulaAfim
open TGLExt.Kimi.AMaquinaDoDecisorGF2
open TGLExt.Kimi.ABackendBooleanoGF2
open TGLExt.Kimi.AAdaptadorUniformeGF2
open TGLExt.Kimi.AExecutoraSerialGF2
open CLRS.Chapter34.Turing.PolyBuilder
open GoalPNP.FiniteReturnScan

/-- Prefixo do estado inicial: candidato vazio e posição zero não emitem células variáveis. -/
def prefixoSerial : List SimboloE :=
  [faseParaE .valorPivo, simboloDeBit false, simboloDeBit (bitDeZ 0),
    simboloDeBit true, SimboloE.sep, SimboloE.sep, SimboloE.sep]

theorem codificaSerial_inicial (w : List SimboloE) :
    codificaSerial (estadoSerialInicial w) = prefixoSerial ++ w := by
  rfl

/-- Prefixo constante seguido da palavra de entrada. -/
noncomputable def maquinaDoPrefixoSerial :
    TM2ComputableInPolyTime (id : List SimboloE → List SimboloE) id
      (fun w => prefixoSerial ++ w) := by
  let C := constante_computaEmTempoPolinomial prefixoSerial
  let I := Fronteira418.identidadeComoPalavra (id : List SimboloE → List SimboloE)
  exact juntaE C I

theorem map_simboloParaE_eParaSimbolo (w : List SimboloE) :
    (w.map eParaSimbolo).map simboloParaE = w := by
  induction w with
  | nil => rfl
  | cons x w ih => simp [simboloParaE_eParaSimbolo, ih]

/-- A inicializadora uniforme, do pacote no alfabeto compartilhado ao estado serial. -/
noncomputable def inicializadorSerial :
    TM2ComputableInPolyTime codificaPacoteUniforme codificaSerial
      (fun q => estadoSerialInicial (pacoteBackend q)) := by
  let I := Fronteira418.identidadeComoPalavra codificaPacoteUniforme
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch I
    (listMap_computableInPolyTime simboloParaE))
  let B' : TM2ComputableInPolyTime codificaPacoteUniforme id
      (fun q => pacoteBackend q) :=
    TGLExt.AOrdemFielNaFita.trocaSaida B (fun q => by
      exact map_simboloParaE_eParaSimbolo (pacoteBackend q))
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch B'
    maquinaDoPrefixoSerial)
  exact TGLExt.AOrdemFielNaFita.trocaSaida C (fun q => codificaSerial_inicial (pacoteBackend q))

/-- Estado finito da recolha: fase, `ok`, índice entre os quatro campos e parada local. -/
structure EstadoVeredito where
  fase : Option FaseGF2
  ok : Bool
  indice : Fin 4
  terminou : Bool
  deriving Fintype

def bitDeE : SimboloE → Bool
  | .b1 => true
  | _ => false

@[simp] theorem bitDeE_simboloDeBit (b : Bool) : bitDeE (simboloDeBit b) = b := by
  cases b <;> rfl

def proximoIndice (i : Fin 4) : Fin 4 := ⟨min 3 (i.val + 1), by omega⟩

def passoVeredito (s : EstadoVeredito) (x : SimboloE) : EstadoVeredito :=
  if s.terminou then s
  else if s.indice.val = 0 then
    { s with fase := some (faseDeE x), indice := ⟨1, by omega⟩ }
  else if s.indice.val = 3 then
    { s with ok := bitDeE x, terminou := true }
  else { s with indice := proximoIndice s.indice }

def estadoVereditoInicial : EstadoVeredito where
  fase := none
  ok := false
  indice := 0
  terminou := false

def vereditoDeLeitura (s : EstadoVeredito) : Option Bool :=
  some (decide (s.fase = some FaseGF2.final) && s.ok)

def leitorVeredito : Reader EstadoVeredito Bool where
  start := estadoVereditoInicial
  advance s x := passoVeredito s (simboloParaE x)
  verdict := vereditoDeLeitura

theorem fold_veredito_terminado (w : List Simbolo) (s : EstadoVeredito)
    (ht : s.terminou = true) :
    w.foldl leitorVeredito.advance s = s := by
  induction w generalizing s with
  | nil => rfl
  | cons x w ih =>
      simp only [List.foldl_cons]
      rw [show leitorVeredito.advance s x = s by simp [leitorVeredito, passoVeredito, ht]]
      exact ih s ht

/-- Depois dos quatro campos fixos, a fase e `ok` já foram lidos e o resto é ignorado. -/
theorem read_leitorVeredito (s : EstadoSerialGF2) :
    leitorVeredito.read ((codificaSerial s).map eParaSimbolo) = some (vereditoSerial s) := by
  let rest := [SimboloE.sep] ++ (s.candidato.map simboloDeBit) ++ [SimboloE.sep] ++
    List.replicate s.pos SimboloE.tick ++ [SimboloE.sep] ++ s.restantes
  have hword : codificaSerial s =
      [faseParaE s.fase, simboloDeBit s.valor, simboloDeBit (bitDeZ s.paridade),
        simboloDeBit s.ok] ++ rest := by
    rfl
  rw [hword]
  simp only [Reader.read, List.map_append, List.map_cons, List.map_nil, List.foldl_append,
    List.foldl_cons, List.foldl_nil]
  simp [leitorVeredito, passoVeredito, proximoIndice, simboloParaE_eParaSimbolo,
    faseDeE_faseParaE, bitDeE_simboloDeBit, estadoVereditoInicial]
  generalize (rest.map eParaSimbolo) = w
  induction w with
  | nil => simp [vereditoDeLeitura, vereditoSerial]
  | cons x w ih =>
      simp only [List.foldl_cons]
      simpa [vereditoDeLeitura, vereditoSerial] using ih

/-- A recolha da resposta é uma TM2 linear de controle finito. -/
noncomputable def finalizadorSerial :
    TM2ComputableInPolyTime (fun s => (codificaSerial s).map eParaSimbolo)
      TM2Comp.boolEncoding vereditoSerial := by
  let R := leitorVeredito.onEncoding
    (fun s : EstadoSerialGF2 => (codificaSerial s).map eParaSimbolo)
    (fun s => some (vereditoSerial s)) (fun s => read_leitorVeredito s)
  exact TGLExt.AOrdemFielNaFita.trocaSaida R (fun s => by simp [TM2Comp.boolEncoding])

/-- Transporte do estado serial ao alfabeto da recolha, sem alterar o valor de alto nível. -/
noncomputable def mapaSerial :
    TM2ComputableInPolyTime codificaSerial (fun s => (codificaSerial s).map eParaSimbolo) id := by
  let I := Fronteira418.identidadeComoPalavra codificaSerial
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch I
    (listMap_computableInPolyTime eParaSimbolo))
  exact TGLExt.AOrdemFielNaFita.trocaSaida C (fun _ => rfl)

/-- Única operação ainda necessária: o passo serial com todos os dados na fita. -/
def MaquinaDoPassoSerialGF2 : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSerial codificaSerial passoSerial)

/-- O passo serial fecha o pós-processador uniforme pela iteração polinomial genérica. -/
theorem posProcessador_de_maquinaPasso :
    MaquinaDoPassoSerialGF2 → PosProcessadorUniformeGF2 := by
  rintro ⟨M⟩
  let L := Classical.choice
    (TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial M SimboloE.sep 1
      (fun s => codificaSerial_passo_le s))
  let C₁ := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch inicializadorSerial L)
  let C₂ := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ mapaSerial)
  let C₃ := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch C₂ finalizadorSerial)
  refine ⟨TGLExt.AOrdemFielNaFita.trocaSaida C₃ (fun q => ?_)⟩
  simp only [Function.comp_def, id_eq]
  exact congrArg TM2Comp.boolEncoding (vereditoSerial_no_relogio q)

/-- E, pela ponte já provada, o mesmo passo fecha o adaptador uniforme. -/
theorem adaptadorUniforme_de_maquinaPasso :
    MaquinaDoPassoSerialGF2 → AdaptadorUniformeDoBackendGF2 :=
  fun h => adaptadorUniforme_de_posProcessador (posProcessador_de_maquinaPasso h)

#print axioms inicializadorSerial
#print axioms posProcessador_de_maquinaPasso
#print axioms adaptadorUniforme_de_maquinaPasso
#print MaquinaDoPassoSerialGF2

end TGLExt.Kimi.AControladorSerialGF2
