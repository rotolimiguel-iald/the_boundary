import TGLExt.Kimi.AExtracaoDosCamposSerialGF2

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# O passo serial GF(2) inteiro na fita

As operações prontas de consulta, escrita e preenchimento são roteadas aos campos delimitados do
estado serial.  Seleções Booleanas usam somente os campos finitos; a saída é remontada na mesma
codificação.  Não há construção de normalização neste módulo.
-/

namespace TGLExt.Kimi.APassoSerialNaFitaGF2

open Turing StateTransition
open TGLExt TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open TGLExt.AMaquinaDoEscalonado TGLExt.AOrdemFielNaFita TGLExt.AConferenciaIncremental
open TGLExt.OSolverGF2 TGLExt.AMorteEARessurreicao
open TGLExt.Kimi.ABackendBooleanoGF2 TGLExt.Kimi.AExecutoraSerialGF2
open TGLExt.Kimi.AControladorSerialGF2 TGLExt.Kimi.AConsultaPontualGF2
open TGLExt.Kimi.AAdaptadorUniformeGF2
open TGLExt.Kimi.AEscritaPontualGF2 TGLExt.Kimi.APaddingCandidatoGF2
open TGLExt.Kimi.ALeitorDosCamposSerialGF2 TGLExt.Kimi.AExtracaoDosCamposSerialGF2
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- Próxima fase, com o resto vazio tratado como identidade. -/
def proximaFase (d : DadosFixos) : FaseGF2 :=
  match d.head with
  | none => d.fase
  | some x =>
      match d.fase, x with
      | .valorPivo, .v0 | .valorPivo, .v1 => .mascaraPivo
      | .valorPivo, .fim => .mascaraOriginal
      | .mascaraPivo, .b0 | .mascaraPivo, .b1 => .mascaraPivo
      | .mascaraPivo, .tick => .posicaoPivo
      | .mascaraPivo, .sep => .valorPivo
      | .posicaoPivo, .tick => .posicaoPivo
      | .posicaoPivo, .sep => .valorPivo
      | .mascaraOriginal, .b0 | .mascaraOriginal, .b1 => .mascaraOriginal
      | .mascaraOriginal, .v0 | .mascaraOriginal, .v1 => .separadorOriginal
      | .mascaraOriginal, .fim => .final
      | .separadorOriginal, .sep => .mascaraOriginal
      | .final, _ => .final
      | .erro, _ => .erro
      | _, _ => .erro

/-- O valor só muda na leitura de um valor de pivô. -/
def proximoValor (d : DadosFixos) : Bool :=
  match d.fase, d.head with
  | .valorPivo, some .v0 => false
  | .valorPivo, some .v1 => true
  | _, _ => d.valor

/-- O sucesso acumulado é comparado com a paridade ao final de cada máscara original. -/
def proximoOk (d : DadosFixos) : Bool :=
  match d.fase, d.head with
  | .mascaraOriginal, some .v0 => d.ok && decide (d.paridade = 0)
  | .mascaraOriginal, some .v1 => d.ok && decide (d.paridade = 1)
  | _, _ => d.ok

/-- Paridade calculada sem a contribuição possível do bit consultado. -/
def paridadeBase (d : DadosFixos) : ZMod 2 :=
  match d.fase, d.head with
  | .valorPivo, some .fim => 0
  | .separadorOriginal, some .sep => 0
  | _, _ => d.paridade

/-- Caso em que um bit verdadeiro do candidato altera a paridade. -/
def classeParidade (d : DadosFixos) : Bool :=
  decide (d.fase = .mascaraOriginal ∧ d.head = some SimboloE.b1)

/-- A paridade final depende da consulta somente no caso acima. -/
def proximaParidade (s : EstadoSerialGF2) : ZMod 2 :=
  if classeParidade (dadosFixos s) then
    if s.candidato[s.pos]?.getD false then (dadosFixos s).paridade + 1
    else paridadeBase (dadosFixos s)
  else paridadeBase (dadosFixos s)

/-- Classes das três atualizações possíveis do candidato. -/
def classePadding (d : DadosFixos) : Bool :=
  decide (d.fase = .mascaraPivo ∧ (d.head = some SimboloE.b0 ∨ d.head = some SimboloE.b1))

def classeEscritaZero (d : DadosFixos) : Bool :=
  decide (d.fase = .mascaraPivo ∧ d.head = some SimboloE.sep)

def classeEscritaPos (d : DadosFixos) : Bool :=
  decide (d.fase = .posicaoPivo ∧ d.head = some SimboloE.sep)

/-- Candidato depois de um passo. -/
def proximoCandidato (s : EstadoSerialGF2) : List Bool :=
  if classePadding (dadosFixos s) then garanteCandidato s.candidato s.pos
  else if classeEscritaZero (dadosFixos s) then s.candidato.set 0 s.valor
  else if classeEscritaPos (dadosFixos s) then s.candidato.set s.pos s.valor
  else s.candidato

/-- Classes das três atualizações possíveis da posição. -/
def classeIncrementa (d : DadosFixos) : Bool :=
  decide
    ((d.fase = .mascaraPivo ∧ (d.head = some SimboloE.b0 ∨ d.head = some SimboloE.b1)) ∨
      (d.fase = .posicaoPivo ∧ d.head = some SimboloE.tick) ∨
      (d.fase = .mascaraOriginal ∧ (d.head = some SimboloE.b0 ∨ d.head = some SimboloE.b1)))

def classePosUm (d : DadosFixos) : Bool :=
  decide (d.fase = .mascaraPivo ∧ d.head = some SimboloE.tick)

def classePosZero (d : DadosFixos) : Bool :=
  decide
    ((d.fase = .valorPivo ∧
        (d.head = some SimboloE.v0 ∨ d.head = some SimboloE.v1 ∨ d.head = some SimboloE.fim)) ∨
      (d.fase = .mascaraPivo ∧ d.head = some SimboloE.sep) ∨
      (d.fase = .posicaoPivo ∧ d.head = some SimboloE.sep) ∨
      (d.fase = .separadorOriginal ∧ d.head = some SimboloE.sep))

/-- Posição depois de um passo. -/
def proximaPosicao (s : EstadoSerialGF2) : ℕ :=
  if classeIncrementa (dadosFixos s) then s.pos + 1
  else if classePosUm (dadosFixos s) then 1
  else if classePosZero (dadosFixos s) then 0
  else s.pos

/-- Estado inteiro calculado pelas operações de campo. -/
def passoPorCampos (s : EstadoSerialGF2) : EstadoSerialGF2 where
  fase := proximaFase (dadosFixos s)
  candidato := proximoCandidato s
  valor := proximoValor (dadosFixos s)
  pos := proximaPosicao s
  paridade := proximaParidade s
  ok := proximoOk (dadosFixos s)
  restantes := s.restantes.tail

/-- A decomposição em campos é exatamente o passo puro já provado. -/
theorem passoPorCampos_eq (s : EstadoSerialGF2) : passoPorCampos s = passoSerial s := by
  cases s with
  | mk fase candidato valor pos paridade ok restantes =>
      cases restantes with
      | nil =>
          simp [passoPorCampos, passoSerial, dadosFixos, proximaFase, proximoValor, proximoOk,
            paridadeBase, proximaParidade, proximoCandidato, proximaPosicao, classeParidade,
            classePadding, classeEscritaZero, classeEscritaPos, classeIncrementa, classePosUm,
            classePosZero]
      | cons x rest =>
          cases fase <;> cases x <;>
            simp [passoPorCampos, passoSerial, passoSerialSimbolo, fechaPivoSerial, dadosFixos,
              proximaFase, proximoValor, proximoOk, paridadeBase, proximaParidade,
              proximoCandidato, proximaPosicao, classeParidade, classePadding,
              classeEscritaZero, classeEscritaPos, classeIncrementa, classePosUm, classePosZero] <;>
            try rfl
          all_goals split <;> simp

/-- Conversão de um bit da fita compartilhada de volta ao alfabeto serial. -/
theorem simboloParaE_bitParaSimbolo (b : Bool) :
    simboloParaE (bitParaSimbolo b) = simboloDeBit b := by
  cases b <;> rfl

/-- Reversão da codificação do candidato para o alfabeto serial. -/
theorem map_codificaBits_serial (w : List Bool) :
    (codificaBits w).map simboloParaE = w.map simboloDeBit := by
  rw [← map_candidato_codifica, List.map_map]
  simp [Function.comp_def, simboloParaE_eParaSimbolo]

/-- Palavra constante sobre qualquer estado serial codificado. -/
noncomputable def constanteSerial (w : List Simbolo) :
    TM2ComputableInPolyTime codificaSerialS id (fun _ => w) := by
  letI : Inhabited Simbolo := ⟨Simbolo.zero⟩
  exact naEntrada codificaSerialS (AConstanteGenerica.constante_computaEmTempoPolinomial w)

/-- Sufixo fixo no alfabeto compartilhado, por duas reversões e um prefixo. -/
noncomputable def sufixoS (u : List Simbolo) :
    TM2ComputableInPolyTime (id : List Simbolo → List Simbolo) id (fun L => L ++ u) := by
  let R := reverse_computableInPolyTime (Γ := Simbolo)
  let A := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch R (prefixo u.reverse))
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A R)
  exact trocaSaida B (fun L => by simp [Function.comp_def, List.reverse_append])

/-- Valor atual como o primeiro símbolo da entrada de escrita. -/
noncomputable def maquinaValorSerial :
    TM2ComputableInPolyTime codificaSerialS id (fun s => [bitParaSimbolo s.valor]) :=
  simboloDosFixos (fun d => bitParaSimbolo d.valor)

/-- Entrada `posição / candidato` para consulta e preenchimento. -/
noncomputable def maquinaPosCand :
    TM2ComputableInPolyTime codificaSerialS
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      (fun s => (s.pos, s.candidato)) :=
  trocaSaida (junta maquinaPosicaoSerial maquinaCandidatoSerial) (fun _ => rfl)

/-- Consulta do candidato na posição serial atual. -/
noncomputable def maquinaConsultaSerial :
    TM2ComputableInPolyTime codificaSerialS TM2Comp.boolEncoding
      (fun s => s.candidato[s.pos]?.getD false) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaPosCand consultaBooleana_computaEmTempoPolinomial)
  exact trocaSaida C (fun _ => rfl)

/-- Preenchimento do candidato na posição serial atual. -/
noncomputable def maquinaPaddingSerial :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => codificaBits (garanteCandidato s.candidato s.pos)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaPosCand paddingCandidato_computaEmTempoPolinomial)
  exact trocaSaida C (fun _ => rfl)

/-- Entrada da escrita na posição corrente. -/
noncomputable def maquinaEntradaEscritaPos :
    TM2ComputableInPolyTime codificaSerialS entradaEscrita
      (fun s => (s.valor, s.pos, s.candidato)) := by
  let A := junta maquinaValorSerial (junta maquinaPosicaoSerial maquinaCandidatoSerial)
  exact trocaSaida A (fun _ => rfl)

/-- Escrita na posição corrente. -/
noncomputable def maquinaEscritaPos :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => codificaBits (s.candidato.set s.pos s.valor)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaEntradaEscritaPos escritaPontual_computaEmTempoPolinomial)
  exact trocaSaida C (fun _ => rfl)

/-- Entrada da escrita na posição zero. -/
noncomputable def maquinaEntradaEscritaZero :
    TM2ComputableInPolyTime codificaSerialS entradaEscrita
      (fun s => (s.valor, 0, s.candidato)) := by
  let A := junta maquinaValorSerial (junta (constanteSerial []) maquinaCandidatoSerial)
  exact trocaSaida A (fun _ => rfl)

/-- Escrita na posição zero. -/
noncomputable def maquinaEscritaZero :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => codificaBits (s.candidato.set 0 s.valor)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaEntradaEscritaZero escritaPontual_computaEmTempoPolinomial)
  exact trocaSaida C (fun _ => rfl)

/-- Candidato atualizado, escolhido entre preenchimento, duas escritas e identidade. -/
noncomputable def maquinaProximoCandidato :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => codificaBits (proximoCandidato s)) := by
  let E := Fronteira418.selecaoEntreMaquinas (classeDosFixos classeEscritaPos)
    maquinaEscritaPos maquinaCandidatoSerial encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let D := Fronteira418.selecaoEntreMaquinas (classeDosFixos classeEscritaZero)
    maquinaEscritaZero E encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let A := Fronteira418.selecaoEntreMaquinas (classeDosFixos classePadding)
    maquinaPaddingSerial D encodeSimbolo decodeSimbolo decode_encodeSimbolo
  exact trocaSaida A (fun s => by
    by_cases hp : classePadding (dadosFixos s) = true
    · simp [proximoCandidato, hp]
    · by_cases hz : classeEscritaZero (dadosFixos s) = true
      · simp [proximoCandidato, hp, hz]
      · by_cases hi : classeEscritaPos (dadosFixos s) = true <;>
          simp [proximoCandidato, hp, hz, hi])

/-- Paridade sem a contribuição do candidato. -/
noncomputable def maquinaParidadeBase :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => [bitParaSimbolo (bitDeZ (paridadeBase (dadosFixos s)))]) :=
  simboloDosFixos (fun d => bitParaSimbolo (bitDeZ (paridadeBase d)))

/-- Paridade com uma unidade adicionada. -/
noncomputable def maquinaParidadeToggle :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => [bitParaSimbolo (bitDeZ (s.paridade + 1))]) :=
  simboloDosFixos (fun d => bitParaSimbolo (bitDeZ (d.paridade + 1)))

/-- Paridade atualizada pela consulta condicional. -/
noncomputable def maquinaProximaParidade :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => [bitParaSimbolo (bitDeZ (proximaParidade s))]) := by
  let T := Fronteira418.selecaoEntreMaquinas maquinaConsultaSerial
    maquinaParidadeToggle maquinaParidadeBase encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let A := Fronteira418.selecaoEntreMaquinas (classeDosFixos classeParidade)
    T maquinaParidadeBase encodeSimbolo decodeSimbolo decode_encodeSimbolo
  exact trocaSaida A (fun s => by
    by_cases hp : classeParidade (dadosFixos s) = true
    · by_cases hb : s.candidato[s.pos]?.getD false = true
      · simp only [if_pos hp, if_pos hb, proximaParidade]
        rfl
      · simp [proximaParidade, hp, hb]
    · simp [proximaParidade, hp])

/-- Posição incrementada em unário. -/
noncomputable def maquinaPosIncrementa :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => List.replicate (s.pos + 1) Simbolo.tick) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaPosicaoSerial (sufixoS [Simbolo.tick]))
  exact trocaSaida C (fun s => by simp [List.replicate_succ'])

/-- Posição atualizada por incremento, valor um, valor zero ou identidade. -/
noncomputable def maquinaProximaPosicao :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => List.replicate (proximaPosicao s) Simbolo.tick) := by
  let Z := Fronteira418.selecaoEntreMaquinas (classeDosFixos classePosZero)
    (constanteSerial []) maquinaPosicaoSerial encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let U := Fronteira418.selecaoEntreMaquinas (classeDosFixos classePosUm)
    (constanteSerial [Simbolo.tick]) Z encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let A := Fronteira418.selecaoEntreMaquinas (classeDosFixos classeIncrementa)
    maquinaPosIncrementa U encodeSimbolo decodeSimbolo decode_encodeSimbolo
  exact trocaSaida A (fun s => by
    by_cases hi : classeIncrementa (dadosFixos s) = true
    · simp [proximaPosicao, hi]
    · by_cases hu : classePosUm (dadosFixos s) = true
      · simp [proximaPosicao, hi, hu]
      · by_cases hz : classePosZero (dadosFixos s) = true <;>
          simp [proximaPosicao, hi, hu, hz])

/-- Próxima fase, valor e sucesso como campos de um símbolo. -/
noncomputable def maquinaProximaFase :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => [eParaSimbolo (faseParaE (proximaFase (dadosFixos s)))]) :=
  simboloDosFixos (fun d => eParaSimbolo (faseParaE (proximaFase d)))

noncomputable def maquinaProximoValor :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => [bitParaSimbolo (proximoValor (dadosFixos s))]) :=
  simboloDosFixos (fun d => bitParaSimbolo (proximoValor d))

noncomputable def maquinaProximoOk :
    TM2ComputableInPolyTime codificaSerialS id
      (fun s => [bitParaSimbolo (proximoOk (dadosFixos s))]) :=
  simboloDosFixos (fun d => bitParaSimbolo (proximoOk d))

/-- Remontagem de todos os campos e retorno ao alfabeto serial. -/
noncomputable def maquinaPassoSerialS :
    TM2ComputableInPolyTime codificaSerialS codificaSerial passoSerial := by
  let J := junta maquinaProximaFase (junta maquinaProximoValor
    (junta maquinaProximaParidade (junta maquinaProximoOk
      (junta (constanteSerial [Simbolo.sep]) (junta maquinaProximoCandidato
        (junta (constanteSerial [Simbolo.sep]) (junta maquinaProximaPosicao
          (junta (constanteSerial [Simbolo.sep]) maquinaCaudaSerial))))))))
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch J
    (listMap_computableInPolyTime simboloParaE))
  exact trocaSaida C (fun s => by
    rw [← passoPorCampos_eq]
    simp [Function.comp_def, passoPorCampos, codificaSerial, List.map_append, List.map_cons,
      List.map_map, List.map_replicate, simboloParaE_eParaSimbolo,
      simboloParaE_bitParaSimbolo, map_codificaBits_serial, List.append_assoc,
      show simboloParaE Simbolo.sep = SimboloE.sep from rfl,
      show simboloParaE Simbolo.tick = SimboloE.tick from rfl])

/-- O passo serial completo, da codificação serial à mesma codificação. -/
noncomputable def maquinaPassoSerial :
    TM2ComputableInPolyTime codificaSerial codificaSerial passoSerial := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    mapaSerial maquinaPassoSerialS)
  exact trocaSaida C (fun _ => rfl)

/-- Fechamento da operação que estava isolada no controlador. -/
theorem MaquinaDoPassoSerialGF2_prova : MaquinaDoPassoSerialGF2 := ⟨maquinaPassoSerial⟩

noncomputable def posProcessadorSerial : PosProcessadorUniformeGF2 :=
  posProcessador_de_maquinaPasso MaquinaDoPassoSerialGF2_prova

noncomputable def adaptadorUniformeSerial : AdaptadorUniformeDoBackendGF2 :=
  adaptadorUniforme_de_maquinaPasso MaquinaDoPassoSerialGF2_prova

#print axioms maquinaPassoSerial
#print axioms posProcessadorSerial
#print axioms adaptadorUniformeSerial

end TGLExt.Kimi.APassoSerialNaFitaGF2
