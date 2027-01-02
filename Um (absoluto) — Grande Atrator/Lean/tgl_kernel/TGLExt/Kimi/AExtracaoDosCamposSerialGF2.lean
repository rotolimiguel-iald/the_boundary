import TGLExt.Kimi.ALeitorDosCamposSerialGF2

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Extração dos campos variáveis do estado serial

Três controladores lineares extraem o candidato, a posição unária e a cauda do resto.  Os campos são
reconhecidos pelos três separadores da codificação; nenhuma informação variável entra no controle.
-/

namespace TGLExt.Kimi.AExtracaoDosCamposSerialGF2

open Turing StateTransition
open TGLExt TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open TGLExt.AMaquinaDoEscalonado TGLExt.AOrdemFielNaFita TGLExt.AConferenciaIncremental
open TGLExt.Kimi.ABackendBooleanoGF2 TGLExt.Kimi.AExecutoraSerialGF2
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- Alfabeto comum, sem mudar o estado serial de alto nível. -/
def codificaSerialS (s : EstadoSerialGF2) : List Simbolo := (codificaSerial s).map eParaSimbolo

/-- A injeção dos bits do candidato coincide com sua codificação Booleana usual. -/
theorem map_candidato_codifica (w : List Bool) :
    w.map (fun b => eParaSimbolo (simboloDeBit b)) = codificaBits w := by
  induction w with
  | nil => rfl
  | cons b w ih =>
      cases b <;> simp [codificaBits, simboloDeBit, eParaSimbolo]

/-- Forma explícita por campos da codificação no alfabeto compartilhado. -/
theorem codificaSerialS_campos (s : EstadoSerialGF2) :
    codificaSerialS s =
      [eParaSimbolo (faseParaE s.fase), eParaSimbolo (simboloDeBit s.valor),
        eParaSimbolo (simboloDeBit (bitDeZ s.paridade)), eParaSimbolo (simboloDeBit s.ok),
        Simbolo.sep] ++ codificaBits s.candidato ++ [Simbolo.sep] ++
        List.replicate s.pos Simbolo.tick ++ [Simbolo.sep] ++ s.restantes.map eParaSimbolo := by
  simp only [codificaSerialS, codificaSerial, List.map_append, List.map_cons, List.map_nil,
    List.map_map, List.map_replicate, Function.comp_def, map_candidato_codifica,
    show eParaSimbolo SimboloE.sep = Simbolo.sep from rfl,
    show eParaSimbolo SimboloE.tick = Simbolo.tick from rfl]

/-- Etapas compartilhadas pelos três extratores. -/
inductive ModoExtracao where
  | fase | valor | paridade | ok | separador | candidato | posicao | resto | pronto | copiaResto
  deriving DecidableEq, Fintype

/-- Avanço fixo comum aos cinco primeiros símbolos. -/
def acaoPrefixoExtracao : ModoExtracao → Simbolo → Option Simbolo × ModoExtracao
  | .fase, _ => (none, .valor)
  | .valor, _ => (none, .paridade)
  | .paridade, _ => (none, .ok)
  | .ok, _ => (none, .separador)
  | .separador, _ => (none, .candidato)
  | m, _ => (none, m)

/-- Extrai somente o candidato. -/
def specCandidatoSerial : MapaComEstadoSpec ModoExtracao where
  initial := .fase
  action
    | .candidato, .sep => (none, .pronto)
    | .candidato, x => (some x, .candidato)
    | m, x => acaoPrefixoExtracao m x

/-- Extrai somente as marcas da posição. -/
def specPosicaoSerial : MapaComEstadoSpec ModoExtracao where
  initial := .fase
  action
    | .candidato, .sep => (none, .posicao)
    | .candidato, _ => (none, .candidato)
    | .posicao, .sep => (none, .pronto)
    | .posicao, x => (some x, .posicao)
    | m, x => acaoPrefixoExtracao m x

/-- Despreza a cabeça do resto e copia sua cauda. -/
def specCaudaSerial : MapaComEstadoSpec ModoExtracao where
  initial := .fase
  action
    | .candidato, .sep => (none, .posicao)
    | .candidato, _ => (none, .candidato)
    | .posicao, .sep => (none, .resto)
    | .posicao, _ => (none, .posicao)
    | .resto, _ => (none, .copiaResto)
    | .copiaResto, x => (some x, .copiaResto)
    | m, x => acaoPrefixoExtracao m x

/-- Um extrator no modo final drena qualquer sufixo sem emitir. -/
theorem reescreve_pronto_extracao (spec : MapaComEstadoSpec ModoExtracao)
    (h : ∀ x, spec.action .pronto x = (none, .pronto)) (R : List Simbolo) :
    reescreveComEstadoDe spec .pronto R = [] := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe]
      simp only [h]
      exact ih

theorem candidatoSerial_trechos (fase : Simbolo) (valor paridade ok : Simbolo)
    (w : List Bool) (k : ℕ) (rest : List Simbolo) :
    reescreveComEstadoDe specCandidatoSerial .fase
      ([fase, valor, paridade, ok, Simbolo.sep] ++ codificaBits w ++ [Simbolo.sep] ++
        List.replicate k Simbolo.tick ++ [Simbolo.sep] ++ rest) = codificaBits w := by
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specCandidatoSerial .fase .valor fase _ rfl]
  rw [reescreve_um specCandidatoSerial .valor .paridade valor _ rfl]
  rw [reescreve_um specCandidatoSerial .paridade .ok paridade _ rfl]
  rw [reescreve_um specCandidatoSerial .ok .separador ok _ rfl]
  rw [reescreve_um specCandidatoSerial .separador .candidato Simbolo.sep _ rfl]
  simp only [List.append_assoc]
  rw [reescreve_copia specCandidatoSerial .candidato (codificaBits w) _ (by
      intro x hx
      rcases List.mem_map.mp hx with ⟨b, _, rfl⟩
      cases b <;> rfl)]
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specCandidatoSerial .candidato .pronto Simbolo.sep _ rfl]
  rw [reescreve_pronto_extracao specCandidatoSerial (fun _ => rfl), List.append_nil]

theorem posicaoSerial_trechos (fase : Simbolo) (valor paridade ok : Simbolo)
    (w : List Bool) (k : ℕ) (rest : List Simbolo) :
    reescreveComEstadoDe specPosicaoSerial .fase
      ([fase, valor, paridade, ok, Simbolo.sep] ++ codificaBits w ++ [Simbolo.sep] ++
        List.replicate k Simbolo.tick ++ [Simbolo.sep] ++ rest) =
      List.replicate k Simbolo.tick := by
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specPosicaoSerial .fase .valor fase _ rfl]
  rw [reescreve_um specPosicaoSerial .valor .paridade valor _ rfl]
  rw [reescreve_um specPosicaoSerial .paridade .ok paridade _ rfl]
  rw [reescreve_um specPosicaoSerial .ok .separador ok _ rfl]
  rw [reescreve_um specPosicaoSerial .separador .candidato Simbolo.sep _ rfl]
  simp only [List.append_assoc]
  rw [reescreve_pula specPosicaoSerial .candidato (codificaBits w) _ (by
      intro x hx
      rcases List.mem_map.mp hx with ⟨b, _, rfl⟩
      cases b <;> rfl)]
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specPosicaoSerial .candidato .posicao Simbolo.sep _ rfl]
  rw [reescreve_copia specPosicaoSerial .posicao (List.replicate k Simbolo.tick)
    (Simbolo.sep :: rest) (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl)]
  rw [reescreve_um specPosicaoSerial .posicao .pronto Simbolo.sep _ rfl]
  rw [reescreve_pronto_extracao specPosicaoSerial (fun _ => rfl), List.append_nil]

theorem caudaSerial_trechos (fase : Simbolo) (valor paridade ok : Simbolo)
    (w : List Bool) (k : ℕ) (rest : List Simbolo) :
    reescreveComEstadoDe specCaudaSerial .fase
      ([fase, valor, paridade, ok, Simbolo.sep] ++ codificaBits w ++ [Simbolo.sep] ++
        List.replicate k Simbolo.tick ++ [Simbolo.sep] ++ rest) = rest.tail := by
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specCaudaSerial .fase .valor fase _ rfl]
  rw [reescreve_um specCaudaSerial .valor .paridade valor _ rfl]
  rw [reescreve_um specCaudaSerial .paridade .ok paridade _ rfl]
  rw [reescreve_um specCaudaSerial .ok .separador ok _ rfl]
  rw [reescreve_um specCaudaSerial .separador .candidato Simbolo.sep _ rfl]
  simp only [List.append_assoc]
  rw [reescreve_pula specCaudaSerial .candidato (codificaBits w) _ (by
      intro x hx
      rcases List.mem_map.mp hx with ⟨b, _, rfl⟩
      cases b <;> rfl)]
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specCaudaSerial .candidato .posicao Simbolo.sep _ rfl]
  rw [reescreve_pula specCaudaSerial .posicao (List.replicate k Simbolo.tick)
    (Simbolo.sep :: rest) (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl)]
  rw [reescreve_um specCaudaSerial .posicao .resto Simbolo.sep _ rfl]
  cases rest with
  | nil => rfl
  | cons x rest =>
      rw [reescreve_um specCaudaSerial .resto .copiaResto x rest rfl]
      simpa [reescreveComEstadoDe] using
        (reescreve_copia specCaudaSerial .copiaResto rest [] (fun _ _ => rfl))

theorem candidatoSerial_correto (s : EstadoSerialGF2) :
    reescreveComEstado specCandidatoSerial (codificaSerialS s) = codificaBits s.candidato := by
  rw [codificaSerialS_campos]
  exact candidatoSerial_trechos _ _ _ _ _ _ _

theorem posicaoSerial_correto (s : EstadoSerialGF2) :
    reescreveComEstado specPosicaoSerial (codificaSerialS s) = List.replicate s.pos Simbolo.tick := by
  rw [codificaSerialS_campos]
  exact posicaoSerial_trechos _ _ _ _ _ _ _

theorem caudaSerial_correto (s : EstadoSerialGF2) :
    reescreveComEstado specCaudaSerial (codificaSerialS s) = s.restantes.tail.map eParaSimbolo := by
  rw [codificaSerialS_campos]
  simpa [reescreveComEstado, specCaudaSerial] using caudaSerial_trechos _ _ _ _ _ _ _

/-- Candidato extraído em tempo linear. -/
noncomputable def maquinaCandidatoSerial :
    TM2ComputableInPolyTime codificaSerialS id (fun s => codificaBits s.candidato) :=
  trocaSaida (naEntrada codificaSerialS (mapa specCandidatoSerial)) candidatoSerial_correto

/-- Posição unária extraída em tempo linear. -/
noncomputable def maquinaPosicaoSerial :
    TM2ComputableInPolyTime codificaSerialS id (fun s => List.replicate s.pos Simbolo.tick) :=
  trocaSaida (naEntrada codificaSerialS (mapa specPosicaoSerial)) posicaoSerial_correto

/-- Cauda do resto extraída em tempo linear. -/
noncomputable def maquinaCaudaSerial :
    TM2ComputableInPolyTime codificaSerialS id (fun s => s.restantes.tail.map eParaSimbolo) :=
  trocaSaida (naEntrada codificaSerialS (mapa specCaudaSerial)) caudaSerial_correto

#print axioms candidatoSerial_correto
#print axioms posicaoSerial_correto
#print axioms caudaSerial_correto

end TGLExt.Kimi.AExtracaoDosCamposSerialGF2
