import TGLExt.Kimi.APaddingCandidatoGF2
import TGLExt.Kimi.AEscritaPontualGF2
import TGLExt.Kimi.AConstanteGenerica

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Leitura dos campos fixos do estado serial

Um leitor linear guarda fase, valor, paridade e bit de sucesso, além da primeira letra do resto.
Todos esses dados pertencem a tipos finitos.  O veredito pode portanto ser qualquer função desses
campos, sem colocar o candidato ou a posição no controle da máquina.
-/

namespace TGLExt.Kimi.ALeitorDosCamposSerialGF2

open Turing StateTransition
open TGLExt TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open TGLExt.AMaquinaDoEscalonado TGLExt.AOrdemFielNaFita TGLExt.AMorteEARessurreicao
open TGLExt.OSolverGF2 TGLExt.OSolverGF2_Parte4
open TGLExt.Kimi.ABackendBooleanoGF2 TGLExt.Kimi.AExecutoraSerialGF2
open TGLExt.Kimi.AControladorSerialGF2
open GoalPNP.FiniteReturnScan

/-- Os campos finitos disponíveis para uma decisão ou para a emissão de um símbolo. -/
structure DadosFixos where
  fase : FaseGF2
  valor : Bool
  paridade : ZMod 2
  ok : Bool
  head : Option SimboloE

/-- Dados finitos lidos de um estado serial completo. -/
def dadosFixos (s : EstadoSerialGF2) : DadosFixos where
  fase := s.fase
  valor := s.valor
  paridade := s.paridade
  ok := s.ok
  head := s.restantes.head?

/-- Etapas finitas do reconhecimento dos três campos delimitados. -/
inductive ModoCampos where
  | fase | valor | paridade | ok | separador | candidato | posicao | resto
  deriving DecidableEq, Fintype

/-- Estado finito completo do leitor. -/
structure EstadoCampos where
  modo : ModoCampos
  fase : FaseGF2
  valor : Bool
  paridade : ZMod 2
  ok : Bool
  head : Option SimboloE

/-- Empacotamento finito usado pelo leitor. -/
def equivEstadoCampos : EstadoCampos ≃
    (ModoCampos × FaseGF2 × Bool × ZMod 2 × Bool × Option SimboloE) where
  toFun s := (s.modo, s.fase, s.valor, s.paridade, s.ok, s.head)
  invFun t := ⟨t.1, t.2.1, t.2.2.1, t.2.2.2.1, t.2.2.2.2.1, t.2.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance : Fintype EstadoCampos := Fintype.ofEquiv _ equivEstadoCampos.symm

def zDeBool : Bool → ZMod 2
  | false => 0
  | true => 1

theorem zDeBool_bitDeZ (z : ZMod 2) : zDeBool (bitDeZ z) = z := by
  rcases zmod2_exaustivo z with rfl | rfl <;> rfl

def inicioCampos : EstadoCampos where
  modo := .fase
  fase := .valorPivo
  valor := false
  paridade := 0
  ok := false
  head := none

/-- Transição do leitor; somente a primeira letra do resto é guardada. -/
def avancaCampos (s : EstadoCampos) (x : Simbolo) : EstadoCampos :=
  let xE := simboloParaE x
  match s.modo with
  | .fase => { s with modo := .valor, fase := faseDeE xE }
  | .valor => { s with modo := .paridade, valor := bitDeE xE }
  | .paridade => { s with modo := .ok, paridade := zDeBool (bitDeE xE) }
  | .ok => { s with modo := .separador, ok := bitDeE xE }
  | .separador => { s with modo := .candidato }
  | .candidato =>
      if xE = SimboloE.sep then { s with modo := .posicao } else s
  | .posicao =>
      if xE = SimboloE.sep then { s with modo := .resto } else s
  | .resto =>
      if s.head = none then { s with head := some xE } else s

/-- Leitor genérico de uma função dos campos finitos. -/
def leitorFixos {A : Type} (p : DadosFixos → A) : Reader EstadoCampos A where
  start := inicioCampos
  advance := avancaCampos
  verdict s := some (p ⟨s.fase, s.valor, s.paridade, s.ok, s.head⟩)

/-- Os bits do candidato não mudam o modo de leitura. -/
theorem fold_candidato_campos (w : List Bool) (s : EstadoCampos)
    (hm : s.modo = .candidato) :
    (w.map (fun b => eParaSimbolo (simboloDeBit b))).foldl avancaCampos s = s := by
  induction w generalizing s with
  | nil => rfl
  | cons b w ih =>
      simp only [List.map_cons, List.foldl_cons]
      have hfirst : avancaCampos s (eParaSimbolo (simboloDeBit b)) = s := by
        cases b <;> simp [avancaCampos, hm, simboloParaE_eParaSimbolo, simboloDeBit]
      rw [hfirst]
      exact ih s hm

/-- As marcas da posição não mudam o modo de leitura. -/
theorem fold_posicao_campos (k : ℕ) (s : EstadoCampos) (hm : s.modo = .posicao) :
    (List.replicate k Simbolo.tick).foldl avancaCampos s = s := by
  induction k generalizing s with
  | zero => rfl
  | succ k ih =>
      rw [List.replicate_succ, List.foldl_cons]
      have hfirst : avancaCampos s Simbolo.tick = s := by
        simp [avancaCampos, hm, simboloParaE]
      rw [hfirst]
      exact ih s hm

/-- Os separadores fazem avançar exatamente uma etapa. -/
theorem avanca_candidato_sep (s : EstadoCampos) (hm : s.modo = .candidato) :
    avancaCampos s Simbolo.sep = { s with modo := .posicao } := by
  simp [avancaCampos, hm, simboloParaE]

theorem avanca_posicao_sep (s : EstadoCampos) (hm : s.modo = .posicao) :
    avancaCampos s Simbolo.sep = { s with modo := .resto } := by
  simp [avancaCampos, hm, simboloParaE]

/-- Depois de guardar uma cabeça, o resto inteiro é ignorado. -/
theorem fold_resto_preenchido (w : List SimboloE) (s : EstadoCampos) (x : SimboloE)
    (hm : s.modo = .resto) (hh : s.head = some x) :
    (w.map eParaSimbolo).foldl avancaCampos s = s := by
  induction w generalizing s with
  | nil => rfl
  | cons y w ih =>
      simp only [List.map_cons, List.foldl_cons]
      have hfirst : avancaCampos s (eParaSimbolo y) = s := by
        simp [avancaCampos, hm, hh]
      rw [hfirst]
      exact ih s hm hh

/-- O leitor do resto guarda exatamente `head?`. -/
theorem fold_resto_campos (w : List SimboloE) (s : EstadoCampos)
    (hm : s.modo = .resto) (hh : s.head = none) :
    (w.map eParaSimbolo).foldl avancaCampos s = { s with head := w.head? } := by
  cases w with
  | nil => cases s; simp_all
  | cons x w =>
      simp only [List.map_cons, List.foldl_cons, List.head?_cons]
      have hfirst : avancaCampos s (eParaSimbolo x) = { s with head := some x } := by
        simp [avancaCampos, hm, hh, simboloParaE_eParaSimbolo]
      rw [hfirst]
      exact fold_resto_preenchido w { s with head := some x } x (by simp [hm]) rfl

/-- A leitura completa recupera os quatro campos e a cabeça do resto. -/
theorem read_leitorFixos {A : Type} (p : DadosFixos → A) (s : EstadoSerialGF2) :
    (leitorFixos p).read ((codificaSerial s).map eParaSimbolo) = some (p (dadosFixos s)) := by
  simp only [Reader.read, leitorFixos, codificaSerial, List.map_append, List.map_cons,
    List.map_nil, List.map_map, List.map_replicate, Function.comp_def, List.foldl_append]
  simp only [show eParaSimbolo SimboloE.sep = Simbolo.sep from rfl,
    show eParaSimbolo SimboloE.tick = Simbolo.tick from rfl]
  let sc : EstadoCampos :=
    { modo := .candidato, fase := s.fase, valor := s.valor, paridade := s.paridade,
      ok := s.ok, head := none }
  have hprefix :
      ([eParaSimbolo (faseParaE s.fase), eParaSimbolo (simboloDeBit s.valor),
        eParaSimbolo (simboloDeBit (bitDeZ s.paridade)), eParaSimbolo (simboloDeBit s.ok),
        Simbolo.sep].foldl avancaCampos inicioCampos) = sc := by
    simp [avancaCampos, inicioCampos, simboloParaE_eParaSimbolo, faseDeE_faseParaE,
      zDeBool_bitDeZ, sc]
  rw [hprefix]
  simp only [List.foldl_cons, List.foldl_nil]
  rw [fold_candidato_campos _ sc rfl, avanca_candidato_sep sc rfl,
    fold_posicao_campos _ { sc with modo := .posicao } rfl,
    avanca_posicao_sep { sc with modo := .posicao } rfl,
    fold_resto_campos _ _ rfl rfl]
  rfl

/-- Uma decisão Booleana qualquer dos campos fixos é computável em tempo linear. -/
noncomputable def classeDosFixos (p : DadosFixos → Bool) :
    TM2ComputableInPolyTime (fun s => (codificaSerial s).map eParaSimbolo)
      TM2Comp.boolEncoding (fun s => p (dadosFixos s)) := by
  let R := (leitorFixos p).onEncoding
    (fun s : EstadoSerialGF2 => (codificaSerial s).map eParaSimbolo)
    (fun s => some (p (dadosFixos s))) (fun s => read_leitorFixos p s)
  exact trocaSaida R (fun s => by
    cases p (dadosFixos s) <;> simp [TM2Comp.boolEncoding])

/-- Um símbolo calculado dos campos fixos, emitido como palavra de comprimento um. -/
noncomputable def simboloDosFixos (p : DadosFixos → Simbolo) :
    TM2ComputableInPolyTime (fun s => (codificaSerial s).map eParaSimbolo) id
      (fun s => [p (dadosFixos s)]) := by
  let R := (leitorFixos p).onEncoding
    (fun s : EstadoSerialGF2 => (codificaSerial s).map eParaSimbolo)
    (fun s => some (p (dadosFixos s))) (fun s => read_leitorFixos p s)
  exact trocaSaida R (fun _ => rfl)

#print axioms read_leitorFixos
#print axioms classeDosFixos
#print axioms simboloDosFixos

end TGLExt.Kimi.ALeitorDosCamposSerialGF2
