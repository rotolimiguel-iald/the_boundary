import TGLExt.Kimi.AEscreverEspectroAfim
import TGLExt.Kimi.AResumoDaClausulaNaFita
import TGLExt.CaudaDaFormula
import TGLExt.Fronteira418.SelecaoEntreMaquinas
import TGLExt.Kimi.AEscritorDaFitaEspectroAfimClock

set_option autoImplicit false

/-!
# O escritor incondicional da fita do espectro afim

A construção é dividida em duas partes: um laço existente produz os bits de tautologia das
cláusulas; uma máquina com contadores lê a fórmula e esses bits e escreve as máscaras. A largura é
`nomesDaFita f`, preservada em um contador enquanto cada cláusula é processada.

Nenhuma alteração é feita no tradutor semântico ou no módulo `AEscreverEspectroAfim`.
-/

namespace TGLExt.Kimi.AEscritorDaFitaEspectroAfim

open Turing StateTransition
open TGLExt TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.Kimi.AEspectroDaFormulaAfim TGLExt.Kimi.AEscreverEspectroAfim
open TGLExt.Kimi.AResumoDaClausulaNaFita
open TGLExt.AConferenciaIncremental TGLExt.AOrdemFielNaFita
open CLRS.Chapter34.Turing.PolyBuilder

/-- Nenhum literal é lido de um prefixo vazio. -/
theorem literalSatisfaz_nil (l : LiteralCruo) : literalSatisfaz l [] = false := by
  simp [literalSatisfaz, literalLido]

/-- A primeira guarda do resumo é inativa quando o prefixo é vazio. -/
theorem any_literalSatisfaz_nil (C : List LiteralCruo) :
    (C.any fun l => literalSatisfaz l []) = false := by
  apply List.any_eq_false.mpr
  intro l hl
  simp [literalSatisfaz_nil l]

/-- No prefixo vazio, o resumo só pode ser `none` pela presença de complementares. -/
theorem resumoCruo_nil (C : List LiteralCruo) :
    resumoCruo C [] =
      if complementarCruo C = true then none
      else some ((C.map Prod.fst).dedup.length) := by
  simp [resumoCruo, any_literalSatisfaz_nil, livresCruos, literalLido]

/-- O teste de complementaridade usado pelo resumo é exatamente a tautologia do espectro. -/
theorem complementarCruo_eq_tautologicaBit (C : List LiteralCruo) :
    complementarCruo C = tautologicaBit C := by
  apply Bool.eq_iff_iff.mpr
  simp only [complementarCruo, tautologicaBit, List.any_eq_true, Bool.and_eq_true,
    decide_eq_true_eq]
  constructor
  · rintro ⟨⟨i, b⟩, hb, ⟨j, c⟩, hc, hij, hbc⟩
    dsimp at hij
    subst j
    cases b <;> cases c <;> simp at hbc
    · exact ⟨(i, true), hc, rfl, hb⟩
    · exact ⟨(i, true), hb, rfl, hc⟩
  · rintro ⟨⟨i, b⟩, hi, hb, hn⟩
    have hbt : b = Bool.true := hb
    subst b
    exact ⟨(i, Bool.true), hi, (i, Bool.false), hn, rfl, by simp⟩

/-- A negação de `isSome` do resumo vazio é o bit de tautologia. -/
theorem tautologicaBit_eq_not_isSome_resumo (C : List LiteralCruo) :
    tautologicaBit C = !(resumoCruo C []).isSome := by
  rw [← complementarCruo_eq_tautologicaBit, resumoCruo_nil]
  cases complementarCruo C <;> rfl

/-- O estado do laço: cláusulas restantes e bits já produzidos, em ordem reversa. -/
abbrev EstadoFlags := FormulaCrua × List Bool

/-- A primeira cláusula exposta, ou a cláusula vazia no estado terminal. -/
def cabecaFlags (s : EstadoFlags) : List LiteralCruo := s.1.head?.getD []

/-- O bit da cláusula exposta. -/
def bitCabecaFlags (s : EstadoFlags) : Bool := tautologicaBit (cabecaFlags s)

/-- A lista de bits na ordem original da fórmula. -/
def flagsDaFormula (f : FormulaCrua) : List Bool := f.map tautologicaBit

/-- Uma rodada consome a primeira cláusula e acrescenta seu bit ao acumulador reverso. No estado
terminal, a rodada é a identidade. -/
def passoFlags (s : EstadoFlags) : EstadoFlags :=
  match s.1 with
  | [] => s
  | C :: rest => (rest, tautologicaBit C :: s.2)

/-- O laço é um ponto fixo quando não restam cláusulas. -/
theorem passoFlags_vazio (w : List Bool) (t : ℕ) :
    passoFlags^[t] (([], w) : EstadoFlags) = ([], w) := by
  induction t with
  | zero => rfl
  | succ t ih =>
      rw [Function.iterate_succ_apply', ih]
      rfl

/-- Sem a sobra do relógio genérico, `f.length` rodadas produzem exatamente os bits reversos. -/
theorem passoFlags_iterado_exato (f : FormulaCrua) (acc : List Bool) :
    passoFlags^[f.length] (f, acc) = ([], (flagsDaFormula f).reverse ++ acc) := by
  induction f generalizing acc with
  | nil => rfl
  | cons C f ih =>
      rw [List.length_cons, Function.iterate_succ_apply]
      change passoFlags^[f.length] (f, tautologicaBit C :: acc) = _
      rw [ih]
      simp [flagsDaFormula, List.append_assoc]

/-- O número de cláusulas cabe no relógio da codificação inicial. -/
theorem formula_length_le_codificaEntrada (f : FormulaCrua) :
    f.length ≤ (codificaEntrada (f, [])).length + 1 := by
  have h : f.length ≤ (codificaFormula f).length := by
    rw [o_comprimento_da_fita_da_formula]
    omega
  simp [codificaEntrada, codificaBits]
  omega

/-- O relógio genérico, incluindo sua sobra, termina com todos os bits na ordem reversa. -/
theorem passoFlags_iterado_final (f : FormulaCrua) :
    (passoFlags^[(codificaEntrada (f, [])).length + 1] (f, [])).2 =
      (flagsDaFormula f).reverse := by
  let T := (codificaEntrada (f, [])).length + 1
  have hle : f.length ≤ T := formula_length_le_codificaEntrada f
  have hT : T = (T - f.length) + f.length := by omega
  change (passoFlags^[T] (f, [])).2 = _
  rw [hT, Function.iterate_add_apply, passoFlags_iterado_exato, passoFlags_vazio]
  simp

/-- A remoção da cláusula paga o acréscimo de um único bit. -/
theorem passoFlags_nao_cresce (s : EstadoFlags) :
    (codificaEntrada (passoFlags s)).length ≤ (codificaEntrada s).length + 1 := by
  obtain ⟨f, w⟩ := s
  cases f with
  | nil => simp [passoFlags]
  | cons C f =>
      simp only [passoFlags, codificaEntrada, codificaBits, List.map_cons,
        List.length_append, List.length_cons, List.length_map, List.length_nil]
      have h : (codificaFormula f).length ≤ (codificaFormula (C :: f)).length := by
        simp [codificaFormula]
      omega

/-! ## Filtros de estado finito sobre o estado do laço -/

/-- Conserva a fórmula e seu separador, apagando os bits acumulados. -/
inductive ModoSoFormula where
  | inicio | ignora
  deriving DecidableEq, Fintype

def acaoSoFormula : ModoSoFormula → Simbolo → Option Simbolo × ModoSoFormula
  | .inicio, .sep => (some .sep, .ignora)
  | .inicio, x => (some x, .inicio)
  | .ignora, _ => (none, .ignora)

def specSoFormula : MapaComEstadoSpec ModoSoFormula := ⟨.inicio, acaoSoFormula⟩

theorem soFormula_correto (s : EstadoFlags) :
    reescreveComEstado specSoFormula (codificaEntrada s) = codificaSoFormula s.1 := by
  rw [show codificaEntrada s = corpoDaFormula s.1 ++ Simbolo.sep :: codificaBits s.2 by
      simp [codificaEntrada, codificaFormula, corpoDaFormula, List.append_assoc],
    show codificaSoFormula s.1 = corpoDaFormula s.1 ++ [Simbolo.sep] by
      simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits, corpoDaFormula]]
  show reescreveComEstadoDe specSoFormula .inicio _ = _
  rw [reescreve_copia specSoFormula .inicio (corpoDaFormula s.1) _ (fun x hx => by
      have h := simbolos_do_corpo s.1 x hx
      cases x <;> first | rfl | exact absurd rfl h),
    reescreve_emite specSoFormula .inicio .ignora Simbolo.sep Simbolo.sep _ rfl,
    ← List.append_nil (codificaBits s.2),
    reescreve_pula specSoFormula .ignora _ [] (fun _ _ => rfl)]
  rfl

/-- A cabeça da fórmula, com `fimF` convertido em `fimC` no caso terminal. -/
inductive ModoCabecaFormula where
  | inicio | ignora
  deriving DecidableEq, Fintype

def acaoCabecaFormula : ModoCabecaFormula → Simbolo → Option Simbolo × ModoCabecaFormula
  | .inicio, .fimC => (some .fimC, .ignora)
  | .inicio, .fimF => (some .fimC, .ignora)
  | .inicio, x => (some x, .inicio)
  | .ignora, _ => (none, .ignora)

def specCabecaFormula : MapaComEstadoSpec ModoCabecaFormula := ⟨.inicio, acaoCabecaFormula⟩

theorem cabecaFormula_correto (f : FormulaCrua) :
    reescreveComEstado specCabecaFormula (codificaSoFormula f) =
      codificaClausula (f.head?.getD []) := by
  cases f with
  | nil =>
      change reescreveComEstadoDe specCabecaFormula .inicio
        (Simbolo.fimF :: [Simbolo.sep]) = [Simbolo.fimC]
      rw [reescreve_emite specCabecaFormula .inicio .ignora Simbolo.fimF Simbolo.fimC _ rfl,
        ← List.append_nil [Simbolo.sep],
        reescreve_pula specCabecaFormula .ignora _ [] (fun _ _ => rfl)]
      rfl
  | cons C f =>
      rw [show codificaSoFormula (C :: f) =
          C.flatMap codificaLiteral ++ Simbolo.fimC :: codificaSoFormula f by
        simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaClausula,
          codificaBits, List.append_assoc]]
      show reescreveComEstadoDe specCabecaFormula .inicio _ = _
      rw [reescreve_copia specCabecaFormula .inicio
          (C.flatMap codificaLiteral) _ (fun x hx => by
            obtain ⟨l, -, hxl⟩ := List.mem_flatMap.mp hx
            rcases simbolos_codificaLiteral l x hxl with rfl | rfl | rfl <;> rfl),
        reescreve_emite specCabecaFormula .inicio .ignora Simbolo.fimC Simbolo.fimC _ rfl,
        ← List.append_nil (codificaSoFormula f),
        reescreve_pula specCabecaFormula .ignora _ [] (fun _ _ => rfl)]
      rfl

/-- Conserva somente os bits posteriores ao separador da fórmula. -/
inductive ModoBitsFlags where
  | inicio | bits
  deriving DecidableEq, Fintype

def acaoBitsFlags : ModoBitsFlags → Simbolo → Option Simbolo × ModoBitsFlags
  | .inicio, .sep => (none, .bits)
  | .inicio, _ => (none, .inicio)
  | .bits, x => (some x, .bits)

def specBitsFlags : MapaComEstadoSpec ModoBitsFlags := ⟨.inicio, acaoBitsFlags⟩

theorem bitsFlags_correto (s : EstadoFlags) :
    reescreveComEstado specBitsFlags (codificaEntrada s) = codificaBits s.2 := by
  rw [show codificaEntrada s = corpoDaFormula s.1 ++ Simbolo.sep :: codificaBits s.2 by
    simp [codificaEntrada, codificaFormula, corpoDaFormula, List.append_assoc]]
  show reescreveComEstadoDe specBitsFlags .inicio _ = _
  rw [reescreve_pula specBitsFlags .inicio (corpoDaFormula s.1) _ (fun x hx => by
      have h := simbolos_do_corpo s.1 x hx
      cases x <;> first | rfl | exact absurd rfl h),
    reescreve_um specBitsFlags .inicio .bits Simbolo.sep _ rfl,
    ← List.append_nil (codificaBits s.2),
    reescreve_copia specBitsFlags .bits _ [] (fun _ _ => rfl)]
  rfl

/-- O primeiro símbolo distingue `fimF` da fórmula com pelo menos uma cláusula. -/
inductive ModoGuardaFlags where
  | inicio | ignora
  deriving DecidableEq, Fintype

def acaoGuardaFlags : ModoGuardaFlags → Simbolo → Option Simbolo × ModoGuardaFlags
  | .inicio, x => (some (Fronteira418.bitParaSimbolo (x == Simbolo.fimF)), .ignora)
  | .ignora, _ => (none, .ignora)

def specGuardaFlags : MapaComEstadoSpec ModoGuardaFlags := ⟨.inicio, acaoGuardaFlags⟩

theorem guardaFlags_naoFimF (x : Simbolo) (R : List Simbolo) (hx : x ≠ Simbolo.fimF) :
    (reescreveComEstado specGuardaFlags (x :: R)).map simboloParaBit = [false] := by
  change (reescreveComEstadoDe specGuardaFlags .inicio (x :: R)).map _ = _
  have h : (x == Simbolo.fimF) = false := by simp [hx]
  rw [reescreve_emite specGuardaFlags .inicio .ignora x Simbolo.zero R (by
      simp [specGuardaFlags, acaoGuardaFlags, h, Fronteira418.bitParaSimbolo]),
    ← List.append_nil R, reescreve_pula specGuardaFlags .ignora R [] (fun _ _ => rfl)]
  rfl

theorem guardaFlags_correto (s : EstadoFlags) :
    (reescreveComEstado specGuardaFlags (codificaEntrada s)).map simboloParaBit =
      Turing.TM2Comp.boolEncoding s.1.isEmpty := by
  obtain ⟨f, w⟩ := s
  cases f with
  | nil =>
      change (reescreveComEstadoDe specGuardaFlags .inicio
        (Simbolo.fimF :: Simbolo.sep :: codificaBits w)).map _ = _
      rw [reescreve_emite specGuardaFlags .inicio .ignora Simbolo.fimF Simbolo.um _ rfl,
        ← List.append_nil (Simbolo.sep :: codificaBits w),
        reescreve_pula specGuardaFlags .ignora _ [] (fun _ _ => rfl)]
      rfl
  | cons C f =>
      cases C with
      | nil =>
          have h := guardaFlags_naoFimF Simbolo.fimC
            (codificaSoFormula f ++ codificaBits w) (by simp)
          simpa [reescreveComEstado, codificaEntrada, codificaSoFormula,
            codificaFormula, codificaClausula, codificaBits, List.flatMap_cons, List.append_assoc,
            Turing.TM2Comp.boolEncoding] using h
      | cons p C =>
          let x : Simbolo := if p.2 then Simbolo.litT else Simbolo.litF
          let R := List.replicate p.1 Simbolo.tick ++
            (C.flatMap codificaLiteral ++ [Simbolo.fimC]) ++
              (codificaSoFormula f ++ codificaBits w)
          have hx : x ≠ Simbolo.fimF := by
            dsimp [x]
            cases p.2 <;> simp
          have h := guardaFlags_naoFimF x R hx
          simpa [x, R, reescreveComEstado, codificaEntrada, codificaSoFormula,
            codificaFormula, codificaClausula, codificaLiteral, codificaBits, List.flatMap_cons,
            List.append_assoc, Turing.TM2Comp.boolEncoding] using h

/-! ## Máquinas do laço de tautologia -/

noncomputable section

/-- Acrescenta uma palavra fixa à direita, usando duas reversões e o prefixo já verificado. -/
noncomputable def sufixo (u : List Simbolo) :
    TM2ComputableInPolyTime (id : List Simbolo → List Simbolo) id (fun L => L ++ u) := by
  let R := reverse_computableInPolyTime (Γ := Simbolo)
  let A := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch R (prefixo u.reverse))
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A R)
  exact trocaSaida B (fun L => by simp [Function.comp_def, List.reverse_append])

/-- Da fórmula com bits acumulados à fórmula isolada. -/
noncomputable def maquinaSoFormulaEstado :
    TM2ComputableInPolyTime codificaEntrada id (fun s : EstadoFlags => codificaSoFormula s.1) :=
  trocaSaida (naEntrada codificaEntrada (mapa specSoFormula)) soFormula_correto

/-- Da fórmula com bits acumulados à fórmula restante depois da primeira cláusula. -/
noncomputable def maquinaCaudaEstado :
    TM2ComputableInPolyTime codificaEntrada id
      (fun s : EstadoFlags => codificaSoFormula s.1.tail) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaSoFormulaEstado CaudaDaFormula.corta_computaEmTempoPolinomial)
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    exact CaudaDaFormula.corta_codificaSoFormula s.1)

/-- A entrada do resumo da primeira cláusula, com prefixo vazio. -/
noncomputable def maquinaEntradaCabeca :
    TM2ComputableInPolyTime codificaEntrada entradaResumo
      (fun s : EstadoFlags => (cabecaFlags s, [])) := by
  let A := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaSoFormulaEstado (mapa specCabecaFormula))
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A
    (sufixo [Simbolo.fimF, Simbolo.sep]))
  exact trocaSaida B (fun s => by
    simp only [Function.comp_apply, id_eq]
    rw [cabecaFormula_correto]
    simp [entradaResumo, cabecaFlags, codificaEntrada, codificaFormula, codificaBits,
      List.append_assoc])

/-- O resumo da primeira cláusula, pela máquina polinomial já existente. -/
noncomputable def maquinaResumoCabeca :
    TM2ComputableInPolyTime codificaEntrada saidaResumo
      (fun s : EstadoFlags => resumoCruo (cabecaFlags s) []) := by
  let R := Classical.choice resumoDaClausulaNaFita
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch maquinaEntradaCabeca R)
  exact trocaSaida C (fun _ => rfl)

/-- O bit de tautologia da primeira cláusula no alfabeto da fita. -/
noncomputable def maquinaBitCabeca :
    TM2ComputableInPolyTime codificaEntrada id
      (fun s : EstadoFlags => [Fronteira418.bitParaSimbolo (bitCabecaFlags s)]) := by
  let A := maquinaResumoCabeca
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A
    primeiroBit_computaEmTempoPolinomial)
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    TM2Comp.notComputableInPolyTime)
  let E := Fronteira418.identidadeComoPalavra TM2Comp.boolEncoding
  let CE := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch C E)
  let D := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch CE
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  exact trocaSaida D (fun s => by
    simp only [Function.comp_apply, id_eq, TM2Comp.boolEncoding, List.map_cons, List.map_nil]
    rw [← tautologicaBit_eq_not_isSome_resumo]
    rfl)

/-- A leitura dos bits acumulados. -/
noncomputable def maquinaBitsEstado :
    TM2ComputableInPolyTime codificaEntrada id (fun s : EstadoFlags => codificaBits s.2) :=
  trocaSaida (naEntrada codificaEntrada (mapa specBitsFlags)) bitsFlags_correto

/-- A guarda booleana do estado terminal. -/
noncomputable def maquinaGuardaVazia :
    TM2ComputableInPolyTime codificaEntrada TM2Comp.boolEncoding
      (fun s : EstadoFlags => s.1.isEmpty) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (naEntrada codificaEntrada (mapa specGuardaFlags))
    (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida C guardaFlags_correto

/-- A saída da rodada quando ainda há uma cláusula. -/
def saidaPassoNaoVazio (s : EstadoFlags) : List Simbolo :=
  codificaSoFormula s.1.tail ++ [Fronteira418.bitParaSimbolo (bitCabecaFlags s)] ++
    codificaBits s.2

/-- Concatenação da cauda, do bit novo e dos bits antigos. -/
noncomputable def maquinaSaidaNaoVazio :
    TM2ComputableInPolyTime codificaEntrada id saidaPassoNaoVazio := by
  let J := junta (junta maquinaCaudaEstado maquinaBitCabeca) maquinaBitsEstado
  exact trocaSaida J (fun _ => rfl)

/-- Uma rodada completa, incluindo a identidade no estado terminal. -/
noncomputable def maquinaDoPassoFlags :
    TM2ComputableInPolyTime codificaEntrada codificaEntrada passoFlags := by
  let I := Fronteira418.identidadeComoPalavra codificaEntrada
  let S := Fronteira418.selecaoEntreMaquinas maquinaGuardaVazia I maquinaSaidaNaoVazio
    Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo Fronteira418.decode_encodeSimbolo
  exact trocaSaida S (fun s => by
    obtain ⟨f, w⟩ := s
    cases f with
    | nil => simp [passoFlags]
    | cons C f =>
        simp [passoFlags, saidaPassoNaoVazio, bitCabecaFlags, cabecaFlags,
          codificaEntrada, codificaSoFormula, codificaBits, List.append_assoc]
        cases tautologicaBit C <;> rfl)

/-- Todos os bits de tautologia, na ordem original, são computados por uma TM2 polinomial. -/
noncomputable def maquinaFlags :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaBits (flagsDaFormula f)) := by
  let L := Classical.choice (TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    maquinaDoPassoFlags Simbolo.sep 1 passoFlags_nao_cresce)
  let I : TM2ComputableInPolyTime codificaSoFormula codificaEntrada
      (fun f : FormulaCrua => (f, [])) :=
    trocaSaida (Fronteira418.identidadeComoPalavra codificaSoFormula) (fun _ => rfl)
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch L maquinaBitsEstado)
  let R := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    (reverse_computableInPolyTime (Γ := Simbolo)))
  let IR := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch I R)
  exact trocaSaida IR (fun f => by
    simp only [Function.comp_apply, id_eq]
    rw [passoFlags_iterado_final]
    simp [codificaBits])

end

/-! ## A máquina com contadores que escreve as máscaras -/

/-- Emissão recursiva da máscara enquanto a coordenada da letra ainda não foi atingida. -/
def mascaraProcurando : ℕ → ℕ → List Simbolo
  | _, 0 => []
  | 0, n + 1 => Simbolo.um :: List.replicate n Simbolo.zero
  | i + 1, n + 1 => Simbolo.zero :: mascaraProcurando i n

/-- A máscara nula recursiva coincide com a fita baseada em `finRange`. -/
theorem replicate_zero_eq_mascaraNulaNaFita (n : ℕ) :
    List.replicate n Simbolo.zero = mascaraNulaNaFita n := by
  simp [mascaraNulaNaFita, List.map_const']

/-- A recursão dos contadores produz a máscara unitária quando o índice cabe na largura. -/
theorem mascaraProcurando_eq (n i : ℕ) (hi : i < n) :
    mascaraProcurando i n = mascaraUnitariaNaFita n i := by
  induction n generalizing i with
  | zero => omega
  | succ n ih =>
      cases i with
      | zero =>
          simp only [mascaraUnitariaNaFita]
          rw [List.finRange_succ]
          simp [mascaraProcurando, List.map_map, celulaDaMascara, Function.comp_def,
            List.map_const']
      | succ i =>
          have hi' : i < n := by omega
          simp only [mascaraUnitariaNaFita]
          rw [List.finRange_succ]
          simp only [mascaraProcurando, List.map_cons, List.map_map]
          change Simbolo.zero :: mascaraProcurando i n = Simbolo.zero ::
            (List.finRange n).map ((fun j => celulaDaMascara j (i + 1)) ∘ Fin.succ)
          rw [show (fun j => celulaDaMascara j (i + 1)) ∘ Fin.succ =
              (fun j => celulaDaMascara j i) by
            funext j
            simp [celulaDaMascara]]
          exact congrArg (List.cons Simbolo.zero) (ih i hi')

/-- Os três modos de emissão da máscara. -/
inductive ModoMascara where
  | procurando | depois | nula
  deriving DecidableEq, Fintype

/-- O destino da preparação: cláusula vazia ou uma letra com seu sinal. -/
abbrev DestinoMascara := Option Bool

def sinalDoDestino : DestinoMascara → Bool
  | none => true
  | some b => b

def modoDoDestino : DestinoMascara → ModoMascara
  | none => .nula
  | some _ => .procurando

/-- Controle finito do escritor. -/
inductive RotuloEscrita where
  | cargaN | incN | leFlags | guardaFlag (s : Simbolo) | moveFlags
  | proxima | comSimbolo (s : Simbolo)
  | pulaTaut | lePrimeiro (b : Bool) | incI (b : Bool) | pulaResto (b : Bool)
  | copiaN (d : DestinoMascara) | salvaN (d : DestinoMascara) | empurraN (d : DestinoMascara)
  | restauraN (d : DestinoMascara) | restauraNInc (d : DestinoMascara)
  | iniciaMascara (d : DestinoMascara)
  | celula (b : Bool) (m : ModoMascara) | emissaoProcura (b : Bool)
  | emiteUm (b : Bool) | emiteZeroProcura (b : Bool)
  | emiteZeroDepois (b : Bool) | emiteZeroNula (b : Bool)
  | depoisMascara (b : Bool) | limpaI (b : Bool) | emiteValor (b : Bool) | emiteSep
  | finaliza | drena | para | limpaN | invalid
  deriving DecidableEq, Fintype

/-- Depois de ler a primeira célula da cláusula, o bit de tautologia escolhe a rodada. -/
def despachaClausula (flag x : Simbolo) : RotuloEscrita :=
  match flag, x with
  | .um, _ => .pulaTaut
  | .zero, .fimC => .copiaN none
  | .zero, .litT => .lePrimeiro true
  | .zero, .litF => .lePrimeiro false
  | _, _ => .invalid

/-- Programa concreto. A saída é produzida em ordem reversa e depois corrigida pela máquina de
reversão já existente. -/
def programaEscrita : Program Simbolo Simbolo where
  Label := RotuloEscrita
  main := .cargaN
  op
    | .cargaN => .popInput .invalid fun
        | .tick => .incN
        | .um => .leFlags
        | _ => .invalid
    | .incN => .inc₃ .cargaN
    | .leFlags => .popInput .invalid fun
        | .sep => .moveFlags
        | x => .guardaFlag x
    | .guardaFlag x => .pushWork₂ x .leFlags
    | .moveFlags => .moveWork₂Work₁ .proxima (fun _ => .moveFlags)
    | .proxima => .popInput .invalid (fun x => .comSimbolo x)
    | .comSimbolo .fimF => .jump .finaliza
    | .comSimbolo x => .popWork₁ .invalid (fun flag => despachaClausula flag x)
    | .pulaTaut => .popInput .invalid fun
        | .fimC => .proxima
        | _ => .pulaTaut
    | .lePrimeiro b => .popInput .invalid fun
        | .tick => .incI b
        | .fimC => .copiaN (some b)
        | _ => .pulaResto b
    | .incI b => .inc₁ (.lePrimeiro b)
    | .pulaResto b => .popInput .invalid fun
        | .fimC => .copiaN (some b)
        | _ => .pulaResto b
    | .copiaN d => .dec₃ (.restauraN d) (.salvaN d)
    | .salvaN d => .inc₂ (.empurraN d)
    | .empurraN d => .pushWork₂ Simbolo.tick (.copiaN d)
    | .restauraN d => .popWork₂ (.iniciaMascara d) (fun _ => .restauraNInc d)
    | .restauraNInc d => .inc₃ (.restauraN d)
    | .iniciaMascara d =>
        .dec₂ .invalid (.celula (sinalDoDestino d) (modoDoDestino d))
    | .celula b .procurando =>
        .dec₂ (.depoisMascara b) (.emissaoProcura b)
    | .celula b .depois =>
        .dec₂ (.depoisMascara b) (.emiteZeroDepois b)
    | .celula b .nula =>
        .dec₂ (.depoisMascara b) (.emiteZeroNula b)
    | .emissaoProcura b => .dec₁ (.emiteUm b) (.emiteZeroProcura b)
    | .emiteUm b => .pushOutput Simbolo.um (.celula b .depois)
    | .emiteZeroProcura b => .pushOutput Simbolo.zero (.celula b .procurando)
    | .emiteZeroDepois b => .pushOutput Simbolo.zero (.celula b .depois)
    | .emiteZeroNula b => .pushOutput Simbolo.zero (.celula b .nula)
    | .depoisMascara b => .jump (.limpaI b)
    | .limpaI b => .dec₁ (.emiteValor b) (.limpaI b)
    | .emiteValor b => .pushOutput (valorNaFita b) .emiteSep
    | .emiteSep => .pushOutput Simbolo.sep .proxima
    | .finaliza => .pushOutput Simbolo.fimF .drena
    | .drena => .popInput .para (fun _ => .drena)
    | .para => .dec₃ .limpaN .para
    | .limpaN => .halt
    | .invalid => .halt

/-- Configuração completa do construtor, com todos os recursos explícitos. -/
def cfgEscrita (label : RotuloEscrita) (input output work₁ work₂ : List Simbolo)
    (counter₁ counter₂ counter₃ : List Unit)
    (buffer₁ : Option Simbolo := none) (buffer₂ : Option Simbolo := none)
    (test : Bool := false) : BuilderCfg programaEscrita where
  label := some label
  buffer₁ := buffer₁
  buffer₂ := buffer₂
  test := test
  input := input
  output := output
  work₁ := work₁
  work₂ := work₂
  counter₁ := counter₁
  counter₂ := counter₂
  counter₃ := counter₃

/-- Converte uma equação de iteração em uma execução com o mesmo número de passos. -/
def evalsEscrita {c d : BuilderCfg programaEscrita} {k : ℕ}
    (h : (flip Option.bind (step programaEscrita))^[k] (some c) = some d) :
    EvalsToInTime (step programaEscrita) c (some d) k :=
  ⟨⟨k, h⟩, le_rfl⟩

/-- Cada tick do prefixo entra no terceiro contador; `um` inicia a leitura dos bits. -/
theorem cargaN_eval (N : ℕ) (tail output : List Simbolo) (counter : List Unit)
    (buffer : Option Simbolo) :
    (flip Option.bind (step programaEscrita))^[2 * N + 1]
      (some (cfgEscrita .cargaN (List.replicate N Simbolo.tick ++ Simbolo.um :: tail)
        output [] [] [] [] counter buffer)) =
      some (cfgEscrita .leFlags tail output [] [] [] []
        (List.replicate N () ++ counter) (some Simbolo.um)) := by
  induction N generalizing counter buffer with
  | zero => rfl
  | succ N ih =>
      rw [show 2 * (N + 1) + 1 = (2 * N + 1) + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaEscrita))^[2]
          (some (cfgEscrita .cargaN
            (List.replicate (N + 1) Simbolo.tick ++ Simbolo.um :: tail)
            output [] [] [] [] counter buffer)) =
          some (cfgEscrita .cargaN (List.replicate N Simbolo.tick ++ Simbolo.um :: tail)
            output [] [] [] [] (() :: counter) (some Simbolo.tick)) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using ih (() :: counter) (some Simbolo.tick)

/-- Os bits são empilhados em ordem reversa antes de serem transferidos à pilha de trabalho um. -/
theorem leFlags_eval (flags : List Bool) (tail output work₂ : List Simbolo)
    (counter : List Unit) (buffer : Option Simbolo) :
    (flip Option.bind (step programaEscrita))^[2 * flags.length + 1]
      (some (cfgEscrita .leFlags (codificaBits flags ++ Simbolo.sep :: tail)
        output [] work₂ [] [] counter buffer)) =
      some (cfgEscrita .moveFlags tail output []
        ((codificaBits flags).reverse ++ work₂) [] [] counter (some Simbolo.sep)) := by
  induction flags generalizing work₂ buffer with
  | nil => rfl
  | cons flag flags ih =>
      rw [List.length_cons, show 2 * (flags.length + 1) + 1 =
          (2 * flags.length + 1) + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaEscrita))^[2]
          (some (cfgEscrita .leFlags
            (codificaBits (flag :: flags) ++ Simbolo.sep :: tail)
            output [] work₂ [] [] counter buffer)) =
          some (cfgEscrita .leFlags (codificaBits flags ++ Simbolo.sep :: tail)
            output [] (Fronteira418.bitParaSimbolo flag :: work₂) [] [] counter
            (some (Fronteira418.bitParaSimbolo flag))) := by
        cases flag <;> rfl
      rw [hfirst]
      have hrec := ih (Fronteira418.bitParaSimbolo flag :: work₂)
        (some (Fronteira418.bitParaSimbolo flag))
      cases flag <;>
        simpa [codificaBits, List.reverse_cons, List.append_assoc, Fronteira418.bitParaSimbolo] using hrec

/-- A transferência entre trabalhos reverte os bits outra vez e limpa a segunda pilha. -/
theorem moveFlags_eval (flags : List Simbolo) (tail output work₁ : List Simbolo)
    (counter : List Unit) (buffer₁ buffer₂ : Option Simbolo) :
    (flip Option.bind (step programaEscrita))^[flags.length + 1]
      (some (cfgEscrita .moveFlags tail output work₁ flags [] [] counter buffer₁ buffer₂)) =
      some (cfgEscrita .proxima tail output (flags.reverse ++ work₁) [] [] [] counter buffer₁) := by
  induction flags generalizing work₁ buffer₂ with
  | nil => rfl
  | cons flag flags ih =>
      rw [List.length_cons, show flags.length + 1 + 1 = (flags.length + 1) + 1 by omega,
        Function.iterate_succ_apply]
      change (flip Option.bind (step programaEscrita))^[flags.length + 1]
        (some (cfgEscrita .moveFlags tail output (flag :: work₁) flags [] [] counter buffer₁
          (some flag))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (flag :: work₁) (some flag)

/-- A cópia do contador global usa a segunda pilha como memória temporária. -/
theorem copiaN_eval (N : ℕ) (d : DestinoMascara) (tail output work₁ work₂ : List Simbolo)
    (counter₁ counter₂ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[3 * N + 1]
      (some (cfgEscrita (.copiaN d) tail output work₁ work₂ counter₁ counter₂
        (List.replicate N ()) buffer₁ buffer₂ test)) =
      some (cfgEscrita (.restauraN d) tail output work₁
        (List.replicate N Simbolo.tick ++ work₂) counter₁
        (List.replicate N () ++ counter₂) [] buffer₁ buffer₂ false) := by
  induction N generalizing counter₂ work₂ test with
  | zero => simp [cfgEscrita, programaEscrita, step, stepOp, flip]
  | succ N ih =>
      rw [show 3 * (N + 1) + 1 = (3 * N + 1) + 3 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaEscrita))^[3]
          (some (cfgEscrita (.copiaN d) tail output work₁ work₂ counter₁ counter₂
            (List.replicate (N + 1) ()) buffer₁ buffer₂ test)) =
          some (cfgEscrita (.copiaN d) tail output work₁ (Simbolo.tick :: work₂)
            counter₁ (() :: counter₂) (List.replicate N ()) buffer₁ buffer₂ true) := by
        simp only [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using
        ih (counter₂ := () :: counter₂) (work₂ := Simbolo.tick :: work₂) (test := true)

/-- A pilha temporária restaura o contador global e termina vazia. -/
theorem restauraN_eval (N : ℕ) (d : DestinoMascara) (tail output work₁ : List Simbolo)
    (counter₁ counter₂ counter₃ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[2 * N + 1]
      (some (cfgEscrita (.restauraN d) tail output work₁
        (List.replicate N Simbolo.tick) counter₁ counter₂ counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita (.iniciaMascara d) tail output work₁ [] counter₁ counter₂
        (List.replicate N () ++ counter₃) buffer₁ none test) := by
  induction N generalizing counter₃ buffer₂ with
  | zero => simp [cfgEscrita, programaEscrita, step, stepOp, flip]
  | succ N ih =>
      rw [show 2 * (N + 1) + 1 = (2 * N + 1) + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaEscrita))^[2]
          (some (cfgEscrita (.restauraN d) tail output work₁
            (List.replicate (N + 1) Simbolo.tick) counter₁ counter₂ counter₃
            buffer₁ buffer₂ test)) =
          some (cfgEscrita (.restauraN d) tail output work₁
            (List.replicate N Simbolo.tick) counter₁ counter₂ (() :: counter₃)
            buffer₁ (some Simbolo.tick) test) := by
        simp only [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using
        ih (counter₃ := () :: counter₃) (buffer₂ := some Simbolo.tick)

/-- A largura global `n + 1` inicia uma máscara de exatamente `n` células. -/
theorem iniciaMascara_eval (n : ℕ) (d : DestinoMascara) (tail output work₁ : List Simbolo)
    (counter₁ counter₃ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[1]
      (some (cfgEscrita (.iniciaMascara d) tail output work₁ [] counter₁
        (List.replicate (n + 1) ()) counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita (.celula (sinalDoDestino d) (modoDoDestino d)) tail output work₁ []
        counter₁ (List.replicate n ()) counter₃ buffer₁ buffer₂ true) := by
  simp [cfgEscrita, programaEscrita, step, stepOp, flip, List.replicate_succ]

/-- Os modos `depois` e `nula` emitem somente zeros. -/
theorem zeros_eval (n : ℕ) (sign : Bool) (mode : ModoMascara)
    (hmode : mode ≠ ModoMascara.procurando) (tail output work₁ : List Simbolo)
    (counter₁ counter₃ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[2 * n + 1]
      (some (cfgEscrita (.celula sign mode) tail output work₁ [] counter₁
        (List.replicate n ()) counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita (.depoisMascara sign) tail
        (List.replicate n Simbolo.zero ++ output) work₁ [] counter₁ [] counter₃
        buffer₁ buffer₂ false) := by
  induction n generalizing output test with
  | zero =>
      cases mode <;> simp_all [cfgEscrita, programaEscrita, step, stepOp, flip]
  | succ n ih =>
      rw [show 2 * (n + 1) + 1 = (2 * n + 1) + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaEscrita))^[2]
          (some (cfgEscrita (.celula sign mode) tail output work₁ [] counter₁
            (List.replicate (n + 1) ()) counter₃ buffer₁ buffer₂ test)) =
          some (cfgEscrita (.celula sign mode) tail (Simbolo.zero :: output) work₁ []
            counter₁ (List.replicate n ()) counter₃ buffer₁ buffer₂ true) := by
        cases mode <;> simp_all [cfgEscrita, programaEscrita, step, stepOp, flip,
          List.replicate_succ]
      rw [hfirst]
      have hrec := ih (Simbolo.zero :: output) true
      simpa [List.replicate_succ', List.append_assoc] using hrec

/-- A emissão unitária encontra a coordenada uma única vez e depois usa o modo de zeros. -/
def unitMask_eval (n i : ℕ) (hi : i < n) (sign : Bool) (tail output work₁ : List Simbolo)
    (counter₃ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita (.celula sign .procurando) tail output work₁ []
        (List.replicate i ()) (List.replicate n ()) counter₃ buffer₁ buffer₂ test)
      (some (cfgEscrita (.depoisMascara sign) tail
        ((mascaraProcurando i n).reverse ++ output) work₁ [] [] [] counter₃
        buffer₁ buffer₂ false)) (3 * n + 1) := by
  induction n generalizing i output test with
  | zero => omega
  | succ n ih =>
      cases i with
      | zero =>
          have hfirst : (flip Option.bind (step programaEscrita))^[3]
              (some (cfgEscrita (.celula sign .procurando) tail output work₁ []
                [] (List.replicate (n + 1) ()) counter₃ buffer₁ buffer₂ test)) =
              some (cfgEscrita (.celula sign .depois) tail (Simbolo.um :: output) work₁ []
                [] (List.replicate n ()) counter₃ buffer₁ buffer₂ false) := by
            simp [cfgEscrita, programaEscrita, step, stepOp, flip, List.replicate_succ]
          let h := EvalsToInTime.trans (step programaEscrita) 3 (2 * n + 1) _ _ _
            (evalsEscrita hfirst)
            (evalsEscrita (zeros_eval n sign .depois (by simp) tail (Simbolo.um :: output)
              work₁ [] counter₃ buffer₁ buffer₂ false))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [mascaraProcurando, List.reverse_cons, List.append_assoc] using h.evals_in_steps
          · apply h.steps_le_m.trans
            omega
      | succ i =>
          have hi' : i < n := by omega
          have hfirst : (flip Option.bind (step programaEscrita))^[3]
              (some (cfgEscrita (.celula sign .procurando) tail output work₁ []
                (List.replicate (i + 1) ()) (List.replicate (n + 1) ()) counter₃
                buffer₁ buffer₂ test)) =
              some (cfgEscrita (.celula sign .procurando) tail (Simbolo.zero :: output) work₁ []
                (List.replicate i ()) (List.replicate n ()) counter₃ buffer₁ buffer₂ true) := by
            simp [cfgEscrita, programaEscrita, step, stepOp, flip, List.replicate_succ]
          let h := EvalsToInTime.trans (step programaEscrita) 3 (3 * n + 1) _ _ _
            (evalsEscrita hfirst)
            (ih i hi' (Simbolo.zero :: output) true)
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [mascaraProcurando, List.reverse_cons, List.append_assoc] using h.evals_in_steps
          · apply h.steps_le_m.trans
            omega

/-- A limpeza do contador da letra deixa sempre o primeiro contador vazio. -/
theorem limpaI_eval (i : ℕ) (sign : Bool) (tail output work₁ : List Simbolo)
    (counter₂ counter₃ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[i + 1]
      (some (cfgEscrita (.limpaI sign) tail output work₁ [] (List.replicate i ())
        counter₂ counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita (.emiteValor sign) tail output work₁ [] [] counter₂ counter₃
        buffer₁ buffer₂ false) := by
  induction i generalizing test with
  | zero => simp [cfgEscrita, programaEscrita, step, stepOp, flip]
  | succ i ih =>
      rw [show i + 1 + 1 = (i + 1) + 1 by omega, Function.iterate_succ_apply]
      change (flip Option.bind (step programaEscrita))^[i + 1]
        (some (cfgEscrita (.limpaI sign) tail output work₁ [] (List.replicate i ())
          counter₂ counter₃ buffer₁ buffer₂ true)) = _
      exact ih true

/-- Preparação completa de uma máscara de largura `n`, preservando o contador global `n + 1`. -/
def preparaMascara_run (n : ℕ) (d : DestinoMascara) (tail output work₁ : List Simbolo)
    (counter₁ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita (.copiaN d) tail output work₁ [] counter₁ [] (List.replicate (n + 1) ())
        buffer₁ buffer₂ test)
      (some (cfgEscrita (.celula (sinalDoDestino d) (modoDoDestino d)) tail output work₁ []
        counter₁ (List.replicate n ()) (List.replicate (n + 1) ()) buffer₁ none true))
      (5 * (n + 1) + 3) := by
  let N := n + 1
  let h₁ := by
    simpa only [List.append_nil] using evalsEscrita (copiaN_eval N d tail output work₁ [] counter₁ []
      buffer₁ buffer₂ test)
  let h₂ := by
    simpa only [List.append_nil] using evalsEscrita (restauraN_eval N d tail output work₁ counter₁
      (List.replicate N ()) [] buffer₁ buffer₂ false)
  let h₃ := evalsEscrita (iniciaMascara_eval n d tail output work₁ counter₁
    (List.replicate N ()) buffer₁ none false)
  let h := EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
    (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _ h₁ h₂) h₃
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [N] using h.evals_in_steps
  · apply h.steps_le_m.trans
    simp [N]
    omega

/-- Depois da máscara, limpa o índice restante e emite valor e separador. -/
def depoisEquacao_run (leftover : ℕ) (sign : Bool) (tail output work₁ : List Simbolo)
    (counter₃ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita (.depoisMascara sign) tail output work₁ [] (List.replicate leftover ()) []
        counter₃ buffer₁ buffer₂ test)
      (some (cfgEscrita .proxima tail
        (Simbolo.sep :: valorNaFita sign :: output) work₁ [] [] [] counter₃
        buffer₁ buffer₂ false)) (leftover + 4) := by
  have hjump : (flip Option.bind (step programaEscrita))^[1]
      (some (cfgEscrita (.depoisMascara sign) tail output work₁ []
        (List.replicate leftover ()) [] counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita (.limpaI sign) tail output work₁ [] (List.replicate leftover ()) []
        counter₃ buffer₁ buffer₂ test) := by
    rfl
  have hend : (flip Option.bind (step programaEscrita))^[2]
      (some (cfgEscrita (.emiteValor sign) tail output work₁ [] [] [] counter₃
        buffer₁ buffer₂ false)) =
      some (cfgEscrita .proxima tail (Simbolo.sep :: valorNaFita sign :: output)
        work₁ [] [] [] counter₃ buffer₁ buffer₂ false) := by
    cases sign <;> rfl
  let h := EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
    (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
      (evalsEscrita hjump)
      (evalsEscrita (limpaI_eval leftover sign tail output work₁ [] counter₃
        buffer₁ buffer₂ test)))
    (evalsEscrita hend)
  refine ⟨⟨h.steps, h.evals_in_steps⟩, ?_⟩
  apply h.steps_le_m.trans
  omega

/-- Drena uma cláusula tautológica depois de sua primeira célula já ter sido lida. -/
theorem pulaTaut_eval (L R : List Simbolo) (hL : ∀ x ∈ L, x ≠ Simbolo.fimC)
    (output work₁ : List Simbolo) (counter₁ counter₃ : List Unit)
    (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[L.length + 1]
      (some (cfgEscrita .pulaTaut (L ++ Simbolo.fimC :: R) output work₁ [] counter₁ []
        counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita .proxima R output work₁ [] counter₁ [] counter₃
        (some Simbolo.fimC) buffer₂ test) := by
  induction L generalizing buffer₁ with
  | nil => simp [cfgEscrita, programaEscrita, step, stepOp, flip]
  | cons x L ih =>
      rw [List.length_cons, show L.length + 1 + 1 = (L.length + 1) + 1 by omega,
        Function.iterate_succ_apply]
      rw [show (flip Option.bind (step programaEscrita))
          (some (cfgEscrita .pulaTaut (x :: L ++ Simbolo.fimC :: R) output work₁ [] counter₁ []
            counter₃ buffer₁ buffer₂ test)) =
          some (cfgEscrita .pulaTaut (L ++ Simbolo.fimC :: R) output work₁ [] counter₁ []
            counter₃ (some x) buffer₂ test) by
        cases x <;> simp_all [cfgEscrita, programaEscrita, step, stepOp, flip]]
      exact ih (fun y hy => hL y (by simp [hy])) (some x)

/-- Drena os literais posteriores ao primeiro, preservando seu índice e sinal. -/
theorem pulaResto_eval (L R : List Simbolo) (hL : ∀ x ∈ L, x ≠ Simbolo.fimC)
    (sign : Bool) (output work₁ : List Simbolo) (counter₁ counter₃ : List Unit)
    (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[L.length + 1]
      (some (cfgEscrita (.pulaResto sign) (L ++ Simbolo.fimC :: R) output work₁ [] counter₁ []
        counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita (.copiaN (some sign)) R output work₁ [] counter₁ [] counter₃
        (some Simbolo.fimC) buffer₂ test) := by
  induction L generalizing buffer₁ with
  | nil => simp [cfgEscrita, programaEscrita, step, stepOp, flip]
  | cons x L ih =>
      rw [List.length_cons, show L.length + 1 + 1 = (L.length + 1) + 1 by omega,
        Function.iterate_succ_apply]
      rw [show (flip Option.bind (step programaEscrita))
          (some (cfgEscrita (.pulaResto sign) (x :: L ++ Simbolo.fimC :: R) output work₁ [] counter₁ []
            counter₃ buffer₁ buffer₂ test)) =
          some (cfgEscrita (.pulaResto sign) (L ++ Simbolo.fimC :: R) output work₁ [] counter₁ []
            counter₃ (some x) buffer₂ test) by
        cases x <;> simp_all [cfgEscrita, programaEscrita, step, stepOp, flip]]
      exact ih (fun y hy => hL y (by simp [hy])) (some x)

/-- Os ticks da primeira letra entram no primeiro contador. -/
theorem lePrimeiroTicks_eval (i : ℕ) (sign : Bool) (tail output work₁ : List Simbolo)
    (counter₁ counter₃ : List Unit) (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[2 * i]
      (some (cfgEscrita (.lePrimeiro sign) (List.replicate i Simbolo.tick ++ tail)
        output work₁ [] counter₁ [] counter₃ buffer₁ buffer₂ test)) =
      some (cfgEscrita (.lePrimeiro sign) tail output work₁ []
        (List.replicate i () ++ counter₁) [] counter₃
        (if i = 0 then buffer₁ else some Simbolo.tick) buffer₂ test) := by
  induction i generalizing buffer₁ counter₁ with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) = 2 * i + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaEscrita))^[2]
          (some (cfgEscrita (.lePrimeiro sign)
            (List.replicate (i + 1) Simbolo.tick ++ tail) output work₁ [] counter₁ [] counter₃
            buffer₁ buffer₂ test)) =
          some (cfgEscrita (.lePrimeiro sign) (List.replicate i Simbolo.tick ++ tail)
            output work₁ [] (() :: counter₁) [] counter₃ (some Simbolo.tick) buffer₂ test) := by
        simp [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using ih (buffer₁ := some Simbolo.tick) (counter₁ := () :: counter₁)

/-- Nenhum símbolo do corpo de uma cláusula é `fimC`. -/
theorem mem_corpo_ne_fimC (C : List LiteralCruo) {x : Simbolo}
    (hx : x ∈ C.flatMap codificaLiteral) : x ≠ Simbolo.fimC :=
  simbolos_corpoClausula C x hx

/-- Depois dos ticks da primeira letra, drena exatamente as letras restantes e o `fimC`. -/
def depoisPrimeiro_run (i : ℕ) (sign : Bool) (C : List LiteralCruo)
    (tail output work₁ : List Simbolo) (counter₃ : List Unit)
    (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita (.lePrimeiro sign) (C.flatMap codificaLiteral ++ Simbolo.fimC :: tail)
        output work₁ [] (List.replicate i ()) [] counter₃ buffer₁ buffer₂ test)
      (some (cfgEscrita (.copiaN (some sign)) tail output work₁ [] (List.replicate i ()) []
        counter₃ (some Simbolo.fimC) buffer₂ test))
      ((C.flatMap codificaLiteral).length + 1) := by
  cases C with
  | nil =>
      exact evalsEscrita (by simp [cfgEscrita, programaEscrita, step, stepOp, flip])
  | cons q C =>
      obtain ⟨j, b⟩ := q
      let L := List.replicate j Simbolo.tick ++ C.flatMap codificaLiteral
      have hL : ∀ x ∈ L, x ≠ Simbolo.fimC := by
        intro x hx
        simp only [L, List.mem_append, List.mem_replicate] at hx
        rcases hx with ⟨_, rfl⟩ | hx
        · exact Simbolo.noConfusion
        · exact mem_corpo_ne_fimC C hx
      have hfirst : (flip Option.bind (step programaEscrita))^[1]
          (some (cfgEscrita (.lePrimeiro sign)
            (((j, b) :: C).flatMap codificaLiteral ++ Simbolo.fimC :: tail)
            output work₁ [] (List.replicate i ()) [] counter₃ buffer₁ buffer₂ test)) =
          some (cfgEscrita (.pulaResto sign) (L ++ Simbolo.fimC :: tail)
            output work₁ [] (List.replicate i ()) [] counter₃
            (some (if b then Simbolo.litT else Simbolo.litF)) buffer₂ test) := by
        cases b <;> rfl
      let h := EvalsToInTime.trans (step programaEscrita) 1 (L.length + 1) _ _ _
        (evalsEscrita hfirst)
        (evalsEscrita (pulaResto_eval L tail hL sign output work₁ (List.replicate i ())
          counter₃ _ buffer₂ test))
      refine ⟨⟨h.steps, h.evals_in_steps⟩, ?_⟩
      apply h.steps_le_m.trans
      simp [L, codificaLiteral]

/-- Leitura completa da primeira letra e descarte das demais. -/
def primeiroLiteral_run (i : ℕ) (sign : Bool) (C : List LiteralCruo)
    (tail output work₁ : List Simbolo) (counter₃ : List Unit)
    (buffer₁ buffer₂ : Option Simbolo) (test : Bool) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita (.lePrimeiro sign)
        (List.replicate i Simbolo.tick ++ (C.flatMap codificaLiteral ++ Simbolo.fimC :: tail))
        output work₁ [] [] [] counter₃ buffer₁ buffer₂ test)
      (some (cfgEscrita (.copiaN (some sign)) tail output work₁ [] (List.replicate i ()) []
        counter₃ (some Simbolo.fimC) buffer₂ test))
      (2 * i + (C.flatMap codificaLiteral).length + 1) := by
  let h := EvalsToInTime.trans (step programaEscrita) (2 * i)
    ((C.flatMap codificaLiteral).length + 1) _ _ _
    (evalsEscrita (lePrimeiroTicks_eval i sign
      (C.flatMap codificaLiteral ++ Simbolo.fimC :: tail) output work₁ [] counter₃
      buffer₁ buffer₂ test))
    (by
      simpa only [List.append_nil] using depoisPrimeiro_run i sign C tail output work₁ counter₃
        (if i = 0 then buffer₁ else some Simbolo.tick) buffer₂ test)
  refine ⟨⟨h.steps, h.evals_in_steps⟩, ?_⟩
  apply h.steps_le_m.trans
  omega

/-- Um membro de uma lista de naturais não excede sua soma. -/
theorem memberLeSum {l : List ℕ} {a : ℕ} (h : a ∈ l) : a ≤ l.sum := by
  induction l with
  | nil => simp at h
  | cons b l ih =>
      rw [List.sum_cons]
      rcases List.mem_cons.mp h with rfl | h'
      · omega
      · have hle := ih h'
        omega

/-- A fita de uma cláusula membro cabe na fita da fórmula inteira. -/
theorem codificaClausula_length_le_nomesDaFita (F : FormulaCrua) {C : List LiteralCruo}
    (hC : C ∈ F) : (codificaClausula C).length ≤ nomesDaFita F := by
  have hm : (codificaClausula C).length ∈ F.map (fun D => (codificaClausula D).length) :=
    List.mem_map.mpr ⟨C, hC, rfl⟩
  have hs := memberLeSum hm
  simp only [nomesDaFita, codificaFormula, List.length_append, List.length_flatMap,
    List.length_singleton]
  omega

/-- O primeiro buffer depois de uma cláusula: a vazia emitida termina com seu bit `zero`; as demais
foram drenadas até `fimC`. -/
def bufferDepoisClausula : List LiteralCruo → Option Simbolo
  | [] => some Simbolo.zero
  | _ => some Simbolo.fimC

/-- Uma rodada processa exatamente a primeira cláusula e acrescenta sua equação reversa à saída. -/
def rodadaClausula_run (F : FormulaCrua) (C : List LiteralCruo) (f : FormulaCrua)
    (hC : C ∈ F) (output : List Simbolo) (buffer : Option Simbolo) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita .proxima (codificaSoFormula (C :: f)) output
        (codificaBits (flagsDaFormula (C :: f))) [] [] [] (List.replicate (nomesDaFita F + 1) ())
        buffer none false)
      (some (cfgEscrita .proxima (codificaSoFormula f)
        ((clausulaAfimNaFita (nomesDaFita F) C).reverse ++ output)
        (codificaBits (flagsDaFormula f)) [] [] [] (List.replicate (nomesDaFita F + 1) ())
        (bufferDepoisClausula C) none false))
      (12 * (nomesDaFita F + 1) + 12) := by
  have hlen := codificaClausula_length_le_nomesDaFita F hC
  cases C with
  | nil =>
      have hstart : (flip Option.bind (step programaEscrita))^[2]
          (some (cfgEscrita .proxima (codificaSoFormula ([] :: f)) output
            (codificaBits (flagsDaFormula ([] :: f))) [] [] []
            (List.replicate (nomesDaFita F + 1) ()) buffer none false)) =
          some (cfgEscrita (.copiaN none) (codificaSoFormula f) output
            (codificaBits (flagsDaFormula f)) [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.zero) none false) := by
        simp [cfgEscrita, programaEscrita, step, stepOp, flip, despachaClausula, tautologicaBit,
          codificaSoFormula, codificaEntrada, codificaFormula, codificaClausula,
          codificaBits, flagsDaFormula]
      let h₁ := evalsEscrita hstart
      let h₂ := preparaMascara_run (nomesDaFita F) none (codificaSoFormula f) output
        (codificaBits (flagsDaFormula f)) [] (some Simbolo.zero) none false
      let h₃ := evalsEscrita (zeros_eval (nomesDaFita F) true .nula (by simp)
        (codificaSoFormula f) output (codificaBits (flagsDaFormula f)) []
        (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.zero) none true)
      let h₄ := depoisEquacao_run 0 true (codificaSoFormula f)
        (List.replicate (nomesDaFita F) Simbolo.zero ++ output)
        (codificaBits (flagsDaFormula f)) (List.replicate (nomesDaFita F + 1) ())
        (some Simbolo.zero) none false
      let h := EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
        (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _ h₁ h₂)
        (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _ h₃ h₄)
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [clausulaAfimNaFita, tautologicaBit, valorNaFita, bufferDepoisClausula,
          ← replicate_zero_eq_mascaraNulaNaFita, List.reverse_append] using h.evals_in_steps
      · apply h.steps_le_m.trans
        omega
  | cons p C =>
      obtain ⟨i, b⟩ := p
      by_cases hT : tautologicaBit ((i, b) :: C) = true
      · let L := List.replicate i Simbolo.tick ++ C.flatMap codificaLiteral
        have hL : ∀ x ∈ L, x ≠ Simbolo.fimC := by
          intro x hx
          simp only [L, List.mem_append, List.mem_replicate] at hx
          rcases hx with ⟨_, rfl⟩ | hx
          · exact Simbolo.noConfusion
          · exact mem_corpo_ne_fimC C hx
        have hstart : (flip Option.bind (step programaEscrita))^[2]
            (some (cfgEscrita .proxima (codificaSoFormula (((i, b) :: C) :: f)) output
              (codificaBits (flagsDaFormula (((i, b) :: C) :: f))) [] [] []
              (List.replicate (nomesDaFita F + 1) ()) buffer none false)) =
            some (cfgEscrita .pulaTaut (L ++ Simbolo.fimC :: codificaSoFormula f) output
              (codificaBits (flagsDaFormula f)) [] [] []
              (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.um) none false) := by
          cases b <;>
            simp [L, cfgEscrita, programaEscrita, step, stepOp, flip, despachaClausula,
              codificaSoFormula, codificaEntrada, codificaFormula, codificaClausula,
              codificaLiteral, codificaBits, flagsDaFormula, hT, List.append_assoc]
        let h := EvalsToInTime.trans (step programaEscrita) 2 (L.length + 1) _ _ _
          (evalsEscrita hstart)
          (evalsEscrita (pulaTaut_eval L (codificaSoFormula f) hL output
            (codificaBits (flagsDaFormula f)) [] (List.replicate (nomesDaFita F + 1) ())
            (some Simbolo.um) none false))
        refine ⟨⟨h.steps, ?_⟩, ?_⟩
        · simpa [clausulaAfimNaFita, hT, bufferDepoisClausula] using h.evals_in_steps
        · apply h.steps_le_m.trans
          simp only [codificaClausula, List.flatMap_cons, List.length_append,
            List.length_cons, List.length_nil, codificaLiteral, List.length_replicate] at hlen
          simp only [L, List.length_append, List.length_replicate]
          omega
      · have hi : i < nomesDaFita F := indice_na_fita F hC (p := (i, b)) (by simp)
        have hstart : (flip Option.bind (step programaEscrita))^[2]
            (some (cfgEscrita .proxima (codificaSoFormula (((i, b) :: C) :: f)) output
              (codificaBits (flagsDaFormula (((i, b) :: C) :: f))) [] [] []
              (List.replicate (nomesDaFita F + 1) ()) buffer none false)) =
            some (cfgEscrita (.lePrimeiro b)
              (List.replicate i Simbolo.tick ++
                (C.flatMap codificaLiteral ++ Simbolo.fimC :: codificaSoFormula f)) output
              (codificaBits (flagsDaFormula f)) [] [] []
              (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.zero) none false) := by
          cases b <;>
            simp [cfgEscrita, programaEscrita, step, stepOp, flip, despachaClausula,
              codificaSoFormula, codificaEntrada, codificaFormula, codificaClausula,
              codificaLiteral, codificaBits, flagsDaFormula, hT, List.append_assoc]
        let h₁ := evalsEscrita hstart
        let h₂ := primeiroLiteral_run i b C (codificaSoFormula f) output
          (codificaBits (flagsDaFormula f)) (List.replicate (nomesDaFita F + 1) ())
          (some Simbolo.zero) none false
        let h₃ := preparaMascara_run (nomesDaFita F) (some b) (codificaSoFormula f) output
          (codificaBits (flagsDaFormula f)) (List.replicate i ()) (some Simbolo.fimC) none false
        let h₄ := unitMask_eval (nomesDaFita F) i hi b (codificaSoFormula f) output
          (codificaBits (flagsDaFormula f)) (List.replicate (nomesDaFita F + 1) ())
          (some Simbolo.fimC) none true
        let h₅ := depoisEquacao_run 0 b (codificaSoFormula f)
          ((mascaraProcurando i (nomesDaFita F)).reverse ++ output)
          (codificaBits (flagsDaFormula f)) (List.replicate (nomesDaFita F + 1) ())
          (some Simbolo.fimC) none false
        let h := EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
          (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
            (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
              (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _ h₁ h₂) h₃) h₄) h₅
        refine ⟨⟨h.steps, ?_⟩, ?_⟩
        · simpa [clausulaAfimNaFita, hT, bufferDepoisClausula,
            mascaraProcurando_eq (nomesDaFita F) i hi, List.reverse_append] using h.evals_in_steps
        · apply h.steps_le_m.trans
          simp only [codificaClausula, List.flatMap_cons, List.length_append,
            List.length_cons, List.length_nil, codificaLiteral, List.length_replicate] at hlen
          omega

/-- O último contador também é esvaziado antes da parada limpa. -/
theorem limpaGlobal_eval (N : ℕ) (output : List Simbolo) (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaEscrita))^[N + 1]
      (some (cfgEscrita .para [] output [] [] [] [] (List.replicate N ()) buffer none test)) =
      some (cfgEscrita .limpaN [] output [] [] [] [] [] buffer none false) := by
  induction N generalizing test with
  | zero => simp [cfgEscrita, programaEscrita, step, stepOp, flip]
  | succ N ih =>
      rw [show N + 1 + 1 = (N + 1) + 1 by omega, Function.iterate_succ_apply]
      change (flip Option.bind (step programaEscrita))^[N + 1]
        (some (cfgEscrita .para [] output [] [] [] [] (List.replicate N ()) buffer none true)) = _
      exact ih true

/-- A parada terminal completa, incluindo a limpeza do contador global e a instrução `halt`. -/
def terminal_run (N : ℕ) (output : List Simbolo) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita .para [] output [] [] [] [] (List.replicate N ()) none none false)
      (some (haltCfg programaEscrita output)) (N + 2) := by
  have hstop : (flip Option.bind (step programaEscrita))^[1]
      (some (cfgEscrita .limpaN [] output [] [] [] [] [] none none false)) =
      some (haltCfg programaEscrita output) := by
    simp [cfgEscrita, programaEscrita, step, stepOp, flip, haltCfg]
  let h := EvalsToInTime.trans (step programaEscrita) (N + 1) 1 _ _ _
    (evalsEscrita (limpaGlobal_eval N output none false)) (evalsEscrita hstop)
  refine ⟨⟨h.steps, h.evals_in_steps⟩, ?_⟩
  apply h.steps_le_m.trans
  omega

/-- A iteração exata das rodadas sobre todas as cláusulas. -/
def clausulas_run (F f : FormulaCrua) (hf : ∀ C ∈ f, C ∈ F) (output : List Simbolo)
    (buffer : Option Simbolo) :
    EvalsToInTime (step programaEscrita)
      (cfgEscrita .proxima (codificaSoFormula f) output (codificaBits (flagsDaFormula f)) []
        [] [] (List.replicate (nomesDaFita F + 1) ()) buffer none false)
      (some (haltCfg programaEscrita
        ((f.flatMap (clausulaAfimNaFita (nomesDaFita F)) ++ [Simbolo.fimF]).reverse ++ output)))
      (f.length * (12 * (nomesDaFita F + 1) + 12) + (nomesDaFita F + 8)) := by
  induction f generalizing output buffer with
  | nil =>
      let h₁ : EvalsToInTime (step programaEscrita)
          (cfgEscrita .proxima (codificaSoFormula []) output [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) buffer none false)
          (some (cfgEscrita (.comSimbolo Simbolo.fimF) [Simbolo.sep] output [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.fimF) none false)) 1 :=
        evalsEscrita (by simp [cfgEscrita, programaEscrita, step, stepOp, flip,
          codificaSoFormula, codificaEntrada, codificaFormula, codificaBits])
      let h₂ : EvalsToInTime (step programaEscrita)
          (cfgEscrita (.comSimbolo Simbolo.fimF) [Simbolo.sep] output [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.fimF) none false)
          (some (cfgEscrita .finaliza [Simbolo.sep] output [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.fimF) none false)) 1 :=
        evalsEscrita (by rfl)
      let h₃ : EvalsToInTime (step programaEscrita)
          (cfgEscrita .finaliza [Simbolo.sep] output [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.fimF) none false)
          (some (cfgEscrita .drena [Simbolo.sep] (Simbolo.fimF :: output) [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.fimF) none false)) 1 :=
        evalsEscrita (by rfl)
      let h₄ : EvalsToInTime (step programaEscrita)
          (cfgEscrita .drena [Simbolo.sep] (Simbolo.fimF :: output) [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.fimF) none false)
          (some (cfgEscrita .drena [] (Simbolo.fimF :: output) [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.sep) none false)) 1 :=
        evalsEscrita (by rfl)
      let h₅ : EvalsToInTime (step programaEscrita)
          (cfgEscrita .drena [] (Simbolo.fimF :: output) [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) (some Simbolo.sep) none false)
          (some (cfgEscrita .para [] (Simbolo.fimF :: output) [] [] [] []
            (List.replicate (nomesDaFita F + 1) ()) none none false)) 1 :=
        evalsEscrita (by rfl)
      let h₆ := terminal_run (nomesDaFita F + 1) (Simbolo.fimF :: output)
      let h := EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
        (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
          (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
            (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
              (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _ h₁ h₂) h₃) h₄) h₅) h₆
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits,
          flagsDaFormula] using h.evals_in_steps
      · apply h.steps_le_m.trans
        simp
  | cons C f ih =>
      let h₁ := rodadaClausula_run F C f (hf C (by simp)) output buffer
      let h₂ := ih (fun D hD => hf D (by simp [hD]))
        ((clausulaAfimNaFita (nomesDaFita F) C).reverse ++ output) (bufferDepoisClausula C)
      let h := EvalsToInTime.trans (step programaEscrita) _ _ _ _ _ h₁ h₂
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [List.reverse_append, List.append_assoc] using h.evals_in_steps
      · apply h.steps_le_m.trans
        simp [List.length_cons, Nat.add_mul]
        omega

/-- Entrada completa do escritor: relógio `N`, `um`, bits de tautologia, `sep`, fórmula crua. -/
def entradaEscrita (f : FormulaCrua) : List Simbolo :=
  List.replicate (codificaSoFormula f).length Simbolo.tick ++ Simbolo.um ::
    (codificaBits (flagsDaFormula f) ++ Simbolo.sep :: codificaSoFormula f)

/-- O comprimento cru é a largura do espectro mais um separador. -/
theorem codificaSoFormula_length (f : FormulaCrua) :
    (codificaSoFormula f).length = nomesDaFita f + 1 := by
  simp [codificaSoFormula, codificaEntrada, codificaBits, nomesDaFita]

/-- Execução completa do construtor, antes da reversão final. -/
def escritaReversa_run (f : FormulaCrua) :
    EvalsToInTime (step programaEscrita) (initialCfg programaEscrita (entradaEscrita f))
      (some (haltCfg programaEscrita (fitaEspectroAfim f).reverse))
      (16 * (entradaEscrita f).length ^ 2 + 16 * (entradaEscrita f).length + 16) := by
  let N := (codificaSoFormula f).length
  let flags := flagsDaFormula f
  let tail := codificaBits flags ++ Simbolo.sep :: codificaSoFormula f
  let h₁ : EvalsToInTime (step programaEscrita) (initialCfg programaEscrita (entradaEscrita f))
      (some (cfgEscrita .leFlags tail [] [] [] [] [] (List.replicate N ())
        (some Simbolo.um))) (2 * N + 1) := by
    simpa [initialCfg, cfgEscrita, programaEscrita, entradaEscrita, N, flags, tail] using
      evalsEscrita (cargaN_eval N tail [] [] none)
  let h₂ := by
    simpa only [List.append_nil] using evalsEscrita (leFlags_eval flags (codificaSoFormula f) [] []
      (List.replicate N ()) (some Simbolo.um))
  let h₃ := by
    simpa only [List.append_nil, List.reverse_reverse] using evalsEscrita
      (moveFlags_eval ((codificaBits flags).reverse) (codificaSoFormula f) [] []
        (List.replicate N ()) (some Simbolo.sep) none)
  let h₄ := by
    simpa only [← codificaSoFormula_length] using
      clausulas_run f f (fun _ h => h) [] (some Simbolo.sep)
  let h := EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
    (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _
      (EvalsToInTime.trans (step programaEscrita) _ _ _ _ _ h₁ h₂) h₃) h₄
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [N, flags, tail, fitaEspectroAfim, List.reverse_append] using h.evals_in_steps
  · apply h.steps_le_m.trans
    have hN : N ≤ (entradaEscrita f).length := by
      simp [entradaEscrita, N, codificaBits]
    have hk : flags.length ≤ (entradaEscrita f).length := by
      simp [entradaEscrita, flags, codificaBits]
      omega
    have hc := TGLExt.Kimi.AEscritorDaFitaEspectroAfimClock.escrita_clock_bound
      N flags.length (entradaEscrita f).length hN hk
    simpa [N, flags, tail, codificaBits, flagsDaFormula, codificaSoFormula_length] using hc

/-- Um tick por célula da fórmula crua. -/
def corpoRelogioEscrita : LoopBody Simbolo Simbolo where
  emit _ := [Simbolo.tick]
  cost _ := 1
  emit_length_le_cost := by intro; simp

theorem flatMap_corpoRelogioEscrita (L : List Simbolo) :
    L.flatMap corpoRelogioEscrita.emit = List.replicate L.length Simbolo.tick := by
  induction L with
  | nil => rfl
  | cons x L ih =>
      simp only [List.flatMap_cons, corpoRelogioEscrita, List.singleton_append,
        List.length_cons, List.replicate_succ]
      exact congrArg (List.cons Simbolo.tick) ih

noncomputable section

/-- O prefixo de ticks é computado pelo laço limitado existente. -/
noncomputable def maquinaRelogioEscrita :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f => List.replicate (codificaSoFormula f).length Simbolo.tick) := by
  let M := naEntrada codificaSoFormula (boundedLoop_computableInPolyTime corpoRelogioEscrita)
  exact trocaSaida M (fun f => by
    simp only [id_eq]
    exact flatMap_corpoRelogioEscrita (codificaSoFormula f))

/-- O construtor compilado tem o relógio polinomial quadrático provado acima. -/
noncomputable def maquinaEscritaReversa :
    TM2ComputableInPolyTime entradaEscrita id (fun f => (fitaEspectroAfim f).reverse) where
  tm := compile programaEscrita
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 16 * Polynomial.X ^ 2 + 16 * Polynomial.X + 16
  outputsFun f := by
    have run := compile_evalsToInTime programaEscrita (escritaReversa_run f)
    change TM2OutputsInTime (compile programaEscrita) (List.map id (entradaEscrita f))
      (some (List.map id (fitaEspectroAfim f).reverse)) _
    simp only [List.map_id]
    simpa [Turing.TM2OutputsInTime, Polynomial.eval_add, Polynomial.eval_mul,
      Polynomial.eval_pow, Polynomial.eval_X, Polynomial.eval_ofNat] using run

/-- A entrada completa é montada por concatenação de três máquinas com a mesma fórmula crua. -/
noncomputable def maquinaEntradaEscrita :
    TM2ComputableInPolyTime codificaSoFormula entradaEscrita id := by
  let T := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaRelogioEscrita (sufixo [Simbolo.um]))
  let F := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaFlags (sufixo [Simbolo.sep]))
  let J := junta (junta T F) Fronteira418.formulaComoPalavra
  exact trocaSaida J (fun f => by
    simp [entradaEscrita, List.append_assoc])

/-- O escritor cru incondicional, depois da reversão da saída. -/
theorem escritorDaFitaEspectroAfim : EscritorDaFitaEspectroAfim := by
  let R := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaEscritaReversa (reverse_computableInPolyTime (Γ := Simbolo)))
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch maquinaEntradaEscrita R)
  exact ⟨trocaSaida C (fun f => by simp [Function.comp_def])⟩

/-- O alvo final exato: da fórmula crua ao espectro codificado, em tempo polinomial. -/
theorem a_escrita_do_espectro_afim_total :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => TGLExt.AMaquinaDoEscalonado.codificaEspectro (espectroDaFormulaAfim f))) :=
  TGLExt.Kimi.AEscreverEspectroAfim.a_escrita_do_espectro_afim_da_fita
    escritorDaFitaEspectroAfim

#print axioms escritaReversa_run
#print axioms escritorDaFitaEspectroAfim
#print axioms a_escrita_do_espectro_afim_total

end

end TGLExt.Kimi.AEscritorDaFitaEspectroAfim
