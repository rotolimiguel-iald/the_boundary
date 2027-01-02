import TGLExt.Kimi.ANormalizacaoCruaRodada
import TGLExt.Kimi.AMapaComEstadoGenerico
import TGLExt.Kimi.AConstanteGenerica
import TGLExt.Fronteira418.SelecaoEntreMaquinas

set_option autoImplicit false

noncomputable section

/-!
# Dobra polinomial do interning de linhas booleanas

As linhas são palavras booleanas. `interna` conserva a tabela se a linha já ocorre e a acrescenta no
fim caso contrário. A dobra processa cada linha uma vez, com busca e escrita dinâmicas já verificadas.
-/

namespace TGLExt.Kimi.AInternamentoDeListaNaFita

open Turing StateTransition
open CLRS CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt TGLExt.TM2ProcuraCodigos
open TGLExt.Kimi.AMapaComEstadoGenerico
open TGLExt.OLacoDoPomboDadoOPasso

abbrev Linha := List Bool
abbrev Tabela := List Linha
abbrev Símbolo := TM2ProcuraCodigos.Simbolo Bool

/-- Estado da dobra: linhas restantes e acumulador. -/
abbrev Estado := Tabela × Tabela

/-- Acumulador no início da fita, separador, linhas ainda não processadas no fim. -/
def codifica (s : Estado) : List Símbolo :=
  codigoTabela s.2 ++ [TM2ProcuraCodigos.Simbolo.separador] ++ codigoTabela s.1

/-- Interning funcional genérico. -/
def interna (q : Linha) (t : Tabela) : Tabela :=
  if q ∈ t then t else t ++ [q]

/-- Uma rodada consome a primeira linha restante. -/
def passo (s : Estado) : Estado :=
  match s.1 with
  | [] => s
  | q :: qs => (qs, interna q s.2)

/-- Dobra com acumulador explícito. -/
def dobraDe (xs : Tabela) (acc : Tabela) : Tabela :=
  xs.foldl (fun t q => interna q t) acc

/-- A dobra começa com acumulador vazio. -/
def dobra (xs : Tabela) : Tabela := dobraDe xs []

/-- O valor residual do estado é a dobra do restante a partir do acumulador. -/
def total (s : Estado) : Tabela := dobraDe s.1 s.2

/-- A rodada preserva o valor residual. -/
theorem total_passo (s : Estado) : total (passo s) = total s := by
  obtain ⟨xs, acc⟩ := s
  cases xs <;> rfl

/-- O valor inicial é a dobra procurada. -/
theorem total_inicial (xs : Tabela) : total (xs, []) = dobra xs := rfl

/-- Trabalho restante: número de linhas ainda não consumidas. -/
def trabalho (s : Estado) : ℕ := s.1.length

/-- Uma rodada não vazia reduz o trabalho exatamente em um. -/
theorem trabalho_passo (s : Estado) (h : s.1 ≠ []) : trabalho (passo s) + 1 = trabalho s := by
  obtain ⟨xs, acc⟩ := s
  cases xs with
  | nil => exact False.elim (h rfl)
  | cons q qs => rfl

/-- A execução terminou quando não resta linha. -/
def Terminado (s : Estado) : Prop := s.1 = []

/-- Estados terminados são pontos fixos. -/
theorem passo_terminado {s : Estado} (h : Terminado s) : passo s = s := by
  simp [passo, Terminado] at h ⊢
  rw [h]

/-- A iteração preserva estados terminados. -/
theorem terminado_iterado {s : Estado} (h : Terminado s) (n : ℕ) : Terminado ((passo^[n]) s) := by
  induction n with
  | zero => exact h
  | succ n ih =>
      rw [Function.iterate_succ_apply']
      rw [passo_terminado ih]
      exact ih

/-- A execução termina após exatamente o trabalho disponível. -/
theorem terminado_em_trabalho (s : Estado) : Terminado ((passo^[trabalho s]) s) := by
  generalize hn : trabalho s = n
  induction n generalizing s with
  | zero =>
      change s.1.length = 0 at hn
      exact List.length_eq_zero_iff.mp hn
  | succ n ih =>
      by_cases h : s.1 = []
      · rw [Function.iterate_succ_apply, passo_terminado h]
        exact terminado_iterado h n
      · have hdec := trabalho_passo s h
        rw [hn] at hdec
        have heq : trabalho (passo s) = n := by omega
        rw [Function.iterate_succ_apply]
        exact ih (passo s) heq

/-- Com folga, a execução também está terminada. -/
theorem terminado_com_folga (s : Estado) {n : ℕ} (hn : trabalho s ≤ n) : Terminado ((passo^[n]) s) := by
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hn
  rw [hk, Nat.add_comm (trabalho s) k, Function.iterate_add_apply]
  exact terminado_iterado (terminado_em_trabalho s) k

/-- Qualquer iteração preserva o valor total. -/
theorem total_iterado (s : Estado) (n : ℕ) : total ((passo^[n]) s) = total s := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply', total_passo]; exact ih

/-- Ao terminar, o acumulador é exatamente a dobra inicial. -/
theorem acumulador_iterado (xs : Tabela) {n : ℕ} (hn : trabalho (xs, []) ≤ n) :
    ((passo^[n]) (xs, [])).2 = dobra xs := by
  have ht := terminado_com_folga (xs, []) hn
  have htotal : total ((passo^[n]) (xs, [])) = dobra xs := by
    rw [total_iterado]
    exact total_inicial xs
  have ht' : ((passo^[n]) (xs, [])).1 = [] := ht
  simpa [total, ht', dobraDe, dobra] using htotal

/-- O comprimento de uma tabela cresce por uma linha concatenada. -/
theorem length_tabela_append (t : Tabela) (q : Linha) :
    (codigoTabela (t ++ [q])).length = (codigoTabela t).length + q.length + 1 := by
  simp [codigoTabela, codigoLinha, List.flatMap_append, List.length_append]
  omega

/-- A fita da rodada nunca cresce. -/
theorem codifica_passo_nao_cresce (s : Estado) :
    (codifica (passo s)).length ≤ (codifica s).length := by
  obtain ⟨xs, acc⟩ := s
  cases h : xs with
  | nil => simp [passo]
  | cons q qs =>
      by_cases hq : q ∈ acc
      · simp [codifica, passo, interna, hq, codigoTabela, codigoLinha,
          List.length_append, List.length_flatMap]
        omega
      · simp [codifica, passo, interna, hq, codigoTabela, codigoLinha,
          List.length_append, List.length_flatMap]
        omega

/-- O número de linhas cabe na fita da tabela. -/
theorem length_le_tabela (xs : Tabela) : xs.length ≤ (codigoTabela xs).length := by
  induction xs with
  | nil => rfl
  | cons q qs ih =>
      simp only [codigoTabela, List.flatMap_cons, List.length_append, codigoLinha,
        List.length_map, List.length_cons, List.length_nil] at ih ⊢
      omega

/-- O trabalho inicial cabe na fita inicial. -/
theorem trabalho_inicial_le_codifica (xs : Tabela) :
    trabalho (xs, []) ≤ (codifica (xs, [])).length := by
  have h := length_le_tabela xs
  simp [codifica, trabalho]
  omega

/-- Uma tabela codificada não contém o separador externo. -/
theorem tabela_sem_separador (t : Tabela) (x : Símbolo) (hx : x ∈ codigoTabela t) :
    x ≠ TM2ProcuraCodigos.Simbolo.separador := by
  simp only [codigoTabela, List.mem_flatMap, List.mem_append, List.mem_singleton,
    codigoLinha, List.mem_map] at hx
  obtain ⟨q, _, ⟨a, _, rfl⟩ | rfl⟩ := hx
  · simp
  · simp

/-- Codec dos quatro símbolos booleanos em pares de circuitos. -/
def encodeSimbolo : Símbolo → CircuitSym × CircuitSym
  | .dado false => (.constFalseMark, .constFalseMark)
  | .dado true => (.constTrueMark, .constTrueMark)
  | .fimRegistro => (.notMark, .notMark)
  | .separador => (.outputMark, .outputMark)

/-- Decodificador correspondente. -/
def decodeSimbolo : CircuitSym → CircuitSym → Símbolo
  | .constFalseMark, .constFalseMark => .dado false
  | .constTrueMark, .constTrueMark => .dado true
  | .notMark, .notMark => .fimRegistro
  | .outputMark, .outputMark => .separador
  | _, _ => .dado false

/-- O codec booleano é inversível à esquerda. -/
theorem decode_encodeSimbolo (x : Símbolo) : decodeSimbolo (encodeSimbolo x).1 (encodeSimbolo x).2 = x := by
  cases x with
  | dado b => cases b <;> rfl
  | fimRegistro => rfl
  | separador => rfl

/-- Concatenação polinomial de duas saídas sobre a mesma fita booleana. -/
noncomputable def junta {α : Type} {ea : α → List Símbolo} {X Y : α → List Símbolo}
    (MX : TM2ComputableInPolyTime ea id X) (MY : TM2ComputableInPolyTime ea id Y) :
    TM2ComputableInPolyTime ea id (fun a => X a ++ Y a) :=
  TM2SameInputQuad.sameInputQuad_computableInPolyTime
    encodeSimbolo decodeSimbolo decode_encodeSimbolo MX MY

/-- Leitura de uma função de palavras através de uma codificação. -/
noncomputable def naEntrada {α Γ : Type} [Fintype Γ] (ea : α → List Γ)
    {g : List Γ → List Γ} (M : TM2ComputableInPolyTime id id g) :
    TM2ComputableInPolyTime ea id (fun a => g (ea a)) :=
  Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (Fronteira418.identidadeComoPalavra ea) M)

/-- Estado da cópia do acumulador: ainda no acumulador ou já no restante. -/
inductive ModoAcc where
  | acc | resto
  deriving DecidableEq, Fintype

/-- Copia até o separador e ignora o restante. -/
def acaoAcc : ModoAcc → Símbolo → Option Símbolo × ModoAcc
  | .acc, .separador => (none, .resto)
  | .acc, x => (some x, .acc)
  | .resto, _ => (none, .resto)

def specAcc : Spec ModoAcc Símbolo := ⟨.acc, acaoAcc⟩

/-- A primeira projeção é exatamente a tabela acumulada. -/
theorem acc_correto (s : Estado) : reescreve specAcc (codifica s) = codigoTabela s.2 := by
  obtain ⟨xs, acc⟩ := s
  simp only [codifica]
  unfold reescreve
  change reescreveDe specAcc ModoAcc.acc _ = _
  rw [List.append_assoc]
  rw [reescreve_copia specAcc .acc (codigoTabela acc) _ (fun x hx => by
    simp [specAcc, acaoAcc, tabela_sem_separador acc x hx])]
  simp only [List.singleton_append]
  rw [reescreve_um specAcc .acc .resto TM2ProcuraCodigos.Simbolo.separador _ rfl]
  rw [← List.append_nil (codigoTabela xs), reescreve_pula specAcc .resto _ []
    (fun _ _ => rfl)]
  simp
  rfl

/-- Controle da extração da primeira linha. -/
inductive ModoHead where
  | antes | primeira | pronto
  deriving DecidableEq, Fintype

/-- Ignora o acumulador, copia a primeira linha e para no seu terminador. -/
def acaoHead : ModoHead → Símbolo → Option Símbolo × ModoHead
  | .antes, .separador => (none, .primeira)
  | .antes, _ => (none, .antes)
  | .primeira, .fimRegistro => (none, .pronto)
  | .primeira, x => (some x, .primeira)
  | .pronto, _ => (none, .pronto)

def specHead : Spec ModoHead Símbolo := ⟨.antes, acaoHead⟩

/-- A fase da primeira linha devolve exatamente seus dados. -/
theorem head_primeira (q : Linha) (R : List Símbolo) :
    reescreveDe specHead .primeira (q.map TM2ProcuraCodigos.Simbolo.dado ++
      TM2ProcuraCodigos.Simbolo.fimRegistro :: R) = q.map TM2ProcuraCodigos.Simbolo.dado := by
  induction q with
  | nil =>
      rw [List.map_nil, List.nil_append,
        reescreve_um specHead .primeira .pronto TM2ProcuraCodigos.Simbolo.fimRegistro _ rfl]
      rw [← List.append_nil R, reescreve_pula specHead .pronto R [] (fun _ _ => rfl)]
      rfl
  | cons a q ih =>
      rw [List.map_cons, List.cons_append,
        reescreve_emite specHead .primeira .primeira (TM2ProcuraCodigos.Simbolo.dado a)
          (TM2ProcuraCodigos.Simbolo.dado a) _ rfl]
      exact congrArg (List.cons _) ih

/-- A primeira linha, ou a linha vazia se não houver trabalho. -/
def atual (s : Estado) : Linha := s.1.headD []

/-- A extração da primeira linha é correta. -/
theorem head_correto (s : Estado) : reescreve specHead (codifica s) = codigoLinha (atual s) := by
  obtain ⟨xs, acc⟩ := s
  simp only [codifica]
  unfold reescreve
  change reescreveDe specHead ModoHead.antes _ = _
  rw [List.append_assoc]
  rw [reescreve_pula specHead .antes (codigoTabela acc) _ (fun x hx => by
    simp [specHead, acaoHead, tabela_sem_separador acc x hx])]
  simp only [List.singleton_append]
  rw [reescreve_um specHead .antes .primeira TM2ProcuraCodigos.Simbolo.separador _ rfl]
  cases xs with
  | nil => rfl
  | cons q qs =>
      change reescreveDe specHead .primeira
        ((q.map TM2ProcuraCodigos.Simbolo.dado ++ [TM2ProcuraCodigos.Simbolo.fimRegistro]) ++
          codigoTabela qs) = _
      rw [List.append_assoc]
      exact head_primeira q (codigoTabela qs)

/-- Controle da cauda depois da primeira linha. -/
inductive ModoTail where
  | antes | primeira | resto
  deriving DecidableEq, Fintype

/-- Ignora acumulador e primeira linha, depois copia tudo. -/
def acaoTail : ModoTail → Símbolo → Option Símbolo × ModoTail
  | .antes, .separador => (none, .primeira)
  | .antes, _ => (none, .antes)
  | .primeira, .fimRegistro => (none, .resto)
  | .primeira, _ => (none, .primeira)
  | .resto, x => (some x, .resto)

def specTail : Spec ModoTail Símbolo := ⟨.antes, acaoTail⟩

/-- O modo de resto copia a palavra inteira. -/
theorem tail_resto (R : List Símbolo) : reescreveDe specTail .resto R = R := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveDe]
      exact congrArg (List.cons x) ih

/-- A fase da primeira linha a ignora e entrega a cauda. -/
theorem tail_primeira (q : Linha) (R : List Símbolo) :
    reescreveDe specTail .primeira (q.map TM2ProcuraCodigos.Simbolo.dado ++
      TM2ProcuraCodigos.Simbolo.fimRegistro :: R) = R := by
  induction q with
  | nil =>
      rw [List.map_nil, List.nil_append,
        reescreve_um specTail .primeira .resto TM2ProcuraCodigos.Simbolo.fimRegistro _ rfl]
      exact tail_resto R
  | cons a q ih =>
      rw [List.map_cons, List.cons_append,
        reescreve_um specTail .primeira .primeira (TM2ProcuraCodigos.Simbolo.dado a) _ rfl]
      exact ih

/-- A extração da cauda é correta. -/
theorem tail_correto (s : Estado) : reescreve specTail (codifica s) = codigoTabela s.1.tail := by
  obtain ⟨xs, acc⟩ := s
  simp only [codifica]
  unfold reescreve
  change reescreveDe specTail ModoTail.antes _ = _
  rw [List.append_assoc]
  rw [reescreve_pula specTail .antes (codigoTabela acc) _ (fun x hx => by
    simp [specTail, acaoTail, tabela_sem_separador acc x hx])]
  simp only [List.singleton_append]
  rw [reescreve_um specTail .antes .primeira TM2ProcuraCodigos.Simbolo.separador _ rfl]
  cases xs with
  | nil => rfl
  | cons q qs =>
      change reescreveDe specTail .primeira
        ((q.map TM2ProcuraCodigos.Simbolo.dado ++ [TM2ProcuraCodigos.Simbolo.fimRegistro]) ++
          codigoTabela qs) = _
      rw [List.append_assoc]
      exact tail_primeira q (codigoTabela qs)

/-- Guarda de trabalho restante. -/
def naoVazia (s : Estado) : Bool := decide (s.1 ≠ [])

/-- Controle da guarda; um separador extra funciona como marca de fim. -/
inductive ModoFlag where
  | antes | depois | pronto
  deriving DecidableEq, Fintype

/-- A primeira célula depois do acumulador decide se existe linha restante. -/
def acaoFlag : ModoFlag → Símbolo → Option Símbolo × ModoFlag
  | .antes, .separador => (none, .depois)
  | .antes, _ => (none, .antes)
  | .depois, .separador => (some (.dado false), .pronto)
  | .depois, _ => (some (.dado true), .pronto)
  | .pronto, _ => (none, .pronto)

def specFlag : Spec ModoFlag Símbolo := ⟨.antes, acaoFlag⟩

/-- A guarda usa uma marca de fim explícita para distinguir trabalho vazio. -/
theorem flag_correto (s : Estado) :
    reescreve specFlag (codifica s ++ [TM2ProcuraCodigos.Simbolo.separador]) =
      [TM2ProcuraCodigos.Simbolo.dado (naoVazia s)] := by
  obtain ⟨xs, acc⟩ := s
  simp only [codifica, List.append_assoc]
  unfold reescreve
  change reescreveDe specFlag ModoFlag.antes _ = _
  rw [reescreve_pula specFlag .antes (codigoTabela acc) _ (fun x hx => by
    simp [specFlag, acaoFlag, tabela_sem_separador acc x hx])]
  simp only [List.singleton_append]
  rw [reescreve_um specFlag .antes .depois TM2ProcuraCodigos.Simbolo.separador _ rfl]
  cases xs with
  | nil => rfl
  | cons q qs =>
      cases q with
      | nil =>
          change reescreveDe specFlag .depois
            (TM2ProcuraCodigos.Simbolo.fimRegistro :: (codigoTabela qs ++
              [TM2ProcuraCodigos.Simbolo.separador])) = _
          rw [reescreve_emite specFlag .depois .pronto TM2ProcuraCodigos.Simbolo.fimRegistro
            (TM2ProcuraCodigos.Simbolo.dado true) _ rfl]
          rw [← List.append_nil (codigoTabela qs ++ [TM2ProcuraCodigos.Simbolo.separador]),
            reescreve_pula specFlag .pronto _ [] (fun _ _ => rfl)]
          rfl
      | cons a q =>
          change reescreveDe specFlag .depois
            (TM2ProcuraCodigos.Simbolo.dado a ::
              ((q.map TM2ProcuraCodigos.Simbolo.dado ++
                [TM2ProcuraCodigos.Simbolo.fimRegistro] ++ codigoTabela qs) ++
                [TM2ProcuraCodigos.Simbolo.separador])) = _
          rw [reescreve_emite specFlag .depois .pronto (TM2ProcuraCodigos.Simbolo.dado a)
            (TM2ProcuraCodigos.Simbolo.dado true) _ rfl]
          rw [← List.append_nil ((q.map TM2ProcuraCodigos.Simbolo.dado ++
                [TM2ProcuraCodigos.Simbolo.fimRegistro] ++ codigoTabela qs) ++
                [TM2ProcuraCodigos.Simbolo.separador]),
            reescreve_pula specFlag .pronto _ [] (fun _ _ => rfl)]
          rfl

/-- TM2 da projeção do acumulador. -/
noncomputable def maquinaAcc : TM2ComputableInPolyTime codifica id (fun s => codigoTabela s.2) :=
  trocaSaida (naEntrada codifica (maquina specAcc)) acc_correto

/-- TM2 da primeira linha, ainda na ordem direta. -/
noncomputable def maquinaHead : TM2ComputableInPolyTime codifica id (fun s => codigoLinha (atual s)) :=
  trocaSaida (naEntrada codifica (maquina specHead)) head_correto

/-- TM2 da cauda das linhas restantes. -/
noncomputable def maquinaTail : TM2ComputableInPolyTime codifica id (fun s => codigoTabela s.1.tail) :=
  trocaSaida (naEntrada codifica (maquina specTail)) tail_correto

/-- A entrada da guarda inclui uma marca de fim. -/
def entradaFlag (s : Estado) : List Símbolo := codifica s ++ [TM2ProcuraCodigos.Simbolo.separador]

/-- A marca de fim é concatenada por uma máquina polinomial. -/
noncomputable def maquinaEntradaFlag : TM2ComputableInPolyTime codifica id entradaFlag := by
  let I := Fronteira418.identidadeComoPalavra codifica
  let K := naEntrada codifica (AConstanteGenerica.constante_computaEmTempoPolinomial
    [TM2ProcuraCodigos.Simbolo.separador])
  exact junta I K

/-- A guarda no alfabeto das tabelas. -/
noncomputable def maquinaFlagS :
    TM2ComputableInPolyTime codifica id (fun s => [TM2ProcuraCodigos.Simbolo.dado (naoVazia s)]) :=
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaEntradaFlag (maquina specFlag))
  trocaSaida C flag_correto

/-- Lê o payload de uma célula da guarda. -/
def leBool : Símbolo → Bool
  | .dado b => b
  | _ => false

/-- A guarda no contrato booleano do seletor polinomial. -/
noncomputable def guardaNaoVazia :
    TM2ComputableInPolyTime codifica Turing.TM2Comp.boolEncoding naoVazia := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaFlagS (listMap_computableInPolyTime leBool))
  exact trocaSaida C (fun s => by
    cases h : naoVazia s <;>
      simp [h, leBool, Turing.TM2Comp.boolEncoding])

/-- Constante `[fimRegistro, separador]` sobre a fita de um estado. -/
noncomputable def maquinaFimSep : TM2ComputableInPolyTime codifica id
    (fun _ : Estado => ([TM2ProcuraCodigos.Simbolo.fimRegistro,
      TM2ProcuraCodigos.Simbolo.separador] : List Símbolo)) :=
  naEntrada codifica (AConstanteGenerica.constante_computaEmTempoPolinomial
    [TM2ProcuraCodigos.Simbolo.fimRegistro, TM2ProcuraCodigos.Simbolo.separador])

/-- Constante `[fimRegistro]` sobre a fita de um estado. -/
noncomputable def maquinaFimRegistro : TM2ComputableInPolyTime codifica id
    (fun _ : Estado => ([TM2ProcuraCodigos.Simbolo.fimRegistro] : List Símbolo)) :=
  naEntrada codifica (AConstanteGenerica.constante_computaEmTempoPolinomial
    [TM2ProcuraCodigos.Simbolo.fimRegistro])

/-- Constante `[separador]` sobre a fita de um estado. -/
noncomputable def maquinaSep : TM2ComputableInPolyTime codifica id
    (fun _ : Estado => ([TM2ProcuraCodigos.Simbolo.separador] : List Símbolo)) :=
  naEntrada codifica (AConstanteGenerica.constante_computaEmTempoPolinomial
    [TM2ProcuraCodigos.Simbolo.separador])

/-- A consulta invertida exigida pela busca dinâmica. -/
noncomputable def maquinaHeadRev :
    TM2ComputableInPolyTime codifica id (fun s => codigoLinha (atual s).reverse) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaHead (reverse_computableInPolyTime (Γ := Símbolo)))
  exact trocaSaida C (fun s => by simp [codigoLinha, List.map_reverse])

/-- Entrada da busca da linha atual na tabela acumulada. -/
def entradaBuscaEstado (s : Estado) : List Símbolo := entradaBusca (atual s) s.2

/-- A consulta invertida, os dois delimitadores e o acumulador formam a entrada da busca. -/
noncomputable def maquinaBuscaEntrada :
    TM2ComputableInPolyTime codifica id entradaBuscaEstado := by
  let J := junta (junta maquinaHeadRev maquinaFimSep) maquinaAcc
  exact trocaSaida J (fun s => by
    simp [entradaBuscaEstado, entradaBusca, codigoLinha, List.append_assoc])

/-- Resposta da busca, convertida ao alfabeto da tabela e precedida pelo separador. -/
noncomputable def maquinaResposta :
    TM2ComputableInPolyTime codifica id
      (fun s : Estado => [TM2ProcuraCodigos.Simbolo.separador] ++
        (codigoResposta (primeiroIndice (atual s) s.2)).map (TGLExt.boolBit (Γ := Bool))) := by
  let A : TM2ComputableInPolyTime codifica
      (fun p : Linha × Tabela => entradaBusca p.1 p.2) (fun s => (atual s, s.2)) :=
    trocaSaida maquinaBuscaEntrada (fun _ => rfl)
  let B := TM2ProcuraCodigos.primeiroIndice_computaEmTempoPolinomial Bool
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A B)
  let C' : TM2ComputableInPolyTime codifica id
      (fun s => codigoResposta (primeiroIndice (atual s) s.2)) :=
    trocaSaida C (fun _ => rfl)
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch C'
    (listMap_computableInPolyTime (TGLExt.boolBit (Γ := Bool))))
  let P := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch M
    (TGLExt.ConsultaTabelaResposta.prefixoSeparador_computaEmTempoPolinomial Bool))
  exact trocaSaida P (fun _ => rfl)

/-- A cauda recebe o separador extra que delimita a resposta. -/
noncomputable def maquinaTailMarcada :
    TM2ComputableInPolyTime codifica id
      (fun s : Estado => ([TM2ProcuraCodigos.Simbolo.separador] : List Símbolo) ++
        codigoTabela s.1.tail) :=
  junta maquinaSep maquinaTail

/-- Entrada da escritora de interning: consulta, tabela e resposta. -/
def entradaRodada (s : Estado) : List Símbolo :=
  InternoNaFita.entradaInterno (atual s) s.2 (primeiroIndice (atual s) s.2)

/-- A entrada completa da escritora é produzida polinomialmente. -/
noncomputable def maquinaEntradaRodada : TM2ComputableInPolyTime codifica id entradaRodada := by
  let J := junta (junta maquinaHead maquinaFimRegistro) (junta maquinaAcc maquinaResposta)
  exact trocaSaida J (fun s => by
    simp [entradaRodada, InternoNaFita.entradaInterno, TM2CopiaConsulta.codigoConsulta,
      List.append_assoc, List.cons_append])

/-- A consulta, tabela e resposta alimentam a escritora de interning já verificada. -/
noncomputable def maquinaSaidaInterno :
    TM2ComputableInPolyTime codifica id
      (fun s : Estado => InternoNaFita.saidaInterno (atual s) s.2
        (primeiroIndice (atual s) s.2)) := by
  let E : TM2ComputableInPolyTime codifica
      (fun p : Linha × (Tabela × Option ℕ) => InternoNaFita.entradaInterno p.1 p.2.1 p.2.2)
      (fun s => (atual s, s.2, primeiroIndice (atual s) s.2)) :=
    trocaSaida maquinaEntradaRodada (fun _ => rfl)
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    (InternoNaFita.internoAux_computaEmTempoPolinomial Bool))
  exact trocaSaida C (fun _ => rfl)

/-- A cauda é recalculada sobre a mesma entrada e concatenada depois da escrita. -/
noncomputable def maquinaInterno :
    TM2ComputableInPolyTime codifica id
      (fun s : Estado => InternoNaFita.saidaInterno (atual s) s.2 (primeiroIndice (atual s) s.2) ++
        ([TM2ProcuraCodigos.Simbolo.separador] ++ codigoTabela s.1.tail)) :=
  junta maquinaSaidaInterno maquinaTailMarcada

/-- A busca encontra uma linha exatamente quando ela pertence à tabela. -/
theorem isSome_primeiroIndice (q : Linha) (t : Tabela) :
    (primeiroIndice q t).isSome = decide (q ∈ t) := by
  induction t with
  | nil => rfl
  | cons a t ih =>
      by_cases h : a = q
      · subst a; simp [primeiroIndice]
      · have h' : q ≠ a := Ne.symm h
        simp [primeiroIndice, h, h', ih]

/-- Índice escrito pela escritora, incluindo o caso de linha nova. -/
def indiceInterno (t : Tabela) (r : Option ℕ) : ℕ :=
  match r with
  | none => t.length
  | some i => i

/-- A saída da escritora é a tabela do `interna` seguida da resposta marcada. -/
theorem saidaInterno_forma (q : Linha) (t : Tabela) :
    InternoNaFita.saidaInterno q t (primeiroIndice q t) =
      codigoTabela (interna q t) ++
        (TM2ProcuraCodigos.Simbolo.separador ::
          List.replicate (indiceInterno t (primeiroIndice q t))
            TM2ProcuraCodigos.Simbolo.fimRegistro) := by
  cases hr : primeiroIndice q t with
  | none =>
      have hm : q ∉ t := by
        intro hm
        have hs := isSome_primeiroIndice q t
        rw [hr] at hs
        simp [hm] at hs
      simp [InternoNaFita.saidaInterno, interna, hm, indiceInterno,
        codigoResposta, TGLExt.boolBit]
  | some i =>
      have hm : q ∈ t := by
        have hs := isSome_primeiroIndice q t
        rw [hr] at hs
        simpa using hs
      simp [InternoNaFita.saidaInterno, interna, hm, indiceInterno,
        codigoResposta, TGLExt.boolBit]

/-- Estado depois de consumir e internar a primeira linha, inclusive se não houver linha. -/
def passoInterno (s : Estado) : Estado := (s.1.tail, interna (atual s) s.2)

/-- Controle que conserva a tabela, descarta o índice e restaura a cauda. -/
inductive ModoResolve where
  | tabela | resposta | resto
  deriving DecidableEq, Fintype

/-- O primeiro separador começa a resposta; o segundo começa a cauda. -/
def acaoResolve : ModoResolve → Símbolo → Option Símbolo × ModoResolve
  | .tabela, .separador => (none, .resposta)
  | .tabela, x => (some x, .tabela)
  | .resposta, .separador => (some .separador, .resto)
  | .resposta, _ => (none, .resposta)
  | .resto, x => (some x, .resto)

def specResolve : Spec ModoResolve Símbolo := ⟨.tabela, acaoResolve⟩

/-- O modo de resto copia tudo. -/
theorem resolve_resto (R : List Símbolo) : reescreveDe specResolve .resto R = R := by
  induction R with
  | nil => rfl
  | cons x R ih => rw [reescreveDe]; exact congrArg (List.cons x) ih

/-- A resposta unária é descartada antes da cauda. -/
theorem resolve_resposta (i : ℕ) (R : List Símbolo) :
    reescreveDe specResolve .resposta
      (List.replicate i TM2ProcuraCodigos.Simbolo.fimRegistro ++
        TM2ProcuraCodigos.Simbolo.separador :: R) =
      TM2ProcuraCodigos.Simbolo.separador :: R := by
  induction i with
  | zero =>
      rw [List.replicate_zero, List.nil_append,
        reescreve_emite specResolve .resposta .resto TM2ProcuraCodigos.Simbolo.separador
          TM2ProcuraCodigos.Simbolo.separador _ rfl]
      exact congrArg (List.cons TM2ProcuraCodigos.Simbolo.separador) (resolve_resto R)
  | succ i ih =>
      rw [List.replicate_succ, List.cons_append,
        reescreve_um specResolve .resposta .resposta TM2ProcuraCodigos.Simbolo.fimRegistro _ rfl]
      exact ih

/-- A consolidação da tabela e da cauda é correta. -/
theorem resolve_tabela (acc : Tabela) (i : ℕ) (R : List Símbolo) :
    reescreveDe specResolve .tabela
      ((codigoTabela acc ++
        (TM2ProcuraCodigos.Simbolo.separador ::
          List.replicate i TM2ProcuraCodigos.Simbolo.fimRegistro)) ++
        TM2ProcuraCodigos.Simbolo.separador :: R) =
      codigoTabela acc ++ TM2ProcuraCodigos.Simbolo.separador :: R := by
  rw [List.append_assoc]
  rw [reescreve_copia specResolve .tabela (codigoTabela acc) _ (fun x hx => by
    simp [specResolve, acaoResolve, tabela_sem_separador acc x hx])]
  rw [show reescreveDe specResolve .tabela
      (TM2ProcuraCodigos.Simbolo.separador ::
        List.replicate i TM2ProcuraCodigos.Simbolo.fimRegistro ++
          TM2ProcuraCodigos.Simbolo.separador :: R) =
      reescreveDe specResolve .resposta
        (List.replicate i TM2ProcuraCodigos.Simbolo.fimRegistro ++
          TM2ProcuraCodigos.Simbolo.separador :: R) from rfl]
  exact congrArg (fun resto => codigoTabela acc ++ resto) (resolve_resposta i R)

/-- A rodada de interning produz o estado esperado depois de consolidar a resposta. -/
theorem resolve_correto (s : Estado) :
    reescreve specResolve
      (InternoNaFita.saidaInterno (atual s) s.2 (primeiroIndice (atual s) s.2) ++
        [TM2ProcuraCodigos.Simbolo.separador] ++ codigoTabela s.1.tail) =
      codifica (passoInterno s) := by
  unfold reescreve
  change reescreveDe specResolve .tabela _ = _
  rw [saidaInterno_forma]
  simpa [codifica, passoInterno, List.append_assoc] using
    resolve_tabela (interna (atual s) s.2)
      (indiceInterno s.2 (primeiroIndice (atual s) s.2)) (codigoTabela s.1.tail)

/-- A consolidação é uma TM2 linear. -/
noncomputable def maquinaPassoInterno : TM2ComputableInPolyTime codifica codifica passoInterno := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaInterno (maquina specResolve))
  exact trocaSaida C (fun s => by
    simpa [Function.comp_def, List.append_assoc] using resolve_correto s)

/-- Codec dos quatro símbolos em faces usadas pelo seletor. -/
def encodeFace : Símbolo → Fronteira418.Frame × Fronteira418.Frame
  | .dado false => (.tick, .tick)
  | .dado true => (.tick, .separator)
  | .fimRegistro => (.tick, .frameEnd)
  | .separador => (.separator, .tick)

/-- Decodificador das faces. -/
def decodeFace : Fronteira418.Frame → Fronteira418.Frame → Símbolo
  | .tick, .tick => .dado false
  | .tick, .separator => .dado true
  | .tick, .frameEnd => .fimRegistro
  | .separator, .tick => .separador
  | _, _ => .dado false

/-- As faces são inversíveis à esquerda. -/
theorem decode_encodeFace (x : Símbolo) : decodeFace (encodeFace x).1 (encodeFace x).2 = x := by
  cases x with
  | dado b => cases b <;> rfl
  | fimRegistro => rfl
  | separador => rfl

/-- A rodada completa escolhe entre trabalho interno e o ponto fixo vazio. -/
noncomputable def maquinaPasso : TM2ComputableInPolyTime codifica codifica passo := by
  let I := Fronteira418.identidadeComoPalavra codifica
  let T : TM2ComputableInPolyTime codifica id (fun s => codifica (passoInterno s)) :=
    trocaSaida maquinaPassoInterno (fun _ => rfl)
  let E := Fronteira418.selecaoEntreMaquinas guardaNaoVazia T I
    encodeFace decodeFace decode_encodeFace
  exact trocaSaida E (fun s => by
    obtain ⟨xs, acc⟩ := s
    cases xs <;> rfl)

/-- O inicializador coloca a tabela de entrada depois do acumulador vazio. -/
noncomputable def inicializadorDobra :
    TM2ComputableInPolyTime (fun xs : Tabela => codigoTabela xs) codifica (fun xs => (xs, [])) := by
  let P := trocaEntrada (TGLExt.ConsultaTabelaResposta.prefixoSeparador_computaEmTempoPolinomial Bool)
    (fun xs : Tabela => codigoTabela xs)
  exact trocaSaida P (fun _ => rfl)

/-- A dobra completa: inicializar, iterar a rodada e projetar o acumulador. -/
theorem dobraNaFita :
    Nonempty (TM2ComputableInPolyTime (fun xs : Tabela => codigoTabela xs) id
      (fun xs => codigoTabela (dobra xs))) := by
  obtain ⟨L⟩ := TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    maquinaPasso TM2ProcuraCodigos.Simbolo.separador 0 (fun s => by
      simpa using codifica_passo_nao_cresce s)
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch inicializadorDobra L
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ maquinaAcc
  refine ⟨trocaSaida C₂ (fun xs => ?_)⟩
  simp only [Function.comp_def]
  have hn : trabalho (xs, []) ≤ (codifica (xs, [])).length + 1 := by
    have h := trabalho_inicial_le_codifica xs
    omega
  rw [acumulador_iterado xs hn]

#print axioms acumulador_iterado
#print axioms maquinaPasso
#print axioms dobraNaFita

end TGLExt.Kimi.AInternamentoDeListaNaFita
