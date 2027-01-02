import TGLExt.Kimi.ANormalizacaoCruaNaFita

set_option autoImplicit false

noncomputable section

/-!
# A rodada de uma cláusula na normalização crua

Cada rodada não terminada normaliza a cláusula corrente, concatena o resultado à saída e carrega a
próxima cláusula. A medida é o número de cláusulas ainda não fechadas. O laço genérico e o
finalizador são separados da implementação interna da rodada.
-/

namespace TGLExt.Kimi.ANormalizacaoCruaNaFita

open Turing
open TGLExt TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.Kimi.AClasseAfimPorNormalizacao
open TGLExt.OLacoDoPomboDadoOPasso
open CLRS.Chapter34.Turing.PolyBuilder

/-- O resultado da normalização da cláusula à frente da fórmula. -/
def clausulaNormalizada (C : List LiteralCruo) : FormulaCrua :=
  if clausulaTautologica C then [] else [C.dedup]

/-- A normalização de uma fórmula com uma cláusula à frente se separa na primeira e na cauda. -/
theorem normaliza_cons (C : List LiteralCruo) (f : FormulaCrua) :
    normaliza (C :: f) = clausulaNormalizada C ++ normaliza f := by
  cases h : clausulaTautologica C <;> simp [normaliza, clausulaNormalizada, h]

/-- A emissão de uma rodada; a marca interna suprime apenas a cláusula inicial fictícia. -/
def emitida (s : Estado) : FormulaCrua :=
  if s.tautologica then [] else clausulaNormalizada s.restantes

/-- Uma rodada normaliza toda a cláusula corrente e carrega a próxima. -/
def passo (s : Estado) : Estado :=
  if s.ativa = false then s
  else
    match s.futuro with
    | [] =>
        { vistos := [], restantes := [], ativa := false, tautologica := false,
          futuro := [], saida := s.saida ++ emitida s }
    | D :: F =>
        { vistos := [], restantes := D, ativa := true, tautologica := false,
          futuro := F, saida := s.saida ++ emitida s }

/-- Estado inicial: uma cláusula fictícia suprimida e toda a entrada no futuro. -/
def inicial (f : FormulaCrua) : Estado := ⟨[], [], true, true, f, []⟩

/-- O valor completo representado por um estado: saída pronta mais a normalização do restante. -/
def total (s : Estado) : FormulaCrua :=
  s.saida ++ if s.ativa = false then normaliza s.futuro
    else if s.tautologica then normaliza s.futuro else normaliza (s.restantes :: s.futuro)

/-- O valor inicial é a normalização pretendida. -/
theorem total_inicial (f : FormulaCrua) : total (inicial f) = normaliza f := by
  simp [total, inicial]

/-- A rodada preserva exatamente o valor completo. -/
theorem total_passo (s : Estado) : total (passo s) = total s := by
  by_cases ha : s.ativa = false
  · simp [passo, ha]
  · cases h : s.ativa with
    | false => exact False.elim (ha h)
    | true =>
        cases ht : s.tautologica <;> cases hF : s.futuro <;>
          simp [total, passo, emitida, h, ht, hF, normaliza_cons, List.append_assoc]

/-- Qualquer número de rodadas preserva o valor inicial. -/
theorem total_iterado (f : FormulaCrua) (n : ℕ) :
    total ((passo^[n]) (inicial f)) = normaliza f := by
  induction n with
  | zero => exact total_inicial f
  | succ n ih =>
      rw [Function.iterate_succ_apply', total_passo]
      exact ih

/-- Um estado pronto não tem cláusula ativa nem cláusulas futuras. -/
def Pronto (s : Estado) : Prop := s.ativa = false ∧ s.futuro = []

/-- A rodada conserva a propriedade de estar pronto. -/
theorem pronto_passo {s : Estado} (h : Pronto s) : Pronto (passo s) := by
  simp [passo, h.1]
  exact h

/-- A iteração a partir de um estado pronto permanece pronta. -/
theorem pronto_iterado {s : Estado} (h : Pronto s) (n : ℕ) : Pronto ((passo^[n]) s) := by
  induction n with
  | zero => exact h
  | succ n ih => rw [Function.iterate_succ_apply']; exact pronto_passo ih

/-- Quantidade de cláusulas que ainda precisam de uma rodada. -/
def trabalho (s : Estado) : ℕ := if s.ativa then s.futuro.length + 1 else 0

/-- Uma rodada ativa retira exatamente uma unidade de trabalho. -/
theorem trabalho_passo {s : Estado} (ha : s.ativa ≠ false) :
    trabalho (passo s) + 1 = trabalho s := by
  cases h : s.ativa with
  | false => exact False.elim (ha h)
  | true => cases hF : s.futuro <;> simp [trabalho, passo, h, hF]

/-- Um estado alcançável está ativo ou já não tem futuro. -/
def Apto (s : Estado) : Prop := s.ativa = true ∨ s.futuro = []

/-- A rodada preserva `Apto`. -/
theorem apto_passo {s : Estado} (h : Apto s) : Apto (passo s) := by
  by_cases ha : s.ativa = false
  · have hF : s.futuro = [] := h.resolve_left (by simp [ha])
    simp [passo, ha, hF, Apto]
  · have ha' : s.ativa = true := by
      cases h : s.ativa
      · exact False.elim (ha h)
      · rfl
    cases hF : s.futuro <;> simp [passo, ha', hF, Apto]

/-- A iteração conserva `Apto`. -/
theorem apto_iterado {s : Estado} (h : Apto s) (n : ℕ) : Apto ((passo^[n]) s) := by
  induction n with
  | zero => exact h
  | succ n ih => rw [Function.iterate_succ_apply']; exact apto_passo ih

/-- O estado inicial é apto. -/
theorem apto_inicial (f : FormulaCrua) : Apto (inicial f) := by
  cases f <;> simp [inicial, Apto]

/-- Depois de `trabalho s` rodadas, um estado apto não tem atividade nem futuro. -/
theorem pronto_em_trabalho (s : Estado) (hA : Apto s) : Pronto ((passo^[trabalho s]) s) := by
  generalize hn : trabalho s = n
  induction n generalizing s with
  | zero =>
      have ha : s.ativa = false := by
        cases h : s.ativa
        · rfl
        · simp [trabalho, h] at hn
      have hF : s.futuro = [] := hA.resolve_left (by simp [ha])
      exact ⟨ha, hF⟩
  | succ n ih =>
      by_cases ha : s.ativa = false
      · have hF : s.futuro = [] := hA.resolve_left (by simp [ha])
        rw [Function.iterate_succ_apply]
        exact pronto_iterado (pronto_passo ⟨ha, hF⟩) n
      · have hdec := trabalho_passo ha
        rw [hn] at hdec
        have heq : trabalho (passo s) = n := by omega
        rw [Function.iterate_succ_apply]
        exact ih (passo s) (apto_passo hA) heq

/-- A folga de rodadas preserva o estado pronto alcançado no trabalho exato. -/
theorem pronto_com_folga (s : Estado) (hA : Apto s) {n : ℕ} (hn : trabalho s ≤ n) :
    Pronto ((passo^[n]) s) := by
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hn
  rw [hk, Nat.add_comm (trabalho s) k, Function.iterate_add_apply]
  exact pronto_iterado (pronto_em_trabalho s hA) k

/-- Ao terminar, a saída é exatamente a normalização da entrada. -/
theorem saida_iterado (f : FormulaCrua) {n : ℕ} (hn : trabalho (inicial f) ≤ n) :
    ((passo^[n]) (inicial f)).saida = normaliza f := by
  have hp := pronto_com_folga (inicial f) (apto_inicial f) hn
  have ht := total_iterado f n
  simp [total, hp.1, hp.2] at ht
  simpa [normaliza] using ht

/-- A fronteira de uma cláusula tem um símbolo além dos seus literais. -/
theorem length_codificaClausula (C : List LiteralCruo) :
    (codificaClausula C).length = (C.flatMap codificaLiteral).length + 1 := by
  simp [codificaClausula]

/-- A fita da deduplicação de uma cláusula não é maior que a fita original. -/
theorem length_codificaClausula_dedup_le (C : List LiteralCruo) :
    (codificaClausula C.dedup).length ≤ (codificaClausula C).length := by
  induction C with
  | nil => rfl
  | cons l C ih =>
      by_cases hl : l ∈ C
      · rw [List.dedup_cons_of_mem hl]
        have hlen : (codificaClausula C).length ≤ (codificaClausula (l :: C)).length := by
          simp only [length_codificaClausula, List.flatMap_cons, List.length_append]
          omega
        exact ih.trans hlen
      · rw [List.dedup_cons_of_notMem hl]
        simp only [length_codificaClausula, List.flatMap_cons, List.length_append] at ih ⊢
        omega

/-- A fórmula de uma única cláusula acrescenta os dois terminadores da entrada sem testemunha. -/
theorem length_codificaSoFormula_singleton (C : List LiteralCruo) :
    (codificaSoFormula [C]).length = (codificaClausula C).length + 2 := by
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]

/-- A fórmula de uma cláusula normalizada não excede a cláusula original em mais que dois símbolos. -/
theorem length_clausulaNormalizada_le (C : List LiteralCruo) :
    (codificaSoFormula (clausulaNormalizada C)).length ≤ (codificaClausula C).length + 2 := by
  cases h : clausulaTautologica C
  · have hd := length_codificaClausula_dedup_le C
    simpa [clausulaNormalizada, h, length_codificaSoFormula_singleton] using
      Nat.add_le_add_right hd 2
  · simp [clausulaNormalizada, h, codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]

/-- Expansão da fita global em cada campo do estado. -/
theorem codifica_expande (s : Estado) :
    codifica s = [Fronteira418.bitParaSimbolo s.tautologica] ++
      TGLExt.Kimi.AResumoDaClausulaNaFita.codificaVistos s.vistos ++
      codificaClausula s.restantes ++
      [Simbolo.fimF, Simbolo.sep, Fronteira418.bitParaSimbolo s.ativa] ++
      codificaSoFormula s.futuro ++ codificaSoFormula s.saida := by
  cases h : s.ativa <;>
    simp [codifica, vista, TGLExt.Kimi.AResumoDaClausulaNaFita.codificaEstado,
      codificaBits, Fronteira418.bitParaSimbolo, h, List.append_assoc]

/-- O comprimento da fita de uma fórmula é o corpo das cláusulas mais dois terminadores. -/
theorem length_codificaSoFormula (f : FormulaCrua) :
    (codificaSoFormula f).length = (f.flatMap codificaClausula).length + 2 := by
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]

/-- Acrescentar uma cláusula à saída acrescenta exatamente a fita dessa cláusula. -/
theorem length_saida_append_singleton (f : FormulaCrua) (C : List LiteralCruo) :
    (codificaSoFormula (f ++ [C])).length =
      (codificaSoFormula f).length + (codificaClausula C).length := by
  simp [length_codificaSoFormula, List.flatMap_append, List.length_append]
  omega

/-- O crescimento da saída numa rodada é limitado pela cláusula que ela consome. -/
theorem length_saida_clausulaNormalizada (f : FormulaCrua) (C : List LiteralCruo) :
    (codificaSoFormula (f ++ clausulaNormalizada C)).length ≤
      (codificaSoFormula f).length + (codificaClausula C).length := by
  cases h : clausulaTautologica C
  · rw [clausulaNormalizada, h]
    simpa [length_saida_append_singleton] using
      Nat.add_le_add_left (length_codificaClausula_dedup_le C) (codificaSoFormula f).length
  · simp [clausulaNormalizada, h]

/-- A emissão, incluindo a supressão inicial, é limitada pela cláusula corrente. -/
theorem length_saida_emitida (s : Estado) :
    (codificaSoFormula (s.saida ++ emitida s)).length ≤
      (codificaSoFormula s.saida).length + (codificaClausula s.restantes).length := by
  cases ht : s.tautologica
  · simpa [emitida, ht] using length_saida_clausulaNormalizada s.saida s.restantes
  · simp [emitida, ht]

/-- A rodada aumenta a fita do estado em no máximo um símbolo. -/
theorem codifica_passo_cresce_no_maximo_um (s : Estado) :
    (codifica (passo s)).length ≤ (codifica s).length + 1 := by
  by_cases ha : s.ativa = false
  · simp [passo, ha]
  · have ha' : s.ativa = true := by
      cases h : s.ativa
      · exact False.elim (ha h)
      · rfl
    have hs := length_saida_emitida s
    simp only [length_codificaSoFormula] at hs
    have hvazio : (codificaClausula ([] : List LiteralCruo)).length = 1 := by
      simp [length_codificaClausula]
    cases hF : s.futuro with
    | nil =>
        have hp : passo s =
            { vistos := [], restantes := [], ativa := false, tautologica := false,
              futuro := [], saida := s.saida ++ emitida s } := by
          simp [passo, ha', hF]
        rw [hp, codifica_expande, codifica_expande]
        simp only [hF, List.length_append, List.length_cons, List.length_nil,
          TGLExt.Kimi.AResumoDaClausulaNaFita.codificaVistos, List.flatMap_nil,
          length_codificaSoFormula]
        omega
    | cons D F =>
        have hp : passo s =
            { vistos := [], restantes := D, ativa := true, tautologica := false,
              futuro := F, saida := s.saida ++ emitida s } := by
          simp [passo, ha', hF]
        rw [hp, codifica_expande, codifica_expande]
        simp only [hF, List.length_append, List.length_cons, List.length_nil,
          TGLExt.Kimi.AResumoDaClausulaNaFita.codificaVistos, List.flatMap_nil,
          length_codificaSoFormula, List.flatMap_cons]
        omega

/-- O número de cláusulas não supera o comprimento da fita da fórmula. -/
theorem trabalho_le_length_formula (f : FormulaCrua) : f.length ≤ (codificaSoFormula f).length := by
  induction f with
  | nil => simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]
  | cons C F ih =>
      rw [show codificaSoFormula (C :: F) = codificaClausula C ++ codificaSoFormula F by
        simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits, List.append_assoc]]
      have hC : 1 ≤ (codificaClausula C).length := by simp [length_codificaClausula]
      simp only [List.length_cons, List.length_append]
      omega

/-- O trabalho inicial cabe na fita inicial do estado. -/
theorem trabalho_inicial_le_codifica (f : FormulaCrua) :
    trabalho (inicial f) ≤ (codifica (inicial f)).length := by
  have hf := trabalho_le_length_formula f
  simp only [length_codificaSoFormula] at hf
  simp only [inicial, trabalho, codifica_expande, if_true]
  simp only [List.length_append, List.length_cons, List.length_nil,
    TGLExt.Kimi.AResumoDaClausulaNaFita.codificaVistos, List.flatMap_nil,
    List.nil_append, length_codificaSoFormula, length_codificaClausula]
  omega

/-- Nenhum símbolo do corpo de uma fórmula é `fimF`. -/
theorem corpo_formula_sem_fimF (f : FormulaCrua) (x : Simbolo)
    (hx : x ∈ f.flatMap codificaClausula) : x ≠ Simbolo.fimF := by
  obtain ⟨C, _, hxC⟩ := List.mem_flatMap.mp hx
  exact clausula_sem_fimF C x hxC

/-- Controle do finalizador: descarta o estado corrente e o futuro, copia a saída. -/
inductive ModoFinal where
  | base | baseSep | baseAtiva | futuro | futuroSep | saida
  deriving DecidableEq, Fintype

/-- Ações do finalizador sobre os campos delimitados da fita. -/
def acaoFinal : ModoFinal → Simbolo → Option Simbolo × ModoFinal
  | .base, .fimF => (none, .baseSep)
  | .base, _ => (none, .base)
  | .baseSep, _ => (none, .baseAtiva)
  | .baseAtiva, _ => (none, .futuro)
  | .futuro, .fimF => (none, .futuroSep)
  | .futuro, _ => (none, .futuro)
  | .futuroSep, _ => (none, .saida)
  | .saida, x => (some x, .saida)

def specFinal : TGLExt.AConferenciaIncremental.MapaComEstadoSpec ModoFinal :=
  ⟨.base, acaoFinal⟩

/-- Descarte de um prefixo sem `fimF` e dos três símbolos do seu terminador. -/
theorem final_base (P R : List Simbolo) (b : Bool) (hP : ∀ x ∈ P, x ≠ Simbolo.fimF) :
    TGLExt.AConferenciaIncremental.reescreveComEstadoDe specFinal .base
      (P ++ [Simbolo.fimF, Simbolo.sep, Fronteira418.bitParaSimbolo b] ++ R) =
    TGLExt.AConferenciaIncremental.reescreveComEstadoDe specFinal .futuro R := by
  rw [List.append_assoc]
  rw [TGLExt.AConferenciaIncremental.reescreve_pula specFinal .base P _ (fun x hx => by
    simp [specFinal, acaoFinal, hP x hx])]
  rfl

/-- O modo de saída copia toda a palavra restante. -/
theorem final_saida (R : List Simbolo) :
    TGLExt.AConferenciaIncremental.reescreveComEstadoDe specFinal .saida R = R := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [TGLExt.AConferenciaIncremental.reescreveComEstadoDe]
      exact congrArg (List.cons x) ih

/-- Descarte do futuro e cópia integral da saída. -/
theorem final_futuro (f R : FormulaCrua) :
    TGLExt.AConferenciaIncremental.reescreveComEstadoDe specFinal .futuro
      (codificaSoFormula f ++ codificaSoFormula R) = codificaSoFormula R := by
  rw [show codificaSoFormula f = f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep] by
    simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]]
  rw [List.append_assoc]
  rw [TGLExt.AConferenciaIncremental.reescreve_pula specFinal .futuro
    (f.flatMap codificaClausula) _ (fun x hx => by
      simp [specFinal, acaoFinal, corpo_formula_sem_fimF f x hx])]
  rw [show [Simbolo.fimF, Simbolo.sep] ++ codificaSoFormula R =
    Simbolo.fimF :: Simbolo.sep :: codificaSoFormula R by rfl]
  change TGLExt.AConferenciaIncremental.reescreveComEstadoDe specFinal .saida
    (codificaSoFormula R) = _
  exact final_saida _

/-- O finalizador extrai exatamente a fita da saída. -/
theorem final_correto (s : Estado) :
    TGLExt.AConferenciaIncremental.reescreveComEstado specFinal (codifica s) =
      codificaSoFormula s.saida := by
  rw [codifica_expande]
  simp only [List.append_assoc]
  let P := [Fronteira418.bitParaSimbolo s.tautologica] ++
    (TGLExt.Kimi.AResumoDaClausulaNaFita.codificaVistos s.vistos ++
      codificaClausula s.restantes)
  change TGLExt.AConferenciaIncremental.reescreveComEstadoDe specFinal .base _ = _
  have hP : ∀ x ∈ P, x ≠ Simbolo.fimF := by
    simpa [P, List.append_assoc] using prefixo_vista_sem_fimF s
  have hbase := final_base P (codificaSoFormula s.futuro ++ codificaSoFormula s.saida)
    s.ativa hP
  simp only [P, List.append_assoc] at hbase ⊢
  rw [hbase]
  exact final_futuro s.futuro s.saida

/-- A projeção final é uma TM2 linear. -/
noncomputable def finalizador :
    TM2ComputableInPolyTime codifica id (fun s => codificaSoFormula s.saida) :=
  trocaSaida (TGLExt.AConferenciaIncremental.naEntrada codifica
    (TGLExt.AConferenciaIncremental.mapa specFinal)) final_correto

/-- Prefixo do estado inicial, incluindo a cláusula fictícia suprimida. -/
def prefixoInicial : List Simbolo :=
  [Simbolo.um, Simbolo.fimC, Simbolo.fimC, Simbolo.fimF, Simbolo.sep, Simbolo.um]

/-- A fita inicial é um prefixo fixo, a entrada intacta e a saída vazia. -/
theorem codifica_inicial (f : FormulaCrua) :
    codifica (inicial f) = prefixoInicial ++ codificaSoFormula f ++ [Simbolo.fimF, Simbolo.sep] := by
  simp [codifica_expande, inicial, prefixoInicial,
    TGLExt.Kimi.AResumoDaClausulaNaFita.codificaVistos, codificaClausula,
    codificaSoFormula, codificaEntrada, codificaFormula, codificaBits,
    Fronteira418.bitParaSimbolo, List.append_assoc]

/-- Inicialização polinomial por constante, cópia da entrada e sufixo fixo. -/
noncomputable def inicializador :
    TM2ComputableInPolyTime codificaSoFormula codifica inicial := by
  let I := Fronteira418.identidadeComoPalavra codificaSoFormula
  let P := Classical.choice (a_constante_tem_maquina I prefixoInicial)
  let S := Classical.choice (a_constante_tem_maquina I [Simbolo.fimF, Simbolo.sep])
  let J := junta (junta P I) S
  exact trocaSaida J (fun f => by
    simp only [id_eq]
    rw [codifica_inicial])

/-- A única operação interna ainda necessária: uma TM2 polinomial da rodada de cláusula. -/
def MaquinaDaRodadaNormalizacao : Prop :=
  Nonempty (TM2ComputableInPolyTime codifica codifica passo)

/-- Dada a máquina interna da rodada, inicialização, laço e projeção realizam a normalização crua. -/
theorem normalizacao_com_rodada (h : MaquinaDaRodadaNormalizacao) : NormalizacaoCruaNaFita := by
  obtain ⟨M⟩ := h
  obtain ⟨L⟩ := TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    M Simbolo.sep 1 codifica_passo_cresce_no_maximo_um
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch inicializador L
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ finalizador
  refine ⟨trocaSaida C₂ (fun f => ?_)⟩
  simp only [Function.comp_def]
  have hn : trabalho (inicial f) ≤ (codifica (inicial f)).length + 1 := by
    have h := trabalho_inicial_le_codifica f
    omega
  rw [saida_iterado f hn]
  rfl

#print axioms total_iterado
#print axioms codifica_passo_cresce_no_maximo_um
#print axioms normalizacao_com_rodada

end TGLExt.Kimi.ANormalizacaoCruaNaFita
