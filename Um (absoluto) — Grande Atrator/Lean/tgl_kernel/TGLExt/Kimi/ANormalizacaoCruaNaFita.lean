import TGLExt.Kimi.AClasseAfimPorNormalizacao
import TGLExt.Kimi.AResumoDaClausulaNaFita

set_option autoImplicit false

noncomputable section

/-!
# Peças dinâmicas para a normalização crua na fita

Este módulo não altera o normalizador puro. Ele expõe uma vista da cláusula corrente à máquina de
pertencimento já verificada, conservando separadamente as cláusulas futuras e a saída já montada.
-/

namespace TGLExt.Kimi.ANormalizacaoCruaNaFita

open Turing StateTransition
open TGLExt TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AConferenciaIncremental
open TGLExt.Kimi.AClasseAfimPorNormalizacao
open TGLExt.Kimi.AResumoDaClausulaNaFita
open TGLExt.OLacoDoPomboDadoOPasso
open CLRS.Chapter34.Turing.PolyBuilder

/-- Estado dinâmico da normalização: vistos na cláusula, restante da cláusula, presença de cláusula,
indicador de tautologia, cláusulas futuras e saída já produzida. -/
structure Estado where
  vistos : List AClasseAfimPorNormalizacao.LiteralCruo
  restantes : List AClasseAfimPorNormalizacao.LiteralCruo
  ativa : Bool
  tautologica : Bool
  futuro : FormulaCrua
  saida : FormulaCrua

/-- A vista usada pelo comparador de literais já implementado. -/
def vista (s : Estado) : EstadoResumo :=
  ⟨s.vistos, s.restantes, [s.ativa], s.tautologica⟩

/-- A fita inteira guarda primeiro o estado da cláusula, depois o futuro e a saída. -/
def codifica (s : Estado) : List Simbolo :=
  codificaEstado (vista s) ++ codificaSoFormula s.futuro ++ codificaSoFormula s.saida

/-- Controle da cópia da vista: para depois do único `fimF, sep` e do bit de atividade. -/
inductive ModoVista where
  | antes | depoisFimF | depoisSep | pronto
  deriving DecidableEq, Fintype

/-- Copia a vista e descarta os dois sufixos de fórmulas. -/
def acaoVista : ModoVista → Simbolo → Option Simbolo × ModoVista
  | .antes, .fimF => (some .fimF, .depoisFimF)
  | .antes, x => (some x, .antes)
  | .depoisFimF, x => (some x, .depoisSep)
  | .depoisSep, x => (some x, .pronto)
  | .pronto, _ => (none, .pronto)

def specVista : MapaComEstadoSpec ModoVista := ⟨.antes, acaoVista⟩

/-- Um trecho sem `fimF` é copiado; os três símbolos finais da vista também são copiados. -/
theorem vista_copia_sem_fimF (P R : List Simbolo) (b : Bool)
    (hP : ∀ x ∈ P, x ≠ Simbolo.fimF) :
    reescreveComEstadoDe specVista .antes
      (P ++ [Simbolo.fimF, Simbolo.sep, Fronteira418.bitParaSimbolo b] ++ R) =
      P ++ [Simbolo.fimF, Simbolo.sep, Fronteira418.bitParaSimbolo b] := by
  rw [List.append_assoc]
  rw [reescreve_copia specVista .antes P _ (fun x hx => by simp [specVista, acaoVista, hP x hx])]
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_emite specVista .antes .depoisFimF Simbolo.fimF Simbolo.fimF _ rfl,
    reescreve_emite specVista .depoisFimF .depoisSep Simbolo.sep Simbolo.sep _ rfl,
    reescreve_emite specVista .depoisSep .pronto (Fronteira418.bitParaSimbolo b)
      (Fronteira418.bitParaSimbolo b) R rfl]
  rw [← List.append_nil R, reescreve_pula specVista .pronto R [] (fun _ _ => rfl)]
  simp
  rfl

/-- Nenhum símbolo de um literal é `fimF`. -/
theorem literal_sem_fimF (l : AClasseAfimPorNormalizacao.LiteralCruo) (x : Simbolo)
    (hx : x ∈ codificaLiteral l) : x ≠ Simbolo.fimF := by
  rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> exact Simbolo.noConfusion

/-- Nenhum símbolo da cabeça opcional é `fimF`. -/
theorem cabeca_sem_fimF (C : List AClasseAfimPorNormalizacao.LiteralCruo) (x : Simbolo)
    (hx : x ∈ codificaCabeca C.head?) : x ≠ Simbolo.fimF := by
  cases C with
  | nil =>
      have hxc : x = Simbolo.fimC := by simpa [codificaCabeca] using hx
      subst x
      exact Simbolo.noConfusion
  | cons l C =>
      simp only [List.head?_cons] at hx
      exact literal_sem_fimF l x hx

/-- Nenhum símbolo da lista de vistos é `fimF`. -/
theorem vistos_sem_fimF (S : List AClasseAfimPorNormalizacao.LiteralCruo) (x : Simbolo)
    (hx : x ∈ codificaVistos S) : x ≠ Simbolo.fimF := by
  simp only [codificaVistos, List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · obtain ⟨l, hl, hxl⟩ := List.mem_flatMap.mp hx
    rw [List.mem_append, List.mem_singleton] at hxl
    rcases hxl with hxl | rfl
    · exact literal_sem_fimF l x hxl
    · exact Simbolo.noConfusion
  · exact Simbolo.noConfusion

/-- Nenhum símbolo de uma cláusula codificada é `fimF`. -/
theorem clausula_sem_fimF (C : List AClasseAfimPorNormalizacao.LiteralCruo) (x : Simbolo)
    (hx : x ∈ codificaClausula C) : x ≠ Simbolo.fimF := by
  simp only [codificaClausula, List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · obtain ⟨l, _, hxl⟩ := List.mem_flatMap.mp hx
    exact literal_sem_fimF l x hxl
  · exact Simbolo.noConfusion

/-- O prefixo anterior ao terminador da vista não contém `fimF`. -/
theorem prefixo_vista_sem_fimF (s : Estado) :
    ∀ x ∈ ([Fronteira418.bitParaSimbolo s.tautologica] ++
      codificaVistos s.vistos ++ codificaClausula s.restantes), x ≠ Simbolo.fimF := by
  intro x hx
  simp only [List.mem_append, List.mem_singleton] at hx
  rcases hx with (rfl | hx) | hx
  · cases s.tautologica <;> exact Simbolo.noConfusion
  · exact vistos_sem_fimF s.vistos x hx
  · exact clausula_sem_fimF s.restantes x hx

/-- A extração do estado da cláusula é correta para todo estado global. -/
theorem vista_correto (s : Estado) :
    reescreveComEstado specVista (codifica s) = codificaEstado (vista s) := by
  let P := [Fronteira418.bitParaSimbolo s.tautologica] ++
    codificaVistos s.vistos ++ codificaClausula s.restantes
  have hvista : codificaEstado (vista s) = P ++
      [Simbolo.fimF, Simbolo.sep, Fronteira418.bitParaSimbolo s.ativa] := by
    cases h : s.ativa <;>
      simp [h, vista, P, codificaEstado, codificaBits,
        Fronteira418.bitParaSimbolo, List.append_assoc]
  have hcod : codifica s = P ++
      [Simbolo.fimF, Simbolo.sep, Fronteira418.bitParaSimbolo s.ativa] ++
      (codificaSoFormula s.futuro ++ codificaSoFormula s.saida) := by
    rw [codifica, hvista]
    simp only [List.append_assoc]
  rw [hcod, hvista]
  exact vista_copia_sem_fimF P _ s.ativa (prefixo_vista_sem_fimF s)

/-- O estado da cláusula é extraído por uma TM2 linear. -/
noncomputable def maquinaDoEstadoDaVista :
    TM2ComputableInPolyTime codifica codificaEstado vista :=
  trocaSaida (naEntrada codifica (mapa specVista)) vista_correto

/-- A vista de trabalho é obtida pela exposição da cabeça já implementada. -/
noncomputable def maquinaDaVista :
    TM2ComputableInPolyTime codifica codificaTrabalho vista := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoEstadoDaVista maquinaDoTrabalho)
  exact trocaSaida C (fun _ => rfl)

/-- O literal atual, ou o literal padrão fora de uma cláusula não vazia. -/
def atual (s : Estado) : AClasseAfimPorNormalizacao.LiteralCruo :=
  literalDoTrabalho none (vista s)

/-- A consulta de duplicado ou de complementar no alfabeto do comparador existente. -/
def consulta (inverte : Bool) (s : Estado) : AClasseAfimPorNormalizacao.LiteralCruo :=
  consultaDoTrabalho inverte (vista s)

/-- A consulta de duplicado/complementar tem TM2 polinomial sobre a fita do estado inteiro. -/
noncomputable def maquinaDaConsulta (inverte : Bool) :
    TM2ComputableInPolyTime codifica id
      (fun s => [Fronteira418.bitParaSimbolo (decide (consulta inverte s ∈ s.vistos))]) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaVista (maquinaDaBusca inverte))
  exact trocaSaida C (fun _ => rfl)

/-- O teste de duplicado tem uma TM2 cuja busca interna tem relógio quadrático comprovado. -/
noncomputable def maquinaDoDuplicado :
    TM2ComputableInPolyTime codifica id
      (fun s => [Fronteira418.bitParaSimbolo (decide (atual s ∈ s.vistos))]) := by
  exact trocaSaida (maquinaDaConsulta false) (fun _ => rfl)

/-- O teste de complementariedade reutiliza a mesma busca dinâmica. -/
noncomputable def maquinaDoComplementar :
    TM2ComputableInPolyTime codifica id
      (fun s => [Fronteira418.bitParaSimbolo (decide (complementar (atual s) ∈ s.vistos))]) := by
  exact trocaSaida (maquinaDaConsulta true) (fun _ => rfl)

#print axioms vista_correto
#print axioms maquinaDaVista
#print axioms maquinaDaConsulta

end TGLExt.Kimi.ANormalizacaoCruaNaFita
