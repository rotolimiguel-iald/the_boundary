import TGLExt.ACorrecaoDaEscalonadora
import TGLExt.Kimi.AEspectroDaFormulaAfim
import TGLExt.AConferenciaIncremental
import TGLExt.ARealimentacaoDaRodada

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Execução polinomial normalizada do backend GF(2)

A escalonadora original para com a palavra anotada correta, mas conserva no registro interno os bits da
última equação.  O adaptador abaixo troca somente cada `halt` por uma restauração do estado inicial
seguida de `halt`; como `load` e `halt` pertencem ao mesmo `stepAux`, nenhum passo de TM2 é acrescentado.
A configuração final é assim exatamente `Turing.haltList`, requisito da composição polinomial padrão.
-/

namespace TGLExt.Kimi.AMaquinaDoDecisorGF2

open scoped BigOperators
open Turing StateTransition
open TGLExt TGLExt.TraducaoTuring TGLExt.APonteAoTM2
open TGLExt.AMaquinaDoEscalonado TGLExt.ACorrecaoDaEscalonadora
open TGLExt.OSolverGF2 TGLExt.AMorteEARessurreicao
open TGLExt.Kimi.AEspectroDaFormulaAfim
open Turing.TM2.Stmt

/-- Substitui cada parada pela restauração do registro inicial seguida da parada. -/
def normalizaStmtE :
    Turing.TM2.Stmt aEscalonadora.Γ aEscalonadora.Λ aEscalonadora.σ →
      Turing.TM2.Stmt aEscalonadora.Γ aEscalonadora.Λ aEscalonadora.σ
  | .push k f q => .push k f (normalizaStmtE q)
  | .peek k f q => .peek k f (normalizaStmtE q)
  | .pop k f q => .pop k f (normalizaStmtE q)
  | .load f q => .load f (normalizaStmtE q)
  | .branch f q₁ q₂ => .branch f (normalizaStmtE q₁) (normalizaStmtE q₂)
  | .goto f => .goto f
  | .halt => .load (fun _ => aEscalonadora.initialState) .halt

/-- Só uma configuração já parada tem seu registro alterado. -/
def normalizaCfgE (c : aEscalonadora.Cfg) : aEscalonadora.Cfg :=
  if c.l = none then { c with var := aEscalonadora.initialState } else c

/-- A mesma máquina concreta, com todas as paradas normalizadas. -/
def aEscalonadoraNormalizada : Turing.FinTM2 where
  K := aEscalonadora.K
  kDecidableEq := aEscalonadora.kDecidableEq
  kFin := aEscalonadora.kFin
  k₀ := aEscalonadora.k₀
  k₁ := aEscalonadora.k₁
  Γ := aEscalonadora.Γ
  Λ := aEscalonadora.Λ
  main := aEscalonadora.main
  ΛFin := aEscalonadora.ΛFin
  σ := aEscalonadora.σ
  initialState := aEscalonadora.initialState
  σFin := aEscalonadora.σFin
  Γk₀Fin := aEscalonadora.Γk₀Fin
  m := fun l => normalizaStmtE (aEscalonadora.m l)

@[simp] theorem normalizaCfgE_de_ativa (c : aEscalonadora.Cfg) (hc : c.l ≠ none) :
    normalizaCfgE c = c := by
  simp [normalizaCfgE, hc]

@[simp] theorem normalizaCfgE_parada (c : aEscalonadora.Cfg) (hc : c.l = none) :
    normalizaCfgE c = { c with var := aEscalonadora.initialState } := by
  simp [normalizaCfgE, hc]

/-- A normalização comuta exatamente com `stepAux`, inclusive no último passo. -/
theorem stepAux_normalizaStmtE (q : Turing.TM2.Stmt aEscalonadora.Γ aEscalonadora.Λ aEscalonadora.σ)
    (v : aEscalonadora.σ) (S : ∀ k, List (aEscalonadora.Γ k)) :
    Turing.TM2.stepAux (normalizaStmtE q) v S =
      normalizaCfgE (Turing.TM2.stepAux q v S) := by
  induction q generalizing v S with
  | push k f q ih =>
      simp [normalizaStmtE, Turing.TM2.stepAux, ih]
  | peek k f q ih =>
      simp [normalizaStmtE, Turing.TM2.stepAux, ih]
  | pop k f q ih =>
      simp [normalizaStmtE, Turing.TM2.stepAux, ih]
  | load f q ih =>
      simp [normalizaStmtE, Turing.TM2.stepAux, ih]
  | branch f q₁ q₂ ih₁ ih₂ =>
      by_cases h : f v <;> simp [normalizaStmtE, Turing.TM2.stepAux, h, ih₁, ih₂]
  | goto f => rfl
  | halt => rfl

/-- Um passo da máquina normalizada é o passo antigo seguido da normalização do destino. -/
theorem step_normalizada (c : aEscalonadora.Cfg) :
    aEscalonadoraNormalizada.step c = (aEscalonadora.step c).map normalizaCfgE := by
  obtain ⟨l, v, S⟩ := c
  cases l with
  | none => rfl
  | some l =>
      change some (Turing.TM2.stepAux (normalizaStmtE (aEscalonadora.m l)) v S) = _
      rw [stepAux_normalizaStmtE]
      rfl

@[simp] theorem normalizaCfgE_l (c : aEscalonadora.Cfg) :
    (normalizaCfgE c).l = c.l := by
  simp only [normalizaCfgE]
  split <;> rfl

/-- Se o passo retorna `none`, a configuração já estava parada. -/
theorem l_none_de_step_none (tm : Turing.FinTM2) {c : tm.Cfg}
    (h : tm.step c = none) : c.l = none := by
  obtain ⟨l, v, S⟩ := c
  cases l <;> simp_all [Turing.FinTM2.step, Turing.TM2.step]

/-- Uma configuração sem rótulo não tem próximo passo. -/
theorem step_none_de_l_none (tm : Turing.FinTM2) (c : tm.Cfg) (hc : c.l = none) :
    tm.step c = none := by
  obtain ⟨l, v, S⟩ := c
  cases l with
  | none => rfl
  | some l => simp at hc

/-- Uma configuração parada permanece inalterada no corredor. -/
theorem correrE_de_parada (tm : Turing.FinTM2) (c : tm.Cfg) (hc : c.l = none) (fuel : ℕ) :
    correrE tm c fuel = some c := by
  cases fuel with
  | zero => rfl
  | succ fuel =>
      rw [correrE, step_none_de_l_none tm c hc]

/-- Antes da parada, o corredor normalizado acompanha o corredor original com o mesmo combustível. -/
theorem correrE_normalizado (c : aEscalonadora.Cfg) (hc : c.l ≠ none) :
    ∀ (fuel : ℕ) (d : aEscalonadora.Cfg),
      correrE aEscalonadora c fuel = some d →
        correrE aEscalonadoraNormalizada c fuel = some (normalizaCfgE d) := by
  intro fuel
  induction fuel generalizing c with
  | zero =>
      intro d hd
      have hcd : c = d := Option.some.inj hd
      subst d
      rw [normalizaCfgE_de_ativa c hc]
      rfl
  | succ fuel ih =>
      intro d hd
      rw [correrE] at hd
      cases hstep : aEscalonadora.step c with
      | none =>
          exact absurd (l_none_de_step_none aEscalonadora hstep) hc
      | some c' =>
          simp only [hstep] at hd
          have hnew : aEscalonadoraNormalizada.step c = some (normalizaCfgE c') := by
            rw [step_normalizada, hstep]
            rfl
          cases hl : c'.l with
          | none =>
              have hparada : correrE aEscalonadora c' fuel = some c' :=
                correrE_de_parada _ _ hl fuel
              rw [hparada] at hd
              have hcd : c' = d := Option.some.inj hd
              subst d
              rw [correrE, hnew]
              change correrE aEscalonadoraNormalizada (normalizaCfgE c') fuel =
                some (normalizaCfgE c')
              exact correrE_de_parada aEscalonadoraNormalizada
                (normalizaCfgE c') ((normalizaCfgE_l c').trans hl) fuel
          | some l =>
              have hc' : c'.l ≠ none := by simp [hl]
              rw [correrE, hnew, normalizaCfgE_de_ativa c' hc']
              exact ih c' hc' d hd

/-- Uma corrida concreta bem-sucedida fornece a noção canônica de execução limitada. -/
def correrE_comoExecucaoLimitada (tm : Turing.FinTM2) :
    ∀ (fuel : ℕ) (c d : tm.Cfg), correrE tm c fuel = some d →
      EvalsToInTime tm.step c (some d) fuel := by
  intro fuel
  induction fuel with
  | zero =>
      intro c d hd
      have hcd : c = d := Option.some.inj hd
      subst d
      exact ⟨⟨0, rfl⟩, le_rfl⟩
  | succ fuel ih =>
      intro c d hd
      rw [correrE] at hd
      cases hstep : tm.step c with
      | none =>
          simp only [hstep] at hd
          have hcd : c = d := Option.some.inj hd
          subst d
          exact ⟨⟨0, rfl⟩, Nat.zero_le _⟩
      | some c' =>
          simp only [hstep] at hd
          have hrec := ih c' d hd
          refine ⟨⟨hrec.steps + 1, ?_⟩, Nat.succ_le_succ hrec.steps_le_m⟩
          rw [Function.iterate_succ_apply]
          change (flip Option.bind tm.step)^[hrec.steps] (tm.step c) = some d
          rw [hstep]
          exact hrec.evals_in_steps

/-- A palavra anotada efetivamente deixada na pilha de saída. -/
def palavraDosPivots {n : ℕ} (S : Espectro2 n) : List SimboloE :=
  (processaAnotado S []).flatMap encodePivo

/-- A configuração final da indução, já normalizada, é a configuração de parada canônica. -/
theorem normaliza_final_como_haltList {n : ℕ} (S : Espectro2 n) (vf : EstadoE) :
    normalizaCfgE (aConfigE none vf [] (palavraDosPivots S) [] [] []
      [] [] [] [] [] [] [] [] [] [] [] [] []) =
      Turing.haltList aEscalonadoraNormalizada (palavraDosPivots S) := by
  apply (Turing.TM2.Cfg.mk.injEq ..).mpr
  refine ⟨rfl, rfl, funext ?_⟩
  intro k
  cases k <;> rfl

/-- Execução exata e normalizada da escalonadora, antes de escolher o polinômio. -/
noncomputable def execucao_normalizada_da_escalonadora {n : ℕ} (S : Espectro2 n) :
    Turing.TM2OutputsInTime aEscalonadoraNormalizada (codificaEspectro S)
      (some (palavraDosPivots S)) (custoEscalonadora S) := by
  let h := inducao_da_escalonadora S [] BemFormados_nil aEscalonadora.initialState none [] []
  let vf := Classical.choose h
  have hrun := (Classical.choose_spec h).2
  have hinit : Turing.initList aEscalonadora (codificaEspectro S) =
      aConfigE (some FaseE.leEquacao) { aEscalonadora.initialState with achou := none }
        (codificaEspectro S) [] [] [] [] [] []
        [] [] [] [] [] [] [] [] [] [] [] := by
    unfold Turing.initList aConfigE
    congr
    funext k
    cases k <;> rfl
  have hinitN : Turing.initList aEscalonadoraNormalizada (codificaEspectro S) =
      Turing.initList aEscalonadora (codificaEspectro S) := rfl
  have hrun' : correrE aEscalonadora (Turing.initList aEscalonadora (codificaEspectro S))
      (custoEscalonadora S) =
      some (aConfigE none vf [] (palavraDosPivots S) [] [] []
        [] [] [] [] [] [] [] [] [] [] [] [] []) := by
    rw [hinit]
    simpa [custoEscalonadora, codificaEspectro, palavraDosPivots, vf] using hrun
  change EvalsToInTime aEscalonadoraNormalizada.step
    (Turing.initList aEscalonadoraNormalizada (codificaEspectro S))
    (some (Turing.haltList aEscalonadoraNormalizada (palavraDosPivots S))) _
  rw [hinitN]
  rw [← normaliza_final_como_haltList S vf]
  apply correrE_comoExecucaoLimitada
  apply correrE_normalizado _ (by rw [hinit]; simp [aConfigE]) _ _ hrun'

/-- O polinômio explícito já provado para o combustível concreto. -/
noncomputable def relogioDaEscalonadora : Polynomial ℕ :=
  Classical.choose custo_escalonadora_polinomial

theorem relogioDaEscalonadora_cobre {n : ℕ} (S : Espectro2 n) :
    custoEscalonadora S ≤ relogioDaEscalonadora.eval (codificaEspectro S).length :=
  Classical.choose_spec custo_escalonadora_polinomial S

/-- Entrada dependente: a dimensão faz parte do tipo, mas a fita é exatamente `codificaEspectro`. -/
abbrev EntradaEspectral := Σ n : ℕ, Espectro2 n

def codificaEntradaEspectral (q : EntradaEspectral) : List SimboloE := codificaEspectro q.2

def pivotsDaEntrada (q : EntradaEspectral) : List SimboloE := palavraDosPivots q.2

/-- A escalonadora concreta, com o combustível polinomial e a parada canônica exigidos pela TM2. -/
noncomputable def escalonadora_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaEspectral id pivotsDaEntrada where
  tm := aEscalonadoraNormalizada
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := relogioDaEscalonadora
  outputsFun q := by
    obtain ⟨n, S⟩ := q
    have h := execucao_normalizada_da_escalonadora S
    have hle := relogioDaEscalonadora_cobre S
    have h' : EvalsToInTime aEscalonadoraNormalizada.step
        (Turing.initList aEscalonadoraNormalizada (codificaEspectro S))
        (some (Turing.haltList aEscalonadoraNormalizada (palavraDosPivots S)))
        (relogioDaEscalonadora.eval (codificaEspectro S).length) :=
      ⟨h.toEvalsTo, h.steps_le_m.trans hle⟩
    change EvalsToInTime aEscalonadoraNormalizada.step
      (Turing.initList aEscalonadoraNormalizada (List.map id (codificaEspectro S)))
      (Option.map (Turing.haltList aEscalonadoraNormalizada)
        (some (List.map id (palavraDosPivots S))))
      (relogioDaEscalonadora.eval (codificaEspectro S).length)
    simpa only [List.map_id_fun, Option.map_some, id_eq] using h'

/-- A palavra normalizada decodifica exatamente o escalonado funcional. -/
theorem decodifica_pivotsDaEntrada (q : EntradaEspectral) :
    decodificaPivots (pivotsDaEntrada q) = oEscalonado q.2 := by
  obtain ⟨n, S⟩ := q
  exact decodificaPivots_flatMap_encodePivo (processaAnotado S []) |>.trans
    (semAnotacoes_processaAnotado S [])

#print axioms execucao_normalizada_da_escalonadora
#print axioms escalonadora_computaEmTempoPolinomial
#print axioms decodifica_pivotsDaEntrada

end TGLExt.Kimi.AMaquinaDoDecisorGF2
