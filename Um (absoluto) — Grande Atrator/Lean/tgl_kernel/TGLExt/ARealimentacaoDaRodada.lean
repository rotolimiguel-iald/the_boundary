import TGLExt.Fronteira418.LoopBound
import TGLExt.Fronteira418.LoopRun
import TGLExt.Fronteira418.NomePorIteracao
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Macros
import TGLExt.IteracaoComEstado

set_option autoImplicit false

/-!
# A realimentação de uma iteração TM2

Dada `M : MaquinaDaRodada codigo passo`, uma máquina TM2 que computa `passo : σ → σ` em tempo
polinomial com a mesma codificação `codigo : σ → List Γ` na entrada e na saída (e com `Fintype Γ`
e `Fintype (M.tm.Γ M.tm.k₁)`), o controlador `Fronteira418.machine` executa `k + 1` iterações de `M`,
relendo a saída como entrada, com combustível de `k` marcas.

Prova aqui, para `σ`, `Γ`, `codigo` e `passo` quaisquer:
a execução do controlador até a saída `codigo (passo^[k + 1] s)` em no máximo `relogio M k s`
passos;
a cota `relogio M k s ≤ k · B₀(L + c·k) + M.time(L + c·k) + 1`, com `L = |codigo s|`, quando
`|codigo (passo s)| ≤ |codigo s| + c` para todo `s`, e a cota polinomial em `|codigo s|` quando
`k ≤ |codigo s|`;
a ligação de `executaAte` (iteração com combustível e parada) à iteração de `rodadaFechada`, e a
saída do laço quando `executaAte etapa (k + 1) s = some fim`;
no decisor completo `Fronteira418.DecisorCompleto`, a execução com o tipo de
`Fronteira418.loop_run`, e o relógio, o polinômio de cota e `B₀` iguais aos de lá;
o laço inteiro a partir da configuração inicial: `pacote M s` traz uma marca de combustível por
símbolo de `codigo s`, o empacotador `codigo s ↦ pacote M s` é TM2 de tempo polinomial
(`empacotador`), e o controlador leva `pacote M s` a `codigo (passo^[|codigo s| + 1] s)` em no
máximo `(tempoInteiro M c)(|pacote M s|)` passos (`laco_inteiro_run`,
`laco_computaEmTempoPolinomial`); composto com o empacotador,
`s ↦ passo^[|codigo s| + 1] s` é TM2 de tempo polinomial com `codigo` na entrada e na saída
(`iterado_computaEmTempoPolinomial`).

Não constrói a máquina da iteração de nenhum problema concreto e não é termo de `AFronteira`,
que segue aberta.
-/

namespace TGLExt.ARealimentacaoDaRodada

open Turing TGLExt.IteracaoComEstado

section Laco

/-- Máquina TM2 em tempo polinomial que computa `passo` sobre a codificação `codigo`, com a mesma
codificação na entrada e na saída. -/
abbrev MaquinaDaRodada {σ Γ : Type} (codigo : σ → List Γ) (passo : σ → σ) :=
  Turing.TM2ComputableInPolyTime codigo codigo passo

variable {σ Γ : Type} {codigo : σ → List Γ} {passo : σ → σ}

/-- `k` marcas de combustível idênticas, com separador `sep`. -/
def marcas (M : MaquinaDaRodada codigo passo) (sep : Γ) (k : ℕ) :
    List (Option (Sum Γ (M.tm.Γ M.tm.k₁))) :=
  List.replicate k (some (Sum.inl sep))

/-- Conversão do símbolo de saída de `M` no símbolo de entrada da mesma máquina. -/
def releitura (M : MaquinaDaRodada codigo passo) : M.tm.Γ M.tm.k₁ → M.tm.Γ M.tm.k₀ :=
  fun x => M.inputAlphabet.invFun (M.outputAlphabet x)

/-- Relógio do laço: a primeira iteração mais cada reinício, de `k + 1` iterações a partir de `s`. -/
noncomputable def relogio (M : MaquinaDaRodada codigo passo) : ℕ → σ → ℕ
  | 0, s => M.time.eval (codigo s).length + 1
  | k + 1, s =>
      (M.time.eval (codigo s).length + 2 * (codigo (passo s)).length + 3) +
        relogio M k (passo s)

/-- O controlador, alimentado com `k` marcas e a codificação de `s`, para com a codificação de
`passo^[k + 1] s` na saída em no máximo `relogio M k s` passos (`EvalsToInTime`). -/
noncomputable def laco_run [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (k : ℕ) (s : σ) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (Fronteira418.entryLoop M.tm (marcas M sep k)
        (List.map M.inputAlphabet.invFun (codigo s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (List.map M.outputAlphabet.invFun (codigo (passo^[k + 1] s)))))
      (relogio M k s) := by
  induction k generalizing s with
  | zero =>
    have h := M.outputsFun s
    have hr : StateTransition.EvalsToInTime
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
        (Fronteira418.entryLoop M.tm []
          (List.map M.inputAlphabet.invFun (codigo s)))
        (some (Fronteira418.checkStage M.tm []
          (List.map M.outputAlphabet.invFun (codigo (passo s)))))
        (M.time.eval (codigo s).length) := by
      rw [← Fronteira418.loopMap_init_eq_entry, ← Fronteira418.loopMap_halt_eq_check]
      exact Fronteira418.lift_round M.tm sep M.inputAlphabet.invFun (releitura M) [] [] h (by rfl)
    have chain := StateTransition.EvalsToInTime.trans
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (M.time.eval (codigo s).length) 1 _ _ _ hr
      (Fronteira418.finish_outputs M.tm sep M.inputAlphabet.invFun (releitura M)
        (List.map M.outputAlphabet.invFun (codigo (passo s))))
    convert chain using 1 <;>
      simp [relogio, Nat.add_comm] <;> rfl
  | succ k ih =>
    have h := M.outputsFun s
    have one := Fronteira418.one_more_round M.tm sep M.inputAlphabet.invFun (releitura M)
      (marcas M sep k)
      (List.map M.inputAlphabet.invFun (codigo s))
      (List.map M.outputAlphabet.invFun (codigo (passo s)))
      (M.time.eval (codigo s).length) h
    have next := ih (passo s)
    rw [Function.iterate_succ_apply] at next
    have next' : StateTransition.EvalsToInTime
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
        (Fronteira418.entryLoop M.tm (marcas M sep k)
          ((List.map M.outputAlphabet.invFun (codigo (passo s))).map (releitura M)))
        (some (Turing.haltList
          (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
          (List.map M.outputAlphabet.invFun (codigo (passo^[k + 1] (passo s))))))
        (relogio M k (passo s)) := by
      simpa [releitura, Function.comp_def, List.map_map] using next
    have chain := StateTransition.EvalsToInTime.trans
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (M.time.eval (codigo s).length +
        2 * (List.map M.outputAlphabet.invFun (codigo (passo s))).length + 3)
      (relogio M k (passo s)) _ _ _ one next'
    convert chain using 1
    · simp [marcas, List.replicate_succ]
    · rfl
    · simp [relogio, Nat.add_comm]

/-- `B₀(t) = M.time(t) + 2t + 6`, a parcela de cada iteração na cota do relógio. -/
def B0 (M : MaquinaDaRodada codigo passo) (t : ℕ) : ℕ := M.time.eval t + 2 * t + 6

/-- Polinômio de cota: `M.time + X · (M.time + 2X + 6) + 1`. -/
noncomputable def limite (M : MaquinaDaRodada codigo passo) : Polynomial ℕ :=
  M.time + Polynomial.X * (M.time + 2 * Polynomial.X + 6) + 1

/-- `(limite M)(t) = M.time(t) + t · B₀(t) + 1`. -/
theorem eval_limite (M : MaquinaDaRodada codigo passo) (t : ℕ) :
    (limite M).eval t = M.time.eval t + t * B0 M t + 1 := by
  simp [limite, B0, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]

/-- Se, para todo `s`, a codificação de `passo s` excede a de `s` em no máximo `c` (hipótese `hc`),
então `relogio M k s ≤ k · B₀(|codigo s| + c·k) + M.time(|codigo s| + c·k) + 1`. -/
theorem relogio_le_aux (M : MaquinaDaRodada codigo passo) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) :
    ∀ (k : ℕ) (s : σ), relogio M k s ≤
      k * B0 M ((codigo s).length + c * k) + M.time.eval ((codigo s).length + c * k) + 1 := by
  intro k
  induction k with
  | zero =>
    intro s
    simp [relogio, B0]
  | succ k ih =>
    intro s
    have hstep := hc s
    have hrec := ih (passo s)
    have e : c * (k + 1) = c * k + c := by ring
    have hlen : (codigo (passo s)).length + c * k ≤ (codigo s).length + c * (k + 1) := by
      omega
    have heval : M.time.eval ((codigo (passo s)).length + c * k) ≤
        M.time.eval ((codigo s).length + c * (k + 1)) :=
      Turing.TM2Comp.Polynomial.eval_mono_nat hlen
    have hB : B0 M ((codigo (passo s)).length + c * k) ≤
        B0 M ((codigo s).length + c * (k + 1)) := by
      dsimp [B0]
      omega
    have hm : M.time.eval (codigo s).length ≤
        M.time.eval ((codigo s).length + c * (k + 1)) :=
      Turing.TM2Comp.Polynomial.eval_mono_nat (Nat.le_add_right _ _)
    have hcost : M.time.eval (codigo s).length + 2 * (codigo (passo s)).length + 3 ≤
        B0 M ((codigo s).length + c * (k + 1)) := by
      dsimp [B0]
      omega
    have hmul : k * B0 M ((codigo (passo s)).length + c * k) ≤
        k * B0 M ((codigo s).length + c * (k + 1)) := Nat.mul_le_mul_left k hB
    have hs : (k + 1) * B0 M ((codigo s).length + c * (k + 1)) =
        k * B0 M ((codigo s).length + c * (k + 1)) +
          B0 M ((codigo s).length + c * (k + 1)) := by ring
    change (M.time.eval (codigo s).length + 2 * (codigo (passo s)).length + 3) +
        relogio M k (passo s) ≤
      (k + 1) * B0 M ((codigo s).length + c * (k + 1)) +
        M.time.eval ((codigo s).length + c * (k + 1)) + 1
    omega

/-- Com `hc` como em `relogio_le_aux` e `k ≤ |codigo s|`,
`relogio M k s ≤ (limite M)((c + 1) · |codigo s|)`. -/
theorem relogio_le_limite (M : MaquinaDaRodada codigo passo) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c)
    (k : ℕ) (s : σ) (hk : k ≤ (codigo s).length) :
    relogio M k s ≤ (limite M).eval ((c + 1) * (codigo s).length) := by
  have haux := relogio_le_aux M c hc k s
  have hck : c * k ≤ c * (codigo s).length := Nat.mul_le_mul_left c hk
  have e2 : (c + 1) * (codigo s).length = c * (codigo s).length + (codigo s).length := by ring
  have hT : (codigo s).length + c * k ≤ (c + 1) * (codigo s).length := by
    rw [e2]
    omega
  have hLU : (codigo s).length ≤ (c + 1) * (codigo s).length := by
    rw [e2]
    exact Nat.le_add_left _ _
  have heval : M.time.eval ((codigo s).length + c * k) ≤
      M.time.eval ((c + 1) * (codigo s).length) :=
    Turing.TM2Comp.Polynomial.eval_mono_nat hT
  have hB : B0 M ((codigo s).length + c * k) ≤ B0 M ((c + 1) * (codigo s).length) := by
    dsimp [B0]
    omega
  have m1 : k * B0 M ((codigo s).length + c * k) ≤
      (codigo s).length * B0 M ((codigo s).length + c * k) := Nat.mul_le_mul_right _ hk
  have m2 : (codigo s).length * B0 M ((codigo s).length + c * k) ≤
      (codigo s).length * B0 M ((c + 1) * (codigo s).length) := Nat.mul_le_mul_left _ hB
  have m3 : (codigo s).length * B0 M ((c + 1) * (codigo s).length) ≤
      ((c + 1) * (codigo s).length) * B0 M ((c + 1) * (codigo s).length) :=
    Nat.mul_le_mul_right _ hLU
  rw [eval_limite]
  omega

end Laco

section Ponte

variable {σ : Type}

/-- Resultado já terminado permanece; resultado pendente é submetido à etapa. -/
def rodadaFechada (etapa : σ → ResultadoRodada σ) : ResultadoRodada σ → ResultadoRodada σ
  | .done fim => .done fim
  | .more s => etapa s

/-- `.done fim` é ponto fixo de `rodadaFechada etapa`. -/
theorem rodadaFechada_iterate_done (etapa : σ → ResultadoRodada σ) (n : ℕ) (fim : σ) :
    (rodadaFechada etapa)^[n] (.done fim) = .done fim := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    exact ih

/-- `executaAte etapa n s = some fim` se e somente se `n` aplicações de `rodadaFechada etapa`
a `.more s` dão `.done fim`. -/
theorem executaAte_some_iff (etapa : σ → ResultadoRodada σ) (n : ℕ) (s fim : σ) :
    executaAte etapa n s = some fim ↔
      (rodadaFechada etapa)^[n] (.more s) = .done fim := by
  induction n generalizing s with
  | zero => simp [executaAte]
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    have hf : rodadaFechada etapa (.more s) = etapa s := rfl
    rw [hf]
    cases hr : etapa s with
    | done fim' => simp [executaAte, hr, rodadaFechada_iterate_done]
    | more p => simpa [executaAte, hr] using ih p

/-- `executaAte etapa n s = none` se e somente se `n` aplicações de `rodadaFechada etapa`
a `.more s` ainda dão `.more p` para algum `p`. -/
theorem executaAte_none_iff (etapa : σ → ResultadoRodada σ) (n : ℕ) (s : σ) :
    executaAte etapa n s = none ↔
      ∃ p, (rodadaFechada etapa)^[n] (.more s) = .more p := by
  induction n generalizing s with
  | zero => simp [executaAte]
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    have hf : rodadaFechada etapa (.more s) = etapa s := rfl
    rw [hf]
    cases hr : etapa s with
    | done fim' => simp [executaAte, hr, rodadaFechada_iterate_done]
    | more p => simpa [executaAte, hr] using ih p

/-- Se `M` computa `rodadaFechada etapa` sobre `codigoR` e
`executaAte etapa (k + 1) s = some fim`, o controlador, com `k` marcas e a codificação de
`.more s`, para com `codigoR (.done fim)` na saída em no máximo `relogio M k (.more s)` passos. -/
noncomputable def laco_run_saida {Γ : Type} [Fintype Γ]
    {etapa : σ → ResultadoRodada σ} {codigoR : ResultadoRodada σ → List Γ}
    (M : MaquinaDaRodada codigoR (rodadaFechada etapa))
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (k : ℕ) (s fim : σ)
    (h : executaAte etapa (k + 1) s = some fim) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (Fronteira418.entryLoop M.tm (marcas M sep k)
        (List.map M.inputAlphabet.invFun (codigoR (.more s))))
      (some (Turing.haltList
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (List.map M.outputAlphabet.invFun (codigoR (.done fim)))))
      (relogio M k (.more s)) := by
  have hit := (executaAte_some_iff etapa (k + 1) s fim).mp h
  have r := laco_run M sep k (.more s)
  rw [hit] at r
  exact r

end Ponte

section Instancia

open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open TGLExt.AFronteiraNaLinguaClassica TGLExt.OSentidoConstroiONome

/-- O relógio `relogio` coincide com `Fronteira418.loopClock` para
`M : Fronteira418.DecisorCompleto`. -/
theorem relogio_eq_loopClock (M : Fronteira418.DecisorCompleto) (n : ℕ)
    (s : Fronteira418.EstadoParcial) :
    relogio M n s = Fronteira418.loopClock M n s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => simp [relogio, Fronteira418.loopClock, ih]

/-- O polinômio `limite` coincide com `Fronteira418.loopBound`. -/
theorem limite_eq_loopBound (M : Fronteira418.DecisorCompleto) :
    limite M = Fronteira418.loopBound M := rfl

/-- `B0` coincide com `Fronteira418.B0`. -/
theorem B0_eq (M : Fronteira418.DecisorCompleto) (t : ℕ) :
    B0 M t = Fronteira418.B0 M t := rfl

/-- No decisor completo, `laco_run` dá a execução com o tipo de `Fronteira418.loop_run`: o
controlador, com `n` marcas e a codificação de `s`, para com a codificação de
`(passoParcial decideSAT)^[n + 1] s` em no máximo `Fronteira418.loopClock M n s` passos. -/
noncomputable def laco_run_no_decisor_completo (M : Fronteira418.DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] (n : ℕ) (s : Fronteira418.EstadoParcial) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm Simbolo.sep M.inputAlphabet.invFun
        (Fronteira418.readOutM M)).step
      (Fronteira418.entryLoop M.tm (Fronteira418.canonicalFuel M n)
        (List.map M.inputAlphabet.invFun (codificaEntrada s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm Simbolo.sep M.inputAlphabet.invFun (Fronteira418.readOutM M))
        (List.map M.outputAlphabet.invFun
          (codificaEntrada ((Fronteira418.passoParcial decideSAT)^[n + 1] s)))))
      (Fronteira418.loopClock M n s) := by
  have h := laco_run M Simbolo.sep n s
  rw [relogio_eq_loopClock] at h
  exact h

end Instancia

section LacoInteiro

open CLRS.Chapter34.Turing.PolyBuilder

variable {σ Γ : Type} {codigo : σ → List Γ} {passo : σ → σ}

/-- As duas células de um símbolo: a marca de combustível `none` e o dado `some (Sum.inl x)`. -/
def celulas (M : MaquinaDaRodada codigo passo) (x : Γ) :
    List (Option (Sum Γ (M.tm.Γ M.tm.k₁))) :=
  [none, some (Sum.inl x)]

/-- O pacote de `s`: as células de cada símbolo de `codigo s`; tem `|codigo s|` marcas. -/
def pacote (M : MaquinaDaRodada codigo passo) (s : σ) :
    List (Option (Sum Γ (M.tm.Γ M.tm.k₁))) :=
  (codigo s).flatMap (celulas M)

/-- O corpo local do empacotador: duas células por símbolo. -/
def corpoDoPacote (M : MaquinaDaRodada codigo passo) :
    LoopBody Γ (Option (Sum Γ (M.tm.Γ M.tm.k₁))) where
  emit := celulas M
  cost _ := 2
  emit_length_le_cost := by
    intro x
    simp [celulas]

/-- TM2 de tempo polinomial que leva `codigo s` a `pacote M s`. -/
noncomputable def empacotador [Fintype Γ] (M : MaquinaDaRodada codigo passo) :
    Turing.TM2ComputableInPolyTime codigo (pacote M) id :=
  let B := boundedLoop_computableInPolyTime (corpoDoPacote M)
  { tm := B.tm
    inputAlphabet := B.inputAlphabet
    outputAlphabet := B.outputAlphabet
    time := B.time
    outputsFun := fun s => B.outputsFun (codigo s) }

/-- Uma marca por símbolo. -/
theorem ticks_celulas [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (l : List Γ) :
    Fronteira418.ticks M.tm (l.flatMap (celulas M)) = l.length := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    unfold Fronteira418.ticks at ih ⊢
    have h1 : ((celulas M x).filter Option.isNone).length = 1 := rfl
    rw [List.flatMap_cons, List.filter_append, List.length_append, ih, h1, List.length_cons]
    omega

/-- Os dados das células, lidos pelo controlador, são a entrada da primeira iteração. -/
theorem dados_celulas [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (l : List Γ) :
    ((l.flatMap (celulas M)).filterMap id).map
        (Fronteira418.readSymbol M.tm M.inputAlphabet.invFun (releitura M)) =
      l.map M.inputAlphabet.invFun := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [List.flatMap_cons, List.filterMap_append, List.map_append, ih]
    simp [celulas, Fronteira418.readSymbol]

/-- Duas células por símbolo. -/
theorem celulas_length (M : MaquinaDaRodada codigo passo) (l : List Γ) :
    (l.flatMap (celulas M)).length = 2 * l.length := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    have h1 : (celulas M x).length = 2 := rfl
    rw [List.flatMap_cons, List.length_append, ih, h1, List.length_cons]
    omega

/-- O pacote de `s` tem `|codigo s|` marcas. -/
theorem ticks_do_pacote [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (s : σ) :
    Fronteira418.ticks M.tm (pacote M s) = (codigo s).length :=
  ticks_celulas M (codigo s)

/-- Os dados do pacote de `s` são `codigo s` no alfabeto de entrada de `M`. -/
theorem dados_do_pacote [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (s : σ) :
    ((pacote M s).filterMap id).map
        (Fronteira418.readSymbol M.tm M.inputAlphabet.invFun (releitura M)) =
      (codigo s).map M.inputAlphabet.invFun :=
  dados_celulas M (codigo s)

/-- `|pacote M s| = 2 · |codigo s|`. -/
theorem pacote_length (M : MaquinaDaRodada codigo passo) (s : σ) :
    (pacote M s).length = 2 * (codigo s).length :=
  celulas_length M (codigo s)

/-- Polinômio do laço inteiro em `|pacote M s|`: a carga, `2X + 2`, e `(limite M)((c + 1) · X)`. -/
noncomputable def tempoInteiro (M : MaquinaDaRodada codigo passo) (c : ℕ) : Polynomial ℕ :=
  Polynomial.X + Polynomial.X + 1 + 1 +
    (limite M).comp (Polynomial.C (c + 1) * Polynomial.X)

/-- Da configuração inicial com `pacote M s`, o controlador para com `codigo (passo^[|codigo s| + 1] s)`
na saída em no máximo `(tempoInteiro M c)(|pacote M s|)` passos, quando a codificação cresce no máximo
`c` por iteração. -/
noncomputable def laco_inteiro_run [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) (s : σ) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (Turing.initList (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (pacote M s))
      (some (Turing.haltList
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (List.map M.outputAlphabet.invFun (codigo (passo^[(codigo s).length + 1] s)))))
      ((tempoInteiro M c).eval (pacote M s).length) := by
  have hp := Fronteira418.preparedOutputs M.tm sep M.inputAlphabet.invFun (releitura M)
    (pacote M s)
  rw [ticks_do_pacote M s, dados_do_pacote M s] at hp
  have hl := laco_run M sep (codigo s).length s
  have chain := StateTransition.EvalsToInTime.trans _ _ _ _ _ _ hp hl
  refine { chain with steps_le_m := le_trans chain.steps_le_m ?_ }
  have hr := relogio_le_limite M c hc (codigo s).length s (le_refl _)
  have hlen : (pacote M s).length = 2 * (codigo s).length := pacote_length M s
  have hm : (limite M).eval ((c + 1) * (codigo s).length) ≤
      (limite M).eval ((c + 1) * (2 * (codigo s).length)) :=
    Turing.TM2Comp.Polynomial.eval_mono_nat (Nat.mul_le_mul_left _ (by omega))
  simp only [tempoInteiro, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C,
    Polynomial.eval_X, Polynomial.eval_one, Polynomial.eval_comp]
  rw [hlen]
  omega

/-- O alfabeto de entrada do controlador é o do pacote. -/
theorem pacote_map_refl [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ)
    (l : List (Option (Sum Γ (M.tm.Γ M.tm.k₁)))) :
    List.map (Equiv.refl
      ((Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).Γ
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).k₀)).invFun l = l := by
  exact List.map_id l

/-- O laço inteiro é TM2 de tempo polinomial: `pacote M s ↦ codigo (passo^[|codigo s| + 1] s)`. -/
noncomputable def laco_computaEmTempoPolinomial [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) :
    Turing.TM2ComputableInPolyTime (pacote M) codigo
      (fun s => passo^[(codigo s).length + 1] s) where
  tm := Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)
  inputAlphabet := Equiv.refl
    ((Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).Γ
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).k₀)
  outputAlphabet := M.outputAlphabet
  time := tempoInteiro M c
  outputsFun s := by
    erw [pacote_map_refl M sep (pacote M s)]
    exact laco_inteiro_run M sep c hc s

/-- Dada a máquina da iteração, com a codificação crescendo no máximo `c` por iteração,
`s ↦ passo^[|codigo s| + 1] s` é TM2 de tempo polinomial com `codigo` na entrada e na saída. -/
theorem iterado_computaEmTempoPolinomial [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    (sep : Γ) (c : ℕ) (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) :
    Nonempty (Turing.TM2ComputableInPolyTime codigo codigo
      (fun s => passo^[(codigo s).length + 1] s)) := by
  haveI : Fintype (M.tm.Γ M.tm.k₁) := Fintype.ofEquiv Γ M.outputAlphabet.symm
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (empacotador M)
    (laco_computaEmTempoPolinomial M sep c hc)
  exact ⟨C⟩

end LacoInteiro

end TGLExt.ARealimentacaoDaRodada
