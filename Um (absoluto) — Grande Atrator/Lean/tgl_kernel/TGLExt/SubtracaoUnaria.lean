import TGLExt.OLacoDoPomboDadoOPasso

set_option autoImplicit false

/-!
# Subtração unária comum

Antes de `sep`, ticks são acumulados em `work₁`; depois dele, cada tick consome
um tick guardado, ou é emitido quando o trabalho já está vazio.  Símbolos não
pertencentes aos blocos unários são ignorados, tornando a função total.
-/

namespace TGLExt.SubtracaoUnaria

open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open CLRS.Chapter34.Turing.PolyBuilder

/-- Fase posterior ao separador, com trabalho e saída explícitos. -/
def subtraiDepois (trabalho saida : List Simbolo) : List Simbolo → List Simbolo
  | [] => saida
  | a :: rest =>
      if a = Simbolo.tick then
        match trabalho with
        | [] => subtraiDepois [] (Simbolo.tick :: saida) rest
        | _ :: trabalho => subtraiDepois trabalho saida rest
      else subtraiDepois trabalho saida rest

/-- Fase anterior ao separador: ticks são guardados; os demais símbolos, exceto
`sep`, são ignorados. -/
def subtraiAntes (trabalho saida : List Simbolo) : List Simbolo → List Simbolo
  | [] => saida
  | a :: rest =>
      if a = Simbolo.sep then subtraiDepois trabalho saida rest
      else if a = Simbolo.tick then subtraiAntes (Simbolo.tick :: trabalho) saida rest
      else subtraiAntes trabalho saida rest

/-- Função total exposta pela máquina comum. -/
def subtraiUnaria (entrada : List Simbolo) : List Simbolo :=
  subtraiAntes [] [] entrada

/-- Controle finito da subtração. -/
inductive SubtraiLabel : Type
  | antes | guarda | depois | consome | emiteTick | limpa | fim
  deriving DecidableEq, Fintype

/-- A saída nasce diretamente em sua forma final: todos os seus dados são ticks. -/
def subtraiProgram : Program Simbolo Simbolo where
  Label := SubtraiLabel
  main := .antes
  op
    | .antes => .popInput .limpa fun s =>
        if s = Simbolo.sep then .depois
        else if s = Simbolo.tick then .guarda else .antes
    | .guarda => .pushWork₁ .tick .antes
    | .depois => .popInput .limpa fun s =>
        if s = Simbolo.tick then .consome else .depois
    | .consome => .popWork₁ .emiteTick (fun _ => .depois)
    | .emiteTick => .pushOutput .tick .depois
    | .limpa => .popWork₁ .fim (fun _ => .limpa)
    | .fim => .halt

/-- Configuração com uma única fita auxiliar. -/
def subtraiCfg (rotulo : SubtraiLabel) (entrada saida trabalho : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg subtraiProgram :=
  { initialCfg subtraiProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida
    work₁ := trabalho }

private theorem subtrai_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Limpeza do trabalho antes de `halt`. -/
private theorem subtrai_limpa_eval (trabalho saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[trabalho.length + 1]
      (some (subtraiCfg .limpa [] saida trabalho buffer)) =
      some (subtraiCfg .fim [] saida [] none) := by
  induction trabalho generalizing buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [List.length_cons, show trabalho.length + 1 + 1 =
        (trabalho.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step subtraiProgram))^[1]
          (some (subtraiCfg .limpa [] saida (a :: trabalho) buffer)) =
          some (subtraiCfg .limpa [] saida trabalho (some a)) := by rfl
      exact subtrai_compor (flip Option.bind (step subtraiProgram)) h1 (ih (some a))

/-- Limpeza e parada em um único bloco de `|trabalho|+2` passos. -/
private theorem subtrai_limpa_halt_eval (trabalho saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[trabalho.length + 2]
      (some (subtraiCfg .limpa [] saida trabalho buffer)) =
      some (haltCfg subtraiProgram saida) := by
  have hL := subtrai_limpa_eval trabalho saida buffer
  have hZ : (flip Option.bind (step subtraiProgram))^[1]
      (some (subtraiCfg .fim [] saida [] none)) =
      some (haltCfg subtraiProgram saida) := by rfl
  have h := subtrai_compor (flip Option.bind (step subtraiProgram)) hL hZ
  have hclock : 1 + (trabalho.length + 1) = trabalho.length + 2 := by omega
  rw [hclock] at h
  exact h

/-- Passos exatos da fase posterior. -/
def depoisSteps (trabalho : List Simbolo) : List Simbolo → ℕ
  | [] => trabalho.length + 3
  | a :: rest =>
      if a = Simbolo.tick then
        match trabalho with
        | [] => depoisSteps [] rest + 3
        | _ :: trabalho => depoisSteps trabalho rest + 2
      else depoisSteps trabalho rest + 1

/-- Execução da fase posterior em qualquer palavra. -/
private theorem subtraiDepois_eval (trabalho entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[depoisSteps trabalho entrada]
      (some (subtraiCfg .depois entrada saida trabalho buffer)) =
      some (haltCfg subtraiProgram (subtraiDepois trabalho saida entrada)) := by
  induction entrada generalizing trabalho saida buffer with
  | nil =>
      have h1 : (flip Option.bind (step subtraiProgram))^[1]
          (some (subtraiCfg .depois [] saida trabalho buffer)) =
          some (subtraiCfg .limpa [] saida trabalho none) := by rfl
      have hL := subtrai_limpa_halt_eval trabalho saida none
      have h := subtrai_compor (flip Option.bind (step subtraiProgram)) h1 hL
      have hclock : trabalho.length + 2 + 1 = trabalho.length + 3 := by omega
      rw [hclock] at h
      exact h
  | cons a rest ih =>
      by_cases ht : a = Simbolo.tick
      · subst a
        cases trabalho with
        | nil =>
            have h3 : (flip Option.bind (step subtraiProgram))^[3]
                (some (subtraiCfg .depois (Simbolo.tick :: rest) saida [] buffer)) =
                some (subtraiCfg .depois rest (Simbolo.tick :: saida) [] none) := by rfl
            exact subtrai_compor (flip Option.bind (step subtraiProgram))
              h3 (ih [] (Simbolo.tick :: saida) none)
        | cons b trabalho =>
            have h2 : (flip Option.bind (step subtraiProgram))^[2]
                (some (subtraiCfg .depois (Simbolo.tick :: rest) saida
                  (b :: trabalho) buffer)) =
                some (subtraiCfg .depois rest saida trabalho (some b)) := by rfl
            exact subtrai_compor (flip Option.bind (step subtraiProgram))
              h2 (ih trabalho saida (some b))
      · have h1 : (flip Option.bind (step subtraiProgram))^[1]
            (some (subtraiCfg .depois (a :: rest) saida trabalho buffer)) =
            some (subtraiCfg .depois rest saida trabalho (some a)) := by
          simp [subtraiCfg, subtraiProgram, initialCfg, step, stepOp, flip, ht]
        simpa [depoisSteps, subtraiDepois, ht] using
          subtrai_compor (flip Option.bind (step subtraiProgram))
            h1 (ih trabalho saida (some a))

/-- Passos exatos da fase anterior. -/
def antesSteps (trabalho : List Simbolo) : List Simbolo → ℕ
  | [] => trabalho.length + 3
  | a :: rest =>
      if a = Simbolo.sep then depoisSteps trabalho rest + 1
      else if a = Simbolo.tick then antesSteps (Simbolo.tick :: trabalho) rest + 2
      else antesSteps trabalho rest + 1

/-- Execução da fase anterior em qualquer palavra. -/
private theorem subtraiAntes_eval (trabalho entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[antesSteps trabalho entrada]
      (some (subtraiCfg .antes entrada saida trabalho buffer)) =
      some (haltCfg subtraiProgram (subtraiAntes trabalho saida entrada)) := by
  induction entrada generalizing trabalho saida buffer with
  | nil =>
      have h1 : (flip Option.bind (step subtraiProgram))^[1]
          (some (subtraiCfg .antes [] saida trabalho buffer)) =
          some (subtraiCfg .limpa [] saida trabalho none) := by rfl
      have hL := subtrai_limpa_halt_eval trabalho saida none
      have h := subtrai_compor (flip Option.bind (step subtraiProgram)) h1 hL
      have hclock : trabalho.length + 2 + 1 = trabalho.length + 3 := by omega
      rw [hclock] at h
      exact h
  | cons a rest ih =>
      by_cases hs : a = Simbolo.sep
      · subst a
        have h1 : (flip Option.bind (step subtraiProgram))^[1]
            (some (subtraiCfg .antes (Simbolo.sep :: rest) saida trabalho buffer)) =
            some (subtraiCfg .depois rest saida trabalho (some Simbolo.sep)) := by rfl
        exact subtrai_compor (flip Option.bind (step subtraiProgram))
          h1 (subtraiDepois_eval trabalho rest saida (some Simbolo.sep))
      · by_cases ht : a = Simbolo.tick
        · subst a
          have h2 : (flip Option.bind (step subtraiProgram))^[2]
              (some (subtraiCfg .antes (Simbolo.tick :: rest) saida trabalho buffer)) =
              some (subtraiCfg .antes rest saida (Simbolo.tick :: trabalho)
                (some Simbolo.tick)) := by rfl
          exact subtrai_compor (flip Option.bind (step subtraiProgram))
            h2 (ih (Simbolo.tick :: trabalho) saida (some Simbolo.tick))
        · have h1 : (flip Option.bind (step subtraiProgram))^[1]
              (some (subtraiCfg .antes (a :: rest) saida trabalho buffer)) =
              some (subtraiCfg .antes rest saida trabalho (some a)) := by
            simp [subtraiCfg, subtraiProgram, initialCfg, step, stepOp, flip, hs, ht]
          simpa [antesSteps, subtraiAntes, hs, ht] using
            subtrai_compor (flip Option.bind (step subtraiProgram))
              h1 (ih trabalho saida (some a))

/-- Relógio da função total, com trabalho inicial vazio. -/
def subtraiUnariaSteps (entrada : List Simbolo) : ℕ := antesSteps [] entrada

/-- Execução completa com entrada, trabalho e buffer limpos na parada. -/
def subtraiUnaria_run (entrada : List Simbolo) :
    EvalsToInTime (step subtraiProgram)
      (initialCfg subtraiProgram entrada)
      (some (haltCfg subtraiProgram (subtraiUnaria entrada)))
      (subtraiUnariaSteps entrada) := by
  exact ⟨⟨subtraiUnariaSteps entrada, subtraiAntes_eval [] entrada [] none⟩, le_rfl⟩

/-- Cota linear da fase posterior. -/
theorem depoisSteps_le (trabalho entrada : List Simbolo) :
    depoisSteps trabalho entrada ≤ 3 * entrada.length + trabalho.length + 3 := by
  induction entrada generalizing trabalho with
  | nil => simp [depoisSteps]
  | cons a rest ih =>
      by_cases ht : a = Simbolo.tick
      · subst a
        cases trabalho with
        | nil =>
            have h := ih []
            simp [depoisSteps, List.length_nil, List.length_cons]
            omega
        | cons b trabalho =>
            have h := ih trabalho
            simp [depoisSteps, List.length_cons]
            omega
      · have h := ih trabalho
        simp [depoisSteps, ht, List.length_cons]
        omega

/-- Cota linear da fase anterior, cobrindo também o crescimento do trabalho. -/
theorem antesSteps_le (trabalho entrada : List Simbolo) :
    antesSteps trabalho entrada ≤ 3 * entrada.length + trabalho.length + 3 := by
  induction entrada generalizing trabalho with
  | nil => simp [antesSteps]
  | cons a rest ih =>
      by_cases hs : a = Simbolo.sep
      · subst a
        have h := depoisSteps_le trabalho rest
        simp [antesSteps, List.length_cons]
        omega
      · by_cases ht : a = Simbolo.tick
        · subst a
          have h := ih (Simbolo.tick :: trabalho)
          simp [antesSteps, List.length_cons] at h ⊢
          omega
        · have h := ih trabalho
          simp [antesSteps, hs, ht, List.length_cons]
          omega

/-- Cota pública `3N+3`. -/
theorem subtraiUnariaSteps_le (entrada : List Simbolo) :
    subtraiUnariaSteps entrada ≤ 3 * entrada.length + 3 := by
  simpa [subtraiUnariaSteps] using antesSteps_le [] entrada

/-- Uma repetição seguida de um tick adicional é a repetição sucessora. -/
private theorem replicate_tick_add_one (n : ℕ) (rest : List Simbolo) :
    List.replicate n Simbolo.tick ++ Simbolo.tick :: rest =
      List.replicate (n + 1) Simbolo.tick ++ rest := by
  induction n generalizing rest with
  | zero => rfl
  | succ n ih =>
      simp only [List.replicate_succ, List.cons_append]
      exact congrArg (List.cons Simbolo.tick) (ih rest)

/-- A fase posterior sobre blocos canônicos produz `n-m` ticks. -/
theorem subtraiDepois_replicate (m n : ℕ) (saida : List Simbolo) :
    subtraiDepois (List.replicate m Simbolo.tick) saida
      (List.replicate n Simbolo.tick) =
      List.replicate (n - m) Simbolo.tick ++ saida := by
  induction n generalizing m saida with
  | zero => simp [subtraiDepois]
  | succ n ih =>
      cases m with
      | zero =>
          simp [List.replicate_zero, List.replicate_succ, subtraiDepois]
          have h0 : subtraiDepois [] (Simbolo.tick :: saida)
              (List.replicate n Simbolo.tick) =
              List.replicate n Simbolo.tick ++ Simbolo.tick :: saida := by
            simpa only [List.replicate_zero, Nat.sub_zero] using ih 0 (Simbolo.tick :: saida)
          rw [h0]
          exact replicate_tick_add_one n saida
      | succ m =>
          simpa [List.replicate_succ, subtraiDepois] using ih m saida

/-- A fase anterior carrega exatamente os `m` ticks antes de chamar a segunda. -/
theorem subtraiAntes_replicate (m n : ℕ) (trabalho saida : List Simbolo) :
    subtraiAntes trabalho saida
      (List.replicate m Simbolo.tick ++ Simbolo.sep :: List.replicate n Simbolo.tick) =
      subtraiDepois (List.replicate m Simbolo.tick ++ trabalho) saida
        (List.replicate n Simbolo.tick) := by
  induction m generalizing trabalho with
  | zero => rfl
  | succ m ih =>
      have h := ih (Simbolo.tick :: trabalho)
      rw [replicate_tick_add_one] at h
      simpa [List.replicate_succ, List.cons_append, subtraiAntes] using h

/-- Especificação canônica exata: `tick^m,sep,tick^n ↦ tick^(n-m)`. -/
theorem subtraiUnaria_canonica (m n : ℕ) :
    subtraiUnaria (List.replicate m Simbolo.tick ++ [Simbolo.sep] ++
      List.replicate n Simbolo.tick) =
      List.replicate (n - m) Simbolo.tick := by
  unfold subtraiUnaria
  rw [List.append_assoc]
  simp only [List.cons_append, List.nil_append]
  rw [subtraiAntes_replicate]
  simp only [List.append_nil]
  rw [subtraiDepois_replicate]
  exact List.append_nil _

/-- Máquina comum de subtração unária, com relógio polinomial `3N+3`. -/
noncomputable def subtraiUnaria_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id subtraiUnaria := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 3
  refine
    { tm := compile subtraiProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro entrada
  have h := compile_evalsToInTime subtraiProgram (subtraiUnaria_run entrada)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile subtraiProgram)
      entrada (some (subtraiUnaria entrada)) (subtraiUnariaSteps entrada) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using subtraiUnariaSteps_le entrada

end TGLExt.SubtracaoUnaria
