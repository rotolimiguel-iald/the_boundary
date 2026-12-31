import Mathlib.Computability.TuringMachine.Computable
import Mathlib.Tactic

set_option autoImplicit false

/-!
# Máquina de procura em registros codificados

A consulta é preservada por um par de pilhas. Cada tentativa copia a consulta para
o cursor e para a reserva, carrega um registro e compara as duas sequências. Em caso
de diferença, a reserva restaura a consulta e o índice é incrementado.
-/

noncomputable section

namespace TGLExt.TM2ProcuraCodigos

/-- Símbolo externo: payload, fim de registro ou separador consulta/tabela. -/
inductive Simbolo (Γ : Type) where
  | dado (a : Γ) | fimRegistro | separador
  deriving DecidableEq, Fintype, Inhabited

/-- Pilhas da máquina. -/
inductive Fita where
  | entrada | consulta | reserva | cursor | candidato | saida | indice
  deriving DecidableEq, Fintype, Inhabited

/-- Alfabeto de cada pilha. -/
abbrev Alfabeto (Γ : Type) : Fita → Type
  | .entrada | .consulta | .reserva | .cursor | .candidato | .indice => Simbolo Γ
  | .saida => Bool

/-- Memória finita para os dois valores de uma comparação. -/
structure Memoria (Γ : Type) where
  esquerda : Option (Simbolo Γ)
  direita : Option (Simbolo Γ)

private def memoriaEquiv {Γ : Type} :
    (Option (Simbolo Γ) × Option (Simbolo Γ)) ≃ Memoria Γ where
  toFun m := ⟨m.1, m.2⟩
  invFun m := (m.esquerda, m.direita)
  left_inv m := by cases m; rfl
  right_inv m := by cases m; rfl

noncomputable instance {Γ : Type} [Fintype Γ] : Fintype (Memoria Γ) :=
  Fintype.ofEquiv (Option (Simbolo Γ) × Option (Simbolo Γ)) memoriaEquiv

instance {Γ : Type} : Inhabited (Memoria Γ) := ⟨⟨none, none⟩⟩

/-- Fases da máquina de procura. -/
inductive Rotulo where
  | inicio | separador | novaLinha
  | copiaCursor | carregaCandidato
  | comparaCursor | comparaCandidato
  | limpaCursor | limpaCandidato | restauraConsulta | incrementa
  | limpaEntradaEncontrado | limpaReservaEncontrado
  | emiteIndice | emitePresente
  | limpaConsultaAusente | limpaIndiceAusente | respondeAusente
  | fim
  deriving DecidableEq, Fintype, Inhabited

/-- Programa direto da procura. -/
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Rotulo → Turing.TM2.Stmt (Alfabeto Γ) Rotulo (Memoria Γ)
  | .inicio =>
      .pop .entrada (fun v x => { v with esquerda := x }) <|
        .branch (fun v => match v.esquerda with | some (.dado _) => true | _ => false)
          (.push .consulta (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .inicio)
          (.goto fun v => match v.esquerda with
            | some .fimRegistro => .separador
            | _ => .limpaConsultaAusente)
  | .separador =>
      .pop .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda = some .separador then .novaLinha else .limpaConsultaAusente
  | .novaLinha =>
      .peek .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .copiaCursor else .limpaConsultaAusente
  | .copiaCursor =>
      .pop .consulta (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .cursor (fun v => v.esquerda.getD .fimRegistro) <|
            .push .reserva (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .copiaCursor)
          (.goto fun _ => .carregaCandidato)
  | .carregaCandidato =>
      .pop .entrada (fun v x => { v with esquerda := x }) <|
        .branch (fun v => match v.esquerda with | some (.dado _) => true | _ => false)
          (.push .candidato (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .carregaCandidato)
          (.goto fun v => match v.esquerda with
            | some .fimRegistro => .comparaCursor
            | _ => .limpaConsultaAusente)
  | .comparaCursor =>
      .pop .cursor (fun v x => { v with esquerda := x }) <| .goto fun _ => .comparaCandidato
  | .comparaCandidato =>
      .pop .candidato (fun v x => { v with direita := x }) <| .goto fun v =>
        match v.esquerda, v.direita with
        | none, none => .limpaEntradaEncontrado
        | some a, some b => if a = b then .comparaCursor else .limpaCursor
        | _, _ => .limpaCursor
  | .limpaCursor =>
      .pop .cursor (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaCursor else .limpaCandidato
  | .limpaCandidato =>
      .pop .candidato (fun v x => { v with direita := x }) <| .goto fun v =>
        if v.direita.isSome then .limpaCandidato else .restauraConsulta
  | .restauraConsulta =>
      .pop .reserva (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .consulta (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .restauraConsulta)
          (.goto fun _ => .incrementa)
  | .incrementa => .push .indice (fun _ => .fimRegistro) <| .goto fun _ => .novaLinha
  | .limpaEntradaEncontrado =>
      .pop .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaEntradaEncontrado else .limpaReservaEncontrado
  | .limpaReservaEncontrado =>
      .pop .reserva (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaReservaEncontrado else .emiteIndice
  | .emiteIndice =>
      .pop .indice (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .saida (fun _ => false) <| .goto fun _ => .emiteIndice)
          (.goto fun _ => .emitePresente)
  | .emitePresente => .push .saida (fun _ => true) <| .goto fun _ => .fim
  | .limpaConsultaAusente =>
      .pop .consulta (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaConsultaAusente else .limpaIndiceAusente
  | .limpaIndiceAusente =>
      .pop .indice (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaIndiceAusente else .respondeAusente
  | .respondeAusente => .push .saida (fun _ => false) <| .goto fun _ => .fim
  | .fim => .load (fun _ => ⟨none, none⟩) .halt

/-- A TM2 finita associada ao programa. -/
noncomputable abbrev maquina (Γ : Type) [Fintype Γ] [DecidableEq Γ] : Turing.FinTM2 where
  K := Fita
  k₀ := .entrada
  k₁ := .saida
  Γ := Alfabeto Γ
  Λ := Rotulo
  main := .inicio
  σ := Memoria Γ
  initialState := ⟨none, none⟩
  m := programa Γ

/-- Atribuição das listas às pilhas, sem esconder nenhum estado auxiliar. -/
noncomputable def pilhas {Γ : Type} (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool) (indice : List (Simbolo Γ)) : ∀ k, List (Alfabeto Γ k)
  | .entrada => entrada
  | .consulta => consulta
  | .reserva => reserva
  | .cursor => cursor
  | .candidato => candidato
  | .saida => saida
  | .indice => indice

/-- Configuração nomeada usada nas provas de fase. -/
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo) (memoria : Memoria Γ)
    (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool := []) (indice : List (Simbolo Γ) := []) : (maquina Γ).Cfg :=
  ⟨some rotulo, memoria, pilhas entrada consulta reserva cursor candidato saida indice⟩

private theorem update_mesma {K : Type} [DecidableEq K] {A : K → Type}
    (S : ∀ k, A k) (k : K) : Function.update S k (S k) = S := by
  funext j
  by_cases h : j = k
  · subst j; simp [Function.update]
  · simp [Function.update, h]

private theorem copiaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (consulta reserva cursor : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .copiaCursor memoria entrada (a :: consulta) reserva cursor candidato saida indice)) =
    some (cfg .copiaCursor { memoria with esquerda := some a } entrada consulta
      (a :: reserva) (a :: cursor) candidato saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Copiar a consulta consome a pilha original e produz duas cópias invertidas. -/
private theorem copiaCursor_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta reserva cursor : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + 1]
      (some (cfg .copiaCursor memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .carregaCandidato { memoria with esquerda := none } entrada []
      (consulta.reverse ++ reserva) (consulta.reverse ++ cursor) candidato saida indice) := by
  induction consulta generalizing memoria reserva cursor with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a consulta ih =>
      rw [show (a :: consulta).length + 1 = (consulta.length + 1) + 1 by simp,
        Function.iterate_succ_apply, copiaCursor_cons]
      simpa [List.reverse_cons, List.append_assoc] using
        ih (a :: reserva) (a :: cursor) { memoria with esquerda := some a }

private theorem restauraConsulta_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (reserva consulta : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada cursor candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .restauraConsulta memoria entrada consulta (a :: reserva) cursor candidato saida indice)) =
    some (cfg .restauraConsulta { memoria with esquerda := some a } entrada
      (a :: consulta) reserva cursor candidato saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- A reserva devolve a consulta à sua orientação original, sem perdê-la. -/
private theorem restauraConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (reserva consulta : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada cursor candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[reserva.length + 1]
      (some (cfg .restauraConsulta memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .incrementa { memoria with esquerda := none } entrada
      (reserva.reverse ++ consulta) [] cursor candidato saida indice) := by
  induction reserva generalizing memoria consulta with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a reserva ih =>
      rw [show (a :: reserva).length + 1 = (reserva.length + 1) + 1 by simp,
        Function.iterate_succ_apply, restauraConsulta_cons]
      simpa [List.reverse_cons, List.append_assoc] using
        ih (a :: consulta) { memoria with esquerda := some a }

/-- Payload de um registro, antes do terminador. -/
def codigoLinha {Γ : Type} (linha : List Γ) : List (Simbolo Γ) := linha.map .dado

private theorem carregaCandidato_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Γ) (linha : List Γ) (resto consulta reserva cursor candidato : List (Simbolo Γ))
    (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .carregaCandidato memoria (.dado a :: (codigoLinha linha ++ .fimRegistro :: resto))
        consulta reserva cursor candidato saida indice)) =
    some (cfg .carregaCandidato { memoria with esquerda := some (.dado a) }
      (codigoLinha linha ++ .fimRegistro :: resto) consulta reserva cursor
      (.dado a :: candidato) saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Carregar um registro conserva o resto da tabela e inverte apenas o registro. -/
private theorem carregaCandidato_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linha : List Γ) (resto consulta reserva cursor candidato : List (Simbolo Γ))
    (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[linha.length + 1]
      (some (cfg .carregaCandidato memoria (codigoLinha linha ++ .fimRegistro :: resto)
        consulta reserva cursor candidato saida indice)) =
    some (cfg .comparaCursor { memoria with esquerda := some .fimRegistro } resto
      consulta reserva cursor ((codigoLinha linha).reverse ++ candidato) saida indice) := by
  induction linha generalizing memoria candidato with
  | nil =>
      simp [maquina, programa, cfg, pilhas, codigoLinha, Turing.FinTM2.step,
        Turing.TM2.step, Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a linha ih =>
      rw [show (a :: linha).length + 1 = (linha.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (maquina Γ).step)^[linha.length + 1]
        ((flip Option.bind (maquina Γ).step) (some (cfg .carregaCandidato memoria
          (.dado a :: (codigoLinha linha ++ .fimRegistro :: resto)) consulta reserva
          cursor candidato saida indice))) = _
      rw [carregaCandidato_cons]
      simpa [codigoLinha, List.reverse_cons, List.append_assoc] using
        ih (.dado a :: candidato) { memoria with esquerda := some (.dado a) }

private theorem comparaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCursor memoria entrada consulta reserva (a :: xs) ys saida indice)) =
    some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
      reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem comparaCandidato_cons_igual {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs (a :: ys) saida indice)) =
    some (cfg .comparaCursor { memoria with esquerda := some a, direita := some a }
      entrada consulta reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- A comparação de duas sequências idênticas alcança a fase de presença. -/
private theorem compara_iguais_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[2 * xs.length + 2]
      (some (cfg .comparaCursor memoria entrada consulta reserva xs xs saida indice)) =
    some (cfg .limpaEntradaEncontrado ⟨none, none⟩ entrada consulta reserva [] [] saida indice) := by
  induction xs generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip, Option.bind]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a xs ih =>
      rw [show 2 * (a :: xs).length + 2 = (2 * xs.length + 2) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply,
        comparaCursor_cons, comparaCandidato_cons_igual]
      exact ih { memoria with esquerda := some a, direita := some a }

private theorem comparaCursor_nil {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCursor memoria entrada consulta reserva [] ys saida indice)) =
    some (cfg .comparaCandidato { memoria with esquerda := none } entrada consulta
      reserva [] ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem comparaCandidato_nil_divergente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs [] saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a, direita := none }
      entrada consulta reserva xs [] saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem comparaCandidato_cons_divergente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a b : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ) (hab : a ≠ b)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs (b :: ys) saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a, direita := some b }
      entrada consulta reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip, hab]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Se as sequências diferem, a comparação alcança a limpeza na primeira diferença. -/
private theorem compara_diferentes_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ))
    (hdif : xs ≠ ys) :
    ∃ n xr yr m,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .comparaCursor memoria entrada consulta reserva xs ys saida indice)) =
      some (cfg .limpaCursor m entrada consulta reserva xr yr saida indice) ∧
      n ≤ 2 * Nat.min xs.length ys.length + 2 ∧
      xr.length ≤ xs.length ∧ yr.length ≤ ys.length := by
  induction xs generalizing ys memoria with
  | nil =>
      cases ys with
      | nil => exact (hdif rfl).elim
      | cons b ys =>
          refine ⟨2, [], ys, ⟨none, some b⟩, ?_, by simp, by simp, by simp⟩
          rw [show 2 = 1 + 1 by omega, Function.iterate_succ_apply,
            comparaCursor_nil, Function.iterate_succ_apply]
          simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
            Turing.TM2.stepAux, flip, Option.bind]
          congr 2
          funext k
          cases k <;> simp [Function.update, pilhas]
  | cons a xs ih =>
      cases ys with
      | nil =>
          refine ⟨2, xs, [], ⟨some a, none⟩, ?_, by simp, by simp, by simp⟩
          rw [show 2 = 1 + 1 by omega, Function.iterate_succ_apply,
            comparaCursor_cons, Function.iterate_succ_apply,
            comparaCandidato_nil_divergente]
          rfl
      | cons b ys =>
          by_cases hab : a = b
          · subst b
            have htail : xs ≠ ys := fun h => hdif (congrArg (List.cons a) h)
            obtain ⟨n, xr, yr, m, hrun, hb, hxr, hyr⟩ :=
              ih (ys := ys) (memoria := { memoria with esquerda := some a, direita := some a }) htail
            refine ⟨n + 2, xr, yr, m, ?_, ?_, ?_, ?_⟩
            · rw [show n + 2 = n + 1 + 1 by omega, Function.iterate_succ_apply,
                Function.iterate_succ_apply, comparaCursor_cons, comparaCandidato_cons_igual]
              exact hrun
            · simp only [List.length_cons]
              change n + 2 ≤ 2 * Nat.min (Nat.succ xs.length) (Nat.succ ys.length) + 2
              have hmin : Nat.min (Nat.succ xs.length) (Nat.succ ys.length) =
                  Nat.succ (Nat.min xs.length ys.length) := Nat.succ_min_succ _ _
              rw [hmin]
              omega
            · simp only [List.length_cons]
              omega
            · simp only [List.length_cons]
              omega
          · refine ⟨2, xs, ys, ⟨some a, some b⟩, ?_, by simp, by simp, by simp⟩
            rw [show 2 = 1 + 1 by omega, Function.iterate_succ_apply,
              comparaCursor_cons, Function.iterate_succ_apply,
              comparaCandidato_cons_divergente _ _ _ _ _ hab]
            rfl

private theorem limpaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .limpaCursor memoria entrada consulta reserva (a :: xs) ys saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a } entrada consulta
      reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem limpaCursor_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[xs.length + 1]
      (some (cfg .limpaCursor memoria entrada consulta reserva xs ys saida indice)) =
    some (cfg .limpaCandidato { memoria with esquerda := none } entrada consulta
      reserva [] ys saida indice) := by
  induction xs generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a xs ih =>
      rw [show (a :: xs).length + 1 = (xs.length + 1) + 1 by simp,
        Function.iterate_succ_apply, limpaCursor_cons]
      exact ih { memoria with esquerda := some a }

private theorem limpaCandidato_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (b : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .limpaCandidato memoria entrada consulta reserva xs (b :: ys) saida indice)) =
    some (cfg .limpaCandidato { memoria with direita := some b } entrada consulta
      reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem limpaCandidato_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[ys.length + 1]
      (some (cfg .limpaCandidato memoria entrada consulta reserva xs ys saida indice)) =
    some (cfg .restauraConsulta { memoria with direita := none } entrada consulta
      reserva xs [] saida indice) := by
  induction ys generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons b ys ih =>
      rw [show (b :: ys).length + 1 = (ys.length + 1) + 1 by simp,
        Function.iterate_succ_apply, limpaCandidato_cons]
      exact ih { memoria with direita := some b }

/-- O incremento acrescenta uma única marca unária e devolve a máquina à próxima linha. -/
private theorem incrementa_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .incrementa memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .novaLinha memoria entrada consulta reserva cursor candidato saida
      (.fimRegistro :: indice)) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem umaIteracao {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa using h

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- O payload preserva a igualdade dos registros originais. -/
theorem codigoLinha_injective {Γ : Type} : Function.Injective (@codigoLinha Γ) := by
  intro xs ys h
  induction xs generalizing ys with
  | nil => cases ys <;> simp [codigoLinha] at h ⊢
  | cons a xs ih =>
      cases ys with
      | nil => simp [codigoLinha] at h
      | cons b ys =>
          simp only [codigoLinha, List.map_cons, List.cons.injEq, Simbolo.dado.injEq] at h
          have hab : a = b := h.1
          have htail : xs = ys := ih h.2
          subst b
          subst ys
          rfl

private theorem novaLinha_nao_vazia {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada consulta reserva cursor candidato : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) (h : entrada ≠ []) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .novaLinha memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .copiaCursor { memoria with esquerda := entrada.head? } entrada consulta
      reserva cursor candidato saida indice) := by
  cases entrada with
  | nil => exact (h rfl).elim
  | cons a resto =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      rfl

/-- Uma linha diferente é consumida e a máquina volta à próxima linha com o índice acrescido. -/
private theorem tentativa_diferente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q linha : List Γ) (hdif : q ≠ linha) (resto : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .novaLinha memoria (codigoLinha linha ++ .fimRegistro :: resto)
          (codigoLinha q) [] [] [] saida indice)) =
      some (cfg .novaLinha ⟨none, none⟩ resto (codigoLinha q) [] [] [] saida
        (.fimRegistro :: indice)) ∧
      n ≤ 3 * q.length + 4 * linha.length + 9 := by
  have hcode : codigoLinha q ≠ codigoLinha linha := fun h => hdif (codigoLinha_injective h)
  have hrev : (codigoLinha q).reverse ≠ (codigoLinha linha).reverse := by
    intro h
    apply hcode
    have hr := congrArg List.reverse h
    simpa using hr
  have hne : codigoLinha linha ++ .fimRegistro :: resto ≠ [] := by simp
  have h0 := novaLinha_nao_vazia
    (entrada := codigoLinha linha ++ .fimRegistro :: resto) (consulta := codigoLinha q)
    (reserva := []) (cursor := []) (candidato := []) (memoria := memoria)
    (saida := saida) (indice := indice) hne
  have h1 := copiaCursor_eval (consulta := codigoLinha q) (reserva := []) (cursor := [])
    (memoria := { memoria with esquerda := (codigoLinha linha ++ .fimRegistro :: resto).head? })
    (entrada := codigoLinha linha ++ .fimRegistro :: resto) (candidato := [])
    (saida := saida) (indice := indice)
  have h2 := carregaCandidato_eval (linha := linha) (resto := resto) (consulta := [])
    (reserva := (codigoLinha q).reverse) (cursor := (codigoLinha q).reverse) (candidato := [])
    (memoria := { memoria with esquerda := none }) (saida := saida) (indice := indice)
  obtain ⟨n, xr, yr, m, h3, hb, hxr, hyr⟩ := compara_diferentes_eval
    (xs := (codigoLinha q).reverse) (ys := (codigoLinha linha).reverse)
    (memoria := { memoria with esquerda := some .fimRegistro }) (entrada := resto)
    (consulta := []) (reserva := (codigoLinha q).reverse) (saida := saida) (indice := indice) hrev
  have h4 := limpaCursor_eval (xs := xr) (ys := yr) (memoria := m) (entrada := resto)
    (consulta := []) (reserva := (codigoLinha q).reverse) (saida := saida) (indice := indice)
  have h5 := limpaCandidato_eval (xs := []) (ys := yr)
    (memoria := { m with esquerda := none }) (entrada := resto) (consulta := [])
    (reserva := (codigoLinha q).reverse) (saida := saida) (indice := indice)
  have h6 := restauraConsulta_eval (reserva := (codigoLinha q).reverse) (consulta := [])
    (memoria := ⟨none, none⟩) (entrada := resto) (cursor := []) (candidato := [])
    (saida := saida) (indice := indice)
  have h7 := incrementa_eval (memoria := ⟨none, none⟩) (entrada := resto)
    (consulta := (codigoLinha q).reverse.reverse ++ []) (reserva := []) (cursor := [])
    (candidato := []) (saida := saida) (indice := indice)
  have h1c := h1
  simp only [List.append_nil] at h1c
  have h2c := h2
  simp only [List.append_nil] at h2c
  have h01 := compor (flip Option.bind (maquina Γ).step)
    (umaIteracao (flip Option.bind (maquina Γ).step) h0) h1c
  have h02 := compor (flip Option.bind (maquina Γ).step) h01 h2c
  have h03 := compor (flip Option.bind (maquina Γ).step) h02 h3
  have h04 := compor (flip Option.bind (maquina Γ).step) h03 h4
  have h05 := compor (flip Option.bind (maquina Γ).step) h04 h5
  have h06 := compor (flip Option.bind (maquina Γ).step) h05 h6
  have h07 := compor (flip Option.bind (maquina Γ).step) h06
    (umaIteracao (flip Option.bind (maquina Γ).step) h7)
  refine ⟨1 + ((codigoLinha q).reverse.length + 1 +
    (yr.length + 1 + (xr.length + 1 +
      (n + (linha.length + 1 + ((codigoLinha q).length + 1 + 1)))))), ?_, ?_⟩
  · simpa using h07
  · simp only [List.length_reverse, codigoLinha, List.length_map] at hb hxr hyr
    simp only [List.length_reverse, codigoLinha, List.length_map]
    have hbq : n ≤ 2 * q.length + 2 := le_trans hb
      (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Nat.min_le_left _ _)) 2)
    have hbl : n ≤ 2 * linha.length + 2 := le_trans hb
      (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Nat.min_le_right _ _)) 2)
    omega

private theorem limpaEntradaEncontrado_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada reserva : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[entrada.length + 1]
      (some (cfg .limpaEntradaEncontrado memoria entrada [] reserva [] [] saida indice)) =
    some (cfg .limpaReservaEncontrado { memoria with esquerda := none } [] [] reserva [] [] saida indice) := by
  induction entrada generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaEntradaEncontrado memoria (a :: entrada) [] reserva [] [] saida indice)) =
        some (cfg .limpaEntradaEncontrado { memoria with esquerda := some a } entrada [] reserva [] [] saida indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem limpaReservaEncontrado_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (reserva : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[reserva.length + 1]
      (some (cfg .limpaReservaEncontrado memoria [] [] reserva [] [] saida indice)) =
    some (cfg .emiteIndice { memoria with esquerda := none } [] [] [] [] [] saida indice) := by
  induction reserva generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a reserva ih =>
      rw [show (a :: reserva).length + 1 = (reserva.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaReservaEncontrado memoria [] [] (a :: reserva) [] [] saida indice)) =
        some (cfg .limpaReservaEncontrado { memoria with esquerda := some a } [] [] reserva [] [] saida indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem emiteIndice_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step)^[indice.length + 1]
      (some (cfg .emiteIndice memoria [] [] [] [] [] saida indice)) =
    some (cfg .emitePresente { memoria with esquerda := none } [] [] [] [] []
      (List.replicate indice.length false ++ saida) []) := by
  induction indice generalizing memoria saida with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a indice ih =>
      rw [show (a :: indice).length + 1 = (indice.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .emiteIndice memoria [] [] [] [] [] saida (a :: indice))) =
        some (cfg .emiteIndice { memoria with esquerda := some a } [] [] [] [] []
          (false :: saida) indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      simpa [List.replicate_add, List.append_assoc] using
        ih { memoria with esquerda := some a } (false :: saida)

private theorem emitePresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .emitePresente memoria [] [] [] [] []
        (List.replicate indice.length false ++ saida) [])) =
    some (cfg .fim memoria [] [] [] [] []
      (true :: (List.replicate indice.length false ++ saida)) []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem fim_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step) (some (cfg .fim memoria [] [] [] [] [] saida [])) =
    some (Turing.haltList (maquina Γ) saida) := by
  simp [maquina, programa, cfg, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, Turing.haltList, flip]
  congr 2
  funext k
  cases k <;> simp [pilhas]

/-- Presença: limpa tudo e produz `true` seguido de um zero por marca do índice. -/
private theorem finalizaPresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (resto reserva indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[resto.length + reserva.length + indice.length + 5]
      (some (cfg .limpaEntradaEncontrado ⟨none, none⟩ resto [] reserva [] [] [] indice)) =
    some (Turing.haltList (maquina Γ) (true :: List.replicate indice.length false)) := by
  have h1 := limpaEntradaEncontrado_eval (entrada := resto) (reserva := reserva)
    (memoria := ⟨none, none⟩) (saida := []) (indice := indice)
  have h2 := limpaReservaEncontrado_eval (reserva := reserva)
    (memoria := ⟨none, none⟩) (saida := []) (indice := indice)
  have h3 := emiteIndice_eval (indice := indice) (memoria := ⟨none, none⟩) (saida := [])
  have h4 := emitePresente_eval (indice := indice) (memoria := ⟨none, none⟩) (saida := [])
  have h5 := fim_eval (Γ := Γ) (memoria := ⟨none, none⟩)
    (saida := true :: (List.replicate indice.length false ++ []))
  have h12 := compor (flip Option.bind (maquina Γ).step) h1 h2
  have h13 := compor (flip Option.bind (maquina Γ).step) h12 h3
  have h14 := compor (flip Option.bind (maquina Γ).step) h13
    (umaIteracao (flip Option.bind (maquina Γ).step) h4)
  have h15 := compor (flip Option.bind (maquina Γ).step) h14
    (umaIteracao (flip Option.bind (maquina Γ).step) h5)
  have htempo : 1 + (1 + (indice.length + 1 +
      ((reserva.length + 1) + (resto.length + 1)))) =
      resto.length + reserva.length + indice.length + 5 := by omega
  rw [← htempo]
  simpa using h15

private theorem novaLinha_vazia {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta : List (Simbolo Γ)) (memoria : Memoria Γ) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .novaLinha memoria [] consulta [] [] [] [] indice)) =
    some (cfg .limpaConsultaAusente { memoria with esquerda := none } [] consulta [] [] [] [] indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  rfl

private theorem limpaConsultaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta : List (Simbolo Γ)) (memoria : Memoria Γ) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + 1]
      (some (cfg .limpaConsultaAusente memoria [] consulta [] [] [] [] indice)) =
    some (cfg .limpaIndiceAusente { memoria with esquerda := none } [] [] [] [] [] [] indice) := by
  induction consulta generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a consulta ih =>
      rw [show (a :: consulta).length + 1 = (consulta.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaConsultaAusente memoria [] (a :: consulta) [] [] [] [] indice)) =
        some (cfg .limpaConsultaAusente { memoria with esquerda := some a } [] consulta [] [] [] [] indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem limpaIndiceAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[indice.length + 1]
      (some (cfg .limpaIndiceAusente memoria [] [] [] [] [] [] indice)) =
    some (cfg .respondeAusente { memoria with esquerda := none } [] [] [] [] [] [] []) := by
  induction indice generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a indice ih =>
      rw [show (a :: indice).length + 1 = (indice.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaIndiceAusente memoria [] [] [] [] [] [] (a :: indice))) =
        some (cfg .limpaIndiceAusente { memoria with esquerda := some a } [] [] [] [] [] [] indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem respondeAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .respondeAusente memoria [] [] [] [] [] [] [])) =
    some (cfg .fim memoria [] [] [] [] [] [false] []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Ausência: a tabela vazia termina em `[false]`, sem reter consulta ou índice. -/
private theorem finalizaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta indice : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + indice.length + 5]
      (some (cfg .novaLinha memoria [] consulta [] [] [] [] indice)) =
    some (Turing.haltList (maquina Γ) [false]) := by
  have h0 := novaLinha_vazia (consulta := consulta) (memoria := memoria) (indice := indice)
  have h1 := limpaConsultaAusente_eval (consulta := consulta)
    (memoria := { memoria with esquerda := none }) (indice := indice)
  have h2 := limpaIndiceAusente_eval (indice := indice) (memoria := ⟨none, memoria.direita⟩)
  have h3 := respondeAusente_eval (Γ := Γ) (memoria := ⟨none, memoria.direita⟩)
  have h4 := fim_eval (Γ := Γ) (memoria := ⟨none, memoria.direita⟩) (saida := [false])
  have h01 := compor (flip Option.bind (maquina Γ).step)
    (umaIteracao (flip Option.bind (maquina Γ).step) h0) h1
  have h02 := compor (flip Option.bind (maquina Γ).step) h01 h2
  have h03 := compor (flip Option.bind (maquina Γ).step) h02
    (umaIteracao (flip Option.bind (maquina Γ).step) h3)
  have h04 := compor (flip Option.bind (maquina Γ).step) h03
    (umaIteracao (flip Option.bind (maquina Γ).step) h4)
  have htempo : 1 + (1 + (indice.length + 1 + ((consulta.length + 1) + 1))) =
      consulta.length + indice.length + 5 := by omega
  rw [← htempo]
  simpa using h04

private theorem compor_com_cota {α : Type} (F : Option α → Option α) {n m b : ℕ}
    {x y z : Option α} (hxy : F^[n] x = y) (hyz : F^[m] y = z) (hb : m + n ≤ b) :
    ∃ k, F^[k] x = z ∧ k ≤ b :=
  ⟨m + n, compor F hxy hyz, hb⟩

/-- Especificação funcional da primeira ocorrência. -/
def primeiroIndice {Γ : Type} [DecidableEq Γ] (q : List Γ) : List (List Γ) → Option ℕ
  | [] => none
  | a :: as => if a = q then some 0 else (primeiroIndice q as).map fun i => i + 1

/-- Registros consecutivos da tabela. -/
def codigoTabela {Γ : Type} (linhas : List (List Γ)) : List (Simbolo Γ) :=
  linhas.flatMap fun linha => codigoLinha linha ++ [.fimRegistro]

/-- Resposta da procura: ausência ou índice em unário após `true`. -/
def codigoResposta : Option ℕ → List Bool
  | none => [false]
  | some i => true :: List.replicate i false

/-- Medida que não cresce quando uma linha divergente é substituída pela cauda e offset+1. -/
def medidaBusca {Γ : Type} (q : List Γ) (offset : ℕ) (linhas : List (List Γ)) : ℕ :=
  q.length + offset + (codigoTabela linhas).length + linhas.length + 1

private theorem map_sucessor_offset (r : Option ℕ) (offset : ℕ) :
    (r.map fun i => i + 1).map (fun i => i + offset) =
      r.map fun i => i + (offset + 1) := by
  cases r <;> simp [Nat.add_comm, Nat.add_left_comm]

/-- A máquina calcula a primeira ocorrência com qualquer offset inicial, em tempo quadrático. -/
private theorem buscaDesde_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) (offset : ℕ) (memoria : Memoria Γ) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .novaLinha memoria (codigoTabela linhas) (codigoLinha q) [] [] [] []
          (List.replicate offset .fimRegistro))) =
      some (Turing.haltList (maquina Γ)
        (codigoResposta ((primeiroIndice q linhas).map fun i => i + offset))) ∧
      n ≤ 100 * (medidaBusca q offset linhas) ^ 2 := by
  induction linhas generalizing offset memoria with
  | nil =>
      refine ⟨q.length + offset + 5, ?_, ?_⟩
      · simpa [codigoTabela, codigoResposta, primeiroIndice, codigoLinha] using
          finalizaAusente_eval (consulta := codigoLinha q)
            (indice := List.replicate offset .fimRegistro) (memoria := memoria)
      · simp [medidaBusca, codigoTabela, codigoLinha]
        nlinarith
  | cons linha linhas ih =>
      by_cases heq : linha = q
      · subst linha
        have hne : codigoLinha q ++ .fimRegistro :: codigoTabela linhas ≠ [] := by simp
        have h0 := novaLinha_nao_vazia
          (entrada := codigoLinha q ++ .fimRegistro :: codigoTabela linhas)
          (consulta := codigoLinha q) (reserva := []) (cursor := []) (candidato := [])
          (memoria := memoria) (saida := [])
          (indice := List.replicate offset .fimRegistro) hne
        have h1 := copiaCursor_eval (consulta := codigoLinha q) (reserva := []) (cursor := [])
          (memoria := { memoria with esquerda :=
            (codigoLinha q ++ .fimRegistro :: codigoTabela linhas).head? })
          (entrada := codigoLinha q ++ .fimRegistro :: codigoTabela linhas)
          (candidato := []) (saida := []) (indice := List.replicate offset .fimRegistro)
        have h2 := carregaCandidato_eval (linha := q) (resto := codigoTabela linhas)
          (consulta := []) (reserva := (codigoLinha q).reverse)
          (cursor := (codigoLinha q).reverse) (candidato := [])
          (memoria := { memoria with esquerda := none }) (saida := [])
          (indice := List.replicate offset .fimRegistro)
        have h3 := compara_iguais_eval (xs := (codigoLinha q).reverse)
          (memoria := { memoria with esquerda := some .fimRegistro })
          (entrada := codigoTabela linhas) (consulta := [])
          (reserva := (codigoLinha q).reverse) (saida := [])
          (indice := List.replicate offset .fimRegistro)
        have h4 := finalizaPresente_eval (resto := codigoTabela linhas)
          (reserva := (codigoLinha q).reverse) (indice := List.replicate offset .fimRegistro)
        have h1c := h1
        simp only [List.append_nil] at h1c
        have h2c := h2
        simp only [List.append_nil] at h2c
        have h01 := compor (flip Option.bind (maquina Γ).step)
          (umaIteracao (flip Option.bind (maquina Γ).step) h0) h1c
        have h02 := compor (flip Option.bind (maquina Γ).step) h01 h2c
        have h03 := compor (flip Option.bind (maquina Γ).step) h02 h3
        have hAll := compor_com_cota (flip Option.bind (maquina Γ).step) h03 h4
          (b := 100 * (medidaBusca q offset (q :: linhas)) ^ 2) (by
            simp [medidaBusca, codigoTabela, codigoLinha]
            set s := (List.map List.length linhas).sum + linhas.length
            let M := q.length + offset + (q.length + (s + 1)) + (linhas.length + 1) + 1
            have hM : 1 ≤ M := by dsimp [M]; omega
            have hN : s + q.length + offset + 5 +
                (2 * q.length + 2 + (q.length + 1 + (q.length + 1 + 1))) ≤ 10 * M := by
              dsimp [M]
              omega
            have hsquare : M ≤ M ^ 2 := by nlinarith
            change s + q.length + offset + 5 +
              (2 * q.length + 2 + (q.length + 1 + (q.length + 1 + 1))) ≤ 100 * M ^ 2
            omega)
        simpa [codigoTabela, primeiroIndice, codigoResposta] using hAll
      · obtain ⟨n1, h1, hb1⟩ := tentativa_diferente_eval q linha (fun h => heq h.symm)
          (resto := codigoTabela linhas) (memoria := memoria) (saida := [])
          (indice := List.replicate offset .fimRegistro)
        obtain ⟨n2, h2, hb2⟩ := ih (offset + 1) ⟨none, none⟩
        simp only [List.replicate_succ] at h2
        have hAll := compor_com_cota (flip Option.bind (maquina Γ).step) h1 h2
          (b := 100 * (medidaBusca q offset (linha :: linhas)) ^ 2) (by
            have hmeq : medidaBusca q offset (linha :: linhas) =
                medidaBusca q (offset + 1) linhas + linha.length + 1 := by
              simp [medidaBusca, codigoTabela, codigoLinha]
              omega
            have hq : q.length ≤ medidaBusca q (offset + 1) linhas := by
              simp [medidaBusca]
              omega
            have hm : 1 ≤ medidaBusca q (offset + 1) linhas := by
              simp [medidaBusca]
            nlinarith)
        rw [← map_sucessor_offset (primeiroIndice q linhas) offset] at hAll
        simpa [codigoTabela, primeiroIndice, heq] using hAll

/-- Entrada completa: consulta invertida, seu fim, separador e registros da tabela. -/
def entradaBusca {Γ : Type} (q : List Γ) (linhas : List (List Γ)) : List (Simbolo Γ) :=
  codigoLinha q.reverse ++ .fimRegistro :: .separador :: codigoTabela linhas

private theorem inicio_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Γ) (q : List Γ) (resto acumulada : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .inicio memoria (.dado a :: (codigoLinha q ++ .fimRegistro :: resto))
        acumulada [] [] [] [] [])) =
    some (cfg .inicio { memoria with esquerda := some (.dado a) }
      (codigoLinha q ++ .fimRegistro :: resto) (.dado a :: acumulada) [] [] [] [] []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem inicio_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto acumulada : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[q.length + 1]
      (some (cfg .inicio memoria (codigoLinha q ++ .fimRegistro :: resto)
        acumulada [] [] [] [] [])) =
    some (cfg .separador { memoria with esquerda := some .fimRegistro } resto
      ((codigoLinha q).reverse ++ acumulada) [] [] [] [] []) := by
  induction q generalizing memoria acumulada with
  | nil =>
      simp [maquina, programa, cfg, pilhas, codigoLinha, Turing.FinTM2.step,
        Turing.TM2.step, Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a q ih =>
      rw [show (a :: q).length + 1 = (q.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      simp only [codigoLinha, List.map_cons]
      change (flip Option.bind (maquina Γ).step)^[q.length + 1]
        ((flip Option.bind (maquina Γ).step) (some (cfg .inicio memoria
          (.dado a :: (codigoLinha q ++ .fimRegistro :: resto)) acumulada [] [] []))) = _
      rw [inicio_cons]
      have h := ih (acumulada := .dado a :: acumulada)
        (memoria := { memoria with esquerda := some (.dado a) })
      -- a pilha acumula os símbolos na ordem inversa da leitura
      simpa [codigoLinha, List.reverse_cons, List.append_assoc] using h

private theorem separador_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela consulta : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .separador memoria (.separador :: tabela) consulta [] [] [] [] [])) =
    some (cfg .novaLinha { memoria with esquerda := some .separador } tabela
      consulta [] [] [] [] []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem init_cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (entrada : List (Simbolo Γ)) :
    some (Turing.initList (maquina Γ) entrada) =
      some (cfg .inicio ⟨none, none⟩ entrada [] [] [] [] [] []) := by
  simp only [Turing.initList, cfg, maquina]
  congr 2
  funext k
  cases k <;> simp [pilhas]

private theorem codigoTabela_length_ge {Γ : Type} (linhas : List (List Γ)) :
    linhas.length ≤ (codigoTabela linhas).length := by
  induction linhas with
  | nil => rfl
  | cons linha linhas ih =>
      simp [codigoTabela, codigoLinha]
      omega

/-- Da entrada inicial à resposta, com offset zero e polinômio no tamanho da entrada. -/
private theorem buscaCompleta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (Turing.initList (maquina Γ) (entradaBusca q linhas))) =
      some (Turing.haltList (maquina Γ) (codigoResposta (primeiroIndice q linhas))) ∧
      n ≤ 500 * ((entradaBusca q linhas).length + 1) ^ 2 := by
  obtain ⟨n, hn, hb⟩ := buscaDesde_eval q linhas 0 ⟨some .separador, none⟩
  have h1 := inicio_eval (q := q.reverse)
    (resto := .separador :: codigoTabela linhas) (acumulada := []) (memoria := ⟨none, none⟩)
  have h2 := separador_eval (tabela := codigoTabela linhas)
    (consulta := (codigoLinha q.reverse).reverse) (memoria := ⟨some .fimRegistro, none⟩)
  have h1c := h1
  simp only [List.append_nil] at h1c
  have h2c := h2
  have hrev : (codigoLinha q.reverse).reverse = codigoLinha q := by
    simp [codigoLinha]
  rw [hrev] at h1c h2c
  have h12 := compor (flip Option.bind (maquina Γ).step) h1c
    (umaIteracao (flip Option.bind (maquina Γ).step) h2c)
  have hAll := compor (flip Option.bind (maquina Γ).step) h12 hn
  refine ⟨n + (1 + (q.reverse.length + 1)), ?_, ?_⟩
  · rw [init_cfg]
    simpa [entradaBusca, primeiroIndice, codigoResposta, codigoLinha] using hAll
  · have hlinhas := codigoTabela_length_ge linhas
    simp only [entradaBusca, List.length_append, List.length_cons, codigoLinha,
      List.length_map, List.length_reverse] at ⊢
    simp only [medidaBusca, Nat.add_zero] at hb
    let A := q.length + (codigoTabela linhas).length + linhas.length + 1
    let B := q.length + (codigoTabela linhas).length + 3
    change n ≤ 100 * A ^ 2 at hb
    have hAB : A ≤ 2 * B := by dsimp [A, B]; omega
    have hB : 1 ≤ B := by dsimp [B]; omega
    have hp := Nat.pow_le_pow_left hAB 2
    have hp' : A ^ 2 ≤ 4 * B ^ 2 := by nlinarith [hp]
    have hqB : q.length + 2 ≤ 2 * B := by dsimp [B]; omega
    have hB2 : 2 * B ≤ 2 * B ^ 2 := by nlinarith
    change n + (1 + (q.length + 1)) ≤ 500 * B ^ 2
    omega

/-- A procura estrutural genérica é computável em tempo polinomial por esta FinTM2. -/
noncomputable def primeiroIndice_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime
      (fun p : List Γ × List (List Γ) => entradaBusca p.1 p.2)
      codigoResposta (fun p : List Γ × List (List Γ) => primeiroIndice p.1 p.2) where
  tm := maquina Γ
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl Bool
  time := 500 * (Polynomial.X + 1) ^ 2
  outputsFun
    | (q, linhas) => by
        let h := buscaCompleta_eval q linhas
        let n := Classical.choose h
        have hn := (Classical.choose_spec h).1
        have hb := (Classical.choose_spec h).2
        simp only [maquina, Equiv.refl]
        simp only [List.map_id]
        refine ⟨⟨n, hn⟩, ?_⟩
        simpa [n, Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_X,
          Polynomial.eval_pow] using hb

#print axioms TGLExt.TM2ProcuraCodigos.copiaCursor_eval
#print axioms TGLExt.TM2ProcuraCodigos.restauraConsulta_eval
#print axioms TGLExt.TM2ProcuraCodigos.carregaCandidato_eval
#print axioms TGLExt.TM2ProcuraCodigos.compara_iguais_eval
#print axioms TGLExt.TM2ProcuraCodigos.compara_diferentes_eval
#print axioms TGLExt.TM2ProcuraCodigos.limpaCursor_eval
#print axioms TGLExt.TM2ProcuraCodigos.limpaCandidato_eval
#print axioms TGLExt.TM2ProcuraCodigos.incrementa_eval
#print axioms TGLExt.TM2ProcuraCodigos.tentativa_diferente_eval
#print axioms TGLExt.TM2ProcuraCodigos.finalizaPresente_eval
#print axioms TGLExt.TM2ProcuraCodigos.finalizaAusente_eval
#print axioms TGLExt.TM2ProcuraCodigos.buscaDesde_eval
#print axioms TGLExt.TM2ProcuraCodigos.buscaCompleta_eval
#print axioms TGLExt.TM2ProcuraCodigos.primeiroIndice_computaEmTempoPolinomial

end TGLExt.TM2ProcuraCodigos
