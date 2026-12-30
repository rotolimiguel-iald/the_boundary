import TGLExt.HornDadasAsPassadas

set_option autoImplicit false
set_option synthInstance.maxSize 1000

/-!
# A passada da marca da unidade

A primeira palavra carrega a unidade no primeiro contador. Cada lado é lido com seu sinal no
controle: os ticks são emitidos e descontados da unidade, enquanto o segundo contador guarda a
parte descontada. O excesso de ticks fica no controle. O teste final do primeiro contador distingue
igualdade, déficit e excesso; a cópia no segundo contador restaura então a unidade. Um positivo
igual à unidade marca a cláusula inteira. Como as emissões acrescentam à esquerda, a varredura
produz diretamente as cláusulas e os lados na ordem reversa.

Prova-se `marca_run`: de `fitaDaMarca (o, f)`, a máquina para com `formulaMarcada (o, f)` na
saída em no máximo `7 · |fitaDaMarca (o, f)| + 4` passos; daí
`a_passada_da_marca : PassadaDaMarca`.
-/

namespace TGLExt.APassadaDaMarca

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas

/-- A cabeça de um literal ainda não marcado. -/
private def cabecaOriginal (sinal : Bool) : Simbolo :=
  if sinal then Simbolo.litT else Simbolo.litF

/-- A cabeça depois da comparação: igualdade negativa vira `zero`; positiva igual conserva `litT`. -/
private def cabecaDepois (restante : ℕ) (passou sinal : Bool) : Simbolo :=
  if passou then cabecaOriginal sinal
  else if restante = 0 then
    if sinal then Simbolo.litT else Simbolo.zero
  else cabecaOriginal sinal

/-- O bit de queda da cláusula recebe um positivo exatamente igual à unidade. -/
private def caiDepois (restante : ℕ) (passou cai sinal : Bool) : Bool :=
  if passou then cai else if restante = 0 then cai || sinal else cai

/-- O terminador emitido a partir do bit de queda da cláusula. -/
private def fimComBit (cai : Bool) : Simbolo :=
  if cai then Simbolo.um else Simbolo.fimC

/-- Controle da carga, da comparação unária e da emissão reversa. -/
inductive MarcaLabel : Type
  | carga | incrementaCarga | sepSemUnidade
  | inicio (semUnidade cai : Bool)
  | retoma (semUnidade cai : Bool) (proximo : Simbolo)
  | ticks (semUnidade cai sinal passou : Bool)
  | emiteTick (semUnidade cai sinal passou : Bool)
  | desconta (semUnidade cai sinal passou : Bool)
  | incrementaCopia (semUnidade cai sinal passou : Bool)
  | fimTicks (semUnidade cai sinal passou : Bool) (proximo : Simbolo)
  | repoeTeste (semUnidade cai sinal : Bool) (proximo : Simbolo)
  | cabecaZero (semUnidade cai sinal passou : Bool) (proximo : Simbolo)
  | cabecaNaoZero (semUnidade cai sinal : Bool) (proximo : Simbolo)
  | restaura (semUnidade cai : Bool) (proximo : Simbolo)
  | incrementaRestaura (semUnidade cai : Bool) (proximo : Simbolo)
  | fimClausula (semUnidade cai : Bool)
  | empurraFimF | empurraSep | drena | limpaC1 | limpaC2 | fim
  deriving DecidableEq, Fintype

/-- O símbolo já consumido na fronteira de um lado determina a fase seguinte. -/
private def despacha (semUnidade cai : Bool) : Simbolo → MarcaLabel
  | .litT => .ticks semUnidade cai true semUnidade
  | .litF => .ticks semUnidade cai false semUnidade
  | .fimC => .fimClausula semUnidade cai
  | .fimF => .empurraFimF
  | _ => .inicio semUnidade cai

/-- Programa com dois contadores e sem fitas de trabalho. -/
def marcaProgram : Program Simbolo Simbolo where
  Label := MarcaLabel
  main := .carga
  op
    | .carga => .popInput .empurraFimF fun
        | .tick => .incrementaCarga
        | .um => .sepSemUnidade
        | .sep => .inicio false false
        | _ => .sepSemUnidade
    | .incrementaCarga => .inc₁ .carga
    | .sepSemUnidade => .popInput (.inicio true false) (fun _ => .inicio true false)
    | .inicio semUnidade cai => .popInput .empurraFimF (fun s => .retoma semUnidade cai s)
    | .retoma semUnidade cai proximo => .jump (despacha semUnidade cai proximo)
    | .ticks semUnidade cai sinal passou =>
        .popInput (.fimTicks semUnidade cai sinal passou Simbolo.fimF) fun s =>
          if s = Simbolo.tick then .emiteTick semUnidade cai sinal passou
          else .fimTicks semUnidade cai sinal passou s
    | .emiteTick semUnidade cai sinal passou =>
        .pushOutput .tick (.desconta semUnidade cai sinal passou)
    | .desconta semUnidade cai sinal passou =>
        .dec₁ (.ticks semUnidade cai sinal true)
          (.incrementaCopia semUnidade cai sinal passou)
    | .incrementaCopia semUnidade cai sinal passou =>
        .inc₂ (.ticks semUnidade cai sinal passou)
    | .fimTicks semUnidade cai sinal passou proximo =>
        .dec₁ (.cabecaZero semUnidade cai sinal passou proximo)
          (.repoeTeste semUnidade cai sinal proximo)
    | .repoeTeste semUnidade cai sinal proximo =>
        .inc₁ (.cabecaNaoZero semUnidade cai sinal proximo)
    | .cabecaZero semUnidade cai sinal passou proximo =>
        .pushOutput (cabecaDepois 0 passou sinal)
          (.restaura semUnidade (caiDepois 0 passou cai sinal) proximo)
    | .cabecaNaoZero semUnidade cai sinal proximo =>
        .pushOutput (cabecaOriginal sinal) (.restaura semUnidade cai proximo)
    | .restaura semUnidade cai proximo =>
        .dec₂ (.retoma semUnidade cai proximo)
          (.incrementaRestaura semUnidade cai proximo)
    | .incrementaRestaura semUnidade cai proximo =>
        .inc₁ (.restaura semUnidade cai proximo)
    | .fimClausula semUnidade cai =>
        .pushOutput (fimComBit cai) (.inicio semUnidade false)
    | .empurraFimF => .pushOutput .fimF .empurraSep
    | .empurraSep => .pushOutput .sep .drena
    | .drena => .popInput .limpaC1 (fun _ => .drena)
    | .limpaC1 => .dec₁ .limpaC2 .limpaC1
    | .limpaC2 => .dec₂ .fim .limpaC2
    | .fim => .halt

/-- Configuração com os dois contadores, o buffer, o teste e a saída explícitos. -/
def marcaCfg (rotulo : MarcaLabel) (entrada saida : List Simbolo)
    (contador₁ contador₂ : List Unit) (buffer : Option Simbolo := none)
    (teste : Bool := false) : BuilderCfg marcaProgram :=
  { initialCfg marcaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contador₁
    counter₂ := contador₂ }

private theorem marca_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private def marca_evals {c d : BuilderCfg marcaProgram} {n : ℕ}
    (h : (flip Option.bind (step marcaProgram))^[n] (some c) = some d) :
    EvalsToInTime (step marcaProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩

private theorem replicate_mais_um {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := by
  simp [List.replicate_succ', List.append_assoc]

private theorem sub_add_min (i j : ℕ) : i - j + min i j = i := by
  rcases le_total i j with h | h
  · rw [min_eq_left h]
    omega
  · rw [min_eq_right h]
    omega

private theorem codificaLiteral_abre (j : ℕ) (b : Bool) :
    codificaLiteral (j, b) = cabecaOriginal b :: List.replicate j Simbolo.tick := by
  cases b <;> rfl

private theorem codificaClausula_abre (j : ℕ) (b : Bool) (C : List (ℕ × Bool)) :
    codificaClausula ((j, b) :: C) = cabecaOriginal b ::
      (List.replicate j Simbolo.tick ++ C.flatMap codificaLiteral ++ [Simbolo.fimC]) := by
  simp [codificaClausula, codificaLiteral_abre, List.append_assoc]

private theorem comprimento_codificaLiteral (j : ℕ) (b : Bool) :
    (codificaLiteral (j, b)).length = j + 1 := by
  cases b <;> simp [codificaLiteral]

private theorem comprimento_codificaClausula_cons (j : ℕ) (b : Bool)
    (C : List (ℕ × Bool)) :
    (codificaClausula ((j, b) :: C)).length =
      j + 1 + (C.flatMap codificaLiteral).length + 1 := by
  simp [codificaClausula, List.length_append, comprimento_codificaLiteral, Nat.add_assoc]

private theorem cabecaOriginal_naoTick (b : Bool) :
    cabecaOriginal b ≠ Simbolo.tick := by
  cases b <;> simp [cabecaOriginal]

private theorem cabecaDepois_none (j : ℕ) (b : Bool) :
    cabecaDepois (0 - j) (true || decide (0 < j)) b = cabecaMarcada none (j, b) := by
  simp [cabecaDepois, cabecaMarcada, caiOLado, cabecaOriginal]

private theorem caiDepois_none (cai : Bool) (j : ℕ) (b : Bool) :
    caiDepois (0 - j) (true || decide (0 < j)) cai b =
      (cai || caiAClausula none [(j, b)]) := by
  simp [caiDepois, caiAClausula]

private theorem cabecaDepois_some (i j : ℕ) (b : Bool) :
    cabecaDepois (i - j) (false || decide (i < j)) b = cabecaMarcada (some i) (j, b) := by
  by_cases hij : i < j
  · have hne : j ≠ i := by omega
    cases b <;>
      simp [cabecaDepois, cabecaMarcada, caiOLado, cabecaOriginal, hij, hne]
  · have hji : j ≤ i := by omega
    by_cases heq : i = j
    · subst j
      cases b <;> simp [cabecaDepois, cabecaMarcada, caiOLado]
    · have hr : i - j ≠ 0 := by omega
      have hne : j ≠ i := by omega
      cases b <;>
        simp [cabecaDepois, cabecaMarcada, caiOLado, cabecaOriginal, hij, hr, hne]

private theorem caiDepois_some (cai : Bool) (i j : ℕ) (b : Bool) :
    caiDepois (i - j) (false || decide (i < j)) cai b =
      (cai || caiAClausula (some i) [(j, b)]) := by
  by_cases hij : i < j
  · have hne : i ≠ j := by omega
    cases b <;> simp [caiDepois, caiAClausula, hij, hne]
  · have hji : j ≤ i := by omega
    by_cases heq : i = j
    · subst j
      cases b <;> simp [caiDepois, caiAClausula]
    · have hr : i - j ≠ 0 := by omega
      have hne : i ≠ j := by omega
      cases b <;> simp [caiDepois, caiAClausula, hij, hr, hne]

private theorem caiAClausula_cons (o : Option ℕ) (p : ℕ × Bool)
    (C : List (ℕ × Bool)) :
    caiAClausula o (p :: C) = (caiAClausula o [p] || caiAClausula o C) := by
  cases o with
  | none => rfl
  | some i =>
      rcases p with ⟨j, b⟩
      by_cases hC : (i, true) ∈ C <;>
        cases b <;> simp [caiAClausula, List.mem_cons, hC]

/-- A carga de ticks termina no separador e conserva qualquer prefixo já contado. -/
private theorem marca_carga_ticks_eval (i : ℕ) (rest saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo) :
    (flip Option.bind (step marcaProgram))^[2 * i + 1]
      (some (marcaCfg .carga (List.replicate i Simbolo.tick ++ Simbolo.sep :: rest)
        saida contador [] buffer)) =
      some (marcaCfg (.inicio false false) rest saida
        (List.replicate i () ++ contador) [] (some Simbolo.sep)) := by
  induction i generalizing contador buffer with
  | zero => rfl
  | succ i ih =>
      have h2 : (flip Option.bind (step marcaProgram))^[2]
          (some (marcaCfg .carga
            (List.replicate (i + 1) Simbolo.tick ++ Simbolo.sep :: rest)
            saida contador [] buffer)) =
          some (marcaCfg .carga (List.replicate i Simbolo.tick ++ Simbolo.sep :: rest)
            saida (() :: contador) [] (some Simbolo.tick)) := by
        simp only [List.replicate_succ, List.cons_append]
        rfl
      have h := marca_compor (flip Option.bind (step marcaProgram)) h2
        (ih (() :: contador) (some Simbolo.tick))
      have hclock : (2 * i + 1) + 2 = 2 * (i + 1) + 1 := by omega
      rw [hclock] at h
      rw [replicate_mais_um] at h
      exact h

/-- A carga da palavra da unidade tem cota linear e deixa o segundo contador vazio. -/
private def marca_carga_run (o : Option ℕ) (rest : List Simbolo) :
    EvalsToInTime (step marcaProgram)
      (initialCfg marcaProgram (palavraDaUnidade o ++ Simbolo.sep :: rest))
      (some (marcaCfg (.inicio o.isNone false) rest []
        (List.replicate (o.getD 0) ()) [] (some Simbolo.sep)))
      (2 * (palavraDaUnidade o).length + 1) := by
  cases o with
  | none =>
      exact ⟨⟨2, by rfl⟩, by simp [palavraDaUnidade]⟩
  | some i =>
      have h := marca_carga_ticks_eval i rest [] [] none
      simp only [List.append_nil] at h
      exact ⟨⟨2 * i + 1,
        by simpa [palavraDaUnidade, marcaCfg, initialCfg, marcaProgram] using h⟩,
        by simp [palavraDaUnidade]⟩

/-- Cada tick é emitido e descontado; a cópia guarda exatamente a parte não excedente. -/
private def marca_ticks_run (semUnidade cai sinal passou : Bool) (j r c : ℕ)
    (proximo : Simbolo) (rest saida : List Simbolo) (buffer : Option Simbolo)
    (teste : Bool) (hprox : proximo ≠ Simbolo.tick) :
    Σ testeFinal : Bool, EvalsToInTime (step marcaProgram)
      (marcaCfg (.ticks semUnidade cai sinal passou)
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate r ()) (List.replicate c ()) buffer teste)
      (some (marcaCfg
        (.fimTicks semUnidade cai sinal (passou || decide (r < j)) proximo)
        rest (List.replicate j Simbolo.tick ++ saida)
        (List.replicate (r - j) ()) (List.replicate (c + min r j) ())
        (some proximo) testeFinal))
      (4 * j + 1) := by
  induction j generalizing r c saida buffer passou teste with
  | zero =>
      refine ⟨teste, ?_⟩
      exact ⟨⟨1, by simp [marcaCfg, marcaProgram, initialCfg, step, stepOp, flip, hprox]⟩,
        le_rfl⟩
  | succ j ih =>
      cases r with
      | zero =>
          have h3 : (flip Option.bind (step marcaProgram))^[3]
              (some (marcaCfg (.ticks semUnidade cai sinal passou)
                (List.replicate (j + 1) Simbolo.tick ++ proximo :: rest) saida
                [] (List.replicate c ()) buffer teste)) =
              some (marcaCfg (.ticks semUnidade cai sinal true)
                (List.replicate j Simbolo.tick ++ proximo :: rest)
                (Simbolo.tick :: saida) [] (List.replicate c ())
                (some Simbolo.tick) false) := by
            simp only [List.replicate_succ, List.cons_append]
            rfl
          obtain ⟨testeFinal, hT⟩ := ih (r := 0) (c := c)
            (saida := Simbolo.tick :: saida) (buffer := some Simbolo.tick)
            (passou := true) (teste := false)
          have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _
            (marca_evals h3) hT
          refine ⟨testeFinal, ⟨⟨h.steps, ?_⟩, ?_⟩⟩
          · simpa [List.replicate_succ', List.append_assoc] using h.evals_in_steps
          · apply h.steps_le_m.trans
            omega
      | succ r =>
          have h4 : (flip Option.bind (step marcaProgram))^[4]
              (some (marcaCfg (.ticks semUnidade cai sinal passou)
                (List.replicate (j + 1) Simbolo.tick ++ proximo :: rest) saida
                (List.replicate (r + 1) ()) (List.replicate c ()) buffer teste)) =
              some (marcaCfg (.ticks semUnidade cai sinal passou)
                (List.replicate j Simbolo.tick ++ proximo :: rest)
                (Simbolo.tick :: saida) (List.replicate r ())
                (List.replicate (c + 1) ()) (some Simbolo.tick) true) := by
            simp only [List.replicate_succ, List.cons_append]
            rfl
          obtain ⟨testeFinal, hT⟩ := ih (r := r) (c := c + 1)
            (saida := Simbolo.tick :: saida) (buffer := some Simbolo.tick)
            (passou := passou) (teste := true)
          have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _
            (marca_evals h4) hT
          refine ⟨testeFinal, ⟨⟨h.steps, ?_⟩, ?_⟩⟩
          · simpa [List.replicate_succ', List.append_assoc, Nat.add_assoc,
              Nat.add_comm, Nat.add_left_comm] using h.evals_in_steps
          · apply h.steps_le_m.trans
            omega

/-- A cópia devolve todas as unidades descontadas ao primeiro contador. -/
private def marca_restaura_run (semUnidade cai : Bool) (proximo : Simbolo)
    (r c : ℕ) (rest saida : List Simbolo) (teste : Bool) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.restaura semUnidade cai proximo) rest saida
        (List.replicate r ()) (List.replicate c ()) (some proximo) teste)
      (some (marcaCfg (.retoma semUnidade cai proximo) rest saida
        (List.replicate (r + c) ()) [] (some proximo) false))
      (2 * c + 1) := by
  induction c generalizing r teste with
  | zero =>
      refine ⟨⟨1, ?_⟩, le_rfl⟩
      simp [marcaCfg, marcaProgram, initialCfg, step, stepOp, flip]
  | succ c ih =>
      have h2 : (flip Option.bind (step marcaProgram))^[2]
          (some (marcaCfg (.restaura semUnidade cai proximo) rest saida
            (List.replicate r ()) (List.replicate (c + 1) ()) (some proximo) teste)) =
          some (marcaCfg (.restaura semUnidade cai proximo) rest saida
            (List.replicate (r + 1) ()) (List.replicate c ()) (some proximo) true) := by
        simp only [List.replicate_succ]
        rfl
      have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _
        (marca_evals h2) (ih (r := r + 1) (teste := true))
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using h.evals_in_steps
      · apply h.steps_le_m.trans
        omega

/-- O teste do resto emite a cabeça e restaura a unidade em tempo proporcional à cópia. -/
private def marca_cabeca_restaura_run (semUnidade cai sinal passou : Bool)
    (r c : ℕ) (proximo : Simbolo) (rest saida : List Simbolo) (teste : Bool) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.fimTicks semUnidade cai sinal passou proximo) rest saida
        (List.replicate r ()) (List.replicate c ()) (some proximo) teste)
      (some (marcaCfg (.retoma semUnidade (caiDepois r passou cai sinal) proximo)
        rest (cabecaDepois r passou sinal :: saida)
        (List.replicate (r + c) ()) [] (some proximo) false))
      (2 * c + 4) := by
  cases r with
  | zero =>
      have h2 : (flip Option.bind (step marcaProgram))^[2]
          (some (marcaCfg (.fimTicks semUnidade cai sinal passou proximo) rest saida
            [] (List.replicate c ()) (some proximo) teste)) =
          some (marcaCfg (.restaura semUnidade (caiDepois 0 passou cai sinal) proximo)
            rest (cabecaDepois 0 passou sinal :: saida) [] (List.replicate c ())
            (some proximo) false) := by rfl
      have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _
        (marca_evals h2)
        (marca_restaura_run semUnidade (caiDepois 0 passou cai sinal) proximo 0 c
          rest (cabecaDepois 0 passou sinal :: saida) false)
      refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
      apply h.steps_le_m.trans
      omega
  | succ r =>
      have h3 : (flip Option.bind (step marcaProgram))^[3]
          (some (marcaCfg (.fimTicks semUnidade cai sinal passou proximo) rest saida
            (List.replicate (r + 1) ()) (List.replicate c ()) (some proximo) teste)) =
          some (marcaCfg (.restaura semUnidade cai proximo) rest
            (cabecaOriginal sinal :: saida) (List.replicate (r + 1) ())
            (List.replicate c ()) (some proximo) true) := by
        simp only [List.replicate_succ]
        rfl
      have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _
        (marca_evals h3)
        (marca_restaura_run semUnidade cai proximo (r + 1) c
          rest (cabecaOriginal sinal :: saida) true)
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [cabecaDepois, caiDepois] using h.evals_in_steps
      · apply h.steps_le_m.trans
        omega

/-- Execução bruta de um lado, antes de identificar a cabeça e o bit com as definições tipadas. -/
private def marca_lado_bruto_run (semUnidade cai : Bool) (i j : ℕ) (b : Bool)
    (proximo : Simbolo) (rest saida : List Simbolo) (hprox : proximo ≠ Simbolo.tick) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.retoma semUnidade cai (cabecaOriginal b))
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate i ()) [] (some (cabecaOriginal b)))
      (some (marcaCfg
        (.retoma semUnidade (caiDepois (i - j) (semUnidade || decide (i < j)) cai b) proximo)
        rest (cabecaDepois (i - j) (semUnidade || decide (i < j)) b ::
          List.replicate j Simbolo.tick ++ saida)
        (List.replicate (i - j + min i j) ()) [] (some proximo)))
      (6 * j + 6) := by
  have h1 : (flip Option.bind (step marcaProgram))^[1]
      (some (marcaCfg (.retoma semUnidade cai (cabecaOriginal b))
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate i ()) [] (some (cabecaOriginal b)))) =
      some (marcaCfg (.ticks semUnidade cai b semUnidade)
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate i ()) [] (some (cabecaOriginal b))) := by
    cases b <;> rfl
  obtain ⟨teste, hT⟩ := marca_ticks_run semUnidade cai b semUnidade j i 0
    proximo rest saida (some (cabecaOriginal b)) false hprox
  simp only [List.replicate_zero, Nat.zero_add] at hT
  have hH := marca_cabeca_restaura_run semUnidade cai b
    (semUnidade || decide (i < j)) (i - j) (min i j)
    proximo rest (List.replicate j Simbolo.tick ++ saida) teste
  have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _
    (EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ (marca_evals h1) hT) hH
  refine ⟨⟨h.steps, h.evals_in_steps⟩, ?_⟩
  apply h.steps_le_m.trans
  have hmin : min i j ≤ j := min_le_right _ _
  omega

/-- Um lado completo acrescenta sua forma marcada e restaura os dois contadores. -/
private def marca_lado_run (o : Option ℕ) (cai : Bool) (j : ℕ) (b : Bool)
    (proximo : Simbolo) (rest saida : List Simbolo) (hprox : proximo ≠ Simbolo.tick) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.retoma o.isNone cai (cabecaOriginal b))
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate (o.getD 0) ()) [] (some (cabecaOriginal b)))
      (some (marcaCfg (.retoma o.isNone (cai || caiAClausula o [(j, b)]) proximo)
        rest (ladoMarcado o (j, b) ++ saida)
        (List.replicate (o.getD 0) ()) [] (some proximo)))
      (6 * j + 6) := by
  cases o with
  | none =>
      have h := marca_lado_bruto_run true cai 0 j b proximo rest saida hprox
      obtain ⟨⟨n, hn⟩, hnle⟩ := h
      have hhead := cabecaDepois_none j b
      have hflag := caiDepois_none cai j b
      have hcount : 0 - j + min 0 j = 0 := by simp
      rw [hhead, hflag, hcount] at hn
      refine ⟨⟨n, ?_⟩, hnle⟩
      simpa [ladoMarcado] using hn
  | some i =>
      have h := marca_lado_bruto_run false cai i j b proximo rest saida hprox
      obtain ⟨⟨n, hn⟩, hnle⟩ := h
      have hhead := cabecaDepois_some i j b
      have hflag := caiDepois_some cai i j b
      rw [hhead, hflag, sub_add_min] at hn
      refine ⟨⟨n, ?_⟩, hnle⟩
      simpa [ladoMarcado] using hn

/-- Da cabeça já lida ao fim da cláusula, os lados são emitidos em ordem reversa. -/
private def marca_restoClausula_run (o : Option ℕ) (cai : Bool) (p : ℕ × Bool)
    (C : List (ℕ × Bool)) (rest saida : List Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.retoma o.isNone cai (cabecaOriginal p.2))
        (List.replicate p.1 Simbolo.tick ++ C.flatMap codificaLiteral ++ Simbolo.fimC :: rest)
        saida (List.replicate (o.getD 0) ()) [] (some (cabecaOriginal p.2)))
      (some (marcaCfg (.inicio o.isNone false) rest
        (fimComBit (cai || caiAClausula o (p :: C)) ::
          (p :: C).reverse.flatMap (ladoMarcado o) ++ saida)
        (List.replicate (o.getD 0) ()) [] (some Simbolo.fimC)))
      (6 * (codificaClausula (p :: C)).length) := by
  induction C generalizing cai p saida with
  | nil =>
      rcases p with ⟨j, b⟩
      have hL := marca_lado_run o cai j b Simbolo.fimC rest saida (by simp)
      have h2 : (flip Option.bind (step marcaProgram))^[2]
          (some (marcaCfg (.retoma o.isNone (cai || caiAClausula o [(j, b)]) Simbolo.fimC)
            rest (ladoMarcado o (j, b) ++ saida) (List.replicate (o.getD 0) ()) []
            (some Simbolo.fimC))) =
          some (marcaCfg (.inicio o.isNone false) rest
            (fimComBit (cai || caiAClausula o [(j, b)]) :: ladoMarcado o (j, b) ++ saida)
            (List.replicate (o.getD 0) ()) [] (some Simbolo.fimC)) := by rfl
      have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ hL (marca_evals h2)
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [List.append_assoc] using h.evals_in_steps
      · apply h.steps_le_m.trans
        simp only [comprimento_codificaClausula_cons, List.flatMap_nil, List.length_nil]
        omega
  | cons q C ih =>
      rcases p with ⟨j, b⟩
      rcases q with ⟨k, d⟩
      have hL0 := marca_lado_run o cai j b (cabecaOriginal d)
        (List.replicate k Simbolo.tick ++ C.flatMap codificaLiteral ++ Simbolo.fimC :: rest)
        saida (cabecaOriginal_naoTick d)
      have hL : EvalsToInTime (step marcaProgram)
          (marcaCfg (.retoma o.isNone cai (cabecaOriginal b))
            (List.replicate j Simbolo.tick ++
              ((k, d) :: C).flatMap codificaLiteral ++ Simbolo.fimC :: rest)
            saida (List.replicate (o.getD 0) ()) [] (some (cabecaOriginal b)))
          (some (marcaCfg (.retoma o.isNone (cai || caiAClausula o [(j, b)])
              (cabecaOriginal d))
            (List.replicate k Simbolo.tick ++ C.flatMap codificaLiteral ++ Simbolo.fimC :: rest)
            (ladoMarcado o (j, b) ++ saida) (List.replicate (o.getD 0) ()) []
            (some (cabecaOriginal d)))) (6 * j + 6) := by
        simpa [codificaLiteral_abre, List.append_assoc] using hL0
      have hR := ih (cai := cai || caiAClausula o [(j, b)]) (p := (k, d))
        (saida := ladoMarcado o (j, b) ++ saida)
      have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ hL hR
      have hcons : caiAClausula o ((j, b) :: (k, d) :: C) =
          (caiAClausula o [(j, b)] || caiAClausula o ((k, d) :: C)) :=
        caiAClausula_cons o (j, b) ((k, d) :: C)
      have hflag : ((cai || caiAClausula o [(j, b)]) || caiAClausula o ((k, d) :: C)) =
          (cai || caiAClausula o ((j, b) :: (k, d) :: C)) := by
        rw [hcons]
        cases cai <;> cases caiAClausula o [(j, b)] <;>
          cases caiAClausula o ((k, d) :: C) <;> rfl
      obtain ⟨⟨n, hn⟩, hnle⟩ := h
      rw [hflag] at hn
      refine ⟨⟨n, ?_⟩, ?_⟩
      · simpa [List.reverse_cons, List.append_assoc] using hn
      · apply hnle.trans
        simp only [comprimento_codificaClausula_cons, List.flatMap_cons, List.length_append,
          comprimento_codificaLiteral]
        omega

/-- Uma cláusula tipada é transformada em seu bloco marcado, com a unidade restaurada. -/
private def marca_clausula_run (o : Option ℕ) (C : List (ℕ × Bool))
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.inicio o.isNone false) (codificaClausula C ++ rest) saida
        (List.replicate (o.getD 0) ()) [] buffer)
      (some (marcaCfg (.inicio o.isNone false) rest (clausulaMarcada o C ++ saida)
        (List.replicate (o.getD 0) ()) [] (some Simbolo.fimC)))
      (6 * (codificaClausula C).length + 1) := by
  cases C with
  | nil =>
      have h3 : (flip Option.bind (step marcaProgram))^[3]
          (some (marcaCfg (.inicio o.isNone false) (codificaClausula [] ++ rest) saida
            (List.replicate (o.getD 0) ()) [] buffer)) =
          some (marcaCfg (.inicio o.isNone false) rest (clausulaMarcada o [] ++ saida)
            (List.replicate (o.getD 0) ()) [] (some Simbolo.fimC)) := by
        cases o <;> rfl
      refine ⟨⟨3, h3⟩, ?_⟩
      simp [codificaClausula]
  | cons p C =>
      rcases p with ⟨j, b⟩
      have h1 : (flip Option.bind (step marcaProgram))^[1]
          (some (marcaCfg (.inicio o.isNone false)
            (codificaClausula ((j, b) :: C) ++ rest) saida
            (List.replicate (o.getD 0) ()) [] buffer)) =
          some (marcaCfg (.retoma o.isNone false (cabecaOriginal b))
            (List.replicate j Simbolo.tick ++ C.flatMap codificaLiteral ++ Simbolo.fimC :: rest)
            saida (List.replicate (o.getD 0) ()) [] (some (cabecaOriginal b))) := by
        rw [codificaClausula_abre]
        simp only [List.cons_append, List.append_assoc]
        rfl
      have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _
        (marca_evals h1) (marca_restoClausula_run o false (j, b) C rest saida)
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [clausulaMarcada, fimMarcado, fimComBit, List.append_assoc] using h.evals_in_steps
      · simpa using h.steps_le_m

private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := by
  rw [fita_da_formula, fita_da_formula]
  simp [List.append_assoc]

/-- A varredura das cláusulas termina imediatamente antes das duas emissões finais. -/
private def marca_ateFinal_run (o : Option ℕ) (f : FormulaCrua)
    (saida : List Simbolo) (buffer : Option Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.inicio o.isNone false) (codificaSoFormula f) saida
        (List.replicate (o.getD 0) ()) [] buffer)
      (some (marcaCfg .empurraFimF [Simbolo.sep]
        (f.reverse.flatMap (clausulaMarcada o) ++ saida)
        (List.replicate (o.getD 0) ()) [] (some Simbolo.fimF)))
      (7 * (codificaSoFormula f).length) := by
  induction f generalizing saida buffer with
  | nil =>
      refine ⟨⟨2, ?_⟩, ?_⟩
      · simp only [fita_da_formula, List.flatMap_nil, List.nil_append]
        rfl
      · simp only [fita_da_formula, List.flatMap_nil, List.nil_append, List.length_cons,
          List.length_nil]
        omega
  | cons C rest ih =>
      have hC : EvalsToInTime (step marcaProgram)
          (marcaCfg (.inicio o.isNone false) (codificaSoFormula (C :: rest)) saida
            (List.replicate (o.getD 0) ()) [] buffer)
          (some (marcaCfg (.inicio o.isNone false) (codificaSoFormula rest)
            (clausulaMarcada o C ++ saida) (List.replicate (o.getD 0) ()) []
            (some Simbolo.fimC))) (6 * (codificaClausula C).length + 1) := by
        rw [fita_cons]
        exact marca_clausula_run o C (codificaSoFormula rest) saida buffer
      have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ hC
        (ih (saida := clausulaMarcada o C ++ saida) (buffer := some Simbolo.fimC))
      refine ⟨⟨h.steps, ?_⟩, ?_⟩
      · simpa [List.reverse_cons, List.append_assoc] using h.evals_in_steps
      · apply h.steps_le_m.trans
        rw [fita_cons]
        simp only [List.length_append]
        have hlen : 1 ≤ (codificaClausula C).length := by
          simp [codificaClausula]
        omega

/-- A drenagem consome o separador final sem alterar os contadores. -/
private theorem marca_drena_eval (entrada saida : List Simbolo) (c1 c2 : List Unit)
    (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step marcaProgram))^[entrada.length + 1]
      (some (marcaCfg .drena entrada saida c1 c2 buffer teste)) =
      some (marcaCfg .limpaC1 [] saida c1 c2 none teste) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a rest ih =>
      have h1 : (flip Option.bind (step marcaProgram))^[1]
          (some (marcaCfg .drena (a :: rest) saida c1 c2 buffer teste)) =
          some (marcaCfg .drena rest saida c1 c2 (some a) teste) := by rfl
      have h := marca_compor (flip Option.bind (step marcaProgram)) h1 (ih (some a))
      have hclock : (rest.length + 1) + 1 = (a :: rest).length + 1 := by
        simp only [List.length_cons]
      rw [hclock] at h
      exact h

/-- O primeiro contador é esvaziado antes da parada. -/
private theorem marca_limpaC1_eval (i : ℕ) (saida : List Simbolo) (c2 : List Unit)
    (teste : Bool) :
    (flip Option.bind (step marcaProgram))^[i + 1]
      (some (marcaCfg .limpaC1 [] saida (List.replicate i ()) c2 none teste)) =
      some (marcaCfg .limpaC2 [] saida [] c2 none false) := by
  induction i generalizing teste with
  | zero => rfl
  | succ i ih =>
      have h1 : (flip Option.bind (step marcaProgram))^[1]
          (some (marcaCfg .limpaC1 [] saida (List.replicate (i + 1) ()) c2 none teste)) =
          some (marcaCfg .limpaC1 [] saida (List.replicate i ()) c2 none true) := by
        simp only [List.replicate_succ]
        rfl
      exact marca_compor (flip Option.bind (step marcaProgram)) h1 (ih true)

/-- As emissões finais, a drenagem e as limpezas custam `i+7` passos. -/
private def marca_final_run (i : ℕ) (saida : List Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg .empurraFimF [Simbolo.sep] saida (List.replicate i ()) []
        (some Simbolo.fimF))
      (some (haltCfg marcaProgram (Simbolo.sep :: Simbolo.fimF :: saida)))
      (i + 7) := by
  have h2 : (flip Option.bind (step marcaProgram))^[2]
      (some (marcaCfg .empurraFimF [Simbolo.sep] saida (List.replicate i ()) []
        (some Simbolo.fimF))) =
      some (marcaCfg .drena [Simbolo.sep] (Simbolo.sep :: Simbolo.fimF :: saida)
        (List.replicate i ()) [] (some Simbolo.fimF)) := by rfl
  have hD := marca_drena_eval [Simbolo.sep] (Simbolo.sep :: Simbolo.fimF :: saida)
    (List.replicate i ()) [] (some Simbolo.fimF) false
  have hL := marca_limpaC1_eval i (Simbolo.sep :: Simbolo.fimF :: saida) [] false
  have hZ : (flip Option.bind (step marcaProgram))^[2]
      (some (marcaCfg .limpaC2 [] (Simbolo.sep :: Simbolo.fimF :: saida) [] [] none false)) =
      some (haltCfg marcaProgram (Simbolo.sep :: Simbolo.fimF :: saida)) := by rfl
  have h := marca_compor (flip Option.bind (step marcaProgram))
    (marca_compor (flip Option.bind (step marcaProgram))
      (marca_compor (flip Option.bind (step marcaProgram)) h2 hD) hL) hZ
  have hclock : 2 + (i + 1 + ([Simbolo.sep].length + 1 + 2)) = i + 7 := by
    simp only [List.length_cons, List.length_nil]
    omega
  rw [hclock] at h
  exact ⟨⟨i + 7, h⟩, le_rfl⟩

/-- Depois da carga, a execução produz exatamente a fórmula marcada e limpa os recursos. -/
private def marca_depoisCarga_run (o : Option ℕ) (f : FormulaCrua) (buffer : Option Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.inicio o.isNone false) (codificaSoFormula f) []
        (List.replicate (o.getD 0) ()) [] buffer)
      (some (haltCfg marcaProgram (formulaMarcada (o, f))))
      (7 * (codificaSoFormula f).length + o.getD 0 + 7) := by
  have hF := marca_ateFinal_run o f [] buffer
  have hZ := marca_final_run (o.getD 0) (f.reverse.flatMap (clausulaMarcada o) ++ [])
  have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ hF hZ
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [formulaMarcada] using h.evals_in_steps
  · exact h.steps_le_m.trans (by omega)

/-- Execução da passada em toda entrada tipada, com cota linear `7N+4`. -/
def marca_run (p : Option ℕ × FormulaCrua) :
    EvalsToInTime (step marcaProgram)
      (initialCfg marcaProgram (fitaDaMarca p))
      (some (haltCfg marcaProgram (formulaMarcada p)))
      (7 * (fitaDaMarca p).length + 4) := by
  rcases p with ⟨o, f⟩
  have hC := marca_carga_run o (codificaSoFormula f)
  have hR := marca_depoisCarga_run o f (some Simbolo.sep)
  have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ hC hR
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [fitaDaMarca] using h.evals_in_steps
  · apply h.steps_le_m.trans
    cases o <;>
      simp [fitaDaMarca, palavraDaUnidade, List.length_append] <;> omega

/-- A passada da marca tem TM2 de tempo polinomial, com relógio `7N+4`. -/
noncomputable def marca_computaEmTempoPolinomial :
    TM2ComputableInPolyTime fitaDaMarca id formulaMarcada := by
  let tempo : Polynomial ℕ := 7 * Polynomial.X + 4
  refine
    { tm := compile marcaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  have h := compile_evalsToInTime marcaProgram (marca_run p)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile marcaProgram)
      (fitaDaMarca p) (some (formulaMarcada p)) (7 * (fitaDaMarca p).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X]

/-- A passada da fita da marca à fórmula marcada existe. -/
theorem a_passada_da_marca : PassadaDaMarca :=
  ⟨marca_computaEmTempoPolinomial⟩

end TGLExt.APassadaDaMarca
