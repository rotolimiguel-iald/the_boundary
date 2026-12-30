import TGLExt.ContadoresSeguintes

set_option autoImplicit false

/-!
# A escolha entre o estado e o avanço na fita

Uma passada reconhece os cinco contadores, a fórmula e os dois símbolos de status.
`fica` copia o estado; `avanca` copia o avanço; `pronto` copia o prefixo do estado,
descarta o status antigo e emite o novo.  A saída reversa é normalizada ao final.
-/

namespace TGLExt.SeletorDaEscolha

open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open CLRS.Chapter34.Turing.PolyBuilder

/-- Modo da cópia do prefixo: estado inteiro ou substituição de status. -/
inductive ModoCopia : Type
  | fica | pronto (r : Option Bool)
  deriving DecidableEq, Fintype

/-- Controle finito do seletor de estados. -/
inductive SeletorLabel : Type
  | inicio
  | copia (atual : Fin 6) (modo : ModoCopia)
  | emiteCopia (atual : Fin 6) (modo : ModoCopia) (s : Simbolo)
  | sepCopia (modo : ModoCopia) | emiteSepCopia (modo : ModoCopia) (s : Simbolo)
  | copiaStatusFica (j : Fin 2) | emiteStatusFica (j : Fin 2) (s : Simbolo)
  | pula (atual : Fin 6) | sepPula | pulaStatusAvanca (j : Fin 2)
  | pulaStatusPronto (r : Option Bool) (j : Fin 2)
  | novoZero (r : Option Bool) | novoUm (r : Option Bool)
  | copiaA | emiteA (s : Simbolo) | drena | fim | invalido
  deriving DecidableEq, Fintype

/-- Programa reverso do seletor, sem alterar o codec de estado. -/
def seletorProgram : Program Simbolo Simbolo where
  Label := SeletorLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido fun
        | .sep => .copia 0 .fica
        | .um => .pula 0
        | .zero => .copia 0 (.pronto none)
        | .litF => .copia 0 (.pronto (some false))
        | .litT => .copia 0 (.pronto (some true))
        | _ => .invalido
    | .copia atual modo => .popInput .invalido (fun s => .emiteCopia atual modo s)
    | .emiteCopia atual modo s => .pushOutput s
        (if atual = 5 then
          if s = Simbolo.fimF then .sepCopia modo else .copia atual modo
        else if s = Simbolo.sep then .copia (atual + 1) modo else .copia atual modo)
    | .sepCopia modo => .popInput .invalido (fun s => .emiteSepCopia modo s)
    | .emiteSepCopia modo s => .pushOutput s
        (match modo with
          | .fica => .copiaStatusFica 0
          | .pronto r => .pulaStatusPronto r 0)
    | .copiaStatusFica j => .popInput .invalido (fun s => .emiteStatusFica j s)
    | .emiteStatusFica j s => .pushOutput s
        (if j = 0 then .copiaStatusFica 1 else .drena)
    | .pula atual => .popInput .invalido fun s =>
        if atual = 5 then
          if s = Simbolo.fimF then .sepPula else .pula atual
        else if s = Simbolo.sep then .pula (atual + 1) else .pula atual
    | .sepPula => .popInput .invalido (fun _ => .pulaStatusAvanca 0)
    | .pulaStatusAvanca j => .popInput .invalido
        (fun _ => if j = 0 then .pulaStatusAvanca 1 else .copiaA)
    | .pulaStatusPronto r j => .popInput .invalido
        (fun _ => if j = 0 then .pulaStatusPronto r 1 else .novoZero r)
    | .novoZero r => .pushOutput
        (match r with | none => Simbolo.um | some _ => Simbolo.zero) (.novoUm r)
    | .novoUm r => .pushOutput
        (match r with
          | none => Simbolo.zero
          | some false => Simbolo.litF
          | some true => Simbolo.litT) .drena
    | .copiaA => .popInput .fim (fun s => .emiteA s)
    | .emiteA s => .pushOutput s .copiaA
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .invalido => .halt

/-- Configuração sem recursos auxiliares. -/
def seletorCfg (rotulo : SeletorLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg seletorProgram :=
  { initialCfg seletorProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem seletor_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Cópia de um contador antes da fase da fórmula. -/
private theorem seletor_copiaContador_eval (atual : Fin 6) (modo : ModoCopia)
    (n : ℕ) (rest saida : List Simbolo) (buffer : Option Simbolo) (h : atual ≠ 5) :
    (flip Option.bind (step seletorProgram))^[2 * n + 2]
      (some (seletorCfg (.copia atual modo) (codificaContadorPombo n ++ rest) saida buffer)) =
      some (seletorCfg (.copia (atual + 1) modo) rest
        ((codificaContadorPombo n).reverse ++ saida) (some Simbolo.sep)) := by
  induction n generalizing saida buffer with
  | zero =>
      simp [codificaContadorPombo, seletorCfg, seletorProgram, initialCfg,
        step, stepOp, flip, h]
  | succ n ih =>
      rw [show 2 * (n + 1) + 2 = (2 * n + 2) + 2 by omega]
      have h2 : (flip Option.bind (step seletorProgram))^[2]
          (some (seletorCfg (.copia atual modo) (codificaContadorPombo (n + 1) ++ rest)
            saida buffer)) =
          some (seletorCfg (.copia atual modo) (codificaContadorPombo n ++ rest)
            (Simbolo.tick :: saida) (some Simbolo.tick)) := by
        simp [codificaContadorPombo, List.replicate_succ, List.append_assoc,
          seletorCfg, seletorProgram, initialCfg, step, stepOp, flip, h]
      have h := seletor_compor (flip Option.bind (step seletorProgram))
        h2 (ih (Simbolo.tick :: saida) (some Simbolo.tick))
      simpa [codificaContadorPombo, List.replicate_succ, List.reverse_cons,
        List.append_assoc] using h

/-- Drenagem de um contador antes da fase da fórmula. -/
private theorem seletor_pulaContador_eval (atual : Fin 6) (n : ℕ)
    (rest saida : List Simbolo) (buffer : Option Simbolo) (h : atual ≠ 5) :
    (flip Option.bind (step seletorProgram))^[n + 1]
      (some (seletorCfg (.pula atual) (codificaContadorPombo n ++ rest) saida buffer)) =
      some (seletorCfg (.pula (atual + 1)) rest saida (some Simbolo.sep)) := by
  induction n generalizing buffer with
  | zero =>
      simp [codificaContadorPombo, seletorCfg, seletorProgram, initialCfg,
        step, stepOp, flip, h]
  | succ n ih =>
      rw [show n + 1 + 1 = (n + 1) + 1 by omega]
      have h1 : (flip Option.bind (step seletorProgram))^[1]
          (some (seletorCfg (.pula atual) (codificaContadorPombo (n + 1) ++ rest)
            saida buffer)) =
          some (seletorCfg (.pula atual) (codificaContadorPombo n ++ rest)
            saida (some Simbolo.tick)) := by
        simp [codificaContadorPombo, List.replicate_succ, List.append_assoc,
          seletorCfg, seletorProgram, initialCfg, step, stepOp, flip, h]
      exact seletor_compor (flip Option.bind (step seletorProgram)) h1 (ih (some Simbolo.tick))

/-- Cópia do corpo da fórmula, de `fimF` e do `sep` seguinte. -/
private theorem seletor_copiaFormula_eval (xs rest : List Simbolo) (modo : ModoCopia)
    (saida : List Simbolo) (buffer : Option Simbolo) (hs : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step seletorProgram))^[2 * xs.length + 4]
      (some (seletorCfg (.copia 5 modo)
        (xs ++ Simbolo.fimF :: Simbolo.sep :: rest) saida buffer)) =
      some (seletorCfg
        (match modo with
          | .fica => .copiaStatusFica 0
          | .pronto r => .pulaStatusPronto r 0)
        rest (Simbolo.sep :: Simbolo.fimF :: xs.reverse ++ saida) (some Simbolo.sep)) := by
  induction xs generalizing saida buffer with
  | nil => rfl
  | cons a xs ih =>
      have ha : a ≠ Simbolo.fimF := by
        intro ha
        apply hs
        simp [ha]
      have htail : Simbolo.fimF ∉ xs := by
        intro hmem
        apply hs
        simp [hmem]
      rw [List.length_cons, show 2 * (xs.length + 1) + 4 =
        (2 * xs.length + 4) + 2 by omega]
      have h2 : (flip Option.bind (step seletorProgram))^[2]
          (some (seletorCfg (.copia 5 modo)
            ((a :: xs) ++ Simbolo.fimF :: Simbolo.sep :: rest) saida buffer)) =
          some (seletorCfg (.copia 5 modo) (xs ++ Simbolo.fimF :: Simbolo.sep :: rest)
            (a :: saida) (some a)) := by
        simp [seletorCfg, seletorProgram, initialCfg, step, stepOp, flip, ha]
      have h := seletor_compor (flip Option.bind (step seletorProgram))
        h2 (ih (a :: saida) (some a) htail)
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Drenagem do corpo da fórmula, de `fimF` e do `sep` seguinte. -/
private theorem seletor_pulaFormula_eval (xs rest saida : List Simbolo)
    (buffer : Option Simbolo) (hs : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step seletorProgram))^[xs.length + 2]
      (some (seletorCfg (.pula 5) (xs ++ Simbolo.fimF :: Simbolo.sep :: rest) saida buffer)) =
      some (seletorCfg (.pulaStatusAvanca 0) rest saida (some Simbolo.sep)) := by
  induction xs generalizing buffer with
  | nil => rfl
  | cons a xs ih =>
      have ha : a ≠ Simbolo.fimF := by
        intro ha
        apply hs
        simp [ha]
      have htail : Simbolo.fimF ∉ xs := by
        intro hmem
        apply hs
        simp [hmem]
      rw [List.length_cons, show xs.length + 1 + 2 = (xs.length + 2) + 1 by omega]
      have h1 : (flip Option.bind (step seletorProgram))^[1]
          (some (seletorCfg (.pula 5) ((a :: xs) ++ Simbolo.fimF :: Simbolo.sep :: rest)
            saida buffer)) =
          some (seletorCfg (.pula 5) (xs ++ Simbolo.fimF :: Simbolo.sep :: rest)
            saida (some a)) := by
        simp [seletorCfg, seletorProgram, initialCfg, step, stepOp, flip, ha]
      exact seletor_compor (flip Option.bind (step seletorProgram)) h1 (ih (some a) htail)

/-- O corpo de uma cláusula não contém `fimF`. -/
private theorem fimF_fora_clausula (C : List (ℕ × Bool)) :
    Simbolo.fimF ∉ C.flatMap codificaLiteral := by
  induction C with
  | nil => simp
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [codificaLiteral] at ih ⊢

/-- O corpo de uma fórmula não contém `fimF`. -/
private theorem fimF_fora_formula (f : FormulaCrua) :
    Simbolo.fimF ∉ f.flatMap codificaClausula := by
  induction f with
  | nil => simp
  | cons C f ih =>
      intro h
      simp only [List.flatMap_cons, List.mem_append] at h
      cases h with
      | inl hC =>
          have hC' : Simbolo.fimF ∈ C.flatMap codificaLiteral := by
            simp only [codificaClausula, List.mem_append] at hC
            rcases hC with hC | hC
            · exact hC
            · simp at hC
          exact fimF_fora_clausula C hC'
      | inr hf => exact ih hf

/-- Decomposição da fita de fórmula em corpo, `fimF` e `sep`. -/
private theorem codificaSoFormula_corpo (f : FormulaCrua) :
    codificaSoFormula f = f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep] := by
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits, List.append_assoc]

/-- Prefixo do estado antes dos dois símbolos de status. -/
private def prefixoEstado (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo s.global ++ codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
    codificaContadorPombo s.p ++ codificaContadorPombo s.i ++ codificaSoFormula s.resto

/-- Relógio da cópia do prefixo, na ordem das fases compostas. -/
private def copiaPrefixoSteps (s : EstadoPomboSerial) : ℕ :=
  (2 * (s.resto.flatMap codificaClausula).length + 4) +
    (2 * s.i + 2 + (2 * s.p + 2 + (2 * s.q + 2 + (2 * s.k + 2 + (2 * s.global + 2)))))

/-- Cópia do prefixo até o início do status antigo. -/
private theorem seletor_copiaPrefixo_eval (s : EstadoPomboSerial) (modo : ModoCopia)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[copiaPrefixoSteps s]
      (some (seletorCfg (.copia 0 modo) (codificaPomboSerial s ++ rest) saida buffer)) =
      some (seletorCfg
        (match modo with
          | .fica => .copiaStatusFica 0
          | .pronto r => .pulaStatusPronto r 0)
        (codificaStatusPombo s.status ++ rest)
        ((prefixoEstado s).reverse ++ saida) (some Simbolo.sep)) := by
  let R₁ := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
    codificaContadorPombo s.p ++ codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status ++ rest
  let R₂ := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status ++ rest
  let R₃ := codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
    codificaSoFormula s.resto ++ codificaStatusPombo s.status ++ rest
  let R₄ := codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status ++ rest
  have hG := seletor_copiaContador_eval 0 modo s.global R₁ saida buffer (by decide)
  have hK := seletor_copiaContador_eval 1 modo s.k R₂
    ((codificaContadorPombo s.global).reverse ++ saida) (some Simbolo.sep) (by decide)
  have hQ := seletor_copiaContador_eval 2 modo s.q R₃
    ((codificaContadorPombo s.k).reverse ++ (codificaContadorPombo s.global).reverse ++ saida)
    (some Simbolo.sep) (by decide)
  have hP := seletor_copiaContador_eval 3 modo s.p R₄
    ((codificaContadorPombo s.q).reverse ++ (codificaContadorPombo s.k).reverse ++
      (codificaContadorPombo s.global).reverse ++ saida) (some Simbolo.sep) (by decide)
  have hI := seletor_copiaContador_eval 4 modo s.i
    (codificaSoFormula s.resto ++ codificaStatusPombo s.status ++ rest)
    ((codificaContadorPombo s.p).reverse ++ (codificaContadorPombo s.q).reverse ++
      (codificaContadorPombo s.k).reverse ++ (codificaContadorPombo s.global).reverse ++ saida)
    (some Simbolo.sep) (by decide)
  have hF := seletor_copiaFormula_eval (s.resto.flatMap codificaClausula)
    (codificaStatusPombo s.status ++ rest) modo
    ((codificaContadorPombo s.i).reverse ++ (codificaContadorPombo s.p).reverse ++
      (codificaContadorPombo s.q).reverse ++ (codificaContadorPombo s.k).reverse ++
      (codificaContadorPombo s.global).reverse ++ saida) (some Simbolo.sep)
    (fimF_fora_formula s.resto)
  simp only [show (0 : Fin 6) + 1 = 1 by decide, show (1 : Fin 6) + 1 = 2 by decide,
    show (2 : Fin 6) + 1 = 3 by decide, show (3 : Fin 6) + 1 = 4 by decide,
    show (4 : Fin 6) + 1 = 5 by decide] at hG hK hQ hP hI
  simp only [R₁, R₂, R₃, R₄, List.append_assoc] at hG hK hQ hP hI
  have h01 := seletor_compor (flip Option.bind (step seletorProgram)) hG hK
  have h02 := seletor_compor (flip Option.bind (step seletorProgram)) h01 hQ
  have h03 := seletor_compor (flip Option.bind (step seletorProgram)) h02 hP
  have h04 := seletor_compor (flip Option.bind (step seletorProgram)) h03 hI
  simp only [codificaSoFormula_corpo, List.append_assoc] at h04 hF
  have h := seletor_compor (flip Option.bind (step seletorProgram)) h04 hF
  simpa [codificaPomboSerial, prefixoEstado, copiaPrefixoSteps, R₁, R₂, R₃, R₄,
    codificaSoFormula_corpo, List.reverse_append, List.append_assoc] using h

/-- Relógio da drenagem do prefixo. -/
private def pulaPrefixoSteps (s : EstadoPomboSerial) : ℕ :=
  ((s.resto.flatMap codificaClausula).length + 2) +
    (s.i + 1 + (s.p + 1 + (s.q + 1 + (s.k + 1 + (s.global + 1)))))

/-- Drenagem do estado atual até o avanço, sem emitir o prefixo. -/
private theorem seletor_pulaPrefixo_eval (s : EstadoPomboSerial)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[pulaPrefixoSteps s]
      (some (seletorCfg (.pula 0) (codificaPomboSerial s ++ rest) saida buffer)) =
      some (seletorCfg (.pulaStatusAvanca 0) (codificaStatusPombo s.status ++ rest)
        saida (some Simbolo.sep)) := by
  let R₁ := codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
    codificaContadorPombo s.p ++ codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status ++ rest
  let R₂ := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status ++ rest
  let R₃ := codificaContadorPombo s.p ++ codificaContadorPombo s.i ++
    codificaSoFormula s.resto ++ codificaStatusPombo s.status ++ rest
  let R₄ := codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status ++ rest
  have hG := seletor_pulaContador_eval 0 s.global R₁ saida buffer (by decide)
  have hK := seletor_pulaContador_eval 1 s.k R₂ saida (some Simbolo.sep) (by decide)
  have hQ := seletor_pulaContador_eval 2 s.q R₃ saida (some Simbolo.sep) (by decide)
  have hP := seletor_pulaContador_eval 3 s.p R₄ saida (some Simbolo.sep) (by decide)
  have hI := seletor_pulaContador_eval 4 s.i
    (codificaSoFormula s.resto ++ codificaStatusPombo s.status ++ rest)
    saida (some Simbolo.sep) (by decide)
  have hF := seletor_pulaFormula_eval (s.resto.flatMap codificaClausula)
    (codificaStatusPombo s.status ++ rest) saida (some Simbolo.sep) (fimF_fora_formula s.resto)
  simp only [show (0 : Fin 6) + 1 = 1 by decide, show (1 : Fin 6) + 1 = 2 by decide,
    show (2 : Fin 6) + 1 = 3 by decide, show (3 : Fin 6) + 1 = 4 by decide,
    show (4 : Fin 6) + 1 = 5 by decide] at hG hK hQ hP hI
  simp only [R₁, R₂, R₃, R₄, List.append_assoc] at hG hK hQ hP hI
  have h01 := seletor_compor (flip Option.bind (step seletorProgram)) hG hK
  have h02 := seletor_compor (flip Option.bind (step seletorProgram)) h01 hQ
  have h03 := seletor_compor (flip Option.bind (step seletorProgram)) h02 hP
  have h04 := seletor_compor (flip Option.bind (step seletorProgram)) h03 hI
  simp only [codificaSoFormula_corpo, List.append_assoc] at h04 hF
  have h := seletor_compor (flip Option.bind (step seletorProgram)) h04 hF
  simpa [codificaPomboSerial, pulaPrefixoSteps, R₁, R₂, R₃, R₄,
    codificaSoFormula_corpo, List.append_assoc] using h

/-- Drenagem do avanço quando o estado atual foi copiado. -/
private theorem seletor_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[entrada.length + 1]
      (some (seletorCfg .drena entrada saida buffer)) =
      some (seletorCfg .fim [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 =
        (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step seletorProgram))^[1]
          (some (seletorCfg .drena (a :: entrada) saida buffer)) =
          some (seletorCfg .drena entrada saida (some a)) := by rfl
      exact seletor_compor (flip Option.bind (step seletorProgram)) h1 (ih (some a))

/-- Cópia reversa do avanço. -/
private theorem seletor_copiaA_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2 * entrada.length + 1]
      (some (seletorCfg .copiaA entrada saida buffer)) =
      some (seletorCfg .fim [] (entrada.reverse ++ saida) none) := by
  induction entrada generalizing saida buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show 2 * (entrada.length + 1) + 1 =
        (2 * entrada.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step seletorProgram))^[2]
          (some (seletorCfg .copiaA (a :: entrada) saida buffer)) =
          some (seletorCfg .copiaA entrada (a :: saida) (some a)) := by rfl
      have h := seletor_compor (flip Option.bind (step seletorProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Primeiro símbolo de um status codificado. -/
private def statusFst : StatusPomboSerial → Simbolo
  | .andando => .um
  | .pronto none => .um
  | .pronto (some _) => .zero

/-- Segundo símbolo de um status codificado. -/
private def statusSnd : StatusPomboSerial → Simbolo
  | .andando => .um
  | .pronto none => .zero
  | .pronto (some false) => .litF
  | .pronto (some true) => .litT

/-- Todo status codificado tem exatamente seus dois símbolos projetados. -/
private theorem status_como_par (st : StatusPomboSerial) :
    codificaStatusPombo st = [statusFst st, statusSnd st] := by
  cases st with
  | andando => rfl
  | pronto r => cases r with
    | none => rfl
    | some b => cases b <;> rfl

/-- O símbolo inicial de um veredito `pronto`. -/
private def simboloPronto : Option Bool → Simbolo
  | none => .zero
  | some false => .litF
  | some true => .litT

/-- Cópia dos dois símbolos de status no caso `fica`. -/
private theorem seletor_copiaStatus_eval (a b : Simbolo) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[4]
      (some (seletorCfg (.copiaStatusFica 0) (a :: b :: rest) saida buffer)) =
      some (seletorCfg .drena rest (b :: a :: saida) (some b)) := by rfl

/-- Drenagem dos dois símbolos de status no caso `avanca`. -/
private theorem seletor_pulaStatusAvanca_eval (a b : Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2]
      (some (seletorCfg (.pulaStatusAvanca 0) (a :: b :: rest) saida buffer)) =
      some (seletorCfg .copiaA rest saida (some b)) := by rfl

/-- Drenagem do status antigo no caso `pronto`. -/
private theorem seletor_pulaStatusPronto_eval (r : Option Bool) (a b : Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2]
      (some (seletorCfg (.pulaStatusPronto r 0) (a :: b :: rest) saida buffer)) =
      some (seletorCfg (.novoZero r) rest saida (some b)) := by rfl

/-- Emissão dos dois novos símbolos na ordem que produz o reverso correto. -/
private theorem seletor_novoStatus_eval (r : Option Bool) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2]
      (some (seletorCfg (.novoZero r) rest saida buffer)) =
      some (seletorCfg .drena rest
        ((codificaStatusPombo (.pronto r)).reverse ++ saida) buffer) := by
  cases r with
  | none => rfl
  | some b => cases b <;> rfl

/-- Relógio exato do seletor reverso. -/
def seletorSteps (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) : ℕ :=
  match x.1 with
  | .fica => copiaPrefixoSteps x.2.1 + (codificaPomboSerial x.2.2).length + 7
  | .avanca => pulaPrefixoSteps x.2.1 + 2 * (codificaPomboSerial x.2.2).length + 5
  | .pronto _ => copiaPrefixoSteps x.2.1 + (codificaPomboSerial x.2.2).length + 7

/-- Execução do seletor em toda entrada tipada. -/
def seletorReversa_run (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) :
    EvalsToInTime (step seletorProgram)
      (initialCfg seletorProgram (codificaEscolha x))
      (some (haltCfg seletorProgram (codificaPomboSerial (escolhe x)).reverse))
      (seletorSteps x) := by
  rcases x with ⟨v, s, a⟩
  cases v with
  | fica =>
      have hI : (flip Option.bind (step seletorProgram))^[1]
          (some (initialCfg seletorProgram (codificaEscolha (.fica, s, a)))) =
          some (seletorCfg (.copia 0 .fica) (codificaPomboSerial s ++ codificaPomboSerial a)
            [] (some Simbolo.sep)) := by rfl
      have hP := seletor_copiaPrefixo_eval s .fica (codificaPomboSerial a) [] (some Simbolo.sep)
      rw [status_como_par] at hP
      simp only [List.append_nil] at hP
      have hS := seletor_copiaStatus_eval (statusFst s.status) (statusSnd s.status)
        (codificaPomboSerial a) (prefixoEstado s).reverse (some Simbolo.sep)
      have hD := seletor_drena_eval (codificaPomboSerial a)
        (statusSnd s.status :: statusFst s.status :: (prefixoEstado s).reverse)
        (some (statusSnd s.status))
      have hZ : (flip Option.bind (step seletorProgram))^[1]
          (some (seletorCfg .fim []
            (statusSnd s.status :: statusFst s.status :: (prefixoEstado s).reverse) none)) =
          some (haltCfg seletorProgram
            (statusSnd s.status :: statusFst s.status :: (prefixoEstado s).reverse)) := by rfl
      have h01 := seletor_compor (flip Option.bind (step seletorProgram)) hI hP
      have h02 := seletor_compor (flip Option.bind (step seletorProgram)) h01 hS
      have h03 := seletor_compor (flip Option.bind (step seletorProgram)) h02 hD
      have h := seletor_compor (flip Option.bind (step seletorProgram)) h03 hZ
      have hclock : 1 + ((codificaPomboSerial a).length + 1 + (4 + (copiaPrefixoSteps s + 1))) =
          seletorSteps (.fica, s, a) := by
        simp only [seletorSteps]
        omega
      rw [hclock] at h
      refine ⟨⟨seletorSteps (.fica, s, a), ?_⟩, le_rfl⟩
      simpa [escolhe, aplicaVeredito, codificaPomboSerial, prefixoEstado, status_como_par,
        List.reverse_append, List.append_assoc] using h
  | avanca =>
      have hI : (flip Option.bind (step seletorProgram))^[1]
          (some (initialCfg seletorProgram (codificaEscolha (.avanca, s, a)))) =
          some (seletorCfg (.pula 0) (codificaPomboSerial s ++ codificaPomboSerial a)
            [] (some Simbolo.um)) := by rfl
      have hP := seletor_pulaPrefixo_eval s (codificaPomboSerial a) [] (some Simbolo.um)
      rw [status_como_par] at hP
      have hS := seletor_pulaStatusAvanca_eval (statusFst s.status) (statusSnd s.status)
        (codificaPomboSerial a) [] (some Simbolo.sep)
      have hA := seletor_copiaA_eval (codificaPomboSerial a) [] (some (statusSnd s.status))
      simp only [List.append_nil] at hA
      have hZ : (flip Option.bind (step seletorProgram))^[1]
          (some (seletorCfg .fim [] (codificaPomboSerial a).reverse none)) =
          some (haltCfg seletorProgram (codificaPomboSerial a).reverse) := by rfl
      have h01 := seletor_compor (flip Option.bind (step seletorProgram)) hI hP
      have h02 := seletor_compor (flip Option.bind (step seletorProgram)) h01 hS
      have h03 := seletor_compor (flip Option.bind (step seletorProgram)) h02 hA
      have h := seletor_compor (flip Option.bind (step seletorProgram)) h03 hZ
      have hclock : 1 + (2 * (codificaPomboSerial a).length + 1 + (2 + (pulaPrefixoSteps s + 1))) =
          seletorSteps (.avanca, s, a) := by
        simp only [seletorSteps]
        omega
      rw [hclock] at h
      exact ⟨⟨seletorSteps (.avanca, s, a), h⟩, le_rfl⟩
  | pronto r =>
      have hI : (flip Option.bind (step seletorProgram))^[1]
          (some (initialCfg seletorProgram (codificaEscolha (.pronto r, s, a)))) =
          some (seletorCfg (.copia 0 (.pronto r)) (codificaPomboSerial s ++ codificaPomboSerial a)
            [] (some (simboloPronto r))) := by
        cases r with
        | none => rfl
        | some b => cases b <;> rfl
      have hP := seletor_copiaPrefixo_eval s (.pronto r) (codificaPomboSerial a) []
        (some (simboloPronto r))
      rw [status_como_par] at hP
      simp only [List.append_nil] at hP
      have hS := seletor_pulaStatusPronto_eval r (statusFst s.status) (statusSnd s.status)
        (codificaPomboSerial a) (prefixoEstado s).reverse (some Simbolo.sep)
      have hN := seletor_novoStatus_eval r (codificaPomboSerial a)
        (prefixoEstado s).reverse (some (statusSnd s.status))
      have hD := seletor_drena_eval (codificaPomboSerial a)
        ((codificaStatusPombo (.pronto r)).reverse ++ (prefixoEstado s).reverse)
        (some (statusSnd s.status))
      have hZ : (flip Option.bind (step seletorProgram))^[1]
          (some (seletorCfg .fim []
            ((codificaStatusPombo (.pronto r)).reverse ++ (prefixoEstado s).reverse) none)) =
          some (haltCfg seletorProgram
            ((codificaStatusPombo (.pronto r)).reverse ++ (prefixoEstado s).reverse)) := by rfl
      have h01 := seletor_compor (flip Option.bind (step seletorProgram)) hI hP
      have h02 := seletor_compor (flip Option.bind (step seletorProgram)) h01 hS
      have h03 := seletor_compor (flip Option.bind (step seletorProgram)) h02 hN
      have h04 := seletor_compor (flip Option.bind (step seletorProgram)) h03 hD
      have h := seletor_compor (flip Option.bind (step seletorProgram)) h04 hZ
      have hclock : 1 + ((codificaPomboSerial a).length + 1 + (2 + (2 + (copiaPrefixoSteps s + 1)))) =
          seletorSteps (.pronto r, s, a) := by
        simp only [seletorSteps]
        omega
      rw [hclock] at h
      refine ⟨⟨seletorSteps (.pronto r, s, a), ?_⟩, le_rfl⟩
      simpa [escolhe, aplicaVeredito, codificaPomboSerial, prefixoEstado,
        List.reverse_append, List.append_assoc] using h

/-- A cópia do prefixo custa duas vezes seu comprimento. -/
private theorem copiaPrefixoSteps_eq (s : EstadoPomboSerial) :
    copiaPrefixoSteps s = 2 * (prefixoEstado s).length := by
  simp [copiaPrefixoSteps, prefixoEstado, codificaContadorPombo, codificaSoFormula_corpo,
    List.length_append]
  omega

/-- A drenagem do prefixo custa seu comprimento. -/
private theorem pulaPrefixoSteps_eq (s : EstadoPomboSerial) :
    pulaPrefixoSteps s = (prefixoEstado s).length := by
  simp [pulaPrefixoSteps, prefixoEstado, codificaContadorPombo, codificaSoFormula_corpo,
    List.length_append]
  omega

/-- Todo veredito ocupa exatamente um símbolo. -/
private theorem codificaVeredito_length (v : VereditoPombo) :
    (codificaVeredito v).length = 1 := by
  cases v with
  | fica => rfl
  | avanca => rfl
  | pronto r =>
      cases r with
      | none => rfl
      | some b => cases b <;> rfl

/-- Cota linear uniforme do seletor. -/
theorem seletorSteps_le (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) :
    seletorSteps x ≤ 2 * (codificaEscolha x).length + 1 := by
  rcases x with ⟨v, s, a⟩
  have hc := copiaPrefixoSteps_eq s
  have hp := pulaPrefixoSteps_eq s
  have hs : (codificaPomboSerial s).length = (prefixoEstado s).length + 2 := by
    simp [codificaPomboSerial, prefixoEstado, List.length_append]
    omega
  cases v <;>
    simp [seletorSteps, codificaEscolha, codificaVeredito_length, List.length_append] at * <;> omega

/-- Seletor polinomial antes da reversão. -/
noncomputable def seletorReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEscolha id
      (fun x => (codificaPomboSerial (escolhe x)).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 1
  refine
    { tm := compile seletorProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro x
  have h := compile_evalsToInTime seletorProgram (seletorReversa_run x)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile seletorProgram)
      (codificaEscolha x) (some (codificaPomboSerial (escolhe x)).reverse)
      (seletorSteps x) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using seletorSteps_le x

/-- TM2 de tempo polinomial de `codificaEscolha x` a `codificaPomboSerial (escolhe x)`. -/
noncomputable def escolhe_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime TGLExt.OLacoDoPomboDadoOPasso.codificaEscolha
      TGLExt.PomboBinarioNaFita.codificaPomboSerial TGLExt.OLacoDoPomboDadoOPasso.escolhe := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    seletorReversa_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro x
  have h := M.outputsFun x
  simpa [Function.comp_def] using h

end TGLExt.SeletorDaEscolha
