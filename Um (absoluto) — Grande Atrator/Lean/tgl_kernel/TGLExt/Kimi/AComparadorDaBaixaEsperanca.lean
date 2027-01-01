import TGLExt.Kimi.AMaquinaDaFracaoDiadica

set_option autoImplicit false

/-!
# Comparação com uma potência de dois

Para uma palavra little-endian, `val w < 2^n` equivale a ausência de bits verdadeiros em
`w.drop n`.  A máquina recebe `n` marcas, uma divisória e os bits.  Um contador consome as
primeiras `n` posições; a varredura restante rejeita no primeiro bit verdadeiro.  Palavras curtas
são aceitas, como manda a mesma semântica de `drop`.
-/

noncomputable section

namespace TGLExt.Kimi.AComparadorDaBaixaEsperanca

open Turing
open TGLExt TGLExt.TraducaoTuring TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AConferenciaIncremental TGLExt.AOrdemFielNaFita
open CLRS.Chapter34.Turing.PolyBuilder

/-- A condição de não haver bits ligados a partir da posição `n`. -/
def altoLivre (n : ℕ) (w : List Bool) : Bool := (w.drop n).all fun b => !b

/-- A entrada do comparador: o limite unário e a palavra little-endian. -/
def entradaComparacao (p : ℕ × List Bool) : List Simbolo :=
  List.replicate p.1 Simbolo.tick ++ (Simbolo.sep :: codificaBits p.2)

theorem val_eq_zero_iff (w : List Bool) :
    ODecisorExaustivo.val w = 0 ↔ w.all (fun b => !b) = true := by
  induction w with
  | nil => simp [ODecisorExaustivo.val]
  | cons b w ih => cases b <;> simp [ODecisorExaustivo.val, ih]

/-- A forma pura exata da comparação com `2^n`. -/
theorem val_lt_pow_iff_altoLivre (n : ℕ) (w : List Bool) :
    ODecisorExaustivo.val w < 2 ^ n ↔ altoLivre n w = true := by
  induction n generalizing w with
  | zero =>
      simp only [pow_zero, Nat.lt_one_iff, List.drop_zero, altoLivre]
      exact val_eq_zero_iff w
  | succ n ih =>
      cases w with
      | nil => simp [ODecisorExaustivo.val, altoLivre]
      | cons b w =>
          cases b with
          | false =>
              change 0 + 2 * ODecisorExaustivo.val w < 2 ^ (n + 1) ↔ altoLivre n w = true
              simp only [Nat.zero_add, pow_succ]
              constructor
              · intro hl
                exact (ih w).mp (by omega)
              · intro hr
                have hl := (ih w).mpr hr
                omega
          | true =>
              change 1 + 2 * ODecisorExaustivo.val w < 2 ^ (n + 1) ↔ altoLivre n w = true
              simp only [pow_succ]
              constructor
              · intro hl
                exact (ih w).mp (by omega)
              · intro hr
                have hl := (ih w).mpr hr
                omega

/-- Controle do comparador com um contador unário. -/
inductive RotuloComparador where
  | carga | incrementa | mede | consome | altos | falhou | emite (b : Bool) | limpa | para
  deriving DecidableEq, Fintype

/-- O programa rejeita imediatamente um bit alto verdadeiro e aceita ao esgotar a entrada. -/
def programaComparador : Program Simbolo Simbolo where
  Label := RotuloComparador
  main := .carga
  op
    | .carga => .popInput .para fun
        | .tick => .incrementa
        | .sep => .mede
        | _ => .para
    | .incrementa => .inc₁ .carga
    | .mede => .dec₁ .altos .consome
    | .consome => .popInput (.emite true) fun
        | .zero => .mede
        | .um => .mede
        | _ => .para
    | .altos => .popInput (.emite true) fun
        | .zero => .altos
        | .um => .falhou
        | _ => .para
    | .falhou => .popInput (.emite false) fun _ => .falhou
    | .emite b => .pushOutput (Fronteira418.bitParaSimbolo b) .limpa
    | .limpa => .dec₁ .para .limpa
    | .para => .halt

/-- Configurações com entrada, saída e o primeiro contador potencialmente não triviais. -/
def cfgComparador (label : RotuloComparador) (buffer : Option Simbolo) (test : Bool)
    (input output : List Simbolo) (counter : List Unit) : BuilderCfg programaComparador where
  label := some label
  buffer₁ := buffer
  buffer₂ := none
  test := test
  input := input
  output := output
  work₁ := []
  work₂ := []
  counter₁ := counter
  counter₂ := []
  counter₃ := []

/-- Cada marca inicial é carregada no contador em duas transições. -/
theorem carga_comparador_eval (n : ℕ) (input : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) (counter : List Unit) :
    (flip Option.bind (step programaComparador))^[2 * n]
      (some (cfgComparador .carga buffer test (List.replicate n Simbolo.tick ++ input) [] counter)) =
        some (cfgComparador .carga (if n = 0 then buffer else some Simbolo.tick) test input []
          (List.replicate n () ++ counter)) := by
  induction n generalizing buffer counter with
  | zero => rfl
  | succ n ih =>
      rw [show 2 * (n + 1) = 2 * n + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaComparador))^[2]
          (some (cfgComparador .carga buffer test
            (List.replicate (n + 1) Simbolo.tick ++ input) [] counter)) =
          some (cfgComparador .carga (some Simbolo.tick) test
            (List.replicate n Simbolo.tick ++ input) [] (() :: counter)) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using
        ih (some Simbolo.tick) (() :: counter)

/-- A limpeza do contador antes da parada. -/
theorem limpa_comparador_eval (c : ℕ) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaComparador))^[c + 2]
      (some (cfgComparador .limpa buffer test [] output (List.replicate c ()))) =
        some (haltCfg programaComparador output) := by
  induction c generalizing buffer test with
  | zero => rfl
  | succ c ih =>
      rw [show c + 1 + 2 = (c + 2) + 1 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaComparador))^[1]
          (some (cfgComparador .limpa buffer test [] output (List.replicate (c + 1) ()))) =
          some (cfgComparador .limpa buffer true [] output (List.replicate c ())) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      exact ih buffer true

/-- Número de transições da varredura dos bits altos, incluindo emissão, limpeza e parada. -/
def etapasAltos (w : List Bool) : ℕ := w.length + 4

/-- Uma rejeição drena a cauda para terminar com o buffer canônico vazio. -/
theorem falhou_eval (w : List Bool) (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaComparador))^[etapasAltos w]
      (some (cfgComparador .falhou buffer test (codificaBits w) [] [])) =
        some (haltCfg programaComparador [Simbolo.zero]) := by
  induction w generalizing buffer test with
  | nil => rfl
  | cons b w ih =>
      rw [etapasAltos, List.length_cons, show w.length + 1 + 4 = (w.length + 4) + 1 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaComparador))^[1]
          (some (cfgComparador .falhou buffer test (codificaBits (b :: w)) [] [])) =
          some (cfgComparador .falhou (some (Fronteira418.bitParaSimbolo b)) test
            (codificaBits w) [] []) := by
        cases b <;> rfl
      rw [hfirst]
      exact ih (some (Fronteira418.bitParaSimbolo b)) test

/-- A varredura alta calcula a conjunção das negações dos bits. -/
theorem altos_eval (w : List Bool) (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaComparador))^[etapasAltos w]
      (some (cfgComparador .altos buffer test (codificaBits w) [] [])) =
        some (haltCfg programaComparador
          [Fronteira418.bitParaSimbolo (w.all fun b => !b)]) := by
  induction w generalizing buffer test with
  | nil => rfl
  | cons b w ih =>
      rw [etapasAltos, List.length_cons, show w.length + 1 + 4 = (w.length + 4) + 1 by omega,
        Function.iterate_add_apply]
      cases b with
      | false =>
          have hfirst : (flip Option.bind (step programaComparador))^[1]
              (some (cfgComparador .altos buffer test (codificaBits (false :: w)) [] [])) =
              some (cfgComparador .altos (some Simbolo.zero) test (codificaBits w) [] []) := rfl
          rw [hfirst]
          exact ih (some Simbolo.zero) test
      | true =>
          have hfirst : (flip Option.bind (step programaComparador))^[1]
              (some (cfgComparador .altos buffer test (codificaBits (true :: w)) [] [])) =
              some (cfgComparador .falhou (some Simbolo.um) test (codificaBits w) [] []) := rfl
          rw [hfirst]
          exact falhou_eval w (some Simbolo.um) test

/-- Relógio da fase que mede o contador, consome bits baixos e examina os altos. -/
def etapasProcesso : ℕ → List Bool → ℕ
  | 0, w => etapasAltos w + 1
  | n + 1, [] => n + 5
  | n + 1, _ :: w => etapasProcesso n w + 2

/-- A fase completa calcula `altoLivre`, inclusive quando a palavra acaba antes do contador. -/
theorem processo_comparador_eval (n : ℕ) (w : List Bool)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaComparador))^[etapasProcesso n w]
      (some (cfgComparador .mede buffer test (codificaBits w) [] (List.replicate n ()))) =
        some (haltCfg programaComparador [Fronteira418.bitParaSimbolo (altoLivre n w)]) := by
  induction n generalizing w buffer test with
  | zero =>
      rw [etapasProcesso, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaComparador))^[1]
          (some (cfgComparador .mede buffer test (codificaBits w) [] (List.replicate 0 ()))) =
          some (cfgComparador .altos buffer false (codificaBits w) [] []) := rfl
      rw [hfirst]
      exact altos_eval w buffer false
  | succ n ih =>
      cases w with
      | nil =>
          simp only [codificaBits, List.map_nil]
          rw [etapasProcesso, show n + 5 = (n + 2) + 3 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaComparador))^[3]
              (some (cfgComparador .mede buffer test []
                [] (List.replicate (n + 1) ()))) =
              some (cfgComparador .limpa none true [] [Simbolo.um] (List.replicate n ())) := by
            rw [List.replicate_succ]
            rfl
          rw [hfirst, limpa_comparador_eval]
          rfl
      | cons b w =>
          rw [etapasProcesso, Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaComparador))^[2]
              (some (cfgComparador .mede buffer test (codificaBits (b :: w))
                [] (List.replicate (n + 1) ()))) =
              some (cfgComparador .mede
                (some (Fronteira418.bitParaSimbolo b)) true (codificaBits w)
                [] (List.replicate n ())) := by
            rw [List.replicate_succ]
            cases b <;> rfl
          rw [hfirst]
          exact ih w (some (Fronteira418.bitParaSimbolo b)) true

/-- A fase alta é linear no comprimento da palavra. -/
theorem etapasAltos_le (w : List Bool) : etapasAltos w ≤ w.length + 4 := le_rfl

/-- A fase completa gasta no máximo duas passagens pelo limite e uma pelos bits. -/
theorem etapasProcesso_le (n : ℕ) (w : List Bool) :
    etapasProcesso n w ≤ 2 * n + w.length + 5 := by
  induction n generalizing w with
  | zero =>
      have h := etapasAltos_le w
      simp only [etapasProcesso, Nat.mul_zero, Nat.zero_add]
      omega
  | succ n ih =>
      cases w with
      | nil => simp only [etapasProcesso, List.length_nil]; omega
      | cons b w =>
          simp only [etapasProcesso, List.length_cons]
          have h := ih w
          omega

/-- Execução completa do comparador, com relógio explícito. -/
def comparador_run (n : ℕ) (w : List Bool) :
    StateTransition.EvalsToInTime (step programaComparador)
      (initialCfg programaComparador (entradaComparacao (n, w)))
      (some (haltCfg programaComparador [Fronteira418.bitParaSimbolo (altoLivre n w)]))
      (2 * n + 1 + etapasProcesso n w) := by
  have hload :
      (flip Option.bind (step programaComparador))^[2 * n]
        (some (cfgComparador .carga none false
          (List.replicate n Simbolo.tick ++ (Simbolo.sep :: codificaBits w)) [] [])) =
        some (cfgComparador .carga (if n = 0 then none else some Simbolo.tick) false
          (Simbolo.sep :: codificaBits w) [] (List.replicate n ())) := by
    simpa using carga_comparador_eval n (Simbolo.sep :: codificaBits w) none false []
  have hstart :
      (flip Option.bind (step programaComparador))^[2 * n + 1]
        (some (cfgComparador .carga none false
          (List.replicate n Simbolo.tick ++ (Simbolo.sep :: codificaBits w)) [] [])) =
        some (cfgComparador .mede (some Simbolo.sep) false
          (codificaBits w) [] (List.replicate n ())) := by
    rw [show 2 * n + 1 = 1 + 2 * n by omega, Function.iterate_add_apply, hload]
    rfl
  refine ⟨⟨2 * n + 1 + etapasProcesso n w, ?_⟩, le_rfl⟩
  change (flip Option.bind (step programaComparador))^[2 * n + 1 + etapasProcesso n w]
    (some (cfgComparador .carga none false
      (List.replicate n Simbolo.tick ++ (Simbolo.sep :: codificaBits w)) [] [])) = _
  rw [show 2 * n + 1 + etapasProcesso n w = etapasProcesso n w + (2 * n + 1) by omega,
    Function.iterate_add_apply, hstart]
  exact processo_comparador_eval n w (some Simbolo.sep) false

/-- O relógio explícito é majorado por `4X + 1` no comprimento da entrada. -/
theorem comparador_clock (n : ℕ) (w : List Bool) :
    2 * n + 1 + etapasProcesso n w ≤ 4 * (entradaComparacao (n, w)).length + 2 := by
  have h := etapasProcesso_le n w
  simp [entradaComparacao, codificaBits, List.length_append]
  omega

/-- A TM2 linear do predicado `altoLivre`, ainda como palavra de símbolos. -/
noncomputable def comparador_computaEmTempoPolinomial :
    TM2ComputableInPolyTime entradaComparacao id
      (fun p => [Fronteira418.bitParaSimbolo (altoLivre p.1 p.2)]) where
  tm := compile programaComparador
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 4 * Polynomial.X + 2
  outputsFun p := by
    obtain ⟨n, w⟩ := p
    have run := compile_evalsToInTime programaComparador (comparador_run n w)
    change TM2OutputsInTime (compile programaComparador)
      (List.map id (entradaComparacao (n, w)))
      (some (List.map id [Fronteira418.bitParaSimbolo (altoLivre n w)])) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := run.steps_le_m.trans ?_ }
    have h := comparador_clock n w
    simpa [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
      Polynomial.eval_ofNat] using h

/-- O mesmo comparador com a codificação booleana usada pelos seletores. -/
theorem altoLivre_computaEmTempoPolinomial :
    Nonempty (TM2ComputableInPolyTime entradaComparacao Turing.TM2Comp.boolEncoding
      (fun p => altoLivre p.1 p.2)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    comparador_computaEmTempoPolinomial
    (listMap_computableInPolyTime simboloParaBit))
  exact ⟨trocaSaida C (fun p => by
    simp only [Function.comp_def, id_eq]
    cases altoLivre p.1 p.2 <;> rfl)⟩

#print axioms val_lt_pow_iff_altoLivre
#print axioms processo_comparador_eval
#print axioms altoLivre_computaEmTempoPolinomial

end TGLExt.Kimi.AComparadorDaBaixaEsperanca
