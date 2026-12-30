import TGLExt.OSinalDadasAsPassadas

set_option autoImplicit false

/-!
# A passada a cláusulas de um sinal só

Cada letra `i` recebe duas letras novas, `2i` e `2i+1`. Um lado positivo usa a primeira e um lado
negativo usa a segunda, sempre com sinal positivo na fórmula principal. Duas amarras por letra,
uma positiva e uma negativa, forçam as duas letras novas a terem valores opostos. As amarras vêm
antes da fórmula principal; a ordem das cláusulas não altera a satisfação.

Prova-se `a_passada_de_um_sinal : PassadaDeUmSinal`: uma TM2 de tempo polinomial leva a fita da
fórmula à fita de `comUmSinal f`, que tem o mesmo sentido; quando a entrada tem até três lados
por cláusula, a saída tem até três lados de um sinal só por cláusula.
-/

namespace TGLExt.APassadaDeUmSinal

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas TGLExt.OLacoDoPomboDadoOPasso

/-- A letra usada por um lado na fórmula principal. -/
private def indicePrincipal (i : ℕ) (b : Bool) : ℕ := if b then 2 * i else 2 * i + 1

/-- O lado correspondente na fórmula principal, agora positivo. -/
private def ladoPrincipal (p : ℕ × Bool) : ℕ × Bool := (indicePrincipal p.1 p.2, true)

/-- A cláusula positiva que amarra as duas letras novas de `i`. -/
private def amarraPos (i : ℕ) : List (ℕ × Bool) := [(2 * i, true), (2 * i + 1, true)]

/-- A cláusula negativa que amarra as duas letras novas de `i`. -/
private def amarraNeg (i : ℕ) : List (ℕ × Bool) := [(2 * i, false), (2 * i + 1, false)]

/-- As duas amarras de um lado lido; só seu índice importa. -/
private def amarrasDe (p : ℕ × Bool) : FormulaCrua := [amarraPos p.1, amarraNeg p.1]

/-- Todas as amarras, na ordem original dos lados. -/
private def amarras (f : FormulaCrua) : FormulaCrua := f.flatten.flatMap amarrasDe

/-- A fórmula principal, com todos os lados positivos. -/
private def principal (f : FormulaCrua) : FormulaCrua := f.map (fun C => C.map ladoPrincipal)

/-- A fórmula completa: amarras seguidas da fórmula principal. -/
private def comUmSinal (f : FormulaCrua) : FormulaCrua := amarras f ++ principal f

/-- O corpo local da fórmula principal: dobra os ticks, transforma `litF` em `litT` com um tick
adicional e preserva os demais símbolos. -/
private def principalBody : LoopBody Simbolo Simbolo where
  emit
    | .litF => [.litT, .tick]
    | .tick => [.tick, .tick]
    | .litT => [.litT]
    | s => [s]
  cost _ := 2
  emit_length_le_cost := by
    intro s
    cases s <;> simp

/-- A duplicação dos ticks de um índice. -/
private theorem flatMap_ticks_principal (i : ℕ) :
    (List.replicate i Simbolo.tick).flatMap principalBody.emit =
      List.replicate (2 * i) Simbolo.tick := by
  induction i with
  | zero => rfl
  | succ i ih =>
      rw [List.replicate_succ, List.flatMap_cons, ih]
      simp only [principalBody]
      rw [show 2 * (i + 1) = 2 + 2 * i by omega, List.replicate_add]
      rfl

/-- O laço local codifica o lado principal correspondente. -/
private theorem laco_ladoPrincipal (p : ℕ × Bool) :
    (codificaLiteral p).flatMap principalBody.emit = codificaLiteral (ladoPrincipal p) := by
  rcases p with ⟨i, b⟩
  cases b with
  | false =>
      change [Simbolo.litT, Simbolo.tick] ++
        (List.replicate i Simbolo.tick).flatMap principalBody.emit =
        Simbolo.litT :: List.replicate (2 * i + 1) Simbolo.tick
      rw [flatMap_ticks_principal]
      simp [List.replicate_succ]
  | true =>
      change [Simbolo.litT] ++ (List.replicate i Simbolo.tick).flatMap principalBody.emit =
        Simbolo.litT :: List.replicate (2 * i) Simbolo.tick
      rw [flatMap_ticks_principal]
      rfl

/-- A codificação de uma cláusula não vazia separa o primeiro lado. -/
private theorem codificaClausula_cons (p : ℕ × Bool) (C : List (ℕ × Bool)) :
    codificaClausula (p :: C) = codificaLiteral p ++ codificaClausula C := by
  simp [codificaClausula, List.append_assoc]

/-- O laço local comuta com a codificação das cláusulas principais. -/
private theorem laco_clausulaPrincipal (C : List (ℕ × Bool)) :
    (codificaClausula C).flatMap principalBody.emit = codificaClausula (C.map ladoPrincipal) := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      rw [codificaClausula_cons p C]
      simp only [List.map_cons]
      rw [codificaClausula_cons (ladoPrincipal p) (C.map ladoPrincipal),
        List.flatMap_append, laco_ladoPrincipal, ih]

/-- A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda. -/
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := by
  rw [fita_da_formula, fita_da_formula]
  simp [List.append_assoc]

/-- O laço local leva a fita original à fita principal. -/
private theorem laco_principal_fita (f : FormulaCrua) :
    (codificaSoFormula f).flatMap principalBody.emit = codificaSoFormula (principal f) := by
  induction f with
  | nil => rfl
  | cons C f ih =>
      simp only [principal, List.map_cons]
      rw [fita_cons, fita_cons, List.flatMap_append, laco_clausulaPrincipal, ih]
      simp only [principal]

/-- A fórmula principal tem TM2 polinomial, herdada do laço local. -/
noncomputable def principal_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula principal := by
  let M := boundedLoop_computableInPolyTime principalBody
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun (codificaSoFormula f)
  rw [laco_principal_fita] at h
  exact h

/-- A leitura nas letras novas determinada por uma leitura original. -/
private def leituraNova (x : ℕ → Bool) : ℕ → Bool :=
  fun j => if j % 2 = 0 then x (j / 2) else !x (j / 2)

/-- O valor na letra par é o valor original. -/
private theorem leituraNova_par (x : ℕ → Bool) (i : ℕ) : leituraNova x (2 * i) = x i := by
  simp [leituraNova]

/-- O valor na letra ímpar é o complemento do valor original. -/
private theorem leituraNova_impar (x : ℕ → Bool) (i : ℕ) :
    leituraNova x (2 * i + 1) = !x i := by
  simp [leituraNova, Nat.add_mod, Nat.mul_add_div]

/-- Uma amarra positiva é cumprida pela leitura complementar. -/
private theorem nome_amarraPos (x : ℕ → Bool) (i : ℕ) : ENome [amarraPos i] (leituraNova x) := by
  intro C hC
  rw [List.mem_singleton.mp hC]
  cases hx : x i with
  | false =>
      refine ⟨(2 * i + 1, true), ?_, ?_⟩
      · simp [amarraPos]
      · simp [leituraNova_impar, hx]
  | true =>
      refine ⟨(2 * i, true), ?_, ?_⟩
      · simp [amarraPos]
      · simp [leituraNova_par, hx]

/-- Uma amarra negativa é cumprida pela leitura complementar. -/
private theorem nome_amarraNeg (x : ℕ → Bool) (i : ℕ) : ENome [amarraNeg i] (leituraNova x) := by
  intro C hC
  rw [List.mem_singleton.mp hC]
  cases hx : x i with
  | false =>
      refine ⟨(2 * i, false), ?_, ?_⟩
      · simp [amarraNeg]
      · simp [leituraNova_par, hx]
  | true =>
      refine ⟨(2 * i + 1, false), ?_, ?_⟩
      · simp [amarraNeg]
      · simp [leituraNova_impar, hx]

/-- A parte principal de um Nome original é cumprida pela leitura complementar. -/
private theorem nome_principal_de_original {f : FormulaCrua} {x : ℕ → Bool}
    (hx : ENome f x) : ENome (principal f) (leituraNova x) := by
  intro D hD
  obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
  obtain ⟨p, hp, hpx⟩ := hx C hC
  refine ⟨ladoPrincipal p, List.mem_map.mpr ⟨p, hp, rfl⟩, ?_⟩
  rcases p with ⟨i, b⟩
  cases b with
  | false => simpa [ladoPrincipal, indicePrincipal, leituraNova_impar] using hpx
  | true => simpa [ladoPrincipal, indicePrincipal, leituraNova_par] using hpx

/-- Um Nome da fórmula original produz um Nome da fórmula transformada. -/
private theorem nome_comUmSinal_de_original {f : FormulaCrua} {x : ℕ → Bool}
    (hx : ENome f x) : ENome (comUmSinal f) (leituraNova x) := by
  intro D hD
  rcases List.mem_append.mp hD with hA | hP
  · obtain ⟨p, hp, hD'⟩ := List.mem_flatMap.mp hA
    rcases List.mem_cons.mp hD' with rfl | hD'
    · exact nome_amarraPos x p.1 _ List.mem_cons_self
    · rw [List.mem_singleton.mp hD']
      exact nome_amarraNeg x p.1 _ List.mem_cons_self
  · exact nome_principal_de_original hx D hP

/-- Um Nome da fórmula transformada restringe-se a um Nome da fórmula original. -/
private theorem nome_original_de_comUmSinal {f : FormulaCrua} {y : ℕ → Bool}
    (hy : ENome (comUmSinal f) y) : ENome f (fun i => y (2 * i)) := by
  intro C hC
  have hPg : C.map ladoPrincipal ∈ comUmSinal f :=
    List.mem_append.mpr (Or.inr (List.mem_map.mpr ⟨C, hC, rfl⟩))
  obtain ⟨q, hq, hqy⟩ := hy _ hPg
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hq
  refine ⟨p, hp, ?_⟩
  rcases p with ⟨i, b⟩
  cases b with
  | true => simpa [ladoPrincipal, indicePrincipal] using hqy
  | false =>
      have hPr : y (2 * i + 1) = true := by
        simpa [ladoPrincipal, indicePrincipal] using hqy
      have hpFlat : (i, false) ∈ f.flatten := List.mem_flatten.mpr ⟨C, hC, hp⟩
      have hAg : amarraNeg i ∈ comUmSinal f := by
        apply List.mem_append.mpr
        apply Or.inl
        apply List.mem_flatMap.mpr
        exact ⟨(i, false), hpFlat, by simp [amarrasDe]⟩
      obtain ⟨r, hr, hry⟩ := hy _ hAg
      simp [amarraNeg] at hr
      rcases hr with rfl | rfl
      · exact hry
      · rw [hPr] at hry
        exact Bool.noConfusion hry

/-- A transformação preserva exatamente a satisfação. -/
private theorem satcru_comUmSinal (f : FormulaCrua) : SATcru (comUmSinal f) ↔ SATcru f := by
  rw [satcru_sse_tem_nome, satcru_sse_tem_nome]
  constructor
  · rintro ⟨y, hy⟩
    exact ⟨fun i => y (2 * i), nome_original_de_comUmSinal hy⟩
  · rintro ⟨x, hx⟩
    exact ⟨leituraNova x, nome_comUmSinal_de_original hx⟩

/-- Na faixa de largura três, toda cláusula da imagem tem até três lados de um sinal só. -/
private theorem comUmSinal_tresLados (f : FormulaCrua)
    (h : ∀ C ∈ f, C.length ≤ 3) : TresLadosDeUmSinal (comUmSinal f) := by
  intro D hD
  rcases List.mem_append.mp hD with hA | hP
  · obtain ⟨p, hp, hD'⟩ := List.mem_flatMap.mp hA
    simp [amarrasDe] at hD'
    rcases hD' with rfl | rfl
    · simp [amarraPos, UmSinal]
    · simp [amarraNeg, UmSinal]
  · obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hP
    refine ⟨by simpa using h C hC, ?_⟩
    left
    intro q hq
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hq
    rfl

/-- A palavra das duas amarras de índice `i`. -/
private def codificaAmarras (i : ℕ) : List Simbolo :=
  codificaClausula (amarraPos i) ++ codificaClausula (amarraNeg i)

/-- O destino de cada uma das quatro transferências entre contadores. -/
private inductive DestinoAmarras : Type
  | primeiro | segundo | terceiro | quarto
  deriving DecidableEq, Fintype

/-- O próximo símbolo já lido fica no destino, ou `none` no fim da entrada. -/
private abbrev DestinoComCauda := DestinoAmarras × Option Simbolo

/-- Controle finito da leitura dos índices e da emissão das amarras. -/
inductive AmarrasLabel : Type
  | inicio | ticks | incrementa | comeca (proximo : Option Simbolo)
  | dobra (origem : Bool) (destino : DestinoComCauda)
  | tickUm (origem : Bool) (destino : DestinoComCauda)
  | tickDois (origem : Bool) (destino : DestinoComCauda)
  | incrementaDobra (origem : Bool) (destino : DestinoComCauda)
  | depoisDobra (destino : DestinoComCauda)
  | emiteLitTDois (proximo : Option Simbolo)
  | emiteExtraPos (proximo : Option Simbolo) | emiteFimCPos (proximo : Option Simbolo)
  | emiteLitFUm (proximo : Option Simbolo) | emiteLitFDois (proximo : Option Simbolo)
  | emiteExtraNeg (proximo : Option Simbolo) | emiteFimCNeg (proximo : Option Simbolo)
  | limpa (proximo : Option Simbolo) | termina (proximo : Option Simbolo) | fim
  deriving DecidableEq, Fintype

/-- Depois de emitir uma amarra, um marcador inicia outro índice e os demais símbolos são lidos. -/
private def despachaAmarras : Simbolo → AmarrasLabel
  | .litT => .ticks
  | .litF => .ticks
  | _ => .inicio

/-- Máquina das amarras com dois contadores alternados e sem fitas de trabalho. -/
def amarrasProgram : Program Simbolo Simbolo where
  Label := AmarrasLabel
  main := .inicio
  op
    | .inicio => .popInput .fim (fun s => despachaAmarras s)
    | .ticks => .popInput (.comeca none) fun
        | .tick => .incrementa
        | s => .comeca (some s)
    | .incrementa => .inc₁ .ticks
    | .comeca proximo => .pushOutput .litT (.dobra false (.primeiro, proximo))
    | .dobra false destino => .dec₁ (.depoisDobra destino) (.tickUm false destino)
    | .dobra true destino => .dec₂ (.depoisDobra destino) (.tickUm true destino)
    | .tickUm origem destino => .pushOutput .tick (.tickDois origem destino)
    | .tickDois origem destino => .pushOutput .tick (.incrementaDobra origem destino)
    | .incrementaDobra false destino => .inc₂ (.dobra false destino)
    | .incrementaDobra true destino => .inc₁ (.dobra true destino)
    | .depoisDobra (.primeiro, proximo) => .jump (.emiteLitTDois proximo)
    | .depoisDobra (.segundo, proximo) => .jump (.emiteExtraPos proximo)
    | .depoisDobra (.terceiro, proximo) => .jump (.emiteLitFDois proximo)
    | .depoisDobra (.quarto, proximo) => .jump (.emiteExtraNeg proximo)
    | .emiteLitTDois proximo => .pushOutput .litT (.dobra true (.segundo, proximo))
    | .emiteExtraPos proximo => .pushOutput .tick (.emiteFimCPos proximo)
    | .emiteFimCPos proximo => .pushOutput .fimC (.emiteLitFUm proximo)
    | .emiteLitFUm proximo => .pushOutput .litF (.dobra false (.terceiro, proximo))
    | .emiteLitFDois proximo => .pushOutput .litF (.dobra true (.quarto, proximo))
    | .emiteExtraNeg proximo => .pushOutput .tick (.emiteFimCNeg proximo)
    | .emiteFimCNeg proximo => .pushOutput .fimC (.limpa proximo)
    | .limpa proximo => .dec₁ (.termina proximo) (.limpa proximo)
    | .termina none => .jump .fim
    | .termina (some s) => .jump (despachaAmarras s)
    | .fim => .halt

/-- Configuração com dois contadores, sem trabalho e com buffer e bit de teste explícitos. -/
def amarrasCfg (rotulo : AmarrasLabel) (entrada saida : List Simbolo)
    (contadorUm contadorDois : List Unit) (buffer : Option Simbolo := none)
    (teste : Bool := false) : BuilderCfg amarrasProgram :=
  { initialCfg amarrasProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contadorUm
    counter₂ := contadorDois }

private theorem amarras_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private def amarras_evals {c d : BuilderCfg amarrasProgram} {n : ℕ}
    (h : (flip Option.bind (step amarrasProgram))^[n] (some c) = some d) :
    EvalsToInTime (step amarrasProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩

/-- Acrescentar uma unidade ao fim de um bloco unário dá o bloco sucessor. -/
private theorem replicate_mais_um {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := by
  simp [List.replicate_succ', List.append_assoc]

/-- Um tick comuta com um bloco unário de ticks, mantendo o sufixo. -/
private theorem tick_replicate_cons (n : ℕ) (rest : List Simbolo) :
    Simbolo.tick :: (List.replicate n Simbolo.tick ++ rest) =
      List.replicate n Simbolo.tick ++ Simbolo.tick :: rest := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [List.replicate_succ, List.cons_append]
      rw [ih]

/-! A leitura e a emissão funcional das amarras. -/
mutual
  private def amarrasInicio : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .litT => amarrasTicks 0 rest saida
        | .litF => amarrasTicks 0 rest saida
        | _ => amarrasInicio rest saida

  private def amarrasTicks (i : ℕ) : List Simbolo → List Simbolo → List Simbolo
    | [], saida => (codificaAmarras i).reverse ++ saida
    | s :: rest, saida =>
        match s with
        | .tick => amarrasTicks (i + 1) rest saida
        | .litT => amarrasTicks 0 rest ((codificaAmarras i).reverse ++ saida)
        | .litF => amarrasTicks 0 rest ((codificaAmarras i).reverse ++ saida)
        | _ => amarrasInicio rest ((codificaAmarras i).reverse ++ saida)
end

/-- A palavra reversa produzida pela leitura completa das amarras. -/
private def amarrasNaFita (entrada : List Simbolo) : List Simbolo := amarrasInicio entrada []

/-- Transferir o primeiro contador ao segundo emite dois ticks por unidade. -/
private theorem dobra12_eval (destino : DestinoComCauda) (i : ℕ) (rest saida : List Simbolo)
    (c2 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step amarrasProgram))^[4 * i + 1]
      (some (amarrasCfg (.dobra false destino) rest saida (List.replicate i ()) c2 buffer teste)) =
      some (amarrasCfg (.depoisDobra destino) rest
        (List.replicate (2 * i) Simbolo.tick ++ saida) [] (List.replicate i () ++ c2) buffer) := by
  induction i generalizing c2 saida teste with
  | zero => rfl
  | succ i ih =>
      have h4 : (flip Option.bind (step amarrasProgram))^[4]
          (some (amarrasCfg (.dobra false destino) rest saida (List.replicate (i + 1) ())
            c2 buffer teste)) =
          some (amarrasCfg (.dobra false destino) rest
            (Simbolo.tick :: Simbolo.tick :: saida) (List.replicate i ()) (() :: c2)
            buffer true) := by
        simp only [List.replicate_succ]
        rfl
      have h := amarras_compor (flip Option.bind (step amarrasProgram)) h4
        (ih (Simbolo.tick :: Simbolo.tick :: saida) (() :: c2) true)
      have hclock : (4 * i + 1) + 4 = 4 * (i + 1) + 1 := by omega
      rw [hclock] at h
      have hc : List.replicate i () ++ () :: c2 = List.replicate (i + 1) () ++ c2 :=
        replicate_mais_um i () c2
      have ht : List.replicate (2 * i) Simbolo.tick ++ Simbolo.tick :: Simbolo.tick :: saida =
          List.replicate (2 * (i + 1)) Simbolo.tick ++ saida := by
        rw [show 2 * (i + 1) = 2 * i + 2 by omega, List.replicate_add]
        simp [List.append_assoc]
      rw [hc, ht] at h
      exact h

/-- Transferir o segundo contador ao primeiro emite dois ticks por unidade. -/
private theorem dobra21_eval (destino : DestinoComCauda) (i : ℕ) (rest saida : List Simbolo)
    (c1 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step amarrasProgram))^[4 * i + 1]
      (some (amarrasCfg (.dobra true destino) rest saida c1 (List.replicate i ()) buffer teste)) =
      some (amarrasCfg (.depoisDobra destino) rest
        (List.replicate (2 * i) Simbolo.tick ++ saida) (List.replicate i () ++ c1) [] buffer) := by
  induction i generalizing c1 saida teste with
  | zero => rfl
  | succ i ih =>
      have h4 : (flip Option.bind (step amarrasProgram))^[4]
          (some (amarrasCfg (.dobra true destino) rest saida c1 (List.replicate (i + 1) ())
            buffer teste)) =
          some (amarrasCfg (.dobra true destino) rest
            (Simbolo.tick :: Simbolo.tick :: saida) (() :: c1) (List.replicate i ())
            buffer true) := by
        simp only [List.replicate_succ]
        rfl
      have h := amarras_compor (flip Option.bind (step amarrasProgram)) h4
        (ih (Simbolo.tick :: Simbolo.tick :: saida) (() :: c1) true)
      have hclock : (4 * i + 1) + 4 = 4 * (i + 1) + 1 := by omega
      rw [hclock] at h
      have hc : List.replicate i () ++ () :: c1 = List.replicate (i + 1) () ++ c1 :=
        replicate_mais_um i () c1
      have ht : List.replicate (2 * i) Simbolo.tick ++ Simbolo.tick :: Simbolo.tick :: saida =
          List.replicate (2 * (i + 1)) Simbolo.tick ++ saida := by
        rw [show 2 * (i + 1) = 2 * i + 2 by omega, List.replicate_add]
        simp [List.append_assoc]
      rw [hc, ht] at h
      exact h

/-- A limpeza final esvazia o primeiro contador e devolve o bit de teste a falso. -/
private theorem amarras_limpa_eval (proximo : Option Simbolo) (i : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step amarrasProgram))^[i + 1]
      (some (amarrasCfg (.limpa proximo) rest saida (List.replicate i ()) [] buffer teste)) =
      some (amarrasCfg (.termina proximo) rest saida [] [] buffer) := by
  induction i generalizing teste with
  | zero => rfl
  | succ i ih =>
      have h1 : (flip Option.bind (step amarrasProgram))^[1]
          (some (amarrasCfg (.limpa proximo) rest saida (List.replicate (i + 1) ()) []
            buffer teste)) =
          some (amarrasCfg (.limpa proximo) rest saida (List.replicate i ()) [] buffer true) := by
        simp only [List.replicate_succ]
        rfl
      exact amarras_compor (flip Option.bind (step amarrasProgram)) h1 (ih true)

/-- A emissão completa das duas amarras de índice `i`, antes da limpeza do contador restante. -/
private def amarras_emite_run (i : ℕ) (proximo : Option Simbolo) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    EvalsToInTime (step amarrasProgram)
      (amarrasCfg (.comeca proximo) rest saida (List.replicate i ()) [] buffer)
      (some (amarrasCfg (.limpa proximo) rest ((codificaAmarras i).reverse ++ saida)
        (List.replicate i ()) [] buffer))
      (20 * i + 20) := by
  have h0 : (flip Option.bind (step amarrasProgram))^[1]
      (some (amarrasCfg (.comeca proximo) rest saida (List.replicate i ()) [] buffer)) =
      some (amarrasCfg (.dobra false (.primeiro, proximo)) rest (Simbolo.litT :: saida)
        (List.replicate i ()) [] buffer) := by rfl
  have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
    (amarras_evals h0)
    (amarras_evals (dobra12_eval (.primeiro, proximo) i rest (Simbolo.litT :: saida) [] buffer false))
  simp only [List.append_nil] at h01
  have hM1 : (flip Option.bind (step amarrasProgram))^[2]
      (some (amarrasCfg (.depoisDobra (.primeiro, proximo)) rest
        (List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida) []
        (List.replicate i ()) buffer)) =
      some (amarrasCfg (.dobra true (.segundo, proximo)) rest
        (Simbolo.litT :: List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida) []
        (List.replicate i ()) buffer) := by rfl
  have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hM1)
  have h12 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02
    (amarras_evals (dobra21_eval (.segundo, proximo) i rest
      (Simbolo.litT :: List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
      [] buffer false))
  simp only [List.append_nil] at h12
  have hM2 : (flip Option.bind (step amarrasProgram))^[4]
      (some (amarrasCfg (.depoisDobra (.segundo, proximo)) rest
        (List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
          List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
        (List.replicate i ()) [] buffer)) =
      some (amarrasCfg (.dobra false (.terceiro, proximo)) rest
        (Simbolo.litF :: Simbolo.fimC :: Simbolo.tick ::
          List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
            List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
        (List.replicate i ()) [] buffer) := by rfl
  have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h12
    (by simpa [List.append_assoc] using amarras_evals hM2)
  have h23 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
    (by simpa [List.append_assoc] using amarras_evals (dobra12_eval (.terceiro, proximo) i rest
      (Simbolo.litF :: Simbolo.fimC :: Simbolo.tick ::
        List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
          List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
      [] buffer false))
  have hM3 : (flip Option.bind (step amarrasProgram))^[2]
      (some (amarrasCfg (.depoisDobra (.terceiro, proximo)) rest
        (List.replicate (2 * i) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC :: Simbolo.tick ::
          List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
            List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
        [] (List.replicate i ()) buffer)) =
      some (amarrasCfg (.dobra true (.quarto, proximo)) rest
        (Simbolo.litF :: List.replicate (2 * i) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
          Simbolo.tick :: List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
            List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
        [] (List.replicate i ()) buffer) := by rfl
  have h04 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h23
    (by simpa [List.append_assoc] using amarras_evals hM3)
  have h34 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h04
    (by simpa [List.append_assoc] using amarras_evals (dobra21_eval (.quarto, proximo) i rest
      (Simbolo.litF :: List.replicate (2 * i) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
        Simbolo.tick :: List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
          List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
      [] buffer false))
  have hM4 : (flip Option.bind (step amarrasProgram))^[3]
      (some (amarrasCfg (.depoisDobra (.quarto, proximo)) rest
        (List.replicate (2 * i) Simbolo.tick ++ Simbolo.litF ::
          List.replicate (2 * i) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC :: Simbolo.tick ::
            List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
              List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
        (List.replicate i ()) [] buffer)) =
      some (amarrasCfg (.limpa proximo) rest
        (Simbolo.fimC :: Simbolo.tick :: List.replicate (2 * i) Simbolo.tick ++ Simbolo.litF ::
          List.replicate (2 * i) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC :: Simbolo.tick ::
            List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT ::
              List.replicate (2 * i) Simbolo.tick ++ Simbolo.litT :: saida)
        (List.replicate i ()) [] buffer) := by rfl
  have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h34
    (by simpa [List.append_assoc] using amarras_evals hM4)
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [codificaAmarras, codificaClausula, amarraPos, amarraNeg, codificaLiteral,
      List.reverse_append, List.reverse_replicate, List.replicate_succ, List.append_assoc,
      tick_replicate_cons] using h.evals_in_steps
  · apply h.steps_le_m.trans
    omega

attribute [simp] amarrasInicio amarrasTicks

/-! A recursão total consome um símbolo ou inicia a emissão do bloco já contado. -/
mutual
  private def amarrasInicio_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step amarrasProgram)
        (amarrasCfg .inicio entrada saida [] [] buffer)
        (some (haltCfg amarrasProgram (amarrasInicio entrada saida)))
        (24 * entrada.length + 24) := by
    cases entrada with
    | nil =>
        exact ⟨⟨2, by simp [amarrasCfg, amarrasProgram, initialCfg, haltCfg, step, stepOp, flip]⟩,
          by simp⟩
    | cons s rest =>
        cases s with
        | litT =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.litT :: rest) saida [] [] buffer)) =
                some (amarrasCfg .ticks rest saida [] [] (some Simbolo.litT)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasTicks_run 0 rest saida (some Simbolo.litT))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litF =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.litF :: rest) saida [] [] buffer)) =
                some (amarrasCfg .ticks rest saida [] [] (some Simbolo.litF)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasTicks_run 0 rest saida (some Simbolo.litF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | zero =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.zero :: rest) saida [] [] buffer)) =
                some (amarrasCfg .inicio rest saida [] [] (some Simbolo.zero)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasInicio_run rest saida (some Simbolo.zero))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | um =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.um :: rest) saida [] [] buffer)) =
                some (amarrasCfg .inicio rest saida [] [] (some Simbolo.um)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasInicio_run rest saida (some Simbolo.um))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | tick =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.tick :: rest) saida [] [] buffer)) =
                some (amarrasCfg .inicio rest saida [] [] (some Simbolo.tick)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasInicio_run rest saida (some Simbolo.tick))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimC =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.fimC :: rest) saida [] [] buffer)) =
                some (amarrasCfg .inicio rest saida [] [] (some Simbolo.fimC)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasInicio_run rest saida (some Simbolo.fimC))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimF =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.fimF :: rest) saida [] [] buffer)) =
                some (amarrasCfg .inicio rest saida [] [] (some Simbolo.fimF)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasInicio_run rest saida (some Simbolo.fimF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | sep =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .inicio (Simbolo.sep :: rest) saida [] [] buffer)) =
                some (amarrasCfg .inicio rest saida [] [] (some Simbolo.sep)) := by rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarrasInicio_run rest saida (some Simbolo.sep))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega

  private def amarrasTicks_run (i : ℕ) (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step amarrasProgram)
        (amarrasCfg .ticks entrada saida (List.replicate i ()) [] buffer)
        (some (haltCfg amarrasProgram (amarrasTicks i entrada saida)))
        (22 * i + 24 * entrada.length + 24) := by
    cases entrada with
    | nil =>
        have h1 : (flip Option.bind (step amarrasProgram))^[1]
            (some (amarrasCfg .ticks [] saida (List.replicate i ()) [] buffer)) =
            some (amarrasCfg (.comeca none) [] saida (List.replicate i ()) [] none) := by rfl
        have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
          (amarras_evals h1) (amarras_emite_run i none [] saida none)
        have hL := amarras_limpa_eval none i [] ((codificaAmarras i).reverse ++ saida) none false
        have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
        have hT : (flip Option.bind (step amarrasProgram))^[2]
            (some (amarrasCfg (.termina none) [] ((codificaAmarras i).reverse ++ saida)
              [] [] none)) =
            some (haltCfg amarrasProgram ((codificaAmarras i).reverse ++ saida)) := by rfl
        have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
        refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
        apply h.steps_le_m.trans
        omega
    | cons s rest =>
        cases s with
        | tick =>
            have h2 : (flip Option.bind (step amarrasProgram))^[2]
                (some (amarrasCfg .ticks (Simbolo.tick :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg .ticks rest saida (List.replicate (i + 1) ()) []
                  (some Simbolo.tick)) := by
              simp only [List.replicate_succ]
              rfl
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h2) (amarrasTicks_run (i + 1) rest saida (some Simbolo.tick))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litT =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .ticks (Simbolo.litT :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg (.comeca (some Simbolo.litT)) rest saida (List.replicate i ()) []
                  (some Simbolo.litT)) := by rfl
            have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarras_emite_run i (some Simbolo.litT) rest saida
                (some Simbolo.litT))
            have hL := amarras_limpa_eval (some Simbolo.litT) i rest
              ((codificaAmarras i).reverse ++ saida) (some Simbolo.litT) false
            have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
            have hT : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg (.termina (some Simbolo.litT)) rest
                  ((codificaAmarras i).reverse ++ saida) [] [] (some Simbolo.litT))) =
                some (amarrasCfg .ticks rest ((codificaAmarras i).reverse ++ saida) [] []
                  (some Simbolo.litT)) := by rfl
            have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
              (amarrasTicks_run 0 rest ((codificaAmarras i).reverse ++ saida) (some Simbolo.litT))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litF =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .ticks (Simbolo.litF :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg (.comeca (some Simbolo.litF)) rest saida (List.replicate i ()) []
                  (some Simbolo.litF)) := by rfl
            have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarras_emite_run i (some Simbolo.litF) rest saida
                (some Simbolo.litF))
            have hL := amarras_limpa_eval (some Simbolo.litF) i rest
              ((codificaAmarras i).reverse ++ saida) (some Simbolo.litF) false
            have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
            have hT : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg (.termina (some Simbolo.litF)) rest
                  ((codificaAmarras i).reverse ++ saida) [] [] (some Simbolo.litF))) =
                some (amarrasCfg .ticks rest ((codificaAmarras i).reverse ++ saida) [] []
                  (some Simbolo.litF)) := by rfl
            have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
              (amarrasTicks_run 0 rest ((codificaAmarras i).reverse ++ saida) (some Simbolo.litF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | zero =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .ticks (Simbolo.zero :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg (.comeca (some Simbolo.zero)) rest saida (List.replicate i ()) []
                  (some Simbolo.zero)) := by rfl
            have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarras_emite_run i (some Simbolo.zero) rest saida
                (some Simbolo.zero))
            have hL := amarras_limpa_eval (some Simbolo.zero) i rest
              ((codificaAmarras i).reverse ++ saida) (some Simbolo.zero) false
            have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
            have hT : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg (.termina (some Simbolo.zero)) rest
                  ((codificaAmarras i).reverse ++ saida) [] [] (some Simbolo.zero))) =
                some (amarrasCfg .inicio rest ((codificaAmarras i).reverse ++ saida) [] []
                  (some Simbolo.zero)) := by rfl
            have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
              (amarrasInicio_run rest ((codificaAmarras i).reverse ++ saida) (some Simbolo.zero))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | um =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .ticks (Simbolo.um :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg (.comeca (some Simbolo.um)) rest saida (List.replicate i ()) []
                  (some Simbolo.um)) := by rfl
            have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarras_emite_run i (some Simbolo.um) rest saida
                (some Simbolo.um))
            have hL := amarras_limpa_eval (some Simbolo.um) i rest
              ((codificaAmarras i).reverse ++ saida) (some Simbolo.um) false
            have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
            have hT : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg (.termina (some Simbolo.um)) rest
                  ((codificaAmarras i).reverse ++ saida) [] [] (some Simbolo.um))) =
                some (amarrasCfg .inicio rest ((codificaAmarras i).reverse ++ saida) [] []
                  (some Simbolo.um)) := by rfl
            have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
              (amarrasInicio_run rest ((codificaAmarras i).reverse ++ saida) (some Simbolo.um))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimC =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .ticks (Simbolo.fimC :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg (.comeca (some Simbolo.fimC)) rest saida (List.replicate i ()) []
                  (some Simbolo.fimC)) := by rfl
            have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarras_emite_run i (some Simbolo.fimC) rest saida
                (some Simbolo.fimC))
            have hL := amarras_limpa_eval (some Simbolo.fimC) i rest
              ((codificaAmarras i).reverse ++ saida) (some Simbolo.fimC) false
            have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
            have hT : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg (.termina (some Simbolo.fimC)) rest
                  ((codificaAmarras i).reverse ++ saida) [] [] (some Simbolo.fimC))) =
                some (amarrasCfg .inicio rest ((codificaAmarras i).reverse ++ saida) [] []
                  (some Simbolo.fimC)) := by rfl
            have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
              (amarrasInicio_run rest ((codificaAmarras i).reverse ++ saida) (some Simbolo.fimC))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimF =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .ticks (Simbolo.fimF :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg (.comeca (some Simbolo.fimF)) rest saida (List.replicate i ()) []
                  (some Simbolo.fimF)) := by rfl
            have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarras_emite_run i (some Simbolo.fimF) rest saida
                (some Simbolo.fimF))
            have hL := amarras_limpa_eval (some Simbolo.fimF) i rest
              ((codificaAmarras i).reverse ++ saida) (some Simbolo.fimF) false
            have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
            have hT : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg (.termina (some Simbolo.fimF)) rest
                  ((codificaAmarras i).reverse ++ saida) [] [] (some Simbolo.fimF))) =
                some (amarrasCfg .inicio rest ((codificaAmarras i).reverse ++ saida) [] []
                  (some Simbolo.fimF)) := by rfl
            have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
              (amarrasInicio_run rest ((codificaAmarras i).reverse ++ saida) (some Simbolo.fimF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | sep =>
            have h1 : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg .ticks (Simbolo.sep :: rest) saida (List.replicate i ()) []
                  buffer)) =
                some (amarrasCfg (.comeca (some Simbolo.sep)) rest saida (List.replicate i ()) []
                  (some Simbolo.sep)) := by rfl
            have h01 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _
              (amarras_evals h1) (amarras_emite_run i (some Simbolo.sep) rest saida
                (some Simbolo.sep))
            have hL := amarras_limpa_eval (some Simbolo.sep) i rest
              ((codificaAmarras i).reverse ++ saida) (some Simbolo.sep) false
            have h02 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h01 (amarras_evals hL)
            have hT : (flip Option.bind (step amarrasProgram))^[1]
                (some (amarrasCfg (.termina (some Simbolo.sep)) rest
                  ((codificaAmarras i).reverse ++ saida) [] [] (some Simbolo.sep))) =
                some (amarrasCfg .inicio rest ((codificaAmarras i).reverse ++ saida) [] []
                  (some Simbolo.sep)) := by rfl
            have h03 := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h02 (amarras_evals hT)
            have h := EvalsToInTime.trans (step amarrasProgram) _ _ _ _ _ h03
              (amarrasInicio_run rest ((codificaAmarras i).reverse ++ saida) (some Simbolo.sep))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
end

/-- Execução total da leitura reversa das amarras. -/
private def amarrasNaFita_run (entrada : List Simbolo) :
    EvalsToInTime (step amarrasProgram)
      (initialCfg amarrasProgram entrada)
      (some (haltCfg amarrasProgram (amarrasNaFita entrada)))
      (24 * entrada.length + 24) := by
  exact amarrasInicio_run entrada [] none

/-- A cabeça da continuação não é um tick. -/
private def CabecaNaoTick : List Simbolo → Prop
  | [] => True
  | s :: _ => s ≠ Simbolo.tick

/-- Depois de um bloco de ticks, a máquina funcional emite o reverso das amarras do índice. -/
private theorem amarrasTicks_replicate (j i : ℕ) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    amarrasTicks j (List.replicate i Simbolo.tick ++ rest) saida =
      amarrasInicio rest ((codificaAmarras (j + i)).reverse ++ saida) := by
  induction i generalizing j saida with
  | zero =>
      cases rest with
      | nil => simp
      | cons s rest => cases s <;> simp_all [CabecaNaoTick]
  | succ i ih =>
      calc
        amarrasTicks j (List.replicate (i + 1) Simbolo.tick ++ rest) saida =
            amarrasTicks (j + 1) (List.replicate i Simbolo.tick ++ rest) saida := by
              simp [List.replicate_succ]
        _ = amarrasInicio rest ((codificaAmarras (j + 1 + i)).reverse ++ saida) := ih (j + 1) saida
        _ = amarrasInicio rest ((codificaAmarras (j + (i + 1))).reverse ++ saida) := by
              have hji : j + 1 + i = j + (i + 1) := by omega
              rw [hji]

/-- Um literal lido acrescenta o reverso de suas duas amarras à saída. -/
private theorem amarras_lado (p : ℕ × Bool) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    amarrasInicio (codificaLiteral p ++ rest) saida =
      amarrasInicio rest ((codificaAmarras p.1).reverse ++ saida) := by
  rcases p with ⟨i, b⟩
  have hT := amarrasTicks_replicate 0 i rest saida h
  cases b <;> simpa [codificaLiteral, List.append_assoc] using hT

/-- Uma lista de literais seguida da continuação não começa por tick. -/
private theorem cabecaNaoTick_lados (lados : List (ℕ × Bool)) (rest : List Simbolo)
    (h : CabecaNaoTick rest) : CabecaNaoTick (lados.flatMap codificaLiteral ++ rest) := by
  cases lados with
  | nil => exact h
  | cons p lados =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [CabecaNaoTick, codificaLiteral]

/-- Uma sequência de literais produz o reverso da concatenação de suas amarras. -/
private theorem amarras_lados (lados : List (ℕ × Bool)) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    amarrasInicio (lados.flatMap codificaLiteral ++ rest) saida =
      amarrasInicio rest ((lados.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida) := by
  induction lados generalizing saida with
  | nil => simp
  | cons p lados ih =>
      calc
        amarrasInicio ((p :: lados).flatMap codificaLiteral ++ rest) saida =
            amarrasInicio (lados.flatMap codificaLiteral ++ rest)
              ((codificaAmarras p.1).reverse ++ saida) := by
              simpa [List.append_assoc] using
                amarras_lado p (lados.flatMap codificaLiteral ++ rest) saida
                  (cabecaNaoTick_lados lados rest h)
        _ = amarrasInicio rest
              ((lados.flatMap (fun q => codificaAmarras q.1)).reverse ++
                (codificaAmarras p.1).reverse ++ saida) := by
              simpa only [List.append_assoc] using ih ((codificaAmarras p.1).reverse ++ saida)
        _ = amarrasInicio rest
              (((p :: lados).flatMap (fun q => codificaAmarras q.1)).reverse ++ saida) := by
              simp [List.reverse_append, List.append_assoc]

/-- Na fita canônica, a leitura produz o reverso de todas as amarras. -/
private theorem amarras_formula (f : FormulaCrua) (saida : List Simbolo) :
    amarrasInicio (codificaSoFormula f) saida =
      (f.flatten.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida := by
  induction f generalizing saida with
  | nil =>
      rw [fita_da_formula]
      simp
  | cons C f ih =>
      calc
        amarrasInicio (codificaSoFormula (C :: f)) saida =
            amarrasInicio (C.flatMap codificaLiteral ++ Simbolo.fimC :: codificaSoFormula f) saida := by
              rw [fita_cons]
              simp [codificaClausula, List.append_assoc]
        _ = amarrasInicio (Simbolo.fimC :: codificaSoFormula f)
              ((C.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida) :=
              amarras_lados C _ saida (by simp [CabecaNaoTick])
        _ = amarrasInicio (codificaSoFormula f)
              ((C.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida) := by simp
        _ = (f.flatten.flatMap (fun p => codificaAmarras p.1)).reverse ++
              ((C.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida) := ih _
        _ = ((C :: f).flatten.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida := by
              simp [List.reverse_append, List.append_assoc]

/-- A formação das duplas de amarras comuta com `flatMap`. -/
private theorem flatMap_amarrasDe (lados : List (ℕ × Bool)) :
    (lados.flatMap amarrasDe).flatMap codificaClausula =
      lados.flatMap (fun p => codificaAmarras p.1) := by
  induction lados with
  | nil => rfl
  | cons p lados ih =>
      simp [amarrasDe, codificaAmarras, List.append_assoc, ih]

/-- O corpo das amarras é a concatenação das palavras de cada letra. -/
private theorem flatMap_amarras (f : FormulaCrua) :
    (amarras f).flatMap codificaClausula = f.flatten.flatMap (fun p => codificaAmarras p.1) := by
  exact flatMap_amarrasDe f.flatten

/-- A palavra produzida pela máquina é o reverso do corpo canônico das amarras. -/
private theorem amarrasNaFita_canonica (f : FormulaCrua) :
    amarrasNaFita (codificaSoFormula f) = ((amarras f).flatMap codificaClausula).reverse := by
  rw [amarrasNaFita, amarras_formula, flatMap_amarras]
  simp

/-- A leitura reversa das amarras tem TM2 de tempo linear. -/
noncomputable def amarrasReversa_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f => amarrasNaFita (codificaSoFormula f)) := by
  let tempo : Polynomial ℕ := 24 * Polynomial.X + 24
  refine
    { tm := compile amarrasProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro f
  have h := compile_evalsToInTime amarrasProgram (amarrasNaFita_run (codificaSoFormula f))
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile amarrasProgram)
      (codificaSoFormula f) (some (amarrasNaFita (codificaSoFormula f)))
      (24 * (codificaSoFormula f).length + 24) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X]

/-- O corpo canônico das amarras tem TM2 polinomial após a reversão. -/
noncomputable def amarras_corpo_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f => (amarras f).flatMap codificaClausula) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    amarrasReversa_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo))
  let C := Classical.choice C0
  exact trocaSaida C (fun f => by
    simp [amarrasNaFita_canonica])

/-- A concatenação dos corpos das amarras com a fita principal é a fita da fórmula completa. -/
private theorem fita_comUmSinal (f : FormulaCrua) :
    codificaSoFormula (comUmSinal f) =
      (amarras f).flatMap codificaClausula ++ codificaSoFormula (principal f) := by
  rw [fita_da_formula, fita_da_formula]
  simp [comUmSinal, List.flatMap_append, List.append_assoc]

/-- A fórmula completa tem TM2 polinomial pela concatenação das duas construções. -/
noncomputable def comUmSinal_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula comUmSinal := by
  let P : TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaSoFormula (principal f)) :=
    trocaSaida principal_computaEmTempoPolinomial (fun _ => rfl)
  let J := junta amarras_corpo_computaEmTempoPolinomial P
  exact trocaSaida J (fun f => (fita_comUmSinal f).symm)

/-- Existe a passada polinomial que preserva SAT e dá um sinal só na faixa de largura três. -/
theorem a_passada_de_um_sinal : PassadaDeUmSinal := by
  exact ⟨comUmSinal, ⟨comUmSinal_computaEmTempoPolinomial⟩,
    comUmSinal_tresLados, satcru_comUmSinal⟩

end TGLExt.APassadaDeUmSinal
