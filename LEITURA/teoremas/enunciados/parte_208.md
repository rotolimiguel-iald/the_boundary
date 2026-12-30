<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 208 of 224 · parte 208 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_207.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_209.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      Turing.TM2Comp.boolEncoding (fun p => temDoisIDs p.2.1) := …
```

**def** `TGLExt.RamoInertePosfix.removeBloco_run`

> Remoção de um bloco arbitrário sem separador, usando a máquina já verificada.

```lean
def removeBloco_run (A R : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    EvalsToInTime (step FolhaPosfixNaFita.programaRemove)
      (initialCfg FolhaPosfixNaFita.programaRemove (A ++ .separador :: R))
      (some (haltCfg FolhaPosfixNaFita.programaRemove R))
      (A.length + 3 * R.length + 4) := …
```

**theorem** `TGLExt.RamoInertePosfix.codigoInstrucao_semSeparador` (proof elided · prova elidida)

> O bloco da instrução não contém o separador externo.

```lean
theorem codigoInstrucao_semSeparador {n : ℕ} (ins : Instrucao n) :
    ∀ s ∈ TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins), s ≠ .separador := …
```

**def** `TGLExt.RamoInertePosfix.inerte_run`

> Execução do ramo inerte: a instrução é retirada e o estado é devolvido intacto.

```lean
def inerte_run {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step FolhaPosfixNaFita.programaRemove)
      (initialCfg FolhaPosfixNaFita.programaRemove (entradaInstrucao ins pilha t))
      (some (haltCfg FolhaPosfixNaFita.programaRemove (codigoEstado pilha t)))
      ((TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).length +
        3 * (codigoEstado pilha t).length + 4) := by
  simpa only [entradaInstrucao] using
    removeBloco_run (TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins))
      (codigoEstado pilha t) (codigoInstrucao_semSeparador ins)
```

**def** `TGLExt.RamoInertePosfix.inerte_computaEmTempoPolinomial`

> O ramo inerte tem relógio linear e saída crua no alfabeto exigido pelo seletor.

```lean
noncomputable def inerte_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p => codigoEstado p.2.1 p.2.2) := …
```

**def** `TGLExt.PreparaFolhaPosfix.simboloFolha`

> Mapa total de instruções para folhas: operadores recebem uma folha falsa de preenchimento.

```lean
def simboloFolha : CircuitSym → CircuitSym
  | .andMark | .orMark => .constFalseMark
  | s => s
```

**def** `TGLExt.PreparaFolhaPosfix.mapSimbolo`

> Ação do mapa sobre o alfabeto externo.

```lean
def mapSimbolo (m : CircuitSym → CircuitSym) : TM2ProcuraCodigos.Simbolo CircuitSym →
    TM2ProcuraCodigos.Simbolo CircuitSym
  | .dado c => .dado (m c)
  | .fimRegistro => .fimRegistro
  | .separador => .separador
```

**def** `TGLExt.PreparaFolhaPosfix.noTotalFolha`

> Nó usado pelo ramo de folha, inclusive nos casos que a seleção externa descartará.

```lean
def noTotalFolha {n : ℕ} (ins : Instrucao n) : No n :=
  match ins with
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e | .ou => .falso
```

**inductive** `TGLExt.PreparaFolhaPosfix.Rotulo`

> Reversão de um bloco com mapa local e fim de consulta.

```lean
inductive Rotulo where
  | inicio | le | leNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | descarta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PreparaFolhaPosfix.programa`

```lean
noncomputable def programa (m : CircuitSym → CircuitSym) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .inicio
  op
    | .inicio => .pushOutput .fimRegistro .le
    | .le => .popInput .fim fun s => if s = .separador then .descarta else .leNo s
    | .leNo s => .pushOutput (mapSimbolo m s) .le
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt
```

**def** `TGLExt.PreparaFolhaPosfix.cfg`

```lean
noncomputable def cfg (m : CircuitSym → CircuitSym) (rotulo : Rotulo)
    (entrada saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa m) :=
  { initialCfg (programa m) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PreparaFolhaPosfix.leReverte_eval` (proof elided · prova elidida)

```lean
private theorem leReverte_eval (m : CircuitSym → CircuitSym)
    (A R saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    (flip Option.bind (step (programa m)))^[2 * A.length + 1]
      (some (cfg m .le (A ++ .separador :: R) saida buffer)) =
    some (cfg m .descarta R (A.reverse.map (mapSimbolo m) ++ saida) (some .separador)) := …
```

**theorem** `TGLExt.PreparaFolhaPosfix.descartaReverte_eval` (proof elided · prova elidida)

```lean
private theorem descartaReverte_eval (m : CircuitSym → CircuitSym)
    (R saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa m)))^[R.length + 1]
      (some (cfg m .descarta R saida buffer)) = some (cfg m .fim [] saida) := …
```

**theorem** `TGLExt.PreparaFolhaPosfix.comporReverte` (proof elided · prova elidida)

```lean
private theorem comporReverte {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PreparaFolhaPosfix.umaReverte` (proof elided · prova elidida)

```lean
private theorem umaReverte {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**def** `TGLExt.PreparaFolhaPosfix.reverteBloco_run`

> Execução da reversão de qualquer bloco sem separador.

```lean
def reverteBloco_run (m : CircuitSym → CircuitSym)
    (A R : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    EvalsToInTime (step (programa m)) (initialCfg (programa m) (A ++ .separador :: R))
      (some (haltCfg (programa m) (A.reverse.map (mapSimbolo m) ++ [.fimRegistro])))
      (2 * A.length + R.length + 4) := …
```

**def** `TGLExt.PreparaFolhaPosfix.reverteInstrucao_computaEmTempoPolinomial`

> A consulta de folha, revertida e terminada, é computada em tempo linear.

```lean
noncomputable def reverteInstrucao_computaEmTempoPolinomial (n : ℕ)
    (m : CircuitSym → CircuitSym) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2) id
      (fun p => (TM2ProcuraCodigos.codigoLinha (encodeInstrucao p.1)).reverse.map (mapSimbolo m) ++
        [.fimRegistro]) := …
```

**theorem** `TGLExt.PreparaFolhaPosfix.simboloFolha_mem_encNat` (proof elided · prova elidida)

> O mapa de folha é a identidade sobre os símbolos de um número unário.

```lean
theorem simboloFolha_mem_encNat (i : ℕ) : ∀ a ∈ encNat i, simboloFolha a = a := …
```

**theorem** `TGLExt.PreparaFolhaPosfix.reversoFolha_encodeNo` (proof elided · prova elidida)

> O mapa com preenchimento é semanticamente correto para todo ins, não somente para folhas.

```lean
theorem reversoFolha_encodeNo {n : ℕ} (ins : Instrucao n) :
    (TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).reverse.map
        (mapSimbolo simboloFolha) =
      TM2ProcuraCodigos.codigoLinha (TM2ProcuraNo.encodeNo (noTotalFolha ins)).reverse := …
```

**def** `TGLExt.RamoFolhaPosfix.ramoFolha_computaEmTempoPolinomial`

> O ramo completo de folha, da instrução e do estado ao estado atualizado.

```lean
noncomputable def ramoFolha_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2) id
      (fun p =>
        let r := internoNo (PreparaFolhaPosfix.noTotalFolha p.1) p.2.2
        codigoEstado (r.2 :: p.2.1) r.1) := …
```

**theorem** `TGLExt.RamoFolhaPosfix.ramoFolha_correto` (proof elided · prova elidida)

> Quando a guarda reconhece uma folha, o ramo total coincide com o passo funcional.

```lean
theorem ramoFolha_correto {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n))
    (h : GuardaPrimeiroSimbolo.ehFolhaSimbolo
      (GuardaPrimeiroSimbolo.primeiroSimbolo ins) = true) :
    ((internoNo (PreparaFolhaPosfix.noTotalFolha ins) t).2 :: pilha,
      (internoNo (PreparaFolhaPosfix.noTotalFolha ins) t).1) =
      executaInstrucao ins (pilha, t) := …
```

**def** `TGLExt.ExtracaoBinariaPosfix.decompoePilha`

> Decomposição total: `(a, b, resto)`; os IDs ausentes são zeros de preenchimento.

```lean
def decompoePilha (pilha : List ℕ) : ℕ × (ℕ × List ℕ) :=
  (pilha.tail.headD 0, pilha.headD 0, pilha.drop 2)
```

**def** `TGLExt.ExtracaoBinariaPosfix.entradaBinariaTotal`

> Entrada binária total associada a qualquer instrução e estado.

```lean
def entradaBinariaTotal {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let d := decompoePilha p.2.1
  BinarioPosfixNaFita.entradaBinariaPronta d.1 d.2.1 d.2.2 p.2.2
```

**theorem** `TGLExt.ExtracaoBinariaPosfix.decompoePilha_valida` (proof elided · prova elidida)

> No caso válido, a decomposição total é exatamente a operação da máquina de pilha.

```lean
theorem decompoePilha_valida (a b : ℕ) (rest : List ℕ) :
    decompoePilha (b :: a :: rest) = (a, b, rest) := …
```

**theorem** `TGLExt.ExtracaoBinariaPosfix.entradaBinariaTotal_expande` (proof elided · prova elidida)

> Expansão em quatro blocos físicos: resto, A, B e tabela.

```lean
theorem entradaBinariaTotal_expande {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    entradaBinariaTotal p =
      let d := …
```

**def** `TGLExt.ExtraiRegistroPilha.linhaExtraida`

> Linha escolhida: `false` extrai b, `true` extrai a.

```lean
def linhaExtraida (segundo : Bool) (pilha : List ℕ) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let d := ExtracaoBinariaPosfix.decompoePilha pilha
  TM2ProcuraCodigos.codigoLinha (encNat (if segundo then d.1 else d.2.1)) ++ [.fimRegistro]
```

**def** `TGLExt.ExtraiRegistroPilha.passosExtrai`

> Custo exato por caso, incluindo defaults e descarte da fita restante.

```lean
def passosExtrai {n : ℕ} (segundo : Bool) (ins : Instrucao n) (pilha : List ℕ)
    (t : List (No n)) : ℕ := …
```

**inductive** `TGLExt.ExtraiRegistroPilha.Rotulo`

```lean
inductive Rotulo where
  | inicio | instrucao | pula | le | leNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | default | descarta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.ExtraiRegistroPilha.programa`

```lean
noncomputable def programa (segundo : Bool) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .inicio
  op
    | .inicio => .pushOutput .fimRegistro .instrucao
    | .instrucao => .popInput .fim fun s =>
        if s = .separador then (if segundo then .pula else .le) else .instrucao
    | .pula => .popInput .default fun s =>
        if s = .fimRegistro then .le else if s = .separador then .default else .pula
    | .le => .popInput .default fun s =>
        if s = .fimRegistro then .emite else if s = .separador then .default else .leNo s
    | .leNo s => .pushWork₁ s .le
    | .emite => .popWork₁ .descarta fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .default => .pushOutput (.dado .endMark) .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt
```

**def** `TGLExt.ExtraiRegistroPilha.cfg`

```lean
noncomputable def cfg (segundo : Bool) (rotulo : Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa segundo) :=
  { initialCfg (programa segundo) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.ExtraiRegistroPilha.comporExtrai` (proof elided · prova elidida)

```lean
private theorem comporExtrai {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.umaExtrai` (proof elided · prova elidida)

```lean
private theorem umaExtrai {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.pulaInstrucao_eval` (proof elided · prova elidida)

```lean
private theorem pulaInstrucao_eval (segundo : Bool)
    (A R trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    (flip Option.bind (step (programa segundo)))^[A.length + 1]
      (some (cfg segundo .instrucao (A ++ .separador :: R) trabalho saida buffer)) =
    some (cfg segundo (if segundo then .pula else .le) R trabalho saida (some .separador)) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.pulaPrimeiro_eval` (proof elided · prova elidida)

```lean
private theorem pulaPrimeiro_eval
    (L U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step (programa true)))^[L.length + 1]
      (some (cfg true .pula (L ++ .fimRegistro :: U) trabalho saida buffer)) =
    some (cfg true .le U trabalho saida (some .fimRegistro)) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.lePresente_eval` (proof elided · prova elidida)

```lean
private theorem lePresente_eval (segundo : Bool)
    (L U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step (programa segundo)))^[2 * L.length + 1]
      (some (cfg segundo .le (L ++ .fimRegistro :: U) trabalho saida buffer)) =
    some (cfg segundo .emite U (L.reverse ++ trabalho) saida (some .fimRegistro)) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.emitePresente_eval` (proof elided · prova elidida)

```lean
private theorem emitePresente_eval (segundo : Bool)
    (U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[2 * trabalho.length + 1]
      (some (cfg segundo .emite U trabalho saida buffer)) =
    some (cfg segundo .descarta U [] (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.descartaExtrai_eval` (proof elided · prova elidida)

```lean
private theorem descartaExtrai_eval (segundo : Bool)
    (U saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[U.length + 1]
      (some (cfg segundo .descarta U [] saida buffer)) = some (cfg segundo .fim [] [] saida) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.fimExtrai_eval` (proof elided · prova elidida)

```lean
private theorem fimExtrai_eval (segundo : Bool) (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[1]
      (some (cfg segundo .fim [] [] saida)) = some (haltCfg (programa segundo) saida) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.defaultLe_eval` (proof elided · prova elidida)

```lean
private theorem defaultLe_eval (segundo : Bool) (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[U.length + 4]
      (some (cfg segundo .le (.separador :: U) [] [.fimRegistro] buffer)) =
    some (haltCfg (programa segundo) [.dado .endMark, .fimRegistro]) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.defaultPula_eval` (proof elided · prova elidida)

```lean
private theorem defaultPula_eval (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa true)))^[U.length + 4]
      (some (cfg true .pula (.separador :: U) [] [.fimRegistro] buffer)) =
    some (haltCfg (programa true) [.dado .endMark, .fimRegistro]) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.presente_eval` (proof elided · prova elidida)

```lean
private theorem presente_eval (segundo : Bool)
    (L U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step (programa segundo)))^[4 * L.length + U.length + 4]
      (some (cfg segundo .le (L ++ .fimRegistro :: U) [] [.fimRegistro] buffer)) =
    some (haltCfg (programa segundo) (L ++ [.fimRegistro])) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.dadosLinha` (proof elided · prova elidida)

```lean
private theorem dadosLinha (xs : List CircuitSym) :
    ∀ s ∈ TM2ProcuraCodigos.codigoLinha xs, s ≠ .fimRegistro ∧ s ≠ .separador := …
```

**def** `TGLExt.ExtraiRegistroPilha.extraiRegistro_run`

> Execução completa do extrator do primeiro ou segundo registro.

```lean
def extraiRegistro_run {n : ℕ} (segundo : Bool) (ins : Instrucao n)
    (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step (programa segundo)) (initialCfg (programa segundo) (entradaInstrucao ins pilha t))
      (some (haltCfg (programa segundo) (linhaExtraida segundo pilha)))
      (passosExtrai segundo ins pilha t) := …
```

**theorem** `TGLExt.ExtraiRegistroPilha.passosExtrai_le` (proof elided · prova elidida)

> O custo por casos é dominado por 6X+20.

```lean
theorem passosExtrai_le {n : ℕ} (segundo : Bool) (ins : Instrucao n)
    (pilha : List ℕ) (t : List (No n)) :
    passosExtrai segundo ins pilha t ≤ 6 * (entradaInstrucao ins pilha t).length + 20 := …
```

**def** `TGLExt.ExtraiRegistroPilha.extraiRegistro_computaEmTempoPolinomial`

> O extrator parametrizado é polinomial e tem saída crua.

```lean
noncomputable def extraiRegistro_computaEmTempoPolinomial (n : ℕ) (segundo : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p => linhaExtraida segundo p.2.1) := …
```

**inductive** `TGLExt.RemovePrimeiroID.Rotulo`

```lean
inductive Rotulo where
  | pula | carrega (vazio : Bool) | emite (vazio : Bool)
  | emiteNo (vazio : Bool) (s : TM2ProcuraCodigos.Simbolo CircuitSym) | marca | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.RemovePrimeiroID.programa`

```lean
noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym)
    (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .pula
  op
    | .pula => .popInput .fim fun s =>
        if s = .separador then .carrega true else if s = .fimRegistro then .carrega false else .pula
    | .carrega vazio => .moveInputWork₁ (.emite vazio) fun _ => .carrega vazio
    | .emite vazio => .popWork₁ (if vazio then .marca else .fim) fun s => .emiteNo vazio s
    | .emiteNo vazio s => .pushOutput s (.emite vazio)
    | .marca => .pushOutput .separador .fim
    | .fim => .halt
```

**def** `TGLExt.RemovePrimeiroID.cfg`

```lean
noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.RemovePrimeiroID.comporRemove` (proof elided · prova elidida)

```lean
private theorem comporRemove {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.RemovePrimeiroID.umaRemove` (proof elided · prova elidida)

```lean
private theorem umaRemove {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**theorem** `TGLExt.RemovePrimeiroID.pula_eval` (proof elided · prova elidida)

```lean
private theorem pula_eval (L R trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .separador ∧ s ≠ .fimRegistro) :
    (flip Option.bind (step programa))^[L.length + 1]
      (some (cfg .pula (L ++ .fimRegistro :: R) trabalho saida buffer)) =
    some (cfg (.carrega false) R trabalho saida (some .fimRegistro)) := …
```

**theorem** `TGLExt.RemovePrimeiroID.carrega_eval` (proof elided · prova elidida)

```lean
private theorem carrega_eval (vazio : Bool) (R trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[R.length + 1]
      (some (cfg (.carrega vazio) R trabalho saida buffer)) =
    some (cfg (.emite vazio) [] (R.reverse ++ trabalho) saida) := …
```

**theorem** `TGLExt.RemovePrimeiroID.emite_eval` (proof elided · prova elidida)

```lean
private theorem emite_eval (vazio : Bool) (trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[2 * trabalho.length + 1]
      (some (cfg (.emite vazio) [] trabalho saida buffer)) =
    some (cfg (if vazio then .marca else .fim) [] [] (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.RemovePrimeiroID.fim_eval` (proof elided · prova elidida)

```lean
private theorem fim_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[1] (some (cfg .fim [] [] saida)) =
      some (haltCfg programa saida) := …
```

**def** `TGLExt.RemovePrimeiroID.passosRemovePrimeiro`

> Custo exato da retirada do primeiro ID, ou da cópia do estado vazio.

```lean
def passosRemovePrimeiro {n : ℕ} (pilha : List ℕ) (t : List (No n)) : ℕ :=
  match pilha with
  | [] => 3 * (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 5
  | b :: rest =>
      (TM2ProcuraCodigos.codigoLinha (encNat b)).length +
        3 * (codigoEstado rest t).length + 4
```

**def** `TGLExt.RemovePrimeiroID.removePrimeiro_run`

> Execução da retirada do primeiro ID.

```lean
def removePrimeiro_run {n : ℕ} (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programa) (initialCfg programa (codigoEstado pilha t))
      (some (haltCfg programa (codigoEstado pilha.tail t)))
      (passosRemovePrimeiro pilha t) := …
```

**def** `TGLExt.RemovePrimeiroID.removePrimeiro_computaEmTempoPolinomial`

> A retirada tem envelope linear.

```lean
noncomputable def removePrimeiro_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun s => (s.1.tail, s.2)) := …
```

**theorem** `TGLExt.RestoDepoisDoisIDs.dropDois_tail_tail` (proof elided · prova elidida)

> Duas retiradas de cauda são exatamente drop 2.

```lean
theorem dropDois_tail_tail (pilha : List ℕ) : pilha.drop 2 = pilha.tail.tail := …
```

**def** `TGLExt.RestoDepoisDoisIDs.restoDepoisDois_computaEmTempoPolinomial`

> O restante da pilha depois dos dois IDs, com tabela preservada.

```lean
noncomputable def restoDepoisDois_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p => codigoEstado (p.2.1.drop 2) p.2.2) := …
```

**def** `TGLExt.RamoBinarioPosfix.fimParaSeparador`

> Converte o terminador de B no separador que antecede a tabela.

```lean
def fimParaSeparador : TM2ProcuraCodigos.Simbolo CircuitSym → TM2ProcuraCodigos.Simbolo CircuitSym
  | .fimRegistro => .separador
  | s => s
```

**theorem** `TGLExt.RamoBinarioPosfix.blocosBinarios` (proof elided · prova elidida)

> A concatenação dos quatro blocos é exatamente a entrada binária total.

```lean
theorem blocosBinarios {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    let d := …
```

**def** `TGLExt.RamoBinarioPosfix.ramoBinario_computaEmTempoPolinomial`

> Ramo binário total, para E (true) ou OU (false).

```lean
noncomputable def ramoBinario_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2) id
      (fun p =>
        let d := ExtracaoBinariaPosfix.decompoePilha p.2.1
        let r := PreparaBinarioNaFita.internoBinarioFixo conjuncao d.1 d.2.1 p.2.2
        codigoEstado (r.2 :: d.2.2) r.1) := …
```

**theorem** `TGLExt.RamoBinarioPosfix.ramoBinario_correto` (proof elided · prova elidida)

> No caso binário válido, o ramo total coincide com executaInstrucao.

```lean
theorem ramoBinario_correto {n : ℕ} (conjuncao : Bool) (a b : ℕ)
    (rest : List ℕ) (t : List (No n)) :
    let d := …
```

**def** `TGLExt.PassoPosfixNaFita.saidaFolha`

> Saída crua do ramo de folha.

```lean
def saidaFolha {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let r := internoNo (PreparaFolhaPosfix.noTotalFolha p.1) p.2.2
  codigoEstado (r.2 :: p.2.1) r.1
```

**def** `TGLExt.PassoPosfixNaFita.saidaBinaria`

> Saída crua de um operador binário fixo.

```lean
def saidaBinaria {n : ℕ} (conjuncao : Bool)
    (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let d := ExtracaoBinariaPosfix.decompoePilha p.2.1
  let r := PreparaBinarioNaFita.internoBinarioFixo conjuncao d.1 d.2.1 p.2.2
  codigoEstado (r.2 :: d.2.2) r.1
```

**def** `TGLExt.PassoPosfixNaFita.saidaSelecionada`

> A árvore de decisão: folha; senão, binário com dois IDs ou inércia.

```lean
def saidaSelecionada {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  if GuardaPrimeiroSimbolo.ehFolhaSimbolo (GuardaPrimeiroSimbolo.primeiroSimbolo p.1) then
    saidaFolha p
  else if GuardaAridadePilha.temDoisIDs p.2.1 then
    if GuardaPrimeiroSimbolo.ehESimbolo (GuardaPrimeiroSimbolo.primeiroSimbolo p.1) then
      saidaBinaria true p
    else saidaBinaria false p
  else codigoEstado p.2.1 p.2.2
```

**def** `TGLExt.PassoPosfixNaFita.selecionada_computaEmTempoPolinomial`

> Todas as seleções compostas formam uma única TM2 polinomial.

```lean
noncomputable def selecionada_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id saidaSelecionada := …
```

**theorem** `TGLExt.PassoPosfixNaFita.saidaSelecionada_correta` (proof elided · prova elidida)

> A árvore física implementa exatamente o passo funcional, inclusive os casos inertes.

```lean
theorem saidaSelecionada_correta {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    saidaSelecionada p =
      let s := …
```

**def** `TGLExt.PassoPosfixNaFita.passo_computaEmTempoPolinomial`

> Um passo pós-fixado completo e correto em TM2 polinomial.

```lean
noncomputable def passo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p =>
        let s := executaInstrucao p.1 (p.2.1, p.2.2)
        codigoEstado s.1 s.2) := by
  let total := selecionada_computaEmTempoPolinomial n
  refine
    { tm := total.tm
      inputAlphabet := total.inputAlphabet
      outputAlphabet := total.outputAlphabet
      time := total.time
      outputsFun := ?_ }
  intro p
  have run := total.outputsFun p
  rw [saidaSelecionada_correta p] at run
  exact run
```

**def** `TGLExt.PosfixTabelaNaFita.decLinha`

> Lê uma linha de dados terminada por fimRegistro.

```lean
def decLinha : List (TM2ProcuraCodigos.Simbolo CircuitSym) →
    Option (List CircuitSym × List (TM2ProcuraCodigos.Simbolo CircuitSym))
  | .dado c :: rest =>
      match decLinha rest with
      | some (linha, sufixo) => some (c :: linha, sufixo)
      | none => none
  | .fimRegistro :: rest => some ([], rest)
  | _ => none
```

**def** `TGLExt.PosfixTabelaNaFita.decTabelaFuel`

> Decodificação de registros consecutivos com combustível explícito.

```lean
def decTabelaFuel : ℕ → List (TM2ProcuraCodigos.Simbolo CircuitSym) →
    Option (List (List CircuitSym))
  | 0, _ => none
  | _ + 1, [] => some []
  | fuel + 1, xs =>
      match decLinha xs with
      | none => none
      | some (linha, rest) =>
          match decTabelaFuel fuel rest with
          | none => none
          | some linhas => some (linha :: linhas)
```

**def** `TGLExt.PosfixTabelaNaFita.decTabela`

> Parser total da tabela.

```lean
def decTabela (input : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    Option (List (List CircuitSym)) :=
  decTabelaFuel (input.length + 1) input
```

**theorem** `TGLExt.PosfixTabelaNaFita.decLinha_codigoLinha` (proof elided · prova elidida)

> Uma linha codificada é recuperada sem alterar o sufixo.

```lean
theorem decLinha_codigoLinha (linha : List CircuitSym)
    (rest : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    decLinha (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: rest) = some (linha, rest) := …
```

**theorem** `TGLExt.PosfixTabelaNaFita.length_le_codigoTabela` (proof elided · prova elidida)

> O número de registros não excede o tamanho físico da tabela.

```lean
theorem length_le_codigoTabela (linhas : List (List CircuitSym)) :
    linhas.length ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := …
```

**theorem** `TGLExt.PosfixTabelaNaFita.decTabelaFuel_codigoTabela` (proof elided · prova elidida)

> Round-trip da tabela com combustível suficiente.

```lean
theorem decTabelaFuel_codigoTabela (linhas : List (List CircuitSym)) :
    ∀ fuel : ℕ, linhas.length < fuel →
      decTabelaFuel fuel (TM2ProcuraCodigos.codigoTabela linhas) = some linhas := …
```

**theorem** `TGLExt.PosfixTabelaNaFita.decTabela_codigoTabela` (proof elided · prova elidida)

> A tabela codificada recupera todas as linhas.

```lean
theorem decTabela_codigoTabela (linhas : List (List CircuitSym)) :
    decTabela (TM2ProcuraCodigos.codigoTabela linhas) = some linhas := …
```

**theorem** `TGLExt.PosfixTabelaNaFita.codigoTabela_injective` (proof elided · prova elidida)

> A codificação genérica de tabela é injetiva.

```lean
theorem codigoTabela_injective :
    Function.Injective (@TM2ProcuraCodigos.codigoTabela CircuitSym) := …
```

**theorem** `TGLExt.PosfixTabelaNaFita.encodeInstrucao_injective` (proof elided · prova elidida)

> Cada bloco de instrução é determinado pelo parser físico já provado.

```lean
theorem encodeInstrucao_injective {n : ℕ} : Function.Injective (@encodeInstrucao n) := …
```

**theorem** `TGLExt.PosfixTabelaNaFita.mapEncodeInstrucao_injective` (proof elided · prova elidida)

> A lista de instruções é determinada pela lista de seus blocos.

```lean
theorem mapEncodeInstrucao_injective {n : ℕ} :
    Function.Injective (fun p : List (Instrucao n) => p.map encodeInstrucao) := …
```

**def** `TGLExt.PosfixTabelaNaFita.encodePosfixTabela`

> Travessia como tabela de instruções, um registro por instrução.

```lean
def encodePosfixTabela {n : ℕ} (p : List (Instrucao n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoTabela (p.map encodeInstrucao)
```

**theorem** `TGLExt.PosfixTabelaNaFita.encodePosfixTabela_injective` (proof elided · prova elidida)

> O codec de travessia em tabela é injetivo.

```lean
theorem encodePosfixTabela_injective {n : ℕ} : Function.Injective (@encodePosfixTabela n) := …
```

**def** `TGLExt.PosfixTabelaNaFita.encodeDagTabela`

> Codec de entrada de um DAG pela tabela de sua travessia pós-fixada.

```lean
def encodeDagTabela {n : ℕ} (d : Dag n) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  encodePosfixTabela (posfix d)
```

**theorem** `TGLExt.PosfixTabelaNaFita.encodeDagTabela_injective` (proof elided · prova elidida)

> A entrada de DAG por tabela pós-fixada é injetiva.

```lean
theorem encodeDagTabela_injective {n : ℕ} : Function.Injective (@encodeDagTabela n) := …
```

**def** `TGLExt.CabecaTabelaInstrucoes.programaCabeca`

> A mesma máquina do extrator, mas começa lendo a tabela e não acrescenta terminador.

```lean
noncomputable def programaCabeca : Program (TM2ProcuraCodigos.Simbolo CircuitSym)
    (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  { ExtraiRegistroPilha.programa false with
    main := .le
    op := fun r =>
      match r with
      | .default => .pushOutput (.dado .constFalseMark) .descarta
      | _ => (ExtraiRegistroPilha.programa false).op r }
```

**def** `TGLExt.CabecaTabelaInstrucoes.cfg`

```lean
noncomputable def cfg (rotulo : ExtraiRegistroPilha.Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) : BuilderCfg programaCabeca :=
  { initialCfg programaCabeca entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.CabecaTabelaInstrucoes.leLocal_eval` (proof elided · prova elidida)

```lean
private theorem leLocal_eval (L U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step programaCabeca))^[2 * L.length + 1]
      (some (cfg .le (L ++ .fimRegistro :: U) trabalho saida buffer)) =
    some (cfg .emite U (L.reverse ++ trabalho) saida (some .fimRegistro)) := …
```

**theorem** `TGLExt.CabecaTabelaInstrucoes.emiteLocal_eval` (proof elided · prova elidida)

```lean
private theorem emiteLocal_eval (U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[2 * trabalho.length + 1]
      (some (cfg .emite U trabalho saida buffer)) =
    some (cfg .descarta U [] (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.CabecaTabelaInstrucoes.descartaLocal_eval` (proof elided · prova elidida)

```lean
private theorem descartaLocal_eval (U saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[U.length + 1]
      (some (cfg .descarta U [] saida buffer)) = some (cfg .fim [] [] saida) := …
```

**theorem** `TGLExt.CabecaTabelaInstrucoes.fimLocal_eval` (proof elided · prova elidida)

```lean
private theorem fimLocal_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[1] (some (cfg .fim [] [] saida)) =
      some (haltCfg programaCabeca saida) := …
```

**theorem** `TGLExt.CabecaTabelaInstrucoes.presente_eval` (proof elided · prova elidida)

```lean
private theorem presente_eval (L U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step programaCabeca))^[4 * L.length + U.length + 4]
      (some (cfg .le (L ++ .fimRegistro:: U) [] [] buffer)) =
    some (haltCfg programaCabeca L) := …
```

**theorem** `TGLExt.CabecaTabelaInstrucoes.default_eval` (proof elided · prova elidida)

```lean
private theorem default_eval (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[U.length + 4]
      (some (cfg .le (.separador :: U) [] [] buffer)) =
    some (haltCfg programaCabeca [.dado .constFalseMark]) := …
```

**def** `TGLExt.CabecaTabelaInstrucoes.linhaCabeca`

> Cabeça total da tabela, já no alfabeto externo, com um bloco de preenchimento no vazio.

```lean
def linhaCabeca (linhas : List (List CircuitSym)) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoLinha (linhas.headD [.constFalseMark])
```

**def** `TGLExt.CabecaTabelaInstrucoes.passosCabeca`

> Custo exato da leitura da cabeça.

```lean
def passosCabeca (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  let T := R
  match linhas with
  | [] => T.length + 4
  | linha :: rest =>
      let U := TM2ProcuraCodigos.codigoTabela rest ++ .separador :: T
      4 * linha.length + U.length + 4
```

**def** `TGLExt.CabecaTabelaInstrucoes.cabeca_run`

> Execução da cabeça sobre a tabela e o estado.

```lean
def cabeca_run (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programaCabeca)
      (initialCfg programaCabeca (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: R))
      (some (haltCfg programaCabeca (linhaCabeca linhas))) (passosCabeca linhas R) := …
```

**def** `TGLExt.CabecaTabelaInstrucoes.cabeca_computaEmTempoPolinomial`

> A leitura da cabeça é polinomial.

```lean
noncomputable def cabeca_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo))
      id (fun p => linhaCabeca p.1) := …
```

**def** `TGLExt.RemoveCabecaTabela.passosRemoveCabeca`

> Custo da retirada genérica da cabeça de uma tabela.

```lean
def passosRemoveCabeca (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  let T := R
  match linhas with
  | [] => 3 * T.length + 5
  | linha :: rest =>
      let R := TM2ProcuraCodigos.codigoTabela rest ++ .separador :: T
      (TM2ProcuraCodigos.codigoLinha linha).length + 3 * R.length + 4
```

**def** `TGLExt.RemoveCabecaTabela.removeCabeca_run`

> Retirada genérica da primeira linha, com tabela vazia inerte.

```lean
def removeCabeca_run (linhas : List (List CircuitSym))
    (S : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step RemovePrimeiroID.programa)
      (initialCfg RemovePrimeiroID.programa (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: S))
      (some (haltCfg RemovePrimeiroID.programa
        (TM2ProcuraCodigos.codigoTabela linhas.tail ++ .separador :: S)))
      (passosRemoveCabeca linhas S) := …
```

**def** `TGLExt.RemoveCabecaTabela.removeCabeca_computaEmTempoPolinomial`

> A retirada da cabeça da tabela é polinomial.

```lean
noncomputable def removeCabeca_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p => TM2ProcuraCodigos.codigoTabela p.1.tail ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) := …
```

**def** `TGLExt.PrefixoTabelaInstrucoes.preservaTabela_run`

> Preservação de qualquer tabela antes de um sufixo.

```lean
def preservaTabela_run (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step FolhaPosfixNaFita.programaPreserva)
      (initialCfg FolhaPosfixNaFita.programaPreserva
        (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: R))
      (some (haltCfg FolhaPosfixNaFita.programaPreserva
        (TM2ProcuraCodigos.codigoTabela linhas ++ [.separador])))
      (4 * (TM2ProcuraCodigos.codigoTabela linhas).length + R.length + 5) := …
```

**def** `TGLExt.PrefixoTabelaInstrucoes.preservaTabela_computaEmTempoPolinomial`

> Preservação polinomial de tabela arbitrária.

```lean
noncomputable def preservaTabela_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p => TM2ProcuraCodigos.codigoTabela p.1 ++ [.separador]) := …
```

**def** `TGLExt.PrefixoTabelaInstrucoes.removeTabela_run`

> Remoção de qualquer tabela antes de um sufixo.

```lean
def removeTabela_run (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step FolhaPosfixNaFita.programaRemove)
      (initialCfg FolhaPosfixNaFita.programaRemove
        (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: R))
      (some (haltCfg FolhaPosfixNaFita.programaRemove R))
      ((TM2ProcuraCodigos.codigoTabela linhas).length + 3 * R.length + 4) := by
  exact RamoInertePosfix.removeBloco_run (TM2ProcuraCodigos.codigoTabela linhas) R
    (AtualizaEstadoPosfix.codigo_semSeparador linhas)
```

**def** `TGLExt.PrefixoTabelaInstrucoes.removeTabela_computaEmTempoPolinomial`

> Remoção polinomial de tabela arbitrária.

```lean
noncomputable def removeTabela_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p => TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) := …
```

**def** `TGLExt.RodadaPosfixNaFita.codigoRodada`

> Estado físico de uma volta: programa restante, separador e estado de pilha/tabela.

```lean
def codigoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  PosfixTabelaNaFita.encodePosfixTabela p ++ .separador :: codigoEstado s.1 s.2
```

**def** `TGLExt.RodadaPosfixNaFita.instrucaoCabeca`

> Instrução total da cabeça; a vazia recebe falso de preenchimento.

```lean
def instrucaoCabeca {n : ℕ} (p : List (Instrucao n)) : Instrucao n := p.headD .falso
```

**theorem** `TGLExt.RodadaPosfixNaFita.linhaCabeca_map_encode` (proof elided · prova elidida)

> A cabeça da tabela de instruções é o bloco esperado por entradaInstrucao.

```lean
theorem linhaCabeca_map_encode {n : ℕ} (p : List (Instrucao n)) :
    CabecaTabelaInstrucoes.linhaCabeca (p.map encodeInstrucao) =
      TM2ProcuraCodigos.codigoLinha (encodeInstrucao (instrucaoCabeca p)) := …
```

**def** `TGLExt.RodadaPosfixNaFita.primeiroRodada`

> Primeiro símbolo físico da volta: separador no vazio, dado no caso presente.

```lean
def primeiroRodada {n : ℕ} (p : List (Instrucao n)) : TM2ProcuraCodigos.Simbolo CircuitSym :=
  match p with
  | [] => .separador
  | ins :: _ => .dado (GuardaPrimeiroSimbolo.primeiroCircuito ins)
```

**def** `TGLExt.RodadaPosfixNaFita.restoRodada`

> Restante da fita depois do primeiro símbolo da volta.

```lean
def restoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  match p with
  | [] => codigoEstado s.1 s.2
  | ins :: rest =>
      (GuardaPrimeiroSimbolo.restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado ++
        (.fimRegistro :: (PosfixTabelaNaFita.encodePosfixTabela rest ++
          .separador :: codigoEstado s.1 s.2))
```

**theorem** `TGLExt.RodadaPosfixNaFita.codigoRodada_eq_primeiro` (proof elided · prova elidida)

> Decomposição exata da volta em primeiro símbolo e restante.

```lean
theorem codigoRodada_eq_primeiro {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    codigoRodada p s = primeiroRodada p :: restoRodada p s := …
```

**def** `TGLExt.RodadaPosfixNaFita.simboloVazio`

> Verdadeiro somente no separador que marca o programa vazio.

```lean
def simboloVazio : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .separador => true
  | _ => false
```

**def** `TGLExt.RodadaPosfixNaFita.programaVazio`

> Guarda de parada da volta.

```lean
def programaVazio {n : ℕ} (p : List (Instrucao n)) : Bool := simboloVazio (primeiroRodada p)
```

**theorem** `TGLExt.RodadaPosfixNaFita.programaVazio_eq` (proof elided · prova elidida)

> A guarda é verdadeira exatamente para a lista vazia.

```lean
theorem programaVazio_eq {n : ℕ} (p : List (Instrucao n)) :
    programaVazio p = (if p = [] then true else false) := …
```

**def** `TGLExt.RodadaPosfixNaFita.guardaVazia_computaEmTempoPolinomial`

> A guarda de parada é computada em tempo linear.

```lean
noncomputable def guardaVazia_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 (p.2.1, p.2.2))
      Turing.TM2Comp.boolEncoding (fun p => programaVazio p.1) := …
```

**def** `TGLExt.RodadaPosfixNaFita.passoRodada`

> Semântica de uma volta: vazio é inerte; ins::resto executa ins.

```lean
def passoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List (Instrucao n) × (List ℕ × List (No n)) :=
  match p with
  | [] => ([], s)
  | ins :: rest => (rest, executaInstrucao ins s)
```

**theorem** `TGLExt.RodadaPosfixNaFita.executa_passoRodada` (proof elided · prova elidida)

> Executar o resto depois da volta equivale a executar o programa original.

```lean
theorem executa_passoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    let r := …
```

**def** `TGLExt.RodadaPosfixNaFita.cabecaRodada_computa`

> Cabeça da instrução atual, já como consulta de passo.

```lean
noncomputable def cabecaRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p => TM2ProcuraCodigos.codigoLinha (encodeInstrucao (instrucaoCabeca p.1))) := …
```

**def** `TGLExt.RodadaPosfixNaFita.removeRodada_computa`

> Retirada da cabeça, devolvendo a cauda e o estado no mesmo formato.

```lean
noncomputable def removeRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2)
      (fun q : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada q.1 q.2)
      (fun p => (p.1.tail, p.2)) := …
```

**def** `TGLExt.RodadaPosfixNaFita.preservaRodada_computa`

> Preservação da cauda do programa e seu separador.

```lean
noncomputable def preservaRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p => PosfixTabelaNaFita.encodePosfixTabela p.1 ++ [.separador]) := …
```

**def** `TGLExt.RodadaPosfixNaFita.estadoRodada_computa`

> Acesso ao estado no sufixo da volta.

```lean
noncomputable def estadoRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p => codigoEstado p.2.1 p.2.2) := …
```

**def** `TGLExt.RodadaPosfixNaFita.ativaRodada_computa`

> Parte ativa da volta: executa a cabeça e conserva a cauda.

```lean
noncomputable def ativaRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p =>
        let s := executaInstrucao (instrucaoCabeca p.1) p.2
        codigoRodada p.1.tail (s.1, s.2)) := …
```

**def** `TGLExt.RodadaPosfixNaFita.rodada_computaEmTempoPolinomial`

> Volta completa: para no vazio e executa a cabeça fora dele.

```lean
noncomputable def rodada_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p =>
        let r := passoRodada p.1 p.2
        codigoRodada r.1 r.2) := …
```

**abbrev** `TGLExt.LacoPosfixNaFita.EstadoLaco`

> Estado do laço: programa restante e estado da pilha/tabela.

```lean
abbrev EstadoLaco (n : ℕ) := List (Instrucao n) × (List ℕ × List (No n))
```

**abbrev** `TGLExt.LacoPosfixNaFita.MaquinaRodada`

> Contrato da máquina de uma volta.

```lean
abbrev MaquinaRodada (n : ℕ) :=
  Turing.TM2ComputableInPolyTime
    (fun q : EstadoLaco n => codigoRodada q.1 q.2) id
    (fun q => let r := passoRodada q.1 q.2; codigoRodada r.1 r.2)
```

**def** `TGLExt.LacoPosfixNaFita.avanca`

> Um avanço do laço é exatamente a semântica da volta.

```lean
def avanca {n : ℕ} (q : EstadoLaco n) : EstadoLaco n := passoRodada q.1 q.2
```

**def** `TGLExt.LacoPosfixNaFita.combustivel`

> Marcas idênticas de combustível para o controlador.

```lean
def combustivel {n : ℕ} (M : MaquinaRodada n) (k : ℕ) :
    List (Option (Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) :=
  List.replicate k (some (Sum.inl .separador))
```

**def** `TGLExt.LacoPosfixNaFita.readOutRodada`

> Reciclagem da saída como entrada da volta seguinte.

```lean
def readOutRodada {n : ℕ} (M : MaquinaRodada n) : M.tm.Γ M.tm.k₁ → M.tm.Γ M.tm.k₀ :=
  fun x => M.inputAlphabet.invFun (M.outputAlphabet x)
```

**def** `TGLExt.LacoPosfixNaFita.relogioLaco`

> Relógio do laço, contando a primeira volta e todos os reinícios.

```lean
noncomputable def relogioLaco {n : ℕ} (M : MaquinaRodada n) : ℕ → EstadoLaco n → ℕ
  | 0, q => M.time.eval (codigoRodada q.1 q.2).length + 1
  | k + 1, q =>
      let q' := avanca q
      (M.time.eval (codigoRodada q.1 q.2).length +
        2 * (codigoRodada q'.1 q'.2).length + 3) + relogioLaco M k q'
```

**def** `TGLExt.LacoPosfixNaFita.laco_run`

> Execução de k+1 voltas, adaptando a indução verificada de loop_run.

```lean
noncomputable def laco_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (k : ℕ) (q : EstadoLaco n) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M k)
        (List.map M.inputAlphabet.invFun (codigoRodada q.1 q.2)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun
          (let q' := avanca^[k + 1] q; codigoRodada q'.1 q'.2))))
      (relogioLaco M k q) := …
```

**theorem** `TGLExt.LacoPosfixNaFita.avanca_itera_length` (proof elided · prova elidida)

> O número de instruções é exatamente o número de avanços até o programa vazio.

```lean
theorem avanca_itera_length {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    avanca^[p.length] (p, s) = ([], executa p s) := …
```

**def** `TGLExt.LacoPosfixNaFita.lacoPrograma_run`

> O laço de um programa não vazio termina com a execução funcional completa.

```lean
noncomputable def lacoPrograma_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n))
    (hpos : 0 < p.length) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M (p.length - 1))
        (List.map M.inputAlphabet.invFun (codigoRodada p s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M (p.length - 1) (p, s)) := by
  have h := laco_run M (p.length - 1) (p, s)
  have hlen : p.length - 1 + 1 = p.length := Nat.sub_add_cancel hpos
  rw [hlen, avanca_itera_length] at h
  exact h
```

**theorem** `TGLExt.CotasExecucaoPosfix.executaInstrucao_tamanho_tabela` (proof elided · prova elidida)

> Uma instrução acrescenta no máximo um nó à tabela.

```lean
theorem executaInstrucao_tamanho_tabela {n : ℕ} (ins : Instrucao n)
    (s : List ℕ × List (No n)) :
    (executaInstrucao ins s).2.length ≤ s.2.length + 1 := …
```

**theorem** `TGLExt.CotasExecucaoPosfix.executa_tamanho_tabela` (proof elided · prova elidida)

> Depois de p instruções, a tabela cresce no máximo p registros.

```lean
theorem executa_tamanho_tabela {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (executa p s).2.length ≤ s.2.length + p.length := …
```

**theorem** `TGLExt.CotasExecucaoPosfix.executaInstrucao_pilha_length` (proof elided · prova elidida)

> Uma instrução acrescenta no máximo um item à pilha.

```lean
theorem executaInstrucao_pilha_length {n : ℕ} (ins : Instrucao n)
    (s : List ℕ × List (No n)) :
    (executaInstrucao ins s).1.length ≤ s.1.length + 1 := …
```

**theorem** `TGLExt.CotasExecucaoPosfix.executa_pilha_length` (proof elided · prova elidida)

> Depois de p instruções, a pilha cresce no máximo p itens.

```lean
theorem executa_pilha_length {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (executa p s).1.length ≤ s.1.length + p.length := …
```

**theorem** `TGLExt.CotasExecucaoPosfix.executa_prefixo_valida` (proof elided · prova elidida)

> IDs na pilha após qualquer prefixo continuam válidos na tabela corrente.

```lean
theorem executa_prefixo_valida {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (h : PilhaValida s.1 s.2) :
    PilhaValida (executa p s).1 (executa p s).2 := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.encNat_length` (proof elided · prova elidida)

> Comprimento do número unário terminado.

```lean
theorem encNat_length (i : ℕ) : (encNat i).length = i + 1 := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.codigoLinha_length` (proof elided · prova elidida)

> Comprimento de uma linha é o do payload.

```lean
theorem codigoLinha_length (linha : List CircuitSym) :
    (TM2ProcuraCodigos.codigoLinha linha).length = linha.length := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.sum_le_length_mul` (proof elided · prova elidida)

> Uma soma é limitada pelo número de parcelas vezes uma cota comum.

```lean
theorem sum_le_length_mul (xs : List ℕ) (C : ℕ) (h : ∀ x ∈ xs, x ≤ C) :
    xs.sum ≤ xs.length * C := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.codigoTabela_length` (proof elided · prova elidida)

> Comprimento da tabela como soma dos payloads mais seus terminadores.

```lean
theorem codigoTabela_length (linhas : List (List CircuitSym)) :
    (TM2ProcuraCodigos.codigoTabela linhas).length =
      (linhas.map fun linha => linha.length + 1).sum := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.codigoTabela_le` (proof elided · prova elidida)

> Se todo payload tem no máximo C símbolos, a tabela tem no máximo |linhas|(C+1).

```lean
theorem codigoTabela_le (linhas : List (List CircuitSym)) (C : ℕ)
    (h : ∀ linha ∈ linhas, linha.length ≤ C) :
    (TM2ProcuraCodigos.codigoTabela linhas).length ≤ linhas.length * (C + 1) := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.codigoPilha_le` (proof elided · prova elidida)

> Cota da pilha quando todos os IDs são no máximo C.

```lean
theorem codigoPilha_le (pilha : List ℕ) (C : ℕ) (h : ∀ i ∈ pilha, i ≤ C) :
    (codigoPilha pilha).length ≤ pilha.length * (C + 2) := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.encodeNo_e_length` (proof elided · prova elidida)

> Código de um nó E com filhos limitados.

```lean
theorem encodeNo_e_length {n : ℕ} (a b C : ℕ) (ha : a ≤ C) (hb : b ≤ C) :
    (TM2ProcuraNo.encodeNo (No.e (n := n) a b)).length ≤ 2 * C + 3 := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.encodeNo_ou_length` (proof elided · prova elidida)

> Código de um nó OU com filhos limitados.

```lean
theorem encodeNo_ou_length {n : ℕ} (a b C : ℕ) (ha : a ≤ C) (hb : b ≤ C) :
    (TM2ProcuraNo.encodeNo (No.ou (n := n) a b)).length ≤ 2 * C + 3 := …
```

**def** `TGLExt.CotasCodificacaoPosfix.TabelaLimitada`

> Todos os nós da tabela têm código de no máximo C símbolos.

```lean
def TabelaLimitada {n : ℕ} (C : ℕ) (t : List (No n)) : Prop :=
  ∀ no ∈ t, (TM2ProcuraNo.encodeNo no).length ≤ C
```

**theorem** `TGLExt.CotasCodificacaoPosfix.internoNo_tabelaLimitada` (proof elided · prova elidida)

> Internar preserva a cota se o novo nó também a cumpre.

```lean
theorem internoNo_tabelaLimitada {n : ℕ} (C : ℕ) (no : No n) (t : List (No n))
    (ht : TabelaLimitada C t) (hno : (TM2ProcuraNo.encodeNo no).length ≤ C) :
    TabelaLimitada C (internoNo no t).1 := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.executaInstrucao_tabelaLimitada` (proof elided · prova elidida)

> Um passo preserva a cota C quando as folhas a cumprem e os novos binários
> são dominados por 2·|tabela|+3 ≤ C.

```lean
theorem executaInstrucao_tabelaLimitada {n : ℕ} (C : ℕ) (ins : Instrucao n)
    (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2)
    (ht : TabelaLimitada C s.2)
    (hfolha : (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length ≤ C)
    (hbin : 2 * s.2.length + 3 ≤ C) :
    TabelaLimitada C (executaInstrucao ins s).2 := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.executa_tabelaLimitada` (proof elided · prova elidida)

> A cota C vale durante toda a execução se K domina o número final de nós
> e C domina as folhas e os novos binários.

```lean
theorem executa_tabelaLimitada {n : ℕ} (C K : ℕ) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2)
    (ht : TabelaLimitada C s.2)
    (hp : ∀ ins ∈ p, (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length ≤ C)
    (hC : 2 * K + 3 ≤ C) (hK : s.2.length + p.length ≤ K) :
    TabelaLimitada C (executa p s).2 := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.codigoTabela_nos_le` (proof elided · prova elidida)

> A tabela serializada é limitada pelo número de nós e pelo maior payload.

```lean
theorem codigoTabela_nos_le {n : ℕ} (t : List (No n)) (C : ℕ)
    (ht : TabelaLimitada C t) :
    (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length ≤
      t.length * (C + 1) := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.internoE_tabelaLimitada` (proof elided · prova elidida)

> A conjunção canônica preserva a cota de payloads sob IDs válidos.

```lean
theorem internoE_tabelaLimitada {n : ℕ} (C a b : ℕ) (t : List (No n))
    (ha : a < t.length) (hb : b < t.length) (ht : TabelaLimitada C t)
    (hbin : 2 * t.length + 3 ≤ C) :
    TabelaLimitada C (internoE a b t).1 := …
```

**theorem** `TGLExt.CotasCodificacaoPosfix.internoOU_tabelaLimitada` (proof elided · prova elidida)

> A disjunção canônica preserva a cota de payloads sob IDs válidos.

```lean
theorem internoOU_tabelaLimitada {n : ℕ} (C a b : ℕ) (t : List (No n))
    (ha : a < t.length) (hb : b < t.length) (ht : TabelaLimitada C t)
    (hbin : 2 * t.length + 3 ≤ C) :
    TabelaLimitada C (internoOU a b t).1 := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.passoRodada_tabela_programa` (proof elided · prova elidida)

> Tabela e programa restante, somados, não crescem numa volta.

```lean
theorem passoRodada_tabela_programa {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    let r := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.passoRodada_pilha_programa` (proof elided · prova elidida)

> Pilha e programa restante, somados, também não crescem.

```lean
theorem passoRodada_pilha_programa {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    let r := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.encodePosfixTabela_tail_le` (proof elided · prova elidida)

> A cauda serializada nunca é maior que o programa atual.

```lean
theorem encodePosfixTabela_tail_le {n : ℕ} (p : List (Instrucao n)) :
    (PosfixTabelaNaFita.encodePosfixTabela p.tail).length ≤
      (PosfixTabelaNaFita.encodePosfixTabela p).length := …
```

**def** `TGLExt.InvarianteLacoPosfix.BomEstado`

> Invariante completa de uma volta, com cotas K, S, P e C.

```lean
def BomEstado {n : ℕ} (C K S P : ℕ) (q : LacoPosfixNaFita.EstadoLaco n) : Prop :=
  TabelaLimitada C q.2.2 ∧ PilhaValida q.2.1 q.2.2 ∧
  q.2.2.length + q.1.length ≤ K ∧ q.2.1.length + q.1.length ≤ S ∧
  (∀ ins ∈ q.1, (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length ≤ C) ∧
  (PosfixTabelaNaFita.encodePosfixTabela q.1).length ≤ P
```

**theorem** `TGLExt.InvarianteLacoPosfix.bomEstado_passoRodada` (proof elided · prova elidida)

> A invariante completa é preservada por passoRodada.

```lean
theorem bomEstado_passoRodada {n : ℕ} (C K S P : ℕ)
    (p : List (Instrucao n)) (s : List ℕ × List (No n))
    (hC : 2 * K + 3 ≤ C) (h : BomEstado C K S P (p, s)) :
    BomEstado C K S P (passoRodada p s) := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.codigoRodada_le_bomEstado` (proof elided · prova elidida)

> De BomEstado segue uma cota explícita para toda a fita da volta.

```lean
theorem codigoRodada_le_bomEstado {n : ℕ} (C K S P : ℕ) (q : EstadoLaco n)
    (h : BomEstado C K S P q) :
    (codigoRodada q.1 q.2).length ≤ P + S * (K + 2) + K * (C + 1) + 2 := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.bomEstado_itera` (proof elided · prova elidida)

> A invariante vale depois de qualquer número de avanços.

```lean
theorem bomEstado_itera {n : ℕ} (C K S P : ℕ) (k : ℕ) (q : EstadoLaco n)
    (hC : 2 * K + 3 ≤ C) (h : BomEstado C K S P q) :
    BomEstado C K S P (avanca^[k] q) := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.codigoRodada_itera_le` (proof elided · prova elidida)

> A cota da fita vale após qualquer número de avanços.

```lean
theorem codigoRodada_itera_le {n : ℕ} (C K S P : ℕ) (k : ℕ) (q : EstadoLaco n)
    (hC : 2 * K + 3 ≤ C) (h : BomEstado C K S P q) :
    (let q' := avanca^[k] q; codigoRodada q'.1 q'.2).length ≤
      P + S * (K + 2) + K * (C + 1) + 2 := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.mem_payload_le_codigoTabela` (proof elided · prova elidida)

> O payload de um registro, mais seu terminador, cabe na tabela serializada.

```lean
theorem mem_payload_le_codigoTabela (linhas : List (List CircuitSym))
    (linha : List CircuitSym) (h : linha ∈ linhas) :
    linha.length + 1 ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.codigoNoTotal_instrucao_length` (proof elided · prova elidida)

> O nó total de uma instrução tem o mesmo comprimento que sua serialização.

```lean
theorem codigoNoTotal_instrucao_length {n : ℕ} (ins : Instrucao n) :
    (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length =
      (encodeInstrucao ins).length := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.bomEstado_inicial` (proof elided · prova elidida)

> O estado inicial satisfaz BomEstado com parâmetros derivados somente de X.

```lean
theorem bomEstado_inicial {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n))
    (hv : PilhaValida s.1 s.2) :
    BomEstado (2 * (codigoRodada p s).length + 3)
      (codigoRodada p s).length (codigoRodada p s).length (codigoRodada p s).length (p, s) := …
```

**theorem** `TGLExt.InvarianteLacoPosfix.codigoRodada_itera_quadratica` (proof elided · prova elidida)

> A cota uniforme instanciada pela entrada é a quadrática 3X²+7X+2.

```lean
theorem codigoRodada_itera_quadratica {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2) (k : ℕ) :
    (let q := avanca^[k] (p, s); codigoRodada q.1 q.2).length ≤
      let X := …
```

**def** `TGLExt.LacoPosfixNaFita.custoUniforme`

> Custo uniforme de uma volta quando toda fita tem no máximo Q símbolos.

```lean
noncomputable def custoUniforme {n : ℕ} (M : MaquinaRodada n) (Q : ℕ) : ℕ :=
  M.time.eval Q + 2 * Q + 3
```

**theorem** `TGLExt.LacoPosfixNaFita.relogioLaco_le_fixed` (proof elided · prova elidida)

> Se Q domina todos os estados futuros, o relógio cresce linearmente no número de voltas.

```lean
theorem relogioLaco_le_fixed {n : ℕ} (M : MaquinaRodada n) (Q : ℕ) (k : ℕ)
    (q : EstadoLaco n)
    (hQ : ∀ j : ℕ, (let q' := avanca^[j] q; codigoRodada q'.1 q'.2).length ≤ Q) :
    relogioLaco M k q ≤ (k + 1) * custoUniforme M Q + 1 := …
```

**theorem** `TGLExt.LacoPosfixNaFita.relogioLaco_le_quadratico` (proof elided · prova elidida)

> A cota quadrática dos estados fornece uma cota explícita do relógio.

```lean
theorem relogioLaco_le_quadratico {n : ℕ} (M : MaquinaRodada n) (k : ℕ)
    (p : List (Instrucao n)) (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2) :
    relogioLaco M k (p, s) ≤
      (k + 1) * custoUniforme M
        (let X := (codigoRodada p s).length; 3 * X ^ 2 + 7 * X + 2) + 1 := …
```

**abbrev** `TGLExt.LacoPosfixNaFita.EstadoLacoValido`

> Estados do laço cuja pilha contém somente IDs válidos.

```lean
abbrev EstadoLacoValido (n : ℕ) :=
  {q : EstadoLaco n // PilhaValida q.2.1 q.2.2}
```

**def** `TGLExt.LacoPosfixNaFita.lacoCompleto_run`

> A última volta depois do fim é inerte, inclusive quando o programa já era vazio.

```lean
noncomputable def lacoCompleto_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M p.length)
        (List.map M.inputAlphabet.invFun (codigoRodada p s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M p.length (p, s)) := by
  have h := laco_run M p.length (p, s)
  rw [Function.iterate_succ_apply', avanca_itera_length] at h
  simpa [avanca, passoRodada] using h
```

**def** `TGLExt.LacoPosfixNaFita.pacoteLaco`

> Pacote inicial: |p| marcas constantes e a fita original como dados.

```lean
def pacoteLaco {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) : List (Option (Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) :=
  GoalPNP.PolynomialFuelInput.pack (Polynomial.C p.length)
    ((codigoRodada p s).map Sum.inl)
```

**theorem** `TGLExt.LacoPosfixNaFita.filter_isNone_map_some` (proof elided · prova elidida)

> Dados marcados não contêm marcas de combustível.

```lean
theorem filter_isNone_map_some {α β : Type} (f : α → β) (xs : List α) :
    (xs.map fun x => some (f x)).filter Option.isNone = [] := …
```

**theorem** `TGLExt.LacoPosfixNaFita.pacoteLaco_ticks` (proof elided · prova elidida)

> O pacote tem exatamente |p| marcas.

```lean
theorem pacoteLaco_ticks {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    Fronteira418.ticks M.tm (pacoteLaco M p s) = p.length := …
```

**theorem** `TGLExt.LacoPosfixNaFita.pacoteLaco_data` (proof elided · prova elidida)

> Os dados do pacote são exatamente a fita original marcada.

```lean
theorem pacoteLaco_data {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (pacoteLaco M p s).filterMap id = (codigoRodada p s).map Sum.inl := …
```

**def** `TGLExt.LacoPosfixNaFita.lacoPacote_run`

> Preparação seguida da execução completa do laço.

```lean
noncomputable def lacoPacote_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Turing.initList (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun
        (readOutRodada M)) (pacoteLaco M p s))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M p.length (p, s) + (2 * (pacoteLaco M p s).length + 2)) := …
```

**def** `TGLExt.LacoPosfixNaFita.estadoQuadratico`

> Quadrática usada na cota de tamanho dos estados.

```lean
noncomputable def estadoQuadratico : Polynomial ℕ := 3 * Polynomial.X ^ 2 + 7 * Polynomial.X + 2
```

**def** `TGLExt.LacoPosfixNaFita.custoUniformePoly`

> Forma polinomial do custo uniforme por volta do laço.

```lean
noncomputable def custoUniformePoly {n : ℕ} (M : MaquinaRodada n) : Polynomial ℕ :=
  M.time.comp estadoQuadratico + 2 * estadoQuadratico + 3
```

**def** `TGLExt.LacoPosfixNaFita.relogioPoly`

> Cota polinomial do relógio, contando no máximo X voltas úteis.

```lean
noncomputable def relogioPoly {n : ℕ} (M : MaquinaRodada n) : Polynomial ℕ :=
  (Polynomial.X + 1) * custoUniformePoly M + 1
```

**theorem** `TGLExt.LacoPosfixNaFita.custoUniformePoly_eval` (proof elided · prova elidida)

> O custo polinomial avaliado em Q coincide com custoUniforme M Q.

```lean
theorem custoUniformePoly_eval {n : ℕ} (M : MaquinaRodada n) (X : ℕ) :
    (custoUniformePoly M).eval X = custoUniforme M (estadoQuadratico.eval X) := …
```

**def** `TGLExt.LacoPosfixNaFita.lacoCompleto_computaEmTempoPolinomial`

> Máquina polinomial completa: pacote inicial → estado final da execução pós-fixada.

```lean
noncomputable def lacoCompleto_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime (fun q : EstadoLacoValido n => pacoteLaco M q.1.1 q.1.2) id
      (fun q => codigoRodada [] (executa q.1.1 q.1.2)) := …
```

**theorem** `TGLExt.LacoPosfixNaFita.pilhaValida_vazia` (proof elided · prova elidida)

> O estado vazio é válido para iniciar qualquer travessia pós-fixada.

```lean
theorem pilhaValida_vazia {n : ℕ} :
    PilhaValida ([] : List ℕ) ([] : List (No n)) := …
```

**def** `TGLExt.LacoPosfixNaFita.estadoInicialPosfix`

> Entrada inicial do laço especializada à travessia de um DAG.

```lean
def estadoInicialPosfix {n : ℕ} (d : Dag n) : EstadoLacoValido n :=
  ⟨(posfix d, ([], [])), pilhaValida_vazia⟩
```

**def** `TGLExt.LacoPosfixNaFita.leituraEstadoFinal`

> Leitura semântica de um estado final: uma única raiz é avaliada na tabela final.

```lean
def leituraEstadoFinal {n : ℕ} (x : Fin n → Bool)
    (s : List ℕ × List (No n)) : Option Bool :=
  match s with
  | ([i], t) => avaliaID t x (i + 1) i
  | _ => none
```

**theorem** `TGLExt.LacoPosfixNaFita.leituraEstadoFinal_posfix` (proof elided · prova elidida)

> A travessia pós-fixada lê no estado final exatamente o DAG de entrada.

```lean
theorem leituraEstadoFinal_posfix {n : ℕ} (d : Dag n) (x : Fin n → Bool) :
    leituraEstadoFinal x (executa (posfix d) ([], [])) = some (avalia x d) := …
```

**theorem** `TGLExt.LacoPosfixNaFita.leituraEstadoFinal_e_sat` (proof elided · prova elidida)

> O estado final da travessia do DAG plenamente eliminado decide SAT.

```lean
theorem leituraEstadoFinal_e_sat {n : ℕ} (f : CNF n) :
    leituraEstadoFinal (fun _ => false)
      (executa (posfix (eliminaListaCanonica (List.finRange n) (dagFormula f))) ([], [])) =
        some true ↔ SAT f := …
```

**def** `TGLExt.RespostaConstantePosfix.CobertoPor`

> Todas as letras do DAG têm suas variáveis na lista fornecida.

```lean
def CobertoPor {n : ℕ} (is : List (Fin n)) : Dag n → Prop
  | .falso => True
  | .verdadeiro => True
  | .letra l => l.var ∈ is
  | .e a b => CobertoPor is a ∧ CobertoPor is b
  | .ou a b => CobertoPor is a ∧ CobertoPor is b
```

**theorem** `TGLExt.RespostaConstantePosfix.coberto_finRange` (proof elided · prova elidida)

> Toda variável de um DAG de aridade n está em finRange n.

```lean
theorem coberto_finRange {n : ℕ} (d : Dag n) : CobertoPor (List.finRange n) d := …
```

**theorem** `TGLExt.RespostaConstantePosfix.coberto_eCanon` (proof elided · prova elidida)

> A conjunção canônica não introduz variáveis.

```lean
theorem coberto_eCanon {n : ℕ} {is : List (Fin n)} {a b : Dag n}
    (ha : CobertoPor is a) (hb : CobertoPor is b) : CobertoPor is (eCanon a b) := …
```

**theorem** `TGLExt.RespostaConstantePosfix.coberto_ouCanon` (proof elided · prova elidida)

> A disjunção canônica não introduz variáveis.

```lean
theorem coberto_ouCanon {n : ℕ} {is : List (Fin n)} {a b : Dag n}
    (ha : CobertoPor is a) (hb : CobertoPor is b) : CobertoPor is (ouCanon a b) := …
```

**theorem** `TGLExt.RespostaConstantePosfix.coberto_canon` (proof elided · prova elidida)

> Canonicalizar não introduz variáveis.

```lean
theorem coberto_canon {n : ℕ} {is : List (Fin n)} (d : Dag n)
    (h : CobertoPor is d) : CobertoPor is (canon d) := …
```

**theorem** `TGLExt.RespostaConstantePosfix.coberto_restringe` (proof elided · prova elidida)

> Restringir a primeira variável remove essa variável da cobertura.

```lean
theorem coberto_restringe {n : ℕ} (i : Fin n) (b : Bool) (d : Dag n) (is : List (Fin n))
    (h : CobertoPor (i :: is) d) : CobertoPor is (restringe i b d) := …
```

**theorem** `TGLExt.RespostaConstantePosfix.coberto_elimina` (proof elided · prova elidida)

> Eliminar a primeira variável remove essa variável da cobertura.

```lean
theorem coberto_elimina {n : ℕ} (i : Fin n) (d : Dag n) (is : List (Fin n))
    (h : CobertoPor (i :: is) d) : CobertoPor is (elimina i d) := …
```

**theorem** `TGLExt.RespostaConstantePosfix.coberto_eliminaListaCanonica` (proof elided · prova elidida)

> Ao fim da lista, nenhuma variável resta no DAG canonicalizado.

```lean
theorem coberto_eliminaListaCanonica {n : ℕ} (is : List (Fin n)) (d : Dag n)
    (h : CobertoPor is d) : CobertoPor [] (eliminaListaCanonica is d) := …
```

**theorem** `TGLExt.RespostaConstantePosfix.canon_coberto_nil_const` (proof elided · prova elidida)

> Um DAG sem variáveis canonicaliza para uma das duas constantes.

```lean
theorem canon_coberto_nil_const {n : ℕ} (d : Dag n) (h : CobertoPor [] d) :
    canon d = .falso ∨ canon d = .verdadeiro := …
```

**def** `TGLExt.RespostaConstantePosfix.dagResposta`

> DAG de resposta: uma última canonicalização também trata o caso sem variáveis.

```lean
def dagResposta {n : ℕ} (f : CNF n) : Dag n :=
  canon (eliminaListaCanonica (List.finRange n) (dagFormula f))
```

**theorem** `TGLExt.RespostaConstantePosfix.dagResposta_const` (proof elided · prova elidida)

> A resposta final é literalmente falso ou verdadeiro.

```lean
theorem dagResposta_const {n : ℕ} (f : CNF n) :
    dagResposta f = .falso ∨ dagResposta f = .verdadeiro := …
```

**def** `TGLExt.RespostaConstantePosfix.bitDoNo`

> Bit denotado por um nó constante; os demais casos são falsos por totalidade.

```lean
def bitDoNo {n : ℕ} : No n → Bool
  | .verdadeiro => true
  | _ => false
```

**def** `TGLExt.RespostaConstantePosfix.bitRaizInternada`

> Bit lido no nó apontado pela raiz do interning vazio.

```lean
def bitRaizInternada {n : ℕ} (d : Dag n) : Bool :=
  match (internoDAG d []).1[(internoDAG d []).2]? with
  | some no => bitDoNo no
  | none => false
```

**theorem** `TGLExt.RespostaConstantePosfix.bitRaizInternada_dagResposta` (proof elided · prova elidida)

> O bit da raiz da resposta final é exatamente o decisor canônico.

```lean
theorem bitRaizInternada_dagResposta {n : ℕ} (f : CNF n) :
    bitRaizInternada (dagResposta f) = decideDAGCanonica f := …
```

**theorem** `TGLExt.RespostaConstantePosfix.bitRaizInternada_e_sat` (proof elided · prova elidida)

> O nó-raiz da tabela final fornece um bit que decide SAT.

```lean
theorem bitRaizInternada_e_sat {n : ℕ} (f : CNF n) :
    bitRaizInternada (dagResposta f) = true ↔ SAT f := …
```

**theorem** `TGLExt.RespostaConstantePosfix.executa_dagResposta` (proof elided · prova elidida)

> Depois da resposta constante, a pilha contém só 0 e a tabela só o nó da resposta.

```lean
theorem executa_dagResposta {n : ℕ} (f : CNF n) :
    executa (posfix (dagResposta f)) ([], []) =
      if decideDAGCanonica f then
        ([0], [No.verdadeiro (n := n)])
      else
        ([0], [No.falso (n := n)]) := …
```

**def** `TGLExt.RespostaConstantePosfix.fitaResposta`

> As únicas duas fitas finais da resposta: seis símbolos, com o bit no quinto.

```lean
def fitaResposta (b : Bool) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  [.separador, .dado .endMark, .fimRegistro, .separador,
    .dado (if b then .constTrueMark else .constFalseMark), .fimRegistro]
```

**theorem** `TGLExt.RespostaConstantePosfix.codigoRodada_dagResposta` (proof elided · prova elidida)

> A fita produzida pelo laço sobre a resposta é exatamente a fita booleana de seis símbolos.

```lean
theorem codigoRodada_dagResposta {n : ℕ} (f : CNF n) :
    codigoRodada [] (executa (posfix (dagResposta f)) ([], [])) =
      fitaResposta (decideDAGCanonica f) := …
```

**def** `TGLExt.RespostaConstantePosfix.ehSimboloVerdadeiro`

> Reconhece o único dado que representa a resposta verdadeira.

```lean
def ehSimboloVerdadeiro : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .constTrueMark => true
  | _ => false
```

**def** `TGLExt.RespostaConstantePosfix.bitDaFitaResposta`

> Leitura total do quinto símbolo: só constTrueMark nessa posição produz verdadeiro.

```lean
def bitDaFitaResposta (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : Bool :=
  match xs with
  | _ :: _ :: _ :: _ :: s :: _ => ehSimboloVerdadeiro s
  | _ => false
```

**theorem** `TGLExt.RespostaConstantePosfix.bitDaFitaResposta_fita` (proof elided · prova elidida)

> A leitura do quinto símbolo recupera o bit da fita de resposta.

```lean
theorem bitDaFitaResposta_fita (b : Bool) : bitDaFitaResposta (fitaResposta b) = b := …
```

**theorem** `TGLExt.RespostaConstantePosfix.bitDaFitaResposta_dagResposta` (proof elided · prova elidida)

> O leitor da fita final produz exatamente o bit do decisor canônico.

```lean
theorem bitDaFitaResposta_dagResposta {n : ℕ} (f : CNF n) :
    bitDaFitaResposta (codigoRodada [] (executa (posfix (dagResposta f)) ([], []))) =
      decideDAGCanonica f := …
```

**theorem** `TGLExt.RespostaConstantePosfix.bitDaFitaResposta_e_sat` (proof elided · prova elidida)

> O quinto símbolo da fita final decide SAT.

```lean
theorem bitDaFitaResposta_e_sat {n : ℕ} (f : CNF n) :
    bitDaFitaResposta (codigoRodada [] (executa (posfix (dagResposta f)) ([], []))) = true ↔
      SAT f := …
```

**inductive** `TGLExt.LeitorRespostaNaFita.Rotulo`

> Rótulos do leitor: quatro descartes, leitura do quinto, emissão e parada.

```lean
inductive Rotulo where
  | p0 | p1 | p2 | p3 | le | emite (b : Bool) | descarta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.LeitorRespostaNaFita.programa`

> Programa total do leitor da resposta. Fitas curtas emitem falso.

```lean
noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym) Bool where
  Label := Rotulo
  main := .p0
  op
