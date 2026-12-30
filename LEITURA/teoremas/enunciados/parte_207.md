<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 207 of 224 · parte 207 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_206.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_208.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

private theorem limpa_eval (segundo : Bool) (alvo : CircuitSym)
    (R : List Sym) (saida : List Bool) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[R.length + 1]
      (some (cfg segundo alvo .limpa R saida [] buffer)) =
    some (cfg segundo alvo .fim [] saida []) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.bitSelecao_map` (proof elided · prova elidida)

> A recursão sobre códigos coincide com a indexação da tabela de nós original.

```lean
private theorem bitSelecao_map {n : ℕ} (alvo : CircuitSym) (i : ℕ) (t : List (No n)) :
    bitSelecao alvo i (t.map TM2ProcuraNo.encodeNo) =
      match t[i]? with
      | some no => decide ((TM2ProcuraNo.encodeNo no).head? = some alvo)
      | none => false := …
```

**def** `TGLExt.GuardaNoIndiceNaFita.passosGuarda`

> Custo exato total da carga, seleção, limpeza e parada.

```lean
def passosGuarda (segundo : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  2 * a + 2 * b + passosSelecao (if segundo then b else a) linhas +
    (restoSelecao (if segundo then b else a) linhas).length + 8
```

**def** `TGLExt.GuardaNoIndiceNaFita.guardaNoIndice_run`

> Execução completa da guarda sobre o mesmo domínio binário do comparador de IDs.

```lean
def guardaNoIndice_run {n : ℕ} (segundo : Bool) (alvo : CircuitSym)
    (a b : ℕ) (t : List (No n)) :
    EvalsToInTime (step (programa segundo alvo))
      (initialCfg (programa segundo alvo)
        (entradaPrepara a b (t.map TM2ProcuraNo.encodeNo)))
      (some (haltCfg (programa segundo alvo) [guardaNoIndice segundo alvo a b t]))
      (passosGuarda segundo a b (t.map TM2ProcuraNo.encodeNo)) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.passosSelecao_le` (proof elided · prova elidida)

> A seleção custa no máximo duas vezes a tabela, o índice e quatro passos.

```lean
private theorem passosSelecao_le (i : ℕ) (linhas : List (List CircuitSym)) :
    passosSelecao i linhas ≤
      2 * (TM2ProcuraCodigos.codigoTabela linhas).length + i + 4 := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.restoSelecao_length_le` (proof elided · prova elidida)

> O sufixo restante nunca é maior que a tabela codificada original.

```lean
private theorem restoSelecao_length_le (i : ℕ) (linhas : List (List CircuitSym)) :
    (restoSelecao i linhas).length ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.passosGuarda_le` (proof elided · prova elidida)

> O relógio exato é majorado por `6*X+30` no tamanho da entrada.

```lean
private theorem passosGuarda_le (segundo : Bool) (a b : ℕ)
    (linhas : List (List CircuitSym)) :
    passosGuarda segundo a b linhas ≤ 6 * (entradaPrepara a b linhas).length + 30 := …
```

**def** `TGLExt.GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial`

> A guarda no índice é computável em tempo polinomial com codificação booleana.

```lean
noncomputable def guardaNoIndice_computaEmTempoPolinomial
    (n : ℕ) (segundo : Bool) (alvo : CircuitSym) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo))
      Turing.TM2Comp.boolEncoding
      (fun p => guardaNoIndice segundo alvo p.1 p.2.1 p.2.2) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.guardaNoIndice_constFalse` (proof elided · prova elidida)

> A marca física de falso é exatamente a consulta ao nó falso.

```lean
theorem guardaNoIndice_constFalse {n : ℕ} (segundo : Bool) (a b : ℕ) (t : List (No n)) :
    guardaNoIndice segundo .constFalseMark a b t =
      decide (t[if segundo then b else a]? = some No.falso) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.guardaNoIndice_constTrue` (proof elided · prova elidida)

> A marca física de verdadeiro é exatamente a consulta ao nó verdadeiro.

```lean
theorem guardaNoIndice_constTrue {n : ℕ} (segundo : Bool) (a b : ℕ) (t : List (No n)) :
    guardaNoIndice segundo .constTrueMark a b t =
      decide (t[if segundo then b else a]? = some No.verdadeiro) := …
```

**inductive** `TGLExt.ExtraiTabelaDoResultado.Rotulo`

> Controle do adaptador que remove a resposta unária e preserva a tabela.

```lean
inductive Rotulo (Γ : Type) [Fintype Γ] where
  | move | descarta | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo Γ) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.ExtraiTabelaDoResultado.programa`

> A entrada é toda invertida; o sufixo da resposta é descartado antes da emissão.

```lean
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (TM2ProcuraCodigos.Simbolo Γ) (TM2ProcuraCodigos.Simbolo Γ) where
  Label := Rotulo Γ
  main := .move
  op
    | .move => .moveInputWork₁ .descarta fun _ => .move
    | .descarta => .popWork₁ .fim fun s => if s = .separador then .emite else .descarta
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt
```

**def** `TGLExt.ExtraiTabelaDoResultado.cfg`

```lean
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada trabalho saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ) := none) : BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.ExtraiTabelaDoResultado.move_eval` (proof elided · prova elidida)

```lean
private theorem move_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada trabalho saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[entrada.length + 1]
      (some (cfg .move entrada trabalho saida buffer)) =
    some (cfg .descarta [] (entrada.reverse ++ trabalho) saida none) := …
```

**theorem** `TGLExt.ExtraiTabelaDoResultado.descarta_eval` (proof elided · prova elidida)

> O índice no fim da fita vira o prefixo da pilha e é descartado em `i + 1` passos.

```lean
private theorem descarta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (i : ℕ) (tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[i + 1]
      (some (cfg .descarta []
        (List.replicate i .fimRegistro ++ .separador :: tabela) saida buffer)) =
    some (cfg .emite [] tabela saida (some .separador)) := …
```

**theorem** `TGLExt.ExtraiTabelaDoResultado.emite_eval` (proof elided · prova elidida)

```lean
private theorem emite_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (trabalho saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * trabalho.length + 1]
      (some (cfg .emite [] trabalho saida buffer)) =
    some (cfg .fim [] [] (trabalho.reverse ++ saida) none) := …
```

**theorem** `TGLExt.ExtraiTabelaDoResultado.fim_eval` (proof elided · prova elidida)

```lean
private theorem fim_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (saida : List (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ))) (some (cfg .fim [] [] saida)) =
      some (haltCfg (programa Γ) saida) := …
```

**theorem** `TGLExt.ExtraiTabelaDoResultado.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.ExtraiTabelaDoResultado.umaEtapa` (proof elided · prova elidida)

```lean
private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**def** `TGLExt.ExtraiTabelaDoResultado.passosExtrai`

> Custo total de retirar `separador :: replicate i fimRegistro` da tabela.

```lean
def passosExtrai {Γ : Type} (tabela : List (TM2ProcuraCodigos.Simbolo Γ)) (i : ℕ) : ℕ :=
  3 * tabela.length + 2 * i + 5
```

**def** `TGLExt.ExtraiTabelaDoResultado.extrai_run`

> Execução completa do adaptador de resultado para tabela.

```lean
def extrai_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela : List (TM2ProcuraCodigos.Simbolo Γ)) (i : ℕ) :
    EvalsToInTime (step (programa Γ))
      (initialCfg (programa Γ) (tabela ++ .separador :: List.replicate i .fimRegistro))
      (some (haltCfg (programa Γ) tabela)) (passosExtrai tabela i) := …
```

**def** `TGLExt.ExtraiTabelaDoResultado.extraiResultado_computaEmTempoPolinomial`

> O adaptador de resultado tem relógio linear no comprimento da fita.

```lean
noncomputable def extraiResultado_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      InternoNaFita.codigoResultadoInterno id
      (fun r : List (No n) × ℕ =>
        TM2ProcuraCodigos.codigoTabela (r.1.map TM2ProcuraNo.encodeNo)) := …
```

**def** `TGLExt.ExtraiTabelaDoResultado.tabelaDoInterno_computaEmTempoPolinomial`

> A tabela depois do interning pode ser passada adiante sem copiar o índice.

```lean
noncomputable def tabelaDoInterno_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.codigoTabela ((internoNo p.1 p.2).1.map TM2ProcuraNo.encodeNo)) := …
```

**def** `TGLExt.CodecDagNaFita.encodeDag`

> Serialização prefixada de um DAG; os filhos são recuperados sequencialmente.

```lean
def encodeDag {n : ℕ} : Dag n → List CircuitSym
  | .falso => [.constFalseMark]
  | .verdadeiro => [.constTrueMark]
  | .letra l => .inputMark :: (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | .e a b => .andMark :: (encodeDag a ++ encodeDag b)
  | .ou a b => .orMark :: (encodeDag a ++ encodeDag b)
```

**def** `TGLExt.CodecDagNaFita.decodeLetra`

> Leitura de uma letra depois dos marcadores de entrada e sinal.

```lean
def decodeLetra {n : ℕ} (pos : Bool) (input : List CircuitSym) :
    Option (Dag n × List CircuitSym) :=
  match decNat input with
  | none => none
  | some (i, rest) =>
      if h : i < n then
        some (.letra { var := ⟨i, h⟩, pos := pos }, rest)
      else none
```

**def** `TGLExt.CodecDagNaFita.decodeDagFuel`

> Decodificação prefixada com combustível estrutural explícito.

```lean
def decodeDagFuel {n : ℕ} : ℕ → List CircuitSym → Option (Dag n × List CircuitSym)
  | 0, _ => none
  | _ + 1, [] => none
  | _ + 1, .constFalseMark :: rest => some (.falso, rest)
  | _ + 1, .constTrueMark :: rest => some (.verdadeiro, rest)
  | fuel + 1, .inputMark :: sinal :: rest =>
      match sinal with
      | .constFalseMark => decodeLetra false rest
      | .constTrueMark => decodeLetra true rest
      | _ => none
  | fuel + 1, .andMark :: rest => do
      let (a, restA) ← decodeDagFuel fuel rest
      let (b, restB) ← decodeDagFuel fuel restA
      pure (.e a b, restB)
  | fuel + 1, .orMark :: rest => do
      let (a, restA) ← decodeDagFuel fuel rest
      let (b, restB) ← decodeDagFuel fuel restA
      pure (.ou a b, restB)
  | _ + 1, _ => none
```

**theorem** `TGLExt.CodecDagNaFita.tamanho_le_encodeDag_length` (proof elided · prova elidida)

> Todo DAG tem pelo menos tantos símbolos quanto construtores.

```lean
theorem tamanho_le_encodeDag_length {n : ℕ} (d : Dag n) :
    tamanho d ≤ (encodeDag d).length := …
```

**theorem** `TGLExt.CodecDagNaFita.decodeDagFuel_encodeDag` (proof elided · prova elidida)

> Round-trip prefixado para qualquer combustível pelo menos igual ao tamanho.

```lean
theorem decodeDagFuel_encodeDag {n : ℕ} (d : Dag n) :
    ∀ (rest : List CircuitSym) (fuel : ℕ), tamanho d ≤ fuel →
      decodeDagFuel fuel (encodeDag d ++ rest) = some (d, rest) := …
```

**def** `TGLExt.CodecDagNaFita.decodeDag`

> O decodificador usa o comprimento da própria fita como combustível suficiente.

```lean
def decodeDag {n : ℕ} (input : List CircuitSym) : Option (Dag n × List CircuitSym) :=
  decodeDagFuel (input.length + 1) input
```

**theorem** `TGLExt.CodecDagNaFita.decodeDag_encodeDag` (proof elided · prova elidida)

> A serialização seguida da decodificação recupera o DAG e não deixa sufixo.

```lean
theorem decodeDag_encodeDag {n : ℕ} (d : Dag n) :
    decodeDag (encodeDag d) = some (d, []) := …
```

**theorem** `TGLExt.CodecDagNaFita.encodeDag_injective` (proof elided · prova elidida)

> O codec prefixado é injetivo para cada aridade fixa.

```lean
theorem encodeDag_injective {n : ℕ} : Function.Injective (@encodeDag n) := …
```

**inductive** `TGLExt.PostfixDAGNaFita.Instrucao`

> Instruções de uma máquina de pilha: folhas internam um nó; E/OU consomem dois IDs.

```lean
inductive Instrucao (n : ℕ) where
  | falso | verdadeiro | letra (l : Literal n) | e | ou
```

**def** `TGLExt.PostfixDAGNaFita.posfix`

> Travessia pós-fixada: os filhos vêm antes do pai.

```lean
def posfix {n : ℕ} : Dag n → List (Instrucao n)
  | .falso => [.falso]
  | .verdadeiro => [.verdadeiro]
  | .letra l => [.letra l]
  | .e a b => posfix a ++ posfix b ++ [.e]
  | .ou a b => posfix a ++ posfix b ++ [.ou]
```

**theorem** `TGLExt.PostfixDAGNaFita.posfix_length` (proof elided · prova elidida)

> O tamanho da travessia é exatamente o número de construtores do DAG.

```lean
theorem posfix_length {n : ℕ} (d : Dag n) : (posfix d).length = tamanho d := …
```

**def** `TGLExt.PostfixDAGNaFita.executaInstrucao`

> Um passo da pilha; entradas malformadas de E/OU ficam inertes.

```lean
def executaInstrucao {n : ℕ} (ins : Instrucao n) (s : List ℕ × List (No n)) :
    List ℕ × List (No n) :=
  match ins with
  | .falso =>
      let r := internoNo .falso s.2
      (r.2 :: s.1, r.1)
  | .verdadeiro =>
      let r := internoNo .verdadeiro s.2
      (r.2 :: s.1, r.1)
  | .letra l =>
      let r := internoNo (.letra l) s.2
      (r.2 :: s.1, r.1)
  | .e =>
      match s.1 with
      | b :: a :: rest =>
          let r := internoNo (.e a b) s.2
          (r.2 :: rest, r.1)
      | _ => s
  | .ou =>
      match s.1 with
      | b :: a :: rest =>
          let r := internoNo (.ou a b) s.2
          (r.2 :: rest, r.1)
      | _ => s
```

**def** `TGLExt.PostfixDAGNaFita.executa`

> Execução sequencial da travessia, da esquerda para a direita.

```lean
def executa {n : ℕ} (programa : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List ℕ × List (No n) :=
  programa.foldl (fun estado ins => executaInstrucao ins estado) s
```

**theorem** `TGLExt.PostfixDAGNaFita.executa_append` (proof elided · prova elidida)

> Concatenação de programas é composição de execuções.

```lean
theorem executa_append {n : ℕ} (p q : List (Instrucao n)) (s : List ℕ × List (No n)) :
    executa (p ++ q) s = executa q (executa p s) := …
```

**theorem** `TGLExt.PostfixDAGNaFita.executa_posfix` (proof elided · prova elidida)

> A pilha de execução contém exatamente a raiz produzida por `internoDAG`.

```lean
theorem executa_posfix {n : ℕ} (d : Dag n) :
    ∀ (pilha : List ℕ) (t : List (No n)),
      executa (posfix d) (pilha, t) =
        ((internoDAG d t).2 :: pilha, (internoDAG d t).1) := …
```

**def** `TGLExt.PostfixDAGNaFita.encodeInstrucao`

> Cada instrução usa o mesmo bloco de símbolos do nó correspondente.

```lean
def encodeInstrucao {n : ℕ} : Instrucao n → List CircuitSym
  | .falso => [.constFalseMark]
  | .verdadeiro => [.constTrueMark]
  | .letra l => .inputMark :: (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | .e => [.andMark]
  | .ou => [.orMark]
```

**def** `TGLExt.PostfixDAGNaFita.encodePosfix`

> Serialização de um programa pós-fixado por concatenação dos blocos.

```lean
def encodePosfix {n : ℕ} (p : List (Instrucao n)) : List CircuitSym :=
  p.flatMap encodeInstrucao
```

**theorem** `TGLExt.PostfixDAGNaFita.encodePosfix_length_posfix` (proof elided · prova elidida)

> A serialização pós-fixada tem o mesmo comprimento da codificação prefixada.

```lean
theorem encodePosfix_length_posfix {n : ℕ} (d : Dag n) :
    (encodePosfix (posfix d)).length = (CodecDagNaFita.encodeDag d).length := …
```

**def** `TGLExt.PostfixDAGNaFita.decodeInstrucao`

> Um passo do parser de pilha sobre instruções já reconhecidas.

```lean
def decodeInstrucao {n : ℕ} (ins : Instrucao n) (pilha : List (Dag n)) :
    Option (List (Dag n)) :=
  match ins with
  | .falso => some (.falso :: pilha)
  | .verdadeiro => some (.verdadeiro :: pilha)
  | .letra l => some (.letra l :: pilha)
  | .e =>
      match pilha with
      | b :: a :: rest => some (.e a b :: rest)
      | _ => none
  | .ou =>
      match pilha with
      | b :: a :: rest => some (.ou a b :: rest)
      | _ => none
```

**def** `TGLExt.PostfixDAGNaFita.decodePosfix`

> Parser sequencial; qualquer instrução malformada faz a leitura falhar.

```lean
def decodePosfix {n : ℕ} : List (Instrucao n) → List (Dag n) → Option (List (Dag n))
  | [], pilha => some pilha
  | ins :: p, pilha =>
      match decodeInstrucao ins pilha with
      | none => none
      | some pilha' => decodePosfix p pilha'
```

**theorem** `TGLExt.PostfixDAGNaFita.decodePosfix_append` (proof elided · prova elidida)

> Concatenação de instruções é composição dos parsers.

```lean
theorem decodePosfix_append {n : ℕ} (p q : List (Instrucao n)) (pilha : List (Dag n)) :
    decodePosfix (p ++ q) pilha =
      (decodePosfix p pilha).bind fun pilha' => decodePosfix q pilha' := …
```

**theorem** `TGLExt.PostfixDAGNaFita.decodePosfix_posfix` (proof elided · prova elidida)

> O parser recupera o DAG e preserva qualquer pilha inicial.

```lean
theorem decodePosfix_posfix {n : ℕ} (d : Dag n) :
    ∀ pilha : List (Dag n), decodePosfix (posfix d) pilha = some (d :: pilha) := …
```

**def** `TGLExt.PostfixDAGNaFita.decodePosfixUnico`

> O programa aceito deve deixar exatamente um DAG na pilha vazia inicial.

```lean
def decodePosfixUnico {n : ℕ} (p : List (Instrucao n)) : Option (Dag n) :=
  match decodePosfix p [] with
  | some [d] => some d
  | _ => none
```

**theorem** `TGLExt.PostfixDAGNaFita.decodePosfixUnico_posfix` (proof elided · prova elidida)

> Round-trip total da travessia pós-fixada.

```lean
theorem decodePosfixUnico_posfix {n : ℕ} (d : Dag n) :
    decodePosfixUnico (posfix d) = some d := …
```

**theorem** `TGLExt.PostfixDAGNaFita.posfix_injective` (proof elided · prova elidida)

> Portanto a própria travessia é injetiva.

```lean
theorem posfix_injective {n : ℕ} : Function.Injective (@posfix n) := …
```

**def** `TGLExt.LeitorPosfixNaFita.decodeInstrucaoSimbolo`

> Reconhece uma instrução e devolve o sufixo ainda não lido.

```lean
def decodeInstrucaoSimbolo {n : ℕ} : List CircuitSym → Option (Instrucao n × List CircuitSym)
  | .constFalseMark :: rest => some (.falso, rest)
  | .constTrueMark :: rest => some (.verdadeiro, rest)
  | .andMark :: rest => some (.e, rest)
  | .orMark :: rest => some (.ou, rest)
  | .inputMark :: sinal :: rest =>
      match sinal with
      | .constFalseMark | .constTrueMark =>
          match decNat rest with
          | none => none
          | some (i, sufixo) =>
              if h : i < n then
                some (.letra { var := ⟨i, h⟩, pos := sinal = .constTrueMark }, sufixo)
              else none
      | _ => none
  | _ => none
```

**theorem** `TGLExt.LeitorPosfixNaFita.decodeInstrucaoSimbolo_encode` (proof elided · prova elidida)

> Todo bloco codificado é reconhecido exatamente como a instrução original.

```lean
theorem decodeInstrucaoSimbolo_encode {n : ℕ} (ins : Instrucao n) (rest : List CircuitSym) :
    decodeInstrucaoSimbolo (encodeInstrucao ins ++ rest) = some (ins, rest) := …
```

**theorem** `TGLExt.LeitorPosfixNaFita.encodeInstrucao_nonempty` (proof elided · prova elidida)

> Todo bloco tem ao menos um símbolo.

```lean
theorem encodeInstrucao_nonempty {n : ℕ} (ins : Instrucao n) :
    1 ≤ (encodeInstrucao ins).length := …
```

**theorem** `TGLExt.LeitorPosfixNaFita.length_le_encodePosfix_length` (proof elided · prova elidida)

> O número de instruções não excede o comprimento da serialização.

```lean
theorem length_le_encodePosfix_length {n : ℕ} (p : List (Instrucao n)) :
    p.length ≤ (encodePosfix p).length := …
```

**def** `TGLExt.LeitorPosfixNaFita.decodeProgramaFuel`

> Parser do fluxo inteiro, com combustível explícito e parada em lista vazia.

```lean
def decodeProgramaFuel {n : ℕ} : ℕ → List CircuitSym → Option (List (Instrucao n))
  | 0, _ => none
  | _ + 1, [] => some []
  | fuel + 1, input =>
      match decodeInstrucaoSimbolo input with
      | none => none
      | some (ins, rest) =>
          match decodeProgramaFuel fuel rest with
          | none => none
          | some instrucoes => some (ins :: instrucoes)
```

**theorem** `TGLExt.LeitorPosfixNaFita.decodeProgramaFuel_encodePosfix` (proof elided · prova elidida)

> O parser reconhece o fluxo serializado quando há mais combustível que instruções.

```lean
theorem decodeProgramaFuel_encodePosfix {n : ℕ} (p : List (Instrucao n)) :
    ∀ fuel : ℕ, p.length < fuel → decodeProgramaFuel fuel (encodePosfix p) = some p := …
```

**def** `TGLExt.LeitorPosfixNaFita.decodePrograma`

> O parser total usa o comprimento da fita mais um como combustível.

```lean
def decodePrograma {n : ℕ} (input : List CircuitSym) : Option (List (Instrucao n)) :=
  decodeProgramaFuel (input.length + 1) input
```

**theorem** `TGLExt.LeitorPosfixNaFita.decodePrograma_encodePosfix` (proof elided · prova elidida)

> Round-trip total da serialização de qualquer lista de instruções.

```lean
theorem decodePrograma_encodePosfix {n : ℕ} (p : List (Instrucao n)) :
    decodePrograma (encodePosfix p) = some p := …
```

**theorem** `TGLExt.LeitorPosfixNaFita.encodePosfix_injective` (proof elided · prova elidida)

> A serialização de programas pós-fixados é injetiva.

```lean
theorem encodePosfix_injective {n : ℕ} : Function.Injective (@encodePosfix n) := …
```

**def** `TGLExt.LeitorPosfixNaFita.encodeDagPostfix`

> O codec físico de um DAG é a serialização da sua travessia pós-fixada.

```lean
def encodeDagPostfix {n : ℕ} (d : Dag n) : List CircuitSym := encodePosfix (posfix d)
```

**theorem** `TGLExt.LeitorPosfixNaFita.encodeDagPostfix_injective` (proof elided · prova elidida)

> O codec físico pós-fixado de DAGs é injetivo.

```lean
theorem encodeDagPostfix_injective {n : ℕ} : Function.Injective (@encodeDagPostfix n) := …
```

**def** `TGLExt.EstadoPosfixNaFita.codigoPilha`

> Uma pilha de IDs é uma tabela de números unários terminados.

```lean
def codigoPilha (pilha : List ℕ) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoTabela (pilha.map encNat)
```

**def** `TGLExt.EstadoPosfixNaFita.codigoEstado`

> Estado completo: pilha, separador externo e tabela de nós.

```lean
def codigoEstado {n : ℕ} (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador :: TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)
```

**def** `TGLExt.EstadoPosfixNaFita.entradaInstrucao`

> Entrada de um passo: instrução e estado, separados por uma marca externa.

```lean
def entradaInstrucao {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins) ++ .separador :: codigoEstado pilha t
```

**theorem** `TGLExt.EstadoPosfixNaFita.codigoEstado_length` (proof elided · prova elidida)

> Tamanho exato do estado serializado.

```lean
theorem codigoEstado_length {n : ℕ} (pilha : List ℕ) (t : List (No n)) :
    (codigoEstado pilha t).length =
      (codigoPilha pilha).length +
        (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 1 := …
```

**def** `TGLExt.EstadoPosfixNaFita.PilhaValida`

> Todo ID na pilha é uma referência válida na tabela corrente.

```lean
def PilhaValida {n : ℕ} (pilha : List ℕ) (t : List (No n)) : Prop :=
  ∀ i ∈ pilha, i < t.length
```

**theorem** `TGLExt.EstadoPosfixNaFita.pilhaValida_cons_internoNo` (proof elided · prova elidida)

> O interning preserva os IDs antigos e valida o ID devolvido no topo.

```lean
theorem pilhaValida_cons_internoNo {n : ℕ} (no : No n) (t : List (No n))
    (pilha : List ℕ) (h : PilhaValida pilha t) :
    PilhaValida ((internoNo no t).2 :: pilha) (internoNo no t).1 := …
```

**theorem** `TGLExt.EstadoPosfixNaFita.executaInstrucao_pilhaValida` (proof elided · prova elidida)

> Toda instrução preserva a validade da pilha, inclusive entradas E/OU malformadas.

```lean
theorem executaInstrucao_pilhaValida {n : ℕ} (ins : Instrucao n)
    (s : List ℕ × List (No n)) (h : PilhaValida s.1 s.2) :
    PilhaValida (executaInstrucao ins s).1 (executaInstrucao ins s).2 := …
```

**theorem** `TGLExt.EstadoPosfixNaFita.executa_pilhaValida` (proof elided · prova elidida)

> O laço inteiro preserva a validade da pilha.

```lean
theorem executa_pilhaValida {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (h : PilhaValida s.1 s.2) :
    PilhaValida (executa p s).1 (executa p s).2 := …
```

**inductive** `TGLExt.AtualizaEstadoPosfix.Rotulo`

> Controle da atualização: lê pilha/tabela, conta o novo ID e reescreve o estado.

```lean
inductive Rotulo where
  | lePilha | pilhaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | leTabela | tabelaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | leResposta | incResposta | emiteTabela | emiteTabelaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emiteSeparador | emitePilha | emitePilhaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emiteFim | emiteEnd | emiteArgs | emiteArg | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.AtualizaEstadoPosfix.programa`

```lean
noncomputable def programa :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where …
```

**def** `TGLExt.AtualizaEstadoPosfix.cfg`

> Configuração com as duas pilhas, a saída, o contador e os dois buffers.

```lean
noncomputable def cfg (rotulo : Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (pilha tabela : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (contador : List Unit := [])
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none)
    (teste : Bool := false) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := bufferA
    buffer₂ := bufferB
    test := teste
    work₁ := pilha
    work₂ := tabela
    output := saida
    counter₁ := contador }
```

**theorem** `TGLExt.AtualizaEstadoPosfix.lePilha_eval` (proof elided · prova elidida)

> A leitura da pilha termina no primeiro separador, com a pilha invertida em work₁.

```lean
private theorem lePilha_eval (pilhaEntrada resto tabela saida acumulada :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ pilhaEntrada, s ≠ .separador) :
    (flip Option.bind (step programa))^[2 * pilhaEntrada.length + 1]
      (some (cfg .lePilha (pilhaEntrada ++ .separador :: resto) acumulada tabela saida
        contador bufferA bufferB)) =
    some (cfg .leTabela resto (pilhaEntrada.reverse ++ acumulada) tabela saida contador
      (some .separador) bufferB) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.leTabela_eval` (proof elided · prova elidida)

> A leitura da tabela usa a segunda pilha e termina na resposta.

```lean
private theorem leTabela_eval (tabelaEntrada resto pilha saida acumulada :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ tabelaEntrada, s ≠ .separador) :
    (flip Option.bind (step programa))^[2 * tabelaEntrada.length + 1]
      (some (cfg .leTabela (tabelaEntrada ++ .separador :: resto) pilha acumulada saida
        contador bufferA bufferB)) =
    some (cfg .leResposta resto pilha (tabelaEntrada.reverse ++ acumulada) saida contador
      (some .separador) bufferB) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.leResposta_eval` (proof elided · prova elidida)

> Cada zero do índice acrescenta uma unidade ao contador.

```lean
private theorem leResposta_eval (i : ℕ)
    (pilha tabela saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))^[2 * i + 1]
      (some (cfg .leResposta (List.replicate i (TGLExt.boolBit false)) pilha tabela saida
        contador bufferA bufferB teste)) =
    some (cfg .emiteTabela [] pilha tabela saida (List.replicate i () ++ contador)
      none bufferB teste) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.emiteTabela_eval` (proof elided · prova elidida)

> A nova tabela é emitida na ordem original.

```lean
private theorem emiteTabela_eval (tabela pilha saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))^[2 * tabela.length + 1]
      (some (cfg .emiteTabela [] pilha tabela saida contador bufferA bufferB teste)) =
    some (cfg .emiteSeparador [] pilha [] (tabela.reverse ++ saida) contador bufferA none teste) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.emiteSeparador_eval` (proof elided · prova elidida)

```lean
private theorem emiteSeparador_eval (pilha saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .emiteSeparador [] pilha [] saida contador bufferA bufferB teste)) =
    some (cfg .emitePilha [] pilha [] (.separador :: saida) contador bufferA bufferB teste) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.emitePilha_eval` (proof elided · prova elidida)

> A pilha antiga é reemitida sem alteração depois do novo registro.

```lean
private theorem emitePilha_eval (pilha saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))^[2 * pilha.length + 1]
      (some (cfg .emitePilha [] pilha [] saida contador bufferA bufferB teste)) =
    some (cfg .emiteFim [] [] [] (pilha.reverse ++ saida) contador none bufferB teste) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.emiteFim_eval` (proof elided · prova elidida)

```lean
private theorem emiteFim_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .emiteFim [] [] [] saida contador bufferA bufferB teste)) =
    some (cfg .emiteEnd [] [] [] (.fimRegistro :: saida) contador bufferA bufferB teste) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.emiteEnd_eval` (proof elided · prova elidida)

```lean
private theorem emiteEnd_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .emiteEnd [] [] [] saida contador bufferA bufferB teste)) =
    some (cfg .emiteArgs [] [] [] (.dado .endMark :: saida) contador bufferA bufferB teste) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.replicate_cons_append` (proof elided · prova elidida)

```lean
private theorem replicate_cons_append {α : Type} (a : α) (i : ℕ) (xs : List α) :
    List.replicate i a ++ a :: xs = a :: (List.replicate i a ++ xs) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.emiteArgs_eval` (proof elided · prova elidida)

> O contador é drenado como os `argMark` do novo índice.

```lean
private theorem emiteArgs_eval (i : ℕ) (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) (teste : Bool) :
    (flip Option.bind (step programa))^[2 * i + 1]
      (some (cfg .emiteArgs [] [] [] saida (List.replicate i ()) bufferA bufferB teste)) =
    some (cfg .fim [] [] []
      (List.replicate i (.dado .argMark) ++ saida) [] bufferA bufferB false) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.fim_eval` (proof elided · prova elidida)

```lean
private theorem fim_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .fim [] [] [] saida [] bufferA bufferB teste)) =
    some (haltCfg programa saida) := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.codigo_semSeparador` (proof elided · prova elidida)

```lean
private theorem codigo_semSeparador (linhas : List (List CircuitSym)) :
    ∀ s ∈ TM2ProcuraCodigos.codigoTabela linhas, s ≠ .separador := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.AtualizaEstadoPosfix.umaEtapa` (proof elided · prova elidida)

```lean
private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**def** `TGLExt.AtualizaEstadoPosfix.entradaAtualiza`

> Entrada da atualização: pilha anterior e resultado completo do interning.

```lean
def entradaAtualiza {n : ℕ} (pilha : List ℕ) (r : List (No n) × ℕ) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador :: InternoNaFita.codigoResultadoInterno r
```

**def** `TGLExt.AtualizaEstadoPosfix.passosAtualiza`

> Custo total linear na pilha, na tabela e no novo índice.

```lean
def passosAtualiza {n : ℕ} (pilha : List ℕ) (r : List (No n) × ℕ) : ℕ :=
  4 * (codigoPilha pilha).length +
    4 * (TM2ProcuraCodigos.codigoTabela (r.1.map TM2ProcuraNo.encodeNo)).length +
    4 * r.2 + 10
```

**def** `TGLExt.AtualizaEstadoPosfix.atualiza_run`

> A atualização produz o estado com o novo índice no topo e a nova tabela.

```lean
def atualiza_run {n : ℕ} (pilha : List ℕ) (r : List (No n) × ℕ) :
    EvalsToInTime (step programa) (initialCfg programa (entradaAtualiza pilha r))
      (some (haltCfg programa (codigoEstado (r.2 :: pilha) r.1)))
      (passosAtualiza pilha r) := …
```

**def** `TGLExt.AtualizaEstadoPosfix.atualizaEstado_computaEmTempoPolinomial`

> Atualizar pilha e tabela depois de internar um nó é uma transição
> TM2 polinomial.

```lean
noncomputable def atualizaEstado_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List ℕ × (List (No n) × ℕ) => entradaAtualiza p.1 p.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun p => (p.2.2 :: p.1, p.2.1)) := …
```

**def** `TGLExt.FolhaPosfixNaFita.entradaFolhaPronta`

> Entrada de uma folha já selecionada: pilha, depois consulta e tabela.

```lean
def entradaFolhaPronta {n : ℕ} (no : No n) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador ::
    TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
      (t.map TM2ProcuraNo.encodeNo)
```

**inductive** `TGLExt.FolhaPosfixNaFita.RotuloPreserva`

> A primeira máquina conserva a pilha e seu separador.

```lean
inductive RotuloPreserva where
  | le | leNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | marca | descarta
  | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.FolhaPosfixNaFita.programaPreserva`

```lean
noncomputable def programaPreserva :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := RotuloPreserva
  main := .le
  op
    | .le => .popInput .marca fun s => if s = .separador then .marca else .leNo s
    | .leNo s => .pushWork₁ s .le
    | .marca => .pushOutput .separador .descarta
    | .descarta => .popInput .emite fun _ => .descarta
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt
```

**def** `TGLExt.FolhaPosfixNaFita.cfgPreserva`

```lean
noncomputable def cfgPreserva (rotulo : RotuloPreserva)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programaPreserva :=
  { initialCfg programaPreserva entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.FolhaPosfixNaFita.lePreserva_eval` (proof elided · prova elidida)

```lean
private theorem lePreserva_eval (prefixo resto trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ prefixo, s ≠ .separador) :
    (flip Option.bind (step programaPreserva))^[2 * prefixo.length + 1]
      (some (cfgPreserva .le (prefixo ++ .separador :: resto) trabalho saida buffer)) =
    some (cfgPreserva .marca resto (prefixo.reverse ++ trabalho) saida (some .separador)) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.marcaPreserva_eval` (proof elided · prova elidida)

```lean
private theorem marcaPreserva_eval (resto trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))
      (some (cfgPreserva .marca resto trabalho saida buffer)) =
    some (cfgPreserva .descarta resto trabalho (.separador :: saida) buffer) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.descartaPreserva_eval` (proof elided · prova elidida)

```lean
private theorem descartaPreserva_eval (resto trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))^[resto.length + 1]
      (some (cfgPreserva .descarta resto trabalho saida buffer)) =
    some (cfgPreserva .emite [] trabalho saida) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.emitePreserva_eval` (proof elided · prova elidida)

```lean
private theorem emitePreserva_eval (entrada trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))^[2 * trabalho.length + 1]
      (some (cfgPreserva .emite entrada trabalho saida buffer)) =
    some (cfgPreserva .fim entrada [] (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.fimPreserva_eval` (proof elided · prova elidida)

```lean
private theorem fimPreserva_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))
      (some (cfgPreserva .fim [] [] saida)) =
    some (haltCfg programaPreserva saida) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.comporFolha` (proof elided · prova elidida)

```lean
private theorem comporFolha {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.umaEtapaFolha` (proof elided · prova elidida)

```lean
private theorem umaEtapaFolha {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**def** `TGLExt.FolhaPosfixNaFita.preserva_run`

> Preservação física da pilha, com custo linear.

```lean
def preserva_run {n : ℕ} (no : No n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programaPreserva)
      (initialCfg programaPreserva (entradaFolhaPronta no pilha t))
      (some (haltCfg programaPreserva (codigoPilha pilha ++ [.separador])))
      (4 * (codigoPilha pilha).length +
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo)).length + 5) := …
```

**def** `TGLExt.FolhaPosfixNaFita.preservaPilha_computaEmTempoPolinomial`

```lean
noncomputable def preservaPilha_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × (List ℕ × List (No n)) => entradaFolhaPronta p.1 p.2.1 p.2.2) id
      (fun p => codigoPilha p.2.1 ++ [.separador]) := …
```

**inductive** `TGLExt.FolhaPosfixNaFita.RotuloRemove`

> A segunda máquina descarta a pilha e conserva a entrada do interning.

```lean
inductive RotuloRemove where
  | pula | carrega | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.FolhaPosfixNaFita.programaRemove`

```lean
noncomputable def programaRemove :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := RotuloRemove
  main := .pula
  op
    | .pula => .popInput .carrega fun s => if s = .separador then .carrega else .pula
    | .carrega => .moveInputWork₁ .emite fun _ => .carrega
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt
```

**def** `TGLExt.FolhaPosfixNaFita.cfgRemove`

```lean
noncomputable def cfgRemove (rotulo : RotuloRemove)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programaRemove :=
  { initialCfg programaRemove entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.FolhaPosfixNaFita.pulaRemove_eval` (proof elided · prova elidida)

```lean
private theorem pulaRemove_eval (prefixo resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ prefixo, s ≠ .separador) :
    (flip Option.bind (step programaRemove))^[prefixo.length + 1]
      (some (cfgRemove .pula (prefixo ++ .separador :: resto) [] [] buffer)) =
    some (cfgRemove .carrega resto [] [] (some .separador)) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.carregaRemove_eval` (proof elided · prova elidida)

```lean
private theorem carregaRemove_eval (entrada trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaRemove))^[entrada.length + 1]
      (some (cfgRemove .carrega entrada trabalho saida buffer)) =
    some (cfgRemove .emite [] (entrada.reverse ++ trabalho) saida) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.emiteRemove_eval` (proof elided · prova elidida)

```lean
private theorem emiteRemove_eval (trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaRemove))^[2 * trabalho.length + 1]
      (some (cfgRemove .emite [] trabalho saida buffer)) =
    some (cfgRemove .fim [] [] (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.FolhaPosfixNaFita.fimRemove_eval` (proof elided · prova elidida)

```lean
private theorem fimRemove_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaRemove)) (some (cfgRemove .fim [] [] saida)) =
      some (haltCfg programaRemove saida) := …
```

**def** `TGLExt.FolhaPosfixNaFita.remove_run`

> Remoção física da pilha, com custo linear em toda a entrada.

```lean
def remove_run {n : ℕ} (no : No n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programaRemove)
      (initialCfg programaRemove (entradaFolhaPronta no pilha t))
      (some (haltCfg programaRemove
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo))))
      ((codigoPilha pilha).length + 3 *
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo)).length + 4) := …
```

**def** `TGLExt.FolhaPosfixNaFita.removePilha_computaEmTempoPolinomial`

```lean
noncomputable def removePilha_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × (List ℕ × List (No n)) => entradaFolhaPronta p.1 p.2.1 p.2.2)
      (fun q : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo q.1)
          (q.2.map TM2ProcuraNo.encodeNo))
      (fun p => (p.1, p.2.2)) := …
```

**def** `TGLExt.FolhaPosfixNaFita.folhaPronta_computaEmTempoPolinomial`

> Uma folha pronta executa o interning e devolve o estado pós-fixado atualizado.

```lean
noncomputable def folhaPronta_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × (List ℕ × List (No n)) => entradaFolhaPronta p.1 p.2.1 p.2.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun p => ((internoNo p.1 p.2.2).2 :: p.2.1, (internoNo p.1 p.2.2).1)) := …
```

**def** `TGLExt.FolhaPosfixNaFita.entradaComPrefixo`

> Formato geral de uma fita com pilha antes de um sufixo arbitrário.

```lean
def entradaComPrefixo (pilha : List ℕ) (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador :: resto
```

**def** `TGLExt.FolhaPosfixNaFita.preservaGeral_run`

> A preservação não depende do conteúdo do sufixo.

```lean
def preservaGeral_run (pilha : List ℕ) (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programaPreserva)
      (initialCfg programaPreserva (entradaComPrefixo pilha R))
      (some (haltCfg programaPreserva (codigoPilha pilha ++ [.separador])))
      (4 * (codigoPilha pilha).length + R.length + 5) := …
```

**def** `TGLExt.FolhaPosfixNaFita.preservaPrefixo_computaEmTempoPolinomial`

> Preservação polinomial de qualquer prefixo de pilha.

```lean
noncomputable def preservaPrefixo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List ℕ × List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        entradaComPrefixo p.1 p.2) id
      (fun p => codigoPilha p.1 ++ [.separador]) := …
```

**def** `TGLExt.FolhaPosfixNaFita.removeGeral_run`

> A remoção também não depende do conteúdo do sufixo.

```lean
def removeGeral_run (pilha : List ℕ) (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programaRemove)
      (initialCfg programaRemove (entradaComPrefixo pilha R))
      (some (haltCfg programaRemove R))
      ((codigoPilha pilha).length + 3 * R.length + 4) := …
```

**def** `TGLExt.FolhaPosfixNaFita.removePrefixo_computaEmTempoPolinomial`

> Remoção polinomial de qualquer prefixo de pilha.

```lean
noncomputable def removePrefixo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List ℕ × List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        entradaComPrefixo p.1 p.2) id (fun p => p.2) := …
```

**def** `TGLExt.BinarioPosfixNaFita.entradaBinariaPronta`

> Entrada binária pronta: restante da pilha, dois IDs e tabela.

```lean
def entradaBinariaPronta {n : ℕ} (a b : ℕ) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  FolhaPosfixNaFita.entradaComPrefixo pilha
    (PreparaBinarioNaFita.entradaPrepara a b (t.map TM2ProcuraNo.encodeNo))
```

**def** `TGLExt.BinarioPosfixNaFita.binarioPronto_computaEmTempoPolinomial`

> Um operador fixo interna o nó binário e devolve o estado pós-fixado atualizado.

```lean
noncomputable def binarioPronto_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × (List ℕ × List (No n))) =>
        entradaBinariaPronta p.1 p.2.1 p.2.2.1 p.2.2.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun p =>
        ((PreparaBinarioNaFita.internoBinarioFixo conjuncao p.1 p.2.1 p.2.2.2).2 :: p.2.2.1,
          (PreparaBinarioNaFita.internoBinarioFixo conjuncao p.1 p.2.1 p.2.2.2).1)) := …
```

**theorem** `TGLExt.BinarioPosfixNaFita.binarioPronto_semantica` (proof elided · prova elidida)

> No caso binário bem formado, a transição física coincide com `executaInstrucao`.

```lean
theorem binarioPronto_semantica {n : ℕ} (conjuncao : Bool) (a b : ℕ)
    (pilha : List ℕ) (t : List (No n)) :
    ((PreparaBinarioNaFita.internoBinarioFixo conjuncao a b t).2 :: pilha,
      (PreparaBinarioNaFita.internoBinarioFixo conjuncao a b t).1) =
    PostfixDAGNaFita.executaInstrucao
      (if conjuncao then PostfixDAGNaFita.Instrucao.e else PostfixDAGNaFita.Instrucao.ou)
      (b :: a :: pilha, t) := …
```

**def** `TGLExt.DespachoPosfixNaFita.noDaFolha`

> Nó de uma folha; operadores binários não são folhas.

```lean
def noDaFolha {n : ℕ} : Instrucao n → Option (No n)
  | .falso => some .falso
  | .verdadeiro => some .verdadeiro
  | .letra l => some (.letra l)
  | .e | .ou => none
```

**def** `TGLExt.DespachoPosfixNaFita.normalizaInstrucao`

> Forma normal de um passo bem formado: nó a internar, pilha restante e tabela.
> E/OU malformados não têm forma normal.

```lean
def normalizaInstrucao {n : ℕ} (ins : Instrucao n) (s : List ℕ × List (No n)) :
    Option (No n × (List ℕ × List (No n))) :=
  match ins with
  | .falso => some (.falso, s.1, s.2)
  | .verdadeiro => some (.verdadeiro, s.1, s.2)
  | .letra l => some (.letra l, s.1, s.2)
  | .e =>
      match s.1 with
      | b :: a :: rest => some (.e a b, rest, s.2)
      | _ => none
  | .ou =>
      match s.1 with
      | b :: a :: rest => some (.ou a b, rest, s.2)
      | _ => none
```

**def** `TGLExt.DespachoPosfixNaFita.entradaNormalizada`

> Entrada comum da máquina de folha depois da normalização.

```lean
def entradaNormalizada {n : ℕ} (r : No n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  FolhaPosfixNaFita.entradaFolhaPronta r.1 r.2.1 r.2.2
```

**theorem** `TGLExt.DespachoPosfixNaFita.folhaPronta_normaliza` (proof elided · prova elidida)

> A forma normal identifica exatamente a folha pronta ao passo funcional original.

```lean
theorem folhaPronta_normaliza {n : ℕ} (ins : Instrucao n) (s : List ℕ × List (No n))
    (r : No n × (List ℕ × List (No n))) (h : normalizaInstrucao ins s = some r) :
    ((internoNo r.1 r.2.2).2 :: r.2.1, (internoNo r.1 r.2.2).1) =
      executaInstrucao ins s := …
```

**def** `TGLExt.SelecaoQuadNaFita.codificaQuad_computaEmTempoPolinomial`

> Codificação quádrupla dos símbolos da procura como máquina polinomial.

```lean
noncomputable def codificaQuad_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (TM2SameInputQuad.quadEncode TabelaMaisResposta.encodeSimbolo) := by
  let E1 := fixedPairEncode_computableInPolyTime TabelaMaisResposta.encodeSimbolo
  let E2 := fixedPairEncode_computableInPolyTime TM2SameInputQuad.encodeCircuito
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E1 E2)
  convert total using 1
  funext input
  rfl
```

**def** `TGLExt.SelecaoQuadNaFita.decodificaQuad_computaEmTempoPolinomial`

> Decodificação inversa da codificação quádrupla.

```lean
noncomputable def decodificaQuad_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (TM2SameInputQuad.quadDecode TabelaMaisResposta.decodeSimbolo) := by
  let D1 := fixedPairDecode_computableInPolyTime TM2SameInputQuad.decodeCircuito
  let D2 := fixedPairDecode_computableInPolyTime TabelaMaisResposta.decodeSimbolo
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch D1 D2)
  convert total using 1
  funext input
  rfl
```

**def** `TGLExt.SelecaoQuadNaFita.selecaoQuad`

> Seleção polinomial entre duas palavras do alfabeto da procura, sem restrição
> artificial a nove símbolos: os dados são transportados por quatro frames.

```lean
noncomputable def selecaoQuad
    {S : Type} {eS : S → List (TM2ProcuraCodigos.Simbolo CircuitSym)}
    {g : S → Bool} {t f : S → List (TM2ProcuraCodigos.Simbolo CircuitSym)}
    (G : Turing.TM2ComputableInPolyTime eS Turing.TM2Comp.boolEncoding g)
    (T : Turing.TM2ComputableInPolyTime eS id t)
    (F : Turing.TM2ComputableInPolyTime eS id f) :
    Turing.TM2ComputableInPolyTime eS id (fun s => if g s then t s else f s) := …
```

**abbrev** `TGLExt.CanonicaNaFita.Sym`

```lean
abbrev Sym := TM2ProcuraCodigos.Simbolo CircuitSym
```

**abbrev** `TGLExt.CanonicaNaFita.S`

```lean
abbrev S (n : ℕ) := ℕ × (ℕ × List (No n))
```

**def** `TGLExt.CanonicaNaFita.eS`

> Codificação comum das guardas, dos adaptadores e dos ramos do interning canônico.

```lean
def eS {n : ℕ} (p : S n) : List Sym :=
  PreparaBinarioNaFita.entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo)
```

**theorem** `TGLExt.CanonicaNaFita.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.CanonicaNaFita.umaEtapa` (proof elided · prova elidida)

```lean
private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**inductive** `TGLExt.CanonicaNaFita.RotuloConstante`

> Controle do adaptador que substitui os dois IDs por uma consulta constante.

```lean
inductive RotuloConstante where
  | leA | leB | carrega | emite | emiteNo (s : Sym)
  | separador | fimConsulta | consulta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.CanonicaNaFita.programaConstante`

> A tabela passa pela pilha para não ser invertida; a consulta constante tem um símbolo.

```lean
noncomputable def programaConstante (verdadeiro : Bool) : Program Sym Sym where
  Label := RotuloConstante
  main := .leA
  op
    | .leA => .popInput .fim fun s => if s = .fimRegistro then .leB else .leA
    | .leB => .popInput .fim fun s => if s = .separador then .carrega else .leB
    | .carrega => .moveInputWork₁ .emite fun _ => .carrega
    | .emite => .popWork₁ .separador fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .separador => .pushOutput .separador .fimConsulta
    | .fimConsulta => .pushOutput .fimRegistro .consulta
    | .consulta =>
        .pushOutput (.dado (if verdadeiro then .constTrueMark else .constFalseMark)) .fim
    | .fim => .halt
```

**def** `TGLExt.CanonicaNaFita.cfgConstante`

> Configuração do adaptador constante, com pilha, saída e buffer explícitos.

```lean
noncomputable def cfgConstante (verdadeiro : Bool) (rotulo : RotuloConstante)
    (entrada : List Sym) (trabalho saida : List Sym := []) (buffer : Option Sym := none) :
    BuilderCfg (programaConstante verdadeiro) :=
  { initialCfg (programaConstante verdadeiro) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.CanonicaNaFita.leAConstante_eval` (proof elided · prova elidida)

```lean
private theorem leAConstante_eval (verdadeiro : Bool) (a : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[a + 2]
      (some (cfgConstante verdadeiro .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B) [] [] buffer)) =
    some (cfgConstante verdadeiro .leB B [] [] (some .fimRegistro)) := …
```

**theorem** `TGLExt.CanonicaNaFita.leBConstante_eval` (proof elided · prova elidida)

```lean
private theorem leBConstante_eval (verdadeiro : Bool) (b : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[b + 2]
      (some (cfgConstante verdadeiro .leB
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) [] [] buffer)) =
    some (cfgConstante verdadeiro .carrega R [] [] (some .separador)) := …
```

**theorem** `TGLExt.CanonicaNaFita.carregaConstante_eval` (proof elided · prova elidida)

```lean
private theorem carregaConstante_eval (verdadeiro : Bool)
    (entrada trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[entrada.length + 1]
      (some (cfgConstante verdadeiro .carrega entrada trabalho saida buffer)) =
    some (cfgConstante verdadeiro .emite [] (entrada.reverse ++ trabalho) saida none) := …
```

**theorem** `TGLExt.CanonicaNaFita.emiteConstante_eval` (proof elided · prova elidida)

```lean
private theorem emiteConstante_eval (verdadeiro : Bool)
    (trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[2 * trabalho.length + 1]
      (some (cfgConstante verdadeiro .emite [] trabalho saida buffer)) =
    some (cfgConstante verdadeiro .separador [] [] (trabalho.reverse ++ saida) none) := …
```

**theorem** `TGLExt.CanonicaNaFita.encodeNo_constante` (proof elided · prova elidida)

```lean
private theorem encodeNo_constante {n : ℕ} (verdadeiro : Bool) :
    TM2ProcuraNo.encodeNo (if verdadeiro then (No.verdadeiro (n := n)) else (No.falso (n := n))) =
      [if verdadeiro then CircuitSym.constTrueMark else CircuitSym.constFalseMark] := …
```

**def** `TGLExt.CanonicaNaFita.passosConstante`

> Custo linear exato do preparador de uma consulta constante.

```lean
def passosConstante (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  a + b + 3 * (TM2ProcuraCodigos.codigoTabela linhas).length + 10
```

**def** `TGLExt.CanonicaNaFita.preparaConstante_run`

> Execução do adaptador constante até uma entrada de `internoNo`.

```lean
def preparaConstante_run {n : ℕ} (verdadeiro : Bool) (a b : ℕ)
    (linhas : List (List CircuitSym)) :
    EvalsToInTime (step (programaConstante verdadeiro))
      (initialCfg (programaConstante verdadeiro)
        (PreparaBinarioNaFita.entradaPrepara a b linhas))
      (some (haltCfg (programaConstante verdadeiro)
        (TM2ProcuraCodigos.entradaBusca
          (TM2ProcuraNo.encodeNo (if verdadeiro then (No.verdadeiro (n := n)) else (No.falso (n := n)))) linhas)))
      (passosConstante a b linhas) := …
```

**def** `TGLExt.CanonicaNaFita.preparaConstante_computaEmTempoPolinomial`

> O preparador de constante é polinomial sobre o domínio comum.

```lean
noncomputable def preparaConstante_computaEmTempoPolinomial (n : ℕ) (verdadeiro : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n))
      (fun q : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo q.1)
          (q.2.map TM2ProcuraNo.encodeNo))
      (fun p : S n =>
        (if verdadeiro then No.verdadeiro else No.falso, p.2.2)) := …
```

**def** `TGLExt.CanonicaNaFita.internoConstante`

> Ramo funcional que interna um dos dois nós constantes.

```lean
def internoConstante {n : ℕ} (verdadeiro : Bool) (_a _b : ℕ) (t : List (No n)) :
    List (No n) × ℕ :=
  internoNo (if verdadeiro then (No.verdadeiro (n := n)) else (No.falso (n := n))) t
```

**def** `TGLExt.CanonicaNaFita.internoConstante_computaEmTempoPolinomial`

> O ramo constante completo é a composição do preparador com `internoNo`.

```lean
noncomputable def internoConstante_computaEmTempoPolinomial (n : ℕ) (verdadeiro : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno
        (internoConstante verdadeiro p.1 p.2.1 p.2.2)) := by
  let prepara := preparaConstante_computaEmTempoPolinomial n verdadeiro
  let intern := InternoNaFita.internoNo_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch prepara intern)
  simpa only [Function.comp_def, internoConstante] using total
```

**inductive** `TGLExt.CanonicaNaFita.RotuloID`

> Controle do adaptador que devolve um dos IDs já presentes na tabela.

```lean
inductive RotuloID where
  | leA | aNo (s : Sym) | leB | bNo (s : Sym)
  | emiteZeros | emiteZero | emiteTrue | separador
  | carrega | emite | emiteNo (s : Sym) | fimConsulta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.CanonicaNaFita.programaID`

> Conta só o ID escolhido, escreve a resposta e restaura tabela e consulta vazia.

```lean
noncomputable def programaID (segundo : Bool) : Program Sym Sym where …
```

**def** `TGLExt.CanonicaNaFita.cfgID`

> Configuração com contador e flag de teste explícitos para os passos de `dec₁`.

```lean
noncomputable def cfgID (segundo : Bool) (rotulo : RotuloID)
    (entrada : List Sym) (trabalho saida : List Sym := []) (contador : List Unit := [])
    (buffer : Option Sym := none) (teste : Bool := false) : BuilderCfg (programaID segundo) :=
  { initialCfg (programaID segundo) entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    work₁ := trabalho
    output := saida
    counter₁ := contador }
```

**theorem** `TGLExt.CanonicaNaFita.carregaAID_eval` (proof elided · prova elidida)

```lean
private theorem carregaAID_eval (segundo : Bool) (a base : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[2 * a + 3]
      (some (cfgID segundo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
        [] [] (List.replicate base ()) buffer)) =
    some (cfgID segundo .leB B [] []
      (if segundo then List.replicate base () else List.replicate (base + a) ())
      (some .fimRegistro)) := …
```

**theorem** `TGLExt.CanonicaNaFita.carregaBID_eval` (proof elided · prova elidida)

```lean
private theorem carregaBID_eval (segundo : Bool) (b base : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[2 * b + 3]
      (some (cfgID segundo .leB
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
        [] [] (List.replicate base ()) buffer)) =
    some (cfgID segundo .emiteZeros R [] []
      (if segundo then List.replicate (base + b) () else List.replicate base ())
      (some .separador)) := …
```

**theorem** `TGLExt.CanonicaNaFita.carregaIdsID_eval` (proof elided · prova elidida)

```lean
private theorem carregaIdsID_eval (segundo : Bool) (a b : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[(2 * b + 3) + (2 * a + 3)]
      (some (cfgID segundo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro ::
          (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)) [] [] [] buffer)) =
    some (cfgID segundo .emiteZeros R [] []
      (List.replicate (if segundo then b else a) ()) (some .separador)) := …
```

**theorem** `TGLExt.CanonicaNaFita.replicate_cons_append_canon` (proof elided · prova elidida)

```lean
private theorem replicate_cons_append_canon {α : Type} (a : α) (i : ℕ) (xs : List α) :
    List.replicate i a ++ a :: xs = a :: (List.replicate i a ++ xs) := …
```

**theorem** `TGLExt.CanonicaNaFita.emiteZerosID_eval` (proof elided · prova elidida)

```lean
private theorem emiteZerosID_eval (segundo : Bool) (i : ℕ)
    (entrada trabalho saida : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programaID segundo)))^[2 * i + 1]
      (some (cfgID segundo .emiteZeros entrada trabalho saida
        (List.replicate i ()) buffer teste)) =
    some (cfgID segundo .emiteTrue entrada trabalho
      (List.replicate i (TGLExt.boolBit false) ++ saida) [] buffer false) := …
```

**theorem** `TGLExt.CanonicaNaFita.carregaID_eval` (proof elided · prova elidida)

```lean
private theorem carregaID_eval (segundo : Bool)
    (entrada trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[entrada.length + 1]
      (some (cfgID segundo .carrega entrada trabalho saida [] buffer)) =
    some (cfgID segundo .emite [] (entrada.reverse ++ trabalho) saida [] none) := …
```

**theorem** `TGLExt.CanonicaNaFita.emiteID_eval` (proof elided · prova elidida)

```lean
private theorem emiteID_eval (segundo : Bool) (trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[2 * trabalho.length + 1]
      (some (cfgID segundo .emite [] trabalho saida [] buffer)) =
    some (cfgID segundo .fimConsulta [] [] (trabalho.reverse ++ saida) [] none) := …
```

**def** `TGLExt.CanonicaNaFita.passosID`

> Custo linear exato do preparador da resposta de um ID presente.

```lean
def passosID (segundo : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  2 * a + 2 * b + 2 * (if segundo then b else a) +
    3 * (TM2ProcuraCodigos.codigoTabela linhas).length + 13
```

**def** `TGLExt.CanonicaNaFita.preparaID_run`

> Execução completa até `entradaInterno [] linhas (some i)`.

```lean
def preparaID_run (segundo : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) :
    EvalsToInTime (step (programaID segundo))
      (initialCfg (programaID segundo) (PreparaBinarioNaFita.entradaPrepara a b linhas))
      (some (haltCfg (programaID segundo)
        (InternoNaFita.entradaInterno [] linhas (some (if segundo then b else a)))))
      (passosID segundo a b linhas) := …
```

**def** `TGLExt.CanonicaNaFita.preparaID_computaEmTempoPolinomial`

> O preparador de ID presente é polinomial sobre o domínio comum.

```lean
noncomputable def preparaID_computaEmTempoPolinomial (n : ℕ) (segundo : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n))
      (fun p : List CircuitSym × (List (List CircuitSym) × Option ℕ) =>
        InternoNaFita.entradaInterno p.1 p.2.1 p.2.2)
      (fun p : S n => ([], p.2.2.map TM2ProcuraNo.encodeNo,
        some (if segundo then p.2.1 else p.1))) := …
```

**def** `TGLExt.CanonicaNaFita.retornaID`

> Ramo funcional que preserva a tabela e devolve o ID escolhido.

```lean
def retornaID {n : ℕ} (segundo : Bool) (a b : ℕ) (t : List (No n)) : List (No n) × ℕ :=
  (t, if segundo then b else a)
```

**def** `TGLExt.CanonicaNaFita.retornaID_computaEmTempoPolinomial`

> O ramo de ID presente é a composição do preparador com `internoAux`.

```lean
noncomputable def retornaID_computaEmTempoPolinomial (n : ℕ) (segundo : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno
        (retornaID segundo p.1 p.2.1 p.2.2)) := by
  let prepara := preparaID_computaEmTempoPolinomial n segundo
  let aux := InternoNaFita.internoAux_computaEmTempoPolinomial CircuitSym
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch prepara aux)
  simpa [Function.comp_def, retornaID, InternoNaFita.saidaInterno,
    InternoNaFita.codigoResultadoInterno] using total
```

**def** `TGLExt.CanonicaNaFita.saidaArvoreE`

> Árvore de saída da conjunção canônica, antes da identificação com `internoE`.

```lean
def saidaArvoreE {n : ℕ} (p : S n) : List Sym := …
```

**theorem** `TGLExt.CanonicaNaFita.saidaArvoreE_correta` (proof elided · prova elidida)

> A árvore física de E preserva exatamente a prioridade e os casos fora da tabela.

```lean
theorem saidaArvoreE_correta {n : ℕ} (p : S n) :
    saidaArvoreE p = InternoNaFita.codigoResultadoInterno (internoE p.1 p.2.1 p.2.2) := …
```

**def** `TGLExt.CanonicaNaFita.internoE_computaEmTempoPolinomial`

> A conjunção canônica completa é computável em tempo polinomial.

```lean
noncomputable def internoE_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno (internoE p.1 p.2.1 p.2.2)) := …
```

**def** `TGLExt.CanonicaNaFita.saidaArvoreOU`

> Árvore de saída da disjunção canônica, antes da identificação com `internoOU`.

```lean
def saidaArvoreOU {n : ℕ} (p : S n) : List Sym := …
```

**theorem** `TGLExt.CanonicaNaFita.saidaArvoreOU_correta` (proof elided · prova elidida)

> A árvore física de OU preserva exatamente a prioridade e os casos fora da tabela.

```lean
theorem saidaArvoreOU_correta {n : ℕ} (p : S n) :
    saidaArvoreOU p = InternoNaFita.codigoResultadoInterno (internoOU p.1 p.2.1 p.2.2) := …
```

**def** `TGLExt.CanonicaNaFita.internoOU_computaEmTempoPolinomial`

> A disjunção canônica completa é computável em tempo polinomial.

```lean
noncomputable def internoOU_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno (internoOU p.1 p.2.1 p.2.2)) := …
```

**def** `TGLExt.GuardaPrimeiroSimbolo.primeiroCircuito`

> Primeiro símbolo de circuito de cada instrução.

```lean
def primeiroCircuito {n : ℕ} : Instrucao n → CircuitSym
  | .falso => .constFalseMark
  | .verdadeiro => .constTrueMark
  | .letra _ => .inputMark
  | .e => .andMark
  | .ou => .orMark
```

**def** `TGLExt.GuardaPrimeiroSimbolo.restoCircuito`

> O restante do bloco depois do primeiro símbolo.

```lean
def restoCircuito {n : ℕ} : Instrucao n → List CircuitSym
  | .letra l => (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | _ => []
```

**def** `TGLExt.GuardaPrimeiroSimbolo.primeiroSimbolo`

> O primeiro símbolo já no alfabeto externo da procura.

```lean
def primeiroSimbolo {n : ℕ} (ins : Instrucao n) : TM2ProcuraCodigos.Simbolo CircuitSym :=
  .dado (primeiroCircuito ins)
```

**def** `TGLExt.GuardaPrimeiroSimbolo.restoFita`

> Restante físico da fita depois do primeiro símbolo da instrução.

```lean
def restoFita {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  (restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado ++
    .separador :: codigoEstado pilha t
```

**theorem** `TGLExt.GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro` (proof elided · prova elidida)

> Decomposição exata da entrada de um passo em primeiro símbolo e restante.

```lean
theorem entradaInstrucao_eq_primeiro {n : ℕ} (ins : Instrucao n)
    (pilha : List ℕ) (t : List (No n)) :
    entradaInstrucao ins pilha t = primeiroSimbolo ins :: restoFita ins pilha t := …
```

**inductive** `TGLExt.GuardaPrimeiroSimbolo.Rotulo`

> Guarda booleana parametrizada pelo primeiro símbolo.

```lean
inductive Rotulo where
  | le | decide (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | descarta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.GuardaPrimeiroSimbolo.programa`

```lean
noncomputable def programa (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) Bool where
  Label := Rotulo
  main := .le
  op
    | .le => .popInput .fim fun s => .decide s
    | .decide s => .pushOutput (g s) .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt
```

**def** `TGLExt.GuardaPrimeiroSimbolo.cfg`

```lean
noncomputable def cfg (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool)
    (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa g) :=
  { initialCfg (programa g) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.GuardaPrimeiroSimbolo.descarta_eval` (proof elided · prova elidida)

```lean
private theorem descarta_eval (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool)
    (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym)) (saida : List Bool)
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa g)))^[resto.length + 1]
      (some (cfg g .descarta resto saida buffer)) =
    some (cfg g .fim [] saida) := …
```

**theorem** `TGLExt.GuardaPrimeiroSimbolo.comporGuarda` (proof elided · prova elidida)

```lean
private theorem comporGuarda {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.GuardaPrimeiroSimbolo.umaEtapaGuarda` (proof elided · prova elidida)

```lean
private theorem umaEtapaGuarda {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**def** `TGLExt.GuardaPrimeiroSimbolo.guarda_run`

> Execução da guarda sobre uma palavra não vazia.

```lean
def guarda_run (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool)
    (a : TM2ProcuraCodigos.Simbolo CircuitSym)
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step (programa g)) (initialCfg (programa g) (a :: R))
      (some (haltCfg (programa g) [g a])) (R.length + 4) := …
```

**def** `TGLExt.GuardaPrimeiroSimbolo.guardaPrimeiro_computaEmTempoPolinomial`

> Qualquer predicado do primeiro símbolo é computável em tempo linear.

```lean
noncomputable def guardaPrimeiro_computaEmTempoPolinomial {n : ℕ}
    (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      Turing.TM2Comp.boolEncoding (fun p => g (primeiroSimbolo p.1)) := …
```

**def** `TGLExt.GuardaPrimeiroSimbolo.ehFolhaSimbolo`

> Guarda que reconhece as três formas de folha.

```lean
def ehFolhaSimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .constFalseMark | .dado .constTrueMark | .dado .inputMark => true
  | _ => false
```

**def** `TGLExt.GuardaPrimeiroSimbolo.ehESimbolo`

> Guarda que reconhece E.

```lean
def ehESimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .andMark => true
  | _ => false
```

**def** `TGLExt.GuardaPrimeiroSimbolo.ehOUSimbolo`

> Guarda que reconhece OU.

```lean
def ehOUSimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .orMark => true
  | _ => false
```

**def** `TGLExt.GuardaAridadePilha.temDoisIDs`

> Verdadeiro exatamente quando a pilha tem dois IDs disponíveis.

```lean
def temDoisIDs : List ℕ → Bool
  | _ :: _ :: _ => true
  | _ => false
```

**inductive** `TGLExt.GuardaAridadePilha.Rotulo`

```lean
inductive Rotulo where
  | instrucao | pilha | primeiro | segundo | emite (b : Bool) | descarta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.GuardaAridadePilha.programa`

```lean
noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym) Bool where
  Label := Rotulo
  main := .instrucao
  op
    | .instrucao => .popInput .fim fun s => if s = .separador then .pilha else .instrucao
    | .pilha => .popInput (.emite false) fun s => if s = .separador then .emite false else .primeiro
    | .primeiro => .popInput (.emite false) fun s => if s = .fimRegistro then .segundo else .primeiro
    | .segundo => .popInput (.emite false) fun s => if s = .separador then .emite false else .emite true
    | .emite b => .pushOutput b .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt
```

**def** `TGLExt.GuardaAridadePilha.cfg`

```lean
noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool := []) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.GuardaAridadePilha.pulaInstrucao_eval` (proof elided · prova elidida)

```lean
private theorem pulaInstrucao_eval (prefixo resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ prefixo, s ≠ .separador) :
    (flip Option.bind (step programa))^[prefixo.length + 1]
      (some (cfg .instrucao (prefixo ++ .separador :: resto) [] buffer)) =
    some (cfg .pilha resto [] (some .separador)) := …
```

**theorem** `TGLExt.GuardaAridadePilha.pulaRegistro_eval` (proof elided · prova elidida)

```lean
private theorem pulaRegistro_eval (linha resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ linha, s ≠ .fimRegistro) :
    (flip Option.bind (step programa))^[linha.length + 1]
      (some (cfg .primeiro (linha ++ .fimRegistro :: resto) [] buffer)) =
    some (cfg .segundo resto [] (some .fimRegistro)) := …
```

**theorem** `TGLExt.GuardaAridadePilha.descarta_eval` (proof elided · prova elidida)

```lean
private theorem descarta_eval (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[resto.length + 1]
      (some (cfg .descarta resto saida buffer)) = some (cfg .fim [] saida) := …
```

**theorem** `TGLExt.GuardaAridadePilha.comporAridade` (proof elided · prova elidida)

```lean
private theorem comporAridade {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.GuardaAridadePilha.umaAridade` (proof elided · prova elidida)

```lean
private theorem umaAridade {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**def** `TGLExt.GuardaAridadePilha.passosNaoVazio`

> Contagem comum após a travessia da instrução: salta o primeiro registro,
> lê a decisão e termina a fita.

```lean
private def passosNaoVazio (S : ℕ) (B U : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  U.length + 3 + (1 + (B.length + 1 + (1 + S)))
```

**def** `TGLExt.GuardaAridadePilha.empacotaAridade`

> Empacota uma execução cuja contagem já está explícita na igualdade.

```lean
private def empacotaAridade {a : BuilderCfg programa} {b : Option (BuilderCfg programa)}
    {N M : ℕ} (h : (flip Option.bind (step programa))^[N] (some a) = b) (hbound : N ≤ M) :
    EvalsToInTime (step programa) a b M :=
  ⟨⟨N, h⟩, hbound⟩
```

**theorem** `TGLExt.GuardaAridadePilha.terminaGuarda_eval` (proof elided · prova elidida)

```lean
private theorem terminaGuarda_eval (b : Bool) (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[U.length + 3]
      (some (cfg (Rotulo.emite b) U [] buffer)) = some (haltCfg programa [b]) := …
```

**def** `TGLExt.GuardaAridadePilha.aridade_run`

> A guarda de aridade executa em tempo linear, com folga constante deliberada.

```lean
def aridade_run {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programa) (initialCfg programa (entradaInstrucao ins pilha t))
      (some (haltCfg programa [temDoisIDs pilha]))
      (20 * (entradaInstrucao ins pilha t).length + 20) := …
```

**def** `TGLExt.GuardaAridadePilha.guardaAridade_computaEmTempoPolinomial`

```lean
noncomputable def guardaAridade_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
