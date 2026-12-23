<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 171 of 179 · parte 171 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_170.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_172.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.PombosPositivosTM2` · v419 · 46 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosPositivosTM2.lean)

> # Programa do gerador dos positivos PHP
>
> A saída é construída por prefixação. Os blocos são percorridos em ordem
> reversa, e cada bloco começa emitindo seu terminador. O índice corrente começa
> em `p·b`; antes de cada literal é decrementado, copiado para ticks e restaurado.
> A carga completa da entrada marcada é provada aqui; os laços vêm depois.

**inductive** `Fronteira418.PositivosLabel`

```lean
inductive PositivosLabel : Type
  | inicio | carga | pombo | buraco
  | prepara | guardaP | preparaBloco | preparaBuraco | incPreparacao | restauraPreparacaoB
  | restauraP | incP
  | exterior | bloco | interior | guardaB | decAtual
  | copiaAtual | guardaTick | emiteTick | marca | restauraAtual | incAtual
  | restauraB | limpaFinal | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.positivosProgram`

> Programa com dois contadores de dados, um de cópia e duas pilhas de buracos.

```lean
def positivosProgram : Program Bool Simbolo where …
```

**def** `Fronteira418.positivosCfg`

> Configuração completa, com todos os campos de trabalho explícitos.

```lean
def positivosCfg (label : PositivosLabel)
    (buffer₁ buffer₂ : Option Bool) (test : Bool)
    (input : List Bool) (output : List Simbolo)
    (work₁ work₂ : List Bool) (pombos copia atual : List Unit) :
    BuilderCfg positivosProgram where
  label := some label
  buffer₁ := buffer₁
  buffer₂ := buffer₂
  test := test
  input := input
  output := output
  work₁ := work₁
  work₂ := work₂
  counter₁ := pombos
  counter₂ := copia
  counter₃ := atual
```

**abbrev** `Fronteira418.posTick`

> Transição opcional iterável do construtor.

```lean
abbrev posTick (c : Option (BuilderCfg positivosProgram)) : Option (BuilderCfg positivosProgram) :=
  c.bind (step positivosProgram)
```

**def** `Fronteira418.cargaP`

> Acumuladores da carga; o símbolo mais recente fica no fim da descrição.

```lean
def cargaP : List Bool → List Unit
  | [] => []
  | false :: xs => cargaP xs ++ [()]
  | true :: xs => cargaP xs
```

**def** `Fronteira418.cargaB`

```lean
def cargaB : List Bool → List Bool
  | [] => []
  | false :: xs => cargaB xs
  | true :: xs => cargaB xs ++ [true]
```

**theorem** `Fronteira418.cargaP_append` (proof elided · prova elidida)

```lean
theorem cargaP_append (xs ys : List Bool) :
    cargaP (xs ++ ys) = cargaP ys ++ cargaP xs := …
```

**theorem** `Fronteira418.cargaB_append` (proof elided · prova elidida)

```lean
theorem cargaB_append (xs ys : List Bool) :
    cargaB (xs ++ ys) = cargaB ys ++ cargaB xs := …
```

**theorem** `Fronteira418.cargaP_replicate_false` (proof elided · prova elidida)

```lean
theorem cargaP_replicate_false (p : ℕ) :
    cargaP (List.replicate p false) = List.replicate p () := …
```

**theorem** `Fronteira418.cargaP_replicate_true` (proof elided · prova elidida)

```lean
theorem cargaP_replicate_true (b : ℕ) : cargaP (List.replicate b true) = [] := …
```

**theorem** `Fronteira418.cargaB_replicate_false` (proof elided · prova elidida)

```lean
theorem cargaB_replicate_false (p : ℕ) : cargaB (List.replicate p false) = [] := …
```

**theorem** `Fronteira418.cargaB_replicate_true` (proof elided · prova elidida)

```lean
theorem cargaB_replicate_true (b : ℕ) :
    cargaB (List.replicate b true) = List.replicate b true := …
```

**theorem** `Fronteira418.carga_eval` (proof elided · prova elidida)

> A carga inteira custa dois passos por marcador e um passo final.

```lean
theorem carga_eval :
    ∀ (xs : List Bool) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (work₁ work₂ : List Bool) (pombos copia atual : List Unit),
      posTick^[2 * xs.length + 1]
        (some (positivosCfg .carga buffer₁ buffer₂ test xs output work₁ work₂ pombos copia atual)) =
      some (positivosCfg .prepara none buffer₂ test [] output
        (cargaB xs ++ work₁) work₂ (cargaP xs ++ pombos) copia atual) := …
```

**theorem** `Fronteira418.carga_marcadosPHP_eval` (proof elided · prova elidida)

> Na entrada PHP, a carga produz exatamente `p` pombos e `b` buracos.

```lean
theorem carga_marcadosPHP_eval (p b : ℕ)
    (buffer₁ buffer₂ : Option Bool) (test : Bool)
    (output : List Simbolo) (work₁ work₂ : List Bool) (pombos copia atual : List Unit) :
    posTick^[2 * (p + b) + 1]
      (some (positivosCfg .carga buffer₁ buffer₂ test (marcadosPHP p b)
        output work₁ work₂ pombos copia atual)) =
    some (positivosCfg .prepara none buffer₂ test [] output
      (List.replicate b true ++ work₁) work₂ (List.replicate p () ++ pombos) copia atual) := …
```

**theorem** `Fronteira418.copiaAtual_eval` (proof elided · prova elidida)

> Copiar `q` unidades emite `q` ticks e preserva a quantidade em `counter₂`.

```lean
theorem copiaAtual_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (work₁ work₂ : List Bool) (pombos copia : List Unit),
      posTick^[3 * q + 1]
        (some (positivosCfg .copiaAtual buffer₁ buffer₂ test [] output work₁ work₂
          pombos copia (List.replicate q ()))) =
      some (positivosCfg .marca buffer₁ buffer₂ false [] (List.replicate q .tick ++ output)
        work₁ work₂ pombos (List.replicate q () ++ copia) []) := …
```

**theorem** `Fronteira418.restauraAtual_eval` (proof elided · prova elidida)

> Restaurar `q` unidades devolve o índice sem tocar a saída.

```lean
theorem restauraAtual_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (work₁ work₂ : List Bool) (pombos atual : List Unit),
      posTick^[2 * q + 1]
        (some (positivosCfg .restauraAtual buffer₁ buffer₂ test [] output work₁ work₂
          pombos (List.replicate q ()) atual)) =
      some (positivosCfg .interior buffer₁ buffer₂ false [] output work₁ work₂
        pombos [] (List.replicate q () ++ atual)) := …
```

**theorem** `Fronteira418.literal_eval` (proof elided · prova elidida)

> Um literal completo guarda seu buraco e deixa o índice no valor emitido.

```lean
theorem literal_eval (base : ℕ) (buffer₁ buffer₂ : Option Bool) (test : Bool)
    (output : List Simbolo) (work₁ work₂ : List Bool) (pombos : List Unit) :
    posTick^[5 * base + 6]
      (some (positivosCfg .interior buffer₁ buffer₂ test [] output (true :: work₁) work₂
        pombos [] (List.replicate (base + 1) ()))) =
    some (positivosCfg .interior (some true) buffer₂ false []
      (codificaLiteral (base, true) ++ output) work₁ (true :: work₂) pombos []
      (List.replicate base ())) := …
```

**def** `Fronteira418.literaisSerial`

> Literais consecutivos de `base` até `base+k-1`.

```lean
def literaisSerial (base k : ℕ) : List Simbolo :=
  (List.range k).flatMap fun j => codificaLiteral (base + j, true)
```

**def** `Fronteira418.interiorSteps`

> Custo exato do laço interno, incluindo seu teste final vazio.

```lean
def interiorSteps : ℕ → ℕ → ℕ
  | _, 0 => 1
  | base, k + 1 => interiorSteps base k + (5 * (base + k) + 6)
```

**def** `Fronteira418.interiorTest`

> O teste só muda depois que ao menos um literal foi processado.

```lean
def interiorTest : ℕ → Bool → Bool
  | 0, test => test
  | _ + 1, _ => false
```

**theorem** `Fronteira418.interiorTest_false` (proof elided · prova elidida)

```lean
@[simp] theorem interiorTest_false (k : ℕ) : interiorTest k false = false := …
```

**theorem** `Fronteira418.interior_eval` (proof elided · prova elidida)

> O laço interno emite os literais em ordem e guarda todos os buracos.

```lean
theorem interior_eval :
    ∀ (k base : ℕ) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (work₂ : List Bool) (pombos : List Unit),
      posTick^[interiorSteps base k]
        (some (positivosCfg .interior buffer₁ buffer₂ test [] output
          (List.replicate k true) work₂ pombos [] (List.replicate (base + k) ()))) =
      some (positivosCfg .restauraB none buffer₂ (interiorTest k test) []
        (literaisSerial base k ++ output) [] (List.replicate k true ++ work₂) pombos []
        (List.replicate base ())) := …
```

**theorem** `Fronteira418.preparaBloco_eval` (proof elided · prova elidida)

> Cada linha de preparação soma `k` unidades e guarda `k` buracos.

```lean
theorem preparaBloco_eval :
    ∀ (k : ℕ) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (work₂ : List Bool) (pombos copia atual : List Unit),
      posTick^[3 * k + 1]
        (some (positivosCfg .preparaBloco buffer₁ buffer₂ test [] output
          (List.replicate k true) work₂ pombos copia atual)) =
      some (positivosCfg .restauraPreparacaoB none buffer₂ test [] output []
        (List.replicate k true ++ work₂) pombos copia (List.replicate k () ++ atual)) := …
```

**theorem** `Fronteira418.restauraPreparacaoB_eval` (proof elided · prova elidida)

> Restaurar a pilha de preparação não altera o índice acumulado.

```lean
theorem restauraPreparacaoB_eval :
    ∀ (xs acc : List Bool) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (pombos copia atual : List Unit),
      posTick^[xs.length + 1]
        (some (positivosCfg .restauraPreparacaoB buffer₁ buffer₂ test [] output acc xs
          pombos copia atual)) =
      some (positivosCfg .prepara buffer₁ none test [] output (xs.reverse ++ acc) []
        pombos copia atual) := …
```

**theorem** `Fronteira418.restauraP_eval` (proof elided · prova elidida)

> Devolver `q` pombos ao contador externo.

```lean
theorem restauraP_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (work₁ work₂ : List Bool) (pombos atual : List Unit),
      posTick^[2 * q + 1]
        (some (positivosCfg .restauraP buffer₁ buffer₂ test [] output work₁ work₂
          pombos (List.replicate q ()) atual)) =
      some (positivosCfg .exterior buffer₁ buffer₂ false [] output work₁ work₂
        (List.replicate q () ++ pombos) [] atual) := …
```

**def** `Fronteira418.preparaSteps`

> Custo da preparação, antes de devolver os pombos.

```lean
def preparaSteps : ℕ → ℕ → ℕ
  | 0, _ => 1
  | p + 1, b => preparaSteps p b + ((b + 1) + ((3 * b + 1) + 2))
```

**theorem** `Fronteira418.prepara_eval` (proof elided · prova elidida)

> A preparação acumula `p·b` e guarda os `p` pombos para restauração.

```lean
theorem prepara_eval :
    ∀ (p b : ℕ) (test : Bool) (output : List Simbolo) (copia atual : List Unit),
      posTick^[preparaSteps p b]
        (some (positivosCfg .prepara none none test [] output
          (List.replicate b true) [] (List.replicate p ()) copia atual)) =
      some (positivosCfg .restauraP none none false [] output
        (List.replicate b true) [] [] (List.replicate p () ++ copia)
        (List.replicate (p * b) () ++ atual)) := …
```

**def** `Fronteira418.preparaCompletoSteps`

> Custo completo da inicialização, com os pombos já restaurados.

```lean
def preparaCompletoSteps (p b : ℕ) := (2 * p + 1) + preparaSteps p b
```

**theorem** `Fronteira418.preparaCompleto_eval` (proof elided · prova elidida)

> Depois da carga, a inicialização entrega `p`, `b` e o índice `p·b`.

```lean
theorem preparaCompleto_eval (p b : ℕ) (test : Bool)
    (output : List Simbolo) (atual : List Unit) :
    posTick^[preparaCompletoSteps p b]
      (some (positivosCfg .prepara none none test [] output
        (List.replicate b true) [] (List.replicate p ()) [] atual)) =
    some (positivosCfg .exterior none none false [] output
      (List.replicate b true) [] (List.replicate p ()) []
      (List.replicate (p * b) () ++ atual)) := …
```

**theorem** `Fronteira418.restauraB_eval` (proof elided · prova elidida)

> Restauração dos buracos depois do laço interno.

```lean
theorem restauraB_eval :
    ∀ (xs acc : List Bool) (buffer₁ buffer₂ : Option Bool) (test : Bool)
      (output : List Simbolo) (pombos copia atual : List Unit),
      posTick^[xs.length + 1]
        (some (positivosCfg .restauraB buffer₁ buffer₂ test [] output acc xs
          pombos copia atual)) =
      some (positivosCfg .exterior buffer₁ none test [] output (xs.reverse ++ acc) []
        pombos copia atual) := …
```

**def** `Fronteira418.blocosPositivosCodificados`

> A parte positiva já codificada para a fita.

```lean
def blocosPositivosCodificados (p b : ℕ) : List Simbolo :=
  (positivosPHPSerial p b).flatMap codificaClausula
```

**theorem** `Fronteira418.literaisSerial_bloco` (proof elided · prova elidida)

> O laço interno seguido de `fimC` é uma cláusula codificada.

```lean
theorem literaisSerial_bloco (base b : ℕ) :
    literaisSerial base b ++ [Simbolo.fimC] = codificaClausula (blocoPHPSerial b base) := …
```

**def** `Fronteira418.positivosHalt`

> Configuração parada, com apenas a saída ocupada.

```lean
def positivosHalt (output : List Simbolo) : BuilderCfg positivosProgram where
  label := none
  buffer₁ := none
  buffer₂ := none
  test := false
  input := []
  output := output
  work₁ := []
  work₂ := []
  counter₁ := []
  counter₂ := []
  counter₃ := []
```

**theorem** `Fronteira418.limpaFinal_eval` (proof elided · prova elidida)

> Drenagem dos marcadores que restam quando os blocos terminam.

```lean
theorem limpaFinal_eval :
    ∀ (xs : List Bool) (buffer₁ buffer₂ : Option Bool) (test : Bool) (output : List Simbolo),
      posTick^[xs.length + 2]
        (some (positivosCfg .limpaFinal buffer₁ buffer₂ test [] output xs [] [] [] [])) =
      some (positivosHalt output) := …
```

**def** `Fronteira418.exteriorSteps`

> Custo do laço externo, incluindo a parada final.

```lean
def exteriorSteps : ℕ → ℕ → ℕ
  | 0, b => b + 3
  | p + 1, b => exteriorSteps p b + ((b + 1) + (interiorSteps (p * b) b + 2))
```

**theorem** `Fronteira418.exterior_eval` (proof elided · prova elidida)

> O laço externo produz os blocos positivos em ordem crescente.

```lean
theorem exterior_eval :
    ∀ (p b : ℕ) (test : Bool) (output : List Simbolo),
      posTick^[exteriorSteps p b]
        (some (positivosCfg .exterior none none test [] output
          (List.replicate b true) [] (List.replicate p ()) [] (List.replicate (p * b) ()))) =
      some (positivosHalt (blocosPositivosCodificados p b ++ output)) := …
```

**theorem** `Fronteira418.cargaP_length` (proof elided · prova elidida)

> As cargas medem as duas classes de marcadores.

```lean
theorem cargaP_length (xs : List Bool) :
    (cargaP xs).length = (xs.filter fun bit => !bit).length := …
```

**theorem** `Fronteira418.cargaB_length` (proof elided · prova elidida)

```lean
theorem cargaB_length (xs : List Bool) :
    (cargaB xs).length = (xs.filter id).length := …
```

**theorem** `Fronteira418.cargaP_add_cargaB_length` (proof elided · prova elidida)

```lean
theorem cargaP_add_cargaB_length (xs : List Bool) :
    (cargaP xs).length + (cargaB xs).length = xs.length := …
```

**theorem** `Fronteira418.cargaP_eq_replicate` (proof elided · prova elidida)

```lean
theorem cargaP_eq_replicate (xs : List Bool) :
    cargaP xs = List.replicate (cargaP xs).length () := …
```

**theorem** `Fronteira418.cargaB_all_true` (proof elided · prova elidida)

```lean
theorem cargaB_all_true (xs : List Bool) : ∀ x ∈ cargaB xs, x = true := …
```

**theorem** `Fronteira418.cargaB_eq_replicate` (proof elided · prova elidida)

```lean
theorem cargaB_eq_replicate (xs : List Bool) :
    cargaB xs = List.replicate (cargaB xs).length true := …
```

**def** `Fronteira418.positivosInputSteps`

> Tempo total para qualquer entrada, contado pelos dois tipos de marcador.

```lean
def positivosInputSteps (input : List Bool) : ℕ :=
  let p := (cargaP input).length
  let b := (cargaB input).length
  exteriorSteps p b + (preparaCompletoSteps p b + ((2 * input.length + 1) + 1))
```

**def** `Fronteira418.positivosInputOutput`

> Saída total para qualquer entrada booleana.

```lean
def positivosInputOutput (input : List Bool) : List Simbolo :=
  blocosPositivosCodificados (cargaP input).length (cargaB input).length
```

**theorem** `Fronteira418.positivosProgram_eval` (proof elided · prova elidida)

> Execução completa do construtor: início, carga, preparação e blocos.

```lean
theorem positivosProgram_eval (input : List Bool) :
    posTick^[positivosInputSteps input]
      (some (initialCfg positivosProgram input)) =
    some (positivosHalt (positivosInputOutput input)) := …
```

**theorem** `Fronteira418.positivosProgram_marcadosPHP` (proof elided · prova elidida)

> Na entrada marcada, a saída pública é exatamente a fórmula dos positivos.

```lean
theorem positivosProgram_marcadosPHP (p b : ℕ) :
    positivosInputOutput (marcadosPHP p b) = blocosPositivosCodificados p b := …
```

### `TGLExt.Fronteira418.PombosReconhecimento` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosReconhecimento.lean)

> # Reconhecimento computável do certificado dos pombos
>
> Uma única decisão booleana verifica todas as condições do certificado: menos
> buracos que pombos, presença dos blocos, positividade, disjunção e as cláusulas
> negativas. A decisão é computável e equivale à existência do certificado formal.
>
> O candidato `(p, b, bloco, comp)` é um dado de entrada; este módulo não procura
> esse candidato no espaço de todos os grafos.

**instance** `(instance)`

> Igualdade computável dos literais, pelos seus dois campos.

```lean
local instance {n : ℕ} : DecidableEq (Literal n) := fun a b => by
  cases a with
  | mk i s =>
    cases b with
    | mk j t =>
      exact decidable_of_iff (i = j ∧ s = t) (by simp)
```

**def** `Fronteira418.validaCertificado`

> A decisão computável da forma certificada dos pombos.

```lean
def validaCertificado {n : ℕ} (φ : CNF n) (p b : ℕ)
    (bloco : Fin p → Clausula n) (comp : Fin n → Fin b) : Bool :=
  decide (b < p) && (
    ((List.finRange p).all fun i => decide (bloco i ∈ φ)) && (
      ((List.finRange p).all fun i => (bloco i).all fun l => l.pos) && (
        ((List.finRange p).all fun i => (List.finRange p).all fun j =>
          (bloco i).all fun l => (bloco j).all fun l' =>
            decide (l.var = l'.var → i = j)) &&
        ((List.finRange n).all fun u => (List.finRange n).all fun v =>
          decide (u ≠ v → comp u = comp v →
            ([⟨u, false⟩, ⟨v, false⟩] : Clausula n) ∈ φ)))))
```

**def** `Fronteira418.certificado_de_valido`

> Toda resposta positiva produz o certificado formal.

```lean
def certificado_de_valido {n : ℕ} (φ : CNF n) (p b : ℕ)
    (bloco : Fin p → Clausula n) (comp : Fin n → Fin b)
    (h : validaCertificado φ p b bloco comp = true) : CertificadoPombo φ := by
  simp only [validaCertificado, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_eq] at h
  rcases h with ⟨hlt, hmem, hpos, hdisj, hneg⟩
  refine {
    p := p
    b := b
    bloco := bloco
    comp := comp
    mem := ?_
    positivo := ?_
    disj := ?_
    neg := ?_
    menor := hlt
  }
  · intro i
    exact hmem i (List.mem_finRange i)
  · intro i l hl
    exact hpos i (List.mem_finRange i) l hl
  · intro i j l hl l' hl'
    exact hdisj i (List.mem_finRange i) j (List.mem_finRange j) l hl l' hl'
  · intro u v huv hc
    exact hneg u (List.mem_finRange u) v (List.mem_finRange v) huv hc
```

**theorem** `Fronteira418.valido_de_certificado` (proof elided · prova elidida)

> Todo certificado formal passa na decisão booleana.

```lean
theorem valido_de_certificado {n : ℕ} (φ : CNF n) (H : CertificadoPombo φ) :
    validaCertificado φ H.p H.b H.bloco H.comp = true := …
```

**theorem** `Fronteira418.valida_sse_existe_certificado` (proof elided · prova elidida)

> A decisão booleana e o certificado do mesmo candidato são a mesma forma.

```lean
theorem valida_sse_existe_certificado {n : ℕ} (φ : CNF n) (p b : ℕ)
    (bloco : Fin p → Clausula n) (comp : Fin n → Fin b) :
    validaCertificado φ p b bloco comp = true ↔
      ∃ H : CertificadoPombo φ, H.p = p ∧ H.b = b ∧ HEq H.bloco bloco ∧ HEq H.comp comp := …
```

**theorem** `Fronteira418.valido_decideSAT_false` (proof elided · prova elidida)

> O certificado positivo decide SAT sem escrever a prova por resolução.

```lean
theorem valido_decideSAT_false {n : ℕ} (φ : CNF n) (p b : ℕ)
    (bloco : Fin p → Clausula n) (comp : Fin n → Fin b)
    (h : validaCertificado φ p b bloco comp = true) :
    decideSAT (aFormulaNaFita φ) = false := …
```

**theorem** `Fronteira418.valido_no_poco_execucao` (proof elided · prova elidida)

> O verificador positivo liga diretamente a execução linear do poço.

```lean
theorem valido_no_poco_execucao {n : ℕ} (φ : CNF n) (p b : ℕ)
    (bloco : Fin p → Clausula n) (comp : Fin n → Fin b)
    (h : validaCertificado φ p b bloco comp = true) :
    ∃ k : ℕ, ∃ c : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ,
      HaltsInSteps finTM2_Poco (initCfg finTM2_Poco (tokensPoco p b)) c k ∧
      c.stk PocoK.saida = codificaSaida (decideSAT (aFormulaNaFita φ)) ∧
      1 ≤ k ∧ k ≤ pocoPoly.eval (tokensPoco p b).length := …
```

**def** `Fronteira418.phi2`

> Dois pombos e um só buraco, como teste computável.

```lean
def phi2 : CNF 2 :=
  [[⟨0, true⟩], [⟨1, true⟩],
    [⟨0, false⟩, ⟨1, false⟩], [⟨1, false⟩, ⟨0, false⟩]]
```

**def** `Fronteira418.bloco2`

```lean
def bloco2 : Fin 2 → Clausula 2 := fun i => [⟨i, true⟩]
```

**def** `Fronteira418.comp2`

```lean
def comp2 : Fin 2 → Fin 1 := fun _ => 0
```

**theorem** `Fronteira418.valida_phi2` (proof elided · prova elidida)

> O teste executa no avaliador e também no kernel.

```lean
theorem valida_phi2 : validaCertificado phi2 2 1 bloco2 comp2 = true := …
```

**theorem** `Fronteira418.phi2_sem_nome` (proof elided · prova elidida)

```lean
theorem phi2_sem_nome : ¬ SAT phi2 := …
```

### `TGLExt.Fronteira418.PombosRelogioProduto` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosRelogioProduto.lean)

> # O relógio `p·b` e os índices das variáveis PHP
>
> O laço duplo verificado emite uma unidade para cada par cujo primeiro marcador
> é um pombo (`false`) e cujo segundo é um buraco (`true`). Na entrada marcada,
> o relógio tem exatamente `p·b` unidades. A composição com o serializador unário
> produz os índices `0, ..., p·b-1` por uma única TM2 polinomial.

**def** `Fronteira418.produtoPHPBody`

> Emite uma unidade somente no cruzamento pombo–buraco.

```lean
def produtoPHPBody : LoopBody (Bool × Bool) Unit where
  emit
    | (false, true) => [()]
    | _ => []
  cost _ := 1
  emit_length_le_cost pair := by
    rcases pair with ⟨pombo, buraco⟩
    cases pombo <;> cases buraco <;> simp
```

**def** `Fronteira418.relogioProdutoPHP`

> Relógio do produto das duas contagens marcadas.

```lean
def relogioProdutoPHP (input : List Bool) : List Unit :=
  nestedLoopOutput produtoPHPBody input
```

**def** `Fronteira418.relogioProdutoPHP_TM2`

> O relógio é uma TM2 polinomial concreta.

```lean
noncomputable def relogioProdutoPHP_TM2 :
    Turing.TM2ComputableInPolyTime id id relogioProdutoPHP := by
  change Turing.TM2ComputableInPolyTime id id (nestedLoopOutput produtoPHPBody)
  exact nestedLoop_computableInPolyTime produtoPHPBody
```

**theorem** `Fronteira418.linhaProduto_length` (proof elided · prova elidida)

```lean
private theorem linhaProduto_length (pombo : Bool) (input : List Bool) :
    (input.flatMap fun buraco => produtoPHPBody.emit (pombo, buraco)).length =
      if !pombo then (input.filter id).length else 0 := …
```

**theorem** `Fronteira418.produto_flatMap_length` (proof elided · prova elidida)

```lean
private theorem produto_flatMap_length (outerInput innerInput : List Bool) :
    (outerInput.flatMap fun pombo =>
      innerInput.flatMap fun buraco => produtoPHPBody.emit (pombo, buraco)).length =
      (outerInput.filter fun bit => !bit).length * (innerInput.filter id).length := …
```

**theorem** `Fronteira418.relogioProdutoPHP_length` (proof elided · prova elidida)

> A contagem geral do laço duplo é o produto dos dois filtros.

```lean
theorem relogioProdutoPHP_length (input : List Bool) :
    (relogioProdutoPHP input).length =
      (input.filter fun bit => !bit).length * (input.filter id).length := …
```

**theorem** `Fronteira418.relogioProdutoPHP_marcadosPHP` (proof elided · prova elidida)

> Na entrada `p` pombos e `b` buracos, o relógio tem exatamente `p·b`.

```lean
theorem relogioProdutoPHP_marcadosPHP (p b : ℕ) :
    (relogioProdutoPHP (marcadosPHP p b)).length = p * b := …
```

**def** `Fronteira418.indicesVariaveisPHP`

> A corrente de índices de todas as variáveis.

```lean
def indicesVariaveisPHP (input : List Bool) : List Bool :=
  unaryIndexStream (relogioProdutoPHP input).length
```

**def** `Fronteira418.indicesVariaveisPHP_TM2`

> Uma TM2 polinomial produz todos os índices depois de calcular o produto.

```lean
noncomputable def indicesVariaveisPHP_TM2 :
    Turing.TM2ComputableInPolyTime id id indicesVariaveisPHP := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    relogioProdutoPHP_TM2 unaryIndexStream_computableInPolyTime
  change Turing.TM2ComputableInPolyTime id id
    (fun input => unaryIndexStream (relogioProdutoPHP input).length)
  exact Classical.choice composed
```

**theorem** `Fronteira418.indicesVariaveisPHP_marcadosPHP` (proof elided · prova elidida)

> Na família marcada, a saída é a corrente canônica de `p·b` índices.

```lean
theorem indicesVariaveisPHP_marcadosPHP (p b : ℕ) :
    indicesVariaveisPHP (marcadosPHP p b) = unaryIndexStream (p * b) := …
```

### `TGLExt.Fronteira418.PombosSerial` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosSerial.lean)

> # Forma serial dos candidatos PHP
>
> Os blocos positivos são escritos como `List.range`, com índices naturais. A
> igualdade é com a fórmula crua original, não apenas uma equivalência de SAT.
> Os negativos permanecem na ordem original nesta etapa.

**def** `Fronteira418.blocoPHPSerial`

> Um bloco positivo serial: `base, base+1, ..., base+b-1`.

```lean
def blocoPHPSerial (b base : ℕ) : List (ℕ × Bool) :=
  (List.range b).map fun j => (base + j, true)
```

**theorem** `Fronteira418.varPHP_val` (proof elided · prova elidida)

> O valor do índice `varPHP i j` é `j + b·i`.

```lean
theorem varPHP_val {p b : ℕ} (i : Fin p) (j : Fin b) :
    (varPHP i j).val = j.val + b * i.val := …
```

**theorem** `Fronteira418.blocoPHPSerial_eq` (proof elided · prova elidida)

> A forma serial do bloco é literalmente a forma crua original.

```lean
theorem blocoPHPSerial_eq {p b : ℕ} (i : Fin p) :
    blocoPHPSerial b (b * i.val) =
      (blocoPHP (p := p) (b := b) i).map fun l : Literal (p * b) => (l.var.val, l.pos) := …
```

**def** `Fronteira418.positivosPHPSerial`

> Todos os blocos positivos em ordem crescente de pombo.

```lean
def positivosPHPSerial (p b : ℕ) : List (List (ℕ × Bool)) :=
  (List.range p).map fun i => blocoPHPSerial b (b * i)
```

**def** `Fronteira418.negativosPHP`

> A parte negativa, mantida separada sem mudar sua ordem.

```lean
def negativosPHP (p b : ℕ) : CNF (p * b) :=
  ((List.finRange (p * b)) ×ˢ (List.finRange (p * b))).filterMap fun uv =>
    if compPHP uv.1 = compPHP uv.2 then some (parNegativoPHP uv.1 uv.2) else none
```

**def** `Fronteira418.negativosPHPSerial`

> A parte negativa já convertida à fita crua.

```lean
def negativosPHPSerial (p b : ℕ) : List (List (ℕ × Bool)) :=
  aFormulaNaFita (negativosPHP p b)
```

**theorem** `Fronteira418.positivosPHPSerial_eq` (proof elided · prova elidida)

> Os positivos seriais são a imagem crua dos blocos originais.

```lean
theorem positivosPHPSerial_eq (p b : ℕ) :
    positivosPHPSerial p b =
      aFormulaNaFita (List.ofFn fun i : Fin p => blocoPHP (p := p) (b := b) i) := …
```

**theorem** `Fronteira418.phpCNF_serial` (proof elided · prova elidida)

> A fórmula crua inteira é a concatenação serial dos dois grupos.

```lean
theorem phpCNF_serial (p b : ℕ) :
    aFormulaNaFita (phpCNF p b) = positivosPHPSerial p b ++ negativosPHPSerial p b := …
```

**theorem** `Fronteira418.codificaFormula_php_serial` (proof elided · prova elidida)

> A serialização da fórmula também se divide exatamente nos dois grupos.

```lean
theorem codificaFormula_php_serial (p b : ℕ) :
    codificaFormula (aFormulaNaFita (phpCNF p b)) =
      (positivosPHPSerial p b).flatMap codificaClausula ++
        (negativosPHPSerial p b).flatMap codificaClausula ++ [Simbolo.fimF] := …
```

### `TGLExt.Fronteira418.PombosTradutor` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosTradutor.lean)

> # A tradução explícita da fórmula crua aos tokens do poço
>
> `encontraPHP` procura um par `(p,b)` no produto finito dos intervalos até `L`.
> `traduzPHP` transforma o par encontrado nos tokens `p+b` da máquina do poço.
> A função é computável e a resposta `some` é correta. Não há extração clássica de
> uma prova existencial no caminho da tradução.

**def** `Fronteira418.candidatoValido`

> O predicado testado em cada par `(p,b)`.

```lean
def candidatoValido (f : List (List (ℕ × Bool))) (q : ℕ × ℕ) : Bool :=
  decide (q.2 < q.1) && decide (aFormulaNaFita (phpCNF q.1 q.2) = f)
```

**def** `Fronteira418.encontraPHP`

> A busca do primeiro par que representa a fórmula crua.

```lean
def encontraPHP (f : List (List (ℕ × Bool))) : Option (ℕ × ℕ) :=
  let L := (codificaSoFormula f).length
  ((List.range (L + 1)) ×ˢ (List.range (L + 1))).find? (candidatoValido f)
```

**def** `Fronteira418.traduzPHP`

> A tradução efetiva: um par encontrado vira a palavra do poço.

```lean
def traduzPHP (f : List (List (ℕ × Bool))) : Option (List TokPoco) :=
  (encontraPHP f).map fun q => tokensPoco q.1 q.2
```

**theorem** `Fronteira418.predicado_de_find` (proof elided · prova elidida)

> Quem foi encontrado satisfez o predicado.

```lean
theorem predicado_de_find {α : Type} (p : α → Bool) : ∀ (l : List α) (a : α),
    l.find? p = some a → p a = true := …
```

**theorem** `Fronteira418.find_existe` (proof elided · prova elidida)

> Existência de uma prova de predicado dá uma resposta `some`.

```lean
theorem find_existe {α : Type} (p : α → Bool) (l : List α)
    (h : ∃ a ∈ l, p a = true) : ∃ a, l.find? p = some a := …
```

**theorem** `Fronteira418.dados_de_encontraPHP` (proof elided · prova elidida)

> Um par devolvido por `encontraPHP` representa exatamente a fórmula.

```lean
theorem dados_de_encontraPHP (f : List (List (ℕ × Bool))) (p b : ℕ)
    (h : encontraPHP f = some (p, b)) : b < p ∧ aFormulaNaFita (phpCNF p b) = f := …
```

**theorem** `Fronteira418.traduzPHP_de_encontraPHP` (proof elided · prova elidida)

> A tradução conserva o par encontrado.

```lean
theorem traduzPHP_de_encontraPHP (f : List (List (ℕ × Bool))) (p b : ℕ)
    (h : encontraPHP f = some (p, b)) : traduzPHP f = some (tokensPoco p b) := …
```

**theorem** `Fronteira418.decideSAT_de_encontraPHP` (proof elided · prova elidida)

> O bit da fórmula associado a um par encontrado é `false`.

```lean
theorem decideSAT_de_encontraPHP (f : List (List (ℕ × Bool))) (p b : ℕ)
    (h : encontraPHP f = some (p, b)) : decideSAT f = false := …
```

**theorem** `Fronteira418.encontraPHP_da_familia` (proof elided · prova elidida)

> Toda instância PHP produz uma resposta `some`, sem escolha clássica.

```lean
theorem encontraPHP_da_familia (p b : ℕ) (h : b < p) :
    ∃ q : ℕ × ℕ, encontraPHP (aFormulaNaFita (phpCNF p b)) = some q := …
```

**theorem** `Fronteira418.encontra_de_reconhecePHP` (proof elided · prova elidida)

> O reconhecedor booleano e a busca do par são compatíveis.

```lean
theorem encontra_de_reconhecePHP (f : List (List (ℕ × Bool)))
    (h : reconhecePHP f = true) : ∃ q : ℕ × ℕ, encontraPHP f = some q := …
```

**theorem** `Fronteira418.execucao_de_encontraPHP` (proof elided · prova elidida)

> O par encontrado executa no poço com o bit da fórmula pública e prazo
> linear explícito.

```lean
theorem execucao_de_encontraPHP (f : List (List (ℕ × Bool))) (p b : ℕ)
    (h : encontraPHP f = some (p, b)) :
    ∃ k : ℕ, ∃ c : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ,
      HaltsInSteps finTM2_Poco (initCfg finTM2_Poco (tokensPoco p b)) c k ∧
      c.stk PocoK.saida = codificaSaida (decideSAT f) ∧
      1 ≤ k ∧ k ≤ 2 * (p + b) + 3 := …
```

### `TGLExt.Fronteira418.PonteDecisorEscritor` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PonteDecisorEscritor.lean)

> # Do decisor ao escritor do leitor
>
> A face crua da autoredutibilidade: `leitorDoSentido` usa o decisor para escrever
> uma testemunha no formato exigido por `a_escrita_do_leitor_fecha`.
> Abaixo, um produtor polinomial dos bits do leitor do sentido, tomado como hipótese (`N`), é ligado ao escritor do par fórmula–testemunha (`escritorDoLeitor`) e à fronteira (`a_fronteira_se_o_nome_for_polinomial`), sem hipóteses sobre fórmulas restritas; esse produtor não é construído aqui.

**def** `Fronteira418.leitorDoSentido`

> O leitor crudo escrito pelo sentido: uma consulta por nome da fita.

```lean
noncomputable def leitorDoSentido (f : FormulaCrua) : List Bool :=
  oNome decideSAT (nomesDaFita f) f
```

**theorem** `Fronteira418.leitorDoSentido_certo` (proof elided · prova elidida)

> A saída do leitor do sentido verifica toda fórmula satisfazível.

```lean
theorem leitorDoSentido_certo (f : FormulaCrua) (hf : satisfazivel f) :
    verificaNaFita f (leitorDoSentido f) = true := …
```

**theorem** `Fronteira418.leitorDoSentido_length` (proof elided · prova elidida)

> O leitor escreve exatamente uma letra por nome da fita.

```lean
theorem leitorDoSentido_length (f : FormulaCrua) :
    (leitorDoSentido f).length = nomesDaFita f := …
```

**theorem** `Fronteira418.leitorDoSentido_length_le` (proof elided · prova elidida)

> A testemunha não excede o comprimento da entrada.

```lean
theorem leitorDoSentido_length_le (f : FormulaCrua) :
    (leitorDoSentido f).length ≤ (codificaSoFormula f).length := …
```

**theorem** `Fronteira418.codificaSoFormula_fixa_length` (proof elided · prova elidida)

> Uma consulta da autoredutibilidade não aumenta a fórmula codificada.

```lean
theorem codificaSoFormula_fixa_length (b : Bool) (f : FormulaCrua) :
    (codificaSoFormula (fixa b f)).length ≤ (codificaSoFormula f).length := …
```

**def** `Fronteira418.encodeSimbolo`

> Código finito dos oito símbolos da fita em pares do alfabeto de moldura.

```lean
def encodeSimbolo : Simbolo → UnaryFrameSym × UnaryFrameSym
  | .tick => (.tick, .tick)
  | .litT => (.tick, .separator)
  | .litF => (.tick, .frameEnd)
  | .fimC => (.separator, .tick)
  | .fimF => (.separator, .separator)
  | .sep => (.separator, .frameEnd)
  | .um => (.frameEnd, .tick)
  | .zero => (.frameEnd, .separator)
```

**def** `Fronteira418.decodeSimbolo`

> Decodificação à esquerda do código dos símbolos; o nono par é irrelevante.

```lean
def decodeSimbolo : UnaryFrameSym → UnaryFrameSym → Simbolo
  | .tick, .tick => .tick
  | .tick, .separator => .litT
  | .tick, .frameEnd => .litF
  | .separator, .tick => .fimC
  | .separator, .separator => .fimF
  | .separator, .frameEnd => .sep
  | .frameEnd, .tick => .um
  | .frameEnd, .separator => .zero
  | .frameEnd, .frameEnd => .tick
```

**theorem** `Fronteira418.decode_encodeSimbolo` (proof elided · prova elidida)

```lean
theorem decode_encodeSimbolo (s : Simbolo) :
    decodeSimbolo (encodeSimbolo s).1 (encodeSimbolo s).2 = s := …
```

**def** `Fronteira418.formulaComoPalavra`

> A fórmula original como uma palavra produzida polinomialmente.

```lean
noncomputable def formulaComoPalavra :
    Turing.TM2ComputableInPolyTime codificaSoFormula id codificaSoFormula := by
  let F := Turing.idComputableInPolyTime codificaSoFormula
  exact
    { tm := F.tm
      inputAlphabet := F.inputAlphabet
      outputAlphabet := F.outputAlphabet
      time := F.time
      outputsFun := fun f => by simpa only [id_eq] using F.outputsFun f }
```

**def** `Fronteira418.nomeComoPalavra`

> Retipagem apenas da codificação de saída do produtor do Nome.

```lean
noncomputable def nomeComoPalavra
    (N : Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaBits (leitorDoSentido f)) :=
  { tm := N.tm
    inputAlphabet := N.inputAlphabet
    outputAlphabet := N.outputAlphabet
    time := N.time
    outputsFun := fun f => by simpa only [id_eq] using N.outputsFun f }
```

**def** `Fronteira418.formulaENomeComoPalavra`

> Junta a fórmula original e os bits do Nome sobre a mesma entrada.

```lean
noncomputable def formulaENomeComoPalavra
    (N : Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaSoFormula f ++ codificaBits (leitorDoSentido f)) :=
  fixedPairSameInputConcat_computableInPolyTime
    encodeSimbolo decodeSimbolo decode_encodeSimbolo
    formulaComoPalavra (nomeComoPalavra N)
```

**def** `Fronteira418.escritorDoLeitor`

> O produtor polinomial do Nome fornece o escritor completo do par fórmula–testemunha.

```lean
noncomputable def escritorDoLeitor
    (N : Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaEntrada
      (fun f => (f, leitorDoSentido f)) := by
  let J := formulaENomeComoPalavra N
  have hsemantic (f : FormulaCrua) :
      codificaSoFormula f ++ codificaBits (leitorDoSentido f) =
        codificaEntrada (f, leitorDoSentido f) := by
    simp [codificaSoFormula, codificaEntrada, codificaBits, List.append_assoc]
  exact
    { tm := J.tm
      inputAlphabet := J.inputAlphabet
      outputAlphabet := J.outputAlphabet
      time := J.time
      outputsFun := fun f => by
        have run := J.outputsFun f
        simp only [id_eq] at run
        rw [hsemantic] at run
        exact run }
```

**theorem** `Fronteira418.a_escrita_do_sentido_fecha` (proof elided · prova elidida)

> Uma máquina polinomial para o laço do sentido fecha a fronteira pela Lagrangiana.

```lean
theorem a_escrita_do_sentido_fecha
    (M : Turing.TM2ComputableInPolyTime codificaSoFormula codificaEntrada
      (fun f => (f, leitorDoSentido f))) :
    AFronteira := …
```

**theorem** `Fronteira418.a_fronteira_se_o_nome_for_polinomial` (proof elided · prova elidida)

> Basta produzir polinomialmente os bits do Nome; toda a montagem posterior é automática.

```lean
theorem a_fronteira_se_o_nome_for_polinomial
    (N : Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) :
    AFronteira := …
```

### `TGLExt.Fronteira418.PsibitEnvio` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PsibitEnvio.lean)

> # O envio da fórmula ao psibit pelo relógio β
>
> O peso inscrito é `normalizedSum c (clock m n) φ`; `decodeRho` o leva à
> matriz 2×2 da fonte. O retorno `diagExpect` preserva a coordenada do peso.
> No relógio suficiente, o limiar normalizado `1 / 2^n` decide SAT.
>
> [REAL] Correção semântica. [OPEN] A soma normalizada ainda percorre o cubo e
> é `noncomputable`; este arquivo não produz sua implementação nem o salto TM2.

**def** `Fronteira418.envio`

> A inscrição de uma CNF na fonte do psibit pelo peso do feixe β.

```lean
def envio (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) : fontePsibit.X :=
  decodeRho (normalizedSum c (clock m n) φ) (1 : SignType)
```

**def** `Fronteira418.envioFormula`

> O envio da fórmula crua, usando a CNF dos Nomes da fita.

```lean
def envioFormula (c : TGLCoupling) (m : ℕ) (f : FormulaCrua) : fontePsibit.X :=
  envio c m (paraCNF f)
```

**theorem** `Fronteira418.envio_peso_admissivel` (proof elided · prova elidida)

```lean
theorem envio_peso_admissivel (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) :
    0 ≤ normalizedSum c (clock m n) φ ∧ normalizedSum c (clock m n) φ ≤ 1 := …
```

**theorem** `Fronteira418.retorno_envio_00` (proof elided · prova elidida)

```lean
theorem retorno_envio_00 (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) :
    (fontePsibit.e (envio c m φ)) 0 0 =
      ((normalizedSum c (clock m n) φ : ℝ) : ℂ) := …
```

**theorem** `Fronteira418.leitura_exata_decide_SAT` (proof elided · prova elidida)

```lean
theorem leitura_exata_decide_SAT (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m : ℝ)) {n : ℕ} (φ : CNF n) :
    SAT φ ↔ 1 / (2 : ℝ)^n ≤ ((fontePsibit.e (envio c m φ)) 0 0).re := …
```

**theorem** `Fronteira418.leitura_exata_decide_formula` (proof elided · prova elidida)

```lean
theorem leitura_exata_decide_formula (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m : ℝ)) (f : FormulaCrua) :
    decideSAT f = true ↔
      1 / (2 : ℝ)^(nomesDaFita f) ≤
        ((fontePsibit.e (envioFormula c m f)) 0 0).re := …
```

### `TGLExt.Fronteira418.PsibitFonte` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PsibitFonte.lean)

> # O psibit como fonte de uma transição completa
>
> [INPUT/ONTO] O objeto é o psibit. [REAL] Sua travessia `diagExpect` é
> idempotente e forma uma `Maquina` com relógio constante um. O retorno é o
> colapso do estado. Isto constrói a fonte, não o envio SAT nem o salto TM2.

**def** `Fronteira418.fontePsibit`

> A fonte do psibit: estados 2×2, colapso e uma única transição.

```lean
def fontePsibit : Maquina where
  X := Matrix (Fin 2) (Fin 2) ℂ
  p := diagExpect
  T := fun _ => 1
  para := fun x => diagExpect_idem x
```

**theorem** `Fronteira418.fonte_psibit_tem_um_ciclo` (proof elided · prova elidida)

```lean
theorem fonte_psibit_tem_um_ciclo (x : fontePsibit.X) :
    fontePsibit.T x = 1 := …
```

**theorem** `Fronteira418.retorno_psibit` (proof elided · prova elidida)

```lean
theorem retorno_psibit (x : fontePsibit.X) :
    fontePsibit.e x = diagExpect x := …
```

### `TGLExt.Fronteira418.PsibitQuantizado` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PsibitQuantizado.lean)

> # A leitura quantizada do psibit
>
> O retorno real é convertido no numerador diádico de `n+3` bits. A precisão e
> o bit SAT são provados diretamente sobre a matriz retornada pela fonte.
> A produção do piso permanece não computável nesta especificação.

**def** `Fronteira418.respostaPsibit`

> O numerador inteiro lido no retorno do psibit.

```lean
def respostaPsibit (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) : ℕ :=
  ⌊((fontePsibit.e (envio c m φ)) 0 0).re * (2 : ℝ)^(n+2)⌋₊
```

**def** `Fronteira418.respostaPsibitFormula`

> A versão para a fórmula crua da fita.

```lean
def respostaPsibitFormula (c : TGLCoupling) (m : ℕ) (f : FormulaCrua) : ℕ :=
  respostaPsibit c m (paraCNF f)
```

**theorem** `Fronteira418.resposta_psibit_precisao` (proof elided · prova elidida)

```lean
theorem resposta_psibit_precisao (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) :
    |(dyadic n (respostaPsibit c m φ) : ℝ) - normalizedSum c (clock m n) φ| ≤
      1 / (4 * (2 : ℝ)^n) := …
```

**theorem** `Fronteira418.resposta_psibit_decide` (proof elided · prova elidida)

```lean
theorem resposta_psibit_decide (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m : ℝ)) {n : ℕ} (φ : CNF n) :
    2 ≤ respostaPsibit c m φ ↔ SAT φ := …
```

**theorem** `Fronteira418.resposta_psibit_bits` (proof elided · prova elidida)

```lean
theorem resposta_psibit_bits (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) :
    respostaPsibit c m φ < 2^(n+3) := …
```

**theorem** `Fronteira418.resposta_psibit_formula_decide` (proof elided · prova elidida)

```lean
theorem resposta_psibit_formula_decide (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m : ℝ)) (f : FormulaCrua) :
    decideSAT f = true ↔ 2 ≤ respostaPsibitFormula c m f := …
```

**theorem** `Fronteira418.resposta_psibit_conta` (proof elided · prova elidida)

```lean
theorem resposta_psibit_conta (c : TGLCoupling) (m : ℕ)
    (hm : Real.log 2 / c.beta < (m : ℝ)) {n : ℕ} (φ : CNF n) :
    (respostaPsibit c m φ + 1) / 4 = TGLExt.SondaContagem.contaSolucoes φ := …
```

### `TGLExt.Fronteira418.PsibitRazao` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PsibitRazao.lean)

> # A razão de duas leituras do psibit
>
> A leitura absoluta de `PsibitQuantizado` conta soluções. Aqui a decisão usa
> somente a razão entre dois feixes consecutivos e a margem ampliada `2*β/5`.
> Nenhuma aproximação é produzida; ela permanece um dado explícito.

**def** `Fronteira418.envioTempo`

> A inscrição do feixe em um índice arbitrário do relógio β.

```lean
def envioTempo (c : TGLCoupling) (k : ℕ) {n : ℕ} (φ : CNF n) : fontePsibit.X :=
  decodeRho (normalizedSum c k φ) (1 : SignType)
```

**theorem** `Fronteira418.retorno_envioTempo_00` (proof elided · prova elidida)

```lean
theorem retorno_envioTempo_00 (c : TGLCoupling) (k : ℕ) {n : ℕ} (φ : CNF n) :
    (fontePsibit.e (envioTempo c k φ)) 0 0 =
      ((normalizedSum c k φ : ℝ) : ℂ) := …
```

**def** `Fronteira418.razaoPsibit`

> A razão entre os pesos retornados após `k+1` e `k` passos.

```lean
def razaoPsibit (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) : ℝ :=
  ((fontePsibit.e (envioTempo c (clock m n + 1) φ)) 0 0).re /
    ((fontePsibit.e (envioTempo c (clock m n) φ)) 0 0).re
```

**theorem** `Fronteira418.razao_psibit_eq` (proof elided · prova elidida)

```lean
theorem razao_psibit_eq (c : TGLCoupling) (m : ℕ) {n : ℕ} (φ : CNF n) :
    razaoPsibit c m φ = razao φ (1-c.beta) (clock m n) := …
```

**theorem** `Fronteira418.razao_psibit_decide` (proof elided · prova elidida)

```lean
theorem razao_psibit_decide (c : TGLCoupling) (m : ℕ)
    (hm : (1-c.beta)^m ≤ 1/2) {n : ℕ} (φ : CNF n) (z : ℝ)
    (err : |z-razaoPsibit c m φ| ≤ 2*c.beta/5) :
    SAT φ ↔ 1-3*c.beta/5 < z := …
```

**def** `Fronteira418.razaoPsibitFormula`

> A mesma razão decide a fórmula crua, após a tradução à CNF da fita.

```lean
def razaoPsibitFormula (c : TGLCoupling) (m : ℕ) (f : FormulaCrua) : ℝ :=
  razaoPsibit c m (paraCNF f)
```

**theorem** `Fronteira418.razao_psibit_formula_decide` (proof elided · prova elidida)

```lean
theorem razao_psibit_formula_decide (c : TGLCoupling) (m : ℕ)
    (hm : (1-c.beta)^m ≤ 1/2) (f : FormulaCrua) (z : ℝ)
    (err : |z-razaoPsibitFormula c m f| ≤ 2*c.beta/5) :
    decideSAT f = true ↔ 1-3*c.beta/5 < z := …
```

### `TGLExt.Fronteira418.QWEN.ADagonalDosNegativos` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/ADagonalDosNegativos.lean)

> # A Hessiana nos negativos
>
> A Hessiana é escrita como a da extensão multilinear da
> Lagrangiana (a única extensão de `L` do cubo `{0,1}ⁿ` que é afim em cada variável), restrita às variáveis que
> aparecem negadas, por diferenças mistas no cubo (que ela seja a das derivadas segundas da extensão é [KNOWN], fora do tipo):
>
> * diagonal zero (`a_diagonal_e_zero`), posta na definição porque a extensão é afim em cada variável [KNOWN]; daí
>   `diagonalNegativos_naoNegativa`;
> * fora da diagonal, a diferença mista `L(1,1) − L(1,0) − L(0,1) + L(0,0)` nas duas variáveis;
> * parede `hessiana_nao_e_semidefinida`: na cláusula `¬x₀ ∨ ¬x₁` a Hessiana é `[[0,1],[1,0]]` (`a_diagonal_e_zero`, `hessiana_do_par_01`, `hessiana_do_par_10`) e a forma
>   quadrática, negativa em algum vetor, vale `−2` em `(1, −1)`. Que a extensão, por isso, não seja convexa nos negativos é o passo
>   de cálculo [KNOWN], fora do tipo.
>
> O par diagonal `(u, u)` dos negativos está em `PombosNaFita418.ADiagonalDosNegativos` e em
> `QWEN.PombosFechamento`.
>
> Sem sorry, sem axioma novo.

**def** `Fronteira418.QWEN.apareceNegada`

> A variável `i` aparece negada em alguma cláusula de `φ`.

```lean
def apareceNegada {n : ℕ} (φ : Formula n) (i : Fin n) : Prop :=
  ∃ C ∈ φ, ∃ l ∈ C, l.var = i ∧ l.pos = false
```

**def** `Fronteira418.QWEN.fixa`

> Fixa a variável `i` no valor `b`.

```lean
def fixa {n : ℕ} (x : Fin n → Bool) (i : Fin n) (b : Bool) : Fin n → Bool := Function.update x i b
```

**def** `Fronteira418.QWEN.diferencaMista`

> A diferença mista de `L` nas variáveis `i, k`, lida como a derivada segunda mista da extensão multilinear [KNOWN].

```lean
noncomputable def diferencaMista {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (i k : Fin n) : ℝ :=
  lagrangiana φ (fixa (fixa x i true) k true) μ - lagrangiana φ (fixa (fixa x i true) k false) μ
    - lagrangiana φ (fixa (fixa x i false) k true) μ + lagrangiana φ (fixa (fixa x i false) k false) μ
```

**def** `Fronteira418.QWEN.HessianaNegativa`

> A Hessiana, escrita como a da extensão multilinear de `L` [KNOWN], restrita às variáveis que aparecem negadas.

```lean
noncomputable def HessianaNegativa {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ) :
    Matrix (Fin n) (Fin n) ℝ :=
  fun i k => if i = k then 0 else
    if apareceNegada φ i ∧ apareceNegada φ k then diferencaMista φ x μ i k else 0
```

**theorem** `Fronteira418.QWEN.a_diagonal_e_zero` (proof elided · prova elidida)

```lean
theorem a_diagonal_e_zero {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ) (i : Fin n) :
    HessianaNegativa φ x μ i i = 0 := …
```

**theorem** `Fronteira418.QWEN.diagonalNegativos_naoNegativa` (proof elided · prova elidida)

> A diagonal dos negativos é não negativa (é zero).

```lean
theorem diagonalNegativos_naoNegativa {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ) :
    ∀ i, 0 ≤ HessianaNegativa φ x μ i i := …
```

**theorem** `Fronteira418.QWEN.lagrangiana_em_zero` (proof elided · prova elidida)

```lean
theorem lagrangiana_em_zero {n : ℕ} (φ : Formula n) (x : Fin n → Bool) :
    lagrangiana φ x (fun _ => 0) = ∑ j, custoClausula φ j x := …
```

**theorem** `Fronteira418.QWEN.lagrangiana_le_comprimento` (proof elided · prova elidida)

```lean
theorem lagrangiana_le_comprimento {n : ℕ} (φ : Formula n) (x : Fin n → Bool) :
    lagrangiana φ x (fun _ => 0) ≤ φ.length := …
```

**def** `Fronteira418.QWEN.formulaDoPar`

> A cláusula `¬x₀ ∨ ¬x₁`.

```lean
def formulaDoPar : Formula 2 := [[⟨0, false⟩, ⟨1, false⟩]]
```

**theorem** `Fronteira418.QWEN.lagrangiana_do_par` (proof elided · prova elidida)

```lean
theorem lagrangiana_do_par (y : Fin 2 → Bool) :
    lagrangiana formulaDoPar y (fun _ => 0) = if y 0 = true ∧ y 1 = true then 1 else 0 := …
```

**theorem** `Fronteira418.QWEN.diferencaMista_do_par` (proof elided · prova elidida)

```lean
theorem diferencaMista_do_par (x : Fin 2 → Bool) :
    diferencaMista formulaDoPar x (fun _ => 0) 0 1 = 1 := …
```

**theorem** `Fronteira418.QWEN.diferencaMista_do_par'` (proof elided · prova elidida)

```lean
theorem diferencaMista_do_par' (x : Fin 2 → Bool) :
    diferencaMista formulaDoPar x (fun _ => 0) 1 0 = 1 := …
```

**theorem** `Fronteira418.QWEN.negadas_do_par` (proof elided · prova elidida)

```lean
theorem negadas_do_par : apareceNegada formulaDoPar 0 ∧ apareceNegada formulaDoPar 1 := …
```

**theorem** `Fronteira418.QWEN.hessiana_do_par_01` (proof elided · prova elidida)

```lean
theorem hessiana_do_par_01 (x : Fin 2 → Bool) : HessianaNegativa formulaDoPar x (fun _ => 0) 0 1 = 1 := …
```

**theorem** `Fronteira418.QWEN.hessiana_do_par_10` (proof elided · prova elidida)

```lean
theorem hessiana_do_par_10 (x : Fin 2 → Bool) : HessianaNegativa formulaDoPar x (fun _ => 0) 1 0 = 1 := …
```

**theorem** `Fronteira418.QWEN.hessiana_nao_e_semidefinida` (proof elided · prova elidida)

> Parede: a Hessiana nos negativos não é semidefinida positiva: a forma quadrática é negativa em algum vetor, e vale `−2` em `(1, −1)` (`hessiana_do_par_01`, `hessiana_do_par_10`).

```lean
theorem hessiana_nao_e_semidefinida :
    ∃ (x : Fin 2 → Bool) (v : Fin 2 → ℝ),
      ∑ i, ∑ k, v i * HessianaNegativa formulaDoPar x (fun _ => 0) i k * v k < 0 := …
```

### `TGLExt.Fronteira418.QWEN.ALagrangianaDaTGL` · v419 · 66 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/ALagrangianaDaTGL.lean)

> # A Lagrangiana da TGL para SAT, ligada à fórmula e à fita
>
> A Lagrangiana integrada no kernel:
>
> * as cláusulas são as de `φ` (`φ.get j`, `m = φ.length`), e assim todo enunciado sobre a Lagrangiana fala
>   de `decideSAT φ`;
> * os multiplicadores chamam-se `μ` (`λ` é palavra reservada do Lean 4);
> * `β_TGL` é o `betatgl` do acoplamento (`ConstantesTGL`).
>
> ## O que fica provado
>
> * `custoClausula φ j x ∈ {0, 1}`; `lagrangiana φ x μ = Σⱼ cⱼ(x)(1 + μⱼ cⱼ(x))`; `CondicoesKKT`.
> * ★ `teoremaDoGap c φ`: com Nome há par KKT de resíduo zero; sem Nome, para todo `x` e todo `μ ≥ 0`,
>   `β_TGL c ≤ L`. Mais forte: `o_gap_e_um` (sem Nome, `1 ≤ L`, para toda fórmula, uniforme). O gap não
>   é o problema: o problema é o mínimo em `x`.
> * `convergenciaDoDual c φ`: com Nome, para todo `k` há `(x, μ)` com
>   `L < β_TGL c + 1/(k+1)`. O enunciado é existencial e não conta iterações.
> * O dual `dual φ μ = min_x L(x, μ)`: `dual_com_nome` (com Nome, `dual = 0` para todo `μ ≥ 0`),
>   `dual_sem_nome` (sem Nome, `dual(t,…,t) ≥ 1 + t`), parede `sem_nome_o_dual_nao_tem_otimo` e
>   `com_nome_todo_multiplicador_e_otimo`: o dual não tem multiplicador ótimo que sirva de certificado;
>   ele só carrega o bit `dual(0) = 0`.
> * ★ `ponteComDecideSAT φ`: `dual φ 0 = 0 ↔ decideSAT φ = true`. Parede
>   `ponteComDecideSAT_enunciado_original_falha`: o enunciado «cota polinomial de `Σ μ` nos pares
>   KKT ↔ Nome» é falso em `[[x₀]]`, porque as condições KKT deixam livres os multiplicadores das cláusulas
>   satisfeitas (`kkt_no_nome`). Pelo mesmo motivo, `conjecturaCotaPolinomial_falsa`.
> * `eusounadaEresiduoZero φ`: `(∃ x μ, KKT ∧ L = 0) ↔ decideSAT φ = true`; `eusounada_ida`; parede
>   `eusounadaEresiduoZero_enunciado_original_falha` (para todo par KKT, `L = 0 ↔ Nome` é falso: `x = 0`,
>   `μ = 0` em `[[x₀]]`).
> * `atualiza_no_dominio`, `atualiza_parado_no_nome`: o passo do gradiente projetado fica em `μ ≥ 0` e
>   para no Nome.
> * ★★ `a_lagrangiana_na_fita_e_a_fronteira`: na fita, o bit «a Lagrangiana tem zero»
>   (`zeroDaLagrangiana`) é `decideSAT` (`zeroDaLagrangiana_eq_decideSAT`), então uma TM2 polinomial que o
>   escreva existe se e só se `AFronteira`.
>
> ## A Lagrangiana como escrita (definição)
>
> Leitura [ONTO]: Lagrangiana = processo de escrita; porque conjuga o verbo lendo o nome da palavra; a escrita
> em prazo polinomial na fita; não existe máquina sem leitor. A definição fica tipada e o que se constrói
> sobre ela:
>
> * `AEscrita`: o tipo das TM2 com relógio polinomial que, lendo só a fórmula, escrevem o bit «a Lagrangiana
>   tem zero». A definição existe (é um tipo); `a_escrita_e_a_fronteira`: ter um habitante ⇔ `AFronteira`.
> * ★ `a_escrita_com_o_leitor_e_polinomial`: com o leitor na fita (a palavra ao lado da fórmula), a escrita
>   `escritaComLeitor` é uma TM2 polinomial (a verificadora `SimTM2.verificacao_tm2_polinomial`).
> * ★ `o_leitor_existe`: para toda fórmula há um leitor que torna a escrita certa (`leitorClassico`, o Nome
>   quando há Nome).
> * ★★ `a_escrita_do_leitor_fecha`: se uma TM2 polinomial escreve, da …

**def** `Fronteira418.QWEN.termoAbstrato`

> O termo abstrato `v(1 + μ v)` de uma cláusula com violação `v`.

```lean
def termoAbstrato (v μ : ℝ) : ℝ := v * (1 + μ * v)
```

**theorem** `Fronteira418.QWEN.termoAbstrato_nonneg` (proof elided · prova elidida)

```lean
theorem termoAbstrato_nonneg {v μ : ℝ} (hv : v = 0 ∨ v = 1) (hμ : 0 ≤ μ) : 0 ≤ termoAbstrato v μ := …
```

**theorem** `Fronteira418.QWEN.termoAbstrato_eq_zero_iff` (proof elided · prova elidida)

```lean
theorem termoAbstrato_eq_zero_iff {v μ : ℝ} (hv : v = 0 ∨ v = 1) (hμ : 0 ≤ μ) :
    termoAbstrato v μ = 0 ↔ v = 0 := …
```

**theorem** `Fronteira418.QWEN.termoAbstrato_um` (proof elided · prova elidida)

```lean
theorem termoAbstrato_um (μ : ℝ) : termoAbstrato 1 μ = 1 + μ := …
```

**def** `Fronteira418.QWEN.violacao`

> A violação da cláusula em `x`: `1 − max dos literais`; 0 se satisfeita, 1 se violada.

```lean
noncomputable def violacao {n : ℕ} (C : Clause n) (x : Fin n → Bool) : ℝ := 1 - Clause.maxLiteral C x
```

**theorem** `Fronteira418.QWEN.violacao_eq_zero_iff` (proof elided · prova elidida)

```lean
theorem violacao_eq_zero_iff {n : ℕ} (C : Clause n) (x : Fin n → Bool) :
    violacao C x = 0 ↔ satisfeita C x = true := …
```

**theorem** `Fronteira418.QWEN.violacao_eq_one_iff` (proof elided · prova elidida)

```lean
theorem violacao_eq_one_iff {n : ℕ} (C : Clause n) (x : Fin n → Bool) :
    violacao C x = 1 ↔ satisfeita C x = false := …
```

**theorem** `Fronteira418.QWEN.violacao_mem` (proof elided · prova elidida)

```lean
theorem violacao_mem {n : ℕ} (C : Clause n) (x : Fin n → Bool) :
    violacao C x = 0 ∨ violacao C x = 1 := …
```

**def** `Fronteira418.QWEN.custoClausula`

> A violação da cláusula `j` de `φ` em `x`.

```lean
noncomputable def custoClausula {n : ℕ} (φ : Formula n) (j : Fin φ.length) (x : Fin n → Bool) : ℝ :=
  violacao (φ.get j) x
```

**theorem** `Fronteira418.QWEN.custoClausula_mem` (proof elided · prova elidida)

```lean
theorem custoClausula_mem {n : ℕ} (φ : Formula n) (j : Fin φ.length) (x : Fin n → Bool) :
    custoClausula φ j x = 0 ∨ custoClausula φ j x = 1 := …
```

**theorem** `Fronteira418.QWEN.custoClausula_naoNegativo` (proof elided · prova elidida)

```lean
theorem custoClausula_naoNegativo {n : ℕ} (φ : Formula n) (j : Fin φ.length) (x : Fin n → Bool) :
    0 ≤ custoClausula φ j x := …
```

**def** `Fronteira418.QWEN.termo`

> O termo da cláusula `j`: `cⱼ(x)(1 + μⱼ cⱼ(x))`.

```lean
noncomputable def termo {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (j : Fin φ.length) : ℝ :=
  termoAbstrato (custoClausula φ j x) (μ j)
```

**def** `Fronteira418.QWEN.lagrangiana`

> A Lagrangiana `L_f(x, μ) = Σⱼ cⱼ(x)(1 + μⱼ cⱼ(x))`.

```lean
noncomputable def lagrangiana {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ) : ℝ :=
  ∑ j, termo φ x μ j
```

**def** `Fronteira418.QWEN.dominioMultiplicadores`

> O domínio dos multiplicadores: `μ ≥ 0`.

```lean
def dominioMultiplicadores {n : ℕ} (φ : Formula n) : Set (Fin φ.length → ℝ) := {μ | ∀ j, 0 ≤ μ j}
```

**theorem** `Fronteira418.QWEN.mem_dominio` (proof elided · prova elidida)

```lean
theorem mem_dominio {n : ℕ} (φ : Formula n) (μ : Fin φ.length → ℝ) :
    μ ∈ dominioMultiplicadores φ ↔ ∀ j, 0 ≤ μ j := …
```

**structure** `Fronteira418.QWEN.CondicoesKKT`

> As condições KKT: complementaridade, viabilidade primal e dual.

```lean
structure CondicoesKKT {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ) : Prop where
  complementaridade : ∀ j, μ j * custoClausula φ j x = 0
  viabilidadePrimal : ∀ j, 0 ≤ custoClausula φ j x
  viabilidadeDual : ∀ j, 0 ≤ μ j
```

**theorem** `Fronteira418.QWEN.termo_nonneg` (proof elided · prova elidida)

```lean
theorem termo_nonneg {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (j : Fin φ.length) (hμ : 0 ≤ μ j) : 0 ≤ termo φ x μ j := …
```

**theorem** `Fronteira418.QWEN.lagrangiana_nonneg` (proof elided · prova elidida)

```lean
theorem lagrangiana_nonneg {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (hμ : ∀ j, 0 ≤ μ j) : 0 ≤ lagrangiana φ x μ := …
```

**theorem** `Fronteira418.QWEN.termo_le_lagrangiana` (proof elided · prova elidida)

```lean
theorem termo_le_lagrangiana {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (hμ : ∀ j, 0 ≤ μ j) (j : Fin φ.length) : termo φ x μ j ≤ lagrangiana φ x μ := …
```

**theorem** `Fronteira418.QWEN.lagrangiana_eq_zero_iff` (proof elided · prova elidida)

> O resíduo zero é o Nome na atribuição: `L = 0` se e só se `x` satisfaz toda cláusula.

```lean
theorem lagrangiana_eq_zero_iff {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (hμ : ∀ j, 0 ≤ μ j) : lagrangiana φ x μ = 0 ↔ ∀ C ∈ φ, satisfeita C x = true := …
```

**theorem** `Fronteira418.QWEN.um_le_lagrangiana` (proof elided · prova elidida)

> Uma cláusula violada põe a Lagrangiana em pelo menos `1`.

```lean
theorem um_le_lagrangiana {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (hμ : ∀ j, 0 ≤ μ j) (hC : ∃ C ∈ φ, satisfeita C x = false) : 1 ≤ lagrangiana φ x μ := …
```

**theorem** `Fronteira418.QWEN.kkt_zero` (proof elided · prova elidida)

> Com `μ = 0`, todo `x` cumpre as condições KKT.

```lean
theorem kkt_zero {n : ℕ} (φ : Formula n) (x : Fin n → Bool) : CondicoesKKT φ x (fun _ => 0) := …
```

**theorem** `Fronteira418.QWEN.kkt_no_nome` (proof elided · prova elidida)

> Parede: numa atribuição que satisfaz toda cláusula, TODO `μ ≥ 0` cumpre as condições KKT. As
> condições KKT não fixam os multiplicadores.

```lean
theorem kkt_no_nome {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (hx : ∀ C ∈ φ, satisfeita C x = true) (hμ : ∀ j, 0 ≤ μ j) : CondicoesKKT φ x μ := …
```

**theorem** `Fronteira418.QWEN.com_nome_ha_kkt_de_residuo_zero` (proof elided · prova elidida)

```lean
theorem com_nome_ha_kkt_de_residuo_zero {n : ℕ} (φ : Formula n) (h : decideSAT φ = true) :
    ∃ (x : Fin n → Bool) (μ : Fin φ.length → ℝ), CondicoesKKT φ x μ ∧ lagrangiana φ x μ = 0 := …
```

**theorem** `Fronteira418.QWEN.o_gap_e_um` (proof elided · prova elidida)

> Sem Nome, a Lagrangiana vale pelo menos `1` em todo `x` e todo `μ ≥ 0`: o gap é `1`, uniforme em
> toda fórmula.

```lean
theorem o_gap_e_um {n : ℕ} (φ : Formula n) (h : decideSAT φ = false) (x : Fin n → Bool)
    (μ : Fin φ.length → ℝ) (hμ : μ ∈ dominioMultiplicadores φ) : 1 ≤ lagrangiana φ x μ := …
```

**theorem** `Fronteira418.QWEN.teoremaDoGap` (proof elided · prova elidida)

> ★ O teorema do gap, com `β_TGL = betatgl` do acoplamento.

```lean
theorem teoremaDoGap (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) :
    (decideSAT φ = true → ∃ (x : Fin n → Bool) (μ : Fin φ.length → ℝ),
      CondicoesKKT φ x μ ∧ lagrangiana φ x μ = 0) ∧
    (decideSAT φ = false → ∀ (x : Fin n → Bool) (μ : Fin φ.length → ℝ),
      μ ∈ dominioMultiplicadores φ → β_TGL c ≤ lagrangiana φ x μ) := …
```

**def** `Fronteira418.QWEN.atualizaMultiplicadores`

> O passo do gradiente projetado: `μⱼ ← max(0, μⱼ + α cⱼ(x))`.

```lean
noncomputable def atualizaMultiplicadores {n : ℕ} (φ : Formula n) (α : ℝ) (x : Fin n → Bool)
    (μ : Fin φ.length → ℝ) : Fin φ.length → ℝ :=
  fun j => max 0 (μ j + α * custoClausula φ j x)
```

**theorem** `Fronteira418.QWEN.atualiza_no_dominio` (proof elided · prova elidida)

```lean
theorem atualiza_no_dominio {n : ℕ} (φ : Formula n) (α : ℝ) (x : Fin n → Bool) (μ : Fin φ.length → ℝ) :
    atualizaMultiplicadores φ α x μ ∈ dominioMultiplicadores φ := …
```

**theorem** `Fronteira418.QWEN.atualiza_parado_no_nome` (proof elided · prova elidida)

> No Nome o passo para: os multiplicadores não mudam.

```lean
theorem atualiza_parado_no_nome {n : ℕ} (φ : Formula n) (α : ℝ) (x : Fin n → Bool)
    (μ : Fin φ.length → ℝ) (hx : ∀ C ∈ φ, satisfeita C x = true) (hμ : ∀ j, 0 ≤ μ j) :
    atualizaMultiplicadores φ α x μ = μ := …
```

**theorem** `Fronteira418.QWEN.convergenciaDoDual` (proof elided · prova elidida)

> Com Nome, para todo `k` há `(x, μ)` com `L < β_TGL + 1/(k+1)`. É
> existencial: não conta iterações do passo.

```lean
theorem convergenciaDoDual (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (h_sat : decideSAT φ = true) :
    ∃ K : ℕ, ∀ k ≥ K, ∃ (x : Fin n → Bool) (μ : Fin φ.length → ℝ),
      lagrangiana φ x μ < β_TGL c + 1 / ((k : ℝ) + 1) := …
```

**def** `Fronteira418.QWEN.dual`

> A função dual: o mínimo da Lagrangiana sobre as `2ⁿ` atribuições.

```lean
noncomputable def dual {n : ℕ} (φ : Formula n) (μ : Fin φ.length → ℝ) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty fun x : Fin n → Bool => lagrangiana φ x μ
```

**theorem** `Fronteira418.QWEN.dual_le` (proof elided · prova elidida)

```lean
theorem dual_le {n : ℕ} (φ : Formula n) (μ : Fin φ.length → ℝ) (x : Fin n → Bool) :
    dual φ μ ≤ lagrangiana φ x μ := …
```

**theorem** `Fronteira418.QWEN.le_dual_iff` (proof elided · prova elidida)

```lean
theorem le_dual_iff {n : ℕ} (φ : Formula n) (μ : Fin φ.length → ℝ) (a : ℝ) :
    a ≤ dual φ μ ↔ ∀ x : Fin n → Bool, a ≤ lagrangiana φ x μ := …
```

**theorem** `Fronteira418.QWEN.dual_com_nome` (proof elided · prova elidida)

> Com Nome, o dual é zero em todo `μ ≥ 0`.

```lean
theorem dual_com_nome {n : ℕ} (φ : Formula n) (h : decideSAT φ = true) (μ : Fin φ.length → ℝ)
    (hμ : ∀ j, 0 ≤ μ j) : dual φ μ = 0 := …
```

**theorem** `Fronteira418.QWEN.dual_sem_nome` (proof elided · prova elidida)

> Sem Nome, o dual nos multiplicadores constantes `t ≥ 0` vale pelo menos `1 + t`.

```lean
theorem dual_sem_nome {n : ℕ} (φ : Formula n) (h : decideSAT φ = false) (t : ℝ) (ht : 0 ≤ t) :
    1 + t ≤ dual φ (fun _ => t) := …
```

**theorem** `Fronteira418.QWEN.sem_nome_o_dual_nao_tem_otimo` (proof elided · prova elidida)

> Parede: sem Nome, o dual não tem máximo em `μ ≥ 0` (cresce sem cota).

```lean
theorem sem_nome_o_dual_nao_tem_otimo {n : ℕ} (φ : Formula n) (h : decideSAT φ = false) :
    ¬ ∃ μ : Fin φ.length → ℝ, (∀ j, 0 ≤ μ j) ∧
      ∀ ν : Fin φ.length → ℝ, (∀ j, 0 ≤ ν j) → dual φ ν ≤ dual φ μ := …
```

**theorem** `Fronteira418.QWEN.com_nome_todo_multiplicador_e_otimo` (proof elided · prova elidida)

> Parede: com Nome, todo `μ ≥ 0` é ótimo no dual (o dual é constante zero).

```lean
theorem com_nome_todo_multiplicador_e_otimo {n : ℕ} (φ : Formula n) (h : decideSAT φ = true)
    (μ ν : Fin φ.length → ℝ) (hμ : ∀ j, 0 ≤ μ j) (hν : ∀ j, 0 ≤ ν j) : dual φ ν ≤ dual φ μ := …
```

**theorem** `Fronteira418.QWEN.ponteComDecideSAT` (proof elided · prova elidida)

> ★ A ponte: o zero do dual em `μ = 0` é o bit da fronteira.

```lean
theorem ponteComDecideSAT {n : ℕ} (φ : Formula n) : dual φ (fun _ => 0) = 0 ↔ decideSAT φ = true := …
```

**def** `Fronteira418.QWEN.formulaUnitaria`

> O exemplo mínimo: uma cláusula com um literal positivo, `[[x₀]]`.

```lean
def formulaUnitaria : Formula 1 := [[⟨0, true⟩]]
```

**theorem** `Fronteira418.QWEN.formulaUnitaria_satisfeita` (proof elided · prova elidida)

```lean
theorem formulaUnitaria_satisfeita : ∀ C ∈ formulaUnitaria, satisfeita C (fun _ => true) = true := …
```

**theorem** `Fronteira418.QWEN.formulaUnitaria_tem_nome` (proof elided · prova elidida)

```lean
theorem formulaUnitaria_tem_nome : decideSAT formulaUnitaria = true := …
```

**theorem** `Fronteira418.QWEN.ponteComDecideSAT_enunciado_original_falha` (proof elided · prova elidida)

> Parede: o enunciado original de `ponteComDecideSAT` é falso. Em `[[x₀]]` há Nome, mas a soma
> dos multiplicadores nos pares KKT não tem cota.

```lean
theorem ponteComDecideSAT_enunciado_original_falha :
    ¬ ((∃ poly : ℕ → ℕ, ∀ (x : Fin 1 → Bool) (μ : Fin formulaUnitaria.length → ℝ),
        CondicoesKKT formulaUnitaria x μ →
          (∑ j, μ j) ≤ ((poly (1 + formulaUnitaria.length) : ℕ) : ℝ)) ↔
      decideSAT formulaUnitaria = true) := …
```

**def** `Fronteira418.QWEN.ConjecturaCotaPolinomial`

> A conjectura da cota polinomial (de `ConstantesTGL`), com a condição de otimalidade escrita: as
> condições KKT.

```lean
def ConjecturaCotaPolinomial : Prop :=
  ∃ p : ℕ → ℕ, ∀ (n : ℕ) (φ : Formula n), decideSAT φ = true →
    ∀ (x : Fin n → Bool) (μ : Fin φ.length → ℝ), CondicoesKKT φ x μ →
      CotaIntegralDaRenuncia μ ≤ ((p (n + φ.length) : ℕ) : ℝ)
```

**theorem** `Fronteira418.QWEN.conjecturaCotaPolinomial_falsa` (proof elided · prova elidida)

> Parede: assim enunciada, a conjectura é falsa (as condições KKT não fixam `μ`).

```lean
theorem conjecturaCotaPolinomial_falsa : ¬ ConjecturaCotaPolinomial := …
```

**theorem** `Fronteira418.QWEN.eusounada_ida` (proof elided · prova elidida)

```lean
theorem eusounada_ida {n : ℕ} (φ : Formula n) (x : Fin n → Bool) (μ : Fin φ.length → ℝ)
    (hkkt : CondicoesKKT φ x μ) (h : lagrangiana φ x μ = 0) : decideSAT φ = true := …
```

**theorem** `Fronteira418.QWEN.eusounadaEresiduoZero` (proof elided · prova elidida)

> O resíduo zero num par KKT existe se e só se há Nome.

```lean
theorem eusounadaEresiduoZero {n : ℕ} (φ : Formula n) :
    (∃ (x : Fin n → Bool) (μ : Fin φ.length → ℝ), CondicoesKKT φ x μ ∧ lagrangiana φ x μ = 0) ↔
      decideSAT φ = true := …
```

**theorem** `Fronteira418.QWEN.eusounadaEresiduoZero_enunciado_original_falha` (proof elided · prova elidida)

> Parede: o enunciado original (para todo par KKT, `L = 0 ↔ Nome`) é falso.

```lean
theorem eusounadaEresiduoZero_enunciado_original_falha :
    ¬ ∀ (x : Fin 1 → Bool) (μ : Fin formulaUnitaria.length → ℝ),
      CondicoesKKT formulaUnitaria x μ →
        (lagrangiana formulaUnitaria x μ = 0 ↔ decideSAT formulaUnitaria = true) := …
```

**def** `Fronteira418.QWEN.violacaoNaFita`

> A violação de uma cláusula da fita nos bits `bs`.

```lean
noncomputable def violacaoNaFita (C : List (ℕ × Bool)) (bs : List Bool) : ℝ :=
  if (C.any fun p => (bs[p.1]? == some p.2)) = true then 0 else 1
```

**theorem** `Fronteira418.QWEN.violacaoNaFita_mem` (proof elided · prova elidida)

```lean
theorem violacaoNaFita_mem (C : List (ℕ × Bool)) (bs : List Bool) :
    violacaoNaFita C bs = 0 ∨ violacaoNaFita C bs = 1 := …
```

**theorem** `Fronteira418.QWEN.violacaoNaFita_eq_zero_iff` (proof elided · prova elidida)

```lean
theorem violacaoNaFita_eq_zero_iff (C : List (ℕ × Bool)) (bs : List Bool) :
    violacaoNaFita C bs = 0 ↔ (C.any fun p => (bs[p.1]? == some p.2)) = true := …
```

**def** `Fronteira418.QWEN.lagrangianaNaFita`

> A Lagrangiana da fórmula escrita na fita.

```lean
noncomputable def lagrangianaNaFita (f : List (List (ℕ × Bool))) (bs : List Bool)
    (μ : Fin f.length → ℝ) : ℝ :=
  ∑ j, termoAbstrato (violacaoNaFita (f.get j) bs) (μ j)
```

**theorem** `Fronteira418.QWEN.lagrangianaNaFita_eq_zero_iff` (proof elided · prova elidida)

```lean
theorem lagrangianaNaFita_eq_zero_iff (f : List (List (ℕ × Bool))) (bs : List Bool)
    (μ : Fin f.length → ℝ) (hμ : ∀ j, 0 ≤ μ j) :
    lagrangianaNaFita f bs μ = 0 ↔ verificaNaFita f bs = true := …
```

**def** `Fronteira418.QWEN.zeroDaLagrangiana`

> O bit que a fita deve escrever: a Lagrangiana da fórmula tem zero (com `μ = 0`).

```lean
noncomputable def zeroDaLagrangiana (f : List (List (ℕ × Bool))) : Bool :=
  decide (∃ bs : List Bool, lagrangianaNaFita f bs (fun _ => 0) = 0)
```

**theorem** `Fronteira418.QWEN.zeroDaLagrangiana_eq_decideSAT` (proof elided · prova elidida)

```lean
theorem zeroDaLagrangiana_eq_decideSAT :
    zeroDaLagrangiana = TGLExt.AFronteiraNaLinguaClassica.decideSAT := …
```

**theorem** `Fronteira418.QWEN.a_lagrangiana_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★★ A Lagrangiana na fita é a fronteira: uma TM2 polinomial que escreva o bit «a Lagrangiana tem zero»
> existe se e só se `AFronteira`.

```lean
theorem a_lagrangiana_na_fita_e_a_fronteira :
    Nonempty (Turing.TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula
      codificaSaida zeroDaLagrangiana) ↔ TGLExt.AFronteiraNaLinguaClassica.AFronteira := …
```

**def** `Fronteira418.QWEN.escritaComLeitor`

> A escrita com o leitor: lendo a fórmula e a palavra `bs`, o bit «a Lagrangiana zera em `bs`».

```lean
noncomputable def escritaComLeitor (p : List (List (ℕ × Bool)) × List Bool) : Bool :=
  decide (lagrangianaNaFita p.1 p.2 (fun _ => 0) = 0)
```

**theorem** `Fronteira418.QWEN.escritaComLeitor_eq` (proof elided · prova elidida)

```lean
theorem escritaComLeitor_eq : escritaComLeitor = fun p => verificaNaFita p.1 p.2 := …
```

**theorem** `Fronteira418.QWEN.a_escrita_com_o_leitor_e_polinomial` (proof elided · prova elidida)

> ★ Com o leitor na fita, a escrita da Lagrangiana é uma TM2 polinomial.

```lean
theorem a_escrita_com_o_leitor_e_polinomial :
    Nonempty (Turing.TM2ComputableInPolyTime codificaEntrada codificaSaida escritaComLeitor) := …
```

**def** `Fronteira418.QWEN.AEscrita`

> A Lagrangiana como escrita (definição): as TM2 com relógio polinomial que, lendo só a
> fórmula, escrevem o bit «a Lagrangiana tem zero».

```lean
noncomputable def AEscrita :=
  Turing.TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula codificaSaida
    zeroDaLagrangiana
```

**theorem** `Fronteira418.QWEN.a_escrita_e_a_fronteira` (proof elided · prova elidida)

> Um habitante de `AEscrita` existe se e só se `AFronteira`.

```lean
theorem a_escrita_e_a_fronteira : Nonempty AEscrita ↔ TGLExt.AFronteiraNaLinguaClassica.AFronteira := …
```

**theorem** `Fronteira418.QWEN.verifica_do_leitor_certo` (proof elided · prova elidida)

> Um leitor certo dá a escrita certa: se o leitor acha um Nome sempre que há Nome, a escrita com ele é
> `decideSAT`.

```lean
theorem verifica_do_leitor_certo (leitor : List (List (ℕ × Bool)) → List Bool)
    (certo : ∀ f, TGLExt.AFronteiraNaLinguaClassica.satisfazivel f → verificaNaFita f (leitor f) = true)
    (f : List (List (ℕ × Bool))) :
    verificaNaFita f (leitor f) = TGLExt.AFronteiraNaLinguaClassica.decideSAT f := …
```

**def** `Fronteira418.QWEN.leitorClassico`

> O leitor: o Nome quando há Nome, a palavra vazia quando não há.

```lean
noncomputable def leitorClassico (f : List (List (ℕ × Bool))) : List Bool :=
  if h : TGLExt.AFronteiraNaLinguaClassica.satisfazivel f then Classical.choose h else []
```

**theorem** `Fronteira418.QWEN.leitorClassico_certo` (proof elided · prova elidida)

```lean
theorem leitorClassico_certo (f : List (List (ℕ × Bool)))
    (h : TGLExt.AFronteiraNaLinguaClassica.satisfazivel f) : verificaNaFita f (leitorClassico f) = true := …
```

**theorem** `Fronteira418.QWEN.o_leitor_existe` (proof elided · prova elidida)

> ★ O leitor existe: para toda fórmula há uma palavra com a qual a escrita é a da Lagrangiana.

```lean
theorem o_leitor_existe (f : List (List (ℕ × Bool))) :
    ∃ bs : List Bool, escritaComLeitor (f, bs) = zeroDaLagrangiana f := …
```

**theorem** `Fronteira418.QWEN.a_escrita_do_leitor_fecha` (proof elided · prova elidida)

> ★★ A escrita do leitor fecha: uma TM2 polinomial que escreve, da fórmula, a fórmula com um leitor certo dá
> um habitante de `AEscrita`.

```lean
theorem a_escrita_do_leitor_fecha (leitor : List (List (ℕ × Bool)) → List Bool)
    (certo : ∀ f, TGLExt.AFronteiraNaLinguaClassica.satisfazivel f → verificaNaFita f (leitor f) = true)
    (M : Turing.TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula codificaEntrada
      (fun f => (f, leitor f))) :
    Nonempty AEscrita := …
```

**theorem** `Fronteira418.QWEN.o_que_falta_e_escrever_o_leitor` (proof elided · prova elidida)

> O que falta, em teorema: escrever o leitor da fórmula numa TM2 polinomial dá `AFronteira`.

```lean
theorem o_que_falta_e_escrever_o_leitor
    (M : Turing.TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula codificaEntrada
      (fun f => (f, leitorClassico f))) :
    TGLExt.AFronteiraNaLinguaClassica.AFronteira := …
```

