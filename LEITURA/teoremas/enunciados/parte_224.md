<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 224 of 224 · parte 224 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_223.md · next · seguinte: — · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.PonteDaContradicao` · v421 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PonteDaContradicao.lean)

> # A ponte entre uma leitura total da contradição e a fronteira
>
> `aceitaNoLaco` reconhece somente os BPHP canônicos. Este módulo não a apresenta
> como detector geral: define o contrato de um detector total de UNSAT e prova que
> esse contrato é equivalente a `AFronteira` pela negação booleana em TM2.
>
> A fuga local (`fugaLocal`: uma cláusula sempre satisfeita à frente) mostra que `aceitaNoLaco`
> não é esse detector (`aceitaNoLaco_nao_e_contradicao_total`): fora do aceite há fórmula
> satisfazível e fórmula insatisfazível. Nenhum detector total é construído; `AFronteira` segue
> [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.PonteDaContradicao.ContradicaoPolinomial`

> Um detector total e polinomial da contradição, não apenas nos BPHP canônicos.

```lean
def ContradicaoPolinomial : Prop :=
  ∃ C : FormulaCrua → Bool,
    (∀ f, C f = true ↔ ¬ satisfazivel f) ∧
      Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida C)
```

**theorem** `TGLExt.PonteDaContradicao.decideSAT_eq_not_do_predicado` (proof elided · prova elidida)

> A leitura da contradição, quando total e correta, é a negação do bit SAT.

```lean
theorem decideSAT_eq_not_do_predicado (C : FormulaCrua → Bool)
    (hC : ∀ f, C f = true ↔ ¬ satisfazivel f) (f : FormulaCrua) :
    decideSAT f = !(C f) := …
```

**theorem** `TGLExt.PonteDaContradicao.contradicaoPolinomial_e_fronteira` (proof elided · prova elidida)

> A fronteira equivale a um detector polinomial total da contradição.

```lean
theorem contradicaoPolinomial_e_fronteira :
    ContradicaoPolinomial ↔ AFronteira := …
```

**theorem** `TGLExt.PonteDaContradicao.aceite_implica_contradicao` (proof elided · prova elidida)

> O aceite de `aceitaNoLaco` implica que a fórmula não é satisfazível.

```lean
theorem aceite_implica_contradicao {f : FormulaCrua} (h : aceitaNoLaco f = true) :
    ¬ satisfazivel f := …
```

**def** `TGLExt.PonteDaContradicao.clausulaLocal`

> Uma cláusula com três literais, sempre satisfeita por conter os dois valores da variável 0.

```lean
def clausulaLocal : List (ℕ × Bool) := [(0, true), (0, false), (0, false)]
```

**def** `TGLExt.PonteDaContradicao.fugaLocal`

> Acrescenta a cláusula local sempre satisfeita no começo de uma fórmula crua.

```lean
def fugaLocal (f : FormulaCrua) : FormulaCrua := clausulaLocal :: f
```

**theorem** `TGLExt.PonteDaContradicao.aceitaNoLaco_fugaLocal` (proof elided · prova elidida)

> A fuga não pode ser aceita: sua primeira cláusula tem comprimento 3, enquanto toda cláusula
> canônica aceita pelo laço tem comprimento par.

```lean
theorem aceitaNoLaco_fugaLocal (k : ℕ) : aceitaNoLaco (fugaLocal (pomboCruo k)) ≠ true := …
```

**theorem** `TGLExt.PonteDaContradicao.aceitaNoLaco_vazio` (proof elided · prova elidida)

> A fórmula vazia não é aceita, pois toda fórmula canônica contém uma cláusula.

```lean
theorem aceitaNoLaco_vazio : aceitaNoLaco ([] : FormulaCrua) ≠ true := …
```

**theorem** `TGLExt.PonteDaContradicao.satisfazivel_vazio` (proof elided · prova elidida)

> A fórmula vazia é satisfazível.

```lean
theorem satisfazivel_vazio : satisfazivel ([] : FormulaCrua) := …
```

**theorem** `TGLExt.PonteDaContradicao.satcru_fugaLocal_iff` (proof elided · prova elidida)

> A fuga preserva exatamente `SATcru`: a nova cláusula sempre tem um literal satisfeito, e uma
> atribuição para a fuga também serve à fórmula original.

```lean
theorem satcru_fugaLocal_iff (f : FormulaCrua) : SATcru (fugaLocal f) ↔ SATcru f := …
```

**theorem** `TGLExt.PonteDaContradicao.satisfazivel_fugaLocal_iff` (proof elided · prova elidida)

> A fuga preserva exatamente a satisfatibilidade clássica.

```lean
theorem satisfazivel_fugaLocal_iff (f : FormulaCrua) :
    satisfazivel (fugaLocal f) ↔ satisfazivel f := …
```

**theorem** `TGLExt.PonteDaContradicao.decideSAT_fugaLocal` (proof elided · prova elidida)

> A fuga não altera o bit SAT clássico.

```lean
theorem decideSAT_fugaLocal (f : FormulaCrua) :
    decideSAT (fugaLocal f) = decideSAT f := …
```

**theorem** `TGLExt.PonteDaContradicao.decideSAT_fugaLocal_pomboCruo` (proof elided · prova elidida)

> Em particular, a fuga de qualquer BPHP canônico continua insatisfazível.

```lean
theorem decideSAT_fugaLocal_pomboCruo (k : ℕ) :
    decideSAT (fugaLocal (pomboCruo k)) = false := …
```

**theorem** `TGLExt.PonteDaContradicao.fora_do_aceite_ha_sat_e_unsat` (proof elided · prova elidida)

> Fora do aceite há tanto uma fórmula SAT quanto uma fórmula UNSAT.

```lean
theorem fora_do_aceite_ha_sat_e_unsat :
    ∃ f g : FormulaCrua,
      aceitaNoLaco f ≠ true ∧ aceitaNoLaco g ≠ true ∧ satisfazivel f ∧ ¬ satisfazivel g := …
```

**theorem** `TGLExt.PonteDaContradicao.aceitaNoLaco_nao_e_contradicao_total` (proof elided · prova elidida)

> Portanto `aceitaNoLaco` não é um detector total da contradição.

```lean
theorem aceitaNoLaco_nao_e_contradicao_total :
    ¬ (∀ f, aceitaNoLaco f = true ↔ ¬ satisfazivel f) := …
```

### `TGLExt.SeletorDaEscolha` · v421 · 35 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SeletorDaEscolha.lean)

> # A escolha entre o estado e o avanço na fita
>
> Uma passada reconhece os cinco contadores, a fórmula e os dois símbolos de status.
> `fica` copia o estado; `avanca` copia o avanço; `pronto` copia o prefixo do estado,
> descarta o status antigo e emite o novo.  A saída reversa é normalizada ao final.

**inductive** `TGLExt.SeletorDaEscolha.ModoCopia`

> Modo da cópia do prefixo: estado inteiro ou substituição de status.

```lean
inductive ModoCopia : Type
  | fica | pronto (r : Option Bool)
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.SeletorDaEscolha.SeletorLabel`

> Controle finito do seletor de estados.

```lean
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
```

**def** `TGLExt.SeletorDaEscolha.seletorProgram`

> Programa reverso do seletor, sem alterar o codec de estado.

```lean
def seletorProgram : Program Simbolo Simbolo where …
```

**def** `TGLExt.SeletorDaEscolha.seletorCfg`

> Configuração sem recursos auxiliares.

```lean
def seletorCfg (rotulo : SeletorLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg seletorProgram :=
  { initialCfg seletorProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_compor` (proof elided · prova elidida)

```lean
private theorem seletor_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_copiaContador_eval` (proof elided · prova elidida)

> Cópia de um contador antes da fase da fórmula.

```lean
private theorem seletor_copiaContador_eval (atual : Fin 6) (modo : ModoCopia)
    (n : ℕ) (rest saida : List Simbolo) (buffer : Option Simbolo) (h : atual ≠ 5) :
    (flip Option.bind (step seletorProgram))^[2 * n + 2]
      (some (seletorCfg (.copia atual modo) (codificaContadorPombo n ++ rest) saida buffer)) =
      some (seletorCfg (.copia (atual + 1) modo) rest
        ((codificaContadorPombo n).reverse ++ saida) (some Simbolo.sep)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_pulaContador_eval` (proof elided · prova elidida)

> Drenagem de um contador antes da fase da fórmula.

```lean
private theorem seletor_pulaContador_eval (atual : Fin 6) (n : ℕ)
    (rest saida : List Simbolo) (buffer : Option Simbolo) (h : atual ≠ 5) :
    (flip Option.bind (step seletorProgram))^[n + 1]
      (some (seletorCfg (.pula atual) (codificaContadorPombo n ++ rest) saida buffer)) =
      some (seletorCfg (.pula (atual + 1)) rest saida (some Simbolo.sep)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_copiaFormula_eval` (proof elided · prova elidida)

> Cópia do corpo da fórmula, de `fimF` e do `sep` seguinte.

```lean
private theorem seletor_copiaFormula_eval (xs rest : List Simbolo) (modo : ModoCopia)
    (saida : List Simbolo) (buffer : Option Simbolo) (hs : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step seletorProgram))^[2 * xs.length + 4]
      (some (seletorCfg (.copia 5 modo)
        (xs ++ Simbolo.fimF :: Simbolo.sep :: rest) saida buffer)) =
      some (seletorCfg
        (match modo with
          | .fica => .copiaStatusFica 0
          | .pronto r => .pulaStatusPronto r 0)
        rest (Simbolo.sep :: Simbolo.fimF :: xs.reverse ++ saida) (some Simbolo.sep)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_pulaFormula_eval` (proof elided · prova elidida)

> Drenagem do corpo da fórmula, de `fimF` e do `sep` seguinte.

```lean
private theorem seletor_pulaFormula_eval (xs rest saida : List Simbolo)
    (buffer : Option Simbolo) (hs : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step seletorProgram))^[xs.length + 2]
      (some (seletorCfg (.pula 5) (xs ++ Simbolo.fimF :: Simbolo.sep :: rest) saida buffer)) =
      some (seletorCfg (.pulaStatusAvanca 0) rest saida (some Simbolo.sep)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.fimF_fora_clausula` (proof elided · prova elidida)

> O corpo de uma cláusula não contém `fimF`.

```lean
private theorem fimF_fora_clausula (C : List (ℕ × Bool)) :
    Simbolo.fimF ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.SeletorDaEscolha.fimF_fora_formula` (proof elided · prova elidida)

> O corpo de uma fórmula não contém `fimF`.

```lean
private theorem fimF_fora_formula (f : FormulaCrua) :
    Simbolo.fimF ∉ f.flatMap codificaClausula := …
```

**theorem** `TGLExt.SeletorDaEscolha.codificaSoFormula_corpo` (proof elided · prova elidida)

> Decomposição da fita de fórmula em corpo, `fimF` e `sep`.

```lean
private theorem codificaSoFormula_corpo (f : FormulaCrua) :
    codificaSoFormula f = f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep] := …
```

**def** `TGLExt.SeletorDaEscolha.prefixoEstado`

> Prefixo do estado antes dos dois símbolos de status.

```lean
private def prefixoEstado (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo s.global ++ codificaContadorPombo s.k ++ codificaContadorPombo s.q ++
    codificaContadorPombo s.p ++ codificaContadorPombo s.i ++ codificaSoFormula s.resto
```

**def** `TGLExt.SeletorDaEscolha.copiaPrefixoSteps`

> Relógio da cópia do prefixo, na ordem das fases compostas.

```lean
private def copiaPrefixoSteps (s : EstadoPomboSerial) : ℕ :=
  (2 * (s.resto.flatMap codificaClausula).length + 4) +
    (2 * s.i + 2 + (2 * s.p + 2 + (2 * s.q + 2 + (2 * s.k + 2 + (2 * s.global + 2)))))
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_copiaPrefixo_eval` (proof elided · prova elidida)

> Cópia do prefixo até o início do status antigo.

```lean
private theorem seletor_copiaPrefixo_eval (s : EstadoPomboSerial) (modo : ModoCopia)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[copiaPrefixoSteps s]
      (some (seletorCfg (.copia 0 modo) (codificaPomboSerial s ++ rest) saida buffer)) =
      some (seletorCfg
        (match modo with
          | .fica => .copiaStatusFica 0
          | .pronto r => .pulaStatusPronto r 0)
        (codificaStatusPombo s.status ++ rest)
        ((prefixoEstado s).reverse ++ saida) (some Simbolo.sep)) := …
```

**def** `TGLExt.SeletorDaEscolha.pulaPrefixoSteps`

> Relógio da drenagem do prefixo.

```lean
private def pulaPrefixoSteps (s : EstadoPomboSerial) : ℕ :=
  ((s.resto.flatMap codificaClausula).length + 2) +
    (s.i + 1 + (s.p + 1 + (s.q + 1 + (s.k + 1 + (s.global + 1)))))
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_pulaPrefixo_eval` (proof elided · prova elidida)

> Drenagem do estado atual até o avanço, sem emitir o prefixo.

```lean
private theorem seletor_pulaPrefixo_eval (s : EstadoPomboSerial)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[pulaPrefixoSteps s]
      (some (seletorCfg (.pula 0) (codificaPomboSerial s ++ rest) saida buffer)) =
      some (seletorCfg (.pulaStatusAvanca 0) (codificaStatusPombo s.status ++ rest)
        saida (some Simbolo.sep)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_drena_eval` (proof elided · prova elidida)

> Drenagem do avanço quando o estado atual foi copiado.

```lean
private theorem seletor_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[entrada.length + 1]
      (some (seletorCfg .drena entrada saida buffer)) =
      some (seletorCfg .fim [] saida none) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_copiaA_eval` (proof elided · prova elidida)

> Cópia reversa do avanço.

```lean
private theorem seletor_copiaA_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2 * entrada.length + 1]
      (some (seletorCfg .copiaA entrada saida buffer)) =
      some (seletorCfg .fim [] (entrada.reverse ++ saida) none) := …
```

**def** `TGLExt.SeletorDaEscolha.statusFst`

> Primeiro símbolo de um status codificado.

```lean
private def statusFst : StatusPomboSerial → Simbolo
  | .andando => .um
  | .pronto none => .um
  | .pronto (some _) => .zero
```

**def** `TGLExt.SeletorDaEscolha.statusSnd`

> Segundo símbolo de um status codificado.

```lean
private def statusSnd : StatusPomboSerial → Simbolo
  | .andando => .um
  | .pronto none => .zero
  | .pronto (some false) => .litF
  | .pronto (some true) => .litT
```

**theorem** `TGLExt.SeletorDaEscolha.status_como_par` (proof elided · prova elidida)

> Todo status codificado tem exatamente seus dois símbolos projetados.

```lean
private theorem status_como_par (st : StatusPomboSerial) :
    codificaStatusPombo st = [statusFst st, statusSnd st] := …
```

**def** `TGLExt.SeletorDaEscolha.simboloPronto`

> O símbolo inicial de um veredito `pronto`.

```lean
private def simboloPronto : Option Bool → Simbolo
  | none => .zero
  | some false => .litF
  | some true => .litT
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_copiaStatus_eval` (proof elided · prova elidida)

> Cópia dos dois símbolos de status no caso `fica`.

```lean
private theorem seletor_copiaStatus_eval (a b : Simbolo) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[4]
      (some (seletorCfg (.copiaStatusFica 0) (a :: b :: rest) saida buffer)) =
      some (seletorCfg .drena rest (b :: a :: saida) (some b)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_pulaStatusAvanca_eval` (proof elided · prova elidida)

> Drenagem dos dois símbolos de status no caso `avanca`.

```lean
private theorem seletor_pulaStatusAvanca_eval (a b : Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2]
      (some (seletorCfg (.pulaStatusAvanca 0) (a :: b :: rest) saida buffer)) =
      some (seletorCfg .copiaA rest saida (some b)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_pulaStatusPronto_eval` (proof elided · prova elidida)

> Drenagem do status antigo no caso `pronto`.

```lean
private theorem seletor_pulaStatusPronto_eval (r : Option Bool) (a b : Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2]
      (some (seletorCfg (.pulaStatusPronto r 0) (a :: b :: rest) saida buffer)) =
      some (seletorCfg (.novoZero r) rest saida (some b)) := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletor_novoStatus_eval` (proof elided · prova elidida)

> Emissão dos dois novos símbolos na ordem que produz o reverso correto.

```lean
private theorem seletor_novoStatus_eval (r : Option Bool) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step seletorProgram))^[2]
      (some (seletorCfg (.novoZero r) rest saida buffer)) =
      some (seletorCfg .drena rest
        ((codificaStatusPombo (.pronto r)).reverse ++ saida) buffer) := …
```

**def** `TGLExt.SeletorDaEscolha.seletorSteps`

> Relógio exato do seletor reverso.

```lean
def seletorSteps (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) : ℕ :=
  match x.1 with
  | .fica => copiaPrefixoSteps x.2.1 + (codificaPomboSerial x.2.2).length + 7
  | .avanca => pulaPrefixoSteps x.2.1 + 2 * (codificaPomboSerial x.2.2).length + 5
  | .pronto _ => copiaPrefixoSteps x.2.1 + (codificaPomboSerial x.2.2).length + 7
```

**def** `TGLExt.SeletorDaEscolha.seletorReversa_run`

> Execução do seletor em toda entrada tipada.

```lean
def seletorReversa_run (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) :
    EvalsToInTime (step seletorProgram)
      (initialCfg seletorProgram (codificaEscolha x))
      (some (haltCfg seletorProgram (codificaPomboSerial (escolhe x)).reverse))
      (seletorSteps x) := …
```

**theorem** `TGLExt.SeletorDaEscolha.copiaPrefixoSteps_eq` (proof elided · prova elidida)

> A cópia do prefixo custa duas vezes seu comprimento.

```lean
private theorem copiaPrefixoSteps_eq (s : EstadoPomboSerial) :
    copiaPrefixoSteps s = 2 * (prefixoEstado s).length := …
```

**theorem** `TGLExt.SeletorDaEscolha.pulaPrefixoSteps_eq` (proof elided · prova elidida)

> A drenagem do prefixo custa seu comprimento.

```lean
private theorem pulaPrefixoSteps_eq (s : EstadoPomboSerial) :
    pulaPrefixoSteps s = (prefixoEstado s).length := …
```

**theorem** `TGLExt.SeletorDaEscolha.codificaVeredito_length` (proof elided · prova elidida)

> Todo veredito ocupa exatamente um símbolo.

```lean
private theorem codificaVeredito_length (v : VereditoPombo) :
    (codificaVeredito v).length = 1 := …
```

**theorem** `TGLExt.SeletorDaEscolha.seletorSteps_le` (proof elided · prova elidida)

> Cota linear uniforme do seletor.

```lean
theorem seletorSteps_le (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) :
    seletorSteps x ≤ 2 * (codificaEscolha x).length + 1 := …
```

**def** `TGLExt.SeletorDaEscolha.seletorReversa_computaEmTempoPolinomial`

> Seletor polinomial antes da reversão.

```lean
noncomputable def seletorReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEscolha id
      (fun x => (codificaPomboSerial (escolhe x)).reverse) := …
```

**def** `TGLExt.SeletorDaEscolha.escolhe_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaEscolha x` a `codificaPomboSerial (escolhe x)`.

```lean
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
```

### `TGLExt.SinalFimPombos` · v421 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SinalFimPombos.lean)

> # O sinal do fim dos pombos na fita
>
> A subtração comum calcula `q - 1`.  Um estado auxiliar tem esse valor como
> `global`, preserva `k`, zera os outros contadores e usa fórmula vazia e status
> `andando`; sua disponibilidade é exatamente `2^k ≤ q - 1`.

**def** `TGLExt.SinalFimPombos.estadoAuxiliar`

> Estado usado apenas para avaliar a disponibilidade `2^k ≤ q-1`.

```lean
def estadoAuxiliar (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.q - 1, s.k, 0, 0, 0, [], .andando⟩
```

**def** `TGLExt.SinalFimPombos.palavraFixaAuxiliar`

> Três contadores nulos, fórmula vazia e status `andando`.

```lean
def palavraFixaAuxiliar : List Simbolo :=
  [Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.fimF, Simbolo.sep,
    Simbolo.um, Simbolo.um]
```

**def** `TGLExt.SinalFimPombos.entradaQMenosUm`

> Entrada da subtração com `m=1` e `n=q`.

```lean
def entradaQMenosUm (s : EstadoPomboSerial) : List Simbolo :=
  ([Simbolo.tick] ++ [Simbolo.sep]) ++ projetaContadorPombo 2 s
```

**theorem** `TGLExt.SinalFimPombos.subtraiUnaria_qMenosUm` (proof elided · prova elidida)

> A subtração deste sinal produz `q-1`.

```lean
theorem subtraiUnaria_qMenosUm (s : EstadoPomboSerial) :
    subtraiUnaria (entradaQMenosUm s) =
      List.replicate (s.q - 1) Simbolo.tick := …
```

**def** `TGLExt.SinalFimPombos.fitaEstadoAuxiliar`

> Fita do estado auxiliar: dois contadores variáveis e a palavra fixa restante.

```lean
def fitaEstadoAuxiliar (s : EstadoPomboSerial) : List Simbolo :=
  ((subtraiUnaria (entradaQMenosUm s) ++ [Simbolo.sep]) ++
    (projetaContadorPombo 1 s ++ [Simbolo.sep])) ++ palavraFixaAuxiliar
```

**theorem** `TGLExt.SinalFimPombos.fita_estadoAuxiliar` (proof elided · prova elidida)

> A montagem materializa exatamente o codec do estado auxiliar.

```lean
theorem fita_estadoAuxiliar (s : EstadoPomboSerial) :
    fitaEstadoAuxiliar s = codificaPomboSerial (estadoAuxiliar s) := …
```

**theorem** `TGLExt.SinalFimPombos.disponibilidade_estadoAuxiliar` (proof elided · prova elidida)

> A disponibilidade do estado auxiliar é o sinal de `2^k ≤ q-1`.

```lean
theorem disponibilidade_estadoAuxiliar (s : EstadoPomboSerial) :
    disponibilidadePombo (estadoAuxiliar s) =
      [sinal (decide (2 ^ s.k ≤ s.q - 1))] := …
```

**def** `TGLExt.SinalFimPombos.fitaEstadoAuxiliar_computaEmTempoPolinomial`

> Montagem polinomial da fita auxiliar sobre a mesma fita do estado original.

```lean
noncomputable def fitaEstadoAuxiliar_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id fitaEstadoAuxiliar := …
```

**def** `TGLExt.SinalFimPombos.estadoAuxiliar_computaEmTempoPolinomial`

> A mesma máquina, retipada pela igualdade comprovada do codec do estado auxiliar.

```lean
noncomputable def estadoAuxiliar_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial estadoAuxiliar := by
  let M := fitaEstadoAuxiliar_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  rw [fita_estadoAuxiliar] at h
  exact h
```

**def** `TGLExt.SinalFimPombos.sinalFimPombos_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaPomboSerial s` ao sinal de `2 ^ s.k ≤ s.q - 1`: a
> disponibilidade do estado auxiliar.

```lean
noncomputable def sinalFimPombos_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    estadoAuxiliar_computaEmTempoPolinomial disponibilidadePombo_computaEmTempoPolinomial
  let C := Classical.choice C0
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    exact disponibilidade_estadoAuxiliar s)
```

### `TGLExt.SinalSemOrcamento` · v421 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SinalSemOrcamento.lean)

> # O sinal da falta de orçamento na fita
>
> A entrada da subtração comum é `global, sep, 1 + 2k`.  Logo a saída tem um tick
> exatamente quando `global < 1 + 2k`; o detector de não vacuidade produz o sinal.

**def** `TGLExt.SinalSemOrcamento.duplicaTickBody`

> Corpo local que duplica cada tick do contador `k`.

```lean
def duplicaTickBody : LoopBody Simbolo Simbolo where
  emit _ := [Simbolo.tick, Simbolo.tick]
  cost _ := 2
  emit_length_le_cost _ := Nat.le_refl _
```

**def** `TGLExt.SinalSemOrcamento.duplicaTicks`

> Duplicação de uma palavra qualquer, usada apenas sobre a projeção unária.

```lean
def duplicaTicks (w : List Simbolo) : List Simbolo := w.flatMap duplicaTickBody.emit
```

**theorem** `TGLExt.SinalSemOrcamento.flatMap_duplica` (proof elided · prova elidida)

> Duas marcas por símbolo são `2·|w|` marcas.

```lean
private theorem flatMap_duplica (w : List Simbolo) :
    w.flatMap duplicaTickBody.emit = List.replicate (2 * w.length) Simbolo.tick := …
```

**theorem** `TGLExt.SinalSemOrcamento.duplicaTicks_replicate` (proof elided · prova elidida)

> Cada tick de `k` vira dois ticks, na ordem material da fita.

```lean
theorem duplicaTicks_replicate (n : ℕ) :
    duplicaTicks (List.replicate n Simbolo.tick) = List.replicate (2 * n) Simbolo.tick := …
```

**def** `TGLExt.SinalSemOrcamento.entradaSemOrcamento`

> Entrada da subtração: primeiro `global`, depois `1 + 2k`.

```lean
def entradaSemOrcamento (s : EstadoPomboSerial) : List Simbolo :=
  (projetaContadorPombo 0 s ++ [Simbolo.sep]) ++
    ([Simbolo.tick] ++ duplicaTicks (projetaContadorPombo 1 s))
```

**theorem** `TGLExt.SinalSemOrcamento.entradaSemOrcamento_canonica` (proof elided · prova elidida)

> A montagem é exatamente o par unário canônico exigido pela subtração.

```lean
theorem entradaSemOrcamento_canonica (s : EstadoPomboSerial) :
    entradaSemOrcamento s = List.replicate s.global Simbolo.tick ++ [Simbolo.sep] ++
      List.replicate (custoCelulaPomboGlobal s.k) Simbolo.tick := …
```

**theorem** `TGLExt.SinalSemOrcamento.subtraiUnaria_entradaSemOrcamento` (proof elided · prova elidida)

> A subtração deste sinal é `(1 + 2k) - global`.

```lean
theorem subtraiUnaria_entradaSemOrcamento (s : EstadoPomboSerial) :
    subtraiUnaria (entradaSemOrcamento s) =
      List.replicate (custoCelulaPomboGlobal s.k - s.global) Simbolo.tick := …
```

**theorem** `TGLExt.SinalSemOrcamento.detectorSemOrcamento_replicate` (proof elided · prova elidida)

> A não vacuidade da diferença é exatamente a falta de orçamento.

```lean
theorem detectorSemOrcamento_replicate (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => true) Simbolo.zero
      (List.replicate (custoCelulaPomboGlobal s.k - s.global) Simbolo.tick) =
      [sinal (decide (s.global < custoCelulaPomboGlobal s.k))] := …
```

**def** `TGLExt.SinalSemOrcamento.entradaSemOrcamento_computaEmTempoPolinomial`

> A montagem da entrada é polinomial e usa somente a mesma fita de estado.

```lean
noncomputable def entradaSemOrcamento_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id entradaSemOrcamento := …
```

**def** `TGLExt.SinalSemOrcamento.sinalSemOrcamento_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaPomboSerial s` ao sinal de
> `s.global < custoCelulaPomboGlobal s.k`: a subtração unária seguida do detector de não vacuidade.

```lean
noncomputable def sinalSemOrcamento_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaSemOrcamento_computaEmTempoPolinomial subtraiUnaria_computaEmTempoPolinomial
  let C1 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (Classical.choice C0)
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => true) Simbolo.zero)
  let C := Classical.choice C1
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    rw [subtraiUnaria_entradaSemOrcamento]
    exact detectorSemOrcamento_replicate s)
```

### `TGLExt.SubtracaoUnaria` · v421 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SubtracaoUnaria.lean)

> # Subtração unária comum
>
> Antes de `sep`, ticks são acumulados em `work₁`; depois dele, cada tick consome
> um tick guardado, ou é emitido quando o trabalho já está vazio.  Símbolos não
> pertencentes aos blocos unários são ignorados, tornando a função total.

**def** `TGLExt.SubtracaoUnaria.subtraiDepois`

> Fase posterior ao separador, com trabalho e saída explícitos.

```lean
def subtraiDepois (trabalho saida : List Simbolo) : List Simbolo → List Simbolo
  | [] => saida
  | a :: rest =>
      if a = Simbolo.tick then
        match trabalho with
        | [] => subtraiDepois [] (Simbolo.tick :: saida) rest
        | _ :: trabalho => subtraiDepois trabalho saida rest
      else subtraiDepois trabalho saida rest
```

**def** `TGLExt.SubtracaoUnaria.subtraiAntes`

> Fase anterior ao separador: ticks são guardados; os demais símbolos, exceto
> `sep`, são ignorados.

```lean
def subtraiAntes (trabalho saida : List Simbolo) : List Simbolo → List Simbolo
  | [] => saida
  | a :: rest =>
      if a = Simbolo.sep then subtraiDepois trabalho saida rest
      else if a = Simbolo.tick then subtraiAntes (Simbolo.tick :: trabalho) saida rest
      else subtraiAntes trabalho saida rest
```

**def** `TGLExt.SubtracaoUnaria.subtraiUnaria`

> Função total exposta pela máquina comum.

```lean
def subtraiUnaria (entrada : List Simbolo) : List Simbolo :=
  subtraiAntes [] [] entrada
```

**inductive** `TGLExt.SubtracaoUnaria.SubtraiLabel`

> Controle finito da subtração.

```lean
inductive SubtraiLabel : Type
  | antes | guarda | depois | consome | emiteTick | limpa | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.SubtracaoUnaria.subtraiProgram`

> A saída nasce diretamente em sua forma final: todos os seus dados são ticks.

```lean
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
```

**def** `TGLExt.SubtracaoUnaria.subtraiCfg`

> Configuração com uma única fita auxiliar.

```lean
def subtraiCfg (rotulo : SubtraiLabel) (entrada saida trabalho : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg subtraiProgram :=
  { initialCfg subtraiProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida
    work₁ := trabalho }
```

**theorem** `TGLExt.SubtracaoUnaria.subtrai_compor` (proof elided · prova elidida)

```lean
private theorem subtrai_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.SubtracaoUnaria.subtrai_limpa_eval` (proof elided · prova elidida)

> Limpeza do trabalho antes de `halt`.

```lean
private theorem subtrai_limpa_eval (trabalho saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[trabalho.length + 1]
      (some (subtraiCfg .limpa [] saida trabalho buffer)) =
      some (subtraiCfg .fim [] saida [] none) := …
```

**theorem** `TGLExt.SubtracaoUnaria.subtrai_limpa_halt_eval` (proof elided · prova elidida)

> Limpeza e parada em um único bloco de `|trabalho|+2` passos.

```lean
private theorem subtrai_limpa_halt_eval (trabalho saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[trabalho.length + 2]
      (some (subtraiCfg .limpa [] saida trabalho buffer)) =
      some (haltCfg subtraiProgram saida) := …
```

**def** `TGLExt.SubtracaoUnaria.depoisSteps`

> Passos exatos da fase posterior.

```lean
def depoisSteps (trabalho : List Simbolo) : List Simbolo → ℕ
  | [] => trabalho.length + 3
  | a :: rest =>
      if a = Simbolo.tick then
        match trabalho with
        | [] => depoisSteps [] rest + 3
        | _ :: trabalho => depoisSteps trabalho rest + 2
      else depoisSteps trabalho rest + 1
```

**theorem** `TGLExt.SubtracaoUnaria.subtraiDepois_eval` (proof elided · prova elidida)

> Execução da fase posterior em qualquer palavra.

```lean
private theorem subtraiDepois_eval (trabalho entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[depoisSteps trabalho entrada]
      (some (subtraiCfg .depois entrada saida trabalho buffer)) =
      some (haltCfg subtraiProgram (subtraiDepois trabalho saida entrada)) := …
```

**def** `TGLExt.SubtracaoUnaria.antesSteps`

> Passos exatos da fase anterior.

```lean
def antesSteps (trabalho : List Simbolo) : List Simbolo → ℕ
  | [] => trabalho.length + 3
  | a :: rest =>
      if a = Simbolo.sep then depoisSteps trabalho rest + 1
      else if a = Simbolo.tick then antesSteps (Simbolo.tick :: trabalho) rest + 2
      else antesSteps trabalho rest + 1
```

**theorem** `TGLExt.SubtracaoUnaria.subtraiAntes_eval` (proof elided · prova elidida)

> Execução da fase anterior em qualquer palavra.

```lean
private theorem subtraiAntes_eval (trabalho entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step subtraiProgram))^[antesSteps trabalho entrada]
      (some (subtraiCfg .antes entrada saida trabalho buffer)) =
      some (haltCfg subtraiProgram (subtraiAntes trabalho saida entrada)) := …
```

**def** `TGLExt.SubtracaoUnaria.subtraiUnariaSteps`

> Relógio da função total, com trabalho inicial vazio.

```lean
def subtraiUnariaSteps (entrada : List Simbolo) : ℕ := antesSteps [] entrada
```

**def** `TGLExt.SubtracaoUnaria.subtraiUnaria_run`

> Execução completa com entrada, trabalho e buffer limpos na parada.

```lean
def subtraiUnaria_run (entrada : List Simbolo) :
    EvalsToInTime (step subtraiProgram)
      (initialCfg subtraiProgram entrada)
      (some (haltCfg subtraiProgram (subtraiUnaria entrada)))
      (subtraiUnariaSteps entrada) := by
  exact ⟨⟨subtraiUnariaSteps entrada, subtraiAntes_eval [] entrada [] none⟩, le_rfl⟩
```

**theorem** `TGLExt.SubtracaoUnaria.depoisSteps_le` (proof elided · prova elidida)

> Cota linear da fase posterior.

```lean
theorem depoisSteps_le (trabalho entrada : List Simbolo) :
    depoisSteps trabalho entrada ≤ 3 * entrada.length + trabalho.length + 3 := …
```

**theorem** `TGLExt.SubtracaoUnaria.antesSteps_le` (proof elided · prova elidida)

> Cota linear da fase anterior, cobrindo também o crescimento do trabalho.

```lean
theorem antesSteps_le (trabalho entrada : List Simbolo) :
    antesSteps trabalho entrada ≤ 3 * entrada.length + trabalho.length + 3 := …
```

**theorem** `TGLExt.SubtracaoUnaria.subtraiUnariaSteps_le` (proof elided · prova elidida)

> Cota pública `3N+3`.

```lean
theorem subtraiUnariaSteps_le (entrada : List Simbolo) :
    subtraiUnariaSteps entrada ≤ 3 * entrada.length + 3 := …
```

**theorem** `TGLExt.SubtracaoUnaria.replicate_tick_add_one` (proof elided · prova elidida)

> Uma repetição seguida de um tick adicional é a repetição sucessora.

```lean
private theorem replicate_tick_add_one (n : ℕ) (rest : List Simbolo) :
    List.replicate n Simbolo.tick ++ Simbolo.tick :: rest =
      List.replicate (n + 1) Simbolo.tick ++ rest := …
```

**theorem** `TGLExt.SubtracaoUnaria.subtraiDepois_replicate` (proof elided · prova elidida)

> A fase posterior sobre blocos canônicos produz `n-m` ticks.

```lean
theorem subtraiDepois_replicate (m n : ℕ) (saida : List Simbolo) :
    subtraiDepois (List.replicate m Simbolo.tick) saida
      (List.replicate n Simbolo.tick) =
      List.replicate (n - m) Simbolo.tick ++ saida := …
```

**theorem** `TGLExt.SubtracaoUnaria.subtraiAntes_replicate` (proof elided · prova elidida)

> A fase anterior carrega exatamente os `m` ticks antes de chamar a segunda.

```lean
theorem subtraiAntes_replicate (m n : ℕ) (trabalho saida : List Simbolo) :
    subtraiAntes trabalho saida
      (List.replicate m Simbolo.tick ++ Simbolo.sep :: List.replicate n Simbolo.tick) =
      subtraiDepois (List.replicate m Simbolo.tick ++ trabalho) saida
        (List.replicate n Simbolo.tick) := …
```

**theorem** `TGLExt.SubtracaoUnaria.subtraiUnaria_canonica` (proof elided · prova elidida)

> Especificação canônica exata: `tick^m,sep,tick^n ↦ tick^(n-m)`.

```lean
theorem subtraiUnaria_canonica (m n : ℕ) :
    subtraiUnaria (List.replicate m Simbolo.tick ++ [Simbolo.sep] ++
      List.replicate n Simbolo.tick) =
      List.replicate (n - m) Simbolo.tick := …
```

**def** `TGLExt.SubtracaoUnaria.subtraiUnaria_computaEmTempoPolinomial`

> Máquina comum de subtração unária, com relógio polinomial `3N+3`.

```lean
noncomputable def subtraiUnaria_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id subtraiUnaria := …
```

### `TGLExt.TM2IgualdadeListas` · v421 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2IgualdadeListas.lean)

> # Igualdade de duas listas numa TM2 concreta
>
> As duas listas são intercaladas posição a posição. `none` no lado excedente marca
> uma diferença de comprimento. A máquina percorre todos os pares, recorda apenas se
> já encontrou diferença e responde depois de consumir toda a entrada.

**def** `TGLExt.TM2IgualdadeListas.emparelha`

> Intercala duas listas, preservando explicitamente o excesso de qualquer lado.

```lean
def emparelha {Γ : Type} : List Γ → List Γ → List (Option Γ × Option Γ)
  | [], [] => []
  | a :: as, b :: bs => (some a, some b) :: emparelha as bs
  | a :: as, [] => (some a, none) :: emparelha as []
  | [], b :: bs => (none, some b) :: emparelha [] bs
```

**def** `TGLExt.TM2IgualdadeListas.compativel`

> Um par é compatível quando ambos os lados têm o mesmo símbolo, ou ambos terminaram.

```lean
def compativel {Γ : Type} [DecidableEq Γ] : Option Γ × Option Γ → Bool
  | (some a, some b) => decide (a = b)
  | (none, none) => true
  | _ => false
```

**def** `TGLExt.TM2IgualdadeListas.todosCompativeis`

> A leitura conjunta dos pares.

```lean
def todosCompativeis {Γ : Type} [DecidableEq Γ] (xs : List (Option Γ × Option Γ)) : Bool :=
  xs.all compativel
```

**theorem** `TGLExt.TM2IgualdadeListas.todosCompativeis_emparelha` (proof elided · prova elidida)

> O intercalamento é fiel à igualdade das duas listas.

```lean
theorem todosCompativeis_emparelha {Γ : Type} [DecidableEq Γ] (xs ys : List Γ) :
    todosCompativeis (emparelha xs ys) = decide (xs = ys) := …
```

**inductive** `TGLExt.TM2IgualdadeListas.Rotulo`

> Controle finito: ainda iguais, já diferentes, duas respostas e parada.

```lean
inductive Rotulo where
  | iguais | diferentes | respondeIgual | respondeDiferente | halt
  deriving DecidableEq, Fintype
```

**def** `TGLExt.TM2IgualdadeListas.programa`

> Programa linear da comparação intercalada.

```lean
def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (Option Γ × Option Γ) Bool where
  Label := Rotulo
  main := .iguais
  op
    | .iguais => .popInput .respondeIgual fun p =>
        if compativel p then .iguais else .diferentes
    | .diferentes => .popInput .respondeDiferente fun _ => .diferentes
    | .respondeIgual => .pushOutput true .halt
    | .respondeDiferente => .pushOutput false .halt
    | .halt => .halt
```

**def** `TGLExt.TM2IgualdadeListas.cfg`

> Configuração com o buffer da última posição lida explícito.

```lean
def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo)
    (entrada : List (Option Γ × Option Γ))
    (buffer : Option (Option Γ × Option Γ) := none) : BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer }
```

**theorem** `TGLExt.TM2IgualdadeListas.diferentes_eval` (proof elided · prova elidida)

> Depois de uma diferença, a máquina consome o restante e responde `false`.

```lean
private theorem diferentes_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Option Γ × Option Γ)) (buffer : Option (Option Γ × Option Γ)) :
    (flip Option.bind (step (programa Γ)))^[xs.length + 3]
      (some (cfg .diferentes xs buffer)) =
    some (haltCfg (programa Γ) [false]) := …
```

**theorem** `TGLExt.TM2IgualdadeListas.iguais_eval` (proof elided · prova elidida)

> Sem diferença anterior, a saída é exatamente a conjunção dos testes locais.

```lean
private theorem iguais_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Option Γ × Option Γ)) (buffer : Option (Option Γ × Option Γ)) :
    (flip Option.bind (step (programa Γ)))^[xs.length + 3]
      (some (cfg .iguais xs buffer)) =
    some (haltCfg (programa Γ) [todosCompativeis xs]) := …
```

**def** `TGLExt.TM2IgualdadeListas.igualdadeListas_run`

> Execução exata da comparação, incluindo a parada.

```lean
def igualdadeListas_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Option Γ × Option Γ)) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) xs)
      (some (haltCfg (programa Γ) [todosCompativeis xs])) (xs.length + 3) := by
  refine ⟨⟨xs.length + 3, ?_⟩, le_rfl⟩
  simpa [cfg, initialCfg, programa] using iguais_eval xs none
```

**theorem** `TGLExt.TM2IgualdadeListas.igualdadeListas_builderOutputs` (proof elided · prova elidida)

> Contrato de saída na semântica independente.

```lean
theorem igualdadeListas_builderOutputs (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    BuilderOutputs (programa Γ) (fun xs => [todosCompativeis xs]) (fun xs => xs.length + 3) := …
```

**def** `TGLExt.TM2IgualdadeListas.igualdadeListas_polyBound`

> O número de passos é limitado pelo polinômio `X + 3`.

```lean
noncomputable def igualdadeListas_polyBound (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    PolyBound (fun xs : List (Option Γ × Option Γ) => xs.length + 3) where
  polynomial := Polynomial.X + 3
  bound xs := by simp [Polynomial.eval_add, Polynomial.eval_X]
```

**def** `TGLExt.TM2IgualdadeListas.todosCompativeis_computaEmTempoPolinomial`

> Uma TM2 concreta lê os pares e produz a conjunção das igualdades locais.

```lean
noncomputable def todosCompativeis_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime id id
      (fun xs : List (Option Γ × Option Γ) => [todosCompativeis xs]) :=
  ComputableInPolyTime (programa Γ) (fun xs => [todosCompativeis xs]) (fun xs => xs.length + 3)
    (Outputs.of_builder_run (igualdadeListas_builderOutputs Γ))
    (igualdadeListas_polyBound Γ)
```

**def** `TGLExt.TM2IgualdadeListas.codificaSaida`

> A saída booleana como uma fita de uma célula.

```lean
def codificaSaida (b : Bool) : List Bool := [b]
```

**def** `TGLExt.TM2IgualdadeListas.saida_exata`

> A máquina compilada responde à igualdade das duas listas originais.

```lean
def saida_exata {Γ : Type} [Fintype Γ] [DecidableEq Γ] (xs ys : List Γ) :
    Turing.TM2OutputsInTime (compile (programa Γ)) (emparelha xs ys)
      (some (codificaSaida (decide (xs = ys)))) ((emparelha xs ys).length + 3) := by
  simpa [Turing.TM2OutputsInTime, codificaSaida, todosCompativeis_emparelha] using
    compile_evalsToInTime (programa Γ) (igualdadeListas_run (emparelha xs ys))
```

**def** `TGLExt.TM2IgualdadeListas.igualdade_computaEmTempoPolinomial`

> Igualdade de duas listas finitas, em tempo linear no intercalamento.

```lean
noncomputable def igualdade_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime
      (fun p : List Γ × List Γ => emparelha p.1 p.2) codificaSaida
      (fun p : List Γ × List Γ => decide (p.1 = p.2)) where
  tm := compile (programa Γ)
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl Bool
  time := Polynomial.X + 3
  outputsFun
    | (xs, ys) => by
        simp only [compile, Equiv.refl]
        simp only [List.map_id]
        simpa [compile, codificaSaida, Polynomial.eval_add, Polynomial.eval_X] using saida_exata xs ys
```

### `TGLExt.TM2IgualdadeUnaria` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TM2IgualdadeUnaria.lean)

> # Igualdade de índices unários numa TM2 concreta
>
> Peça da procura estrutural de nós: dois índices `a` e `b` são apresentados
> como `false^a`, um separador `true` e `false^b`. Dois contadores guardam os índices;
> a comparação consome ambos e limpa o eventual restante antes de responder.

**def** `TGLExt.TM2IgualdadeUnaria.codificaPar`

> A entrada de um par de índices, em unário e com um separador.

```lean
def codificaPar (p : ℕ × ℕ) : List Bool :=
  List.replicate p.1 false ++ true :: List.replicate p.2 false
```

**def** `TGLExt.TM2IgualdadeUnaria.codificaSaida`

> A saída booleana ocupa exatamente uma célula.

```lean
def codificaSaida (b : Bool) : List Bool := [b]
```

**inductive** `TGLExt.TM2IgualdadeUnaria.Rotulo`

> Controle finito da máquina de igualdade.

```lean
inductive Rotulo where
  | primeira | incPrimeira | segunda | incSegunda
  | compara | esquerdaZero | esquerdaRestante
  | limpaEsquerda | limpaDireita
  | respondeIgual | respondeDiferente | halt
  deriving DecidableEq, Fintype
```

**def** `TGLExt.TM2IgualdadeUnaria.programa`

> Programa finito que lê os dois índices e compara os dois contadores.

```lean
def programa : Program Bool Bool where
  Label := Rotulo
  main := .primeira
  op
    | .primeira => .popInput .compara fun b => if b then .segunda else .incPrimeira
    | .incPrimeira => .inc₁ .primeira
    | .segunda => .popInput .compara fun b => if b then .segunda else .incSegunda
    | .incSegunda => .inc₂ .segunda
    | .compara => .dec₁ .esquerdaZero .esquerdaRestante
    | .esquerdaZero => .dec₂ .respondeIgual .limpaDireita
    | .esquerdaRestante => .dec₂ .limpaEsquerda .compara
    | .limpaEsquerda => .dec₁ .respondeDiferente .limpaEsquerda
    | .limpaDireita => .dec₂ .respondeDiferente .limpaDireita
    | .respondeIgual => .pushOutput true .halt
    | .respondeDiferente => .pushOutput false .halt
    | .halt => .halt
```

**def** `TGLExt.TM2IgualdadeUnaria.cfg`

> Configuração com apenas a entrada, a saída e os dois contadores explicitados.

```lean
def cfg (rotulo : Rotulo) (entrada : List Bool) (esquerda direita : ℕ)
    (buffer : Option Bool := none) (teste : Bool := false)
    (saida : List Bool := []) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := List.replicate esquerda ()
    counter₂ := List.replicate direita () }
```

**def** `TGLExt.TM2IgualdadeUnaria.passos`

> Número exato de passos sobre a codificação válida de um par.

```lean
def passos (a b : ℕ) : ℕ := 3 * a + 3 * b + 6
```

**theorem** `TGLExt.TM2IgualdadeUnaria.primeira_eval` (proof elided · prova elidida)

> A leitura da primeira face termina no separador, com o primeiro índice somado ao contador.

```lean
private theorem primeira_eval (a b esquerda : ℕ) (buffer : Option Bool) :
    (flip Option.bind (step programa))^[2 * a + 1]
      (some (cfg .primeira
        (List.replicate a false ++ true :: List.replicate b false) esquerda 0 buffer)) =
    some (cfg .segunda (List.replicate b false) (esquerda + a) 0 (some true)) := …
```

**theorem** `TGLExt.TM2IgualdadeUnaria.segunda_eval` (proof elided · prova elidida)

> A segunda face é contada e a entrada termina no início da comparação.

```lean
private theorem segunda_eval (a b direita : ℕ) (buffer : Option Bool) :
    (flip Option.bind (step programa))^[2 * b + 1]
      (some (cfg .segunda (List.replicate b false) a direita buffer)) =
    some (cfg .compara [] a (direita + b)) := …
```

**theorem** `TGLExt.TM2IgualdadeUnaria.limpaEsquerdaResponde_eval` (proof elided · prova elidida)

> Limpar a esquerda, responder `false` e executar a parada final.

```lean
private theorem limpaEsquerdaResponde_eval (a : ℕ) (teste : Bool) :
    (flip Option.bind (step programa))^[a + 3]
      (some (cfg .limpaEsquerda [] a 0 none teste)) =
    some (haltCfg programa (codificaSaida false)) := …
```

**theorem** `TGLExt.TM2IgualdadeUnaria.limpaDireitaResponde_eval` (proof elided · prova elidida)

> Limpar a direita, responder `false` e executar a parada final.

```lean
private theorem limpaDireitaResponde_eval (b : ℕ) (teste : Bool) :
    (flip Option.bind (step programa))^[b + 3]
      (some (cfg .limpaDireita [] 0 b none teste)) =
    some (haltCfg programa (codificaSaida false)) := …
```

**theorem** `TGLExt.TM2IgualdadeUnaria.compara_eval` (proof elided · prova elidida)

> A comparação consome os pares iguais e responde exatamente a igualdade dos índices.

```lean
private theorem compara_eval (a b : ℕ) :
    (flip Option.bind (step programa))^[a + b + 4]
      (some (cfg .compara [] a b)) =
    some (haltCfg programa (codificaSaida (decide (a = b)))) := …
```

**def** `TGLExt.TM2IgualdadeUnaria.primeira_run`

> Execução da primeira fase a partir da configuração inicial.

```lean
private def primeira_run (a b : ℕ) :
    EvalsToInTime (step programa) (initialCfg programa (codificaPar (a, b)))
      (some (cfg .segunda (List.replicate b false) a 0 (some true))) (2 * a + 1) := by
  refine ⟨⟨2 * a + 1, ?_⟩, le_rfl⟩
  simpa [codificaPar, cfg, initialCfg, programa] using primeira_eval a b 0 none
```

**def** `TGLExt.TM2IgualdadeUnaria.segunda_run`

> Execução da segunda fase.

```lean
private def segunda_run (a b : ℕ) :
    EvalsToInTime (step programa)
      (cfg .segunda (List.replicate b false) a 0 (some true))
      (some (cfg .compara [] a b)) (2 * b + 1) := by
  refine ⟨⟨2 * b + 1, ?_⟩, le_rfl⟩
  simpa using segunda_eval a b 0 (some true)
```

**def** `TGLExt.TM2IgualdadeUnaria.compara_run`

> Execução da comparação até a parada com o bit exato.

```lean
private def compara_run (a b : ℕ) :
    EvalsToInTime (step programa) (cfg .compara [] a b)
      (some (haltCfg programa (codificaSaida (decide (a = b))))) (a + b + 4) := by
  exact ⟨⟨a + b + 4, compara_eval a b⟩, le_rfl⟩
```

**def** `TGLExt.TM2IgualdadeUnaria.igualdade_run`

> A execução inteira, da codificação do par ao bit de igualdade.

```lean
def igualdade_run (a b : ℕ) :
    EvalsToInTime (step programa) (initialCfg programa (codificaPar (a, b)))
      (some (haltCfg programa (codificaSaida (decide (a = b))))) (passos a b) := by
  let ateSegunda := EvalsToInTime.trans (step programa)
    (2 * a + 1) (2 * b + 1) _ _ _ (primeira_run a b) (segunda_run a b)
  let completo := EvalsToInTime.trans (step programa)
    ((2 * b + 1) + (2 * a + 1)) (a + b + 4) _ _ _ ateSegunda (compara_run a b)
  have htempo : a + b + 4 + ((2 * b + 1) + (2 * a + 1)) = passos a b := by
    simp [passos]
    omega
  rw [← htempo]
  exact completo
```

**def** `TGLExt.TM2IgualdadeUnaria.saida_exata`

> A máquina compilada produz exatamente o bit dentro do número declarado de passos.

```lean
def saida_exata (a b : ℕ) :
    Turing.TM2OutputsInTime (compile programa) (codificaPar (a, b))
      (some (codificaSaida (decide (a = b)))) (passos a b) := by
  simpa [Turing.TM2OutputsInTime] using
    compile_evalsToInTime programa (igualdade_run a b)
```

**def** `TGLExt.TM2IgualdadeUnaria.computaEmTempoPolinomial`

> Uma TM2 concreta decide a igualdade de índices unários em tempo linear.

```lean
noncomputable def computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPar codificaSaida
      (fun p : ℕ × ℕ => decide (p.1 = p.2)) where
  tm := compile programa
  inputAlphabet := Equiv.refl Bool
  outputAlphabet := Equiv.refl Bool
  time := 3 * Polynomial.X + 3
  outputsFun
    | (a, b) => by
        simp only [compile, Equiv.refl]
        simp only [List.map_id]
        have htempo : (3 * Polynomial.X + 3).eval (codificaPar (a, b)).length =
            passos a b := by
          simp [codificaPar, passos, Polynomial.eval_add, Polynomial.eval_mul,
            Polynomial.eval_X]
          omega
        rw [htempo]
        exact saida_exata a b
```

### `TGLExt.TabelaDoVeredito` · v421 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TabelaDoVeredito.lean)

> # A tabela do veredito na fita
>
> O controle lê no máximo seis símbolos e retém apenas seus seis bits de positividade.
> Prefixos curtos produzem `sep`; entradas completas são avaliadas pela tabela pura e
> têm o sufixo drenado antes da parada.

**def** `TGLExt.TabelaDoVeredito.simboloDaTabela`

> O único símbolo emitido pela tabela, extraído do codec já existente.

```lean
def simboloDaTabela (a f v o d e : Bool) : Simbolo :=
  (codificaVeredito (tabelaDoVeredito a f v o d e)).headD Simbolo.sep
```

**inductive** `TGLExt.TabelaDoVeredito.TabelaLabel`

> Os seis bits são todo o estado de controle variável.

```lean
inductive TabelaLabel : Type
  | l0
  | l1 (a : Bool)
  | l2 (a f : Bool)
  | l3 (a f v : Bool)
  | l4 (a f v o : Bool)
  | l5 (a f v o d : Bool)
  | emite (a f v o d e : Bool)
  | drena | fim | curto
  deriving DecidableEq, Fintype
```

**def** `TGLExt.TabelaDoVeredito.tabelaProgram`

> Máquina de controle finito da tabela; nenhum símbolo cru é guardado.

```lean
def tabelaProgram : Program Simbolo Simbolo where
  Label := TabelaLabel
  main := .l0
  op
    | .l0 => .popInput .curto (fun a => .l1 (sinalPositivo a))
    | .l1 a => .popInput .curto (fun f => .l2 a (sinalPositivo f))
    | .l2 a f => .popInput .curto (fun v => .l3 a f (sinalPositivo v))
    | .l3 a f v => .popInput .curto (fun o => .l4 a f v (sinalPositivo o))
    | .l4 a f v o => .popInput .curto (fun d => .l5 a f v o (sinalPositivo d))
    | .l5 a f v o d => .popInput .curto (fun e => .emite a f v o d (sinalPositivo e))
    | .emite a f v o d e => .pushOutput (simboloDaTabela a f v o d e) .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .curto => .pushOutput .sep .fim
```

**def** `TGLExt.TabelaDoVeredito.tabelaCfg`

> Configuração sem trabalho nem contadores auxiliares.

```lean
def tabelaCfg (rotulo : TabelaLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg tabelaProgram :=
  { initialCfg tabelaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.TabelaDoVeredito.tabela_compor` (proof elided · prova elidida)

```lean
private theorem tabela_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.TabelaDoVeredito.tabela_drena_eval` (proof elided · prova elidida)

> A drenagem consome todo o sufixo e termina com o buffer limpo.

```lean
private theorem tabela_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step tabelaProgram))^[entrada.length + 1]
      (some (tabelaCfg .drena entrada saida buffer)) =
      some (tabelaCfg .fim [] saida none) := …
```

**def** `TGLExt.TabelaDoVeredito.tabelaNaFita_run_suffix`

> Execução de uma entrada completa.  A prova final analisa apenas os seis bits,
> não os oito símbolos possíveis em cada posição.

```lean
def tabelaNaFita_run_suffix (a f v o d e : Simbolo) (rest : List Simbolo) :
    EvalsToInTime (step tabelaProgram)
      (initialCfg tabelaProgram (a :: f :: v :: o :: d :: e :: rest))
      (some (haltCfg tabelaProgram (tabelaNaFita (a :: f :: v :: o :: d :: e :: rest))))
      (rest.length + 9) := …
```

**def** `TGLExt.TabelaDoVeredito.tabelaNaFitaSteps`

> Relógio uniforme: os prefixos curtos usam `n+3`; os completos também, pois
> seis leituras, emissão, drenagem e parada custam `|rest|+9`.

```lean
def tabelaNaFitaSteps (entrada : List Simbolo) : ℕ := entrada.length + 3
```

**def** `TGLExt.TabelaDoVeredito.tabelaNaFita_run_all`

> Execução em toda palavra, inclusive todos os prefixos com menos de seis itens.

```lean
def tabelaNaFita_run_all (entrada : List Simbolo) :
    EvalsToInTime (step tabelaProgram)
      (initialCfg tabelaProgram entrada)
      (some (haltCfg tabelaProgram (tabelaNaFita entrada)))
      (tabelaNaFitaSteps entrada) := …
```

**theorem** `TGLExt.TabelaDoVeredito.tabelaNaFitaSteps_le` (proof elided · prova elidida)

> O relógio escolhido é exatamente a cota linear declarada.

```lean
theorem tabelaNaFitaSteps_le (entrada : List Simbolo) :
    tabelaNaFitaSteps entrada ≤ entrada.length + 3 := …
```

**def** `TGLExt.TabelaDoVeredito.tabelaNaFita_computaEmTempoPolinomial`

> TM2 de tempo polinomial de uma palavra `w` a `tabelaNaFita w`, com a identidade nas duas
> pontas.

```lean
noncomputable def tabelaNaFita_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id TGLExt.OLacoDoPomboDadoOPasso.tabelaNaFita := …
```

### `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TodaMetricaVemDeUmaFamiliaDeEstados.lean)

> # Toda métrica vem de uma família de estados
>
> `AConexaoSaiDosEstados` leva cada família de relógios a uma métrica. Aqui está a volta, sem perda e
> sem equação a resolver. Leitura [INPUT/ONTO]: que os `relogiosDe g` sejam relógios de estados é
> leitura; os enunciados são sobre a aplicação `relogiosDe g : ℝ⁴ → ℝ^Indice` e a forma `forma`:
> `um_modo` (`d(a cos θ)² + d(a sen θ)² − da² = a² dθ²`) dá, para cada componente de `g`, três relógios de sinal `±1`.
>
> * `Indice` (finito), `forma` (diagonal `±1`), `relogiosDe g`: definições explícitas.
> * ★★★★★ `a_metrica_dos_relogios`: toda métrica suave simétrica, de qualquer assinatura, é exatamente a dessa família.
> * ★★★★★ `toda_geometria_sai_de_uma_familia`: para `g` invertível, a conexão e a curvatura dos
>   estados são as de Levi-Civita de `g`.
> * ★★★★★ `a_geometria_da_tetrada_sai_de_uma_familia`: o mesmo com a `frameLeviCivita` do kernel, para toda tétrada suave.
>
> ## Estatuto
>
> A família existe e é explícita, mas não é única. Qual delas é a dos estados do mundo segue [OPEN]. `AFronteira` não se
> move. Sem sorry, sem axioma além do trio.

**abbrev** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.Indice`

> [DEF] O índice dos relógios: o par `(μ, ν)`, dois sinais e três relógios (`a cos θ`, `a sen θ`, `a`).

```lean
abbrev Indice : Type := (Fin 4 × Fin 4) × Bool × Bool × Fin 3
```

**def** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.sinal`

> [DEF] O sinal `±1`.

```lean
def sinal (b : Bool) : ℝ := if b then 1 else -1
```

**def** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.fase`

> [DEF] A fase linear `θ = y^μ ± y^ν`.

```lean
def fase (p : Fin 4 × Fin 4) (b : Bool) (y : Coordinate4) : ℝ := y p.1 + sinal b * y p.2
```

**def** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.amplitude`

> [DEF] A amplitude `a = (± g_{μν}/4 ± 1)/2`.

```lean
def amplitude (g : TensorField4) (p : Fin 4 × Fin 4) (b e : Bool) (y : Coordinate4) : ℝ :=
  (sinal b / 4 * g y p.1 p.2 + sinal e) / 2
```

**def** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.relogiosDe`

> [DEF] OS RELÓGIOS DA MÉTRICA `g`.

```lean
def relogiosDe (g : TensorField4) (y : Coordinate4) : Indice → ℝ := fun q =>
  ![amplitude g q.1 q.2.1 q.2.2.1 y * Real.cos (fase q.1 q.2.1 y),
    amplitude g q.1 q.2.1 q.2.2.1 y * Real.sin (fase q.1 q.2.1 y), amplitude g q.1 q.2.1 q.2.2.1 y] q.2.2.2
```

**def** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.forma`

> [DEF] A forma no espaço dos relógios: diagonal, com sinais constantes.

```lean
def forma : Matrix Indice Indice ℝ := Matrix.diagonal fun q => sinal q.2.2.1 * ![1, 1, -1] q.2.2.2
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.forma_simetrica` (proof elided · prova elidida)

```lean
theorem forma_simetrica : formaᵀ = forma := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.sinal_quadrado` (proof elided · prova elidida)

```lean
theorem sinal_quadrado (b : Bool) : sinal b * sinal b = 1 := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.forma_quadrado` (proof elided · prova elidida)

> A forma tem inverso: nenhum relógio é invisível.

```lean
theorem forma_quadrado : forma * forma = 1 := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.fase_suave` (proof elided · prova elidida)

```lean
theorem fase_suave (p : Fin 4 × Fin 4) (b : Bool) : ContDiff ℝ ∞ (fase p b) := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.amplitude_suave` (proof elided · prova elidida)

```lean
theorem amplitude_suave (p : Fin 4 × Fin 4) (b e : Bool) : ContDiffOn ℝ ∞ (amplitude g p b e) U := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.relogios_suaves` (proof elided · prova elidida)

```lean
theorem relogios_suaves (q : Indice) : ContDiffOn ℝ ∞ (fun y => relogiosDe g y q) U := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.fase_derivada` (proof elided · prova elidida)

```lean
theorem fase_derivada (p : Fin 4 × Fin 4) (b : Bool) (x : Coordinate4) (i : Fin 4) :
    coordinatePartial (fase p b) x i = (if p.1 = i then 1 else 0) + sinal b * (if p.2 = i then 1 else 0) := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.um_modo` (proof elided · prova elidida)

> ★★ A IDENTIDADE DE UM MODO: `d(a cos θ)² + d(a sen θ)² − da² = a² dθ²`, para toda amplitude.

```lean
theorem um_modo (a θ : Coordinate4 → ℝ) (x : Coordinate4) (ha : DifferentiableAt ℝ a x) (hθ : DifferentiableAt ℝ θ x)
    (i j : Fin 4) :
    coordinatePartial (fun y => a y * Real.cos (θ y)) x i * coordinatePartial (fun y => a y * Real.cos (θ y)) x j +
      coordinatePartial (fun y => a y * Real.sin (θ y)) x i * coordinatePartial (fun y => a y * Real.sin (θ y)) x j -
      coordinatePartial a x i * coordinatePartial a x j =
      a x ^ 2 * (coordinatePartial θ x i * coordinatePartial θ x j) := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.a_metrica_dos_relogios` (proof elided · prova elidida)

> ★★★★★ **TODA MÉTRICA VEM DE UMA FAMÍLIA GLOBAL DE ESTADOS**: para toda métrica simétrica lisa `g` no aberto (de qualquer
> assinatura), a métrica lida dos relógios `relogiosDe g` é `g`, exatamente.

```lean
theorem a_metrica_dos_relogios (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (hg : SmoothMatrixOn U g)
    (hs : ∀ x ∈ U, (g x)ᵀ = g x) (x : Coordinate4) (hx : x ∈ U) : metrica forma (relogiosDe g) x = g x := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.toda_geometria_sai_de_uma_familia` (proof elided · prova elidida)

> ★★★★★ **TODA GEOMETRIA SAI DE UMA FAMÍLIA GLOBAL DE ESTADOS**: para toda métrica simétrica lisa invertível, a regra do
> relógio mais próximo nos relógios `relogiosDe g` dá a conexão de Levi-Civita de `g`, e a sua curvatura é o Riemann de `g`.

```lean
theorem toda_geometria_sai_de_uma_familia (U : Set Coordinate4) (hU : IsOpen U) (g G : TensorField4)
    (hg : SmoothMatrixOn U g) (hs : ∀ x ∈ U, (g x)ᵀ = g x) (hGg : ∀ x ∈ U, G x * g x = 1) (x : Coordinate4)
    (hx : x ∈ U) :
    conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
    ∀ i j, coordinateCurvature (conexaoDosEstados forma (relogiosDe g) G) x i j =
      coordinateCurvature (leviCivitaField g G) x i j := …
```

**theorem** `TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados.a_geometria_da_tetrada_sai_de_uma_familia` (proof elided · prova elidida)

> ★★★★★ O MESMO PARA A TÉTRADA DE LORENTZ: a conexão dos estados é a `frameLeviCivita` do kernel.

```lean
theorem a_geometria_da_tetrada_sai_de_uma_familia (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4)
    (hx : x ∈ U) :
    conexaoDosEstados forma (relogiosDe (frameMetricField E)) (inverseFrameMetricField D) x = frameLeviCivita E D x ∧
    ∀ i j, coordinateCurvature (conexaoDosEstados forma (relogiosDe (frameMetricField E)) (inverseFrameMetricField D))
      x i j = coordinateCurvature (frameLeviCivita E D) x i j := …
```

