<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 170 of 180 · parte 170 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_169.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_171.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.ParesUnariosTM2` · v419 · 28 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ParesUnariosTM2.lean)

> # Enumerador de pares de índices unários
>
> A máquina recebe `n` unidades. `counter₁` conta as linhas externas,
> `counter₃` preserva `n`, e `counter₂` conta cada linha interna. As pilhas de
> trabalho guardam os índices correntes. A saída é a corrente reversa dos pares;
> a reversão polinomial já existente completa o enumerador.

**inductive** `Fronteira418.ParesLabel`

```lean
inductive ParesLabel : Type
  | carga | incA | incB | externo
  | prepara | guardaBase | incConta | restauraBase | incBase
  | interno | copiaU | tickU | restauraU | marcaU
  | copiaV | tickV | restauraV | marcaV | incV
  | limpaV | incU | limpaU | limpaBase | fim
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.paresProgram`

> Programa concreto do enumerador de pares.

```lean
def paresProgram : Program Unit UnaryFrameSym where …
```

**def** `Fronteira418.paresCfg`

> Configuração completa do enumerador.

```lean
def paresCfg (label : ParesLabel) (buffer₁ buffer₂ : Option Unit) (test : Bool)
    (input : List Unit) (output : List UnaryFrameSym) (u v : List Unit)
    (outer inner base : List Unit) : BuilderCfg paresProgram where
  label := some label
  buffer₁ := buffer₁
  buffer₂ := buffer₂
  test := test
  input := input
  output := output
  work₁ := u
  work₂ := v
  counter₁ := outer
  counter₂ := inner
  counter₃ := base
```

**abbrev** `Fronteira418.parTick`

```lean
abbrev parTick : Option (BuilderCfg paresProgram) → Option (BuilderCfg paresProgram) :=
  flip Option.bind (step paresProgram)
```

**theorem** `Fronteira418.pares_carga_eval` (proof elided · prova elidida)

> A carga inicializa a linha externa e a base com o mesmo relógio.

```lean
theorem pares_carga_eval :
    ∀ (xs : List Unit) (buffer₁ buffer₂ : Option Unit) (test : Bool)
      (output : List UnaryFrameSym) (u v outer inner base : List Unit),
      parTick^[3 * xs.length + 1]
        (some (paresCfg .carga buffer₁ buffer₂ test xs output u v outer inner base)) =
      some (paresCfg .externo none buffer₂ test [] output u v
        (List.replicate xs.length () ++ outer) inner (List.replicate xs.length () ++ base)) := …
```

**theorem** `Fronteira418.preparaCopia_eval` (proof elided · prova elidida)

> Primeira fase da preparação: copiar a base para a linha interna.

```lean
theorem preparaCopia_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool)
      (output : List UnaryFrameSym) (u outer inner v : List Unit),
      parTick^[3 * q + 1]
        (some (paresCfg .prepara buffer₁ buffer₂ test [] output u v outer inner
          (List.replicate q ()))) =
      some (paresCfg .restauraBase buffer₁ buffer₂ false [] output u
        (List.replicate q () ++ v) outer (List.replicate q () ++ inner) []) := …
```

**theorem** `Fronteira418.restauraBasePar_eval` (proof elided · prova elidida)

> Segunda fase: devolver a base sem perder a linha interna.

```lean
theorem restauraBasePar_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool)
      (output : List UnaryFrameSym) (u outer inner base : List Unit),
      parTick^[2 * q + 1]
        (some (paresCfg .restauraBase buffer₁ buffer₂ test [] output u
          (List.replicate q ()) outer inner base)) =
      some (paresCfg .interno buffer₁ none test [] output u [] outer inner
        (List.replicate q () ++ base)) := …
```

**theorem** `Fronteira418.preparaCompletoPar_eval` (proof elided · prova elidida)

> Preparação completa de uma linha interna de comprimento `n`.

```lean
theorem preparaCompletoPar_eval (n : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool)
    (output : List UnaryFrameSym) (u outer : List Unit) :
    parTick^[5 * n + 2]
      (some (paresCfg .prepara buffer₁ buffer₂ test [] output u [] outer []
        (List.replicate n ()))) =
    some (paresCfg .interno buffer₁ none false [] output u [] outer
      (List.replicate n ()) (List.replicate n ())) := …
```

**theorem** `Fronteira418.replicate_cons_normalize` (proof elided · prova elidida)

> Normalização genérica de um acumulador homogêneo.

```lean
theorem replicate_cons_normalize {α : Type} (a : α) (q : ℕ) (xs : List α) :
    List.replicate q a ++ a :: xs = a :: (List.replicate q a ++ xs) := …
```

**def** `Fronteira418.paresRun`

> Converte uma equação do enumerador em sua testemunha de execução.

```lean
def paresRun {a b : BuilderCfg paresProgram} {n : ℕ}
    (h : parTick^[n] (some a) = some b) :
    StateTransition.EvalsToInTime (step paresProgram) a (some b) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**theorem** `Fronteira418.copiaU_eval` (proof elided · prova elidida)

> Copia `u` para a entrada e emite seus ticks.

```lean
theorem copiaU_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool)
      (input : List Unit) (output : List UnaryFrameSym) (v outer inner base : List Unit),
      parTick^[2 * q + 1]
        (some (paresCfg .copiaU buffer₁ buffer₂ test input output
          (List.replicate q ()) v outer inner base)) =
      some (paresCfg .restauraU none buffer₂ test (List.replicate q () ++ input)
        (List.replicate q .tick ++ output) [] v outer inner base) := …
```

**theorem** `Fronteira418.restauraU_eval` (proof elided · prova elidida)

> Restaura `u` pela segunda reversão.

```lean
theorem restauraU_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool)
      (output : List UnaryFrameSym) (v outer inner base acc : List Unit),
      parTick^[q + 1]
        (some (paresCfg .restauraU buffer₁ buffer₂ test (List.replicate q ()) output acc
          v outer inner base)) =
      some (paresCfg .marcaU none buffer₂ test [] output (List.replicate q () ++ acc)
        v outer inner base) := …
```

**theorem** `Fronteira418.copiaV_eval` (proof elided · prova elidida)

> Copia `v` para a entrada e emite seus ticks.

```lean
theorem copiaV_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool)
      (input : List Unit) (output : List UnaryFrameSym) (u outer inner base : List Unit),
      parTick^[2 * q + 1]
        (some (paresCfg .copiaV buffer₁ buffer₂ test input output u
          (List.replicate q ()) outer inner base)) =
      some (paresCfg .restauraV buffer₁ none test (List.replicate q () ++ input)
        (List.replicate q .tick ++ output) u [] outer inner base) := …
```

**theorem** `Fronteira418.restauraV_eval` (proof elided · prova elidida)

> Restaura `v` pela segunda reversão.

```lean
theorem restauraV_eval :
    ∀ (q : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool)
      (output : List UnaryFrameSym) (u outer inner base acc : List Unit),
      parTick^[q + 1]
        (some (paresCfg .restauraV buffer₁ buffer₂ test (List.replicate q ()) output u acc
          outer inner base)) =
      some (paresCfg .marcaV buffer₁ none test [] output u (List.replicate q () ++ acc)
        outer inner base) := …
```

**def** `Fronteira418.parUnario`

> Um par na codificação unária delimitada.

```lean
def parUnario (u v : ℕ) : List UnaryFrameSym := encodeUnaryFrame [u, v]
```

**def** `Fronteira418.parEmissaoSteps`

> Custo de copiar os dois índices, emitir os separadores e incrementar `v`.

```lean
def parEmissaoSteps (u v : ℕ) :=
  1 + (1 + (v + 1 + (2 * v + 1 + (1 + (u + 1 + (2 * u + 1))))))
```

**def** `Fronteira418.parEmissao_run`

> Execução completa da emissão de um par.

```lean
def parEmissao_run (u v : ℕ) (test : Bool) (output : List UnaryFrameSym)
    (outer inner base : List Unit) :
    StateTransition.EvalsToInTime (step paresProgram)
      (paresCfg .copiaU none none test [] output (List.replicate u ()) (List.replicate v ())
        outer inner base)
      (some (paresCfg .interno none none test [] ((parUnario u v).reverse ++ output)
        (List.replicate u ()) (List.replicate (v + 1) ()) outer inner base))
      (parEmissaoSteps u v) := …
```

**def** `Fronteira418.linhaPares`

> Uma linha de `k` pares a partir de `start`.

```lean
def linhaPares (u start k : ℕ) : List UnaryFrameSym :=
  (List.range k).flatMap fun offset => parUnario u (start + offset)
```

**theorem** `Fronteira418.linhaPares_succ` (proof elided · prova elidida)

```lean
theorem linhaPares_succ (u start k : ℕ) :
    linhaPares u start (k + 1) = parUnario u start ++ linhaPares u (start + 1) k := …
```

**def** `Fronteira418.innerSteps`

> Tempo da linha interna, incluindo cada teste de término.

```lean
def innerSteps : ℕ → ℕ → ℕ → ℕ
  | _, _, 0 => 1
  | u, start, k + 1 => innerSteps u (start + 1) k + (parEmissaoSteps u start + 1)
```

**def** `Fronteira418.linhaInterna_run`

> A linha interna emite todos os pares e termina em `limpaV`.

```lean
def linhaInterna_run (u start k : ℕ) (test : Bool) (output : List UnaryFrameSym)
    (outer base : List Unit) :
    StateTransition.EvalsToInTime (step paresProgram)
      (paresCfg .interno none none test [] output (List.replicate u ())
        (List.replicate start ()) outer (List.replicate k ()) base)
      (some (paresCfg .limpaV none none false []
        ((linhaPares u start k).reverse ++ output) (List.replicate u ())
        (List.replicate (start + k) ()) outer [] base))
      (innerSteps u start k) := …
```

**def** `Fronteira418.limpaV_run`

> Drenar `v`, incrementar `u` e voltar ao laço externo.

```lean
def limpaV_run (q u : ℕ) (buffer₂ : Option Unit) (test : Bool)
    (output : List UnaryFrameSym) (outer base : List Unit) :
    StateTransition.EvalsToInTime (step paresProgram)
      (paresCfg .limpaV none buffer₂ test [] output (List.replicate u ())
        (List.replicate q ()) outer [] base)
      (some (paresCfg .externo none none test [] output (List.replicate (u + 1) ())
        [] outer [] base)) (q + 2) := …
```

**theorem** `Fronteira418.limpaU_only_eval` (proof elided · prova elidida)

> Drenagem de `u`, antes de limpar a base.

```lean
theorem limpaU_only_eval :
    ∀ (q n : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool) (output : List UnaryFrameSym),
      parTick^[q + 1]
        (some (paresCfg .limpaU buffer₁ buffer₂ test [] output (List.replicate q ()) []
          [] [] (List.replicate n ()))) =
      some (paresCfg .limpaBase none buffer₂ test [] output [] [] [] []
        (List.replicate n ())) := …
```

**theorem** `Fronteira418.limpaBase_eval` (proof elided · prova elidida)

> Drenagem da base e parada canônica.

```lean
theorem limpaBase_eval :
    ∀ (n : ℕ) (buffer₁ buffer₂ : Option Unit) (test : Bool) (output : List UnaryFrameSym),
      parTick^[n + 2]
        (some (paresCfg .limpaBase buffer₁ buffer₂ test [] output [] [] [] []
          (List.replicate n ()))) =
      some (haltCfg paresProgram output) := …
```

**def** `Fronteira418.blocoPares`

> Blocos externos de `p` linhas a partir de `start`.

```lean
def blocoPares (n start p : ℕ) : List UnaryFrameSym :=
  (List.range p).flatMap fun offset => linhaPares (start + offset) 0 n
```

**theorem** `Fronteira418.blocoPares_succ` (proof elided · prova elidida)

```lean
theorem blocoPares_succ (n start p : ℕ) :
    blocoPares n start (p + 1) = linhaPares start 0 n ++ blocoPares n (start + 1) p := …
```

**def** `Fronteira418.outerSteps`

> Tempo do laço externo, na forma exata das composições.

```lean
def outerSteps : ℕ → ℕ → ℕ → ℕ
  | n, start, 0 => (n + 2) + ((start + 1) + 1)
  | n, start, p + 1 =>
      outerSteps n (start + 1) p +
        ((n + 2) + (innerSteps start 0 n + ((5 * n + 2) + 1)))
```

**def** `Fronteira418.linhaExterna_run`

> O laço externo emite a corrente reversa de todos os pares e para limpo.

```lean
def linhaExterna_run (n start p : ℕ) (test : Bool) (output : List UnaryFrameSym) :
    StateTransition.EvalsToInTime (step paresProgram)
      (paresCfg .externo none none test [] output (List.replicate start ()) []
        (List.replicate p ()) [] (List.replicate n ()))
      (some (haltCfg paresProgram ((blocoPares n start p).reverse ++ output)))
      (outerSteps n start p) := …
```

### `TGLExt.Fronteira418.PesoEstrela` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PesoEstrela.lean)

> # A soma ingênua de pesos não é uma dualidade SAT

**def** `Fronteira418.energiaPonderada`

> Energia original acrescida das violações espelhadas ponderadas.

```lean
def energiaPonderada (ω : List (ℕ × Bool) → ℕ)
    (f : List (List (ℕ × Bool))) (x : List Bool) : ℕ :=
  energia f x + (espelho f).foldr (fun C acc => ω C * energia [C] x + acc) 0
```

**theorem** `Fronteira418.nome_de_energiaPonderada_zero` (proof elided · prova elidida)

> O zero da soma implica que a fórmula original tem Nome.

```lean
theorem nome_de_energiaPonderada_zero (ω : List (ℕ × Bool) → ℕ)
    (f : List (List (ℕ × Bool))) (x : List Bool)
    (h : energiaPonderada ω f x = 0) : satisfazivel f := …
```

**theorem** `Fronteira418.unidadePositiva_ponderada_positiva` (proof elided · prova elidida)

> Na testemunha da unidade positiva, o espelho falha e a soma com peso um é positiva.

```lean
theorem unidadePositiva_ponderada_positiva :
    energiaPonderada (fun _ => 1) unidadePositiva [true] = 1 := …
```

**theorem** `Fronteira418.ponderada_nao_tem_zero_universal` (proof elided · prova elidida)

> A recíproca universal é falsa: satisfação não força o zero da soma ponderada.

```lean
theorem ponderada_nao_tem_zero_universal :
    ¬ ∀ (ω : List (ℕ × Bool) → ℕ) (f : List (List (ℕ × Bool))) (x : List Bool),
      satisfazivel f → energiaPonderada ω f x = 0 := …
```

### `TGLExt.Fronteira418.PocoContratoTM2` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PocoContratoTM2.lean)

> # O poço no contrato exato de TM2
>
> A máquina original do poço já tem execução e bit corretos, mas termina com o
> registrador alterado e pilhas de trabalho ocupadas. Aqui a envolvemos sem mudar
> seus passos: o antigo `halt` entra em três drenagens, e uma última instrução
> restaura o registrador. A cota de altura das pilhas do Cook--Levin transforma a
> limpeza em uma cota linear explícita.

**inductive** `Fronteira418.PocoLimpoΛ`

> Os três rótulos antigos, três drenagens e a restauração final.

```lean
inductive PocoLimpoΛ : Type
  | crua (l : PocoΛ)
  | limpaPombos
  | limpaBuracos
  | limpaEntrada
  | restaura
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.liftPoco`

> Levantamento literal do programa antigo; somente seu `halt` muda.

```lean
def liftPoco : Turing.TM2.Stmt PocoΓ PocoΛ Pocoσ →
    Turing.TM2.Stmt PocoΓ PocoLimpoΛ Pocoσ
  | .push k f q => .push k f (liftPoco q)
  | .pop k f q => .pop k f (liftPoco q)
  | .peek k f q => .peek k f (liftPoco q)
  | .load f q => .load f (liftPoco q)
  | .branch b q r => .branch b (liftPoco q) (liftPoco r)
  | .goto f => .goto (fun s => .crua (f s))
  | .halt => .goto (fun _ => .limpaPombos)
```

**def** `Fronteira418.pocoLimpoM`

> As drenagens não tocam no veredito nem na pilha de saída.

```lean
def pocoLimpoM : PocoLimpoΛ → Turing.TM2.Stmt PocoΓ PocoLimpoΛ Pocoσ
  | .crua l => liftPoco (pocoM l)
  | .limpaPombos =>
      .pop .pombos (fun s o => { s with hasPombo := o.isSome })
        (.branch (fun s => s.hasPombo)
          (.goto (fun _ => .limpaPombos))
          (.goto (fun _ => .limpaBuracos)))
  | .limpaBuracos =>
      .pop .buracos (fun s o => { s with hasBuraco := o.isSome })
        (.branch (fun s => s.hasBuraco)
          (.goto (fun _ => .limpaBuracos))
          (.goto (fun _ => .limpaEntrada)))
  | .limpaEntrada =>
      .pop .entrada (fun s o => { s with valid := o.isSome })
        (.branch (fun s => s.valid)
          (.goto (fun _ => .limpaEntrada))
          (.goto (fun _ => .restaura)))
  | .restaura => .load (fun _ => pocoInit) .halt
```

**def** `Fronteira418.finTM2_PocoLimpo`

> A máquina do poço com configuração final canônica.

```lean
@[reducible] def finTM2_PocoLimpo : Turing.FinTM2 where
  K := PocoK
  k₀ := .entrada
  k₁ := .saida
  Γ := PocoΓ
  Λ := PocoLimpoΛ
  main := .crua .scan
  σ := Pocoσ
  initialState := pocoInit
  m := pocoLimpoM
  Γk₀Fin := inferInstanceAs (Fintype TokPoco)
```

**def** `Fronteira418.embedPoco`

> Uma parada antiga vira o começo da limpeza; todos os outros dados ficam intactos.

```lean
def embedPoco (c : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ) :
    Turing.TM2.Cfg PocoΓ PocoLimpoΛ Pocoσ :=
  ⟨match c.l with
    | none => some .limpaPombos
    | some l => some (.crua l), c.var, c.stk⟩
```

**theorem** `Fronteira418.liftPoco_aux` (proof elided · prova elidida)

```lean
private theorem liftPoco_aux (q : Turing.TM2.Stmt PocoΓ PocoΛ Pocoσ)
    (v : Pocoσ) (s : ∀ k, List (PocoΓ k)) :
    Turing.TM2.stepAux (liftPoco q) v s = embedPoco (Turing.TM2.stepAux q v s) := …
```

**theorem** `Fronteira418.embedPoco_step` (proof elided · prova elidida)

```lean
private theorem embedPoco_step {c d : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ}
    (h : Turing.TM2.step finTM2_Poco.m c = some d) :
    Turing.TM2.step finTM2_PocoLimpo.m (embedPoco c) = some (embedPoco d) := …
```

**theorem** `Fronteira418.haltsToSteps` (proof elided · prova elidida)

```lean
private theorem haltsToSteps {tm : Turing.FinTM2} {c d : tm.Cfg} {n : ℕ}
    (h : HaltsInSteps tm c d n) : StepsN tm c d n := …
```

**theorem** `Fronteira418.embedPoco_steps` (proof elided · prova elidida)

```lean
private theorem embedPoco_steps {c d : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ} {n : ℕ}
    (h : StepsN finTM2_Poco c d n) : StepsN finTM2_PocoLimpo (embedPoco c) (embedPoco d) n := …
```

**theorem** `Fronteira418.final_step` (proof elided · prova elidida)

```lean
private theorem final_step {tm : Turing.FinTM2} {c d : tm.Cfg} {n : ℕ}
    (h : HaltsInSteps tm c d n) : Turing.TM2.step tm.m d = none := …
```

**theorem** `Fronteira418.halts_stutter` (proof elided · prova elidida)

```lean
private theorem halts_stutter {tm : Turing.FinTM2} {c d : tm.Cfg} {n : ℕ}
    (h : HaltsInSteps tm c d n) : (stutterStep tm)^[n] c = d := …
```

**theorem** `Fronteira418.embedPoco_final` (proof elided · prova elidida)

```lean
private theorem embedPoco_final (c : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ)
    (hl : c.l = none) :
    embedPoco c = ⟨some .limpaPombos, c.var, c.stk⟩ := …
```

**lemma** `Fronteira418.update_limpo_entrada` (proof elided · prova elidida)

```lean
private lemma update_limpo_entrada (xs xs' : List TokPoco) (out : List Bool) (ps bs : List Unit) :
    Function.update (pocoStk xs out ps bs) .entrada xs' = pocoStk xs' out ps bs := …
```

**lemma** `Fronteira418.update_limpo_pombos` (proof elided · prova elidida)

```lean
private lemma update_limpo_pombos (xs : List TokPoco) (out : List Bool) (ps ps' bs : List Unit) :
    Function.update (pocoStk xs out ps bs) .pombos ps' = pocoStk xs out ps' bs := …
```

**lemma** `Fronteira418.update_limpo_buracos` (proof elided · prova elidida)

```lean
private lemma update_limpo_buracos (xs : List TokPoco) (out : List Bool) (ps bs bs' : List Unit) :
    Function.update (pocoStk xs out ps bs) .buracos bs' = pocoStk xs out ps bs' := …
```

**theorem** `Fronteira418.limpaPombos_steps` (proof elided · prova elidida)

```lean
private theorem limpaPombos_steps (xs : List TokPoco) (out : List Bool) (bs : List Unit) :
    ∀ (ps : List Unit) (s : Pocoσ),
      StepsN finTM2_PocoLimpo
        ⟨some .limpaPombos, s, pocoStk xs out ps bs⟩
        ⟨some .limpaBuracos, { s with hasPombo := false }, pocoStk xs out [] bs⟩
        (ps.length + 1) := …
```

**theorem** `Fronteira418.limpaBuracos_steps` (proof elided · prova elidida)

```lean
private theorem limpaBuracos_steps (xs : List TokPoco) (out : List Bool) :
    ∀ (bs : List Unit) (s : Pocoσ),
      StepsN finTM2_PocoLimpo
        ⟨some .limpaBuracos, s, pocoStk xs out [] bs⟩
        ⟨some .limpaEntrada, { s with hasBuraco := false }, pocoStk xs out [] []⟩
        (bs.length + 1) := …
```

**theorem** `Fronteira418.limpaEntrada_steps` (proof elided · prova elidida)

```lean
private theorem limpaEntrada_steps (out : List Bool) :
    ∀ (xs : List TokPoco) (s : Pocoσ),
      StepsN finTM2_PocoLimpo
        ⟨some .limpaEntrada, s, pocoStk xs out [] []⟩
        ⟨some .restaura, { s with valid := false }, pocoStk [] out [] []⟩
        (xs.length + 1) := …
```

**theorem** `Fronteira418.pocoLimpo_haltList` (proof elided · prova elidida)

```lean
private theorem pocoLimpo_haltList (out : List Bool) :
    Turing.haltList finTM2_PocoLimpo out =
      ⟨none, pocoInit, pocoStk [] out [] []⟩ := …
```

**theorem** `Fronteira418.restaura_halts` (proof elided · prova elidida)

```lean
private theorem restaura_halts (out : List Bool) (s : Pocoσ) :
    HaltsInSteps finTM2_PocoLimpo
      ⟨some .restaura, s, pocoStk [] out [] []⟩
      (Turing.haltList finTM2_PocoLimpo out) 1 := …
```

**theorem** `Fronteira418.limpeza_do_poco` (proof elided · prova elidida)

> A limpeza conserva a saída e custa um passo por símbolo, mais quatro.

```lean
theorem limpeza_do_poco (xs : List TokPoco) (out : List Bool) (ps bs : List Unit) (s : Pocoσ) :
    HaltsInSteps finTM2_PocoLimpo
      ⟨some .limpaPombos, s, pocoStk xs out ps bs⟩
      (Turing.haltList finTM2_PocoLimpo out)
      (ps.length + 1 + (bs.length + 1) + (xs.length + 1) + 1) := …
```

**def** `Fronteira418.pocoLimpoPoly`

> Polinômio da máquina limpa; `M` é a cota estática de escrita por transição.

```lean
noncomputable def pocoLimpoPoly : Polynomial ℕ :=
  Polynomial.C (6 * maxPushesPerStep finTM2_Poco + 5) * Polynomial.X +
    Polynomial.C (9 * maxPushesPerStep finTM2_Poco + 7)
```

**theorem** `Fronteira418.pocoLimpo_execucao` (proof elided · prova elidida)

> Execução integral, saída antiga e configuração final exatamente canônica.

```lean
theorem pocoLimpo_execucao (xs : List TokPoco) :
    ∃ t : ℕ,
      HaltsInSteps finTM2_PocoLimpo (initCfg finTM2_PocoLimpo xs)
        (Turing.haltList finTM2_PocoLimpo (pocoSpec xs)) t ∧
      1 ≤ t ∧ t ≤ pocoLimpoPoly.eval xs.length := …
```

**def** `Fronteira418.oPocoNaClasseDoMathlib`

> O poço inteiro habita a classe polinomial de TM2 do Mathlib.

```lean
noncomputable def oPocoNaClasseDoMathlib :
    Turing.TM2ComputableInPolyTime (id : List TokPoco → List TokPoco)
      (id : List Bool → List Bool) pocoSpec where
  tm := finTM2_PocoLimpo
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := pocoLimpoPoly
  outputsFun xs := by
    let hexec := pocoLimpo_execucao xs
    let t := Classical.choose hexec
    have ht := Classical.choose_spec hexec
    change Turing.TM2OutputsInTime finTM2_PocoLimpo (xs.map id)
      (some ((pocoSpec xs).map id)) (pocoLimpoPoly.eval xs.length)
    rw [List.map_id, List.map_id]
    exact Classical.choice (saida_no_contrato_do_mathlib finTM2_PocoLimpo xs
      (pocoSpec xs) t _ ht.1 ht.2.2)
```

### `TGLExt.Fronteira418.PombosComparacao` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosComparacao.lean)

> # Comparação do candidato PHP com a fórmula recebida

**def** `Fronteira418.comparadorFita_TM2`

> O comparador polinomial concreto no alfabeto da fita.

```lean
noncomputable def comparadorFita_TM2 :
    Turing.TM2ComputableInPolyTime (fun p : List Simbolo × List Simbolo =>
      parListas Simbolo p.1 p.2) (fun b : Bool => [b])
      (fun p : List Simbolo × List Simbolo => decide (p.1 = p.2)) :=
  listEq_computableInPolyTime Simbolo
```

**theorem** `Fronteira418.decide_codificaSoFormula` (proof elided · prova elidida)

> A igualdade das codificações é a igualdade das fórmulas crua.

```lean
theorem decide_codificaSoFormula (f g : List (List (ℕ × Bool))) :
    decide (codificaSoFormula f = codificaSoFormula g) = decide (f = g) := …
```

**theorem** `Fronteira418.comparador_montagem` (proof elided · prova elidida)

> Depois da montagem, o bit do comparador é a igualdade com o candidato cru.

```lean
theorem comparador_montagem (q : ℕ × ℕ) (f : List (List (ℕ × Bool))) :
    decide ((positivosPar q ++ negativosComFinal q) = codificaSoFormula f) =
      decide (aFormulaNaFita (phpCNF q.1 q.2) = f) := …
```

### `TGLExt.Fronteira418.PombosCusto` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosCusto.lean)

> # O tamanho dos candidatos PHP
>
> Cada cláusula de `phpCNF p b` tem no máximo `b+2` literais, e há no máximo
> `p + (p·b)²` cláusulas. A fórmula crua tem, portanto, tamanho polinomial em
> `p` e `b`. Isto mede os dados produzidos por cada candidato, não os passos de
> uma TM2.

**theorem** `Fronteira418.clausula_php_length` (proof elided · prova elidida)

> Cada cláusula PHP tem no máximo `b+2` literais.

```lean
theorem clausula_php_length (p b : ℕ) :
    ∀ C ∈ phpCNF p b, C.length ≤ b + 2 := …
```

**theorem** `Fronteira418.phpCNF_length_le` (proof elided · prova elidida)

> A fórmula PHP tem no máximo `p + (p·b)²` cláusulas.

```lean
theorem phpCNF_length_le (p b : ℕ) :
    (phpCNF p b).length ≤ p + (p * b) ^ 2 := …
```

**theorem** `Fronteira418.flatten_length_le` (proof elided · prova elidida)

> Uma lista com cláusulas de tamanho `c` tem no máximo `|φ|·c` literais.

```lean
theorem flatten_length_le {n : ℕ} (φ : CNF n) (c : ℕ)
    (h : ∀ C ∈ φ, C.length ≤ c) : φ.flatten.length ≤ φ.length * c := …
```

**theorem** `Fronteira418.flatten_aFormulaNaFita` (proof elided · prova elidida)

> A fórmula crua preserva o número total de literais.

```lean
theorem flatten_aFormulaNaFita {n : ℕ} (φ : CNF n) :
    (aFormulaNaFita φ).flatten.length = φ.flatten.length := …
```

**theorem** `Fronteira418.php_raw_flatten_le` (proof elided · prova elidida)

> O tamanho da fórmula crua produzida por um candidato é polinomial em `p,b`.

```lean
theorem php_raw_flatten_le (p b : ℕ) :
    (aFormulaNaFita (phpCNF p b)).flatten.length ≤ (p + (p * b) ^ 2) * (b + 2) := …
```

**theorem** `Fronteira418.php_raw_flatten_le_L` (proof elided · prova elidida)

> A mesma cota escrita no comprimento da entrada que limita `p,b`.

```lean
theorem php_raw_flatten_le_L (p b L : ℕ) (hp : p ≤ L) (hb : b ≤ L) :
    (aFormulaNaFita (phpCNF p b)).flatten.length ≤ (L + L ^ 4) * (L + 2) := …
```

### `TGLExt.Fronteira418.PombosDetector` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosDetector.lean)

> # Reconhecimento da forma PHP na fórmula crua
>
> `reconhecePHP f` procura `p,b ≤ L`, com `b < p`, tais que a fórmula crua seja
> exatamente `aFormulaNaFita (phpCNF p b)`, onde `L` é o comprimento da entrada.
>
> A resposta positiva é correta e já vem acompanhada da execução linear do poço.
> Neste módulo ainda não há uma cota polinomial para o custo da procura.

**theorem** `Fronteira418.length_le_codificaSoFormula` (proof elided · prova elidida)

> A fórmula crua tem no máximo tantas cláusulas quanto células da sua escrita.

```lean
theorem length_le_codificaSoFormula (f : List (List (ℕ × Bool))) :
    f.length ≤ (codificaSoFormula f).length := …
```

**theorem** `Fronteira418.pombos_le_codigo` (proof elided · prova elidida)

> O número de pombos cabe no comprimento da entrada pública.

```lean
theorem pombos_le_codigo (p b : ℕ) :
    p ≤ (codificaSoFormula (aFormulaNaFita (phpCNF p b))).length := …
```

**def** `Fronteira418.reconhecePHP`

> O reconhecedor finito da forma PHP, na entrada pública.

```lean
def reconhecePHP (f : List (List (ℕ × Bool))) : Bool :=
  let L := (codificaSoFormula f).length
  (List.range (L + 1)).any fun p =>
    (List.range (L + 1)).any fun b =>
      decide (b < p) && decide (aFormulaNaFita (phpCNF p b) = f)
```

**theorem** `Fronteira418.dados_de_reconhecePHP` (proof elided · prova elidida)

> Toda resposta positiva contém os parâmetros e a igualdade com a fórmula.

```lean
theorem dados_de_reconhecePHP (f : List (List (ℕ × Bool))) (h : reconhecePHP f = true) :
    ∃ p b : ℕ, b < p ∧ aFormulaNaFita (phpCNF p b) = f := …
```

**theorem** `Fronteira418.decideSAT_de_reconhecePHP` (proof elided · prova elidida)

> O reconhecedor não dá falso positivo: a resposta é `decideSAT = false`.

```lean
theorem decideSAT_de_reconhecePHP (f : List (List (ℕ × Bool))) (h : reconhecePHP f = true) :
    decideSAT f = false := …
```

**theorem** `Fronteira418.reconhecePHP_da_familia` (proof elided · prova elidida)

> A forma PHP é sempre reconhecida na sua própria entrada pública.

```lean
theorem reconhecePHP_da_familia (p b : ℕ) (h : b < p) :
    reconhecePHP (aFormulaNaFita (phpCNF p b)) = true := …
```

**theorem** `Fronteira418.execucao_de_reconhecePHP` (proof elided · prova elidida)

> O reconhecimento positivo já produz a execução linear do poço, com o bit da
> fórmula pública.

```lean
theorem execucao_de_reconhecePHP (f : List (List (ℕ × Bool))) (h : reconhecePHP f = true) :
    ∃ p b : ℕ, ∃ k : ℕ, ∃ c : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ,
      HaltsInSteps finTM2_Poco (initCfg finTM2_Poco (tokensPoco p b)) c k ∧
      c.stk PocoK.saida = codificaSaida (decideSAT f) ∧
      1 ≤ k ∧ k ≤ 2 * (p + b) + 3 := …
```

### `TGLExt.Fronteira418.PombosEscritorTM2` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosEscritorTM2.lean)

> # O escritor dos tokens do poço, como TM2 polinomial
>
> O macro verificado `boundedLoop_computableInPolyTime` compila um corpo local que
> emite um bloco de pombo para `false` e um clique de buraco para `true`.
> Na entrada `p` marcadores negativos seguidos de `b` positivos, a saída é
> exatamente `tokensPoco p b`.

**def** `Fronteira418.corpoTokens`

> Corpo local do escritor de tokens.

```lean
def corpoTokens : LoopBody Bool TokPoco where
  emit := fun bit => if bit then [TokPoco.cliqueBuraco] else [TokPoco.blocoPombo]
  cost := fun _ => 1
  emit_length_le_cost := by intro bit; cases bit <;> simp
```

**def** `Fronteira418.escreveTokens`

> O algoritmo que o macro executa.

```lean
def escreveTokens (input : List Bool) : List TokPoco := input.flatMap corpoTokens.emit
```

**def** `Fronteira418.escreveTokens_TM2`

> O escritor é uma TM2 concreta, polinomial no contrato do Mathlib.

```lean
def escreveTokens_TM2 : Turing.TM2ComputableInPolyTime id id escreveTokens := by
  change Turing.TM2ComputableInPolyTime id id
    (fun input : List Bool => input.flatMap corpoTokens.emit)
  exact boundedLoop_computableInPolyTime corpoTokens
```

**def** `Fronteira418.marcadosPHP`

> A entrada unária que marca `p` pombos e `b` buracos.

```lean
def marcadosPHP (p b : ℕ) : List Bool := List.replicate p false ++ List.replicate b true
```

**theorem** `Fronteira418.escreve_pombos` (proof elided · prova elidida)

```lean
theorem escreve_pombos : ∀ p : ℕ, escreveTokens (List.replicate p false) = tokensPombos p := …
```

**theorem** `Fronteira418.escreve_buracos` (proof elided · prova elidida)

```lean
theorem escreve_buracos : ∀ b : ℕ, escreveTokens (List.replicate b true) = tokensBuracos b := …
```

**theorem** `Fronteira418.escreveTokens_marcadosPHP` (proof elided · prova elidida)

> A saída da TM2 sobre a entrada marcada é a palavra esperada pelo poço.

```lean
theorem escreveTokens_marcadosPHP (p b : ℕ) :
    escreveTokens (marcadosPHP p b) = tokensPoco p b := …
```

**theorem** `Fronteira418.marcadosPHP_length` (proof elided · prova elidida)

> O tamanho da entrada marcada é `p+b`.

```lean
theorem marcadosPHP_length (p b : ℕ) : (marcadosPHP p b).length = p + b := …
```

### `TGLExt.Fronteira418.PombosFechamento` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosFechamento.lean)

> # Fechamento polinomial da família PHP
>
> O contrato é sobre o subtipo das fórmulas que são literalmente `phpCNF p b`
> com `b < p`. Nenhuma conclusão sobre fórmulas arbitrárias é extraída daí.

**def** `Fronteira418.PHPInput`

> Uma fórmula crua que pertence literalmente à família PHP.

```lean
def PHPInput := { f : List (List (ℕ × Bool)) //
  ∃ p b : ℕ, b < p ∧ f = aFormulaNaFita (phpCNF p b) }
```

**def** `Fronteira418.phpInputEncoding`

> Codificação pública da fórmula na fita.

```lean
def phpInputEncoding (v : PHPInput) : List Simbolo := codificaSoFormula v.1
```

**theorem** `Fronteira418.pocoViaParser_valid` (proof elided · prova elidida)

> A execução do parser e do poço tem o bit público em toda instância do subtipo.

```lean
theorem pocoViaParser_valid (v : PHPInput) :
    algoritmoPHPmarcado (parseRawSpec (codificaSoFormula v.1)) = codificaSaida (decideSAT v.1) := …
```

**def** `Fronteira418.phpDecide_TM2`

> Uma única TM2 polinomial decide toda a família PHP no contrato do Mathlib.

```lean
noncomputable def phpDecide_TM2 :
    Turing.TM2ComputableInPolyTime phpInputEncoding (fun b : Bool => [b])
      (fun v => decideSAT v.1) where
  tm := pocoViaParser_TM2.tm
  inputAlphabet := pocoViaParser_TM2.inputAlphabet
  outputAlphabet := pocoViaParser_TM2.outputAlphabet
  time := pocoViaParser_TM2.time
  outputsFun v := by
    have h := pocoViaParser_TM2.outputsFun (codificaSoFormula v.1)
    rw [pocoViaParser_valid v] at h
    exact h
```

### `TGLExt.Fronteira418.PombosModuloTick` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosModuloTick.lean)

> # Incremento modular por contador regressivo
>
> `counter₁` guarda `r`, `counter₂` guarda `b-r`, e `counter₃` preserva `b`.
> Um passo incrementa `r`. No envolvente, a base é copiada para o contador
> regressivo e depois restaurada usando `work₁`. O prazo uniforme é `6b+4`.

**inductive** `Fronteira418.ModTickLabel`

```lean
inductive ModTickLabel : Type
  | inicio | decide | decideWrap | incDepois | limpaRes | copiaBase | guardaBase | incConta
  | restauraBase | incBase | pronto
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.modTickProgram`

> Programa do incremento modular, sem entrada nem saída.

```lean
def modTickProgram : Program Unit Unit where
  Label := ModTickLabel
  main := .inicio
  op
    | .inicio => .inc₁ .decide
    | .decide => .dec₂ .limpaRes .decideWrap
    | .decideWrap => .dec₂ .limpaRes .incDepois
    | .incDepois => .inc₂ .pronto
    | .limpaRes => .dec₁ .copiaBase .limpaRes
    | .copiaBase => .dec₃ .restauraBase .guardaBase
    | .guardaBase => .pushWork₁ () .incConta
    | .incConta => .inc₂ .copiaBase
    | .restauraBase => .popWork₁ .pronto (fun _ => .incBase)
    | .incBase => .inc₃ .restauraBase
    | .pronto => .halt
```

**def** `Fronteira418.modCfg`

> Configuração com apenas os três contadores e o backup de base.

```lean
def modCfg (label : ModTickLabel) (buffer : Option Unit) (test : Bool)
    (res conta base : List Unit) (backup : List Unit) : BuilderCfg modTickProgram where
  label := some label
  buffer₁ := buffer
  buffer₂ := none
  test := test
  input := []
  output := []
  work₁ := backup
  work₂ := []
  counter₁ := res
  counter₂ := conta
  counter₃ := base
```

**def** `Fronteira418.modDone`

> Configuração parada com os valores persistidos nos contadores.

```lean
def modDone (res conta base : List Unit) : BuilderCfg modTickProgram where
  label := none
  buffer₁ := none
  buffer₂ := none
  test := false
  input := []
  output := []
  work₁ := []
  work₂ := []
  counter₁ := res
  counter₂ := conta
  counter₃ := base
```

**abbrev** `Fronteira418.modTick`

```lean
abbrev modTick : Option (BuilderCfg modTickProgram) → Option (BuilderCfg modTickProgram) :=
  flip Option.bind (step modTickProgram)
```

**theorem** `Fronteira418.replicate_unit_append_cons` (proof elided · prova elidida)

> Normalização de listas de unidades entre acumuladores.

```lean
theorem replicate_unit_append_cons (q : ℕ) (xs : List Unit) :
    List.replicate q () ++ () :: xs = () :: (List.replicate q () ++ xs) := …
```

**theorem** `Fronteira418.limpaRes_eval` (proof elided · prova elidida)

> Drenagem do resíduo no envolvente.

```lean
theorem limpaRes_eval :
    ∀ (q : ℕ) (test : Bool) (conta base backup : List Unit),
      modTick^[q + 1]
        (some (modCfg .limpaRes none test (List.replicate q ()) conta base backup)) =
      some (modCfg .copiaBase none false [] conta base backup) := …
```

**theorem** `Fronteira418.copiaBase_eval` (proof elided · prova elidida)

> Cópia de uma base positiva para o contador regressivo.

```lean
theorem copiaBase_eval :
    ∀ (q : ℕ) (buffer : Option Unit) (test : Bool) (conta backup : List Unit),
      modTick^[3 * (q + 1) + 1]
        (some (modCfg .copiaBase buffer test [] conta (List.replicate (q + 1) ()) backup)) =
      some (modCfg .restauraBase buffer false [] (List.replicate (q + 1) () ++ conta) []
        (List.replicate (q + 1) () ++ backup)) := …
```

**theorem** `Fronteira418.restauraBase_eval` (proof elided · prova elidida)

> Restauração da base a partir do backup, incluindo o `halt` final.

```lean
theorem restauraBase_eval :
    ∀ (q : ℕ) (buffer : Option Unit) (test : Bool) (conta base : List Unit),
      modTick^[2 * q + 2]
        (some (modCfg .restauraBase buffer test [] conta base (List.replicate q ()))) =
      some (modDone [] conta (List.replicate q () ++ base)) := …
```

**theorem** `Fronteira418.modTick_sem_envolvente` (proof elided · prova elidida)

> Incremento sem envolvente: cinco transições.

```lean
theorem modTick_sem_envolvente (r b : ℕ) (h : r + 1 < b) :
    modTick^[5]
      (some (modCfg .inicio none false (List.replicate r ()) (List.replicate (b - r) ())
        (List.replicate b ()) [])) =
    some (modDone (List.replicate (r + 1) ()) (List.replicate (b - (r + 1)) ())
      (List.replicate b ())) := …
```

**def** `Fronteira418.modTick_eval`

> O incremento modular completo, com prazo uniforme e base preservada.

```lean
def modTick_eval (r b : ℕ) (h : r < b) :
    EvalsToInTime (step modTickProgram)
      (modCfg .inicio none false (List.replicate r ()) (List.replicate (b - r) ())
        (List.replicate b ()) [])
      (some (modDone (List.replicate ((r + 1) % b) ())
        (List.replicate (b - (r + 1) % b) ()) (List.replicate b ()))) (6 * b + 8) := …
```

### `TGLExt.Fronteira418.PombosMontagem` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosMontagem.lean)

> # Montagem do candidato PHP completo
>
> Os positivos não carregam mais `fimF`. Dada uma TM2 para os negativos seguidos
> de `[fimF, sep]`, o combinador de mesma entrada produz a codificação pública do
> candidato, sem duplicação informal da fita.

**def** `Fronteira418.entradaPHP`

> Entrada unária marcada de um par `(p,b)`.

```lean
def entradaPHP (q : ℕ × ℕ) : List Bool := marcadosPHP q.1 q.2
```

**def** `Fronteira418.positivosPar`

> Saída positiva de um par `(p,b)`.

```lean
def positivosPar (q : ℕ × ℕ) : List Simbolo := blocosPositivosCodificados q.1 q.2
```

**def** `Fronteira418.positivosPar_TM2`

> A máquina dos positivos com a entrada reindexada por `(p,b)`.

```lean
noncomputable def positivosPar_TM2 :
    Turing.TM2ComputableInPolyTime entradaPHP id positivosPar where
  tm := positivos_computableInPolyTime.tm
  inputAlphabet := positivos_computableInPolyTime.inputAlphabet
  outputAlphabet := positivos_computableInPolyTime.outputAlphabet
  time := positivos_computableInPolyTime.time
  outputsFun q := by
    simpa [entradaPHP, positivosPar, positivosProgram_marcadosPHP] using
      positivos_computableInPolyTime.outputsFun (marcadosPHP q.1 q.2)
```

**def** `Fronteira418.negativosComFinal`

> Os negativos e os dois terminadores da entrada pública.

```lean
def negativosComFinal (q : ℕ × ℕ) : List Simbolo :=
  (negativosPHPSerial q.1 q.2).flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep]
```

**def** `Fronteira418.simboloPar`

> Código de dois símbolos para o alfabeto finito da fita.

```lean
def simboloPar : Simbolo → UnaryFrameSym × UnaryFrameSym
  | .tick => (.tick, .tick)
  | .litT => (.tick, .separator)
  | .litF => (.tick, .frameEnd)
  | .fimC => (.separator, .tick)
  | .fimF => (.separator, .separator)
  | .sep => (.separator, .frameEnd)
  | .um => (.frameEnd, .tick)
  | .zero => (.frameEnd, .separator)
```

**def** `Fronteira418.simboloDePar`

> Decodificador com um fallback fora das oito imagens.

```lean
def simboloDePar : UnaryFrameSym → UnaryFrameSym → Simbolo
  | .tick, .tick => .tick
  | .tick, .separator => .litT
  | .tick, .frameEnd => .litF
  | .separator, .tick => .fimC
  | .separator, .separator => .fimF
  | .separator, .frameEnd => .sep
  | .frameEnd, .tick => .um
  | .frameEnd, .separator => .zero
  | _, _ => .tick
```

**theorem** `Fronteira418.simboloDePar_simboloPar` (proof elided · prova elidida)

```lean
theorem simboloDePar_simboloPar (s : Simbolo) :
    simboloDePar (simboloPar s).1 (simboloPar s).2 = s := …
```

**def** `Fronteira418.montaCandidatoPHP`

> A montagem, parametrizada apenas pela máquina ainda ausente dos negativos.

```lean
noncomputable def montaCandidatoPHP
    (M₂ : Turing.TM2ComputableInPolyTime entradaPHP id negativosComFinal) :
    Turing.TM2ComputableInPolyTime entradaPHP id
      (fun q => positivosPar q ++ negativosComFinal q) :=
  fixedPairSameInputConcat_computableInPolyTime
    simboloPar simboloDePar simboloDePar_simboloPar positivosPar_TM2 M₂
```

**theorem** `Fronteira418.montagem_serial` (proof elided · prova elidida)

> A concatenação é a codificação pública exata do candidato PHP.

```lean
theorem montagem_serial (q : ℕ × ℕ) :
    positivosPar q ++ negativosComFinal q =
      codificaSoFormula (aFormulaNaFita (phpCNF q.1 q.2)) := …
```

### `TGLExt.Fronteira418.PombosNegativosSerial` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosNegativosSerial.lean)

> # Forma serial dos pares negativos PHP
>
> Os pares são percorridos em `List.range (p·b)` nas duas coordenadas. Um par
> entra exatamente quando os restos módulo `b` coincidem. A prova preserva a
> ordem e a saída crua de `phpCNF`.

**theorem** `Fronteira418.finRange_val` (proof elided · prova elidida)

> Os índices de `Fin n`, vistos como naturais, são `List.range n`.

```lean
theorem finRange_val (n : ℕ) : (List.finRange n).map Fin.val = List.range n := …
```

**theorem** `Fronteira418.map_product` (proof elided · prova elidida)

> O produto de listas comuta com o mapa das duas coordenadas.

```lean
theorem map_product {α β γ δ : Type} (f : α → γ) (g : β → δ) :
    ∀ (xs : List α) (ys : List β),
      (xs ×ˢ ys).map (Prod.map f g) = (xs.map f) ×ˢ (ys.map g) := …
```

**theorem** `Fronteira418.compPHP_val_mod` (proof elided · prova elidida)

> O resto da componente de buraco é o resto do índice na fita.

```lean
theorem compPHP_val_mod {p b : ℕ} (x : Fin (p * b)) :
    (compPHP x).val = x.val % b := …
```

**def** `Fronteira418.paresNegativosSerial`

> Pares negativos sobre índices naturais, com restos comparados.

```lean
def paresNegativosSerial (n b : ℕ) : List (List (ℕ × Bool)) :=
  ((List.range n) ×ˢ (List.range n)).filterMap fun uv =>
    if uv.1 % b = uv.2 % b then some [(uv.1, false), (uv.2, false)] else none
```

**theorem** `Fronteira418.negativosPHPSerial_eq` (proof elided · prova elidida)

> A forma serial é literalmente a parte negativa crua original.

```lean
theorem negativosPHPSerial_eq (p b : ℕ) :
    negativosPHPSerial p b = paresNegativosSerial (p * b) b := …
```

### `TGLExt.Fronteira418.PombosNoPoco` · v419 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosNoPoco.lean)

> # A casa dos pombos no poço
>
> O certificado positivo/disjunto/negativo com `b < p` implica `UNSAT` e, na
> fita crua, `decideSAT = false`. A codificação em tokens tem `p` blocos de
> pombo e `b` cliques de buraco. A máquina real do poço entrega esse veredito
> em tempo linear no número de tokens.
>
> Este módulo não supõe que a codificação em tokens seja `codificaSoFormula`.
> A ponte entre essas duas entradas permanece fora do enunciado.

**structure** `Fronteira418.CertificadoPombo`

> Uma CNF com a forma certificada da casa dos pombos.

```lean
structure CertificadoPombo {n : ℕ} (φ : CNF n) where
  p : ℕ
  b : ℕ
  bloco : Fin p → Clausula n
  comp : Fin n → Fin b
  mem : ∀ i, bloco i ∈ φ
  positivo : ∀ i, ∀ l ∈ bloco i, l.pos = true
  disj : ∀ i j, ∀ l ∈ bloco i, ∀ l' ∈ bloco j, l.var = l'.var → i = j
  neg : ∀ u v : Fin n, u ≠ v → comp u = comp v →
    ([⟨u, false⟩, ⟨v, false⟩] : Clausula n) ∈ φ
  menor : b < p
```

**theorem** `Fronteira418.pombo_sem_nome` (proof elided · prova elidida)

> O certificado da forma mata a fórmula.

```lean
theorem pombo_sem_nome {n : ℕ} (φ : CNF n) (H : CertificadoPombo φ) : ¬ SAT φ := …
```

**theorem** `Fronteira418.decideSAT_pombo_false` (proof elided · prova elidida)

> O bit da fórmula crua correspondente é `false`.

```lean
theorem decideSAT_pombo_false {n : ℕ} (φ : CNF n) (H : CertificadoPombo φ) :
    decideSAT (aFormulaNaFita φ) = false := …
```

**def** `Fronteira418.tokensPombos`

> Os `p` blocos de pombo.

```lean
def tokensPombos (p : ℕ) : List TokPoco := List.replicate p .blocoPombo
```

**def** `Fronteira418.tokensBuracos`

> Os `b` cliques de buraco.

```lean
def tokensBuracos (b : ℕ) : List TokPoco := List.replicate b .cliqueBuraco
```

**def** `Fronteira418.tokensPoco`

> A palavra lida pela máquina do poço.

```lean
def tokensPoco (p b : ℕ) : List TokPoco := tokensPombos p ++ tokensBuracos b
```

**theorem** `Fronteira418.countP_append` (proof elided · prova elidida)

```lean
theorem countP_append : ∀ (xs ys : List TokPoco),
    pocoCountP (xs ++ ys) = pocoCountP xs + pocoCountP ys := …
```

**theorem** `Fronteira418.countH_append` (proof elided · prova elidida)

```lean
theorem countH_append : ∀ (xs ys : List TokPoco),
    pocoCountH (xs ++ ys) = pocoCountH xs + pocoCountH ys := …
```

**theorem** `Fronteira418.valid_append` (proof elided · prova elidida)

```lean
theorem valid_append : ∀ (xs ys : List TokPoco),
    pocoAllValid (xs ++ ys) = (pocoAllValid xs && pocoAllValid ys) := …
```

**theorem** `Fronteira418.countP_tokensPombos` (proof elided · prova elidida)

```lean
theorem countP_tokensPombos : ∀ p : ℕ, pocoCountP (tokensPombos p) = p := …
```

**theorem** `Fronteira418.countP_tokensBuracos` (proof elided · prova elidida)

```lean
theorem countP_tokensBuracos : ∀ b : ℕ, pocoCountP (tokensBuracos b) = 0 := …
```

**theorem** `Fronteira418.countH_tokensPombos` (proof elided · prova elidida)

```lean
theorem countH_tokensPombos : ∀ p : ℕ, pocoCountH (tokensPombos p) = 0 := …
```

**theorem** `Fronteira418.countH_tokensBuracos` (proof elided · prova elidida)

```lean
theorem countH_tokensBuracos : ∀ b : ℕ, pocoCountH (tokensBuracos b) = b := …
```

**theorem** `Fronteira418.valid_tokensPombos` (proof elided · prova elidida)

```lean
theorem valid_tokensPombos : ∀ p : ℕ, pocoAllValid (tokensPombos p) = true := …
```

**theorem** `Fronteira418.valid_tokensBuracos` (proof elided · prova elidida)

```lean
theorem valid_tokensBuracos : ∀ b : ℕ, pocoAllValid (tokensBuracos b) = true := …
```

**theorem** `Fronteira418.tokensPoco_contagens` (proof elided · prova elidida)

> A codificação tem exatamente `p` pombos, `b` buracos e é válida.

```lean
theorem tokensPoco_contagens (p b : ℕ) :
    pocoCountP (tokensPoco p b) = p ∧ pocoCountH (tokensPoco p b) = b ∧
      pocoAllValid (tokensPoco p b) = true := …
```

**theorem** `Fronteira418.tokensPoco_recusa` (proof elided · prova elidida)

> Com menos buracos que pombos, o veredito do poço é `false`.

```lean
theorem tokensPoco_recusa (p b : ℕ) (h : b < p) : pocoSpecBool (tokensPoco p b) = false := …
```

**theorem** `Fronteira418.pombo_no_poco_execucao` (proof elided · prova elidida)

> Execução real da máquina do poço para a fórmula certificada: saída
> `decideSAT = false`, com prazo `2 · |tokens| + 3`.

```lean
theorem pombo_no_poco_execucao {n : ℕ} (φ : CNF n) (H : CertificadoPombo φ) :
    ∃ k : ℕ, ∃ c : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ,
      HaltsInSteps finTM2_Poco (initCfg finTM2_Poco (tokensPoco H.p H.b)) c k ∧
      c.stk PocoK.saida = codificaSaida (decideSAT (aFormulaNaFita φ)) ∧
      1 ≤ k ∧ k ≤ pocoPoly.eval (tokensPoco H.p H.b).length := …
```

### `TGLExt.Fronteira418.PombosPHP` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosPHP.lean)

> # A família tipada dos pombos, com a diagonal, pelo produto finito
>
> Cada variável de `Fin (p·b)` é o par `(i,j)` por `finProdFinEquiv`: o pombo
> `i` ocupa o buraco `j`. A fórmula contém um bloco positivo por pombo e os pares negativos ordenados dentro de cada buraco,
> inclusive o par diagonal de cada variável consigo mesma: com a diagonal, a família não é a casa dos
> pombos de Haken, que está tipada à parte (`phpVerdadeira`). Com `b < p`, o certificado é
> construído, o reconhecedor booleano passa e a máquina do poço executa o bit.
>
> A ordem de ambos os pares negativos está incluída, como pede o certificado.

**instance** `(instance)`

```lean
local instance {n : ℕ} : DecidableEq (Literal n) := fun a b => by
  cases a with
  | mk i s =>
    cases b with
    | mk j t =>
      exact decidable_of_iff (i = j ∧ s = t) (by simp)
```

**def** `Fronteira418.varPHP`

> A variável do pombo `i` no buraco `j`.

```lean
def varPHP {p b : ℕ} (i : Fin p) (j : Fin b) : Fin (p * b) :=
  finProdFinEquiv (i, j)
```

**def** `Fronteira418.compPHP`

> O buraco de uma variável.

```lean
def compPHP {p b : ℕ} (x : Fin (p * b)) : Fin b :=
  (finProdFinEquiv.symm x).2
```

**def** `Fronteira418.blocoPHP`

> O bloco positivo do pombo `i`: algum buraco tem de ser ocupado.

```lean
def blocoPHP {p b : ℕ} (i : Fin p) : Clausula (p * b) :=
  List.ofFn fun j : Fin b => ⟨varPHP i j, true⟩
```

**def** `Fronteira418.parNegativoPHP`

> O par negativo: duas variáveis não podem ser verdadeiras juntas.

```lean
def parNegativoPHP {p b : ℕ} (u v : Fin (p * b)) : Clausula (p * b) :=
  [⟨u, false⟩, ⟨v, false⟩]
```

**def** `Fronteira418.phpCNF`

> A família tipada: blocos positivos e todos os pares negativos dentro de cada buraco,
> inclusive o par diagonal de cada variável consigo mesma; não é a casa dos pombos de Haken
> (`phpVerdadeira`).

```lean
def phpCNF (p b : ℕ) : CNF (p * b) :=
  (List.ofFn fun i : Fin p => blocoPHP i) ++
    (((List.finRange (p * b)) ×ˢ (List.finRange (p * b))).filterMap fun uv =>
      if compPHP uv.1 = compPHP uv.2 then some (parNegativoPHP uv.1 uv.2) else none)
```

**def** `Fronteira418.certificadoPHP`

> O certificado da família PHP, construído da própria fórmula.

```lean
def certificadoPHP (p b : ℕ) (h : b < p) : CertificadoPombo (phpCNF p b) := {
  p := p
  b := b
  bloco := blocoPHP
  comp := compPHP
  mem := by
    intro i
    unfold phpCNF
    rw [List.mem_append]
    exact Or.inl (List.mem_ofFn.mpr ⟨i, rfl⟩)
  positivo := by
    intro i l hl
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hl
    rfl
  disj := by
    intro i j l hl l' hl' hvar
    obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hl
    obtain ⟨a', rfl⟩ := List.mem_ofFn.mp hl'
    change finProdFinEquiv (i, a) = finProdFinEquiv (j, a') at hvar
    have hpair : (i, a) = (j, a') := finProdFinEquiv.injective hvar
    exact congrArg Prod.fst hpair
  neg := by
    intro u v _ hcomp
    unfold phpCNF
    rw [List.mem_append]
    refine Or.inr (List.mem_filterMap.mpr ⟨(u, v), ?_, ?_⟩)
    · exact List.mem_product.mpr ⟨List.mem_finRange u, List.mem_finRange v⟩
    · simp [hcomp, parNegativoPHP]
  menor := h
```

**theorem** `Fronteira418.validaPHP` (proof elided · prova elidida)

> O reconhecedor booleano da família PHP passa.

```lean
theorem validaPHP (p b : ℕ) (h : b < p) :
    validaCertificado (phpCNF p b) p b blocoPHP compPHP = true := …
```

**theorem** `Fronteira418.php_sem_nome` (proof elided · prova elidida)

> A família tipada com menos buracos que pombos não tem Nome.

```lean
theorem php_sem_nome (p b : ℕ) (h : b < p) : ¬ SAT (phpCNF p b) := …
```

**theorem** `Fronteira418.decideSAT_php` (proof elided · prova elidida)

> O bit público da família tipada com `b < p` é falso.

```lean
theorem decideSAT_php (p b : ℕ) (h : b < p) :
    decideSAT (aFormulaNaFita (phpCNF p b)) = false := …
```

**theorem** `Fronteira418.php_no_poco_execucao` (proof elided · prova elidida)

> A máquina real do poço, lendo os `p + b` símbolos do poço (não a fórmula), escreve, com `b < p`, o bit da família tipada em tempo linear no número de símbolos; a ponte com a codificação da fita fica fora do enunciado.

```lean
theorem php_no_poco_execucao (p b : ℕ) (h : b < p) :
    ∃ k : ℕ, ∃ c : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ,
      HaltsInSteps finTM2_Poco (initCfg finTM2_Poco (tokensPoco p b)) c k ∧
      c.stk PocoK.saida = codificaSaida (decideSAT (aFormulaNaFita (phpCNF p b))) ∧
      1 ≤ k ∧ k ≤ pocoPoly.eval (tokensPoco p b).length := …
```

**theorem** `Fronteira418.tokensPHP_length` (proof elided · prova elidida)

> O tamanho da palavra do poço é `p + b`.

```lean
theorem tokensPHP_length (p b : ℕ) : (tokensPoco p b).length = p + b := …
```

**theorem** `Fronteira418.php_prazo_explicito` (proof elided · prova elidida)

> O prazo explícito da família PHP: `2·(p+b)+3`.

```lean
theorem php_prazo_explicito (p b : ℕ) :
    pocoPoly.eval (tokensPoco p b).length = 2 * (p + b) + 3 := …
```

### `TGLExt.Fronteira418.PombosParesPipeline` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosParesPipeline.lean)

> # Da entrada PHP marcada à corrente completa de pares

**def** `Fronteira418.paresPHP`

> Produto do relógio PHP seguido do enumerador polinomial.

```lean
def paresPHP (input : List Bool) : List UnaryFrameSym :=
  paresUnariosOutput (relogioProdutoPHP input)
```

**def** `Fronteira418.paresPHP_TM2`

> Uma única TM2 polinomial produz todos os pares da entrada marcada.

```lean
noncomputable def paresPHP_TM2 : Turing.TM2ComputableInPolyTime id id paresPHP := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    relogioProdutoPHP_TM2 paresUnarios_TM2
  change Turing.TM2ComputableInPolyTime id id
    (fun input => paresUnariosOutput (relogioProdutoPHP input))
  exact Classical.choice composed
```

**theorem** `Fronteira418.blocoPares_eq_ranges` (proof elided · prova elidida)

> `blocoPares` é a dupla corrente de ranges, com índices naturais.

```lean
theorem blocoPares_eq_ranges (n start p : ℕ) :
    blocoPares n start p =
      (List.range p).flatMap fun u =>
        (List.range n).flatMap fun v => parUnario (start + u) v := …
```

**theorem** `Fronteira418.paresUnariosOutput_eq_product` (proof elided · prova elidida)

> A saída completa é a codificação do produto cartesiano na ordem original.

```lean
theorem paresUnariosOutput_eq_product (n : ℕ) :
    paresUnariosOutput (List.replicate n ()) =
      ((List.range n) ×ˢ (List.range n)).flatMap fun uv => parUnario uv.1 uv.2 := …
```

**theorem** `Fronteira418.paresPHP_marcadosPHP` (proof elided · prova elidida)

> Na entrada PHP, a corrente contém exatamente os pares de `0` a `p·b-1`.

```lean
theorem paresPHP_marcadosPHP (p b : ℕ) :
    paresPHP (marcadosPHP p b) =
      ((List.range (p * b)) ×ˢ (List.range (p * b))).flatMap fun uv =>
        parUnario uv.1 uv.2 := …
```

### `TGLExt.Fronteira418.PombosPipelineTM2` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosPipelineTM2.lean)

> # Escritor e poço como uma única TM2
>
> A composição verificada liga a entrada unária marcada `p` vezes `false` e `b`
> vezes `true` à saída booleana do poço limpo. Em toda a família PHP com `b < p`,
> a saída é o bit público `decideSAT = false`.

**def** `Fronteira418.algoritmoPHPmarcado`

> O algoritmo completo sobre a entrada marcada.

```lean
def algoritmoPHPmarcado (input : List Bool) : List Bool := pocoSpec (escreveTokens input)
```

**def** `Fronteira418.pombosMarcados_TM2`

> Uma única TM2 polinomial escreve os tokens e executa o poço normalizado.

```lean
noncomputable def pombosMarcados_TM2 :
    Turing.TM2ComputableInPolyTime id id algoritmoPHPmarcado := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    escreveTokens_TM2 oPocoNaClasseDoMathlib
  change Turing.TM2ComputableInPolyTime id id (fun x => pocoSpec (escreveTokens x))
  exact Classical.choice composed
```

**theorem** `Fronteira418.algoritmoPHPmarcado_marcadosPHP` (proof elided · prova elidida)

> A composição recebe exatamente os tokens esperados.

```lean
theorem algoritmoPHPmarcado_marcadosPHP (p b : ℕ) :
    algoritmoPHPmarcado (marcadosPHP p b) = [pocoSpecBool (tokensPoco p b)] := …
```

**theorem** `Fronteira418.pombosMarcados_realizam_decideSAT` (proof elided · prova elidida)

> Na família PHP a máquina composta realiza o bit da fórmula pública.

```lean
theorem pombosMarcados_realizam_decideSAT (p b : ℕ) (h : b < p) :
    algoritmoPHPmarcado (marcadosPHP p b) =
      codificaSaida (decideSAT (aFormulaNaFita (phpCNF p b))) := …
```

**def** `Fronteira418.pombosMarcados_prazo`

> O prazo da composição é o polinômio fornecido pelo teorema de composição.

```lean
def pombosMarcados_prazo (p b : ℕ) (h : b < p) :
    Turing.TM2OutputsInTime pombosMarcados_TM2.tm
      ((marcadosPHP p b).map pombosMarcados_TM2.inputAlphabet.invFun)
      (some ((codificaSaida (decideSAT (aFormulaNaFita (phpCNF p b)))).map
        pombosMarcados_TM2.outputAlphabet.invFun))
      (pombosMarcados_TM2.time.eval (p + b)) := by
  simpa only [id_eq, List.length_map, marcadosPHP_length,
    pombosMarcados_realizam_decideSAT p b h] using
      pombosMarcados_TM2.outputsFun (marcadosPHP p b)
```

### `TGLExt.Fronteira418.PombosPositivosCota` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/PombosPositivosCota.lean)

> # Cota polinomial e compilação dos positivos PHP

**theorem** `Fronteira418.interiorSteps_le` (proof elided · prova elidida)

> Cota linear do laço interno quando todo índice usado é no máximo `N`.

```lean
theorem interiorSteps_le (base k N : ℕ) (h : base + k ≤ N) :
    interiorSteps base k ≤ 1 + k * (5 * N + 6) := …
```

**theorem** `Fronteira418.preparaSteps_le` (proof elided · prova elidida)

> Cota da preparação antes da restauração dos pombos.

```lean
theorem preparaSteps_le (p b : ℕ) : preparaSteps p b ≤ 1 + p * (5 * b + 4) := …
```

**theorem** `Fronteira418.exteriorSteps_le` (proof elided · prova elidida)

> Cota de todo o laço externo com um teto comum `N` para os índices.

```lean
theorem exteriorSteps_le (p b N : ℕ) (h : p * b ≤ N) :
    exteriorSteps p b ≤ b + 3 + p * (b + 1 + (1 + b * (5 * N + 6) + 2)) := …
```

**def** `Fronteira418.positivosPoly`

> Polinômio quartico, folgado para todas as fases e para a limpeza.

```lean
noncomputable def positivosPoly : Polynomial ℕ := 100 * (Polynomial.X + 1) ^ 4
```

**theorem** `Fronteira418.positivosInputSteps_le` (proof elided · prova elidida)

> A cota quartica depende apenas do comprimento da entrada.

```lean
theorem positivosInputSteps_le (input : List Bool) :
    positivosInputSteps input ≤ positivosPoly.eval input.length := …
```

**theorem** `Fronteira418.positivos_builderOutputs` (proof elided · prova elidida)

> Execução independente do construtor, com a contagem total.

```lean
theorem positivos_builderOutputs :
    BuilderOutputs positivosProgram positivosInputOutput positivosInputSteps := …
```

**theorem** `Fronteira418.positivos_outputs` (proof elided · prova elidida)

> A mesma execução transportada para a TM2 compilada.

```lean
theorem positivos_outputs :
    Outputs positivosProgram positivosInputOutput positivosInputSteps := …
```

**def** `Fronteira418.positivos_polyBound`

> Envelope polinomial usado pelo contrato do Mathlib.

```lean
noncomputable def positivos_polyBound : PolyBound positivosInputSteps where
  polynomial := positivosPoly
  bound := positivosInputSteps_le
```

**def** `Fronteira418.positivos_computableInPolyTime`

> O gerador dos positivos é uma TM2 polinomial concreta.

```lean
noncomputable def positivos_computableInPolyTime :
    Turing.TM2ComputableInPolyTime id id positivosInputOutput :=
  ComputableInPolyTime positivosProgram positivosInputOutput positivosInputSteps
    positivos_outputs positivos_polyBound
```

**def** `Fronteira418.positivos_TM2_marcadosPHP`

> Na entrada PHP marcada, a TM2 entrega a fórmula positiva no prazo quartico.

```lean
def positivos_TM2_marcadosPHP (p b : ℕ) :
    Turing.TM2OutputsInTime positivos_computableInPolyTime.tm
      ((marcadosPHP p b).map positivos_computableInPolyTime.inputAlphabet.invFun)
      (some ((blocosPositivosCodificados p b).map
        positivos_computableInPolyTime.outputAlphabet.invFun))
      (positivos_computableInPolyTime.time.eval (p + b)) := by
  simpa only [id_eq, positivosProgram_marcadosPHP, marcadosPHP_length] using
    positivos_computableInPolyTime.outputsFun (marcadosPHP p b)
```

