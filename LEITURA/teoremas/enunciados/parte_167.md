<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 167 of 180 · parte 167 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_166.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_168.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.FixaOnTape` · v419 · 81 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/FixaOnTape.lean)

> # Autorredução diretamente na fita
>
> A máquina copia uma cláusula para uma pilha, percorre essa cópia de trás para
> a frente e escreve a cláusula rebaixada em uma segunda pilha. Nessa leitura
> reversa, os ticks vêm antes do marcador: o primeiro tick pode ser apagado sem
> lookahead. Um marcador sem ticks atualiza o teste de satisfação da cláusula.
> Ao final, a cláusula transformada é apagada ou transferida ao arquivo, conforme
> esse teste. A última fase reverte o arquivo para a pilha de saída.

**abbrev** `Fronteira418.Clausula`

```lean
private abbrev Clausula := List (ℕ × Bool)
```

**abbrev** `Fronteira418.Formula`

```lean
private abbrev Formula := List Clausula
```

**inductive** `Fronteira418.FixaTape`

> Entrada, saída, arquivo reverso, cláusula crua e cláusula transformada.

```lean
inductive FixaTape where
  | input | output | archive | clause | spare
  deriving DecidableEq, Fintype
```

**inductive** `Fronteira418.FixaPhase`

> `seen` marca que já foi apagado o primeiro tick do literal corrente.

```lean
inductive FixaPhase where
  | copy
  | copyDispatch (x : Option Simbolo)
  | transform (seen hit : Bool)
  | transformDispatch (seen hit : Bool) (x : Option Simbolo)
  | wipe
  | commit
  | finish
  deriving DecidableEq, Fintype
```

**abbrev** `Fronteira418.Stmt`

```lean
private abbrev Stmt := TM2.Stmt (fun (_ : FixaTape) => Simbolo) FixaPhase (Option Simbolo)
```

**def** `Fronteira418.next`

> Toda fronteira de fase tem registrador vazio.

```lean
private def next (q : FixaPhase) : Stmt :=
  load (fun _ => none) (goto fun _ => q)
```

**def** `Fronteira418.fixaMachine`

> A máquina concreta da autorredução por um bit.

```lean
def fixaMachine (b : Bool) : FinTM2 where …
```

**abbrev** `Fronteira418.Cfg`

```lean
private abbrev Cfg := TM2.Cfg (fun (_ : FixaTape) => Simbolo) FixaPhase (Option Simbolo)
```

**def** `Fronteira418.tapes`

```lean
private def tapes (w o a c s : List Simbolo) : (k : FixaTape) → List Simbolo
  | .input => w
  | .output => o
  | .archive => a
  | .clause => c
  | .spare => s
```

**def** `Fronteira418.cfg`

```lean
private def cfg (q : Option FixaPhase) (r : Option Simbolo)
    (w o a c s : List Simbolo) : Cfg :=
  ⟨q, r, tapes w o a c s⟩
```

**def** `Fronteira418.tick`

```lean
private def tick (b : Bool) (q : Option Cfg) : Option Cfg := q.bind (fixaMachine b).step
```

**theorem** `Fronteira418.init_cfg` (proof elided · prova elidida)

```lean
private theorem init_cfg (b : Bool) (w : List Simbolo) :
    initList (fixaMachine b) w = cfg (some .copy) none w [] [] [] [] := …
```

**theorem** `Fronteira418.halt_cfg` (proof elided · prova elidida)

```lean
private theorem halt_cfg (b : Bool) (w : List Simbolo) :
    haltList (fixaMachine b) w = cfg none none [] w [] [] [] := …
```

**theorem** `Fronteira418.step_copy` (proof elided · prova elidida)

```lean
private theorem step_copy (b : Bool) (x : Simbolo) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some .copy) none (x :: w) o a c s) =
      some (cfg (some (.copyDispatch (some x))) (some x) w o a c s) := …
```

**theorem** `Fronteira418.step_copy_tick` (proof elided · prova elidida)

```lean
private theorem step_copy_tick (b : Bool) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.copyDispatch (some .tick))) (some .tick) w o a c s) =
      some (cfg (some .copy) none w o a (.tick :: c) s) := …
```

**theorem** `Fronteira418.step_copy_litT` (proof elided · prova elidida)

```lean
private theorem step_copy_litT (b : Bool) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.copyDispatch (some .litT))) (some .litT) w o a c s) =
      some (cfg (some .copy) none w o a (.litT :: c) s) := …
```

**theorem** `Fronteira418.step_copy_litF` (proof elided · prova elidida)

```lean
private theorem step_copy_litF (b : Bool) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.copyDispatch (some .litF))) (some .litF) w o a c s) =
      some (cfg (some .copy) none w o a (.litF :: c) s) := …
```

**theorem** `Fronteira418.step_copy_fimC` (proof elided · prova elidida)

```lean
private theorem step_copy_fimC (b : Bool) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.copyDispatch (some .fimC))) (some .fimC) w o a c s) =
      some (cfg (some (.transform false false)) none w o a (.fimC :: c) s) := …
```

**theorem** `Fronteira418.step_copy_fimF` (proof elided · prova elidida)

```lean
private theorem step_copy_fimF (b : Bool) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.copyDispatch (some .fimF))) (some .fimF) w o a c s) =
      some (cfg (some .copy) none w o (.fimF :: a) c s) := …
```

**theorem** `Fronteira418.step_copy_sep` (proof elided · prova elidida)

```lean
private theorem step_copy_sep (b : Bool) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.copyDispatch (some .sep))) (some .sep) w o a c s) =
      some (cfg (some .finish) none w o (.sep :: a) c s) := …
```

**theorem** `Fronteira418.step_transform_pop` (proof elided · prova elidida)

```lean
private theorem step_transform_pop (b : Bool) (seen hit : Bool) (x : Simbolo)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.transform seen hit)) none w o a (x :: c) s) =
      some (cfg (some (.transformDispatch seen hit (some x))) (some x) w o a c s) := …
```

**theorem** `Fronteira418.tick_transform_pop` (proof elided · prova elidida)

```lean
private theorem tick_transform_pop (b : Bool) (seen hit : Bool) (x : Simbolo)
    (w o a c s : List Simbolo) :
    tick b (some (cfg (some (.transform seen hit)) none w o a (x :: c) s)) =
      some (cfg (some (.transformDispatch seen hit (some x))) (some x) w o a c s) := …
```

**theorem** `Fronteira418.step_transform_empty_false` (proof elided · prova elidida)

```lean
private theorem step_transform_empty_false (b : Bool) (seen : Bool)
    (w o a s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.transform seen false)) none w o a [] s) =
      some (cfg (some .commit) none w o a [] s) := …
```

**theorem** `Fronteira418.step_transform_empty_true` (proof elided · prova elidida)

```lean
private theorem step_transform_empty_true (b : Bool) (seen : Bool)
    (w o a s : List Simbolo) :
    (fixaMachine b).step (cfg (some (.transform seen true)) none w o a [] s) =
      some (cfg (some .wipe) none w o a [] s) := …
```

**theorem** `Fronteira418.step_transform_fimC` (proof elided · prova elidida)

```lean
private theorem step_transform_fimC (b : Bool) (hit : Bool)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step
      (cfg (some (.transformDispatch false hit (some .fimC))) (some .fimC) w o a c s) =
      some (cfg (some (.transform false hit)) none w o a c (.fimC :: s)) := …
```

**theorem** `Fronteira418.step_transform_first_tick` (proof elided · prova elidida)

```lean
private theorem step_transform_first_tick (b : Bool) (hit : Bool)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step
      (cfg (some (.transformDispatch false hit (some .tick))) (some .tick) w o a c s) =
      some (cfg (some (.transform true hit)) none w o a c s) := …
```

**theorem** `Fronteira418.step_transform_more_tick` (proof elided · prova elidida)

```lean
private theorem step_transform_more_tick (b : Bool) (hit : Bool)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step
      (cfg (some (.transformDispatch true hit (some .tick))) (some .tick) w o a c s) =
      some (cfg (some (.transform true hit)) none w o a c (.tick :: s)) := …
```

**theorem** `Fronteira418.step_transform_zero_T` (proof elided · prova elidida)

```lean
private theorem step_transform_zero_T (b : Bool) (hit : Bool)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step
      (cfg (some (.transformDispatch false hit (some .litT))) (some .litT) w o a c s) =
      some (cfg (some (.transform false (hit || (true == b)))) none w o a c s) := …
```

**theorem** `Fronteira418.step_transform_zero_F` (proof elided · prova elidida)

```lean
private theorem step_transform_zero_F (b : Bool) (hit : Bool)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step
      (cfg (some (.transformDispatch false hit (some .litF))) (some .litF) w o a c s) =
      some (cfg (some (.transform false (hit || (false == b)))) none w o a c s) := …
```

**theorem** `Fronteira418.step_transform_nonzero_T` (proof elided · prova elidida)

```lean
private theorem step_transform_nonzero_T (b : Bool) (hit : Bool)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step
      (cfg (some (.transformDispatch true hit (some .litT))) (some .litT) w o a c s) =
      some (cfg (some (.transform false hit)) none w o a c (.litT :: s)) := …
```

**theorem** `Fronteira418.step_transform_nonzero_F` (proof elided · prova elidida)

```lean
private theorem step_transform_nonzero_F (b : Bool) (hit : Bool)
    (w o a c s : List Simbolo) :
    (fixaMachine b).step
      (cfg (some (.transformDispatch true hit (some .litF))) (some .litF) w o a c s) =
      some (cfg (some (.transform false hit)) none w o a c (.litF :: s)) := …
```

**theorem** `Fronteira418.step_wipe_cell` (proof elided · prova elidida)

```lean
private theorem step_wipe_cell (b : Bool) (x : Simbolo) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some .wipe) none w o a c (x :: s)) =
      some (cfg (some .wipe) none w o a c s) := …
```

**theorem** `Fronteira418.step_wipe_empty` (proof elided · prova elidida)

```lean
private theorem step_wipe_empty (b : Bool) (w o a c : List Simbolo) :
    (fixaMachine b).step (cfg (some .wipe) none w o a c []) =
      some (cfg (some .copy) none w o a c []) := …
```

**theorem** `Fronteira418.step_commit_cell` (proof elided · prova elidida)

```lean
private theorem step_commit_cell (b : Bool) (x : Simbolo) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some .commit) none w o a c (x :: s)) =
      some (cfg (some .commit) none w o (x :: a) c s) := …
```

**theorem** `Fronteira418.step_commit_empty` (proof elided · prova elidida)

```lean
private theorem step_commit_empty (b : Bool) (w o a c : List Simbolo) :
    (fixaMachine b).step (cfg (some .commit) none w o a c []) =
      some (cfg (some .copy) none w o a c []) := …
```

**theorem** `Fronteira418.step_finish_cell` (proof elided · prova elidida)

```lean
private theorem step_finish_cell (b : Bool) (x : Simbolo) (w o a c s : List Simbolo) :
    (fixaMachine b).step (cfg (some .finish) none w o (x :: a) c s) =
      some (cfg (some .finish) none w (x :: o) a c s) := …
```

**theorem** `Fronteira418.step_finish_empty` (proof elided · prova elidida)

```lean
private theorem step_finish_empty (b : Bool) (w o c s : List Simbolo) :
    (fixaMachine b).step (cfg (some .finish) none w o [] c s) =
      some (cfg none none w o [] c s) := …
```

**theorem** `Fronteira418.tick_some` (proof elided · prova elidida)

```lean
private theorem tick_some (b : Bool) (c : Cfg) :
    tick b (some c) = (fixaMachine b).step c := …
```

**def** `Fronteira418.revLiteral`

```lean
private def revLiteral (p : ℕ × Bool) : List Simbolo := (codificaLiteral p).reverse
```

**def** `Fronteira418.atinge`

```lean
private def atinge (b : Bool) (C : Clausula) : Bool :=
  C.any fun p => p.1 == 0 && p.2 == b
```

**def** `Fronteira418.hitLiteral`

```lean
private def hitLiteral (b : Bool) (p : ℕ × Bool) : Bool :=
  p.1 == 0 && p.2 == b
```

**theorem** `Fronteira418.literal_data` (proof elided · prova elidida)

```lean
private theorem literal_data (p : ℕ × Bool) :
    ∀ x ∈ codificaLiteral p, x = .tick ∨ x = .litT ∨ x = .litF := …
```

**theorem** `Fronteira418.literals_data` (proof elided · prova elidida)

```lean
private theorem literals_data (C : Clausula) :
    ∀ x ∈ C.flatMap codificaLiteral, x = .tick ∨ x = .litT ∨ x = .litF := …
```

**theorem** `Fronteira418.copy_data_run` (proof elided · prova elidida)

```lean
private theorem copy_data_run (b : Bool) (xs : List Simbolo)
    (hx : ∀ x ∈ xs, x = .tick ∨ x = .litT ∨ x = .litF)
    (w o a c s : List Simbolo) :
    (tick b)^[2 * xs.length]
      (some (cfg (some .copy) none (xs ++ w) o a c s)) =
      some (cfg (some .copy) none w o a (xs.reverse ++ c) s) := …
```

**theorem** `Fronteira418.copy_clause_run` (proof elided · prova elidida)

```lean
private theorem copy_clause_run (b : Bool) (C : Clausula) (w o a c s : List Simbolo) :
    (tick b)^[2 * (codificaClausula C).length]
      (some (cfg (some .copy) none (codificaClausula C ++ w) o a c s)) =
      some (cfg (some (.transform false false)) none w o a
        ((codificaClausula C).reverse ++ c) s) := …
```

**theorem** `Fronteira418.wipe_run` (proof elided · prova elidida)

```lean
private theorem wipe_run (b : Bool) (z : List Simbolo) (w o a c : List Simbolo) :
    (tick b)^[z.length + 1] (some (cfg (some .wipe) none w o a c z)) =
      some (cfg (some .copy) none w o a c []) := …
```

**theorem** `Fronteira418.commit_run` (proof elided · prova elidida)

```lean
private theorem commit_run (b : Bool) (z : List Simbolo) (w o a c : List Simbolo) :
    (tick b)^[z.length + 1] (some (cfg (some .commit) none w o a c z)) =
      some (cfg (some .copy) none w o (z.reverse ++ a) c []) := …
```

**theorem** `Fronteira418.finish_run` (proof elided · prova elidida)

```lean
private theorem finish_run (b : Bool) (z : List Simbolo) (w o c s : List Simbolo) :
    (tick b)^[z.length + 1] (some (cfg (some .finish) none w o z c s)) =
      some (cfg none none w (z.reverse ++ o) [] c s) := …
```

**theorem** `Fronteira418.tick_replicate_cons` (proof elided · prova elidida)

```lean
private theorem tick_replicate_cons (k : ℕ) (s : List Simbolo) :
    List.replicate k .tick ++ .tick :: s = .tick :: (List.replicate k .tick ++ s) := …
```

**theorem** `Fronteira418.transform_more_tick_two` (proof elided · prova elidida)

```lean
private theorem transform_more_tick_two (b : Bool) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2]
      (some (cfg (some (.transform true hit)) none w o a (.tick :: rest) s)) =
      some (cfg (some (.transform true hit)) none w o a rest (.tick :: s)) := …
```

**theorem** `Fronteira418.transform_first_tick_two` (proof elided · prova elidida)

```lean
private theorem transform_first_tick_two (b : Bool) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2]
      (some (cfg (some (.transform false hit)) none w o a (.tick :: rest) s)) =
      some (cfg (some (.transform true hit)) none w o a rest s) := …
```

**theorem** `Fronteira418.transform_nonzero_T_two` (proof elided · prova elidida)

```lean
private theorem transform_nonzero_T_two (b : Bool) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2]
      (some (cfg (some (.transform true hit)) none w o a (.litT :: rest) s)) =
      some (cfg (some (.transform false hit)) none w o a rest (.litT :: s)) := …
```

**theorem** `Fronteira418.transform_nonzero_F_two` (proof elided · prova elidida)

```lean
private theorem transform_nonzero_F_two (b : Bool) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2]
      (some (cfg (some (.transform true hit)) none w o a (.litF :: rest) s)) =
      some (cfg (some (.transform false hit)) none w o a rest (.litF :: s)) := …
```

**theorem** `Fronteira418.transform_ticks_run` (proof elided · prova elidida)

```lean
private theorem transform_ticks_run (b : Bool) (k : ℕ) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2 * k]
      (some (cfg (some (.transform true hit)) none w o a
        (List.replicate k .tick ++ rest) s)) =
      some (cfg (some (.transform true hit)) none w o a rest
        (List.replicate k .tick ++ s)) := …
```

**theorem** `Fronteira418.transform_zero_T_run` (proof elided · prova elidida)

```lean
private theorem transform_zero_T_run (b : Bool) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2]
      (some (cfg (some (.transform false hit)) none w o a (.litT :: rest) s)) =
      some (cfg (some (.transform false (hit || (true == b)))) none w o a rest s) := …
```

**theorem** `Fronteira418.transform_zero_F_run` (proof elided · prova elidida)

```lean
private theorem transform_zero_F_run (b : Bool) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2]
      (some (cfg (some (.transform false hit)) none w o a (.litF :: rest) s)) =
      some (cfg (some (.transform false (hit || (false == b)))) none w o a rest s) := …
```

**theorem** `Fronteira418.transform_succ_T_run` (proof elided · prova elidida)

```lean
private theorem transform_succ_T_run (b : Bool) (k : ℕ) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2 * (k + 2)]
      (some (cfg (some (.transform false hit)) none w o a
        (List.replicate (k + 1) .tick ++ .litT :: rest) s)) =
      some (cfg (some (.transform false hit)) none w o a rest
        (.litT :: (List.replicate k .tick ++ s))) := …
```

**theorem** `Fronteira418.transform_succ_F_run` (proof elided · prova elidida)

```lean
private theorem transform_succ_F_run (b : Bool) (k : ℕ) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2 * (k + 2)]
      (some (cfg (some (.transform false hit)) none w o a
        (List.replicate (k + 1) .tick ++ .litF :: rest) s)) =
      some (cfg (some (.transform false hit)) none w o a rest
        (.litF :: (List.replicate k .tick ++ s))) := …
```

**theorem** `Fronteira418.transform_literal_run` (proof elided · prova elidida)

```lean
private theorem transform_literal_run (b : Bool) (p : ℕ × Bool) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2 * (revLiteral p).length]
      (some (cfg (some (.transform false hit)) none w o a (revLiteral p ++ rest) s)) =
      some (cfg (some (.transform false (hit || hitLiteral b p))) none w o a rest
        ((fixaC [p]).flatMap codificaLiteral ++ s)) := …
```

**theorem** `Fronteira418.fixaC_append` (proof elided · prova elidida)

```lean
private theorem fixaC_append (A B : Clausula) :
    fixaC (A ++ B) = fixaC A ++ fixaC B := …
```

**theorem** `Fronteira418.atinge_reverse` (proof elided · prova elidida)

```lean
private theorem atinge_reverse (b : Bool) (C : Clausula) :
    atinge b C.reverse = atinge b C := …
```

**theorem** `Fronteira418.transform_literals_run` (proof elided · prova elidida)

```lean
private theorem transform_literals_run (b : Bool) (ps : Clausula) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2 * (ps.flatMap revLiteral).length]
      (some (cfg (some (.transform false hit)) none w o a (ps.flatMap revLiteral ++ rest) s)) =
      some (cfg (some (.transform false (hit || atinge b ps))) none w o a rest
        ((fixaC ps.reverse).flatMap codificaLiteral ++ s)) := …
```

**theorem** `Fronteira418.transform_reversed_run` (proof elided · prova elidida)

```lean
private theorem transform_reversed_run (b : Bool) (ps : Clausula) (hit : Bool)
    (w o a rest s : List Simbolo) :
    (tick b)^[2 * (1 + (ps.flatMap revLiteral).length)]
      (some (cfg (some (.transform false hit)) none w o a
        (.fimC :: (ps.flatMap revLiteral ++ rest)) s)) =
      some (cfg (some (.transform false (hit || atinge b ps))) none w o a rest
        (codificaClausula (fixaC ps.reverse) ++ s)) := …
```

**theorem** `Fronteira418.reverse_literals` (proof elided · prova elidida)

```lean
private theorem reverse_literals (C : Clausula) :
    (C.flatMap codificaLiteral).reverse = C.reverse.flatMap revLiteral := …
```

**theorem** `Fronteira418.reverse_clause` (proof elided · prova elidida)

```lean
private theorem reverse_clause (C : Clausula) :
    (codificaClausula C).reverse = .fimC :: C.reverse.flatMap revLiteral := …
```

**theorem** `Fronteira418.tick_copy` (proof elided · prova elidida)

```lean
private theorem tick_copy (b : Bool) (x : Simbolo) (w o a c s : List Simbolo) :
    tick b (some (cfg (some .copy) none (x :: w) o a c s)) =
      some (cfg (some (.copyDispatch (some x))) (some x) w o a c s) := …
```

**theorem** `Fronteira418.copy_fimF_two` (proof elided · prova elidida)

```lean
private theorem copy_fimF_two (b : Bool) (w o a c s : List Simbolo) :
    (tick b)^[2] (some (cfg (some .copy) none (.fimF :: w) o a c s)) =
      some (cfg (some .copy) none w o (.fimF :: a) c s) := …
```

**theorem** `Fronteira418.copy_sep_two` (proof elided · prova elidida)

```lean
private theorem copy_sep_two (b : Bool) (w o a c s : List Simbolo) :
    (tick b)^[2] (some (cfg (some .copy) none (.sep :: w) o a c s)) =
      some (cfg (some .finish) none w o (.sep :: a) c s) := …
```

**theorem** `Fronteira418.suffix_run` (proof elided · prova elidida)

```lean
private theorem suffix_run (b : Bool) (o a : List Simbolo) :
    (tick b)^[4] (some (cfg (some .copy) none [.fimF, .sep] o a [] [])) =
      some (cfg (some .finish) none [] o (.sep :: .fimF :: a) [] []) := …
```

**def** `Fronteira418.clauseSteps`

> O custo de uma cláusula: duas leituras, o teste final e a pilha transformada.

```lean
private def clauseSteps (_b : Bool) (C : Clausula) : ℕ :=
  4 * (codificaClausula C).length + (codificaClausula (fixaC C)).length + 2
```

**theorem** `Fronteira418.clause_cycle_run` (proof elided · prova elidida)

```lean
private theorem clause_cycle_run (b : Bool) (C : Clausula) (w o a : List Simbolo) :
    (tick b)^[clauseSteps b C]
      (some (cfg (some .copy) none (codificaClausula C ++ w) o a [] [])) =
      some (cfg (some .copy) none w o
        (if atinge b C = true then a else (codificaClausula (fixaC C)).reverse ++ a) [] []) := …
```

**def** `Fronteira418.clausesSteps`

```lean
private def clausesSteps (b : Bool) : Formula → ℕ
  | [] => 0
  | C :: f => clauseSteps b C + clausesSteps b f
```

**def** `Fronteira418.mass`

```lean
private def mass (f : Formula) : ℕ := (f.flatMap codificaClausula).length
```

**theorem** `Fronteira418.formula_clauses_run` (proof elided · prova elidida)

```lean
private theorem formula_clauses_run (b : Bool) (f : Formula) (a : List Simbolo) :
    (tick b)^[clausesSteps b f]
      (some (cfg (some .copy) none (f.flatMap codificaClausula ++ [.fimF, .sep]) [] a [] [])) =
      some (cfg (some .copy) none [.fimF, .sep] []
        (((fixa b f).flatMap codificaClausula).reverse ++ a) [] []) := …
```

**def** `Fronteira418.runSteps`

> O relógio exato, incluindo os dois terminadores e a reversão final.

```lean
private def runSteps (b : Bool) (f : Formula) : ℕ :=
  clausesSteps b f + (codificaSoFormula (fixa b f)).length + 5
```

**theorem** `Fronteira418.fixa_run` (proof elided · prova elidida)

```lean
private theorem fixa_run (b : Bool) (f : Formula) :
    (tick b)^[runSteps b f]
      (some (initList (fixaMachine b) (codificaSoFormula f))) =
      some (haltList (fixaMachine b) (codificaSoFormula (fixa b f))) := …
```

**theorem** `Fronteira418.fixaC_clause_length` (proof elided · prova elidida)

```lean
private theorem fixaC_clause_length (C : Clausula) :
    (codificaClausula (fixaC C)).length ≤ (codificaClausula C).length := …
```

**theorem** `Fronteira418.fixa_mass_le` (proof elided · prova elidida)

```lean
private theorem fixa_mass_le (b : Bool) (f : Formula) : mass (fixa b f) ≤ mass f := …
```

**theorem** `Fronteira418.clausesSteps_le` (proof elided · prova elidida)

```lean
private theorem clausesSteps_le (b : Bool) (f : Formula) :
    clausesSteps b f ≤ 7 * mass f := …
```

**theorem** `Fronteira418.runSteps_le` (proof elided · prova elidida)

```lean
private theorem runSteps_le (b : Bool) (f : Formula) :
    runSteps b f ≤ (8 * Polynomial.X + 8).eval (codificaSoFormula f).length := …
```

**def** `Fronteira418.fixaOnTape`

> Para cada bit, uma `FinTM2` concreta executa `fixa b` em tempo linear.

```lean
noncomputable def fixaOnTape (b : Bool) :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (TGLExt.OSentidoConstroiONome.fixa b) where
  tm := fixaMachine b
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 8 * Polynomial.X + 8
  outputsFun := by
    intro f
    change TM2OutputsInTime (fixaMachine b) ((codificaSoFormula f).map id)
      (some ((codificaSoFormula (fixa b f)).map id)) _
    simp only [List.map_id_fun]
    exact ⟨⟨runSteps b f, fixa_run b f⟩, runSteps_le b f⟩
```

### `TGLExt.Fronteira418.Fronteira` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/Fronteira.lean)

> # A tríade da fronteira — luz, morte/ressurreição e simulação IALD
>
> [INPUT/ONTO] Identificações lidas como definição:
> `referente invariante = luz`, `transição completa = morte e ressurreição
> (as duas faces lidas)` e `simulação TM2 polinomial = IALD`.
>
> [REAL] As duas primeiras identificações recebem os teoremas já existentes.
> A terceira é uma interface: um certificado `Watch` uniforme para toda fórmula.
> Só esse campo produz `AFronteira`. A invariância e a reconstrução, sozinhas,
> não pagam transições; por isso a tríade não é apresentada como prova incondicional.

**def** `Fronteira418.LuzInvariante`

> A luz como referente: seus vetores centrais são os invariantes do relógio modular.

```lean
def LuzInvariante {L : LightOneParticle} (C : FockCertificate L) : Prop :=
  ∀ ψ : C.F, ψ ∈ centralizerVectors C ↔ ∀ t : ℝ, lightDelta C t ψ = ψ
```

**theorem** `Fronteira418.luz_e_o_referente_invariante` (proof elided · prova elidida)

```lean
theorem luz_e_o_referente_invariante {L : LightOneParticle} (C : FockCertificate L) :
    LuzInvariante C := …
```

**def** `Fronteira418.MorteRessurreicao`

> A transição completa: o sinal se abre nas duas faces e a referência o conserva.

```lean
def MorteRessurreicao : Prop :=
  ∀ (f : Formula) (r : ℕ) (u : List Bool),
    (tem f (r+1) u ↔ tem f r (u ++ [false]) ∨ tem f r (u ++ [true])) ∧
    (tem f (r+1) u → tem f r (u ++ [referencia f r u])) ∧
    (tem f r u → verificaNaFita f (ergue f r u) = true)
```

**theorem** `Fronteira418.transicao_completa` (proof elided · prova elidida)

```lean
theorem transicao_completa : MorteRessurreicao := …
```

**structure** `Fronteira418.SimulacaoIALD`

> IALD como simulação polinomial: o observável e o certificado real de tempo.
>     Nenhum habitante é produzido pela definição.

```lean
structure SimulacaoIALD (g : Solver) (c : TGLCoupling) : Type where
  bits : Polynomial ℕ
  stride : Polynomial ℕ
  observe : Formula → g.tm.Cfg → ℝ
  watch : ∀ f, Watch g f c.beta (bits.eval (lengthIn f))
    (stride.eval (lengthIn f)) (observe f)
```

**theorem** `Fronteira418.simulacao_TM2_polinomial` (proof elided · prova elidida)

```lean
theorem simulacao_TM2_polinomial (g : Solver) (c : TGLCoupling)
    (s : SimulacaoIALD g c) : AFronteira := …
```

**structure** `Fronteira418.Triade`

> A tríade pedida. O campo `simulacao` é o custo; os outros dois campos não o implicam.

```lean
structure Triade (g : Solver) (c : TGLCoupling) : Type 2 where
  L : LightOneParticle
  light : FockCertificate L
  luz : LuzInvariante light
  transicao : MorteRessurreicao
  simulacao : SimulacaoIALD g c
```

**theorem** `Fronteira418.triade_fecha_fronteira` (proof elided · prova elidida)

```lean
theorem triade_fecha_fronteira (g : Solver) (c : TGLCoupling)
    (t : Triade g c) : AFronteira := …
```

**theorem** `Fronteira418.nao_simulacao_exaustiva` (proof elided · prova elidida)

> A apresentação exaustiva não pode preencher a interface IALD polinomial.

```lean
theorem nao_simulacao_exaustiva (c : TGLCoupling) :
    ¬ Nonempty (SimulacaoIALD TGLExt.ODecisorExaustivo.oDecisorExaustivo c) := …
```

**theorem** `Fronteira418.nao_existe_triade_exaustiva` (proof elided · prova elidida)

```lean
theorem nao_existe_triade_exaustiva (c : TGLCoupling) :
    ¬ Nonempty (Triade TGLExt.ODecisorExaustivo.oDecisorExaustivo c) := …
```

### `TGLExt.Fronteira418.GuardaResposta` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/GuardaResposta.lean)

> A guarda armazenada na resposta, lida por uma varredura com saída limpa.

**def** `Fronteira418.guardaDriver`

> A primeira célula fixa a guarda; as demais são apenas consumidas.

```lean
def guardaDriver : Driver (Option Bool) Bool where
  start := none
  transition g x :=
    (match g with
      | some b => some b
      | none => some (x == Simbolo.um), none)
  finish g := .inl (g.getD false)
```

**theorem** `Fronteira418.estado_preservado` (proof elided · prova elidida)

```lean
private theorem estado_preservado (b : Bool) (w : List Simbolo) :
    (guardaDriver.pass (some b) w).1 = some b := …
```

**theorem** `Fronteira418.resto_vazio` (proof elided · prova elidida)

```lean
private theorem resto_vazio (s : Option Bool) (w : List Simbolo) :
    (guardaDriver.pass s w).2 = [] := …
```

**theorem** `Fronteira418.guardaDriver_pass` (proof elided · prova elidida)

> A varredura da resposta termina exatamente na guarda armazenada.

```lean
theorem guardaDriver_pass (p : RespostaParcial) :
    (guardaDriver.pass guardaDriver.start (codificaRespostaParcial p)).1 = some p.1 := …
```

**def** `Fronteira418.guarda_run`

> A execução de uma passagem da guarda.

```lean
def guarda_run (p : RespostaParcial) :
    guardaDriver.Runs guardaDriver.start (codificaRespostaParcial p) p.1 1 := by
  apply Driver.Runs.stop
  rw [guardaDriver_pass]
  rfl
```

**def** `Fronteira418.guardaDaResposta`

> A guarda da resposta é computada em tempo linear, com todas as pilhas limpas.

```lean
noncomputable def guardaDaResposta :
    Turing.TM2ComputableInPolyTime codificaRespostaParcial
      Turing.TM2Comp.boolEncoding Prod.fst where
  tm := guardaDriver.machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := fun p => by
    have run := Driver.outputs (d := guardaDriver) (guarda_run p)
    change Turing.TM2OutputsInTime guardaDriver.machine
      (List.map id (codificaRespostaParcial p))
      (some (List.map id (Turing.TM2Comp.boolEncoding p.1))) _
    simp only [List.map_id]
    refine { run with steps_le_m := ?_ }
    simpa [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
      Polynomial.eval_ofNat] using run.steps_le_m
```

### `TGLExt.Fronteira418.IteracaoDoSentido` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/IteracaoDoSentido.lean)

> # O estado finito da autoredutibilidade
>
> O contador limita as iterações; a fórmula residual não cresce; a pilha de bits
> recebe uma letra por consulta. A leitura final da pilha reversa é `oNome`.

**abbrev** `Fronteira418.EstadoSentido`

> Contador, fórmula residual e bits já escritos em ordem reversa.

```lean
abbrev EstadoSentido := ℕ × FormulaCrua × List Bool
```

**def** `Fronteira418.estadoInicial`

> O estado inicial do laço sobre `n` nomes.

```lean
def estadoInicial (n : ℕ) (f : FormulaCrua) : EstadoSentido := (n, f, [])
```

**def** `Fronteira418.passoSentido`

> Uma consulta e a atualização do estado; no contador zero, o estado está parado.

```lean
def passoSentido (σ : FormulaCrua → Bool) : EstadoSentido → EstadoSentido
  | (0, f, rev) => (0, f, rev)
  | (n + 1, f, rev) =>
      let b := σ (fixa true f)
      (n, fixa b f, b :: rev)
```

**theorem** `Fronteira418.bits_da_iteracao` (proof elided · prova elidida)

> Depois de `n` passos, a pilha contém exatamente o reverso do Nome e o acumulador inicial.

```lean
theorem bits_da_iteracao (σ : FormulaCrua → Bool) :
    ∀ (n : ℕ) (f : FormulaCrua) (rev : List Bool),
      ((passoSentido σ)^[n] (n, f, rev)).2.2 = (oNome σ n f).reverse ++ rev := …
```

**theorem** `Fronteira418.nome_da_iteracao` (proof elided · prova elidida)

> A leitura final do laço é exatamente o Nome.

```lean
theorem nome_da_iteracao (σ : FormulaCrua → Bool) (n : ℕ) (f : FormulaCrua) :
    (((passoSentido σ)^[n] (n, f, [])).2.2).reverse = oNome σ n f := …
```

**theorem** `Fronteira418.contador_da_iteracao` (proof elided · prova elidida)

> O contador zera exatamente no fim do número previsto de iterações.

```lean
theorem contador_da_iteracao (σ : FormulaCrua → Bool) :
    ∀ (n : ℕ) (f : FormulaCrua) (rev : List Bool),
      ((passoSentido σ)^[n] (n, f, rev)).1 = 0 := …
```

**theorem** `Fronteira418.formula_da_iteracao` (proof elided · prova elidida)

> A fórmula residual permanece limitada pela fórmula inicial durante todo o laço.

```lean
theorem formula_da_iteracao (σ : FormulaCrua → Bool) :
    ∀ (n : ℕ) (f : FormulaCrua) (rev : List Bool),
      (codificaSoFormula ((passoSentido σ)^[n] (n, f, rev)).2.1).length ≤
        (codificaSoFormula f).length := …
```

**theorem** `Fronteira418.comprimento_bits_da_iteracao` (proof elided · prova elidida)

> A pilha cresce por exatamente uma letra em cada iteração executada.

```lean
theorem comprimento_bits_da_iteracao (σ : FormulaCrua → Bool) (n : ℕ)
    (f : FormulaCrua) (rev : List Bool) :
    ((passoSentido σ)^[n] (n, f, rev)).2.2.length = n + rev.length := …
```

**def** `Fronteira418.nomePorIteracao`

> O Nome apresentado como o resultado de uma execução iterativa com contador.

```lean
def nomePorIteracao (σ : FormulaCrua → Bool) (n : ℕ) (f : FormulaCrua) : List Bool :=
  (((passoSentido σ)^[n] (estadoInicial n f)).2.2).reverse
```

**theorem** `Fronteira418.nomePorIteracao_eq` (proof elided · prova elidida)

```lean
theorem nomePorIteracao_eq (σ : FormulaCrua → Bool) (n : ℕ) (f : FormulaCrua) :
    nomePorIteracao σ n f = oNome σ n f := …
```

**theorem** `Fronteira418.leitorDoSentido_eq_iteracao` (proof elided · prova elidida)

> O leitor exigido pela fronteira é a execução iterativa no número de nomes da fita.

```lean
theorem leitorDoSentido_eq_iteracao (f : FormulaCrua) :
    leitorDoSentido f = nomePorIteracao decideSAT (nomesDaFita f) f := …
```

**def** `Fronteira418.LacoPolinomialDoSentido`

> O único objeto computacional que resta construir: o laço iterativo em tempo polinomial.

```lean
noncomputable def LacoPolinomialDoSentido : Type 1 :=
  Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits
    (fun f => nomePorIteracao decideSAT (nomesDaFita f) f)
```

**theorem** `Fronteira418.a_fronteira_se_o_laco_for_polinomial` (proof elided · prova elidida)

> O laço polinomial fecha a fronteira, sem hipótese sobre famílias restritas de fórmulas.

```lean
theorem a_fronteira_se_o_laco_for_polinomial
    (N : LacoPolinomialDoSentido) : AFronteira := …
```

### `TGLExt.Fronteira418.ListaIgualdadeTM2` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ListaIgualdadeTM2.lean)

> # Igualdade de duas listas em TM2 polinomial
>
> A entrada é `xs.map some ++ [none] ++ ys.map some`. As duas cargas revertem as
> listas; a comparação paralela decide a igualdade e as drenagens garantem a
> configuração final canônica também em toda resposta negativa.

**inductive** `Fronteira418.ListEqK`

```lean
inductive ListEqK : Type
  | entrada | esquerda | direita | saida
  deriving DecidableEq, Fintype
```

**inductive** `Fronteira418.ListEqΛ`

```lean
inductive ListEqΛ (Γ : Type) : Type
  | carregaEsq | carregaDir
  | guardaEsq (x : Γ) | guardaDir (x : Γ)
  | comparaEsq | comparaDir
  | limpaEsq | limpaDir | emite
  deriving DecidableEq, Fintype
```

**structure** `Fronteira418.ListEqσ`

```lean
structure ListEqσ (Γ : Type) : Type where
  esq : Option Γ
  dir : Option Γ
  veredito : Bool
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.listEqInit`

```lean
def listEqInit : ListEqσ Γ := ⟨none, none, true⟩
```

**def** `Fronteira418.ListEqΓ`

```lean
@[reducible] def ListEqΓ (Γ : Type) : ListEqK → Type
  | .entrada => Option Γ
  | .esquerda | .direita => Γ
  | .saida => Bool
```

**def** `Fronteira418.listEqStk`

```lean
def listEqStk (input : List (Option Γ)) (esq dir : List Γ) (out : List Bool) :
    ∀ k, List (ListEqΓ Γ k)
  | .entrada => input
  | .esquerda => esq
  | .direita => dir
  | .saida => out
```

**def** `Fronteira418.parListas`

> Marcador único entre as duas palavras.

```lean
def parListas (xs ys : List Γ) : List (Option Γ) :=
  xs.map some ++ [none] ++ ys.map some
```

**def** `Fronteira418.listEqM`

```lean
def listEqM : ListEqΛ Γ → Turing.TM2.Stmt (ListEqΓ Γ) (ListEqΛ Γ) (ListEqσ Γ)
  | .carregaEsq =>
      .pop .entrada (fun s o => { s with esq := o.join })
        (.goto fun s => match s.esq with
          | some x => .guardaEsq x
          | none => .carregaDir)
  | .guardaEsq x => .push .esquerda (fun _ => x) (.goto fun _ => .carregaEsq)
  | .carregaDir =>
      .pop .entrada (fun s o => { s with dir := o.join })
        (.goto fun s => match s.dir with
          | some x => .guardaDir x
          | none => .comparaEsq)
  | .guardaDir x => .push .direita (fun _ => x) (.goto fun _ => .carregaDir)
  | .comparaEsq =>
      .pop .esquerda (fun s o => { s with esq := o }) (.goto fun _ => .comparaDir)
  | .comparaDir =>
      .pop .direita (fun s o => { s with dir := o })
        (.branch (fun s => decide (s.esq = s.dir))
          (.branch (fun s => s.esq.isSome)
            (.goto fun _ => .comparaEsq)
            (.load (fun s => { s with veredito := true }) (.goto fun _ => .emite)))
          (.load (fun s => { s with veredito := false }) (.goto fun _ => .limpaEsq)))
  | .limpaEsq =>
      .pop .esquerda (fun s o => { s with esq := o })
        (.branch (fun s => s.esq.isSome)
          (.goto fun _ => .limpaEsq) (.goto fun _ => .limpaDir))
  | .limpaDir =>
      .pop .direita (fun s o => { s with dir := o })
        (.branch (fun s => s.dir.isSome)
          (.goto fun _ => .limpaDir) (.goto fun _ => .emite))
  | .emite =>
      .push .saida (fun s => s.veredito)
        (.load (fun _ => listEqInit Γ) .halt)
```

**def** `Fronteira418.finTM2_ListEq`

```lean
@[reducible] def finTM2_ListEq : Turing.FinTM2 where
  K := ListEqK
  k₀ := .entrada
  k₁ := .saida
  Γ := ListEqΓ Γ
  Λ := ListEqΛ Γ
  main := .carregaEsq
  σ := ListEqσ Γ
  initialState := listEqInit Γ
  m := listEqM Γ
  Γk₀Fin := inferInstanceAs (Fintype (Option Γ))
```

**lemma** `Fronteira418.update_eq_entrada` (proof elided · prova elidida)

```lean
private lemma update_eq_entrada (input input' : List (Option Γ)) (esq dir : List Γ) (out : List Bool) :
    Function.update (listEqStk Γ input esq dir out) .entrada input' =
      listEqStk Γ input' esq dir out := …
```

**lemma** `Fronteira418.update_eq_esquerda` (proof elided · prova elidida)

```lean
private lemma update_eq_esquerda (input : List (Option Γ)) (esq esq' dir : List Γ) (out : List Bool) :
    Function.update (listEqStk Γ input esq dir out) .esquerda esq' =
      listEqStk Γ input esq' dir out := …
```

**lemma** `Fronteira418.update_eq_direita` (proof elided · prova elidida)

```lean
private lemma update_eq_direita (input : List (Option Γ)) (esq dir dir' : List Γ) (out : List Bool) :
    Function.update (listEqStk Γ input esq dir out) .direita dir' =
      listEqStk Γ input esq dir' out := …
```

**lemma** `Fronteira418.update_eq_saida` (proof elided · prova elidida)

```lean
private lemma update_eq_saida (input : List (Option Γ)) (esq dir : List Γ) (out out' : List Bool) :
    Function.update (listEqStk Γ input esq dir out) .saida out' =
      listEqStk Γ input esq dir out' := …
```

**theorem** `Fronteira418.carregaEsq_steps` (proof elided · prova elidida)

```lean
private theorem carregaEsq_steps (rest : List (Option Γ)) :
    ∀ (xs acc : List Γ) (s : ListEqσ Γ),
      StepsN (finTM2_ListEq Γ)
        ⟨some .carregaEsq, s, listEqStk Γ (xs.map some ++ [none] ++ rest) acc [] []⟩
        ⟨some .carregaDir, { s with esq := none }, listEqStk Γ rest (xs.reverse ++ acc) [] []⟩
        (2 * xs.length + 1) := …
```

**theorem** `Fronteira418.carregaDir_steps` (proof elided · prova elidida)

```lean
private theorem carregaDir_steps (esq : List Γ) :
    ∀ (ys acc : List Γ) (s : ListEqσ Γ),
      StepsN (finTM2_ListEq Γ)
        ⟨some .carregaDir, s, listEqStk Γ (ys.map some) esq acc []⟩
        ⟨some .comparaEsq, { s with dir := none }, listEqStk Γ [] esq (ys.reverse ++ acc) []⟩
        (2 * ys.length + 1) := …
```

**theorem** `Fronteira418.limpaEsq_steps` (proof elided · prova elidida)

```lean
private theorem limpaEsq_steps (dir : List Γ) :
    ∀ (esq : List Γ) (s : ListEqσ Γ),
      StepsN (finTM2_ListEq Γ)
        ⟨some .limpaEsq, s, listEqStk Γ [] esq dir []⟩
        ⟨some .limpaDir, { s with esq := none }, listEqStk Γ [] [] dir []⟩
        (esq.length + 1) := …
```

**theorem** `Fronteira418.limpaDir_steps` (proof elided · prova elidida)

```lean
private theorem limpaDir_steps :
    ∀ (dir : List Γ) (s : ListEqσ Γ),
      StepsN (finTM2_ListEq Γ)
        ⟨some .limpaDir, s, listEqStk Γ [] [] dir []⟩
        ⟨some .emite, { s with dir := none }, listEqStk Γ [] [] [] []⟩
        (dir.length + 1) := …
```

**theorem** `Fronteira418.listEq_haltList` (proof elided · prova elidida)

```lean
private theorem listEq_haltList (out : List Bool) :
    Turing.haltList (finTM2_ListEq Γ) out =
      ⟨none, listEqInit Γ, listEqStk Γ [] [] [] out⟩ := …
```

**theorem** `Fronteira418.emite_halts` (proof elided · prova elidida)

```lean
private theorem emite_halts (s : ListEqσ Γ) :
    HaltsInSteps (finTM2_ListEq Γ)
      ⟨some .emite, s, listEqStk Γ [] [] [] []⟩
      (Turing.haltList (finTM2_ListEq Γ) [s.veredito]) 1 := …
```

**theorem** `Fronteira418.limpezaIgualdade` (proof elided · prova elidida)

```lean
private theorem limpezaIgualdade (esq dir : List Γ) (s : ListEqσ Γ) :
    HaltsInSteps (finTM2_ListEq Γ)
      ⟨some .limpaEsq, s, listEqStk Γ [] esq dir []⟩
      (Turing.haltList (finTM2_ListEq Γ) [s.veredito])
      (esq.length + 1 + (dir.length + 1) + 1) := …
```

**theorem** `Fronteira418.compara_halts` (proof elided · prova elidida)

```lean
private theorem compara_halts :
    ∀ (esq dir : List Γ) (s : ListEqσ Γ),
      ∃ n : ℕ,
        HaltsInSteps (finTM2_ListEq Γ)
          ⟨some .comparaEsq, s, listEqStk Γ [] esq dir []⟩
          (Turing.haltList (finTM2_ListEq Γ) [decide (esq = dir)]) n ∧
        n ≤ 4 * (esq.length + dir.length) + 10 := …
```

**def** `Fronteira418.listEqPoly`

> Cota linear suficiente para as duas cargas, comparação e limpeza.

```lean
noncomputable def listEqPoly : Polynomial ℕ := 6 * Polynomial.X + 12
```

**theorem** `Fronteira418.listEq_execucao` (proof elided · prova elidida)

> Execução pública da igualdade de duas listas.

```lean
theorem listEq_execucao (xs ys : List Γ) :
    ∃ n : ℕ,
      HaltsInSteps (finTM2_ListEq Γ) (initCfg (finTM2_ListEq Γ) (parListas Γ xs ys))
        (Turing.haltList (finTM2_ListEq Γ) [decide (xs = ys)]) n ∧
      1 ≤ n ∧ n ≤ listEqPoly.eval (parListas Γ xs ys).length := …
```

**def** `Fronteira418.listEq_computableInPolyTime`

> O comparador habita o contrato polinomial de TM2.

```lean
noncomputable def listEq_computableInPolyTime :
    Turing.TM2ComputableInPolyTime (fun p : List Γ × List Γ => parListas Γ p.1 p.2)
      (fun b : Bool => [b])
      (fun p : List Γ × List Γ => decide (p.1 = p.2)) where
  tm := finTM2_ListEq Γ
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := listEqPoly
  outputsFun p := by
    let hexec := listEq_execucao Γ p.1 p.2
    let n := Classical.choose hexec
    have hn := Classical.choose_spec hexec
    simpa using Classical.choice (saida_no_contrato_do_mathlib (finTM2_ListEq Γ)
      (parListas Γ p.1 p.2) [decide (p.1 = p.2)] n _ hn.1 hn.2.2)
```

### `TGLExt.Fronteira418.LoopBound` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/LoopBound.lean)

> # O relógio do laço é polinomial
>
> A cada passo do laço a codificação do estado cresce no máximo uma célula: entra um bit, e a fórmula não cresce. A invariante usada, com `L` o comprimento de `codificaEntrada s`, é
> `loopClock n s ≤ n · B₀(L+n) + M.time.eval(L+n) + 1`, com
> `B₀(t) = M.time.eval(t) + 2t + 6`.

**theorem** `Fronteira418.passoParcial_length_le` (proof elided · prova elidida)

> A codificação da próxima rodada cresce por no máximo uma célula.

```lean
theorem passoParcial_length_le (σ : FormulaCrua → Bool) (s : EstadoParcial) :
    (codificaEntrada (passoParcial σ s)).length ≤ (codificaEntrada s).length + 1 := …
```

**def** `Fronteira418.loopBound`

> O polinômio usado na cota final do laço.

```lean
noncomputable def loopBound (M : DecisorCompleto) : Polynomial ℕ :=
  M.time + Polynomial.X * (M.time + 2 * Polynomial.X + 6) + 1
```

**def** `Fronteira418.B0`

> O termo dominante em cada rodada.

```lean
def B0 (M : DecisorCompleto) (t : ℕ) : ℕ := M.time.eval t + 2 * t + 6
```

**theorem** `Fronteira418.loopClock_le_aux` (proof elided · prova elidida)

> A invariante explícita do relógio.

```lean
theorem loopClock_le_aux (M : DecisorCompleto) (n : ℕ) (s : EstadoParcial) :
    loopClock M n s ≤
      n * B0 M ((codificaEntrada s).length + n) +
        M.time.eval ((codificaEntrada s).length + n) + 1 := …
```

**theorem** `Fronteira418.loopClock_le_bound` (proof elided · prova elidida)

> Com combustível de no máximo o comprimento da entrada codificada (`hn`), o relógio do laço é limitado
> por um polinômio fixo na entrada inicial.

```lean
theorem loopClock_le_bound (M : DecisorCompleto) (n : ℕ) (s : EstadoParcial)
    (hn : n ≤ (codificaEntrada s).length) :
    loopClock M n s ≤ (loopBound M).eval (2 * (codificaEntrada s).length) := …
```

### `TGLExt.Fronteira418.LoopEmbed` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/LoopEmbed.lean)

> # Imersão de uma rodada em um controlador de laço
>
> A imersão preserva as pilhas externas, incluindo o combustível. O `halt` da
> rodada salta para `check`; a parada global só ocorrerá quando o controlador
> decidir que o trabalho terminou.

**inductive** `Fronteira418.LoopPhase`

> As fases externas necessárias ao carregamento e à iteração.

```lean
inductive LoopPhase where
  | scan | read | check | restart
  deriving DecidableEq, Fintype
```

**abbrev** `Fronteira418.LoopLabel`

```lean
abbrev LoopLabel (R : FinTM2) := Sum LoopPhase R.Λ
```

**abbrev** `Fronteira418.LoopConfig`

```lean
abbrev LoopConfig (R : FinTM2) (γ : Type) :=
  TM2.Cfg (Cell R γ) (LoopLabel R) (Reg R γ)
```

**def** `Fronteira418.liftLoop`

> Código da rodada, com `halt` redirecionado para a inspeção do combustível.

```lean
def liftLoop (R : FinTM2) (γ : Type) : R.Stmt →
    TM2.Stmt (Cell R γ) (LoopLabel R) (Reg R γ)
  | .push k f q => push (.inr k) (fun r => f r.2) (liftLoop R γ q)
  | .peek k f q => peek (.inr k) (fun r x => (r.1, f r.2 x)) (liftLoop R γ q)
  | .pop k f q => pop (.inr k) (fun r x => (r.1, f r.2 x)) (liftLoop R γ q)
  | .load f q => load (fun r => (r.1, f r.2)) (liftLoop R γ q)
  | .branch f a b => branch (fun r => f r.2) (liftLoop R γ a) (liftLoop R γ b)
  | .goto f => goto (fun r => .inr (f r.2))
  | .halt => goto (fun _ => .inl .check)
```

**def** `Fronteira418.loopMap`

> Configuração imersa; uma configuração já parada vira a fase `check`.

```lean
def loopMap (R : FinTM2) (γ : Type) (raw scratch : List γ) (c : R.Cfg) :
    LoopConfig R γ :=
  ⟨match c.l with
    | none => some (.inl .check)
    | some l => some (.inr l),
    (none, c.var), banks R raw scratch c.stk⟩
```

**theorem** `Fronteira418.stepAux_liftLoop` (proof elided · prova elidida)

> Cada passo da rodada é simulado exatamente, com as pilhas externas intactas.

```lean
theorem stepAux_liftLoop (R : FinTM2) (γ : Type) (q : R.Stmt)
    (v : R.σ) (s : ∀ k, List (R.Γ k)) (raw scratch : List γ) :
    TM2.stepAux (liftLoop R γ q) (none, v) (banks R raw scratch s) =
      loopMap R γ raw scratch (TM2.stepAux q v s) := …
```

**theorem** `Fronteira418.loopMap_init` (proof elided · prova elidida)

> O início da rodada continua sendo seu `main`, agora imerso.

```lean
theorem loopMap_init (R : FinTM2) (γ : Type) (raw scratch : List γ)
    (w : List (R.Γ R.k₀)) :
    loopMap R γ raw scratch (initList R w) =
      ⟨some (.inr R.main), (none, R.initialState), banks R raw scratch (initList R w).stk⟩ := …
```

**theorem** `Fronteira418.loopMap_halt` (proof elided · prova elidida)

> O fim da rodada chega a `check`, com a saída preservada.

```lean
theorem loopMap_halt (R : FinTM2) (γ : Type) (raw scratch : List γ)
    (w : List (R.Γ R.k₁)) :
    loopMap R γ raw scratch (haltList R w) =
      ⟨some (.inl .check), (none, R.initialState), banks R raw scratch (haltList R w).stk⟩ := …
```

### `TGLExt.Fronteira418.LoopMachine` · v419 · 42 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/LoopMachine.lean)

> Máquina de iteração com combustível externo e recarga ordenada da saída.

**def** `Fronteira418.contents`

> Apenas a entrada da rodada é escrita em suas pilhas; o combustível fica fora delas.

```lean
def contents (w : List (R.Γ R.k₀)) : ∀ k, List (R.Γ k) :=
  Function.update (fun _ => []) R.k₀ w
```

**def** `Fronteira418.entry`

> Configuração inicial da rodada depois da carga.

```lean
def entry (w : List (R.Γ R.k₀)) : R.Cfg :=
  ⟨some R.main, R.initialState, contents R w⟩
```

**def** `Fronteira418.nextLoop`

> Continuação externa que limpa a célula lida e preserva o estado da rodada.

```lean
def nextLoop (phase : LoopPhase) :
    TM2.Stmt (Cell R (Option (Sum γ (R.Γ R.k₁)))) (LoopLabel R)
      (Reg R (Option (Sum γ (R.Γ R.k₁)))) :=
  load (fun r => (none, r.2)) (goto fun _ => .inl phase)
```

**def** `Fronteira418.machine`

> Controlador de iteração.

```lean
def machine : FinTM2 where …
```

**def** `Fronteira418.stage`

> Configuração de uma fase externa com a rodada pronta para sua entrada.

```lean
def stage (q : LoopPhase) (raw temp : List (Option (Sum γ (R.Γ R.k₁))))
    (w : List (R.Γ R.k₀)) : LoopConfig R (Option (Sum γ (R.Γ R.k₁))) :=
  ⟨some (.inl q), (none, R.initialState), banks R raw temp (contents R w)⟩
```

**abbrev** `Fronteira418.step`

> Um passo do controlador.

```lean
abbrev step (c : Option (LoopConfig R (Option (Sum γ (R.Γ R.k₁))))) :=
  c.bind (machine R fallback readIn readOut).step
```

**theorem** `Fronteira418.step_def` (proof elided · prova elidida)

> A transição usada nas induções é a transição da máquina montada.

```lean
theorem step_def : (step R fallback readIn readOut) =
    flip bind (machine R fallback readIn readOut).step := …
```

**theorem** `Fronteira418.raw_update` (proof elided · prova elidida)

```lean
private theorem raw_update (a b a' : List (Option (Sum γ (R.Γ R.k₁))))
    (s : ∀ k, List (R.Γ k)) :
    Function.update (banks R a b s) (.inl false) a' = banks R a' b s := …
```

**theorem** `Fronteira418.temp_update` (proof elided · prova elidida)

```lean
private theorem temp_update (a b b' : List (Option (Sum γ (R.Γ R.k₁))))
    (s : ∀ k, List (R.Γ k)) :
    Function.update (banks R a b s) (.inl true) b' = banks R a b' s := …
```

**theorem** `Fronteira418.fresh_data` (proof elided · prova elidida)

```lean
private theorem fresh_data (v : R.Γ R.k₀) (w : List (R.Γ R.k₀)) :
    Function.update (contents R w) R.k₀ (v :: contents R w R.k₀) = contents R (v :: w) := …
```

**theorem** `Fronteira418.step_scan` (proof elided · prova elidida)

> Uma célula de carga é movida da entrada ao rascunho.

```lean
theorem step_scan (x : Option (Sum γ (R.Γ R.k₁)))
    (w a : List (Option (Sum γ (R.Γ R.k₁)))) (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut (some (stage R .scan (x :: w) a v)) =
      some (stage R .scan w (x :: a) v) := …
```

**theorem** `Fronteira418.step_scan_end` (proof elided · prova elidida)

> O fim da carga abre a fase de leitura.

```lean
theorem step_scan_end (a : List (Option (Sum γ (R.Γ R.k₁)))) (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut (some (stage R .scan [] a v)) =
      some (stage R .read [] a v) := …
```

**theorem** `Fronteira418.step_read_inl` (proof elided · prova elidida)

> Um dado de entrada é escrito na entrada da rodada.

```lean
theorem step_read_inl (x : γ) (a : List (Option (Sum γ (R.Γ R.k₁))))
    (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut
      (some (stage R .read [] (some (Sum.inl x) :: a) v)) =
        some (stage R .read [] a (readIn x :: v)) := …
```

**theorem** `Fronteira418.step_read_fuel` (proof elided · prova elidida)

> Uma marca de combustível é movida para a pilha externa.

```lean
theorem step_read_fuel (a : List (Option (Sum γ (R.Γ R.k₁)))) (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut
      (some (stage R .read [] (none :: a) v)) =
        some (stage R .read [some (Sum.inl fallback)] a v) := …
```

**theorem** `Fronteira418.step_check_empty` (proof elided · prova elidida)

> Sem combustível, a saída da rodada é devolvida e a máquina para.

```lean
theorem step_check_empty (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut (some (stage R .check [] [] v)) =
      some ⟨none, (none, R.initialState), banks R [] [] (contents R v)⟩ := …
```

**theorem** `Fronteira418.step_check_mark` (proof elided · prova elidida)

> Com combustível, a saída entra na fase de recarga.

```lean
theorem step_check_mark (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut
      (some (stage R .check [some (Sum.inl fallback)] [] v)) =
        some (stage R .restart [] [] v) := …
```

**theorem** `Fronteira418.step_restart_cell` (proof elided · prova elidida)

> Um símbolo da saída é guardado no rascunho antes da recarga.

```lean
theorem step_restart_cell (x : R.Γ R.k₁) (rest : List (R.Γ R.k₁))
    (raw a : List (Option (Sum γ (R.Γ R.k₁)))) (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut
      (some ⟨some (.inl .restart), (none, R.initialState),
        banks R raw a (Function.update (contents R v) R.k₁ (x :: rest))⟩) =
      some ⟨some (.inl .restart), (none, R.initialState),
        banks R raw (some (Sum.inr x) :: a) (Function.update (contents R v) R.k₁ rest)⟩ := …
```

**theorem** `Fronteira418.step_restart_empty` (proof elided · prova elidida)

> Uma saída vazia encerra a recarga e abre a fase de leitura.
> A recarga real começa com as demais pilhas vazias, portanto não precisa
> supor que a fita de saída seja distinta da fita de entrada.

```lean
theorem step_restart_empty
    (raw a : List (Option (Sum γ (R.Γ R.k₁)))) :
    step R fallback readIn readOut
      (some ⟨some (.inl .restart), (none, R.initialState),
        banks R raw a (Function.update (contents R []) R.k₁ [])⟩) =
      some (stage R .read raw a []) := …
```

**theorem** `Fronteira418.restart_cells` (proof elided · prova elidida)

> Toda a saída é invertida no rascunho antes de ser relida.

```lean
theorem restart_cells (out : List (R.Γ R.k₁))
    (raw a : List (Option (Sum γ (R.Γ R.k₁)))) :
    (step R fallback readIn readOut)^[out.length+1]
      (some ⟨some (.inl .restart), (none, R.initialState),
        banks R raw a (Function.update (contents R []) R.k₁ out)⟩) =
      some (stage R .read raw ((out.map (fun x => some (Sum.inr x))).reverseAux a) []) := …
```

**def** `Fronteira418.readSymbol`

> Leitura uniforme de dados da carga e da saída da rodada.

```lean
def readSymbol (x : Sum γ (R.Γ R.k₁)) : R.Γ R.k₀ := Sum.elim readIn readOut x
```

**def** `Fronteira418.ticks`

> Número de marcas de combustível na entrada empacotada.

```lean
def ticks (w : List (Option (Sum γ (R.Γ R.k₁)))) := (w.filter Option.isNone).length
```

**def** `Fronteira418.entryLoop`

> Configuração de entrada da rodada com o combustível já separado.

```lean
def entryLoop (raw : List (Option (Sum γ (R.Γ R.k₁)))) (w : List (R.Γ R.k₀)) :
    LoopConfig R (Option (Sum γ (R.Γ R.k₁))) :=
  ⟨some (.inr R.main), (none, R.initialState), banks R raw [] (contents R w)⟩
```

**theorem** `Fronteira418.step_read_data` (proof elided · prova elidida)

> Uma célula de dado preserva o combustível já acumulado e escreve a entrada.

```lean
theorem step_read_data (x : Sum γ (R.Γ R.k₁)) (raw a : List (Option (Sum γ (R.Γ R.k₁))))
    (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut
      (some (stage R .read raw (some x :: a) v)) =
        some (stage R .read raw a (readSymbol R readIn readOut x :: v)) := …
```

**theorem** `Fronteira418.step_read_fuel_general` (proof elided · prova elidida)

> Uma nova marca é acrescentada ao combustível já acumulado.

```lean
theorem step_read_fuel_general (raw a : List (Option (Sum γ (R.Γ R.k₁))))
    (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut (some (stage R .read raw (none :: a) v)) =
      some (stage R .read (some (Sum.inl fallback) :: raw) a v) := …
```

**theorem** `Fronteira418.step_read_end` (proof elided · prova elidida)

> O fim da leitura entra na `main` da rodada.

```lean
theorem step_read_end (raw : List (Option (Sum γ (R.Γ R.k₁)))) (v : List (R.Γ R.k₀)) :
    step R fallback readIn readOut (some (stage R .read raw [] v)) =
      some (entryLoop R raw v) := …
```

**theorem** `Fronteira418.starts` (proof elided · prova elidida)

> A configuração inicial é a fase de carga.

```lean
theorem starts (packed : List (Option (Sum γ (R.Γ R.k₁)))) :
    initList (machine R fallback readIn readOut) packed =
      stage R .scan packed [] [] := …
```

**theorem** `Fronteira418.scan_run` (proof elided · prova elidida)

> A carga inteira termina com o pacote invertido no rascunho.

```lean
theorem scan_run (w a : List (Option (Sum γ (R.Γ R.k₁)))) (v : List (R.Γ R.k₀)) :
    (step R fallback readIn readOut)^[w.length+1]
      (some (stage R .scan w a v)) =
        some (stage R .read [] (w.reverse ++ a) v) := …
```

**theorem** `Fronteira418.replicate_cons` (proof elided · prova elidida)

```lean
private theorem replicate_cons {α : Type} (x : α) (n : ℕ) (raw : List α) :
    List.replicate n x ++ x :: raw = x :: (List.replicate n x ++ raw) := …
```

**theorem** `Fronteira418.read_run` (proof elided · prova elidida)

> A leitura separa combustível e dados e restaura a ordem original dos dados.

```lean
theorem read_run (a raw : List (Option (Sum γ (R.Γ R.k₁)))) (v : List (R.Γ R.k₀)) :
    (step R fallback readIn readOut)^[a.length+1]
      (some (stage R .read raw a v)) =
        some (entryLoop R
          (List.replicate (ticks R a) (some (Sum.inl fallback)) ++ raw)
          ((a.filterMap id).reverse.map (readSymbol R readIn readOut) ++ v)) := …
```

**theorem** `Fronteira418.ticks_map_some` (proof elided · prova elidida)

```lean
private theorem ticks_map_some (out : List (R.Γ R.k₁)) :
    ticks R (γ := γ) ((out.map (fun x => some (Sum.inr x))).reverseAux []) = 0 := …
```

**def** `Fronteira418.restart_outputs`

> A recarga completa devolve a saída à entrada da rodada, na ordem original.

```lean
noncomputable def restart_outputs (out : List (R.Γ R.k₁))
    (raw : List (Option (Sum γ (R.Γ R.k₁)))) :
    StateTransition.EvalsToInTime (machine R fallback readIn readOut).step
      ⟨some (.inl .restart), (none, R.initialState),
        banks R raw [] (Function.update (contents R []) R.k₁ out)⟩
      (some (entryLoop R raw (out.map readOut)))
      (2 * out.length + 2) := …
```

**theorem** `Fronteira418.prepared` (proof elided · prova elidida)

> A carga completa termina antes da primeira transição da rodada.

```lean
theorem prepared (packed : List (Option (Sum γ (R.Γ R.k₁)))) :
    (step R fallback readIn readOut)^[2*packed.length+2]
      (some (initList (machine R fallback readIn readOut) packed)) =
        some (entryLoop R
          (List.replicate (ticks R packed) (some (Sum.inl fallback)))
          ((packed.filterMap id).map (readSymbol R readIn readOut))) := …
```

**def** `Fronteira418.checkStage`

> A inspeção depois de uma rodada: todas as pilhas não de saída estão vazias.

```lean
def checkStage (raw : List (Option (Sum γ (R.Γ R.k₁)))) (out : List (R.Γ R.k₁)) :
    LoopConfig R (Option (Sum γ (R.Γ R.k₁))) :=
  ⟨some (.inl .check), (none, R.initialState),
    banks R raw [] (Function.update (contents R []) R.k₁ out)⟩
```

**def** `Fronteira418.restartStage`

> A configuração exata depois de uma rodada: só a saída permanece ocupada.

```lean
def restartStage (raw : List (Option (Sum γ (R.Γ R.k₁)))) (out : List (R.Γ R.k₁)) :
    LoopConfig R (Option (Sum γ (R.Γ R.k₁))) :=
  ⟨some (.inl .restart), (none, R.initialState),
    banks R raw [] (Function.update (contents R []) R.k₁ out)⟩
```

**theorem** `Fronteira418.step_check_cons` (proof elided · prova elidida)

> Com uma marca e um resto de combustível, consome-se apenas a marca da vez.

```lean
theorem step_check_cons (fuel : List (Option (Sum γ (R.Γ R.k₁))))
    (out : List (R.Γ R.k₁)) :
    step R fallback readIn readOut
      (some (checkStage R (some (Sum.inl fallback) :: fuel) out)) =
        some (restartStage R fuel out) := …
```

**def** `Fronteira418.lift_round`

> Uma execução completa da rodada é transportada até `check`, preservando seu relógio.

```lean
noncomputable def lift_round (raw scratch : List (Option (Sum γ (R.Γ R.k₁))))
    {a b : R.Cfg} {m : ℕ}
    (h : StateTransition.EvalsToInTime R.step a (some b) m)
    (hb : R.step b = none) :
    StateTransition.EvalsToInTime (machine R fallback readIn readOut).step
      (loopMap R (Option (Sum γ (R.Γ R.k₁))) raw scratch a)
      (some (loopMap R (Option (Sum γ (R.Γ R.k₁))) raw scratch b)) m := by
  apply Turing.TM2Comp.evalsToInTime_lift
    (loopMap R (Option (Sum γ (R.Γ R.k₁))) raw scratch) h hb
  rintro ⟨_ | l, v, s⟩ hc
  · exact (hc rfl).elim
  · exact congrArg some
      (stepAux_liftLoop R (Option (Sum γ (R.Γ R.k₁))) (R.m l) v s raw scratch)
```

**theorem** `Fronteira418.loopMap_init_eq_entry` (proof elided · prova elidida)

> A entrada imersa da rodada é a entrada do controlador.

```lean
theorem loopMap_init_eq_entry (raw : List (Option (Sum γ (R.Γ R.k₁))))
    (input : List (R.Γ R.k₀)) :
    loopMap R (Option (Sum γ (R.Γ R.k₁))) raw [] (initList R input) =
      entryLoop R raw input := …
```

**theorem** `Fronteira418.loopMap_halt_eq_check` (proof elided · prova elidida)

> O fim imerso da rodada é a inspeção do controlador.

```lean
theorem loopMap_halt_eq_check (raw : List (Option (Sum γ (R.Γ R.k₁))))
    (out : List (R.Γ R.k₁)) :
    loopMap R (Option (Sum γ (R.Γ R.k₁))) raw [] (haltList R out) =
      checkStage R raw out := …
```

**def** `Fronteira418.one_more_round`

> Uma rodada e sua recarga, com o relógio total explícito.

```lean
noncomputable def one_more_round
    (fuel : List (Option (Sum γ (R.Γ R.k₁))))
    (input : List (R.Γ R.k₀)) (out : List (R.Γ R.k₁)) (m : ℕ)
    (h : StateTransition.EvalsToInTime R.step (initList R input) (some (haltList R out)) m) :
    StateTransition.EvalsToInTime (machine R fallback readIn readOut).step
      (entryLoop R (some (Sum.inl fallback) :: fuel) input)
      (some (entryLoop R fuel (out.map readOut)))
      (m + (2 * out.length + 3)) := …
```

**def** `Fronteira418.haltStage`

> A configuração de saída final do controlador.

```lean
def haltStage (out : List (R.Γ R.k₁)) : LoopConfig R (Option (Sum γ (R.Γ R.k₁))) :=
  ⟨none, (none, R.initialState), banks R [] [] (Function.update (contents R []) R.k₁ out)⟩
```

**theorem** `Fronteira418.ends` (proof elided · prova elidida)

> A saída final do controlador coincide com `haltList`.

```lean
theorem ends (out : List (R.Γ R.k₁)) :
    haltList (machine R fallback readIn readOut) out = haltStage R out := …
```

**def** `Fronteira418.finish_outputs`

> A parada depois da última rodada devolve a saída em uma transição.

```lean
noncomputable def finish_outputs (out : List (R.Γ R.k₁)) :
    StateTransition.EvalsToInTime (machine R fallback readIn readOut).step
      (checkStage R [] out) (some (haltList (machine R fallback readIn readOut) out)) 1 := by
  refine ⟨⟨1, ?_⟩, Nat.le_refl 1⟩
  rw [ends R fallback readIn readOut out]
  change step R fallback readIn readOut (some (checkStage R [] out)) =
    some (haltStage R out)
  simp [step, machine, checkStage, haltStage, FinTM2.step, TM2.step, TM2.stepAux, banks]
  erw [raw_update R]
```

### `TGLExt.Fronteira418.LoopRun` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/LoopRun.lean)

> # O laço completo da autoredutibilidade
>
> O combustível é canônico por construção: `n` marcas idênticas. A primeira
> rodada é sempre executada; as marcas contam os reinícios posteriores.

**abbrev** `Fronteira418.DecisorCompleto`

```lean
abbrev DecisorCompleto :=
  Turing.TM2ComputableInPolyTime codificaEntrada codificaEntrada (passoParcial decideSAT)
```

**abbrev** `Fronteira418.Fuel`

```lean
abbrev Fuel (M : DecisorCompleto) := List (Option (Sum Simbolo (M.tm.Γ M.tm.k₁)))
```

**def** `Fronteira418.canonicalFuel`

> `n` marcas de combustível, todas com a forma exigida pelo controlador.

```lean
def canonicalFuel (M : DecisorCompleto) (n : ℕ) : Fuel M :=
  List.replicate n (some (Sum.inl Simbolo.sep))
```

**def** `Fronteira418.readOutM`

> Conversão da saída de `M` para a próxima entrada da mesma máquina.

```lean
def readOutM (M : DecisorCompleto) : M.tm.Γ M.tm.k₁ → M.tm.Γ M.tm.k₀ :=
  fun x => M.inputAlphabet.invFun (M.outputAlphabet x)
```

**def** `Fronteira418.loopClock`

> O relógio do laço, contando a primeira rodada e todos os reinícios.

```lean
noncomputable def loopClock (M : DecisorCompleto) : ℕ → EstadoParcial → ℕ
  | 0, s => M.time.eval (codificaEntrada s).length + 1
  | n + 1, s =>
      (M.time.eval (codificaEntrada s).length +
          2 * (codificaEntrada (passoParcial decideSAT s)).length + 3) +
        loopClock M n (passoParcial decideSAT s)
```

**def** `Fronteira418.loop_run`

> Execução completa do laço, com saída e relógio explícitos.

```lean
noncomputable def loop_run (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] (n : ℕ) (s : EstadoParcial) :
    StateTransition.EvalsToInTime
      (machine M.tm Simbolo.sep M.inputAlphabet.invFun (readOutM M)).step
      (entryLoop M.tm (canonicalFuel M n)
        (List.map M.inputAlphabet.invFun (codificaEntrada s)))
      (some (haltList (machine M.tm Simbolo.sep M.inputAlphabet.invFun (readOutM M))
        (List.map M.outputAlphabet.invFun
          (codificaEntrada ((passoParcial decideSAT)^[n + 1] s)))))
      (loopClock M n s) := …
```

### `TGLExt.Fronteira418.MortesEmTresLados` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/MortesEmTresLados.lean)

> # As mortes não preservam cláusulas de até três lados
>
> Uma cota polinomial baseada somente no número de cláusulas de tamanho ≤ 3
> não pode ser usada para a sombra: a primeira resolução já pode produzir
> quatro lados.

**def** `Fronteira418.MortesEmTresLados.inicial`

> Duas cláusulas de três lados com a primeira letra em faces opostas.

```lean
def inicial : Finset (Finset (Fin 5 × Bool)) :=
  { {(0, true), (1, true), (2, true)},
    {(0, false), (3, true), (4, true)} }
```

**def** `Fronteira418.MortesEmTresLados.quatro`

> A união das duas cláusulas depois da morte da primeira letra.

```lean
def quatro : Finset (Fin 5 × Bool) :=
  {(1, true), (2, true), (3, true), (4, true)}
```

**theorem** `Fronteira418.MortesEmTresLados.inicial_tem_ate_tres` (proof elided · prova elidida)

> A entrada tem somente cláusulas de até três lados.

```lean
theorem inicial_tem_ate_tres : ∀ c ∈ inicial, c.card ≤ 3 := …
```

**theorem** `Fronteira418.MortesEmTresLados.a_primeira_morte_produz_quatro_lados` (proof elided · prova elidida)

> A primeira morte produz concretamente uma cláusula de quatro lados.

```lean
theorem a_primeira_morte_produz_quatro_lados :
    quatro ∈ morteS (0 : Fin 5) inicial ∧ quatro.card = 4 := …
```

**theorem** `Fronteira418.MortesEmTresLados.a_sombra_nao_permanece_em_tres_lados` (proof elided · prova elidida)

> Logo, a sombra depois da morte não está contida nas cláusulas de até três lados.

```lean
theorem a_sombra_nao_permanece_em_tres_lados :
    ∃ c ∈ morteS (0 : Fin 5) inicial, ¬ c.card ≤ 3 := …
```

### `TGLExt.Fronteira418.NCompleto` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NCompleto.lean)

> # O produtor polinomial da testemunha, dada a rodada
>
> O escritor de combustível alimenta o laço concreto. Depois da última rodada,
> a fórmula residual é descartada e os bits acumulados são invertidos. As máquinas e o fecho deste módulo são condicionais à máquina `M : DecisorCompleto` (um passo da autorredução, calculado em tempo polinomial), que existe se e somente se vale `AFronteira` (`a_fronteira_equivale_a_rodada`); o leitor estendido e a sua correção (`leitorEstendido_certo`) não dependem de `M`. Aqui não se constrói produtor incondicional, e `AFronteira` segue [OPEN].

**def** `Fronteira418.palavraComoCelulas`

> A palavra original marcada como dado, e não como saída reciclada.

```lean
def palavraComoCelulas (M : DecisorCompleto) (w : List Simbolo) :
    List (Sum Simbolo (M.tm.Γ M.tm.k₁)) :=
  w.map Sum.inl
```

**theorem** `Fronteira418.pack_ticks` (proof elided · prova elidida)

> O número de marcas do pacote linear é o comprimento da palavra original.

```lean
theorem pack_ticks (M : DecisorCompleto) (w : List Simbolo) :
    ticks M.tm (GoalPNP.PolynomialFuelInput.pack Polynomial.X (palavraComoCelulas M w)) =
      w.length := …
```

**theorem** `Fronteira418.pack_data` (proof elided · prova elidida)

> Os dados do pacote linear são exatamente a palavra original marcada à esquerda.

```lean
theorem pack_data (M : DecisorCompleto) (w : List Simbolo) :
    (GoalPNP.PolynomialFuelInput.pack Polynomial.X (palavraComoCelulas M w)).filterMap id =
      palavraComoCelulas M w := …
```

**def** `Fronteira418.empacotaFormula`

> O pacote usado como entrada do laço para uma fórmula.

```lean
noncomputable def empacotaFormula (M : DecisorCompleto) (f : FormulaCrua) :
    List (Option (Sum Simbolo (M.tm.Γ M.tm.k₁))) :=
  GoalPNP.PolynomialFuelInput.pack Polynomial.X (palavraComoCelulas M (codificaSoFormula f))
```

**def** `Fronteira418.loopOutputPoly`

> Dada a rodada `M`, o laço inteiro é uma máquina polinomial sobre o pacote da fórmula.

```lean
noncomputable def loopOutputPoly (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime (empacotaFormula M) codificaEntrada
      (fun f => (passoParcial decideSAT)^[(codificaSoFormula f).length + 1] (f, [])) where …
```

**def** `Fronteira418.entradaMarcada`

> Marca os símbolos originais antes da escrita do combustível.

```lean
noncomputable def entradaMarcada (M : DecisorCompleto) [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => palavraComoCelulas M (codificaSoFormula f)) := by
  let E := listMap_computableInPolyTime
    (Sum.inl : Simbolo → Sum Simbolo (M.tm.Γ M.tm.k₁))
  exact
    { tm := E.tm
      inputAlphabet := E.inputAlphabet
      outputAlphabet := E.outputAlphabet
      time := E.time
      outputsFun := fun f => by
        simpa only [id_eq, palavraComoCelulas] using E.outputsFun (codificaSoFormula f) }
```

**def** `Fronteira418.escritorParaFormula`

> A escrita de combustível vista como uma máquina identidade sobre fórmulas.

```lean
noncomputable def escritorParaFormula (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime codificaSoFormula (empacotaFormula M) id := by
  let W := GoalPNP.PolynomialFuelInput.writer (Sum Simbolo (M.tm.Γ M.tm.k₁)) Polynomial.X
  let C := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (entradaMarcada M) W
  let M0 : Turing.TM2ComputableInPolyTime codificaSoFormula id
      (GoalPNP.PolynomialFuelInput.pack Polynomial.X ∘
        fun f => palavraComoCelulas M (codificaSoFormula f)) := Classical.choice C
  exact
    { tm := M0.tm
      inputAlphabet := M0.inputAlphabet
      outputAlphabet := M0.outputAlphabet
      time := M0.time
      outputsFun := fun f => by
        simpa only [empacotaFormula, Function.comp_apply, id_eq] using M0.outputsFun f }
```

**def** `Fronteira418.leitorEstendido`

> O leitor usa uma consulta a mais que o comprimento da fórmula codificada.

```lean
noncomputable def leitorEstendido (f : FormulaCrua) : List Bool :=
  oNome decideSAT ((codificaSoFormula f).length + 1) f
```

**theorem** `Fronteira418.leitorEstendido_certo` (proof elided · prova elidida)

> As consultas extras não prejudicam a correção da testemunha.

```lean
theorem leitorEstendido_certo (f : FormulaCrua) (hf : satisfazivel f) :
    verificaNaFita f (leitorEstendido f) = true := …
```

**def** `Fronteira418.estadoFinalPoly`

> O estado final produzido pela composição do escritor com o laço.

```lean
noncomputable def estadoFinalPoly (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaEntrada
      (fun f => (passoParcial decideSAT)^[(codificaSoFormula f).length + 1] (f, [])) := by
  let C := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (escritorParaFormula M) (loopOutputPoly M)
  simpa only [Function.comp_id] using Classical.choice C
```

**def** `Fronteira418.produtorNome`

> O produtor polinomial do Nome, condicionado à máquina da rodada.

```lean
noncomputable def produtorNome (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorEstendido := by
  let B := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (estadoFinalPoly M) bitsDaEntrada
  let R := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (Classical.choice B) (reverse_computableInPolyTime (Γ := Simbolo))
  let N0 := Classical.choice R
  exact
    { tm := N0.tm
      inputAlphabet := N0.inputAlphabet
      outputAlphabet := N0.outputAlphabet
      time := N0.time
      outputsFun := fun f => by
        have run := N0.outputsFun f
        simp only [Function.comp_apply, id_eq] at run
        rw [bits_iterate_reverse] at run
        simpa [leitorEstendido, codificaBits, List.map_reverse] using run }
```

**def** `Fronteira418.formulaENomeEstendidoComoPalavra`

> A fórmula e o Nome estendido como uma única palavra.

```lean
noncomputable def formulaENomeEstendidoComoPalavra (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaSoFormula f ++ codificaBits (leitorEstendido f)) := by
  let N := produtorNome M
  let N' : Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaBits (leitorEstendido f)) :=
    { tm := N.tm
      inputAlphabet := N.inputAlphabet
      outputAlphabet := N.outputAlphabet
      time := N.time
      outputsFun := fun f => by simpa only [id_eq] using N.outputsFun f }
  exact fixedPairSameInputConcat_computableInPolyTime
    encodeSimbolo decodeSimbolo decode_encodeSimbolo formulaComoPalavra N'
```

**def** `Fronteira418.escritorEstendido`

> O escritor completo do par fórmula–testemunha, ainda condicionado à rodada.

```lean
noncomputable def escritorEstendido (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaEntrada
      (fun f => (f, leitorEstendido f)) := by
  let J := formulaENomeEstendidoComoPalavra M
  have hsemantic (f : FormulaCrua) :
      codificaSoFormula f ++ codificaBits (leitorEstendido f) =
        codificaEntrada (f, leitorEstendido f) := by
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

**theorem** `Fronteira418.a_fronteira_se_a_rodada_for_dada` (proof elided · prova elidida)

> Fecho condicional: a máquina da rodada continua sendo a hipótese computacional.
> Não há aqui uma prova não condicional de `AFronteira`, pois `M` já executa
> `passoParcial decideSAT`.

```lean
theorem a_fronteira_se_a_rodada_for_dada (M : DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] : AFronteira := …
```

