<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v417 -->
# The statements of the kernel · os enunciados do kernel — part 144 of 147 · parte 144 de 147

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_143.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_145.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ODecisorExaustivo` · v417 · 87 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ODecisorExaustivo.lean)

> # O decisor exaustivo, escrito como `FinTM2` no alfabeto da casa
>
> `AFronteira` pede `Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT`.
> Este módulo escreve a máquina inteira que cumpre TUDO o que a fronteira pede, menos o
> relógio polinomial:
>
> * `decTM`: uma `Turing.FinTM2` fixa, com programa (`decM`), cinco pilhas e treze rótulos;
>   a pilha de entrada usa o alfabeto `Simbolo` e a de saída usa `Bool`;
> * recebe SÓ a fórmula (`codificaSoFormula`), sem testemunha;
> * percorre as atribuições de comprimento `L` (o comprimento da entrada) como um contador
>   binário, confere cada uma contra a fórmula e termina no `haltList` do Mathlib com
>   `[decideSAT F]`;
> * `oDecisorExaustivo : Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT`,
>   com relógio `tempo L = 2 ^ L * (6 * L + 4) + 7 * L + 8`.
>
> O relógio é exponencial. Nada aqui habita `AFronteira`: o que falta é exatamente trocar
> `tempo` por um polinômio, e isso é o problema em aberto.

**inductive** `TGLExt.ODecisorExaustivo.DK`

> As cinco pilhas: entrada, saída, a entrada já lida (invertida) e a atribuição partida em duas.

```lean
inductive DK : Type
  | ent | sai | rev | esq | dir
  deriving DecidableEq, Fintype
```

**def** `TGLExt.ODecisorExaustivo.DΓ`

> O alfabeto de cada pilha.

```lean
@[reducible] def DΓ : DK → Type
  | .ent => Simbolo
  | .sai => Bool
  | .rev => Simbolo
  | .esq => Bool
  | .dir => Bool
```

**inductive** `TGLExt.ODecisorExaustivo.DΛ`

> Os treze rótulos do programa.

```lean
inductive DΛ : Type
  | ini | rst | lit | tiq | vol | dec | inc | vol2 | lim1 | lim2 | lim3 | lim4 | fim
  deriving DecidableEq, Fintype
```

**structure** `TGLExt.ODecisorExaustivo.Dσ`

> O registrador finito.

```lean
structure Dσ : Type where
  sym : Option Simbolo
  bit : Option Bool
  sign : Bool
  cs : Bool
  ok : Bool
```

**def** `TGLExt.ODecisorExaustivo.dσEquiv`

```lean
def dσEquiv : Dσ ≃ Option Simbolo × Option Bool × Bool × Bool × Bool where
  toFun s := (s.sym, s.bit, s.sign, s.cs, s.ok)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2⟩
  left_inv s := by cases s; rfl
  right_inv _ := rfl
```

**instance** `(instance)`

```lean
instance : Fintype Dσ := Fintype.ofEquiv _ dσEquiv.symm
```

**def** `TGLExt.ODecisorExaustivo.dInit`

```lean
def dInit : Dσ := ⟨none, none, false, false, true⟩
```

**def** `TGLExt.ODecisorExaustivo.ehTick`

```lean
def ehTick : Option Simbolo → Bool
  | some .tick => true
  | _ => false
```

**def** `TGLExt.ODecisorExaustivo.ehLitT`

```lean
def ehLitT : Option Simbolo → Bool
  | some .litT => true
  | _ => false
```

**def** `TGLExt.ODecisorExaustivo.ehLitF`

```lean
def ehLitF : Option Simbolo → Bool
  | some .litF => true
  | _ => false
```

**def** `TGLExt.ODecisorExaustivo.ehFimC`

```lean
def ehFimC : Option Simbolo → Bool
  | some .fimC => true
  | _ => false
```

**def** `TGLExt.ODecisorExaustivo.ehFimF`

```lean
def ehFimF : Option Simbolo → Bool
  | some .fimF => true
  | _ => false
```

**def** `TGLExt.ODecisorExaustivo.ehUm`

```lean
def ehUm : Option Bool → Bool
  | some true => true
  | _ => false
```

**def** `TGLExt.ODecisorExaustivo.bate`

> O bit lido bate com a polaridade do literal.

```lean
def bate : Option Bool → Bool → Bool
  | none, _ => false
  | some true, true => true
  | some true, false => false
  | some false, true => false
  | some false, false => true
```

**def** `TGLExt.ODecisorExaustivo.decM`

> O programa.

```lean
def decM : DΛ → Turing.TM2.Stmt DΓ DΛ Dσ
  | .ini =>
      Turing.TM2.Stmt.pop DK.ent (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => s.sym.isSome)
          (Turing.TM2.Stmt.push DK.rev (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.push DK.dir (fun _ => false)
              (Turing.TM2.Stmt.goto fun _ => DΛ.ini)))
          (Turing.TM2.Stmt.goto fun _ => DΛ.rst))
  | .rst =>
      Turing.TM2.Stmt.pop DK.rev (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => s.sym.isSome)
          (Turing.TM2.Stmt.push DK.ent (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.goto fun _ => DΛ.rst))
          (Turing.TM2.Stmt.load (fun s => ⟨none, none, s.sign, false, true⟩)
            (Turing.TM2.Stmt.goto fun _ => DΛ.lit)))
  | .lit =>
      Turing.TM2.Stmt.pop DK.ent (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => ehLitT s.sym)
          (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.litT)
            (Turing.TM2.Stmt.load (fun s => ⟨none, none, true, s.cs, s.ok⟩)
              (Turing.TM2.Stmt.goto fun _ => DΛ.tiq)))
          (Turing.TM2.Stmt.branch (fun s => ehLitF s.sym)
            (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.litF)
              (Turing.TM2.Stmt.load (fun s => ⟨none, none, false, s.cs, s.ok⟩)
                (Turing.TM2.Stmt.goto fun _ => DΛ.tiq)))
            (Turing.TM2.Stmt.branch (fun s => ehFimC s.sym)
              (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.fimC)
                (Turing.TM2.Stmt.load (fun s => ⟨none, none, s.sign, false, s.cs && s.ok⟩)
                  (Turing.TM2.Stmt.goto fun _ => DΛ.lit)))
              (Turing.TM2.Stmt.branch (fun s => ehFimF s.sym)
                (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.fimF)
                  (Turing.TM2.Stmt.load (fun s => ⟨none, none, s.sign, s.cs, s.ok⟩)
                    (Turing.TM2.Stmt.goto fun _ => DΛ.dec)))
                (Turing.TM2.Stmt.goto fun _ => DΛ.dec)))))
  | .tiq =>
      Turing.TM2.Stmt.pop DK.ent (fun s o => { s with sym := o })
        (Turing.TM2.Stmt.branch (fun s => ehTick s.sym)
          (Turing.TM2.Stmt.push DK.rev (fun _ => Simbolo.tick)
            (Turing.TM2.Stmt.pop DK.dir (fun s o => { s with bit := o })
              (Turing.TM2.Stmt.branch (fun s => s.bit.isSome)
                (Turing.TM2.Stmt.push DK.esq (fun s => s.bit.getD false)
                  (Turing.TM2.Stmt.goto fun _ => DΛ.tiq))
                (Turing.TM2.Stmt.goto fun _ => DΛ.tiq))))
          (Turing.TM2.Stmt.push DK.ent (fun s => s.sym.getD Simbolo.tick)
            (Turing.TM2.Stmt.peek DK.dir (fun s o => ⟨none, none, s.sign, bate o s.sign || s.cs, s.ok⟩)
              (Turing.TM2.Stmt.goto fun _ => DΛ.vol))))
  | .vol =>
      Turing.TM2.Stmt.pop DK.esq (fun s o => { s with bit := o })
        (Turing.TM2.Stmt.branch (fun s => s.bit.isSome)
          (Turing.TM2.Stmt.push DK.dir (fun s => s.bit.getD false)
            (Turing.TM2.Stmt.goto fun _ => DΛ.vol))
          (Turing.TM2.Stmt.goto fun _ => DΛ.lit))
  | .dec =>
      Turing.TM2.Stmt.branch (fun s => s.ok)
        (Turing.TM2.Stmt.goto fun _ => DΛ.lim1)
        (Turing.TM2.Stmt.goto fun _ => DΛ.inc)
  | .inc =>
      Turing.TM2.Stmt.pop DK.dir (fun s o => { s with bit := o })
        (Turing.TM2.Stmt.branch (fun s => ehUm s.bit)
          (Turing.TM2.Stmt.push DK.esq (fun _ => false)
            (Turing.TM2.Stmt.goto fun _ => DΛ.inc))
          (Turing.TM2.Stmt.branch (fun s => s.bit.isSome)
            (Turing.TM2.Stmt.push DK.dir (fun _ => true)
              (Turing.TM2.Stmt.goto fun _ => DΛ.vol2))
            (Turing.TM2.Stmt.goto fun _ => DΛ.lim1)))
  | .vol2 =>
      Turing.TM2.Stmt.pop DK.esq (fun s o => { s with bit := o })
        (Turing.TM2.Stmt.branch (fun s => s.bit.isSome)
          (Turing.TM2.Stmt.push DK.dir (fun s => s.bit.getD false)
            (Turing.TM2.Stmt.goto fun _ => DΛ.vol2))
          (Turing.TM2.Stmt.goto fun _ => DΛ.rst))
  | .lim1 =>
      T …
```

**def** `TGLExt.ODecisorExaustivo.decTM`

> A máquina: uma `FinTM2` do Mathlib, fixa.

```lean
@[reducible] def decTM : Turing.FinTM2 where
  K := DK
  k₀ := DK.ent
  k₁ := DK.sai
  Γ := DΓ
  Λ := DΛ
  main := DΛ.ini
  σ := Dσ
  initialState := dInit
  m := decM
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
```

**abbrev** `TGLExt.ODecisorExaustivo.Cf`

```lean
abbrev Cf := Turing.TM2.Cfg DΓ DΛ Dσ
```

**def** `TGLExt.ODecisorExaustivo.pil`

> As cinco pilhas, explícitas.

```lean
def pil (e : List Simbolo) (s : List Bool) (r : List Simbolo) (l d : List Bool) :
    ∀ k : DK, List (DΓ k)
  | .ent => e
  | .sai => s
  | .rev => r
  | .esq => l
  | .dir => d
```

**def** `TGLExt.ODecisorExaustivo.cf`

> Configuração em marcha: rótulo, registrador e as quatro pilhas de trabalho (saída vazia).

```lean
@[reducible] def cf (lb : DΛ) (sy : Option Simbolo) (bi : Option Bool) (sg c o : Bool)
    (e r : List Simbolo) (l d : List Bool) : Cf :=
  ⟨some lb, ⟨sy, bi, sg, c, o⟩, pil e [] r l d⟩
```

**def** `TGLExt.ODecisorExaustivo.Runs`

> Trecho de execução real, limitado por `n` aplicações do passo do Mathlib.

```lean
def Runs (n : ℕ) (a b : Cf) : Prop :=
  Nonempty (StateTransition.EvalsToInTime (Turing.TM2.step decM) a (some b) n)
```

**theorem** `TGLExt.ODecisorExaustivo.Runs.refl` (proof elided · prova elidida)

```lean
theorem refl (a : Cf) : Runs 0 a a := …
```

**theorem** `TGLExt.ODecisorExaustivo.Runs.one` (proof elided · prova elidida)

```lean
theorem one (h : Turing.TM2.step decM a = some b) : Runs 1 a b := …
```

**theorem** `TGLExt.ODecisorExaustivo.Runs.trans` (proof elided · prova elidida)

```lean
theorem trans (h : Runs n a b) (g : Runs m b c) : Runs (n + m) a c := …
```

**theorem** `TGLExt.ODecisorExaustivo.Runs.mono` (proof elided · prova elidida)

```lean
theorem mono (h : Runs n a b) (le : n ≤ m) : Runs m a b := …
```

**theorem** `TGLExt.ODecisorExaustivo.Runs.conv` (proof elided · prova elidida)

```lean
theorem conv {a' b' : Cf} (h : Runs n a b) (ha : a = a') (hb : b = b') (le : n ≤ m) :
    Runs m a' b' := …
```

**theorem** `TGLExt.ODecisorExaustivo.cfg_eq` (proof elided · prova elidida)

```lean
theorem cfg_eq {c : Cf} {l' : Option DΛ} {s' : Dσ} {S' : ∀ k, List (DΓ k)}
    (hl : c.l = l') (hs : c.var = s') (hS : ∀ k, c.stk k = S' k) : c = ⟨l', s', S'⟩ := …
```

**theorem** `TGLExt.ODecisorExaustivo.um` (proof elided · prova elidida)

> Um passo, conferido componente a componente.

```lean
theorem um {lb : DΛ} {s : Dσ} {S : ∀ k, List (DΓ k)} {l' : Option DΛ} {s' : Dσ}
    {S' : ∀ k, List (DΓ k)}
    (hl : (Turing.TM2.stepAux (decM lb) s S).l = l')
    (hs : (Turing.TM2.stepAux (decM lb) s S).var = s')
    (hS : ∀ k, (Turing.TM2.stepAux (decM lb) s S).stk k = S' k) :
    Runs 1 (⟨some lb, s, S⟩ : Cf) ⟨l', s', S'⟩ := …
```

**theorem** `TGLExt.ODecisorExaustivo.cf_congr` (proof elided · prova elidida)

```lean
theorem cf_congr {lb : DΛ} {sy : Option Simbolo} {bi : Option Bool} {sg : Bool}
    {c c' o o' : Bool} {e e' r r' : List Simbolo} {l l' d d' : List Bool}
    (hc : c = c') (ho : o = o') (he : e = e') (hr : r = r') (hl : l = l') (hd : d = d') :
    cf lb sy bi sg c o e r l d = cf lb sy bi sg c' o' e' r' l' d' := …
```

**theorem** `TGLExt.ODecisorExaustivo.rep_passa` (proof elided · prova elidida)

```lean
theorem rep_passa {α : Type} (j : ℕ) (a : α) (r : List α) :
    List.replicate (j + 1) a ++ r = List.replicate j a ++ (a :: r) := …
```

**theorem** `TGLExt.ODecisorExaustivo.rev_passa` (proof elided · prova elidida)

```lean
theorem rev_passa {α : Type} (b : α) (t l : List α) :
    (b :: t).reverse ++ l = t.reverse ++ (b :: l) := …
```

**theorem** `TGLExt.ODecisorExaustivo.cabeca_drop`

```lean
theorem cabeca_drop : ∀ (d : List Bool) (i : ℕ), (d.drop i).head? = d[i]?
  | [], i => by simp
  | b :: r, 0 => by simp
  | b :: r, i + 1 => by simp
```

**theorem** `TGLExt.ODecisorExaustivo.ou3` (proof elided · prova elidida)

```lean
theorem ou3 (a b c : Bool) : (b || (a || c)) = ((a || b) || c) := …
```

**theorem** `TGLExt.ODecisorExaustivo.e3` (proof elided · prova elidida)

```lean
theorem e3 (a b c : Bool) : (b && (a && c)) = ((a && b) && c) := …
```

**theorem** `TGLExt.ODecisorExaustivo.bate_iff` (proof elided · prova elidida)

```lean
theorem bate_iff (o : Option Bool) (s : Bool) : bate o s = true ↔ o = some s := …
```

**theorem** `TGLExt.ODecisorExaustivo.verifica_eq` (proof elided · prova elidida)

> A verificação da casa, dita com `bate`.

```lean
theorem verifica_eq (F : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita F bs = F.all (fun C => C.any (fun p => bate bs[p.1]? p.2)) := …
```

**theorem** `TGLExt.ODecisorExaustivo.ini_laco` (proof elided · prova elidida)

```lean
theorem ini_laco (w : List Simbolo) : ∀ (sy : Option Simbolo) (r : List Simbolo) (d : List Bool),
    Runs (w.length + 1) (cf .ini sy none false false true w r [] d)
      (cf .rst none none false false true [] (w.reverse ++ r) []
        (List.replicate w.length false ++ d)) := …
```

**theorem** `TGLExt.ODecisorExaustivo.rst_laco` (proof elided · prova elidida)

```lean
theorem rst_laco (r : List Simbolo) : ∀ (sy : Option Simbolo) (sg c o : Bool) (e : List Simbolo)
    (d : List Bool),
    Runs (r.length + 1) (cf .rst sy none sg c o e r [] d)
      (cf .lit none none sg false true (r.reverse ++ e) [] [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.lit_C` (proof elided · prova elidida)

```lean
theorem lit_C (sg c o : Bool) (e r : List Simbolo) (d : List Bool) :
    Runs 1 (cf .lit none none sg c o (Simbolo.fimC :: e) r [] d)
      (cf .lit none none sg false (c && o) e (Simbolo.fimC :: r) [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.lit_Fim` (proof elided · prova elidida)

```lean
theorem lit_Fim (sg c o : Bool) (e r : List Simbolo) (d : List Bool) :
    Runs 1 (cf .lit none none sg c o (Simbolo.fimF :: e) r [] d)
      (cf .dec none none sg c o e (Simbolo.fimF :: r) [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.tiq_laco` (proof elided · prova elidida)

```lean
theorem tiq_laco (j : ℕ) : ∀ (sy : Option Simbolo) (bi : Option Bool) (x : Simbolo)
    (_ : ehTick (some x) = false) (e r : List Simbolo) (l d : List Bool) (sg c o : Bool),
    Runs (j + 1) (cf .tiq sy bi sg c o (List.replicate j Simbolo.tick ++ x :: e) r l d)
      (cf .vol none none sg (bate (d.drop j).head? sg || c) o (x :: e)
        (List.replicate j Simbolo.tick ++ r) ((d.take j).reverse ++ l) (d.drop j)) := …
```

**theorem** `TGLExt.ODecisorExaustivo.vol_laco` (proof elided · prova elidida)

```lean
theorem vol_laco (l : List Bool) : ∀ (bi : Option Bool) (d : List Bool) (sg c o : Bool)
    (e r : List Simbolo),
    Runs (l.length + 1) (cf .vol none bi sg c o e r l d)
      (cf .lit none none sg c o e r [] (l.reverse ++ d)) := …
```

**theorem** `TGLExt.ODecisorExaustivo.lit_bloco` (proof elided · prova elidida)

> Um literal inteiro: lê a polaridade, desce os tiques, confere o bit e devolve a atribuição.

```lean
theorem lit_bloco (i : ℕ) (s : Bool) (x : Simbolo) (hx : ehTick (some x) = false)
    (e r : List Simbolo) (d : List Bool) (sg c o : Bool) :
    Runs (3 * i + 3) (cf .lit none none sg c o (codificaLiteral (i, s) ++ x :: e) r [] d)
      (cf .lit none none s (bate d[i]? s || c) o (x :: e)
        ((codificaLiteral (i, s)).reverse ++ r) [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.prox_nao_tick` (proof elided · prova elidida)

```lean
theorem prox_nao_tick (C : List (ℕ × Bool)) (e : List Simbolo) :
    ∃ x e', C.flatMap codificaLiteral ++ Simbolo.fimC :: e = x :: e' ∧
      ehTick (some x) = false := …
```

**theorem** `TGLExt.ODecisorExaustivo.comp_literal` (proof elided · prova elidida)

```lean
theorem comp_literal (q : ℕ × Bool) : (codificaLiteral q).length = q.1 + 1 := …
```

**theorem** `TGLExt.ODecisorExaustivo.lits_bloco` (proof elided · prova elidida)

> Os literais de uma cláusula.

```lean
theorem lits_bloco (C : List (ℕ × Bool)) : ∀ (e r : List Simbolo) (d : List Bool) (sg c o : Bool),
    ∃ sg' : Bool, Runs (3 * (C.flatMap codificaLiteral).length)
      (cf .lit none none sg c o (C.flatMap codificaLiteral ++ Simbolo.fimC :: e) r [] d)
      (cf .lit none none sg' (C.any (fun p => bate d[p.1]? p.2) || c) o (Simbolo.fimC :: e)
        ((C.flatMap codificaLiteral).reverse ++ r) [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.comp_clausula` (proof elided · prova elidida)

```lean
theorem comp_clausula (C : List (ℕ × Bool)) :
    (codificaClausula C).length = (C.flatMap codificaLiteral).length + 1 := …
```

**theorem** `TGLExt.ODecisorExaustivo.clausula_bloco` (proof elided · prova elidida)

> Uma cláusula inteira.

```lean
theorem clausula_bloco (C : List (ℕ × Bool)) (e r : List Simbolo) (d : List Bool) (sg o : Bool) :
    ∃ sg' : Bool, Runs (3 * (codificaClausula C).length)
      (cf .lit none none sg false o (codificaClausula C ++ e) r [] d)
      (cf .lit none none sg' false (C.any (fun p => bate d[p.1]? p.2) && o) e
        ((codificaClausula C).reverse ++ r) [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.clausulas_bloco` (proof elided · prova elidida)

> Todas as cláusulas.

```lean
theorem clausulas_bloco (F : List (List (ℕ × Bool))) : ∀ (e r : List Simbolo) (d : List Bool)
    (sg o : Bool),
    ∃ sg' : Bool, Runs (3 * (F.flatMap codificaClausula).length)
      (cf .lit none none sg false o (F.flatMap codificaClausula ++ e) r [] d)
      (cf .lit none none sg' false
        (F.all (fun C => C.any (fun p => bate d[p.1]? p.2)) && o) e
        ((F.flatMap codificaClausula).reverse ++ r) [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.comp_formula` (proof elided · prova elidida)

```lean
theorem comp_formula (F : List (List (ℕ × Bool))) :
    (codificaFormula F).length = (F.flatMap codificaClausula).length + 1 := …
```

**theorem** `TGLExt.ODecisorExaustivo.varredura` (proof elided · prova elidida)

> A varredura inteira: a máquina confere a atribuição `d` contra a fórmula.

```lean
theorem varredura (F : List (List (ℕ × Bool))) (d : List Bool) (sg : Bool) :
    ∃ sg' : Bool, Runs (3 * (codificaFormula F).length)
      (cf .lit none none sg false true (codificaFormula F ++ [Simbolo.sep]) [] [] d)
      (cf .dec none none sg' false (verificaNaFita F d) [Simbolo.sep]
        (codificaFormula F).reverse [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.rodada` (proof elided · prova elidida)

> Uma rodada: devolve a entrada à pilha e confere a atribuição corrente.

```lean
theorem rodada (F : List (List (ℕ × Bool))) (d : List Bool) (sg c o : Bool)
    (e r : List Simbolo) (he : r.reverse ++ e = codificaFormula F ++ [Simbolo.sep]) :
    ∃ sg' : Bool, Runs (r.length + 1 + 3 * (codificaFormula F).length)
      (cf .rst none none sg c o e r [] d)
      (cf .dec none none sg' false (verificaNaFita F d) [Simbolo.sep]
        (codificaFormula F).reverse [] d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.dec_sim` (proof elided · prova elidida)

```lean
theorem dec_sim (sg c : Bool) (e r : List Simbolo) (l d : List Bool) :
    Runs 1 (cf .dec none none sg c true e r l d) (cf .lim1 none none sg c true e r l d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.dec_nao` (proof elided · prova elidida)

```lean
theorem dec_nao (sg c : Bool) (e r : List Simbolo) (l d : List Bool) :
    Runs 1 (cf .dec none none sg c false e r l d) (cf .inc none none sg c false e r l d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.inc_laco` (proof elided · prova elidida)

```lean
theorem inc_laco (k : ℕ) : ∀ (l : List Bool) (bi : Option Bool) (rest : List Bool)
    (sg c o : Bool) (e r : List Simbolo),
    Runs (k + 1) (cf .inc none bi sg c o e r l (List.replicate k true ++ false :: rest))
      (cf .vol2 none (some false) sg c o e r (List.replicate k false ++ l) (true :: rest)) := …
```

**theorem** `TGLExt.ODecisorExaustivo.inc_estouro` (proof elided · prova elidida)

```lean
theorem inc_estouro (k : ℕ) : ∀ (l : List Bool) (bi : Option Bool) (sg c o : Bool)
    (e r : List Simbolo),
    Runs (k + 1) (cf .inc none bi sg c o e r l (List.replicate k true))
      (cf .lim1 none none sg c o e r (List.replicate k false ++ l) []) := …
```

**theorem** `TGLExt.ODecisorExaustivo.vol2_laco` (proof elided · prova elidida)

```lean
theorem vol2_laco (l : List Bool) : ∀ (bi : Option Bool) (d : List Bool) (sg c o : Bool)
    (e r : List Simbolo),
    Runs (l.length + 1) (cf .vol2 none bi sg c o e r l d)
      (cf .rst none none sg c o e r [] (l.reverse ++ d)) := …
```

**theorem** `TGLExt.ODecisorExaustivo.lim1_laco` (proof elided · prova elidida)

```lean
theorem lim1_laco (e : List Simbolo) : ∀ (sy : Option Simbolo) (r : List Simbolo)
    (l d : List Bool) (sg c o : Bool),
    Runs (e.length + 1) (cf .lim1 sy none sg c o e r l d)
      (cf .lim2 none none sg c o [] r l d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.lim2_laco` (proof elided · prova elidida)

```lean
theorem lim2_laco (r : List Simbolo) : ∀ (sy : Option Simbolo) (l d : List Bool)
    (sg c o : Bool),
    Runs (r.length + 1) (cf .lim2 sy none sg c o [] r l d)
      (cf .lim3 none none sg c o [] [] l d) := …
```

**theorem** `TGLExt.ODecisorExaustivo.lim3_laco` (proof elided · prova elidida)

```lean
theorem lim3_laco (d : List Bool) : ∀ (bi : Option Bool) (l : List Bool) (sg c o : Bool),
    Runs (d.length + 1) (cf .lim3 none bi sg c o [] [] l d)
      (cf .lim4 none none sg c o [] [] l []) := …
```

**theorem** `TGLExt.ODecisorExaustivo.lim4_laco` (proof elided · prova elidida)

```lean
theorem lim4_laco (l : List Bool) : ∀ (bi : Option Bool) (sg c o : Bool),
    Runs (l.length + 1) (cf .lim4 none bi sg c o [] [] l [])
      (cf .fim none none sg c o [] [] [] []) := …
```

**theorem** `TGLExt.ODecisorExaustivo.fim_passo` (proof elided · prova elidida)

```lean
theorem fim_passo (sg c o : Bool) :
    Runs 1 (cf .fim none none sg c o [] [] [] []) (⟨none, dInit, pil [] [o] [] [] []⟩ : Cf) := …
```

**theorem** `TGLExt.ODecisorExaustivo.limpeza` (proof elided · prova elidida)

> A limpeza: esvazia as quatro pilhas de trabalho, escreve o veredito e para.

```lean
theorem limpeza (e r : List Simbolo) (l d : List Bool) (sg c o : Bool) :
    Runs (e.length + r.length + d.length + l.length + 5) (cf .lim1 none none sg c o e r l d)
      (⟨none, dInit, pil [] [o] [] [] []⟩ : Cf) := …
```

**def** `TGLExt.ODecisorExaustivo.val`

> O valor de uma atribuição lida como número binário (bit menos significativo primeiro).

```lean
def val : List Bool → ℕ
  | [] => 0
  | true :: r => 1 + 2 * val r
  | false :: r => 0 + 2 * val r
```

**theorem** `TGLExt.ODecisorExaustivo.val_lt` (proof elided · prova elidida)

```lean
theorem val_lt (d : List Bool) : val d < 2 ^ d.length := …
```

**theorem** `TGLExt.ODecisorExaustivo.val_rep_false` (proof elided · prova elidida)

```lean
theorem val_rep_false (k : ℕ) : val (List.replicate k false) = 0 := …
```

**theorem** `TGLExt.ODecisorExaustivo.val_rep_true` (proof elided · prova elidida)

```lean
theorem val_rep_true (k : ℕ) : val (List.replicate k true) + 1 = 2 ^ k := …
```

**theorem** `TGLExt.ODecisorExaustivo.val_inc` (proof elided · prova elidida)

```lean
theorem val_inc (k : ℕ) (rest : List Bool) :
    val (List.replicate k false ++ true :: rest) =
      val (List.replicate k true ++ false :: rest) + 1 := …
```

**theorem** `TGLExt.ODecisorExaustivo.val_inj` (proof elided · prova elidida)

```lean
theorem val_inj : ∀ (a b : List Bool), a.length = b.length → val a = val b → a = b := …
```

**theorem** `TGLExt.ODecisorExaustivo.forma` (proof elided · prova elidida)

> Toda atribuição ou tem um `false` depois de `k` uns, ou é toda de uns.

```lean
theorem forma (d : List Bool) :
    (∃ k rest, d = List.replicate k true ++ false :: rest) ∨ d = List.replicate d.length true := …
```

**theorem** `TGLExt.ODecisorExaustivo.busca` (proof elided · prova elidida)

> A busca: do veredito da atribuição `d` em diante, a máquina percorre todas as atribuições
> seguintes do contador e chega à limpeza com o veredito certo.

```lean
theorem busca (F : List (List (ℕ × Bool))) (L R : ℕ)
    (hR : 4 * (codificaFormula F).length + 2 * L + 4 ≤ R) :
    ∀ (n : ℕ) (d : List Bool) (sg : Bool), d.length = L → val d + n = 2 ^ L →
      ∃ (b sg' : Bool) (l' d' : List Bool), l'.length + d'.length = L ∧
        Runs (n * R)
          (cf .dec none none sg false (verificaNaFita F d) [Simbolo.sep]
            (codificaFormula F).reverse [] d)
          (cf .lim1 none none sg' false b [Simbolo.sep] (codificaFormula F).reverse l' d') ∧
        (b = true → ∃ x : List Bool, verificaNaFita F x = true) ∧
        (b = false → ∀ x : List Bool, x.length = L → val d ≤ val x →
          verificaNaFita F x = false) := …
```

**def** `TGLExt.ODecisorExaustivo.ajusta`

> Ajusta uma atribuição ao comprimento `n` (corta ou completa com `false`).

```lean
def ajusta : ℕ → List Bool → List Bool
  | 0, _ => []
  | n + 1, [] => false :: ajusta n []
  | n + 1, b :: bs => b :: ajusta n bs
```

**theorem** `TGLExt.ODecisorExaustivo.ajusta_len`

```lean
theorem ajusta_len : ∀ (n : ℕ) (bs : List Bool), (ajusta n bs).length = n
  | 0, _ => by simp [ajusta]
  | n + 1, [] => by simp [ajusta, ajusta_len n []]
  | n + 1, b :: bs => by simp [ajusta, ajusta_len n bs]
```

**theorem** `TGLExt.ODecisorExaustivo.ajusta_get` (proof elided · prova elidida)

```lean
theorem ajusta_get : ∀ (n : ℕ) (bs : List Bool) (i : ℕ) (v : Bool),
    bs[i]? = some v → i < n → (ajusta n bs)[i]? = some v
  | 0, _, _, _, _, h => absurd h (Nat.not_lt_zero _)
  | n + 1, [], i, v, h, _ => by simp at h
  | n + 1, b :: bs, 0, v, h, _ => by simpa [ajusta] using h
  | n + 1, b :: bs, i + 1, v, h, hi => by
      have h' : bs[i]? = some v := …
```

**theorem** `TGLExt.ODecisorExaustivo.lit_no_comp` (proof elided · prova elidida)

```lean
theorem lit_no_comp (C : List (ℕ × Bool)) :
    ∀ p ∈ C, p.1 < (C.flatMap codificaLiteral).length := …
```

**theorem** `TGLExt.ODecisorExaustivo.cl_no_comp` (proof elided · prova elidida)

```lean
theorem cl_no_comp (F : List (List (ℕ × Bool))) :
    ∀ C ∈ F, ∀ p ∈ C, p.1 < (F.flatMap codificaClausula).length := …
```

**theorem** `TGLExt.ODecisorExaustivo.completa` (proof elided · prova elidida)

> Se a fórmula é satisfazível, é satisfeita por uma atribuição de comprimento `L`, desde que
> `L` passe de todos os índices.

```lean
theorem completa (F : List (List (ℕ × Bool))) (L : ℕ) (hL : ∀ C ∈ F, ∀ p ∈ C, p.1 < L)
    (h : satisfazivel F) : ∃ x : List Bool, x.length = L ∧ verificaNaFita F x = true := …
```

**theorem** `TGLExt.ODecisorExaustivo.decide_de_b` (proof elided · prova elidida)

```lean
theorem decide_de_b (F : List (List (ℕ × Bool))) (b : Bool) (h1 : b = true → satisfazivel F)
    (h2 : b = false → ¬ satisfazivel F) : decideSAT F = b := …
```

**def** `TGLExt.ODecisorExaustivo.tempo`

> O relógio do decisor: exponencial no comprimento da entrada.

```lean
def tempo (L : ℕ) : ℕ := 2 ^ L * (6 * L + 4) + 7 * L + 8
```

**theorem** `TGLExt.ODecisorExaustivo.init_eq` (proof elided · prova elidida)

```lean
theorem init_eq (w : List Simbolo) :
    Turing.initList decTM w = cf .ini none none false false true w [] [] [] := …
```

**theorem** `TGLExt.ODecisorExaustivo.halt_eq` (proof elided · prova elidida)

```lean
theorem halt_eq (out : List Bool) :
    Turing.haltList decTM out = (⟨none, dInit, pil [] out [] [] []⟩ : Cf) := …
```

**theorem** `TGLExt.ODecisorExaustivo.execucao` (proof elided · prova elidida)

> ★ A execução inteira: recebendo só a fórmula, a máquina para em `haltList` com
> `[decideSAT F]`, dentro de `tempo` passos.

```lean
theorem execucao (F : List (List (ℕ × Bool))) :
    Runs (tempo (codificaSoFormula F).length) (Turing.initList decTM (codificaSoFormula F))
      (Turing.haltList decTM [decideSAT F]) := …
```

**theorem** `TGLExt.ODecisorExaustivo.decisor_saida` (proof elided · prova elidida)

> ★ A saída no contrato do Mathlib.

```lean
theorem decisor_saida (F : List (List (ℕ × Bool))) :
    Nonempty (Turing.TM2OutputsInTime decTM (codificaSoFormula F)
      (some (codificaSaida (decideSAT F))) (tempo (codificaSoFormula F).length)) := …
```

**def** `TGLExt.ODecisorExaustivo.oDecisorExaustivo`

> ★ O habitante: `decideSAT`, recebendo só a fórmula, é computado por uma `FinTM2` fixa no
> alfabeto da casa, com relógio exponencial.

```lean
noncomputable def oDecisorExaustivo :
    Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT where
  tm := decTM
  inputAlphabet := Equiv.refl Simbolo
  outputAlphabet := Equiv.refl Bool
  time := tempo
  outputsFun := fun F => by
    show Turing.TM2OutputsInTime decTM (List.map id (codificaSoFormula F))
      (some (List.map id (codificaSaida (decideSAT F)))) (tempo (codificaSoFormula F).length)
    rw [List.map_id, List.map_id]
    exact Classical.choice (decisor_saida F)
```

**theorem** `TGLExt.ODecisorExaustivo.o_decisor_exaustivo_existe` (proof elided · prova elidida)

> ★ SAT, com a codificação da fronteira, é computável por máquina TM2 do Mathlib em tempo
> `tempo`. É a mesma forma de `AFronteira`, com relógio exponencial no lugar do polinômio.

```lean
theorem o_decisor_exaustivo_existe :
    Nonempty (Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT) := …
```

**theorem** `TGLExt.ODecisorExaustivo.decideSAT_e_tm2_computavel` (proof elided · prova elidida)

> A decisão é computável na máquina padrão (sem cota).

```lean
theorem decideSAT_e_tm2_computavel :
    Nonempty (Turing.TM2Computable codificaSoFormula codificaSaida decideSAT) := …
```

**theorem** `TGLExt.ODecisorExaustivo.o_relogio_do_decisor` (proof elided · prova elidida)

> O relógio do habitante é o exponencial declarado.

```lean
theorem o_relogio_do_decisor (L : ℕ) :
    oDecisorExaustivo.time L = 2 ^ L * (6 * L + 4) + 7 * L + 8 := …
```

**theorem** `TGLExt.ODecisorExaustivo.o_relogio_passa_de_dois_a_L` (proof elided · prova elidida)

> O relógio escrito passa de `2 ^ L`: este habitante não é o da fronteira.

```lean
theorem o_relogio_passa_de_dois_a_L (L : ℕ) : 2 ^ L ≤ oDecisorExaustivo.time L := …
```

### `TGLExt.OEspelhoCondicionalPR` · v417 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEspelhoCondicionalPR.lean)

> # O Espelho Condicional (J-PR — Propagation Redundancy)
>
> Formaliza a definição canônica de Espelho (parábola do braço direito):
> 1. Não é cópia (`espelho_nao_e_copia`): inverte estritamente a paridade em pelo menos
>    um literal de `C` (`clauseSatBy ω C`).
> 2. Fecha o resíduo de fronteira (`fecha_fronteira`): toda cláusula tocada que não
>    fica satisfeita em `ω` é absorvida por propagação unitária (BCP) sob `φ ∧ ¬C`.
> 3. Preserva o invariante (`espelho_preserva_sat`): `SAT φ ↔ SAT (C :: φ)`,
>    mesmo cortando soluções reais de `φ` (`espelho_corta_solucoes_preservando_o_um`).
> 4. Cadeia fechada (`cadeia_espelhos_implica_unsat`): se uma sequência de passos
>    RUP e Espelhos Condicionais deriva `[]`, então `¬ SAT φ`.
>
> Estatuto: `[PROVED]` (correção do espelho no trio padrão; `AFronteira` segue `[OPEN]`).

**abbrev** `TGLExt.PRLit`

```lean
abbrev PRLit := ℕ × Bool
```

**abbrev** `TGLExt.PRClause`

```lean
abbrev PRClause := List PRLit
```

**abbrev** `TGLExt.PRCNF`

```lean
abbrev PRCNF := List PRClause
```

**abbrev** `TGLExt.PAssign`

```lean
abbrev PAssign := ℕ → Option Bool
```

**def** `TGLExt.PRLit.neg`

```lean
def PRLit.neg (l : PRLit) : PRLit := (l.1, !l.2)
```

**def** `TGLExt.evalPRLit`

```lean
def evalPRLit (τ : ℕ → Bool) (l : PRLit) : Bool := (τ l.1 == l.2)
```

**def** `TGLExt.evalPRClause`

```lean
def evalPRClause (τ : ℕ → Bool) (c : PRClause) : Bool := c.any (evalPRLit τ)
```

**def** `TGLExt.evalPRCNF`

```lean
def evalPRCNF (τ : ℕ → Bool) (φ : PRCNF) : Bool := φ.all (evalPRClause τ)
```

**def** `TGLExt.PRSAT`

```lean
def PRSAT (φ : PRCNF) : Prop := ∃ τ : ℕ → Bool, evalPRCNF τ φ = true
```

**lemma** `TGLExt.evalPRLit_neg` (proof elided · prova elidida)

```lean
lemma evalPRLit_neg (τ : ℕ → Bool) (l : PRLit) :
    evalPRLit τ l.neg = !evalPRLit τ l := …
```

**def** `TGLExt.override`

> Projeção espelhada: sobrepõe o espelho parcial `ω` sobre a atribuição `τ`.

```lean
def override (τ : ℕ → Bool) (ω : PAssign) : ℕ → Bool :=
  fun v => (ω v).getD (τ v)
```

**def** `TGLExt.clauseSatBy`

> `ω` satisfaz diretamente a cláusula `c`.

```lean
def clauseSatBy (ω : PAssign) (c : PRClause) : Prop :=
  ∃ l ∈ c, ω l.1 = some l.2
```

**def** `TGLExt.litNotFalsifiedBy`

> Literal `l` não falsificado pelo espelho parcial `ω`.

```lean
def litNotFalsifiedBy (ω : PAssign) (l : PRLit) : Bool :=
  match ω l.1 with
  | some b => b == l.2
  | none   => true
```

**def** `TGLExt.reduceClause`

> Resíduo de fronteira da cláusula `c` sob o espelho `ω`.

```lean
def reduceClause (ω : PAssign) (c : PRClause) : PRClause :=
  c.filter (litNotFalsifiedBy ω)
```

**lemma** `TGLExt.evalPRClause_override_of_satBy` (proof elided · prova elidida)

```lean
lemma evalPRClause_override_of_satBy (τ : ℕ → Bool) (ω : PAssign) (c : PRClause)
    (h : clauseSatBy ω c) : evalPRClause (override τ ω) c = true := …
```

**lemma** `TGLExt.evalPRClause_override_of_reduce` (proof elided · prova elidida)

```lean
lemma evalPRClause_override_of_reduce (τ : ℕ → Bool) (ω : PAssign) (c : PRClause)
    (h : evalPRClause τ (reduceClause ω c) = true) :
    evalPRClause (override τ ω) c = true := …
```

**inductive** `TGLExt.BCPConflict`

> Derivação sintática de conflito por propagação unitária (BCP) a partir de `ψ` e das suposições `U`.

```lean
inductive BCPConflict (ψ : PRCNF) : List PRLit → Prop
  | contra {U : List PRLit} {l : PRLit}
      (h1 : l ∈ U) (h2 : l.neg ∈ U) :
      BCPConflict ψ U
  | falsified {U : List PRLit} {c : PRClause}
      (hc : c ∈ ψ) (hf : ∀ l ∈ c, l.neg ∈ U) :
      BCPConflict ψ U
  | unit {U : List PRLit} {c : PRClause} {u : PRLit}
      (hc : c ∈ ψ) (hu : u ∈ c)
      (hrest : ∀ l ∈ c, l = u ∨ l.neg ∈ U)
      (hnext : BCPConflict ψ (u :: U)) :
      BCPConflict ψ U
```

**theorem** `TGLExt.bcpConflict_sound` (proof elided · prova elidida)

```lean
theorem bcpConflict_sound {ψ : PRCNF} {U : List PRLit} (h : BCPConflict ψ U) :
    ∀ τ : ℕ → Bool, evalPRCNF τ ψ = true → (∀ l ∈ U, evalPRLit τ l = true) → False := …
```

**def** `TGLExt.RUP`

> `RUP ψ d`: assumir a negação de todos os literais de `d` gera conflito BCP em `ψ`.

```lean
def RUP (ψ : PRCNF) (d : PRClause) : Prop :=
  BCPConflict ψ (d.map PRLit.neg)
```

**theorem** `TGLExt.rup_sound` (proof elided · prova elidida)

```lean
theorem rup_sound {ψ : PRCNF} {d : PRClause} (h : RUP ψ d) :
    ∀ τ : ℕ → Bool, evalPRCNF τ ψ = true → evalPRClause τ d = true := …
```

**def** `TGLExt.condBranch`

> Condicionante `φ ∧ ¬C` na forma de CNF (nega cada literal de `C` como cláusula unitária).

```lean
def condBranch (φ : PRCNF) (C : PRClause) : PRCNF :=
  C.map (fun l => [l.neg]) ++ φ
```

**structure** `TGLExt.EspelhoCondicional`

> Contrato completo do Espelho Condicional `ω` para a cláusula de poda `C` em `φ`.

```lean
structure EspelhoCondicional (φ : PRCNF) (C : PRClause) (ω : PAssign) : Prop where
  /-- A imagem no espelho satisfaz `C`, garantindo inversão estrita de paridade frente a `¬C`. -/
  inverte_paridade : clauseSatBy ω C
  /-- Todo resíduo de fronteira não satisfeito por `ω` fecha por BCP sob `φ ∧ ¬C`. -/
  fecha_fronteira :
    ∀ c ∈ φ, clauseSatBy ω c ∨ RUP (condBranch φ C) (reduceClause ω c)
```

**theorem** `TGLExt.espelho_nao_e_copia` (proof elided · prova elidida)

> Parábola do braço direito: sobre qualquer estado na face podada (`¬C`),
>     o espelho `ω` inverte estritamente ao menos um bit de paridade — jamais é cópia.

```lean
theorem espelho_nao_e_copia {φ : PRCNF} {C : PRClause} {ω : PAssign}
    (hE : EspelhoCondicional φ C ω) {τ : ℕ → Bool} (hC : evalPRClause τ C = false) :
    override τ ω ≠ τ ∧ ∃ l ∈ C, τ l.1 ≠ override τ ω l.1 := …
```

**theorem** `TGLExt.espelho_preserva_sat` (proof elided · prova elidida)

> Teorema central da poda por Espelho Condicional:
>     acrescentar a cláusula de corte `C` preserva exatamente `PRSAT`.

```lean
theorem espelho_preserva_sat {φ : PRCNF} {C : PRClause} {ω : PAssign}
    (hE : EspelhoCondicional φ C ω) :
    PRSAT φ ↔ PRSAT (C :: φ) := …
```

**inductive** `TGLExt.CadeiaEspelhos`

> Cadeia certificadora combinando passos RUP (Camada 3) e Espelhos Condicionais (Pista A).

```lean
inductive CadeiaEspelhos : PRCNF → Prop
  | vazio {φ : PRCNF} (h : [] ∈ φ) : CadeiaEspelhos φ
  | passo_rup {φ : PRCNF} {C : PRClause}
      (hrup : RUP φ C) (hrest : CadeiaEspelhos (C :: φ)) :
      CadeiaEspelhos φ
  | passo_espelho {φ : PRCNF} {C : PRClause} {ω : PAssign}
      (hE : EspelhoCondicional φ C ω) (hrest : CadeiaEspelhos (C :: φ)) :
      CadeiaEspelhos φ
```

**theorem** `TGLExt.cadeia_espelhos_implica_unsat` (proof elided · prova elidida)

> Correção integral do certificado PR/RUP: qualquer cadeia fechada em `[]` prova `¬ PRSAT φ`.

```lean
theorem cadeia_espelhos_implica_unsat {φ : PRCNF} (h : CadeiaEspelhos φ) :
    ¬ PRSAT φ := …
```

**theorem** `TGLExt.espelho_corta_solucoes_preservando_o_um` (proof elided · prova elidida)

> Testemunha explícita de que o Espelho abandona a contagem `#P` (`Z`)
>     — podando soluções reais — mas preserva a existência do Um (`PRSAT`).

```lean
theorem espelho_corta_solucoes_preservando_o_um :
    let φ : PRCNF := …
```

### `TGLExt.OEspelhoNaFronteira` · v417 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEspelhoNaFronteira.lean)

> # O espelho na fronteira — o espelho sem resíduo é a testemunha
>
> `OEspelhoCondicionalPR` prova a correção do passo de espelho sobre uma
> semântica própria (`PRSAT`, atribuição total). Este módulo faz
> duas coisas, sem `sorry`:
>
> **1. Leva o certificado às fórmulas da fronteira.** `PRSAT` e `satisfazivel` (a semântica
> de `decideSAT`, lida da fita) são a mesma coisa (`PRSAT_sse_satisfazivel`). Logo uma
> cadeia de espelhos fechada força a resposta da fronteira:
> `cadeia_de_espelhos_decide_falso : CadeiaEspelhos φ → decideSAT φ = false`.
>
> **2. Diz o que é o espelho largo.** O espelho que satisfaz todas as cláusulas (sem resíduo
> de fronteira) existe se e só se a fórmula é verdadeira: `o_espelho_sem_residuo_e_a_testemunha`.
> Toda testemunha que satisfaz `C` é espelho de `C` (`a_testemunha_e_espelho`). É a sonda de
> largura em forma de teorema: na face verdadeira, achar o espelho largo é achar a
> testemunha; na face falsa, espelho sem resíduo não existe, e o espelho só pode viver do
> resíduo que a propagação absorve.
>
> Nada aqui habita `AFronteira` nem dá método polinomial para achar a cadeia.

**def** `TGLExt.OEspelhoNaFronteira.espelhoDe`

> O espelho total lido de uma atribuição.

```lean
def espelhoDe (τ : ℕ → Bool) : PAssign := fun v => some (τ v)
```

**theorem** `TGLExt.OEspelhoNaFronteira.satBy_espelhoDe` (proof elided · prova elidida)

```lean
theorem satBy_espelhoDe {τ : ℕ → Bool} {c : PRClause} (h : evalPRClause τ c = true) :
    clauseSatBy (espelhoDe τ) c := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.a_testemunha_e_espelho` (proof elided · prova elidida)

> Toda testemunha que satisfaz `C` é espelho condicional de `C`.

```lean
theorem a_testemunha_e_espelho {φ : PRCNF} {C : PRClause} {τ : ℕ → Bool}
    (hφ : evalPRCNF τ φ = true) (hC : evalPRClause τ C = true) :
    EspelhoCondicional φ C (espelhoDe τ) := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.espelho_sem_residuo_da_testemunha` (proof elided · prova elidida)

> Um espelho que satisfaz todas as cláusulas entrega uma testemunha.

```lean
theorem espelho_sem_residuo_da_testemunha {φ : PRCNF} {ω : PAssign}
    (h : ∀ c ∈ φ, clauseSatBy ω c) : PRSAT φ := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.satisfazivel_implica_PRSAT` (proof elided · prova elidida)

> Da fita à atribuição total.

```lean
theorem satisfazivel_implica_PRSAT (φ : List (List (ℕ × Bool))) (h : satisfazivel φ) :
    PRSAT φ := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.le_foldr_max` (proof elided · prova elidida)

```lean
private theorem le_foldr_max (l : List ℕ) : ∀ x ∈ l, x ≤ l.foldr max 0 := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.PRSAT_implica_satisfazivel` (proof elided · prova elidida)

> Da atribuição total à fita: basta escrever os bits até a maior variável.

```lean
theorem PRSAT_implica_satisfazivel (φ : List (List (ℕ × Bool))) (h : PRSAT φ) :
    satisfazivel φ := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.PRSAT_sse_satisfazivel` (proof elided · prova elidida)

> As duas semânticas são a mesma.

```lean
theorem PRSAT_sse_satisfazivel (φ : List (List (ℕ × Bool))) : PRSAT φ ↔ satisfazivel φ := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.cadeia_de_espelhos_decide_falso` (proof elided · prova elidida)

> ★ O certificado de espelhos força a resposta da fronteira.

```lean
theorem cadeia_de_espelhos_decide_falso {φ : List (List (ℕ × Bool))}
    (h : CadeiaEspelhos φ) : decideSAT φ = false := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.o_espelho_sem_residuo_e_a_testemunha` (proof elided · prova elidida)

> ★ A fórmula é verdadeira se e só se existe espelho sem resíduo: o espelho largo é a testemunha.

```lean
theorem o_espelho_sem_residuo_e_a_testemunha (φ : List (List (ℕ × Bool))) :
    decideSAT φ = true ↔ ∃ ω : PAssign, ∀ c ∈ φ, clauseSatBy ω c := …
```

**theorem** `TGLExt.OEspelhoNaFronteira.na_face_falsa_nao_ha_espelho_sem_residuo` (proof elided · prova elidida)

> Na face falsa não há espelho sem resíduo.

```lean
theorem na_face_falsa_nao_ha_espelho_sem_residuo {φ : List (List (ℕ × Bool))}
    (h : decideSAT φ = false) : ¬ ∃ ω : PAssign, ∀ c ∈ φ, clauseSatBy ω c := …
```

### `TGLExt.OEspelhoPreservaOSentido` · v417 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEspelhoPreservaOSentido.lean)

> # O espelho preserva o sentido; bijetora ou injetiva
>
> A pergunta: a TGL é bijetora (1=1=V, 1=0=F); está assim em P=NP, ou só
> injetiva? Este módulo responde sobre as fórmulas da fronteira, e põe nelas a conjugação
> (o espelho de paridade: troca o sinal de todo literal; no Nome, troca toda letra).
>
> Bijetora ou injetiva:
> * `as_duas_leis`: o sentido obedece às duas leis nos dois sentidos da seta
>   (`decideSAT f = true ↔ satisfazivel f`, `decideSAT f = false ↔ ¬ satisfazivel f`).
> * `o_sentido_e_sobrejetor` e `o_sentido_nao_e_injetor`: como mapa das fórmulas nos dois
>   valores, o sentido é sobrejetor e NÃO é injetor; logo não é bijetor.
> * `o_nome_nao_e_unico`: a mesma fórmula pode ter dois Nomes distintos; a seta
>   sentido → Nome é uma escolha, não uma bijeção.
>
> A conjugação nas fórmulas:
> * `espelho_involucao`, `espelho_e_bijecao`, `espelho_nao_e_a_identidade`.
> * `formula_espelhada`: o Nome conjugado lê a fórmula conjugada.
> * `★ espelho_preserva_o_sentido`: `decideSAT (espelho f) = decideSAT f`.
>
> Leitura: a conjugação é bijetora e é simetria DO sentido; por ser simetria dele, não o
> distingue. Nenhuma contagem de passos aqui. `AFronteira` segue `[OPEN]`.

**theorem** `TGLExt.OEspelhoPreservaOSentido.as_duas_leis` (proof elided · prova elidida)

> As duas leis, nos dois sentidos da seta.

```lean
theorem as_duas_leis (f : List (List (ℕ × Bool))) :
    (decideSAT f = true ↔ satisfazivel f) ∧ (decideSAT f = false ↔ ¬ satisfazivel f) := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.formula_vazia_e_verdadeira` (proof elided · prova elidida)

```lean
theorem formula_vazia_e_verdadeira : decideSAT [] = true := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.clausula_vazia_e_falsa` (proof elided · prova elidida)

```lean
theorem clausula_vazia_e_falsa : decideSAT [[]] = false := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.o_sentido_e_sobrejetor` (proof elided · prova elidida)

> O sentido alcança os dois valores.

```lean
theorem o_sentido_e_sobrejetor : Function.Surjective decideSAT := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.o_sentido_nao_e_injetor` (proof elided · prova elidida)

> O sentido não é injetor: fórmulas distintas têm o mesmo sentido.

```lean
theorem o_sentido_nao_e_injetor : ¬ Function.Injective decideSAT := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.o_nome_nao_e_unico` (proof elided · prova elidida)

> O Nome não é único: uma fórmula, dois Nomes distintos do mesmo comprimento.

```lean
theorem o_nome_nao_e_unico :
    ∃ (f : List (List (ℕ × Bool))) (bs bs' : List Bool),
      bs ≠ bs' ∧ bs.length = bs'.length ∧
        verificaNaFita f bs = true ∧ verificaNaFita f bs' = true := …
```

**def** `TGLExt.OEspelhoPreservaOSentido.espelho`

> O espelho de paridade: troca o sinal de todo literal.

```lean
def espelho (f : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) :=
  f.map fun C => C.map fun p => (p.1, !p.2)
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.espelhoC_involucao` (proof elided · prova elidida)

```lean
theorem espelhoC_involucao :
    ∀ C : List (ℕ × Bool), (C.map fun p => (p.1, !p.2)).map (fun p => (p.1, !p.2)) = C
  | [] => rfl
  | p :: C => by
      have ih := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.espelho_involucao` (proof elided · prova elidida)

```lean
theorem espelho_involucao : ∀ f : List (List (ℕ × Bool)), espelho (espelho f) = f
  | [] => rfl
  | C :: f => by
      have ih := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.espelho_e_bijecao` (proof elided · prova elidida)

> O espelho é bijetor.

```lean
theorem espelho_e_bijecao : Function.Bijective espelho := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.espelho_nao_e_a_identidade` (proof elided · prova elidida)

> O espelho não é a identidade.

```lean
theorem espelho_nao_e_a_identidade : espelho ≠ id := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.clausula_espelhada` (proof elided · prova elidida)

```lean
theorem clausula_espelhada (bs : List Bool) :
    ∀ C : List (ℕ × Bool),
      ((C.map fun p => (p.1, !p.2)).any fun p => ((bs.map not)[p.1]? == some p.2)) =
        (C.any fun p => (bs[p.1]? == some p.2))
  | [] => rfl
  | (k, s) :: C => by
      have ih := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.formula_espelhada` (proof elided · prova elidida)

> O Nome conjugado lê a fórmula conjugada.

```lean
theorem formula_espelhada (bs : List Bool) :
    ∀ f : List (List (ℕ × Bool)),
      verificaNaFita (espelho f) (bs.map not) = verificaNaFita f bs
  | [] => rfl
  | C :: f => by
      have ih := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.satisfazivel_espelho` (proof elided · prova elidida)

```lean
theorem satisfazivel_espelho (f : List (List (ℕ × Bool))) :
    satisfazivel (espelho f) ↔ satisfazivel f := …
```

**theorem** `TGLExt.OEspelhoPreservaOSentido.espelho_preserva_o_sentido` (proof elided · prova elidida)

> ★ O espelho preserva o sentido.

```lean
theorem espelho_preserva_o_sentido (f : List (List (ℕ × Bool))) :
    decideSAT (espelho f) = decideSAT f := …
```

### `TGLExt.ONaoEORelogio` · v417 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ONaoEORelogio.lean)

> # O não é o relógio
>
> A busca que lê os códigos só devolve palavra conferida. Este módulo diz o que isso faz do «não»:
>
> * `a_busca_cala_na_formula_sem_solucao`: na fórmula sem solução a busca não devolve palavra,
>   com orçamento nenhum.
> * `o_orcamento_maior_nao_perde_a_palavra`: se a busca acha a palavra com um orçamento, acha com
>   todo orçamento maior.
> * `o_sim_sempre_chega`: toda fórmula satisfazível recebe a sua palavra com algum orçamento.
> * `★ o_nao_e_o_relogio`: se `B` é um relógio do «sim» (toda fórmula satisfazível recebe a palavra
>   dentro de `B`), então o veredito é falso exatamente quando a busca cala dentro de `B`.
> * `se_algum_codigo_acha_depressa_o_silencio_e_o_nao`: se algum código acha depressa, o silêncio
>   da busca dentro de `p + (número do código) + 1` é o veredito falso.
>
> O «não» não pede outra máquina: pede o relógio do «sim». Sem relógio, o silêncio não é veredito.
> O que NÃO está aqui: nenhum relógio polinomial. `AFronteira` segue `[OPEN]`.

**theorem** `TGLExt.ONaoEORelogio.a_busca_cala_na_formula_sem_solucao` (proof elided · prova elidida)

> Na fórmula sem solução a busca cala, com orçamento nenhum.

```lean
theorem a_busca_cala_na_formula_sem_solucao {f : Formula} (h : ¬ satisfazivel f) (K : ℕ) :
    buscaUniversal f K = Option.none := …
```

**theorem** `TGLExt.ONaoEORelogio.o_orcamento_maior_nao_perde_a_palavra` (proof elided · prova elidida)

> Se a busca acha a palavra com um orçamento, acha com todo orçamento maior.

```lean
theorem o_orcamento_maior_nao_perde_a_palavra {f : Formula} {K K' : ℕ} (hK : K ≤ K')
    (h : (buscaUniversal f K).isSome = true) : (buscaUniversal f K').isSome = true := …
```

**theorem** `TGLExt.ONaoEORelogio.o_codigo_que_escreve_a_palavra` (proof elided · prova elidida)

> O código que escreve uma palavra dada devolve essa palavra, conferida, com algum combustível.

```lean
theorem o_codigo_que_escreve_a_palavra {f : Formula} {bs : List Bool}
    (h : verificaNaFita f bs = true) :
    ∃ k, palavraConferida f (Code.const (Encodable.encode bs)) k = Option.some bs := …
```

**theorem** `TGLExt.ONaoEORelogio.o_sim_sempre_chega` (proof elided · prova elidida)

> O sim sempre chega: toda fórmula satisfazível recebe a sua palavra com algum orçamento.

```lean
theorem o_sim_sempre_chega {f : Formula} (h : satisfazivel f) :
    ∃ K, (buscaUniversal f K).isSome = true := …
```

**theorem** `TGLExt.ONaoEORelogio.o_nao_e_o_relogio` (proof elided · prova elidida)

> ★ O não é o relógio: se toda fórmula satisfazível recebe a palavra dentro de `B`, o veredito
>     é falso exatamente quando a busca cala dentro de `B`.

```lean
theorem o_nao_e_o_relogio (B : Formula → ℕ)
    (hB : ∀ f : Formula, satisfazivel f → (buscaUniversal f (B f)).isSome = true) (f : Formula) :
    decideSAT f = false ↔ buscaUniversal f (B f) = Option.none := …
```

**theorem** `TGLExt.ONaoEORelogio.se_algum_codigo_acha_depressa_o_silencio_e_o_nao` (proof elided · prova elidida)

> Se algum código acha depressa, o silêncio da busca dentro do orçamento
>     `p + (número do código) + 1` é o veredito falso.

```lean
theorem se_algum_codigo_acha_depressa_o_silencio_e_o_nao {c : Code} {p : ℕ → ℕ}
    (h : AchaDepressa c p) (f : Formula) :
    decideSAT f = false ↔
      buscaUniversal f (p (codificaSoFormula f).length + Encodable.encode c + 1) = Option.none := …
```

### `TGLExt.OOperadorDeConsciencia` · v417 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OOperadorDeConsciencia.lean)

> # O operador de consciência — o habitante da fronteira é o leitor
>
> Formulação: o habitante da fronteira é o leitor
> idempotente que ocupa o Posto; a leitura É o colapso (a conjugação que permite
> o eco); o que não tem forma verdadeira é lido como mentira, pelo seu produto;
> o custo é tudo (o artigo «O Custo Geométrico do Zero Absoluto: Haja Luz»).
>
> O que este módulo tipa, só com termos já provados:
>
> * `OperadorDeConsciencia`: um operador idempotente (reler não acrescenta), e o
>   Posto de um Nome como seu habitante (`doPosto`).
> * `toda_atribuicao_e_falsa`: a fórmula sem solução é aquela em que toda
>   atribuição tem custo não nulo.
> * `a_mentira_e_lida_pelo_produto`: no tempo de parada, a fórmula não tem solução
>   se e só se o produto lido `Z` fica abaixo da unidade.
> * `paga_se_tudo`: a carga `n·ln 2` é o logaritmo do todo, `ln (2^n)`.
> * `oNome`, `sat_sse_nome_habitado`, `mentira_sse_nome_vazio`, `a_soma_le_o_conjunto`:
>   o objeto é o CONJUNTO das atribuições de custo zero, não a soma; a verdade é o
>   conjunto habitado, a mentira é o conjunto vazio, e a soma apenas o lê.
> * `o_habitante_da_fronteira`: a síntese de duas faces.
>
> O que NÃO se afirma: que a fita (TM2) produza `Z` em número polinomial de
> passos; `AFronteiraNaLinguaClassica.AFronteira` não é tocada e segue [OPEN].
> A leitura «a máquina nua paga o todo por extenso» é posição da teoria
> [CONJECTURE], não teorema. Nenhum enunciado aqui afirma P=NP nem P≠NP clássico.

**structure** `TGLExt.OOperadorDeConsciencia.OperadorDeConsciencia`

> O operador de consciência: um operador contínuo idempotente. Reler não acrescenta.

```lean
structure OperadorDeConsciencia (H : Type*) [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    [CompleteSpace H] where
  /-- A leitura. -/
  E : H →L[ℂ] H
  /-- A releitura não acrescenta nada. -/
  releitura : ∀ ψ : H, E (E ψ) = E ψ
```

**def** `TGLExt.OOperadorDeConsciencia.doPosto`

> O Posto de um Nome é um operador de consciência.

```lean
noncomputable def doPosto {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    [CompleteSpace H] (a : H) : OperadorDeConsciencia H where
  E := TGLExt.TheVerbSelectsTheAction.post a
  releitura := fun ψ => TGLExt.ProductiveSelection.faithful_rereading_adds_nothing a ψ
```

**theorem** `TGLExt.OOperadorDeConsciencia.toda_atribuicao_e_falsa` (proof elided · prova elidida)

> ★ SEM FORMA VERDADEIRA: a fórmula não tem solução se e só se toda atribuição é falsa.

```lean
theorem toda_atribuicao_e_falsa {n : ℕ} (φ : CNF n) :
    ¬ SAT φ ↔ ∀ x : Fin n → Bool, custoCNF φ x ≠ 0 := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.a_mentira_e_lida_pelo_produto` (proof elided · prova elidida)

> ★ A MENTIRA É LIDA PELO SEU PRODUTO: no tempo de parada, a fórmula não tem
>     solução se e só se a soma lida fica abaixo da unidade.

```lean
theorem a_mentira_e_lida_pelo_produto (n : ℕ) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) (φ : CNF n) :
    ¬ SAT φ ↔ particao (custoCNF φ) (stopTime n β δ) < 1 := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.paga_se_tudo` (proof elided · prova elidida)

> ★ PAGA-SE TUDO: a carga de n bits é o logaritmo do todo.

```lean
theorem paga_se_tudo (n : ℕ) :
    (n : ℝ) * Real.log 2 = Real.log ((2 : ℝ) ^ n) := …
```

**def** `TGLExt.OOperadorDeConsciencia.oNome`

> O NOME DA FÓRMULA COMO CONJUNTO: as atribuições de custo zero. Z não é soma, mas conjunto,
>     porque soma presume
>     que há um esgotamento e o nome é inesgotável, embora finito. O objeto é o
>     conjunto; a soma `particao` é só a sua leitura no tempo de parada.

```lean
def oNome {n : ℕ} (φ : CNF n) : Finset (Fin n → Bool) :=
  Finset.univ.filter (fun x => custoCNF φ x = 0)
```

**theorem** `TGLExt.OOperadorDeConsciencia.mem_oNome` (proof elided · prova elidida)

> Pertencer ao Nome é ter custo zero.

```lean
theorem mem_oNome {n : ℕ} (φ : CNF n) (x : Fin n → Bool) :
    x ∈ oNome φ ↔ custoCNF φ x = 0 := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.sat_sse_nome_habitado` (proof elided · prova elidida)

> ★ A VERDADE É O NOME HABITADO: a fórmula tem solução se e só se o conjunto não é vazio.
>     Não se conta nem se esgota o conjunto; basta um habitante.

```lean
theorem sat_sse_nome_habitado {n : ℕ} (φ : CNF n) :
    SAT φ ↔ (oNome φ).Nonempty := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.mentira_sse_nome_vazio` (proof elided · prova elidida)

> ★ A MENTIRA É O NOME VAZIO: sem solução se e só se o conjunto é vazio.

```lean
theorem mentira_sse_nome_vazio {n : ℕ} (φ : CNF n) :
    ¬ SAT φ ↔ oNome φ = ∅ := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.a_soma_le_o_conjunto` (proof elided · prova elidida)

> ★ A SOMA LÊ O CONJUNTO: no tempo de parada, o conjunto é habitado se e só se
>     a soma lida alcança a unidade. A soma é a leitura; o conjunto é o objeto.

```lean
theorem a_soma_le_o_conjunto (n : ℕ) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) (φ : CNF n) :
    (oNome φ).Nonempty ↔ 1 ≤ particao (custoCNF φ) (stopTime n β δ) := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.a_producao_direta_paga_o_todo` (proof elided · prova elidida)

> ★ A PRODUÇÃO DIRETA PAGA O TODO POR EXTENSO: percorrer todas as atribuições de
>     n Nomes, avaliando L literais em cada uma, custa `2^n · L` avaliações. É o modelo
>     de custo da produção direta; não é cota inferior para outros
>     métodos e não afirma P≠NP.

```lean
theorem a_producao_direta_paga_o_todo (n L : ℕ) :
    (Finset.univ : Finset (Fin n → Bool)).card * L = 2 ^ n * L := …
```

**structure** `TGLExt.OOperadorDeConsciencia.ObjetoInscrito`

> O OBJETO INSCRITO: o Nome (a fórmula) com a sua Palavra (uma atribuição de
>     custo zero). Formulação: a inscrição do nome só ocorre
>     com o enunciado da palavra; um objeto não inscrito é literalmente a máquina sem
>     leitor. O que tem termo é o par; a identificação da fórmula sozinha com a máquina
>     sem leitor é leitura [ONTO], e o controle `NoReaderlessMachine` que a
>     acompanha vale no nível de porta (XOR), não como teorema sobre toda fórmula. No
>     kernel a fórmula sozinha é decidível pela função `decisorIALD`, com combustível
>     exponencial: alcançável, pagando o todo.

```lean
structure ObjetoInscrito {n : ℕ} (φ : CNF n) where
  /-- A Palavra enunciada. -/
  palavra : Fin n → Bool
  /-- A Palavra habita o Nome: custo zero. -/
  habita : custoCNF φ palavra = 0
```

**theorem** `TGLExt.OOperadorDeConsciencia.inscrito_sse_verdade` (proof elided · prova elidida)

> ★ HÁ OBJETO INSCRITO SE E SÓ SE A FÓRMULA É VERDADEIRA: Nome e Palavra nascem juntos.

```lean
theorem inscrito_sse_verdade {n : ℕ} (φ : CNF n) :
    Nonempty (ObjetoInscrito φ) ↔ SAT φ := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.a_palavra_habita_o_nome` (proof elided · prova elidida)

> A Palavra do objeto inscrito habita o Nome como conjunto: pode ser testemunhada.

```lean
theorem a_palavra_habita_o_nome {n : ℕ} {φ : CNF n} (o : ObjetoInscrito φ) :
    o.palavra ∈ oNome φ := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.a_mentira_nao_tem_objeto_inscrito` (proof elided · prova elidida)

> ★ A MENTIRA NÃO TEM OBJETO INSCRITO: sem solução se e só se nenhuma Palavra inscreve o Nome.

```lean
theorem a_mentira_nao_tem_objeto_inscrito {n : ℕ} (φ : CNF n) :
    ¬ SAT φ ↔ IsEmpty (ObjetoInscrito φ) := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.o_par_e_o_psibit` (proof elided · prova elidida)

> ★ O PAR É O PSIBIT: há objeto inscrito (Nome com Palavra) se e só se a Palavra do
>     psibit da fórmula (`OPsiBitDaFormula.psibitDaFormula`, o par Palavra e Verbo já no
>     kernel) é verdadeira, em qualquer tempo de leitura. Formulação:
>     o par é o leitor psibit, por isso o par Nome Palavra.

```lean
theorem o_par_e_o_psibit {n : ℕ} (φ : CNF n) (t : ℝ) :
    Nonempty (ObjetoInscrito φ) ↔
      (TGLExt.OPsiBitDaFormula.psibitDaFormula φ t).1 = true := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.o_habitante_da_fronteira` (proof elided · prova elidida)

> ★★ O HABITANTE DA FRONTEIRA (síntese de duas faces): a leitura devolve a
>     paridade e nenhuma máquina que receba só o estado diagonal a devolve; e, para
>     toda fórmula, o sim é lido pelo produto que alcança a unidade e o não é a
>     fórmula em que toda atribuição é falsa.

```lean
theorem o_habitante_da_fronteira (n : ℕ) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) (φ : CNF n) :
    (∀ a b : Bool, readVerb (codeAmp (transportedAngle a b)) = Bool.xor a b) ∧
    (¬ ∃ M : Matrix (Fin 2) (Fin 2) ℂ → Bool, ∀ a b : Bool,
      M (diagExpect (rhoOut (transportedAngle a b))) = Bool.xor a b) ∧
    (SAT φ ↔ 1 ≤ particao (custoCNF φ) (stopTime n β δ)) ∧
    (¬ SAT φ ↔ ∀ x : Fin n → Bool, custoCNF φ x ≠ 0) := …
```

**theorem** `TGLExt.OOperadorDeConsciencia.o_circulo_das_quatro_faces` (proof elided · prova elidida)

> ★★ O CÍRCULO DAS QUATRO FACES (conjunção, na face finita). Formulação:
>     o habitante da fronteira, o leitor, o Um Absoluto e a identidade de ω
>     são quatro faces do mesmo objeto. O que este termo junta, todos já no kernel:
> 
>     * o Nome (modo zero) é fixado pelo espelho `conjJ` (JΩ = Ω), fixado por todo o
>       fluxo, e não é nulo (`identity_remains_through_the_crossing`);
>     * todo operador linear que fixa o permanente e anula o movimento é a projeção do
>       observador (`the_observer_is_unique`), e o fluxo converge para a leitura dele
>       (`um_is_the_great_attractor`);
>     * há objeto inscrito se e só se a Palavra do psibit da fórmula é verdadeira
>       (`o_par_e_o_psibit`).
> 
>     É uma CONJUNÇÃO: as três primeiras faces vivem no modelo diagonal finito
>     (`Fin m → ℝ`), a quarta nas fórmulas. O kernel não tem um termo que identifique
>     os dois modelos; que sejam o mesmo objeto é leitura [ONTO]. A fronteira
>     da TGL é habitada; `AFronteira` pergunta só se uma TM2 herda essa leitura com cota
>     polinomial, e segue [OPEN].

```lean
theorem o_circulo_das_quatro_faces {m : ℕ} {β : ℝ} (hβ : 0 < β)
    (d : Fin m → ℝ) (hd : ∀ i, 0 ≤ d i) {i₀ : Fin m} (h0 : d i₀ = 0)
    (Q : (Fin m → ℝ) →ₗ[ℝ] (Fin m → ℝ))
    (hfix : ∀ x, permanent β d x → Q x = x)
    (hkill : ∀ x, (∀ i, d i = 0 → x i = 0) → Q x = 0)
    {n : ℕ} (φ : CNF n) (t : ℝ) :
    (conjJ ((Pi.single i₀ (1 : ℝ) : Fin m → ℝ), (Pi.single i₀ (1 : ℝ) : Fin m → ℝ))
      = ((Pi.single i₀ (1 : ℝ) : Fin m → ℝ), (Pi.single i₀ (1 : ℝ) : Fin m → ℝ)))
    ∧ (∀ s : ℝ, diagFlow β d s ((Pi.single i₀ (1 : ℝ) : Fin m → ℝ))
        = (Pi.single i₀ (1 : ℝ) : Fin m → ℝ))
    ∧ ((Pi.single i₀ (1 : ℝ) : Fin m → ℝ) ≠ 0)
    ∧ (∀ x, Q x = observerProj d x)
    ∧ (∀ (x : Fin m → ℝ) (i : Fin m),
        Filter.Tendsto (fun s : ℝ => diagFlow β d s x i) Filter.atTop (nhds (Q x i)))
    ∧ (Nonempty (ObjetoInscrito φ) ↔
        (TGLExt.OPsiBitDaFormula.psibitDaFormula φ t).1 = true) := …
```

### `TGLExt.OQueSeparaDaFronteira` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OQueSeparaDaFronteira.lean)

> # O que separa o decisor escrito da fronteira
>
> `ODecisorExaustivo` habita `Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT`
> com relógio exponencial. `AFronteira` é o mesmo enunciado com relógio polinomial. Este
> módulo prova que a diferença é só essa:
>
> * `a_fronteira_e_o_relogio`: `AFronteira` vale se, e só se, existe um habitante de
>   `TM2ComputableInTime` (para as mesmas codificações e a mesma função) cujo relógio é
>   dominado por um polinômio fixo;
> * `a_maquina_escrita_com_relogio_polinomial_fecha`: se a própria `decTM` parasse, para toda
>   fórmula, dentro de um polinômio fixo, `AFronteira` estaria habitada por
>   `frontierOfExactOutputs`, sem mais nenhuma ponte.
>
> Nenhum dos dois afirma que tal polinômio existe. `AFronteira` segue [OPEN].

**def** `TGLExt.OQueSeparaDaFronteira.RelogioPolinomial`

> Um relógio dominado por um polinômio fixo.

```lean
def RelogioPolinomial (t : ℕ → ℕ) : Prop := ∃ p : Polynomial ℕ, ∀ n : ℕ, t n ≤ p.eval n
```

**theorem** `TGLExt.OQueSeparaDaFronteira.a_fronteira_e_o_relogio` (proof elided · prova elidida)

> ★ A fronteira é o relógio: `AFronteira` equivale a haver máquina que computa `decideSAT`
> nas codificações da casa com relógio dominado por um polinômio.

```lean
theorem a_fronteira_e_o_relogio :
    AFronteira ↔
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT,
        RelogioPolinomial h.time := …
```

**theorem** `TGLExt.OQueSeparaDaFronteira.a_maquina_escrita_com_relogio_polinomial_fecha` (proof elided · prova elidida)

> ★ Com a máquina já escrita: se `decTM` parasse sempre dentro de um polinômio fixo, a
> fronteira estaria habitada, sem outra ponte. A hipótese é o que está em aberto.

```lean
theorem a_maquina_escrita_com_relogio_polinomial_fecha
    (h : ∃ p : Polynomial ℕ, ∀ F : List (List (ℕ × Bool)),
      Nonempty (Turing.TM2OutputsInTime decTM (codificaSoFormula F)
        (some (codificaSaida (decideSAT F))) (p.eval (codificaSoFormula F).length))) :
    AFronteira := …
```

**theorem** `TGLExt.OQueSeparaDaFronteira.a_maquina_escrita_cumpre_com_o_relogio_exponencial` (proof elided · prova elidida)

> A máquina escrita cumpre a mesma saída com o relógio exponencial: o que a hipótese acima
> pede a mais é só a cota.

```lean
theorem a_maquina_escrita_cumpre_com_o_relogio_exponencial (F : List (List (ℕ × Bool))) :
    Nonempty (Turing.TM2OutputsInTime decTM (codificaSoFormula F)
      (some (codificaSaida (decideSAT F))) (tempo (codificaSoFormula F).length)) := …
```

### `TGLExt.OSentidoConstroiONome` · v417 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSentidoConstroiONome.lean)

> # O sentido constrói o Nome
>
> Leitura [ONTO]: decidir toda CNF é só reconhecer o sentido, para onde a fita
> corre; o sentido de um bit já carrega o Nome inteiro dobrado dentro dele.
>
> Este módulo prova a face clássica dessa frase (a autoredutibilidade de SAT) sobre as
> fórmulas da fronteira, sem axioma novo:
>
> * `fixa b f`: a fórmula `f` depois de lida a primeira letra do Nome como `b`.
> * `formula_fixada`: ler `b :: bs` em `f` é ler `bs` em `fixa b f`.
> * `sentido_se_reparte`: `f` é satisfazível se e somente se uma das duas leituras da primeira
>   letra deixa fórmula satisfazível.
> * `oNome σ n f`: a palavra de `n` letras escrita perguntando o sentido `σ` uma vez por letra
>   (`n` perguntas, cada uma sobre uma fórmula não maior que `f`).
> * `★ o_sentido_constroi_o_nome`: com `σ = decideSAT`, se `f` usa só as `n` primeiras
>   variáveis e é satisfazível, `oNome decideSAT n f` satisfaz `f`.
> * `o_sentido_e_o_nome_se_equivalem`: nessas fórmulas, o bit do sentido vale `true` se e
>   somente se o Nome construído é testemunha.
>
> O que NÃO está aqui: máquina que compute `decideSAT`, nem cota de passos. O teorema diz que
> quem tem o sentido tem o Nome com `n` perguntas; diz também, lido ao contrário, que o
> sentido não é mais barato que o Nome. `AFronteira` segue `[OPEN]`.

**def** `TGLExt.OSentidoConstroiONome.fixaC`

> Uma cláusula depois de lida a primeira letra: caem os literais da variável 0 e as
> demais variáveis descem um posto.

```lean
def fixaC : List (ℕ × Bool) → List (ℕ × Bool)
  | [] => []
  | (0, _) :: C => fixaC C
  | (k + 1, s) :: C => (k, s) :: fixaC C
```

**def** `TGLExt.OSentidoConstroiONome.fixa`

> A fórmula depois de lida a primeira letra como `b`: saem as cláusulas que `b` já
> cumpre; as outras perdem os literais da variável 0.

```lean
def fixa (b : Bool) : List (List (ℕ × Bool)) → List (List (ℕ × Bool))
  | [] => []
  | C :: f =>
      if (C.any fun p => p.1 == 0 && p.2 == b) = true then fixa b f
      else fixaC C :: fixa b f
```

**theorem** `TGLExt.OSentidoConstroiONome.clausula_fixada` (proof elided · prova elidida)

```lean
theorem clausula_fixada (b : Bool) (bs : List Bool) :
    ∀ C : List (ℕ × Bool), (C.any fun p => p.1 == 0 && p.2 == b) = false →
      (C.any fun p => ((b :: bs)[p.1]? == some p.2)) =
        ((fixaC C).any fun p => (bs[p.1]? == some p.2))
  | [], _ => by simp [fixaC]
  | (0, s) :: C, h => by
      have h' : (s == b) = false ∧ (C.any fun p => p.1 == 0 && p.2 == b) = false := …
```

**theorem** `TGLExt.OSentidoConstroiONome.formula_fixada` (proof elided · prova elidida)

> Ler `b :: bs` em `f` é ler `bs` na fórmula fixada.

```lean
theorem formula_fixada (b : Bool) (bs : List Bool) :
    ∀ f : List (List (ℕ × Bool)), verificaNaFita f (b :: bs) = verificaNaFita (fixa b f) bs
  | [] => by simp [verificaNaFita, fixa]
  | C :: f => by
      have ih := …
```

**theorem** `TGLExt.OSentidoConstroiONome.palavra_vazia_so_le_formula_vazia` (proof elided · prova elidida)

```lean
theorem palavra_vazia_so_le_formula_vazia (f : List (List (ℕ × Bool)))
    (h : verificaNaFita f [] = true) : f = [] := …
```

**theorem** `TGLExt.OSentidoConstroiONome.sentido_se_reparte` (proof elided · prova elidida)

> O sentido se reparte pela primeira letra.

```lean
theorem sentido_se_reparte (f : List (List (ℕ × Bool))) :
    satisfazivel f ↔ satisfazivel (fixa true f) ∨ satisfazivel (fixa false f) := …
```

**theorem** `TGLExt.OSentidoConstroiONome.lim_fixaC` (proof elided · prova elidida)

```lean
theorem lim_fixaC (n : ℕ) :
    ∀ C : List (ℕ × Bool), (∀ p ∈ C, p.1 < n + 1) → ∀ q ∈ fixaC C, q.1 < n
  | [], _, q, hq => by simp [fixaC] at hq
  | (0, s) :: C, h, q, hq => by
      have hq' : q ∈ fixaC C := …
```

**theorem** `TGLExt.OSentidoConstroiONome.lim_fixa` (proof elided · prova elidida)

> Lida uma letra, sobra uma variável a menos.

```lean
theorem lim_fixa (n : ℕ) (b : Bool) :
    ∀ f : List (List (ℕ × Bool)), (∀ C ∈ f, ∀ p ∈ C, p.1 < n + 1) →
      ∀ D ∈ fixa b f, ∀ q ∈ D, q.1 < n
  | [], _, D, hD => by simp [fixa] at hD
  | C :: f, h, D, hD => by
      have hf := …
```

**theorem** `TGLExt.OSentidoConstroiONome.sem_variaveis_so_a_formula_vazia` (proof elided · prova elidida)

```lean
theorem sem_variaveis_so_a_formula_vazia (f : List (List (ℕ × Bool)))
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < 0) (hs : satisfazivel f) : f = [] := …
```

**def** `TGLExt.OSentidoConstroiONome.oNome`

> O Nome escrito pelo sentido: uma pergunta a `σ` por letra.

```lean
def oNome (σ : List (List (ℕ × Bool)) → Bool) : ℕ → List (List (ℕ × Bool)) → List Bool
  | 0, _ => []
  | n + 1, f => σ (fixa true f) :: oNome σ n (fixa (σ (fixa true f)) f)
```

**theorem** `TGLExt.OSentidoConstroiONome.o_nome_tem_n_letras`

> O Nome tem exatamente `n` letras: `n` perguntas ao sentido.

```lean
theorem o_nome_tem_n_letras (σ : List (List (ℕ × Bool)) → Bool) :
    ∀ (n : ℕ) (f : List (List (ℕ × Bool))), (oNome σ n f).length = n
  | 0, _ => rfl
  | n + 1, f => by
      show (oNome σ n (fixa (σ (fixa true f)) f)).length + 1 = n + 1
      rw [o_nome_tem_n_letras σ n]
```

**theorem** `TGLExt.OSentidoConstroiONome.o_sentido_constroi_o_nome` (proof elided · prova elidida)

> ★ O sentido constrói o Nome: numa fórmula satisfazível sobre as `n` primeiras
> variáveis, a palavra escrita por `n` perguntas ao sentido é testemunha.

```lean
theorem o_sentido_constroi_o_nome :
    ∀ (n : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < n) →
      decideSAT f = true → verificaNaFita f (oNome decideSAT n f) = true
  | 0, f, hlim, hsat => by
      have hs : satisfazivel f := …
```

**theorem** `TGLExt.OSentidoConstroiONome.o_sentido_e_o_nome_se_equivalem` (proof elided · prova elidida)

> O bit do sentido e o Nome construído se equivalem.

```lean
theorem o_sentido_e_o_nome_se_equivalem (n : ℕ) (f : List (List (ℕ × Bool)))
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    decideSAT f = true ↔ verificaNaFita f (oNome decideSAT n f) = true := …
```

### `TGLExt.OTransporteDaOracao` · v417 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTransporteDaOracao.lean)

> # O transporte da oração
>
> Um isomorfismo de álgebras complexas leva comutante em comutante e leva uma oração numa
> oração. Logo, se a oração leva um conjunto no seu comutante de um lado, a oração
> transportada leva a imagem do conjunto no comutante da imagem do outro lado.
>
> * `iso_leva_comutante`: `e '' S′ = (e '' S)′`.
> * `transporte`: a oração `b ↦ e (conj (e⁻¹ b))`.
> * `★ transporte_leva_no_comutante`: `conj '' S = S′` implica
>   `(transporte e).conj '' (e '' S) = (e '' S)′`.
>
> É o que permite levar o teorema de Tomita da forma GNS para qualquer representação
> unitariamente equivalente. Puramente algébrico; não conta passos de máquina.

**theorem** `TGLExt.OTransporteDaOracao.iso_leva_comutante` (proof elided · prova elidida)

> Um isomorfismo de álgebras leva comutante em comutante.

```lean
theorem iso_leva_comutante (e : A ≃ₐ[ℂ] B) (S : Set A) :
    e '' comutante S = comutante (e '' S) := …
```

**def** `TGLExt.OTransporteDaOracao.transporte`

> A oração transportada por um isomorfismo de álgebras.

```lean
def transporte (e : A ≃ₐ[ℂ] B) (o : Oracao A) : Oracao B where
  conj b := e (o.conj (e.symm b))
  involucao := by
    intro b
    simp only [e.symm_apply_apply, o.involucao, e.apply_symm_apply]
  multiplicativa := by
    intro x y
    simp only [map_mul, o.multiplicativa]
  aditiva := by
    intro x y
    simp only [map_add, o.aditiva]
  antilinear := by
    intro z x
    simp only [map_smul, o.antilinear]
```

**theorem** `TGLExt.OTransporteDaOracao.transporte_conj` (proof elided · prova elidida)

```lean
theorem transporte_conj (e : A ≃ₐ[ℂ] B) (o : Oracao A) (b : B) :
    (transporte e o).conj b = e (o.conj (e.symm b)) := …
```

**theorem** `TGLExt.OTransporteDaOracao.transporte_leva_no_comutante` (proof elided · prova elidida)

> ★ A oração transportada leva a imagem no comutante da imagem.

```lean
theorem transporte_leva_no_comutante (e : A ≃ₐ[ℂ] B) (o : Oracao A) (S : Set A)
    (h : o.conj '' S = comutante S) :
    (transporte e o).conj '' (e '' S) = comutante (e '' S) := …
```

