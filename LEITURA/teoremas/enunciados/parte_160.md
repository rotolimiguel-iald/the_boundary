<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 160 of 179 · parte 160 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_159.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_161.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AMaquinaDasMortesNaFita` · v419 · 184 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaDasMortesNaFita.lean)

> # A máquina das mortes na fita (passo 2, segunda etapa)
>
> O algoritmo de `TGLExt.AMaquinaDasMortes` (as mortes feitas sobre a sombra, sem repetição) escrito como
> `Turing.FinTM2` do Mathlib, no alfabeto da fronteira: recebe SÓ a fórmula (`codificaSoFormula`) e escreve um bit.
>
> * Cada cláusula vira um vetor de `2L` bits (`L` = comprimento da entrada): a letra `i` ocupa as posições `2i`
>   (afirma) e `2i+1` (nega). É a `marca` da cláusula, escrita em bits.
> * `mortesTM`: doze pilhas de trabalho e 38 rótulos. Uma rodada mata a letra do topo de todos os vetores:
>   separa os que só afirmam (`A`), só negam (`B`) e não a têm (`C`); a tautologia sai; insere `C` e cada
>   par `a ∨ b` (`ou`) na nova sombra, SEM REPETIÇÃO (comparação bit a bit com cada vetor já escrito).
>   Depois de `L` rodadas a sombra é vazia ou é o vetor vazio.
> * `algo f`: o mesmo algoritmo em listas, exatamente como a máquina o executa.
>
> **Derivado.**
>
> 1. ★ `execucao`: para TODA fórmula, a máquina para em `haltList` com `[algo f]`, dentro de
>    `tempo L (tamanho f)` passos, `tamanho f` = a maior sombra ao longo das rodadas. `a_saida`: o mesmo, no
>    contrato `Turing.TM2OutputsInTime` do Mathlib.
> 2. ★ `tempo_poli`: `tempo L M ≤ 400·(L+1)³·(M+1)³`. O relógio é polinomial no comprimento da entrada e no
>    tamanho da maior sombra; `tempo_mono`: monótono em `M`.
>
> O que este módulo NÃO diz: que `algo f = decideSAT f` (isso é a ponte com a sombra, no módulo seguinte) nem
> que a maior sombra é polinomial em toda fórmula (não é: casa dos pombos de Haken, sem a diagonal, exponencial no número de buracos [KNOWN, Haken]). `AFronteira` segue
> [OPEN].

**def** `TGLExt.AMaquinaDasMortesNaFita.liga`

> Liga o bit `j` do vetor.

```lean
def liga (v : List Bool) (j : ℕ) : List Bool := v.set j true
```

**def** `TGLExt.AMaquinaDasMortesNaFita.passoLit`

> O vetor da cláusula: `2L` bits, a letra `i` nas posições `2i` (afirma) e `2i+1` (nega).

```lean
def passoLit (v : List Bool) (q : ℕ × Bool) : List Bool := liga v (2 * q.1 + if q.2 then 0 else 1)
```

**def** `TGLExt.AMaquinaDasMortesNaFita.vetor`

```lean
def vetor (L : ℕ) (C : List (ℕ × Bool)) : List Bool :=
  C.foldl passoLit (List.replicate (2 * L) false)
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ins`

> Inserir sem repetir.

```lean
def ins (S : List (List Bool)) (r : List Bool) : List (List Bool) :=
  if r ∈ S then S else r :: S
```

**def** `TGLExt.AMaquinaDasMortesNaFita.inicial`

> A sombra inicial.

```lean
def inicial (L : ℕ) (f : List (List (ℕ × Bool))) : List (List Bool) :=
  f.foldl (fun S C => ins S (vetor L C)) []
```

**def** `TGLExt.AMaquinaDasMortesNaFita.parte`

> Separar pela letra do topo: só afirma, só nega, sem a letra (a tautologia sai).

```lean
def parte (ABC : List (List Bool) × List (List Bool) × List (List Bool)) (v : List Bool) :
    List (List Bool) × List (List Bool) × List (List Bool) :=
  match v with
  | true :: false :: t => (t :: ABC.1, ABC.2.1, ABC.2.2)
  | false :: true :: t => (ABC.1, t :: ABC.2.1, ABC.2.2)
  | false :: false :: t => (ABC.1, ABC.2.1, t :: ABC.2.2)
  | _ => ABC
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ou`

```lean
def ou (a b : List Bool) : List Bool := List.zipWith (· || ·) a b
```

**def** `TGLExt.AMaquinaDasMortesNaFita.comTodos`

> Os pares de um `a` com todos os `b`.

```lean
def comTodos (B : List (List Bool)) (S : List (List Bool)) (a : List Bool) : List (List Bool) :=
  B.foldl (fun S b => ins S (ou a b)) S
```

**def** `TGLExt.AMaquinaDasMortesNaFita.rodada`

> Uma rodada: a morte da letra do topo.

```lean
def rodada (S : List (List Bool)) : List (List Bool) :=
  let ABC := S.foldl parte ([], [], [])
  ABC.1.foldl (comTodos ABC.2.1) (ABC.2.2.foldl ins [])
```

**def** `TGLExt.AMaquinaDasMortesNaFita.algo`

> O que a máquina escreve.

```lean
def algo (f : List (List (ℕ × Bool))) : Bool :=
  let L := (codificaSoFormula f).length
  (rodada^[L] (inicial L f)).isEmpty
```

**inductive** `TGLExt.AMaquinaDasMortesNaFita.Cel`

> As células das pilhas de trabalho.

```lean
inductive Cel : Type
  | z | u | s | sy (x : Simbolo)
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.AMaquinaDasMortesNaFita.W`

> As doze pilhas de trabalho.

```lean
inductive W : Type
  | E | Z | Z2 | R | R2 | S | Sd | A | B | C | Ad | Bd
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.AMaquinaDasMortesNaFita.K`

```lean
inductive K : Type
  | ent | sai | w (x : W)
  deriving DecidableEq, Fintype
```

**def** `TGLExt.AMaquinaDasMortesNaFita.Γ`

```lean
@[reducible] def Γ : K → Type
  | .ent => Simbolo
  | .sai => Bool
  | .w _ => Cel
```

**inductive** `TGLExt.AMaquinaDasMortesNaFita.Ret`

```lean
inductive Ret : Type
  | parse | cc | ab
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.AMaquinaDasMortesNaFita.Λ`

```lean
inductive Λ : Type
  | len | vol | cla | zer | zer2 | lit | tiq | bit | volR
  | cmp | rR | insV | insD | limR | insP | insQ | insR | volta
  | rod | sep | mvA | mvB | mvC | mvN | cc | ccm | ccx | ao | ai | zip | vA | vB | dA | limB
  | fin | limS | fim0 | fim1
  deriving DecidableEq, Fintype
```

**structure** `TGLExt.AMaquinaDasMortesNaFita.Reg`

```lean
@[ext] structure Reg : Type where
  sym : Option Simbolo
  c1 : Option Cel
  c2 : Option Cel
  pol : Bool
  eq : Bool
  achou : Bool
  ret : Ret
```

**def** `TGLExt.AMaquinaDasMortesNaFita.regEquiv`

```lean
def regEquiv : Reg ≃ Option Simbolo × Option Cel × Option Cel × Bool × Bool × Bool × Ret where
  toFun s := (s.sym, s.c1, s.c2, s.pol, s.eq, s.achou, s.ret)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2⟩
  left_inv s := by cases s; rfl
  right_inv _ := rfl
```

**instance** `(instance)`

```lean
instance : Fintype Reg := Fintype.ofEquiv _ regEquiv.symm
```

**def** `TGLExt.AMaquinaDasMortesNaFita.r0`

```lean
def r0 : Reg := ⟨none, none, none, false, true, false, .parse⟩
```

**abbrev** `TGLExt.AMaquinaDasMortesNaFita.St`

```lean
abbrev St := Turing.TM2.Stmt Γ Λ Reg
```

**def** `TGLExt.AMaquinaDasMortesNaFita.cel`

```lean
def cel (b : Bool) : Cel := if b then .u else .z
```

**def** `TGLExt.AMaquinaDasMortesNaFita.corpo`

> Corpo de bloco: uma célula que não é o separador.

```lean
def corpo : Option Cel → Bool
  | some .s => false
  | none => false
  | _ => true
```

**def** `TGLExt.AMaquinaDasMortesNaFita.simDe`

```lean
def simDe : Option Cel → Simbolo
  | some (.sy x) => x
  | _ => .tick
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ehU`

```lean
def ehU : Option Cel → Bool
  | some .u => true
  | _ => false
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ehZ`

```lean
def ehZ : Option Cel → Bool
  | some .z => true
  | _ => false
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ehS`

```lean
def ehS : Option Cel → Bool
  | some .s => true
  | _ => false
```

**def** `TGLExt.AMaquinaDasMortesNaFita.orC`

```lean
def orC (a b : Option Cel) : Cel := if ehU a || ehU b then .u else .z
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ehTick`

```lean
def ehTick : Option Simbolo → Bool
  | some .tick => true
  | _ => false
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ehLitT`

```lean
def ehLitT : Option Simbolo → Bool
  | some .litT => true
  | _ => false
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ehLitF`

```lean
def ehLitF : Option Simbolo → Bool
  | some .litF => true
  | _ => false
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ehFimF`

```lean
def ehFimF : Option Simbolo → Bool
  | some .fimF => true
  | _ => false
```

**def** `TGLExt.AMaquinaDasMortesNaFita.movS`

> Mover a pilha `X` inteira para `Y`.

```lean
def movS (X Y : W) (lb nx : Λ) : St :=
  pop (K.w X) (fun s o => { s with c1 := o })
    (branch (fun s => s.c1.isSome)
      (push (K.w Y) (fun s => s.c1.getD .z) (goto fun _ => lb))
      (goto fun _ => nx))
```

**def** `TGLExt.AMaquinaDasMortesNaFita.limS`

> Esvaziar a pilha `X`.

```lean
def limS (X : W) (lb nx : Λ) : St :=
  pop (K.w X) (fun s o => { s with c1 := o })
    (branch (fun s => s.c1.isSome) (goto fun _ => lb) (goto fun _ => nx))
```

**def** `TGLExt.AMaquinaDasMortesNaFita.ateS`

> Mover de `X` para `Y` até o separador (que é consumido).

```lean
def ateS (X Y : W) (lb nx : Λ) : St :=
  pop (K.w X) (fun s o => { s with c1 := o })
    (branch (fun s => corpo s.c1)
      (push (K.w Y) (fun s => s.c1.getD .z) (goto fun _ => lb))
      (goto fun _ => nx))
```

**def** `TGLExt.AMaquinaDasMortesNaFita.jogaS`

> Descartar de `X` até o separador.

```lean
def jogaS (X : W) (lb nx : Λ) : St :=
  pop (K.w X) (fun s o => { s with c1 := o })
    (branch (fun s => corpo s.c1) (goto fun _ => lb) (goto fun _ => nx))
```

**def** `TGLExt.AMaquinaDasMortesNaFita.chama`

```lean
def chama (r : Ret) (s : Reg) : Reg := { s with ret := r, eq := true, achou := false, c2 := none }
```

**def** `TGLExt.AMaquinaDasMortesNaFita.prog`

> O programa.

```lean
def prog : Λ → St
  | .len =>
      pop K.ent (fun s o => { s with sym := o })
        (branch (fun s => s.sym.isSome)
          (push (K.w .E) (fun s => Cel.sy (s.sym.getD .tick))
            (push (K.w .Z) (fun _ => Cel.z) (goto fun _ => .len)))
          (goto fun _ => .vol))
  | .vol =>
      pop (K.w .E) (fun s o => { s with c1 := o })
        (branch (fun s => s.c1.isSome)
          (push K.ent (fun s => simDe s.c1) (goto fun _ => .vol))
          (goto fun _ => .cla))
  | .cla =>
      peek K.ent (fun s o => { s with sym := o })
        (branch (fun s => ehFimF s.sym)
          (pop K.ent (fun s _ => s) (pop K.ent (fun s _ => s) (goto fun _ => .rod)))
          (goto fun _ => .zer))
  | .zer =>
      pop (K.w .Z) (fun s o => { s with c1 := o })
        (branch (fun s => s.c1.isSome)
          (push (K.w .Z2) (fun _ => Cel.z)
            (push (K.w .R) (fun _ => Cel.z) (push (K.w .R) (fun _ => Cel.z) (goto fun _ => .zer))))
          (goto fun _ => .zer2))
  | .zer2 => movS .Z2 .Z .zer2 .lit
  | .lit =>
      pop K.ent (fun s o => { s with sym := o })
        (branch (fun s => ehLitT s.sym)
          (load (fun s => { s with pol := true }) (goto fun _ => .tiq))
          (branch (fun s => ehLitF s.sym)
            (load (fun s => { s with pol := false }) (goto fun _ => .tiq))
            (load (chama .parse) (goto fun _ => .cmp))))
  | .tiq =>
      peek K.ent (fun s o => { s with sym := o })
        (branch (fun s => ehTick s.sym)
          (pop K.ent (fun s _ => s)
            (pop (K.w .R) (fun s o => { s with c1 := o })
              (push (K.w .R2) (fun s => s.c1.getD .z)
                (pop (K.w .R) (fun s o => { s with c1 := o })
                  (push (K.w .R2) (fun s => s.c1.getD .z) (goto fun _ => .tiq))))))
          (goto fun _ => .bit))
  | .bit =>
      branch (fun s => s.pol)
        (pop (K.w .R) (fun s _ => s) (push (K.w .R) (fun _ => Cel.u) (goto fun _ => .volR)))
        (pop (K.w .R) (fun s o => { s with c1 := o })
          (push (K.w .R2) (fun s => s.c1.getD .z)
            (pop (K.w .R) (fun s _ => s) (push (K.w .R) (fun _ => Cel.u) (goto fun _ => .volR)))))
  | .volR => movS .R2 .R .volR .lit
  | .cmp =>
      pop (K.w .S) (fun s o => { s with c1 := o })
        (branch (fun s => s.c1.isNone)
          (goto fun _ => .insV)
          (branch (fun s => ehS s.c1)
            (push (K.w .Sd) (fun _ => Cel.s)
              (load (fun s => { s with achou := s.achou || s.eq, eq := true, c2 := none })
                (goto fun _ => .rR)))
            (pop (K.w .R) (fun s o => { s with c2 := o })
              (push (K.w .R2) (fun s => s.c2.getD .z)
                (push (K.w .Sd) (fun s => s.c1.getD .z)
                  (load (fun s => { s with eq := s.eq && decide (s.c1 = s.c2) })
                    (goto fun _ => .cmp)))))))
  | .rR => movS .R2 .R .rR .cmp
  | .insV => movS .Sd .S .insV .insD
  | .insD => branch (fun s => s.achou) (goto fun _ => .limR) (goto fun _ => .insP)
  | .limR => limS .R .limR .volta
  | .insP => movS .R .R2 .insP .insQ
  | .insQ => push (K.w .S) (fun _ => Cel.s) (goto fun _ => .insR)
  | .insR => movS .R2 .S .insR .volta
  | .volta =>
      branch (fun s => decide (s.ret = .parse)) (goto fun _ => .cla)
        (branch (fun s => decide (s.ret = .cc)) (goto fun _ => .cc) (goto fun _ => .ai))
  | .rod =>
      pop (K.w .Z) (fun s o => { s with c1 := o })
        (branch (fun s => s.c1.isSome) (goto fun _ => .sep) (goto fun _ => .fin))
  | .sep =>
      pop (K.w .S) (fun s o => { s with c1 := o })
        (branch (fun s => s.c1.isNone)
          (goto fun _ => .cc)
          (pop (K.w .S) (fun s o => { s with c2 := o })
            (branch (fun s => ehU s.c1 && ehZ s.c2)
              (push (K.w .A) (fun _ => Cel.s) (goto fun _ => .mvA))
              (branch (fun s => ehZ s.c1 && ehU s.c2)
                (push (K.w .B) (fun _ => Cel.s) (goto fun _ => .mvB))
                (branch (fun s => ehZ s.c1 && ehZ s.c2)
                  (push (K.w .C) (fun _ => Cel.s) (goto fun _ => …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.mortesTM`

> A máquina das mortes: uma `FinTM2` fixa.

```lean
@[reducible] def mortesTM : Turing.FinTM2 where
  K := K
  k₀ := K.ent
  k₁ := K.sai
  Γ := Γ
  Λ := Λ
  main := Λ.len
  σ := Reg
  initialState := r0
  m := prog
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
```

**abbrev** `TGLExt.AMaquinaDasMortesNaFita.Cf`

```lean
abbrev Cf := Turing.TM2.Cfg Γ Λ Reg
```

**structure** `TGLExt.AMaquinaDasMortesNaFita.Pi`

> As doze pilhas de trabalho, com nome.

```lean
@[ext] structure Pi : Type where
  E : List Cel
  Z : List Cel
  Z2 : List Cel
  R : List Cel
  R2 : List Cel
  S : List Cel
  Sd : List Cel
  A : List Cel
  B : List Cel
  C : List Cel
  Ad : List Cel
  Bd : List Cel
```

**def** `TGLExt.AMaquinaDasMortesNaFita.Pi.get`

```lean
def Pi.get (p : Pi) : W → List Cel
  | .E => p.E | .Z => p.Z | .Z2 => p.Z2 | .R => p.R | .R2 => p.R2 | .S => p.S | .Sd => p.Sd
  | .A => p.A | .B => p.B | .C => p.C | .Ad => p.Ad | .Bd => p.Bd
```

**def** `TGLExt.AMaquinaDasMortesNaFita.Pi.set`

```lean
def Pi.set (p : Pi) : W → List Cel → Pi
  | .E, v => { p with E := v } | .Z, v => { p with Z := v } | .Z2, v => { p with Z2 := v }
  | .R, v => { p with R := v } | .R2, v => { p with R2 := v } | .S, v => { p with S := v }
  | .Sd, v => { p with Sd := v } | .A, v => { p with A := v } | .B, v => { p with B := v }
  | .C, v => { p with C := v } | .Ad, v => { p with Ad := v } | .Bd, v => { p with Bd := v }
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.get_set_self` (proof elided · prova elidida)

```lean
@[simp] theorem get_set_self (p : Pi) (X : W) (v : List Cel) : (p.set X v).get X = v := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.get_set_ne` (proof elided · prova elidida)

```lean
@[simp] theorem get_set_ne (p : Pi) (X Y : W) (v : List Cel) (h : Y ≠ X) :
    (p.set X v).get Y = p.get Y := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.set_set_self` (proof elided · prova elidida)

```lean
@[simp] theorem set_set_self (p : Pi) (X : W) (v v' : List Cel) :
    (p.set X v).set X v' = p.set X v' := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.set_get` (proof elided · prova elidida)

```lean
theorem set_get (p : Pi) (X : W) : p.set X (p.get X) = p := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.set_comm` (proof elided · prova elidida)

```lean
theorem set_comm (p : Pi) (X Y : W) (a b : List Cel) (h : X ≠ Y) :
    (p.set X a).set Y b = (p.set Y b).set X a := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.stks`

```lean
def stks (e : List Simbolo) (o : List Bool) (p : Pi) : ∀ k : K, List (Γ k)
  | .ent => e
  | .sai => o
  | .w x => p.get x
```

**def** `TGLExt.AMaquinaDasMortesNaFita.cfg`

```lean
@[reducible] def cfg (lb : Λ) (σ : Reg) (e : List Simbolo) (p : Pi) : Cf :=
  ⟨some lb, σ, stks e [] p⟩
```

**def** `TGLExt.AMaquinaDasMortesNaFita.Runs`

```lean
def Runs (n : ℕ) (a b : Cf) : Prop :=
  Nonempty (StateTransition.EvalsToInTime (Turing.TM2.step prog) a (some b) n)
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.Runs.refl` (proof elided · prova elidida)

```lean
theorem refl (a : Cf) : Runs 0 a a := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.Runs.one` (proof elided · prova elidida)

```lean
theorem one (h : Turing.TM2.step prog a = some b) : Runs 1 a b := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.Runs.trans` (proof elided · prova elidida)

```lean
theorem trans (h : Runs n a b) (g : Runs m b c) : Runs (n + m) a c := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.Runs.mono` (proof elided · prova elidida)

```lean
theorem mono (h : Runs n a b) (le : n ≤ m) : Runs m a b := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.Runs.conv` (proof elided · prova elidida)

```lean
theorem conv {a' b' : Cf} (h : Runs n a b) (ha : a = a') (hb : b = b') (le : n ≤ m) :
    Runs m a' b' := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.upd_stks` (proof elided · prova elidida)

```lean
theorem upd_stks (e : List Simbolo) (o : List Bool) (p : Pi) (X : W) (v : List Cel) :
    Function.update (stks e o p) (K.w X) v = stks e o (p.set X v) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.upd_ent` (proof elided · prova elidida)

```lean
theorem upd_ent (e : List Simbolo) (o : List Bool) (p : Pi) (v : List Simbolo) :
    Function.update (stks e o p) K.ent v = stks v o p := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.upd_sai` (proof elided · prova elidida)

```lean
theorem upd_sai (e : List Simbolo) (o : List Bool) (p : Pi) (v : List Bool) :
    Function.update (stks e o p) K.sai v = stks e v p := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_popW` (proof elided · prova elidida)

```lean
theorem s_popW (X : W) (f : Reg → Option Cel → Reg) (q : St) :
    stepAux (Stmt.pop (K.w X) f q) σ (stks e o p) =
      stepAux q (f σ (p.get X).head?) (stks e o (p.set X (p.get X).tail)) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_peekW` (proof elided · prova elidida)

```lean
theorem s_peekW (X : W) (f : Reg → Option Cel → Reg) (q : St) :
    stepAux (Stmt.peek (K.w X) f q) σ (stks e o p) = stepAux q (f σ (p.get X).head?) (stks e o p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_pushW` (proof elided · prova elidida)

```lean
theorem s_pushW (X : W) (f : Reg → Cel) (q : St) :
    stepAux (Stmt.push (K.w X) f q) σ (stks e o p) =
      stepAux q σ (stks e o (p.set X (f σ :: p.get X))) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_popE` (proof elided · prova elidida)

```lean
theorem s_popE (f : Reg → Option Simbolo → Reg) (q : St) :
    stepAux (Stmt.pop K.ent f q) σ (stks e o p) = stepAux q (f σ e.head?) (stks e.tail o p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_peekE` (proof elided · prova elidida)

```lean
theorem s_peekE (f : Reg → Option Simbolo → Reg) (q : St) :
    stepAux (Stmt.peek K.ent f q) σ (stks e o p) = stepAux q (f σ e.head?) (stks e o p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_pushE` (proof elided · prova elidida)

```lean
theorem s_pushE (f : Reg → Simbolo) (q : St) :
    stepAux (Stmt.push K.ent f q) σ (stks e o p) = stepAux q σ (stks (f σ :: e) o p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_pushO` (proof elided · prova elidida)

```lean
theorem s_pushO (f : Reg → Bool) (q : St) :
    stepAux (Stmt.push K.sai f q) σ (stks e o p) = stepAux q σ (stks e (f σ :: o) p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_load` (proof elided · prova elidida)

```lean
theorem s_load (f : Reg → Reg) (q : St) (S : ∀ k, List (Γ k)) :
    stepAux (Stmt.load f q) σ S = stepAux q (f σ) S := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_branch` (proof elided · prova elidida)

```lean
theorem s_branch (c : Reg → Bool) (q1 q2 : St) (S : ∀ k, List (Γ k)) :
    stepAux (Stmt.branch c q1 q2) σ S = if c σ then stepAux q1 σ S else stepAux q2 σ S := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_goto` (proof elided · prova elidida)

```lean
theorem s_goto (l : Reg → Λ) (S : ∀ k, List (Γ k)) :
    stepAux (Stmt.goto l) σ S = ⟨some (l σ), σ, S⟩ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.s_halt` (proof elided · prova elidida)

```lean
theorem s_halt (S : ∀ k, List (Γ k)) :
    stepAux (Stmt.halt : St) σ S = ⟨none, σ, S⟩ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.passo` (proof elided · prova elidida)

```lean
theorem passo (lb : Λ) (σ : Reg) (e : List Simbolo) (o : List Bool) (p : Pi) :
    Turing.TM2.step prog ⟨some lb, σ, stks e o p⟩ =
      some (Turing.TM2.stepAux (prog lb) σ (stks e o p)) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cfg_P` (proof elided · prova elidida)

```lean
theorem cfg_P {lb : Λ} {σ : Reg} {e : List Simbolo} {p p' : Pi} (h : p = p') :
    cfg lb σ e p = cfg lb σ e p' := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.mov_laco` (proof elided · prova elidida)

```lean
theorem mov_laco (X Y : W) (hXY : X ≠ Y) (lb nx : Λ) (hp : prog lb = movS X Y lb nx) :
    ∀ (l : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi), p.get X = l →
      Runs (l.length + 1) (cfg lb σ e p)
        (cfg nx { σ with c1 := none } e ((p.set X []).set Y (l.reverse ++ p.get Y))) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.mov` (proof elided · prova elidida)

```lean
theorem mov (X Y : W) (hXY : X ≠ Y) (lb nx : Λ) (hp : prog lb = movS X Y lb nx) (σ : Reg)
    (e : List Simbolo) (p : Pi) :
    Runs ((p.get X).length + 1) (cfg lb σ e p)
      (cfg nx { σ with c1 := none } e ((p.set X []).set Y ((p.get X).reverse ++ p.get Y))) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.lim_laco` (proof elided · prova elidida)

```lean
theorem lim_laco (X : W) (lb nx : Λ) (hp : prog lb = limS X lb nx) :
    ∀ (l : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi), p.get X = l →
      Runs (l.length + 1) (cfg lb σ e p) (cfg nx { σ with c1 := none } e (p.set X [])) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.lim` (proof elided · prova elidida)

```lean
theorem lim (X : W) (lb nx : Λ) (hp : prog lb = limS X lb nx) (σ : Reg) (e : List Simbolo)
    (p : Pi) :
    Runs ((p.get X).length + 1) (cfg lb σ e p) (cfg nx { σ with c1 := none } e (p.set X [])) := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.SemS`

> Células de corpo (não separador).

```lean
def SemS (l : List Cel) : Prop := ∀ c ∈ l, c ≠ Cel.s
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.corpo_de` (proof elided · prova elidida)

```lean
theorem corpo_de (c : Cel) (h : c ≠ Cel.s) : corpo (some c) = true := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ate_laco` (proof elided · prova elidida)

```lean
theorem ate_laco (X Y : W) (hXY : X ≠ Y) (lb nx : Λ) (hp : prog lb = ateS X Y lb nx) :
    ∀ (l : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi) (r : List Cel), SemS l →
      p.get X = l ++ Cel.s :: r →
      Runs (l.length + 1) (cfg lb σ e p)
        (cfg nx { σ with c1 := some Cel.s } e ((p.set X r).set Y (l.reverse ++ p.get Y))) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.joga_laco` (proof elided · prova elidida)

```lean
theorem joga_laco (X : W) (lb nx : Λ) (hp : prog lb = jogaS X lb nx) :
    ∀ (l : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi) (r : List Cel), SemS l →
      p.get X = l ++ Cel.s :: r →
      Runs (l.length + 1) (cfg lb σ e p) (cfg nx { σ with c1 := some Cel.s } e (p.set X r)) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cfg_eq` (proof elided · prova elidida)

```lean
theorem cfg_eq {lb : Λ} {σ σ' : Reg} {e : List Simbolo} {p p' : Pi} (h1 : σ = σ') (h2 : p = p') :
    cfg lb σ e p = cfg lb σ' e p' := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.blocos`

```lean
def blocos (S : List (List Bool)) : List Cel := S.flatMap fun v => v.map cel ++ [Cel.s]
```

**def** `TGLExt.AMaquinaDasMortesNaFita.blocosR`

```lean
def blocosR (S : List (List Bool)) : List Cel := S.flatMap fun v => v.reverse.map cel ++ [Cel.s]
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.blocos_cons` (proof elided · prova elidida)

```lean
theorem blocos_cons (v : List Bool) (S : List (List Bool)) :
    blocos (v :: S) = v.map cel ++ Cel.s :: blocos S := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.blocosR_cons` (proof elided · prova elidida)

```lean
theorem blocosR_cons (v : List Bool) (S : List (List Bool)) :
    blocosR (v :: S) = v.reverse.map cel ++ Cel.s :: blocosR S := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_blocos`

```lean
theorem len_blocos (ℓ : ℕ) : ∀ (S : List (List Bool)), (∀ v ∈ S, v.length = ℓ) →
    (blocos S).length = S.length * (ℓ + 1)
  | [], _ => by simp [blocos]
  | v :: S, h => by
    rw [blocos_cons, List.length_append, List.length_map, List.length_cons,
      len_blocos ℓ S (fun w hw => h w (List.mem_cons_of_mem _ hw)), h v List.mem_cons_self,
      List.length_cons]
    ring
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_blocosR`

```lean
theorem len_blocosR (ℓ : ℕ) : ∀ (S : List (List Bool)), (∀ v ∈ S, v.length = ℓ) →
    (blocosR S).length = S.length * (ℓ + 1)
  | [], _ => by simp [blocosR]
  | v :: S, h => by
    rw [blocosR_cons, List.length_append, List.length_map, List.length_reverse, List.length_cons,
      len_blocosR ℓ S (fun w hw => h w (List.mem_cons_of_mem _ hw)), h v List.mem_cons_self,
      List.length_cons]
    ring
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.semS_map` (proof elided · prova elidida)

```lean
theorem semS_map (v : List Bool) : SemS (v.map cel) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ehS_cel` (proof elided · prova elidida)

```lean
theorem ehS_cel (x : Bool) : ehS (some (cel x)) = false := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.dec_cel` (proof elided · prova elidida)

```lean
theorem dec_cel (x y : Bool) : decide (some (cel x) = some (cel y)) = decide (x = y) := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.fimBloco`

> O registrador no fim de um bloco comparado.

```lean
def fimBloco (σ : Reg) (b : Bool) : Reg := { σ with c1 := some Cel.s, c2 := none, eq := true, achou := σ.achou || (σ.eq && b) }
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cmp_bloco` (proof elided · prova elidida)

```lean
theorem cmp_bloco : ∀ (v r : List Bool) (σ : Reg) (e : List Simbolo) (p : Pi)
    (rest q acc : List Cel), v.length = r.length → p.S = v.map cel ++ Cel.s :: rest →
    p.R = r.map cel → p.R2 = q → p.Sd = acc →
    Runs (v.length + 1) (cfg .cmp σ e p)
      (cfg .rR (fimBloco σ (decide (v = r))) e
        { p with S := rest, R := [], R2 := (r.map cel).reverse ++ q, Sd := Cel.s :: (v.map cel).reverse ++ acc })
  | [], r, σ, e, p, rest, q, acc, hl, hS, hR, hR2, hSd => by
    have hr : r = [] := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.depoisIns`

> O registrador depois da inserção.

```lean
def depoisIns (σ : Reg) (ret : Ret) (a : Bool) : Reg :=
  { σ with ret := ret, eq := true, achou := a, c2 := none, c1 := none }
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cmp_todos` (proof elided · prova elidida)

```lean
theorem cmp_todos (r : List Bool) : ∀ (S' : List (List Bool)) (σ : Reg) (e : List Simbolo)
    (p : Pi) (acc : List Cel), σ.eq = true → σ.c2 = none → (∀ v ∈ S', v.length = r.length) →
    p.S = blocos S' → p.R = r.map cel → p.R2 = [] → p.Sd = acc →
    Runs (S'.length * (2 * r.length + 2) + 1) (cfg .cmp σ e p)
      (cfg .insV { σ with c1 := none, achou := σ.achou || decide (r ∈ S') } e
        { p with S := [], Sd := (blocos S').reverse ++ acc })
  | [], σ, e, p, acc, _, _, _, hS, _, _, hSd => by
    refine (Runs.one ?_).mono (by simp)
    rw [passo]
    simp only [prog, s_popW, s_branch, s_goto, Pi.get, hS, blocos, List.flatMap_nil,
      List.head?_nil, Option.isNone_none, if_true, List.tail_nil]
    refine congrArg some (cfg_eq ?_ ?_)
    · apply Reg.ext <;> simp
    · apply Pi.ext <;> simp_all [Pi.set, Pi.get]
  | v :: S', σ, e, p, acc, heq, hc2, hlen, hS, hR, hR2, hSd => by
    have hv := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.cIns`

> O custo da inserção.

```lean
def cIns (m ℓ : ℕ) : ℕ := 3 * m * (ℓ + 1) + 2 * ℓ + 6
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.insD_sim` (proof elided · prova elidida)

```lean
theorem insD_sim (σ : Reg) (e : List Simbolo) (p : Pi) (h : σ.achou = true) :
    Runs 1 (cfg .insD σ e p) (cfg .limR σ e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.insD_nao` (proof elided · prova elidida)

```lean
theorem insD_nao (σ : Reg) (e : List Simbolo) (p : Pi) (h : σ.achou = false) :
    Runs 1 (cfg .insD σ e p) (cfg .insP σ e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.insQ_passo` (proof elided · prova elidida)

```lean
theorem insQ_passo (σ : Reg) (e : List Simbolo) (p : Pi) :
    Runs 1 (cfg .insQ σ e p) (cfg .insR σ e (p.set .S (Cel.s :: p.S))) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ins_rotina` (proof elided · prova elidida)

```lean
theorem ins_rotina (r : List Bool) (S' : List (List Bool)) (ret : Ret) (σ : Reg)
    (e : List Simbolo) (p : Pi) (hlen : ∀ v ∈ S', v.length = r.length)
    (hS : p.S = blocos S') (hR : p.R = r.map cel) (hR2 : p.R2 = []) (hSd : p.Sd = []) :
    Runs (cIns S'.length r.length) (cfg .cmp (chama ret σ) e p)
      (cfg .volta (depoisIns σ ret (decide (r ∈ S'))) e
        { p with S := blocos (ins S' r), R := [] }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.volta_parse` (proof elided · prova elidida)

```lean
theorem volta_parse (σ : Reg) (e : List Simbolo) (p : Pi) (h : σ.ret = .parse) :
    Runs 1 (cfg .volta σ e p) (cfg .cla σ e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.volta_cc` (proof elided · prova elidida)

```lean
theorem volta_cc (σ : Reg) (e : List Simbolo) (p : Pi) (h : σ.ret = .cc) :
    Runs 1 (cfg .volta σ e p) (cfg .cc σ e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.volta_ab` (proof elided · prova elidida)

```lean
theorem volta_ab (σ : Reg) (e : List Simbolo) (p : Pi) (h : σ.ret = .ab) :
    Runs 1 (cfg .volta σ e p) (cfg .ai σ e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cel_t` (proof elided · prova elidida)

```lean
theorem cel_t : cel true = Cel.u := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cel_f` (proof elided · prova elidida)

```lean
theorem cel_f : cel false = Cel.z := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.sep_passo` (proof elided · prova elidida)

```lean
theorem sep_passo (x y : Bool) (rest : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi)
    (hS : p.S = cel x :: cel y :: rest) :
    Runs 1 (cfg .sep σ e p)
      (match x, y with
        | true, false => cfg .mvA { σ with c1 := some (cel x), c2 := some (cel y) } e
            { p with S := rest, A := Cel.s :: p.A }
        | false, true => cfg .mvB { σ with c1 := some (cel x), c2 := some (cel y) } e
            { p with S := rest, B := Cel.s :: p.B }
        | false, false => cfg .mvC { σ with c1 := some (cel x), c2 := some (cel y) } e
            { p with S := rest, C := Cel.s :: p.C }
        | true, true => cfg .mvN { σ with c1 := some (cel x), c2 := some (cel y) } e
            { p with S := rest }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.sep_fim` (proof elided · prova elidida)

```lean
theorem sep_fim (σ : Reg) (e : List Simbolo) (p : Pi) (hS : p.S = []) :
    Runs 1 (cfg .sep σ e p) (cfg .cc { σ with c1 := none } e p) := …
```

**abbrev** `TGLExt.AMaquinaDasMortesNaFita.Tri`

```lean
abbrev Tri := List (List Bool) × List (List Bool) × List (List Bool)
```

**def** `TGLExt.AMaquinaDasMortesNaFita.comABC`

```lean
def comABC (p : Pi) (abc : Tri) : Pi :=
  { p with A := blocosR abc.1, B := blocosR abc.2.1, C := blocosR abc.2.2 }
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.separa` (proof elided · prova elidida)

```lean
theorem separa : ∀ (S' : List (List Bool)) (ℓ : ℕ) (σ : Reg) (e : List Simbolo) (p : Pi) (abc : Tri),
    (∀ v ∈ S', v.length = ℓ + 2) → p.S = blocos S' → p.A = blocosR abc.1 →
    p.B = blocosR abc.2.1 → p.C = blocosR abc.2.2 →
    ∃ σ' : Reg, Runs (S'.length * (ℓ + 2) + 1) (cfg .sep σ e p)
      (cfg .cc σ' e { comABC p (S'.foldl parte abc) with S := [] })
  | [], ℓ, σ, e, p, abc, _, hS, hA, hB, hC => by
    refine ⟨_, (sep_fim σ e p (by simpa [blocos] using hS)).conv rfl (cfg_eq rfl ?_) (by simp)⟩
    apply Pi.ext <;> simp [comABC, hA, hB, hC, hS, blocos]
  | v :: S', ℓ, σ, e, p, abc, hlen, hS, hA, hB, hC => by
    obtain ⟨x, y, t, rfl⟩ : ∃ x y t, v = x :: y :: t := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_ins` (proof elided · prova elidida)

```lean
theorem len_ins (S : List (List Bool)) (r : List Bool) : S.length ≤ (ins S r).length := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_foldl_ins`

```lean
theorem len_foldl_ins (f : List Bool → List Bool) : ∀ (l : List (List Bool)) (S : List (List Bool)),
    S.length ≤ (l.foldl (fun S b => ins S (f b)) S).length
  | [], S => le_refl _
  | b :: l, S => (len_ins S (f b)).trans (len_foldl_ins f l (ins S (f b)))
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_foldl_ins'`

```lean
theorem len_foldl_ins' : ∀ (l : List (List Bool)) (S : List (List Bool)),
    S.length ≤ (l.foldl ins S).length
  | [], S => le_refl _
  | b :: l, S => (len_ins S b).trans (len_foldl_ins' l (ins S b))
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ins_len` (proof elided · prova elidida)

```lean
theorem ins_len (ℓ : ℕ) (S : List (List Bool)) (r : List Bool) (hS : ∀ v ∈ S, v.length = ℓ)
    (hr : r.length = ℓ) : ∀ v ∈ ins S r, v.length = ℓ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cIns_mono` (proof elided · prova elidida)

```lean
theorem cIns_mono {m M : ℕ} (ℓ : ℕ) (h : m ≤ M) : cIns m ℓ ≤ cIns M ℓ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cc_some` (proof elided · prova elidida)

```lean
theorem cc_some (x : Cel) (l : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.C = x :: l) :
    Runs 1 (cfg .cc σ e p) (cfg .ccm { σ with c1 := some x } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cc_none` (proof elided · prova elidida)

```lean
theorem cc_none (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.C = []) :
    Runs 1 (cfg .cc σ e p) (cfg .ao { σ with c1 := none } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ccx_passo` (proof elided · prova elidida)

```lean
theorem ccx_passo (σ : Reg) (e : List Simbolo) (p : Pi) :
    Runs 1 (cfg .ccx σ e p) (cfg .cmp (chama .cc σ) e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.fase_c` (proof elided · prova elidida)

```lean
theorem fase_c (ℓ M : ℕ) : ∀ (C' S1 : List (List Bool)) (σ : Reg) (e : List Simbolo) (p : Pi),
    (∀ c ∈ C', c.length = ℓ) → (∀ v ∈ S1, v.length = ℓ) → (C'.foldl ins S1).length ≤ M →
    p.C = blocosR C' → p.S = blocos S1 → p.R = [] → p.R2 = [] → p.Sd = [] →
    ∃ σ' : Reg, Runs (C'.length * (ℓ + 4 + cIns M ℓ) + 1) (cfg .cc σ e p)
      (cfg .ao σ' e { p with C := [], S := blocos (C'.foldl ins S1) })
  | [], S1, σ, e, p, _, _, _, hC, hS, _, _, _ => by
    refine ⟨_, (cc_none σ e p (by simpa [blocosR] using hC)).conv rfl (cfg_eq rfl ?_) (by simp)⟩
    apply Pi.ext <;> simp [hS, hC, blocosR]
  | c :: C', S1, σ, e, p, hc, hS1, hM, hC, hS, hR, hR2, hSd => by
    have hcl : c.length = ℓ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.orC_cel` (proof elided · prova elidida)

```lean
theorem orC_cel (x y : Bool) : orC (some (cel x)) (some (cel y)) = cel (x || y) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.zip_laco` (proof elided · prova elidida)

```lean
theorem zip_laco : ∀ (a' b' : List Bool) (σ : Reg) (e : List Simbolo) (p : Pi)
    (Ar Br rr ad bd : List Cel), a'.length = b'.length →
    p.A = a'.map cel ++ Cel.s :: Ar → p.B = b'.map cel ++ Cel.s :: Br → p.R = rr → p.Ad = ad →
    p.Bd = bd →
    Runs (a'.length + 1) (cfg .zip σ e p)
      (cfg .vA (chama .ab { σ with c1 := some Cel.s, c2 := some Cel.s }) e
        { p with A := Ar, B := Br, R := ((List.zipWith (· || ·) a' b').map cel).reverse ++ rr, Ad := Cel.s :: (a'.map cel).reverse ++ ad, Bd := Cel.s :: (b'.map cel).reverse ++ bd })
  | [], b', σ, e, p, Ar, Br, rr, ad, bd, hl, hA, hB, hR, hAd, hBd => by
    have hb : b' = [] := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ai_some` (proof elided · prova elidida)

```lean
theorem ai_some (x : Cel) (l : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.B = x :: l) :
    Runs 1 (cfg .ai σ e p) (cfg .zip { σ with c1 := some x } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ai_none` (proof elided · prova elidida)

```lean
theorem ai_none (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.B = []) :
    Runs 1 (cfg .ai σ e p) (cfg .vB { σ with c1 := none } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ao_some` (proof elided · prova elidida)

```lean
theorem ao_some (x : Cel) (l : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.A = x :: l) :
    Runs 1 (cfg .ao σ e p) (cfg .ai { σ with c1 := some x } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ao_none` (proof elided · prova elidida)

```lean
theorem ao_none (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.A = []) :
    Runs 1 (cfg .ao σ e p) (cfg .limB { σ with c1 := none } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cabeca_blocosR` (proof elided · prova elidida)

```lean
theorem cabeca_blocosR (b : List Bool) (Bs : List (List Bool)) :
    ∃ x l, blocosR (b :: Bs) = x :: l := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ou_len` (proof elided · prova elidida)

```lean
theorem ou_len (a b : List Bool) (h : a.length = b.length) : (ou a b).length = a.length := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ou_rev` (proof elided · prova elidida)

```lean
theorem ou_rev (a b : List Bool) (h : a.length = b.length) :
    ((List.zipWith (· || ·) a.reverse b.reverse).map cel).reverse = (ou a b).map cel := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.interno` (proof elided · prova elidida)

```lean
theorem interno (a : List Bool) (ℓ M : ℕ) : ∀ (Bs S2 : List (List Bool)) (acc Ar : List Cel)
    (σ : Reg) (e : List Simbolo) (p : Pi), a.length = ℓ → (∀ b ∈ Bs, b.length = ℓ) →
    (∀ v ∈ S2, v.length = ℓ) → (Bs.foldl (fun S b => ins S (ou a b)) S2).length ≤ M →
    p.A = a.reverse.map cel ++ Cel.s :: Ar → p.B = blocosR Bs → p.Bd = acc → p.S = blocos S2 →
    p.R = [] → p.R2 = [] → p.Sd = [] → p.Ad = [] →
    ∃ σ' : Reg, Runs (Bs.length * (2 * ℓ + 5 + cIns M ℓ) + 1) (cfg .ai σ e p)
      (cfg .vB σ' e { p with B := [], Bd := (blocosR Bs).reverse ++ acc, S := blocos (Bs.foldl (fun S b => ins S (ou a b)) S2) })
  | [], S2, acc, Ar, σ, e, p, _, _, _, _, _, hB, hBd, hS, _, _, _, _ => by
    refine ⟨_, (ai_none σ e p (by simpa [blocosR] using hB)).conv rfl (cfg_eq rfl ?_) (by simp)⟩
    apply Pi.ext <;> simp [hS, hB, hBd, blocosR]
  | b :: Bs, S2, acc, Ar, σ, e, p, ha, hb, hS2, hM, hA, hB, hBd, hS, hR, hR2, hSd, hAd => by
    have hbl : b.length = ℓ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_foldl_comTodos`

```lean
theorem len_foldl_comTodos (Bs : List (List Bool)) : ∀ (As S : List (List Bool)),
    S.length ≤ (As.foldl (comTodos Bs) S).length
  | [], S => le_refl _
  | a :: As, S => (len_foldl_ins (ou a) Bs S).trans (len_foldl_comTodos Bs As _)
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.comTodos_len` (proof elided · prova elidida)

```lean
theorem comTodos_len (ℓ : ℕ) (Bs : List (List Bool)) (hB : ∀ b ∈ Bs, b.length = ℓ) (a : List Bool)
    (ha : a.length = ℓ) : ∀ (S : List (List Bool)), (∀ v ∈ S, v.length = ℓ) →
    ∀ v ∈ comTodos Bs S a, v.length = ℓ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.foldl_ins_len`

```lean
theorem foldl_ins_len (ℓ : ℕ) : ∀ (C' S : List (List Bool)), (∀ c ∈ C', c.length = ℓ) →
    (∀ v ∈ S, v.length = ℓ) → ∀ v ∈ C'.foldl ins S, v.length = ℓ
  | [], S, _, hS => hS
  | c :: C', S, hc, hS => foldl_ins_len ℓ C' (ins S c) (fun d hd => hc d (List.mem_cons_of_mem _ hd))
      (ins_len ℓ S c hS (hc c List.mem_cons_self))
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.foldl_comTodos_len`

```lean
theorem foldl_comTodos_len (ℓ : ℕ) (Bs : List (List Bool)) (hB : ∀ b ∈ Bs, b.length = ℓ) :
    ∀ (As S : List (List Bool)), (∀ a ∈ As, a.length = ℓ) → (∀ v ∈ S, v.length = ℓ) →
    ∀ v ∈ As.foldl (comTodos Bs) S, v.length = ℓ
  | [], S, _, hS => hS
  | a :: As, S, ha, hS => foldl_comTodos_len ℓ Bs hB As _ (fun d hd => ha d (List.mem_cons_of_mem _ hd))
      (comTodos_len ℓ Bs hB a (ha a List.mem_cons_self) S hS)
```

**def** `TGLExt.AMaquinaDasMortesNaFita.cQ`

> O custo de um `a` contra todos os `b`.

```lean
def cQ (n M ℓ : ℕ) : ℕ := n * (2 * ℓ + 5 + cIns M ℓ) + n * (ℓ + 1) + ℓ + 4
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.vB_dA` (proof elided · prova elidida)

```lean
theorem vB_dA (a : List Bool) (As Bs : List (List Bool)) (σ : Reg) (e : List Simbolo) (p : Pi)
    (hA : p.A = blocosR (a :: As)) (hB : p.B = []) (hBd : p.Bd = (blocosR Bs).reverse) :
    Runs ((blocosR Bs).length + 1 + (a.length + 1)) (cfg .vB σ e p)
      (cfg .ao { σ with c1 := some Cel.s } e { p with A := blocosR As, B := blocosR Bs, Bd := [] }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.externo` (proof elided · prova elidida)

```lean
theorem externo (ℓ M : ℕ) (Bs : List (List Bool)) (hB : ∀ b ∈ Bs, b.length = ℓ) :
    ∀ (As S1 : List (List Bool)) (σ : Reg) (e : List Simbolo) (p : Pi),
    (∀ a ∈ As, a.length = ℓ) → (∀ v ∈ S1, v.length = ℓ) → (As.foldl (comTodos Bs) S1).length ≤ M →
    p.A = blocosR As → p.B = blocosR Bs → p.Bd = [] → p.S = blocos S1 → p.R = [] → p.R2 = [] →
    p.Sd = [] → p.Ad = [] →
    ∃ σ' : Reg, Runs (As.length * cQ Bs.length M ℓ + 1) (cfg .ao σ e p)
      (cfg .limB σ' e { p with A := [], S := blocos (As.foldl (comTodos Bs) S1) })
  | [], S1, σ, e, p, _, _, _, hA, _, _, hS, _, _, _, _ => by
    refine ⟨_, (ao_none σ e p (by simpa [blocosR] using hA)).conv rfl (cfg_eq rfl ?_) (by simp)⟩
    apply Pi.ext <;> simp [hS, hA, blocosR]
  | a :: As, S1, σ, e, p, ha, hS1, hM, hA, hBp, hBd, hS, hR, hR2, hSd, hAd => by
    have hal : a.length = ℓ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.rod_some` (proof elided · prova elidida)

```lean
theorem rod_some (x : Cel) (zs : List Cel) (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.Z = x :: zs) :
    Runs 1 (cfg .rod σ e p) (cfg .sep { σ with c1 := some x } e { p with Z := zs }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.rod_none` (proof elided · prova elidida)

```lean
theorem rod_none (σ : Reg) (e : List Simbolo) (p : Pi) (h : p.Z = []) :
    Runs 1 (cfg .rod σ e p) (cfg .fin { σ with c1 := none } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.parte_len` (proof elided · prova elidida)

```lean
theorem parte_len (ℓ : ℕ) : ∀ (S' : List (List Bool)) (abc : Tri), (∀ v ∈ S', v.length = ℓ + 2) →
    (∀ a ∈ abc.1, a.length = ℓ) → (∀ a ∈ abc.2.1, a.length = ℓ) → (∀ a ∈ abc.2.2, a.length = ℓ) →
    (∀ a ∈ (S'.foldl parte abc).1, a.length = ℓ) ∧ (∀ a ∈ (S'.foldl parte abc).2.1, a.length = ℓ) ∧
      (∀ a ∈ (S'.foldl parte abc).2.2, a.length = ℓ) ∧
      (S'.foldl parte abc).1.length + (S'.foldl parte abc).2.1.length +
        (S'.foldl parte abc).2.2.length ≤ S'.length + abc.1.length + abc.2.1.length + abc.2.2.length
  | [], abc, _, h1, h2, h3 => ⟨h1, h2, h3, by simp⟩
  | v :: S', abc, hv, h1, h2, h3 => by
    obtain ⟨x, y, t, rfl⟩ : ∃ x y t, v = x :: y :: t := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.cRod`

> O custo de uma rodada, com `n` vetores na entrada, sombra até `M` e vetores de `ℓ + 2` bits.

```lean
def cRod (n M ℓ : ℕ) : ℕ :=
  1 + (n * (ℓ + 2) + 1) + (n * (ℓ + 4 + cIns M ℓ) + 1) + (n * cQ n M ℓ + 1) + (n * (ℓ + 1) + 1)
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cRod_mono` (proof elided · prova elidida)

```lean
theorem cRod_mono {n M ℓ n' M' ℓ' : ℕ} (hn : n ≤ n') (hM : M ≤ M') (hl : ℓ ≤ ℓ') :
    cRod n M ℓ ≤ cRod n' M' ℓ' := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.rodada_maquina` (proof elided · prova elidida)

```lean
theorem rodada_maquina (ℓ M : ℕ) (S' : List (List Bool)) (σ : Reg) (e : List Simbolo) (p : Pi)
    (zs : List Cel) (hlen : ∀ v ∈ S', v.length = ℓ + 2) (hM : (rodada S').length ≤ M)
    (hZ : p.Z = Cel.z :: zs) (hS : p.S = blocos S') (hA : p.A = []) (hB : p.B = []) (hC : p.C = [])
    (hR : p.R = []) (hR2 : p.R2 = []) (hSd : p.Sd = []) (hAd : p.Ad = []) (hBd : p.Bd = []) :
    ∃ σ' : Reg, Runs (cRod S'.length M ℓ) (cfg .rod σ e p)
      (cfg .rod σ' e { p with Z := zs, S := blocos (rodada S') }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.rodada_len` (proof elided · prova elidida)

```lean
theorem rodada_len (ℓ : ℕ) (S' : List (List Bool)) (h : ∀ v ∈ S', v.length = ℓ + 2) :
    ∀ v ∈ rodada S', v.length = ℓ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.rodadas` (proof elided · prova elidida)

```lean
theorem rodadas (M Lm : ℕ) : ∀ (j : ℕ) (S' : List (List Bool)) (σ : Reg) (e : List Simbolo) (p : Pi),
    (∀ v ∈ S', v.length = 2 * j) → (∀ k ≤ j, (rodada^[k] S').length ≤ M) → j ≤ Lm →
    p.Z = List.replicate j Cel.z → p.S = blocos S' → p.A = [] → p.B = [] → p.C = [] → p.R = [] →
    p.R2 = [] → p.Sd = [] → p.Ad = [] → p.Bd = [] →
    ∃ σ' : Reg, Runs (j * cRod M M (2 * Lm) + 1) (cfg .rod σ e p)
      (cfg .fin σ' e { p with Z := [], S := blocos (rodada^[j] S') })
  | 0, S', σ, e, p, _, _, _, hZ, hS, _, _, _, _, _, _, _, _ => by
    refine ⟨_, (rod_none σ e p (by simpa using hZ)).conv rfl (cfg_eq rfl ?_) (by simp)⟩
    apply Pi.ext <;> simp [hZ, hS]
  | j + 1, S', σ, e, p, hlen, hM, hj, hZ, hS, hA, hB, hC, hR, hR2, hSd, hAd, hBd => by
    have hlen' : ∀ v ∈ S', v.length = 2 * j + 2 := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.vazio`

> As pilhas vazias.

```lean
def vazio : Pi := ⟨[], [], [], [], [], [], [], [], [], [], [], []⟩
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.fim_vazio` (proof elided · prova elidida)

```lean
theorem fim_vazio (σ : Reg) (p : Pi) (hS : p.S = []) (hE : p.E = []) (hZ : p.Z = []) (hZ2 : p.Z2 = [])
    (hA : p.A = []) (hB : p.B = []) (hC : p.C = []) (hR : p.R = []) (hR2 : p.R2 = [])
    (hSd : p.Sd = []) (hAd : p.Ad = []) (hBd : p.Bd = []) :
    Runs 2 (cfg .fin σ [] p) ⟨none, r0, stks [] [true] vazio⟩ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.fim_cheio` (proof elided · prova elidida)

```lean
theorem fim_cheio (σ : Reg) (p : Pi) (x : Cel) (l : List Cel) (hS : p.S = x :: l) (hE : p.E = [])
    (hZ : p.Z = []) (hZ2 : p.Z2 = []) (hA : p.A = []) (hB : p.B = []) (hC : p.C = []) (hR : p.R = [])
    (hR2 : p.R2 = []) (hSd : p.Sd = []) (hAd : p.Ad = []) (hBd : p.Bd = []) :
    Runs ((x :: l).length + 3) (cfg .fin σ [] p) ⟨none, r0, stks [] [false] vazio⟩ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.halt_eq` (proof elided · prova elidida)

```lean
theorem halt_eq (b : Bool) : Turing.haltList mortesTM [b] = ⟨none, r0, stks [] [b] vazio⟩ := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.init_eq` (proof elided · prova elidida)

```lean
theorem init_eq (w : List Simbolo) : Turing.initList mortesTM w = cfg .len r0 w vazio := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_laco` (proof elided · prova elidida)

```lean
theorem len_laco : ∀ (w : List Simbolo) (σ : Reg) (p : Pi),
    ∃ σ' : Reg, Runs (w.length + 1) (cfg .len σ w p)
      (cfg .vol σ' [] { p with E := (w.map Cel.sy).reverse ++ p.E, Z := List.replicate w.length Cel.z ++ p.Z })
  | [], σ, p => by
    have h : Runs 1 (cfg .len σ [] p) (cfg .vol { σ with sym := none } [] p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.vol_laco` (proof elided · prova elidida)

```lean
theorem vol_laco : ∀ (xs : List Simbolo) (σ : Reg) (e : List Simbolo) (p : Pi), p.E = xs.map Cel.sy →
    ∃ σ' : Reg, Runs (xs.length + 1) (cfg .vol σ e p) (cfg .cla σ' (xs.reverse ++ e) { p with E := [] })
  | [], σ, e, p, hE => by
    have h : Runs 1 (cfg .vol σ e p) (cfg .cla { σ with c1 := none } e p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.zer_laco` (proof elided · prova elidida)

```lean
theorem zer_laco : ∀ (n : ℕ) (σ : Reg) (e : List Simbolo) (p : Pi), p.Z = List.replicate n Cel.z →
    Runs (n + 1) (cfg .zer σ e p)
      (cfg .zer2 { σ with c1 := none } e
        { p with Z := [], Z2 := List.replicate n Cel.z ++ p.Z2, R := List.replicate (2 * n) Cel.z ++ p.R })
  | 0, σ, e, p, hZ => by
    apply Runs.one; rw [passo]
    simp only [prog, s_popW, s_branch, s_goto, Pi.get, hZ, List.replicate_zero, List.head?_nil,
      Option.isSome_none, Bool.false_eq_true, if_false, List.tail_nil]
    refine congrArg some (cfg_eq rfl ?_)
    apply Pi.ext <;> simp [Pi.set, hZ]
  | n + 1, σ, e, p, hZ => by
    have h1 : Runs 1 (cfg .zer σ e p)
        (cfg .zer { σ with c1 := some Cel.z } e
          { p with Z := List.replicate n Cel.z, Z2 := Cel.z :: p.Z2, R := Cel.z :: Cel.z :: p.R }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.tiq_laco` (proof elided · prova elidida)

```lean
theorem tiq_laco : ∀ (i : ℕ) (u w : List Bool) (σ : Reg) (x : Simbolo) (rest : List Simbolo) (p : Pi)
    (q : List Cel), u.length = 2 * i → ehTick (some x) = false → p.R = (u ++ w).map cel →
    p.R2 = q →
    ∃ σ' : Reg, σ'.pol = σ.pol ∧ Runs (i + 1) (cfg .tiq σ (List.replicate i Simbolo.tick ++ x :: rest) p)
      (cfg .bit σ' (x :: rest) { p with R := w.map cel, R2 := (u.map cel).reverse ++ q })
  | 0, u, w, σ, x, rest, p, q, hu, hx, hR, hR2 => by
    have hu0 : u = [] := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.liga_meio` (proof elided · prova elidida)

```lean
theorem liga_meio (u : List Bool) (h : Bool) (t : List Bool) :
    liga (u ++ h :: t) u.length = u ++ true :: t := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.liga_meio1` (proof elided · prova elidida)

```lean
theorem liga_meio1 (u : List Bool) (h0 h : Bool) (t : List Bool) :
    liga (u ++ h0 :: h :: t) (u.length + 1) = u ++ h0 :: true :: t := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.ehTick_de` (proof elided · prova elidida)

```lean
theorem ehTick_de (x : Simbolo) (h : x ≠ Simbolo.tick) : ehTick (some x) = false := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.literal` (proof elided · prova elidida)

> Um literal: o marcador, os tiques, o bit ligado.

```lean
theorem literal (i : ℕ) (b : Bool) (u : List Bool) (h0 h1 : Bool) (t : List Bool) (σ : Reg)
    (x : Simbolo) (rest : List Simbolo) (p : Pi) (hu : u.length = 2 * i) (hx : x ≠ Simbolo.tick)
    (hR : p.R = (u ++ h0 :: h1 :: t).map cel) (hR2 : p.R2 = []) :
    ∃ σ' : Reg, Runs (3 * i + 5) (cfg .lit σ (codificaLiteral (i, b) ++ x :: rest) p)
      (cfg .lit σ' (x :: rest)
        { p with R := (liga (u ++ h0 :: h1 :: t) (2 * i + if b then 0 else 1)).map cel }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cabeca_lits` (proof elided · prova elidida)

```lean
theorem cabeca_lits (C : List (ℕ × Bool)) (rest : List Simbolo) :
    ∃ x r, C.flatMap codificaLiteral ++ Simbolo.fimC :: rest = x :: r ∧ x ≠ Simbolo.tick ∧
      x ≠ Simbolo.fimF := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.lit_fim` (proof elided · prova elidida)

```lean
theorem lit_fim (σ : Reg) (rest : List Simbolo) (p : Pi) :
    Runs 1 (cfg .lit σ (Simbolo.fimC :: rest) p)
      (cfg .cmp (chama .parse { σ with sym := some Simbolo.fimC }) rest p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_passoLit` (proof elided · prova elidida)

```lean
theorem len_passoLit (v : List Bool) (q : ℕ × Bool) : (passoLit v q).length = v.length := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.lits` (proof elided · prova elidida)

```lean
theorem lits (L : ℕ) : ∀ (C : List (ℕ × Bool)) (v : List Bool) (σ : Reg) (rest : List Simbolo) (p : Pi),
    (∀ q ∈ C, q.1 < L) → v.length = 2 * L → p.R = v.map cel → p.R2 = [] →
    ∃ σ' : Reg, Runs (C.length * (3 * L + 5) + 1)
      (cfg .lit σ (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) p)
      (cfg .cmp (chama .parse σ') rest { p with R := (C.foldl passoLit v).map cel })
  | [], v, σ, rest, p, _, _, hR, _ => by
    refine ⟨_, (lit_fim σ rest p).conv rfl (cfg_eq rfl ?_) (by simp)⟩
    apply Pi.ext <;> simp [hR]
  | (i, b) :: C, v, σ, rest, p, hC, hv, hR, hR2 => by
    have hi : i < L := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.cCla`

> O custo de ler uma cláusula.

```lean
def cCla (L M : ℕ) : ℕ := 2 * L + 6 + L * (3 * L + 5) + cIns M (2 * L)
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cla_nao` (proof elided · prova elidida)

```lean
theorem cla_nao (σ : Reg) (x : Simbolo) (r : List Simbolo) (p : Pi) (hx : x ≠ Simbolo.fimF) :
    Runs 1 (cfg .cla σ (x :: r) p) (cfg .zer { σ with sym := some x } (x :: r) p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.cla_fim` (proof elided · prova elidida)

```lean
theorem cla_fim (σ : Reg) (p : Pi) :
    Runs 1 (cfg .cla σ [Simbolo.fimF, Simbolo.sep] p) (cfg .rod { σ with sym := some Simbolo.fimF } [] p) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.map_cel_rep` (proof elided · prova elidida)

```lean
theorem map_cel_rep (n : ℕ) : (List.replicate n false).map cel = List.replicate n Cel.z := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.foldl_passoLit_len`

```lean
theorem foldl_passoLit_len : ∀ (C : List (ℕ × Bool)) (v : List Bool),
    (C.foldl passoLit v).length = v.length
  | [], v => rfl
  | q :: C, v => by rw [List.foldl_cons, foldl_passoLit_len C, len_passoLit]
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.vetor_len` (proof elided · prova elidida)

```lean
theorem vetor_len (L : ℕ) (C : List (ℕ × Bool)) : (vetor L C).length = 2 * L := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.clausula` (proof elided · prova elidida)

```lean
theorem clausula (L M : ℕ) (C : List (ℕ × Bool)) (S1 : List (List Bool)) (σ : Reg) (rest : List Simbolo)
    (p : Pi) (hC : ∀ q ∈ C, q.1 < L) (hCl : C.length ≤ L) (hS1 : ∀ v ∈ S1, v.length = 2 * L)
    (hM : S1.length ≤ M) (hZ : p.Z = List.replicate L Cel.z) (hZ2 : p.Z2 = []) (hS : p.S = blocos S1)
    (hR : p.R = []) (hR2 : p.R2 = []) (hSd : p.Sd = []) :
    ∃ σ' : Reg, Runs (cCla L M) (cfg .cla σ (codificaClausula C ++ rest) p)
      (cfg .cla σ' rest { p with S := blocos (ins S1 (vetor L C)) }) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.len_foldl_insG`

```lean
theorem len_foldl_insG {α : Type} (g : α → List Bool) : ∀ (l : List α) (S : List (List Bool)),
    S.length ≤ (l.foldl (fun S a => ins S (g a)) S).length
  | [], S => le_refl _
  | a :: l, S => (len_ins S (g a)).trans (len_foldl_insG g l (ins S (g a)))
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.clausulas` (proof elided · prova elidida)

```lean
theorem clausulas (L M : ℕ) : ∀ (f : List (List (ℕ × Bool))) (S1 : List (List Bool)) (σ : Reg) (p : Pi),
    (∀ C ∈ f, ∀ q ∈ C, q.1 < L) → (∀ C ∈ f, C.length ≤ L) → (∀ v ∈ S1, v.length = 2 * L) →
    (f.foldl (fun S C => ins S (vetor L C)) S1).length ≤ M →
    p.Z = List.replicate L Cel.z → p.Z2 = [] → p.S = blocos S1 → p.R = [] → p.R2 = [] → p.Sd = [] →
    ∃ σ' : Reg, Runs (f.length * cCla L M + 1)
      (cfg .cla σ (f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep]) p)
      (cfg .rod σ' [] { p with S := blocos (f.foldl (fun S C => ins S (vetor L C)) S1) })
  | [], S1, σ, p, _, _, _, _, _, _, hS, _, _, _ => by
    refine ⟨_, (cla_fim σ p).conv rfl (cfg_eq rfl ?_) (by simp)⟩
    apply Pi.ext <;> simp [hS]
  | C :: f, S1, σ, p, hC, hCl, hS1, hM, hZ, hZ2, hS, hR, hR2, hSd => by
    have hM1 : (ins S1 (vetor L C)).length ≤ M := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.sem_formula` (proof elided · prova elidida)

```lean
theorem sem_formula (f : List (List (ℕ × Bool))) :
    codificaSoFormula f = f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep] := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.flat_mem` (proof elided · prova elidida)

```lean
theorem flat_mem {α β : Type} (g : α → List β) : ∀ (l : List α) (a : α), a ∈ l →
    (g a).length ≤ (l.flatMap g).length
  | [], _, h => absurd h List.not_mem_nil
  | b :: l, a, h => by
    rw [List.flatMap_cons, List.length_append]
    rcases List.mem_cons.mp h with rfl | h
    · omega
    · have := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.flat_len` (proof elided · prova elidida)

```lean
theorem flat_len {α β : Type} (g : α → List β) (hg : ∀ a, 1 ≤ (g a).length) : ∀ (l : List α),
    l.length ≤ (l.flatMap g).length
  | [] => by simp
  | b :: l => by
    rw [List.flatMap_cons, List.length_append, List.length_cons]
    have := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.indices` (proof elided · prova elidida)

```lean
theorem indices (f : List (List (ℕ × Bool))) :
    (∀ C ∈ f, ∀ q ∈ C, q.1 < (codificaSoFormula f).length) ∧
      (∀ C ∈ f, C.length ≤ (codificaSoFormula f).length) ∧ f.length ≤ (codificaSoFormula f).length := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.iter_len`

```lean
theorem iter_len (j : ℕ) : ∀ (k : ℕ) (S : List (List Bool)), (∀ v ∈ S, v.length = 2 * (j + k)) →
    ∀ v ∈ rodada^[k] S, v.length = 2 * j
  | 0, S, h => by simpa using h
  | k + 1, S, h => by
    rw [Function.iterate_succ_apply]
    exact iter_len j k (rodada S) (rodada_len (2 * (j + k)) S (fun v hv => by rw [h v hv]; ring))
```

**def** `TGLExt.AMaquinaDasMortesNaFita.tempo`

> O relógio da máquina das mortes: `L` é o comprimento da entrada, `M` a maior sombra.

```lean
def tempo (L M : ℕ) : ℕ :=
  (L + 1) + (L + 1) + (L * cCla L M + 1) + (L * cRod M M (2 * L) + 1) + (M + 3)
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.execucao_com` (proof elided · prova elidida)

```lean
theorem execucao_com (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ (codificaSoFormula f).length,
      (rodada^[k] (inicial (codificaSoFormula f).length f)).length ≤ M) :
    Runs (tempo (codificaSoFormula f).length M)
      (Turing.initList mortesTM (codificaSoFormula f)) (Turing.haltList mortesTM [algo f]) := …
```

**def** `TGLExt.AMaquinaDasMortesNaFita.tamanho`

> A maior sombra ao longo das rodadas.

```lean
def tamanho (f : List (List (ℕ × Bool))) : ℕ :=
  ((List.range ((codificaSoFormula f).length + 1)).map fun k =>
    (rodada^[k] (inicial (codificaSoFormula f).length f)).length).foldr max 0
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.le_foldr_max`

```lean
theorem le_foldr_max : ∀ (l : List ℕ) (a : ℕ), a ∈ l → a ≤ l.foldr max 0
  | [], _, h => absurd h List.not_mem_nil
  | b :: l, a, h => by
    rw [List.foldr_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact le_max_left _ _
    · exact (le_foldr_max l a h).trans (le_max_right _ _)
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.le_tamanho` (proof elided · prova elidida)

```lean
theorem le_tamanho (f : List (List (ℕ × Bool))) (k : ℕ) (hk : k ≤ (codificaSoFormula f).length) :
    (rodada^[k] (inicial (codificaSoFormula f).length f)).length ≤ tamanho f := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.execucao` (proof elided · prova elidida)

> ★ **A EXECUÇÃO.** Para toda fórmula, a máquina das mortes para em `haltList` com `[algo f]`
> dentro de `tempo L (tamanho f)` passos.

```lean
theorem execucao (f : List (List (ℕ × Bool))) :
    Runs (tempo (codificaSoFormula f).length (tamanho f))
      (Turing.initList mortesTM (codificaSoFormula f)) (Turing.haltList mortesTM [algo f]) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.a_saida` (proof elided · prova elidida)

> ★ A saída no contrato do Mathlib.

```lean
theorem a_saida (f : List (List (ℕ × Bool))) :
    Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) (some (codificaSaida (algo f)))
      (tempo (codificaSoFormula f).length (tamanho f))) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.a_saida_com` (proof elided · prova elidida)

> Com uma cota `M` para todas as sombras, o relógio é `tempo L M`.

```lean
theorem a_saida_com (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ (codificaSoFormula f).length,
      (rodada^[k] (inicial (codificaSoFormula f).length f)).length ≤ M) :
    Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) (some (codificaSaida (algo f)))
      (tempo (codificaSoFormula f).length M)) := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.tempo_mono` (proof elided · prova elidida)

```lean
theorem tempo_mono {L M M' : ℕ} (h : M ≤ M') : tempo L M ≤ tempo L M' := …
```

**theorem** `TGLExt.AMaquinaDasMortesNaFita.tempo_poli` (proof elided · prova elidida)

> O relógio é um polinômio de grau 3 em `L` e em `M`.

```lean
theorem tempo_poli (L M : ℕ) : tempo L M ≤ 400 * (L + 1) ^ 3 * (M + 1) ^ 3 := …
```

### `TGLExt.AMaquinaDoPontoDeContradicao` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaDoPontoDeContradicao.lean)

> # A máquina do ponto de contradição, na fita
>
> Leitura [ONTO]: «Essa máquina existe e foi tipada agora há pouco como ponto de
> contradição, onde a mentira é verdade».
>
> O operador do ponto de contradição é o projetor nos Nomes `E` e o reflexo `R = 1 − 2E`
> (`OPontoDeContradicaoComoOperador`). São matrizes 2ⁿ × 2ⁿ, diagonais, indexadas pelas palavras.
>
> **Derivado: a máquina existe, entrada a entrada.**
>
> 1. ★ `a_entrada_de_E_na_fita`: a máquina selada `aMaquinaTM2` (Turing.FinTM2 do Mathlib), recebendo a fórmula
>    e a palavra `x`, escreve o bit `E(x, x) = 1` em no máximo `20·((letras + 1)(n + 1)) + 25` passos
>    (`SimTM2.passos_em_letras_e_bits`). ★ `a_entrada_do_reflexo_na_fita`: o mesmo para `R(x, x) = −1`, a
>    mentira que é verdade (o sinal invertido exatamente no Nome).
>
> **Parede exata: onde construir E na fita custa.**
>
> 2. `o_operador_inteiro_e_o_nome`: `E = 0` se e só se não há Nome.
> 3. ★ `quem_le_menos_de_2n_entradas_nao_decide`: com menos de 2ⁿ entradas da diagonal lidas há duas fórmulas
>    que concordam em todas elas, uma com Nome e outra sem (`AMaquinaUmIgualUm`). Ler o operador inteiro
>    entrada a entrada custa 2ⁿ vezes o polinômio.
> 4. `o_operador_inteiro_na_fita_e_a_fronteira`: uma máquina que, só com a fórmula, escreva o bit «E ≠ 0» com
>    relógio polinomial é exatamente `AFronteira`, que segue [OPEN].

**theorem** `TGLExt.AMaquinaDoPontoDeContradicao.a_entrada_de_E` (proof elided · prova elidida)

```lean
theorem a_entrada_de_E (φ : CNF n) (x : Assignment n) :
    decide (projetor φ x x = 1) = decide (custoCNF φ x = 0) := …
```

**theorem** `TGLExt.AMaquinaDoPontoDeContradicao.a_entrada_do_reflexo` (proof elided · prova elidida)

```lean
theorem a_entrada_do_reflexo (φ : CNF n) (x : Assignment n) :
    decide (reflexo φ x x = -1) = decide (custoCNF φ x = 0) := …
```

**theorem** `TGLExt.AMaquinaDoPontoDeContradicao.a_entrada_de_E_na_fita` (proof elided · prova elidida)

> ★ **A ENTRADA DE E NA FITA.**

```lean
theorem a_entrada_de_E_na_fita (φ : CNF n) (x : Fin n → Bool) :
    Nonempty (Turing.TM2OutputsInTime aMaquinaTM2
      (codificaEntrada (aFormulaNaFita φ, aAtribuicaoNaFita x))
      (some [decide (projetor φ x x = 1)]) (20 * ((letras φ + 1) * (n + 1)) + 25)) := …
```

**theorem** `TGLExt.AMaquinaDoPontoDeContradicao.a_entrada_do_reflexo_na_fita` (proof elided · prova elidida)

> ★ **A ENTRADA DO REFLEXO NA FITA**: a mentira que é verdade, o sinal invertido no Nome.

```lean
theorem a_entrada_do_reflexo_na_fita (φ : CNF n) (x : Fin n → Bool) :
    Nonempty (Turing.TM2OutputsInTime aMaquinaTM2
      (codificaEntrada (aFormulaNaFita φ, aAtribuicaoNaFita x))
      (some [decide (reflexo φ x x = -1)]) (20 * ((letras φ + 1) * (n + 1)) + 25)) := …
```

**theorem** `TGLExt.AMaquinaDoPontoDeContradicao.o_operador_inteiro_e_o_nome` (proof elided · prova elidida)

```lean
theorem o_operador_inteiro_e_o_nome (φ : CNF n) : projetor φ = 0 ↔ ¬ SAT φ := …
```

**theorem** `TGLExt.AMaquinaDoPontoDeContradicao.quem_le_menos_de_2n_entradas_nao_decide` (proof elided · prova elidida)

> ★ **QUEM LÊ MENOS DE 2ⁿ ENTRADAS NÃO DECIDE.**

```lean
theorem quem_le_menos_de_2n_entradas_nao_decide (S : Finset (Assignment n)) (hS : S.card < 2 ^ n) :
    ∃ φ ψ : CNF n, (∀ x ∈ S, projetor φ x x = projetor ψ x x) ∧ SAT φ ∧ ¬ SAT ψ := …
```

**theorem** `TGLExt.AMaquinaDoPontoDeContradicao.o_operador_inteiro_na_fita_e_a_fronteira` (proof elided · prova elidida)

> O operador inteiro na fita é a fronteira.

```lean
theorem o_operador_inteiro_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool,
      (∀ f, AFormulaPrimitiva.primitiva (σ f) true = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.AMaquinaUmIgualUm` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaUmIgualUm.lean)

> # A máquina 1=1: o percurso integral das dobras
>
> Leitura [ONTO]: a máquina 1 igual a 1, cujo prazo polinomial é justamente o percurso integral de todas as dobras; quando todas as dobras se completam, 1 é igual a 1 e houve leitura da fronteira.
>
> A dobra na letra `i` reparte a fórmula nas duas faces `[⟨i, 1⟩] :: ψ` e `[⟨i, 0⟩] :: ψ` (é a dobra de
> `OPrecoDoReconhecimento.desce` e de `OProjetorNosNomes.o_posto_se_reparte_pela_letra`).
>
> **Derivado.**
>
> 1. `percurso`: o número de dobras do percurso integral. ★ `as_dobras_do_percurso_integral`:
>    `percurso + 1 = 2^(letras)`; para toda fórmula de `n` letras, `2ⁿ − 1` dobras.
> 2. `folhas`: as fórmulas onde as dobras se completam. `o_numero_de_folhas` = 2ⁿ;
>    `a_soma_das_folhas`: os Nomes se repartem sem perda pelas folhas.
> 3. ★ `completas_as_dobras_a_fronteira_e_lida`: há Nome se e só se, completas as dobras, alguma folha lê 1=1.
> 4. `com_o_reconhecedor_bastam_n_dobras`: escolhida a face certa em cada letra, `n` dobras levam ao Nome
>    (`a_busca_acha`, `as_perguntas_da_busca`); a escolha da face é um reconhecimento.
>
> **Parede, no ponto exato.** ★ `quem_le_so_as_folhas_percorre_todas`: quem lê 1=1 só nas folhas e deixa uma de
> fora é enganado: `palavra w` (Nome só em `w`) e a primitiva falsa concordam em toda outra folha.
> `menos_de_2n_folhas_nao_decidem`: com menos de 2ⁿ folhas lidas, há duas fórmulas indistinguíveis, uma com Nome
> e outra sem. O percurso integral é uma dobra por palavra, não por letra nem por cláusula.
>
> O polinomial exige escolher a face lendo a fórmula na fita, o que é o reconhecedor
> (`OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira`). `AFronteira` segue [OPEN].

**def** `TGLExt.AMaquinaUmIgualUm.percurso`

> As dobras do percurso integral.

```lean
def percurso : List (Fin n) → CNF n → ℕ
  | [], _ => 0
  | i :: l, ψ => 1 + percurso l ([⟨i, true⟩] :: ψ) + percurso l ([⟨i, false⟩] :: ψ)
```

**theorem** `TGLExt.AMaquinaUmIgualUm.as_dobras_do_percurso_integral` (proof elided · prova elidida)

> ★ **AS DOBRAS DO PERCURSO INTEGRAL.**

```lean
theorem as_dobras_do_percurso_integral : ∀ (l : List (Fin n)) (ψ : CNF n),
    percurso l ψ + 1 = 2 ^ l.length
  | [], _ => rfl
  | i :: l, ψ => by
      have a := …
```

**theorem** `TGLExt.AMaquinaUmIgualUm.para_toda_formula_2n_menos_um` (proof elided · prova elidida)

```lean
theorem para_toda_formula_2n_menos_um (φ : CNF n) : percurso (List.finRange n) φ + 1 = 2 ^ n := …
```

**def** `TGLExt.AMaquinaUmIgualUm.folhas`

> As folhas: onde as dobras se completam.

```lean
def folhas : List (Fin n) → CNF n → List (CNF n)
  | [], ψ => [ψ]
  | i :: l, ψ => folhas l ([⟨i, true⟩] :: ψ) ++ folhas l ([⟨i, false⟩] :: ψ)
```

**theorem** `TGLExt.AMaquinaUmIgualUm.o_numero_de_folhas`

```lean
theorem o_numero_de_folhas : ∀ (l : List (Fin n)) (ψ : CNF n), (folhas l ψ).length = 2 ^ l.length
  | [], _ => rfl
  | i :: l, ψ => by
      rw [folhas, List.length_append, o_numero_de_folhas l, o_numero_de_folhas l, List.length_cons,
        pow_succ]
      ring
```

**theorem** `TGLExt.AMaquinaUmIgualUm.a_soma_das_folhas`

> Os Nomes se repartem sem perda pelas folhas.

```lean
theorem a_soma_das_folhas : ∀ (l : List (Fin n)) (ψ : CNF n),
    ((folhas l ψ).map nomes).sum = nomes ψ
  | [], ψ => by simp [folhas]
  | i :: l, ψ => by
      rw [folhas, List.map_append, List.sum_append, a_soma_das_folhas l, a_soma_das_folhas l]
      exact o_posto_se_reparte_pela_letra ψ i
```

**theorem** `TGLExt.AMaquinaUmIgualUm.completas_as_dobras_a_fronteira_e_lida` (proof elided · prova elidida)

> ★ **COMPLETAS AS DOBRAS, A FRONTEIRA É LIDA.**

```lean
theorem completas_as_dobras_a_fronteira_e_lida (φ : CNF n) :
    SAT φ ↔ ∃ ψ ∈ folhas (List.finRange n) φ, 0 < nomes ψ := …
```

**theorem** `TGLExt.AMaquinaUmIgualUm.com_o_reconhecedor_bastam_n_dobras` (proof elided · prova elidida)

> Com o reconhecedor, `n` dobras levam ao Nome.

```lean
theorem com_o_reconhecedor_bastam_n_dobras (R : CNF n → Bool) (φ : CNF n)
    (hR : ∀ ψ : CNF n, φ <:+ ψ → (R ψ = true ↔ SAT ψ)) (hs : SAT φ) :
    custoCNF φ (OPrecoDoReconhecimento.busca R φ) = 0 ∧
      OPrecoDoReconhecimento.perguntas R (List.finRange n) φ = n := …
```

**theorem** `TGLExt.AMaquinaUmIgualUm.quem_le_so_as_folhas_percorre_todas` (proof elided · prova elidida)

> ★ **PAREDE: QUEM LÊ SÓ AS FOLHAS PERCORRE TODAS.**

```lean
theorem quem_le_so_as_folhas_percorre_todas (S : Finset (Assignment n)) (w : Assignment n)
    (hw : w ∉ S) :
    (∀ x ∈ S, (custoCNF (palavra w) x = 0 ↔ custoCNF (AFormulaPrimitiva.falso : CNF n) x = 0)) ∧
      SAT (palavra w) ∧ ¬ SAT (AFormulaPrimitiva.falso : CNF n) := …
```

**theorem** `TGLExt.AMaquinaUmIgualUm.menos_de_2n_folhas_nao_decidem` (proof elided · prova elidida)

> Com menos de `2ⁿ` folhas lidas, há duas fórmulas indistinguíveis, uma com Nome e outra sem.

```lean
theorem menos_de_2n_folhas_nao_decidem (S : Finset (Assignment n)) (hS : S.card < 2 ^ n) :
    ∃ φ ψ : CNF n, (∀ x ∈ S, (custoCNF φ x = 0 ↔ custoCNF ψ x = 0)) ∧ SAT φ ∧ ¬ SAT ψ := …
```

