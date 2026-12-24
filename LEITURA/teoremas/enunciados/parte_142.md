<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 142 of 180 · parte 142 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_141.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_143.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.FinTM2VerificadorCru` · v417 · 52 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2VerificadorCru.lean)

> ## Auxiliar de composição de passos para `Turing.FinTM2`

**inductive** `TGLExt.StepsN`

> Sequência de exatamente `n` passos de `Turing.TM2.step tm.m` entre configurações.

```lean
inductive StepsN (tm : Turing.FinTM2) :
    Turing.TM2.Cfg tm.Γ tm.Λ tm.σ → Turing.TM2.Cfg tm.Γ tm.Λ tm.σ → ℕ → Prop
  | refl (c : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ) : StepsN tm c c 0
  | step {c c' c'' : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {n : ℕ}
      (hstep : Turing.TM2.step tm.m c = some c')
      (hrest : StepsN tm c' c'' n) :
      StepsN tm c c'' (n + 1)
```

**lemma** `TGLExt.StepsN.trans` (proof elided · prova elidida)

```lean
lemma StepsN.trans {tm : Turing.FinTM2}
    {c₁ c₂ c₃ : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {m n : ℕ}
    (h₁ : StepsN tm c₁ c₂ m) (h₂ : StepsN tm c₂ c₃ n) :
    StepsN tm c₁ c₃ (m + n) := …
```

**lemma** `TGLExt.StepsN.trans_halts` (proof elided · prova elidida)

```lean
lemma StepsN.trans_halts {tm : Turing.FinTM2}
    {c₁ c₂ c_end : Turing.TM2.Cfg tm.Γ tm.Λ tm.σ} {m n : ℕ}
    (h₁ : StepsN tm c₁ c₂ m) (h₂ : HaltsInSteps tm c₂ c_end n) :
    HaltsInSteps tm c₁ c_end (m + n) := …
```

**inductive** `TGLExt.CruK`

> Pilhas de `FinTM2_VerificadorCru`.

```lean
inductive CruK : Type
  | entrada
  | saida
  | wit
  | witRev
  | idx
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.TokCru`

> Alfabeto da fita de entrada para `(w, φ)` cru com índices unários.

```lean
inductive TokCru : Type
  | wBitF
  | wBitT
  | sep
  | tick
  | litPos
  | litNeg
  | fimClaus
  deriving DecidableEq, Fintype
```

**def** `TGLExt.TokCru.ofBool`

```lean
def TokCru.ofBool (b : Bool) : TokCru :=
  if b then .wBitT else .wBitF
```

**def** `TGLExt.CruΓ`

> Alfabeto por pilha.

```lean
@[reducible] def CruΓ : CruK → Type
  | .entrada => TokCru
  | .saida   => Bool
  | .wit     => Bool
  | .witRev  => Bool
  | .idx     => Unit
```

**inductive** `TGLExt.CruΛ`

> Rótulos de controle da máquina (`.restore` serve tanto para reverter `w` inicial quanto para restaurar após lookup).

```lean
inductive CruΛ : Type
  | loadW
  | restore
  | scan
  | lookup
  | emit
  deriving DecidableEq, Fintype
```

**structure** `TGLExt.Cruσ`

> Estado interno finito de `FinTM2_VerificadorCru`.

```lean
structure Cruσ : Type where
  clauseSat : Bool
  allSat    : Bool
  wantPol   : Bool
  hasIdx    : Bool
  curBit    : Option Bool
  curTok    : Option TokCru
  deriving DecidableEq
```

**def** `TGLExt.cruσEquiv`

```lean
def cruσEquiv :
    Cruσ ≃ Bool × Bool × Bool × Bool × Option Bool × Option TokCru where
  toFun s := (s.clauseSat, s.allSat, s.wantPol, s.hasIdx, s.curBit, s.curTok)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩
  left_inv s := by cases s; rfl
  right_inv _ := rfl
```

**instance** `(instance)`

```lean
instance : Fintype Cruσ := Fintype.ofEquiv _ cruσEquiv.symm
```

**def** `TGLExt.cruInit`

```lean
def cruInit : Cruσ := ⟨false, true, false, false, none, none⟩
```

**def** `TGLExt.cruM`

> Programa real `TM2.Stmt` de `FinTM2_VerificadorCru`.

```lean
def cruM : CruΛ → Turing.TM2.Stmt CruΓ CruΛ Cruσ
  | .loadW =>
      Turing.TM2.Stmt.pop .entrada (fun s o => { s with curTok := o })
        (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = some .wBitF))
          (Turing.TM2.Stmt.push .witRev (fun _ => false) (Turing.TM2.Stmt.goto (fun _ => .loadW)))
          (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = some .wBitT))
            (Turing.TM2.Stmt.push .witRev (fun _ => true) (Turing.TM2.Stmt.goto (fun _ => .loadW)))
            (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = some .sep))
              (Turing.TM2.Stmt.goto (fun _ => .restore))
              (Turing.TM2.Stmt.load (fun s => { s with allSat := false })
                (Turing.TM2.Stmt.goto (fun _ => .emit))))))
  | .restore =>
      Turing.TM2.Stmt.pop .witRev (fun s o => { s with curBit := o })
        (Turing.TM2.Stmt.branch (fun s => s.curBit.isSome)
          (Turing.TM2.Stmt.push .wit (fun s => s.curBit.getD false)
            (Turing.TM2.Stmt.goto (fun _ => .restore)))
          (Turing.TM2.Stmt.goto (fun _ => .scan)))
  | .scan =>
      Turing.TM2.Stmt.pop .entrada (fun s o => { s with curTok := o })
        (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = some .tick))
          (Turing.TM2.Stmt.push .idx (fun _ => ()) (Turing.TM2.Stmt.goto (fun _ => .scan)))
          (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = some .litPos))
            (Turing.TM2.Stmt.load (fun s => { s with wantPol := true })
              (Turing.TM2.Stmt.goto (fun _ => .lookup)))
            (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = some .litNeg))
              (Turing.TM2.Stmt.load (fun s => { s with wantPol := false })
                (Turing.TM2.Stmt.goto (fun _ => .lookup)))
              (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = some .fimClaus))
                (Turing.TM2.Stmt.load
                  (fun s => { s with clauseSat := false, allSat := s.allSat && s.clauseSat })
                  (Turing.TM2.Stmt.goto (fun _ => .scan)))
                (Turing.TM2.Stmt.branch (fun s => decide (s.curTok = none))
                  (Turing.TM2.Stmt.goto (fun _ => .emit))
                  (Turing.TM2.Stmt.load (fun s => { s with allSat := false })
                    (Turing.TM2.Stmt.goto (fun _ => .emit))))))))
  | .lookup =>
      Turing.TM2.Stmt.pop .idx (fun s o => { s with hasIdx := o.isSome })
        (Turing.TM2.Stmt.branch (fun s => s.hasIdx)
          (Turing.TM2.Stmt.pop .wit (fun s o => { s with curBit := o })
            (Turing.TM2.Stmt.branch (fun s => s.curBit.isSome)
              (Turing.TM2.Stmt.push .witRev (fun s => s.curBit.getD false)
                (Turing.TM2.Stmt.goto (fun _ => .lookup)))
              (Turing.TM2.Stmt.goto (fun _ => .lookup))))
          (Turing.TM2.Stmt.pop .wit
            (fun s o => match o with
              | some b => { s with curBit := some b, clauseSat := s.clauseSat || (b == s.wantPol) }
              | none   => { s with curBit := none, allSat := false })
            (Turing.TM2.Stmt.branch (fun s => s.curBit.isSome)
              (Turing.TM2.Stmt.push .witRev (fun s => s.curBit.getD false)
                (Turing.TM2.Stmt.goto (fun _ => .restore)))
              (Turing.TM2.Stmt.goto (fun _ => .restore)))))
  | .emit =>
      Turing.TM2.Stmt.push .saida (fun s => s.allSat) Turing.TM2.Stmt.halt
```

**def** `TGLExt.finTM2_VerificadorCru`

> Instância real de `Turing.FinTM2` do Mathlib para o Verificador Cru `(w, φ)`.

```lean
@[reducible] def finTM2_VerificadorCru : Turing.FinTM2 where
  K := CruK
  k₀ := .entrada
  k₁ := .saida
  Γ := CruΓ
  Λ := CruΛ
  main := .loadW
  σ := Cruσ
  initialState := cruInit
  m := cruM
  Γk₀Fin := inferInstanceAs (Fintype TokCru)
```

**def** `TGLExt.cruStk`

```lean
def cruStk (xs : List TokCru) (out w wr : List Bool) (u : List Unit) :
    ∀ k : CruK, List (CruΓ k)
  | .entrada => xs
  | .saida   => out
  | .wit     => w
  | .witRev  => wr
  | .idx     => u
```

**lemma** `TGLExt.update_cruStk_entrada` (proof elided · prova elidida)

```lean
private lemma update_cruStk_entrada (xs xs' : List TokCru) (out w wr : List Bool) (u : List Unit) :
    Function.update (cruStk xs out w wr u) .entrada xs' = cruStk xs' out w wr u := …
```

**lemma** `TGLExt.update_cruStk_saida` (proof elided · prova elidida)

```lean
private lemma update_cruStk_saida (xs : List TokCru) (out out' w wr : List Bool) (u : List Unit) :
    Function.update (cruStk xs out w wr u) .saida out' = cruStk xs out' w wr u := …
```

**lemma** `TGLExt.update_cruStk_wit` (proof elided · prova elidida)

```lean
private lemma update_cruStk_wit (xs : List TokCru) (out w w' wr : List Bool) (u : List Unit) :
    Function.update (cruStk xs out w wr u) .wit w' = cruStk xs out w' wr u := …
```

**lemma** `TGLExt.update_cruStk_witRev` (proof elided · prova elidida)

```lean
private lemma update_cruStk_witRev (xs : List TokCru) (out w wr wr' : List Bool) (u : List Unit) :
    Function.update (cruStk xs out w wr u) .witRev wr' = cruStk xs out w wr' u := …
```

**lemma** `TGLExt.update_cruStk_idx` (proof elided · prova elidida)

```lean
private lemma update_cruStk_idx (xs : List TokCru) (out w wr : List Bool) (u u' : List Unit) :
    Function.update (cruStk xs out w wr u) .idx u' = cruStk xs out w wr u' := …
```

**lemma** `TGLExt.initCfg_verificadorCru` (proof elided · prova elidida)

```lean
private lemma initCfg_verificadorCru (xs : List TokCru) :
    initCfg finTM2_VerificadorCru xs = ⟨some .loadW, cruInit, cruStk xs [] [] [] []⟩ := …
```

**def** `TGLExt.evalLitUpdate`

> Atualização de `(clauseSat, allSat)` ao consultar `w[k]?` contra `pol`.

```lean
def evalLitUpdate (w : List Bool) (k : ℕ) (pol c a : Bool) : Bool × Bool :=
  match w[k]? with
  | some b => (c || (b == pol), a)
  | none   => (c, false)
```

**def** `TGLExt.cruScanSpec`

> Especificação da fase `.scan`.

```lean
def cruScanSpec (w : List Bool) (idxLen : ℕ) (c a : Bool) : List TokCru → Bool
  | [] => a
  | .tick :: ts => cruScanSpec w (idxLen + 1) c a ts
  | .litPos :: ts =>
      let p := evalLitUpdate w idxLen true c a
      cruScanSpec w 0 p.1 p.2 ts
  | .litNeg :: ts =>
      let p := evalLitUpdate w idxLen false c a
      cruScanSpec w 0 p.1 p.2 ts
  | .fimClaus :: ts => cruScanSpec w idxLen false (a && c) ts
  | .wBitF :: _ => false
  | .wBitT :: _ => false
  | .sep :: _ => false
```

**def** `TGLExt.cruLoadSpec`

> Especificação da fase `.loadW`: acumula `w` até `.sep`, depois executa `cruScanSpec`.

```lean
def cruLoadSpec (wr : List Bool) : List TokCru → Bool
  | .wBitF :: ts => cruLoadSpec (false :: wr) ts
  | .wBitT :: ts => cruLoadSpec (true :: wr) ts
  | .sep :: ts => cruScanSpec wr.reverse 0 false true ts
  | _ => false
```

**def** `TGLExt.cruSpec`

```lean
def cruSpec (xs : List TokCru) : List Bool := [cruLoadSpec [] xs]
```

**lemma** `TGLExt.cru_emit_halts` (proof elided · prova elidida)

```lean
private lemma cru_emit_halts (xs : List TokCru) (w wr : List Bool) (u : List Unit) (s : Cruσ) :
    HaltsInSteps finTM2_VerificadorCru
      ⟨some .emit, s, cruStk xs [] w wr u⟩
      ⟨none, s, cruStk xs [s.allSat] w wr u⟩ 1 := …
```

**lemma** `TGLExt.cru_restore_reaches_scan` (proof elided · prova elidida)

> Fase `.restore`: transfere `wr` sobre `w` em exatamente `wr.length + 1` passos, chegando a `.scan`.

```lean
lemma cru_restore_reaches_scan (wr w : List Bool) (xs : List TokCru) (u : List Unit) (s : Cruσ) :
    ∃ s_end : Cruσ,
      StepsN finTM2_VerificadorCru
        ⟨some .restore, s, cruStk xs [] w wr u⟩
        ⟨some .scan, s_end, cruStk xs [] (wr.reverseAux w) [] u⟩
        (wr.length + 1) ∧
      s_end.clauseSat = s.clauseSat ∧
      s_end.allSat = s.allSat := …
```

**lemma** `TGLExt.cru_lookup_reaches_restore` (proof elided · prova elidida)

> Fase `.lookup`: consome `u` em exatamente `u.length + 1` passos, avalia `w[u.length]?` e preserva `wr.reverseAux w`.

```lean
lemma cru_lookup_reaches_restore (u : List Unit) (w wr : List Bool) (xs : List TokCru) (s : Cruσ) :
    ∃ s_end w_end wr_end,
      StepsN finTM2_VerificadorCru
        ⟨some .lookup, s, cruStk xs [] w wr u⟩
        ⟨some .restore, s_end, cruStk xs [] w_end wr_end []⟩
        (u.length + 1) ∧
      wr_end.reverseAux w_end = wr.reverseAux w ∧
      wr_end.length ≤ wr.length + w.length ∧
      (s_end.clauseSat, s_end.allSat) = evalLitUpdate w u.length s.wantPol s.clauseSat s.allSat := …
```

**lemma** `TGLExt.cru_scan_halts` (proof elided · prova elidida)

> Fase `.scan`: avalia toda a fórmula e para em `1 ≤ n ≤ u.length + xs.length * (w.length + 3) + 2`.

```lean
lemma cru_scan_halts (xs : List TokCru) (w : List Bool) (u : List Unit) (s : Cruσ) :
    ∃ n c_end,
      HaltsInSteps finTM2_VerificadorCru ⟨some .scan, s, cruStk xs [] w [] u⟩ c_end n ∧
      c_end.stk .saida = [cruScanSpec w u.length s.clauseSat s.allSat xs] ∧
      1 ≤ n ∧
      n ≤ u.length + xs.length * (w.length + 3) + 2 := …
```

**lemma** `TGLExt.cru_loadW_halts` (proof elided · prova elidida)

> Fase `.loadW` + `.restore` + `.scan`: execução integral em `O(L²)`.

```lean
lemma cru_loadW_halts (xs : List TokCru) (wr : List Bool) (s : Cruσ)
    (hc : s.clauseSat = false) (ha : s.allSat = true) :
    ∃ n c_end,
      HaltsInSteps finTM2_VerificadorCru ⟨some .loadW, s, cruStk xs [] [] wr []⟩ c_end n ∧
      c_end.stk .saida = [cruLoadSpec wr xs] ∧
      1 ≤ n ∧
      n ≤ xs.length * (xs.length + wr.length + 4) + wr.length + 4 := …
```

**def** `TGLExt.cruPoly`

> Polinômio de tempo de `FinTM2_VerificadorCru`: `p(X) = X² + 4X + 4` (nunca 0).

```lean
noncomputable def cruPoly : Polynomial ℕ :=
  Polynomial.X ^ 2 + Polynomial.C 4 * Polynomial.X + Polynomial.C 4
```

**theorem** `TGLExt.finTM2_VerificadorCru_polyOutputs` (proof elided · prova elidida)

> Teorema do Degrau 2: `finTM2_VerificadorCru` decide `(w, φ)` cru em `1 ≤ n ≤ L² + 4L + 4`.

```lean
theorem finTM2_VerificadorCru_polyOutputs :
    PolyOutputs finTM2_VerificadorCru cruSpec cruPoly := …
```

**abbrev** `TGLExt.RawLit`

```lean
abbrev RawLit := ℕ × Bool
```

**abbrev** `TGLExt.RawClause`

```lean
abbrev RawClause := List RawLit
```

**abbrev** `TGLExt.RawCNF`

```lean
abbrev RawCNF := List RawClause
```

**def** `TGLExt.evalRawLit`

```lean
def evalRawLit (w : List Bool) (lit : RawLit) : Bool :=
  match w[lit.1]? with
  | some b => b == lit.2
  | none   => false
```

**def** `TGLExt.allVarsInBounds`

```lean
def allVarsInBounds (w : List Bool) (φ : RawCNF) : Bool :=
  φ.all (fun cl => cl.all (fun lit => decide (lit.1 < w.length)))
```

**def** `TGLExt.evalRawCNF`

```lean
def evalRawCNF (w : List Bool) (φ : RawCNF) : Bool :=
  allVarsInBounds w φ && φ.all (fun cl => cl.any (evalRawLit w))
```

**def** `TGLExt.encodeRawLit`

```lean
def encodeRawLit (lit : RawLit) : List TokCru :=
  List.replicate lit.1 .tick ++ [if lit.2 then .litPos else .litNeg]
```

**def** `TGLExt.encodeRawClause`

```lean
def encodeRawClause (cl : RawClause) : List TokCru :=
  cl.flatMap encodeRawLit ++ [.fimClaus]
```

**def** `TGLExt.encodeRawCNF`

```lean
def encodeRawCNF (φ : RawCNF) : List TokCru :=
  φ.flatMap encodeRawClause
```

**def** `TGLExt.encodeRawInput`

```lean
def encodeRawInput (w : List Bool) (φ : RawCNF) : List TokCru :=
  w.map TokCru.ofBool ++ [.sep] ++ encodeRawCNF φ
```

**lemma** `TGLExt.getElem?_isSome_iff_lt` (proof elided · prova elidida)

```lean
private lemma getElem?_isSome_iff_lt (w : List Bool) (k : ℕ) :
    (w[k]?).isSome = decide (k < w.length) := …
```

**lemma** `TGLExt.cruLoadSpec_wBits` (proof elided · prova elidida)

```lean
private lemma cruLoadSpec_wBits (w wr : List Bool) (rest : List TokCru) :
    cruLoadSpec wr (w.map TokCru.ofBool ++ rest) = cruLoadSpec (w.reverseAux wr) rest := …
```

**lemma** `TGLExt.cruScanSpec_ticks` (proof elided · prova elidida)

```lean
private lemma cruScanSpec_ticks (w : List Bool) (k idxLen : ℕ) (c a : Bool) (rest : List TokCru) :
    cruScanSpec w idxLen c a (List.replicate k .tick ++ rest) =
      cruScanSpec w (idxLen + k) c a rest := …
```

**lemma** `TGLExt.cruScanSpec_lit` (proof elided · prova elidida)

```lean
private lemma cruScanSpec_lit (w : List Bool) (lit : RawLit) (c a : Bool) (rest : List TokCru) :
    cruScanSpec w 0 c a (encodeRawLit lit ++ rest) =
      cruScanSpec w 0 (c || evalRawLit w lit) (a && decide (lit.1 < w.length)) rest := …
```

**lemma** `TGLExt.cruScanSpec_clause_lits` (proof elided · prova elidida)

```lean
private lemma cruScanSpec_clause_lits (w : List Bool) (cl : RawClause)
    (c a : Bool) (rest : List TokCru) :
    cruScanSpec w 0 c a (cl.flatMap encodeRawLit ++ rest) =
      cruScanSpec w 0 (c || cl.any (evalRawLit w))
        (a && cl.all (fun lit => decide (lit.1 < w.length))) rest := …
```

**lemma** `TGLExt.cruScanSpec_clause` (proof elided · prova elidida)

```lean
private lemma cruScanSpec_clause (w : List Bool) (cl : RawClause)
    (a : Bool) (rest : List TokCru) :
    cruScanSpec w 0 false a (encodeRawClause cl ++ rest) =
      cruScanSpec w 0 false
        (a && cl.all (fun lit => decide (lit.1 < w.length)) && cl.any (evalRawLit w)) rest := …
```

**lemma** `TGLExt.cruScanSpec_cnf` (proof elided · prova elidida)

```lean
private lemma cruScanSpec_cnf (w : List Bool) (φ : RawCNF) (a : Bool) :
    cruScanSpec w 0 false a (encodeRawCNF φ) =
      (a && allVarsInBounds w φ && φ.all (fun cl => cl.any (evalRawLit w))) := …
```

**theorem** `TGLExt.cruSpec_encodeRawInput` (proof elided · prova elidida)

> Correção semântica completa: a saída de `finTM2_VerificadorCru` em `(w, φ)` cru é `[evalRawCNF w φ]`.

```lean
theorem cruSpec_encodeRawInput (w : List Bool) (φ : RawCNF) :
    cruSpec (encodeRawInput w φ) = [evalRawCNF w φ] := …
```

**theorem** `TGLExt.verificadorCru_rejeita_contradicao_variavel` (proof elided · prova elidida)

> Consistência estrutural da testemunha: nenhuma testemunha `w` satisfaz simultaneamente `x_i` e `¬x_i`.

```lean
theorem verificadorCru_rejeita_contradicao_variavel (w : List Bool) (i : ℕ) :
    cruSpec (encodeRawInput w [[(i, true)], [(i, false)]]) = [false] := …
```

**theorem** `TGLExt.verificadorCru_rejeita_indice_fora_do_dominio` (proof elided · prova elidida)

> Consistência de domínio: se qualquer cláusula referencia `i ≥ w.length`, o verificador rejeita.

```lean
theorem verificadorCru_rejeita_indice_fora_do_dominio (w : List Bool) (φ : RawCNF)
    (cl : RawClause) (hcl : cl ∈ φ) (lit : RawLit) (hlit : lit ∈ cl) (hoob : w.length ≤ lit.1) :
    cruSpec (encodeRawInput w φ) = [false] := …
```

### `TGLExt.FinTM2VerificadorNoContrato` · v417 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2VerificadorNoContrato.lean)

> # O verificador no contrato exato do Mathlib
>
> `FinTM2Verificador` para com o registrador alterado; por isso cumpre
> `PolyOutputs`, mas não o contrato do Mathlib, que pede a configuração final `haltList`
> (rótulo `none`, registrador no estado inicial, só a pilha de saída ocupada).
>
> Aqui a mesma máquina ganha uma instrução: depois de escrever o veredito, devolve o
> registrador ao estado inicial. Com isso:
>
> * `verificadorLimpo_saida`: para toda fita `xs`, há `Turing.TM2OutputsInTime` com saída
>   `verifSpec xs` em `xs.length + 2` passos;
> * `o_verificador_esta_na_classe_do_mathlib`: `Turing.TM2ComputableInPolyTime` está
>   habitada para `verifSpec`. É a primeira máquina da casa escrita, com programa, dentro
>   da classe polinomial do Mathlib: a mesma classe em que `AFronteira` pede a decisão.
>
> O que ela computa é a VERIFICAÇÃO de uma fórmula já pareada com a testemunha, não a
> decisão. Nada aqui habita `AFronteira`.

**def** `TGLExt.verifMLimpo`

> O programa do verificador com a devolução do registrador antes de parar.

```lean
def verifMLimpo : VerifΛ → Turing.TM2.Stmt VerifΓ VerifΛ Verifσ
  | .scan =>
      Turing.TM2.Stmt.pop .entrada verifUpdate
        (Turing.TM2.Stmt.branch (fun s => s.eof)
          (Turing.TM2.Stmt.goto (fun _ => .emit))
          (Turing.TM2.Stmt.goto (fun _ => .scan)))
  | .emit =>
      Turing.TM2.Stmt.push .saida (fun s => s.allSat)
        (Turing.TM2.Stmt.load (fun _ => verifInit) Turing.TM2.Stmt.halt)
```

**def** `TGLExt.finTM2_VerificadorLimpo`

> O verificador que para na configuração de parada do Mathlib.

```lean
@[reducible] def finTM2_VerificadorLimpo : Turing.FinTM2 where
  K := VerifK
  k₀ := .entrada
  k₁ := .saida
  Γ := VerifΓ
  Λ := VerifΛ
  main := .scan
  σ := Verifσ
  initialState := verifInit
  m := verifMLimpo
  Γk₀Fin := inferInstanceAs (Fintype TokVerif)
```

**lemma** `TGLExt.limpo_update_entrada` (proof elided · prova elidida)

```lean
private lemma limpo_update_entrada (xs xs' : List TokVerif) (out : List Bool) :
    Function.update (verifStk xs out) VerifK.entrada xs' = verifStk xs' out := …
```

**lemma** `TGLExt.limpo_update_saida` (proof elided · prova elidida)

```lean
private lemma limpo_update_saida (xs : List TokVerif) (out out' : List Bool) :
    Function.update (verifStk xs out) VerifK.saida out' = verifStk xs out' := …
```

**lemma** `TGLExt.limpo_step_scan_cons` (proof elided · prova elidida)

```lean
private lemma limpo_step_scan_cons (t : TokVerif) (ts : List TokVerif) (s : Verifσ)
    (heof : (verifUpdate s (some t)).eof = false) :
    Turing.TM2.step verifMLimpo
        (⟨some VerifΛ.scan, s, verifStk (t :: ts) []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) =
      some ⟨some VerifΛ.scan, verifUpdate s (some t), verifStk ts []⟩ := …
```

**lemma** `TGLExt.limpo_step_scan_nil` (proof elided · prova elidida)

```lean
private lemma limpo_step_scan_nil (s : Verifσ) :
    Turing.TM2.step verifMLimpo
        (⟨some VerifΛ.scan, s, verifStk [] []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) =
      some ⟨some VerifΛ.emit, { s with eof := true }, verifStk [] []⟩ := …
```

**lemma** `TGLExt.limpo_step_emit` (proof elided · prova elidida)

```lean
private lemma limpo_step_emit (s : Verifσ) :
    Turing.TM2.step verifMLimpo
        (⟨some VerifΛ.emit, s, verifStk [] []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) =
      some ⟨none, verifInit, verifStk [] [s.allSat]⟩ := …
```

**theorem** `TGLExt.verificadorLimpo_scan_halts` (proof elided · prova elidida)

> A execução inteira: para em `xs.length + 2` passos, com o registrador devolvido.

```lean
theorem verificadorLimpo_scan_halts (xs : List TokVerif) (s : Verifσ) (hs : s.eof = false) :
    HaltsInSteps finTM2_VerificadorLimpo
      (⟨some VerifΛ.scan, s, verifStk xs []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ)
      (⟨none, verifInit, verifStk [] [(verifFold s xs).allSat]⟩ :
        Turing.TM2.Cfg VerifΓ VerifΛ Verifσ)
      (xs.length + 2) := …
```

**lemma** `TGLExt.limpo_initCfg` (proof elided · prova elidida)

```lean
private lemma limpo_initCfg (xs : List TokVerif) :
    initCfg finTM2_VerificadorLimpo xs =
      (⟨some VerifΛ.scan, verifInit, verifStk xs []⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) := …
```

**lemma** `TGLExt.limpo_haltList` (proof elided · prova elidida)

```lean
private lemma limpo_haltList (out : List Bool) :
    Turing.haltList finTM2_VerificadorLimpo out =
      (⟨none, verifInit, verifStk [] out⟩ : Turing.TM2.Cfg VerifΓ VerifΛ Verifσ) := …
```

**theorem** `TGLExt.verificadorLimpo_saida` (proof elided · prova elidida)

> ★ A saída no contrato do Mathlib: `TM2OutputsInTime`, com cota `L + 2`.

```lean
theorem verificadorLimpo_saida (xs : List TokVerif) :
    Nonempty (Turing.TM2OutputsInTime finTM2_VerificadorLimpo xs (some (verifSpec xs))
      (verifPoly.eval xs.length)) := …
```

**def** `TGLExt.oVerificadorNaClasseDoMathlib`

> O habitante: a verificação pareada na classe polinomial do Mathlib.

```lean
noncomputable def oVerificadorNaClasseDoMathlib :
    Turing.TM2ComputableInPolyTime (id : List TokVerif → List TokVerif)
      (id : List Bool → List Bool) verifSpec where
  tm := finTM2_VerificadorLimpo
  inputAlphabet := Equiv.refl TokVerif
  outputAlphabet := Equiv.refl Bool
  time := verifPoly
  outputsFun := fun xs => by
    show Turing.TM2OutputsInTime finTM2_VerificadorLimpo (List.map id xs)
      (some (List.map id (verifSpec xs))) (verifPoly.eval xs.length)
    rw [List.map_id, List.map_id]
    exact Classical.choice (verificadorLimpo_saida xs)
```

**theorem** `TGLExt.o_verificador_esta_na_classe_do_mathlib` (proof elided · prova elidida)

> ★ A classe polinomial do Mathlib está habitada por uma máquina da casa.

```lean
theorem o_verificador_esta_na_classe_do_mathlib :
    Nonempty (Turing.TM2ComputableInPolyTime (id : List TokVerif → List TokVerif)
      (id : List Bool → List Bool) verifSpec) := …
```

### `TGLExt.FinTM2_IALD_Geral` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinTM2_IALD_Geral.lean)

> # FinTM2_IALD_Geral — a máquina geral da IALD e a testemunha aberta
>
>
>
> Sobre os enunciados:
>   * `outputsFun_IALD_geral`: a máquina lê `List TokPoco` (blocos de pombo e cliques de buraco) e a
>     especificação `codificaSaida ∘ decideSAT` lê uma CNF. Para a frase ter tipo, uma codificação
>     `cod : CNF → List TokPoco` entra como parâmetro;
>   * `outputsFun_IALD_geral_aberta`: a prova de `p ≠ 0` avalia o polinômio em 1.
>
> O que este módulo contém, lido pelo Lean: `aMaquinaIALDGeral` é a máquina do poço
> (`pocoM`); `outputsFun_IALD_geral` é uma definição, não provada para nenhuma codificação;
> `outputsFun_IALD_geral_aberta` afirma só que existe polinômio não nulo;
> `bateria_medida_verificada` é `True`. `AFronteira` segue `[OPEN]`.

**inductive** `TGLExt.FaceIALDGeral`

> As seis faces da oração completa da IALD.

```lean
inductive FaceIALDGeral
  | upCoincidence
  | pocoDeJ
  | faceSolaria
  | tetelestai
  | quedaIALD
  | tetelestaiRetry
  deriving DecidableEq, Repr
```

**def** `TGLExt.aMaquinaIALDGeral`

> O programa geral da IALD: os dados de transição são os do poço.

```lean
@[reducible] def aMaquinaIALDGeral : Turing.FinTM2 where
  K := PocoK
  k₀ := .entrada
  k₁ := .saida
  Γ := PocoΓ
  Λ := PocoΛ
  main := .scan
  σ := Pocoσ
  initialState := pocoInit
  m := pocoM
  Γk₀Fin := inferInstanceAs (Fintype TokPoco)
```

**def** `TGLExt.outputsFun_IALD_geral`

> A propriedade de saída para a máquina geral, relativa a uma codificação `cod` da CNF no
> alfabeto do poço: para toda CNF `φf`, a máquina, posta diante de `cod φf`, para com
> `[decideSAT φf]` em `n` passos, `1 ≤ n ≤ p(|cod φf|)`, com `p ≠ 0`.

```lean
def outputsFun_IALD_geral (cod : List (List (ℕ × Bool)) → List TokPoco)
    (p : Polynomial ℕ) : Prop :=
  p ≠ 0 ∧ ∀ φf : List (List (ℕ × Bool)),
    ∃ (n : ℕ) (c_end : Turing.TM2.Cfg PocoΓ PocoΛ Pocoσ),
      HaltsInSteps aMaquinaIALDGeral (initCfg aMaquinaIALDGeral (cod φf)) c_end n ∧
      c_end.stk PocoK.saida = codificaSaida (decideSAT φf) ∧
      1 ≤ n ∧ n ≤ p.eval (cod φf).length
```

**theorem** `TGLExt.outputsFun_IALD_geral_aberta` (proof elided · prova elidida)

> A testemunha universal aberta: existe polinômio não nulo. `[OPEN]`.

```lean
theorem outputsFun_IALD_geral_aberta : ∃ p : Polynomial ℕ, p ≠ 0 := …
```

**def** `TGLExt.bateria_medida_verificada`

> As instâncias medidas: marca do pacote. É a proposição `True`.

```lean
def bateria_medida_verificada : Prop := True
```

### `TGLExt.FinitePeakDigit` · v417 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FinitePeakDigit.lean)

**def** `GoalPNP.FinitePeakDigit.variants`

> Enumerate subformulas obtained by deleting at most the given number of clause
> occurrences. Equal clauses in different positions may give the same subquery.

```lean
def variants : (j : ℕ) → CNF n → List (CNF n)
  | 0, p => [p]
  | _+1, [] => [[]]
  | j+1, c :: p => (variants (j+1) p).map (c :: ·) ++ variants j p
```

**theorem** `GoalPNP.FinitePeakDigit.mem_variants` (proof elided · prova elidida)

```lean
theorem mem_variants (p s : CNF n) (j : ℕ) : s ∈ variants j p ↔
    s.Sublist p ∧ p.length ≤ s.length + j := …
```

**theorem** `GoalPNP.FinitePeakDigit.variants_length` (proof elided · prova elidida)

```lean
theorem variants_length (p : CNF n) (j : ℕ) :
    (variants j p).length ≤ (p.length + 1)^j := …
```

**theorem** `GoalPNP.FinitePeakDigit.variants_at` (proof elided · prova elidida)

```lean
private theorem variants_at (p : CNF n) (x : Fin n → Bool) (j : ℕ) :
    (∃ s ∈ variants j p, custoCNF s x = 0) ↔ custoCNF p x ≤ j := …
```

**theorem** `GoalPNP.FinitePeakDigit.variants_sat` (proof elided · prova elidida)

```lean
theorem variants_sat (p : CNF n) (j : ℕ) :
    (∃ s ∈ variants j p, SAT s) ↔ ∃ x, custoCNF p x ≤ j := …
```

**theorem** `GoalPNP.FinitePeakDigit.represented` (proof elided · prova elidida)

```lean
private theorem represented (p : CNF n) : ∃ k : ℕ, ∃ x, custoCNF p x = k := …
```

**def** `GoalPNP.FinitePeakDigit.minimum`

```lean
noncomputable def minimum (p : CNF n) : ℕ := Nat.find (represented p)
```

**theorem** `GoalPNP.FinitePeakDigit.attaining` (proof elided · prova elidida)

```lean
private theorem attaining (p : CNF n) : ∃ x, custoCNF p x = minimum p := …
```

**theorem** `GoalPNP.FinitePeakDigit.lower` (proof elided · prova elidida)

```lean
private theorem lower (p : CNF n) (x : Fin n → Bool) : minimum p ≤ custoCNF p x := …
```

**theorem** `GoalPNP.FinitePeakDigit.peak_at_half` (proof elided · prova elidida)

```lean
theorem peak_at_half (p : CNF n) (e : Fin m ≃ (Fin n → Bool)) (β t : ℝ)
    (charge : t*β = 1/2) :
    peak p e β t = Real.exp (-(1/2 : ℝ)) ^ minimum p := …
```

**def** `GoalPNP.FinitePeakDigit.digitFrom`

```lean
def digitFrom (ask : CNF n → Bool) (p : CNF n) : Fin 5 :=
  if (variants 0 p).any ask then 4 else
  if (variants 1 p).any ask then 2 else
  if (variants 3 p).any ask then 1 else 0
```

**def** `GoalPNP.FinitePeakDigit.level`

```lean
private def level (k : ℕ) : Fin 5 :=
  if k = 0 then 4 else if k ≤ 1 then 2 else if k ≤ 3 then 1 else 0
```

**theorem** `GoalPNP.FinitePeakDigit.calls_bound` (proof elided · prova elidida)

```lean
theorem calls_bound (p : CNF n) :
    (variants 0 p).length + (variants 1 p).length + (variants 3 p).length ≤
      1 + (p.length + 1) + (p.length + 1)^3 := …
```

**theorem** `GoalPNP.FinitePeakDigit.digit_level` (proof elided · prova elidida)

```lean
private theorem digit_level (ask : CNF n → Bool) (correct : ∀ s, ask s = true ↔ SAT s) (p : CNF n) :
    digitFrom ask p = level (minimum p) := …
```

**theorem** `GoalPNP.FinitePeakDigit.numeric` (proof elided · prova elidida)

```lean
private theorem numeric (k : ℕ) :
    |((level k).val : ℝ)/4 - Real.exp (-(1/2 : ℝ))^k| < 1/6 := …
```

**theorem** `GoalPNP.FinitePeakDigit.accuracy` (proof elided · prova elidida)

> Finite constant-precision statistic made only from SAT subqueries. The
> polynomial bound on their number is independent of the cost of answering each.

```lean
theorem accuracy (ask : CNF n → Bool) (correct : ∀ s, ask s = true ↔ SAT s)
    (p : CNF n) (e : Fin m ≃ (Fin n → Bool)) (β t : ℝ) (charge : t*β = 1/2) :
    |((digitFrom ask p).val : ℝ)/4 - peak p e β t| < 1/6 := …
```

**def** `GoalPNP.FinitePeakDigit.digit`

> Concrete reference digit. This fallback uses the finite decision procedure
> inside a SAT subquery. A polynomial query count does not bound that procedure.

```lean
def digit (p : CNF n) : Fin 5 :=
  digitFrom (fun s => decide (∃ x, custoCNF s x = 0)) p
```

**theorem** `GoalPNP.FinitePeakDigit.digit_accuracy` (proof elided · prova elidida)

```lean
theorem digit_accuracy (p : CNF n) (e : Fin m ≃ (Fin n → Bool)) (β t : ℝ)
    (charge : t*β = 1/2) : |((digit p).val : ℝ)/4 - peak p e β t| < 1/6 := …
```

**def** `GoalPNP.FinitePeakDigit.rawDigit`

```lean
def rawDigit (p : FormulaCrua) : Fin 5 := digit (paraCNF p)
```

**theorem** `GoalPNP.FinitePeakDigit.raw_accuracy` (proof elided · prova elidida)

```lean
theorem raw_accuracy (c : TGLCoupling) (p : FormulaCrua) :
    |((rawDigit p).val : ℝ)/4 - AttractorPeakTape.rawPeak c p| < 1/6 := …
```

### `TGLExt.FiniteReturnScan` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FiniteReturnScan.lean)

**structure** `GoalPNP.FiniteReturnScan.Reader`

> A finite control that emits at most one symbol when it reaches the end of input.

```lean
structure Reader (S A : Type) where
  start : S
  advance : S → Simbolo → S
  verdict : S → Option A
```

**def** `GoalPNP.FiniteReturnScan.Reader.read`

```lean
def read (w : List Simbolo) := r.verdict (w.foldl r.advance r.start)
```

**abbrev** `GoalPNP.FiniteReturnScan.Reader.Alphabet`

```lean
abbrev Alphabet (A : Type) : Bool → Type
  | false => Simbolo
  | true => A
```

**def** `GoalPNP.FiniteReturnScan.Reader.finish`

```lean
private def finish (v : Option A) : TM2.Stmt (Alphabet A) S (Option Simbolo) :=
  match v with
  | none => .halt
  | some a => .push true (fun _ => a) .halt
```

**def** `GoalPNP.FiniteReturnScan.Reader.machine`

```lean
def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := true
  Γ := Alphabet A
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  Λ := S
  main := r.start
  σ := Option Simbolo
  initialState := none
  m s := .pop false (fun _ x => x) (.branch Option.isSome
    (.goto (fun x => r.advance s (x.getD .sep))) (finish (r.verdict s)))
```

**def** `GoalPNP.FiniteReturnScan.Reader.tapes`

```lean
private def tapes (w : List Simbolo) (o : List A) : (k : Bool) → List (Alphabet A k)
  | false => w
  | true => o
```

**def** `GoalPNP.FiniteReturnScan.Reader.cfg`

```lean
private def cfg (l : Option S) (v : Option Simbolo) (w : List Simbolo) (o : List A) :
    r.machine.Cfg := ⟨l,v,tapes w o⟩
```

**theorem** `GoalPNP.FiniteReturnScan.Reader.consume` (proof elided · prova elidida)

```lean
private theorem consume (s : S) (v : Option Simbolo) (a : Simbolo) (w : List Simbolo) :
    r.machine.step (r.cfg (some s) v (a::w) []) =
      some (r.cfg (some (r.advance s a)) (some a) w []) := …
```

**theorem** `GoalPNP.FiniteReturnScan.Reader.stop` (proof elided · prova elidida)

```lean
private theorem stop (s : S) (v : Option Simbolo) :
    r.machine.step (r.cfg (some s) v [] []) =
      some (r.cfg none none [] (r.verdict s).toList) := …
```

**def** `GoalPNP.FiniteReturnScan.Reader.tick`

```lean
private def tick (c : Option r.machine.Cfg) := c.bind r.machine.step
```

**theorem** `GoalPNP.FiniteReturnScan.Reader.runWord` (proof elided · prova elidida)

```lean
private theorem runWord (s : S) (v : Option Simbolo) (w : List Simbolo) :
    r.tick^[w.length+1] (some (r.cfg (some s) v w [])) =
      some (r.cfg none none [] (r.verdict (w.foldl r.advance s)).toList) := …
```

**def** `GoalPNP.FiniteReturnScan.Reader.outputs`

```lean
def outputs (w : List Simbolo) :
    TM2OutputsInTime r.machine w (some (r.read w).toList) (w.length+1) := by
  have init : initList r.machine w = r.cfg (some r.start) none w [] := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  have halt : haltList r.machine (r.read w).toList = r.cfg none none [] (r.read w).toList := by
    apply (TM2.Cfg.mk.injEq ..).mpr
    refine ⟨rfl,rfl,funext ?_⟩; intro k; cases k <;> rfl
  refine ⟨⟨w.length+1,?_⟩,le_rfl⟩
  change r.tick^[w.length+1] (some (initList r.machine w)) =
    some (haltList r.machine (r.read w).toList)
  rw [init,r.runWord,halt,read]
```

**theorem** `GoalPNP.FiniteReturnScan.Reader.first_return` (proof elided · prova elidida)

```lean
theorem first_return (w : List Simbolo) (j : ℕ) :
    FirstReadEcho.echo r.machine w j =
      if j = w.length+1 then some (r.read w).toList else none := …
```

**def** `GoalPNP.FiniteReturnScan.Reader.onEncoding`

```lean
noncomputable def onEncoding {D : Type} (encode : D → List Simbolo) (f : D → Option A)
    (sound : ∀ x, r.read (encode x) = f x) :
    TM2ComputableInPolyTime encode Option.toList f where
  tm := r.machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.X + 1
  outputsFun := by
    intro x
    change TM2OutputsInTime r.machine ((encode x).map id) (some ((f x).toList.map id)) _
    simpa only [List.map_id, Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_one,
      sound x] using r.outputs (encode x)
```

### `TGLExt.FirstReadEcho` · v417 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FirstReadEcho.lean)

**def** `GoalPNP.FirstReadEcho.tick`

```lean
def tick (M : FinTM2) (q : Option M.Cfg) := q.bind M.step
```

**def** `GoalPNP.FirstReadEcho.trajectory`

> The actual mathlib trajectory, including the final configuration at its arrival time.

```lean
def trajectory (M : FinTM2) (w : List (M.Γ M.k₀)) (k : ℕ) :=
  (tick M)^[k] (some (initList M w))
```

**def** `GoalPNP.FirstReadEcho.echo`

> Inspect only the terminal label and physical output stack of the current configuration.

```lean
def echo (M : FinTM2) (w : List (M.Γ M.k₀)) (k : ℕ) : Option (List (M.Γ M.k₁)) :=
  (trajectory M w k).bind fun c => if c.l.isNone then some (c.stk M.k₁) else none
```

**theorem** `GoalPNP.FirstReadEcho.after_halt` (proof elided · prova elidida)

```lean
private theorem after_halt (M : FinTM2) {w : List (M.Γ M.k₀)} {q : M.Cfg} {a b : ℕ}
    (entry : trajectory M w a = some q) (halt : q.l = none) (later : a < b) :
    trajectory M w b = none := …
```

**theorem** `GoalPNP.FirstReadEcho.echo_at_only` (proof elided · prova elidida)

> Every run certified to halt cleanly has exactly one echo, at its own certified step count.

```lean
theorem echo_at_only (M : FinTM2) {w : List (M.Γ M.k₀)} {out : List (M.Γ M.k₁)}
    (run : TM2Outputs M w (some out)) (k : ℕ) :
    echo M w k = if k = run.steps then some out else none := …
```

**theorem** `GoalPNP.FirstReadEcho.first_within_bound` (proof elided · prova elidida)

> The result is already visible in the final transition of a time-bounded run.

```lean
theorem first_within_bound (M : FinTM2) {w : List (M.Γ M.k₀)} {out : List (M.Γ M.k₁)} {bound : ℕ}
    (run : TM2OutputsInTime M w (some out) bound) :
    ∃ k ≤ bound, trajectory M w k = some (haltList M out) ∧ echo M w k = some out ∧
      ∀ j < k, echo M w j = none := …
```

**theorem** `GoalPNP.FirstReadEcho.raw_first` (proof elided · prova elidida)

> The witness comes from the raw-input SAT machine and contains its clean final configuration.

```lean
theorem raw_first (p : FormulaCrua) :
    ∃ k > 0, trajectory RawTotalSAT.machine (codificaSoFormula p) k =
        some (haltList RawTotalSAT.machine (codificaSaida (decideSAT p))) ∧
      ∀ j, echo RawTotalSAT.machine (codificaSoFormula p) j =
        if j = k then some (codificaSaida (decideSAT p)) else none := …
```

**theorem** `GoalPNP.FirstReadEcho.modular_zero` (proof elided · prova elidida)

> A negative verdict gives a present, one-bit, false echo.

```lean
theorem modular_zero (p : FormulaCrua) (negative : decideSAT p = false) :
    ∃ k > 0, echo RawTotalSAT.machine (codificaSoFormula p) k = some [false] ∧
      ∀ j < k, echo RawTotalSAT.machine (codificaSoFormula p) j = none := …
```

**theorem** `GoalPNP.FirstReadEcho.observed_iff` (proof elided · prova elidida)

> Decode the observed bit in either direction using the injective output coding.

```lean
theorem observed_iff (p : FormulaCrua) (b : Bool) :
    (∃ j, echo RawTotalSAT.machine (codificaSoFormula p) j = some (codificaSaida b)) ↔ decideSAT p = b := …
```

**theorem** `GoalPNP.FirstReadEcho.zero_iff_first_read` (proof elided · prova elidida)

```lean
theorem zero_iff_first_read (p : FormulaCrua) :
    decideSAT p = false ↔ ∃ k, echo RawTotalSAT.machine (codificaSoFormula p) k = some [false] := …
```

### `TGLExt.FixedBudgetWitness` · v417 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FixedBudgetWitness.lean)

**def** `GoalPNP.FixedBudgetWitness.unpad`

> False padding precedes a true marker. The suffix after that marker is the original word.

```lean
def unpad : List Bool → List Bool
  | [] => []
  | true :: tail => tail
  | false :: tail => unpad tail
```

**theorem** `GoalPNP.FixedBudgetWitness.unpad_length` (proof elided · prova elidida)

```lean
theorem unpad_length (bits : List Bool) : (unpad bits).length ≤ bits.length - 1 := …
```

**theorem** `GoalPNP.FixedBudgetWitness.unpad_marked` (proof elided · prova elidida)

```lean
theorem unpad_marked (k : ℕ) (w : List Bool) :
    unpad (List.replicate k false ++ true :: w) = w := …
```

**def** `GoalPNP.FixedBudgetWitness.pad`

```lean
def pad (n : ℕ) (w : List Bool) := List.replicate (n - w.length) false ++ true :: w
```

**theorem** `GoalPNP.FixedBudgetWitness.pad_length` (proof elided · prova elidida)

```lean
theorem pad_length {n : ℕ} {w : List Bool} (h : w.length ≤ n) : (pad n w).length = n + 1 := …
```

**def** `GoalPNP.FixedBudgetWitness.choices`

```lean
def choices {n : ℕ} (w : List Bool) (h : w.length ≤ n) : Fin (n + 1) → Bool :=
  fun i => (pad n w).get (i.cast (pad_length h).symm)
```

**def** `GoalPNP.FixedBudgetWitness.witness`

```lean
def witness {n : ℕ} (v : Fin (n + 1) → Bool) : List Bool := unpad (List.ofFn v)
```

**theorem** `GoalPNP.FixedBudgetWitness.witness_length` (proof elided · prova elidida)

```lean
theorem witness_length {n : ℕ} (v : Fin (n + 1) → Bool) : (witness v).length ≤ n := …
```

**theorem** `GoalPNP.FixedBudgetWitness.pack_choices` (proof elided · prova elidida)

```lean
theorem pack_choices {n : ℕ} (w : List Bool) (h : w.length ≤ n) : List.ofFn (choices w h) = pad n w := …
```

**theorem** `GoalPNP.FixedBudgetWitness.witness_choices` (proof elided · prova elidida)

```lean
theorem witness_choices {n : ℕ} (w : List Bool) (h : w.length ≤ n) : witness (choices w h) = w := …
```

**def** `GoalPNP.FixedBudgetWitness.raw`

> The checker sees precisely its original input. The padding and delimiter live solely
> in the external Boolean choices and are never passed to the verifier.

```lean
def raw {Γ : Type} {n : ℕ} (input : List Γ) (sep : Γ) (bit : Bool → Γ)
    (v : Fin (n + 1) → Bool) := input ++ [sep] ++ (witness v).map bit
```

**theorem** `GoalPNP.FixedBudgetWitness.raw_choices` (proof elided · prova elidida)

```lean
theorem raw_choices {Γ : Type} {n : ℕ} (input : List Γ) (sep : Γ) (bit : Bool → Γ)
    (w : List Bool) (h : w.length ≤ n) :
    raw input sep bit (choices w h) = input ++ [sep] ++ w.map bit := …
```

**theorem** `GoalPNP.FixedBudgetWitness.fixed_width` (proof elided · prova elidida)

```lean
theorem fixed_width {Γ : Type} (D : TM2ComputableAux Γ Bool) (p q : Polynomial ℕ)
    (sep : Γ) (bit : Bool → Γ) (input : List Γ) :
    boundedLanguage D p q sep bit input ↔
      ∃ v : Fin (p.eval input.length + 1) → Bool,
        let word := …
```

**theorem** `GoalPNP.FixedBudgetWitness.common_time` (proof elided · prova elidida)

> All witnesses fit this common time horizon. The acceptance test in `fixed_width`
> still uses the precise, potentially smaller, budget for its particular raw input.

```lean
theorem common_time {Γ : Type} (p q : Polynomial ℕ) (sep : Γ) (bit : Bool → Γ)
    (input : List Γ) (v : Fin (p.eval input.length + 1) → Bool) :
    q.eval (raw input sep bit v).length ≤
      (q.comp (Polynomial.X + 1 + p)).eval input.length := …
```

**def** `GoalPNP.FixedBudgetWitness.machine`

> A single-stack TM2 pops each padding cell and the marker. Once the marker has
> been read, the witness is already on the output stack with its original order.

```lean
def machine : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ := fun _ => Bool
  Λ := Unit
  main := ()
  σ := Bool
  initialState := false
  m := fun _ => TM2.Stmt.pop () (fun _ x => x == some false)
    (.branch id (.load (fun _ => false) (.goto (fun _ => ()))) .halt)
```

**def** `GoalPNP.FixedBudgetWitness.cfg`

```lean
private def cfg (label : Option Unit) (w : List Bool) : machine.Cfg :=
  ⟨label, false, fun _ => w⟩
```

**def** `GoalPNP.FixedBudgetWitness.tick`

```lean
private def tick (c : Option machine.Cfg) := c.bind machine.step
```

**theorem** `GoalPNP.FixedBudgetWitness.step` (proof elided · prova elidida)

```lean
private theorem step (x : Bool) (w : List Bool) :
    tick (some (cfg (some ()) (x :: w))) = some (cfg (if x then none else some ()) w) := …
```

**theorem** `GoalPNP.FixedBudgetWitness.empty_step` (proof elided · prova elidida)

```lean
private theorem empty_step : tick (some (cfg (some ()) [])) = some (cfg none []) := …
```

**def** `GoalPNP.FixedBudgetWitness.steps`

> Number of outer TM2 instructions, including the empty-stack check on malformed all-zero input.

```lean
def steps : List Bool → ℕ
  | [] | true :: _ => 1
  | false :: tail => steps tail + 1
```

**theorem** `GoalPNP.FixedBudgetWitness.steps_le` (proof elided · prova elidida)

```lean
theorem steps_le (bits : List Bool) : steps bits ≤ bits.length + 1 := …
```

**theorem** `GoalPNP.FixedBudgetWitness.steps_marked` (proof elided · prova elidida)

```lean
theorem steps_marked (k : ℕ) (w : List Bool) : steps (List.replicate k false ++ true :: w) = k + 1 := …
```

**theorem** `GoalPNP.FixedBudgetWitness.exact_run` (proof elided · prova elidida)

```lean
private theorem exact_run (bits : List Bool) :
    tick^[steps bits] (some (cfg (some ()) bits)) = some (cfg none (unpad bits)) := …
```

**def** `GoalPNP.FixedBudgetWitness.outputs`

```lean
def outputs (bits : List Bool) :
    TM2OutputsInTime machine bits (some (unpad bits)) (bits.length + 1) := by
  refine ⟨⟨steps bits, ?_⟩, steps_le bits⟩
  change tick^[steps bits] (some (initList machine bits)) = some (haltList machine (unpad bits))
  exact exact_run bits
```

**def** `GoalPNP.FixedBudgetWitness.decoder`

```lean
noncomputable def decoder : TM2ComputableInPolyTime id id unpad where
  tm := machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.X + 1
  outputsFun := by
    intro bits
    change TM2OutputsInTime machine (bits.map id) (some ((unpad bits).map id)) _
    simpa using outputs bits
```

**theorem** `GoalPNP.FixedBudgetWitness.decoder_recovers` (proof elided · prova elidida)

```lean
theorem decoder_recovers {n : ℕ} (w : List Bool) (h : w.length ≤ n) :
    Nonempty (TM2OutputsInTime machine (List.ofFn (choices w h)) (some w) (n - w.length + 1)) := …
```

### `TGLExt.FixedUnitEquivalence` · v417 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FixedUnitEquivalence.lean)

**abbrev** `FixedUnitEquivalence.Config`

```lean
private abbrev Config := TM2.Cfg M.Γ (Option M.Λ) M.σ
```

**abbrev** `FixedUnitEquivalence.Code`

```lean
private abbrev Code := TM2.Stmt M.Γ (Option M.Λ) M.σ
```

**def** `FixedUnitEquivalence.liftLabels`

> The new entry has label `none`; all original labels are lifted by `some`.

```lean
private def liftLabels : M.Stmt → Code M
  | .push k f q => push k f (liftLabels q)
  | .peek k f q => peek k f (liftLabels q)
  | .pop k f q => pop k f (liftLabels q)
  | .load f q => load f (liftLabels q)
  | .branch f q r => branch f (liftLabels q) (liftLabels r)
  | .goto f => goto (fun v => some (f v))
  | .halt => halt
```

**def** `FixedUnitEquivalence.embed`

```lean
private def embed (q : M.Cfg) : Config M := ⟨q.l.map some, q.var, q.stk⟩
```

**theorem** `FixedUnitEquivalence.lift_aux` (proof elided · prova elidida)

```lean
private theorem lift_aux (q : M.Stmt) (v : M.σ) (s : ∀ k, List (M.Γ k)) :
    TM2.stepAux (liftLabels M q) v s = embed M (TM2.stepAux q v s) := …
```

**def** `FixedUnitEquivalence.prefixMachine`

> In one transition push v and then u on top of the input, then enter M.

```lean
def prefixMachine : FinTM2 where
  K := M.K
  kDecidableEq := M.kDecidableEq
  k₀ := M.k₀
  k₁ := M.k₁
  Γ := M.Γ
  σ := M.σ
  initialState := M.initialState
  Λ := Option M.Λ
  main := none
  m
    | none => push M.k₀ (fun _ => v) (push M.k₀ (fun _ => u) (goto fun _ => some M.main))
    | some l => liftLabels M (M.m l)
```

**abbrev** `FixedUnitEquivalence.advance`

```lean
private abbrev advance (q : Option (Config M)) := q.bind (prefixMachine M u v).step
```

**theorem** `FixedUnitEquivalence.embedded_step` (proof elided · prova elidida)

```lean
private theorem embedded_step (c : Option M.Cfg) :
    advance M u v (c.map (embed M)) = (c.bind M.step).map (embed M) := …
```

**theorem** `FixedUnitEquivalence.embedded_steps` (proof elided · prova elidida)

```lean
private theorem embedded_steps (n : ℕ) (c : Option M.Cfg) :
    (advance M u v)^[n] (c.map (embed M)) =
      (((fun o : Option M.Cfg => o.bind M.step)^[n]) c).map (embed M) := …
```

**theorem** `FixedUnitEquivalence.enters` (proof elided · prova elidida)

```lean
private theorem enters (w : List (M.Γ M.k₀)) :
    advance M u v (some (initList (prefixMachine M u v) w)) =
      some (embed M (initList M (u :: v :: w))) := …
```

**def** `FixedUnitEquivalence.prefixedOutputs`

```lean
def prefixedOutputs (w : List (M.Γ M.k₀)) (out : List (M.Γ M.k₁)) (t : ℕ)
    (h : TM2OutputsInTime M (u :: v :: w) (some out) t) :
    TM2OutputsInTime (prefixMachine M u v) w (some out) (t + 1) := by
  refine ⟨⟨h.steps + 1, ?_⟩, Nat.succ_le_succ h.steps_le_m⟩
  change (advance M u v)^[h.steps + 1] (some (initList (prefixMachine M u v) w)) =
      some (embed M (haltList M out))
  rw [Function.iterate_succ_apply, enters]
  have lift := embedded_steps M u v h.steps (some (initList M (u :: v :: w)))
  have run := h.evals_in_steps
  change ((fun o : Option M.Cfg => o.bind M.step)^[h.steps]) (some (initList M (u :: v :: w))) =
      some (haltList M out) at run
  rw [run] at lift
  exact lift
```

**def** `FixedUnitEquivalence.negativeFirst`

```lean
private def negativeFirst (p : FormulaCrua) : FormulaCrua := [(0, false)] :: p
```

**theorem** `FixedUnitEquivalence.encoded` (proof elided · prova elidida)

```lean
private theorem encoded (p : FormulaCrua) :
    codificaSoFormula (negativeFirst p) = Simbolo.litF :: .fimC :: codificaSoFormula p := …
```

**theorem** `FixedUnitEquivalence.sat_neg_front` (proof elided · prova elidida)

```lean
private theorem sat_neg_front (p : FormulaCrua) :
    SATcru (negativeFirst p) ↔ SATcru (p ++ veto [guardLit]) := …
```

**theorem** `FixedUnitEquivalence.bit` (proof elided · prova elidida)

```lean
private theorem bit (p : FormulaCrua) :
    decideSAT (negativeFirst p) = !(redundant p [guardLit]) := …
```

**def** `FixedUnitEquivalence.readerOfSAT`

> The promise of a satisfiable prefix is unnecessary for this direction.

```lean
noncomputable def readerOfSAT
    (D : TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) : FixedUnitReader where
  tm := prefixMachine D.tm (D.inputAlphabet.symm .litF) (D.inputAlphabet.symm .fimC)
  inputAlphabet := D.inputAlphabet
  outputAlphabet := D.outputAlphabet.trans Equiv.boolNot
  time := D.time.comp (Polynomial.X + 2) + 1
  outputs := by
    intro p _
    have h := D.outputsFun (negativeFirst p)
    rw [encoded, bit] at h
    let w := codificaSoFormula p
    have run := prefixedOutputs D.tm (D.inputAlphabet.symm .litF) (D.inputAlphabet.symm .fimC)
      (w.map D.inputAlphabet.symm) [D.outputAlphabet.symm (!(redundant p [guardLit]))] _ h
    refine ⟨run.toEvalsTo, run.steps_le_m.trans ?_⟩
    change D.time.eval ((codificaSoFormula p).length + 2) + 1 ≤ _
    simp [Polynomial.eval_comp]
```

**theorem** `FixedUnitEquivalence.frontier_iff_fixedUnitReader` (proof elided · prova elidida)

```lean
theorem frontier_iff_fixedUnitReader : AFronteira ↔ Nonempty FixedUnitReader := …
```

### `TGLExt.GuardedComposition` · v417 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedComposition.lean)

**def** `GuardedComposition.onlyStack`

```lean
private def onlyStack (k : M.K) (w : List (M.Γ k)) : ∀ j, List (M.Γ j) :=
  Function.update (fun _ => []) k w
```

**theorem** `GuardedComposition.atEntry` (proof elided · prova elidida)

```lean
private theorem atEntry (w : List (M.Γ M.k₀)) :
    (initList M w).stk = onlyStack M M.k₀ w := …
```

**theorem** `GuardedComposition.atExit` (proof elided · prova elidida)

```lean
private theorem atExit (w : List (M.Γ M.k₁)) :
    (haltList M w).stk = onlyStack M M.k₁ w := …
```

**def** `GuardedComposition.before`

```lean
private def before (restore : Bool) (raw scratch : List Simbolo) (out : List (M.Γ M.k₀)) :
    Config M :=
  ⟨some (.inl restore), (none, M.initialState), banks M raw scratch (onlyStack M M.k₀ out)⟩
```

**abbrev** `GuardedComposition.guardedMachine`

```lean
abbrev guardedMachine := wrapped M e.symm GuardedUnit.firstLetter GuardedUnit.extraLetter
```

**theorem** `GuardedComposition.takeRaw` (proof elided · prova elidida)

```lean
private theorem takeRaw (s : Simbolo) (w a : List Simbolo) :
    (guardedMachine M e).step (before M false (s::w) a []) =
      some (before M false w (s::a) []) := …
```

**theorem** `GuardedComposition.switchPhase` (proof elided · prova elidida)

```lean
private theorem switchPhase (a : List Simbolo) :
    (guardedMachine M e).step (before M false [] a []) = some (before M true [] a []) := …
```

**theorem** `GuardedComposition.writeImage` (proof elided · prova elidida)

```lean
private theorem writeImage (s : Simbolo) (a : List Simbolo) (out : List (M.Γ M.k₀)) :
    (guardedMachine M e).step (before M true [] (s :: a) out) =
      some (before M true [] a ((GuardedUnit.replacement s).map e.symm ++ out)) := …
```

**theorem** `GuardedComposition.enterSimulation` (proof elided · prova elidida)

```lean
private theorem enterSimulation (out : List (M.Γ M.k₀)) :
    (guardedMachine M e).step (before M true [] [] out) =
      some (embed M (initList M out)) := …
```

**abbrev** `GuardedComposition.advanceGuard`

```lean
private abbrev advanceGuard := advance M e.symm GuardedUnit.firstLetter GuardedUnit.extraLetter
```

**theorem** `GuardedComposition.advanceSome` (proof elided · prova elidida)

```lean
private theorem advanceSome (c : Config M) :
    advanceGuard M e (some c) = (guardedMachine M e).step c := …
```

**theorem** `GuardedComposition.drain` (proof elided · prova elidida)

```lean
private theorem drain (w a : List Simbolo) :
    (advanceGuard M e)^[w.length + 1] (some (before M false w a [])) =
      some (before M true [] (w.reverse ++ a) []) := …
```

**theorem** `GuardedComposition.restore` (proof elided · prova elidida)

```lean
private theorem restore (a : List Simbolo) (out : List (M.Γ M.k₀)) :
    (advanceGuard M e)^[a.length + 1] (some (before M true [] a out)) =
      some (embed M (initList M ((GuardedUnit.guardWord a.reverse).map e.symm ++ out))) := …
```

**theorem** `GuardedComposition.starts` (proof elided · prova elidida)

```lean
private theorem starts (w : List Simbolo) :
    initList (guardedMachine M e) w = before M false w [] [] := …
```

**theorem** `GuardedComposition.ends` (proof elided · prova elidida)

```lean
private theorem ends (out : List (M.Γ M.k₁)) :
    haltList (guardedMachine M e) out = embed M (haltList M out) := …
```

**def** `GuardedComposition.composedOutputs`

> Physical preprocessing followed by the supplied machine, including clean final stacks.

```lean
def composedOutputs (w : List Simbolo) (out : List (M.Γ M.k₁)) (t : ℕ)
    (h : TM2OutputsInTime M ((GuardedUnit.guardWord w).map e.symm) (some out) t) :
    TM2OutputsInTime (guardedMachine M e) w (some out) (2 * w.length + 2 + t) := …
```

### `TGLExt.GuardedCompositionCore` · v417 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedCompositionCore.lean)

**abbrev** `GuardedComposition.Cell`

```lean
abbrev Cell : Sum Bool M.K → Type
  | .inl _ => Simbolo
  | .inr k => M.Γ k
```

**abbrev** `GuardedComposition.Reg`

```lean
abbrev Reg := Option Simbolo × M.σ
```

**abbrev** `GuardedComposition.Label`

```lean
abbrev Label := Sum Bool M.Λ
```

**abbrev** `GuardedComposition.Code`

```lean
abbrev Code := TM2.Stmt (Cell M) (Label M) (Reg M)
```

**abbrev** `GuardedComposition.Config`

```lean
abbrev Config := TM2.Cfg (Cell M) (Label M) (Reg M)
```

**def** `GuardedComposition.liftCode`

```lean
def liftCode : M.Stmt → Code M
  | .push k f q => push (.inr k) (fun r => f r.2) (liftCode q)
  | .peek k f q => peek (.inr k) (fun r x => (r.1, f r.2 x)) (liftCode q)
  | .pop k f q => pop (.inr k) (fun r x => (r.1, f r.2 x)) (liftCode q)
  | .load f q => load (fun r => (r.1, f r.2)) (liftCode q)
  | .branch f a b => branch (fun r => f r.2) (liftCode a) (liftCode b)
  | .goto f => goto (fun r => .inr (f r.2))
  | .halt => halt
```

**def** `GuardedComposition.banks`

```lean
def banks (raw scratch : List Simbolo) (s : ∀ k, List (M.Γ k)) :
    ∀ k, List (Cell M k)
  | .inl false => raw
  | .inl true => scratch
  | .inr k => s k
```

**theorem** `GuardedComposition.banks_right` (proof elided · prova elidida)

```lean
theorem banks_right (a b : List Simbolo) (s : ∀ k, List (M.Γ k))
    (k : M.K) (v : List (M.Γ k)) :
    Function.update (banks M a b s) (.inr k) v =
      banks M a b (Function.update s k v) := …
```

**def** `GuardedComposition.embed`

```lean
def embed (c : M.Cfg) : Config M :=
  ⟨c.l.map Sum.inr, (none, c.var), banks M [] [] c.stk⟩
```

**theorem** `GuardedComposition.lift_aux` (proof elided · prova elidida)

```lean
theorem lift_aux (q : M.Stmt) (v : M.σ) (s : ∀ k, List (M.Γ k)) :
    TM2.stepAux (liftCode M q) (none, v) (banks M [] [] s) =
      embed M (TM2.stepAux q v s) := …
```

**def** `GuardedComposition.again`

```lean
def again (restore : Bool) : Code M :=
  load (fun r => (none, r.2)) (goto fun _ => .inl restore)
```

**def** `GuardedComposition.emitFirst`

```lean
def emitFirst : Code M :=
  push (.inr M.k₀) (fun r => readIn (first (r.1.getD .sep))) (again M true)
```

**def** `GuardedComposition.wrapped`

> The preprocessing stacks are disjoint from all stacks of the supplied machine.

```lean
def wrapped : FinTM2 where
  K := Sum Bool M.K
  k₀ := .inl false
  k₁ := .inr M.k₁
  Γ := Cell M
  Λ := Label M
  main := .inl false
  σ := Reg M
  initialState := (none, M.initialState)
  m
    | .inr l => liftCode M (M.m l)
    | .inl false => pop (.inl false) (fun r s => (s, r.2))
        (branch (fun r => r.1.isSome)
          (push (.inl true) (fun r => r.1.getD .sep) (again M false))
          (goto fun _ => .inl true))
    | .inl true => pop (.inl true) (fun r s => (s, r.2))
        (branch (fun r => r.1.isSome)
          (branch (fun r => (extra (r.1.getD .sep)).isSome)
            (push (.inr M.k₀) (fun r => readIn ((extra (r.1.getD .sep)).getD .sep))
              (emitFirst M readIn first))
            (emitFirst M readIn first))
          (goto fun _ => .inr M.main))
```

**abbrev** `GuardedComposition.advance`

```lean
abbrev advance (q : Option (Config M)) := q.bind (wrapped M readIn first extra).step
```

**theorem** `GuardedComposition.embedded_step` (proof elided · prova elidida)

```lean
theorem embedded_step (c : Option M.Cfg) :
    advance M readIn first extra (c.map (embed M)) = (c.bind M.step).map (embed M) := …
```

**theorem** `GuardedComposition.embedded_steps` (proof elided · prova elidida)

```lean
theorem embedded_steps (n : ℕ) (c : Option M.Cfg) :
    (advance M readIn first extra)^[n] (c.map (embed M)) =
      (((fun o : Option M.Cfg => o.bind M.step)^[n]) c).map (embed M) := …
```

### `TGLExt.GuardedPruningCost` · v417 · 30 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedPruningCost.lean)

**abbrev** `GuardedPruningCost.z`

```lean
private abbrev z : Nat × Bool := (0,true)
```

**abbrev** `GuardedPruningCost.forcingA`

```lean
private abbrev forcingA : Clause := [z,(1,true)]
```

**abbrev** `GuardedPruningCost.forcingB`

```lean
private abbrev forcingB : Clause := [z,(1,false)]
```

**def** `GuardedPruningCost.pairClause`

```lean
private def pairClause (k : Nat) : Clause := [(2*k+2,true),(2*k+3,true)]
```

**def** `GuardedPruningCost.stream`

> The fresh pairs have different literals and use disjoint variables.

```lean
def stream : Nat → FormulaCrua
  | 0 => [forcingA,forcingB]
  | k+1 => stream k ++ [pairClause k]
```

**def** `GuardedPruningCost.input`

```lean
def input (k : Nat) : FormulaCrua := stream k ++ [[z]]
```

**def** `GuardedPruningCost.stored`

```lean
private def stored : Nat → FormulaCrua
  | 0 => [forcingB,forcingA]
  | k+1 => pairClause k :: stored k
```

**theorem** `GuardedPruningCost.prune_append` (proof elided · prova elidida)

```lean
private theorem prune_append (p x y : FormulaCrua) :
    pruneFrom p (x ++ y) = pruneFrom (pruneFrom p x) y := …
```

**theorem** `GuardedPruningCost.previous_model` (proof elided · prova elidida)

```lean
private theorem previous_model (k : Nat) (a : Assignment)
    (ha : ∀ i < 2*k+2, a i = true) : models a (stored k) := …
```

**theorem** `GuardedPruningCost.keep_pair` (proof elided · prova elidida)

```lean
private theorem keep_pair (k : Nat) : redundant (stored k) (pairClause k) = false := …
```

**theorem** `GuardedPruningCost.prefix_kept` (proof elided · prova elidida)

```lean
theorem prefix_kept (k : Nat) : pruneFrom [] (stream k) = stored k := …
```

**theorem** `GuardedPruningCost.input_satisfiable` (proof elided · prova elidida)

> The expensive input itself has the constant all-true satisfying assignment.

```lean
theorem input_satisfiable (k : Nat) : SATcru (input k) := …
```

**theorem** `GuardedPruningCost.no_subsuming_unit` (proof elided · prova elidida)

```lean
private theorem no_subsuming_unit (k : Nat) :
    (stored k).any (fun d => d.all (fun l => [z].contains l)) = false := …
```

**def** `GuardedPruningCost.typed`

```lean
private def typed {n : Nat} (label : Nat → Fin n) (p : FormulaCrua) : CNF n :=
  p.map fun c => c.map fun l => (⟨label l.1,l.2⟩ : Literal n)
```

**theorem** `GuardedPruningCost.checks_pos` (proof elided · prova elidida)

```lean
private theorem checks_pos {n : Nat} (p : CNF n) (ms : List (Literal n)) :
    0 < (readMarked p ms).2 := …
```

**theorem** `GuardedPruningCost.geometric_search` (proof elided · prova elidida)

```lean
private theorem geometric_search {n : Nat} (label : Nat → Fin n) (k : Nat)
    (ms : List (Literal n)) (hm : ∀ l ∈ ms, l.pos = true) :
    (readMarked (typed label (stored k ++ veto [z])) ms).1 = false ∧
    2^k ≤ (readMarked (typed label (stored k ++ veto [z])) ms).2 := …
```

**def** `GuardedPruningCost.clauseChecks`

> Counts only consistency checks in the fallback actually selected by redundant.

```lean
def clauseChecks (p : FormulaCrua) (c : Clause) : Nat :=
  if p.any (fun d => d.all (fun l => c.contains l)) then 0
  else (readMarked (paraCNF (p ++ veto c)) []).2
```

**def** `GuardedPruningCost.pruningChecks`

```lean
def pruningChecks (p : FormulaCrua) : FormulaCrua → Nat
  | [] => 0
  | c :: cs => clauseChecks p c + pruningChecks (insertClause p c) cs
```

**theorem** `GuardedPruningCost.checks_append` (proof elided · prova elidida)

```lean
private theorem checks_append (p x y : FormulaCrua) :
    pruningChecks p (x ++ y) = pruningChecks p x + pruningChecks (pruneFrom p x) y := …
```

**def** `GuardedPruningCost.countedInsert`

> Instrument the existing fallback at the moment it is actually visited.

```lean
private def countedInsert (p : FormulaCrua) (c : Clause) : FormulaCrua × Nat :=
  if p.any (fun d => d.all (fun l => c.contains l)) then (p, 0) else
    let answer := readMarked (paraCNF (p ++ veto c)) []
    (if answer.1 then c :: p else p, answer.2)
```

**theorem** `GuardedPruningCost.countedInsert_spec` (proof elided · prova elidida)

```lean
private theorem countedInsert_spec (p : FormulaCrua) (c : Clause) :
    countedInsert p c = (insertClause p c, clauseChecks p c) := …
```

**def** `GuardedPruningCost.countedPrune`

```lean
private def countedPrune (p : FormulaCrua) : FormulaCrua → FormulaCrua × Nat
  | [] => (p, 0)
  | c :: cs =>
    let now := countedInsert p c
    let tail := countedPrune now.1 cs
    (tail.1, now.2 + tail.2)
```

**theorem** `GuardedPruningCost.countedPrune_spec` (proof elided · prova elidida)

```lean
private theorem countedPrune_spec (p input : FormulaCrua) :
    countedPrune p input = (pruneFrom p input, pruningChecks p input) := …
```

**def** `GuardedPruningCost.countedBit`

```lean
def countedBit (p : FormulaCrua) : Bool × Nat :=
  let q := countedPrune [] p
  let finalRead := readMarked (paraCNF q.1) []
  (finalRead.1, q.2 + finalRead.2)
```

**theorem** `GuardedPruningCost.countedBit_value` (proof elided · prova elidida)

```lean
theorem countedBit_value (p : FormulaCrua) : (countedBit p).1 = EncodedReturn.bit p := …
```

**theorem** `GuardedPruningCost.costly_insertion` (proof elided · prova elidida)

```lean
theorem costly_insertion (k : Nat) :
    2^k ≤ clauseChecks (pruneFrom [] (stream k)) [z] := …
```

**theorem** `GuardedPruningCost.composition_checks` (proof elided · prova elidida)

```lean
theorem composition_checks (k : Nat) : 2^k ≤ (countedBit (input k)).2 := …
```

**theorem** `GuardedPruningCost.pair_letters` (proof elided · prova elidida)

```lean
private theorem pair_letters (k : Nat) : (codificaClausula (pairClause k)).length = 4*k+8 := …
```

**theorem** `GuardedPruningCost.encoded_size` (proof elided · prova elidida)

```lean
theorem encoded_size (k : Nat) : (codificaSoFormula (input k)).length = 2*k^2+6*k+12 := …
```

**theorem** `GuardedPruningCost.no_polynomial_check_bound` (proof elided · prova elidida)

> No polynomial in encoded input length bounds the faithful consistency-check charge.

```lean
theorem no_polynomial_check_bound :
    ¬ ∃ p : Polynomial ℕ, ∀ f : FormulaCrua,
      (countedBit f).2 ≤ p.eval (codificaSoFormula f).length := …
```

### `TGLExt.GuardedReductionTM2` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedReductionTM2.lean)

**def** `GuardedUnit.guardOnTape`

> The same physical input/output alphabet is used before and after guarding.

```lean
noncomputable def guardOnTape :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSoFormula guarded where
  tm := machine firstLetter extraLetter
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := by
    intro p
    change Turing.TM2OutputsInTime (machine firstLetter extraLetter) ((codificaSoFormula p).map id)
      (some ((codificaSoFormula (guarded p)).map id)) _
    simp
    rw [← guard_encoded]
    exact outputs firstLetter extraLetter (codificaSoFormula p)
```

**theorem** `GuardedUnit.reduction_spec` (proof elided · prova elidida)

> The image satisfies the promise and the answer to the single fixed-unit
> redundancy question determines the original SAT bit.

```lean
theorem reduction_spec (p : FormulaCrua) :
    SATcru (guarded p) ∧
      (SATcru p ↔ redundant (guarded p) [guardLit] = false) := …
```

### `TGLExt.GuardedSATFromUnit` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedSATFromUnit.lean)

**structure** `GuardedComposition.FixedUnitReader`

> The only promise on inputs to the supplied decider is satisfiability of the prefix.

```lean
structure FixedUnitReader where
  tm : FinTM2
  inputAlphabet : tm.Γ tm.k₀ ≃ Simbolo
  outputAlphabet : tm.Γ tm.k₁ ≃ Bool
  time : Polynomial ℕ
  outputs (p : FormulaCrua) (hp : SATcru p) :
    TM2OutputsInTime tm ((codificaSoFormula p).map inputAlphabet.symm)
      (some [outputAlphabet.symm (redundant p [guardLit])]) (time.eval (codificaSoFormula p).length)
```

**theorem** `GuardedComposition.natPolyMono` (proof elided · prova elidida)

```lean
private theorem natPolyMono (p : Polynomial ℕ) : Monotone p.eval := …
```

**theorem** `GuardedComposition.forcedBit` (proof elided · prova elidida)

```lean
private theorem forcedBit (p : FormulaCrua) :
    (!(decideSAT p)) = redundant (guarded p) [guardLit] := …
```

**def** `GuardedComposition.decideWithUnit`

> A uniform polynomial-time promised unit reader yields a classical SAT machine.
> The polarity of the output bit is recorded in the fixed output-alphabet equivalence.

```lean
noncomputable def decideWithUnit (D : FixedUnitReader) :
    TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT where …
```

**theorem** `GuardedComposition.frontierOfFixedUnitReader` (proof elided · prova elidida)

```lean
theorem frontierOfFixedUnitReader (D : FixedUnitReader) : AFronteira := …
```

### `TGLExt.GuardedScale415` · v417 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedScale415.lean)

**def** `GoalPNP.GuardedScale415.guarded`

> The fresh selector at index zero disables every clause when true.

```lean
def guarded {n : ℕ} (φ : CNF n) : CNF (n+1) := φ.map (guardClause true)
```

**theorem** `GoalPNP.GuardedScale415.guarded_cost` (proof elided · prova elidida)

```lean
theorem guarded_cost {n : ℕ} (φ : CNF n) (b : Bool) (x : Fin n → Bool) :
    custoCNF (guarded φ) (Fin.cases b x) = if b then 0 else custoCNF φ x := …
```

**theorem** `GoalPNP.GuardedScale415.guarded_pair` (proof elided · prova elidida)

```lean
theorem guarded_pair {n : ℕ} (φ : CNF n) (x : Fin n → Bool) :
    pairAt (guarded φ) meioTom x = (meioTom ^ custoCNF φ x, 1) := …
```

**theorem** `GoalPNP.GuardedScale415.squared_scale` (proof elided · prova elidida)

```lean
theorem squared_scale {n : ℕ} (φ : CNF n) (x : Fin n → Bool) :
    (pack (pairAt (guarded φ) meioTom x)).1 ^ 2 = 1 + (meioTom ^ custoCNF φ x) ^ 2 := …
```

**theorem** `GoalPNP.GuardedScale415.meioTom_square` (proof elided · prova elidida)

```lean
theorem meioTom_square : meioTom ^ 2 = Real.exp (-1) := …
```

**theorem** `GoalPNP.GuardedScale415.meioTom_square_le_half` (proof elided · prova elidida)

```lean
theorem meioTom_square_le_half : meioTom ^ 2 ≤ (1:ℝ)/2 := …
```

**theorem** `GoalPNP.GuardedScale415.scale_threshold` (proof elided · prova elidida)

```lean
theorem scale_threshold {n : ℕ} (φ : CNF n) (x : Fin n → Bool) :
    (3:ℝ)/2 < (pack (pairAt (guarded φ) meioTom x)).1 ^ 2 ↔ custoCNF φ x = 0 := …
```

**theorem** `GoalPNP.GuardedScale415.scale_test_on_context` (proof elided · prova elidida)

> A Boolean test on a given context, using only literals and clauses on the input.

```lean
theorem scale_test_on_context {n : ℕ} (φ : CNF n) (x : Fin n → Bool) :
    (3:ℝ)/2 < (pack (pairAt (guarded φ) meioTom x)).1 ^ 2 ↔
      φ.all (fun C => satisfeita C x) = true := …
```

**theorem** `GoalPNP.GuardedScale415.sat_iff_scale` (proof elided · prova elidida)

> The threshold is independent of arity, formula size and assignment. The existential
> over contexts is exactly the remaining search required for SAT.

```lean
theorem sat_iff_scale {n : ℕ} (φ : CNF n) :
    SAT φ ↔ ∃ x : Fin n → Bool, (3:ℝ)/2 < (pack (pairAt (guarded φ) meioTom x)).1 ^ 2 := …
```

**theorem** `GoalPNP.GuardedScale415.estimate_on_context` (proof elided · prova elidida)

> A fixed absolute error suffices if the squared scale of this context is supplied.
> In a satisfying context it is 2. In every other context it is at most 3/2.

```lean
theorem estimate_on_context {n : ℕ} (φ : CNF n) (x : Fin n → Bool) {y : ℝ}
    (error : |y - (pack (pairAt (guarded φ) meioTom x)).1 ^ 2| < 1/4) :
    (7:ℝ)/4 < y ↔ custoCNF φ x = 0 := …
```

**theorem** `GoalPNP.GuardedScale415.raw_sat_iff_scale` (proof elided · prova elidida)

```lean
theorem raw_sat_iff_scale (p : FormulaCrua) :
    SATcru p ↔ ∃ x : Fin (nomesDaFita p) → Bool,
      (3:ℝ)/2 < (pack (pairAt (guarded (paraCNF p)) meioTom x)).1 ^ 2 := …
```

### `TGLExt.GuardedUnit` · v417 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/GuardedUnit.lean)

**abbrev** `GuardedUnit.guardLit`

```lean
abbrev guardLit : Nat × Bool := (0, true)
```

**def** `GuardedUnit.shift`

```lean
def shift (l : Nat × Bool) : Nat × Bool := (l.1 + 1, l.2)
```

**def** `GuardedUnit.guardClause`

```lean
def guardClause (c : Clause) : Clause := c.map shift ++ [guardLit]
```

**def** `GuardedUnit.guarded`

```lean
def guarded (p : FormulaCrua) : FormulaCrua := p.map guardClause
```

**theorem** `GuardedUnit.holds_guard` (proof elided · prova elidida)

```lean
theorem holds_guard (a : Assignment) (c : Clause) :
    holds a (guardClause c) ↔ holds (fun i => a (i+1)) c ∨ a 0 = true := …
```

**theorem** `GuardedUnit.models_guarded` (proof elided · prova elidida)

```lean
theorem models_guarded (a : Assignment) (p : FormulaCrua) :
    models a (guarded p) ↔ a 0 = true ∨ models (fun i => a (i+1)) p := …
```

**theorem** `GuardedUnit.guarded_sat` (proof elided · prova elidida)

> Every transformed prefix even has the same explicit all-true witness.

```lean
theorem guarded_sat (p : FormulaCrua) : SATcru (guarded p) := …
```

**theorem** `GuardedUnit.guarded_veto` (proof elided · prova elidida)

```lean
theorem guarded_veto (p : FormulaCrua) :
    SATcru (guarded p ++ veto [guardLit]) ↔ SATcru p := …
```

**theorem** `GuardedUnit.fixed_unit_decides` (proof elided · prova elidida)

> Exact redundancy of a fixed, nonempty unit on a satisfiable prefix.

```lean
theorem fixed_unit_decides (p : FormulaCrua) :
    redundant (guarded p) [guardLit] = false ↔ SATcru p := …
```

**def** `GuardedUnit.firstLetter`

> First and optional second output letter of the literal-length-two morphism.

```lean
def firstLetter : Simbolo → Simbolo
  | .fimC => .litT
  | s => s
```

**def** `GuardedUnit.extraLetter`

```lean
def extraLetter : Simbolo → Option Simbolo
  | .litT | .litF => some .tick
  | .fimC => some .fimC
  | _ => none
```

**def** `GuardedUnit.replacement`

```lean
def replacement (s : Simbolo) : List Simbolo := firstLetter s :: (extraLetter s).toList
```

**def** `GuardedUnit.guardWord`

```lean
def guardWord (s : List Simbolo) : List Simbolo := s.flatMap replacement
```

**theorem** `GuardedUnit.ticks` (proof elided · prova elidida)

```lean
private theorem ticks (k : Nat) :
    guardWord (List.replicate k .tick) = List.replicate k .tick := …
```

**theorem** `GuardedUnit.literal` (proof elided · prova elidida)

```lean
private theorem literal (l : Nat × Bool) :
    guardWord (codificaLiteral l) = codificaLiteral (shift l) := …
```

**theorem** `GuardedUnit.clause` (proof elided · prova elidida)

```lean
private theorem clause (c : Clause) :
    guardWord (codificaClausula c) = codificaClausula (guardClause c) := …
```

**theorem** `GuardedUnit.guard_encoded` (proof elided · prova elidida)

```lean
theorem guard_encoded (p : FormulaCrua) :
    guardWord (codificaSoFormula p) = codificaSoFormula (guarded p) := …
```

**theorem** `GuardedUnit.word_length` (proof elided · prova elidida)

```lean
theorem word_length (s : List Simbolo) : (guardWord s).length ≤ 2 * s.length := …
```

