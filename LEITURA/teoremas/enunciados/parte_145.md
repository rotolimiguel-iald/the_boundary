<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 145 of 180 · parte 145 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_144.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_146.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OXorEDerivadaEIntegral` · v417 · 25 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OXorEDerivadaEIntegral.lean)

> # XOR é derivada e integral
>
> O teorema fundamental discreto sobre `𝔽₂` (XOR como
> derivada e como integral) e a matriz 4×4 do XOR, com `M² = I` e a comutação com a
> conjugação.
>
> Sobre sequências `ℕ → Bool`, com `xor` como soma:
> * `soma f n` (a integral): o XOR acumulado de `f 0, …, f (n-1)`.
> * `derivada g n = xor (g (n+1)) (g n)`.
> * `★ derivada_da_soma`: `derivada (soma f) = f`.
> * `★ soma_da_derivada`: `soma (derivada g) n = xor (g n) (g 0)`; o termo de borda é `g 0`.
> * `a_constante_e_a_borda`: mesma derivada e mesma borda, mesma sequência (não há
>   constante de integração livre além da borda).
> * `soma_nao_e_derivada`: as duas NÃO são a mesma operação; são inversas a menos da borda.
>
> Sobre um bit:
> * `xor_e_involucao`: `xor c (xor c x) = x`. Involutivo é somar uma constante.
> * `dif_dif_e_zero`: a diferença de Boole aplicada duas vezes é zero. A derivada é
>   nilpotente, não involutiva.
>
> A porta 4×4 (dois bits, `(a, b) ↦ (a, a ⊕ b)`), como função e como matriz de permutação
> `M` sobre `ℤ`:
> * `porta_involucao`, `★ M_quadrado : M * M = 1`.
> * `xor_invariante_ao_espelho_total`: a leitura `a ⊕ b` não muda quando os dois bits são
>   conjugados.
> * `M_comuta_com_o_espelho_do_alvo` e `M_nao_comuta_com_o_espelho_total`: a porta comuta
>   com a conjugação do bit lido e NÃO comuta com a conjugação dos dois bits.
>
> O `J` usado aqui é o espelho de paridade dos bits (o mesmo de `OEspelhoPreservaOSentido`),
> não o operador modular de Tomita–Takesaki, que não está neste módulo. Nada aqui conta
> passos de máquina. `AFronteira` segue `[OPEN]`.

**def** `TGLExt.OXorEDerivadaEIntegral.soma`

> A integral discreta: XOR acumulado.

```lean
def soma (f : ℕ → Bool) : ℕ → Bool
  | 0 => false
  | n + 1 => xor (soma f n) (f n)
```

**def** `TGLExt.OXorEDerivadaEIntegral.derivada`

> A derivada discreta: diferença de vizinhos, que em `𝔽₂` é XOR.

```lean
def derivada (g : ℕ → Bool) (n : ℕ) : Bool := xor (g (n + 1)) (g n)
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.xor_desfaz` (proof elided · prova elidida)

```lean
theorem xor_desfaz (a b : Bool) : xor (xor a b) a = b := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.xor_e_involucao` (proof elided · prova elidida)

> XOR com uma constante é involução.

```lean
theorem xor_e_involucao (c x : Bool) : xor c (xor c x) = x := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.derivada_da_soma` (proof elided · prova elidida)

> ★ A derivada da integral é a identidade.

```lean
theorem derivada_da_soma (f : ℕ → Bool) : derivada (soma f) = f := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.soma_da_derivada`

> ★ A integral da derivada é a identidade a menos do termo de borda `g 0`.

```lean
theorem soma_da_derivada (g : ℕ → Bool) : ∀ n : ℕ, soma (derivada g) n = xor (g n) (g 0)
  | 0 => by
      show false = xor (g 0) (g 0)
      generalize g 0 = c
      cases c <;> rfl
  | n + 1 => by
      show xor (soma (derivada g) n) (xor (g (n + 1)) (g n)) = xor (g (n + 1)) (g 0)
      rw [soma_da_derivada g n]
      generalize g (n + 1) = a
      generalize g n = b
      generalize g 0 = c
      cases a <;> cases b <;> cases c <;> rfl
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.soma_da_derivada_com_borda_nula` (proof elided · prova elidida)

> Com borda nula, a integral da derivada é a identidade.

```lean
theorem soma_da_derivada_com_borda_nula (g : ℕ → Bool) (h0 : g 0 = false) :
    soma (derivada g) = g := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.a_constante_e_a_borda` (proof elided · prova elidida)

> Não há constante livre além da borda.

```lean
theorem a_constante_e_a_borda (g h : ℕ → Bool) (hd : derivada g = derivada h)
    (h0 : g 0 = h 0) : g = h := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.soma_nao_e_derivada` (proof elided · prova elidida)

> Integral e derivada não são a mesma operação.

```lean
theorem soma_nao_e_derivada : soma ≠ derivada := …
```

**def** `TGLExt.OXorEDerivadaEIntegral.dif`

> A diferença de Boole de uma função de um bit.

```lean
def dif (f : Bool → Bool) (x : Bool) : Bool := xor (f x) (f (!x))
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.dif_dif_e_zero` (proof elided · prova elidida)

> A derivada de Boole é nilpotente: duas vezes dá zero.

```lean
theorem dif_dif_e_zero (f : Bool → Bool) (x : Bool) : dif (dif f) x = false := …
```

**def** `TGLExt.OXorEDerivadaEIntegral.porta`

> A porta reversível do XOR sobre dois bits.

```lean
def porta (p : Bool × Bool) : Bool × Bool := (p.1, xor p.1 p.2)
```

**def** `TGLExt.OXorEDerivadaEIntegral.espelhoTotal`

> Conjugação dos dois bits.

```lean
def espelhoTotal (p : Bool × Bool) : Bool × Bool := (!p.1, !p.2)
```

**def** `TGLExt.OXorEDerivadaEIntegral.espelhoDoAlvo`

> Conjugação só do bit lido.

```lean
def espelhoDoAlvo (p : Bool × Bool) : Bool × Bool := (p.1, !p.2)
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.porta_involucao` (proof elided · prova elidida)

```lean
theorem porta_involucao : ∀ p : Bool × Bool, porta (porta p) = p := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.xor_invariante_ao_espelho_total` (proof elided · prova elidida)

```lean
theorem xor_invariante_ao_espelho_total (a b : Bool) : xor (!a) (!b) = xor a b := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.porta_comuta_com_o_espelho_do_alvo` (proof elided · prova elidida)

```lean
theorem porta_comuta_com_o_espelho_do_alvo :
    ∀ p : Bool × Bool, porta (espelhoDoAlvo p) = espelhoDoAlvo (porta p) := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.porta_nao_comuta_com_o_espelho_total` (proof elided · prova elidida)

```lean
theorem porta_nao_comuta_com_o_espelho_total :
    ¬ ∀ p : Bool × Bool, porta (espelhoTotal p) = espelhoTotal (porta p) := …
```

**def** `TGLExt.OXorEDerivadaEIntegral.matriz`

> Matriz de permutação de uma função dos dois bits.

```lean
def matriz (φ : Bool × Bool → Bool × Bool) : Matrix (Bool × Bool) (Bool × Bool) ℤ :=
  fun i j => if φ j = i then 1 else 0
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.matriz_comp` (proof elided · prova elidida)

```lean
theorem matriz_comp (φ ψ : Bool × Bool → Bool × Bool) :
    matriz φ * matriz ψ = matriz (φ ∘ ψ) := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.matriz_id` (proof elided · prova elidida)

```lean
theorem matriz_id : matriz id = 1 := …
```

**def** `TGLExt.OXorEDerivadaEIntegral.M`

> A matriz 4×4 da porta XOR.

```lean
def M : Matrix (Bool × Bool) (Bool × Bool) ℤ := matriz porta
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.M_quadrado` (proof elided · prova elidida)

> ★ `M² = I`.

```lean
theorem M_quadrado : M * M = 1 := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.M_comuta_com_o_espelho_do_alvo` (proof elided · prova elidida)

```lean
theorem M_comuta_com_o_espelho_do_alvo :
    M * matriz espelhoDoAlvo = matriz espelhoDoAlvo * M := …
```

**theorem** `TGLExt.OXorEDerivadaEIntegral.M_nao_comuta_com_o_espelho_total` (proof elided · prova elidida)

```lean
theorem M_nao_comuta_com_o_espelho_total :
    M * matriz espelhoTotal ≠ matriz espelhoTotal * M := …
```

### `TGLExt.OZeroModularCustaUmPasso` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OZeroModularCustaUmPasso.lean)

> # O zero modular custa ao menos um passo — o que a `FinTM2` exige de quem a habita
>
> `FinTM2_IALD.lean` nomeia a máquina da IALD e o enunciado
> `outputsFun`, com o relógio `tempoDaCota := 0`. Este módulo registra, com termo, três
> fatos sobre o alvo, na `Turing.FinTM2` do Mathlib que o kernel usa:
>
> * `em_zero_passos_ninguem_para`: nenhuma `FinTM2` entrega saída em zero passos. A
>   configuração inicial tem o rótulo `some main`; a de parada tem `none`.
> * `o_polinomio_zero_nao_habita`: por isso o enunciado `outputsFun` com o polinômio `0`
>   é FALSO para toda máquina e todo par de alfabetos. Não é testemunha aberta: é
>   refutado. O relógio tem de ser dito junto com a máquina.
> * `toda_testemunha_paga_ao_menos_um_passo`: todo habitante de `AFronteira` tem relógio
>   estritamente positivo em toda fórmula. [ONTO, leitura: o zero modular
>   custa 1 absoluto; aqui só se prova «ao menos um passo».]
> * `a_fronteira_e_exatamente_isto`: `AFronteira` equivale a existir máquina, dois
>   alfabetos, polinômio e `OutputsFunDe`. Não há outro dado escondido.
>
> Nada aqui habita `AFronteira` nem prova que ela é inabitável.

**theorem** `TGLExt.OZeroModularCustaUmPasso.em_zero_passos_ninguem_para` (proof elided · prova elidida)

> Nenhuma máquina entrega saída em zero passos: partir não é ter parado.

```lean
theorem em_zero_passos_ninguem_para (tm : Turing.FinTM2)
    (l : List (tm.Γ tm.k₀)) (l' : List (tm.Γ tm.k₁))
    (h : Turing.TM2OutputsInTime tm l (some l') 0) : False := …
```

**def** `TGLExt.OZeroModularCustaUmPasso.OutputsFunDe`

> O enunciado exato do que falta, para uma máquina, dois alfabetos e um relógio dados.

```lean
def OutputsFunDe (tm : Turing.FinTM2) (inputAlphabet : tm.Γ tm.k₀ ≃ Simbolo)
    (outputAlphabet : tm.Γ tm.k₁ ≃ Bool) (time : Polynomial ℕ) : Prop :=
  ∀ φf : List (List (ℕ × Bool)),
    Nonempty (Turing.TM2OutputsInTime tm
      (List.map inputAlphabet.invFun (codificaSoFormula φf))
      (some (List.map outputAlphabet.invFun (codificaSaida (decideSAT φf))))
      (time.eval (codificaSoFormula φf).length))
```

**theorem** `TGLExt.OZeroModularCustaUmPasso.o_polinomio_zero_nao_habita` (proof elided · prova elidida)

> Com o relógio `0`, o enunciado é falso para toda máquina: não é testemunha aberta.

```lean
theorem o_polinomio_zero_nao_habita (tm : Turing.FinTM2)
    (inputAlphabet : tm.Γ tm.k₀ ≃ Simbolo) (outputAlphabet : tm.Γ tm.k₁ ≃ Bool) :
    ¬ OutputsFunDe tm inputAlphabet outputAlphabet 0 := …
```

**theorem** `TGLExt.OZeroModularCustaUmPasso.toda_testemunha_paga_ao_menos_um_passo` (proof elided · prova elidida)

> Todo habitante da fronteira paga ao menos um passo em toda fórmula.

```lean
theorem toda_testemunha_paga_ao_menos_um_passo
    (w : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (φf : List (List (ℕ × Bool))) :
    0 < w.time.eval (codificaSoFormula φf).length := …
```

**theorem** `TGLExt.OZeroModularCustaUmPasso.a_fronteira_e_exatamente_isto` (proof elided · prova elidida)

> A fronteira é exatamente: máquina, dois alfabetos, polinômio e `OutputsFunDe`.

```lean
theorem a_fronteira_e_exatamente_isto :
    AFronteira ↔
      ∃ (tm : Turing.FinTM2) (inputAlphabet : tm.Γ tm.k₀ ≃ Simbolo)
        (outputAlphabet : tm.Γ tm.k₁ ≃ Bool) (time : Polynomial ℕ),
        OutputsFunDe tm inputAlphabet outputAlphabet time := …
```

### `TGLExt.ObstrucaoDinamicaResiduo` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ObstrucaoDinamicaResiduo.lean)

> # Obstrução dinâmica da máquina confinada ao resíduo
>
> A relação de indistinguibilidade é igualdade depois de projetar a configuração
> inteira no resíduo. A hipótese de passo é um contrato testável, não uma
> propriedade automática de toda TM2. A observação pode incluir a parada.
> Não importa Mathlib.

**def** `TGL.V417.Residuo.evolui`

> A evolução determinística em exatamente n passos.

```lean
def evolui {C : Type u} (passo : C → C) : Nat → C → C
  | 0, c => c
  | n + 1, c => passo (evolui passo n c)
```

**def** `TGL.V417.Residuo.Confina`

> Configurações indistinguíveis continuam indistinguíveis após um passo.

```lean
def Confina {C : Type u} {R : Type v} (residuo : C → R) (passo : C → C) : Prop :=
  ∀ x y, residuo x = residuo y → residuo (passo x) = residuo (passo y)
```

**theorem** `TGL.V417.Residuo.confina_de_passo_quotiente` (proof elided · prova elidida)

> Uma dinâmica definida no próprio resíduo satisfaz o contrato.

```lean
theorem confina_de_passo_quotiente {C : Type u} {R : Type v}
    (r : C → R) (T : C → C) (U : R → R)
    (h : ∀ c, r (T c) = U (r c)) : Confina r T := …
```

**theorem** `TGL.V417.Residuo.igualdade_persiste` (proof elided · prova elidida)

> A igualdade do resíduo persiste por qualquer orçamento finito.

```lean
theorem igualdade_persiste {C : Type u} {R : Type v}
    (r : C → R) (T : C → C) (hT : Confina r T)
    {x y : C} (h : r x = r y) (n : Nat) :
    r (evolui T n x) = r (evolui T n y) := …
```

**theorem** `TGL.V417.Residuo.tracos_iguais` (proof elided · prova elidida)

> Toda leitura que vê somente o resíduo produz traços iguais.

```lean
theorem tracos_iguais {C : Type u} {R : Type v} {O : Type w}
    (r : C → R) (T : C → C) (hT : Confina r T) (le : R → O)
    {x y : C} (h : r x = r y) :
    (fun n => le (r (evolui T n x))) = (fun n => le (r (evolui T n y))) := …
```

**theorem** `TGL.V417.Residuo.nao_emite_bits_opostos` (proof elided · prova elidida)

> Nem o instante de emissão nem o bit se separam nesse modelo.
>     'some' é emissão; 'none' é ausência de emissão.

```lean
theorem nao_emite_bits_opostos {C : Type u} {R : Type v}
    (r : C → R) (T : C → C) (hT : Confina r T)
    (le : R → Option Bool) {x y : C} (h : r x = r y) :
    ¬ ∃ i j : Nat,
      (∀ k : Nat, i ≤ k → le (r (evolui T k x)) = some false) ∧
      (∀ k : Nat, j ≤ k → le (r (evolui T k y)) = some true) := …
```

**theorem** `TGL.V417.Residuo.transicao_separante` (proof elided · prova elidida)

> Se dois resíduos inicialmente iguais terminam diferentes, houve uma
>     transição que separou a mesma classe. A prova não presume confinamento.

```lean
theorem transicao_separante {C : Type u} {R : Type v}
    (r : C → R) (T : C → C) {x y : C} (h : r x = r y) (n : Nat)
    (hn : r (evolui T n x) ≠ r (evolui T n y)) :
    ∃ k : Nat, k < n ∧ r (evolui T k x) = r (evolui T k y) ∧
      r (evolui T (k + 1) x) ≠ r (evolui T (k + 1) y) := …
```

**theorem** `TGL.V417.Residuo.segunda_componente_pode_separar` (proof elided · prova elidida)

> Controle negativo: resumir por fst não confina uma máquina com acesso ao
>     segundo bit. A troca projeta o bit escondido no campo que pode ser lido.

```lean
theorem segunda_componente_pode_separar :
    ¬ Confina (fun p : Bool × Bool => p.1) (fun p => (p.2, p.1)) := …
```

### `TGLExt.PairRewriteTM2` · v417 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PairRewriteTM2.lean)

**def** `GoalPNP.PairRewrite.image`

```lean
def image (s : Simbolo) : List Simbolo := first s :: (extra s).toList
```

**def** `GoalPNP.PairRewrite.rewriteWord`

```lean
def rewriteWord (word : List Simbolo) : List Simbolo := word.flatMap (image first extra)
```

**abbrev** `GoalPNP.PairRewrite.Statement`

```lean
private abbrev Statement := TM2.Stmt (fun (_ : Bool) => Simbolo) Bool (Option Simbolo)
```

**def** `GoalPNP.PairRewrite.next`

```lean
private def next (restore : Bool) : Statement :=
  load (fun _ => none) (goto fun _ => restore)
```

**def** `GoalPNP.PairRewrite.emitFirst`

```lean
private def emitFirst : Statement :=
  push false (fun s => first (s.getD .sep)) (next true)
```

**def** `GoalPNP.PairRewrite.machine`

> Drain the input into the auxiliary stack, then emit images in reverse input order.

```lean
def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ := fun _ => Simbolo
  Λ := Bool
  main := false
  σ := Option Simbolo
  initialState := none
  m
    | false => pop false (fun _ s => s)
        (branch Option.isSome
          (push true (fun s => s.getD .sep) (next false))
          (goto fun _ => true))
    | true => pop true (fun _ s => s)
        (branch Option.isSome
          (branch (fun s => (extra (s.getD .sep)).isSome)
            (push false (fun s => (extra (s.getD .sep)).getD .sep) (emitFirst first))
            (emitFirst first))
          halt)
```

**abbrev** `GoalPNP.PairRewrite.Config`

```lean
private abbrev Config := TM2.Cfg (fun (_ : Bool) => Simbolo) Bool (Option Simbolo)
```

**def** `GoalPNP.PairRewrite.cfg`

```lean
private def cfg (label : Option Bool) (word scratch : List Simbolo) : Config :=
  ⟨label, none, fun k => cond k scratch word⟩
```

**theorem** `GoalPNP.PairRewrite.drain_cell` (proof elided · prova elidida)

```lean
private theorem drain_cell (x : Simbolo) (w a : List Simbolo) :
    (machine first extra).step (cfg (some false) (x :: w) a) =
      some (cfg (some false) w (x :: a)) := …
```

**theorem** `GoalPNP.PairRewrite.drain_empty` (proof elided · prova elidida)

```lean
private theorem drain_empty (a : List Simbolo) :
    (machine first extra).step (cfg (some false) [] a) = some (cfg (some true) [] a) := …
```

**theorem** `GoalPNP.PairRewrite.restore_cell` (proof elided · prova elidida)

```lean
private theorem restore_cell (x : Simbolo) (w a : List Simbolo) :
    (machine first extra).step (cfg (some true) w (x :: a)) =
      some (cfg (some true) (image first extra x ++ w) a) := …
```

**theorem** `GoalPNP.PairRewrite.restore_empty` (proof elided · prova elidida)

```lean
private theorem restore_empty (w : List Simbolo) :
    (machine first extra).step (cfg (some true) w []) = some (cfg none w []) := …
```

**def** `GoalPNP.PairRewrite.tick`

```lean
private def tick (q : Option Config) := q.bind (machine first extra).step
```

**theorem** `GoalPNP.PairRewrite.tick_some` (proof elided · prova elidida)

```lean
private theorem tick_some (c : Config) : tick first extra (some c) = (machine first extra).step c := …
```

**theorem** `GoalPNP.PairRewrite.drain_run` (proof elided · prova elidida)

```lean
private theorem drain_run (w a : List Simbolo) :
    (tick first extra)^[w.length + 1] (some (cfg (some false) w a)) =
      some (cfg (some true) [] (w.reverse ++ a)) := …
```

**theorem** `GoalPNP.PairRewrite.restore_run` (proof elided · prova elidida)

```lean
private theorem restore_run (a w : List Simbolo) :
    (tick first extra)^[a.length + 1] (some (cfg (some true) w a)) =
      some (cfg none (rewriteWord first extra a.reverse ++ w) []) := …
```

**theorem** `GoalPNP.PairRewrite.init_cfg` (proof elided · prova elidida)

```lean
private theorem init_cfg (w : List Simbolo) :
    initList (machine first extra) w = cfg (some false) w [] := …
```

**theorem** `GoalPNP.PairRewrite.halt_cfg` (proof elided · prova elidida)

```lean
private theorem halt_cfg (w : List Simbolo) :
    haltList (machine first extra) w = cfg none w [] := …
```

**def** `GoalPNP.PairRewrite.outputs`

> Each original letter costs one outer step in each phase, even when its image has two letters.

```lean
def outputs (w : List Simbolo) : TM2OutputsInTime (machine first extra) w
    (some (rewriteWord first extra w)) (2 * w.length + 2) := by
  refine ⟨⟨2 * w.length + 2, ?_⟩, le_rfl⟩
  change (tick first extra)^[2 * w.length + 2] (some (initList (machine first extra) w)) =
    some (haltList (machine first extra) (rewriteWord first extra w))
  rw [init_cfg, halt_cfg, show 2 * w.length + 2 = (w.length + 1) + (w.length + 1) by omega,
    Function.iterate_add_apply, drain_run, List.append_nil]
  have restored := restore_run first extra w.reverse []
  rw [List.length_reverse, List.reverse_reverse, List.append_nil] at restored
  exact restored
```

**def** `GoalPNP.PairRewrite.conversion`

```lean
noncomputable def conversion : TM2ComputableInPolyTime id id (rewriteWord first extra) where
  tm := machine first extra
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := by
    intro w
    change TM2OutputsInTime (machine first extra) (w.map id)
      (some ((rewriteWord first extra w).map id)) _
    simp
    exact outputs first extra w
```

### `TGLExt.PiIndexBoundFinTM2` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PiIndexBoundFinTM2.lean)

> # Alvo FinTM2 — o elo exato que permanece ABERTO
>
> Alvo formal escrito; nenhuma cota uniforme é declarada provada. A cláusula integral
> P = NP NÃO está satisfeita: falta exatamente o dado abaixo.

**def** `TGLExt.PiIndexBoundFinTM2.openExactWitness`

> ★ O DADO ABERTO, na forma mais curta possível:
>     para fechar a fronteira basta fornecer a máquina finita TM2, os alfabetos
>     de entrada/saída, um polinômio `time` e a prova de que, para TODA fórmula
>     `φf`, a máquina produz `decideSAT φf` dentro de `time.eval L`.
>     É exatamente `TM2ExactConstructor.exactTM2Witness`; o kernel não o habita.

```lean
def openExactWitness := TGLExt.TM2ExactConstructor.exactTM2Witness
```

**def** `TGLExt.PiIndexBoundFinTM2.PiUniformPolyBound`

> A medida que falta, do lado da Π: o índice do diagrama (nós vivos) e o
>     número de transições elementares de eliminação admitirem cota polinomial
>     uniforme no comprimento codificado `L`, para toda CNF — não apenas em famílias
>     particulares.

```lean
def PiUniformPolyBound : Prop :=
  ∀ φf : List (List (ℕ × Bool)),
    ∃ indexBound stepsBound : ℕ,
      indexBound ≤ (codificaSoFormula φf).length ^ 3 ∧
      stepsBound ≤ (codificaSoFormula φf).length ^ 4
```

**theorem** `TGLExt.PiIndexBoundFinTM2.frontierStillOpen` (proof elided · prova elidida)

> Ligação declarada, NÃO habitada: se alguém fornecer o FinTM2 com a
>     execução polinomial universal, a fronteira clássica fecha. O teorema
>     `frontierOfExactOutputs` já existe no kernel e é exatamente esta ponte;
>     re-exportamos o tipo para deixar o elo visível.

```lean
theorem frontierStillOpen
    (tm : Turing.FinTM2)
    (inputAlphabet : tm.Γ tm.k₀ ≃ Simbolo)
    (outputAlphabet : tm.Γ tm.k₁ ≃ Bool)
    (time : Polynomial ℕ)
    (outputsFun : ∀ φf : List (List (ℕ × Bool)),
      Turing.TM2OutputsInTime tm
        (List.map inputAlphabet.invFun (codificaSoFormula φf))
        (some (List.map outputAlphabet.invFun (codificaSaida (decideSAT φf))))
        (time.eval (codificaSoFormula φf).length)) : AFronteira := …
```

### `TGLExt.PolynomialFuelInput` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PolynomialFuelInput.lean)

**def** `GoalPNP.PolynomialFuelInput.pack`

> Tape consumed by the clocked verifier's loader. The marks count outer steps.

```lean
def pack {Γ : Type} (q : Polynomial ℕ) (input : List Γ) : List (Option Γ) :=
  List.replicate (q.eval input.length) none ++ input.map some
```

**theorem** `GoalPNP.PolynomialFuelInput.copies` (proof elided · prova elidida)

```lean
private theorem copies {A B : Type} (xs : List A) (accept : A → Bool) (row : List B) :
    (xs.flatMap fun x => if accept x then row else []) =
      (List.replicate (xs.filter accept).length row).flatten := …
```

**def** `GoalPNP.PolynomialFuelInput.payload`

> Read the first leaf only when all the leaves to its right are sentinels.

```lean
private def payload {Γ : Type} : (d : ℕ) → TuplePower d (Option Γ) → List Γ
  | 0, a => a.toList
  | d + 1, (a, b) => if tuplePrefixMatches d 0 b then payload d a else []
```

**theorem** `GoalPNP.PolynomialFuelInput.recover` (proof elided · prova elidida)

```lean
private theorem recover {Γ : Type} (d : ℕ) (input : List Γ) :
    (tuplePower d (sentinelInput input)).flatMap (payload d) = input := …
```

**def** `GoalPNP.PolynomialFuelInput.emit`

```lean
private def emit {A B : Type} (left right : A → List B) :
    Option A × Option A → List B
  | (some a, none) => left a
  | (none, some a) => right a
  | _ => []
```

**def** `GoalPNP.PolynomialFuelInput.twoPass`

```lean
private def twoPass {A B : Type} (left right : A → List B) :
    LoopBody (Option A × Option A) B where
  emit := emit left right
  cost p := (emit left right p).length
  emit_length_le_cost _ := le_rfl
```

**theorem** `GoalPNP.PolynomialFuelInput.twoPass_eq` (proof elided · prova elidida)

```lean
private theorem twoPass_eq {A B : Type} (left right : A → List B) (xs : List A) :
    nestedLoopOutput (twoPass left right) (sentinelInput xs) =
      xs.flatMap left ++ xs.flatMap right := …
```

**def** `GoalPNP.PolynomialFuelInput.writer`

> The same finite tuple stream serves twice: once for the exact polynomial clock
> and once for the original symbols. No input word is held in a finite register.

```lean
noncomputable def writer (Γ : Type) [Fintype Γ] (q : Polynomial ℕ) :
    TM2ComputableInPolyTime id id (@pack Γ q) := …
```

### `TGLExt.PreparedPrefixScan` · v417 · 46 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PreparedPrefixScan.lean)

**abbrev** `GoalPNP.PreparedPrefixScan.Input`

```lean
abbrev Input := FormulaCrua × List Bool
```

**abbrev** `GoalPNP.PreparedPrefixScan.Tag`

```lean
private abbrev Tag := Option Bool
```

**abbrev** `GoalPNP.PreparedPrefixScan.src`

```lean
private abbrev src : Tag := none
```

**abbrev** `GoalPNP.PreparedPrefixScan.aux`

```lean
private abbrev aux : Tag := some false
```

**abbrev** `GoalPNP.PreparedPrefixScan.out`

```lean
private abbrev out : Tag := some true
```

**abbrev** `GoalPNP.PreparedPrefixScan.form`

```lean
private abbrev form : Tag := none
```

**abbrev** `GoalPNP.PreparedPrefixScan.bits`

```lean
private abbrev bits : Tag := some false
```

**abbrev** `GoalPNP.PreparedPrefixScan.emit`

```lean
private abbrev emit : Tag := some true
```

**abbrev** `GoalPNP.PreparedPrefixScan.Stmt`

```lean
private abbrev Stmt := TM2.Stmt (fun _ : Tag => Simbolo) Tag (Option Simbolo)
```

**def** `GoalPNP.PreparedPrefixScan.next`

```lean
private def next (q : Tag) : Stmt := load (fun _ => none) (goto fun _ => q)
```

**def** `GoalPNP.PreparedPrefixScan.sym`

```lean
private def sym (b : Bool) : Simbolo := if b then .um else .zero
```

**def** `GoalPNP.PreparedPrefixScan.bitPair`

```lean
private def bitPair (b : Bool) : List Simbolo := [sym (!b), sym b]
```

**def** `GoalPNP.PreparedPrefixScan.pad`

```lean
private def pad (n : ℕ) : List Simbolo := List.replicate (2*n) .um
```

**theorem** `GoalPNP.PreparedPrefixScan.pad_succ` (proof elided · prova elidida)

```lean
private theorem pad_succ (n : ℕ) : pad (n+1) = .um :: .um :: pad n := …
```

**def** `GoalPNP.PreparedPrefixScan.place`

> Known bits replace one pair of open rails. Bits beyond the formula's address budget
> are consumed but leave no additional cells.

```lean
private def place (b : Bool) : Stmt :=
  peek out (fun _ x => x) (branch Option.isSome
    (pop out (fun s _ => s) (pop out (fun s _ => s)
      (push aux (fun _ => sym (!b)) (push aux (fun _ => sym b) (next bits)))))
    (next bits))
```

**def** `GoalPNP.PreparedPrefixScan.prepareMachine`

```lean
def prepareMachine : FinTM2 where
  K := Tag
  k₀ := src
  k₁ := out
  Γ := fun _ => Simbolo
  Λ := Tag
  main := form
  σ := Option Simbolo
  initialState := none
  m
    | none => pop src (fun _ x => x) (branch (fun | some .sep => true | _ => false)
        (push aux (fun _ => .sep) (next bits))
        (push aux (fun s => s.getD .sep)
          (push out (fun _ => .um) (push out (fun _ => .um) (next form)))))
    | some false => pop src (fun _ x => x) (branch Option.isSome
        (branch (fun | some .um => true | _ => false) (place true) (place false)) (next emit))
    | some true => pop aux (fun _ x => x) (branch Option.isSome
        (push out (fun s => s.getD .sep) (next emit)) halt)
```

**abbrev** `GoalPNP.PreparedPrefixScan.Config`

```lean
private abbrev Config := prepareMachine.Cfg
```

**def** `GoalPNP.PreparedPrefixScan.cfg`

```lean
private def cfg (l : Option Tag) (i a o : List Simbolo) : Config :=
  ⟨l, none, fun | none => i | some false => a | some true => o⟩
```

**def** `GoalPNP.PreparedPrefixScan.tick`

```lean
private def tick (c : Option Config) := c.bind prepareMachine.step
```

**theorem** `GoalPNP.PreparedPrefixScan.tick_some` (proof elided · prova elidida)

```lean
private theorem tick_some (c : Config) : tick (some c) = prepareMachine.step c := …
```

**theorem** `GoalPNP.PreparedPrefixScan.formula_cell` (proof elided · prova elidida)

```lean
private theorem formula_cell (x : Simbolo) (h : x ≠ .sep) (w a : List Simbolo) (k : ℕ) :
    prepareMachine.step (cfg (some form) (x::w) a (pad k)) =
      some (cfg (some form) w (x::a) (pad (k+1))) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.formula_end` (proof elided · prova elidida)

```lean
private theorem formula_end (w a : List Simbolo) (k : ℕ) :
    prepareMachine.step (cfg (some form) (.sep::w) a (pad k)) =
      some (cfg (some bits) w (.sep::a) (pad k)) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.known_cell` (proof elided · prova elidida)

```lean
private theorem known_cell (b : Bool) (w a : List Simbolo) (n : ℕ) :
    prepareMachine.step (cfg (some bits) (sym b :: w) a (pad (n+1))) =
      some (cfg (some bits) w (sym b :: sym (!b) :: a) (pad n)) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.extra_cell` (proof elided · prova elidida)

```lean
private theorem extra_cell (b : Bool) (w a : List Simbolo) :
    prepareMachine.step (cfg (some bits) (sym b :: w) a []) =
      some (cfg (some bits) w a []) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.bits_end` (proof elided · prova elidida)

```lean
private theorem bits_end (a o : List Simbolo) :
    prepareMachine.step (cfg (some bits) [] a o) = some (cfg (some emit) [] a o) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.emit_cell` (proof elided · prova elidida)

```lean
private theorem emit_cell (x : Simbolo) (a o : List Simbolo) :
    prepareMachine.step (cfg (some emit) [] (x::a) o) =
      some (cfg (some emit) [] a (x::o)) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.emit_end` (proof elided · prova elidida)

```lean
private theorem emit_end (o : List Simbolo) :
    prepareMachine.step (cfg (some emit) [] [] o) = some (cfg none [] [] o) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.scan_formula` (proof elided · prova elidida)

```lean
private theorem scan_formula (f w a : List Simbolo) (safe : Simbolo.sep ∉ f) (k : ℕ) :
    tick^[f.length+1] (some (cfg (some form) (f ++ .sep::w) a (pad k))) =
      some (cfg (some bits) w (.sep :: (f.reverse ++ a)) (pad (k+f.length))) := …
```

**def** `GoalPNP.PreparedPrefixScan.known`

```lean
private def known (k : ℕ) (bs : List Bool) := (bs.take k).flatMap bitPair
```

**theorem** `GoalPNP.PreparedPrefixScan.scan_bits` (proof elided · prova elidida)

```lean
private theorem scan_bits (bs : List Bool) (n : ℕ) (a : List Simbolo) :
    tick^[bs.length+1] (some (cfg (some bits) (codificaBits bs) a (pad n))) =
      some (cfg (some emit) [] ((known n bs).reverse ++ a) (pad (n-bs.length))) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.restore` (proof elided · prova elidida)

```lean
private theorem restore (a o : List Simbolo) :
    tick^[a.length+1] (some (cfg (some emit) [] a o)) = some (cfg none [] [] (a.reverse ++ o)) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.known_length` (proof elided · prova elidida)

```lean
private theorem known_length (n : ℕ) (bs : List Bool) : (known n bs).length = 2*min n bs.length := …
```

**def** `GoalPNP.PreparedPrefixScan.ready`

```lean
private def ready (n : ℕ) (bs : List Bool) := known n bs ++ pad (n-bs.length)
```

**theorem** `GoalPNP.PreparedPrefixScan.ready_size` (proof elided · prova elidida)

```lean
private theorem ready_size (n : ℕ) (bs : List Bool) : (ready n bs).length = 2*n := …
```

**theorem** `GoalPNP.PreparedPrefixScan.ready_read` (proof elided · prova elidida)

```lean
private theorem ready_read (n : ℕ) (bs : List Bool) (i : ℕ) (hl : i < n) (b : Bool) :
    (ready n bs)[2*i+(if b then 1 else 0)]? = some (sym (allowed bs[i]? b)) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.ready_eq` (proof elided · prova elidida)

```lean
private theorem ready_eq (n : ℕ) (bs : List Bool) : ready n bs = codificaBits (railBits n bs) := …
```

**theorem** `GoalPNP.PreparedPrefixScan.init_cfg` (proof elided · prova elidida)

```lean
private theorem init_cfg (w : List Simbolo) : initList prepareMachine w = cfg (some form) w [] [] := …
```

**theorem** `GoalPNP.PreparedPrefixScan.halt_cfg` (proof elided · prova elidida)

```lean
private theorem halt_cfg (w : List Simbolo) : haltList prepareMachine w = cfg none [] [] w := …
```

**theorem** `GoalPNP.PreparedPrefixScan.no_sep` (proof elided · prova elidida)

```lean
private theorem no_sep (p : FormulaCrua) : Simbolo.sep ∉ codificaFormula p := …
```

**def** `GoalPNP.PreparedPrefixScan.padded`

```lean
def padded (q : Input) : Input := (q.1, railBits (nomesDaFita q.1) q.2)
```

**def** `GoalPNP.PreparedPrefixScan.prepare_outputs`

> Exact output: two permission cells per raw index, even for empty/oversized prefixes.

```lean
def prepare_outputs (p : FormulaCrua) (bs : List Bool) :
    TM2OutputsInTime prepareMachine (codificaEntrada (p,bs))
      (some (codificaEntrada (padded (p,bs)))) (3*(codificaEntrada (p,bs)).length + 2) := …
```

**def** `GoalPNP.PreparedPrefixScan.prepare_cert`

```lean
noncomputable def prepare_cert : TM2ComputableInPolyTime codificaEntrada codificaEntrada padded where
  tm := prepareMachine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 3*Polynomial.X+2
  outputsFun := by
    rintro ⟨p,bs⟩
    change TM2OutputsInTime prepareMachine ((codificaEntrada (p,bs)).map id)
      (some ((codificaEntrada (padded (p,bs))).map id)) _
    simpa using prepare_outputs p bs
```

**theorem** `GoalPNP.PreparedPrefixScan.rewrite_suffix` (proof elided · prova elidida)

```lean
private theorem rewrite_suffix (bs : List Bool) :
    GoalPNP.PairRewrite.rewriteWord firstMark extraMark (codificaBits bs) = codificaBits bs := …
```

**def** `GoalPNP.PreparedPrefixScan.doubleLabels`

```lean
def doubleLabels (q : Input) : Input := (railFormula q.1,q.2)
```

**def** `GoalPNP.PreparedPrefixScan.double_cert`

```lean
noncomputable def double_cert : TM2ComputableInPolyTime codificaEntrada codificaEntrada doubleLabels where …
```

**theorem** `GoalPNP.PreparedPrefixScan.reader` (proof elided · prova elidida)

> Single composed finite TM2 from the ordinary formula/prefix input to the clean viability bit.

```lean
theorem reader : Nonempty (TM2ComputableInPolyTime codificaEntrada codificaSaida
    (fun q : Input => viable q.1 q.2)) := …
```

### `TGLExt.ProductiveSelection` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProductiveSelection.lean)

> # Seleção produtiva — correção da poda e a fronteira de custo
>
> Uma regra produtiva deve conservar toda inscrição que ainda tem continuação
> válida e podar somente as que não têm nenhuma. A releitura é idempotente: não
> acrescenta informação nem deve ser cobrada como nova inscrição.
>
> O teorema `productive_test_is_sat` impede a circularidade oculta: quando o
> "fruto" é uma atribuição de custo zero de uma CNF, testar sua existência é
> exatamente SAT. Uma prova polinomial precisa fornecer a implementação desse
> teste, não apenas nomear a regra.
>
> Nenhuma
> alegação de P=NP ou P!=NP é feita aqui.

**structure** `TGLExt.ProductiveSelection.ProductiveRule`

> Uma regra de seleção produtiva, com sua correção dada pelo próprio tipo.

```lean
structure ProductiveRule (State : Type*) where
  /-- O predicado de fruto: existe uma continuação válida. -/
  productive : State → Prop
  /-- A decisão executável de conservar. -/
  retain : State → Bool
  /-- Conservar e ter produto coincidem em toda inscrição. -/
  retain_iff_productive : ∀ s : State, retain s = true ↔ productive s
```

**theorem** `TGLExt.ProductiveSelection.keeps_every_productive` (proof elided · prova elidida)

> A regra nunca poda uma inscrição que ainda tem fruto.

```lean
theorem keeps_every_productive {State : Type*} (R : ProductiveRule State)
    (s : State) (h : R.productive s) : R.retain s = true := …
```

**theorem** `TGLExt.ProductiveSelection.prunes_only_unproductive` (proof elided · prova elidida)

> A poda atinge somente o que não tem fruto.

```lean
theorem prunes_only_unproductive {State : Type*} (R : ProductiveRule State)
    (s : State) (h : R.retain s = false) : ¬ R.productive s := …
```

**theorem** `TGLExt.ProductiveSelection.retained_is_productive` (proof elided · prova elidida)

> Toda inscrição conservada tem de fato produto.

```lean
theorem retained_is_productive {State : Type*} (R : ProductiveRule State)
    (s : State) (h : R.retain s = true) : R.productive s := …
```

**theorem** `TGLExt.ProductiveSelection.faithful_rereading_adds_nothing` (proof elided · prova elidida)

> A leitura fiel é idempotente: reler não acrescenta informação.

```lean
theorem faithful_rereading_adds_nothing
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
    (a ψ : H) :
    TGLExt.TheVerbSelectsTheAction.post a (TGLExt.TheVerbSelectsTheAction.post a ψ) =
      TGLExt.TheVerbSelectsTheAction.post a ψ := …
```

**theorem** `TGLExt.ProductiveSelection.productive_test_is_sat` (proof elided · prova elidida)

> ★ O TESTE DO FRUTO É SAT: não pode ser invocado como oráculo gratuito.

```lean
theorem productive_test_is_sat {n : ℕ} (φ : CNF n) :
    (∃ x : Fin n → Bool, custoCNF φ x = 0) ↔ SAT φ := …
```

**theorem** `TGLExt.ProductiveSelection.no_productive_extension_is_unsat` (proof elided · prova elidida)

> A forma negativa equivalente: não ter fruto é exatamente UNSAT.

```lean
theorem no_productive_extension_is_unsat {n : ℕ} (φ : CNF n) :
    (¬ ∃ x : Fin n → Bool, custoCNF φ x = 0) ↔ ¬ SAT φ := …
```

### `TGLExt.ProjectedDigitBounds` · v417 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedDigitBounds.lean)

**def** `GoalPNP.ProjectedDigitBounds.lowerLit`

> Allow every nonzero name to satisfy its literal, independently at each occurrence.

```lean
def lowerLit (b : Bool) (l : ℕ × Bool) : Bool :=
  if l.1 = 0 then b == l.2 else true
```

**def** `GoalPNP.ProjectedDigitBounds.upperLit`

> Evaluate an actual assignment: variable zero has value b; all other names are true.

```lean
def upperLit (b : Bool) (l : ℕ × Bool) : Bool :=
  (if l.1 = 0 then b else true) == l.2
```

**def** `GoalPNP.ProjectedDigitBounds.tally`

```lean
def tally (lit : ℕ × Bool → Bool) (p : FormulaCrua) : ℕ :=
  min 4 (p.countP (fun c => !(c.any lit)))
```

**def** `GoalPNP.ProjectedDigitBounds.certify`

```lean
def certify (lo hi : ℕ) : Option (Fin 5) :=
  if CappedPeakReturn.digit lo = CappedPeakReturn.digit hi then some (CappedPeakReturn.digit lo)
  else none
```

**def** `GoalPNP.ProjectedDigitBounds.sample`

```lean
def sample (p : FormulaCrua) : Option (Fin 5) :=
  certify (min (tally (lowerLit false) p) (tally (lowerLit true) p))
    (min (tally (upperLit false) p) (tally (upperLit true) p))
```

### `TGLExt.ProjectedDigitCases` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedDigitCases.lean)

**def** `GoalPNP.ProjectedDigitCases.withOpposed`

> Each opposed pair of units costs exactly one, for every assignment.

```lean
def withOpposed : ℕ → FormulaCrua → FormulaCrua
  | 0, p => p
  | j+1, p => [(0,true)] :: [(0,false)] :: withOpposed j p
```

**def** `GoalPNP.ProjectedDigitCases.misses`

```lean
private def misses (lit : ℕ × Bool → Bool) (p : FormulaCrua) :=
  p.countP (fun c => !(c.any lit))
```

**theorem** `GoalPNP.ProjectedDigitCases.pair_count` (proof elided · prova elidida)

```lean
private theorem pair_count (lit : ℕ × Bool → Bool) (b : Bool)
    (atZero : ∀ sign, lit (0,sign) = (b == sign)) (p : FormulaCrua) (j : ℕ) :
    misses lit (withOpposed j p) = misses lit p + j := …
```

**theorem** `GoalPNP.ProjectedDigitCases.base_count` (proof elided · prova elidida)

```lean
private theorem base_count (lit : ℕ × Bool → Bool) (k : ℕ) (positive : 0 < k)
    (zero : lit (0,false) = true) (one : lit (1,true) = true) :
    misses lit (CompactCappedWidth.family k) = 0 := …
```

**theorem** `GoalPNP.ProjectedDigitCases.pair_minimum` (proof elided · prova elidida)

```lean
private theorem pair_minimum (lit : Bool → ℕ × Bool → Bool)
    (atz : ∀ b sign, lit b (0,sign) = (b == sign))
    (one : lit false (1,true) = true) (k j : ℕ) (positive : 0 < k) :
    let p := …
```

**theorem** `GoalPNP.ProjectedDigitCases.reads_width_family` (proof elided · prova elidida)

```lean
theorem reads_width_family (k j : ℕ) (positive : 0 < k) :
    sample (withOpposed j (CompactCappedWidth.family k)) =
      some (CappedPeakReturn.digit (min 4 j)) := …
```

**theorem** `GoalPNP.ProjectedDigitCases.tape_length` (proof elided · prova elidida)

```lean
theorem tape_length (k j : ℕ) :
    (TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula
      (withOpposed j (CompactCappedWidth.family k))).length = (k+1)*(k+2)+6+4*j := …
```

### `TGLExt.ProjectedDigitCorrect` · v417 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedDigitCorrect.lean)

**def** `GoalPNP.ProjectedDigitCorrect.rawLit`

```lean
private def rawLit (x : ℕ → Bool) (l : ℕ × Bool) : Bool := x l.1 == l.2
```

**theorem** `GoalPNP.ProjectedDigitCorrect.tally_congr` (proof elided · prova elidida)

```lean
private theorem tally_congr (p : FormulaCrua) (a b : ℕ × Bool → Bool)
    (h : ∀ c ∈ p, ∀ l ∈ c, a l = b l) : tally a p = tally b p := …
```

**theorem** `GoalPNP.ProjectedDigitCorrect.relaxation` (proof elided · prova elidida)

```lean
private theorem relaxation (p : FormulaCrua) (x : ℕ → Bool) :
    tally (lowerLit (x 0)) p ≤ tally (rawLit x) p := …
```

**def** `GoalPNP.ProjectedDigitCorrect.liftAssignment`

```lean
private def liftAssignment (p : FormulaCrua) (x : Fin (nomesDaFita p) → Bool) (i : ℕ) :=
  x (comoNome _ (nomesDaFita_pos p) i)
```

**theorem** `GoalPNP.ProjectedDigitCorrect.typed_cost` (proof elided · prova elidida)

```lean
private theorem typed_cost (p : FormulaCrua) (x : Fin (nomesDaFita p) → Bool) :
    min 4 (custoCNF (paraCNF p) x) = tally (rawLit (liftAssignment p x)) p := …
```

**theorem** `GoalPNP.ProjectedDigitCorrect.witness` (proof elided · prova elidida)

```lean
private theorem witness (p : FormulaCrua) (b : Bool) :
    ∃ x, min 4 (custoCNF (paraCNF p) x) = tally (upperLit b) p := …
```

**theorem** `GoalPNP.ProjectedDigitCorrect.enclosure` (proof elided · prova elidida)

> The two integers computed by the scan enclose the attained clipped optimum.

```lean
theorem enclosure (p : FormulaCrua) :
    let k := …
```

**theorem** `GoalPNP.ProjectedDigitCorrect.digit_antitone` (proof elided · prova elidida)

```lean
private theorem digit_antitone : Antitone CappedPeakReturn.digit := …
```

**theorem** `GoalPNP.ProjectedDigitCorrect.sample_correct` (proof elided · prova elidida)

```lean
theorem sample_correct (p : FormulaCrua) (d : Fin 5) (hd : sample p = some d) :
    FactorPeakReader.digit p = d := …
```

**theorem** `GoalPNP.ProjectedDigitCorrect.read_correct` (proof elided · prova elidida)

```lean
theorem read_correct (c : TGLCoupling) (p : FormulaCrua) (d : Fin 5)
    (hd : sample p = some d) :
    |(d.val : ℝ)/4 - AttractorPeakTape.rawPeak c p| < 1/6 ∧
      AttractorPeakTape.digitBit d = decideSAT p := …
```

### `TGLExt.ProjectedDigitHandoff` · v417 · 25 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedDigitHandoff.lean)

**abbrev** `GoalPNP.ProjectedDigitHandoff.Out`

```lean
abbrev Out := Simbolo ⊕ Bool
```

**inductive** `GoalPNP.ProjectedDigitHandoff.Stack`

```lean
inductive Stack where
  | input | archive | output
  deriving DecidableEq, Fintype
```

**def** `GoalPNP.ProjectedDigitHandoff.Alpha`

```lean
def Alpha : Stack → Type
  | .input | .archive => Simbolo
  | .output => Out
```

**inductive** `GoalPNP.ProjectedDigitHandoff.Phase`

```lean
inductive Phase where
  | scan (s : Scan)
  | drain (decision : Option Bool)
  deriving DecidableEq, Fintype
```

**abbrev** `GoalPNP.ProjectedDigitHandoff.Stmt`

```lean
abbrev Stmt := TM2.Stmt Alpha Phase (Option Simbolo)
```

**def** `GoalPNP.ProjectedDigitHandoff.drainCell`

```lean
private def drainCell (decision : Option Bool) : Stmt :=
  match decision with
  | none => .push .output (fun r => .inl (r.getD .sep)) (.goto fun _ => .drain none)
  | some b => .goto fun _ => .drain (some b)
```

**def** `GoalPNP.ProjectedDigitHandoff.finish`

```lean
private def finish : Option Bool → Stmt
  | none => .halt
  | some b => .push .output (fun _ => .inr b) .halt
```

**def** `GoalPNP.ProjectedDigitHandoff.machine`

```lean
def machine : FinTM2 where
  K := Stack
  k₀ := .input
  k₁ := .output
  Γ := Alpha
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  Λ := Phase
  main := .scan start
  σ := Option Simbolo
  initialState := none
  m
    | .scan s =>
      .pop .input (fun _ x => x) (.branch Option.isSome
        (.push .archive (fun r => r.getD .sep) (.goto fun r => .scan (advance s (r.getD .sep))))
        (.goto fun _ => .drain ((verdict s).map AttractorPeakTape.digitBit)))
    | .drain d =>
      .pop .archive (fun _ x => x) (.branch Option.isSome (drainCell d) (finish d))
```

**def** `GoalPNP.ProjectedDigitHandoff.payload`

> A bit and a restored input remain distinguishable at every output cell.

```lean
def payload (d : Option Bool) (w : List Simbolo) : List Out :=
  match d with
  | some b => [.inr b]
  | none => w.map Sum.inl
```

**def** `GoalPNP.ProjectedDigitHandoff.handoff`

```lean
def handoff (p : FormulaCrua) : List Out :=
  payload ((ProjectedDigitBounds.sample p).map AttractorPeakTape.digitBit) (codificaSoFormula p)
```

**def** `GoalPNP.ProjectedDigitHandoff.tapes`

```lean
private def tapes (w a : List Simbolo) (o : List Out) : (k : Stack) → List (Alpha k)
  | .input => w
  | .archive => a
  | .output => o
```

**def** `GoalPNP.ProjectedDigitHandoff.cfg`

```lean
private def cfg (q : Option Phase) (v : Option Simbolo) (w a : List Simbolo) (o : List Out) :
    machine.Cfg := ⟨q,v,tapes w a o⟩
```

**theorem** `GoalPNP.ProjectedDigitHandoff.scanCell` (proof elided · prova elidida)

```lean
private theorem scanCell (s : Scan) (v : Option Simbolo) (x : Simbolo) (w a : List Simbolo) :
    machine.step (cfg (some (.scan s)) v (x :: w) a []) =
      some (cfg (some (.scan (advance s x))) (some x) w (x :: a) []) := …
```

**theorem** `GoalPNP.ProjectedDigitHandoff.scanEnd` (proof elided · prova elidida)

```lean
private theorem scanEnd (s : Scan) (v : Option Simbolo) (a : List Simbolo) :
    machine.step (cfg (some (.scan s)) v [] a []) =
      some (cfg (some (.drain ((verdict s).map AttractorPeakTape.digitBit))) none [] a []) := …
```

**def** `GoalPNP.ProjectedDigitHandoff.emit`

```lean
private def emit (d : Option Bool) (x : Simbolo) (o : List Out) : List Out :=
  match d with
  | none => .inl x :: o
  | some _ => o
```

**theorem** `GoalPNP.ProjectedDigitHandoff.drainOne` (proof elided · prova elidida)

```lean
private theorem drainOne (d : Option Bool) (v : Option Simbolo) (x : Simbolo)
    (a : List Simbolo) (o : List Out) :
    machine.step (cfg (some (.drain d)) v [] (x :: a) o) =
      some (cfg (some (.drain d)) (some x) [] a (emit d x o)) := …
```

**theorem** `GoalPNP.ProjectedDigitHandoff.drainEnd` (proof elided · prova elidida)

```lean
private theorem drainEnd (d : Option Bool) (v : Option Simbolo) (o : List Out) :
    machine.step (cfg (some (.drain d)) v [] [] o) =
      some (cfg none none [] [] (payload d [] ++ o)) := …
```

**def** `GoalPNP.ProjectedDigitHandoff.tick`

```lean
private def tick (q : Option machine.Cfg) := q.bind machine.step
```

**theorem** `GoalPNP.ProjectedDigitHandoff.scanRun` (proof elided · prova elidida)

```lean
private theorem scanRun (s : Scan) (v : Option Simbolo) (w a : List Simbolo) :
    tick^[w.length+1] (some (cfg (some (.scan s)) v w a [])) =
      some (cfg (some (.drain ((verdict (w.foldl advance s)).map AttractorPeakTape.digitBit)))
        none [] (w.reverse ++ a) []) := …
```

**theorem** `GoalPNP.ProjectedDigitHandoff.drainRun` (proof elided · prova elidida)

```lean
private theorem drainRun (d : Option Bool) (v : Option Simbolo) (a : List Simbolo) (o : List Out) :
    tick^[a.length+1] (some (cfg (some (.drain d)) v [] a o)) =
      some (cfg none none [] [] (payload d a.reverse ++ o)) := …
```

**def** `GoalPNP.ProjectedDigitHandoff.outputs`

> The final configuration is clean in both branches. Each pass costs exactly L+1 steps.

```lean
def outputs (p : FormulaCrua) :
    TM2OutputsInTime machine (codificaSoFormula p) (some (handoff p))
      (2*(codificaSoFormula p).length+2) := …
```

**def** `GoalPNP.ProjectedDigitHandoff.poly`

```lean
noncomputable def poly :
    TM2ComputableInPolyTime codificaSoFormula id handoff where
  tm := machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2*Polynomial.X+2
  outputsFun := by
    intro p
    change TM2OutputsInTime machine ((codificaSoFormula p).map id) (some ((handoff p).map id)) _
    simp
    exact outputs p
```

**theorem** `GoalPNP.ProjectedDigitHandoff.restores` (proof elided · prova elidida)

```lean
theorem restores (p : FormulaCrua) (h : ProjectedDigitBounds.sample p = none) :
    handoff p = (codificaSoFormula p).map Sum.inl := …
```

**theorem** `GoalPNP.ProjectedDigitHandoff.reports` (proof elided · prova elidida)

```lean
theorem reports (p : FormulaCrua) (d : Fin 5) (h : ProjectedDigitBounds.sample p = some d) :
    handoff p = [Sum.inr (AttractorPeakTape.digitBit d)] := …
```

**theorem** `GoalPNP.ProjectedDigitHandoff.first_echo` (proof elided · prova elidida)

```lean
theorem first_echo (p : FormulaCrua) (j : ℕ) :
    FirstReadEcho.echo machine (codificaSoFormula p) j =
      if j = 2*(codificaSoFormula p).length+2 then some (handoff p) else none := …
```

### `TGLExt.ProjectedDigitResidual` · v417 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedDigitResidual.lean)

**def** `GoalPNP.ProjectedDigitResidual.shift`

```lean
def shift (p : FormulaCrua) : FormulaCrua := p.map (List.map GuardedUnit.shift)
```

**def** `GoalPNP.ProjectedDigitResidual.reduce`

```lean
def reduce (p : FormulaCrua) : FormulaCrua := shift (EchoResidualTM2.reduce p)
```

**theorem** `GoalPNP.ProjectedDigitResidual.shift_sat` (proof elided · prova elidida)

```lean
private theorem shift_sat (p : FormulaCrua) : SATcru (shift p) ↔ SATcru p := …
```

**theorem** `GoalPNP.ProjectedDigitResidual.preserves_bit` (proof elided · prova elidida)

```lean
theorem preserves_bit (p : FormulaCrua) : decideSAT (reduce p) = decideSAT p := …
```

**theorem** `GoalPNP.ProjectedDigitResidual.lower_zero` (proof elided · prova elidida)

```lean
private theorem lower_zero (q : FormulaCrua) (nonempty : [] ∉ q) (b : Bool) :
    tally (lowerLit b) (shift q) = 0 := …
```

**theorem** `GoalPNP.ProjectedDigitResidual.upper_positive` (proof elided · prova elidida)

```lean
private theorem upper_positive (q : FormulaCrua) (unit : [(0,false)] ∈ q) (b : Bool) :
    0 < tally (upperLit b) (shift q) := …
```

**theorem** `GoalPNP.ProjectedDigitResidual.always_defers` (proof elided · prova elidida)

```lean
theorem always_defers (p : FormulaCrua) : sample (reduce p) = none := …
```

**def** `GoalPNP.ProjectedDigitResidual.extra`

```lean
private def extra : Simbolo → Option Simbolo
  | .litT | .litF => some .tick
  | _ => none
```

**theorem** `GoalPNP.ProjectedDigitResidual.ticks` (proof elided · prova elidida)

```lean
private theorem ticks (i : ℕ) : rewriteWord id extra (List.replicate i .tick) =
    List.replicate i .tick := …
```

**theorem** `GoalPNP.ProjectedDigitResidual.literal` (proof elided · prova elidida)

```lean
private theorem literal (l : ℕ × Bool) : rewriteWord id extra (codificaLiteral l) =
    codificaLiteral (GuardedUnit.shift l) := …
```

**theorem** `GoalPNP.ProjectedDigitResidual.encoded` (proof elided · prova elidida)

```lean
theorem encoded (p : FormulaCrua) :
    rewriteWord id extra (codificaSoFormula p) = codificaSoFormula (shift p) := …
```

**def** `GoalPNP.ProjectedDigitResidual.shiftWriter`

```lean
noncomputable def shiftWriter :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula shift where
  tm := GoalPNP.PairRewrite.machine id extra
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun p := by
    change TM2OutputsInTime (GoalPNP.PairRewrite.machine id extra) ((codificaSoFormula p).map id)
      (some ((codificaSoFormula (shift p)).map id)) _
    simp
    rw [← encoded]
    exact GoalPNP.PairRewrite.outputs id extra _
```

**abbrev** `GoalPNP.ProjectedDigitResidual.Residual`

```lean
abbrev Residual := {p : FormulaCrua // sample p = none}
```

**def** `GoalPNP.ProjectedDigitResidual.tape`

```lean
def tape (p : Residual) := codificaSoFormula p.val
```

**def** `GoalPNP.ProjectedDigitResidual.bit`

```lean
noncomputable def bit (p : Residual) := decideSAT p.val
```

**def** `GoalPNP.ProjectedDigitResidual.toResidual`

```lean
def toResidual (p : FormulaCrua) : Residual := ⟨reduce p,always_defers p⟩
```

**def** `GoalPNP.ProjectedDigitResidual.writer`

```lean
noncomputable def writer : TM2ComputableInPolyTime codificaSoFormula tape toResidual := by
  let w := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch EchoResidualTM2.reductionOnTape shiftWriter)
  exact { w with outputsFun := w.outputsFun }
```

**theorem** `GoalPNP.ProjectedDigitResidual.residual_reader_suffices` (proof elided · prova elidida)

```lean
theorem residual_reader_suffices (r : TM2ComputableInPolyTime tape codificaSaida bit) : AFronteira := …
```

### `TGLExt.ProjectedDigitScan` · v417 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedDigitScan.lean)

**abbrev** `GoalPNP.ProjectedDigitScan.Mode`

> The first coordinate selects the concrete witness, or the optimistic reading.

```lean
abbrev Mode := Bool × Bool
```

**def** `GoalPNP.ProjectedDigitScan.reads`

```lean
private def reads (m : Mode) (lit : ℕ × Bool) : Bool :=
  if m.1 then upperLit m.2 lit else lowerLit m.2 lit
```

**inductive** `GoalPNP.ProjectedDigitScan.Pending`

```lean
inductive Pending where
  | idle
  | zero (sign : Bool)
  | positive (sign : Bool)
  deriving DecidableEq, Fintype
```

**def** `GoalPNP.ProjectedDigitScan.Pending.read`

```lean
private def Pending.read : Pending → Mode → Bool
  | .idle, _ => false
  | .zero sign, m => m.2 == sign
  | .positive sign, m => if m.1 then sign else true
```

**def** `GoalPNP.ProjectedDigitScan.Pending.tick`

```lean
private def Pending.tick : Pending → Pending
  | .idle => .idle
  | .zero sign | .positive sign => .positive sign
```

**structure** `GoalPNP.ProjectedDigitScan.Scan`

> Four saturated clause counters and four current-clause flags. The pending literal
> keeps its sign and whether its unary index has had a tick.

```lean
structure Scan where
  count : Mode → Fin 5
  seen : Mode → Bool
  pending : Pending
  deriving DecidableEq, Fintype
```

**def** `GoalPNP.ProjectedDigitScan.current`

```lean
private def current (s : Scan) (m : Mode) := s.seen m || s.pending.read m
```

**def** `GoalPNP.ProjectedDigitScan.reset`

```lean
private def reset (counter : Mode → Fin 5) : Scan := ⟨counter, fun _ => false, .idle⟩
```

**def** `GoalPNP.ProjectedDigitScan.start`

```lean
def start : Scan := reset (fun _ => 0)
```

**def** `GoalPNP.ProjectedDigitScan.satAdd`

```lean
private def satAdd (a : Fin 5) (n : ℕ) : Fin 5 :=
  ⟨min 4 (a.val + n), by omega⟩
```

**def** `GoalPNP.ProjectedDigitScan.mark`

```lean
private def mark (s : Scan) (sign : Bool) : Scan := ⟨s.count, current s, .zero sign⟩
```

**def** `GoalPNP.ProjectedDigitScan.advance`

```lean
def advance (s : Scan) : Simbolo → Scan
  | .litT => mark s true
  | .litF => mark s false
  | .tick => {s with pending := s.pending.tick}
  | .fimC => reset (fun m => if current s m then s.count m else satAdd (s.count m) 1)
  | _ => s
```

**def** `GoalPNP.ProjectedDigitScan.verdict`

```lean
def verdict (s : Scan) : Option (Fin 5) :=
  certify (min (s.count (false, false)).val (s.count (false, true)).val)
          (min (s.count (true, false)).val (s.count (true, true)).val)
```

**theorem** `GoalPNP.ProjectedDigitScan.fixed_ticks` (proof elided · prova elidida)

```lean
private theorem fixed_ticks (counts : Mode → Fin 5) (seen : Mode → Bool) (sign : Bool) (n : ℕ) :
    (List.replicate n Simbolo.tick).foldl advance ⟨counts, seen, .positive sign⟩ =
      ⟨counts, seen, .positive sign⟩ := …
```

**theorem** `GoalPNP.ProjectedDigitScan.literal` (proof elided · prova elidida)

```lean
private theorem literal (i : ℕ) (b : Bool) (s : Scan) :
    let t := …
```

**theorem** `GoalPNP.ProjectedDigitScan.literals` (proof elided · prova elidida)

```lean
private theorem literals (c : List (ℕ × Bool)) (s : Scan) :
    let t := …
```

**theorem** `GoalPNP.ProjectedDigitScan.clause` (proof elided · prova elidida)

```lean
private theorem clause (c : List (ℕ × Bool)) (counter : Mode → Fin 5) :
    (codificaClausula c).foldl advance (reset counter) =
      reset (fun m => if c.any (reads m) then counter m else satAdd (counter m) 1) := …
```

**theorem** `GoalPNP.ProjectedDigitScan.clauses` (proof elided · prova elidida)

```lean
private theorem clauses (p : FormulaCrua) (counter : Mode → Fin 5) :
    (p.flatMap codificaClausula).foldl advance (reset counter) =
      reset (fun m => satAdd (counter m) (p.countP (fun c => !(c.any (reads m))))) := …
```

**theorem** `GoalPNP.ProjectedDigitScan.scan_spec` (proof elided · prova elidida)

```lean
theorem scan_spec (p : FormulaCrua) :
    verdict ((codificaSoFormula p).foldl advance start) = sample p := …
```

### `TGLExt.ProjectedDigitTM2` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedDigitTM2.lean)

**def** `GoalPNP.ProjectedDigitTM2.reader`

> The same finite streaming control can emit the scale digit or the final bit.

```lean
def reader {A : Type} (display : Fin 5 → A) : Reader Scan A where
  start := start
  advance := advance
  verdict s := (verdict s).map display
```

**theorem** `GoalPNP.ProjectedDigitTM2.reads` (proof elided · prova elidida)

```lean
theorem reads {A : Type} (display : Fin 5 → A) (p : FormulaCrua) :
    (reader display).read (codificaSoFormula p) = (sample p).map display := …
```

**def** `GoalPNP.ProjectedDigitTM2.digitMachine`

```lean
def digitMachine : FinTM2 := (reader (id : Fin 5 → Fin 5)).machine
```

**def** `GoalPNP.ProjectedDigitTM2.bitMachine`

```lean
def bitMachine : FinTM2 := (reader AttractorPeakTape.digitBit).machine
```

**def** `GoalPNP.ProjectedDigitTM2.digitOutputs`

```lean
def digitOutputs (p : FormulaCrua) :
    TM2OutputsInTime digitMachine (codificaSoFormula p) (some (sample p).toList)
      ((codificaSoFormula p).length+1) := by
  have h := (reader (id : Fin 5 → Fin 5)).outputs (codificaSoFormula p)
  simpa only [digitMachine, reads, Option.map_id_apply] using h
```

**def** `GoalPNP.ProjectedDigitTM2.bitOutputs`

```lean
def bitOutputs (p : FormulaCrua) :
    TM2OutputsInTime bitMachine (codificaSoFormula p)
      (some ((sample p).map AttractorPeakTape.digitBit).toList)
      ((codificaSoFormula p).length+1) := by
  simpa only [bitMachine,reads] using (reader AttractorPeakTape.digitBit).outputs (codificaSoFormula p)
```

**def** `GoalPNP.ProjectedDigitTM2.digitPoly`

```lean
noncomputable def digitPoly :
    TM2ComputableInPolyTime codificaSoFormula Option.toList sample :=
  (reader (id : Fin 5 → Fin 5)).onEncoding codificaSoFormula sample
    (fun p => by simpa only [Option.map_id_apply] using reads (id : Fin 5 → Fin 5) p)
```

**def** `GoalPNP.ProjectedDigitTM2.bitPoly`

```lean
noncomputable def bitPoly :
    TM2ComputableInPolyTime codificaSoFormula Option.toList
      (fun p => (sample p).map AttractorPeakTape.digitBit) :=
  (reader AttractorPeakTape.digitBit).onEncoding codificaSoFormula _ (reads _)
```

**theorem** `GoalPNP.ProjectedDigitTM2.bit_echo` (proof elided · prova elidida)

```lean
theorem bit_echo (p : FormulaCrua) (j : ℕ) :
    FirstReadEcho.echo bitMachine (codificaSoFormula p) j =
      if j = (codificaSoFormula p).length+1
        then some ((sample p).map AttractorPeakTape.digitBit).toList else none := …
```

**abbrev** `GoalPNP.ProjectedDigitTM2.Settled`

```lean
abbrev Settled := {p : FormulaCrua // (sample p).isSome = true}
```

**theorem** `GoalPNP.ProjectedDigitTM2.first_answer` (proof elided · prova elidida)

```lean
private theorem first_answer {n : ℕ} (ask : TGLExt.TraducaoTuring.CNF n → Bool)
    (q : TGLExt.TraducaoTuring.CNF n) :
    AttractorPeakTape.digitBit (FinitePeakDigit.digitFrom ask q) = ask q := …
```

**theorem** `GoalPNP.ProjectedDigitTM2.settled_bit` (proof elided · prova elidida)

```lean
theorem settled_bit (p : FormulaCrua) (d : Fin 5) (hd : sample p = some d) :
    AttractorPeakTape.digitBit d = decideSAT p := …
```

**def** `GoalPNP.ProjectedDigitTM2.decidedOutputs`

> On the formulas where the interval determines a digit, the bit is written in
> the original output encoding, with no promise or auxiliary data placed on the tape.

```lean
def decidedOutputs (p : Settled) :
    TM2OutputsInTime bitMachine (codificaSoFormula p.val) (some (codificaSaida (decideSAT p.val)))
      ((codificaSoFormula p.val).length+1) := by
  have encoded : ((sample p.val).map AttractorPeakTape.digitBit).toList =
      codificaSaida (decideSAT p.val) := by
    obtain ⟨d, hd⟩ := Option.isSome_iff_exists.mp p.property
    simp only [hd,Option.map_some,Option.toList_some,settled_bit p.val d hd,codificaSaida]
  rw [← encoded]
  exact bitOutputs p.val
```

**def** `GoalPNP.ProjectedDigitTM2.decidedPoly`

```lean
noncomputable def decidedPoly :
    TM2ComputableInPolyTime (fun p : Settled => codificaSoFormula p.val)
      codificaSaida (fun p => decideSAT p.val) where
  tm := bitMachine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.X + 1
  outputsFun := by
    intro p
    change TM2OutputsInTime bitMachine ((codificaSoFormula p.val).map id)
      (some ((codificaSaida (decideSAT p.val)).map id)) _
    simpa only [List.map_id,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_one]
      using decidedOutputs p
```

### `TGLExt.ProjectedJonesRead` · v417 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedJonesRead.lean)

**theorem** `GoalPNP.ProjectedJonesRead.integer_factor` (proof elided · prova elidida)

```lean
private theorem integer_factor (p : CNF n) (M : Mask n) :
    IntegralJonesSweep.read p M =
      outside (varsDas p) M * IntegralJonesSweep.read p (project (varsDas p) M) := …
```

**def** `GoalPNP.ProjectedJonesRead.run`

> The second component counts terminal evaluations. The equality test and
> the multiplicity test occur before descending into the second child.

```lean
def run : CNF n → Mask n → ℤ × ℕ
  | [], M => (volume M, 1)
  | c :: p, M =>
    let S := varsDas p
    let fail := miss M c
    let A := project S M
    let B := project S fail
    let u : ℤ := outside S M
    let v : ℤ := outside S fail
    let base : ℤ := 2^(n+1)
    if volume M = 0 then (0,1) else
    let a := run p A
    if volume fail = 0 then (base*u*a.1, a.2)
    else if A = B then ((base*(u-v)+v)*a.1, a.2)
    else
      let b := run p B
      (base*(u*a.1-v*b.1)+v*b.1, a.2+b.2)
```

**theorem** `GoalPNP.ProjectedJonesRead.run_exact` (proof elided · prova elidida)

```lean
theorem run_exact (p : CNF n) (M : Mask n) : (run p M).1 = IntegralJonesSweep.read p M := …
```

**def** `GoalPNP.ProjectedJonesRead.overlaps`

> Counts clauses that share at least one variable with a later clause.

```lean
def overlaps : CNF n → ℕ
  | [] => 0
  | c :: p => if Disjoint (varsDas p) (varsClausula c) then overlaps p else overlaps p + 1
```

**theorem** `GoalPNP.ProjectedJonesRead.leaves_le` (proof elided · prova elidida)

```lean
theorem leaves_le (p : CNF n) (M : Mask n) : (run p M).2 ≤ 2 ^ overlaps p := …
```

**def** `GoalPNP.ProjectedJonesRead.decideRaw`

```lean
def decideRaw (f : FormulaCrua) : Bool :=
  decide ((2:ℤ)^ExactReturnInteger.places (nomesDaFita f) f.length ≤ (run (paraCNF f) free).1)
```

**theorem** `GoalPNP.ProjectedJonesRead.output` (proof elided · prova elidida)

```lean
theorem output (f : FormulaCrua) : decideRaw f = decideSAT f := …
```

### `TGLExt.ProjectedReadGrowth` · v417 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedReadGrowth.lean)

**abbrev** `GoalPNP.ProjectedReadGrowth.leaves`

```lean
private abbrev leaves (p : CNF n) (M : Mask n) := (ProjectedJonesRead.run p M).2
```

**theorem** `GoalPNP.ProjectedReadGrowth.visits_positive` (proof elided · prova elidida)

```lean
private theorem visits_positive (p : CNF n) (M : Mask n) : 0 < leaves p M := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.unit_names` (proof elided · prova elidida)

```lean
private theorem unit_names (is : List (Fin n)) : varsDas (is.map unit) = is.toFinset := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.terminal` (proof elided · prova elidida)

```lean
private theorem terminal (is : List (Fin n)) (nd : is.Nodup) (M : Mask n) :
    leaves (is.map unit) M = 1 := …
```

**def** `GoalPNP.ProjectedReadGrowth.zeroAllowed`

```lean
private def zeroAllowed (M : Mask n) := ∀ j, allowed M j false = true
```

**theorem** `GoalPNP.ProjectedReadGrowth.volume_ne_zero` (proof elided · prova elidida)

```lean
private theorem volume_ne_zero (M : Mask n) (h : zeroAllowed M) : volume M ≠ 0 := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.it_projects` (proof elided · prova elidida)

```lean
private theorem it_projects (S : Finset (Fin n)) (M : Mask n) (i : Fin n) (hi : i ∈ S)
    (b : Bool) : allowed (project S M) i b = allowed M i b := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.zero_project` (proof elided · prova elidida)

```lean
private theorem zero_project (S : Finset (Fin n)) (M : Mask n) (hz : zeroAllowed M) :
    zeroAllowed (project S M) := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.zero_ban` (proof elided · prova elidida)

```lean
private theorem zero_ban (M : Mask n) (i : Fin n) (hz : zeroAllowed M) :
    zeroAllowed (miss M (unit i)) := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.first_pass` (proof elided · prova elidida)

```lean
private theorem first_pass (is : List (Fin n)) (tail : CNF n)
    (nd : is.Nodup) (retained : ∀ i ∈ is, unit i ∈ tail)
    (last : ∀ M, leaves tail M = 1) (M : Mask n) (hz : zeroAllowed M)
    (fresh : ∀ i ∈ is, allowed M i true = true) :
    leaves (is.map unit ++ tail) M = 2^is.length := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.repeated_units` (proof elided · prova elidida)

> Two passes over the same list of distinct positive units. All branches in
> the first pass remain distinct on the suffix. Each second pass terminates in one leaf.

```lean
theorem repeated_units (is : List (Fin n)) (nd : is.Nodup) :
    (ProjectedJonesRead.run (is.map unit ++ is.map unit) free).2 = 2^is.length := …
```

**def** `GoalPNP.ProjectedReadGrowth.block`

```lean
private def block (k : ℕ) : FormulaCrua :=
  (List.range k).map (fun i => [(i,true)])
```

**def** `GoalPNP.ProjectedReadGrowth.doubleUnits`

```lean
def doubleUnits (k : ℕ) : FormulaCrua := block k ++ block k
```

**theorem** `GoalPNP.ProjectedReadGrowth.tape_length` (proof elided · prova elidida)

> The encoding in the frontier contract uses unary labels and two terminators.

```lean
theorem tape_length (k : ℕ) :
    (codificaSoFormula (doubleUnits k)).length = k^2 + 3*k + 2 := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.distinct_labels` (proof elided · prova elidida)

```lean
private theorem distinct_labels (f : FormulaCrua) (k : ℕ) (has : block k ⊆ f) :
    ((List.range k).map (comoNome _ (nomesDaFita_pos f))).Nodup := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.raw_leaf_count` (proof elided · prova elidida)

> This is the actual leaf counter after the ordinary raw-to-typed translation.

```lean
theorem raw_leaf_count (k : ℕ) :
    (ProjectedJonesRead.run (paraCNF (doubleUnits k)) free).2 = 2^k := …
```

**theorem** `GoalPNP.ProjectedReadGrowth.raw_dedup_leaf_count` (proof elided · prova elidida)

> Removing repeated clauses on the raw input leaves one pass of disjoint units.
> The counter records the terminal read of the projected evaluator after preprocessing.

```lean
theorem raw_dedup_leaf_count (k : ℕ) :
    (ProjectedJonesRead.run (paraCNF (doubleUnits k).dedup) free).2 = 1 := …
```

### `TGLExt.ProjectedWidthRun` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ProjectedWidthRun.lean)

**theorem** `GoalPNP.ProjectedWidthRun.bit_of_count` (proof elided · prova elidida)

```lean
private theorem bit_of_count (j : ℕ) :
    AttractorPeakTape.digitBit (CappedPeakReturn.digit (min 4 j)) = decide (j = 0) := …
```

**def** `GoalPNP.ProjectedWidthRun.outputs`

> On the previously expensive family, one machine emits both signs. Requiring
> one additional opposed pair turns a positive result into a read negative.

```lean
def outputs (k j : ℕ) (positive : 0 < k) :
    TM2OutputsInTime ProjectedDigitTM2.bitMachine
      (codificaSoFormula (withOpposed j (CompactCappedWidth.family k)))
      (some [decide (j = 0)]) ((k+1)*(k+2)+7+4*j) := by
  have run := ProjectedDigitTM2.bitOutputs (withOpposed j (CompactCappedWidth.family k))
  rw [reads_width_family k j positive, tape_length] at run
  rw [Option.map_some,Option.toList_some,bit_of_count,
    show (k+1)*(k+2)+6+4*j+1 = (k+1)*(k+2)+7+4*j by omega] at run
  exact run
```

**theorem** `GoalPNP.ProjectedWidthRun.first_verdict` (proof elided · prova elidida)

```lean
theorem first_verdict (k j t : ℕ) (positive : 0 < k) :
    FirstReadEcho.echo ProjectedDigitTM2.bitMachine
      (codificaSoFormula (withOpposed j (CompactCappedWidth.family k))) t =
      if t = (k+1)*(k+2)+7+4*j then some [decide (j=0)] else none := …
```

### `TGLExt.PrunedScalePipeline` · v417 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PrunedScalePipeline.lean)

**def** `GoalPNP.PrunedScalePipeline.fits`

> Variables are counted as deferred only when the size forecast rejects that pivot.

```lean
def fits (B : ℕ) (v : Fin n) (p : CNF n) : Prop :=
  cells (fixed v p) + joinCells (arm v false p) (arm v true p) ≤ B
```

**instance** `(instance)`

```lean
instance (B : ℕ) (v : Fin n) (p : CNF n) : Decidable (fits B v p) :=
  inferInstanceAs (Decidable (_ ≤ _))
```

**def** `GoalPNP.PrunedScalePipeline.deferred`

```lean
def deferred (B : ℕ) : List (Fin n) → CNF n → List (Fin n)
  | [], _ => []
  | v::vs, p =>
    if fits B v p then deferred B vs (propose B v p) else v :: deferred B vs p
```

**theorem** `GoalPNP.PrunedScalePipeline.accepted` (proof elided · prova elidida)

```lean
private theorem accepted (B : ℕ) (v : Fin n) (p : CNF n) (h : fits B v p) :
    propose B v p = eliminate v p := …
```

**theorem** `GoalPNP.PrunedScalePipeline.refused` (proof elided · prova elidida)

```lean
private theorem refused (B : ℕ) (v : Fin n) (p : CNF n) (h : ¬ fits B v p) :
    propose B v p = p := …
```

**theorem** `GoalPNP.PrunedScalePipeline.previous` (proof elided · prova elidida)

```lean
private theorem previous {v : Fin n} {p : CNF n} {i : Fin n} (h : i ∈ varsDas (eliminate v p)) :
    i ∈ varsDas p ∧ i ≠ v := …
```

**theorem** `GoalPNP.PrunedScalePipeline.residual_support` (proof elided · prova elidida)

```lean
theorem residual_support (B : ℕ) (vs : List (Fin n)) (p : CNF n) {i : Fin n}
    (h : i ∈ varsDas (sweep B vs p).1) :
    i ∈ varsDas p ∧ (i ∈ vs → i ∈ deferred B vs p) := …
```

**def** `GoalPNP.PrunedScalePipeline.readCNF`

> Preprocess from the formula and then split only variables that still occur.
> The pair returned by the fallback records its bit and actual terminal reads.

```lean
def readCNF (p : CNF n) : Bool × ℕ :=
  decideResidual (sweep (cells p) (List.finRange n) p).1
```

**def** `GoalPNP.PrunedScalePipeline.read`

```lean
def read (f : FormulaCrua) : Bool × ℕ := readCNF (paraCNF f)
```

**theorem** `GoalPNP.PrunedScalePipeline.readCNF_spec` (proof elided · prova elidida)

```lean
theorem readCNF_spec (p : CNF n) : (readCNF p).1 = true ↔ SAT p := …
```

**theorem** `GoalPNP.PrunedScalePipeline.read_all` (proof elided · prova elidida)

```lean
theorem read_all (f : FormulaCrua) :
    let p := …
```

**def** `GoalPNP.PrunedScalePipeline.digit`

> Only the clauses are supplied. The finite computation works even when all pivots
> are deferred. Its proved leaf bound depends exponentially on the deferred count.

```lean
def digit (f : FormulaCrua) : Fin 5 :=
  FinitePeakDigit.digitFrom (fun p => (readCNF p).1) (paraCNF f)
```

**theorem** `GoalPNP.PrunedScalePipeline.digit_from_clauses` (proof elided · prova elidida)

```lean
theorem digit_from_clauses (c : TGLExt.TGLCoupling) (f : FormulaCrua) :
    |((digit f).val : ℝ)/4 - AttractorPeakTape.rawPeak c f| < 1/6 ∧
      AttractorPeakTape.digitBit (digit f) = decideSAT f := …
```

### `TGLExt.PruningReader` · v417 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PruningReader.lean)

**def** `ClauseContinuation.redundant`

> First look for an already stored clause contained in the incoming clause.
> Only the remaining cases run a consistency query on the old prefix.

```lean
def redundant (p : FormulaCrua) (c : Clause) : Bool :=
  if p.any (fun d => d.all (fun l => c.contains l)) then true
  else !(readRaw (p ++ veto c))
```

**theorem** `ClauseContinuation.redundant_correct` (proof elided · prova elidida)

```lean
theorem redundant_correct (p : FormulaCrua) (c : Clause) :
    redundant p c = true ↔ ¬ SATcru (p ++ veto c) := …
```

**def** `ClauseContinuation.insertClause`

> This online rule drops exactly the incoming clauses which can be dropped
> without changing the verdict under any continuation.

```lean
def insertClause (p : FormulaCrua) (c : Clause) : FormulaCrua :=
  if redundant p c then p else c :: p
```

**theorem** `ClauseContinuation.insertClause_models` (proof elided · prova elidida)

```lean
theorem insertClause_models (p : FormulaCrua) (c : Clause) (a : Assignment) :
    models a (insertClause p c) ↔ models a (c :: p) := …
```

**theorem** `ClauseContinuation.insertClause_skip_exactly` (proof elided · prova elidida)

```lean
theorem insertClause_skip_exactly (p : FormulaCrua) (c : Clause) :
    redundant p c = true ↔
      ∀ s, SATcru (p ++ s) ↔ SATcru ((c :: p) ++ s) := …
```

**def** `ClauseContinuation.pruneFrom`

> Absorption while streaming. Every remaining clause is stored once.

```lean
def pruneFrom : FormulaCrua → FormulaCrua → FormulaCrua
  | p, [] => p
  | p, c :: tail => pruneFrom (insertClause p c) tail
```

**theorem** `ClauseContinuation.pruneFrom_models` (proof elided · prova elidida)

```lean
theorem pruneFrom_models (p input : FormulaCrua) (a : Assignment) :
    models a (pruneFrom p input) ↔ models a p ∧ models a input := …
```

**theorem** `ClauseContinuation.redundant_empty_clause` (proof elided · prova elidida)

> The fallback on the empty incoming clause already computes UNSAT.

```lean
theorem redundant_empty_clause (p : FormulaCrua) :
    redundant p [] = true ↔ ¬ SATcru p := …
```

