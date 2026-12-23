<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 177 of 179 · parte 177 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_176.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_178.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.PombosNaFita418.OsPassosDaMaquinaDasMortes` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/OsPassosDaMaquinaDasMortes.lean)

> # Os passos da máquina das mortes
>
> `AParedeDaMaquinaDasMortes` mede as listas da máquina das mortes na casa dos pombos verdadeira. Aqui a
> medida passa das listas para os passos da máquina TM2 do Mathlib, no contrato
> `Turing.TM2OutputsInTime`, e da máquina das mortes para toda máquina de fita que guarde a rodada.
>
> O crescimento das pilhas não é provado aqui: vem de `GoalPNP.WordBudget.run_growth` (em `t` passos de
> uma máquina `M`, cada pilha cresce no máximo `t · maxPushes M` células) e de `Pair418.tape_growth` (a
> soma das pilhas cresce no máximo `t · rate M`).
>
> * `antes_da_parada`: no contrato, uma configuração alcançada em `t` passos e a parada em `s` passos
>   dão `t ≤ s`. `a_corrida_cabe_no_relogio`: toda configuração da corrida que escreve a saída em `n`
>   passos é alcançada em no máximo `n` passos.
> * `a_maquina_das_mortes_empilha_ate_tres`: `maxPushes mortesTM ≤ 3`.
> * `a_rodada_e_alcancada`: para toda fórmula e todo `b ≤ L`, a máquina das mortes passa pela
>   configuração em que a pilha `S` guarda a rodada `b` (`blocos (rodada^[b] (inicial L f))`).
> * ★ `a_rodada_cota_os_passos`: para toda fórmula e todo `b ≤ L`, se a máquina das mortes escreve a
>   saída em `n` passos, a rodada `b` tem no máximo `3 n` vetores. `a_maior_sombra_cota_os_passos`:
>   `tamanho f ≤ 3 n`. `o_relogio_e_a_maior_sombra`: o relógio da máquina fica entre `tamanho f / 3` e
>   `400 (L + 1)³ (tamanho f + 1)³`.
> * ★★ `os_passos_dos_pombos`: na casa dos pombos verdadeira com `b + 1` pombos e `b` buracos,
>   `b^b ≤ 3 n`. `os_passos_passam_de_toda_potencia`: para todo `c` há `b` com `L^c < n`.
> * ★★★ `nenhum_polinomio_e_relogio_da_maquina_das_mortes`: não há polinômio `p` tal que, em toda
>   fórmula, a máquina das mortes escreva alguma saída em `p(L)` passos.
>   `a_maquina_das_mortes_nao_testemunha_a_fronteira`: nenhum habitante de
>   `Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT` é a máquina das mortes
>   com os alfabetos idênticos.
> * ★★★ `quem_guarda_a_sombra_dos_pombos_passa_de_todo_polinomio`: para toda máquina de fita `M` e todo
>   polinômio `p` há `b` tal que, na casa dos pombos verdadeira com `b + 1` pombos e `b` buracos, de
>   comprimento `L`, `M` não vai em `p(L)` passos de uma fita com no máximo `L` células a uma fita com
>   tantas células quantos são os vetores da rodada `b`. As células contam-se somando todas as pilhas
>   (`Pair418.cells`).
>   `quem_habita_a_fronteira_nao_guarda_a_sombra`: para todo habitante do tipo de `AFronteira` há `b`
>   tal que, na casa dos pombos com `b + 1` pombos e `b` buracos, nenhuma configuração da sua corrida
>   tem na fita tantas células quantos são os vetores da rodada `b`.
>
> Limite: a parede dos passos é da máquina das mortes, nesta ordem das letras. A parede de quem guarda é
> de quem escreve a rodada inteira na fita, uma célula por vetor ao menos: não diz que não há máquina de
> relógio polinomial, não diz como decidir sem guardar, e vale para todo habitante do tipo de
> `AFronteira`, haja ou não habitante. Não é a cota de Haken …

**def** `PassosDasMortes418.oPasso`

> Um passo sobre a configuração; depois da parada, nada. É a função que o contrato
> `StateTransition.EvalsTo` itera.

```lean
def oPasso (M : Turing.FinTM2) : Option M.Cfg → Option M.Cfg := flip bind M.step
```

**theorem** `PassosDasMortes418.oPasso_none` (proof elided · prova elidida)

```lean
theorem oPasso_none (M : Turing.FinTM2) : oPasso M none = none := …
```

**theorem** `PassosDasMortes418.oPasso_iter_none`

```lean
theorem oPasso_iter_none (M : Turing.FinTM2) : ∀ j : ℕ, (oPasso M)^[j] none = none
  | 0 => rfl
  | j + 1 => by
    rw [Function.iterate_succ_apply, oPasso_none]
    exact oPasso_iter_none M j
```

**theorem** `PassosDasMortes418.depois_da_parada` (proof elided · prova elidida)

> Depois da parada não há configuração.

```lean
theorem depois_da_parada (M : Turing.FinTM2) {r : Option M.Cfg}
    (hr : ∀ c : M.Cfg, r = some c → c.l = none) (j : ℕ) : (oPasso M)^[j + 1] r = none := …
```

**theorem** `PassosDasMortes418.antes_da_parada` (proof elided · prova elidida)

> Uma configuração alcançada em `t` passos e a parada em `s` passos: `t ≤ s`.

```lean
theorem antes_da_parada (M : Turing.FinTM2) {a x : M.Cfg} {r : Option M.Cfg} {t s : ℕ}
    (hx : (oPasso M)^[t] (some a) = some x) (hs : (oPasso M)^[s] (some a) = r)
    (hr : ∀ c : M.Cfg, r = some c → c.l = none) : t ≤ s := …
```

**theorem** `PassosDasMortes418.a_saida_e_parada` (proof elided · prova elidida)

> A configuração da saída é de parada.

```lean
theorem a_saida_e_parada (M : Turing.FinTM2) (o : Option (List (M.Γ M.k₁))) :
    ∀ c : M.Cfg, Option.map (Turing.haltList M) o = some c → c.l = none := …
```

**theorem** `PassosDasMortes418.a_corrida_cabe_no_relogio` (proof elided · prova elidida)

> Toda configuração da corrida que escreve a saída em `n` passos é alcançada em no máximo `n`
> passos.

```lean
theorem a_corrida_cabe_no_relogio (M : Turing.FinTM2) (w : List (M.Γ M.k₀))
    (o : Option (List (M.Γ M.k₁))) (n : ℕ) (h : Turing.TM2OutputsInTime M w o n) {t : ℕ} {x : M.Cfg}
    (hx : (oPasso M)^[t] (some (Turing.initList M w)) = some x) : t ≤ n := …
```

**theorem** `PassosDasMortes418.a_maquina_das_mortes_empilha_ate_tres` (proof elided · prova elidida)

> Nenhum rótulo do programa da máquina das mortes empilha mais de três vezes.

```lean
theorem a_maquina_das_mortes_empilha_ate_tres : GoalPNP.WordBudget.maxPushes mortesTM ≤ 3 := …
```

**theorem** `PassosDasMortes418.os_passos_de_uma_corrida` (proof elided · prova elidida)

```lean
theorem os_passos_de_uma_corrida {n : ℕ} {a b : Cf} (h : Runs n a b) :
    ∃ t, (oPasso mortesTM)^[t] (some a) = some b := …
```

**theorem** `PassosDasMortes418.a_pilha_S_comeca_vazia` (proof elided · prova elidida)

```lean
theorem a_pilha_S_comeca_vazia (w : List Simbolo) :
    (Turing.initList mortesTM w).stk (K.w W.S) = [] := …
```

**theorem** `PassosDasMortes418.a_pilha_cota_o_relogio` (proof elided · prova elidida)

> Na máquina das mortes: uma configuração da corrida que escreve a saída em `n` passos tem, numa
> pilha que começa vazia, no máximo `3 n` células. O crescimento é `GoalPNP.WordBudget.run_growth`.

```lean
theorem a_pilha_cota_o_relogio {w : List Simbolo} {o : Option (List Bool)} {n : ℕ}
    (h : Turing.TM2OutputsInTime mortesTM w o n) {t : ℕ} {x : Cf}
    (hx : (oPasso mortesTM)^[t] (some (Turing.initList mortesTM w)) = some x)
    (k : K) {lx : List (Γ k)} (h0 : (Turing.initList mortesTM w).stk k = [])
    (hxk : x.stk k = lx) : lx.length ≤ 3 * n := …
```

**theorem** `PassosDasMortes418.as_primeiras_rodadas` (proof elided · prova elidida)

> As `b` primeiras rodadas: de `j + b` letras por matar, a máquina chega a `j`, com a rodada `b`
> na pilha `S`.

```lean
theorem as_primeiras_rodadas : ∀ (b j : ℕ) (S' : List (List Bool)) (σ : Reg) (e : List Simbolo)
    (p : Pi), (∀ v ∈ S', v.length = 2 * (j + b)) → p.Z = List.replicate (j + b) Cel.z →
    p.S = blocos S' → p.A = [] → p.B = [] → p.C = [] → p.R = [] → p.R2 = [] → p.Sd = [] →
    p.Ad = [] → p.Bd = [] →
    ∃ (t : ℕ) (σ' : Reg), Runs t (cfg .rod σ e p)
      (cfg .rod σ' e { p with Z := List.replicate j Cel.z, S := blocos (rodada^[b] S') })
  | 0, j, S', σ, e, p, _, hZ, hS, _, _, _, _, _, _, _, _ => by
    refine ⟨0, σ, (Runs.refl _).conv rfl (cfg_eq rfl ?_) le_rfl⟩
    apply AMaquinaDasMortesNaFita.Pi.ext <;> simp [hZ, hS]
  | b + 1, j, S', σ, e, p, hlen, hZ, hS, hA, hB, hC, hR, hR2, hSd, hAd, hBd => by
    have hlen' : ∀ v ∈ S', v.length = 2 * (j + b) + 2 := …
```

**theorem** `PassosDasMortes418.a_rodada_e_alcancada` (proof elided · prova elidida)

> Para toda fórmula e todo `b ≤ L`, a máquina passa pela configuração em que a pilha `S` guarda a
> rodada `b`.

```lean
theorem a_rodada_e_alcancada (f : List (List (ℕ × Bool))) (b : ℕ)
    (hb : b ≤ (codificaSoFormula f).length) :
    ∃ (t : ℕ) (σ' : Reg) (p' : Pi),
      Runs t (Turing.initList mortesTM (codificaSoFormula f)) (cfg .rod σ' [] p') ∧
      p'.S = blocos (rodada^[b] (inicial (codificaSoFormula f).length f)) := …
```

**theorem** `PassosDasMortes418.a_rodada_cota_os_passos` (proof elided · prova elidida)

> ★ **A RODADA COTA OS PASSOS.** Para toda fórmula e todo `b ≤ L`: se a máquina das mortes escreve a
> saída em `n` passos, a rodada `b` tem no máximo `3 n` vetores.

```lean
theorem a_rodada_cota_os_passos (f : List (List (ℕ × Bool))) (b : ℕ)
    (hb : b ≤ (codificaSoFormula f).length) (o : Option (List Bool)) (n : ℕ)
    (h : Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) o n) :
    (rodada^[b] (inicial (codificaSoFormula f).length f)).length ≤ 3 * n := …
```

**theorem** `PassosDasMortes418.a_maior_sombra_cota_os_passos` (proof elided · prova elidida)

> A maior sombra cota os passos: `tamanho f ≤ 3 n`.

```lean
theorem a_maior_sombra_cota_os_passos (f : List (List (ℕ × Bool))) (o : Option (List Bool)) (n : ℕ)
    (h : Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) o n) : tamanho f ≤ 3 * n := …
```

**theorem** `PassosDasMortes418.o_relogio_e_a_maior_sombra` (proof elided · prova elidida)

> ★ **O RELÓGIO É A MAIOR SOMBRA, A MENOS DE POLINÔMIO.** A máquina das mortes não escreve a saída
> em menos de `tamanho f / 3` passos, e escreve `[decideSAT f]` em `400 (L + 1)³ (tamanho f + 1)³`.

```lean
theorem o_relogio_e_a_maior_sombra (f : List (List (ℕ × Bool))) :
    (∀ (o : Option (List Bool)) (n : ℕ),
      Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) o n → tamanho f ≤ 3 * n) ∧
    Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f)
      (some (codificaSaida (decideSAT f)))
      (400 * ((codificaSoFormula f).length + 1) ^ 3 * (tamanho f + 1) ^ 3)) := …
```

**theorem** `PassosDasMortes418.os_passos_dos_pombos` (proof elided · prova elidida)

> ★★ **OS PASSOS DOS POMBOS.** Na casa dos pombos verdadeira com `b + 1` pombos e `b` buracos, se a
> máquina das mortes escreve a saída em `n` passos, então `b^b ≤ 3 n`.

```lean
theorem os_passos_dos_pombos (b : ℕ) (o : Option (List Bool)) (n : ℕ)
    (h : Turing.TM2OutputsInTime mortesTM (codificaSoFormula (aEntradaDosPombos b)) o n) :
    b ^ b ≤ 3 * n := …
```

**theorem** `PassosDasMortes418.os_passos_passam_de_toda_potencia` (proof elided · prova elidida)

> ★★ **OS PASSOS PASSAM DE TODA POTÊNCIA.** Para todo expoente `c` há `b` tal que, na casa dos
> pombos com `b + 1` pombos e `b` buracos, a máquina das mortes não escreve a saída em `L^c` passos.

```lean
theorem os_passos_passam_de_toda_potencia (c : ℕ) : ∃ b : ℕ, ∀ (o : Option (List Bool)) (n : ℕ),
    Turing.TM2OutputsInTime mortesTM (codificaSoFormula (aEntradaDosPombos b)) o n →
    (codificaSoFormula (aEntradaDosPombos b)).length ^ c < n := …
```

**theorem** `PassosDasMortes418.o_polinomio_fica_abaixo_de_uma_potencia` (proof elided · prova elidida)

> Um polinômio de coeficientes naturais fica abaixo de uma potência, para todo `x ≥ 2`.

```lean
theorem o_polinomio_fica_abaixo_de_uma_potencia (p : Polynomial ℕ) :
    ∃ c : ℕ, ∀ x : ℕ, 2 ≤ x → p.eval x ≤ x ^ c := …
```

**theorem** `PassosDasMortes418.nenhum_polinomio_e_relogio_da_maquina_das_mortes` (proof elided · prova elidida)

> ★★★ **NENHUM POLINÔMIO É RELÓGIO DA MÁQUINA DAS MORTES.** Não há polinômio `p` tal que, em toda
> fórmula, a máquina escreva alguma saída em `p(L)` passos.

```lean
theorem nenhum_polinomio_e_relogio_da_maquina_das_mortes (p : Polynomial ℕ) :
    ¬ ∀ f : List (List (ℕ × Bool)), ∃ o : Option (List Bool),
      Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) o
        (p.eval (codificaSoFormula f).length)) := …
```

**theorem** `PassosDasMortes418.a_maquina_das_mortes_nao_testemunha_a_fronteira` (proof elided · prova elidida)

> ★★★ **A MÁQUINA DAS MORTES NÃO TESTEMUNHA A FRONTEIRA.** Nenhum habitante do tipo de `AFronteira`
> é a máquina das mortes com os alfabetos idênticos.

```lean
theorem a_maquina_das_mortes_nao_testemunha_a_fronteira
    (T : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    T.toTM2ComputableAux ≠ ⟨mortesTM, Equiv.refl Simbolo, Equiv.refl Bool⟩ := …
```

**theorem** `PassosDasMortes418.quem_guarda_a_sombra_dos_pombos_passa_de_todo_polinomio` (proof elided · prova elidida)

> ★★★ **QUEM GUARDA A SOMBRA DOS POMBOS PASSA DE TODO POLINÔMIO.** Para toda máquina de fita `M` e
> todo polinômio `p` há `b` tal que, na casa dos pombos verdadeira com `b + 1` pombos e `b` buracos, de
> comprimento `L`: de uma configuração com no máximo `L` células na fita, somando todas as pilhas, `M`
> não chega em `p(L)` passos a uma configuração com ao menos tantas células quantos são os vetores da
> rodada `b` da máquina das mortes. O crescimento da fita é `Pair418.tape_growth`.

```lean
theorem quem_guarda_a_sombra_dos_pombos_passa_de_todo_polinomio (M : Turing.FinTM2)
    (p : Polynomial ℕ) : ∃ b : ℕ, ∀ (i : ℕ) (c d : M.Cfg),
      Pair418.cells M c ≤ (codificaSoFormula (aEntradaDosPombos b)).length →
      (Pair418.outer M)^[i] (some c) = some d →
      (rodada^[b] (inicial (codificaSoFormula (aEntradaDosPombos b)).length
        (aEntradaDosPombos b))).length ≤ Pair418.cells M d →
      p.eval (codificaSoFormula (aEntradaDosPombos b)).length < i := …
```

**theorem** `PassosDasMortes418.a_fita_comeca_com_a_entrada` (proof elided · prova elidida)

> No começo, a fita guarda só a entrada.

```lean
theorem a_fita_comeca_com_a_entrada (M : Turing.FinTM2) (w : List (M.Γ M.k₀)) :
    Pair418.cells M (Turing.initList M w) = w.length := …
```

**theorem** `PassosDasMortes418.quem_habita_a_fronteira_nao_guarda_a_sombra` (proof elided · prova elidida)

> ★★★ **QUEM HABITA A FRONTEIRA NÃO GUARDA A SOMBRA.** Para todo habitante `T` do tipo de
> `AFronteira` há `b` tal que, na casa dos pombos verdadeira com `b + 1` pombos e `b` buracos, nenhuma
> configuração da corrida de `T` tem na fita, somando todas as pilhas, tantas células quantos são os
> vetores da rodada `b` da máquina das mortes.

```lean
theorem quem_habita_a_fronteira_nao_guarda_a_sombra
    (T : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    ∃ b : ℕ, ∀ (t : ℕ) (x : T.tm.Cfg),
      (oPasso T.tm)^[t] (some (Turing.initList T.tm
        (List.map T.inputAlphabet.invFun (codificaSoFormula (aEntradaDosPombos b))))) = some x →
      Pair418.cells T.tm x < (rodada^[b] (inicial (codificaSoFormula (aEntradaDosPombos b)).length
        (aEntradaDosPombos b))).length := …
```

### `TGLExt.PombosNaFita418.Reconhecedor` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/Reconhecedor.lean)

> # O reconhecedor PHP na fita, dependendo só da máquina dos negativos
>
> Peça da cadeia dos pombos (`TGLExt.Fronteira418`). Aqui, PHP nomeia a família tipada `phpCNF`, com a diagonal; a casa dos pombos de Haken é `PHP_formula` (`Fronteira418.QWEN.PombosFechamento`). A
> montagem `montaCandidatoPHP M₂` escreve o candidato PHP a partir de `(p, b)`; a
> leitura `buscaPar_TM2` (módulo `Busca`) dá `(p, b)` a partir da fita; o comparador
> `listEq_computableInPolyTime` compara duas listas. Aqui as três peças ficam numa
> única TM2 polinomial:
>
> * `esquerda_TM2`: a fita `x` vira `x.map some ++ [none]` (máquina do construtor,
>   `3L + 4` passos);
> * `direitaFita_TM2 M₂`: a fita vira o candidato `cand (buscaPar f)`, em `Option`;
> * `parDaFita M₂`: o par `(codificaSoFormula f, cand (buscaPar f))` na codificação
>   de `parListas`, pelo combinador de mesma entrada com código de dois símbolos;
> * `reconhecedor_correto`: o bit do comparador é exatamente `reconhecePHP f`, para
>   toda fórmula;
> * ★ `reconhecePHP_TM2 M₂ : TM2ComputableInPolyTime codificaSoFormula codificaSaida
>   reconhecePHP`.
>
> A única hipótese é `M₂ : TM2ComputableInPolyTime entradaPHP id negativosComFinal`
> (a máquina dos negativos, construída em `NegativosTM2`/`Reset`/`Copia`).
>
> Leitura franca: o reconhecedor separa a família PHP pela escrita exata; com
> `decideSAT_de_reconhecePHP` a resposta positiva dá `decideSAT = false`. Não decide
> fórmula fora da família; `AFronteira` segue [OPEN].

**def** `Fronteira418.esquerda`

> A fita em `Option`, seguida do separador `none`.

```lean
def esquerda (x : List Simbolo) : List (Option Simbolo) := x.map some ++ [none]
```

**inductive** `Fronteira418.EsqLabel`

> Rótulos da máquina da metade esquerda.

```lean
inductive EsqLabel
  | move | pushNone | emit | push (s : Simbolo) | halt
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.esqProgram`

> Estaciona a entrada, escreve `none` e devolve a entrada por cima, em `some`.

```lean
def esqProgram : CLRS.Chapter34.Turing.PolyBuilder.Program Simbolo (Option Simbolo) where
  Label := EsqLabel
  main := .move
  op
    | .move => .moveInputWork₁ .pushNone (fun _ => .move)
    | .pushNone => .pushOutput none .emit
    | .emit => .popWork₁ .halt .push
    | .push s => .pushOutput (some s) .emit
    | .halt => .halt
```

**def** `Fronteira418.esqCfg`

> Configuração da máquina da metade esquerda.

```lean
def esqCfg (l : EsqLabel) (b1 : Option Simbolo) (inp : List Simbolo)
    (out : List (Option Simbolo)) (w1 : List Simbolo) :
    CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg esqProgram where
  label := some l
  buffer₁ := b1
  buffer₂ := none
  test := false
  input := inp
  output := out
  work₁ := w1
  work₂ := []
  counter₁ := []
  counter₂ := []
  counter₃ := []
```

**abbrev** `Fronteira418.esqAvanca`

> Um passo da máquina da metade esquerda.

```lean
abbrev esqAvanca : Option (CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg esqProgram) →
    Option (CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg esqProgram) :=
  flip Option.bind (CLRS.Chapter34.Turing.PolyBuilder.step esqProgram)
```

**theorem** `Fronteira418.esq_itera` (proof elided · prova elidida)

```lean
theorem esq_itera {m n : ℕ}
    {a b c : Option (CLRS.Chapter34.Turing.PolyBuilder.BuilderCfg esqProgram)}
    (h1 : esqAvanca^[m] a = b) (h2 : esqAvanca^[n] b = c) : esqAvanca^[n + m] a = c := …
```

**theorem** `Fronteira418.esq_move` (proof elided · prova elidida)

```lean
theorem esq_move (inp : List Simbolo) : ∀ (b1 : Option Simbolo) (moved : List Simbolo),
    esqAvanca^[inp.length + 1] (some (esqCfg .move b1 inp [] moved)) =
      some (esqCfg .pushNone none [] [] (inp.reverse ++ moved)) := …
```

**theorem** `Fronteira418.esq_emit` (proof elided · prova elidida)

```lean
theorem esq_emit (w : List Simbolo) : ∀ (b1 : Option Simbolo) (out : List (Option Simbolo)),
    esqAvanca^[2 * w.length + 1] (some (esqCfg .emit b1 [] out w)) =
      some (esqCfg .halt none [] (w.reverse.map some ++ out) []) := …
```

**def** `Fronteira418.esqSteps`

> Passos da metade esquerda.

```lean
def esqSteps (x : List Simbolo) : ℕ := 3 * x.length + 4
```

**theorem** `Fronteira418.esq_execucao` (proof elided · prova elidida)

```lean
theorem esq_execucao (x : List Simbolo) :
    esqAvanca^[esqSteps x] (some (CLRS.Chapter34.Turing.PolyBuilder.initialCfg esqProgram x)) =
      some (CLRS.Chapter34.Turing.PolyBuilder.haltCfg esqProgram (esquerda x)) := …
```

**theorem** `Fronteira418.esq_builderOutputs` (proof elided · prova elidida)

```lean
theorem esq_builderOutputs :
    CLRS.Chapter34.Turing.PolyBuilder.BuilderOutputs esqProgram esquerda esqSteps := …
```

**def** `Fronteira418.esq_polyBound`

```lean
noncomputable def esq_polyBound : CLRS.Chapter34.Turing.PolyBuilder.PolyBound esqSteps where
  polynomial := 3 * Polynomial.X + 4
  bound x := by
    simp [esqSteps, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
```

**def** `Fronteira418.esquerda_TM2`

> A metade esquerda no contrato polinomial do Mathlib.

```lean
noncomputable def esquerda_TM2 : Turing.TM2ComputableInPolyTime id id esquerda :=
  CLRS.Chapter34.Turing.PolyBuilder.ComputableInPolyTime esqProgram esquerda esqSteps
    (CLRS.Chapter34.Turing.PolyBuilder.Outputs.of_builder_run esq_builderOutputs)
    esq_polyBound
```

**def** `Fronteira418.esquerdaFita_TM2`

> A metade esquerda com a entrada pública da fórmula.

```lean
noncomputable def esquerdaFita_TM2 :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => esquerda (codificaSoFormula f)) where
  tm := esquerda_TM2.tm
  inputAlphabet := esquerda_TM2.inputAlphabet
  outputAlphabet := esquerda_TM2.outputAlphabet
  time := esquerda_TM2.time
  outputsFun f := esquerda_TM2.outputsFun (codificaSoFormula f)
```

**def** `Fronteira418.candidatoPHP`

> O candidato PHP de um par.

```lean
def candidatoPHP (q : ℕ × ℕ) : List Simbolo := positivosPar q ++ negativosComFinal q
```

**def** `Fronteira418.direitaFita_TM2`

> Leitura de `(p, b)`, montagem do candidato e passagem a `Option`, numa TM2.

```lean
noncomputable def direitaFita_TM2
    (M₂ : Turing.TM2ComputableInPolyTime entradaPHP id negativosComFinal) :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => (candidatoPHP (buscaPar f)).map some) :=
  let A := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    buscaPar_TM2 (montaCandidatoPHP M₂))
  let B := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch A
    (CLRS.Chapter34.Turing.PolyBuilder.listMap_computableInPolyTime
      (some : Simbolo → Option Simbolo)))
  { tm := B.tm
    inputAlphabet := B.inputAlphabet
    outputAlphabet := B.outputAlphabet
    time := B.time
    outputsFun := fun f => B.outputsFun f }
```

**def** `Fronteira418.opcaoPar`

> Código de dois símbolos para `Option Simbolo` (nove valores, nove pares).

```lean
def opcaoPar : Option Simbolo →
    CLRS.Chapter34.Turing.PolyBuilder.UnaryFrameSym ×
      CLRS.Chapter34.Turing.PolyBuilder.UnaryFrameSym
  | none => (.frameEnd, .frameEnd)
  | some s => simboloPar s
```

**def** `Fronteira418.opcaoDePar`

> O decodificador.

```lean
def opcaoDePar : CLRS.Chapter34.Turing.PolyBuilder.UnaryFrameSym →
    CLRS.Chapter34.Turing.PolyBuilder.UnaryFrameSym → Option Simbolo
  | .frameEnd, .frameEnd => none
  | a, b => some (simboloDePar a b)
```

**theorem** `Fronteira418.opcaoDePar_opcaoPar` (proof elided · prova elidida)

```lean
theorem opcaoDePar_opcaoPar (o : Option Simbolo) :
    opcaoDePar (opcaoPar o).1 (opcaoPar o).2 = o := …
```

**def** `Fronteira418.parDaFita`

> O par `(fita, candidato)` na codificação de `parListas`, numa TM2.

```lean
noncomputable def parDaFita
    (M₂ : Turing.TM2ComputableInPolyTime entradaPHP id negativosComFinal) :
    Turing.TM2ComputableInPolyTime codificaSoFormula
      (fun p : List Simbolo × List Simbolo => parListas Simbolo p.1 p.2)
      (fun f => (codificaSoFormula f, candidatoPHP (buscaPar f))) :=
  let C := CLRS.Chapter34.Turing.PolyBuilder.fixedPairSameInputConcat_computableInPolyTime
    opcaoPar opcaoDePar opcaoDePar_opcaoPar esquerdaFita_TM2 (direitaFita_TM2 M₂)
  { tm := C.tm
    inputAlphabet := C.inputAlphabet
    outputAlphabet := C.outputAlphabet
    time := C.time
    outputsFun := fun f => C.outputsFun f }
```

**theorem** `Fronteira418.buscaPar_menor` (proof elided · prova elidida)

> Se a fórmula é o candidato do par lido, o par lido tem `b < p`.

```lean
theorem buscaPar_menor (f : List (List (ℕ × Bool)))
    (h : aFormulaNaFita (phpCNF (buscaPar f).1 (buscaPar f).2) = f) :
    (buscaPar f).2 < (buscaPar f).1 := …
```

**theorem** `Fronteira418.reconhecedor_correto` (proof elided · prova elidida)

> ★ Para toda fórmula, comparar a fita com o candidato do par lido é reconhecer a
> família PHP.

```lean
theorem reconhecedor_correto (f : List (List (ℕ × Bool))) :
    decide (codificaSoFormula f = candidatoPHP (buscaPar f)) = reconhecePHP f := …
```

**def** `Fronteira418.reconhecePHP_TM2`

> ★★ O reconhecedor PHP na fita, no contrato polinomial do Mathlib, dada a máquina
> dos negativos.

```lean
noncomputable def reconhecePHP_TM2
    (M₂ : Turing.TM2ComputableInPolyTime entradaPHP id negativosComFinal) :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida reconhecePHP :=
  let R := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (parDaFita M₂) (listEq_computableInPolyTime Simbolo))
  { tm := R.tm
    inputAlphabet := R.inputAlphabet
    outputAlphabet := R.outputAlphabet
    time := R.time
    outputsFun := fun f => by
      have h := R.outputsFun f
      rw [← reconhecedor_correto f]
      exact h }
```

**theorem** `Fronteira418.reconhecePHP_TM2_sem_falso_positivo` (proof elided · prova elidida)

> A resposta positiva da máquina é o bit público `decideSAT = false`.

```lean
theorem reconhecePHP_TM2_sem_falso_positivo (f : List (List (ℕ × Bool)))
    (h : reconhecePHP f = true) : decideSAT f = false := …
```

### `TGLExt.Residuo418.ActualSteps` · v419 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/ActualSteps.lean)

> Lower bounds for actual Mathlib TM2 executions of the fixed exhaustive
>     reader, with the exact PR encoding and its identity alphabet maps.
>     No lower bound on a different machine is asserted.

**abbrev** `ActualSteps418.Formula`

```lean
abbrev Formula := List (List (ℕ × Bool))
```

**abbrev** `ActualSteps418.machine`

```lean
abbrev machine := Turing.TM2.step decM
```

**def** `ActualSteps418.Prefix`

> Some real prefix of the deterministic computation is at least this long.

```lean
def Prefix (a : Cf) (n : ℕ) : Prop :=
  ∃ b : Cf, ∃ h : EvalsTo machine a (some b), n ≤ h.steps
```

**theorem** `ActualSteps418.start` (proof elided · prova elidida)

```lean
theorem start (a : Cf) : Prefix a 0 := …
```

**theorem** `ActualSteps418.join` (proof elided · prova elidida)

```lean
theorem join {a b : Cf} {n p : ℕ} (h : Runs p a b) (q : Prefix b n) :
    Prefix a n := …
```

**theorem** `ActualSteps418.charge` (proof elided · prova elidida)

> A change of control label costs at least one actual step even if the
>     inherited proof of reachability provides only an upper bound.

```lean
theorem charge {a b : Cf} {n p : ℕ} (h : Runs p a b) (hne : a.l ≠ b.l)
    (q : Prefix b n) : Prefix a (n+1) := …
```

**theorem** `ActualSteps418.long_search` (proof elided · prova elidida)

```lean
theorem long_search (f : Formula) (hu : ¬ satisfazivel f) (L n : ℕ) :
    ∀ (d : List Bool) (sg : Bool), d.length = L → val d + n = 2^L →
    Prefix (cf .dec none none sg false (verificaNaFita f d)
      [Simbolo.sep] (codificaFormula f).reverse [] d) n := …
```

**theorem** `ActualSteps418.exponential_prefix` (proof elided · prova elidida)

```lean
theorem exponential_prefix (f : Formula) (hu : ¬ satisfazivel f) :
    Prefix (Turing.initList decTM (codificaSoFormula f)) (2^(codificaSoFormula f).length) := …
```

**theorem** `ActualSteps418.prefix_le_halt` (proof elided · prova elidida)

```lean
theorem prefix_le_halt {a b : Cf} {n : ℕ} (q : Prefix a n) (stop : machine b = none)
    (run : EvalsTo machine a (some b)) : n ≤ run.steps := …
```

**theorem** `ActualSteps418.actual_lower` (proof elided · prova elidida)

```lean
theorem actual_lower (f : Formula) (hu : ¬ satisfazivel f) (out : List Bool)
    (run : EvalsTo machine (Turing.initList decTM (codificaSoFormula f))
      (some (Turing.haltList decTM out))) :
    2^(codificaSoFormula f).length ≤ run.steps := …
```

**theorem** `ActualSteps418.paid_lower` (proof elided · prova elidida)

```lean
theorem paid_lower (f : Formula) (hu : ¬ satisfazivel f) (out : List Bool) (bound : ℕ)
    (run : Turing.TM2OutputsInTime decTM (codificaSoFormula f) (some out) bound) :
    2^(codificaSoFormula f).length ≤ bound := …
```

**theorem** `ActualSteps418.actual_sandwich` (proof elided · prova elidida)

```lean
theorem actual_sandwich (f : Formula) (hu : ¬ satisfazivel f) :
    ∃ run : EvalsTo machine (Turing.initList decTM (codificaSoFormula f))
      (some (Turing.haltList decTM [decideSAT f])),
      2^(codificaSoFormula f).length ≤ run.steps ∧
      run.steps ≤ tempo (codificaSoFormula f).length := …
```

**def** `ActualSteps418.conflict`

```lean
def conflict (i : ℕ) : Formula := [[(i,true)],[(i,false)]]
```

**theorem** `ActualSteps418.conflict_unsat` (proof elided · prova elidida)

```lean
theorem conflict_unsat (i : ℕ) : ¬ satisfazivel (conflict i) := …
```

**theorem** `ActualSteps418.conflict_length` (proof elided · prova elidida)

```lean
theorem conflict_length (i : ℕ) :
    (codificaSoFormula (conflict i)).length = 2*i+6 := …
```

**theorem** `ActualSteps418.polynomial_small` (proof elided · prova elidida)

```lean
theorem polynomial_small (p : Polynomial ℕ) :
    (fun n : ℕ => ((p.eval n : ℕ) : ℝ)) =o[atTop] (fun n => (2:ℝ)^n) := …
```

**theorem** `ActualSteps418.polynomial_loses` (proof elided · prova elidida)

```lean
theorem polynomial_loses (p : Polynomial ℕ) :
    ∃ m : ℕ, ∀ n ≥ m, p.eval n < 2^n := …
```

**theorem** `ActualSteps418.no_polynomial_clock` (proof elided · prova elidida)

```lean
theorem no_polynomial_clock (p : Polynomial ℕ) :
    ¬ (∀ f : Formula, Nonempty (Turing.TM2OutputsInTime decTM (codificaSoFormula f)
      (some (codificaSaida (decideSAT f))) (p.eval (codificaSoFormula f).length))) := …
```

**theorem** `ActualSteps418.distinct_presentation` (proof elided · prova elidida)

> A polynomial decider would need a different machine or alphabet maps
>     from the data of this fixed exhaustive decider.

```lean
theorem distinct_presentation
    (M : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    M.toTM2ComputableAux ≠ oDecisorExaustivo.toTM2ComputableAux := …
```

### `TGLExt.Residuo418.Basin` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Basin.lean)

**abbrev** `Basin418.Formula`

```lean
abbrev Formula := List (List (ℕ × Bool))
```

**abbrev** `Basin418.Solver`

```lean
abbrev Solver := Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT
```

**def** `Basin418.lengthIn`

```lean
def lengthIn (f : Formula) := (codificaSoFormula f).length
```

**def** `Basin418.field`

```lean
def field (t : ℕ) (z : ℕ → ℕ) := (range t).image z
```

**def** `Basin418.visits`

```lean
def visits (t : ℕ) (z : ℕ → ℕ) (a : ℕ) := ((range t).filter (fun k => z k = a)).card
```

**theorem** `Basin418.field_le` (proof elided · prova elidida)

```lean
theorem field_le (t : ℕ) (z : ℕ → ℕ) : (field t z).card ≤ t := …
```

**theorem** `Basin418.visits_le` (proof elided · prova elidida)

```lean
theorem visits_le (t : ℕ) (z : ℕ → ℕ) (a : ℕ) : visits t z a ≤ t := …
```

**theorem** `Basin418.time_mass` (proof elided · prova elidida)

```lean
theorem time_mass (t : ℕ) (z : ℕ → ℕ) :
    (∑ a ∈ field t z, visits t z a) = t := …
```

**theorem** `Basin418.time_product` (proof elided · prova elidida)

```lean
theorem time_product (t : ℕ) (z : ℕ → ℕ) (b r : ℕ)
    (hb : (field t z).card ≤ b) (hr : ∀ a ∈ field t z, visits t z a ≤ r) :
    t ≤ b*r := …
```

**theorem** `Basin418.one_site` (proof elided · prova elidida)

```lean
theorem one_site (t : ℕ) :
    (field (t+1) (fun _ => 0)).card = 1 ∧ visits (t+1) (fun _ => 0) 0 = t+1 := …
```

**def** `Basin418.ticks`

```lean
def ticks (h : Solver) (f : Formula) := (h.outputsFun f).toEvalsTo.steps
```

**def** `Basin418.trace`

```lean
def trace (h : Solver) (f : Formula) (k : ℕ) : Option h.tm.Cfg :=
  (fun o : Option h.tm.Cfg => o.bind h.tm.step)^[k]
    (some (Turing.initList h.tm ((codificaSoFormula f).map h.inputAlphabet.invFun)))
```

**theorem** `Basin418.exact_end` (proof elided · prova elidida)

```lean
theorem exact_end (h : Solver) (f : Formula) :
    trace h f (ticks h f) =
      some (Turing.haltList h.tm ((codificaSaida (decideSAT f)).map h.outputAlphabet.invFun)) := …
```

**theorem** `Basin418.live` (proof elided · prova elidida)

```lean
theorem live (h : Solver) (f : Formula) (k : ℕ) (hk : k ≤ ticks h f) :
    ∃ c, trace h f k = some c := …
```

**abbrev** `Basin418.Lens`

```lean
abbrev Lens := ∀ h : Solver, Formula → h.tm.Cfg → ℕ
```

**def** `Basin418.position`

```lean
def position (lens : Lens) (h : Solver) (f : Formula) (k : ℕ) : ℕ :=
  ((trace h f k).map (lens h f)).getD 0
```

**def** `Basin418.inputHeight`

```lean
def inputHeight : Lens := fun h _ c => (c.stk h.tm.k₀).length
```

**def** `Basin418.boundedField`

```lean
def boundedField (lens : Lens) : Prop :=
  ∃ (h : Solver) (p q : Polynomial ℕ), ∀ f : Formula,
    (field (ticks h f) (position lens h f)).card ≤ p.eval (lengthIn f) ∧
    ∀ a ∈ field (ticks h f) (position lens h f),
      visits (ticks h f) (position lens h f) a ≤ q.eval (lengthIn f)
```

**theorem** `Basin418.frontier_iff` (proof elided · prova elidida)

```lean
theorem frontier_iff (lens : Lens) : AFronteira ↔ boundedField lens := …
```

**theorem** `Basin418.height_iff` (proof elided · prova elidida)

```lean
theorem height_iff : AFronteira ↔ boundedField inputHeight := …
```

**def** `Basin418.returns`

```lean
def returns (t : ℕ) (z : ℕ → ℕ) := ∑ a ∈ field t z, (visits t z a - 1)
```

**theorem** `Basin418.first_and_returns` (proof elided · prova elidida)

```lean
theorem first_and_returns (t : ℕ) (z : ℕ → ℕ) :
    t = (field t z).card + returns t z := …
```

**theorem** `Basin418.injective_visits` (proof elided · prova elidida)

```lean
theorem injective_visits (t r : ℕ) (z ticket : ℕ → ℕ)
    (small : ∀ i < t, ticket i < r)
    (sep : ∀ i < t, ∀ j < t, z i = z j → ticket i = ticket j → i = j)
    (a : ℕ) : visits t z a ≤ r := …
```

**theorem** `Basin418.local_ticket_suffices` (proof elided · prova elidida)

```lean
theorem local_ticket_suffices (lens : Lens) (g : Solver) (p q : Polynomial ℕ)
    (ticket : Formula → ℕ → ℕ)
    (space : ∀ f, (field (ticks g f) (position lens g f)).card ≤ p.eval (lengthIn f))
    (small : ∀ f, ∀ i < ticks g f, ticket f i < q.eval (lengthIn f))
    (sep : ∀ f, ∀ i < ticks g f, ∀ j < ticks g f, position lens g f i = position lens g f j →
      ticket f i = ticket f j → i = j) : AFronteira := …
```

### `TGLExt.Residuo418.Cases` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Cases.lean)

**theorem** `Basin418.block_reference` (proof elided · prova elidida)

```lean
theorem block_reference (n j : Nat) (a : 2 ≤ j) : reference (difficult n) j = true := …
```

**theorem** `Basin418.stripes` (proof elided · prova elidida)

```lean
theorem stripes (n : Nat) (v : Word) (a : ∀ j, 2 ≤ j → v j = true) :
    (recolor v (difficult n)).all (safe 2 stripe) = true := …
```

**theorem** `Basin418.stripe_after` (proof elided · prova elidida)

```lean
theorem stripe_after (n : Nat) :
    (orient (difficult n)).all (safe 2 stripe) = true := …
```

**theorem** `Basin418.one_after` (proof elided · prova elidida)

```lean
theorem one_after (n : Nat) : low [] (peeled (orient (difficult n))) := …
```

**def** `Basin418.evenTriple`

```lean
def evenTriple (s : Bool) : Clause := [(0,s),(2,s),(4,s)]
```

**def** `Basin418.hard`

```lean
def hard (n : Nat) : Formula := evenTriple true :: evenTriple false :: difficult n
```

**theorem** `Basin418.unchanged` (proof elided · prova elidida)

```lean
theorem unchanged (n : Nat) : peeled (orient (hard n)) = orient (hard n) := …
```

**theorem** `Basin418.twice` (proof elided · prova elidida)

```lean
theorem twice (v : Word) (f : Formula) : recolor v (recolor v f) = f := …
```

**theorem** `Basin418.hard_bill` (proof elided · prova elidida)

```lean
theorem hard_bill (n : Nat) (fee : Nat → Nat) :
    unary (hard n) = 9*n*n+17*n+36 ∧ ¬ finiteSAT (hard n) ∧
    2^n ≤ payment fee (peeled (orient (hard n))) + 1 := …
```

### `TGLExt.Residuo418.ClockStar` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/ClockStar.lean)

**def** `Basin418.commonBit`

```lean
def commonBit (a b : Bool) := readVerb (codeAmp (andAngle a b))
```

**def** `Basin418.oddBit`

```lean
def oddBit (a b : Bool) := readVerb (codeAmp (transportedAngle a b))
```

**theorem** `Basin418.star_and_difference` (proof elided · prova elidida)

```lean
theorem star_and_difference (a b : Bool) :
    commonBit a b = joint (encode a b) ∧
    (a || b) = (commonBit a b || oddBit a b) ∧
    ((a || b) = commonBit a b ↔ oddBit a b = false) ∧
    (oddBit a b = false ↔ a = b) := …
```

**def** `Basin418.face`

```lean
def face (i : Nat) (f : Exist418.Formula) (b : Bool) := readName (fixAt i b f)
```

**theorem** `Basin418.existence_bit` (proof elided · prova elidida)

```lean
theorem existence_bit (i : Nat) (f : Exist418.Formula) :
    readName f = (face i f false || face i f true) := …
```

**theorem** `Basin418.star_decides_iff` (proof elided · prova elidida)

```lean
theorem star_decides_iff (i : Nat) (f : Exist418.Formula) :
    readName f = commonBit (face i f false) (face i f true) ↔
    oddBit (face i f false) (face i f true) = false := …
```

**theorem** `Basin418.before_reading` (proof elided · prova elidida)

```lean
theorem before_reading (i : Nat) (f : Exist418.Formula) (e : matchPair i f) :
    oddBit (face i f false) (face i f true) = false ∧
    readName f = joint (encode (face i f false) (face i f true)) ∧
    readName f = face i f false := …
```

**theorem** `Basin418.single_literal` (proof elided · prova elidida)

```lean
theorem single_literal :
    ¬ matchPair 0 [[(0,true)]] ∧
    (fixAt 0 false [[(0,true)]] = [[]]) ∧ (fixAt 0 true [[(0,true)]] = []) := …
```

### `TGLExt.Residuo418.Cut` · v419 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Cut.lean)

**abbrev** `Basin418.Side`

```lean
abbrev Side (n : ℕ) := Fin n → Bool
```

**def** `Basin418.legal`

```lean
def legal (y : Side n) := ∀ i j, y i = false → y j = false → i = j
```

**def** `Basin418.accepts`

```lean
def accepts (x y : Side n) := legal y ∧ ∀ i, x i = true ∨ y i = true
```

**def** `Basin418.hole`

```lean
def hole (i : Fin n) : Side n := fun j => !(j == i)
```

**def** `Basin418.allOn`

```lean
def allOn (n : ℕ) : Side n := fun _ => true
```

**theorem** `Basin418.hole_reads` (proof elided · prova elidida)

```lean
theorem hole_reads (x : Side n) (i : Fin n) : accepts x (hole i) ↔ x i = true := …
```

**theorem** `Basin418.maximum_row` (proof elided · prova elidida)

```lean
theorem maximum_row (y : Side n) :
    ((∃ x : Side n, accepts x y) ↔ accepts (allOn n) y) ∧
    (accepts (allOn n) y ↔ legal y) := …
```

**def** `Basin418.kernelCut`

```lean
def kernelCut (n : ℕ) : Matrix (Side n) (Side n) ℚ :=
  Matrix.of fun x y => if accepts x y then 1 else 0
```

**theorem** `Basin418.rows_distinct` (proof elided · prova elidida)

```lean
theorem rows_distinct (n : ℕ) : Function.Injective (fun x => kernelCut n x) := …
```

**theorem** `Basin418.many_images` (proof elided · prova elidida)

```lean
theorem many_images (n : ℕ) :
    (Finset.univ.image fun x => kernelCut n x).card = 2^n := …
```

**def** `Basin418.sample`

```lean
def sample : Option (Fin n) → Side n
  | none => allOn n
  | some i => hole i
```

**theorem** `Basin418.code_exists` (proof elided · prova elidida)

```lean
theorem code_exists (y : Side n) (h : legal y) : ∃ k, sample k = y := …
```

**def** `Basin418.leftFactor`

```lean
def leftFactor (n : ℕ) : Matrix (Side n) (Option (Fin n)) ℚ :=
  Matrix.of fun x k => kernelCut n x (sample k)
```

**def** `Basin418.rightFactor`

```lean
def rightFactor (n : ℕ) : Matrix (Option (Fin n)) (Side n) ℚ :=
  Matrix.of fun k y => if h : legal y then
    (if k = (code_exists y h).choose then 1 else 0) else 0
```

**theorem** `Basin418.factorized` (proof elided · prova elidida)

```lean
theorem factorized (n : ℕ) : kernelCut n = leftFactor n * rightFactor n := …
```

**theorem** `Basin418.small_rank` (proof elided · prova elidida)

```lean
theorem small_rank (n : ℕ) : (kernelCut n).rank ≤ n+1 := …
```

**theorem** `Basin418.three_measures` (proof elided · prova elidida)

```lean
theorem three_measures (n : ℕ) :
    (Finset.univ.image fun x => kernelCut n x).card = 2^n ∧
    (kernelCut n).rank ≤ n+1 ∧
    ∀ y : Side n, (∃ x, accepts x y) ↔ accepts (allOn n) y := …
```

### `TGLExt.Residuo418.Diagonal` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Diagonal.lean)

**def** `Basin418.deviation`

```lean
def deviation (a b : H →L[ℂ] H) : H := J (a (J (b Ω))) - b (J (a Ω))
```

**theorem** `Basin418.expand` (proof elided · prova elidida)

```lean
theorem expand (a b : H →L[ℂ] H) :
    deviation J Ω (a+b) (a+b) =
      deviation J Ω a a + deviation J Ω a b + deviation J Ω b a + deviation J Ω b b := …
```

**theorem** `Basin418.left_scale` (proof elided · prova elidida)

```lean
theorem left_scale (a b : H →L[ℂ] H) :
    deviation J Ω (Complex.I • a) b = (-Complex.I) • deviation J Ω a b := …
```

**theorem** `Basin418.right_scale` (proof elided · prova elidida)

```lean
theorem right_scale (a b : H →L[ℂ] H) :
    deviation J Ω a (Complex.I • b) = Complex.I • deviation J Ω a b := …
```

**def** `Basin418.fixedDiagonal`

```lean
def fixedDiagonal : Prop := ∀ a ∈ M, J (a (J (a Ω))) = a (J (a Ω))
```

**theorem** `Basin418.polarize` (proof elided · prova elidida)

```lean
theorem polarize (d : fixedDiagonal M J Ω) :
    ∀ a ∈ M, ∀ b ∈ M, J (a (J (b Ω))) = b (J (a Ω)) := …
```

**def** `Basin418.commutesOnSpace`

```lean
def commutesOnSpace : Prop :=
  ∀ a ∈ M, ∀ b ∈ M, ∀ x : H, J (a (J (b x))) = b (J (a (J x)))
```

**theorem** `Basin418.diagonal_criterion` (proof elided · prova elidida)

```lean
theorem diagonal_criterion
    (hd : DenseRange (fun b : M => (b : H →L[ℂ] H) Ω)) (hΩ : J Ω = Ω) :
    commutesOnSpace M J ↔ fixedDiagonal M J Ω := …
```

### `TGLExt.Residuo418.Fee` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Fee.lean)

**def** `Basin418.sizeC`

```lean
def sizeC (c : Clause) := (c.map fun p => p.1+1).sum
```

**theorem** `Basin418.cut_length` (proof elided · prova elidida)

```lean
theorem cut_length (s : List Nat) (c : Clause) : sizeC (cut s c) ≤ sizeC c := …
```

**theorem** `Basin418.drop_bound` (proof elided · prova elidida)

```lean
theorem drop_bound (s : List Nat) (f : Formula) : unary (dropVars s f) ≤ unary f := …
```

**theorem** `Basin418.restrict_bound` (proof elided · prova elidida)

```lean
theorem restrict_bound (i : Nat) (b : Bool) (f : Formula) : unary (fixAt i b f) ≤ unary f := …
```

**def** `Basin418.scan`

```lean
def scan (m : Nat) := 8*(m+1)
```

**def** `Basin418.packBill`

```lean
def packBill : Nat → Formula → Nat
  | 0, _ => 0
  | k+1, f => scan (unary f) + match first f with
    | none => 0
    | some t => packBill k (dropVars t f)
```

**theorem** `Basin418.pack_paid` (proof elided · prova elidida)

```lean
theorem pack_paid (k m : Nat) (f : Formula) (h : unary f ≤ m) :
    packBill k f ≤ k*scan m := …
```

**def** `Basin418.walkBill`

```lean
def walkBill (fee : Nat → Nat) : List Nat → Formula → Nat
  | [], f => fee (unary f)
  | i::g, f => scan (unary f) +
      (walkBill fee g (fixAt i false f) + walkBill fee g (fixAt i true f))
```

**theorem** `Basin418.walk_paid` (proof elided · prova elidida)

```lean
theorem walk_paid (fee : Nat → Nat) (m B : Nat) (leaf : ∀ t ≤ m, fee t ≤ B)
    (g : List Nat) (f : Formula) (h : unary f ≤ m) :
    walkBill fee g f + scan m ≤ 2^g.length * (B + scan m) := …
```

**def** `Basin418.payment`

```lean
def payment (fee : Nat → Nat) (f : Formula) :=
  unary f + packBill (unary f) f + walkBill fee (guards f) f
```

**def** `Basin418.bound`

```lean
def bound (m B leaves : Nat) := m + m*scan m + leaves*(B+scan m)
```

**theorem** `Basin418.paid` (proof elided · prova elidida)

```lean
theorem paid (fee : Nat → Nat) (B : Nat) (f : Formula)
    (leaf : ∀ t ≤ unary f, fee t ≤ B) (h : List Nat) (ok : low h f) :
    payment fee f ≤ bound (unary f) B (2^(3*h.length)) := …
```

**theorem** `Basin418.log_paid` (proof elided · prova elidida)

```lean
theorem log_paid (fee : Nat → Nat) (B a : Nat) (f : Formula)
    (leaf : ∀ t ≤ unary f, fee t ≤ B) (h : List Nat) (ok : low h f)
    (sm : 2^h.length ≤ (unary f+1)^a) :
    payment fee f ≤ bound (unary f) B (((unary f+1)^a)^3) := …
```

### `TGLExt.Residuo418.Fold` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Fold.lean)

**def** `Basin418.remainderBit`

```lean
def remainderBit (a b : Bool) := xor a b
```

**theorem** `Basin418.one_bit` (proof elided · prova elidida)

```lean
theorem one_bit (a b : Bool) :
    ((a || b) = ((a && b) || remainderBit a b)) ∧
    ((a || b) = (a && b) ↔ remainderBit a b = false) ∧
    (remainderBit a b = false ↔ a = b) := …
```

**def** `Basin418.matchPair`

```lean
def matchPair (i : Nat) (f : Formula) :=
  orient (fixAt i false f) = orient (fixAt i true f)
```

**theorem** `Basin418.matched` (proof elided · prova elidida)

```lean
theorem matched (i : Nat) (f : Formula) (h : matchPair i f) :
    finiteSAT (fixAt i false f) ↔ finiteSAT (fixAt i true f) := …
```

**theorem** `Basin418.single_read` (proof elided · prova elidida)

```lean
theorem single_read (i : Nat) (f : Formula) (h : matchPair i f) :
    (finiteSAT f ↔ finiteSAT (fixAt i false f)) ∧
    (finiteSAT f ↔ finiteSAT (fixAt i false f) ∧ finiteSAT (fixAt i true f)) := …
```

**structure** `Basin418.Outcome`

```lean
structure Outcome where
  answer : Bool
  singles : Nat
  forks : Nat
  depth : Nat
  nodes : Nat
```

**def** `Basin418.oneChild`

```lean
def oneChild (a : Outcome) : Outcome :=
  ⟨a.answer,a.singles+1,a.forks,a.depth,a.nodes+1⟩
```

**def** `Basin418.bothChildren`

```lean
def bothChildren (a b : Outcome) : Outcome :=
  ⟨a.answer || b.answer,a.singles+b.singles,a.forks+b.forks+1,
   max a.depth b.depth + 1,a.nodes+b.nodes+1⟩
```

**def** `Basin418.folded`

```lean
def folded (leaf : Formula → Bool) : List Nat → Formula → Outcome
  | [], f => ⟨leaf f,0,0,0,1⟩
  | i::g, f =>
    let u := fixAt i false f
    let v := fixAt i true f
    if orient u = orient v then oneChild (folded leaf g u)
    else bothChildren (folded leaf g u) (folded leaf g v)
```

**theorem** `Basin418.fold_correct` (proof elided · prova elidida)

```lean
theorem fold_correct (leaf : Formula → Bool) (spec : exactLeaf leaf) (g : List Nat)
    (f : Formula) (h : low g f) : (folded leaf g f).answer = true ↔ finiteSAT f := …
```

**def** `Basin418.Account`

```lean
def Account (k : Nat) (a : Outcome) :=
  a.nodes = 2*a.forks+a.singles+1 ∧ a.depth ≤ k ∧
  a.forks+1 ≤ 2^a.depth ∧ a.nodes ≤ (k+1)*2^a.depth
```

**theorem** `Basin418.keep_account` (proof elided · prova elidida)

```lean
theorem keep_account (k : Nat) (a : Outcome) (h : Account k a) :
    Account (k+1) (oneChild a) := …
```

**theorem** `Basin418.split_account` (proof elided · prova elidida)

```lean
theorem split_account (k : Nat) (a b : Outcome) (ha : Account k a) (hb : Account k b) :
    Account (k+1) (bothChildren a b) := …
```

**theorem** `Basin418.fold_account` (proof elided · prova elidida)

```lean
theorem fold_account (leaf : Formula → Bool) (g : List Nat) (f : Formula) :
    Account g.length (folded leaf g f) := …
```

**theorem** `Basin418.fold_polynomial` (proof elided · prova elidida)

```lean
theorem fold_polynomial (leaf : Formula → Bool) (g : List Nat) (f : Formula) (a : Nat)
    (h : 2^(folded leaf g f).depth ≤ (unary f+1)^a) :
    (folded leaf g f).nodes ≤ (g.length+1)*(unary f+1)^a := …
```

### `TGLExt.Residuo418.Guard` · v419 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Guard.lean)

**def** `Basin418.cut`

```lean
def cut (h : List Nat) (c : Clause) := c.filter fun p => !(h.contains p.1)
```

**def** `Basin418.low`

```lean
def low (h : List Nat) (f : Formula) : Prop := ∀ c ∈ f, (cut h c).length ≤ 2
```

**def** `Basin418.dropVars`

```lean
def dropVars (t : List Nat) (f : Formula) := f.map (cut t)
```

**def** `Basin418.pending`

```lean
def pending (t h : List Nat) := h.filter fun i => !(t.contains i)
```

**def** `Basin418.first`

```lean
def first : Formula → Option (List Nat)
  | [] => none
  | (a::b::c::_):: _ => some [a.1,b.1,c.1]
  | _::f => first f
```

**theorem** `Basin418.nothing` (proof elided · prova elidida)

```lean
theorem nothing (f : Formula) (e : first f = none) : ∀ c ∈ f, c.length ≤ 2 := …
```

**theorem** `Basin418.picked` (proof elided · prova elidida)

```lean
theorem picked (f : Formula) (t : List Nat) (e : first f = some t) :
    ∃ a b c r, a::b::c::r ∈ f ∧ t = [a.1,b.1,c.1] := …
```

**theorem** `Basin418.cut_append` (proof elided · prova elidida)

```lean
theorem cut_append (s t : List Nat) (c : Clause) :
    cut (s++t) c = cut t (cut s c) := …
```

**theorem** `Basin418.cut_pending` (proof elided · prova elidida)

```lean
theorem cut_pending (s t : List Nat) (c : Clause) :
    cut (pending s t) (cut s c) = cut s (cut t c) := …
```

**theorem** `Basin418.remain_low` (proof elided · prova elidida)

```lean
theorem remain_low (s t : List Nat) (f : Formula) (h : low t f) :
    low (pending s t) (dropVars s f) := …
```

**theorem** `Basin418.filter_loss` (proof elided · prova elidida)

```lean
theorem filter_loss (s h : List Nat) (j : Nat) (hs : j ∈ s) (hj : j ∈ h) :
    (pending s h).length < h.length := …
```

**theorem** `Basin418.charge_hit` (proof elided · prova elidida)

```lean
theorem charge_hit (h s : List Nat) (f : Formula) (g : low h f) (e : first f = some s) :
    s.length = 3 ∧ (pending s h).length < h.length := …
```

**def** `Basin418.pack`

```lean
def pack : Nat → Formula → List Nat
  | 0, _ => []
  | k+1, f => match first f with
    | none => []
    | some s => s ++ pack k (dropVars s f)
```

**theorem** `Basin418.pack_small` (proof elided · prova elidida)

```lean
theorem pack_small (k : Nat) (f : Formula) (h : List Nat) (g : low h f) :
    (pack k f).length ≤ 3*h.length := …
```

**theorem** `Basin418.pack_low` (proof elided · prova elidida)

```lean
theorem pack_low (k : Nat) (f : Formula) (h : List Nat) (g : low h f) (l : h.length ≤ k) :
    low (pack k f) f := …
```

**def** `Basin418.guards`

```lean
def guards (f : Formula) := pack (unary f) f
```

**theorem** `Basin418.all_letters` (proof elided · prova elidida)

```lean
theorem all_letters (f : Formula) : low (List.range (unary f)) f := …
```

**theorem** `Basin418.guards_work` (proof elided · prova elidida)

```lean
theorem guards_work (f : Formula) : low (guards f) f := …
```

**theorem** `Basin418.near_optimal` (proof elided · prova elidida)

```lean
theorem near_optimal (f : Formula) (h : List Nat) (g : low h f) :
    (guards f).length ≤ 3*h.length := …
```

### `TGLExt.Residuo418.Join` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Join.lean)

**def** `Basin418.within`

```lean
def within (a b : Formula) := a.all fun c => b.contains c
```

**theorem** `Basin418.within_iff` (proof elided · prova elidida)

```lean
theorem within_iff (a b : Formula) : within a b = true ↔ a ⊆ b := …
```

**theorem** `Basin418.allow` (proof elided · prova elidida)

```lean
theorem allow (a b : Formula) (h : within a b = true) : finiteSAT b → finiteSAT a := …
```

**def** `Basin418.project`

```lean
def project (leaf : Formula → Bool) : List Nat → Formula → Outcome
  | [], f => ⟨leaf f,0,0,0,1⟩
  | i::g, f =>
    let u := fixAt i false f
    let v := fixAt i true f
    if orient u = orient v then oneChild (project leaf g u)
    else if within v u then oneChild (project leaf g v)
    else if within u v then oneChild (project leaf g u)
    else bothChildren (project leaf g u) (project leaf g v)
```

**theorem** `Basin418.project_correct` (proof elided · prova elidida)

```lean
theorem project_correct (leaf : Formula → Bool) (spec : exactLeaf leaf) (g : List Nat)
    (f : Formula) (h : low g f) : (project leaf g f).answer = true ↔ finiteSAT f := …
```

**theorem** `Basin418.project_account` (proof elided · prova elidida)

```lean
theorem project_account (leaf : Formula → Bool) (g : List Nat) (f : Formula) :
    Account g.length (project leaf g f) := …
```

**theorem** `Basin418.dominant` (proof elided · prova elidida)

```lean
theorem dominant (p : Formula) (n : Nat) (h : high p (n+1)) :
    within (fixAt (3*n+2) true (p ++ groups false (n+1)))
           (fixAt (3*n+2) false (p ++ groups false (n+1))) = true := …
```

**theorem** `Basin418.projected_nodes` (proof elided · prova elidida)

```lean
theorem projected_nodes (leaf : Formula → Bool) (b : Bool) (n : Nat)
    (p : Formula) (h : high p n) :
    (project leaf (select n) (p ++ groups b n)).nodes = n+1 := …
```

### `TGLExt.Residuo418.Limit` · v419 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Limit.lean)

**def** `Basin418.block`

```lean
def block (i : Nat) (b : Bool) : Clause :=
  [(3*i+2,b),(3*i+3,b),(3*i+4,b)]
```

**def** `Basin418.ports`

```lean
def ports (i : Nat) := [3*i+2,3*i+3,3*i+4]
```

**def** `Basin418.conflict`

```lean
def conflict : Formula :=
  [[(0,false),(1,false)],[(0,false),(1,true)],[(0,true),(1,false)],[(0,true),(1,true)]]
```

**def** `Basin418.difficult`

```lean
def difficult : Nat → Formula
  | 0 => conflict
  | i+1 => block i true :: block i false :: difficult i
```

**theorem** `Basin418.small_indices` (proof elided · prova elidida)

```lean
theorem small_indices (n : Nat) : ∀ c ∈ difficult n, ∀ p ∈ c, p.1 < 3*n+2 := …
```

**theorem** `Basin418.disjoint_old` (proof elided · prova elidida)

```lean
theorem disjoint_old (n : Nat) : dropVars (ports n) (difficult n) = difficult n := …
```

**theorem** `Basin418.minimum_large` (proof elided · prova elidida)

```lean
theorem minimum_large (n : Nat) (h : List Nat) (g : low h (difficult n)) : n ≤ h.length := …
```

**theorem** `Basin418.formula_cost` (proof elided · prova elidida)

```lean
theorem formula_cost (n : Nat) : unary (difficult n) = 9*n*n+17*n+16 := …
```

**theorem** `Basin418.impossible` (proof elided · prova elidida)

```lean
theorem impossible (n : Nat) : ¬ finiteSAT (difficult n) := …
```

**theorem** `Basin418.tree_min` (proof elided · prova elidida)

```lean
theorem tree_min (fee : Nat → Nat) (g : List Nat) (f : Formula) :
    2^g.length ≤ walkBill fee g f + 1 := …
```

**theorem** `Basin418.guard_limit` (proof elided · prova elidida)

```lean
theorem guard_limit (fee : Nat → Nat) (n : Nat) :
    ¬ finiteSAT (difficult n) ∧ unary (difficult n) = 9*n*n+17*n+16 ∧
    2^n ≤ payment fee (difficult n) + 1 := …
```

### `TGLExt.Residuo418.Meeting` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Meeting.lean)

**theorem** `Basin418.stack_and_time` (proof elided · prova elidida)

```lean
theorem stack_and_time (f : Formula) (hu : ¬ satisfazivel f) :
    (∀ k c, frame f k = some c → Space418.cells c ≤ 2 * lengthIn f + 1) ∧
    (∃ k c, k ≤ lengthIn f + 1 ∧ frame f k = some c ∧ Space418.cells c = 2 * lengthIn f) ∧
    ∃ run : EvalsTo delta (initial f) (some (Turing.haltList decTM [decideSAT f])),
      2 ^ lengthIn f ≤ visits run.steps (zone f) 1 ∧ 2 ^ lengthIn f ≤ run.steps := …
```

**theorem** `Basin418.one_leaf` (proof elided · prova elidida)

```lean
theorem one_leaf (n : ℕ) : low [] (Tail418.immediate n) := …
```

**theorem** `Basin418.same_input` (proof elided · prova elidida)

```lean
theorem same_input (n : ℕ) (s : ℝ) :
    let f := …
```

### `TGLExt.Residuo418.Mirror` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Mirror.lean)

**theorem** `Basin418.same_letter` (proof elided · prova elidida)

```lean
theorem same_letter (i : Nat) (p : Nat × Bool) : (conjLit i p).1 = p.1 := …
```

**theorem** `Basin418.same_size` (proof elided · prova elidida)

```lean
theorem same_size (i : Nat) (f : Formula) : unary (conjugate i f) = unary f := …
```

**theorem** `Basin418.same_low` (proof elided · prova elidida)

```lean
theorem same_low (i : Nat) (f : Formula) (h : List Nat) (a : low h (conjugate i f)) :
    low h f := …
```

**def** `Basin418.mirrored`

```lean
def mirrored (n : Nat) := conjugate 3 (difficult (n+1))
```

**theorem** `Basin418.fixed_block` (proof elided · prova elidida)

```lean
theorem fixed_block (n : Nat) : block 0 false ∈ difficult (n+1) := …
```

**theorem** `Basin418.misses_stripe` (proof elided · prova elidida)

```lean
theorem misses_stripe (n k : Nat) : (mirrored n).all (safe k stripe) = false := …
```

**theorem** `Basin418.same_residual` (proof elided · prova elidida)

```lean
theorem same_residual (n : Nat) : peeled (mirrored n) = mirrored n := …
```

**theorem** `Basin418.mirrored_gap` (proof elided · prova elidida)

```lean
theorem mirrored_gap (n : Nat) (fee : Nat → Nat) :
    (finiteSAT (mirrored n) ↔ finiteSAT (difficult (n+1))) ∧
    unary (mirrored n) = unary (difficult (n+1)) ∧
    guards (peeled (difficult (n+1))) = [] ∧
    2^(n+1) ≤ payment fee (peeled (mirrored n)) + 1 := …
```

### `TGLExt.Residuo418.NoTable` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/NoTable.lean)

**def** `Basin418.readName`

```lean
def readName (f : Formula) := tree smallRead (guards f) f
```

**def** `Basin418.reserveName`

```lean
def reserveName (f : Formula) := payment binaryReserve f
```

**theorem** `Basin418.binary_leaf` (proof elided · prova elidida)

```lean
theorem binary_leaf : exactLeaf smallRead := …
```

**theorem** `Basin418.reads_all` (proof elided · prova elidida)

```lean
theorem reads_all (f : Formula) : readName f = true ↔ satisfazivel f := …
```

**theorem** `Basin418.charge_mono` (proof elided · prova elidida)

```lean
theorem charge_mono (m n : Nat) (h : m ≤ n) : binaryReserve m ≤ binaryReserve n := …
```

**theorem** `Basin418.any_cover` (proof elided · prova elidida)

```lean
theorem any_cover (f : Formula) (h : List Nat) (ok : low h f) :
    reserveName f ≤ bound (unary f) (binaryReserve (unary f)) (2^(3*h.length)) := …
```

**theorem** `Basin418.logarithmic_cover` (proof elided · prova elidida)

```lean
theorem logarithmic_cover (f : Formula) (a : Nat) (h : List Nat) (ok : low h f)
    (small : 2^h.length ≤ (unary f+1)^a) :
    reserveName f ≤ bound (unary f) (binaryReserve (unary f)) (((unary f+1)^a)^3) := …
```

**theorem** `Basin418.one_port` (proof elided · prova elidida)

```lean
theorem one_port (f : Formula) (i : Nat) (h : low [i] f) :
    (guards f).length ≤ 3 ∧
    reserveName f ≤ bound (unary f) (binaryReserve (unary f)) 8 := …
```

**theorem** `Basin418.port_dense` (proof elided · prova elidida)

```lean
theorem port_dense (n : Nat) : low [n] (triples n) := …
```

**theorem** `Basin418.old_wall_removed` (proof elided · prova elidida)

```lean
theorem old_wall_removed (n : Nat) (hn : 2 ≤ n) :
    (readName (triples n) = true ↔ satisfazivel (triples n)) ∧
    2^(n-1) ≤ routeCharge (triples n) ∧ (guards (triples n)).length ≤ 3 ∧
    reserveName (triples n) ≤ bound (unary (triples n)) (binaryReserve (unary (triples n))) 8 := …
```

### `TGLExt.Residuo418.Orient` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Orient.lean)

**def** `Basin418.paint`

```lean
def paint (v : Word) (p : Nat × Bool) := (p.1, v p.1 == p.2)
```

**def** `Basin418.recolor`

```lean
def recolor (v : Word) (f : Formula) := f.map (List.map (paint v))
```

**def** `Basin418.convert`

```lean
def convert (v x : Word) : Word := fun i => v i == x i
```

**theorem** `Basin418.convert_back` (proof elided · prova elidida)

```lean
theorem convert_back (v x : Word) : convert v (convert v x) = x := …
```

**theorem** `Basin418.painted_clause` (proof elided · prova elidida)

```lean
theorem painted_clause (v x : Word) (c : Clause) :
    litOK (convert v x) (c.map (paint v)) = litOK x c := …
```

**theorem** `Basin418.painted_model` (proof elided · prova elidida)

```lean
theorem painted_model (v x : Word) (f : Formula) :
    model (recolor v f) (convert v x) ↔ model f x := …
```

**theorem** `Basin418.painted_name` (proof elided · prova elidida)

```lean
theorem painted_name (v : Word) (f : Formula) : finiteSAT (recolor v f) ↔ finiteSAT f := …
```

**def** `Basin418.refSign`

```lean
def refSign (i : Nat) : Clause → Bool
  | [] => true
  | p::c => if p.1 = i then p.2 else refSign i c
```

**def** `Basin418.reference`

```lean
def reference (f : Formula) : Word := fun i => refSign i f.flatten
```

**def** `Basin418.orient`

```lean
def orient (f : Formula) := recolor (reference f) f
```

**theorem** `Basin418.first_sign` (proof elided · prova elidida)

```lean
theorem first_sign (v : Word) (p : Nat × Bool) (c : Clause) (h : p ∈ c) :
    refSign p.1 (c.map (paint v)) = (v p.1 == refSign p.1 c) := …
```

**theorem** `Basin418.orient_invariant` (proof elided · prova elidida)

```lean
theorem orient_invariant (v : Word) (f : Formula) :
    orient (recolor v f) = orient f := …
```

**theorem** `Basin418.orient_flip` (proof elided · prova elidida)

```lean
theorem orient_flip (i : Nat) (f : Formula) : orient (conjugate i f) = orient f := …
```

**theorem** `Basin418.colors_size` (proof elided · prova elidida)

```lean
theorem colors_size (v : Word) (f : Formula) : unary (recolor v f) = unary f := …
```

**theorem** `Basin418.colors_low` (proof elided · prova elidida)

```lean
theorem colors_low (v : Word) (f : Formula) (h : List Nat) (a : low h f) :
    low h (recolor v f) := …
```

**theorem** `Basin418.cut_subset` (proof elided · prova elidida)

```lean
theorem cut_subset (x : Word) (f : Formula) (t : Nat) : findCut x f t ⊆ f := …
```

### `TGLExt.Residuo418.Pair` · v419 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Pair.lean)

**def** `Basin418.model`

```lean
def model (f : Formula) (x : Word) := ∀ c ∈ f, litOK x c = true
```

**theorem** `Basin418.name_iff` (proof elided · prova elidida)

```lean
theorem name_iff (f : Formula) : finiteSAT f ↔ ∃ x, model f x := …
```

**def** `Basin418.conjLit`

```lean
def conjLit (i : Nat) (p : Nat × Bool) := if p.1 = i then (i,!p.2) else p
```

**def** `Basin418.conjugate`

```lean
def conjugate (i : Nat) (f : Formula) := f.map (List.map (conjLit i))
```

**def** `Basin418.reverseAt`

```lean
def reverseAt (i : Nat) (x : Word) : Word := put x i (!x i)
```

**theorem** `Basin418.involutive` (proof elided · prova elidida)

```lean
theorem involutive (i : Nat) (f : Formula) : conjugate i (conjugate i f) = f := …
```

**theorem** `Basin418.swap_bit` (proof elided · prova elidida)

```lean
theorem swap_bit (i : Nat) (x : Word) (c : Clause) :
    litOK x (c.map (conjLit i)) = litOK (reverseAt i x) c := …
```

**theorem** `Basin418.conjugate_model` (proof elided · prova elidida)

```lean
theorem conjugate_model (i : Nat) (f : Formula) (x : Word) :
    model (conjugate i f) x ↔ model f (reverseAt i x) := …
```

**theorem** `Basin418.conjugate_iff` (proof elided · prova elidida)

```lean
theorem conjugate_iff (i : Nat) (f : Formula) : finiteSAT (conjugate i f) ↔ finiteSAT f := …
```

**def** `Basin418.hit`

```lean
def hit (i : Nat) (b : Bool) (c : Clause) := c.contains (i,b)
```

**def** `Basin418.fixAt`

```lean
def fixAt (i : Nat) (b : Bool) (f : Formula) :=
  (f.filter fun c => !(hit i b c)).map (cut [i])
```

**theorem** `Basin418.fixed_clause` (proof elided · prova elidida)

```lean
theorem fixed_clause (i : Nat) (b : Bool) (c : Clause) (x : Word) :
    litOK (put x i b) c = (hit i b c || litOK x (cut [i] c)) := …
```

**theorem** `Basin418.fix_model` (proof elided · prova elidida)

```lean
theorem fix_model (i : Nat) (b : Bool) (f : Formula) (x : Word) :
    model (fixAt i b f) x ↔ model f (put x i b) := …
```

**theorem** `Basin418.project_name` (proof elided · prova elidida)

```lean
theorem project_name (i : Nat) (f : Formula) :
    finiteSAT f ↔ finiteSAT (fixAt i false f) ∨ finiteSAT (fixAt i true f) := …
```

**theorem** `Basin418.opposite_faces` (proof elided · prova elidida)

```lean
theorem opposite_faces (i : Nat) (b : Bool) (f : Formula) (x : Word) :
    model (fixAt i b (conjugate i f)) x ↔ model (fixAt i (!b) f) x := …
```

**theorem** `Basin418.fix_low` (proof elided · prova elidida)

```lean
theorem fix_low (i : Nat) (b : Bool) (g : List Nat) (f : Formula)
    (h : low (i::g) f) : low g (fixAt i b f) := …
```

**def** `Basin418.tree`

```lean
def tree (leaf : Formula → Bool) : List Nat → Formula → Bool
  | [], f => leaf f
  | i::g, f => tree leaf g (fixAt i false f) || tree leaf g (fixAt i true f)
```

**def** `Basin418.exactLeaf`

```lean
def exactLeaf (leaf : Formula → Bool) :=
  ∀ f : Formula, (∀ c ∈ f, c.length ≤ 2) → (leaf f = true ↔ finiteSAT f)
```

**theorem** `Basin418.tree_ok` (proof elided · prova elidida)

```lean
theorem tree_ok (leaf : Formula → Bool) (spec : exactLeaf leaf) (g : List Nat) (f : Formula)
    (h : low g f) : tree leaf g f = true ↔ finiteSAT f := …
```

**theorem** `Basin418.total` (proof elided · prova elidida)

```lean
theorem total (leaf : Formula → Bool) (spec : exactLeaf leaf) (f : Formula) :
    tree leaf (guards f) f = true ↔ finiteSAT f := …
```

### `TGLExt.Residuo418.Peel` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Peel.lean)

**def** `Basin418.stripe`

```lean
def stripe (i : Nat) := i%2 == 0
```

**def** `Basin418.covered`

```lean
def covered (k : Nat) (x : Word) (c : Clause) : Bool :=
  c.any fun p => decide (k ≤ p.1) && (x p.1 == p.2)
```

**def** `Basin418.safe`

```lean
def safe (k : Nat) (x : Word) (c : Clause) : Bool :=
  covered k x c || (decide (c.length ≤ 2) && c.all fun p => decide (p.1 < k))
```

**def** `Basin418.residual`

```lean
def residual (k : Nat) (x : Word) (f : Formula) : Formula :=
  f.filter fun c => !(covered k x c)
```

**theorem** `Basin418.simultaneous` (proof elided · prova elidida)

```lean
theorem simultaneous (k : Nat) (x : Word) (f : Formula) (a : f.all (safe k x) = true) :
    (finiteSAT (residual k x f) ↔ finiteSAT f) ∧ low [] (residual k x f) := …
```

**def** `Basin418.findCut`

```lean
def findCut (x : Word) (f : Formula) : Nat → Formula
  | 0 => f
  | t+1 => if f.all (safe t x) then residual t x f else findCut x f t
```

**theorem** `Basin418.cut_exact` (proof elided · prova elidida)

```lean
theorem cut_exact (x : Word) (f : Formula) (t : Nat) :
    finiteSAT (findCut x f t) ↔ finiteSAT f := …
```

**theorem** `Basin418.finds_cut` (proof elided · prova elidida)

```lean
theorem finds_cut (x : Word) (f : Formula) (t k : Nat) (h : k < t)
    (a : f.all (safe k x) = true) : low [] (findCut x f t) := …
```

**theorem** `Basin418.cut_cost` (proof elided · prova elidida)

```lean
theorem cut_cost (x : Word) (f : Formula) (t : Nat) : unary (findCut x f t) ≤ unary f := …
```

**theorem** `Basin418.two_colors` (proof elided · prova elidida)

```lean
theorem two_colors (i : Nat) (b : Bool) : safe 2 stripe (block i b) = true := …
```

**theorem** `Basin418.all_blocks` (proof elided · prova elidida)

```lean
theorem all_blocks (n : Nat) : (difficult n).all (safe 2 stripe) = true := …
```

**def** `Basin418.peeled`

```lean
def peeled (f : Formula) := findCut stripe f (unary f + 1)
```

**theorem** `Basin418.peel_blocks` (proof elided · prova elidida)

```lean
theorem peel_blocks (n : Nat) : guards (peeled (difficult n)) = [] := …
```

### `TGLExt.Residuo418.Projected` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Residuo418/Projected.lean)

**def** `Basin418.projected`

```lean
def projected (f : Formula) := project smallRead (plan f) f
```

**def** `Basin418.projectedBill`

```lean
def projectedBill (f : Formula) :=
  (unary f+1)*scan (unary f)*8 + (projected f).nodes * (2 * perNode (unary f))
```

**theorem** `Basin418.every_formula` (proof elided · prova elidida)

```lean
theorem every_formula (f : Formula) : (projected f).answer = true ↔ satisfazivel f := …
```

**theorem** `Basin418.projected_bound` (proof elided · prova elidida)

```lean
theorem projected_bound (f : Formula) :
    (projected f).nodes = 2*(projected f).forks+(projected f).singles+1 ∧
    (projected f).nodes ≤ (3*unary f+1)*2^(projected f).depth := …
```

**theorem** `Basin418.projected_polynomial` (proof elided · prova elidida)

```lean
theorem projected_polynomial (f : Formula) (a : Nat)
    (h : 2^(projected f).depth ≤ (unary f+1)^a) :
    projectedBill f ≤ (unary f+1)*scan (unary f)*8 +
      ((3*unary f+1)*(unary f+1)^a) * (2 * perNode (unary f)) := …
```

**theorem** `Basin418.linear_twins` (proof elided · prova elidida)

```lean
theorem linear_twins (b : Bool) (n : Nat) :
    (projected (groups b n)).nodes = n+1 := …
```

**theorem** `Basin418.projection_saves` (proof elided · prova elidida)

```lean
theorem projection_saves (n : Nat) :
    (prism (groups false n)).nodes+1 = 2^(n+1) ∧
    (projected (groups false n)).nodes = n+1 ∧
    (projected (groups true n)).nodes = n+1 := …
```

