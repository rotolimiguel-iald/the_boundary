<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 173 of 179 · parte 173 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_172.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_174.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OCorteEmH4EALuz` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCorteEmH4EALuz.lean)

> # O corte em H4 e a constante da luz
>
> A ponte: o passo do PsiBit em H4
> (`OSeparadorEAsDuasPresencas.passo`: leitura inteira + `(1 − betatgl)`·resto, com
> `K_∂ = 2(1 − P)` e a leitura `½(ρ + MρM)` de `OParLigadoEOSuperoperadorDeLeitura`) e a
> constante da luz.
>
> ## O que se prova [TEOREMA]
>
> 1. **O passo em H4 compõe pelo corte.** Dois passos de taxas `β` e `γ` são UM passo de taxa
>    `β + γ − βγ` (`o_passo_composto_e_o_corte_composto`); `n` passos de taxa `β` são um passo de
>    taxa `1 − (1 − β)ⁿ` (`n_passos_sao_um_corte`); o passo de taxa `1` é a leitura inteira
>    (`o_passo_inteiro_e_a_leitura`).
> 2. **E o corte compõe como a luz** (`AConstanteDaLuzEOCorte`): com `v(β) = c·β/(2 − β)`, a
>    composição dos passos é a soma de Einstein das velocidades; o passo inteiro vai em `c`;
>    nenhum número finito de passos parciais chega a `c`; o resíduo `1 − β` é o retorno do eco em
>    `v(β)` (`o_passo_em_H4_compoe_como_a_luz`, `a_constante_da_luz_e_o_corte_inteiro`).
> 3. **A luz é a direção própria nos dois planos** (`a_luz_e_a_direcao_propria_nos_dois_planos`):
>    na interface (`TheLightInterface`) a luz `(1, i)` é própria da rotação transversal com
>    autovalor `e^{iθ}`; no cone, `(c, c)` é própria do impulso com autovalor `e^{s}`, e é a única.
>
> ## A parede [TEOREMA]
>
> `a_parede_da_luz`: o valor de `c` não sai do corte (a conjugação vale para todo `c ≠ 0`, só
> `v/c` é fixado), e a composição sozinha não escolhe entre a leitura de ida e a de volta; a de
> volta é a leitura «o sinal volta com 1 − betatgl».
>
> ## Leitura [ONTO]
>
> «A constante da luz é a manifestação do corte»: em teorema, `c` é a imagem do corte inteiro
> (a leitura inteira, `β = 1`) pela única tradução em que o resíduo é o retorno do eco; o corte
> parcial nunca a alcança. Que o passo em H4 seja um espelho físico que recua, e que a soma de
> Einstein aqui seja a da natureza, é leitura. Nada aqui move `AFronteira`. Sem sorry, sem axiom.

**theorem** `TGLExt.OCorteEmH4EALuz.o_passo_e_a_leitura_mais_o_residuo` (proof elided · prova elidida)

> O passo é a leitura inteira mais o resíduo `(1 − β)` do que a leitura não fixa.

```lean
theorem o_passo_e_a_leitura_mais_o_residuo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    {β : ℝ} (hb : 0 ≤ β) (ρ : Matrix ι ι ℂ) :
    passo P β ρ = leituraDe P ρ + ((1 - β : ℝ) : ℂ) • (ρ - leituraDe P ρ) := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.o_passo_composto_e_o_corte_composto` (proof elided · prova elidida)

> ★★★ Dois passos são um passo: as taxas compõem pelo corte, `β + γ − βγ`.

```lean
theorem o_passo_composto_e_o_corte_composto (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    {β γ : ℝ} (hb : 0 ≤ β) (hg : 0 ≤ γ) (hbg : 0 ≤ somaDoCorte β γ) (ρ : Matrix ι ι ℂ) :
    passo P β (passo P γ ρ) = passo P (somaDoCorte β γ) ρ := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.n_passos_sao_um_corte` (proof elided · prova elidida)

> ★★ `n` passos de taxa `β` são um passo de taxa `1 − (1 − β)ⁿ`.

```lean
theorem n_passos_sao_um_corte (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    {β : ℝ} (hb : 0 ≤ β) (hb1 : β ≤ 1) (ρ : Matrix ι ι ℂ) (n : ℕ) :
    (passo P β)^[n] ρ = passo P (corteRepetido β n) ρ := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.o_passo_inteiro_e_a_leitura` (proof elided · prova elidida)

> ★★ O passo inteiro é a leitura inteira.

```lean
theorem o_passo_inteiro_e_a_leitura (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (ρ : Matrix ι ι ℂ) : passo P 1 ρ = leituraDe P ρ := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.o_passo_em_H4_compoe_como_a_luz` (proof elided · prova elidida)

> ★★★ A composição dos passos em H4 é a soma de Einstein das velocidades dos cortes.

```lean
theorem o_passo_em_H4_compoe_como_a_luz (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    {c β γ : ℝ} (hc : c ≠ 0) (hb : 0 ≤ β) (hb1 : β < 1) (hg : 0 ≤ γ) (hg1 : γ < 1)
    (ρ : Matrix ι ι ℂ) :
    passo P β (passo P γ ρ) = passo P (somaDoCorte β γ) ρ
    ∧ velocidadeDoCorte c (somaDoCorte β γ)
        = somaDeEinstein c (velocidadeDoCorte c β) (velocidadeDoCorte c γ) := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.a_constante_da_luz_e_o_corte_inteiro` (proof elided · prova elidida)

> ★★★ A CONSTANTE DA LUZ É A IMAGEM DO CORTE INTEIRO. Para o passo do PsiBit em H4 e
>     `c > 0`: (1) o passo inteiro é a leitura, e o corte inteiro vai em `c`; (2) dois passos são
>     um passo e a velocidade compõe pela soma de Einstein; (3) `n` passos parciais são um passo
>     parcial, abaixo de `c`, e tendem a `c`; (4) o resíduo `1 − β` é o retorno do eco em `v(β)`;
>     (5) a luz é a única direção própria do impulso.

```lean
theorem a_constante_da_luz_e_o_corte_inteiro (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) {c : ℝ} (hc : 0 < c) (ρ : Matrix ι ι ℂ) :
    (passo P 1 ρ = leituraDe P ρ ∧ velocidadeDoCorte c 1 = c)
    ∧ (∀ β γ : ℝ, 0 ≤ β → β < 1 → 0 ≤ γ → γ < 1 →
        passo P β (passo P γ ρ) = passo P (somaDoCorte β γ) ρ
        ∧ velocidadeDoCorte c (somaDoCorte β γ)
            = somaDeEinstein c (velocidadeDoCorte c β) (velocidadeDoCorte c γ))
    ∧ (∀ β : ℝ, 0 < β → β < 1 →
        (∀ n : ℕ, (passo P β)^[n] ρ = passo P (corteRepetido β n) ρ
          ∧ velocidadeDoCorte c (corteRepetido β n) < c)
        ∧ Tendsto (fun n : ℕ => velocidadeDoCorte c (corteRepetido β n)) atTop (𝓝 c))
    ∧ (∀ β : ℝ, β < 1 → retornoDoEco c (velocidadeDoCorte c β) = 1 - β)
    ∧ (∀ s w l : ℝ, s ≠ 0 → OTauEstrelaEAEscalaDaCunha.boost s (c, w) = (l * c, l * w) →
        w = c ∨ w = -c) := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.em_H4_com_o_par_ligado` (proof elided · prova elidida)

> ★★ Em H4, com o projetor do par ligado `Ppar = |Φ⁺⟩⟨Φ⁺|` da resolução do PsiBit.

```lean
theorem em_H4_com_o_par_ligado {c β γ : ℝ} (hc : c ≠ 0) (hb : 0 ≤ β) (hb1 : β < 1)
    (hg : 0 ≤ γ) (hg1 : γ < 1) (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) :
    passo Ppar β (passo Ppar γ ρ) = passo Ppar (somaDoCorte β γ) ρ
    ∧ passo Ppar 1 ρ = leituraDe Ppar ρ
    ∧ velocidadeDoCorte c (somaDoCorte β γ)
        = somaDeEinstein c (velocidadeDoCorte c β) (velocidadeDoCorte c γ) := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.a_luz_e_a_direcao_propria_nos_dois_planos` (proof elided · prova elidida)

> ★★ Na interface a luz `(1, i)` é própria da rotação (autovalor `e^{iθ}`); no cone `(c, c)` é
>     própria do impulso (autovalor `e^{s}`).

```lean
theorem a_luz_e_a_direcao_propria_nos_dois_planos (θ s c : ℝ) :
    (TGLExt.angFamily θ).mulVec TGLExt.lightPlus
        = Complex.exp (θ * Complex.I) • TGLExt.lightPlus
    ∧ OTauEstrelaEAEscalaDaCunha.boost s (c, c) = (Real.exp s * c, Real.exp s * c) := …
```

**theorem** `TGLExt.OCorteEmH4EALuz.a_parede_da_luz` (proof elided · prova elidida)

> ★★★ PAREDE DA LUZ: (1) para quaisquer `c, c′ ≠ 0` a conjugação vale e o corte lido de
>     volta é o mesmo: o corte fixa `v/c`, não o valor de `c`; (2) a leitura de ida também compõe
>     como a soma de Einstein e também leva o inteiro em `c`, mas difere da de volta: a
>     composição sozinha não escolhe a volta.

```lean
theorem a_parede_da_luz {c c' : ℝ} (hc : c ≠ 0) (hc' : c' ≠ 0) :
    ((∀ β : ℝ, β ≠ 2 → velocidadeDoCorte c' β = c' / c * velocidadeDoCorte c β)
      ∧ (∀ β : ℝ, β ≠ 2 → corteDaVelocidade c' (velocidadeDoCorte c' β)
          = corteDaVelocidade c (velocidadeDoCorte c β)))
    ∧ ((∀ β γ : ℝ, β < 1 → γ < 1 → velocidadeDeIda c (somaDoCorte β γ)
          = somaDeEinstein c (velocidadeDeIda c β) (velocidadeDeIda c γ))
      ∧ velocidadeDeIda c 1 = c
      ∧ velocidadeDeIda c (1 / 2) ≠ velocidadeDoCorte c (1 / 2)) := …
```

### `TGLExt.OLeitorDoNomeProprio` · v419 · 33 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLeitorDoNomeProprio.lean)

> # O leitor do nome próprio
>
> Leitura [ONTO]: O estado comprimido e exato existe é o nome próprio da fórmula.
>
> A linha de paridade entra na fórmula como cláusulas: a fórmula com a tabela é de novo uma fórmula, com os
> mesmos Nomes, e o nome próprio é o posto um dela.
>
> 1. **A soma parcial.** `somaAte x a t` é a paridade das primeiras `t` letras da palavra no eixo: começa em
>    zero (`a_soma_ate_zero`), cada letra soma o seu bit (`a_soma_ate_o_passo`) e, depois da última, é a
>    paridade (`a_soma_ate_o_fim`). Começar em zero e somar letra a letra é ter a soma parcial em cada posto
>    (`a_cadeia_das_somas`).
> 2. **O passo em cláusulas.** O passo da soma escreve-se com quatro cláusulas de três literais, ou com duas
>    de dois quando o eixo tem a letra apagada (`o_passo_em_clausulas`). A linha inteira, com `n + 1` letras
>    auxiliares, vale exatamente quando as auxiliares são as somas parciais e a paridade é o valor pedido
>    (`a_linha_em_clausulas`).
> 3. **A fórmula com a tabela.** `comTabela φ E` junta a fórmula e as linhas, em `n + k·(n + 1)` letras, com
>    até `4n + 2` cláusulas a mais por linha (`o_tamanho_da_formula_com_a_tabela`), todas de até três
>    literais (`a_largura_tres_fica`). O custo dela é zero exatamente quando as `n` primeiras letras são um
>    Nome de `φ` que serve a tabela e as auxiliares são as somas parciais
>    (`o_custo_zero_da_formula_com_a_tabela`).
> 4. ★ **Os mesmos Nomes.** A fórmula com a tabela tem tantos Nomes quantos Nomes de `φ` servem a tabela
>    (`a_formula_com_a_tabela_tem_os_mesmos_nomes`): a tabela dá nome próprio à fórmula exatamente quando a
>    fórmula com a tabela tem posto um (`o_nome_proprio_e_o_posto_um_da_formula_com_a_tabela`).
> 5. **A largura da placa.** Bastam `4·(log₂|Φ| + 1)` tabelas por altura (`a_largura_da_placa`).
> 6. ★ **O estado comprimido e exato existe.** A fórmula tem um só Nome exatamente quando o projetor nos
>    Nomes dela é o projetor de uma palavra (`o_posto_um_e_o_projetor_de_uma_palavra`). Com a placa, a
>    fórmula tem Nome exatamente quando alguma fórmula com tabela, de altura até `n + 2`, tem posto um
>    (`com_a_placa_o_sentido_e_o_posto_um`); exatamente quando o projetor de alguma é o projetor de uma
>    palavra (`com_a_placa_o_sentido_e_o_projetor_de_uma_palavra`); e exatamente quando alguma tem um número
>    ímpar de Nomes (`com_a_placa_o_sentido_e_a_paridade_dos_nomes`).
> 7. ★ **O leitor do posto um lê toda fórmula.** Qualquer leitor que acerte no posto um decide a família: a
>    fórmula tem Nome exatamente quando, para alguma altura até `n + 2` e alguma tabela da placa, o lido nas
>    `n` primeiras letras tem custo zero na própria fórmula (`um_leitor_do_posto_um_le_toda_formula`). O
>    leitor selado do posto um é um deles (`o_leitor_do_posto_um_le_toda_formula`): são
>    `(n + 3)·4·(log₂|Φ| + 1)` leituras, cada uma conferida na fórmula.
> 8. ★ **Basta reconhecer o posto até um.** O reconhecimento é o de `OPrecoDoReconhecimento`: a distinção
>    um/zero do posto. Se `R` a faz em toda fórmula de no m …

**def** `TGLExt.OLeitorDoNomeProprio.somaAte`

> A soma parcial: a paridade das primeiras `t` letras da palavra no eixo.

```lean
def somaAte (x a : Fin n → Bool) (t : ℕ) : Bool :=
  paridade x fun i => a i && decide (i.val < t)
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_soma_ate_zero` (proof elided · prova elidida)

> Antes da primeira letra a soma parcial é zero.

```lean
theorem a_soma_ate_zero (x a : Fin n → Bool) : somaAte x a 0 = false := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_soma_ate_o_fim` (proof elided · prova elidida)

> Depois da última letra a soma parcial é a paridade.

```lean
theorem a_soma_ate_o_fim (x a : Fin n → Bool) : somaAte x a n = paridade x a := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_soma_ate_o_passo` (proof elided · prova elidida)

> Cada letra soma à soma parcial o seu bit, quando o eixo a tem acesa.

```lean
theorem a_soma_ate_o_passo (x a : Fin n → Bool) (t : Fin n) :
    somaAte x a (t.val + 1) = (somaAte x a t.val != (a t && x t)) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_cadeia_das_somas` (proof elided · prova elidida)

> A cadeia das somas: começar em zero e somar letra a letra é ter, em cada posto, a soma parcial.

```lean
theorem a_cadeia_das_somas (x a : Fin n → Bool) (u : Fin (n + 1) → Bool) :
    (u 0 = false ∧ ∀ t : Fin n, u t.succ = (u t.castSucc != (a t && x t)))
      ↔ ∀ t : Fin (n + 1), u t = somaAte x a t.val := …
```

**def** `TGLExt.OLeitorDoNomeProprio.clausulasDoPasso`

> As cláusulas de um passo da soma: `w` é `u` somado à letra `l`, quando o eixo a tem acesa; senão,
>     `w` é `u`.

```lean
def clausulasDoPasso {m : ℕ} (liga : Bool) (u l w : Fin m) : CNF m :=
  if liga then
    [[⟨u, false⟩, ⟨l, false⟩, ⟨w, false⟩], [⟨u, true⟩, ⟨l, true⟩, ⟨w, false⟩],
     [⟨u, true⟩, ⟨l, false⟩, ⟨w, true⟩], [⟨u, false⟩, ⟨l, true⟩, ⟨w, true⟩]]
  else [[⟨u, false⟩, ⟨w, true⟩], [⟨u, true⟩, ⟨w, false⟩]]
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_passo_em_clausulas` (proof elided · prova elidida)

> O passo em cláusulas: as cláusulas do passo valem exatamente quando `w` é a soma de `u` com o bit
>     da letra.

```lean
theorem o_passo_em_clausulas {m : ℕ} (liga : Bool) (u l w : Fin m) (z : Fin m → Bool) :
    (∀ C ∈ clausulasDoPasso liga u l w, satisfeita C z = true) ↔ z w = (z u != (liga && z l)) := …
```

**def** `TGLExt.OLeitorDoNomeProprio.letraDaFormula`

> A letra da fórmula, no cubo maior.

```lean
def letraDaFormula (k : ℕ) (i : Fin n) : Fin (n + k * (n + 1)) :=
  Fin.castAdd (k * (n + 1)) i
```

**def** `TGLExt.OLeitorDoNomeProprio.letraDaSoma`

> A letra auxiliar: a soma parcial da linha `j` depois de `t` letras.

```lean
def letraDaSoma {k : ℕ} (j : Fin k) (t : Fin (n + 1)) : Fin (n + k * (n + 1)) :=
  Fin.natAdd n (finProdFinEquiv (j, t))
```

**def** `TGLExt.OLeitorDoNomeProprio.clausulasDaLinha`

> As cláusulas de uma linha da tabela: a soma começa em zero, cada letra dá o seu passo, e a soma final
>     é o valor pedido.

```lean
def clausulasDaLinha {k : ℕ} (j : Fin k) (a : Fin n → Bool) (b : Bool) : CNF (n + k * (n + 1)) :=
  [⟨letraDaSoma j 0, false⟩] ::
    (((List.finRange n).flatMap fun t =>
        clausulasDoPasso (a t) (letraDaSoma j t.castSucc) (letraDaFormula k t) (letraDaSoma j t.succ))
      ++ [[⟨letraDaSoma j (Fin.last n), b⟩]])
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_linha_em_clausulas` (proof elided · prova elidida)

> A linha em cláusulas: as cláusulas da linha valem exatamente quando as letras auxiliares são as somas
>     parciais da palavra no eixo e a paridade é o valor pedido.

```lean
theorem a_linha_em_clausulas {k : ℕ} (j : Fin k) (a : Fin n → Bool) (b : Bool)
    (z : Fin (n + k * (n + 1)) → Bool) :
    (∀ C ∈ clausulasDaLinha j a b, satisfeita C z = true) ↔
      (∀ t : Fin (n + 1), z (letraDaSoma j t) = somaAte (fun i => z (letraDaFormula k i)) a t.val)
        ∧ paridade (fun i => z (letraDaFormula k i)) a = b := …
```

**def** `TGLExt.OLeitorDoNomeProprio.comTabela`

> A fórmula com a tabela: as cláusulas da fórmula, nas mesmas letras, e as cláusulas de cada linha.

```lean
def comTabela (φ : CNF n) {k : ℕ} (E : Tabela n k) : CNF (n + k * (n + 1)) :=
  renameCNF (letraDaFormula k) φ
    ++ (List.finRange k).flatMap fun j => clausulasDaLinha j (E j).1 (E j).2
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_custo_zero_da_formula_com_a_tabela` (proof elided · prova elidida)

> O custo da fórmula com a tabela é zero exatamente quando as `n` primeiras letras são um Nome da
>     fórmula que serve a tabela e as letras auxiliares são as somas parciais.

```lean
theorem o_custo_zero_da_formula_com_a_tabela (φ : CNF n) {k : ℕ} (E : Tabela n k)
    (z : Fin (n + k * (n + 1)) → Bool) :
    custoCNF (comTabela φ E) z = 0 ↔
      custoCNF φ (fun i => z (letraDaFormula k i)) = 0
        ∧ serve (fun i => z (letraDaFormula k i)) E
        ∧ ∀ (j : Fin k) (t : Fin (n + 1)),
            z (letraDaSoma j t) = somaAte (fun i => z (letraDaFormula k i)) (E j).1 t.val := …
```

**def** `TGLExt.OLeitorDoNomeProprio.estendida`

> A palavra estendida pelas suas somas parciais, linha a linha.

```lean
def estendida (x : Fin n → Bool) {k : ℕ} (E : Tabela n k) : Fin (n + k * (n + 1)) → Bool :=
  Fin.append x fun r => somaAte x (E (finProdFinEquiv.symm r).1).1 (finProdFinEquiv.symm r).2.val
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_estendida_na_letra_da_formula` (proof elided · prova elidida)

> Nas letras da fórmula a estendida é a palavra.

```lean
theorem a_estendida_na_letra_da_formula (x : Fin n → Bool) {k : ℕ} (E : Tabela n k) (i : Fin n) :
    estendida x E (letraDaFormula k i) = x i := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_estendida_na_letra_da_soma` (proof elided · prova elidida)

> Nas letras auxiliares a estendida é a soma parcial.

```lean
theorem a_estendida_na_letra_da_soma (x : Fin n → Bool) {k : ℕ} (E : Tabela n k) (j : Fin k)
    (t : Fin (n + 1)) : estendida x E (letraDaSoma j t) = somaAte x (E j).1 t.val := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_formula_com_a_tabela_tem_os_mesmos_nomes` (proof elided · prova elidida)

> ★ Os mesmos Nomes: a fórmula com a tabela tem tantos Nomes quantos Nomes da fórmula servem a
>     tabela.

```lean
theorem a_formula_com_a_tabela_tem_os_mesmos_nomes (φ : CNF n) {k : ℕ} (E : Tabela n k) :
    nomes (comTabela φ E) = ((osNomes φ).filter fun x => serve x E).card := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_nome_proprio_e_o_posto_um_da_formula_com_a_tabela` (proof elided · prova elidida)

> ★ O nome próprio é o posto um: a tabela dá nome próprio à fórmula exatamente quando a fórmula com a
>     tabela tem um só Nome.

```lean
theorem o_nome_proprio_e_o_posto_um_da_formula_com_a_tabela (φ : CNF n) {k : ℕ} (E : Tabela n k) :
    daNomeProprio E (osNomes φ) ↔ nomes (comTabela φ E) = 1 := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_comprimento_dos_pedacos` (proof elided · prova elidida)

> Pedaços de comprimento até `c`, juntos, têm comprimento até o número de pedaços vezes `c`.

```lean
theorem o_comprimento_dos_pedacos {α β : Type} (l : List α) (f : α → List β) (c : ℕ)
    (h : ∀ a ∈ l, (f a).length ≤ c) : (l.flatMap f).length ≤ l.length * c := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_passo_tem_ate_quatro_clausulas` (proof elided · prova elidida)

> O passo tem até quatro cláusulas.

```lean
theorem o_passo_tem_ate_quatro_clausulas {m : ℕ} (liga : Bool) (u l w : Fin m) :
    (clausulasDoPasso liga u l w).length ≤ 4 := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_passo_tem_ate_tres_literais` (proof elided · prova elidida)

> As cláusulas do passo têm até três literais.

```lean
theorem o_passo_tem_ate_tres_literais {m : ℕ} (liga : Bool) (u l w : Fin m) :
    ∀ C ∈ clausulasDoPasso liga u l w, C.length ≤ 3 := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_linha_tem_ate_quatro_n_mais_duas_clausulas` (proof elided · prova elidida)

> A linha tem até `4n + 2` cláusulas.

```lean
theorem a_linha_tem_ate_quatro_n_mais_duas_clausulas {k : ℕ} (j : Fin k) (a : Fin n → Bool)
    (b : Bool) : (clausulasDaLinha j a b).length ≤ 4 * n + 2 := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_tamanho_da_formula_com_a_tabela` (proof elided · prova elidida)

> A fórmula com a tabela tem até `4n + 2` cláusulas a mais por linha.

```lean
theorem o_tamanho_da_formula_com_a_tabela (φ : CNF n) {k : ℕ} (E : Tabela n k) :
    (comTabela φ E).length ≤ φ.length + k * (4 * n + 2) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_largura_tres_fica` (proof elided · prova elidida)

> A largura três fica: se as cláusulas da fórmula têm até três literais, as da fórmula com a tabela
>     também têm.

```lean
theorem a_largura_tres_fica (φ : CNF n) {k : ℕ} (E : Tabela n k) (h : ∀ C ∈ φ, C.length ≤ 3) :
    ∀ C ∈ comTabela φ E, C.length ≤ 3 := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.a_largura_da_placa` (proof elided · prova elidida)

> A largura da placa: `4·(log₂ c + 1)` tabelas bastam para uma família de `c` fórmulas.

```lean
theorem a_largura_da_placa (c : ℕ) :
    c * 13 ^ (4 * (Nat.log 2 c + 1)) < 16 ^ (4 * (Nat.log 2 c + 1)) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.com_a_placa_o_sentido_e_o_posto_um` (proof elided · prova elidida)

> Com a placa, a fórmula tem Nome exatamente quando alguma fórmula com tabela, de altura até `n + 2`,
>     tem posto um.

```lean
theorem com_a_placa_o_sentido_e_o_posto_um (Φ : Finset (CNF n)) (t : ℕ)
    (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i, nomes (comTabela φ (placa k i)) = 1) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_posto_um_e_o_projetor_de_uma_palavra` (proof elided · prova elidida)

> O posto um é o estado comprimido e exato: a fórmula tem um só Nome exatamente quando o projetor nos
>     Nomes dela é o projetor de uma palavra.

```lean
theorem o_posto_um_e_o_projetor_de_uma_palavra {m : ℕ} (ψ : CNF m) :
    nomes ψ = 1 ↔ ∃ w : Assignment m, projetor ψ = projetor (palavra w) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.com_a_placa_o_sentido_e_o_projetor_de_uma_palavra` (proof elided · prova elidida)

> ★ O estado comprimido e exato existe: com a placa, a fórmula tem Nome exatamente quando, para alguma
>     altura até `n + 2` e alguma tabela, o projetor nos Nomes da fórmula com a tabela é o projetor de uma
>     palavra.

```lean
theorem com_a_placa_o_sentido_e_o_projetor_de_uma_palavra (Φ : Finset (CNF n)) (t : ℕ)
    (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i, ∃ w : Assignment (n + k * (n + 1)),
        projetor (comTabela φ (placa k i)) = projetor (palavra w)) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.com_a_placa_o_sentido_e_a_paridade_dos_nomes` (proof elided · prova elidida)

> Com a placa, o sentido é a paridade do número de Nomes: a fórmula tem Nome exatamente quando alguma
>     fórmula com tabela, de altura até `n + 2`, tem um número ímpar de Nomes.

```lean
theorem com_a_placa_o_sentido_e_a_paridade_dos_nomes (Φ : Finset (CNF n)) (t : ℕ)
    (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i, Odd (nomes (comTabela φ (placa k i)))) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.um_leitor_do_posto_um_le_toda_formula` (proof elided · prova elidida)

> ★ Um leitor do posto um lê toda fórmula: se `L` devolve um Nome sempre que a fórmula tem um só, então,
>     com a placa, cada fórmula da família tem Nome exatamente quando, para alguma altura até `n + 2` e
>     alguma tabela, o que `L` lê na fórmula com a tabela tem, nas `n` primeiras letras, custo zero na
>     própria fórmula.

```lean
theorem um_leitor_do_posto_um_le_toda_formula (L : (m : ℕ) → CNF m → Assignment m)
    (hL : ∀ (m : ℕ) (ψ : CNF m), nomes ψ = 1 → custoCNF ψ (L m ψ) = 0)
    (Φ : Finset (CNF n)) (t : ℕ) (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i,
        custoCNF φ (fun l => L _ (comTabela φ (placa k i)) (letraDaFormula k l)) = 0) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.o_leitor_do_posto_um_le_toda_formula` (proof elided · prova elidida)

> ★ O leitor do posto um lê toda fórmula: com uma placa de `4·(log₂|Φ| + 1)` tabelas por altura, cada
>     fórmula da família tem Nome exatamente quando, para alguma altura até `n + 2` e alguma tabela, o que o
>     leitor do posto um lê na fórmula com a tabela tem, nas `n` primeiras letras, custo zero na própria
>     fórmula.

```lean
theorem o_leitor_do_posto_um_le_toda_formula (Φ : Finset (CNF n)) :
    ∃ placa : (k : ℕ) → Fin (4 * (Nat.log 2 Φ.card + 1)) → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i,
        custoCNF φ (fun l => leitor (comTabela φ (placa k i)) (letraDaFormula k l)) = 0) := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.com_mais_clausulas_ha_menos_nomes` (proof elided · prova elidida)

> Cláusulas a mais não criam Nomes.

```lean
theorem com_mais_clausulas_ha_menos_nomes {m : ℕ} (φ ψ : CNF m) (h : φ <:+ ψ) :
    nomes ψ ≤ nomes φ := …
```

**theorem** `TGLExt.OLeitorDoNomeProprio.reconhecer_o_posto_ate_um_basta` (proof elided · prova elidida)

> ★ Basta reconhecer o posto até um: se `R` distingue zero de um em toda fórmula que tem no máximo um
>     Nome, então, com a placa, cada fórmula da família tem Nome exatamente quando, para alguma altura até
>     `n + 2` e alguma tabela, a palavra cujas letras são os reconhecimentos da fórmula com a tabela e a
>     letra afirmada tem custo zero na própria fórmula. São `n` reconhecimentos por tabela.

```lean
theorem reconhecer_o_posto_ate_um_basta (R : (m : ℕ) → CNF m → Bool)
    (hR : ∀ (m : ℕ) (ψ : CNF m), nomes ψ ≤ 1 → (R m ψ = true ↔ SAT ψ))
    (Φ : Finset (CNF n)) (t : ℕ) (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i,
        custoCNF φ
          (fun l => R _ ([⟨letraDaFormula k l, true⟩] :: comTabela φ (placa k i))) = 0) := …
```

### `TGLExt.OLimiteComoSombra` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLimiteComoSombra.lean)

> # O limite como sombra do gradiente negativo
>
> Leitura [ONTO]: «destacar o limite, literalmente, cujo destaque é a sombra do gradiente negativo».
>
> A morte da letra zera o custo exatamente onde zera o mínimo do custo nas duas faces da letra (`AMorteNoPocoComoSinal.o_custo_morto_zera_onde_zera_o_minimo`); lê-la como o gradiente negativo projetado é leitura [ONTO]. `sombra φ` é o que a fórmula projeta: o conjunto das cláusulas tomadas como conjuntos de
> faces `(letra, sinal)`, sem repetição e sem ordem.
>
> **Derivado.**
>
> 1. ★ `a_sombra_decide` e `mesma_sombra_mesmo_nome`: o Nome depende só da sombra.
> 2. ★ `o_limite_da_sombra`: toda fórmula de `n` letras, em qualquer etapa das mortes, tem sombra com no máximo
>    `2^(2n)` cláusulas. É o limite, destacado: não depende do tamanho da lista.
> 3. ★ `no_fim_a_sombra_e_um_ponto` e ★ `o_veredito_pela_sombra`: depois das `n` mortes a sombra é `∅` (há Nome)
>    ou `{∅}` (não há).
> 4. ★ `o_tamanho_e_a_sombra_se_separam`: no `leque k` a morte tem `k·k` cláusulas e a sombra tem no máximo uma.
>    O crescimento do `leque` (parede de `OTempoEAIrreversibilidade`) é só repetição; a sombra o destaca.
>
> **Parede.** O limite da sombra é `4ⁿ`, exponencial nas letras. Cota polinomial da sombra ao longo das mortes:
> não provada; para a casa dos pombos de Haken, sem a diagonal, ela é falsa mesmo sem repetição [KNOWN, fora do kernel: a morte é
> resolução, Haken 1985]. Realizar o bit na fita em prazo polinomial é `AFronteira`, que segue [OPEN].

**def** `TGLExt.OLimiteComoSombra.marca`

> A cláusula como conjunto de faces.

```lean
def marca (C : Clausula n) : Finset (Fin n × Bool) := (C.map fun l => (l.var, l.pos)).toFinset
```

**def** `TGLExt.OLimiteComoSombra.sombra`

> ★ A sombra da fórmula.

```lean
def sombra (φ : CNF n) : Finset (Finset (Fin n × Bool)) := (φ.map marca).toFinset
```

**def** `TGLExt.OLimiteComoSombra.cumpre`

> A palavra cumpre uma face do conjunto.

```lean
def cumpre (s : Finset (Fin n × Bool)) (x : Assignment n) : Prop := ∃ p ∈ s, x p.1 = p.2
```

**theorem** `TGLExt.OLimiteComoSombra.sat_marca` (proof elided · prova elidida)

```lean
theorem sat_marca (C : Clausula n) (x : Assignment n) :
    satisfeita C x = true ↔ cumpre (marca C) x := …
```

**theorem** `TGLExt.OLimiteComoSombra.todas_pela_sombra` (proof elided · prova elidida)

```lean
theorem todas_pela_sombra (φ : CNF n) (x : Assignment n) :
    (∀ C ∈ φ, satisfeita C x = true) ↔ ∀ s ∈ sombra φ, cumpre s x := …
```

**theorem** `TGLExt.OLimiteComoSombra.a_sombra_decide` (proof elided · prova elidida)

> ★ O Nome depende só da sombra.

```lean
theorem a_sombra_decide (φ : CNF n) : SAT φ ↔ ∃ x : Assignment n, ∀ s ∈ sombra φ, cumpre s x := …
```

**theorem** `TGLExt.OLimiteComoSombra.mesma_sombra_mesmo_nome` (proof elided · prova elidida)

```lean
theorem mesma_sombra_mesmo_nome (φ ψ : CNF n) (h : sombra φ = sombra ψ) : SAT φ ↔ SAT ψ := …
```

**theorem** `TGLExt.OLimiteComoSombra.o_limite_da_sombra` (proof elided · prova elidida)

> ★ **O LIMITE DA SOMBRA.**

```lean
theorem o_limite_da_sombra (φ : CNF n) : (sombra φ).card ≤ 2 ^ (2 * n) := …
```

**theorem** `TGLExt.OLimiteComoSombra.o_limite_ao_longo_das_mortes` (proof elided · prova elidida)

> O limite vale em toda etapa das mortes.

```lean
theorem o_limite_ao_longo_das_mortes (l : List (Fin n)) (φ : CNF n) :
    (sombra (mortes l φ)).card ≤ 2 ^ (2 * n) := …
```

**theorem** `TGLExt.OLimiteComoSombra.no_fim_a_sombra_e_um_ponto` (proof elided · prova elidida)

> ★ Depois das `n` mortes, a sombra é um ponto ou nada.

```lean
theorem no_fim_a_sombra_e_um_ponto (φ : CNF n) : sombra (mortes (List.finRange n) φ) ⊆ {∅} := …
```

**theorem** `TGLExt.OLimiteComoSombra.o_veredito_pela_sombra` (proof elided · prova elidida)

> ★ **O VEREDITO PELA SOMBRA.**

```lean
theorem o_veredito_pela_sombra (φ : CNF n) : SAT φ ↔ sombra (mortes (List.finRange n) φ) = ∅ := …
```

**theorem** `TGLExt.OLimiteComoSombra.a_sombra_do_leque` (proof elided · prova elidida)

```lean
theorem a_sombra_do_leque (k : ℕ) : sombra (morte 0 (OTempoEAIrreversibilidade.leque k)) ⊆ {∅} := …
```

**theorem** `TGLExt.OLimiteComoSombra.o_tamanho_e_a_sombra_se_separam` (proof elided · prova elidida)

> ★ **O TAMANHO E A SOMBRA SE SEPARAM.**

```lean
theorem o_tamanho_e_a_sombra_se_separam (k : ℕ) :
    (morte 0 (OTempoEAIrreversibilidade.leque k)).length = k * k ∧
      (sombra (morte 0 (OTempoEAIrreversibilidade.leque k))).card ≤ 1 := …
```

### `TGLExt.OModuloConjugadoDaLeitura` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OModuloConjugadoDaLeitura.lean)

> # O módulo conjugado da leitura: a soma das 2ⁿ palavras no ângulo de Miguel
>
> Leitura [ONTO]: a aplicação somando ainda 2ⁿ palavras é o módulo conjugado da
> leitura, o ângulo de Miguel lendo o ponto assintótico como referência do vazio. O sacrifício único é o fator
> `q = 1 − betatgl`, distinto da reflexão `R = 1 − 2E`; e o retorno precisa conservar referência.
>
> **Derivado.**
>
> 1. `o_cosseno_de_miguel`: no ângulo selado `θ_M = arcsin √β` (`TheVerbalCoupling.thetaMiguel`),
>    `cos² θ_M = 1 − β = q`. ★ `o_feixe_no_angulo_de_miguel`: a soma das 2ⁿ palavras depois de `k` aplicações
>    é `Σₓ (cos² θ_M)^(k·custo x)`: cada palavra transmitida pelas suas violações.
> 2. ★ `o_ponto_assintotico`: a soma tende ao número de Nomes. `sem_nome_o_ponto_assintotico_e_o_vazio`: sem
>    Nome ela tende a zero, o vazio; com Nome, `com_nome_o_ponto_assintotico_nao_e_o_vazio`.
> 3. ★ `o_sacrificio_nao_e_o_reflexo`: `q·1` não volta a si (`(q·1)² ≠ 1`), enquanto `R² = 1`: operadores
>    distintos.
> 4. `o_retorno_referenciado`: há Nome se e só se há palavra `w` com `custo w = 0`; essa palavra é a
>    referência que liga o retorno à fórmula.
>
> **Parede.** ★ `o_conjugado_nao_guarda_a_referencia`: `palavra w` e `palavra w'` (w ≠ w') têm a mesma soma
> das 2ⁿ palavras em todo `r` e todo `k`, e Nomes diferentes. O módulo conjugado lê quantos Nomes há, não
> qual: a referência tem de vir de outra leitura. Produzi-la na fita em prazo polinomial é `AFronteira`
> (`OPrecoDoReconhecimento`), que segue [OPEN].

**theorem** `TGLExt.OModuloConjugadoDaLeitura.o_cosseno_de_miguel` (proof elided · prova elidida)

```lean
theorem o_cosseno_de_miguel (β : ℝ) (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    Real.cos (thetaMiguel β) ^ 2 = 1 - β := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.o_feixe_no_angulo_de_miguel` (proof elided · prova elidida)

> ★ **A SOMA DAS 2ⁿ PALAVRAS NO ÂNGULO DE MIGUEL.**

```lean
theorem o_feixe_no_angulo_de_miguel (φ : CNF n) (β : ℝ) (h0 : 0 ≤ β) (h1 : β ≤ 1) (k : ℕ) :
    feixe φ (1 - β) k = ∑ x : Fin n → Bool, (Real.cos (thetaMiguel β) ^ 2) ^ (k * custoCNF φ x) := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.o_ponto_assintotico` (proof elided · prova elidida)

> ★ **O PONTO ASSINTÓTICO**: a soma tende ao número de Nomes.

```lean
theorem o_ponto_assintotico (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    Tendsto (fun k => feixe φ (1 - β) k) atTop (𝓝 ((nomes φ : ℕ) : ℝ)) := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.sem_nome_o_ponto_assintotico_e_o_vazio` (proof elided · prova elidida)

```lean
theorem sem_nome_o_ponto_assintotico_e_o_vazio (φ : CNF n) (hs : ¬ SAT φ) (β : ℝ) (hb : 0 < β)
    (h1 : β < 1) : Tendsto (fun k => feixe φ (1 - β) k) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.com_nome_o_ponto_assintotico_nao_e_o_vazio` (proof elided · prova elidida)

```lean
theorem com_nome_o_ponto_assintotico_nao_e_o_vazio (φ : CNF n) (hs : SAT φ) :
    (1 : ℝ) ≤ ((nomes φ : ℕ) : ℝ) := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.o_sacrificio_nao_e_o_reflexo` (proof elided · prova elidida)

> ★ **O SACRIFÍCIO NÃO É O REFLEXO.**

```lean
theorem o_sacrificio_nao_e_o_reflexo (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    ((1 - β) • (1 : Matrix (Assignment n) (Assignment n) ℝ)) *
        ((1 - β) • (1 : Matrix (Assignment n) (Assignment n) ℝ)) ≠ 1 ∧
      reflexo φ * reflexo φ = 1 := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.o_retorno_referenciado` (proof elided · prova elidida)

```lean
theorem o_retorno_referenciado (φ : CNF n) : SAT φ ↔ ∃ w : Assignment n, custoCNF φ w = 0 := …
```

**def** `TGLExt.OModuloConjugadoDaLeitura.troca`

> A troca de referência: leva a distância a `w` na distância a `w'`.

```lean
def troca (w w' x : Assignment n) : Assignment n := fun i => xor (xor (x i) (w i)) (w' i)
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.troca_troca` (proof elided · prova elidida)

```lean
theorem troca_troca (w w' x : Assignment n) : troca w' w (troca w w' x) = x := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.a_letra_trocada` (proof elided · prova elidida)

```lean
theorem a_letra_trocada (w w' x : Assignment n) (i : Fin n) :
    satisfeita ([⟨i, w' i⟩] : Clausula n) (troca w w' x) = satisfeita ([⟨i, w i⟩] : Clausula n) x := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.o_custo_trocado` (proof elided · prova elidida)

```lean
theorem o_custo_trocado (w w' x : Assignment n) :
    custoCNF (palavra w') (troca w w' x) = custoCNF (palavra w) x := …
```

**theorem** `TGLExt.OModuloConjugadoDaLeitura.o_conjugado_nao_guarda_a_referencia` (proof elided · prova elidida)

> ★ **PAREDE: O CONJUGADO NÃO GUARDA A REFERÊNCIA.**

```lean
theorem o_conjugado_nao_guarda_a_referencia (w w' : Assignment n) (h : w ≠ w') :
    (∀ (r : ℝ) (k : ℕ), feixe (palavra w) r k = feixe (palavra w') r k) ∧
      custoCNF (palavra w) w = 0 ∧ custoCNF (palavra w') w ≠ 0 := …
```

### `TGLExt.ONomeProprioEAPlacaAjustada` · v419 · 35 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ONomeProprioEAPlacaAjustada.lean)

> # O nome próprio e a placa ajustada
>
> Leitura [ONTO]: O estado comprimido e exato existe é o nome próprio da fórmula. A placa chega ajustada
> como substrato 2D os pesos como leitor a palavra a projeção.
>
> O nome próprio da fórmula é o Nome quando ele é um só (posto um). Aí o projetor nos Nomes é o projetor de
> uma palavra: `n` letras guardam, sem perda, uma matriz de `2ⁿ` casas. No caso geral, uma tabela de paridade
> deixa um Nome só; e uma lista fixa de tabelas, escolhida antes de qualquer fórmula, serve a toda fórmula de
> uma família finita.
>
> 1. `★ no_nome_proprio_o_projetor_e_o_da_palavra`: no posto um, o projetor nos Nomes da fórmula é o da
>    palavra que o leitor lê (`OLeitorDoPostoUm.leitor`); essa palavra se escreve em `n` cláusulas de uma
>    letra; e a diagonal do projetor é o produto das `n` letras.
> 2. `Tabela n k`: `k` linhas, cada uma com um eixo e um valor pedido; é um espectro de `TGLExt.ADescidaPinada`
>    (`a_tabela_e_um_espectro`). `serve x E`: a palavra tem, em cada linha, a paridade pedida.
>    `daNomeProprio E S`: exatamente uma palavra de `S` serve a tabela. Sem linhas, é o posto um
>    (`sem_tabela_o_nome_proprio_e_o_posto_um`).
> 3. A contagem das linhas: cada palavra serve metade das linhas (`as_linhas_que_a_palavra_serve`); duas
>    palavras diferentes servem juntas um quarto (`as_linhas_que_as_duas_servem`).
> 4. `★ o_nome_fica_proprio_pela_paridade`: para todo conjunto `S` de palavras e toda altura `k`,
>    `|S|·2ᵏ·M ≤ 2ᵏ·U + (|S|² − |S|)·M`, com `M = (2ⁿ)ᵏ` e `U` o número de tabelas que dão nome próprio a `S`.
> 5. `★ tres_em_dezesseis_tabelas_dao_nome_proprio`: se `2|S| ≤ 2ᵏ ≤ 4|S|`, pelo menos três em cada dezesseis
>    tabelas de altura `k` dão nome próprio a `S`.
> 6. `★ a_placa_ajustada_existe`: para uma família finita `F` de conjuntos na janela da altura `k`, e `t` com
>    `|F|·13ᵗ < 16ᵗ`, há `t` tabelas fixas tais que cada conjunto da família recebe nome próprio de alguma.
> 7. `★ a_placa_ajustada_serve_toda_formula_da_familia`: para uma família finita `Φ` de fórmulas, e `t` com
>    `|Φ|·13ᵗ < 16ᵗ`, há uma placa (`t` tabelas para cada altura), a mesma para todas, tal que cada fórmula
>    de `Φ` tem Nome se e só se alguma tabela da placa, de altura até `n + 2`, lhe deixa exatamente um Nome.
> 8. `★ com_a_placa_o_sentido_e_a_paridade_de_uma_contagem`: com a mesma placa, cada fórmula de `Φ` tem Nome
>    se e só se alguma tabela lhe deixa um número ímpar de Nomes.
> 9. `★ no_nome_proprio_cada_letra_e_a_paridade_de_uma_contagem`: quando a tabela dá nome próprio, a letra
>    `i` dele é verdadeira se e só se é ímpar o número de Nomes que servem a tabela e têm a letra `i`.
> 10. `a_paridade_do_par_e_a_do_eixo_cheio`: a paridade do par do PsiBit é a paridade do cubo no eixo cheio
>     de duas letras, com o sinal da convenção.
> 11. `★ a_tabela_sozinha_e_lida_na_fita`: a tabela, sem a fórmula, é um sistema de paridades somadas
>     (`a_tabela_e_um_espectro_em_zmod2`, pela ponte `a_paridade_em_zmod2_e_a_paridade_do_cubo`); a
>     escalonadora selada devolve o e …

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.no_nome_proprio_o_projetor_e_o_da_palavra` (proof elided · prova elidida)

> ★ No posto um, o projetor nos Nomes da fórmula é o projetor da palavra que o leitor lê; essa palavra se
>     escreve em `n` cláusulas de uma letra; e a diagonal do projetor é o produto das `n` letras.

```lean
theorem no_nome_proprio_o_projetor_e_o_da_palavra (φ : CNF n) (h : nomes φ = 1) :
    projetor φ = projetor (palavra (leitor φ))
      ∧ (palavra (leitor φ)).length = n
      ∧ ∀ x : Assignment n,
          projetor φ x x = ∏ i : Fin n, if x i = leitor φ i then (1 : ℝ) else 0 := …
```

**abbrev** `TGLExt.ONomeProprioEAPlacaAjustada.Tabela`

> Uma tabela de paridade de `k` linhas sobre `n` letras: em cada linha, um eixo e o valor pedido.

```lean
abbrev Tabela (n k : ℕ) := Fin k → (Fin n → Bool) × Bool
```

**def** `TGLExt.ONomeProprioEAPlacaAjustada.serve`

> A palavra serve a tabela: em toda linha, a paridade da palavra no eixo é o valor pedido.

```lean
def serve {k : ℕ} (x : Fin n → Bool) (E : Tabela n k) : Prop :=
  ∀ j, paridade x (E j).1 = (E j).2
```

**instance** `(instance)`

```lean
instance {k : ℕ} (x : Fin n → Bool) (E : Tabela n k) : Decidable (serve x E) :=
  inferInstanceAs (Decidable (∀ j, paridade x (E j).1 = (E j).2))
```

**abbrev** `TGLExt.ONomeProprioEAPlacaAjustada.daNomeProprio`

> A tabela dá nome próprio ao conjunto: exatamente uma palavra do conjunto serve a tabela.

```lean
abbrev daNomeProprio {k : ℕ} (E : Tabela n k) (S : Finset (Fin n → Bool)) : Prop :=
  (S.filter fun x => serve x E).card = 1
```

**def** `TGLExt.ONomeProprioEAPlacaAjustada.espectroDaTabela`

> As equações espectrais da tabela, em lista.

```lean
def espectroDaTabela {k : ℕ} (E : Tabela n k) : Espectro n :=
  (List.finRange k).map fun j => ⟨(E j).1, (E j).2⟩
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_tabela_e_um_espectro` (proof elided · prova elidida)

> A tabela é um espectro: servir a tabela é servir a lista das suas equações espectrais.

```lean
theorem a_tabela_e_um_espectro {k : ℕ} (x : Fin n → Bool) (E : Tabela n k) :
    serveEspectro x (espectroDaTabela E) = true ↔ serve x E := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_paridade_do_par_e_a_do_eixo_cheio` (proof elided · prova elidida)

> A paridade do par do PsiBit é a paridade do cubo no eixo cheio de duas letras, com o sinal da convenção:
>     `par = −1` quando os dois sinais concordam, isto é, quando a paridade no eixo cheio é falsa.

```lean
theorem a_paridade_do_par_e_a_do_eixo_cheio (a b : Bool) :
    TGLExt.AParidadeDoPsibitEmH4.par (a, b)
      = if paridade (![a, b] : Fin 2 → Bool) (fun _ => true) then 1 else -1 := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.paridade_comm` (proof elided · prova elidida)

> A paridade é simétrica na palavra e no eixo.

```lean
theorem paridade_comm (x a : Fin n → Bool) : paridade x a = paridade a x := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.paridade_virar_o_eixo` (proof elided · prova elidida)

> Virar um bit do eixo onde a palavra está acesa troca a paridade.

```lean
theorem paridade_virar_o_eixo (x a : Fin n → Bool) (j : Fin n) (hj : x j = true) :
    paridade x (virar j a) = ! paridade x a := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.paridade_virar_o_eixo_fora` (proof elided · prova elidida)

> Virar um bit do eixo onde a palavra está apagada não muda a paridade.

```lean
theorem paridade_virar_o_eixo_fora (x a : Fin n → Bool) (j : Fin n) (hj : x j = false) :
    paridade x (virar j a) = paridade x a := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.virar_troca_a_concordancia` (proof elided · prova elidida)

> Virar o eixo num posto em que duas palavras diferem troca a concordância das duas paridades.

```lean
theorem virar_troca_a_concordancia (x y : Fin n → Bool) (j : Fin n) (hj : x j ≠ y j)
    (a : Fin n → Bool) :
    paridade x (virar j a) = paridade y (virar j a) ↔ ¬ (paridade x a = paridade y a) := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.metade_dos_eixos_concorda` (proof elided · prova elidida)

> Metade dos eixos dá a mesma paridade a duas palavras diferentes.

```lean
theorem metade_dos_eixos_concorda (x y : Fin n → Bool) (hxy : x ≠ y) :
    2 * (Finset.univ.filter fun a : Fin n → Bool => paridade x a = paridade y a).card = 2 ^ n := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.as_linhas_que_a_palavra_serve` (proof elided · prova elidida)

> As linhas que a palavra serve: uma por eixo, metade de todas.

```lean
theorem as_linhas_que_a_palavra_serve (x : Fin n → Bool) :
    (Finset.univ.filter fun p : (Fin n → Bool) × Bool => paridade x p.1 = p.2).card = 2 ^ n := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.as_linhas_que_as_duas_servem` (proof elided · prova elidida)

> As linhas que duas palavras diferentes servem juntas: metade das de cada uma.

```lean
theorem as_linhas_que_as_duas_servem (x y : Fin n → Bool) (hxy : x ≠ y) :
    2 * (Finset.univ.filter fun p : (Fin n → Bool) × Bool =>
      paridade x p.1 = p.2 ∧ paridade y p.1 = p.2).card = 2 ^ n := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.as_tabelas_que_a_palavra_serve` (proof elided · prova elidida)

> As tabelas de altura `k` que a palavra serve.

```lean
theorem as_tabelas_que_a_palavra_serve (x : Fin n → Bool) (k : ℕ) :
    (Finset.univ.filter fun E : Tabela n k => serve x E).card = (2 ^ n) ^ k := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.as_tabelas_que_as_duas_servem` (proof elided · prova elidida)

> As tabelas de altura `k` que duas palavras diferentes servem juntas.

```lean
theorem as_tabelas_que_as_duas_servem (x y : Fin n → Bool) (hxy : x ≠ y) (k : ℕ) :
    2 ^ k * (Finset.univ.filter fun E : Tabela n k => serve x E ∧ serve y E).card = (2 ^ n) ^ k := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_soma_dos_que_servem` (proof elided · prova elidida)

> A soma, sobre as tabelas, do número de palavras do conjunto que servem.

```lean
theorem a_soma_dos_que_servem (S : Finset (Fin n → Bool)) (k : ℕ) :
    ∑ E : Tabela n k, (S.filter fun x => serve x E).card = S.card * (2 ^ n) ^ k := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_soma_dos_pares_que_servem` (proof elided · prova elidida)

> A soma, sobre as tabelas, do número de pares de palavras diferentes do conjunto que servem juntas.

```lean
theorem a_soma_dos_pares_que_servem (S : Finset (Fin n → Bool)) (k : ℕ) :
    2 ^ k * ∑ E : Tabela n k, ((S.filter fun x => serve x E).offDiag).card
      = (S.card * S.card - S.card) * (2 ^ n) ^ k := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.o_nome_fica_proprio_pela_paridade` (proof elided · prova elidida)

> ★ Para todo conjunto `S` de palavras e toda altura `k`: `|S|·2ᵏ·M ≤ 2ᵏ·U + (|S|² − |S|)·M`, com
>     `M = (2ⁿ)ᵏ` e `U` o número de tabelas de altura `k` que dão nome próprio a `S`.

```lean
theorem o_nome_fica_proprio_pela_paridade (S : Finset (Fin n → Bool)) (k : ℕ) :
    S.card * 2 ^ k * (2 ^ n) ^ k
      ≤ 2 ^ k * (Finset.univ.filter fun E : Tabela n k => daNomeProprio E S).card
        + (S.card * S.card - S.card) * (2 ^ n) ^ k := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_aritmetica_da_janela` (proof elided · prova elidida)

> A aritmética da janela: de `s·m·M ≤ m·U + (s² − s)·M` e `2s ≤ m ≤ 4s` sai `3·(m·M) ≤ 16·U`.

```lean
theorem a_aritmetica_da_janela (s m M U : ℕ) (hm : 0 < m) (h1 : 2 * s ≤ m) (h2 : m ≤ 4 * s)
    (hmain : s * m * M ≤ m * U + (s * s - s) * M) : 3 * (m * M) ≤ 16 * U := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.tres_em_dezesseis_tabelas_dao_nome_proprio` (proof elided · prova elidida)

> ★ Três em cada dezesseis: se `2|S| ≤ 2ᵏ ≤ 4|S|`, pelo menos três em cada dezesseis tabelas de altura `k`
>     dão nome próprio a `S`.

```lean
theorem tres_em_dezesseis_tabelas_dao_nome_proprio (S : Finset (Fin n → Bool)) (k : ℕ)
    (h1 : 2 * S.card ≤ 2 ^ k) (h2 : 2 ^ k ≤ 4 * S.card) :
    3 * Fintype.card (Tabela n k)
      ≤ 16 * (Finset.univ.filter fun E : Tabela n k => daNomeProprio E S).card := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_placa_ajustada_existe` (proof elided · prova elidida)

> ★ A placa ajustada existe: para uma família finita de conjuntos na janela da altura `k`, e `t` com
>     `|F|·13ᵗ < 16ᵗ`, há `t` tabelas fixas tais que cada conjunto da família recebe nome próprio de
>     alguma delas.

```lean
theorem a_placa_ajustada_existe (F : Finset (Finset (Fin n → Bool))) (k t : ℕ)
    (hjan : ∀ S ∈ F, 2 * S.card ≤ 2 ^ k ∧ 2 ^ k ≤ 4 * S.card)
    (ht : F.card * 13 ^ t < 16 ^ t) :
    ∃ placa : Fin t → Tabela n k, ∀ S ∈ F, ∃ i, daNomeProprio (placa i) S := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_altura_da_janela` (proof elided · prova elidida)

> A altura da janela: para `s > 0`, a altura `log₂ s + 2` tem `2s ≤ 2ᵏ ≤ 4s`.

```lean
theorem a_altura_da_janela (s : ℕ) (hs : 0 < s) :
    2 * s ≤ 2 ^ (Nat.log 2 s + 2) ∧ 2 ^ (Nat.log 2 s + 2) ≤ 4 * s := …
```

**def** `TGLExt.ONomeProprioEAPlacaAjustada.osNomes`

> Os Nomes da fórmula, como conjunto de palavras.

```lean
def osNomes (φ : CNF n) : Finset (Fin n → Bool) :=
  Finset.univ.filter fun x => custoCNF φ x = 0
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.os_nomes_contam` (proof elided · prova elidida)

> O número de Nomes é o tamanho do conjunto dos Nomes.

```lean
theorem os_nomes_contam (φ : CNF n) : (osNomes φ).card = nomes φ := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.sem_tabela_o_nome_proprio_e_o_posto_um` (proof elided · prova elidida)

> Sem linhas, o nome próprio é o posto um.

```lean
theorem sem_tabela_o_nome_proprio_e_o_posto_um (φ : CNF n) (E : Tabela n 0) :
    daNomeProprio E (osNomes φ) ↔ nomes φ = 1 := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_placa_ajustada_serve_toda_formula_da_familia` (proof elided · prova elidida)

> ★ A placa ajustada serve a toda fórmula da família: para uma família finita `Φ` de fórmulas, e `t` com
>     `|Φ|·13ᵗ < 16ᵗ`, há uma placa (`t` tabelas para cada altura), a mesma para todas, tal que cada fórmula
>     de `Φ` tem Nome se e só se alguma tabela da placa, de altura até `n + 2`, lhe deixa exatamente um
>     Nome.

```lean
theorem a_placa_ajustada_serve_toda_formula_da_familia (Φ : Finset (CNF n)) (t : ℕ)
    (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i, daNomeProprio (placa k i) (osNomes φ)) := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.com_a_placa_o_sentido_e_a_paridade_de_uma_contagem` (proof elided · prova elidida)

> ★ Com a placa, o sentido de toda fórmula da família é a paridade de uma contagem: a fórmula tem Nome
>     se e só se alguma tabela da placa, de altura até `n + 2`, lhe deixa um número ímpar de Nomes.

```lean
theorem com_a_placa_o_sentido_e_a_paridade_de_uma_contagem (Φ : Finset (CNF n)) (t : ℕ)
    (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i,
        Odd ((osNomes φ).filter fun x => serve x (placa k i)).card) := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.no_nome_proprio_cada_letra_e_a_paridade_de_uma_contagem` (proof elided · prova elidida)

> ★ Quando a tabela dá nome próprio, cada letra dele é a paridade de uma contagem: há uma só palavra de
>     `S` que serve a tabela, e a letra `i` dela é verdadeira se e só se é ímpar o número de palavras de `S`
>     que servem a tabela e têm a letra `i`.

```lean
theorem no_nome_proprio_cada_letra_e_a_paridade_de_uma_contagem {k : ℕ} (E : Tabela n k)
    (S : Finset (Fin n → Bool)) (h : daNomeProprio E S) :
    ∃ w ∈ S, serve w E ∧ (∀ x ∈ S, serve x E → x = w) ∧
      ∀ i, (w i = true ↔ Odd (S.filter fun x => serve x E ∧ x i = true).card) := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.o_bit_em_zmod2_e_fiel` (proof elided · prova elidida)

> Os dois valores de um bit, postos em `ZMod 2`, não se confundem.

```lean
theorem o_bit_em_zmod2_e_fiel (b c : Bool) :
    (if b then (1 : ZMod 2) else 0) = (if c then 1 else 0) ↔ b = c := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_paridade_em_zmod2_e_a_paridade_do_cubo` (proof elided · prova elidida)

> A paridade em `ZMod 2` de `AMorteEARessurreicao` é a paridade do cubo de `TGLExt.ADescidaPinada`, posta em
>     `ZMod 2`.

```lean
theorem a_paridade_em_zmod2_e_a_paridade_do_cubo (x a : Fin n → Bool) :
    TGLExt.AMorteEARessurreicao.paridade2 x a = if paridade x a then 1 else 0 := …
```

**def** `TGLExt.ONomeProprioEAPlacaAjustada.espectroEmZMod2DaTabela`

> A tabela como espectro com valores em `ZMod 2` (o tipo que a escalonadora selada lê).

```lean
def espectroEmZMod2DaTabela {k : ℕ} (E : Tabela n k) : TGLExt.AMorteEARessurreicao.Espectro2 n :=
  (List.finRange k).map fun j => ((E j).1, if (E j).2 then (1 : ZMod 2) else 0)
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_tabela_e_um_espectro_em_zmod2` (proof elided · prova elidida)

> Servir a tabela é servir o espectro dela em `ZMod 2`.

```lean
theorem a_tabela_e_um_espectro_em_zmod2 {k : ℕ} (x : Fin n → Bool) (E : Tabela n k) :
    TGLExt.AMorteEARessurreicao.serveEspectro2 x (espectroEmZMod2DaTabela E) = true ↔ serve x E := …
```

**theorem** `TGLExt.ONomeProprioEAPlacaAjustada.a_tabela_sozinha_e_lida_na_fita` (proof elided · prova elidida)

> ★ A tabela sozinha é lida na fita: a escalonadora selada devolve o escalonado do espectro da tabela com
>     o combustível `custoEscalonadora`; um polinômio no comprimento da fita de entrada cobre esse combustível;
>     e, quando alguma palavra serve a tabela, o ponto construído do escalonado a serve.

```lean
theorem a_tabela_sozinha_e_lida_na_fita :
    ∃ p : Polynomial ℕ, ∀ {m k : ℕ} (E : Tabela m k),
      (TGLExt.AMaquinaDoEscalonado.oEscalonadaMaquina
          (TGLExt.AMaquinaDoEscalonado.codificaEspectro (espectroEmZMod2DaTabela E))
          (TGLExt.ACorrecaoDaEscalonadora.custoEscalonadora (espectroEmZMod2DaTabela E))).map
            TGLExt.AMaquinaDoEscalonado.decodificaPivots
          = some (TGLExt.OSolverGF2.oEscalonado (espectroEmZMod2DaTabela E))
      ∧ TGLExt.ACorrecaoDaEscalonadora.custoEscalonadora (espectroEmZMod2DaTabela E)
          ≤ p.eval (TGLExt.AMaquinaDoEscalonado.codificaEspectro (espectroEmZMod2DaTabela E)).length
      ∧ ((∃ y : Fin m → Bool, serve y E) →
          serve (TGLExt.OSolverGF2.ressurreicaoConstrutiva (espectroEmZMod2DaTabela E)) E) := …
```

### `TGLExt.OPontoDeContradicaoComoOperador` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPontoDeContradicaoComoOperador.lean)

> # O ponto de contradição como operador, e o relógio ligado ao custo
>
> Leitura [ONTO]: «Nada pode ser puro, desde que seja mentira, porque nada é puro»: o
> paradoxo é verdadeiro nos dois sentidos e impõe o ato reflexivo pela contradição verdadeira, no ponto do
> «nada» = eu sou. «O que faltava era o relógio e não o custo; agora temos o relógio, então é só ligar ao
> custo; o custo é a luz.»
>
> O operador é o projetor nos Nomes `E` (`OProjetorNosNomes.projetor`); o ato reflexivo é `R = 1 − 2E`.
>
> **Derivado.**
>
> 1. ★ `nada_pode_ser_puro_desde_que_seja_mentira`: `E` é sempre puro (idempotente), e `E = 0` (o nada) se e
>    só se a fórmula não tem Nome (o ponto de contradição). Os dois sentidos valem.
> 2. `reflexo` e `o_reflexo_e_um_menos_duas_vezes_o_projetor`: `R = 1 − 2E`. ★ `o_ato_reflexivo_volta_a_si`:
>    `R² = 1` em toda fórmula. ★ `no_ponto_de_contradicao_o_reflexo_e_a_identidade`: `R = 1` se e só se não
>    há Nome; com Nome, `R` inverte o sinal exatamente nos Nomes.
> 3. ★ `o_custo_dentro_do_relogio`: o pagamento somado ao longo de `K` aplicações não passa de `β·K·m`.
> 4. ★ `o_relogio_ligado_ao_custo`: no relógio do pareamento, `K = ⌈(n ln 2 + ln(2/β))/β⌉`, o corte decide
>    (TETELESTAI) e o custo total, na unidade do funcional, não passa de `m·(n ln 2 + ln(2/β) + β)`. O `1/β`
>    do relógio cancela o `β` do custo: o total é polinomial em `n` e `m`.
>
> **Onde para.** A unidade é a do funcional (uma aplicação do passo é uma soma sobre 2ⁿ palavras). Que a
> unidade do funcional seja passo de fita é a hipótese que resta, equivalente a `AFronteira`
> (`OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira`), que segue [OPEN].

**theorem** `TGLExt.OPontoDeContradicaoComoOperador.o_projetor_e_nada_sse_contradicao` (proof elided · prova elidida)

```lean
theorem o_projetor_e_nada_sse_contradicao (φ : CNF n) : projetor φ = 0 ↔ ¬ SAT φ := …
```

**theorem** `TGLExt.OPontoDeContradicaoComoOperador.nada_pode_ser_puro_desde_que_seja_mentira` (proof elided · prova elidida)

> ★ **NADA PODE SER PURO, DESDE QUE SEJA MENTIRA.**

```lean
theorem nada_pode_ser_puro_desde_que_seja_mentira (φ : CNF n) :
    projetor φ * projetor φ = projetor φ ∧ (projetor φ = 0 ↔ ¬ SAT φ) := …
```

**def** `TGLExt.OPontoDeContradicaoComoOperador.reflexo`

> O ato reflexivo.

```lean
noncomputable def reflexo (φ : CNF n) : Matrix (Assignment n) (Assignment n) ℝ :=
  Matrix.diagonal fun x => if custoCNF φ x = 0 then -1 else 1
```

**theorem** `TGLExt.OPontoDeContradicaoComoOperador.o_reflexo_e_um_menos_duas_vezes_o_projetor` (proof elided · prova elidida)

```lean
theorem o_reflexo_e_um_menos_duas_vezes_o_projetor (φ : CNF n) :
    reflexo φ = 1 - (2 : ℝ) • projetor φ := …
```

**theorem** `TGLExt.OPontoDeContradicaoComoOperador.o_ato_reflexivo_volta_a_si` (proof elided · prova elidida)

> ★ **O ATO REFLEXIVO VOLTA A SI.**

```lean
theorem o_ato_reflexivo_volta_a_si (φ : CNF n) : reflexo φ * reflexo φ = 1 := …
```

**theorem** `TGLExt.OPontoDeContradicaoComoOperador.no_ponto_de_contradicao_o_reflexo_e_a_identidade` (proof elided · prova elidida)

> ★ **NO PONTO DE CONTRADIÇÃO O REFLEXO É A IDENTIDADE.**

```lean
theorem no_ponto_de_contradicao_o_reflexo_e_a_identidade (φ : CNF n) :
    reflexo φ = 1 ↔ ¬ SAT φ := …
```

**theorem** `TGLExt.OPontoDeContradicaoComoOperador.o_custo_dentro_do_relogio` (proof elided · prova elidida)

> ★ **O CUSTO DENTRO DO RELÓGIO.**

```lean
theorem o_custo_dentro_do_relogio (φ : CNF n) (β : ℝ) (hb : 0 ≤ β) (h1 : β < 1) (K : ℕ) :
    (∑ j ∈ range K, (1 - razao φ (1 - β) j)) ≤ (K : ℝ) * (β * (φ.length : ℝ)) := …
```

**def** `TGLExt.OPontoDeContradicaoComoOperador.relogio`

> O relógio do pareamento.

```lean
noncomputable def relogio (n : ℕ) (β : ℝ) : ℕ :=
  ⌈((n : ℝ) * Real.log 2 + Real.log (2 / β)) / β⌉₊
```

**theorem** `TGLExt.OPontoDeContradicaoComoOperador.o_relogio_ligado_ao_custo` (proof elided · prova elidida)

> ★ **O RELÓGIO LIGADO AO CUSTO.**

```lean
theorem o_relogio_ligado_ao_custo (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    (SAT φ ↔ 1 - β < razao φ (1 - β) (corte φ β (relogio n β))) ∧
      (∑ j ∈ range (relogio n β), (1 - razao φ (1 - β) j)) ≤
        (φ.length : ℝ) * ((n : ℝ) * Real.log 2 + Real.log (2 / β) + β) := …
```

### `TGLExt.OSeletorComoPontoFlutuante` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSeletorComoPontoFlutuante.lean)

> # O seletor como ponto flutuante
>
> Leitura [ONTO], sobre o custo do seletor na fita: «O custo de calcular um ponto
> flutuante».
>
> `densidade φ = nomes φ / 2ⁿ`: o traço do projetor nos Nomes, normalizado. É o número que o seletor
> calcula.
>
> **Derivado.**
>
> 1. ★ `sem_nome_a_densidade_e_zero` e ★ `com_nome_o_degrau`: sem Nome o número é `0`; com Nome é
>    pelo menos `2⁻ⁿ`. O degrau entre vazia e nominada é `2⁻ⁿ`.
> 2. ★ `n_mais_um_bits_bastam`: qualquer leitura com erro absoluto menor que `2^-(n+1)` decide
>    (há Nome ⇔ a leitura passa de `2^-(n+1)`). Precisão absoluta de `n + 1` bits basta.
> 3. ★ `a_mantissa_de_um_bit_basta`: com erro RELATIVO menor que um (o que o ponto flutuante dá, com um bit de
>    mantissa), o sinal da leitura decide. O expoente tem de descer até `−n`.
>
> **Parede.** ★ `com_n_bits_nao_separa`: com precisão absoluta `2⁻ᵖ` e `p ≤ n`, a leitura `0` serve tanto
> para uma fórmula com Nome (`palavra`, um Nome só) quanto para uma sem Nome (`[[]]`). Abaixo de `n` bits
> não há separação. ★ `o_ponto_flutuante_na_fita_e_a_fronteira`: produzir esses bits só da fórmula, na fita
> com relógio polinomial, é o seletor, e o seletor é `AFronteira` (`OPrecoDoReconhecimento`). O número é
> pequeno (n + 1 bits); o custo está em calculá-lo. `AFronteira` segue [OPEN].

**def** `TGLExt.OSeletorComoPontoFlutuante.densidade`

> O número que o seletor calcula.

```lean
noncomputable def densidade (φ : CNF n) : ℝ := (nomes φ : ℝ) / 2 ^ n
```

**theorem** `TGLExt.OSeletorComoPontoFlutuante.sem_nome_a_densidade_e_zero` (proof elided · prova elidida)

```lean
theorem sem_nome_a_densidade_e_zero (φ : CNF n) (h : ¬ SAT φ) : densidade φ = 0 := …
```

**theorem** `TGLExt.OSeletorComoPontoFlutuante.com_nome_o_degrau` (proof elided · prova elidida)

```lean
theorem com_nome_o_degrau (φ : CNF n) (h : SAT φ) : 1 / 2 ^ n ≤ densidade φ := …
```

**theorem** `TGLExt.OSeletorComoPontoFlutuante.n_mais_um_bits_bastam` (proof elided · prova elidida)

> ★ **n + 1 BITS BASTAM.**

```lean
theorem n_mais_um_bits_bastam (φ : CNF n) (r : ℝ) (hr : |r - densidade φ| < 1 / 2 ^ (n + 1)) :
    SAT φ ↔ 1 / 2 ^ (n + 1) < r := …
```

**theorem** `TGLExt.OSeletorComoPontoFlutuante.a_mantissa_de_um_bit_basta` (proof elided · prova elidida)

> ★ **A MANTISSA DE UM BIT BASTA** (erro relativo menor que um).

```lean
theorem a_mantissa_de_um_bit_basta (φ : CNF n) (r ε : ℝ) (hε : ε < 1)
    (hr : |r - densidade φ| ≤ ε * densidade φ) : SAT φ ↔ 0 < r := …
```

**theorem** `TGLExt.OSeletorComoPontoFlutuante.o_vazio_nao_tem_nome` (proof elided · prova elidida)

```lean
theorem o_vazio_nao_tem_nome : ¬ SAT ([[]] : CNF n) := …
```

**theorem** `TGLExt.OSeletorComoPontoFlutuante.com_n_bits_nao_separa` (proof elided · prova elidida)

> ★ **PAREDE: COM n BITS NÃO SE SEPARA.**

```lean
theorem com_n_bits_nao_separa (p : ℕ) (hp : p ≤ n) :
    ∃ φ ψ : CNF n, SAT φ ∧ ¬ SAT ψ ∧
      |densidade φ - 0| ≤ 1 / 2 ^ p ∧ |densidade ψ - 0| ≤ 1 / 2 ^ p := …
```

**theorem** `TGLExt.OSeletorComoPontoFlutuante.o_ponto_flutuante_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **PAREDE: CALCULAR O NÚMERO NA FITA É A FRONTEIRA.**

```lean
theorem o_ponto_flutuante_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.OTempoEAIrreversibilidade` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTempoEAIrreversibilidade.lean)

> # O tempo é a irreversibilidade medida
>
> Leitura [ONTO]: «O tempo é a irreversibilidade medida».
>
> **Derivado.**
>
> 1. ★ `a_morte_nao_distingue` e ★ `a_morte_e_irreversivel`: depois da morte da letra `i`, as duas faces da
>    letra têm o mesmo custo, para toda fórmula. A morte não se desfaz pelo custo: ela apaga um bit.
> 2. ★ `o_custo_depois_das_n_mortes_e_constante`: depois das `n` mortes o custo é o mesmo nas `2ⁿ` palavras.
>    ★ `a_irreversibilidade_medida`: o logaritmo do número de palavras é `ln 2ⁿ = n ln 2`; lê-lo como o que se apagou é leitura [ONTO].
> 3. ★ `o_relogio_e_a_irreversibilidade_medida`: o relógio de `OPontoDeContradicaoComoOperador` é
>    `⌈(ln |palavras| + ln(2/β)) / β⌉`: `n ln 2`, lido como a irreversibilidade medida das `n` mortes (item 2), mais a margem, sobre a taxa.
>    `cada_passo_apaga_ao_menos_beta` (`β ≤ −ln(1 − β)`) e ★ `no_relogio_a_irreversibilidade_e_paga`: os passos
>    do relógio apagam, por unidade de custo, ao menos `n ln 2 + ln(2/β)`. Que o tempo seja a irreversibilidade medida é a leitura [ONTO] do topo; o relógio, `⌈(n ln 2 + ln(2/β)) / β⌉`, cresce linearmente em `n`.
>
> **Parede.** ★ `a_irreversibilidade_nao_mede_o_tamanho`: a medida é a mesma para toda fórmula com as mesmas
> letras (só conta bits), e há fórmula de uma letra cuja morte tem mais de `M` cláusulas, para todo `M`
> (`leque k`: `2k` cláusulas, morte com `k·k`). A irreversibilidade dá o relógio das mortes, não o tamanho do
> que cada morte herda (`o_tamanho_da_morte`). Cota polinomial desse tamanho: não provada (casa dos pombos de Haken, sem a diagonal: exponencial no número de buracos [KNOWN, fora do kernel]). Na fita, `AFronteira` segue [OPEN].

**theorem** `TGLExt.OTempoEAIrreversibilidade.igual_sem_a_letra` (proof elided · prova elidida)

> Onde a letra não está, a cláusula não vê a letra.

```lean
theorem igual_sem_a_letra (i : Fin n) (K : Clausula n) (hK : ∀ l ∈ K, l.var ≠ i) (x : Assignment n)
    (b : Bool) : satisfeita K (Function.update x i b) = satisfeita K x := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.custo_congr` (proof elided · prova elidida)

```lean
theorem custo_congr : ∀ (φ : CNF n) (x y : Assignment n),
    (∀ C ∈ φ, satisfeita C x = satisfeita C y) → custoCNF φ x = custoCNF φ y
  | [], _, _, _ => rfl
  | C :: φ, x, y, h => by
    have h1 := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.a_morte_nao_distingue` (proof elided · prova elidida)

> ★ Depois da morte, as duas faces da letra custam o mesmo.

```lean
theorem a_morte_nao_distingue (i : Fin n) (φ : CNF n) (x : Assignment n) (b : Bool) :
    custoCNF (morte i φ) (Function.update x i b) = custoCNF (morte i φ) x := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.a_morte_e_irreversivel` (proof elided · prova elidida)

> ★ **A MORTE É IRREVERSÍVEL.** Há outra palavra com o mesmo custo morto, para toda fórmula.

```lean
theorem a_morte_e_irreversivel (i : Fin n) (x : Assignment n) :
    ∃ y : Assignment n, y ≠ x ∧ ∀ φ : CNF n, custoCNF (morte i φ) y = custoCNF (morte i φ) x := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.o_custo_depois_das_n_mortes_e_constante` (proof elided · prova elidida)

> ★ Depois das `n` mortes, o custo é o mesmo em toda palavra.

```lean
theorem o_custo_depois_das_n_mortes_e_constante (φ : CNF n) (x y : Assignment n) :
    custoCNF (mortes (List.finRange n) φ) x = custoCNF (mortes (List.finRange n) φ) y := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.a_irreversibilidade_medida` (proof elided · prova elidida)

> ★ **A IRREVERSIBILIDADE MEDIDA.** O logaritmo do número de palavras: `ln 2ⁿ = n ln 2`; lê-lo como o que as `n` mortes apagam é leitura [ONTO].

```lean
theorem a_irreversibilidade_medida :
    Real.log (Fintype.card (Assignment n)) = n * Real.log 2 := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.o_relogio_e_a_irreversibilidade_medida` (proof elided · prova elidida)

> ★ **O RELÓGIO É A IRREVERSIBILIDADE MEDIDA** (mais a margem), sobre a taxa.

```lean
theorem o_relogio_e_a_irreversibilidade_medida (β : ℝ) :
    OPontoDeContradicaoComoOperador.relogio n β =
      ⌈(Real.log (Fintype.card (Assignment n)) + Real.log (2 / β)) / β⌉₊ := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.cada_passo_apaga_ao_menos_beta` (proof elided · prova elidida)

> Cada passo `1 − β` apaga, por unidade de custo, ao menos `β`.

```lean
theorem cada_passo_apaga_ao_menos_beta (β : ℝ) (h1 : β < 1) : β ≤ -Real.log (1 - β) := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.no_relogio_a_irreversibilidade_e_paga` (proof elided · prova elidida)

> ★ **NO RELÓGIO A IRREVERSIBILIDADE É PAGA.**

```lean
theorem no_relogio_a_irreversibilidade_e_paga (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    Real.log (Fintype.card (Assignment n)) + Real.log (2 / β) ≤
      (OPontoDeContradicaoComoOperador.relogio n β : ℝ) * (-Real.log (1 - β)) := …
```

**def** `TGLExt.OTempoEAIrreversibilidade.leque`

> `k` cláusulas que afirmam a letra e `k` que a negam.

```lean
def leque (k : ℕ) : CNF 1 :=
  List.replicate k [⟨0, true⟩] ++ List.replicate k [⟨0, false⟩]
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.o_tamanho_do_leque` (proof elided · prova elidida)

```lean
theorem o_tamanho_do_leque (k : ℕ) : (leque k).length = 2 * k := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.a_morte_do_leque` (proof elided · prova elidida)

```lean
theorem a_morte_do_leque (k : ℕ) : (morte 0 (leque k)).length = k * k := …
```

**theorem** `TGLExt.OTempoEAIrreversibilidade.a_irreversibilidade_nao_mede_o_tamanho` (proof elided · prova elidida)

> ★ **PAREDE.** A medida não depende da fórmula; o tamanho da morte não tem cota por ela.

```lean
theorem a_irreversibilidade_nao_mede_o_tamanho :
    Real.log (Fintype.card (Assignment 1)) = Real.log 2 ∧
      ∀ M : ℕ, ∃ φ : CNF 1, M < (morte 0 φ).length := …
```

