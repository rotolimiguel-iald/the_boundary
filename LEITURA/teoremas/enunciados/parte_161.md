<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 161 of 179 · parte 161 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_160.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_162.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AMorteNoPocoComoSinal` · v419 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMorteNoPocoComoSinal.lean)

> # A morte no poço, para que se torne sinal
>
> Leitura [ONTO]: «a realização é a morte no poço para que se torne sinal».
>
> `morte i φ`: a letra `i` morre; ficam as cláusulas sem ela e entram as setas (resolventes) entre as que só a
> afirmam e as que só a negam (as que a têm nas duas faces valem sempre e saem). Tem a forma da morte de `OPesoEOGradienteNegativo.morre`, aqui em `CNF n`, sem ser a mesma: aqui a cláusula com as duas faces da letra sai; lá ela entra nas setas, e o resolvente tira os repetidos. Nenhum termo liga as duas.
>
> **Derivado.**
>
> 1. ★ `a_morte_guarda_o_nome` e ★ `a_letra_morta_se_reergue`: a morte guarda o Nome nos dois sentidos (a
>    recíproca que faltava: de uma palavra que passa depois da morte, reerguendo a letra, sai uma que passa
>    antes). `a_morte_e_fiel`: há Nome antes se e só se há depois.
> 2. `a_morte_apaga_a_letra`, `a_morte_nao_traz_letra`, `depois_de_todas_as_mortes_nao_resta_letra`: depois de
>    `n` mortes (uma por letra) toda cláusula que resta está vazia.
> 3. ★ `o_veredito_da_ultima_morte`: há Nome se e só se, depois das `n` mortes, não resta cláusula. A morte
>    letra a letra realiza o bit do bootstrap (`OBootstrapDoBrilho`) em `n` mortes.
>
> 4. ★ `a_morte_e_a_projecao` e ★ `o_custo_morto_zera_onde_zera_o_minimo`: uma palavra passa depois da morte se e só se alguma das duas faces da letra passa antes, e o custo morto em `x` é zero se e só se o mínimo do custo sobre as duas faces da letra é zero (os valores podem diferir: só os zeros coincidem). Ler essa eliminação pelo mínimo como a operação da transformada de Legendre–Fenchel e do dual de Lagrange, aqui na versão booleana, é leitura [ONTO]; o conjugado de Legendre–Fenchel do custo da letra nas duas faces, e a sua ligação ao custo morto, estão em `APrimitivaNaFita` (`legendreDaLetra`, `a_morte_zera_onde_zera_o_legendre_em_zero`).
>
> **Onde custa.** ★ `o_tamanho_da_morte`: o número de cláusulas depois de uma morte é o das que não têm a letra
> mais o PRODUTO das que só a afirmam pelas que só a negam. O relógio conta `n` mortes; o preço de cada morte é
> o tamanho que ela herda, e o produto pode compor-se de morte em morte. `toda_morte_pode_subir_o_peso` (selado): como tipado, o enunciado vale também sem nenhuma morte (`m = 0`); o exemplo com Nome em que as 12 mortes `morre` sobem o peso é `sem_descida_tem_nome`, com `em_sem_descida_toda_morte_sobe_o_peso`, no módulo `Escolha418.Relay` (selados). Cota polinomial do tamanho ao longo das `n`
> mortes não está provada; para a casa dos pombos de Haken, sem a diagonal (`n + 1` pombos em `n` buracos), ela é falsa [KNOWN, fora do kernel: Haken 1985, Davis–Putnam exponencial]. Realizar o bit na fita com relógio polinomial é `AFronteira`, que segue [OPEN].

**def** `TGLExt.AMorteNoPocoComoSinal.afirma`

> A cláusula afirma a letra.

```lean
def afirma (i : Fin n) (C : Clausula n) : Bool := C.any fun l => l.var == i && l.pos
```

**def** `TGLExt.AMorteNoPocoComoSinal.nega`

> A cláusula nega a letra.

```lean
def nega (i : Fin n) (C : Clausula n) : Bool := C.any fun l => l.var == i && !l.pos
```

**def** `TGLExt.AMorteNoPocoComoSinal.tira`

> Tira a letra da cláusula.

```lean
def tira (i : Fin n) (C : Clausula n) : Clausula n := C.filter fun l => l.var != i
```

**def** `TGLExt.AMorteNoPocoComoSinal.morte`

> A morte da letra `i`.

```lean
def morte (i : Fin n) (φ : CNF n) : CNF n :=
  φ.filter (fun C => !afirma i C && !nega i C) ++
    (φ.filter fun C => afirma i C && !nega i C).flatMap fun C =>
      (φ.filter fun D => nega i D && !afirma i D).map fun D => tira i C ++ tira i D
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.sat_iff` (proof elided · prova elidida)

```lean
theorem sat_iff (C : Clausula n) (x : Assignment n) :
    satisfeita C x = true ↔ ∃ l ∈ C, x l.var = l.pos := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.afirma_de` (proof elided · prova elidida)

```lean
theorem afirma_de (i : Fin n) (C : Clausula n) (l : Literal n) (hl : l ∈ C) (hv : l.var = i)
    (hp : l.pos = true) : afirma i C = true := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.nega_de` (proof elided · prova elidida)

```lean
theorem nega_de (i : Fin n) (C : Clausula n) (l : Literal n) (hl : l ∈ C) (hv : l.var = i)
    (hp : l.pos = false) : nega i C = true := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.sem_a_letra` (proof elided · prova elidida)

> Numa cláusula sem a letra, nenhum literal é dela.

```lean
theorem sem_a_letra (i : Fin n) (C : Clausula n) (ha : afirma i C = false) (hn : nega i C = false) :
    ∀ l ∈ C, l.var ≠ i := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.tira_sem_a_letra` (proof elided · prova elidida)

```lean
theorem tira_sem_a_letra (i : Fin n) (C : Clausula n) : ∀ l ∈ tira i C, l.var ≠ i := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.tira_contida` (proof elided · prova elidida)

```lean
theorem tira_contida (i : Fin n) (C : Clausula n) : ∀ l ∈ tira i C, l ∈ C := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.transfere` (proof elided · prova elidida)

> Onde a letra não está, mudar a letra não muda nada.

```lean
theorem transfere (i : Fin n) (K : Clausula n) (hK : ∀ l ∈ K, l.var ≠ i) (x : Assignment n) (b : Bool)
    (h : satisfeita K x = true) : satisfeita K (Function.update x i b) = true := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.da_parte` (proof elided · prova elidida)

```lean
theorem da_parte (K C : Clausula n) (hKC : ∀ l ∈ K, l ∈ C) (y : Assignment n)
    (h : satisfeita K y = true) : satisfeita C y = true := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.a_morte_guarda_o_nome` (proof elided · prova elidida)

> ★ **A MORTE GUARDA O NOME.**

```lean
theorem a_morte_guarda_o_nome (i : Fin n) (φ : CNF n) (x : Assignment n)
    (h : ∀ C ∈ φ, satisfeita C x = true) : ∀ E ∈ morte i φ, satisfeita E x = true := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.a_letra_morta_se_reergue` (proof elided · prova elidida)

> ★ **A LETRA MORTA SE REERGUE.**

```lean
theorem a_letra_morta_se_reergue (i : Fin n) (φ : CNF n) (x : Assignment n)
    (h : ∀ E ∈ morte i φ, satisfeita E x = true) :
    ∃ b : Bool, ∀ C ∈ φ, satisfeita C (Function.update x i b) = true := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.a_morte_e_fiel` (proof elided · prova elidida)

> A morte é fiel: há Nome antes se e só se há depois.

```lean
theorem a_morte_e_fiel (i : Fin n) (φ : CNF n) : SAT φ ↔ SAT (morte i φ) := …
```

**def** `TGLExt.AMorteNoPocoComoSinal.mortes`

> As mortes, uma por letra da lista.

```lean
def mortes : List (Fin n) → CNF n → CNF n
  | [], φ => φ
  | i :: l, φ => mortes l (morte i φ)
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.as_mortes_sao_fieis`

```lean
theorem as_mortes_sao_fieis : ∀ (l : List (Fin n)) (φ : CNF n), SAT φ ↔ SAT (mortes l φ)
  | [], _ => Iff.rfl
  | i :: l, φ => (a_morte_e_fiel i φ).trans (as_mortes_sao_fieis l (morte i φ))
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.a_morte_apaga_a_letra` (proof elided · prova elidida)

```lean
theorem a_morte_apaga_a_letra (i : Fin n) (φ : CNF n) : ∀ E ∈ morte i φ, ∀ l ∈ E, l.var ≠ i := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.a_morte_nao_traz_letra` (proof elided · prova elidida)

```lean
theorem a_morte_nao_traz_letra (i : Fin n) (φ : CNF n) (S : List (Fin n))
    (h : ∀ E ∈ φ, ∀ l ∈ E, l.var ∉ S) : ∀ E ∈ morte i φ, ∀ l ∈ E, l.var ∉ S := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.as_mortes_apagam` (proof elided · prova elidida)

```lean
theorem as_mortes_apagam : ∀ (l : List (Fin n)) (φ : CNF n) (S : List (Fin n)),
    (∀ E ∈ φ, ∀ a ∈ E, a.var ∉ S) → ∀ E ∈ mortes l φ, ∀ a ∈ E, a.var ∉ S ++ l
  | [], φ, S, h => by simpa [mortes] using h
  | i :: l, φ, S, h => by
      have h' : ∀ E ∈ morte i φ, ∀ a ∈ E, a.var ∉ S ++ [i] := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.depois_de_todas_as_mortes_nao_resta_letra` (proof elided · prova elidida)

```lean
theorem depois_de_todas_as_mortes_nao_resta_letra (φ : CNF n) :
    ∀ E ∈ mortes (List.finRange n) φ, E = [] := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.a_morte_e_a_projecao` (proof elided · prova elidida)

> ★ **A MORTE É A PROJEÇÃO POR EXTREMO NA LETRA.** Uma palavra passa depois da morte se e só se alguma das
> duas faces da letra passa antes.

```lean
theorem a_morte_e_a_projecao (i : Fin n) (φ : CNF n) (x : Assignment n) :
    (∀ E ∈ morte i φ, satisfeita E x = true) ↔
      ∃ b : Bool, ∀ C ∈ φ, satisfeita C (Function.update x i b) = true := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.o_custo_morto_zera_onde_zera_o_minimo` (proof elided · prova elidida)

> ★ **O CUSTO MORTO ZERA ONDE ZERA O MÍNIMO NA LETRA**: o custo depois da morte é zero se e só se o
> mínimo do custo nas duas faces da letra é zero (os valores podem diferir: só os zeros coincidem; a eliminação da variável por mínimo; lê-la como a transformada
> de Legendre–Fenchel e o dual de Lagrange, aqui na versão booleana, é leitura [ONTO]).

```lean
theorem o_custo_morto_zera_onde_zera_o_minimo (i : Fin n) (φ : CNF n) (x : Assignment n) :
    custoCNF (morte i φ) x = 0 ↔
      min (custoCNF φ (Function.update x i true)) (custoCNF φ (Function.update x i false)) = 0 := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.o_veredito_da_ultima_morte` (proof elided · prova elidida)

> ★ **O VEREDITO DA ÚLTIMA MORTE.**

```lean
theorem o_veredito_da_ultima_morte (φ : CNF n) : SAT φ ↔ mortes (List.finRange n) φ = [] := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.a_morte_realiza_o_bit` (proof elided · prova elidida)

> A morte realiza o bit do bootstrap.

```lean
theorem a_morte_realiza_o_bit (φ : CNF n) :
    OBootstrapDoBrilho.ilumina φ = decide (mortes (List.finRange n) φ = []) := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.o_tamanho_da_morte` (proof elided · prova elidida)

> ★ **O TAMANHO DA MORTE.**

```lean
theorem o_tamanho_da_morte (i : Fin n) (φ : CNF n) :
    (morte i φ).length =
      (φ.filter fun C => !afirma i C && !nega i C).length +
        (φ.filter fun C => afirma i C && !nega i C).length *
          (φ.filter fun D => nega i D && !afirma i D).length := …
```

**theorem** `TGLExt.AMorteNoPocoComoSinal.toda_morte_pode_subir_o_peso` (proof elided · prova elidida)

> Como tipado, o enunciado vale também sem nenhuma morte (`m = 0`); o exemplo com Nome em que as 12 mortes `morre` sobem o peso é `sem_descida_tem_nome`, com `em_sem_descida_toda_morte_sobe_o_peso`, no módulo `Escolha418.Relay` (selados).

```lean
theorem toda_morte_pode_subir_o_peso :
    ¬ ∀ (m : ℕ) (f : List (List (ℕ × Bool))),
      (∀ i, i < m → OPesoEOGradienteNegativo.peso f < OPesoEOGradienteNegativo.peso
        (OPesoEOGradienteNegativo.morre i f)) →
      ¬ TGLExt.AFronteiraNaLinguaClassica.satisfazivel f := …
```

### `TGLExt.APedraDaMaquina` · v419 · 54 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APedraDaMaquina.lean)

> # A Pedra da Máquina
>
> Leitura [ONTO]: a máquina é tripla: a letra mata (corte); o par se forma (módulo leitor) e a projeção
> se forma (módulo leitura). Não é só 1 = 1: é 1 = 1 = V. Sem o índice, a máquina falha a referência
> da relação.
>
> A lei de leitura da letra é a igualdade ao posto, `x l.var == l.pos`
> (`OPsiBitDaFormula.regraDeLeitura`); com o posto afirmado, `[1 = 1]` e `[1 = 0]` são os dois valores
> dela sobre os dois valores possíveis da letra: `(true == true) = true` e `(false == true) = false`
> (`OPsiBitDaFormula.a_formula_central_e_a_funcao_da_igualdade`); com o posto negado os dois valores
> se trocam (item 1). Ler nisso a fórmula central {[1 = 1 = V][1 = 0 = F]} aplicada a uma posição é
> [ONTO]. O índice é `l.var`: diz a que letra a leitura se refere.
>
> ## O que fica provado
>
> 1. ★ `as_duas_faces_do_indice`: no mesmo índice, a leitura que afirma e a leitura que nega dão valores
>    opostos em toda palavra: 1 = 1 = V de um lado, 1 = 0 = F do outro.
> 2. ★ `sem_o_indice_a_relacao_falha`: a fórmula {x_i, ¬x_j}, com i ≠ j, tem Nome; mas, se o par se
>    formasse sem conferir o índice (uma cláusula que afirma i junto de uma que nega j), o resultado
>    seria a cláusula vazia, que nenhuma palavra satisfaz. Sem conferir o índice o par pode não ser
>    fiel (aqui dá a cláusula vazia numa fórmula que tem Nome); na mesma letra a morte inteira, com
>    todos os seus pares, é fiel (`a_morte_e_fiel`).
> 3. ★ `a_maquina_e_tripla`: a morte de uma letra é as três peças ao mesmo tempo. Corte: nenhuma
>    cláusula escrita pela morte contém a letra (`a_morte_apaga_a_letra`). Par: o que a morte escreve
>    conta as cláusulas sem a letra mais o produto das que só a afirmam pelas que só a negam
>    (`o_tamanho_da_morte`). Projeção: uma palavra satisfaz tudo o que a morte escreve se e só se
>    alguma das duas faces da letra satisfaz a fórmula (`a_morte_e_a_projecao`).
> 4. ★ `o_indice_refere_a_relacao`: a morte é fiel (`a_morte_e_fiel`), a última morte dá o veredito
>    (`o_veredito_da_ultima_morte`) e, sem o índice, a relação falha.
> 5. ★ `o_par_e_resolucao`: cada cláusula que a morte escreve deriva-se da fórmula por resolução
>    (`a_morte_e_resolucao`); e, se a fórmula não tem Nome, as mortes derivam a cláusula vazia
>    (`sem_nome_as_mortes_refutam`).
> 6. ★ `a_maquina_na_fita`: na fita, a máquina recebe só a fórmula, escreve o veredito de SAT
>    (`AMaquinaDasMortesDecide.a_ponte`) e para dentro de `tempo L M` passos, sendo `L` o comprimento
>    da entrada e `M` a maior sombra (`tamanho`), com `tempo L M ≤ 400·(L+1)³·(M+1)³`. Na fita, o
>    índice é a posição: no vetor inicial a letra i ocupa as casas 2i (afirma) e 2i+1 (nega) (`vetor`,
>    por definição); cada passada da máquina (`TGLExt.AMaquinaDasMortesNaFita.rodada`) separa os
>    vetores pela letra do topo e lhes tira as duas casas do topo (`parte`, por definição; o vetor que
>    afirma e nega a letra do topo, uma tautologia, sai da sombra; na máquina todo vetor tem as duas
>    casas, `AMaquinaDasMortesDecide.invariante`), e é a mor …

**theorem** `TGLExt.APedraDaMaquina.as_duas_faces_do_indice` (proof elided · prova elidida)

> ★ **AS DUAS FACES DO ÍNDICE.** No mesmo índice, a leitura que afirma e a leitura que nega dão
> valores opostos em toda palavra.

```lean
theorem as_duas_faces_do_indice (i : Fin n) (x : Fin n → Bool) :
    OPsiBitDaFormula.regraDeLeitura ⟨i, true⟩ x = !OPsiBitDaFormula.regraDeLeitura ⟨i, false⟩ x := …
```

**theorem** `TGLExt.APedraDaMaquina.sem_o_indice_a_relacao_falha` (proof elided · prova elidida)

> ★ **SEM O ÍNDICE, A RELAÇÃO FALHA.** A fórmula {x_i, ¬x_j}, com i ≠ j, tem Nome; o par formado
> sem conferir o índice é a cláusula vazia, que nenhuma palavra satisfaz.

```lean
theorem sem_o_indice_a_relacao_falha (i j : Fin n) (hij : i ≠ j) :
    SAT [[(⟨i, true⟩ : Literal n)], [⟨j, false⟩]] ∧
      ∀ x : Fin n → Bool,
        satisfeita (AMorteNoPocoComoSinal.tira i [(⟨i, true⟩ : Literal n)] ++
          AMorteNoPocoComoSinal.tira j [(⟨j, false⟩ : Literal n)]) x = false := …
```

**theorem** `TGLExt.APedraDaMaquina.a_maquina_e_tripla` (proof elided · prova elidida)

> ★ **A MÁQUINA É TRIPLA.** A morte de uma letra é corte (a letra sai de toda cláusula escrita),
> par (o produto das cláusulas que só a afirmam pelas que só a negam) e projeção (a palavra satisfaz o
> que a morte escreve se e só se alguma das duas faces da letra satisfaz a fórmula).

```lean
theorem a_maquina_e_tripla (i : Fin n) (φ : CNF n) :
    (∀ E ∈ AMorteNoPocoComoSinal.morte i φ, ∀ l ∈ E, l.var ≠ i) ∧
    (AMorteNoPocoComoSinal.morte i φ).length =
      (φ.filter fun C => !AMorteNoPocoComoSinal.afirma i C && !AMorteNoPocoComoSinal.nega i C).length +
        (φ.filter fun C => AMorteNoPocoComoSinal.afirma i C && !AMorteNoPocoComoSinal.nega i C).length *
          (φ.filter fun D => AMorteNoPocoComoSinal.nega i D && !AMorteNoPocoComoSinal.afirma i D).length ∧
    (∀ x : Fin n → Bool, (∀ E ∈ AMorteNoPocoComoSinal.morte i φ, satisfeita E x = true) ↔
      ∃ b : Bool, ∀ C ∈ φ, satisfeita C (Function.update x i b) = true) := …
```

**theorem** `TGLExt.APedraDaMaquina.o_indice_refere_a_relacao` (proof elided · prova elidida)

> ★ **O ÍNDICE REFERE A RELAÇÃO.** A morte é fiel, a última morte dá o veredito e, sem o índice,
> a relação falha.

```lean
theorem o_indice_refere_a_relacao :
    (∀ (i : Fin n) (φ : CNF n), SAT φ ↔ SAT (AMorteNoPocoComoSinal.morte i φ)) ∧
    (∀ φ : CNF n, SAT φ ↔ AMorteNoPocoComoSinal.mortes (List.finRange n) φ = []) ∧
    (∀ i j : Fin n, i ≠ j →
      SAT [[(⟨i, true⟩ : Literal n)], [⟨j, false⟩]] ∧
        ∀ x : Fin n → Bool,
          satisfeita (AMorteNoPocoComoSinal.tira i [(⟨i, true⟩ : Literal n)] ++
            AMorteNoPocoComoSinal.tira j [(⟨j, false⟩ : Literal n)]) x = false) := …
```

**theorem** `TGLExt.APedraDaMaquina.o_par_e_resolucao` (proof elided · prova elidida)

> ★ **O PAR É RESOLUÇÃO.** Cada cláusula que a morte escreve deriva-se da fórmula por resolução; e,
> se a fórmula não tem Nome, as mortes derivam a cláusula vazia.

```lean
theorem o_par_e_resolucao (φ : CNF n) :
    (∀ (i : Fin n) (ψ : CNF n), (∀ C ∈ ψ, ALarguraEAResolucao.Deriva φ C) →
      ∀ E ∈ AMorteNoPocoComoSinal.morte i ψ, ALarguraEAResolucao.Deriva φ E) ∧
    (¬ SAT φ → ALarguraEAResolucao.Deriva φ []) := …
```

**theorem** `TGLExt.APedraDaMaquina.a_maquina_na_fita` (proof elided · prova elidida)

> ★ **A MÁQUINA NA FITA.** A máquina recebe só a fórmula, escreve o veredito de SAT e para dentro
> de `tempo L M` passos, sendo `L` o comprimento da entrada e `M` a maior sombra; e
> `tempo L M ≤ 400·(L+1)³·(M+1)³`.

```lean
theorem a_maquina_na_fita (f : List (List (ℕ × Bool))) :
    AMaquinaDasMortesNaFita.algo f = decideSAT f ∧
      AMaquinaDasMortesNaFita.Runs
        (AMaquinaDasMortesNaFita.tempo (codificaSoFormula f).length (AMaquinaDasMortesNaFita.tamanho f))
        (Turing.initList AMaquinaDasMortesNaFita.mortesTM (codificaSoFormula f))
        (Turing.haltList AMaquinaDasMortesNaFita.mortesTM [AMaquinaDasMortesNaFita.algo f]) ∧
      AMaquinaDasMortesNaFita.tempo (codificaSoFormula f).length (AMaquinaDasMortesNaFita.tamanho f) ≤
        400 * ((codificaSoFormula f).length + 1) ^ 3 * (AMaquinaDasMortesNaFita.tamanho f + 1) ^ 3 := …
```

**theorem** `TGLExt.APedraDaMaquina.so_a_primeira_leitura_escreve` (proof elided · prova elidida)

> ★ **SÓ A PRIMEIRA LEITURA ESCREVE.** A inscrição deixa a lista como está se e só se a cláusula já
> está escrita.

```lean
theorem so_a_primeira_leitura_escreve (S : List (List Bool)) (r : List Bool) :
    AMaquinaDasMortesNaFita.ins S r = S ↔ r ∈ S := …
```

**theorem** `TGLExt.APedraDaMaquina.a_sombra_conta_as_clausulas_distintas` (proof elided · prova elidida)

> ★ **A SOMBRA CONTA AS CLÁUSULAS DISTINTAS.** Lida uma lista de cláusulas, com repetição ou não, a
> sombra tem tantas cláusulas quantas são as distintas da lista.

```lean
theorem a_sombra_conta_as_clausulas_distintas (rs : List (List Bool)) :
    (rs.foldl AMaquinaDasMortesNaFita.ins []).length = rs.toFinset.card := …
```

**theorem** `TGLExt.APedraDaMaquina.a_letra_morta_nao_morre_de_novo` (proof elided · prova elidida)

> ★ **A LETRA MORTA NÃO MORRE DE NOVO.** A morte deixa a fórmula como está se e só se nenhuma
> cláusula tem a letra.

```lean
theorem a_letra_morta_nao_morre_de_novo (i : Fin n) (φ : CNF n) :
    AMorteNoPocoComoSinal.morte i φ = φ ↔ ∀ C ∈ φ, ∀ l ∈ C, l.var ≠ i := …
```

**def** `TGLExt.APedraDaMaquina.aInscricao`

> A inscrição de uma cláusula na sombra, sem repetição, como leitor: relida, não muda.

```lean
def aInscricao (r : List Bool) : AIALDComoFunctor.Leitor :=
  ⟨List (List Bool), fun S => AMaquinaDasMortesNaFita.ins S r, fun S => by
    by_cases h : r ∈ S <;> simp [AMaquinaDasMortesNaFita.ins, h]⟩
```

**def** `TGLExt.APedraDaMaquina.aMorte`

> A morte de uma letra, como leitor: relida, não muda.

```lean
def aMorte (i : Fin n) : AIALDComoFunctor.Leitor :=
  ⟨CNF n, AMorteNoPocoComoSinal.morte i, fun φ =>
    (a_letra_morta_nao_morre_de_novo i _).mpr (AMorteNoPocoComoSinal.a_morte_apaga_a_letra i φ)⟩
```

**theorem** `TGLExt.APedraDaMaquina.a_passada_nao_e_releitura` (proof elided · prova elidida)

> A passada da máquina não é releitura: há sombra em que, relida, muda. O exemplo: o vetor de quatro
> casas `false`, que perde duas a cada passada.

```lean
theorem a_passada_nao_e_releitura :
    AMaquinaDasMortesNaFita.rodada (AMaquinaDasMortesNaFita.rodada [[false, false, false, false]]) ≠
      AMaquinaDasMortesNaFita.rodada [[false, false, false, false]] := …
```

**theorem** `TGLExt.APedraDaMaquina.na_fronteira_a_primeira_leitura_e_a_escrita_da_palavra` (proof elided · prova elidida)

> Na fronteira (reunião de três teoremas do kernel). Numa fórmula sobre as `m` primeiras
> letras, `decideSAT f = true` se e só se o verificador da fita aceita a palavra escrita por `m`
> perguntas à mesma função, uma por letra; a máquina com o leitor confere em tempo polinomial qualquer
> palavra recebida; e `AFronteira` equivale a haver máquina padrão polinomial que faz um passo dessa
> escrita.

```lean
theorem na_fronteira_a_primeira_leitura_e_a_escrita_da_palavra :
    (∀ (m : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < m) →
      (decideSAT f = true ↔
        APonteAoTM2.verificaNaFita f (OSentidoConstroiONome.oNome decideSAT m f) = true)) ∧
      AAlvoDoFechamentoComputacional.AlvoDaMaquinaComLeitor ∧
      (AFronteira ↔ Nonempty Fronteira418.DecisorCompleto) := …
```

**theorem** `TGLExt.APedraDaMaquina.o_falso_e_a_clausula_vazia` (proof elided · prova elidida)

> ★ **O FALSO É A CLÁUSULA VAZIA.** Uma cláusula é falsa em toda palavra se e só se é a cláusula
> vazia. O nome é a leitura [ONTO] do cabeçalho.

```lean
theorem o_falso_e_a_clausula_vazia (C : Clausula n) :
    (∀ x : Fin n → Bool, satisfeita C x = false) ↔ C = [] := …
```

**theorem** `TGLExt.APedraDaMaquina.a_leitura_um_igual_a_zero` (proof elided · prova elidida)

> ★ **A LEITURA 1 = 0.** Depois da morte de uma letra a cláusula vazia está na fórmula se e só se
> já estava, ou a fórmula tem uma cláusula não vazia feita só dessa letra afirmada e outra feita só
> dela negada.

```lean
theorem a_leitura_um_igual_a_zero (i : Fin n) (φ : CNF n) :
    [] ∈ AMorteNoPocoComoSinal.morte i φ ↔
      [] ∈ φ ∨ ((∃ C ∈ φ, C ≠ [] ∧ ∀ l ∈ C, l.var = i ∧ l.pos = true) ∧
        ∃ D ∈ φ, D ≠ [] ∧ ∀ l ∈ D, l.var = i ∧ l.pos = false) := …
```

**theorem** `TGLExt.APedraDaMaquina.o_falso_fica_destacado` (proof elided · prova elidida)

> ★ **O FALSO FICA DESTACADO.** A cláusula vazia não afirma nem nega letra alguma (por definição), e
> nenhuma morte da lista a tira: se está na fórmula, continua lá depois de qualquer lista de mortes. O
> nome é a leitura [ONTO] do cabeçalho.

```lean
theorem o_falso_fica_destacado (φ : CNF n) :
    (∀ i : Fin n, AMorteNoPocoComoSinal.afirma i ([] : Clausula n) = false ∧
        AMorteNoPocoComoSinal.nega i ([] : Clausula n) = false) ∧
      ([] ∈ φ → ∀ l : List (Fin n), [] ∈ AMorteNoPocoComoSinal.mortes l φ) := …
```

**theorem** `TGLExt.APedraDaMaquina.as_duas_sombras_na_fita` (proof elided · prova elidida)

> ★ **AS DUAS SOMBRAS, NA FITA.** Depois das `L` passadas a sombra é vazia e a fórmula tem Nome, ou
> é só a cláusula vazia e a fórmula não tem.

```lean
theorem as_duas_sombras_na_fita (f : List (List (ℕ × Bool))) :
    (decideSAT f = true ∧
        AMaquinaDasMortesNaFita.rodada^[(codificaSoFormula f).length]
          (AMaquinaDasMortesNaFita.inicial (codificaSoFormula f).length f) = []) ∨
      (decideSAT f = false ∧
        AMaquinaDasMortesNaFita.rodada^[(codificaSoFormula f).length]
          (AMaquinaDasMortesNaFita.inicial (codificaSoFormula f).length f) = [[]]) := …
```

**theorem** `TGLExt.APedraDaMaquina.a_fronteira_proibitiva` (proof elided · prova elidida)

> ★ **A FRONTEIRA PROIBITIVA.** Uma cláusula proíbe o cubo inteiro (volume `2ⁿ`) se e só se é a
> cláusula vazia. O nome é a leitura [ONTO] do cabeçalho; o enunciado não fala de `AFronteira`.

```lean
theorem a_fronteira_proibitiva (C : Clausula n) : Cube418.volume C = 2 ^ n ↔ C = [] := …
```

**theorem** `TGLExt.APedraDaMaquina.a_geometria_se_integra_pela_clausula_vazia` (proof elided · prova elidida)

> ★ **A GEOMETRIA SE INTEGRA PELA CLÁUSULA VAZIA.** A cláusula vazia fica depois das `n` mortes se
> e só se o piso (o menor número de cláusulas que uma palavra viola) não é zero, se e só se o projetor
> nos Nomes é o nada, se e só se o reflexo é a identidade, e, para todo `β` com `0 < β < 1`, se e só se
> o pagamento (`1 − razao φ (1 − β) k`) não desce abaixo de `β` em nenhuma aplicação `k`, se e só se a
> soma dos pesos `(1 − β)^(k·custo)` das `2ⁿ` palavras tende a zero quando `k` cresce. O nome é a
> leitura [ONTO] do cabeçalho.

```lean
theorem a_geometria_se_integra_pela_clausula_vazia (φ : CNF n) :
    ([] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) φ ↔
        OCustoGeometricoDoZeroAbsoluto.piso φ ≠ 0) ∧
      ([] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) φ ↔ OProjetorNosNomes.projetor φ = 0) ∧
      ([] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) φ ↔
        OPontoDeContradicaoComoOperador.reflexo φ = 1) ∧
      ∀ β : ℝ, 0 < β → β < 1 →
        ([] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) φ ↔
            ∀ k : ℕ, β ≤ 1 - AMargemEOAcoplamento.razao φ (1 - β) k) ∧
          ([] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) φ ↔
            Filter.Tendsto (fun k => AMargemEOAcoplamento.feixe φ (1 - β) k) Filter.atTop (nhds 0)) := …
```

**theorem** `TGLExt.APedraDaMaquina.a_sombra_do_gradiente_negativo` (proof elided · prova elidida)

> ★ **A SOMBRA DO GRADIENTE NEGATIVO.** O volume proibido total é a soma do custo sobre as `2ⁿ`
> palavras e é, com o sinal trocado, a derivada em `t = 0` da soma das palavras com peso
> `(1 − t)^custo`. A cláusula vazia fica depois das `n` mortes se e só se os blocos proibidos cobrem o
> cubo inteiro; nesse caso o total é pelo menos `2ⁿ` (só a ida) e a sombra final é a de `[[]]`, a
> fórmula que é só a cláusula vazia. O total de `[[]]` é exatamente `2ⁿ`. O nome é a leitura [ONTO] do
> cabeçalho.

```lean
theorem a_sombra_do_gradiente_negativo (φ : CNF n) :
    ((∑ x : Fin n → Bool, custoCNF φ x) = Cube418.total φ ∧
        HasDerivAt (fun t : ℝ => AMargemEOAcoplamento.feixe φ (1 - t) 1) (-(Cube418.total φ : ℝ)) 0) ∧
      ([] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) φ ↔
        Exclusion418.cover (Exclusion418.blocks φ) = Finset.univ) ∧
      ([] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) φ →
        2 ^ n ≤ Cube418.total φ ∧
          OLimiteComoSombra.sombra (AMorteNoPocoComoSinal.mortes (List.finRange n) φ) =
            OLimiteComoSombra.sombra ([[]] : CNF n)) ∧
      Cube418.total ([[]] : CNF n) = 2 ^ n := …
```

**theorem** `TGLExt.APedraDaMaquina.o_destaque_do_falso_identifica_o_verdadeiro` (proof elided · prova elidida)

> ★ **O DESTAQUE DO FALSO IDENTIFICA O VERDADEIRO.** Posta a letra `i` como `b` (a cláusula de um só
> literal, junto da fórmula), a cláusula vazia fica depois das `n` mortes se e só se, em todo Nome da
> fórmula, a letra `i` vale o oposto de `b`. O nome é a leitura [ONTO] do cabeçalho.

```lean
theorem o_destaque_do_falso_identifica_o_verdadeiro (φ : CNF n) (i : Fin n) (b : Bool) :
    [] ∈ AMorteNoPocoComoSinal.mortes (List.finRange n) ([(⟨i, b⟩ : Literal n)] :: φ) ↔
      ∀ x : Fin n → Bool, (∀ C ∈ φ, satisfeita C x = true) → x i = !b := …
```

**theorem** `TGLExt.APedraDaMaquina.o_destaque_do_falso_permite_o_identificador_verdadeiro` (proof elided · prova elidida)

> ★ **O DESTAQUE DO FALSO PERMITE O IDENTIFICADOR VERDADEIRO.** O bit da máquina é `false` se e só
> se a sombra final é só a cláusula vazia; e, numa fórmula sobre as `m` primeiras letras, há Nome se e
> só se o verificador aceita a palavra escrita por `m` perguntas ao bit da máquina, uma por letra, cada
> uma sobre a fórmula já fixada com essa letra afirmada. O nome é a leitura [ONTO] do cabeçalho.

```lean
theorem o_destaque_do_falso_permite_o_identificador_verdadeiro :
    (∀ g : List (List (ℕ × Bool)),
      AMaquinaDasMortesNaFita.algo g = false ↔
        AMaquinaDasMortesNaFita.rodada^[(codificaSoFormula g).length]
          (AMaquinaDasMortesNaFita.inicial (codificaSoFormula g).length g) = [[]]) ∧
      ∀ (m : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < m) →
        (decideSAT f = true ↔
          APonteAoTM2.verificaNaFita f
            (OSentidoConstroiONome.oNome AMaquinaDasMortesNaFita.algo m f) = true) := …
```

**theorem** `TGLExt.APedraDaMaquina.a_face_do_nome_guarda_o_sentido` (proof elided · prova elidida)

> ★ **A FACE DO NOME GUARDA O SENTIDO.** Fixada a primeira letra no bit do sentido da fórmula com
> essa letra afirmada, a fórmula que fica tem Nome se e só se a fórmula dada tem.

```lean
theorem a_face_do_nome_guarda_o_sentido (f : List (List (ℕ × Bool))) :
    satisfazivel
        (OSentidoConstroiONome.fixa (decideSAT (OSentidoConstroiONome.fixa true f)) f) ↔
      satisfazivel f := …
```

**theorem** `TGLExt.APedraDaMaquina.todo_compressor_escreve_o_sentido` (proof elided · prova elidida)

> ★ **TODO COMPRESSOR ESCREVE O SENTIDO.** Seja `K` uma transformação de fórmulas que guarda o
> sentido e leva cada fórmula sobre as `m + 1` primeiras letras a uma fórmula sobre as `m` primeiras.
> Numa fórmula sobre as `m` primeiras letras, depois de `m` aplicações a fórmula é a vazia se e só se
> a fórmula dada tem Nome.

```lean
theorem todo_compressor_escreve_o_sentido
    (K : List (List (ℕ × Bool)) → List (List (ℕ × Bool)))
    (hs : ∀ f : List (List (ℕ × Bool)), satisfazivel (K f) ↔ satisfazivel f)
    (hl : ∀ (m : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < m + 1) →
      ∀ D ∈ K f, ∀ q ∈ D, q.1 < m) :
    ∀ (m : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < m) →
      (decideSAT f = true ↔ K^[m] f = [])
  | 0, f, hlim => by
      constructor
      · intro h
        have hsat : satisfazivel f := …
```

**theorem** `TGLExt.APedraDaMaquina.o_compressor_e_o_nome` (proof elided · prova elidida)

> ★ **O COMPRESSOR É O NOME.** O passo que escreve uma letra do Nome (fixar a primeira letra no
> bit do sentido) guarda o sentido; não cresce, nem em cláusulas nem em casas da fita; tira uma letra;
> aplicado uma vez por letra, deixa a fórmula vazia se e só se há Nome; é um passo da escrita do Nome;
> haver máquina padrão que o faça em tempo polinomial equivale a haver máquina padrão que, recebendo
> só a fórmula, escreva a palavra inteira em tempo polinomial; e as duas equivalem a `AFronteira`. O
> nome é a leitura [ONTO] do cabeçalho.

```lean
theorem o_compressor_e_o_nome :
    (∀ f : List (List (ℕ × Bool)),
        satisfazivel
            (OSentidoConstroiONome.fixa (decideSAT (OSentidoConstroiONome.fixa true f)) f) ↔
          satisfazivel f) ∧
      (∀ (b : Bool) (f : List (List (ℕ × Bool))),
        (OSentidoConstroiONome.fixa b f).length ≤ f.length ∧
          (codificaSoFormula (OSentidoConstroiONome.fixa b f)).length ≤
            (codificaSoFormula f).length) ∧
      (∀ (m : ℕ) (b : Bool) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < m + 1) →
        ∀ D ∈ OSentidoConstroiONome.fixa b f, ∀ q ∈ D, q.1 < m) ∧
      (∀ (m : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < m) →
        (decideSAT f = true ↔
          (fun g : List (List (ℕ × Bool)) =>
            OSentidoConstroiONome.fixa (decideSAT (OSentidoConstroiONome.fixa true g)) g)^[m] f =
              [])) ∧
      (∀ (f : List (List (ℕ × Bool))) (bs : List Bool),
        Fronteira418.passoParcial decideSAT (f, bs) =
          (OSentidoConstroiONome.fixa (decideSAT (OSentidoConstroiONome.fixa true f)) f,
            decideSAT (OSentidoConstroiONome.fixa true f) :: bs)) ∧
      (Nonempty Fronteira418.DecisorCompleto ↔
        Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula APonteAoTM2.codificaBits
          Fronteira418.leitorDoSentido)) ∧
      (AFronteira ↔ Nonempty Fronteira418.DecisorCompleto) := …
```

**theorem** `TGLExt.APedraDaMaquina.a_palavra_passa_sse_cumpre_cada_clausula` (proof elided · prova elidida)

> Uma palavra passa na verificação se e só se, em cada cláusula, cumpre algum literal.

```lean
theorem a_palavra_passa_sse_cumpre_cada_clausula (f : List (List (ℕ × Bool))) (bs : List Bool) :
    APonteAoTM2.verificaNaFita f bs = true ↔ ∀ C ∈ f, ∃ r ∈ C, bs[r.1]? = some r.2 := …
```

**def** `TGLExt.APedraDaMaquina.nomeDoPar`

> O nome do par: a letra nova `m` e as três cláusulas que a fazem valer exatamente quando os dois
> literais `p` e `q` valem.

```lean
def nomeDoPar (m : ℕ) (p q : ℕ × Bool) : List (List (ℕ × Bool)) :=
  [[(m, false), p], [(m, false), q], [(m, true), (p.1, !p.2), (q.1, !q.2)]]
```

**theorem** `TGLExt.APedraDaMaquina.as_tres_clausulas_do_nome` (proof elided · prova elidida)

> As três cláusulas do nome, lidas numa palavra que as cumpre.

```lean
theorem as_tres_clausulas_do_nome (m : ℕ) (p q : ℕ × Bool) (bs : List Bool)
    (h : APonteAoTM2.verificaNaFita (nomeDoPar m p q) bs = true) :
    (bs[m]? = some false ∨ bs[p.1]? = some p.2) ∧ (bs[m]? = some false ∨ bs[q.1]? = some q.2) ∧
      (bs[m]? = some true ∨ bs[p.1]? = some (!p.2) ∨ bs[q.1]? = some (!q.2)) := …
```

**theorem** `TGLExt.APedraDaMaquina.o_nome_e_funcao_do_par` (proof elided · prova elidida)

> O nome é um só: em toda palavra que cumpre as três cláusulas, o bit da letra nova é o que o par
> manda.

```lean
theorem o_nome_e_funcao_do_par (m : ℕ) (p q : ℕ × Bool) (bs : List Bool)
    (h : APonteAoTM2.verificaNaFita (nomeDoPar m p q) bs = true) :
    bs[m]? = some (decide (bs[p.1]? = some p.2) && decide (bs[q.1]? = some q.2)) := …
```

**theorem** `TGLExt.APedraDaMaquina.o_nome_do_par_guarda_o_sentido` (proof elided · prova elidida)

> Dar nome a um par não muda o sentido: numa fórmula sobre as `m` primeiras letras, com `p` e `q`
> literais dessas letras, a fórmula com o nome do par tem Nome se e só se a fórmula dada tem.

```lean
theorem o_nome_do_par_guarda_o_sentido (m : ℕ) (p q : ℕ × Bool) (hp : p.1 < m) (hq : q.1 < m)
    (f : List (List (ℕ × Bool))) (hlim : ∀ C ∈ f, ∀ r ∈ C, r.1 < m) :
    satisfazivel (nomeDoPar m p q ++ f) ↔ satisfazivel f := …
```

**theorem** `TGLExt.APedraDaMaquina.a_lagrangiana_do_nome_zera_no_produto` (proof elided · prova elidida)

> A Lagrangiana do nome zera no produto do par. Numa palavra que tem as duas letras do par, e com
> multiplicadores não negativos, a Lagrangiana das três cláusulas do nome é zero se e só se o bit da
> letra nova é o que o par manda; e a fórmula com o nome passa nessa palavra se e só se o bit da letra
> nova é o que o par manda e a fórmula passa.

```lean
theorem a_lagrangiana_do_nome_zera_no_produto (m : ℕ) (p q : ℕ × Bool) (bs : List Bool)
    (hp : p.1 < bs.length) (hq : q.1 < bs.length)
    (μ : Fin (nomeDoPar m p q).length → ℝ) (hμ : ∀ j, 0 ≤ μ j) :
    (Fronteira418.QWEN.lagrangianaNaFita (nomeDoPar m p q) bs μ = 0 ↔
      bs[m]? = some (decide (bs[p.1]? = some p.2) && decide (bs[q.1]? = some q.2))) ∧
    ∀ f : List (List (ℕ × Bool)),
      APonteAoTM2.verificaNaFita (nomeDoPar m p q ++ f) bs = true ↔
        (bs[m]? = some (decide (bs[p.1]? = some p.2) && decide (bs[q.1]? = some q.2)) ∧
          APonteAoTM2.verificaNaFita f bs = true) := …
```

**def** `TGLExt.APedraDaMaquina.nomeia`

> A máquina que dá nomes, vista pelo que escreve: a cada par da lista, a letra seguinte, a partir
> de `m`, e as três cláusulas do nome.

```lean
def nomeia : List ((ℕ × Bool) × (ℕ × Bool)) → ℕ → List (List (ℕ × Bool)) → List (List (ℕ × Bool))
  | [], _, f => f
  | pq :: ns, m, f => nomeia ns (m + 1) (nomeDoPar m pq.1 pq.2 ++ f)
```

**def** `TGLExt.APedraDaMaquina.paresJaEscritos`

> Cada par da lista só usa letras já escritas: as letras abaixo de `m` e as dos nomes anteriores.

```lean
def paresJaEscritos : List ((ℕ × Bool) × (ℕ × Bool)) → ℕ → Prop
  | [], _ => True
  | pq :: ns, m => pq.1.1 < m ∧ pq.2.1 < m ∧ paresJaEscritos ns (m + 1)
```

**theorem** `TGLExt.APedraDaMaquina.a_maquina_que_da_nomes_guarda_o_sentido` (proof elided · prova elidida)

> Toda lista de nomes guarda o sentido: numa fórmula sobre as `m` primeiras letras, com uma lista
> de pares em que cada par só usa letras já escritas, a fórmula com todos os nomes tem Nome se e só
> se a fórmula dada tem. A regra que escolhe os pares não entra na hipótese.

```lean
theorem a_maquina_que_da_nomes_guarda_o_sentido :
    ∀ (ns : List ((ℕ × Bool) × (ℕ × Bool))) (m : ℕ) (f : List (List (ℕ × Bool))),
      paresJaEscritos ns m → (∀ C ∈ f, ∀ r ∈ C, r.1 < m) →
        (satisfazivel (nomeia ns m f) ↔ satisfazivel f)
  | [], _, _, _, _ => by simp [nomeia]
  | pq :: ns, m, f, hns, hlim => by
      have hns' : pq.1.1 < m ∧ pq.2.1 < m ∧ paresJaEscritos ns (m + 1) := …
```

**theorem** `TGLExt.APedraDaMaquina.dar_nomes_nao_muda_o_zero_da_lagrangiana` (proof elided · prova elidida)

> Dar nomes não muda o zero da Lagrangiana: nas hipóteses do teorema anterior, o bit do zero da
> Lagrangiana da fórmula com os nomes é o da fórmula dada.

```lean
theorem dar_nomes_nao_muda_o_zero_da_lagrangiana
    (ns : List ((ℕ × Bool) × (ℕ × Bool))) (m : ℕ) (f : List (List (ℕ × Bool)))
    (hns : paresJaEscritos ns m) (hlim : ∀ C ∈ f, ∀ r ∈ C, r.1 < m) :
    Fronteira418.QWEN.zeroDaLagrangiana (nomeia ns m f) =
      Fronteira418.QWEN.zeroDaLagrangiana f := …
```

**theorem** `TGLExt.APedraDaMaquina.um_lado_vale_no_primeiro_ou_no_resto` (proof elided · prova elidida)

> Um lado da cláusula vale na palavra se e só se vale o primeiro ou vale algum dos outros.

```lean
theorem um_lado_vale_no_primeiro_ou_no_resto (bs : List Bool) (x : ℕ × Bool)
    (C : List (ℕ × Bool)) :
    (∃ r ∈ x :: C, bs[r.1]? = some r.2) ↔ (bs[x.1]? = some x.2 ∨ ∃ r ∈ C, bs[r.1]? = some r.2) := …
```

**theorem** `TGLExt.APedraDaMaquina.com_o_nome_dois_lados_sao_um` (proof elided · prova elidida)

> Com o nome, dois lados são um: em toda palavra que cumpre as três cláusulas do nome, a negação da
> letra nova vale se e só se vale a negação de um dos dois literais do par.

```lean
theorem com_o_nome_dois_lados_sao_um (m : ℕ) (p q : ℕ × Bool) (bs : List Bool)
    (h : APonteAoTM2.verificaNaFita (nomeDoPar m p q) bs = true) :
    bs[m]? = some false ↔ (bs[p.1]? = some (!p.2) ∨ bs[q.1]? = some (!q.2)) := …
```

**def** `TGLExt.APedraDaMaquina.nomesValem`

> Os nomes valem na palavra: cada nome da lista, na sua letra, cumpre as três cláusulas.

```lean
def nomesValem : List ((ℕ × Bool) × (ℕ × Bool)) → ℕ → List Bool → Prop
  | [], _, _ => True
  | pq :: ns, m, bs =>
      APonteAoTM2.verificaNaFita (nomeDoPar m pq.1 pq.2) bs = true ∧ nomesValem ns (m + 1) bs
```

**theorem** `TGLExt.APedraDaMaquina.a_formula_com_os_nomes_passa` (proof elided · prova elidida)

> A fórmula com os nomes passa numa palavra se e só se os nomes valem nela e a fórmula passa.

```lean
theorem a_formula_com_os_nomes_passa :
    ∀ (ns : List ((ℕ × Bool) × (ℕ × Bool))) (m : ℕ) (f : List (List (ℕ × Bool))) (bs : List Bool),
      APonteAoTM2.verificaNaFita (nomeia ns m f) bs = true ↔
        (nomesValem ns m bs ∧ APonteAoTM2.verificaNaFita f bs = true)
  | [], _, _, _ => by simp [nomeia, nomesValem]
  | pq :: ns, m, f, bs => by
      have hsplit : APonteAoTM2.verificaNaFita (nomeDoPar m pq.1 pq.2 ++ f) bs =
          (APonteAoTM2.verificaNaFita (nomeDoPar m pq.1 pq.2) bs &&
            APonteAoTM2.verificaNaFita f bs) := …
```

**theorem** `TGLExt.APedraDaMaquina.os_nomes_valem_em_partes` (proof elided · prova elidida)

> Os nomes de duas listas seguidas valem se e só se valem os da primeira e, nas letras seguintes,
> os da segunda.

```lean
theorem os_nomes_valem_em_partes :
    ∀ (ns ns' : List ((ℕ × Bool) × (ℕ × Bool))) (m : ℕ) (bs : List Bool),
      nomesValem (ns ++ ns') m bs ↔ (nomesValem ns m bs ∧ nomesValem ns' (m + ns.length) bs)
  | [], _, _, _ => by simp [nomesValem]
  | pq :: ns, ns', m, bs => by
      have ih := …
```

**def** `TGLExt.APedraDaMaquina.paresDe`

> Os pares a nomear numa cláusula que começa pelos lados `a` e `b` e segue com `R`: a cada lado de
> `R`, o par das negações dos dois primeiros lados; a negação do nome dado passa a ser o primeiro lado,
> e o lado seguinte de `R` o segundo.

```lean
def paresDe : ℕ → ℕ × Bool → ℕ × Bool → List (ℕ × Bool) → List ((ℕ × Bool) × (ℕ × Bool))
  | _, _, _, [] => []
  | m, a, b, c :: R => ((a.1, !a.2), (b.1, !b.2)) :: paresDe (m + 1) (m, false) c R
```

**def** `TGLExt.APedraDaMaquina.curtaDe`

> A cláusula de dois lados que fica depois de nomear os pares de `paresDe`.

```lean
def curtaDe : ℕ → ℕ × Bool → ℕ × Bool → List (ℕ × Bool) → List (ℕ × Bool)
  | _, a, b, [] => [a, b]
  | m, _, _, c :: R => curtaDe (m + 1) (m, false) c R
```

**theorem** `TGLExt.APedraDaMaquina.a_curta_tem_dois_lados`

> A cláusula curta tem dois lados.

```lean
theorem a_curta_tem_dois_lados :
    ∀ (R : List (ℕ × Bool)) (m : ℕ) (a b : ℕ × Bool), (curtaDe m a b R).length = 2
  | [], _, _, _ => rfl
  | c :: R, m, _, _ => a_curta_tem_dois_lados R (m + 1) (m, false) c
```

**theorem** `TGLExt.APedraDaMaquina.a_curta_le_a_clausula` (proof elided · prova elidida)

> Com os nomes da cláusula valendo na palavra, a cláusula curta é cumprida se e só se a cláusula
> dada é.

```lean
theorem a_curta_le_a_clausula :
    ∀ (R : List (ℕ × Bool)) (m : ℕ) (a b : ℕ × Bool) (bs : List Bool),
      nomesValem (paresDe m a b R) m bs →
        ((∃ r ∈ curtaDe m a b R, bs[r.1]? = some r.2) ↔ ∃ r ∈ a :: b :: R, bs[r.1]? = some r.2)
  | [], _, _, _, _, _ => Iff.rfl
  | c :: R, m, a, b, bs, h => by
      obtain ⟨hn, hrest⟩ := …
```

**def** `TGLExt.APedraDaMaquina.paresDaFormula`

> Os pares a nomear numa fórmula, cláusula a cláusula, a partir da letra livre `m`: nas cláusulas
> de três lados ou mais, os de `paresDe`; a letra livre avança um por nome dado.

```lean
def paresDaFormula : ℕ → List (List (ℕ × Bool)) → List ((ℕ × Bool) × (ℕ × Bool))
  | _, [] => []
  | m, [] :: f => paresDaFormula m f
  | m, [_] :: f => paresDaFormula m f
  | m, (a :: b :: R) :: f =>
      paresDe m a b R ++ paresDaFormula (m + (paresDe m a b R).length) f
```

**def** `TGLExt.APedraDaMaquina.setasDaFormula`

> As setas da fórmula: cada cláusula de três lados ou mais trocada pela sua cláusula curta.

```lean
def setasDaFormula : ℕ → List (List (ℕ × Bool)) → List (List (ℕ × Bool))
  | _, [] => []
  | m, [] :: f => [] :: setasDaFormula m f
  | m, [x] :: f => [x] :: setasDaFormula m f
  | m, (a :: b :: R) :: f =>
      curtaDe m a b R :: setasDaFormula (m + (paresDe m a b R).length) f
```

**theorem** `TGLExt.APedraDaMaquina.a_palavra_passa_na_primeira_e_no_resto` (proof elided · prova elidida)

> A palavra passa na fórmula se e só se cumpre a primeira cláusula e passa no resto.

```lean
theorem a_palavra_passa_na_primeira_e_no_resto (C : List (ℕ × Bool))
    (f : List (List (ℕ × Bool))) (bs : List Bool) :
    APonteAoTM2.verificaNaFita (C :: f) bs = true ↔
      ((∃ r ∈ C, bs[r.1]? = some r.2) ∧ APonteAoTM2.verificaNaFita f bs = true) := …
```

**theorem** `TGLExt.APedraDaMaquina.as_setas_leem_a_formula` (proof elided · prova elidida)

> Com os nomes da fórmula valendo na palavra, as setas passam se e só se a fórmula passa.

```lean
theorem as_setas_leem_a_formula :
    ∀ (f : List (List (ℕ × Bool))) (m : ℕ) (bs : List Bool),
      nomesValem (paresDaFormula m f) m bs →
        (APonteAoTM2.verificaNaFita (setasDaFormula m f) bs = true ↔
          APonteAoTM2.verificaNaFita f bs = true)
  | [], _, _, _ => Iff.rfl
  | [] :: f, m, bs, h => by
      have ih := …
```

**theorem** `TGLExt.APedraDaMaquina.as_setas_tem_ate_dois_lados` (proof elided · prova elidida)

> As setas têm até dois lados.

```lean
theorem as_setas_tem_ate_dois_lados :
    ∀ (f : List (List (ℕ × Bool))) (m : ℕ), ∀ C ∈ setasDaFormula m f, C.length ≤ 2
  | [], _, C, hC => by
      have hC2 : C ∈ ([] : List (List (ℕ × Bool))) := …
```

**theorem** `TGLExt.APedraDaMaquina.os_pares_escritos_em_partes` (proof elided · prova elidida)

> Duas listas de pares já escritos, seguidas, são uma lista de pares já escritos.

```lean
theorem os_pares_escritos_em_partes :
    ∀ (ns ns' : List ((ℕ × Bool) × (ℕ × Bool))) (m : ℕ),
      paresJaEscritos ns m → paresJaEscritos ns' (m + ns.length) → paresJaEscritos (ns ++ ns') m
  | [], _, _, _, h' => by simpa using h'
  | pq :: ns, ns', m, h, h' => by
      obtain ⟨hp, hq, hrest⟩ := …
```

**theorem** `TGLExt.APedraDaMaquina.os_pares_da_clausula_ja_estao_escritos`

> Os pares de uma cláusula sobre as `m` primeiras letras só usam letras já escritas.

```lean
theorem os_pares_da_clausula_ja_estao_escritos :
    ∀ (R : List (ℕ × Bool)) (m : ℕ) (a b : ℕ × Bool),
      a.1 < m → b.1 < m → (∀ r ∈ R, r.1 < m) → paresJaEscritos (paresDe m a b R) m
  | [], _, _, _, _, _, _ => by simp [paresDe, paresJaEscritos]
  | c :: R, m, a, b, ha, hb, hR => by
      show a.1 < m ∧ b.1 < m ∧ paresJaEscritos (paresDe (m + 1) (m, false) c R) (m + 1)
      refine ⟨ha, hb, os_pares_da_clausula_ja_estao_escritos R (m + 1) (m, false) c
        (Nat.lt_succ_self m) (Nat.lt_succ_of_lt (hR c (List.mem_cons.mpr (Or.inl rfl)))) ?_⟩
      intro r hr
      exact Nat.lt_succ_of_lt (hR r (List.mem_cons.mpr (Or.inr hr)))
```

**theorem** `TGLExt.APedraDaMaquina.os_pares_da_formula_ja_estao_escritos` (proof elided · prova elidida)

> Os pares de uma fórmula sobre as `m` primeiras letras só usam letras já escritas.

```lean
theorem os_pares_da_formula_ja_estao_escritos :
    ∀ (f : List (List (ℕ × Bool))) (m : ℕ),
      (∀ C ∈ f, ∀ r ∈ C, r.1 < m) → paresJaEscritos (paresDaFormula m f) m
  | [], _, _ => by simp [paresDaFormula, paresJaEscritos]
  | [] :: f, m, h =>
      os_pares_da_formula_ja_estao_escritos f m fun C hC => h C (List.mem_cons.mpr (Or.inr hC))
  | [_] :: f, m, h =>
      os_pares_da_formula_ja_estao_escritos f m fun C hC => h C (List.mem_cons.mpr (Or.inr hC))
  | (a :: b :: R) :: f, m, h => by
      have hC := …
```

**theorem** `TGLExt.APedraDaMaquina.toda_formula_e_setas_e_nomes` (proof elided · prova elidida)

> ★ Toda fórmula é setas e nomes. Numa fórmula sobre as `m` primeiras letras, com os pares de
> `paresDaFormula` nomeados a partir da letra `m`: as cláusulas que ficam (`setasDaFormula`) têm até
> dois lados; em toda palavra, as setas com os nomes passam se e só se a fórmula com os nomes passa; as
> setas com os nomes têm Nome se e só se a fórmula tem; e o bit do zero da Lagrangiana é o mesmo.

```lean
theorem toda_formula_e_setas_e_nomes (m : ℕ) (f : List (List (ℕ × Bool)))
    (hlim : ∀ C ∈ f, ∀ r ∈ C, r.1 < m) :
    (∀ C ∈ setasDaFormula m f, C.length ≤ 2) ∧
    (∀ bs : List Bool,
      APonteAoTM2.verificaNaFita (nomeia (paresDaFormula m f) m (setasDaFormula m f)) bs =
        APonteAoTM2.verificaNaFita (nomeia (paresDaFormula m f) m f) bs) ∧
    (satisfazivel (nomeia (paresDaFormula m f) m (setasDaFormula m f)) ↔ satisfazivel f) ∧
    Fronteira418.QWEN.zeroDaLagrangiana (nomeia (paresDaFormula m f) m (setasDaFormula m f)) =
      Fronteira418.QWEN.zeroDaLagrangiana f := …
```

**theorem** `TGLExt.APedraDaMaquina.as_setas_sao_lidas_na_fita` (proof elided · prova elidida)

> As setas da fórmula, sozinhas, são lidas na fita: a máquina das setas, recebendo só as setas,
> escreve o bit do sentido delas e para dentro do seu relógio polinomial.

```lean
theorem as_setas_sao_lidas_na_fita (m : ℕ) (f : List (List (ℕ × Bool))) :
    Nonempty (Turing.TM2OutputsInTime AMaquinaDasSetas.setTM
      (AFronteiraNaLinguaClassica.codificaSoFormula (setasDaFormula m f))
      (some (APonteAoTM2.codificaSaida
        (AFronteiraNaLinguaClassica.decideSAT (setasDaFormula m f))))
      (AMaquinaDasSetas.relogio.eval
        (AFronteiraNaLinguaClassica.codificaSoFormula (setasDaFormula m f)).length)) := …
```

### `TGLExt.APrimitivaNaFita` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APrimitivaNaFita.lean)

> # A primitiva na fita (o par como involução de Legendre é leitura [ONTO])
>
> Leitura [ONTO]: «Faça isso na fita com relógio polinomial»; o par
> `{[1=1=V][1=0=F]}` é a transformada de Legendre na forma primitiva (involução `ℤ₂`, `T² = id`), e
> `betatgl` é o preço da diferenciação.
>
> **Derivado.**
>
> 1. ★ `a_troca_e_involucao` (`T² = id`), `a_troca_nao_tem_ponto_fixo`; ★ `o_par_e_invariante`: trocar as duas
>    faces não muda a primitiva (`primitiva (T a) (T b) = primitiva a b`); `a_troca_de_uma_face_troca_o_valor`.
>    O par é invariante pela troca das duas faces, e a troca de uma face troca o valor; ler o par como a operação de troca, e a troca como gratuita, é leitura [ONTO].
> 2. ★ `a_morte_zera_onde_zera_o_legendre_em_zero` (de `AMorteNoPocoComoSinal.o_custo_morto_zera_onde_zera_o_minimo`): a morte de uma letra zera o custo exatamente onde zera o conjugado de Legendre–Fenchel do custo nas duas faces da letra, na inclinação zero (`legendreDaLetra`); como `min f(true) f(false) = −legendreDaLetra f 0`, com `f` o custo nas duas faces (`o_minimo_e_menos_o_legendre_em_zero`), é onde zera o mínimo do custo nas duas faces. Ler a morte como a transformada de Legendre, além dessa identidade, é leitura [ONTO].
> 3. ★ `cada_morte_custa_no_maximo_o_quadrado`: uma morte produz no máximo `m²` cláusulas a partir de `m`; ler cada morte como uma diferenciação é leitura [ONTO].
> 4. ★ `as_mortes_custam_no_maximo`: `k` mortes produzem no máximo `m^(2^k)`; com as `n` letras,
>    `m^(2ⁿ)`.
>
> **Parede.** `o_quadrado_e_atingido` (`OTempoEAIrreversibilidade.leque`): a morte, de uma só letra, do leque de `2k` cláusulas tem `k·k`; uma morte pode crescer como o quadrado, a menos do fator 4. A cota composta, o tamanho elevado a `2ⁿ`, não é polinomial, e não está provado que as `n` mortes a atinjam. Uma cota polinomial ao longo das `n`
> mortes não está provada (casa dos pombos de Haken, sem a diagonal: falsa [KNOWN, Haken]). ★ `a_primitiva_na_fita_e_a_fronteira`: haver, na fita, com relógio polinomial, uma máquina que decide se há Nome equivale a `AFronteira`, que segue [OPEN]; ler essa decisão como a primitiva na fita (a separação de `AFronteiraEONaoTrivial`) é leitura [ONTO].

**def** `TGLExt.APrimitivaNaFita.troca`

> A troca das faces do par.

```lean
def troca : Bool → Bool := not
```

**theorem** `TGLExt.APrimitivaNaFita.a_troca_e_involucao` (proof elided · prova elidida)

> ★ `T² = id`.

```lean
theorem a_troca_e_involucao : Function.Involutive troca := …
```

**theorem** `TGLExt.APrimitivaNaFita.a_troca_nao_tem_ponto_fixo` (proof elided · prova elidida)

```lean
theorem a_troca_nao_tem_ponto_fixo (b : Bool) : troca b ≠ b := …
```

**theorem** `TGLExt.APrimitivaNaFita.o_par_e_invariante` (proof elided · prova elidida)

> ★ Trocar as duas faces não muda a primitiva.

```lean
theorem o_par_e_invariante (a b : Bool) : primitiva (troca a) (troca b) = primitiva a b := …
```

**theorem** `TGLExt.APrimitivaNaFita.a_troca_de_uma_face_troca_o_valor` (proof elided · prova elidida)

```lean
theorem a_troca_de_uma_face_troca_o_valor (a b : Bool) :
    primitiva a (troca b) = troca (primitiva a b) := …
```

**def** `TGLExt.APrimitivaNaFita.legendreDaLetra`

> O conjugado de Legendre–Fenchel do custo de uma letra nas suas duas faces (`true ↦ 1`, `false ↦ 0`):
> `f*(y) = max (y·1 − f(true)) (y·0 − f(false))`.

```lean
noncomputable def legendreDaLetra (f : Bool → ℝ) (y : ℝ) : ℝ := max (y * 1 - f true) (y * 0 - f false)
```

**theorem** `TGLExt.APrimitivaNaFita.o_minimo_e_menos_o_legendre_em_zero` (proof elided · prova elidida)

> ★ O mínimo nas duas faces é menos o conjugado de Legendre–Fenchel da letra na inclinação zero:
> `min f(true) f(false) = −f*(0)`.

```lean
theorem o_minimo_e_menos_o_legendre_em_zero (f : Bool → ℝ) :
    min (f true) (f false) = -legendreDaLetra f 0 := …
```

**theorem** `TGLExt.APrimitivaNaFita.a_morte_zera_onde_zera_o_legendre_em_zero` (proof elided · prova elidida)

> ★ A morte da letra zera o custo exatamente onde zera o conjugado de Legendre–Fenchel do custo nas duas faces, na inclinação zero; pela identidade `o_minimo_e_menos_o_legendre_em_zero`, é onde zera o mínimo do custo nas duas faces (a eliminação pelo mínimo). Ler a morte como a transformada de Legendre, além disso, é leitura [ONTO].

```lean
theorem a_morte_zera_onde_zera_o_legendre_em_zero (i : Fin n) (φ : CNF n) (x : Assignment n) :
    custoCNF (morte i φ) x = 0 ↔
      legendreDaLetra (fun b => (custoCNF φ (Function.update x i b) : ℝ)) 0 = 0 := …
```

**theorem** `TGLExt.APrimitivaNaFita.as_tres_partes` (proof elided · prova elidida)

```lean
theorem as_tres_partes (i : Fin n) : ∀ φ : CNF n,
    (φ.filter fun C => !afirma i C && !nega i C).length +
      (φ.filter fun C => afirma i C && !nega i C).length +
        (φ.filter fun D => nega i D && !afirma i D).length ≤ φ.length
  | [] => by simp
  | C :: φ => by
    have ih := …
```

**theorem** `TGLExt.APrimitivaNaFita.cada_morte_custa_no_maximo_o_quadrado` (proof elided · prova elidida)

> ★ **CADA MORTE CUSTA NO MÁXIMO O QUADRADO.**

```lean
theorem cada_morte_custa_no_maximo_o_quadrado (i : Fin n) (φ : CNF n) :
    (morte i φ).length ≤ φ.length ^ 2 := …
```

**theorem** `TGLExt.APrimitivaNaFita.as_mortes_custam_no_maximo` (proof elided · prova elidida)

> ★ **AS MORTES CUSTAM NO MÁXIMO `m^(2^k)`.**

```lean
theorem as_mortes_custam_no_maximo : ∀ (l : List (Fin n)) (φ : CNF n),
    (mortes l φ).length ≤ φ.length ^ (2 ^ l.length)
  | [], φ => by simp [mortes]
  | i :: l, φ => by
    have h1 := …
```

**theorem** `TGLExt.APrimitivaNaFita.as_n_mortes_custam_no_maximo` (proof elided · prova elidida)

> Com as `n` letras: `m^(2ⁿ)`.

```lean
theorem as_n_mortes_custam_no_maximo (φ : CNF n) :
    (mortes (List.finRange n) φ).length ≤ φ.length ^ (2 ^ n) := …
```

**theorem** `TGLExt.APrimitivaNaFita.o_quadrado_e_atingido` (proof elided · prova elidida)

> O quadrado é atingido: `2k` cláusulas, morte com `k·k`.

```lean
theorem o_quadrado_e_atingido (k : ℕ) :
    (OTempoEAIrreversibilidade.leque k).length = 2 * k ∧
      (morte 0 (OTempoEAIrreversibilidade.leque k)).length = k * k := …
```

**theorem** `TGLExt.APrimitivaNaFita.a_primitiva_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **PAREDE.** A separação na fita com relógio polinomial é `AFronteira`.

```lean
theorem a_primitiva_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.AReferenciaEOCustoGeometrico` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AReferenciaEOCustoGeometrico.lean)

> # A referência e o custo geométrico do zero absoluto
>
> Leitura [ONTO]: «a referência é o custo geométrico do zero absoluto»; «o custo
> geométrico diz exatamente: Qual Nome?»; «E o nome responde: Haja luz, porque o custo invoca o buscador
> (sonda)».
>
> O custo geométrico do zero absoluto, na fórmula, é o piso (`OCustoGeometricoDoZeroAbsoluto.piso`, o que
> sobra quando o térmico esfria) e o pagamento de betatgl por aplicação.
>
> **Derivado.**
>
> 1. `lePiso ψ`: o bit «o piso de ψ é zero»; `o_piso_reconhece`: ele é o reconhecimento do Nome.
> 2. ★ `o_custo_geometrico_por_letra_diz_qual`: lido letra a letra (a dobra de `OPrecoDoReconhecimento.busca`),
>    o custo geométrico devolve uma palavra de custo zero, isto é, a referência, em `n` leituras do piso.
>
> 3. ★ `o_custo_invoca_a_sonda`: o peso da sonda selada (`OEcoEOPisoDosVazios.sonda`, um envio no ângulo de
>    Miguel, lido quantas vezes for) é betatgl, e é exatamente o pagamento que, sem Nome, se cobra em toda
>    aplicação; há Nome se e só se, em alguma aplicação, o pagamento desce abaixo do peso da sonda, e então a
>    busca por letra devolve o Nome.
>
> **Parede.** ★ `o_custo_geometrico_sozinho_nao_diz_qual`: `palavra w` e `palavra w'` (w ≠ w') têm o mesmo
> piso (zero) e o mesmo pagamento em toda aplicação, e Nomes diferentes. Lido na fórmula inteira, o custo
> geométrico diz que há Nome, não qual; a referência sai dele só lido face a face, uma leitura por letra.
>
> Cada leitura do piso é um reconhecimento: na fita, com relógio polinomial, é `AFronteira`
> (`AFormulaPrimitiva.a_leitura_pela_primitiva_na_fita_e_a_fronteira`), que segue [OPEN].

**def** `TGLExt.AReferenciaEOCustoGeometrico.lePiso`

> O bit «o piso é zero».

```lean
noncomputable def lePiso (ψ : CNF n) : Bool := decide (piso ψ = 0)
```

**theorem** `TGLExt.AReferenciaEOCustoGeometrico.o_piso_reconhece` (proof elided · prova elidida)

```lean
theorem o_piso_reconhece (ψ : CNF n) : lePiso ψ = true ↔ SAT ψ := …
```

**theorem** `TGLExt.AReferenciaEOCustoGeometrico.o_custo_geometrico_por_letra_diz_qual` (proof elided · prova elidida)

> ★ **POR LETRA, O CUSTO GEOMÉTRICO DIZ QUAL.**

```lean
theorem o_custo_geometrico_por_letra_diz_qual (φ : CNF n) (hs : SAT φ) :
    custoCNF φ (busca lePiso φ) = 0 ∧ perguntas lePiso (List.finRange n) φ = n := …
```

**theorem** `TGLExt.AReferenciaEOCustoGeometrico.o_custo_geometrico_sozinho_nao_diz_qual` (proof elided · prova elidida)

> ★ **PAREDE: SOZINHO, O CUSTO GEOMÉTRICO NÃO DIZ QUAL.**

```lean
theorem o_custo_geometrico_sozinho_nao_diz_qual (w w' : Assignment n) (h : w ≠ w') :
    piso (palavra w) = piso (palavra w') ∧
      (∀ (r : ℝ) (k : ℕ), razao (palavra w) r k = razao (palavra w') r k) ∧
      custoCNF (palavra w) w = 0 ∧ custoCNF (palavra w') w ≠ 0 := …
```

**theorem** `TGLExt.AReferenciaEOCustoGeometrico.o_custo_invoca_a_sonda` (proof elided · prova elidida)

> ★ **O CUSTO INVOCA A SONDA.**

```lean
theorem o_custo_invoca_a_sonda (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    (∀ m : ℕ, (OEcoEOPisoDosVazios.ler^[m + 1]
        (rhoOut (thetaMiguel β))).trace = (β : ℂ)) ∧
      (¬ SAT φ → ∀ k : ℕ, β ≤ 1 - razao φ (1 - β) k) ∧
      (SAT φ ↔ ∃ k : ℕ, 1 - razao φ (1 - β) k < β) ∧
      (SAT φ → custoCNF φ (busca lePiso φ) = 0) := …
```

### `TGLExt.Bloqueio418.Relative` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Bloqueio418/Relative.lean)

**def** `Relative418.domain`

```lean
def domain (ψ : CNF n) : Finset (Word n) := univ \ cover (blocks ψ)
```

**def** `Relative418.restricted`

```lean
def restricted (D : Finset (Word n)) (φ : CNF n) : Family (Word n) :=
  (blocks φ).map fun B => B ∩ D
```

**theorem** `Relative418.domain_mem` (proof elided · prova elidida)

```lean
theorem domain_mem (ψ : CNF n) (x : Word n) :
    x ∈ domain ψ ↔ ∀ C ∈ ψ, satisfeita C x = true := …
```

**theorem** `Relative418.hit` (proof elided · prova elidida)

```lean
theorem hit (D : Finset (Word n)) (φ : CNF n) :
    cover (restricted D φ) = cover (blocks φ) ∩ D := …
```

**theorem** `Relative418.domain_gap` (proof elided · prova elidida)

```lean
theorem domain_gap (ψ φ : CNF n) : SAT (ψ ++ φ) ↔
    (cover (restricted (domain ψ) φ)).card < (domain ψ).card := …
```

**theorem** `Relative418.at_capacity` (proof elided · prova elidida)

```lean
theorem at_capacity (ψ φ : CNF n) {T : Family (Word n)}
    (same : cover T = cover (restricted (domain ψ) φ)) (h : weight T = (domain ψ).card) :
    SAT (ψ ++ φ) ↔ ¬ T.Pairwise Disjoint := …
```

**theorem** `Relative418.charge_le` (proof elided · prova elidida)

```lean
theorem charge_le (T : Family (Word n)) (D : Finset (Word n)) : charge T D ≤ weight T := …
```

**theorem** `Relative418.build` (proof elided · prova elidida)

```lean
theorem build (ψ φ : CNF n) (T : Family (Word n))
    (same : cover T = cover (restricted (domain ψ) φ)) (h : weight T < (domain ψ).card) :
    ∃ x, walk T (coordinates n) (domain ψ) = {x} ∧
      ∀ C ∈ ψ ++ φ, satisfeita C x = true := …
```

**theorem** `Relative418.build_at_capacity` (proof elided · prova elidida)

```lean
theorem build_at_capacity (ψ φ : CNF n) {T : Family (Word n)}
    (same : cover T = cover (restricted (domain ψ) φ)) (h : weight T = (domain ψ).card)
    (hd : ¬ T.Pairwise Disjoint) :
    ∃ U x, Forest T U ∧ walk U (coordinates n) (domain ψ) = {x} ∧
      ∀ C ∈ ψ ++ φ, satisfeita C x = true := …
```

**theorem** `Relative418.independent_count` (proof elided · prova elidida)

> A product of independent local state spaces never needs a list of global words.

```lean
theorem independent_count {ι : Type} [Fintype ι] [DecidableEq ι] {Y : ι → Type}
    (allowed : ∀ i, Finset (Y i)) :
    (Fintype.piFinset allowed).card = ∏ i, (allowed i).card := …
```

**theorem** `Relative418.pinned_product` (proof elided · prova elidida)

> Conditional counts after pinning whole groups or part of each group.

```lean
theorem pinned_product {ι : Type} [Fintype ι] [DecidableEq ι]
    {Y : ι → Type} [∀ i, DecidableEq (Y i)]
    (allowed pins : ∀ i, Finset (Y i)) :
    (Fintype.piFinset allowed ∩ Fintype.piFinset pins).card =
      ∏ i, (allowed i ∩ pins i).card := …
```

**theorem** `Relative418.one_out` (proof elided · prova elidida)

> One forbidden local pattern removes one unit if it is still possible.

```lean
theorem one_out {Y : Type} [DecidableEq Y] (pin : Finset Y) (b : Y) :
    (pin.erase b).card = pin.card - (if b ∈ pin then 1 else 0) := …
```

### `TGLExt.Compressao418.Basis` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Basis.lean)

**def** `Residual418.binaryMonomial`

```lean
def binaryMonomial (s : Node t d) (b : Fin t → Bool) : ℚ :=
  ∏ i ∈ s.val, (if b i then (1:ℚ) else 0)
```

**def** `Residual418.charPoly`

```lean
def charPoly (s : Node t d) (b : Fin t → Bool) : ℚ :=
  ∏ i ∈ s.val, (if b i then (3:ℚ) else -1)
```

**def** `Residual418.transform`

```lean
def transform (s y : Node t d) : ℚ :=
  if y.val ⊆ s.val then (1/4:ℚ)^s.val.card else 0
```

**theorem** `Residual418.downset` (proof elided · prova elidida)

```lean
theorem downset (s : Node t d) (b : Fin t → Bool) :
    (∑ y : Node t d, transform s y * charPoly y b) =
      (1/4:ℚ)^s.val.card *
        (∑ y ∈ s.val.powerset, ∏ i ∈ y, (if b i then (3:ℚ) else -1)) := …
```

**theorem** `Residual418.monomial_expansion` (proof elided · prova elidida)

```lean
theorem monomial_expansion (s : Node t d) (b : Fin t → Bool) :
    binaryMonomial s b = ∑ y : Node t d, transform s y * charPoly y b := …
```

**def** `Residual418.bernoulliCoeff`

```lean
def bernoulliCoeff (a : Node t d → ℚ) (y : Node t d) : ℚ :=
  ∑ s, a s * transform s y
```

**theorem** `Residual418.basis_change` (proof elided · prova elidida)

```lean
theorem basis_change (a : Node t d → ℚ) (b : Fin t → Bool) :
    (∑ s, a s * binaryMonomial s b) =
    ∑ y, bernoulliCoeff a y * charPoly y b := …
```

### `TGLExt.Compressao418.Bernoulli` · v419 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Bernoulli.lean)

> # Matrix entries of the weighted Bernoulli block
> For independent violation bits of probability 1/4, the basis indexed by S
> is a product of centered coordinates. Multiplication by a single coordinate
> connects only neighboring subsets and the original subset.

**def** `TGLExt.WeightedLayers.prob`

```lean
def prob (b : Fin t → Bool) : ℚ :=
  ∏ i, if b i then (1/4 : ℚ) else 3/4
```

**def** `TGLExt.WeightedLayers.phi`

```lean
def phi (s : Finset (Fin t)) (b : Fin t → Bool) : ℚ :=
  ∏ i ∈ s, if b i then (3 : ℚ) else -1
```

**def** `TGLExt.WeightedLayers.center`

```lean
def center (u : Bool) : ℚ := if u then 3 else -1
```

**def** `TGLExt.WeightedLayers.overlap`

```lean
def overlap (s y : Finset (Fin t)) : ℚ :=
  ∑ b : Fin t → Bool, prob b * (phi s b * phi y b)
```

**def** `TGLExt.WeightedLayers.oneSite`

```lean
def oneSite (s y : Finset (Fin t)) (i : Fin t) (u : Bool) : ℚ :=
  (if u then (1/4 : ℚ) else 3/4) *
    ((if i ∈ s then center u else 1) * (if i ∈ y then center u else 1))
```

**theorem** `TGLExt.WeightedLayers.phi_full` (proof elided · prova elidida)

```lean
theorem phi_full (s : Finset (Fin t)) (b : Fin t → Bool) :
    phi s b = ∏ i, if i ∈ s then center (b i) else 1 := …
```

**theorem** `TGLExt.WeightedLayers.overlap_factor` (proof elided · prova elidida)

```lean
theorem overlap_factor (s y : Finset (Fin t)) :
    overlap s y = ∏ i, ∑ u : Bool, oneSite s y i u := …
```

**theorem** `TGLExt.WeightedLayers.orthogonal` (proof elided · prova elidida)

```lean
theorem orthogonal (s y : Finset (Fin t)) :
    overlap s y = if s = y then (3 : ℚ)^y.card else 0 := …
```

**theorem** `TGLExt.WeightedLayers.center_square` (proof elided · prova elidida)

```lean
theorem center_square (u : Bool) : center u * center u = 2 * center u + 3 := …
```

**theorem** `TGLExt.WeightedLayers.phi_insert` (proof elided · prova elidida)

```lean
theorem phi_insert {i : Fin t} {s : Finset (Fin t)} (hi : i ∉ s) (b : Fin t → Bool) :
    phi (insert i s) b = center (b i) * phi s b := …
```

**theorem** `TGLExt.WeightedLayers.phi_lower` (proof elided · prova elidida)

```lean
theorem phi_lower {i : Fin t} {s : Finset (Fin t)} (hi : i ∈ s) (b : Fin t → Bool) :
    center (b i) * phi s b = 2 * phi s b + 3 * phi (s.erase i) b := …
```

**def** `TGLExt.WeightedLayers.hit`

```lean
def hit (s y : Finset (Fin t)) (i : Fin t) : ℚ :=
  ∑ b : Fin t → Bool, prob b * (center (b i) * phi s b * phi y b)
```

**theorem** `TGLExt.WeightedLayers.lower_hit` (proof elided · prova elidida)

```lean
theorem lower_hit {s : Finset (Fin t)} (y : Finset (Fin t)) {i : Fin t} (hi : i ∈ s) :
    hit s y i = 2 * overlap s y + 3 * overlap (s.erase i) y := …
```

**theorem** `TGLExt.WeightedLayers.upper_hit` (proof elided · prova elidida)

```lean
theorem upper_hit {s : Finset (Fin t)} (y : Finset (Fin t)) {i : Fin t} (hi : i ∉ s) :
    hit s y i = overlap (insert i s) y := …
```

**theorem** `TGLExt.WeightedLayers.hit_formula` (proof elided · prova elidida)

```lean
theorem hit_formula (s y : Finset (Fin t)) (i : Fin t) :
    hit s y i = (if i ∈ s then 2 * overlap s y else 0) +
      (if i ∉ s ∧ insert i s = y then (3 : ℚ)^s.card * 3 else 0) +
      (if i ∉ y ∧ insert i y = s then (3 : ℚ)^y.card * 3 else 0) := …
```

**theorem** `TGLExt.WeightedLayers.edge_sum` (proof elided · prova elidida)

```lean
theorem edge_sum (s y : Node t d) :
    (∑ i, if i ∉ s.val ∧ insert i s.val = y.val then (3 : ℚ)^s.val.card * 3 else 0) =
      if y ∈ children s then (3 : ℚ)^(level s) * 3 else 0 := …
```

**theorem** `TGLExt.WeightedLayers.split_energy` (proof elided · prova elidida)

```lean
theorem split_energy (b : Fin t → Bool) :
    (∑ i, if b i then (4 : ℚ) else 0) - 4 =
      ((t : ℚ) - 4) + ∑ i, center (b i) := …
```

**theorem** `TGLExt.WeightedLayers.split_entry` (proof elided · prova elidida)

```lean
theorem split_entry (s y : Finset (Fin t)) :
    (∑ b : Fin t → Bool, prob b * ((∑ i, (if b i then (4:ℚ) else 0)) - 4) *
      (phi s b * phi y b)) = ((t:ℚ) - 4) * overlap s y + ∑ i, hit s y i := …
```

**theorem** `TGLExt.WeightedLayers.kernel_entry` (proof elided · prova elidida)

```lean
theorem kernel_entry (s y : Node t d) :
    (∑ b : Fin t → Bool, prob b * ((∑ i, (if b i then (4:ℚ) else 0)) - 4) *
      (phi s.val b * phi y.val b)) =
      (if s = y then (3:ℚ)^(level s) * ((t:ℚ) + 2*(level s:ℚ) - 4) else 0) +
      (if y ∈ children s then (3:ℚ)^(level s) * 3 else 0) +
      (if s ∈ children y then (3:ℚ)^(level y) * 3 else 0) := …
```

### `TGLExt.Compressao418.Expand` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/Expand.lean)

> Convert the exact moment matrix into the weighted subset graph.

**def** `Residual418.arc`

```lean
def arc (u : Node t d → ℚ) (s y : Node t d) : ℚ :=
  if y ∈ children s then (3:ℚ)^level s * 3 * u s * u y else 0
```

**def** `Residual418.gramEntry`

```lean
def gramEntry (s y : Node t d) : ℚ :=
  (if s = y then (3:ℚ)^level s * ((t:ℚ) + 2*(level s:ℚ) - 4) else 0) +
  (if y ∈ children s then (3:ℚ)^level s * 3 else 0) +
  (if s ∈ children y then (3:ℚ)^level y * 3 else 0)
```

**theorem** `Residual418.split_entry` (proof elided · prova elidida)

```lean
theorem split_entry (u : Node t d → ℚ) (s y : Node t d) :
    u s * u y * gramEntry s y =
      (if s = y then diagonal t (level s) (u s) else 0) +
      arc u s y + arc u y s := …
```

**theorem** `Residual418.sum_arcs` (proof elided · prova elidida)

```lean
theorem sum_arcs (u : Node t d → ℚ) :
    (∑ s, ∑ y, arc u s y) + (∑ s, ∑ y, arc u s y) =
      ∑ s, ∑ y ∈ children s, coupling (level s) (u s) (u y) := …
```

**theorem** `Residual418.to_block` (proof elided · prova elidida)

```lean
theorem to_block (u : Node t d → ℚ) :
    (∑ s, ∑ y, u s * u y * gramEntry s y) =
    TGLExt.WeightedLayers.block t level children u := …
```

**theorem** `Residual418.weighted_layer_test` (proof elided · prova elidida)

```lean
theorem weighted_layer_test (ht : 4*(d+1) ≤ t)
    (w : X → ℚ) (v : Node t d → X → ℚ) (u : Node t d → ℚ)
    (entries : ∀ s y, ∑ x, w x * (v s x * v y x) = gramEntry s y) :
    0 ≤ ∑ x, w x * (∑ s, u s * v s x)^2 := …
```

### `TGLExt.Compressao418.ExplicitIntersections` · v419 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Compressao418/ExplicitIntersections.lean)

> # Exact explicit expansion in intersections of violation events
>
> A point S lists the violated constraints. A basis term T is the indicator
> of T ⊆ S, i.e. the product of positive violation indicators indexed by T.
> The empty product is counted once. The weights are independent of S.
> Repeated terms and cancellation are allowed. We count terms in this
> specific representation of the truth function, not steps of a SAT decider.

**def** `TGLExt.ExplicitIntersections.accepted`

> A zero-violation indicator.

```lean
def accepted (R : Type*) [CommRing R] (S : Finset (Fin t)) : R :=
  if S = ∅ then 1 else 0
```

**def** `TGLExt.ExplicitIntersections.Exact`

```lean
def Exact (c : Finset (Fin t) → R) : Prop :=
  ∀ S : Finset (Fin t), (∑ T ∈ S.powerset, c T) = accepted R S
```

**theorem** `TGLExt.ExplicitIntersections.alternating_exact` (proof elided · prova elidida)

```lean
theorem alternating_exact (t : ℕ) (R : Type*) [CommRing R] :
    Exact (fun T : Finset (Fin t) => (-1 : R) ^ T.card) := …
```

**theorem** `TGLExt.ExplicitIntersections.unique_coefficients` (proof elided · prova elidida)

> Triangular uniqueness by induction over proper subsets.

```lean
theorem unique_coefficients {c : Finset (Fin t) → R} (h : Exact c)
    (S : Finset (Fin t)) : c S = (-1 : R) ^ S.card := …
```

**theorem** `TGLExt.ExplicitIntersections.no_missing_coefficient` (proof elided · prova elidida)

```lean
theorem no_missing_coefficient [Nontrivial R] {c : Finset (Fin t) → R} (h : Exact c)
    (S : Finset (Fin t)) : c S ≠ 0 := …
```

**theorem** `TGLExt.ExplicitIntersections.support_size` (proof elided · prova elidida)

```lean
theorem support_size [Nontrivial R] [DecidableEq R] {c : Finset (Fin t) → R} (h : Exact c) :
    (Finset.univ.filter (fun S => c S ≠ 0)).card = 2 ^ t := …
```

**def** `TGLExt.ExplicitIntersections.expanded`

> A literal expansion with n slots. Slots may repeat a subset.

```lean
def expanded (term : Fin n → Finset (Fin t)) (weight : Fin n → R)
    (S : Finset (Fin t)) : R :=
  ∑ j, if term j ⊆ S then weight j else 0
```

**def** `TGLExt.ExplicitIntersections.collected`

```lean
def collected (term : Fin n → Finset (Fin t)) (weight : Fin n → R)
    (T : Finset (Fin t)) : R :=
  ∑ j, if T = term j then weight j else 0
```

**theorem** `TGLExt.ExplicitIntersections.regroup` (proof elided · prova elidida)

```lean
theorem regroup (term : Fin n → Finset (Fin t)) (weight : Fin n → R)
    (S : Finset (Fin t)) :
    (∑ T ∈ S.powerset, collected term weight T) = expanded term weight S := …
```

**theorem** `TGLExt.ExplicitIntersections.explicit_lower` (proof elided · prova elidida)

```lean
theorem explicit_lower [Nontrivial R] (term : Fin n → Finset (Fin t))
    (weight : Fin n → R) (h : ∀ S, expanded term weight S = accepted R S) :
    2 ^ t ≤ n := …
```

**def** `TGLExt.ExplicitIntersections.nae`

> NAE(x,y,z) written as a conjunction of two signed clauses.

```lean
def nae (x y z : Bool) : Bool := (x || y || z) && (!x || !y || !z)
```

**def** `TGLExt.ExplicitIntersections.violations`

```lean
def violations (x y : Fin t → Bool) (z : Bool) : Finset (Fin t) :=
  Finset.univ.filter fun i => nae (x i) (y i) z = false
```

**def** `TGLExt.ExplicitIntersections.slice`

```lean
def slice (S : Finset (Fin t)) : Fin t → Bool := fun i => decide (i ∉ S)
```

**theorem** `TGLExt.ExplicitIntersections.slice_realizes` (proof elided · prova elidida)

> All violation profiles occur even with the common bit and every y fixed.

```lean
theorem slice_realizes (S : Finset (Fin t)) :
    violations (slice S) (fun _ => false) false = S := …
```

**theorem** `TGLExt.ExplicitIntersections.violations_empty` (proof elided · prova elidida)

```lean
theorem violations_empty (x y : Fin t → Bool) (z : Bool) :
    violations x y z = ∅ ↔ ∀ i, nae (x i) (y i) z = true := …
```

**theorem** `TGLExt.ExplicitIntersections.family_lower` (proof elided · prova elidida)

> An exact pointwise expansion for this family must contain at least 2^t slots.

```lean
theorem family_lower [Nontrivial R] (term : Fin n → Finset (Fin t))
    (weight : Fin n → R)
    (exact_on_family : ∀ (x y : Fin t → Bool) (z : Bool),
      expanded term weight (violations x y z) =
        if (∀ i, nae (x i) (y i) z = true) then 1 else 0) :
    2 ^ t ≤ n := …
```

**theorem** `TGLExt.ExplicitIntersections.factored` (proof elided · prova elidida)

> The same function has a product representation with t factors.

```lean
theorem factored (S : Finset (Fin t)) (R : Type*) [CommRing R] :
    (∏ i : Fin t, if i ∈ S then (0 : R) else 1) = accepted R S := …
```

**theorem** `TGLExt.ExplicitIntersections.family_witness` (proof elided · prova elidida)

> This family is satisfiable for every t, including the empty family.

```lean
theorem family_witness (t : ℕ) :
    ∃ (x y : Fin t → Bool) (z : Bool), ∀ i, nae (x i) (y i) z = true := …
```

