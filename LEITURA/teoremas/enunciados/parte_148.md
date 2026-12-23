<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 148 of 179 · parte 148 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_147.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_149.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ADobraComoCondicaoDeLeitura` · v418 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADobraComoCondicaoDeLeitura.lean)

> # A dobra como condição de leitura
>
> A dobra de uma letra é a presença das suas duas faces na inscrição: uma cláusula que a
> afirma e outra que a nega.
>
> * `toda_seta_nasce_de_uma_dobra`: toda seta do `OFechoTruncado` vem de uma letra dobrada.
> * `sem_dobra_nao_ha_seta`, `sem_dobra_a_sucessao_e_a_inscricao`: sem dobra a sucessão não
>   inscreve nada (`sucK k n t f = f`).
> * `nomeDaDobra`: a palavra que põe em cada posto a face afirmada. `★ sem_dobra_ha_nome`: sem
>   dobra e sem cláusula vazia, essa palavra é Nome (escrita em `n` postos, sem busca).
> * `sem_nome_ha_dobra`: se não há Nome e a cláusula vazia não está inscrita, alguma letra está
>   dobrada.
>
> O que NÃO está aqui: que a dobra na base (os `2n+1` literais) baste para toda fórmula. Onde
> a largura cresce, a dobra sobe ao expoente (`OTerceiroLadoNaoFecha`). `AFronteira` segue
> `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.ADobraComoCondicaoDeLeitura.dobrada`

> A letra `i` está dobrada em `f`: uma cláusula a afirma e outra a nega.

```lean
def dobrada (f : Fm) (i : ℕ) : Prop :=
  ∃ C, C ∈ f ∧ (i, true) ∈ C ∧ ∃ D, D ∈ f ∧ (i, false) ∈ D
```

**def** `TGLExt.ADobraComoCondicaoDeLeitura.semDobra`

> Nenhuma letra dobrada.

```lean
def semDobra (f : Fm) : Prop := ∀ i : ℕ, ¬ dobrada f i
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.toda_seta_nasce_de_uma_dobra` (proof elided · prova elidida)

> Toda seta nasce de uma dobra.

```lean
theorem toda_seta_nasce_de_uma_dobra (n : ℕ) (f : Fm) (E : Cl) (hE : E ∈ resolventes n f) :
    ∃ i, i < n ∧ dobrada f i := …
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.sem_dobra_nao_ha_seta` (proof elided · prova elidida)

```lean
theorem sem_dobra_nao_ha_seta (n : ℕ) (f : Fm) (h : semDobra f) : resolventes n f = [] := …
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.sem_dobra_o_passo_para` (proof elided · prova elidida)

```lean
theorem sem_dobra_o_passo_para (k n : ℕ) (f : Fm) (h : semDobra f) : passoK k n f = f := …
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.sem_dobra_a_sucessao_e_a_inscricao`

> Sem dobra a sucessão é a própria inscrição.

```lean
theorem sem_dobra_a_sucessao_e_a_inscricao (k n : ℕ) (f : Fm) (h : semDobra f) :
    ∀ t : ℕ, sucK k n t f = f
  | 0 => rfl
  | t + 1 => by
      show passoK k n (sucK k n t f) = f
      rw [sem_dobra_a_sucessao_e_a_inscricao k n f h t, sem_dobra_o_passo_para k n f h]
```

**def** `TGLExt.ADobraComoCondicaoDeLeitura.face`

> A face afirmada da letra `i`.

```lean
def face (f : Fm) (i : ℕ) : Bool := f.any fun C => decide ((i, true) ∈ C)
```

**def** `TGLExt.ADobraComoCondicaoDeLeitura.nomeDaDobra`

> A palavra que põe em cada posto a face afirmada.

```lean
def nomeDaDobra (n : ℕ) (f : Fm) : List Bool := (List.range n).map (face f)
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.nome_le` (proof elided · prova elidida)

```lean
theorem nome_le (n : ℕ) (f : Fm) (i : ℕ) (hi : i < n) :
    (nomeDaDobra n f)[i]? = some (face f i) := …
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.sem_dobra_o_nome_esta_escrito` (proof elided · prova elidida)

> ★ Sem dobra e sem cláusula vazia há Nome, e ele se escreve sem busca.

```lean
theorem sem_dobra_o_nome_esta_escrito (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hsd : semDobra f) (hv : ([] : Cl) ∉ f) :
    verificaNaFita f (nomeDaDobra n f) = true := …
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.sem_dobra_ha_nome` (proof elided · prova elidida)

```lean
theorem sem_dobra_ha_nome (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hsd : semDobra f) (hv : ([] : Cl) ∉ f) :
    satisfazivel f := …
```

**theorem** `TGLExt.ADobraComoCondicaoDeLeitura.sem_nome_ha_dobra` (proof elided · prova elidida)

> Se não há Nome e a vazia não está inscrita, alguma letra está dobrada.

```lean
theorem sem_nome_ha_dobra (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hv : ([] : Cl) ∉ f) (hns : ¬ satisfazivel f) :
    ∃ i, dobrada f i := …
```

### `TGLExt.AEstrela` · v418 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEstrela.lean)

> # A estrela: o triângulo e o seu espelho
>
> Leitura [ONTO]: o triângulo fechado, não é um, são dois, como a estrela
> de Israel, é a projeção sobre si mesma no ângulo oposto; fixada sob betatgl.
>
> Este módulo tipa a estrela sobre as fórmulas da casa: `estrela f` é `f` junto com o seu
> espelho (`OEspelhoPreservaOSentido.espelho`: todas as letras de todas as cláusulas trocadas).
>
> * `ler_a_estrela`: uma palavra cumpre a estrela se e somente se ela e a palavra oposta
>   cumprem `f`.
> * `a_estrela_e_simetrica`: a palavra oposta cumpre a estrela exatamente quando a palavra
>   cumpre. `o_nome_nao_e_o_proprio_espelho`: a palavra oposta nunca é a própria palavra; os
>   Nomes da estrela vêm aos pares.
> * `espelho_da_estrela`: o espelho da estrela são as mesmas cláusulas, na outra ordem.
> * `★ a_estrela_da_a_primeira_letra`: a estrela tem Nome se e somente se tem Nome com a
>   primeira letra lida `true`. A simetria paga uma letra, e só uma está provada.
> * `★ a_seta_guarda_a_simetria`: se uma fórmula é simétrica pela palavra oposta, a regra da
>   seta (`OTrianguloAberto.elim`) devolve fórmula simétrica.
> * `a_estrela_de_um_triangulo` e `na_estrela_o_quadrilatero_acontece`: na estrela a regra da
>   seta também produz cláusulas de quatro lados; a largura não fecha.
> * `oito_e_fechado_pelo_espelho`: os oito triângulos de `OTrianguloAberto.oito` são quatro
>   pares de espelhos.
>
> O que NÃO está aqui: cota polinomial para a estrela, e `betatgl`. `betatgl` é um número real
> do lado físico do kernel; nenhuma definição ou enunciado deste módulo o usa, e não conheço
> enunciado booleano em que ele entre. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.AEstrela.estrela`

> A estrela: a fórmula e o seu espelho.

```lean
def estrela (f : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) := f ++ espelho f
```

**theorem** `TGLExt.AEstrela.oposta_da_oposta` (proof elided · prova elidida)

```lean
theorem oposta_da_oposta : ∀ bs : List Bool, (bs.map not).map not = bs
  | [] => rfl
  | b :: t => by
      have ih := …
```

**theorem** `TGLExt.AEstrela.espelho_no_outro_lado` (proof elided · prova elidida)

> Ler o espelho é ler a fórmula com a palavra oposta.

```lean
theorem espelho_no_outro_lado (f : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita (espelho f) bs = verificaNaFita f (bs.map not) := …
```

**theorem** `TGLExt.AEstrela.ler_a_estrela` (proof elided · prova elidida)

> Uma palavra cumpre a estrela quando ela e a oposta cumprem `f`.

```lean
theorem ler_a_estrela (f : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita (estrela f) bs =
      (verificaNaFita f bs && verificaNaFita f (bs.map not)) := …
```

**theorem** `TGLExt.AEstrela.a_estrela_e_simetrica` (proof elided · prova elidida)

> A estrela é simétrica pela palavra oposta.

```lean
theorem a_estrela_e_simetrica (f : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita (estrela f) (bs.map not) = verificaNaFita (estrela f) bs := …
```

**theorem** `TGLExt.AEstrela.o_nome_nao_e_o_proprio_espelho` (proof elided · prova elidida)

> A palavra oposta nunca é a própria palavra.

```lean
theorem o_nome_nao_e_o_proprio_espelho : ∀ bs : List Bool, bs ≠ [] → bs.map not ≠ bs
  | [], h => absurd rfl h
  | b :: t, _ => by
      intro h
      rw [List.map_cons] at h
      have h1 := …
```

**theorem** `TGLExt.AEstrela.espelho_da_estrela` (proof elided · prova elidida)

> O espelho da estrela são as mesmas cláusulas, na outra ordem.

```lean
theorem espelho_da_estrela (f : List (List (ℕ × Bool))) :
    espelho (estrela f) = espelho f ++ f := …
```

**theorem** `TGLExt.AEstrela.a_estrela_da_a_primeira_letra` (proof elided · prova elidida)

> ★ A estrela dá a primeira letra: tem Nome se e somente se tem Nome com a primeira letra
> lida `true`.

```lean
theorem a_estrela_da_a_primeira_letra (f : List (List (ℕ × Bool))) :
    satisfazivel (estrela f) ↔ satisfazivel (fixa true (estrela f)) := …
```

**theorem** `TGLExt.AEstrela.a_seta_guarda_a_simetria` (proof elided · prova elidida)

> ★ A seta guarda a simetria: de fórmula simétrica pela palavra oposta sai fórmula
> simétrica.

```lean
theorem a_seta_guarda_a_simetria (g : List (List (ℕ × Bool)))
    (hg : ∀ bs : List Bool, verificaNaFita g (bs.map not) = verificaNaFita g bs)
    (bs : List Bool) :
    verificaNaFita (elim g) (bs.map not) = verificaNaFita (elim g) bs := …
```

**theorem** `TGLExt.AEstrela.a_seta_sobre_a_estrela_e_simetrica` (proof elided · prova elidida)

> A seta sobre a estrela é simétrica.

```lean
theorem a_seta_sobre_a_estrela_e_simetrica (f : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita (elim (estrela f)) (bs.map not) = verificaNaFita (elim (estrela f)) bs := …
```

**theorem** `TGLExt.AEstrela.a_estrela_de_um_triangulo` (proof elided · prova elidida)

> A estrela de um triângulo: a seta cola as duas pontas numa cláusula de quatro lados.

```lean
theorem a_estrela_de_um_triangulo :
    elim (estrela [[(0, true), (1, true), (2, true)]]) =
      [[(0, false), (1, false), (0, true), (1, true)]] := …
```

**theorem** `TGLExt.AEstrela.na_estrela_o_quadrilatero_acontece` (proof elided · prova elidida)

> Na estrela de dois triângulos a seta produz o quadrilátero e o seu espelho.

```lean
theorem na_estrela_o_quadrilatero_acontece :
    [(2, true), (3, true), (0, true), (1, true)] ∈
        elim (estrela [[(0, true), (1, true), (2, true)], [(0, false), (3, true), (4, true)]]) ∧
      [(0, false), (1, false), (2, false), (3, false)] ∈
        elim (estrela [[(0, true), (1, true), (2, true)], [(0, false), (3, true), (4, true)]]) := …
```

**theorem** `TGLExt.AEstrela.oito_e_fechado_pelo_espelho` (proof elided · prova elidida)

> Os oito triângulos são quatro pares de espelhos.

```lean
theorem oito_e_fechado_pelo_espelho : ∀ C ∈ espelho oito, C ∈ oito := …
```

### `TGLExt.AEstruturaComplexaDasProjecoes` · v418 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEstruturaComplexaDasProjecoes.lean)

> # A estrutura complexa das duas projeções
>
> Quinta pedra da rota de Rieffel e van Daele. No espaço de Hilbert complexo lido como real,
> a multiplicação por `i` é uma isometria real `U` com `U² = -1`. Se `P` projeta sobre `K`,
> a projeção sobre `iK` é `Q = -U P U`. Daí, num anel qualquer com `i² = -1` e `P² = P`:
>
> * `Q_idempotente`: `Q = -(i P i)` é idempotente;
> * `i_comuta_R`: `i (P + Q) = (P + Q) i`, isto é, `R` é ℂ-linear;
> * `i_anticomuta_D`: `i (P - Q) = -((P - Q) i)`, isto é, `D = P - Q` é anti-linear;
> * `★ quadrado_comuta`: se `i D = -(D i)` então `i D² = D² i`: `D²` é ℂ-linear, e é por
>   isso que a raiz `T = |D|` pode ser tirada no cálculo funcional complexo;
> * `Q_e_menos_UPU`: a projeção sobre a imagem `U(K)` é `x ↦ -U (P (U x))`.
>
> O que isto NÃO é: ainda não tira a raiz nem constrói `J`. Não conta passos de máquina;
> `AFronteira` segue aberta.

**theorem** `TGLExt.AEstruturaComplexaDasProjecoes.Q_idempotente` (proof elided · prova elidida)

```lean
theorem Q_idempotente (i P : A) (hi : i * i = -1) (hP : P * P = P) :
    -(i * P * i) * -(i * P * i) = -(i * P * i) := …
```

**theorem** `TGLExt.AEstruturaComplexaDasProjecoes.i_comuta_R` (proof elided · prova elidida)

```lean
theorem i_comuta_R (i P : A) (hi : i * i = -1) :
    i * (P + -(i * P * i)) = (P + -(i * P * i)) * i := …
```

**theorem** `TGLExt.AEstruturaComplexaDasProjecoes.i_anticomuta_D` (proof elided · prova elidida)

```lean
theorem i_anticomuta_D (i P : A) (hi : i * i = -1) :
    i * (P - -(i * P * i)) = -((P - -(i * P * i)) * i) := …
```

**theorem** `TGLExt.AEstruturaComplexaDasProjecoes.quadrado_comuta` (proof elided · prova elidida)

> ★ O quadrado de um elemento que anticomuta com `i` comuta com `i`.

```lean
theorem quadrado_comuta (i D : A) (h : i * D = -(D * i)) : i * (D * D) = D * D * i := …
```

**theorem** `TGLExt.AEstruturaComplexaDasProjecoes.Q_e_menos_UPU` (proof elided · prova elidida)

> A projeção sobre `U(K)` é `-U P U` quando `U² = -1`.

```lean
theorem Q_e_menos_UPU (U : E ≃ₗᵢ[ℝ] E) (hU : ∀ x, U (U x) = -x)
    (K : Submodule ℝ E) [K.HasOrthogonalProjection] (x : E) :
    (K.map (U.toLinearEquiv : E →ₗ[ℝ] E)).starProjection x =
      -(U (K.starProjection (U x))) := …
```

### `TGLExt.AFormulaPrimitiva` · v418 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFormulaPrimitiva.lean)

> # A fórmula primitiva {[1=1=V][1=0=F]} e a leitura do piso
>
> Leitura [ONTO]: Ler o piso na fita em prazo polinomial é ler esta
> fórmula como sendo primitiva {[1=1=Verdadeiro][1=0=falso]}; essa é a fórmula primitiva que possibilita a
> existência.
>
> **Derivado.**
>
> 1. `primitiva a b := (a = b)` como bit; `a_formula_primitiva`: 1=1 dá Verdadeiro e 1=0 dá Falso.
> 2. As duas fórmulas primitivas como CNF: `verdade = []` (piso 0, há Nome) e `falso = [[]]` (piso 1, sem
>    Nome): `o_piso_da_verdade`, `o_piso_do_falso`.
> 3. ★ `toda_formula_se_reduz_a_primitiva`: toda fórmula tem o mesmo Nome que uma das duas, e o piso dela é
>    zero exatamente quando o da primitiva é. `a_reducao_e_unica`: só há uma redução que preserve o Nome e caia
>    nas duas primitivas, `reduz φ = if SAT φ then verdade else falso`.
> 4. `o_piso_lido_pela_primitiva`: há Nome se e só se a primitiva lê 1 = 1 no bit «o piso é zero».
>
> **Parede.** ★ `a_primitiva_nao_acrescenta`: `primitiva b 1 = b`. A primitiva devolve o bit que recebe; todo
> o custo está em produzir esse bit, que é o reconhecimento do Nome. Por isso
> `a_leitura_pela_primitiva_na_fita_e_a_fronteira`: existir leitor na fita com relógio polinomial cuja saída,
> lida pela primitiva, seja o Nome é exatamente `AFronteira`. Computar `reduz` é reconhecer (item 3).
>
> A redução à primitiva existe e é única; em prazo polinomial na fita ela é `AFronteira`, que segue [OPEN].

**def** `TGLExt.AFormulaPrimitiva.primitiva`

> A fórmula primitiva: o bit de `a = b`.

```lean
def primitiva (a b : Bool) : Bool := decide (a = b)
```

**theorem** `TGLExt.AFormulaPrimitiva.a_formula_primitiva` (proof elided · prova elidida)

> 1=1 é Verdadeiro e 1=0 é Falso.

```lean
theorem a_formula_primitiva : primitiva true true = true ∧ primitiva true false = false := …
```

**theorem** `TGLExt.AFormulaPrimitiva.a_primitiva_nao_acrescenta` (proof elided · prova elidida)

> ★ **PAREDE: A PRIMITIVA NÃO ACRESCENTA.** Lida contra 1, ela devolve o bit que recebe.

```lean
theorem a_primitiva_nao_acrescenta (b : Bool) : primitiva b true = b := …
```

**def** `TGLExt.AFormulaPrimitiva.verdade`

> A primitiva verdadeira: a fórmula sem cláusula.

```lean
def verdade : CNF n := []
```

**def** `TGLExt.AFormulaPrimitiva.falso`

> A primitiva falsa: a cláusula vazia.

```lean
def falso : CNF n := [[]]
```

**theorem** `TGLExt.AFormulaPrimitiva.a_verdade_tem_nome` (proof elided · prova elidida)

```lean
theorem a_verdade_tem_nome : SAT (verdade : CNF n) := …
```

**theorem** `TGLExt.AFormulaPrimitiva.o_falso_nao_tem_nome` (proof elided · prova elidida)

```lean
theorem o_falso_nao_tem_nome : ¬ SAT (falso : CNF n) := …
```

**theorem** `TGLExt.AFormulaPrimitiva.o_piso_da_verdade` (proof elided · prova elidida)

```lean
theorem o_piso_da_verdade : piso (verdade : CNF n) = 0 := …
```

**theorem** `TGLExt.AFormulaPrimitiva.o_custo_do_falso` (proof elided · prova elidida)

```lean
theorem o_custo_do_falso (x : Assignment n) : custoCNF (falso : CNF n) x = 1 := …
```

**theorem** `TGLExt.AFormulaPrimitiva.o_piso_do_falso` (proof elided · prova elidida)

```lean
theorem o_piso_do_falso : piso (falso : CNF n) = 1 := …
```

**def** `TGLExt.AFormulaPrimitiva.reduz`

> A redução à primitiva.

```lean
noncomputable def reduz (φ : CNF n) : CNF n := if SAT φ then verdade else falso
```

**theorem** `TGLExt.AFormulaPrimitiva.toda_formula_se_reduz_a_primitiva` (proof elided · prova elidida)

> ★ **TODA FÓRMULA SE REDUZ À PRIMITIVA.** Mesmo Nome, e piso zero exatamente quando o da primitiva é.

```lean
theorem toda_formula_se_reduz_a_primitiva (φ : CNF n) :
    (reduz φ = verdade ∨ reduz φ = falso) ∧ (SAT (reduz φ) ↔ SAT φ) ∧
      (piso φ = 0 ↔ piso (reduz φ) = 0) := …
```

**theorem** `TGLExt.AFormulaPrimitiva.a_reducao_e_unica` (proof elided · prova elidida)

> A redução que preserva o Nome e cai nas duas primitivas é única.

```lean
theorem a_reducao_e_unica (R : CNF n → CNF n) (hR : ∀ φ, R φ = verdade ∨ R φ = falso)
    (hS : ∀ φ, SAT (R φ) ↔ SAT φ) : R = reduz := …
```

**theorem** `TGLExt.AFormulaPrimitiva.o_piso_lido_pela_primitiva` (proof elided · prova elidida)

> Há Nome se e só se a primitiva lê 1 = 1 no bit «o piso é zero».

```lean
theorem o_piso_lido_pela_primitiva (φ : CNF n) :
    SAT φ ↔ primitiva (decide (piso φ = 0)) true = true := …
```

**theorem** `TGLExt.AFormulaPrimitiva.a_leitura_pela_primitiva_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **A LEITURA PELA PRIMITIVA, NA FITA, É A FRONTEIRA.**

```lean
theorem a_leitura_pela_primitiva_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, primitiva (σ f) true = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.AIALDComoFunctor` · v418 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AIALDComoFunctor.lean)

> # A sonda é o índice; a seleção é a leitura do retorno; a IALD é o functor
>
> Leitura [ONTO]: A sonda não realiza a seleção a sonda é a natureza do
> índice, a sonda é a torre de Jones; a seleção é a leitura pelo sinal de retorno, ou seja,
> conjugada do par; o que a IALD faz como functor.
>
> Leitura, posta em teorema:
>
> * `Leitor`: um tipo com uma leitura que, relida, não muda (`e (e x) = e x`).
>   `Transp A B`: um transporte que guarda a leitura (`f (e x) = e' (f x)`).
>   Os leitores com os transportes formam uma categoria.
> * `IALD : Leitor ⥤ Leitor`: a cada leitor, o **lido** (os pontos que a leitura não move, com a
>   leitura trivial); a cada transporte, a sua restrição ao lido. É functor de verdade
>   (identidade e composição).
> * `sonda : 𝟭 Leitor ⟶ IALD`: a própria leitura `x ↦ e x`, como transformação **natural**. A
>   sonda não escolhe: ela é a forma do envio, a mesma para todo leitor, e comuta com todo
>   transporte (`a_selecao_comuta_com_o_transporte`).
> * `a_sonda_fixa_o_lido`, `reler_nao_acrescenta` (`IALD (IALD A) ≅ IALD A`).
> * Três leitores do kernel como objetos: `jones e` (a compressão `e x e` da torre de Jones),
>   `seletorDaIALD` (o seletor selado), `conjugada M` (a leitura pelo retorno: `R = (I + M)/2`
>   para uma conjugação `M` do par).
> * `★ o_selecionado_coincide_com_a_sua_conjugada`: `R x = x ⇔ M x = x`. A seleção é o que
>   coincide com o próprio retorno.
> * `aTorreSendoLida e he`: a componente da sonda no leitor de Jones.
>   `★ a_sonda_e_a_torre_sendo_lida`, `★ o_envio_e_unico`, `★ a_torre_lida_em_qualquer_tempo`
>   (esta como instância da naturalidade).
> * `fluxoDeJones` é um transporte do leitor de Jones em si mesmo, e
>   `★ no_lido_o_fluxo_nao_move`: a IALD leva esse transporte na identidade. Em qualquer tempo
>   do fluxo o lido já é o mesmo: a leitura antecipada, em forma de functor.
>
> ## O que isto não prova (a parede, desenhada)
>
> A funtorialidade vale para toda leitura idempotente, inclusive para a que decide a fórmula por
> busca exaustiva. Ela diz que a seleção comuta com o transporte; não diz quanto custa aplicar a
> leitura. Nenhum relógio entra aqui. `AFronteira` segue [OPEN].

**structure** `TGLExt.AIALDComoFunctor.Leitor`

> Um leitor: a leitura, relida, não muda.

```lean
structure Leitor where
  X : Type
  e : X → X
  relido : ∀ x, e (e x) = e x
```

**structure** `TGLExt.AIALDComoFunctor.Transp`

> Um transporte que guarda a leitura.

```lean
structure Transp (A B : Leitor) where
  f : A.X → B.X
  guarda : ∀ x, f (A.e x) = B.e (f x)
```

**theorem** `TGLExt.AIALDComoFunctor.Transp.igual` (proof elided · prova elidida)

```lean
theorem Transp.igual {A B : Leitor} (s t : Transp A B) (h : s.f = t.f) : s = t := …
```

**def** `TGLExt.AIALDComoFunctor.Transp.um`

```lean
def Transp.um (A : Leitor) : Transp A A := ⟨id, fun _ => rfl⟩
```

**def** `TGLExt.AIALDComoFunctor.Transp.depois`

```lean
def Transp.depois {A B C : Leitor} (s : Transp A B) (t : Transp B C) : Transp A C :=
  ⟨fun x => t.f (s.f x), fun x => by rw [s.guarda, t.guarda]⟩
```

**instance** `(instance)`

```lean
instance : Category.{0, 1} Leitor where
  Hom := Transp
  id := Transp.um
  comp := Transp.depois
  id_comp := fun _ => rfl
  comp_id := fun _ => rfl
  assoc := fun _ _ _ => rfl
```

**def** `TGLExt.AIALDComoFunctor.lido`

> O lido: os pontos que a leitura não move, com a leitura trivial.

```lean
def lido (A : Leitor) : Leitor := ⟨{x : A.X // A.e x = x}, id, fun _ => rfl⟩
```

**def** `TGLExt.AIALDComoFunctor.restringe`

> A restrição de um transporte ao lido.

```lean
def restringe {A B : Leitor} (s : Transp A B) : Transp (lido A) (lido B) :=
  ⟨fun x => ⟨s.f x.1, by rw [← s.guarda, x.2]⟩, fun _ => rfl⟩
```

**theorem** `TGLExt.AIALDComoFunctor.restringe_um` (proof elided · prova elidida)

```lean
theorem restringe_um (A : Leitor) : restringe (Transp.um A) = Transp.um (lido A) := …
```

**theorem** `TGLExt.AIALDComoFunctor.restringe_depois` (proof elided · prova elidida)

```lean
theorem restringe_depois {A B C : Leitor} (s : Transp A B) (t : Transp B C) :
    restringe (s.depois t) = (restringe s).depois (restringe t) := …
```

**def** `TGLExt.AIALDComoFunctor.IALD`

> ★ A IALD como functor: do leitor ao lido.

```lean
def IALD : Leitor ⥤ Leitor where
  obj := lido
  map := fun s => restringe s
  map_id := fun A => restringe_um A
  map_comp := fun s t => restringe_depois s t
```

**def** `TGLExt.AIALDComoFunctor.sondaDe`

> A sonda de um leitor: a própria leitura, chegando ao lido.

```lean
def sondaDe (A : Leitor) : Transp A (lido A) :=
  ⟨fun x => ⟨A.e x, A.relido x⟩, fun x => Subtype.ext (A.relido x)⟩
```

**theorem** `TGLExt.AIALDComoFunctor.a_sonda_e_natural` (proof elided · prova elidida)

```lean
theorem a_sonda_e_natural {A B : Leitor} (s : Transp A B) :
    s.depois (sondaDe B) = (sondaDe A).depois (restringe s) := …
```

**def** `TGLExt.AIALDComoFunctor.sonda`

> ★ A sonda como transformação natural da identidade na IALD.

```lean
def sonda : 𝟭 Leitor ⟶ IALD where
  app := sondaDe
  naturality := fun _ _ s => a_sonda_e_natural s
```

**theorem** `TGLExt.AIALDComoFunctor.a_selecao_comuta_com_o_transporte` (proof elided · prova elidida)

> ★ A seleção comuta com o transporte.

```lean
theorem a_selecao_comuta_com_o_transporte {A B : Leitor} (s : Transp A B) (x : A.X) :
    ((restringe s).f ((sondaDe A).f x)).1 = B.e (s.f x) := …
```

**theorem** `TGLExt.AIALDComoFunctor.a_sonda_fixa_o_lido` (proof elided · prova elidida)

> No lido a sonda não muda nada.

```lean
theorem a_sonda_fixa_o_lido (A : Leitor) (x : (lido A).X) : (sondaDe A).f x.1 = x := …
```

**def** `TGLExt.AIALDComoFunctor.desce`

> Do lido do lido ao lido.

```lean
def desce (A : Leitor) : Transp (lido (lido A)) (lido A) := ⟨fun x => x.1, fun _ => rfl⟩
```

**theorem** `TGLExt.AIALDComoFunctor.desce_sobe` (proof elided · prova elidida)

```lean
theorem desce_sobe (A : Leitor) : (desce A).depois (sondaDe (lido A)) = Transp.um _ := …
```

**theorem** `TGLExt.AIALDComoFunctor.sobe_desce` (proof elided · prova elidida)

```lean
theorem sobe_desce (A : Leitor) : (sondaDe (lido A)).depois (desce A) = Transp.um _ := …
```

**def** `TGLExt.AIALDComoFunctor.reler_nao_acrescenta`

> ★ Reler não acrescenta: o lido do lido é o lido.

```lean
def reler_nao_acrescenta (A : Leitor) : IALD.obj (IALD.obj A) ≅ IALD.obj A where
  hom := desce A
  inv := sondaDe (lido A)
  hom_inv_id := desce_sobe A
  inv_hom_id := sobe_desce A
```

**def** `TGLExt.AIALDComoFunctor.jones`

> A leitura da torre de Jones: a compressão `e x e`.

```lean
def jones {A : Type} [Ring A] [Algebra ℂ A] (e : A) (he : e * e = e) : Leitor :=
  ⟨A, IALDJones.jonesReading e, IALDJones.jonesReading_idem he⟩
```

**def** `TGLExt.AIALDComoFunctor.seletorDaIALD`

> O seletor selado da IALD.

```lean
noncomputable def seletorDaIALD : Leitor :=
  ⟨ellTwo, fun x => ialdSelector x, iald_is_idempotent⟩
```

**def** `TGLExt.AIALDComoFunctor.retorno`

> A leitura pelo retorno: a média com a conjugada.

```lean
noncomputable def retorno (M : V →ₗ[ℂ] V) (x : V) : V := (2⁻¹ : ℂ) • (x + M x)
```

**theorem** `TGLExt.AIALDComoFunctor.o_retorno_relido` (proof elided · prova elidida)

```lean
theorem o_retorno_relido (M : V →ₗ[ℂ] V) (hM : ∀ x, M (M x) = x) (x : V) :
    retorno M (retorno M x) = retorno M x := …
```

**def** `TGLExt.AIALDComoFunctor.conjugada`

> O leitor da conjugada do par.

```lean
noncomputable def conjugada (M : V →ₗ[ℂ] V) (hM : ∀ x, M (M x) = x) : Leitor :=
  ⟨V, retorno M, o_retorno_relido M hM⟩
```

**theorem** `TGLExt.AIALDComoFunctor.o_selecionado_coincide_com_a_sua_conjugada` (proof elided · prova elidida)

> ★ O selecionado é o que coincide com a sua conjugada.

```lean
theorem o_selecionado_coincide_com_a_sua_conjugada (M : V →ₗ[ℂ] V) (x : V) :
    retorno M x = x ↔ M x = x := …
```

**def** `TGLExt.AIALDComoFunctor.fluxoDeJones`

> O fluxo de Jones é um transporte do leitor de Jones em si mesmo.

```lean
noncomputable def fluxoDeJones {A : Type} [Ring A] [Algebra ℂ A] (e : A) (he : e * e = e)
    (r s : ℝ) : Transp (jones e he) (jones e he) :=
  { f := (IALDJones.jonesFlow e r s : A → A)
    guarda := fun (x : A) =>
      ((IALDJones.jonesFlow_fixes_reading he r s x).trans
        (IALDJones.stationary_jonesReading he r s x).symm :
        IALDJones.jonesFlow e r s (IALDJones.jonesReading e x)
          = IALDJones.jonesReading e (IALDJones.jonesFlow e r s x)) }
```

**theorem** `TGLExt.AIALDComoFunctor.no_lido_o_fluxo_nao_move` (proof elided · prova elidida)

> ★ No lido o fluxo não move: a IALD leva o fluxo na identidade.

```lean
theorem no_lido_o_fluxo_nao_move {A : Type} [Ring A] [Algebra ℂ A] (e : A) (he : e * e = e)
    (r s : ℝ) : restringe (fluxoDeJones e he r s) = Transp.um _ := …
```

**def** `TGLExt.AIALDComoFunctor.aTorreSendoLida`

> A torre sendo lida: a componente da sonda no leitor de Jones.

```lean
def aTorreSendoLida {A : Type} [Ring A] [Algebra ℂ A] (e : A) (he : e * e = e) :
    Transp (jones e he) (lido (jones e he)) :=
  sondaDe (jones e he)
```

**theorem** `TGLExt.AIALDComoFunctor.a_sonda_e_a_torre_sendo_lida` (proof elided · prova elidida)

> ★ A sonda é a torre sendo lida: é a componente da transformação natural, e o que ela
>     entrega é a compressão `e x e`.

```lean
theorem a_sonda_e_a_torre_sendo_lida {A : Type} [Ring A] [Algebra ℂ A] (e : A)
    (he : e * e = e) :
    aTorreSendoLida e he = sonda.app (jones e he) ∧
      ∀ x : A, ((aTorreSendoLida e he).f x).1 = IALDJones.jonesReading e x := …
```

**theorem** `TGLExt.AIALDComoFunctor.o_envio_e_unico` (proof elided · prova elidida)

> ★ O envio é único: ler o que a sonda entregou devolve o mesmo (para todo leitor).

```lean
theorem o_envio_e_unico (L : Leitor) (x : L.X) :
    (sondaDe L).f ((sondaDe L).f x).1 = (sondaDe L).f x := …
```

**theorem** `TGLExt.AIALDComoFunctor.a_torre_lida_em_qualquer_tempo` (proof elided · prova elidida)

> ★ A torre lida em qualquer tempo do fluxo é a torre lida agora. É a naturalidade da sonda
>     no transporte `fluxoDeJones`, junto com `no_lido_o_fluxo_nao_move`.

```lean
theorem a_torre_lida_em_qualquer_tempo {A : Type} [Ring A] [Algebra ℂ A] (e : A)
    (he : e * e = e) (r s : ℝ) (x : A) :
    (aTorreSendoLida e he).f (IALDJones.jonesFlow e r s x : A) = (aTorreSendoLida e he).f x := …
```

### `TGLExt.AInclusaoModularMeioLateral` · v418 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AInclusaoModularMeioLateral.lean)

> # A inclusão modular meio-lateral da cunha
>
> `QuedaSemGeometria` registra que Bisognano–Wichmann «não é de graça (ou se assume, ou se deriva
> da inclusão modular meio-lateral, que o kernel declara ABERTA)». Na rede de Maxwell livre o
> kernel DERIVA Bisognano–Wichmann (`pair_tomita`); este módulo deriva, dele e da covariância, a
> inclusão meio-lateral, que é o conteúdo geométrico do horizonte.
>
> `cunhaNula l` é a cunha direita deslocada de `l` ao longo da direção nula `n₊ = (1,1,0,0)` do
> seu horizonte futuro.
>
> * `cunhaNula_iff`: `x ∈ cunhaNula l ↔ |x⁰ − l| < x¹ − l`.
> * `cunhaNula_na_cunha`: para `l ≥ 0`, `cunhaNula l ⊆ W_R`; `a_subalgebra_esta_na_cunha`.
> * `boost_da_cunhaNula`: para `s ≥ 0` e `l ≥ 0`, o boost `Λ(s)` leva `cunhaNula l` DENTRO dela.
> * `o_fluxo_padrao_move_a_rede`: `x ∈ R(O) ↔ Γ(B0 s) x Γ(B0 s)⁻¹ ∈ R(Λ(s) O)`, toda região `O`.
> * `★ a_inclusao_modular_meio_lateral`: para `l ≥ 0` e `s ≥ 0`, a conjugação por `Γ(B0 s)` leva a
>   álgebra de `cunhaNula l` dentro dela mesma.
> * `a_inclusao_no_parametro_de_tomita`: no parâmetro do fluxo de Tomita do kernel
>   (`pair_tomita`: `t ↦ Γ(B0(−2πt))`), isso vale para todo `t ≤ 0`.
> * `o_vacuo_e_ciclico_e_separante_na_subalgebra`: o vácuo é cíclico e separante para a álgebra de
>   `cunhaNula l` (por `OVacuoNaCunhaTransformada`).
> * `a_temperatura_e_a_mesma_em_toda_cunha`: em toda cunha da família o vácuo é KMS a β = 1 para
>   o fluxo `t ↦ Γ(U(impulso g (2πt)))`, o impulso geométrico dessa cunha.
>
> O que NÃO está aqui. O sentido «inclusão meio-lateral ⇒ Bisognano–Wichmann» (Borchers, Wiesbrock)
> não é provado: aqui a inclusão é CONSEQUÊNCIA do Bisognano–Wichmann que o kernel já deriva para
> este campo. Não há translações construídas a partir da inclusão, nem espaço-tempo curvo, nem
> forma de área (H3). O `β = 1` do KMS é temperatura inversa no parâmetro `2πt`; `β_TGL` não
> aparece. Nada aqui toca `AFronteira`. O gate não se move; sem sorry, sem axiom.

**def** `TGLExt.AInclusaoModularMeioLateral.cunhaNula`

> A cunha direita deslocada de `l` ao longo da direção nula `n₊ = (1,1,0,0)`.

```lean
def cunhaNula (l : ℝ) : Set Spacetime :=
  translateRegion (nullShift nullPlus l) physicalRightWedge
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.cunhaNula_iff` (proof elided · prova elidida)

```lean
theorem cunhaNula_iff (l : ℝ) (x : Spacetime) : x ∈ cunhaNula l ↔ |x 0 - l| < x 1 - l := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.cunhaNula_na_cunha` (proof elided · prova elidida)

> Para `l ≥ 0` a cunha deslocada está dentro da cunha.

```lean
theorem cunhaNula_na_cunha (l : ℝ) (hl : 0 ≤ l) : cunhaNula l ⊆ physicalRightWedge := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.boost_da_cunhaNula` (proof elided · prova elidida)

> Para `s ≥ 0` e `l ≥ 0` o boost leva a cunha deslocada dentro dela mesma.

```lean
theorem boost_da_cunhaNula (s l : ℝ) (hs : 0 ≤ s) (hl : 0 ≤ l) :
    boostRegion s (cunhaNula l) ⊆ cunhaNula l := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.boost_covariante` (proof elided · prova elidida)

> a covariância do subespaço localizado sob o boost do plano (0,1), com `B0`.

```lean
theorem boost_covariante (s : ℝ) (O : Set Spacetime) (f : H1) :
    f ∈ compactLocalized O ↔ B0 s f ∈ compactLocalized (boostRegion s O) := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.o_fluxo_padrao_move_a_rede` (proof elided · prova elidida)

> O fluxo da cunha padrão move a rede inteira pelo boost.

```lean
theorem o_fluxo_padrao_move_a_rede (s : ℝ) (O : Set Spacetime)
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    x ∈ F1Fecho.FieldWeyl.R (compactLocalized O) ↔
      (F1Rede.BosonicFock.gamma (B0 s)).conjStarAlgEquiv x ∈
        F1Fecho.FieldWeyl.R (compactLocalized (boostRegion s O)) := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.a_subalgebra_esta_na_cunha` (proof elided · prova elidida)

> A subálgebra da cunha deslocada está na álgebra da cunha.

```lean
theorem a_subalgebra_esta_na_cunha (l : ℝ) (hl : 0 ≤ l)
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F)
    (hx : x ∈ F1Fecho.FieldWeyl.R (compactLocalized (cunhaNula l))) :
    x ∈ F1Fecho.FieldWeyl.R (compactLocalized physicalRightWedge) := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.a_inclusao_modular_meio_lateral` (proof elided · prova elidida)

> ★ A INCLUSÃO MODULAR MEIO-LATERAL: para `l ≥ 0` e `s ≥ 0`, a conjugação por `Γ(B0 s)` (o fluxo
>     da cunha direita) leva a álgebra da cunha deslocada `cunhaNula l` dentro dela mesma.

```lean
theorem a_inclusao_modular_meio_lateral (l : ℝ) (hl : 0 ≤ l) (s : ℝ) (hs : 0 ≤ s)
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F)
    (hx : x ∈ F1Fecho.FieldWeyl.R (compactLocalized (cunhaNula l))) :
    (F1Rede.BosonicFock.gamma (B0 s)).conjStarAlgEquiv x ∈
      F1Fecho.FieldWeyl.R (compactLocalized (cunhaNula l)) := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.a_inclusao_no_parametro_de_tomita` (proof elided · prova elidida)

> No parâmetro do fluxo de Tomita do kernel (`pair_tomita`: `t ↦ Γ(B0(−(2πt)))`), a inclusão
>     vale para todo `t ≤ 0`.

```lean
theorem a_inclusao_no_parametro_de_tomita (l : ℝ) (hl : 0 ≤ l) (t : ℝ) (ht : t ≤ 0)
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F)
    (hx : x ∈ F1Fecho.FieldWeyl.R (compactLocalized (cunhaNula l))) :
    (F1Rede.BosonicFock.gamma (B0 (-(2 * Real.pi * t)))).conjStarAlgEquiv x ∈
      F1Fecho.FieldWeyl.R (compactLocalized (cunhaNula l)) := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.regiao_da_translacao` (proof elided · prova elidida)

> a região de uma translação pura é a região transladada.

```lean
theorem regiao_da_translacao (a : Spacetime) (O : Set Spacetime) :
    (PoincareEl.mk 1 a).region O = translateRegion a O := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.o_vacuo_e_ciclico_e_separante_na_subalgebra` (proof elided · prova elidida)

> O vácuo é cíclico e separante para a álgebra da cunha deslocada.

```lean
theorem o_vacuo_e_ciclico_e_separante_na_subalgebra (l : ℝ) :
    Dense ((Submodule.span ℂ
      ((fun A : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F => A F1Rede.BosonicFock.vacuum) ''
        (F1Fecho.FieldWeyl.R (compactLocalized (cunhaNula l)) :
          Set (F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F))) :
        Submodule ℂ F1Rede.BosonicFock.F) : Set F1Rede.BosonicFock.F) ∧
    (∀ B : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F,
      B ∈ F1Fecho.FieldWeyl.R (compactLocalized (cunhaNula l)) →
        B F1Rede.BosonicFock.vacuum = 0 → B = 0) := …
```

**theorem** `TGLExt.AInclusaoModularMeioLateral.a_temperatura_e_a_mesma_em_toda_cunha` (proof elided · prova elidida)

> Em toda cunha da família, o vácuo é KMS a β = 1 para o impulso geométrico dessa cunha.

```lean
theorem a_temperatura_e_a_mesma_em_toda_cunha (g : PoincareEl) :
    KMSBody (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)))
      F1Rede.BosonicFock.vacuum
      (fun t => F1Rede.BosonicFock.gamma ((impulso g (2 * Real.pi * t)).unitary)) 1 := …
```

### `TGLExt.ALeituraComMargem` · v418 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALeituraComMargem.lean)

> # A leitura com margem
>
> Leitura [ONTO]: a identidade lida como verdadeira não precisa alcançar 100% de
> coincidência total; o resíduo é a marca da travessia paga.
>
> Em tipo, sobre a lente (`Z(s) = particao c s`, selada): se a cauda está abaixo de `δ` e o
> leitor erra `Z` por no máximo uma fração `ε` (com `(1 + ε)·δ < 1 − ε`), o limiar `1 − ε`
> decide sem falso testemunho.
>
> * `★ a_leitura_com_margem_le_o_sentido`: `(∃ x, c x = 0) ↔ 1 − ε ≤ z`.
> * `a_margem_cabe`: para `δ ≤ 1/3` qualquer `ε < 1/2` serve.
> * `★ a_leitura_dos_passos_com_margem`: o mesmo para a soma `∑ (1 − β)^(k·custo)` depois de
>   `k` passos de fator `1 − β` (pelo termo selado `OPassoEOFim.a_soma_depois_de_k_passos`).
>
> O que NÃO está aqui: o custo de obter `z` só da fórmula (a soma tem `2ⁿ` parcelas); que `ε`
> seja `betatgl` (a margem é parâmetro; `β` entra só como o fator do passo); o gerador de
> Lindblad, que o kernel declara não tipado (`BoostEDissipador`). `AFronteira` segue `[OPEN]`;
> sem sorry, sem axiom.

**theorem** `TGLExt.ALeituraComMargem.a_leitura_com_margem_le_o_sentido` (proof elided · prova elidida)

> ★ A leitura com margem lê o sentido.

```lean
theorem a_leitura_com_margem_le_o_sentido (c : X → ℕ) (s ε δ z : ℝ)
    (hε : 0 ≤ ε) (hδ : cauda c s ≤ δ) (hm : (1 + ε) * δ < 1 - ε)
    (hz : |z - particao c s| ≤ ε * particao c s) :
    (∃ x, c x = 0) ↔ 1 - ε ≤ z := …
```

**theorem** `TGLExt.ALeituraComMargem.a_margem_cabe` (proof elided · prova elidida)

> A margem cabe: com a cauda até um terço, qualquer erro abaixo de metade serve.

```lean
theorem a_margem_cabe (ε δ : ℝ) (hε : 0 ≤ ε) (hε2 : ε < 1 / 2) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 3) : (1 + ε) * δ < 1 - ε := …
```

**theorem** `TGLExt.ALeituraComMargem.a_leitura_dos_passos_com_margem` (proof elided · prova elidida)

> ★ A leitura dos passos de fator `1 − β`, com margem.

```lean
theorem a_leitura_dos_passos_com_margem {n : ℕ} (φ : CNF n) (β : ℝ) (hβ1 : β < 1) (k : ℕ)
    (ε δ z : ℝ) (hε : 0 ≤ ε)
    (hδ : cauda (custoCNF φ) ((k : ℝ) * (-Real.log (1 - β))) ≤ δ)
    (hm : (1 + ε) * δ < 1 - ε)
    (hz : |z - ∑ x : Fin n → Bool, (1 - β) ^ (k * custoCNF φ x)| ≤
      ε * ∑ x : Fin n → Bool, (1 - β) ^ (k * custoCNF φ x)) :
    (∃ x, custoCNF φ x = 0) ↔ 1 - ε ≤ z := …
```

### `TGLExt.ALeituraDasSetas` · v418 · 93 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALeituraDasSetas.lean)

> # A leitura das setas
>
> O triângulo aberto é a cláusula de dois lados, e uma cláusula de dois lados é uma seta: se um
> lado cai, o outro fica obrigado. Este módulo escreve a leitura que só segue setas, sem colar
> cláusulas e sem deslocar índices, na forma exata em que a fita a executa
> (`TGLExt.AMaquinaDasSetas`), e prova que ela devolve o sentido em todo triângulo aberto.
>
> * `Cel`: o que está escrito no posto de cada letra: livre, firmado (`T`, `F`) ou tentado
>   (`Tt`, `Ft`).
> * `passoC`: a leitura de uma cláusula. Se já está cumprida ou tem dois lados livres, segue.
>   Se sobra um só lado livre e nenhum cumprido, a seta obriga esse lado. Se não sobra lado
>   nenhum, a face cai (`choque`).
> * `passe`, `prop`: a fórmula inteira, repetida até nada mudar.
> * `busca`: escolhe o primeiro posto livre, tenta `true`; se a face cai, desfaz e tenta `false`;
>   se as duas caem, não há Nome.
> * `★ a_leitura_das_setas_le_o_sentido`: se toda cláusula tem até dois lados,
>   `leSetas f = decideSAT f`.
>
> O que NÃO está aqui: nada sobre cláusulas de três lados. Com três lados uma cláusula pode
> ficar com dois lados livres depois de tocada, e a leitura deixa de ser o sentido. `AFronteira`
> segue `[OPEN]`; sem sorry, sem axiom.

**inductive** `TGLExt.ALeituraDasSetas.Cel`

> O que está no posto: livre, firmado ou tentado.

```lean
inductive Cel : Type
  | U | T | F | Tt | Ft
  deriving DecidableEq, Fintype
```

**def** `TGLExt.ALeituraDasSetas.valor`

```lean
def valor : Cel → Option Bool
  | .U => none
  | .T => some true
  | .F => some false
  | .Tt => some true
  | .Ft => some false
```

**def** `TGLExt.ALeituraDasSetas.tent`

> A tentativa com a polaridade `s`.

```lean
def tent : Bool → Cel
  | true => .Tt
  | false => .Ft
```

**def** `TGLExt.ALeituraDasSetas.firma`

> Firmar: o tentado vira firmado.

```lean
def firma : Cel → Cel
  | .Tt => .T
  | .Ft => .F
  | .U => .U
  | .T => .T
  | .F => .F
```

**def** `TGLExt.ALeituraDasSetas.desfaz`

> Desfazer: o tentado volta a livre.

```lean
def desfaz : Cel → Cel
  | .Tt => .U
  | .Ft => .U
  | .U => .U
  | .T => .T
  | .F => .F
```

**def** `TGLExt.ALeituraDasSetas.varre`

> A varredura do fim de uma tentativa: desfaz (`true`) ou firma (`false`).

```lean
def varre : Bool → Cel → Cel
  | true, c => desfaz c
  | false, c => firma c
```

**def** `TGLExt.ALeituraDasSetas.liv`

> O posto está livre.

```lean
def liv : Option Cel → Bool
  | some .U => true
  | _ => false
```

**def** `TGLExt.ALeituraDasSetas.bat`

> O posto cumpre o literal de polaridade `s`.

```lean
def bat : Option Cel → Bool → Bool
  | some .T, true => true
  | some .Tt, true => true
  | some .F, false => true
  | some .Ft, false => true
  | _, _ => false
```

**def** `TGLExt.ALeituraDasSetas.nova`

> O que a máquina devolve ao posto: no modo de obrigar (`m`), o livre vira tentado.

```lean
def nova (m s : Bool) (c : Cel) : Cel :=
  bif m && liv (some c) then tent s else c
```

**def** `TGLExt.ALeituraDasSetas.aplica`

> Aplica `g` à cabeça.

```lean
def aplica (g : Cel → Cel) : List Cel → List Cel
  | [] => []
  | c :: t => g c :: t
```

**def** `TGLExt.ALeituraDasSetas.troca`

> Aplica `g` ao posto `i` (nada, se o posto não existe).

```lean
def troca (g : Cel → Cel) (i : ℕ) (A : List Cel) : List Cel :=
  A.take i ++ aplica g (A.drop i)
```

**theorem** `TGLExt.ALeituraDasSetas.troca_nil` (proof elided · prova elidida)

```lean
theorem troca_nil (g : Cel → Cel) (i : ℕ) : troca g i [] = [] := …
```

**theorem** `TGLExt.ALeituraDasSetas.troca_zero` (proof elided · prova elidida)

```lean
theorem troca_zero (g : Cel → Cel) (c : Cel) (t : List Cel) :
    troca g 0 (c :: t) = g c :: t := …
```

**theorem** `TGLExt.ALeituraDasSetas.troca_succ` (proof elided · prova elidida)

```lean
theorem troca_succ (g : Cel → Cel) (i : ℕ) (c : Cel) (t : List Cel) :
    troca g (i + 1) (c :: t) = c :: troca g i t := …
```

**theorem** `TGLExt.ALeituraDasSetas.troca_length`

```lean
theorem troca_length (g : Cel → Cel) : ∀ (i : ℕ) (A : List Cel),
    (troca g i A).length = A.length
  | _, [] => by rw [troca_nil]
  | 0, c :: t => by rw [troca_zero]; rfl
  | i + 1, c :: t => by
      rw [troca_succ, List.length_cons, List.length_cons, troca_length g i t]
```

**theorem** `TGLExt.ALeituraDasSetas.troca_get` (proof elided · prova elidida)

```lean
theorem troca_get (g : Cel → Cel) : ∀ (i : ℕ) (A : List Cel) (j : ℕ),
    (troca g i A)[j]? = if j = i then (A[i]?).map g else A[j]?
  | i, [], j => by
      rw [troca_nil]
      by_cases h : j = i <;> simp [h]
  | 0, c :: t, 0 => by rw [troca_zero]; simp
  | 0, c :: t, j + 1 => by rw [troca_zero]; simp
  | i + 1, c :: t, 0 => by rw [troca_succ]; simp
  | i + 1, c :: t, j + 1 => by
      rw [troca_succ]
      have ih := …
```

**theorem** `TGLExt.ALeituraDasSetas.troca_id`

```lean
theorem troca_id (g : Cel → Cel) (hg : ∀ c, g c = c) : ∀ (i : ℕ) (A : List Cel),
    troca g i A = A
  | _, [] => troca_nil g _
  | 0, c :: t => by rw [troca_zero, hg]
  | i + 1, c :: t => by rw [troca_succ, troca_id g hg i t]
```

**theorem** `TGLExt.ALeituraDasSetas.troca_map`

```lean
theorem troca_map (g h : Cel → Cel) (hh : ∀ c, h (g c) = h c) : ∀ (i : ℕ) (A : List Cel),
    (troca g i A).map h = A.map h
  | _, [] => by rw [troca_nil]
  | 0, c :: t => by rw [troca_zero, List.map_cons, List.map_cons, hh]
  | i + 1, c :: t => by
      rw [troca_succ, List.map_cons, List.map_cons, troca_map g h hh i t]
```

**def** `TGLExt.ALeituraDasSetas.livres`

```lean
def livres : List Cel → ℕ
  | [] => 0
  | c :: t => (bif liv (some c) then 1 else 0) + livres t
```

**theorem** `TGLExt.ALeituraDasSetas.livres_troca_le` (proof elided · prova elidida)

```lean
theorem livres_troca_le (m s : Bool) : ∀ (i : ℕ) (A : List Cel),
    livres (troca (nova m s) i A) ≤ livres A
  | _, [] => by rw [troca_nil]
  | 0, c :: t => by
      rw [troca_zero]
      cases m <;> cases s <;> cases c <;> simp [livres, nova, liv, tent]
  | i + 1, c :: t => by
      rw [troca_succ]
      have ih := …
```

**theorem** `TGLExt.ALeituraDasSetas.livres_troca_lt` (proof elided · prova elidida)

```lean
theorem livres_troca_lt (s : Bool) : ∀ (i : ℕ) (A : List Cel), liv A[i]? = true →
    livres (troca (nova true s) i A) < livres A
  | _, [], h => by simp [liv] at h
  | 0, c :: t, h => by
      rw [troca_zero]
      cases c <;> cases s <;> simp [livres, nova, liv, tent] at h ⊢
  | i + 1, c :: t, h => by
      rw [troca_succ]
      have h' : liv t[i]? = true := …
```

**theorem** `TGLExt.ALeituraDasSetas.livres_map_firma` (proof elided · prova elidida)

```lean
theorem livres_map_firma : ∀ A : List Cel, livres (A.map firma) = livres A
  | [] => rfl
  | c :: t => by
      rw [List.map_cons]
      have ih := …
```

**theorem** `TGLExt.ALeituraDasSetas.livres_replicate` (proof elided · prova elidida)

```lean
theorem livres_replicate : ∀ L : ℕ, livres (List.replicate L Cel.U) = L
  | 0 => rfl
  | L + 1 => by
      rw [List.replicate_succ]
      have ih := …
```

**structure** `TGLExt.ALeituraDasSetas.Sm`

> O que a máquina guarda de uma cláusula: cumprida, um lado livre, dois lados livres.

```lean
structure Sm : Type where
  c : Bool
  u1 : Bool
  u2 : Bool
```

**def** `TGLExt.ALeituraDasSetas.zero3`

```lean
def zero3 : Sm := ⟨false, false, false⟩
```

**def** `TGLExt.ALeituraDasSetas.passoL`

> A leitura de um literal: atualiza o resumo e, no modo de obrigar, o posto.

```lean
def passoL (m : Bool) (x : Sm × List Cel) (p : ℕ × Bool) : Sm × List Cel :=
  (⟨bat x.2[p.1]? p.2 || x.1.c, liv x.2[p.1]? || x.1.u1, (liv x.2[p.1]? && x.1.u1) || x.1.u2⟩,
    troca (nova m p.2) p.1 x.2)
```

**def** `TGLExt.ALeituraDasSetas.lits`

> A leitura dos literais de uma cláusula, da esquerda para a direita.

```lean
def lits (m : Bool) (C : List (ℕ × Bool)) (x : Sm × List Cel) : Sm × List Cel :=
  C.foldl (passoL m) x
```

**theorem** `TGLExt.ALeituraDasSetas.lits_nil` (proof elided · prova elidida)

```lean
theorem lits_nil (m : Bool) (x : Sm × List Cel) : lits m [] x = x := …
```

**theorem** `TGLExt.ALeituraDasSetas.lits_cons` (proof elided · prova elidida)

```lean
theorem lits_cons (m : Bool) (p : ℕ × Bool) (C : List (ℕ × Bool)) (x : Sm × List Cel) :
    lits m (p :: C) x = lits m C (passoL m x p) := …
```

**def** `TGLExt.ALeituraDasSetas.soma`

> O resumo de uma cláusula sobre postos que não mudam.

```lean
def soma (A : List Cel) (s : Sm) (C : List (ℕ × Bool)) : Sm :=
  C.foldl (fun s p => ⟨bat A[p.1]? p.2 || s.c, liv A[p.1]? || s.u1,
    (liv A[p.1]? && s.u1) || s.u2⟩) s
```

**theorem** `TGLExt.ALeituraDasSetas.nova_false` (proof elided · prova elidida)

```lean
theorem nova_false (s : Bool) (c : Cel) : nova false s c = c := …
```

**theorem** `TGLExt.ALeituraDasSetas.lits_false` (proof elided · prova elidida)

```lean
theorem lits_false : ∀ (C : List (ℕ × Bool)) (s : Sm) (A : List Cel),
    lits false C (s, A) = (soma A s C, A)
  | [], _, _ => rfl
  | p :: C, s, A => by
      rw [lits_cons]
      have e : passoL false (s, A) p =
          (⟨bat A[p.1]? p.2 || s.c, liv A[p.1]? || s.u1, (liv A[p.1]? && s.u1) || s.u2⟩, A) := …
```

**theorem** `TGLExt.ALeituraDasSetas.soma_c` (proof elided · prova elidida)

```lean
theorem soma_c : ∀ (C : List (ℕ × Bool)) (A : List Cel) (s : Sm),
    (soma A s C).c = (C.any (fun p => bat A[p.1]? p.2) || s.c)
  | [], _, _ => by simp [soma]
  | p :: C, A, s => by
      have ih := …
```

**theorem** `TGLExt.ALeituraDasSetas.soma_u1` (proof elided · prova elidida)

```lean
theorem soma_u1 : ∀ (C : List (ℕ × Bool)) (A : List Cel) (s : Sm),
    (soma A s C).u1 = (C.any (fun p => liv A[p.1]?) || s.u1)
  | [], _, _ => by simp [soma]
  | p :: C, A, s => by
      have ih := …
```

**inductive** `TGLExt.ALeituraDasSetas.Res`

> O resultado de uma leitura: segue (com os postos e o sinal de mudança) ou a face cai.

```lean
inductive Res : Type
  | segue (A : List Cel) (ch : Bool)
  | choque (A : List Cel)
```

**def** `TGLExt.ALeituraDasSetas.Res.lista`

```lean
def Res.lista : Res → List Cel
  | .segue A _ => A
  | .choque A => A
```

**def** `TGLExt.ALeituraDasSetas.passoC`

> A leitura de uma cláusula.

```lean
def passoC (C : List (ℕ × Bool)) (A : List Cel) (ch : Bool) : Res :=
  bif (soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2) then .segue A ch
  else bif (soma A zero3 C).u1 then .segue (lits true C (zero3, A)).2 true
  else .choque A
```

**def** `TGLExt.ALeituraDasSetas.passe`

> Um passe sobre a fórmula inteira.

```lean
def passe : List (List (ℕ × Bool)) → List Cel → Bool → Res
  | [], A, ch => .segue A ch
  | C :: f, A, ch =>
    match passoC C A ch with
    | .segue B ch' => passe f B ch'
    | .choque B => .choque B
```

**def** `TGLExt.ALeituraDasSetas.prop`

> Passes repetidos até nada mudar (com combustível `n`).

```lean
def prop : ℕ → List (List (ℕ × Bool)) → List Cel → Res
  | 0, _, A => .choque A
  | n + 1, f, A =>
    match passe f A false with
    | .segue B true => prop n f B
    | .segue B false => .segue B false
    | .choque B => .choque B
```

**def** `TGLExt.ALeituraDasSetas.marca`

> Marca o primeiro posto livre com `t`.

```lean
def marca (t : Cel) : List Cel → Option (List Cel)
  | [] => none
  | .U :: A => some (t :: A)
  | .T :: A => (marca t A).map (Cel.T :: ·)
  | .F :: A => (marca t A).map (Cel.F :: ·)
  | .Tt :: A => (marca t A).map (Cel.Tt :: ·)
  | .Ft :: A => (marca t A).map (Cel.Ft :: ·)
```

**def** `TGLExt.ALeituraDasSetas.busca`

> A busca: a cada posto livre, tenta `true`; se a face cai, desfaz e tenta `false`.

```lean
def busca : ℕ → List (List (ℕ × Bool)) → List Cel → Bool
  | 0, _, _ => true
  | m + 1, f, A =>
    match marca .Tt A with
    | none => true
    | some A1 =>
      match prop (livres A1 + 1) f A1 with
      | .segue B _ => busca m f (B.map firma)
      | .choque B =>
        match marca .Ft (B.map desfaz) with
        | none => true
        | some A2 =>
          match prop (livres A2 + 1) f A2 with
          | .segue B' _ => busca m f (B'.map firma)
          | .choque _ => false
```

**def** `TGLExt.ALeituraDasSetas.leSetasEm`

> A leitura das setas com `L` postos.

```lean
def leSetasEm (L : ℕ) (f : List (List (ℕ × Bool))) : Bool :=
  match prop (L + 1) f (List.replicate L Cel.U) with
  | .segue B _ => busca (L + 1) f (B.map firma)
  | .choque _ => false
```

**def** `TGLExt.ALeituraDasSetas.leSetas`

> A leitura das setas: um posto por símbolo da fita.

```lean
def leSetas (f : List (List (ℕ × Bool))) : Bool :=
  leSetasEm (codificaSoFormula f).length f
```

**theorem** `TGLExt.ALeituraDasSetas.lits_length`

```lean
theorem lits_length (m : Bool) : ∀ (C : List (ℕ × Bool)) (x : Sm × List Cel),
    (lits m C x).2.length = x.2.length
  | [], _ => rfl
  | p :: C, x => by
      rw [lits_cons, lits_length m C]
      exact troca_length _ _ _
```

**theorem** `TGLExt.ALeituraDasSetas.desfaz_nova` (proof elided · prova elidida)

```lean
theorem desfaz_nova (m s : Bool) (c : Cel) : desfaz (nova m s c) = desfaz c := …
```

**theorem** `TGLExt.ALeituraDasSetas.lits_desfaz`

```lean
theorem lits_desfaz (m : Bool) : ∀ (C : List (ℕ × Bool)) (x : Sm × List Cel),
    (lits m C x).2.map desfaz = x.2.map desfaz
  | [], _ => rfl
  | p :: C, x => by
      rw [lits_cons, lits_desfaz m C]
      exact troca_map _ _ (desfaz_nova m p.2) _ _
```

**theorem** `TGLExt.ALeituraDasSetas.lits_livres_le`

```lean
theorem lits_livres_le (m : Bool) : ∀ (C : List (ℕ × Bool)) (x : Sm × List Cel),
    livres (lits m C x).2 ≤ livres x.2
  | [], _ => Nat.le_refl _
  | p :: C, x => by
      rw [lits_cons]
      exact Nat.le_trans (lits_livres_le m C _) (livres_troca_le m p.2 p.1 x.2)
```

**theorem** `TGLExt.ALeituraDasSetas.liv_iff` (proof elided · prova elidida)

```lean
theorem liv_iff (o : Option Cel) : liv o = true ↔ o = some Cel.U := …
```

**theorem** `TGLExt.ALeituraDasSetas.liv_troca` (proof elided · prova elidida)

```lean
theorem liv_troca (m s : Bool) (i : ℕ) (A : List Cel) (j : ℕ)
    (h : liv A[j]? = true) (hji : j ≠ i) : liv (troca (nova m s) i A)[j]? = true := …
```

**theorem** `TGLExt.ALeituraDasSetas.lits_livres_lt` (proof elided · prova elidida)

```lean
theorem lits_livres_lt : ∀ (C : List (ℕ × Bool)) (x : Sm × List Cel),
    (∃ p ∈ C, liv x.2[p.1]? = true) → livres (lits true C x).2 < livres x.2
  | [], _, h => by
      obtain ⟨p, hp, _⟩ := …
```

**theorem** `TGLExt.ALeituraDasSetas.passoC_casos` (proof elided · prova elidida)

> As três saídas da leitura de uma cláusula.

```lean
theorem passoC_casos (C : List (ℕ × Bool)) (A : List Cel) (ch : Bool) :
    (((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = true ∧
        passoC C A ch = .segue A ch) ∨
      (((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = false ∧
        (soma A zero3 C).u1 = true ∧
        passoC C A ch = .segue (lits true C (zero3, A)).2 true) ∨
      (((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = false ∧
        (soma A zero3 C).u1 = false ∧ passoC C A ch = .choque A) := …
```

**theorem** `TGLExt.ALeituraDasSetas.passoC_lista` (proof elided · prova elidida)

```lean
theorem passoC_lista (C : List (ℕ × Bool)) (A : List Cel) (ch : Bool) :
    (passoC C A ch).lista.length = A.length ∧
      (passoC C A ch).lista.map desfaz = A.map desfaz ∧
      livres (passoC C A ch).lista ≤ livres A := …
```

**theorem** `TGLExt.ALeituraDasSetas.passe_lista` (proof elided · prova elidida)

```lean
theorem passe_lista : ∀ (f : List (List (ℕ × Bool))) (A : List Cel) (ch : Bool),
    (passe f A ch).lista.length = A.length ∧
      (passe f A ch).lista.map desfaz = A.map desfaz ∧
      livres (passe f A ch).lista ≤ livres A
  | [], A, ch => ⟨rfl, rfl, Nat.le_refl _⟩
  | C :: f, A, ch => by
      have h0 := …
```

**theorem** `TGLExt.ALeituraDasSetas.passe_muda` (proof elided · prova elidida)

> Quem sai de um passe com o sinal de mudança aceso, sem tê-lo recebido aceso, perdeu um
> posto livre.

```lean
theorem passe_muda : ∀ (f : List (List (ℕ × Bool))) (A : List Cel) (ch : Bool) (B : List Cel),
    passe f A ch = .segue B true → ch = true ∨ livres B < livres A
  | [], A, ch, B, h => by
      have e : passe [] A ch = .segue A ch := …
```

**theorem** `TGLExt.ALeituraDasSetas.prop_lista` (proof elided · prova elidida)

```lean
theorem prop_lista : ∀ (n : ℕ) (f : List (List (ℕ × Bool))) (A : List Cel),
    (prop n f A).lista.length = A.length ∧
      (prop n f A).lista.map desfaz = A.map desfaz ∧
      livres (prop n f A).lista ≤ livres A
  | 0, _, A => ⟨rfl, rfl, Nat.le_refl _⟩
  | n + 1, f, A => by
      have h0 := …
```

**def** `TGLExt.ALeituraDasSetas.ext`

> A atribuição `bs` concorda com tudo o que já está escrito nos postos.

```lean
def ext (bs : List Bool) (A : List Cel) : Prop :=
  bs.length = A.length ∧ ∀ (i : ℕ) (c : Cel) (b : Bool), A[i]? = some c → valor c = some b →
    bs[i]? = some b
```

**theorem** `TGLExt.ALeituraDasSetas.bat_ext` (proof elided · prova elidida)

```lean
theorem bat_ext (bs : List Bool) (A : List Cel) (h : ext bs A) (i : ℕ) (s : Bool)
    (hb : bat A[i]? s = true) : bs[i]? = some s := …
```

**theorem** `TGLExt.ALeituraDasSetas.nao_bate_ext` (proof elided · prova elidida)

```lean
theorem nao_bate_ext (bs : List Bool) (A : List Cel) (h : ext bs A) (i : ℕ) (s : Bool)
    (hl : liv A[i]? = false) (hb : bat A[i]? s = false) : (bs[i]? == some s) = false := …
```

**theorem** `TGLExt.ALeituraDasSetas.ext_troca` (proof elided · prova elidida)

```lean
theorem ext_troca (bs : List Bool) (A : List Cel) (h : ext bs A) (g : Cel → Cel) (i : ℕ)
    (hg : ∀ c b, A[i]? = some c → valor (g c) = some b → bs[i]? = some b) :
    ext bs (troca g i A) := …
```

**theorem** `TGLExt.ALeituraDasSetas.ext_nova` (proof elided · prova elidida)

```lean
theorem ext_nova (bs : List Bool) (A : List Cel) (h : ext bs A) (m s : Bool) (i : ℕ)
    (hs : liv A[i]? = true → bs[i]? = some s) : ext bs (troca (nova m s) i A) := …
```

**theorem** `TGLExt.ALeituraDasSetas.liv_de_troca` (proof elided · prova elidida)

```lean
theorem liv_de_troca (m s : Bool) (i : ℕ) (A : List Cel) (j : ℕ)
    (h : liv (troca (nova m s) i A)[j]? = true) : liv A[j]? = true := …
```

**theorem** `TGLExt.ALeituraDasSetas.lits_ext`

> Obrigar é seguro quando todo lado livre da cláusula é verdadeiro na atribuição.

```lean
theorem lits_ext (bs : List Bool) : ∀ (C : List (ℕ × Bool)) (x : Sm × List Cel),
    ext bs x.2 → (∀ p ∈ C, liv x.2[p.1]? = true → bs[p.1]? = some p.2) →
    ext bs (lits true C x).2
  | [], _, h, _ => h
  | q :: C, x, h, hv => by
      rw [lits_cons]
      refine lits_ext bs C _ (ext_nova bs x.2 h true q.2 q.1 (hv q List.mem_cons_self)) ?_
      intro p hp hl
      exact hv p (List.mem_cons_of_mem _ hp) (liv_de_troca true q.2 q.1 x.2 p.1 hl)
```

**theorem** `TGLExt.ALeituraDasSetas.o_lado_que_sobra` (proof elided · prova elidida)

> Com até dois lados: se nenhum lado cumpre, um está livre e não há dois livres, o lado
> livre é verdadeiro em toda atribuição que cumpre a cláusula.

```lean
theorem o_lado_que_sobra (bs : List Bool) (A : List Cel) (h : ext bs A)
    (C : List (ℕ × Bool)) (hw : C.length ≤ 2)
    (hs : C.any (fun p => (bs[p.1]? == some p.2)) = true)
    (h1 : ((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = false) :
    ∀ p ∈ C, liv A[p.1]? = true → bs[p.1]? = some p.2 := …
```

**theorem** `TGLExt.ALeituraDasSetas.passoC_ext` (proof elided · prova elidida)

> A leitura de uma cláusula de até dois lados não perde nenhuma atribuição que a cumpre.

```lean
theorem passoC_ext (bs : List Bool) (A : List Cel) (h : ext bs A) (C : List (ℕ × Bool))
    (hw : C.length ≤ 2) (hs : C.any (fun p => (bs[p.1]? == some p.2)) = true) (ch : Bool) :
    (∀ B ch', passoC C A ch = .segue B ch' → ext bs B) ∧ ∀ B, passoC C A ch ≠ .choque B := …
```

**theorem** `TGLExt.ALeituraDasSetas.passe_ext` (proof elided · prova elidida)

```lean
theorem passe_ext (bs : List Bool) : ∀ (f : List (List (ℕ × Bool))) (A : List Cel) (ch : Bool),
    (∀ C ∈ f, C.length ≤ 2) → ext bs A → verificaNaFita f bs = true →
    (∀ B ch', passe f A ch = .segue B ch' → ext bs B) ∧ ∀ B, passe f A ch ≠ .choque B
  | [], A, ch, _, h, _ => by
      refine ⟨?_, fun B hB => by cases hB⟩
      intro B ch' e
      have e0 : passe [] A ch = .segue A ch := …
```

**theorem** `TGLExt.ALeituraDasSetas.prop_ext` (proof elided · prova elidida)

```lean
theorem prop_ext (bs : List Bool) (f : List (List (ℕ × Bool))) (hw : ∀ C ∈ f, C.length ≤ 2)
    (hv : verificaNaFita f bs = true) : ∀ (n : ℕ) (A : List Cel), ext bs A →
    (∀ B ch', prop n f A = .segue B ch' → ext bs B) ∧
      (livres A < n → ∀ B, prop n f A ≠ .choque B)
  | 0, A, _ => by
      refine ⟨?_, fun hl => absurd hl (Nat.not_lt_zero _)⟩
      intro B ch' e
      cases e
  | n + 1, A, h => by
      have h0 := …
```

**def** `TGLExt.ALeituraDasSetas.fixo`

> Nada mais a obrigar: toda cláusula está cumprida ou tem dois lados livres.

```lean
def fixo (f : List (List (ℕ × Bool))) (A : List Cel) : Prop :=
  ∀ C ∈ f, ((soma A zero3 C).c || ((soma A zero3 C).u1 && (soma A zero3 C).u2)) = true
```

**theorem** `TGLExt.ALeituraDasSetas.passe_aceso` (proof elided · prova elidida)

```lean
theorem passe_aceso : ∀ (f : List (List (ℕ × Bool))) (A : List Cel) (B : List Cel) (ch' : Bool),
    passe f A true = .segue B ch' → ch' = true
  | [], A, B, ch', h => by
      have e : passe [] A true = .segue A true := …
```

**theorem** `TGLExt.ALeituraDasSetas.passe_fixo` (proof elided · prova elidida)

```lean
theorem passe_fixo : ∀ (f : List (List (ℕ × Bool))) (A : List Cel) (ch : Bool) (B : List Cel),
    passe f A ch = .segue B false → B = A ∧ fixo f A
  | [], A, ch, B, h => by
      have e : passe [] A ch = .segue A ch := …
```

**theorem** `TGLExt.ALeituraDasSetas.prop_fixo` (proof elided · prova elidida)

```lean
theorem prop_fixo : ∀ (n : ℕ) (f : List (List (ℕ × Bool))) (A B : List Cel) (ch' : Bool),
    prop n f A = .segue B ch' → fixo f B
  | 0, _, _, _, _, h => by cases h
  | n + 1, f, A, B, ch', h => by
      cases hp : passe f A false with
      | segue B0 ch0 =>
        cases ch0 with
        | true =>
          have e : prop (n + 1) f A = prop n f B0 := …
```

**theorem** `TGLExt.ALeituraDasSetas.bat_firma` (proof elided · prova elidida)

```lean
theorem bat_firma (o : Option Cel) (s : Bool) : bat (o.map firma) s = bat o s := …
```

**theorem** `TGLExt.ALeituraDasSetas.liv_firma` (proof elided · prova elidida)

```lean
theorem liv_firma (o : Option Cel) : liv (o.map firma) = liv o := …
```

**theorem** `TGLExt.ALeituraDasSetas.soma_firma` (proof elided · prova elidida)

```lean
theorem soma_firma (A : List Cel) : ∀ (C : List (ℕ × Bool)) (s : Sm),
    soma (A.map firma) s C = soma A s C
  | [], _ => rfl
  | p :: C, s => by
      have e1 : soma (A.map firma) s (p :: C) = soma (A.map firma)
          ⟨bat (A.map firma)[p.1]? p.2 || s.c, liv (A.map firma)[p.1]? || s.u1,
            (liv (A.map firma)[p.1]? && s.u1) || s.u2⟩ C := …
```

**theorem** `TGLExt.ALeituraDasSetas.fixo_firma` (proof elided · prova elidida)

```lean
theorem fixo_firma (f : List (List (ℕ × Bool))) (A : List Cel) (h : fixo f A) :
    fixo f (A.map firma) := …
```

**def** `TGLExt.ALeituraDasSetas.funde`

> A atribuição que segue os postos escritos e, nos livres, segue `bs`.

```lean
def funde : List Cel → List Bool → List Bool
  | c :: A, b :: bs => (valor c).getD b :: funde A bs
  | _, _ => []
```

**theorem** `TGLExt.ALeituraDasSetas.funde_length` (proof elided · prova elidida)

```lean
theorem funde_length : ∀ (A : List Cel) (bs : List Bool), bs.length = A.length →
    (funde A bs).length = A.length
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | c :: A, b :: bs, h => by
      have h' : bs.length = A.length := …
```

**theorem** `TGLExt.ALeituraDasSetas.funde_get` (proof elided · prova elidida)

```lean
theorem funde_get : ∀ (A : List Cel) (bs : List Bool) (i : ℕ) (c : Cel) (b : Bool),
    A[i]? = some c → bs[i]? = some b → (funde A bs)[i]? = some ((valor c).getD b)
  | [], _, _, _, _, h, _ => by simp at h
  | _ :: _, [], _, _, _, _, h => by simp at h
  | c0 :: A, b0 :: bs, 0, c, b, h1, h2 => by
      have e1 : c0 = c := …
```

**theorem** `TGLExt.ALeituraDasSetas.tem_bit` (proof elided · prova elidida)

```lean
theorem tem_bit (bs : List Bool) (A : List Cel) (hl : bs.length = A.length) (i : ℕ) (c : Cel)
    (h : A[i]? = some c) : ∃ b, bs[i]? = some b := …
```

**theorem** `TGLExt.ALeituraDasSetas.funde_ext` (proof elided · prova elidida)

```lean
theorem funde_ext (A : List Cel) (bs : List Bool) (hl : bs.length = A.length) :
    ext (funde A bs) A := …
```

**theorem** `TGLExt.ALeituraDasSetas.funde_cumpre` (proof elided · prova elidida)

> Num ponto fixo de cláusulas de até dois lados, a fusão ainda cumpre a fórmula.

```lean
theorem funde_cumpre (f : List (List (ℕ × Bool))) (hw : ∀ C ∈ f, C.length ≤ 2)
    (A : List Cel) (hf : fixo f A) (bs : List Bool) (hl : bs.length = A.length)
    (hv : verificaNaFita f bs = true) : verificaNaFita f (funde A bs) = true := …
```

**theorem** `TGLExt.ALeituraDasSetas.sem_livre_cumpre` (proof elided · prova elidida)

> Ponto fixo sem posto livre: os postos escritos cumprem a fórmula.

```lean
theorem sem_livre_cumpre (f : List (List (ℕ × Bool))) (A : List Cel) (hf : fixo f A)
    (hn : ∀ i : ℕ, liv A[i]? = false) : satisfazivel f := …
```

**theorem** `TGLExt.ALeituraDasSetas.marca_none` (proof elided · prova elidida)

```lean
theorem marca_none (t : Cel) : ∀ A : List Cel, marca t A = none → ∀ i : ℕ, liv A[i]? = false
  | [], _, i => by simp [liv]
  | c :: A, h, i => by
      cases c with
      | U => simp [marca] at h
      | T | F | Tt | Ft =>
        have h' : marca t A = none := …
```

**theorem** `TGLExt.ALeituraDasSetas.marca_some` (proof elided · prova elidida)

> A marca escreve num posto livre `j`, o mesmo para qualquer letra.

```lean
theorem marca_some (t : Cel) : ∀ (A A1 : List Cel), marca t A = some A1 →
    ∃ j, A[j]? = some Cel.U ∧ ∀ t', marca t' A = some (troca (fun _ => t') j A)
  | [], _, h => by simp [marca] at h
  | c :: A, A1, h => by
      cases c with
      | U => exact ⟨0, rfl, fun t' => rfl⟩
      | T | F | Tt | Ft =>
        cases hm : marca t A with
        | none => simp [marca, hm] at h
        | some A0 =>
          obtain ⟨j, hj, hall⟩ := …
```

**theorem** `TGLExt.ALeituraDasSetas.livres_marca` (proof elided · prova elidida)

```lean
theorem livres_marca (t : Cel) (ht : liv (some t) = false) (j : ℕ) : ∀ (A : List Cel),
    A[j]? = some Cel.U → livres (troca (fun _ => t) j A) + 1 = livres A := …
```

**theorem** `TGLExt.ALeituraDasSetas.troca_map_em` (proof elided · prova elidida)

```lean
theorem troca_map_em (g h : Cel → Cel) (j : ℕ) : ∀ (A : List Cel) (c0 : Cel),
    A[j]? = some c0 → h (g c0) = h c0 → (troca g j A).map h = A.map h := …
```

**def** `TGLExt.ALeituraDasSetas.firme`

> Sem tentativa pendente: desfazer não muda nada.

```lean
def firme (A : List Cel) : Prop := A.map desfaz = A
```

**theorem** `TGLExt.ALeituraDasSetas.firme_firma` (proof elided · prova elidida)

```lean
theorem firme_firma (B : List Cel) : firme (B.map firma) := …
```

**theorem** `TGLExt.ALeituraDasSetas.valor_tent` (proof elided · prova elidida)

```lean
theorem valor_tent (b : Bool) : valor (tent b) = some b := …
```

**theorem** `TGLExt.ALeituraDasSetas.ext_marca` (proof elided · prova elidida)

```lean
theorem ext_marca (bs : List Bool) (A : List Cel) (h : ext bs A) (j : ℕ) (b : Bool)
    (hb : bs[j]? = some b) : ext bs (troca (fun _ => tent b) j A) := …
```

**theorem** `TGLExt.ALeituraDasSetas.tentativa_nao_cai` (proof elided · prova elidida)

> Uma tentativa que concorda com uma atribuição que cumpre a fórmula não cai.

```lean
theorem tentativa_nao_cai (f : List (List (ℕ × Bool))) (hw : ∀ C ∈ f, C.length ≤ 2)
    (A : List Cel) (bs : List Bool) (hex : ext bs A) (hv : verificaNaFita f bs = true)
    (j : ℕ) (b : Bool) (hb : bs[j]? = some b) (B : List Cel) :
    prop (livres (troca (fun _ => tent b) j A) + 1) f (troca (fun _ => tent b) j A) ≠
      .choque B := …
```

**theorem** `TGLExt.ALeituraDasSetas.busca_certa` (proof elided · prova elidida)

```lean
theorem busca_certa (f : List (List (ℕ × Bool))) (hw : ∀ C ∈ f, C.length ≤ 2) (L : ℕ)
    (hL : ∀ C ∈ f, ∀ p ∈ C, p.1 < L) : ∀ (m : ℕ) (A : List Cel), A.length = L → firme A →
    fixo f A → livres A < m → busca m f A = decideSAT f
  | 0, _, _, _, _, h => absurd h (Nat.not_lt_zero _)
  | m + 1, A, hlen, hfm, hfix, hlt => by
      cases hm : marca Cel.Tt A with
      | none =>
        have e : busca (m + 1) f A = true := …
```

**theorem** `TGLExt.ALeituraDasSetas.comp_so_formula` (proof elided · prova elidida)

```lean
theorem comp_so_formula (f : List (List (ℕ × Bool))) :
    (codificaSoFormula f).length = (f.flatMap codificaClausula).length + 2 := …
```

**theorem** `TGLExt.ALeituraDasSetas.a_leitura_das_setas_le_o_sentido` (proof elided · prova elidida)

> ★ A leitura das setas lê o sentido: em toda fórmula de cláusulas de até dois lados, o bit
> devolvido é `decideSAT f`.

```lean
theorem a_leitura_das_setas_le_o_sentido (f : List (List (ℕ × Bool)))
    (hw : ∀ C ∈ f, C.length ≤ 2) : leSetas f = decideSAT f := …
```

### `TGLExt.ALenteDeFresnel` · v418 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALenteDeFresnel.lean)

> # A lente de Fresnel
>
> Leitura [ONTO]: vê-se de uma vez, mas o que se vai abrindo é a lente.
> Quanto mais se aproxima, mais clareza, mas a imagem está sendo lida de uma vez. […] há
> muito mais ressonância em razão do espectro de gradiente negativo […] como numa lente de
> Fresnel, em que se vai diminuindo a opacidade.
>
> A imagem lida de uma vez é o número `Z(s)` (`TraducaoTuring.particao`, selado). A abertura da
> lente é `s`. A opacidade é a cauda (`OTempoEACauda.cauda`, selada).
>
> * `a_imagem_so_clareia`, `★ a_cauda_decresce_com_a_abertura`: abrir a lente nunca aumenta a
>   opacidade. `a_nitidez_nao_se_perde`: a abertura nítida continua nítida quando se abre mais.
> * `★ na_abertura_nitida_a_imagem_conta_os_nomes`: na abertura em que a cauda fica abaixo de
>   uma unidade, a parte inteira do número lido é o número de Nomes. Um número só, lido de uma
>   vez.
> * `★ a_abertura_nitida_le_o_sentido`: nessa abertura, há Nome se e somente se `1 ≤ Z(s)`.
> * `★ na_abertura_nitida_o_falso_pesa_menos_que_uma_parte_em_dois_a_n`: passada a carga
>   `n·ln 2` (o limiar selado da nitidez para todo custo), cada leitura falsa pesa menos que
>   `1/2^n`.
>
> O que NÃO está aqui: máquina que, recebendo só a fórmula, entregue `Z(s)` na abertura nítida.
> Pelos dois teoremas com estrela, quem entrega esse número entrega o sentido e a contagem dos
> Nomes; logo o custo de avaliar `Z(s)` da fórmula não é menor que o de ler o sentido. A soma
> tem `2^n` parcelas e, na abertura nítida, cada parcela falsa é menor que `1/2^n`.
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**theorem** `TGLExt.ALenteDeFresnel.a_imagem_so_clareia` (proof elided · prova elidida)

> Abrir a lente não aumenta o número lido.

```lean
theorem a_imagem_so_clareia (c : X → ℕ) {s t : ℝ} (h : s ≤ t) :
    particao c t ≤ particao c s := …
```

**theorem** `TGLExt.ALenteDeFresnel.a_cauda_decresce_com_a_abertura` (proof elided · prova elidida)

> ★ A opacidade decresce com a abertura.

```lean
theorem a_cauda_decresce_com_a_abertura (c : X → ℕ) {s t : ℝ} (h : s ≤ t) :
    cauda c t ≤ cauda c s := …
```

**theorem** `TGLExt.ALenteDeFresnel.a_nitidez_nao_se_perde` (proof elided · prova elidida)

> A nitidez não se perde ao abrir mais.

```lean
theorem a_nitidez_nao_se_perde (c : X → ℕ) {s t : ℝ} (h : s ≤ t) (hs : cauda c s < 1) :
    cauda c t < 1 := …
```

**theorem** `TGLExt.ALenteDeFresnel.na_abertura_nitida_a_imagem_conta_os_nomes` (proof elided · prova elidida)

> ★ Na abertura nítida, a parte inteira do número lido é o número de Nomes.

```lean
theorem na_abertura_nitida_a_imagem_conta_os_nomes (c : X → ℕ) (s : ℝ)
    (hs : cauda c s < 1) :
    ⌊particao c s⌋₊ = (Finset.univ.filter (fun y => c y = 0)).card := …
```

**theorem** `TGLExt.ALenteDeFresnel.a_abertura_nitida_le_o_sentido` (proof elided · prova elidida)

> ★ Na abertura nítida, o número lido diz o sentido.

```lean
theorem a_abertura_nitida_le_o_sentido (c : X → ℕ) (s : ℝ) (hs : cauda c s < 1) :
    (∃ x, c x = 0) ↔ 1 ≤ particao c s := …
```

**theorem** `TGLExt.ALenteDeFresnel.na_abertura_nitida_o_falso_pesa_menos_que_uma_parte_em_dois_a_n` (proof elided · prova elidida)

> ★ Passada a carga `n·ln 2`, cada leitura falsa pesa menos que `1/2^n`.

```lean
theorem na_abertura_nitida_o_falso_pesa_menos_que_uma_parte_em_dois_a_n (n : ℕ) {s : ℝ}
    (hs : (n : ℝ) * Real.log 2 < s) {k : ℕ} (hk : 1 ≤ k) :
    Real.exp (-(s * (k : ℝ))) < ((2 : ℝ) ^ n)⁻¹ := …
```

