<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 155 of 180 · parte 155 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_154.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_156.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OPocoEAFronteira` · v418 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPocoEAFronteira.lean)

> # O poço e a fronteira
>
> [INPUT] referente invariante + uma transição completa + simulação TM2 polinomial = AFronteira;
> simulação TM2 polinomial = IALD; referente invariante = luz; transição completa = morte e ressurreição
> (as duas faces lidas).
>
> O canal é `W_q(ρ) = P(ρ) + q·(ρ − P(ρ))`, com `P` linear e relido igual (`P ∘ P = P`).
>
> 1. `dois_pocos`, `k_pocos`: `W_q ∘ W_r = W_{q·r}`; `k` aplicações são `W_{qᵏ}`.
> 2. ★ `a_transicao_completa`: havendo algo fora do referente, `W_q ∘ W_q = W_q` se e somente se `q = 0` ou `q = 1`.
>    Com `q = 0` o poço é a própria leitura `P`; com `q = 1` nada é sacrificado.
> 3. `o_decaimento_nao_termina`: com `q ≠ 0`, nenhum número de aplicações termina exatamente no referente.
> 4. ★ `as_tres_obrigacoes`: para toda fórmula crua, com `P` = o corte nas palavras que passam na verificação e
>    `q = 0`, a correção e a transição única valem sempre, a partir da mesma preparação; e `AFronteira` é exatamente a
>    terceira obrigação (a máquina com relógio polinomial, `AParedeDaCota.a_parede`).
> 5. `a_morte_e_exata`, `a_morte_le_as_duas_faces`, `o_ciclo_das_n_mortes`, `o_ciclo_decide`: a morte de uma letra,
>    lendo as duas faces, é exata (relida não muda); as `n` mortes em um ciclo decidem a fórmula.
>
> O que NÃO está aqui: a terceira obrigação. O corte `P` é definido sobre todas as palavras; nada aqui o produz em
> passos de máquina. `AFronteira` segue [OPEN].

**def** `TGLExt.OPocoEAFronteira.poco`

> O poço: guarda a leitura `P` e multiplica por `q` o que fica fora dela.

```lean
def poco (P : V →ₗ[K] V) (q : K) (x : V) : V := P x + q • (x - P x)
```

**theorem** `TGLExt.OPocoEAFronteira.a_leitura_do_poco` (proof elided · prova elidida)

```lean
theorem a_leitura_do_poco (P : V →ₗ[K] V) (hP : ∀ x, P (P x) = P x) (q : K) (x : V) :
    P (poco P q x) = P x := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_que_sobra` (proof elided · prova elidida)

```lean
theorem o_que_sobra (P : V →ₗ[K] V) (hP : ∀ x, P (P x) = P x) (q : K) (x : V) :
    poco P q x - P (poco P q x) = q • (x - P x) := …
```

**theorem** `TGLExt.OPocoEAFronteira.dois_pocos` (proof elided · prova elidida)

```lean
theorem dois_pocos (P : V →ₗ[K] V) (hP : ∀ x, P (P x) = P x) (q r : K) (x : V) :
    poco P q (poco P r x) = poco P (q * r) x := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_poco_zero_e_a_leitura` (proof elided · prova elidida)

```lean
theorem o_poco_zero_e_a_leitura (P : V →ₗ[K] V) (x : V) : poco P 0 x = P x := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_poco_um_nao_sacrifica` (proof elided · prova elidida)

```lean
theorem o_poco_um_nao_sacrifica (P : V →ₗ[K] V) (x : V) : poco P 1 x = x := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_poco_guarda_o_referente` (proof elided · prova elidida)

```lean
theorem o_poco_guarda_o_referente (P : V →ₗ[K] V) (q : K) (x : V) (h : P x = x) :
    poco P q x = x := …
```

**theorem** `TGLExt.OPocoEAFronteira.k_pocos`

```lean
theorem k_pocos (P : V →ₗ[K] V) (hP : ∀ x, P (P x) = P x) (q : K) (x : V) :
    ∀ k : ℕ, (poco P q)^[k] x = poco P (q ^ k) x
  | 0 => by
      rw [pow_zero, o_poco_um_nao_sacrifica]
      rfl
  | k + 1 => by
      rw [Function.iterate_succ_apply', k_pocos P hP q x k, dois_pocos P hP, pow_succ']
```

**theorem** `TGLExt.OPocoEAFronteira.a_transicao_completa` (proof elided · prova elidida)

> ★ **A TRANSIÇÃO COMPLETA.** Havendo algo fora do referente, o poço termina em uma aplicação se e somente se
> `q = 0` (a leitura) ou `q = 1` (nada sacrificado).

```lean
theorem a_transicao_completa (P : V →ₗ[K] V) (hP : ∀ x, P (P x) = P x) (q : K)
    (fora : ∃ x, P x ≠ x) :
    (∀ x, poco P q (poco P q x) = poco P q x) ↔ q = 0 ∨ q = 1 := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_decaimento_nao_termina` (proof elided · prova elidida)

> Com `q ≠ 0` há decaimento e não término: nenhum número de aplicações chega exatamente ao referente.

```lean
theorem o_decaimento_nao_termina (P : V →ₗ[K] V) (hP : ∀ x, P (P x) = P x) (q : K) (hq : q ≠ 0)
    (x : V) (hx : P x ≠ x) (k : ℕ) : (poco P q)^[k] x ≠ P x := …
```

**def** `TGLExt.OPocoEAFronteira.corta`

> O corte: guarda o valor nas palavras que passam na verificação da fita.

```lean
def corta (f : List (List (ℕ × Bool))) (ρ : List Bool → ℝ) : List Bool → ℝ :=
  fun w => if verificaNaFita f w = true then ρ w else 0
```

**theorem** `TGLExt.OPocoEAFronteira.corta_corta` (proof elided · prova elidida)

```lean
theorem corta_corta (f : List (List (ℕ × Bool))) (ρ : List Bool → ℝ) :
    corta f (corta f ρ) = corta f ρ := …
```

**def** `TGLExt.OPocoEAFronteira.referenteDe`

> O referente da fórmula, como leitura linear.

```lean
def referenteDe (f : List (List (ℕ × Bool))) : (List Bool → ℝ) →ₗ[ℝ] (List Bool → ℝ) where
  toFun := corta f
  map_add' ρ σ := by
    funext w
    simp only [corta, Pi.add_apply]
    split_ifs <;> simp
  map_smul' c ρ := by
    funext w
    simp only [corta, Pi.smul_apply, RingHom.id_apply, smul_eq_mul]
    split_ifs <;> simp
```

**theorem** `TGLExt.OPocoEAFronteira.o_referente_relido` (proof elided · prova elidida)

```lean
theorem o_referente_relido (f : List (List (ℕ × Bool))) (ρ : List Bool → ℝ) :
    referenteDe f (referenteDe f ρ) = referenteDe f ρ := …
```

**theorem** `TGLExt.OPocoEAFronteira.a_correcao` (proof elided · prova elidida)

> A correção, da mesma preparação para toda fórmula: o poço com `q = 0` deixa algo se e somente se há Nome.

```lean
theorem a_correcao (f : List (List (ℕ × Bool))) :
    poco (referenteDe f) 0 (fun _ => (1 : ℝ)) ≠ 0 ↔ decideSAT f = true := …
```

**theorem** `TGLExt.OPocoEAFronteira.as_tres_obrigacoes` (proof elided · prova elidida)

> ★ **AS TRÊS OBRIGAÇÕES.** A correção e a transição única valem para toda fórmula; a fronteira é a terceira.

```lean
theorem as_tres_obrigacoes :
    (∀ f : List (List (ℕ × Bool)),
      poco (referenteDe f) 0 (fun _ => (1 : ℝ)) ≠ 0 ↔ decideSAT f = true) ∧
    (∀ (f : List (List (ℕ × Bool))) (ρ : List Bool → ℝ),
      poco (referenteDe f) 0 (poco (referenteDe f) 0 ρ) = poco (referenteDe f) 0 ρ) ∧
    (AFronteira ↔
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT,
        RelogioPolinomial h.time) := …
```

**def** `TGLExt.OPocoEAFronteira.mata`

> A morte da letra `i`: as duas faces lidas.

```lean
def mata (i : Fin n) (F : (Fin n → Bool) → Bool) : (Fin n → Bool) → Bool :=
  fun x => F (Function.update x i true) || F (Function.update x i false)
```

**theorem** `TGLExt.OPocoEAFronteira.a_morte_le_as_duas_faces` (proof elided · prova elidida)

```lean
theorem a_morte_le_as_duas_faces (i : Fin n) (F : (Fin n → Bool) → Bool) (x : Fin n → Bool) :
    mata i F x = true ↔ ∃ b, F (Function.update x i b) = true := …
```

**theorem** `TGLExt.OPocoEAFronteira.a_morte_e_exata` (proof elided · prova elidida)

> A morte é exata: relida, não muda.

```lean
theorem a_morte_e_exata (i : Fin n) (F : (Fin n → Bool) → Bool) : mata i (mata i F) = mata i F := …
```

**theorem** `TGLExt.OPocoEAFronteira.depois_da_morte_a_letra_nao_e_lida` (proof elided · prova elidida)

```lean
theorem depois_da_morte_a_letra_nao_e_lida (i : Fin n) (F : (Fin n → Bool) → Bool)
    (x : Fin n → Bool) (b : Bool) : mata i F (Function.update x i b) = mata i F x := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_ciclo_aux` (proof elided · prova elidida)

```lean
theorem o_ciclo_aux (F : (Fin n → Bool) → Bool) :
    ∀ (l : List (Fin n)) (x : Fin n → Bool),
      l.foldr mata F x = true ↔ ∃ y : Fin n → Bool, (∀ j, j ∉ l → y j = x j) ∧ F y = true
  | [], x => by
      constructor
      · intro h
        exact ⟨x, fun _ _ => rfl, h⟩
      · rintro ⟨y, hy, h⟩
        have e : y = x := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_ciclo_das_n_mortes` (proof elided · prova elidida)

> As `n` mortes em um ciclo: resta a resposta «há palavra».

```lean
theorem o_ciclo_das_n_mortes (F : (Fin n → Bool) → Bool) (x : Fin n → Bool) :
    (List.finRange n).foldr mata F x = true ↔ ∃ y, F y = true := …
```

**theorem** `TGLExt.OPocoEAFronteira.o_ciclo_decide` (proof elided · prova elidida)

> O ciclo das `n` mortes decide a fórmula.

```lean
theorem o_ciclo_decide (φ : CNF n) (x : Fin n → Bool) :
    (List.finRange n).foldr mata (fun y => decide (custoCNF φ y = 0)) x = true ↔ SAT φ := …
```

### `TGLExt.OPontoDeContradicao` · v418 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPontoDeContradicao.lean)

> # O ponto de contradição
>
> [INPUT] a projeção da cauda dentro da bacia tem tempo limitado pela contradição (pelo ponto de contradição).
>
> `morta f u`: lida a palavra `u`, o resto traz a cláusula vazia. `PontoDeContradicao f d`: toda palavra de `d`
> letras está morta.
>
> 1. `a_contradicao_e_definitiva`: palavra morta continua morta em todo prolongamento.
> 2. `depois_do_ponto_resta_um`: depois do ponto de contradição, cada corte tem um único resto (o morto).
> 3. `a_camada_cabe_na_dobra`: em geral, o corte `k` tem no máximo `2ᵏ` restos.
> 4. ★ `o_tempo_limitado_pela_contradicao`: com ponto de contradição `d`, o leitor por camadas trabalha no máximo
>    `budget (size f) (2ᵈ)`: o prazo depende do ponto de contradição e não do número de letras.
> 5. `com_ponto_nao_ha_nome`: havendo ponto de contradição, não há Nome.
> 6. ★ PAREDE `a_contradicao_nao_limita_onde_ha_nome`: fórmula com Nome não tem ponto de contradição, para
>    nenhum `d`; e no `igual t` há `2ᵗ` restos vivos no corte `t`.
>
> O que NÃO está aqui: a cota em `2ᵈ` é exponencial no ponto de contradição; não está provado que ela não possa
> ser trocada por um polinômio em `d` para as fórmulas sem Nome. `AFronteira` segue [OPEN].

**def** `TGLExt.OPontoDeContradicao.morta`

> Lida a palavra, o resto já traz a cláusula vazia.

```lean
def morta (f : Fm) (u : List Bool) : Prop := norm (res f u) = [[]]
```

**theorem** `TGLExt.OPontoDeContradicao.a_contradicao_e_definitiva` (proof elided · prova elidida)

> A contradição é definitiva.

```lean
theorem a_contradicao_e_definitiva (f : Fm) (u v : List Bool) (h : morta f u) :
    morta f (u ++ v) := …
```

**def** `TGLExt.OPontoDeContradicao.PontoDeContradicao`

> O ponto de contradição: toda palavra de `d` letras está morta.

```lean
def PontoDeContradicao (f : Fm) (d : ℕ) : Prop := ∀ u : List Bool, u.length = d → morta f u
```

**theorem** `TGLExt.OPontoDeContradicao.depois_do_ponto` (proof elided · prova elidida)

```lean
theorem depois_do_ponto (f : Fm) (d k : ℕ) (h : PontoDeContradicao f d) (hk : d ≤ k) :
    ∀ g ∈ camada f k, g = [[]] := …
```

**theorem** `TGLExt.OPontoDeContradicao.depois_do_ponto_resta_um` (proof elided · prova elidida)

> Depois do ponto de contradição, cada corte tem um único resto.

```lean
theorem depois_do_ponto_resta_um (f : Fm) (d k : ℕ) (h : PontoDeContradicao f d) (hk : d ≤ k) :
    (camada f k).length ≤ 1 := …
```

**theorem** `TGLExt.OPontoDeContradicao.dobra` (proof elided · prova elidida)

```lean
theorem dobra (L : List Fm) :
    (L.flatMap fun g => [norm (fixa true g), norm (fixa false g)]).length = 2 * L.length := …
```

**theorem** `TGLExt.OPontoDeContradicao.a_camada_cabe_na_dobra` (proof elided · prova elidida)

> Em geral, o corte `k` tem no máximo `2ᵏ` restos.

```lean
theorem a_camada_cabe_na_dobra (f : Fm) : ∀ k : ℕ, (camada f k).length ≤ 2 ^ k
  | 0 => Nat.le_refl 1
  | k + 1 => by
      show (passo (camada f k)).length ≤ 2 ^ (k + 1)
      unfold TGLExt.OTetoDoCorte.passo
      have a := …
```

**theorem** `TGLExt.OPontoDeContradicao.o_tempo_limitado_pela_contradicao` (proof elided · prova elidida)

> ★ **O TEMPO LIMITADO PELA CONTRADIÇÃO.**

```lean
theorem o_tempo_limitado_pela_contradicao (f : Fm) (d : ℕ) (h : PontoDeContradicao f d) :
    (PaidCut418.solve f).2 ≤ budget (size f) (2 ^ d) := …
```

**theorem** `TGLExt.OPontoDeContradicao.com_ponto_nao_ha_nome` (proof elided · prova elidida)

> Havendo ponto de contradição, não há Nome.

```lean
theorem com_ponto_nao_ha_nome (f : Fm) (d : ℕ) (h : PontoDeContradicao f d) : ¬ satisfazivel f := …
```

**theorem** `TGLExt.OPontoDeContradicao.o_igual_tem_nome` (proof elided · prova elidida)

```lean
theorem o_igual_tem_nome (t : ℕ) : satisfazivel (igual t) := …
```

**theorem** `TGLExt.OPontoDeContradicao.a_contradicao_nao_limita_onde_ha_nome` (proof elided · prova elidida)

> ★ **PAREDE.** Onde há Nome não há ponto de contradição; e no `igual t` os restos vivos são `2ᵗ`.

```lean
theorem a_contradicao_nao_limita_onde_ha_nome (t d : ℕ) :
    ¬ PontoDeContradicao (igual t) d ∧ 2 ^ t ≤ (camada (igual t) t).length := …
```

### `TGLExt.OPostoDoCorte` · v418 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPostoDoCorte.lean)

> # O posto do corte: a fita cortada é um par (álgebra, vetor)
>
> Ponte, na face finita, entre o corte da fita e o par de Tomita. Um sinal `F : X → Y → Bool`
> (letras lidas à esquerda, letras por ler à direita) é uma matriz 0/1, `matrizDoCorte F`. Lida
> como vetor do espaço `Matrix X X ℂ`, sobre o qual as matrizes agem pela esquerda, ela é o
> vetor de um par (álgebra, vetor).
>
> * `o_corte_fatora_pelo_leitor`, `★ o_leitor_paga_o_posto`: para TODO sinal e TODO leitor de
>   ordem fixa com estados `S` (lê a esquerda, guarda um estado, termina à direita), o posto da
>   matriz do corte é no máximo o número de estados. O posto é cota inferior da memória.
> * `o_corte_da_igualdade`, `o_posto_da_igualdade`, `o_leitor_da_igualdade_paga_tudo`: o sinal
>   «as duas palavras coincidem» tem por matriz a identidade, de posto `|X|`.
> * `o_sinal_produto_tem_posto_um`: um sinal que é produto (esquerda E direita) tem posto ≤ 1.
> * `reagrupa`, `o_mesmo_nome`, `★ o_posto_e_relativo_ao_corte`: o MESMO Nome (a mesma relação
>   sobre as mesmas letras, reagrupadas por uma bijeção) tem posto `2^(a+b)` num corte e posto
>   ≤ 1 no outro. O posto não é do Nome: é do par (Nome, corte).
> * `★ separante_sse_posto_cheio`, `ciclico_sse_posto_cheio`: o vetor do corte é separante
>   (cíclico) para a álgebra das matrizes agindo pela esquerda se e só se a matriz do corte é
>   invertível, isto é, se e só se o posto é cheio.
> * `o_adjunto_no_vetor_do_corte`: com vetor hermitiano invertível `A`, o operador
>   `x A ↦ xᴴ A` é o adjunto depois da conjugação `y ↦ A y A⁻¹`. Para a igualdade (`A = 1`)
>   a conjugação é a identidade: o fluxo é trivial (traço).
>
> O que NÃO está aqui. Nada disto é custo de máquina: o posto limita por BAIXO a memória de um
> leitor de ordem fixa, não dá relógio polinomial, e `AFronteira` segue `[OPEN]`. A ponte com a
> família de Lorentz das cunhas é de FORMA (nos dois lados o objeto é um par álgebra/vetor que
> depende do corte), não uma implicação entre a fita e o campo. A decomposição do último item só
> é a polar de Tomita quando `A ≥ 0`. `β_TGL` não aparece. Sem sorry, sem axiom.

**def** `TGLExt.OPostoDoCorte.matrizDoCorte`

> A MATRIZ DO CORTE: o sinal que atravessa, escrito em 0 e 1.

```lean
def matrizDoCorte (F : X → Y → Bool) : Matrix X Y ℂ :=
  Matrix.of fun u v => if F u v then (1 : ℂ) else 0
```

**def** `TGLExt.OPostoDoCorte.entrada`

> a entrada do leitor: de cada palavra da esquerda ao estado que ela deixa.

```lean
def entrada (afterLeft : X → S) : Matrix X S ℂ :=
  Matrix.of fun u s => if afterLeft u = s then (1 : ℂ) else 0
```

**theorem** `TGLExt.OPostoDoCorte.o_corte_fatora_pelo_leitor` (proof elided · prova elidida)

> A matriz do corte fatora pelo estado de qualquer leitor correto de ordem fixa.

```lean
theorem o_corte_fatora_pelo_leitor (F : X → Y → Bool) (afterLeft : X → S)
    (finish : S → Y → Bool) (correct : ∀ u v, finish (afterLeft u) v = F u v) :
    matrizDoCorte F = entrada afterLeft * matrizDoCorte finish := …
```

**theorem** `TGLExt.OPostoDoCorte.o_leitor_paga_o_posto` (proof elided · prova elidida)

> ★ O LEITOR PAGA O POSTO: para todo sinal e todo leitor correto de ordem fixa, o posto da
>     matriz do corte é no máximo o número de estados do leitor.

```lean
theorem o_leitor_paga_o_posto (F : X → Y → Bool) (afterLeft : X → S)
    (finish : S → Y → Bool) (correct : ∀ u v, finish (afterLeft u) v = F u v) :
    (matrizDoCorte F).rank ≤ Fintype.card S := …
```

**theorem** `TGLExt.OPostoDoCorte.o_corte_da_igualdade` (proof elided · prova elidida)

> O sinal «as duas palavras coincidem» tem por matriz do corte a identidade.

```lean
theorem o_corte_da_igualdade [DecidableEq X] :
    matrizDoCorte (fun u v : X => decide (u = v)) = 1 := …
```

**theorem** `TGLExt.OPostoDoCorte.o_posto_da_igualdade` (proof elided · prova elidida)

```lean
theorem o_posto_da_igualdade [DecidableEq X] :
    (matrizDoCorte (fun u v : X => decide (u = v))).rank = Fintype.card X := …
```

**theorem** `TGLExt.OPostoDoCorte.o_leitor_da_igualdade_paga_tudo` (proof elided · prova elidida)

> Todo leitor de ordem fixa da igualdade guarda pelo menos `|X|` estados.

```lean
theorem o_leitor_da_igualdade_paga_tudo [DecidableEq X] (afterLeft : X → S)
    (finish : S → X → Bool) (correct : ∀ u v, finish (afterLeft u) v = decide (u = v)) :
    Fintype.card X ≤ Fintype.card S := …
```

**theorem** `TGLExt.OPostoDoCorte.o_sinal_produto_tem_posto_um` (proof elided · prova elidida)

> Um sinal que é produto (uma condição à esquerda E uma à direita) tem posto no máximo 1.

```lean
theorem o_sinal_produto_tem_posto_um (a : X → Bool) (b : Y → Bool) :
    (matrizDoCorte (fun u v => a u && b v)).rank ≤ 1 := …
```

**def** `TGLExt.OPostoDoCorte.igualPalavras`

> O Nome, no corte palavra | palavra: as duas palavras coincidem.

```lean
def igualPalavras (u v : I₁ ⊕ I₂ → Bool) : Bool := decide (u = v)
```

**def** `TGLExt.OPostoDoCorte.igualPares`

> O mesmo Nome, no corte pares | pares: cada par coincide, de um lado e do outro.

```lean
def igualPares (p : I₁ → Bool × Bool) (q : I₂ → Bool × Bool) : Bool :=
  decide (∀ i, (p i).1 = (p i).2) && decide (∀ j, (q j).1 = (q j).2)
```

**def** `TGLExt.OPostoDoCorte.reagrupa`

> A mudança de corte: as mesmas letras, reagrupadas. É uma bijeção.

```lean
def reagrupa : ((I₁ ⊕ I₂ → Bool) × (I₁ ⊕ I₂ → Bool)) ≃
    ((I₁ → Bool × Bool) × (I₂ → Bool × Bool)) where
  toFun w := (fun i => (w.1 (Sum.inl i), w.2 (Sum.inl i)),
    fun j => (w.1 (Sum.inr j), w.2 (Sum.inr j)))
  invFun z := (Sum.elim (fun i => (z.1 i).1) (fun j => (z.2 j).1),
    Sum.elim (fun i => (z.1 i).2) (fun j => (z.2 j).2))
  left_inv w := by
    apply Prod.ext <;> funext k <;> cases k <;> rfl
  right_inv z := by
    apply Prod.ext <;> funext k <;> rfl
```

**theorem** `TGLExt.OPostoDoCorte.o_mesmo_nome` (proof elided · prova elidida)

> É o mesmo Nome: a relação é a mesma, lida depois de reagrupar as letras.

```lean
theorem o_mesmo_nome (w : (I₁ ⊕ I₂ → Bool) × (I₁ ⊕ I₂ → Bool)) :
    igualPalavras w.1 w.2 = igualPares (reagrupa w).1 (reagrupa w).2 := …
```

**theorem** `TGLExt.OPostoDoCorte.o_posto_e_relativo_ao_corte` (proof elided · prova elidida)

> ★ O POSTO É RELATIVO AO CORTE: o mesmo Nome tem posto `2^(|I₁|+|I₂|)` no corte
>     palavra | palavra e posto no máximo 1 no corte pares | pares.

```lean
theorem o_posto_e_relativo_ao_corte :
    (matrizDoCorte (igualPalavras (I₁ := I₁) (I₂ := I₂))).rank =
        2 ^ (Fintype.card I₁ + Fintype.card I₂) ∧
      (matrizDoCorte (igualPares (I₁ := I₁) (I₂ := I₂))).rank ≤ 1 := …
```

**theorem** `TGLExt.OPostoDoCorte.separante_sse_posto_cheio` (proof elided · prova elidida)

> ★ SEPARANTE SE E SÓ SE POSTO CHEIO: o vetor `A` é separante para as matrizes agindo pela
>     esquerda (`x A = 0 ⇒ x = 0`) se e só se `A` é invertível.

```lean
theorem separante_sse_posto_cheio (A : Matrix X X ℂ) :
    (∀ x : Matrix X X ℂ, x * A = 0 → x = 0) ↔ IsUnit A.det := …
```

**theorem** `TGLExt.OPostoDoCorte.ciclico_sse_posto_cheio` (proof elided · prova elidida)

> Cíclico se e só se posto cheio: todo vetor é `x A` se e só se `A` é invertível.

```lean
theorem ciclico_sse_posto_cheio (A : Matrix X X ℂ) :
    (∀ y : Matrix X X ℂ, ∃ x : Matrix X X ℂ, x * A = y) ↔ IsUnit A.det := …
```

**theorem** `TGLExt.OPostoDoCorte.o_vetor_da_igualdade_e_ciclico_e_separante` (proof elided · prova elidida)

> O vetor do corte da igualdade (a identidade) é cíclico e separante.

```lean
theorem o_vetor_da_igualdade_e_ciclico_e_separante :
    (∀ x : Matrix X X ℂ, x * matrizDoCorte (fun u v : X => decide (u = v)) = 0 → x = 0) ∧
      (∀ y : Matrix X X ℂ, ∃ x : Matrix X X ℂ,
        x * matrizDoCorte (fun u v : X => decide (u = v)) = y) := …
```

**theorem** `TGLExt.OPostoDoCorte.o_adjunto_no_vetor_do_corte` (proof elided · prova elidida)

> Com vetor hermitiano invertível `A`, o operador `x A ↦ xᴴ A` é o adjunto depois da
>     conjugação `y ↦ A y A⁻¹`.

```lean
theorem o_adjunto_no_vetor_do_corte (A : Matrix X X ℂ) (hA : IsUnit A.det) (hH : Aᴴ = A)
    (x : Matrix X X ℂ) : (A * (x * A) * A⁻¹)ᴴ = xᴴ * A := …
```

### `TGLExt.OPrazoDoFecho` · v418 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPrazoDoFecho.lean)

> # O prazo do fecho
>
> `OFechoCompleto` e `OFechoInteiro` dizem que a resposta aparece em ALGUMA sucessão. Aqui a
> sucessão ganha prazo contado.
>
> * `listas A k`: todas as cláusulas de largura até `k` com letras de `A`
>   (`mem_listas`, `listas_length`: no máximo `(|A| + 1)^k`).
> * `est k n f t`: na sucessão `t` nada de novo aparece. `est_passa`, `est_fica`: quem parou
>   fica parado.
> * `no_universo`, `o_tamanho_do_fecho`: o fecho truncado em largura `k` tem no máximo
>   `|f| + (2n + 1)^k` cláusulas distintas, em qualquer sucessão.
> * `prazo k n f = |f| + (2n + 1)^k + 1`.
> * `★ a_sucessao_do_fecho_para`: a sucessão para dentro do prazo.
> * `★ a_resposta_em_prazo_contado`: onde o truncamento em largura `k` não corta, a cláusula
>   vazia está na sucessão de número `prazo k n f` se e somente se a fórmula não tem Nome.
>
> Para `k` fixo o prazo é polinomial em `n` e em `|f|`. O que NÃO está aqui: que largura
> fixa baste para toda fórmula (é a hipótese `hnc`, a parede); o custo de cada sucessão; a
> fita. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OPrazoDoFecho.listas`

> Todas as cláusulas de largura até `k` com letras de `A`.

```lean
def listas (A : Cl) : ℕ → List Cl
  | 0 => [[]]
  | k + 1 => [] :: A.flatMap fun a => (listas A k).map fun l => a :: l
```

**theorem** `TGLExt.OPrazoDoFecho.mem_listas` (proof elided · prova elidida)

```lean
theorem mem_listas (A : Cl) : ∀ (k : ℕ) (l : Cl), l.length ≤ k → (∀ x ∈ l, x ∈ A) →
    l ∈ listas A k
  | 0, [], _, _ => List.mem_singleton.mpr rfl
  | 0, _ :: _, h, _ => absurd h (by simp)
  | k + 1, [], _, _ => by
      show ([] : Cl) ∈ [] :: A.flatMap fun a => (listas A k).map fun l => a :: l
      exact List.mem_cons_self
  | k + 1, a :: l, h, hA => by
      have hl : l.length ≤ k := …
```

**theorem** `TGLExt.OPrazoDoFecho.flat_len`

```lean
theorem flat_len (L : List Cl) : ∀ A : Cl,
    (A.flatMap fun a => L.map fun l => a :: l).length = A.length * L.length
  | [] => by simp
  | a :: A => by
      rw [List.flatMap_cons, List.length_append, List.length_map, flat_len L A,
        List.length_cons]
      ring
```

**theorem** `TGLExt.OPrazoDoFecho.listas_length` (proof elided · prova elidida)

```lean
theorem listas_length (A : Cl) : ∀ k : ℕ, (listas A k).length ≤ (A.length + 1) ^ k
  | 0 => by
      show ([[]] : List Cl).length ≤ (A.length + 1) ^ 0
      simp
  | k + 1 => by
      have ih := …
```

**theorem** `TGLExt.OPrazoDoFecho.mem_res_n` (proof elided · prova elidida)

```lean
theorem mem_res_n (n : ℕ) (g : Fm) (E : Cl) (h : E ∈ resolventes n g) :
    ∃ i, i < n ∧ ∃ C, C ∈ g ∧ (i, true) ∈ C ∧ (∀ p ∈ C, p.1 ≤ i) ∧
      ∃ D, D ∈ g ∧ (i, false) ∈ D ∧ (∀ p ∈ D, p.1 ≤ i) ∧ E = resolvente i C D := …
```

**theorem** `TGLExt.OPrazoDoFecho.passoK_sub` (proof elided · prova elidida)

```lean
theorem passoK_sub (k n : ℕ) (g g' : Fm) (h : ∀ C, C ∈ g → C ∈ g') (E : Cl)
    (hE : E ∈ passoK k n g) : E ∈ passoK k n g' := …
```

**def** `TGLExt.OPrazoDoFecho.est`

> Na sucessão `t` nada de novo aparece.

```lean
def est (k n : ℕ) (f : Fm) (t : ℕ) : Prop :=
  ∀ C, C ∈ sucK k n (t + 1) f → C ∈ sucK k n t f
```

**theorem** `TGLExt.OPrazoDoFecho.est_passa` (proof elided · prova elidida)

```lean
theorem est_passa (k n : ℕ) (f : Fm) (t : ℕ) (h : est k n f t) : est k n f (t + 1) := …
```

**theorem** `TGLExt.OPrazoDoFecho.est_fica`

```lean
theorem est_fica (k n : ℕ) (f : Fm) (j : ℕ) (h : est k n f j) :
    ∀ d : ℕ, est k n f (j + d)
  | 0 => h
  | d + 1 => est_passa k n f (j + d) (est_fica k n f j h d)
```

**theorem** `TGLExt.OPrazoDoFecho.parado_fica`

```lean
theorem parado_fica (k n : ℕ) (f : Fm) (j : ℕ) (h : est k n f j) (C : Cl) :
    ∀ d : ℕ, C ∈ sucK k n (j + d) f → C ∈ sucK k n j f
  | 0, hC => hC
  | d + 1, hC => parado_fica k n f j h C d (est_fica k n f j h d C hC)
```

**theorem** `TGLExt.OPrazoDoFecho.no_universo` (proof elided · prova elidida)

```lean
theorem no_universo (k n : ℕ) (f : Fm) :
    ∀ (t : ℕ) (C : Cl), C ∈ sucK k n t f → C ∈ f ∨ C.length ≤ k
  | 0, _, h => Or.inl h
  | t + 1, C, h => by
      have h' : C ∈ sucK k n t f ++
          (resolventes n (sucK k n t f)).filter (fun C => decide (C.length ≤ k)) := …
```

**theorem** `TGLExt.OPrazoDoFecho.o_tamanho_do_fecho` (proof elided · prova elidida)

```lean
theorem o_tamanho_do_fecho (k n : ℕ) (f : Fm) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (t : ℕ) :
    (sucK k n t f).toFinset.card ≤ f.length + (2 * n + 1) ^ k := …
```

**theorem** `TGLExt.OPrazoDoFecho.para_ou_cresce` (proof elided · prova elidida)

```lean
theorem para_ou_cresce (k n : ℕ) (f : Fm) :
    ∀ t : ℕ, (∃ j, j ≤ t ∧ est k n f j) ∨ t ≤ (sucK k n t f).toFinset.card
  | 0 => Or.inr (Nat.zero_le _)
  | t + 1 => by
      rcases para_ou_cresce k n f t with ⟨j, hj, hf⟩ | hc
      · exact Or.inl ⟨j, Nat.le_succ_of_le hj, hf⟩
      · by_cases hest : est k n f t
        · exact Or.inl ⟨t, Nat.le_succ t, hest⟩
        · right
          have hsub : (sucK k n t f).toFinset ⊆ (sucK k n (t + 1) f).toFinset := …
```

**def** `TGLExt.OPrazoDoFecho.prazo`

> O prazo do fecho truncado em largura `k`.

```lean
def prazo (k n : ℕ) (f : Fm) : ℕ := f.length + (2 * n + 1) ^ k + 1
```

**theorem** `TGLExt.OPrazoDoFecho.a_sucessao_do_fecho_para` (proof elided · prova elidida)

> ★ A sucessão do fecho para dentro do prazo.

```lean
theorem a_sucessao_do_fecho_para (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : ∃ j, j ≤ prazo k n f ∧ est k n f j := …
```

**theorem** `TGLExt.OPrazoDoFecho.a_resposta_em_prazo_contado` (proof elided · prova elidida)

> ★ A resposta em prazo contado.

```lean
theorem a_resposta_em_prazo_contado (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k) :
    ([] : Cl) ∈ sucK k n (prazo k n f) f ↔ ¬ satisfazivel f := …
```

### `TGLExt.OPrecoDoReconhecimento` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPrecoDoReconhecimento.lean)

> # O preço do reconhecimento
>
> Leitura [ONTO]: o preço é o reconhecimento da identidade de β_TGL.
>
> Um **reconhecimento** é a distinção um/zero do posto do projetor nos Nomes: dada a fórmula, dizer se o posto
> é zero ou não.
>
> **O que está DERIVADO, sem hipótese.**
>
> 1. ★ `o_passo_reconhece`: paga a cauda (`2ⁿ·rᵏ < 1`), o feixe de `k` aplicações do passo chega a um se e só se
>    há Nome. O reconhecimento é realizado pelo passo `1 − β` em `k ≥ (n·ln 2 + ln(2/β))/β` aplicações
>    (`o_reconhecimento_no_relogio`). É aqui que betatgl entra como número.
> 2. ★ `a_busca_acha`: de quem reconhece (só nas fórmulas que são a fórmula dada com cláusulas de uma letra a
>    mais) sai o Nome por `n` reconhecimentos, um por letra, sem pedir que o Nome seja único.
>    `as_perguntas_da_busca`: são exatamente `n`.
> 3. ★ `o_nome_pelo_passo`: juntando os dois: para toda fórmula com Nome, a busca feita com o passo `1 − β`
>    entrega um Nome em `n` reconhecimentos de `k` aplicações cada.
>
> **Onde a derivação para.** Cada aplicação do passo é a soma sobre as `2ⁿ` palavras
> (`ORelogioDoPareamento.a_cota_em_aplicacoes_nao_e_cota_de_fita`). O custo de fita de UMA aplicação, para a
> fórmula sozinha, não foi derivado.
>
> **A hipótese que resta, e a sua medida exata.**
>
> 4. `o_reconhecedor_e_o_sentido`: quem reconhece toda fórmula é `decideSAT`; não há dois reconhecedores.
> 5. ★ `a_hipotese_na_fita_e_a_fronteira`: existir reconhecedor realizado por máquina de fita com relógio
>    polinomial é exatamente `AFronteira`. A hipótese «um reconhecimento tem preço fixo», posta na máquina de
>    fita sem ajuda, não é mais fraca que a fronteira.
>
> `AFronteira` segue [OPEN]. Contado em reconhecimentos (convenção do ato, `AOcupacaoEmRuntime.ConvencaoDoAto`),
> betatgl é o nome do preço; contado em aplicações do passo, betatgl é a taxa (item 1).

**theorem** `TGLExt.OPrecoDoReconhecimento.a_clausula_de_uma_letra` (proof elided · prova elidida)

```lean
theorem a_clausula_de_uma_letra (i : Fin n) (b : Bool) (x : Assignment n) :
    satisfeita ([⟨i, b⟩] : Clausula n) x = true ↔ x i = b := …
```

**def** `TGLExt.OPrecoDoReconhecimento.desce`

> A descida: em cada letra pergunta-se pela face afirmada e escreve-se a resposta.

```lean
def desce (R : CNF n → Bool) : List (Fin n) → CNF n → Assignment n → CNF n × Assignment n
  | [], ψ, w => (ψ, w)
  | i :: l, ψ, w =>
      desce R l ([⟨i, R ([⟨i, true⟩] :: ψ)⟩] :: ψ) (Function.update w i (R ([⟨i, true⟩] :: ψ)))
```

**def** `TGLExt.OPrecoDoReconhecimento.perguntas`

> O número de perguntas feitas na descida.

```lean
def perguntas (R : CNF n → Bool) : List (Fin n) → CNF n → ℕ
  | [], _ => 0
  | i :: l, ψ => 1 + perguntas R l ([⟨i, R ([⟨i, true⟩] :: ψ)⟩] :: ψ)
```

**theorem** `TGLExt.OPrecoDoReconhecimento.as_perguntas`

```lean
theorem as_perguntas (R : CNF n → Bool) : ∀ (l : List (Fin n)) (ψ : CNF n),
    perguntas R l ψ = l.length
  | [], _ => rfl
  | i :: l, ψ => by
    show 1 + perguntas R l _ = (i :: l).length
    rw [as_perguntas R l, List.length_cons]
    omega
```

**theorem** `TGLExt.OPrecoDoReconhecimento.a_descida` (proof elided · prova elidida)

```lean
theorem a_descida (R : CNF n → Bool) (Q : CNF n → Prop)
    (hQ : ∀ (ψ : CNF n) (C : Clausula n), Q ψ → Q (C :: ψ))
    (hR : ∀ ψ : CNF n, Q ψ → (R ψ = true ↔ SAT ψ)) :
    ∀ (l : List (Fin n)) (ψ : CNF n) (w : Assignment n) (D : Fin n → Prop), Q ψ → SAT ψ →
      (∀ x : Assignment n, (∀ C ∈ ψ, satisfeita C x = true) → ∀ j, D j → x j = w j) →
      SAT (desce R l ψ w).1 ∧ (∀ C ∈ ψ, C ∈ (desce R l ψ w).1) ∧
        (∀ x : Assignment n, (∀ C ∈ (desce R l ψ w).1, satisfeita C x = true) →
          ∀ j, (D j ∨ j ∈ l) → x j = (desce R l ψ w).2 j)
  | [], ψ, w, D, _, hs, hD =>
      ⟨hs, fun _ hC => hC, fun x hx j hj => by
        rcases hj with h | h
        · exact hD x hx j h
        · exact absurd h List.not_mem_nil⟩
  | i :: l, ψ, w, D, hq, hs, hD => by
      have hsat' : SAT ([⟨i, R ([⟨i, true⟩] :: ψ)⟩] :: ψ) := …
```

**def** `TGLExt.OPrecoDoReconhecimento.busca`

> A busca: a palavra escrita pela descida sobre todas as letras.

```lean
def busca (R : CNF n → Bool) (φ : CNF n) : Assignment n :=
  (desce R (List.finRange n) φ (fun _ => false)).2
```

**theorem** `TGLExt.OPrecoDoReconhecimento.a_busca_acha` (proof elided · prova elidida)

> ★ **A BUSCA ACHA.** De quem reconhece, nas fórmulas que são `φ` com cláusulas a mais, sai um Nome de `φ`,
> sem pedir que seja único.

```lean
theorem a_busca_acha (R : CNF n → Bool) (φ : CNF n)
    (hR : ∀ ψ : CNF n, φ <:+ ψ → (R ψ = true ↔ SAT ψ)) (hs : SAT φ) :
    custoCNF φ (busca R φ) = 0 := …
```

**theorem** `TGLExt.OPrecoDoReconhecimento.as_perguntas_da_busca` (proof elided · prova elidida)

> São exatamente `n` reconhecimentos.

```lean
theorem as_perguntas_da_busca (R : CNF n → Bool) (φ : CNF n) :
    perguntas R (List.finRange n) φ = n := …
```

**theorem** `TGLExt.OPrecoDoReconhecimento.o_passo_reconhece` (proof elided · prova elidida)

> ★ **O PASSO RECONHECE.** Paga a cauda, o feixe de `k` aplicações chega a um se e só se há Nome.

```lean
theorem o_passo_reconhece (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ)
    (hk : (2 : ℝ) ^ n * r ^ k < 1) (ψ : CNF n) :
    1 ≤ AMargemEOAcoplamento.feixe ψ r k ↔ SAT ψ := …
```

**theorem** `TGLExt.OPrecoDoReconhecimento.o_reconhecimento_no_relogio` (proof elided · prova elidida)

> O reconhecimento no relógio do pareamento: `k` linear em `n`, com a taxa `β`.

```lean
theorem o_reconhecimento_no_relogio (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ)
    (hk : ((n : ℝ) * Real.log 2 + Real.log (2 / β)) / β ≤ k) (ψ : CNF n) :
    1 ≤ AMargemEOAcoplamento.feixe ψ (1 - β) k ↔ SAT ψ := …
```

**def** `TGLExt.OPrecoDoReconhecimento.peloPasso`

> O reconhecedor realizado pelo passo.

```lean
noncomputable def peloPasso (r : ℝ) (k : ℕ) : CNF n → Bool :=
  fun ψ => decide (1 ≤ AMargemEOAcoplamento.feixe ψ r k)
```

**theorem** `TGLExt.OPrecoDoReconhecimento.o_nome_pelo_passo` (proof elided · prova elidida)

> ★ **O NOME PELO PASSO.** Para toda fórmula com Nome, a busca feita com o passo `1 − β` entrega um Nome em
> `n` reconhecimentos, cada um de `k` aplicações, `k` linear em `n`.

```lean
theorem o_nome_pelo_passo (φ : CNF n) (hs : SAT φ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ)
    (hk : ((n : ℝ) * Real.log 2 + Real.log (2 / β)) / β ≤ k) :
    custoCNF φ (busca (peloPasso (1 - β) k) φ) = 0 ∧
    perguntas (peloPasso (1 - β) k) (List.finRange n) φ = n := …
```

**theorem** `TGLExt.OPrecoDoReconhecimento.o_reconhecedor_e_o_sentido` (proof elided · prova elidida)

> Quem reconhece toda fórmula é o sentido; não há dois reconhecedores.

```lean
theorem o_reconhecedor_e_o_sentido (σ : List (List (ℕ × Bool)) → Bool) :
    (∀ f, σ f = true ↔ satisfazivel f) ↔ σ = decideSAT := …
```

**theorem** `TGLExt.OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **A HIPÓTESE NA FITA É A FRONTEIRA.** Existir reconhecedor realizado por máquina de fita com relógio
> polinomial é exatamente `AFronteira`.

```lean
theorem a_hipotese_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.OProjetorNosNomes` · v418 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OProjetorNosNomes.lean)

> # O projetor nos Nomes e o caso de posto um
>
> Leitura [ONTO]: é o projetor de posto 1; esse é o um absoluto, e o que se distingue é se ele é
> um ou zero, podendo ser o espectro dos dois.
>
> A decisão, na fita, é: o posto do projetor nos Nomes da fórmula é zero ou não.
>
> 1. `projetor φ`: a matriz diagonal que guarda as palavras de custo zero. ★ `o_projetor_e_idempotente`,
>    `o_traco_do_projetor`, `o_posto_do_projetor` (posto = número de Nomes), `ha_nome_sse_o_posto_nao_e_zero`.
> 2. ★ `o_passo_converge_ao_projetor`: o feixe de `k` passos fica entre o posto e o posto mais `2ⁿ·rᵏ`.
> 3. `o_posto_mais_a_derivada_cobrem_o_cubo`: `2ⁿ ≤ posto + derivada no zero`.
> 4. **Redução determinística ao posto ≤ 1.** `o_posto_se_reparte_pela_letra` (o posto é a soma dos postos das
>    duas faces da letra); `palavra w` (a fórmula que escreve `w`); ★ `a_palavra_inteira_tem_posto_um_ou_zero`
>    (escrita a palavra inteira, o posto é exatamente `1` ou `0`, e é `1` se e só se `w` é Nome);
>    ★ `o_posto_e_a_soma_das_folhas` (o caso geral é a soma de `2ⁿ` casos de posto ≤ 1).
> 5. **O caso de posto ≤ 1.** `no_posto_um_a_regra_impar_pede_a_ordem_exata`; ★ PAREDE
>    `no_posto_um_o_corte_espera_o_custo_maximo`: com posto ≤ 1 a regra pelas ordens não corta antes do maior
>    número de cláusulas violadas por uma palavra; ★ `na_palavra_escrita_o_corte_so_vem_em_m`: na fórmula que
>    escreve o seu Nome (posto um, `m = n` cláusulas) o corte pelas ordens só vem na ordem `m`.
>
> O que NÃO está aqui: redução do caso geral ao de posto ≤ 1 sem percorrer as folhas. A que existe na literatura
> é por sorteio (isolamento, [KNOWN] fora do kernel); determinística e polinomial não é conhecida.
> `AFronteira` segue [OPEN].

**def** `TGLExt.OProjetorNosNomes.projetor`

> O projetor nos Nomes.

```lean
noncomputable def projetor (φ : CNF n) : Matrix (Assignment n) (Assignment n) ℝ :=
  Matrix.diagonal fun x => if custoCNF φ x = 0 then 1 else 0
```

**theorem** `TGLExt.OProjetorNosNomes.o_projetor_e_idempotente` (proof elided · prova elidida)

> ★ O projetor é idempotente.

```lean
theorem o_projetor_e_idempotente (φ : CNF n) : projetor φ * projetor φ = projetor φ := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_traco_do_projetor` (proof elided · prova elidida)

```lean
theorem o_traco_do_projetor (φ : CNF n) : (projetor φ).trace = (nomes φ : ℝ) := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_posto_do_projetor` (proof elided · prova elidida)

> ★ O posto do projetor é o número de Nomes.

```lean
theorem o_posto_do_projetor (φ : CNF n) : (projetor φ).rank = nomes φ := …
```

**theorem** `TGLExt.OProjetorNosNomes.ha_nome_sse_o_posto_nao_e_zero` (proof elided · prova elidida)

> A decisão: há Nome se e só se o posto do projetor não é zero.

```lean
theorem ha_nome_sse_o_posto_nao_e_zero (φ : CNF n) : SAT φ ↔ 0 < (projetor φ).rank := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_passo_converge_ao_projetor` (proof elided · prova elidida)

> ★ **O PASSO CONVERGE AO PROJETOR.**

```lean
theorem o_passo_converge_ao_projetor (φ : CNF n) (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ) :
    (nomes φ : ℝ) ≤ AMargemEOAcoplamento.feixe φ r k ∧
    AMargemEOAcoplamento.feixe φ r k ≤ (nomes φ : ℝ) + (2 : ℝ) ^ n * r ^ k := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_posto_mais_a_derivada_cobrem_o_cubo` (proof elided · prova elidida)

> O posto e a derivada no zero cobrem o cubo.

```lean
theorem o_posto_mais_a_derivada_cobrem_o_cubo (φ : CNF n) : 2 ^ n ≤ nomes φ + total φ := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_posto_se_reparte_pela_letra` (proof elided · prova elidida)

> O posto é a soma dos postos das duas faces da letra.

```lean
theorem o_posto_se_reparte_pela_letra (φ : CNF n) (i : Fin n) :
    nomes ([⟨i, true⟩] :: φ) + nomes ([⟨i, false⟩] :: φ) = nomes φ := …
```

**def** `TGLExt.OProjetorNosNomes.palavra`

> A fórmula que escreve a palavra `w`: uma cláusula de uma letra por posto.

```lean
def palavra (w : Assignment n) : CNF n := (List.finRange n).map fun i => [⟨i, w i⟩]
```

**theorem** `TGLExt.OProjetorNosNomes.o_custo_da_palavra` (proof elided · prova elidida)

```lean
theorem o_custo_da_palavra (w x : Assignment n) : custoCNF (palavra w) x = 0 ↔ x = w := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_custo_soma` (proof elided · prova elidida)

```lean
theorem o_custo_soma (a b : CNF n) (x : Assignment n) :
    custoCNF (a ++ b) x = custoCNF a x + custoCNF b x := …
```

**theorem** `TGLExt.OProjetorNosNomes.a_palavra_inteira_tem_posto_um_ou_zero` (proof elided · prova elidida)

> ★ **ESCRITA A PALAVRA INTEIRA, O POSTO É UM OU ZERO.**

```lean
theorem a_palavra_inteira_tem_posto_um_ou_zero (φ : CNF n) (w : Assignment n) :
    nomes (palavra w ++ φ) = if custoCNF φ w = 0 then 1 else 0 := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_posto_e_a_soma_das_folhas` (proof elided · prova elidida)

> ★ **O CASO GERAL É A SOMA DAS FOLHAS DE POSTO ≤ 1.**

```lean
theorem o_posto_e_a_soma_das_folhas (φ : CNF n) :
    nomes φ = ∑ w : Assignment n, nomes (palavra w ++ φ) := …
```

**theorem** `TGLExt.OProjetorNosNomes.no_posto_um_a_regra_impar_pede_a_ordem_exata` (proof elided · prova elidida)

> Com posto ≤ 1, a regra só corta em ordem ímpar quando a ordem é exata.

```lean
theorem no_posto_um_a_regra_impar_pede_a_ordem_exata (φ : CNF n) (h1 : nomes φ ≤ 1) (J : ℕ)
    (ho : Odd J) (hp : 0 < parcial φ J) : ∀ x : Assignment n, custoCNF φ x ≤ J := …
```

**theorem** `TGLExt.OProjetorNosNomes.no_posto_um_o_corte_espera_o_custo_maximo` (proof elided · prova elidida)

> ★ **PAREDE.** Com posto ≤ 1 (Nome único ou nenhum) a regra pelas ordens não corta antes do maior número
> de cláusulas violadas por uma palavra.

```lean
theorem no_posto_um_o_corte_espera_o_custo_maximo (φ : CNF n) (h1 : nomes φ ≤ 1)
    (x : Assignment n) : custoCNF φ x ≤ corteDasOrdens φ := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_tamanho_da_palavra` (proof elided · prova elidida)

```lean
theorem o_tamanho_da_palavra (w : Assignment n) : (palavra w).length = n := …
```

**theorem** `TGLExt.OProjetorNosNomes.o_avesso_viola_tudo` (proof elided · prova elidida)

```lean
theorem o_avesso_viola_tudo (w : Assignment n) :
    custoCNF (palavra w) (fun j => !w j) = n := …
```

**theorem** `TGLExt.OProjetorNosNomes.a_palavra_escrita_tem_posto_um` (proof elided · prova elidida)

```lean
theorem a_palavra_escrita_tem_posto_um (w : Assignment n) : nomes (palavra w) = 1 := …
```

**theorem** `TGLExt.OProjetorNosNomes.na_palavra_escrita_o_corte_so_vem_em_m` (proof elided · prova elidida)

> ★ **PAREDE: NA FÓRMULA QUE ESCREVE O SEU NOME O CORTE PELAS ORDENS SÓ VEM EM `m`.**

```lean
theorem na_palavra_escrita_o_corte_so_vem_em_m (w : Assignment n) :
    (palavra w).length = n ∧ nomes (palavra w) = 1 ∧ corteDasOrdens (palavra w) = n := …
```

### `TGLExt.OPsibitDaOrbitaEmH4` · v418 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPsibitDaOrbitaEmH4.lean)

> # O psibit da órbita, em H4
>
> A ponte entre `TGLExt.Psibit` (o código `(peso, sign v₀, sign v₁)` da órbita do Um pela
> matriz-S, «bijeção de conjuntos, não isomorfismo de Hilbert») e `H4`.
>
> * `estado`: os dois sinais do código, como par de bits na convenção do código executável
>   (`[L<0]`, `[∂L>0]`); `ketDoCodigo c := ket (estado c)`.
> * `os_sinais_do_codigo`: fora dos eixos, os sinais `sL`, `sV`, `par` do par de bits são a
>   Palavra, o Verbo e o produto deles no código.
> * `★ a_orbita_visita_os_quatro_kets`: todo ket de `H4` é o ket do código de algum ângulo
>   (fora dos eixos).
> * `★ a_paridade_da_orbita_e_o_autovalor`: fora dos eixos, o ket do código de `θ` é
>   autovetor do operador `paridade` com autovalor `rhoParity θ` (a paridade da densidade,
>   `sign(v₀·v₁)`, que o colapso perde em `Psibit.the_collapse_loses_exactly_the_parity`).
> * `o_ket_esquece_o_peso`: o ket só guarda os dois sinais; o peso (a parte contínua do
>   código) fica fora de `H4`.
>
> O QUE ISTO É E O QUE NÃO É: é a parte DISCRETA do código (2 bits) posta como base ortonormal
> de um espaço de Hilbert, com a paridade como operador. NÃO é um isomorfismo de Hilbert
> entre a órbita (um círculo real) e `H4`: a órbita não é espaço vetorial e o peso não entra.
> A frase do cabeçalho de `Psibit.lean` continua valendo para a órbita inteira.
>
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**def** `TGLExt.OPsibitDaOrbitaEmH4.estado`

> Os dois sinais do código como par de bits: `[palavra < 0]`, `[verbo > 0]`.

```lean
def estado (c : Code) : Bool × Bool := (decide (c.word = -1), decide (c.verb = 1))
```

**def** `TGLExt.OPsibitDaOrbitaEmH4.ketDoCodigo`

> O ket do código.

```lean
noncomputable def ketDoCodigo (c : Code) : H4 := ket (estado c)
```

**theorem** `TGLExt.OPsibitDaOrbitaEmH4.os_sinais_aux` (proof elided · prova elidida)

```lean
theorem os_sinais_aux : ∀ a b : SignType, a ≠ 0 → b ≠ 0 →
    ((a : ℤ) = sL (decide (a = -1), decide (b = 1)))
    ∧ ((b : ℤ) = sV (decide (a = -1), decide (b = 1)))
    ∧ (((a * b : SignType) : ℤ) = par (decide (a = -1), decide (b = 1))) := …
```

**theorem** `TGLExt.OPsibitDaOrbitaEmH4.os_sinais_do_codigo` (proof elided · prova elidida)

> Fora dos eixos, os sinais do par de bits são a Palavra, o Verbo e o produto.

```lean
theorem os_sinais_do_codigo (c : Code) (hw : c.word ≠ 0) (hv : c.verb ≠ 0) :
    ((c.word : ℤ) = sL (estado c)) ∧ ((c.verb : ℤ) = sV (estado c))
    ∧ (((c.word * c.verb : SignType) : ℤ) = par (estado c)) := …
```

**theorem** `TGLExt.OPsibitDaOrbitaEmH4.a_orbita_visita_os_quatro_kets` (proof elided · prova elidida)

> ★ A órbita visita os quatro kets.

```lean
theorem a_orbita_visita_os_quatro_kets (p : Bool × Bool) :
    ∃ θ : ℝ, (codeAmp θ).word ≠ 0 ∧ (codeAmp θ).verb ≠ 0 ∧ ketDoCodigo (codeAmp θ) = ket p := …
```

**theorem** `TGLExt.OPsibitDaOrbitaEmH4.cast_sign_int` (proof elided · prova elidida)

```lean
theorem cast_sign_int (s : SignType) : ((s : ℤ) : ℂ) = (s : ℂ) := …
```

**theorem** `TGLExt.OPsibitDaOrbitaEmH4.a_paridade_da_orbita_e_o_autovalor` (proof elided · prova elidida)

> ★ Fora dos eixos, o ket do código é autovetor da paridade com autovalor `rhoParity θ`.

```lean
theorem a_paridade_da_orbita_e_o_autovalor (θ : ℝ)
    (hw : (codeAmp θ).word ≠ 0) (hv : (codeAmp θ).verb ≠ 0) :
    paridade (ketDoCodigo (codeAmp θ)) = ((rhoParity θ : SignType) : ℂ) • ketDoCodigo (codeAmp θ) := …
```

**theorem** `TGLExt.OPsibitDaOrbitaEmH4.o_ket_esquece_o_peso` (proof elided · prova elidida)

> O ket só guarda os dois sinais: códigos de pesos diferentes com os mesmos sinais têm o
>     mesmo ket.

```lean
theorem o_ket_esquece_o_peso (c d : Code) (hw : c.word = d.word) (hv : c.verb = d.verb) :
    ketDoCodigo c = ketDoCodigo d := …
```

### `TGLExt.OPsibitEmH4` · v418 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPsibitEmH4.lean)

> # O psibit em H4
>
> O artigo define `PsiBit(L) = (sign L, sign ∂L)` e diz «4 estados ortonormais, 2 bits». Aqui
> isso fica em tipo: `H4` é o espaço de Hilbert complexo sobre o par de bits, de dimensão 4, e
> os quatro pares são uma família ortonormal.
>
> * `dim_H4`: `Module.finrank ℂ H4 = 4`.
> * `★ os_quatro_estados_sao_ortonormais`: `Orthonormal ℂ ket`.
> * `o_produto_dos_estados`: `⟪ket p, ket q⟫ = if p = q then 1 else 0`.
> * `o_psibit_nao_confunde`: `ket` é injetora.
>
> O que NÃO está aqui: a dinâmica (quem calcula os dois sinais), a base de Bell, o acoplamento
> `betatgl`, nem ligação com os 4 estados do `interleaved_reader`. É a identificação dos 2 bits
> com uma base ortonormal, e só. Sem sorry, sem axiom.

**abbrev** `TGLExt.OPsibitEmH4.H4`

> O espaço do par de bits.

```lean
abbrev H4 : Type := EuclideanSpace ℂ (Bool × Bool)
```

**def** `TGLExt.OPsibitEmH4.ket`

> O estado do par `(sign L, sign ∂L)`.

```lean
noncomputable def ket (p : Bool × Bool) : H4 := EuclideanSpace.single p (1 : ℂ)
```

**theorem** `TGLExt.OPsibitEmH4.dim_H4` (proof elided · prova elidida)

```lean
theorem dim_H4 : Module.finrank ℂ H4 = 4 := …
```

**theorem** `TGLExt.OPsibitEmH4.os_quatro_estados_sao_ortonormais` (proof elided · prova elidida)

> ★ Os quatro estados são ortonormais.

```lean
theorem os_quatro_estados_sao_ortonormais : Orthonormal ℂ ket := …
```

**theorem** `TGLExt.OPsibitEmH4.o_produto_dos_estados` (proof elided · prova elidida)

```lean
theorem o_produto_dos_estados (p q : Bool × Bool) :
    ⟪ket p, ket q⟫_ℂ = if p = q then (1 : ℂ) else 0 := …
```

**theorem** `TGLExt.OPsibitEmH4.o_psibit_nao_confunde` (proof elided · prova elidida)

```lean
theorem o_psibit_nao_confunde : Function.Injective ket := …
```

### `TGLExt.ORadonNikodymLinearNoVetor` · v418 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ORadonNikodymLinearNoVetor.lean)

> # O Radon–Nikodym linear no vetor
>
> Décima segunda pedra da rota de Rieffel e van Daele. É o lema de Radon–Nikodym linear de
> Sakai, em forma de vetor, provado sem compacidade fraca:
>
> seja `M` uma álgebra de von Neumann, `Ω` cíclico para o comutante `M′`, e `a′ ∈ M′` com
> `0 ≤ a′ ≤ 1`. Então a projeção real de `a′ Ω` sobre o subespaço real do par,
> `Kpar M Ω = fecho de { x Ω | x ∈ M, x* = x }`, é `h Ω` para uma contração positiva `h ∈ M`.
>
> * `psi_nonneg`, `psi_le`: para `y ≥ 0` que comuta com `a′`, `0 ≤ Re ⟨a′ Ω, y Ω⟩ ≤ Re ⟨Ω, y Ω⟩`;
> * `corte η t = t₊ / (t₊ + η)`: a função contínua que faz o papel da projeção espectral da
>   parte positiva;
> * `dominio`: para todo `x ∈ M` auto-adjunto e `ε > 0`, `k = corte(x)` está em `M`, é
>   contração positiva e `Re ⟨a′ Ω, x Ω⟩ ≤ Re ⟨k Ω, x Ω⟩ + ε`;
> * `★ o_radon_nikodym_linear_no_vetor`.
>
> O que isto NÃO é: não é ainda `J M J ⊆ M′`, nem constrói `Δ^{it}`. Não conta passos de
> máquina; `AFronteira` segue aberta.

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.psi_nonneg` (proof elided · prova elidida)

> Positivo que comuta com positivo: `0 ≤ Re ⟨a Ω, y Ω⟩`.

```lean
theorem psi_nonneg (a y : H →L[ℂ] H) (ha : 0 ≤ a) (hy : 0 ≤ y) (hc : Commute a y) (Ω : H) :
    0 ≤ (inner ℂ (a Ω) (y Ω)).re := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.psi_le` (proof elided · prova elidida)

> Com `a ≤ 1`: `Re ⟨a Ω, y Ω⟩ ≤ Re ⟨Ω, y Ω⟩`.

```lean
theorem psi_le (a y : H →L[ℂ] H) (ha1 : a ≤ 1) (hy : 0 ≤ y) (hc : Commute a y) (Ω : H) :
    (inner ℂ (a Ω) (y Ω)).re ≤ (inner ℂ Ω (y Ω)).re := …
```

**def** `TGLExt.ORadonNikodymLinearNoVetor.corte`

> A função de corte: `t₊ / (t₊ + η)`.

```lean
def corte (η t : ℝ) : ℝ := max t 0 / (max t 0 + η)
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.corte_den` (proof elided · prova elidida)

```lean
theorem corte_den (η : ℝ) (hη : 0 < η) (t : ℝ) : 0 < max t 0 + η := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.corte_nonneg` (proof elided · prova elidida)

```lean
theorem corte_nonneg (η : ℝ) (hη : 0 < η) (t : ℝ) : 0 ≤ corte η t := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.corte_le_one` (proof elided · prova elidida)

```lean
theorem corte_le_one (η : ℝ) (hη : 0 < η) (t : ℝ) : corte η t ≤ 1 := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.corte_mul` (proof elided · prova elidida)

```lean
theorem corte_mul (η : ℝ) (hη : 0 < η) (t : ℝ) : corte η t * (max t 0 + η) = max t 0 := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.corte_mul_nonneg` (proof elided · prova elidida)

```lean
theorem corte_mul_nonneg (η : ℝ) (hη : 0 < η) (t : ℝ) : 0 ≤ corte η t * t := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.resto_le` (proof elided · prova elidida)

```lean
theorem resto_le (η : ℝ) (hη : 0 < η) (t : ℝ) : t - corte η t * t ≤ η := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.corte_cont` (proof elided · prova elidida)

```lean
theorem corte_cont (η : ℝ) (hη : 0 < η) : Continuous (corte η) := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.dominio` (proof elided · prova elidida)

> O domínio: sobre cada auto-adjunto `x ∈ M`, `a′ Ω` é dominado pelo intervalo.

```lean
theorem dominio (M : VonNeumannAlgebra H) (Ω : H) (a : H →L[ℂ] H) (ha : a ∈ M.commutant)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (x : H →L[ℂ] H) (hx : x ∈ M) (hsx : star x = x)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ w ∈ intervalo M Ω, (inner ℂ (a Ω) (x Ω)).re ≤ (inner ℂ w (x Ω)).re + ε := …
```

**theorem** `TGLExt.ORadonNikodymLinearNoVetor.o_radon_nikodym_linear_no_vetor` (proof elided · prova elidida)

> ★ Radon–Nikodym linear de Sakai, em forma de vetor: a projeção real de `a′ Ω` é `h Ω`
> com `h ∈ M` contração positiva.

```lean
theorem o_radon_nikodym_linear_no_vetor (M : VonNeumannAlgebra H) (Ω : H)
    (hd : DenseRange (noVetor (comut M) Ω)) (a : H →L[ℂ] H) (ha : a ∈ M.commutant)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    ∃ h ∈ M, star h = h ∧ (∀ y, 0 ≤ (inner ℂ (h y) y).re) ∧ (∀ y, ‖h y‖ ≤ ‖y‖) ∧
      h Ω = (Kpar M.toStarSubalgebra Ω).starProjection (a Ω) := …
```

### `TGLExt.ORelogioDoPareamento` · v418 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ORelogioDoPareamento.lean)

> # O relógio do pareamento e a regra de parada
>
> Leitura [ONTO]: a cota do relógio da esperança condicional que é o superoperador de NOME é o
> tempo que o outro lado após o salto demora para que o pareamento esteja completo de modo que satisfaça a condição
> de 1=1=v e a leitura do ponto de contradição em 1=0=f; e a regra: enquanto houver 1 absoluto a leitura continua,
> quando a leitura do absoluto é satisfeita e o que resta é apenas o ponto de contradição = TETELESTAI, corte.
>
> O que está provado aqui.
>
> **No relógio do passo `1 − β`** (o feixe `∑ₓ (1−β)^(k·custo)` e a sua razão de um passo ao seguinte):
>
> 1. `o_prazo_linear`: `k ≥ (n·ln 2 + ln(2/β))/β` aplicações pagam a cauda.
> 2. ★ `o_relogio_do_pareamento`: com esse `k`, para TODA fórmula de `n` letras, quem lê a razão com erro menor
>    que `β/4` decide: V se e só se a leitura passa de `1 − 3β/4`.
> 3. `o_corte_antecipado_e_fiel`: em qualquer momento, razão acima de `1 − β` só acontece onde há Nome.
> 4. `corte`: a regra de parada tipada: o primeiro `k ≤ K` em que a razão passa de `1 − β`; se não há, `K`.
> 5. `o_corte_cabe_no_prazo`, `antes_do_corte_a_leitura_continua`, ★ `tetelestai_no_corte`: a regra para até `K`,
>    antes dela nada foi afirmado, e a resposta no corte é a certa para toda fórmula (pago o prazo em `K`).
> 6. `na_formula_vazia_o_corte_e_imediato`: o corte pode vir antes do prazo.
>
> **Na fita, letra a letra** (a regra do ponto de contradição):
>
> 7. `corteNaFita`: o primeiro `d ≤ n` em que toda palavra lida está morta; se não há, `n`.
> 8. `o_corte_na_fita_cabe_em_n`, ★ `tetelestai_na_fita`: para em no máximo `n` leituras de letra e responde certo:
>    há Nome se e só se no corte não se está no ponto de contradição.
>
> **Paredes.**
>
> 9. ★ `a_cota_em_aplicacoes_nao_e_cota_de_fita`: cada aplicação é soma sobre `2ⁿ` palavras; e a mesma leitura
>    tem dois relógios (`o_custo_nao_sai_do_espectro`).
> 10. ★ `o_corte_na_fita_nao_e_barato`: no `igual t` o corte só chega em `2t` e a camada `t` tem `2ᵗ` restos vivos.
> 11. ★ `o_pareamento_local_nao_decide`: duas fórmulas com os mesmos tamanhos de cláusula e, letra a letra, o mesmo
>     número de afirmações e de negações, uma com Nome e a outra sem.
>
> O que NÃO está aqui: máquina que produza a razão, ou o bit do corte, a partir da fórmula com relógio de fita
> polinomial. `AFronteira` segue [OPEN]. Parente no kernel: `TetelestaiStop.stop_decides` (parada em tempo fixo
> `n·ln 2 + ln((1−β)/β) + δ`); a regra daqui é adaptativa.

**theorem** `TGLExt.ORelogioDoPareamento.o_prazo_linear` (proof elided · prova elidida)

> Um número linear de aplicações paga a cauda.

```lean
theorem o_prazo_linear (n : ℕ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ)
    (hk : ((n : ℝ) * Real.log 2 + Real.log (2 / β)) / β ≤ k) :
    (2 : ℝ) ^ n * (1 - β) ^ k ≤ β / 2 := …
```

**theorem** `TGLExt.ORelogioDoPareamento.o_relogio_do_pareamento` (proof elided · prova elidida)

> ★ **O RELÓGIO DO PAREAMENTO.** Com `k ≥ (n·ln 2 + ln(2/β))/β` aplicações do passo `1 − β`, para toda fórmula
> de `n` letras, a leitura da razão com erro menor que `β/4` decide V ou F.

```lean
theorem o_relogio_do_pareamento (n : ℕ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ)
    (hk : ((n : ℝ) * Real.log 2 + Real.log (2 / β)) / β ≤ k) (φ : CNF n) (z : ℝ)
    (h : |z - razao φ (1 - β) k| < β / 4) :
    SAT φ ↔ 1 - 3 * β / 4 < z := …
```

**theorem** `TGLExt.ORelogioDoPareamento.o_corte_antecipado_e_fiel` (proof elided · prova elidida)

> Em qualquer momento, a razão acima de `1 − β` só acontece onde há Nome.

```lean
theorem o_corte_antecipado_e_fiel (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ)
    (h : 1 - β < razao φ (1 - β) k) : SAT φ := …
```

**theorem** `TGLExt.ORelogioDoPareamento.no_prazo_a_razao_decide` (proof elided · prova elidida)

> Paga a cauda, a razão exata decide.

```lean
theorem no_prazo_a_razao_decide (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (k : ℕ)
    (cauda : (2 : ℝ) ^ n * (1 - β) ^ k ≤ β / 2) :
    SAT φ ↔ 1 - β < razao φ (1 - β) k := …
```

**def** `TGLExt.ORelogioDoPareamento.corte`

> **A REGRA DE PARADA.** O primeiro momento `k ≤ K` em que a razão passa de `1 − β`; se não há, `K`.

```lean
noncomputable def corte (φ : CNF n) (β : ℝ) (K : ℕ) : ℕ :=
  if h : ∃ k, k ≤ K ∧ 1 - β < razao φ (1 - β) k then Nat.find h else K
```

**theorem** `TGLExt.ORelogioDoPareamento.o_corte_cabe_no_prazo` (proof elided · prova elidida)

> A regra para: o corte não passa de `K`.

```lean
theorem o_corte_cabe_no_prazo (φ : CNF n) (β : ℝ) (K : ℕ) : corte φ β K ≤ K := …
```

**theorem** `TGLExt.ORelogioDoPareamento.antes_do_corte_a_leitura_continua` (proof elided · prova elidida)

> Antes do corte a leitura continua: a razão ainda não passou de `1 − β`.

```lean
theorem antes_do_corte_a_leitura_continua (φ : CNF n) (β : ℝ) (K k : ℕ) (hk : k < corte φ β K) :
    razao φ (1 - β) k ≤ 1 - β := …
```

**theorem** `TGLExt.ORelogioDoPareamento.tetelestai_no_corte` (proof elided · prova elidida)

> ★ **TETELESTAI NO CORTE.** Pago o prazo em `K`, a resposta lida no momento do corte é a certa para toda
> fórmula: há Nome se e só se a razão no corte passa de `1 − β`.

```lean
theorem tetelestai_no_corte (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (K : ℕ)
    (cauda : (2 : ℝ) ^ n * (1 - β) ^ K ≤ β / 2) :
    SAT φ ↔ 1 - β < razao φ (1 - β) (corte φ β K) := …
```

**theorem** `TGLExt.ORelogioDoPareamento.o_corte_no_prazo_linear` (proof elided · prova elidida)

> O relógio e a regra juntos: com `K` linear em `n`, o corte vem até `K` e responde certo.

```lean
theorem o_corte_no_prazo_linear (n : ℕ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (K : ℕ)
    (hK : ((n : ℝ) * Real.log 2 + Real.log (2 / β)) / β ≤ K) (φ : CNF n) :
    corte φ β K ≤ K ∧ (SAT φ ↔ 1 - β < razao φ (1 - β) (corte φ β K)) := …
```

**theorem** `TGLExt.ORelogioDoPareamento.na_formula_vazia_o_corte_e_imediato` (proof elided · prova elidida)

> O corte pode vir antes do prazo: na fórmula vazia ele é imediato.

```lean
theorem na_formula_vazia_o_corte_e_imediato (n : ℕ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) (K : ℕ) :
    corte ([] : CNF n) β K = 0 := …
```

**theorem** `TGLExt.ORelogioDoPareamento.a_cota_em_aplicacoes_nao_e_cota_de_fita` (proof elided · prova elidida)

> ★ **PAREDE.** Cada aplicação do passo é a soma sobre as `2ⁿ` palavras; e a mesma leitura tem dois
> relógios: a cota em aplicações não é cota em passos de fita.

```lean
theorem a_cota_em_aplicacoes_nao_e_cota_de_fita (n : ℕ) :
    (∀ (φ : CNF n) (r : ℝ) (k : ℕ),
        feixe φ r k = ∑ x : Fin n → Bool, r ^ (k * custoCNF φ x)) ∧
    Fintype.card (Fin n → Bool) = 2 ^ n ∧
    ((∀ x : ℕ, ALigacaoComORelogio.atoUnico.e x = ALigacaoComORelogio.contagem.e x) ∧
      (∀ x : ℕ, ALigacaoComORelogio.atoUnico.p (ALigacaoComORelogio.atoUnico.p^[1] x) =
        ALigacaoComORelogio.atoUnico.p^[1] x) ∧
      (∀ k m : ℕ, ALigacaoComORelogio.contagem.p (ALigacaoComORelogio.contagem.p^[m] k) =
        ALigacaoComORelogio.contagem.p^[m] k → k ≤ m)) := …
```

**def** `TGLExt.ORelogioDoPareamento.semPar`

> A fórmula sem Nome do pareamento local.

```lean
def semPar : CNF 2 :=
  [[⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩], [⟨0, true⟩, ⟨1, false⟩], [⟨0, false⟩, ⟨1, true⟩]]
```

**def** `TGLExt.ORelogioDoPareamento.comPar`

> A fórmula com Nome, com as mesmas contagens locais.

```lean
def comPar : CNF 2 :=
  [[⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩], [⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩]]
```

**theorem** `TGLExt.ORelogioDoPareamento.sem_par_nao_tem_nome` (proof elided · prova elidida)

```lean
theorem sem_par_nao_tem_nome : ¬ SAT semPar := …
```

**theorem** `TGLExt.ORelogioDoPareamento.com_par_tem_nome` (proof elided · prova elidida)

```lean
theorem com_par_tem_nome : SAT comPar := …
```

**theorem** `TGLExt.ORelogioDoPareamento.o_pareamento_local_nao_decide` (proof elided · prova elidida)

> ★ **PAREDE: O PAREAMENTO LOCAL NÃO DECIDE.** Os mesmos tamanhos de cláusula e, letra a letra e face a face,
> o mesmo número de ocorrências; uma tem Nome e a outra não.

```lean
theorem o_pareamento_local_nao_decide :
    semPar.map List.length = comPar.map List.length ∧
    (∀ (i : Fin 2) (b : Bool),
      (semPar.flatten.countP fun l => l.var == i && l.pos == b) =
        (comPar.flatten.countP fun l => l.var == i && l.pos == b)) ∧
    SAT comPar ∧ ¬ SAT semPar := …
```

**def** `TGLExt.ORelogioDoPareamento.corteNaFita`

> **A REGRA DE PARADA NA FITA.** O primeiro `d ≤ n` em que toda palavra lida está morta; se não há, `n`.

```lean
noncomputable def corteNaFita (f : Fm) (n : ℕ) : ℕ :=
  if h : ∃ d, d ≤ n ∧ PontoDeContradicao f d then Nat.find h else n
```

**theorem** `TGLExt.ORelogioDoPareamento.o_corte_na_fita_cabe_em_n` (proof elided · prova elidida)

```lean
theorem o_corte_na_fita_cabe_em_n (f : Fm) (n : ℕ) : corteNaFita f n ≤ n := …
```

**theorem** `TGLExt.ORelogioDoPareamento.antes_do_corte_ha_palavra_viva` (proof elided · prova elidida)

> Antes do corte há sempre palavra viva: a leitura continua.

```lean
theorem antes_do_corte_ha_palavra_viva (f : Fm) (n d : ℕ) (hd : d < corteNaFita f n) :
    ¬ PontoDeContradicao f d := …
```

**theorem** `TGLExt.ORelogioDoPareamento.tetelestai_na_fita` (proof elided · prova elidida)

> ★ **TETELESTAI NA FITA.** A regra para em no máximo `n` leituras de letra e responde certo para toda
> fórmula de `n` letras: há Nome se e só se no corte não se está no ponto de contradição.

```lean
theorem tetelestai_na_fita (f : Fm) (n : ℕ) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    satisfazivel f ↔ ¬ PontoDeContradicao f (corteNaFita f n) := …
```

**theorem** `TGLExt.ORelogioDoPareamento.o_corte_na_fita_nao_e_barato` (proof elided · prova elidida)

> ★ **PAREDE.** No `igual t` o corte só chega no fim (`2t` letras) e a camada `t` guarda `2ᵗ` restos
> vivos: o número de leituras de letra é linear, o que se carrega entre elas não é.

```lean
theorem o_corte_na_fita_nao_e_barato (t : ℕ) :
    corteNaFita (igual t) (2 * t) = 2 * t ∧ 2 ^ t ≤ (camada (igual t) t).length := …
```

### `TGLExt.OResiduoEORelogio` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OResiduoEORelogio.lean)

> # O resíduo é o relógio
>
> Leitura [ONTO]: O que resta agora é tão somente o relógio. A instância
> é o traço, a linha é a fita, o código é a máquina e a expressão é a luz; o resíduo é o
> relógio.
>
> Este módulo tipa a frase para a regra de Boole com poda, sobre toda fórmula.
>
> * `podada n f`: a regra de Boole executada com poda. Devolve o sentido, o número de passos
>   (nós visitados: o relógio) e o número de falsos apagados (o resíduo). Para no primeiro
>   Nome; apaga o ramo assim que nele aparece a cláusula vazia.
> * `a_regra_podada_le_o_sentido`: numa fórmula sobre as `n` primeiras variáveis, o sentido
>   devolvido é `decideSAT f`.
> * `★ o_residuo_e_o_relogio`: para TODA fórmula e todo `n`,
>   `resíduo ≤ relógio ≤ 2·resíduo + n + 1`. O relógio da regra é o resíduo, a menos do fator
>   dois e de uma descida de `n + 1` passos.
> * `cota_do_residuo_e_cota_do_relogio`: toda cota `B` para o resíduo dá a cota `2·B + n + 1`
>   para o relógio, e toda cota para o relógio é cota para o resíduo.
>
> O que NÃO está aqui: cota polinomial para o resíduo. O teorema transfere a pergunta, inteira,
> do relógio para o resíduo: a regra tem relógio polinomial se e somente se apaga um número
> polinomial de falsos, e isso não está provado nem refutado aqui. `podada` é um procedimento
> contado em nós, não uma `Turing.FinTM2`; a sua execução em fita com custo polinomial por nó
> não está tipada. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OResiduoEORelogio.temVazia`

> A fórmula já traz a cláusula vazia: o falso está à vista.

```lean
def temVazia (f : List (List (ℕ × Bool))) : Bool := decide (([] : List (ℕ × Bool)) ∈ f)
```

**theorem** `TGLExt.OResiduoEORelogio.vazia_nao_tem_nome` (proof elided · prova elidida)

```lean
theorem vazia_nao_tem_nome (f : List (List (ℕ × Bool))) (h : temVazia f = true) :
    ¬ satisfazivel f := …
```

**def** `TGLExt.OResiduoEORelogio.podada`

> A regra de Boole com poda: (sentido, passos, falsos apagados).

```lean
def podada : ℕ → List (List (ℕ × Bool)) → Bool × ℕ × ℕ
  | 0, f => bif verificaNaFita f [] then (true, 1, 0) else (false, 1, 1)
  | n + 1, f =>
      bif temVazia f then (false, 1, 1)
      else bif (podada n (fixa true f)).1 then
        (true, (podada n (fixa true f)).2.1 + 1, (podada n (fixa true f)).2.2)
      else
        ((podada n (fixa false f)).1,
          (podada n (fixa true f)).2.1 + (podada n (fixa false f)).2.1 + 1,
          (podada n (fixa true f)).2.2 + (podada n (fixa false f)).2.2)
```

**theorem** `TGLExt.OResiduoEORelogio.a_regra_podada_le_o_sentido` (proof elided · prova elidida)

> A regra podada lê o sentido.

```lean
theorem a_regra_podada_le_o_sentido :
    ∀ (n : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < n) →
      (podada n f).1 = decideSAT f
  | 0, f, hlim => by
      have h := …
```

**theorem** `TGLExt.OResiduoEORelogio.invariante` (proof elided · prova elidida)

> O invariante: falso apagado é passo; se o veredito é falso, os passos são menos que duas
> vezes os falsos; em geral somam-se no máximo `n + 1` passos de descida.

```lean
theorem invariante :
    ∀ (n : ℕ) (f : List (List (ℕ × Bool))),
      ((podada n f).1 = false → (podada n f).2.1 + 1 ≤ 2 * (podada n f).2.2) ∧
      (podada n f).2.1 ≤ 2 * (podada n f).2.2 + n + 1 ∧
      (podada n f).2.2 ≤ (podada n f).2.1
  | 0, f => by
      rw [podada]
      cases verificaNaFita f [] <;> simp
  | n + 1, f => by
      have a := …
```

**theorem** `TGLExt.OResiduoEORelogio.o_residuo_e_o_relogio` (proof elided · prova elidida)

> ★ O resíduo é o relógio: para toda fórmula,
> `falsos ≤ passos ≤ 2·falsos + n + 1`.

```lean
theorem o_residuo_e_o_relogio (n : ℕ) (f : List (List (ℕ × Bool))) :
    (podada n f).2.2 ≤ (podada n f).2.1 ∧
      (podada n f).2.1 ≤ 2 * (podada n f).2.2 + n + 1 := …
```

**theorem** `TGLExt.OResiduoEORelogio.cota_do_residuo_e_cota_do_relogio` (proof elided · prova elidida)

> Cota do resíduo é cota do relógio, e vice-versa.

```lean
theorem cota_do_residuo_e_cota_do_relogio (n : ℕ) (f : List (List (ℕ × Bool))) (B : ℕ) :
    ((podada n f).2.2 ≤ B → (podada n f).2.1 ≤ 2 * B + n + 1) ∧
      ((podada n f).2.1 ≤ B → (podada n f).2.2 ≤ B) := …
```

