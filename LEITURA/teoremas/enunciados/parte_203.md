<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 203 of 224 · parte 203 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_202.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_204.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OCriterioDoSinal` · v421 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCriterioDoSinal.lean)

> # O critério dos lados dois a dois
>
> Trocar o sinal das letras marcadas por `r` faz de um lado positivo exatamente um lado que `r` não
> cumpre. Assim, haver no máximo um positivo depois da renomeação equivale a `r` cumprir um lado de
> cada dupla. A leitura complementar fornece a invariância da satisfação pela renomeação.
>
> Prova-se `o_criterio_dos_dois_a_dois` (`r` é Nome dos lados dois a dois se e só se a fórmula
> com os sinais trocados por `r` é de Horn), `renomear_nao_muda_o_sentido`,
> `os_tres_cabem_no_horn_renomeavel` (Horn, o Horn dual e as fórmulas de até dois lados com Nome
> são Horn renomeáveis) e `o_horn_renomeavel_tem_tres_lados` (há fórmula Horn renomeável de três
> lados fora de Horn, do Horn dual, das setas e do pombo canônico). [KNOWN: Lewis, 1978.] São
> fatos da função: não constroem máquina de fita.

**def** `TGLExt.OCriterioDoSinal.renomeiaLado`

> O lado depois de trocar o sinal das letras marcadas por `r`.

```lean
private def renomeiaLado (r : ℕ → Bool) (p : ℕ × Bool) : ℕ × Bool :=
  (p.1, Bool.xor p.2 (r p.1))
```

**def** `TGLExt.OCriterioDoSinal.falhos`

> Os lados que `r` não cumpre, com repetições.

```lean
private def falhos (r : ℕ → Bool) (C : List (ℕ × Bool)) : List (ℕ × Bool) :=
  C.filter (fun p => decide (r p.1 ≠ p.2))
```

**def** `TGLExt.OCriterioDoSinal.complemento`

> A leitura complementar nas letras marcadas por `r`.

```lean
private def complemento (r : ℕ → Bool) (x : ℕ → Bool) : ℕ → Bool :=
  fun i => Bool.xor (x i) (r i)
```

**theorem** `TGLExt.OCriterioDoSinal.positivos_renomeados_length` (proof elided · prova elidida)

> Os positivos depois da renomeação são exatamente os lados não cumpridos, em número.

```lean
private theorem positivos_renomeados_length (r : ℕ → Bool) (C : List (ℕ × Bool)) :
    (positivos (C.map (renomeiaLado r))).length = (falhos r C).length := …
```

**theorem** `TGLExt.OCriterioDoSinal.falhos_vazios_iff` (proof elided · prova elidida)

> Uma cláusula não tem lados não cumpridos exatamente quando `r` cumpre todos os seus lados.

```lean
private theorem falhos_vazios_iff (r : ℕ → Bool) (C : List (ℕ × Bool)) :
    falhos r C = [] ↔ ∀ p ∈ C, r p.1 = p.2 := …
```

**theorem** `TGLExt.OCriterioDoSinal.criterio_clausula` (proof elided · prova elidida)

> Em cada cláusula, cumprir todas as duplas equivale a ter no máximo um lado não cumprido.

```lean
private theorem criterio_clausula (r : ℕ → Bool) (C : List (ℕ × Bool)) :
    ENome (doisADoisDe C) r ↔ (falhos r C).length ≤ 1 := …
```

**theorem** `TGLExt.OCriterioDoSinal.o_criterio_dos_dois_a_dois` (proof elided · prova elidida)

> O critério dos lados dois a dois para uma fórmula inteira.

```lean
theorem o_criterio_dos_dois_a_dois : OCriterioDosDoisADois := …
```

**theorem** `TGLExt.OCriterioDoSinal.nome_renomeia_iff` (proof elided · prova elidida)

> Renomear uma cláusula e complementar a leitura preserva os lados cumpridos.

```lean
private theorem nome_renomeia_iff (r : ℕ → Bool) (f : FormulaCrua) (x : ℕ → Bool) :
    ENome (renomeia r f) x ↔ ENome f (complemento r x) := …
```

**theorem** `TGLExt.OCriterioDoSinal.complemento_complemento` (proof elided · prova elidida)

> Complementar duas vezes devolve a leitura original.

```lean
private theorem complemento_complemento (r : ℕ → Bool) (x : ℕ → Bool) :
    complemento r (complemento r x) = x := …
```

**theorem** `TGLExt.OCriterioDoSinal.renomear_nao_muda_o_sentido` (proof elided · prova elidida)

> Renomear não muda a satisfação.

```lean
theorem renomear_nao_muda_o_sentido : RenomearNaoMudaOSentido := …
```

**theorem** `TGLExt.OCriterioDoSinal.falhos_false` (proof elided · prova elidida)

> Com a marcação falsa, os lados não cumpridos são os positivos.

```lean
private theorem falhos_false (C : List (ℕ × Bool)) :
    falhos (fun _ => false) C = positivos C := …
```

**theorem** `TGLExt.OCriterioDoSinal.falhos_true` (proof elided · prova elidida)

> Com a marcação verdadeira, os lados não cumpridos são os negativos.

```lean
private theorem falhos_true (C : List (ℕ × Bool)) :
    falhos (fun _ => true) C = negativos C := …
```

**theorem** `TGLExt.OCriterioDoSinal.dupla_igual_de_curta` (proof elided · prova elidida)

> Uma dupla de uma cláusula com até dois lados é a cláusula inteira.

```lean
private theorem dupla_igual_de_curta {C D : List (ℕ × Bool)}
    (hC : C.length ≤ 2) (hD : D ∈ doisADoisDe C) : D = C := …
```

**theorem** `TGLExt.OCriterioDoSinal.os_tres_cabem_no_horn_renomeavel` (proof elided · prova elidida)

> Horn, Horn dual e as cláusulas de até dois lados com Nome são Horn renomeáveis.

```lean
theorem os_tres_cabem_no_horn_renomeavel : OsTresCabemNoHornRenomeavel := …
```

**theorem** `TGLExt.OCriterioDoSinal.o_horn_renomeavel_tem_tres_lados` (proof elided · prova elidida)

> A fórmula de duas cláusulas de três lados de sinais opostos é Horn renomeável, mas não é Horn,
> não é Horn dual, não tem largura dois e não é o pombo canônico.

```lean
theorem o_horn_renomeavel_tem_tres_lados : OHornRenomeavelTemTresLados := …
```

### `TGLExt.OCustoDaEliminacao` · v421 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCustoDaEliminacao.lean)

> # O custo da eliminação usada pelo produtor das flags
>
> Uma eliminação no máximo quadrica o número de cláusulas. Depois de `n` eliminações, a cota
> obtida é `m^(2^n)`. É uma cota superior desta implementação, não uma prova de que todo
> eliminar precise crescer assim nem uma prova de que não exista outra máquina polinomial.

**theorem** `IALD.LeitorDaFormula.eliminate_tamanho_quadratico` (proof elided · prova elidida)

> Uma etapa no máximo quadrica o número de cláusulas: cada ramo recebe no máximo as cláusulas
> de entrada, e a fusão multiplica os dois ramos.

```lean
theorem eliminate_tamanho_quadratico {n : ℕ} (f : CNF (n + 1)) :
    (eliminate f).length ≤ f.length ^ 2 := …
```

**def** `IALD.LeitorDaFormula.residuo`

> A fórmula residual depois de todas as eliminações.

```lean
def residuo : (n : ℕ) → CNF n → CNF 0
  | 0, f => f
  | n + 1, f => residuo n (eliminate f)
```

**theorem** `IALD.LeitorDaFormula.solve_le_o_residuo` (proof elided · prova elidida)

> O decisor termina lendo a fórmula residual.

```lean
theorem solve_le_o_residuo (n : ℕ) (f : CNF n) :
    solve n f = passes (residuo n f) Fin.elim0 := …
```

**theorem** `IALD.LeitorDaFormula.residuo_tamanho` (proof elided · prova elidida)

> A cota explícita do residual: `m^(2^n)` cláusulas depois de `n` eliminações.

```lean
theorem residuo_tamanho (n : ℕ) (f : CNF n) :
    (residuo n f).length ≤ f.length ^ (2 ^ n) := …
```

### `TGLExt.OCustoDaJanela` · v421 · 68 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCustoDaJanela.lean)

> # A tabela do decisor que pula na janela w: cota por cima e cota por baixo
>
> Numa fórmula de janela w, fixados o prefixo m da ordem lida e o corte j, as eliminações canônicas
> das j primeiras letras do prefixo, aplicadas à restrição do trecho [j, m) por uma palavra x, com x
> variando em todas as palavras, têm no máximo 2ʷ + 1 valores distintos. Daí, em todo prefixo da
> ordem lida, a tabela do decisor que pula tem no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros.
> Por baixo, para k > 0, a escada de janela k + 1 e tamanho 20k + 5 tem pelo menos 2ᵏ registros no
> prefixo k, e nenhum polinômio em (w + tamanho do DAG) limita a tabela na classe das janelas.
>
> * `eliminacao_em_dois`: se P não tem repetição, D é canônico e toda restrição completa canônica de
>   P em D é falso ou R, a eliminação canônica de P em D é falso ou R.
> * `borda_do_prefixo`: numa fórmula de janela w, as letras de um prefixo da ordem lida que partilham
>   cláusula com letras de fora do prefixo estão nas w últimas posições do prefixo.
> * ★ `fatia_na_janela`: a cota de 2ʷ + 1 valores distintos por fatia, acima.
> * ★ `tabela_na_janela_dois`: em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela
>   do decisor que pula tem no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros.
> * ★ `cota_polinomial_na_janela_dois`: para cada w fixo, na classe das fórmulas de janela w e em
>   todo prefixo da ordem lida, a tabela do decisor que pula tem no máximo 4·(2ʷ + 1)·L + (2ʷ + 1)
>   registros, sendo L o comprimento da codificação da fórmula; a cota é da tabela, não do tempo na
>   fita.
> * `folhas_na_eliminacao`: se P não tem repetição, D é canônico e nenhuma restrição completa
>   canônica de P em D é verdadeiro, toda restrição completa canônica que não é falso é um sub-DAG da
>   eliminação canônica de P em D.
> * `tabela_iteraPulando_exata`: a partir de um estado limpo em T, com T canônico e tabela sem
>   repetição, o comprimento da tabela depois de iteraPulando vs é o número de sub-DAGs distintos da
>   eliminação canônica de vs em T.
> * ★ `janela_escada`, `tamanho_escada`, `a_escada_guarda_dois_a_k`: a escada (lê x₀ … xₖ₋₁, lê
>   y₀ … yₖ₋₁, pede xᵢ = yᵢ) tem janela k + 1 e DAG de tamanho 20k + 5; para k > 0, a tabela do
>   decisor que pula no prefixo k da ordem lida tem pelo menos 2ᵏ registros.
> * ★ `nao_ha_cota_polinomial_na_largura`: nenhum polinômio em (w + tamanho do DAG) limita a tabela
>   do decisor que pula em toda fórmula de janela w e todo prefixo da ordem lida.
> * ★ `o_custo_da_janela_e_dois_a_w`: a cota por cima e a escada, juntas.
>
> As cotas são da tabela do decisor que pula, não do tempo na fita; `AFronteira` em toda fórmula
> segue [OPEN].

**theorem** `TGLExt.OCustoDaJanela.ouCanon_em_dois` (proof elided · prova elidida)

```lean
theorem ouCanon_em_dois (R a b : Dag n) (ha : a = .falso ∨ a = R) (hb : b = .falso ∨ b = R) :
    ouCanon a b = .falso ∨ ouCanon a b = R := …
```

**theorem** `TGLExt.OCustoDaJanela.restringe_eliminaCanon_ou` (proof elided · prova elidida)

> Restringir as letras de P depois de eliminar v é a disjunção canônica das duas restrições
> completas de v :: P.

```lean
theorem restringe_eliminaCanon_ou (u : Fin n → Bool) (v : Fin n) (P : List (Fin n)) (hvP : v ∉ P)
    (D : Dag n) (hc : canon D = D) :
    canon (restringeLista u P (eliminaCanon v D)) =
      ouCanon (canon (restringeLista (Function.update u v false) (v :: P) D))
        (canon (restringeLista (Function.update u v true) (v :: P) D)) := …
```

**theorem** `TGLExt.OCustoDaJanela.eliminacao_em_dois` (proof elided · prova elidida)

> Se P não tem repetição, D é canônico e toda restrição completa canônica de P em D é falso ou R,
> a eliminação canônica de P em D é falso ou R.

```lean
theorem eliminacao_em_dois (R : Dag n) : ∀ (P : List (Fin n)), P.Nodup → ∀ (D : Dag n),
    canon D = D →
    (∀ y : Fin n → Bool, canon (restringeLista y P D) = .falso ∨
      canon (restringeLista y P D) = R) →
    eliminaListaCanonica P D = .falso ∨ eliminaListaCanonica P D = R := …
```

**theorem** `TGLExt.OCustoDaJanela.restringeLista_append` (proof elided · prova elidida)

```lean
theorem restringeLista_append (z : Fin n → Bool) (L Q : List (Fin n)) (d : Dag n) :
    restringeLista z (L ++ Q) d = restringeLista z L (restringeLista z Q d) := …
```

**theorem** `TGLExt.OCustoDaJanela.restringeLista_congr_mem` (proof elided · prova elidida)

```lean
theorem restringeLista_congr_mem (x y : Fin n → Bool) (d : Dag n) (Q : List (Fin n))
    (h : ∀ v ∈ Q, x v = y v) : restringeLista x Q d = restringeLista y Q d := …
```

**def** `TGLExt.OCustoDaJanela.junta`

> A palavra que segue y nas letras de L e x nas outras.

```lean
def junta (L : List (Fin n)) (y x : Fin n → Bool) (v : Fin n) : Bool :=
  if v ∈ L then y v else x v
```

**theorem** `TGLExt.OCustoDaJanela.junta_fora` (proof elided · prova elidida)

```lean
theorem junta_fora (L : List (Fin n)) (y x : Fin n → Bool) (v : Fin n) (h : v ∉ L) :
    junta L y x v = x v := …
```

**theorem** `TGLExt.OCustoDaJanela.junta_dentro` (proof elided · prova elidida)

```lean
theorem junta_dentro (L : List (Fin n)) (y x : Fin n → Bool) (v : Fin n) (h : v ∈ L) :
    junta L y x v = y v := …
```

**theorem** `TGLExt.OCustoDaJanela.canon_restringe_duas` (proof elided · prova elidida)

> Se L e Q são disjuntas, a forma canônica de restringir L pela palavra y depois de restringir Q
> pela palavra x é a de restringir L ++ Q pela palavra que junta as duas.

```lean
theorem canon_restringe_duas (L Q : List (Fin n)) (hLQ : ∀ v ∈ Q, v ∉ L)
    (x y : Fin n → Bool) (d : Dag n) :
    canon (restringeLista y L (canon (restringeLista x Q d))) =
      canon (restringeLista (junta L y x) (L ++ Q) d) := …
```

**theorem** `TGLExt.OCustoDaJanela.borda_do_prefixo` (proof elided · prova elidida)

> Num prefixo da ordem lida, na janela w, as letras que partilham cláusula com letras de fora
> estão nas w últimas posições do prefixo.

```lean
theorem borda_do_prefixo (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m : ℕ) :
    ∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ (ordemLida f).take m) → ∀ l ∈ C,
      l.var ∈ (ordemLida f).take m → l.var ∈ ((ordemLida f).take m).drop (m - w) := …
```

**theorem** `TGLExt.OCustoDaJanela.fatia_na_janela` (proof elided · prova elidida)

> ★ Em toda fórmula de janela w e para todos m e j, as eliminações canônicas das j primeiras letras
> do prefixo m, aplicadas à restrição do trecho [j, m) por x, com x variando em todas as palavras,
> têm no máximo 2ʷ + 1 valores distintos.

```lean
theorem fatia_na_janela (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m j : ℕ) :
    (Finset.univ.image fun x : Fin n → Bool =>
      eliminaListaCanonica (((ordemLida f).take m).take j)
        (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f))))).card ≤
      2 ^ w + 1 := …
```

**theorem** `TGLExt.OCustoDaJanela.tabela_na_janela_dois` (proof elided · prova elidida)

> ★ Em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela do decisor que pula
> tem no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros.

```lean
theorem tabela_na_janela_dois (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m : ℕ) :
    (iteraPulando ((ordemLida f).take m)
      (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        (2 ^ w + 1) * (2 * tamanho (dagFormula f) + 1) := …
```

**theorem** `TGLExt.OCustoDaJanela.a_cota_nova_nao_passa_da_antiga` (proof elided · prova elidida)

> (2ʷ + 1)·(2·T + 1) ≤ (2^(2·w) + 1)·(2·T + 1).

```lean
theorem a_cota_nova_nao_passa_da_antiga (w T : ℕ) :
    (2 ^ w + 1) * (2 * T + 1) ≤ (2 ^ (2 * w) + 1) * (2 * T + 1) := …
```

**theorem** `TGLExt.OCustoDaJanela.limpo_iteraPulando` (proof elided · prova elidida)

```lean
theorem limpo_iteraPulando (vs : List (Fin n)) : ∀ (S : EstadoValido n) (T : Dag n),
    canon T = T → S.estado.tabela.Nodup → LimpoEm S.estado S.valida T →
      (iteraPulando vs S).estado.tabela.Nodup ∧
        LimpoEm (iteraPulando vs S).estado (iteraPulando vs S).valida
          (eliminaListaCanonica vs T) := …
```

**theorem** `TGLExt.OCustoDaJanela.tabela_iteraPulando_exata` (proof elided · prova elidida)

> ★ Se T é canônico, a tabela inicial não tem repetição e o estado é limpo em T, o comprimento da
> tabela depois de iteraPulando vs é exatamente o número de sub-DAGs distintos da eliminação
> canônica de vs em T.

```lean
theorem tabela_iteraPulando_exata (vs : List (Fin n)) (S : EstadoValido n) (T : Dag n)
    (hc : canon T = T) (hn : S.estado.tabela.Nodup) (hS : LimpoEm S.estado S.valida T) :
    (iteraPulando vs S).estado.tabela.length = (subDags (eliminaListaCanonica vs T)).length := …
```

**theorem** `TGLExt.OCustoDaJanela.ouCanon_ne_verdadeiro` (proof elided · prova elidida)

```lean
theorem ouCanon_ne_verdadeiro (a b : Dag n) (ha : a ≠ .verdadeiro) (hb : b ≠ .verdadeiro) :
    ouCanon a b ≠ .verdadeiro := …
```

**theorem** `TGLExt.OCustoDaJanela.ouCanon_eq_falso` (proof elided · prova elidida)

```lean
theorem ouCanon_eq_falso (a b : Dag n) (h : ouCanon a b = .falso) : a = .falso ∧ b = .falso := …
```

**theorem** `TGLExt.OCustoDaJanela.mem_subDags_ouCanon_l` (proof elided · prova elidida)

```lean
theorem mem_subDags_ouCanon_l (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro)
    (hb1 : b ≠ .verdadeiro) : a ∈ subDags (ouCanon a b) := …
```

**theorem** `TGLExt.OCustoDaJanela.mem_subDags_ouCanon_r` (proof elided · prova elidida)

```lean
theorem mem_subDags_ouCanon_r (a b : Dag n) (hb0 : b ≠ .falso) (hb1 : b ≠ .verdadeiro)
    (ha1 : a ≠ .verdadeiro) : b ∈ subDags (ouCanon a b) := …
```

**theorem** `TGLExt.OCustoDaJanela.subDags_trans` (proof elided · prova elidida)

```lean
theorem subDags_trans {t s : Dag n} : ∀ {u : Dag n}, s ∈ subDags u → t ∈ subDags s →
    t ∈ subDags u := …
```

**theorem** `TGLExt.OCustoDaJanela.folhas_na_eliminacao` (proof elided · prova elidida)

> Se P não tem repetição, D é canônico e nenhuma restrição completa canônica de P em D é
> verdadeiro, toda restrição completa canônica de P em D que não é falso é um sub-DAG da eliminação
> canônica de P em D.

```lean
theorem folhas_na_eliminacao : ∀ (P : List (Fin n)), P.Nodup → ∀ (D : Dag n), canon D = D →
    (∀ y : Fin n → Bool, canon (restringeLista y P D) ≠ .verdadeiro) →
    ∀ y : Fin n → Bool, canon (restringeLista y P D) ≠ .falso →
      canon (restringeLista y P D) ∈ subDags (eliminaListaCanonica P D) := …
```

**theorem** `TGLExt.OCustoDaJanela.muitas_folhas` (proof elided · prova elidida)

> Se P não tem repetição, D é canônico, nenhuma restrição completa canônica de P em D é verdadeiro
> e a ↦ canon (restringeLista (e a) P D) é injetiva e nunca falso, o número de índices é no máximo
> o número de sub-DAGs distintos da eliminação canônica de P em D.

```lean
theorem muitas_folhas {ι : Type} [Fintype ι] (e : ι → (Fin n → Bool)) (P : List (Fin n))
    (hP : P.Nodup) (D : Dag n) (hc : canon D = D)
    (hV : ∀ y : Fin n → Bool, canon (restringeLista y P D) ≠ .verdadeiro)
    (hF : ∀ a, canon (restringeLista (e a) P D) ≠ .falso)
    (hinj : Function.Injective fun a => canon (restringeLista (e a) P D)) :
    Fintype.card ι ≤ (subDags (eliminaListaCanonica P D)).length := …
```

**theorem** `TGLExt.OCustoDaJanela.po_append` (proof elided · prova elidida)

```lean
theorem po_append (l1 l2 : List (Fin n)) :
    primeiraOcorrencia (l1 ++ l2) =
      primeiraOcorrencia l1 ++ (primeiraOcorrencia l2).filter (fun w => decide (w ∉ l1)) := …
```

**theorem** `TGLExt.OCustoDaJanela.po_nodup` (proof elided · prova elidida)

```lean
theorem po_nodup : ∀ (l : List (Fin n)), l.Nodup → primeiraOcorrencia l = l
  | [], _ => rfl
  | a :: l, h => by
      have ha : a ∉ l := …
```

**theorem** `TGLExt.OCustoDaJanela.po_contido` (proof elided · prova elidida)

```lean
theorem po_contido (l1 l2 : List (Fin n)) (h1 : l1.Nodup) (h2 : ∀ v ∈ l2, v ∈ l1) :
    primeiraOcorrencia (l1 ++ l2) = l1 := …
```

**theorem** `TGLExt.OCustoDaJanela.po_dobro` (proof elided · prova elidida)

```lean
theorem po_dobro (L : List (Fin n)) (h : L.Nodup) : primeiraOcorrencia (L ++ L) = L := …
```

**theorem** `TGLExt.OCustoDaJanela.posicao_getElem` (proof elided · prova elidida)

> A posição do i-ésimo elemento de uma lista sem repetição é i.

```lean
theorem posicao_getElem : ∀ (L : List (Fin n)), L.Nodup → ∀ (i : ℕ) (h : i < L.length),
    posicao L[i] L = i
  | [], _, i, h => absurd h (Nat.not_lt_zero _)
  | a :: L, _, 0, _ => posicao_cons_self a L
  | a :: L, hn, i + 1, h => by
      have ha : a ∉ L := …
```

**def** `TGLExt.OCustoDaJanela.xE`

> A letra xᵢ = i.

```lean
def xE (k : ℕ) (i : Fin k) : Fin (k + k) := ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right k k)⟩
```

**def** `TGLExt.OCustoDaJanela.yE`

> A letra yᵢ = k + i.

```lean
def yE (k : ℕ) (i : Fin k) : Fin (k + k) := ⟨k + i.val, Nat.add_lt_add_left i.isLt k⟩
```

**def** `TGLExt.OCustoDaJanela.xs`

> As letras x, em ordem.

```lean
def xs (k : ℕ) : List (Fin (k + k)) := (List.finRange k).map (xE k)
```

**def** `TGLExt.OCustoDaJanela.ys`

> As letras y, em ordem.

```lean
def ys (k : ℕ) : List (Fin (k + k)) := (List.finRange k).map (yE k)
```

**def** `TGLExt.OCustoDaJanela.leitura`

> A cláusula que lê as letras L em ordem, com as duas polaridades: sempre verdadeira se L não é
> vazia.

```lean
def leitura {n : ℕ} (L : List (Fin n)) : Clausula n :=
  L.map (fun v => (⟨v, true⟩ : Literal n)) ++ L.map (fun v => (⟨v, false⟩ : Literal n))
```

**def** `TGLExt.OCustoDaJanela.paresE`

> As igualdades xᵢ = yᵢ.

```lean
def paresE (k : ℕ) : CNF (k + k) :=
  TGLExt.AsIgualdadesNaTabelaDoDecisor.igualdadesEm (xE k) (yE k)
```

**def** `TGLExt.OCustoDaJanela.escada`

> [DEF] A escada: lê x₀ … xₖ₋₁, lê y₀ … yₖ₋₁, e pede xᵢ = yᵢ.

```lean
def escada (k : ℕ) : CNF (k + k) := leitura (xs k) :: leitura (ys k) :: paresE k
```

**theorem** `TGLExt.OCustoDaJanela.xE_inj` (proof elided · prova elidida)

```lean
theorem xE_inj (k : ℕ) : Function.Injective (xE k) := …
```

**theorem** `TGLExt.OCustoDaJanela.yE_inj` (proof elided · prova elidida)

```lean
theorem yE_inj (k : ℕ) : Function.Injective (yE k) := …
```

**theorem** `TGLExt.OCustoDaJanela.xE_ne_yE` (proof elided · prova elidida)

```lean
theorem xE_ne_yE (k : ℕ) (i j : Fin k) : xE k i ≠ yE k j := …
```

**theorem** `TGLExt.OCustoDaJanela.xE_mem` (proof elided · prova elidida)

```lean
theorem xE_mem (k : ℕ) (i : Fin k) : xE k i ∈ xs k := …
```

**theorem** `TGLExt.OCustoDaJanela.yE_mem` (proof elided · prova elidida)

```lean
theorem yE_mem (k : ℕ) (i : Fin k) : yE k i ∈ ys k := …
```

**theorem** `TGLExt.OCustoDaJanela.yE_nao_mem` (proof elided · prova elidida)

```lean
theorem yE_nao_mem (k : ℕ) (i : Fin k) : yE k i ∉ xs k := …
```

**theorem** `TGLExt.OCustoDaJanela.mem_xs` (proof elided · prova elidida)

```lean
theorem mem_xs (k : ℕ) (v : Fin (k + k)) (h : v ∈ xs k) : ∃ i, v = xE k i := …
```

**theorem** `TGLExt.OCustoDaJanela.mem_ys` (proof elided · prova elidida)

```lean
theorem mem_ys (k : ℕ) (v : Fin (k + k)) (h : v ∈ ys k) : ∃ i, v = yE k i := …
```

**theorem** `TGLExt.OCustoDaJanela.nodup_xs` (proof elided · prova elidida)

```lean
theorem nodup_xs (k : ℕ) : (xs k).Nodup := …
```

**theorem** `TGLExt.OCustoDaJanela.nodup_ys` (proof elided · prova elidida)

```lean
theorem nodup_ys (k : ℕ) : (ys k).Nodup := …
```

**theorem** `TGLExt.OCustoDaJanela.nodup_xs_ys` (proof elided · prova elidida)

```lean
theorem nodup_xs_ys (k : ℕ) : (xs k ++ ys k).Nodup := …
```

**theorem** `TGLExt.OCustoDaJanela.length_xs` (proof elided · prova elidida)

```lean
theorem length_xs (k : ℕ) : (xs k).length = k := …
```

**theorem** `TGLExt.OCustoDaJanela.length_ys` (proof elided · prova elidida)

```lean
theorem length_ys (k : ℕ) : (ys k).length = k := …
```

**theorem** `TGLExt.OCustoDaJanela.length_leitura` (proof elided · prova elidida)

```lean
theorem length_leitura {n : ℕ} (L : List (Fin n)) : (leitura L).length = 2 * L.length := …
```

**theorem** `TGLExt.OCustoDaJanela.vars_leitura` (proof elided · prova elidida)

```lean
theorem vars_leitura {n : ℕ} (L : List (Fin n)) : (leitura L).map Literal.var = L ++ L := …
```

**theorem** `TGLExt.OCustoDaJanela.var_mem_leitura` (proof elided · prova elidida)

```lean
theorem var_mem_leitura {n : ℕ} (L : List (Fin n)) (l : Literal n) (h : l ∈ leitura L) :
    l.var ∈ L := …
```

**theorem** `TGLExt.OCustoDaJanela.leitura_satisfeita` (proof elided · prova elidida)

```lean
theorem leitura_satisfeita {n : ℕ} (L : List (Fin n)) (u : Fin n → Bool) (h : L ≠ []) :
    satisfeita (leitura L) u = true := …
```

**theorem** `TGLExt.OCustoDaJanela.vars_par` (proof elided · prova elidida)

> Cada cláusula das igualdades só usa xᵢ e yᵢ, para um mesmo i.

```lean
theorem vars_par (k : ℕ) (C : Clausula (k + k)) (hC : C ∈ paresE k) :
    ∃ i, ∀ l ∈ C, l.var = xE k i ∨ l.var = yE k i := …
```

**theorem** `TGLExt.OCustoDaJanela.letras_pares` (proof elided · prova elidida)

```lean
theorem letras_pares (k : ℕ) (v : Fin (k + k)) (hv : v ∈ letrasDaFormula (paresE k)) :
    v ∈ xs k ++ ys k := …
```

**theorem** `TGLExt.OCustoDaJanela.letras_escada` (proof elided · prova elidida)

```lean
theorem letras_escada (k : ℕ) : letrasDaFormula (escada k) =
    (xs k ++ xs k) ++ ((ys k ++ ys k) ++ letrasDaFormula (paresE k)) := …
```

**theorem** `TGLExt.OCustoDaJanela.ordemLida_escada` (proof elided · prova elidida)

> A ordem lida da escada: as x, depois as y.

```lean
theorem ordemLida_escada (k : ℕ) : ordemLida (escada k) = xs k ++ ys k := …
```

**theorem** `TGLExt.OCustoDaJanela.posicao_xE` (proof elided · prova elidida)

```lean
theorem posicao_xE (k : ℕ) (i : Fin k) : posicao (xE k i) (xs k ++ ys k) = i.val := …
```

**theorem** `TGLExt.OCustoDaJanela.posicao_yE` (proof elided · prova elidida)

```lean
theorem posicao_yE (k : ℕ) (i : Fin k) : posicao (yE k i) (xs k ++ ys k) = k + i.val := …
```

**theorem** `TGLExt.OCustoDaJanela.janela_escada` (proof elided · prova elidida)

> ★ A escada tem janela k + 1 na sua ordem lida.

```lean
theorem janela_escada (k : ℕ) : JanelaNaOrdemLida (k + 1) (escada k) := …
```

**theorem** `TGLExt.OCustoDaJanela.passes_escada` (proof elided · prova elidida)

> Para k > 0, a escada é satisfeita por u se e só se u(xᵢ) = u(yᵢ) para todo i.

```lean
theorem passes_escada (k : ℕ) (hk : 0 < k) (u : Fin (k + k) → Bool) :
    passes (escada k) u = true ↔ ∀ i, u (xE k i) = u (yE k i) := …
```

**theorem** `TGLExt.OCustoDaJanela.tamanho_escada` (proof elided · prova elidida)

```lean
theorem tamanho_escada (k : ℕ) : tamanho (dagFormula (escada k)) = 20 * k + 5 := …
```

**def** `TGLExt.OCustoDaJanela.palavraX`

> A palavra que dá a às x (e falso ao resto).

```lean
def palavraX (k : ℕ) (a : Fin k → Bool) (v : Fin (k + k)) : Bool :=
  if h : v.val < k then a ⟨v.val, h⟩ else false
```

**def** `TGLExt.OCustoDaJanela.palavraY`

> A palavra que dá b às y (e falso ao resto).

```lean
def palavraY (k : ℕ) (b : Fin k → Bool) (v : Fin (k + k)) : Bool :=
  if h : k ≤ v.val then b ⟨v.val - k, by have := v.isLt; omega⟩ else false
```

**theorem** `TGLExt.OCustoDaJanela.palavraX_x` (proof elided · prova elidida)

```lean
theorem palavraX_x (k : ℕ) (a : Fin k → Bool) (i : Fin k) : palavraX k a (xE k i) = a i := …
```

**theorem** `TGLExt.OCustoDaJanela.palavraY_y` (proof elided · prova elidida)

```lean
theorem palavraY_y (k : ℕ) (b : Fin k → Bool) (i : Fin k) : palavraY k b (yE k i) = b i := …
```

**theorem** `TGLExt.OCustoDaJanela.a_escada_guarda_dois_a_k` (proof elided · prova elidida)

> ★ Para k > 0, no prefixo k da ordem lida da escada (as letras x), a tabela do decisor que pula
> tem pelo menos 2ᵏ registros.

```lean
theorem a_escada_guarda_dois_a_k (k : ℕ) (hk : 0 < k) :
    2 ^ k ≤ (iteraPulando ((ordemLida (escada k)).take k)
      (inicialDagCanonicoCompactado (dagFormula (escada k)))).estado.tabela.length := …
```

**theorem** `TGLExt.OCustoDaJanela.nao_ha_cota_polinomial_na_largura` (proof elided · prova elidida)

> ★ Nenhum polinômio p sobre ℕ satisfaz: para todo w, toda fórmula f de janela w e todo prefixo m
> da ordem lida, o comprimento da tabela do decisor que pula é no máximo p(w + tamanho do DAG de f).

```lean
theorem nao_ha_cota_polinomial_na_largura :
    ¬ ∃ p : Polynomial ℕ, ∀ (w n : ℕ) (f : CNF n), JanelaNaOrdemLida w f → ∀ m : ℕ,
      (iteraPulando ((ordemLida f).take m)
        (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        p.eval (w + tamanho (dagFormula f)) := …
```

**theorem** `TGLExt.OCustoDaJanela.o_custo_da_janela_e_dois_a_w` (proof elided · prova elidida)

> ★ Por cima, a tabela do decisor que pula tem no máximo (2ʷ + 1)·(2·tamanho + 1) registros em
> toda fórmula de janela w e em todo prefixo da ordem lida; por baixo, para k > 0, a escada de
> janela k + 1 e tamanho 20k + 5 tem pelo menos 2ᵏ registros no prefixo k.

```lean
theorem o_custo_da_janela_e_dois_a_w :
    (∀ (w n : ℕ) (f : CNF n), JanelaNaOrdemLida w f → ∀ m : ℕ,
      (iteraPulando ((ordemLida f).take m)
        (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        (2 ^ w + 1) * (2 * tamanho (dagFormula f) + 1)) ∧
    (∀ k : ℕ, 0 < k → JanelaNaOrdemLida (k + 1) (escada k) ∧
      tamanho (dagFormula (escada k)) = 20 * k + 5 ∧
      2 ^ k ≤ (iteraPulando ((ordemLida (escada k)).take k)
        (inicialDagCanonicoCompactado (dagFormula (escada k)))).estado.tabela.length) := …
```

**theorem** `TGLExt.OCustoDaJanela.cota_polinomial_na_janela_dois` (proof elided · prova elidida)

> ★ Para cada w fixo, na classe das fórmulas de janela w e em todo prefixo da ordem lida, a tabela
> do decisor que pula tem no máximo 4·(2ʷ + 1)·L + (2ʷ + 1) registros, sendo L o comprimento da
> codificação da fórmula: cota linear em L, da tabela, não do tempo na fita.

```lean
theorem cota_polinomial_na_janela_dois (w : ℕ) : CotaPolinomialPulando (ClasseDaJanela w) := …
```

### `TGLExt.OCustoExistencialPorLetra` · v421 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCustoExistencialPorLetra.lean)

> # O custo existencial por letra do Nome é um bit
>
> Em `AFronteiraEOCustoExistencialDoFeixe`, o ato da fronteira é a carga das `n` letras em quanta do passo: com
> `a = −ln(1 − betatgl)`, vale `(ato − 1)·a ≤ n·ln 2 < ato·a` (`o_ato_da_fronteira_e_a_carga_existencial`).
>
> O que este módulo prova, para todo acoplamento `c : TGLCoupling` (sem sorry, sem axiom):
>
> 1. `o_custo_do_feixe`: `n·ln 2 < ato(n)·a ≤ n·ln 2 + a`. O custo do feixe de `n` letras é a carga delas mais,
>    no máximo, a perda de um ato.
> 2. ★★ `o_custo_por_letra_e_um_bit`: o custo existencial por letra, `ato(n)·a / n`, tende a `ln 2` quando
>    `n → ∞`. O limite não depende do acoplamento: `betatgl` fixa quantos atos a fronteira leva, não quanto ela
>    cobra por letra.
> 3. ★ `a_perda_do_ato_entre_beta_e_beta_sobre_o_passo`: `betatgl ≤ a ≤ betatgl/(1 − betatgl)`.
> 4. ★ `o_ato_entre_as_duas_inclinacoes`: `n·ln 2·(1 − betatgl)/betatgl < ato(n) ≤ n·ln 2/betatgl + 1`.
> 5. ★ `os_atos_por_letra`: `ato(n)/n → ln 2/a`, a inclinação que o item 4 põe entre
>    `(1 − betatgl)·ln 2/betatgl` e `ln 2/betatgl`.
>
> **Parede.** É conta de atos, não de passos de fita: nada aqui habita `AFronteira`, que segue [OPEN]. O
> limite do item 2 é o da carga, `ln(número de palavras)/n = ln 2`; o que o acoplamento decide é a taxa.
> Validade no kernel não é creditação; este módulo não muda o gate.

**theorem** `TGLExt.OCustoExistencialPorLetra.a_perda_do_ato_e_positiva` (proof elided · prova elidida)

> A perda logarítmica de um ato, `a = −ln(1 − betatgl)`, é positiva.

```lean
theorem a_perda_do_ato_e_positiva (c : TGLExt.TGLCoupling) : 0 < -Real.log (passo c) := …
```

**theorem** `TGLExt.OCustoExistencialPorLetra.o_custo_do_feixe` (proof elided · prova elidida)

> O custo do feixe de `n` letras: `n·ln 2 < ato·a ≤ n·ln 2 + a`.

```lean
theorem o_custo_do_feixe (n : ℕ) (c : TGLExt.TGLCoupling) :
    (n : ℝ) * Real.log 2 < (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) ∧
      (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) ≤ (n : ℝ) * Real.log 2 + (-Real.log (passo c)) := …
```

**theorem** `TGLExt.OCustoExistencialPorLetra.o_custo_por_letra_e_um_bit` (proof elided · prova elidida)

> ★★ **O CUSTO EXISTENCIAL POR LETRA É UM BIT.** `ato(n)·(−ln(1 − betatgl)) / n → ln 2`, para todo
> acoplamento.

```lean
theorem o_custo_por_letra_e_um_bit (c : TGLExt.TGLCoupling) :
    Tendsto (fun n : ℕ => (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) / n) atTop
      (𝓝 (Real.log 2)) := …
```

**theorem** `TGLExt.OCustoExistencialPorLetra.a_perda_do_ato_entre_beta_e_beta_sobre_o_passo` (proof elided · prova elidida)

> ★ A perda de um ato fica entre `betatgl` e `betatgl/(1 − betatgl)`.

```lean
theorem a_perda_do_ato_entre_beta_e_beta_sobre_o_passo (c : TGLExt.TGLCoupling) :
    Fronteira418.QWEN.betatgl c ≤ -Real.log (passo c) ∧
      -Real.log (passo c) ≤ Fronteira418.QWEN.betatgl c / passo c := …
```

**theorem** `TGLExt.OCustoExistencialPorLetra.o_ato_entre_as_duas_inclinacoes` (proof elided · prova elidida)

> ★ **O ATO ENTRE AS DUAS INCLINAÇÕES.** `n·ln 2·(1 − betatgl)/betatgl < ato(n) ≤ n·ln 2/betatgl + 1`.

```lean
theorem o_ato_entre_as_duas_inclinacoes (n : ℕ) (c : TGLExt.TGLCoupling) :
    (n : ℝ) * Real.log 2 * passo c / Fronteira418.QWEN.betatgl c < atoDaFronteira n c ∧
      (atoDaFronteira n c : ℝ) ≤ (n : ℝ) * Real.log 2 / Fronteira418.QWEN.betatgl c + 1 := …
```

**theorem** `TGLExt.OCustoExistencialPorLetra.os_atos_por_letra` (proof elided · prova elidida)

> ★ **OS ATOS POR LETRA.** `ato(n)/n → ln 2 / (−ln(1 − betatgl))`.

```lean
theorem os_atos_por_letra (c : TGLExt.TGLCoupling) :
    Tendsto (fun n : ℕ => (atoDaFronteira n c : ℝ) / n) atTop
      (𝓝 (Real.log 2 / (-Real.log (passo c)))) := …
```

