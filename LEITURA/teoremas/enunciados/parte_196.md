<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 196 of 224 · parte 196 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_195.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_197.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AVarianteInternaNaOrdemNatural` · v421 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AVarianteInternaNaOrdemNatural.lean)

> # A variante internamente canônica, na ordem natural, também guarda 2ᵏ nomes
>
> A variante do decisor com a restrição canônica por dentro (`TGLExt.RestricaoInternaCanonica`:
> `iteraSuporteCompactadoInterno`, `decideSuporteCompactadoCanonicoInterno`) deixa linear a tabela das
> igualdades na ordem intercalada x₀, y₀, x₁, y₁, … (`TGLExt.CotaOrdemIntercalada`). Aqui se mostra
> que, na ordem natural do decisor, essa variante passa de todo polinômio na mesma família 2-SAT.
>
> O caminho usa as formas limpas (`TGLExt.EstadosLimposIsomorfos`): cada passo com a letra
> presente leva uma raiz que representa d a uma raiz que representa `eliminaCanon v d`
> (`passo_interno_forma`, a prova de `limpo_passo_interno` sem exigir que o estado de partida já
> esteja limpo), e toda sub-DAG da raiz tem um ID na tabela (`existe_desenrola_subDag`). Por isso a
> tabela tem pelo menos tantos IDs quanto sub-DAGs distintas (`tabela_le_de_forma`). No DAG por
> termos, eliminar as x deixa 2ᵏ resíduos distintos (`dois_a_k_subDags`, a contagem de
> `AsIgualdadesNaEliminacaoCanonica` para letras X, Y quaisquer, injetivas e disjuntas).
>
> * `passo_interno_forma`, `itera_interno_forma`: a iteração interna acompanha
>   `eliminaListaCanonica` enquanto cada letra tem folha no DAG corrente (`Ocorre`).
> * `ocorre_letras_X`: nas igualdades, cada xⱼ tem folha depois de eliminar x₀, …, xⱼ₋₁.
> * ★ `a_variante_interna_guarda_dois_a_k_nomes`: eliminando as x, a tabela da variante interna tem
>   pelo menos 2ᵏ nomes.
> * ★ `a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes`: na família
>   `igualdadesSeparadas k`, o prefixo k da ordem natural já dá 2ᵏ.
> * ★ `nao_ha_cota_polinomial_das_tabelas_nos_prefixos_interna`: a condição dos prefixos, escrita
>   para a variante interna, é falsa.
>
> Leitura: a restrição canônica por dentro conserta a ordem intercalada, não a ordem natural. O
> decisor `decideSuporteCompactadoCanonicoInterno` elimina na ordem dos Nomes da fita; nessa ordem a
> tabela passa de todo polinômio numa família 2-SAT. Escolher a ordem pela fórmula, em tempo
> polinomial, é outra condição, não tipada aqui; `AFronteira` segue aberta.

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.passo_interno_forma` (proof elided · prova elidida)

> Um passo da variante interna, a partir de uma raiz única que representa d e usa v, dá um estado
> limpo de `eliminaCanon v d`. É a prova de `limpo_passo_interno` com a raiz dada, sem pedir que o
> estado de partida já seja limpo (a inicialização do decisor guarda nós que não alcança).

```lean
theorem passo_interno_forma {A : EstadoPendente n} {d : Dag n} {r : ℕ}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hRA : A.raizes = [r])
    (hfA : FormaDe A.tabela r d) (v : Fin n) (hu : usaVariavel A.tabela v r = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado A hvA v)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA v) (eliminaCanon v d) := …
```

**def** `TGLExt.AVarianteInternaNaOrdemNatural.Ocorre`

> Cada letra da lista tem folha no DAG corrente, depois de eliminar as anteriores.

```lean
def Ocorre : List (Fin n) → Dag n → Prop
  | [], _ => True
  | v :: is, d => TemFolha v d ∧ Ocorre is (eliminaCanon v d)
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.itera_interno_forma` (proof elided · prova elidida)

> A iteração interna leva uma raiz única que representa d a uma raiz única que representa
> `eliminaListaCanonica is d`, enquanto cada letra tem folha.

```lean
theorem itera_interno_forma :
    ∀ (is : List (Fin n)) (S : EstadoValido n) (d : Dag n) (r : ℕ),
      S.estado.raizes = [r] → FormaDe S.estado.tabela r d → S.estado.tabela.Nodup →
      Ocorre is d →
      ∃ r', (iteraSuporteCompactadoInterno is S).estado.raizes = [r'] ∧
        FormaDe (iteraSuporteCompactadoInterno is S).estado.tabela r'
          (eliminaListaCanonica is d)
  | [], _, _, r, hR, hF, _, _ => ⟨r, hR, hF⟩
  | v :: is, S, d, r, hR, hF, hN, hO => by
      obtain ⟨hT, hO'⟩ := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.tabela_le_de_forma` (proof elided · prova elidida)

> A tabela tem pelo menos tantos IDs quanto sub-DAGs distintas da raiz.

```lean
theorem tabela_le_de_forma (t : List (No n)) (hv : ValidaID t) {r : ℕ} {d : Dag n}
    (hF : FormaDe t r d) : (TGLExt.ODAGDaEliminacao.tabela d).length ≤ t.length := …
```

**def** `TGLExt.AVarianteInternaNaOrdemNatural.ponto`

> Um ponto que dá a às letras X e b às letras Y.

```lean
noncomputable def ponto (X Y : Fin k → Fin n) (a b : Fin k → Bool) (v : Fin n) : Bool :=
  if h : ∃ j, X j = v then a (Classical.choose h)
  else if h' : ∃ j, Y j = v then b (Classical.choose h') else false
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.ponto_X` (proof elided · prova elidida)

```lean
theorem ponto_X (X Y : Fin k → Fin n) (hX : Function.Injective X) (a b : Fin k → Bool)
    (j : Fin k) : ponto X Y a b (X j) = a j := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.ponto_Y` (proof elided · prova elidida)

```lean
theorem ponto_Y (X Y : Fin k → Fin n) (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i')
    (a b : Fin k → Bool) (j : Fin k) : ponto X Y a b (Y j) = b j := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.avalia_elimTodas_igualdadesEm` (proof elided · prova elidida)

> Leitura das igualdades com letras x fixadas e letras x eliminadas.

```lean
theorem avalia_elimTodas_igualdadesEm (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') (is : List (Fin n))
    (ρ : Fin n → Option Bool) (hy : ∀ j, ρ (Y j) = none) (hyis : ∀ j, Y j ∉ is)
    (hdis : ∀ v ∈ is, ρ v = none) (z : Fin n → Bool) :
    avalia z (elimTodas is (restr ρ (dagFormula (igualdadesEm X Y)))) = true ↔
      ∀ j, (ρ (X j)).getD (z (X j)) = z (Y j) ∨ X j ∈ is := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.boa_igualdadesEm` (proof elided · prova elidida)

```lean
theorem boa_igualdadesEm (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    ∀ (is : List (Fin n)), is.Nodup → (∀ v ∈ is, ∃ j, v = X j) →
      ∀ ρ : Fin n → Option Bool, (∀ j, ρ (Y j) = none) → (∀ v ∈ is, ρ v = none) →
        Boa is (restr ρ (dagFormula (igualdadesEm X Y)))
  | [], _, _, _, _, _ => trivial
  | i :: is, hnd, hx, ρ, hy, hdis => by
      obtain ⟨j0, rfl⟩ := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.dois_a_k_subDags` (proof elided · prova elidida)

> Eliminando as letras X das igualdades, com simplificação, o DAG tem pelo menos 2ᵏ sub-DAGs
> distintas (os resíduos de cada palavra das x).

```lean
theorem dois_a_k_subDags (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    2 ^ k ≤ (TGLExt.ODAGDaEliminacao.tabela (canon (elimTodas ((List.finRange k).map X).reverse
      (dagFormula (igualdadesEm X Y))))).length := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.avalia_update_sem_folha` (proof elided · prova elidida)

> Sem folha de v, a leitura não depende de v.

```lean
theorem avalia_update_sem_folha (v : Fin n) (d : Dag n) (h : ¬ TemFolha v d)
    (x : Fin n → Bool) (b : Bool) : avalia (Function.update x v b) d = avalia x d := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.ocorre_de_indices` (proof elided · prova elidida)

```lean
theorem ocorre_de_indices : ∀ (l : List (Fin n)) (d : Dag n),
    (∀ m (hm : m < l.length), TemFolha l[m] (eliminaListaCanonica (l.take m) d)) → Ocorre l d
  | [], _, _ => trivial
  | v :: l, d, h => by
      refine ⟨?_, ocorre_de_indices l (eliminaCanon v d) ?_⟩
      · exact h 0 (Nat.succ_pos _)
      · intro m hm
        have h1 := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.temFolha_prefixo` (proof elided · prova elidida)

> Depois de eliminar x₀, …, xₘ₋₁, a letra xₘ ainda tem folha.

```lean
theorem temFolha_prefixo (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') (m : ℕ) (hm : m < k) :
    TemFolha (X ⟨m, hm⟩) (eliminaListaCanonica (((List.finRange k).map X).take m)
      (canon (dagFormula (igualdadesEm X Y)))) := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.ocorre_letras_X` (proof elided · prova elidida)

```lean
theorem ocorre_letras_X (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') :
    Ocorre ((List.finRange k).map X) (canon (dagFormula (igualdadesEm X Y))) := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.a_variante_interna_guarda_dois_a_k_nomes` (proof elided · prova elidida)

> ★ Eliminando as x, a tabela da variante internamente canônica guarda pelo menos 2ᵏ nomes.

```lean
theorem a_variante_interna_guarda_dois_a_k_nomes (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    2 ^ k ≤ (iteraSuporteCompactadoInterno ((List.finRange k).map X)
      (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela.length := …
```

**def** `TGLExt.AVarianteInternaNaOrdemNatural.CotaPolinomialDasTabelasNosPrefixosInterna`

> A condição dos prefixos de `TGLExt.CotaRealDaEliminacao`, escrita para a variante interna.

```lean
def CotaPolinomialDasTabelasNosPrefixosInterna : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (k : ℕ), k ≤ nomesDaFita f →
    (iteraSuporteCompactadoInterno ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.tabela.length ≤
      p.eval (codificaSoFormula f).length
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes` (proof elided · prova elidida)

> ★ Na família `igualdadesSeparadas k`, o prefixo k da ordem natural já dá 2ᵏ nomes na variante
> interna.

```lean
theorem a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes (k : ℕ) :
    2 ^ k ≤ (iteraSuporteCompactadoInterno
      ((List.finRange (nomesDaFita (igualdadesSeparadas k))).take k)
      (inicialSuporteCanonico (paraCNF (igualdadesSeparadas k)))).estado.tabela.length := …
```

**theorem** `TGLExt.AVarianteInternaNaOrdemNatural.nao_ha_cota_polinomial_das_tabelas_nos_prefixos_interna` (proof elided · prova elidida)

> ★ Nenhum polinômio no tamanho da fita limita as tabelas da variante interna nos prefixos da
> ordem natural.

```lean
theorem nao_ha_cota_polinomial_das_tabelas_nos_prefixos_interna :
    ¬ CotaPolinomialDasTabelasNosPrefixosInterna := …
```

### `TGLExt.AsClassesDeSchaefer` · v421 · 68 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsClassesDeSchaefer.lean)

> # As classes de Schaefer na fita: o espelho das polaridades, as fórmulas válidas e a parede
>
> Horn está na máquina padrão (`TGLExt.HornNaFita`): uma TM2 polinomial escreve o bit SAT certo em
> toda fórmula de Horn, e uma só TM2 decide as setas, o pombo canônico e Horn. Este módulo leva a
> mesma máquina a Horn dual, às fórmulas 1-válidas e às 0-válidas, e prova a parede fora das seis
> classes de Schaefer. As classes são lidas na forma da cláusula, com os lados contados com
> repetição: `x ∨ x ∨ ¬y` tem dois lados positivos e não entra em `EHorn`.
>
> ## As máquinas letra a letra
>
> Um corpo de laço (`LoopBody`) troca cada símbolo da fita por uma palavra fixa; a TM2 do laço é
> polinomial (`boundedLoop_computableInPolyTime`). Se o corpo leva cada lado `p` à fita de uma lista
> de lados `l p` e fixa os três terminadores, a fita da fórmula vai à fita de `f.map (flatMap l)`:
>
> * `a_fita_pelo_corpo`, `aMaquinaDoCorpo`: a TM2 polinomial de `f ↦ f.map (List.flatMap l)`.
> * ★ `oEspelhoNaFita`: o espelho das polaridades, `espelha f` (todo lado troca de sinal), é uma TM2
>   polinomial de um passo por símbolo; `decideSAT_espelha`: o espelho não muda o bit SAT.
> * ★ `aSubidaNaFita`: a subida das letras, `desloca k f` (toda letra sobe `k` casas), é uma TM2
>   polinomial; ela abre `k` letras novas.
> * `aCompressaoNaFita`: cada lado positivo vira `x₀`, cada lado negativo some.
>
> ## As classes
>
> * `EHornDual`: toda cláusula tem no máximo um lado negativo. `eHornDual_iff`: é Horn no espelho.
> * `UmValida`: toda cláusula tem um lado positivo; `ZeroValida`: toda cláusula tem um lado negativo.
>   As duas têm Nome sem busca (`umValida_tem_nome`, `zeroValida_tem_nome`).
> * `ClausulaAfim`, `EAfim`: a classe afim de Schaefer lida em cláusulas (cláusula tautológica, ou
>   com todos os lados iguais).
>
> ## Teoremas positivos, sem hipótese
>
> * `decideNaFitaEm_pela_reducao`: toda classe decidida na fita, puxada por uma TM2 polinomial que
>   preserva o bit SAT, continua decidida.
> * `a_soma_pelo_corte`: duas classes decididas, uma delas reconhecida na fita, somam numa só TM2.
> * ★ `horn_dual_na_maquina_padrao`: Horn dual é decidido na fita (Horn no espelho).
> * ★ `as_validas_na_fita`: as 1-válidas e as 0-válidas são reconhecidas por TM2 polinomiais e somam
>   a toda classe decidida.
> * ★★ `as_classes_de_schaefer_e_o_pombo_numa_so_maquina`: uma só TM2 polinomial, recebendo só a
>   fórmula, escreve o bit SAT certo em toda fórmula das setas (2-SAT), de Horn, de Horn dual,
>   1-válida, 0-válida ou do pombo canônico.
> * `o_espelho_acrescenta`: há fórmula de Horn dual que não é de nenhuma das outras classes.
>
> ## A parede
>
> * `fugaDeSchaefer`: as letras sobem quatro casas e quatro cláusulas vão à frente: a tautologia
>   `x₀ ∨ x₁ ∨ ¬x₀ ∨ ¬x₁ ∨ ¬x₁`, as unidades `x₀` e `¬x₁`, e `x₂ ∨ x₃`. É uma TM2 polinomial e
>   preserva o bit SAT (`decideSAT_fugaDeSchaefer`).
> * `a_fuga_escapa_de_schaefer`: nenhuma fórmula fugida é das seis classes de Schaefer (afim
>   incluída) nem do pombo canônico.
> * ★★ `fora_de_schaefer_e_do_pombo_e_a_fro …

**theorem** `TGLExt.AsClassesDeSchaefer.decideSAT_congr` (proof elided · prova elidida)

> O bit SAT só depende de quem tem Nome.

```lean
theorem decideSAT_congr {f g : FormulaCrua} (h : SATcru g ↔ SATcru f) :
    decideSAT g = decideSAT f := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.decideNaFitaEm_pela_reducao` (proof elided · prova elidida)

> ★ A classe puxada por uma redução: se uma TM2 polinomial `ρ` não muda o bit SAT, toda classe
>     decidida na fita, puxada por `ρ`, continua decidida na fita.

```lean
theorem decideNaFitaEm_pela_reducao {S : FormulaCrua → Prop} {ρ : FormulaCrua → FormulaCrua}
    (P : TM2ComputableInPolyTime codificaSoFormula codificaSoFormula ρ)
    (hsat : ∀ f, decideSAT (ρ f) = decideSAT f) (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S (ρ f)) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.o_bit_pela_reducao` (proof elided · prova elidida)

> O bit de uma TM2, lido depois de uma redução de TM2, ainda tem TM2 polinomial.

```lean
theorem o_bit_pela_reducao {r : FormulaCrua → Bool} {ρ : FormulaCrua → FormulaCrua}
    (P : TM2ComputableInPolyTime codificaSoFormula codificaSoFormula ρ)
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida (fun f => r (ρ f))) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.a_soma_pelo_corte` (proof elided · prova elidida)

> ★ A soma pelo corte: se `r` reconhece `T` na fita, `T` e `S` são decididas na fita, então uma
>     só TM2 decide `S ∨ T`.

```lean
theorem a_soma_pelo_corte {S T : FormulaCrua → Prop} {r : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (hr : ∀ f, r f = true ↔ T f) (hT : DecideNaFitaEm T) (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ T f) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.ticks_pelo_corpo` (proof elided · prova elidida)

> Uma lista de ticks passa por um corpo que fixa o tick.

```lean
theorem ticks_pelo_corpo (e : LoopBody Simbolo Simbolo) (he : e.emit Simbolo.tick = [Simbolo.tick])
    (i : ℕ) : (List.replicate i Simbolo.tick).flatMap e.emit = List.replicate i Simbolo.tick := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.a_fita_pelo_corpo` (proof elided · prova elidida)

> ★ A fita pelo corpo: se o corpo leva cada lado `p` à fita da lista `l p` e fixa os três
>     terminadores, a fita da fórmula vai à fita de `f.map (List.flatMap l)`.

```lean
theorem a_fita_pelo_corpo (e : LoopBody Simbolo Simbolo) (l : ℕ × Bool → List (ℕ × Bool))
    (hl : ∀ p, (codificaLiteral p).flatMap e.emit = (l p).flatMap codificaLiteral)
    (hC : e.emit Simbolo.fimC = [Simbolo.fimC]) (hF : e.emit Simbolo.fimF = [Simbolo.fimF])
    (hS : e.emit Simbolo.sep = [Simbolo.sep]) (f : FormulaCrua) :
    (codificaSoFormula f).flatMap e.emit = codificaSoFormula (f.map (List.flatMap l)) := …
```

**def** `TGLExt.AsClassesDeSchaefer.aMaquinaDoCorpo`

> ★ A TM2 do corpo: dado um corpo como em `a_fita_pelo_corpo`, `f ↦ f.map (List.flatMap l)` tem
>     TM2 polinomial com a fita da fórmula nas duas pontas.

```lean
noncomputable def aMaquinaDoCorpo (e : LoopBody Simbolo Simbolo) (l : ℕ × Bool → List (ℕ × Bool))
    (hl : ∀ p, (codificaLiteral p).flatMap e.emit = (l p).flatMap codificaLiteral)
    (hC : e.emit Simbolo.fimC = [Simbolo.fimC]) (hF : e.emit Simbolo.fimF = [Simbolo.fimF])
    (hS : e.emit Simbolo.sep = [Simbolo.sep]) :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => f.map (List.flatMap l)) :=
  trocaSaida (trocaEntrada (boundedLoop_computableInPolyTime e) codificaSoFormula)
    (fun f => a_fita_pelo_corpo e l hl hC hF hS f)
```

**theorem** `TGLExt.AsClassesDeSchaefer.flatMap_um_lado` (proof elided · prova elidida)

> Levar cada lado a uma lista de um só lado é o `map`.

```lean
theorem flatMap_um_lado (g : ℕ × Bool → ℕ × Bool) (C : List (ℕ × Bool)) :
    C.flatMap (fun p => [g p]) = C.map g := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.flatMap_um_lado'` (proof elided · prova elidida)

> A mesma igualdade entre funções.

```lean
theorem flatMap_um_lado' (g : ℕ × Bool → ℕ × Bool) :
    (List.flatMap fun p => [g p]) = List.map g := …
```

**def** `TGLExt.AsClassesDeSchaefer.espelhaLado`

> [DEF] O espelho de um lado: a mesma letra com o sinal trocado.

```lean
def espelhaLado (p : ℕ × Bool) : ℕ × Bool := (p.1, !p.2)
```

**def** `TGLExt.AsClassesDeSchaefer.espelha`

> [DEF] O espelho da fórmula: todo lado troca de sinal.

```lean
def espelha (f : FormulaCrua) : FormulaCrua := f.map (List.map espelhaLado)
```

**theorem** `TGLExt.AsClassesDeSchaefer.satcru_espelha` (proof elided · prova elidida)

> ★ O espelho não muda quem tem Nome: a leitura espelhada `i ↦ ¬x i`.

```lean
theorem satcru_espelha (f : FormulaCrua) : SATcru (espelha f) ↔ SATcru f := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.decideSAT_espelha` (proof elided · prova elidida)

> O espelho não muda o bit SAT.

```lean
theorem decideSAT_espelha (f : FormulaCrua) : decideSAT (espelha f) = decideSAT f := …
```

**def** `TGLExt.AsClassesDeSchaefer.espelhaSimbolo`

> [DEF] O espelho de um símbolo: `litT ↔ litF`; os outros símbolos ficam.

```lean
def espelhaSimbolo : Simbolo → Simbolo
  | .litT => .litF
  | .litF => .litT
  | s => s
```

**def** `TGLExt.AsClassesDeSchaefer.corpoDoEspelho`

> [DEF] O corpo do espelho: um símbolo por símbolo.

```lean
def corpoDoEspelho : LoopBody Simbolo Simbolo where
  emit s := [espelhaSimbolo s]
  cost _ := 1
  emit_length_le_cost _ := by simp
```

**theorem** `TGLExt.AsClassesDeSchaefer.lado_no_espelho` (proof elided · prova elidida)

> Na fita, o espelho de um lado é trocar a cabeça.

```lean
theorem lado_no_espelho (p : ℕ × Bool) :
    (codificaLiteral p).flatMap corpoDoEspelho.emit =
      [espelhaLado p].flatMap codificaLiteral := …
```

**def** `TGLExt.AsClassesDeSchaefer.oEspelhoNaFita`

> ★ O ESPELHO NA FITA: `espelha` tem TM2 polinomial, um símbolo por símbolo.

```lean
noncomputable def oEspelhoNaFita :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula espelha :=
  trocaSaida (aMaquinaDoCorpo corpoDoEspelho (fun p => [espelhaLado p]) lado_no_espelho rfl rfl rfl)
    (fun f => by simp only [espelha, flatMap_um_lado'])
```

**def** `TGLExt.AsClassesDeSchaefer.subida`

> [DEF] A subida de um lado: a letra sobe `k` casas, o sinal fica.

```lean
def subida (k : ℕ) (p : ℕ × Bool) : ℕ × Bool := (k + p.1, p.2)
```

**def** `TGLExt.AsClassesDeSchaefer.desloca`

> [DEF] A subida da fórmula: toda letra sobe `k` casas; as letras `0, …, k − 1` ficam novas.

```lean
def desloca (k : ℕ) (f : FormulaCrua) : FormulaCrua := f.map (List.map (subida k))
```

**def** `TGLExt.AsClassesDeSchaefer.corpoDaSubida`

> [DEF] O corpo da subida: depois de cada cabeça de lado, `k` ticks a mais.

```lean
def corpoDaSubida (k : ℕ) : LoopBody Simbolo Simbolo where
  emit
    | .litT => .litT :: List.replicate k .tick
    | .litF => .litF :: List.replicate k .tick
    | s => [s]
  cost _ := k + 1
  emit_length_le_cost s := by cases s <;> simp
```

**theorem** `TGLExt.AsClassesDeSchaefer.lado_na_subida` (proof elided · prova elidida)

> Na fita, a subida de um lado: a cabeça e mais `k` ticks.

```lean
theorem lado_na_subida (k : ℕ) (p : ℕ × Bool) :
    (codificaLiteral p).flatMap (corpoDaSubida k).emit =
      [subida k p].flatMap codificaLiteral := …
```

**def** `TGLExt.AsClassesDeSchaefer.aSubidaNaFita`

> ★ A SUBIDA NA FITA: `desloca k` tem TM2 polinomial.

```lean
noncomputable def aSubidaNaFita (k : ℕ) :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (desloca k) :=
  trocaSaida (aMaquinaDoCorpo (corpoDaSubida k) (fun p => [subida k p]) (lado_na_subida k)
      rfl rfl rfl)
    (fun f => by simp only [desloca, flatMap_um_lado'])
```

**def** `TGLExt.AsClassesDeSchaefer.negativos`

> [DEF] Os lados negativos de uma cláusula, com repetição.

```lean
def negativos (C : List (ℕ × Bool)) : List (ℕ × Bool) := C.filter (fun p => !p.2)
```

**def** `TGLExt.AsClassesDeSchaefer.EHornDual`

> [DEF] Horn dual: toda cláusula tem no máximo um lado negativo.

```lean
def EHornDual (f : FormulaCrua) : Prop := ∀ C ∈ f, (negativos C).length ≤ 1
```

**theorem** `TGLExt.AsClassesDeSchaefer.positivos_do_espelho` (proof elided · prova elidida)

> No espelho, os positivos contam os negativos.

```lean
theorem positivos_do_espelho (C : List (ℕ × Bool)) :
    (positivos (C.map espelhaLado)).length = (negativos C).length := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.eHornDual_iff` (proof elided · prova elidida)

> Horn dual é Horn no espelho.

```lean
theorem eHornDual_iff (f : FormulaCrua) : EHornDual f ↔ EHorn (espelha f) := …
```

**def** `TGLExt.AsClassesDeSchaefer.eHornDualBit`

> [DEF] O bit de Horn dual: o bit de Horn no espelho.

```lean
def eHornDualBit (f : FormulaCrua) : Bool := eHornBit (espelha f)
```

**theorem** `TGLExt.AsClassesDeSchaefer.eHornDualBit_eq_true` (proof elided · prova elidida)

```lean
theorem eHornDualBit_eq_true (f : FormulaCrua) : eHornDualBit f = true ↔ EHornDual f := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.o_bit_de_horn_dual_tem_maquina` (proof elided · prova elidida)

> O bit de Horn dual tem TM2 polinomial: o espelho e a passada da classe de Horn.

```lean
theorem o_bit_de_horn_dual_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida eHornDualBit) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.horn_dual_na_maquina_padrao` (proof elided · prova elidida)

> ★ HORN DUAL NA MÁQUINA PADRÃO: uma TM2 polinomial, recebendo só a fórmula, escreve o bit SAT
>     certo em toda fórmula de Horn dual (Horn no espelho).

```lean
theorem horn_dual_na_maquina_padrao : DecideNaFitaEm EHornDual := …
```

**def** `TGLExt.AsClassesDeSchaefer.UmValida`

> [DEF] 1-válida: toda cláusula tem um lado positivo.

```lean
def UmValida (f : FormulaCrua) : Prop := ∀ C ∈ f, positivos C ≠ []
```

**def** `TGLExt.AsClassesDeSchaefer.ZeroValida`

> [DEF] 0-válida: toda cláusula tem um lado negativo.

```lean
def ZeroValida (f : FormulaCrua) : Prop := ∀ C ∈ f, negativos C ≠ []
```

**theorem** `TGLExt.AsClassesDeSchaefer.umValida_tem_nome` (proof elided · prova elidida)

> A 1-válida tem Nome: a leitura em que toda letra é verdadeira.

```lean
theorem umValida_tem_nome {f : FormulaCrua} (h : UmValida f) : SATcru f := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.zeroValida_iff` (proof elided · prova elidida)

> No espelho, a 0-válida é 1-válida.

```lean
theorem zeroValida_iff (f : FormulaCrua) : ZeroValida f ↔ UmValida (espelha f) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.zeroValida_tem_nome` (proof elided · prova elidida)

> A 0-válida tem Nome: a leitura em que toda letra é falsa.

```lean
theorem zeroValida_tem_nome {f : FormulaCrua} (h : ZeroValida f) : SATcru f := …
```

**def** `TGLExt.AsClassesDeSchaefer.ladoComprimido`

> [DEF] A compressão de um lado: o positivo vira `x₀`, o negativo some.

```lean
def ladoComprimido (p : ℕ × Bool) : List (ℕ × Bool) := if p.2 then [(0, true)] else []
```

**def** `TGLExt.AsClassesDeSchaefer.comprime`

> [DEF] A compressão da fórmula.

```lean
def comprime (f : FormulaCrua) : FormulaCrua := f.map (List.flatMap ladoComprimido)
```

**def** `TGLExt.AsClassesDeSchaefer.corpoDaCompressao`

> [DEF] O corpo da compressão: `litT` fica, `litF` e os ticks somem.

```lean
def corpoDaCompressao : LoopBody Simbolo Simbolo where
  emit
    | .litF => []
    | .tick => []
    | s => [s]
  cost _ := 1
  emit_length_le_cost s := by cases s <;> simp
```

**theorem** `TGLExt.AsClassesDeSchaefer.lado_na_compressao` (proof elided · prova elidida)

> Na fita, a compressão de um lado.

```lean
theorem lado_na_compressao (p : ℕ × Bool) :
    (codificaLiteral p).flatMap corpoDaCompressao.emit =
      (ladoComprimido p).flatMap codificaLiteral := …
```

**def** `TGLExt.AsClassesDeSchaefer.aCompressaoNaFita`

> A compressão na fita.

```lean
noncomputable def aCompressaoNaFita :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula comprime :=
  aMaquinaDoCorpo corpoDaCompressao ladoComprimido lado_na_compressao rfl rfl rfl
```

**theorem** `TGLExt.AsClassesDeSchaefer.comprimida_vazia_iff` (proof elided · prova elidida)

> A cláusula comprimida é vazia exatamente quando a cláusula não tem positivo.

```lean
theorem comprimida_vazia_iff (C : List (ℕ × Bool)) :
    C.flatMap ladoComprimido = [] ↔ positivos C = [] := …
```

**def** `TGLExt.AsClassesDeSchaefer.umValidaBit`

> [DEF] O bit da 1-válida: nenhuma cláusula comprimida é vazia.

```lean
def umValidaBit (f : FormulaCrua) : Bool := !(temVazia (comprime f))
```

**theorem** `TGLExt.AsClassesDeSchaefer.umValidaBit_eq_true` (proof elided · prova elidida)

```lean
theorem umValidaBit_eq_true (f : FormulaCrua) : umValidaBit f = true ↔ UmValida f := …
```

**def** `TGLExt.AsClassesDeSchaefer.zeroValidaBit`

> [DEF] O bit da 0-válida: o bit da 1-válida no espelho.

```lean
def zeroValidaBit (f : FormulaCrua) : Bool := umValidaBit (espelha f)
```

**theorem** `TGLExt.AsClassesDeSchaefer.zeroValidaBit_eq_true` (proof elided · prova elidida)

```lean
theorem zeroValidaBit_eq_true (f : FormulaCrua) : zeroValidaBit f = true ↔ ZeroValida f := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.o_bit_da_umValida_tem_maquina` (proof elided · prova elidida)

> O bit da 1-válida tem TM2 polinomial: a compressão e a passada da cláusula vazia.

```lean
theorem o_bit_da_umValida_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida umValidaBit) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.o_bit_da_zeroValida_tem_maquina` (proof elided · prova elidida)

> O bit da 0-válida tem TM2 polinomial.

```lean
theorem o_bit_da_zeroValida_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida zeroValidaBit) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.as_validas_na_fita` (proof elided · prova elidida)

> ★ AS VÁLIDAS NA FITA: as 1-válidas e as 0-válidas somam a toda classe decidida na fita.

```lean
theorem as_validas_na_fita {S : FormulaCrua → Prop} (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ UmValida f ∨ ZeroValida f) := …
```

**def** `TGLExt.AsClassesDeSchaefer.CincoClassesDeSchaefer`

> [DEF] As cinco classes de Schaefer decididas aqui: setas (2-SAT), Horn, Horn dual, 1-válida,
>     0-válida.

```lean
def CincoClassesDeSchaefer (f : FormulaCrua) : Prop :=
  AsSetas f ∨ EHorn f ∨ EHornDual f ∨ UmValida f ∨ ZeroValida f
```

**theorem** `TGLExt.AsClassesDeSchaefer.as_classes_de_schaefer_e_o_pombo_numa_so_maquina` (proof elided · prova elidida)

> ★★ AS CLASSES DE SCHAEFER E O POMBO NUMA SÓ MÁQUINA: uma só TM2 polinomial, recebendo só a
>     fórmula, escreve o bit SAT certo em toda fórmula das setas, de Horn, de Horn dual, 1-válida,
>     0-válida ou do pombo canônico.

```lean
theorem as_classes_de_schaefer_e_o_pombo_numa_so_maquina :
    DecideNaFitaEm (fun f => CincoClassesDeSchaefer f ∨ OPombo f) := …
```

**def** `TGLExt.AsClassesDeSchaefer.exemploHornDual`

> [DEF] Um exemplo de Horn dual: `(x₀ ∨ x₁ ∨ ¬x₂) ∧ ¬x₃ ∧ x₄`.

```lean
def exemploHornDual : FormulaCrua := [[(0, true), (1, true), (2, false)], [(3, false)], [(4, true)]]
```

**theorem** `TGLExt.AsClassesDeSchaefer.o_espelho_acrescenta` (proof elided · prova elidida)

> O espelho acrescenta: o exemplo é Horn dual e não é das setas, de Horn, 1-válido, 0-válido nem
>     do pombo canônico.

```lean
theorem o_espelho_acrescenta :
    EHornDual exemploHornDual ∧ ¬ AsSetas exemploHornDual ∧ ¬ EHorn exemploHornDual ∧
      ¬ UmValida exemploHornDual ∧ ¬ ZeroValida exemploHornDual ∧ ¬ OPombo exemploHornDual := …
```

**def** `TGLExt.AsClassesDeSchaefer.ClausulaAfim`

> [DEF] Cláusula afim: tautológica, ou com todos os lados iguais.

```lean
def ClausulaAfim (C : List (ℕ × Bool)) : Prop := Tautologica C ∨ ∃ p, ∀ q ∈ C, q = p
```

**def** `TGLExt.AsClassesDeSchaefer.EAfim`

> [DEF] A classe afim de Schaefer lida em cláusulas: toda cláusula é afim.

```lean
def EAfim (f : FormulaCrua) : Prop := ∀ C ∈ f, ClausulaAfim C
```

**def** `TGLExt.AsClassesDeSchaefer.SeisClassesDeSchaefer`

> [DEF] As seis classes de Schaefer.

```lean
def SeisClassesDeSchaefer (f : FormulaCrua) : Prop := CincoClassesDeSchaefer f ∨ EAfim f
```

**def** `TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer`

> [DEF] A tautologia de cinco lados `x₀ ∨ x₁ ∨ ¬x₀ ∨ ¬x₁ ∨ ¬x₁`.

```lean
def tautologiaDeSchaefer : List (ℕ × Bool) := [(0, true), (1, true), (0, false), (1, false), (1, false)]
```

**def** `TGLExt.AsClassesDeSchaefer.prefixoDaFuga`

> [DEF] As quatro cláusulas da fuga: a tautologia, `x₀`, `¬x₁` e `x₂ ∨ x₃`.

```lean
def prefixoDaFuga : FormulaCrua := [tautologiaDeSchaefer, [(0, true)], [(1, false)], [(2, true), (3, true)]]
```

**def** `TGLExt.AsClassesDeSchaefer.fugaDeSchaefer`

> [DEF] A fuga de Schaefer: as letras sobem quatro casas e as quatro cláusulas vão à frente.

```lean
def fugaDeSchaefer (f : FormulaCrua) : FormulaCrua := prefixoDaFuga ++ desloca 4 f
```

**def** `TGLExt.AsClassesDeSchaefer.leituraDaFuga`

> [DEF] A leitura das letras novas: `x₀` e `x₂` verdadeiras, `x₁` e `x₃` falsas, e a leitura
>     dada nas letras que subiram.

```lean
def leituraDaFuga (y : ℕ → Bool) (i : ℕ) : Bool :=
  if i < 4 then (i == 0 || i == 2) else y (i - 4)
```

**theorem** `TGLExt.AsClassesDeSchaefer.leituraDaFuga_sobe` (proof elided · prova elidida)

```lean
theorem leituraDaFuga_sobe (y : ℕ → Bool) (j : ℕ) : leituraDaFuga y (4 + j) = y j := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.satcru_fugaDeSchaefer` (proof elided · prova elidida)

> ★ A fuga não muda quem tem Nome.

```lean
theorem satcru_fugaDeSchaefer (f : FormulaCrua) : SATcru (fugaDeSchaefer f) ↔ SATcru f := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.decideSAT_fugaDeSchaefer` (proof elided · prova elidida)

```lean
theorem decideSAT_fugaDeSchaefer (f : FormulaCrua) :
    decideSAT (fugaDeSchaefer f) = decideSAT f := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.a_fuga_de_schaefer_tem_maquina` (proof elided · prova elidida)

> ★ A FUGA NA FITA: `fugaDeSchaefer` tem TM2 polinomial (a subida e quatro cláusulas à frente).

```lean
theorem a_fuga_de_schaefer_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula fugaDeSchaefer) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.a_clausula_de_duas_letras_nao_e_afim` (proof elided · prova elidida)

> `x₂ ∨ x₃` não é afim: não é tautológica e tem dois lados diferentes.

```lean
theorem a_clausula_de_duas_letras_nao_e_afim : ¬ ClausulaAfim [(2, true), (3, true)] := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.a_fuga_escapa_de_schaefer` (proof elided · prova elidida)

> ★ A FUGA ESCAPA DE SCHAEFER: nenhuma fórmula fugida é das seis classes de Schaefer nem do pombo
>     canônico.

```lean
theorem a_fuga_escapa_de_schaefer (f : FormulaCrua) :
    ¬ (SeisClassesDeSchaefer (fugaDeSchaefer f) ∨ OPombo (fugaDeSchaefer f)) := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.fora_de_schaefer_e_do_pombo_e_a_fronteira` (proof elided · prova elidida)

> ★★ FORA DE SCHAEFER E DO POMBO É A FRONTEIRA: uma TM2 polinomial que escreva o bit SAT certo em
>     toda fórmula fora das seis classes de Schaefer e do pombo canônico existe se e só se
>     `AFronteira`.

```lean
theorem fora_de_schaefer_e_do_pombo_e_a_fronteira :
    AFronteiraForaDe (fun f => SeisClassesDeSchaefer f ∨ OPombo f) ↔ AFronteira := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.o_resto_de_schaefer_e_a_fronteira` (proof elided · prova elidida)

> ★ O RESTO DE SCHAEFER É A FRONTEIRA: decidir na fita o complemento das seis classes e do pombo
>     é `AFronteira`.

```lean
theorem o_resto_de_schaefer_e_a_fronteira :
    DecideNaFitaEm (fun f => ¬ (SeisClassesDeSchaefer f ∨ OPombo f)) ↔ AFronteira := …
```

**theorem** `TGLExt.AsClassesDeSchaefer.fora_das_cinco_e_do_pombo_e_a_fronteira` (proof elided · prova elidida)

> A soma das cinco classes e do pombo, decidida numa só máquina, também não move a fronteira.

```lean
theorem fora_das_cinco_e_do_pombo_e_a_fronteira :
    AFronteiraForaDe (fun f => CincoClassesDeSchaefer f ∨ OPombo f) ↔ AFronteira := …
```

### `TGLExt.AsDuasAssinaturas` · v421 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsDuasAssinaturas.lean)

> # As duas assinaturas escrevem o mesmo setor do campo de fronteira
>
> `TGLExt.ALagrangianaCompletaEmH4` escreve a métrica de Minkowski como `eta = diag(−1, 1, 1, 1)` e o
> termo cinético de `Ψ` com sinal `−`. Aqui `etaMais = diag(1, −1, −1, −1)`, com a mesma moldura `e`:
>
> * `etaMais_eq_neg_eta`: `etaMais = −eta`.
> * `gInvMais_eq_neg`: `gInvMais q μ ν = −gInv q μ ν`.
> * `um_indice_levantado_troca_o_sinal`: `∑ μ ν, gInvMais q μ ν · T μ ν = −∑ μ ν, gInv q μ ν · T μ ν`.
> * `dois_indices_levantados_nao_trocam`: `quadradoMais q T = quadrado q T`.
> * ★ `o_cinetico_nas_duas_assinaturas`: o termo cinético de `Ψ` com sinal `+` e `etaMais` é o
>   termo com sinal `−` e `eta`.
> * ★ `o_campo_nas_duas_assinaturas`: `LCampoMais a q = LCampo a q`.
>
> `raizG q = |det e|⁻¹` não usa a métrica de Minkowski e é a mesma nas duas escritas.
> O escalar de Ricci `q.R` é dado do ponto: este módulo não o toca. Com o mesmo tensor de Riemann,
> o escalar de Ricci troca de sinal quando a métrica troca de sinal [KNOWN]; o sinal do setor
> gravitacional em cada assinatura fica com essa convenção. Sem sorry, sem axiom.

**def** `TGLExt.AsDuasAssinaturas.etaMais`

> [DEF] A métrica de Minkowski `(+, −, −, −)`.

```lean
def etaMais : Matrix (Fin 4) (Fin 4) ℝ := diagonal ![1, -1, -1, -1]
```

**theorem** `TGLExt.AsDuasAssinaturas.etaMais_eq_neg_eta` (proof elided · prova elidida)

> `etaMais = −eta`.

```lean
theorem etaMais_eq_neg_eta : etaMais = -eta := …
```

**def** `TGLExt.AsDuasAssinaturas.gInvMais`

> [DEF] A métrica inversa `g₊^{μν} = e^μ_a η₊^{ab} e^ν_b`, com a mesma moldura.

```lean
def gInvMais (q : Campos N d) (μ ν : Fin 4) : ℝ := ∑ a, q.e μ a * etaMais a a * q.e ν a
```

**theorem** `TGLExt.AsDuasAssinaturas.gInvMais_eq_neg` (proof elided · prova elidida)

> Com a mesma moldura, `gInvMais q μ ν = −gInv q μ ν`.

```lean
theorem gInvMais_eq_neg (q : Campos N d) (μ ν : Fin 4) : gInvMais q μ ν = -gInv q μ ν := …
```

**theorem** `TGLExt.AsDuasAssinaturas.um_indice_levantado_troca_o_sinal` (proof elided · prova elidida)

> Uma contração com um índice levantado troca de sinal com a assinatura.

```lean
theorem um_indice_levantado_troca_o_sinal (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) :
    ∑ μ, ∑ ν, gInvMais q μ ν * T μ ν = -∑ μ, ∑ ν, gInv q μ ν * T μ ν := …
```

**def** `TGLExt.AsDuasAssinaturas.quadradoMais`

> [DEF] `T_{μν} T^{μν}` com a métrica inversa `gInvMais`.

```lean
def quadradoMais (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) : ℝ :=
  ∑ μ, ∑ ν, ∑ μ', ∑ ν', gInvMais q μ μ' * gInvMais q ν ν' * T μ ν * T μ' ν'
```

**theorem** `TGLExt.AsDuasAssinaturas.dois_indices_levantados_nao_trocam` (proof elided · prova elidida)

> Uma contração com dois índices levantados é a mesma nas duas assinaturas.

```lean
theorem dois_indices_levantados_nao_trocam (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) :
    quadradoMais q T = quadrado q T := …
```

**theorem** `TGLExt.AsDuasAssinaturas.o_cinetico_nas_duas_assinaturas` (proof elided · prova elidida)

> ★ O termo cinético de `Ψ` com sinal `+` em `(+, −, −, −)` é o termo com sinal `−` em
>     `(−, +, +, +)`.

```lean
theorem o_cinetico_nas_duas_assinaturas (q : Campos N d) :
    ∑ μ, ∑ ν, gInvMais q μ ν * prod (q.dPsi μ) (q.dPsi ν)
      = -∑ μ, ∑ ν, gInv q μ ν * prod (q.dPsi μ) (q.dPsi ν) := …
```

**def** `TGLExt.AsDuasAssinaturas.LCampoMais`

> [DEF] O setor do campo de fronteira em `(+, −, −, −)`:
>     `−¼Φ² + g₊^{μν}Re⟨∇_μΨ, ∇_νΨ⟩ − m²|Ψ|² − betatgl·⟨Ψ, KΨ⟩`.

```lean
noncomputable def LCampoMais (a : Acao d) (q : Campos N d) : ℝ :=
  -(1 / 4) * quadradoMais q (Phi q) + ∑ μ, ∑ ν, gInvMais q μ ν * prod (q.dPsi μ) (q.dPsi ν)
    - a.mPsi ^ 2 * prod q.Psi q.Psi - a.betatgl * media a.K q.Psi
```

**theorem** `TGLExt.AsDuasAssinaturas.o_campo_nas_duas_assinaturas` (proof elided · prova elidida)

> ★ As duas escritas do setor do campo de fronteira são a mesma função dos campos.

```lean
theorem o_campo_nas_duas_assinaturas (a : Acao d) (q : Campos N d) :
    LCampoMais a q = LCampo a q := …
```

### `TGLExt.AsDuasOrdensNoTempoModular` · v421 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsDuasOrdensNoTempoModular.lean)

> # As duas ordens no tempo modular, num só objeto
>
> Em `ATorcaoEACurvaturaPeloCociclo` o parâmetro das ordens é o deslocamento. Aqui é o próprio tempo
> modular `t` do cociclo, como em E8 e E11.
>
> O objeto é um só: a volta fechada `W(s,t)` de quatro arcos, cada arco sendo o elo da conexão levantada vezes o cociclo de
> Connes `[Dτ : Dρ]_t` do traço ao estado da perna daquele lado. As pernas são de Clifford (`P_a P_b + P_b P_a = 2δ_ab`), o que
> permite levantar a conexão a `S(ω) = ¼ Σ ω_ab P_a P_b`.
>
> * ★★★★★ `a_volta_do_cociclo_transportado`: `W(s,t) = 1 + s²·F(t) + o(s²)`, com
>   `F(t) = S(R) + i t·K(T) − t²·[K_u, K_w]`.
> * ★★★★★ `o_gerador_da_volta_e_a_torcao`: o gerador em `t` da forma `F` da 2ª ordem da volta é o
>   relógio da torção de Cartan.
> * ★★★★★ `a_segunda_ordem_em_t_e_a_curvatura`: num ponto e num plano, com a conexão antissimétrica
>   perto do ponto e `t ≠ 0`, a volta fecha em `±t` (a identidade da cadeia do estado global) se e
>   só se `T = 0` e `R(u,w) = 4t²·(e_u ∧ e_w)`. Quando a volta fecha, a curvatura da conexão nesse
>   plano é a 2ª ordem em `t`.
> * `leituraDeH4`: a leitura de Clifford é habitada em `H₄ = ℂ² ⊗ ℂ²`.
>
> ## A 1ª ordem e a 2ª ordem em `t`
>
> Em `t`, a 1ª ordem de `F` é a torção sem condição. A 2ª ordem em `t` é sempre o comutador dos
> relógios; ela é a curvatura da conexão no plano exatamente quando a volta fecha, e então essa
> curvatura é `4t²·(e_u ∧ e_w)`. Para uma geometria qualquer a curvatura inteira é a 2ª ordem no
> deslocamento (`ATorcaoEACurvaturaPeloCociclo`). Como os quatro relógios são hermitianos e a
> conexão é antissimétrica, a moldura aqui é euclidiana; a assinatura de Lorentz entra pela
> condição `DeLorentz` de `ATetradaEAConexaoDeSpin`.
>
> Sem sorry, sem axioma além do trio.

**structure** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford`

> [DEF] LEITURA DE CLIFFORD: quatro relógios hermitianos que anticomutam e têm quadrado `1`.

```lean
structure LeituraDeClifford (n : Type) [Fintype n] [DecidableEq n] extends Leitura n where
  clifford : ∀ a b, P a * P b + P b * P a = (if a = b then (2:ℝ) else 0) • (1 : Matrix n n ℂ)
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.levanta`

> [DEF] O LEVANTAMENTO `S(A) = ¼ Σ_{ab} A_{ab} P_a P_b`.

```lean
def levanta : Tensor4 →ₗ[ℝ] Matrix n n ℂ where
  toFun A := (1 / 4 : ℝ) • ∑ a, ∑ b, A a b • (L.P a * L.P b)
  map_add' A B := by simp only [Matrix.add_apply, add_smul, Finset.sum_add_distrib, smul_add]
  map_smul' r A := by
    simp only [Matrix.smul_apply, smul_eq_mul, mul_smul, ← Finset.smul_sum, RingHom.id_apply]
    rw [smul_comm]
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.levanta_apply` (proof elided · prova elidida)

```lean
theorem levanta_apply (A : Tensor4) : L.levanta A = (1 / 4 : ℝ) • ∑ a, ∑ b, A a b • (L.P a * L.P b) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.perna_relogio` (proof elided · prova elidida)

```lean
theorem perna_relogio (a : Fin 4) (c : Coordinate4) :
    L.P a * L.relogio c + L.relogio c * L.P a = (2 * c a) • (1 : Matrix n n ℂ) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.comuta_par` (proof elided · prova elidida)

```lean
theorem comuta_par (a b : Fin 4) (c : Coordinate4) :
    L.P a * L.P b * L.relogio c - L.relogio c * (L.P a * L.P b) = (2 * c b) • L.P a - (2 * c a) • L.P b := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.levanta_age` (proof elided · prova elidida)

> ★★★ O LEVANTAMENTO AGE COMO A CONEXÃO: `[S(A), K(c)] = K(A c)`, `A` antissimétrica.

```lean
theorem levanta_age (A : Tensor4) (hA : Aᵀ = -A) (c : Coordinate4) :
    L.levanta A * L.relogio c - L.relogio c * L.levanta A = L.relogio (A *ᵥ c) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.o_comutador_dos_relogios` (proof elided · prova elidida)

> ★★ O COMUTADOR DOS RELÓGIOS É UM LEVANTAMENTO: `[K(c), K(d)] = 4·S(c dᵀ − d cᵀ)`.

```lean
theorem o_comutador_dos_relogios (c d : Coordinate4) :
    L.relogio c * L.relogio d - L.relogio d * L.relogio c =
      (4:ℝ) • L.levanta (Matrix.vecMulVec c d - Matrix.vecMulVec d c) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.levanta_injetivo` (proof elided · prova elidida)

```lean
theorem levanta_injetivo (A : Tensor4) (hA : Aᵀ = -A) (h : L.levanta A = 0) : A = 0 := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.LeituraDeClifford.levanta_comutador` (proof elided · prova elidida)

> ★★ O LEVANTAMENTO GUARDA O COMUTADOR: `S([A,B]) = [S(A), S(B)]`.

```lean
theorem levanta_comutador (A B : Tensor4) (hA : Aᵀ = -A) :
    L.levanta (A * B - B * A) = L.levanta A * L.levanta B - L.levanta B * L.levanta A := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.jato_da_volta_vestida` (proof elided · prova elidida)

> A volta de quatro lados com dois fatores por lado (elo e cociclo), até a segunda ordem.

```lean
theorem jato_da_volta_vestida {A : Type*} [NormedRing A] [NormedAlgebra ℝ A] [CompleteSpace A]
    {Wu Ww Nu Nw : ℝ → A} {Wu' Ww' Nu' Nw' : A} (h1 : HasDerivAt Wu Wu' 0) (h2 : HasDerivAt Ww Ww' 0)
    (h3 : HasDerivAt Nu Nu' 0) (h4 : HasDerivAt Nw Nw' 0) :
    Jato (fun s : ℝ =>
      (NormedSpace.exp (s • Wu 0) * NormedSpace.exp (s • Nu 0)) *
      (NormedSpace.exp (s • Ww s) * NormedSpace.exp (s • Nw s)) *
      (NormedSpace.exp (-(s • Nu s)) * NormedSpace.exp (-(s • Wu s))) *
      (NormedSpace.exp (-(s • Nw 0)) * NormedSpace.exp (-(s • Ww 0)))) 1 0
      (Ww' + Nw' - (Wu' + Nu') + (Wu 0 + Nu 0) * (Ww 0 + Nw 0) - (Ww 0 + Nw 0) * (Wu 0 + Nu 0)) := …
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.arco`

> [DEF] O ARCO: o elo da conexão levantada vezes o cociclo de Connes `[Dτ : Dρ]_t` do traço `τ` ao estado da perna `u`
> de lado `s`, tudo no ponto `y`.

```lean
def arco (E : TensorField4) (ω : ConnectionField4) (y u : Coordinate4) (s t : ℝ) : Matrix n n ℂ :=
  NormedSpace.exp (s • L.levanta (conexaoEm ω u y)) * L.cociclo 0 (s • (E y *ᵥ u)) t
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.arcoDeVolta`

> [DEF] O ARCO DE VOLTA, na ordem contrária.

```lean
def arcoDeVolta (E : TensorField4) (ω : ConnectionField4) (y u : Coordinate4) (s t : ℝ) : Matrix n n ℂ :=
  L.cociclo (s • (E y *ᵥ u)) 0 t * NormedSpace.exp (-(s • L.levanta (conexaoEm ω u y)))
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.voltaDoCociclo`

> [DEF] A VOLTA DO COCICLO TRANSPORTADO no paralelogramo de lado `s`, no tempo modular `t`.

```lean
def voltaDoCociclo (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s t : ℝ) : Matrix n n ℂ :=
  arco L E ω x u s t * arco L E ω (x + s • u) w s t * arcoDeVolta L E ω (x + s • w) u s t *
    arcoDeVolta L E ω x w s t
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.estado_zero` (proof elided · prova elidida)

```lean
theorem estado_zero (K : Leitura n) : K.estado 0 = 1 := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.logRho_estado'` (proof elided · prova elidida)

```lean
theorem logRho_estado' (K : Leitura n) (c : Coordinate4) : logRho (K.estado c) = -(K.relogio c) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.cociclo_do_traco` (proof elided · prova elidida)

```lean
theorem cociclo_do_traco (K : Leitura n) (c : Coordinate4) (s t : ℝ) :
    K.cociclo 0 (s • c) t = NormedSpace.exp (s • (((t : ℂ) * Complex.I) • K.relogio c)) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.cociclo_ao_traco` (proof elided · prova elidida)

```lean
theorem cociclo_ao_traco (K : Leitura n) (c : Coordinate4) (s t : ℝ) :
    K.cociclo (s • c) 0 t = NormedSpace.exp (-(s • (((t : ℂ) * Complex.I) • K.relogio c))) := …
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.formaDaVolta`

> [DEF] A FORMA DA VOLTA no tempo modular `t`:
> `F(t) = S(R(u,w)) + i t·K(T(u,w)) − t²·[K(E u), K(E w)]`.

```lean
def formaDaVolta (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (t : ℝ) : Matrix n n ℂ :=
  L.levanta (curvatura ω x u w) + ((t : ℂ) * Complex.I) • L.relogio (torcao E ω x u w) -
    ((t : ℂ) ^ 2) • (L.relogio (E x *ᵥ u) * L.relogio (E x *ᵥ w) - L.relogio (E x *ᵥ w) * L.relogio (E x *ᵥ u))
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.a_volta_do_cociclo_transportado` (proof elided · prova elidida)

> ★★★★★ **A VOLTA DO COCICLO TRANSPORTADO.** Num paralelogramo de lado `s`, o produto dos cociclos de Connes
> transportados é `1 + s²·F(t) + o(s²)`, com `F(t) = S(R) + i t·K(T) − t²·[K_u, K_w]`: num só objeto, a primeira ordem em `t` é
> a torção de Cartan.

```lean
theorem a_volta_do_cociclo_transportado (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ μ, (ω x μ)ᵀ = -ω x μ) (t : ℝ) :
    Jato (fun s => voltaDoCociclo L E ω x u w s t) 1 0 (formaDaVolta L E ω x u w t) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.as_tres_ordens` (proof elided · prova elidida)

> ★★★★ AS TRÊS ORDENS NO TEMPO MODULAR: a forma da volta é `S(R) + t·(i·K(T)) − t²·[K_u, K_w]`.

```lean
theorem as_tres_ordens (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    Jato (formaDaVolta L E ω x u w) (L.levanta (curvatura ω x u w))
      (Complex.I • L.relogio (torcao E ω x u w))
      (-(L.relogio (E x *ᵥ u) * L.relogio (E x *ᵥ w) - L.relogio (E x *ᵥ w) * L.relogio (E x *ᵥ u))) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.o_gerador_da_volta_e_a_torcao` (proof elided · prova elidida)

> ★★★★★ **EM `t`, A PRIMEIRA ORDEM É SEMPRE A TORÇÃO**: o gerador em `t` da forma `F` (a 2ª ordem
> no lado da volta do cociclo transportado, `formaDaVolta`) é o relógio da torção de Cartan.

```lean
theorem o_gerador_da_volta_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    gerador (formaDaVolta L E ω x u w) = L.relogio (torcao E ω x u w) := …
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.Fecha`

> [DEF] A VOLTA FECHA no tempo modular `t`, até a segunda ordem no lado: é a identidade da cadeia, a do estado global.

```lean
def Fecha (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (t : ℝ) : Prop :=
  Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (voltaDoCociclo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.fecha_sse` (proof elided · prova elidida)

```lean
theorem fecha_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ μ, (ω x μ)ᵀ = -ω x μ) (t : ℝ) :
    Fecha L E ω x u w t ↔ formaDaVolta L E ω x u w t = 0 := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.a_volta_fecha_sse` (proof elided · prova elidida)

> ★★★★ A VOLTA FECHA EM `±t` SE E SÓ SE a primeira ordem é nula e a curvatura é a segunda ordem:
> `S(R(u,w)) = t²·[K_u, K_w]`.

```lean
theorem a_volta_fecha_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ μ, (ω x μ)ᵀ = -ω x μ) {t : ℝ} (ht : t ≠ 0) :
    (Fecha L E ω x u w t ∧ Fecha L E ω x u w (-t)) ↔
      torcao E ω x u w = 0 ∧ L.levanta (curvatura ω x u w) =
        (t ^ 2) • (L.relogio (E x *ᵥ u) * L.relogio (E x *ᵥ w) - L.relogio (E x *ᵥ w) * L.relogio (E x *ᵥ u)) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.curvatura_antissimetrica` (proof elided · prova elidida)

> A curvatura de uma conexão antissimétrica é antissimétrica.

```lean
theorem curvatura_antissimetrica (ω : ConnectionField4) (x u w : Coordinate4)
    (hA : ∀ᶠ y in 𝓝 x, ∀ μ, (ω y μ)ᵀ = -ω y μ) : (curvatura ω x u w)ᵀ = -curvatura ω x u w := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.a_segunda_ordem_em_t_e_a_curvatura` (proof elided · prova elidida)

> ★★★★★ **EM `t`, A SEGUNDA ORDEM É A CURVATURA QUANDO A VOLTA FECHA.** Num ponto e num plano
> `(u, w)`, com a tétrada e a conexão deriváveis no ponto, a conexão antissimétrica perto dele e
> `t ≠ 0`, o cociclo transportado fecha em `±t` se e só se a torção é nula e a curvatura da conexão
> é `R(u,w) = 4t²·(e_u ∧ e_w)`. Leitura [ONTO]: é a curvatura constante `4t²`, a da esfera de raio
> `1/(2|t|)`, a seção euclidiana de de Sitter.

```lean
theorem a_segunda_ordem_em_t_e_a_curvatura (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ᶠ y in 𝓝 x, ∀ μ, (ω y μ)ᵀ = -ω y μ)
    {t : ℝ} (ht : t ≠ 0) :
    (Fecha L E ω x u w t ∧ Fecha L E ω x u w (-t)) ↔
      torcao E ω x u w = 0 ∧ curvatura ω x u w =
        (4 * t ^ 2) • (Matrix.vecMulVec (E x *ᵥ u) (E x *ᵥ w) - Matrix.vecMulVec (E x *ᵥ w) (E x *ᵥ u)) := …
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.deClifford`

> Quatro matrizes hermitianas de Clifford formam uma leitura: a independência é consequência.

```lean
def deClifford [Nonempty n] (P : Fin 4 → Matrix n n ℂ) (herm : ∀ a, (P a).IsHermitian)
    (cl : ∀ a b, P a * P b + P b * P a = (if a = b then (2:ℝ) else 0) • (1 : Matrix n n ℂ)) :
    LeituraDeClifford n where …
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.s1`

> As três matrizes de Pauli.

```lean
def s1 : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.s2`

```lean
@[inherit_doc s1] def s2 : Matrix (Fin 2) (Fin 2) ℂ := !![0, -Complex.I; Complex.I, 0]
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.s3`

```lean
@[inherit_doc s1] def s3 : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.pauli_herm` (proof elided · prova elidida)

```lean
theorem pauli_herm : s1ᴴ = s1 ∧ s2ᴴ = s2 ∧ s3ᴴ = s3 := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.pauli_quadrado` (proof elided · prova elidida)

```lean
theorem pauli_quadrado : s1 * s1 = 1 ∧ s2 * s2 = 1 ∧ s3 * s3 = 1 := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.pauli_anticomuta` (proof elided · prova elidida)

```lean
theorem pauli_anticomuta : s2 * s1 = -(s1 * s2) ∧ s3 * s1 = -(s1 * s3) ∧ s3 * s2 = -(s2 * s3) := …
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.duplo`

> [DEF] O produto de Kronecker em `ℂ² ⊗ ℂ²`.

```lean
def duplo (A B : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ := Matrix.kronecker A B
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.duplo_mul` (proof elided · prova elidida)

```lean
theorem duplo_mul (A B C D : Matrix (Fin 2) (Fin 2) ℂ) : duplo A C * duplo B D = duplo (A * B) (C * D) := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.duplo_um` (proof elided · prova elidida)

```lean
theorem duplo_um : duplo 1 1 = 1 := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.duplo_menos` (proof elided · prova elidida)

```lean
theorem duplo_menos (A B : Matrix (Fin 2) (Fin 2) ℂ) : duplo (-A) B = -duplo A B ∧ duplo A (-B) = -duplo A B := …
```

**theorem** `TGLExt.AsDuasOrdensNoTempoModular.duplo_herm` (proof elided · prova elidida)

```lean
theorem duplo_herm (A B : Matrix (Fin 2) (Fin 2) ℂ) : (duplo A B)ᴴ = duplo Aᴴ Bᴴ := …
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.pernasDeH4`

> [DEF] As quatro pernas em `ℂ² ⊗ ℂ²`: `σ₁⊗1, σ₂⊗1, σ₃⊗σ₁, σ₃⊗σ₂`.

```lean
def pernasDeH4 : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  ![duplo s1 1, duplo s2 1, duplo s3 s1, duplo s3 s2]
```

**def** `TGLExt.AsDuasOrdensNoTempoModular.leituraDeH4`

> [DEF] A LEITURA EM `H₄`, um termo de `LeituraDeClifford`.

```lean
def leituraDeH4 : LeituraDeClifford (Fin 2 × Fin 2) :=
  deClifford pernasDeH4
    (by
      obtain ⟨h1, h2, h3⟩ := pauli_herm
      intro a
      unfold Matrix.IsHermitian
      fin_cases a <;> simp [pernasDeH4, duplo_herm, h1, h2, h3])
    (by
      obtain ⟨q1, q2, q3⟩ := pauli_quadrado
      obtain ⟨a1, a2, a3⟩ := pauli_anticomuta
      have d : (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) + 1 = (2:ℝ) • 1 := by module
      intro a b
      fin_cases a <;> fin_cases b <;>
        simp [pernasDeH4, duplo_mul, q1, q2, q3, a1, a2, a3, duplo_menos, duplo_um, d])
```

### `TGLExt.AsIgualdadesNaEliminacaoCanonica` · v421 · 42 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsIgualdadesNaEliminacaoCanonica.lean)

> # A eliminação canônica guarda 2ᵏ nomes nas igualdades xᵢ ↔ yᵢ
>
> Parede sobre a eliminação canônica do decisor (`TGLExt.ODAGDaEliminacao`), que simplifica
> constantes e ramos iguais (`eCanon`, `ouCanon`, `canon`, `eliminaListaCanonica`). Com a
> simplificação, a cláusula de `AEliminacaoSemSimplificar` sai linear; aqui se mostra que a
> simplificação não basta.
>
> A fórmula das igualdades tem 2k letras, x₀ … xₖ₋₁ (as primeiras) e y₀ … yₖ₋₁ (as últimas), e
> 2k cláusulas de largura 2: (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ). É 2-SAT e satisfazível. Eliminando as
> letras x na ordem em que vêm, cada palavra das x deixa o seu resíduo (as yᵢ fixadas) e nenhum
> deles é constante nem igual a outro: a simplificação não acha o que dobrar.
>
> * `restringe_comm`, `restringe_elimTodas`: a restrição comuta com a eliminação de outra letra.
> * `canon_restringe_canon`: simplificar antes de restringir não muda o resultado simplificado;
>   por isso `eliminaListaCanonica is d = canon (eliminaLista is d)` (lista não vazia).
> * `residuo_em_canon`: se nenhuma face da eliminação é constante e as duas faces diferem
>   (`Boa`), todo resíduo simplificado é subnome do DAG simplificado.
> * `boa_igualdades`: nas igualdades, eliminando só letras x, a condição vale.
> * ★ `a_eliminacao_canonica_das_igualdades_tem_dois_a_k_nomes`:
>   `2 ^ k ≤ (tabela (eliminaListaCanonica (letrasX k) (dagFormula (igualdades k)))).length`.
>
> Leitura: a condição `CotaPolinomialDosEstadosCompactadoCanonico` pede tabela
> polinomial para TODA lista de letras eliminadas. No DAG por termos, a lista das letras x já a
> nega, numa fórmula 2-SAT de 2k cláusulas. A mesma contagem para a tabela por IDs (com junção por
> suporte e compactação) não está provada aqui. Não é cota inferior para SAT: outra ordem
> (x₀, y₀, x₁, y₁, …) resolve as igualdades em tamanho linear; é parede da rota “eliminar na ordem
> dada e simplificar”. `AFronteira` segue aberta.

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.restringe_comm` (proof elided · prova elidida)

```lean
theorem restringe_comm (i j : Fin n) (hij : i ≠ j) (b c : Bool) (d : Dag n) :
    restringe i b (restringe j c d) = restringe j c (restringe i b d) := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.restringe_elimina` (proof elided · prova elidida)

```lean
theorem restringe_elimina (i j : Fin n) (hij : i ≠ j) (b : Bool) (d : Dag n) :
    restringe i b (elimina j d) = elimina j (restringe i b d) := …
```

**def** `TGLExt.AsIgualdadesNaEliminacaoCanonica.elimTodas`

> Eliminação com a primeira letra da lista por fora.

```lean
def elimTodas : List (Fin n) → Dag n → Dag n
  | [], d => d
  | i :: is, d => elimina i (elimTodas is d)
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.elimTodas_append_single` (proof elided · prova elidida)

```lean
theorem elimTodas_append_single (l : List (Fin n)) (i : Fin n) (d : Dag n) :
    elimTodas (l ++ [i]) d = elimTodas l (elimina i d) := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eliminaLista_eq_elimTodas` (proof elided · prova elidida)

```lean
theorem eliminaLista_eq_elimTodas (is : List (Fin n)) (d : Dag n) :
    eliminaLista is d = elimTodas is.reverse d := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.restringe_elimTodas` (proof elided · prova elidida)

```lean
theorem restringe_elimTodas (i : Fin n) (b : Bool) :
    ∀ (is : List (Fin n)), i ∉ is → ∀ d, restringe i b (elimTodas is d) = elimTodas is (restringe i b d)
  | [], _, _ => rfl
  | j :: is, h, d => by
      have hij : i ≠ j := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.avalia_elimTodas` (proof elided · prova elidida)

```lean
theorem avalia_elimTodas (is : List (Fin n)) (d : Dag n) (x : Fin n → Bool) :
    avalia x (elimTodas is d) = true ↔ ∃ y, concordaFora is x y ∧ avalia y d = true := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.avalia_restr` (proof elided · prova elidida)

```lean
theorem avalia_restr (ρ : Fin n → Option Bool) (x : Fin n → Bool) (d : Dag n) :
    avalia x (restr ρ d) = avalia (fun v => (ρ v).getD (x v)) d := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.restringe_restr` (proof elided · prova elidida)

```lean
theorem restringe_restr (ρ : Fin n → Option Bool) (i : Fin n) (b : Bool) (hi : ρ i = none)
    (d : Dag n) : restringe i b (restr ρ d) = restr (Function.update ρ i (some b)) d := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eCanon_falso_l` (proof elided · prova elidida)

```lean
theorem eCanon_falso_l (b : Dag n) : eCanon .falso b = .falso := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eCanon_falso_r` (proof elided · prova elidida)

```lean
theorem eCanon_falso_r (a : Dag n) : eCanon a .falso = .falso := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eCanon_verd_l` (proof elided · prova elidida)

```lean
theorem eCanon_verd_l (b : Dag n) : eCanon .verdadeiro b = b := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eCanon_verd_r` (proof elided · prova elidida)

```lean
theorem eCanon_verd_r (a : Dag n) : eCanon a .verdadeiro = a := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eCanon_self` (proof elided · prova elidida)

```lean
theorem eCanon_self (a : Dag n) : eCanon a a = a := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eCanon_ne` (proof elided · prova elidida)

```lean
theorem eCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro) (hb0 : b ≠ .falso)
    (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : eCanon a b = .e a b := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.ouCanon_verd_l` (proof elided · prova elidida)

```lean
theorem ouCanon_verd_l (b : Dag n) : ouCanon .verdadeiro b = .verdadeiro := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.ouCanon_verd_r` (proof elided · prova elidida)

```lean
theorem ouCanon_verd_r (a : Dag n) : ouCanon a .verdadeiro = .verdadeiro := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.ouCanon_falso_l` (proof elided · prova elidida)

```lean
theorem ouCanon_falso_l (b : Dag n) : ouCanon .falso b = b := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.ouCanon_falso_r` (proof elided · prova elidida)

```lean
theorem ouCanon_falso_r (a : Dag n) : ouCanon a .falso = a := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.ouCanon_self` (proof elided · prova elidida)

```lean
theorem ouCanon_self (a : Dag n) : ouCanon a a = a := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.ouCanon_ne` (proof elided · prova elidida)

```lean
theorem ouCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro) (hb0 : b ≠ .falso)
    (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : ouCanon a b = .ou a b := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.canon_restringe_eCanon` (proof elided · prova elidida)

```lean
theorem canon_restringe_eCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (eCanon A B)) =
      eCanon (canon (restringe i b A)) (canon (restringe i b B)) := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.canon_restringe_ouCanon` (proof elided · prova elidida)

```lean
theorem canon_restringe_ouCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (ouCanon A B)) =
      ouCanon (canon (restringe i b A)) (canon (restringe i b B)) := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.canon_restringe_canon` (proof elided · prova elidida)

> Simplificar antes de restringir não muda o resultado simplificado.

```lean
theorem canon_restringe_canon (i : Fin n) (b : Bool) (d : Dag n) :
    canon (restringe i b (canon d)) = canon (restringe i b d) := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eliminaCanon_canon` (proof elided · prova elidida)

```lean
theorem eliminaCanon_canon (i : Fin n) (d : Dag n) :
    eliminaCanon i (canon d) = eliminaCanon i d := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eliminaListaCanonica_de_canon`

```lean
theorem eliminaListaCanonica_de_canon :
    ∀ (is : List (Fin n)) (d : Dag n), eliminaListaCanonica is (canon d) = canon (eliminaLista is d)
  | [], _ => rfl
  | i :: is, d => by
      show eliminaListaCanonica is (eliminaCanon i (canon d)) = canon (eliminaLista is (elimina i d))
      rw [eliminaCanon_canon]
      exact eliminaListaCanonica_de_canon is (elimina i d)
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.eliminaListaCanonica_cons` (proof elided · prova elidida)

> Com ao menos uma letra, simplificar a cada passo é simplificar no fim.

```lean
theorem eliminaListaCanonica_cons (i : Fin n) (is : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (i :: is) d = canon (eliminaLista (i :: is) d) := …
```

**def** `TGLExt.AsIgualdadesNaEliminacaoCanonica.NC`

> Leitura não constante.

```lean
def NC (t : Dag n) : Prop := ∃ x y : Fin n → Bool, avalia x t ≠ avalia y t
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.NC_canon` (proof elided · prova elidida)

```lean
theorem NC_canon (t : Dag n) : NC (canon t) ↔ NC t := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.ouCanon_nc` (proof elided · prova elidida)

```lean
theorem ouCanon_nc (a b : Dag n) (ha : NC a) (hb : NC b) (hab : ∃ x, avalia x a ≠ avalia x b) :
    ouCanon a b = .ou a b := …
```

**def** `TGLExt.AsIgualdadesNaEliminacaoCanonica.Boa`

> Nenhuma face constante e as duas faces diferentes, em toda eliminação da lista.

```lean
def Boa : List (Fin n) → Dag n → Prop
  | [], _ => True
  | i :: is, d =>
      (NC (elimTodas is (restringe i false d)) ∧ NC (elimTodas is (restringe i true d)) ∧
        ∃ x, avalia x (elimTodas is (restringe i false d)) ≠
          avalia x (elimTodas is (restringe i true d))) ∧
      Boa is (restringe i false d) ∧ Boa is (restringe i true d)
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.residuo_em_canon` (proof elided · prova elidida)

```lean
theorem residuo_em_canon :
    ∀ (is : List (Fin n)), is.Nodup → ∀ (d : Dag n), Boa is d → ∀ σ : Fin n → Bool,
      canon (restr (marcaDe is σ) d) ∈ subDags (canon (elimTodas is d))
  | [], _, d, _, σ => by
      have hm : marcaDe ([] : List (Fin n)) σ = fun _ => none := …
```

**def** `TGLExt.AsIgualdadesNaEliminacaoCanonica.xv`

> A letra xᵢ: as primeiras k.

```lean
def xv (k : ℕ) (i : Fin k) : Fin (k + k) := Fin.castAdd k i
```

**def** `TGLExt.AsIgualdadesNaEliminacaoCanonica.yv`

> A letra yᵢ: as últimas k.

```lean
def yv (k : ℕ) (i : Fin k) : Fin (k + k) := Fin.natAdd k i
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.xv_injective` (proof elided · prova elidida)

```lean
theorem xv_injective (k : ℕ) : Function.Injective (xv k) := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.xv_ne_yv` (proof elided · prova elidida)

```lean
theorem xv_ne_yv (k : ℕ) (i j : Fin k) : xv k i ≠ yv k j := …
```

**def** `TGLExt.AsIgualdadesNaEliminacaoCanonica.igualdades`

> As 2k cláusulas (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ).

```lean
def igualdades (k : ℕ) : CNF (k + k) :=
  (List.finRange k).flatMap fun i =>
    [[(⟨xv k i, false⟩ : Literal (k + k)), ⟨yv k i, true⟩],
     [(⟨xv k i, true⟩ : Literal (k + k)), ⟨yv k i, false⟩]]
```

**def** `TGLExt.AsIgualdadesNaEliminacaoCanonica.letrasX`

> As letras x, na ordem em que vêm.

```lean
def letrasX (k : ℕ) : List (Fin (k + k)) := (List.finRange k).map (xv k)
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.avalia_igualdades` (proof elided · prova elidida)

```lean
theorem avalia_igualdades (k : ℕ) (z : Fin (k + k) → Bool) :
    avalia z (dagFormula (igualdades k)) = true ↔ ∀ i, z (xv k i) = z (yv k i) := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.avalia_elimTodas_igualdades` (proof elided · prova elidida)

> Leitura das igualdades com letras x fixadas e letras x eliminadas.

```lean
theorem avalia_elimTodas_igualdades (k : ℕ) (is : List (Fin (k + k)))
    (ρ : Fin (k + k) → Option Bool) (hy : ∀ j, ρ (yv k j) = none) (hyis : ∀ j, yv k j ∉ is)
    (hdis : ∀ v ∈ is, ρ v = none) (z : Fin (k + k) → Bool) :
    avalia z (elimTodas is (restr ρ (dagFormula (igualdades k)))) = true ↔
      ∀ j, (ρ (xv k j)).getD (z (xv k j)) = z (yv k j) ∨ xv k j ∈ is := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.boa_igualdades` (proof elided · prova elidida)

```lean
theorem boa_igualdades (k : ℕ) :
    ∀ (is : List (Fin (k + k))), is.Nodup → (∀ v ∈ is, ∃ j, v = xv k j) →
      ∀ ρ : Fin (k + k) → Option Bool, (∀ j, ρ (yv k j) = none) → (∀ v ∈ is, ρ v = none) →
        Boa is (restr ρ (dagFormula (igualdades k)))
  | [], _, _, _, _, _ => trivial
  | i :: is, hnd, hx, ρ, hy, hdis => by
      obtain ⟨j0, rfl⟩ := …
```

**theorem** `TGLExt.AsIgualdadesNaEliminacaoCanonica.a_eliminacao_canonica_das_igualdades_tem_dois_a_k_nomes` (proof elided · prova elidida)

> ★ Parede: eliminando as letras x na ordem em que vêm, com simplificação a cada passo, o DAG
> das igualdades xᵢ ↔ yᵢ (2-SAT, 2k cláusulas) tem pelo menos 2ᵏ nomes únicos.

```lean
theorem a_eliminacao_canonica_das_igualdades_tem_dois_a_k_nomes (k : ℕ) :
    2 ^ k ≤ (ODAGDaEliminacao.tabela
      (eliminaListaCanonica (letrasX k) (dagFormula (igualdades k)))).length := …
```

