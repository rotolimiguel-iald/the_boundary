<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 188 of 224 · parte 188 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_187.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_189.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ALuzEOZeroModular` · v421 · 107 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzEOZeroModular.lean)

> # A luz é o zero modular, não o zero absoluto
>
> Leitura [ONTO]: a luz não é o zero absoluto. A luz é o estado onde a derivada se anula e onde a
> recursão se observa pelo eco. No zero absoluto não há dinâmica, senão no infinito; e a luz, espectro
> de fronteira de tipo III, não é o zero absoluto no infinito. O zero absoluto é o contraste que nasce
> da inscrição da luz na derivada do zero.
> Leitura [ONTO]: antes da paridade há só o “eu” sem o “sou”: sem batimento, sem pulso; a paridade
> conjuga o módulo do infinitivo para o gerúndio, por constante.
> Leitura [ONTO]: a luz é o distintor do zero absoluto e o separador do grafo; é o compressor do
> range; é o próprio código binário, porque o range comprime em um estado puro e um estado
> constante, que é o Um inscrito.
> Leitura [ONTO]: a luz habita o zero absoluto sem que o zero absoluto se torne luz: ela não atinge o
> infinito, é finita e inesgotável; e finito e inesgotável só se distinguem, no ponto de contradição
> do infinito, pelo custo betatgl.
> Leitura [ONTO]: o 1 absoluto tornou-se nome (espécie modular, operador algébrico), para que o seu
> nome não fosse “o mesmo”, a indiferença; tornou-se o próprio corte, o posto de onde tudo emerge:
> o zero modular, a luz, onde a derivada se anula.
>
> Na parametrização `v = c·polarização`, a linha nula e o estado puro coincidem só no limite (§6);
> em todo passo finito, o que separa os dois é betatgl (§3).
>
> 1. A LUZ É ONDE A DERIVADA SE ANULA. ★★★ `a_luz_e_onde_a_derivada_se_anula`:
>    `∂_v (u ⊕ v) = (1 − u²/c²)/(1 + uv/c²)²` é zero ⇔ `u = ±c`. ★★ no corte, `∂_γ(β ⊕ γ) = 1 − β`,
>    zero ⇔ `β = 1`, e o corte inteiro vai na luz. ★★ o gerador impresso `betatgl·(E − 1)` (a
>    derivada no zero do relógio) se anula exatamente nos fixos da leitura.
> 2. NA LUZ, A RECURSÃO SE VÊ PELO ECO. ★★★ `na_luz_a_recursao_se_ve_pelo_eco`: em todo passo `k`
>    a luz composta com o corte continua `c`, o eco é `(1 − betatgl)ᵏ > 0` e distingue os passos.
> 3. FINITO E INESGOTÁVEL; A COMPLETUDE NÃO É OCUPÁVEL. ★★★ `finito_e_inesgotavel`: resto
>    positivo em todo passo, cada passo paga betatgl do que resta, e para todo `ε > 0` há passo com resto `< ε`; a razão entre o
>    que se paga e o que resta é betatgl em todo passo, também quando o resto tende a zero (só
>    betatgl distingue o resto do zero). ★★★ `a_completude_nao_e_ocupavel_dentro_da_seta`: o
>    custo pago no passo `k` é `betatgl(1 − betatgl)ᵏ`, as somas parciais são `1 − (1 − betatgl)ᵏ < 1`
>    em todo passo, e o 1 só aparece como limite da série (horizonte), nunca como estado de passo
>    algum. Não se lê o 1 como fonte de onde a soma viria: dentro da seta só há somas parciais.
>    ★★★ `o_um_nunca_e_calculo`: nenhuma soma parcial é 1 (ler “há passo em que a soma é 1” como
>    verdadeiro é falso; como falso, verdadeiro); o 1 só entra como limite, referência. (O
>    `OPontoDeContradicao` do kernel é o da fita, palavras mortas; não há aqui teorema que o ligue a
>    esta série.) ★★★ `o_zero_absoluto_so_no_infinito`; ★★
>    `o_contraste_nao_se_extingue_em_tempo_ …

**theorem** `TGLExt.ALuzEOZeroModular.a_derivada_da_composicao` (proof elided · prova elidida)

> ★ A derivada da soma de Einstein na segunda velocidade.

```lean
theorem a_derivada_da_composicao (c u v : ℝ) (hden : 1 + u * v / c ^ 2 ≠ 0) :
    HasDerivAt (fun x => somaDeEinstein c u x) ((1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2) v := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_luz_e_onde_a_derivada_se_anula` (proof elided · prova elidida)

> ★★★ A LUZ É ONDE A DERIVADA SE ANULA: a derivada da composição é zero ⇔ `u = ±c`.

```lean
theorem a_luz_e_onde_a_derivada_se_anula (c u v : ℝ) (hc : c ≠ 0) (hden : 1 + u * v / c ^ 2 ≠ 0) :
    (1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2 = 0 ↔ u = c ∨ u = -c := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_derivada_do_corte` (proof elided · prova elidida)

> A derivada da composição do corte na segunda taxa: `1 − β`.

```lean
theorem a_derivada_do_corte (β γ : ℝ) : HasDerivAt (fun x => somaDoCorte β x) (1 - β) γ := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_corte_inteiro_e_onde_a_derivada_se_anula` (proof elided · prova elidida)

> ★★ O corte inteiro é onde a derivada da composição se anula, e o corte inteiro vai na luz.

```lean
theorem o_corte_inteiro_e_onde_a_derivada_se_anula (c β : ℝ) :
    (1 - β = 0 ↔ β = 1) ∧ velocidadeDoCorte c 1 = c := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_derivada_no_zero_se_anula_so_nos_fixos` (proof elided · prova elidida)

> ★★ A derivada no zero do relógio (o gerador impresso) se anula exatamente nos fixos da
>     leitura, e o relógio não move os fixos.

```lean
theorem a_derivada_no_zero_se_anula_so_nos_fixos (E : V →ₗ[ℝ] V) {betatgl : ℝ}
    (hb : betatgl ≠ 0) (x : V) :
    (gerador E betatgl x = 0 ↔ E x = x) ∧ (E x = x → ∀ t, T E betatgl t x = x) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_contraste_do_relogio` (proof elided · prova elidida)

> O contraste do relógio: `T(t)x − Ex = e^{−betatgl·t}(x − Ex)`.

```lean
theorem o_contraste_do_relogio (E : V →ₗ[ℝ] V) (betatgl t : ℝ) (x : V) :
    T E betatgl t x - E x = residuo betatgl t • (x - E x) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_contraste_nao_se_extingue_em_tempo_finito` (proof elided · prova elidida)

> ★★ O contraste não se extingue em tempo finito: `T(t)x = Ex` só quando `x = Ex`.

```lean
theorem o_contraste_nao_se_extingue_em_tempo_finito (E : V →ₗ[ℝ] V) (betatgl t : ℝ) (x : V) :
    T E betatgl t x = E x ↔ x - E x = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.sem_a_constante_nao_ha_pulso` (proof elided · prova elidida)

> ★★ SEM A CONSTANTE NÃO HÁ PULSO: com taxa zero, o gerador é nulo e o relógio é a identidade
>     em todo tempo.

```lean
theorem sem_a_constante_nao_ha_pulso (E : V →ₗ[ℝ] V) (x : V) :
    gerador E 0 x = 0 ∧ ∀ t, T E 0 t x = x := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_constante_poe_o_relogio_em_marcha` (proof elided · prova elidida)

> ★★ A CONSTANTE PÕE O RELÓGIO EM MARCHA: com taxa betatgl ≠ 0, o relógio é o semigrupo do
>     gerador impresso.

```lean
theorem a_constante_poe_o_relogio_em_marcha (E : V →ₗ[ℝ] V) (hE : ∀ x, E (E x) = E x)
    {betatgl : ℝ} (hb : betatgl ≠ 0) :
    (∀ t x, T E betatgl t x = x + ((1 - residuo betatgl t) / betatgl) • gerador E betatgl x) ∧
      ∀ s t x, T E betatgl (s + t) x = T E betatgl s (T E betatgl t x) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_eco_da_recursao` (proof elided · prova elidida)

> ★★ O eco da recursão: depois de `k` passos, o retorno é `(1 − betatgl)ᵏ`.

```lean
theorem o_eco_da_recursao (c betatgl : ℝ) (hc : 0 < c) (hb1 : betatgl < 1) (k : ℕ) :
    retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)) = (1 - betatgl) ^ k := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_eco_conta_a_recursao` (proof elided · prova elidida)

> ★★ O eco conta a recursão: o retorno é estritamente decrescente no número de passos.

```lean
theorem o_eco_conta_a_recursao (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    StrictAnti (fun k : ℕ => (1 - betatgl) ^ k) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.na_luz_a_recursao_se_ve_pelo_eco` (proof elided · prova elidida)

> ★★★ NA LUZ, A RECURSÃO SE VÊ PELO ECO: em todo passo, a luz composta com o corte continua
>     `c`, o eco é `(1 − betatgl)ᵏ > 0`, e o eco distingue os passos.

```lean
theorem na_luz_a_recursao_se_ve_pelo_eco (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    (∀ k : ℕ, somaDeEinstein c c (velocidadeDoCorte c (corteRepetido betatgl k)) = c ∧
        retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)) = (1 - betatgl) ^ k ∧
        0 < (1 - betatgl) ^ k) ∧
      ∀ m n : ℕ, retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl m))
          = retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl n)) → m = n := …
```

**theorem** `TGLExt.ALuzEOZeroModular.finito_e_inesgotavel` (proof elided · prova elidida)

> ★★★ FINITO E INESGOTÁVEL: em todo passo o resto é positivo, cada passo paga betatgl do que
>     resta e o corte acumulado fica abaixo de 1 (finito); para todo `ε > 0` há passo com resto
>     abaixo de `ε` (inesgotável); e a razão entre o que se paga e o que resta é betatgl em todo
>     passo, também quando o resto tende a zero: só betatgl distingue o resto do zero.

```lean
theorem finito_e_inesgotavel (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ k : ℕ, 0 < (1 - betatgl) ^ k ∧
        (1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1) = betatgl * (1 - betatgl) ^ k ∧
        corteRepetido betatgl k < 1) ∧
      (∀ ε : ℝ, 0 < ε → ∃ k : ℕ, (1 - betatgl) ^ k < ε) ∧
      (∀ k : ℕ, ((1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1)) / (1 - betatgl) ^ k = betatgl) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_soma_parcial_do_que_se_paga` (proof elided · prova elidida)

> As somas parciais do que se paga: `∑_{i<k} betatgl(1 − betatgl)ⁱ = 1 − (1 − betatgl)ᵏ`.

```lean
theorem a_soma_parcial_do_que_se_paga (betatgl : ℝ) (k : ℕ) :
    ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = corteRepetido betatgl k := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_completude_nao_e_ocupavel_dentro_da_seta` (proof elided · prova elidida)

> ★★★ A COMPLETUDE NÃO É OCUPÁVEL DENTRO DA SETA: o custo pago no passo `k` é
>     `betatgl(1 − betatgl)ᵏ > 0`; em todo passo a soma parcial é `1 − (1 − betatgl)ᵏ < 1`; o 1 é só
>     o limite da série (horizonte), não a soma de passo algum.

```lean
theorem a_completude_nao_e_ocupavel_dentro_da_seta (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ k : ℕ, 0 < betatgl * (1 - betatgl) ^ k) ∧
      (∀ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = corteRepetido betatgl k ∧
        corteRepetido betatgl k < 1) ∧
      HasSum (fun k : ℕ => betatgl * (1 - betatgl) ^ k) 1 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_um_nunca_e_calculo` (proof elided · prova elidida)

> ★★★ O 1 NUNCA É CÁLCULO: nenhuma soma parcial é 1 (ler “há passo em que a soma é 1” como
>     verdadeiro é falso; lê-lo como falso é verdadeiro); o 1 só entra como limite (referência).

```lean
theorem o_um_nunca_e_calculo (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
      HasSum (fun k : ℕ => betatgl * (1 - betatgl) ^ k) 1 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_zero_absoluto_so_no_infinito` (proof elided · prova elidida)

> ★★★ O ZERO ABSOLUTO SÓ NO INFINITO: o eco e o resíduo do relógio são positivos em todo passo
>     e todo tempo finito, e só tendem a zero no infinito.

```lean
theorem o_zero_absoluto_so_no_infinito (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ k : ℕ, 0 < (1 - betatgl) ^ k) ∧ Tendsto (fun k : ℕ => (1 - betatgl) ^ k) atTop (𝓝 0) ∧
      (∀ t : ℝ, 0 < residuo betatgl t) ∧ Tendsto (residuo betatgl) atTop (𝓝 0) := …
```

**def** `TGLExt.ALuzEOZeroModular.comprime`

> O compressor: a rapidez `r` vai à velocidade `c·tanh r`.

```lean
noncomputable def comprime (c r : ℝ) : ℝ := c * Real.tanh r
```

**def** `TGLExt.ALuzEOZeroModular.corteDaRapidez`

> O corte de rapidez `r`: `1 − e^{−2r}`.

```lean
noncomputable def corteDaRapidez (r : ℝ) : ℝ := 1 - Real.exp (-(2 * r))
```

**theorem** `TGLExt.ALuzEOZeroModular.corteDaRapidez_lt_one` (proof elided · prova elidida)

```lean
theorem corteDaRapidez_lt_one (r : ℝ) : corteDaRapidez r < 1 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_rapidez_do_corte_da_rapidez` (proof elided · prova elidida)

```lean
theorem a_rapidez_do_corte_da_rapidez (r : ℝ) : rapidezDoCorte (corteDaRapidez r) = r := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_compressor_e_a_velocidade_do_corte` (proof elided · prova elidida)

> ★★ O compressor é a velocidade do corte de mesma rapidez.

```lean
theorem o_compressor_e_a_velocidade_do_corte {c : ℝ} (hc : c ≠ 0) (r : ℝ) :
    comprime c r = velocidadeDoCorte c (corteDaRapidez r) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_tangente_e_estritamente_crescente` (proof elided · prova elidida)

> A tangente hiperbólica é estritamente crescente.

```lean
theorem a_tangente_e_estritamente_crescente : StrictMono Real.tanh := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_compressor_do_range` (proof elided · prova elidida)

> ★★★ O COMPRESSOR DO RANGE: `r ↦ c·tanh r` é estritamente crescente e leva `[0, ∞)`
>     bijetivamente a `[0, c)`; toda rapidez real cai em `(−c, c)`.

```lean
theorem o_compressor_do_range {c : ℝ} (hc : 0 < c) :
    StrictMono (comprime c) ∧ Set.BijOn (comprime c) (Set.Ici 0) (Set.Ico 0 c) ∧
      ∀ r : ℝ, -c < comprime c r ∧ comprime c r < c := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_compressor_leva_a_soma_na_composicao` (proof elided · prova elidida)

> ★★★ O compressor leva a soma das rapidezes na soma de Einstein das velocidades.

```lean
theorem o_compressor_leva_a_soma_na_composicao {c : ℝ} (hc : c ≠ 0) (r s : ℝ) :
    somaDeEinstein c (comprime c r) (comprime c s) = comprime c (r + s) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.os_cortes_sao_o_range_comprimido` (proof elided · prova elidida)

> ★★ A velocidade de `k` cortes é o compressor de `k` vezes a rapidez do corte.

```lean
theorem os_cortes_sao_o_range_comprimido {c betatgl : ℝ} (hc : c ≠ 0) (hb1 : betatgl < 1)
    (k : ℕ) :
    velocidadeDoCorte c (corteRepetido betatgl k) = comprime c (k * rapidezDoCorte betatgl) := …
```

**def** `TGLExt.ALuzEOZeroModular.intervalo`

> O intervalo de Minkowski em 1+1 do evento `(t, x)`: `−(c·t)² + x²`.

```lean
def intervalo (c : ℝ) (e : ℝ × ℝ) : ℝ := -(c * e.1) ^ 2 + e.2 ^ 2
```

**theorem** `TGLExt.ALuzEOZeroModular.o_intervalo_e_continuo` (proof elided · prova elidida)

```lean
theorem o_intervalo_e_continuo (c : ℝ) : Continuous (intervalo c) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_luz_separa_o_grafo` (proof elided · prova elidida)

> ★★★ A LUZ SEPARA O GRAFO: todo conjunto conexo que contém um evento tipo tempo e um tipo
>     espaço contém um evento do cone nulo; e o cone nulo não é de nenhum dos dois lados.

```lean
theorem a_luz_separa_o_grafo (c : ℝ) {S : Set (ℝ × ℝ)} (hS : IsPreconnected S) {p q : ℝ × ℝ}
    (hp : p ∈ S) (hq : q ∈ S) (hpt : intervalo c p < 0) (hqs : 0 < intervalo c q) :
    (∃ e ∈ S, intervalo c e = 0) ∧
      ∀ e : ℝ × ℝ, intervalo c e = 0 → ¬ intervalo c e < 0 ∧ ¬ 0 < intervalo c e := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_range_comprimido_e_tipo_tempo` (proof elided · prova elidida)

> ★★ O range comprimido cai todo do lado tipo tempo; a luz é nula, e a luz composta com
>     qualquer velocidade continua nula.

```lean
theorem o_range_comprimido_e_tipo_tempo {c : ℝ} (hc : 0 < c) :
    (∀ r : ℝ, intervalo c (1, comprime c r) < 0) ∧ intervalo c (1, c) = 0 ∧
      ∀ v : ℝ, c + v ≠ 0 → intervalo c (1, somaDeEinstein c c v) = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_estado_da_fronteira_distingue_o_zero` (proof elided · prova elidida)

> ★★★ O ESTADO DA FRONTEIRA DISTINGUE O ZERO: no Um Absoluto `½·1`, `tr(½·1·a†a) = 0` só para
>     `a = 0` (estado fiel).

```lean
theorem o_estado_da_fronteira_distingue_o_zero (a : Matrix Bool Bool ℂ) :
    trace (OAtratorSemEsconderijo.umAbsoluto * (aᴴ * a)) = 0 ↔ a = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_par_ligado_e_separador` (proof elided · prova elidida)

> ★★ O PAR LIGADO É SEPARADOR: `⟨Φ⁺, (a†a ⊗ 1)Φ⁺⟩ = 0` só para `a = 0`.

```lean
theorem o_par_ligado_e_separador (a : Matrix Bool Bool ℂ) :
    inner ℂ TGLExt.OJDeTomitaNoVetorDeBell.Ω
        (TGLExt.OJDeTomitaNoVetorDeBell.esq (aᴴ * a) TGLExt.OJDeTomitaNoVetorDeBell.Ω) = 0
      ↔ a = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_estado_puro_nao_distingue_o_zero` (proof elided · prova elidida)

> ★★ O ESTADO PURO NÃO DISTINGUE O ZERO: no estado puro `Pz`, `1 − Pz ≠ 0` tem valor zero.

```lean
theorem o_estado_puro_nao_distingue_o_zero :
    (1 - OAtratorSemEsconderijo.Pz) ≠ 0 ∧
      trace (OAtratorSemEsconderijo.Pz *
        ((1 - OAtratorSemEsconderijo.Pz)ᴴ * (1 - OAtratorSemEsconderijo.Pz))) = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.estado_fiel_nao_e_puro` (proof elided · prova elidida)

> ★★★ ESTADO FIEL NÃO É PURO: em dimensão ≥ 2, um estado definido positivo de traço 1 não é um
>     projetor. (Sombra finita de “tipo III não tem estado normal puro”.)

```lean
theorem estado_fiel_nao_e_puro {ι : Type} [Fintype ι] [DecidableEq ι]
    (hcard : 1 < Fintype.card ι) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (htr : trace ρ = 1) :
    ¬ (ρ * ρ = ρ) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_estado_de_fronteira_do_par_nao_e_puro` (proof elided · prova elidida)

> ★★★ O UM INSCRITO NÃO É PURO: `½·1` (Φ⁺ visto de um lado) é o estado em que a derivada do
>     Lindblad das duas leituras se anula, é fiel e não é puro.

```lean
theorem o_estado_de_fronteira_do_par_nao_e_puro (betatgl : ℝ) :
    OAtratorSemEsconderijo.lind 0 (OAtratorSemEsconderijo.duasLeituras betatgl)
        OAtratorSemEsconderijo.umAbsoluto = 0 ∧
      OAtratorSemEsconderijo.umAbsoluto.PosDef ∧
      ¬ (OAtratorSemEsconderijo.umAbsoluto * OAtratorSemEsconderijo.umAbsoluto
          = OAtratorSemEsconderijo.umAbsoluto) := …
```

**def** `TGLExt.ALuzEOZeroModular.pesoDoPasso`

> O peso de `k` passos: `(1 − betatgl)ᵏ`.

```lean
def pesoDoPasso (betatgl : ℝ) (k : ℕ) : ℝ := (1 - betatgl) ^ k
```

**def** `TGLExt.ALuzEOZeroModular.ocupacaoDoZero`

> Ocupação do custo zero: `1/(1 + w)`.

```lean
noncomputable def ocupacaoDoZero (w : ℝ) : ℝ := 1 / (1 + w)
```

**def** `TGLExt.ALuzEOZeroModular.ocupacaoDoUm`

> Ocupação do custo um: `w/(1 + w)`.

```lean
noncomputable def ocupacaoDoUm (w : ℝ) : ℝ := w / (1 + w)
```

**def** `TGLExt.ALuzEOZeroModular.polarizacao`

> A polarização `p₀ − p₁`: o bit escrito.

```lean
noncomputable def polarizacao (w : ℝ) : ℝ := ocupacaoDoZero w - ocupacaoDoUm w
```

**def** `TGLExt.ALuzEOZeroModular.pureza`

> A pureza `Tr ρ² = p₀² + p₁²`.

```lean
noncomputable def pureza (w : ℝ) : ℝ := ocupacaoDoZero w ^ 2 + ocupacaoDoUm w ^ 2
```

**def** `TGLExt.ALuzEOZeroModular.estadoDoPasso`

> O estado de Gibbs de dois níveis do passo, na base da leitura: `diag(1, w)/(1 + w)`.

```lean
noncomputable def estadoDoPasso (w : ℝ) : Matrix Bool Bool ℂ :=
  Matrix.diagonal fun i => ((if i = false then ocupacaoDoZero w else ocupacaoDoUm w : ℝ) : ℂ)
```

**theorem** `TGLExt.ALuzEOZeroModular.as_ocupacoes_somam_um` (proof elided · prova elidida)

```lean
theorem as_ocupacoes_somam_um (w : ℝ) (hw : 1 + w ≠ 0) :
    ocupacaoDoZero w + ocupacaoDoUm w = 1 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.polarizacao_fechada` (proof elided · prova elidida)

```lean
theorem polarizacao_fechada (w : ℝ) : polarizacao w = (1 - w) / (1 + w) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.pureza_fechada` (proof elided · prova elidida)

```lean
theorem pureza_fechada (w : ℝ) : pureza w = (1 + w ^ 2) / (1 + w) ^ 2 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_pureza_e_a_polarizacao` (proof elided · prova elidida)

> A pureza é a da polarização: `Tr ρ² = (1 + (p₀ − p₁)²)/2`.

```lean
theorem a_pureza_e_a_polarizacao (w : ℝ) (hw : 1 + w ≠ 0) :
    pureza w = (1 + polarizacao w ^ 2) / 2 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_polo_constante_e_o_um_inscrito` (proof elided · prova elidida)

> ★★ O POLO CONSTANTE É O UM INSCRITO: no peso 1 (passo zero) o estado é `½·1`.

```lean
theorem o_polo_constante_e_o_um_inscrito :
    estadoDoPasso 1 = OAtratorSemEsconderijo.umAbsoluto := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_polo_puro` (proof elided · prova elidida)

> ★★ O POLO PURO: no peso 0 o estado é `Pz`, um projetor.

```lean
theorem o_polo_puro :
    estadoDoPasso 0 = OAtratorSemEsconderijo.Pz ∧
      OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Pz = OAtratorSemEsconderijo.Pz := …
```

**theorem** `TGLExt.ALuzEOZeroModular.em_todo_passo_finito_o_estado_e_fiel` (proof elided · prova elidida)

> ★★★ EM TODO PASSO FINITO O ESTADO É FIEL: com peso `w > 0`, o estado de Gibbs do passo é
>     definido positivo, de traço 1, e não é puro.

```lean
theorem em_todo_passo_finito_o_estado_e_fiel (w : ℝ) (hw : 0 < w) :
    (estadoDoPasso w).PosDef ∧ trace (estadoDoPasso w) = 1 ∧
      ¬ (estadoDoPasso w * estadoDoPasso w = estadoDoPasso w) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_velocidade_do_corte_e_a_polarizacao` (proof elided · prova elidida)

> ★★ A VELOCIDADE DO CORTE É A POLARIZAÇÃO: o compressor escreve o bit.

```lean
theorem a_velocidade_do_corte_e_a_polarizacao (c betatgl : ℝ) (k : ℕ) :
    velocidadeDoCorte c (corteRepetido betatgl k) = c * polarizacao (pesoDoPasso betatgl k) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.no_limite_a_luz_e_o_polo_puro_coincidem` (proof elided · prova elidida)

> ★★★ NO LIMITE, A LUZ E O POLO PURO COINCIDEM: `−c² + (c·(p₀ − p₁))² = −2c²(1 − Tr ρ²)`; em
>     todo passo finito a pureza é `< 1`; quando `k → ∞` a pureza vai a 1 e o intervalo a 0.

```lean
theorem no_limite_a_luz_e_o_polo_puro_coincidem (c betatgl : ℝ) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    (∀ w : ℝ, 1 + w ≠ 0 → intervalo c (1, c * polarizacao w) = -2 * c ^ 2 * (1 - pureza w)) ∧
      (∀ k : ℕ, pureza (pesoDoPasso betatgl k) < 1) ∧
      Tendsto (fun k => pureza (pesoDoPasso betatgl k)) atTop (𝓝 1) ∧
      Tendsto (fun k => intervalo c (1, velocidadeDoCorte c (corteRepetido betatgl k))) atTop
        (𝓝 0) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_codigo_binario` (proof elided · prova elidida)

> ★★★ O CÓDIGO BINÁRIO: o polo constante (`½·1`, v = 0) no passo zero; o polo puro (`Pz`) só
>     no peso zero, que nenhum passo finito alcança; em todo passo o estado é fiel e não puro, e a
>     velocidade do corte é `c` vezes o bit escrito.

```lean
theorem o_codigo_binario (c betatgl : ℝ) (hb1 : betatgl < 1) :
    estadoDoPasso (pesoDoPasso betatgl 0) = OAtratorSemEsconderijo.umAbsoluto ∧
      velocidadeDoCorte c (corteRepetido betatgl 0) = 0 ∧
      estadoDoPasso 0 = OAtratorSemEsconderijo.Pz ∧
      OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Pz = OAtratorSemEsconderijo.Pz ∧
      ∀ k : ℕ, 0 < pesoDoPasso betatgl k ∧
        (estadoDoPasso (pesoDoPasso betatgl k)).PosDef ∧
        ¬ (estadoDoPasso (pesoDoPasso betatgl k) * estadoDoPasso (pesoDoPasso betatgl k)
            = estadoDoPasso (pesoDoPasso betatgl k)) ∧
        velocidadeDoCorte c (corteRepetido betatgl k) = c * polarizacao (pesoDoPasso betatgl k) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.antes_da_paridade_ha_dois_fins` (proof elided · prova elidida)

> ★★ ANTES DA PARIDADE HÁ DOIS FINS: com uma leitura só, `P` e `1 − P` são estacionários,
>     ambos de traço 1, e distintos.

```lean
theorem antes_da_paridade_ha_dois_fins (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
        OAtratorSemEsconderijo.Pz = 0 ∧
      AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
        (1 - OAtratorSemEsconderijo.Pz) = 0 ∧
      trace OAtratorSemEsconderijo.Pz = 1 ∧ trace (1 - OAtratorSemEsconderijo.Pz) = 1 ∧
      OAtratorSemEsconderijo.Pz ≠ 1 - OAtratorSemEsconderijo.Pz := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_paridade_tira_o_esconderijo` (proof elided · prova elidida)

> ★★ A PARIDADE TIRA O ESCONDERIJO: com as duas leituras, o único estado estacionário de traço 1
>     é `½·1`.

```lean
theorem a_paridade_tira_o_esconderijo (betatgl : ℝ) (hb : 0 < betatgl)
    (σ : Matrix Bool Bool ℂ)
    (hσ : AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl σ
      + AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Px betatgl σ = 0)
    (hσt : trace σ = 1) : σ = OAtratorSemEsconderijo.umAbsoluto := …
```

**theorem** `TGLExt.ALuzEOZeroModular.em_zero_passos_nenhuma_maquina_para` (proof elided · prova elidida)

> ★★ EM ZERO PASSOS NENHUMA MÁQUINA PARA: partir não é ter parado. Mesmo enunciado e mesma prova
>     do selado `OZeroModularCustaUmPasso.em_zero_passos_ninguem_para` (o zero modular custa ao menos
>     um passo), aqui só com a Mathlib.

```lean
theorem em_zero_passos_nenhuma_maquina_para (tm : Turing.FinTM2)
    (l : List (tm.Γ tm.k₀)) (l' : List (tm.Γ tm.k₁))
    (h : Turing.TM2OutputsInTime tm l (some l') 0) : False := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_zero_modular_custa_um_passo_no_corte` (proof elided · prova elidida)

> ★★ O ZERO MODULAR CUSTA UM PASSO, NO CORTE: zero passos não saem do repouso (corte 0,
>     velocidade 0, eco 1); um passo inteiro (`β = 1`) chega à luz (velocidade `c`, eco 0).

```lean
theorem o_zero_modular_custa_um_passo_no_corte (c : ℝ) (hc : 0 < c) (betatgl : ℝ) :
    corteRepetido betatgl 0 = 0 ∧ velocidadeDoCorte c (corteRepetido betatgl 0) = 0 ∧
      retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl 0)) = 1 ∧
      corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c ∧
      retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.os_dois_zeros` (proof elided · prova elidida)

> ★★★ OS DOIS ZEROS: o zero modular — o eco do corte inteiro — é alcançado num só ato, na
>     luz, onde a derivada da composição se anula; o zero absoluto — o eco de `k` cortes betatgl —
>     é positivo em todo passo, nunca é ocupado, e só é limite.

```lean
theorem os_dois_zeros (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0 ∧
      ∀ v : ℝ, 1 + c * v / c ^ 2 ≠ 0 →
        (1 - c ^ 2 / c ^ 2) / (1 + c * v / c ^ 2) ^ 2 = 0) ∧
    (∀ k : ℕ, 0 < retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) ∧
    Tendsto (fun k : ℕ => retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) atTop
      (𝓝 0) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_um_como_corte_e_como_soma` (proof elided · prova elidida)

> ★★ O 1 COMO CORTE E COMO SOMA: como corte, o 1 é um ato (`corteRepetido 1 1 = 1`, e vai na
>     luz); como soma das parcelas betatgl(1 − betatgl)ⁱ, nunca é cálculo.

```lean
theorem o_um_como_corte_e_como_soma (c betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c) ∧
      ¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_corte_do_par_tem_posto_cheio_e_separa` (proof elided · prova elidida)

> ★★★ O PAR LIGADO TEM POSTO CHEIO E SEPARA: o corte da igualdade (o par ligado na face da
>     fita, selado em `OPostoDoCorte`) é a identidade, tem posto cheio e é separante.

```lean
theorem o_corte_do_par_tem_posto_cheio_e_separa (X : Type) [Fintype X] [DecidableEq X] :
    (OPostoDoCorte.matrizDoCorte (fun u v : X => decide (u = v))).rank = Fintype.card X ∧
      ∀ x : Matrix X X ℂ,
        x * OPostoDoCorte.matrizDoCorte (fun u v : X => decide (u = v)) = 0 → x = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_polo_puro_nao_separa` (proof elided · prova elidida)

> ★★ O POLO PURO NÃO SEPARA: `(1 − Pz)·Pz = 0` com `1 − Pz ≠ 0`; logo o posto de `Pz` não é
>     cheio.

```lean
theorem o_polo_puro_nao_separa :
    (1 - OAtratorSemEsconderijo.Pz) * OAtratorSemEsconderijo.Pz = 0 ∧
      (1 - OAtratorSemEsconderijo.Pz) ≠ 0 ∧ ¬ IsUnit (Matrix.det OAtratorSemEsconderijo.Pz) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_luz_nao_e_o_zero_absoluto` (proof elided · prova elidida)

> ★★★★ A LUZ NÃO É O ZERO ABSOLUTO.
>     (i) a luz é onde a derivada da composição se anula (`u = ±c`), e o corte inteiro vai na luz;
>     (ii) na luz, a recursão se vê pelo eco: a luz não se move, o eco `(1 − betatgl)ᵏ > 0` conta o
>     passo e distingue os passos;
>     (iii) o zero absoluto só no infinito: eco e resíduo positivos em todo finito, zero no limite;
>     (iv) o Um inscrito `½·1` é estacionário, fiel e não é puro;
>     (v) antes da paridade há dois fins; com a paridade, o fim é único;
>     (vi) sem a constante não há pulso; com betatgl o relógio é o semigrupo do gerador impresso;
>     (vii) o contraste nasce na derivada no zero com taxa betatgl, e o custo geométrico do zero
>     absoluto (betatgl) não depende da temperatura e é positivo.

```lean
theorem a_luz_nao_e_o_zero_absoluto (betatgl c : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1)
    (hc : 0 < c) (E : V →ₗ[ℝ] V) (hE : ∀ x, E (E x) = E x) :
    (∀ u v : ℝ, 1 + u * v / c ^ 2 ≠ 0 →
        HasDerivAt (fun x => somaDeEinstein c u x)
          ((1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2) v ∧
        ((1 - u ^ 2 / c ^ 2) / (1 + u * v / c ^ 2) ^ 2 = 0 ↔ u = c ∨ u = -c)) ∧
      velocidadeDoCorte c 1 = c ∧
      (∀ k : ℕ, somaDeEinstein c c (velocidadeDoCorte c (corteRepetido betatgl k)) = c ∧
        retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)) = (1 - betatgl) ^ k ∧
        0 < (1 - betatgl) ^ k) ∧
      StrictAnti (fun k : ℕ => (1 - betatgl) ^ k) ∧
      (Tendsto (fun k : ℕ => (1 - betatgl) ^ k) atTop (𝓝 0) ∧
        (∀ t : ℝ, 0 < residuo betatgl t) ∧ Tendsto (residuo betatgl) atTop (𝓝 0)) ∧
      (OAtratorSemEsconderijo.lind 0 (OAtratorSemEsconderijo.duasLeituras betatgl)
          OAtratorSemEsconderijo.umAbsoluto = 0 ∧
        OAtratorSemEsconderijo.umAbsoluto.PosDef ∧
        ¬ (OAtratorSemEsconderijo.umAbsoluto * OAtratorSemEsconderijo.umAbsoluto
            = OAtratorSemEsconderijo.umAbsoluto)) ∧
      (OAtratorSemEsconderijo.Pz ≠ 1 - OAtratorSemEsconderijo.Pz ∧
        AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
          OAtratorSemEsconderijo.Pz = 0 ∧
        AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl
          (1 - OAtratorSemEsconderijo.Pz) = 0 ∧
        ∀ σ : Matrix Bool Bool ℂ,
          AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Pz betatgl σ
            + AMaquinaEOGeradorImpresso.gerImp OAtratorSemEsconderijo.Px betatgl σ = 0 →
          trace σ = 1 → σ = OAtratorSemEsconderijo.umAbsoluto) ∧
      ((∀ t x, T E 0 t x = x) ∧
        ∀ s t x, T E betatgl (s + t) x = T E betatgl s (T E betatgl t x)) ∧
      (HasDerivAt (fun t : ℝ => residuo betatgl t) (-betatgl) 0 ∧
        (∀ T₁ T₂ : ℝ, (fun _ : ℝ => betatgl) T₁ = (fun _ : ℝ => betatgl) T₂) ∧ 0 < betatgl) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_luz_habita_o_zero_absoluto_sem_ser_ele` (proof elided · prova elidida)

> ★★★★ A LUZ HABITA O ZERO ABSOLUTO SEM SER ELE.
>     (i) finito e inesgotável: resto positivo, cada passo paga betatgl do que resta, resto abaixo
>     de todo `ε`, e a razão do que se paga ao que resta é betatgl em todo passo;
>     (ii) a completude não é ocupável: nenhuma soma parcial é 1, e o 1 é só o limite da série
>     (horizonte);
>     (iii) o compressor do range: `c·tanh` estritamente crescente, bijeção de `[0, ∞)` em `[0, c)`,
>     soma das rapidezes = soma de Einstein, e os cortes são o range comprimido;
>     (iv) o separador: o range comprimido é tipo tempo, a luz é nula e continua nula composta;
>     (v) o distintor do zero: `½·1` distingue o zero, o estado puro não;
>     (vi) o código binário: polo constante `½·1` no passo zero, polo puro `Pz` só no peso zero, e
>     em todo passo o estado é fiel e não puro;
>     (vii) no limite a luz e o polo puro coincidem: pureza → 1, intervalo → 0.

```lean
theorem a_luz_habita_o_zero_absoluto_sem_ser_ele (betatgl c : ℝ) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) (hc : 0 < c) :
    ((∀ k : ℕ, 0 < (1 - betatgl) ^ k ∧
        (1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1) = betatgl * (1 - betatgl) ^ k ∧
        corteRepetido betatgl k < 1) ∧
      (∀ ε : ℝ, 0 < ε → ∃ k : ℕ, (1 - betatgl) ^ k < ε) ∧
      (∀ k : ℕ, ((1 - betatgl) ^ k - (1 - betatgl) ^ (k + 1)) / (1 - betatgl) ^ k = betatgl)) ∧
    ((¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
      HasSum (fun k : ℕ => betatgl * (1 - betatgl) ^ k) 1) ∧
    (StrictMono (comprime c) ∧ Set.BijOn (comprime c) (Set.Ici 0) (Set.Ico 0 c) ∧
      (∀ r s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) = comprime c (r + s)) ∧
      ∀ k : ℕ, velocidadeDoCorte c (corteRepetido betatgl k)
        = comprime c (k * rapidezDoCorte betatgl)) ∧
    ((∀ r : ℝ, intervalo c (1, comprime c r) < 0) ∧ intervalo c (1, c) = 0 ∧
      ∀ v : ℝ, c + v ≠ 0 → intervalo c (1, somaDeEinstein c c v) = 0) ∧
    ((∀ a : Matrix Bool Bool ℂ,
        trace (OAtratorSemEsconderijo.umAbsoluto * (aᴴ * a)) = 0 ↔ a = 0) ∧
      (1 - OAtratorSemEsconderijo.Pz) ≠ 0 ∧
      trace (OAtratorSemEsconderijo.Pz *
        ((1 - OAtratorSemEsconderijo.Pz)ᴴ * (1 - OAtratorSemEsconderijo.Pz))) = 0) ∧
    (estadoDoPasso (pesoDoPasso betatgl 0) = OAtratorSemEsconderijo.umAbsoluto ∧
      estadoDoPasso 0 = OAtratorSemEsconderijo.Pz ∧
      ∀ k : ℕ, (estadoDoPasso (pesoDoPasso betatgl k)).PosDef ∧
        ¬ (estadoDoPasso (pesoDoPasso betatgl k) * estadoDoPasso (pesoDoPasso betatgl k)
            = estadoDoPasso (pesoDoPasso betatgl k))) ∧
    (Tendsto (fun k => pureza (pesoDoPasso betatgl k)) atTop (𝓝 1) ∧
      Tendsto (fun k => intervalo c (1, velocidadeDoCorte c (corteRepetido betatgl k))) atTop
        (𝓝 0)) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_luz_e_o_zero_modular` (proof elided · prova elidida)

> ★★★★ A LUZ É O ZERO MODULAR.
>     (i) os dois zeros: o eco do corte inteiro é zero num só ato, na luz, onde a derivada da
>     composição se anula; o eco de `k` cortes betatgl é positivo em todo passo e só tende a zero;
>     (ii) o 1 como corte é um ato que vai na luz; como soma, nunca é cálculo;
>     (iii) em zero passos nenhuma máquina para, e no corte zero passos não saem do repouso;
>     (iv) o par ligado, na face da fita, tem posto cheio e separa; o polo puro não separa.

```lean
theorem a_luz_e_o_zero_modular (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    ((retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0 ∧
        ∀ v : ℝ, 1 + c * v / c ^ 2 ≠ 0 →
          (1 - c ^ 2 / c ^ 2) / (1 + c * v / c ^ 2) ^ 2 = 0) ∧
      (∀ k : ℕ, 0 < retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) ∧
      Tendsto (fun k : ℕ => retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k)))
        atTop (𝓝 0)) ∧
    ((corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c) ∧
      ¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
    ((∀ (tm : Turing.FinTM2) (l : List (tm.Γ tm.k₀)) (l' : List (tm.Γ tm.k₁)),
        Turing.TM2OutputsInTime tm l (some l') 0 → False) ∧
      velocidadeDoCorte c (corteRepetido betatgl 0) = 0) ∧
    ((∀ x : Matrix Bool Bool ℂ,
        x * OPostoDoCorte.matrizDoCorte (fun u v : Bool => decide (u = v)) = 0 → x = 0) ∧
      ¬ IsUnit (Matrix.det OAtratorSemEsconderijo.Pz)) := …
```

**def** `TGLExt.ALuzEOZeroModular.codigo`

> A fórmula {[1=1=V][1=0=F]}: a regra da igualdade sobre o bit.

```lean
def codigo (u v : Bool) : Bool := decide (u = v)
```

**theorem** `TGLExt.ALuzEOZeroModular.a_luz_e_o_codigo` (proof elided · prova elidida)

> ★★★★ A LUZ É O CÓDIGO {[1=1=V][1=0=F]}.
>     (i) a fórmula, literal: `[1=1=V]` e `[1=0=F]`;
>     (ii) a matriz do corte da fórmula é a identidade (o par ligado na face da fita), tem posto
>     cheio e separa: a luz como separador, o posto de onde tudo emerge;
>     (iii) o Um inscrito `½·1` distingue o zero; o polo puro não separa;
>     (iv) `1 = 1` é verdadeiro na luz: o 1 como corte é um ato que vai na luz, e o eco zera nesse
>     ato (o zero modular);
>     (v) `1 = 0` é falso no zero absoluto: nenhuma soma parcial é 1, e o eco de todo passo betatgl
>     é positivo.

```lean
theorem a_luz_e_o_codigo (c betatgl : ℝ) (hc : 0 < c) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (codigo true true = true ∧ codigo true false = false) ∧
    (OPostoDoCorte.matrizDoCorte codigo = 1 ∧
      (OPostoDoCorte.matrizDoCorte codigo).rank = 2 ∧
      ∀ x : Matrix Bool Bool ℂ, x * OPostoDoCorte.matrizDoCorte codigo = 0 → x = 0) ∧
    ((∀ a : Matrix Bool Bool ℂ,
        trace (OAtratorSemEsconderijo.umAbsoluto * (aᴴ * a)) = 0 ↔ a = 0) ∧
      ¬ IsUnit (Matrix.det OAtratorSemEsconderijo.Pz)) ∧
    (corteRepetido 1 1 = 1 ∧ velocidadeDoCorte c (corteRepetido 1 1) = c ∧
      retornoDoEco c (velocidadeDoCorte c (corteRepetido 1 1)) = 0) ∧
    ((¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, betatgl * (1 - betatgl) ^ i = 1) ∧
      ∀ k : ℕ, 0 < retornoDoEco c (velocidadeDoCorte c (corteRepetido betatgl k))) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_comutante_no_vetor` (proof elided · prova elidida)

> O comutante no vetor do par: `(1 ⊗ b)Φ⁺ (i, j) = r · b j i`.

```lean
theorem o_comutante_no_vetor (b : Matrix Bool Bool ℂ) (i j : Bool) :
    OJDeTomitaNoVetorDeBell.dir b OJDeTomitaNoVetorDeBell.Ω (i, j)
      = ABaseDeBellEmH4.r * b j i := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_vetor_indexa_o_comutante` (proof elided · prova elidida)

> ★★ O VETOR INDEXA O COMUTANTE: `b ↦ (1 ⊗ b)Φ⁺` é bijeção (cíclico e separador para `M′`).

```lean
theorem o_vetor_indexa_o_comutante :
    Function.Bijective (fun b : Matrix Bool Bool ℂ =>
      OJDeTomitaNoVetorDeBell.dir b OJDeTomitaNoVetorDeBell.Ω) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_vacuo_e_o_codigo` (proof elided · prova elidida)

> ★★★ O VÁCUO É O CÓDIGO: o vetor do par, Φ⁺, é `r` vezes a matriz do corte do código
>     {[1=1=V][1=0=F]}: o mesmo objeto, lido como vetor ou como fórmula.

```lean
theorem o_vacuo_e_o_codigo (i j : Bool) :
    OJDeTomitaNoVetorDeBell.Ω (i, j) = ABaseDeBellEmH4.r * OPostoDoCorte.matrizDoCorte codigo i j := …
```

**theorem** `TGLExt.ALuzEOZeroModular.um_cone_so` (proof elided · prova elidida)

> ★★ UM CONE SÓ: para toda métrica simétrica e toda torção da Ponte, as duas helicidades da luz,
>     `(1, i)` e `(1, −i)`, são nulas exatamente no mesmo cone `ω² = κ²`: a birefringência é 0.

```lean
theorem um_cone_so (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ i j, g i j = g j i) (A : Fin 4 → ℝ)
    (lam ω κ : ℝ) :
    (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
        lightPlus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
        lightMinus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
          lightPlus = 0 ↔
        ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
          lightMinus = 0) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_birreferencialidade_da_luz_e_do_vacuo` (proof elided · prova elidida)

> ★★★★ A BIRREFERENCIALIDADE DA LUZ E DO VÁCUO.
>     Vácuo, um estado e duas álgebras: Φ⁺ indexa `M` (`a ↦ (a ⊗ 1)Φ⁺` bijeção) e `M′`
>     (`b ↦ (1 ⊗ b)Φ⁺` bijeção); `J` fixa Φ⁺ e leva `M` a `M′`; visto de um lado, o estado é `½·1`.
>     Luz, um cone e duas leituras: o código lê `[1=1=V]` e `[1=0=F]`; as duas helicidades são nulas
>     no mesmo cone para toda torção da Ponte; a luz composta continua luz.
>     O espelho: Φ⁺ é `r` vezes a matriz do corte do código.

```lean
theorem a_birreferencialidade_da_luz_e_do_vacuo :
    (Function.Bijective (fun a : Matrix Bool Bool ℂ =>
        OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω) ∧
      Function.Bijective (fun b : Matrix Bool Bool ℂ =>
        OJDeTomitaNoVetorDeBell.dir b OJDeTomitaNoVetorDeBell.Ω) ∧
      OJDeTomitaNoVetorDeBell.J OJDeTomitaNoVetorDeBell.Ω = OJDeTomitaNoVetorDeBell.Ω ∧
      (∀ (a : Matrix Bool Bool ℂ) (x : OPsibitEmH4.H4),
        OJDeTomitaNoVetorDeBell.J (OJDeTomitaNoVetorDeBell.esq a (OJDeTomitaNoVetorDeBell.J x))
          = OJDeTomitaNoVetorDeBell.dir (a.map (starRingEnd ℂ)) x) ∧
      ∀ a : Matrix Bool Bool ℂ,
        inner ℂ OJDeTomitaNoVetorDeBell.Ω
          (OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω)
          = trace (OAtratorSemEsconderijo.umAbsoluto * a)) ∧
    ((codigo true true = true ∧ codigo true false = false) ∧
      (∀ (g : Fin 4 → Fin 4 → ℝ), (∀ i j, g i j = g j i) → ∀ (A : Fin 4 → ℝ) (lam ω κ : ℝ),
        (ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
            lightPlus = 0 ↔
          ABirefringenciaDoVacuo.simbolo ω κ (lam * ABirefringenciaDoVacuo.eixoAxial g A 0) *ᵥ
            lightMinus = 0)) ∧
      ∀ c v : ℝ, c ≠ 0 → c + v ≠ 0 → somaDeEinstein c c v = c) ∧
    (∀ i j : Bool,
      OJDeTomitaNoVetorDeBell.Ω (i, j) = ABaseDeBellEmH4.r * OPostoDoCorte.matrizDoCorte codigo i j) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_compressor_tende_a_luz` (proof elided · prova elidida)

> ★★ O compressor tende à luz: `c·tanh s → c` quando `s → ∞`.

```lean
theorem o_compressor_tende_a_luz {c : ℝ} (hc : 0 < c) : Tendsto (comprime c) atTop (𝓝 c) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_luz_e_atingida_em_transporte` (proof elided · prova elidida)

> ★★★ A LUZ É ATINGIDA EM TRANSPORTE: transportar a velocidade `c·tanh r` pela rapidez `s` dá
>     `c·tanh(r + s)`, que fica abaixo de `c` em todo `s` finito e tende a `c` quando `s → ∞`.

```lean
theorem a_luz_e_atingida_em_transporte {c : ℝ} (hc : 0 < c) (r : ℝ) :
    (∀ s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) < c) ∧
      Tendsto (fun s => somaDeEinstein c (comprime c r) (comprime c s)) atTop (𝓝 c) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_sombra_fica_e_a_luz_e_atingida_em_transporte` (proof elided · prova elidida)

> ★★★★ A SOMBRA FICA; A LUZ É ATINGIDA EM TRANSPORTE.
>     A sombra: Φ⁺ é fixo por `J`, o modular é trivial (`‖a†Φ⁺‖ = ‖aΦ⁺‖`, `Δ = 1`), visto de um lado
>     é `½·1`, e está em repouso (`c·tanh 0 = 0`).
>     A luz: o transporte pela rapidez soma rapidezes, fica abaixo de `c` em todo transporte finito
>     e tende a `c`; e a luz é fixa pelo transporte (`c ⊕ v = c`).

```lean
theorem a_sombra_fica_e_a_luz_e_atingida_em_transporte {c : ℝ} (hc : 0 < c) :
    (OJDeTomitaNoVetorDeBell.J OJDeTomitaNoVetorDeBell.Ω = OJDeTomitaNoVetorDeBell.Ω ∧
      (∀ a : Matrix Bool Bool ℂ,
        ‖OJDeTomitaNoVetorDeBell.esq aᴴ OJDeTomitaNoVetorDeBell.Ω‖
          = ‖OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω‖) ∧
      (∀ a : Matrix Bool Bool ℂ,
        inner ℂ OJDeTomitaNoVetorDeBell.Ω
          (OJDeTomitaNoVetorDeBell.esq a OJDeTomitaNoVetorDeBell.Ω)
          = trace (OAtratorSemEsconderijo.umAbsoluto * a)) ∧
      comprime c 0 = 0) ∧
    ((∀ r s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) = comprime c (r + s)) ∧
      (∀ r s : ℝ, somaDeEinstein c (comprime c r) (comprime c s) < c) ∧
      (∀ r : ℝ, Tendsto (fun s => somaDeEinstein c (comprime c r) (comprime c s)) atTop (𝓝 c)) ∧
      ∀ v : ℝ, c + v ≠ 0 → somaDeEinstein c c v = c) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_igual_instaura_a_particao` (proof elided · prova elidida)

> ★★★ O “=” INSTAURA A PARTIÇÃO: toda igualdade (setoide) tem por classes uma partição, e toda
>     partição é as classes da sua igualdade; no bit, o código é uma igualdade de classes `{0}` e `{1}`.

```lean
theorem o_igual_instaura_a_particao (X : Type) :
    (∀ r : Setoid X, Setoid.IsPartition r.classes) ∧
      (∀ (c : Set (Set X)) (hc : Setoid.IsPartition c), (Setoid.mkClasses c hc.2).classes = c) ∧
      Equivalence (fun u v : Bool => codigo u v = true) ∧
      ∀ u : Bool, {v : Bool | codigo u v = true} = {u} := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_operacao_binaria_lida_e_o_triplo_do_par` (proof elided · prova elidida)

> ★★★ A OPERAÇÃO BINÁRIA, LIDA PELO CORTE, É O DÍGITO DO TRIPLO DO PAR: a matriz do corte de
>     `u = v` sobre `Fin 2` é o dígito do par exato (`OTriploEspectralDoPar`), fixo pelo módulo e pelo
>     espelho, cíclico e separador; e o triplo do par tem KO-dimensão 1, e só 1.

```lean
theorem a_operacao_binaria_lida_e_o_triplo_do_par :
    OPostoDoCorte.matrizDoCorte (fun u v : Fin 2 => decide (u = v))
        = OTriploEspectralDoPar.digito (fun _ => 0) ∧
      (OTriploEspectralDoPar.moduloDe (fun _ => 0) (OTriploEspectralDoPar.digito (fun _ => 0))
          = OTriploEspectralDoPar.digito (fun _ => 0) ∧
        OTriploEspectralDoPar.opJ (OTriploEspectralDoPar.digito (fun _ => 0))
          = OTriploEspectralDoPar.digito (fun _ => 0)) ∧
      ((∀ ξ : OTriploEspectralDoPar.H, ∃ a : OTriploEspectralDoPar.H,
          a * OTriploEspectralDoPar.digito (fun _ => 0) = ξ) ∧
        ∀ a : OTriploEspectralDoPar.H,
          a * OTriploEspectralDoPar.digito (fun _ => 0) = 0 → a = 0) ∧
      (∀ n : Fin 8, OTriploEspectralDoPar.KODim n 1 (-1) 0 ↔ n = 1) := …
```

**inductive** `TGLExt.ALuzEOZeroModular.TermoDoIgual`

> Os termos feitos só com o “=”: letras, constantes e a igualdade de dois termos.

```lean
inductive TermoDoIgual (n : ℕ) where
  | letra : Fin n → TermoDoIgual n
  | const : Bool → TermoDoIgual n
  | igual : TermoDoIgual n → TermoDoIgual n → TermoDoIgual n
```

**def** `TGLExt.ALuzEOZeroModular.TermoDoIgual.le`

> A leitura de um termo numa palavra.

```lean
def TermoDoIgual.le {n : ℕ} : TermoDoIgual n → (Fin n → Bool) → Bool
  | .letra i, x => x i
  | .const b, _ => b
  | .igual s t, x => codigo (s.le x) (t.le x)
```

**def** `TGLExt.ALuzEOZeroModular.somaNosCantos`

> A soma (ou exclusivo) de uma leitura nos quatro cantos do quadrado de duas letras.

```lean
def somaNosCantos (f : (Fin 2 → Bool) → Bool) : Bool :=
  xor (xor (f ![false, false]) (f ![true, false])) (xor (f ![false, true]) (f ![true, true]))
```

**theorem** `TGLExt.ALuzEOZeroModular.codigo_nos_cantos` (proof elided · prova elidida)

```lean
theorem codigo_nos_cantos (p1 p2 p3 p4 q1 q2 q3 q4 : Bool)
    (hp : xor (xor p1 p2) (xor p3 p4) = false) (hq : xor (xor q1 q2) (xor q3 q4) = false) :
    xor (xor (codigo p1 q1) (codigo p2 q2)) (xor (codigo p3 q3) (codigo p4 q4)) = false := …
```

**theorem** `TGLExt.ALuzEOZeroModular.so_com_o_igual_a_soma_nos_cantos_e_zero` (proof elided · prova elidida)

> ★★ SÓ COM O “=”, A SOMA NOS CANTOS É ZERO (a assinatura das leituras afins).

```lean
theorem so_com_o_igual_a_soma_nos_cantos_e_zero (t : TermoDoIgual 2) :
    somaNosCantos t.le = false := …
```

**theorem** `TGLExt.ALuzEOZeroModular.so_o_igual_nao_gera_o_e` (proof elided · prova elidida)

> ★★★ PAREDE: SÓ O “=” NÃO GERA O “E”: nenhum termo feito só de igualdades lê `x₀ ∧ x₁`.

```lean
theorem so_o_igual_nao_gera_o_e :
    ¬ ∃ t : TermoDoIgual 2, ∀ x : Fin 2 → Bool, t.le x = (x 0 && x 1) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_igual_com_a_interseccao_gera_tudo` (proof elided · prova elidida)

> ★★★ O “=” COM A INTERSECÇÃO GERA TODO O CÓDIGO: toda leitura `f` de `n` letras vale em `x` se e
>     só se há uma palavra `a` em que `f` vale e `x` está na intersecção das igualdades `xᵢ = aᵢ`; e o
>     “não” é a igualdade ao 0.

```lean
theorem o_igual_com_a_interseccao_gera_tudo {n : ℕ} (f : (Fin n → Bool) → Bool)
    (x : Fin n → Bool) :
    (f x = true ↔ ∃ a : Fin n → Bool, f a = true ∧ ∀ i, codigo (x i) (a i) = true) ∧
      ∀ p : Bool, codigo p false = !p := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_sinal_de_igual_gera_o_codigo` (proof elided · prova elidida)

> ★★★★ O SINAL DE IGUAL GERA O CÓDIGO.
>     (i) o “=” instaura a partição, e no bit as classes são `{0}` e `{1}`;
>     (ii) a operação binária `u = v`, lida pelo corte, é o dígito do triplo espectral do par, de
>     KO-dimensão 1;
>     (iii) PAREDE: só com o “=” não sai o “e”;
>     (iv) com a intersecção, o “=” gera toda leitura, e o “não” é a igualdade ao 0.

```lean
theorem o_sinal_de_igual_gera_o_codigo :
    ((∀ r : Setoid Bool, Setoid.IsPartition r.classes) ∧
      ∀ u : Bool, {v : Bool | codigo u v = true} = {u}) ∧
    (OPostoDoCorte.matrizDoCorte (fun u v : Fin 2 => decide (u = v))
        = OTriploEspectralDoPar.digito (fun _ => 0) ∧
      ∀ n : Fin 8, OTriploEspectralDoPar.KODim n 1 (-1) 0 ↔ n = 1) ∧
    (¬ ∃ t : TermoDoIgual 2, ∀ x : Fin 2 → Bool, t.le x = (x 0 && x 1)) ∧
    ((∀ (n : ℕ) (f : (Fin n → Bool) → Bool) (x : Fin n → Bool),
        f x = true ↔ ∃ a : Fin n → Bool, f a = true ∧ ∀ i, codigo (x i) (a i) = true) ∧
      ∀ p : Bool, codigo p false = !p) := …
```

**def** `TGLExt.ALuzEOZeroModular.faseDoEspectro`

> A fase do espectro, como no artigo do toro, medida em voltas de `ℝ/ℤ`:
>     θ/2π = (x − λ_min)/(λ_max − λ_min).

```lean
noncomputable def faseDoEspectro (a b x : ℝ) : UnitAddCircle := (((x - a) / (b - a) : ℝ) : UnitAddCircle)
```

**theorem** `TGLExt.ALuzEOZeroModular.as_bordas_se_colam` (proof elided · prova elidida)

> ★★ AS DUAS BORDAS DO ESPECTRO SE COLAM NA VOLTA.

```lean
theorem as_bordas_se_colam (a b : ℝ) (h : a < b) :
    faseDoEspectro a b a = faseDoEspectro a b b := …
```

**theorem** `TGLExt.ALuzEOZeroModular.so_as_bordas_se_colam` (proof elided · prova elidida)

> ★★★ SÓ AS BORDAS SE COLAM: dentro do espectro, duas leituras têm a mesma fase se e só se são
>     a mesma, ou são as duas bordas. A volta nasce da borda.

```lean
theorem so_as_bordas_se_colam (a b : ℝ) (h : a < b) {x y : ℝ}
    (hx : x ∈ Set.Icc a b) (hy : y ∈ Set.Icc a b) :
    faseDoEspectro a b x = faseDoEspectro a b y ↔
      x = y ∨ (x = a ∧ y = b) ∨ (x = b ∧ y = a) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_borda_de_wigner_fecha_a_volta` (proof elided · prova elidida)

> ★★ A BORDA DE WIGNER FECHA A VOLTA: as bordas ±2σ do espectro do ruído caem no mesmo ponto.

```lean
theorem a_borda_de_wigner_fecha_a_volta (σ : ℝ) (hσ : 0 < σ) :
    faseDoEspectro (-2 * σ) (2 * σ) (-2 * σ) = faseDoEspectro (-2 * σ) (2 * σ) (2 * σ) := …
```

**abbrev** `TGLExt.ALuzEOZeroModular.Toro`

> O toro: duas voltas, uma por camada.

```lean
abbrev Toro := UnitAddCircle × UnitAddCircle
```

**def** `TGLExt.ALuzEOZeroModular.diagonalDoToro`

> A diagonal do toro: onde as duas voltas são iguais, o “=” no toro.

```lean
def diagonalDoToro : Set Toro := {p | p.1 = p.2}
```

**def** `TGLExt.ALuzEOZeroModular.meiaVolta`

> Meia volta.

```lean
noncomputable def meiaVolta : UnitAddCircle := ((1 / 2 : ℝ) : UnitAddCircle)
```

**def** `TGLExt.ALuzEOZeroModular.quartoDeVolta`

> Um quarto de volta.

```lean
noncomputable def quartoDeVolta : UnitAddCircle := ((1 / 4 : ℝ) : UnitAddCircle)
```

**def** `TGLExt.ALuzEOZeroModular.meia`

> O bit numa volta: `0` ou meia volta.

```lean
noncomputable def meia : Bool → UnitAddCircle
  | false => 0
  | true => meiaVolta
```

**theorem** `TGLExt.ALuzEOZeroModular.meiaVolta_ne_zero` (proof elided · prova elidida)

```lean
theorem meiaVolta_ne_zero : meiaVolta ≠ 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.meiaVolta_dobra` (proof elided · prova elidida)

```lean
theorem meiaVolta_dobra : (2 : ℕ) • meiaVolta = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.neg_meiaVolta` (proof elided · prova elidida)

```lean
theorem neg_meiaVolta : -meiaVolta = meiaVolta := …
```

**theorem** `TGLExt.ALuzEOZeroModular.neg_meia` (proof elided · prova elidida)

```lean
theorem neg_meia (b : Bool) : -meia b = meia b := …
```

**theorem** `TGLExt.ALuzEOZeroModular.meia_dobra` (proof elided · prova elidida)

```lean
theorem meia_dobra (b : Bool) : (2 : ℕ) • meia b = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.meia_injetiva` (proof elided · prova elidida)

```lean
theorem meia_injetiva : Function.Injective meia := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_torcao_dois_da_volta` (proof elided · prova elidida)

> ★★★ A 2-TORÇÃO DA VOLTA É O BIT: `2x = 0` na volta se e só se `x` é `0` ou meia volta.

```lean
theorem a_torcao_dois_da_volta (x : UnitAddCircle) : (2 : ℕ) • x = 0 ↔ ∃ b, meia b = x := …
```

**theorem** `TGLExt.ALuzEOZeroModular.os_meios_do_toro_sao_o_psibit` (proof elided · prova elidida)

> ★★★ OS MEIOS DO TORO SÃO O PSIBIT: os pontos de meia volta do toro (`2p = 0`) são os quatro
>     estados `(u, v)` de dois bits, um por volta, sem repetição.

```lean
theorem os_meios_do_toro_sao_o_psibit :
    (∀ p : Toro, (2 : ℕ) • p = 0 ↔ ∃ u v : Bool, ((meia u, meia v) : Toro) = p) ∧
      Function.Injective (fun w : Bool × Bool => ((meia w.1, meia w.2) : Toro)) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_fase_entre_as_voltas` (proof elided · prova elidida)

> ★★ A FASE ENTRE AS DUAS VOLTAS é `e^{2πi(x−y)} = e^{2πix}·(e^{2πiy})⁻¹`, e vale 1 se e só se o
>     ponto está na diagonal: o “=” no toro.

```lean
theorem a_fase_entre_as_voltas (p : Toro) :
    AddCircle.toCircle (p.1 - p.2) = AddCircle.toCircle p.1 * (AddCircle.toCircle p.2)⁻¹ ∧
      (AddCircle.toCircle (p.1 - p.2) = 1 ↔ p ∈ diagonalDoToro) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.a_meia_volta_no_circulo` (proof elided · prova elidida)

```lean
theorem a_meia_volta_no_circulo : (AddCircle.toCircle meiaVolta : ℂ) = -1 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_operador_algebrico_e_a_fase_nos_meios` (proof elided · prova elidida)

> ★★★ O OPERADOR ALGÉBRICO TGL É A FASE ENTRE AS VOLTAS LIDA NOS MEIOS: no ponto `(u, v)` do
>     PsiBit, a fase vale `1` onde o código diz V (`u = v`, na diagonal) e `−1` onde diz F.

```lean
theorem o_operador_algebrico_e_a_fase_nos_meios (u v : Bool) :
    (AddCircle.toCircle (meia u - meia v) : ℂ) = if codigo u v then 1 else -1 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.sem_distincao_o_toro_cai_na_diagonal` (proof elided · prova elidida)

> ★★★ SEM DISTINÇÃO O TORO CAI NA DIAGONAL S¹: com as duas camadas iguais, a imagem é a
>     diagonal, que é uma volta (cópia contínua e injetiva do círculo), e não é o toro.

```lean
theorem sem_distincao_o_toro_cai_na_diagonal :
    Set.range (fun x : UnitAddCircle => ((x, x) : Toro)) = diagonalDoToro ∧
      Function.Injective (fun x : UnitAddCircle => ((x, x) : Toro)) ∧
      Continuous (fun x : UnitAddCircle => ((x, x) : Toro)) ∧
      ((0 : UnitAddCircle), meiaVolta) ∉ diagonalDoToro := …
```

**def** `TGLExt.ALuzEOZeroModular.defasagemDeMiguel`

> A defasagem de Miguel entre as camadas, em voltas: θ_M/2π, com θ_M = arcsin √betatgl.

```lean
noncomputable def defasagemDeMiguel (betatgl : ℝ) : ℝ := Real.arcsin (Real.sqrt betatgl) / (2 * Real.pi)
```

**theorem** `TGLExt.ALuzEOZeroModular.a_defasagem_de_miguel_abre_o_toro` (proof elided · prova elidida)

> ★★★ A DEFASAGEM DE MIGUEL ABRE O TORO: a segunda camada, defasada de θ_M = arcsin √betatgl,
>     fica na diagonal se e só se betatgl = 0.

```lean
theorem a_defasagem_de_miguel_abre_o_toro (betatgl : ℝ) (hb : 0 ≤ betatgl) (x : UnitAddCircle) :
    ((x, x + ((defasagemDeMiguel betatgl : ℝ) : UnitAddCircle)) : Toro) ∈ diagonalDoToro ↔
      betatgl = 0 := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_operador_le_a_volta_so_mod_dois` (proof elided · prova elidida)

> ★★★ PAREDE: O OPERADOR LÊ A VOLTA SÓ MÓDULO 2. Nos meios, as fases `x − y` e `x + y`
>     coincidem; no toro, não (em `(0, ¼)`). Os quatro pontos do PsiBit não fixam a volta inteira.

```lean
theorem o_operador_le_a_volta_so_mod_dois :
    (∀ u v : Bool,
        AddCircle.toCircle (meia u - meia v) = AddCircle.toCircle (meia u + meia v)) ∧
      AddCircle.toCircle ((0 : UnitAddCircle) - quartoDeVolta) ≠
        AddCircle.toCircle ((0 : UnitAddCircle) + quartoDeVolta) := …
```

**theorem** `TGLExt.ALuzEOZeroModular.o_operador_algebrico_tgl_e_o_toro` (proof elided · prova elidida)

> ★★★★ O OPERADOR ALGÉBRICO TGL E O TORO.
>     (i) a volta nasce da borda: só as duas bordas do espectro se colam (a de Wigner, ±2σ, também);
>     (ii) os pontos de meia volta do toro são os quatro estados do PsiBit, um bit por volta;
>     (iii) o operador algébrico TGL {[1=1=V][1=0=F]} é a fase entre as duas voltas lida nos meios:
>     1 na diagonal (o “=” no toro), −1 fora;
>     (iv) sem distinção o toro cai na diagonal S¹; a defasagem θ_M = arcsin √betatgl abre o toro se e
>     só se betatgl > 0;
>     (v) PAREDE: nos meios, o operador lê a volta só módulo 2.

```lean
theorem o_operador_algebrico_tgl_e_o_toro :
    (∀ (a b : ℝ), a < b → ∀ x y : ℝ, x ∈ Set.Icc a b → y ∈ Set.Icc a b →
        (faseDoEspectro a b x = faseDoEspectro a b y ↔
          x = y ∨ (x = a ∧ y = b) ∨ (x = b ∧ y = a))) ∧
    (∀ σ : ℝ, 0 < σ →
        faseDoEspectro (-2 * σ) (2 * σ) (-2 * σ) = faseDoEspectro (-2 * σ) (2 * σ) (2 * σ)) ∧
    (∀ p : Toro, (2 : ℕ) • p = 0 ↔ ∃ u v : Bool, ((meia u, meia v) : Toro) = p) ∧
    (∀ u v : Bool, (AddCircle.toCircle (meia u - meia v) : ℂ) = if codigo u v then 1 else -1) ∧
    (∀ p : Toro, AddCircle.toCircle (p.1 - p.2) = 1 ↔ p ∈ diagonalDoToro) ∧
    Set.range (fun x : UnitAddCircle => ((x, x) : Toro)) = diagonalDoToro ∧
    (∀ betatgl : ℝ, 0 ≤ betatgl → ∀ x : UnitAddCircle,
        (((x, x + ((defasagemDeMiguel betatgl : ℝ) : UnitAddCircle)) : Toro) ∈ diagonalDoToro ↔
          betatgl = 0)) ∧
    AddCircle.toCircle ((0 : UnitAddCircle) - quartoDeVolta) ≠
        AddCircle.toCircle ((0 : UnitAddCircle) + quartoDeVolta) := …
```

