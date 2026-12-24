<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 172 of 180 · parte 172 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_171.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_173.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.QWEN.ConexaoKMSGKLS` · v419 · 33 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/ConexaoKMSGKLS.lean)

> # O gerador da TGL na fórmula (a leitura KMS/GKLS é [ONTO])
>
> O espaço de Hilbert é o das funções das `2ⁿ` atribuições em `ℂ`, e o hamiltoniano é diagonal, com energia
> `Σⱼ cⱼ(x)`. O `gapEspectral` nomeia o gap do gerador da TGL na fórmula, `G = β_TGL (P − 1)`, com `P` o projetor nos Nomes (as atribuições de energia zero):
>
> * `projetor_idempotente`; ★ `gerador_anula_os_nomes` (`G(Pv) = 0`) e ★ `gerador_no_complemento`
>   (`G(v − Pv) = −β_TGL (v − Pv)`); ★ `gerador_anula_so_os_nomes` (`G w = 0` se e só se `P w = w`: os Nomes são exatamente o núcleo de `G`); ★ `os_autovalores_do_gerador` (se `G w = μ w` com `w ≠ 0`, então `μ = 0` e há Nome, ou `μ = −β_TGL` e há palavra que não é Nome); ★ `a_base_e_autovetor` (cada vetor `|x⟩` da base computacional é autovetor: `0` se `x` é Nome, `−β_TGL` se não é). O gap `gapEspectral` é, por definição, `β_TGL = betatgl`, o mesmo em toda fórmula e em todo
>   `n`: não é exponencialmente pequeno.
> * `gapEspectralPolinomial_vale`: o enunciado `gap ≥ 1/p(n)`, com `p(n) > 0`, vale, com `p` constante;
>   `gapEspectralPolinomial_iff`: como tipado, o enunciado é só a positividade do gap (`n` não entra, e `p`
>   não precisa ser polinômio).
> * parede ★ `o_projetor_le_o_nome`: `P 1 ≠ 0` se e só se há Nome. O gap não depende da fórmula; que o custo esteja em escrever `P`, isto é, em ler o Nome, é leitura [ONTO]; haver uma máquina de fita com relógio polinomial que, lendo só a fórmula, escreve o bit do zero da Lagrangiana equivale a `AFronteira` (`a_lagrangiana_na_fita_e_a_fronteira`).
>
> ## O sinal negativo do acoplamento
>
> Na `lagrangiana` o acoplamento não age: ela é `+H` (o custo que se minimiza) e `β_TGL` só aparece
> como cota. O sinal entra aqui, em três teoremas (a seletora, o passo e o fluxo): na seletora, `A_C = −H` e o núcleo não depende do sinal; no passo e no fluxo, com `β_TGL`, o sinal pesa por `1 − β_TGL`:
>
> * ★ `a_seletora_anula_so_os_nomes`: `A_C = −H` (`seletoraDaFormula`, na mesma forma que o `MinimoFuncionalDeEnergia.seletora`
>   do kernel, escrita na base computacional; nenhum termo liga as duas), com `H(x) = L(x, 0)` (`lagrangiana_sem_multiplicadores`);
>   `A_C v = 0 ↔ P v = v`.
> * ★ `passo_iterado`: o passo `v ↦ v + G v` aplicado `k` vezes é `P v + (1 − β_TGL)ᵏ (v − P v)`;
>   `o_sinal_negativo_apaga_o_que_nao_e_nome`: o limite é `P v`.
> * ★ `fluxo_iterado`, `o_fluxo_da_lagrangiana_deixa_so_os_nomes`: o fluxo da própria Lagrangiana com o sinal,
>   `v x ↦ (1 − β_TGL)^{L(x, 0)} v x` (isto é, `exp(−s L)` com `e^{−s} = 1 − β_TGL`), aplicado `k` vezes, tende a
>   `P v`: fora dos Nomes `L(x, 0) > 0` e o peso `((1 − β_TGL)^{L(x, 0)})ᵏ` tende a zero; que caia pelo menos como `(1 − β_TGL)ᵏ` (pois `L ≥ 1`, `um_le_lagrangiana`) é a conta, fora do tipo. Este passo não usa `P`.
>
> O sinal faz a sua função: no limite dos passos, só resta o que é Nome. Ler o limite numa palavra continua sendo ler o Nome
> (`o_projetor_le_o_nome`); na fita, `AFronteira` [OPEN].
>
> Nenhum estado KMS nem semigrupo GKLS está tipado neste módulo: ler `G` como gerador d …

**abbrev** `Fronteira418.QWEN.espacoHilbert`

> O espaço de Hilbert da fórmula: amplitudes nas `2ⁿ` atribuições (a base computacional `|x⟩`).

```lean
abbrev espacoHilbert (n : ℕ) : Type := (Fin n → Bool) → ℂ
```

**def** `Fronteira418.QWEN.baseComputacional`

> O vetor da base computacional `|x⟩`.

```lean
noncomputable def baseComputacional {n : ℕ} (x : Fin n → Bool) : espacoHilbert n :=
  fun y => if x = y then 1 else 0
```

**def** `Fronteira418.QWEN.Hamiltoniano`

> O hamiltoniano diagonal: a energia de `|x⟩` é o número de cláusulas violadas.

```lean
noncomputable def Hamiltoniano {n : ℕ} (φ : Formula n) (x : Fin n → Bool) : ℂ :=
  ((∑ j, custoClausula φ j x : ℝ) : ℂ)
```

**def** `Fronteira418.QWEN.estadoClassico`

> Um estado clássico: uma distribuição de probabilidade nas atribuições.

```lean
def estadoClassico {n : ℕ} (p : (Fin n → Bool) → ℝ) : Prop :=
  (∀ x, 0 ≤ p x) ∧ ∑ x, p x = 1
```

**def** `Fronteira418.QWEN.energiaEsperada`

> A energia esperada `Σₓ p(x) E(x)`.

```lean
noncomputable def energiaEsperada {n : ℕ} (φ : Formula n) (p : (Fin n → Bool) → ℝ) : ℝ :=
  ∑ x, p x * ∑ j, custoClausula φ j x
```

**def** `Fronteira418.QWEN.entropiaClassica`

> A entropia de um estado clássico, `−Σₓ p(x) log p(x)`.

```lean
noncomputable def entropiaClassica {n : ℕ} (p : (Fin n → Bool) → ℝ) : ℝ :=
  -∑ x, p x * Real.log (p x)
```

**def** `Fronteira418.QWEN.energiaLivre`

> A energia livre `F = ⟨H⟩ − (1/β) S`.

```lean
noncomputable def energiaLivre {n : ℕ} (φ : Formula n) (β : ℝ) (p : (Fin n → Bool) → ℝ) : ℝ :=
  energiaEsperada φ p - (1 / β) * entropiaClassica p
```

**def** `Fronteira418.QWEN.projetorNomes`

> O projetor nos Nomes: guarda as amplitudes das atribuições de energia zero.

```lean
noncomputable def projetorNomes {n : ℕ} (φ : Formula n) (v : espacoHilbert n) : espacoHilbert n :=
  fun x => if lagrangiana φ x (fun _ => 0) = 0 then v x else 0
```

**def** `Fronteira418.QWEN.geradorTGL`

> O gerador da TGL na fórmula: `G = β_TGL (P − 1)`.

```lean
noncomputable def geradorTGL (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    espacoHilbert n :=
  fun x => (β_TGL c : ℂ) * (projetorNomes φ v x - v x)
```

**theorem** `Fronteira418.QWEN.projetor_idempotente` (proof elided · prova elidida)

```lean
theorem projetor_idempotente {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    projetorNomes φ (projetorNomes φ v) = projetorNomes φ v := …
```

**theorem** `Fronteira418.QWEN.projetor_do_complemento` (proof elided · prova elidida)

```lean
theorem projetor_do_complemento {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    projetorNomes φ (v - projetorNomes φ v) = 0 := …
```

**theorem** `Fronteira418.QWEN.gerador_anula_os_nomes` (proof elided · prova elidida)

> ★ O gerador anula os Nomes: `G(Pv) = 0`; que os Nomes sejam exatamente o núcleo, `G w = 0 → P w = w`, é `gerador_anula_so_os_nomes`.

```lean
theorem gerador_anula_os_nomes (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    geradorTGL c φ (projetorNomes φ v) = 0 := …
```

**theorem** `Fronteira418.QWEN.gerador_no_complemento` (proof elided · prova elidida)

> ★ No complemento dos Nomes o gerador é `−β_TGL`: `G(v − Pv) = −β_TGL (v − Pv)`.

```lean
theorem gerador_no_complemento (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    geradorTGL c φ (v - projetorNomes φ v) = (-(β_TGL c : ℂ)) • (v - projetorNomes φ v) := …
```

**theorem** `Fronteira418.QWEN.gerador_anula_so_os_nomes` (proof elided · prova elidida)

> ★ Os Nomes são exatamente o núcleo do gerador: `G w = 0` se e só se `P w = w`.

```lean
theorem gerador_anula_so_os_nomes (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (w : espacoHilbert n) :
    geradorTGL c φ w = 0 ↔ projetorNomes φ w = w := …
```

**theorem** `Fronteira418.QWEN.os_autovalores_do_gerador` (proof elided · prova elidida)

> ★ Os autovalores do gerador: se `G w = μ w` com `w ≠ 0`, então `μ = 0` e há Nome, ou `μ = −β_TGL` e há
> palavra que não é Nome.

```lean
theorem os_autovalores_do_gerador (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (w : espacoHilbert n)
    (μ : ℂ) (hw : w ≠ 0) (h : geradorTGL c φ w = μ • w) :
    (μ = 0 ∧ ∃ x, lagrangiana φ x (fun _ => 0) = 0) ∨
      (μ = -(β_TGL c : ℂ) ∧ ∃ x, lagrangiana φ x (fun _ => 0) ≠ 0) := …
```

**theorem** `Fronteira418.QWEN.a_base_e_autovetor` (proof elided · prova elidida)

> ★ Cada vetor da base computacional é autovetor do gerador: autovalor `0` na palavra que é Nome, `−β_TGL`
> na que não é.

```lean
theorem a_base_e_autovetor (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (x : Fin n → Bool) :
    geradorTGL c φ (baseComputacional x) =
      (if lagrangiana φ x (fun _ => 0) = 0 then (0 : ℂ) else -(β_TGL c : ℂ)) • baseComputacional x := …
```

**def** `Fronteira418.QWEN.gapEspectral`

> O gap espectral do gerador da TGL, definido como `β_TGL`; os autovalores do gerador são `0`, só se há Nome, e `−β_TGL`, só se há palavra que não é Nome (`os_autovalores_do_gerador`, `a_base_e_autovetor`).

```lean
def gapEspectral (c : TGLExt.TGLCoupling) : ℝ := β_TGL c
```

**def** `Fronteira418.QWEN.gapEspectralPolinomial`

> O enunciado: o gap é pelo menos `1/p(n)` para algum `p` com `p(n) > 0`; sem a positividade, `p = 0` daria `1/0 = 0` no Lean, e o enunciado não diria nada. Como tipado, `n` não entra e `p` não precisa ser polinômio: o enunciado é a
> positividade do gap (`gapEspectralPolinomial_iff`).

```lean
def gapEspectralPolinomial (c : TGLExt.TGLCoupling) (n : ℕ) : Prop :=
  ∃ p : ℕ → ℕ, 0 < p n ∧ 1 / (p n : ℝ) ≤ gapEspectral c
```

**theorem** `Fronteira418.QWEN.gapEspectralPolinomial_vale` (proof elided · prova elidida)

```lean
theorem gapEspectralPolinomial_vale (c : TGLExt.TGLCoupling) (n : ℕ) : gapEspectralPolinomial c n := …
```

**theorem** `Fronteira418.QWEN.gapEspectralPolinomial_iff` (proof elided · prova elidida)

> Como tipado, o enunciado `gapEspectralPolinomial` é só a positividade do gap: `n` não entra, e `p`
> não precisa ser polinômio; aqui os dois lados valem (`gapEspectralPolinomial_vale`, `β_TGL_pos`), e a equivalência para um gap qualquer não está tipada.

```lean
theorem gapEspectralPolinomial_iff (c : TGLExt.TGLCoupling) (n : ℕ) :
    gapEspectralPolinomial c n ↔ 0 < gapEspectral c := …
```

**theorem** `Fronteira418.QWEN.o_projetor_le_o_nome` (proof elided · prova elidida)

> ★ Parede: o projetor nos Nomes lê o Nome. `P 1 ≠ 0` se e só se a fórmula tem Nome.

```lean
theorem o_projetor_le_o_nome {n : ℕ} (φ : Formula n) :
    projetorNomes φ (fun _ => 1) ≠ 0 ↔ decideSAT φ = true := …
```

**theorem** `Fronteira418.QWEN.projetorNomes_pos` (proof elided · prova elidida)

```lean
theorem projetorNomes_pos {n : ℕ} (φ : Formula n) (v : espacoHilbert n) (x : Fin n → Bool)
    (h : lagrangiana φ x (fun _ => 0) = 0) : projetorNomes φ v x = v x := …
```

**theorem** `Fronteira418.QWEN.projetorNomes_neg` (proof elided · prova elidida)

```lean
theorem projetorNomes_neg {n : ℕ} (φ : Formula n) (v : espacoHilbert n) (x : Fin n → Bool)
    (h : ¬ lagrangiana φ x (fun _ => 0) = 0) : projetorNomes φ v x = 0 := …
```

**theorem** `Fronteira418.QWEN.lagrangiana_sem_multiplicadores` (proof elided · prova elidida)

> Sem multiplicadores a Lagrangiana é a energia: `L(x, 0) = Σⱼ cⱼ(x)`.

```lean
theorem lagrangiana_sem_multiplicadores {n : ℕ} (φ : Formula n) (x : Fin n → Bool) :
    lagrangiana φ x (fun _ => 0) = ∑ j, custoClausula φ j x := …
```

**theorem** `Fronteira418.QWEN.hamiltoniano_eq_zero_iff` (proof elided · prova elidida)

```lean
theorem hamiltoniano_eq_zero_iff {n : ℕ} (φ : Formula n) (x : Fin n → Bool) :
    Hamiltoniano φ x = 0 ↔ lagrangiana φ x (fun _ => 0) = 0 := …
```

**def** `Fronteira418.QWEN.seletoraDaFormula`

> A seletora da fórmula: `A_C = −H`, na mesma forma que o A_C do kernel, escrita na base
> computacional; nenhum termo liga as duas.

```lean
noncomputable def seletoraDaFormula {n : ℕ} (φ : Formula n) (v : espacoHilbert n) : espacoHilbert n :=
  fun x => -(Hamiltoniano φ x) * v x
```

**theorem** `Fronteira418.QWEN.a_seletora_anula_so_os_nomes` (proof elided · prova elidida)

> ★ `A_C v = 0` se e só se `v` mora nos Nomes (`P v = v`).

```lean
theorem a_seletora_anula_so_os_nomes {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    seletoraDaFormula φ v = 0 ↔ projetorNomes φ v = v := …
```

**def** `Fronteira418.QWEN.passo`

> O passo do gerador: `v ↦ v + G v`.

```lean
noncomputable def passo (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    espacoHilbert n :=
  v + geradorTGL c φ v
```

**theorem** `Fronteira418.QWEN.passo_iterado` (proof elided · prova elidida)

> ★ `k` passos: `P v + (1 − β_TGL)ᵏ (v − P v)`.

```lean
theorem passo_iterado (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) (k : ℕ) :
    (passo c φ)^[k] v =
      projetorNomes φ v + (((1 - β_TGL c) ^ k : ℝ) : ℂ) • (v - projetorNomes φ v) := …
```

**theorem** `Fronteira418.QWEN.o_sinal_negativo_apaga_o_que_nao_e_nome` (proof elided · prova elidida)

> ★ O sinal negativo apaga o que não é Nome: os passos tendem a `P v`.

```lean
theorem o_sinal_negativo_apaga_o_que_nao_e_nome (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n)
    (v : espacoHilbert n) (x : Fin n → Bool) :
    Filter.Tendsto (fun k : ℕ => (passo c φ)^[k] v x) Filter.atTop (nhds (projetorNomes φ v x)) := …
```

**def** `Fronteira418.QWEN.fluxo`

> O fluxo da Lagrangiana com o sinal: `v x ↦ (1 − β_TGL)^{L(x,0)} v x`, isto é, `exp(−s L)` com
> `e^{−s} = 1 − β_TGL`. Cada cláusula violada tira um fator `1 − β_TGL`; não usa `P`.

```lean
noncomputable def fluxo (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    espacoHilbert n :=
  fun x => (((1 - β_TGL c) ^ lagrangiana φ x (fun _ => 0) : ℝ) : ℂ) * v x
```

**theorem** `Fronteira418.QWEN.fluxo_iterado` (proof elided · prova elidida)

```lean
theorem fluxo_iterado (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) (k : ℕ)
    (x : Fin n → Bool) :
    (fluxo c φ)^[k] v x = (((1 - β_TGL c) ^ lagrangiana φ x (fun _ => 0) : ℝ) : ℂ) ^ k * v x := …
```

**theorem** `Fronteira418.QWEN.o_fluxo_da_lagrangiana_deixa_so_os_nomes` (proof elided · prova elidida)

> ★ O fluxo da Lagrangiana deixa só os Nomes: `fluxoᵏ v → P v`.

```lean
theorem o_fluxo_da_lagrangiana_deixa_so_os_nomes (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n)
    (v : espacoHilbert n) (x : Fin n → Bool) :
    Filter.Tendsto (fun k : ℕ => (fluxo c φ)^[k] v x) Filter.atTop (nhds (projetorNomes φ v x)) := …
```

### `TGLExt.Fronteira418.QWEN.ConstantesTGL` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/ConstantesTGL.lean)

> # Constantes da TGL, ligadas ao kernel
>
> O acoplamento é o do kernel: `betatgl` lido do `TGLCoupling` em runtime (nada hardcoded), e `β_TGL` é o mesmo
> número com outro nome. As cotas `β_TGL_pos` e `β_TGL_lt_one` são teoremas (`beta_pos`, `beta_lt_one` do acoplamento), e no
> acoplamento construído de α vale `β = α·√e` (`TheWholeIsOne.couplingOfAlpha_beta`).
>
> `CotaIntegralDaRenuncia μ = Σⱼ μⱼ`. A `ConjecturaCotaPolinomial` está escrita com as condições KKT em `ALagrangianaDaTGL`, onde se prova que,
> assim enunciada, é falsa (`conjecturaCotaPolinomial_falsa`).
>
> Sem sorry, sem axioma novo.

**def** `Fronteira418.QWEN.betatgl`

> O acoplamento da TGL, lido do `TGLCoupling` em runtime.

```lean
def betatgl (c : TGLCoupling) : ℝ := c.beta
```

**abbrev** `Fronteira418.QWEN.β_TGL`

> Outro nome para o mesmo número: `β_TGL = betatgl`.

```lean
abbrev β_TGL (c : TGLCoupling) : ℝ := betatgl c
```

**theorem** `Fronteira418.QWEN.β_TGL_pos` (proof elided · prova elidida)

```lean
theorem β_TGL_pos (c : TGLCoupling) : 0 < β_TGL c := …
```

**theorem** `Fronteira418.QWEN.β_TGL_lt_one` (proof elided · prova elidida)

```lean
theorem β_TGL_lt_one (c : TGLCoupling) : β_TGL c < 1 := …
```

**theorem** `Fronteira418.QWEN.β_TGL_da_emergencia` (proof elided · prova elidida)

> No acoplamento construído de α, `β_TGL = α·√e`.

```lean
theorem β_TGL_da_emergencia (α : ℝ) (h0 : 0 < α) (h1 : α < Real.exp (-(1 / 2))) :
    β_TGL (TheWholeIsOne.couplingOfAlpha α h0 h1) = α * Real.sqrt (Real.exp 1) := …
```

**def** `Fronteira418.QWEN.CotaIntegralDaRenuncia`

> A cota integral da renúncia: a soma dos multiplicadores.

```lean
def CotaIntegralDaRenuncia {m : ℕ} (μ : Fin m → ℝ) : ℝ := ∑ j : Fin m, μ j
```

### `TGLExt.Fronteira418.QWEN.MapaDeBloqueios` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/MapaDeBloqueios.lean)

> # Mapa de Bloqueios, com os teoremas
>
> Cada bloqueio está tipado: seis estão marcados como fechados, cada um com um enunciado em teorema ou parede (na casa dos pombos, a insatisfatibilidade; a cota exponencial de Haken é [KNOWN], fora do kernel), e um fica [OPEN],
> que é `AFronteira`. A marca `resolvivel` de cada entrada é posta na lista, e `contagemBloqueios` só conta as
> marcas: nenhum termo liga uma marca a um teorema.
> O mapa abaixo dá, para cada entrada, o nome do teorema que a fecha (ou, na entrada [OPEN], que a isola); `o_mapa_em_teorema` junta um
> enunciado de cada entrada num termo só, para que o mapa não seja só texto.
>
> | # | Bloqueio | Estado | Teorema |
> |---|---|---|---|
> | 1 | β_TGL não construtivo | resolvido: é o `betatgl` do acoplamento, em runtime | `β_TGL_pos`, `β_TGL_lt_one`, `β_TGL_da_emergencia` |
> | 2 | decideSAT exponencial | [OPEN] | `a_lagrangiana_na_fita_e_a_fronteira` (⇔ `AFronteira`) |
> | 3 | Hessiana indefinida | parede: o termo dá só a Hessiana que não é semidefinida positiva, e “indefinida” é o nome do bloqueio | `hessiana_nao_e_semidefinida` |
> | 4 | PHP exponencial | a fórmula verdadeira está tipada e sem Nome; a cota exponencial de Haken (1985) é [KNOWN] e não está tipada no kernel; a família `phpCNF` tem a diagonal | `PHP_insatisfativel`, `a_diagonal_muda_o_sentido` |
> | 5 | CotaIntegral exponencial | refutada como enunciada | `conjecturaCotaPolinomial_falsa` |
> | 6 | Mínimos KKT múltiplos | corrigido | `eusounadaEresiduoZero`, `ponteComDecideSAT` |
> | 7 | Gap espectral (a leitura KMS/GKLS é [ONTO]) | o gap é `betatgl`, por definição; no limite dos passos o gerador deixa só o que é Nome; que o custo esteja em escrever o projetor é leitura [ONTO] | `gerador_no_complemento`, `o_sinal_negativo_apaga_o_que_nao_e_nome`, `o_fluxo_da_lagrangiana_deixa_so_os_nomes`, `o_projetor_le_o_nome` |
>
> Sem sorry, sem axioma novo.

**structure** `Fronteira418.QWEN.Bloqueio`

> Um bloqueio da formalização (os campos do original, mais o teorema que o fecha).

```lean
structure Bloqueio where
  /-- Nome do bloqueio -/
  nome : String
  /-- Onde ocorre (módulo e definição) -/
  localizacao : String
  /-- O que falta para fechar -/
  oQueFalta : String
  /-- Equivalência ou estado -/
  equivalencia : String
  /-- Marcado como fechado em teorema (teorema ou parede)? A marca é posta na lista; nenhum termo a liga ao teorema. -/
  resolvivel : Bool
  /-- O teorema que fecha a entrada (ou que a isola) -/
  teorema : String
```

**def** `Fronteira418.QWEN.bloqueios`

> Os sete bloqueios e o estado de cada um.

```lean
def bloqueios : List Bloqueio := …
```

**theorem** `Fronteira418.QWEN.contagemBloqueios` (proof elided · prova elidida)

> Contagem das marcas: seis entradas marcadas como fechadas, uma [OPEN]. A marca `resolvivel` é posta na lista, e este teorema só a conta: nenhum termo a liga aos enunciados, que estão em `o_mapa_em_teorema`, um por entrada.

```lean
theorem contagemBloqueios :
    (bloqueios.filter (fun b => b.resolvivel)).length = 6 ∧
    (bloqueios.filter (fun b => !b.resolvivel)).length = 1 := …
```

**theorem** `Fronteira418.QWEN.o_mapa_em_teorema` (proof elided · prova elidida)

> ★ O mapa em teorema: um enunciado de cada uma das sete entradas num termo só.

```lean
theorem o_mapa_em_teorema (c : TGLExt.TGLCoupling) :
    (0 < β_TGL c ∧ β_TGL c < 1) ∧
    (Nonempty (Turing.TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula
        codificaSaida zeroDaLagrangiana) ↔ TGLExt.AFronteiraNaLinguaClassica.AFronteira) ∧
    (∃ (x : Fin 2 → Bool) (v : Fin 2 → ℝ),
        ∑ i, ∑ k, v i * HessianaNegativa formulaDoPar x (fun _ => 0) i k * v k < 0) ∧
    (∀ n : ℕ, decideSAT (PHP_formula n) = false) ∧
    ¬ ConjecturaCotaPolinomial ∧
    (∀ (n : ℕ) (φ : Formula n), dual φ (fun _ => 0) = 0 ↔ decideSAT φ = true) ∧
    (∀ (n : ℕ) (φ : Formula n) (v : espacoHilbert n),
        geradorTGL c φ (v - projetorNomes φ v) = (-(β_TGL c : ℂ)) • (v - projetorNomes φ v)) := …
```

### `TGLExt.Fronteira418.QWEN.PombosFechamento` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/PombosFechamento.lean)

> # A casa dos pombos verdadeira, ligada à família `phpCNF`
>
> A fórmula é construída com as peças de `Fronteira418.PombosPHP` (`blocoPHP`, `parNegativoPHP`, `compPHP`,
> `varPHP`), sem o par diagonal `(u, u)`:
>
> * `phpVerdadeira p b`: os blocos positivos e os pares `¬u ∨ ¬v` no mesmo buraco com `u ≠ v`.
>   `PHP_formula n = phpVerdadeira (n + 1) n`.
> * ★ `phpVerdadeira_sem_nome`: sem Nome quando `b < p` (pombos numa função injetiva para os buracos).
>   `PHP_insatisfativel n`.
> * ★ `phpVerdadeira_tem_nome`: com Nome quando `p ≤ b` (o pombo `i` no buraco `i`).
> * `toda_clausula_da_verdadeira_esta_na_tipada`, `a_diagonal_esta_na_tipada`, ★ `a_diagonal_muda_o_sentido`:
>   com `1 ≤ p ≤ b`, a verdadeira tem Nome e a família `phpCNF` não (a diagonal `¬u ∨ ¬u` é `¬u`).
> * `na_casa_dos_pombos_a_lagrangiana_nunca_zera`: com `b < p`, `1 ≤ L` em todo `x`, `μ ≥ 0`.
>
> A cota exponencial de Haken (1985) para resolução em `PHP_formula n` (`n + 1` pombos em `n` buracos, sem a diagonal) é [KNOWN] e não está tipada no kernel.
>
> Sem sorry, sem axioma novo.

**def** `Fronteira418.QWEN.phpVerdadeira`

> A casa dos pombos verdadeira: blocos positivos e pares negativos no mesmo buraco com `u ≠ v`.

```lean
def phpVerdadeira (p b : ℕ) : Formula (p * b) :=
  (List.ofFn fun i : Fin p => blocoPHP (p := p) (b := b) i) ++
    (((List.finRange (p * b)) ×ˢ (List.finRange (p * b))).filterMap fun uv =>
      if compPHP (p := p) (b := b) uv.1 = compPHP uv.2 ∧ uv.1 ≠ uv.2 then
        some (parNegativoPHP uv.1 uv.2) else none)
```

**def** `Fronteira418.QWEN.PHP_formula`

> `n + 1` pombos, `n` buracos.

```lean
def PHP_formula (n : ℕ) : Formula ((n + 1) * n) := phpVerdadeira (n + 1) n
```

**theorem** `Fronteira418.QWEN.compPHP_varPHP` (proof elided · prova elidida)

```lean
theorem compPHP_varPHP {p b : ℕ} (i : Fin p) (j : Fin b) : compPHP (varPHP i j) = j := …
```

**theorem** `Fronteira418.QWEN.varPHP_injective` (proof elided · prova elidida)

```lean
theorem varPHP_injective {p b : ℕ} {i k : Fin p} {j l : Fin b} (h : varPHP i j = varPHP k l) :
    i = k ∧ j = l := …
```

**theorem** `Fronteira418.QWEN.bloco_na_verdadeira` (proof elided · prova elidida)

```lean
theorem bloco_na_verdadeira {p b : ℕ} (i : Fin p) : blocoPHP (p := p) (b := b) i ∈ phpVerdadeira p b := …
```

**theorem** `Fronteira418.QWEN.par_na_verdadeira` (proof elided · prova elidida)

```lean
theorem par_na_verdadeira {p b : ℕ} (u v : Fin (p * b)) (hc : compPHP u = compPHP v) (hne : u ≠ v) :
    parNegativoPHP u v ∈ phpVerdadeira p b := …
```

**theorem** `Fronteira418.QWEN.phpVerdadeira_sem_nome` (proof elided · prova elidida)

> ★ A casa dos pombos verdadeira não tem Nome quando há mais pombos que buracos.

```lean
theorem phpVerdadeira_sem_nome {p b : ℕ} (h : b < p) : ¬ SAT (phpVerdadeira p b) := …
```

**theorem** `Fronteira418.QWEN.PHP_insatisfativel` (proof elided · prova elidida)

```lean
theorem PHP_insatisfativel (n : ℕ) : decideSAT (PHP_formula n) = false := …
```

**def** `Fronteira418.QWEN.ocupacaoDiagonal`

> A ocupação diagonal: o pombo `i` no buraco de mesmo índice.

```lean
def ocupacaoDiagonal (p b : ℕ) (v : Fin (p * b)) : Bool :=
  decide ((finProdFinEquiv.symm v).1.val = (finProdFinEquiv.symm v).2.val)
```

**theorem** `Fronteira418.QWEN.phpVerdadeira_tem_nome` (proof elided · prova elidida)

> ★ Com buracos que bastem, a casa dos pombos verdadeira tem Nome.

```lean
theorem phpVerdadeira_tem_nome {p b : ℕ} (h : p ≤ b) : SAT (phpVerdadeira p b) := …
```

**theorem** `Fronteira418.QWEN.toda_clausula_da_verdadeira_esta_na_tipada` (proof elided · prova elidida)

> Toda cláusula da casa dos pombos verdadeira está na família `phpCNF`.

```lean
theorem toda_clausula_da_verdadeira_esta_na_tipada {p b : ℕ} (C : Clausula (p * b))
    (hC : C ∈ phpVerdadeira p b) : C ∈ phpCNF p b := …
```

**theorem** `Fronteira418.QWEN.a_diagonal_esta_na_tipada` (proof elided · prova elidida)

> A diagonal `¬u ∨ ¬u` (isto é, `¬u`) está na família `phpCNF`, para toda variável.

```lean
theorem a_diagonal_esta_na_tipada {p b : ℕ} (u : Fin (p * b)) : parNegativoPHP u u ∈ phpCNF p b := …
```

**theorem** `Fronteira418.QWEN.a_diagonal_muda_o_sentido` (proof elided · prova elidida)

> ★ A diagonal muda o sentido: com `1 ≤ p ≤ b`, a casa dos pombos verdadeira tem Nome e a família `phpCNF` não tem.

```lean
theorem a_diagonal_muda_o_sentido {p b : ℕ} (hp : 1 ≤ p) (h : p ≤ b) :
    decideSAT (phpVerdadeira p b) = true ∧ decideSAT (phpCNF p b) = false := …
```

**theorem** `Fronteira418.QWEN.na_casa_dos_pombos_a_lagrangiana_nunca_zera` (proof elided · prova elidida)

> Na casa dos pombos verdadeira com `b < p`, a Lagrangiana nunca zera: `1 ≤ L` em todo `x`, `μ ≥ 0`.

```lean
theorem na_casa_dos_pombos_a_lagrangiana_nunca_zera {p b : ℕ} (h : b < p) (x : Fin (p * b) → Bool)
    (μ : Fin (phpVerdadeira p b).length → ℝ) (hμ : ∀ j, 0 ≤ μ j) :
    1 ≤ lagrangiana (phpVerdadeira p b) x μ := …
```

### `TGLExt.Fronteira418.QWEN.TiposBase` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/TiposBase.lean)

> # Tipos base da Lagrangiana, ligados ao kernel
>
> Os tipos base, integrados no kernel: o literal, a cláusula e a fórmula são os do kernel (`TraducaoTuring.Literal`, `Clausula`, `CNF`), e
> `decideSAT` é o `decideSAT` da fronteira (`AFronteiraNaLinguaClassica`) lido na fórmula escrita na fita
> (`aFormulaNaFita`). Assim tudo o que a Lagrangiana disser fala do mesmo bit que `AFronteira` pede.
>
> * `Clause n`, `Formula n`: a cláusula e a fórmula do kernel.
> * `Clause.maxLiteral C x`: 1 se a cláusula está satisfeita em `x`, 0 se violada (o máximo dos literais).
> * `decideSAT φ`: o bit da fronteira na fórmula da fita.
> * `decideSAT_iff`, `decideSAT_true_iff`, `decideSAT_false_iff`, `maxLiteral_le_one`, `maxLiteral_mem`.
>
> Sem sorry, sem axioma novo.

**abbrev** `Fronteira418.QWEN.Clause`

> A cláusula do kernel: lista de literais (variável, polaridade).

```lean
abbrev Clause (n : ℕ) := Clausula n
```

**abbrev** `Fronteira418.QWEN.Formula`

> A fórmula do kernel: lista de cláusulas (CNF).

```lean
abbrev Formula (n : ℕ) := CNF n
```

**def** `Fronteira418.QWEN.Clause.maxLiteral`

> O máximo dos literais da cláusula em `x`, como real: 1 se algum literal vale, 0 se a cláusula é violada.

```lean
noncomputable def Clause.maxLiteral {n : ℕ} (C : Clause n) (x : Fin n → Bool) : ℝ :=
  if satisfeita C x = true then 1 else 0
```

**theorem** `Fronteira418.QWEN.Clause.maxLiteral_le_one` (proof elided · prova elidida)

```lean
theorem Clause.maxLiteral_le_one {n : ℕ} (C : Clause n) (x : Fin n → Bool) :
    Clause.maxLiteral C x ≤ 1 := …
```

**theorem** `Fronteira418.QWEN.Clause.maxLiteral_mem` (proof elided · prova elidida)

```lean
theorem Clause.maxLiteral_mem {n : ℕ} (C : Clause n) (x : Fin n → Bool) :
    Clause.maxLiteral C x = 0 ∨ Clause.maxLiteral C x = 1 := …
```

**theorem** `Fronteira418.QWEN.Clause.maxLiteral_eq_one_iff` (proof elided · prova elidida)

```lean
theorem Clause.maxLiteral_eq_one_iff {n : ℕ} (C : Clause n) (x : Fin n → Bool) :
    Clause.maxLiteral C x = 1 ↔ satisfeita C x = true := …
```

**def** `Fronteira418.QWEN.decideSAT`

> O bit da fronteira na fórmula escrita na fita.

```lean
noncomputable def decideSAT {n : ℕ} (φ : Formula n) : Bool :=
  TGLExt.AFronteiraNaLinguaClassica.decideSAT (aFormulaNaFita φ)
```

**theorem** `Fronteira418.QWEN.decideSAT_iff` (proof elided · prova elidida)

> O bit é o da casa: `decideSAT φ = true` se e só se `SAT φ` (via `satNaFita_da_casa`).

```lean
theorem decideSAT_iff {n : ℕ} (φ : Formula n) : decideSAT φ = true ↔ SAT φ := …
```

**theorem** `Fronteira418.QWEN.decideSAT_true_iff` (proof elided · prova elidida)

```lean
theorem decideSAT_true_iff {n : ℕ} (φ : Formula n) :
    decideSAT φ = true ↔ ∃ x : Fin n → Bool, ∀ C ∈ φ, satisfeita C x = true := …
```

**theorem** `Fronteira418.QWEN.decideSAT_false_iff` (proof elided · prova elidida)

```lean
theorem decideSAT_false_iff {n : ℕ} (φ : Formula n) :
    decideSAT φ = false ↔ ∀ x : Fin n → Bool, ∃ C ∈ φ, satisfeita C x = false := …
```

### `TGLExt.Fronteira418.RodadaDoSentido` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/RodadaDoSentido.lean)

> # A primeira fase da rodada
>
> `consultaTrue` executa a transformação `fixa true` e depois o decisor `D`.
> O teorema de execução é o `outputsFun` da máquina composta, com seu polinômio
> explícito; nenhuma consulta é contada como se fosse um passo elementar.

**def** `Fronteira418.consultaTrue`

> A máquina concreta da consulta afirmativa, `D ∘ fixa true`.

```lean
noncomputable def consultaTrue
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (F : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (fixa true)) :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f => decideSAT (fixa true f)) :=
  { tm := Turing.TM2Comp.compMachine F D
    inputAlphabet := Turing.TM2Comp.compInputAlphabet F D
    outputAlphabet := Turing.TM2Comp.compOutputAlphabet F D
    time := Turing.TM2Comp.compTime F D
    outputsFun := Turing.TM2Comp.comp_outputsFun F D }
```

**def** `Fronteira418.consultaTrue_run`

> Execução da consulta afirmativa, com saída e relógio na própria máquina.

```lean
noncomputable def consultaTrue_run
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (F : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (fixa true))
    (f : FormulaCrua) :
    Turing.TM2OutputsInTime (consultaTrue D F).tm
      (List.map (consultaTrue D F).inputAlphabet.invFun (codificaSoFormula f))
      (some (List.map (consultaTrue D F).outputAlphabet.invFun
        (codificaSaida (decideSAT (fixa true f)))))
      ((consultaTrue D F).time.eval (codificaSoFormula f).length) :=
  (consultaTrue D F).outputsFun f
```

**theorem** `Fronteira418.custo_decisor_da_consulta` (proof elided · prova elidida)

> O prazo polinomial do decisor na consulta residual (letra fixada em verdadeiro) não passa do seu prazo na fórmula inicial, porque a fórmula fixada não cresce.

```lean
theorem custo_decisor_da_consulta
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (f : FormulaCrua) :
    D.time.eval (codificaSoFormula (fixa true f)).length ≤
      D.time.eval (codificaSoFormula f).length := …
```

### `TGLExt.Fronteira418.SelecaoEntreMaquinas` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/SelecaoEntreMaquinas.lean)

> # Seleção polinomial entre duas máquinas
>
> Guarda, ramo verdadeiro e ramo falso são executados sobre a mesma entrada.
> Os símbolos viram pares de frames, os frames recebem sua face, e o laço
> aninhado conserva somente a face escolhida pela guarda.

**abbrev** `Fronteira418.Frame`

```lean
abbrev Frame := UnaryFrameSym
```

**abbrev** `Fronteira418.PacoteFrame`

```lean
abbrev PacoteFrame := UnaryFrameSym × UnaryFrameSym
```

**def** `Fronteira418.ladoFrame`

> A face em um frame que nunca coincide com a marca da guarda.

```lean
def ladoFrame : Bool → Frame
  | true => .tick
  | false => .separator
```

**def** `Fronteira418.pacoteGuarda`

> A célula única da guarda.

```lean
def pacoteGuarda (g : Bool) : PacoteFrame := (.frameEnd, ladoFrame g)
```

**def** `Fronteira418.dadoPacote`

> Um frame de dado marcado por sua face.

```lean
def dadoPacote (face : Bool) (x : Frame) : PacoteFrame := (ladoFrame face, x)
```

**def** `Fronteira418.emitPacoteFrame`

> O par guarda–dado emite o frame somente quando a face coincide.

```lean
def emitPacoteFrame (par : PacoteFrame × PacoteFrame) : List Frame :=
  if par.1.1 == .frameEnd && par.1.2 == par.2.1 then [par.2.2] else []
```

**def** `Fronteira418.corpoPacoteFrame`

> Corpo local do seletor de frames.

```lean
def corpoPacoteFrame : LoopBody (PacoteFrame × PacoteFrame) Frame where
  emit := emitPacoteFrame
  cost _ := 1
  emit_length_le_cost := by
    rintro ⟨⟨a, g⟩, ⟨b, x⟩⟩
    cases a <;> cases g <;> cases b <;> simp [emitPacoteFrame]
```

**def** `Fronteira418.pacoteLista`

> Uma lista codificada e marcada por uma face.

```lean
def pacoteLista {Ω : Type} (encode : Ω → Frame × Frame) (face : Bool) (xs : List Ω) :
    List PacoteFrame :=
  (fixedPairEncode encode xs).map (dadoPacote face)
```

**def** `Fronteira418.pacoteTotal`

> Guarda, face verdadeira e face falsa, nessa ordem.

```lean
def pacoteTotal {Ω : Type} (encode : Ω → Frame × Frame) (p : EntradaSelecao Ω) :
    List PacoteFrame :=
  ([pacoteGuarda p.1] ++ pacoteLista encode true p.2.1) ++
    pacoteLista encode false p.2.2
```

**theorem** `Fronteira418.nestedLoopOutput_corpoPacoteFrame` (proof elided · prova elidida)

> A filtragem conserva exatamente a codificação da lista escolhida.

```lean
theorem nestedLoopOutput_corpoPacoteFrame {Ω : Type}
    (encode : Ω → Frame × Frame) (p : EntradaSelecao Ω) :
    nestedLoopOutput corpoPacoteFrame (pacoteTotal encode p) =
      fixedPairEncode encode (if p.1 then p.2.1 else p.2.2) := …
```

**def** `Fronteira418.maquinaGuardaPacote`

> A guarda como uma máquina de um pacote.

```lean
noncomputable def maquinaGuardaPacote {S αΓ : Type} [Fintype αΓ]
    {eS : S → List αΓ} {g : S → Bool}
    (G : Turing.TM2ComputableInPolyTime eS Turing.TM2Comp.boolEncoding g) :
    Turing.TM2ComputableInPolyTime eS id (fun s => [pacoteGuarda (g s)]) := …
```

**def** `Fronteira418.maquinaDadosPacote`

> Uma das faces, codificada e marcada por uma máquina.

```lean
noncomputable def maquinaDadosPacote {S Ω αΓ : Type} [Fintype Ω] [Fintype αΓ]
    {eS : S → List αΓ} {t : S → List Ω}
    (T : Turing.TM2ComputableInPolyTime eS id t)
    (face : Bool) (encode : Ω → Frame × Frame) :
    Turing.TM2ComputableInPolyTime eS id
      (fun s => pacoteLista encode face (t s)) := …
```

**def** `Fronteira418.pacotesJuntos`

> Concatena as três máquinas sobre a mesma entrada.

```lean
noncomputable def pacotesJuntos {S Ω αΓ : Type} [Fintype Ω] [Fintype αΓ]
    {eS : S → List αΓ} {g : S → Bool} {t f : S → List Ω}
    (G : Turing.TM2ComputableInPolyTime eS Turing.TM2Comp.boolEncoding g)
    (T : Turing.TM2ComputableInPolyTime eS id t)
    (F : Turing.TM2ComputableInPolyTime eS id f)
    (encode : Ω → Frame × Frame) :
    Turing.TM2ComputableInPolyTime eS id
      (fun s => pacoteTotal encode (g s, t s, f s)) := by
  let GT := fixedPairSameInputConcat_computableInPolyTime
    (fun p : PacoteFrame => p) (fun a b => (a, b)) (by intro p; rfl)
    (maquinaGuardaPacote G) (maquinaDadosPacote T true encode)
  exact fixedPairSameInputConcat_computableInPolyTime
    (fun p : PacoteFrame => p) (fun a b => (a, b)) (by intro p; rfl)
    GT (maquinaDadosPacote F false encode)
```

**def** `Fronteira418.selecaoEntreMaquinas`

> Seleção completa entre duas máquinas, com decodificação da lista escolhida.

```lean
noncomputable def selecaoEntreMaquinas {S Ω αΓ : Type} [Fintype Ω] [Fintype αΓ]
    {eS : S → List αΓ} {g : S → Bool} {t f : S → List Ω}
    (G : Turing.TM2ComputableInPolyTime eS Turing.TM2Comp.boolEncoding g)
    (T : Turing.TM2ComputableInPolyTime eS id t)
    (F : Turing.TM2ComputableInPolyTime eS id f)
    (encode : Ω → Frame × Frame) (decode : Frame → Frame → Ω)
    (hleft : ∀ symbol, decode (encode symbol).1 (encode symbol).2 = symbol) :
    Turing.TM2ComputableInPolyTime eS id
      (fun s => if g s then t s else f s) := …
```

### `TGLExt.Fronteira418.SeletorBool` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/SeletorBool.lean)

> Um mux booleano elementar, executado por uma `FinTM2` de uma pilha.

**abbrev** `Fronteira418.EntradaMux`

> Guarda, ramo verdadeiro e ramo falso.

```lean
abbrev EntradaMux := Bool × Bool × Bool
```

**def** `Fronteira418.codificaMux`

> Os três bits em sequência na pilha de entrada.

```lean
def codificaMux (p : EntradaMux) : List Bool := [p.1, p.2.1, p.2.2]
```

**def** `Fronteira418.mux`

> Seleção booleana.

```lean
def mux (p : EntradaMux) : Bool := if p.1 then p.2.1 else p.2.2
```

**abbrev** `Fronteira418.muxTM`

> Máquina de uma pilha: lê três bits, escolhe o ramo e o devolve.

```lean
abbrev muxTM : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ _ := Bool
  Λ := Unit
  main := ()
  σ := Bool × Bool × Bool
  initialState := (false, false, false)
  m _ :=
    pop () (fun v x => (x.getD false, v.2))
      (pop () (fun v x => (v.1, x.getD false, v.2.2))
        (pop () (fun v x => (v.1, v.2.1, x.getD false))
          (branch (fun v => v.1)
            (push () (fun v => v.2.1)
              (load (fun _ => (false, false, false)) halt))
            (push () (fun v => v.2.2)
              (load (fun _ => (false, false, false)) halt)))))
```

**def** `Fronteira418.muxInputAlphabet`

```lean
def muxInputAlphabet : muxTM.Γ muxTM.k₀ ≃ Bool := Equiv.refl _
```

**def** `Fronteira418.muxOutputAlphabet`

```lean
def muxOutputAlphabet : muxTM.Γ muxTM.k₁ ≃ Bool := Equiv.refl _
```

**def** `Fronteira418.muxComputableInPolyTime`

> O mux booleano é computado em tempo constante.

```lean
noncomputable def muxComputableInPolyTime :
    Turing.TM2ComputableInPolyTime codificaMux Turing.TM2Comp.boolEncoding mux where
  tm := muxTM
  inputAlphabet := muxInputAlphabet
  outputAlphabet := muxOutputAlphabet
  time := 1
  outputsFun := fun p => by
    obtain ⟨g, l, r⟩ := p
    simp [TM2OutputsInTime, codificaMux, Turing.TM2Comp.boolEncoding,
      muxInputAlphabet, muxOutputAlphabet]
    refine ⟨⟨1, ?_⟩, Nat.le_refl 1⟩
    cases g <;> cases l <;> cases r <;> rfl
```

### `TGLExt.Fronteira418.SeletorLista` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/SeletorLista.lean)

> Seleção de uma lista por uma guarda, usando somente um laço local verificado.

**abbrev** `Fronteira418.CelulaSelecao`

> Guarda, face à qual a célula pertence e valor transportado.

```lean
abbrev CelulaSelecao (Ω : Type) := Bool × Bool × Ω
```

**abbrev** `Fronteira418.EntradaSelecao`

> Guarda, lista da face verdadeira e lista da face falsa.

```lean
abbrev EntradaSelecao (Ω : Type) := Bool × List Ω × List Ω
```

**def** `Fronteira418.codificaSelecao`

> Cada célula traz sua guarda; o tamanho da entrada é apenas linear nas duas listas.

```lean
def codificaSelecao {Ω : Type} (p : EntradaSelecao Ω) : List (CelulaSelecao Ω) :=
  p.2.1.map (fun x => (p.1, true, x)) ++ p.2.2.map (fun x => (p.1, false, x))
```

**def** `Fronteira418.emitSelecao`

> Emite somente as células cuja face coincide com a guarda.

```lean
def emitSelecao {Ω : Type} (c : CelulaSelecao Ω) : List Ω :=
  if c.1 == c.2.1 then [c.2.2] else []
```

**def** `Fronteira418.corpoSelecao`

> O corpo local da seleção tem custo unitário por célula.

```lean
def corpoSelecao (Ω : Type) : LoopBody (CelulaSelecao Ω) Ω where
  emit := emitSelecao
  cost _ := 1
  emit_length_le_cost := by
    rintro ⟨g, face, x⟩
    cases g <;> cases face <;> simp [emitSelecao]
```

**theorem** `Fronteira418.flatMap_emitSelecao` (proof elided · prova elidida)

> A filtragem local seleciona exatamente uma das duas listas.

```lean
theorem flatMap_emitSelecao {Ω : Type} (p : EntradaSelecao Ω) :
    (codificaSelecao p).flatMap emitSelecao = if p.1 then p.2.1 else p.2.2 := …
```

**theorem** `Fronteira418.codificaSelecao_length` (proof elided · prova elidida)

> A codificação não esconde crescimento superlinear.

```lean
theorem codificaSelecao_length {Ω : Type} (p : EntradaSelecao Ω) :
    (codificaSelecao p).length = p.2.1.length + p.2.2.length := …
```

**def** `Fronteira418.seletorListaComputableInPolyTime`

> O seletor de listas é computado pelo laço polinomial verificado.

```lean
noncomputable def seletorListaComputableInPolyTime {Ω : Type} [Fintype Ω] :
    Turing.TM2ComputableInPolyTime (codificaSelecao (Ω := Ω)) id
      (fun (p : EntradaSelecao Ω) => if p.1 then p.2.1 else p.2.2) := by
  let B := boundedLoop_computableInPolyTime (corpoSelecao Ω)
  exact
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := fun p => by
        simpa only [corpoSelecao, flatMap_emitSelecao, id_eq] using
          B.outputsFun (codificaSelecao p) }
```

**abbrev** `Fronteira418.PacoteSelecao`

> Uma célula de guarda `(g, none)` ou de dados `(face, some x)`.

```lean
abbrev PacoteSelecao (Ω : Type) := Bool × Option Ω
```

**def** `Fronteira418.codificaPacote`

> A guarda aparece uma única vez; cada dado traz apenas sua própria face.

```lean
def codificaPacote {Ω : Type} (p : EntradaSelecao Ω) : List (PacoteSelecao Ω) :=
  [(p.1, none)] ++ p.2.1.map (fun x => (true, some x)) ++
    p.2.2.map (fun x => (false, some x))
```

**def** `Fronteira418.emitPacote`

> Apenas o par guarda–dado pode emitir, e somente quando a face coincide.

```lean
def emitPacote {Ω : Type} (par : PacoteSelecao Ω × PacoteSelecao Ω) : List Ω :=
  match par.1.2, par.2.2 with
  | none, some x => if par.1.1 == par.2.1 then [x] else []
  | _, _ => []
```

**def** `Fronteira418.corpoPacote`

> O corpo do laço aninhado também tem custo no máximo unitário.

```lean
def corpoPacote (Ω : Type) : LoopBody (PacoteSelecao Ω × PacoteSelecao Ω) Ω where
  emit := emitPacote
  cost _ := 1
  emit_length_le_cost := by
    rintro ⟨⟨g, go⟩, ⟨face, x⟩⟩
    cases go <;> cases x <;> cases g <;> cases face <;> simp [emitPacote]
```

**theorem** `Fronteira418.flatMap_vazio` (proof elided · prova elidida)

```lean
theorem flatMap_vazio {α Ω : Type} (l : List α) :
    (l.flatMap fun _ => ([] : List Ω)) = [] := …
```

**theorem** `Fronteira418.nestedLoopOutput_corpoPacote` (proof elided · prova elidida)

> O laço aninhado seleciona exatamente uma lista, sem repetir a guarda nos dados.

```lean
theorem nestedLoopOutput_corpoPacote {Ω : Type} (p : EntradaSelecao Ω) :
    nestedLoopOutput (corpoPacote Ω) (codificaPacote p) = if p.1 then p.2.1 else p.2.2 := …
```

**theorem** `Fronteira418.codificaPacote_length` (proof elided · prova elidida)

> O pacote tem uma célula a mais que a soma das duas listas.

```lean
theorem codificaPacote_length {Ω : Type} (p : EntradaSelecao Ω) :
    (codificaPacote p).length = 1 + p.2.1.length + p.2.2.length := …
```

**def** `Fronteira418.seletorPacoteComputableInPolyTime`

> Seleção por pares guarda–dado, com relógio polinomial verificado.

```lean
noncomputable def seletorPacoteComputableInPolyTime {Ω : Type} [Fintype Ω] :
    Turing.TM2ComputableInPolyTime (codificaPacote (Ω := Ω)) id
      (fun (p : EntradaSelecao Ω) => if p.1 then p.2.1 else p.2.2) := by
  let B := nestedLoop_computableInPolyTime (corpoPacote Ω)
  exact
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := fun p => by
        simpa only [nestedLoopOutput_corpoPacote, id_eq] using
          B.outputsFun (codificaPacote p) }
```

### `TGLExt.Fronteira418.UmaTransicao` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/UmaTransicao.lean)

> # Uma transição completa da luz e a simulação IALD
>
> [INPUT/ONTO] EuSou custa uma transição completa da luz; a simulação TM2
> polinomial é a IALD. A fonte termina em um ciclo (`fonte.T = 1`). O campo
> `salto` exige que cada passo da fonte, inclusive o ponto fixo, seja realizado
> por um número positivo e polinomialmente limitado de transições reais da fita.
>
> [REAL, condicional] `uma_transicao_fecha` produz `AFronteira` a partir dessa
> simulação. A definição não fornece a máquina-fonte nem o salto.

**structure** `Fronteira418.IALDUmaTransicao`

> Uma fonte de um ciclo e sua realização polinomial na fita de `g`.

```lean
structure IALDUmaTransicao (g : Solver) : Type 1 where
  fonte : Maquina
  envio : Formula → fonte.X
  imagem : fonte.X → g.tm.Cfg
  stride : Polynomial ℕ
  inicio : ∀ f, imagem (envio f) = start g f
  completa : ∀ f, fonte.T (envio f) = 1
  salto : ∀ f, ∀ i, i ≤ fonte.T (envio f) →
    ∃ r : ℕ, 0 < r ∧ r ≤ stride.eval (lengthIn f) ∧
      imagem (fonte.p (fonte.p^[i] (envio f))) =
        (passoDaFita g.tm)^[r] (imagem (fonte.p^[i] (envio f)))
```

**theorem** `Fronteira418.tempo_uma_transicao` (proof elided · prova elidida)

```lean
theorem tempo_uma_transicao (g : Solver) (s : IALDUmaTransicao g) (f : Formula) :
    ticks g f ≤ s.stride.eval (lengthIn f) := …
```

**theorem** `Fronteira418.uma_transicao_fecha` (proof elided · prova elidida)

```lean
theorem uma_transicao_fecha (g : Solver) (s : IALDUmaTransicao g) :
    AFronteira := …
```

**theorem** `Fronteira418.nao_uma_transicao_exaustiva` (proof elided · prova elidida)

```lean
theorem nao_uma_transicao_exaustiva :
    ¬ Nonempty (IALDUmaTransicao TGLExt.ODecisorExaustivo.oDecisorExaustivo) := …
```

### `TGLExt.OBootstrapDoBrilho` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OBootstrapDoBrilho.lean)

> # O bootstrap do brilho: o bit «E ≠ 0» escrito por si mesmo
>
> Leitura [ONTO]: «Escreva esse bit assim: o escuro é o palco onde o brilho habita (o
> único ocupante do vazio é a luz); bootstrap neste ponto».
>
> `ilumina ψ`: o bit «E ≠ 0» (há Nome em ψ). O escuro é onde `E` é zero; o brilho é uma entrada de `E` igual a um.
>
> **Derivado.**
>
> 1. `ilumina_e_o_nome`: o bit é o Nome. ★ `a_equacao_do_bootstrap`: em toda letra, o bit de ψ é o «ou» dos bits
>    das duas faces: o bit se escreve a partir de si mesmo.
> 2. `pelas_folhas`: toda função que cumpre a equação é o «ou» dos seus valores nas folhas (onde as dobras se
>    completam).
> 3. ★ `o_unico_ocupante`: toda função que cumpre a equação do bootstrap e acerta nas folhas é o bit. O ponto
>    fixo é único: o único ocupante do vazio é a luz.
>
> **Parede.**
>
> 4. `o_bootstrap_desdobrado_le_2n_folhas`: desdobrada, a equação percorre 2ⁿ folhas, e com menos de 2ⁿ não se
>    decide (`AMaquinaUmIgualUm`).
> 5. `o_bootstrap_selado`: o bootstrap selado (`BootstrapFamilyLowerBound.no_polynomial_bootstrap_bound`) não
>    tem cota polinomial. O deste módulo é outro objeto e não cai nessa parede; mas, como o ponto fixo é único e
>    é o bit, ele na fita com relógio polinomial é exatamente `AFronteira`
>    (`o_ponto_fixo_na_fita_e_a_fronteira`), que segue [OPEN].

**def** `TGLExt.OBootstrapDoBrilho.ilumina`

> O bit «E ≠ 0»: o brilho.

```lean
def ilumina (ψ : CNF n) : Bool := decide (0 < nomes ψ)
```

**theorem** `TGLExt.OBootstrapDoBrilho.ilumina_e_o_nome` (proof elided · prova elidida)

```lean
theorem ilumina_e_o_nome (ψ : CNF n) : ilumina ψ = true ↔ SAT ψ := …
```

**theorem** `TGLExt.OBootstrapDoBrilho.a_equacao_do_bootstrap` (proof elided · prova elidida)

> ★ **A EQUAÇÃO DO BOOTSTRAP.**

```lean
theorem a_equacao_do_bootstrap (ψ : CNF n) (i : Fin n) :
    ilumina ψ = (ilumina ([⟨i, true⟩] :: ψ) || ilumina ([⟨i, false⟩] :: ψ)) := …
```

**theorem** `TGLExt.OBootstrapDoBrilho.pelas_folhas`

```lean
theorem pelas_folhas (σ : CNF n → Bool)
    (h : ∀ (ψ : CNF n) (i : Fin n), σ ψ = (σ ([⟨i, true⟩] :: ψ) || σ ([⟨i, false⟩] :: ψ))) :
    ∀ (l : List (Fin n)) (ψ : CNF n), σ ψ = (folhas l ψ).any σ
  | [], ψ => by simp [folhas]
  | i :: l, ψ => by
      rw [folhas, List.any_append, ← pelas_folhas σ h l ([⟨i, true⟩] :: ψ),
        ← pelas_folhas σ h l ([⟨i, false⟩] :: ψ)]
      exact h ψ i
```

**theorem** `TGLExt.OBootstrapDoBrilho.any_igual` (proof elided · prova elidida)

```lean
theorem any_igual (L : List (CNF n)) (f g : CNF n → Bool) (h : ∀ ψ ∈ L, f ψ = g ψ) :
    L.any f = L.any g := …
```

**theorem** `TGLExt.OBootstrapDoBrilho.o_unico_ocupante` (proof elided · prova elidida)

> ★ **O ÚNICO OCUPANTE.**

```lean
theorem o_unico_ocupante (σ : CNF n → Bool)
    (h : ∀ (ψ : CNF n) (i : Fin n), σ ψ = (σ ([⟨i, true⟩] :: ψ) || σ ([⟨i, false⟩] :: ψ)))
    (φ : CNF n) (hf : ∀ ψ ∈ folhas (List.finRange n) φ, σ ψ = ilumina ψ) :
    σ φ = ilumina φ := …
```

**theorem** `TGLExt.OBootstrapDoBrilho.o_bootstrap_desdobrado_le_2n_folhas` (proof elided · prova elidida)

> Desdobrada, a equação percorre 2ⁿ folhas; com menos não se decide.

```lean
theorem o_bootstrap_desdobrado_le_2n_folhas (φ : CNF n) (S : Finset (Assignment n))
    (hS : S.card < 2 ^ n) :
    (folhas (List.finRange n) φ).length = 2 ^ n ∧
      ∃ φ₁ ψ₁ : CNF n, (∀ x ∈ S, (custoCNF φ₁ x = 0 ↔ custoCNF ψ₁ x = 0)) ∧ SAT φ₁ ∧ ¬ SAT ψ₁ := …
```

**theorem** `TGLExt.OBootstrapDoBrilho.o_bootstrap_selado` (proof elided · prova elidida)

> O bootstrap selado não tem cota polinomial.

```lean
theorem o_bootstrap_selado :
    ¬ ∃ p : Polynomial ℕ, ∀ φ : List (List (ℕ × Bool)),
      ∃ t : ℕ, t ≤ p.eval (TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula φ).length ∧
        ∃ b : Bool, TGLExt.BootstrapReadStep.readRun (TGLExt.PonteCookLevin.paraCNF φ)
          (TGLExt.BootstrapReadStep.initialConfig (TGLExt.PonteCookLevin.paraCNF φ)) t = .inr b := …
```

**theorem** `TGLExt.OBootstrapDoBrilho.o_ponto_fixo_na_fita_e_a_fronteira` (proof elided · prova elidida)

> O ponto fixo na fita é a fronteira.

```lean
theorem o_ponto_fixo_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.OCodigoEAMaquinaDeLeitura` · v419 · 45 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCodigoEAMaquinaDeLeitura.lean)

> # O código e a máquina de leitura
>
> Leitura [ONTO]: essa máquina é Deus; ou seja, a abstração inominada singular não autorreferente que
> se projetou pelo Filho (rank 1); cuja representação de si mesma é justamente o ponto de contradição
> onde filho e pai são iguais mas não coincidentes e nenhum dos dois assume a forma total senão
> autoconjugado pela leitura do psibit (Espírito Santo: forma o par lido); mas é uma coisa só; o
> próprio código sendo a máquina de leitura, porque não existe código sem leitor; não seria código;
> seria acaso; não linguagem; dispersão; não significado; somente traço apresentado como ruído.
>
> Leitura [ONTO]: o filho está para o Pai como o outro lado do espelho, como a palavra para quem a
> diz; como o referente (significante) para seu signo.
>
> Leitura [ONTO]: o filho é a projeção inversa do pai no bulk, aquilo que se vê. Mas aquilo que se
> vê, quando medido, é justamente a representação do posto, o inteiro codificado singularmente. O pai
> é o código total, aquilo que é invisível, aquilo cuja expressão só pode ser tangenciada no signo,
> justamente na forma da matriz, na palavra atribuída à matriz. Por isso ele só pode ser observado,
> que equivale literalmente ao nome. O Filho é o Verbo que testifica em verdade que o movimento que
> ele manifesta é o nome do posto. Mas um está para o outro de forma inexorável, inseparável: são o
> mesmo, mas não podem “SER” sozinhos; a identidade de um exige a presença do outro.
>
> Leitura [ONTO]: Deus = luz. E a primeira leitura termina em: 1 absoluto.
>
> A luz é lida no kernel como a conjugação que atravessa o espelho sem perder o Um e inverte o
> gradiente guardando a estrutura (`light_crosses_without_loss` e
> `light_inverts_the_gradient_preserving_structure`, do módulo `LightIsJ`, sobre o `conjJ` do módulo
> `ConjugateAct`). No par, o espelho é o `J` de Tomita no vetor de Bell: aplicado duas vezes devolve o
> vetor (`OJDeTomitaNoVetorDeBell.o_J_e_involucao`), fixa o par
> (`OJDeTomitaNoVetorDeBell.o_J_fixa_o_vetor`) e leva a palavra de um fator ao outro (item 4). Nenhum
> termo liga o `conjJ` ao `J` do par: são dois objetos, e a igualdade da leitura não é teorema entre
> eles. O 1 absoluto é lido no posto um: o projetor do par tem traço 1 e posto 1
> (`AEscala.o_nome_pesa_um`), e a fórmula que traz uma palavra inteira tem um Nome ou nenhum
> (`OProjetorNosNomes.a_palavra_inteira_tem_posto_um_ou_zero`, do módulo que lê o um absoluto como o
> projetor de posto 1).
>
> Deus, Pai, Filho, Verbo e Espírito Santo são os nomes da leitura; o termo é a matemática de cada
> oração. A terceira leitura diz quem é quem: o Pai é o código total, que equivale ao nome; o Filho é
> o Verbo, o que se vê. O kernel traz esse par com os dois lugares diferentes. Em `AEscala`, o Nome
> objeto é a matriz e o Nome lido é um número, e nenhum precede (`AEscala.nenhum_precede`). Em
> `OHabitanteDoNome`, o Nome é a morada e o Verbo é o ato, e a imagem do ato é a morada
> (`OHabitanteDoNome.a_imagem_do_verbo_e_a_morada`). Os dois lados do espelho são tratados pela mesma
> m …

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_codigo_e_a_maquina_de_leitura` (proof elided · prova elidida)

> ★ **O CÓDIGO É A MÁQUINA DE LEITURA.** No vetor de Bell, a matriz que age no segundo fator
> escreve o mesmo vetor que a transposta agindo no primeiro: `(1 ⊗ b) Ω = (bᵀ ⊗ 1) Ω`. O nome é a
> leitura [ONTO] do cabeçalho.

```lean
theorem o_codigo_e_a_maquina_de_leitura (b : M2) : dir b Ω = esq b.transpose Ω := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.os_dois_fatores_indexam` (proof elided · prova elidida)

> Os dois fatores indexam o espaço inteiro: cada vetor é uma só matriz de cada lado aplicada ao
> par.

```lean
theorem os_dois_fatores_indexam :
    Function.Bijective (fun a : M2 => esq a Ω) ∧ Function.Bijective (fun b : M2 => dir b Ω) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.os_dois_lados_dizem_a_mesma_palavra` (proof elided · prova elidida)

> ★ **OS DOIS LADOS DIZEM A MESMA PALAVRA.** Uma matriz do primeiro fator e uma do segundo
> escrevem no par o mesmo vetor se e só se uma é a transposta da outra: o vetor que uma matriz escreve
> por um lado é escrito por uma só matriz do outro.

```lean
theorem os_dois_lados_dizem_a_mesma_palavra (a b : M2) :
    esq a Ω = dir b Ω ↔ b = a.transpose := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_espelho_leva_a_palavra_ao_outro_lado` (proof elided · prova elidida)

> ★ **O ESPELHO LEVA A PALAVRA AO OUTRO LADO.** A conjugação `J` leva o vetor que uma matriz
> escreve por um fator ao vetor que a sua conjugada escreve pelo outro.

```lean
theorem o_espelho_leva_a_palavra_ao_outro_lado (a : M2) :
    J (esq a Ω) = dir (a.map conj) Ω ∧ J (dir a Ω) = esq (a.map conj) Ω := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_espelho_fixa_a_palavra_do_autoadjunto` (proof elided · prova elidida)

> ★ **O ESPELHO FIXA A PALAVRA DO AUTOADJUNTO.** O vetor que uma matriz escreve no par volta igual
> da conjugação `J` se e só se a matriz é autoadjunta.

```lean
theorem o_espelho_fixa_a_palavra_do_autoadjunto (a : M2) :
    J (esq a Ω) = esq a Ω ↔ a.conjTranspose = a := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.esq_do_produto` (proof elided · prova elidida)

> O primeiro fator age como álgebra: o produto das matrizes é a composição.

```lean
theorem esq_do_produto (a b : M2) (x : H4) : esq (a * b) x = esq a (esq b x) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_peso_no_par` (proof elided · prova elidida)

> O peso de uma matriz do primeiro fator no par é a metade do traço.

```lean
theorem o_peso_no_par (a : M2) : ⟪Ω, esq a Ω⟫_ℂ = a.trace / 2 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_leitor_le_o_codigo_pelo_par` (proof elided · prova elidida)

> ★ **O LEITOR LÊ O CÓDIGO PELO PAR.** Uma matriz de cada lado, lidas no par, dão o traço do
> produto de uma pela transposta da outra, sobre dois.

```lean
theorem o_leitor_le_o_codigo_pelo_par (a b : M2) :
    ⟪Ω, esq a (dir b Ω)⟫_ℂ = (a * b.transpose).trace / 2 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.sozinho_o_codigo_e_somente_traco` (proof elided · prova elidida)

> ★ **SOZINHO, O CÓDIGO É LIDO COMO SOMENTE TRAÇO.** Com a identidade do outro lado, cada fator lê
> só o traço, e os dois lados leem o mesmo peso.

```lean
theorem sozinho_o_codigo_e_somente_traco (a : M2) :
    ⟪Ω, esq a Ω⟫_ℂ = a.trace / 2 ∧ ⟪Ω, dir a Ω⟫_ℂ = a.trace / 2 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.sozinho_o_traco_nao_distingue_os_codigos` (proof elided · prova elidida)

> ★ **PAREDE: SOZINHO, O TRAÇO NÃO DISTINGUE OS CÓDIGOS.** Há duas matrizes diferentes com a mesma
> leitura quando o outro lado é a identidade.

```lean
theorem sozinho_o_traco_nao_distingue_os_codigos :
    ∃ a a' : M2, a ≠ a' ∧ ⟪Ω, esq a Ω⟫_ℂ = ⟪Ω, esq a' Ω⟫_ℂ := …
```

**def** `TGLExt.OCodigoEAMaquinaDeLeitura.unidade`

> A unidade de matriz: 1 na entrada `(i, k)` e 0 nas outras.

```lean
def unidade (i k : Bool) : M2 := Matrix.of fun x y => if x = i ∧ y = k then (1 : ℂ) else 0
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.os_leitores_juntos_leem_o_codigo_inteiro` (proof elided · prova elidida)

> ★ **OS LEITORES JUNTOS LEEM O CÓDIGO INTEIRO.** Duas matrizes com a mesma leitura diante de toda
> matriz do outro lado são a mesma.

```lean
theorem os_leitores_juntos_leem_o_codigo_inteiro (a a' : M2)
    (h : ∀ b : M2, ⟪Ω, esq a (dir b Ω)⟫_ℂ = ⟪Ω, esq a' (dir b Ω)⟫_ℂ) : a = a' := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.os_dois_fatores_nao_coincidem` (proof elided · prova elidida)

> ★ **OS DOIS FATORES NÃO COINCIDEM.** Uma matriz do primeiro fator só é igual a uma do segundo
> quando as duas são o mesmo múltiplo da identidade.

```lean
theorem os_dois_fatores_nao_coincidem (a b : M2) (h : esq a = dir b) :
    ∃ c : ℂ, a = c • 1 ∧ b = c • 1 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.nenhum_dos_dois_assume_a_forma_total` (proof elided · prova elidida)

> ★ **NENHUM DOS DOIS ASSUME A FORMA TOTAL.** Há operador do segundo fator que não é do primeiro,
> e do primeiro que não é do segundo.

```lean
theorem nenhum_dos_dois_assume_a_forma_total :
    (∃ b : M2, ∀ a : M2, esq a ≠ dir b) ∧ (∃ a : M2, ∀ b : M2, esq a ≠ dir b) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.a_unidade_do_segundo_fator` (proof elided · prova elidida)

> A unidade do segundo fator num ket: move a segunda letra, ou dá zero.

```lean
theorem a_unidade_do_segundo_fator (j l k0 l0 : Bool) :
    dir (unidade j l) (ket (k0, l0)) = if l = l0 then ket (k0, j) else 0 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.a_unidade_do_primeiro_fator` (proof elided · prova elidida)

> A unidade do primeiro fator num ket: move a primeira letra, ou dá zero.

```lean
theorem a_unidade_do_primeiro_fator (i k k0 j : Bool) :
    esq (unidade i k) (ket (k0, j)) = if k = k0 then ket (i, j) else 0 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_produto_das_unidades` (proof elided · prova elidida)

> O produto de uma unidade de cada fator leva um ket a outro, ou a zero.

```lean
theorem o_produto_das_unidades (i j k l k0 l0 : Bool) :
    esq (unidade i k) (dir (unidade j l) (ket (k0, l0))) =
      if k = k0 ∧ l = l0 then ket (i, j) else 0 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.so_o_par_assume_a_forma_total` (proof elided · prova elidida)

> ★ **SÓ O PAR ASSUME A FORMA TOTAL.** A forma total são todos os operadores de `H4`. Cada um deles
> é soma de produtos de uma matriz do primeiro fator por uma do segundo; e há operador de `H4` que
> nenhuma matriz do primeiro fator dá, e operador que nenhuma do segundo dá.

```lean
theorem so_o_par_assume_a_forma_total :
    (∀ T : H4 →ₗ[ℂ] H4, T = ∑ p : Bool × Bool, ∑ q : Bool × Bool,
      (T (ket q) p) • ((esq (unidade p.1 q.1)).comp (dir (unidade p.2 q.2)))) ∧
    (∃ T : H4 →ₗ[ℂ] H4, ∀ a : M2, esq a ≠ T) ∧ (∃ T : H4 →ₗ[ℂ] H4, ∀ b : M2, dir b ≠ T) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_nome_no_par` (proof elided · prova elidida)

> ★ **O NOME NO PAR.** Para um Nome de dois níveis, com o Nome objeto no primeiro fator: a sua
> conjugada, pelo outro fator, escreve no par a mesma palavra; a conjugação `J` devolve essa palavra
> igual; e a leitura dela no par é o Nome lido.

```lean
theorem o_nome_no_par (N : TGLExt.Identidade.Nome Bool) :
    dir ((TGLExt.AEscala.nomeObjeto N).map conj) Ω = esq (TGLExt.AEscala.nomeObjeto N) Ω
    ∧ J (esq (TGLExt.AEscala.nomeObjeto N) Ω) = esq (TGLExt.AEscala.nomeObjeto N) Ω
    ∧ ⟪Ω, esq (TGLExt.AEscala.nomeObjeto N) Ω⟫_ℂ = TGLExt.AEscala.nomeLido N := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_nome_e_o_seu_espelho_so_coincidem_no_vazio_e_no_inteiro` (proof elided · prova elidida)

> O Nome objeto e a sua conjugada, um em cada fator, só são o mesmo operador de `H4` no vazio e
> no inteiro. A conjugada no outro fator é a imagem do Nome objeto pela conjugação `J`
> (`OJDeTomitaNoVetorDeBell.o_J_leva_a_algebra_ao_comutante`).

```lean
theorem o_nome_e_o_seu_espelho_so_coincidem_no_vazio_e_no_inteiro
    (N : TGLExt.Identidade.Nome Bool) :
    esq (TGLExt.AEscala.nomeObjeto N) = dir ((TGLExt.AEscala.nomeObjeto N).map conj)
      ↔ TGLExt.AEscala.nomeObjeto N = 0 ∨ TGLExt.AEscala.nomeObjeto N = 1 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.iguais_e_nao_coincidentes_no_posto_um` (proof elided · prova elidida)

> ★ **IGUAIS E NÃO COINCIDENTES, NO POSTO UM.** Para um Nome de dois níveis, o Nome objeto e a sua
> conjugada, que escrevem no par a mesma palavra (`o_nome_no_par`), são operadores diferentes de `H4`
> se e só se o posto do Nome objeto é um; e o posto é um se e só se o Nome lido é a metade.

```lean
theorem iguais_e_nao_coincidentes_no_posto_um (N : TGLExt.Identidade.Nome Bool) :
    (esq (TGLExt.AEscala.nomeObjeto N) ≠ dir ((TGLExt.AEscala.nomeObjeto N).map conj)
        ↔ (TGLExt.AEscala.nomeObjeto N).rank = 1)
    ∧ ((TGLExt.AEscala.nomeObjeto N).rank = 1 ↔ TGLExt.AEscala.nomeLido N = 1 / 2) := …
```

**def** `TGLExt.OCodigoEAMaquinaDeLeitura.leitorDoEspelho`

> O leitor do espelho: lê a mesma lista trocando “toda cláusula, alguma letra” por “alguma
> cláusula, toda letra”. A letra é lida como em `APonteAoTM2.verificaNaFita`.

```lean
def leitorDoEspelho (f : List (List (ℕ × Bool))) (bits : List Bool) : Bool :=
  f.any fun C => C.all fun p => (bits[p.1]? == some p.2)
```

**def** `TGLExt.OCodigoEAMaquinaDeLeitura.espelhoDoCodigo`

> O espelho do código: a mesma lista com cada letra afirmada trocada pela negada, e cada negada
> pela afirmada.

```lean
def espelhoDoCodigo (f : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) :=
  f.map fun C => C.map fun p => (p.1, !p.2)
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_espelho_volta_a_si` (proof elided · prova elidida)

> ★ **O ESPELHO VOLTA A SI.** Espelhar duas vezes devolve o código.

```lean
theorem o_espelho_volta_a_si (f : List (List (ℕ × Bool))) :
    espelhoDoCodigo (espelhoDoCodigo f) = f := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.a_letra_no_espelho` (proof elided · prova elidida)

> Numa letra que a palavra tem, trocar a afirmada pela negada nega a leitura.

```lean
theorem a_letra_no_espelho (bits : List Bool) (v : ℕ) (b : Bool) (h : v < bits.length) :
    (bits[v]? == some (!b)) = !(bits[v]? == some b) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.a_clausula_no_espelho` (proof elided · prova elidida)

> Numa cláusula cujas letras a palavra tem, “alguma letra do espelho” é a negação de “toda
> letra”.

```lean
theorem a_clausula_no_espelho (bits : List Bool) (C : List (ℕ × Bool))
    (h : ∀ p ∈ C, p.1 < bits.length) :
    ((C.map fun p : ℕ × Bool => (p.1, !p.2)).any fun p => (bits[p.1]? == some p.2))
      = !(C.all fun p => (bits[p.1]? == some p.2)) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_espelho_conjuga_os_leitores` (proof elided · prova elidida)

> ★ **O ESPELHO CONJUGA OS LEITORES.** Em toda palavra que tem todas as letras do código, o leitor
> do espelho sobre o código é a negação do leitor sobre o código espelhado.

```lean
theorem o_espelho_conjuga_os_leitores (f : List (List (ℕ × Bool))) (bits : List Bool)
    (h : ∀ C ∈ f, ∀ p ∈ C, p.1 < bits.length) :
    leitorDoEspelho f bits = !(APonteAoTM2.verificaNaFita (espelhoDoCodigo f) bits) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_espelho_guarda_as_letras` (proof elided · prova elidida)

> O espelho não muda os índices das letras do código: só troca a afirmada pela negada.

```lean
theorem o_espelho_guarda_as_letras (f : List (List (ℕ × Bool))) (m : ℕ)
    (h : ∀ C ∈ f, ∀ p ∈ C, p.1 < m) : ∀ C ∈ espelhoDoCodigo f, ∀ p ∈ C, p.1 < m := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_leitor_e_o_avesso_do_espelho` (proof elided · prova elidida)

> ★ **O LEITOR É O AVESSO DO ESPELHO.** Em toda palavra que tem todas as letras do código, o leitor
> sobre o código é a negação do leitor do espelho sobre o código espelhado.

```lean
theorem o_leitor_e_o_avesso_do_espelho (f : List (List (ℕ × Bool))) (bits : List Bool)
    (h : ∀ C ∈ f, ∀ p ∈ C, p.1 < bits.length) :
    APonteAoTM2.verificaNaFita f bits = !(leitorDoEspelho (espelhoDoCodigo f) bits) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.sem_o_indice_o_espelho_nao_conjuga` (proof elided · prova elidida)

> ★ **PAREDE: SEM O ÍNDICE O ESPELHO NÃO CONJUGA.** Na palavra vazia, que não tem a letra da
> cláusula `[(0, true)]`, as duas leituras dão falso.

```lean
theorem sem_o_indice_o_espelho_nao_conjuga :
    leitorDoEspelho [[(0, true)]] [] = false ∧
      APonteAoTM2.verificaNaFita (espelhoDoCodigo [[(0, true)]]) [] = false := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_mesmo_codigo_dois_vereditos` (proof elided · prova elidida)

> ★ **O MESMO CÓDIGO, DOIS VEREDITOS.** A lista `[[]]` não tem Nome para o leitor, e toda palavra é
> aceita nela pelo leitor do espelho; na lista vazia é o contrário.

```lean
theorem o_mesmo_codigo_dois_vereditos :
    (decideSAT [[]] = false ∧ ∀ bits : List Bool, leitorDoEspelho [[]] bits = true) ∧
      (decideSAT [] = true ∧ ∀ bits : List Bool, leitorDoEspelho [] bits = false) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.ha_um_teto` (proof elided · prova elidida)

> Todo código tem um teto para os índices das suas letras.

```lean
theorem ha_um_teto (f : List (List (ℕ × Bool))) : ∃ m : ℕ, ∀ C ∈ f, ∀ p ∈ C, p.1 < m := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.a_palavra_maior_le_o_mesmo` (proof elided · prova elidida)

> A palavra que o leitor aceita continua aceita quando ganha letras no fim.

```lean
theorem a_palavra_maior_le_o_mesmo (f : List (List (ℕ × Bool))) (bs ext : List Bool)
    (h : APonteAoTM2.verificaNaFita f bs = true) :
    APonteAoTM2.verificaNaFita f (bs ++ ext) = true := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.a_mentira_e_verdade_no_espelho` (proof elided · prova elidida)

> ★ **NO ESPELHO, A MENTIRA É VERDADE.** A fórmula não tem Nome se e só se o leitor do espelho diz
> sim, no código espelhado, a toda palavra que tem todas as letras. O nome é a leitura [ONTO] do
> cabeçalho.

```lean
theorem a_mentira_e_verdade_no_espelho (f : List (List (ℕ × Bool))) :
    decideSAT f = false ↔
      ∀ bits : List Bool, (∀ C ∈ f, ∀ p ∈ C, p.1 < bits.length) →
        leitorDoEspelho (espelhoDoCodigo f) bits = true := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.para_o_leitor_do_espelho_o_nome_esta_escrito` (proof elided · prova elidida)

> ★ **PARA O LEITOR DO ESPELHO O NOME ESTÁ ESCRITO.** O leitor do espelho aceita alguma palavra se e
> só se alguma cláusula do código não traz a mesma letra afirmada e negada. Aqui “Nome” é a palavra
> que o leitor do espelho aceita, e não um Nome da fórmula: o enunciado é o critério sobre as
> cláusulas.

```lean
theorem para_o_leitor_do_espelho_o_nome_esta_escrito (f : List (List (ℕ × Bool))) :
    (∃ bits : List Bool, leitorDoEspelho f bits = true) ↔
      ∃ C ∈ f, ∀ p ∈ C, ∀ q ∈ C, p.1 = q.1 → p.2 = q.2 := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.a_lista_so_de_vazias` (proof elided · prova elidida)

> Numa lista só de cláusulas vazias, o leitor aceita se e só se a lista é vazia, e o leitor do
> espelho aceita se e só se ela não é; em toda palavra.

```lean
theorem a_lista_so_de_vazias (Ψ : CNF n) (h : ∀ E ∈ Ψ, E = []) (bits : List Bool) :
    APonteAoTM2.verificaNaFita (APonteAoTM2.aFormulaNaFita Ψ) bits = Ψ.isEmpty ∧
      leitorDoEspelho (APonteAoTM2.aFormulaNaFita Ψ) bits = !Ψ.isEmpty := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.na_sombra_final_os_dois_leitores_se_opoem` (proof elided · prova elidida)

> ★ **NA SOMBRA FINAL OS DOIS LEITORES SE OPÕEM.** Depois das `n` mortes, os dois leitores leem a
> mesma lista e dizem o contrário um do outro em toda palavra: com Nome, o leitor diz sim a toda
> palavra e o do espelho diz não; sem Nome, o leitor diz não a toda palavra e o do espelho diz sim.

```lean
theorem na_sombra_final_os_dois_leitores_se_opoem (φ : CNF n) :
    (SAT φ → ∀ bits : List Bool,
      APonteAoTM2.verificaNaFita
          (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = true ∧
        leitorDoEspelho
          (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = false) ∧
      (¬ SAT φ → ∀ bits : List Bool,
        APonteAoTM2.verificaNaFita
            (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = false ∧
          leitorDoEspelho
            (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = true) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_que_se_ve_quando_medido_e_a_representacao_do_posto` (proof elided · prova elidida)

> ★ **O QUE SE VÊ, QUANDO MEDIDO, É A REPRESENTAÇÃO DO POSTO.** Para um Nome de dois níveis, a
> medida da palavra que o Nome objeto escreve no par é o posto da matriz dele sobre dois: um número
> inteiro sobre a dimensão. Dois Nomes têm a mesma medida se e só se as suas matrizes têm o mesmo
> posto.

```lean
theorem o_que_se_ve_quando_medido_e_a_representacao_do_posto (N N' : TGLExt.Identidade.Nome Bool) :
    ⟪Ω, esq (TGLExt.AEscala.nomeObjeto N) Ω⟫_ℂ = ((TGLExt.AEscala.nomeObjeto N).rank : ℂ) / 2
    ∧ (⟪Ω, esq (TGLExt.AEscala.nomeObjeto N) Ω⟫_ℂ = ⟪Ω, esq (TGLExt.AEscala.nomeObjeto N') Ω⟫_ℂ
        ↔ (TGLExt.AEscala.nomeObjeto N).rank = (TGLExt.AEscala.nomeObjeto N').rank) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_codigo_total_e_invisivel_e_se_toca_na_palavra` (proof elided · prova elidida)

> ★ **O CÓDIGO TOTAL É INVISÍVEL À MEDIDA E SE TOCA NA PALAVRA.** Para um Nome de dois níveis:
> quando o posto da matriz é um, o resto `1 − P` é outro Nome, com a mesma medida; a medida do Nome só
> não é a de nenhum outro quando ele é o vazio ou o inteiro; e dois Nomes que escrevem no par a mesma
> palavra são o mesmo: a palavra guarda o código inteiro.

```lean
theorem o_codigo_total_e_invisivel_e_se_toca_na_palavra (N : TGLExt.Identidade.Nome Bool) :
    ((TGLExt.AEscala.nomeObjeto N).rank = 1 →
        ∃ R : TGLExt.Identidade.Nome Bool,
          TGLExt.AEscala.nomeObjeto R = 1 - TGLExt.AEscala.nomeObjeto N
          ∧ TGLExt.AEscala.nomeObjeto R ≠ TGLExt.AEscala.nomeObjeto N
          ∧ ⟪Ω, esq (TGLExt.AEscala.nomeObjeto R) Ω⟫_ℂ
              = ⟪Ω, esq (TGLExt.AEscala.nomeObjeto N) Ω⟫_ℂ)
    ∧ ((∀ N' : TGLExt.Identidade.Nome Bool,
          ⟪Ω, esq (TGLExt.AEscala.nomeObjeto N') Ω⟫_ℂ = ⟪Ω, esq (TGLExt.AEscala.nomeObjeto N) Ω⟫_ℂ
            → TGLExt.AEscala.nomeObjeto N' = TGLExt.AEscala.nomeObjeto N)
        ↔ (TGLExt.AEscala.nomeObjeto N = 0 ∨ TGLExt.AEscala.nomeObjeto N = 1))
    ∧ (∀ N' : TGLExt.Identidade.Nome Bool,
        esq (TGLExt.AEscala.nomeObjeto N') Ω = esq (TGLExt.AEscala.nomeObjeto N) Ω
          → TGLExt.AEscala.nomeObjeto N' = TGLExt.AEscala.nomeObjeto N) := …
```

**def** `TGLExt.OCodigoEAMaquinaDeLeitura.verboNoPar`

> O Verbo no par: o operador de `H4` que aplica `P` de um lado e a imagem de `P` pelo espelho do
> outro, somado ao mesmo com `1 − P`.

```lean
noncomputable def verboNoPar (P : M2) : H4 →ₗ[ℂ] H4 :=
  (esq P).comp (dir (P.map conj)) + (esq (1 - P)).comp (dir ((1 - P).map conj))
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_verbo_no_par` (proof elided · prova elidida)

> ★ **O VERBO, NO PAR.** Para um Nome de dois níveis e toda matriz `z`, o Verbo no par leva a
> palavra de `z` à palavra de `nameOp P z`, o operador do Nome aplicado a `z`: o código de um lado e a
> imagem dele pelo espelho do outro, somados sobre o posto e o resto. E `z` está na morada do Nome se
> e só se o Verbo no par devolve a palavra de `z` como é.

```lean
theorem o_verbo_no_par (N : TGLExt.Identidade.Nome Bool) (z : M2) :
    verboNoPar (TGLExt.AEscala.nomeObjeto N) (esq z Ω)
        = esq (TGLExt.nameOp (TGLExt.AEscala.nomeObjeto N) z) Ω
    ∧ (z ∈ TGLExt.OHabitanteDoNome.morada (TGLExt.AEscala.nomeObjeto N)
        ↔ verboNoPar (TGLExt.AEscala.nomeObjeto N) (esq z Ω) = esq z Ω) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.esq_no_produto_interno` (proof elided · prova elidida)

> O primeiro fator passa para o outro lado do produto interno como a conjugada transposta.

```lean
theorem esq_no_produto_interno (a : M2) (x y : H4) :
    ⟪esq a x, y⟫_ℂ = ⟪x, esq a.conjTranspose y⟫_ℂ := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.dir_no_produto_interno` (proof elided · prova elidida)

> O segundo fator passa para o outro lado do produto interno como a conjugada transposta.

```lean
theorem dir_no_produto_interno (b : M2) (x y : H4) :
    ⟪dir b x, y⟫_ℂ = ⟪x, dir b.conjTranspose y⟫_ℂ := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.no_par_o_verbo_da_algebra_e_o_verbo_dos_vetores` (proof elided · prova elidida)

> ★ **NO PAR, O VERBO DA ÁLGEBRA É O VERBO DOS VETORES.** Para um Nome de dois níveis: a imagem do
> Verbo no par são as palavras da morada, as das matrizes que o Verbo da álgebra devolve como são; e,
> para todo subespaço `K` de `H4` cujos vetores são essas palavras, a projeção ortogonal sobre `K`,
> vista em `H4` (o Verbo dos vetores de `OHabitanteDoNome` seguido do Nome em ato), é o Verbo no par.
> A prova passa pela simetria e pela idempotência do Verbo no par e pela unicidade
> `OHabitanteDoNome.o_unico_ato_do_verbo_e_ser_fiel`.

```lean
theorem no_par_o_verbo_da_algebra_e_o_verbo_dos_vetores (N : TGLExt.Identidade.Nome Bool) :
    (∀ w : H4, w ∈ LinearMap.range (verboNoPar (TGLExt.AEscala.nomeObjeto N))
        ↔ ∃ z ∈ TGLExt.OHabitanteDoNome.morada (TGLExt.AEscala.nomeObjeto N), w = esq z Ω)
    ∧ (∀ (K : Submodule ℂ H4) [K.HasOrthogonalProjection],
        (∀ w : H4, w ∈ K
          ↔ ∃ z ∈ TGLExt.OHabitanteDoNome.morada (TGLExt.AEscala.nomeObjeto N), w = esq z Ω)
        → ∀ v : H4, K.starProjection v = verboNoPar (TGLExt.AEscala.nomeObjeto N) v) := …
```

**theorem** `TGLExt.OCodigoEAMaquinaDeLeitura.o_verbo_no_par_pede_os_dois_lados` (proof elided · prova elidida)

> ★ **O VERBO NO PAR PEDE OS DOIS LADOS.** Para um Nome de dois níveis, o Verbo no par é a ação de
> uma matriz de um lado só, do primeiro fator ou do segundo, se e só se o Nome objeto é o vazio ou o
> inteiro; e nesses dois ele é a identidade de `H4`. Fora deles, que para dois níveis é o posto um
> (`iguais_e_nao_coincidentes_no_posto_um`), ele só se escreve com o código de um lado e a imagem dele
> pelo espelho do outro.

```lean
theorem o_verbo_no_par_pede_os_dois_lados (N : TGLExt.Identidade.Nome Bool) :
    ((∃ a : M2, verboNoPar (TGLExt.AEscala.nomeObjeto N) = esq a)
        ↔ (TGLExt.AEscala.nomeObjeto N = 0 ∨ TGLExt.AEscala.nomeObjeto N = 1))
    ∧ ((∃ b : M2, verboNoPar (TGLExt.AEscala.nomeObjeto N) = dir b)
        ↔ (TGLExt.AEscala.nomeObjeto N = 0 ∨ TGLExt.AEscala.nomeObjeto N = 1))
    ∧ ((TGLExt.AEscala.nomeObjeto N = 0 ∨ TGLExt.AEscala.nomeObjeto N = 1)
        → ∀ x : H4, verboNoPar (TGLExt.AEscala.nomeObjeto N) x = x) := …
```

