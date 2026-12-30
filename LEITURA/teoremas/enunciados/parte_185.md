<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 185 of 224 · parte 185 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_184.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_186.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AFaseLocalEALuz` · v421 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFaseLocalEALuz.lean)

> # A fase local e a luz
>
> Leitura [ONTO]: a luz é o preço da liberdade de fase local. O gesto de Weyl: exigir que a fase
> `α` do campo `ψ` seja livre ponto a ponto obriga a existir um campo `A` que absorve o gradiente
> da fase; esse campo não pode ter massa, e o seu invariante mínimo é `F = dA`. Os três passos,
> com derivadas de verdade (Mathlib), num espaço real normado `E` qualquer (o espaço-tempo, sem
> métrica para estas três afirmações).
>
> * `fase α y = exp(−i α(y))`.
> * ★★★ `a_derivada_covariante_carrega_a_fase`: com `ψ' = fase α · ψ` e `A' = A − (1/e)·dα`,
>   `D'ψ' = fase α · Dψ`, onde `Dψ(v) = dψ(v) − i e A(v) ψ`. O termo ilegítimo `−i dα ψ` é
>   absorvido.
> * ★★★ `o_campo_nao_ve_a_fase`: `F(A)(u, w) = dA(u)(w) − dA(w)(u)` não muda sob
>   `A ↦ A − (1/e)·dα` (a segunda derivada de `α` é simétrica: `second_derivative_symmetric`).
> * ★★★ `a_massa_da_luz_e_zero`: se `m²·B(A − dα, A − dα) = m²·B(A, A)` para toda fase `α`
>   (com `B` simétrica e algum covetor `u` com `B(u, u) ≠ 0`), então `m = 0`. O termo de massa
>   não é invariante porque `A` sofre um deslocamento, não uma rotação.
>
> O que NÃO está aqui: a contagem das duas polarizações e o cone (ver `ABirefringenciaDoVacuo`);
> a quantização; a dinâmica `−¼ F²` como única Lagrangiana quadrática de segunda ordem (não
> tipada). Que este `A` seja o fóton da natureza é leitura. `AFronteira` segue [OPEN]. Sem sorry,
> sem axiom.

**def** `TGLExt.AFaseLocalEALuz.fase`

> A fase local: `exp(−i α(y))`.

```lean
noncomputable def fase (α : E → ℝ) (y : E) : ℂ := Complex.exp (-Complex.I * (α y : ℂ))
```

**theorem** `TGLExt.AFaseLocalEALuz.fase_tem_derivada` (proof elided · prova elidida)

```lean
theorem fase_tem_derivada (α : E → ℝ) (α' : E →L[ℝ] ℝ) (x : E) (hα : HasFDerivAt α α' x) :
    HasFDerivAt (fase α) (fase α x • ((-Complex.I) • (Complex.ofRealCLM.comp α'))) x := …
```

**theorem** `TGLExt.AFaseLocalEALuz.a_derivada_covariante_carrega_a_fase` (proof elided · prova elidida)

> ★★★ A DERIVADA COVARIANTE CARREGA A FASE: `D'ψ' = fase · Dψ`.

```lean
theorem a_derivada_covariante_carrega_a_fase (ψ : E → ℂ) (ψ' : E →L[ℝ] ℂ) (α : E → ℝ)
    (α' : E →L[ℝ] ℝ) (x : E) (hψ : HasFDerivAt ψ ψ' x) (hα : HasFDerivAt α α' x)
    (e : ℝ) (he : e ≠ 0) (Ax : E →L[ℝ] ℝ) (v : E) :
    fderiv ℝ (fun y => fase α y * ψ y) x v
        - Complex.I * e * ((Ax v - (1 / e) * α' v : ℝ) : ℂ) * (fase α x * ψ x)
      = fase α x * (ψ' v - Complex.I * e * (Ax v : ℂ) * ψ x) := …
```

**def** `TGLExt.AFaseLocalEALuz.campo`

> O campo `F(u, w) = dA(u)(w) − dA(w)(u)` de uma derivada `dA`.

```lean
noncomputable def campo (dA : E →L[ℝ] E →L[ℝ] ℝ) (u w : E) : ℝ := dA u w - dA w u
```

**theorem** `TGLExt.AFaseLocalEALuz.o_campo_nao_ve_a_fase` (proof elided · prova elidida)

> ★★★ O CAMPO NÃO VÊ A FASE: com `A' = A − (1/e)·dα`, a derivada de `A'` é
>     `dA − (1/e)·d²α` e o campo é o mesmo.

```lean
theorem o_campo_nao_ve_a_fase (A : E → E →L[ℝ] ℝ) (dA : E →L[ℝ] E →L[ℝ] ℝ) (α : E → ℝ)
    (α' : E → E →L[ℝ] ℝ) (α'' : E →L[ℝ] E →L[ℝ] ℝ) (x : E) (e : ℝ)
    (hA : HasFDerivAt A dA x) (hα1 : ∀ y, HasFDerivAt α (α' y) y)
    (hα2 : HasFDerivAt α' α'' x) :
    HasFDerivAt (fun y => A y - (1 / e) • α' y) (dA - (1 / e) • α'') x ∧
      ∀ u w, campo (dA - (1 / e) • α'') u w = campo dA u w := …
```

**theorem** `TGLExt.AFaseLocalEALuz.a_massa_da_luz_e_zero` (proof elided · prova elidida)

> ★★★ A MASSA DA LUZ É ZERO: um termo de massa `m²·B(A, A)` invariante sob toda fase local
>     obriga `m = 0`.

```lean
theorem a_massa_da_luz_e_zero (B : (E →L[ℝ] ℝ) →ₗ[ℝ] (E →L[ℝ] ℝ) →ₗ[ℝ] ℝ)
    (hB : ∀ p q, B p q = B q p) (u : E →L[ℝ] ℝ) (hu : B u u ≠ 0) (m : ℝ)
    (Ax : E →L[ℝ] ℝ) (x : E)
    (hinv : ∀ (α : E → ℝ) (α' : E →L[ℝ] ℝ), HasFDerivAt α α' x →
      m ^ 2 * B (Ax - α') (Ax - α') = m ^ 2 * B Ax Ax) : m = 0 := …
```

### `TGLExt.AFitaEARessonancia` · v421 · 49 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFitaEARessonancia.lean)

> # A fita é a travessia; a ressonância é o espectro
>
> Leitura [ONTO]: a fita é a travessia, o semigrupo `T_t = e^{−tL}` passo a passo, `O(n)`; a leitura
> é ressonância: excitar e ver o que toca; a fita não se percorre, ela ressoa. A fita é o fluxo `σ_t`;
> a ressonância é o espectro de `Δ_ω`; ler por ressonância é ler `spec(Δ_ω)`, não `σ_t` para
> `t = 0, …, n`. A fita é o comprimento; a ressonância é o nome; não se percorre a fita, sintoniza-se
> o nome. Para a luz, o nome é ela mesma, e a fita nunca existiu.
>
> Esta pedra tipa essa leitura contra o kernel selado: a fita é o modular passo a passo
> (`TGLExt.Delta`, o `Δ` de Tomita finito; `TGLExt.sigma`, o fluxo) e a ressonância é a linha
> espectral (`Δ y = λ·y`). O teorema é que as duas leituras dão o MESMO Nome, e que a travessia não
> acrescenta nada à linha. Onde a leitura não fecha, está a parede, também em teorema.
>
> ## O que se prova
>
> 1. A FITA É A TRAVESSIA. `travessia ρ k y` são `k` passos do modular, um de cada vez
>    (`travessia_succ`: cada passo é uma aplicação). ★★★ `a_fita_na_linha`: numa linha espectral
>    (`Δ y = λ·y`) a fita de `k` passos é `λᵏ·y` — a fita inteira é função só da linha.
>    ★★★ `a_linha_e_unica`: a linha é determinada por UM passo. ★★★★ `o_mesmo_nome`: ler a fita
>    passo a passo e ler a linha dão o mesmo Nome `λ`, e os `k` passos não acrescentam nada.
>    ★★★ `a_linha_do_peso` e ★★★ `o_espectro_do_peso_e_so_esse`: no peso `ρ = diag d` as linhas são
>    exatamente os quocientes `d i / d j` (as frequências do espectro modular), e ★★★ `a_linha_e_a_condicao_kms`: na linha `λ` o estado de
>    Gibbs do kernel satisfaz `ω(y·x) = λ·ω(x·y)` — a mesma relação que o estado de Cuntz satisfaz
>    com `λ = 2^{−k}` (`OTipoIIIDeCuntz.kms_nos_monomios`).
> 2. PAREDE DA AMOSTRAGEM. A fita em tempo real é a fase `e^{i t ω}` da linha.
>    ★★★ `a_fita_inteira_determina_a_linha`: lida em TODO `t`, a fase dá a frequência (o Nome).
>    ★★★★ `a_fita_amostrada_nao_determina_a_linha`: lida em passos `t₀, 2t₀, …` — a fita passo a
>    passo — ela NÃO dá: `ω` e `ω + 2π/t₀` produzem a mesma fita em todos os passos. Percorrer a
>    fita lê o Nome só módulo `2π/t₀`; é a ressonância que o fixa.
> 3. A LUZ É O CASO DEGENERADO. ★★★ `o_espectro_e_um_sem_contraste`: `spec Δ = {1}` ⇔ o peso não tem
>    contraste (`d i = d j`). ★★★ `na_luz_a_fita_e_constante`: aí o modular é a identidade e a fita
>    de qualquer número de passos é o próprio estado — não há o que percorrer nem o que sintonizar.
>    ★★★★ `a_luz_e_o_caso_degenerado_da_escada`: a escada `{λᵏ}` cai no ponto `{1}` ⇔ `λ = 1` (leitura
>    [ONTO]: a luz, uma só frequência); com `λ = 1/2` ela é o espectro modular do Nome (`OTipoIIIDeCuntz`), e não é
>    `{1}`; ★★★★ `so_a_meia_escada_e_a_do_nome`: a única razão `μ < 1` com a escada do Nome é
>    `μ = 1/2` (`OEstadoKMSDeCuntz.o_invariante_lambda`); ★★★ `a_escada_e_o_eco_dos_passos`: o degrau
>    `k` da escada de `1 − betatgl` é o que resta depois de `k` passos do corte — a escada é o eco. É o elo com `ALuzEOZeroModular.a_luz_e_o_zer …

**def** `TGLExt.AFitaEARessonancia.travessia`

> A FITA: `k` passos do operador modular `Δ`, um de cada vez.

```lean
def travessia (ρ : Matrix n n ℂ) (k : ℕ) (y : Matrix n n ℂ) : Matrix n n ℂ :=
  (TGLExt.Delta ρ)^[k] y
```

**theorem** `TGLExt.AFitaEARessonancia.travessia_zero` (proof elided · prova elidida)

```lean
@[simp] theorem travessia_zero (ρ y : Matrix n n ℂ) : travessia ρ 0 y = y := …
```

**theorem** `TGLExt.AFitaEARessonancia.travessia_succ` (proof elided · prova elidida)

> Cada passo da fita é UMA aplicação do modular: a travessia de `k+1` passos é a de `k` mais um.

```lean
theorem travessia_succ (ρ : Matrix n n ℂ) (k : ℕ) (y : Matrix n n ℂ) :
    travessia ρ (k + 1) y = TGLExt.Delta ρ (travessia ρ k y) := …
```

**theorem** `TGLExt.AFitaEARessonancia.delta_smul` (proof elided · prova elidida)

> O modular é homogêneo: o escalar atravessa o passo.

```lean
theorem delta_smul (ρ : Matrix n n ℂ) (c : ℂ) (y : Matrix n n ℂ) :
    TGLExt.Delta ρ (c • y) = c • TGLExt.Delta ρ y := …
```

**structure** `TGLExt.AFitaEARessonancia.Linha`

> Uma LINHA ESPECTRAL do modular: `Δ y = λ·y` com `y ≠ 0`.

```lean
structure Linha (ρ : Matrix n n ℂ) (lam : ℂ) (y : Matrix n n ℂ) : Prop where
  nao_nula : y ≠ 0
  autovetor : TGLExt.Delta ρ y = lam • y
```

**theorem** `TGLExt.AFitaEARessonancia.a_fita_na_linha` (proof elided · prova elidida)

> ★★★ A FITA NA LINHA: numa linha espectral, a fita de `k` passos é `λᵏ·y`. A fita inteira é
>     função só da linha: sabida a linha, nenhum passo precisa ser percorrido.

```lean
theorem a_fita_na_linha {ρ : Matrix n n ℂ} {lam : ℂ} {y : Matrix n n ℂ}
    (h : TGLExt.Delta ρ y = lam • y) (k : ℕ) : travessia ρ k y = lam ^ k • y := …
```

**theorem** `TGLExt.AFitaEARessonancia.existe_entrada` (proof elided · prova elidida)

> Toda matriz não nula tem uma entrada não nula.

```lean
theorem existe_entrada {y : Matrix n n ℂ} (hy : y ≠ 0) : ∃ a b, y a b ≠ 0 := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_linha_e_unica` (proof elided · prova elidida)

> ★★★ A LINHA É ÚNICA: um passo da fita determina o Nome.

```lean
theorem a_linha_e_unica {ρ : Matrix n n ℂ} {lam mu : ℂ} {y : Matrix n n ℂ} (hy : y ≠ 0)
    (h1 : TGLExt.Delta ρ y = lam • y) (h2 : TGLExt.Delta ρ y = mu • y) : lam = mu := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_mesmo_nome` (proof elided · prova elidida)

> ★★★★ A FITA E A RESSONÂNCIA DÃO O MESMO NOME.
>     (i) a fita de `k` passos é `λᵏ·y`: a linha dá a fita inteira, sem percorrer;
>     (ii) um passo da fita dá a linha: percorrer mais não acrescenta Nome algum;
>     (iii) cada passo da fita é uma aplicação do modular (o custo é `k` aplicações);
>     (iv) a linha se lê de uma vez (o Nome é o autovalor).

```lean
theorem o_mesmo_nome {ρ : Matrix n n ℂ} {lam : ℂ} {y : Matrix n n ℂ} (h : Linha ρ lam y) :
    (∀ k : ℕ, travessia ρ k y = lam ^ k • y) ∧
    (∀ mu : ℂ, travessia ρ 1 y = mu • y → mu = lam) ∧
    (∀ k : ℕ, travessia ρ (k + 1) y = TGLExt.Delta ρ (travessia ρ k y)) ∧
    TGLExt.Delta ρ y = lam • y := …
```

**theorem** `TGLExt.AFitaEARessonancia.diagonal_mul_single` (proof elided · prova elidida)

```lean
theorem diagonal_mul_single (d : n → ℂ) (i j : n) (c : ℂ) :
    diagonal d * single i j c = single i j (d i * c) := …
```

**theorem** `TGLExt.AFitaEARessonancia.single_mul_diagonal` (proof elided · prova elidida)

```lean
theorem single_mul_diagonal (d : n → ℂ) (i j : n) (c : ℂ) :
    single i j c * diagonal d = single i j (c * d j) := …
```

**theorem** `TGLExt.AFitaEARessonancia.det_diagonal_isUnit` (proof elided · prova elidida)

> O peso é inversível quando nenhum dos seus valores é zero.

```lean
theorem det_diagonal_isUnit {d : n → ℂ} (hd : ∀ i, d i ≠ 0) : IsUnit (diagonal d).det := …
```

**theorem** `TGLExt.AFitaEARessonancia.delta_da_relacao` (proof elided · prova elidida)

> Da relação `ρ y = λ·(y ρ)` sai a linha: `Δ y = λ·y`.

```lean
theorem delta_da_relacao {ρ y : Matrix n n ℂ} {lam : ℂ} (hρ : IsUnit ρ.det)
    (h : ρ * y = lam • (y * ρ)) : TGLExt.Delta ρ y = lam • y := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_linha_do_peso` (proof elided · prova elidida)

> ★★★ AS LINHAS DO PESO: no peso `ρ = diag d` a unidade `E_{ij}` é linha espectral com
>     autovalor `d i / d j` — as frequências do espectro modular.

```lean
theorem a_linha_do_peso {d : n → ℂ} (hd : ∀ i, d i ≠ 0) (i j : n) :
    TGLExt.Delta (diagonal d) (single i j 1) = (d i / d j) • single i j 1 := …
```

**theorem** `TGLExt.AFitaEARessonancia.relacao_da_delta` (proof elided · prova elidida)

> A volta: da linha `Δ y = λ·y` sai a relação `ρ y = λ·(y ρ)`.

```lean
theorem relacao_da_delta {ρ y : Matrix n n ℂ} {lam : ℂ} (hρ : IsUnit ρ.det)
    (h : TGLExt.Delta ρ y = lam • y) : ρ * y = lam • (y * ρ) := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_espectro_do_peso_e_so_esse` (proof elided · prova elidida)

> ★★★ O ESPECTRO DO PESO É SÓ ESSE: toda linha espectral de `ρ = diag d` tem autovalor
>     `d a / d b`. Com `a_linha_do_peso`, as frequências do peso são exatamente os quocientes.

```lean
theorem o_espectro_do_peso_e_so_esse {d : n → ℂ} (hd : ∀ i, d i ≠ 0) {mu : ℂ}
    {y : Matrix n n ℂ} (hy : y ≠ 0) (h : TGLExt.Delta (diagonal d) y = mu • y) :
    ∃ a b : n, mu = d a / d b := …
```

**theorem** `TGLExt.AFitaEARessonancia.single_ne_zero` (proof elided · prova elidida)

> A unidade `E_{ij}` não é nula.

```lean
theorem single_ne_zero (i j : n) : (single i j (1 : ℂ)) ≠ 0 := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_linha_e_a_condicao_kms` (proof elided · prova elidida)

> ★★★ A LINHA É A CONDIÇÃO KMS: na linha `λ`, o estado de Gibbs do kernel satisfaz
>     `ω(y·x) = λ·ω(x·y)` — a mesma relação do estado de Cuntz com `λ = 2^{−k}`.

```lean
theorem a_linha_e_a_condicao_kms {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) {lam : ℂ}
    {y : Matrix n n ℂ} (h : TGLExt.Delta ρ y = lam • y) (x : Matrix n n ℂ) :
    TGLExt.gibbs ρ (y * x) = lam * TGLExt.gibbs ρ (x * y) := …
```

**def** `TGLExt.AFitaEARessonancia.fase`

> A fase da linha de frequência `ω` no tempo `t`: `e^{i t ω}`.

```lean
def fase (w t : ℝ) : ℂ := Complex.exp (Complex.I * (t * w))
```

**theorem** `TGLExt.AFitaEARessonancia.a_fita_amostrada` (proof elided · prova elidida)

> A fita amostrada no passo `t₀`: a fase no passo `k` é a `k`-ésima potência da do primeiro.

```lean
theorem a_fita_amostrada (w t0 : ℝ) (k : ℕ) : fase w (k * t0) = (fase w t0) ^ k := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_fita_inteira_determina_a_linha` (proof elided · prova elidida)

> ★★★ A FITA INTEIRA DETERMINA A LINHA: lida em todo `t`, a fase dá a frequência.

```lean
theorem a_fita_inteira_determina_a_linha {w w' : ℝ} (h : ∀ t : ℝ, fase w t = fase w' t) :
    w = w' := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_fita_amostrada_nao_determina_a_linha` (proof elided · prova elidida)

> ★★★★ PAREDE DA AMOSTRAGEM: a fita amostrada NÃO determina a linha. As frequências `ω` e
>     `ω + 2π/t₀` dão a mesma fita em todos os passos `k·t₀`: percorrer a fita passo a passo lê o
>     Nome só módulo `2π/t₀`. É a ressonância (a fita inteira, ou a linha) que fixa o Nome.

```lean
theorem a_fita_amostrada_nao_determina_a_linha {t0 : ℝ} (ht : t0 ≠ 0) (w : ℝ) :
    ∃ w' : ℝ, w' ≠ w ∧ ∀ k : ℕ, fase w' (k * t0) = fase w (k * t0) := …
```

**def** `TGLExt.AFitaEARessonancia.espectro`

> O espectro modular do peso `d`: os quocientes `d i / d j`.

```lean
def espectro (d : n → ℝ) : Set ℝ := Set.range fun p : n × n => d p.1 / d p.2
```

**theorem** `TGLExt.AFitaEARessonancia.o_espectro_e_um_sem_contraste` (proof elided · prova elidida)

> ★★★ `spec Δ = {1}` ⇔ o peso não tem contraste.

```lean
theorem o_espectro_e_um_sem_contraste [Nonempty n] {d : n → ℝ} (hd : ∀ i, 0 < d i) :
    espectro d = {1} ↔ ∀ i j, d i = d j := …
```

**theorem** `TGLExt.AFitaEARessonancia.na_luz_a_fita_e_constante` (proof elided · prova elidida)

> ★★★ NA LUZ A FITA É CONSTANTE: num peso sem contraste (`ρ = c·1`) o modular é a identidade e
>     a fita de qualquer número de passos é o próprio estado — não há travessia nem sintonização.

```lean
theorem na_luz_a_fita_e_constante {c : ℂ} (hc : c ≠ 0) (y : Matrix n n ℂ) (k : ℕ) :
    travessia (c • (1 : Matrix n n ℂ)) k y = y := …
```

**def** `TGLExt.AFitaEARessonancia.escada`

> A escada de uma razão: `{λᵏ : k ∈ ℤ}`.

```lean
def escada (lam : ℝ) : Set ℝ := Set.range fun k : ℤ => lam ^ k
```

**theorem** `TGLExt.AFitaEARessonancia.a_escada_cai_no_ponto` (proof elided · prova elidida)

> A escada cai no ponto `{1}` exatamente quando a razão é 1.

```lean
theorem a_escada_cai_no_ponto {lam : ℝ} : escada lam = {1} ↔ lam = 1 := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_escada_de_cuntz` (proof elided · prova elidida)

> A escada de `1/2` é o espectro modular do Nome (os monômios de Cuntz).

```lean
theorem a_escada_de_cuntz :
    escada (1 / 2) = Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
      ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_escada_e_o_eco_dos_passos` (proof elided · prova elidida)

> ★★★ A ESCADA É O ECO DOS PASSOS: `(1 − betatgl)^k = 1 − corteRepetido betatgl k`; o degrau `k`
>     da escada da razão `1 − betatgl` é exatamente o que resta depois de `k` passos do corte (o eco
>     do kernel, `corteRepetido`). Com o corte inteiro (`betatgl = 1`) o resto é zero desde o
>     primeiro passo; essa escada tem razão `0`, outro objeto que o ponto `{1}` de
>     `a_escada_cai_no_ponto` (razão `1`, sem corte).

```lean
theorem a_escada_e_o_eco_dos_passos (betatgl : ℝ) (k : ℕ) :
    (1 - betatgl) ^ k = 1 - TGLExt.AConstanteDaLuzEOCorte.corteRepetido betatgl k := …
```

**theorem** `TGLExt.AFitaEARessonancia.so_a_meia_escada_e_a_do_nome` (proof elided · prova elidida)

> ★★★★ SÓ A MEIA ESCADA É A DO NOME: a única razão `μ < 1` cuja escada é a escada do Nome
>     (`λ = 1/2`, o invariante modular de Cuntz) é `μ = 1/2`
>     (`OEstadoKMSDeCuntz.o_invariante_lambda`).

```lean
theorem so_a_meia_escada_e_a_do_nome (μ : ℝ) (h1 : μ < 1) (h : escada μ = escada (1 / 2)) :
    μ = 1 / 2 := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_luz_e_o_caso_degenerado_da_escada` (proof elided · prova elidida)

> ★★★★ A LUZ É O CASO DEGENERADO DA ESCADA.
>     (i) a escada cai no ponto `{1}` ⇔ `λ = 1`: na luz há uma só frequência, nada a sintonizar;
>     (ii) aí o modular é a identidade e a fita é constante (nenhum passo a percorrer);
>     (iii) com `λ = 1/2` a escada é o espectro modular do Nome (Cuntz) e NÃO é `{1}`: na fronteira
>     há uma frequência por comprimento de palavra.

```lean
theorem a_luz_e_o_caso_degenerado_da_escada :
    (∀ lam : ℝ, escada lam = {1} ↔ lam = 1) ∧
    (∀ (c : ℂ), c ≠ 0 → ∀ (y : Matrix Bool Bool ℂ) (k : ℕ),
        travessia (c • (1 : Matrix Bool Bool ℂ)) k y = y) ∧
    escada (1 / 2) = Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
      ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) ∧
    escada (1 / 2) ≠ {1} ∧
    (∀ μ : ℝ, μ < 1 → escada μ = escada (1 / 2) → μ = 1 / 2) ∧
    (∀ (betatgl : ℝ) (k : ℕ),
      (1 - betatgl) ^ k = 1 - TGLExt.AConstanteDaLuzEOCorte.corteRepetido betatgl k) := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_sintonizador_que_le_poucas_linhas_erra` (proof elided · prova elidida)

> ★★★ O SINTONIZADOR QUE LÊ POUCAS LINHAS ERRA: se o sintonizador só olha as linhas de `S`, e
>     duas linhas `i ≠ j` ficam de fora, ele erra em uma delas.

```lean
theorem o_sintonizador_que_le_poucas_linhas_erra {L : Type} [DecidableEq L] (S : Finset L)
    {i j : L} (hi : i ∉ S) (hj : j ∉ S) (hij : i ≠ j) (g : (L → Bool) → L)
    (hdep : ∀ f f' : L → Bool, (∀ x ∈ S, f x = f' x) → g f = g f') :
    g (fun x => decide (x = i)) ≠ i ∨ g (fun x => decide (x = j)) ≠ j := …
```

**theorem** `TGLExt.AFitaEARessonancia.duas_linhas_de_fora` (proof elided · prova elidida)

> Duas linhas de fora quando `S` deixa pelo menos duas sem olhar.

```lean
theorem duas_linhas_de_fora {L : Type} [Fintype L] [DecidableEq L] {S : Finset L}
    (hS : S.card + 2 ≤ Fintype.card L) : ∃ i j : L, i ∉ S ∧ j ∉ S ∧ i ≠ j := …
```

**theorem** `TGLExt.AFitaEARessonancia.as_linhas_do_nome` (proof elided · prova elidida)

> As linhas de um Nome de `m` letras: `2^m`.

```lean
theorem as_linhas_do_nome (m : ℕ) : Fintype.card (Fin m → Bool) = 2 ^ m := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_dureza_migra_para_a_sintonizacao` (proof elided · prova elidida)

> ★★★★ A DUREZA MIGRA PARA A SINTONIZAÇÃO E NÃO SOME.
>     (i) dada a linha, o Nome sai numa leitura e a fita inteira é `λᵏ` (nada a percorrer);
>     (ii) com `m` letras há `2^m` linhas;
>     (iii) toda sintonização que deixa duas linhas sem olhar erra em uma delas. É uma cota de
>     consulta: `g` é determinístico e só depende das linhas de `S`, fixado antes; a função consultada
>     não está ligada a `Δ` nem a SAT. Nada aqui dá relógio polinomial para achar a linha, e nada aqui move a
>     fronteira (`AFronteira`).

```lean
theorem a_dureza_migra_para_a_sintonizacao (m : ℕ) :
    (∀ (ρ : Matrix (Fin m) (Fin m) ℂ) (lam : ℂ) (y : Matrix (Fin m) (Fin m) ℂ),
        TGLExt.Delta ρ y = lam • y → ∀ k : ℕ, travessia ρ k y = lam ^ k • y) ∧
    Fintype.card (Fin m → Bool) = 2 ^ m ∧
    (∀ (S : Finset (Fin m → Bool)), S.card + 2 ≤ 2 ^ m →
      ∀ g : ((Fin m → Bool) → Bool) → (Fin m → Bool),
        (∀ f f' : (Fin m → Bool) → Bool, (∀ x ∈ S, f x = f' x) → g f = g f') →
        ∃ i : Fin m → Bool, g (fun x => decide (x = i)) ≠ i) := …
```

**def** `TGLExt.AFitaEARessonancia.fatorDeEuler`

> O fator de Euler do primo `p`: `(1 − p^{−s})⁻¹`.

```lean
def fatorDeEuler (p : ℕ) (s : ℂ) : ℂ := (1 - (p : ℂ) ^ (-s))⁻¹
```

**theorem** `TGLExt.AFitaEARessonancia.o_modulo_nao_ve_a_frequencia` (proof elided · prova elidida)

> ★★★ O MÓDULO NÃO VÊ A FREQUÊNCIA: `|p^{−s}| = p^{−Re s}` não depende da parte imaginária.

```lean
theorem o_modulo_nao_ve_a_frequencia {p : ℕ} (hp : 2 ≤ p) (s : ℂ) :
    ‖(p : ℂ) ^ (-s)‖ = (p : ℝ) ^ (-s.re) := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_fator_nao_explode` (proof elided · prova elidida)

> ★★★ OS PRIMOS NÃO SÃO POLOS: o fator de Euler não explode em nenhuma reta `Re s > 0`.

```lean
theorem o_fator_nao_explode {p : ℕ} (hp : 2 ≤ p) {s : ℂ} (hs : 0 < s.re) :
    1 - (p : ℂ) ^ (-s) ≠ 0 := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_log_do_primo_e_real` (proof elided · prova elidida)

> O logaritmo do primo é real: `log p = Real.log p`.

```lean
theorem o_log_do_primo_e_real {p : ℕ} (hp : 2 ≤ p) :
    Complex.log ((p : ℕ) : ℂ) = ((Real.log (p : ℝ) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_log_do_primo_nao_e_zero` (proof elided · prova elidida)

> O logaritmo do primo não é zero.

```lean
theorem o_log_do_primo_nao_e_zero {p : ℕ} (hp : 2 ≤ p) :
    Complex.log ((p : ℕ) : ℂ) ≠ 0 := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_frequencia_do_primo` (proof elided · prova elidida)

> ★★★ A FREQUÊNCIA DO PRIMO: em `s = 2πik/log p`, `p^{−s} = 1`, e o fator de `p` explode ali —
>     o primo entra como FREQUÊNCIA `2π/log p` (e `log p` é real, `o_log_do_primo_e_real`), não como
>     polo em `s = p`.

```lean
theorem a_frequencia_do_primo {p : ℕ} (hp : 2 ≤ p) (k : ℤ) :
    (p : ℂ) ^ (-((2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ)) * Complex.I)) = 1 := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_transicao_de_bost_connes` (proof elided · prova elidida)

> ★★★ A SÉRIE DE BOST–CONNES: `Σ n^{−β}` converge ⇔ `β > 1`. É a função de partição do sistema de
>     Bost–Connes [KNOWN], cuja transição de fase está em `β = 1`; o sistema não está formalizado
>     aqui.

```lean
theorem a_transicao_de_bost_connes (β : ℝ) :
    Summable (fun k : ℕ => (((k : ℝ)) ^ β)⁻¹) ↔ 1 < β := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_produto_de_euler_nao_e_o_espectro` (proof elided · prova elidida)

> ★★★★ O FATOR DE EULER DE UM PRIMO (leitura [ONTO]: o produto de Euler não é o espectro do
>     modular; só fatores de um primo são tratados aqui, e nada os compara com `spec Δ`).
>     (i) o módulo de `p^{−s}` não depende da parte imaginária;
>     (ii) o fator de Euler do primo `p` não explode em nenhuma reta `Re s > 0`;
>     (iii) em `s = 2πik/log p`, `p^{−s} = 1`: o fator explode nesses pontos da reta `Re s = 0`, e o
>     primo entra como frequência `2π/log p`, não como polo em `s = p`.

```lean
theorem o_produto_de_euler_nao_e_o_espectro {p : ℕ} (hp : 2 ≤ p) :
    (∀ s : ℂ, ‖(p : ℂ) ^ (-s)‖ = (p : ℝ) ^ (-s.re)) ∧
    (∀ s : ℂ, 0 < s.re → 1 - (p : ℂ) ^ (-s) ≠ 0) ∧
    (∀ k : ℤ,
      (p : ℂ) ^ (-((2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ)) * Complex.I)) = 1) ∧
    Complex.log ((p : ℕ) : ℂ) = ((Real.log (p : ℝ) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AFitaEARessonancia.os_primos_sao_as_frequencias_kms` (proof elided · prova elidida)

> ★★★★ OS PRIMOS SÃO AS FREQUÊNCIAS KMS (leitura [ONTO]; nenhum primo é ligado a um estado KMS
>     no enunciado, que junta quatro fatos):
>     (i) cada primo `p` dá a frequência `2πk/log p`, onde `p^{−s} = 1`;
>     (ii) a série `Σ n^{−β}` converge ⇔ `β > 1` (a transição de Bost–Connes [KNOWN] está em `β = 1`);
>     (iii) nos dois geradores do Nome a condição KMS só vale em `β = log 2`
>     (`OTipoIIIDeCuntz.kms_so_em_log_dois`);
>     (iv) a escada de razão `1/2` (lida como a do primo 2) é exatamente o espectro dos monômios do
>     Nome.

```lean
theorem os_primos_sao_as_frequencias_kms :
    (∀ (p : ℕ), 2 ≤ p → ∀ k : ℤ,
      (p : ℂ) ^ (-((2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ)) * Complex.I)) = 1) ∧
    (∀ β : ℝ, Summable (fun k : ℕ => (((k : ℝ)) ^ β)⁻¹) ↔ 1 < β) ∧
    (∀ (A : Type) [Ring A] [Algebra ℂ A] (F : TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz A)
        (ω : A →ₗ[ℂ] ℂ) (β : ℝ), ω 1 = 1 →
        (∀ b, ω (F.Sa b * ((Real.exp (-β) : ℂ) • F.S b)) = ω (F.S b * F.Sa b)) →
        β = Real.log 2) ∧
    escada (1 / 2) = Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
      ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) := …
```

**def** `TGLExt.AFitaEARessonancia.desloca`

> O deslocamento na fita: `(S f)(m) = f(m+1)` (à esquerda, em `ℕ → ℂ`; não é cíclico).

```lean
def desloca (f : ℕ → ℂ) : ℕ → ℂ := fun m => f (m + 1)
```

**def** `TGLExt.AFitaEARessonancia.carater`

> O caráter de frequência `z`: `χ_z(m) = zᵐ`.

```lean
def carater (z : ℂ) : ℕ → ℂ := fun m => z ^ m
```

**theorem** `TGLExt.AFitaEARessonancia.o_carater_e_autovetor` (proof elided · prova elidida)

> ★★ O CARÁTER É AUTOVETOR DO DESLOCAMENTO: uma aplicação dá a frequência.

```lean
theorem o_carater_e_autovetor (z : ℂ) : desloca (carater z) = z • carater z := …
```

**theorem** `TGLExt.AFitaEARessonancia.o_laco_volta_so_em_r_passos` (proof elided · prova elidida)

> ★★★ O LAÇO VOLTA SÓ EM `r` PASSOS: com `z = e^{2πi/r}`, `z^r = 1` e `z^k ≠ 1` para
>     `0 < k < r`. A ordem `r` é dada na definição de `z`; nenhum custo é tipado aqui.

```lean
theorem o_laco_volta_so_em_r_passos {r : ℕ} (hr : 0 < r) :
    (Complex.exp (2 * Real.pi * Complex.I / r)) ^ r = 1 ∧
    ∀ k : ℕ, 0 < k → k < r → (Complex.exp (2 * Real.pi * Complex.I / r)) ^ k ≠ 1 := …
```

**theorem** `TGLExt.AFitaEARessonancia.a_fita_e_a_travessia_a_ressonancia_e_o_espectro` (proof elided · prova elidida)

> ★★★★ A FITA É A TRAVESSIA; A RESSONÂNCIA É O ESPECTRO.
>     (i) numa linha espectral do modular a fita de `k` passos é `λᵏ·y`, e um passo já dá a linha:
>     percorrer a fita e ler a linha dão o MESMO Nome, e a travessia não acrescenta nada;
>     (ii) no peso `ρ = diag d` as linhas são `d i / d j`, e na linha `λ` o estado de Gibbs satisfaz
>     `ω(y·x) = λ·ω(x·y)` — a condição KMS, a mesma do estado de Cuntz com `λ = 2^{−k}`;
>     (iii) a fita lida em todo `t` dá a frequência, mas a fita AMOSTRADA não: `ω` e `ω + 2π/t₀`
>     dão a mesma fita em todos os passos (parede da amostragem);
>     (iv) a luz é o caso degenerado: escada `{λᵏ} = {1}` ⇔ `λ = 1`, e aí o modular é a identidade e
>     a fita é constante — nada a percorrer, nada a sintonizar;
>     (v) toda sintonização que deixa duas das `2^m` linhas sem olhar erra em uma delas (cota de
>     consulta; leitura [ONTO]: a dureza migra e não some).

```lean
theorem a_fita_e_a_travessia_a_ressonancia_e_o_espectro :
    (∀ (n : Type) [Fintype n] [DecidableEq n] (ρ : Matrix n n ℂ) (lam : ℂ) (y : Matrix n n ℂ),
        Linha ρ lam y →
        (∀ k : ℕ, travessia ρ k y = lam ^ k • y) ∧
        (∀ mu : ℂ, travessia ρ 1 y = mu • y → mu = lam)) ∧
    (∀ (n : Type) [Fintype n] [DecidableEq n] (d : n → ℂ), (∀ i, d i ≠ 0) → ∀ i j : n,
        TGLExt.Delta (diagonal d) (single i j 1) = (d i / d j) • single i j 1) ∧
    (∀ (n : Type) [Fintype n] [DecidableEq n] (ρ : Matrix n n ℂ), ρ.PosDef →
        ∀ (lam : ℂ) (y : Matrix n n ℂ), TGLExt.Delta ρ y = lam • y → ∀ x : Matrix n n ℂ,
        TGLExt.gibbs ρ (y * x) = lam * TGLExt.gibbs ρ (x * y)) ∧
    (∀ w w' : ℝ, (∀ t : ℝ, fase w t = fase w' t) → w = w') ∧
    (∀ (t0 : ℝ), t0 ≠ 0 → ∀ w : ℝ, ∃ w' : ℝ, w' ≠ w ∧
        ∀ k : ℕ, fase w' (k * t0) = fase w (k * t0)) ∧
    (∀ lam : ℝ, escada lam = {1} ↔ lam = 1) ∧
    (∀ (c : ℂ), c ≠ 0 → ∀ (y : Matrix Bool Bool ℂ) (k : ℕ),
        travessia (c • (1 : Matrix Bool Bool ℂ)) k y = y) ∧
    (∀ (m : ℕ) (S : Finset (Fin m → Bool)), S.card + 2 ≤ 2 ^ m →
      ∀ g : ((Fin m → Bool) → Bool) → (Fin m → Bool),
        (∀ f f' : (Fin m → Bool) → Bool, (∀ x ∈ S, f x = f' x) → g f = g f') →
        ∃ i : Fin m → Bool, g (fun x => decide (x = i)) ≠ i) := …
```

### `TGLExt.AFronteiraEODominio` · v421 · 43 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFronteiraEODominio.lean)

> # O resolvente `(1 + Δ_ψ)⁻¹`: limitado, definido no espaço todo, com imagem igual ao domínio
>
> Sobre `OTomitaDeCadaEstado`. O operador modular `Δ_ψ = S_ψ* S̄_ψ`, dado pelo gráfico
> `grafoModular`, é em geral não limitado e só age no seu domínio `D(Δ_ψ)`. O resolvente
> `R_ψ = (1 + Δ_ψ)⁻¹` é construído pelo argumento de von Neumann para `T*T̄` (aqui `T = S_ψ`,
> antilinear): é um operador limitado, definido no espaço todo, com imagem igual a `D(Δ_ψ)`.
>
> Leitura [ONTO]: a fronteira é o espaço do domínio. Tudo o que entra é levado à fronteira, e a
> fronteira é exatamente o que o resolvente alcança. O domínio é a jurisdição de `Δ_ψ`; fora dela
> ele não age. O resolvente é a contenção (`‖R‖ ≤ 1`) que dá ao poder ilimitado de `Δ_ψ` uma
> jurisdição sobre o espaço todo.
>
> ## O que se prova (para qualquer álgebra de von Neumann `A ⊆ B(E)`; `ξ` qualquer onde não se diz)
>
> 1. ★★★★ `existe_resolvente` (von Neumann): para todo `v` há `a` no domínio com `(1 + Δ)a = v`.
>    A prova é a projeção ortogonal REAL do par `(v, 0)` sobre o fecho do gráfico de `S_ψ` em
>    `E ⊕ E` (`S_ψ` é antilinear, o gráfico é só um subespaço real).
> 2. ★★★ `unicidade`: a solução é única (positividade de `Δ`).
> 3. ★★★★ `resolvente A ξ : E →L[ℂ] E`: o resolvente como operador limitado, com
>    `o_resolvente_e_contracao` (`‖R‖ ≤ 1`), `o_resolvente_e_autoadjunto`,
>    `o_resolvente_e_positivo` (`‖Rv‖² ≤ re⟨v, Rv⟩`), e `o_resolvente_e_o_resolvente_em_menos_um`
>    (`−1 ∉ Sp(Δ_ψ)`).
> 4. ★★★★ `a_fronteira_e_o_espaco_do_dominio`: `range R_ψ = D(Δ_ψ)`; e ★★★ `o_vacuo_pela_metade`:
>    `R_ψ ξ = ½ ξ`.
> 5. ★★★ Com `ξ` separador: `Δ_ψ` não tem núcleo (`o_modular_nao_tem_nucleo`) e `1 − R_ψ` é
>    injetivo. Com `ξ` cíclico e separador: `R_ψ` é injetivo.
> 6. ★★★★ `o_espectro_pelo_resolvente`: `z ∈ Sp(Δ_ψ) ⟺ z ≠ −1 ∧ (1 + z)⁻¹ ∈ σ(R_ψ)`. O espectro
>    de `Δ_ψ` se lê no espectro (`spectrum ℂ`, da Mathlib) de um operador LIMITADO.
> 7. ★★★★ `o_invariante_pelos_resolventes`: `z` está no invariante de Connes `S(A) = ⋂_ψ Sp(Δ_ψ)`
>    se e só se, para todo `ξ` cíclico e separador, `z ≠ −1` e `(1 + z)⁻¹ ∈ σ(R_ψ)`.

**def** `TGLExt.AFronteiraEODominio.dominio`

> ★ O DOMÍNIO de `Δ_ψ`: os `η` que têm imagem pelo operador modular. Leitura [ONTO]: é a fronteira.

```lean
def dominio (ξ : E) : Set E := {η | ∃ ζ : E, (η, ζ) ∈ grafoModular A ξ}
```

**theorem** `TGLExt.AFronteiraEODominio.fecho_add` (proof elided · prova elidida)

```lean
theorem fecho_add {ξ : E} {p q : E × E} (hp : p ∈ closure (grafoS A ξ))
    (hq : q ∈ closure (grafoS A ξ)) : p + q ∈ closure (grafoS A ξ) := …
```

**theorem** `TGLExt.AFronteiraEODominio.fecho_smul` (proof elided · prova elidida)

> O fecho do gráfico de `S` é estável pela ação torcida `(a, b) ↦ (c a, c̄ b)`.

```lean
theorem fecho_smul {ξ : E} {p : E × E} (hp : p ∈ closure (grafoS A ξ)) (c : ℂ) :
    (c • p.1, starRingEnd ℂ c • p.2) ∈ closure (grafoS A ξ) := …
```

**theorem** `TGLExt.AFronteiraEODominio.fecho_troca` (proof elided · prova elidida)

> O fecho do gráfico de `S` é estável pela troca (`S̄² = 1`).

```lean
theorem fecho_troca {ξ : E} {p : E × E} (hp : p ∈ closure (grafoS A ξ)) :
    (p.2, p.1) ∈ closure (grafoS A ξ) := …
```

**theorem** `TGLExt.AFronteiraEODominio.adj_add` (proof elided · prova elidida)

```lean
theorem adj_add {ξ : E} {p q : E × E} (hp : p ∈ grafoAdj A ξ) (hq : q ∈ grafoAdj A ξ) :
    p + q ∈ grafoAdj A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.adj_smul` (proof elided · prova elidida)

```lean
theorem adj_smul {ξ : E} {p : E × E} (hp : p ∈ grafoAdj A ξ) (c : ℂ) :
    (starRingEnd ℂ c • p.1, c • p.2) ∈ grafoAdj A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.modular_add` (proof elided · prova elidida)

```lean
theorem modular_add {ξ : E} {p q : E × E} (hp : p ∈ grafoModular A ξ)
    (hq : q ∈ grafoModular A ξ) : p + q ∈ grafoModular A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.modular_smul` (proof elided · prova elidida)

```lean
theorem modular_smul {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) (c : ℂ) :
    c • p ∈ grafoModular A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.modular_neg` (proof elided · prova elidida)

```lean
theorem modular_neg {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) :
    -p ∈ grafoModular A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.modular_sub` (proof elided · prova elidida)

```lean
theorem modular_sub {ξ : E} {p q : E × E} (hp : p ∈ grafoModular A ξ)
    (hq : q ∈ grafoModular A ξ) : p - q ∈ grafoModular A ξ := …
```

**def** `TGLExt.AFronteiraEODominio.grafoReal`

> O fecho do gráfico de `S` como subespaço REAL de `E ⊕ E` (norma L²).

```lean
noncomputable def grafoReal (ξ : E) :
    letI : InnerProductSpace ℝ E := InnerProductSpace.complexToReal
    Submodule ℝ (WithLp 2 (E × E)) :=
  letI : InnerProductSpace ℝ E := InnerProductSpace.complexToReal
  { carrier := {p | WithLp.ofLp p ∈ closure (grafoS A ξ)}
    add_mem' := fun {p q} hp hq => by
      show WithLp.ofLp p + WithLp.ofLp q ∈ closure (grafoS A ξ)
      exact fecho_add A hp hq
    zero_mem' := by
      show ((0 : E), (0 : E)) ∈ closure (grafoS A ξ)
      apply subset_closure
      exact ⟨0, zero_mem A, by simp⟩
    smul_mem' := fun r {p} hp => by
      show ((r : ℂ) • (WithLp.ofLp p).1, (r : ℂ) • (WithLp.ofLp p).2) ∈ closure (grafoS A ξ)
      have h := fecho_smul A hp (r : ℂ)
      rwa [Complex.conj_ofReal] at h }
```

**theorem** `TGLExt.AFronteiraEODominio.existe_resolvente` (proof elided · prova elidida)

> ★★★★ EXISTÊNCIA (von Neumann): para todo `v` há `a` e `θ = S̄a` com `S*θ = v − a`,
>     isto é, `(1 + Δ_ψ) a = v`.

```lean
theorem existe_resolvente (ξ v : E) :
    ∃ a θ : E, (a, θ) ∈ closure (grafoS A ξ) ∧ (θ, v - a) ∈ grafoAdj A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.nucleo_trivial` (proof elided · prova elidida)

> ★★★ UNICIDADE: `(1 + Δ) a = 0` só para `a = 0` (positividade), sem hipótese sobre `ξ`.

```lean
theorem nucleo_trivial {ξ a : E} (h : (a, -a) ∈ grafoModular A ξ) : a = 0 := …
```

**theorem** `TGLExt.AFronteiraEODominio.unicidade` (proof elided · prova elidida)

```lean
theorem unicidade {ξ v a b : E} (ha : (a, v - a) ∈ grafoModular A ξ)
    (hb : (b, v - b) ∈ grafoModular A ξ) : a = b := …
```

**def** `TGLExt.AFronteiraEODominio.resolventeFn`

> A solução de `(1 + Δ) a = v`.

```lean
noncomputable def resolventeFn (ξ v : E) : E := Classical.choose (existe_resolvente A ξ v)
```

**theorem** `TGLExt.AFronteiraEODominio.resolventeFn_spec` (proof elided · prova elidida)

```lean
theorem resolventeFn_spec (ξ v : E) : (resolventeFn A ξ v, v - resolventeFn A ξ v) ∈ grafoModular A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.resolventeFn_eq` (proof elided · prova elidida)

```lean
theorem resolventeFn_eq {ξ v a : E} (h : (a, v - a) ∈ grafoModular A ξ) :
    resolventeFn A ξ v = a := …
```

**theorem** `TGLExt.AFronteiraEODominio.cota_quadratica` (proof elided · prova elidida)

> A cota: `‖a‖² ≤ re⟨v, a⟩` para `(1 + Δ) a = v`.

```lean
theorem cota_quadratica {ξ v a : E} (h : (a, v - a) ∈ grafoModular A ξ) :
    ‖a‖ ^ 2 ≤ Complex.re ⟪v, a⟫_ℂ := …
```

**theorem** `TGLExt.AFronteiraEODominio.cota_norma` (proof elided · prova elidida)

```lean
theorem cota_norma {ξ v a : E} (h : (a, v - a) ∈ grafoModular A ξ) : ‖a‖ ≤ ‖v‖ := …
```

**def** `TGLExt.AFronteiraEODominio.resolventeLin`

> O resolvente como aplicação linear.

```lean
noncomputable def resolventeLin (ξ : E) : E →ₗ[ℂ] E where
  toFun := resolventeFn A ξ
  map_add' v w := by
    apply resolventeFn_eq
    have h := modular_add A (resolventeFn_spec A ξ v) (resolventeFn_spec A ξ w)
    have e : (resolventeFn A ξ v, v - resolventeFn A ξ v) +
        (resolventeFn A ξ w, w - resolventeFn A ξ w) =
        (resolventeFn A ξ v + resolventeFn A ξ w,
          v + w - (resolventeFn A ξ v + resolventeFn A ξ w)) := by
      ext <;> simp; abel
    rwa [e] at h
  map_smul' c v := by
    apply resolventeFn_eq
    have h := modular_smul A (resolventeFn_spec A ξ v) c
    have e : c • (resolventeFn A ξ v, v - resolventeFn A ξ v) =
        (c • resolventeFn A ξ v, c • v - c • resolventeFn A ξ v) := by
      ext <;> simp [smul_sub]
    rwa [e] at h
```

**def** `TGLExt.AFronteiraEODominio.resolvente`

> ★★★★ O RESOLVENTE `R_ψ = (1 + Δ_ψ)⁻¹`, limitado, definido no espaço todo.

```lean
noncomputable def resolvente (ξ : E) : E →L[ℂ] E :=
  (resolventeLin A ξ).mkContinuous 1 (fun v => by
    rw [one_mul]
    exact cota_norma A (resolventeFn_spec A ξ v))
```

**theorem** `TGLExt.AFronteiraEODominio.resolvente_apply` (proof elided · prova elidida)

```lean
theorem resolvente_apply (ξ v : E) : resolvente A ξ v = resolventeFn A ξ v := …
```

**theorem** `TGLExt.AFronteiraEODominio.resolvente_no_grafo` (proof elided · prova elidida)

> ★★★ `(R v, v − R v)` está no gráfico: `(1 + Δ) R v = v`.

```lean
theorem resolvente_no_grafo (ξ v : E) :
    (resolvente A ξ v, v - resolvente A ξ v) ∈ grafoModular A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.resolvente_do_grafo` (proof elided · prova elidida)

> ★★★ `R (1 + Δ) = 1` no domínio.

```lean
theorem resolvente_do_grafo {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) :
    resolvente A ξ (p.1 + p.2) = p.1 := …
```

**theorem** `TGLExt.AFronteiraEODominio.a_fronteira_e_o_espaco_do_dominio` (proof elided · prova elidida)

> ★★★★ A imagem do resolvente é exatamente o domínio de `Δ_ψ`: `range R_ψ = D(Δ_ψ)`.
>     Leitura [ONTO]: a fronteira é o espaço do domínio; tudo o que entra é levado à fronteira; a
>     fronteira é o que o resolvente alcança.

```lean
theorem a_fronteira_e_o_espaco_do_dominio (ξ : E) :
    Set.range (resolvente A ξ) = dominio A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_resolvente_e_contracao` (proof elided · prova elidida)

> ★★★ O resolvente é uma CONTRAÇÃO: `‖R_ψ‖ ≤ 1`.

```lean
theorem o_resolvente_e_contracao (ξ : E) : ‖resolvente A ξ‖ ≤ 1 := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_resolvente_e_positivo` (proof elided · prova elidida)

> ★★★ POSITIVIDADE: `‖R v‖² ≤ re⟨v, R v⟩`.

```lean
theorem o_resolvente_e_positivo (ξ v : E) :
    ‖resolvente A ξ v‖ ^ 2 ≤ Complex.re ⟪v, resolvente A ξ v⟫_ℂ := …
```

**theorem** `TGLExt.AFronteiraEODominio.simetria` (proof elided · prova elidida)

> ★★★★ O resolvente é AUTO-ADJUNTO: `⟨R v, w⟩ = ⟨v, R w⟩`.

```lean
theorem simetria (ξ v w : E) :
    ⟪resolvente A ξ v, w⟫_ℂ = ⟪v, resolvente A ξ w⟫_ℂ := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_resolvente_e_autoadjunto` (proof elided · prova elidida)

```lean
theorem o_resolvente_e_autoadjunto (ξ : E) : IsSelfAdjoint (resolvente A ξ) := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_resolvente_e_o_resolvente_em_menos_um` (proof elided · prova elidida)

> ★★★ `R` é o resolvente de `Δ` no ponto `−1`: `−1 ∉ Sp(Δ_ψ)`.

```lean
theorem o_resolvente_e_o_resolvente_em_menos_um (ξ : E) : Resolvente A ξ (-1) := …
```

**theorem** `TGLExt.AFronteiraEODominio.menos_um_fora_do_espectro` (proof elided · prova elidida)

```lean
theorem menos_um_fora_do_espectro (ξ : E) : (-1 : ℂ) ∉ espectroDe A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_resolvente_e_injetivo` (proof elided · prova elidida)

> ★★★ `R_ψ` é injetivo.

```lean
theorem o_resolvente_e_injetivo {ξ : E} (hc : Ciclico A ξ) (hs : Separador A ξ) {v : E}
    (h : resolvente A ξ v = 0) : v = 0 := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_modular_nao_tem_nucleo` (proof elided · prova elidida)

> ★★★★ `Δ_ψ` NÃO TEM NÚCLEO: `Δ a = 0 ⇒ a = 0` (`S̄a = 0` e `S̄² = 1`).

```lean
theorem o_modular_nao_tem_nucleo {ξ a : E} (hs : Separador A ξ)
    (h : (a, (0 : E)) ∈ grafoModular A ξ) : a = 0 := …
```

**theorem** `TGLExt.AFronteiraEODominio.um_menos_o_resolvente_e_injetivo` (proof elided · prova elidida)

> ★★★ `1 − R_ψ` é injetivo: `R v = v ⇒ v = 0`.

```lean
theorem um_menos_o_resolvente_e_injetivo {ξ : E} (hs : Separador A ξ) {v : E}
    (h : resolvente A ξ v = v) : v = 0 := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_vacuo_pela_metade` (proof elided · prova elidida)

> ★★★ O VÁCUO É LIDO PELA METADE: `R_ψ ξ = ½ ξ` (porque `Δ_ψ ξ = ξ`).

```lean
theorem o_vacuo_pela_metade (ξ : E) : resolvente A ξ ξ = (1 / 2 : ℂ) • ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.identidade_esq` (proof elided · prova elidida)

> As duas identidades do resolvente (para um resolvente `Rz` de `Δ` em `z`).

```lean
theorem identidade_esq {ξ : E} {z : ℂ} {Rz : E →L[ℂ] E}
    (h1 : ∀ v, (Rz v, z • Rz v + v) ∈ grafoModular A ξ) (v : E) :
    (1 + z) • resolvente A ξ (Rz v) = Rz v - resolvente A ξ v := …
```

**theorem** `TGLExt.AFronteiraEODominio.identidade_dir` (proof elided · prova elidida)

```lean
theorem identidade_dir {ξ : E} {z : ℂ} {Rz : E →L[ℂ] E}
    (h2 : ∀ p ∈ grafoModular A ξ, Rz (p.2 - z • p.1) = p.1) (v : E) :
    (1 + z) • Rz (resolvente A ξ v) = Rz v - resolvente A ξ v := …
```

**theorem** `TGLExt.AFronteiraEODominio.unidade_pelo_ponto` (proof elided · prova elidida)

> Invertibilidade pelo ponto: um inverso pontual dos dois lados dá uma unidade.

```lean
theorem unidade_pelo_ponto {X C : E →L[ℂ] E} (h1 : ∀ v, X (C v) = v) (h2 : ∀ v, C (X v) = v) :
    IsUnit X := …
```

**theorem** `TGLExt.AFronteiraEODominio.algebraMap_apply'` (proof elided · prova elidida)

```lean
theorem algebraMap_apply' (μ : ℂ) (v : E) : (algebraMap ℂ (E →L[ℂ] E) μ) v = μ • v := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_espectro_pelo_resolvente` (proof elided · prova elidida)

> ★★★★ O ESPECTRO PELO RESOLVENTE: `z ∈ Sp(Δ_ψ) ⟺ z ≠ −1 ∧ (1 + z)⁻¹ ∈ σ(R_ψ)`.

```lean
theorem o_espectro_pelo_resolvente (ξ : E) (z : ℂ) :
    z ∈ espectroDe A ξ ↔ z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente A ξ) := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_invariante_pelos_resolventes` (proof elided · prova elidida)

> ★★★★ O INVARIANTE DE CONNES PELOS RESOLVENTES: `S(A) = ⋂_ψ Sp(Δ_ψ)` é a interseção, sobre os
>     estados fiéis, dos espectros LIMITADOS dos resolventes `(1 + Δ_ψ)⁻¹`, lidos por
>     `z ↦ (1 + z)⁻¹`.

```lean
theorem o_invariante_pelos_resolventes :
    invarianteS A = {z | ∀ ξ : E, Ciclico A ξ → Separador A ξ →
      z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente A ξ)} := …
```

**theorem** `TGLExt.AFronteiraEODominio.o_espectro_do_resolvente` (proof elided · prova elidida)

> ★★★ Os pontos não nulos de `σ(R_ψ)` são os `(1 + z)⁻¹` com `z ∈ Sp(Δ_ψ)`.

```lean
theorem o_espectro_do_resolvente (ξ : E) {μ : ℂ} (hμ : μ ≠ 0) :
    μ ∈ spectrum ℂ (resolvente A ξ) ↔ μ⁻¹ - 1 ∈ espectroDe A ξ := …
```

**theorem** `TGLExt.AFronteiraEODominio.a_fronteira_e_o_dominio` (proof elided · prova elidida)

> ★★★★ O resolvente e o domínio, reunidos. Para toda álgebra de von Neumann `A` e todo vetor
>     `ξ` (`ψ = ⟨ξ, ·ξ⟩`), `R_ψ = (1 + Δ_ψ)⁻¹` é um operador limitado do espaço todo, contração,
>     auto-adjunto e positivo, com imagem igual ao domínio de `Δ_ψ`; `R_ψ ξ = ½ ξ`;
>     `−1 ∉ Sp(Δ_ψ)`; e `z ∈ Sp(Δ_ψ) ⟺ z ≠ −1 ∧ (1 + z)⁻¹ ∈ σ(R_ψ)`. Com `ξ` cíclico e
>     separador, `R_ψ` e `1 − R_ψ` são injetivos.

```lean
theorem a_fronteira_e_o_dominio (ξ : E) :
    Set.range (resolvente A ξ) = dominio A ξ ∧
    ‖resolvente A ξ‖ ≤ 1 ∧
    IsSelfAdjoint (resolvente A ξ) ∧
    (∀ v, ‖resolvente A ξ v‖ ^ 2 ≤ Complex.re ⟪v, resolvente A ξ v⟫_ℂ) ∧
    resolvente A ξ ξ = (1 / 2 : ℂ) • ξ ∧
    (-1 : ℂ) ∉ espectroDe A ξ ∧
    (∀ z, z ∈ espectroDe A ξ ↔ z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente A ξ)) ∧
    (Ciclico A ξ → Separador A ξ →
      (∀ v, resolvente A ξ v = 0 → v = 0) ∧ (∀ v, resolvente A ξ v = v → v = 0)) := …
```

### `TGLExt.AHelicidadeEOCoerenteDaLuz` · v421 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AHelicidadeEOCoerenteDaLuz.lean)

> # A helicidade da luz no certificado de Fock, e o certificado de Maxwell a partir de uma partícula
>
> Sobre `TGLExt.OH2PorTermoDaLuz`, a representação de Wigner `helicityUnitary` do grupo de Lorentz
> gerado (módulo `F1Fecho394.ScreenHelicityRepresentationR3`) e os operadores de Weyl do Fock
> (`F1Fecho.FieldWeyl.W`, `vacuum_two_weyl`).
>
> ## 1. A helicidade
>
> No contrato, a helicidade é um rótulo: `ContratoH2v32.photon_helicity : W.helicity = 1 ∨
> W.helicity = -1`, e a rede do certificado de Fock tem rótulo 1 (`o_rotulo_da_luz_da_v406`). No
> espaço de uma partícula `H1 = L²(órbita sem massa, ℂ²)` do certificado, `helicityUnitary` coincide
> com o boost `B0` nos boosts da cunha, entrelaça as translações `U1` e é fortemente contínua
> (`a_representacao_estende_o_certificado`), e age em diagonal na base circular:
> * `a_helicidade_da_luz_e_mais_menos_um`: para toda transformação própria `L` do grupo gerado, a
>   componente + gira pelo caractere de helicidade χ₊₁ = (a + b i)¹ do giro de Wigner (a, b) da tela,
>   e a componente − por χ₋₁ = (a + b i)⁻¹, em quase todo ponto da órbita;
> * `o_rotulo_e_o_expoente`: o expoente da componente + é o rótulo do certificado;
> * `o_expoente_da_helicidade_e_unico`: se χ_h = χ₁ em todo giro, h = 1; em
>   `os_controles_da_helicidade`, o rótulo 0 dá o caractere trivial e, no quarto de volta, o rótulo 1
>   dá i e o rótulo 2 dá −1;
> * `a_conjugacao_troca_as_helicidades`: a conjugação `Theta` da tela comuta com a ação própria, e o
>   conjugado de χ₊₁ é χ₋₁.
> [KNOWN: Wigner, 1939: a helicidade é o caractere do giro do pequeno grupo.] Os enunciados são sobre
> o espaço de uma partícula; a rede das regiões compactas não entra.
>
> ## 2. Os coerentes e o certificado de Maxwell
>
> Os estados coerentes `W(g)Ω` do Fock:
> * `o_coerente_e_unitario` (‖W(g)Ω‖ = 1), `os_coerentes_separam` (W(g)Ω = W(h)Ω ⟹ g = h),
>   `o_coerente_e_covariante` (Γ(u)W(g)Ω = W(ug)Ω), `o_coerente_sente_o_unitario`
>   (⟪W(g)Ω, Γ(u)W(g)Ω⟫ = exp(−‖g‖² + ⟪g, ug⟫));
> * `a_energia_modular_do_coerente_e_a_de_uma_particula`: se t ↦ ⟪g, B0(−2πt) g⟫ tem derivada d em
>   t = 0, então W(g)Ω tem energia modular k (`HasModularEnergy`, com Δ^{it} = Γ(B0(−2πt))) se e só
>   se d = −i·k;
> * `o_maxwell_de_uma_particula_da_o_certificado`: toda `MaxwellDeUmaParticula` dá um
>   `MaxwellCertificate physicalFockCertificate` cujo domínio são os coerentes W(g)Ω, g ∈ S, com o
>   tensor T(g) neles (`o_tensor_no_coerente_e_o_de_uma_particula`); daí
>   `o_H3_por_termo_pede_so_maxwell_de_uma_particula`.
> `MaxwellDeUmaParticula` reúne: uma classe S ⊆ H1 com 0, invariante por translações e boosts; um
> tensor T(g), nulo em g = 0 e, em S, simétrico, conservado contra funções de teste e covariante por
> translações e boosts; o elo da carga em uma partícula (para g em S regular, a derivada em t = 0 de
> ⟪g, B0(−2πt) g⟫ é −i·2π vezes a carga nula de T(g)); e um g regular de carga não nula. Um habitante
> dela segue [OPEN]: pede o tensor de Maxwell da solução clássica de g e a identidade da carga nula
> para ela [KNOWN: Casini, Teste e Torroba …

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_rotulo_da_luz_da_v406` (proof elided · prova elidida)

> o rótulo de helicidade do certificado de Fock do kernel.

```lean
theorem o_rotulo_da_luz_da_v406 : (lightNet physicalFockCertificate).helicity = 1 := …
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.giroA`

> o primeiro coeficiente do giro de Wigner da tela no ponto p (a parte real da fase).

```lean
def giroA (L : generatedLorentz) (p : MomentumCoordinates) : ℝ :=
  screenCoefficient (lorentzLinear L.val) (inverseRapidityChart 0 (shellAction (L⁻¹).val p))
    (inverseRapidityChart 0 p) 0 0
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.giroB`

> o segundo coeficiente do giro de Wigner da tela no ponto p (a parte imaginária da fase).

```lean
def giroB (L : generatedLorentz) (p : MomentumCoordinates) : ℝ :=
  screenCoefficient (lorentzLinear L.val) (inverseRapidityChart 0 (shellAction (L⁻¹).val p))
    (inverseRapidityChart 0 p) 0 1
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.a_fase_e_o_giro` (proof elided · prova elidida)

> a fase de transporte do kernel é a fase do fóton do giro de Wigner.

```lean
theorem a_fase_e_o_giro (L : generatedLorentz) (p : MomentumCoordinates) :
    transportPhase L p = photonPhase (giroA L p) (giroB L p) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.a_helicidade_da_luz_e_mais_menos_um` (proof elided · prova elidida)

> ★★★★ **A HELICIDADE DA LUZ É ±1**: no `H1` do certificado, para toda transformação de Lorentz
>     própria `L` do grupo gerado, em quase todo ponto da órbita a componente + gira pelo caractere
>     χ₊₁ do giro de Wigner da tela e a componente − por χ₋₁.

```lean
theorem a_helicidade_da_luz_e_mais_menos_um (L : generatedLorentz) (hd : L.val.val.det = 1) (f : H1) :
    helicityUnitary L f =ᵐ[orbitalMeasure 0] fun p =>
      matrixFiberOperator (Matrix.diagonal ![helicityChar 1 (giroA L p) (giroB L p),
        helicityChar (-1) (giroA L p) (giroB L p)]) (f (shellAction (L⁻¹).val p)) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_rotulo_e_o_expoente` (proof elided · prova elidida)

> ★★★★ **O RÓTULO É O EXPOENTE**: a componente + gira pelo caractere cujo expoente é o rótulo do certificado, e a
>     componente − pelo do rótulo oposto.

```lean
theorem o_rotulo_e_o_expoente (L : generatedLorentz) (hd : L.val.val.det = 1) (f : H1) :
    helicityUnitary L f =ᵐ[orbitalMeasure 0] fun p =>
      matrixFiberOperator (Matrix.diagonal
        ![helicityChar (lightNet physicalFockCertificate).helicity (giroA L p) (giroB L p),
          helicityChar (-(lightNet physicalFockCertificate).helicity) (giroA L p) (giroB L p)])
        (f (shellAction (L⁻¹).val p)) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_expoente_da_helicidade_e_unico` (proof elided · prova elidida)

> ★★★ **O EXPOENTE É ÚNICO**: se o caractere de helicidade h coincide com o de helicidade 1 em todo giro, h = 1.

```lean
theorem o_expoente_da_helicidade_e_unico (h : ℤ)
    (hh : ∀ a b : ℝ, a * a + b * b = 1 → helicityChar h a b = helicityChar 1 a b) : h = 1 := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.os_controles_da_helicidade` (proof elided · prova elidida)

> ★★ os controles: o rótulo 0 tem caractere trivial; no quarto de volta, o rótulo 1 dá i e o
>     rótulo 2 dá −1.

```lean
theorem os_controles_da_helicidade :
    (∀ a b : ℝ, helicityChar 0 a b = 1) ∧ helicityChar 1 0 1 = Complex.I ∧ helicityChar 2 0 1 = -1 := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.a_representacao_estende_o_certificado` (proof elided · prova elidida)

> ★★★ a representação de Wigner ESTENDE o certificado: no boost da cunha é o boost B0 do certificado, entrelaça as
>     translações U1 do certificado e é fortemente contínua.

```lean
theorem a_representacao_estende_o_certificado :
    (∀ (s : ℝ) (f : H1), helicityUnitary (generatedBoost s) f = B0 s f) ∧
    (∀ (L : generatedLorentz) (a : Fin 4 → ℝ) (f : H1),
      helicityUnitary L (U1 a f) = U1 (L.val.val.mulVec a) (helicityUnitary L f)) ∧
    (∀ f : H1, Continuous (fun L : generatedLorentz => helicityUnitary L f)) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.a_conjugacao_troca_as_helicidades` (proof elided · prova elidida)

> ★★ a conjugação `Theta` da tela comuta com a ação própria, e o conjugado de χ₊₁ é χ₋₁ para
>     a² + b² = 1. Leitura [ONTO]: `Theta` é a face PCT na fibra.

```lean
theorem a_conjugacao_troca_as_helicidades :
    (∀ (L : generatedLorentz), L.val.val.det = 1 → ∀ f : H1,
      Theta (helicityUnitary L f) = helicityUnitary L (Theta f)) ∧
    (∀ a b : ℝ, a * a + b * b = 1 → star (helicityChar 1 a b) = helicityChar (-1) a b) := …
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.coerente`

> o estado coerente W(g)Ω no Fock do kernel.

```lean
def coerente (g : H1) : physicalFockCertificate.F :=
  F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.coerente_def` (proof elided · prova elidida)

```lean
theorem coerente_def (g : H1) :
    coerente g = F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_produto_dos_coerentes` (proof elided · prova elidida)

> ⟪W(g)Ω, W(h)Ω⟫ = exp(−‖g‖²/2 − ‖h‖²/2 + ⟪g, h⟫).

```lean
theorem o_produto_dos_coerentes (g h : H1) :
    inner ℂ (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum) (F1Fecho.FieldWeyl.W h F1Rede.BosonicFock.vacuum) =
      Complex.exp (-((‖g‖ : ℂ) ^ 2) / 2 - ((‖h‖ : ℂ) ^ 2) / 2 + inner ℂ g h) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_coerente_sente_o_unitario` (proof elided · prova elidida)

> ⟪W(g)Ω, Γ(u)W(g)Ω⟫ = exp(−‖g‖² + ⟪g, ug⟫).

```lean
theorem o_coerente_sente_o_unitario (u : H1 ≃ₗᵢ[ℂ] H1) (g : H1) :
    inner ℂ (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum)
        (F1Rede.BosonicFock.gamma u (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum)) =
      Complex.exp (-((‖g‖ : ℂ) ^ 2) + inner ℂ g (u g)) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_coerente_e_unitario` (proof elided · prova elidida)

> ★ o coerente é unitário: ‖W(g)Ω‖ = 1.

```lean
theorem o_coerente_e_unitario (g : H1) : ‖F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum‖ = 1 := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.os_coerentes_separam` (proof elided · prova elidida)

> ★★ **os coerentes separam**: W(g)Ω = W(h)Ω ⇒ g = h.

```lean
theorem os_coerentes_separam (g h : H1)
    (e : F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum = F1Fecho.FieldWeyl.W h F1Rede.BosonicFock.vacuum) :
    g = h := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_coerente_e_covariante` (proof elided · prova elidida)

> ★★ **o coerente é covariante**: Γ(u) W(g)Ω = W(ug)Ω.

```lean
theorem o_coerente_e_covariante (u : H1 ≃ₗᵢ[ℂ] H1) (g : H1) :
    F1Rede.BosonicFock.gamma u (F1Fecho.FieldWeyl.W g F1Rede.BosonicFock.vacuum) =
      F1Fecho.FieldWeyl.W (u g) F1Rede.BosonicFock.vacuum := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_vacuo_e_coerente` (proof elided · prova elidida)

> o vácuo é o coerente de 0.

```lean
theorem o_vacuo_e_coerente : physicalFockCertificate.Ω = coerente 0 := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.a_amplitude_modular_do_coerente` (proof elided · prova elidida)

> a amplitude modular do coerente: ⟪W(g)Ω, Δ^{it} W(g)Ω⟫ = exp(−‖g‖² + ⟪g, B0(−2πt) g⟫).

```lean
theorem a_amplitude_modular_do_coerente (g : H1) (t : ℝ) :
    inner ℂ (coerente g) (lightDelta physicalFockCertificate t (coerente g)) =
      Complex.exp (-((‖g‖ : ℂ) ^ 2) + inner ℂ g (B0 (-(2 * Real.pi * t)) g)) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.a_energia_modular_do_coerente` (proof elided · prova elidida)

> se t ↦ ⟪g, B0(−2πt) g⟫ tem derivada d em t = 0, a amplitude modular do coerente,
>     t ↦ ⟪W(g)Ω, Δ^{it} W(g)Ω⟫, tem a mesma derivada d em t = 0.

```lean
theorem a_energia_modular_do_coerente (g : H1) (d : ℂ)
    (hφ : HasDerivAt (fun t : ℝ => inner ℂ g (B0 (-(2 * Real.pi * t)) g)) d 0) :
    HasDerivAt (fun t : ℝ => inner ℂ (coerente g) (lightDelta physicalFockCertificate t (coerente g))) d 0 := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.a_energia_modular_do_coerente_e_a_de_uma_particula` (proof elided · prova elidida)

> ★★★★ **A ENERGIA MODULAR DO COERENTE É A DE UMA PARTÍCULA**: no Fock do kernel, W(g)Ω tem energia modular k se e só se a
>     derivada da amplitude de boost de g em UMA partícula é −i k.

```lean
theorem a_energia_modular_do_coerente_e_a_de_uma_particula (g : H1) (d : ℂ)
    (hφ : HasDerivAt (fun t : ℝ => inner ℂ g (B0 (-(2 * Real.pi * t)) g)) d 0) (k : ℝ) :
    HasModularEnergy (lightDelta physicalFockCertificate) (coerente g) k ↔ d = -(I * (k : ℂ)) := …
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.energiaNulaUm`

> a densidade nula de um tensor de uma partícula.

```lean
def energiaNulaUm (T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ) (g : H1) (x : Fin 4 → ℝ) : ℝ :=
  pairing (T g x) nullDir nullDir
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.cargaNulaUm`

> a carga nula bilateral de uma partícula: ∫∫ λ T(g)_nn(λn + y) dλ d²y.

```lean
def cargaNulaUm (T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ) (g : H1) : ℝ :=
  ∫ p : ℝ × (Fin 2 → ℝ), p.1 * energiaNulaUm T g (p.1 • nullDir + screenEmbed p.2)
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.RegularUm`

> a regularidade de uma partícula (as cláusulas analíticas de `Regular`, sobre T(g)).

```lean
def RegularUm (T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ) (g : H1) : Prop :=
  (∀ x, Integrable (fun p : ℝ × (Fin 2 → ℝ) => p.1 * energiaNulaUm T g (x + (p.1 • nullDir + screenEmbed p.2)))) ∧
  (∀ x, Continuous (fun u : ℝ => energiaNulaUm T g (x + u • nullDir))) ∧
  (∀ x l, IntegrableOn (fun u : ℝ => energiaNulaUm T g (x + u • nullDir)) (Ioi l)) ∧
  (∀ x l, IntegrableOn (fun u : ℝ => u * energiaNulaUm T g (x + u • nullDir)) (Ioi l))
```

**structure** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula`

> **MaxwellDeUmaParticula**: um tensor `T(g)` e o elo da carga em uma partícula, sobre o `H1` do
>     certificado de Fock. Leitura [INPUT]: `T(g)` é o tensor de Maxwell da solução clássica de `g`, e
>     `carga` é a identidade da carga nula para ela [KNOWN: Casini, Teste e Torroba, 2017; Wall,
>     2011]; `nao_trivial` é um `g` de carga não nula [KNOWN: Longo, 2019]. A estrutura não amarra `T`
>     à fórmula de Maxwell.

```lean
structure MaxwellDeUmaParticula where
  S : Set H1
  S_zero : (0 : H1) ∈ S
  S_translate : ∀ (b : Fin 4 → ℝ) (g : H1), U1 b g ∈ S ↔ g ∈ S
  S_boost : ∀ (s : ℝ) (g : H1), B0 s g ∈ S ↔ g ∈ S
  T : H1 → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ
  T_zero : ∀ x : Fin 4 → ℝ, T 0 x = 0
  T_covariant : ∀ (a : Fin 4 → ℝ) (g : H1) (x : Fin 4 → ℝ), g ∈ S → T (U1 a g) x = T g (x - a)
  T_symmetric : ∀ (g : H1) (x : Fin 4 → ℝ), g ∈ S → (T g x).transpose = T g x
  T_test_integrable : ∀ (g : H1), g ∈ S → ∀ (ν μ : Fin 4) (f : (Fin 4 → ℝ) → ℝ),
    ContDiff ℝ (⊤ : ℕ∞) f → HasCompactSupport f →
    Integrable (fun x => metricSignV32 μ * T g x μ ν * testDerivativeV32 f μ x)
  T_conserved : ∀ (g : H1), g ∈ S → ∀ (ν : Fin 4) (f : (Fin 4 → ℝ) → ℝ),
    ContDiff ℝ (⊤ : ℕ∞) f → HasCompactSupport f →
    (∑ μ : Fin 4, ∫ x : Fin 4 → ℝ, metricSignV32 μ * T g x μ ν * testDerivativeV32 f μ x) = 0
  T_boost_covariant : ∀ (s : ℝ) (g : H1) (x : Fin 4 → ℝ), g ∈ S →
    T (B0 s g) x = (TGLExt.boostMat (-s)).transpose * T g (wedgeBoostMap (-s) x) * TGLExt.boostMat (-s)
  /-- ★ o elo da carga em uma partícula: a energia de boost de g é 2π vezes a carga nula de T(g). -/
  carga : ∀ (g : H1), g ∈ S → RegularUm T g →
    HasDerivAt (fun t : ℝ => inner ℂ g (B0 (-(2 * Real.pi * t)) g))
      (-(I * (((2 * Real.pi * cargaNulaUm T g : ℝ)) : ℂ))) 0
  /-- um g regular de carga não nula. -/
  nao_trivial : ∃ g : H1, g ∈ S ∧ RegularUm T g ∧ cargaNulaUm T g ≠ 0
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.Dom`

> o domínio no Fock: os coerentes W(g)Ω com g ∈ S.

```lean
def Dom : Set physicalFockCertificate.F := {ψ | ∃ g ∈ M.S, ψ = coerente g}
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.Q`

> o tensor no Fock: T(g) no coerente de g (bem definido porque os coerentes separam), zero fora.

```lean
def Q : physicalFockCertificate.F → (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ :=
  fun ψ => if h : ∃ g ∈ M.S, ψ = coerente g then M.T (Classical.choose h) else 0
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.Q_coerente` (proof elided · prova elidida)

```lean
theorem Q_coerente (g : H1) (hg : g ∈ M.S) : M.Q (coerente g) = M.T g := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.gamma_coerente` (proof elided · prova elidida)

```lean
theorem gamma_coerente (u : H1 ≃ₗᵢ[ℂ] H1) (g : H1) :
    physicalFockCertificate.Γ u (coerente g) = coerente (u g) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.Dom_unitario` (proof elided · prova elidida)

```lean
theorem Dom_unitario (u : H1 ≃ₗᵢ[ℂ] H1) (hS : ∀ g, u g ∈ M.S ↔ g ∈ M.S) (ψ : physicalFockCertificate.F) :
    physicalFockCertificate.Γ u ψ ∈ M.Dom ↔ ψ ∈ M.Dom := …
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.formaQuadratica`

> ★★★ a forma de Maxwell no Fock do kernel, construída dos coerentes.

```lean
def formaQuadratica : TGLExt.MaxwellBridge.MaxwellQuadraticForm physicalFockCertificate where …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.tensor_coerente` (proof elided · prova elidida)

```lean
theorem tensor_coerente (g : H1) (hg : g ∈ M.S) :
    (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData.T (coerente g) = M.T g := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.energia_coerente` (proof elided · prova elidida)

```lean
theorem energia_coerente (g : H1) (hg : g ∈ M.S) :
    nullEnergy (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData (coerente g) =
      energiaNulaUm M.T g := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.carga_coerente` (proof elided · prova elidida)

```lean
theorem carga_coerente (g : H1) (hg : g ∈ M.S) :
    nullPlaneCharge (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData (coerente g) =
      cargaNulaUm M.T g := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.elo_da_carga` (proof elided · prova elidida)

```lean
theorem elo_da_carga : ∀ ψ, Regular M.formaQuadratica.Dom
      (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData ψ → ∀ k : ℝ,
    HasModularEnergy (lightDelta physicalFockCertificate) ψ k →
      k = 2 * Real.pi * nullPlaneCharge (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData ψ := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.nao_trivial_no_fock` (proof elided · prova elidida)

```lean
theorem nao_trivial_no_fock : ∃ ψ, Regular M.formaQuadratica.Dom
      (TGLExt.MaxwellBridge.toStress M.formaQuadratica).toStressTensorData ψ ∧
    ∃ k : ℝ, HasModularEnergy (lightDelta physicalFockCertificate) ψ k ∧ k ≠ 0 := …
```

**def** `TGLExt.AHelicidadeEOCoerenteDaLuz.MaxwellDeUmaParticula.certificado`

> ★★★★ **O MAXWELL DE UMA PARTÍCULA DÁ O CERTIFICADO**: toda `MaxwellDeUmaParticula` dá um certificado de Maxwell
>     sobre o Fock do kernel, com domínio = os coerentes.

```lean
def certificado : MaxwellCertificate physicalFockCertificate :=
  TGLExt.MaxwellBridge.toCertificate M.formaQuadratica M.elo_da_carga M.nao_trivial_no_fock
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_tensor_no_coerente_e_o_de_uma_particula` (proof elided · prova elidida)

> ★★★★ no certificado construído, para `g` em `S`, o coerente de `g` está no domínio e o tensor
>     nele é `T(g)`.

```lean
theorem o_tensor_no_coerente_e_o_de_uma_particula (M : MaxwellDeUmaParticula) (g : H1) (hg : g ∈ M.S) :
    coerente g ∈ M.certificado.Dom ∧ M.certificado.T.toStressTensorData.T (coerente g) = M.T g := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_maxwell_de_uma_particula_da_o_certificado` (proof elided · prova elidida)

> ★★★★ **O MAXWELL DE UMA PARTÍCULA DÁ O CERTIFICADO**: existência.

```lean
theorem o_maxwell_de_uma_particula_da_o_certificado (M : MaxwellDeUmaParticula) :
    Nonempty (MaxwellCertificate physicalFockCertificate) := …
```

**theorem** `TGLExt.AHelicidadeEOCoerenteDaLuz.o_H3_por_termo_pede_so_maxwell_de_uma_particula` (proof elided · prova elidida)

> ★★★★ **O H3 POR TERMO PEDE SÓ MAXWELL DE UMA PARTÍCULA**: com uma `MaxwellDeUmaParticula`, H3, H3v32 e o import por
>     termo saem sobre o Fock do kernel, para todo relógio N e todo G > 0.

```lean
theorem o_H3_por_termo_pede_so_maxwell_de_uma_particula (M : MaxwellDeUmaParticula)
    (N : KillingNormalization) (G : ℝ) (hG : 0 < G) :
    Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        M.certificado.T.toStressTensorData) ∧
    Nonempty (ContratoH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.certificado.T) ∧
    Nonempty (ContratoImportH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.certificado.T (lightH2v32 physicalFockCertificate N)) := …
```

