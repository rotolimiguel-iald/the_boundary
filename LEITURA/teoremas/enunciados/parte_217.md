<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 217 of 224 · parte 217 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_216.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_218.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OSistemaDeBostConnes` · v421 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSistemaDeBostConnes.lean)

> # A aritmética de Bost–Connes: os pesos `n^{−β}`, os primos e o limiar em β = 1
>
> Usa `AFitaEARessonancia` (a escada de razão 1/2). O sistema de Bost–Connes [KNOWN: Bost e Connes, 1995] não é
> formalizado aqui: tipam-se uma família abstrata com parte das suas relações, o peso que a condição KMS dá quando
> é tomada como hipótese, a fatoração de `n^{−β}` pelos primos, os limiares de somabilidade e o produto de Euler.
> Aqui `β` é o inverso da temperatura, um parâmetro real.
>
> A Mathlib não tem o sistema de Bost–Connes (nem produtos cruzados de C*-álgebras, nem estados KMS).
> Tem, e aqui se usa: o produto de Euler da zeta (`riemannZeta_eulerProduct_tprod`), o limiar da
> `p`-série (`Real.summable_nat_rpow_inv`), o limiar da série sobre os primos
> (`Nat.Primes.summable_rpow`) e a divergência da soma dos inversos dos primos
> (`Nat.Primes.not_summable_one_div`).
>
> ## O que se prova
>
> 1. UMA FAMÍLIA ABSTRATA num anel, com parte das relações de Bost–Connes: `muAdj n * mu n = 1` e
>    `mu m * mu n = mu (m * n)` para `m, n ≥ 1` (`muAdj` não é suposto adjunto). ★★★ `o_um_e_a_unidade`: `μ₁ = 1`.
> 2. O PESO DO ALCANCE. ★★★★ `o_peso_do_alcance`: para `ω` linear com `ω 1 = 1`, se
>    `ω (muAdj n * (c • mu n)) = ω (mu n * muAdj n)` (a condição KMS no gerador `n`, tomada como hipótese),
>    então `ω (mu n * muAdj n) = c`; a escolha `c = n^{−β}` é a da dinâmica de escala [KNOWN, não tipada]. ★★★
>    `o_peso_nao_e_tracial`: para `n ≥ 2` e `β > 0`, nenhum `ω` tracial satisfaz essa condição com `c = n^{−β}`.
> 3. A FATORAÇÃO DOS PESOS. ★★★★ `os_primos_geram_as_frequencias`: para `n ≠ 0`, `n^{−β}` é o produto dos
>    `p^{−β}` sobre a lista dos fatores primos de `n`. Leitura [ONTO]: `log p` como as frequências que geram as
>    demais. ★★★ `o_peso_e_multiplicativo`.
> 4. O LIMIAR EM β = 1. ★★★ `a_particao_converge_so_acima_de_um`: `Σ n^{−β}` converge ⇔ `β > 1`.
>    ★★★★ `a_transicao_esta_nos_primos`: `Σ_p p^{−β}` converge ⇔ `β > 1`, o mesmo limiar de somabilidade.
>    ★★★ `em_beta_um_os_primos_divergem` (`β = 1`: a soma dos inversos dos primos diverge).
>    ★★★ `nao_ha_gibbs_abaixo_de_um`: em `β ≤ 1`, nenhum `Z` real é soma de `Σ n^{−β}`; os estados KMS não
>    entram no enunciado.
> 5. ACIMA DE 1, A PARTIÇÃO É A ZETA. ★★★★ `a_particao_e_a_zeta_e_o_produto_de_euler`: para `β > 1`,
>    `ζ(β) = Σ 1/n^β` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹` (Mathlib). Os primos entram pelo
>    produto de Euler da série `Σ n^{−β}`.
> 6. O ELO COM O NOME. ★★★★ `o_elo_com_o_nome`: `peso 1 2 = 1/2 = e^{−log 2}`; a escada `{(1/2)ᵏ}` é a
>    imagem dos monômios de Cuntz, e `1/2` é a única razão abaixo de 1 que a dá (como em
>    `OEstadoKMSDeCuntz.o_invariante_lambda`). Leitura [ONTO]: esse `1/2` como o peso do alcance de `μ₂` em
>    `β = 1` e como o `λ` do Nome, que na dinâmica de calibre de Cuntz aparece em `β = log 2`
>    (`OTipoIIIDeCuntz.kms_so_em_log_dois`, fora deste enunciado).
>
> ★★★★ `o_sistema_de_bost_connes` junta tudo.
>
> ## Parede (o que NÃO está tipado)
>
> * A classificação KMS do sistema [KNOWN: Bost e Connes, 1995]: para `0 < β …

**structure** `TGLExt.OSistemaDeBostConnes.FamiliaDeBostConnes`

> Família abstrata num anel: `muAdj n * mu n = 1` e `mu m * mu n = mu (m * n)` para índices `≥ 1` (parte das
> relações de Bost–Connes, sem estrela).

```lean
structure FamiliaDeBostConnes (A : Type) [Ring A] where
  mu : ℕ → A
  muAdj : ℕ → A
  iso : ∀ n, 1 ≤ n → muAdj n * mu n = 1
  mult : ∀ m n, 1 ≤ m → 1 ≤ n → mu m * mu n = mu (m * n)
```

**theorem** `TGLExt.OSistemaDeBostConnes.FamiliaDeBostConnes.o_um_e_a_unidade` (proof elided · prova elidida)

> ★★★ A ESCALA 1 É A UNIDADE: `μ₁ = 1`.

```lean
theorem o_um_e_a_unidade : F.mu 1 = 1 := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.o_peso_do_alcance` (proof elided · prova elidida)

> ★★★★ O PESO DO ALCANCE: para `ω` linear com `ω 1 = 1`, se `ω (muAdj n * (c • mu n)) = ω (mu n * muAdj n)`
>     (a condição KMS no gerador `n`, como hipótese), então `ω (mu n * muAdj n) = c`. A escolha `c = n^{−β}` é a
>     da dinâmica `σ_t(μ_n) = n^{it}·μ_n` [KNOWN, não tipada].

```lean
theorem o_peso_do_alcance {A : Type} [Ring A] [Algebra ℂ A] (F : FamiliaDeBostConnes A)
    (ω : A →ₗ[ℂ] ℂ) (h1 : ω 1 = 1) {n : ℕ} (hn : 1 ≤ n) (c : ℂ)
    (hkms : ω (F.muAdj n * (c • F.mu n)) = ω (F.mu n * F.muAdj n)) :
    ω (F.mu n * F.muAdj n) = c := …
```

**def** `TGLExt.OSistemaDeBostConnes.peso`

> O peso da escala `n` em `β`: `n^{−β}`.

```lean
def peso (β : ℝ) (n : ℕ) : ℝ := (n : ℝ) ^ (-β)
```

**theorem** `TGLExt.OSistemaDeBostConnes.o_peso_e_multiplicativo` (proof elided · prova elidida)

> ★★★ O PESO É MULTIPLICATIVO: `(mn)^{−β} = m^{−β}·n^{−β}`.

```lean
theorem o_peso_e_multiplicativo (β : ℝ) (m n : ℕ) : peso β (m * n) = peso β m * peso β n := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.o_peso_e_menor_que_um` (proof elided · prova elidida)

> O peso é menor que 1 acima da unidade, para `β > 0`.

```lean
theorem o_peso_e_menor_que_um {β : ℝ} (hβ : 0 < β) {n : ℕ} (hn : 2 ≤ n) : peso β n < 1 := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.o_peso_nao_e_tracial` (proof elided · prova elidida)

> ★★★ O PESO NÃO É TRACIAL: para `n ≥ 2` e `β > 0`, nenhum funcional tracial normalizado
>     satisfaz a condição KMS da escala (o traço daria 1, e o peso é menor que 1).

```lean
theorem o_peso_nao_e_tracial {A : Type} [Ring A] [Algebra ℂ A] (F : FamiliaDeBostConnes A)
    (ω : A →ₗ[ℂ] ℂ) (h1 : ω 1 = 1) {n : ℕ} (hn : 2 ≤ n) {β : ℝ} (hβ : 0 < β)
    (htr : ∀ x y : A, ω (x * y) = ω (y * x))
    (hkms : ω (F.muAdj n * (((peso β n : ℝ) : ℂ) • F.mu n)) = ω (F.mu n * F.muAdj n)) :
    False := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.peso_da_lista` (proof elided · prova elidida)

> O peso de um produto de positivos é o produto dos pesos.

```lean
theorem peso_da_lista (β : ℝ) : ∀ l : List ℕ, (∀ p ∈ l, 0 < p) →
    ((l.prod : ℕ) : ℝ) ^ (-β) = (l.map (fun p : ℕ => (p : ℝ) ^ (-β))).prod := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.os_primos_geram_as_frequencias` (proof elided · prova elidida)

> ★★★★ A FATORAÇÃO DOS PESOS: para `n ≠ 0`, `n^{−β}` é o produto dos `p^{−β}` sobre a lista dos fatores
>     primos de `n`. Leitura [ONTO]: `log p` como as frequências que geram as demais.

```lean
theorem os_primos_geram_as_frequencias (β : ℝ) {n : ℕ} (hn : n ≠ 0) :
    peso β n = (n.primeFactorsList.map (fun p : ℕ => (p : ℝ) ^ (-β))).prod := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.a_particao_converge_so_acima_de_um` (proof elided · prova elidida)

> ★★★ A FUNÇÃO DE PARTIÇÃO: `Σ n^{−β}` converge ⇔ `β > 1`.

```lean
theorem a_particao_converge_so_acima_de_um (β : ℝ) :
    Summable (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) ↔ 1 < β := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.a_transicao_esta_nos_primos` (proof elided · prova elidida)

> ★★★★ O MESMO LIMIAR NOS PRIMOS: `Σ_p p^{−β}` converge ⇔ `β > 1`, o limiar de somabilidade de
>     `Σ n^{−β}`.

```lean
theorem a_transicao_esta_nos_primos (β : ℝ) :
    Summable (fun p : Nat.Primes => (p : ℝ) ^ (-β)) ↔ 1 < β := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.em_beta_um_os_primos_divergem` (proof elided · prova elidida)

> ★★★ EM β = 1 A SOMA DOS INVERSOS DOS PRIMOS DIVERGE.

```lean
theorem em_beta_um_os_primos_divergem :
    ¬ Summable (fun p : Nat.Primes => (p : ℝ) ^ (-(1 : ℝ))) := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.nao_ha_gibbs_abaixo_de_um` (proof elided · prova elidida)

> ★★★ SEM NORMALIZAÇÃO ABAIXO DE 1: em `β ≤ 1`, nenhum `Z` real é soma de `Σ n^{−β}`; os estados KMS não
>     entram no enunciado.

```lean
theorem nao_ha_gibbs_abaixo_de_um {β : ℝ} (hβ : β ≤ 1) :
    ¬ ∃ Z : ℝ, HasSum (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) Z := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.a_particao_e_a_zeta_e_o_produto_de_euler` (proof elided · prova elidida)

> ★★★★ A PARTIÇÃO É A ZETA E OS PRIMOS ENTRAM PELO PRODUTO DE EULER: para `β > 1`,
>     `ζ(β) = Σ 1/n^β` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹`.

```lean
theorem a_particao_e_a_zeta_e_o_produto_de_euler {β : ℝ} (hβ : 1 < β) :
    riemannZeta (β : ℂ) = ∑' n : ℕ, 1 / (n : ℂ) ^ (β : ℂ) ∧
    ∏' p : Nat.Primes, (1 - (p : ℂ) ^ (-(β : ℂ)))⁻¹ = riemannZeta (β : ℂ) := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.o_elo_com_o_nome` (proof elided · prova elidida)

> ★★★★ O ELO COM O NOME: `peso 1 2 = 1/2 = e^{−log 2}`; a escada `{(1/2)ᵏ}` é a imagem dos monômios de
>     Cuntz, e `1/2` é a única razão abaixo de 1 que a dá. Leitura [ONTO]: esse `1/2` como o peso do alcance de
>     `μ₂` em `β = 1` e como o `λ` do Nome, que na dinâmica de calibre de Cuntz aparece em `β = log 2`.

```lean
theorem o_elo_com_o_nome :
    peso 1 2 = 1 / 2 ∧
    Real.exp (-Real.log 2) = 1 / 2 ∧
    TGLExt.AFitaEARessonancia.escada (1 / 2) =
      Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
        ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) ∧
    (∀ μ : ℝ, μ < 1 → TGLExt.AFitaEARessonancia.escada μ
      = TGLExt.AFitaEARessonancia.escada (1 / 2) → μ = 1 / 2) := …
```

**theorem** `TGLExt.OSistemaDeBostConnes.o_sistema_de_bost_connes` (proof elided · prova elidida)

> ★★★★ A ARITMÉTICA DE BOST–CONNES (o sistema não é formalizado).
>     (i) a escala 1 é a unidade e o peso é multiplicativo: `(mn)^{−β} = m^{−β}·n^{−β}`;
>     (ii) com a condição KMS no gerador `n` como hipótese, `ω (mu n * muAdj n) = c`;
>     (iii) `n^{−β}` é o produto dos `p^{−β}` da fatoração;
>     (iv) `Σ n^{−β}` converge ⇔ `β > 1`, e `Σ_p p^{−β}` tem o MESMO limiar;
>     (v) em `β ≤ 1`, nenhum `Z` real é soma de `Σ n^{−β}`;
>     (vi) acima de 1, `ζ(β) = Σ 1/n^β` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹`;
>     (vii) `peso 1 2 = 1/2`.

```lean
theorem o_sistema_de_bost_connes :
    (∀ (A : Type) [Ring A] (F : FamiliaDeBostConnes A), F.mu 1 = 1) ∧
    (∀ (β : ℝ) (m n : ℕ), peso β (m * n) = peso β m * peso β n) ∧
    (∀ (A : Type) [Ring A] [Algebra ℂ A] (F : FamiliaDeBostConnes A) (ω : A →ₗ[ℂ] ℂ) (n : ℕ)
        (c : ℂ), ω 1 = 1 → 1 ≤ n →
        ω (F.muAdj n * (c • F.mu n)) = ω (F.mu n * F.muAdj n) →
        ω (F.mu n * F.muAdj n) = c) ∧
    (∀ (β : ℝ) (n : ℕ), n ≠ 0 →
        peso β n = (n.primeFactorsList.map (fun p : ℕ => (p : ℝ) ^ (-β))).prod) ∧
    (∀ β : ℝ, Summable (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) ↔ 1 < β) ∧
    (∀ β : ℝ, Summable (fun p : Nat.Primes => (p : ℝ) ^ (-β)) ↔ 1 < β) ∧
    (∀ β : ℝ, β ≤ 1 → ¬ ∃ Z : ℝ, HasSum (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) Z) ∧
    (∀ β : ℝ, 1 < β → riemannZeta (β : ℂ) = ∑' n : ℕ, 1 / (n : ℂ) ^ (β : ℂ) ∧
        ∏' p : Nat.Primes, (1 - (p : ℂ) ^ (-(β : ℂ)))⁻¹ = riemannZeta (β : ℂ)) ∧
    peso 1 2 = 1 / 2 := …
```

### `TGLExt.OTempoNaCunhaDeMaxwell` · v421 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTempoNaCunhaDeMaxwell.lean)

> # Qual relógio é o tempo, na cunha de Maxwell do kernel
>
> O ponto que `OSinalDoTempoNosRelogios` deixa em aberto, qual relógio é o tempo, decidido com os
> objetos do kernel e sem hipótese: a álgebra da cunha da luz
> (`net rightWedge`), o vácuo de Fock, o fluxo modular de cada cunha e as translações.
>
> * ★★★★ `ergodico_na_cunha`: o que o tempo modular deixa parado na álgebra da cunha é múltiplo do Um.
> * ★★★★★ `nenhum_relogio_da_cunha_e_o_tempo`: nenhum elemento da álgebra gera o tempo modular.
> * ★★★★★ `nenhuma_tetrada_da_cunha_anda_com_o_tempo`: em toda tétrada de relógios da cunha, o tempo modular tira alguma perna do
>   espaço das quatro.
> * ★★★★★ `qual_relogio_e_o_tempo`: o tempo não é um relógio da álgebra; é a perna `Λ e_0` que os fluxos modulares das três cunhas
>   da moldura leem nos deslocamentos; e a forma com os dois sinais é a única que esses fluxos guardam, a menos da escala.
> * ★★★★★ `a_geometria_sai_dos_dois_fluxos_na_cunha`: há quatro pernas do vácuo da luz com as quais, para toda tétrada suave, a
>   conexão que guarda o que as cunhas guardam e tem 1ª ordem nula é a de spin, e a 2ª ordem do cociclo é o Riemann.
>
> ## Estatuto
>
> Maxwell livre no Minkowski plano. Leitura [INPUT]: num espaço curvo, as cunhas são lidas no espaço
> tangente, na moldura `E(x)`; que o fluxo modular de uma região de um espaço curvo aja assim nos
> deslocamentos não é provado aqui. Qual campo de molduras é
> o do mundo é a lei de campo e segue [OPEN]. A escala `c` é a unidade. `AFronteira` não se move. Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.so_o_vacuo_tem_frequencia` (proof elided · prova elidida)

> O vácuo é o único autovetor do tempo modular da cunha.

```lean
theorem so_o_vacuo_tem_frequencia (v : F) (h : ∀ t, ∃ c : ℂ, vacuoDaCunha.U t v = c • v) :
    ∃ c : ℂ, v = c • vacuoDaCunha.Ω := …
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.ergodico_na_cunha` (proof elided · prova elidida)

> ★★★★ **O TEMPO MODULAR DA CUNHA É ERGÓDICO**: o que ele deixa parado na álgebra é múltiplo do Um.

```lean
theorem ergodico_na_cunha : Ergodico vacuoDaCunha.fluxo := …
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.so_o_um_tem_frequencia_na_cunha` (proof elided · prova elidida)

> ★★★★ SÓ O UM TEM FREQUÊNCIA na álgebra da cunha: não há relógio que gire com fase própria no tempo modular.

```lean
theorem so_o_um_tem_frequencia_na_cunha {x : vacuoDaCunha.Alg} (hx : vacuoDaCunha.fluxo.Inteiro x) (h0 : x ≠ 0) {μ : ℂ}
    (h : velocidade vacuoDaCunha.fluxo x = μ • x) : ∃ c : ℂ, x = c • 1 := …
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.o_tempo_da_cunha_anda` (proof elided · prova elidida)

> O tempo modular da cunha anda: algum elemento da álgebra se move.

```lean
theorem o_tempo_da_cunha_anda : ¬ ∀ t x, vacuoDaCunha.fluxo.σ t x = x := …
```

**def** `TGLExt.OTempoNaCunhaDeMaxwell.GeraOTempo`

> [DEF] O relógio `κ` da álgebra GERA O TEMPO modular do vácuo `V`: `σ_t(x) = e^{itκ} x e^{−itκ}` para todo `t` e todo `x`.

```lean
def GeraOTempo {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H] {N : VonNeumannAlgebra H}
    (V : VacuoModular N) (κ : V.Alg) : Prop :=
  ∀ (t : ℝ) x, V.fluxo.σ t x =
    NormedSpace.exp ((Complex.I * t) • κ) * x * NormedSpace.exp (-((Complex.I * t) • κ))
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.o_gerador_para_o_tempo` (proof elided · prova elidida)

> Num vácuo ergódico, um relógio que gerasse o tempo o pararia.

```lean
theorem o_gerador_para_o_tempo {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
    {N : VonNeumannAlgebra H} (V : VacuoModular N) (he : Ergodico V.fluxo) {κ : V.Alg} (h : GeraOTempo V κ) :
    ∀ t x, V.fluxo.σ t x = x := …
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.nenhum_relogio_da_cunha_e_o_tempo` (proof elided · prova elidida)

> ★★★★★ **NENHUM RELÓGIO DA CUNHA É O TEMPO**: nenhum elemento `κ` da álgebra gera o tempo modular do vácuo da luz.

```lean
theorem nenhum_relogio_da_cunha_e_o_tempo : ¬ ∃ κ : vacuoDaCunha.Alg, GeraOTempo vacuoDaCunha κ := …
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.nenhuma_tetrada_da_cunha_anda_com_o_tempo` (proof elided · prova elidida)

> ★★★★★ **NENHUMA TÉTRADA DA CUNHA ANDA COM O TEMPO**: quatro relógios independentes do vácuo da luz nunca são levados neles
> mesmos pelo tempo modular.

```lean
theorem nenhuma_tetrada_da_cunha_anda_com_o_tempo (L : Pernas vacuoDaCunha.fluxo (Fin 4)) :
    ∃ t a, vacuoDaCunha.fluxo.σ t (L.P a) ∉ Submodule.span ℝ (Set.range L.P) := …
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.qual_relogio_e_o_tempo` (proof elided · prova elidida)

> ★★★★★ **QUAL RELÓGIO É O TEMPO.** No vácuo da luz do kernel, sem hipótese:
> 1. nenhum elemento da álgebra da cunha gera o tempo modular;
> 2. nenhuma família finita de dois ou mais relógios independentes da álgebra é levada nela mesma pelo tempo modular;
> 3. nos deslocamentos, o tempo é a perna `Λ e_0`, a única reta que os fluxos modulares das três cunhas da moldura `Λ` leem;
> 4. as formas guardadas pelos fluxos modulares das cunhas de um ponto são `c·η`: o sinal do tempo vem delas.

```lean
theorem qual_relogio_e_o_tempo :
    (¬ ∃ κ : vacuoDaCunha.Alg, GeraOTempo vacuoDaCunha κ) ∧
    (∀ (ι : Type) [Fintype ι] (L : Pernas vacuoDaCunha.fluxo ι),
      (∀ t a, vacuoDaCunha.fluxo.σ t (L.P a) ∈ Submodule.span ℝ (Set.range L.P)) → Fintype.card ι ≤ 1) ∧
    (∀ (Λ : generatedLorentz) (v : Fin 4 → ℝ),
      (∀ i, ∃ (t : ℝ) (x y : Spacetime), ∀ ψ,
        fluxoDaCunha (cunhaDaMoldura Λ x i) t ((fluxoDaCunha (cunhaDaMoldura Λ y i) t).symm ψ) = UF v ψ) ↔
        ∃ r : ℝ, v = r • (Λ.val.val *ᵥ Pi.single 0 1)) ∧
    ∀ (x : Spacetime) (B : Tensor4), GuardadaPelosFluxosModulares x B ↔ ∃ c : ℝ, B = c • eta4 := …
```

**theorem** `TGLExt.OTempoNaCunhaDeMaxwell.a_geometria_sai_dos_dois_fluxos_na_cunha` (proof elided · prova elidida)

> ★★★★★ **A GEOMETRIA SAI DOS DOIS FLUXOS, NA CUNHA DE MAXWELL**: há quatro pernas do vácuo da luz com as quais, para toda tétrada
> suave e toda conexão suave que guarda o que as cunhas guardam e tem 1ª ordem do cociclo nula, a conexão é a de spin e a 2ª ordem
> do cociclo de Connes é o Riemann da métrica `Eᵀ η E`, em todo tempo modular.

```lean
theorem a_geometria_sai_dos_dois_fluxos_na_cunha :
    ∃ L : Pernas vacuoDaCunha.fluxo (Fin 4), ∀ (U : Set Coordinate4) (_ : IsOpen U) (E D : TensorField4)
      (_ : SmoothMatrixOn U E) (_ : SmoothMatrixOn U D) (_ : ∀ x ∈ U, E x * D x = 1) (_ : ∀ x ∈ U, D x * E x = 1)
      (ω : ConnectionField4) (_ : SmoothConnectionOn U ω) (_ : GuardaOQueAsCunhasGuardam U ω)
      (_ : ∀ x ∈ U, ∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)),
      (∀ x ∈ U, ω x = conexaoDeSpin E D x) ∧
      ∀ x ∈ U, ∀ i j v t, Tendsto
        (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (E x *ᵥ v) (E x *ᵥ (coordinateCurvature (frameLeviCivita E D) x i j *ᵥ v)) t)) := …
```

### `TGLExt.OTempoNaoEUmRelogio` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTempoNaoEUmRelogio.lean)

> # O tempo modular não é um relógio da álgebra
>
> `OSinalDoTempoNosRelogios` deixa em aberto qual relógio é o tempo. Aqui isso é decidido dentro da
> álgebra, em qualquer tipo, quando o que o fluxo modular deixa parado é só o múltiplo do Um
> (`Ergodico`): nenhum.
>
> * ★★★ `ergodico_de_vetores`: basta que o vácuo seja o único vetor parado.
> * ★★★ `o_fluxo_nao_estica_relogio`: `σ_t(x) = r·x` com `x ≠ 0` só para `|r| = 1`. O impulso de Lorentz estica a luz por
>   `e^{±χ}`: ele não age assim em relógio nenhum da álgebra.
> * ★★★★ `nenhum_relogio_gera_o_tempo`: se `σ_t = Ad e^{itκ}` com `κ` na álgebra, então o fluxo é parado.
> * ★★★★ `so_o_um_tem_frequencia`: se `σ_t(x) = e^{μt}·x` com `x ≠ 0` inteiro, então `x` é múltiplo do Um (usa KMS).
> * ★★★★★ `familia_finita_e_escalar`: todo espaço de dimensão finita de relógios que o tempo modular leva nele mesmo é
>   feito de múltiplos do Um.
> * ★★★★★ `nenhuma_familia_de_pernas_anda_com_o_tempo` (PAREDE): duas ou mais pernas independentes nunca são levadas nelas
>   mesmas pelo tempo modular. As quatro pernas de uma tétrada, na álgebra, não carregam o tempo.
>
> ## Estatuto
>
> Hipóteses dos enunciados: KMS, estado fiel e `Ergodico`. As três são teorema na cunha de Maxwell (módulo
> `OTempoNaCunhaDeMaxwell`). O tempo aparece fora da álgebra, nos deslocamentos: `OSinalDoTempoSaiDoFluxo`. `AFronteira` não
> se move. Sem sorry, sem axioma além do trio.

**def** `TGLExt.OTempoNaoEUmRelogio.Ergodico`

> [DEF] O FLUXO É ERGÓDICO na álgebra: o que ele deixa parado é múltiplo do Um.

```lean
def Ergodico (F : Fluxo A) : Prop := ∀ x : A, (∀ t, F.σ t x = x) → ∃ c : ℂ, x = c • 1
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.ergodico_de_vetores` (proof elided · prova elidida)

> Num vácuo modular, se o vácuo é o único vetor parado (a menos de múltiplo), o fluxo é ergódico na álgebra.

```lean
theorem ergodico_de_vetores {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
    {N : VonNeumannAlgebra H} (V : OsRelogiosInteirosDoVacuo.VacuoModular N)
    (h : ∀ v : H, (∀ t, V.U t v = v) → ∃ c : ℂ, v = c • V.Ω) : Ergodico V.fluxo := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.o_fluxo_nao_estica_relogio` (proof elided · prova elidida)

> ★★★ O FLUXO NÃO ESTICA RELÓGIO: a única escala possível é de módulo 1.

```lean
theorem o_fluxo_nao_estica_relogio {t r : ℝ} {x : A} (hx : x ≠ 0) (h : F.σ t x = r • x) : |r| = 1 := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.nenhum_relogio_gera_o_tempo` (proof elided · prova elidida)

> ★★★★ **NENHUM RELÓGIO DA ÁLGEBRA GERA O TEMPO MODULAR**: se `σ_t(x) = e^{itκ} x e^{−itκ}` com `κ` na álgebra, então
> `κ` é múltiplo do Um e o fluxo é parado.

```lean
theorem nenhum_relogio_gera_o_tempo (he : Ergodico F) (κ : A)
    (h : ∀ (t : ℝ) x, F.σ t x = NormedSpace.exp ((I * t) • κ) * x * NormedSpace.exp (-((I * t) • κ))) :
    (∃ c : ℂ, κ = c • 1) ∧ ∀ t x, F.σ t x = x := …
```

**def** `TGLExt.OTempoNaoEUmRelogio.velocidade`

> [DEF] A VELOCIDADE do elemento no tempo modular: `δ(x) = d/dt σ_t(x)` em `t = 0`.

```lean
def velocidade (F : Fluxo A) (x : A) : A := deriv (F.em x) 0
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.fluxo_da_orbita` (proof elided · prova elidida)

> A órbita comuta com o fluxo: `σ_t(f(z)) = f(t + z)`.

```lean
theorem fluxo_da_orbita {x : A} {f : ℂ → A} (hf : F.Orbita x f) (t : ℝ) (z : ℂ) : F.σ t (f z) = f (t + z) := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.orbita_da_velocidade` (proof elided · prova elidida)

> A derivada da órbita é a órbita da velocidade.

```lean
theorem orbita_da_velocidade {x : A} (hx : F.Inteiro x) : F.Orbita (velocidade F x) (deriv (F.em x)) := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.velocidade_soma` (proof elided · prova elidida)

```lean
theorem velocidade_soma {x y : A} (hx : F.Inteiro x) (hy : F.Inteiro y) :
    velocidade F (x + y) = velocidade F x + velocidade F y := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.velocidade_escala` (proof elided · prova elidida)

```lean
theorem velocidade_escala {x : A} (c : ℂ) (hx : F.Inteiro x) : velocidade F (c • x) = c • velocidade F x := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.parado_de_velocidade_nula` (proof elided · prova elidida)

> Se a velocidade é zero, o elemento está parado.

```lean
theorem parado_de_velocidade_nula {x : A} (hx : F.Inteiro x) (h : velocidade F x = 0) (t : ℝ) : F.σ t x = x := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.velocidade_mem` (proof elided · prova elidida)

> A velocidade fica no espaço, se ele tem dimensão finita e o fluxo o leva nele mesmo.

```lean
theorem velocidade_mem (V : Submodule ℂ A) [FiniteDimensional ℂ V] (hσ : ∀ t, ∀ x ∈ V, F.σ t x ∈ V) {x : A}
    (hx : F.Inteiro x) (hV : x ∈ V) : velocidade F x ∈ V := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.orbita_exponencial` (proof elided · prova elidida)

> Se a velocidade é `μ·x`, a órbita é `e^{μz}·x`.

```lean
theorem orbita_exponencial {x : A} (hx : F.Inteiro x) {μ : ℂ} (h : velocidade F x = μ • x) (z : ℂ) :
    F.em x z = exp (μ * z) • x := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.so_o_um_tem_frequencia` (proof elided · prova elidida)

> ★★★★ **SÓ O UM TEM FREQUÊNCIA**: num estado KMS fiel e ergódico, um elemento inteiro não nulo com `δ(x) = μ·x` é
> múltiplo do Um.

```lean
theorem so_o_um_tem_frequencia (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) {x : A} (hx : F.Inteiro x) (h0 : x ≠ 0)
    {μ : ℂ} (h : velocidade F x = μ • x) : ∃ c : ℂ, x = c • 1 := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.familia_finita_e_escalar` (proof elided · prova elidida)

> ★★★★★ **FAMÍLIA FINITA É ESCALAR**: num estado KMS fiel e ergódico, todo espaço de dimensão finita de elementos inteiros
> que o tempo modular leva nele mesmo é feito de múltiplos do Um.

```lean
theorem familia_finita_e_escalar (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) (V : Submodule ℂ A)
    [FiniteDimensional ℂ V] (hI : ∀ x ∈ V, F.Inteiro x) (hσ : ∀ t, ∀ x ∈ V, F.σ t x ∈ V) :
    ∀ x ∈ V, ∃ c : ℂ, x = c • 1 := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.real_de_escalar` (proof elided · prova elidida)

```lean
theorem real_de_escalar {x : A} (hs : IsSelfAdjoint x) (h : ∃ c : ℂ, x = c • 1) : ∃ r : ℝ, x = r • 1 := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.nenhuma_familia_de_pernas_anda_com_o_tempo` (proof elided · prova elidida)

> ★★★★★ **PAREDE: NENHUMA FAMÍLIA DE PERNAS ANDA COM O TEMPO.** Num estado KMS fiel e ergódico, se o tempo modular leva as
> pernas em combinações reais delas mesmas, então há no máximo uma perna. As quatro pernas de uma tétrada, tomadas na álgebra,
> nunca são levadas umas nas outras pelo tempo modular, nem por impulso nem por rotação.

```lean
theorem nenhuma_familia_de_pernas_anda_com_o_tempo (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) (L : Pernas F ι)
    (h : ∀ t a, F.σ t (L.P a) ∈ Submodule.span ℝ (Set.range L.P)) : Fintype.card ι ≤ 1 := …
```

**theorem** `TGLExt.OTempoNaoEUmRelogio.alguma_perna_da_tetrada_sai` (proof elided · prova elidida)

> ★★★★ As quatro pernas de uma tétrada: em todo estado KMS fiel e ergódico, o tempo modular tira alguma delas do espaço das
> quatro.

```lean
theorem alguma_perna_da_tetrada_sai (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) (L : Pernas F (Fin 4)) :
    ∃ t a, F.σ t (L.P a) ∉ Submodule.span ℝ (Set.range L.P) := …
```

### `TGLExt.OTipoIIIDeCuntz` · v421 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTipoIIIDeCuntz.lean)

> # O tipo III do Nome: a álgebra de Cuntz, o estado KMS em β = ln 2 e o espectro modular
>
> A Mathlib não tem a álgebra de Cuntz, nem estados KMS, nem a classificação de Connes dos fatores
> de tipo III. Aqui se constrói o mínimo, no kernel, e se diz com franqueza onde para.
>
> ## O que se prova
>
> 1. A FAMÍLIA DE CUNTZ em qualquer anel: `S_b* S_c = [b = c]` e `S₀S₀* + S₁S₁* = 1`. Os operadores
>    do Nome (`AMaquinaDeMiguel.cuntz`) formam uma (`familiaDoNome`).
> 2. SEM TRAÇO: num anel com família de Cuntz, todo funcional tracial anula o 1
>    (`sem_traco`); logo não há estado tracial (exclui os tipos finitos I_n e II₁).
> 3. SEM DIMENSÃO FINITA: num anel Dedekind-finito (matrizes) a família força `1 = 0`
>    (`sem_representacao_finita`, `sem_matrizes`).
> 4. KMS SÓ EM ln 2: para a dinâmica de calibre `σ_t(S_b) = e^{it} S_b`, um funcional com
>    `ω(1) = 1` que satisfaz a condição KMS em β nos geradores tem `e^{−β} = 1/2`, isto é,
>    `β = ln 2` (`kms_so_em_log_dois`).
> 5. O ESTADO KMS EXISTE nos monômios `S_μ S_ν*`: `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` satisfaz
>    `2^{|β|}·ω(xy) = 2^{|α|}·ω(yx)` para todos os monômios `x` e `y = S_α S_β*`
>    (`kms_nos_monomios`), que é a condição KMS em β = ln 2 com `σ_{iβ}(y) = 2^{|β|−|α|}·y`.
> 6. O ESPECTRO MODULAR: os fatores modulares dos monômios, `(1/2)^{|μ|−|ν|}`, são exatamente as
>    potências inteiras de `λ = 1/2` (`o_espectro_modular`).
>
> ★★★★ `o_tipo_III_do_nome` junta tudo.
>
> ## Parede (o que não está tipado)
>
> O tipo III_λ de Connes pede o fecho fraco (a álgebra de von Neumann da representação GNS), o fato
> de ser fator e o invariante `S(M)`, interseção dos espectros modulares de todos os estados normais
> fiéis. Nada disso está na Mathlib, e não se constrói aqui. O que está tipado é a assinatura
> algébrica: KMS único em β = ln 2, espectro modular `{λⁿ}` com `λ = 1/2`, ausência de traço e de
> representação finita. A unicidade do estado KMS, a positividade (que faz do funcional um estado)
> e o invariante λ = 1/2 estão em `OEstadoKMSDeCuntz`.

**structure** `TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz`

> Duas isometrias com imagens complementares: `S_b* S_c = [b = c]`, `S₀S₀* + S₁S₁* = 1`.

```lean
structure FamiliaDeCuntz (A : Type) [Ring A] where
  S : Bool → A
  Sa : Bool → A
  rel : ∀ b c, Sa b * S c = if b = c then 1 else 0
  soma : S false * Sa false + S true * Sa true = 1
```

**theorem** `TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz.isometria` (proof elided · prova elidida)

```lean
theorem isometria (b : Bool) : F.Sa b * F.S b = 1 := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.sem_traco` (proof elided · prova elidida)

> ★★★ SEM TRAÇO: todo funcional tracial anula o 1.

```lean
theorem sem_traco {A : Type} [Ring A] (F : FamiliaDeCuntz A) (τ : A →+ ℂ)
    (hτ : ∀ x y, τ (x * y) = τ (y * x)) : τ 1 = 0 := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.nao_ha_estado_tracial` (proof elided · prova elidida)

```lean
theorem nao_ha_estado_tracial {A : Type} [Ring A] (F : FamiliaDeCuntz A) :
    ¬ ∃ τ : A →+ ℂ, (∀ x y, τ (x * y) = τ (y * x)) ∧ τ 1 = 1 := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.sem_representacao_finita` (proof elided · prova elidida)

> ★★★ SEM DIMENSÃO FINITA: num anel Dedekind-finito a família força `1 = 0`.

```lean
theorem sem_representacao_finita {A : Type} [Ring A] [IsDedekindFiniteMonoid A]
    (F : FamiliaDeCuntz A) : (1 : A) = 0 := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.sem_matrizes` (proof elided · prova elidida)

```lean
theorem sem_matrizes (n : ℕ) (hn : 0 < n) : IsEmpty (FamiliaDeCuntz (Matrix (Fin n) (Fin n) ℂ)) := …
```

**def** `TGLExt.OTipoIIIDeCuntz.cuntzL`

> `S_b` como operador linear em `ℕ → ℂ`.

```lean
def cuntzL (b : Bool) : Module.End ℂ (ℕ → ℂ) where
  toFun := cuntz b
  map_add' f g := by
    funext m
    simp only [cuntz, Pi.add_apply]
    split_ifs <;> simp
  map_smul' c f := by
    funext m
    simp only [cuntz, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    split_ifs <;> simp
```

**def** `TGLExt.OTipoIIIDeCuntz.cuntzAdjL`

> `S_b*` como operador linear em `ℕ → ℂ`.

```lean
def cuntzAdjL (b : Bool) : Module.End ℂ (ℕ → ℂ) where
  toFun := cuntzAdj b
  map_add' _ _ := rfl
  map_smul' _ _ := rfl
```

**def** `TGLExt.OTipoIIIDeCuntz.familiaDoNome`

> ★★ OS OPERADORES DO NOME SÃO UMA FAMÍLIA DE CUNTZ.

```lean
def familiaDoNome : FamiliaDeCuntz (Module.End ℂ (ℕ → ℂ)) where
  S := cuntzL
  Sa := cuntzAdjL
  rel b c := by
    apply LinearMap.ext
    intro f
    show cuntzAdj b (cuntz c f) = _
    rw [a_relacao_de_cuntz]
    by_cases h : b = c
    · subst h
      simp [TGLExt.ALuzEOZeroModular.codigo]
    · simp [h, TGLExt.ALuzEOZeroModular.codigo]
  soma := by
    apply LinearMap.ext
    intro f
    show cuntz false (cuntzAdj false f) + cuntz true (cuntzAdj true f) = f
    exact a_soma_de_cuntz f
```

**theorem** `TGLExt.OTipoIIIDeCuntz.kms_so_em_log_dois` (proof elided · prova elidida)

> ★★★ KMS SÓ EM ln 2: com `σ_{iβ}(S_b) = e^{−β}·S_b`, a condição KMS
>     `ω(S_b*·σ_{iβ}(S_b)) = ω(S_b·S_b*)` nos dois geradores força `e^{−β} = 1/2` e `β = ln 2`.

```lean
theorem kms_so_em_log_dois {A : Type} [Ring A] [Algebra ℂ A] (F : FamiliaDeCuntz A)
    (ω : A →ₗ[ℂ] ℂ) (h1 : ω 1 = 1) (β : ℝ)
    (hkms : ∀ b, ω (F.Sa b * ((Real.exp (-β) : ℂ) • F.S b)) = ω (F.S b * F.Sa b)) :
    Real.exp (-β) = 1 / 2 ∧ β = Real.log 2 := …
```

**def** `TGLExt.OTipoIIIDeCuntz.contr`

> `S_ν* S_α`: `S_t` se `α = ν ++ t`; `S_t*` se `ν = α ++ t` com `t ≠ []`; `0` senão.

```lean
def contr : List Bool → List Bool → Option (List Bool ⊕ List Bool)
  | [], α => some (Sum.inl α)
  | b :: ν, [] => some (Sum.inr (b :: ν))
  | b :: ν, c :: α => if b = c then contr ν α else none
```

**theorem** `TGLExt.OTipoIIIDeCuntz.contr_inl` (proof elided · prova elidida)

```lean
theorem contr_inl (ν α t : List Bool) : contr ν α = some (Sum.inl t) ↔ α = ν ++ t := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.contr_inr` (proof elided · prova elidida)

```lean
theorem contr_inr (ν α t : List Bool) :
    contr ν α = some (Sum.inr t) ↔ t ≠ [] ∧ ν = α ++ t := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.contr_none` (proof elided · prova elidida)

```lean
theorem contr_none {ν α : List Bool} (h : contr ν α = none) :
    (∀ t, α ≠ ν ++ t) ∧ (∀ t, ν ≠ α ++ t) := …
```

**abbrev** `TGLExt.OTipoIIIDeCuntz.Mono`

> Um monômio `S_μ S_ν*`, guardado como `(μ, ν)`.

```lean
abbrev Mono : Type := List Bool × List Bool
```

**def** `TGLExt.OTipoIIIDeCuntz.produto`

> O produto de monômios: `(S_μ S_ν*)(S_α S_β*)`.

```lean
def produto (x y : Mono) : Option Mono :=
  match contr x.2 y.1 with
  | some (Sum.inl a) => some (x.1 ++ a, y.2)
  | some (Sum.inr n) => some (x.1, y.2 ++ n)
  | none => none
```

**def** `TGLExt.OTipoIIIDeCuntz.estadoKMS`

> O funcional KMS: `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` e `ω(0) = 0`.

```lean
noncomputable def estadoKMS : Option Mono → ℝ
  | some (μ, ν) => if μ = ν then (2 : ℝ) ^ (-(μ.length : ℤ)) else 0
  | none => 0
```

**theorem** `TGLExt.OTipoIIIDeCuntz.estadoKMS_um` (proof elided · prova elidida)

```lean
theorem estadoKMS_um : estadoKMS (some ([], [])) = 1 := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.pot` (proof elided · prova elidida)

```lean
theorem pot (p q : ℕ) : (2 : ℝ) ^ p * (2 : ℝ) ^ (-(q : ℤ)) = (2 : ℝ) ^ ((p : ℤ) - q) := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.ite_igual` (proof elided · prova elidida)

```lean
theorem ite_igual {c₁ c₂ : Prop} [Decidable c₁] [Decidable c₂] {x y v w : ℝ}
    (h : c₁ ↔ c₂) (hv : c₁ → x * v = y * w) :
    x * (if c₁ then v else 0) = y * (if c₂ then w else 0) := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.kms_nos_monomios` (proof elided · prova elidida)

> ★★★★ O ESTADO KMS EXISTE: em todos os pares de monômios, com `y = S_α S_β*`,
>     `2^{|β|}·ω(x·y) = 2^{|α|}·ω(y·x)`; é `ω(x·σ_{iβ}(y)) = ω(y·x)` em β = ln 2.

```lean
theorem kms_nos_monomios (x y : Mono) :
    (2 : ℝ) ^ y.2.length * estadoKMS (produto x y)
      = (2 : ℝ) ^ y.1.length * estadoKMS (produto y x) := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.o_espectro_modular` (proof elided · prova elidida)

> ★★★ O ESPECTRO MODULAR: os fatores `(1/2)^{|μ|−|ν|}` dos monômios são exatamente as potências
>     inteiras de `λ = 1/2`.

```lean
theorem o_espectro_modular :
    Set.range (fun m : Mono => ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length))
      = Set.range (fun k : ℤ => ((1 : ℝ) / 2) ^ k) := …
```

**theorem** `TGLExt.OTipoIIIDeCuntz.o_tipo_III_do_nome` (proof elided · prova elidida)

> ★★★★ O TIPO III DO NOME, NO QUE CABE.
>     (i) os operadores do Nome são uma família de Cuntz;
>     (ii) não há traço nela (todo funcional tracial anula o 1), nem representação em matrizes;
>     (iii) a condição KMS nos geradores só vale em β = ln 2;
>     (iv) o funcional `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` tem `ω(1) = 1` e é KMS em todos os monômios;
>     (v) o espectro modular é `{(1/2)ᵏ : k ∈ ℤ}`: `λ = e^{−ln 2} = 1/2`.

```lean
theorem o_tipo_III_do_nome :
    Nonempty (FamiliaDeCuntz (Module.End ℂ (ℕ → ℂ))) ∧
    (∀ τ : Module.End ℂ (ℕ → ℂ) →+ ℂ, (∀ x y, τ (x * y) = τ (y * x)) → τ 1 = 0) ∧
    (∀ n : ℕ, 0 < n → IsEmpty (FamiliaDeCuntz (Matrix (Fin n) (Fin n) ℂ))) ∧
    (∀ (A : Type) [Ring A] [Algebra ℂ A] (F : FamiliaDeCuntz A) (ω : A →ₗ[ℂ] ℂ) (β : ℝ),
        ω 1 = 1 → (∀ b, ω (F.Sa b * ((Real.exp (-β) : ℂ) • F.S b)) = ω (F.S b * F.Sa b)) →
        β = Real.log 2) ∧
    estadoKMS (some ([], [])) = 1 ∧
    (∀ x y : Mono, (2 : ℝ) ^ y.2.length * estadoKMS (produto x y)
      = (2 : ℝ) ^ y.1.length * estadoKMS (produto y x)) ∧
    Set.range (fun m : Mono => ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length))
      = Set.range (fun k : ℤ => ((1 : ℝ) / 2) ^ k) := …
```

### `TGLExt.OTomitaDeCadaEstado` · v421 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTomitaDeCadaEstado.lean)

> # Tomita de CADA estado fiel, sem teorema espectral: `S_ψ`, `Δ_ψ = S_ψ* S̄_ψ`, `Sp(Δ_ψ)`, e o
> # invariante intrínseco de Connes `S(M) = ⋂_ψ Sp(Δ_ψ)`
>
> Sobre `OFechoDeVonNeumann` (o bicomutante). Para uma álgebra de von Neumann qualquer `A ⊆ B(E)`
> e um vetor `ξ` de `E`, o operador de Tomita e o operador modular de `ψ(x) = ⟨ξ, xξ⟩` são dados só
> com operadores limitados e gráficos; a fechabilidade pede `ξ` separador, e a univocidade de `Δ_ψ`
> pede `ξ` separador e cíclico. Com `A` em forma padrão, todo estado normal fiel de `A` é um tal `ψ`,
> com `ξ` cíclico e separador [KNOWN: Haagerup, 1975]:
>
> * `grafoS A ξ = {(xξ, x*ξ) : x ∈ A}`: o operador de Tomita `S_ψ`;
> * `grafoAdj A ξ`: o gráfico do adjunto antilinear `S_ψ*` (pela definição de adjunto, sem
>   decomposição polar);
> * `grafoModular A ξ`: o gráfico de `Δ_ψ = S_ψ* S̄_ψ` (`S̄_ψ` = fecho do gráfico);
> * `espectroDe A ξ = Sp(Δ_ψ)`: os `z` sem resolvente limitado (`R(Δ − z) = 1`, `(Δ − z)R = 1`);
> * `invarianteS A = ⋂_ξ Sp(Δ_ξ)`: sobre os `ξ` cíclicos e separadores; com `A` em forma padrão
>   é o invariante `S(A)` de Connes [KNOWN: Connes, 1973].
>
> ## O que se prova (tudo geral, para qualquer álgebra de von Neumann)
>
> 1. ★★★★ `o_operador_de_tomita_e_fechavel`: se `ξ` é separador, `S_ψ` é fechável (o fecho do
>    gráfico é um gráfico). Usa o bicomutante: `ξ` separador para `A` é cíclico para `A′`
>    (`ciclico_para_o_comutante`), e `A′ξ` está no domínio de `S_ψ*` (`comutante_no_adjunto`).
> 2. ★★★★ `o_modular_e_funcao`: com `ξ` cíclico e separador, `Δ_ψ` é um operador (unívoco).
> 3. ★★★ `positividade`: `⟨Δη, η⟩ = ‖S̄η‖² ≥ 0` no gráfico.
> 4. ★★★★ `autovetor_de_KMS`: um AUTO-OPERADOR KMS (`ψ(y x*) = z̄ ψ(x* y)` para todo `y`) dá um
>    autovetor `Δ_ψ(xξ) = z·xξ`; e um autovetor não nulo está no espectro
>    (`autovetor_no_espectro`). Em particular `1 ∈ Sp(Δ_ψ)` (`um_no_espectro`).
> 5. ★★★★ `o_criterio_dos_autooperadores` (critério de Weyl, sem teorema espectral): se para todo
>    `ε > 0` há `x ∈ A` com `‖xξ‖ = 1` e `|⟨y*ξ, x*ξ⟩ − λ⟨xξ, yξ⟩| ≤ ε(‖yξ‖ + ‖y*ξ‖)` para todo
>    `y ∈ A`, então `λ ∈ Sp(Δ_ψ)`.
> 6. ★★★★ `zero_no_espectro`: se `‖xξ‖²/‖x*ξ‖²` é ilimitado em `A`, então `0 ∈ Sp(Δ_ψ)`.
>
> 7. ★★★★ O auto-operador aproximado só depende do estado (`autooperador_so_depende_do_estado`),
>    passa por isometrias do comutante (`autooperador_pelo_comutante`) e pela órbita unitária
>    (`autooperador_transportado`: `x ↦ u x u*` para `uξ`, com `u ∈ A` unitário). O exato,
>    `(x*ξ, λ·xξ)` no gráfico de `S*`, passa ainda por um `k ∈ A` auto-adjunto que comuta com `x`
>    (`adjunto_pela_densidade`: o estado `ψ(k · k)`).
>
> ## O que fica aberto
>
> [OPEN] O cociclo de Radon–Nikodym `(Dψ : Dω)_t = Δ_{ψ,ω}^{it} Δ_ω^{−it}` não é construído: ele
> pede as potências imaginárias de um operador ilimitado (teorema de Stone, cálculo funcional
> ilimitado), fora da Mathlib. O item 5 é uma condição suficiente para `λ ∈ Sp(Δ_ψ)` que fala só
> de `A` e de `ξ`; a necessidade dela não é provada aqui.

**def** `TGLExt.OTomitaDeCadaEstado.Separador`

> `ξ` é separador: `x ∈ A`, `xξ = 0` ⇒ `x = 0` (o estado `ψ` é fiel).

```lean
def Separador (ξ : E) : Prop := ∀ x ∈ A, x ξ = 0 → x = 0
```

**def** `TGLExt.OTomitaDeCadaEstado.Ciclico`

> `ξ` é cíclico: só `0` é ortogonal a `Aξ`.

```lean
def Ciclico (ξ : E) : Prop := ∀ η : E, (∀ x ∈ A, ⟪η, x ξ⟫_ℂ = 0) → η = 0
```

**def** `TGLExt.OTomitaDeCadaEstado.grafoS`

> O gráfico do operador de Tomita `S_ψ : xξ ↦ x*ξ`.

```lean
def grafoS (ξ : E) : Set (E × E) := {p | ∃ x ∈ A, p = (x ξ, star x ξ)}
```

**def** `TGLExt.OTomitaDeCadaEstado.grafoAdj`

> O gráfico do adjunto antilinear `S_ψ*`: `(η, θ)` com `⟨S(xξ), η⟩ = ⟨θ, xξ⟩` para todo `x`.

```lean
def grafoAdj (ξ : E) : Set (E × E) := {q | ∀ x ∈ A, ⟪star x ξ, q.1⟫_ℂ = ⟪q.2, x ξ⟫_ℂ}
```

**def** `TGLExt.OTomitaDeCadaEstado.grafoModular`

> ★ O gráfico do OPERADOR MODULAR `Δ_ψ = S_ψ* S̄_ψ`.

```lean
def grafoModular (ξ : E) : Set (E × E) :=
  {p | ∃ θ : E, (p.1, θ) ∈ closure (grafoS A ξ) ∧ (θ, p.2) ∈ grafoAdj A ξ}
```

**def** `TGLExt.OTomitaDeCadaEstado.Resolvente`

> `z` tem resolvente limitado: `R` com `(Δ − z)R = 1` e `R(Δ − z) = 1`.

```lean
def Resolvente (ξ : E) (z : ℂ) : Prop :=
  ∃ R : E →L[ℂ] E, (∀ v, (R v, z • R v + v) ∈ grafoModular A ξ) ∧
    ∀ p ∈ grafoModular A ξ, R (p.2 - z • p.1) = p.1
```

**def** `TGLExt.OTomitaDeCadaEstado.espectroDe`

> ★ O ESPECTRO MODULAR `Sp(Δ_ψ)` do estado `ψ = ⟨ξ, ·ξ⟩`.

```lean
def espectroDe (ξ : E) : Set ℂ := {z | ¬ Resolvente A ξ z}
```

**def** `TGLExt.OTomitaDeCadaEstado.invarianteS`

> ★★ `invarianteS A = ⋂_ξ Sp(Δ_ξ)`, sobre os vetores cíclicos e separadores `ξ` de `E`. Com `A`
>     em forma padrão, eles dão todos os estados normais fiéis e o conjunto é o invariante `S(A)`
>     de Connes [KNOWN: Haagerup, 1975; Connes, 1973].

```lean
def invarianteS : Set ℂ :=
  {z | ∀ ξ : E, Ciclico A ξ → Separador A ξ → z ∈ espectroDe A ξ}
```

**def** `TGLExt.OTomitaDeCadaEstado.AutooperadorAproximado`

> Um auto-operador aproximado de razão `λ` e erro `ε`.

```lean
def AutooperadorAproximado (ξ : E) (l ε : ℝ) (x : E →L[ℂ] E) : Prop :=
  x ∈ A ∧ ‖x ξ‖ = 1 ∧ ∀ y ∈ A,
    ‖⟪star y ξ, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, y ξ⟫_ℂ‖ ≤ ε * (‖y ξ‖ + ‖star y ξ‖)
```

**theorem** `TGLExt.OTomitaDeCadaEstado.inner_star_esq` (proof elided · prova elidida)

```lean
theorem inner_star_esq (x : E →L[ℂ] E) (u w : E) : ⟪star x u, w⟫_ℂ = ⟪u, x w⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.inner_star_dir` (proof elided · prova elidida)

```lean
theorem inner_star_dir (x : E →L[ℂ] E) (u w : E) : ⟪u, star x w⟫_ℂ = ⟪x u, w⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.adjunta_no_fecho` (proof elided · prova elidida)

> ★★★ A relação de adjunto passa ao fecho: `⟨S̄a, θ⟩ = ⟨ζ, a⟩` para `(a, S̄a)` no fecho do
>     gráfico e `(θ, ζ)` no gráfico do adjunto.

```lean
theorem adjunta_no_fecho {ξ : E} {p q : E × E} (hp : p ∈ closure (grafoS A ξ))
    (hq : q ∈ grafoAdj A ξ) : ⟪p.2, q.1⟫_ℂ = ⟪q.2, p.1⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.positividade` (proof elided · prova elidida)

> ★★★ POSITIVIDADE: no gráfico de `Δ`, `⟨θ, θ⟩ = ⟨Δη, η⟩` com `θ = S̄η`.

```lean
theorem positividade {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) :
    ∃ θ : E, (p.1, θ) ∈ closure (grafoS A ξ) ∧ ⟪θ, θ⟫_ℂ = ⟪p.2, p.1⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.comutante_no_adjunto` (proof elided · prova elidida)

> `A′ξ` está no domínio do adjunto: `(y′ξ, y′*ξ)` está no gráfico de `S*`.

```lean
theorem comutante_no_adjunto {ξ : E} {y : E →L[ℂ] E} (hy : y ∈ A.commutant) :
    (y ξ, star y ξ) ∈ grafoAdj A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.ciclico_para_o_comutante` (proof elided · prova elidida)

> ★★★★ Um vetor separador para `A` é cíclico para `A′` (pelo bicomutante).

```lean
theorem ciclico_para_o_comutante {ξ : E} (hs : Separador A ξ) :
    fechoOrbita A.commutant.toStarSubalgebra ξ = ⊤ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.o_operador_de_tomita_e_fechavel` (proof elided · prova elidida)

> ★★★★ O OPERADOR DE TOMITA DE TODO ESTADO FIEL É FECHÁVEL: se `(0, ζ)` está no fecho do
>     gráfico de `S_ψ`, então `ζ = 0`.

```lean
theorem o_operador_de_tomita_e_fechavel {ξ : E} (hs : Separador A ξ) {ζ : E}
    (h : ((0 : E), ζ) ∈ closure (grafoS A ξ)) : ζ = 0 := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.fecho_sub` (proof elided · prova elidida)

> O fecho do gráfico de `S` é fechado para a diferença.

```lean
theorem fecho_sub {ξ : E} {p q : E × E} (hp : p ∈ closure (grafoS A ξ))
    (hq : q ∈ closure (grafoS A ξ)) : p - q ∈ closure (grafoS A ξ) := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.o_modular_e_funcao` (proof elided · prova elidida)

> ★★★★ `Δ_ψ` É UM OPERADOR: com `ξ` cíclico e separador, o gráfico de `Δ_ψ` é unívoco.

```lean
theorem o_modular_e_funcao {ξ : E} (hc : Ciclico A ξ) (hs : Separador A ξ) {η ζ₁ ζ₂ : E}
    (h₁ : (η, ζ₁) ∈ grafoModular A ξ) (h₂ : (η, ζ₂) ∈ grafoModular A ξ) : ζ₁ = ζ₂ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.autovetor_no_espectro` (proof elided · prova elidida)

> ★★★ Um autovetor não nulo de `Δ_ψ` dá um ponto do espectro.

```lean
theorem autovetor_no_espectro {ξ η : E} {z : ℂ} (h : (η, z • η) ∈ grafoModular A ξ)
    (hη : η ≠ 0) : z ∈ espectroDe A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.vetor_no_grafo` (proof elided · prova elidida)

> `ξ` é autovetor de `Δ_ψ` com autovalor `1`.

```lean
theorem vetor_no_grafo (ξ : E) : (ξ, (1 : ℂ) • ξ) ∈ grafoModular A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.um_no_espectro` (proof elided · prova elidida)

> ★★★ `1 ∈ Sp(Δ_ψ)`.

```lean
theorem um_no_espectro {ξ : E} (hξ : ξ ≠ 0) : (1 : ℂ) ∈ espectroDe A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.nao_nulo` (proof elided · prova elidida)

> Um vetor separador não é nulo (num espaço não trivial).

```lean
theorem nao_nulo {ξ : E} (hs : Separador A ξ) {v : E} (hv : v ≠ 0) : ξ ≠ 0 := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.autovetor_de_KMS` (proof elided · prova elidida)

> ★★★★ AUTO-OPERADOR KMS ⇒ AUTOVETOR: se `ψ(y x*) = z̄·ψ(x* y)` para todo `y ∈ A`, então
>     `Δ_ψ(xξ) = z·xξ`.

```lean
theorem autovetor_de_KMS {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {z : ℂ}
    (h : ∀ y ∈ A, ⟪ξ, (y * star x) ξ⟫_ℂ = starRingEnd ℂ z * ⟪ξ, (star x * y) ξ⟫_ℂ) :
    (x ξ, z • x ξ) ∈ grafoModular A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.adj_smul_real` (proof elided · prova elidida)

> O gráfico do adjunto é estável por escalares reais.

```lean
theorem adj_smul_real {ξ θ ζ : E} (h : (θ, ζ) ∈ grafoAdj A ξ) (r : ℝ) :
    ((r : ℂ) • θ, (r : ℂ) • ζ) ∈ grafoAdj A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.autooperador_exato` (proof elided · prova elidida)

> ★★★ Se `x ∈ A`, `‖xξ‖ = 1` e `(x*ξ, λ·xξ)` está no gráfico de `S*` (auto-operador exato,
>     normalizado), então `x` é auto-operador aproximado de razão `λ` para todo erro `ε ≥ 0`.

```lean
theorem autooperador_exato {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {l : ℝ} (hn : ‖x ξ‖ = 1)
    (h : (star x ξ, (l : ℂ) • x ξ) ∈ grafoAdj A ξ) {ε : ℝ} (hε : 0 ≤ ε) :
    AutooperadorAproximado A ξ l ε x := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.o_criterio_dos_autooperadores` (proof elided · prova elidida)

> ★★★★ O CRITÉRIO DOS AUTO-OPERADORES (Weyl, sem teorema espectral): se para todo `ε > 0` há
>     um auto-operador aproximado de razão `λ` (real) e erro `ε`, então `λ ∈ Sp(Δ_ψ)`.

```lean
theorem o_criterio_dos_autooperadores {ξ : E} {l : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado A ξ l ε x) :
    (l : ℂ) ∈ espectroDe A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.zero_no_espectro` (proof elided · prova elidida)

> ★★★★ O ZERO: se `‖xξ‖² / ‖x*ξ‖²` é ilimitado em `A`, então `0 ∈ Sp(Δ_ψ)`.

```lean
theorem zero_no_espectro {ξ : E}
    (h : ∀ C : ℝ, ∃ x ∈ A, C * ‖star x ξ‖ ^ 2 < ‖x ξ‖ ^ 2) : (0 : ℂ) ∈ espectroDe A ξ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.norma_da_isometria` (proof elided · prova elidida)

> Uma isometria (`u*u = 1`) preserva a norma.

```lean
theorem norma_da_isometria {u : E →L[ℂ] E} (h : star u * u = 1) (v : E) : ‖u v‖ = ‖v‖ := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.autooperador_so_depende_do_estado` (proof elided · prova elidida)

> ★★★ O AUTO-OPERADOR SÓ DEPENDE DO ESTADO: se `⟨aξ, bξ⟩ = ⟨aη, bη⟩` para todos `a, b ∈ A`
>     (o mesmo estado), os auto-operadores aproximados de `ξ` são os de `η`.

```lean
theorem autooperador_so_depende_do_estado {ξ η : E}
    (h : ∀ a ∈ A, ∀ b ∈ A, ⟪a ξ, b ξ⟫_ℂ = ⟪a η, b η⟫_ℂ) {l ε : ℝ} {x : E →L[ℂ] E}
    (hx : AutooperadorAproximado A ξ l ε x) : AutooperadorAproximado A η l ε x := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.autooperador_pelo_comutante` (proof elided · prova elidida)

> ★★★ Uma isometria do comutante não muda o estado: para `w ∈ A′` com `w*w = 1`, os
>     auto-operadores de `ξ` são os de `wξ`.

```lean
theorem autooperador_pelo_comutante {ξ : E} {w : E →L[ℂ] E} (hw : w ∈ A.commutant)
    (hw1 : star w * w = 1) {l ε : ℝ} {x : E →L[ℂ] E}
    (hx : AutooperadorAproximado A ξ l ε x) : AutooperadorAproximado A (w ξ) l ε x := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.autooperador_transportado` (proof elided · prova elidida)

> ★★★★ TRANSPORTE UNITÁRIO: se `x` é auto-operador de razão `λ` e erro `ε` para `ξ`, e
>     `u ∈ A` é unitário, então `u x u*` é auto-operador de razão `λ` e erro `ε` para `uξ` (o
>     estado `ψ ∘ Ad u*`).

```lean
theorem autooperador_transportado {ξ : E} {u : E →L[ℂ] E} (hu : u ∈ A)
    (hu1 : star u * u = 1) (hu2 : u * star u = 1) {l ε : ℝ} {x : E →L[ℂ] E}
    (hx : AutooperadorAproximado A ξ l ε x) :
    AutooperadorAproximado A (u ξ) l ε (u * x * star u) := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.adjunto_pela_densidade` (proof elided · prova elidida)

> ★★★ TRANSPORTE POR UM OPERADOR QUE COMUTA: se `(x*ξ, λ·xξ)` está no gráfico de `S*` de `ξ`
>     e `k ∈ A` é auto-adjunto e comuta com `x`, então `(x*(kξ), λ·x(kξ))` está no gráfico de
>     `S*` de `kξ` (o estado `ψ(k · k)`).

```lean
theorem adjunto_pela_densidade {ξ : E} {x k : E →L[ℂ] E} {l : ℝ} (hk : k ∈ A)
    (hks : star k = k) (hxk : k * x = x * k)
    (h : (star x ξ, (l : ℂ) • x ξ) ∈ grafoAdj A ξ) :
    (star x (k ξ), (l : ℂ) • x (k ξ)) ∈ grafoAdj A (k ξ) := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.autooperador_normalizado` (proof elided · prova elidida)

> ★★★ Um auto-operador exato não nulo, normalizado, é auto-operador aproximado de todo erro.

```lean
theorem autooperador_normalizado {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {l : ℝ}
    (h : (star x ξ, (l : ℂ) • x ξ) ∈ grafoAdj A ξ) (hne : x ξ ≠ 0) {ε : ℝ} (hε : 0 ≤ ε) :
    AutooperadorAproximado A ξ l ε (((‖x ξ‖⁻¹ : ℝ) : ℂ) • x) := …
```

**theorem** `TGLExt.OTomitaDeCadaEstado.o_tomita_de_cada_estado` (proof elided · prova elidida)

> ★★★★ TOMITA DE CADA ESTADO FIEL, SEM TEOREMA ESPECTRAL: com `E` não nulo, para todo vetor
>     cíclico e separador `ξ` de uma álgebra de von Neumann `A`,
>     (i) `S_ψ` é fechável; (ii) `Δ_ψ = S_ψ* S̄_ψ` é unívoco; (iii) `1 ∈ Sp(Δ_ψ)`;
>     (iv) auto-operadores aproximados de razão `λ` para todo erro `ε > 0` põem `λ` no espectro;
>     (v) razão `‖xξ‖/‖x*ξ‖` ilimitada põe `0` no espectro.

```lean
theorem o_tomita_de_cada_estado {ξ : E} (hc : Ciclico A ξ) (hs : Separador A ξ) {v : E}
    (hv : v ≠ 0) :
    (∀ ζ : E, ((0 : E), ζ) ∈ closure (grafoS A ξ) → ζ = 0) ∧
    (∀ η ζ₁ ζ₂ : E, (η, ζ₁) ∈ grafoModular A ξ → (η, ζ₂) ∈ grafoModular A ξ → ζ₁ = ζ₂) ∧
    (1 : ℂ) ∈ espectroDe A ξ ∧
    (∀ l : ℝ, (∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado A ξ l ε x) →
      (l : ℂ) ∈ espectroDe A ξ) ∧
    ((∀ C : ℝ, ∃ x ∈ A, C * ‖star x ξ‖ ^ 2 < ‖x ξ‖ ^ 2) → (0 : ℂ) ∈ espectroDe A ξ) := …
```

### `TGLExt.OTomitaDeCuntz` · v421 · 74 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTomitaDeCuntz.lean)

> # O operador de Tomita na GNS de Cuntz: `S̄ = J Δ^{1/2}`, `U_{−t}` nos autoespaços de `Δ`,
> # `Sp(Δ) = {0} ∪ {2ᵏ}` e `λ = 1/2`
>
> Com o vácuo
> separador (`OVacuoSeparadorDeCuntz`), o cálculo funcional do calibre (`OCalculoDoCalibre`) e a
> conjugação `J` (`OConjugacaoModularDeCuntz`), aqui se monta o operador modular do par `(M, Ω)`
> SEM o teorema espectral ilimitado: `Δ` é dado pela sua transformada limitada
>
>   `T = (1 + Δ)^{−1/2} = t(N)`,  `B = Δ^{1/2}(1 + Δ)^{−1/2} = b(N)`,
>   `t_k = (1 + 2^{−k})^{−1/2}`,  `b_k = 2^{−k/2} t_k`,  `t² + b² = 1`,
>
> e o gráfico de `Δ^{1/2}` é `{(Tη, Bη) : η ∈ H}`. É a forma de von Neumann de dar um operador
> autoadjunto positivo ilimitado por dois operadores limitados que comutam.
>
> ## O que se prova
>
> 1. ★★★★ O FECHO DO OPERADOR DE TOMITA (`o_fecho_do_operador_de_tomita`): o fecho do gráfico de
>    `S : xΩ ↦ x*Ω` (`x` na ⋆-álgebra de Cuntz) é exatamente o gráfico de `J Δ^{1/2}`,
>    `{(Tη, J Bη)}`, isto é, `S̄ = J Δ^{1/2}`, com `J` e o gráfico de `Δ^{1/2}` explícitos [REAL]; a
>    unicidade da decomposição polar é [KNOWN] e não é tipada aqui.
> 2. ★★★★ O MESMO VALE COM `x ∈ M` (`o_operador_de_tomita_de_M`): para todo `x` no fecho de von
>    Neumann, `(xΩ, x*Ω)` está no gráfico de `J Δ^{1/2}`; o fecho do operador de Tomita de
>    `(M, Ω)` é o mesmo. Usa o bicomutante (aproximação fraca) e a identidade de componentes
>    `P_{−k}(x*Ω) = J(2^{−k/2} P_k xΩ)`.
> 3. ★★★★ O GRUPO MODULAR É O CALIBRE (`o_grupo_modular_e_o_calibre`): os autoespaços `H_k` do
>    calibre são autoespaços de `Δ` com autovalor `2^{−k}`, e `U_{−t} ξ = (2^{−k})^{it} ξ` neles
>    [REAL]; lê-se `Δ^{it} = U_{−t}` (`Δ^{it}` não é definido à parte). E `U_{−t}` é o ÚNICO operador limitado com essa ação
>    (`o_grupo_modular_e_unico`). `Δ^{1/2}` é simétrico e positivo no gráfico.
> 4. ★★★★ O ESPECTRO MODULAR (`o_espectro_modular_de_cuntz`): com `Sp(Δ)` definido pelo resolvente
>    `(1 + Δ)^{−1} = T²` (`espectroModular`), `Sp(Δ) = {0} ∪ {2ᵏ : k ∈ ℤ}` [REAL]; a equivalência com o
>    espectro de `Δ` como operador ilimitado é [KNOWN].
> 5. ★★★★ `λ = 1/2` (`o_lambda_e_meio`): o único `0 < q < 1` com `Sp(Δ) ∖ {0} = {qᵏ}` é `1/2`.
>
> ## Parede
>
> O invariante de Connes `S(M) = ⋂_φ Sp(Δ_φ)` percorre TODOS os estados normais fiéis `φ` de `M`; o
> operador de Tomita é tipado aqui para `ω`, cujo `Δ_ω` o calibre diagonaliza. A igualdade
> `S(M) = Sp(Δ_ω)`, que usa o cociclo de Radon–Nikodym `(Dφ : Dω)_t` e a fatorialidade do
> centralizador, é [KNOWN: Connes, 1973, cap. 3]. `HipoteseDeConnes S` é a igualdade
> `S = espectroModular` para um conjunto `S`; o invariante `S(M)`, o tipo III_½ de `M` e a igualdade
> `J M J = M′` não são tipados aqui [OPEN]. Em `OCentralizadorDeCuntz`, o centralizador de `ω` é um
> fator e o espectro de Connes é `Γ(σ^ω) = ℤ·ln 2` [REAL], e a igualdade se reduz ao teorema geral
> de Connes, que liga `S(M)` a `Γ` em todo fator de tipo III (`HipoteseDeConnesGeral`) [KNOWN].

**def** `TGLExt.OTomitaDeCuntz.dR`

> `d_k = 2^{−k/2}`: o autovalor de `Δ^{1/2}` no autoespaço `H_k` do calibre.

```lean
noncomputable def dR (k : ℤ) : ℝ := Real.sqrt 2 ^ (-k)
```

**theorem** `TGLExt.OTomitaDeCuntz.dR_pos` (proof elided · prova elidida)

```lean
theorem dR_pos (k : ℤ) : 0 < dR k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.dR_quadrado` (proof elided · prova elidida)

```lean
theorem dR_quadrado (k : ℤ) : dR k * dR k = (2 : ℝ) ^ (-k) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.peso_dR` (proof elided · prova elidida)

```lean
theorem peso_dR (m : Mono) : peso m * dR (lag m) = 1 := …
```

**def** `TGLExt.OTomitaDeCuntz.tR`

> `t_k = (1 + d_k²)^{−1/2}`.

```lean
noncomputable def tR (k : ℤ) : ℝ := (Real.sqrt (1 + dR k * dR k))⁻¹
```

**def** `TGLExt.OTomitaDeCuntz.bR`

> `b_k = d_k t_k`.

```lean
noncomputable def bR (k : ℤ) : ℝ := dR k * tR k
```

**theorem** `TGLExt.OTomitaDeCuntz.um_mais_pos` (proof elided · prova elidida)

```lean
theorem um_mais_pos (k : ℤ) : 0 < 1 + dR k * dR k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.tR_pos` (proof elided · prova elidida)

```lean
theorem tR_pos (k : ℤ) : 0 < tR k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.bR_pos` (proof elided · prova elidida)

```lean
theorem bR_pos (k : ℤ) : 0 < bR k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.tR_sq` (proof elided · prova elidida)

```lean
theorem tR_sq (k : ℤ) : tR k * tR k * (1 + dR k * dR k) = 1 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.tR_bR` (proof elided · prova elidida)

```lean
theorem tR_bR (k : ℤ) : tR k * tR k + bR k * bR k = 1 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.tR_le` (proof elided · prova elidida)

```lean
theorem tR_le (k : ℤ) : tR k ≤ 1 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.bR_le` (proof elided · prova elidida)

```lean
theorem bR_le (k : ℤ) : bR k ≤ 1 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.escalar_T` (proof elided · prova elidida)

> `t(t + b d) = 1`.

```lean
theorem escalar_T (k : ℤ) : tR k * (tR k + bR k * dR k) = 1 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.escalar_B` (proof elided · prova elidida)

> `b(t + b d) = d`.

```lean
theorem escalar_B (k : ℤ) : bR k * (tR k + bR k * dR k) = dR k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.limitada_real` (proof elided · prova elidida)

```lean
theorem limitada_real {f : ℤ → ℝ} (h0 : ∀ k, 0 ≤ f k) (h1 : ∀ k, f k ≤ 1) :
    Limitada (fun k => ((f k : ℝ) : ℂ)) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.limT` (proof elided · prova elidida)

```lean
theorem limT : Limitada (fun k => ((tR k : ℝ) : ℂ)) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.limB` (proof elided · prova elidida)

```lean
theorem limB : Limitada (fun k => ((bR k : ℝ) : ℂ)) := …
```

**def** `TGLExt.OTomitaDeCuntz.T`

> ★ `T = (1 + Δ)^{−1/2}`.

```lean
noncomputable def T : HGNS →L[ℂ] HGNS := diag (fun k => ((tR k : ℝ) : ℂ))
```

**def** `TGLExt.OTomitaDeCuntz.B`

> ★ `B = Δ^{1/2}(1 + Δ)^{−1/2}`.

```lean
noncomputable def B : HGNS →L[ℂ] HGNS := diag (fun k => ((bR k : ℝ) : ℂ))
```

**theorem** `TGLExt.OTomitaDeCuntz.T_vec` (proof elided · prova elidida)

```lean
theorem T_vec (m : Mono) : T (vec m) = ((tR (lag m) : ℝ) : ℂ) • vec m := …
```

**theorem** `TGLExt.OTomitaDeCuntz.B_vec` (proof elided · prova elidida)

```lean
theorem B_vec (m : Mono) : B (vec m) = ((bR (lag m) : ℝ) : ℂ) • vec m := …
```

**theorem** `TGLExt.OTomitaDeCuntz.P_T` (proof elided · prova elidida)

```lean
theorem P_T (k : ℤ) (u : HGNS) : P k (T u) = ((tR k : ℝ) : ℂ) • P k u := …
```

**theorem** `TGLExt.OTomitaDeCuntz.P_B` (proof elided · prova elidida)

```lean
theorem P_B (k : ℤ) (u : HGNS) : P k (B u) = ((bR k : ℝ) : ℂ) • P k u := …
```

**theorem** `TGLExt.OTomitaDeCuntz.TT_BB` (proof elided · prova elidida)

> `T² + B² = 1`.

```lean
theorem TT_BB : T * T + B * B = 1 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.TT_BB_apply` (proof elided · prova elidida)

```lean
theorem TT_BB_apply (u : HGNS) : T (T u) + B (B u) = u := …
```

**theorem** `TGLExt.OTomitaDeCuntz.T_comuta_B` (proof elided · prova elidida)

```lean
theorem T_comuta_B : T * B = B * T := …
```

**theorem** `TGLExt.OTomitaDeCuntz.inner_T` (proof elided · prova elidida)

```lean
theorem inner_T (u w : HGNS) : ⟪T u, w⟫_ℂ = ⟪u, T w⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCuntz.inner_B` (proof elided · prova elidida)

```lean
theorem inner_B (u w : HGNS) : ⟪B u, w⟫_ℂ = ⟪u, B w⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCuntz.T_injetivo` (proof elided · prova elidida)

> `T` é injetivo: o gráfico de `Δ^{1/2}` é gráfico de um operador.

```lean
theorem T_injetivo {η η' : HGNS} (h : T η = T η') : η = η' := …
```

**def** `TGLExt.OTomitaDeCuntz.grafoDelta`

> O gráfico de `Δ^{1/2}`: `{(Tη, Bη)}`.

```lean
def grafoDelta : Set (HGNS × HGNS) := Set.range fun η => (T η, B η)
```

**def** `TGLExt.OTomitaDeCuntz.grafoJDelta`

> O gráfico de `J Δ^{1/2}`: `{(Tη, J Bη)}`.

```lean
def grafoJDelta : Set (HGNS × HGNS) := Set.range fun η => (T η, J (B η))
```

**def** `TGLExt.OTomitaDeCuntz.grafoTomita`

> O gráfico do operador de Tomita `xΩ ↦ x*Ω`, com `x` em `A`.

```lean
def grafoTomita (A : Set (HGNS →L[ℂ] HGNS)) : Set (HGNS × HGNS) :=
  {p | ∃ x ∈ A, p = (x vacuo, star x vacuo)}
```

**theorem** `TGLExt.OTomitaDeCuntz.Delta_meia_simetrica` (proof elided · prova elidida)

> `Δ^{1/2}` é simétrico no gráfico: `⟨Tη, Bη'⟩ = ⟨Bη, Tη'⟩`.

```lean
theorem Delta_meia_simetrica (η η' : HGNS) : ⟪T η, B η'⟫_ℂ = ⟪B η, T η'⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCuntz.Delta_meia_positiva` (proof elided · prova elidida)

> `Δ^{1/2}` é positivo no gráfico: `⟨Tη, Bη⟩ ≥ 0`.

```lean
theorem Delta_meia_positiva (η : HGNS) : 0 ≤ ⟪T η, B η⟫_ℂ := …
```

**theorem** `TGLExt.OTomitaDeCuntz.tomita_alg` (proof elided · prova elidida)

> Cada `(xΩ, x*Ω)`, `x` na ⋆-álgebra de Cuntz, está no gráfico de `J Δ^{1/2}`.

```lean
theorem tomita_alg {x : HGNS →L[ℂ] HGNS} (hx : x ∈ algCuntz) :
    ∃ η : HGNS, T η = x vacuo ∧ J (B η) = star x vacuo := …
```

**theorem** `TGLExt.OTomitaDeCuntz.psi_phi` (proof elided · prova elidida)

> `Ψ(ξ, ζ) = Tξ + B Jζ` inverte `η ↦ (Tη, J Bη)`.

```lean
theorem psi_phi (η : HGNS) : T (T η) + B (J (J (B η))) = η := …
```

**theorem** `TGLExt.OTomitaDeCuntz.phi_continua` (proof elided · prova elidida)

```lean
theorem phi_continua : Continuous (fun η : HGNS => (T η, J (B η))) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.grafoJDelta_fechado` (proof elided · prova elidida)

> ★★★ O gráfico de `J Δ^{1/2}` é fechado.

```lean
theorem grafoJDelta_fechado : IsClosed grafoJDelta := …
```

**theorem** `TGLExt.OTomitaDeCuntz.emb_denso` (proof elided · prova elidida)

```lean
theorem emb_denso : Dense (Set.range emb) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.grafo_emb` (proof elided · prova elidida)

> A imagem de uma combinação finita está no gráfico de Tomita.

```lean
theorem grafo_emb (q : Mono →₀ ℂ) :
    (T (emb q), J (B (emb q))) ∈ grafoTomita (algCuntz : Set (HGNS →L[ℂ] HGNS)) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.o_fecho_do_operador_de_tomita` (proof elided · prova elidida)

> ★★★★ O FECHO DO OPERADOR DE TOMITA É `J Δ^{1/2}`: o fecho do gráfico de `xΩ ↦ x*Ω`
>     (`x` na ⋆-álgebra de Cuntz) é o gráfico de `J Δ^{1/2}`.

```lean
theorem o_fecho_do_operador_de_tomita :
    closure (grafoTomita (algCuntz : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta := …
```

**theorem** `TGLExt.OTomitaDeCuntz.componente_alg` (proof elided · prova elidida)

> A identidade de componentes na ⋆-álgebra: `P_{−k}(x*Ω) = J(d_k P_k xΩ)`.

```lean
theorem componente_alg {y : HGNS →L[ℂ] HGNS} (hy : y ∈ algCuntz) (k : ℤ) :
    P (-k) (star y vacuo) = J (((dR k : ℝ) : ℂ) • P k (y vacuo)) := …
```

**def** `TGLExt.OTomitaDeCuntz.defeito`

> O defeito fraco da identidade de componentes.

```lean
noncomputable def defeito (k : ℤ) (v : HGNS) (x : HGNS →L[ℂ] HGNS) : ℂ :=
  ⟪vacuo, x (P (-k) v)⟫_ℂ - ((dR k : ℝ) : ℂ) * ⟪P k (J v), x vacuo⟫_ℂ
```

**theorem** `TGLExt.OTomitaDeCuntz.defeito_alg` (proof elided · prova elidida)

```lean
theorem defeito_alg {y : HGNS →L[ℂ] HGNS} (hy : y ∈ algCuntz) (k : ℤ) (v : HGNS) :
    defeito k v y = 0 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.defeito_M` (proof elided · prova elidida)

> ★★★ O defeito some em todo o fecho `M` (aproximação fraca do bicomutante).

```lean
theorem defeito_M {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) (k : ℤ) (v : HGNS) : defeito k v x = 0 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.componente_M` (proof elided · prova elidida)

> ★★★ A identidade de componentes em `M`: `P_{−k}(x*Ω) = J(d_k P_k xΩ)`.

```lean
theorem componente_M {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) (k : ℤ) :
    P (-k) (star x vacuo) = J (((dR k : ℝ) : ℂ) • P k (x vacuo)) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.componente_J` (proof elided · prova elidida)

```lean
theorem componente_J {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) (k : ℤ) :
    P k (J (star x vacuo)) = ((dR k : ℝ) : ℂ) • P k (x vacuo) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.tomita_M` (proof elided · prova elidida)

> ★★★★ O OPERADOR DE TOMITA DE `(M, Ω)` ESTÁ EM `J Δ^{1/2}`: para todo `x ∈ M`, existe `η`
>     com `Tη = xΩ` e `J Bη = x*Ω`.

```lean
theorem tomita_M {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) :
    ∃ η : HGNS, T η = x vacuo ∧ J (B η) = star x vacuo := …
```

**theorem** `TGLExt.OTomitaDeCuntz.o_operador_de_tomita_de_M` (proof elided · prova elidida)

> ★★★★ O fecho do operador de Tomita de `(M, Ω)` é o mesmo `J Δ^{1/2}`.

```lean
theorem o_operador_de_tomita_de_M :
    closure (grafoTomita (M : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta := …
```

**theorem** `TGLExt.OTomitaDeCuntz.diag_comuta_P` (proof elided · prova elidida)

```lean
theorem diag_comuta_P {f : ℤ → ℂ} (hf : Limitada f) (k : ℤ) : diag f * P k = P k * diag f := …
```

**theorem** `TGLExt.OTomitaDeCuntz.diag_autoespaco` (proof elided · prova elidida)

> Num autoespaço `H_k`, `f(N)` age como `f(k)`.

```lean
theorem diag_autoespaco {f : ℤ → ℂ} (hf : Limitada f) {k : ℤ} {ξ : HGNS} (hξ : P k ξ = ξ) :
    diag f ξ = f k • ξ := …
```

**theorem** `TGLExt.OTomitaDeCuntz.autovetor_Delta` (proof elided · prova elidida)

> ★★★ Os autoespaços do calibre são autoespaços de `Δ^{1/2}`: `(ξ, d_k ξ)` está no gráfico.

```lean
theorem autovetor_Delta {k : ℤ} {ξ : HGNS} (hξ : P k ξ = ξ) :
    (ξ, ((dR k : ℝ) : ℂ) • ξ) ∈ grafoDelta := …
```

**theorem** `TGLExt.OTomitaDeCuntz.log_dR` (proof elided · prova elidida)

```lean
theorem log_dR (k : ℤ) : Real.log (dR k * dR k) = -(k : ℝ) * Real.log 2 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.o_grupo_modular_e_o_calibre` (proof elided · prova elidida)

> ★★★★ O GRUPO MODULAR É O CALIBRE: em cada autoespaço `H_k` (autovalor `2^{−k}` de `Δ`),
>     `U_{−t} ξ = (2^{−k})^{it} ξ` [REAL]. Lê-se `Δ^{it} = U_{−t}`; `Δ^{it}` não é definido à parte.

```lean
theorem o_grupo_modular_e_o_calibre {k : ℤ} {ξ : HGNS} (hξ : P k ξ = ξ) (t : ℝ) :
    (ξ, ((dR k : ℝ) : ℂ) • ξ) ∈ grafoDelta ∧
    U (-t) ξ = Complex.exp (((t * Real.log (dR k * dR k) : ℝ) : ℂ) * Complex.I) • ξ := …
```

**theorem** `TGLExt.OTomitaDeCuntz.o_grupo_modular_e_unico` (proof elided · prova elidida)

> ★★★★ `U_{−t}` É O ÚNICO operador limitado que age como `(2^{−k})^{it}` em cada `H_k`.

```lean
theorem o_grupo_modular_e_unico (t : ℝ) (V : HGNS →L[ℂ] HGNS)
    (hV : ∀ (k : ℤ) (ξ : HGNS), P k ξ = ξ →
      V ξ = Complex.exp (((t * Real.log (dR k * dR k) : ℝ) : ℂ) * Complex.I) • ξ) :
    V = U (-t) := …
```

**def** `TGLExt.OTomitaDeCuntz.rR`

> `r_k = (1 + 2^{−k})^{−1}`, os autovalores do resolvente `(1 + Δ)^{−1}`.

```lean
noncomputable def rR (k : ℤ) : ℝ := (1 + (2 : ℝ) ^ (-k))⁻¹
```

**theorem** `TGLExt.OTomitaDeCuntz.dois_pos` (proof elided · prova elidida)

```lean
theorem dois_pos (k : ℤ) : 0 < (2 : ℝ) ^ k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.rR_pos` (proof elided · prova elidida)

```lean
theorem rR_pos (k : ℤ) : 0 < rR k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.rR_le` (proof elided · prova elidida)

```lean
theorem rR_le (k : ℤ) : rR k ≤ (2 : ℝ) ^ k := …
```

**theorem** `TGLExt.OTomitaDeCuntz.um_menos_rR` (proof elided · prova elidida)

```lean
theorem um_menos_rR (k : ℤ) : 0 ≤ 1 - rR k ∧ 1 - rR k ≤ (2 : ℝ) ^ (-k) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.metade_pow` (proof elided · prova elidida)

```lean
theorem metade_pow (n : ℕ) : (2 : ℝ) ^ (-(n : ℤ)) = (1 / 2 : ℝ) ^ n := …
```

**theorem** `TGLExt.OTomitaDeCuntz.resolvente_eq` (proof elided · prova elidida)

> O resolvente `(1 + Δ)^{−1} = T²`.

```lean
theorem resolvente_eq : T * T = diag (fun k => ((rR k : ℝ) : ℂ)) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.limR` (proof elided · prova elidida)

```lean
theorem limR : Limitada (fun k => ((rR k : ℝ) : ℂ)) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.fecho_r` (proof elided · prova elidida)

> O fecho dos autovalores do resolvente: `{r_k} ∪ {0, 1}`.

```lean
theorem fecho_r :
    closure (Set.range (fun k => ((rR k : ℝ) : ℂ))) =
      Set.range (fun k => ((rR k : ℝ) : ℂ)) ∪ {0, 1} := …
```

**def** `TGLExt.OTomitaDeCuntz.espectroModular`

> ★ Definição de `Sp(Δ)` pelo resolvente: `{z ≠ −1 : (1 + z)^{−1} ∈ σ(T²)}`, com
>     `T² = (1 + Δ)^{−1}`. A equivalência com o espectro de `Δ` como operador ilimitado é [KNOWN].

```lean
def espectroModular : Set ℂ := {z | z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (T * T)}
```

**def** `TGLExt.OTomitaDeCuntz.potDois`

> As potências `2ᵏ` como números complexos.

```lean
noncomputable def potDois (k : ℤ) : ℂ := (((2 : ℝ) ^ k : ℝ) : ℂ)
```

**theorem** `TGLExt.OTomitaDeCuntz.o_espectro_modular_de_cuntz` (proof elided · prova elidida)

> ★★★★ O ESPECTRO MODULAR DE CUNTZ: `Sp(Δ) = {0} ∪ {2ᵏ : k ∈ ℤ}`.

```lean
theorem o_espectro_modular_de_cuntz : espectroModular = {0} ∪ Set.range potDois := …
```

**theorem** `TGLExt.OTomitaDeCuntz.potDois_ne` (proof elided · prova elidida)

```lean
theorem potDois_ne (k : ℤ) : potDois k ≠ 0 := …
```

**theorem** `TGLExt.OTomitaDeCuntz.espectro_sem_zero` (proof elided · prova elidida)

```lean
theorem espectro_sem_zero : espectroModular \ {0} = Set.range potDois := …
```

**theorem** `TGLExt.OTomitaDeCuntz.o_lambda_e_meio` (proof elided · prova elidida)

> ★★★★ `λ = 1/2`: o único `0 < q < 1` com `Sp(Δ) ∖ {0} = {qᵏ}` é `q = 1/2`; e `1/2` serve.

```lean
theorem o_lambda_e_meio (q : ℝ) (hq0 : 0 < q) (hq1 : q < 1) :
    espectroModular \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2 := …
```

**def** `TGLExt.OTomitaDeCuntz.HipoteseDeConnes`

> A igualdade `S = espectroModular`, para um conjunto `S ⊆ ℂ`. Leitura: `S = S(M)`, com
>     `S(M) = Sp(Δ_ω)` quando o centralizador de `ω` é fator [KNOWN: Connes, 1973, cap. 3], o que
>     `o_centralizador_e_fator` (em `OCentralizadorDeCuntz`) dá para este `ω`, e com `Δ_ω` igual ao `Δ`
>     daqui pela unicidade da decomposição polar [KNOWN]; `S(M) = ⋂_φ Sp(Δ_φ)` percorre todos os
>     estados normais fiéis `φ` de `M` e não é tipado aqui [OPEN]; a inclusão `S(M) ⊆ Sp(Δ_ω)` vem da
>     definição (o vácuo é separador, `ω` é normal e fiel) [KNOWN].

```lean
def HipoteseDeConnes (S : Set ℂ) : Prop := S = espectroModular
```

**theorem** `TGLExt.OTomitaDeCuntz.o_tipo_III_meio_dado_connes` (proof elided · prova elidida)

> Para um conjunto `S ⊆ ℂ` com `S = espectroModular`: `S = {0} ∪ {2ᵏ}` e, para `q ∈ (0, 1)`,
>     `S ∖ {0} = {qᵏ} ⇔ q = 1/2` [REAL]. O invariante `S(M)` e o tipo III não são tipados aqui [OPEN].

```lean
theorem o_tipo_III_meio_dado_connes (S : Set ℂ) (hS : HipoteseDeConnes S) :
    S = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (S \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := …
```

**theorem** `TGLExt.OTomitaDeCuntz.o_tomita_de_cuntz` (proof elided · prova elidida)

> ★★★★ O operador de Tomita de `(M, Ω)` na GNS de Cuntz, em dimensão infinita [REAL]:
>     (i) o vácuo é separador para `M`;
>     (ii) `J` é involução antiunitária, `JΩ = Ω`, e `J M J ⊆ M′`;
>     (iii) o fecho do operador de Tomita (na ⋆-álgebra e em `M`) é `J Δ^{1/2}`, com `Δ^{1/2}` dado
>          pela transformada limitada `(T, B)`, `T² + B² = 1`;
>     (iv) em cada autoespaço do calibre `U_{−t}` age como `(2^{−k})^{it}` (lê-se `Δ^{it} = U_{−t}`);
>     (v) `Sp(Δ) = {0} ∪ {2ᵏ}` e `λ = 1/2`.

```lean
theorem o_tomita_de_cuntz :
    (∀ X ∈ M, X vacuo = 0 → X = 0) ∧
    (∀ u w : HGNS, ⟪J u, J w⟫_ℂ = ⟪w, u⟫_ℂ) ∧ (∀ u, J (J u) = u) ∧ J vacuo = vacuo ∧
    (∀ x ∈ M, conjJ x ∈ M.commutant) ∧
    T * T + B * B = 1 ∧
    closure (grafoTomita (algCuntz : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta ∧
    closure (grafoTomita (M : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta ∧
    (∀ (k : ℤ) (ξ : HGNS) (t : ℝ), P k ξ = ξ →
      U (-t) ξ = Complex.exp (((t * Real.log (dR k * dR k) : ℝ) : ℂ) * Complex.I) • ξ) ∧
    espectroModular = {0} ∪ Set.range potDois ∧
    (∀ q : ℝ, 0 < q → q < 1 →
      (espectroModular \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2)) := …
```

### `TGLExt.OTracoDaSolucao` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTracoDaSolucao.lean)

**theorem** `TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move` (proof elided · prova elidida)

> O traço de uma solução da equação mestra é constante em `[0, ∞)`.

```lean
theorem o_traco_de_uma_solucao_nao_se_move {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao H L σ) (t : ℝ) (ht : 0 ≤ t) : trace (σ t) = trace (σ 0) := …
```

### `TGLExt.OTracoNuloTendeAZero` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTracoNuloTendeAZero.lean)

**theorem** `TGLExt.OTracoNuloTendeAZero.o_traco_nulo_tende_a_zero` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos, sem esconderijo: uma solução de traço inicial nulo tende a
>     zero, entrada a entrada.

```lean
theorem o_traco_nulo_tende_a_zero {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao H L σ) (h0 : trace (σ 0) = 0) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop (𝓝 0) := …
```

