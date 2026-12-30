<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 182 of 224 · parte 182 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_181.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_183.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ACotaDoCocicloNoResolvente` · v421 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaDoCocicloNoResolvente.lean)

> # A parede do cociclo lida no domínio: o invariante de Connes de Cuntz pelos resolventes
>
> Sobre `AFronteiraEODominio`, `OGrupoModularPeloResolvente` e `OInvarianteDeConnesDeCuntz`.
> `R_ψ = (1 + Δ_ψ)⁻¹` é o resolvente do estado `ψ = ⟨ξ, ·ξ⟩` de `M`, `ξ` cíclico e separador.
>
> ## O que se prova SEM CONDIÇÃO
>
> 1. ★★★★ `o_espectro_do_resolvente_do_vacuo`: `σ(R_ω) = {0} ∪ {(1 + z)⁻¹ : z ∈ {0} ∪ {2ᵏ}}`,
>    isto é `{0, 1} ∪ {1/(1 + 2ᵏ)}`: o espectro modular do vácuo lido num operador LIMITADO.
> 2. ★★★★ `o_grupo_modular_de_cada_estado_de_cuntz`: para todo `ξ` cíclico e separador há uma
>    família unitária `U_t`, com `U_0 = 1` e `U_{s+t} = U_s U_t`, fortemente contínua, que comuta
>    com `R_ψ`; o enunciado não diz qual, e a família constante `U_t = 1` também o cumpre. A prova
>    usa `U_t = grupoModular` (`Δ_ψ^{it}`), que cumpre `U_t (g(R)η) = h_t(R)η` (`o_grupo_na_janela`).
> 3. ★★★ `o_resolvente_no_vacuo` e `o_resolvente_fora_do_vacuo`: `1/(1 + 2ᵏ) ∈ σ(R_ψ)` no vácuo e
>    nos vetores `w u k Ω`, com `k ∈ M` auto-adjunto tal que `k S_{μ₀} = c S_{μ₀}` (`c ≠ 0` real),
>    `u ∈ M` unitário e `w ∈ M′` isometria.
>
> ## A parede, em teorema
>
> `HipoteseDoResolvente`: para todo estado fiel `ψ` e todo `k`, `1/(1 + 2ᵏ) ∈ σ(R_ψ)`, uma
> afirmação sobre o espectro de um operador LIMITADO (o da Mathlib).
> * ★★★★ `o_cociclo_da_o_resolvente`: `HipoteseDoCociclo` implica `HipoteseDoResolvente`;
> * ★★★★ `a_parede_no_resolvente_e_exata`: `HipoteseDoResolvente ⟺ S(M) = {0} ∪ {2ᵏ}`;
> * ★★★★ `o_tipo_III_meio_dado_o_resolvente`: com ela, `S(M) = {0} ∪ {2ᵏ}` e `λ = 1/2`.
>
> [OPEN]: `HipoteseDoResolvente` e `HipoteseDoCociclo` não são provadas. A rota da literatura pede o
> teorema de Tomita para cada `ψ` (`U_t M U_t* = M`) e o cociclo de Connes `(Dψ : Dω)_t ∈ M` (via a
> matriz 2×2; Connes 1973), que transporta os pontos `2ᵏ` de `Sp(Δ_ω)` para `Sp(Δ_ψ)`.

**def** `TGLExt.ACotaDoCocicloNoResolvente.leitura`

> A leitura do espectro modular no resolvente: `z ↦ (1 + z)⁻¹`.

```lean
noncomputable def leitura (z : ℂ) : ℂ := (1 + z)⁻¹
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.potDois_ne` (proof elided · prova elidida)

```lean
theorem potDois_ne (k : ℤ) : potDois k ≠ -1 := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.zero_ne` (proof elided · prova elidida)

```lean
theorem zero_ne : (0 : ℂ) ≠ -1 := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.leitura_tende_a_zero` (proof elided · prova elidida)

> `1/(1 + 2ⁿ) → 0`.

```lean
theorem leitura_tende_a_zero :
    Tendsto (fun n : ℕ => leitura (potDois n)) atTop (𝓝 0) := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.o_espectro_do_resolvente_do_vacuo` (proof elided · prova elidida)

> ★★★★ O ESPECTRO DO RESOLVENTE DO VÁCUO: `σ(R_ω) = {0} ∪ {(1 + z)⁻¹ : z ∈ {0} ∪ {2ᵏ}}`.

```lean
theorem o_espectro_do_resolvente_do_vacuo :
    spectrum ℂ (resolvente M vacuo) = {0} ∪ leitura '' ({0} ∪ Set.range potDois) := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.o_resolvente_no_vacuo` (proof elided · prova elidida)

> ★★★ `1/(1 + 2ᵏ) ∈ σ(R_ω)`.

```lean
theorem o_resolvente_no_vacuo (k : ℤ) : leitura (potDois k) ∈ spectrum ℂ (resolvente M vacuo) := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.o_resolvente_fora_do_vacuo` (proof elided · prova elidida)

> ★★★ `1/(1 + 2ᵏ) ∈ σ(R_ψ)` para `ξ = w u k Ω`, `ψ = ω(k u* · u k)`, com `k ∈ M` auto-adjunto,
>     `k S_{μ₀} = c S_{μ₀}` (`c ≠ 0` real), `u ∈ M` unitário e `w ∈ M′` isometria.

```lean
theorem o_resolvente_fora_do_vacuo {k u w : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hks : star k = k)
    {μ0 : List Bool} {c : ℝ} (hc : c ≠ 0) (hkμ : k * Sw μ0 = (c : ℂ) • Sw μ0)
    (hu : u ∈ M) (hu1 : star u * u = 1) (hu2 : u * star u = 1)
    (hw : w ∈ M.commutant) (hw1 : star w * w = 1) (j : ℤ) :
    leitura (potDois j) ∈ spectrum ℂ (resolvente M (w (u (k vacuo)))) := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.o_grupo_modular_de_cada_estado_de_cuntz` (proof elided · prova elidida)

> ★★★★ Para todo `ξ` cíclico e separador de `M` há uma família `U_t` unitária, com `U_0 = 1`,
>     `U_{s+t} = U_s U_t`, `U_t* = U_{−t}`, fortemente contínua, que comuta com o resolvente. A
>     testemunha da prova é `grupoModular` (`Δ_ψ^{it}`, ver `o_grupo_na_janela`); o enunciado não
>     inclui essa identidade, e a família constante `U_t = 1` também o satisfaz.

```lean
theorem o_grupo_modular_de_cada_estado_de_cuntz {ξ : HGNS} (hc : Ciclico M ξ)
    (hs : Separador M ξ) :
    ∃ U : ℝ → (HGNS →L[ℂ] HGNS),
      U 0 = 1 ∧ (∀ s t, U (s + t) = U s * U t) ∧
      (∀ t, star (U t) * U t = 1 ∧ star (U t) = U (-t) ∧ U t * star (U t) = 1) ∧
      (∀ v, Continuous fun t : ℝ => U t v) ∧
      (∀ t, resolvente M ξ * U t = U t * resolvente M ξ) := …
```

**def** `TGLExt.ACotaDoCocicloNoResolvente.HipoteseDoResolvente`

> [OPEN] PAREDE (no domínio), hipótese não provada: todo estado normal fiel `ψ = ⟨ξ, ·ξ⟩` de `M` tem `1/(1 + 2ᵏ)` no
>     espectro do seu resolvente LIMITADO `R_ψ = (1 + Δ_ψ)⁻¹`, para todo `k ∈ ℤ`.

```lean
def HipoteseDoResolvente : Prop :=
  ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ∀ k : ℤ,
    leitura (potDois k) ∈ spectrum ℂ (resolvente M ξ)
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.o_cociclo_da_o_resolvente` (proof elided · prova elidida)

> ★★★★ O COCICLO DÁ O RESOLVENTE: a `HipoteseDoCociclo` (auto-operadores) implica a
>     `HipoteseDoResolvente` (espectro limitado).

```lean
theorem o_cociclo_da_o_resolvente (h : HipoteseDoCociclo) : HipoteseDoResolvente := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.a_parede_no_resolvente_e_exata` (proof elided · prova elidida)

> ★★★★ A PAREDE NO RESOLVENTE É EXATA: ela vale se e só se `S(M) = {0} ∪ {2ᵏ}`.

```lean
theorem a_parede_no_resolvente_e_exata :
    HipoteseDoResolvente ↔ invarianteS M = {0} ∪ Set.range potDois := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.o_tipo_III_meio_dado_o_resolvente` (proof elided · prova elidida)

> ★★★★ O TIPO III_½ DADO O RESOLVENTE: com a `HipoteseDoResolvente`, `S(M) = {0} ∪ {2ᵏ}` e
>     o único `λ ∈ (0, 1)` com `S(M) ∖ {0} = {λᵏ}` é `1/2`.

```lean
theorem o_tipo_III_meio_dado_o_resolvente (h : HipoteseDoResolvente) :
    invarianteS M = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := …
```

**theorem** `TGLExt.ACotaDoCocicloNoResolvente.a_cota_do_cociclo_no_resolvente` (proof elided · prova elidida)

> ★★★★ A PAREDE DO COCICLO NO DOMÍNIO:
>     (i) `σ(R_ω) = {0} ∪ {(1 + z)⁻¹ : z ∈ Sp(Δ_ω)}` para o vácuo;
>     (ii) `z ∈ S(M)` se e só se, para todo `ξ` cíclico e separador, `z ≠ −1` e
>     `(1 + z)⁻¹ ∈ σ(R_ψ)`;
>     (iii) para todo `ξ` cíclico e separador há um grupo unitário fortemente contínuo a um
>     parâmetro que comuta com `R_ψ` (a prova usa `grupoModular`);
>     (iv) `HipoteseDoCociclo → HipoteseDoResolvente`, e
>     `HipoteseDoResolvente ⟺ S(M) = {0} ∪ {2ᵏ}`.

```lean
theorem a_cota_do_cociclo_no_resolvente :
    spectrum ℂ (resolvente M vacuo) = {0} ∪ leitura '' ({0} ∪ Set.range potDois) ∧
    invarianteS M = {z | ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ →
      z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente M ξ)} ∧
    (∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ∃ U : ℝ → (HGNS →L[ℂ] HGNS),
      U 0 = 1 ∧ (∀ s t, U (s + t) = U s * U t) ∧
      (∀ t, star (U t) * U t = 1 ∧ star (U t) = U (-t) ∧ U t * star (U t) = 1) ∧
      (∀ v, Continuous fun t : ℝ => U t v) ∧
      (∀ t, resolvente M ξ * U t = U t * resolvente M ξ)) ∧
    (HipoteseDoCociclo → HipoteseDoResolvente) ∧
    (HipoteseDoResolvente ↔ invarianteS M = {0} ∪ Set.range potDois) := …
```

### `TGLExt.ACotaDosEstadosCanonicosNaoExiste` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaDosEstadosCanonicosNaoExiste.lean)

> # A cota polinomial dos estados do decisor canônico, como está escrita, não existe
>
> `TGLExt.ODAGDaEliminacao` define a condição
> `CotaPolinomialDosEstadosCompactadoCanonico`: um polinômio p tal que, para TODA fórmula crua f e
> TODA lista vs de letras, o estado de `iteraSuporteCompactado vs (inicialSuporteCanonico
> (paraCNF f))` tem tabela + raízes ≤ p(|fita de f|). Aqui ela é refutada.
>
> A família: `igualdadesCruas k`, as 2k cláusulas (¬x₂ᵢ ∨ x₂ᵢ₊₁) e (x₂ᵢ ∨ ¬x₂ᵢ₊₁), i < k, na fita
> crua. A fita tem (2k + 1)² + 1 símbolos, no máximo 9(k + 1)² + 1. Na lista das letras pares
> (x₀, x₂, …, x₂ₖ₋₂), `AsIgualdadesNaTabelaDoDecisor` dá pelo menos 2ᵏ nomes na tabela. Nenhum
> polinômio no tamanho da fita acompanha 2ᵏ.
>
> * `paraCNF_igualdadesCruas`: a CNF da fita é `igualdadesEm` com xᵢ = Nome 2i, yᵢ = Nome 2i + 1.
> * `fita_igualdadesCruas`: a fita da fórmula tem no máximo 9(k + 1)² símbolos.
> * ★ `nao_ha_cota_polinomial_dos_estados_canonicos : ¬ CotaPolinomialDosEstadosCompactadoCanonico`.
>
> Leitura: a condição quantifica sobre toda lista de letras; a ordem ruim já a derruba. O que
> segue aberto é outra questão: se há uma ordem escolhida em tempo polinomial que mantenha a
> tabela polinomial em toda fórmula (nas igualdades, x₀, y₀, x₁, y₁, … mantém). Uma tal ordem,
> executada na fita com relógio polinomial, daria `AFronteira`
> (`fronteiraDoCompactadoCanonico_e_fronteira`); nada aqui a fecha.

**def** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.parCru`

> O par de cláusulas da igualdade i: (¬x₂ᵢ ∨ x₂ᵢ₊₁) e (x₂ᵢ ∨ ¬x₂ᵢ₊₁).

```lean
def parCru (i : ℕ) : FormulaCrua :=
  [[(2 * i, false), (2 * i + 1, true)], [(2 * i, true), (2 * i + 1, false)]]
```

**def** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.igualdadesCruas`

> As k igualdades na fita crua.

```lean
def igualdadesCruas (k : ℕ) : FormulaCrua := (List.range k).flatMap parCru
```

**def** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.XC`

> A letra xᵢ na CNF da fita: o Nome 2i.

```lean
def XC (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesCruas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesCruas k)) (2 * i.val)
```

**def** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.YC`

> A letra yᵢ na CNF da fita: o Nome 2i + 1.

```lean
def YC (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesCruas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesCruas k)) (2 * i.val + 1)
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.flatMap_finRange` (proof elided · prova elidida)

```lean
theorem flatMap_finRange {β : Type} (k : ℕ) (h : ℕ → List β) :
    (List.finRange k).flatMap (fun i => h i.val) = (List.range k).flatMap h := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.paraCNF_igualdadesCruas` (proof elided · prova elidida)

> A CNF da fita é a das igualdades com xᵢ = Nome 2i e yᵢ = Nome 2i + 1.

```lean
theorem paraCNF_igualdadesCruas (k : ℕ) :
    paraCNF (igualdadesCruas k) = igualdadesEm (XC k) (YC k) := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.indice_par` (proof elided · prova elidida)

```lean
theorem indice_par (k : ℕ) (i : Fin k) : 2 * i.val + 1 < nomesDaFita (igualdadesCruas k) := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.XC_val` (proof elided · prova elidida)

```lean
theorem XC_val (k : ℕ) (i : Fin k) : (XC k i).val = 2 * i.val := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.YC_val` (proof elided · prova elidida)

```lean
theorem YC_val (k : ℕ) (i : Fin k) : (YC k i).val = 2 * i.val + 1 := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.XC_inj` (proof elided · prova elidida)

```lean
theorem XC_inj (k : ℕ) : Function.Injective (XC k) := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.YC_inj` (proof elided · prova elidida)

```lean
theorem YC_inj (k : ℕ) : Function.Injective (YC k) := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.XC_ne_YC` (proof elided · prova elidida)

```lean
theorem XC_ne_YC (k : ℕ) (i i' : Fin k) : XC k i ≠ YC k i' := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.igualdadesCruas_succ` (proof elided · prova elidida)

```lean
theorem igualdadesCruas_succ (k : ℕ) :
    igualdadesCruas (k + 1) = igualdadesCruas k ++ parCru k := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.fita_passo` (proof elided · prova elidida)

```lean
theorem fita_passo (k : ℕ) :
    (codificaFormula (igualdadesCruas k ++ parCru k)).length =
      (codificaFormula (igualdadesCruas k)).length + (8 * k + 8) := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.fita_igualdadesCruas` (proof elided · prova elidida)

> A fita da fórmula tem no máximo 9(k + 1)² símbolos.

```lean
theorem fita_igualdadesCruas (k : ℕ) :
    (codificaFormula (igualdadesCruas k)).length ≤ 9 * (k + 1) ^ 2 := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.fita_entrada` (proof elided · prova elidida)

```lean
theorem fita_entrada (k : ℕ) :
    (codificaSoFormula (igualdadesCruas k)).length ≤ 9 * (k + 1) ^ 2 + 1 := …
```

**theorem** `TGLExt.ACotaDosEstadosCanonicosNaoExiste.nao_ha_cota_polinomial_dos_estados_canonicos` (proof elided · prova elidida)

> ★ Nenhum polinômio no tamanho da fita limita os estados do decisor canônico e compactado
> para toda fórmula e toda lista de letras.

```lean
theorem nao_ha_cota_polinomial_dos_estados_canonicos :
    ¬ CotaPolinomialDosEstadosCompactadoCanonico := …
```

### `TGLExt.ACotaNosPrefixosNaoExiste` · v421 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaNosPrefixosNaoExiste.lean)

> # A cota das tabelas nos prefixos do decisor, na ordem natural, não existe
>
> `TGLExt.ODAGDaEliminacao` (namespace `TGLExt.CotaRealDaEliminacao`) escreve a condição do relógio
> não sobre toda lista de letras, mas só sobre os prefixos que o decisor percorre de fato,
> `(List.finRange (nomesDaFita f)).take k`, e só a tabela:
> `CotaPolinomialDasTabelasNosPrefixos`. Ela equivale à forma com raízes
> (`estados_prefixos_sse_tabelas`). Aqui ela é refutada.
>
> A família: `igualdadesSeparadas k`, as 2k cláusulas (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ), i < k, com
> xᵢ = Nome i e yᵢ = Nome k + i. A ordem natural do decisor elimina primeiro todas as x; no
> prefixo de comprimento k, `AsIgualdadesNaTabelaDoDecisor` dá pelo menos 2ᵏ nomes na tabela.
> A fita tem no máximo 9(k + 1)² + 1 símbolos.
>
> * `prefixo_do_decisor`: o prefixo k da ordem natural é a lista x₀, …, xₖ₋₁.
> * ★ `a_ordem_natural_guarda_dois_a_k_nomes`: no prefixo k, a tabela tem pelo menos 2ᵏ nomes.
> * ★ `nao_ha_cota_polinomial_das_tabelas_nos_prefixos : ¬ CotaPolinomialDasTabelasNosPrefixos`.
> * `nao_ha_cota_polinomial_dos_estados_nos_prefixos : ¬ CotaPolinomialDosEstadosNosPrefixos`.
>
> Leitura: o decisor `decideSuporteCompactadoCanonico` elimina na ordem dos Nomes da fita; nessa
> ordem, numa família 2-SAT, a tabela passa de todo polinômio no tamanho da fita. A ordem
> x₀, y₀, x₁, y₁, … resolveria essa família, mas o decisor não a escolhe. Uma ordem escolhida pela
> fórmula, em tempo polinomial, que mantenha a tabela polinomial em toda fórmula é outra
> condição, não tipada aqui; `AFronteira` segue aberta.

**def** `TGLExt.ACotaNosPrefixosNaoExiste.parSeparado`

> O par i: (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ), com xᵢ = Nome i e yᵢ = Nome k + i.

```lean
def parSeparado (k i : ℕ) : FormulaCrua :=
  [[(i, false), (k + i, true)], [(i, true), (k + i, false)]]
```

**def** `TGLExt.ACotaNosPrefixosNaoExiste.igualdadesSeparadas`

> As k igualdades com as x nos primeiros Nomes.

```lean
def igualdadesSeparadas (k : ℕ) : FormulaCrua := (List.range k).flatMap (parSeparado k)
```

**def** `TGLExt.ACotaNosPrefixosNaoExiste.XSep`

> A letra xᵢ na CNF da fita: o Nome i.

```lean
def XSep (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesSeparadas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesSeparadas k)) i.val
```

**def** `TGLExt.ACotaNosPrefixosNaoExiste.YSep`

> A letra yᵢ na CNF da fita: o Nome k + i.

```lean
def YSep (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesSeparadas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesSeparadas k)) (k + i.val)
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.flatMap_finRange_separado` (proof elided · prova elidida)

```lean
theorem flatMap_finRange_separado {β : Type} (k : ℕ) (h : ℕ → List β) :
    (List.finRange k).flatMap (fun i => h i.val) = (List.range k).flatMap h := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.paraCNF_igualdadesSeparadas` (proof elided · prova elidida)

> A CNF da fita é a das igualdades com xᵢ = Nome i e yᵢ = Nome k + i.

```lean
theorem paraCNF_igualdadesSeparadas (k : ℕ) :
    paraCNF (igualdadesSeparadas k) = igualdadesEm (XSep k) (YSep k) := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.indice_YSep` (proof elided · prova elidida)

```lean
theorem indice_YSep (k : ℕ) (i : Fin k) : k + i.val < nomesDaFita (igualdadesSeparadas k) := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.XSep_val` (proof elided · prova elidida)

```lean
theorem XSep_val (k : ℕ) (i : Fin k) : (XSep k i).val = i.val := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.YSep_val` (proof elided · prova elidida)

```lean
theorem YSep_val (k : ℕ) (i : Fin k) : (YSep k i).val = k + i.val := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.XSep_inj` (proof elided · prova elidida)

```lean
theorem XSep_inj (k : ℕ) : Function.Injective (XSep k) := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.YSep_inj` (proof elided · prova elidida)

```lean
theorem YSep_inj (k : ℕ) : Function.Injective (YSep k) := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.XSep_ne_YSep` (proof elided · prova elidida)

```lean
theorem XSep_ne_YSep (k : ℕ) (i i' : Fin k) : XSep k i ≠ YSep k i' := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.k_le_nomesSeparadas` (proof elided · prova elidida)

> Há pelo menos k Nomes na fita.

```lean
theorem k_le_nomesSeparadas (k : ℕ) : k ≤ nomesDaFita (igualdadesSeparadas k) := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.prefixo_do_decisor` (proof elided · prova elidida)

> O prefixo k da ordem natural do decisor é a lista x₀, …, xₖ₋₁.

```lean
theorem prefixo_do_decisor (k : ℕ) :
    (List.finRange (nomesDaFita (igualdadesSeparadas k))).take k =
      (List.finRange k).map (XSep k) := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.parcial_succ` (proof elided · prova elidida)

```lean
theorem parcial_succ (k j : ℕ) :
    (List.range (j + 1)).flatMap (parSeparado k) =
      (List.range j).flatMap (parSeparado k) ++ parSeparado k j := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.fita_passo_separado` (proof elided · prova elidida)

```lean
theorem fita_passo_separado (k j : ℕ) :
    (codificaFormula ((List.range j).flatMap (parSeparado k) ++ parSeparado k j)).length =
      (codificaFormula ((List.range j).flatMap (parSeparado k))).length + (4 * j + 2 * k + 6) := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.fita_parcial` (proof elided · prova elidida)

```lean
theorem fita_parcial (k j : ℕ) :
    (codificaFormula ((List.range j).flatMap (parSeparado k))).length ≤
      j * (2 * k + 6) + 2 * j ^ 2 + 1 := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.fita_entrada_separada` (proof elided · prova elidida)

> A fita de entrada da família tem no máximo 9(k + 1)² + 1 símbolos.

```lean
theorem fita_entrada_separada (k : ℕ) :
    (codificaSoFormula (igualdadesSeparadas k)).length ≤ 9 * (k + 1) ^ 2 + 1 := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.a_ordem_natural_guarda_dois_a_k_nomes` (proof elided · prova elidida)

> ★ No prefixo k da ordem natural, a tabela do decisor guarda pelo menos 2ᵏ nomes.

```lean
theorem a_ordem_natural_guarda_dois_a_k_nomes (k : ℕ) :
    2 ^ k ≤ (iteraSuporteCompactado
      ((List.finRange (nomesDaFita (igualdadesSeparadas k))).take k)
      (inicialSuporteCanonico (paraCNF (igualdadesSeparadas k)))).estado.tabela.length := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.nao_ha_cota_polinomial_das_tabelas_nos_prefixos` (proof elided · prova elidida)

> ★ Nenhum polinômio no tamanho da fita limita as tabelas nos prefixos do decisor.

```lean
theorem nao_ha_cota_polinomial_das_tabelas_nos_prefixos :
    ¬ CotaPolinomialDasTabelasNosPrefixos := …
```

**theorem** `TGLExt.ACotaNosPrefixosNaoExiste.nao_ha_cota_polinomial_dos_estados_nos_prefixos` (proof elided · prova elidida)

> A forma com tabela e raízes também cai.

```lean
theorem nao_ha_cota_polinomial_dos_estados_nos_prefixos :
    ¬ CotaPolinomialDosEstadosNosPrefixos := …
```

### `TGLExt.ACunhaErgodicaDaLuz` · v421 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACunhaErgodicaDaLuz.lean)

> # A cunha ergódica da luz física
>
> Sobre `OPrecoPorTermoDaLuz` (`CunhaErgodica`, `aCunhaDoFock`) e `F1Fecho394.CanonicalFockModularCoreInputR1`
> (`physicalFockCertificate`, o certificado de Fock da rede física da luz). Para todo relógio `N`,
> `lightH2 physicalFockCertificate N` habita o contrato H2 do par da luz física
> `(lightNet physicalFockCertificate, lightRealization physicalFockCertificate)`; daí `aCunhaDoFock` dá um habitante de
> `CunhaErgodica`: álgebra da cunha não abeliana, vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor fora do
> vácuo e sem operador próprio não escalar.

**theorem** `TGLExt.ACunhaErgodicaDaLuz.o_h2_da_luz_fisica_tem_habitante` (proof elided · prova elidida)

> Para todo relógio `N`, o contrato H2 do par da luz física tem habitante: `lightH2 physicalFockCertificate N`.

```lean
theorem o_h2_da_luz_fisica_tem_habitante (N : KillingNormalization) :
    Nonempty (ContratoH2 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N) := …
```

**def** `TGLExt.ACunhaErgodicaDaLuz.aCunhaDaLuz`

> A cunha ergódica da luz física: `aCunhaDoFock physicalFockCertificate`.

```lean
noncomputable def aCunhaDaLuz : CunhaErgodica :=
  aCunhaDoFock physicalFockCertificate
```

**theorem** `TGLExt.ACunhaErgodicaDaLuz.a_cunha_ergodica_tem_habitante` (proof elided · prova elidida)

> `CunhaErgodica` tem habitante: a cunha da luz física.

```lean
theorem a_cunha_ergodica_tem_habitante : Nonempty CunhaErgodica := …
```

### `TGLExt.ACurvaturaLidaEmPsi` · v421 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACurvaturaLidaEmPsi.lean)

> ## O traço

**def** `TGLExt.ACurvaturaLidaEmPsi.base`

> As direções coordenadas.

```lean
def base (k : Fin 4) : Coordinate4 := Pi.single k 1
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.a_caixa_e_a_divergencia` (proof elided · prova elidida)

> ★★ O MESMO `□`: `∂_k(√|g|·g^{kj}∂_jF) = √|g|·g^{ij}∇_i∇_jF`.

```lean
theorem a_caixa_e_a_divergencia {g : TensorField4} (hg : Metrica g) {F : Coordinate4 → ℝ}
    (hF : ContDiff ℝ ∞ F) (x : Coordinate4) :
    ∑ k, coordinatePartial (fun y => ∑ j, raiz g y * inversa g y k j * coordinatePartial F y j) x k
      = raiz g x * caixa g F x := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.prod_deriva` (proof elided · prova elidida)

> A regra do produto para `Re⟨u, w⟩`.

```lean
theorem prod_deriva {u w : Coordinate4 → H4 → ℂ} {x : Coordinate4} (hu : DifferentiableAt ℝ u x)
    (hw : DifferentiableAt ℝ w x) (k : Fin 4) :
    coordinatePartial (fun y => prod (u y) (w y)) x k
      = prod (d base k u x) (w x) + prod (u x) (d base k w x) := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.a_caixa_da_rigidez` (proof elided · prova elidida)

> ★★★ O `□` DA RIGIDEZ, com `O = 1`: `□(c − |Ψ|²/6) = −(1/3)·(⟨Ψ, □Ψ⟩ + g^{ij}⟨∂_iΨ, ∂_jΨ⟩)`.

```lean
theorem a_caixa_da_rigidez {q : Coordinate4 → Campos N m} (hq : ∀ i j, ContDiff ℝ ∞ fun x => (q x).e i j)
    (he : ∀ x, (q x).e.det ≠ 0) {g : TensorField4} (hge : g = metricaDe fun y => (q y).e)
    {Psi : Coordinate4 → H4 → ℂ} (hP : ContDiff ℝ ∞ Psi) (c : ℝ) (x : Coordinate4) :
    caixa g (fun y => c - 1 / 6 * prod (Psi y) (Psi y)) x
      = -(1 / 3) * (prod (Psi x) (AEquacaoDoCampoDaFronteira.onda base q Psi x)
          + ∑ i, ∑ j, inversa g x i j * prod (d base i Psi x) (d base j Psi x)) := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.contr_tensao` (proof elided · prova elidida)

```lean
theorem contr_tensao (G T : Entradas) : contr G (tensao G T) = 2 * quad G T := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.contr_soma` (proof elided · prova elidida)

```lean
theorem contr_soma {n : ℕ} (G : Tensor4) (T : Fin n → Tensor4) :
    contr G (∑ c, T c) = ∑ c, contr G (T c) := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.o_calibre_nao_tem_traco` (proof elided · prova elidida)

> ★★ EM QUATRO DIMENSÕES O CALIBRE NÃO TEM TRAÇO: nem o do modelo, nem o de `Φ`.

```lean
theorem o_calibre_nao_tem_traco {g : TensorField4} (hg : Metrica g) (q : Campos N m)
    (x : Coordinate4) :
    contr (inversa g x) (TCalibre q (g x) (inversa g x)) = 0 ∧
      contr (inversa g x) (TPhi q (g x) (inversa g x)) = 0 := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.o_traco_total` (proof elided · prova elidida)

> ★★ O traço do tensor de energia total.

```lean
theorem o_traco_total {g : TensorField4} (hg : Metrica g) (a : Acao m) (B : ℝ) (q : Campos N m)
    (x : Coordinate4) :
    contr (inversa g x) (TTotal a B q (g x) (inversa g x))
      = -contr (inversa g x) (higgs q) - 4 * a.V q.h - 2 * contr (inversa g x) (onda q)
        - 4 * (a.mPsi ^ 2 * prod q.Psi q.Psi + a.betatgl * media a.K q.Psi)
        + 4 * (B * (a.betatgl * modular a.betatgl q.w)) := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.a_equacao_de_Psi_lida` (proof elided · prova elidida)

> ★★ A equação de `Ψ`, com `O = 1`, lida em `Ψ`:
>     `⟨Ψ, □Ψ⟩ = m²|Ψ|² + (R/6)|Ψ|² + betatgl·⟨Ψ, KΨ⟩`.

```lean
theorem a_equacao_de_Psi_lida {a : Acao m} (hO : a.O = 1) (hK : a.K.IsHermitian)
    {q : Coordinate4 → Campos N m} (hq : Liso ∞ q) (he : ∀ x, (q x).e.det ≠ 0)
    {g : TensorField4} (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi) (x : Coordinate4) :
    prod (q x).Psi (AEquacaoDoCampoDaFronteira.onda base q (fun y => (q y).Psi) x)
      = a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + escalar g x / 6 * prod (q x).Psi (q x).Psi
        + a.betatgl * media a.K (q x).Psi := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.a_curvatura_lida` (proof elided · prova elidida)

> ★★★★ A CURVATURA LIDA EM `Ψ`: com `ξ = 1/6`, `O = 1`, `K` hermitiana e `A = 0`, se `Ψ` torna
>     estacionária a ação da densidade completa e a métrica torna estacionário o funcional `F·R + ℓ`,
>     então em todo ponto
>     `R = 2κ²·(m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ + ½|Dh|² + 2V − 2B·betatgl·ψ(w))`.

```lean
theorem a_curvatura_lida {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) (hdP : ∀ x μ, (q x).dPsi μ = d base μ (fun y => (q y).Psi) x)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi)
    (hs2 : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (x : Coordinate4) :
    escalar g x = 2 * a.kappa ^ 2 * (a.mPsi ^ 2 * prod (q x).Psi (q x).Psi
      + a.betatgl * media a.K (q x).Psi + 1 / 2 * contr (inversa g x) (higgs (q x))
      + 2 * a.V (q x).h - 2 * (B x * (a.betatgl * modular a.betatgl (q x).w))) := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.a_curvatura_e_betatgl_vezes_a_leitura` (proof elided · prova elidida)

> ★★★★ `R = 2κ²·betatgl·⟨Ψ, KΨ⟩`: nas condições de `a_curvatura_lida`, com `m = 0`, `dh = 0`,
>     `V(h) = 0` e `w = −1`. Leitura [INPUT]: `K` é uma matriz hermitiana qualquer; que ela seja o
>     gerador modular é entrada.

```lean
theorem a_curvatura_e_betatgl_vezes_a_leitura {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian) (hm : a.mPsi = 0)
    {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) (hdP : ∀ x μ, (q x).dPsi μ = d base μ (fun y => (q y).Psi) x)
    (hh : ∀ x, (q x).dh = 0) (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi)
    (hs2 : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (x : Coordinate4) :
    escalar g x = 2 * a.kappa ^ 2 * (a.betatgl * media a.K (q x).Psi) := …
```

**theorem** `TGLExt.ACurvaturaLidaEmPsi.com_Psi_constante_a_curvatura_some` (proof elided · prova elidida)

> PAREDE ★★★ COM `Ψ` CONSTANTE A CURVATURA SOME: nas mesmas condições (com massa qualquer), se
>     `dPsi = 0` em todo ponto e `Ψ ≠ 0` no ponto, as duas equações juntas obrigam `R = 0` e
>     `m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ = 0` nele. Com variações livres de `Ψ`, a constante de
>     `o_vacuo_da_fronteira` é nula nesse caso; o caso com um vínculo na ação, como `|Ψ| = 1`, está
>     em `OVinculoDaFronteira`.

```lean
theorem com_Psi_constante_a_curvatura_some {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) (hdP : ∀ x μ, (q x).dPsi μ = d base μ (fun y => (q y).Psi) x)
    (hh : ∀ x, (q x).dh = 0) (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi)
    (hs2 : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (h0 : ∀ x, (q x).dPsi = 0) (x : Coordinate4) (hx : (q x).Psi ≠ 0) :
    escalar g x = 0 ∧ a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + a.betatgl * media a.K (q x).Psi = 0 := …
```

