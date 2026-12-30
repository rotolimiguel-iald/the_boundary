<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 216 of 224 · parte 216 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_215.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_217.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OReconhecedorDoPomboNaFita` · v421 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OReconhecedorDoPomboNaFita.lean)

> # O reconhecedor do pombo na fita
>
> Uma máquina de Turing padrão (TM2), em tempo polinomial, recebe na fita só a fórmula,
> `codificaSoFormula f`, e escreve `codificaSaida (aceitaNoLaco f)`, em que
> `aceitaNoLaco f = true ↔ ∃ k, pomboCruo k = f`.
>
> * `o_passo_do_pombo_tem_maquina`: existe a TM2 de tempo polinomial do passo,
>   `codificaPomboSerial s ↦ codificaPomboSerial (passoPomboSerial s)`. É
>   `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_passo_dada_a_cauda` com a TM2 da cauda da fórmula de
>   `TGLExt.CaudaDaFormula`.
> * `o_reconhecedor_do_pombo_tem_maquina`: existe a TM2 de tempo polinomial
>   `codificaSoFormula f ↦ codificaSaida (aceitaNoLaco f)`: o estado inicial, com o valor proposto
>   de `k` de `TGLExt.ContadorProposto`, o laço do passo e a leitura do aceite.
> * `o_reconhecedor_do_pombo_na_fita`: existe `aceita : FormulaCrua → Bool` com TM2 de tempo
>   polinomial nessa entrada e nessa saída, tal que `aceita f = true ↔ ∃ k, pomboCruo k = f` e
>   `aceita f = true → decideSAT f = false`.
> * `o_reconhecedor_do_pombo_nao_move_a_fronteira`:
>   `AFronteiraForaDe (fun f => aceitaNoLaco f = true) ↔ AFronteira`. Uma TM2 de tempo polinomial
>   que escreva `decideSAT f` em toda fórmula que o reconhecedor não aceita existe se e só se
>   `AFronteira`.
>
> ## Parede
>
> O reconhecimento é por igualdade literal com `pomboCruo k`: uma fórmula do pombo com as variáveis
> renomeadas ou as cláusulas em outra ordem não é aceita, e `aceita f = false` não diz que `f` é
> satisfatível. É o reconhecimento de uma família de fórmulas, não um decisor de SAT; não é termo de
> `AFronteira`, que segue [OPEN], e não a move (`o_reconhecedor_do_pombo_nao_move_a_fronteira`).

**theorem** `TGLExt.OReconhecedorDoPomboNaFita.o_passo_do_pombo_tem_maquina` (proof elided · prova elidida)

> Existe a TM2 de tempo polinomial do passo, com `codificaPomboSerial` na entrada e na saída.

```lean
theorem o_passo_do_pombo_tem_maquina : Nonempty MaquinaDoPasso := …
```

**theorem** `TGLExt.OReconhecedorDoPomboNaFita.o_reconhecedor_do_pombo_tem_maquina` (proof elided · prova elidida)

> Existe a TM2 de tempo polinomial que leva `codificaSoFormula f` a
> `codificaSaida (aceitaNoLaco f)`.

```lean
theorem o_reconhecedor_do_pombo_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**theorem** `TGLExt.OReconhecedorDoPomboNaFita.o_reconhecedor_do_pombo_na_fita` (proof elided · prova elidida)

> O reconhecedor do pombo na fita: uma função `aceita` com TM2 de tempo polinomial, entrada
> `codificaSoFormula f` e saída `codificaSaida (aceita f)`, que vale `true` exatamente nas fórmulas
> `pomboCruo k`; nelas `decideSAT` é `false`.

```lean
theorem o_reconhecedor_do_pombo_na_fita :
    ∃ aceita : FormulaCrua → Bool,
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceita) ∧
        (∀ f, aceita f = true ↔ ∃ k, pomboCruo k = f) ∧
        (∀ f, aceita f = true → decideSAT f = false) := …
```

**theorem** `TGLExt.OReconhecedorDoPomboNaFita.o_reconhecedor_do_pombo_nao_move_a_fronteira` (proof elided · prova elidida)

> O reconhecedor na fita não move a fronteira: uma TM2 de tempo polinomial que escreva
> `decideSAT f` em toda fórmula `f` com `aceitaNoLaco f ≠ true` existe se e só se `AFronteira`.

```lean
theorem o_reconhecedor_do_pombo_nao_move_a_fronteira :
    AFronteiraForaDe (fun f => aceitaNoLaco f = true) ↔ AFronteira := …
```

### `TGLExt.OSemicirculoDeWigner` · v421 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSemicirculoDeWigner.lean)

> # O semicírculo de Wigner e a borda 2σ
>
> A Mathlib não tem a lei do semicírculo. Aqui se define a densidade e se provam os fatos que a borda
> de Wigner usa.
>
> `ρ_σ(x) = √(4σ² − x²) / (2πσ²)`. A raiz real é zero para argumento negativo, de modo que a fórmula
> já vale em toda a reta.
>
> ## O que se prova
>
> * `a_densidade_nao_e_negativa`; `fora_da_borda_e_zero` (`|x| ≥ 2σ`); `dentro_da_borda_e_positiva`.
> * ★★★ `o_suporte_e_a_borda`: `{x | ρ(x) > 0} = (−2σ, 2σ)`.
> * ★★★ `a_massa_e_um`: `∫_{−2σ}^{2σ} ρ = 1` (pela `integral_sqrt_one_sub_sq` da Mathlib e x = 2σt).
> * ★★ `a_media_e_zero`: `∫ x·ρ = 0`.
> * ★★★ `a_variancia_e_sigma_quadrado`: `∫ x²·ρ = σ²` (pela substituição x = sen θ e
>   `integral_sin_sq_mul_cos_sq`).
> * ★★★★ `a_borda_de_wigner_e_dois_sigma`: a borda do suporte é o dobro do desvio padrão, a densidade
>   se anula exatamente nas duas bordas, e a fase do espectro (seção 13 de `ALuzEOZeroModular`) cola
>   as duas bordas na volta.
>
> ## Os momentos
>
> * ★★★★ `os_momentos_sao_catalan`: `∫ x^{2k} ρ_σ = σ^{2k}·C_k` para todo k (C_k = número de
>   Catalan), por `J_{n+2} = (n+1)/(n+2)·J_n` com `J_n = ∫_{−π/2}^{π/2} senⁿ`.
> * ★★ `os_momentos_impares_sao_zero`.
> * ★★★ `o_segundo_momento_das_matrizes_de_sinais`: para toda matriz simétrica de sinais ±1 de
>   ordem N, `tr(X²) = N²`; a escala X/√N tem segundo momento 1 = σ²·C₁ em todo N.
> * ★★★★ `nenhum_espectro_finito_tem_os_momentos` (PAREDE em teorema): nenhuma lista finita de
>   autovalores tem todos os momentos do semicírculo. Se o maior |x| passa de 2, o átomo máximo
>   já supera C_N; se fica abaixo de 2, `(2k+1)(k+1)(x²/4)ᵏ → 0` contra `4ᵏ ≤ (2k+1)(k+1)C_k`.
>   Logo o semicírculo de Wigner não é o espectro de nenhuma matriz de ordem finita: só o limite
>   N → ∞ o atinge.
>
> ## A convergência
>
> Para a matriz simétrica de sinais ±1 (um sinal por par {i, j}, diagonal inclusive, medida
> uniforme), a convergência fraca, em probabilidade, da medida espectral empírica de X/√N ao
> semicírculo está em `TGLExt.ALeiDeWignerEmProbabilidade` (`a_medida_espectral_converge`). Outras
> distribuições das entradas e a convergência quase certa não estão tipadas [OPEN]; a lei geral de
> Wigner é [KNOWN] (Wigner, 1955 e 1958).

**def** `TGLExt.OSemicirculoDeWigner.semicirculo`

> A densidade do semicírculo de raio `2σ`.

```lean
noncomputable def semicirculo (σ x : ℝ) : ℝ := √(4 * σ ^ 2 - x ^ 2) / (2 * π * σ ^ 2)
```

**theorem** `TGLExt.OSemicirculoDeWigner.a_densidade_nao_e_negativa` (proof elided · prova elidida)

```lean
theorem a_densidade_nao_e_negativa (σ x : ℝ) : 0 ≤ semicirculo σ x := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.fora_da_borda_e_zero` (proof elided · prova elidida)

```lean
theorem fora_da_borda_e_zero (σ x : ℝ) (hσ : 0 ≤ σ) (hx : 2 * σ ≤ |x|) : semicirculo σ x = 0 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.dentro_da_borda_e_positiva` (proof elided · prova elidida)

```lean
theorem dentro_da_borda_e_positiva (σ x : ℝ) (hσ : 0 < σ) (hx : |x| < 2 * σ) :
    0 < semicirculo σ x := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.o_suporte_e_a_borda` (proof elided · prova elidida)

> ★★★ O SUPORTE É A BORDA: a densidade é positiva exatamente em `(−2σ, 2σ)`.

```lean
theorem o_suporte_e_a_borda (σ : ℝ) (hσ : 0 < σ) :
    {x | 0 < semicirculo σ x} = Set.Ioo (-(2 * σ)) (2 * σ) := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.integral_t2_sqrt` (proof elided · prova elidida)

```lean
theorem integral_t2_sqrt : ∫ x in (-1 : ℝ)..1, x ^ 2 * √(1 - x ^ 2) = π / 8 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.integral_da_raiz` (proof elided · prova elidida)

```lean
theorem integral_da_raiz (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), √(4 * σ ^ 2 - x ^ 2) = 2 * π * σ ^ 2 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.a_massa_e_um` (proof elided · prova elidida)

> ★★★ A MASSA É UM.

```lean
theorem a_massa_e_um (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), semicirculo σ x = 1 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.a_media_e_zero` (proof elided · prova elidida)

> ★★ A MÉDIA É ZERO.

```lean
theorem a_media_e_zero (σ : ℝ) : ∫ x in (-(2 * σ))..(2 * σ), x * semicirculo σ x = 0 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.integral_x2_raiz` (proof elided · prova elidida)

```lean
theorem integral_x2_raiz (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ 2 * √(4 * σ ^ 2 - x ^ 2) = 2 * π * σ ^ 4 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.a_variancia_e_sigma_quadrado` (proof elided · prova elidida)

> ★★★ A VARIÂNCIA É σ².

```lean
theorem a_variancia_e_sigma_quadrado (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ 2 * semicirculo σ x = σ ^ 2 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.a_borda_de_wigner_e_dois_sigma` (proof elided · prova elidida)

> ★★★★ A BORDA DE WIGNER É 2σ.
>     (i) a densidade é positiva exatamente em `(−2σ, 2σ)` e se anula nas duas bordas;
>     (ii) massa 1, média 0, variância σ²: a borda é o dobro do desvio padrão;
>     (iii) a fase do espectro cola as duas bordas na volta (o toro da seção 13).

```lean
theorem a_borda_de_wigner_e_dois_sigma (σ : ℝ) (hσ : 0 < σ) :
    {x | 0 < semicirculo σ x} = Set.Ioo (-(2 * σ)) (2 * σ) ∧
    semicirculo σ (-(2 * σ)) = 0 ∧ semicirculo σ (2 * σ) = 0 ∧
    ∫ x in (-(2 * σ))..(2 * σ), semicirculo σ x = 1 ∧
    ∫ x in (-(2 * σ))..(2 * σ), x * semicirculo σ x = 0 ∧
    ∫ x in (-(2 * σ))..(2 * σ), x ^ 2 * semicirculo σ x = σ ^ 2 ∧
    TGLExt.ALuzEOZeroModular.faseDoEspectro (-2 * σ) (2 * σ) (-2 * σ)
      = TGLExt.ALuzEOZeroModular.faseDoEspectro (-2 * σ) (2 * σ) (2 * σ) := …
```

**def** `TGLExt.OSemicirculoDeWigner.J`

> `J n = ∫_{−π/2}^{π/2} senⁿ θ dθ`.

```lean
noncomputable def J (n : ℕ) : ℝ := ∫ x in (-(π / 2))..(π / 2), sin x ^ n
```

**theorem** `TGLExt.OSemicirculoDeWigner.J_zero` (proof elided · prova elidida)

```lean
theorem J_zero : J 0 = π := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.J_rec` (proof elided · prova elidida)

```lean
theorem J_rec (n : ℕ) : ((n : ℝ) + 2) * J (n + 2) = (n + 1) * J n := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.J_par` (proof elided · prova elidida)

```lean
theorem J_par (k : ℕ) : (4 : ℝ) ^ k * J (2 * k) = π * Nat.centralBinom k := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.integral_pow_raiz` (proof elided · prova elidida)

```lean
theorem integral_pow_raiz (k : ℕ) :
    ∫ x in (-1 : ℝ)..1, x ^ (2 * k) * √(1 - x ^ 2) = J (2 * k) - J (2 * k + 2) := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.integral_x2k_raiz` (proof elided · prova elidida)

```lean
theorem integral_x2k_raiz (σ : ℝ) (hσ : 0 < σ) (k : ℕ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ (2 * k) * √(4 * σ ^ 2 - x ^ 2)
      = (2 * σ) ^ (2 * k + 2) * (J (2 * k) - J (2 * k + 2)) := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.os_momentos_sao_catalan` (proof elided · prova elidida)

> ★★★★ OS MOMENTOS PARES SÃO OS NÚMEROS DE CATALAN: `∫ x^{2k} ρ_σ = σ^{2k}·C_k`.

```lean
theorem os_momentos_sao_catalan (σ : ℝ) (hσ : 0 < σ) (k : ℕ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ (2 * k) * semicirculo σ x = σ ^ (2 * k) * catalan k := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.os_momentos_impares_sao_zero` (proof elided · prova elidida)

> ★★ OS MOMENTOS ÍMPARES SÃO ZERO.

```lean
theorem os_momentos_impares_sao_zero (σ : ℝ) (k : ℕ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ (2 * k + 1) * semicirculo σ x = 0 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.o_segundo_momento_das_matrizes_de_sinais` (proof elided · prova elidida)

> ★★★ Toda matriz simétrica de sinais ±1 de ordem N tem `tr(X²) = N²`.

```lean
theorem o_segundo_momento_das_matrizes_de_sinais (N : ℕ) (X : Matrix (Fin N) (Fin N) ℝ)
    (hs : X.IsSymm) (h1 : ∀ i j, X i j = 1 ∨ X i j = -1) : (X * X).trace = (N : ℝ) ^ 2 := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.catalan_cota_superior` (proof elided · prova elidida)

```lean
theorem catalan_cota_superior (k : ℕ) : ((k : ℝ) + 1) * catalan k ≤ 4 ^ k := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.catalan_cota_inferior` (proof elided · prova elidida)

```lean
theorem catalan_cota_inferior (k : ℕ) :
    (4 : ℝ) ^ k ≤ (2 * k + 1) * ((k + 1) * catalan k) := …
```

**theorem** `TGLExt.OSemicirculoDeWigner.nenhum_espectro_finito_tem_os_momentos` (proof elided · prova elidida)

> ★★★★ PAREDE: NENHUM ESPECTRO FINITO TEM OS MOMENTOS DO SEMICÍRCULO (σ = 1).

```lean
theorem nenhum_espectro_finito_tem_os_momentos (N : ℕ) (hN : 0 < N) (x : Fin N → ℝ) :
    ¬ ∀ k : ℕ, (∑ i, x i ^ (2 * k)) / N = catalan k := …
```

### `TGLExt.OSinalDadasAsPassadas` · v421 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDadasAsPassadas.lean)

> # O sinal na fita, dadas as passadas
>
> O Horn renomeável e as cláusulas de um sinal só (`TGLExt.AOperacaoEOSinal`) escritos como
> composição de máquinas de fita. Três enunciados nomeiam as máquinas que faltam:
>
> * `PassadaDoInverso`: da fita da fórmula à fita de `inverte f`.
> * `PassadaDosDoisADois`: da fita da fórmula à fita de uma fórmula de até dois lados com o mesmo
>   sentido de `doisADois f`.
> * `PassadaDeUmSinal`: da fita da fórmula à fita de uma fórmula com o mesmo sentido que, quando a
>   entrada tem até três lados por cláusula, tem até três lados de um sinal só por cláusula.
>
> Dadas a TM2 polinomial de `propaga`, as passadas e `OPassoNosDoisSinaisDecide`, prova-se:
>
> * `o_passo_nos_dois_sinais_tem_maquina`, `os_passos_nos_dois_sinais_tem_maquina`: `propagaD` e
>   `f ↦ propagaD^[|fita f| + 1] f` têm TM2 polinomial.
> * ★ `o_horn_renomeavel_na_fita`: `DecideNaFitaEm HornRenomeavel`.
> * ★ `as_setas_o_pombo_e_o_horn_renomeavel_numa_so_maquina`: `DecideNaFitaEm` da soma das três
>   classes.
> * ★ `tres_lados_de_um_sinal_e_a_fronteira`: decidir na fita as fórmulas de até três lados de um
>   sinal só por cláusula é `AFronteira`.
>
> Sem hipótese:
>
> * `o_inverso_nao_muda_o_comprimento_da_fita`, `o_passo_duplo_nao_alonga_a_fita`.
> * ★ `fora_das_setas_do_pombo_e_do_horn_renomeavel_e_a_fronteira`: decidir na fita fora das três
>   classes é `AFronteira`.
>
> O critério dos lados dois a dois [KNOWN: Lewis, 1978]; a refutação por unidades [KNOWN: Henschen
> e Wos, 1974]; as cláusulas de três lados de um sinal só [KNOWN: Schaefer, 1978; Garey e Johnson,
> 1979]. As passadas não estão construídas aqui: são hipóteses nomeadas dos teoremas que as usam.
> São resultados de classe e uma face equivalente: não provam nem refutam `AFronteira`, que segue
> [OPEN].
> Sem sorry, sem axiom.

**theorem** `TGLExt.OSinalDadasAsPassadas.inverte_flatten` (proof elided · prova elidida)

> Os lados da fórmula invertida são os lados da fórmula com o sinal trocado.

```lean
theorem inverte_flatten (f : FormulaCrua) :
    (inverte f).flatten = f.flatten.map (fun p => (p.1, !p.2)) := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.o_inverso_nao_muda_o_comprimento_da_fita` (proof elided · prova elidida)

> Inverter os sinais não muda o comprimento da fita.

```lean
theorem o_inverso_nao_muda_o_comprimento_da_fita (f : FormulaCrua) :
    (codificaSoFormula (inverte f)).length = (codificaSoFormula f).length := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.o_passo_duplo_nao_alonga_a_fita` (proof elided · prova elidida)

> O passo nos dois sinais não alonga a fita.

```lean
theorem o_passo_duplo_nao_alonga_a_fita (f : FormulaCrua) :
    (codificaSoFormula (propagaD f)).length ≤ (codificaSoFormula f).length := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.decideSAT_do_mesmo_sentido` (proof elided · prova elidida)

> Fórmulas com o mesmo sentido têm o mesmo bit SAT.

```lean
theorem decideSAT_do_mesmo_sentido {a b : FormulaCrua} (h : SATcru a ↔ SATcru b) :
    decideSAT a = decideSAT b := …
```

**def** `TGLExt.OSinalDadasAsPassadas.PassadaDoInverso`

> [DEF] A passada do inverso: TM2 polinomial da fita da fórmula à fita de `inverte f`.

```lean
def PassadaDoInverso : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula inverte)
```

**def** `TGLExt.OSinalDadasAsPassadas.PassadaDosDoisADois`

> [DEF] A passada dos lados dois a dois: TM2 polinomial da fita da fórmula à fita de uma fórmula
>     de até dois lados com o mesmo sentido de `doisADois f`.

```lean
def PassadaDosDoisADois : Prop :=
  ∃ g : FormulaCrua → FormulaCrua,
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula g) ∧
      (∀ f, AsSetas (g f)) ∧ ∀ f, SATcru (g f) ↔ SATcru (doisADois f)
```

**def** `TGLExt.OSinalDadasAsPassadas.PassadaDeUmSinal`

> [DEF] A passada de um sinal só: TM2 polinomial da fita da fórmula à fita de uma fórmula com o
>     mesmo sentido; se a entrada tem até três lados por cláusula, a saída tem até três lados de um
>     sinal só por cláusula.

```lean
def PassadaDeUmSinal : Prop :=
  ∃ g : FormulaCrua → FormulaCrua,
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula g) ∧
      (∀ f, (∀ C ∈ f, C.length ≤ 3) → TresLadosDeUmSinal (g f)) ∧ ∀ f, SATcru (g f) ↔ SATcru f
```

**def** `TGLExt.OSinalDadasAsPassadas.bitDoHornRenomeavel`

> [DEF] O bit do Horn renomeável: o bit SAT dos lados dois a dois.

```lean
noncomputable def bitDoHornRenomeavel (f : FormulaCrua) : Bool := decideSAT (doisADois f)
```

**theorem** `TGLExt.OSinalDadasAsPassadas.bitDoHornRenomeavel_eq_true` (proof elided · prova elidida)

> `bitDoHornRenomeavel f = true` exatamente quando `HornRenomeavel f`.

```lean
theorem bitDoHornRenomeavel_eq_true (f : FormulaCrua) :
    bitDoHornRenomeavel f = true ↔ HornRenomeavel f := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.o_passo_nos_dois_sinais_tem_maquina` (proof elided · prova elidida)

> Dadas a TM2 de `propaga` e a passada do inverso, `propagaD` tem TM2 polinomial com a fita da
>     fórmula nas duas pontas.

```lean
theorem o_passo_nos_dois_sinais_tem_maquina
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propagaD) := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.os_passos_nos_dois_sinais_tem_maquina` (proof elided · prova elidida)

> Dadas a TM2 de `propaga` e a passada do inverso, `f ↦ propagaD^[|fita f| + 1] f` tem TM2
>     polinomial.

```lean
theorem os_passos_nos_dois_sinais_tem_maquina
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => propagaD^[(codificaSoFormula f).length + 1] f)) := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.o_decisor_nos_dois_sinais_tem_maquina` (proof elided · prova elidida)

> Com a passada da vazia, o decisor nos dois sinais com `|fita f| + 1` passos tem TM2
>     polinomial.

```lean
theorem o_decisor_nos_dois_sinais_tem_maquina
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) (hV : PassadaDaVazia) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f : FormulaCrua => decideNosDoisSinaisCom ((codificaSoFormula f).length + 1) f)) := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.o_decisor_nos_dois_sinais_acerta` (proof elided · prova elidida)

> Dado `OPassoNosDoisSinaisDecide`, o decisor com `|fita f| + 1` passos escreve o bit SAT em toda
>     fórmula Horn renomeável.

```lean
theorem o_decisor_nos_dois_sinais_acerta (hN : OPassoNosDoisSinaisDecide) {f : FormulaCrua}
    (h : HornRenomeavel f) :
    decideNosDoisSinaisCom ((codificaSoFormula f).length + 1) f = decideSAT f := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.o_horn_renomeavel_na_fita` (proof elided · prova elidida)

> ★ O HORN RENOMEÁVEL NA FITA: dadas a TM2 de `propaga`, as passadas do inverso e da vazia e
>     `OPassoNosDoisSinaisDecide`, uma TM2 polinomial, recebendo só a fórmula, escreve o bit SAT
>     certo em toda fórmula Horn renomeável.

```lean
theorem o_horn_renomeavel_na_fita (hN : OPassoNosDoisSinaisDecide)
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) (hV : PassadaDaVazia) : DecideNaFitaEm HornRenomeavel := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.o_bit_do_horn_renomeavel_tem_maquina` (proof elided · prova elidida)

> Dada a passada dos lados dois a dois, o bit do Horn renomeável tem TM2 polinomial.

```lean
theorem o_bit_do_horn_renomeavel_tem_maquina (hD : PassadaDosDoisADois) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida bitDoHornRenomeavel) := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.as_setas_o_pombo_e_o_horn_renomeavel_numa_so_maquina` (proof elided · prova elidida)

> ★ AS SETAS, O POMBO E O HORN RENOMEÁVEL NUMA SÓ MÁQUINA: dadas as passadas e
>     `OPassoNosDoisSinaisDecide`, uma TM2 polinomial, recebendo só a fórmula, escreve o bit SAT
>     certo em toda fórmula das setas, do pombo canônico ou Horn renomeável.

```lean
theorem as_setas_o_pombo_e_o_horn_renomeavel_numa_so_maquina (hN : OPassoNosDoisSinaisDecide)
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) (hV : PassadaDaVazia) (hD : PassadaDosDoisADois) :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ HornRenomeavel f) := …
```

**def** `TGLExt.OSinalDadasAsPassadas.tautologiaForaDoSinal`

> [DEF] A cláusula `x₀ ∨ ¬x₀ ∨ x₀ ∨ ¬x₀ ∨ x₀`: tautológica, de cinco lados.

```lean
def tautologiaForaDoSinal : List (ℕ × Bool) :=
  [(0, true), (0, false), (0, true), (0, false), (0, true)]
```

**theorem** `TGLExt.OSinalDadasAsPassadas.tautologiaForaDoSinal_tautologica` (proof elided · prova elidida)

> A cláusula `x₀ ∨ ¬x₀ ∨ x₀ ∨ ¬x₀ ∨ x₀` é tautológica.

```lean
theorem tautologiaForaDoSinal_tautologica : Tautologica tautologiaForaDoSinal := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.as_tres_classes_perdem_a_tautologia_do_sinal` (proof elided · prova elidida)

> Nenhuma fórmula começada por essa cláusula é das setas, do pombo canônico ou Horn renomeável:
>     os lados dela dois a dois pedem a letra `0` verdadeira e falsa.

```lean
theorem as_tres_classes_perdem_a_tautologia_do_sinal (f : FormulaCrua) :
    ¬ (AsSetas (tautologiaForaDoSinal :: f) ∨ OPombo (tautologiaForaDoSinal :: f) ∨
      HornRenomeavel (tautologiaForaDoSinal :: f)) := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.fora_das_setas_do_pombo_e_do_horn_renomeavel_e_a_fronteira` (proof elided · prova elidida)

> ★ FORA DAS SETAS, DO POMBO E DO HORN RENOMEÁVEL É A FRONTEIRA: uma TM2 polinomial que escreva
>     o bit SAT certo em toda fórmula fora das três classes existe se e só se `AFronteira`.

```lean
theorem fora_das_setas_do_pombo_e_do_horn_renomeavel_e_a_fronteira :
    AFronteiraForaDe (fun f => AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ↔ AFronteira := …
```

**theorem** `TGLExt.OSinalDadasAsPassadas.tres_lados_de_um_sinal_e_a_fronteira` (proof elided · prova elidida)

> ★ TRÊS LADOS DE UM SINAL SÓ É A FRONTEIRA: dada a passada de um sinal só, uma TM2 polinomial
>     que escreva o bit SAT certo em toda fórmula de cláusulas de até três lados de um sinal só
>     existe se e só se `AFronteira`.

```lean
theorem tres_lados_de_um_sinal_e_a_fronteira (hS : PassadaDeUmSinal) :
    DecideNaFitaEm TresLadosDeUmSinal ↔ AFronteira := …
```

### `TGLExt.OSinalDeWeyl` · v421 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDeWeyl.lean)

> # O sinal de Weyl: `ξ = 1/6`, `−ξR` e o termo cinético `−` andam juntos
>
> A densidade de `ALagrangianaCompletaEmH4` usa o acoplamento conforme `ξ = 1/6` com o sinal negativo
> `−ξR|Ψ|²`. Aqui se prova, nas métricas conformes à de Minkowski, `g = Ω²·η` com `(−,+,+,+)`, uma
> identidade ponto a ponto e quando o seu resto some. Leitura [INPUT]: o resto nulo em todo `χ` é
> a invariância de Weyl deste par de termos.
>
> Com `Ψ = χ/Ω` e o escalar de Ricci `R = −6·Ω⁻³·□Ω` [KNOWN: Wald, 1984], que entra como definição
> e não é calculado da métrica, a densidade `√−g·(s·g^{μν}∇_μΨ*∇_νΨ − ξR⟨Ψ, OΨ⟩)` é a densidade
> plana de `χ`, menos `s` vezes uma divergência total, mais um resto
> `(□Ω/Ω)·(s·|χ|² + 6ξ⟨χ, Oχ⟩)`.
>
> * ★★★★ `a_identidade_de_weyl`: a identidade acima, ponto a ponto.
> * ★★★ `o_resto_some_sse`: com `O = 1`, o resto some em todo `χ` ⇔ `s + 6ξ = 0`; com `ξ = 1/6` isso
>   obriga `s = −1`.
> * ★★★ PAREDE `weyl_pede_o_operador_um`: com `s = −1`, `ξ = 1/6` e `O` hermitiano, o resto some em
>   todo `χ` ⇔ `O = 1`. Com outro `O` hermitiano o resto não some.
>
> A massa `m²` e o termo `betatgl·K` não entram nesta conta. `AFronteira` não é tocada.
> Sem sorry, sem axiom.

**def** `TGLExt.OSinalDeWeyl.ondaPlana`

> `□Ω = η^{μμ}∂_μ∂_μΩ`.

```lean
noncomputable def ondaPlana (v : Fin 4 → E) (Om : E → ℝ) (x : E) : ℝ :=
  ∑ μ, eta μ μ * d v μ (d v μ Om) x
```

**def** `TGLExt.OSinalDeWeyl.curvaturaConforme`

> O escalar de Ricci de `Ω²·η`, `R = −6·Ω⁻³·□Ω` [KNOWN: Wald, 1984]: entra como definição.

```lean
noncomputable def curvaturaConforme (v : Fin 4 → E) (Om : E → ℝ) (x : E) : ℝ :=
  -6 * ondaPlana v Om x / Om x ^ 3
```

**def** `TGLExt.OSinalDeWeyl.cinetico`

> `η^{μμ}·Re⟨∂_μu, ∂_μu⟩`.

```lean
noncomputable def cinetico (v : Fin 4 → E) (u : E → H4 → ℂ) (x : E) : ℝ :=
  ∑ μ, eta μ μ * prod (d v μ u x) (d v μ u x)
```

**def** `TGLExt.OSinalDeWeyl.corrente`

> A corrente `V_μ = |χ|²·Ω⁻¹·∂_μΩ`.

```lean
noncomputable def corrente (v : Fin 4 → E) (Om : E → ℝ) (chi : E → H4 → ℂ) (μ : Fin 4) (x : E) : ℝ :=
  prod (chi x) (chi x) * ((Om x)⁻¹ * d v μ Om x)
```

**theorem** `TGLExt.OSinalDeWeyl.d_da_inversa` (proof elided · prova elidida)

```lean
theorem d_da_inversa {Om : E → ℝ} (hO : Differentiable ℝ Om) (x : E)
    (h0 : Om x ≠ 0) : HasFDerivAt (fun y => (Om y)⁻¹) (-((Om x ^ 2)⁻¹) • fderiv ℝ Om x) x := …
```

**theorem** `TGLExt.OSinalDeWeyl.d_do_reescalado` (proof elided · prova elidida)

```lean
theorem d_do_reescalado (v : Fin 4 → E) (μ : Fin 4) {Om : E → ℝ} {chi : E → H4 → ℂ}
    (hO : Differentiable ℝ Om) (hc : Differentiable ℝ chi) (x : E) (h0 : Om x ≠ 0) :
    d v μ (fun y => (Om y)⁻¹ • chi y) x
      = (Om x)⁻¹ • d v μ chi x + (-(Om x ^ 2)⁻¹ * d v μ Om x) • chi x := …
```

**theorem** `TGLExt.OSinalDeWeyl.d_da_norma` (proof elided · prova elidida)

```lean
theorem d_da_norma {chi : E → H4 → ℂ} (hc : Differentiable ℝ chi)
    (x : E) : HasFDerivAt (fun y => prod (chi y) (chi y))
      ((forma.precompR E (chi x) (fderiv ℝ chi x)) + forma.precompL E (fderiv ℝ chi x) (chi x)) x := …
```

**theorem** `TGLExt.OSinalDeWeyl.d_da_corrente` (proof elided · prova elidida)

```lean
theorem d_da_corrente (v : Fin 4 → E) (μ : Fin 4) {Om : E → ℝ} {chi : E → H4 → ℂ}
    (hO : ContDiff ℝ 2 Om) (hc : ContDiff ℝ 1 chi) (x : E) (h0 : Om x ≠ 0) :
    d v μ (corrente v Om chi μ) x
      = 2 * prod (chi x) (d v μ chi x) * ((Om x)⁻¹ * d v μ Om x)
        + prod (chi x) (chi x) * (-(Om x ^ 2)⁻¹ * d v μ Om x * d v μ Om x
          + (Om x)⁻¹ * d v μ (d v μ Om) x) := …
```

**theorem** `TGLExt.OSinalDeWeyl.a_identidade_de_weyl` (proof elided · prova elidida)

> ★★★★ A IDENTIDADE DE WEYL: com `g = Ω²η` e `Ψ = χ/Ω`, a densidade cinética mais o acoplamento
>     a `R` é a densidade plana de `χ`, menos `s` vezes uma divergência total, mais o resto
>     `(□Ω/Ω)·(s·|χ|² + 6ξ⟨χ, Oχ⟩)`.

```lean
theorem a_identidade_de_weyl (v : Fin 4 → E) {Om : E → ℝ} {chi : E → H4 → ℂ} (hO : ContDiff ℝ 2 Om)
    (hc : ContDiff ℝ 1 chi) (M : Matrix H4 H4 ℂ) (s xi : ℝ) (x : E) (h0 : Om x ≠ 0) :
    Om x ^ 4 * (s * ((Om x ^ 2)⁻¹ * cinetico v (fun y => (Om y)⁻¹ • chi y) x)
        - xi * curvaturaConforme v Om x * media M ((Om x)⁻¹ • chi x))
      = s * cinetico v chi x - s * ∑ μ, eta μ μ * d v μ (corrente v Om chi μ) x
        + ondaPlana v Om x / Om x * (s * prod (chi x) (chi x) + 6 * xi * media M (chi x)) := …
```

**theorem** `TGLExt.OSinalDeWeyl.o_resto_some_sse` (proof elided · prova elidida)

> ★★★ OS DOIS SINAIS ANDAM JUNTOS: com `O = 1`, o resto some em todo `χ` se, e só se,
>     `s + 6ξ = 0`. Com `ξ = 1/6`, o termo cinético tem de ser `−`.

```lean
theorem o_resto_some_sse (s xi : ℝ) :
    (∀ u : H4 → ℂ, s * prod u u + 6 * xi * media 1 u = 0) ↔ s + 6 * xi = 0 := …
```

**theorem** `TGLExt.OSinalDeWeyl.weyl_fixa_o_sinal_cinetico` (proof elided · prova elidida)

> ★★★ Com `ξ = 1/6` e `O = 1`, o resto some em todo `χ` se, e só se, `s = −1`.

```lean
theorem weyl_fixa_o_sinal_cinetico (s : ℝ) :
    (∀ u : H4 → ℂ, s * prod u u + 6 * (1 / 6) * media 1 u = 0) ↔ s = -1 := …
```

**theorem** `TGLExt.OSinalDeWeyl.weyl_pede_o_operador_um` (proof elided · prova elidida)

> ★★★ PAREDE: com `s = −1`, `ξ = 1/6` e `O` hermitiano, o resto some em todo `χ` se, e só se,
>     `O = 1`.

```lean
theorem weyl_pede_o_operador_um {M : Matrix H4 H4 ℂ} (hM : M.IsHermitian) :
    (∀ u : H4 → ℂ, -1 * prod u u + 6 * (1 / 6) * media M u = 0) ↔ M = 1 := …
```

### `TGLExt.OSinalDoTempoNasCunhasDaLuz` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDoTempoNasCunhasDaLuz.lean)

> # Os fluxos modulares das cunhas da luz dão o tempo e a métrica
>
> `OSinalDoTempoSaiDoFluxo` parte da matriz do impulso. Aqui a matriz não é dada: os objetos são só os operadores do kernel no
> Fock da luz, o fluxo modular `fluxoDaCunha g` de cada cunha (Bisognano–Wichmann, `bisognano_wichmann_em_toda_cunha`) e as
> translações `UF a`.
>
> * ★★★ `o_fluxo_da_cunha_move_o_deslocamento`: `Δ_W^{it} U(a) = U(Λ_W(t) a) Δ_W^{it}`, para toda cunha.
> * ★★★★★ `a_metrica_sai_dos_fluxos_modulares`: uma forma nos deslocamentos é guardada pelos fluxos modulares de todas as cunhas
>   de um ponto (dito só com os operadores) se e só se é `c·η`. Leitura [ONTO]: o sinal do tempo é lido na teoria modular.
> * ★★★★ `o_cociclo_entre_cunhas_transladadas`: `Δ_{W+x}^{it} Δ_{W+y}^{−it} = U((1 − Λ_W(t))(x − y))`: a família do vácuo só lê a
>   diferença, e o que ela lê fica no plano da cunha.
> * ★★★★★ `o_tempo_e_o_que_as_tres_cunhas_leem`: os deslocamentos lidos pelos cociclos das três cunhas de uma moldura `Λ` são a
>   reta de `Λ e_0`. Essa é a perna do tempo.
>
> ## Estatuto
>
> Maxwell livre no Minkowski plano: a rede das cunhas é construída com `η`, e os enunciados recuperam
> `η`, a menos de escala, só dos operadores [KNOWN: Bisognano e Wichmann, 1975; Buchholz, Dreyer,
> Florig e Summers, 2000]. Os fluxos de cunhas diferentes são de álgebras diferentes: `o_cociclo_entre_cunhas_transladadas`
> compara dois grupos modulares, não é o cociclo de Connes de dois estados numa álgebra. A escala `c` é a unidade. `AFronteira` não
> se move. Sem sorry, sem axioma além do trio.

**def** `TGLExt.OSinalDoTempoNasCunhasDaLuz.matrizDaCunha`

> [DEF] A matriz com que o fluxo modular da cunha `g` move os deslocamentos no tempo `t`: `Λ_g(2πt)`.

```lean
def matrizDaCunha (g : PoincareEl) (t : ℝ) : Tensor4 := (lorentzDoImpulso g (2 * Real.pi * t)).val.val
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.unitario_move` (proof elided · prova elidida)

```lean
theorem unitario_move (h : PoincareEl) (a : Fin 4 → ℝ) :
    (U1 a).trans h.unitary = h.unitary.trans (U1 (h.M.val.val *ᵥ a)) := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.o_fluxo_da_cunha_move_o_deslocamento` (proof elided · prova elidida)

> ★★★ **O FLUXO MODULAR DE CADA CUNHA MOVE OS DESLOCAMENTOS**: `Δ^{it} U(a) = U(Λ(t) a) Δ^{it}`.

```lean
theorem o_fluxo_da_cunha_move_o_deslocamento (g : PoincareEl) (t : ℝ) (a : Fin 4 → ℝ) (v : F) :
    fluxoDaCunha g t (UF a v) = UF (matrizDaCunha g t *ᵥ a) (fluxoDaCunha g t v) := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.translacao_injetiva` (proof elided · prova elidida)

> As translações do Fock são distintas para deslocamentos distintos.

```lean
theorem translacao_injetiva {a b : Fin 4 → ℝ} (h : ∀ v, UF a v = UF b v) : a = b := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.a_matriz_e_do_fluxo` (proof elided · prova elidida)

> A matriz da cunha é a única que o fluxo modular admite.

```lean
theorem a_matriz_e_do_fluxo (g : PoincareEl) (t : ℝ) (a a' : Fin 4 → ℝ) :
    (∀ v, fluxoDaCunha g t (UF a v) = UF a' (fluxoDaCunha g t v)) ↔ a' = matrizDaCunha g t *ᵥ a := …
```

**def** `TGLExt.OSinalDoTempoNasCunhasDaLuz.troca`

> [DEF] A troca do eixo `1` com o eixo `i + 1`.

```lean
def troca (i : Fin 3) : Tensor4 := fun a b => if a = Equiv.swap 1 i.succ b then 1 else 0
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.troca_lorentz` (proof elided · prova elidida)

```lean
theorem troca_lorentz (i : Fin 3) : IsLorentz (troca i) := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.troca_troca` (proof elided · prova elidida)

```lean
theorem troca_troca (i : Fin 3) : troca i * troca i = 1 := …
```

**def** `TGLExt.OSinalDoTempoNasCunhasDaLuz.trocaDasCunhas`

> [DEF] A troca como elemento do grupo das cunhas.

```lean
def trocaDasCunhas (i : Fin 3) : generatedLorentz :=
  ⟨⟨troca i, troca_lorentz i⟩, (TGLExt.AAssinaturaEOGrupoDasCunhas.o_grupo_das_cunhas_e_o_ortocrono _).mpr (by
    show 0 < troca i 0 0
    fin_cases i <;> simp [troca, Equiv.swap_apply_def])⟩
```

**def** `TGLExt.OSinalDoTempoNasCunhasDaLuz.cunhaDaMoldura`

> [DEF] A CUNHA do eixo `i` da moldura `Λ` com vértice em `x`.

```lean
def cunhaDaMoldura (Λ : generatedLorentz) (x : Spacetime) (i : Fin 3) : PoincareEl := ⟨Λ * trocaDasCunhas i, x⟩
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.troca_do_impulso` (proof elided · prova elidida)

```lean
theorem troca_do_impulso (i : Fin 3) (χ : ℝ) : troca i * boostMat χ = impulsoNoEixo i χ * troca i := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.matriz_na_moldura` (proof elided · prova elidida)

> O fluxo modular da cunha `i` da moldura `Λ` é o impulso do eixo `i`, na moldura: `Λ_W(t) Λ = Λ·impulso_i(2πt)`.

```lean
theorem matriz_na_moldura (Λ : generatedLorentz) (x : Spacetime) (i : Fin 3) (t : ℝ) :
    matrizDaCunha (cunhaDaMoldura Λ x i) t * Λ.val.val = Λ.val.val * impulsoNoEixo i (2 * Real.pi * t) := …
```

**def** `TGLExt.OSinalDoTempoNasCunhasDaLuz.GuardadaPelosFluxosModulares`

> [DEF] A FORMA `B` É GUARDADA PELOS FLUXOS MODULARES das cunhas com vértice em `x`. O enunciado só fala dos operadores: se o
> fluxo modular de uma cunha leva `U(a)` em `U(a')` e `U(c)` em `U(c')`, então `B(a',c') = B(a,c)`.

```lean
def GuardadaPelosFluxosModulares (x : Spacetime) (B : Tensor4) : Prop :=
  ∀ (g : PoincareEl), g.b = x → ∀ (t : ℝ) (a a' c c' : Fin 4 → ℝ),
    (∀ v, fluxoDaCunha g t (UF a v) = UF a' (fluxoDaCunha g t v)) →
    (∀ v, fluxoDaCunha g t (UF c v) = UF c' (fluxoDaCunha g t v)) → a' ⬝ᵥ (B *ᵥ c') = a ⬝ᵥ (B *ᵥ c)
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.a_metrica_sai_dos_fluxos_modulares` (proof elided · prova elidida)

> ★★★★★ **A MÉTRICA SAI DOS FLUXOS MODULARES.** Em cada ponto, as formas nos deslocamentos guardadas pelos fluxos modulares das
> cunhas da luz são exatamente `c·η`, com `c` real. Leitura [ONTO]: o sinal do tempo é lido no vácuo e nas
> álgebras das cunhas; a rede das cunhas é a do Minkowski plano, e o enunciado recupera `η`.

```lean
theorem a_metrica_sai_dos_fluxos_modulares (x : Spacetime) (B : Tensor4) :
    GuardadaPelosFluxosModulares x B ↔ ∃ c : ℝ, B = c • eta4 := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.o_cociclo_entre_cunhas_transladadas` (proof elided · prova elidida)

> ★★★★ **O COCICLO ENTRE CUNHAS TRANSLADADAS** só lê a diferença dos pontos: `Δ_{W+x}^{it} Δ_{W+y}^{−it} = U((1 − Λ_W(t))(x − y))`.
> A família do vácuo é plana: o deslocamento lido não depende do ponto.

```lean
theorem o_cociclo_entre_cunhas_transladadas (N : generatedLorentz) (x y : Spacetime) (t : ℝ) (v : F) :
    fluxoDaCunha ⟨N, x⟩ t ((fluxoDaCunha ⟨N, y⟩ t).symm v) =
      UF ((fun i => x i - y i) - matrizDaCunha ⟨N, y⟩ t *ᵥ fun i => x i - y i) v := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.o_tempo_e_o_que_as_tres_cunhas_leem` (proof elided · prova elidida)

> ★★★★★ **O TEMPO É O QUE AS TRÊS CUNHAS LEEM.** Os deslocamentos `v` cuja translação `U(v)` é cociclo entre fluxos modulares de
> cunhas transladadas, para cada um dos três eixos da moldura `Λ`, são a reta de `Λ e_0`. A perna do tempo não é escolhida entre os
> relógios: é a única direção que as três cunhas da moldura leem.

```lean
theorem o_tempo_e_o_que_as_tres_cunhas_leem (Λ : generatedLorentz) (v : Fin 4 → ℝ) :
    (∀ i, ∃ (t : ℝ) (x y : Spacetime), ∀ ψ,
      fluxoDaCunha (cunhaDaMoldura Λ x i) t ((fluxoDaCunha (cunhaDaMoldura Λ y i) t).symm ψ) = UF v ψ) ↔
      ∃ r : ℝ, v = r • (Λ.val.val *ᵥ Pi.single 0 1) := …
```

**theorem** `TGLExt.OSinalDoTempoNasCunhasDaLuz.o_sentido_do_tempo` (proof elided · prova elidida)

> ★★★ O SENTIDO DO TEMPO: na reta `r·Λ e_0`, a metade `r ≥ 0` tem energia positiva no vácuo da luz (a condição espectral do
> kernel).

```lean
theorem o_sentido_do_tempo (Λ : generatedLorentz) {r : ℝ} (hr : 0 ≤ r) (f : H1) :
    ∃ G : ℂ → ℂ, DiffContOnCl ℂ G TGLExt.ContratoQGv31.upperHalf ∧
      (∃ C : ℝ, ∀ z : ℂ, 0 ≤ z.im → ‖G z‖ ≤ C) ∧
      ∀ t : ℝ, G t = inner ℂ f (U1 (t • r • (Λ.val.val *ᵥ Pi.single 0 1)) f) := …
```

### `TGLExt.OSinalDoTempoNosRelogios` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDoTempoNosRelogios.lean)

> # O sinal do tempo no espaço dos relógios: a parede que resta ao transporte
>
> Em `AConexaoSaiDosEstados` a regra de transporte sai da família de estados mais UM dado: a forma `B` no espaço dos relógios.
> O próprio estado oferece uma, a covariância `C_{ab} = Re ω(P_a P_b)`. Aqui se mede quanto ela resolve, em qualquer tipo.
>
> * ★★★ `covariancia_no_relogio`, `covariancia_definida`: `c·C·c = ω(K(c)*K(c))`, definida positiva se o estado é fiel.
> * ★★★★ `a_metrica_do_estado_e_positiva`, `so_com_o_estado_nao_ha_luz`: a métrica lida só pelo estado é positiva, sem luz.
> * ★★★★★ `o_sinal_do_tempo_nao_vem_do_estado` (PAREDE): a covariância, em qualquer escala, nunca dá a métrica de uma tétrada.
> * ★★★★★ `uma_perna_de_tempo_basta`: escolhida uma perna `τ`, `B_τ = 2(Cτ)(Cτ)ᵀ − C` é de Lorentz; e há luz
>   (`com_a_perna_de_tempo_ha_luz`).
>
> ## Estatuto
>
> A parede do transporte fica reduzida a isto: qual relógio é o tempo, e qual família de estados é a do mundo. O primeiro ponto é decidido em `OTempoNaoEUmRelogio` (na álgebra, nenhum) e em
> `OSinalDoTempoSaiDoFluxo` (nos deslocamentos, os impulsos das cunhas dão a perna do tempo e a forma
> com os dois sinais, a menos de escala). O segundo segue [OPEN]. `AFronteira` não se move. Sem
> sorry, sem axioma além do trio.

**def** `TGLExt.OSinalDoTempoNosRelogios.covariancia`

> [DEF] A COVARIÂNCIA DO ESTADO nos relógios: `C_{ab} = Re ω(P_a P_b)`.

```lean
def covariancia : Matrix ι ι ℝ := fun a b => (ω (L.P a * L.P b)).re
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.real_de_positivo` (proof elided · prova elidida)

```lean
theorem real_de_positivo (hp : Positivo ω) (x : A) : (ω (star x * x)).im = 0 ∧ 0 ≤ (ω (star x * x)).re := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.covariancia_simetrica` (proof elided · prova elidida)

> A covariância é simétrica.

```lean
theorem covariancia_simetrica (hp : Positivo ω) : (covariancia L ω)ᵀ = covariancia L ω := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.covariancia_no_relogio` (proof elided · prova elidida)

> ★★★ `c·C·c = ω(K(c)*K(c))`: a covariância é a norma do relógio no vetor do estado.

```lean
theorem covariancia_no_relogio (c : ι → ℝ) :
    c ⬝ᵥ (covariancia L ω *ᵥ c) = (ω (star (L.relogio c) * L.relogio c)).re := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.covariancia_nao_negativa` (proof elided · prova elidida)

```lean
theorem covariancia_nao_negativa (hp : Positivo ω) (c : ι → ℝ) : 0 ≤ c ⬝ᵥ (covariancia L ω *ᵥ c) := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.covariancia_definida` (proof elided · prova elidida)

> ★★★ A covariância de um estado fiel é definida positiva nos relógios.

```lean
theorem covariancia_definida (hp : Positivo ω) (hf : Fiel ω) {c : ι → ℝ} (hc : c ≠ 0) :
    0 < c ⬝ᵥ (covariancia L ω *ᵥ c) := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.metrica_no_vetor` (proof elided · prova elidida)

```lean
theorem metrica_no_vetor (B : Matrix ι ι ℝ) (x v : Coordinate4) :
    v ⬝ᵥ (metrica B X x *ᵥ v) = (tangente X x *ᵥ v) ⬝ᵥ (B *ᵥ (tangente X x *ᵥ v)) := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.a_metrica_do_estado_e_positiva` (proof elided · prova elidida)

> ★★★★ A MÉTRICA LIDA SÓ PELO ESTADO É POSITIVA: `g(v,v) = ω(K(Jv)*K(Jv)) ≥ 0`.

```lean
theorem a_metrica_do_estado_e_positiva (hp : Positivo ω) (x v : Coordinate4) :
    0 ≤ v ⬝ᵥ (metrica (covariancia L ω) X x *ᵥ v) := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.so_com_o_estado_nao_ha_luz` (proof elided · prova elidida)

> ★★★★ SÓ COM O ESTADO NÃO HÁ LUZ: se a métrica é não degenerada, nenhum vetor não nulo tem `g(v,v) = 0`.

```lean
theorem so_com_o_estado_nao_ha_luz (hp : Positivo ω) (hf : Fiel ω) {G : Tensor4} {x : Coordinate4}
    (hG : G * metrica (covariancia L ω) X x = 1) {v : Coordinate4} (hv : v ≠ 0) :
    0 < v ⬝ᵥ (metrica (covariancia L ω) X x *ᵥ v) := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.metrica_escala` (proof elided · prova elidida)

```lean
theorem metrica_escala (r : ℝ) (B : Matrix ι ι ℝ) (x v : Coordinate4) :
    v ⬝ᵥ (metrica (r • B) X x *ᵥ v) = r * (v ⬝ᵥ (metrica B X x *ᵥ v)) := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.moldura_na_direcao` (proof elided · prova elidida)

> A métrica da tétrada na direção `D e_a` é o sinal `η_a`.

```lean
theorem moldura_na_direcao (E D : TensorField4) (x : Coordinate4) (hED : E x * D x = 1) (a : Fin 4) :
    (D x *ᵥ Pi.single a 1) ⬝ᵥ (frameMetricField E x *ᵥ (D x *ᵥ Pi.single a 1)) = eta4 a a := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.o_sinal_do_tempo_nao_vem_do_estado` (proof elided · prova elidida)

> ★★★★★ **PAREDE: O SINAL DO TEMPO NÃO VEM DO ESTADO.** Nenhuma família de relógios, lida pela covariância de um estado
> positivo (em qualquer escala `r`, positiva ou negativa), dá a métrica de Lorentz de uma tétrada. O dado que falta à regra de
> transporte é exatamente a forma com os dois sinais no espaço dos relógios.

```lean
theorem o_sinal_do_tempo_nao_vem_do_estado (hp : Positivo ω) (r : ℝ) (E D : TensorField4) (x : Coordinate4)
    (hED : E x * D x = 1) : metrica (r • covariancia L ω) X x ≠ frameMetricField E x := …
```

**def** `TGLExt.OSinalDoTempoNosRelogios.formaComTempo`

> [DEF] A FORMA COM TEMPO: `B_τ = 2·(Cτ)(Cτ)ᵀ − C`, a covariância do estado com o sinal trocado fora da perna `τ`.

```lean
def formaComTempo (τ : ι → ℝ) : Matrix ι ι ℝ :=
  (2:ℝ) • Matrix.vecMulVec (covariancia L ω *ᵥ τ) (covariancia L ω *ᵥ τ) - covariancia L ω
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.formaComTempo_simetrica` (proof elided · prova elidida)

```lean
theorem formaComTempo_simetrica (hp : Positivo ω) (τ : ι → ℝ) : (formaComTempo L ω τ)ᵀ = formaComTempo L ω τ := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.formaComTempo_no_relogio` (proof elided · prova elidida)

```lean
theorem formaComTempo_no_relogio (τ c : ι → ℝ) :
    c ⬝ᵥ (formaComTempo L ω τ *ᵥ c) =
      2 * (c ⬝ᵥ (covariancia L ω *ᵥ τ)) ^ 2 - c ⬝ᵥ (covariancia L ω *ᵥ c) := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.uma_perna_de_tempo_basta` (proof elided · prova elidida)

> ★★★★★ **UMA PERNA DE TEMPO BASTA.** Escolhida uma perna `τ` de norma 1 no estado, a forma `B_τ` é de Lorentz: vale `1` em
> `τ` e é estritamente negativa em toda perna não nula ortogonal a `τ`. O estado dá os tamanhos; falta só dizer qual relógio
> é o tempo.

```lean
theorem uma_perna_de_tempo_basta (hp : Positivo ω) (hf : Fiel ω) {τ : ι → ℝ}
    (hτ : τ ⬝ᵥ (covariancia L ω *ᵥ τ) = 1) :
    τ ⬝ᵥ (formaComTempo L ω τ *ᵥ τ) = 1 ∧
    ∀ c : ι → ℝ, c ⬝ᵥ (covariancia L ω *ᵥ τ) = 0 → c ≠ 0 → c ⬝ᵥ (formaComTempo L ω τ *ᵥ c) < 0 := …
```

**theorem** `TGLExt.OSinalDoTempoNosRelogios.com_a_perna_de_tempo_ha_luz` (proof elided · prova elidida)

> ★★★★ E HÁ LUZ: com a perna de tempo, toda perna espacial de norma 1 dá um relógio nulo `τ + c`.

```lean
theorem com_a_perna_de_tempo_ha_luz (hp : Positivo ω) {τ c : ι → ℝ} (hτ : τ ⬝ᵥ (covariancia L ω *ᵥ τ) = 1)
    (h0 : c ⬝ᵥ (covariancia L ω *ᵥ τ) = 0) (h1 : c ⬝ᵥ (covariancia L ω *ᵥ c) = 1) :
    (τ + c) ⬝ᵥ (formaComTempo L ω τ *ᵥ (τ + c)) = 0 := …
```

### `TGLExt.OSinalDoTempoSaiDoFluxo` · v421 · 31 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDoTempoSaiDoFluxo.lean)

> # O sinal do tempo sai do fluxo modular das cunhas
>
> A covariância de um estado é positiva e nunca dá o sinal do tempo (`OSinalDoTempoNosRelogios`); e na álgebra nenhum relógio é
> o tempo (`OTempoNaoEUmRelogio`). Leitura [INPUT]: neste módulo o dado é a matriz do impulso `impulsoNoEixo`, de Lorentz por
> construção (`impulsoNoEixo_guarda_eta`); onde os comentários dizem fluxo modular da cunha, lê-se
> essa matriz. Que ela é a ação do fluxo modular da cunha nos deslocamentos é teorema em
> `OSinalDoTempoNasCunhasDaLuz`, para Maxwell livre no Minkowski plano [KNOWN: Bisognano e
> Wichmann, 1975]. Aqui se prova que dessa ação saem o sinal, a forma a menos de escala, a reta do
> tempo e a regra de transporte.
>
> * ★★★★ `o_que_o_fluxo_estica_e_luz`: se uma forma `B` é guardada por `M` e `M v = r v` com `r² ≠ 1`, então `B(v,v) = 0`.
> * ★★★★★ `uma_cunha_da_o_sinal`: uma forma guardada por UM instante (`χ ≠ 0`) do fluxo de UMA cunha tem `B_kk = −B_00` e
>   nenhum termo cruzado entre o plano da cunha e a tela. Uma forma positiva nunca é guardada (`a_positiva_nao_e_guardada`).
> * ★★★★★ `tres_cunhas_dao_a_metrica`: guardada pelas três cunhas do ponto ⇔ `B = c·η`. Nenhuma simetria de `B` é suposta.
> * ★★★★★ `o_tempo_e_a_reta_que_as_tres_movem`: os deslocamentos que as três cunhas movem são a reta de `e_0`; e nenhum
>   deslocamento fica parado nas três (`nenhum_deslocamento_fica_parado`).
> * ★★★★ `a_energia_escolhe_o_sentido`: a energia não negativa escolhe a metade futura da reta.
> * ★★★★★ `a_metrica_da_tetrada_sai_das_cunhas`: na moldura `E`, a forma guardada é `c·Eᵀ η E`; a reta do tempo é a da perna
>   zero (`a_perna_zero_e_o_tempo`); trocar de observador muda a reta e não muda a métrica (`o_observador_nao_muda_a_metrica`).
> * ★★★★★ `a_regra_de_transporte_sai_do_fluxo`: a conexão que guarda o que as cunhas guardam e tem 1ª ordem nula é uma só, a
>   conexão de spin.
> * ★★★★★ `os_dois_fluxos_escrevem_a_geometria`: em qualquer tipo, com essa regra o cociclo de Connes tem 1ª ordem nula e
>   2ª ordem igual ao Riemann da métrica.
>
> ## Estatuto
>
> A forma com os dois sinais é a única guardada pelos impulsos das três cunhas, a menos da escala
> `c` (real qualquer, zero e negativo incluídos). Os impulsos são de Lorentz por construção: o
> enunciado recupera `η` deles, não a deriva sem eles. Seguem de fora: a escala `c` (unidade), e QUAL campo de cunhas `E(x)` é o do mundo, que é
> a lei de campo [OPEN]. `AFronteira` não se move. Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.guarda` (proof elided · prova elidida)

> Se `Mᵀ B M = B`, então `B(Mv, Mw) = B(v, w)`.

```lean
theorem guarda (h : Mᵀ * B * M = B) (v w : ι → ℝ) : (M *ᵥ v) ⬝ᵥ (B *ᵥ (M *ᵥ w)) = v ⬝ᵥ (B *ᵥ w) := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.so_se_veem_os_inversos` (proof elided · prova elidida)

> Dois deslocamentos esticados por `r` e `s` só se veem se `r·s = 1`.

```lean
theorem so_se_veem_os_inversos (h : Mᵀ * B * M = B) {v w : ι → ℝ} {r s : ℝ} (hv : M *ᵥ v = r • v)
    (hw : M *ᵥ w = s • w) (hrs : r * s ≠ 1) : v ⬝ᵥ (B *ᵥ w) = 0 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.o_que_o_fluxo_estica_e_luz` (proof elided · prova elidida)

> ★★★★ **O QUE O FLUXO ESTICA É LUZ**: numa forma guardada pelo fluxo, todo deslocamento esticado (`r² ≠ 1`) é nulo.

```lean
theorem o_que_o_fluxo_estica_e_luz (h : Mᵀ * B * M = B) {v : ι → ℝ} {r : ℝ} (hv : M *ᵥ v = r • v) (hr : r * r ≠ 1) :
    v ⬝ᵥ (B *ᵥ v) = 0 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.a_positiva_nao_e_guardada` (proof elided · prova elidida)

> ★★★★ UMA FORMA POSITIVA NUNCA É GUARDADA por um fluxo que estica algum deslocamento. A covariância de um estado é
> positiva: ela não é a forma do fluxo, em escala nenhuma.

```lean
theorem a_positiva_nao_e_guardada (hp : ∀ v : ι → ℝ, v ≠ 0 → 0 < v ⬝ᵥ (B *ᵥ v)) {v : ι → ℝ} {r : ℝ} (hv0 : v ≠ 0)
    (hv : M *ᵥ v = r • v) (hr : r * r ≠ 1) : Mᵀ * B * M ≠ B := …
```

**def** `TGLExt.OSinalDoTempoSaiDoFluxo.impulsoNoEixo`

> [DEF] O IMPULSO da cunha do eixo `i`, com rapidez `χ`: `cosh χ` e `senh χ` no plano `(0, i+1)`, o resto parado.

```lean
def impulsoNoEixo (i : Fin 3) (χ : ℝ) : Tensor4 := fun a b =>
  if a = b then (if a = 0 ∨ a = i.succ then Real.cosh χ else 1)
  else if (a = 0 ∧ b = i.succ) ∨ (a = i.succ ∧ b = 0) then Real.sinh χ else 0
```

**def** `TGLExt.OSinalDoTempoSaiDoFluxo.luzMais`

> [DEF] A luz da cunha: `e_0 + e_k` e `e_0 − e_k`.

```lean
def luzMais (i : Fin 3) : Coordinate4 := Pi.single 0 1 + Pi.single i.succ 1
```

**def** `TGLExt.OSinalDoTempoSaiDoFluxo.luzMenos`

```lean
@[inherit_doc luzMais]
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.impulso_na_luzMais` (proof elided · prova elidida)

```lean
theorem impulso_na_luzMais (i : Fin 3) (χ : ℝ) : impulsoNoEixo i χ *ᵥ luzMais i = Real.exp χ • luzMais i := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.impulso_na_luzMenos` (proof elided · prova elidida)

```lean
theorem impulso_na_luzMenos (i : Fin 3) (χ : ℝ) : impulsoNoEixo i χ *ᵥ luzMenos i = Real.exp (-χ) • luzMenos i := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.impulso_na_tela` (proof elided · prova elidida)

> A tela da cunha fica parada.

```lean
theorem impulso_na_tela (i : Fin 3) (χ : ℝ) {j : Fin 4} (h0 : j ≠ 0) (hi : j ≠ i.succ) :
    impulsoNoEixo i χ *ᵥ Pi.single j 1 = (1:ℝ) • Pi.single j 1 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.impulsoNoEixo_guarda_eta` (proof elided · prova elidida)

> O impulso guarda `η`.

```lean
theorem impulsoNoEixo_guarda_eta (i : Fin 3) (χ : ℝ) : (impulsoNoEixo i χ)ᵀ * eta4 * impulsoNoEixo i χ = eta4 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.exp_ne` (proof elided · prova elidida)

```lean
theorem exp_ne {χ : ℝ} (hχ : χ ≠ 0) : Real.exp χ ≠ 1 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.na_base` (proof elided · prova elidida)

```lean
theorem na_base (B : Tensor4) (a b : Fin 4) :
    (Pi.single a 1 : Fin 4 → ℝ) ⬝ᵥ (B *ᵥ Pi.single b 1) = B a b := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.uma_cunha_da_o_sinal` (proof elided · prova elidida)

> ★★★★★ **UMA CUNHA DÁ O SINAL DO TEMPO.** Uma forma guardada pelo fluxo de uma cunha em um só instante `χ ≠ 0` tem sinais
> opostos no plano da cunha, `B_kk = −B_00`, e nenhum termo entre o plano e a tela.

```lean
theorem uma_cunha_da_o_sinal {B : Tensor4} {i : Fin 3} {χ : ℝ} (hχ : χ ≠ 0)
    (h : (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B) :
    B i.succ i.succ = -B 0 0 ∧ B i.succ 0 = -B 0 i.succ ∧
    ∀ j, j ≠ 0 → j ≠ i.succ → B 0 j = 0 ∧ B j 0 = 0 ∧ B i.succ j = 0 ∧ B j i.succ = 0 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.a_luz_da_cunha` (proof elided · prova elidida)

> ★★★★ As duas direções de luz da cunha são nulas em toda forma guardada.

```lean
theorem a_luz_da_cunha {B : Tensor4} {i : Fin 3} {χ : ℝ} (hχ : χ ≠ 0) (h : (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B) :
    luzMais i ⬝ᵥ (B *ᵥ luzMais i) = 0 ∧ luzMenos i ⬝ᵥ (B *ᵥ luzMenos i) = 0 := …
```

**def** `TGLExt.OSinalDoTempoSaiDoFluxo.GuardadaPelasCunhas`

> [DEF] `B` É GUARDADA PELAS TRÊS CUNHAS do ponto: pelo fluxo modular de cada uma, em todo instante.

```lean
def GuardadaPelasCunhas (B : Tensor4) : Prop := ∀ i χ, (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.um_instante_de_cada_cunha_basta` (proof elided · prova elidida)

> ★★★★★ TRÊS CUNHAS, UM INSTANTE DE CADA: a forma guardada é múltipla de `η`. Nenhuma simetria de `B` é suposta.

```lean
theorem um_instante_de_cada_cunha_basta {B : Tensor4}
    (h : ∀ i, ∃ χ : ℝ, χ ≠ 0 ∧ (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B) : B = B 0 0 • eta4 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.tres_cunhas_dao_a_metrica` (proof elided · prova elidida)

> ★★★★★ **TRÊS CUNHAS DÃO A MÉTRICA**: as formas guardadas pelos fluxos modulares das três cunhas são `c·η`.

```lean
theorem tres_cunhas_dao_a_metrica (B : Tensor4) : GuardadaPelasCunhas B ↔ ∃ c : ℝ, B = c • eta4 := …
```

**def** `TGLExt.OSinalDoTempoSaiDoFluxo.Movido`

> [DEF] `v` É MOVIDO pela cunha `i`: `v = M_χ w − w`, para algum instante.

```lean
def Movido (i : Fin 3) (v : Coordinate4) : Prop := ∃ (χ : ℝ) (w : Coordinate4), v = impulsoNoEixo i χ *ᵥ w - w
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.movido_sse` (proof elided · prova elidida)

> O que a cunha move é o plano dela.

```lean
theorem movido_sse (i : Fin 3) (v : Coordinate4) : Movido i v ↔ ∀ j, j ≠ 0 → j ≠ i.succ → v j = 0 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.o_tempo_e_a_reta_que_as_tres_movem` (proof elided · prova elidida)

> ★★★★★ **O TEMPO É A RETA QUE AS TRÊS CUNHAS MOVEM**: um deslocamento é movido pelo fluxo modular das três se e só se é
> múltiplo de `e_0`.

```lean
theorem o_tempo_e_a_reta_que_as_tres_movem (v : Coordinate4) : (∀ i, Movido i v) ↔ ∃ r : ℝ, v = r • Pi.single 0 1 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.nenhum_deslocamento_fica_parado` (proof elided · prova elidida)

> ★★★★ **NENHUM DESLOCAMENTO FICA PARADO** nas três cunhas. Leitura [ONTO]: não há tempo
> absoluto, há o tempo de cada moldura.

```lean
theorem nenhum_deslocamento_fica_parado {v : Coordinate4} (h : ∀ i, ∃ χ : ℝ, χ ≠ 0 ∧ impulsoNoEixo i χ *ᵥ v = v) : v = 0 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.a_energia_escolhe_o_sentido` (proof elided · prova elidida)

> ★★★★ **A ENERGIA ESCOLHE O SENTIDO**: um deslocamento `a` tem `η(a,p) ≥ 0` para toda luz futura `p` se e só se está no
> cone futuro fechado.

```lean
theorem a_energia_escolhe_o_sentido (a : Coordinate4) :
    (∀ p : Coordinate4, p 0 = Real.sqrt (p 1 ^ 2 + p 2 ^ 2 + p 3 ^ 2) → 0 ≤ a ⬝ᵥ (eta4 *ᵥ p)) ↔
      Real.sqrt (a 1 ^ 2 + a 2 ^ 2 + a 3 ^ 2) ≤ a 0 := …
```

**def** `TGLExt.OSinalDoTempoSaiDoFluxo.impulsoNaMoldura`

> [DEF] O fluxo da cunha `i` na moldura do ponto, lido nas coordenadas: `D·Λ_i(χ)·E`.

```lean
def impulsoNaMoldura (E D : TensorField4) (x : Coordinate4) (i : Fin 3) (χ : ℝ) : Tensor4 := D x * impulsoNoEixo i χ * E x
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.a_metrica_da_tetrada_sai_das_cunhas` (proof elided · prova elidida)

> ★★★★★ **A MÉTRICA DA TÉTRADA SAI DAS CUNHAS**: as formas dos deslocamentos do ponto guardadas pelos fluxos modulares das
> três cunhas da moldura `E` são exatamente `c·Eᵀ η E`.

```lean
theorem a_metrica_da_tetrada_sai_das_cunhas (hED : E x * D x = 1) (hDE : D x * E x = 1) (B : Tensor4) :
    (∀ i χ, (impulsoNaMoldura E D x i χ)ᵀ * B * impulsoNaMoldura E D x i χ = B) ↔
      ∃ c : ℝ, B = c • frameMetricField E x := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.a_perna_zero_e_o_tempo` (proof elided · prova elidida)

> ★★★★★ **A PERNA ZERO É O TEMPO**: os deslocamentos que as três cunhas da moldura movem são a reta da perna zero `D e_0`,
> e nela a métrica vale `1`.

```lean
theorem a_perna_zero_e_o_tempo (hED : E x * D x = 1) (hDE : D x * E x = 1) (v : Coordinate4) :
    ((∀ i, ∃ (χ : ℝ) (w : Coordinate4), v = impulsoNaMoldura E D x i χ *ᵥ w - w) ↔
      ∃ r : ℝ, v = r • (D x *ᵥ Pi.single 0 1)) ∧
    (D x *ᵥ Pi.single 0 1) ⬝ᵥ (frameMetricField E x *ᵥ (D x *ᵥ Pi.single 0 1)) = 1 := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.o_observador_nao_muda_a_metrica` (proof elided · prova elidida)

> ★★★★ **O OBSERVADOR NÃO MUDA A MÉTRICA**: trocar a moldura por uma transformação de Lorentz muda a reta do tempo e deixa a métrica no lugar. Leitura [ONTO]: o tempo é do
> observador; o sinal não é.

```lean
theorem o_observador_nao_muda_a_metrica (Λ : Tensor4) (hΛ : Λᵀ * eta4 * Λ = eta4) :
    frameMetricField (fun y => Λ * E y) x = frameMetricField E x := …
```

**def** `TGLExt.OSinalDoTempoSaiDoFluxo.GuardaOQueAsCunhasGuardam`

> [DEF] A CONEXÃO GUARDA O QUE AS CUNHAS GUARDAM: o transporte `ω_μ` deixa parada, em 1ª ordem, toda forma que os fluxos
> modulares das três cunhas deixam parada.

```lean
def GuardaOQueAsCunhasGuardam (U : Set Coordinate4) (ω : ConnectionField4) : Prop :=
  ∀ x ∈ U, ∀ μ, ∀ B, GuardadaPelasCunhas B → (ω x μ)ᵀ * B + B * ω x μ = 0
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.guarda_sse_de_lorentz` (proof elided · prova elidida)

> ★★★★ Isto é exatamente ser de Lorentz (`DeLorentz`). Leitura [ONTO]: a exigência é lida como o
> que os fluxos modulares pedem.

```lean
theorem guarda_sse_de_lorentz (U : Set Coordinate4) (ω : ConnectionField4) :
    GuardaOQueAsCunhasGuardam U ω ↔ DeLorentz U ω := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.a_regra_de_transporte_sai_do_fluxo` (proof elided · prova elidida)

> ★★★★★ **A REGRA DE TRANSPORTE SAI DO FLUXO MODULAR**: há uma só conexão que guarda o que as cunhas guardam e tem 1ª ordem
> nula, e ela é a conexão de spin da tétrada.

```lean
theorem a_regra_de_transporte_sai_do_fluxo (hU : IsOpen U) (hE : SmoothMatrixOn U E)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (ω : ConnectionField4) :
    (GuardaOQueAsCunhasGuardam U ω ∧ ∀ x ∈ U, ∀ u w, torcao E ω x u w = 0) ↔
      ∀ x ∈ U, ω x = conexaoDeSpin E D x := …
```

**theorem** `TGLExt.OSinalDoTempoSaiDoFluxo.os_dois_fluxos_escrevem_a_geometria` (proof elided · prova elidida)

> ★★★★★ **OS DOIS FLUXOS ESCREVEM A GEOMETRIA**, em álgebra de qualquer tipo. O fluxo modular das cunhas nos deslocamentos diz
> o que o transporte guarda; o cociclo de Connes diz a 1ª ordem. Juntos: a regra de transporte é uma só, e a 2ª ordem do cociclo
> é a curvatura de Riemann da métrica `Eᵀ η E`, lida nas pernas.

```lean
theorem os_dois_fluxos_escrevem_a_geometria (hU : IsOpen U) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (ω : ConnectionField4) (hω : SmoothConnectionOn U ω)
    (hG : GuardaOQueAsCunhasGuardam U ω)
    (h1 : ∀ x ∈ U, ∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)) :
    (∀ x ∈ U, ω x = conexaoDeSpin E D x) ∧
    ∀ x ∈ U, ∀ i j v t, Tendsto
      (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ v) (E x *ᵥ (coordinateCurvature (frameLeviCivita E D) x i j *ᵥ v)) t)) := …
```

### `TGLExt.OSinalEAsClassesDeSchaefer` · v421 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalEAsClassesDeSchaefer.lean)

> # O sinal e as classes de Schaefer numa só máquina
>
> Junta o Horn renomeável na fita (`TGLExt.OSinalNaFita`) com as classes lidas na forma da cláusula
> (`TGLExt.AsClassesDeSchaefer`).
>
> * `os_dois_horn_duais`: as duas definições de Horn dual, uma em cada módulo, são a mesma.
> * `as_cinco_e_o_pombo_cabem_na_soma_do_sinal`: toda fórmula das cinco classes (setas, Horn, Horn
>   dual, 1-válida, 0-válida) ou do pombo canônico é das setas, do pombo, Horn renomeável, 1-válida
>   ou 0-válida.
> * ★ `o_sinal_e_as_validas_numa_so_maquina`: uma só TM2 polinomial, recebendo só a fórmula, escreve
>   o bit SAT certo em toda fórmula das setas, do pombo canônico, Horn renomeável, 1-válida ou
>   0-válida.
> * `o_sinal_acrescenta_as_seis`: `tresETres` é Horn renomeável e não está nas seis classes nem no
>   pombo canônico.
> * `a_fuga_escapa_do_horn_renomeavel`: nenhuma fórmula fugida é Horn renomeável.
> * ★ `fora_das_seis_do_pombo_e_do_horn_renomeavel_e_a_fronteira`: decidir na fita fora das seis
>   classes, do pombo canônico e do Horn renomeável é `AFronteira`.
> * `o_resto_da_soma_do_sinal_e_a_fronteira`: o mesmo fora da soma que a máquina decide.
>
> As classes são lidas na forma da cláusula, com os lados contados com repetição. A classe afim
> entra só na parede: este módulo não a decide na fita. O critério dos lados dois a dois
> [KNOWN: Lewis, 1978]; as classes [KNOWN: Schaefer, 1978]. São resultados de classe: não provam
> nem refutam `AFronteira`, que segue [OPEN].
> Sem sorry, sem axiom.

**theorem** `TGLExt.OSinalEAsClassesDeSchaefer.os_dois_horn_duais` (proof elided · prova elidida)

> As duas definições de Horn dual (no máximo um lado negativo em cada cláusula), a de
>     `TGLExt.AsClassesDeSchaefer` e a de `TGLExt.AOperacaoEOSinal`, são a mesma.

```lean
theorem os_dois_horn_duais (f : FormulaCrua) :
    TGLExt.AsClassesDeSchaefer.EHornDual f ↔ TGLExt.AOperacaoEOSinal.EHornDual f := …
```

**theorem** `TGLExt.OSinalEAsClassesDeSchaefer.as_cinco_e_o_pombo_cabem_na_soma_do_sinal` (proof elided · prova elidida)

> Toda fórmula das cinco classes ou do pombo canônico é das setas, do pombo, Horn renomeável,
>     1-válida ou 0-válida: Horn e Horn dual são Horn renomeáveis.

```lean
theorem as_cinco_e_o_pombo_cabem_na_soma_do_sinal (f : FormulaCrua)
    (h : TGLExt.AsClassesDeSchaefer.CincoClassesDeSchaefer f ∨ OPombo f) :
    (AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ∨
      TGLExt.AsClassesDeSchaefer.UmValida f ∨ TGLExt.AsClassesDeSchaefer.ZeroValida f := …
```

**theorem** `TGLExt.OSinalEAsClassesDeSchaefer.o_sinal_e_as_validas_numa_so_maquina` (proof elided · prova elidida)

> ★ O SINAL E AS VÁLIDAS NUMA SÓ MÁQUINA: uma só TM2 polinomial, recebendo só a fórmula, escreve
>     o bit SAT certo em toda fórmula das setas, do pombo canônico, Horn renomeável, 1-válida ou
>     0-válida.

```lean
theorem o_sinal_e_as_validas_numa_so_maquina :
    DecideNaFitaEm (fun f => (AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ∨
      TGLExt.AsClassesDeSchaefer.UmValida f ∨ TGLExt.AsClassesDeSchaefer.ZeroValida f) := …
```

**theorem** `TGLExt.OSinalEAsClassesDeSchaefer.o_sinal_acrescenta_as_seis` (proof elided · prova elidida)

> A fórmula `tresETres` (`x₀ ∨ x₁ ∨ x₂` e `¬x₃ ∨ ¬x₄ ∨ ¬x₅`) é Horn renomeável e não está em
>     nenhuma das seis classes nem no pombo canônico.

```lean
theorem o_sinal_acrescenta_as_seis :
    HornRenomeavel tresETres ∧
      ¬ (TGLExt.AsClassesDeSchaefer.SeisClassesDeSchaefer tresETres ∨ OPombo tresETres) := …
```

**theorem** `TGLExt.OSinalEAsClassesDeSchaefer.a_fuga_escapa_do_horn_renomeavel` (proof elided · prova elidida)

> Nenhuma fórmula fugida é Horn renomeável: dois a dois, os lados da tautologia da fuga
>     (`x₀ ∨ x₁ ∨ ¬x₀ ∨ ¬x₁ ∨ ¬x₁`) pedem a letra `1` falsa, a letra `0` ou a `1` verdadeira, e a
>     letra `1` verdadeira ou a `0` falsa.

```lean
theorem a_fuga_escapa_do_horn_renomeavel (f : FormulaCrua) :
    ¬ HornRenomeavel (TGLExt.AsClassesDeSchaefer.fugaDeSchaefer f) := …
```

**theorem** `TGLExt.OSinalEAsClassesDeSchaefer.fora_das_seis_do_pombo_e_do_horn_renomeavel_e_a_fronteira` (proof elided · prova elidida)

> ★ FORA DAS SEIS CLASSES, DO POMBO E DO HORN RENOMEÁVEL É A FRONTEIRA: uma TM2 polinomial que
>     escreva o bit SAT certo em toda fórmula fora das seis classes, do pombo canônico e do Horn
>     renomeável existe se e só se `AFronteira`.

```lean
theorem fora_das_seis_do_pombo_e_do_horn_renomeavel_e_a_fronteira :
    AFronteiraForaDe (fun f => TGLExt.AsClassesDeSchaefer.SeisClassesDeSchaefer f ∨ OPombo f ∨
      HornRenomeavel f) ↔ AFronteira := …
```

**theorem** `TGLExt.OSinalEAsClassesDeSchaefer.o_resto_da_soma_do_sinal_e_a_fronteira` (proof elided · prova elidida)

> Fora da soma que a máquina decide (setas, pombo canônico, Horn renomeável, 1-válida,
>     0-válida) é a fronteira: uma TM2 polinomial que escreva o bit SAT certo em toda fórmula fora
>     dela existe se e só se `AFronteira`.

```lean
theorem o_resto_da_soma_do_sinal_e_a_fronteira :
    AFronteiraForaDe (fun f => (AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ∨
      TGLExt.AsClassesDeSchaefer.UmValida f ∨ TGLExt.AsClassesDeSchaefer.ZeroValida f) ↔
      AFronteira := …
```

### `TGLExt.OSinalNaFita` · v421 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalNaFita.lean)

> # Horn renomeável e a fronteira de um sinal
>
> O passo nos dois sinais, a propagação de Horn e as passadas do inverso e da cláusula vazia decidem
> Horn renomeável na fita. Com a passada dos lados dois a dois, uma única máquina decide as setas, o
> pombo canônico e Horn renomeável. A passada de um sinal reduz a faixa de três lados à fronteira.
>
> Prova-se, sem hipótese: `o_horn_renomeavel_na_maquina_padrao : DecideNaFitaEm HornRenomeavel`;
> `as_setas_o_pombo_e_o_horn_renomeavel_na_maquina_padrao`, a soma das três classes numa só TM2;
> e `tres_lados_de_um_sinal_sse_a_fronteira : DecideNaFitaEm TresLadosDeUmSinal ↔ AFronteira`.
> [KNOWN: Lewis, 1978; Schaefer, 1978; Garey e Johnson, 1979.] São dois resultados de classe e
> uma face equivalente: não provam nem refutam `AFronteira`, que segue [OPEN].

**theorem** `TGLExt.OSinalNaFita.o_horn_renomeavel_na_maquina_padrao` (proof elided · prova elidida)

> Horn renomeável é decidido na fita por uma TM2 polinomial.

```lean
theorem o_horn_renomeavel_na_maquina_padrao : DecideNaFitaEm HornRenomeavel := …
```

**theorem** `TGLExt.OSinalNaFita.as_setas_o_pombo_e_o_horn_renomeavel_na_maquina_padrao` (proof elided · prova elidida)

> As setas, o pombo canônico e Horn renomeável são decididos por uma única TM2 polinomial.

```lean
theorem as_setas_o_pombo_e_o_horn_renomeavel_na_maquina_padrao :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ HornRenomeavel f) := …
```

**theorem** `TGLExt.OSinalNaFita.tres_lados_de_um_sinal_sse_a_fronteira` (proof elided · prova elidida)

> Decidir na fita as fórmulas de até três lados de um sinal equivale a `AFronteira`.

```lean
theorem tres_lados_de_um_sinal_sse_a_fronteira :
    DecideNaFitaEm TresLadosDeUmSinal ↔ AFronteira := …
```

