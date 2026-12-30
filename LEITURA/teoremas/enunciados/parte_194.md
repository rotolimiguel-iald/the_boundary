<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 194 of 224 · parte 194 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_193.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_195.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ARedeDeCunhasTangentes` · v421 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARedeDeCunhasTangentes.lean)

> # A rede de cunhas tangentes do atlas curvo, com Bisognano–Wichmann e KMS
>
> Caso curvo da ponte com Einstein. Sobre `OClausiusLocalEALeiNoPonto` e `AInclusaoModularMeioLateral`.
> Em cada ponto `x` de cada carta do registro gravitacional, a moldura `e` do ponto
> (`ACinematicaDoAtlasCurvo.moldura`) lê o espaço tangente como o espaço de Minkowski. Este módulo lê, em
> cada ponto, as cunhas desse espaço tangente como cunhas da rede do campo de Maxwell livre no espaço
> plano. As álgebras são as dessa única rede plana, com translação nula: cada uma depende só de `L`, não
> de `x`, do registro nem da fonte.
>
> 1. Toda cunha de Lorentz tangente, de qualquer das quatro componentes, lida na moldura, está na família
>    de cunhas tangentes do ponto (`toda_cunha_de_lorentz_na_moldura`), e a cunha tangente lida na moldura
>    é a cunha `L·W_R` da rede plana, ponto a ponto nas coordenadas (`a_cunha_tangente_e_a_da_rede`).
> 2. A rede de cunhas tangentes: a cada cunha tangente de cada ponto a rede plana de Maxwell dá a álgebra
>    da cunha `L·W_R`, com o vácuo cíclico e separador, a condição KMS a `β = 1` para o fluxo da cunha,
>    a forma de Bisognano–Wichmann (o fluxo modular é o impulso da cunha) e a mesma temperatura em toda
>    cunha (`a_rede_de_cunhas_tangentes`).
> 3. O horizonte local de Rindler de toda tela: para toda tela `(i, x, d)` do atlas há uma cunha tangente
>    `L·W_R` em `x` com `L⁻¹ e d = (1, 1, 0, 0)`, o gerador do horizonte da cunha direita; o
>    gerador está na borda da cunha, é nulo e é limite de pontos da cunha; e a rede dá a essa cunha as
>    três pernas, KMS e BW (`toda_tela_e_horizonte_de_uma_cunha_tangente`).
> 4. Parede (`a_rede_tangente_nao_decide_clausius`): a moldura de um ponto só lê a métrica do ponto
>    (`a_moldura_so_le_a_metrica`). O vácuo plano e o feixe de luz (`OClausiusLocalEALeiNoPonto`) têm a
>    mesma métrica, logo as mesmas molduras, as mesmas cunhas tangentes e, em toda tela, a mesma cunha
>    da rede com as três pernas, KMS e BW; no vácuo a H3 nomeada vale, no feixe ela falha. A rede de
>    cunhas tangentes com BW e KMS não decide o predicado de Clausius: o que falta é a lei de campo no
>    ponto (`OClausiusLocalEALeiNoPonto.a_h3_nomeada_sse_a_lei_no_ponto`).
>
> Estatuto: [REAL] o compilado. A rede é a do espaço tangente (a rede de Minkowski lida pela moldura em
> cada ponto), não uma rede de álgebras sobre o espaço-tempo curvo: Bisognano–Wichmann e KMS são os do
> campo livre no espaço plano. [OPEN]: a rede sobre a variedade curva, com estados de Hadamard (a
> dinâmica do caso curvo); a covariância local do predicado de Clausius; a solução global da lei de
> campo.

**def** `TGLExt.ARedeDeCunhasTangentes.cunhaNaMoldura`

> A cunha tangente `L·W_R` lida na moldura `e`: `{v | L⁻¹ e v ∈ cunha direita}`.

```lean
def cunhaNaMoldura (e : Matrix (Fin 4) (Fin 4) ℝ) (L : LorentzGrp) : Set (Fin 4 → ℝ) :=
  {v | (L⁻¹).val *ᵥ (e *ᵥ v) ∈ cunhaTangente}
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.toda_cunha_de_lorentz_na_moldura` (proof elided · prova elidida)

> [KERNEL] ★★ TODA CUNHA DE LORENTZ TANGENTE ESTÁ NA FAMÍLIA DO PONTO: para todo `L` de Lorentz (das
>     quatro componentes), a cunha `L·W_R` lida na moldura `e` é uma cunha tangente da família
>     `cunhasNaMoldura e`. Se `L₀₀ < 0`, é a mesma cunha de `L·T`, que é ortócrona.

```lean
theorem toda_cunha_de_lorentz_na_moldura (e : Matrix (Fin 4) (Fin 4) ℝ) (L : LorentzGrp) :
    cunhaNaMoldura e L ∈ cunhasNaMoldura e := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.mulVec_lorentz_inv` (proof elided · prova elidida)

```lean
theorem mulVec_lorentz_inv (L : LorentzGrp) (v : Fin 4 → ℝ) :
    L.val *ᵥ ((L⁻¹).val *ᵥ v) = v := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.cunha_da_rede_nas_coordenadas` (proof elided · prova elidida)

> [KERNEL] ★ A cunha da rede plana `L·W_R`, nas coordenadas: `x ∈ L·W_R ↔ L⁻¹ x ∈ cunha direita`.

```lean
theorem cunha_da_rede_nas_coordenadas (L : LorentzGrp) (x : Spacetime) :
    x ∈ action L '' physicalRightWedge ↔ (L⁻¹).val *ᵥ (fun i => x i) ∈ cunhaTangente := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.a_cunha_tangente_e_a_da_rede` (proof elided · prova elidida)

> [KERNEL] ★★ A CUNHA TANGENTE É A CUNHA DA REDE: `v` está na cunha tangente `L·W_R` lida na
>     moldura `e` se e só se o ponto de coordenadas `e v` está na cunha `L·W_R` da rede plana.

```lean
theorem a_cunha_tangente_e_a_da_rede (e : Matrix (Fin 4) (Fin 4) ℝ) (L : LorentzGrp)
    (v : Fin 4 → ℝ) :
    v ∈ cunhaNaMoldura e L ↔ coordinateEquiv.symm (e *ᵥ v) ∈ action L '' physicalRightWedge := …
```

**def** `TGLExt.ARedeDeCunhasTangentes.elementoDaRede`

> O elemento da rede plana para a cunha `L·W_R` com o vértice no ponto (translação nula).

```lean
def elementoDaRede (L : generatedLorentz) : PoincareEl := ⟨L, 0⟩
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.regiao_do_elemento` (proof elided · prova elidida)

```lean
theorem regiao_do_elemento (L : generatedLorentz) :
    (elementoDaRede L).region physicalRightWedge = action L.val '' physicalRightWedge := …
```

**def** `TGLExt.ARedeDeCunhasTangentes.PernasKMSEBW`

> As três pernas, KMS, Bisognano–Wichmann e a temperatura do impulso, para a cunha
>     `g.region W_R` da rede plana de Maxwell.

```lean
def PernasKMSEBW (g : PoincareEl) : Prop := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.pernas_kms_e_bw` (proof elided · prova elidida)

> [KERNEL] Toda cunha da família da rede plana tem as três pernas, KMS, BW e a temperatura do
>     impulso.

```lean
theorem pernas_kms_e_bw (g : PoincareEl) : PernasKMSEBW g := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.a_rede_de_cunhas_tangentes` (proof elided · prova elidida)

> [KERNEL] ★★★ A REDE DE CUNHAS TANGENTES DO ATLAS CURVO: em todo ponto `x` de toda carta, para todo
>     `L` do grupo das cunhas, a cunha tangente `L·W_R` lida na moldura do ponto está na família de cunhas
>     tangentes do ponto, é a cunha `L·W_R` da rede plana nas coordenadas da moldura, e a rede dá a ela o
>     vácuo cíclico e separador, KMS a `β = 1`, Bisognano–Wichmann e a mesma temperatura do impulso.

```lean
theorem a_rede_de_cunhas_tangentes {ι : Type} (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i)) (i : ι) (x : Coordinate4) (L : generatedLorentz) :
    cunhaNaMoldura (moldura (R i) x) L.val ∈ cunhasNaMoldura (moldura (R i) x) ∧
      (∀ v, v ∈ cunhaNaMoldura (moldura (R i) x) L.val ↔
        coordinateEquiv.symm (moldura (R i) x *ᵥ v) ∈
          (elementoDaRede L).region physicalRightWedge) ∧
      PernasKMSEBW (elementoDaRede L) := …
```

**def** `TGLExt.ARedeDeCunhasTangentes.reflexaoMat`

> A reflexão `diag(−1, −1, 1, 1)`: leva `−(1, 1, 0, 0)` a `(1, 1, 0, 0)`.

```lean
def reflexaoMat : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![-1, -1, 1, 1]
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.reflexao_isLorentz` (proof elided · prova elidida)

```lean
theorem reflexao_isLorentz : IsLorentz reflexaoMat := …
```

**def** `TGLExt.ARedeDeCunhasTangentes.reflexao`

```lean
def reflexao : LorentzGrp := ⟨reflexaoMat, reflexao_isLorentz⟩
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.reflexao_inv_val` (proof elided · prova elidida)

```lean
theorem reflexao_inv_val : (reflexao⁻¹).val = reflexaoMat := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.reflexao_da_nula_passada` (proof elided · prova elidida)

```lean
theorem reflexao_da_nula_passada : reflexaoMat *ᵥ (-nulaBase) = nulaBase := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.o_gerador_e_borda` (proof elided · prova elidida)

> O gerador `(1, 1, 0, 0)` está na borda da cunha direita: não está nela, é nulo, e é limite de
>     pontos dela (`(1, 1 + ε, 0, 0)`, `ε > 0`).

```lean
theorem o_gerador_e_borda :
    nulaBase ∉ cunhaTangente ∧ tensorQuad eta4 nulaBase = 0 ∧
      ∀ ε : ℝ, 0 < ε → nulaBase + ε • (Pi.single 1 1 : Fin 4 → ℝ) ∈ cunhaTangente := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.toda_tela_e_horizonte_de_uma_cunha_tangente` (proof elided · prova elidida)

> [KERNEL] ★★★ A DIREÇÃO DE TODA TELA DO ATLAS É UM GERADOR DO HORIZONTE DE UMA CUNHA
>     TANGENTE COM BW E KMS: para toda tela `(i, x, d)` (direção nula não nula `d` no ponto `x`), há `L`
>     de Lorentz tal que `L⁻¹ e d = (1, 1, 0, 0)`, com `e` a moldura do ponto, isto é, `e d` é a imagem
>     por `L` do gerador do horizonte da cunha direita; essa cunha está na família do ponto, é a cunha `L·W_R` da rede plana nas
>     coordenadas, e a rede dá a ela as três pernas, KMS, BW e a temperatura do impulso.

```lean
theorem toda_tela_e_horizonte_de_uma_cunha_tangente {ι : Type} (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i)) (p : H3Index U R) :
    ∃ L : LorentzGrp,
      (L⁻¹).val *ᵥ (moldura (R p.1.1) p.1.2.1 *ᵥ p.1.2.2) = nulaBase ∧
      cunhaNaMoldura (moldura (R p.1.1) p.1.2.1) L ∈ cunhasNaMoldura (moldura (R p.1.1) p.1.2.1) ∧
      (∀ v, v ∈ cunhaNaMoldura (moldura (R p.1.1) p.1.2.1) L ↔
        coordinateEquiv.symm (moldura (R p.1.1) p.1.2.1 *ᵥ v) ∈ action L '' physicalRightWedge) ∧
      ∃ g : PoincareEl, g.region physicalRightWedge = action L '' physicalRightWedge ∧
        PernasKMSEBW g := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.a_moldura_so_le_a_metrica` (proof elided · prova elidida)

> [KERNEL] ★★ A MOLDURA SÓ LÊ A MÉTRICA: dois registros com a mesma métrica no ponto `x`, com `x` nos dois
>     domínios, têm a mesma moldura em `x`, logo as mesmas cunhas tangentes e a mesma rede de cunhas em `x`.

```lean
theorem a_moldura_so_le_a_metrica {U U' : Set Coordinate4} (R : GravitationalResponseRecord U)
    (R' : GravitationalResponseRecord U') {x : Coordinate4} (hx : x ∈ U) (hx' : x ∈ U')
    (h : recordMetric R x = recordMetric R' x) : moldura R x = moldura R' x := …
```

**theorem** `TGLExt.ARedeDeCunhasTangentes.a_rede_tangente_nao_decide_clausius` (proof elided · prova elidida)

> [KERNEL] ★★★ PAREDE — A REDE TANGENTE NÃO DECIDE CLAUSIUS: o vácuo plano e o feixe de luz têm a
>     mesma moldura em todo ponto (logo as mesmas cunhas tangentes e a mesma rede de cunhas); em toda
>     tela do feixe há a cunha tangente do horizonte local com as três pernas, KMS e BW; no vácuo a H3
>     nomeada vale e no feixe ela falha (para todo `η`).

```lean
theorem a_rede_tangente_nao_decide_clausius (eta : ℝ) :
    (∀ x : Coordinate4, moldura (AuditF23Flat.flatRecordS 0) x =
      moldura (AuditF23Flat.flatRecordS sLuz) x) ∧
    (∀ p : H3Index (fun _ : Unit => (univ : Set Coordinate4))
        (fun _ => AuditF23Flat.flatRecordS sLuz),
      ∃ L : LorentzGrp,
        (L⁻¹).val *ᵥ (moldura (AuditF23Flat.flatRecordS sLuz) p.1.2.1 *ᵥ p.1.2.2) = nulaBase ∧
        ∃ g : PoincareEl, g.region physicalRightWedge = action L '' physicalRightWedge ∧
          PernasKMSEBW g) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => AuditF23Flat.flatRecordS 0) (fun _ => AuditF23Flat.flatScreensS 0) ∧
    ¬ NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz) := …
```

### `TGLExt.ARelatividadeGeralNoLimite` · v421 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARelatividadeGeralNoLimite.lean)

> # A relatividade geral no limite: o zero da birefringência é o resgate, não a falta
>
> Leitura [ONTO]: o zero da birefringência é o resgate da relatividade geral no limite
> assintótico; a relatividade geral é o limite clássico da TGL (correspondência, não disputa).
> Esta pedra liga, em teorema, os zeros de `ABirefringenciaDoVacuo` e de `ATorcaoNaLuz` a esse
> resgate, para a conexão da Ponte `Γ = Γ̊ + K` com a torção tracial de amplitude
> `A = (θ_M / ((n−1)ℓ))·u`, `θ_M = arcsin √betatgl` (`TracialTorsion`; a escala `ℓ` é [INPUT]).
>
> 1. NA LUZ, O RESGATE É EXATO (para todo `betatgl` e toda `ℓ`, sem limite):
>    o autoparalelo nulo é a geodésica nula reparametrizada
>    (`ATorcaoNaLuz.na_luz_a_torcao_da_ponte_so_reparametriza`); o símbolo do fóton com o eixo axial
>    da Ponte é o de Maxwell sem CFJ (`ABirefringenciaDoVacuo.a_birefringencia_do_vacuo_na_tgl`),
>    logo as duas helicidades andam em `ω² = κ²`; e o gráviton anda no cone (`c_g = c`).
> 2. FORA DA LUZ, O RESGATE É ASSINTÓTICO:
>    ★★ `o_desvio_e_linear_na_torcao`: o desvio da trajetória é linear na amplitude `A`.
>    ★★★ `o_desvio_do_massivo_some_no_limite`: com a amplitude `s(ℓ) → 0`, o desvio tende a zero:
>    o autoparalelo massivo volta à geodésica de Levi-Civita.
>    ★★★ `o_einstein_da_ponte_tende_ao_de_levi_civita`: pela forma fechada do kernel
>    (`TracialTorsion.einstein_closed_form`), `G_{bd}(ℓ) → G̊_{bd}`: o tensor de Einstein da Ponte
>    tende ao da relatividade geral.
>    ★★ `a_amplitude_da_ponte_some_no_limite_assintotico`: `θ_M/((n−1)ℓ) → 0` quando `ℓ → ∞`.
>    ★ `a_amplitude_da_ponte_some_com_betatgl`: `arcsin √b / ((n−1)ℓ) → 0` quando `b → 0`.
> 3. ★★★★ `a_tgl_resgata_a_relatividade_geral`: tudo num só termo.
>
> Leitura do zero: a TGL prevê birefringência do vácuo 0 e `c_g = c` porque, na luz, a conexão da
> Ponte já é a da relatividade geral; e fora da luz a diferença é de ordem `θ_M/ℓ` e some no limite
> assintótico. Uma detecção de birefringência do vácuo, ou de `c_g ≠ c`, refutaria esse resgate.
>
> O que NÃO está aqui: a convergência das soluções da equação de campo (só a do tensor de Einstein
> ponto a ponto, com `∇̊A` escalado com `A`); a identificação de `ℓ` (segue [INPUT]); a equivalência
> dos limites `ℓ → ∞` e “clássico” de `GeometryFluctuation.classical_limit` (outro limite, por
> agregação). `AFronteira` segue [OPEN]. Sem sorry, sem axiom.

**theorem** `TGLExt.ARelatividadeGeralNoLimite.pareia_escala` (proof elided · prova elidida)

```lean
theorem pareia_escala (s : ℝ) (u v : ι → ℝ) : pareia (fun c => s * u c) v = s * pareia u v := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.raise_escala` (proof elided · prova elidida)

```lean
theorem raise_escala (gi : ι → ι → ℝ) (s : ℝ) (u : ι → ℝ) (a : ι) :
    raise gi (fun d => s * u d) a = s * raise gi u a := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.divA_escala` (proof elided · prova elidida)

```lean
theorem divA_escala (gi : ι → ι → ℝ) (s : ℝ) (DU : ι → ι → ℝ) :
    divA gi (fun a e => s * DU a e) = s * divA gi DU := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.normSq_escala` (proof elided · prova elidida)

```lean
theorem normSq_escala (gi : ι → ι → ℝ) (s : ℝ) (u : ι → ℝ) :
    normSq gi (fun d => s * u d) = s ^ 2 * normSq gi u := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.o_desvio_e_linear_na_torcao` (proof elided · prova elidida)

> ★★ O desvio da trajetória é linear na amplitude da torção.

```lean
theorem o_desvio_e_linear_na_torcao (g gi : ι → ι → ℝ) (s : ℝ) (u v : ι → ℝ) (a : ι) :
    desvio g gi (fun c => s * u c) v a = s * desvio g gi u v a := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.o_desvio_do_massivo_some_no_limite` (proof elided · prova elidida)

> ★★★ O DESVIO DO MASSIVO SOME NO LIMITE: com a amplitude `s(ℓ) → 0`, o desvio de toda
>     trajetória (nula ou não) tende a zero: o autoparalelo volta à geodésica de Levi-Civita.

```lean
theorem o_desvio_do_massivo_some_no_limite (g gi : ι → ι → ℝ) (u v : ι → ℝ) (a : ι)
    (s : ℝ → ℝ) (hs : Tendsto s atTop (𝓝 0)) :
    Tendsto (fun ℓ => desvio g gi (fun c => s ℓ * u c) v a) atTop (𝓝 0) := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.o_einstein_da_ponte_tende_ao_de_levi_civita` (proof elided · prova elidida)

> ★★★ O EINSTEIN DA PONTE TENDE AO DE LEVI-CIVITA: com `A = s(ℓ)·u`, `∇̊A = s(ℓ)·∇̊u` e
>     `s(ℓ) → 0`, o tensor de Einstein da conexão da Ponte (forma fechada do kernel) tende ao
>     tensor de Einstein da relatividade geral, componente a componente.

```lean
theorem o_einstein_da_ponte_tende_ao_de_levi_civita (g gi : ι → ι → ℝ)
    (hg : ∀ i j, g i j = g j i) (hinv : ∀ i j, ∑ k, g i k * gi k j = kd i j)
    (hgi : ∀ i j, gi i j = gi j i) (Ric0 : ι → ι → ℝ) (u : ι → ℝ) (DU : ι → ι → ℝ)
    (s : ℝ → ℝ) (hs : Tendsto s atTop (𝓝 0)) (Ric : ℝ → ι → ι → ℝ)
    (hRic : ∀ ℓ b d, Ric ℓ b d = Ric0 b d - ((Fintype.card ι : ℝ) - 2) * (s ℓ * DU d b)
        - g d b * divA gi (fun a e => s ℓ * DU a e)
        + ((Fintype.card ι : ℝ) - 2) * (s ℓ * u b * (s ℓ * u d)
          - g d b * normSq gi (fun a => s ℓ * u a)))
    (b d : ι) :
    Tendsto (fun ℓ => einsteinOf g gi (Ric ℓ) b d) atTop (𝓝 (einsteinOf g gi Ric0 b d)) := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.a_amplitude_da_ponte_some_no_limite_assintotico` (proof elided · prova elidida)

> ★★ A amplitude da Ponte some no limite assintótico: `θ_M / ((n−1)ℓ) → 0` quando `ℓ → ∞`,
>     com `θ_M = arcsin √betatgl`.

```lean
theorem a_amplitude_da_ponte_some_no_limite_assintotico (betatgl m : ℝ) :
    Tendsto (fun ℓ : ℝ => Real.arcsin (Real.sqrt betatgl) / (m * ℓ)) atTop (𝓝 0) := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.a_amplitude_da_ponte_some_com_betatgl` (proof elided · prova elidida)

> ★ A amplitude da Ponte some com o acoplamento: `arcsin √b / ((n−1)ℓ) → 0` quando `b → 0`.

```lean
theorem a_amplitude_da_ponte_some_com_betatgl (m ℓ : ℝ) :
    Tendsto (fun b : ℝ => Real.arcsin (Real.sqrt b) / (m * ℓ)) (𝓝 0) (𝓝 0) := …
```

**theorem** `TGLExt.ARelatividadeGeralNoLimite.a_tgl_resgata_a_relatividade_geral` (proof elided · prova elidida)

> ★★★★ A TGL RESGATA A RELATIVIDADE GERAL.
>     (i) NA LUZ, EXATO: para toda métrica e toda amplitude `A` da torção da Ponte, o autoparalelo
>     nulo só se reparametriza (mesma curva que a geodésica nula);
>     (ii) o símbolo do fóton com o eixo axial da Ponte, com qualquer acoplamento `lam`, é o de
>     Maxwell sem torção: birefringência do vácuo zero;
>     (iii) o gráviton anda no cone: `c_g = c`;
>     (iv) FORA DA LUZ, NO LIMITE ASSINTÓTICO: com a amplitude da Ponte
>     `A_ℓ = (arcsin √betatgl / ((n−1)ℓ))·u`, o desvio de toda trajetória tende a zero quando
>     `ℓ → ∞`;
>     (v) e o tensor de Einstein da Ponte tende ao de Levi-Civita.

```lean
theorem a_tgl_resgata_a_relatividade_geral (betatgl : ℝ)
    (g gi : ι → ι → ℝ) (hg : ∀ i j, g i j = g j i)
    (hinv : ∀ i j, ∑ k, g i k * gi k j = kd i j) (hgi : ∀ i j, gi i j = gi j i)
    (u : ι → ℝ) (DU : ι → ι → ℝ) (Ric0 : ι → ι → ℝ) (Ric : ℝ → ι → ι → ℝ)
    (hRic : ∀ ℓ b d, Ric ℓ b d = Ric0 b d - ((Fintype.card ι : ℝ) - 2)
        * (Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * DU d b)
        - g d b * divA gi (fun a e =>
            Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * DU a e)
        + ((Fintype.card ι : ℝ) - 2)
          * (Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u b
              * (Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u d)
            - g d b * normSq gi (fun a =>
                Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u a)))
    (g4 : Fin 4 → Fin 4 → ℝ) (hg4 : ∀ i j, g4 i j = g4 j i) (A4 : Fin 4 → ℝ) (lam : ℝ)
    (p : EuclideanSpace ℝ (Fin 3)) :
    (∀ (A v : ι → ℝ), quadrado g v = 0 → ∀ a, desvio g gi A v a = pareia A v * v a) ∧
      (∀ (k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4),
        maxwellCFJ (fun μ => lam * eixoAxial g4 A4 μ) k ε ν = maxwellCFJ 0 k ε ν) ∧
      (-(‖p‖ + ‖p‖) ^ 2 + ‖p + p‖ ^ 2 = 0) ∧
      (∀ (v : ι → ℝ) (a : ι), Tendsto (fun ℓ => desvio g gi (fun c =>
          Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u c) v a)
          atTop (𝓝 0)) ∧
      (∀ b d, Tendsto (fun ℓ => einsteinOf g gi (Ric ℓ) b d) atTop
          (𝓝 (einsteinOf g gi Ric0 b d))) := …
```

### `TGLExt.ASombraDoGravitonEALeitura` · v421 · 49 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ASombraDoGravitonEALeitura.lean)

> # A SOMBRA DO GRÁVITON É A LEITURA DE UM LADO DO PAR, NÃO A PROJEÇÃO DA AMPLITUDE
>
> O mapa de sombra `π(h) = h_{μν} γ^μ γ^ν`, de `Sym²(ℝ^{1,3})` em `End(S)` (`mapaDeSombra`), e o elétron `ψ = π(h)·χ`
> (`eletronDoPacote`), sobre `TGL.GravitonShadow`, `TGLExt.Par`, `TGLExt.LinearizedSpin2` e `TGLExt.SpinorObstruction`.
>
> O que esta pedra PROVA (sem sorry, sem axiom):
>
> * §1 ★★ `o_mapa_de_sombra_le_so_o_traco`: para TODA família `γ` que cumpre a relação de Clifford na
>   assinatura do kernel (`eta4`) e todo `h` simétrico, `π(h) = (η^{μν} h_{μν})·1`. O mapa é entrelaçante
>   porque só lê o traço: é a parte de spin 0 de `h`.
> * §1 ★★ `o_graviton_tt_nao_tem_sombra`: nas duas polarizações do gráviton do kernel (`ePlus`, `eCross`,
>   hélice ±2), `π(a·e₊ + b·e×) = 0`. O spin 2 não passa pelo mapa. `o_mapa_ve_o_escalar`: `π(η) = 4·1`.
> * §1 ★ `o_eletron_do_pacote_e_o_espinor_de_referencia`: o elétron `ψ = π(h)·χ` é `(η^{μν}h_{μν})·χ`,
>   o espinor de referência vezes um número; o spin ½ vem de `χ`, não de `h`, e no gráviton TT é `0`.
> * §1 `as_gamas_de_dirac`: a relação de Clifford tem habitante (as gamas de Dirac em `ℂ² ⊗ ℂ²`), e
>   `o_zero_nao_e_clifford`: as gamas nulas (`0`) não a cumprem.
> * §2 ★★ `a_leitura_de_um_lado_comuta`: a leitura de um lado do par (o traço parcial `ptr` do kernel)
>   comuta com os giros: `ptr((U ⊗ V) X (Uᴴ ⊗ Vᴴ)) = U (ptr X) Uᴴ` quando `Vᴴ V = 1`;
>   `a_leitura_preserva_o_traco`; `a_leitura_do_par_e_o_meio`: na sombra finita do gráviton
>   (o projetor de Bell) a leitura é `½·1`, não nula.
> * §2 ★ `a_volta_no_par_e_a_identidade`: a volta de 2π age em cada psíon como `−1` e no par como
>   `(−1) ⊗ (−1) = 1`: o par de dois psíons tem spin inteiro; `a_volta_nao_mexe_na_leitura`: na leitura
>   de um psíon a volta age como `1`.
> * §3 PAREDE `a_amplitude_nao_tem_sombra`: toda projeção ℝ-linear das amplitudes do par
>   (`Fin 2 × Fin 2 → ℂ`) nas de um psíon (`Fin 2 → ℂ`) que entrelace a volta de 2π é nula (o selado
>   `no_linear_map_integer_to_half_spin`, aplicado aqui).
> * ★★★ `a_sombra_do_graviton_e_a_leitura`: a conjunção.
>
> O que esta pedra NÃO afirma: não constrói o elétron físico (carga, massa e estatística seguem [OPEN]); a
> identificação do psíon com o elétron é [ONTO]; o espaço do par (`Fin 2 × Fin 2`, ℂ) e o setor TT
> (`Fin 4`, ℝ) seguem espaços distintos (como em `TGLExt.Par`). Não move o gate. Validade não é creditação.

**def** `TGLExt.ASombraDoGraviton.Clifford`

> A relação de Clifford na assinatura do kernel: `γ^μ γ^ν + γ^ν γ^μ = 2 η^{μν} · 1`.

```lean
def Clifford (γ : Fin 4 → Matrix n n ℂ) : Prop :=
  ∀ μ ν : Fin 4, γ μ * γ ν + γ ν * γ μ = (2 * (eta4 μ ν : ℂ)) • (1 : Matrix n n ℂ)
```

**def** `TGLExt.ASombraDoGraviton.mapaDeSombra`

> O mapa de sombra: `π(h) = Σ h_{μν} γ^μ γ^ν`.

```lean
def mapaDeSombra (γ : Fin 4 → Matrix n n ℂ) (h : Matrix (Fin 4) (Fin 4) ℝ) : Matrix n n ℂ :=
  ∑ μ : Fin 4, ∑ ν : Fin 4, ((h μ ν : ℝ) : ℂ) • (γ μ * γ ν)
```

**def** `TGLExt.ASombraDoGraviton.tracoEta`

> O traço de `h` na métrica do kernel: `η^{μν} h_{μν}`.

```lean
def tracoEta (h : Matrix (Fin 4) (Fin 4) ℝ) : ℝ :=
  ∑ μ : Fin 4, ∑ ν : Fin 4, eta4 μ ν * h μ ν
```

**theorem** `TGLExt.ASombraDoGraviton.o_mapa_de_sombra_le_so_o_traco` (proof elided · prova elidida)

> ★★ **O MAPA DE SOMBRA LÊ SÓ O TRAÇO.** Pela relação de Clifford, a parte simétrica de `γ^μ γ^ν` é
> `η^{μν}·1`; contra um `h` simétrico só ela conta.

```lean
theorem o_mapa_de_sombra_le_so_o_traco (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ)
    (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) :
    mapaDeSombra γ h = ((tracoEta h : ℝ) : ℂ) • (1 : Matrix n n ℂ) := …
```

**theorem** `TGLExt.ASombraDoGraviton.tracoEta_linear` (proof elided · prova elidida)

> O traço na métrica é linear.

```lean
theorem tracoEta_linear (a b : ℝ) (A B : Matrix (Fin 4) (Fin 4) ℝ) :
    tracoEta (a • A + b • B) = a * tracoEta A + b * tracoEta B := …
```

**theorem** `TGLExt.ASombraDoGraviton.ePlus_simetrica` (proof elided · prova elidida)

```lean
theorem ePlus_simetrica : ePlusᵀ = ePlus := …
```

**theorem** `TGLExt.ASombraDoGraviton.eCross_simetrica` (proof elided · prova elidida)

```lean
theorem eCross_simetrica : eCrossᵀ = eCross := …
```

**theorem** `TGLExt.ASombraDoGraviton.tracoEta_ePlus` (proof elided · prova elidida)

```lean
theorem tracoEta_ePlus : tracoEta ePlus = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.tracoEta_eCross` (proof elided · prova elidida)

```lean
theorem tracoEta_eCross : tracoEta eCross = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.tracoEta_eta4` (proof elided · prova elidida)

```lean
theorem tracoEta_eta4 : tracoEta eta4 = 4 := …
```

**theorem** `TGLExt.ASombraDoGraviton.o_graviton_tt_nao_tem_sombra` (proof elided · prova elidida)

> ★★ **O GRÁVITON TT NÃO TEM SOMBRA.** As duas polarizações de hélice ±2 do
> kernel têm traço zero na métrica; o mapa as leva a `0`.

```lean
theorem o_graviton_tt_nao_tem_sombra (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ) (a b : ℝ) :
    mapaDeSombra γ (a • ePlus + b • eCross) = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.o_mapa_ve_o_escalar` (proof elided · prova elidida)

> ★ O mapa de sombra vê o escalar: na métrica, `π(η) = 4·1`.

```lean
theorem o_mapa_ve_o_escalar (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ) :
    mapaDeSombra γ eta4 = (4 : ℂ) • (1 : Matrix n n ℂ) := …
```

**def** `TGLExt.ASombraDoGraviton.eletronDoPacote`

> O elétron `ψ = π(h)·χ`, com `χ` o espinor de referência.

```lean
def eletronDoPacote (γ : Fin 4 → Matrix n n ℂ) (h : Matrix (Fin 4) (Fin 4) ℝ) (χ : n → ℂ) : n → ℂ :=
  mapaDeSombra γ h *ᵥ χ
```

**theorem** `TGLExt.ASombraDoGraviton.o_eletron_do_pacote_e_o_espinor_de_referencia` (proof elided · prova elidida)

> ★ **O ELÉTRON `ψ = π(h)·χ` É O ESPINOR DE REFERÊNCIA VEZES UM NÚMERO:** `ψ = (η^{μν}h_{μν})·χ`.

```lean
theorem o_eletron_do_pacote_e_o_espinor_de_referencia (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ)
    (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) (χ : n → ℂ) :
    eletronDoPacote γ h χ = ((tracoEta h : ℝ) : ℂ) • χ := …
```

**theorem** `TGLExt.ASombraDoGraviton.o_eletron_do_pacote_no_graviton_tt` (proof elided · prova elidida)

> No gráviton TT, `ψ = π(h)·χ` é nulo, qualquer que seja `χ`.

```lean
theorem o_eletron_do_pacote_no_graviton_tt (γ : Fin 4 → Matrix n n ℂ) (hγ : Clifford γ) (a b : ℝ)
    (χ : n → ℂ) : eletronDoPacote γ (a • ePlus + b • eCross) χ = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.o_zero_nao_e_clifford` (proof elided · prova elidida)

> As gamas nulas (`0`) não cumprem a relação de Clifford.

```lean
theorem o_zero_nao_e_clifford [Nonempty n] : ¬ Clifford (fun _ : Fin 4 => (0 : Matrix n n ℂ)) := …
```

**def** `TGLExt.ASombraDoGraviton.sZ`

> `σ₃`.

```lean
def sZ : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
```

**def** `TGLExt.ASombraDoGraviton.sX`

> `σ₁`.

```lean
def sX : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]
```

**def** `TGLExt.ASombraDoGraviton.sY`

> `σ₂`.

```lean
def sY : Matrix (Fin 2) (Fin 2) ℂ := !![0, -Complex.I; Complex.I, 0]
```

**def** `TGLExt.ASombraDoGraviton.sE`

> `iσ₂`, de quadrado `−1`.

```lean
def sE : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; -1, 0]
```

**theorem** `TGLExt.ASombraDoGraviton.sZ_00` (proof elided · prova elidida)

```lean
@[simp] theorem sZ_00 : sZ 0 0 = 1 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sZ_01` (proof elided · prova elidida)

```lean
@[simp] theorem sZ_01 : sZ 0 1 = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sZ_10` (proof elided · prova elidida)

```lean
@[simp] theorem sZ_10 : sZ 1 0 = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sZ_11` (proof elided · prova elidida)

```lean
@[simp] theorem sZ_11 : sZ 1 1 = -1 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sX_00` (proof elided · prova elidida)

```lean
@[simp] theorem sX_00 : sX 0 0 = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sX_01` (proof elided · prova elidida)

```lean
@[simp] theorem sX_01 : sX 0 1 = 1 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sX_10` (proof elided · prova elidida)

```lean
@[simp] theorem sX_10 : sX 1 0 = 1 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sX_11` (proof elided · prova elidida)

```lean
@[simp] theorem sX_11 : sX 1 1 = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sY_00` (proof elided · prova elidida)

```lean
@[simp] theorem sY_00 : sY 0 0 = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sY_01` (proof elided · prova elidida)

```lean
@[simp] theorem sY_01 : sY 0 1 = -Complex.I := …
```

**theorem** `TGLExt.ASombraDoGraviton.sY_10` (proof elided · prova elidida)

```lean
@[simp] theorem sY_10 : sY 1 0 = Complex.I := …
```

**theorem** `TGLExt.ASombraDoGraviton.sY_11` (proof elided · prova elidida)

```lean
@[simp] theorem sY_11 : sY 1 1 = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sE_00` (proof elided · prova elidida)

```lean
@[simp] theorem sE_00 : sE 0 0 = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sE_01` (proof elided · prova elidida)

```lean
@[simp] theorem sE_01 : sE 0 1 = 1 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sE_10` (proof elided · prova elidida)

```lean
@[simp] theorem sE_10 : sE 1 0 = -1 := …
```

**theorem** `TGLExt.ASombraDoGraviton.sE_11` (proof elided · prova elidida)

```lean
@[simp] theorem sE_11 : sE 1 1 = 0 := …
```

**def** `TGLExt.ASombraDoGraviton.gama`

> As gamas de Dirac: `γ⁰ = σ₃ ⊗ 1`, `γᵏ = (iσ₂) ⊗ σₖ`.

```lean
def gama : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  ![sZ ⊗ₖ 1, sE ⊗ₖ sX, sE ⊗ₖ sY, sE ⊗ₖ sZ]
```

**theorem** `TGLExt.ASombraDoGraviton.as_gamas_de_dirac` (proof elided · prova elidida)

> ★ **AS GAMAS DE DIRAC CUMPREM A RELAÇÃO DE CLIFFORD** na assinatura do kernel.

```lean
theorem as_gamas_de_dirac : Clifford gama := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_leitura_de_um_lado_comuta` (proof elided · prova elidida)

> ★★ **A LEITURA DE UM LADO COMUTA COM OS GIROS DOS DOIS LADOS.** Se `D·B = 1` no lado lido fora,
> `ptr((A ⊗ B) X (C ⊗ D)) = A (ptr X) C`.

```lean
theorem a_leitura_de_um_lado_comuta (A B C D : Matrix (Fin 2) (Fin 2) ℂ)
    (X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) (hDB : D * B = 1) :
    ptr ((A ⊗ₖ B) * X * (C ⊗ₖ D)) = A * ptr X * C := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_leitura_comuta_com_os_giros` (proof elided · prova elidida)

> ★ Com giros unitários no lado lido fora: `ptr((U ⊗ V) X (Uᴴ ⊗ Vᴴ)) = U (ptr X) Uᴴ`.

```lean
theorem a_leitura_comuta_com_os_giros (U V : Matrix (Fin 2) (Fin 2) ℂ) (hV : Vᴴ * V = 1)
    (X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
    ptr ((U ⊗ₖ V) * X * (Uᴴ ⊗ₖ Vᴴ)) = U * ptr X * Uᴴ := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_leitura_preserva_o_traco` (proof elided · prova elidida)

> A leitura de um lado preserva o traço (leva estado a estado).

```lean
theorem a_leitura_preserva_o_traco (X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
    Matrix.trace (ptr X) = Matrix.trace X := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_leitura_do_par_e_o_meio` (proof elided · prova elidida)

> ★ Na sombra finita do gráviton (o projetor de Bell) a leitura de um lado é `½·1`, não nula.

```lean
theorem a_leitura_do_par_e_o_meio :
    ptr bellProjector = (2⁻¹ : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧ ptr bellProjector ≠ 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_volta_no_par_e_a_identidade` (proof elided · prova elidida)

> ★ **A VOLTA DE 2π NO PAR É A IDENTIDADE**: `(−1) ⊗ (−1) = 1`. O par de dois psíons tem spin inteiro.

```lean
theorem a_volta_no_par_e_a_identidade :
    ((-1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ (-1 : Matrix (Fin 2) (Fin 2) ℂ)) = 1 := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_volta_nao_mexe_na_leitura` (proof elided · prova elidida)

> Na leitura de um psíon a volta de 2π age como `1`.

```lean
theorem a_volta_nao_mexe_na_leitura (ρ : Matrix (Fin 2) (Fin 2) ℂ) :
    (-1 : Matrix (Fin 2) (Fin 2) ℂ) * ρ * (-1) = ρ := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_amplitude_nao_tem_sombra` (proof elided · prova elidida)

> **PAREDE.** Toda projeção ℝ-linear das amplitudes do par nas de um psíon que entrelace a volta
> de 2π (`(−1) ⊗ (−1)` no par, `−1` no psíon) é nula: o selado `no_linear_map_integer_to_half_spin`.

```lean
theorem a_amplitude_nao_tem_sombra (proj : (Fin 2 × Fin 2 → ℂ) →ₗ[ℝ] (Fin 2 → ℂ))
    (hint : ∀ v, proj (((-1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ (-1 : Matrix (Fin 2) (Fin 2) ℂ)) *ᵥ v)
      = -proj v) :
    proj = 0 := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_sombra_do_graviton_e_a_leitura` (proof elided · prova elidida)

> ★★★ **A SOMBRA DO GRÁVITON É A LEITURA DE UM LADO DO PAR.** O mapa de sombra só lê o traço e não vê
> o gráviton TT; a relação de Clifford tem habitante; a amplitude não tem sombra; a leitura de um lado
> existe, comuta com os giros e na sombra finita do gráviton dá `½·1`.

```lean
theorem a_sombra_do_graviton_e_a_leitura :
    (∀ (γ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ), Clifford γ →
      ∀ h : Matrix (Fin 4) (Fin 4) ℝ, hᵀ = h → mapaDeSombra γ h = ((tracoEta h : ℝ) : ℂ) • 1)
    ∧ (∀ (γ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ), Clifford γ →
      ∀ a b : ℝ, mapaDeSombra γ (a • ePlus + b • eCross) = 0)
    ∧ Clifford gama
    ∧ (∀ proj : (Fin 2 × Fin 2 → ℂ) →ₗ[ℝ] (Fin 2 → ℂ),
      (∀ v, proj (((-1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ (-1 : Matrix (Fin 2) (Fin 2) ℂ)) *ᵥ v)
        = -proj v) → proj = 0)
    ∧ (∀ (U V : Matrix (Fin 2) (Fin 2) ℂ), Vᴴ * V = 1 →
      ∀ X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ,
        ptr ((U ⊗ₖ V) * X * (Uᴴ ⊗ₖ Vᴴ)) = U * ptr X * Uᴴ)
    ∧ (ptr bellProjector = (2⁻¹ : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧ ptr bellProjector ≠ 0) := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_sombra_do_pacote_e_exatamente_o_traco` (proof elided · prova elidida)

> Duas sombras coincidem exatamente quando os traços métricos coincidem,
> mesmo usando representações de Clifford distintas.

```lean
theorem a_sombra_do_pacote_e_exatamente_o_traco
    (γ δ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ)
    (hγ : Clifford γ) (hδ : Clifford δ)
    (h k : Matrix (Fin 4) (Fin 4) ℝ)
    (hs : hᵀ = h) (ks : kᵀ = k) :
    mapaDeSombra γ h = mapaDeSombra δ k ↔ tracoEta h = tracoEta k := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_sombra_nao_depende_da_representacao` (proof elided · prova elidida)

> A sombra de uma mesma matriz não depende da representação de Clifford.

```lean
theorem a_sombra_nao_depende_da_representacao
    (γ δ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ)
    (hγ : Clifford γ) (hδ : Clifford δ)
    (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) :
    mapaDeSombra γ h = mapaDeSombra δ h := …
```

**theorem** `TGLExt.ASombraDoGraviton.a_sombra_e_zero_sse_o_traco_e_zero` (proof elided · prova elidida)

> O núcleo da sombra, nas matrizes simétricas, é exatamente o traço nulo.

```lean
theorem a_sombra_e_zero_sse_o_traco_e_zero
    (γ : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ)
    (hγ : Clifford γ) (h : Matrix (Fin 4) (Fin 4) ℝ) (hs : hᵀ = h) :
    mapaDeSombra γ h = 0 ↔ tracoEta h = 0 := …
```

### `TGLExt.ASuavizacaoPeloPiso` · v421 · 25 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ASuavizacaoPeloPiso.lean)

> # A suavização pelo piso `betatgl`: o termo modular e o radical, na reta
>
> A função `|1 + w|` tem ponta em `w = −1` e o radical `√|x|` tem bico em zero. Com
> `√(x² + betatgl²)` no lugar de `|x|`, para todo real `betatgl > 0`, os dois ficam
> real-analíticos. Leitura [INPUT]: `|1 + w|` é o termo modular e `w = −1` é de Sitter; os teoremas
> são sobre funções reais de uma variável, e `betatgl` é um parâmetro real.
>
> * ★★★★ `em_de_sitter`: `φ(w) = √((1+w)² + betatgl²) − betatgl` tem `φ(−1) = 0`, `φ′(−1) = 0`,
>   `φ″(−1) = 1/betatgl`; `o_termo_modular_e_liso` (`ContDiff ℝ ω`); `a_cota_da_suavizacao`.
> * ★★★★ `o_radical_com_piso`: `g(x) = (x² + betatgl²)^{1/4}` tem `g(0) = √betatgl`, `g′(0) = 0`,
>   `g″(0) = ½·betatgl^{−3/2}`.
>
> PAREDES:
> * ★★★ `longe_sobra_exatamente_betatgl`: `|1+w| − φ(w) → betatgl`, e não `0`. Longe de de Sitter `φ`
>   recupera o módulo na razão, não na diferença.
> * `a_suavizacao_que_recupera_o_modulo`: `ψ(w) = (1+w)²/√((1+w)² + betatgl²)` recupera na diferença,
>   com `ψ″(−1) = 2/betatgl`; e `o_piso_nao_fixa_a_suavizacao`: `φ` e `ψ` têm o mesmo piso e diferem.
>   `ψ` com o piso `2·betatgl` cumpre as quatro propriedades de
>   `ALagrangianaCompletaEmH4.as_quatro_propriedades` e é a que a definição
>   `ALagrangianaCompletaEmH4.LModular` usa; a escolha da família é entrada.
> * `o_modulo_nao_deriva_em_de_sitter`, `o_radical_cru_nao_deriva_no_zero`: sem o piso há ponta.
>
> `AFronteira` não é tocada. Sem sorry, sem axiom.

**theorem** `TGLExt.ASuavizacaoPeloPiso.o_piso_e_positivo` (proof elided · prova elidida)

```lean
theorem o_piso_e_positivo {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) : 0 < x ^ 2 + betatgl ^ 2 := …
```

**def** `TGLExt.ASuavizacaoPeloPiso.raizComPiso`

> `√(x² + betatgl²)`.

```lean
noncomputable def raizComPiso (betatgl x : ℝ) : ℝ := Real.sqrt (x ^ 2 + betatgl ^ 2)
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.raizComPiso_pos` (proof elided · prova elidida)

```lean
theorem raizComPiso_pos {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) : 0 < raizComPiso betatgl x := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.raizComPiso_sq` (proof elided · prova elidida)

```lean
theorem raizComPiso_sq {betatgl : ℝ} (x : ℝ) :
    raizComPiso betatgl x ^ 2 = x ^ 2 + betatgl ^ 2 := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.raizComPiso_zero` (proof elided · prova elidida)

```lean
theorem raizComPiso_zero {betatgl : ℝ} (hb : 0 < betatgl) : raizComPiso betatgl 0 = betatgl := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.raizComPiso_lisa` (proof elided · prova elidida)

```lean
theorem raizComPiso_lisa {betatgl : ℝ} (hb : 0 < betatgl) : ContDiff ℝ ω (raizComPiso betatgl) := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.a_derivada_da_raizComPiso` (proof elided · prova elidida)

```lean
theorem a_derivada_da_raizComPiso {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) :
    HasDerivAt (raizComPiso betatgl) (x / raizComPiso betatgl x) x := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.o_modulo_fica_abaixo` (proof elided · prova elidida)

```lean
theorem o_modulo_fica_abaixo {betatgl : ℝ} (x : ℝ) : |x| ≤ raizComPiso betatgl x := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.a_raiz_fica_abaixo` (proof elided · prova elidida)

```lean
theorem a_raiz_fica_abaixo {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) :
    raizComPiso betatgl x ≤ |x| + betatgl := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.deriva_do_produto_por_x` (proof elided · prova elidida)

> `x · h(x)` deriva em `0` com valor `h(0)`, se `h` é contínua em `0`.

```lean
theorem deriva_do_produto_por_x (h : ℝ → ℝ) (hc : ContinuousAt h 0) :
    HasDerivAt (fun x => x * h x) (h 0) 0 := …
```

**def** `TGLExt.ASuavizacaoPeloPiso.phi`

> `φ(w) = √((1+w)² + betatgl²) − betatgl`.

```lean
noncomputable def phi (betatgl w : ℝ) : ℝ := raizComPiso betatgl (1 + w) - betatgl
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.o_modulo_nao_deriva_em_de_sitter` (proof elided · prova elidida)

> O módulo cru não tem derivada em de Sitter (`w = −1`).

```lean
theorem o_modulo_nao_deriva_em_de_sitter : ¬ DifferentiableAt ℝ (fun w : ℝ => |1 + w|) (-1) := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.o_termo_modular_e_liso` (proof elided · prova elidida)

> ★★★ O TERMO MODULAR FICA LISO: `φ` é `C^∞` (e analítica) em todo `w`.

```lean
theorem o_termo_modular_e_liso {betatgl : ℝ} (hb : 0 < betatgl) : ContDiff ℝ ω (phi betatgl) := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.a_derivada_de_phi` (proof elided · prova elidida)

```lean
theorem a_derivada_de_phi {betatgl : ℝ} (hb : 0 < betatgl) (w : ℝ) :
    HasDerivAt (phi betatgl) ((1 + w) / raizComPiso betatgl (1 + w)) w := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.em_de_sitter` (proof elided · prova elidida)

> ★★★★ EM DE SITTER: `φ(−1) = 0`, `φ′(−1) = 0` e `φ″(−1) = 1/betatgl`.

```lean
theorem em_de_sitter {betatgl : ℝ} (hb : 0 < betatgl) :
    phi betatgl (-1) = 0 ∧ deriv (phi betatgl) (-1) = 0 ∧
      deriv (deriv (phi betatgl)) (-1) = 1 / betatgl := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.a_cota_da_suavizacao` (proof elided · prova elidida)

> ★★ A cota: `|1+w| − betatgl ≤ φ(w) ≤ |1+w|` e `φ ≥ 0`.

```lean
theorem a_cota_da_suavizacao {betatgl : ℝ} (hb : 0 < betatgl) (w : ℝ) :
    |1 + w| - betatgl ≤ phi betatgl w ∧ phi betatgl w ≤ |1 + w| ∧ 0 ≤ phi betatgl w := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.raiz_menos_modulo` (proof elided · prova elidida)

```lean
theorem raiz_menos_modulo {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) :
    raizComPiso betatgl x - |x| = betatgl ^ 2 / (raizComPiso betatgl x + |x|) := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.a_raiz_encosta_no_modulo` (proof elided · prova elidida)

```lean
theorem a_raiz_encosta_no_modulo {betatgl : ℝ} (hb : 0 < betatgl) :
    Tendsto (fun x => raizComPiso betatgl x - |x|) atTop (𝓝 0) := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.longe_sobra_exatamente_betatgl` (proof elided · prova elidida)

> ★★★ PAREDE: longe de de Sitter `φ` NÃO recupera `|1+w|`: a diferença tende a `betatgl`, não a
>     zero. O que se anula é a diferença relativa.

```lean
theorem longe_sobra_exatamente_betatgl {betatgl : ℝ} (hb : 0 < betatgl) :
    Tendsto (fun w => |1 + w| - phi betatgl w) atTop (𝓝 betatgl) ∧
      Tendsto (fun w => phi betatgl w / |1 + w|) atTop (𝓝 1) := …
```

**def** `TGLExt.ASuavizacaoPeloPiso.psi`

> A outra suavização com o mesmo piso: `ψ(w) = (1+w)²/√((1+w)² + betatgl²)`.

```lean
noncomputable def psi (betatgl w : ℝ) : ℝ := (1 + w) ^ 2 / raizComPiso betatgl (1 + w)
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.a_suavizacao_que_recupera_o_modulo` (proof elided · prova elidida)

> ★★★ HÁ UMA SUAVIZAÇÃO QUE CUMPRE AS DUAS PONTAS: para `betatgl > 0`, `ψ` é lisa,
>     `ψ(−1) = ψ′(−1) = 0`, `ψ″(−1) = 2/betatgl`, e `|1+w| − ψ(w) → 0` quando `w → ∞`.

```lean
theorem a_suavizacao_que_recupera_o_modulo {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (psi betatgl) ∧ psi betatgl (-1) = 0 ∧ deriv (psi betatgl) (-1) = 0 ∧
      deriv (deriv (psi betatgl)) (-1) = 2 / betatgl ∧
      Tendsto (fun w => |1 + w| - psi betatgl w) atTop (𝓝 0) := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.o_piso_nao_fixa_a_suavizacao` (proof elided · prova elidida)

> ★★★ PAREDE DA ESCOLHA: o piso não fixa a suavização. Para `betatgl > 0`,
>     `ψ″(−1) = 2·φ″(−1)` e `φ ≠ ψ`.

```lean
theorem o_piso_nao_fixa_a_suavizacao {betatgl : ℝ} (hb : 0 < betatgl) :
    deriv (deriv (psi betatgl)) (-1) = 2 * deriv (deriv (phi betatgl)) (-1) ∧
      phi betatgl ≠ psi betatgl := …
```

**def** `TGLExt.ASuavizacaoPeloPiso.radical`

> `g(x) = (x² + betatgl²)^{1/4}`.

```lean
noncomputable def radical (betatgl x : ℝ) : ℝ := Real.sqrt (raizComPiso betatgl x)
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.o_radical_cru_nao_deriva_no_zero` (proof elided · prova elidida)

> O radical cru `√|x|` não tem derivada em `0`.

```lean
theorem o_radical_cru_nao_deriva_no_zero :
    ¬ DifferentiableAt ℝ (fun x : ℝ => Real.sqrt |x|) 0 := …
```

**theorem** `TGLExt.ASuavizacaoPeloPiso.o_radical_com_piso` (proof elided · prova elidida)

> ★★★★ O RADICAL COM PISO: `g` é `C^∞`, `g(0) = √betatgl`, `g′(0) = 0` e
>     `g″(0) = ½·betatgl^{−3/2}`.

```lean
theorem o_radical_com_piso {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (radical betatgl) ∧ radical betatgl 0 = Real.sqrt betatgl ∧
      deriv (radical betatgl) 0 = 0 ∧
      deriv (deriv (radical betatgl)) 0 = 1 / 2 * betatgl ^ (-(3 / 2) : ℝ) := …
```

### `TGLExt.ATaxaDaConvergencia` · v421 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATaxaDaConvergencia.lean)

> # A taxa da convergência: exponencial e uniforme para cada gerador, nenhuma taxa universal
>
> `AConvergenciaSemEsconderijo` e `OConvergenciaDeFrigerio` dão a convergência sem dizer quão
> depressa. Aqui a taxa.
>
> * `normaE`: a norma do máximo das entradas. `inicioDaBase ρ p q = E_pq − tr(E_pq ρ)·1`: uma
>   família finita que gera as matrizes de média nula no estado; `decomposicao_na_base`: toda `X`
>   de média nula é `∑ X_pq · inicioDaBase ρ p q`.
> * `a_combinacao_de_solucoes`: a imagem de Heisenberg é linear (combinação de soluções é solução).
> * ★★★ `a_meia_vida_uniforme`: com `H = Hᴴ`, saltos QUAISQUER, `ρ` fiel de traço um estacionário e
>   sem esconderijo, há UM `T > 0` que serve para TODA solução de média nula:
>   `normaP ρ (X T) ≤ ½ · normaP ρ (X 0)`. (Cada solução que parte da família tende a zero, e a
>   família é finita.)
> * ★★★ `a_norma_pesada_decai_exponencialmente`: há `κ > 0` com
>   `normaP ρ (X t) ≤ 2·e^{−κ t}·normaP ρ (X 0)` para toda solução de média nula e todo `t ≥ 0`.
> * ★★★ `a_taxa_nas_entradas`: há `K` e `κ > 0` com `‖X t‖ ≤ K·e^{−κ t}·‖X 0‖` (média nula).
> * ★★★★ `a_taxa_de_frigerio`: na imagem de Schrödinger, há `C` e `κ > 0` com
>   `‖σ_pq(t) − (tr σ(0)·ρ)_pq‖ ≤ C·e^{−κ t}·‖σ(0)‖` para TODA solução e todo `t ≥ 0`: a
>   convergência de Frigerio–Spohn é exponencial, com taxa uniforme nas soluções.
> * ★★★ PAREDE `a_taxa_das_duas_leituras_e_otima`: no psíon com as duas leituras (sem esconderijo,
>   `½·1` fiel e estacionário), toda cota `K·e^{−κ t}` do desvio do bit pede `κ ≤ betatgl`; e o
>   desvio é `½·e^{−betatgl·t}` (`o_desvio_do_bit`, por
>   `AConvergenciaAoUmAbsoluto.a_taxa_e_exatamente_betatgl`): a taxa ótima é `betatgl`.
> * ★★★ PAREDE `nao_ha_taxa_universal`: nenhum par `K`, `κ > 0` serve para todos os `betatgl > 0`.
>   A taxa existe para cada gerador e depende dele; não sai só das hipóteses de estado fiel e de
>   ausência de esconderijo. Que a taxa ótima seja a lacuna do espectro do gerador é [KNOWN] e não
>   é tipado aqui.
>
> Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.

**def** `TGLExt.ATaxaDaConvergencia.normaE`

> A norma do máximo das entradas.

```lean
noncomputable def normaE (X : ι → ι → ℂ) : ℝ := ‖X‖
```

**theorem** `TGLExt.ATaxaDaConvergencia.normaE_nonneg` (proof elided · prova elidida)

```lean
theorem normaE_nonneg (X : ι → ι → ℂ) : 0 ≤ normaE X := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.entrada_le_normaE` (proof elided · prova elidida)

```lean
theorem entrada_le_normaE (X : ι → ι → ℂ) (p q : ι) : ‖X p q‖ ≤ normaE X := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.normaE_le_de_entradas` (proof elided · prova elidida)

```lean
theorem normaE_le_de_entradas (X : ι → ι → ℂ) (r : ℝ) (hr : 0 ≤ r)
    (h : ∀ p q, ‖X p q‖ ≤ r) : normaE X ≤ r := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.traco_do_produto_limitado` (proof elided · prova elidida)

> `|tr(A B)| ≤ n²·‖A‖·‖B‖`.

```lean
theorem traco_do_produto_limitado (A B : Matrix ι ι ℂ) :
    ‖trace (A * B)‖ ≤ (Fintype.card ι : ℝ) ^ 2 * normaE A * normaE B := …
```

**def** `TGLExt.ATaxaDaConvergencia.inicioDaBase`

> O início da base: `E_pq − tr(E_pq ρ)·1`.

```lean
noncomputable def inicioDaBase (ρ : Matrix ι ι ℂ) (p q : ι) : Matrix ι ι ℂ :=
  Matrix.single p q 1 - trace (Matrix.single p q (1 : ℂ) * ρ) • (1 : Matrix ι ι ℂ)
```

**theorem** `TGLExt.ATaxaDaConvergencia.media_do_inicioDaBase` (proof elided · prova elidida)

```lean
theorem media_do_inicioDaBase (ρ : Matrix ι ι ℂ) (hρt : trace ρ = 1) (p q : ι) :
    trace (inicioDaBase ρ p q * ρ) = 0 := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.decomposicao_na_base` (proof elided · prova elidida)

> Toda `X` de média nula no estado é `∑ X_pq · inicioDaBase ρ p q`.

```lean
theorem decomposicao_na_base (ρ X : Matrix ι ι ℂ) (h : trace (X * ρ) = 0) :
    ∑ k : ι × ι, X k.1 k.2 • inicioDaBase ρ k.1 k.2 = X := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_combinacao_de_solucoes` (proof elided · prova elidida)

> A imagem de Heisenberg é linear: uma combinação de soluções é solução.

```lean
theorem a_combinacao_de_solucoes (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    {κ : Type*} [Fintype κ] (c : κ → ℂ) (Y : κ → ℝ → Matrix ι ι ℂ)
    (hY : ∀ k, SolucaoDual H L (Y k)) : SolucaoDual H L (fun r => ∑ k, c k • Y k r) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.as_solucoes_da_base` (proof elided · prova elidida)

> As soluções da base: para cada `(p, q)`, a solução de Heisenberg que parte de
>     `inicioDaBase ρ p q`, em todo tempo.

```lean
theorem as_solucoes_da_base (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    ∃ Y : ι × ι → ℝ → Matrix ι ι ℂ, ∀ k, Y k 0 = inicioDaBase ρ k.1 k.2 ∧
      ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => Y k r p q) (lindDual H L (Y k s) p q) s := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_solucao_e_a_combinacao` (proof elided · prova elidida)

> Toda solução de média nula é a combinação das soluções da base, com as entradas do início.

```lean
theorem a_solucao_e_a_combinacao (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) (Y : ι × ι → ℝ → Matrix ι ι ℂ)
    (hY : ∀ k, Y k 0 = inicioDaBase ρ k.1 k.2 ∧
      ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => Y k r p q) (lindDual H L (Y k s) p q) s)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (h0 : trace (X 0 * ρ) = 0)
    (t : ℝ) (ht : 0 ≤ t) : X t = ∑ k : ι × ι, X 0 k.1 k.2 • Y k t := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_cota_pela_base` (proof elided · prova elidida)

> A cota pela base: `‖X t‖ ≤ ‖X 0‖ · ∑ₖ ‖Y k t‖`.

```lean
theorem a_cota_pela_base (Y : ι × ι → ℝ → Matrix ι ι ℂ) (X : ℝ → Matrix ι ι ℂ) (t : ℝ)
    (hXt : X t = ∑ k : ι × ι, X 0 k.1 k.2 • Y k t) :
    normaE (X t) ≤ normaE (X 0) * ∑ k : ι × ι, normaE (Y k t) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_meia_vida_uniforme` (proof elided · prova elidida)

> ★★★ A MEIA-VIDA UNIFORME: há um só `T > 0` que reduz à metade a norma pesada de TODA solução
>     de Heisenberg de média nula no estado.

```lean
theorem a_meia_vida_uniforme (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    ∃ T : ℝ, 0 < T ∧ ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X → trace (X 0 * ρ) = 0 →
      normaP ρ (X T) ≤ (1 / 2) * normaP ρ (X 0) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_meia_vida_iterada` (proof elided · prova elidida)

> A meia-vida iterada: `normaP ρ (X (n·T)) ≤ (½)ⁿ · normaP ρ (X 0)`.

```lean
theorem a_meia_vida_iterada (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ)
    (hst : lind H L ρ = 0) (T : ℝ) (hT : 0 < T)
    (hmeia : ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X → trace (X 0 * ρ) = 0 →
      normaP ρ (X T) ≤ (1 / 2) * normaP ρ (X 0))
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (h0 : trace (X 0 * ρ) = 0) (n : ℕ) :
    normaP ρ (X (n * T)) ≤ (1 / 2) ^ n * normaP ρ (X 0) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.metade_na_potencia` (proof elided · prova elidida)

> `(½)ⁿ ≤ 2·e^{−(ln 2/T)·t}` quando `n = ⌊t/T⌋`.

```lean
theorem metade_na_potencia (T t : ℝ) :
    (1 / 2 : ℝ) ^ (⌊t / T⌋₊) ≤ 2 * Real.exp (-((Real.log 2 / T) * t)) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_norma_pesada_decai_exponencialmente` (proof elided · prova elidida)

> ★★★ A NORMA PESADA DECAI EXPONENCIALMENTE: há `κ > 0` com
>     `normaP ρ (X t) ≤ 2·e^{−κ t}·normaP ρ (X 0)` para toda solução de média nula.

```lean
theorem a_norma_pesada_decai_exponencialmente (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) :
    ∃ κ : ℝ, 0 < κ ∧ ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X → trace (X 0 * ρ) = 0 →
      ∀ t, 0 ≤ t → normaP ρ (X t) ≤ 2 * Real.exp (-(κ * t)) * normaP ρ (X 0) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_taxa_nas_entradas` (proof elided · prova elidida)

> ★★★ A TAXA NAS ENTRADAS: há `K` e `κ > 0` com `‖X t‖ ≤ K·e^{−κ t}·‖X 0‖` para toda solução de
>     Heisenberg de média nula no estado e todo `t ≥ 0`.

```lean
theorem a_taxa_nas_entradas (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) :
    ∃ K κ : ℝ, 0 ≤ K ∧ 0 < κ ∧ ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X →
      trace (X 0 * ρ) = 0 → ∀ t, 0 ≤ t → normaE (X t) ≤ K * Real.exp (-(κ * t)) * normaE (X 0) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.normaE_do_inicio` (proof elided · prova elidida)

```lean
theorem normaE_do_inicio (ρ : Matrix ι ι ℂ) (q p : ι) :
    normaE (Matrix.single q p (1 : ℂ) - ρ p q • (1 : Matrix ι ι ℂ)) ≤ 1 + normaE ρ := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_taxa_de_frigerio` (proof elided · prova elidida)

> ★★★★ A TAXA DE FRIGERIO: com `H = Hᴴ`, saltos QUAISQUER, `ρ` fiel de traço um estacionário e
>     sem esconderijo, há `C` e `κ > 0` tais que TODA solução de `σ' = lind σ` cumpre
>     `‖σ_pq(t) − (tr σ(0)·ρ)_pq‖ ≤ C·e^{−κ t}·‖σ(0)‖` em todo `t ≥ 0`.

```lean
theorem a_taxa_de_frigerio (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    ∃ C κ : ℝ, 0 ≤ C ∧ 0 < κ ∧ ∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ t, 0 ≤ t → ∀ p q,
      ‖σ t p q - (trace (σ 0) • ρ) p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.duas_leituras_sem_esconderijo'` (proof elided · prova elidida)

> As duas leituras não têm esconderijo (`betatgl > 0`).

```lean
theorem duas_leituras_sem_esconderijo' (betatgl : ℝ) (hb : 0 < betatgl) :
    SemEsconderijo (0 : M2) (duasLeituras betatgl) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.o_fluxo_do_bit_esta_na_classe` (proof elided · prova elidida)

> O fluxo do bit está na classe do teorema: é solução, parte de um estado de traço um, e o
>     gerador tem `½·1` fiel, de traço um, estacionário, sem esconderijo.

```lean
theorem o_fluxo_do_bit_esta_na_classe (betatgl : ℝ) (hb : 0 < betatgl) :
    Solucao (0 : M2) (duasLeituras betatgl) (fun t => fluxo betatgl t Pz) ∧
      fluxo betatgl 0 Pz = Pz ∧ trace Pz = 1 ∧ umAbsoluto.PosDef ∧ trace umAbsoluto = 1 ∧
      lind 0 (duasLeituras betatgl) umAbsoluto = 0 ∧ SemEsconderijo (0 : M2) (duasLeituras betatgl) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.o_desvio_do_bit` (proof elided · prova elidida)

> O desvio do bit: `fluxo t Pz − ½·1` tem, na entrada do bit, `½·e^{−betatgl·t}`.

```lean
theorem o_desvio_do_bit (betatgl t : ℝ) :
    ‖fluxo betatgl t Pz false false - umAbsoluto false false‖
      = (1 / 2) * Real.exp (-(betatgl * t)) := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.a_taxa_das_duas_leituras_e_otima` (proof elided · prova elidida)

> ★★★ PAREDE: A TAXA DAS DUAS LEITURAS É ÓTIMA EM `betatgl`. Toda cota `K·e^{−κ t}` do desvio
>     do bit pede `κ ≤ betatgl`.

```lean
theorem a_taxa_das_duas_leituras_e_otima (betatgl K κ : ℝ)
    (h : ∀ t, 0 ≤ t → ‖fluxo betatgl t Pz false false - umAbsoluto false false‖
      ≤ K * Real.exp (-(κ * t))) : κ ≤ betatgl := …
```

**theorem** `TGLExt.ATaxaDaConvergencia.nao_ha_taxa_universal` (proof elided · prova elidida)

> ★★★ PAREDE: NÃO HÁ TAXA UNIVERSAL. Nenhum par `K`, `κ > 0` serve para todos os `betatgl > 0`:
>     a taxa da convergência depende do gerador; não sai só das hipóteses de estado fiel e de
>     ausência de esconderijo.

```lean
theorem nao_ha_taxa_universal :
    ¬ ∃ K κ : ℝ, 0 < κ ∧ ∀ betatgl : ℝ, 0 < betatgl → ∀ t, 0 ≤ t →
      ‖fluxo betatgl t Pz false false - umAbsoluto false false‖ ≤ K * Real.exp (-(κ * t)) := …
```

### `TGLExt.ATetradaEAConexaoDeSpin` · v421 · 25 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATetradaEAConexaoDeSpin.lean)

> # A tétrada e a conexão de spin
>
> O lado geométrico, só com definições do kernel (`tensorFieldJet`, `coordinateCurvature`, `frameMetricField`,
> `frameLeviCivita`): uma tétrada `E = (e^a_μ)` com inversa `D` e uma conexão `ω_μ{}^a{}_b` em índices de moldura.
>
> * `torcao E ω x u w`: a torção de Cartan `T = dE + ω∧E`; `curvatura ω x u w`: a curvatura `R = dω + ω∧ω`. Nos eixos,
>   `curvatura_base` é a `coordinateCurvature` do kernel.
> * ★★ `a_torcao_e_a_antissimetria`: `T` é a parte antissimétrica de `Γ = D(∂E + ωE)`.
> * ★★★ `a_curvatura_afim`: `Riem(Γ) = D·R(ω)·E`.
> * ★★★ `torcao_nula_sse_levi_civita`: entre as conexões de Lorentz, `T = 0` se e só se `Γ` é a de Levi-Civita de
>   `g = Eᵀ η E`.
> * ★★★ `a_conexao_de_spin_da_tetrada`: ela existe, é suave, é de Lorentz, tem `T = 0`, e a sua curvatura é o Riemann da
>   métrica.
>
> Sem sorry, sem axioma além do trio.

**def** `TGLExt.ATetradaEAConexaoDeSpin.aoLongo`

> [DEF] `∂_u A = Σ_μ u^μ ∂_μ A`.

```lean
def aoLongo (A : TensorField4) (x u : Coordinate4) : Tensor4 := ∑ μ, u μ • tensorFieldJet A x μ
```

**def** `TGLExt.ATetradaEAConexaoDeSpin.conexaoEm`

> [DEF] `ω_u(y) = Σ_μ u^μ ω_μ(y)`.

```lean
def conexaoEm (ω : ConnectionField4) (u : Coordinate4) : TensorField4 := fun y => ∑ μ, u μ • ω y μ
```

**def** `TGLExt.ATetradaEAConexaoDeSpin.torcao`

> [DEF] A TORÇÃO DE CARTAN `T(u,w) = (∂_u E + ω_u E)w − (∂_w E + ω_w E)u`, em componentes de moldura
> (`T^a_{μν} = ∂_μ e^a_ν − ∂_ν e^a_μ + ω_μ{}^a{}_b e^b_ν − ω_ν{}^a{}_b e^b_μ`).

```lean
def torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) : Coordinate4 :=
  (aoLongo E x u + conexaoEm ω u x * E x) *ᵥ w - (aoLongo E x w + conexaoEm ω w x * E x) *ᵥ u
```

**def** `TGLExt.ATetradaEAConexaoDeSpin.curvatura`

> [DEF] A CURVATURA `R(u,w) = ∂_u ω_w − ∂_w ω_u + [ω_u, ω_w]`, matriz nos índices de moldura.

```lean
def curvatura (ω : ConnectionField4) (x u w : Coordinate4) : Tensor4 :=
  aoLongo (conexaoEm ω w) x u - aoLongo (conexaoEm ω u) x w +
    conexaoEm ω u x * conexaoEm ω w x - conexaoEm ω w x * conexaoEm ω u x
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.aoLongo_base` (proof elided · prova elidida)

```lean
theorem aoLongo_base (A : TensorField4) (x : Coordinate4) (i : Fin 4) :
    aoLongo A x (Pi.single i 1) = tensorFieldJet A x i := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.conexaoEm_base` (proof elided · prova elidida)

```lean
theorem conexaoEm_base (ω : ConnectionField4) (i : Fin 4) :
    conexaoEm ω (Pi.single i 1) = fun y => ω y i := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.torcao_base` (proof elided · prova elidida)

```lean
theorem torcao_base (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4) (i j : Fin 4) :
    torcao E ω x (Pi.single i 1) (Pi.single j 1) = fun a =>
      (tensorFieldJet E x i + ω x i * E x) a j - (tensorFieldJet E x j + ω x j * E x) a i := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.curvatura_base` (proof elided · prova elidida)

> ★ Nas direções coordenadas, `curvatura` é a `coordinateCurvature` do kernel.

```lean
theorem curvatura_base (ω : ConnectionField4) (x : Coordinate4) (i j : Fin 4) :
    curvatura ω x (Pi.single i 1) (Pi.single j 1) = coordinateCurvature ω x i j := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.torcao_expandida` (proof elided · prova elidida)

> A torção é linear nas duas direções: basta a base.

```lean
theorem torcao_expandida (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    torcao E ω x u w = ∑ i, ∑ j, (u i * w j) • torcao E ω x (Pi.single i 1) (Pi.single j 1) := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.torcao_nula_sse_base` (proof elided · prova elidida)

```lean
theorem torcao_nula_sse_base (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4) :
    (∀ u w, torcao E ω x u w = 0) ↔
      ∀ i j a, (tensorFieldJet E x i + ω x i * E x) a j = (tensorFieldJet E x j + ω x j * E x) a i := …
```

**def** `TGLExt.ATetradaEAConexaoDeSpin.conexaoAfim`

> [DEF] A conexão afim `Γ_μ = E⁻¹(∂_μ E + ω_μ E)` da tétrada `E` (inversa `D`) e da conexão de spin `ω`.

```lean
def conexaoAfim (E D : TensorField4) (ω : ConnectionField4) : ConnectionField4 :=
  fun x i => D x * (tensorFieldJet E x i + ω x i * E x)
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.a_torcao_e_a_antissimetria` (proof elided · prova elidida)

> ★★ A torção de Cartan é a parte antissimétrica de `Γ`, lida na moldura.

```lean
theorem a_torcao_e_a_antissimetria (E D : TensorField4) (ω : ConnectionField4) (x : Coordinate4)
    (hED : E x * D x = 1) (i j : Fin 4) :
    torcao E ω x (Pi.single i 1) (Pi.single j 1) =
      E x *ᵥ fun l => conexaoAfim E D ω x i l j - conexaoAfim E D ω x j l i := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.suave_conexaoAfim` (proof elided · prova elidida)

```lean
theorem suave_conexaoAfim (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4) (ω : ConnectionField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω) :
    SmoothConnectionOn U (conexaoAfim E D ω) := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.derivada_da_inversa` (proof elided · prova elidida)

```lean
theorem derivada_da_inversa (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
    tensorFieldJet D x i = -(D x * tensorFieldJet E x i * D x) := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.a_curvatura_afim` (proof elided · prova elidida)

> ★★★ A CURVATURA DA CONEXÃO AFIM É A DA CONEXÃO DE SPIN: `Riem(Γ)_{ij} = E⁻¹ R(ω)_{ij} E`.

```lean
theorem a_curvatura_afim (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4) (ω : ConnectionField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4) (hx : x ∈ U)
    (i j : Fin 4) :
    coordinateCurvature (conexaoAfim E D ω) x i j = D x * coordinateCurvature ω x i j * E x := …
```

**def** `TGLExt.ATetradaEAConexaoDeSpin.DeLorentz`

> [DEF] `ω` é de Lorentz: `ω_μᵀ η + η ω_μ = 0`.

```lean
def DeLorentz (U : Set Coordinate4) (ω : ConnectionField4) : Prop :=
  ∀ x ∈ U, ∀ i, (ω x i)ᵀ * eta4 + eta4 * ω x i = 0
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.derivada_da_metrica` (proof elided · prova elidida)

> A derivada da métrica da tétrada: `∂_i(Eᵀ η E) = (∂_i E)ᵀ η E + Eᵀ η ∂_i E`.

```lean
theorem derivada_da_metrica (U : Set Coordinate4) (hU : IsOpen U) (E : TensorField4)
    (hE : SmoothMatrixOn U E) (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
    tensorFieldJet (frameMetricField E) x i =
      (tensorFieldJet E x i)ᵀ * eta4 * E x + (E x)ᵀ * eta4 * tensorFieldJet E x i := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.a_conexao_afim_guarda_a_metrica` (proof elided · prova elidida)

> ★★ Com `ω` de Lorentz, `Γ` preserva a métrica `g = Eᵀ η E`.

```lean
theorem a_conexao_afim_guarda_a_metrica (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1) (hL : DeLorentz U ω) :
    MetricCompatibleOn U (frameMetricField E) (conexaoAfim E D ω) := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.levi_civita_e_unica` (proof elided · prova elidida)

> ★★ UNICIDADE DE LEVI-CIVITA: uma conexão que guarda a métrica e não tem torção é a de Levi-Civita.

```lean
theorem levi_civita_e_unica (g gInv : Tensor4) (dg Γ : Fin 4 → Tensor4) (hs : gᵀ = g) (hl : gInv * g = 1)
    (hm : ∀ i, covariantTensorJet g dg Γ i = 0) (ht : ∀ i j l, Γ i l j = Γ j l i) :
    Γ = leviCivitaJet gInv dg := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.torcao_nula_sse_levi_civita` (proof elided · prova elidida)

> ★★★ TORÇÃO NULA ⇔ LEVI-CIVITA: para `ω` de Lorentz, a torção de Cartan da tétrada é zero em `U` se e só se
> `Γ` é a conexão de Levi-Civita da métrica `Eᵀ η E`.

```lean
theorem torcao_nula_sse_levi_civita (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω) :
    (∀ x ∈ U, ∀ u w, torcao E ω x u w = 0) ↔ ∀ x ∈ U, conexaoAfim E D ω x = frameLeviCivita E D x := …
```

**def** `TGLExt.ATetradaEAConexaoDeSpin.conexaoDeSpin`

> [DEF] A CONEXÃO DE SPIN DA TÉTRADA: `ω_μ = (E Γ_μ − ∂_μ E) E⁻¹`, com `Γ` a de Levi-Civita.

```lean
def conexaoDeSpin (E D : TensorField4) : ConnectionField4 :=
  fun x i => (E x * frameLeviCivita E D x i - tensorFieldJet E x i) * D x
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.conexaoAfim_de_spin` (proof elided · prova elidida)

```lean
theorem conexaoAfim_de_spin (E D : TensorField4) (x : Coordinate4) (hDE : D x * E x = 1) :
    conexaoAfim E D (conexaoDeSpin E D) x = frameLeviCivita E D x := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.suave_conexaoDeSpin` (proof elided · prova elidida)

```lean
theorem suave_conexaoDeSpin (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) : SmoothConnectionOn U (conexaoDeSpin E D) := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.a_conexao_de_spin_e_de_lorentz` (proof elided · prova elidida)

> ★★ A conexão de spin da tétrada é de Lorentz.

```lean
theorem a_conexao_de_spin_e_de_lorentz (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) :
    DeLorentz U (conexaoDeSpin E D) := …
```

**theorem** `TGLExt.ATetradaEAConexaoDeSpin.a_conexao_de_spin_da_tetrada` (proof elided · prova elidida)

> ★★★ Para toda tétrada suave: a conexão de spin existe, é de Lorentz, não tem torção, e a curvatura dela lida
> na tétrada é a de Riemann da métrica `Eᵀ η E`.

```lean
theorem a_conexao_de_spin_da_tetrada (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) :
    SmoothConnectionOn U (conexaoDeSpin E D) ∧ DeLorentz U (conexaoDeSpin E D) ∧
    (∀ x ∈ U, ∀ u w, torcao E (conexaoDeSpin E D) x u w = 0) ∧
    ∀ x ∈ U, ∀ i j, coordinateCurvature (conexaoDeSpin E D) x i j * E x =
      E x * coordinateCurvature (frameLeviCivita E D) x i j := …
```

