<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 215 of 224 · parte 215 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_214.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_216.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OLyapunovDeSpohn` · v421 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLyapunovDeSpohn.lean)

> # O Lyapunov de Spohn: a entropia relativa ao atrator só desce
>
> Usa o traço da solução (`TGLExt.OTracoDaSolucao`) e a convergência com estado fiel
> (`TGLExt.OConvergenciaDeFrigerio`), que diz para onde toda solução vai quando não há esconderijo.
> Aqui se prova que a entropia relativa a um estacionário fiel não cresce ao longo da solução.
>
> * ★★★ `kadison_schwarz_no_tempo`: `tr(X(T)ᴴX(T) ρ(0)) ≤ tr(X(0)ᴴX(0) ρ(T))`.
> * ★★★★ `a_entropia_entre_duas_solucoes_nao_cresce`: `S(ρ(t)‖σ(t))` não cresce, com `H`
>   autoadjunto, saltos QUAISQUER, `ρ(0) ≥ 0` e `σ(0) > 0`.
> * ★★★★ `o_lyapunov_de_spohn`: com `σ` estacionário fiel, `ρ(0) ≥ 0` e `tr ρ(0) = tr σ`,
>   `S(ρ(t)‖σ)` não cresce e não é negativa [KNOWN: Spohn 1978; Lindblad 1975].
> * ★★★★ `a_producao_de_entropia_nao_e_negativa`: `Re tr(𝓛(ρ)(log ρ − log σ)) ≤ 0` em todo `ρ`
>   positivo definido, com `σ` estacionário fiel.
> * ★★★★ `a_entropia_vai_a_zero_sse_nao_ha_esconderijo`: com `σ` estacionário fiel de traço um, a
>   entropia relativa a `σ` vai a zero em toda solução que parte de um estado SE E SOMENTE SE não
>   há esconderijo; ★★★ `o_lyapunov_so_para_no_atrator`.
> * ★★★★ `a_seta_do_tempo_sse_balanco_nulo`: a entropia de von Neumann não decresce em toda solução
>   que parte de um estado SE E SOMENTE SE `∑ (LLᴴ − LᴴL) = 0`. PAREDE: com balanço não nulo ela
>   desce em alguma solução; o que não cresce, com estacionário fiel, é a entropia RELATIVA.
>
> Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.

**theorem** `TGLExt.OLyapunovDeSpohn.kadison_schwarz_no_tempo` (proof elided · prova elidida)

> ★★★ `tr(X(T)ᴴX(T) ρ(0)) ≤ tr(X(0)ᴴX(0) ρ(T))`, para todo Hamiltoniano autoadjunto e todos os
>     saltos, ao longo de uma solução positiva `ρ`.

```lean
theorem kadison_schwarz_no_tempo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ) (h0 : (ρ 0).PosSemidef) (X : ℝ → Matrix ι ι ℂ)
    (hX : ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s)
    (T : ℝ) (hT : 0 ≤ T) :
    (trace ((X T)ᴴ * X T * ρ 0)).re ≤ (trace ((X 0)ᴴ * X 0 * ρ T)).re := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_solucao_no_tempo_deslocado` (proof elided · prova elidida)

```lean
theorem a_solucao_no_tempo_deslocado (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ) (a : ℝ) (ha : 0 ≤ a) :
    Solucao H L (fun r => ρ (a + r)) := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.do_zero_ao_tempo` (proof elided · prova elidida)

```lean
theorem do_zero_ao_tempo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ σ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ) (hσ : Solucao H L σ)
    (h0 : (ρ 0).PosSemidef) (hs0 : (σ 0).PosDef) (T : ℝ) (hT : 0 ≤ T) :
    entropiaRelativa (ρ T) (σ T) ≤ entropiaRelativa (ρ 0) (σ 0) := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_entropia_entre_duas_solucoes_nao_cresce` (proof elided · prova elidida)

> ★★★★ ENTRE DUAS SOLUÇÕES A ENTROPIA RELATIVA NÃO CRESCE: `H` autoadjunto, saltos quaisquer,
>     `ρ(0) ≥ 0` e `σ(0) > 0`.

```lean
theorem a_entropia_entre_duas_solucoes_nao_cresce (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ σ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ)
    (hσ : Solucao H L σ) (h0 : (ρ 0).PosSemidef) (hs0 : (σ 0).PosDef) (s t : ℝ) (hs : 0 ≤ s)
    (hst : s ≤ t) : entropiaRelativa (ρ t) (σ t) ≤ entropiaRelativa (ρ s) (σ s) := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.o_estacionario_e_solucao` (proof elided · prova elidida)

```lean
theorem o_estacionario_e_solucao (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (σ : Matrix ι ι ℂ) (hst : lind H L σ = 0) : Solucao H L (fun _ => σ) := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.o_lyapunov_de_spohn` (proof elided · prova elidida)

> ★★★★ O LYAPUNOV DE SPOHN [KNOWN: Spohn 1978; Lindblad 1975]: com `σ` estacionário fiel, `H`
>     autoadjunto, saltos quaisquer, `ρ(0) ≥ 0` e `tr ρ(0) = tr σ`, `t ↦ S(ρ(t)‖σ)` não cresce em
>     `[0, ∞)` e não é negativa.

```lean
theorem o_lyapunov_de_spohn (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (σ : Matrix ι ι ℂ) (hσ : σ.PosDef) (hst : lind H L σ = 0) (ρ : ℝ → Matrix ι ι ℂ)
    (hρ : Solucao H L ρ) (h0 : (ρ 0).PosSemidef) (ht0 : trace (ρ 0) = trace σ) :
    (∀ s t, 0 ≤ s → s ≤ t → entropiaRelativa (ρ t) σ ≤ entropiaRelativa (ρ s) σ) ∧
      ∀ t, 0 ≤ t → 0 ≤ entropiaRelativa (ρ t) σ := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.os_tres_estados` (proof elided · prova elidida)

> A identidade dos três estados.

```lean
theorem os_tres_estados (r ρ σ : Matrix ι ι ℂ) :
    entropiaRelativa r σ - entropiaRelativa ρ σ - entropiaRelativa r ρ
      = (trace ((r - ρ) * (logRho ρ - logRho σ))).re := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_producao_de_entropia_nao_e_negativa` (proof elided · prova elidida)

> ★★★★ A DESIGUALDADE DE SPOHN: `Re tr(𝓛(ρ)·(log ρ − log σ)) ≤ 0` em todo estado fiel `ρ`, com
>     `σ` estacionário fiel. A produção de entropia `−Re tr(𝓛(ρ)(log ρ − log σ))` não é negativa.

```lean
theorem a_producao_de_entropia_nao_e_negativa (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef) (hst : lind H L σ = 0)
    (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) :
    (trace (lind H L ρ * (logRho ρ - logRho σ))).re ≤ 0 := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_entropia_ao_atrator_vai_a_zero` (proof elided · prova elidida)

> ★★★★ SEM ESCONDERIJO A ENTROPIA RELATIVA VAI A ZERO: com `σ` estacionário fiel de traço um e
>     comutante trivial, todo estado perde toda a entropia relativa ao atrator.

```lean
theorem a_entropia_ao_atrator_vai_a_zero (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef)
    (hσt : trace σ = 1) (hst : lind H L σ = 0) (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ)
    (h0 : (ρ 0).PosSemidef) (ht0 : trace (ρ 0) = 1) :
    Tendsto (fun t => entropiaRelativa (ρ t) σ) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.o_lyapunov_so_para_no_atrator` (proof elided · prova elidida)

> ★★★ O Lyapunov é estrito: sem esconderijo, a entropia relativa só fica parada se o estado já
>     é o atrator.

```lean
theorem o_lyapunov_so_para_no_atrator (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef)
    (hσt : trace σ = 1) (hst : lind H L σ = 0) (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ)
    (h0 : (ρ 0).PosSemidef) (ht0 : trace (ρ 0) = 1)
    (hpar : ∀ t, 0 ≤ t → entropiaRelativa (ρ t) σ = entropiaRelativa (ρ 0) σ) : ρ 0 = σ := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.o_comutante_tem_o_adjunto` (proof elided · prova elidida)

> O comutante é fechado pelo adjunto.

```lean
theorem o_comutante_tem_o_adjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) (hX : NoComutante H L X) : NoComutante H L Xᴴ := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.o_gerador_guarda_o_adjunto` (proof elided · prova elidida)

> O gerador guarda o adjunto quando `H` é autoadjunto.

```lean
theorem o_gerador_guarda_o_adjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) : lind H L ρᴴ = (lind H L ρ)ᴴ := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.o_escondido_carrega_um_estacionario` (proof elided · prova elidida)

> ★★ O esconderijo dá outros estacionários positivos: `X σ Xᴴ` é estacionário para todo `X` no
>     comutante.

```lean
theorem o_escondido_carrega_um_estacionario (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (σ : Matrix ι ι ℂ) (hσ : σᴴ = σ) (hst : lind H L σ = 0)
    (X : Matrix ι ι ℂ) (hX : NoComutante H L X) : lind H L (X * σ * Xᴴ) = 0 := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_entropia_vai_a_zero_sse_nao_ha_esconderijo` (proof elided · prova elidida)

> ★★★★ O CRITÉRIO DO LYAPUNOV: com `σ` estacionário fiel de traço um, a entropia relativa a `σ`
>     vai a zero a partir de TODO estado se e somente se não há esconderijo.

```lean
theorem a_entropia_vai_a_zero_sse_nao_ha_esconderijo (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef) (hσt : trace σ = 1)
    (hst : lind H L σ = 0) :
    (∀ ρ : ℝ → Matrix ι ι ℂ, Solucao H L ρ → (ρ 0).PosSemidef → trace (ρ 0) = 1 →
      Tendsto (fun t => entropiaRelativa (ρ t) σ) atTop (𝓝 0)) ↔ SemEsconderijo H L := …
```

**def** `TGLExt.OLyapunovDeSpohn.entropiaVN`

> A entropia de von Neumann `−Re tr(ρ log ρ)`: a parte real de `ModularRemainderDensity.entropy`.

```lean
noncomputable def entropiaVN (ρ : Matrix ι ι ℂ) : ℝ := (ModularRemainderDensity.entropy ρ).re
```

**theorem** `TGLExt.OLyapunovDeSpohn.o_log_do_um` (proof elided · prova elidida)

```lean
theorem o_log_do_um : logRho (1 : Matrix ι ι ℂ) = 0 := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_entropia_e_a_relativa_ao_um` (proof elided · prova elidida)

```lean
theorem a_entropia_e_a_relativa_ao_um (ρ : Matrix ι ι ℂ) :
    entropiaRelativa ρ 1 = -entropiaVN ρ := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_entropia_relativa_ao_centro` (proof elided · prova elidida)

> A entropia relativa ao centro: `S(ρ‖1/n) = log n · tr ρ − S(ρ)`.

```lean
theorem a_entropia_relativa_ao_centro [Nonempty ι] (ρ : Matrix ι ι ℂ) :
    entropiaRelativa ρ (centro ι)
      = Real.log (Fintype.card ι) * (trace ρ).re - entropiaVN ρ := …
```

**theorem** `TGLExt.OLyapunovDeSpohn.a_seta_do_tempo_sse_balanco_nulo` (proof elided · prova elidida)

> ★★★★ A ENTROPIA DE VON NEUMANN E O BALANÇO DOS CORTES: com `H` autoadjunto, a entropia de von
>     Neumann não decresce ao longo de toda solução que parte de um estado se e somente se
>     `∑ (L Lᴴ − Lᴴ L) = 0`. Leitura [ONTO]: a seta do tempo é o balanço dos cortes.

```lean
theorem a_seta_do_tempo_sse_balanco_nulo [Nonempty ι] (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) :
    (∀ ρ : ℝ → Matrix ι ι ℂ, Solucao H L ρ → (ρ 0).PosSemidef → trace (ρ 0) = 1 →
      ∀ s t, 0 ≤ s → s ≤ t → entropiaVN (ρ s) ≤ entropiaVN (ρ t)) ↔ balanco L = 0 := …
```

### `TGLExt.OMeioDaContencao` · v421 · 35 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OMeioDaContencao.lean)

> # O preço da contenção: sem corte não há atrator único, nos extremos a lacuna some, o máximo está no meio
>
> Leitura [ONTO]: se `betatgl → 0`, a leitura é grátis, sem custo, sem corte efetivo: o sistema não
> se contém e não colapsa. Se `betatgl → ∞`, a leitura é instantânea e o sistema colapsa antes de ter
> estrutura. O poder está no valor finito de `betatgl`: a contenção calibrada.
>
> Sobre `OCorteEAPerdaControlada` e `OAtratorSemEsconderijo`: um psíon com Hamiltoniano
> `H = (ω/2)·σ_x` (a rotação que mistura os dois setores do bit) e um corte, `L = √betatgl · Pz`
> (`saltoDoCorte`, `Pz² = Pz`). O Lindblad é `lindPsion betatgl ω`.
>
> * `lindPsion_ff`, `lindPsion_ft`, `lindPsion_tf`, `lindPsion_tt`: o gerador em entradas. O corte
>   apaga a coerência com a taxa `γ = betatgl/2`; o Hamiltoniano gira com a frequência `ω`.
> * ★★★ `o_espectro_do_psion`: com `ω ≠ 0`, todo autovalor `μ` do Lindblad é `0`, `−γ`, ou raiz de
>   `μ² + γ μ + ω² = 0`. ★★ `o_modo_e_autovetor`: cada raiz tem o seu modo explícito `modo ω μ`, não
>   nulo para `ω ≠ 0`.
> * `taxaLenta γ ω`: `γ/2` se `γ ≤ 2ω`, `(γ − √(γ² − 4ω²))/2` se `γ > 2ω` (regime de Zeno). Com
>   `lacuna betatgl ω = taxaLenta (betatgl/2) ω`, `betatgl > 0` e `ω > 0`
>   (★★★ `a_parte_real_das_raizes`, ★★ `a_lacuna_e_atingida`, ★★★ `a_lacuna_e_a_taxa_do_atrator`):
>   todo autovetor de autovalor não nulo decai pelo menos com a lacuna, e há um que decai exatamente
>   com ela.
>
> Os três regimes:
>
> * ★★★ `sem_preco_nao_ha_atrator` (`betatgl = 0`, `ω ≠ 0`): dois estacionários distintos de traço um
>   (`½·1` e `Px`) e um modo de autovalor `iω` (parte real zero), que não decai.
> * ★★★ `com_preco_o_atrator_e_unico` (`betatgl > 0`, `ω ≠ 0`): o único estacionário de traço um é
>   `½·1` (o comutante de `{H, L}` é trivial, critério de `OAtratorSemEsconderijo`); com `ω > 0` a
>   lacuna é positiva (`a_lacuna_e_positiva`).
> * ★★★ `nos_extremos_a_lacuna_some` (`ω > 0`): `lacuna → 0` quando `betatgl → 0⁺` e quando
>   `betatgl → ∞` (no regime de Zeno a lacuna é ≤ `4ω²/betatgl`).
> * ★★★★ `a_potencia_vive_no_meio` (`ω > 0`): `lacuna ≤ ω` para todo `betatgl ≥ 0`, com igualdade só
>   em `betatgl = 4ω`.
>
> No extremo de cima os teoremas dão congelamento (efeito Zeno): a leitura forte demais prende o
> estado no setor lido, e a rotação que levaria ao atrator tem taxa `≈ ω²/γ → 0`. Para todo `betatgl`
> finito positivo e `ω ≠ 0` o estacionário de traço um existe e é único; o que some nos extremos é a
> lacuna.
>
> PAREDE: ★★★ `o_otimo_nao_escolhe_o_valor`: para todo `b > 0` há `ω > 0` (`ω = b/4`) cujo ótimo é
> `b`. O teorema fixa a razão `betatgl/ω = 4`, não o número: que `betatgl = α·√e` seja o ótimo não
> sai deste teorema; pediria a frequência interna `ω = betatgl/4`.
>
> A convergência de toda solução ao atrator é teorema em `ACosturaDaEquacaoMestra` (o psíon) e em
> `AConvergenciaSemEsconderijo` (dimensão finita, `H` e saltos autoadjuntos); a taxa exponencial
> está em `ATaxaDaConvergencia`. [OPEN]: a solução da equação mestra pela base de modos e a lacuna
> em dimensão maior que dois. A …

**def** `TGLExt.OMeioDaContencao.hamiltoniano`

> O Hamiltoniano do psíon: `H = (ω/2)·σ_x`.

```lean
noncomputable def hamiltoniano (ω : ℝ) : Matrix Bool Bool ℂ := ((ω / 2 : ℝ) : ℂ) • sx
```

**theorem** `TGLExt.OMeioDaContencao.hamiltoniano_herm` (proof elided · prova elidida)

```lean
theorem hamiltoniano_herm (ω : ℝ) : (hamiltoniano ω)ᴴ = hamiltoniano ω := …
```

**def** `TGLExt.OMeioDaContencao.lindPsion`

> O Lindblad do psíon: a rotação `H` e o corte `√betatgl · P_z`.

```lean
noncomputable def lindPsion (betatgl ω : ℝ) (X : Matrix Bool Bool ℂ) : Matrix Bool Bool ℂ :=
  lind (hamiltoniano ω) ![saltoDoCorte betatgl Pz] X
```

**theorem** `TGLExt.OMeioDaContencao.lindPsion_eq` (proof elided · prova elidida)

```lean
theorem lindPsion_eq (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X = (-Complex.I) • (hamiltoniano ω * X - X * hamiltoniano ω)
      + (betatgl : ℂ) • (Pz * X * Pz - (1 / 2 : ℂ) • (Pz * X + X * Pz)) := …
```

**theorem** `TGLExt.OMeioDaContencao.lindPsion_ff` (proof elided · prova elidida)

```lean
theorem lindPsion_ff (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X false false
      = -Complex.I * ((ω : ℂ) / 2) * (X true false - X false true) := …
```

**theorem** `TGLExt.OMeioDaContencao.lindPsion_ft` (proof elided · prova elidida)

```lean
theorem lindPsion_ft (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X false true
      = -Complex.I * ((ω : ℂ) / 2) * (X true true - X false false)
        - (betatgl : ℂ) / 2 * X false true := …
```

**theorem** `TGLExt.OMeioDaContencao.lindPsion_tf` (proof elided · prova elidida)

```lean
theorem lindPsion_tf (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X true false
      = -Complex.I * ((ω : ℂ) / 2) * (X false false - X true true)
        - (betatgl : ℂ) / 2 * X true false := …
```

**theorem** `TGLExt.OMeioDaContencao.lindPsion_tt` (proof elided · prova elidida)

```lean
theorem lindPsion_tt (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X true true
      = -Complex.I * ((ω : ℂ) / 2) * (X false true - X true false) := …
```

**def** `TGLExt.OMeioDaContencao.modo`

> O modo de um autovalor `μ` do bloco que gira.

```lean
noncomputable def modo (ω : ℝ) (μ : ℂ) : Matrix Bool Bool ℂ :=
  Matrix.of (fun i j => if i = j then (if i = false then Complex.I * ω else -(Complex.I * ω))
    else (if i = false then μ else -μ))
```

**theorem** `TGLExt.OMeioDaContencao.modo_ff` (proof elided · prova elidida)

```lean
theorem modo_ff (ω : ℝ) (μ : ℂ) : modo ω μ false false = Complex.I * ω := …
```

**theorem** `TGLExt.OMeioDaContencao.modo_ft` (proof elided · prova elidida)

```lean
theorem modo_ft (ω : ℝ) (μ : ℂ) : modo ω μ false true = μ := …
```

**theorem** `TGLExt.OMeioDaContencao.modo_tf` (proof elided · prova elidida)

```lean
theorem modo_tf (ω : ℝ) (μ : ℂ) : modo ω μ true false = -μ := …
```

**theorem** `TGLExt.OMeioDaContencao.modo_tt` (proof elided · prova elidida)

```lean
theorem modo_tt (ω : ℝ) (μ : ℂ) : modo ω μ true true = -(Complex.I * ω) := …
```

**theorem** `TGLExt.OMeioDaContencao.modo_ne_zero` (proof elided · prova elidida)

```lean
theorem modo_ne_zero (ω : ℝ) (hω : ω ≠ 0) (μ : ℂ) : modo ω μ ≠ 0 := …
```

**theorem** `TGLExt.OMeioDaContencao.o_modo_e_autovetor` (proof elided · prova elidida)

> ★★ O MODO É AUTOVETOR: se `μ² + (betatgl/2)·μ + ω² = 0`, o Lindblad leva o modo em `μ` vezes
>     ele mesmo.

```lean
theorem o_modo_e_autovetor (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (μ : ℂ)
    (hμ : μ ^ 2 + (betatgl : ℂ) / 2 * μ + (ω : ℂ) ^ 2 = 0) :
    lindPsion betatgl ω (modo ω μ) = μ • modo ω μ := …
```

**theorem** `TGLExt.OMeioDaContencao.o_espectro_do_psion` (proof elided · prova elidida)

> ★★★ O ESPECTRO DO PSÍON: todo autovalor do Lindblad é `0`, `−betatgl/2`, ou raiz de
>     `μ² + (betatgl/2)·μ + ω² = 0`.

```lean
theorem o_espectro_do_psion (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (hω : ω ≠ 0) (μ : ℂ)
    (X : Matrix Bool Bool ℂ) (hX : X ≠ 0) (h : lindPsion betatgl ω X = μ • X) :
    μ = 0 ∨ μ = -((betatgl : ℂ) / 2) ∨ μ ^ 2 + (betatgl : ℂ) / 2 * μ + (ω : ℂ) ^ 2 = 0 := …
```

**def** `TGLExt.OMeioDaContencao.taxaLenta`

> A taxa mais lenta: `γ/2` abaixo de `2ω`, `(γ − √(γ² − 4ω²))/2` acima (Zeno).

```lean
noncomputable def taxaLenta (γ ω : ℝ) : ℝ :=
  if γ ≤ 2 * ω then γ / 2 else (γ - Real.sqrt (γ ^ 2 - 4 * ω ^ 2)) / 2
```

**def** `TGLExt.OMeioDaContencao.lacuna`

> A LACUNA do psíon com o corte `√betatgl · P_z`.

```lean
noncomputable def lacuna (betatgl ω : ℝ) : ℝ := taxaLenta (betatgl / 2) ω
```

**theorem** `TGLExt.OMeioDaContencao.taxaLenta_le_metade` (proof elided · prova elidida)

```lean
theorem taxaLenta_le_metade (γ ω : ℝ) : taxaLenta γ ω ≤ γ / 2 := …
```

**theorem** `TGLExt.OMeioDaContencao.raiz_menor` (proof elided · prova elidida)

```lean
theorem raiz_menor (γ ω : ℝ) (hγ : 0 ≤ γ) : Real.sqrt (γ ^ 2 - 4 * ω ^ 2) ≤ γ := …
```

**theorem** `TGLExt.OMeioDaContencao.taxaLenta_nonneg` (proof elided · prova elidida)

```lean
theorem taxaLenta_nonneg (γ ω : ℝ) (hγ : 0 ≤ γ) : 0 ≤ taxaLenta γ ω := …
```

**theorem** `TGLExt.OMeioDaContencao.taxaLenta_pos` (proof elided · prova elidida)

```lean
theorem taxaLenta_pos (γ ω : ℝ) (hγ : 0 < γ) (hω : 0 < ω) : 0 < taxaLenta γ ω := …
```

**theorem** `TGLExt.OMeioDaContencao.a_parte_real_das_raizes` (proof elided · prova elidida)

> ★★★ A PARTE REAL DAS RAÍZES: toda raiz de `μ² + γ μ + ω² = 0` tem `Re μ ≤ −taxaLenta γ ω`.

```lean
theorem a_parte_real_das_raizes (γ ω : ℝ) (hγ : 0 ≤ γ) (hω : 0 < ω) (μ : ℂ)
    (hμ : μ ^ 2 + (γ : ℂ) * μ + (ω : ℂ) ^ 2 = 0) : μ.re ≤ -taxaLenta γ ω := …
```

**theorem** `TGLExt.OMeioDaContencao.a_lacuna_e_atingida` (proof elided · prova elidida)

> ★★ A LACUNA É ATINGIDA: há uma raiz com `Re μ = −taxaLenta γ ω`.

```lean
theorem a_lacuna_e_atingida (γ ω : ℝ) (hγ : 0 ≤ γ) (hω : 0 < ω) :
    ∃ μ : ℂ, μ ^ 2 + (γ : ℂ) * μ + (ω : ℂ) ^ 2 = 0 ∧ μ.re = -taxaLenta γ ω := …
```

**theorem** `TGLExt.OMeioDaContencao.a_luz_e_estacionaria_no_psion` (proof elided · prova elidida)

> O psíon tem a luz como estacionário em todo `betatgl`.

```lean
theorem a_luz_e_estacionaria_no_psion (betatgl ω : ℝ) (hb : 0 ≤ betatgl) :
    lindPsion betatgl ω umAbsoluto = 0 := …
```

**theorem** `TGLExt.OMeioDaContencao.Px_eq` (proof elided · prova elidida)

```lean
theorem Px_eq : Px = (1 / 2 : ℂ) • (1 + sx) := …
```

**theorem** `TGLExt.OMeioDaContencao.sx_comuta_com_Px` (proof elided · prova elidida)

```lean
theorem sx_comuta_com_Px : sx * Px = Px * sx := …
```

**theorem** `TGLExt.OMeioDaContencao.sem_preco_nao_ha_atrator` (proof elided · prova elidida)

> ★★★ SEM PREÇO NÃO HÁ ATRATOR: com `betatgl = 0`, `½·1` e `P_x` são dois estacionários distintos
>     de traço um, e o modo de autovalor `iω` não decai (parte real zero).

```lean
theorem sem_preco_nao_ha_atrator (ω : ℝ) (hω : ω ≠ 0) :
    lindPsion 0 ω umAbsoluto = 0 ∧ lindPsion 0 ω Px = 0 ∧ trace Px = 1 ∧
      Px ≠ umAbsoluto ∧
      lindPsion 0 ω (modo ω (Complex.I * ω)) = (Complex.I * ω) • modo ω (Complex.I * ω) ∧
      modo ω (Complex.I * ω) ≠ 0 ∧ (Complex.I * (ω : ℂ)).re = 0 := …
```

**theorem** `TGLExt.OMeioDaContencao.com_preco_o_atrator_e_unico` (proof elided · prova elidida)

> ★★★ COM PREÇO FINITO O ATRATOR É ÚNICO: com `betatgl > 0` e `ω ≠ 0`, o único estacionário de
>     traço um é `½·1`: o comutante de `{H, L}` é trivial.

```lean
theorem com_preco_o_atrator_e_unico (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : ω ≠ 0)
    (σ : Matrix Bool Bool ℂ) (hσ : lindPsion betatgl ω σ = 0) (hσt : trace σ = 1) :
    σ = umAbsoluto := …
```

**theorem** `TGLExt.OMeioDaContencao.a_lacuna_e_positiva` (proof elided · prova elidida)

> A lacuna é positiva com preço positivo.

```lean
theorem a_lacuna_e_positiva (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : 0 < ω) :
    0 < lacuna betatgl ω := …
```

**theorem** `TGLExt.OMeioDaContencao.a_lacuna_e_a_taxa_do_atrator` (proof elided · prova elidida)

> ★★★ A LACUNA É A TAXA DO ATRATOR: com `betatgl > 0` e `ω > 0`, todo autovetor de autovalor não
>     nulo decai pelo menos com a lacuna, e há um autovetor que decai exatamente com ela.

```lean
theorem a_lacuna_e_a_taxa_do_atrator (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : 0 < ω) :
    (∀ (μ : ℂ) (X : Matrix Bool Bool ℂ), X ≠ 0 → lindPsion betatgl ω X = μ • X → μ ≠ 0 →
        μ.re ≤ -lacuna betatgl ω) ∧
      (∃ (μ : ℂ) (X : Matrix Bool Bool ℂ), X ≠ 0 ∧ lindPsion betatgl ω X = μ • X ∧
        μ.re = -lacuna betatgl ω) := …
```

**theorem** `TGLExt.OMeioDaContencao.nos_extremos_a_lacuna_some` (proof elided · prova elidida)

> ★★★ NOS EXTREMOS A LACUNA SOME: `lacuna → 0` quando `betatgl → 0⁺` e quando `betatgl → ∞`.

```lean
theorem nos_extremos_a_lacuna_some (ω : ℝ) (hω : 0 < ω) :
    Tendsto (fun b => lacuna b ω) (𝓝[>] 0) (𝓝 0) ∧
      Tendsto (fun b => lacuna b ω) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OMeioDaContencao.a_potencia_vive_no_meio` (proof elided · prova elidida)

> ★★★★ A POTÊNCIA VIVE NO MEIO: `lacuna ≤ ω` para todo `betatgl ≥ 0`, e a igualdade vale
>     exatamente em `betatgl = 4ω`.

```lean
theorem a_potencia_vive_no_meio (ω : ℝ) (hω : 0 < ω) :
    (∀ b : ℝ, 0 ≤ b → lacuna b ω ≤ ω) ∧ lacuna (4 * ω) ω = ω ∧
      (∀ b : ℝ, 0 ≤ b → b ≠ 4 * ω → lacuna b ω < ω) := …
```

**theorem** `TGLExt.OMeioDaContencao.o_otimo_nao_escolhe_o_valor` (proof elided · prova elidida)

> ★★★ PAREDE: O ÓTIMO NÃO ESCOLHE O VALOR. Para todo `b > 0` há uma frequência `ω > 0` cujo
>     ótimo é exatamente `b`: o teorema fixa a razão `betatgl/ω = 4`, não o número `betatgl`.

```lean
theorem o_otimo_nao_escolhe_o_valor (b : ℝ) (hb : 0 < b) :
    ∃ ω : ℝ, 0 < ω ∧ lacuna b ω = ω ∧ ∀ b' : ℝ, 0 ≤ b' → b' ≠ b → lacuna b' ω < ω := …
```

**theorem** `TGLExt.OMeioDaContencao.o_preco_da_contencao` (proof elided · prova elidida)

> ★★★★ O PREÇO DA CONTENÇÃO, junto, para `ω > 0`: com `betatgl = 0`, `Px` é estacionário de traço
>     um distinto de `½·1`; com `betatgl > 0`, o único estacionário de traço um é `½·1` e a lacuna é
>     positiva; a lacuna tende a zero nos dois extremos; o máximo `ω` é atingido só em
>     `betatgl = 4ω`.

```lean
theorem o_preco_da_contencao (ω : ℝ) (hω : 0 < ω) :
    (lindPsion 0 ω Px = 0 ∧ Px ≠ umAbsoluto ∧ trace Px = 1) ∧
      (∀ b : ℝ, 0 < b → ∀ σ : Matrix Bool Bool ℂ, lindPsion b ω σ = 0 → trace σ = 1 →
        σ = umAbsoluto) ∧
      (∀ b : ℝ, 0 < b → 0 < lacuna b ω) ∧
      Tendsto (fun b => lacuna b ω) (𝓝[>] 0) (𝓝 0) ∧
      Tendsto (fun b => lacuna b ω) atTop (𝓝 0) ∧
      lacuna (4 * ω) ω = ω ∧ (∀ b : ℝ, 0 ≤ b → b ≠ 4 * ω → lacuna b ω < ω) := …
```

### `TGLExt.OPassoNosDoisSinais` · v421 · 22 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPassoNosDoisSinais.lean)

> # O passo de propagação nos dois sinais
>
> As duplas de uma cláusula filtrada já ocorrem na cláusula original, e a inversão comuta com a
> formação das duplas. Logo o passo duplo preserva a condição de Horn renomeável. A invariância por
> renomeação e `satcru_propaga` preservam SAT. Quando o número de cláusulas não diminui, não há
> unidade em nenhum dos dois sinais e o passo duplo é a identidade.
>
> Prova-se `o_passo_nos_dois_sinais_decide : OPassoNosDoisSinaisDecide` (em toda fórmula Horn
> renomeável, `n ≥ |f|` passos nos dois sinais e o teste da cláusula vazia dão o bit SAT) e
> `sem_os_dois_a_dois_o_passo_erra` (a fórmula das quatro cláusulas de dois lados sobre duas
> letras não tem Nome, e o decisor responde verdadeiro com qualquer número de passos).
> [KNOWN: Henschen e Wos, 1974.] São fatos da função: não constroem máquina de fita.

**def** `TGLExt.OPassoNosDoisSinais.inverteLado`

> O lado com o sinal trocado.

```lean
private def inverteLado (p : ℕ × Bool) : ℕ × Bool := (p.1, !p.2)
```

**theorem** `TGLExt.OPassoNosDoisSinais.inverte_length` (proof elided · prova elidida)

> Inverter não muda o número de cláusulas.

```lean
private theorem inverte_length (f : FormulaCrua) : (inverte f).length = f.length := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.inverte_inverte` (proof elided · prova elidida)

> Inverter duas vezes devolve a fórmula original.

```lean
private theorem inverte_inverte (f : FormulaCrua) : inverte (inverte f) = f := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.satcru_inverte` (proof elided · prova elidida)

> Inverter é a renomeação pela leitura constante verdadeira.

```lean
private theorem satcru_inverte (f : FormulaCrua) : SATcru (inverte f) ↔ SATcru f := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.doisADoisDe_inverte` (proof elided · prova elidida)

> A inversão comuta com a formação das duplas de uma cláusula.

```lean
private theorem doisADoisDe_inverte (C : List (ℕ × Bool)) :
    doisADoisDe (C.map inverteLado) = (doisADoisDe C).map (List.map inverteLado) := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.doisADois_inverte` (proof elided · prova elidida)

> A inversão comuta com a formação das duplas de uma fórmula.

```lean
private theorem doisADois_inverte (f : FormulaCrua) :
    doisADois (inverte f) = inverte (doisADois f) := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.mem_doisADoisDe_filter` (proof elided · prova elidida)

> Toda dupla de uma cláusula filtrada já é uma dupla da cláusula original.

```lean
private theorem mem_doisADoisDe_filter {C D : List (ℕ × Bool)} (p : ℕ × Bool → Bool)
    (h : D ∈ doisADoisDe (C.filter p)) : D ∈ doisADoisDe C := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.hornRenomeavel_fixa` (proof elided · prova elidida)

> Fixar uma letra preserva a condição de Horn renomeável.

```lean
private theorem hornRenomeavel_fixa (f : FormulaCrua) (i : ℕ)
    (h : HornRenomeavel f) : HornRenomeavel (fixa i f) := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.hornRenomeavel_propaga` (proof elided · prova elidida)

> O passo positivo preserva a condição de Horn renomeável.

```lean
private theorem hornRenomeavel_propaga {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (propaga f) := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.hornRenomeavel_inverte` (proof elided · prova elidida)

> A inversão preserva a condição de Horn renomeável.

```lean
private theorem hornRenomeavel_inverte {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (inverte f) := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.hornRenomeavel_propagaD` (proof elided · prova elidida)

> O passo duplo preserva a condição de Horn renomeável.

```lean
private theorem hornRenomeavel_propagaD {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (propagaD f) := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.satcru_propagaD` (proof elided · prova elidida)

> O passo duplo preserva SAT.

```lean
private theorem satcru_propagaD (f : FormulaCrua) : SATcru (propagaD f) ↔ SATcru f := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.propagaD_length_le` (proof elided · prova elidida)

> O passo duplo não aumenta o número de cláusulas.

```lean
private theorem propagaD_length_le (f : FormulaCrua) : (propagaD f).length ≤ f.length := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.unidade_none_de_passoD_length_eq` (proof elided · prova elidida)

> Se o passo duplo preserva o comprimento, não há unidade positiva.

```lean
private theorem unidade_none_de_passoD_length_eq {f : FormulaCrua}
    (h : (propagaD f).length = f.length) : unidade f = none := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.unidade_inverte_none_de_passoD_length_eq` (proof elided · prova elidida)

> Se o passo duplo preserva o comprimento, não há unidade negativa.

```lean
private theorem unidade_inverte_none_de_passoD_length_eq {f : FormulaCrua}
    (h : (propagaD f).length = f.length) : unidade (inverte f) = none := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.propagaD_eq_of_length_eq` (proof elided · prova elidida)

> Se o passo duplo preserva o comprimento, ele é a identidade.

```lean
private theorem propagaD_eq_of_length_eq {f : FormulaCrua}
    (h : (propagaD f).length = f.length) : propagaD f = f := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.satcru_passosD` (proof elided · prova elidida)

> Os passos duplos preservam SAT.

```lean
private theorem satcru_passosD (n : ℕ) (f : FormulaCrua) :
    SATcru (propagaD^[n] f) ↔ SATcru f := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.hornRenomeavel_passosD` (proof elided · prova elidida)

> Os passos duplos preservam a condição de Horn renomeável.

```lean
private theorem hornRenomeavel_passosD (n : ℕ) {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (propagaD^[n] f) := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.sem_unidades_passosD` (proof elided · prova elidida)

> Depois de `n ≥ |f|` passos duplos não há unidade em nenhum dos dois sinais.

```lean
private theorem sem_unidades_passosD (n : ℕ) (f : FormulaCrua) (hn : f.length ≤ n) :
    unidade (propagaD^[n] f) = none ∧ unidade (inverte (propagaD^[n] f)) = none := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.satcru_de_sem_unidades` (proof elided · prova elidida)

> No ponto fixo sem cláusula vazia, um Nome das duplas já é um Nome da fórmula.

```lean
private theorem satcru_de_sem_unidades {g : FormulaCrua} (hH : HornRenomeavel g)
    (hu : unidade g = none) (huI : unidade (inverte g) = none) (hv : temVazia g = false) :
    SATcru g := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.o_passo_nos_dois_sinais_decide` (proof elided · prova elidida)

> Em toda fórmula Horn renomeável, os passos nos dois sinais decidem SAT.

```lean
theorem o_passo_nos_dois_sinais_decide : OPassoNosDoisSinaisDecide := …
```

**theorem** `TGLExt.OPassoNosDoisSinais.sem_os_dois_a_dois_o_passo_erra` (proof elided · prova elidida)

> A fórmula de quatro cláusulas de dois lados é a parede do passo sem a condição das duplas.

```lean
theorem sem_os_dois_a_dois_o_passo_erra : SemOsDoisADoisOPassoErra := …
```

### `TGLExt.OPomboBinario` · v421 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPomboBinario.lean)

> # O POMBO BINÁRIO: a família em que toda eliminação simbólica com BDD é exponencial
>
> `ODAGDaEliminacao` decide `SAT` eliminando as letras uma a uma (`∃x. F = F[x:=0] ∨ F[x:=1]`) num DAG
> partilhado, com prova de correção completa no kernel; a implementação medida usa BDD canônico (OBDD),
> com ordens trocadas e compactação dos nós vivos. A literatura já tem a parede desta classe de
> algoritmos [KNOWN]:
>
> * Itsykson e Ovcharov, “On Limits of Symbolic Approach to SAT Solving”, SAT 2024 (LIPIcs 305, 19):
>   todo algoritmo OBDD(∧, ∃, reordenação), isto é, conjunção, eliminação existencial e troca dinâmica da
>   ordem das letras, roda em tempo exponencial no princípio do pombo BINÁRIO `BPHP^{n+1}_n`.
> * Segerlind, “Nearly-exponential size lower bounds for symbolic quantifier elimination algorithms and
>   OBDD-based proofs of unsatisfiability” (2007): cota `2^{Ω((N / log N)^{1/7})}` para toda ordem das
>   letras e toda agenda das cláusulas.
>
> A família da parede citada não é o pombo unário (um bit por par pombo-casa); é o pombo binário: cada
> pombo escreve o número da sua casa em `k` bits.
>
> O que esta pedra PROVA (sem sorry, sem axiom), no tipo do kernel (`CNF`, `satisfeita`, `SAT`):
>
> * `pomboBinario k`: a fórmula com `2^k + 1` pombos, `2^k` casas e `k` letras por pombo; para cada par de
>   pombos e cada casa, a cláusula “os dois não estão nessa casa” (`2k` literais).
> * `a_clausula_dos_dois_na_mesma_casa_cai`: se os dois pombos escrevem a mesma casa, a cláusula cai.
> * ★★ `o_pombo_binario_nao_tem_nome`: `¬ SAT (pomboBinario k)` para todo `k`.
>
> O que fica citado e não tipado: a cota inferior de Itsykson–Ovcharov e a de Segerlind. A pedra dá a
> família no formato da fita; não prova a cota inferior e não move `AFronteira`.

**def** `TGLExt.OPomboBinario.letra`

> A letra do bit `b` do pombo `p`.

```lean
def letra (p : Fin m) (b : Fin k) : Fin (m * k) := finProdFinEquiv (p, b)
```

**def** `TGLExt.OPomboBinario.casaDe`

> A casa que a palavra `x` escreve para o pombo `p`, em `k` bits.

```lean
def casaDe (x : Fin (m * k) → Bool) (p : Fin m) : Fin k → Bool := fun b => x (letra p b)
```

**def** `TGLExt.OPomboBinario.clausula`

> A cláusula “os pombos `p` e `q` não estão os dois na casa `h`”.

```lean
def clausula (p q : Fin m) (h : Fin k → Bool) : Clausula (m * k) :=
  (List.finRange k).map (fun b => (⟨letra p b, !h b⟩ : Literal (m * k)))
    ++ (List.finRange k).map (fun b => (⟨letra q b, !h b⟩ : Literal (m * k)))
```

**def** `TGLExt.OPomboBinario.pomboBinario`

> O pombo binário com `2^k + 1` pombos e `2^k` casas.

```lean
noncomputable def pomboBinario (k : ℕ) : CNF ((2 ^ k + 1) * k) :=
  ((Finset.univ.filter
      (fun t : Fin (2 ^ k + 1) × Fin (2 ^ k + 1) × (Fin k → Bool) => t.1 < t.2.1)).toList).map
    (fun t => clausula t.1 t.2.1 t.2.2)
```

**theorem** `TGLExt.OPomboBinario.a_clausula_dos_dois_na_mesma_casa_cai` (proof elided · prova elidida)

> Se os dois pombos escrevem a casa `h`, a cláusula deles nessa casa cai.

```lean
theorem a_clausula_dos_dois_na_mesma_casa_cai (x : Fin (m * k) → Bool) (p q : Fin m)
    (h : Fin k → Bool) (hp : casaDe x p = h) (hq : casaDe x q = h) :
    satisfeita (clausula p q h) x ≠ true := …
```

**theorem** `TGLExt.OPomboBinario.clausula_na_formula` (proof elided · prova elidida)

> A cláusula do par `p < q` na casa `h` está na fórmula.

```lean
theorem clausula_na_formula (p q : Fin (2 ^ k + 1)) (hpq : p < q) (h : Fin k → Bool) :
    clausula p q h ∈ pomboBinario k := …
```

**theorem** `TGLExt.OPomboBinario.o_pombo_binario_nao_tem_nome` (proof elided · prova elidida)

> ★★ **O POMBO BINÁRIO NÃO TEM NOME.**

```lean
theorem o_pombo_binario_nao_tem_nome (k : ℕ) : ¬ SAT (pomboBinario k) := …
```

### `TGLExt.OPositividadeDeBostConnes` · v421 · 46 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPositividadeDeBostConnes.lean)

> ## A escala, os monômios e a ação na base

**abbrev** `TGLExt.OPositividadeDeBostConnes.Mono`

> Um monômio da escala: `(m, n)` lê `μ_m μ_n*`.

```lean
abbrev Mono := ℕ × ℕ
```

**def** `TGLExt.OPositividadeDeBostConnes.adjunto`

> O adjunto troca os dois lados: `(μ_m μ_n*)* = μ_n μ_m*`.

```lean
def adjunto (x : Mono) : Mono := (x.2, x.1)
```

**def** `TGLExt.OPositividadeDeBostConnes.produto`

> O produto de dois monômios, por definição: com `d = gcd(n, a)`,
>     `(μ_m μ_n*)(μ_a μ_b*) = μ_{m·(a/d)} μ_{b·(n/d)}*`, segundo a relação `μ_n* μ_a = μ_{a/d} μ_{n/d}*`
>     [KNOWN: Bost e Connes, 1995]; nas ações dos índices é a composição
>     (`AClassificacaoKMSDeBostConnes.o_produto_e_a_composicao`).

```lean
def produto (x y : Mono) : Mono :=
  (x.1 * (y.1 / Nat.gcd x.2 y.1), y.2 * (x.2 / Nat.gcd x.2 y.1))
```

**def** `TGLExt.OPositividadeDeBostConnes.age`

> Onde o monômio leva o vetor de base `ε_k`: `μ_m μ_n* ε_k = ε_{m·(k/n)}` se `n ∣ k`, e `0`
>     se não divide. `none` é o zero.

```lean
def age (x : Mono) (k : ℕ) : Option ℕ :=
  if x.2 ∣ k then some (x.1 * (k / x.2)) else none
```

**def** `TGLExt.OPositividadeDeBostConnes.nucleo`

> O núcleo da forma no passo `k`: `⟨x ε_k, y ε_k⟩`, que é 1 quando os dois caem no mesmo
>     vetor de base e 0 quando caem em vetores diferentes ou no zero.

```lean
def nucleo (x y : Mono) (k : ℕ) : ℝ :=
  if age x k = age y k ∧ age x k ≠ none then 1 else 0
```

**def** `TGLExt.OPositividadeDeBostConnes.peso`

> O peso de Gibbs do passo `k` na escala: `k^{-β}`. No passo 0 o peso é zero para `β > 0`
>     (`peso_zero`).

```lean
def peso (β : ℝ) (k : ℕ) : ℝ := (k : ℝ) ^ (-β)
```

**def** `TGLExt.OPositividadeDeBostConnes.particao`

> A partição: `Z(β) = Σ k^{-β}`; para `β > 1` é a série da zeta (`OSistemaDeBostConnes`), e a
>     igualdade `particao β = ζ(β)` não é enunciada aqui.

```lean
def particao (β : ℝ) : ℝ := ∑' k : ℕ, peso β k
```

**def** `TGLExt.OPositividadeDeBostConnes.forma`

> A forma de Gibbs do par de monômios: `Σ_k k^{-β} ⟨x ε_k, y ε_k⟩`.

```lean
def forma (β : ℝ) (x y : Mono) : ℝ := ∑' k : ℕ, peso β k * nucleo x y k
```

**def** `TGLExt.OPositividadeDeBostConnes.estado`

> O estado nos monômios: `ω(μ_m μ_n*) = [m = n]·n^{-β}`.

```lean
def estado (β : ℝ) (x : Mono) : ℝ := if x.1 = x.2 then peso β x.1 else 0
```

**theorem** `TGLExt.OPositividadeDeBostConnes.re_mul_ofReal` (proof elided · prova elidida)

```lean
theorem re_mul_ofReal (z : ℂ) (r : ℝ) : (z * (r : ℂ)).re = z.re * r := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.im_mul_ofReal` (proof elided · prova elidida)

```lean
theorem im_mul_ofReal (z : ℂ) (r : ℝ) : (z * (r : ℂ)).im = z.im * r := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.im_star_mul` (proof elided · prova elidida)

```lean
theorem im_star_mul (z w : ℂ) : (star z * w).im = -((star w * z).im) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.peso_zero` (proof elided · prova elidida)

```lean
theorem peso_zero {β : ℝ} (hβ : 0 < β) : peso β 0 = 0 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.peso_um` (proof elided · prova elidida)

```lean
theorem peso_um (β : ℝ) : peso β 1 = 1 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.peso_nonneg` (proof elided · prova elidida)

```lean
theorem peso_nonneg (β : ℝ) (k : ℕ) : 0 ≤ peso β k := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.peso_mul` (proof elided · prova elidida)

```lean
theorem peso_mul (β : ℝ) (m k : ℕ) : peso β (m * k) = peso β m * peso β k := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.peso_eq_inv` (proof elided · prova elidida)

```lean
theorem peso_eq_inv (β : ℝ) (k : ℕ) : peso β k = ((k : ℝ) ^ β)⁻¹ := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.peso_somavel` (proof elided · prova elidida)

> Acima de um a partição converge (é o mesmo limiar de `OSistemaDeBostConnes`).

```lean
theorem peso_somavel {β : ℝ} (hβ : 1 < β) : Summable (peso β) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.particao_pos` (proof elided · prova elidida)

```lean
theorem particao_pos {β : ℝ} (hβ : 1 < β) : 0 < particao β := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.nucleo_nonneg` (proof elided · prova elidida)

```lean
theorem nucleo_nonneg (x y : Mono) (k : ℕ) : 0 ≤ nucleo x y k := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.nucleo_le_um` (proof elided · prova elidida)

```lean
theorem nucleo_le_um (x y : Mono) (k : ℕ) : nucleo x y k ≤ 1 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.nucleo_simetrico` (proof elided · prova elidida)

```lean
theorem nucleo_simetrico (x y : Mono) (k : ℕ) : nucleo y x k = nucleo x y k := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.forma_somavel` (proof elided · prova elidida)

```lean
theorem forma_somavel {β : ℝ} (hβ : 1 < β) (x y : Mono) :
    Summable (fun k => peso β k * nucleo x y k) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.forma_simetrica` (proof elided · prova elidida)

```lean
theorem forma_simetrica (β : ℝ) (x y : Mono) : forma β y x = forma β x y := …
```

**def** `TGLExt.OPositividadeDeBostConnes.fibra`

> A fibra: a soma dos coeficientes que caem no mesmo lugar.

```lean
def fibra {N : ℕ} {V : Type} [DecidableEq V] (A : Fin N → Option V) (c : Fin N → ℂ)
    (v : Option V) : ℂ :=
  ∑ j ∈ Finset.univ.filter (fun j => A j = v), c j
```

**theorem** `TGLExt.OPositividadeDeBostConnes.forma_de_gram` (proof elided · prova elidida)

> ★★★ A FORMA DE GRAM: `0 ≤ Σ c̄ᵢ cⱼ [Aᵢ = Aⱼ ≠ none]` (soma de quadrados nas fibras).

```lean
theorem forma_de_gram {N : ℕ} {V : Type} [DecidableEq V] (A : Fin N → Option V) (c : Fin N → ℂ)
    (K : Fin N → Fin N → ℝ)
    (hK : ∀ i j, K i j = if A i = A j ∧ A i ≠ none then (1 : ℝ) else 0) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * ((K i j : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.gram_real` (proof elided · prova elidida)

> A mesma forma, lida na reta: como o núcleo é real, a parte real carrega tudo.

```lean
theorem gram_real {N : ℕ} (x : Fin N → Mono) (c : Fin N → ℂ) (k : ℕ) :
    0 ≤ ∑ i, ∑ j, (star (c i) * c j).re * nucleo (x i) (x j) k := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_forma_e_positiva` (proof elided · prova elidida)

> ★★★★ A FORMA DE GIBBS É SEMIDEFINIDA POSITIVA: para `β > 1` e toda combinação finita de
>     monômios, `Σ Re(c̄ᵢcⱼ)·forma(xᵢ, xⱼ) ≥ 0`. Cada passo da escala dá um quadrado (a forma de Gram),
>     e o peso de Gibbs é não negativo em todo passo.

```lean
theorem a_forma_e_positiva {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, (star (c i) * c j).re * forma β (x i) (x j) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.nucleo_eq_um_iff` (proof elided · prova elidida)

```lean
theorem nucleo_eq_um_iff {x y : Mono} {k : ℕ} :
    (age x k = age y k ∧ age x k ≠ none) ↔
      (x.2 ∣ k ∧ y.2 ∣ k ∧ x.1 * (k / x.2) = y.1 * (k / y.2)) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_razao_decide` (proof elided · prova elidida)

> Na escala, dois monômios caem no mesmo degrau se e só se têm a mesma razão.

```lean
theorem a_razao_decide {m n a b s t : ℕ} (hb : 0 < b) (hs : 0 < s) (h : n * s = b * t) :
    (m * s = a * t) ↔ (m * b = a * n) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_razao_no_passo` (proof elided · prova elidida)

```lean
theorem a_razao_no_passo {x y : Mono} (hx : 0 < x.2) (hy : 0 < y.2) {k : ℕ} (hk : 0 < k)
    (hdx : x.2 ∣ k) (hdy : y.2 ∣ k) :
    (x.1 * (k / x.2) = y.1 * (k / y.2)) ↔ x.1 * y.2 = y.1 * x.2 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.lcm_pos` (proof elided · prova elidida)

```lean
theorem lcm_pos {m n : ℕ} (hm : 0 < m) (hn : 0 < n) : 0 < Nat.lcm m n := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.gcd_pos` (proof elided · prova elidida)

```lean
theorem gcd_pos {m a : ℕ} (hm : 0 < m) : 0 < Nat.gcd m a := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_nucleo_e_a_razao` (proof elided · prova elidida)

> O núcleo em forma fechada: só a razão e o lcm dos denominadores.

```lean
theorem o_nucleo_e_a_razao {x y : Mono} (hx : 0 < x.2) (hy : 0 < y.2) {k : ℕ} (hk : 0 < k) :
    nucleo x y k = if x.1 * y.2 = y.1 * x.2 ∧ Nat.lcm x.2 y.2 ∣ k then 1 else 0 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_soma_sobre_os_multiplos` (proof elided · prova elidida)

> A soma do peso sobre os múltiplos de `N` é o peso de `N` vezes a partição inteira.

```lean
theorem a_soma_sobre_os_multiplos (β : ℝ) {N : ℕ} (hN : 0 < N) :
    ∑' k : ℕ, peso β k * (if N ∣ k then (1 : ℝ) else 0) = peso β N * particao β := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_forma_e_a_razao` (proof elided · prova elidida)

> ★★★ A FORMA EM FORMA FECHADA: fora da razão comum ela é zero; na razão comum é o degrau
>     do `lcm` vezes a partição.

```lean
theorem a_forma_e_a_razao {β : ℝ} (hβ : 0 < β) {x y : Mono} (hx : 0 < x.2) (hy : 0 < y.2) :
    forma β x y
      = if x.1 * y.2 = y.1 * x.2 then peso β (Nat.lcm x.2 y.2) * particao β else 0 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_gcd_e_o_lcm` (proof elided · prova elidida)

> Quando as razões coincidem, `gcd(m, a)·lcm(n, b) = n·a`. É a identidade que faz o produto
>     dos monômios cair exatamente no degrau do `lcm`.

```lean
theorem o_gcd_e_o_lcm {m n a b : ℕ} (hn : 0 < n) (h : m * b = a * n) :
    Nat.gcd m a * Nat.lcm n b = n * a := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_produto_do_adjunto` (proof elided · prova elidida)

> O estado no produto `x* y`, em forma fechada.

```lean
theorem o_produto_do_adjunto (β : ℝ) {x y : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    estado β (produto (adjunto x) y)
      = if x.1 * y.2 = y.1 * x.2 then peso β (Nat.lcm x.2 y.2) else 0 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_forma_e_o_estado` (proof elided · prova elidida)

> ★★★★ A FORMA DE GIBBS É O ESTADO VEZES A PARTIÇÃO: `Σ_k k^{-β} ⟨x ε_k, y ε_k⟩ = ω(x* y)·Z(β)`,
>     para `β > 0` e índices positivos; para `β > 1`, `Z(β) > 0` e a positividade da forma passa a
>     `estado`.

```lean
theorem a_forma_e_o_estado {β : ℝ} (hβ : 0 < β) {x y : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2)
    (hy2 : 0 < y.2) : forma β x y = estado β (produto (adjunto x) y) * particao β := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_estado_do_alcance` (proof elided · prova elidida)

> O alcance de um monômio: `ω(x* x) = n^{-β}`, o peso do denominador.

```lean
theorem o_estado_do_alcance (β : ℝ) {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    estado β (produto (adjunto x) x) = peso β x.2 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_estado_e_hermitiano` (proof elided · prova elidida)

> O estado é hermitiano nos monômios: `ω(x* y) = ω(y* x)`.

```lean
theorem o_estado_e_hermitiano (β : ℝ) {x y : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2)
    (hy1 : 0 < y.1) (hy2 : 0 < y.2) :
    estado β (produto (adjunto y) x) = estado β (produto (adjunto x) y) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_estado_de_bost_connes_e_positivo` (proof elided · prova elidida)

> ★★★★ POSITIVIDADE DO FUNCIONAL DIAGONAL: para `β > 1`, índices positivos e coeficientes
>     complexos, `0 ≤ Σ Re(c̄ᵢcⱼ)·estado β (xᵢ* xⱼ)`, com `estado β (m,n) = [m = n]·n^{-β}` [REAL]. A
>     relação KMS não entra no enunciado; a unicidade sob ela, com a invariância pela fase e o valor 1
>     na unidade, está em `AClassificacaoKMSDeBostConnes`.

```lean
theorem o_estado_de_bost_connes_e_positivo {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, (star (c i) * c j).re * estado β (produto (adjunto (x i)) (x j)) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_forma_do_estado_e_real` (proof elided · prova elidida)

> A forma quadrática do estado é real: a parte imaginária some, porque o núcleo é
>     hermitiano. Logo a desigualdade na reta é a desigualdade inteira.

```lean
theorem a_forma_do_estado_e_real {N : ℕ} (β : ℝ) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    ∑ i, ∑ j, star (c i) * c j * ((estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ)
      = ((∑ i, ∑ j, (star (c i) * c j).re
          * estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_estado_e_positivo_em_C` (proof elided · prova elidida)

> ★★★★ A POSITIVIDADE INTEIRA, com coeficientes complexos, para `β > 1`: `ω(a* a) ≥ 0` em ℂ.

```lean
theorem o_estado_e_positivo_em_C {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * ((estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.o_elo_com_o_nome` (proof elided · prova elidida)

> `estado 1 (2, 2) = 1/2`: o valor do funcional diagonal em `μ₂ μ₂*` para `β = 1` [REAL]. Leitura
>     [ONTO]: o meio do Nome de Cuntz.

```lean
theorem o_elo_com_o_nome : estado 1 (2, 2) = 1 / 2 := …
```

**theorem** `TGLExt.OPositividadeDeBostConnes.a_positividade_de_bost_connes` (proof elided · prova elidida)

> ★★★★ Reunião, para `β > 1` e índices positivos: `estado` é semidefinido positivo nos monômios;
>     `forma β y z` é `estado β (y* z)` vezes a partição; `estado β (y* y) = y.2^{-β}`;
>     `particao β > 0`.

```lean
theorem a_positividade_de_bost_connes {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    (0 ≤ ∑ i, ∑ j, star (c i) * c j
        * ((estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ))
    ∧ (∀ y z : Mono, 0 < y.1 → 0 < y.2 → 0 < z.2 →
        forma β y z = estado β (produto (adjunto y) z) * particao β)
    ∧ (∀ y : Mono, 0 < y.1 → 0 < y.2 → estado β (produto (adjunto y) y) = peso β y.2)
    ∧ 0 < particao β := …
```

### `TGLExt.OPrecoPorTermoDaLuz` · v421 · 36 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPrecoPorTermoDaLuz.lean)

> # A rede grossa da luz de uma partícula e a cunha ergódica que o contrato H2 exige
>
> Sobre `TGLExt.LightOneParticleByTerm` e `TGLExt.TheImportedSecondQuantization`.
>
> 1. `LightOneParticle` tem habitante sem hipótese (`luzDeRedeGrossa`, `a_luz_de_uma_particula_tem_habitante`):
>    helicidade 1, as translações `U1` e o boost `B0`, a continuidade forte das translações e a ausência de autovetor
>    das translações nulas (`light_translations_strongly_continuous`, `light_null_translations_no_eigen`), e a rede
>    K(O) = ⊤ se O contém um transladado da cunha direita, ⊥ se não. Isotonia, localidade e covariância por
>    translações e boosts são teoremas; a localidade segue de `cunhas_nao_sao_tipo_espaco`. É um habitante do tipo,
>    que não fixa a rede; a rede grossa não é a da localização modular [KNOWN: Brunetti–Guido–Longo 2002].
>
> 2. Todo habitante de `ContratoH2 W R N` satisfaz, pelo argumento de Mautner (o boost dilata a translação nula, e a
>    continuidade leva o parâmetro da translação a zero):
>    * `o_boost_nao_tem_autovetor_fora_do_vacuo`: todo autovetor do grupo de boosts, com autovalores de módulo 1,
>      está na reta do vácuo;
>    * `o_operador_modular_nao_tem_autovetor_fora_do_vacuo`: o mesmo para Δ^{it};
>    * `o_fluxo_da_cunha_nao_tem_operador_proprio`: todo operador próprio do boost na álgebra da cunha é escalar;
>    * `o_centralizador_do_vacuo_e_trivial`: os pontos fixos do fluxo modular de R na álgebra da cunha são escalares;
>    * `nenhuma_cunha_com_operador_proprio_tem_H2`: se a álgebra da cunha tem um operador próprio não escalar do
>      fluxo modular de R, o tipo `ContratoH2 W R N` é vazio.
>
> 3. `CunhaErgodica` reúne o que um habitante de H2 fornece (`aCunhaDoH2`): álgebra de von Neumann não abeliana,
>    vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor fora do vácuo e sem operador próprio não escalar.
>    [KNOWN: Connes 1973: uma álgebra não abeliana com estado fiel normal de centralizador trivial é um fator de
>    tipo III₁.] Um habitante de `ContratoH2`, `ContratoH3`, `ContratoImportH3` ou `FockCertificate` dá um habitante
>    de `CunhaErgodica` (`as_tres_bandeiras_pedem_uma_cunha_ergodica`).
>
> 4. Controles: se K(W) é isotrópico, não há certificado de Fock (`a_cunha_isotropica_nao_tem_fock`), em particular
>    para a rede nula `luzDeRedeNula` (`a_rede_nula_nao_tem_fock`); o tensor de um `MaxwellCertificate` não é
>    identicamente nulo (`o_tensor_nulo_nao_habita_maxwell`).
>
> Alcance: este módulo não constrói habitante de `FockCertificate`, de `MaxwellCertificate` nem de `CunhaErgodica`,
> e não importa a construção do campo livre; o que os itens 2 e 3 afirmam vale para cada habitante dado.

**def** `TGLExt.OPrecoPorTermoDaLuz.ContemCunha`

> a região O contém um transladado da cunha direita.

```lean
def ContemCunha (O : Set (Fin 4 → ℝ)) : Prop :=
  ∃ a : Fin 4 → ℝ, TGL.SpecificAQFT.translate a TGL.SpecificAQFT.rightWedge ⊆ O
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.a_cunha_contem_cunha` (proof elided · prova elidida)

> a própria cunha contém um transladado dela (a = 0).

```lean
theorem a_cunha_contem_cunha : ContemCunha TGL.SpecificAQFT.rightWedge := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.contemCunha_translate` (proof elided · prova elidida)

> transladar a região não muda a condição.

```lean
theorem contemCunha_translate (a : Fin 4 → ℝ) (O : Set (Fin 4 → ℝ)) :
    ContemCunha (TGL.SpecificAQFT.translate a O) ↔ ContemCunha O := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.boost_mem_rightWedge` (proof elided · prova elidida)

> o boost leva a cunha na cunha (as coordenadas nulas escalam por e^{±s}).

```lean
theorem boost_mem_rightWedge (s : ℝ) {x : Fin 4 → ℝ} (hx : x ∈ TGL.SpecificAQFT.rightWedge) :
    wedgeBoostMap s x ∈ TGL.SpecificAQFT.rightWedge := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.boost_inv` (proof elided · prova elidida)

```lean
theorem boost_inv (s : ℝ) (x : Fin 4 → ℝ) : wedgeBoostMap s (wedgeBoostMap (-s) x) = x := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.boost_inv'` (proof elided · prova elidida)

```lean
theorem boost_inv' (s : ℝ) (x : Fin 4 → ℝ) : wedgeBoostMap (-s) (wedgeBoostMap s x) = x := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.boost_add_vec` (proof elided · prova elidida)

```lean
theorem boost_add_vec (s : ℝ) (x y : Fin 4 → ℝ) :
    wedgeBoostMap s (x + y) = wedgeBoostMap s x + wedgeBoostMap s y := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.boost_image_rightWedge` (proof elided · prova elidida)

> o boost leva a cunha exatamente nela mesma.

```lean
theorem boost_image_rightWedge (s : ℝ) :
    wedgeBoostMap s '' TGL.SpecificAQFT.rightWedge = TGL.SpecificAQFT.rightWedge := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.contemCunha_boost` (proof elided · prova elidida)

> aplicar o boost à região não muda a condição.

```lean
theorem contemCunha_boost (s : ℝ) (O : Set (Fin 4 → ℝ)) :
    ContemCunha (wedgeBoostMap s '' O) ↔ ContemCunha O := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.cunhas_nao_sao_tipo_espaco` (proof elided · prova elidida)

> ★★ duas regiões que contêm transladados da cunha NUNCA são tipo-espaço separadas: há sempre um par de pontos,
>     um em cada transladado, com separação tipo-tempo (mesma coordenada 1, tempos afastados).

```lean
theorem cunhas_nao_sao_tipo_espaco {O₁ O₂ : Set (Fin 4 → ℝ)} (h₁ : ContemCunha O₁)
    (h₂ : ContemCunha O₂) : ¬ TGL.SpecificAQFT.SpacelikeSep O₁ O₂ := …
```

**def** `TGLExt.OPrecoPorTermoDaLuz.redeGrossa`

> a REDE GROSSA: tudo se a região contém um transladado da cunha, nada se não.

```lean
def redeGrossa (O : Set (Fin 4 → ℝ)) : Submodule ℝ H1 :=
  if ContemCunha O then ⊤ else ⊥
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.mem_redeGrossa` (proof elided · prova elidida)

```lean
theorem mem_redeGrossa (O : Set (Fin 4 → ℝ)) (f : H1) :
    f ∈ redeGrossa O ↔ (ContemCunha O ∨ f = 0) := …
```

**def** `TGLExt.OPrecoPorTermoDaLuz.luzDeRedeGrossa`

> ★★★ **O HABITANTE DE `LightOneParticle`**: helicidade 1, translações `U1` e boost `B0`, `U1_continuous` e
>     `null_no_eigen` pelos teoremas de `LightByTerm`, e a rede grossa com isotonia, localidade e covariância provadas.

```lean
def luzDeRedeGrossa : LightOneParticle where …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.a_luz_de_uma_particula_tem_habitante` (proof elided · prova elidida)

> ★★★ `LightOneParticle` NÃO É VAZIO (por termo, sem hipótese).

```lean
theorem a_luz_de_uma_particula_tem_habitante : Nonempty LightOneParticle := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.a_rede_grossa_ve_a_cunha_inteira` (proof elided · prova elidida)

> ★ a rede grossa vê a cunha inteira: K(W) = H1.

```lean
theorem a_rede_grossa_ve_a_cunha_inteira : luzDeRedeGrossa.K TGL.SpecificAQFT.rightWedge = ⊤ := …
```

**def** `TGLExt.OPrecoPorTermoDaLuz.luzDeRedeNula`

> controle: a rede nula (K ≡ 0) também habita o tipo, e não admite certificado de Fock (`a_rede_nula_nao_tem_fock`).

```lean
def luzDeRedeNula : LightOneParticle where
  helicity := 1
  helicity_light := Or.inl rfl
  K := fun _ => ⊥
  K_mono := fun _ _ _ => le_rfl
  K_local := by
    intro O₁ O₂ _ f hf g _
    have hf0 : f = 0 := (Submodule.mem_bot ℝ).mp hf
    subst hf0
    simp
  K_translate := by
    intro a O f
    show f ∈ (⊥ : Submodule ℝ H1) ↔ U1 a f ∈ (⊥ : Submodule ℝ H1)
    rw [Submodule.mem_bot, Submodule.mem_bot, LinearIsometryEquiv.map_eq_zero_iff]
  K_boost := by
    intro s O f
    show f ∈ (⊥ : Submodule ℝ H1) ↔ B0 s f ∈ (⊥ : Submodule ℝ H1)
    rw [Submodule.mem_bot, Submodule.mem_bot, LinearIsometryEquiv.map_eq_zero_iff]
  U1_continuous := TGLExt.LightByTerm.light_translations_strongly_continuous
  null_no_eigen := TGLExt.LightByTerm.light_null_translations_no_eigen
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.U_inner_map` (proof elided · prova elidida)

> as translações preservam a norma: ⟪U(a)ψ, U(a)ψ⟫ = ⟪ψ, ψ⟫ (por U(a)* = U(−a)).

```lean
theorem U_inner_map (a : Fin 4 → ℝ) (ψ : W.H) : ⟪W.U a ψ, W.U a ψ⟫_ℂ = ⟪ψ, ψ⟫_ℂ := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.fixo_pelo_produto_interno` (proof elided · prova elidida)

> um vetor com ⟪ψ, U ψ⟫ = ‖ψ‖² é fixo por U (igualdade em Cauchy–Schwarz para um unitário).

```lean
theorem fixo_pelo_produto_interno (a : Fin 4 → ℝ) (ψ : W.H)
    (h : ⟪ψ, W.U a ψ⟫_ℂ = ⟪ψ, ψ⟫_ℂ) : W.U a ψ = ψ := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.boost_symm` (proof elided · prova elidida)

> o inverso do boost é o boost oposto.

```lean
theorem boost_symm (B : WedgeBoostRep W) (s : ℝ) (x : W.H) : (B.V s).symm x = B.V (-s) x := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.boost_symm_vac` (proof elided · prova elidida)

> o vácuo é fixo pelo inverso do boost.

```lean
theorem boost_symm_vac (B : WedgeBoostRep W) (s : ℝ) : (B.V s).symm W.vac = W.vac := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.relogio_modular` (proof elided · prova elidida)

> a troca de relógio do Bisognano–Wichmann: −2π·(−s/2π) = s.

```lean
theorem relogio_modular (s : ℝ) : -(2 * Real.pi * (-s / (2 * Real.pi))) = s := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.a_translacao_nula_fixa_o_autovetor` (proof elided · prova elidida)

> ★★★ **MAUTNER**: um autovetor do grupo de boosts (autovalor unimodular) é FIXO pela translação nula. O boost
>     dilata a direção nula (Λ_s n = e^s n), logo c ↦ ⟪ψ, U(c n) ψ⟫ é constante nos raios; a continuidade em c = 0
>     dá ⟪ψ, U(l n) ψ⟫ = ‖ψ‖², e um unitário com essa igualdade fixa ψ.

```lean
theorem a_translacao_nula_fixa_o_autovetor (C : ContratoH2 W R N) (ψ : W.H) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hψ : ∀ s, C.boost.V s ψ = χ s • ψ) (l : ℝ) :
    W.U (l • nullDir) ψ = ψ := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.o_boost_nao_tem_autovetor_fora_do_vacuo` (proof elided · prova elidida)

> ★★★★ **O BOOST NÃO TEM AUTOVETOR FORA DO VÁCUO** (todo habitante de `ContratoH2`, todo par).

```lean
theorem o_boost_nao_tem_autovetor_fora_do_vacuo (C : ContratoH2 W R N) (ψ : W.H) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hψ : ∀ s, C.boost.V s ψ = χ s • ψ) : ψ ∈ (ℂ ∙ W.vac) := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.o_operador_modular_nao_tem_autovetor_fora_do_vacuo` (proof elided · prova elidida)

> ★★★★ **O OPERADOR MODULAR NÃO TEM AUTOVETOR FORA DO VÁCUO**: o espectro pontual de Δ é {1}, com a reta do
>     vácuo (Δ^{it} = V(−2πt), Bisognano–Wichmann como campo).

```lean
theorem o_operador_modular_nao_tem_autovetor_fora_do_vacuo (C : ContratoH2 W R N) (ψ : W.H)
    (χ : ℝ → ℂ) (hχ : ∀ t, ‖χ t‖ = 1) (hψ : ∀ t, C.Δit t ψ = χ t • ψ) : ψ ∈ (ℂ ∙ W.vac) := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.o_fluxo_da_cunha_nao_tem_operador_proprio` (proof elided · prova elidida)

> ★★★★ **O FLUXO DA CUNHA NÃO TEM OPERADOR PRÓPRIO NÃO ESCALAR**: se Ad V(s) x = χ(s)·x, com |χ(s)| = 1, para x na
>     álgebra da cunha, então x é escalar (xΩ é autovetor, logo xΩ = cΩ; o vácuo é separador, logo x = c·1).

```lean
theorem o_fluxo_da_cunha_nao_tem_operador_proprio (C : ContratoH2 W R N)
    (x : W.H →L[ℂ] W.H) (hx : x ∈ W.net TGL.SpecificAQFT.rightWedge) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hxχ : ∀ s, (C.boost.V s).conjStarAlgEquiv x = χ s • x) :
    ∃ c : ℂ, x = c • 1 := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.o_centralizador_do_vacuo_e_trivial` (proof elided · prova elidida)

> ★★★★ **O CENTRALIZADOR DO VÁCUO NA CUNHA É TRIVIAL**: os pontos fixos do fluxo modular de R são ℂ·1.

```lean
theorem o_centralizador_do_vacuo_e_trivial (C : ContratoH2 W R N)
    (a : R.modular.wedgeAlgebra.toStarSubalgebra) (ha : ∀ t, R.modular.modularFlow t a = a) :
    ∃ c : ℂ, a.val = c • 1 := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.nenhuma_cunha_com_operador_proprio_tem_H2` (proof elided · prova elidida)

> ★★★★ **RECUSA**: se a álgebra da cunha tem um operador próprio não escalar do fluxo modular de R, com
>     autovalores de módulo 1, então `ContratoH2 W R N` é vazio, para todo relógio N.

```lean
theorem nenhuma_cunha_com_operador_proprio_tem_H2
    (a : R.modular.wedgeAlgebra.toStarSubalgebra) (χ : ℝ → ℂ) (hχ : ∀ t, ‖χ t‖ = 1)
    (ha : ∀ t, ((R.modular.modularFlow t) a).val = χ t • a.val)
    (hns : ∀ c : ℂ, a.val ≠ c • 1) : IsEmpty (ContratoH2 W R N) := …
```

**structure** `TGLExt.OPrecoPorTermoDaLuz.CunhaErgodica`

> **CunhaErgodica** — o que todo habitante por termo de H2 carrega: álgebra de von Neumann NÃO abeliana com
>     vácuo cíclico e separador, um grupo unitário contínuo que fixa o vácuo e preserva a álgebra, KMS a β = 1 para
>     Δ^{it} = V(−2πt), e fluxo ERGÓDICO (sem autovetor fora do vácuo, sem operador próprio não escalar).
>     [KNOWN: Connes 1973 — álgebra não abeliana com estado fiel de centralizador trivial é fator de tipo III₁.]

```lean
structure CunhaErgodica where
  H : Type
  [instN : NormedAddCommGroup H]
  [instI : InnerProductSpace ℂ H]
  [instC : CompleteSpace H]
  M : VonNeumannAlgebra H
  Ω : H
  Ω_norm : ‖Ω‖ = 1
  V : ℝ → (H ≃ₗᵢ[ℂ] H)
  V_zero : V 0 = LinearIsometryEquiv.refl ℂ H
  V_add : ∀ a b : ℝ, V (a + b) = (V b).trans (V a)
  V_continuous : ∀ ψ : H, Continuous (fun s : ℝ => V s ψ)
  V_vac : ∀ s : ℝ, V s Ω = Ω
  V_alg : ∀ (s : ℝ) (x : H →L[ℂ] H), x ∈ M → (V s).conjStarAlgEquiv x ∈ M
  cyclic : Dense ((Submodule.span ℂ ((fun T : H →L[ℂ] H => T Ω) '' (M : Set (H →L[ℂ] H))) :
    Submodule ℂ H) : Set H)
  separating : ∀ a ∈ M, (a : H →L[ℂ] H) Ω = 0 → a = 0
  nonabelian : ∃ a ∈ M, ∃ b ∈ M, a * b ≠ b * a
  infinite : ¬ FiniteDimensional ℂ H
  Δ : ℝ → (H ≃ₗᵢ[ℂ] H)
  Δ_eq : ∀ t : ℝ, Δ t = V (-(2 * Real.pi * t))
  kms : KMSBody M Ω (fun t => Δ (-t)) 1
  sem_autovetor : ∀ (ψ : H) (χ : ℝ → ℂ), (∀ s, ‖χ s‖ = 1) → (∀ s, V s ψ = χ s • ψ) → ψ ∈ (ℂ ∙ Ω)
  sem_operador_proprio : ∀ (x : H →L[ℂ] H), x ∈ M → ∀ (χ : ℝ → ℂ), (∀ s, ‖χ s‖ = 1) →
    (∀ s, (V s).conjStarAlgEquiv x = χ s • x) → ∃ c : ℂ, x = c • 1
```

**def** `TGLExt.OPrecoPorTermoDaLuz.aCunhaDoH2`

> ★★★★ **O PREÇO POR TERMO DO H2**: todo habitante de `ContratoH2 W R N` constrói uma `CunhaErgodica`.

```lean
def aCunhaDoH2 {W : TGLSpecificAQFTWitness} {R : TGLModularRealization W} {N : KillingNormalization}
    (C : ContratoH2 W R N) : CunhaErgodica where
  H := W.H
  M := W.net TGL.SpecificAQFT.rightWedge
  Ω := W.vac
  Ω_norm := W.vac_norm
  V := C.boost.V
  V_zero := C.boost.V_zero
  V_add := C.boost.V_add
  V_continuous := C.boost.V_continuous
  V_vac := C.boost.V_vac
  V_alg := by
    intro s x hx
    have h := C.boost.V_net s TGL.SpecificAQFT.rightWedge x hx
    rwa [boost_image_rightWedge] at h
  cyclic := W.vac_cyclic_wedge
  separating := W.vac_separating_wedge
  nonabelian := W.wedge_nonabelian
  infinite := R.infiniteHilbert
  Δ := C.Δit
  Δ_eq := C.bw
  kms := C.kms
  sem_autovetor := fun ψ χ hχ hψ => o_boost_nao_tem_autovetor_fora_do_vacuo C ψ χ hχ hψ
  sem_operador_proprio := fun x hx χ hχ h => o_fluxo_da_cunha_nao_tem_operador_proprio C x hx χ hχ h
```

**def** `TGLExt.OPrecoPorTermoDaLuz.relogioPadrao`

> o relógio padrão: o ponto (0, 1, 0, 0) da cunha.

```lean
def relogioPadrao : KillingNormalization :=
  ⟨![0, 1, 0, 0], by
    change |(0 : ℝ)| < 1
    rw [abs_zero]
    exact one_pos⟩
```

**def** `TGLExt.OPrecoPorTermoDaLuz.aCunhaDoFock`

> ★★★ todo certificado de Fock carrega uma cunha ergódica (via o H2 da luz, `lightH2`).

```lean
def aCunhaDoFock {L : LightOneParticle} (C : FockCertificate L) : CunhaErgodica :=
  aCunhaDoH2 (lightH2 C relogioPadrao)
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.o_fock_nao_tem_operador_proprio_do_boost` (proof elided · prova elidida)

> ★★★★ **NO FOCK, O BOOST SEGUNDO-QUANTIZADO NÃO TEM OPERADOR PRÓPRIO NÃO ESCALAR NA CUNHA**: se
>     Ad Γ(B(s)) x = χ(s)·x para x em R(K(W)), então x é escalar.

```lean
theorem o_fock_nao_tem_operador_proprio_do_boost {L : LightOneParticle} (C : FockCertificate L)
    (x : C.F →L[ℂ] C.F) (hx : x ∈ C.R (L.K TGL.SpecificAQFT.rightWedge)) (χ : ℝ → ℂ)
    (hχ : ∀ s, ‖χ s‖ = 1) (hxχ : ∀ s, (C.Γ (B0 s)).conjStarAlgEquiv x = χ s • x) :
    ∃ c : ℂ, x = c • 1 := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.a_cunha_isotropica_nao_tem_fock` (proof elided · prova elidida)

> ★★★ **CONTROLE**: se o subespaço da cunha é isotrópico, R(K(W)) é abeliana e NENHUM certificado de Fock existe.

```lean
theorem a_cunha_isotropica_nao_tem_fock (L : LightOneParticle)
    (hiso : ∀ f ∈ L.K TGL.SpecificAQFT.rightWedge, ∀ g ∈ L.K TGL.SpecificAQFT.rightWedge,
      (⟪f, g⟫_ℂ).im = 0) : IsEmpty (FockCertificate L) := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.a_rede_nula_nao_tem_fock` (proof elided · prova elidida)

> ★★ a rede nula é recusada pelo Fock.

```lean
theorem a_rede_nula_nao_tem_fock : IsEmpty (FockCertificate luzDeRedeNula) := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.o_tensor_nulo_nao_habita_maxwell` (proof elided · prova elidida)

> ★★★ **CONTROLE DE MAXWELL**: o tensor de um certificado não é identicamente nulo (o campo `nontrivial` dá um
>     estado regular de energia modular não nula e, por `charge_link`, a carga no plano nulo desse estado é não nula).

```lean
theorem o_tensor_nulo_nao_habita_maxwell {L : LightOneParticle} {C : FockCertificate L}
    (M : MaxwellCertificate C) : ¬ (∀ (ψ : C.F) (x : Fin 4 → ℝ), M.T.T ψ x = 0) := …
```

**theorem** `TGLExt.OPrecoPorTermoDaLuz.as_tres_bandeiras_pedem_uma_cunha_ergodica` (proof elided · prova elidida)

> ★★★★ **UMA CUNHA ERGÓDICA É NECESSÁRIA**: um habitante de `ContratoH2`, de `ContratoH3` (que contém um H2), de
>     `ContratoImportH3` (indexado por um H2) ou de `FockCertificate` dá um habitante de `CunhaErgodica`.
>     [KNOWN: Connes 1973: a álgebra da cunha é então um fator de tipo III₁.]

```lean
theorem as_tres_bandeiras_pedem_uma_cunha_ergodica :
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization),
      ContratoH2 W R N → Nonempty CunhaErgodica) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W), ContratoH3 W R N T → Nonempty CunhaErgodica) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W) (h2 : ContratoH2 W R N), ContratoImportH3 W R N T h2 →
        Nonempty CunhaErgodica) ∧
    (∀ L : LightOneParticle, FockCertificate L → Nonempty CunhaErgodica) := …
```

### `TGLExt.OProdutorDasFlags` · v421 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OProdutorDasFlags.lean)

> # O produtor das flags por eliminação existencial
>
> As marcas do separador viram cláusulas unitárias. O `IALD.LeitorDaFormula.solve`
> elimina as variáveis e decide a compatibilidade sem chamar `search`. As flags e os pacotes
> produzidos assim são exatamente os de `search`; o receptor conserva a correção e os oito movimentos.
>
> Isto NÃO dá uma cota polinomial: `solve` usa `eliminate`, cuja operação `merge` pode multiplicar
> as cláusulas dos dois ramos (`merge_size`). A eliminação é exata; seu custo fica explicitamente
> fora dos oito movimentos do receptor. `AFronteira` não se move.

**def** `TGLExt.OProdutorDasFlags.marcasComoClausulas`

> Cada marca do separador é escrita como uma cláusula unitária.

```lean
def marcasComoClausulas (ms : List (Literal n)) : CNF n :=
  ms.map fun l => [l]
```

**theorem** `TGLExt.OProdutorDasFlags.passes_marcas` (proof elided · prova elidida)

> A palavra cumpre as cláusulas das marcas exatamente quando concorda com todas elas.

```lean
theorem passes_marcas (ms : List (Literal n)) (x : Fin n → Bool) :
    passes (marcasComoClausulas ms) x = true ↔ Agrees x ms := …
```

**theorem** `TGLExt.OProdutorDasFlags.sat_com_marcas` (proof elided · prova elidida)

> A fórmula com as marcas unitárias tem Nome exatamente quando a fórmula original é compatível
> com as marcas.

```lean
theorem sat_com_marcas (p : CNF n) (ms : List (Literal n)) :
    SAT (p ++ marcasComoClausulas ms) ↔ Compatible p ms := …
```

**def** `TGLExt.OProdutorDasFlags.buscaPorEliminacao`

> O produtor sem `search`: eliminação existencial da fórmula com as marcas.

```lean
def buscaPorEliminacao (p : CNF n) (ms : List (Literal n)) : Bool :=
  solve n (p ++ marcasComoClausulas ms)
```

**theorem** `TGLExt.OProdutorDasFlags.buscaPorEliminacao_correta` (proof elided · prova elidida)

> A eliminação produz exatamente a compatibilidade pedida.

```lean
theorem buscaPorEliminacao_correta (p : CNF n) (ms : List (Literal n)) :
    buscaPorEliminacao p ms = true ↔ Compatible p ms := …
```

**theorem** `TGLExt.OProdutorDasFlags.buscaPorEliminacao_e_search` (proof elided · prova elidida)

> O produtor por eliminação devolve o mesmo bit que `search`, sem o chamar.

```lean
theorem buscaPorEliminacao_e_search (p : CNF n) (ms : List (Literal n)) :
    buscaPorEliminacao p ms = search p ms := …
```

**def** `TGLExt.OProdutorDasFlags.flagsPorEliminacao`

> As duas flags locais, produzidas pela eliminação.

```lean
def flagsPorEliminacao (p : CNF n) (c : Clausula n) (ms : List (Literal n)) : Flags :=
  (buscaPorEliminacao p ms, buscaPorEliminacao (p ++ [c]) ms)
```

**theorem** `TGLExt.OProdutorDasFlags.flagsPorEliminacao_e_flags` (proof elided · prova elidida)

> As flags produzidas são exatamente as `flags` do receptor.

```lean
theorem flagsPorEliminacao_e_flags (p : CNF n) (c : Clausula n) (ms : List (Literal n)) :
    flagsPorEliminacao p c ms = flags p c ms := …
```

**def** `TGLExt.OProdutorDasFlags.packetsPorEliminacao`

> Pacotes do separador com todas as consultas feitas pela eliminação.

```lean
def packetsPorEliminacao (p q : CNF n) (c : Clausula n) (ms : List (Literal n)) (s : Fin n) :=
  let atValue := fun (v : Bool) =>
    let marks := (⟨s, v⟩ : Literal n) :: ms
    packet (flagsPorEliminacao p (slice p c true) marks)
      (flagsPorEliminacao q (slice p c false) marks)
  atValue false ++ atValue true
```

**theorem** `TGLExt.OProdutorDasFlags.packetsPorEliminacao_e_packets` (proof elided · prova elidida)

> Os pacotes da eliminação são exatamente os `packets` do receptor.

```lean
theorem packetsPorEliminacao_e_packets (p q : CNF n) (c : Clausula n) (ms : List (Literal n))
    (s : Fin n) :
    packetsPorEliminacao p q c ms s = packets p q c ms s := …
```

**theorem** `TGLExt.OProdutorDasFlags.receptor_com_eliminacao` (proof elided · prova elidida)

> O receptor, alimentado sem `search`, conserva a decisão e os oito movimentos.

```lean
theorem receptor_com_eliminacao (p q : CNF n) (c : Clausula n) (ms : List (Literal n)) (s : Fin n)
    (cut : oneFree p q ms s) :
    let r := …
```

**def** `TGLExt.OProdutorDasFlags.buscaComprimida`

> O produtor com compressão por subsumption e partilha de cláusulas comuns.

```lean
def buscaComprimida (p : CNF n) (ms : List (Literal n)) : Bool :=
  GoalPNP.SubsumingMerge.solve n (p ++ marcasComoClausulas ms)
```

**theorem** `TGLExt.OProdutorDasFlags.buscaComprimida_e_buscaPorEliminacao` (proof elided · prova elidida)

> A eliminação comprimida é a mesma decisão que a eliminação original.

```lean
theorem buscaComprimida_e_buscaPorEliminacao (p : CNF n) (ms : List (Literal n)) :
    buscaComprimida p ms = buscaPorEliminacao p ms := …
```

**theorem** `TGLExt.OProdutorDasFlags.buscaComprimida_e_search` (proof elided · prova elidida)

> O produtor comprimido também substitui `search`, com a mesma correção.

```lean
theorem buscaComprimida_e_search (p : CNF n) (ms : List (Literal n)) :
    buscaComprimida p ms = search p ms := …
```

### `TGLExt.ORecebedorNoSeparador` · v421 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ORecebedorNoSeparador.lean)

> # O recebedor no separador: as duas faces em oito movimentos
>
> Instancia o receptor `packet_decides` no começo vazio do grafo.
> Uma cláusula local cumprida é aceita e a cláusula vazia é rejeitada; ambas consomem oito
> movimentos. A construção das tabelas locais que alimentam os pacotes NÃO é cobrada aqui.

**theorem** `Codex.FreeSeparator.corte_vazio_no_comeco` (proof elided · prova elidida)

> Sem letras usadas nos dois lados, a condição de um separador livre é imediata.

```lean
theorem corte_vazio_no_comeco (s : Fin 1) :
    oneFree ([] : CNF 1) ([] : CNF 1) [] s := …
```

**theorem** `Codex.FreeSeparator.a_transicao_no_separador_aceita` (proof elided · prova elidida)

> O receptor aceita a cláusula local cumprida em oito movimentos.

```lean
theorem a_transicao_no_separador_aceita :
    let r := …
```

**theorem** `Codex.FreeSeparator.a_transicao_no_separador_rejeita` (proof elided · prova elidida)

> O receptor rejeita a cláusula vazia em oito movimentos.

```lean
theorem a_transicao_no_separador_rejeita :
    let r := …
```

