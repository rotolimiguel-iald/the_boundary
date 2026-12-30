<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 211 of 224 · parte 211 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_210.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_212.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OEspelhoEAFronteira` · v421 · 85 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEspelhoEAFronteira.lean)

> # O espelho é a fronteira; a função dela é empurrar de volta: o eco
>
> Leitura [ONTO]: **o espelho é a fronteira, e a função dela é empurrar de volta: o eco.**
>
> ## As definições
>
> * `EEspelho R`: o espelho é o empurrão que, dado duas vezes, devolve (`R (R x) = x`).
> * `EstaNaFronteira R x`: a fronteira do espelho é o que ele não move (`R x = x`).
> * `eco R x := R x`: o eco é o que o espelho devolve.
> * `projecaoNaFronteira R x := ½ (x + R x)`: a média da ida e da volta.
> * `parteQueAtravessa R x := ½ (x − R x)`: a meia diferença entre a ida e a volta.
> * `onda R s x := (1 − s) x + s R x`: a cada passo a fronteira empurra de volta a fração `s`.
>
> ## O que fica provado
>
> **1. O eco empurra de volta.** Toda ida se decompõe em parte da fronteira mais parte que atravessa
> (`a_ida_se_decompoe`), e o eco guarda a primeira e inverte a segunda (★ `o_eco_empurra_de_volta`,
> `o_espelho_guarda_a_fronteira`, `o_espelho_inverte_o_que_atravessa`). O eco do eco é a ida
> (`o_eco_do_eco_e_a_ida`). Estar na fronteira é não ter parte que atravessa
> (`na_fronteira_sse_nada_atravessa`). A ida e a volta têm a mesma projeção na fronteira
> (★ `a_ida_e_a_volta_tem_a_mesma_fronteira`): a fronteira não distingue o sinal do seu eco.
>
> **2. O espelho e a projeção na fronteira se determinam.** Todo espelho é `2·(projeção na fronteira) − 1`
> (★ `todo_espelho_e_o_da_sua_fronteira`) e toda projeção é a projeção na fronteira de um espelho
> (★ `toda_projecao_e_fronteira_de_um_espelho`). Em Hilbert basta a fronteira: dois espelhos
> autoadjuntos com a mesma fronteira são o mesmo (★★★ `em_hilbert_o_espelho_e_a_fronteira`); o eco não
> perde peso, e a fronteira é ortogonal ao que atravessa (`o_eco_nao_perde_peso`,
> `a_fronteira_e_ortogonal_ao_que_atravessa`, `o_peso_se_divide`, `o_encontro_da_ida_com_a_volta`).
>
> **3. A onda e o fim dela.** A onda se escreve pelo eco (★ `a_onda_pelo_eco`); repetida, é a
> fronteira mais `(1 − 2s)ᵏ` do que atravessa (★★ `a_onda_iterada`); com empurrão não nulo, só fixa a fronteira
> (`a_onda_fixa_so_a_fronteira`); com meio empurrão chega num passo e com outro empurrão um passo só não
> basta (`com_meio_empurrao_a_onda_chega`, `fora_do_meio_um_passo_nao_basta`); quando `‖1 − 2s‖ < 1`, o
> fim da onda é a projeção na fronteira (★★ `o_fim_da_onda_e_a_fronteira`). O eco puro é o ricochete:
> fora da fronteira ele não assenta (★★ `o_ricochete_nao_assenta`), e a média de um número par e não
> nulo de ricochetes é a projeção na fronteira (★★ `a_media_dos_ricochetes_e_a_fronteira`).
>
> **4. No kernel.** Para `P` idempotente, conjugar pelo reflexo do par é um espelho dos estados (`o_reflexo_conjugado_e_espelho`);
> a leitura `leituraDe P` é a projeção na fronteira dele (★★ `a_leitura_e_a_projecao_na_fronteira`); a
> fronteira dele é o que comuta com o par (★★ `a_fronteira_do_par_e_o_que_comuta`); com `P` também autoadjunto e `0 ≤ betatgl`, o passo do gerador com
> o salto do par, `saltoDe P 0 (Real.sqrt (2 * betatgl))`, é a onda com empurrão `betatgl/2` (★★★ `o_passo_do_kernel_e_a_onda`); repetido, ele é …

**def** `TGLExt.OEspelhoEAFronteira.EEspelho`

> [DEF] O espelho: o empurrão que, dado duas vezes, devolve.

```lean
def EEspelho (R : V →ₗ[K] V) : Prop := ∀ x, R (R x) = x
```

**def** `TGLExt.OEspelhoEAFronteira.EstaNaFronteira`

> [DEF] A fronteira do espelho: o que ele não move.

```lean
def EstaNaFronteira (R : V →ₗ[K] V) (x : V) : Prop := R x = x
```

**def** `TGLExt.OEspelhoEAFronteira.eco`

> [DEF] O eco: o que o espelho devolve.

```lean
def eco (R : V →ₗ[K] V) (x : V) : V := R x
```

**def** `TGLExt.OEspelhoEAFronteira.projecaoNaFronteira`

> [DEF] A projeção na fronteira: a média da ida e da volta.

```lean
def projecaoNaFronteira (R : V →ₗ[K] V) (x : V) : V := (2⁻¹ : K) • (x + R x)
```

**def** `TGLExt.OEspelhoEAFronteira.parteQueAtravessa`

> [DEF] A parte que atravessa: a meia diferença entre a ida e a volta.

```lean
def parteQueAtravessa (R : V →ₗ[K] V) (x : V) : V := (2⁻¹ : K) • (x - R x)
```

**def** `TGLExt.OEspelhoEAFronteira.onda`

> [DEF] A onda da fronteira: a cada passo o espelho empurra de volta a fração `s`.

```lean
def onda (R : V →ₗ[K] V) (s : K) (x : V) : V := (1 - s) • x + s • R x
```

**def** `TGLExt.OEspelhoEAFronteira.espelhoDe`

> [DEF] O espelho de uma projeção: `+1` na imagem dela, `−1` no núcleo.

```lean
def espelhoDe (E : V →ₗ[K] V) : V →ₗ[K] V := (2 : K) • E - LinearMap.id
```

**theorem** `TGLExt.OEspelhoEAFronteira.espelhoDe_apply` (proof elided · prova elidida)

```lean
theorem espelhoDe_apply (E : V →ₗ[K] V) (x : V) : espelhoDe E x = (2 : K) • E x - x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.meio_de_dois` (proof elided · prova elidida)

> Metade de dois é um.

```lean
private theorem meio_de_dois (y : V) : (2 : K) • ((2⁻¹ : K) • y) = y := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_ida_se_decompoe` (proof elided · prova elidida)

> A ida se decompõe: a parte da fronteira mais a que atravessa.

```lean
theorem a_ida_se_decompoe (x : V) :
    x = projecaoNaFronteira R x + parteQueAtravessa R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_eco_empurra_de_volta` (proof elided · prova elidida)

> ★ O eco empurra de volta: guarda a parte da fronteira e inverte a que atravessa.

```lean
theorem o_eco_empurra_de_volta (x : V) :
    eco R x = projecaoNaFronteira R x - parteQueAtravessa R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.atravessa_e_o_resto` (proof elided · prova elidida)

> O que atravessa é o resto da projeção.

```lean
theorem atravessa_e_o_resto (x : V) :
    parteQueAtravessa R x = x - projecaoNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_eco_do_eco_e_a_ida` (proof elided · prova elidida)

> ★ O eco do eco é a ida.

```lean
theorem o_eco_do_eco_e_a_ida (h : EEspelho R) (x : V) : eco R (eco R x) = x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_guarda_a_fronteira` (proof elided · prova elidida)

> O espelho guarda a parte da fronteira.

```lean
theorem o_espelho_guarda_a_fronteira (h : EEspelho R) (x : V) :
    R (projecaoNaFronteira R x) = projecaoNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_inverte_o_que_atravessa` (proof elided · prova elidida)

> O espelho inverte a parte que atravessa.

```lean
theorem o_espelho_inverte_o_que_atravessa (h : EEspelho R) (x : V) :
    R (parteQueAtravessa R x) = - parteQueAtravessa R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.na_fronteira_sse_a_projecao_fixa` (proof elided · prova elidida)

> Estar na fronteira é a projeção não mudar nada.

```lean
theorem na_fronteira_sse_a_projecao_fixa (x : V) :
    EstaNaFronteira R x ↔ projecaoNaFronteira R x = x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.na_fronteira_sse_nada_atravessa` (proof elided · prova elidida)

> ★ Estar na fronteira é não ter parte que atravessa.

```lean
theorem na_fronteira_sse_nada_atravessa (x : V) :
    EstaNaFronteira R x ↔ parteQueAtravessa R x = 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.so_atravessa_sse_o_eco_inverte` (proof elided · prova elidida)

> O que só atravessa é o que o eco inverte por inteiro.

```lean
theorem so_atravessa_sse_o_eco_inverte (x : V) :
    projecaoNaFronteira R x = 0 ↔ R x = -x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_projecao_e_idempotente` (proof elided · prova elidida)

> ★ A projeção na fronteira é idempotente: o que já está na fronteira não muda mais.

```lean
theorem a_projecao_e_idempotente (h : EEspelho R) (x : V) :
    projecaoNaFronteira R (projecaoNaFronteira R x) = projecaoNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_ida_e_a_volta_tem_a_mesma_fronteira` (proof elided · prova elidida)

> ★ A ida e a volta têm a mesma projeção na fronteira: a fronteira não distingue o sinal do
> seu eco.

```lean
theorem a_ida_e_a_volta_tem_a_mesma_fronteira (h : EEspelho R) (x : V) :
    projecaoNaFronteira R (eco R x) = projecaoNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_par_da_ida_e_da_volta` (proof elided · prova elidida)

> O par da ida e da volta: a média é a projeção na fronteira, a meia diferença é o que
> atravessa.

```lean
theorem o_par_da_ida_e_da_volta (x : V) :
    (2⁻¹ : K) • (x + eco R x) = projecaoNaFronteira R x ∧
      (2⁻¹ : K) • (x - eco R x) = parteQueAtravessa R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_fronteira_e_a_imagem_da_projecao` (proof elided · prova elidida)

> A fronteira é a imagem da projeção.

```lean
theorem a_fronteira_e_a_imagem_da_projecao (h : EEspelho R) (x : V) :
    EstaNaFronteira R x ↔ ∃ y, projecaoNaFronteira R y = x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.todo_espelho_e_o_da_sua_fronteira` (proof elided · prova elidida)

> ★★ Todo espelho é o espelho da sua fronteira: `R = 2·(projeção na fronteira) − 1`.

```lean
theorem todo_espelho_e_o_da_sua_fronteira (x : V) :
    R x = (2 : K) • projecaoNaFronteira R x - x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.toda_projecao_e_fronteira_de_um_espelho` (proof elided · prova elidida)

> ★★ Toda projeção é a projeção na fronteira de um espelho: o espelho dela devolve, e a sua
> projeção na fronteira é ela.

```lean
theorem toda_projecao_e_fronteira_de_um_espelho (E : V →ₗ[K] V) (hE : ∀ x, E (E x) = E x) :
    EEspelho (espelhoDe E) ∧ ∀ x, projecaoNaFronteira (espelhoDe E) x = E x := …
```

**def** `TGLExt.OEspelhoEAFronteira.Autoadjunto`

> [DEF] O espelho respeita o produto interno (é autoadjunto).

```lean
def Autoadjunto (R : H →ₗ[𝕜] H) : Prop := ∀ x y, ⟪R x, y⟫_𝕜 = ⟪x, R y⟫_𝕜
```

**theorem** `TGLExt.OEspelhoEAFronteira.em_hilbert_o_espelho_e_a_fronteira` (proof elided · prova elidida)

> ★★★ EM HILBERT O ESPELHO É A FRONTEIRA: dois espelhos autoadjuntos que fixam os mesmos
> vetores são o mesmo espelho.

```lean
theorem em_hilbert_o_espelho_e_a_fronteira (R₁ R₂ : H →ₗ[𝕜] H)
    (h₁ : EEspelho R₁) (h₂ : EEspelho R₂) (a₁ : Autoadjunto R₁) (a₂ : Autoadjunto R₂)
    (hf : ∀ x, EstaNaFronteira R₁ x ↔ EstaNaFronteira R₂ x) : R₁ = R₂ := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_eco_nao_perde_peso` (proof elided · prova elidida)

> ★ O eco não perde peso: o espelho autoadjunto guarda o produto interno de cada sinal consigo.

```lean
theorem o_eco_nao_perde_peso {R : H →ₗ[𝕜] H} (h : EEspelho R) (a : Autoadjunto R) (x : H) :
    ⟪eco R x, eco R x⟫_𝕜 = ⟪x, x⟫_𝕜 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_fronteira_e_ortogonal_ao_que_atravessa` (proof elided · prova elidida)

> ★ A fronteira é ortogonal ao que atravessa.

```lean
theorem a_fronteira_e_ortogonal_ao_que_atravessa {R : H →ₗ[𝕜] H} (h : EEspelho R)
    (a : Autoadjunto R) (x y : H) :
    ⟪projecaoNaFronteira R x, parteQueAtravessa R y⟫_𝕜 = 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_peso_se_divide` (proof elided · prova elidida)

> ★ O peso se divide: o da fronteira mais o do que atravessa.

```lean
theorem o_peso_se_divide {R : H →ₗ[𝕜] H} (h : EEspelho R) (a : Autoadjunto R) (x : H) :
    ⟪x, x⟫_𝕜 = ⟪projecaoNaFronteira R x, projecaoNaFronteira R x⟫_𝕜
      + ⟪parteQueAtravessa R x, parteQueAtravessa R x⟫_𝕜 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_encontro_da_ida_com_a_volta` (proof elided · prova elidida)

> ★ O encontro da ida com a volta é o peso da fronteira menos o do que atravessa.

```lean
theorem o_encontro_da_ida_com_a_volta {R : H →ₗ[𝕜] H} (h : EEspelho R) (a : Autoadjunto R)
    (x : H) :
    ⟪x, eco R x⟫_𝕜 = ⟪projecaoNaFronteira R x, projecaoNaFronteira R x⟫_𝕜
      - ⟪parteQueAtravessa R x, parteQueAtravessa R x⟫_𝕜 := …
```

**def** `TGLExt.OEspelhoEAFronteira.espelhoReto`

> [DEF] O espelho reto do plano: fixa a primeira reta e inverte a segunda.

```lean
def espelhoReto : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
```

**def** `TGLExt.OEspelhoEAFronteira.espelhoObliquo`

> [DEF] O espelho oblíquo: fixa a mesma reta e devolve pela diagonal.

```lean
def espelhoObliquo : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 0, -1]
```

**theorem** `TGLExt.OEspelhoEAFronteira.fixo_reto` (proof elided · prova elidida)

```lean
theorem fixo_reto (v : Fin 2 → ℝ) : espelhoReto *ᵥ v = v ↔ v 1 = 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.fixo_obliquo` (proof elided · prova elidida)

```lean
theorem fixo_obliquo (v : Fin 2 → ℝ) : espelhoObliquo *ᵥ v = v ↔ v 1 = 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.sem_hilbert_a_fronteira_nao_basta` (proof elided · prova elidida)

> ★★★ PAREDE: SEM HILBERT A FRONTEIRA NÃO BASTA. O espelho reto e o oblíquo devolvem, fixam
> exatamente os mesmos vetores e são distintos; o reto é autoadjunto, o oblíquo não.

```lean
theorem sem_hilbert_a_fronteira_nao_basta :
    espelhoReto * espelhoReto = 1 ∧ espelhoObliquo * espelhoObliquo = 1 ∧
      (∀ v : Fin 2 → ℝ, espelhoReto *ᵥ v = v ↔ espelhoObliquo *ᵥ v = v) ∧
      espelhoReto ≠ espelhoObliquo ∧ espelhoRetoᵀ = espelhoReto ∧
      espelhoObliquoᵀ ≠ espelhoObliquo := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_onda_pelo_eco` (proof elided · prova elidida)

> ★ A onda se escreve pelo eco: a fronteira inteira e `(1 − 2s)` do que atravessa.

```lean
theorem a_onda_pelo_eco (s : K) (x : V) :
    onda R s x = projecaoNaFronteira R x + (1 - 2 * s) • parteQueAtravessa R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.projecao_de_fronteira_mais` (proof elided · prova elidida)

```lean
private theorem projecao_de_fronteira_mais (h : EEspelho R) (x : V) (c : K) :
    projecaoNaFronteira R (projecaoNaFronteira R x + c • parteQueAtravessa R x)
      = projecaoNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.atravessa_de_fronteira_mais` (proof elided · prova elidida)

```lean
private theorem atravessa_de_fronteira_mais (h : EEspelho R) (x : V) (c : K) :
    parteQueAtravessa R (projecaoNaFronteira R x + c • parteQueAtravessa R x)
      = c • parteQueAtravessa R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_onda_iterada` (proof elided · prova elidida)

> ★★ A onda repetida: a fronteira inteira e `(1 − 2s)ᵏ` do que atravessa. A onda só dobra no
> sentido que o eco deu.

```lean
theorem a_onda_iterada (h : EEspelho R) (s : K) (k : ℕ) (x : V) :
    (onda R s)^[k] x = projecaoNaFronteira R x + (1 - 2 * s) ^ k • parteQueAtravessa R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_onda_fixa_so_a_fronteira` (proof elided · prova elidida)

> Com empurrão `s ≠ 0`, a onda só fixa a fronteira.

```lean
theorem a_onda_fixa_so_a_fronteira {s : K} (hs : s ≠ 0) (x : V) :
    onda R s x = x ↔ EstaNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.com_meio_empurrao_a_onda_chega` (proof elided · prova elidida)

> Com meio empurrão a onda chega à fronteira num passo.

```lean
theorem com_meio_empurrao_a_onda_chega (x : V) :
    onda R (2⁻¹ : K) x = projecaoNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.fora_do_meio_um_passo_nao_basta` (proof elided · prova elidida)

> Com outro empurrão, um passo só chega à projeção se já estava na fronteira.

```lean
theorem fora_do_meio_um_passo_nao_basta {s : K} (hs : 1 - 2 * s ≠ 0) (x : V) :
    onda R s x = projecaoNaFronteira R x ↔ EstaNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.com_o_empurrao_inteiro_a_onda_e_o_eco` (proof elided · prova elidida)

> Com o empurrão inteiro a onda é o eco puro.

```lean
theorem com_o_empurrao_inteiro_a_onda_e_o_eco (x : V) : onda R 1 x = eco R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_ricochete_par` (proof elided · prova elidida)

> O ricochete par devolve a ida.

```lean
theorem o_ricochete_par (h : EEspelho R) (k : ℕ) (x : V) : (⇑R)^[2 * k] x = x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_ricochete_impar` (proof elided · prova elidida)

> O ricochete ímpar devolve o eco.

```lean
theorem o_ricochete_impar (h : EEspelho R) (k : ℕ) (x : V) : (⇑R)^[2 * k + 1] x = R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_soma_dos_ricochetes` (proof elided · prova elidida)

> A soma de `2k` ricochetes é `k` vezes a ida mais a volta.

```lean
theorem a_soma_dos_ricochetes (h : EEspelho R) (k : ℕ) (x : V) :
    ∑ j ∈ Finset.range (2 * k), (⇑R)^[j] x = (k : K) • (x + R x) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_media_dos_ricochetes_e_a_fronteira` (proof elided · prova elidida)

> ★★ A média de um número par e não nulo de ricochetes é a projeção na fronteira: o eco que fica não é o
> ricochete, é a média dele.

```lean
theorem a_media_dos_ricochetes_e_a_fronteira (h : EEspelho R) (k : ℕ) (hk : k ≠ 0) (x : V) :
    ((2 * k : K)⁻¹) • ∑ j ∈ Finset.range (2 * k), (⇑R)^[j] x = projecaoNaFronteira R x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_forca_se_ve_no_caminho` (proof elided · prova elidida)

> Dois empurrões distintos dão passos distintos fora da fronteira.

```lean
theorem a_forca_se_ve_no_caminho {s₁ s₂ : K} (hne : s₁ ≠ s₂) (x : V)
    (hx : ¬ EstaNaFronteira R x) : onda R s₁ x ≠ onda R s₂ x := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_fim_da_onda_e_a_fronteira` (proof elided · prova elidida)

> ★★ Quando `‖1 − 2s‖ < 1`, o fim da onda é a projeção na fronteira.

```lean
theorem o_fim_da_onda_e_a_fronteira (h : EEspelho R) {s : K} (hs : ‖1 - 2 * s‖ < 1) (x : V) :
    Tendsto (fun k : ℕ => (onda R s)^[k] x) atTop (𝓝 (projecaoNaFronteira R x)) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_ricochete_nao_assenta` (proof elided · prova elidida)

> ★★ O ricochete não assenta: fora da fronteira, o eco puro repetido não tem limite.

```lean
theorem o_ricochete_nao_assenta [T2Space V] (h : EEspelho R) (x : V)
    (hx : ¬ EstaNaFronteira R x) :
    ¬ ∃ L, Tendsto (fun k : ℕ => (⇑R)^[k] x) atTop (𝓝 L) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_parede_da_forca` (proof elided · prova elidida)

> ★★ PAREDE DA FORÇA: o fim da onda é o mesmo para todo empurrão admissível, e dois empurrões
> distintos já dão passos distintos fora da fronteira. O fim não vê a força; só o caminho vê.

```lean
theorem a_parede_da_forca (h : EEspelho R) {s₁ s₂ : K} (hs₁ : ‖1 - 2 * s₁‖ < 1)
    (hs₂ : ‖1 - 2 * s₂‖ < 1) (hne : s₁ ≠ s₂) (x : V) (hx : ¬ EstaNaFronteira R x) :
    Tendsto (fun k : ℕ => (onda R s₁)^[k] x) atTop (𝓝 (projecaoNaFronteira R x)) ∧
      Tendsto (fun k : ℕ => (onda R s₂)^[k] x) atTop (𝓝 (projecaoNaFronteira R x)) ∧
      onda R s₁ x ≠ onda R s₂ x := …
```

**def** `TGLExt.OEspelhoEAFronteira.conjPor`

> [DEF] O espelho sobre os estados: conjugar pela matriz.

```lean
def conjPor (M : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun ρ := M * ρ * M
  map_add' a b := by simp only [Matrix.mul_add, Matrix.add_mul]
  map_smul' c a := by simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply]
```

**theorem** `TGLExt.OEspelhoEAFronteira.conjPor_apply` (proof elided · prova elidida)

```lean
theorem conjPor_apply (M ρ : Matrix ι ι ℂ) : conjPor M ρ = M * ρ * M := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_conjugado` (proof elided · prova elidida)

> Conjugar por uma matriz que devolve é um espelho dos estados.

```lean
theorem o_espelho_conjugado (M : Matrix ι ι ℂ) (hM : M * M = 1) : EEspelho (conjPor M) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_reflexo_conjugado_e_espelho` (proof elided · prova elidida)

> ★ O reflexo do par, conjugado, é um espelho dos estados.

```lean
theorem o_reflexo_conjugado_e_espelho (P : Matrix ι ι ℂ) (hP : P * P = P) :
    EEspelho (conjPor (reflexo P)) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_leitura_e_a_projecao_na_fronteira` (proof elided · prova elidida)

> ★★ A leitura `leituraDe P` é a projeção na fronteira do espelho do par.

```lean
theorem a_leitura_e_a_projecao_na_fronteira (P ρ : Matrix ι ι ℂ) :
    leituraDe P ρ = projecaoNaFronteira (conjPor (reflexo P)) ρ := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_fronteira_do_par_e_o_que_comuta` (proof elided · prova elidida)

> ★★ A fronteira do espelho do par é o que comuta com o par.

```lean
theorem a_fronteira_do_par_e_o_que_comuta (P : Matrix ι ι ℂ) (hP : P * P = P)
    (ρ : Matrix ι ι ℂ) :
    EstaNaFronteira (conjPor (reflexo P)) ρ ↔ P * ρ = ρ * P := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_passo_do_kernel_e_a_onda` (proof elided · prova elidida)

> ★★★ O passo `ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ` é a onda do espelho do par
> com empurrão `betatgl/2`, para `P` idempotente autoadjunto e `0 ≤ betatgl`.

```lean
theorem o_passo_do_kernel_e_a_onda (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ
      = onda (conjPor (reflexo P)) ((betatgl / 2 : ℝ) : ℂ) ρ := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_empurrao_do_kernel` (proof elided · prova elidida)

```lean
private theorem o_empurrao_do_kernel (betatgl : ℝ) :
    (1 : ℂ) - 2 * ((betatgl / 2 : ℝ) : ℂ) = ((1 - betatgl : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_passo_repetido` (proof elided · prova elidida)

> ★★★ O passo repetido: a leitura inteira e `(1 − betatgl)ᵏ` da coerência que atravessa.

```lean
theorem o_passo_repetido (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ℕ) (ρ : Matrix ι ι ℂ) :
    (fun σ => σ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) σ)^[k] ρ
      = leituraDe P ρ + ((1 - betatgl : ℝ) : ℂ) ^ k • (ρ - leituraDe P ρ) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_passo_repetido_termina_na_leitura` (proof elided · prova elidida)

> ★★★ Com `P` idempotente autoadjunto e `0 < betatgl < 2`, o passo repetido converge para a leitura.

```lean
theorem o_passo_repetido_termina_na_leitura (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 < betatgl) (hb2 : betatgl < 2) (ρ : Matrix ι ι ℂ) :
    Tendsto (fun k : ℕ =>
        (fun σ => σ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) σ)^[k] ρ)
      atTop (𝓝 (leituraDe P ρ)) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.no_par_de_bell` (proof elided · prova elidida)

> No par de Bell de `H4`: o par está na fronteira do seu espelho, a leitura é a projeção nela e o
> passo é a onda com empurrão `betatgl/2`.

```lean
theorem no_par_de_bell (betatgl : ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) :
    EstaNaFronteira (conjPor (reflexo Ppar)) Ppar ∧
      leituraDe Ppar ρ = projecaoNaFronteira (conjPor (reflexo Ppar)) ρ ∧
      ρ + geradorDe (saltoDe Ppar 0 (Real.sqrt (2 * betatgl))) ρ
        = onda (conjPor (reflexo Ppar)) ((betatgl / 2 : ℝ) : ℂ) ρ := …
```

**def** `TGLExt.OEspelhoEAFronteira.espelhoDaIncidencia`

> [DEF] O espelho da incidência: fixa o canal que chega e inverte o canal de retorno.

```lean
def espelhoDaIncidencia : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_retorno_le_a_segunda` (proof elided · prova elidida)

```lean
private theorem o_retorno_le_a_segunda (w : Fin 2 → ℂ) : (Pret *ᵥ w) 1 = w 1 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_na_primeira` (proof elided · prova elidida)

```lean
private theorem o_espelho_na_primeira (w : Fin 2 → ℂ) : (espelhoDaIncidencia *ᵥ w) 0 = w 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_na_segunda` (proof elided · prova elidida)

```lean
private theorem o_espelho_na_segunda (w : Fin 2 → ℂ) : (espelhoDaIncidencia *ᵥ w) 1 = -w 1 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_da_incidencia_devolve` (proof elided · prova elidida)

```lean
theorem o_espelho_da_incidencia_devolve : espelhoDaIncidencia * espelhoDaIncidencia = 1 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_inverte_a_travessia` (proof elided · prova elidida)

> ★★ O espelho inverte a travessia: conjugada pelo espelho da incidência, a matriz-S da fronteira
> é a sua inversa.

```lean
theorem o_espelho_inverte_a_travessia (θ : ℝ) :
    espelhoDaIncidencia * Smat θ * espelhoDaIncidencia = Smat (-θ) := …
```

**def** `TGLExt.OEspelhoEAFronteira.espelhoDoAngulo`

> [DEF] O segundo espelho da fronteira.

```lean
def espelhoDoAngulo (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ := espelhoDaIncidencia * Smat θ
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_segundo_espelho_devolve` (proof elided · prova elidida)

```lean
theorem o_segundo_espelho_devolve (θ : ℝ) : espelhoDoAngulo θ * espelhoDoAngulo θ = 1 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_matriz_S_sao_dois_espelhos` (proof elided · prova elidida)

> ★★ A matriz-S da fronteira são dois espelhos: o da incidência e o do ângulo.

```lean
theorem a_matriz_S_sao_dois_espelhos (θ : ℝ) :
    Smat θ = espelhoDaIncidencia * espelhoDoAngulo θ ∧
      espelhoDaIncidencia * espelhoDaIncidencia = 1 ∧
      espelhoDoAngulo θ * espelhoDoAngulo θ = 1 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_fronteira_do_segundo_espelho` (proof elided · prova elidida)

> O vetor a meio ângulo da incidência, `(cos (θ/2), sen (θ/2))`, está na fronteira do segundo espelho.

```lean
theorem a_fronteira_do_segundo_espelho (θ : ℝ) :
    espelhoDoAngulo θ *ᵥ ![(Real.cos (θ / 2) : ℂ), (Real.sin (θ / 2) : ℂ)]
      = ![(Real.cos (θ / 2) : ℂ), (Real.sin (θ / 2) : ℂ)] := …
```

**def** `TGLExt.OEspelhoEAFronteira.oEspelhoDoCanal`

> [DEF] O espelho da incidência como empurrão dos sinais do canal.

```lean
def oEspelhoDoCanal : (Fin 2 → ℂ) →ₗ[ℂ] (Fin 2 → ℂ) := Matrix.mulVecLin espelhoDaIncidencia
```

**theorem** `TGLExt.OEspelhoEAFronteira.oEspelhoDoCanal_apply` (proof elided · prova elidida)

```lean
theorem oEspelhoDoCanal_apply (v : Fin 2 → ℂ) :
    oEspelhoDoCanal v = espelhoDaIncidencia *ᵥ v := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_do_canal_devolve` (proof elided · prova elidida)

```lean
theorem o_espelho_do_canal_devolve : EEspelho oEspelhoDoCanal := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.a_fronteira_do_canal_e_a_incidencia` (proof elided · prova elidida)

> A fronteira do canal é a reta da incidência.

```lean
theorem a_fronteira_do_canal_e_a_incidencia (v : Fin 2 → ℂ) :
    EstaNaFronteira oEspelhoDoCanal v ↔ v 1 = 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_canal_de_retorno_e_o_que_o_espelho_empurra` (proof elided · prova elidida)

> ★★ O canal de retorno `Pret` é exatamente o que o espelho empurra.

```lean
theorem o_canal_de_retorno_e_o_que_o_espelho_empurra :
    (2⁻¹ : ℂ) • (1 - espelhoDaIncidencia) = Pret := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_empurrado_e_o_retorno` (proof elided · prova elidida)

> O que o espelho do canal empurra é a leitura no canal de retorno.

```lean
theorem o_empurrado_e_o_retorno (v : Fin 2 → ℂ) :
    parteQueAtravessa oEspelhoDoCanal v = Pret *ᵥ v := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_sinal_do_eco_e_o_empurrao` (proof elided · prova elidida)

> O sinal do eco é o do empurrão: a amplitude que volta é `−sen θ`; o espelho a devolve com
> `+sen θ` e não toca a amplitude transmitida, a componente na fronteira do canal.

```lean
theorem o_sinal_do_eco_e_o_empurrao (θ : ℝ) :
    (Smat θ *ᵥ TGLExt.e1) 1 = -(Real.sin θ : ℂ) ∧
      (oEspelhoDoCanal (Smat θ *ᵥ TGLExt.e1)) 1 = (Real.sin θ : ℂ) ∧
      (oEspelhoDoCanal (Smat θ *ᵥ TGLExt.e1)) 0 = (Smat θ *ᵥ TGLExt.e1) 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_eco_da_tgl_e_o_peso_empurrado` (proof elided · prova elidida)

> ★★★ O ECO DA TGL É O PESO DO QUE O ESPELHO EMPURRA: na saída da fronteira no ângulo de Miguel,
> a parte que o espelho empurra de volta pesa `betatgl`, para `0 ≤ betatgl ≤ 1`.

```lean
theorem o_eco_da_tgl_e_o_peso_empurrado (betatgl : ℝ) (h0 : 0 ≤ betatgl) (h1 : betatgl ≤ 1) :
    Complex.normSq
        (parteQueAtravessa oEspelhoDoCanal (Smat (thetaMiguel betatgl) *ᵥ TGLExt.e1) 1)
      = betatgl := …
```

**def** `TGLExt.OEspelhoEAFronteira.espelhoDosNomes`

> [DEF] O espelho da fórmula: empurra de volta (sinal `−1`) exatamente os Nomes.

```lean
def espelhoDosNomes (N : ι → Prop) [DecidablePred N] : Matrix ι ι K :=
  Matrix.diagonal fun x => if N x then -1 else 1
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_espelho_dos_nomes_devolve` (proof elided · prova elidida)

> O espelho da fórmula devolve.

```lean
theorem o_espelho_dos_nomes_devolve (N : ι → Prop) [DecidablePred N] :
    espelhoDosNomes (K := K) N * espelhoDosNomes N = 1 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_que_o_espelho_empurra_e_o_nome` (proof elided · prova elidida)

> ★★ O que o espelho da fórmula empurra é o projetor nos Nomes.

```lean
theorem o_que_o_espelho_empurra_e_o_nome (N : ι → Prop) [DecidablePred N] :
    (2⁻¹ : K) • (1 - espelhoDosNomes (K := K) N)
      = Matrix.diagonal fun x => if N x then (1 : K) else 0 := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.o_eco_conta_os_nomes` (proof elided · prova elidida)

> O traço do que o espelho empurra conta os Nomes.

```lean
theorem o_eco_conta_os_nomes (N : ι → Prop) [DecidablePred N] :
    Matrix.trace ((2⁻¹ : K) • (1 - espelhoDosNomes (K := K) N))
      = ((Finset.univ.filter N).card : K) := …
```

**theorem** `TGLExt.OEspelhoEAFronteira.sem_nome_o_espelho_e_transparente` (proof elided · prova elidida)

> ★★ Sem Nome o espelho é transparente: o eco devolve tudo como veio.

```lean
theorem sem_nome_o_espelho_e_transparente (N : ι → Prop) [DecidablePred N] :
    espelhoDosNomes (K := K) N = 1 ↔ ∀ x, ¬ N x := …
```

### `TGLExt.OEstadoKMSDeCuntz` · v421 · 38 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEstadoKMSDeCuntz.lean)

> # O estado KMS do Nome: único, positivo, e o invariante λ = 1/2
>
> Em `OTipoIIIDeCuntz` estão o funcional `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` e a condição KMS em
> β = ln 2 em todos os monômios. Aqui se provam a unicidade, a positividade (que faz de ω um estado)
> e o invariante λ; a classificação de Connes fica como parede, dita em teorema onde cabe.
>
> ## O que se prova
>
> 1. ★★★ `o_estado_kms_e_unico`: todo funcional nos monômios com `φ(0) = 0`, `φ(1) = 1` e a condição
>    KMS em β = ln 2 é o `estadoKMS`. A prova usa só a condição KMS: com `x = 1` ela dá a invariância
>    de calibre (`φ(S_a) = 0` e `φ(S_n*) = 0` para palavras não vazias), e com `x = S_μ`, `y = S_ν*`
>    ela reduz todo monômio ao 1.
> 2. ★★★★ `o_estado_kms_e_positivo`: para toda combinação `a = Σ cᵢ S_{μᵢ} S_{νᵢ}*` com coeficientes
>    complexos, `ω(a* a) = Σᵢⱼ c̄ᵢ cⱼ ω((S_{μᵢ}S_{νᵢ}*)*(S_{μⱼ}S_{νⱼ}*)) ≥ 0`. A prova é uma GNS
>    concreta em palavras finitas: o monômio age numa palavra trocando o prefixo ν por μ (`age`);
>    `ω(xᵢ* xⱼ)` é a média, sobre todas as palavras de comprimento N, do produto interno de
>    `xᵢ·w` com `xⱼ·w` (`partilha`, `kms_e_media`); e para cada palavra a forma `Σ c̄ᵢ cⱼ⟨xᵢw, xⱼw⟩`
>    é a norma ao quadrado de `Σ cᵢ xᵢ w` (`forma_de_gram`).
> 3. ★★★ `o_invariante_lambda`: o único `λ < 1` cujas potências inteiras dão o espectro
>    modular `{(1/2)ᵏ}` é `λ = 1/2`.
> 4. ★★ `o_estado_kms_nao_e_traco`: `ω(S₀S₀*) = 1/2` e `ω(S₀*S₀) = 1`.
>
> ★★★★ `o_estado_kms_de_cuntz` junta tudo.
>
> ## Parede (o que não está tipado)
>
> A classificação III_λ de Connes, `S(M) = {λⁿ} ∪ {0}`, pede o fecho fraco da representação GNS
> (a álgebra de von Neumann), o fato de ser fator e a interseção dos espectros modulares de todos
> os estados normais fiéis. A Mathlib não tem álgebras de von Neumann com teoria modular, e isso não
> se constrói aqui. Tipado está o que a classificação lê: o estado KMS existe, é único e é
> positivo; não é traço; seu espectro modular é `{λᵏ}` e determina `λ = 1/2`.

**def** `TGLExt.OEstadoKMSDeCuntz.KMS`

> A condição KMS em β = ln 2 nos monômios.

```lean
def KMS (φ : Option Mono → ℝ) : Prop :=
  ∀ x y : Mono, (2 : ℝ) ^ y.2.length * φ (produto x y) = (2 : ℝ) ^ y.1.length * φ (produto y x)
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.estadoKMS_e_KMS` (proof elided · prova elidida)

```lean
theorem estadoKMS_e_KMS : KMS estadoKMS := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.produto_de_inl` (proof elided · prova elidida)

```lean
theorem produto_de_inl {ν μ α β a : List Bool} (h : contr μ α = some (Sum.inl a)) :
    produto (ν, μ) (α, β) = some (ν ++ a, β) := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.produto_de_inr` (proof elided · prova elidida)

```lean
theorem produto_de_inr {ν μ α β k : List Bool} (h : contr μ α = some (Sum.inr k)) :
    produto (ν, μ) (α, β) = some (ν, β ++ k) := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.produto_de_none` (proof elided · prova elidida)

```lean
theorem produto_de_none {ν μ α β : List Bool} (h : contr μ α = none) :
    produto (ν, μ) (α, β) = none := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.produto_um_esq` (proof elided · prova elidida)

```lean
theorem produto_um_esq (y : Mono) : produto ([], []) y = some y := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.produto_um_dir` (proof elided · prova elidida)

```lean
theorem produto_um_dir (x : Mono) : produto x ([], []) = some x := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.produto_monomio` (proof elided · prova elidida)

```lean
theorem produto_monomio (μ ν : List Bool) : produto (μ, []) ([], ν) = some (μ, ν) := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.dois_pow_ne_um` (proof elided · prova elidida)

```lean
theorem dois_pow_ne_um {a : List Bool} (ha : a ≠ []) : (2 : ℝ) ^ a.length ≠ 1 := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.calibre_esq` (proof elided · prova elidida)

> Invariância de calibre à esquerda: `φ(S_a) = 0` para `a ≠ []`.

```lean
theorem calibre_esq (φ : Option Mono → ℝ) (hk : KMS φ) {a : List Bool} (ha : a ≠ []) :
    φ (some (a, [])) = 0 := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.calibre_dir` (proof elided · prova elidida)

> Invariância de calibre à direita: `φ(S_n*) = 0` para `n ≠ []`.

```lean
theorem calibre_dir (φ : Option Mono → ℝ) (hk : KMS φ) {n : List Bool} (hn : n ≠ []) :
    φ (some ([], n)) = 0 := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.nao_prefixo_proprio` (proof elided · prova elidida)

```lean
theorem nao_prefixo_proprio {ν a : List Bool} (ha : a ≠ []) : ν ++ a ≠ ν := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.o_estado_kms_e_unico` (proof elided · prova elidida)

> ★★★ O ESTADO KMS É ÚNICO.

```lean
theorem o_estado_kms_e_unico (φ : Option Mono → ℝ) (h0 : φ none = 0)
    (h1 : φ (some ([], [])) = 1) (hk : KMS φ) : φ = estadoKMS := …
```

**def** `TGLExt.OEstadoKMSDeCuntz.media`

> A média de `F` sobre todas as palavras de comprimento `N`.

```lean
def media {K : Type} [Field K] : ℕ → (List Bool → K) → K
  | 0, F => F []
  | N + 1, F => (media N (fun w => F (false :: w)) + media N (fun w => F (true :: w))) / 2
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_const` (proof elided · prova elidida)

```lean
theorem media_const (N : ℕ) (c : K) : media N (fun _ => c) = c := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_add` (proof elided · prova elidida)

```lean
theorem media_add (N : ℕ) (F G : List Bool → K) :
    media N (fun w => F w + G w) = media N F + media N G := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_mul` (proof elided · prova elidida)

```lean
theorem media_mul (N : ℕ) (c : K) (F : List Bool → K) :
    media N (fun w => c * F w) = c * media N F := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_sum` (proof elided · prova elidida)

```lean
theorem media_sum {ι : Type} (s : Finset ι) (N : ℕ) (F : ι → List Bool → K) :
    media N (fun w => ∑ i ∈ s, F i w) = ∑ i ∈ s, media N (F i) := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_nonneg` (proof elided · prova elidida)

```lean
theorem media_nonneg (N : ℕ) (F : List Bool → ℝ) (h : ∀ w, 0 ≤ F w) : 0 ≤ media N F := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_ofReal` (proof elided · prova elidida)

```lean
theorem media_ofReal (N : ℕ) (F : List Bool → ℝ) :
    media N (fun w => ((F w : ℝ) : ℂ)) = ((media N F : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_prefixo` (proof elided · prova elidida)

> Uma fração `2^{−|p|}` das palavras de comprimento `N ≥ |p|` começa por `p`.

```lean
theorem media_prefixo (N : ℕ) (p : List Bool) (h : p.length ≤ N) :
    media N (fun w => if p <+: w then (1 : ℝ) else 0) = ((2 : ℝ) ^ p.length)⁻¹ := …
```

**def** `TGLExt.OEstadoKMSDeCuntz.age`

> A ação de `S_μ S_ν*` numa palavra finita: troca o prefixo `ν` por `μ` (ou zera).

```lean
def age (m : Mono) (w : List Bool) : Option (List Bool) :=
  match contr m.2 w with
  | some (Sum.inl t) => some (m.1 ++ t)
  | _ => none
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.age_par` (proof elided · prova elidida)

```lean
theorem age_par {μ ν w u : List Bool} : age (μ, ν) w = some u ↔ ∃ t, w = ν ++ t ∧ u = μ ++ t := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.contr_de_append` (proof elided · prova elidida)

```lean
theorem contr_de_append {μ α t1 t2 : List Bool} (h : μ ++ t1 = α ++ t2) : contr μ α ≠ none := …
```

**def** `TGLExt.OEstadoKMSDeCuntz.diag`

> Onde `ω(xᵢ* xⱼ)` mede: o produto `xᵢ* xⱼ` é diagonal e a palavra começa pelo seu índice.

```lean
def diag : Option Mono → List Bool → Prop
  | some (x, y), w => x = y ∧ y <+: w
  | none, _ => False
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.partilha` (proof elided · prova elidida)

> ★★★ A PARTILHA: `xᵢ·w = xⱼ·w ≠ 0` exatamente quando `xᵢ* xⱼ` é diagonal e mede `w`.

```lean
theorem partilha (μ ν α β w : List Bool) :
    (age (μ, ν) w = age (α, β) w ∧ age (μ, ν) w ≠ none) ↔ diag (produto (ν, μ) (α, β)) w := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.media_diag` (proof elided · prova elidida)

```lean
theorem media_diag (N : ℕ) (o : Option Mono) (h : ∀ x y, o = some (x, y) → y.length ≤ N) :
    media N (fun w => if diag o w then (1 : ℝ) else 0) = estadoKMS o := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.comprimento_do_produto` (proof elided · prova elidida)

```lean
theorem comprimento_do_produto (μ ν α β x y : List Bool)
    (hp : produto (ν, μ) (α, β) = some (x, y)) : y.length ≤ μ.length + β.length := …
```

**def** `TGLExt.OEstadoKMSDeCuntz.nucleo`

> O núcleo da GNS: `⟨xᵢ·w, xⱼ·w⟩ ∈ {0, 1}`.

```lean
def nucleo (x y : Mono) (w : List Bool) : ℝ :=
  if age x w = age y w ∧ age x w ≠ none then 1 else 0
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.kms_e_media` (proof elided · prova elidida)

> ★★★ `ω(xᵢ* xⱼ)` é a média do núcleo sobre as palavras de comprimento N.

```lean
theorem kms_e_media (x y : Mono) (N : ℕ) (hN : x.1.length + y.2.length ≤ N) :
    estadoKMS (produto (x.2, x.1) y) = media N (nucleo x y) := …
```

**def** `TGLExt.OEstadoKMSDeCuntz.fibra`

> O vetor de uma classe: a soma dos coeficientes que levam a palavra ao mesmo lugar.

```lean
def fibra {n : ℕ} (A : Fin n → Option (List Bool)) (c : Fin n → ℂ) (v : Option (List Bool)) : ℂ :=
  ∑ j ∈ Finset.univ.filter (fun j => A j = v), c j
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.forma_de_gram` (proof elided · prova elidida)

> ★★★ A FORMA DE GRAM: `Σ c̄ᵢ cⱼ [Aᵢ = Aⱼ ≠ 0] = Σ_v |Σ_{Aᵢ = v} cᵢ|² ≥ 0`.

```lean
theorem forma_de_gram {n : ℕ} (A : Fin n → Option (List Bool)) (c : Fin n → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j
      * (((if A i = A j ∧ A i ≠ none then (1 : ℝ) else 0) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.eh_real` (proof elided · prova elidida)

```lean
theorem eh_real {z : ℂ} (h : 0 ≤ z) : z = ((z.re : ℝ) : ℂ) := …
```

**def** `TGLExt.OEstadoKMSDeCuntz.quadratica`

> A forma quadrática `Σ c̄ᵢ cⱼ ⟨xᵢ·w, xⱼ·w⟩` numa palavra.

```lean
noncomputable def quadratica {n : ℕ} (m : Fin n → Mono) (c : Fin n → ℂ) : List Bool → ℂ :=
  fun w => ∑ i, ∑ j, star (c i) * c j * ((nucleo (m i) (m j) w : ℝ) : ℂ)
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.o_estado_kms_e_positivo` (proof elided · prova elidida)

> ★★★★ O ESTADO KMS É POSITIVO: `ω(a* a) ≥ 0` para toda `a = Σ cᵢ S_{μᵢ} S_{νᵢ}*`.

```lean
theorem o_estado_kms_e_positivo {n : ℕ} (m : Fin n → Mono) (c : Fin n → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * ((estadoKMS (produto ((m i).2, (m i).1) (m j)) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.o_invariante_lambda` (proof elided · prova elidida)

> ★★★ O INVARIANTE λ: o único `λ < 1` com `{λᵏ : k ∈ ℤ} = {(1/2)ᵏ : k ∈ ℤ}` é `λ = 1/2`.

```lean
theorem o_invariante_lambda (μ : ℝ) (h1 : μ < 1)
    (h : Set.range (fun k : ℤ => μ ^ k) = Set.range (fun k : ℤ => (1 / 2 : ℝ) ^ k)) :
    μ = 1 / 2 := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.o_estado_kms_nao_e_traco` (proof elided · prova elidida)

> ★★ O ESTADO KMS NÃO É TRAÇO: `ω(S₀S₀*) = 1/2 ≠ 1 = ω(S₀*S₀)`.

```lean
theorem o_estado_kms_nao_e_traco :
    estadoKMS (produto ([false], []) ([], [false])) = 1 / 2 ∧
    estadoKMS (produto ([], [false]) ([false], [])) = 1 := …
```

**theorem** `TGLExt.OEstadoKMSDeCuntz.o_estado_kms_de_cuntz` (proof elided · prova elidida)

> ★★★★ O ESTADO KMS DO NOME.
>     (i) existe: é KMS em β = ln 2 em todos os monômios, com ω(1) = 1;
>     (ii) é único com essas propriedades;
>     (iii) é positivo: ω(a* a) ≥ 0 para toda combinação complexa de monômios;
>     (iv) não é traço;
>     (v) o espectro modular é {(1/2)ᵏ} e determina λ = 1/2.

```lean
theorem o_estado_kms_de_cuntz :
    KMS estadoKMS ∧ estadoKMS (some ([], [])) = 1 ∧ estadoKMS none = 0 ∧
    (∀ φ : Option Mono → ℝ, φ none = 0 → φ (some ([], [])) = 1 → KMS φ → φ = estadoKMS) ∧
    (∀ (n : ℕ) (m : Fin n → Mono) (c : Fin n → ℂ),
      0 ≤ ∑ i, ∑ j, star (c i) * c j * ((estadoKMS (produto ((m i).2, (m i).1) (m j)) : ℝ) : ℂ)) ∧
    estadoKMS (produto ([false], []) ([], [false]))
      ≠ estadoKMS (produto ([], [false]) ([false], [])) ∧
    Set.range (fun m : Mono => ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length))
      = Set.range (fun k : ℤ => ((1 : ℝ) / 2) ^ k) ∧
    (∀ μ : ℝ, 0 < μ → μ < 1 →
      Set.range (fun k : ℤ => μ ^ k) = Set.range (fun k : ℤ => (1 / 2 : ℝ) ^ k) → μ = 1 / 2) := …
```

### `TGLExt.OEstadoPerturbadoPeloRelogio` · v421 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEstadoPerturbadoPeloRelogio.lean)

> # O estado do vácuo perturbado por um relógio
>
> `ω^κ(x) = ω(x·u_κ(−i))`, o estado de Araki, em C*-álgebra de qualquer tipo com `ω` KMS para o fluxo.
>
> * ★★★★ `o_estado_perturbado_e_kms`: `ω^κ` é KMS para o fluxo perturbado.
> * ★★★★ `a_condicao_relativa`: `ω^κ(y·x) = ω(x·u(−i)·σ_{−i}(y))`, que na literatura é a
>   condição de fronteira do cociclo `[Dω^κ : Dω]` [KNOWN: Connes, 1973].
> * ★★★★ `o_estado_perturbado_e_positivo`, `o_estado_perturbado_e_fiel` (por `u(−i) = u(−i/2)·σ_{−i/2}(u(−i/2))`).
> * ★★★★ `a_cadeia_dos_estados`: `(ω^κ)^μ = ω^{κ+μ}`; ★★★ `o_vacuo_de_volta`.
> * ★★★★ `o_estado_kms_e_invariante` (Liouville na faixa periódica).
> * ★★★★ `o_cociclo_entre_estados`, `o_gerador_e_a_diferenca` (`−i(κ − μ)`), `trivial_sse`.
>
> ## Estatuto
>
> Relógios limitados e inteiros. `ω^κ` não está normalizado (a normalização soma uma constante a `κ`). `AFronteira` não se
> move. Sem sorry, sem axioma além do trio.

**def** `TGLExt.OEstadoPerturbadoPeloRelogio.KMS`

> [DEF] `ω` É KMS para o fluxo (temperatura inversa 1): `ω(x·y) = ω(y·σ_{−i}(x))` para todo `x` inteiro.

```lean
def KMS (ω : A →L[ℂ] ℂ) : Prop := ∀ x y : A, F.Inteiro x → ω (x * y) = ω (y * F.em x (-I))
```

**def** `TGLExt.OEstadoPerturbadoPeloRelogio.Positivo`

> [DEF] `ω` É POSITIVO.

```lean
def Positivo (ω : A →L[ℂ] ℂ) : Prop := ∀ x : A, 0 ≤ ω (star x * x)
```

**def** `TGLExt.OEstadoPerturbadoPeloRelogio.Fiel`

> [DEF] `ω` É FIEL: `ω(x*x) = 0` só em `x = 0`.

```lean
def Fiel (ω : A →L[ℂ] ℂ) : Prop := ∀ x : A, ω (star x * x) = 0 → x = 0
```

**def** `TGLExt.OEstadoPerturbadoPeloRelogio.estado`

> [DEF] O ESTADO PERTURBADO PELO RELÓGIO: `ω^κ(x) = ω(x·u_κ(−i))`.

```lean
def estado (ω : A →L[ℂ] ℂ) (κ : A) : A →L[ℂ] ℂ := ω.comp ((ContinuousLinearMap.mul ℂ A).flip (coc F κ (-I)))
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.estado_apply` (proof elided · prova elidida)

```lean
@[simp] theorem estado_apply (ω : A →L[ℂ] ℂ) (κ x : A) : estado F ω κ x = ω (x * coc F κ (-I)) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_estado_perturbado_e_kms` (proof elided · prova elidida)

> ★★★★ O ESTADO PERTURBADO É KMS PARA O FLUXO PERTURBADO, nos elementos inteiros do fluxo de
>     partida, para `ω` KMS e `κ` relógio.

```lean
theorem o_estado_perturbado_e_kms (h : Relogio F κ) (hω : KMS F ω) :
    ∀ x y : A, F.Inteiro x → estado F ω κ (x * y) = estado F ω κ (y * (perturbado h).em x (-I)) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.a_condicao_relativa` (proof elided · prova elidida)

> ★★★★ A CONDIÇÃO RELATIVA DE CONNES: `ω^κ(y·x) = ω(x·u(−i)·σ_{−i}(y))`. Na literatura, é a condição de
>     fronteira que caracteriza o cociclo `[Dω^κ : Dω]` [KNOWN: Connes, 1973]; a caracterização não é
>     enunciada aqui.

```lean
theorem a_condicao_relativa (hω : KMS F ω) (x y : A) (hy : F.Inteiro y) :
    estado F ω κ (y * x) = ω (x * (coc F κ (-I) * F.em y (-I))) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.a_raiz_do_estado` (proof elided · prova elidida)

> A raiz do estado: `u(−i) = u(−i/2)·σ_{−i/2}(u(−i/2))` e `σ_{i/2}(u(−i/2)) = u(−i/2)*`.

```lean
theorem a_raiz_do_estado (h : Relogio F κ) (hω : KMS F ω) (y : A) :
    ω (y * coc F κ (-I)) = ω (star (coc F κ (-I / 2)) * (y * coc F κ (-I / 2))) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.estado_no_quadrado` (proof elided · prova elidida)

> ★★★ `ω^κ(x*x) = ω((x·a)*(x·a))` com `a = u(−i/2)`.

```lean
theorem estado_no_quadrado (h : Relogio F κ) (hω : KMS F ω) (x : A) :
    estado F ω κ (star x * x) = ω (star (x * coc F κ (-I / 2)) * (x * coc F κ (-I / 2))) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_estado_perturbado_e_positivo` (proof elided · prova elidida)

> ★★★★ O ESTADO PERTURBADO É POSITIVO.

```lean
theorem o_estado_perturbado_e_positivo (h : Relogio F κ) (hω : KMS F ω) (hp : Positivo ω) :
    Positivo (estado F ω κ) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_estado_perturbado_e_fiel` (proof elided · prova elidida)

> ★★★★ O ESTADO PERTURBADO É FIEL quando `ω` é fiel.

```lean
theorem o_estado_perturbado_e_fiel (h : Relogio F κ) (hω : KMS F ω) (hf : Fiel ω) : Fiel (estado F ω κ) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.a_cadeia_dos_estados` (proof elided · prova elidida)

> ★★★★ A CADEIA DOS ESTADOS: `(ω^κ)^μ = ω^{κ+μ}`. Os estados perturbados por relógios formam uma família só, e
> qualquer um deles serve de ponto de partida.

```lean
theorem a_cadeia_dos_estados (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) :
    estado (perturbado h) (estado F ω κ) μ = estado F ω (κ + μ) := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.coc_do_zero` (proof elided · prova elidida)

```lean
theorem coc_do_zero (z : ℂ) : coc F (0 : A) z = 1 := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.estado_zero` (proof elided · prova elidida)

```lean
theorem estado_zero : estado F ω 0 = ω := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_vacuo_de_volta` (proof elided · prova elidida)

> ★★★ A VOLTA: perturbar por `κ` e depois por `−κ` devolve o vácuo.

```lean
theorem o_vacuo_de_volta (h : Relogio F κ) : estado (perturbado h) (estado F ω κ) (-κ) = ω := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_estado_kms_e_invariante` (proof elided · prova elidida)

> ★★★★ O ESTADO KMS É INVARIANTE PELO SEU FLUXO nos elementos inteiros (Liouville na faixa periódica).

```lean
theorem o_estado_kms_e_invariante (hω : KMS F ω) {x : A} (hx : F.Inteiro x) (z : ℂ) : ω (F.em x z) = ω x := …
```

**def** `TGLExt.OEstadoPerturbadoPeloRelogio.entre`

> [DEF] O COCICLO DE CONNES ENTRE DOIS ESTADOS: `[Dω^κ : Dω^μ]_t = u_κ(t)·u_μ(t)*`.

```lean
def entre (F : Fluxo A) (κ μ : A) (t : ℝ) : A := coc F κ t * star (coc F μ t)
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_cociclo_entre_estados` (proof elided · prova elidida)

> ★★★★ O cociclo entre `ω^κ` e `ω^μ` é o cociclo de `κ − μ` com `ω^μ` como vácuo: só a diferença dos relógios
> conta, lida no fluxo da perna de partida.

```lean
theorem o_cociclo_entre_estados {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) (t : ℝ) :
    entre F κ μ t = coc (perturbado hμ) (κ - μ) t := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.a_cadeia_dos_cociclos` (proof elided · prova elidida)

> ★★★ A regra da cadeia entre três estados.

```lean
theorem a_cadeia_dos_cociclos {μ ν : A} (hμ : Relogio F μ) (t : ℝ) :
    entre F κ μ t * entre F μ ν t = entre F κ ν t := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.na_reta` (proof elided · prova elidida)

```lean
theorem na_reta {f : ℂ → A} {f' : A} {t : ℝ} (h : HasDerivAt f f' (t:ℂ)) : HasDerivAt (fun s : ℝ => f s) f' t := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_gerador_do_coc` (proof elided · prova elidida)

> O gerador do cociclo: a derivada em `t = 0` é `−i·κ`.

```lean
theorem o_gerador_do_coc (h : F.Inteiro κ) : HasDerivAt (coc F κ) ((-I) • κ) 0 := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_gerador_na_reta` (proof elided · prova elidida)

```lean
theorem o_gerador_na_reta (h : F.Inteiro κ) : HasDerivAt (fun t : ℝ => coc F κ t) ((-I) • κ) 0 := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.o_gerador_e_a_diferenca` (proof elided · prova elidida)

> ★★★★ O GERADOR DO COCICLO ENTRE DOIS ESTADOS É A DIFERENÇA DOS RELÓGIOS.

```lean
theorem o_gerador_e_a_diferenca {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) :
    HasDerivAt (entre F κ μ) ((-I) • (κ - μ)) 0 := …
```

**theorem** `TGLExt.OEstadoPerturbadoPeloRelogio.trivial_sse` (proof elided · prova elidida)

> ★★★★ O COCICLO É TRIVIAL SÓ QUANDO OS RELÓGIOS COINCIDEM.

```lean
theorem trivial_sse {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) : (∀ t, entre F κ μ t = 1) ↔ κ = μ := …
```

### `TGLExt.OFatorDeCuntz` · v421 · 59 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFatorDeCuntz.lean)

> # O fecho de von Neumann de Cuntz é um fator; o grupo de calibre e o espectro `{2ᵏ}`
>
> Com o fecho construído (`OFechoDeVonNeumann`) e a representação GNS do estado
> KMS de Cuntz (`OGNSDeCuntz`), aqui se prova que o fecho é um fator e se calcula o espectro do
> grupo de calibre.
>
> ## O que se prova
>
> 1. A RELAÇÃO KMS PASSA AO FECHO (`kms_em_M`): para todo `X ∈ M` e todo monômio `y`,
>    `2^{|ν|}⟨Ω, X S_μS_ν* Ω⟩ = 2^{|μ|}⟨Ω, S_μS_ν* X Ω⟩`. Vale na ⋆-álgebra por linearidade e passa
>    ao fecho pelo teorema do bicomutante na forma fraca.
> 2. UNICIDADE KMS COM VALOR COMPLEXO (`kmsc_multiplo`): todo funcional KMS que zera em `0` é
>    múltiplo do estado KMS. É o `o_estado_kms_e_unico` aplicado às partes real e imaginária.
> 3. ★★★★ `M` É UM FATOR (`o_fator`, `o_centro_e_trivial`): `M ∩ M′ = ℂ·1`. Se `z ∈ M ∩ M′`,
>    então `o ↦ ⟨Ω, z·op(o) Ω⟩` é KMS, logo vale `⟨Ω, zΩ⟩·ω`, e pela ciclicidade `z = ⟨Ω, zΩ⟩·1`.
> 4. O GRUPO DE CALIBRE `U_t`, com `U_t (S_μ S_ν* Ω) = 2^{it(|μ|−|ν|)} S_μ S_ν* Ω`. É unitário e
>    é grupo (`U_zero`, `U_mul`, `U_unitario`), fixa o vácuo (`U_vacuo`) e implementa o calibre:
>    `U_t S_b = 2^{it} S_b U_t` (`U_S`). É isométrico porque `ω(x* y) ≠ 0` força o mesmo
>    desnível `|μ| − |ν|` (`gram_lag`).
> 5. ★★★ O ESPECTRO PONTUAL DO CALIBRE É `{2ᵏ : k ∈ ℤ}` (`o_espectro_pontual`): existe
>    `ξ ≠ 0` com `U_t ξ = x^{it} ξ` para todo `t` se e só se `x = 2ᵏ`.
> 6. ★★ O PERÍODO: `U_{2π/ln 2} = 1` (`o_periodo`).
> 7. ★★★ A RAZÃO DO ESPECTRO (`o_invariante_de_connes`): o único `0 < q < 1` cujas potências dão
>    esse espectro é `q = 1/2`. O enunciado é sobre o calibre; a leitura como invariante de Connes
>    é condicional (parede).
>
> ## Parede
>
> - Tomita–Takesaki em dimensão infinita não está no Mathlib. Neste módulo não se identifica `U_t`
>   com o grupo modular `Δ_Ω^{it}` nem se prova que `Ω` é separador para `M` (ω fiel em `M`): a
>   separação está em `OVacuoSeparadorDeCuntz`, e a ação de `U_{−t}` nos autoespaços do operador
>   modular, em `OTomitaDeCuntz`.
> - O teorema de Connes `S(M) = Sp(Δ_ω)` (estado com centralizador fator) também não está.
> - Portanto “`M` é do tipo III_½” fica CONDICIONAL: dado que `S(M) ∖ {0}` é o espectro pontual
>   do calibre, `o_invariante_de_connes` dá `λ = 1/2`. O que está provado sem condição: `M` é
>   fator, o calibre tem espectro pontual `{2ᵏ}` e `U_{2π/ln 2} = 1`.

**theorem** `TGLExt.OFatorDeCuntz.zero_de_eps` (proof elided · prova elidida)

```lean
theorem zero_de_eps {z : ℂ} (h : ∀ ε : ℝ, 0 < ε → ‖z‖ < ε) : z = 0 := …
```

**def** `TGLExt.OFatorDeCuntz.funcKMS`

> O defeito KMS de `T` no monômio `y`.

```lean
noncomputable def funcKMS (y : Mono) (T : HGNS →L[ℂ] HGNS) : ℂ :=
  (2 : ℂ) ^ y.2.length * ⟪vacuo, T (opM y vacuo)⟫_ℂ -
    (2 : ℂ) ^ y.1.length * ⟪ContinuousLinearMap.adjoint (opM y) vacuo, T vacuo⟫_ℂ
```

**theorem** `TGLExt.OFatorDeCuntz.funcKMS_opM` (proof elided · prova elidida)

```lean
theorem funcKMS_opM (x y : Mono) : funcKMS y (opM x) = 0 := …
```

**theorem** `TGLExt.OFatorDeCuntz.funcKMS_zero` (proof elided · prova elidida)

```lean
theorem funcKMS_zero (y : Mono) : funcKMS y 0 = 0 := …
```

**theorem** `TGLExt.OFatorDeCuntz.funcKMS_add` (proof elided · prova elidida)

```lean
theorem funcKMS_add (y : Mono) (T T' : HGNS →L[ℂ] HGNS) :
    funcKMS y (T + T') = funcKMS y T + funcKMS y T' := …
```

**theorem** `TGLExt.OFatorDeCuntz.funcKMS_smul` (proof elided · prova elidida)

```lean
theorem funcKMS_smul (y : Mono) (c : ℂ) (T : HGNS →L[ℂ] HGNS) :
    funcKMS y (c • T) = c * funcKMS y T := …
```

**theorem** `TGLExt.OFatorDeCuntz.funcKMS_alg` (proof elided · prova elidida)

```lean
theorem funcKMS_alg (y : Mono) {T : HGNS →L[ℂ] HGNS} (hT : T ∈ algCuntz) : funcKMS y T = 0 := …
```

**theorem** `TGLExt.OFatorDeCuntz.kms_em_M` (proof elided · prova elidida)

> ★★★ A RELAÇÃO KMS VALE EM TODO O FECHO `M`.

```lean
theorem kms_em_M {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) (y : Mono) : funcKMS y X = 0 := …
```

**theorem** `TGLExt.OFatorDeCuntz.kms_multiplo` (proof elided · prova elidida)

> Todo funcional KMS real que zera em `0` é múltiplo do estado KMS.

```lean
theorem kms_multiplo (φ : Option Mono → ℝ) (h0 : φ none = 0) (hk : KMS φ) (o : Option Mono) :
    φ o = φ (some ([], [])) * estadoKMS o := …
```

**def** `TGLExt.OFatorDeCuntz.KMSc`

> A relação KMS com valor complexo.

```lean
def KMSc (ψ : Option Mono → ℂ) : Prop :=
  ∀ x y : Mono, (2 : ℂ) ^ y.2.length * ψ (produto x y) = (2 : ℂ) ^ y.1.length * ψ (produto y x)
```

**theorem** `TGLExt.OFatorDeCuntz.re_pow_mul` (proof elided · prova elidida)

```lean
theorem re_pow_mul (n : ℕ) (z : ℂ) : ((2 : ℂ) ^ n * z).re = (2 : ℝ) ^ n * z.re := …
```

**theorem** `TGLExt.OFatorDeCuntz.im_pow_mul` (proof elided · prova elidida)

```lean
theorem im_pow_mul (n : ℕ) (z : ℂ) : ((2 : ℂ) ^ n * z).im = (2 : ℝ) ^ n * z.im := …
```

**theorem** `TGLExt.OFatorDeCuntz.kmsc_multiplo` (proof elided · prova elidida)

> ★★★ Todo funcional KMS complexo que zera em `0` é `ψ(1)·ω`.

```lean
theorem kmsc_multiplo (ψ : Option Mono → ℂ) (h0 : ψ none = 0) (hk : KMSc ψ) (o : Option Mono) :
    ψ o = ψ (some ([], [])) * (estadoKMS o : ℂ) := …
```

**def** `TGLExt.OFatorDeCuntz.psi`

> O funcional `ψ_z(o) = ⟨Ω, z·op(o) Ω⟩`.

```lean
noncomputable def psi (z : HGNS →L[ℂ] HGNS) (o : Option Mono) : ℂ :=
  ⟪vacuo, z (opO o vacuo)⟫_ℂ
```

**theorem** `TGLExt.OFatorDeCuntz.psi_none` (proof elided · prova elidida)

```lean
theorem psi_none (z : HGNS →L[ℂ] HGNS) : psi z none = 0 := …
```

**theorem** `TGLExt.OFatorDeCuntz.psi_kms` (proof elided · prova elidida)

```lean
theorem psi_kms {z : HGNS →L[ℂ] HGNS} (hzM : z ∈ M) (hz : z ∈ M.commutant) : KMSc (psi z) := …
```

**theorem** `TGLExt.OFatorDeCuntz.ext_vec_inner` (proof elided · prova elidida)

> Dois vetores com os mesmos produtos contra os monômios (à esquerda) são iguais.

```lean
theorem ext_vec_inner {u u' : HGNS} (h : ∀ x, ⟪vec x, u⟫_ℂ = ⟪vec x, u'⟫_ℂ) : u = u' := …
```

**theorem** `TGLExt.OFatorDeCuntz.o_fator` (proof elided · prova elidida)

> ★★★★ `M` É UM FATOR: todo `z ∈ M ∩ M′` é o escalar `⟨Ω, zΩ⟩`.

```lean
theorem o_fator {z : HGNS →L[ℂ] HGNS} (hzM : z ∈ M) (hz : z ∈ M.commutant) :
    z = ⟪vacuo, z vacuo⟫_ℂ • (1 : HGNS →L[ℂ] HGNS) := …
```

**theorem** `TGLExt.OFatorDeCuntz.o_centro_e_trivial` (proof elided · prova elidida)

> ★★★★ O CENTRO DE `M` É TRIVIAL: `M ∩ M′ = ℂ·1`.

```lean
theorem o_centro_e_trivial :
    (M : Set (HGNS →L[ℂ] HGNS)) ∩ (M.commutant : Set (HGNS →L[ℂ] HGNS)) =
      Set.range (fun c : ℂ => c • (1 : HGNS →L[ℂ] HGNS)) := …
```

**def** `TGLExt.OFatorDeCuntz.lag`

> O desnível `|μ| − |ν|` do monômio `S_μ S_ν*`.

```lean
def lag (m : Mono) : ℤ := m.1.length - m.2.length
```

**theorem** `TGLExt.OFatorDeCuntz.estadoKMS_ne` (proof elided · prova elidida)

> ★ `ω(x* y) ≠ 0` força o mesmo desnível.

```lean
theorem estadoKMS_ne {o : Option Mono} (h : estadoKMS o ≠ 0) : ∃ μ, o = some (μ, μ) := …
```

**theorem** `TGLExt.OFatorDeCuntz.gram_lag` (proof elided · prova elidida)

```lean
theorem gram_lag {x y : Mono} (h : gram x y ≠ 0) : lag x = lag y := …
```

**def** `TGLExt.OFatorDeCuntz.fase`

> A fase `2^{it(|μ|−|ν|)} = e^{i t (|μ|−|ν|) ln 2}`.

```lean
noncomputable def fase (t : ℝ) (m : Mono) : ℂ :=
  Complex.exp (((t * (lag m : ℝ) * Real.log 2 : ℝ) : ℂ) * Complex.I)
```

**def** `TGLExt.OFatorDeCuntz.cal`

> `2^{it} = e^{i t ln 2}`.

```lean
noncomputable def cal (t : ℝ) : ℂ := Complex.exp (((t * Real.log 2 : ℝ) : ℂ) * Complex.I)
```

**theorem** `TGLExt.OFatorDeCuntz.norm_fase` (proof elided · prova elidida)

```lean
theorem norm_fase (t : ℝ) (m : Mono) : ‖fase t m‖ = 1 := …
```

**theorem** `TGLExt.OFatorDeCuntz.star_fase_mul` (proof elided · prova elidida)

```lean
theorem star_fase_mul (t : ℝ) (m : Mono) : starRingEnd ℂ (fase t m) * fase t m = 1 := …
```

**theorem** `TGLExt.OFatorDeCuntz.fase_add` (proof elided · prova elidida)

```lean
theorem fase_add (s t : ℝ) (m : Mono) : fase (s + t) m = fase s m * fase t m := …
```

**theorem** `TGLExt.OFatorDeCuntz.fase_zero` (proof elided · prova elidida)

```lean
theorem fase_zero (m : Mono) : fase 0 m = 1 := …
```

**theorem** `TGLExt.OFatorDeCuntz.fase_cons` (proof elided · prova elidida)

```lean
theorem fase_cons (t : ℝ) (b : Bool) (α β : List Bool) :
    fase t (b :: α, β) = cal t * fase t (α, β) := …
```

**theorem** `TGLExt.OFatorDeCuntz.fase_vacuo` (proof elided · prova elidida)

```lean
theorem fase_vacuo (t : ℝ) : fase t ([], []) = 1 := …
```

**def** `TGLExt.OFatorDeCuntz.faseF`

> O calibre nas combinações finitas.

```lean
noncomputable def faseF (t : ℝ) : (Mono →₀ ℂ) →ₗ[ℂ] (Mono →₀ ℂ) :=
  Finsupp.linearCombination ℂ (fun m => Finsupp.single m (fase t m))
```

**theorem** `TGLExt.OFatorDeCuntz.faseF_single` (proof elided · prova elidida)

```lean
theorem faseF_single (t : ℝ) (m : Mono) (a : ℂ) :
    faseF t (Finsupp.single m a) = Finsupp.single m (a * fase t m) := …
```

**theorem** `TGLExt.OFatorDeCuntz.ipF_add_right` (proof elided · prova elidida)

```lean
theorem ipF_add_right (c d d' : Mono →₀ ℂ) : ipF c (d + d') = ipF c d + ipF c d' := …
```

**theorem** `TGLExt.OFatorDeCuntz.ipF_fase` (proof elided · prova elidida)

```lean
theorem ipF_fase (t : ℝ) (p q : Mono →₀ ℂ) : ipF (faseF t p) (faseF t q) = ipF p q := …
```

**def** `TGLExt.OFatorDeCuntz.faseL`

```lean
noncomputable def faseL (t : ℝ) : PreGNS →ₗ[ℂ] PreGNS :=
  toPre.toLinearMap ∘ₗ faseF t ∘ₗ toPre.symm.toLinearMap
```

**theorem** `TGLExt.OFatorDeCuntz.norm_faseL` (proof elided · prova elidida)

```lean
theorem norm_faseL (t : ℝ) (p : PreGNS) : ‖faseL t p‖ = ‖p‖ := …
```

**def** `TGLExt.OFatorDeCuntz.faseC`

```lean
noncomputable def faseC (t : ℝ) : PreGNS →L[ℂ] PreGNS :=
  (faseL t).mkContinuous 1 (fun p => le_of_eq (by rw [norm_faseL, one_mul]))
```

**def** `TGLExt.OFatorDeCuntz.U`

> ★ O GRUPO DE CALIBRE `U_t` no espaço de Hilbert.

```lean
noncomputable def U (t : ℝ) : HGNS →L[ℂ] HGNS := (faseC t).completion
```

**theorem** `TGLExt.OFatorDeCuntz.U_emb` (proof elided · prova elidida)

```lean
theorem U_emb (t : ℝ) (p : Mono →₀ ℂ) : U t (emb p) = emb (faseF t p) := …
```

**theorem** `TGLExt.OFatorDeCuntz.U_vec` (proof elided · prova elidida)

```lean
theorem U_vec (t : ℝ) (m : Mono) : U t (vec m) = fase t m • vec m := …
```

**theorem** `TGLExt.OFatorDeCuntz.inner_U` (proof elided · prova elidida)

```lean
theorem inner_U (t : ℝ) (u w : HGNS) : ⟪U t u, U t w⟫_ℂ = ⟪u, w⟫_ℂ := …
```

**theorem** `TGLExt.OFatorDeCuntz.U_zero` (proof elided · prova elidida)

```lean
theorem U_zero : U 0 = 1 := …
```

**theorem** `TGLExt.OFatorDeCuntz.U_mul` (proof elided · prova elidida)

```lean
theorem U_mul (s t : ℝ) : U s * U t = U (s + t) := …
```

**theorem** `TGLExt.OFatorDeCuntz.U_isometria` (proof elided · prova elidida)

```lean
theorem U_isometria (t : ℝ) : star (U t) * U t = 1 := …
```

**theorem** `TGLExt.OFatorDeCuntz.U_unitario` (proof elided · prova elidida)

> ★★ `U_t` é unitário: `U_t* = U_{−t}`.

```lean
theorem U_unitario (t : ℝ) : star (U t) = U (-t) := …
```

**theorem** `TGLExt.OFatorDeCuntz.U_vacuo` (proof elided · prova elidida)

> ★★ O calibre fixa o vácuo.

```lean
theorem U_vacuo (t : ℝ) : U t vacuo = vacuo := …
```

**theorem** `TGLExt.OFatorDeCuntz.U_S` (proof elided · prova elidida)

> ★★★ O calibre implementa `S_b ↦ 2^{it} S_b`: `U_t S_b = 2^{it} S_b U_t`.

```lean
theorem U_S (t : ℝ) (b : Bool) : U t * S b = cal t • (S b * U t) := …
```

**theorem** `TGLExt.OFatorDeCuntz.fase_conj_mul` (proof elided · prova elidida)

```lean
theorem fase_conj_mul (t l : ℝ) (m : Mono) :
    starRingEnd ℂ (fase t m) * Complex.exp (((t * l : ℝ) : ℂ) * Complex.I) =
      Complex.exp (((t * (l - (lag m : ℝ) * Real.log 2) : ℝ) : ℂ) * Complex.I) := …
```

**theorem** `TGLExt.OFatorDeCuntz.gram_diag` (proof elided · prova elidida)

```lean
theorem gram_diag (m : Mono) : gram m m = (((2 : ℝ) ^ (-(m.2.length : ℤ)) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OFatorDeCuntz.vec_ne_zero` (proof elided · prova elidida)

```lean
theorem vec_ne_zero (m : Mono) : vec m ≠ 0 := …
```

**theorem** `TGLExt.OFatorDeCuntz.existe_lag` (proof elided · prova elidida)

```lean
theorem existe_lag (k : ℤ) : ∃ m : Mono, lag m = k := …
```

**theorem** `TGLExt.OFatorDeCuntz.o_espectro_do_calibre` (proof elided · prova elidida)

> ★★★ O ESPECTRO DO CALIBRE: há `ξ ≠ 0` com `U_t ξ = e^{itl} ξ` para todo `t` se e só se
>     `l = k·ln 2` com `k` inteiro.

```lean
theorem o_espectro_do_calibre (l : ℝ) :
    (∃ ξ : HGNS, ξ ≠ 0 ∧ ∀ t : ℝ, U t ξ = Complex.exp (((t * l : ℝ) : ℂ) * Complex.I) • ξ) ↔
      ∃ k : ℤ, l = k * Real.log 2 := …
```

**theorem** `TGLExt.OFatorDeCuntz.log_eq_iff` (proof elided · prova elidida)

```lean
theorem log_eq_iff {x : ℝ} (hx : 0 < x) (k : ℤ) : Real.log x = k * Real.log 2 ↔ x = 2 ^ k := …
```

**theorem** `TGLExt.OFatorDeCuntz.o_espectro_pontual` (proof elided · prova elidida)

> ★★★ O ESPECTRO PONTUAL DO CALIBRE É `{2ᵏ : k ∈ ℤ}`.

```lean
theorem o_espectro_pontual (x : ℝ) (hx : 0 < x) :
    (∃ ξ : HGNS, ξ ≠ 0 ∧
        ∀ t : ℝ, U t ξ = Complex.exp (((t * Real.log x : ℝ) : ℂ) * Complex.I) • ξ) ↔
      ∃ k : ℤ, x = 2 ^ k := …
```

**theorem** `TGLExt.OFatorDeCuntz.fase_periodo` (proof elided · prova elidida)

```lean
theorem fase_periodo (m : Mono) : fase (2 * Real.pi / Real.log 2) m = 1 := …
```

**theorem** `TGLExt.OFatorDeCuntz.o_periodo` (proof elided · prova elidida)

> ★★ O PERÍODO DO CALIBRE: `U_{2π/ln 2} = 1`.

```lean
theorem o_periodo : U (2 * Real.pi / Real.log 2) = 1 := …
```

**theorem** `TGLExt.OFatorDeCuntz.potencias_de_dois` (proof elided · prova elidida)

```lean
theorem potencias_de_dois :
    Set.range (fun k : ℤ => (2 : ℝ) ^ k) = Set.range (fun k : ℤ => (1 / 2 : ℝ) ^ k) := …
```

**theorem** `TGLExt.OFatorDeCuntz.o_invariante_de_connes` (proof elided · prova elidida)

> ★★★ A RAZÃO DO ESPECTRO: se o espectro pontual do calibre é `{qᵏ}` com `0 < q < 1`, então
>     `q = 1/2`. Nem `S(M)` nem o grupo modular entram no enunciado. Com a ação do calibre nos
>     autoespaços do operador modular (`OTomitaDeCuntz`, cujo `Δ` é o `Δ_ω` pela unicidade da
>     decomposição polar [KNOWN]) e `S(M) = Sp(Δ_ω)` quando o centralizador de `ω` é fator
>     [KNOWN: Connes, 1973, cap. 3], condição que `o_centralizador_e_fator` (em
>     `OCentralizadorDeCuntz`) dá para este `ω`, a leitura é `λ = 1/2`, tipo III_½; `S(M)` não é
>     tipado [OPEN].

```lean
theorem o_invariante_de_connes (q : ℝ) (hq0 : 0 < q) (hq1 : q < 1)
    (h : ∀ x : ℝ, 0 < x →
      ((∃ ξ : HGNS, ξ ≠ 0 ∧
          ∀ t : ℝ, U t ξ = Complex.exp (((t * Real.log x : ℝ) : ℂ) * Complex.I) • ξ) ↔
        ∃ k : ℤ, x = q ^ k)) :
    q = 1 / 2 := …
```

**theorem** `TGLExt.OFatorDeCuntz.o_fator_de_cuntz` (proof elided · prova elidida)

> ★★★★ O FATOR DE CUNTZ: `M`, o fecho de von Neumann das isometrias de Cuntz na representação
>     GNS do estado KMS, é um fator; o grupo de calibre `U_t` é unitário, fixa o vácuo e implementa
>     `S_b ↦ 2^{it} S_b`; o seu espectro pontual é `{2ᵏ}` e `U_{2π/ln 2} = 1`. Que o único
>     `0 < q < 1` que gera esse espectro é `q = 1/2` está em `o_invariante_de_connes`, fora desta
>     conjunção.

```lean
theorem o_fator_de_cuntz :
    ((M : Set (HGNS →L[ℂ] HGNS)) ∩ (M.commutant : Set (HGNS →L[ℂ] HGNS)) =
      Set.range (fun c : ℂ => c • (1 : HGNS →L[ℂ] HGNS))) ∧
    U 0 = 1 ∧ (∀ s t : ℝ, U s * U t = U (s + t)) ∧ (∀ t : ℝ, star (U t) = U (-t)) ∧
    (∀ t : ℝ, U t vacuo = vacuo) ∧ (∀ (t : ℝ) (b : Bool), U t * S b = cal t • (S b * U t)) ∧
    (∀ x : ℝ, 0 < x →
      ((∃ ξ : HGNS, ξ ≠ 0 ∧
          ∀ t : ℝ, U t ξ = Complex.exp (((t * Real.log x : ℝ) : ℂ) * Complex.I) • ξ) ↔
        ∃ k : ℤ, x = 2 ^ k)) ∧
    U (2 * Real.pi / Real.log 2) = 1 := …
```

