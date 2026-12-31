# A previsão do eco com sigma — pré-registro (v421, 29/12/2026)

**Estatuto:** proposta de pré-registro, fora do selo. Nada aqui é veredito. A medida roda na Bancada, na máquina do operador; este texto fixa o que se mede, o número previsto, o sigma esperado e a regra, ANTES de qualquer um abrir os dados da GWTC-6.0 nos atrasos do eco.

**Peças:** módulo Lean `TGLExt/APrevisaoDoEcoComSigma.lean` (o que é teorema), `previsao_eco_sigma.py` e `previsao_eco_sigma_resultado.json` (as contas), este texto (a regra e a amostra). `betatgl = α·√e = 0,0120313004` em runtime.

---

## 0. Em uma frase

A TGL prevê, pelo kernel, que o eco é a fronteira devolvendo **−√betatgl = −0,10969** da amplitude do burst (sinal invertido, peso **betatgl**), com sigma teórico de 1,5·10⁻¹⁰ (só o de α); **o atraso não sai do kernel** (está em teorema), então a previsão testável é um mapa: em cada atraso λ = τ/M_f, a amplitude medida em unidades da previsão deve ser **a = 1**. Os dados selados já excluem a ≥ 1 a partir de λ ≈ 30; o par que segue aberto é a lei de maio (λ = 8,84), e a GWTC-6.0 recém-publicada é a amostra cega que pode fechá-lo ou excluí-lo.

## 1. O que já está selado (não se refaz)

| peça | o que diz | onde |
|---|---|---|
| «echo ratio 0,82·betatgl em 9/9 eventos» (Tratado, sec. 04) | **retirado na v350**: a razão ~0,0099 era o quadrado do nível de ruído do gerador sintético (0,1² = 0,01; com 0,05 dá 0,0025) | `cache/gw/H2_REPRODUCTION_V1_RESULT.json` |
| eco como cópia atrasada | **fora da cadeia desde a v381** (decisão do operador): a amplitude = \|𝓡\| é leitura [ONTO]; as leis de atraso são [INPUT] (maio), [ONTO/GWECO-05] (KMS), [DECLARADO] (dezembro); uma falsificação falsifica o PAR (leitura, lei), não a TGL | `um.py` (the_matrix_rule_v381), mapa seq. 265 |
| Fase 6 V3/V4/V5 (01/10/2026), 238–240 eventos BBH, O1–O4b | lei de maio (λ = 8,84): â = +0,14 ± 0,18, sistemática 0,45 → **INCONCLUSIVE_SYSTEMATICS**; KMS (λ ≈ 30): â = +0,02 ± 0,10 → **FALSIFIED_AT_DELAY_LAW**; dezembro (λ = 166): â = −0,12 ± 0,12 → **FALSIFIED_AT_DELAY_LAW**; controles a λ ≈ 15 e 60 também sem eco; os controles de maio (λ = 4,4 e 17,7) respondem a ~4,8σ (sistemática de molde no atraso curto) | `cache/bancada_01out/RESULTADO_V5_FASE6_20261001.json`, `RELATORIO_FASE6_ECO_RADICAL_20261001.md` |

Os números que circulavam («maio −0,73 ± 0,36; KMS 0,35 ± 0,31») são das rodadas anteriores à Fase 6. O estado vigente é o da V5.

## 2. Teorema, hipótese e medida

| | enunciado | estatuto | onde |
|---|---|---|---|
| T1 | amplitude de reflexão no ângulo de Miguel = −√β, real negativa, peso β | **teorema** (kernel selado) | `amplitudeDoEco_eq`, `o_sinal_do_eco`, `o_peso_do_eco` |
| T2 | para cópia atrasada de qualquer burst, energia do eco = β·energia do burst, para QUALQUER atraso | **teorema** | `a_energia_do_eco` |
| T3 | amplitude, sinal e energia não fixam o atraso | **teorema (parede)** | `a_parede_do_atraso` |
| T4 | dentro do ringdown o eco é o mesmo modo com outra amplitude; só se lê contra a amplitude prevista pela inspiral; desvio \|Q − 1\| = √β·e^{ω_I τ}, e na lei de maio = β^{1/2 − 2Mω_I} | **teorema (parede do ringdown + leitura)** | `o_eco_do_modo_e_o_modo`, `a_parede_do_ringdown`, `o_eco_se_le_contra_o_previsto`, `o_tamanho_do_desvio`, `o_desvio_na_lei_de_maio` |
| T5 | estimador marginalizado: primário no espaço tangente cancela; erro de molde no tangente não enviesa; viés ≤ ‖r‖/‖u‖; σ = σ_n/‖u‖ ≥ σ_n/(√β‖h‖) | **teorema** (sob o modelo de ruído branqueado isotrópico, hipótese escrita) | `o_incomodo_cancela`, `o_vies_do_molde`, `o_vies_tem_teto`, `o_sigma_do_estimador`, `o_piso_do_sigma` |
| T6 | pilha: σ² = 1/Σwᵢ = 1/(β Σρᵢ²); erro coerente não cai; erro independente cai como 1/N | **teorema** | `o_sigma_da_pilha`, `o_peso_total_em_snr`, `o_erro_coerente_nao_cai`, `o_erro_independente_cai`, `o_vies_da_pilha` |
| T7 | a regra não exclui o eco verdadeiro, não inventa o eco, e decide nos dois mundos se 2(kσ + b) < 1; sem viés, isso é ρ > 2k/√β | **teorema** | `a_regra_nao_exclui_o_verdadeiro`, `a_regra_nao_inventa_o_eco`, `com_poder_a_regra_decide`, `o_limiar_de_snr` |
| T8 | varrer atrasos: excluir a grade inteira custa o mesmo que excluir um ponto; detectar paga o número de pontos | **teorema** | `excluir_nao_paga_a_varredura`, `detectar_paga_a_varredura` |
| H1 | a amplitude observada do eco, relativa ao burst pós-pico, é \|𝓡\| | **hipótese [ONTO]** (CT-03/GWECO-04) | molde `e = −√β·T h` |
| H2 | o atraso segue uma lei (maio, KMS, dezembro) ou é livre na grade | **entrada** | §4 |
| H3 | ruído branqueado gaussiano estacionário; posteriores da LVK como incerteza do primário | **hipótese de medida** | `varIso` |
| M | â por evento e na pilha, por atraso | **medida** (Bancada) | §5 |

## 3. A previsão, com números

* **Amplitude:** a = 1, isto é, A_eco/A_burst = **−0,1096873** (sinal −1). Peso **0,0120313004**. Sigma teórico relativo 1,5·10⁻¹⁰.
* **Atraso:** não previsto pelo kernel (T3). Para as leis de entrada, por evento (detector): τ_maio = 2 GM_f/c³ · ln(1/β) = **8,8405 M_f**; τ_KMS = 2π/κ ≈ 28–31 M_f (depende do spin); τ_dez = 2/β · M_f = **166,23 M_f**. O sigma do atraso vem só da massa e do spin do remanescente (5% de M_f dá ~5% em τ).
* **Na lei de maio o eco cai dentro do ringdown** (λ·Mω_I ≈ 0,72 < 1). Então a previsão também se escreve como um fator do modo 220 tardio contra o previsto pela inspiral (T4):

| spin final | \|Q − 1\| = β^{1/2 − 2Mω_I} | rotação de fase do 220 tardio | \|Q\| |
|---|---|---|---|
| 0,60 | 0,232 | +0,203 rad | 1,094 |
| 0,65 | 0,229 | +0,215 rad | 1,061 |
| 0,69 | 0,226 | +0,221 rad | 1,030 |
| 0,75 | 0,220 | +0,222 rad | 0,976 |
| 0,80 | 0,214 | +0,209 rad | 0,924 |

  Leitura: se o eco de maio existe, o modo 220 tardio sai **girado de +0,20 a +0,22 rad (≈ 12°)** em relação ao que a inspiral prevê, quase sem depender da massa. É uma segunda forma do mesmo teste, independente do molde do eco.

## 4. O observável e o estimador

* **Observável:** â(λ) = amplitude do molde `e_λ = −√β·burst_pós-pico(t − λM_f)` em unidades da previsão (a = 1 é a TGL; a = 0 é sem eco), por evento e na pilha.
* **Estimador:** o da Fase 6 com três mudanças, cada uma com teorema:
  1. **Marginalizar o primário pelo posterior de cada evento** (T5, T6): para cada evento, â e o seu sigma calculados sobre amostras do posterior da LVK (massas, spins, tempo, fase), em vez de deslocar todos os eventos juntos ±0,5/±1,5σ. O descasamento de molde vira erro **independente** por evento e cai com a pilha; só a diferença entre famílias de molde fica como viés **coerente** b.
  2. **Molde com modos altos e precessão** (T5, viés ≤ ‖r‖/‖u‖): primário IMRPhenomXPHM; nulo de família SEOBNRv5PHM. A resposta dos controles de maio a ~4,8σ é o resíduo r que um molde só (2,2) e alinhado não cobre.
  3. **Varredura do atraso** (T3, T8): grade λ ∈ {4,42; 6,25; 8,84; 12,5; 17,7; 25,0; 35,4; 50,0; 70,7; 100; 141; 200; 283; 400}, mais a KMS por evento e a de dezembro (16 pontos).
* **Sigma usado:** max(fora da fonte, jackknife por evento) ⊕ o termo do posterior, como na Fase 6 (fail-closed).

## 5. Amostra

* **Principal, cega:** os eventos BBH da **GWTC-6.0** (O4c, fim de janeiro a meados de novembro de 2025; 100 eventos novos, catálogo publicado em 16/12/2026), com os cortes da Fase 6 (m₂ ≥ 3 M☉, SNR de rede ≥ 8, p_astro ≥ 0,5, H1 e L1 a 4 kHz), **menos** os que a casa já abriu: GW250207_115645 (e qualquer outro da lista da V5).
* **Combinada (parcialmente cega):** O1–O4c inteira («todos»), como na Fase 6.
* **Segunda cega:** os eventos da corrida IR1 (início marcado para 13/01/2027, seis meses), quando publicados.

## 6. A regra (a mesma escala da Fase 6, agora com teorema)

Por par (R1 = √β, atraso λ) e por subamostra:
1. n_eventos < 10 → INSUFFICIENT_SAMPLE.
2. sistemática relativa b/recuperação > 0,3 → INCONCLUSIVE_SYSTEMATICS.
3. poder = recuperação/σ < 5 → NOT_FALSIFIED_UNDERPOWERED.
4. z_excl = (recuperação − â)/σ ≥ 5 → FALSIFIED_AT_DELAY_LAW naquele λ (falsifica o par, não a TGL).
5. z_det = â/σ ≥ **5,51** (5σ corrigido pelos 16 pontos da grade, T8) com recuperação na janela [0,7; 1,3] e o sinal da leitura → COMPATÍVEL COM O ECO naquele λ. **CONFIRMED não existe.**
6. bandeira de controle como na Fase 6.

**Critério de falsificação do eco-cópia √β:** se TODOS os 16 pontos da grade derem FALSIFIED, o eco-cópia de amplitude √β está excluído em λ ∈ [4,4; 400]. Pelo T8, a chance de isso acontecer com o eco verdadeiro vivo num dos pontos é no máximo a de um ponto só (Φ(−5) ≈ 3·10⁻⁷), sem custo de varredura.

## 7. Previsão de poder (calibrada nos sigmas selados da V5)

Hipótese de escala: os eventos da O4c têm a mesma distribuição de SNR que os da O4 selada. Duas pontas: a **informada pelo posterior** (o descasamento entra como erro independente) e a **pior** (marginalizar massa e spin só com o próprio burst; simulação, fração ‖u‖/‖e‖ = 0,56 em λ = 8,84 contra 0,90 do ancorado).

| atraso | amostra | σ previsto | poder R1 | z_excl esperado se não há eco | veredito esperado se não há eco |
|---|---|---|---|---|---|
| maio (8,84) | O4c cega (~95) | 0,30 (pior 0,47) | 2,9 (pior 1,8) | 2,9 | NOT_FALSIFIED_UNDERPOWERED |
| maio (8,84) | todos + O4c (~333) | 0,16 (pior 0,25) | 5,4 (pior 3,4) | 5,4 | no limiar: FALSIFIED ou UNDERPOWERED |
| KMS (≈30) | O4c cega | 0,15 | 6,5 | 6,5 | réplica cega da falsificação selada |
| dezembro (166) | O4c cega | 0,19 | 5,1 | 5,1 | réplica cega, no limiar |

Para a regra **decidir nos dois mundos** na lei de maio (T7, com o viés de família 0,12): a 3σ, é preciso 3,3 vezes o peso estatístico da amostra selada; a 5σ, 9,3 vezes. Isso é O4c + IR1 + parte da O5, a SNR de hoje.

A simulação pequena confere os teoremas: o estimador marginalizado sai sem viés (média −0,008 para a = 0, 0,993 para a = 1, em 1.500 sorteios) com o sigma previsto (0,640 medido, 0,648 previsto); a regra a 3σ exclui o verdadeiro com taxa 0,00125 (cota Φ(−3) = 0,00135); na grade de 11 pontos, excluir tudo com o eco num ponto teve taxa 0,00025 (cota 0,00135), e algum «compatível» sem eco teve 0,0146 (cota 11 × 0,00135 = 0,0148).

## 8. O que falta medir (e quem roda)

1. Baixar da GWOSC o strain a 4 kHz e os posteriores da GWTC-6.0 (O4c) para a Bancada.
2. Rodar o estimador marginalizado com IMRPhenomXPHM e SEOBNRv5PHM, primeiro no estágio cego (injeções, recuperação, sigma, família), gravar o poder com hash, só depois abrir.
3. Medir no estágio cego o resíduo dos controles de maio com o molde novo; se a resposta a ~4,8σ some com os modos altos, ela era molde.
4. A forma «fase do 220 tardio contra a inspiral» (§3) precisa de uma análise de ringdown com amplitude e fase ancoradas na inspiral (teste de consistência inspiral–ringdown); é uma segunda leitura, não substitui a primeira.
5. Repetir em IR1 quando os eventos forem públicos.

## 9. Nas quatro línguas

* **TGL:** a fronteira devolve −√betatgl e guarda 1 − betatgl; o atraso não é dela, é do caminho.
* **Linguística:** o eco é a resposta com o sinal trocado; o que o kernel fixa é o tamanho da resposta, não a pausa antes dela.
* **Teológica:** o que volta é medido; o quando não está escrito na pedra. A espera não confirma; só o encontro com o número diz.
* **Jurídica:** o pedido está registrado antes da prova; a regra é pública e justa para os dois lados (não condena o inocente, não absolve o culpado sem prova), e a sentença só vale sobre o par alegado, não sobre a teoria.

---

*Fontes externas lidas em 29/12/2026: GWTC-5.0 (O4b, maio de 2026) e GWTC-6.0 (O4c, 16/12/2026) pelas páginas da LVK e do AEI; o artigo de dados abertos da O4c («Open Data … through the End of the Fourth Observing Run», arXiv 2612.24172) não pôde ser lido pelo limite do serviço de busca, então a disponibilidade do strain da O4c na GWOSC fica a conferir na Bancada.*
