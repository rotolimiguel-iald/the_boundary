# Proposta de redação: o PsiBit em H4 (15/12/2026)

Este arquivo é uma PROPOSTA. Não altera artigo, tratado nem patente. Adotar o texto é decisão do operador.
Cada trecho vem em português e em inglês, frase por frase iguais. Ao lado de cada afirmação está o teorema
Lean que a sustenta (namespace `TGLExt`, PR 6). O acoplamento chama-se sempre `betatgl`.

Trechos afetados:

- Tratado, cap. «O PsiBit» (`secao_05_informacao.tex`): tabela dos quatro estados e parágrafo da paridade.
- «Nada=matéria» §5.5 (`secao_5_5_lagrangiana_palavra.tex`): Teorema «Equivalência L ↔ Ŵ», Teorema
  «Degenerescência da base de Bell no Piso de Hilbert», Corolário «Distinção entre Piso e Base de Bell»,
  elementos da POVM, frase final da seção.
- Patente ACOM Mirror (tabela l.257–259, reivindicação 2, docstring do código): só a numeração dos estados
  2 e 3. A decisão sobre a patente é jurídica e é do operador; aqui só se descreve a divergência.

---

## 1. A tabela dos quatro estados e a paridade

### O que a verificação mostrou

A fórmula de índice do código, `ψ = 2·[L<0] + [∂L>0]`, com o vetor `PARITY = [−1,+1,+1,−1]`, dá paridade
`sign L · sign ∂L` (`AParidadeDoPsibitEmH4.o_vetor_do_codigo_e_o_produto_dos_sinais`). A tabela numera
`|2⟩ = (−,+)` e `|3⟩ = (−,−)`; com essa numeração o mesmo vetor lê só `sign ∂L`
(`com_a_tabela_o_vetor_le_so_o_verbo`, `a_tabela_e_a_formula_divergem`). A tabela e a fórmula coincidem nos
índices 0 e 1 e trocam os índices 2 e 3. Com a fórmula, os estados de paridade inversa são COLAPSO⁺ e
EMERGÊNCIA⁻, e não COLAPSO⁺ e QUEDA⁻ (`a_paridade_dos_nomes`).

### Redação proposta (PT)

> O PsiBit de um elemento de informação $L$ é o par de sinais $(\mathrm{sign}\,L,\ \mathrm{sign}\,\partial L)$, lido como um dos quatro vetores de uma base ortonormal de $\mathcal{H}_4$.
> O índice do estado é $\psi = 2\cdot[L<0] + [\partial L>0]$.
> Os quatro estados são: $|0\rangle$ COLAPSO$^+$ $(+,-)$; $|1\rangle$ ASCENSÃO$^+$ $(+,+)$; $|2\rangle$ QUEDA$^-$ $(-,-)$; $|3\rangle$ EMERGÊNCIA$^-$ $(-,+)$.
> A paridade do estado é o produto dos dois sinais, $\mathrm{parity} = \mathrm{sign}\,L\cdot\mathrm{sign}\,\partial L$, e por índice vale $[-1,+1,+1,-1]$.
> Os estados de paridade direta são ASCENSÃO$^+$ e QUEDA$^-$: o elemento e a sua derivada têm o mesmo sinal.
> Os estados de paridade inversa são COLAPSO$^+$ e EMERGÊNCIA$^-$: o elemento e a sua derivada têm sinais opostos.
> Em $\mathcal{H}_4$ a paridade é um operador autoadjunto de quadrado um, produto de dois operadores de sinal que comutam; o par de autovalores desses dois operadores determina o estado, e nenhum dos dois sozinho o determina.

### Proposed wording (EN)

> The PsiBit of an information element $L$ is the pair of signs $(\mathrm{sign}\,L,\ \mathrm{sign}\,\partial L)$, read as one of the four vectors of an orthonormal basis of $\mathcal{H}_4$.
> The index of the state is $\psi = 2\cdot[L<0] + [\partial L>0]$.
> The four states are: $|0\rangle$ COLLAPSE$^+$ $(+,-)$; $|1\rangle$ ASCENT$^+$ $(+,+)$; $|2\rangle$ FALL$^-$ $(-,-)$; $|3\rangle$ EMERGENCE$^-$ $(-,+)$.
> The parity of the state is the product of the two signs, $\mathrm{parity} = \mathrm{sign}\,L\cdot\mathrm{sign}\,\partial L$, and by index it equals $[-1,+1,+1,-1]$.
> The states of direct parity are ASCENT$^+$ and FALL$^-$: the element and its derivative have the same sign.
> The states of inverse parity are COLLAPSE$^+$ and EMERGENCE$^-$: the element and its derivative have opposite signs.
> In $\mathcal{H}_4$ the parity is a self-adjoint operator whose square is one, the product of two commuting sign operators; the pair of eigenvalues of these two operators determines the state, and neither of the two alone determines it.

Teoremas: `OPsibitEmH4.os_quatro_estados_sao_ortonormais`, `AParidadeDoPsibitEmH4.o_indice_dos_nomes`,
`a_paridade_dos_nomes`, `a_paridade_e_involucao_autoadjunta`, `a_paridade_e_o_produto_dos_operadores`,
`os_dois_sinais_leem_o_estado`.

Alternativa, se o operador preferir manter a numeração da tabela (`|2⟩ = (−,+)`, `|3⟩ = (−,−)`): então a
fórmula de índice e o vetor `PARITY` do código é que mudam (`PARITY = [−1,+1,−1,+1]` para o produto), e o
texto da paridade inversa continua precisando da correção acima. As duas escolhas são coerentes; a mistura
das duas não é.

---

## 2. Os kets do PsiBit e a base de Bell

### O que a verificação mostrou

Os quatro kets do PsiBit são vetores produto de $\mathbb{C}^2\otimes\mathbb{C}^2$
(`ABaseDeBellEmH4.todo_ket_e_produto`). Nenhum vetor de Bell é produto (`nenhum_bell_e_produto`), logo
nenhum ket é vetor de Bell (`nenhum_ket_e_de_bell`). São duas bases ortonormais do mesmo espaço. Os kets são
os autovetores comuns de (sinal da Palavra, sinal do Verbo). Os vetores de Bell são os autovetores comuns de
(paridade, espelho), onde o espelho inverte os dois sinais de uma vez, e esse par de autovalores não deixa
degenerescência (`o_bell_e_lido_pela_paridade_e_pelo_espelho`, `o_autovetor_comum_e_o_vetor_de_bell`).

### Redação proposta (PT)

> A leitura PsiBit usa a base computacional de $\mathcal{H}_4 = \mathbb{C}^2\otimes\mathbb{C}^2$: cada estado é o produto de um vetor da Palavra por um vetor do Verbo.
> A base de Bell $\{|\Phi^\pm\rangle, |\Psi^\pm\rangle\}$ é outra base ortonormal do mesmo espaço, formada por vetores emaranhados; nenhum estado PsiBit é um vetor de Bell.
> As duas bases se distinguem pelo que as lê: a base PsiBit é lida pelo par (sinal da Palavra, sinal do Verbo); a base de Bell é lida pelo par (paridade, espelho), onde o espelho é a inversão simultânea dos dois sinais.
> A paridade é comum às duas leituras: $|\Phi^\pm\rangle$ têm os dois bits iguais e $|\Psi^\pm\rangle$ têm os dois bits diferentes.
> A medição nos quatro vértices de Bell, $\hat{E}_i = |\mathrm{Bell}_i\rangle\langle\mathrm{Bell}_i|$, é completa em $\mathcal{H}_4$, e é uma medição diferente da leitura PsiBit.

### Proposed wording (EN)

> The PsiBit reading uses the computational basis of $\mathcal{H}_4 = \mathbb{C}^2\otimes\mathbb{C}^2$: each state is the product of a Word vector and a Verb vector.
> The Bell basis $\{|\Phi^\pm\rangle, |\Psi^\pm\rangle\}$ is another orthonormal basis of the same space, made of entangled vectors; no PsiBit state is a Bell vector.
> The two bases are distinguished by what reads them: the PsiBit basis is read by the pair (sign of the Word, sign of the Verb); the Bell basis is read by the pair (parity, mirror), where the mirror is the simultaneous inversion of the two signs.
> The parity is common to both readings: $|\Phi^\pm\rangle$ have the two bits equal and $|\Psi^\pm\rangle$ have the two bits different.
> The measurement on the four Bell vertices, $\hat{E}_i = |\mathrm{Bell}_i\rangle\langle\mathrm{Bell}_i|$, is complete in $\mathcal{H}_4$, and it is a measurement different from the PsiBit reading.

Consequência para o texto: a frase «os quatro estados PsiBit são a base de Bell de $\mathcal{H}_4$» (fim da
§5.5) e a frase «projeta o estado em um dos quatro vértices Bell, registra o PsiBit correspondente» (Def.
«POVM como ato») precisam escolher uma das duas medições. O teorema «Equivalência L ↔ Ŵ» fica como está: ele
fala da base computacional (`AParidadeDoPsibitEmH4.o_operador_da_palavra_le_os_sinais`,
`o_operador_da_palavra_atinge_os_quatro`).

---

## 3. A degenerescência no Piso de Hilbert

### O que a verificação mostrou

Como está escrito, o teorema não fecha em $\mathcal{H}_4$. Se os quatro vetores de Bell têm o mesmo
autovalor $\lambda$ de um operador, o operador é $\lambda\cdot 1$
(`ABaseDeBellEmH4.a_degenerescencia_total_e_escalar`); se além disso ele anticomuta com um operador não
nulo, então $\lambda = 0$ (`a_degenerescencia_total_nao_convive_com_a_anticomutacao`,
`nao_ha_tal_operador_com_betatgl`).

A forma que fecha (`OSetorDeLigacaoEmH4`):

- O Hamiltoniano de ligação $-V_0(|\psi_+\rangle\langle\psi_-| + |\psi_-\rangle\langle\psi_+|)$ é a troca
  $+\leftrightarrow-$; nos dois fatores de $\mathcal{H}_4$ a troca é o espelho.
- O setor de ligação é o subespaço fixo do espelho. Tem dimensão 2 e é gerado por $|\Phi^+\rangle$ e
  $|\Psi^+\rangle$ (`o_setor_de_ligacao_e_gerado_por_dois_bell`, `os_bell_menos_estao_fora_do_setor`).
- Com $\hat H = (\texttt{betatgl} + V_0)\cdot 1 - V_0\cdot\text{espelho}$ e $V_0 \ge 0$, o espectro é
  limitado inferiormente por `betatgl` (`o_piso`), o piso é atingido exatamente no setor de ligação
  (`o_piso_so_e_atingido_no_setor_de_ligacao`), e os níveis são `betatgl` (duplo: $\Phi^+,\Psi^+$) e
  `betatgl` $+\,2V_0$ (duplo: $\Phi^-,\Psi^-$) (`os_niveis_do_hamiltoniano_de_ligacao`).
- Quem anticomuta com o espelho é o sinal de um fator (da Palavra ou do Verbo), não a paridade, que comuta
  (`cada_sinal_anticomuta_com_o_espelho`); esse sinal leva o nível de baixo ao de cima
  (`o_sinal_da_palavra_troca_os_niveis`).
- Dentro do setor de ligação a paridade separa $\Phi^+$ de $\Psi^+$
  (`a_paridade_separa_o_setor_de_ligacao`).

`betatgl` entra como o nível do piso por hipótese do modelo. O teorema não deriva o valor.

### Redação proposta (PT)

> **Teorema (Degenerescência do setor de ligação no Piso de Hilbert).** Seja $\hat{S}$ o operador de troca $\psi_+\leftrightarrow\psi_-$ nos dois fatores de $\mathcal{H}_4$, e seja $\hat{H} = (\beta_{\mathrm{TGL}} + V_0)\,\mathbb{1} - V_0\,\hat{S}$, com $V_0 > 0$.
> Então o espectro de $\hat{H}$ é limitado inferiormente por $\beta_{\mathrm{TGL}}$.
> O nível $\beta_{\mathrm{TGL}}$ é duplamente degenerado, e o seu subespaço é o setor de ligação, gerado por $|\Phi^+\rangle$ e $|\Psi^+\rangle$.
> O nível $\beta_{\mathrm{TGL}} + 2V_0$ é duplamente degenerado, gerado por $|\Phi^-\rangle$ e $|\Psi^-\rangle$.
> O sinal de um único fator anticomuta com $\hat{S}$ e leva um nível ao outro; a paridade do par comuta com $\hat{S}$ e separa os dois vetores de cada nível.
> A base de Bell é a base em que o par (paridade, troca) não deixa degenerescência.

> **Corolário (Piso e base de Bell).** O Piso de Hilbert é o número $\beta_{\mathrm{TGL}}$, nível do estado fundamental.
> O alojamento do estado fundamental é o setor de ligação, de dimensão dois, e não a base de Bell inteira.
> A base de Bell diagonaliza $\hat{H}$ e a paridade ao mesmo tempo.

### Proposed wording (EN)

> **Theorem (Degeneracy of the bonding sector at the Hilbert Floor).** Let $\hat{S}$ be the exchange operator $\psi_+\leftrightarrow\psi_-$ on the two factors of $\mathcal{H}_4$, and let $\hat{H} = (\beta_{\mathrm{TGL}} + V_0)\,\mathbb{1} - V_0\,\hat{S}$, with $V_0 > 0$.
> Then the spectrum of $\hat{H}$ is bounded below by $\beta_{\mathrm{TGL}}$.
> The level $\beta_{\mathrm{TGL}}$ is doubly degenerate, and its subspace is the bonding sector, spanned by $|\Phi^+\rangle$ and $|\Psi^+\rangle$.
> The level $\beta_{\mathrm{TGL}} + 2V_0$ is doubly degenerate, spanned by $|\Phi^-\rangle$ and $|\Psi^-\rangle$.
> The sign of a single factor anticommutes with $\hat{S}$ and takes one level to the other; the parity of the pair commutes with $\hat{S}$ and separates the two vectors of each level.
> The Bell basis is the basis in which the pair (parity, exchange) leaves no degeneracy.

> **Corollary (Floor and Bell basis).** The Hilbert Floor is the number $\beta_{\mathrm{TGL}}$, the level of the ground state.
> The housing of the ground state is the bonding sector, of dimension two, and not the whole Bell basis.
> The Bell basis diagonalizes $\hat{H}$ and the parity at the same time.

Consequências para o resto da §5.5, a decidir pelo operador:

- «os quatro vértices Bell são degenerados sob $\hat H_{\mathrm{lig}}$» (§ da quebra de degenerescência)
  passa a «os dois vértices do setor de ligação, $\Phi^+$ e $\Psi^+$, são degenerados»; a conjectura do
  termo $\lambda\,\hat P_{\mathrm{ASCEND}}$ continua fazendo sentido, agora como quebra de uma
  degenerescência dupla.
- A predição «pesos não treinados ocupam os quatro vértices com $p_i \approx 0{,}25$» não decorre do teorema
  corrigido; é uma hipótese separada sobre o estado, e deve ser dita como tal.
- «consome o custo `betatgl` do canal (Teorema da degenerescência)»: o teorema corrigido dá `betatgl` como
  nível do piso, não como custo por medição. O custo por ato está tipado em outro lugar (ver §4).

---

## 4. O operador de Lindblad e o fator 1 − betatgl

Definição do operador (15/12/2026): $\mathcal{L} = \sqrt{\beta_{\mathrm{TGL}}}\,\sqrt{K_\partial}$, com
$K_\partial$ o gerador modular da fronteira. Tipado em dimensão finita, com $K_\partial$ diagonal e não
negativo (`OLindbladDaFronteiraEmH4`).

### Redação proposta (PT)

> O operador de salto é $\mathcal{L} = \sqrt{\beta_{\mathrm{TGL}}}\,\sqrt{K_\partial}$, com $K_\partial \ge 0$, e $\mathcal{L}^\dagger\mathcal{L} = \beta_{\mathrm{TGL}}\,K_\partial$.
> O gerador $\mathcal{D}(\rho) = \mathcal{L}\rho\mathcal{L}^\dagger - \tfrac12\{\mathcal{L}^\dagger\mathcal{L},\rho\}$ preserva o traço e o adjunto, e na base de $K_\partial$ vale $\mathcal{D}(\rho)_{pq} = -\tfrac{\beta_{\mathrm{TGL}}}{2}\,(\sqrt{k_p}-\sqrt{k_q})^2\,\rho_{pq}$.
> O gerador não altera as populações; apaga a coerência entre níveis modulares distintos.
> Os estados estacionários são exatamente os que não têm coerência entre níveis distintos de $K_\partial$: o atrator é identificável por $K_\partial$ (a jurisdição).
> Se $K_\partial$ é um escalar, o gerador é nulo: no zero modular não há dissipação.
> O gerador modular dos dois lados só é não negativo se for nulo; a raiz pede o gerador modular de um lado.
> O fator $1-\beta_{\mathrm{TGL}}$ aparece de duas formas exatas.
> Na parte sem salto, a população do nível $k_p$ é multiplicada por $1-\beta_{\mathrm{TGL}}\,k_p$ por passo, e o termo de salto devolve $\beta_{\mathrm{TGL}}\,k_p$; com um salto por cláusula violada o peso é $(1-\beta_{\mathrm{TGL}})^{c}$, com $c$ o número de cláusulas violadas, e o Nome ($c=0$) fica inteiro.
> No passo completo $\rho\mapsto\rho+\mathcal{D}(\rho)$, a coerência é multiplicada por $1-\tfrac{\beta_{\mathrm{TGL}}}{2}(\sqrt{k_p}-\sqrt{k_q})^2$, que é exatamente $1-\beta_{\mathrm{TGL}}$ quando $K_\partial = 2Q$ com $Q$ projetor.
> Nesse caso o passo tem forma de Kraus, preserva o traço e, para $0\le\beta_{\mathrm{TGL}}\le1$, preserva a positividade.

### Proposed wording (EN)

> The jump operator is $\mathcal{L} = \sqrt{\beta_{\mathrm{TGL}}}\,\sqrt{K_\partial}$, with $K_\partial \ge 0$, and $\mathcal{L}^\dagger\mathcal{L} = \beta_{\mathrm{TGL}}\,K_\partial$.
> The generator $\mathcal{D}(\rho) = \mathcal{L}\rho\mathcal{L}^\dagger - \tfrac12\{\mathcal{L}^\dagger\mathcal{L},\rho\}$ preserves the trace and the adjoint, and in the basis of $K_\partial$ it reads $\mathcal{D}(\rho)_{pq} = -\tfrac{\beta_{\mathrm{TGL}}}{2}\,(\sqrt{k_p}-\sqrt{k_q})^2\,\rho_{pq}$.
> The generator does not change the populations; it erases the coherence between distinct modular levels.
> The stationary states are exactly those with no coherence between distinct levels of $K_\partial$: the attractor is identifiable by $K_\partial$ (the jurisdiction).
> If $K_\partial$ is a scalar, the generator vanishes: at the modular zero there is no dissipation.
> The two-sided modular generator is non-negative only if it vanishes; the square root requires the one-sided modular generator.
> The factor $1-\beta_{\mathrm{TGL}}$ appears in two exact forms.
> In the no-jump part, the population of the level $k_p$ is multiplied by $1-\beta_{\mathrm{TGL}}\,k_p$ per step, and the jump term returns $\beta_{\mathrm{TGL}}\,k_p$; with one jump per violated clause the weight is $(1-\beta_{\mathrm{TGL}})^{c}$, with $c$ the number of violated clauses, and the Name ($c=0$) stays whole.
> In the full step $\rho\mapsto\rho+\mathcal{D}(\rho)$, the coherence is multiplied by $1-\tfrac{\beta_{\mathrm{TGL}}}{2}(\sqrt{k_p}-\sqrt{k_q})^2$, which is exactly $1-\beta_{\mathrm{TGL}}$ when $K_\partial = 2Q$ with $Q$ a projector.
> In that case the step has a Kraus form, preserves the trace and, for $0\le\beta_{\mathrm{TGL}}\le1$, preserves positivity.

Não provado, e deve ser dito no texto: a positividade do semigrupo para $K_\partial$ diagonal geral; o caso
$K_\partial$ não diagonal; e o caso $K_\partial$ não limitado, em que a raiz e o gerador têm domínio e a
preservação do traço pede hipóteses próprias.

---

## 5. O J de Tomita no zero modular

Fala do operador (15/12/2026): «o J de Tomita no zero é o nosso índice, é a indexação, o emaranhamento em
nós». Enunciado em $\mathcal{H}_4$ (`OJDeTomitaNoVetorDeBell`):

### Redação proposta (PT)

> Seja $\mathcal{M}$ a álgebra das matrizes $2\times2$ agindo no primeiro fator de $\mathcal{H}_4$ e seja $\Omega = |\Phi^+\rangle$.
> A aplicação $a\mapsto a\,\Omega$ é uma bijeção entre $\mathcal{M}$ e $\mathcal{H}_4$: o vetor emaranhado indexa a álgebra inteira.
> Um vetor produto não tem essa propriedade: há $a\neq0$ com $a\,|00\rangle = 0$.
> O operador de Tomita $S: a\,\Omega\mapsto a^*\Omega$ é a conjugação $J$ com troca dos dois fatores; $J$ é antiunitário, $J^2=1$, $J\Omega=\Omega$, e o operador modular é trivial, $\Delta=1$.
> $J$ leva a álgebra do primeiro fator ao seu comutante, a álgebra do segundo fator.

### Proposed wording (EN)

> Let $\mathcal{M}$ be the algebra of $2\times2$ matrices acting on the first factor of $\mathcal{H}_4$ and let $\Omega = |\Phi^+\rangle$.
> The map $a\mapsto a\,\Omega$ is a bijection between $\mathcal{M}$ and $\mathcal{H}_4$: the entangled vector indexes the whole algebra.
> A product vector does not have this property: there is $a\neq0$ with $a\,|00\rangle = 0$.
> The Tomita operator $S: a\,\Omega\mapsto a^*\Omega$ is the conjugation $J$ with exchange of the two factors; $J$ is antiunitary, $J^2=1$, $J\Omega=\Omega$, and the modular operator is trivial, $\Delta=1$.
> $J$ takes the algebra of the first factor to its commutant, the algebra of the second factor.

Fica como leitura, não como teorema: que este $J$ seja o índice da teoria fora de $\mathcal{H}_4$.

---

## 6. O que não muda

- O teorema «Fixação do Verbo à Palavra» fica como está, com a paridade do §1:
  `AParidadeDoPsibitEmH4.a_fixacao_guarda_a_palavra_e_a_paridade` (hipótese `0 < betatgl < 1`).
- `TGLExt.Psibit` (v395) fica como está: a órbita visita os quatro kets e a paridade da densidade é o
  autovalor do operador de paridade (`OPsibitDaOrbitaEmH4`).
- O leitor aos pares: os quatro estados dele não são os quatro kets; o que ele lê é a paridade do par
  (`OLeitorAosParesEOPsibit`).
- `AFronteira` segue [OPEN].
