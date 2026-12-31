# Quanto precisa subir para sair de semDescida?

**[REAL · Python]** A fórmula tem 24 cláusulas, 72 lados e 48 palavras válidas entre 4.096. Em cada passo fazemos `enxuga (morre i f)` até a fórmula vazia ou uma cláusula vazia. **A ordem 3, 4, 6, 1, 7, 0, 2, 5, 8, 9**, na numeração Lean, minimiza os quatro picos simultaneamente. As letras restantes desaparecem. A volta escolhe verdadeiro quando alguma cauda positiva falha e falso no caso restante. Obteve doze falsos, conferidos na entrada. Doze verdadeiros também servem.

| Medida do passo | Menor primeiro passo | Pico mínimo global | Prefixos abaixo do pico | Escolhas conferidas |
|---|---:|---:|---:|---:|
| Cláusulas após enxugar | 25 | 25 | 1 | 12 |
| Lados após enxugar | 80 | 88 | 16 | 173 |
| Cláusulas antes de enxugar | 27 | 33 | 145 | 1.399 |
| Lados antes de enxugar | 87 | 141 | 453 | 4.180 |

**[DERIVED] Certificado.** A busca prioriza o menor pico acumulado. Para cada coluna de custo, o recibo guarda a raiz e todos os prefixos cujo pico é estritamente inferior ao proposto, com os custos dos filhos em ordem de letra viva. [Outro verificador](verify.py) recalcula os filhos por conjuntos, exige cada filho admissível na árvore e exclui terminais. Uma letra ausente só repete o estado. Assim, nenhuma ordem mais barata termina. O caminho acima atinge os limites. Retirar um prefixo de cada certificado provocou quatro recusas.

**[REAL] Custo da escolha.** A trajetória usa 103 pares. As cláusulas após enxugar são 24, 25, 25, 23, 22, 17, 11, 8, 4, 1, 0. O relógio que soma esses tamanhos dá 160. Contando a entrada e as saídas brutas dá 224. Separadamente, as quatro buscas exatas e a procura conjunta sondaram 6.379 movimentos e geraram 190.462 pares, fora verificação e controles. O guloso que minimiza o perfil imediato na ordem da tabela, aceitando subida, sonda 75 movimentos e 1.006 pares. Também atinge 25 e 88 após enxugar e soma 153 cláusulas, mas antes de enxugar chega a 40 e 209. Pico, soma e trabalho de escolha são medidas distintas.

## Uma família sem descida inicial

**[DERIVED]** Para k ≥ 1 cópias com letras disjuntas, os quatro picos mínimos são **24k+1, 72k+16, 24k+9 e 72k+69**, respectivamente. Sem cláusula vazia ou letra comum não há subsunção ou resolução cruzada. O verificador exige que, em cada prefixo abaixo do pico, o custo limpo local na mesma unidade continue ao menos no valor de entrada. Até o primeiro bloco atingir o pico local, cada outro bloco ainda custa pelo menos a entrada. Isso dá o limite inferior mesmo intercalando blocos. Repetir a ordem acima bloco a bloco atinge os quatro limites. O relógio limpo é 160k + 120k(k−1), com 103k pares na execução. Cada passo inicial aumenta o peso para todo k. A ordem se escreve diretamente para esta família indexada.

**[REAL]** Repetição conferida para k em {1, 2, 3, 5, 8}. Nos controles, 512 CNF de duas letras e 250 sorteadas deram 197 SAT e 565 UNSAT, com 8.782 fibras de projeção e 5.260 de nominação verificadas. Para uma única adição inicial `f ++ nomeia 12 D`, todas as 301 escolhas de D sem repetição, até dois lados inclusive opostos, já excedem 24 cláusulas. Sob teto de 87 lados nenhuma ordem posterior termina. Ao reencontrar a entrada, reutiliza-se o certificado de 87. **[OPEN]** Ficam em aberto outras nominações e a escolha polinomial para toda CNF.

[Operações](operations.py) e [recibo](check.json) com metadados das fontes do PR e da dependência local `OFechoTruncado.lean`. Execute `python -B check.py` para reproduzir o JSON e `python -B verify.py` para conferir os certificados gravados, com asserções habilitadas. A verificação é computacional em Python.
