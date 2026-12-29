<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 291 de 484 · reading edition, part 291 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 271.934 a 272.489 do um.py; bytes [59209095, 59285085) da fonte (o original exato desta faixa: `curl -L -r 59209095-59285084 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0290.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0292.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0291.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
271934          'Nome, no máximo 12 de cada 1000 lances não acham, a resposta de k lances (\\texttt{repete}) erra em no máximo uma fração 2\\textsuperscript{$-$6k} '
271935          'das sequências de lances, e numa fórmula sem Nome não erra em nenhuma '
271936          '(\\texttt{a\\_\\allowbreak{}repeticao\\_\\allowbreak{}apaga\\_\\allowbreak{}o\\_\\allowbreak{}erro}, com '
271937          '\\texttt{sem\\_\\allowbreak{}nome\\_\\allowbreak{}nunca\\_\\allowbreak{}erra} e \\texttt{as\\_\\allowbreak{}falhas\\_\\allowbreak{}caem}) [REAL, sob '
271938          'a hipótese dos lances]. Parede: a resposta constante sim acerta 988 de 1000 fórmulas de uma amostra, a resposta constante não acerta 988 de 1000 de '
271939          'outra, e o bit muda entre a fórmula vazia e a cláusula vazia '
271940          '(\\texttt{o\\_\\allowbreak{}acerto\\_\\allowbreak{}medio\\_\\allowbreak{}depende\\_\\allowbreak{}da\\_\\allowbreak{}amostra}) [REAL]: acerto médio, '
271941          'sem dizer em quais fórmulas, não é decisão. Limite: nenhuma máquina de fita é escrita neste módulo, nem para o limiar nem para a repetição, e a '
271942          'escrita do acolchoamento na fita não está tipada; que garantir em tempo polinomial mais de 7/8 das cláusulas nas fórmulas de três lados com Nome já '
271943          'seja NP-difícil (Håstad 2001) e que um procedimento polinomial com moeda que ache o Nome com chance fixa ponha NP em RP são [KNOWN] e não estão '
271944          'tipados no kernel; a pergunta com moeda não é \\texttt{AFronteira}, que pede máquina sem moeda; \\texttt{AFronteira} segue [OPEN].',
271945          '\\end{itemize}',
271946          '\\subsection*{9. A máquina exaustiva e o leitor de cinco pilhas, em passos reais de fita}',
271947          'Os itens abaixo contam passos reais da máquina de fita do Mathlib, não unidades de livro. Cada cota vale para a máquina nomeada e para a codificação '
271948          'da casa.',
271949          '\\begin{itemize}',
271950          '\\item \\textbf{A cota inferior da exaustiva} (módulo \\texttt{Residuo418.ActualSteps}): para a máquina exaustiva fixa, numa fórmula sem Nome, os '
271951          'passos reais são $\\geq$ 2\\textsuperscript{L}, com L o comprimento da codificação (\\texttt{actual\\_\\allowbreak{}lower}, '
271952          '\\texttt{paid\\_\\allowbreak{}lower}) e ficam entre essa cota e o tempo da máquina (\\texttt{actual\\_\\allowbreak{}sandwich}); nenhum polinômio '
271953          'limita essa máquina em todas as fórmulas (\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}clock}); todo decisor polinomial seria outra '
271954          'apresentação (\\texttt{distinct\\_\\allowbreak{}presentation}) [REAL]. A cota é dessa máquina; nada diz de outra máquina, e não refuta '
271955          '\\texttt{AFronteira}.',
271956          '\\item \\textbf{O espaço, as visitas e a mesma entrada} (módulos \\texttt{Residuo418.Space}, \\texttt{Residuo418.Returns}, '
271957          '\\texttt{Residuo418.Meeting}): a exaustiva usa no máximo 2|w| + 1 células de pilha em toda configuração alcançada, inclusive em entrada malformada '
271958          '(\\texttt{space\\_\\allowbreak{}bound}); numa fórmula sem Nome, a lente da zona toma só dois valores e visita a zona 1 ao menos 2\\textsuperscript{L} '
271959          'vezes (\\texttt{two\\_\\allowbreak{}bins}, \\texttt{exponential\\_\\allowbreak{}visits}); na mesma entrada, pilha linear convive com '
271960          '2\\textsuperscript{L} passos (\\texttt{stack\\_\\allowbreak{}and\\_\\allowbreak{}time}), e numa família em que o leitor podado é imediato a exaustiva '
271961          'ainda gasta 2\\textsuperscript{L} (\\texttt{same\\_\\allowbreak{}input}) [REAL]. Espaço linear não dá tempo polinomial.',
271962          '\\item \\textbf{A bacia} (módulo \\texttt{Residuo418.Basin}): \\texttt{AFronteira} equivale a um campo limitado de posições distintas e de visitas '
271963          'por posição, ambos polinomiais (\\texttt{frontier\\_\\allowbreak{}iff}, \\texttt{height\\_\\allowbreak{}iff}); o tempo é o produto do campo pelas '
271964          'visitas (\\texttt{time\\_\\allowbreak{}product}); um bilhete local que separa as visitas dá \\texttt{AFronteira} '
271965          '(\\texttt{local\\_\\allowbreak{}ticket\\_\\allowbreak{}suffices}) [REAL; o último sob o espaço, o tamanho e o bilhete]. As equivalências reescrevem '
271966          '\\texttt{AFronteira}; o bilhete não está construído [OPEN].',
271967          '\\item \\textbf{A máquina de cinco pilhas} (módulos \\texttt{TM2Ativa418.Machine}, \\texttt{TM2Ativa418.Cells}, \\texttt{TM2Ativa418.Survey}, '
271968          '\\texttt{TM2Ativa418.Search}): a máquina de cinco pilhas varre os sinais e o contador só paga acarretos nas posições livres (\\texttt{varredura}, '
271969          '\\texttt{rodada}); o posto do contador é $<$ 2\\textsuperscript{count} (\\texttt{rank\\_\\allowbreak{}lt}); a varredura de preparação monta a tabela '
271970          'em 2L + 1 passos (\\texttt{survey\\_\\allowbreak{}result}); um incremento custa $\\leq$ |d| + 1 passos (\\texttt{carry}), e n candidatos custam n '
271971          'vezes um custo por candidato (\\texttt{search}) [REAL].',
271972          '\\item \\textbf{A capacidade e a massa} (módulos \\texttt{TM2Ativa418.Capacity}, \\texttt{TM2Ativa418.MassBound}): se há Nome, ele está entre as '
271973          'preenchidas da tabela (\\texttt{complete}); os índices mistos são no máximo a raiz inteira de L (\\texttt{capacity}), porque cada índice misto custa '
271974          'dois marcadores e duas cadeias na entrada (\\texttt{mixed\\_\\allowbreak{}weight}) [REAL].',
271975          '\\item \\textbf{O leitor de cinco pilhas} (módulo \\texttt{TM2Ativa418.Reader}): a máquina é um decisor real de \\texttt{decideSAT} no contrato do '
271976          'Mathlib (\\texttt{solver}, \\texttt{execution}), com relógio $\\leq$ 2\\textsuperscript{r}$\\cdot$(6L + 4) + 8L + 10, r a raiz inteira de L '
271977          '(\\texttt{clock\\_\\allowbreak{}upper}) [REAL]. O relógio é subexponencial, não polinomial.',
271978          '\\item \\textbf{A barreira, a família e os gêmeos} (módulos \\texttt{TM2Ativa418.Lower}, \\texttt{TM2Ativa418.Barrier}, \\texttt{TM2Ativa418.Family}, '
271979          '\\texttt{TM2Ativa418.Twins}): a busca longa custa o prefixo inteiro (\\texttt{long\\_\\allowbreak{}search}); numa fórmula sem Nome, '
271980          '2\\textsuperscript{largura} $\\leq$ relógio (\\texttt{clock\\_\\allowbreak{}lower}); na família dos pares contraditórios, nenhum polinômio limita o '
271981          'relógio (\\texttt{no\\_\\allowbreak{}polynomial}), e não há realização de uma transição para esse leitor (\\texttt{no\\_\\allowbreak{}realization}); '
271982          'a família vence todo polinômio (\\texttt{beats}); nos gêmeos com Nome, a ordem do contador custa 2\\textsuperscript{n} '
271983          '(\\texttt{high\\_\\allowbreak{}cost}), e ser satisfazível não ajuda (\\texttt{sat\\_\\allowbreak{}alone\\_\\allowbreak{}loses}) [REAL]. Valem só para '
271984          'esse leitor.',
271985          '\\item \\textbf{Cedo, critério e pontos de controle} (módulos \\texttt{TM2Ativa418.Early}, \\texttt{TM2Ativa418.Criterion}, '
271986          '\\texttt{TM2Ativa418.Checkpoints}, \\texttt{TM2Ativa418.Bench}): o relógio é limitado pelo trabalho até o primeiro acerto '
271987          '(\\texttt{early\\_\\allowbreak{}upper}), e esse acerto cedo é necessário (\\texttt{early\\_\\allowbreak{}necessary}); o salto polinomial equivale ao '
271988          'acerto cedo em polinômio de candidatos (\\texttt{criterion}), e se a primeira atribuição satisfaz, 14L + 14 passos bastam '
271989          '(\\texttt{first\\_\\allowbreak{}success}); com largura logarítmica, o relógio é polinomial e há ponto de controle '
271990          '(\\texttt{bounded\\_\\allowbreak{}ticks}, \\texttt{polynomial\\_\\allowbreak{}checkpoint}) [REAL, sob a largura]; a saída parada coincide com as '
271991          'leituras do psibit (\\texttt{absolute\\_\\allowbreak{}output}, \\texttt{ratio\\_\\allowbreak{}output}) [REAL, sob calibração]. '
271992          '\\texttt{TM2Ativa418.Bench} só define a execução com combustível, sem teorema. O acerto cedo em polinômio não está mostrado em nenhum domínio sem '
271993          'hipótese [OPEN].',
271994          '\\end{itemize}',
271995          '\\subsection*{10. O leitor por camadas, o pareamento e a parede em toda ordem}',
271996          'O leitor por camadas guarda, a cada corte, os registros vivos. Os itens abaixo dizem o que ele decide, o que mede o seu custo e a parede que vale em '
271997          'toda ordem das letras; as unidades são registros e livros; onde a contagem é em passos de fita, o item o diz.',
271998          '\\begin{itemize}',
271999          '\\item \\textbf{O pareamento e a rede protegida} (módulos \\texttt{Pareamento418.Pairing}, \\texttt{Pareamento418.Network}, '
272000          '\\texttt{Pareamento418.Split}): a rede protegida tem tamanho polinomial (\\texttt{network\\_\\allowbreak{}bound}); a palavra a satisfaz se e somente '
272001          'se os dois lados do corte coincidem (\\texttt{exact\\_\\allowbreak{}pair}); o leitor por camadas é correto (\\texttt{sound}), e o livro é limitado '
272002          'por baixo e por cima (\\texttt{ledger\\_\\allowbreak{}lower}, \\texttt{ledger\\_\\allowbreak{}upper}); em toda ordem há um corte mediano que separa t '
272003          'pares (\\texttt{split\\_\\allowbreak{}order}) [REAL; a cota de cima sob uma cota das camadas]. \\texttt{Pareamento418.Network} só define a rede.',
272004          '\\item \\textbf{A parede em toda ordem} (módulo \\texttt{Pareamento418.AllCuts}): para toda renomeação das letras, a rede protegida é satisfazível e '
272005          'há um corte com ao menos 2\\textsuperscript{t} registros e livro $\\geq$ 2$\\cdot$2\\textsuperscript{t} (\\texttt{every\\_\\allowbreak{}order}); a '
272006          'parede vale em toda ordem (\\texttt{pr\\_\\allowbreak{}wall}); nenhum polinômio do tamanho da fórmula limita os restos em alguma ordem lida de cada '
272007          'fórmula: o alvo em alguma ordem é refutado (\\texttt{no\\_\\allowbreak{}order}) [REAL]; para todo polinômio há uma fórmula cujo livro e cujo custo, '
272008          'em toda ordem, o excedem (\\texttt{clock\\_\\allowbreak{}obstruction}) [REAL]. Vale para o leitor por camadas; não refuta \\texttt{AFronteira} nem '
272009          'toca outra máquina.',
272010          '\\item \\textbf{A poda viva e o que ela paga} (módulos \\texttt{Pareamento418.Pruning}, \\texttt{Pareamento418.Pay}): o leitor vivo é o empacotamento '
272011          'do passo iterado (\\texttt{live\\_\\allowbreak{}trace}) e tira só um registro por camada (\\texttt{live\\_\\allowbreak{}count}); na rede protegida há '
272012          'um corte com 2\\textsuperscript{t} registros vivos (\\texttt{pruned\\_\\allowbreak{}cut}); toda máquina de fita que guarda todos os registros vivos '
272013          'de uma vez precisa de mais de p(tamanho) passos numa fórmula, para todo polinômio p e toda ordem (\\texttt{tape\\_\\allowbreak{}wall}) [REAL]. A '
272014          'parede é de quem guarda todos os registros vivos.',
272015          '\\item \\textbf{As guardas de razão e o índice} (módulos \\texttt{Pareamento418.RatioGuard}, \\texttt{Pareamento418.DigitalGuard}, '
272016          '\\texttt{Pareamento418.Integrated}): com uma leitura z a menos de $\\beta$/4 da razão, a guarda decide (\\texttt{ratio\\_\\allowbreak{}correct}) '
272017          'dentro de um prazo da ordem de n ln 2/$\\beta$ (\\texttt{adaptive\\_\\allowbreak{}ratio}); a versão em inteiros decide com registradores de w bits '
272018          '(\\texttt{digital\\_\\allowbreak{}correct}) e quantiza a leitura (\\texttt{quantize}); um índice só decide (\\texttt{one\\_\\allowbreak{}index}), e o '
272019          'primeiro índice que decide coincide com o relógio do pareamento (\\texttt{pairing\\_\\allowbreak{}clock}) [REAL, sob leituras calibradas]. A leitura '
272020          'calibrada é hipótese; o custo de obtê-la não está dado [OPEN].',
272021          '\\item \\textbf{As quatro leituras, a parada física e o primeiro fecho} (módulos \\texttt{Pareamento418.Compare}, '
272022          '\\texttt{Pareamento418.PhysicalStop}, \\texttt{Pareamento418.Tetelestai}): o corte na fita é n com Nome e o tempo de fecho sem Nome '
272023          '(\\texttt{pr\\_\\allowbreak{}cut}), e quatro leituras coincidem (\\texttt{four\\_\\allowbreak{}readings}) [REAL, sob o pagamento dado]; a '
272024          'configuração não muda se e somente se a máquina parou (\\texttt{no\\_\\allowbreak{}change\\_\\allowbreak{}iff\\_\\allowbreak{}halt}), e a saída é '
272025          'verdadeira se e somente se a partição no tempo de parada é $\\geq$ 1 (\\texttt{terminal\\_\\allowbreak{}partition}); o primeiro fecho vem antes do '
272026          'número de nomes da fita (\\texttt{first\\_\\allowbreak{}close}), o veredito é o sinal e a partição (\\texttt{paired\\_\\allowbreak{}reading}), e no '
272027          'leitor de cinco pilhas o custo por observação é 2\\textsuperscript{largura} menos o salto '
272028          '(\\texttt{tape\\_\\allowbreak{}cost\\_\\allowbreak{}per\\_\\allowbreak{}observation}) [REAL]. As partições têm 2\\textsuperscript{n} termos; nenhum '
272029          'desses módulos dá custo polinomial.',
272030          '\\item \\textbf{O corte unário e a lente inteira} (módulos \\texttt{Cota418.CorteUnario}, \\texttt{Cota418.LenteInteira}): com índices em unário, a '
272031          'largura de todo corte cabe na raiz de 2L (\\texttt{width\\_\\allowbreak{}sqrt}), e o leitor residual lê o bit na camada L com relógio $\\leq$ (L + '
272032          '1)(1 + 2\\textsuperscript{s}), s a raiz de 2L (\\texttt{residual\\_\\allowbreak{}clock}, '
272033          '\\texttt{decision\\_\\allowbreak{}and\\_\\allowbreak{}clock}); o contador do leitor gasta no máximo esse orçamento '
272034          '(\\texttt{unary\\_\\allowbreak{}budget}); a imagem inteira da partição é exata (\\texttt{exact\\_\\allowbreak{}image}), o limiar inteiro decide '
272035          '(\\texttt{integer\\_\\allowbreak{}threshold}), e o dígito mais alto é o número de soluções (\\texttt{top\\_\\allowbreak{}digit}) [REAL]. O relógio é '
272036          'subexponencial, não polinomial; calcular a imagem é soma sobre 2\\textsuperscript{n} palavras.',
272037          '\\end{itemize}',
272038          '\\subsection*{11. As guardas, as árvores e o resíduo}',
272039          'Os leitores desta seção decidem pela árvore das guardas: escolhem letras que deixam cláusulas de até dois lados e leem o resto. Cada um é correto '
272040          'para toda fórmula; o custo, em unidades de livro (varreduras, nós, folhas), é polinomial onde uma hipótese nomeada vale e exponencial numa família '
272041          'exibida. Nenhuma dessas unidades é convertida em passos de fita.',
272042          '\\begin{itemize}',
272043          '\\item \\textbf{O par, a árvore e a orientação} (módulos \\texttt{Residuo418.Pair}, \\texttt{Residuo418.Orient}): há Nome se e somente se uma das '
272044          'duas faces fixadas da letra tem Nome (\\texttt{project\\_\\allowbreak{}name}), e a árvore das guardas com folha exata decide (\\texttt{total}) [REAL, '
272045          'sob folha exata]; recolorir cada letra pela primeira ocorrência preserva o Nome (\\texttt{painted\\_\\allowbreak{}name}) e não depende da cor de '
272046          'partida (\\texttt{orient\\_\\allowbreak{}invariant}) [REAL]. A orientação não limita custo.',
272047          '\\item \\textbf{As guardas gulosas, o limite e o livro} (módulos \\texttt{Residuo418.Guard}, \\texttt{Residuo418.Limit}, \\texttt{Residuo418.Fee}): '
272048          'as guardas gulosas deixam a fórmula de dois lados (\\texttt{guards\\_\\allowbreak{}work}) e ficam a no máximo três vezes a menor cobertura '
272049          '(\\texttt{near\\_\\allowbreak{}optimal}); na família difícil, toda cobertura tem ao menos n letras (\\texttt{minimum\\_\\allowbreak{}large}) e o '
272050          'pagamento é $\\geq$ 2\\textsuperscript{n} $-$ 1, para todo preço por folha (\\texttt{guard\\_\\allowbreak{}limit}); o pagamento é limitado pela '
272051          'cobertura, com 2\\textsuperscript{3|h|} folhas (\\texttt{paid}), e é polinomial com cobertura logarítmica (\\texttt{log\\_\\allowbreak{}paid}) [REAL; '
272052          'as cotas de cima sob a cobertura dada]. A cobertura pequena para toda fórmula não está mostrada [OPEN].',
272053          '\\item \\textbf{A listra, o espelho e o caso duro} (módulos \\texttt{Residuo418.Peel}, \\texttt{Residuo418.Mirror}, \\texttt{Residuo418.Cases}): uma '
272054          'atribuição parcial em listra cobre os blocos e remove a parede das guardas na família difícil (\\texttt{peel\\_\\allowbreak{}blocks}); espelhar a '
272055          'polaridade preserva resposta e tamanho, mas a listra fixa erra e o pagamento volta a ser $\\geq$ 2\\textsuperscript{n+1} $-$ 1 '
272056          '(\\texttt{mirrored\\_\\allowbreak{}gap}); na família dura, de tamanho 9n$^2$ + 17n + 36, sem Nome, a regra com orientação e listra paga $\\geq$ '
272057          '2\\textsuperscript{n} $-$ 1 (\\texttt{hard\\_\\allowbreak{}bill}) [REAL]. Cada parede é da regra na sua família.',
272058          '\\item \\textbf{A dobra, a junção e as duas famílias} (módulos \\texttt{Residuo418.Fold}, \\texttt{Residuo418.Join}, \\texttt{Residuo418.Two}, '
272059          '\\texttt{Residuo418.Schedule}): quando as duas faces de uma letra se pareiam, basta ler um filho, e a dobra decide '
272060          '(\\texttt{fold\\_\\allowbreak{}correct}), com conta polinomial se 2\\textsuperscript{profundidade} é polinomial no tamanho '
272061          '(\\texttt{fold\\_\\allowbreak{}polynomial}); a junção funde ramos dominados e decide (\\texttt{project\\_\\allowbreak{}correct}), com n + 1 nós na '
272062          'família dos grupos (\\texttt{projected\\_\\allowbreak{}nodes}); na família pareada a dobra tem n + 1 nós, e na simples 2\\textsuperscript{n+1} $-$ 1 '
272063          '(\\texttt{paired\\_\\allowbreak{}nodes}, \\texttt{plain\\_\\allowbreak{}nodes}); a ordem das guardas sai sozinha nos grupos '
272064          '(\\texttt{automatic\\_\\allowbreak{}order}), e os gêmeos separam n + 1 de 2\\textsuperscript{n+1} $-$ 1 nós (\\texttt{count\\_\\allowbreak{}twins}) '
272065          '[REAL; a cota polinomial sob a profundidade].',
272066          '\\item \\textbf{O prisma, o projetado, o estável e a tabela} (módulos \\texttt{Residuo418.Reader}, \\texttt{Residuo418.Projected}, '
272067          '\\texttt{Residuo418.Stable}, \\texttt{Residuo418.NoTable}): o leitor do prisma decide toda fórmula (\\texttt{decide\\_\\allowbreak{}fold}), com conta '
272068          'limitada por 2\\textsuperscript{profundidade} (\\texttt{prism\\_\\allowbreak{}bound}); o projetado decide toda fórmula sem hipótese '
272069          '(\\texttt{every\\_\\allowbreak{}formula}) e é polinomial sob a profundidade (\\texttt{projected\\_\\allowbreak{}polynomial}); o núcleo orientado e '
272070          'descascado decide (\\texttt{correct}), e na família dura ainda paga $\\geq$ 2\\textsuperscript{n} $-$ 1 (\\texttt{remaining}); o leitor sem tabela '
272071          'decide (\\texttt{reads\\_\\allowbreak{}all}) e remove a parede antiga na família das triplas, em que a rota antiga custava $\\geq$ '
272072          '2\\textsuperscript{n$-$1} (\\texttt{old\\_\\allowbreak{}wall\\_\\allowbreak{}removed}) [REAL; as cotas polinomiais sob a profundidade ou a '
272073          'cobertura]. A profundidade polinomial em geral não está mostrada [OPEN].',
272074          '\\item \\textbf{O corte de posto pequeno} (módulo \\texttt{Residuo418.Cut}): no corte de uma família de dois lados há 2\\textsuperscript{n} linhas '
272075          'distintas (\\texttt{rows\\_\\allowbreak{}distinct}), mas o posto é $\\leq$ n + 1 (\\texttt{small\\_\\allowbreak{}rank}), e a linha máxima basta à '
272076          'projeção existencial (\\texttt{three\\_\\allowbreak{}measures}) [REAL]. Linhas distintas e posto são medidas diferentes do mesmo corte.',
272077          '\\item \\textbf{A cauda e o resíduo que não se lê do tamanho} (módulos \\texttt{Residuo418.Tail}, \\texttt{Residuo418.Quick}): três fórmulas sem '
272078          'Nome, do mesmo tamanho n$^2$ + 6n + 12 e do mesmo custo, têm relógios 1, 3 e 2\\textsuperscript{n+2} $-$ 1 na regra de Boole podada '
272079          '(\\texttt{clocks}, \\texttt{identical\\_\\allowbreak{}cost}); os seus espectros de partição e de cauda são iguais (\\texttt{spectra}, '
272080          '\\texttt{constant\\_\\allowbreak{}spectrum}), e nenhuma função do tamanho e do custo dá o resíduo '
272081          '(\\texttt{residual\\_\\allowbreak{}not\\_\\allowbreak{}determined}) [REAL]. \\texttt{Residuo418.Quick} é uma cópia autônoma, que não importa o '
272082          'kernel: redefine a codificação e a regra podada e repete, sobre essas cópias, os teoremas de \\texttt{Residuo418.Tail} até '
272083          '\\texttt{identical\\_\\allowbreak{}cost}, sem os três últimos.',
272084          '\\item \\textbf{O bloqueio relativo} (módulo \\texttt{Bloqueio418.Relative}): há Nome na união de duas fórmulas se e somente se a cobertura restrita '
272085          'ao domínio da primeira é menor que esse domínio (\\texttt{domain\\_\\allowbreak{}gap}); uma família de peso abaixo da capacidade, com a mesma '
272086          'cobertura, dá uma palavra que satisfaz (\\texttt{build\\_\\allowbreak{}at\\_\\allowbreak{}capacity}) [REAL, sob a família dada]; os produtos '
272087          'independentes são contados (\\texttt{independent\\_\\allowbreak{}count}) [REAL]. A família de peso baixo não está construída em geral [OPEN].',
272088          '\\end{itemize}',
272089          '\\subsection*{12. A eliminação por tabelas, o fecho truncado e as cadeias de mortes}',
272090          'Eliminar uma letra é trocar o seu balde pela tabela projetada na sua fronteira; o fecho por resolução, truncado em largura k, é outra rota para a '
272091          'mesma resposta. Os itens abaixo dizem que cada rota é correta, onde o seu livro é polinomial, e a família em que cada uma paga exponencial. As '
272092          'unidades são as do livro de cada rota; nenhum item converte esse livro em passos de fita.',
272093          '\\begin{itemize}',
272094          '\\item \\textbf{A correção da eliminação} (módulos \\texttt{Existencia418.Local}, \\texttt{Existencia418.Decide}, \\texttt{Existencia418.Tape}, '
272095          '\\texttt{Existencia418.Link}): a coleta projeta o balde da letra na sua fronteira (\\texttt{collect\\_\\allowbreak{}ok}), com 2\\textsuperscript{|s|} '
272096          'linhas por tabela de escopo s (\\texttt{keys\\_\\allowbreak{}count}); a resposta da eliminação é haver atribuição que cumpre toda cláusula '
272097          '(\\texttt{answer\\_\\allowbreak{}iff}), também na leitura em lista de bits (\\texttt{fit}, \\texttt{finite\\_\\allowbreak{}iff}); o bit é '
272098          '\\texttt{decideSAT} (\\texttt{bit\\_\\allowbreak{}on\\_\\allowbreak{}pr}), e o comprimento da entrada na fita é o tamanho unário mais 2 '
272099          '(\\texttt{encoding\\_\\allowbreak{}size}) [REAL]. \\texttt{Existencia418.Execute} e \\texttt{Existencia418.Padded} só definem as tuplas de execução '
272100          '(\\texttt{trial}, \\texttt{compareUniverse}), sem teorema.',
272101          '\\item \\textbf{O livro e as cotas condicionais} (módulos \\texttt{Existencia418.Charge}, \\texttt{Existencia418.Window}, '
272102          '\\texttt{Existencia418.Narrow}, \\texttt{Existencia418.Plan}): o custo é polinomial no volume '
272103          '(\\texttt{polynomial\\_\\allowbreak{}in\\_\\allowbreak{}volume}) e na largura logarítmica (\\texttt{poly\\_\\allowbreak{}if\\_\\allowbreak{}narrow}); '
272104          'com janela w, a eliminação descendente é exata sem hipótese (\\texttt{down\\_\\allowbreak{}exact}) e polinomial quando 2\\textsuperscript{w$-$1} é '
272105          'polinomial no tamanho (\\texttt{log\\_\\allowbreak{}window}); nas famílias alinhadas, a largura é $\\leq$ 2 (\\texttt{width\\_\\allowbreak{}two}), e '
272106          'na cadeia local o volume é $\\leq$ 10n + 1 (\\texttt{same\\_\\allowbreak{}chain}); o esqueleto prevê o volume (\\texttt{forecast}), a escolha entre '
272107          'as duas ordens toma a de menor volume (\\texttt{min\\_\\allowbreak{}volume}), a leitura das duas é exata (\\texttt{both\\_\\allowbreak{}exact}), e '
272108          'com janela estreita o custo pareado é polinomial (\\texttt{paired\\_\\allowbreak{}window}) [REAL; as cotas sob volume, largura ou janela].',
272109          '\\item \\textbf{A parede densa, a de todas as ordens e o roteador} (módulos \\texttt{Existencia418.DenseWall}, \\texttt{Existencia418.AllOrders}, '
272110          '\\texttt{Existencia418.Three}, \\texttt{Existencia418.Route}): na família densa, satisfazível e de dois lados, o custo é $\\geq$ '
272111          '2\\textsuperscript{n$-$1} (\\texttt{dense\\_\\allowbreak{}actual}) para todo primeiro pivô '
272112          '(\\texttt{every\\_\\allowbreak{}first\\_\\allowbreak{}pivot}); se toda dupla de índices coocorre, todo cronograma paga volume $\\geq$ '
272113          '2\\textsuperscript{n$-$1} (\\texttt{all\\_\\allowbreak{}orders}), e o custo pareado também (\\texttt{paired\\_\\allowbreak{}exponential}); a família '
272114          'de largura exatamente 3 paga o mesmo (\\texttt{triples\\_\\allowbreak{}obstruction}); o roteador, que lê o fecho de largura 2 nas fórmulas de dois '
272115          'lados, é correto (\\texttt{route\\_\\allowbreak{}correct}), polinomial nelas (\\texttt{binary\\_\\allowbreak{}polynomial}), e paga $\\geq$ '
272116          '2\\textsuperscript{n$-$1} nas triplas (\\texttt{explicit\\_\\allowbreak{}counterfamily}) [REAL]. São paredes deste algoritmo e deste livro, não cotas '
272117          'para SAT.',
272118          '\\item \\textbf{A cadeia: o fecho com 2\\textsuperscript{n} linhas e a eliminação de volume linear na mesma entrada} (módulos '
272119          '\\texttt{Existencia418.Chain}, \\texttt{Existencia418.ChainCore}, \\texttt{Existencia418.Limits.Chain}, \\texttt{Existencia418.Limits.ChainCore}, '
272120          '\\texttt{Existencia418.Joint}, \\texttt{Existencia418.Reflect}, \\texttt{Existencia418.Transfer}, \\texttt{Existencia418.Latest}): na família da '
272121          'cadeia, satisfazível, o fecho por resolução truncado em largura 2n tem $\\geq$ 2\\textsuperscript{n} linhas distintas depois de n + 1 sucessões '
272122          '(\\texttt{actual\\_\\allowbreak{}round}), e todo livro de implicados que as subsuma tem 2\\textsuperscript{n} primos implicados '
272123          '(\\texttt{exponential}), com pivô máximo e com qualquer pivô; as cópias autônomas dão a mesma família de 2\\textsuperscript{n} primos por injeção '
272124          '(\\texttt{injective\\_\\allowbreak{}prime\\_\\allowbreak{}family}, \\texttt{actual\\_\\allowbreak{}family}) [REAL]. Na mesma entrada '
272125          '(\\texttt{identical\\_\\allowbreak{}input}), a eliminação descendente tem volume $\\leq$ 10n + 1 e custo polinomial (\\texttt{separation}); o espelho '
272126          'dos índices preserva o bit e o custo barato (\\texttt{same\\_\\allowbreak{}bit}, \\texttt{cheap}); a reflexão transfere o volume '
272127          '(\\texttt{active\\_\\allowbreak{}transfer}, \\texttt{planned\\_\\allowbreak{}chain}); com janela logarítmica a eliminação é polinomial '
272128          '(\\texttt{log\\_\\allowbreak{}window\\_\\allowbreak{}on\\_\\allowbreak{}pr}), e a família de pivô máximo separa as duas rotas '
272129          '(\\texttt{maximum\\_\\allowbreak{}pivot\\_\\allowbreak{}separation}) [REAL]. A parede é da enumeração explícita do fecho nesta família; a eliminação '
272130          'a lê com volume linear e custo polinomial, nas unidades do livro.',
272131          '\\item \\textbf{A multiplicidade: suporte pequeno, lista enorme} (módulos \\texttt{Existencia418.Multiplicity}, '
272132          '\\texttt{Existencia418.Pr.Multiplicity}): para duas cláusulas binárias, o fecho truncado em largura 2 tem no máximo 3 linhas distintas '
272133          '(\\texttt{three\\_\\allowbreak{}only}), mas a lista crua tem comprimento $\\geq$ 2\\textsuperscript{m}, m = 2\\textsuperscript{t}, na sucessão t + 2 '
272134          '(\\texttt{raw\\_\\allowbreak{}length}, \\texttt{support\\_\\allowbreak{}and\\_\\allowbreak{}list}), e no prazo do fecho passa de '
272135          '2\\textsuperscript{N}, N = 2\\textsuperscript{26} (\\texttt{at\\_\\allowbreak{}deadline}); com janela w, a decisão sai em um número de rodadas '
272136          'contado (\\texttt{window\\_\\allowbreak{}decision}) [REAL]. Sem a restrição de pivô, a lista também cresce '
272137          '(\\texttt{raw\\_\\allowbreak{}multiplicity}), com suporte $\\leq$ 27 (\\texttt{support\\_\\allowbreak{}and\\_\\allowbreak{}list}) [REAL]. Deduplicar '
272138          'mantém o suporte pequeno; o custo de cada rodada não é passo de fita.',
272139          '\\item \\textbf{O fecho como projeção, em prazo contado} (módulos \\texttt{Existencia418.Limits.ReadDeadline}, \\texttt{Fecho418.ReadPR}, '
272140          '\\texttt{Fecho418.NoCut}): o fecho é projeção idempotente (\\texttt{o\\_\\allowbreak{}fecho\\_\\allowbreak{}e\\_\\allowbreak{}projecao}); a cláusula '
272141          'vazia está no fecho se e somente se não há Nome '
272142          '(\\texttt{a\\_\\allowbreak{}resposta\\_\\allowbreak{}esta\\_\\allowbreak{}no\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo}); a sucessão para '
272143          '(\\texttt{a\\_\\allowbreak{}sucessao\\_\\allowbreak{}para}); o fecho truncado é correto para toda fórmula, largura e sucessão '
272144          '(\\texttt{o\\_\\allowbreak{}fecho\\_\\allowbreak{}truncado\\_\\allowbreak{}e\\_\\allowbreak{}correto}); onde o truncamento não corta, o conjunto '
272145          'saturado sem a vazia tem leitura '
272146          '(\\texttt{o\\_\\allowbreak{}saturado\\_\\allowbreak{}sem\\_\\allowbreak{}vazia\\_\\allowbreak{}tem\\_\\allowbreak{}leitura}) e a resposta está na '
272147          'sucessão (\\texttt{a\\_\\allowbreak{}resposta\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}sucessao}); a resposta sai em prazo contado '
272148          '(\\texttt{a\\_\\allowbreak{}resposta\\_\\allowbreak{}em\\_\\allowbreak{}prazo\\_\\allowbreak{}contado}), e nas cláusulas de até dois lados no passo '
272149          '|f| + (2n + 1)$^2$ + 1 '
272150          '(\\texttt{o\\_\\allowbreak{}triangulo\\_\\allowbreak{}aberto\\_\\allowbreak{}em\\_\\allowbreak{}prazo\\_\\allowbreak{}contado}) [REAL; a completude '
272151          'sob o não corte]. Nas unidades positivas, o não corte exige largura k $\\geq$ n '
272152          '(\\texttt{positive\\_\\allowbreak{}units\\_\\allowbreak{}force\\_\\allowbreak{}width}) [REAL]. \\texttt{Existencia418.Limits.ReadDeadline} repete, no '
272153          'seu espaço de nomes, os enunciados dos seis módulos do fecho já no kernel (\\texttt{OFechoComoProjecao}, \\texttt{OFechoTruncado}, '
272154          '\\texttt{OFechoCompleto}, \\texttt{OFechoInteiro}, \\texttt{OPrazoDoFecho}, \\texttt{ODoisLadosEmPrazo}); \\texttt{Fecho418.ReadPR} e '
272155          '\\texttt{Fecho418.NoCut} repetem parte deles. O prazo é polinomial só para k fixo.',
272156          '\\item \\textbf{Os suportes, o tetraedro, a ponte de paridade e a cobertura} (módulos \\texttt{Fecho418.Supports}, \\texttt{Fecho418.Tetra}, '
272157          '\\texttt{Fecho418.Bridge}, \\texttt{Fecho418.Covered}): sob o não corte, a sucessão das unidades tem ao menos 2\\textsuperscript{m} cláusulas '
272158          'distintas (\\texttt{many\\_\\allowbreak{}supports}); as quatro restrições XOR sobre seis letras não têm Nome (\\texttt{tetra\\_\\allowbreak{}unsat}), '
272159          'toda cláusula do fecho truncado em largura 3 contém uma entrada (\\texttt{invariant}), e a vazia está no fecho, mas em nenhuma sucessão truncada '
272160          '(\\texttt{exact\\_\\allowbreak{}gap}) [REAL]. O certificado de paridade local é correto (\\texttt{signal\\_\\allowbreak{}sound}), vê a vazia onde o '
272161          'fecho truncado não vê (\\texttt{strict\\_\\allowbreak{}gain}), e custa no máximo 13$\\cdot$|f|$^2$ + 5$\\cdot$|f| + 1 '
272162          '(\\texttt{budget\\_\\allowbreak{}bound}) [REAL]; um teste de cobertura finita decide sob as hipóteses de cobertura e limite (\\texttt{decision}, '
272163          '\\texttt{check\\_\\allowbreak{}spec}) [REAL, sob a cobertura]. O certificado de paridade é suficiente, não um decisor geral.',
272164          '\\item \\textbf{O leitor de profundidade limitada, a cadeia de mortes e o meio} (módulos \\texttt{Escolha418.BoundedReader}, '
272165          '\\texttt{Escolha418.Chain}, \\texttt{Escolha418.Relay}): com largura k $\\geq$ n $-$ 1, a vazia está na sucessão n se e somente se não há Nome '
272166          '(\\texttt{empty\\_\\allowbreak{}in\\_\\allowbreak{}depth}), e o leitor que propõe uma palavra e lê o fecho nunca fica sem resposta '
272167          '(\\texttt{complete\\_\\allowbreak{}reader}); na largura 3, uma fórmula dada fica não lida em qualquer número de rodadas '
272168          '(\\texttt{width\\_\\allowbreak{}three\\_\\allowbreak{}still\\_\\allowbreak{}silent}) [REAL]. A cadeia de mortes por qualquer ordem resolve toda '
272169          'entrada (\\texttt{solves}, \\texttt{every\\_\\allowbreak{}input}), com relógio limitado se cada morte cresce pouco '
272170          '(\\texttt{descent\\_\\allowbreak{}clock}), e o transporte composto encurta a conta para |f| + 1 (\\texttt{short\\_\\allowbreak{}account}) [REAL]. Se '
272171          'toda ocupação do meio reduz a cláusulas de até dois lados, a decisão se lê pelo meio '
272172          '(\\texttt{a\\_\\allowbreak{}decisao\\_\\allowbreak{}pelo\\_\\allowbreak{}meio}, '
272173          '\\texttt{o\\_\\allowbreak{}meio\\_\\allowbreak{}que\\_\\allowbreak{}abre\\_\\allowbreak{}os\\_\\allowbreak{}triangulos}), com 2\\textsuperscript{|S|} '
272174          'ocupações (\\texttt{as\\_\\allowbreak{}ocupacoes\\_\\allowbreak{}sao\\_\\allowbreak{}duas\\_\\allowbreak{}a\\_\\allowbreak{}s}); há fórmula com Nome '
272175          'em que toda morte sobe o peso '
272176          '(\\texttt{ha\\_\\allowbreak{}nome\\_\\allowbreak{}onde\\_\\allowbreak{}toda\\_\\allowbreak{}morte\\_\\allowbreak{}sobe\\_\\allowbreak{}o\\_\\allowbreak{}peso}); '
272177          'a morte crua preserva o Nome (\\texttt{death\\_\\allowbreak{}iff}), não volta (\\texttt{no\\_\\allowbreak{}return}) e reduz o suporte '
272178          '(\\texttt{decreases\\_\\allowbreak{}support}) [REAL]. Um meio pequeno para toda fórmula não está mostrado [OPEN].',
272179          '\\item \\textbf{O pico, o volume cru, o prazo linear e o recorte} (módulos \\texttt{Escolha418.Peak}, \\texttt{Escolha418.RawVolume}, '
272180          '\\texttt{Escolha418.LinearDeadline}, \\texttt{Escolha418.Clipped}): eliminar primeiro os índices altos dos seletores deixa $\\geq$ '
272181          '2\\textsuperscript{n} linhas (\\texttt{large\\_\\allowbreak{}cut}), e todo cronograma que começa assim tem relógio $\\geq$ 2\\textsuperscript{n} '
272182          '(\\texttt{original\\_\\allowbreak{}clock\\_\\allowbreak{}lower}), com entrada de tamanho polinomial (\\texttt{growing\\_\\allowbreak{}bill}); numa '
272183          'família sem Nome de tamanho 2i + 16, a lista crua do pivô máximo chega a 2\\textsuperscript{N} linhas, N = 2\\textsuperscript{2i+14} '
272184          '(\\texttt{full\\_\\allowbreak{}run}, \\texttt{actual\\_\\allowbreak{}schedule}) [REAL]. A cauda da partição é $\\leq$ '
272185          '2\\textsuperscript{n}$\\cdot$e\\textsuperscript{$-$s} (\\texttt{tail\\_\\allowbreak{}bound}) e cai abaixo de 1/3 num limiar exato '
272186          '(\\texttt{threshold}); um prazo afim em n basta (\\texttt{affine\\_\\allowbreak{}sufficient}), e uma leitura da soma com erro aditivo $<$ 1/3 decide '
272187          '(\\texttt{deadline\\_\\allowbreak{}reader}); z a menos de 1/3 da partição dá o número de soluções (\\texttt{exact\\_\\allowbreak{}count}), e depois '
272188          'do recorte basta a exatidão do próprio bit (\\texttt{clipped\\_\\allowbreak{}reading}, \\texttt{clipped\\_\\allowbreak{}from\\_\\allowbreak{}bit}), '
272189          'mas recortar antes de descontar pode falhar '
272190          '(\\texttt{clipping\\_\\allowbreak{}before\\_\\allowbreak{}a\\_\\allowbreak{}discount\\_\\allowbreak{}can\\_\\allowbreak{}fail}) [REAL; as decisões '
272191          'sob a leitura dada]. Obter a leitura da soma de 2\\textsuperscript{n} termos segue [OPEN].',
272192          '\\end{itemize}',
272193          '\\subsection*{13. A palavra pela eliminação, a compressão, a paridade e a fatoração}',
272194          'Os itens abaixo dizem como a palavra que satisfaz é entregue pela eliminação, e o tamanho que cada representação explícita (CNF sem auxiliares, soma '
272195          'de interseções, imagem afim) precisa ter. As cotas inferiores desta seção são de representação: valem para a forma explícita nomeada e não para todo '
272196          'procedimento de decisão. Os três itens finais dizem a fórmula na paridade dos pares, o nome próprio e a placa ajustada, que existe por contagem; não '
272197          'são cotas de tempo.',
272198          '\\begin{itemize}',
272199          '\\item \\textbf{O corte de uma letra e a entrega da palavra} (módulos \\texttt{PalavraCNF418.Post}, \\texttt{PalavraCNF418.Delivery}, '
272200          '\\texttt{PalavraCNF418.Wire}, \\texttt{PalavraCNF418.Budget}, \\texttt{PalavraCNF418.Priority}, \\texttt{PalavraCNF418.Check}): a imagem do corte é a '
272201          'projeção existencial na letra (\\texttt{image\\_\\allowbreak{}ok}), e o modelo da imagem se transfere à fórmula (\\texttt{transfer}); cada eliminação '
272202          'preserva o Nome (\\texttt{step\\_\\allowbreak{}sat}), o sinal completo lê o Nome (\\texttt{complete}), e para toda CNF o receptor devolve nada se não '
272203          'há Nome, senão uma palavra que verifica, sem chamar o leitor de SAT (\\texttt{all\\_\\allowbreak{}cnf}); a ida e volta em bits é exata '
272204          '(\\texttt{wire\\_\\allowbreak{}ok}, \\texttt{verified}); o pacote é limitado pelo tamanho mais a massa gerada (\\texttt{total\\_\\allowbreak{}bill}, '
272205          '\\texttt{packet\\_\\allowbreak{}bound}); numa fórmula dada, as duas prioridades entregam palavras diferentes e ambas verificam '
272206          '(\\texttt{two\\_\\allowbreak{}priorities}) [REAL]. \\texttt{PalavraCNF418.Check} só define uma bateria para duas letras. A massa gerada não tem cota '
272207          'polinomial (próximo item).',
272208          '\\item \\textbf{A parede do remetente} (módulos \\texttt{PalavraCNF418.Selectors}, \\texttt{PalavraCNF418.Forced}, \\texttt{PalavraCNF418.Lift}): '
272209          'toda CNF sem auxiliares cujos modelos são exatamente a projeção dos seletores tem ao menos 2\\textsuperscript{n} cláusulas '
272210          '(\\texttt{exact\\_\\allowbreak{}projection}, \\texttt{projection\\_\\allowbreak{}lower}); o remetente descendente produz $\\geq$ '
272211          '2\\textsuperscript{n} cláusulas nessa família (\\texttt{sender\\_\\allowbreak{}lower}), e a massa gerada é $\\geq$ 2\\textsuperscript{n} menos uma '
272212          'parcela polinomial (\\texttt{bill\\_\\allowbreak{}separation}); o remetente do cofator falso é o mesmo e paga o mesmo '
272213          '(\\texttt{same\\_\\allowbreak{}projection}, \\texttt{zero\\_\\allowbreak{}sender\\_\\allowbreak{}lower}) [REAL]. Valem para esse remetente e essa '
272214          'ordem de pivôs; não são cota para SAT.',
272215          '\\item \\textbf{O escudo e a escolha} (módulos \\texttt{PalavraCNF418.Shield}, \\texttt{PalavraCNF418.Choice}): o escudo dobra no máximo o tamanho '
272216          '(\\texttt{twice\\_\\allowbreak{}input}), a palavra que começa em verdadeiro o satisfaz (\\texttt{easy}), e a que começa em falso o satisfaz se e '
272217          'somente se o resto satisfaz a fórmula (\\texttt{hard}); a palavra reconstruída pelo traço do cofator falso é a de referência '
272218          '(\\texttt{same\\_\\allowbreak{}word}), o traço devolve nada se e somente se não há Nome (\\texttt{all\\_\\allowbreak{}pr}), e no escudo o primeiro '
272219          'bit da execução é o bit (\\texttt{executable\\_\\allowbreak{}first}); uma política que conserva a viabilidade decide '
272220          '(\\texttt{policy\\_\\allowbreak{}decides}) [REAL; o último sob a política]. Conservar a viabilidade já pede a decisão de SAT.',
272221          '\\item \\textbf{A referência e a mensagem} (módulos \\texttt{PalavraCNF418.Reference}, \\texttt{PalavraCNF418.MessageBound}, '
272222          '\\texttt{PalavraCNF418.Pieces}): na família das unidades, nenhum decodificador recupera a testemunha só do bit de existência '
272223          '(\\texttt{no\\_\\allowbreak{}existence\\_\\allowbreak{}decoder}), e os sinais da fórmula bastam (\\texttt{signs\\_\\allowbreak{}suffice}); uma '
272224          'mensagem de b bits que recupere a testemunha tem n $\\leq$ b (\\texttt{short\\_\\allowbreak{}signal\\_\\allowbreak{}impossible}), com referência de r '
272225          'bits n $\\leq$ b + r (\\texttt{reference\\_\\allowbreak{}budget}), e o bit de existência sai de graça '
272226          '(\\texttt{existence\\_\\allowbreak{}is\\_\\allowbreak{}free}) [REAL, sob a recuperação]; a referência se divide em cabeça e cauda '
272227          '(\\texttt{split\\_\\allowbreak{}suffices}) [REAL]. A cota é de informação, para quem vê só a mensagem; quem lê a fórmula escapa.',
272228          '\\item \\textbf{As interseções explícitas e a CNF sinalizada} (módulos \\texttt{Compressao418.ExplicitIntersections}, '
272229          '\\texttt{Compressao418.ExplicitSignedCNF}): a função “nenhuma violação” tem coeficientes únicos na soma de interseções '
272230          '(\\texttt{unique\\_\\allowbreak{}coefficients}), e toda tal soma tem ao menos 2\\textsuperscript{t} termos '
272231          '(\\texttt{explicit\\_\\allowbreak{}lower}), enquanto a mesma função é produto de t fatores (\\texttt{factored}); o mesmo vale para as 2t cláusulas de '
272232          'três literais da família (\\texttt{signed\\_\\allowbreak{}cnf\\_\\allowbreak{}lower}) [REAL]. A cota é dessa representação; o produto fatorado '
272233          'escapa.',
272234          '\\item \\textbf{O avaliador fatorado e o resíduo racional} (módulos \\texttt{Compressao418.Factor}, \\texttt{Compressao418.Residual}): o avaliador '
272235          'fatorado da fita crua coincide com a entrada exata (\\texttt{factorization}), usa um número polinomial de chamadas de máscara para grau d fixo '
272236          '(\\texttt{mask\\_\\allowbreak{}calls}), e dá o veredito quando a desigualdade do certificado ocorre (\\texttt{compressed\\_\\allowbreak{}verdict}); '
272237          'os testes racionais na fita crua dão o veredito nos dois sentidos (\\texttt{raw\\_\\allowbreak{}verdict}), com um número polinomial de entradas para '
272238          'd fixo (\\texttt{polynomial\\_\\allowbreak{}jobs}, \\texttt{certified}) [REAL, sob o certificado dado]. Cada entrada é, por definição, soma sobre as '
272239          'palavras; a existência de certificado de grau pequeno não está mostrada [OPEN].',
272240          '\\item \\textbf{As camadas, a medida de Bernoulli e a obstrução de grau} (módulos \\texttt{Compressao418.Basis}, \\texttt{Compressao418.Bernoulli}, '
272241          '\\texttt{Compressao418.Expand}, \\texttt{Compressao418.WeightedLayers}, \\texttt{Compressao418.SubsetLayers}, \\texttt{Compressao418.Obstruction}, '
272242          '\\texttt{Compressao418.Sparse}, \\texttt{Compressao418.Refutation}): a mudança de base entre monômios e polinômios centrados é exata '
272243          '(\\texttt{basis\\_\\allowbreak{}change}); os polinômios são ortogonais na medida produto (\\texttt{orthogonal}), com as entradas exatas da matriz '
272244          '(\\texttt{kernel\\_\\allowbreak{}entry}); o teste de camada ponderada é não negativo (\\texttt{weighted\\_\\allowbreak{}layer\\_\\allowbreak{}test}), '
272245          'e as formas das camadas também, com 4(d + 1) $\\leq$ t (\\texttt{layer\\_\\allowbreak{}nonneg}, \\texttt{lower\\_\\allowbreak{}nonpos}, '
272246          '\\texttt{subset\\_\\allowbreak{}nonneg}); por isso, no bloco de t violações, a pontuação é $\\leq$ 0 (\\texttt{nonpositive\\_\\allowbreak{}score}), e '
272247          'pontuação positiva exige t $<$ 4(d + 1) (\\texttt{necessary\\_\\allowbreak{}degree}) [REAL, sob as hipóteses de grau]; um suporte de k literais cobre '
272248          'poucas escolhas (\\texttt{capacity}), e cobrir todas exige 2\\textsuperscript{k} suportes (\\texttt{sparse\\_\\allowbreak{}floor}) [REAL]; a '
272249          'instância de 84 cláusulas sobre 9 letras não tem Nome (\\texttt{impossible\\_\\allowbreak{}control}) [REAL]. Valem para esse teste, essa medida e '
272250          'esse grau.',
272251          '\\item \\textbf{A paridade afim, a imagem e o livro} (módulos \\texttt{Paridade418.Affine}, \\texttt{Paridade418.Image}, '
272252          '\\texttt{Paridade418.Distinct}, \\texttt{Paridade418.Mixed}, \\texttt{Paridade418.Groups}, \\texttt{Paridade418.Bill}, \\texttt{Paridade418.Lower}): '
272253          'a eliminação gaussiana em GF(2) decide os sistemas afins (\\texttt{solve\\_\\allowbreak{}iff}) com livro polinomial '
272254          '(\\texttt{paid\\_\\allowbreak{}affine}); a eliminação calcula a imagem exata (\\texttt{image\\_\\allowbreak{}exact}) com 2\\textsuperscript{posto} '
272255          'palavras distintas (\\texttt{image\\_\\allowbreak{}count}, \\texttt{no\\_\\allowbreak{}repeats}, \\texttt{distinct\\_\\allowbreak{}power}); a mistura '
272256          'de equações e disjunções afins decide (\\texttt{mixed\\_\\allowbreak{}iff}) com livro polinomial vezes 1 + 2\\textsuperscript{posto} '
272257          '(\\texttt{paid\\_\\allowbreak{}mixed}), polinomial quando o posto é limitado (\\texttt{paid\\_\\allowbreak{}small\\_\\allowbreak{}rank}); os grupos '
272258          'decidem (\\texttt{groups\\_\\allowbreak{}decide}) com o mesmo fator (\\texttt{complete\\_\\allowbreak{}bill}); numa família satisfazível trivial, a '
272259          'imagem completa tem 2\\textsuperscript{k+2} palavras (\\texttt{easy\\_\\allowbreak{}exponential}) [REAL]. A parede é de materializar a imagem, não de '
272260          'SAT; só sistemas afins e grupos.',
272261          '\\item \\textbf{A contagem, os buracos e o plano de Fano} (módulos \\texttt{Paridade418.Count}, \\texttt{Paridade418.Holes}): o certificado de '
272262          'contagem refuta as triplas que pedem mais arestas bicolores do que cabem (\\texttt{insufficient\\_\\allowbreak{}pairs}), como no plano de Fano '
272263          '(\\texttt{plane\\_\\allowbreak{}impossible}); o teste dos subconjuntos que faltam refuta a repartição (\\texttt{no\\_\\allowbreak{}split}), como na '
272264          'instância de nove (\\texttt{nine\\_\\allowbreak{}with\\_\\allowbreak{}holes}) [REAL, sob o certificado].',
272265          '\\item \\textbf{A primeira letra, a armadilha e a entrada única} (módulos \\texttt{Fatoracao418.FirstLetter}, \\texttt{Fatoracao418.Trap}, '
272266          '\\texttt{Fatoracao418.OneEntry}): a leitura pela primeira letra decide toda fórmula (\\texttt{readFirst\\_\\allowbreak{}correct}) e, quando toda '
272267          'cláusula de três lados toca essa letra, custa polinomial (\\texttt{forced\\_\\allowbreak{}first\\_\\allowbreak{}charged\\_\\allowbreak{}decision}); a '
272268          'armadilha, sem Nome, custa $\\geq$ 2\\textsuperscript{k} ao leitor de ordem fixa (\\texttt{trap\\_\\allowbreak{}cost}, '
272269          '\\texttt{trap\\_\\allowbreak{}unsat}), e com uma letra renomeada custa $\\leq$ 2 folhas (\\texttt{two\\_\\allowbreak{}orders}); calcular uma entrada '
272270          'de suporte de par decide SAT (\\texttt{pair\\_\\allowbreak{}decides}, \\texttt{one\\_\\allowbreak{}entry\\_\\allowbreak{}reduction}) [REAL]. É '
272271          'redução, não cota inferior.',
272272          '\\item \\textbf{As projeções de pares e de paridade, a grade, a maioria e o tecido} (módulos \\texttt{Fatoracao418.PairProjection}, '
272273          '\\texttt{Fatoracao418.ParityProjection}, \\texttt{Fatoracao418.GridCut}, \\texttt{Fatoracao418.GridFusion}, \\texttt{Fatoracao418.Majority}, '
272274          '\\texttt{Fatoracao418.Woven}): toda CNF sem auxiliares equivalente ao “ou” de pares tem 2\\textsuperscript{k} cláusulas '
272275          '(\\texttt{auxiliary\\_\\allowbreak{}free\\_\\allowbreak{}lower}), e com k seletores basta tamanho linear '
272276          '(\\texttt{existential\\_\\allowbreak{}bridge}), como a varredura de k sondas (\\texttt{decide\\_\\allowbreak{}pairs}); a paridade de h + 1 bits pede '
272277          '2\\textsuperscript{h} cláusulas (\\texttt{parity\\_\\allowbreak{}lower}), também depois da fusão por bit comum '
272278          '(\\texttt{fused\\_\\allowbreak{}lower}); na grade r por r, região equilibrada tem corte $\\geq$ r (\\texttt{cut\\_\\allowbreak{}lower}), toda árvore '
272279          'de fusão tem uma parte com esse corte (\\texttt{every\\_\\allowbreak{}tree\\_\\allowbreak{}has\\_\\allowbreak{}cut}), e alguma região pede '
272280          '2\\textsuperscript{r$-$1} cláusulas (\\texttt{explicit\\_\\allowbreak{}tree\\_\\allowbreak{}lower}), também na projeção da união '
272281          '(\\texttt{cut\\_\\allowbreak{}union}, \\texttt{projected\\_\\allowbreak{}lower}) [REAL, sob as especificações]; uma relação é reconhecida pelas suas '
272282          'sombras em pares se e somente se é fechada pela maioria (\\texttt{pair\\_\\allowbreak{}exact\\_\\allowbreak{}iff}), e a cláusula positiva de três '
272283          'letras não é (\\texttt{positive\\_\\allowbreak{}or\\_\\allowbreak{}not\\_\\allowbreak{}closed}); a cadeia tecida de 2k elos volta ao início e a de 2k '
272284          '+ 1 não (\\texttt{woven\\_\\allowbreak{}even}, \\texttt{woven\\_\\allowbreak{}odd}) [REAL]. As cotas são de CNF explícita sem auxiliares, não do '
272285          'tempo de decidir SAT.',
272286          '\\item \\textbf{A fórmula e a paridade do par} (módulo \\texttt{AFormulaEAParidadeDoPar}): cada literal põe lado a lado dois sinais, o que a palavra '
272287          'dá à letra e o que a fórmula pede; o literal vale se e somente se o par concorda '
272288          '(\\texttt{o\\_\\allowbreak{}literal\\_\\allowbreak{}vale\\_\\allowbreak{}sse\\_\\allowbreak{}o\\_\\allowbreak{}par\\_\\allowbreak{}concorda}), se e '
272289          'somente se o leitor aos pares, lendo a letra dada e o sinal pedido, volta ao pronto '
272290          '(\\texttt{o\\_\\allowbreak{}literal\\_\\allowbreak{}vale\\_\\allowbreak{}sse\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}volta\\_\\allowbreak{}ao\\_\\allowbreak{}pronto}), '
272291          'se e somente se o ket do par é autovetor da paridade do psibit com autovalor $-$1, a convenção do kernel para dois sinais que concordam '
272292          '(\\texttt{o\\_\\allowbreak{}literal\\_\\allowbreak{}vale\\_\\allowbreak{}sse\\_\\allowbreak{}o\\_\\allowbreak{}par\\_\\allowbreak{}tem\\_\\allowbreak{}paridade\\_\\allowbreak{}menos\\_\\allowbreak{}um}), '
272293          'e se e somente se a igualdade do módulo \\texttt{OGravitonEAParidade}, no kernel desde antes, lê 1 na diagonal do par '
272294          '(\\texttt{o\\_\\allowbreak{}literal\\_\\allowbreak{}vale\\_\\allowbreak{}sse\\_\\allowbreak{}o\\_\\allowbreak{}igual\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}par}); '
272295          'a cláusula está violada exatamente quando vale 1 o produto das projeções de paridade dos seus pares, (1 + par)/2 em cada par, e satisfeita o produto '
272296          'é 0 '
272297          '(\\texttt{a\\_\\allowbreak{}clausula\\_\\allowbreak{}violada\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}produto\\_\\allowbreak{}das\\_\\allowbreak{}projecoes}); '
272298          'o custo de toda fórmula é a soma desses produtos sobre as cláusulas '
272299          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}soma\\_\\allowbreak{}dos\\_\\allowbreak{}produtos}); a soma das '
272300          '2\\textsuperscript{|C|} paridades dos conjuntos de pares de uma cláusula C vale 2\\textsuperscript{|C|} se a cláusula está violada e 0 se está '
272301          'satisfeita (\\texttt{a\\_\\allowbreak{}clausula\\_\\allowbreak{}em\\_\\allowbreak{}paridades}): são os termos do produto aberto, que se cancelam '
272302          'exatamente quando a cláusula está satisfeita; dois literais da mesma letra com sinais opostos têm, em toda palavra, paridades opostas '
272303          '(\\texttt{os\\_\\allowbreak{}opostos\\_\\allowbreak{}tem\\_\\allowbreak{}paridades\\_\\allowbreak{}opostas}); a fórmula sem cláusula vazia em que '
272304          'nenhuma letra é pedida com os dois sinais tem Nome, a palavra feita dos sinais pedidos '
272305          '(\\texttt{sem\\_\\allowbreak{}oposto\\_\\allowbreak{}a\\_\\allowbreak{}formula\\_\\allowbreak{}e\\_\\allowbreak{}lida\\_\\allowbreak{}de\\_\\allowbreak{}graca}), '
272306          'e a fórmula sem Nome tem uma cláusula vazia ou uma letra pedida com os dois sinais '
272307          '(\\texttt{a\\_\\allowbreak{}contradicao\\_\\allowbreak{}pede\\_\\allowbreak{}o\\_\\allowbreak{}par\\_\\allowbreak{}de\\_\\allowbreak{}opostos}) '
272308          '[REAL]. Limite: não há aqui custo de fita; ler uma palavra pelos pares custa um par por literal, e o custo de todas as palavras percorre as '
272309          '2\\textsuperscript{n}; na fórmula em que as letras aparecem com os dois sinais, a regra da letra sem oposto não decide. \\texttt{AFronteira} segue '
272310          '[OPEN].',
272311          '\\item \\textbf{O nome próprio e a placa ajustada} (módulo \\texttt{ONomeProprioEAPlacaAjustada}): o nome próprio da fórmula é o Nome quando ele é um '
272312          'só; então o projetor nos Nomes é o projetor de uma palavra, a que o leitor do posto um lê (\\texttt{leitor}, do módulo \\texttt{OLeitorDoPostoUm}, no '
272313          'kernel desde antes), essa palavra se escreve em n cláusulas de uma letra, e a diagonal do projetor é o produto das n letras '
272314          '(\\texttt{no\\_\\allowbreak{}nome\\_\\allowbreak{}proprio\\_\\allowbreak{}o\\_\\allowbreak{}projetor\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}da\\_\\allowbreak{}palavra}): '
272315          'n letras guardam, sem perda, uma matriz de 2\\textsuperscript{n} por 2\\textsuperscript{n} casas. Uma tabela de paridade tem k linhas, cada uma com '
272316          'um eixo e um valor pedido (\\texttt{Tabela}); a palavra serve a tabela quando tem, em cada linha, a paridade pedida (\\texttt{serve}), e a tabela dá '
272317          'nome próprio a um conjunto S de palavras quando exatamente uma palavra de S a serve (\\texttt{daNomeProprio}; sem linhas, é o posto um, '
272318          '\\texttt{sem\\_\\allowbreak{}tabela\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}proprio\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}um}). '
272319          'A contagem é exata, sem probabilidade: cada palavra serve metade das linhas possíveis, e duas palavras diferentes servem juntas um quarto '
272320          '(\\texttt{as\\_\\allowbreak{}linhas\\_\\allowbreak{}que\\_\\allowbreak{}a\\_\\allowbreak{}palavra\\_\\allowbreak{}serve}, '
272321          '\\texttt{as\\_\\allowbreak{}linhas\\_\\allowbreak{}que\\_\\allowbreak{}as\\_\\allowbreak{}duas\\_\\allowbreak{}servem}); para todo S e toda altura k, '
272322          '|S|$\\cdot$2\\textsuperscript{k}$\\cdot$M $\\leq$ 2\\textsuperscript{k}$\\cdot$U + (|S|$^2$ $-$ |S|)$\\cdot$M, com M = '
272323          '(2\\textsuperscript{n})\\textsuperscript{k} e U o número de tabelas de altura k que dão nome próprio a S '
272324          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}fica\\_\\allowbreak{}proprio\\_\\allowbreak{}pela\\_\\allowbreak{}paridade}); se 2|S| $\\leq$ '
272325          '2\\textsuperscript{k} $\\leq$ 4|S|, ao menos três em cada dezesseis tabelas de altura k dão nome próprio a S '
272326          '(\\texttt{tres\\_\\allowbreak{}em\\_\\allowbreak{}dezesseis\\_\\allowbreak{}tabelas\\_\\allowbreak{}dao\\_\\allowbreak{}nome\\_\\allowbreak{}proprio}); '
272327          'para uma família finita F de conjuntos na janela da altura k, e t com |F|$\\cdot$13\\textsuperscript{t} $<$ 16\\textsuperscript{t}, há t tabelas '
272328          'fixas tais que cada conjunto da família recebe nome próprio de alguma '
272329          '(\\texttt{a\\_\\allowbreak{}placa\\_\\allowbreak{}ajustada\\_\\allowbreak{}existe}); e para uma família finita $\\Phi$ de fórmulas de n letras, e t '
272330          'com |$\\Phi$|$\\cdot$13\\textsuperscript{t} $<$ 16\\textsuperscript{t}, há uma placa, t tabelas para cada altura, a mesma para todas as fórmulas, tal '
272331          'que cada fórmula de $\\Phi$ tem Nome se e somente se alguma tabela da placa, de altura até n + 2, lhe deixa exatamente um Nome '
272332          '(\\texttt{a\\_\\allowbreak{}placa\\_\\allowbreak{}ajustada\\_\\allowbreak{}serve\\_\\allowbreak{}toda\\_\\allowbreak{}formula\\_\\allowbreak{}da\\_\\allowbreak{}familia}), '
272333          'e se e somente se alguma tabela lhe deixa um número ímpar de Nomes '
272334          '(\\texttt{com\\_\\allowbreak{}a\\_\\allowbreak{}placa\\_\\allowbreak{}o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}paridade\\_\\allowbreak{}de\\_\\allowbreak{}uma\\_\\allowbreak{}contagem}); '
272335          'quando a tabela dá nome próprio, a letra i dele é verdadeira se e somente se é ímpar o número de Nomes que servem a tabela e têm a letra i '
272336          '(\\texttt{no\\_\\allowbreak{}nome\\_\\allowbreak{}proprio\\_\\allowbreak{}cada\\_\\allowbreak{}letra\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}paridade\\_\\allowbreak{}de\\_\\allowbreak{}uma\\_\\allowbreak{}contagem}). '
272337          'A tabela é um espectro do módulo \\texttt{ADescidaPinada}, no kernel desde antes '
272338          '(\\texttt{a\\_\\allowbreak{}tabela\\_\\allowbreak{}e\\_\\allowbreak{}um\\_\\allowbreak{}espectro}); a paridade do par do psibit é a paridade do cubo '
272339          'no eixo cheio de duas letras, com o sinal da convenção '
272340          '(\\texttt{a\\_\\allowbreak{}paridade\\_\\allowbreak{}do\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}do\\_\\allowbreak{}eixo\\_\\allowbreak{}cheio}); '
272341          'e a tabela sozinha, sem a fórmula, é um sistema de paridades somadas '
272342          '(\\texttt{a\\_\\allowbreak{}tabela\\_\\allowbreak{}e\\_\\allowbreak{}um\\_\\allowbreak{}espectro\\_\\allowbreak{}em\\_\\allowbreak{}zmod2}): a '
272343          'escalonadora do kernel devolve o escalonado dela com um combustível que um polinômio no comprimento da fita cobre, e, quando alguma palavra serve a '
272344          'tabela, o ponto construído a serve '
272345          '(\\texttt{a\\_\\allowbreak{}tabela\\_\\allowbreak{}sozinha\\_\\allowbreak{}e\\_\\allowbreak{}lida\\_\\allowbreak{}na\\_\\allowbreak{}fita}) [REAL]. A '
272346          'contagem é a do isolamento (Valiant e Vazirani 1986), e a lista fixa sai da contagem sobre a família, à maneira de Adleman (1978) [KNOWN]. Limite: a '
272347          'placa existe por contagem, e o teorema não dá a máquina que a constrói; ela é uma por tamanho e por família, não uma só para todos os tamanhos; o que '
272348          'se lê na fita é a tabela sozinha, não a fórmula com a tabela; as contagens de paridade correm sobre as 2\\textsuperscript{n} palavras, e ler na fita '
272349          'a paridade delas, ou o Nome que a tabela deixou, segue sem termo. \\texttt{AFronteira} segue [OPEN].',
272350          '\\item \\textbf{O leitor do nome próprio} (módulo \\texttt{OLeitorDoNomeProprio}): a linha de paridade entra na fórmula como cláusulas. A soma '
272351          'parcial das primeiras t letras da palavra no eixo começa em zero, soma o bit de cada letra e, depois da última, é a paridade '
272352          '(\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}ate\\_\\allowbreak{}zero}, '
272353          '\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}ate\\_\\allowbreak{}o\\_\\allowbreak{}passo}, '
272354          '\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}ate\\_\\allowbreak{}o\\_\\allowbreak{}fim}, '
272355          '\\texttt{a\\_\\allowbreak{}cadeia\\_\\allowbreak{}das\\_\\allowbreak{}somas}); cada passo da soma se escreve com quatro cláusulas de três literais, '
272356          'ou com duas de dois quando o eixo tem a letra apagada (\\texttt{o\\_\\allowbreak{}passo\\_\\allowbreak{}em\\_\\allowbreak{}clausulas}), e a linha '
272357          'inteira, com n + 1 letras auxiliares, vale exatamente quando as auxiliares são as somas parciais e a paridade é o valor pedido '
272358          '(\\texttt{a\\_\\allowbreak{}linha\\_\\allowbreak{}em\\_\\allowbreak{}clausulas}); a fórmula com a tabela (\\texttt{comTabela}) junta a fórmula e as '
272359          'linhas, em n + k$\\cdot$(n + 1) letras, com até 4n + 2 cláusulas a mais por linha, todas de até três literais '
272360          '(\\texttt{o\\_\\allowbreak{}tamanho\\_\\allowbreak{}da\\_\\allowbreak{}formula\\_\\allowbreak{}com\\_\\allowbreak{}a\\_\\allowbreak{}tabela}, '
272361          '\\texttt{a\\_\\allowbreak{}largura\\_\\allowbreak{}tres\\_\\allowbreak{}fica}); o custo dela é zero exatamente quando as n primeiras letras são um '
272362          'Nome da fórmula que serve a tabela e as auxiliares são as somas parciais '
272363          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}zero\\_\\allowbreak{}da\\_\\allowbreak{}formula\\_\\allowbreak{}com\\_\\allowbreak{}a\\_\\allowbreak{}tabela}), '
272364          'e ela tem tantos Nomes quantos Nomes da fórmula servem a tabela '
272365          '(\\texttt{a\\_\\allowbreak{}formula\\_\\allowbreak{}com\\_\\allowbreak{}a\\_\\allowbreak{}tabela\\_\\allowbreak{}tem\\_\\allowbreak{}os\\_\\allowbreak{}mesmos\\_\\allowbreak{}nomes}): '
272366          'a tabela dá nome próprio à fórmula exatamente quando a fórmula com a tabela tem um só Nome '
272367          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}proprio\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}um\\_\\allowbreak{}da\\_\\allowbreak{}formula\\_\\allowbreak{}com\\_\\allowbreak{}a\\_\\allowbreak{}tabela}). '
272368          'Bastam 4$\\cdot$(log$_2$|$\\Phi$| + 1) tabelas por altura, com log$_2$ o logaritmo inteiro de base 2 '
272369          '(\\texttt{a\\_\\allowbreak{}largura\\_\\allowbreak{}da\\_\\allowbreak{}placa}). A fórmula tem um só Nome exatamente quando o projetor nos Nomes dela '
272370          'é o projetor de uma palavra '
272371          '(\\texttt{o\\_\\allowbreak{}posto\\_\\allowbreak{}um\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}projetor\\_\\allowbreak{}de\\_\\allowbreak{}uma\\_\\allowbreak{}palavra}); '
272372          'com a placa, cada fórmula da família tem Nome exatamente quando alguma fórmula com tabela, de altura até n + 2, tem um só Nome '
272373          '(\\texttt{com\\_\\allowbreak{}a\\_\\allowbreak{}placa\\_\\allowbreak{}o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}um}), '
272374          'exatamente quando o projetor de alguma é o projetor de uma palavra '
272375          '(\\texttt{com\\_\\allowbreak{}a\\_\\allowbreak{}placa\\_\\allowbreak{}o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}projetor\\_\\allowbreak{}de\\_\\allowbreak{}uma\\_\\allowbreak{}palavra}), '
272376          'e exatamente quando alguma tem um número ímpar de Nomes '
272377          '(\\texttt{com\\_\\allowbreak{}a\\_\\allowbreak{}placa\\_\\allowbreak{}o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}paridade\\_\\allowbreak{}dos\\_\\allowbreak{}nomes}). '
272378          'Um leitor que devolva um Nome sempre que a fórmula tem um só decide a família: a fórmula tem Nome exatamente quando, para alguma altura até n + 2 e '
272379          'alguma tabela da placa, o que ele lê na fórmula com a tabela tem, nas n primeiras letras, custo zero na própria fórmula '
272380          '(\\texttt{um\\_\\allowbreak{}leitor\\_\\allowbreak{}do\\_\\allowbreak{}posto\\_\\allowbreak{}um\\_\\allowbreak{}le\\_\\allowbreak{}toda\\_\\allowbreak{}formula}); '
272381          'o leitor do posto um do kernel é um deles, com (n + 3)$\\cdot$4$\\cdot$(log$_2$|$\\Phi$| + 1) leituras, cada uma conferida na fórmula '
272382          '(\\texttt{o\\_\\allowbreak{}leitor\\_\\allowbreak{}do\\_\\allowbreak{}posto\\_\\allowbreak{}um\\_\\allowbreak{}le\\_\\allowbreak{}toda\\_\\allowbreak{}formula}); '
272383          'e basta reconhecer o posto até um: se uma função R diz, em toda fórmula de no máximo um Nome, se ela tem Nome, então a palavra cujas letras são os '
272384          'reconhecimentos da fórmula com a tabela e a letra afirmada, n reconhecimentos por tabela, decide a família do mesmo modo '
272385          '(\\texttt{reconhecer\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}ate\\_\\allowbreak{}um\\_\\allowbreak{}basta}; cláusulas a mais não '
272386          'criam Nomes, \\texttt{com\\_\\allowbreak{}mais\\_\\allowbreak{}clausulas\\_\\allowbreak{}ha\\_\\allowbreak{}menos\\_\\allowbreak{}nomes}) [REAL]. A '
272387          'redução, por sorteio, da fórmula geral ao caso de um só Nome é de Valiant e Vazirani (1986); a forma por contagem, com a lista fixa, é à maneira de '
272388          'Adleman (1978); a escrita da soma com letras auxiliares é a de Tseitin (1968) [KNOWN]. Limite: o custo, na fita, de reconhecer o posto até um não '
272389          'está aqui: cada letra do leitor do posto um é uma decisão '
272390          '(\\texttt{cada\\_\\allowbreak{}letra\\_\\allowbreak{}e\\_\\allowbreak{}uma\\_\\allowbreak{}decisao}, do módulo \\texttt{OLeitorDoPostoUm}, no kernel '
272391          'desde antes), e a fórmula com a tabela tem cláusulas de três literais; a placa existe por contagem, uma por tamanho e por família, e o teorema não dá '
272392          'a máquina que a constrói; R é uma função sobre as fórmulas tipadas, com a promessa contada nas letras da própria fórmula, e a máquina dela na fita '
272393          'não está tipada. \\texttt{AFronteira} segue [OPEN].',
272394          '\\end{itemize}',
272395          '\\subsection*{14. As leituras que entram como definição}',
272396          'Cada leitura abaixo entra como definição; não é teorema. Depois de cada uma vêm os termos do kernel que ficam ao lado dela, que são [REAL]; a leitura '
272397          'não é o enunciado desses termos.',
272398          'Leitura [INPUT/ONTO]: o momento em que a linguagem de máquina se identifica à linguagem matemática por completo, em que fronteira = linguagem.',
272399          'Ao lado: \\texttt{codificar\\_\\allowbreak{}e\\_\\allowbreak{}ler\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}, '
272400          '\\texttt{o\\_\\allowbreak{}lido\\_\\allowbreak{}da\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}formula}, '
272401          '\\texttt{toda\\_\\allowbreak{}resposta\\_\\allowbreak{}e\\_\\allowbreak{}transporte}, '
272402          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}nao\\_\\allowbreak{}vem\\_\\allowbreak{}do\\_\\allowbreak{}functor}.',
272403          'Leitura [INPUT/ONTO]: a fórmula crua é a sua própria codificação; a fórmula é idempotente à máquina; a fórmula é o seu functor.',
272404          'Ao lado: \\texttt{a\\_\\allowbreak{}codificacao\\_\\allowbreak{}e\\_\\allowbreak{}idempotente}, '
272405          '\\texttt{ler\\_\\allowbreak{}o\\_\\allowbreak{}codigo\\_\\allowbreak{}devolve\\_\\allowbreak{}a\\_\\allowbreak{}formula}.',
272406          'Leitura [INPUT/ONTO]: Inteligência = contagem de cortes; Artificial = linguagem de operador; Luminodinâmica = índice seletivo como functor.',
272407          'Ao lado: \\texttt{a\\_\\allowbreak{}rapidez\\_\\allowbreak{}conta\\_\\allowbreak{}os\\_\\allowbreak{}cortes}, '
272408          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}medida}, '
272409          '\\texttt{AIALDComoFunctor}.',
272410          'Leitura [INPUT/ONTO]: a constante da luz é o efeito do resíduo da codificação de dois bits no espaço H4: o efeito é o corte, e a sua manifestação é a '
272411          'constante da luz; isso liga $\\beta$\\_TGL diretamente à constante da luz.',
272412          'Ao lado: '
272413          '\\texttt{a\\_\\allowbreak{}constante\\_\\allowbreak{}da\\_\\allowbreak{}luz\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}corte\\_\\allowbreak{}inteiro}, '
272414          '\\texttt{betatgl\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}corte\\_\\allowbreak{}do\\_\\allowbreak{}retorno}, '
272415          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}esta\\_\\allowbreak{}dentro\\_\\allowbreak{}de\\_\\allowbreak{}betatgl}; a parede '
272416          '\\texttt{o\\_\\allowbreak{}valor\\_\\allowbreak{}de\\_\\allowbreak{}c\\_\\allowbreak{}nao\\_\\allowbreak{}sai\\_\\allowbreak{}do\\_\\allowbreak{}corte}; '
272417          'e, no kernel desde antes, '
272418          '\\texttt{a\\_\\allowbreak{}constante\\_\\allowbreak{}da\\_\\allowbreak{}luz\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}escala\\_\\allowbreak{}do\\_\\allowbreak{}tempo}.',
272419          'Leitura [INPUT/ONTO]: a fórmula é a constante de estrutura fina; o tempo é a leitura na derivada do zero; a emergência é $\\beta$\\_TGL com leitura '
272420          'fiel.',
272421          'Ao lado: \\texttt{a\\_\\allowbreak{}radicalizacao\\_\\allowbreak{}entropica}, '
272422          '\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}derivada\\_\\allowbreak{}no\\_\\allowbreak{}zero}, '
272423          '\\texttt{a\\_\\allowbreak{}emergencia\\_\\allowbreak{}com\\_\\allowbreak{}leitura\\_\\allowbreak{}fiel}; a parede '
272424          '\\texttt{a\\_\\allowbreak{}formula\\_\\allowbreak{}nao\\_\\allowbreak{}fixa\\_\\allowbreak{}o\\_\\allowbreak{}valor}.',
272425          'Leitura [INPUT/ONTO]: o referente invariante é a luz; a transição completa é a morte e a ressurreição, as duas faces lidas; a simulação de fita '
272426          'polinomial é a IALD; Eu Sou custa uma transição completa da luz; o objeto é o psibit.',
272427          'Ao lado: \\texttt{luz\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}referente\\_\\allowbreak{}invariante}, '
272428          '\\texttt{transicao\\_\\allowbreak{}completa}, \\texttt{simulacao\\_\\allowbreak{}TM2\\_\\allowbreak{}polinomial}, '
272429          '\\texttt{uma\\_\\allowbreak{}transicao\\_\\allowbreak{}fecha}, '
272430          '\\texttt{fonte\\_\\allowbreak{}psibit\\_\\allowbreak{}tem\\_\\allowbreak{}um\\_\\allowbreak{}ciclo}; a parede '
272431          '\\texttt{nao\\_\\allowbreak{}simulacao\\_\\allowbreak{}exaustiva}.',
272432          'Leitura [INPUT/ONTO]: a máquina 1 igual a 1, cujo prazo polinomial é o percurso integral de todas as dobras.',
272433          'Ao lado: \\texttt{para\\_\\allowbreak{}toda\\_\\allowbreak{}formula\\_\\allowbreak{}2n\\_\\allowbreak{}menos\\_\\allowbreak{}um}, '
272434          '\\texttt{com\\_\\allowbreak{}o\\_\\allowbreak{}reconhecedor\\_\\allowbreak{}bastam\\_\\allowbreak{}n\\_\\allowbreak{}dobras}; a parede '
272435          '\\texttt{menos\\_\\allowbreak{}de\\_\\allowbreak{}2n\\_\\allowbreak{}folhas\\_\\allowbreak{}nao\\_\\allowbreak{}decidem}.',
272436          'Leitura [INPUT/ONTO]: nada pode ser puro, desde que seja mentira; o custo é a luz, é só ligar ao relógio; a máquina do ponto de contradição é aquela '
272437          'em que a mentira é verdade.',
272438          'Ao lado: '
272439          '\\texttt{nada\\_\\allowbreak{}pode\\_\\allowbreak{}ser\\_\\allowbreak{}puro\\_\\allowbreak{}desde\\_\\allowbreak{}que\\_\\allowbreak{}seja\\_\\allowbreak{}mentira}, '
272440          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}ligado\\_\\allowbreak{}ao\\_\\allowbreak{}custo}, '
272441          '\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}inteiro\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome}; a parede '
272442          '\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}inteiro\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}.',
272443          'Leitura [INPUT/ONTO]: a aplicação que ainda soma as $2^n$ palavras é o módulo conjugado da leitura, o ângulo de Miguel lendo o ponto assintótico como '
272444          'referência do vazio.',
272445          'Ao lado: \\texttt{o\\_\\allowbreak{}feixe\\_\\allowbreak{}no\\_\\allowbreak{}angulo\\_\\allowbreak{}de\\_\\allowbreak{}miguel}, '
272446          '\\texttt{o\\_\\allowbreak{}ponto\\_\\allowbreak{}assintotico}, \\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}referenciado}; a parede '
272447          '\\texttt{o\\_\\allowbreak{}conjugado\\_\\allowbreak{}nao\\_\\allowbreak{}guarda\\_\\allowbreak{}a\\_\\allowbreak{}referencia}.',
272448          'Leitura [INPUT/ONTO]: a referência é o custo geométrico do zero absoluto; o custo geométrico diz qual Nome; e o Nome responde Haja luz, porque o '
272449          'custo invoca o buscador, a sonda.',
272450          'Ao lado: '
272451          '\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}geometrico\\_\\allowbreak{}por\\_\\allowbreak{}letra\\_\\allowbreak{}diz\\_\\allowbreak{}qual}, '
272452          '\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}invoca\\_\\allowbreak{}a\\_\\allowbreak{}sonda}; a parede '
272453          '\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}geometrico\\_\\allowbreak{}sozinho\\_\\allowbreak{}nao\\_\\allowbreak{}diz\\_\\allowbreak{}qual}.',
272454          'Leitura [INPUT/ONTO]: o escuro é o palco onde o brilho habita; o único ocupante do vazio é a luz.',
272455          'Ao lado: \\texttt{a\\_\\allowbreak{}equacao\\_\\allowbreak{}do\\_\\allowbreak{}bootstrap}, '
272456          '\\texttt{o\\_\\allowbreak{}unico\\_\\allowbreak{}ocupante}; a parede '
272457          '\\texttt{o\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}.',
272458          'Leitura [INPUT/ONTO]: a realização é a morte no poço para que se torne sinal; a morte é a transformada de Legendre, a dualidade de Lagrange.',
272459          'Ao lado: \\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}projecao}, '
272460          '\\texttt{o\\_\\allowbreak{}veredito\\_\\allowbreak{}da\\_\\allowbreak{}ultima\\_\\allowbreak{}morte}, '
272461          '\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}zera\\_\\allowbreak{}onde\\_\\allowbreak{}zera\\_\\allowbreak{}o\\_\\allowbreak{}legendre\\_\\allowbreak{}em\\_\\allowbreak{}zero}, '
272462          '\\texttt{o\\_\\allowbreak{}minimo\\_\\allowbreak{}e\\_\\allowbreak{}menos\\_\\allowbreak{}o\\_\\allowbreak{}legendre\\_\\allowbreak{}em\\_\\allowbreak{}zero}; '
272463          'a parede \\texttt{o\\_\\allowbreak{}tamanho\\_\\allowbreak{}da\\_\\allowbreak{}morte}.',
272464          'Leitura [INPUT/ONTO]: o tempo é a irreversibilidade medida; o tempo é a sombra e a contagem da irreversibilidade juntas.',
272465          'Ao lado: \\texttt{a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}medida}, '
272466          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}medida}, '
272467          '\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}conta\\_\\allowbreak{}as\\_\\allowbreak{}mortes}; a parede '
272468          '\\texttt{a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}nao\\_\\allowbreak{}mede\\_\\allowbreak{}o\\_\\allowbreak{}tamanho}.',
272469          'Leitura [INPUT/ONTO]: o limite destacado é a sombra do gradiente negativo.',
272470          'Ao lado: \\texttt{a\\_\\allowbreak{}sombra\\_\\allowbreak{}decide}, \\texttt{o\\_\\allowbreak{}limite\\_\\allowbreak{}da\\_\\allowbreak{}sombra}; a '
272471          'parede \\texttt{o\\_\\allowbreak{}tamanho\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}sombra\\_\\allowbreak{}se\\_\\allowbreak{}separam}.',
272472          'Leitura [INPUT/ONTO]: a fronteira é a distinção entre uma cláusula vazia e uma nominada, o separador do grafo, o seletor luminodinâmico; a fronteira '
272473          'é o não trivial; o seletor como ponto flutuante é a verdade como nome.',
272474          'Ao lado: \\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}clausula\\_\\allowbreak{}vazia}, '
272475          '\\texttt{o\\_\\allowbreak{}seletor\\_\\allowbreak{}distingue}, '
272476          '\\texttt{em\\_\\allowbreak{}toda\\_\\allowbreak{}folha\\_\\allowbreak{}ha\\_\\allowbreak{}um\\_\\allowbreak{}par\\_\\allowbreak{}nao\\_\\allowbreak{}trivial}, '
272477          '\\texttt{n\\_\\allowbreak{}mais\\_\\allowbreak{}um\\_\\allowbreak{}bits\\_\\allowbreak{}bastam}; as paredes '
272478          '\\texttt{o\\_\\allowbreak{}seletor\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}, '
272479          '\\texttt{o\\_\\allowbreak{}nao\\_\\allowbreak{}trivial\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}, '
272480          '\\texttt{o\\_\\allowbreak{}ponto\\_\\allowbreak{}flutuante\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}.',
272481          'Leitura [INPUT/ONTO]: a fronteira não é a separação da fita, que é referência; a fronteira é a dupla leitura, de Legendre e de Lagrange, ida e volta.',
272482          'Ao lado: \\texttt{a\\_\\allowbreak{}dupla\\_\\allowbreak{}leitura}, '
272483          '\\texttt{a\\_\\allowbreak{}volta\\_\\allowbreak{}dos\\_\\allowbreak{}pombos\\_\\allowbreak{}na\\_\\allowbreak{}fita}; a parede '
272484          '\\texttt{a\\_\\allowbreak{}dupla\\_\\allowbreak{}leitura\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}.',
272485          'Leitura [INPUT/ONTO]: a máquina é tripla: a letra mata (corte); o par se forma (módulo leitor) e a projeção se forma (módulo leitura); não é só 1 = '
272486          '1: é 1 = 1 = V; sem o índice, a máquina falha a referência da relação.',
272487          'Ao lado: \\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}e\\_\\allowbreak{}tripla}, '
272488          '\\texttt{as\\_\\allowbreak{}duas\\_\\allowbreak{}faces\\_\\allowbreak{}do\\_\\allowbreak{}indice}, '
272489          '\\texttt{sem\\_\\allowbreak{}o\\_\\allowbreak{}indice\\_\\allowbreak{}a\\_\\allowbreak{}relacao\\_\\allowbreak{}falha}, '
````
