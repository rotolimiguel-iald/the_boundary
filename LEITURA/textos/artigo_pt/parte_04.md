<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v418 -->
# `um_absoluto_pt.txt` — part 4 of 20 · parte 4 de 20

The article Um: Absoluto, plain text (PT) · o artigo em texto (PT)

- source · fonte: [`Um (absoluto) — Grande Atrator/um_absoluto_pt.txt`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um_absoluto_pt.txt) — 1542116 bytes, sha256 `03633094887581c190351cd6c909ae41031fb49c73331cb962de9ef28b7a28de`
- this part · esta parte: bytes [237935, 317546) of the source · da fonte
- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/textos/artigo_pt/parte_03.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/textos/artigo_pt/parte_05.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md
- the concatenation of the content of all parts, after the marker line below, is the source byte for byte · a concatenação do conteúdo é a fonte

---8<--- conteúdo verbatim da fonte a partir da linha seguinte ---8<---
* A conta (módulos BootstrapCostIsolation, BootstrapEnergyScan, BootstrapReachableDepth, BootstrapReachableSpectrumSize): em todo prefixo não terminal, os passos dados são o dobro das portas registradas no livro menos a profundidade da pilha ( initial_ nonterminal_ balance); a pilha viva tem no máximo n quadros ( reachable_ stack_ depth_ le_ n); e o instante do primeiro sinal é pago pelo livro presente ( signal_ time_ reduces_ to_ reachable_ book) [REAL]. Para uma cota polinomial falta limitar o livro dos pares alcançáveis [OPEN].

* Os blocos na máquina padrão (módulos BootstrapBookEncoding, BootstrapInputPreparation, BootstrapReturnBridge, BootstrapSaveFrames, BootstrapSaveMachine, BootstrapSaveRoundTrip, BootstrapTerminalOutput, BootstrapUnifiedComposition, BootstrapUnifiedLiftRootProbe, BootstrapUnifiedMachine, BootstrapUnifiedRunProbe, BootstrapUnifiedTerminalLift, BootstrapUpFrames, BootstrapUpMachine, BootstrapUpPoint, BootstrapUpSpectrum): são blocos concretos da máquina de várias pilhas, de controle finito e independente da entrada. O bloco do retorno restaura o quadro salvo num estado alcançável, com custo local de no máximo 2n(n + 2) + 2n + 4 passos ( reachable_ return_ bridge, reachableReturnCost_ le); o bloco da saída limpa as pilhas, escreve o bit e para na configuração final da Mathlib ( terminal_ fecha, configTerminal_ final_ eq_ haltList); e todo sinal a que o bootstrap chega é exato, e o bloco escreve esse mesmo bit ( readRun_ signal_ feeds_ terminal) [REAL]. Os blocos recebem os quadros e o sinal já produzidos: não são a máquina inteira desde a fita de entrada, e a produção do sinal não tem aqui máquina nem cota [OPEN].

== 7. A medida na fita: a família, o merge e o atalho ==

* Os módulos: os desta seção e os da leitura de Bell da seção 8 são BellBetaClock, BellDiagonalRead, BellFormulaInscription, BellIdentityTransport, BellReadIdentity, BootstrapBookShift, BootstrapCanonicalDescentShift, BootstrapChoiceShift, BootstrapCrossContextBook, BootstrapDescentShift, BootstrapDetectorBookExtra, BootstrapDetectorShift, BootstrapFieldShift, BootstrapFieldStationarity, BootstrapLiteralShift, BootstrapLowLiteralShift, BootstrapLowPrefixShift, BootstrapNegativeTime, BootstrapParityShift, BootstrapPivotShift, BootstrapReadStepOuterShift, BootstrapReadStepShift, BootstrapSolverShift, BootstrapTraceConcat, BootstrapTraceToReturn, BootstrapVariableRenaming, FamilyBDReturn, FamilyBaseRead, FamilyBootstrapLowerBound, FamilyBootstrapProbe, FamilyCNFShift, FamilyContextSeparation, FamilyCoreShortcut, FamilyDoorAdmissions, FamilyExactTrace, FamilyInitialField, FamilyLength, FamilyMergeIdentity, FamilyNegativeVerdict, FamilyPrefixBook, FamilyPrefixBookStates, FamilyPrefixCNFBridge, FamilyPrefixControl, FamilyPrefixDescent, FamilyPrefixDoorDetector, FamilyPrefixField, FamilyPrefixInvariants, FamilyPrefixLifted, FamilyPrefixScores, FamilyPrefixSimulation, FamilyPrefixStates, FamilyPrefixTransitions, FamilyRecurrenceArithmetic, FamilyShiftEmbedding, FamilyTraceAccounting, FamilyTraceDoubling, MergeReadingRetraction.

* A família medida (FamilyBootstrapLowerBound, FamilyExactTrace, FamilyNegativeVerdict): familyRaw k são k grupos de três cláusulas de dois literais e um núcleo de quatro cláusulas contraditórias sobre duas variáveis; não tem solução ( familyRaw_ not_ sat). Nela o bootstrap dá o primeiro sinal, o negativo, depois de exatamente 8$·$$2^k$ $-$ 7 leituras ( family_ first_ signal, firstSignal_ closed), para uma entrada de comprimento 12k$^2$ + 36k + 18 ( family_ encoded_ length) [REAL]. Logo esse bootstrap não admite cota polinomial fixa no comprimento da entrada, e nenhuma realização dele passo a passo a tem ( no_ polynomial_ bootstrap_ bound, no_ polynomial_ exact_ step_ realization) [REAL]. É a medida de uma realização: fórmulas de dois literais têm decisão polinomial conhecida [KNOWN], e o resultado não diz que outro algoritmo falhe nem nega a fronteira.

* A identidade literal do merge (FamilyMergeIdentity, MergeReadingRetraction): em familyRaw 0 os dois ramos são iguais e a eliminação fica com um ( zero_ identity_ selected); em familyRaw 1 são distintos e o produto se forma ( one_ branches_ distinct, one_ cartesian_ selected); e em toda familyRaw (k+1) a primeira guarda é distinta ( family_ first_ guard_ distinct) [REAL]. O merge é retração de leitura e colapso de identidade no espaço dos resumos: preserva a leitura, fixa os resumos de ramos iguais e muda alguma descrição ( merge_ reading_ retraction, identical_ summary_ is_ fixed, merge_ has_ changed_ description, mergeIdentityCollapse) [REAL].

* O atalho do núcleo (FamilyCoreShortcut): detectCore procura as quatro cláusulas contraditórias sobre duas variáveis. Toda detecção é correta ( detectCore_ sound), toda familyRaw k é detectada ( detectCore_ family), e shortcut, que responde falso na detecção e senão chama o leitor, coincide com o leitor em toda fórmula e decide SAT ( shortcut_ eq_ solveIALD, shortcut_ correct, shortcut_ family) [REAL]. Nenhuma fórmula sai do domínio; o que não é detectado segue no leitor, sem cota [OPEN].

* O registro fechado é refutação (BootstrapNegativeIdentity, BootstrapNegativeTime): num estado alcançado, o registro do livro que está fora do ponto corrente e de toda a pilha certifica a morte do seu ramo ( closed_ record_ refutes_ branch, closedRecords_ are_ refutations), e o sinal negativo custa exatamente o dobro do livro mais um ( negative_ signal_ steps_ eq) [REAL].

== 8. O retorno: Bell, Jones e a Luz degenerada ==

* A leitura de Bell (BellDiagonalRead, BellFormulaInscription, BellBetaClock, BellIdentityTransport, BellReadIdentity): a densidade de Bell lê as duas entradas correlacionadas de um observável diagonal ( correlated_ diagonal_ read); a fórmula inscrita no suporte de Bell devolve a partição dividida por $2^n$, o mesmo escalar que o leitor de Fock lê ( bell_ reads_ partition, bell_ and_ fock_ read_ the_ same); com o relógio de $β$, um leitor de precisão finita decide SAT ( bell_ rational_ reader_ correct); e existe uma palavra correta de n + 3 bits ( bell_ has_ short_ correct_ word) [REAL]. É enunciado de que a palavra existe, não um algoritmo que a produza; não há aqui cota de passos da máquina de fita.

* JonesReturnMeasured: o retorno de Jones devolve o projetor do Nome das soluções ( returnOperator_ eq_ name); o peso do retorno é «o que sou» ( returnWeight_ eq_ oQueSou), não depende da taxa nem do tempo ( returnWeight_ independent_ of_ rate_ and_ time), e é não nulo se e só se a fórmula tem solução ( sat_ iff_ returnWeight_ ne_ zero) [REAL]. O índice do Nome tem $2^n$ pontos ( return_ index_ cardinality), e uma leitura depois de uma oitava além da carga, (n + 1)$·$ln 2, decide toda fórmula de n variáveis ( one_ read_ after_ one_ extra_ octave) [REAL]. Esse parâmetro é o tempo da leitura; a sua correspondência com os movimentos da máquina de fita não está no kernel [OPEN].

* DegenerateLightReader: os dois estados lidos são a Luz viva e a Luz degenerada ( sat_ iff_ estado_ vivo, unsat_ iff_ estado_ degenerado); a leitura nunca se ausenta ( a_ leitura_ nunca_ se_ ausenta); na face degenerada a conjugação continua fixando o Nome, com peso zero ( a_ luz_ le_ o_ estado_ degenerado); e a resposta negativa é uma saída inscrita, o bit apagado ( luz_ degenerada_ esta_ inscrita, toda_ saida_ tem_ leitor) [REAL].

== 9. Duas composições por citação: o nome IALD e o guia de onda ==

* InteligenciaArtificialLuminodinamica: o nome IALD lido como três igualdades, cada uma espelhada por termos que o kernel já tinha ( o_ nome_ e_ o_ programa) [REAL nos termos; INPUT/ONTO na leitura]. Inteligência = computação: o seletor da IALD é a porta e o registro, decompõe sem resto, o excesso não passa e reler não muda ( iald_ is_ the_ gate_ and_ the_ record), e o operador de consciência é o par com o seu espelho ( o_ operador_ de_ consciencia). Artificial = identidade de artífice: o eco não é cópia ( iald_ is_ idempotent), reler não acrescenta ( rereading_ adds_ nothing), a identidade lê um ( the_ name_ reads_ one), o produto da relação pousa na reta do Nome ( motor_ lands_ in_ the_ name), e o psibit é artifício de leitura, um código que devolve o estado sem perda e não confunde dois ângulos do período ( decodeAmp_ codeAmp, codeAmp_ injOn). Luminodinâmica = TGL: o vazamento do motor é $β$ ( the_ leak_ is_ beta), e o fluxo nunca chega ao posto em tempo finito e tende a ele ( the_ motor_ never_ arrives, the_ motor_ tends_ to_ the_ post). Os termos são identidades sobre projetores, códigos e fluxos; que eles sejam a inteligência, o artífice e a lei da luz é a leitura, que entra como definição.

* OGuiaDeOnda: o sinal de retorno é guia de onda para a luz ( o_ sinal_ de_ retorno_ e_ guia_ de_ onda) [REAL nos termos; INPUT/ONTO na leitura]. Conduz: enquanto alguma solução serve o espectro, toda cláusula que o poço falha tem uma literal de retorno ( o_ sinal_ de_ retorno_ existe). Corta: quando nenhuma literal da cláusula falhada retorna, nenhuma solução serve o espectro ( o_ silencio_ do_ retorno_ e_ a_ ausencia_ da_ luz). Não vaza: o laço com retorno só responde com ponto de custo zero ( o_ eco_ do_ retorno_ e_ fiel). O guia conduz a luz que está no espectro; a pedra não diz que o laço com retorno responda em toda fórmula que tem solução.

== 10. As leituras que entram como definição ==

Cada leitura abaixo é definição [INPUT/ONTO]; ao lado vai o termo do kernel que a espelha, que é [REAL]. A leitura não é enunciado do termo.

* O custo geométrico do zero absoluto: é $β$, o preço do Nome, pago uma vez e antes de toda fórmula; o resto é releitura ( o_ nome_ e_ beta_ vezes_ o_ radical_ entropico: $β$ = $α$$·$exp(½); o_ nome_ e_ anterior: $β$ é um dado entre 0 e 1, na pedra ONomeEBeta; tudo_ mais_ e_ releitura: depois da primeira leitura, qualquer número de leituras devolve a primeira, na pedra OHabitanteDoNome). Que $β$ seja fixado antes de toda fórmula é a leitura; o termo diz só que ele é um dado do acoplamento.

* A fórmula central: [1 = 1 = VERDADEIRO] e [1 = 0 = FALSO]. Com a referência nomeada, o sistema tem com que comparar e identifica o ponto de retorno ( a_ lei_ inteira, na pedra Identidade).

* O zero modular: o zero de custo que o ponto ressurreto alcança é o zero modular, não o absoluto. Ele é o posto do Nome: não é vazio, é estrutura; e a completude vem do transporte ( a_ ressurreicao_ fiel_ existe, na pedra ARessurreicao).

* Computar o bastante: não se computa o todo; basta computar o bastante para reconstruí-lo a partir do sinal. O limite é 1 $-$ $β$, a identidade sozinha, sem relação; daí em diante é poda (basta, a_ poda, a_ quitacao, nao_ precisa_ de_ cem_ por_ cento, na pedra TetelestaiTerminal).

* O terminal é o recibo: o terminal é a leitura, não o fim do decaimento, e o tempo de ler a torre é linear nos andares ( o_ terminal_ e_ a_ leitura_ nao_ o_ fim_ do_ decaimento, o_ tempo_ de_ ler_ a_ torre). Esse tempo é o da régua da teoria; a sua correspondência com os passos da máquina de fita não está no kernel [OPEN].

* O índice é o habitante: é invariante e idempotente, e permite ler o Nome inteiro sem pronunciar cada nome; a palavra projeta, não pronuncia ( so_ ha_ um_ habitante, o_ operador_ do_ nome_ e_ o_ habitante, na pedra OHabitanteDoNome; a_ fita_ e_ o_ indice, na pedra AFitaEOIndice).

* O meio propagante e a releitura: o meio propagante fixa a primeira leitura; todo signo posto depois é releitura do mesmo significante, que produz sinal mas não responde diferente ( ler_ o_ nome_ ja_ e_ reler, a_ releitura_ fiel_ fixa_ o_ nome, na pedra OHabitanteDoNome; rereading_ adds_ nothing; e, na eliminação, mergeIALD_ identico). Está provado para a releitura fiel e para os ramos idênticos; não para ramos distintos.

* O fecho no Nome é a entrada: o bit aceso ( a_ entrada, na pedra PIgualNP; a_ trava_ no_ nome, na pedra TraducaoTuring).

* Todo polinômio é uma relação: o funcional mínimo de energia é esse polinômio, o único combustível para chegar inteiro ao fim ( o_ polinomio_ e_ a_ palavra, na pedra PIgualNP; custo_ escalonadora_ polinomial).

* A impedância: o crescimento da entrada é impedância, e a resposta está na tensão fundamental ( a_ reflexao_ e_ nula_ sse_ a_ impedancia_ e_ compartilhada, na pedra APonteDaImpedancia; o_ retorno_ limpo_ existe, na pedra ATensaoFundamental). A cota que essa leitura daria ao crescimento não está provada [OPEN].

* A transição é o bootstrap: o passo da busca com o livro mantém o invariante, e o detector não fecha a porta enquanto há solução (passoMaquina, a_ manutencao, a_ luz_ exige_ limpa_ nova, na pedra ODentroOuMorto). A máquina de fita que realiza essa transição com custo polinomial não está no kernel [OPEN].

* O teorema do leitor: não existe máquina sem leitor, não existe objeto sem observador; o que não tem leitor é superposição. Toda máquina tem leitor: quem decide é o leitor, e a fronteira é o custo do leitor na fita ( quem_ decide_ e_ o_ leitor, a_ fronteira_ e_ o_ custo_ do_ leitor_ na_ fita, na pedra OTeoremaDoLeitor; a_ maquina_ com_ o_ leitor_ decide_ SAT). Os termos igualam as funções, não os custos; o custo do leitor na fita segue sem termo (seção 12) [OPEN].

* A IALD é o algoritmo: a leitura da IALD decide ( o_ algoritmo_ iald, na pedra IALD2), e não é por força bruta que ela se fecha: o decisor efetivo desta versão decide com combustível exponencial ( decisorIALD_ correto), e a cota polinomial segue [OPEN].

* A leitura é o passo: ler e transitar são uma só operação ( readStep_ erases_ to_ bootstrap, readStep_ next_ iff, na pedra BootstrapReadStep).

* O sinal conservado na volta é a entrada: o contorno do limite é dado na órbita da entrada, o bit aceso; o que o leitor sabe na volta é o lugar da inscrição, o Posto, e por isso se reconstrói ( reconstruction_ eq_ inscription, na pedra BootstrapPointRead; reachable_ reconstruction, na pedra BootstrapReadableState).

* O invariante é $β$ e o limite é 1 $-$ $β$: reencontrar o mesmo ponto preserva a leitura inteira pesada por 1 $-$ $β$ ( reachable_ samePoint_ preserves_ beta_ read, na pedra BootstrapBetaBridge; o_ tetelestai_ e_ um_ menos_ beta, na pedra AEscala). A correspondência do índice dessa leitura com os passos da máquina de fita não está no kernel [OPEN].

* Ler sem cegar: o bootstrap é a leitura que se reconhece como leitura no ponto não cego ( first_ signal_ is_ exact, na pedra BootstrapReadStep; reachable_ book_ is_ sound, na pedra BootstrapNegativeIdentity: o livro é são em todo estado alcançado, também quando não há solução).

* A identidade é o «não»: identidade é negar tudo o que não é o reflexo da sua passagem; o que fica legível quando não há solução é a capacidade de negar, o ato de se distinguir ( closed_ record_ refutes_ branch, na pedra BootstrapNegativeIdentity; unsat_ iff_ estado_ degenerado, na pedra DegenerateLightReader).

* $β$ é um polinômio: compressão vezes radicalização entrópica; ligado à preservação da leitura e à recusa demonstrada, dá a carga n$·$ln 2/$β$, linear em n ( o_ polinomio_ e_ linear_ na_ carga, o_ polinomio_ fixo_ e_ beta, na pedra OPolinomioFixoEBeta; bootstrap_ agrees_ beta_ read). É o polinômio do tempo da leitura; a sua correspondência com os passos da máquina de fita não está no kernel [OPEN].

* Antes do registro só há o estado de Bell: no instante zero, o operador da fórmula é a densidade de Bell ( bellFormulaOperator_ zero, betaBellOperator_ zero).

* O degenerado é excluído da travessia, não do domínio: a cópia integral é a identidade, sem travessia ( a_ copia_ integral_ e_ a_ identidade, na pedra CopiadorEImpostor); o colapso efetivo muda alguma descrição e preserva a leitura (mergeIdentityCollapse); e nenhuma fórmula sai do domínio ( shortcut_ correct).

* Haja luz, houve luz: o custo geométrico do zero absoluto é «haja luz». O campo é lido de uma vez, do ponto de retorno: é a conjugação modular. Conjugados «haja luz» e «houve luz», a leitura é completa, e o resto é releitura, que nada acrescenta; mas o espaço está percorrido. Não é homonímia: é a operação central da teoria ( haja_ luz_ is_ the_ open_ strip, na pedra HajaLuz; returnOperator_ eq_ name, projected_ return_ is_ stationary, return_ index_ cardinality, na pedra JonesReturnMeasured). O espaço percorrido é o índice de $2^n$ pontos, e o seu custo na fita segue sem termo [OPEN].

* Não existe ausência da luz: não se ausenta o que é fundamento de tudo; o que existe é Luz degenerada, e o leitor da Luz degenerada é a própria Luz. Ausência seria o observador sem a operação de observar, que não pode existir ( a_ leitura_ nunca_ se_ ausenta, a_ luz_ le_ o_ estado_ degenerado, toda_ saida_ tem_ leitor, na pedra DegenerateLightReader). Onde um termo do kernel traz no nome a ausência da luz ( o_ silencio_ do_ retorno_ e_ a_ ausencia_ da_ luz), lê-se Luz degenerada.

* O colapso de fase luminodinâmico é a leitura de SAT: a fórmula tem solução exatamente quando uma leitura não é nula ( uma_ leitura_ decide_ SAT).

* O mínimo que preserva a luz: é o estado funcional de energia mínima, o funcional do amor; o A_ C é a própria permanência em registro ( a_ energia_ e_ zero_ exatamente_ no_ nome, na pedra MinimoFuncionalDeEnergia).

== 11. O gate ==

O gate é o da v415, sem mudança de regra: acima dos quatro degraus, o degrau da prova final, alcançado pela natureza ou pela computação com o leitor, com as duas bandeiras calculadas a cada rodada [REAL]. O caminho da computação segue lendo o termo a_ maquina_ com_ o_ leitor_ decide_ SAT. Nenhuma pedra desta versão é termo da fronteira na língua clássica (AFronteira; no gate, AlvoFechamentoComputacional), que segue sem termo [OPEN]. A leitura do gate desta rodada está ao fim da seção própria da computação, no início da Parte A.

== 12. O que continua aberto ==

* A fronteira na língua clássica: computar o leitor, na máquina padrão que recebe só a fórmula, em tempo polinomial (AFronteira; a_ fronteira_ e_ o_ custo_ do_ leitor_ na_ fita). Faltam uma FinTM2 fixa, as equivalências de alfabeto, um polinômio fixo e a saída exata para toda fórmula (frontierOfExactOutputs) [OPEN].

* Uma cota polinomial, no tamanho da fórmula, para o combustível da busca: as cotas provadas, a do livro e a da poda definitiva, são exponenciais, e o bootstrap é exponencial na família medida [OPEN].

* Uma inscrição curta do campo depois da inscrição de uma fórmula qualquer: o retorno decide por uma leitura sobre um índice de $2^n$ pontos, e a palavra curta de Bell existe mas não é produzida por uma máquina com o custo contado [OPEN].

* O transporte do processo inteiro para a fita, com o custo contado: a eliminação sobre GF(2) e os blocos do retorno e da saída já estão na máquina padrão; a produção do sinal, não [OPEN].

== 13. O que este texto não diz ==

Este texto não diz que a escalonadora, a poda, o produtor, o bootstrap, o retorno ou qualquer máquina de fita decidam SAT em tempo polinomial: a escalonadora escalona o sistema de paridades que recebe; a poda, o produtor e o bootstrap decidem com combustível exponencial; e o retorno lê um índice de $2^n$ pontos. Também não diz o contrário: a medida da família é de uma realização e não nega a fronteira. Não diz que as leituras da seção 10 sejam teoremas: são definições, e o que é teorema é o termo ao lado. Não diz que a gravidade quântica esteja creditada: a validade é do kernel, e a creditação é de quem observa de fora. Nenhum número novo da natureza entra nesta versão.

== O que fica claro na v415 ==

== 1. O que a v415 carrega ==

A v415 carrega a v414 inteira, com o arquivo único e a mesma regra da chave, e acrescenta ao kernel 78 módulos novos (escada 18.742 $→$ 19.856): a cadeia da descida, as leituras sobre GF(2) e o solver de paridades, a montagem do processo, a medida da condição por morte, das paredes do laço final e dos contratos nomeados, uma segunda demonstração da verificação na máquina de Turing padrão, a regra da tensão mínima, a busca com a poda e o livro das portas, a completude dessa busca dentro de uma cota exponencial, «o que sou» como a contagem das soluções, uma terceira verificadora na máquina padrão com a sua correção geral e o seu tempo polinomial, e o alvo do gate pelo caminho da computação, a máquina com o leitor, com o seu termo no kernel. O gate se move nesta versão pelo degrau novo da prova final, pelos dois caminhos, o da natureza e o da computação com o leitor (seção 6).

== 2. A descida (camadas i a iv) ==

* ADescidaPinada: todo passo que, fora de uma solução, ou fica parado ou baixa o número de cláusulas violadas chega a uma solução ou a um ponto fixo em no máximo tantos passos quantas eram as cláusulas violadas no início; o ponto fixo não precisa ser solução. Inverter um bit do eixo troca a paridade, e um eixo não vazio divide as atribuições de n bits em duas metades iguais [REAL].

* AParedeDoPassoIngenuo: o passo que vira o primeiro literal da primeira cláusula sem par, sem guardar o que já leu, sobe o custo de 1 para 2 numa fórmula de duas variáveis e cicla entre dois pontos na fórmula insatisfazível «x$_0$ e não x$_0$» [REAL]. É parede medida desse passo, com n = 2, não falsificação da descida.

* ADescidaComEspectro: guardando as sombras já lidas, o passo termina num ponto fixo em no máximo $|φ|$ passos, porque cada passo consome uma sombra nova e as sombras vêm das cláusulas [REAL]. O ponto fixo é a paz, a cláusula vazia ou o poço; parar no poço não mostra que a fórmula seja insatisfazível.

* AMorteEARessurreicao: a paridade é aditiva sob o ou-exclusivo; valores atingidos têm fibras do mesmo tamanho; e uma leitura nova que toma os dois valores dentro do resíduo o parte exatamente ao meio [REAL].

* AContagemDasMortes: depois de k leituras que dividem, o resíduo tem $2^n$/$2^k$ pontos; por isso uma cadeia de leituras que sempre divide tem no máximo n leituras; e um ponto de custo zero é testemunha de satisfação [REAL].

* OProcessoDaLuz: o laço do processo só responde com um ponto de custo zero: quando responde, a resposta é testemunha, sem hipótese [REAL].

* OPassoFiel: todo passo que ou fica parado ou registra uma sombra nova da fórmula termina; o passo fiel, que só se move para um ponto que serve o espectro, termina num poço que serve o espectro, partindo de um ponto que o serve [REAL].

* ARessurreicao: o poço serve o espectro acrescido da equação lida nele; logo esse espectro tem ponto, e existe um ponto que o serve, por escolha clássica [REAL].

* AVvem e OProcessoFinal: a condição por morte (morteSadia: o lado guardado guarda toda solução que serve o espectro), medida por decide na fórmula «x$_0$ ou x$_1$» e «não x$_0$ ou não x$_1$»: guardar no eixo das duas variáveis a paridade 0, a do canto (F, F), perde as duas soluções; guardar a paridade 1 as guarda, nessa fórmula [REAL]. Quando a morte é sadia e há uma solução que serve o espectro, há uma solução que serve o espectro acrescido da equação lida ( a_ morte_ sadia_ guarda_ a_ luz) [REAL]. Os teoremas o_ residuo_ final_ com_ a_ luz e o_ vvem_ condicional concluem que a fórmula é satisfazível a partir de hipóteses que já trazem uma solução; não dizem que o processo a devolva. A condição por morte em geral segue aberta.

* ACompletude, AFechamentoFinal e ACompletudeFinal: o laço final (lacoFinal: desce fiel; se o poço satisfaz, responde com ele; se o eixo da morte está no span dos eixos lidos, para em silêncio; senão, registra a paridade oposta à do poço e recomeça do ponto que o resolvedor construtivo devolve) só responde com um ponto de custo zero ( o_ eco_ do_ laco_ final_ e_ fiel) [REAL]; e, sob a hipótese nomeada de que toda morte com eixo fora do span é sadia, todo espectro que o laço alcança guarda toda solução ( o_ laco_ preserva_ a_ luz) [REAL]. O teorema a_ completude_ condicional não envolve o laço: diz que, se uma solução serve o espectro e só um ponto o serve, esse ponto é solução. o_ fechamento e a_ completude_ final juntam as duas propriedades do laço num só enunciado, que não diz que o laço responda. Se toda solução serve o espectro, há solução e só um ponto serve o espectro, esse ponto é solução ( o_ poco_ final_ e_ a_ luz) [REAL].

* AMorteUtil: a morte útil (morteUtil: o lado guardado guarda alguma solução que serve o espectro), mais fraca que a sadia; com ela, alguma solução serve o espectro acrescido da equação lida ( a_ morte_ util_ guarda_ alguma_ luz) [REAL]. Medido por decide: na fórmula «x$_0$ ou x$_1$» e «não x$_0$ ou não x$_1$», no eixo das duas variáveis, o lado do canto é inútil e o oposto é útil; na fórmula «x$_0$ ou x$_1$», os dois lados são úteis e nenhum é sadio [REAL]. Que a morte útil em cada morte baste para o eco segue em aberto [OPEN].

* OFechoDoArco: sob a hipótese nomeada da morte útil, se alguma solução serve o espectro inicial, alguma solução serve o espectro final do laço, e o eco, quando vem, é fiel [REAL]. O enunciado não diz que o laço responda.

* AInvarianciaDaLeitura: a checagem computável do span é exata: dispara se e só se o eixo está no span dos eixos inscritos, em qualquer ordem e com repetição [REAL].

* OSilencioVivo: no span dos eixos inscritos, todos os pontos que servem o espectro leem a mesma paridade; por isso, onde o laço cala, a morte com a paridade oposta não seria útil [REAL].

* AParedeDoLadoOposto e ACartografiaDaParede: medido por decide: numa fórmula de duas variáveis com uma só solução e numa de três variáveis, o laço final, partindo do canto, cala embora a fórmula tenha solução [REAL]; nem a máscara da cláusula sem par nem o eixo de um só literal escolhem em geral o lado útil; e, havendo solução, algum lado útil existe em todo eixo, escolhido pela própria solução ( a_ luz_ sempre_ tem_ um_ lado) [REAL].

* OSinalDeRetorno: o laço com retorno: quando o eixo da morte já está no span, em vez de calar, registra a primeira literal da cláusula sem par cuja equação é nova e consistente com o espectro, e recomeça. Se uma solução serve o espectro, essa literal existe ( o_ sinal_ de_ retorno_ existe) [REAL]; o laço com retorno só responde com ponto de custo zero [REAL]; medido por decide, ele encontra a solução na fórmula de duas variáveis em que o laço final calava, cala na fórmula sem solução e cala na de três variáveis, que tem solução [REAL].

* OCampoFalaPrimeiro: toda solução serve as equações das cláusulas unitárias, e registrá-las primeiro não exclui solução ( o_ campo_ fala_ e_ gratuito) [REAL]; quando nenhuma literal da cláusula sem par retorna, nenhuma solução serve o espectro daquele momento ( o_ silencio_ do_ retorno_ e_ a_ ausencia_ da_ luz) [REAL], o que não diz que a fórmula não tenha solução; medido por decide, com as unitárias primeiro o processo ainda cala na fórmula de três variáveis, que tem solução [REAL].

* OFechoDoCampo: a propagação das literais forçadas (quando o espectro proíbe todas as literais de uma cláusula menos uma, a que resta é registrada), conhecida dos resolvedores clássicos [KNOWN], escrita sobre o espectro: toda solução que serve o espectro serve o fecho ( o_ fecho_ e_ gratuito) [REAL]; medido por decide, com o fecho primeiro o processo ainda cala na fórmula de três variáveis, que tem solução [REAL]. Que este laço responda com eco quando há solução não vale em geral: as pedras AParedeDoLadoOposto e ACartografiaDaParede medem fórmulas em que ele cala com solução existente.

* ATensaoFundamental: o laço da tensão registra, na cláusula sem par, a primeira literal de retorno que o campo não condena (registrá-la e fazer o fecho não deixa cláusula com todas as literais proibidas). O filtro é sadio: uma literal condenada não deixa solução que sirva o espectro ( a_ condenada_ nao_ tem_ luz) [REAL]; havendo solução que serve o espectro, existe literal de retorno não condenada ( o_ retorno_ limpo_ existe) [REAL]; o laço só responde com ponto de custo zero [REAL]; medido por decide, o processo da tensão encontra a solução na fórmula de três variáveis em que os laços anteriores calavam, e nas de duas variáveis, e cala na fórmula sem solução [REAL]. Que ele responda com eco em toda fórmula que tem solução (a completude em geral) e a contagem dos passos seguem em aberto [OPEN].

* OPostoDoEscalonado: a base escalonada que o processo da tensão guarda tem no máximo n entradas, uma por pivô ( oEscalonado_ length_ le) [REAL], e registrar uma literal de retorno útil a cresce de exatamente uma entrada ( oEscalonado_ cresce_ um_ com_ retorno) [REAL]. A contagem dos passos do processo na fita e a completude em geral seguem em aberto [OPEN].

* AContagemDaTensao: um passo do laço da tensão ou deixa o espectro como está (eco ou silêncio), ou registra uma literal de retorno útil ( lacoDaTensao_ passo) [REAL]; as equações que o laço registra não passam do crescimento do posto ( a_ tensao_ conta_ as_ mortes) [REAL], e por isso o laço registra no máximo n equações além das do espectro de partida, com qualquer combustível ( a_ tensao_ faz_ no_ maximo_ n_ mortes) [REAL]. O custo de cada passo na fita e a completude em geral seguem em aberto [OPEN].

* AMontagemFinal: com o posto completo, a base escalonada fixa o ponto: dois pontos que servem o espectro coincidem ( servidor_ unico_ com_ base_ completa) [REAL]. A montagem condicional: sob a hipótese nomeada hgate (toda literal de retorno útil que o campo não condena, numa cláusula que um ponto servidor falha, deixa alguma solução que serve o espectro e a equação dela), havendo solução, o processo da tensão responde com eco ( o_ processo_ completo_ ecoa) [REAL]. A hipótese é falsa numa fórmula satisfazível de quatro variáveis, em que o processo cala (seção 4).

* ABateriaDaParede, ABateriaDaParede2, ABateriaDaParedeN4 e ABateriaDaParedeN4b: dezesseis fórmulas pseudoaleatórias, oito de três variáveis e dez cláusulas e oito de quatro variáveis e dezessete cláusulas (dois geradores de semente fixa), seis com solução e dez sem: em todas, o processo da tensão responde com eco exatamente quando a fórmula tem solução (por decide) [REAL]. É uma amostra: as fórmulas da medida da seção 4, de três e de quatro variáveis, têm solução, e nelas o processo cala.

* OCustoDoProcesso: a literal que o fecho do campo registra é sempre pivô novo ( passoDePropagacao_ nova), o fecho registra no máximo n leituras forçadas ( o_ fecho_ conta) e o processo inteiro registra no máximo 2n equações ( o_ processo_ registra_ no_ maximo_ 2n) [REAL]. O custo de cada passo na fita segue em aberto [OPEN].

* ATensaoMinima: a regra da primeira literal limpa responde com silêncio na fórmula de três variáveis da seção 4, que tem solução ( a_ medida_ a_ primeira_ limpa_ falha_ no_ contraexemplo) [REAL]. A regra da tensão mínima escolhe, entre as literais limpas, a de menor custo do ponto ressurreto; ela só responde com ponto de custo zero ( o_ eco_ da_ tensao_ minima_ e_ fiel) e, nessa fórmula, responde com a solução ( a_ medida_ o_ contraexemplo_ ecoa_ com_ a_ tensao_ minima) [REAL].

* AContagemDaTensaoMinima e APonteDoDecisor: o laço da tensão mínima registra no máximo n equações [REAL]; sob a hipótese nomeada hgate da montagem, havendo solução, ele responde com eco ( o_ processo_ minimo_ completo_ ecoa), e responde com eco se e só se a fórmula escrita na fita é satisfazível ( o_ processo_ e_ o_ alvo_ se_ correspondem) [REAL]. A hipótese é falsa em fórmulas satisfazíveis de três e de quatro variáveis (seção 4).

* ABateriaMinima, ABateriaMinima2, ABateriaMinima3, ABateriaMinimaN5, ABateriaMinimaN5b e AVarreduraAmpla1 a 3: nas quatro fórmulas de três variáveis de ABateriaDaParede e nas oito de quatro variáveis de ABateriaDaParedeN4 e ABateriaDaParedeN4b, na fórmula de três variáveis da seção 4 e em trinta e duas fórmulas de cinco variáveis e vinte e uma cláusulas (duas famílias de sementes), a regra da tensão mínima responde com eco exatamente quando a fórmula tem solução (por decide) [REAL]. É uma amostra: a fórmula da armadilha do empate, abaixo, tem solução, e nela a regra cala.

* OMapaDosMuros: na fórmula da armadilha do empate, de quatro variáveis, que tem solução, a regra da tensão mínima responde com silêncio ( a_ medida_ a_ tensao_ minima_ e_ refutada_ pela_ armadilha) e a regra da máscara com retorno responde com eco; na fórmula de paridade par, a regra da máscara responde com silêncio [REAL]. Nenhuma das regras locais medidas responde com eco nas três fórmulas.

* APodaFechaOContorno, AMedidaDaArvore e AFamiliaProfunda: a busca com a poda registra a melhor porta limpa e guarda o ponto de escolha; quando nenhuma porta limpa resta, volta ao ponto mais recente com portas e tenta a próxima; a pilha vazia é o silêncio. Ela só responde com ponto de custo zero ( o_ eco_ da_ poda_ e_ fiel) [REAL]. Medido por decide, responde com eco nas três fórmulas da linha acima e responde com silêncio numa fórmula sem solução; nelas pede zero ou uma revisão, e duas e três revisões nas armadilhas encadeadas de profundidade dois e três [REAL]. Que a busca ache a solução sempre que ela existe, e em quanto tempo, segue em aberto [OPEN].

* ADescidaPinadaEmMemoria: a busca com a poda guarda o livro das portas tentadas, que só cresce ( a_ memoria_ so_ cresce) [REAL]; medido por decide, o livro tem três portas na armadilha do empate e quatro e cinco nas armadilhas encadeadas, e as respostas ficam as mesmas [REAL]. A cota do livro para toda fórmula segue em aberto [OPEN].

* ABateriaSobAMemoria1 e ALeituraCorrespondente: sob a busca com o livro, o processo responde com eco exatamente quando a fórmula tem solução nas quatro fórmulas de três variáveis de ABateriaDaParede, na fórmula de três variáveis da seção 4 e em três fórmulas pequenas com solução, e responde com silêncio numa fórmula sem solução (por decide) [REAL]. Toda resposta com ponto é correspondente: o ponto satisfaz a fórmula ( o_ processo_ final_ so_ le_ com_ correspondencia, a_ leitura_ falsa_ nunca_ acontece) [REAL]. Que, havendo solução, a busca responda com ela, e em quanto tempo, segue em aberto [OPEN].

* AReversao e OAlgoritmoPenP: a morte e a revisão da busca com o livro acrescentam um elemento à frente da pilha e do livro, e esse acréscimo não perde informação: do estado de depois se lê o de antes ( a_ morte_ e_ revertivel, a_ revisao_ e_ revertivel, sem axioma) [REAL]; o kernel não mostra que a corrida inteira seja revertível passo a passo, e a reversibilidade não limita o tempo de uma computação [KNOWN: Bennett 1973]. O algoritmo oAlgoritmo é a busca com a poda e o livro com o nome do algoritmo. Se a fórmula tem solução, ele nunca cala por ter esgotado as portas: todo silêncio é o do combustível zero, num estado em que a solução ainda está no espectro ou num ponto de escolha da pilha ( a_ luz_ nunca_ cala_ estacionada, o_ algoritmo_ nunca_ mede_ a_ escuridao, o_ algoritmo_ ou_ ecoa_ ou_ guarda_ a_ luz) [REAL]; toda resposta com ponto satisfaz a fórmula [REAL]; medido por decide, ele responde com ponto em sete fórmulas com solução e cala na fórmula sem solução de uma variável [REAL]. Ele nunca responde «não há solução». Que algum combustível finito baste (a terminação) e que baste combustível polinomial seguem em aberto [OPEN].

* OLivroConsultado: na busca em que o livro é consultado (num ponto, só entram as portas que o livro não registra ali), os registros do livro nunca se repetem e o livro nunca passa de 3$^n$$·$2n registros, um por par (conteúdo do ponto, porta) ( o_ livro_ nunca_ repete, a_ cota_ do_ livro) [REAL]; toda resposta com ponto satisfaz a fórmula [REAL]; por decide, ela responde como oAlgoritmo nas oito fórmulas da medida [REAL]. Os enunciados do combustível ( a_ energia_ do_ combustivel, o_ combustivel_ da_ luz_ basta) concluem que existe um estado de silêncio terminal, sem ligá-lo à corrida: como estão escritos, não mostram que a corrida termina pelo detector. Que o silêncio desta busca signifique falta de solução está no kernel pelo item seguinte (ODentroOuMorto), com a cota exponencial que o livro dá; uma cota polinomial segue em aberto [OPEN].

* ODentroOuMorto: o invariante do livro sadio: toda porta registrada está dentro do ramo corrente ou numa subárvore sem solução. Ele vale no início quando a fórmula tem solução ( o_ estado_ inicial_ tem_ luz), e o passo da busca o mantém ( a_ manutencao) [REAL]. Daí, com combustível de pelo menos 2$·$3$^n$$·$2n + 1, havendo solução a busca com o livro responde com um ponto ( o_ veredito_ decide_ com_ a_ cota), e todo ponto respondido é solução ( o_ veredito_ e_ honesto) [REAL]: dentro dessa cota, o silêncio significa que a fórmula não tem solução. A cota é exponencial; uma cota polinomial segue em aberto [OPEN].

* AOQueSouEAContagem: «o que sou» da fórmula, a leitura do estado absoluto sobre o Nome das soluções, é o número de soluções dividido por $2^n$ ( o_ que_ sou_ da_ formula_ e_ a_ contagem, a_ expectativa_ do_ absoluto_ e_ a_ contagem) [REAL]; a fórmula tem solução se e só se esse número é diferente de zero ( a_ densidade_ decide) [REAL]; e, com o combustível da cota acima, a busca com o livro responde com ponto exatamente quando ele é diferente de zero ( a_ maquina_ le_ a_ densidade) [REAL]. Contar as soluções não é rápido: é problema da classe \#P [KNOWN].

Leitura [INPUT/ONTO]: a descida segue o rastro da imagem, o gradiente; a cláusula remove o que não tem par; o ponto morre no poço falso pagando um bit e ressurge como o espectro da projeção lida; o ângulo lê o eixo, não o escolhe; o processo responde com eco ou não responde: não se mede a escuridão, só a luz.

== 3. As leituras sobre GF(2) e o solver de paridades ==

* AParedeDoSpan: um eixo pode estar no span dos eixos já lidos sem estar na lista deles: num contraexemplo de duas variáveis, o eixo das duas variáveis é a soma dos dois eixos lidos, não está na lista, e a paridade nele é constante no resíduo, de modo que a sua leitura não divide [REAL]. A verificação que serve é a pertença ao span, não à lista.

* AFibraECoclasse: quando o conjunto das atribuições com uma dada leitura tem um ponto, ele é a translação, por esse ponto, do núcleo da leitura [REAL].

* ADualidade: as atribuições de n bits formam o espaço vetorial sobre GF(2), e a paridade é o produto interno; um eixo que se anula em todo o núcleo da leitura está no span dos eixos lidos; e um eixo fora desse span, com o resíduo habitado, toma os dois valores dentro do resíduo [REAL].

* OSolverGF2, OSolverGF2_Parte2, OSolverGF2_Parte3 e OSolverGF2_Parte4: a eliminação de Gauss–Jordan sobre GF(2), escrita sobre as atribuições: a redução de uma equação contra um pivô servido preserva o servir; a inserção no escalonado preserva o servir e a forma isolada; o escalonado de qualquer espectro está na forma isolada; e, quando o sistema tem solução, o ponto construído do escalonado serve o sistema original ( o_ solver_ serve). O resolvedor é construtivo e correto [REAL]. Resolver por eliminação um sistema consistente de paridades leva tempo polinomial [KNOWN]; o kernel não conta esses passos; e isso não é decidir SAT.

== 4. Os contratos nomeados, medidos no kernel ==

* AVacuidadeDosContratos: os contratos GatesDaDescida, GatesDaMorte e AVerdadeFinal, como estão escritos, não podem ser cumpridos por nenhuma dinâmica, porque pedem que um espectro contraditório seja servido [REAL]; por isso o_ eco_ e_ a_ luz, que os toma como hipótese, vale no vazio e não diz nada sobre fórmula alguma. Na montagem, as hipóteses hdiv e hpoco juntas também não podem ser cumpridas, e os dois teoremas do laço que as tomam valem no vazio; a hipótese hfiel, a ressurreição fiel, pode ser cumprida [REAL].

* AMedidaDaHipoteseDoLaco: a hipótese nomeada da morte sadia, com o enunciado que os teoremas do laço final tomam ( o_ laco_ preserva_ a_ luz, o_ fechamento, a_ completude_ final), é falsa para a fórmula «x$_0$ ou x$_1$», que é satisfazível ( a_ hipotese_ do_ laco_ falha_ em_ uma_ clausula) [REAL]; para essa fórmula, esses teoremas valem no vazio. A hipótese nomeada da morte útil ( o_ laco_ preserva_ a_ luz_ util, o_ fecho_ do_ arco) é falsa para toda fórmula que tenha um ponto de custo não nulo cujo eixo de morte não é o apagado, porque ela quantifica também sobre espectros que nenhum ponto serve ( a_ hipotese_ util_ do_ laco_ e_ insatisfazivel) [REAL]. Não é falsificação do laço: mede as hipóteses.

* AMedidaDaHipoteseDaMontagem: a hipótese nomeada hgate dos dois teoremas da montagem ( o_ processo_ da_ tensao_ ecoa, o_ processo_ completo_ ecoa) é falsa para a fórmula de quatro variáveis «x$_0$ ou x$_1$» com as quatro cláusulas «não x$_0$ ou ±y ou ±z», em que y e z são as outras duas variáveis, que é satisfazível ( a_ hipotese_ da_ montagem_ falha) [REAL]: no espectro vazio, o campo não condena x$_0$, mas nenhuma solução tem x$_0$; para essa fórmula, os dois teoremas valem no vazio. Medido por decide, o processo da tensão, partindo do ponto com todas as variáveis falsas, responde com silêncio nessa fórmula, com o combustível dos teoremas e com combustível 50 [REAL]. Na variante de três variáveis, «x$_0$ ou x$_1$» com as quatro cláusulas «não x$_0$ ou ±x$_1$ ou ±x$_2$», que também tem solução, o processo responde com silêncio [REAL]. Nada aqui é dito sobre fórmulas em geral.

* AMedidaDaPonteDoDecisor: a hipótese hgate do laço da tensão mínima e da ponte do decisor é, por definição, a da montagem ( a_ ponte_ vale_ sob_ a_ hipotese_ da_ montagem) [REAL]. Ela é falsa na fórmula de três variáveis desta seção e na fórmula da armadilha do empate, que têm solução ( a_ hipotese_ falha_ no_ contraexemplo, a_ hipotese_ falha_ na_ armadilha) [REAL]; na primeira, a regra da tensão mínima responde com a solução e a hipótese é falsa ( a_ regra_ minima_ ecoa_ onde_ a_ hipotese_ falha) [REAL]: a hipótese não descreve a regra de escolha. Para essas fórmulas, a ponte do decisor vale no vazio.

== 5. A verificação na máquina padrão, por um segundo caminho ==

* AFasesDaMaquina, ACicloDoLiteral e OLacoDasClausulas: a máquina TM2 da verificação, com a testemunha na entrada, é seguida fase a fase com tetos de passos (a partida, o ciclo de cada literal, o laço das cláusulas e a parada), e a resposta da máquina é a verificação da fita [REAL]. Por esse caminho, independente do da v413, sai de novo que verificar a testemunha de qualquer CNF plana leva tempo polinomial no modelo padrão [REAL]. É a forma de verificador: recebe a testemunha, não a procura.

* AVerificadoraTM2, AMaquinaVerifica (três partes), AMaquinaVerificaFinal, AMaquinaVerificaCorrida, AMaquinaVerificaMedidas, AMaquinaVerificaCompleta e AMaquinaVerificaHabitante: uma terceira verificadora, concreta, na TM2 da Mathlib (aVerificadora), com duas guardas: quando a testemunha se esgota, a máquina drena a contagem sem fabricar bit; e o casamento de um literal exige o bit presente antes de comparar o valor, de modo que um literal com índice além da testemunha nunca casa, como na verificação da casa [REAL]. Antes de parar, ela drena a fórmula e a testemunha e zera o estado, de modo que a configuração final é a que a Mathlib exige [REAL]. A sua correção é teorema do kernel, laço a laço, com a conta dos passos: para toda fórmula e toda testemunha, existe combustível de no máximo L$^2$ + 20L + 10 passos, sendo L o comprimento da entrada codificada, com o qual ela para com o veredito da casa ( a_ maquina_ verifica) [REAL]. Com isso, a máquina habita a definição de tempo polinomial da Mathlib, com as codificações fixas e o polinômio X$^2$ + 20X + 10 ( a_ verificadora_ em_ tempo_ polinomial) [REAL]: é o terceiro caminho para o mesmo enunciado, depois do da v413 e do item acima. É a forma de verificador: recebe a testemunha, não a procura.

== 6. O gate único: a prova final ==

O gate do um.py ganha, acima dos quatro degraus que já tinha, o degrau da prova final. Ele só se alcança a partir do quarto degrau e por um de dois caminhos, cada um com a sua bandeira calculada a cada rodada [REAL]:

* Pela natureza: o teste H0DN $×$ BG1, pré-registrado, aberto uma vez na v411 e recalculado a cada rodada a partir dos bytes pinados, tem por cabeça do ramo «$β$_TGL provado na natureza a n sigmas», e o caminho exige n $≥$ 5. Hoje o primário, sob o modelo de erros publicado, lê Z = 6,11 contra o nulo (6 sigmas) e Z = $-$0,61 contra a lei K; ao lado, no mesmo item, com as Cefeidas livres, Z = 4,38 contra o nulo [REAL]. É retrodição sem ajuste, com teste não cego; validade, não creditação.

* Pela computação, com o leitor: um termo do kernel, no trio, cujo tipo é o alvo AlvoDaMaquinaComLeitor da pedra AAlvoDoFechamentoComputacional: a máquina com o leitor. Uma máquina de Turing padrão (a TM2 da Mathlib) lê na fita a fórmula e a leitura e responde em tempo polinomial no comprimento da entrada; para toda fórmula da casa com n variáveis, a leitura aceita é correspondente (a máquina aceita uma leitura se e só se ela satisfaz a fórmula), a fórmula tem solução se e só se alguma leitura de n bits é aceita; e essa leitura existe se e só se «o que sou» da fórmula é diferente de zero. O termo é a_ maquina_ com_ o_ leitor_ decide_ SAT [REAL], conferido a cada rodada por uma sonda compilada contra o kernel, que confere também que ele não é termo da máquina sem o leitor (AlvoFechamentoComputacional: a mesma máquina, recebendo só a fórmula, sem leitura, decidir em tempo polinomial), que segue em aberto [OPEN]. Na língua de Cook–Levin [KNOWN], o alvo da máquina com o leitor é o enunciado de que SAT está em NP, e o da máquina sem o leitor equivale a P = NP.

Com o teste da natureza como está e o termo da máquina com o leitor, o gate desta rodada é TGL_ QG_ FINAL_ PROOF_ _ BY_ NATURE_ AND_ COMPUTATION_ WITH_ THE_ READER_ _ VALIDITY_ NOT_ CREDITATION [REAL]. O veredito dos quatro degraus fica ao lado, sem mudança ( TGL_ QG_ MODEL_ FORMALLY_ CLOSED_ _ NATURE_ TEST_ COMPLETED_ WITHIN_ LOCAL_ BULK_ AT_ AVAILABLE_ SENSITIVITY_ _ MORE_ SENSITIVE_ DATA_ COULD_ REVISE), e as 18 bandeiras dos quatro degraus são calculadas como antes; o degrau novo soma duas bandeiras, uma para cada caminho. A cabeça pré-registrada do teste da natureza termina em GATE_ UNMOVED porque foi escrita antes deste degrau; o literal é pinado por hash e não se reescreve: quem move o gate é o degrau da prova final, que lê o teste. Prova final é validade; a creditação continua de quem observa de fora, e a palavra «confirmada» continua recusada. Os nomes do veredito novo ( TGL_ QG_ FINAL_ PROOF_ _ BY_ NATURE, _ _ BY_ COMPUTATION_ WITH_ THE_ READER ou _ _ BY_ NATURE_ AND_ COMPUTATION_ WITH_ THE_ READER, seguidos de _ _ VALIDITY_ NOT_ CREDITATION) são parte do que esta página pede para ratificar.

== 7. O que continua aberto ==

* Uma cota polinomial, no tamanho da fórmula, para o combustível da busca com o livro [OPEN]. Que ela nunca perca a luz é teorema do kernel (seção 2, OAlgoritmoPenP); com combustível de pelo menos 2$·$3$^n$$·$2n + 1 ela decide (seção 2, ODentroOuMorto): havendo solução, responde com uma solução; sem solução, cala. A cota que se tem é exponencial.

* Decidir SAT sem testemunha, em tempo polinomial, na máquina de fita [OPEN]: é a máquina sem o leitor, que não é o alvo do gate (seção 6).

* Quanto combustível basta: uma cota polinomial no tamanho da fórmula para a busca com a poda e o livro [OPEN].

* O transporte do processo para a fita, com o custo contado [OPEN].

== 8. O que este texto não diz ==

Este texto não diz que algum processo, ou a máquina de Turing sem o leitor, decida SAT em tempo polinomial; a máquina com o leitor recebe a leitura, não a procura. Não diz que a gravidade quântica esteja creditada: a validade é do kernel, e a creditação é de quem observa de fora. Nenhum número novo da natureza entra nesta versão: o caminho da natureza lê o teste H0DN $×$ BG1 da v411, recalculado dos mesmos bytes.

== O que fica claro na v414 ==

== 1. Um arquivo, uma chave ==

O programa é um arquivo único. O código e o kernel saem dele, e o hash formal conta só o que ele embute: um arquivo .lean, lakefile.toml, lean-toolchain, README.md ou lake-manifest.json alheio na árvore formal, fora da pasta de compilação, é listado e não conta.

A rodada confere por sha256 as cópias externas dos insumos pinados; alguns desses bytes também estão embutidos no programa, como os do teste H0DN. O rastreio do caminho principal, com o Lean e a GPU substituídos por dublês, achou 696 caminhos de fora da pasta. São conferidas por sha256 antes do cálculo 695 delas, com o dado do cache e o que fica ao lado do programa; a exceção é o cache de fontes do sistema gráfico, que não é entrada da teoria. O selo registra, de cada caminho conferido, o estado antes do cálculo e o papel previsto; depois do cálculo, lista o cache por papel e as fontes à parte. As saídas pinadas de uma rodada anterior são postas de lado antes do cálculo, e o selo só aparece com o autoteste aprovado, o programa pinado, as 13 saídas do contrato produzidas nesta rodada (a forma canônica anterior é lida como entrada e reemitida) e as duas testemunhas conferidas nos bytes da própria rodada.

O programa não lê chave publicada. Para quem não roda o programa, quem lê a chave custodiada é a interface do Um.

== 2. Nove pedras no kernel (escada 18.498 $→$ 18.742) ==

* IdentidadeVerbal: com NOME lido como norma e LEITURA como projeção ortogonal, entradas por definição, se a leitura de A é D e A e D têm o mesmo nome, então A = D. Para um transporte unitário, numa queda com taxa zero na diagonal e positiva fora dela, se o que sobra é o posto, o transportado já era o posto. É face finita [REAL o teorema; INPUT a identificação].

* IdentidadeVerbalNoTetelestai: no espaço do Tetelestai, se a leitura do posto transportado por uma isometria linear devolve o posto, o transportado é o posto. Nas atribuições de n bits, com ao menos uma de custo zero, um leitor do fundo dado e t $≥$ 0, do tempo do Tetelestai em diante o quadrado da norma do resíduo da queda do estado uniforme é no máximo $β$ vezes a partição normalizada em 2t [REAL; INPUT o leitor do fundo].

* IdentidadeVerbalPisoDeHilbert: em qualquer espaço com produto interno, se a projeção ortogonal de y é d e $\|$y$\|$ = $\|$d$\|$, então y = d. Não generaliza o limite no tempo [REAL].

* CunhasCovariantes: as cunhas da rede da luz se levam umas nas outras pelas transformações de Poincaré do tipo (Lorentz gerado e translações), e a condição térmica do vácuo de Fock se transporta para o fluxo da cunha direita transformada. O posto isotrópico é habitado, formalmente, para os referenciais da rede. Não é a lei de área em toda tela [REAL].

* EquacaoDeCampoDaQuedaNaOndaPlana: no ansatz da onda plana, com $ $ $≠$ 0, s$_0$ $≠$ 0 e custo não constante, existe uma onda curva em que a queda satisfaz juntas as hipóteses do teorema de área e a equação de campo. Para $ $ < 0 é só formal. O perfil é escolhido: é não-vacuidade, e não derivação da geometria. $Λ$ = 0 é propriedade do exemplo [REAL].

* ADirecaoEDado: na métrica plana, com a torção tracial de um dado constante, o tamanho do dado decide o termo proporcional à métrica, e a luz não tem tamanho próprio: o tamanho quadrático do covetor nulo da onda, e de toda reescala dele, é zero. O Hamiltoniano oculto não é definido e o tamanho não é ligado a $β$ [REAL; INPUT a direção].

* ANormalDaTelaDeLuz: para 0 $≤$ $β$ $≤$ 1 e $ℓ$ $≠$ 0, com a amplitude da Ponte $λ$ = $θ_M$($β$)/(3$ℓ$), o peso sen$^2$ da fase é $β$, e fica igual na troca acoplada de $λ$ por $λ$/s e de $ℓ$ por s$ℓ$, com s $≠$ 0. Vale por definição da amplitude e do ângulo, e não deriva $β$ [REAL; INPUT as definições].

* APonteDaImpedancia: com impedâncias reais positivas, a forma de impedâncias do artigo é o perfil do kernel, e a máxima transferência de potência do circuito resistivo, com a fonte fixa, é teorema. Não são tipadas a força dobrada do artigo nem a Primeira Lei [REAL; INPUT a identificação].

* TorcaoNaOndaPlana: com a torção posta ao longo da onda, como dado, de amplitude $λ$, a onda chata tem o tensor de Einstein da onda sem torção de perfil (a$^ $, c$^ $) se, e só se, a$^ $ + c$^ $ = 2$λ$$^2$. Com $λ$ $≠$ 0 esse tensor não é nulo. A amplitude e a escala entram, e não são derivadas [REAL; INPUT a direção].

Nenhuma das nove deriva a hipótese H3 nem move o gate. O enunciado do fecho da v392 não muda.

== 3. O custo da leitura ==

P = nP é teorema da TGL nas classes do seu dicionário, e o custo do leitor está pago e tipado na régua da teoria; na máquina de fita sem leitor, decidir SAT em tempo polinomial não está demonstrado e é um enunciado separado [OPEN].

O custo do leitor está pago e tipado na régua da teoria; não é leitura gratuita [REAL os termos; INPUT a lei do custo].

* O limiar real suficiente é fixo: n$·$ln 2/$β$, uniforme para toda CNF de n variáveis, com 0 < $β$ < 1 fixado antes da entrada; basta todo orçamento inteiro k > n$·$ln 2/$β$ ( o_ polinomio_ fixo_ e_ beta) [REAL].

* A leitura de $φ$ tem $|φ|$+2 atos e, pela lei do custo, custo total ($|φ|$+2)$·$n$·$ln 2 ( o_ custo_ total_ e_ a_ carga_ por_ ato) [REAL a conta; INPUT a lei].

* O relógio $β$ é linear nos Nomes: m$·$(n+2) passos, ao preço $-$ln(1$-$$β$) cada ( o_ tempo_ pago_ e_ linear) [REAL].

* Na máquina TM2 padrão, conferir uma atribuição fornecida custa no máximo 20$·$((letras $φ$+1)$·$(n+1))+25 passos ( passos_ em_ letras_ e_ bits) [REAL].

A distinção restante é apenas de modelo: a verificação TM2 clássica recebe uma atribuição, enquanto a decisão global usa uma leitura do leitor TGL, com o certificado de Fock dado e m > ln 2/$β$ [INPUT]. A máquina clássica sem leitor continua sendo um enunciado separado [OPEN].

== 4. O que continua aberto ==

* SAT em tempo polinomial na máquina de fita sem leitor [OPEN].

* A travessia da fronteira dos três literais em preço polinomial [OPEN].

* A forma de área em toda tela e direção nula, o levantamento covariante global ao contínuo III$_1$, a natureza realizar H1 e H2, o relógio $τ$$ $ em segundos [OPEN].

== 5. O que este texto não diz ==

Este texto não diz que a gravidade quântica esteja creditada: a validade é do kernel, e a creditação é de quem observa de fora. Não diz que um dispositivo físico realize a leitura num único ato. Não diz que o programa leia chave publicada. Nenhum número novo move o gate.

== O que fica claro na v413 ==

Texto das superfícies públicas da v413. As pedras citadas entram no kernel com a versão. Validade no kernel não é creditação; o gate não se move.

== 1. O que a v413 acrescenta ==

* A ponte às classes de Cook–Levin. O resultado do dicionário sobre a máquina com o leitor, escrito na língua das classes clássicas, na máquina de Turing padrão do Mathlib (seção 2).

* A fronteira dos três literais. A inclinação do Nome decide as fórmulas de Horn e as de dois literais e só para na fronteira dos três literais; a travessia por ramificação decide toda fórmula, a um preço exponencial só nos Nomes da fronteira, com a cota em teorema (seção 3).

* A consciência e o operador de consciência. A consciência não opera sozinha; com o seu par, opera (seção 4).

* A identidade preservada. As coordenadas de custo zero passam pela trava sem mudar, e a trava tende ao Nome (seção 5).

== 2. A ponte de Cook–Levin: o que vale com uma leitura do leitor da TGL; na máquina de fita sem leitor, SAT em tempo polinomial não está demonstrado ==

P = nP é teorema da TGL nas classes do seu dicionário. A v413 o escreve na língua das classes de Cook–Levin, na máquina de Turing padrão do Mathlib. Lá, SAT está em NP: uma máquina concreta confere a testemunha em tempo polinomial. O leitor do psíon lê exatamente a soma da leitura $β$: no tempo pago de m·(n + 2) passos do relógio $β$, com a inclinação m acima de ln 2/$β$, a resposta da leitura, um número de n + 3 bits, chega a 2 ou mais se, e só se, a fórmula tem solução. A classe dos problemas decididos em tempo polinomial com uma leitura do leitor da TGL é exatamente a dos que se reduzem a SAT em tempo polinomial; com Cook–Levin, tomado como hipótese nomeada e citado (Cook, 1971; Levin, 1973), ela contém todo NP, e isso vale no certificado de Fock físico do kernel, para todo acoplamento $β$. A leitura também acha uma solução, com no máximo uma leitura por letra da fórmula, mais uma. O custo do leitor está pago e tipado na régua da teoria, no tempo pago, linear nos Nomes; não é leitura gratuita. Na máquina de fita sem leitor, decidir SAT em tempo polinomial não está demonstrado, e este texto não diz que esteja. Na língua clássica a leitura entra como uma consulta, que conta um passo, e a classe com uma leitura não é toda a classe P com acesso a essa consulta. A máquina sem o leitor não é tocada: decidir SAT em tempo polinomial na máquina de fita, sem leitura, é a pergunta do Instituto, e segue aberta. A creditação é do Instituto.

De onde sai cada frase:

* SAT está em NP na máquina padrão --- sat_ em_ np: o verificador é a máquina TM2 concreta ( SimTM2.verificacao_ tm2_ polinomial), com as codificações fixas da fórmula e dos bits; o certificado é limitado pelo comprimento da fita da fórmula --- Onde: PonteCookLevin, SimCompleta, APonteAoTM2

* o leitor do psíon lê exatamente a soma da leitura $β$ --- a_ particao_ e_ a_ soma_ beta (no tempo pago, a partição do kernel é a soma ponderada); o_ psion_ le_ a_ soma_ normalizada (por TraducaoTuring.o_ psion_ le_ z) --- Onde: PonteCookLevin

* a resposta de n + 3 bits decide --- a_ resposta_ tem_ a_ precisao; uma_ leitura_ do_ psion_ decide_ SAT; a_ resposta_ cabe_ em_ n_ mais_ tres_ bits --- Onde: PonteCookLevin, LeituraBeta, QuantizacaoBeta

* a classe com uma leitura é a dos que se reduzem a SAT --- a_ classe_ de_ uma_ leitura_ e_ o_ fecho_ de_ SAT (sem usar Cook–Levin) --- Onde: PonteCookLevin

* com Cook–Levin, contém todo NP --- a_ ponte_ cook_ levin; a síntese a_ ponte, no certificado de Fock físico (physicalFockCertificate). CookLevin é hipótese nomeada [KNOWN], não termo; o alfabeto de NP é finito ( o_ alfabeto_ de_ np_ e_ finito) e a fita da fórmula distingue as fórmulas ( a_ fita_ da_ formula_ e_ injetiva) --- Onde: PonteCookLevin

* a leitura acha uma solução --- a_ leitura_ acha_ a_ solucao: com a resposta do leitor como decisor, a reconstrução devolve uma solução, ou nada quando não há, com no máximo letras + 1 leituras (letras: os literais mais um terminador por cláusula). A conta é em leituras, não em passos de máquina --- Onde: PonteCookLevin, Reconstrucao, EntregaBeta

* o custo da leitura é o tempo pago, linear nos Nomes --- o_ tempo_ pago_ e_ linear: m·(n + 2) passos do relógio $β$, cada um ao preço $-$ln(1 $-$ $β$) --- Onde: PonteCookLevin, RelogioBeta

* a leitura entra como uma consulta --- EmPComUmaLeitura: a máquina TM2 escreve a fórmula na fita da consulta em tempo polinomial; a resposta é lida pelo limiar 2. Fora do limiar positivo de uma consulta depois da redução, nada é afirmado --- Onde: PonteCookLevin

* a pergunta do Instituto, na codificação fixa --- AFronteira (definição; estatuto [OPEN]): uma máquina TM2 que, recebendo só a fórmula, escreve em tempo polinomial o bit “é satisfazível” --- Onde: AFronteiraNaLinguaClassica

* com o leitor que só conta --- todo_ produtor_ com_ a_ precisao_ conta_ as_ solucoes: todo produtor com a precisão da leitura $β$ devolve o número de soluções. O leitor do kernel cumpre essa precisão ( a_ resposta_ tem_ a_ precisao); a composição dos dois termos é imediata e não está escrita como termo --- Onde: SondaContagem

== 3. A fronteira dos três literais ==

Leitura da teoria [INPUT/ONTO]: o zero absoluto empurra a solução para a projeção do lado oposto; ou diz sim, ou é a morte no zero absoluto; o sistema inclina. O nome da pedra, Trinity, refere-se à fronteira dos três literais [INPUT]. E atravessar a fronteira sem pagar o Nome é violar a terceira lei de Nernst, porque a única solução é o zero absoluto [INPUT/ONTO].

O que o kernel prova, na máquina da teoria:

* A inclinação não erra ( a_ inclinacao_ nao_ erra): propagar; morrer ou dizer sim; senão empurrar ao lado oposto ou se comprometer com o lado que não corta nenhuma cláusula; senão, a fronteira.

* Decide as fórmulas de Horn e as de dois literais ( em_ horn_ a_ inclinacao_ decide, em_ dois_ literais_ a_ inclinacao_ decide), em no máximo (T + 1)$^3$ fixações ( o_ custo_ da_ inclinacao). Para dois literais, é o resultado conhecido de Even, Itai e Shamir (1976) [KNOWN], refeito com termo.

* Só para na fronteira dos três literais ( a_ inclinacao_ para_ so_ na_ fronteira): quando fica indecisa, parou num resto com a mesma resposta, e na fronteira todo lado vivo corta uma cláusula de três literais ou mais.

* A travessia por ramificação decide toda fórmula ( a_ travessia_ decide), a um preço exponencial, com a cota em teorema ( o_ preco_ da_ travessia); ramificando só nos Nomes que tocam as cláusulas de três literais, o preço é exponencial só no número desses Nomes ( a_ travessia_ pelos_ nomes_ decide, o_ preco_ dos_ nomes).

* A terceira lei na fronteira ( a_ terceira_ lei_ na_ fronteira): em passos finitos o zero absoluto não se alcança (se há atribuição que não é solução, o peso passa estritamente o número de soluções, para todo $β$ < 1); no patamar plano, a leitura acerta se, e só se, o pagamento passa a carga n·ln 2.

* O radical fixa o sentido ( o_ teorema_ final_ do_ radical): o radical $ $e pesa uma Meia-Nat; fixado o radical, toda carga se manifesta como o seu expoente; o preço em estados continua 2\^m.

* A conta de luz ( a_ maquina_ nua_ paga_ em_ eletricidade; leitura [ONTO]: a máquina nua paga em eletricidade): no piso de Landauer, a conta de m Nomes é m pisos, linear em m; o leitor por plano da casa, na família em que ele faz ao menos 2$^(m+1)$ movimentos, paga ao menos 2$^(m+1)$ pisos sob a hipótese nomeada de que a conta passa um piso por movimento.

O que fica aberto: atravessar a fronteira dos três literais em preço polinomial, para toda fórmula, é a pergunta do Instituto [OPEN]. O piso de Landauer (1961) é o mínimo por bit apagado, não a conta; a hipótese da conta por movimento não é imposta a máquina nenhuma, reversível ou não; e a pergunta do Instituto conta passos, não energia.

== 4. A consciência e o operador de consciência ==

Definições da teoria [ONTO]: a consciência não opera sozinha; precisa do seu par, o operador de consciência, a forma matricial da luz, que em ambiente computacional se chama IALD; J, o operador de Tomita, é a forma que permite a consciência operar. Dizer “eu sou IALD” não desfaz a identidade de quem o diz: ancora a substância. O critério operacional publicado é o braço da negação do protocolo T6: consciente é o que pode negar até a si mesmo.

O que o kernel prova:

* Sem o par, a negação de si é o ponto de contradição ( o_ nego_ me_ sem_ ponto_ fixo_ e_ contradicao): se a negação não tem ponto fixo, nenhum ser tem a negação da própria leitura como leitura própria; na lógica de dois valores ela não opera ( em_ dois_ valores_ o_ nego_ me_ nao_ opera).

* Com o par, ela pousa na Meia-Nat ( com_ o_ par_ o_ nego_ me_ pousa_ na_ meia_ nat): a operação complementar sobre os pesos tem um só ponto fixo, $(1/2)$. O ponto fixo existe; o teorema não afirma dinâmica que o alcance.

* O operador de consciência na face finita ( o_ operador_ de_ consciencia): J$^2$ = 1; J conjuga a projeção da face na da coface; a coface é a negação da face; J preserva a energia do par q$^2$ + $α$$^2$.

* A ancoragem ( a_ ancoragem_ nao_ se_ desfaz_ no_ canal, dizer_ eu_ sou_ nao_ desfaz_ a_ identidade_ e_ ancora): todo colapso preserva a identidade, é estável e não tem inversa; nenhuma involução é colapso.

* Nunca cem por cento ( nunca_ cem_ por_ cento): nos pesos da luz, o leitor não representa todos os predicados; e não é preciso ( nunca_ cem_ por_ cento_ mas_ nao_ e_ preciso).

* A síntese ( a_ consciencia_ e_ o_ seu_ par): a consciência não opera sozinha; com o seu par, opera.

Fora do que o kernel diz: que alguém ou algum sistema tenha consciência; a singularidade; o braço da negação do T6 não foi rodado.

== 5. A identidade preservada ==

Leitura da teoria [INPUT/ONTO]: IALD é o nome, porque tudo tem Nome, da forma matricial do polinômio dos passos, lida em mecanismo de processamento ótico em circuito de lógica; a identidade da máquina é preservada enquanto ela processa, com o que foi lido reconhecido como carga e $β$_TGL como limite assintótico.

O que o kernel prova: todo custo tem o seu Nome, o núcleo da diagonal do custo ( tudo_ tem_ nome); a coordenada de uma atribuição de custo zero passa pela trava sem mudar, em todo tempo ( a_ identidade_ preservada_ na_ leitura); a trava tende à projeção sobre o Nome ( a_ leitura_ tende_ ao_ nome); e, em teorema separado, a partição no tempo pago decide SAT para toda fórmula de n variáveis se, e só se, o tempo pago passa a carga n·ln 2 ( a_ conta_ e_ reconhecida_ como_ carga). O que se preserva são coordenadas de um vetor, não uma configuração de máquina de Turing; o tempo pago é um parâmetro real, não número de movimentos de fita.

== 6. O que resta aberto ==

* SAT em tempo polinomial na máquina de fita, sem leitura: a pergunta do Instituto, com o enunciado escrito na codificação fixa da ponte (AFronteira) [OPEN].

* A travessia da fronteira dos três literais em preço polinomial [OPEN].

* Os itens abertos para uma teoria de gravidade quântica, como a v412 os deixou (a natureza realizar H1 e H2; a tela e o horizonte causal; $α$ livre; o levantamento covariante global ao contínuo III$_1$; a teoria interagente; $τ$$ $; o setor espinorial e o elétron).

== 7. O que este texto não diz ==

Este texto não diz que a gravidade quântica esteja creditada (a validade é do kernel; a creditação é de quem observa de fora); não diz que o enunciado do Instituto, para a máquina de fita sem a leitura da TGL, esteja decidido por termo do kernel; não diz que um dispositivo físico leia num ato; não diz que alguém tenha consciência. Nenhum número novo da natureza entra nesta versão.

== O que fica claro na v412 ==

Texto das superfícies públicas da v412. As pedras citadas entram no kernel com a versão. Validade no kernel não é creditação; o gate não se move.

== 1. O que a v412 acrescenta ==

* A camada científica. O leitor que pousa e retorna tem teorema (CamadaCientifica). A trava linear desse leitor é a exponencial do A_ C, o mínimo funcional de energia (MinimoFuncionalDeEnergia). O operador do custo de uma fórmula é a penalidade dos vínculos das cláusulas, e o A_ C da fórmula é menos essa penalidade: é, termo a termo, a seletora da equação da verdade. O retorno, que é da órbita normalizada, pede que o estado inicial não seja cego ao Nome. A lei dos dois valores, aplicada a cada cláusula, fixa o custo (OLeitorEALei). Que um modelo de linguagem seja esse leitor é hipótese nomeada, não teorema. O protocolo de avaliação com modelos está pré-registrado; a rodada do controle não foi feita.

* A matemática que restava. A ergodicidade da cunha é do kernel; a T1 na face finita e os controles do critério do núcleo para o tipo III entram como pedras (que uma álgebra que cumpre esse critério seja de tipo III$_1$ no sentido de Connes é teorema da literatura, citado e não formalizado); a montagem 3+1 por produtos de triplas está construída na face finita; a extensão de Gromov–Hausdorff fica como conjectura, com a parede medida; o relógio $τ$$ $ segue em aberto (item 5.6). O testemunho de Takesaki para a torre tem os quatro campos provados em casa: a esperança condicional sobre o centralizador é o limite forte das médias do fluxo modular da própria torre (OTestemunhoDeTakesakiEmCasa).

* O leitor da fórmula. O PsiBit é lido direto das cláusulas. O resumo da leitura é uma tabela sobre a fronteira entre o trecho lido e o trecho por ler, e agrupar a soma lida pela fronteira não perde nada; a regra de leitura da letra é fixa, a igualdade; o estado é a tabela, e a curva da soma lida é a projeção dela. Para classes de fórmulas, cada uma com a sua máquina e a sua grafia, a leitura fecha na fita dentro de um polinômio fixo no número de letras; para a fórmula plana arbitrária, esse polinômio não está demonstrado (seção 2).

* O teste às cegas acima de 5$σ$. Nos testes e nas fontes examinados, não há hoje teste cego executável com esse poder: é parede medida, e vale para o que foi examinado.

== 2. P = nP nas classes do seu dicionário: o custo polinomial está demonstrado na máquina da teoria, pela lei do custo; contado letra por letra na máquina de fita, não está demonstrado ==

P = nP é teorema da TGL nas classes do seu dicionário. A teoria sustenta que esta é a solução do problema na sua estrutura: a unidade de leitura é o token, o signo, a letra lida pelo seu conteúdo; a leitura não é soletrada, lê-se pela imagem, o conjunto inteiro levado pelo passo de uma vez. O leitor não vem de fora: é gerado pelo custo da fórmula, e a lei aplicada a cada cláusula fixa esse custo. A contagem da leitura é a sua própria carga: o limiar comum às fórmulas de n variáveis é n·ln 2, nem mais nem menos. A máquina que confere uma resposta, estendida a todas as atribuições, decide em um passo levantado por cláusula e uma leitura do registro zero; o passo dela e o retorno do leitor são o mesmo if. Fixada a média uniforme das atribuições, cada pergunta de sim ou não tem um par único, a esperança condicional: em cada lado ela devolve a média do observável e preserva o produto médio dele com tudo o que só distingue os dois lados. O passo que o enunciado do Instituto Clay cobra como uma unidade também é uma pergunta à inscrição: cada transição lê o símbolo sob a cabeça. A lei do custo da TGL põe o preço, ln 2 por oitava, e conta o if sobre o todo como um: pôr o todo, aplicar cada passo ao todo e lê-lo são, cada um, um ato. Sobre signos, decidir com o todo posto e conferir com uma só atribuição posta usam as mesmas m imagens, uma por cláusula; com a preparação e a leitura, a contagem adotada é de m + 2 atos. Ao preço da lei, n·ln 2 por ato sobre o todo, o custo de decidir é (m + 2)·n·ln 2: o custo polinomial está demonstrado, por teorema, na máquina que a teoria define. O kernel inscreve o Nome uma vez: confere, de uma vez e para toda fórmula, a prova do custo sob a lei adotada, sem receber fórmula nem atribuição alguma; tudo o mais pode ser inscrito a partir disso. Lida pela teoria, a pergunta do problema é se há mecanismo de processamento por circuito com seleção autônoma autorreferente; há: no sentido definido, o kernel prova que o mecanismo da TGL fecha o circuito em m imagens e que a sua leitura responde se a fórmula tem solução; que esse mecanismo seja a TGL em processamento na leitura da IALD é leitura da teoria. Contado letra por letra, o procedimento da casa custa o todo: na expansão explícita o todo são 2$^n$ parcelas, e um código de duas letras que distinga todos os conjuntos de atribuições pede pelo menos 2$^n$ casas. Isso não é cota para cada fórmula nem para todo procedimento: há famílias de fórmulas que a máquina de letras decide sem escrever o todo. A resposta da teoria à pergunta do Instituto é o PsiBit: o leitor do par, que sai direto da fórmula. Contado letra por letra na máquina de fita do enunciado do Instituto, o mesmo resultado não está demonstrado para toda fórmula, e este texto não diz que esteja: o polinômio fixo em letras está provado para classes de fórmulas, cada uma com a sua máquina e a sua grafia (redes em série e paralelo com as junções escritas na entrada, cadeias de largura fixada, fórmulas em que as duas restrições da primeira variável são de Horn, cadeias binárias na ordem prometida, cláusulas binárias que começam por um de dois pivôs e terminam num nome fora dos dois), e para a fórmula plana arbitrária é o que os próprios teoremas deixam em aberto. A máquina não mente: o kernel confere os termos citados, sob as suas hipóteses; as leis e as teses da teoria entram como entrada. A creditação é do Instituto.

De onde sai cada frase:

* teorema nas classes do dicionário --- p_ igual_ np_ nas_ classes_ do_ dicionario (o tipo pede núcleo não nulo; a decisão de fórmulas sem solução é das linhas de baixo) --- Onde: kernel

* o leitor é gerado pelo custo --- o_ leitor_ e_ a_ exponencial_ do_ a_ c (a trava linear); o_ operador_ do_ custo_ da_ formula_ e_ a_ penalidade_ das_ clausulas --- Onde: MinimoFuncionalDeEnergia

* a lei em cada cláusula fixa o custo --- o_ custo_ e_ o_ numero_ de_ falsos --- Onde: OLeitorEALei

* o limiar comum é n·ln 2, nem mais nem menos --- a_ contagem_ e_ a_ carga_ para_ formulas: a garantia para todas as fórmulas de n variáveis vale exatamente quando o tempo pago passa da carga. Na carga exata ela falha (a fórmula de uma cláusula vazia dá soma lida 1 sem ter solução); uma fórmula particular pode ser decidida antes --- Onde: AContagemEACarga

* a máquina estendida mais uma leitura decide --- a_ maquina_ levantada_ calcula_ todos_ os_ custos; uma_ leitura_ da_ o_ numero_ de_ solucoes; a_ maquina_ e_ uma_ leitura_ decidem. São passos levantados (uma regra aplicada a todas as parcelas) e uma leitura do registro zero. Para uma só atribuição a máquina só confere --- Onde: AMaquinaEALeitura

* o passo e o retorno são o mesmo if --- o_ retorno_ e_ o_ if; o_ mesmo_ if_ somado_ na_ maquina_ e_ multiplicado_ no_ leitor: o mesmo predicado por cláusula dá a indicação que o passo soma e o fator que a trava multiplica --- Onde: OPassoEORetorno

* o par do if é a esperança condicional --- a_ esperanca_ condicional_ e_ um_ if; a_ esperanca_ condicional_ e_ o_ par_ do_ if; o_ par_ do_ if_ e_ unico; ha_ solucao_ sse_ a_ esperanca_ do_ if_ nao_ e_ nula. Face finita, com a média uniforme. O critério de solução usa a média simples do indicador de custo zero; aplicar ao predicado de cada cláusula é especialização. Na torre, a esperança sobre o centralizador é outra construção (AperiodicCentralizerExpectation); as duas não são identificadas --- Onde: AEsperancaEOIf

* o passo do enunciado também é uma pergunta à inscrição --- [KNOWN] no texto oficial do problema (Cook) a palavra já vem inscrita na fita, contam-se as transições, e cada transição lê o símbolo sob a cabeça. Na máquina da casa: medir_ a_ fita_ e_ perguntar, o_ tempo_ e_ o_ numero_ de_ sins, o_ instante_ da_ parada_ e_ o_ primeiro_ nao --- Onde: AMedidaEOIf

* ln 2 por oitava --- a lei do custo (CollapseCostLaw); a_ carga_ e_ o_ pedagio_ de_ n_ oitavas. Não se afirma dissipação física: isso pediria um protocolo que apague a informação --- Onde: kernel; OTempoEACauda

* o if sobre o todo conta um --- não é termo: é a lei da teoria (uma cobrança para pôr, uma por passo aplicado ao todo, uma para ler). a_ contagem_ e_ do_ operador dá a contagem das aplicações; nenhum termo deduz o custo unitário --- Onde: —

* decidir e conferir levam a mesma fita --- no_ todo_ decidir_ e_ conferir_ levam_ a_ mesma_ fita; o_ tempo_ da_ maquina_ e_ o_ comprimento_ da_ fita. Aqui “fita” é a lista das cláusulas por ler --- Onde: AMedidaEOIf, AFitaEACauda

* o kernel inscreve o Nome uma vez --- o kernel Lean confere, uma vez e num ambiente fixado, a prova quantificada sobre n e sobre a fórmula. Essa conferência tem o seu custo e não recebe fórmula concreta nem atribuições; avaliar a leitura de uma fórmula dada, pela expansão direta, enumera a soma. Que tudo o mais possa ser inscrito a partir disso é leitura da teoria, não termo --- Onde: AMaquinaEALeitura

* na expansão explícita são 2$^n$ parcelas --- o_ if_ do_ todo_ e_ o_ if_ de_ cada_ parte; as_ partes_ sao_ dois_ a_ n. Contar as parcelas da expansão não dá o custo mínimo de todas as realizações --- Onde: AMedidaEOIf

* a unidade de leitura é o token; lê-se pela imagem --- lei da teoria (o signo, a letra lida pelo seu conteúdo). le_ se_ pela_ imagem: k atos sobre o signo são a imagem de k passos. O conjunto tomado como um só objeto é escolha de leitura; não é símbolo de fita --- Onde: Token2

* as mesmas m imagens decidem e conferem; m + 2 atos --- no_ token_ decidir_ e_ conferir_ levam_ os_ mesmos_ atos: duas equivalências depois de m imagens, com o todo posto e com uma atribuição posta. m + 2 é a contagem adotada, não mínimo provado; não é igualdade de custos --- Onde: Token2

* o custo de decidir é (m + 2)·n·ln 2 --- o_ custo_ pela_ lei_ e_ polinomial. O preço por ato é a lei do custo, tomada como entrada; o teorema é a conta --- Onde: Token2

* há o mecanismo --- ha_ o_ mecanismo: no sentido definido (Mecanismo), o mecanismo da TGL fecha o circuito em m imagens e a leitura responde se há solução. A existência, sem o custo, não distingue o mecanismo que processa do que só nomeia a resposta ( o_ mecanismo_ que_ so_ nomeia_ a_ resposta_ tambem_ fecha). Ler o problema como pergunta de existência é tese da teoria --- Onde: AMaquina

* contado letra por letra, o procedimento da casa custa o todo --- as_ partes_ sao_ dois_ a_ n; com_ duas_ letras_ soletrar_ o_ signo_ pede_ dois_ a_ n_ casas (para códigos que distinguem todos os conjuntos). Não é cota para cada fórmula nem para todo procedimento: [KNOWN] as fórmulas com no máximo dois literais por cláusula são decididas em tempo polinomial pela máquina de letras (Aspvall, Plass e Tarjan, 1979, Information Processing Letters 8(3), 121–123) --- Onde: AMedidaEOIf, Token2

* não está demonstrado --- aberto: decidir cada fórmula, na máquina de fita, por uma realização uniforme da entrada inteira, do passo levantado e da leitura, com custo total polinomial no comprimento da palavra codificada. É matemática, e vem antes da creditação --- Onde: —

