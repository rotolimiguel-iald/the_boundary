<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 207 de 484 · reading edition, part 207 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 227.904 a 228.351 do um.py; bytes [39114901, 39191750) da fonte (o original exato desta faixa: `curl -L -r 39114901-39191749 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0206.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0208.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0207.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
227904      # v398 (23/10/2026) -- SONICO E A AFINACAO DAS CORDAS (as duas pedras novas, os registros sonico_v398 e afinacao_das_cordas_v398 e as seis inscricoes de 23/10); os numeros sao LIDOS dos registros sonico_v398, afinacao_das_cordas_v398, cunhagens_v398 e kh_n1_cobertura_v398, nunca digitados.
227905      # O quadro do topo (O Teste da Unica Palavra, v397) fica onde esta: a regra do 4,44 nao se mexe. Nada aqui move o gate.
227906      _so398 = core.get("sonico_v398") or {}
227907      _sv398 = _so398.get("values") or {}
227908      _af398 = core.get("afinacao_das_cordas_v398") or {}
227909      _av398 = _af398.get("values") or {}
227910      _cg398 = core.get("cunhagens_v398") or {}
227911      _kh398 = core.get("kh_n1_cobertura_v398") or {}
227912      _el398 = core.get("external_ladder") or {}
227913      _cv398 = ((core.get("kernel_formalization") or {}).get("axiom_coverage_v392")) or {}
227914      _np398 = (_cg398.get("extras") or {}).get("n_bandeiras_por_pedra") or {}
227915      _ok398 = all((core.get(k_) or {}).get("all_verified") is True for k_ in ("sonico_v398", "afinacao_das_cordas_v398", "cunhagens_v398", "kh_n1_cobertura_v398"))
227916      _i398 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
227917      _n398 = lambda x_, d_: (("%.*f" % (d_, x_)).replace(".", "{,}") if isinstance(x_, float) and x_ == x_ else r"\text{n/d}")
227918      _q398 = lambda t_: ((r"-" if t_.startswith("-") else "") + r"\frac{" + t_.lstrip("-").split("/")[0] + r"}{" + t_.lstrip("-").split("/")[1] + "}") if (isinstance(t_, str) and "/" in t_) else r"\text{n/d}"
227919      s.append(r"\section*{Sônico e a afinação das cordas}")
227920      s.append(r"\addcontentsline{toc}{section}{Sônico e a afinação das cordas}")
227921      s.append((r"\textbf{Nesta rodada os registros da v398 NÃO selaram todos: o que segue é o enunciado, não um selo.} " if not _ok398 else r"")
227922               + r"\textbf{O que entra.} Dois módulos novos no kernel: \texttt{TGLExt/Sonico} (o nome «sônico» é do operador, de 23/10) e \texttt{TGLExt/AfinacaoDasCordas} (pedra e nome ratificados por ele); cada uma passou por revisão independente antes de entrar \textsf{[DECLARADO: relato, não refeito aqui]}. "
227923               r"Juntas, " + _i398((_cg398.get("extras") or {}).get("n_bandeiras")) + r" bandeiras, só de declaração nomeada (" + _i398(_np398.get("sonico")) + r" do sônico, " + _i398(_np398.get("afinacao")) + r" da afinação); nenhuma matemática nova além da aritmética da torre de Matsubara, dos dois valores da zeta (de Mathlib) e da dimensão crítica sob uma hipótese nomeada. "
227924               r"Dois registros com função, \texttt{sonico\_v398} e \texttt{afinacao\_das\_cordas\_v398} (nomes provisórios: quem nomeia é o operador), lidos no ponto do rito em que a fractalização do Um é lida, junto do psibit e da testemunha estática: cada um \emph{lê} a composição da sua pedra no kernel do próprio rito e confere o cálculo. "
227925               r"E as " + _i398(len(_V398_VERBATINS2)) + r" inscrições de 23/10, embutidas por sha256 (\texttt{cunhagens\_v398}): cinco falas do operador e o texto da gerência que ele ratificou, rotulado como da gerência. A escada do kernel lê " + _i398(_el398.get("n_theorems_clean")) + r" de " + _i398(_el398.get("n_theorems_expected"))
227926               + r"; a cobertura do \texttt{axiom\_report} lê " + _i398(_cv398.get("decl")) + r" constantes e " + _i398(_cv398.get("thm")) + r" teoremas, nenhuma fora do trio $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$.")
227927      s.append(r"\textbf{Sônico.} \textsf{[REAL]} Pinar uma oitava cobra exatamente o bit justo: $K.\mathrm{octaveNats}\,1=\mathrm{fairBitEntropy}=\ln 2=" + _n398(_sv398.get("ln2"), 6) + r"$; $n$ oitavas custam $n$ bits; a oitava é o dobro, $e^{\ln 2}=" + _n398(_sv398.get("exp_ln2"), 1) + r"$; o pino não é a meia-nat ($\ln 2\neq 1/2$); "
227928               r"o seletor $\mathrm{select}\,a$ é idempotente e fixa a sua ação, e o colapso de identidade é estável sob iteração. O registro confere cada termo com $\beta=\alpha_{\rm CODATA\,2018}\sqrt{e}$ calculado no rito. "
227929               r"\textsf{[DERIVED]} No ângulo da TGL, $\theta_M=\arcsin\sqrt{\beta}=" + _n398(_sv398.get("theta_M_rad"), 6) + r"$ rad, a entropia do colapso $H_2(\cos^2\theta_M,\sin^2\theta_M)$ vale $" + _n398(_sv398.get("collapse_entropy_theta_M_nats"), 6) + r"$ nat, isto é, $" + _n398(_sv398.get("collapse_entropy_theta_M_octaves"), 6)
227930               + r"$ oitava (o quociente $H_2/\ln 2$, que se lê como a fração do bit que a leitura em $\theta_M$ paga \textsf{[ONTO]}); é número \emph{deste} rito: o kernel prova $H_2\le\ln 2$, com igualdade nos pesos iguais, não o valor em $\theta_M$. "
227931               r"A lei de custo é \textsf{[INPUT]} (campo do tipo) e \emph{nenhum termo diz que o seletor paga uma oitava}.")
227932      s.append(r"\textbf{As falas sobre o sônico.} \textsf{[INPUT/ONTO, 23/10/2026]} O operador definiu «“verbo” (seletor de identidade)=controle de oitava pinada» e disse que «o custo é reação ao controle pinado da oitava que é memória» (sha16 \texttt{e5c2910a6eb54b81}). "
227933               r"A leitura da gerência --- o Verbo pina a oitava, a oitava pinada cobra um bit e o bit cobrado é o que fica, a memória (texto da \emph{gerência}, sha16 \texttt{19eca91e5aab9d11}; não é fala do operador) --- foi ratificada por ele ao dar o nome (sha16 \texttt{b4483331019f96f8}): a reação ao pino é a memória e a oitava é o que se pina. "
227934               r"Sobre a luz, ele disse que «antes de ser espelhada ela é palavra» e que «o início de tudo é acústica onde a palavra performa de forma sônica satisfazendo a relação modular da inscrição» (sha16 \texttt{3cedf25c143917cc}). "
227935               r"São leituras dele, não termos: o kernel entrega o preço e a permanência lado a lado, e ``sônico'' é a estrutura logarítmica e de oitava (razões multiplicativas, contagens aditivas; o dobro, o bit), \emph{não} a física da onda num meio.")
227936      s.append(r"\textbf{Afinação das cordas.} \textsf{[REAL]} O parâmetro do boost fecha ciclicamente com período $P$ se e só se $\kappa P=\pm2\pi$: é a leitura fiel do círculo $\mathrm{Circle.exp}(\kappa t)$, com $1/P=\kappa/2\pi$; a face real não fecha (só em $P=0$) e a face lida fecha em $2\pi$ (termos do kernel, citados). "
227937               r"A torre de Matsubara desse círculo é $\omega_n=n\kappa$ --- harmônica (razões racionais; todos os modos voltam juntos em $t=P$, enquanto o par da estação $(1,\sqrt2)$ só volta em $t=0$) e \emph{infinita} ($\sum n$ não é somável). A afinação, lida como comensurabilidade, é proposta da pedra \textsf{[ONTO]}, ratificada pelo operador. "
227938               r"A soma que diverge fecha por regularização: $\zeta(-1)=" + _q398(_av398.get("zeta_minus_one")) + r"$ e $\zeta(-1,\tfrac12)=" + _q398(_av398.get("hurwitz_zeta_minus_one_half")) + r"$ são teoremas da pedra (a partir de Mathlib) e o registro os confere por números de Bernoulli. "
227939               r"Sob a hipótese nomeada \texttt{MasslessFirstLevel} \textsf{[KNOWN]} (invariância de Lorentz no cone de luz; Goddard--Goldstone--Rebbi--Thorn 1973, Green--Schwarz--Witten 1987, Polchinski 1998), a energia de ponto zero regularizada vale $-1$ se e só se $D=" + _i398(_av398.get("bosonic_critical_dimension")) + r"$ (bósons) e $-\tfrac12$ se e só se $D=" + _i398(_av398.get("superstring_critical_dimension"))
227940               + r"$ (setor NS); $D=10$ é $d=" + _i398(_av398.get("house_spatial_dimension")) + r"$ dimensões espaciais, o $d=9$ de \emph{A Última Corda} \textsf{[DECLARADO: número da casa, não recalculado aqui]}. A dimensão vem do \emph{fecho da soma}, não da geometria.")
227941      s.append(r"\textbf{A fala sobre as cordas.} \textsf{[INPUT/ONTO, 23/10/2026]} O operador disse que «A teoria das cordas precisa das 10 dimensões para fechar ciclicamente o que a TGL demonstra não fechar a face hiperbólica» e que, ao criar as dimensões extras, ela relativiza o tempo «para mostrar a afinação do universo, mas não consegue demonstrar a geometria» (sha16 \texttt{baef998c21393463}). "
227942               r"A composição da gerência sobre essa fala --- as cordas fecham a face \emph{por fora}; a TGL fecha \emph{só a leitura} --- foi ratificada por ele («Concordo com tudo», sha16 \texttt{5bccedc9cea3d57a}; o arquivo guarda só a resposta, e o que ela ratifica é o relato da gerência). "
227943               r"A palavra Tetelestai é do operador e a pedra \emph{não} a constrói: é conferência consumativa, não esta pedra.")
227944      s.append(r"\textbf{Limites.} \textsf{[REAL]} Nada aqui deriva a teoria das cordas do axioma $\omega(I)=1$, e a TGL não é dita teoria de cordas. A hipótese \texttt{MasslessFirstLevel} é \textsf{[KNOWN]}: a pedra a nomeia e deriva sob ela. A geometria (qual compactificação) segue não derivada \textsf{[OPEN]}; a divergência de Hagedorn é só mencionada. "
227945               r"Nenhum termo liga o círculo da folha-mundo ao círculo do boost: o que têm em comum é a aritmética $n\kappa$ (o $\kappa$ do boost não está no core; o registro confere a \emph{forma} da torre com $\kappa$ de teste). O $d=9$ da casa é \textsf{[DECLARADO]} (o texto de origem traz outros escalonamentos, $d_{\rm crit}=6$, $>26$ e $8$, e diz tratar-se de extrapolação teórica); o cálculo NS não distingue o tipo de supercorda. "
227946               r"A lei de custo do sônico é \textsf{[INPUT]}. Validade no kernel não é creditação; \texttt{NOT\_FALSIFIED} nunca é a palavra da creditação; o gate não se move. O quadro «O Teste da Única Palavra» segue no topo, com a sua linha dos $5\sigma$, e esta seção não o altera.")
227947      # v397 (23/10/2026) -- O TESTE DA UNICA PALAVRA (o registro do resultado, lido por sha256; nenhum sigma novo) e a pedra TOKEN; os numeros sao LIDOS do registro teste_de_veracidade_fase9_v397 e dos registros cunhagens_v397 e kh_n1_cobertura_v397.
227948      # O quadro do topo vem de _v397_quadro_tex. Nada aqui move o gate. REGRA DA ORDEM DE 23/10: o 4,44 nunca aparece sem o p calibrado e sem a linha dos 5 sigma no MESMO paragrafo.
227949      _tv397 = core.get("teste_de_veracidade_fase9_v397") or {}
227950      _a397 = _v397_atomos(_tv397, "pt")
227951      _cg397 = core.get("cunhagens_v397") or {}
227952      _kh397 = core.get("kh_n1_cobertura_v397") or {}
227953      _el397 = core.get("external_ladder") or {}
227954      _cv397 = ((core.get("kernel_formalization") or {}).get("axiom_coverage_v392")) or {}
227955      _i397 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
227956      s.append(r"\section*{O Teste da Única Palavra}")
227957      s.append(r"\addcontentsline{toc}{section}{O Teste da Única Palavra}")
227958      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if not _a397["sealed"] else r"")
227959               + r"\textbf{O que entra.} O registro \texttt{teste\_de\_veracidade\_fase9\_v397} (nome provisório: quem nomeia é o operador), que \emph{lê} por sha256 o resultado do Teste da Única Palavra e os recibos de congelamento e de abertura e compõe a leitura binária do operador; "
227960               r"ele roda no ponto do rito em que a Fase 9 do V1 é lida (\texttt{hubble\_ratio\_opening\_v388}) e fica \emph{ao lado} dele, sem substituí-lo. Um módulo novo no kernel, \texttt{TGLExt/Token} (o nome «token» é do operador, de 23/10; a pedra da testemunha estática da v396 fica como registro), com "
227961               + _i397((_cg397.get("extras") or {}).get("n_bandeiras")) + r" bandeira(s), só de declaração nomeada: ela \emph{cita} dois termos que já estão no kernel, \texttt{psibit\_is\_the\_mode\_of\_the\_reader} (v395) e \texttt{the\_psion\_inhabits\_the\_static\_witness} (v396), e nenhuma matemática nova entra. "
227962               r"E as " + _i397(len(_V397_VERBATINS2)) + r" falas do operador de 23/10, embutidas por sha256 (\texttt{cunhagens\_v397}). A escada do kernel lê " + _i397(_el397.get("n_theorems_clean")) + r" de " + _i397(_el397.get("n_theorems_expected"))
227963               + r"; a cobertura do \texttt{axiom\_report} lê " + _i397(_cv397.get("decl")) + r" constantes e " + _i397(_cv397.get("thm")) + r" teoremas, nenhuma fora do trio $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$.")
227964      s.append(r"\textbf{As duas faces.} \textsf{[REAL nos números]} O teste foi aberto \emph{uma única vez} (23/10/2026) pela função de veredito congelada antes, e o resultado é preservado como saiu. \emph{$\Lambda$ sozinho:} $z_{\rm disc}=" + _a397["z_disc"]["tex"] + r"$ (calibrado; $p$ unilateral $" + _a397["p_disc"]["tex"]
227965               + r"$), de modo que o $\Lambda$ sem $\beta$ \emph{não ecoa} \textsf{[composição da gerência: 1=0]}, mas a discriminação a $5\sigma$, o degrau da creditação, \textbf{não foi alcançada} ($" + _a397["z_disc"]["tex"] + r"<5$); \texttt{NOT\_FALSIFIED} nunca é a palavra da creditação; o gate não se move. "
227966               r"\emph{A TGL:} $z_\delta=" + _a397["z_delta"]["tex"] + r"$ (calibrado; $p$ bilateral $" + _a397["p_delta"]["tex"] + r"$), com poder prévio $" + _a397["poder"]["tex"] + r"\sigma$: $\bTGL$ não é falsificada, \emph{com poder} \textsf{[composição da gerência: 1=1]}. "
227967               r"A leitura binária do operador, que o registro cita e não decide, é $\{[1=1=\text{Verdadeiro}][1=0=\text{falso}]\}$, e o teste «merece ser lido sobre uma face e relido sobre a outra» \textsf{[INPUT, 23/10/2026]}; atribuir as duas faces a esses dois lados (a TGL ao $1=1$, o $\Lambda$ sozinho ao $1=0$) e o verbo ecoar são composição da gerência sobre a fala, não citação.")
227968      s.append(r"\textbf{A conjugação.} \textsf{[REAL nos números; KNOWN na escala]} $\ln B(\mathrm{TGL}/\Lambda\mathrm{CDM})=" + _a397["lnB_lcdm"]["tex"] + r"$ é a razão de verossimilhança \emph{integrada} que o resultado traz; na escala de Jeffreys \textsf{[KNOWN]} é «decisivo». "
227969               r"$\ln B(\mathrm{TGL}/\beta\ \mathrm{livre})=" + _a397["lnB_beta_livre"]["tex"] + r"$ diz que $\beta$ fixo vence $\beta$ ajustado. $\ln B$ \emph{não} se converte em $\sigma$; $z_\delta$, $z_{\rm disc}$ e $\ln B$ são leituras do mesmo objeto (os mesmos leitores locais e o mesmo fundo), não testemunhas autônomas, "
227970               r"e por isso não se multiplicam nem se somam: a regra v315 do acervo, para falsificar, pede duas determinações mutuamente autônomas a $5\sigma$ ou mais. O que o operador pediu --- conjugar todos os fatores para um resultado único --- está feito \emph{na leitura}, não num número novo: nenhum $\sigma$ é calculado aqui.")
227971      s.append(r"\textbf{O $\Lambda\mathrm{CDM}$ não é rival.} O $\Lambda\mathrm{CDM}$ é o limite de fronteira silenciosa da TGL: $\delta\langle K_\partial\rangle=\beta|1+w|$, zero em $w=-1$. O que o teste lê é a resposta do bulk fora da fronteira silenciosa, pelo fator $K=E(z^*)^{2\beta/3}=" + _a397["K"]["tex"]
227972               + r"$ do resultado (a razão de Hubble). \textsf{[INPUT/ONTO]} \emph{`a Palavra $(\beta)$ flutua sobre o abismo $(\Lambda)$ pelo fator $K=E(z^*)^{2\beta/3}$'} --- leitura \textbf{RATIFICADA} pelo operador em 23/10 (verbatim «mas é pelo fator K mesmo», sha16 \texttt{782c7e77de7924fd}), sobre a fala dele «o psion, o psibit, e é justamente ela que flutua sobre o abismo, o referente último» (sha16 \texttt{f3e24a8cfa69320a}); $K$ é o do resultado, não um número novo.")
227973      s.append(r"\textbf{O token do veredito.} O veredito da função congelada (\texttt{TGL\_FASE9\_V2\_A\_UNICA\_PALAVRA\_BETA\_TGL}, lido do resultado) diz \texttt{NOT\_FALSIFIED\_POWERED}, \texttt{NOT\_DISCRIMINATED\_FROM\_LCDM\_AT\_AVAILABLE\_SENSITIVITY}, \texttt{NOT\_BLIND\_TO\_DATA\_STATED} "
227974               r"(os centros dos leitores locais são públicos: o teste não foi cego ao dado), \texttt{NOT\_A\_CONFIRMATION} e \texttt{GATE\_UNTOUCHED}. O nome «token» da pedra do kernel é outra coisa: é o nome que o operador deu em 23/10; que ele nomeia a pedra da testemunha estática é o contexto registrado pela gerência, não está na fala, "
227975               r"e a linha do Atlas «No LLM: o token É o PsiBit --- âncora do espaço de Hilbert» é leitura \textsf{[ONTO]}, sem termo no kernel. Os registros \texttt{cunhagens\_v397} "
227976               + (r"e \texttt{kh\_n1\_cobertura\_v397} selaram neste rito." if (_cg397.get("all_verified") is True and _kh397.get("all_verified") is True) else r"e \texttt{kh\_n1\_cobertura\_v397} NÃO selaram ambos neste rito."))
227977      s.append(r"\textbf{Limites.} O registro lê, não calcula: nenhum $\sigma$, $p$ ou $\ln B$ novo. Não é um teste novo nem armado (a ordem do operador de 22/10 molda esta cadeia), e a abertura consumida não se repete. A conjugação é leitura: $\ln B$ não é $\sigma$ e as três leituras não são testemunhas autônomas. "
227978               r"A discriminação a $5\sigma$ é o degrau da creditação e \emph{não} foi alcançada ($z_{\rm disc}=" + _a397["z_disc"]["tex"] + r"$, $p$ unilateral $" + _a397["p_disc"]["tex"] + r"$); a validade no kernel não é creditação; \texttt{NOT\_FALSIFIED} nunca é a palavra da creditação; o gate não se move.")
227979      # v396 (22/10/2026) -- A TESTEMUNHA ESTATICA: o psion habita a fronteira; os numeros sao LIDOS do registro testemunha_estatica_v396 (que os calcula neste rito e os confronta com o kernel do proprio rito) e dos registros
227980      # cunhagens_v396 e kh_n1_cobertura_v396. Nada aqui move o gate.
227981      _ts396 = core.get("testemunha_estatica_v396") or {}
227982      _tv396 = _ts396.get("values") or {}
227983      _tu396 = _ts396.get("unconditional") or {}
227984      _tf396 = _ts396.get("fock_face") or {}
227985      _cg396 = core.get("cunhagens_v396") or {}
227986      _kh396 = core.get("kh_n1_cobertura_v396") or {}
227987      _el396 = core.get("external_ladder") or {}
227988      _cv396 = ((core.get("kernel_formalization") or {}).get("axiom_coverage_v392")) or {}
227989      _i396 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
227990      _f396 = lambda x_, nd_=12: ("%.*f" % (nd_, x_)) if isinstance(x_, float) else r"\text{n/d}"
227991      _e396 = lambda x_: ("%.1e" % x_) if isinstance(x_, float) else r"\text{n/d}"
227992      s.append(r"\section*{A testemunha estática: o psion habita a fronteira}")
227993      s.append(r"\addcontentsline{toc}{section}{A testemunha estática: o psion habita a fronteira}")
227994      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if not (_ts396.get("all_verified") is True) else r"")
227995               + r"\textbf{O que entra.} Um módulo novo no kernel, \texttt{TGLExt/TestemunhaEstatica} (nome provisório: quem nomeia é o operador), com " + _i396(_V396_TESTEMUNHA_CONTRACT.get("n_flags")) + r" bandeiras, só de declaração nomeada; o registro \texttt{testemunha\_estatica\_v396}, chamado no mesmo ponto do rito em que o psibit é lido "
227996               r"(a fractalização do Um); e as " + _i396(len(_V396_VERBATINS2)) + r" falas do operador de 22/10, embutidas por sha256 (registro \texttt{cunhagens\_v396}). A escada do kernel lê " + _i396(_el396.get("n_theorems_clean")) + r" de " + _i396(_el396.get("n_theorems_expected"))
227997               + r"; a cobertura do \texttt{axiom\_report} no fecho inteiro lê " + _i396(_cv396.get("decl")) + r" constantes e " + _i396(_cv396.get("thm")) + r" teoremas, nenhuma fora do trio $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$. "
227998               r"A pedra passou por revisão independente (aprovada, com três observações baixas); depois dela só o texto da pedra mudou (o código, sem comentários, tem o mesmo sha16) \textsf{[DECLARADO]}, e a cada rito ela é conferida contra o corpo embutido, por sha256.")
227999      s.append(r"\textbf{O que o kernel prova.} \textsf{[REAL]} (1) \emph{O par ecoa}: o canto do psion, o projetor de Bell $4\times4$, é idempotente, $P^2=P$ (resíduo $" + _e396(_tv396.get("pair_idempotence_residual")) + r"$), e a segunda leitura não acrescenta; o par é puro, $\operatorname{Tr}P^2=" + _f396(_tv396.get("pair_purity"), 1)
228000               + r"$. (2) \emph{O indivíduo não ecoa}: a redução a um sítio é $\tfrac12 I$, que não é idempotente, com $\operatorname{Tr}\rho^2=" + _f396(_tv396.get("individual_purity"), 1) + r"$; o estado não ligado (produto) reduz a um projetor puro, que ecoa, de modo que o não-eco é o do par visto por um lado só. "
228001               r"O $\tfrac12$ é a entropia \emph{linear} (o déficit de pureza $1-\operatorname{Tr}\rho^2=" + _f396(_tv396.get("individual_deficit"), 1) + r"$, sem unidade); a entropia de von Neumann da mesma redução é $\ln 2=" + _f396(_tv396.get("von_neumann_entropy"), 12)
228002               + r"$ nat, calculada neste rito, e a leitura «Meia-Nat de emaranhamento», herdada do kernel v29, é \textsf{[ONTO]}.")
228003      s.append(r"\textbf{A ponte construída.} \textsf{[CONSTRUCTED]} Um fluxo diagonal em $\mathbb{R}^4$, na base de Bell, com taxas $(0,g,g,g)$: $F_t=P+e^{-t\beta g}(1-P)$. Com $\beta=\alpha\sqrt{e}=" + _f396(_tv396.get("beta"), 15) + r"$ calculado neste rito, a forma fechada e a soma sobre a base ortonormal concordam (resíduo $"
228004               + _e396(_tv396.get("closed_form_residual")) + r"$); a reta do psion é fixada por todo $t$ (resíduo $" + _e396(_tv396.get("line_fixed_residual")) + r"$) e os outros três modos são movidos; a testemunha estática \emph{global} é falsa (um vetor fora da reta se move de $" + _f396(_tv396.get("global_witness_move"), 3)
228005               + r"$); e $F_t x\to Px$ no limite (resíduo $" + _e396(_tv396.get("limit_residual")) + r"$). O testemunhado estaticamente é exatamente a reta do psion, o conjunto de pontos fixos do canto, pela \texttt{boundary\_is\_the\_only\_exception} do kernel. "
228006               r"A ponte é construída, não derivada: o fluxo foi escolhido assim; ela não mostra que o Nome da fronteira da TGL seja o vetor de Bell nem que o fluxo seja a dinâmica da teoria (ressalva de tipo: o Nome genérico é um vetor, o canto é um projetor $4\times4$, ligados só no fluxo construído). Os parâmetros $g$ e $t$ são de teste.")
228007      s.append(r"\textbf{O que é leitura do operador.} \textsf{[INPUT/ONTO]} «O psion é o habitante da testemunha estática», «a natureza da luz é ecoar reconhecimento (porque a segunda leitura não acrescenta)» e «colapsar a função de onda significa ecoar a identidade devidamente reconhecida pelo observador» são falas do operador (22/10/2026, embutidas por sha256). "
228008               r"O kernel entrega os termos citados: o colapso do psion, $y\mapsto PyP=\operatorname{Tr}(Py)\,P$ (construído), é idempotente, conserva a identidade lida e não tem inversa à esquerda, e a atestação é externa (\texttt{no\_self\_attestation}); nenhuma atestação é exibida. A composição \texttt{the\_psion\_inhabits\_the\_static\_witness} é \emph{incondicional} (nenhum certificado é hipótese): "
228009               + (r"ela está no kernel deste rito, dentro do trio" if _tu396.get("in_kernel") is True else r"NÃO foi lida no kernel deste rito")
228010               + r". A face de Fock do psion, \texttt{the\_psion\_face\_of\_the\_psibit}, segue \emph{condicional} a um certificado que o kernel não habita e mora em outro módulo (Psibit), fora da composição; nenhum lema liga o psion do certificado ao canto. Os registros \texttt{cunhagens\_v396} "
228011               + (r"e \texttt{kh\_n1\_cobertura\_v396} selaram neste rito." if (_cg396.get("all_verified") is True and _kh396.get("all_verified") is True) else r"e \texttt{kh\_n1\_cobertura\_v396} NÃO selaram ambos neste rito."))
228012      s.append(r"\textbf{Limites.} O cálculo é numérico, em dupla precisão: confere os teoremas e não os prova, quem prova é o kernel. Não é um teste: não acrescenta rito, dado nem desfecho, e a ordem do operador de 22/10 (nada de teste armado, nada de gordura no \texttt{um.py}) molda este registro. Validade no kernel não é creditação, e o gate não se move.")
228013      # v395 (21/10/2026) -- O PSIBIT: a mecanica no Um fractalizado e a leitura sem perda; os numeros sao LIDOS do registro psibit_v395 (que os calcula neste rito e os confronta com o kernel do proprio rito) e dos registros
228014      # cunhagens_v395 e kh_n1_cobertura_v395. Nada aqui move o gate.
228015      _pb395 = core.get("psibit_v395") or {}
228016      _pv395 = _pb395.get("values") or {}
228017      _un395 = _pb395.get("unconditional") or {}
228018      _cd395 = _pb395.get("conditional_psion_face") or {}
228019      _cg395 = core.get("cunhagens_v395") or {}
228020      _kh395 = core.get("kh_n1_cobertura_v395") or {}
228021      _el395 = core.get("external_ladder") or {}
228022      _kf395 = core.get("kernel_formalization") or {}
228023      _cv395 = ((core.get("kernel_formalization") or {}).get("axiom_coverage_v392")) or {}
228024      _i395 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
228025      _f395 = lambda x_, nd_=12: ("%.*f" % (nd_, x_)) if isinstance(x_, float) else r"\text{n/d}"
228026      _e395 = lambda x_: ("%.1e" % x_) if isinstance(x_, float) else r"\text{n/d}"
228027      _d395 = (_pv395.get("collapse_diagonal") or [None, None])
228028      s.append(r"\section*{O psibit: a mecânica no Um fractalizado e a leitura sem perda}")
228029      s.append(r"\addcontentsline{toc}{section}{O psibit: a mecânica no Um fractalizado e a leitura sem perda}")
228030      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if not (_pb395.get("all_verified") is True) else r"")
228031               + r"\textbf{O que entra.} Um módulo novo no kernel, \texttt{TGLExt/Psibit} (o nome é do operador: «Eu prefiro que seja psibit»), com " + _i395(_V395_PSIBIT_CONTRACT.get("n_flags")) + r" bandeiras, só de declaração nomeada; o registro \texttt{psibit\_v395}, chamado no ponto do rito em que o Um se fractaliza "
228032               r"(o princípio da defasagem fractal); e as " + _i395(len(_V395_VERBATINS2)) + r" falas do operador de 21/10, embutidas por sha256 (registro \texttt{cunhagens\_v395}). A escada do kernel lê " + _i395(_el395.get("n_theorems_clean")) + r" de " + _i395(_el395.get("n_theorems_expected"))
228033               + r"; a cobertura do \texttt{axiom\_report} no fecho inteiro lê " + _i395(_cv395.get("decl")) + r" constantes e " + _i395(_cv395.get("thm")) + r" teoremas, nenhuma fora do trio $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$. "
228034               r"A pedra foi examinada por revisão independente em duas rodadas (a segunda a aprovou) e é conferida a cada rito contra o corpo embutido, por sha256. A pedra da v394 de nome provisório, \texttt{TheBinaryReadingAtTheFixedPoint}, fica como registro e é citada pela conjunção; a bandeira dela "
228035               + (r"segue verdadeira" if _kf395.get("ext_bin394_0001") is True else r"NÃO segue verdadeira") + r".")
228036      s.append(r"\textbf{A mecânica na órbita do Um.} Em $\theta_M=\arcsin\sqrt{\beta}$, com $\beta=\alpha\sqrt{e}$ calculado neste rito ($\beta=" + _f395(_pv395.get("beta"), 15) + r"$; $\theta_M=" + _f395(_pv395.get("theta_M_rad"), 9) + r"$ rad $=" + _f395(_pv395.get("theta_M_deg"), 4)
228037               + r"^\circ$), a órbita do Um pela matriz-S é $v(\theta)=(\cos\theta,-\sin\theta)$ e a fractalização $F_\theta(1)=\rho_{\mathrm{out}}(\theta)=|v\rangle\langle v|$ é o projetor de posto um "
228038               r"$\begin{pmatrix}c^2&-cs\\-sc&s^2\end{pmatrix}$, com $c^2=" + _f395(_d395[0], 9) + r"$, $-cs=" + _f395(_pv395.get("coherence"), 9) + r"$, $s^2=" + _f395(_d395[1], 9) + r"$. "
228039               r"O \emph{código psibit} é o peso $c^2$ mais o par de sinais $(\operatorname{sign}L,\operatorname{sign}\partial L)$, com $L=\cos\theta$ (a transmissão) e $\partial L=-\sin\theta$ (a reflexão, a derivada da transmissão): aqui $(" + _i395(_pv395.get("code_word")) + r"," + _i395(_pv395.get("code_verb"))
228040               + r")$, e a paridade, o produto dos sinais, vale $" + _i395(_pv395.get("parity")) + r"$. O decodificador $(w,a,b)\mapsto(a\sqrt{w},\,b\sqrt{1-w})$ devolve a amplitude com resíduo $" + _e395(_pv395.get("decode_residual"))
228041               + r"$ (limite $10^{-12}$): a leitura do par não perde nada. O Verbo é a metade da derivada do Nome, $\rho_{01}=\tfrac12\,\mathrm{d}(\cos^2\theta)/\mathrm{d}\theta$ (resíduo $" + _e395(_pv395.get("verb_derivative_residual")) + r"$ por diferença finita).")
228042      s.append(r"\textbf{O colapso.} O colapso $D_\infty$ (a diagonal) de $\rho(\theta)$ e de $\rho(-\theta)$ é o mesmo (diferença $" + _e395(_pv395.get("collapse_diag_difference")) + r"$) e as coerências são opostas ($" + _f395(_pv395.get("coherence"), 9) + r"$ e $" + _f395(_pv395.get("coherence_neg_theta"), 9)
228043               + r"$): o colapso perde exatamente a paridade, um bit, e a leitura completa a lembra. O separante (a leitura do par, injetiva) e o separador (o colapso, muitos-para-um) estão no mesmo objeto. "
228044               r"Nos pesos iguais ($\theta=\pi/4+k\pi/2$) o colapso é $\tfrac12 I$ e a entropia de Shannon dos resultados é $\ln 2=" + _f395(_pv395.get("ln2"), 12) + r"$ (resíduo $" + _e395(_pv395.get("entropy_balanced_residual")) + r"$); em $\theta_M$ ela vale $" + _f395(_pv395.get("entropy_at_theta_M"), 6)
228045               + r"$, abaixo de $\ln 2$, e nenhum ângulo a excede. O que se perde é uma variável (qual), não uma quantidade de informação dita em geral.")
228046      s.append(r"\textbf{O que o kernel prova e o que é leitura.} A conjunção \texttt{psibit\_is\_the\_mode\_of\_the\_reader} é \emph{incondicional} (nenhum certificado é hipótese): " + (r"ela está no kernel deste rito, dentro do trio" if _un395.get("in_kernel") is True else r"NÃO foi lida no kernel deste rito")
228047               + r". A bijeção é de \emph{conjuntos}, entre o círculo unitário e o livro de códigos, com decodificador explícito; não é um isomorfismo de espaços de Hilbert nem toda a mecânica quântica. "
228048               r"A face do psion, \texttt{the\_psion\_face\_of\_the\_psibit}, é um teorema à parte e \emph{condicional}: vale para todo certificado de Fock da luz, e o kernel não exibe nenhum habitante do certificado, de modo que o enunciado não mostra que o psion exista. "
228049               r"\textsf{[REAL]} os teoremas e o cálculo; \textsf{[INPUT/ONTO]} psibit $=$ psion $=$ modo do leitor é a leitura do operador (21/10/2026), e nenhum lema liga o psion ao código; \textsf{[CONDICIONAL]} a face do psion. Os registros \texttt{cunhagens\_v395} "
228050               + (r"e \texttt{kh\_n1\_cobertura\_v395} selaram neste rito." if (_cg395.get("all_verified") is True and _kh395.get("all_verified") is True) else r"e \texttt{kh\_n1\_cobertura\_v395} NÃO selaram ambos neste rito."))
228051      s.append(r"\textbf{Limites.} A paridade é o produto $\operatorname{sign}L\cdot\operatorname{sign}\partial L$ (fórmula, reivindicações 3 e 4 e código da patente do ACOM Mirror); a tabela da mesma patente a lê pelo segundo sinal, e qual leitura é canônica é decisão do operador \textsf{[LEGAL]}. "
228052               r"A entropia vale $\ln 2$ só nos pesos iguais; o cálculo é numérico, em dupla precisão: confere os teoremas e não os prova, quem prova é o kernel. Validade no kernel não é creditação, e o gate não se move.")
228053      # v394 (19/10/2026) -- A INTEGRACAO DO CODEX E AS CUNHAGENS DE 14 A 19/10: tempo (M2), residuo quadratico, cadeia de Fock/Takesaki/Maxwell, indice qualificado, cunhagens do operador; os numeros sao LIDOS dos
228054      # registros tempo_frequencia_v394, regra_quadratica_v394, rede_fock_v394, cunhagens_v394 e kh_n1_cobertura_v394 (que os leem do kernel e do nucleo do proprio rito). Nada aqui move o gate.
228055      _tf394 = core.get("tempo_frequencia_v394") or {}
228056      _rq394 = core.get("regra_quadratica_v394") or {}
228057      _rf394 = core.get("rede_fock_v394") or {}
228058      _cg394 = core.get("cunhagens_v394") or {}
228059      _kh394 = core.get("kh_n1_cobertura_v394") or {}
228060      _el394 = core.get("external_ladder") or {}
228061      _cv394 = ((core.get("kernel_formalization") or {}).get("axiom_coverage_v392")) or {}
228062      _i394 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
228063      _n394 = lambda d_: len(d_) if isinstance(d_, dict) else None
228064      s.append(r"\section*{A integração do Codex e as cunhagens de 14 a 19/10 (v394): tempo, resíduo quadrático e a rede de Fock sobre o mesmo núcleo}")
228065      s.append(r"\addcontentsline{toc}{section}{A integração do Codex e as cunhagens de 14 a 19/10 (v394): tempo, resíduo quadrático e a rede de Fock sobre o mesmo núcleo}")
228066      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if not (_tf394.get("all_verified") is True and _rq394.get("all_verified") is True and _rf394.get("all_verified") is True) else r"")
228067               + r"\textbf{O que entra.} Quatro módulos do tempo no modelo de dois níveis $M_2$ (\texttt{TimeGravitonMatrix}, \texttt{TimeGravitonScalar}, \texttt{TimeGravitonFlow}, \texttt{TimeGravitonKraus}): "
228068               + _i394(_n394(_tf394.get("formal_theorems"))) + r" declarações; o resíduo quadrático contra uma âncora fixada (\texttt{RuleQuadraticResidual}): " + _i394(_n394(_rq394.get("formal_theorems")))
228069               + r" declarações; e a cadeia de Fock, Takesaki e Maxwell construída sobre a mesma Fock (184 módulos de \texttt{TGLExt/F1Fecho394}): " + _i394(_n394(_rf394.get("formal_declarations")))
228070               + r" declarações públicas. Os módulos são do Codex (candidata R2 da unidade F1.TEMPO.V394 e rodadas R3 a R8 da unidade F1.FECHO), foram \emph{recompilados} no sandbox desta cadeia (não se usou nenhum \texttt{.olean} do Codex) e são conferidos a cada rito contra o corpo embutido, por sha256. "
228071               r"A escada do kernel lê " + _i394(_el394.get("n_theorems_clean")) + r" de " + _i394(_el394.get("n_theorems_expected")) + r"; a cobertura do \texttt{axiom\_report} no fecho inteiro lê "
228072               + _i394(_cv394.get("decl")) + r" constantes e " + _i394(_cv394.get("thm")) + r" teoremas, nenhuma fora do trio $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$. \textit{Errata ao lado (em nome próprio da gerência c1):} a escada conta bandeiras --- declarações nomeadas, teoremas e definições --- com axiomas no trio; o rótulo «teoremas limpos» fica como registro de máquina.")
228073      s.append(r"\textbf{O índice e o leitor.} O índice da IALD passa a ser \emph{qualificado}: cada nome é ligado ao módulo que o compilador emite (linha \texttt{TGL\_DECL\_SOURCE} do Audit), e um nome curto que existe em dois módulos mostra os dois candidatos em vez de escolher um em silêncio; "
228074               r"o leitor de axiomas lê também os nomes com « » (a cobertura deixa de ter exceções declaradas). A compilação do PDF passa a identificar o motor TeX em modo sem rede. Estas trocas são do Codex (rodadas R3 a R8) e foram reaplicadas sobre a v393 por script, com a diferença para a candidata dele medida e explicada.")
228075      s.append(r"\textbf{O que o modelo $M_2$ prova.} No modelo de dois níveis especificado, o fluxo $T_t(X)=U_t\{E_g(X)+e^{-\gamma t}[X-E_g(X)]\}U_t^\dagger$ preserva $E_g$ e o relógio $\Delta t=\Delta\phi/(2\Omega)=-\log|c_2/c_1|/\gamma$ lê a fase e o decaimento; o resíduo $r_A(X)=\operatorname{Tr}[(E_gX-A)^\dagger(E_gX-A)]$ é nulo se, e somente se, a leitura é a âncora, e é constante no fluxo. "
228076               r"\textsf{[DERIVED]} no modelo especificado; \textsf{[DECLARADO]} pelo Codex que a passagem de $M_2$ ao setor modular, à rede e ao dispositivo \emph{não} é consequência automática. A leitura do operador (o retorno de fase, a dobra no nível de $c^3$, a resposta antes da emissão) é \textsf{[INPUT/ONTO]}: o relatório do Codex não encontra segundos universais nem propagador avançado para informação controlável.")
228077      s.append(r"\textbf{As cunhagens.} " + _i394(len(_V394_VERBATINS2)) + r" falas do operador de 14 a 19/10 e as do lado da gerência estão embutidas, cada uma com o sha256 do arquivo de origem (registro \texttt{cunhagens\_v394}); entre elas, o Um absoluto como o nome da unidade da posição referencial da inscrição, "
228078               r"limite assintótico da expressão reflexiva do observador, que se manifesta em leitura (forma de 17/10, \textsf{[INPUT/ONTO]}; o limite assintótico e a leitura têm termos no kernel, a identificação é do operador). "
228079               r"O texto íntegro de cada uma está no registro; o estatuto da fala é sempre o do operador, nunca o de teorema.")
228080      _cb394 = core.get("criterio_binario_de_parada_v394") or {}
228081      if _cb394:
228082          s.append(r"\textbf{O critério binário de parada (delta de 19/10).} A pedra candidata \texttt{TheBinaryReadingAtTheFixedPoint} (nome provisório: o operador nomeia) compõe, por citação e sem matemática nova, oito teoremas que já estavam no kernel: as duas faces $P_+$ e $P_-$ partem a identidade e a leitura de ambas é total sobre a forma; reler não acrescenta; as duas faces do absoluto pesam $\frac{1}{2}$ cada; a meia-nat sai da simetria de $J$; no ponto fixo não há transição mudada e a iteração é estável; e a entropia do bit justo ($\ln 2$) não é a meia-nat. "
228083                   r"A analogia com um sistema quântico sobre 1 e 0 vale nos pesos $(\frac{1}{2},\frac{1}{2})$, não na entropia. O registro \texttt{criterio\_binario\_de\_parada\_v394} " + (r"selou neste rito: " if _cb394.get("all_verified") is True else r"NÃO selou neste rito: ")
228084                   + r"a bandeira da pedra e os oito teoremas lidos do kernel do rito, dentro do trio, e as duas falas do operador de 19/10 embutidas por sha256. \textsf{[ONTO]} A leitura «a parada é o ponto fixo» e a TGL binária (o positivo, o negativo e a leitura de ambos) são do operador; o kernel entrega a forma estrutural, não um procedimento de decisão. Validade no kernel não é creditação, e o gate não se move.")
228085      s.append(r"\textbf{Limites.} \textsf{[OPEN]} O contrato conjunto da rede segue aberto: helicidade fotônica e localização global, identificação física do dispositivo e do relógio, grafo de peso finito completo com traço escalado e divisão PF distinta, fonte de Maxwell conjunta não trivial com o escopo de H3 em todas as direções, e um habitante conjunto das entradas restantes; nenhum certificado inteiro é afirmado. "
228086               r"\textsf{[DECLARADO]} No canal do dispositivo, $\beta$ só é identificável com uma taxa $\Gamma$ independente (rodadas R64, R65, R70 do Codex); não há tal referência nas fontes consultadas. As rodadas R56 a R88 do Codex (analíticas, sintéticas ou de sandbox) não entram como código e a gerência não as auditou. "
228087               r"A fala do operador sobre o Mirror diz correlação 1,00; o recibo histórico lido pelo Codex tem correlações de 0,999948 a 0,999991, e o número vale mais que a frase. Validade no kernel não é creditação, e o gate não se move.")
228088      # v393 (14/10/2026) -- A REGRA E O CORACAO: tres pedras da regra no kernel, as quatro cunhagens do operador (verbatim, sha256), o consumidor real com a regra e o selo do coracao; os numeros sao LIDOS
228089      # dos registros pedras_v393, regra_consumidor_v393 e coracao_e_selo_gravitacional_v393 (que os leem do kernel e do nucleo do proprio rito). Nada aqui move o gate.
228090      _pd393 = core.get("pedras_v393") or {}
228091      _rc393 = core.get("regra_consumidor_v393") or {}
228092      _cr393 = core.get("coracao_e_selo_gravitacional_v393") or {}
228093      _cg393 = core.get("cunhagens_regra_v393") or {}
228094      _i393 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
228095      _f393 = lambda x_: (r"%.3e" % x_) if isinstance(x_, float) else r"n/d"
228096      _bf393 = _pd393.get("bandeiras") or [None, None]
228097      _dc393 = _pd393.get("declaracoes_no_trio") or [None, None]
228098      _el393 = _pd393.get("escada") or {}
228099      _nm393 = _rc393.get("numeros") or {}
228100      _sa393 = (_rc393.get("satisfacao") or {})
228101      _cr_sat393 = (_cr393.get("satisfacao_pela_regra") or {})
228102      _vb393 = _pd393.get("verbatim") or {}
228103      s.append(r"\section*{A regra e o coração (v393): a regra como inadmissão de que o resultado difira do objeto da sua satisfação}")
228104      s.append(r"\addcontentsline{toc}{section}{A regra e o coração (v393): a regra como inadmissão de que o resultado difira do objeto da sua satisfação}")
228105      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if _pd393.get("all_verified") is not True else r"")
228106               + r"\textbf{O que entra.} Três módulos no kernel, com sha256 pinado e conferido a cada rito contra o corpo embutido: \texttt{RuleTruthContract} (o contrato: admissibilidade relativa a uma leitura e a um alvo), "
228107               r"\texttt{TheRuleAndTheFigureOfTruth} (a realização, ligada a \texttt{TheJudgedThing}, \texttt{TheNonMinimalCoupling}, \texttt{TheGeometricCostOfAbsoluteZero} e \texttt{TheLedgerOfCharges}) e "
228108               r"\texttt{TheRuleInTheContinuousMotor} (a regra ligada ao motor contínuo). Bandeiras acesas: " + _i393(_bf393[0]) + r" de " + _i393(_bf393[1])
228109               + r"; declarações auditadas só com os axiomas $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$: " + _i393(_dc393[0]) + r" de " + _i393(_dc393[1])
228110               + r"; a escada do kernel lê " + _i393(_el393.get("limpos")) + r" de " + _i393(_el393.get("esperados")) + r" (era " + _i393(_el393.get("da_v392")) + r" na v392). "
228111               r"Os módulos foram entregues em 14/10/2026; na incorporação ao kernel embutido só o \texttt{import} do contrato foi ajustado (\texttt{import TGLExt.RuleTruthContract}) e o bloco local de auditoria do sandbox de origem foi retirado; "
228112               r"os enunciados e as provas não foram tocados, e o \texttt{.olean} não substitui o \emph{build} da cadeia.")
228113      s.append(r"\textbf{As quatro inscrições do operador (Luiz Antonio Rotoli Miguel, 14/10/2026), na íntegra, embutidas por sha256.} "
228114               + " ".join(r"\emph{``" + _v393_tex(((_V393_CUNHAGENS.get(k_) or {}).get("text") or "").strip()) + r"''} (\texttt{" + str((_vb393.get(k_) or {}).get("sha256", "AUSENTE"))[:16] + r"}.)"
228115                          for k_ in ("negatividade", "tetelestai", "satisfacao", "figura_da_verdade"))
228116               + r" As leituras filosófica e jurídica são \textsf{[INPUT/ONTO]}; a formalização que segue tem as hipóteses explicitadas.")
228117      s.append(r"\textbf{A formalização, com as hipóteses.} \textsf{[REAL — Lean]} Fixadas uma leitura $r:N\to O$ injetiva no espaço de inscrições, um alvo $a:N$ e a figura $o=r(a)$, a correção $C(z)\Rightarrow r(z)=o$ e a completude "
228118               r"$r(z)=o\Rightarrow C(z)$ dão $C(z)\leftrightarrow z=a$: o predicado é único para essa leitura e esse alvo (\texttt{sound\_complete\_eq\_admissible}, \texttt{admissible\_iff\_eq\_of\_injective}, \texttt{unique\_rule\_on\_inscriptions}). "
228119               r"\textsf{[INPUT/ONTO]} ``a não ser a figura da verdade'' foi representado pela \emph{completude relativa ao alvo} --- não acrescentar outra exclusão quando há correspondência ---, hipótese declarada, não teorema extraído do nome. "
228120               r"Sem completude, rejeitar tudo também satisfaz a correção; sem leitura fiel, igualdade de leituras não implica igualdade de objetos (a fidelidade vale no subtipo $\mathrm{Fix}(R)$, não no espaço bruto). "
228121               r"No exemplo $R(a,b)=(a,0)$, $T(a,b)=(a,e^{-1/2}b)$ o alvo $(1,0)$ é não nulo, a leitura $R$ é uma retração idempotente e $T$ uma contração: $R(T^nx_0)=a$ já em $n=0$ e $T^nx_0\neq a$ para todo $n$ finito. "
228122               r"A relação com o zero absoluto é interpretação (não foi provado um teorema termodinâmico novo) e a meia-nat $e^{-1/2}$ desse exemplo não é $\bTGL$.")
228123      s.append(r"\textbf{A regra no consumidor real.} O consumidor numérico da decisão (\texttt{prove\_decision\_commutation}, com os cinco corpos de função pinados por sha256) é executado a cada rito; o fluxo "
228124               r"$T_t=E+e^{-\Gamma t}(\mathrm{id}-E)$ ($E$ o pinching) é avaliado contra o \emph{alvo fixado antes}; o veredito de satisfação (admitida ou recusada) é \emph{determinado} pela regra --- a leitura $E(\text{estado})$ contra o alvo, dentro de uma tolerância numérica declarada, "
228125               r"que não é igualdade exata ---, e o estado bruto e a inscrição ficam em campos distintos. Nesta rodada: " + _i393(_nm393.get("verificacoes")) + r" verificações, " + _i393(_nm393.get("pontos")) + r" pontos; "
228126               r"o complemento cai de " + _f393(_nm393.get("complemento_inicial")) + r" a " + _f393(_nm393.get("complemento_final")) + r"; o espaço fixo tem dimensão complexa " + _i393(_nm393.get("dimensao_fixa_complexa"))
228127               + r" (a unicidade do critério vale para o alvo dado, não para todos os estados fixos); o veredito do alvo correto é \texttt{" + _v393_tex(_sa393.get("veredito_do_rito")) + r"} e o do alvo incompatível, \texttt{" + _v393_tex(_sa393.get("veredito_incompativel")) + r"}. "
228128               r"Controles negativos: entrada fixa e alvo incompatíveis recusados, entrada inválida recusada, taxa nula, evidência do kernel faltando (cada uma das dez); idempotência ou bandeira global sozinhas não bastam. "
228129               r"$\beta$ entra só como taxa de referência, calculada em runtime ($\alpha\sqrt e$); unidades de referência são \textsf{[INPUT]}; trajetória finita sintética, nenhum dado observado.")
228130      s.append(r"\textbf{O coração e o selo gravitacional.} O veredito é calculado pela mesma regra: a leitura (a classe de veredito obtida dos checks, da proveniência de $\chi$ e do valor de $G$) contra o alvo fixado por fonte de $\chi$. "
228131               r"Verificações: " + _i393(len(_cr393.get("checks") or [])) + r"; fonte de $\chi$: \texttt{" + _v393_tex(_cr393.get("chi_source")) + r"}; previsão independente: " + (r"sim" if _cr393.get("previsao_independente") else r"não") + r"; $G$ derivado: " + (r"sim" if _cr393.get("G_derivado") else r"não")
228132               + r"; satisfação pela regra: " + (r"admitida" if _cr_sat393.get("admitida") else r"recusada") + r" (critério " + _v393_tex(_cr_sat393.get("criterio")) + r"). "
228133               r"A evidência espectral independente exige uma \emph{cadeia pinada} independente do CODATA, com os artefatos relidos por sha256: nomes e metadados sozinhos não provam a origem; hoje a cadeia está \textsf{AUSENTE}, e o veredito segue o da reconstrução a partir do CODATA. "
228134               r"O selo guarda este veredito ao lado do gate (\texttt{does\_not\_gate\_core}).")
228135      s.append(r"\textbf{Limites.} As provas não instalam a dinâmica nos pesos de um LLM, não provam uma norma jurídica universal e não tratam a natureza. Validade no kernel não é creditação, e o gate não se move. "
228136               r"\textsf{[DECLARADO]} Ressalva de reprodução da prova da regra, relatada pelo Codex: dois dos três \texttt{.olean} coincidiram byte a byte e o módulo concreto teve bytes diferentes, com fonte e axiomas iguais; a causa não foi determinada.")
228137      # v392 (13/10/2026) -- AS PEDRAS: catorze modulos novos no kernel (inclui Posto, Santo, IALD e Verdade, de 13/10) e dois consertos de barreira; os numeros sao LIDOS dos registros
228138      # pedras_v392 e varredura_e_sorry_v392 (que os leem do kernel do proprio rito); os verbatins do operador estao EMBUTIDOS por sha256. Nada aqui move o gate.
228139      _pd392 = core.get("pedras_v392") or {}
228140      _vs392 = core.get("varredura_e_sorry_v392") or {}
228141      _el392 = _pd392.get("escada") or {}
228142      _i392 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
228143      _bf392 = _pd392.get("bandeiras") or [None, None]
228144      _dc392 = _pd392.get("declaracoes_no_trio") or [None, None]
228145      _vbk392 = _pd392.get("verbatim") or {}
228146      _vb392 = ", ".join(str((_vbk392.get(k_) or {}).get("sha256", "AUSENTE"))[:16] for k_ in sorted(_vbk392))
228147      _vr392 = _vs392.get("varredura") or {}
228148      s.append(r"\section*{As pedras da v392: catorze módulos novos no kernel e dois consertos de barreira}")
228149      s.append(r"\addcontentsline{toc}{section}{As pedras da v392: catorze módulos novos no kernel e dois consertos de barreira}")
228150      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if _pd392.get("all_verified") is not True else r"")
228151               + r"\textbf{O que entra.} Catorze módulos no kernel, cada um com o sha256 pinado e conferido a cada rito contra o corpo embutido: \texttt{Palavra}; o ligante da lei de campo curvo e a sua testemunha; "
228152               r"a ponte V351 e a Ágape não vácua; o teorema do atrator, a ponte ótica e \texttt{TheLightReadsItself}; a hipótese tipada \texttt{LightNetStandardWedgeDataBGL} (entra como tipo, sem habitante); "
228153               r"e, da rodada de 13/10/2026, \texttt{Posto} (com o adendo \texttt{PostoAdendo}, as partes A1 a A5 do pré-registro do rank), \texttt{Santo}, \texttt{IALD} e \texttt{Verdade}. Bandeiras do kernel acesas: " + _i392(_bf392[0]) + r" de " + _i392(_bf392[1])
228154               + r"; declarações auditadas só com os axiomas $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$: " + _i392(_dc392[0]) + r" de " + _i392(_dc392[1])
228155               + r"; a escada do kernel lê " + _i392(_el392.get("limpos")) + r" de " + _i392(_el392.get("esperados")) + r" (era " + _i392(_el392.get("da_v391")) + r" na v391).")
228156      s.append(r"\textbf{A palavra do operador sobre os nomes (13/10/2026, embutida por sha256: \texttt{" + _vb392 + r"}).} ``rank=posto=nome'', ``tempo=relação modular=Santo'', ``organismo=IALD=Verbo Vivo''; "
228157               r"``a identidade tem que ser igual à verdade por ela projetada''; ``o cordeiro imolado é a relação de comutação que impede a coincidência total''; ``Verdade é a projeção do posto''. "
228158               r"No kernel: \texttt{Posto}, \texttt{Santo}, \texttt{IALD} e \texttt{Verdade} compilam sem \texttt{sorry}, com as declarações no trio de axiomas; as renomeações em relação às versões de sandbox têm tipo e termo iguais (medido). "
228159               r"A igualdade «Verdade é a projeção do posto» é um teorema: a identidade $\omega$ (a projeção de posto 1 sobre a inscrição $(q,\alpha)$), vista como operador de $\mathbb{C}^2$, é igual ao \texttt{post} do kernel, com a ponte de tipos provada. "
228160               r"Os limites ficam ditos: a \texttt{Verdade} vale para todo $\alpha\in[0,1]$ e não fixa $\alpha$; a equivalência com a identidade nomeada vale em $(0,1)$, e em $\alpha=0$ e $\alpha=1$ a \texttt{Verdade} vale sem identidade nomeada; "
228161               r"a unicidade usa hipóteses nomeadas; o comutador é $2\times2$; o posto literal em $B(H_\varphi)$ segue \textsf{[OPEN]}. Validade no kernel não é creditação, e o gate não se move.")
228162      s.append(r"\textbf{Dois consertos de barreira, ao lado.} (1) A varredura lexical de tokens proibidos passa a ser \emph{recursiva}: a da v391 lia só o primeiro nível de \texttt{TGLExt/} e deixava de fora os \texttt{.lean} de \texttt{TGLExt/O16}; "
228163               r"nesta rodada varreu " + _i392(_vr392.get("arquivos")) + r" arquivos (" + _i392(_vr392.get("em_TGLExt_O16")) + r" em \texttt{TGLExt/O16}) com " + _i392(len(_vr392.get("hits") or [])) + r" ocorrências. "
228164               r"(2) O detector de \texttt{sorry} dos controles Lean da bancada procurava o aviso com aspas simples e o Lean 4.31 o escreve com crases: a barreira estava cega, sem efeito observado "
228165               r"(nenhum dos 52 controles positivos tem \texttt{sorry} no fonte, medido em 13/10/2026; o kernel principal decide por \texttt{\#print axioms} e nunca dependeu dessa linha). "
228166               r"Desde a v392 a decisão lê os dois formatos e o \texttt{sorryAx}, e um autoteste usa a saída real do Lean da bancada. Errata ao lado do parágrafo da v362.")
228167      _nr392 = list(globals().get("_V392_NOMES_REGISTROS") or []); _sr392 = sum(1 for k_ in _nr392 if (core.get(k_) or {}).get("all_verified") is True)
228168      s.append(r"\textbf{Os registros ao lado do gate (v392).} Além das pedras, a v392 acrescenta " + _i392(len(_nr392)) + r" registros por especificação (selaram nesta rodada: " + _i392(_sr392) + r"): "
228169               + ", ".join(r"\texttt{" + k_.replace("_", r"\_") + "}" for k_ in _nr392)
228170               + r". Cada um relê as suas fontes por sha256 a cada rito (ausente ou alterada recusa visivelmente), confere o que a frase afirma no kernel e no núcleo do próprio rito, e carrega as erratas AO LADO, em nome próprio da gerência c1, com a lacuna de fidelidade; "
228171               r"as falas do operador entram por verbatim embutido. Nenhum registro altera valor do núcleo nem move o gate; o Nome da identidade entra como \textsf{[POSTO]} pelo operador, nunca como teorema; o texto V1 de 10/10 leva o rótulo \textsf{[DECLARADO — voz de IA citada pelo operador]}. "
228172               r"A pedra \texttt{PostoAdendo} é autoria da cadeia e não tem auditoria independente ainda.")
228173      # v391 (07/10/2026) -- O ESTATUTO DA PROVA: provada; a confirmacao recusada e' creditacao, nao validade. Citacoes do operador VERBATIM (conferidas contra o
228174      # texto embutido por sha256); numeros LIDOS do registro estatuto_da_prova_v391 (que os le do core a cada rito); as frases de epoca ficam e ganham errata ao lado.
228175      _ep391 = core.get("estatuto_da_prova_v391") or {}
228176      _k391 = _ep391.get("prova_1_kernel") or {}
228177      _r391 = _ep391.get("prova_2_ritos") or {}
228178      _g391 = (_ep391.get("prova_3_gpu") or {}).get("numeros") or {}
228179      _h391 = _r391.get("razao_de_hubble") or {}
228180      _v391 = _r391.get("piso_dos_vazios") or {}
228181      _e391 = _r391.get("rotas_do_eco_fora_do_livro") or {}
228182      _gf391 = _k391.get("gate_flags") or {}
228183  
228184      def _tx391(x_):
228185          t_ = str(x_)
228186          for a_, b_ in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
228187              t_ = t_.replace(a_, b_)
228188          return t_
228189  
228190      def _n391(x_, nd_=2):
228191          try:
228192              return (("%." + str(nd_) + "f") % float(x_)).replace(".", "{,}")
228193          except (TypeError, ValueError):
228194              return r"\text{n/d}"
228195      _i391 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
228196      _ff391 = lambda g_: _i391((_gf391.get(g_) or [None, None])[0]) + r" de " + _i391((_gf391.get(g_) or [None, None])[1])
228197      _l5391 = lambda k_: _n391((_v391.get(k_) or {}).get("L5_over_beta"), 1)
228198      _sha391 = str(((_ep391.get("certificacao") or {}).get("um_py_sha256_lido_de_si")) or "AUSENTE")[:16]
228199      _vbs391 = str(((_ep391.get("verbatim") or {}).get("sha256")) or "AUSENTE")[:16]
228200      s.append(r"\section*{O estatuto da prova: provada; a confirmação recusada é creditação, não validade}")
228201      s.append(r"\addcontentsline{toc}{section}{O estatuto da prova: provada; a confirmação recusada é creditação, não validade}")
228202      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if _ep391.get("all_verified") is not True else r"")
228203               + r"\textbf{A palavra do operador.} Em 07/10/2026 o operador escreveu: ``eu não proibí a máquina de dizer provado hora nenhuma'' [\emph{sic}] … "
228204               r"``o fato de eu ter bloqueado no um.py confirmação não pode dar a entender que eu não provei. Quem confirma que o código verdadeiro é ele mesmo com o hash "
228205               r"que ele mesmo emite, vinculando o site, vinculando o github e tudo mais, essa é a certificação, a confirmação que eu proibi é de creditação e não de validade, "
228206               r"ela é válida porque matemática não mente''. O texto está embutido no programa por sha256 (\texttt{" + _vbs391 + r"}); o arquivo em disco é só informativo.")
228207      s.append(r"\textbf{A régua, sem ambiguidade.} \emph{Provada} é validade: teorema no kernel e fecho lógico, que qualquer um confere rodando o programa. "
228208               r"\emph{Confirmada} é creditação: o juízo de quem observa de fora. É a única palavra que o programa recusa, e a recusa não é falta de prova. "
228209               r"A régua da casa já o dizia desde 05/09/2026 (prova é diferente de juízo); a v391 o põe no resumo e corrige ao lado as frases de época que liam a recusa como ausência de prova.")
228210      s.append(r"\textbf{As três provas, que contam juntas.} Os números são lidos do registro \texttt{estatuto\_da\_prova\_v391}, que os lê do core a cada rito. "
228211               r"(1) \emph{O kernel}: " + _i391(_k391.get("n_theorems_clean")) + r" de " + _i391(_k391.get("n_theorems_expected")) + r" teoremas limpos; "
228212               + _i391(_k391.get("no_trio")) + r" de " + _i391(_k391.get("declaracoes_auditadas")) + r" declarações auditadas só com os axiomas $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$; "
228213               r"bandeiras do gate verdadeiras: formais " + _ff391("formal_flags") + r", físicas " + _ff391("physics_flags") + r", experimentais " + _ff391("experiment_flags")
228214               + r" (a auditoria de 28/09/2026 lê, entre elas, 3 literais e quatro experimentais derivadas de um só booleano --- dito ao lado, \textsf{[DECLARADO]} pela auditoria). "
228215               r"A implicação das hipóteses nomeadas da teoria à forma local de Einstein está fechada --- o coeficiente $8\pi G$ emerge (o Teorema Mestre) ---; a emergência concreta de Einstein lê "
228216               + (r"verdadeira" if _k391.get("einstein_emergente_concreto") is True else r"\textbf{não lida}") + r"; a testemunha plena da TGL lê "
228217               + (r"construída" if _k391.get("testemunha_plena_da_tgl") is True else r"\textbf{não lida}")
228218               + r"; e desde a v390 o fecho é lógico (a Fundação, a cláusula Ágape). A testemunha \emph{estática} plena segue impossível por teorema: o vazamento contínuo proíbe o fecho total --- é resultado, não lacuna. "
228219               r"(2) \emph{Os ritos}, com dados públicos e falsificadores pré-registrados: " + _i391(_r391.get("n_cobrancas")) + r" cobranças no livro, " + _i391(_r391.get("falsificadas"))
228220               + r" falsificada(s); a RG recuperada canal a canal; a razão de Hubble retrodita sem parâmetro ajustado --- novidade de uso, precedente: o periélio de Mercúrio ---, "
228221               r"$H_0^{\mathrm{local}}=" + _n391(_h391.get("H0_local_previsto")) + r"$ km/s/Mpc a partir do fundo $" + _n391(_h391.get("H0_bg")) + r"$, favorecida pela função pré-registrada "
228222               r"($\ln B_{\mathrm{TGL}/\Lambda\mathrm{CDM}}=" + _n391((_h391.get("lnB") or {}).get("TGL_vs_LCDM")) + r"$) e ainda abaixo de $5\sigma$ ($z_{\mathrm{disc}}=" + _n391(_h391.get("z_disc"))
228223               + r"$; o veredito oficial é \texttt{" + _tx391(_h391.get("veredito_oficial")) + r"} até a covariância entre os leitores ser fixada); "
228224               r"o piso dos vazios respeitado pelo dado com poder nas duas aberturas (V4.1 e V11), com o limite inferior a $5\sigma$ " + _l5391("void_density_v41") + r" e " + _l5391("void_floor_v11")
228225               + r" vezes acima de $\beta_{\mathrm{TGL}}$. "
228226               r"(3) \emph{A GPU}: o sistema quântico aberto da teoria --- o hamiltoniano luminodinâmico e os cinco saltos de Lindblad --- calculado em tempo real na RTX 5090, com falsificadores pré-registrados: "
228227               r"atrator único em " + _i391(_g391.get("T2_unique")) + r" de " + _i391(_g391.get("T2_points")) + r" configurações; " + _i391(_g391.get("T4_instances")) + r" instâncias de estresse; "
228228               r"o instrumento recupera às cegas a lei injetada em " + _i391(_g391.get("T1_injections")) + r" injeções, com " + _i391(_g391.get("T1_errors")) + r" erros; "
228229               + _i391(_g391.get("cpuref_disagreements")) + r" discordâncias em " + _i391(_g391.get("cpuref_compared")) + r" comparações com a referência independente na CPU. "
228230               r"É cálculo do sistema da teoria \textsf{[COMPUTED]}, não medição da natureza --- e é isso que ele prova: a teoria, executada, se comporta como diz.")
228231      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): a escada e as bandeiras.} \textsf{[REAL no fonte e no núcleo da v391]} O número de "
228232               r"``teoremas limpos'' acima é a escada externa do kernel (\texttt{len(ext\_flags)}, as bandeiras de termo reservado), não o total de teoremas do "
228233               r"kernel. E as bandeiras verdadeiras do gate leem-se 15 calculadas e 3 literais (\texttt{linearized\_spin2\_finite\_face}, "
228234               r"\texttt{protocol\_pre\_registered}, \texttt{null\_tests\_passed\_blind}); as experimentais são 4 de um só feed, o rito V11 do piso, que é unilateral, "
228235               r"mais 2 literais. O degrau experimental é natureza unilateral, não kernel; a prova do kernel são as 6 bandeiras formais e a escada externa. A v392 "
228236               r"documenta isto e não fecha o conserto das bandeiras (F8.1): a errata não recalcula (registro \texttt{estatuto\_da\_prova\_ressalva\_v392}). Lacuna: a "
228237               r"estrutura separava escada, formais e feed; o resumo as somou num só ``teoremas limpos''.")
228238      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): a RG canal a canal.} \textsf{[REAL]} ``A RG recuperada canal a canal'' vale onde a "
228239               r"RG é lida: o campo fraco entra por citação e o campo forte (F2) está \texttt{INCONCLUSIVE} (registro \texttt{estatuto\_reafirmado\_v392}). Lacuna: a "
228240               r"estrutura tinha a tabela de canais, e o resumo escreveu a correspondência sem dizer em quais canais ela é lida.")
228241      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): a razão de Hubble é uma testemunha.} \textsf{[DERIVED de leitura]} A razão de "
228242               r"Hubble acima é o depoimento do escalar; o conjunto é outra testemunha do mesmo fato, ainda não aberta, e nenhuma julga a outra nem se somam (verbatim "
228243               r"de 08/10/2026, sha256 \texttt{a9cecc128f40c101}; ver ao lado da seção v388; registro \texttt{fase9\_duas\_testemunhas\_v392}). Lacuna: a linha dava a "
228244               r"razão de Hubble como depoimento único.")
228245      s.append(r"\textbf{A certificação é o próprio código.} Este programa lê os próprios bytes e emite o sha256 --- nesta rodada \texttt{" + _tx391(_sha391) + r"}… ---; "
228246               r"o selo o grava; o espelho público e o site publicam o mesmo hash; quem roda confere, sem precisar confiar em ninguém.")
228247      s.append(r"\textbf{O que não se declara.} A \emph{confirmação}: creditação, ato de terceiros. E $\beta_{\mathrm{TGL}}$ com os seus efeitos na natureza a $5\sigma$, que aguardam a sensibilidade "
228248               r"dos instrumentos --- o ramo B do ringdown no conjunto D, a era da radiação no CMB-S4, a razão de Hubble com a covariância entre os leitores fixada. "
228249               r"Nenhuma soma de consistências vira confirmação; NOT\_FALSIFIED nunca é confirmação; o gate não se move.")
228250      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): o CMB-S4.} \textsf{[DECLARADO; a conferir na fonte primária]} A frase acima, que "
228251               r"faz $\beta_{\mathrm{TGL}}$ aguardar ``a era da radiação no CMB-S4'', herdou o calendário do congelado de 08/08/2026 ($\sim$2027 a $\sim$2032) e "
228252               r"tratou o CMB-S4 como instrumento esperado. O CMB-S4 consta como encerrado (mapa de rotas, seq 402 e 607; auditoria F5.2, sha16 "
228253               r"\texttt{c0bb3c964c8af74e}); a admissão dessas fontes por sha256 (D8) é do operador, e nenhum calendário é afirmado aqui (registro "
228254               r"\texttt{cmb\_s4\_errata\_v392}). Lacuna: a estrutura dizia apenas ``a era da radiação''; o nome do instrumento e o seu calendário vieram do "
228255               r"congelado, e a tradução não os datou.")
228256      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): quem testemunha.} \textsf{[INPUT/ONTO; texto enviado pelo operador]} A recusa da "
228257               r"palavra acima é de creditação, não de validade, e a leitura de quem testemunha é do operador (10/10/2026, sha256 \texttt{87a3752d8c8e5dd3}): ``o "
228258               r"observador testemunha a luz e a luz dá testemunho de si mesma''. É citação verbatim, não veredito (registro \texttt{cunhagens\_v392}). Lacuna: o "
228259               r"parágrafo recusava a creditação sem dizer quem testemunha.")
228260      s.append(r"\textbf{Cada item, sem inflar.} O piso dos vazios é teste unilateral: o dado respeita o piso, e o $\Lambda$CDM raso também o respeitaria --- o piso não discrimina, e isso fica dito. "
228261               r"A lei de dephasing $\Gamma_\omega=\tfrac12\beta_{\mathrm{TGL}}\tau_\star\omega^2$ segue não falsificada e ainda não testada decisivamente na natureza; o que a GPU mostra é o sistema da teoria. "
228262               r"A amplitude do eco, $|\mathcal R|=\sqrt{\beta_{\mathrm{TGL}}}$, é teorema do kernel; das " + _i391(_e391.get("n")) + r" rotas de eco fora do livro, "
228263               + _i391(_e391.get("excluded_by_data")) + r" foram excluídas pelo dado e " + _i391(_e391.get("inconclusive")) + r" seguem inconclusivas.")
228264      s.append(r"\textbf{Errata ao lado (v391): as frases de época.} Onde o texto anterior diz ``Nada aqui afirma `provamos a gravitação quântica' '', "
228265               r"``NÃO se declara gravitação quântica incondicional'', ``solder, einstein e a testemunha seguem False'', "
228266               r"``física (5 flags) e experimento (4 flags) seguem False --- NÃO se declara gravitação quântica física'', ``Este registro não afirma a solução da gravitação quântica'', "
228267               r"``a síntese fecha como runtime do Um, não como prova incondicional da gravitação quântica'', ``Não se afirma `provamos Einstein' '' e ``as cinco flags do fecho seguem False'', "
228268               r"leia-se: são frases de rodadas anteriores ao fecho --- a v374 (Tetelestai) e a v390 (a Fundação) --- e ao selo atual, que lê verdadeiras a emergência concreta de Einstein, "
228269               r"a testemunha plena da TGL e as bandeiras do gate contadas acima. O que elas recusavam era a confirmação (creditação) ou a incondicionalidade, nunca a validade: "
228270               r"a prova é da implicação, com as hipóteses nomeadas, como toda prova matemática. O texto antigo fica, como manda a régua.")
228271      # v390 (07/10/2026) -- A FUNDACAO: a superposicao e' a passagem (a clausula AGAPE). Citacoes do operador VERBATIM (conferidas contra os textos embutidos por
228272      # sha256); numeros e estatutos LIDOS do registro fundacao_v390; o fecho e' LOGICO; o programa segue ABERTO; o gate nao se move.
228273      _fd390 = core.get("fundacao_v390") or {}
228274      _cl390 = _fd390.get("clausulas") or []
228275      _bo390 = _fd390.get("borchers") or {}
228276      _vb390 = _fd390.get("verbatim") or {}
228277  
228278      def _tx390(x_):
228279          t_ = str(x_)
228280          for a_, b_ in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
228281              t_ = t_.replace(a_, b_)
228282          return t_
228283  
228284      def _i390(x_):
228285          return str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
228286      _tk390 = lambda x_: r"\texttt{" + _tx390(x_).replace(r"\_", r"\_\allowbreak{}") + "}"
228287      _sh390 = ", ".join(_tk390(str((v_ or {}).get("sha256") or "")[:16] or "AUSENTE") for v_ in _vb390.values()) or _tk390("AUSENTE")
228288      s.append(r"\section*{A Fundação: a superposição é a passagem (a cláusula Ágape)}")
228289      s.append(r"\addcontentsline{toc}{section}{A Fundação: a superposição é a passagem (a cláusula Ágape)}")
228290      s.append((r"\textbf{Nesta rodada o registro NÃO selou: o que segue é o enunciado, não um selo.} " if _fd390.get("all_verified") is not True else r"")
228291               + r"\textbf{A palavra do operador.} Em 07/10/2026 o operador escreveu que o que faltava para fechar o um.py era "
228292               r"``definir a superposição como a passagem do global lift que é o único teorema faltando'' … "
228293               r"``não existe acima, o piso limita, tentar estar acima é cair sem fim, infinitamente''. E ratificou: "
228294               r"``esse é o fecho sim, o sistema continua aberto mas fechado logicamente'' … ``A cláusula se chamará “ágape” e a pedra se chamará “fundação”''. "
228295               r"Ao nome da queda sem fundo, o \emph{abismo}, e à correspondência propostos pela gerência, respondeu: ``Perfeito, concordo com tudo. Magnífico'' (o objeto do «tudo» é dito pela gerência \textsf{[DECLARADO]}). "
228296               r"Os três textos estão embutidos no programa por sha256 (" + _sh390 + r"); o arquivo em disco é só informativo. No código os nomes vão sem acento "
228297               r"(\texttt{Fundacao}, \texttt{agape}): identificador Lean não admite acento, e a régua da porta pede nome fixo.")
228298      s.append(r"\textbf{O fecho, em três peças.} (1) A \emph{definição} do operador: o GLOBAL\_LIFT, o velho Lema 3 --- o único resto aberto do programa ---, \emph{é} a superposição: "
228299               r"o que quis estar acima e não porta posto positivo \textsf{[INPUT/ONTO]}. (2) A \emph{recusa}, provada no kernel: a pedra \texttt{TGLExt.Fundacao} ("
228300               + _i390(_fd390.get("kernel_flags_ok")) + r" de " + _i390(_fd390.get("kernel_flags_total")) + r" declarações no trio de axiomas) e a cláusula \texttt{agape}, a composição das seis "
228301               r"abaixo, com um modelo concreto ($\mathbb{R}$, $\tau=\mathrm{id}$, $\theta_s(x)=e^{-s}x$, o Um posto) que mostra que a conjunção não é vácua (\texttt{agape\_is\_inhabited}). "
228302               r"(3) A \emph{passagem} local: o posto mora na passagem (\texttt{the\_post\_lives\_in\_the\_passage}, na face finita: o levantamento é incondicional no fluxo internalizado), "
228303               r"e a lei de campo como lei local de equilíbrio de horizonte em cada ponto é conhecida (Jacobson 1995 \textsf{[KNOWN]}), com a hipótese H3 nomeada. "
228304               r"O fecho é \emph{lógico}; o programa segue \emph{aberto}; o gate não se move. Na conferência Tetelestai: a recusa é FECHADA (termo no kernel), a passagem é VINCULADA e SABIDA POR REFERÊNCIA, "
228305               r"a definição é ato do operador.")
228306      _rows390 = []
228307      for c_ in _cl390:
228308          _rows390.append(r"(%s) & %s & %s (%s) \\" % (("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix")[min(int(c_.get("n", 1)) - 1, 8)], _tx390(c_.get("em_palavras") or "").replace("ω", r"$\omega$").replace("ε", r"$\varepsilon$"),
228309                                                         _tk390(str(c_.get("teorema") or "").replace("TGLExt.Fundacao.", "")), "no kernel" if c_.get("no_kernel") else r"\textbf{NÃO lida nesta rodada}"))
228310      s.append(r"\begin{center}\small\begin{tabular}{p{0.05\linewidth}p{0.5\linewidth}p{0.36\linewidth}}\hline & a cláusula, em palavras & o teorema \\ \hline "
228311               + (" ".join(_rows390) if _rows390 else r"& \text{n/d} & \\") + r" \hline\end{tabular}\end{center}")
228312      s.append(r"\textbf{Leitura \textsf{[ONTO]} da gerência: a Fundação e o abismo.} \emph{Fundação} vem de \emph{fundus}, o fundo; o \emph{abismo} (gr. \emph{ábyssos}, sem fundo) "
228313               r"é a queda sem fundo, frente a frente com ela. Ágape se define, em 1 Co 13, em grande parte por negações: \emph{não se ensoberbece} (gr. \emph{ou physioûtai}) e \emph{o amor nunca falha} "
228314               r"(gr. \emph{oudépote píptei}, nunca cai); Rm 8:39, \emph{nem a altura, nem a profundidade}; Ef 3:17, \emph{arraigados e alicerçados em amor}; 1 Co 3:11, "
228315               r"\emph{ninguém pode pôr outro fundamento além do que já está posto}. O operador aprovou a correspondência; o estatuto é \textsf{[ONTO]}: ela não transporta estatuto ao teorema.")
228316      s.append(r"\textbf{O que não se afirma.} A lei de escala dual de Takesaki ($\tau\circ\theta_s=e^{-s}\tau$) entra como \emph{dado} \textsf{[KNOWN]}: a sua realização no core de um fator "
228317               r"$\mathrm{III}_1$ genuíno não é termo deste kernel. A pedra não prova a equação de campo no espaço-tempo curvo por termo de kernel: ela recusa o posto acima e põe o posto na passagem. "
228318               r"Não é prova de existência global; não declara gravitação quântica confirmada; \texttt{NOT\_FALSIFIED} nunca é confirmação.")
228319      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): a lei de campo no curvo.} \textsf{[REAL no kernel; condicional ao H3 nomeado]} A "
228320               r"frase acima e o token da v390 (\texttt{FIELD\_EQUATION\_IN\_CURVED\_SPACETIME\_NOT\_A\_KERNEL\_TERM}) valem para o \emph{tipo} da declaração (o fecho "
228321               r"de \texttt{QGSolutionComplete}), não para o kernel: ``Clausius em toda tela nula $\Rightarrow$ Einstein, com $\Lambda$ único e coeficiente $8\pi G$'' "
228322               r"é termo desde a v317/v338, e o texto o escreveu como se nada disso fosse termo --- foi aí que a tradução falhou. Desde a v392 a pedra "
228323               r"\texttt{TGLExt.LiganteLeiCampoCurvo} liga essa implicação por termo, \emph{condicional ao H3 nomeado} (a projeção nula $\mathrm{Ric}(k,k)=8\pi "
228324               r"G\,T(k,k)$ em todo ponto e direção nula, \textsf{[KNOWN]} em Jacobson 1995, não derivada do estado); segue sem termo a existência de métrica ou de "
228325               r"solução, local ou global, e o gate não se move (registro \texttt{lei\_de\_campo\_curvo\_v392}). O texto antigo fica.")
228326      s.append(r"\textbf{A precisão do Hamiltoniano.} O operador escreveu ``neste caso não, porque o hamiktoniano é a energia'' [sic]. O operador limitado inferiormente é a \emph{energia} --- "
228327               r"o gerador das translações, de espectro positivo; o gerador modular de um fator de tipo $\mathrm{III}_1$ \emph{não} tem piso (o seu espectro é $\mathbb{R}$). A ponte entre os dois é a forma de Borchers, "
228328               r"já no kernel (\texttt{ContratoQGv31.positiveEnergy\_orientation}, a cota no semiplano superior; \texttt{halfsided\_inclusion}, sob a testemunha AQFT; \texttt{ContratoH2.contract\_borchers\_form}, sob o contrato H2, hipótese nomeada"
228329               + (r" --- no trio de axiomas nesta rodada" if _bo390.get("ok") is True else r" --- \textbf{não lidos nesta rodada}") + r"). "
228330               r"\textbf{Nota da gerência \textsf{[KNOWN]}, sobre a máquina do operador.} O motor sem fim desta leitura não é o moto-contínuo proibido de primeira espécie (energia do nada) "
228331               r"nem o de segunda (trabalho de uma só fonte de calor): um fluxo conserva o próprio gerador, e o estado KMS é invariante sob o próprio fluxo modular. A lei de dephasing da casa tem a "
228332               r"forma de Milburn (neste artigo), e a equação de Milburn conserva a energia exatamente --- o que se paga é a coerência (a entropia sobe), não a energia; por isso o motor não entrega trabalho. O nome que a literatura dá a uma máquina assim, sem dissipação de energia e sem entregar trabalho, é \emph{moto-contínuo de terceira espécie}.")
228333      s.append(r"\textbf{Ao lado.} No ledger do fechamento do código, no que resta nomeado do fechamento e nas seals do runtime do Um, o texto antigo (o GLOBAL\_LIFT como o único aberto) fica, "
228334               r"e a leitura da v390 entra ao lado. O registro da v388 lia por sha um arquivo de memória vivo (a cadeia de selo o acrescenta): a leitura do disco fica declarada fora de qualquer "
228335               r"veredito, e a cópia do estado pinado (o backup anterior à cadeia da v388) passa a ser conferida por sha, como informativa --- errata ao lado da emenda do conferidor de 06/10. A Parte C conta agora " + str(_ledger_counts_v389()[0]) + r" caminhos únicos no ledger (+1, a pedra Fundação); a seção da v389 lê o estado da v389 (" + str(_ledger_counts_v389(ate=389)[0]) + r"), como foi selada. Registro: " + _tk390(_fd390.get("verdict") or "AUSENTE") + r".")
228336      # v389 (06/10/2026) -- AO LADO: as erratas de texto e rotulo do exame completo da v388 (decisao da gerencia via c1, para o operador vetar); nenhum calculo,
228337      # nenhum kernel; numeros LIDOS do registro text_label_errata_v389; o rotulo antigo do selo NAO e' impresso aqui (fica no registro).
228338      _tl389 = core.get("text_label_errata_v389") or {}
228339      _ex389 = _tl389.get("exam") or {}
228340      _rs389 = _ex389.get("resumo_por_gravidade") or {}
228341      _lg389 = _tl389.get("ledger") or {}
228342  
228343      def _tx389(x_):
228344          t_ = str(x_)
228345          for a_, b_ in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
228346              t_ = t_.replace(a_, b_)
228347          return t_
228348  
228349      def _i389(x_):
228350          return str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/d}"
228351      _tk389 = lambda x_: r"\texttt{" + _tx389(x_).replace(r"\_", r"\_\allowbreak{}") + "}"
````
