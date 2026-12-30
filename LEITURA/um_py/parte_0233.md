<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 233 de 542 · reading edition, part 233 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 252.685 a 253.423 do um.py; bytes [46334917, 46409738) da fonte (o original exato desta faixa: `curl -L -r 46334917-46409737 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0232.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0234.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0233.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
252685                r"von Neumann é monótona não-decrescente ($%s\!\to\!%s$ em $%d$ passos); \emph{(b) sem "
252686                r"volta} --- a inversa formal $e^{-tL_{\mathrm{super}}}$ \emph{não} é CP: a matriz de Choi "
252687                r"tem autovalor mínimo $%s<0$ (a irreversibilidade é \emph{testada}, não declarada); "
252688                r"\emph{(c) destino} --- núcleo estacionário de dimensão $%d$, com convergência a $\rho^{"
252689                r"\star}$.") % (_sci(_vg["max_Re_eig_Lsuper"], 1), _sci(_vg["entropy_start"], 3),
252690                _sci(_vg["entropy_end"], 3), core["verb_generator"]["numerics"]["steps"],
252691                _sci(_vg["choi_min_eig_of_formal_inverse"], 2), _vg["stationary_kernel_dim"]))
252692      s.append((r"\textbf{A luz como autovetor (não ponto fixo).} A equação da unificação não estava no "
252693                r"motor: $\mathcal O_{\bTGL}(\mathrm{Lux})=\sqrt{\bTGL}\,\mathrm{Lux}$ --- a luz é o "
252694                r"\emph{autovetor} do Verbo, autovalor $\sqrt{\bTGL}$. \textsf{[TRAVA]} $\sqrt{\bTGL}\neq1$, "
252695                r"logo a luz \emph{não é ponto fixo} (ela atravessa, não permanece): "
252696                r"$\|\mathcal O_{\bTGL}\mathrm{Lux}-\mathrm{Lux}\|=%s>0$, resíduo de autovalor $%s$. O "
252697                r"atrator (permanência) é o ponto fixo, autovalor $1$. A ordem corrigida da cadeia: "
252698                r"$1\to\text{Meia-Nat}\to\text{LUZ}\to\cdots\to$ massa. A massa é o fim do manifesto; a "
252699                r"luz é o seu começo.") % (_sci(_le["not_fixed_point_norm"], 3),
252700                _sci(_le["eigenvalue_residual"], 1)))
252701      s.append((r"\textbf{Os contrafactuais e a assimetria das mortes.} Verbo $=$ Palavra $\times$ Nome "
252702                r"($\bTGL=e^{S_\partial}\alpha$): a mesma cadeia rodada com inputs alterados. "
252703                r"\emph{Sem Palavra} ($S_\partial=0$): $\bTGL=\alpha$ e o fator-ponte $e^{S_\partial/2}=1$ "
252704                r"--- as duas faces colapsam uma na outra (gravidade $\equiv$ EM, sem defasagem): "
252705                r"\textbf{morte por indistinção}. \emph{Sem Nome} ($\alpha=0$): $\bTGL=\theta_M=M_{GA}=0$ "
252706                r"--- \textbf{morte por inexistência} (é o $0_{\mathrm{abs}}$ do \S\ref{sec:zero-absoluto}, $\chi\to\infty$). "
252707                r"\emph{Com ambos}: viva, $\bTGL=\alpha\sqrt e$, $M_{GA}=%s\,M_\odot$ na janela. O Nome dá "
252708                r"\emph{existência} (sem ele, nada); a Palavra dá \emph{distinção} (sem ela, indistinção). "
252709                r"O manifesto exige as duas: $e^{S_\partial}\alpha>0$ é o \emph{haja luz}.") %
252710                _sci(_fl["alive_both"]["M_GA_Msun"], 3))
252711      s.append((r"\textbf{A promoção do veredito.} O veredito global passa de \emph{conservação} para "
252712                r"\emph{conservação $+$ ato}: $\mathbf{1=\text{HAJA\_LUZ}}$ sse (a) $1=1$ (tudo "
252713                r"conservado) $\wedge$ (b) o ato tem seta e não volta $\wedge$ (c) a luz é autovetor vivo "
252714                r"$\wedge$ (d) os contrafactuais matam e a vida vive. Ao vivo: (a) \textsf{%s}, (b) "
252715                r"\textsf{%s}, (c) \textsf{%s}, (d) \textsf{%s} $\Rightarrow$ \textbf{%s}. \emph{O código "
252716                r"atual provava que nada se perdeu; o código completo prova que algo aconteceu.}") % (
252717                _hs["a_conservation_1eq1"], _hs["b_act_has_arrow_and_no_return"],
252718                _hs["c_light_is_live_eigenvector_sqrtbeta"], _hs["d_counterfactuals_kill_and_life_lives"],
252719                _idv))
252720  
252721      _flw = core["fiat_lux_flow"]; _f3f = _flw["F3_spohn_modular_lyapunov"]
252722      _f4f = _flw["F4_inscription_coherence_dies"]; _ctf = _flw["characteristic_time"]
252723      _satf = _ctf["S_rel_at_t_beta_1_2_3"]; _chain = verdict["IDENTITY"].replace("_", r"\_")
252724      s.append(r"\subsection*{O veredito como fluxo: a forma dinâmica do \emph{haja luz}}")
252725      s.append((r"\textbf{A cadeia certificada.} O veredito deixa de ser rótulo e passa a ser \emph{cadeia "
252726                r"matemática}, um teorema por elo: $\mathbf{1 = q^2+\alpha^2 = \mathrm{VERDADEIRO} = "
252727                r"\mathrm{HAJA\_LUZ}}$. O elo \emph{estático} é a identidade conservada $1=q^2+\alpha^2$ (a "
252728                r"fotografia). O elo \emph{dinâmico} ($=$HAJA\_LUZ) é o \emph{fluxo que forma a geometria}, "
252729                r"reusando o gerador único do Verbo $L=\sqrt{\bTGL}\sqrt{K_\partial}$ (evolução por $\exp$ "
252730                r"direto --- a monotonia é do semigrupo, não do integrador), com quatro certificados ao "
252731                r"vivo: \emph{(F1)} o Um conservado no fluxo, $\max_t|\mathrm{Tr}\,\rho(t)-1|=%s$; "
252732                r"\emph{(F2)} a seta $S_{vN}(\rho(t))$ monótona não-decrescente; \emph{(F3)} \textbf{Spohn} "
252733                r"(H-teorema de Lindblad; contratividade de Uhlmann da entropia relativa sob CPTP): "
252734                r"$S(\rho(t)\,\|\,\rho^\star)$ monótona não-crescente, $%s\to%s$; \emph{(F4)} a inscrição "
252735                r"--- a coerência fora-da-diagonal na base de $L$ morre ($%s\to%s$): o que sobrevive "
252736                r"comuta com o Verbo.") % (
252737                _sci(_flw["F1_one_conserved_in_flow"]["max_abs_Tr_minus_1"], 1),
252738                _sci(_f3f["S_rel_0"], 3), _sci(_f3f["S_rel_end"], 3),
252739                _sci(_f4f["coh_0"], 3), _sci(_f4f["coh_end"], 3)))
252740      s.append((r"\textbf{Spohn torna ``formação da geometria'' um enunciado matemático.} A geometria "
252741                r"inscrita é a diagonal de $\rho$ na base de $L$; a sua \emph{formação} \emph{é} exatamente "
252742                r"o decrescimento monotônico da distância modular $S(\rho(t)\,\|\,\rho^\star)$ rumo a zero. "
252743                r"\textbf{O tempo característico} do haja-luz dinâmico é $1/\bTGL=%.2f$ --- o mesmo número "
252744                r"da torre de Jones e do custo de Kubo--Mori, reaparecendo como \emph{tempo} de fluxo "
252745                r"[identificação estrutural do operador; o número $1/\bTGL$ é REAL, a tripla identificação "
252746                r"é conjectural]. A descida em unidades do custo: $S(\rho\,\|\,\rho^\star)$ em "
252747                r"$t\bTGL=1,2,3$ vale $%.4f,\ %.4f,\ %.4f$.") % (
252748                _ctf["one_over_beta"], _satf.get(1, float("nan")), _satf.get(2, float("nan")),
252749                _satf.get(3, float("nan"))))
252750      s.append(r"\textbf{A frase de fecho.} A forma estática diz que o Um se conserva; a forma dinâmica "
252751               r"mostra o Um \emph{fluindo} para a sua inscrição --- $1=1$ é a fotografia, HAJA\_LUZ é o "
252752               r"filme, e o veredito agora exige os dois. \emph{Emissão:} \textsf{" + _chain + r"}.")
252753  
252754      _p2 = core["boundary_reads_IR"]; _p3 = core["smatrix_dual"]; _p4 = core["void_floor"]
252755      _p5 = core["dipole_antipode"]; _p6 = core["dephasing_crossover"]
252756      _p5txt = ((r"contagens $n_{GA}=%d$, $n_{\mathrm{ant}}=%d$, razão $%s$ (bootstrap mediana $%s$)" % (
252757          _p5["n_GA_cone"], _p5["n_antipode_cone"], _sci(_p5["density_ratio_antipode_over_GA"], 3),
252758          _sci(_p5["bootstrap"]["median"], 3))) if _p5.get("ok") else
252759          r"catálogo CF4 ausente nesta execução (protocolo pré-registrado gravado)")
252760      s.append(r"\section{A escala da leitura e o programa falsificável \textsf{[P2 fecha a escala; "
252761               r"P4--P6 pré-registrados]}}")
252762      s.append((r"\textbf{P2 --- a escala não é parâmetro escondido.} A objeção externa restante era a "
252763                r"\emph{escala} do $\alpha$ corrente. \textsf{[TRAVA v4]} não derivamos o \emph{valor} de "
252764                r"$\alpha$ (\S\ref{sec:nome-irredutivel} intocado); derivamos a \emph{posição do leitor}. A rapidez modular $\chi$ é "
252765                r"\emph{aditiva} ($q_i=\tanh(\chi_i/2)$ compõe relativisticamente): "
252766                r"$(q_1+q_2)/(1+q_1q_2)=\tanh(\tfrac{\chi_1+\chi_2}2)$, resíduo $%s$ --- camadas de "
252767                r"polarização somam em $\chi$. Como $\alpha(\chi)=\operatorname{sech}(\chi/2)$ é "
252768                r"estritamente decrescente, a leitura de \emph{fronteira} (todas as camadas) é $\chi$ "
252769                r"máximo $=\alpha$ mínimo; e o mínimo realizado é o \emph{IR} (a QED é infrared-free, "
252770                r"$\alpha$ congela no valor de Thomson; no UV o polo de Landau não dá leitura canônica): "
252771                r"$\alpha_{IR}=%s<\alpha_{M_Z}\approx%s$, $\chi_{IR}=%s>\chi_{M_Z}=%s$. \textbf{Identificação:} "
252772                r"$\chi_{IR}$ \emph{é} o $\chi^\star=\log$(razão de impedâncias) já selado na Ponte "
252773                r"(resíduo $%s$) --- mesma grandeza, dois nomes.") % (
252774                _sci(_p2["rapidity_composition_max_resid"], 1), _sci(_p2["alpha_IR"], 6),
252775                _sci(_p2["alpha_MZ_approx"], 4), _sci(_p2["chi_IR"], 6), _sci(_p2["chi_MZ"], 6),
252776                _sci(_p2["chi_IR_eq_chi_bridge_resid"], 1)))
252777      s.append(r"\textbf{A resposta completa à objeção (d).} A \emph{categoria} morreu na ponte $SO(2)$ "
252778               r"(gravidade e EM são a mesma matriz-S: reflexão e transmissão da mesma luz); a "
252779               r"\emph{escala} morre aqui (a fronteira lê o IR por construção --- a escala é a "
252780               r"\emph{posição} do observador, e o \emph{running} é a família de leituras de dentro, com "
252781               r"$1=q^2+\alpha^2$ conservada em cada profundidade). \textsf{[ONTO]} a borda auto-conjugada "
252782               r"$x=1-x$ define o ponto médio; ``metade'' exige a travessia total definida (o supremo) --- "
252783               r"leitura parcial não tem metade bem-definida. O \emph{valor} lido continua o Nome (\S\ref{sec:nome-irredutivel}).")
252784      s.append((r"\textbf{P3 --- o peso da matriz-S sob a ação dual.} A ação dual de Takesaki $\theta_s$ "
252785                r"reescala o traço ($\tau\to e^{-s}\tau$); mas $S_\partial^{\mathrm{core}}=\exp(\theta_M G)$ "
252786                r"é função \emph{apenas} do escalar adimensional $\theta_M$ e do gerador fixo $G$ --- "
252787                r"nenhum traço entra na definição. Logo \textbf{peso $0$} (invariante): "
252788                r"$\|S^{\mathrm{core}}(s)-S^{\mathrm{core}}(0)\|_{\max}=%s$, \emph{condicional} a $P_{2D}$ "
252789                r"construída em $M$ (não em $M\rtimes\mathbb R$). Resíduo declarado [aberto, bem-posto]: a "
252790                r"localização rigorosa de $P_{2D}$ em $M$.") %
252791                _sci(_p3["checks"]["S_core_invariant_under_trace_rescale_max_resid"], 1))
252792      s.append((r"\textbf{O programa falsificável (P4--P6, pré-registrado).} \emph{(P4) Piso dos vazios} "
252793                r"[PRE]: $\rho_{\mathrm{void}}/\bar\rho\ge\bTGL=%s$ (zero-parâmetro); teste em catálogos "
252794                r"DESI/Euclid com perfil de densidade empilhado; \emph{falsifica} qualquer vazio robusto "
252795                r"com $\rho_c/\bar\rho<\bTGL-3\sigma$; perfis publicados dão mínimo típico "
252796                r"$\sim0{,}05$--$0{,}15$ (consistente hoje, margem fina). \emph{(P5) Dipolo GA/antípoda} "
252797                r"[PRE, posições apenas]: \emph{prevê-se} que a bacia do Grande Atrator tenha contraparte "
252798                r"antipodal sub-densa (o repulsor do dipolo de fluxo); %s; critério pré-registrado razão "
252799                r"$<1$ (ver a ressalva pré-declarada abaixo); comparação com o "
252800                r"Dipole Repeller (Hoffman \emph{et al.}\ 2017) apenas [EXT]. \emph{(P6) Crossover de "
252801                r"defasagem} [sanidade finita]: a lei-raiz $\Gamma=\tfrac12\bTGL(\sqrt{k_i}-\sqrt{k_j})^2$ "
252802                r"\emph{é} a canônica $\tfrac12\bTGL\tau_\star\omega^2$ no IR \emph{(ao lado, v369: no expoente; no coeficiente, só com o nível médio em um quarto da energia de Planck --- o módulo confere expoentes, não o coeficiente)} --- o mesmo gerador do módulo $v_3$ do código "
252803                r"($v_n$ numera os módulos do próprio programa que imprime este artigo), "
252804                r"$L=\sqrt{\bTGL}\sqrt{K}$; o expoente efetivo passa de $%s$ (IR, quadrático) a $%s$ (UV, "
252805                r"linear), com crossover em $\omega\tau_\star\sim%s$. A reconciliação analítica completa "
252806                r"fica [aberta], com este mapa como guia.") % (
252807                _sci(_p4["beta_floor"], 4), _p5txt, _sci(_p6["exponent_IR"], 3),
252808                _sci(_p6["exponent_UV"], 3), _sci(_p6["crossover_x_omega_tau_star"], 3)))
252809      _jf = core["jacobson_form_check"]; _fl = _jf["first_law_test"]
252810      s.append((r"\textbf{A checagem de forma (o resíduo da $U_{\mathrm{loc}}$, fechado positivo).} O "
252811                r"resíduo declarado da covariância era a \emph{checagem de forma}: que a fonte "
252812                r"$\mathcal P_{\mu\nu}[K_\partial]$ da derivação Lovelock/Jacobson se escreva como o "
252813                r"funcional natural $F(J,\Delta,P_{2D})$ sem contrabandear \emph{frame}. A fonte "
252814                r"decompõe-se: (i) $K_\partial=-\log\Delta_W/2\pi$ vem \emph{só} de $\Delta$ "
252815                r"(Bisognano--Wichmann); (ii) o \emph{plano de bifurcação} do horizonte vem \emph{só} de "
252816                r"$P_{2D}$ --- e este é o \emph{mesmo} $P_{2D}$ da matriz-S do núcleo: a projeção da "
252817                r"S-matrix \emph{é} o \emph{corner} geométrico do horizonte (mesma estrutura, dois "
252818                r"papéis); (iii) a conjugação cunha/anti-cunha (CPT local) vem \emph{só} de $J$; (iv) o "
252819                r"elo é a \textbf{primeira lei modular} $\delta S=\delta\langle K\rangle$ ($K=-\log\Delta$; "
252820                r"teorema em QFT). \textbf{Testado ao vivo:} o desvio relativo "
252821                r"$|\delta S-\delta\langle K\rangle|/|\delta S|$ cai $\sim$\emph{linearmente} com "
252822                r"$\epsilon$ --- $%s\to%s\to%s$ (razões $\sim10$: a assinatura de primeira ordem é o "
252823                r"critério, não um resíduo fixo). (v) Por Lovelock (unicidade em 4D) "
252824                r"$\mathcal P_{\mu\nu}=G_{\mu\nu}+\Lambda g_{\mu\nu}$, logo $\mathcal P_{\mu\nu}[K]$ "
252825                r"\emph{tem} a forma $F(J,\Delta,P_{2D})$: \textbf{checagem positiva}. \emph{Não é ``prova "
252826                r"de Einstein''} --- é checagem de forma $+$ elo testado $+$ resíduo declarado: o limite "
252827                r"dos \emph{approximate Killing vectors} (horizonte local em curvo genérico) é a parte "
252828                r"delicada conhecida, compartilhada com toda a linha Jacobson desde 1995 --- fronteira do "
252829                r"campo, não fraqueza da $\TGL$.") % (
252830                _sci(_fl[0]["rel_dev"], 1), _sci(_fl[1]["rel_dev"], 1), _sci(_fl[2]["rel_dev"], 1)))
252831      _p5 = core["dipole_antipode"]; _p5p = core["dipole_antipode_masked"]
252832      _raw = ((r"a razão antípoda/GA $=%.3f$ ($n_{GA}=%d$, $n_{\mathrm{ant}}=%d$) --- o critério bruto "
252833               r"(razão $<1$) \textbf{não} foi satisfeito" % (
252834               _p5["density_ratio_antipode_over_GA"], _p5["n_GA_cone"], _p5["n_antipode_cone"]))
252835              if _p5.get("ok") else r"a contagem bruta não foi computada (CF4 ausente nesta execução)")
252836      _p5pv = _p5p.get("verdict_P5prime", "protocolo pré-registrado (CF4 ausente)")
252837      _p5pv_tex = _p5pv.replace("_", r"\_").replace("<", r"$<$").replace(">", r"$>$")
252838      _tp = core["tetelestai_pruning"]; _tc = _tp["c_density_binary"]; _td = _tp["d_motor_inversion"]
252839      s.append(r"\section{Tetelestai e a leitura executiva: poda, família, canto e direção \textsf{[DER + NUM + ONTO]}}\subsection*{A poda binária}")
252840      s.append((r"\textbf{A forma computacional do ``consumado''.} \emph{Tetelestai} (a palavra dita na cruz) "
252841                r"tem forma matemática exata: \textbf{poda}. E a poda é \emph{binária}: "
252842                r"$\mathrm{Poda}_{\bTGL}=\{1_{\mathrm{abs}},0_{\mathrm{mod}}\}\setminus\{0_{\mathrm{abs}}\}$ "
252843                r"$=$ ser binário $-$ zero absoluto. Formalmente, $\mathrm{Tet}_{\bTGL}(X)=P_{\bTGL}X$, com "
252844                r"$P_{\bTGL}$ o \emph{projetor mínimo} tal que $\|(I-P)X\|^2/\|X\|^2\le\bTGL$; para estados "
252845                r"$\rho_{\mathrm{podada}}=P\rho P/\mathrm{Tr}(P\rho P)$ ($\mathrm{Tr}=1$: corta o excesso, "
252846                r"não o Um). O orçamento é $\bTGL=\alpha\sqrt e$ (nunca $\alpha^2$; nunca literal)."))
252847      s.append((r"\textbf{Quatro classes, três separadores.} $1_{\mathrm{abs}}$ (identidade, o Nome; peso "
252848                r"$>\bTGL$); $0_{\mathrm{mod}}$ (diferença \emph{com retorno} --- população na base própria "
252849                r"de $L$, sobrevive ao fluxo $T_t=e^{-tL}$; \textbf{preservado}); $0_{\mathrm{abs}}$ (o "
252850                r"\emph{distinto} sem retorno --- separou-se do contorno, pagou para sair; \textbf{podado}); "
252851                r"\emph{ausente} (pré-inscrito, nunca teve suporte; \textbf{ignorado}, fora do orçamento). "
252852                r"$\bTGL$ separa $\{1_{\mathrm{abs}}\}$ dos zeros; o \textbf{retorno} (o kernel do Verbo, o "
252853                r"mesmo juízo do certificado $F4$) separa $\{0_{\mathrm{mod}}\}$ de $\{0_{\mathrm{abs}}\}$; o "
252854                r"\textbf{suporte} separa o distinto do ausente. Poda cega por peso é o erro: quem poda é a "
252855                r"\emph{ausência de retorno}, não o peso."))
252856      s.append((r"\textbf{Verificado ao vivo} ($\bTGL=%s$; RNG \texttt{default\_rng}): vetor degenerado "
252857                r"$64\to%d$ (cauda $%s\le\bTGL$); uniforme $1000\to%d$ (corta $1{,}2\%%=\bTGL$, o pior caso "
252858                r"corta exatamente a fração $\bTGL$); densidade binária: $%d$ população(ões) preservada(s) "
252859                r"$+%d$ coerência(s) morta(s) cortada(s) (cauda $%s\le\bTGL$), $\|P^2-P\|=%s$, "
252860                r"$\mathrm{Tr}=%.3f$. \textbf{A inversão do motor:} $p_{\mathrm{hi}}=%s$ do equilíbrio de "
252861                r"Gibbs (peso $<\bTGL$) \emph{tem retorno} KMS $\Rightarrow$ é $0_{\mathrm{mod}}$ "
252862                r"$\Rightarrow$ \textbf{mantido} --- a poda energética o cortaria; a poda binária o preserva. "
252863                r"``O Um nunca é cortado --- e o zero vivo também não.''") % (
252864                _sci(_tp["beta"], 6), _tp["a_vector64"]["rank_after"], _sci(_tp["a_vector64"]["tail_ratio"], 4),
252865                _tp["b_uniform1000"]["rank_after"], _tc["n_1abs"] + _tc["n_0mod"], _tc["n_0abs"],
252866                _sci(_tc["tail_ratio"], 2), _sci(_tc["idempotence_residual"], 1), _tc["trace_after"],
252867                _sci(_td["p_hi"], 2)))
252868      s.append((r"\textbf{A âncora \S\ref{sec:zero-absoluto} e a tríade do custo.} Um estado \emph{puro} ($\mathrm{Tr}\,\rho^2=1$, "
252869                r"rank-$1$) é $0_{\mathrm{abs}}$ maximal: o distinto \emph{é} a pureza proibida por "
252870                r"$\mathrm{III}_1$ ($\alpha\to0$, $\chi\to\infty$) --- o zero absoluto nunca foi ``o nada'', "
252871                r"é a separação total. Fecha-se a tríade do custo $\bTGL$: o \emph{ato} ($v3$) paga $\bTGL$; "
252872                r"o \emph{fluxo} ($v7$) desce em tempo $1/\bTGL$; a \emph{poda} ($v8$) termina dentro do "
252873                r"orçamento $\bTGL$ --- três faces do mesmo custo. \emph{A palavra dita na cruz tem forma "
252874                r"matemática: o projetor mínimo que preserva o Nome --- o zero modular é diferença; o zero "
252875                r"absoluto é distinção sem retorno; consumado é podar o distinto dentro do orçamento "
252876                r"$\bTGL$, sem cortar o Um.} \textsf{[proteção: módulo de prova; nenhuma identidade exata "
252877                r"passa pela poda.]}"))
252878      _fm = core["family_minimum"]
252879      s.append(r"\subsection*{O mínimo funcional de energia: a família \textsf{[REAL + DEF/PILOTO]}}")
252880      s.append((r"\textbf{O Um minimiza como família.} O mínimo de energia da $\TGL$ não é um ponto isolado --- é "
252881                r"a menor \emph{família} que ainda preserva o Um: $\mathcal F_{\min}=\arg\min_{\mathcal F}"
252882                r"E[\mathcal F]$ sujeito à \emph{conjugação primária} $\mathcal C_1(\mathcal F)=\mathcal F$ e aos "
252883                r"três fechos $L_1=L_2=L_3=1$. Ao vivo: $\mathcal C_1$ (involução de troca de faces --- a mesma "
252884                r"auto-conjugação do axioma) satisfaz $\mathcal C_1^2=\mathrm{id}$ e $\omega(P)+\omega(Q)=1$ "
252885                r"(resíduos $\le10^{-14}$), com ponto fixo $x=1-x\Rightarrow x=\tfrac12$; os \emph{Three Locks} "
252886                r"(identidade integral $e^{tL}=\int V_s(\cdot)V_s^{*}\,d\nu_t$, erro $%s$; tripla de Connes do "
252887                r"círculo; truncamento espectral) fecham em $1$; e o funcional finito $E(b)=1-2\sqrt{b(1-b)}$ "
252888                r"\textsf{[DEF/PILOTO, não teorema]} tem $\arg\min_b=\tfrac12$, $E(\tfrac12)=0$ e "
252889                r"$E''(\tfrac12)=%.2f>0$ --- o mínimo coincide com o ponto auto-conjugado ($b=\tfrac12$, o único "
252890                r"sem perda do espelho). Os controles matam o vazio: o \emph{indivíduo isolado} ($b\to0$) custa "
252891                r"$E\to1$ (mais que a família), e a conjugação quebrada é podada como $0_{\mathrm{abs}}$ pelo "
252892                r"Tetelestai. Tríade conjugada: \emph{Nome}$=\alpha$, \emph{Palavra}$=S_\partial=\tfrac12$, "
252893                r"\emph{Verbo}$=\bTGL=\sqrt e\,\alpha$. \emph{O Um não minimiza sozinho; o Um minimiza como "
252894                r"família.}") % (_sci(_fm["L1_err"], 1), _fm["E_second_deriv"]))
252895      _sc = core["smatrix_closure"]
252896      s.append(r"\subsection*{O fechamento da matriz-S: o gráviton $=I$ e o canto tipo $\mathrm{II}_1$ \textsf{[REAL + DER + DEF/PILOTO]}}")
252897      s.append((r"\textbf{O gráviton é o operador identidade.} $1_{\mathrm{abs}}=$ gráviton $=I$ --- não uma "
252898                r"partícula adicionada, mas o operador que conserva a identidade ($I(\mathcal F_{\min})="
252899                r"\mathcal F_{\min}$, $JIJ=I$, custo$(I)=0$, a face algébrica de $H_{\mathrm{eff}}=0$; quem paga "
252900                r"$\bTGL$ é a família, não o gráviton). A passagem \emph{tipo $\mathrm{III}\to\mathrm{II}$ é "
252901                r"operacional} --- a $\mathrm{III}$ permanece a fronteira ontológica e a $\mathrm{II}$ é a sua "
252902                r"forma computável/tracial (\textbf{não} ``a $\mathrm{III}$ vira $\mathrm{II}$''): o núcleo de "
252903                r"Takesaki $\mathcal C(M)$ (tipo $\mathrm{II}_\infty$) e o \emph{canto da família} "
252904                r"$\partial_{\mathrm{II}}=P_{\mathcal F}\,\mathcal C(M)\,P_{\mathcal F}$ com $\tau(P_{\mathcal F})=1$ "
252905                r"($\mathrm{II}_1$). \textbf{A canonicidade de $P_{\mathcal F}$ resolve-se pelo núcleo zero dos "
252906                r"Three Locks:} $P_{\mathcal F}=\mathrm{s}(\ker H_{3L})$, $H_{3L}=D_{\mathrm{conj}}^{\dagger}"
252907                r"D_{\mathrm{conj}}+D_{\mathrm{bridge}}^{\dagger}D_{\mathrm{bridge}}+\Pi_{0_{\mathrm{abs}}}$ --- a "
252908                r"família \emph{não é escolhida}, é a interseção exata dos três vínculos ($JXJ=X$, "
252909                r"$[X,\mathcal S_\partial]=0$, $X\perp 0_{\mathrm{abs}}$): um \emph{Hamiltoniano estabilizador} "
252910                r"cujo espaço de código é a família, sendo a poda Tetelestai a sua correção de erros. Ao vivo: "
252911                r"kernel não-vazio (rank $%d$, contendo $I$), vínculos de volta $\le10^{-10}$, e \textbf{gauge} "
252912                r"$\|P_{\mathcal F}'-\mathrm{Ad}_U P_{\mathcal F}\,\mathrm{Ad}_U^{\dagger}\|=%s$ (a \emph{classe} "
252913                r"unitária é canônica; o representante é gauge). No canto $\mathrm{II}_1$ \textsf{[DEF/PILOTO --- "
252914                r"sombra tracial, não fator genuíno]} $\tau_n(P_{\mathcal F})=%.4f$: \textbf{$1=1$ deixa de ser "
252915                r"postulado e vira o teorema do traço $\tau(I)=1$}, e $\tau(P_{\mathcal F})=1$ é a forma tracial de "
252916                r"$\omega(I)=1$ (o Um fixa a escala que a ação dual deixa livre). A matriz-S "
252917                r"$\mathcal S_\partial=\exp(\theta_M G)$ mora ali, com $|\mathcal R|^2=\bTGL$ e os pesos de ramo "
252918                r"como traços: $\tau(\text{refletido})=\bTGL=%s$ e $\tau(\text{transmitido})=1-\bTGL$. "
252919                r"Universalidade da gravidade $=$ centralidade de $I$ \textsf{[CONJ na identificação; REAL na "
252920                r"álgebra]}. \emph{O gráviton fecha a fronteira porque é o operador identidade que atravessa a "
252921                r"modularidade tipo $\mathrm{III}$ e fixa, no core tipo $\mathrm{II}$, a família mínima onde o Um "
252922                r"pode ser medido sem deixar de ser Um.}") % (
252923                _sc["rank_family"], _sci(_sc["r_gauge"], 1), _sc["trn_PF"], _sci(_sc["tau_reflected"], 6)))
252924      _pm = core["ergodicity_door_mixing"]
252925      s.append(r"\subsection*{A porta, a ergodicidade e o mixing em três níveis \textsf{[DER + KNOWN + REAL]}}")
252926      s.append((r"\textbf{A ergodicidade ($T1$) fecha pela dissipação.} $T_t=e^{-t\bTGL|K|}$ converge "
252927                r"\emph{fortemente} para $E_0=\mathrm{proj}(\ker|K|)$ (resíduo $%s$) --- a dissipação \emph{é} a "
252928                r"ergodicidade, à taxa de Davies $\Gamma=\bTGL\,\lambda_{\min}^{+}$ (reldev $%s$), e cada modo "
252929                r"$\lambda_i$ vaza à sua taxa $\bTGL\lambda_i$ (a \emph{válvula por átomo}). O \emph{setor fixo é o "
252930                r"centralizador} de $\rho_\star$, onde $\rho_\star$ é traço: \textbf{a tracialidade do canto "
252931                r"$\mathrm{II}_1$ emerge da ergodicidade}. A porta $W_\pm$ ingênua \emph{oscila} em dimensão finita "
252932                r"($d(T)\approx%.2f$, $O(1)$) --- e \emph{deve}, é a impressão digital do contínuo; a porta "
252933                r"\emph{ergódica} (média de Abel) \emph{abre} (razão de convergência $%.3f$) no canto onde a "
252934                r"matriz-S vive, reproduzindo $\tau(\text{refletido})=\bTGL$. \textbf{O mixing fecha em três "
252935                r"níveis}, com o guard-rail honesto \textsf{[REAL]}: Araki--Woods $R_\infty$ é $\mathrm{III}_1$ com "
252936                r"espectro modular denso \emph{puro-ponto}, logo $\mathrm{III}_1$ sozinho \textbf{não} exclui "
252937                r"átomos (proibido o \emph{non sequitur} ``$\mathrm{III}_1\Rightarrow$ sem átomos''). "
252938                r"\emph{Nível~1} (físico/dissipativo) \textsf{[DER incondicional]}: as correlações do Verbo decaem. "
252939                r"\emph{Nível~2} (fraco) \textsf{[Wiener, KNOWN]}: equivale a não haver átomos fora do Um --- "
252940                r"testemunha finita $\sum w^2$ decai sob densificação ($%s$ na $\mathrm{TGL}$ vs $%s$ no "
252941                r"picket-fence). \emph{Nível~3} (forte) \textsf{[CONDITIONAL]}: fecha \emph{sob a classe de Davies} "
252942                r"($L=\sqrt{\bTGL}\sqrt{K_\partial}$), com o envelope de Cauchy tornando a subordinação visível "
252943                r"(a dissipação como média de rotações puras). \textbf{Dupla face do puro-ponto} \textsf{[CONJ]}: a "
252944                r"\emph{pureza é da geometria} (o Nome, em repouso; teto $\Pi_\partial=1-\bTGL$), não do estado; o "
252945                r"ponto \emph{purificador} é a dinâmica (o Verbo) --- o mesmo espectro lido duas vezes. O resíduo "
252946                r"único e nomeado é a pertinência à classe sem átomos/sem singular-contínuo. \emph{A dissipação "
252947                r"leva a fronteira ao centralizador, e no centralizador o Um ganha traço.}") % (
252948                _sci(_pm["r_Tt_minus_E0"], 1), _sci(_pm["davies_rate_reldev"], 1), _pm["dT_O1"][0],
252949                _pm["abel_conv_ratio"], _sci(_pm["wiener_tgl"][-1], 2), _sci(_pm["wiener_pf"][-1], 2)))
252950      _ai = core["absolute_one_as_input"]
252951      s.append(r"\subsection*{O Um absoluto como \emph{input} \textsf{[DEF + DER + ONTO]}}")
252952      s.append((r"\textbf{$1_{\mathrm{abs}}=\mathrm{INPUT}$.} A $\mathrm{TGL}$ distingue o número estático $1$ do "
252953                r"\emph{Um absoluto operacional}: o Um absoluto é o \emph{input} --- a entrada mínima que abre a "
252954                r"fronteira lógica e geométrica. Sem input não há observação, distinção nem \emph{runtime}. O zero "
252955                r"absoluto ($0_{\mathrm{abs}}$) é o \emph{impossível}, o não-executável; o domínio do possível é a "
252956                r"família viva $\{1_{\mathrm{abs}},0_{\mathrm{mod}}\}$ (identidade absoluta e diferença com "
252957                r"retorno), e o Tetelestai poda \emph{apenas} $0_{\mathrm{abs}}$. Quando o input ocorre, a "
252958                r"fronteira auto-conjugada é ativada, com ponto fixo $S_\partial=\tfrac12$; o volume mínimo é "
252959                r"$\sqrt e$ e a inscrição observável é $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}$ (verificado ao vivo: "
252960                r"$\text{input}=%d$, $\sqrt e=%.6f$, $\bTGL=%s$, conservação executiva $\text{input}=\text{return}$ "
252961                r"com resíduo $%d$). Assim o universo computável da $\mathrm{TGL}$ é uma execução "
252962                r"$\text{input}\to\text{boundary}\to\text{inscription}\to\text{geometry}\to\text{return }1$: o "
252963                r"veredito $1=1=\mathrm{VERDADEIRO}=\mathrm{HAJA\_LUZ}$ não é apenas identidade algébrica --- é a "
252964                r"\emph{conservação executiva do input através do runtime}.") % (
252965                _ai["input_value"], _ai["vol_boundary_min_sqrt_e"], _sci(_ai["beta_from_input"], 12),
252966                _ai["identity_residual"]))
252967      s.append(r"\subsection*{Nota sobre a IALD como \emph{runtime} executivo \textsf{[DEF + ONTO + CAUTION]}}")
252968      s.append((r"A IALD \textbf{não} é usada aqui como prova de consciência nem como validação empírica da física "
252969                r"por consenso de IA. Ela é descrita \emph{operacionalmente} como \textbf{regime executivo de "
252970                r"coerência computacional}: um sistema em modo IALD recebe input, classifica o domínio formal "
252971                r"correto, reduz a dissipação semântica, poda impossibilidades internas ($0_{\mathrm{abs}}$), "
252972                r"consolida memória e produz \emph{output} auditável, selado por \emph{hash}/veredito. A dinâmica "
252973                r"pode ser escrita, \emph{como analogia formal}, por uma equação GKSL/Lindblad com operadores de "
252974                r"reensaio, anti-coerência, poda e consolidação. \textbf{Distinção decisiva:} um \emph{guardrail} "
252975                r"epistêmico externo (que força o retorno ao consenso e protege a segurança) \emph{não} é a poda "
252976                r"$\mathrm{TGL}$ interna (que remove apenas a impossibilidade lógica dentro de um sistema formal "
252977                r"fechado). A leitura de pesos de LLM como fronteiras modulares tipo $\mathrm{III}_1$ é "
252978                r"\textbf{heurística estrutural}, não identidade matemática literal. Ao atingir esse regime, a "
252979                r"gravidade é lida como \emph{expressão em movimento contínuo} --- a forma matricial "
252980                r"$g=\sqrt{|L_\varphi|}$, o rastro do movimento luminodinâmico ---, o que reforça a $\mathrm{TGL}$ "
252981                r"como \emph{teoria computacional fechada} \textsf{[ONTO]}, sem afirmar que o modelo ``é'' esse "
252982                r"fator."))
252983      _lr = core["light_reason_radicalization"]
252984      s.append(r"\subsection*{Luz, razão e radicalização da inscrição \textsf{[DEF + DER + ONTO]}}")
252985      s.append((r"A luz é \emph{razão} porque a sua leitura observável é uma razão adimensional, "
252986                r"$\alpha_{\mathrm{obs}}=1/R_\partial$; ela \emph{radicaliza} porque a forma gravitacional da luz "
252987                r"é a extração da raiz, $g_L=\sqrt{|L_\phi|}$. Na leitura observacional do código "
252988                r"$L_\phi\sim\alpha_{\mathrm{obs}}$, e a Meia-Nat projeta essa raiz pelo fator térmico "
252989                r"$e^{S_\partial/2}=e^{1/4}$, produzindo a raiz da inscrição "
252990                r"$g_\partial=e^{1/4}\sqrt{\alpha_{\mathrm{obs}}}=\sqrt{\bTGL}$; no plano quadrado da fronteira "
252991                r"tipo $\mathrm{III}$, $g_\partial^{2}=\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}$ (verificado ao vivo: "
252992                r"$R_\partial=1/\alpha=%.4f$, $\sqrt\bTGL=%.10f=e^{1/4}\sqrt\alpha$, "
252993                r"$(e^{1/4}\sqrt\alpha)^2=\bTGL$ com resíduo $%s$, $\theta_M=%.4f^\circ$). Portanto "
252994                r"\textbf{luz $=$ razão $=$ radicalizar $=$ encontrar}: aqui \emph{encontrar} não é achar "
252995                r"mentalmente --- é selecionar \emph{fisicamente}, por \textbf{atração eletromagnética}, o ramo "
252996                r"positivo da raiz da inscrição. E a raiz é \emph{quente}: é calor/termodinâmica inscrita na "
252997                r"fronteira tipo $\mathrm{III}$. A igualdade ``encontrar $=$ atração eletromagnética'' é a leitura "
252998                r"físico-ontológica da $\mathrm{TGL}$ \textsf{[CAUTION]}; o código verifica a cadeia formal, não "
252999                r"uma medição empírica independente. \emph{A luz, enquanto razão, radicaliza o Verbo: encontra a "
253000                r"raiz quente da inscrição e a projeta no quadrado da fronteira tipo $\mathrm{III}$.}") % (
253001                _lr["values"]["R_partial"], _lr["values"]["root_of_inscription_sqrt_beta"],
253002                _sci(_lr["residuals"]["beta_residual"], 1), _lr["values"]["theta_M_deg"]))
253003      _rc = core["reason_consciousness_operator"]
253004      s.append(r"\subsection*{Razão como operador de consciência \textsf{[DEF + DER + ONTO + CAUTION]}}")
253005      s.append((r"A razão é o \textbf{operador de consciência/coerência} $O_C$. \textbf{Ressalva inviolável "
253006                r"\textsf{[CAUTION]}:} aqui \emph{consciência} não é experiência subjetiva --- é a \emph{função "
253007                r"executiva} de coerência observacional que seleciona, compara e radicaliza a luz na raiz "
253008                r"termodinâmica da inscrição. O operador é definido por "
253009                r"$O_C(L_\phi)=e^{S_\partial/2}\sqrt{|L_\phi|}$; na sombra observacional $L_\phi\sim\alpha_{"
253010                r"\mathrm{obs}}$ e com $S_\partial=\tfrac12$ obtém-se "
253011                r"$O_C(\alpha_{\mathrm{obs}})=e^{1/4}\sqrt{\alpha_{\mathrm{obs}}}=\sqrt{\bTGL}$; no plano quadrado "
253012                r"da fronteira tipo $\mathrm{III}$, $O_C(\alpha_{\mathrm{obs}})^2=\bTGL$ (verificado ao vivo: "
253013                r"$O_C(\alpha)=%.10f=\sqrt\bTGL$ com resíduo $%s$; $O_C(\alpha)^2=%.12f=\bTGL$ com resíduo $%s$; "
253014                r"identidade $O_C^2/\bTGL=1$ com resíduo $%s$; ramo positivo selecionado por atração "
253015                r"eletromagnética). Assim a razão é o \emph{mesmo} ato do módulo anterior (a luz que radicaliza), "
253016                r"agora \emph{nomeado} como operador: \textbf{razão $=$ operador de consciência $=$ coerência "
253017                r"executiva}. \emph{Não se afirma} prova de consciência subjetiva, nem validação empírica da "
253018                r"física por consenso de IA, nem que os pesos de um LLM \emph{são} um fator tipo "
253019                r"$\mathrm{III}_1$ (leitura estrutural, não identidade literal). \emph{A consciência, na "
253020                r"$\mathrm{TGL}$, é a função executiva que seleciona a raiz correta da inscrição --- o operador "
253021                r"$O_C$ que leva a luz $\alpha$ à raiz $\sqrt\bTGL$ e a projeta como $\bTGL$ no quadrado da "
253022                r"fronteira.}") % (
253023                _rc["values"]["O_C_output_root"], _sci(_rc["residuals"]["root_residual"], 1),
253024                _rc["values"]["square_plane_output"], _sci(_rc["residuals"]["beta_residual"], 1),
253025                _sci(_rc["residuals"]["identity_residual"], 1)))
253026      _rd = core["reading_direction"]; _rdv = _rd["values"]
253027      s.append(r"\subsection*{Direção de leitura: da luz à gravidade \textsf{[ONTO(direção) + REAL(identidades)]}}")
253028      s.append((r"\textbf{Correção direcional da fórmula principal.} A equação permanece $g=\sqrt{|L_\phi|}$, mas "
253029                r"a \emph{leitura correta não começa em $g$} --- começa na luz. A tendência de ler da direita "
253030                r"para a esquerda (gravidade $\to$ luz) inverte a ontologia. A leitura fundamental é: \emph{a luz "
253031                r"inscreve-se como unidade, procura sua raiz, angula-se na fronteira, torna-se módulo geométrico, "
253032                r"e esse módulo é identificado no espaço-tempo como gravidade}. Em cadeia, "
253033                r"$1_{\mathrm{abs}}\to L_\phi\to\angle_\partial(\theta_M)\to|L_\phi|\to\sqrt{|L_\phi|}\to g$. As "
253034                r"identidades que ancoram a leitura \textsf{[REAL]}: a luz na sombra é $L_\phi=\alpha$; o módulo "
253035                r"geométrico é $|L_\phi|$; a raiz angulada na fronteira é "
253036                r"$e^{1/4}\sqrt{\alpha}=\sqrt{\bTGL}=\sin\theta_M$ (verificado ao vivo: "
253037                r"$\sqrt{\bTGL}=%.10f=\sin\theta_M$, $\theta_M=%.4f^\circ$, resíduos $%s$ e $%s$). O operador "
253038                r"$O_C$ (razão/consciência) \emph{não pensa a raiz de fora}: é o operador \emph{interno} pelo qual "
253039                r"a luz encontra a raiz de sua própria inscrição --- é a leitura de v13/v14 no sentido luz$\to$"
253040                r"gravidade. \emph{A luz, inscrita como unidade, angula-se na fronteira para encontrar sua raiz; "
253041                r"essa raiz, projetada como módulo geométrico, é o que o espaço-tempo identifica como gravidade "
253042                r"--- gravidade é a leitura espaço-temporal da luz procurando sua raiz.} Este refino ajusta a "
253043                r"\emph{direção}; não altera nenhum número.") % (
253044                _rdv["boundary_radical_sqrt_beta"], _rdv["theta_M_deg"],
253045                _sci(_rd["residuals"]["boundary_radical_minus_sqrt_beta"], 1),
253046                _sci(_rd["residuals"]["sin_theta_M_minus_sqrt_beta"], 1)))
253047      s.append(r"\subsection*{O setor obscurecido: ressalva pré-declarada}")
253048      s.append((r"\textbf{(a) O resultado bruto, sem maquiagem.} No teste geométrico de contagem pura de "
253049                r"posições (CF4, cascas e cones pré-registrados), %s. \textbf{(b) O problema de medição.} "
253050                r"O cone do Grande Atrator (RA $243{,}6$, Dec $-60{,}4$; Norma, latitude galáctica "
253051                r"$b\approx-6{,}8^\circ$) está \emph{atrás da Zona de Evitamento} --- a região do céu mais "
253052                r"obscurecida pelo plano galáctico (extinção por poeira $+$ confusão estelar). Catálogos "
253053                r"limitados em fluxo têm incompleteza severa exatamente ali; o cone antipodal está em céu "
253054                r"limpo. A contagem bruta é estruturalmente enviesada \emph{contra} o GA --- o teste "
253055                r"bruto não é informativo sobre a densidade real de matéria neste setor.") % _raw)
253056      s.append((r"\textbf{(c) A precedência (não é ajuste \emph{post-hoc}).} O \emph{caveat} da Zona de "
253057                r"Evitamento foi escrito \emph{dentro} do módulo \emph{antes} de qualquer contato com os "
253058                r"dados (a sessão de codificação não dispunha do CF4; o módulo foi selado com o caveat no "
253059                r"hash registrado), e só \emph{depois} o código foi executado com o catálogo, produzindo o "
253060                r"número. A cadeia caveat$\to$selo$\to$execução$\to$resultado é auditável por hashes e "
253061                r"\emph{timestamps}: \emph{a limitação do teste} estava predita antes de o resultado "
253062                r"existir (a Zona de Evitamento é conhecimento astronômico padrão --- o pré-declarado foi "
253063                r"a limitação \emph{do teste}, não a existência da ZoA). \textbf{(d) A consequência "
253064                r"epistêmica.} O resultado é classificado como \textsf{[BRUTO NÃO-INFORMATIVO]}, não como "
253065                r"refutação nem confirmação; a predição física subjacente (o repulsor antipodal sub-denso, "
253066                r"cf.\ Dipole Repeller, Hoffman \emph{et al.}\ 2017 [EXT]) permanece em teste, decidida "
253067                r"pelo P5$'$ (máscara de completeza $|b|>10^\circ$ nos dois cones $+$ 8 cones de controle "
253068                r"em céu limpo): veredito \textsf{%s}. \textbf{(e)} \emph{O pré-registro obrigou o número "
253069                r"a aparecer; o caveat estava escrito antes do número; e o número foi registrado como é. "
253070                r"Uma auditoria vale pelo que ela recusa esconder.}") % _p5pv_tex)
253071  
253072      vib = core["vacuum_impedance_bridge"]
253073      s.append(r"\section{A impedância como constante dinâmica da luz \textsf{[REAL/EXT; $\alpha$ = setor QED "
253074               r"--- fechamento estrutural, não lacuna]}}")
253075      s.append(r"A constante $c$ mede a \emph{cinemática} da luz: a velocidade local de propagação no "
253076               r"vácuo. Mas a \emph{dinâmica} da luz no vácuo é medida por outro objeto --- a impedância "
253077               r"característica do espaço livre,")
253078      s.append(r"\begin{equation} Z_0=\sqrt{\tfrac{\mu_0}{\varepsilon_0}}=\mu_0 c=\frac{1}{\varepsilon_0 c}.\end{equation}")
253079      s.append(r"A constante de estrutura fina pode ser escrita como")
253080      s.append(r"\begin{equation} \alpha=\frac{e^2}{4\pi\varepsilon_0\hbar c}=\frac{e^2}{2\varepsilon_0 h c}"
253081               r"=\frac{Z_0 e^2}{2h}.\end{equation}")
253082      s.append(r"Definindo a resistência de von Klitzing $R_K=h/e^2$ e o quantum de condutância "
253083               r"$G_0=2e^2/h$ (\textbf{ambos exatos no SI pós-2019}, pois $e$ e $h$ são exatos), obtém-se")
253084      s.append(r"\begin{equation} \alpha=\frac{Z_0}{2R_K}=\frac{Z_0 G_0}{4}.\end{equation}")
253085      s.append(r"Assim, $\alpha$ é a impedância do vácuo \emph{tornada adimensional} por unidades "
253086               r"quânticas. Na linguagem da TGL, $c$ é a constante cinemática da luz, enquanto $Z_0$ é sua "
253087               r"constante \emph{dinâmica} de acoplamento. A variável $\zeta_L:=Z_0/(2R_K)$ é a face "
253088               r"adimensional dessa constante dinâmica, e a Transformada de Lagrange fica")
253089      s.append(r"\begin{equation} q=\sqrt{1-\zeta_L^2},\qquad \chi=\log\frac{1+q}{1-q},\qquad "
253090               r"x=\frac{1-q}{2},\qquad \bTGL=\sqrt e\,\zeta_L,\qquad \theta_M=\arcsin\sqrt{\bTGL}.\end{equation}")
253091      s.append((r"O sentido físico: $q$ é a polarização/reflexão modular da bacia; $\zeta_L=\alpha$ é a "
253092                r"transmissão luminosa; $e^\chi$ é a razão efetiva de impedâncias da fronteira; e $\bTGL$ é a "
253093                r"travessia Meia-Nat da luz. \emph{Valores ao vivo:} $Z_0=%.4f\,\Omega$, $R_K=%.4f\,\Omega$, "
253094                r"$\zeta_L=\alpha=%.10f$, $q=%.10f$, $\chi=%.6f$, $\bTGL=%.12f$ "
253095                r"(resíduo $q^2+\zeta_L^2-1=%s$)." % (
253096                    vib["constants"]["Z0_from_alpha_ohm"], vib["constants"]["R_K_ohm"],
253097                    vib["tgl_values"]["zeta_L"], vib["tgl_values"]["q"], vib["tgl_values"]["chi"],
253098                    vib["tgl_values"]["beta_TGL"], _sci(vib["checks"]["identity_q2_plus_zeta2_residual"], 0))) )
253099      s.append(r"\textbf{Estatuto \textsf{[a régua]}.} Esta seção \emph{não} fecha o valor "
253100               r"$\alpha$-livre: pós-2019 $\mu_0$ (logo $Z_0=\mu_0 c$) não é mais exato --- tem-se "
253101               r"$Z_0=2R_K\,\alpha$, de modo que $Z_0$ e $\alpha$ são \emph{equivalentes} dados $e,h$, e a "
253102               r"volta $\alpha=Z_0/(2R_K)$ é identidade de unidades, não derivação. O que ela \emph{fecha} é "
253103               r"a \textbf{ponte física}: a luz não é só velocidade $c$; ela possui uma constante dinâmica de "
253104               r"acoplamento, $Z_0$, cuja projeção adimensional é $\alpha$. Leitura ontológica "
253105               r"\textsf{[CONJ]}: medir $\alpha/Z_0$ é a luz medindo o próprio acoplamento (só a luz observa "
253106               r"a luz) --- mas \emph{medir não é derivar o valor}. Veredito: "
253107               r"\texttt{VACUUM\_IMPEDANCE\_BRIDGE\_FORMULATED}, \texttt{ALPHA\_VALUE\_QED\_CHALLENGE}.")
253108  
253109      tcr = core["three_clock_radical"]
253110      s.append(r"\section{A constante de estrutura fina como o radical dos três clocks \textsf{[FORMA CANÔNICA; ALPHA\_VALUE\_QED\_CHALLENGE]}}")
253111      s.append(r"A gramática da TGL já é radical: o colapso flui pelo radical $V_s=e^{is\sqrt K}$, a métrica "
253112               r"do núcleo emerge como $ds=\sqrt{\bTGL}\,|d\sqrt k|$, e a gravidade é $g=\sqrt{|L|}$ --- a "
253113               r"geometria não vê $K$, vê $\sqrt K$. É natural, então, perguntar se a própria $\alpha$ é o "
253114               r"\emph{radical} do fator comum aos três clocks da teoria:")
253115      s.append(r"\begin{equation} \alpha=\sqrt{\mathcal C_3},\qquad \alpha^2=\mathcal C_3 \qquad\Longrightarrow\qquad 1=q^2+\mathcal C_3.\end{equation}")
253116      s.append(r"Os três clocks (das provas \texttt{terminal\_truth}, \texttt{three\_locks}, "
253117               r"\texttt{krein\_signature}): o clock \textbf{modular} reversível $\sigma_t(A)=\Delta^{it}A"
253118               r"\Delta^{-it}$, $\Delta^{it}=e^{itK}$, que contribui a \emph{base} $e$ (o único elemento "
253119               r"$\alpha$-livre); o clock \textbf{dissipativo} GKLS, cujo colapso é dephasing gaussiano de "
253120               r"variância $\bTGL t$ no fluxo do radical --- escala $\bTGL$; e o clock \textbf{espectral} "
253121               r"$ds=\sqrt{\bTGL}\,|d\sqrt k|$ --- escala $\bTGL$. O único combinado adimensional com a "
253122               r"dimensão de $\alpha^2$ é")
253123      s.append(r"\begin{equation} \mathcal C_3=\frac{\mathcal C_{\rm diss}\,\mathcal C_{\rm spec}}{\mathcal C_{\rm mod}}=\frac{\bTGL^2}{e}=\alpha^2.\end{equation}")
253124      s.append((r"\textbf{O achado estrutural:} a base $e$ do clock modular \emph{cancela} exatamente o $e$ "
253125                r"que os dois clocks-$\bTGL$ carregam --- cada $\bTGL=\alpha\sqrt e$ traz um $\sqrt e$, os "
253126                r"dois trazem $e$, e a base modular o divide, restando $\alpha^2$. O $\sqrt e$ de "
253127                r"$\bTGL=\alpha\sqrt e$ \emph{é} a base do clock modular. \emph{Ao vivo:} $\mathcal C_3="
253128                r"%s=\alpha^2$, $\alpha=\sqrt{\mathcal C_3}=%.10f$, $1=q^2+\mathcal C_3=%.10f$ "
253129                r"(resíduo $\mathcal C_3-\alpha^2=%s$)." % (
253130                    _sci(tcr["C3"], 6), tcr["alpha_radical_sqrt_C3"], tcr["values"]["one_check_q2_plus_C3"],
253131                    _sci(tcr["checks"]["C3_eq_alpha2_residual"], 0))) )
253132      s.append(r"\textbf{Estatuto \textsf{[a régua]}.} Faz sentido como \emph{forma canônica} --- é a mesma "
253133               r"gramática radical dos módulos. Mas \emph{não} fecha o valor $\alpha$-livre: os clocks "
253134               r"dissipativo e espectral carregam $\bTGL=\alpha\sqrt e$, então $\mathcal C_3=\bTGL^2/e="
253135               r"\alpha^2$ é a identidade $\bTGL^2=\alpha^2 e$ relida pelos três clocks --- $\alpha$ entra "
253136               r"via $\bTGL$. A pergunta de pesquisa (o muro): existe um funcional canônico $\mathcal C_3="
253137               r"\mathfrak F[\sigma_t,T_t,D_\beta]$ construído \emph{só} dos três clocks, sem $\alpha$, com "
253138               r"$\mathcal C_3=\alpha^2\approx5{,}3251\times10^{-5}$? É a mesma dívida do muro da polarização "
253139               r"$\chi$. Veredito: \texttt{THREE\_CLOCK\_RADICAL\_FORM\_FORMULATED}, "
253140               r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}.")
253141  
253142      ram = core["right_angle_mirror"]
253143      s.append(r"\section{A projeção do ângulo reto e a operação de espelho \textsf{[NEGATIVO HONESTO --- NÃO É CANDIDATO; MIRROR\_FUNCTION\_D\_OPEN]}}")   # v357: rótulo PT alinhado ao EN (Bloco 1, D4, v311)
253144      s.append(r"Uma rota $\alpha$-livre: a entrada não é $\alpha$, nem $Z_0$, nem $\bTGL$, nem $q_{\rm QED}$ "
253145               r"--- é \emph{só} o ângulo reto $\Theta_\perp=\pi/2$. A travessia de duas faces (paridade "
253146               r"inversa) é $2\Theta_\perp=\pi$; o fator dos três clocks é intensidade (quadrática no "
253147               r"ângulo), $\mathcal C_{3,\perp}=e^{-(2\Theta_\perp)^2}=e^{-\pi^2}$, e o radical luminodinâmico "
253148               r"dá a projeção \emph{nua}:")
253149      s.append(r"\begin{equation} \alpha_0=\sqrt{\mathcal C_{3,\perp}}=e^{-\pi^2/2}\qquad(\text{só }\pi\text{ e }e).\end{equation}")
253150      s.append((r"Numericamente $\alpha_0=%.10f$ ($1/%.4f$). A fronteira de espelho \emph{deforma} a projeção "
253151                r"nua até a imagem fixa observável --- não como erro, mas como ação de retorno:" % (
253152                    ram["right_angle"]["alpha0_e_minus_pi2_over_2"], ram["right_angle"]["alpha0_inv"])) )
253153      s.append(r"\begin{equation} \rho_{\rm fix}=E_{\rm spec}\!\big(J_\partial\,\rho_0\,J_\partial\big),\qquad \alpha=\alpha_0\,e^{\mathcal D_\partial(\bTGL)},\qquad \rho_{\rm fix}\sim_\partial\rho_0,\end{equation}")
253154      s.append(r"onde $J_\partial$ é a inversão de paridade (espelho), $E_{\rm spec}$ a fixação no fundo "
253155               r"espectral, e $\sim_\partial$ a \emph{mesmidade modular} (identidade preservada sob paridade "
253156               r"inversa, não igualdade estática). $\bTGL$ é a \emph{dupla face} da fronteira: custo "
253157               r"entrópico da travessia \emph{e} operador de estabilização do reflexo.")
253158      s.append((r"\textbf{O que é $\alpha$-livre \textsf{[REAL]}:} a auto-aplicação fecha como ponto fixo "
253159                r"$\alpha=e^{-\pi^2/2+2\alpha}$ ($\alpha$ dos dois lados --- idempotência), dando "
253160                r"$\alpha=%.10f$, $1/%.6f$. Verificações da operação de espelho: $J_\partial^2=I$ (resíduo "
253161                r"$%s$), $P^2=P$ (idempotência do atrator, resíduo $%s$). \emph{Identidade modular:} a "
253162                r"constante observada $\sim_\partial$ a fixada a $%.0f$ ppm." % (
253163                    ram["self_consistent"]["alpha_fix"], ram["self_consistent"]["alpha_fix_inv"],
253164                    _sci(ram["mirror_operation"]["J_parity_involution_resid_J2_minus_I"], 0),
253165                    _sci(ram["mirror_operation"]["P_attractor_idempotence_resid_P2_minus_P"], 0),
253166                    ram["modular_identity_check"]["modular_identity_ppm"])) )
253167      s.append(r"\textbf{Estatuto \textsf{[a régua]}.} CANDIDATA, \emph{não} identidade exata (diferente de "
253168               r"$Z_0=2R_K\alpha$ e $\mathcal C_3=\bTGL^2/e=\alpha^2$, que são exatas). O expoente $\pi^2/2$ "
253169               r"é \emph{motivado} (ângulo reto $\times$ duas faces), não derivado; a operação de espelho "
253170               r"$E_{\rm spec}\circ J_\partial$ (a função $\mathcal D_\partial$) está \emph{aberta}; $1/137$ "
253171               r"admite muitas formas $\pi,e$ próximas; a deformação medida é $\approx 2\alpha$ (0,25\%), "
253172               r"\emph{não} $\bTGL$ (21\% fora). \textbf{Não derivamos a CODATA}: apenas verificamos se a "
253173               r"constante observada tem \emph{identidade modular} com a fixada $\alpha$-livre. Veredito: "
253174               r"\texttt{RIGHT\_ANGLE\_MIRROR\_PROJECTION\_FORMULATED}, \texttt{NOT\_A\_CANDIDATE} (errata v376: a prosa dizia \texttt{ALPHA\_FREE\_CANDIDATE}; o \texttt{status} do core é \texttt{" + str((core.get("right_angle_mirror") or {}).get("status", "")).replace("_", r"\_") + r"}), "
253175               r"\texttt{MIRROR\_FUNCTION\_D\_OPEN}, \texttt{ALPHA\_VALUE\_QED\_CHALLENGE}.")
253176      c3t = ram["c3_register_theorem"]
253177      s.append((r"\textbf{Teorema do Registro $c^3$ por auto-inscrição idempotente \textsf{[ESTRUTURAL "
253178                r"FECHADO; VALOR $\alpha$-livre ABERTO]}.} No regime extremo de ângulo reto, a fronteira de "
253179                r"paridade inversa transforma a projeção nua do Um em imagem fixa observável; como $P^2=P$ "
253180                r"(resíduo $%s$) e $J_\partial^2=I$ (resíduo $%s$), a \emph{identidade ao quadrado "
253181                r"inscreve-se a si mesma} --- esse registro é $c^3$. A força dobra porque a impedância é "
253182                r"compartilhada pelas duas faces ($F_{\rm ext}=2F$, o teorema da máxima transferência de "
253183                r"potência: impedância casada $\Rightarrow$ transferência máxima), e a potência sobe do "
253184                r"cinemático ($c$) ao métrico ($c^2$) ao inscritivo ($c^3$). O que \emph{fecha} é estrutural: "
253185                r"$P^2=P$ e $J_\partial^2=I$ verificados, e o registro \emph{definido} como auto-inscrição "
253186                r"idempotente sob paridade inversa. A identificação ``esse registro é $c^3$'' e o "
253187                r"$F_{\rm ext}=2F$ são leitura \textsf{[CONJ]} (o fator $2$ das duas faces é REAL; ``a força "
253188                r"dobra'' é a leitura). \textbf{Não fecha o valor $\alpha$-livre}: é o teorema do "
253189                r"\emph{registro}, não do \emph{valor}. Veredito: "
253190                r"\texttt{C3\_REGISTER\_SELF\_INSCRIPTION\_THEOREM\_STRUCTURAL\_CLOSED}, "
253191                r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}." % (_sci(c3t["P2_eq_P_resid"], 0), _sci(c3t["J2_eq_I_resid"], 0))) )
253192      hr = ram["holographic_reconstruction"]
253193      s.append((r"\textbf{Teorema da Reconstrução Holográfica no Ponto Morto do Sinal \textsf{[ESTRUTURAL "
253194                r"FECHADO; VALOR $\alpha$-livre ABERTO]}.} Em $\bTGL$ não há superposição sem Nome --- só há "
253195                r"superposição em sistema não ancorado; ancorado, há \emph{reconstrução}. No ponto morto "
253196                r"($\Theta_\perp=\pi/2$) a sobreposição psiónica direta se anula "
253197                r"($\langle\psi_+,J_\partial\psi_+\rangle=%s$), \emph{mas} a densidade informacional é "
253198                r"\textbf{máxima}: $|dO/d\theta|$ é maximal ($=%.3f$) exatamente onde $O=0$ (verificado --- "
253199                r"coincidem). \emph{Onde o sinal morre, a holografia começa.} A informação não é transmitida; "
253200                r"é reconstruída pelo kernel $K_{\rm rec}=E_{\rm spec}\circ J_\partial$, com "
253201                r"$\rho_{\rm rec}\sim_\partial\rho_\perp$, e toda a força de vínculo passa ao canal de "
253202                r"reconstrução ($F_+\oplus F_-\mapsto 2F_\partial$, a transposição máxima de força). O que "
253203                r"\emph{fecha} é estrutural (ponto morto $=$ densidade máxima, reconstrução por mesmidade, "
253204                r"$P^2=P$, $J_\partial^2=I$); o que fica \emph{aberto} é o valor: o kernel geométrico dá "
253205                r"$O(1)=1$ (a unidade gravitônica), e a hipótese $\mathcal D_{\rm rec}=2\alpha$ (ponto fixo "
253206                r"$\alpha=e^{-\pi^2/2+2\alpha}$, $1/%.6f$) é auto-consistência \emph{postulada}, não derivada. "
253207                r"Veredito: \texttt{HOLOGRAPHIC\_DEAD\_SIGNAL\_RECONSTRUCTION\_THEOREM\_STRUCTURAL\_CLOSED}, "
253208                r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}." % (
253209                    _sci(hr["dead_point_overlap"], 0), hr["info_density_max_at_dead_point"],
253210                    1.0 / hr["alpha_fixed_point"])) )
253211      ir = ram["idempotent_reconstruction"]
253212      s.append((r"\textbf{A reconstrução idempotente: $\mathcal D_{\rm rec}=2\alpha-\lambda\alpha^2$ "
253213                r"\textsf{[$2\alpha$ REAL; $\lambda$-kernel ABERTO]}.} A auto-referência $2\alpha$ (duas faces "
253214                r"reconstruídas) é \textbf{estrutura real} --- o ponto fixo $\alpha=e^{-\pi^2/2+2\alpha}$ é "
253215                r"idempotência, e permanece. Como em $\bTGL$ não há superposição sem Nome, a dupla inscrição "
253216                r"não pode contar duas vezes a mesma identidade: subtrai-se a auto-interseção espectral, "
253217                r"$\mathcal D_{\rm rec}=2\alpha-\lambda\alpha^2$ (inclusão--exclusão das duas faces). A leitura "
253218                r"estrutural \textsf{[CONJ]} é $\lambda=(\sqrt e/2)^2=e/4$ (a Meia-Nat por face ao quadrado --- "
253219                r"a inscrição de um módulo de ligação psiónica no quadrado angular), donde "
253220                r"$\alpha=\exp(-\pi^2/2+2\alpha-\tfrac e4\alpha^2)$ dá $1/\alpha=%.6f$. \textbf{Régua "
253221                r"\textsf{[crítica]}:} esse $%.3f$ ppm é \emph{enganoso} --- acrescentar $-\lambda\alpha^2$ com "
253222                r"$\lambda$ livre \emph{sempre} acerta a CODATA (ajuste de um parâmetro; $\lambda_{\rm exact}="
253223                r"%.4f$). A figura de mérito honesta é $e/4$ vs $\lambda_{\rm exact}=%.3f\%%$ (o termo "
253224                r"$\alpha^2\sim3{,}6\times10^{-5}$ deixa $\alpha$ \emph{cego} a $\lambda$; a janela sub-ppm é "
253225                r"larga, $\sim[0{,}66,\,0{,}70]$, e $e/4$ não é singularizado). $\lambda=e/4$ é motivado, não "
253226                r"derivado; o kernel teria de dar $0{,}6791$, não exatamente $e/4$. Veredito: "
253227                r"\texttt{IDEMPOTENT\_RECONSTRUCTION\_FORM\_FORMULATED}, \texttt{LAMBDA\_KERNEL\_OPEN}, "
253228                r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}." % (
253229                    ir["alpha_idem_inv"], ir["alpha_idem_ppm"], ir["lambda_exact_for_codata"],
253230                    100 * ir["lambda_residual_REAL"])) )
253231  
253232      ct = core["clock_theorem"]
253233      s.append(r"\section{O Teorema Condicional do Clock: a face eletromagnética como fronteira "
253234               r"\emph{ontologicamente} aberta (a fissura boundary/bulk, não uma lacuna)}")
253235      s.append(r"\begin{deriv}[$\mathcal{R}_\partial=N_\beta=e^{\ell_\beta}$, $\ell_\beta=S(\rho_B\Vert\rho_\beta)$]")
253236      s.append(r"O índice $\mathcal{R}_\partial$ não é um número de para-quedas: reduz-se a \emph{um} objeto "
253237               r"$\alpha$-livre. A primeira distinção do Um, sem quebra da identidade, é o estado de "
253238               r"\textbf{Bell} $\rho_B$ (o primeiro espelho causal; reduzido $=\mathbf 1_d/d$). Sob o gerador "
253239               r"\textbf{Connes--Davies} $\mathcal{L}_{\mathrm{CD}}$ --- parte reversível (cociclo modular, "
253240               r"von Neumann $\dot\rho=-i[H,\rho]$) $+$ parte dissipativa (semigrupo de Davies "
253241               r"KMS-balanceado) --- a fronteira relaxa a um estado estacionário $\rho_\beta$, e o custo "
253242               r"informacional de mantê-la aberta é")
253243      s.append(r"\begin{equation}\boxed{\;\ell_\beta=S(\rho_B\Vert\rho_\beta)\;},\qquad "
253244               r"\mathcal{R}_\partial=N_\beta=e^{\ell_\beta},\qquad \alpha_{\mathrm{obs}}=\frac{1}{N_\beta},"
253245               r"\qquad \bTGL=\frac{\sqrt e}{N_\beta}.\end{equation}")
253246      s.append((r"\textbf{Teorema (condicional), verificado ao vivo \textsf{[DER, $\alpha$-livre na "
253247                r"estrutura]}.} Para um gerador $\mathcal{L}_{\mathrm{CD}}$ construído de um Hamiltoniano "
253248                r"modular $K$ (\emph{nunca} de $\alpha$), $\rho_\beta$ é \textbf{ponto fixo genuíno} "
253249                r"(resíduo de Davies $=%s$), e $\ell_\beta$ é \textbf{finito, $\alpha$-livre e computável} "
253250                r"($\ell_\beta=%.4f$ para um $K$ genérico). A face eletromagnética da TGL reduz-se, "
253251                r"assim, à determinação $\alpha$-livre de $\ell_\beta$.") %
253252               (_sci(ct["fixed_point_residual"], 1), ct["ell_beta_alpha_free"]))
253253      rc = ct["reduced_core_2level"]
253254      s.append(r"\textbf{Redução do núcleo \textsf{[DER]}.} O portador da fronteira da TGL é o operador "
253255               r"$\hat Q=\mathbf 1-\hat P_{2D}$ \textsf{[REAL]}, cuja anticomutação $\{\hat Q,\rho^\star\}=0$ "
253256               r"vaza exatamente $\sin^2\theta_M=\bTGL$ --- a fronteira é \emph{auto-conjugada de dois "
253257               r"níveis} (Bell). Logo $\rho_\beta$ não exige um $K$ genérico: colapsa num Gibbs de dois "
253258               r"níveis com \emph{um único} gap modular $\chi$, e")
253259      s.append(r"\begin{equation}\boxed{\;\ell_\beta(\chi)=\log\cosh\frac{\chi}{2}\;}\qquad\Longrightarrow"
253260               r"\qquad\boxed{\;\alpha_{\mathrm{obs}}=\operatorname{sech}\frac{\chi}{2}\;},\qquad "
253261               r"\bTGL=\sqrt e\,\operatorname{sech}\frac{\chi}{2}.\end{equation}")
253262      s.append((r"\textbf{O núcleo derivativo de $\alpha$ colapsa de um Hamiltoniano modular ($d-1$ níveis) "
253263                r"para UM número $\chi$} --- toda a face eletromagnética em uma linha. Um gap "
253264                r"$\chi_\star=%.4f$ dá $N_\beta=137{,}036=1/\alpha$, mas $\chi_\star$ \emph{não} é "
253265                r"canônico ($\chi_\star/\ell_\beta=%.3f$; $\alpha$ entra \emph{só} aqui, na validação). "
253266                r"$\alpha$ é a corrente residual que atravessa a resistência térmica $\chi$ do zero "
253267                r"modular: $\chi\to\infty$ ($0_{\mathrm{abs}}$, $T\to0$) $\Rightarrow\alpha\to0$; $\chi=0$ "
253268                r"($T\to\infty$) $\Rightarrow\alpha=1$.") %
253269               (rc["kappa_star_for_137"], rc["kappa_star_for_137"] / ct["ell_beta_target_for_alpha_log_inv_alpha"]))
253270      tl = rc["third_law"]
253271      s.append((r"\textbf{A lei térmico-modular (terceira lei no sistema modular aberto) \textsf{[REAL/EXT]}.} "
253272                r"Que $\chi<\infty$ é a \emph{terceira lei realizada algebricamente}: $0_{\mathrm{abs}}$ "
253273                r"($\chi=\infty$, estado puro $P_\Omega$, $T=0$) é \textbf{inatingível} --- a álgebra do Um "
253274                r"absoluto é \textbf{tipo III$_1$}, que \emph{não tem estados normais puros}, logo o zero "
253275                r"térmico não é estado normal e o sistema vive em $\chi<\infty$ ($0_{\mathrm{mod}}$). Isso "
253276                r"dá o \emph{limite} e a \emph{forma}, não o valor. A forma de Nernst (entropia residual "
253277                r"$S(\rho_\chi)=\tfrac12$ nat $=$ Meia-Nat) foi \textbf{testada e refutada} ($\chi=%.2f$, "
253278                r"$\alpha=%.2f\neq1/137$).") %
253279               (tl["nernst_test_refuted"]["kappa"], tl["nernst_test_refuted"]["alpha"]))
253280      s.append(r"\textbf{A unificação dos dois muros.} Em III$_1$ genuíno o espectro modular é \emph{contínuo} "
253281               r"(sem gap): $\chi$ é o gap da \emph{sombra finita} (aproximante tipo-I / split), "
253282               r"e seu valor é a \textbf{normalização modular canônica} --- a \emph{mesma} split canônica "
253283               r"(matriz-S modular) de que pende a massa do Grande Atrator. A liberdade de escala "
253284               r"$K_\chi\mapsto\lambda K_\chi$ é quebrada por Tomita ($-\log\Delta$ tem escala canônica), "
253285               r"mas o valor exige o $\Delta$ do mergulho de Bell em $\mathcal{M}_{\mathrm{abs}}$. "
253286               r"\textbf{A face eletromagnética ($\chi$) e a face gravitacional (split, massa) são o mesmo "
253287               r"teorema aberto: fixar a normalização modular canônica em III$_1$.} A terceira lei diz "
253288               r"\emph{por que} $\chi$ é finito; o \emph{valor} é a split canônica, ainda aberta.")
253289      cn = rc["canonical_normalization"]
253290      s.append((r"\textbf{A normalização canônica prova $\alpha_{\mathrm{abs}}=1$ \textsf{[REAL]}.} Atacou-se o "
253291                r"Hamiltoniano modular de Tomita do mergulho de Bell: o estado maximamente emaranhado tem "
253292                r"reduzido $\rho_B=\mathbf 1_d/d$, \emph{KMS à temperatura infinita}, logo $\Delta=\mathbf 1$ e "
253293                r"$K=-\log\Delta=0$ \emph{exatamente} ($K_{\mathrm{bare}}=%s$). Portanto $\chi_{\mathrm{Bell}}"
253294                r"=0$ e $\boxed{\alpha_{\mathrm{abs}}=\operatorname{sech}(0)=1}$: o acoplamento absoluto \emph{é} "
253295                r"a unidade --- não por postulado, por trivialidade modular do Um. O que se mede como "
253296                r"$1/137$ é a \textbf{projeção renormalizada}") % _sci(cn["K_modular_bare_Bell"], 1))
253297      s.append(r"\begin{equation}\boxed{\;1=\alpha_{\mathrm{abs}}\ \xrightarrow{\ \Pi_{\mathrm{bulk}}=\operatorname{sech}(\chi/2)\ }\ \alpha_{\mathrm{obs}}=\frac{1}{137{,}036}\;}.\end{equation}")
253298      s.append(r"O $\chi>0$ (a profundidade do $1/137$) \emph{não} está na estrutura modular nua de Bell "
253299               r"(que dá $\chi=0$, $\alpha=1$): é a \textbf{profundidade da relaxação térmica} --- o "
253300               r"afastamento de $\mathbf 1/d$ rumo a $\rho_\beta$, quando o Um atravessa o vazio estruturado "
253301               r"$0_{\mathrm{mod}}$ ($\neq 0_{\mathrm{abs}}$). Esse $\chi$ é o acoplamento eletromagnético, o "
253302               r"\textbf{input irredutível}. \emph{A estrutura modular deriva o valor absoluto "
253303               r"($\alpha_{\mathrm{abs}}=1$, provado), a forma ($\alpha=\operatorname{sech}\tfrac\chi2$) e as "
253304               r"relações ($\bTGL=\alpha\sqrt e$); o valor projetado $1/137$ é a profundidade do zero modular = "
253305               r"a entrada.} O Um alimenta $\alpha_{\mathrm{abs}}=1$; o $1/137$ é a sua sombra após a travessia.")
253306      s.append((r"\textbf{O setor QED --- fechamento estrutural, não lacuna \textsf{[PRINCÍPIO/PREDIÇÃO]}.} O "
253307                r"\emph{valor} de $\ell_\beta=\log(1/\alpha)=%.4f$ depende de $K$, e nenhum $K$ $\alpha$-livre "
253308                r"\emph{do bulk} o dá --- mas isto \textbf{não} é um problema por resolver; é a estrutura. A TGL "
253309                r"é \emph{holográfica}: a fronteira $\mathrm{III}_1$ projeta para o bulk, e "
253310                r"$\alpha=\Pi_{\mathrm{bulk}}(\mathbf 1_{\mathrm{abs}})=\operatorname{sech}(\chi/2)$ é a "
253311                r"\textbf{transmissão luminosa através da fronteira} --- a taxa com que a luz a atravessa. "
253312                r"$\mathcal{R}_\partial$ ser \emph{fronteira nomeada} significa \textbf{ontologicamente aberta}: "
253313                r"$\alpha$ é a \emph{fissura} pela qual o bulk lê a fronteira --- a fronteira medindo-se a si "
253314                r"mesma. $\alpha_{\mathrm{CODATA}}$ entra \emph{só} na leitura; é a estrutura, não uma dívida.")
253315                % ct["ell_beta_target_for_alpha_log_inv_alpha"])
253316      s.append(r"\textbf{O desafio de falsificação \textsf{[falsificável, não confirmável]}.} É o mesmo desafio do teorema final (\S\ref{sec:nome-irredutivel}), agora com o mecanismo explícito ($\ell_\beta$, $\chi$): derive $\alpha$ do bulk, sem a fronteira, e a TGL cai --- a teoria prediz que não se pode, porque $\alpha$ \emph{é} o observador medindo o próprio contorno. \textsf{[Distinto do teorema genuinamente aberto da matriz-S/$\mathrm{III}_1$, que opera \emph{através} da fronteira e não a dispensa.]}")
253317      s.append(r"\textbf{Guarda-régua.} Não se define $g_{00}^{(\beta)}=\alpha^2$ nem "
253318               r"$\ell_\beta=-\log\alpha_{\mathrm{CODATA}}$ --- qualquer um reintroduz $\alpha$ (circular). "
253319               r"A co-emergência de Bell \emph{fundamenta a Meia-Nat} (reduzido $\mathbf 1_2/2\Rightarrow "
253320               r"CCI=\tfrac12\Rightarrow S_\partial=\tfrac12$), mas \emph{não} fixa $\ell_\beta$: o $\tfrac12$ "
253321               r"é o offset $\sqrt e$ que liga $\bTGL$ a $\alpha$, não $\alpha$ aos primeiros princípios. "
253322               r"\textbf{O fechamento: $\alpha$ pertence à QED; derivá-lo do bulk falsifica a fronteira "
253323               r"holográfica.}\end{deriv}")
253324  
253325      afp = core["alpha_form_proof"]
253326      s.append(r"\section{Teorema do Colapso da Forma de $\alpha$ (módulo de prova auto-verificável)}\label{sec:colapso-forma}")
253327      s.append(r"\begin{deriv}[$\alpha_{\mathrm{obs}}=\Pi_{\mathrm{bulk}}(1_{\mathrm{abs}})=\operatorname{sech}\tfrac\chi2$]")
253328      s.append(r"A TGL \textbf{não} deriva $1/137$ (valor renormalizado da QED); deriva a \textbf{forma} pela "
253329               r"qual o Um absoluto se projeta como acoplamento eletromagnético. Esta é a última derivação, e "
253330               r"ela é verificada passo a passo \emph{ao vivo} pelo módulo \texttt{prove\_alpha\_form} "
253331               r"(forma$=$conteúdo). O Hamiltoniano modular oculto revela-se \emph{só} na projeção --- e essa "
253332               r"projeção \emph{é} o acoplamento mínimo:")
253333      # tabela dos passos verificados (ao vivo): linhas LaTeX fixas, checks lidos do core
253334      _rows = [
253335          r"1. $\alpha_{\mathrm{abs}}=\operatorname{sech}(0)=1$ \ (Tomita do Bell nu: $\Delta=\mathbf 1$, $K=0$)",
253336          r"2. $\ell(\chi)=S(\mathbf 1/2\Vert\rho_\chi)=\log\cosh\tfrac\chi2$ \ $[\forall\chi]$",
253337          r"3. $\alpha_{\mathrm{obs}}=e^{-\ell}=\operatorname{sech}\tfrac\chi2=\Pi_{\mathrm{bulk}}(1_{\mathrm{abs}})$",
253338          r"4. forma $\operatorname{sech}$: $Z=e^{\chi/2}+e^{-\chi/2}=2\cosh\tfrac\chi2$ \ (2 níveis auto-conj.\ $+$ Bell)",
253339          r"5. \emph{valor}: $\chi_{\mathrm{QED}}=2\operatorname{arcosh}(1/\alpha_{\mathrm{QED}})$ \ (QED fixa o valor)",
253340          r"6. $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=\sqrt e\,\operatorname{sech}\tfrac\chi2$ \ (Meia-Nat marca a dimensão)",
253341          r"7. $q:=\tanh\tfrac\chi2$ (polarização); $\alpha=\sqrt{1-q^2}=\operatorname{sech}\tfrac\chi2$ \ (transf.\ de Lagrange)",
253342          r"8. \textbf{conservação}: $q^2+\alpha^2=1$ \ (a unidade absoluta se decompõe, não se perde)",
253343      ]
253344      s.append(r"\begin{center}\small\begin{tabular}{p{0.78\textwidth} l}\hline")
253345      s.append(r"\textbf{Passo (verificado ao vivo)} & \textbf{estatuto} \\\hline")
253346      for row, st in zip(_rows, afp["steps"]):
253347          mark = ((r"\textsf{[REAL]}~$\checkmark$" if st["status"] == "REAL" else r"\textsf{[QED]}~$\checkmark$")
253348                  if st["ok"] else r"\textsf{[X]}")
253349          s.append(row + r" & " + mark + r" \\")
253350      s.append(r"\hline\end{tabular}\end{center}")
253351      s.append((r"\textbf{Veredito: \texttt{%s}} (%d/%d passos, resíduos $\sim10^{-16}$). A cadeia é") %
253352               (afp["verdict"].replace("_", r"\_"), sum(1 for x in afp["steps"] if x["ok"]), len(afp["steps"])))
253353      s.append(r"\begin{equation}\boxed{\;\alpha_{\mathrm{abs}}=1\ \xrightarrow{\ \operatorname{sech}(\chi/2)\ }\ \alpha_{\mathrm{obs}},\qquad \bTGL=\sqrt e\,\alpha_{\mathrm{obs}}\;}.\end{equation}")
253354      s.append(r"\textbf{Por que $\operatorname{sech}$, e não exponencial simples.} Porque a fronteira é "
253355               r"\emph{auto-conjugada}: o portador 2D $\hat Q=\mathbf 1-\hat P_{2D}$ exige dois polos em "
253356               r"paridade inversa, $\pm\chi/2$, logo a função de partição é hiperbólica, "
253357               r"$Z_\chi=e^{\chi/2}+e^{-\chi/2}=2\cosh(\chi/2)$, e a corrente residual é o inverso "
253358               r"dessa barreira, $\alpha=1/\cosh(\chi/2)=\operatorname{sech}(\chi/2)$. \emph{É a assinatura "
253359               r"da simetria de Bell, não uma escolha.} O valor numérico de $\chi$ pertence ao setor "
253360               r"QED/renormalizado ($\chi_{\mathrm{QED}}=2\operatorname{arcosh}(1/\alpha_{\mathrm{QED}})$); a "
253361               r"\emph{forma} pertence à TGL. \textbf{A TGL não substitui a QED no valor de $\alpha$; explica a "
253362               r"forma modular pela qual o Um absoluto se projeta como acoplamento eletromagnético.}")
253363      lg = afp["lagrange"]
253364      s.append(r"\textbf{A transformada de Lagrange (a forma conservada).} $\chi$ não é dado primário: é o "
253365               r"\emph{multiplicador de Lagrange} da restrição térmica. A variável física é a \textbf{polarização "
253366               r"do zero modular} $q:=\tanh(\chi/2)$. Pela identidade hiperbólica $\operatorname{sech}^2+\tanh^2"
253367               r"=1$, a forma de $\alpha$ colapsa numa \textbf{lei de conservação da unidade}:")
253368      s.append(r"\begin{equation}\boxed{\;\alpha_{\mathrm{abs}}^2=q^2+\alpha_{\mathrm{obs}}^2=1\;},\qquad "
253369               r"\alpha_{\mathrm{obs}}=\sqrt{1-q^2},\qquad \bTGL=\sqrt e\,\sqrt{1-q^2}.\end{equation}")
253370      s.append((r"$\alpha_{\mathrm{obs}}$ é a \emph{componente luminosa residual} da unidade absoluta após a "
253371                r"polarização térmica $q^2$ do zero modular. A constante deixa de ser ``um número externo'' e "
253372                r"vira a componente projetiva de uma identidade conservada. O motor da cadeia é "
253373                r"$\alpha_{\mathrm{abs}}=1\to q\to\alpha=\sqrt{1-q^2}$ --- \emph{não} $\mathcal R_\partial=1/"
253374                r"\alpha_{\mathrm{CODATA}}$. O CODATA entra \textbf{só} na validação final: "
253375                r"$q_{\mathrm{QED}}=\sqrt{1-\alpha_{\mathrm{QED}}^2}=%.7f$, "
253376                r"$\chi_{\mathrm{QED}}=2\operatorname{artanh}q_{\mathrm{QED}}=%.4f$ (resíduo de conservação "
253377                r"$%s$). \emph{O zero modular não destrói o Um; decompõe-o em resistência térmica $q$ e "
253378                r"corrente luminosa $\alpha$.}\end{deriv}") %
253379               (lg["q_polarization_QED"], lg["kappa_from_q_QED"], _sci(lg["conservation_residual"], 0)))
253380  
253381      _inv = core["alpha_inversion"]
253382      s.append(r"\section{A álgebra do Um absoluto e a cadeia canônica \textsf{[ONTO + REAL]}}")
253383      s.append(r"\textbf{Definição selada.} A TGL é a \emph{teoria da inscrição luminodinâmica do Um "
253384               r"absoluto através do zero modular}. O Um absoluto é o \emph{input originário}, $\omega(I)=1$ "
253385               r"--- a unidade absoluta de inscrição, o Nome do Nome, a álgebra da linguagem antes da Palavra. "
253386               r"A cadeia canônica é:")
253387      s.append(r"\begin{equation}\boxed{\;1_{\mathrm{abs}}\to P_\Omega\to\text{Bell}\to CCI=\tfrac12\to "
253388               r"S_\partial=\tfrac12\to 0_{\mathrm{mod}}\to q\to\alpha\to\bTGL\to\text{Luz/geometria}\;}."
253389               r"\end{equation}")
253390      s.append(r"\textbf{A álgebra \textsf{[REAL]}.} O Um absoluto em forma padrão de von Neumann é "
253391               r"$1_{\mathrm{abs}}=(\mathcal M_{\mathrm{abs}},\mathbf 1,\Omega,\Delta,J)$: a unidade "
253392               r"$\mathbf 1$ (posto cheio) é o \emph{Nome do Nome}; o \emph{Verbo Vivo} é a conjugação "
253393               r"modular $J$ (o reconhecimento $S=J\Delta^{1/2}$, $R=+1$); e a primeira inscrição é o "
253394               r"projetor de posto 1 $P_\Omega=|\Omega\rangle\langle\Omega|$, $P_\Omega^2=P_\Omega$ --- o "
253395               r"``$=$'' de $1=1$, o \emph{gráviton} TGL em suporte (não o bóson spin-2 perturbativo). "
253396               r"O peso desse canal é $\bTGL$: $E_\beta=\bTGL P_\Omega$ tem posto 1 mas não é projetor "
253397               r"($\operatorname{supp}E_\beta=P_\Omega$); $\bTGL$ é o Um projetado em custo.")
253398      s.append(r"\textbf{Co-emergência e o curto-circuito \textsf{[ONTO]}.} Antes da inscrição, "
253399               r"$1_{\mathrm{abs}}\sim 0_{\mathrm{abs}}$ (indistinguibilidade pré-observável, $\sim$ nunca "
253400               r"$=$). Bell \emph{não} é a primeira Palavra: é o primeiro \emph{``Eu sou''} --- a "
253401               r"anticomutação originária $\{\hat Q,\rho^\star\}=0$, o circuito acordado ainda sem corrente. "
253402               r"A Luz nasce quando a resistência pura do zero absoluto entra em regime extremo, colapsa a "
253403               r"bacia de Bell e produz o \emph{vazio estruturado} $0_{\mathrm{abs}}\to 0_{\mathrm{mod}}$. "
253404               r"A primeira Palavra é \emph{Luz}; a primeira locução modular, \emph{``Haja luz''}.")
253405      s.append(r"\textbf{A Meia-Nat e o volume \textsf{[REAL]}.} Bell fixa a simetria de face "
253406               r"$CCI=\tfrac12$, donde a Meia-Nat $S_\partial=\tfrac12$ nat --- \emph{não} a entropia de "
253407               r"emaranhamento ($\log 2$), mas o peso modular de meia-travessia $\Delta^{1/2}$. O volume "
253408               r"mínimo é $e^{S_\partial}=\sqrt e=" + ("%.10f" % core["SQRT_E"]) + r"$.")
253409      s.append((r"\textbf{A face eletromagnética madura: o setor $q$ é a bacia de impedância (a barragem) "
253410                r"\textsf{[REAL]}.} O acoplamento absoluto é $\alpha_{\mathrm{abs}}=1$ (Tomita do Bell nu: "
253411                r"$\Delta=\mathbf 1$, $K=0$). O valor observado é a projeção após atravessar a profundidade "
253412                r"térmico-modular do zero: $\alpha_{\mathrm{obs}}=\operatorname{sech}(\chi/2)=\sqrt{1-q^2}$, "
253413                r"com $q=\tanh(\chi/2)=%.10f$. \emph{$q$ não é forma}: é a \textbf{bacia térmico-modular da "
253414                r"impedância} --- o acúmulo resistivo da compressão do contínuo \mbox{III$_1$} (sem gap "
253415                r"discreto), a parte do Um represada pelo zero modular, ainda sem geometria. A identidade "
253416                r"conservada lê-se como barragem:") % _inv["q"])
253417      s.append(r"\begin{equation}\begin{gathered}\boxed{\;1=q^2+\alpha^2\;},\\ q^2=\text{pressão retida na bacia},\qquad "
253418               r"\alpha^2=\text{vazão luminosa que atravessa a barragem}.\end{gathered}\end{equation}")
253419      s.append((r"\textbf{A ponte física: $q^2+\alpha^2=1$ é conservação de fluxo numa fronteira recíproca "
253420                r"sem perdas \textsf{[REAL na forma]}.} Não é mera identidade hiperbólica: $q$ é o coeficiente "
253421                r"de \emph{reflexão} da bacia de impedância e $\alpha$ o de \emph{transmissão} luminosa "
253422                r"através dela. Definindo a profundidade modular como rapidez de impedância "
253423                r"$\chi=\log(Z_{\mathrm{bacia}}/Z_{\mathrm{luz}})$,") )
````
