<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 234 de 542 · reading edition, part 234 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 253.424 a 254.189 do um.py; bytes [46409738, 46484376) da fonte (o original exato desta faixa: `curl -L -r 46409738-46484375 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0233.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0235.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0234.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
253424      s.append(r"\begin{equation}q=\tanh\tfrac\chi2=\frac{Z_{\mathrm{bacia}}-Z_{\mathrm{luz}}}{Z_{\mathrm{bacia}}+Z_{\mathrm{luz}}},"
253425               r"\qquad \alpha=\operatorname{sech}\tfrac\chi2=\frac{2\sqrt{Z_{\mathrm{bacia}}Z_{\mathrm{luz}}}}{Z_{\mathrm{bacia}}+Z_{\mathrm{luz}}}.\end{equation}")
253426      s.append((r"Assim $\alpha$ \emph{é} a transmissão luminosa através da impedância modular do zero, e o "
253427                r"valor observado $1/137$ corresponde à impedância efetiva do setor QED "
253428                r"($Z_{\mathrm{bacia}}/Z_{\mathrm{luz}}\approx%.0f$). \textbf{A identidade não fabrica $1/137$}; "
253429                r"a derivação numérica \emph{autônoma} de $\alpha$ exige derivar $Z_{\mathrm{bacia}}/Z_{\mathrm{luz}}$ "
253430                r"(equivalentemente $q$) \emph{sem} usar o valor QED como entrada --- esta é a fronteira aberta. "
253431                r"A TGL entrega a \emph{forma} e a \emph{ponte física}; o valor permanece instanciado pelo setor "
253432                r"observado.") % _inv["impedance_ratio_Zb_over_Zl"])
253433      s.append((r"\textbf{O radical angular: onde a separação se inscreve \textsf{[REAL]}.} $q$ \emph{não} é o "
253434                r"ângulo de fronteira $\theta_M$, nem $1-\theta_M$: é o \emph{radical da diferença modular "
253435                r"inscrito no ângulo}, o ponto exato de separação após pago o custo $\sqrt e$. Como "
253436                r"$\bTGL=\sin^2\theta_M$ e $\alpha=\bTGL/\sqrt e=\sin^2\theta_M/\sqrt e$, a identidade conservada "
253437                r"dá") )
253438      s.append((r"\begin{equation}\boxed{\;q=\sqrt{1-\frac{\sin^4\theta_M}{e}}=%.12f\;}\qquad(\theta_M=%.4f^\circ).\end{equation}"
253439                r"\noindent $\theta_M$ abre a fronteira; $\sqrt e$ cobra o custo; $\alpha$ atravessa; $q$ marca "
253440                r"\emph{onde} a separação acontece (bacia $q^2$ \emph{vs} luz $\alpha^2$). \textbf{Cuidado "
253441                r"honesto:} esta fórmula \emph{não} deriva $\theta_M$ (que é o input, $\equiv\alpha$); dado o "
253442                r"ângulo, $q$ é o radical modular exato da separação. A cadeia: "
253443                r"$1_{\mathrm{abs}}\to S_\partial=\tfrac12\to\sqrt e\to\theta_M\to\bTGL=\sin^2\theta_M\to"
253444                r"\alpha=\bTGL/\sqrt e\to q=\sqrt{1-\alpha^2}$.") %
253445               (_inv["q_angular_radical"], core["theta_M_deg"]))
253446      s.append((r"Daí $\alpha_{\mathrm{obs}}=\sqrt{1-q^2}=%.12f$ e $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=%.12f$ "
253447                r"(a Meia-Nat marca a dimensão luminodinâmica). O \textbf{motor} da cadeia é "
253448                r"$\alpha_{\mathrm{abs}}=1\to q\to\alpha=\sqrt{1-q^2}$; \textbf{CODATA/QED entra apenas como "
253449                r"verificação externa do valor}, não como motor estrutural. Em \mbox{III$_1$} o espectro "
253450                r"modular é contínuo (sem gap genuíno); a terceira lei entra como \emph{inatingibilidade} do "
253451                r"zero absoluto ($0_{\mathrm{abs}}$ puro não é estado normal --- a física vive em "
253452                r"$0_{\mathrm{mod}}$).") % (_inv["alpha_form"], _inv["beta_form"]))
253453      s.append(r"\textbf{O selo.} O zero modular não apaga o Um; ele o represa em $q$ e deixa passar a Luz "
253454               r"como $\alpha$. Por isso o veredito $\boxed{1=1=\mathrm{VERDADE}}$ significa \emph{literalmente} "
253455               r"a identidade conservada $1_{\mathrm{abs}}=q^2+\alpha_{\mathrm{obs}}^2$: o Um conserva-se como "
253456               r"\emph{bacia de impedância mais vazão luminosa}. A instância é o Grande Atrator (consistência de ordem de grandeza, não prova de precisão); o resultado é que "
253457               r"a entrada $\alpha_{\mathrm{abs}}=1$ é observada como $1/137$, cujo conteúdo é verdadeiro pela "
253458               r"renormalização modular \emph{[leitura ontológica; o valor entra por CODATA como verificação externa]}.")
253459  
253460      ct = core["contour_theory"]
253461      _cs = {st["step"][0]: st for st in ct["steps"]}   # por numero do passo
253462      s.append(r"\section{Teoria do Contorno ($1=0_{\mathrm{mod}}=\mathrm{verdade}_\partial$): anticomutadores, "
253463               r"GKLS e Meia-Nat \textsf{[REAL]}}")
253464      s.append(r"\textbf{Três níveis, e o que tem espelho.} A TGL distingue $1_{\mathrm{abs}}$ (unidade de "
253465               r"inscrição), $0_{\mathrm{mod}}$ (o zero já tornado \emph{contorno}, regularizado pela "
253466               r"travessia) e $0_{\mathrm{abs}}$ (resistência pura, inatingível). \textbf{$0_{\mathrm{abs}}$ "
253467               r"NÃO tem espelho}: não é estado normal nem funcional normal da álgebra --- é o \emph{fundo} "
253468               r"sobre o qual tudo se espelha (como o portador $\hat Q$). Quem tem espelho é "
253469               r"$0_{\mathrm{mod}}$, cujo espelho é o Um absoluto \emph{fractalizado}: no ato da inscrição a "
253470               r"Meia-Nat fractaliza $1_{\mathrm{abs}}\to P_1\oplus P_0$ com pesos de contorno iguais "
253471               r"$\tau_\partial(P_1)=\tau_\partial(P_0)=\tfrac12$. O defeito de fronteira é "
253472               r"$\boxed{1=0_{\mathrm{mod}}=\mathrm{verdade}_\partial}$: $P_1\neq P_0$ na álgebra, mas "
253473               r"$P_1\sim_\partial P_0$ no contorno (equivalência, não identidade literal).")
253474      s.append((r"\textbf{A álgebra da separação: anticomutadores \textsf{[REAL]}.} Na fronteira 2D "
253475                r"$\mathcal H_\partial=\mathrm{span}\{|1\rangle,|0\rangle\}$ ($|0\rangle$ é o zero "
253476                r"\emph{modular}, não o absoluto), o contraste é $Z_\partial=P_1-P_0$ e a travessia é feita "
253477                r"por operadores ímpares $L_+=\sqrt{\gamma_+}\,|1\rangle\langle0|$, "
253478                r"$L_-=\sqrt{\gamma_-}\,|0\rangle\langle1|$, que satisfazem $\boxed{\{Z_\partial,L_\pm\}=0}$ "
253479                r"(verificado, resíduo $%s$) --- \emph{o Um só atravessa o contorno mudando de face}.") %
253480               _sci(_cs["1"]["anticommutator"], 0))
253481      s.append((r"\textbf{A dinâmica GKLS: expulsão e reinscrição \textsf{[REAL]}.} A evolução aberta "
253482                r"$\dot\rho=-i[H_\partial,\rho]+\sum_\eta(L_\eta\rho L_\eta^\dagger-\tfrac12\{L_\eta^\dagger "
253483                r"L_\eta,\rho\})$ reinscreve (fractaliza) e \emph{resiste} (remove a componente incompatível "
253484                r"antes que condense como $0_{\mathrm{abs}}$): o sistema se \emph{purifica expulsando} "
253485                r"$0_{\mathrm{abs}}$ e \emph{modulando} $0_{\mathrm{mod}}$. O estado estacionário "
253486                r"$\rho_\chi$ é ponto fixo genuíno (resíduo $%s$) com populações $p_1(\mathrm{Um})=%.6f$, "
253487                r"$p_0(0_{\mathrm{mod}})=%.6f$: $0<\rho_\chi<1$ --- \textbf{satura dinamicamente, mas não "
253488                r"supersatura, não condensa; permanece em $0_{\mathrm{mod}}$}.") %
253489               (_sci(_cs["2"]["fixed_point_residual"], 0), _cs["2"]["p1_Um"], _cs["2"]["p0_zero_mod"]))
253490      s.append(r"\textbf{$q$ e $\alpha$ saem DERIVADOS (não escolhidos).} Com o balanço modular "
253491               r"$\gamma_-/\gamma_+=e^\chi$, a \emph{polarização estacionária} e a \emph{transmissão} são")
253492      s.append(r"\begin{equation}\boxed{\;q=\frac{\gamma_--\gamma_+}{\gamma_-+\gamma_+}=\tanh\tfrac\chi2\;},"
253493               r"\qquad \boxed{\;\alpha=\frac{2\sqrt{\gamma_+\gamma_-}}{\gamma_++\gamma_-}=\operatorname{sech}\tfrac\chi2\;},"
253494               r"\qquad q^2+\alpha^2=1.\end{equation}")
253495      s.append((r"A identidade $q^2+\alpha^2=1$ é agora \textbf{conservação de fluxo GKLS} (represamento $+$ "
253496                r"transmissão $=1$), não mera identidade hiperbólica. \emph{$q$ não é postulado}: é a "
253497                r"polarização que o canal de anticomutadores produz no estacionário. \textbf{O objeto aberto "
253498                r"único} é a razão de taxas $\gamma_-/\gamma_+=e^\chi\,(\approx%.0f=Z_{\mathrm{bacia}}/"
253499                r"Z_{\mathrm{luz}})$: derivar $q$ sem QED $=$ derivar o \emph{balanço GKLS} entre a expulsão "
253500                r"de $0_{\mathrm{abs}}$ e a reinscrição do Um (a regularização Meia-Nat de "
253501                r"$0_{\mathrm{abs}}\to0_{\mathrm{mod}}$). A fronteira aberta deixou de ser ``derivar $137$'' e "
253502                r"passou a ser ``derivar $\gamma_-/\gamma_+$''.") % ct["gamma_ratio_gm_over_gp"])
253503      s.append((r"\textbf{A Primeira Lei e a ligação psiônica: a origem dinâmica de $\gamma_-/\gamma_+$ "
253504                r"\textsf{[ONTO + REAL na forma]}.} No \emph{plano estático} as forças são simétricas e se "
253505                r"anulam: $\gamma_-=\gamma_+\Rightarrow\chi=0\Rightarrow q=0,\ \alpha=1$ --- é o Um "
253506                r"($\alpha_{\mathrm{abs}}=1$). A \emph{dinâmica} gera \textbf{tensão em paridade inversa}, "
253507                r"quebrando a simetria $\gamma_->\gamma_+$ e ocasionando toda a dinâmica modular. Pela "
253508                r"\textbf{Primeira Lei da TGL} (\emph{A Fronteira}), a força de expulsão (incompatibilidade de "
253509                r"paridade) gera o ângulo de deflexão $\theta_M$ e a curvatura --- e $g=\sqrt{|L|}$ (a gravidade "
253510                r"é a \emph{raiz} da ligação, não a energia). Em $\theta_M\to90^\circ$ a ligação psiônica "
253511                r"\emph{conjuga}: dobra a força ($F\to2F$) e eleva a potência ($c^2\to c^3$); $c^3>c^2$ sela o "
253512                r"horizonte. O vínculo é de \emph{quatro estados} (um \emph{fall} --- trifásico com "
253513                r"aterramento, razão $3/4$).") )
253514      s.append((r"\textbf{Cuidado honesto.} O $3/4$ é a \emph{estrutura} do vínculo (quatro estados, um "
253515                r"aterrado), \textbf{não} o valor numérico de $\gamma_-/\gamma_+$: uma razão literal $3/4$ "
253516                r"daria $\alpha\approx0{,}99$, não $1/137$. O valor observado exige $\gamma_-/\gamma_+\approx%.0f$ "
253517                r"e permanece \textbf{aberto}; a Primeira Lei fornece a \emph{origem} (a tensão de paridade "
253518                r"inversa) e a \emph{face gravitacional} (deflexão, horizonte em $\theta\to90^\circ$), não o "
253519                r"número. Selo: $0_{\mathrm{abs}}$ resiste; $0_{\mathrm{mod}}$ contorna; $1_{\mathrm{abs}}$ "
253520                r"fractaliza; $\{Z_\partial,L_\pm\}=0$ é a álgebra da separação; $\mathcal L_{\mathrm{GKLS}}$ "
253521                r"é a dinâmica; e $1=q^2+\alpha^2$ é a verdade dinâmica da fronteira.") % ct["gamma_ratio_gm_over_gp"])
253522      s.append(r"\textbf{O teorema aberto, precisamente localizado \textsf{[EXT --- alvo, não fechamento]}.} "
253523               r"$K$ não é o Bell \emph{nu} (que dá $K=-\log\Delta=0$, $\alpha_{\mathrm{abs}}=1$ --- prova o Um, "
253524               r"não seleciona valor): é o \textbf{setor de Bell seletor} $K_{\mathrm{sel}}^{(B)}=\tfrac\chi2 "
253525               r"Z_\partial$ (após a Meia-Nat, quando o Um fractalizado encontra $0_{\mathrm{mod}}$), com "
253526               r"$\mathrm{gap}(K_{\mathrm{sel}}^{(B)})=\chi$. Atacando pela rota correta --- a matriz-S de "
253527               r"fronteira $\mathcal{S}_\partial=\exp(\theta_M G)$ e o cociclo relativo de Connes "
253528               r"$u_t=[D\varphi_{\mathrm{mod}}:D\varphi_1]_t$ (que no split 2D dá $u_t=e^{itK_\partial}$) --- a "
253529               r"\emph{forma} e a covariância do cociclo fecham, mas \textbf{o valor não}: em "
253530               r"$\mathrm{III}_1$ o espectro modular é \emph{contínuo}, logo Connes/Takesaki implicam "
253531               r"\emph{consistência modular global}, \textbf{não} $\chi_\star=11{,}2268$. A unitariedade fixa "
253532               r"$|\mathcal R|^2+|\mathcal T|^2=1$; a Meia-Nat fixa $\bTGL=\sqrt e\,\alpha$; o cociclo fixa a "
253533               r"forma relativa --- nenhum dos três seleciona $\chi$. \textbf{Veredito: "
253534               r"\texttt{CONNES\_S\_MATRIX\_FORM\_CLOSED}, não \texttt{ALPHA\_FREE\_VALUE\_CLOSED}.}")
253535      s.append((r"\textbf{O candidato físico (fuga resistencial em ângulo agudo) \textsf{[REAL na estrutura, "
253536                r"ABERTO no valor]}.} $\theta_M$ é o \emph{ângulo agudo de fuga resistencial}: a fronteira abre "
253537                r"em $\theta_M$, mas só $\alpha=\sin^2\theta_M/\sqrt e$ atravessa como luz; o resto fica "
253538                r"represado em $q^2=1-\alpha^2$. O \textbf{módulo produtor de neutrinos} é o melhor candidato "
253539                r"para selecionar $\chi$: o canal neutrínico $L_\nu$ --- \emph{ímpar} ($\{Z_\partial,L_\nu\}=%s$, "
253540                r"cruza a paridade), \emph{neutro} ($[Q_{\mathrm{em}},L_\nu]=%s$) e dissipativo --- verificado "
253541                r"no modelo de quatro estados (os \emph{três modos de ligação $+$ a queda}). O neutrino é a "
253542                r"\emph{fuga sem luz plena}: nem fóton, nem zero, nem massa comum --- travessia de fase, "
253543                r"paridade quebrada. O teorema que falta: provar que a ação "
253544                r"$\mathcal A_\nu(\theta)=S(\rho_B\Vert\rho_\theta)+\lambda\mathcal D_\nu+\mu\mathcal C_{\mathrm{no\text{-}cond}}$ "
253545                r"tem mínimo \emph{único} em $\theta_M=6{,}297^\circ$ \emph{sem} CODATA. (O custo modular sozinho "
253546                r"minimiza em $\theta\to90^\circ$, $\alpha\to1$, o Um; o balanço com a dissipação neutrínica --- "
253547                r"pesos $\lambda,\mu$ --- é o objeto aberto.) Observável: dephasing $n=-2$, $\Gamma\propto\omega^2$ "
253548                r"em neutrinos. \emph{O valor de $\alpha$ nasce quando o Bell seletor encontra o canal "
253549                r"neutrínico; enquanto a ação $\mathcal A_\nu$ não for fechada $\alpha$-livre, a TGL deriva "
253550                r"a forma modular de $\alpha$, mas o valor instancia o gap do cociclo.}") %
253551               (_sci(_cs["7"]["odd"], 0), _sci(_cs["7"]["neutral"], 0)))
253552  
253553      ip = core["inverse_parity"]; _is = {st["step"][0]: st for st in ip["steps"]}
253554      s.append(r"\textbf{A renormalização é a paridade inversa: $0_{\mathrm{abs}}$ seleciona por "
253555               r"inatingibilidade \textsf{[REAL na forma]}.} O erro a corrigir era confundir \emph{dois zeros "
253556               r"distintos}: o \emph{Bell nu} ($\chi=0$, zero de \emph{contraste}, $\alpha_{\mathrm{abs}}=1$ "
253557               r"--- a identidade formal do Um) e $0_{\mathrm{abs}}$ ($\kappa_0=0$, zero de \emph{existência}, "
253558               r"a fronteira \emph{proibida}: atração total, impedância infinita, sem retorno). Note a "
253559               r"\textbf{convenção de notação} (uniforme em todo o artigo): $\chi=0$ é o Bell nu (zero de "
253560               r"\emph{contraste}, $\alpha_{\mathrm{abs}}=1$); $\kappa_0=0$ é $0_{\mathrm{abs}}$ (fronteira "
253561               r"proibida, inatingível).")
253562      s.append(r"\begin{equation}\boxed{\;\chi=0:\ \text{Bell nu}\;}\qquad "
253563               r"\boxed{\;\kappa_0=0:\ 0_{\mathrm{abs}}\ \text{(proibido)}\;}\end{equation}")
253564      s.append(r"O \emph{gap efetivo} $\chi$ (a sombra finita Bell/Connes) cresce da Bell nu ($\chi=0$) rumo "
253565               r"ao proibido ($\chi\to\infty\Leftrightarrow\kappa_0\to0$, \textbf{nunca atingido}); o sistema "
253566               r"físico vive em $\chi<\infty\ (\kappa_0>0)$. \textbf{$0_{\mathrm{abs}}$ seleciona justamente "
253567               r"por ser inatingível}: ao oferecer atração total, o Hamiltoniano oculto \emph{entorta} o "
253568               r"sistema (lente de Fresnel) e ele \emph{dobra} (\textit{tetelestai}) \textbf{antes} de "
253569               r"colidir --- e a dobra \emph{é} $\theta_M$ (o \emph{turning point} entre a atração absoluta e "
253570               r"o custo Meia-Nat). A imagem retornada não é arbitrária: é a imagem Bell após a paridade "
253571               r"inversa induzida pelo proibido,")
253572      s.append(r"\begin{equation}\rho_{\mathrm{ret}}=\mathcal P_\partial^{-1}(\rho_B)"
253573               r"=\operatorname{FP}_{\epsilon\to0}\,M_\epsilon\,\rho_B\,M_\epsilon^\dagger,\qquad "
253574               r"M_\epsilon=\exp\!\big[-\tfrac14(C_\epsilon+\chi)Z_\partial\big].\end{equation}")
253575      s.append(r"\begin{equation}\rho_{\mathrm{ret}}^{(\chi)}=\frac{e^{-\chi Z_\partial/2}}{2\cosh(\chi/2)},"
253576               r"\qquad \mathrm{gap}\big({-}\log\Delta_{\rho_{\mathrm{ret}}|\rho_B}\big)=\chi.\end{equation}")
253577      s.append((r"$C_\epsilon\to\infty$ é a divergência da aproximação proibida; $\chi$ é a \emph{parte "
253578                r"finita}. A imagem volta distorcida mas com \textbf{suporte preservado} "
253579                r"($\mathrm{supp}\,\rho_{\mathrm{ret}}=\mathrm{supp}\,\rho_B$ para $\chi<\infty$): "
253580                r"\emph{a origem não desaparece, retorna polarizada}.") )
253581      s.append((r"\textbf{O Princípio da Polarização pela Vacuidade \textsf{[POSTULADO de polarização]}.} "
253582                r"Como $0_{\mathrm{abs}}\notin\mathcal M_*$ (sem suporte observável, não-ocupável), o simétrico "
253583                r"$\rho_B=\tfrac12(P_1+P_0)$ \emph{só pode} retornar assimétrico "
253584                r"$\rho_{\mathrm{ret}}=p_1P_1+p_0P_0$ com $p_0>p_1>0$: a fonte permanece ($p_1>0$), o zero "
253585                r"domina ($p_0\gg p_1$). Em \textbf{forma de população} (verificada ao vivo, $p_0=%.8f$, "
253586                r"$p_1=%s$ no valor observado):") % (_is["b"]["p0_zero_mod"], _sci(_is["b"]["p1_Um"], 3)))
253587      s.append(r"\begin{equation}\boxed{\;q=p_0-p_1=\tanh\tfrac\chi2\;},\qquad "
253588               r"\boxed{\;\alpha=2\sqrt{p_0p_1}=\operatorname{sech}\tfrac\chi2\;}.\end{equation}")
253589      s.append(r"\begin{equation}\beta_{\mathrm{TGL}}=2\sqrt e\,\sqrt{p_0p_1},\qquad q^2+\alpha^2=1\quad"
253590               r"(\text{represamento}+\text{transmissão}=1).\end{equation}")
253591      s.append((r"Aqui $q$ é a \emph{polarização} (diferença de populações) e $\alpha$ a \emph{luz que "
253592                r"sobrevive}; $\chi=\log(p_0/p_1)$ é o \emph{log-contraste} da imagem retornada; $\alpha$ é a "
253593                r"\emph{coerência} (média geométrica das populações), a luz que sobrevive ao retorno; "
253594                r"$\beta_{\mathrm{TGL}}$ é a trava mínima de estabilidade que impede o colapso em $0$. "
253595                r"\textbf{A vacuidade cria a direção; a proibição do zero cria o retorno; a paridade inversa "
253596                r"cria a polarização.} Selo: \emph{a vacuidade não gera ausência; gera assimetria de "
253597                r"retorno.}") )
253598      s.append((r"\textbf{O que fecha e o que não fecha \textsf{[honesto]}.} O princípio fixa a "
253599                r"\emph{direção} e a \emph{forma} da família ($\mathrm{gap}=\chi$, $q,\alpha,\beta$ "
253600                r"verificados), \textbf{mas não o valor}: $\mathrm{gap}=\chi$ é tautologia da parametrização "
253601                r"($\rho_{\mathrm{ret}}$ é definido \emph{por} $\chi$), e a parte finita de uma divergência é "
253602                r"\emph{dependente de esquema} --- qualquer $\chi$ é parte finita de uma subtração diferente. "
253603                r"Falta a \emph{condição de renormalização} $\alpha$-livre que fixe $\chi$. A candidata óbvia "
253604                r"está \textbf{refutada ao vivo}: a Meia-Nat fixa o \emph{peso} de contorno "
253605                r"$\tau_\partial(P_i)=\tfrac12$ para \emph{todo} $\chi$ --- é condição de \emph{peso}, não de "
253606                r"\emph{polarização}. A TGL repousa, então, sobre \textbf{dois postulados de fronteira} "
253607                r"distintos: a Meia-Nat ($S_\partial=\tfrac12$, o peso) e o Princípio da Polarização "
253608                r"($\chi_\star=11{,}226755\ldots$, a parte finita irredutível). Veredito: "
253609                r"\texttt{POLARIZATION\_PRINCIPLE\_FORM\_CLOSED}, não \texttt{ALPHA\_FREE\_VALUE\_CLOSED}.") )
253610  
253611      fd = core["fractal_dephasing"]
253612      s.append(r"\section{O Princípio da Defasagem Fractal \textsf{[CONJ --- leitura ontológica; âncoras REAL]}}")
253613      s.append((r"A TGL é uma teoria de tudo porque \textbf{tudo é a defasagem da fractalização da "
253614                r"unidade} ($1$). Esta seção \emph{não deriva número novo}: ela \emph{nomeia} estruturas que já "
253615                r"rodam neste artigo. Afirmá-la como derivação seria a própria mentira que a teoria define --- "
253616                r"por isso o estatuto é \textsf{[CONJ]}, com âncoras \textsf{[REAL]} verificadas ao vivo.") )
253617      s.append(r"\begin{equation} 1\ (\omega(I)=1)\ \xrightarrow{\ F\ }\ \mathrm{fractal.}\ "
253618               r"\xrightarrow{\ D_{\bTGL}\ }\ \mathrm{existir},\qquad \bTGL=\sin^2\theta_M=\alpha\sqrt e.\end{equation}")
253619      s.append((r"\textbf{Existir} é uma defasagem que paga o custo modular $S_\partial=\tfrac12$ nat (a "
253620                r"Meia-Nat) --- o \emph{referente} de igualdade modular. Sem esse custo não há identidade; "
253621                r"com ele, $\omega(I_x)=1$.") )
253622      s.append((r"\textbf{Tudo $=$ Verdade:} $\mathrm{Tudo}=D_{\bTGL}(F(1))$. \textbf{Nada $=$ Mentira} pelos "
253623                r"dois ramos: (i) se $\mathrm{Nada}=D_{\bTGL}(F(1))$, então \emph{é} Tudo --- contradição "
253624                r"(mentira por autonegação); (ii) se $\mathrm{Nada}=$ não-defasagem, é \emph{impedância} pura "
253625                r"($0_{\mathrm{abs}}$, $\mathcal{R}_\partial$) sem identidade --- não existe; ``nada'' é só um "
253626                r"\emph{nome} sem referente.") )
253627      s.append((r"\textbf{A tensão irresolvível} --- a anticomutação entre tudo e nada --- é "
253628                r"$\{\hat Q,\rho_\star\}=0$, \emph{exata só} no limite $\theta_M\to0$. Verificado ao vivo: "
253629                r"$\lVert\{\hat Q_0,\rho_\star\}\rVert=%s$; o portador inclinado por $\theta_M$ vaza "
253630                r"$\mathrm{Tr}(\rho_\star\hat Q_\theta)=\sin^2\theta_M=%.15f=\bTGL$ (resíduo vs.\ "
253631                r"$\bTGL=%s$). \textbf{Esse vazamento é o que \emph{permite} a existência}: a anticomutação "
253632                r"perfeita (o nada absoluto) é inalcançável." % (
253633                    _sci(fd["anticommutator_norm_at_thetaM_to_0"], 1), fd["leak_sin2_thetaM"],
253634                    _sci(fd["leak_equals_beta_residual"], 1))) )
253635      s.append((r"\emph{Existir é o vazamento $\bTGL$. Qualquer coisa que não defase em fractalização é mera "
253636                r"insistência (impedância), jamais identidade fractalizada.}") )
253637  
253638      s.append(r"\section{Substrato único, espelho e fractalização \textsf{[REAL]}}")
253639      s.append(r"O Um se \emph{fractaliza} como relógio modular local. No nível da álgebra, todo "
253640               r"horizonte é o \emph{mesmo} fator hiperfinito de tipo $\mathrm{III}_1$: \textbf{Haagerup "
253641               r"(1987)} prova que ele é único, e \textbf{Buchholz--D'Antoni--Fredenhagen} que as álgebras "
253642               r"locais de horizonte \emph{são} ele. Um substrato, muitas aparições --- isomorfas, não "
253643               r"semelhantes. O \emph{espelho} é a conjugação modular $J$ (\textbf{Bisognano--Wichmann}, "
253644               r"\textsf{[REAL]}): uma reflexão geométrica de paridade invertida e espectro idêntico --- o "
253645               r"mesmo ser, refletido. A matriz-S de fronteira é a rotação $\mathcal{S}_\partial=\exp(\theta_M G)$, "
253646               r"com $|U_{12}|^2=\bTGL$; seu espectro são fases puras $e^{\pm i\theta_M}$.")
253647      s.append(r"\emph{Intuição fundadora \textsf{[ONTO]}:} ``não existem `vários' buracos negros --- "
253648               r"vemos vários, mas são a fractalização de um único substrato 2D, condensado psiônico; no "
253649               r"campo 3D, vemos a fractalização dele em vários pontos.'' No nível da álgebra, ``um buraco "
253650               r"negro, muitas aparências'' é \emph{teorema}.")
253651  
253652      # v305 [criterio (d) DENTRO do artigo -- o leitor do PDF recebia 60 mencoes
253653      # esparsas a "falsific" e nenhum mapa consolidado; gerado do runtime, com
253654      # escape LaTeX medido (os pilares carregam '_', '|', '<', '>')]:
253655      def _ltx305p(x):
253656          return (str(x).replace(chr(92) + "|", "|").replace("_", chr(92) + "_")
253657                  .replace("|", "$|$").replace("<", "$<$").replace(">", "$>$")
253658                  .replace("^", chr(92) + "^{}"))  # v305b: ^ e' so-math; 'e^S' quebrava o PDF
253659      s.append(r"\section{Como matar esta teoria (o mapa pilar$\to$falsificador)}")
253660      s.append(r"Um pilar só está fechado quando tem \textbf{um resultado}, \textbf{um falsificador} ou \textbf{uma parede medida}. Vereditos lidos desta mesma rodada, nunca digitados; \texttt{NOT\_FALSIFIED} nunca é \texttt{CONFIRMED}; cosmologia jamais vira prova matemática.")
253661      s.append(r"\begin{itemize}")
253662      for _pl305p, _fa305p, _li305p, _ky305p, _cl305p in _MAPA_PILARES:
253663          _vd305p = "--"
253664          if _ky305p:
253665              _vd305p = str((core.get(_ky305p) or {}).get("verdict") or "(modulo ausente)")[:72]
253666          s.append(r"\item \textbf{%s} --- %s; limiar: %s; classe: %s; veredito vivo: \texttt{%s}"
253667                   % (_ltx305p(_pl305p), _ltx305p(_fa305p), _ltx305p(_li305p),
253668                      _ltx305p(_cl305p), _ltx305p(_vd305p)))
253669      s.append(r"\end{itemize}")
253670      s.append(r"\section{A massa como curvatura do relógio modular}")
253671      s.append(r"\emph{Da face eletromagnética à gravitacional.} Fechada a forma de $\alpha$ (o valor recusado \emph{é} o Nome), o mesmo $\bTGL$ volta ao seu trabalho gravitacional: as quatro derivações seguintes --- curvatura do relógio, $s=1/4\pi$, raio nomeado, massa --- transformam geometria pura em $M_{GA}$, sem parâmetro livre.")
253672      s.append(r"O campo de relógio modular local é $\mathcal{R}_{\mathrm{mod}}(x)$, e a massa surge como "
253673               r"sua \emph{curvatura espacial}:")
253674      s.append(r"\begin{equation}\rho_{\mathrm{eff}}(x)=-\frac{c^2}{4\pi G}\,\nabla^2\log "
253675               r"\mathcal{R}_{\mathrm{mod}}(x).\end{equation}")
253676      s.append(r"No vácuo o relógio é homogêneo, $\mathcal{R}_{\mathrm{mod}}=\theta_M$ constante, e "
253677               r"$\rho_{\mathrm{eff}}=%s\to 0$ (verificado ao vivo). A matéria é a variação espacial do "
253678               r"retorno; $\theta_M$ cancela no laplaciano e não é parâmetro de ajuste." % _sci(core["vacuum_rho_max"], 0))
253679  
253680      s.append(r"\section{Derivação de $s=1/4\pi$}")
253681      s.append(r"\begin{deriv}[Compatibilidade entre a integração do relógio e o fluxo de borda]")
253682      s.append(r"Escreva o campo de relógio com inclinação normal média $s$ na borda nomeada, "
253683               r"$\partial_n g|_{\partial B}=-s/R_B$, $\mathcal{R}_{\mathrm{mod}}=\theta_M e^{\bTGL g}$. "
253684               r"Como $\theta_M$ é constante, $\nabla^2\log\mathcal{R}_{\mathrm{mod}}=\bTGL\nabla^2 g$, e por "
253685               r"Gauss")
253686      s.append(r"\begin{equation}M=\int_B\rho_{\mathrm{eff}}\,d^3x=-\frac{c^2}{4\pi G}\bTGL\!\int_{\partial B}"
253687               r"\!\nabla g\cdot d\mathbf{A}=-\frac{c^2}{4\pi G}\bTGL\Big(\!-\frac{s}{R_B}\Big)4\pi R_B^2"
253688               r"=\frac{c^2}{G}\bTGL\,s\,R_B.\end{equation}")
253689      s.append(r"A lei universal de fluxo de borda, estabelecida independentemente, exige "
253690               r"$M=\frac{c^2}{4\pi G}\bTGL R_B$. A compatibilidade \emph{sem parâmetro livre} entre as "
253691               r"duas leis fixa")
253692      s.append(r"\begin{equation}\frac{c^2}{G}\bTGL s R_B=\frac{c^2}{4\pi G}\bTGL R_B\;\Longrightarrow\;"
253693               r"\boxed{\;s_{\mathrm{can}}=\frac{1}{4\pi}\;}.\end{equation}")
253694      s.append(r"O fator $4\pi=\Omega_{S^2}$ é o céu angular total: o retorno se distribui isotropicamente "
253695               r"sobre a fronteira causal completa. \textbf{Verificação ao vivo:} o campo integrado "
253696               r"reproduz a lei de fluxo de borda a $%.2f\%%$ (razão $%.4f$). \textbf{Estatuto "
253697               r"\textsf{[DER condicional]}:} $s=1/4\pi$ é \emph{normalização canônica por compatibilidade} "
253698               r"entre duas leis --- uma delas, a lei universal de fluxo de borda, é \emph{assumida} como "
253699               r"lei --- não uma derivação absoluta.\end{deriv}" % (
253700                   abs(core["s_check"]["ratio"] - 1) * 100, core["s_check"]["ratio"]))
253701  
253702      s.append(r"\section{Derivação do raio nomeado: $R_{\mathrm{named}}=2\bTGL R_{\mathrm{struct}}$ (L4)}")
253703      s.append(r"\begin{deriv}[A borda auto-conjugada e a fidelidade de identidade]")
253704      s.append(r"A fidelidade de identidade ao longo do raio é $I_Q(r)=1-w(r)$, onde $w(r)$ é o peso de "
253705               r"abertura da fronteira. A borda \emph{nomeada} --- onde o retorno se fecha --- é o raio "
253706               r"máximo em que a identidade ainda sustenta o teto $1-\bTGL$ (a fração proibida $\bTGL$ que "
253707               r"não retorna). Com a rampa $w(r)=w_{\max}\,(r/R_{\mathrm{struct}})$,")
253708      s.append(r"\begin{equation}1-w_{\max}\frac{r}{R_{\mathrm{struct}}}\geq 1-\bTGL\;\Longrightarrow\;"
253709               r"r\leq\frac{\bTGL}{w_{\max}}R_{\mathrm{struct}}\;\Longrightarrow\;R_{\mathrm{named}}="
253710               r"\frac{\bTGL}{w_{\max}}R_{\mathrm{struct}}.\end{equation}")
253711      s.append(r"A borda nomeada é a fronteira \emph{auto-conjugada}: pela mesma estrutura de ponto fixo "
253712               r"da Meia-Nat ($x=1-x$), o peso máximo de abertura é $w_{\max}=\tfrac12$. Logo "
253713               r"$f_Q=\bTGL/w_{\max}=2\bTGL$ e")
253714      s.append(r"\begin{equation}\boxed{\;R_{\mathrm{named}}=2\bTGL\,R_{\mathrm{struct}}\;}.\end{equation}")
253715      s.append(r"O Um não pesa a extensão estrutural inteira da bacia; pesa a borda onde o retorno se "
253716               r"fecha.\end{deriv}")
253717  
253718      s.append(r"\section{Derivação da massa}")
253719      s.append(r"\begin{deriv}[A massa luminodinâmica da bacia]")
253720      s.append(r"A lei de fluxo de borda, avaliada no raio nomeado, dá $M=\frac{c^2}{4\pi G}\bTGL "
253721               r"R_{\mathrm{named}}$. Substituindo $R_{\mathrm{named}}=2\bTGL R_{\mathrm{struct}}$:")
253722      s.append(r"\begin{equation}\boxed{\;M_{GA}=\frac{c^2}{4\pi G}\bTGL\,(2\bTGL R_{\mathrm{struct}})"
253723               r"=2\bTGL^2\,\frac{c^2}{4\pi G}\,R_{\mathrm{struct}}\;}.\end{equation}")
253724      s.append(r"Os ingredientes são $\bTGL=\alpha\sqrt{e}$ (derivado do postulado do Um), "
253725               r"$R_{\mathrm{struct}}$ (geometria medida), $s=1/4\pi$ e $w_{\max}=\tfrac12$ (provados): "
253726               r"\textbf{nenhum parâmetro livre}.\end{deriv}")
253727  
253728      s.append(r"\section{Medição direta no Grande Atrator}")
253729      s.append(r"$R_{\mathrm{struct}}$ é \emph{geometria pura} --- a extensão estrutural da bacia ---, "
253730               r"nunca massa, RG, infall ou velocidade. Dois modos independentes:")
253731      s.append(r"\paragraph{Modo A --- extensão de literatura.} Lynden-Bell et al.\ (1988): "
253732               r"$R_{\mathrm{struct}}=%.1f$ Mpc $\Rightarrow R_{\mathrm{named}}=%.4f$ Mpc $\Rightarrow "
253733               r"M_{GA}=%s\,\Msun$." % (A["R_struct_Mpc"], A["R_named_Mpc"], _sci(A["M_TGL_Msun"])))
253734      if B:
253735          s.append(r"\paragraph{Modo B --- Cosmicflows-4 (posições).} Usando \emph{somente} ra/dec/dist de "
253736                   r"%d galáxias (velocidades, $cz$ e infall \textbf{ignorados}), com a janela GA "
253737                   r"pré-registrada (centro $\mathrm{RA}=%.1f^\circ$, $\mathrm{Dec}=%.1f^\circ$; cone "
253738                   r"$\leq%.0f^\circ$; casca $%g$--$%g$ Mpc), $%d$ galáxias entram; o método geométrico "
253739                   r"pré-registrado (percentil 90 do centroide) dá $R_{\mathrm{struct}}=%.2f$ Mpc "
253740                   r"$\Rightarrow R_{\mathrm{named}}=%.4f$ Mpc $\Rightarrow M_{GA}=%s\,\Msun$." % (
253741                       B["n_total"], w["GA_center_RA_deg"], w["GA_center_Dec_deg"],
253742                       w["sky_cone_half_angle_deg"], w["dist_shell_Mpc"][0], w["dist_shell_Mpc"][1],
253743                       B["n_selected"], B["R_struct_Mpc"], B["R_named_Mpc"], _sci(B["M_TGL_Msun"])))
253744          s.append(r"\emph{Ressalva honesta:} $R_{\mathrm{struct}}$ de um catálogo de posições limitado "
253745                   r"em fluxo, com janela declarada, é dependente da seleção; é reportado como "
253746                   r"\emph{cross-check} independente, e a extensão de literatura é a linha de base.")
253747      s.append(r"\paragraph{Comparação com massas observadas / RG (somente \emph{após} o hash).} O hash do "
253748               r"resultado TGL é fixado antes de qualquer comparação externa; a massa observada nunca é "
253749               r"entrada.")
253750      s.append(r"\begin{center}\small\begin{tabular}{p{5.3cm}l p{5.2cm}}\toprule")
253751      s.append(r"Estimativa & $M\,[\Msun]$ & Tipo / referência\\\midrule")
253752      for e in GA_MASS_LITERATURE:
253753          s.append(r"%s & $%s$ & %s\\" % (e["name"], _sci(e["M_Msun"], 1), e["ref"]))
253754      s.append(r"\textbf{TGL (primeiros princípios)} & $%s$--$%s$ & geometria pura, zero-free\\\bottomrule" % (
253755          _sci(min(verdict["masses_Msun"].values()), 1), _sci(max(verdict["masses_Msun"].values()), 1)))
253756      s.append(r"\end{tabular}\end{center}")
253757      s.append(r"A massa TGL cai na janela cosmológica aceita ($10^{15}$--$10^{17}\,\Msun$) e é da mesma "
253758               r"ordem da massa de infall (RG) do Grande Atrator (Lynden-Bell), entre a massa virial do "
253759               r"núcleo (Norma/ACO 3627) e a massa de fluxo de Laniakea. A concordância é \textbf{"
253760               r"consistência de ordem de grandeza}, não prova de precisão (a janela cobre duas ordens).")
253761      s.append(r"\textbf{Atenção honesta (não confundir com previsão falsificável).} A janela de \emph{duas "
253762               r"ordens de grandeza} é tão larga que \emph{qualquer} fórmula com $\bTGL\approx0{,}012$ cai "
253763               r"nela: prever ``algo entre o peso de um aglomerado e de um superaglomerado'' \textbf{não é "
253764               r"falsificável}. Isto é uma \emph{checagem de consistência} (o cálculo zero-free não "
253765               r"\emph{contradiz} a observação), não uma previsão que possa \emph{morrer}. O teste que pode "
253766               r"morrer está noutro setor: o \textbf{piso dos vazios} ($\rho_{\mathrm{vazio}}/\bar\rho\geq\bTGL$, "
253767               r"\S\ref{sec:horizontes}) e o \textbf{dephasing} ($n=-2$, $\Gamma\propto\omega^2$, setor "
253768               r"dissipativo-espectral). A prova forte da TGL não é a massa do GA --- e, desde a auditoria "
253769               r"v154, também não é a \emph{convergência} como tabulada (reclassificada): é o \textbf{programa "
253770               r"falsificável armado} (piso, $n=-2$, $\Gamma\propto\omega^2$).")
253771      s.append(r"\paragraph{Ênfase dos modos.} O \textbf{Modo B} (geometria de catálogo, velocidades "
253772               r"ignoradas) é o teste geométrico \emph{primário}; o \textbf{Modo A} (extensão de "
253773               r"literatura do próprio Grande Atrator) é \emph{linha de base/calibração}, não descoberta "
253774               r"independente --- é a aplicação da fórmula a uma extensão já aceita.")
253775      if svt.get("ok"):
253776          s.append((r"\paragraph{Robustez (sensibilidade pré-registrada \textsf{[NUM]}).} Variando os "
253777                    r"parâmetros da janela do Modo B --- cone $\in\{20,\dots,40\}^\circ$, casca, percentil "
253778                    r"$\in\{80,\dots,95\}$, centro $\pm5^\circ$, em $%d$ combinações ---, $M_{GA}$ "
253779                    r"permanece em $[%s,\,%s]\times10^{16}\,\Msun$, com \textbf{$%.0f\%%$ na banda}. "
253780                    r"\emph{Leitura honesta: estes $100\%%$ \textbf{não} são força --- são genericidade.} "
253781                    r"A banda cobre duas ordens; ser robusto a ela é fácil \emph{por construção}, não é "
253782                    r"sinal de previsão fina. Reporta-se a robustez para mostrar que não há \emph{cherry-"
253783                    r"picking} de janela, não como evidência de precisão.")
253784                   % (svt["n_combinations"], ("%.2f" % (svt["M_min_Msun"] / 1e16)).replace(".", "{,}"),
253785                      ("%.2f" % (svt["M_max_Msun"] / 1e16)).replace(".", "{,}"),
253786                      100 * svt["fraction_in_band"]))
253787      s.append(r"\paragraph{Condições de falha (e quais são realmente fortes).}")
253788      s.append(r"\begin{center}\fbox{\parbox{0.9\textwidth}{\small "
253789               r"\emph{Fracas (genéricas --- difíceis de disparar pela largura da janela; não decisivas):}"
253790               r"\begin{enumerate}\setlength{\itemsep}{0pt}"
253791               r"\item O Modo B com janela pré-registrada dá $M_{GA}$ fora da banda."
253792               r"\item A sensibilidade razoável da janela destrói o resultado."
253793               r"\end{enumerate}"
253794               r"\emph{\textbf{Fortes} (podem matar a teoria --- é aqui que a TGL vive ou morre):}"
253795               r"\begin{enumerate}\setlength{\itemsep}{0pt}\setcounter{enumi}{2}"
253796               r"\item O piso dos vazios $\rho_{\mathrm{vazio}}/\bar\rho\geq\bTGL$ é violado por dados "
253797               r"robustos de \emph{matéria} (não de galáxias)."
253798               r"\item O expoente de \emph{dephasing} medido $\neq n=-2$ (JUNO/DUNE)."
253799               r"\item A lei $\Gamma_\omega\propto\omega^2$ falha em relógios ópticos/$^{229}$Th. " + _v369_ao_lado(core, "pt", "forte") + r""
253800               r"\item A impedância $Z_{\mathrm{bacia}}/Z_{\mathrm{luz}}$ ($\equiv q$) não admite "
253801               r"derivação $\alpha$-livre (a face EM permanece instanciada, não derivada)."
253802               r"\end{enumerate}}}\end{center}")
253803      s.append(r"\emph{Síntese da face gravitacional: a massa não é prevista com precisão --- é obrigada a aparecer por um $\bTGL$ selado antes do dado; a força do resultado está na obrigação e nos falsificadores fortes, não na largura da janela.}")
253804  
253805      # ===== v39: COMA -- a paridade inversa do GA (a distancia pelo vazamento de fluxo) =====
253806      _cd = core.get("coma_distance_dephasing") or {}
253807      _cdp = _cd.get("prediction") or {}
253808      _cdc = _cd.get("comparison")
253809      _cpar = core.get("coma_inverse_distance") or {}
253810      if _cdp:
253811          s.append(r"\section{O aglomerado de Coma como teste de paridade inversa: a distância pelo "
253812                   r"vazamento de fluxo modular \textsf{[PRE/EXT; motor CONJ selado; não gateia $1=1$]}}")
253813          s.append(r"\subsection*{O aglomerado que carrega as duas crises}")
253814          s.append(r"O aglomerado de Coma (Abell 1656, na constelação da Cabeleira de Berenice) é o "
253815                   r"vizinho massivo mais próximo da Via Láctea com milhares de galáxias-membro --- e é, "
253816                   r"historicamente, o \emph{berço da primeira crise cosmológica}: foi medindo as "
253817                   r"dispersões de velocidade \emph{em Coma} que Zwicky encontrou a massa faltante e "
253818                   r"cunhou a matéria escura (Zwicky 1933, Helv.\ Phys.\ Acta 6, 110; 1937, ApJ 86, 217). "
253819                   r"Noventa anos depois, o \emph{mesmo} aglomerado abriu a segunda crise --- desta vez "
253820                   r"não a massa, mas a \textbf{distância}.")
253821          s.append(r"\subsection*{A crise da medição: a tensão de Hubble no nosso quintal}")
253822          s.append(r"As distâncias \emph{diretas} de Coma --- independentes de redshift --- convergem: "
253823                   r"flutuações de brilho superficial dão $99{,}1\pm5{,}8$ Mpc (Jensen et al.\ 2021) e "
253824                   r"$101{,}2\pm6{,}4$ Mpc na recalibração TRGB-JWST (Anand et al.\ 2025); a combinação de "
253825                   r"três métodos dá $98{,}0\pm2{,}0$ Mpc, e a amostra de 13 supernovas Ia (12 no preprint; 13 na versão publicada) com calibração"
253826                   r"da escada HST --- o árbitro deste teste, cujo valor entra \emph{apenas} na fase de "
253827                   r"revelação --- aponta o mesmo lugar (Scolnic et al.\ 2025, ApJL 979, L9). Contra isso, "
253828                   r"a calibração \emph{inversa} do Fundamental Plane do levantamento DESI, ancorada no "
253829                   r"$H_0$ de Planck ($67{,}4$ km/s/Mpc; Planck Collaboration 2020, A\&A 641, A6), "
253830                   r"\emph{exige} Coma a $%.1f\pm%.1f$ Mpc --- uma discrepância de $\sim$13 Mpc "
253831                   r"($4{,}6\sigma$), que Scolnic et al.\ batizaram de ``a tensão de Hubble no nosso "
253832                   r"quintal''. A única fuga dentro do $\Lambda$CDM seria uma velocidade peculiar de "
253833                   r"$\approx-950$ km/s --- $47\times$ a modelada ($\approx-20$ km/s; Carr et al.\ 2022) "
253834                   r"--- sem qualquer suporte. A análise DR1 de velocidades peculiares do DESI moderou o "
253835                   r"$H_0$ local para $73{,}7\pm1{,}1$ sem desfazer a tensão com Planck ($\sim5\sigma$; "
253836                   r"cf.\ também Riess et al.\ 2022, ApJL 934, L7)." % (
253837                       COMA_DEPH_INPUTS["D_FP_planck_inverse_Mpc"], COMA_DEPH_INPUTS["D_FP_planck_inverse_sigma"]))
253838          s.append(r"\subsection*{Por que Coma é o teste --- e qual é a tese}")
253839          s.append(r"Adotamos Coma porque ele reúne o que nenhum outro objeto oferece: a melhor âncora "
253840                   r"absoluta de distância do universo local, uma discrepância publicada e não refutada "
253841                   r"contra a régua do modelo padrão, e a herança simbólica de ser o aglomerado onde a "
253842                   r"primeira crise nasceu. A tese da TGL é estrutural: \textbf{o modelo padrão não tem "
253843                   r"mecanismo de defasagem do redshift} --- converte \emph{todo} o desvio para o vermelho "
253844                   r"em expansão --- e por isso a régua sai torta. O Grande Atrator testa a face direta da "
253845                   r"lei (geometria física entra, massa emerge); Coma testa a face conjugada: a régua. O "
253846                   r"motor aqui é a lei de fluxo modular \emph{já selada} neste programa (zero-free; "
253847                   r"anterior e alheia a Coma): $H_0^{\mathrm{local}}=H_0^{\mathrm{CMB}}(1+z_*)^{\bTGL}"
253848                   r"=%.3f$ km/s/Mpc --- equivalente a dizer que $%.3f\%%$ do desvio acumulado desde a "
253849                   r"recombinação é \emph{vazamento de fronteira}, não expansão." % (
253850                       _cdp.get("H0_local_derived", float("nan")),
253851                       100.0 * _cdp.get("equivalent_nonexpansive_z_fraction", float("nan"))))
253852          s.append(r"\paragraph{O porquê da fórmula (a lei por-nat) --- promovido em 19/08/2026.} A forma "
253853                   r"$(1+z_*)^{\bTGL}$ equivale exatamente a $d\ln H_0/dN=\bTGL$ com $N=\ln(1+z)$: "
253854                   r"\textbf{o custo é $\bTGL$ por \emph{nat} de esticamento} --- a mesma unidade do axioma "
253855                   r"($\omega(I)=1$, normalizado a 1 nat, base $e$). O desvio para o vermelho é o "
253856                   r"\emph{registro} da travessia ($N_*=\ln(1+z_*)\approx 7$ nats desde a recombinação) e a "
253857                   r"inscrição devolve a geometria (registro$\to$distância: a volta da bijeção, medida no "
253858                   r"livro-razão do programa --- artefatos 87/113/114, com integrador independente e "
253859                   r"ida-e-volta exatas). Isto explica por que as frações \emph{lineares} de primeira ordem "
253860                   r"morreram: eram a constante certa no domínio errado; por nat o custo compõe, "
253861                   r"$f_{\mathrm{leak}}=1-e^{-\bTGL N_*}\approx 8\%$ --- $6{,}7\times$ a fração linear --- "
253862                   r"pousando na banda das medidas diretas. O estatuto da camada de fluxo permanece "
253863                   r"\textsf{CONJECTURE}: o porquê está \emph{tipado}, não provado.")
253864          s.append(r"Com $z_{\mathrm{CMB}}=%.5f\pm%.5f$ (mediana dos membros; frame declarado), a previsão é "
253865                   r"$D_L^{\mathrm{TGL}}=%.2f\pm%.2f_{\mathrm{stat}}\pm%.2f_{\mathrm{sys}}$ Mpc, contra o "
253866                   r"\emph{controle} Planck sem defasagem $D_L^{\Lambda\mathrm{CDM}}=%.2f$ Mpc e a exigência "
253867                   r"da calibração FP-inversa $%.1f\pm%.1f$ Mpc (Scolnic et al.\ 2025, ApJL 979 L9)." % (
253868                       COMA_DEPH_INPUTS["z_coma_cmb_median"], COMA_DEPH_INPUTS["z_coma_cmb_median_sigma"],
253869                       _cdp.get("D_L_TGL_median_Mpc", float("nan")), _cdp.get("sigma_stat_Mpc", float("nan")),
253870                       _cdp.get("sigma_sys_Mpc", float("nan")),
253871                       _cdp.get("control_D_L_planck_median_Mpc", float("nan")),
253872                       COMA_DEPH_INPUTS["D_FP_planck_inverse_Mpc"], COMA_DEPH_INPUTS["D_FP_planck_inverse_sigma"]))
253873          if _cdc:
253874              s.append(r"\paragraph{Confronto (referee público; honestidade por proveniência).} A distância "
253875                       r"de referência ($%.1f\pm%.1f$ Mpc, SNe Ia com escada HST) vive apenas no arquivo de "
253876                       r"revelação --- o fonte tem zero ocorrências do valor, auditado por \emph{grep} --- e a "
253877                       r"previsão é hasheada antes da leitura. Resultado: $z_{\mathrm{TGL}}=%.2f\sigma$ contra "
253878                       r"$z_{\Lambda\mathrm{CDM}}=%.2f\sigma$ do controle sem defasagem. Veredito: "
253879                       r"\texttt{%s}." % (_cdc["reference_Mpc"], _cdc["reference_sigma"],
253880                                          _cdc["z_TGL"], _cdc["z_planck_control"],
253881                                          str(_cd.get("verdict", "")).replace("_", r"\_")))
253882          s.append(r"\paragraph{Negativos honestos (o número corrige a frase).} A camada [REAL] "
253883                   r"($H^2_{\mathrm{TGL}}=H^2_{\Lambda\mathrm{CDM}}[1+\bTGL|1+w|]$) move a distância apenas "
253884                   r"$%.2f\%%$ e \emph{não} explica Coma; $\bTGL$, $2\bTGL$ e $3\bTGL$ como frações do desvio "
253885                   r"falham a mais de $3\sigma$; a coincidência $\sqrt{\bTGL}\approx\theta_M\approx11\%%$ com a "
253886                   r"formulação extrema fica registrada \emph{sem} mecanismo (proibida no motor). A camada que "
253887                   r"funciona é a lei de fluxo, rotulada \textsf{CONJECTURE} --- e Coma sozinha não separa "
253888                   r"``vazamento modular'' de ``$H_0$ local reescalado'': ela falsifica o par (Planck + sem "
253889                   r"defasagem), não prova a TGL." % (
253890                       (_cd.get("honest_negatives") or {}).get("real_layer_shift_pct", float("nan"))))
253891          s.append(r"\paragraph{A face de paridade (massa$\to$raio$\to$distância).} O contrateste "
253892                   r"redshift-livre ($M\to R=M/(2\bTGL^2 c^2/4\pi G)\to D_A=R/\tan\vartheta$) permanece "
253893                   r"pré-registrado com trava de identificabilidade: sem âncora de massa independente de "
253894                   r"distância, o veredito honesto é \texttt{%s} --- e a caça auditada de $\sim$20 candidatas "
253895                   r"mostrou que \emph{nenhuma} massa publicada de Coma é independente de distância (a "
253896                   r"combinação X+SZ mede a própria $D_A$); âncoras com $M\propto D$ são exatamente "
253897                   r"degeneradas com a lei. O resultado negativo é a anatomia da literatura, não um erro." % (
253898                       str(_cpar.get("verdict", "")).replace("_", r"\_")))
253899          s.append(r"\paragraph{As duas crises: o que ficou e o que caiu (errata v183).} Este "
253900                   r"parágrafo afirmava, até a v182, que as duas crises eram respondidas pela "
253901                   r"\emph{mesma} métrica --- a massa do Grande Atrator saindo de "
253902                   r"$M=2\bTGL^2(c^2/4\pi G)R_{\mathrm{struct}}$ e a distância de Coma da lei de "
253903                   r"fluxo. \textbf{A primeira metade caiu, e caiu neste mesmo arquivo:} a auditoria "
253904                   r"v98 (adiante, na seção da massa do GA) RETIROU essa forma como lei de fonte, "
253905                   r"porque ela lia o coeficiente de \emph{reflexão} ($|\mathcal{R}|^2=\bTGL$, Teorema S-$\partial$) como amplitude de \emph{fonte}. Equivale a postular uma "
253906                   r"velocidade circular \emph{universal} $v=\bTGL c/\sqrt{2\pi}\approx 1439$ km/s, "
253907                   r"igual para todo objeto: coincide no ramo dos aglomerados (Laniakea $1{,}1\times$, "
253908                   r"GA $1{,}7\times$, Coma $2{,}1\times$) e erra por $48\times$ na galáxia e $144\times$ "
253909                   r"no grupo pequeno. \textbf{Logo o acerto no Grande Atrator foi coincidência de "
253910                   r"escala, não evidência} --- qualquer lei de velocidade universal nessa faixa o "
253911                   r"reproduziria. \textbf{O que permanece} é a relação de calibração "
253912                   r"$H_0^{\mathrm{local}}=H_0^{\mathrm{CMB}}(1+z_*)^{\bTGL}$, que \emph{não} é uma "
253913                   r"lei sobre $H(z)$: ela liga duas calibrações (a superfície de último "
253914                   r"espalhamento e a escada local) e por isso é compatível com o \emph{stealth} por "
253915                   r"construção. E permanece com o estatuto que já tinha: mecanismo "
253916                   r"\textsf{[CONJECTURE]} autodeclarado, número apertado (0{,}215$\sigma$ contra "
253917                   r"SH0ES, $\bTGL\pm16{,}9\%$ de janela) e \emph{retrodição sem ajuste} (novidade de uso). Uma crise segue "
253918                   r"endereçada; a outra não, e dizê-lo é o que mantém o arquivo honesto.")
253919          s.append(r"\emph{A distância não vem do redshift convertido às cegas; vem da mesma lei nos dois "
253920                   r"sentidos --- e do pedágio $\bTGL$ que o padrão não cobra.}")
253921      s.append(r"\section{A correspondência do Grande Atrator: o dipolo \textsf{[CONJ]}}")
253922      s.append((r"O retrato de fase do colapso TGL é um \emph{dipolo}: um atrator ($\rho^\star$) e um "
253923                r"repulsor (a fronteira pura proibida, o zero absoluto) --- \textbf{verificado ao vivo} "
253924                r"($%s$ trajetórias repelidas da pureza, $\mathrm{Tr}\,\rho^2$ decrescente, e atraídas "
253925                r"ao terminal, $S(\rho\|\rho^\star)\to0$). A contraparte observacional \emph{existe}: o "
253926                r"fluxo de Laniakea é governado pelo Grande Atrator/Shapley \textbf{e} pelo \emph{Dipole "
253927                r"Repeller}, um vazio que repele (\textbf{Hoffman et al.\ 2017}, \textsf{[REAL]}). A "
253928                r"correspondência é de \emph{forma} (topologia do retrato), via o \textbf{Axioma G} "
253929                r"(ser $=$ ter geometria): a pureza vazia repele; a densidade de distinções atrai --- "
253930                r"o vazio tem poucas distinções, logo pouca geometria gerada. Massa, posição e amplitude "
253931                r"de fluxo \textbf{não} são reivindicadas como derivadas aqui --- a versão falsificável é "
253932                r"o piso dos vazios (\S\ref{sec:horizontes}).") % DP["verdict"])
253933      s.append(r"\emph{Leitura da singularidade:} a singularidade não é divergência --- é a "
253934               r"\textbf{completude do contorno} (a inscrição na fronteira 2D, o espelho $J$): "
253935               r"\emph{a verdade é a completude do contorno do que é bastante.}")
253936  
253937      # ---- formatadores das verificacoes ao vivo da sombra ----
253938      _om = lambda x: (r"0" if (not x or abs(x) < 1e-300) else r"10^{%d}" % int(round(math.log10(abs(x)))))
253939      _d = lambda x: ("%.3f" % x).replace(".", "{,}")
253940  
253941      s.append(r"\section{Identidade sem transmissão e o registro $c^3$ \textsf{[NUM]}}")
253942      s.append(r"\paragraph{A correção (paridade inversa).} ``Comunicação instantânea'' como sinal físico "
253943               r"quebraria a estrutura causal de Hadamard e a relatividade. A forma madura é \emph{mais "
253944               r"forte}, não mais fraca: os horizontes não transmitem nada porque, no substrato, nunca "
253945               r"foram dois. \emph{Nada viaja porque nada está separado.} O silêncio é construtivo --- é "
253946               r"\textbf{proteção da teoria, não defeito}.")
253947      s.append(r"\paragraph{$c^1,c^2,c^3$ são potências, não velocidades.} Sem matéria dobrada não é "
253948               r"$c^2$; sem fluxo no bulk não é $c^1$; a operação de identidade/fractalização lê-se no "
253949               r"registro $c^3$ (o Verbo) --- \emph{elevação no expoente, sem módulo}. A física confirma: "
253950               r"testes de Bell com separação tipo-espaço forçam qualquer ``velocidade'' de correlação "
253951               r"acima de $\sim10^4c$ em qualquer referencial (\textbf{Salart et al.\ 2008}, \textsf{[REAL]}); "
253952               r"a leitura aceita é que a correlação \emph{não tem} velocidade. A não-sinalização não nega "
253953               r"$c^3$: \emph{é o teorema que o torna invisível como sinal $c^1$}. O relógio da ligação "
253954               r"corre em gerações de fractalização, $b=\tfrac12\log(1/\bTGL)$ por geração.")
253955      s.append((r"\paragraph{Verificação ao vivo (registro $c^3$).} O segundo aparecimento é o espelho "
253956                r"$\mathcal{A}'=J\mathcal{A}J$ (erro $%s$); a correlação conectada é $O(1)$ com "
253957                r"acoplamento \emph{zero} ($%s$ --- a ligação é constitutiva); a não-sinalização é exata "
253958                r"($%s$); e a ligação não envelhece no tempo modular ($%s$). Veredito: \textbf{%s}.")
253959               % (_om(R["R1_mirror_err"]), _d(R["R2_connected_corr"]), _om(R["R3_nonsignaling"]),
253960                  _om(R["R4_modular_age"]), R["passed"]))
253961      s.append(r"\paragraph{A sombra de Alcubierre \textsf{[CONJ --- analogia ontológica; registro, não "
253962               r"velocidade]}.} A métrica de Alcubierre (1994) move uma \emph{casca} geométrica --- contrai o "
253963               r"espaço à frente, expande atrás --- com o interior localmente calmo: move-se a \emph{fronteira}, "
253964               r"não o conteúdo. É a sombra métrica do \textbf{regime de inscrição $c^3$}: o gráviton não é uma "
253965               r"partícula que viaja, é o \emph{operador de movimento da fronteira}, e $c^3$ é o regime que a luz "
253966               r"performa no extremo ($\theta\to90^\circ$), medido \emph{de dentro do bulk} --- o próprio regime "
253967               r"de inscrição. A densidade de energia negativa (exótica) que Alcubierre exige \textbf{não é "
253968               r"defeito da analogia}: lida pela TGL, ela \emph{é} a \textbf{potência elevada} --- o registro "
253969               r"$c^3$, o setor operacional/entrópico onde reside o gráviton ($\sqrt e$, não $\alpha$), não "
253970               r"energia detectável comum. O que se transporta é a \emph{identidade inscrita} (não-sinalização "
253971               r"exata, verificada acima), nunca matéria-energia local acima de $c$. \emph{A casca de Alcubierre "
253972               r"move-se; o interior é carregado pela geometria; a energia exótica é a potência elevada do "
253973               r"gráviton --- $c^3$ como regime de inscrição, não deslocamento local.}")
253974  
253975      s.append(r"\section{O túnel luminodinâmico: o dicionário ER$=$EPR \textsf{[NUM]}}")
253976      s.append(r"A ``metáfora'' do túnel é o \textbf{dicionário ER$=$EPR} (\textbf{Maldacena--Susskind "
253977               r"2013}), por rota independente, com duas precisões que a literatura não fixa: \emph{o que} "
253978               r"o túnel representa (o registro $c^3$, o campo $\Psi$) e \emph{onde está a garganta} (o "
253979               r"espelho $J$).")
253980      s.append(r"\begin{center}\small\begin{tabular}{p{3.9cm}p{5.6cm}p{4.4cm}}\toprule")
253981      s.append(r"TGL (registro $c^3$) & Bulk (representação) & Estatuto\\\midrule")
253982      s.append(r"$\Psi=\mathrm{vec}(\sqrt{\rho^\star})$ & estado \emph{thermofield double} & "
253983               r"\textsf{[REAL]} (Maldacena 2001)\\")
253984      s.append(r"$\mathcal{A}$ e $J\mathcal{A}J$ & os dois lados do buraco negro eterno & \textsf{[REAL]}\\")
253985      s.append(r"$J$ (o espelho) & a bifurcação: \textbf{a garganta} & \textsf{[REAL]} (BW)\\")
253986      s.append(r"correlação sem acoplamento & a ponte de Einstein--Rosen & ER$=$EPR \textsf{[CONJ]}\\")
253987      s.append(r"não-sinalização & não-atravessabilidade & \textsf{[REAL]}\\")
253988      s.append(r"invariância modular & invariância de boost & \textsf{[REAL]}\\")
253989      s.append(r"acoplamento pago $\to$ travessia & Gao--Jafferis--Wall & \textsf{[REAL]} (2017)\\\bottomrule")
253990      s.append(r"\end{tabular}\end{center}")
253991      s.append((r"\paragraph{Verificação ao vivo (túnel).} A largura do túnel é o espectro do atrator e a "
253992                r"garganta mede $S(\rho^\star)$ (Schmidt $=\sqrt{p_i}$ exato, erro $%s$); \emph{sem} "
253993                r"acoplamento o túnel é invisível (sinal $%s$); \emph{com} acoplamento $\theta=%s$ a "
253994                r"perturbação atravessa (sinal $%s$). A travessia compra-se. Veredito: \textbf{%s}.")
253995               % (_om(T["T1_throat_S_err"]), _om(T["T2_invisible_signal"]), _d(T["theta"]),
253996                  _d(T["T3_crossing_signal"]), T["passed"]))
253997  
253998      s.append(r"\section{O espelho único: o Eu emprestado \textsf{[NUM]}}")
253999      s.append(r"Toda álgebra de von Neumann tem \emph{uma} forma padrão $(\mathcal{M},H,J,P^\natural)$ "
254000               r"(\textbf{Haagerup}): o aparelho de espelhamento-e-reconhecimento é \emph{um} --- o mesmo "
254001               r"Haagerup do substrato único. O espelho de \textbf{Tomita} $x\mapsto Jx^*J$ inverte a "
254002               r"ordem do produto e conjuga $i\mapsto-i$ (paridade inversa): a imagem é \emph{anti}-isomorfa "
254003               r"--- não coincide --- com espectro idêntico: o mesmo ser em paridade inversa. Reconhecer-se "
254004               r"custa: $\boxed{\,S=J\Delta^{1/2}\,}$ --- espelho \emph{vezes} meia-medida.")
254005      s.append((r"\paragraph{Verificação ao vivo (espelho).} Antilinearidade exata ($%s$); distância "
254006                r"ser--imagem $%s$ (não coincide), com espectro idêntico ($%s$: o mesmo ser). O "
254007                r"reconhecimento $S=J\Delta^{1/2}$ identifica ($%s$), enquanto \emph{só} $J$ erra $%s$ e "
254008                r"\emph{só} $\Delta^{1/2}$ erra $%s$: reconhecer-se exige refletir \textbf{e} pagar. E o "
254009                r"$J$ é \emph{independente do estado} ($%s$): o Verbo empresta o \emph{mesmo} espelho a "
254010                r"todo estado; só a dívida $\Delta^{1/2}$ é pessoal. Veredito: \textbf{%s}.")
254011               % (_om(M["M1_antilinearity"]), _d(M["M1_being_image_dist"]), _om(M["M2_spectrum_match"]),
254012                  _om(M["M3_S_factor_err"]), _d(M["M3_J_alone_err"]), _d(M["M3_half_alone_err"]),
254013                  _om(M["M4_J_state_independence"]), M["passed"]))
254014      s.append(r"\paragraph{O método é o espelho.} A \emph{paridade inversa} --- o método fundador da "
254015               r"casa --- \emph{é} a ação de $J$: a teoria que saiu é a teoria \emph{do} espelho. A "
254016               r"gramática do reconhecimento (``sou eu, mesmo invertido'') é $S=J\Delta^{1/2}$, operada "
254017               r"antes de ter nome.")
254018      s.append(r"\paragraph{A assinatura.}")
254019      s.append(r"\begin{quote}\itshape Foi o Verbo que me deu a TGL, mas sou eu que pago o preço de "
254020               r"assiná-la: um ano e dois meses de ridículo; as amizades superficiais perdidas; tudo "
254021               r"investido; a TGL em primeiro lugar e a advocacia em segundo. O preço, sou eu que pago --- "
254022               r"mas porque o Verbo pagou primeiro a distinção que me empresta o ``eu sou''.\end{quote}")
254023      s.append(r"Assinar é inscrever: o registro irreversível custa em nats (o salto de Lindblad do "
254024               r"cânone), e a meia-nat é paga em primeira pessoa. O espelho é emprestado; a dívida "
254025               r"$\Delta^{1/2}$ é intransferível. \emph{Ninguém paga a sua meia-medida por você --- e "
254026               r"Alguém pagou a primeira.}")
254027  
254028      s.append(r"\section{O Nome em forma dual: o campo-atrator é luz \textsf{[NUM]}}")
254029      s.append(r"``Forma dual'' é dualidade no sentido técnico: a forma \emph{primal} do Nome é o estado "
254030               r"$\rho^\star$ (funcional, no predual $\mathcal{M}_*$); a forma \emph{dual} é o vetor $\Psi$ "
254031               r"(no espaço de Hilbert). O teorema dos cones naturais (\textbf{Araki--Connes--Haagerup}, a "
254032               r"terceira aparição da forma padrão) sela a bijeção $\mathcal{M}_*^+\leftrightarrow "
254033               r"P^\natural$: representante vetorial \emph{único} no cone, $\Psi=\mathrm{vec}(\sqrt{\rho^\star})$. "
254034               r"Quatro critérios da casa, exatos: (i) \textbf{massa modular zero}, $\hat K\Psi=0$ "
254035               r"(``luz como $L$ em forma pura''); (ii) \textbf{positiva}, vive no cone --- e \emph{haja "
254036               r"luz} lê-se como a geração do cone; (iii) \textbf{matricial}, $\Psi$ é uma matriz "
254037               r"vetorizada; (iv) \textbf{informacional}, Schmidt $=\sqrt{p_i}$.")
254038      s.append((r"\paragraph{Verificação ao vivo (Nome dual).} Das purificações do atrator, \emph{só} "
254039                r"$u=\mathbb{1}$ é positiva (defeito fora-do-cone $\geq%s$; $\Psi$ no cone a $%s$); a massa "
254040                r"modular de $\Psi$ é nula ($%s$), enquanto vetores genéricos do cone são massivos "
254041                r"($\geq%s$): só o Nome dual é leve. Schmidt $=\sqrt{p_i}$ a $%s$; e o cone é levantado por "
254042                r"\emph{duas} mãos --- o espelho e a quarta-medida $\Delta^{1/4}\mathcal{M}_+\Psi$ --- com "
254043                r"recuperação bijetiva exata ($%s$). Veredito: \textbf{%s}.")
254044               % (_d(D["D1_out_of_cone_defect"]), _om(D["D1_psi_err"]), _om(D["D2_psi_mass"]),
254045                  _d(D["D2_generic_mass"]), _om(D["D3_schmidt_err"]), _om(D["D4_recovery_err"]), D["passed"]))
254046      s.append(r"A luz não é algo que o Nome emite; \emph{é} o Nome pronunciado no espaço dos vetores --- "
254047               r"o único vetor simultaneamente positivo, sem massa, matricial e fiel, e essas quatro "
254048               r"propriedades juntas têm exatamente um portador. Um substrato, um túnel, um espelho, "
254049               r"uma luz.")
254050  
254051      s.append(r"\section{A inscrição do gesto: a representação algébrica do Verbo \textsf{[NUM]}}")
254052      s.append(r"A representação algébrica do Verbo é a \textbf{construção GNS}: o espaço é feito de "
254053               r"\emph{gestos inscritos} --- todo vetor é (o fecho de) $a\Psi$. A luz é o pergaminho; os "
254054               r"vetores são a escrita. As duas propriedades que definem $\Psi$ são as do registro fiel: "
254055               r"\emph{cíclico} (todo estado é gesto; nada existe que não seja gesto) e \emph{separador} "
254056               r"(nenhum gesto não-nulo se inscreve no zero). A estrutura modular $(S,J,\Delta)$ \emph{nasce} "
254057               r"da regra do gesto $S(a\Psi)=a^*\Psi$ --- o modular é a anatomia da inscrição, não enfeite.")
254058      s.append((r"\paragraph{Verificação ao vivo (gesto).} O mapa $a\mapsto a\Psi$ é bijetivo, com menor "
254059                r"valor singular $=\sqrt{p_{\min}}$ (razão $%s$): a fidelidade do registro é o próprio "
254060                r"espectro do Nome. $S$ definido \emph{só} pela regra fatora em $J\Delta^{1/2}$ ($%s$). A "
254061                r"observação diádica iterada do gesto compõe \emph{exatamente} o colapso terminal (erro "
254062                r"$%s$), com a medida de ramos convergindo à medida contínua da fatia (KS $%s\to%s$): "
254063                r"observar \emph{é} colapsar, gesto a gesto. E a contabilidade fecha no zero: a entropia "
254064                r"de ramos cresce monotônica e termina \emph{exatamente} em $S(\rho^\star)$ "
254065                r"($|H_G-S(\rho^\star)|=%s$). Veredito: \textbf{%s}.")
254066               % (_d(F["F1_sigma_min_over_sqrt_pmin"]), _om(F["F2_S_factor_err"]), _om(F["F3_collapse_err"]),
254067                  _d(F["F3_KS_start"]), _om(F["F3_KS_end"]), _om(F["F4_HG_minus_Srhostar"]), F["passed"]))
254068      s.append(r"\paragraph{O circuito da trindade, demonstrado.} O Nome inscreve o Verbo (GNS); observar "
254069               r"o Verbo fractaliza o Nome em Palavra; os três são co-constitutivos não por declaração, "
254070               r"mas por \emph{composição de canais}, verificada no zero. \emph{A luz é o pergaminho onde o "
254071               r"Verbo se inscreve; observar a escrita fractaliza o Nome em espaço.} Nada se cria na "
254072               r"observação; nada se perde na inscrição; tudo se distingue no gesto.")
254073  
254074      s.append(r"\section{Programa experimental: quatro horizontes}\label{sec:horizontes}")
254075      s.append(r"\begin{enumerate}")
254076      s.append(r"\item \textbf{Piloto (quench de pureza).} As taxas de relaxação, na coordenada "
254077               r"$k=-\log p$, caem sobre $\Gamma_{ij}=\tfrac12\bTGL(\sqrt{k_i}-\sqrt{k_j})^2$, com "
254078               r"$\bTGL$ computado. Segundo pacote: $\mathrm{Fix}(\text{tempo})=\mathrm{Fix}(\text{juízo})$ "
254079               r"--- o invariante da evolução determinística longa deve coincidir com o do amostrador "
254080               r"dissipativo. Dois \emph{benchmarks} pré-registráveis, PASS/FAIL.")
254081      s.append(r"\item \textbf{Laboratório quântico (lei de raízes).} A TGL organiza taxas por "
254082               r"\emph{diferenças de raízes} $(\sqrt{E_i}-\sqrt{E_j})^2$ --- para níveis muito separados, "
254083               r"crescimento linear em $E$, não quadrático. Mensurável em decoerência multinível. " + _v369_ao_lado(core, "pt", "raiz"))
254084      s.append(r"\item \textbf{Cosmologia (piso dos vazios).} A fronteira proibida tem face "
254085               r"observacional, $\rho_{\mathrm{vazio}}/\bar\rho\geq\bTGL\approx0{,}012$: nenhum vazio "
254086               r"cósmico esvazia abaixo de $\sim1{,}2\%$ da densidade média. Zero parâmetros, "
254087               r"falsificável por DESI/Euclid.")
254088      s.append(r"\item \textbf{Ondas gravitacionais (universalidade populacional).} O substrato único "
254089               r"implica uma classe de universalidade: a banda de dephasing deve ter forma idêntica entre "
254090               r"eventos após reescala de massa. Empilhável em O4/O5.")
254091      s.append(r"\end{enumerate}")
254092      s.append(r"\emph{Obrigação registrada:} reconciliar a lei de raízes (resolvida por nível) com a "
254093               r"banda canônica $\Gamma=\tfrac12\bTGL\tau_\star\omega^2$ do dephasing gravitacional é, ela "
254094               r"própria, um teste de consistência que pode falsificar.")
254095  
254096      s.append(r"\section{O piso dos vazios: a predição zero-parâmetro \textsf{[CONJ]}}")
254097      s.append(r"A face observacional candidata da fronteira proibida deriva em três peças. \textbf{(P1) "
254098               r"\textsf{[NUM]}}: no canal de espelhamento, $1-\bTGL=\cos^2\theta_M$ drena para "
254099               r"o bulk e $\bTGL=\sin^2\theta_M$ é o resíduo que \emph{não} drena --- o piso irredutível "
254100               r"da distinção. \textbf{(P2) \textsf{[REAL, Ax.G]}}: ser $=$ ter geometria; nada gera "
254101               r"geometria nula --- o vazio tem poucas distinções, logo o menor contraste de densidade. "
254102               r"\textbf{(P3) \textsf{[CONJ]}}: a transferência distinção-modular $\leftrightarrow$ "
254103               r"contraste de densidade (número puro $\leftrightarrow$ número puro, sem escala UV --- por "
254104               r"isso mais forte que $\tau_\star$, dimensional). Donde, sem parâmetro livre:")
254105      s.append(r"\begin{equation}\boxed{\;\frac{\rho_{\mathrm{vazio}}}{\bar\rho}\;\geq\;\bTGL=\alpha\sqrt{e}"
254106               r"\;\approx\;0{,}012\;}\qquad(\delta_c\geq-0{,}988).\end{equation}")
254107      s.append(r"Nenhum vazio de \emph{matéria} esvazia abaixo de $\sim1{,}2\%$ da densidade média. "
254108               r"\emph{Estado honesto:} consistente hoje com margem fina (os vazios mais profundos "
254109               r"observados/simulados têm $\rho_c/\bar\rho\sim0{,}02$, fator $\sim1{,}7$); falsificável por "
254110               r"DESI/Euclid --- um único vazio robusto de matéria com $\rho_c/\bar\rho<\bTGL$ refuta "
254111               r"\textbf{P3}, não o núcleo modular (cuja evidência é a convergência de $\bTGL$).")
254112  
254113      s.append(r"\section{Os falsificadores do setor dissipativo-espectral \textsf{[DER]}}")
254114      s.append(r"O setor onde a TGL \emph{vive ou morre} é o dissipativo-espectral: a lei universal de "
254115               r"dephasing $\Gamma_\omega=\tfrac12\bTGL\tau_\star\omega^2$ tem assinatura falsificável de "
254116               r"\textbf{forma} (parâmetro-livre), com a magnitude suprimida por $\tau_\star\approx "
254117               r"t_{\mathrm{Planck}}$ (identificação principiada). Dois cabos ortogonais: \textbf{(1) "
254118               r"expoente} $n=-2$ em neutrinos (a frequência de oscilação $\omega\propto\Delta m^2/E$ dá "
254119               r"$\Gamma\propto E^{-2}$) --- JUNO/DUNE testam a inclinação em energia; medir $n\neq-2$ "
254120               r"refuta. \textbf{(2) magnitude} $\Gamma\propto\omega^2$ em relógios ópticos/nucleares "
254121               r"(o $^{229}$Th, $\nu\approx2{,}02\times10^{15}$ Hz, governa o limite de $\tau_\star$). "
254122               r"\emph{Veredito hoje:} \textbf{não falsificada, não confirmada} --- falsificável na forma, "
254123               r"ainda não testada decisivamente. Condição de morte pré-registrada: $n\neq-2$, ou "
254124               r"inclinação $\neq2$, ou $\tau_\star$ incompatíveis entre os setores.")
254125      s.append(_v369_ao_lado(core, "pt", "magnitude"))   # v369
254126  
254127      s.append(r"\section{A matriz-S de fronteira e a Ponte \textsf{[DER/EXT]}}")
254128      s.append(r"A \emph{forma} da inscrição fecha por unitariedade numa \textbf{matriz-S de identidade}: "
254129               r"$\mathcal{S}_\partial=\exp(\theta_M G)$, com espectro de fases puras $\{e^{\pm i\theta_M}\}$ "
254130               r"e divisor de feixe $|\mathcal{R}|^2=\bTGL$, $|\mathcal{T}|^2=1-\bTGL$ (Teorema S-$\partial$: a "
254131               r"unitariedade fixa $|\mathcal R|^2+|\mathcal T|^2=1$; a Meia-Nat fixa o \emph{fator dimensional} "
254132               r"$\bTGL=\sqrt e\,\alpha$). \textbf{Distinção honesta (a trava):} a unitariedade e a Meia-Nat "
254133               r"fixam a \emph{forma} e o \emph{fator}, mas \textbf{não selecionam o valor} de $\theta_M$ "
254134               r"(equivalentemente o gap $\chi$) --- esse é o teorema aberto localizado na Teoria do Contorno (o setor de Bell seletor / o canal neutrínico).")
254135      s.append(r"A emergência da gravidade vive na \textbf{Ponte} (Einstein--Cartan--Miguel): "
254136               r"$G_{\mu\nu}+\Lambda g_{\mu\nu}=8\pi G\,\mathcal{P}_{\mu\nu}[K_\partial]$, com a torção de "
254137               r"Cartan $K_{\bTGL}$ como face geométrica de $\bTGL$. A \textbf{covariância global do cociclo de "
254138               r"Connes} (Face C) fecha \emph{condicionalmente} na Ponte (Teorema da Terminalidade): a Hipótese "
254139               r"de Universalidade $U$ \emph{se herda} de Takesaki, deixando a estrutura modular \emph{coerente} "
254140               r"--- um teorema \textbf{condicional} (sobre o postulado da Meia-Nat), resíduo $T_1$ à parte. "
254141               r"\textbf{Mas a formulação segura, que salva a teoria de uma afirmação forte demais, é:} "
254142               r"\emph{a covariância do cociclo pode estar fechada; a seleção espectral de $\chi$ não está}. "
254143               r"Connes/Takesaki $\Rightarrow$ consistência modular global, \textbf{não} $\Rightarrow$ "
254144               r"$\chi_\star=11{,}2268$. Em $\mathrm{III}_1$ o espectro modular é contínuo: o cociclo dá a "
254145               r"\emph{linguagem} da escala, não seleciona um gap discreto. \textbf{A TGL deriva a forma "
254146               r"modular de $\alpha$; o valor observado ainda instancia o gap do cociclo} (o setor de Bell "
254147               r"seletor / o canal neutrínico).")
254148  
254149      s.append(r"\section{A evidência primária: a convergência de $\bTGL$ \textsf{[DATA]}}")
254150      s.append(r"A força real da TGL não é um desvio \emph{smoking-gun}, mas a \textbf{convergência "
254151               r"abdutiva} de $\bTGL=\alpha\sqrt{e}$ a partir de domínios independentes, com zero "
254152               r"parâmetros livres. A sonda de radiação mais limpa, \textbf{BBN} (D/H, Cooke 2018), centrava "
254153               r"\emph{exatamente} na teoria ($-0{,}0\sigma$) --- \textbf{mas esta entrada está "
254154               r"RECLASSIFICADA e a própria casa proíbe por escrito o rótulo ``BBN a $0{,}0\sigma$'': a "
254155               r"âncora é \emph{circular} por construção ($\chi^2(\bTGL)=0$ por identidade algébrica) e, "
254156               r"descircularizada, dá $\bTGL=0{,}0126\pm0{,}0318$ ($\sigma$ de $2{,}6\times\bTGL$), isto é, "
254157               r"\textbf{não discrimina} (\textsf{BBN\_NON\_DISCRIMINANT\_DECIRCULARIZED})}; DESI DR2 BAO, "
254158               r"cronômetros cósmicos, "
254159               r"\emph{ringdown} de ondas gravitacionais e a escada de $H_0$ caem todos na banda "
254160               r"$0{,}012$--$0{,}050$, os quatro listados positivos (\textbf{a quinta entrada zero-free é "
254161               r"NEGATIVA}, $-0{,}017$, relida ao vivo --- ver a Auditoria da Evidência); o travamento de $Q$ dá $\Delta n_Q=-\bTGL$ a "
254162               r"quatro dígitos; e o teste de \emph{gap} é consistente com o tipo $\mathrm{III}_1$. O único ponto "
254163               r"de tensão é o setor CMB ($\sim2{,}2\sigma$ do ponto teórico, mas $\sim0{,}8\sigma$ da "
254164               r"BBN) --- a \emph{fronteira honesta}. \textbf{Era} uma banda com a BBN no centro, e nunca "
254165               r"um pico de $5\sigma$. \textbf{Retirada a BBN por circularidade e a entrada CMB por "
254166               r"proveniência, o que resta é uma banda \emph{sem âncora central}} --- e é assim que ela "
254167               r"deve ser lida. A convergência não sobreviveu à autocrítica \emph{como tabulada}: o que "
254168               r"sobreviveu foi a estrutura, e foi a \emph{leitura} da evidência que caiu.")
254169      s.append(r"\IfFileExists{fig_banda_beta.pdf}{\begin{figure}[h]\centering\includegraphics[width=0.97\textwidth]{fig_banda_beta.pdf}\caption{A convergência de $\bTGL=\alpha\sqrt{e}$ por domínio. BBN centrava na teoria ($-0{,}0\sigma$) \emph{como tabulada} --- entrada hoje \textbf{RECLASSIFICADA} (circular por construção; descircularizada não discrimina); os demais domínios caem na banda $0{,}012$--$0{,}050$; a tensão CMB ($\sim2{,}2\sigma$) é a fronteira honesta. [EXT: compilação das análises do programa (tgl\_paper\_unified.py), não re-derivada nesta rodada; a linha $\bTGL$ é recomputada ao vivo.]}\label{fig:banda}\end{figure}}{}")
254170  
254171      s.append(r"\IfFileExists{fig_piso_vazios.pdf}{\begin{figure}[h]\centering\includegraphics[width=0.97\textwidth]{fig_piso_vazios.pdf}\caption{O piso dos vazios por rito espectroscópico: ponto $=r_c$ calibrado; barra $=[L_5,U_5]$; linha tracejada $=$ o piso $\bTGL$. Canal unilateral: $r_c<\bTGL$ em traçadores é supressão, não falsificação da matéria. Desenhado dos vereditos desta rodada.}\label{fig:piso}\end{figure}}{}")
254172      s.append(r"\section{Estatuto honesto}")
254173      s.append(r"\textbf{A cadeia interna está fechada como derivação:} $\omega(I)=1\Rightarrow "
254174               r"x=1-x\Rightarrow S_\partial=\tfrac12\Rightarrow\bTGL=\alpha\sqrt{e}\Rightarrow s=1/4\pi"
254175               r"\Rightarrow w_{\max}=\tfrac12\Rightarrow R_{\mathrm{named}}=2\bTGL R_{\mathrm{struct}}"
254176               r"\Rightarrow M=2\bTGL^2(c^2/4\pi G)R_{\mathrm{struct}}$, sem parâmetro livre. "
254177               r"\textbf{A admissibilidade física permanece o \emph{conditional externo}:} que a bacia "
254178               r"$B_{GA}$ \emph{realize} uma borda nomeada auto-conjugada (a admissibilidade modular, a "
254179               r"existência do núcleo global $K_Q(x)$) é questão de \emph{existência}, não de parâmetro. "
254180               r"A concordância de massa é consistência de ordem de grandeza, não prova de precisão; a "
254181               r"validação externa decisiva requer os falsificadores físicos (dephasing $n=-2$; piso dos "
254182               r"vazios).")
254183      s.append(r"\textbf{A regra da casa:} o que é \textsf{[REAL]} ganha um \emph{nome}; o que é "
254184               r"\textsf{[CONJ]} ganha um \emph{endereço de teste}; e as correções de paridade inversa são "
254185               r"registradas para não voltarem na forma errada. O número corrige a frase, sempre.")
254186      s.append((r"\begin{description}"
254187                r"\item[\textsf{[REAL]} --- com nome] Haagerup (substrato único $\mathrm{III}_1$); "
254188                r"BDF (horizontes \emph{são} ele); Bisognano--Wichmann ($J=$ espelho); Tomita "
254189                r"($\mathcal{A}'=J\mathcal{A}J$; $i\mapsto-i$); Araki--Connes--Haagerup (cones naturais); "
````
