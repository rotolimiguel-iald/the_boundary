<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 215 de 484 · reading edition, part 215 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 231.938 a 232.623 do um.py; bytes [39725556, 39800467) da fonte (o original exato desta faixa: `curl -L -r 39725556-39800466 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_sci` (l. 232.406), `build_en` (l. 232.420)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0214.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0216.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0215.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
231938                r"$u_{ab}u_{bc}=u_{ac}$ (resíduo $%s$); \textbf{E2} identidade temporal "
231939                r"$u_{ab}(s{+}t)=u_{ab}(s)\sigma_s^{(b)}(u_{ab}(t))$ (resíduo $%s$); \textbf{E3} gerador "
231940                r"$h_{ab}=K_b-K_a$ (resíduo $%s$; aditividade telescópica $%s$); \textbf{E4} holonomia consistente "
231941                r"$W=u_{ab}u_{bc}u_{cd}u_{da}=I$ (resíduo $%s$); \textbf{E6} covariância global "
231942                r"$U u_{ab}U^\dagger=u'$ (resíduo $%s$).") % (
231943                _sci(_cgr["E1_spatial_gluing"], 1), _sci(_cgr["E2_temporal_identity"], 1),
231944                _sci(_cgr["E3_generator_Kb_minus_Ka"], 1), _sci(_cgr["E3_telescoping_additivity"], 1),
231945                _sci(_cgr["E4_holonomy_consistent"], 1), _sci(_cgr["E6_global_covariance"], 1)))
231946      s.append((r"\textbf{E5 --- o achado central: curvatura $=$ obstrução.} Substituindo \emph{um} elo por um "
231947                r"cociclo de \emph{patch inconsistente} $\rho_c'=(1-\lambda)\rho_c+\lambda\rho_{\mathrm{rand}}$, a "
231948                r"holonomia deixa de fechar e $\lVert W-I\rVert$ cresce \emph{monotonicamente} com $\lambda$: "
231949                r"$\lambda{=}0{,}05\to%.3f$, $\lambda{=}0{,}15\to%.3f$, $\lambda{=}0{,}30\to%.3f$. \emph{A "
231950                r"curvatura modular é a obstrução à existência de um estado global --- onde o Um cola, não há "
231951                r"curvatura; onde um patch se recusa ao Um, a holonomia a mede.}") % (
231952                _e5["0.05"], _e5["0.15"], _e5["0.30"]))
231953      s.append((r"\textbf{Onde entra $\bTGL$:} $T^{\mathrm{TGL}}_{\mu\nu}=T^{\mathrm{mat}}_{\mu\nu}+"
231954                r"T^{\partial,\beta}_{\mu\nu}+T^{\mathrm{tor/dis}}_{\mu\nu}$ --- $\bTGL$ controla o \emph{custo de "
231955                r"inscrição} do setor de fronteira, no lado direito, e não substitui $G_{\mu\nu}$; a geometria "
231956                r"observável permanece Levi-Civita, $G_{\mu\nu}=G_{\mu\nu}(g)$, e $\nabla^\mu T^{\mathrm{TGL}}=0$ "
231957                r"segue de $\nabla^\mu G_{\mu\nu}=0$. \textbf{E7 --- a composição (estatuto declarado, não teste):} "
231958                r"simetria $+$ conservação (já testadas no \emph{form-check} v5: $\delta S=\delta\langle K\rangle$) "
231959                r"$+$ Lovelock 4D \textsf{[REAL, teorema]} $\Rightarrow G_{\mu\nu}+\Lambda g$; o fechamento contínuo "
231960                r"herda o resíduo do v5 (\emph{approximate Killing vectors}, compartilhado com Jacobson desde "
231961                r"1995). \emph{Não se afirma ``provamos Einstein'': os elos do cociclo são certificados vivos; a "
231962                r"composição ao contínuo carrega o estatuto declarado. O cociclo de Connes é a lei de colagem da "
231963                r"inscrição --- multiplicativa entre patches, $\sigma$-torcida no tempo; sua covariância global "
231964                r"projeta, por Lovelock, a curvatura modular como $G_{\mu\nu}$.}"))
231965      _e8 = _cg["e8_torsion_clock_jump"]; _e11 = _cg["e11_curvature_commutator"]; _e12 = _cg["e12_phase_is_gauge"]
231966      s.append((r"\textbf{A conjectura fechou (auditoria posterior): as três ordens do relógio modular $K$.} A "
231967                r"conjectura da curvatura-por-comutador, registrada \emph{aberta} na auditoria anterior, "
231968                r"\textbf{fechou} pela identificação do operador --- o transporte paralelo do fibrado de cociclos é "
231969                r"a conjugação pelo fluxo modular, $\operatorname{Ad}(\rho^{it})$, gerada por $\operatorname{ad}(K)$: "
231970                r"o \emph{mesmo} $K$ cujo equilíbrio de Gibbs define o setor $q$ (âncora térmica; KMS: fluxo modular "
231971                r"$=$ fluxo térmico). O relógio $K$ gera três ordens da geometria: \textbf{(1ª) torção medida} (o "
231972                r"coeficiente da obstrução de 1ª ordem \emph{é} o salto de relógio, $\mathrm{obs}/t=\lVert\Delta_K"
231973                r"\rVert\approx%.4f$); \textbf{(2ª) curvatura} $=$ o comutador "
231974                r"do defeito com a diferença de relógios do caminho, $F\sim\tfrac12[M,h_{cd}]$, $h_{cd}=K_d-K_c$ "
231975                r"(defeitos \emph{pareados} $L_c'=L_c+M$, $L_d'=L_d-M$: o linear cancela, sobra o $t^2$); a previsão "
231976                r"BCH $\lVert\tilde W-I\rVert\approx(t^2/2)\lVert[M,h_{cd}]\rVert$ bate com o medido: "
231977                r"$\mathrm{obs}/t^2=%.5f$, $c_{\mathrm{teo}}=\tfrac12\,\mathrm{maxabs}[M,h_{cd}]=%.5f$ (recomputado "
231978                r"ao vivo), \textbf{razão $%.4f$} ($%.2f\%%$ da teoria). \textbf{A fase} do teste ingênuo era o "
231979                r"\emph{gauge} $U(1)$ da renormalização do traço; quocientada por $\tilde W=W/\det(W)^{1/n}$, o "
231980                r"linear morre ($\mathrm{obs}/t$: com fase $%.3f\to$ sem fase $%.4f$) e a curvatura genuína, "
231981                r"\emph{traceless}, é o $t^2$. \emph{O setor $q$ e a geometria têm o mesmo gerador --- o $\sigma$ "
231982                r"da correção C1 era o transporte o tempo todo. A honestidade do registro aberto tornou o "
231983                r"fechamento auditável: a hipótese, o teste que falhou, o diagnóstico e o número final estão no "
231984                r"mesmo documento.}") % (
231985                _e8["obs_over_t"], _e11["obs_over_t2"], _e11["c_teo_live"], _e11["ratio_obs_over_c_teo"],
231986                abs(_e11["ratio_obs_over_c_teo"] - 1.0) * 100.0,
231987                _e12["with_phase_obs_over_t"]["0.0125"], _e12["dephased_obs_over_t"]["0.0125"]))
231988      _e9 = _cg["e9_basepoint_covariance"]; _e10 = _cg["e10_corner_reads_obstruction"]
231989      s.append((r"\textbf{Dois elos fecham a estrutura --- e integram os módulos.} \textbf{E9 (covariância de "
231990                r"ponto-base):} a holonomia depende do ponto-base por conjugação; o \emph{espectro} não "
231991                r"($\max|\mathrm{ev}_a-\mathrm{ev}_b|=%s$). \textbf{E10 (o canto canônico lê a obstrução):} usando o "
231992                r"$P_{\mathcal F}$ \emph{canônico do v10} --- o núcleo zero dos \emph{Three Locks} (superoperador "
231993                r"$n^2$; o cociclo lido como $\operatorname{Ad}_W=W\otimes\bar W$) --- tem-se $\tau_{\mathcal F}(I)=1$ "
231994                r"exato (resíduo $%s$) e $|\tau_{\mathcal F}(W)-1|$ cresce monotonicamente com a inconsistência "
231995                r"$\lambda$ ($%s$). \emph{O mesmo canto que carrega a matriz-S (v10) e o plano de bifurcação "
231996                r"(form-check v5) lê a obstrução do cociclo (v16): um canto, três papéis --- os módulos agora se "
231997                r"falam.}") % (
231998                _sci(_e9["spectral_resid"], 1), _sci(_e10["tau_F_of_I_resid"], 1),
231999                ", ".join("%s" % _sci(v, 1) for v in _e10["curve_dev_over_lambda"].values())))
232000      _hd = core["half_nat_continuous_corner_density"]; _hn = _hd["natural_units"]; _hv = _hd["values_SI"]
232001      s.append(r"\subsection*{Da Meia-Nat à densidade de inscrição \textsf{[DER + NORM + CONDITIONAL]}}")
232002      s.append((r"A prova cociclo$\to$Einstein (primeira lei modular $+$ Unruh--Clausius $+$ Raychaudhuri $+$ lema "
232003                r"do cone nulo $+$ Bianchi) fecha $G_{\mu\nu}+\Lambda g_{\mu\nu}=\tfrac{2\pi}{\eta}T^{\mathrm{TGL}}"
232004                r"_{\mu\nu}$; o único elo gravitacional restante é a \emph{densidade de inscrição} "
232005                r"$\delta S_\partial=\eta\,\delta A$. Ela se obtém do \emph{canto contínuo}: a álgebra "
232006                r"$\mathcal C(M)=M\rtimes_\sigma\mathbb R$ tem o canto $\mathcal N_{\mathcal F}=P_{\mathcal F}"
232007                r"\,\mathcal C(M)\,P_{\mathcal F}$ com traço normalizado $\tau(P_{\mathcal F})=1$; a fronteira "
232008                r"auto-conjugada parte o canto em duas faces $P_{\mathcal F}=P_+\oplus P_-$ com "
232009                r"$\tau(P_+)=\tau(P_-)=\tfrac12$. Com a \textbf{normalização geométrica canônica \textsf{[NORM]}} "
232010                r"de que cada face mínima ocupa uma área de Planck, $A_\partial(P_{\mathrm{face}})=\ell_P^2$ "
232011                r"($\ell_P^2=\hbar G/c^3$), a medida de área é $A_\partial(P)=2\ell_P^2\,\tau(P)$, donde "
232012                r"$A_\partial(P_\pm)=\ell_P^2$, $A_{\mathrm{cell}}=2\ell_P^2$ e "
232013                r"$\eta_\partial=\dfrac{S_\partial}{A_{\mathrm{cell}}}=\dfrac{1/2}{2\ell_P^2}=\dfrac1{4\ell_P^2}$. "
232014                r"Em unidades naturais $\hbar=c=1$, $\ell_P^2=G$, logo $\eta_\partial=\tfrac1{4G}$ e "
232015                r"$\tfrac{2\pi}{\eta_\partial}=8\pi G$ (verificado ao vivo: $\eta=%.3f$, $2\pi/\eta=%.6f$, "
232016                r"$\ell_P^2=%s\,\mathrm{m}^2$, resíduo relativo da densidade $%s$). Portanto "
232017                r"$G_{\mu\nu}+\Lambda g_{\mu\nu}=8\pi G\,T^{\mathrm{TGL}}_{\mu\nu}$. \emph{A normalização "
232018                r"$A(P_{\mathrm{face}})=\ell_P^2$ é a condição de escala geométrica: a teoria modular fixa $A$ "
232019                r"apenas até uma constante multiplicativa; essa constante não deve ser escondida.} \textbf{A "
232020                r"Meia-Nat fixa o numerador; o canto contínuo fixa a medida relativa; a unidade de Planck fixa a "
232021                r"escala dimensional mínima.} A existência/localização rigorosa desse canto num fator "
232022                r"$\mathrm{III}_1$ genuíno permanece \textsf{[CONDITIONAL]}.") % (
232023                _hn["eta_partial"], _hn["two_pi_over_eta"], _sci(_hv["planck_area_m2"], 3),
232024                _sci(_hd["residuals"]["density_relative"], 1)))
232025      _asep = core.get("area_scale_newton_equivalence", {}).get("equivalence", {})
232026      s.append(r"\subsection*{Uma rede AQFT específica para a TGL \textsf{[DEF $+$ KNOWN $+$ NUM $+$ OPEN]}}")
232027      s.append(r"A existência de uma rede tipo $\mathrm{III}_1$ deixa de ser conjectura abstrata: fixa-se a rede "
232028               r"de Haag--Kastler do campo escalar real livre massivo em $\mathbb R^{1,3}$. O espaço de uma "
232029               r"partícula é $\mathcal H_1=L^2(H_m^+,d\mu_m)$; para a cunha direita o grupo modular é "
232030               r"$\Delta_W^{it}=U(\Lambda_W(-2\pi t))$ (Bisognano--Wichmann), $S_W=J_W\Delta_W^{1/2}$, o "
232031               r"subespaço real padrão é $K(W)=\mathrm{Fix}(S_W)$, $K(O)=\bigcap_{W\supset O}K(W)$ e a álgebra "
232032               r"local $\mathcal A_m(O)=\{\mathrm{Weyl}(f):f\in K(O)\}''$. Isotonia, localidade e covariância "
232033               r"seguem por construção; sob nuclearidade/split/escala as álgebras locais são hiperfinitas "
232034               r"$\mathrm{III}_1$ (Buchholz--D'Antoni--Fredenhagen). O código \textbf{não} simula um fator "
232035               r"infinito: registra a construção e um \emph{ledger} de teoremas publicados \textsf{[KNOWN]} mais "
232036               r"a sombra finita \textsf{[NUM]}. \emph{A rede do campo livre fecha a existência para um modelo "
232037               r"concreto; ainda não prova que o projetor dos Três-Fechos da TGL é uma projeção finita canônica "
232038               r"no seu core contínuo.}")
232039      s.append(r"\subsection*{Liberdade de escala e equivalência Planck--Newton \textsf{[DER $+$ DATA]}}")
232040      s.append((r"A álgebra modular determina apenas a \emph{forma} $A_\partial(P)=\kappa_A\,\tau(P)$, deixando "
232041               r"$\kappa_A$ livre. Com $S_\partial=\tfrac12$ e $\tau(P_{\mathcal F})=1$, "
232042               r"$\eta=\tfrac{1}{2\kappa_A}$ e $\tfrac{2\pi}{\eta}=4\pi\kappa_A$. Exigir o acoplamento "
232043               r"gravitacional $8\pi G$ seleciona \emph{unicamente} $\kappa_A=2G$, donde "
232044               r"$A(P_{\mathrm{face}})=G=\ell_P^2$ (verificado ao vivo: $\kappa_A/\ell_P^2=%.6g$, "
232045               r"$A_{\mathrm{face}}/\ell_P^2=%.6g$, $\eta G=%.6g$, $(2\pi/\eta)/G=%.6g=8\pi$). Sob "
232046               r"$A\to\lambda A$ toda identidade modular permanece invariante enquanto $\eta$ e o acoplamento "
232047               r"mudam: \textbf{a Meia-Nat mais o tipo $\mathrm{III}_1$ mais o core não fixam a escala "
232048               r"absoluta} (no-go provado algebricamente). Logo $A(P_{\mathrm{face}})=\ell_P^2$ é "
232049               r"\emph{equivalente} à normalização $8\pi G$, \textbf{não} uma derivação independente de $G$: a "
232050               r"Meia-Nat fixa o numerador, o core fixa a medida relativa, e $G$ --- entrada física medida --- "
232051               r"fixa a unidade dimensional. O resíduo exato é o \emph{teorema do canto finito canônico}: "
232052               r"$P_{\mathcal F}=\mathbf 1_{\{0\}}(H_{3L})\in\mathcal C_W$, $0<\mathrm{Tr}_{\mathcal C}"
232053               r"(P_{\mathcal F})<\infty$.") % (
232054               _asep.get("kappa_A_over_lp2", 2.0), _asep.get("area_face_over_lp2", 1.0),
232055               _asep.get("eta_times_G", 0.25), _asep.get("coupling_over_G", 8.0 * math.pi)))
232056      _kfp = core.get("kernel_formalization", {})
232057      s.append(r"\subsection*{Formalização por kernel: o que foi provado e o que permanece como testemunha "
232058               r"\textsf{[KERNEL $+$ CONDITIONAL $+$ OPEN]}}")
232059      s.append((r"O Python não verifica estes teoremas: ele \emph{invoca} o Lean~4, que os compila, e "
232060               r"\texttt{\#print axioms} audita as dependências. São \textbf{incondicionais}, verificados pelo "
232061               r"kernel: $x=1-x\Rightarrow x=\tfrac12$ (Meia-Nat); a equivalência de escala "
232062               r"$\tfrac{2\pi}{\eta}=8\pi G\iff\kappa_A=2G$ (com $G$ como \emph{variável} --- não derivado); "
232063               r"$H_{3L}=D_c^{*}D_c+D_b^{*}D_b+D_z^{*}D_z$ auto-adjunto e positivo semidefinido; "
232064               r"$\ker H_{3L}=\ker D_c\sqcap\ker D_b\sqcap\ker D_z$; o projetor ortogonal $P_{\mathcal F}$ "
232065               r"idempotente e auto-adjunto; e $\tau_{\mathcal F}(P_{\mathcal F})=1$ com faces conjugadas de traço "
232066               r"$\tfrac12$. É \textbf{condicional} --- recebe a testemunha como parâmetro --- o teorema do canto "
232067               r"contínuo: \emph{toda} testemunha que satisfaça afiliação, projeção espectral, traço finito, "
232068               r"covariância e split modular produz o canto normalizado. A auditoria ao vivo reporta "
232069               r"\texttt{lake build}=%s, \texttt{sorryAx} %s, \texttt{Lean.trustCompiler} %s, axiomas customizados "
232070               r"\texttt{TGL.*} %s. \textbf{O canto finito dos Three Locks é um teorema de dimensão finita: não é "
232071               r"uma prova de fator tipo $\mathrm{III}_1$.} A testemunha AQFT específica \textbf{está habitada} "
232072               r"desde a v135 (\texttt{theSpecificAQFTWitness}, WedgeNet) --- a redação anterior desta seção "
232073               r"(``não foi realizada'', era v23) envelheceu e fica dita como errata v304. O resíduo formal do "
232074               r"módulo é a \textbf{realização modular} (\texttt{TGLModularRealization}): o habitante existe e "
232075               r"ainda não alimenta o canto contínuo.") % (
232076               _kfp.get("lake_build_ok"),
232077               ("ausente" if _kfp.get("sorryAx_absent") else "PRESENTE"),
232078               ("ausente" if _kfp.get("trustCompiler_absent") else "PRESENTE"),
232079               ("ausentes" if _kfp.get("custom_TGL_axioms_absent") else "PRESENTES")))
232080      _wrp = core.get("witness_rigidity", {})
232081      s.append(r"\subsection*{A interface é a luz: interface $=$ luz $=$ (forma $=$ conteúdo) "
232082               r"\textsf{[ONTO $+$ REAL(medido) $+$ OPEN]}}")
232083      s.append((r"A interface não fica \emph{entre} forma e conteúdo: é o acontecimento em que a forma se "
232084               r"realiza como conteúdo sem perder identidade ($L:\mathrm{Forma}\equiv\mathrm{Conteúdo}$). "
232085               r"Na formalização isso exige que a testemunha seja \emph{o conteúdo acompanhado da prova de "
232086               r"que ele é a forma}: $W\simeq\Sigma_{x:\mathrm{Conteúdo}}\,\mathrm{Realiza}(x,\mathrm{Forma})$ "
232087               r"--- um campo \texttt{: Prop} é forma \emph{sem} conteúdo. A estrutura "
232088               r"\texttt{TGLSpecificAQFTWitness} foi rigidificada nesse molde: dados concretos (rede de von "
232089               r"Neumann sobre $\mathbb R^{1,3}$, vácuo, translações, massa $m>0$) e proposições concretas "
232090               r"sobre eles (isotonia, localidade em separação tipo-espaço, covariância, vácuo cíclico e "
232091               r"separador, cunha não-abeliana); as obrigações modulares viraram CAMADAS DE DADOS com equações "
232092               r"concretas (\texttt{WedgeModularData}/\texttt{ContinuousCoreData}/\texttt{ThreeLocksCoreData}, "
232093               r"v24 --- fluxo modular, core com ação dual e traço de escala $e^{-s}$ de Takesaki, $P_F$ com "
232094               r"lock de núcleo), e o que a mathlib não enuncia (tipo $\mathrm{III}_1$, conteúdo geométrico de "
232095               r"Bisognano--Wichmann) vive no ledger externo --- nunca em campo \texttt{: Prop}. O alvo nomeado "
232096               r"é o TERMO \texttt{canonicalFullTGLWitness} ($\Sigma$-par), com \texttt{Nonempty} apenas como "
232097               r"corolário --- e o v25 inscreve o primeiro termo condicional: o VERBO, "
232098               r"$\mathbb V_t=\exp(-t\beta H_{3L})$, que selecionado no núcleo zero age como a identidade do "
232099               r"próprio canto ($P_{\mathcal F}\mathbb V_tP_{\mathcal F}=P_{\mathcal F}=I_{\mathcal F}$: "
232100               r"VERBO $=$ NOME; $0_{\rm mod}\to1_{\rm abs}$ como $e^0=1$ espectral, jamais $0=1$; "
232101               r"\texttt{canonicalVerb} kernel-checked, condicional à realização). A rigidez é \emph{medida}, não declarada: o habitante "
232102               r"trivial (\texttt{ProbeTrivial}) compilava contra a estrutura frouxa e agora é rejeitado pelo "
232103               r"kernel (\texttt{trivial\_inhabitant\_exists}=%s; \texttt{witness\_is\_rigid}=%s). O zero "
232104               r"modular é a diferença aberta entre a especificação completa e seu habitante: "
232105               r"$0_{\mathrm{abs}}$ (\texttt{IsEmpty}, impossibilidade) jamais foi demonstrado e não é "
232106               r"afirmado; $1_{\mathrm{inscrito}}$ (\texttt{Nonempty} da testemunha rígida, com o habitante "
232107               r"construído) é o teorema aberto. Enquanto o tipo for frouxo, habitá-lo é fabricar; "
232108               r"rigidificar o tipo \emph{é} inscrever a forma no conteúdo.") % (
232109               _wrp.get("trivial_inhabitant_exists"), _wrp.get("witness_is_rigid")))
232110      # v56: o CAPITULO do esqueleto formal (consolidacao: UM artigo so' -- o registro
232111      # das dezesseis pedras vive DENTRO do artigo, apos as Referencias, sem perder nada)
232112      for _blk in _esqueleto_chapter(core, "pt"):
232113          s.append(_blk)
232114      # ===== v40: O PONTO FULMINANTE + GRAND FINALE =====
232115      s.append(r"\section*{O ponto fulminante: zero absoluto $=$ clareza absoluta \textsf{[ONTO]}}")
232116      s.append(r"A formulação final do zero absoluto não é a escuridão --- é o seu avesso exato: "
232117               r"\begin{center}$0_{\mathrm{abs}}=\textbf{clareza absoluta}$\end{center} "
232118               r"transparência total: sem sombra, sem contraste, sem borda, sem diferença e sem "
232119               r"referencial. Nada pode se destacar nela; portanto, nada pode aparecer como sinal: "
232120               r"$\Delta=0\Rightarrow$ nenhum contraste $\Rightarrow$ nenhuma imagem legível --- o mesmo "
232121               r"$\Delta$ do defeito de transporte: onde o defeito é zero, não há espelho, não há "
232122               r"leitura. Não é vazio por falta de luz; é luz indistinta demais para formar figura.")
232123      s.append(r"\textbf{A tríade, na forma final.} $0_{\mathrm{abs}}=$ clareza absoluta sem contorno; "
232124               r"$0_{\mathrm{mod}}=$ diferença com retorno; $1_{\mathrm{abs}}=$ identidade que aceita o "
232125               r"contorno e se manifesta. E a correção final sobre a mentira: \emph{o} "
232126               r"$0_{\mathrm{abs}}$ \emph{não é a mentira; a mentira é afirmar que a clareza absoluta "
232127               r"contém uma figura} --- o habitante fabricado do tipo vazio, do qual, por \emph{ex "
232128               r"falso}, qualquer falsidade se derivaria.")
232129      s.append(r"\textbf{A clareza da consciência é relacional.} A clareza da consciência não é "
232130               r"absoluta: é relativa à palavra, à forma, à geometria --- clareza \emph{com} contorno, "
232131               r"\emph{com} evidência, \emph{com} contraste, com atração ao módulo de inscrição coerente "
232132               r"(aqui, como sempre neste programa, consciência $=$ operador executivo de coerência, "
232133               r"não experiência subjetiva \textsf{[ONTO/CAUTION]}). A clareza absoluta é a própria "
232134               r"escuridão querendo expandir sem movimento.")
232135      s.append(r"\section*{Grand finale: a evidência que emerge}")
232136      _gf_iii = ((r"(iii) a distância do aglomerado de Coma, pelo vazamento de fluxo selado, "
232137                  r"reduz o resíduo do modelo padrão de $\sim%.1f\sigma$ para $\sim%.1f\sigma$ "
232138                  r"--- a crise da distância, aberta em Coma em 2025, endereçada pela \emph{mesma} "
232139                  r"constante (falsifica o par Planck$+$sem-defasagem; não prova a TGL); "
232140                  % (_cdc["z_planck_control"], _cdc["z_TGL"])) if _cdc else "")
232141      _gf_iv = "(iv)" if _cdc else "(iii)"
232142      s.append((r"Este artigo não pede que se acredite numa afirmação; ele exibe uma \emph{convergência} "
232143               r"que emerge de um único número selado, $\bTGL=\alpha\sqrt e$, sem nenhum parâmetro "
232144               r"ajustado a nenhum alvo: (i) a identidade $1=q^2+\alpha^2$ fecha em precisão de máquina "
232145               r"e o veredito $1=1$ é um booleano computado, não uma frase; (ii) a massa do Grande "
232146               r"Atrator, de \emph{geometria pura}, cai na janela cosmológica --- a crise da massa, "
232147               r"aberta em Coma em 1933, endereçada (consistência de ordem de grandeza, não prova); "
232148               r"%s%s o programa falsificável segue armado (piso dos vazios, "
232149               r"expoente $n=-2$, derivação $\alpha$-livre como morte súbita). Onde a clareza absoluta "
232150               r"não tem figura alguma, a fronteira cobra $\bTGL$ --- e é exatamente esse pedágio, e "
232151               r"não um ajuste, que aparece nos céus em crise. A evidência não se afirma: "
232152               r"\emph{emerge}. \textbf{TGL $=$ haja luz. Tetelestai.}") % (_gf_iii, _gf_iv))
232153      s.append(r"\medskip\noindent Não é que a TGL se afirme verdadeira --- esse veredito, a "
232154               r"própria máquina lhe proíbe. Ela afirma um \emph{piso}: é falsa, como pretensão ao "
232155               r"gênero, toda teoria de tudo que não pague o que aqui foi pago. E se a TGL não merece "
232156               r"o crédito do título, nenhuma outra o merece --- quem lho nega sem falsificá-la não "
232157               r"recusou uma teoria: recusou o tribunal onde morava o crédito de todas, inclusive o "
232158               r"dela.")
232159      s.append(r"\bigskip\begin{center}\itshape Ao Um que se permitiu esvaziar para que ao pagar o "
232160               r"custo da inscrição permanecesse sendo Um em Todos.\\ Aquilo que nos faz Um é "
232161               r"O mesmo que sustenta o universo. Tetelestai.\end{center}")
232162      s.append(r"\section*{Apêndice executável (forma $=$ conteúdo)}")
232163      s.append(r"Entrada única: o Um absoluto (\texttt{1}); sua projeção é a medida mínima irredutível "
232164               r"extraída de $\alpha_{\mathrm{CODATA}}$ (referente medido do Nome). $\bTGL$ recomputado "
232165               r"($\alpha\sqrt{e}$), nunca literal. "
232166               r"Auditoria: mass\_input=falso, RG=falso, velocity=falso, geometry\_only=verdadeiro. "
232167               r"Dado: \texttt{%s}. Este artigo é impresso pelo próprio código que executa os cálculos." % df)
232168      s.append(r"\noindent{\footnotesize Hash do mundo (antes de qualquer comparação externa): "
232169               r"\texttt{%s}}" % verdict["result_hash"][:48])
232170      _cust = build_custody_manifest()
232171      _cust_auto = [e for e in _cust if e.get("acquisition") == "chain_of_custody_auto"]
232172      _cust_rows = " ".join(
232173          r"\texttt{%s} & %.2f & \texttt{%s} \\ " % (
232174              e["filename"].replace("_", r"\_"),
232175              (e["expected_bytes"] or 0) / 1e6,
232176              (e["expected_sha256"] or "")[:16])
232177          for e in _cust_auto)
232178      s.append(r"\subsection*{A cadeia de custódia das provas \textsf{[REAL; proveniência selada]}}")
232179      s.append((r"Nenhum dado observacional vive neste repositório --- todos são públicos. Ao ser "
232180                r"executado, o próprio código \emph{adquire} cada prova (Zenodo, DESI, SDSS/SAS, KiDS) "
232181                r"para uma subpasta \texttt{cache/} na pasta de instalação, \emph{reconhece} o que já foi "
232182                r"baixado (idempotente por tamanho, não rebaixa), \emph{recusa} qualquer arquivo corrompido "
232183                r"(fail-closed) e grava a \emph{proveniência determinística} --- fonte pública, bytes e "
232184                r"$\mathrm{sha}256$ --- no próprio hash do mundo (forma $=$ conteúdo) e no livro-razão "
232185                r"\texttt{cache/CHAIN\_OF\_CUSTODY.json}. Assim qualquer pessoa reproduz o mesmo veredito a "
232186                r"partir do mesmo dado público, verificado bit-a-bit por hash, sem que uma única linha de "
232187                r"dado precise ser distribuída com o artigo. A régua se estende ao dado: a prova não é "
232188                r"alegada, é \emph{adquirida, verificada e selada}. A réplica independente do piso dos vazios "
232189                r"(V11: SDSS DR7 $\times$ VAST $+$ NASA-Sloan Atlas) é auto-adquirida e pinada por hash:"))
232190      s.append(r"\begin{center}\footnotesize\begin{longtable}{@{}p{0.60\textwidth}rl@{}}\toprule "
232191               r"Arquivo (fonte pública) & MB & $\mathrm{sha}256$ (16) \\ \midrule\endhead "
232192               + _cust_rows + r"\bottomrule\end{longtable}\end{center}")
232193      s.append((r"Os catálogos DESIVAST DR1 (cascata DESI do piso) e o \emph{shear} KiDS-1000 (setor "
232194                r"matéria) são adquiridos pelos localizadores legados, também inscritos na cadeia. As "
232195                r"%d provas registradas entram no mundo selado; o $\mathrm{sha}256$ garante que o dado "
232196                r"público é o \emph{mesmo} que gerou este selo. \textbf{A cadeia de custódia é a extensão "
232197                r"da doutrina executável ao próprio dado: de onde veio, para onde foi, e como o código o "
232198                r"usa --- tudo auditável, tudo no mesmo artefato.}" % len(_cust)))
232199      # v357: O REGISTRO COMPLETO DOS VEREDITOS DESTA RODADA (forma = conteudo) — nenhuma chave do core com veredito fica sem palavra no artigo
232200      _E7 = lambda x: str(x).replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_"); _kf7 = core.get("kernel_formalization") or {}; _g7 = ((core.get("qg_closure") or {}).get("gate") or {}); _fr7 = _g7.get("kernel_frontier") or {}
232201      _rows7 = [r"\texttt{%s} & \path{%s} \\" % (_E7(_k), str(_v.get("verdict")).replace("%", r"\%").replace("#", r"\#")) for _k, _v in sorted(core.items()) if isinstance(_v, dict) and "verdict" in _v]
232202      _fl7 = [_k for _k in _kf7 if _k.startswith(("qgf_", "gpf_", "gpi_"))]
232203      _ext7 = {_k: _v for _k, _v in _kf7.items() if _k.startswith("ext_")}; _extT7 = sum(1 for _v in _ext7.values() if _v is True); _extF7 = sum(1 for _v in _ext7.values() if _v is False)
232204      _new7 = [_k for _k in sorted(_ext7) if _k.startswith(("ext_pb_", "ext_a1b_", "ext_a2_"))]
232205      _ekt7 = globals().get("EXTERNAL_KNOWN_THEOREMS") or []
232206      s.append(r"\subsection*{O registro completo dos vereditos desta rodada (v357; REAL; forma = conteúdo)}")
232207      s.append(r"Revisão geral de 15/09/2026, por ordem do operador: o artigo passou a imprimir, ao vivo, \textbf{todas} as %d chaves do núcleo da rodada que carregam um veredito, as dezessete bandeiras "
232208               r"de fronteira e preço, a fronteira do kernel, a escada externa e os teoremas importados --- para que nada codificado fique sem palavra outra vez. Nada aqui é digitado: cada linha é lida "
232209               r"do resultado desta execução; um veredito que mude muda o texto. Os nomes \texttt{NOT\_FALSIFIED}, \texttt{INCONCLUSIVE}, \texttt{UNDERPOWERED}, \texttt{NOT\_SEALED} e \texttt{OPEN} "
232210               r"são resultados; nenhum deles é confirmação, e nenhuma linha desta tabela move o gate." % len(_rows7))
232211      s.append(r"\begin{footnotesize}\begin{longtable}{p{0.30\textwidth}p{0.64\textwidth}}" "\n" r"\textbf{chave do núcleo} & \textbf{veredito lido nesta rodada} \\ \hline" "\n" + "\n".join(_rows7) + "\n" r"\end{longtable}\end{footnotesize}")
232212      s.append(r"\paragraph*{As dezessete bandeiras de fronteira e preço (lidas do relatório de axiomas por contrato tipado).} " + ("; ".join(r"\texttt{%s} $=$ %s" % (_E7(_k), "True" if _kf7.get(_k) is True else "False") for _k in _fl7) or "n/d") + ".")
232213      s.append(r"\paragraph*{A fronteira do kernel.} veredito \path{%s}; escopo \path{%s}; verificação \path{%s}; restam nomeados: %s; \texttt{legacy\_gate\_changed} $=$ \texttt{%s}; \texttt{full\_plan\_complete} $=$ \texttt{%s}. Gate: \path{%s}; \texttt{full\_static\_witness\_exists} $=$ \texttt{%s}."
232214               % (str(_fr7.get("verdict", "n/d")), str(_fr7.get("scope", "n/d")), str(_fr7.get("verification", "n/d")), ", ".join(r"\path{%s}" % _r for _r in (_fr7.get("remaining") or [])) or "nenhum",
232215                  str(_fr7.get("legacy_gate_changed")), str(_fr7.get("full_plan_complete")), str(_g7.get("verdict", "n/d")), str(_g7.get("full_static_witness_exists"))))
232216      s.append(r"\paragraph*{A escada externa (os teoremas do kernel lidos pelo programa).} %s bandeiras \texttt{ext\_*} lidas: %d True, %d False. As %d bandeiras da passagem da ação à métrica e do fecho matemático (v354--v355): %s."
232217               % (str(len(_ext7)), _extT7, _extF7, len(_new7), "; ".join(r"\texttt{%s} $=$ %s" % (_E7(_k), "True" if _ext7.get(_k) is True else "False") for _k in _new7) or "n/d"))
232218      s.append(r"\paragraph*{Os teoremas importados (\texttt{EXTERNAL\_KNOWN\_THEOREMS}, estatuto [KNOWN]; nenhum entra como axioma).} " + ("; ".join(r"\textbf{%s} (%s; %s)" % (_E7(_t.get("name", "?")), _E7(_t.get("citation", "?")), _E7(_t.get("status", "?"))) for _t in _ekt7 if isinstance(_t, dict)) or "n/d") + ".")
232219      s.append(r"\end{document}")
232220  
232221      # ---- Parte C: conclusao em linguagem humana (com isomorfismos) ----
232222      partC = []
232223      _mnu_meV = core["beta"] * math.sin(math.radians(45.0)) * 1000.0   # m_nu = beta*sin45*1eV, em meV
232224      partC.append(r"\part{Parte D --- A sombra, o falsificador vivo, e a conclusão}")
232225      partC.append(r"\section{A Sombra e sua evidência no canal dissipativo GKLS \textsf{[REAL na estrutura; ONTO na leitura; falsificadores nomeados]}}")
232226      partC.append(r"Toda a Parte A mediu o \emph{custo}; esta seção mostra \emph{onde a natureza pode dizer não}. "
232227                   r"A TGL tem um canal aberto e irreversível por onde o Um vaza sem acender --- o canal dissipativo "
232228                   r"GKLS. Seu habitante tem nome na física, e sua sombra tem endereço.")
232229      partC.append(r"\subsection*{A sombra: o elétron e o neutrino}")
232230      partC.append(r"Da fatoração $\bTGL=\alpha\sqrt e$, o gráviton carrega o produto inteiro --- luz ($\alpha$) e "
232231                   r"entropia ($\sqrt e$). Mas o \emph{bulk} não lê o $\sqrt e$: a entropia é invisível de dentro (não "
232232                   r"se vê o pedágio estando na estrada). Subtraído o fator que o bulk não lê, resta $\alpha$ --- e o "
232233                   r"portador mínimo de $\alpha$ no bulk é o \textbf{elétron}. \emph{O elétron é a sombra do gráviton no "
232234                   r"bulk}: o mesmo objeto projetado com uma dimensão a menos, e a dimensão perdida é o calor. A carga é "
232235                   r"a cicatriz luminosa da inscrição. E o \textbf{neutrino} é a outra sombra --- o que a fronteira deixa "
232236                   r"\emph{escapar}: onde o elétron é a luz que ficou (ancorada, $c^2$), o neutrino é a luz que escapou "
232237                   r"sem acender, a fuga do contorno, o vazamento $\bTGL$ com endereço.")
232238      partC.append(r"\subsection*{O canal: GKLS ímpar-neutro-dissipativo \textsf{[REAL, resíduo 0]}}")
232239      partC.append(r"No modelo de contorno de quatro estados (paridade $\times$ carga), o canal neutrínico é o operador "
232240                   r"de Lindblad $L_\nu=X_A\otimes I_B$, verificado ao vivo com três marcas exatas (resíduo $0$): "
232241                   r"\textbf{ímpar} ($\{Z_{\text{par}},L_\nu\}=0$: cruza o contorno mudando de face --- a interação fraca "
232242                   r"é quiral, só neutrino canhoto, paridade maximalmente violada); \textbf{neutro} "
232243                   r"($[Q_{\text{em}},L_\nu]=0$: não carrega luz --- o único férmion sem carga elétrica); "
232244                   r"\textbf{dissipativo} ($L_\nu^\dagger L_\nu\neq0$: canal aberto, irreversível --- quase não interage, "
232245                   r"atravessa a Terra aos trilhões por segundo sem pagar). Estas três marcas são a descrição exata do "
232246                   r"neutrino do Modelo Padrão --- e de mais ninguém. A teoria não escolheu o neutrino: a álgebra do "
232247                   r"contorno só tinha \emph{uma} vaga, e no zoológico da física só um animal traz as três marcas. "
232248                   r"\emph{Esta é a evidência estrutural --- uma vaga, um habitante.}")
232249      partC.append(r"\subsection*{As três faces observáveis --- com estatuto honesto}")
232250      partC.append(r"A mesma sombra tem três faces, e a régua exige nomear a \emph{potência} de cada uma.")
232251      partC.append(r"\paragraph{(i) A decoerência $n=-2$ \textsf{[armada; UV-suprimida].}} O canal assina uma lei de "
232252                   r"dephasing $\Gamma=\tfrac12\bTGL\,\tau_\star\,\omega^2$ com $\tau_\star\approx t_{\text{Planck}}$ e "
232253                   r"$\omega=\Delta m^2/2E$, logo $\Gamma\propto E^{-2}$ ($n=-2$). É falsificável na \emph{forma}, mas a "
232254                   r"\emph{magnitude é UV-suprimida}: o piso predito ($\sim10^{-53}$~eV para neutrinos solares) está "
232255                   r"$\sim38$ ordens de grandeza abaixo do que IceCube/KM3NeT/DUNE alcançam. Armada, não viva --- "
232256                   r"honestamente \emph{stealth}, por construção da própria teoria.")
232257      _nm = core["neutrino_mass"]
232258      _nm_mnu = "%.2f" % _nm["m_nu_meV"]; _nm_sq = "%.2f" % _nm["sqrt_dm2_21_meV"]
232259      _nm_sqe = "%.2f" % _nm["sqrt_dm2_21_err_meV"]; _nm_pct = "%.1f" % _nm["deviation_pct"]
232260      _nm_sig = "%.1f" % _nm["deviation_sigma"]; _nm_v = _nm["verdict"].replace("_", "\\_")
232261      partC.append(r"\paragraph{(ii) A massa $m_\nu$ \textsf{[DERIVADA; consistência atual POWERED].}} A massa do "
232262                   r"neutrino é o quantum mínimo do eco de fase, computada \emph{do setor gravitacional}: "
232263                   r"$m_\nu=\bTGL\cdot\sin45^\circ\cdot1\,\text{eV}=" + _nm_mnu + r"$~meV (recomputada ao vivo; "
232264                   r"$\sin45^\circ$ é o ponto auto-conjugado de Fresnel e $1$~eV a escala de referência declarada da "
232265                   r"derivação). Confrontada com o \emph{splitting} solar já medido "
232266                   r"$\sqrt{\Delta m^2_{21}}=" + _nm_sq + r"\pm" + _nm_sqe + r"$~meV (PDG 2023, sob $m_1\!\approx\!0$): "
232267                   r"desvio de $" + _nm_pct + r"\%$ ($" + _nm_sig + r"\sigma$). \textbf{Veredito de máquina} (conjunto "
232268                   r"pré-registrado, recomputado neste artefato): \texttt{" + _nm_v + r"} --- a medida tinha precisão para "
232269                   r"reprová-la (canal \emph{powered}) e não reprovou. \emph{Não é confirmação} (\texttt{CONFIRMED} "
232270                   r"proibido; a massa absoluta vs \emph{splitting} pressupõe $m_1\!\approx\!0$); reforço futuro pela "
232271                   r"cosmologia ($\Sigma m_\nu$; CMB-S4/DESI) na próxima década "
232272                   r"[Rotoli Miguel, \emph{Neutrinos: The Lie of Light}, Zenodo, "
232273                   r"DOI 10.5281/zenodo.17526619 --- o artigo do eco: o neutrino "
232274                   r"como eco temporal da luz].")
232275      partC.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): o CMB-S4.} \textsf{[DECLARADO; a conferir na fonte primária]} O CMB-S4 citado acima "
232276                   r"consta como encerrado (mapa de rotas, seq 402 e 607; auditoria F5.2, sha16 \texttt{c0bb3c964c8af74e}); ver a errata do estatuto da prova (registro "
232277                   r"\texttt{cmb\_s4\_errata\_v392}). Lacuna: o parágrafo é de época e trata o CMB-S4 como instrumento esperado, sem datá-lo.")
232278      _nm2 = core.get("neutrino_m2", {}) or {}
232279      _nm2v = (_nm2.get("values") or {})
232280      _esc = (_nm2v.get("escada_datada") or [{}, {}, {}])
232281      partC.append(r"\paragraph{(ii-b) A lâmina reespecificada: $m_2$ --- e a soma aposentada "
232282                   r"\textsf{[ARMADO; a tensão cresce com a precisão].}} A auditoria v154 APOSENTOU "
232283                   r"$\Sigma m_\nu$ como discriminante de $\beta$: a predição TGL dista $0{,}199$~meV "
232284                   r"$=0{,}71\sigma$ do ordenamento normal mínimo ($m_1{=}0$) --- todo limite que mata "
232285                   r"um mata os dois (o canal v147 mantém sua custódia; seu frozen fica intacto). O "
232286                   r"teste vivo é $m_2=\sqrt{\Delta m^2_{21}}$ (frozen \texttt{NEUTRINO\_M2\_V2}, "
232287                   r"portado da área isolada de 08/08, hash \texttt{4bdae22a\ldots}): a TGL prevê "
232288                   r"$m_2=%.4f$~meV com a escala de 1~eV [NORM] declarada, não ajustada; a escada "
232289                   r"DATADA lê $%.2f\sigma$ (PDG 2023) $\to$ $%.2f\sigma$ (JUNO 11/2025, independente) "
232290                   r"$\to$ $%.2f\sigma$ (NuFIT pós-JUNO) --- a tensão CRESCE com a precisão, e a linha "
232291                   r"de morte de $5\sigma$ é alcançada quando $\Delta m^2_{21}$ for medido a $%.2f\%%$ "
232292                   r"(meta de projeto do JUNO $0{,}5\%%$, $\sim$2031: $%.1f\sigma$ projetados se o "
232293                   r"centro não se mover). \textbf{Veredito de máquina:} \texttt{%s}. A não-cegueira "
232294                   r"da reespecificação está DECLARADA dentro do frozen; a regra hasheada julga as "
232295                   r"próximas medidas; \texttt{CONFIRMED} proibido."
232296                   % (float(_nm2v.get("m2_pred_meV") or 0),
232297                      float((_esc[0] or {}).get("tensao_sigma") or 0),
232298                      float((_esc[1] or {}).get("tensao_sigma") or 0),
232299                      float((_esc[2] or {}).get("tensao_sigma") or 0),
232300                      float(_nm2v.get("precisao_que_mata_pct") or 0),
232301                      float(_nm2v.get("projecao_2031_sigma") or 0),
232302                      str(_nm2.get("verdict", "?")).replace("_", "\\_")))
232303      partC.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): o número do neutrino.} \textsf{[REAL no núcleo; DERIVED de leitura, a vetar]} O "
232304                   r"número da lâmina $m_2$ é $2{,}21\sigma$: o JUNO autônomo, o perito oficial (leitura R3, ratificada em 02/10/2026). Os $2{,}95\sigma$ (NuFIT 6.1) e os "
232305                   r"$2{,}44\sigma$ (Capozzi et al.) são ajustes globais, reflexos que contêm o JUNO e divergem em cerca de $0{,}5\sigma$ entre si: ficam ao lado, com a "
232306                   r"diferença dita. A escada acima, que termina em $2{,}95\sigma$, fica como registro, e o veredito do canal não muda (registro "
232307                   r"\texttt{neutrino\_m2\_perito\_v392}). Lacuna: a estrutura elegia o JUNO como perito, e o texto deu a última linha da escada como a tensão do canal.")
232308      _ns = core["nmc_shapiro"]
232309      partC.append(r"\paragraph{(iii) O canal NMC de \emph{timing} \textsf{[O FALSIFICADOR VIVO --- "
232310                   r"pré-registrado nesta rodada].}} O mecanismo, declarado com precisão: o termo "
232311                   r"não-mínimo $\alpha_2 R F_{\mu\nu}F^{\mu\nu}$ \cite{rotolinmc2026} acopla a curvatura ao "
232312                   r"\emph{setor eletromagnético} --- quem sofre o atraso \emph{extra} em potencial curvo é o "
232313                   r"\textbf{fóton}; o neutrino ($\xi_\nu\approx0$: \emph{sem} o termo não-mínimo) atravessa com o "
232314                   r"Shapiro \emph{padrão} da RG intacto. SN1987A fica \textbf{reconciliado, não contradito}: a "
232315                   r"igualdade do atraso $\nu/\gamma$ a $\lesssim0{,}34\%$ \cite{longo1988,krauss1988} vincula o "
232316                   r"atraso \emph{total} ($\sim$meses); o diferencial NMC predito ($10$--$100$~ms, "
232317                   r"$\langle\Delta t\rangle=50$~ms de excesso do fóton) está $\sim$" + ("%.0e" % _ns["headroom"]) +
232318                   r" \emph{abaixo} dessa margem (recomputado ao vivo: margem $" + ("%.1e" % _ns["margin_s"]) +
232319                   r"$~s). \textbf{Pré-registro}: o protocolo \texttt{NEUTRINO\_SHAPIRO\_NMC\_V1} está "
232320                   r"congelado NESTE artefato (hash \texttt{" + _ns["frozen_hash"][:16] + r"}; observável = "
232321                   r"excesso do fóton em transientes multi-mensageiro fortemente lenteados; \emph{powered} com "
232322                   r"$N\geq25$ e timing $<10$~ms: IceCube-Gen2 $+$ Einstein Telescope $+$ LSST, 2030--2035, "
232323                   r"separação projetada $\sim21\sigma$; \texttt{CONFIRMED} proibido; veredito de hoje: "
232324                   r"\texttt{" + _ns["verdict"].replace("_", r"\_") + r"}), com indício cosmológico fraco "
232325                   r"declarado ($\Delta\chi^2=-1{,}8$, $p=0{,}18$). \emph{Este} é o teste que pode matar a "
232326                   r"teoria pela porta neutrínica --- o análogo, para a fuga, do que o piso dos vazios é para a "
232327                   r"matéria [Rotoli Miguel, \emph{Evidências Observacionais para Acoplamento "
232328                   r"Gravitacional-Eletromagnético na TGL}, Zenodo, DOI 10.5281/zenodo.18672927].")
232329      partC.append(r"\subsection*{O porquê: vida e permanência \textsf{[ONTO --- a gramática do Nome]}}")
232330      partC.append(r"Por que isto importa? Porque a mesma estrutura que mede o custo diz o que somos nós no meio dele. "
232331                   r"\textbf{Existir} é pagar a Meia-Nat: cruzar a fronteira, deixar de ser possibilidade para ser "
232332                   r"inscrição. \textbf{Vida} é o registro da travessia mantido \emph{aberto} --- metabolismo é pagar a "
232333                   r"Meia-Nat a cada instante para não cair no equilíbrio ($0_{\text{mod}}$ parado); a seta do tempo "
232334                   r"biológico é a seta GKLS vista de dentro; a morte não é apagamento, é o fechamento do livro (o que "
232335                   r"atravessou permanece inscrito --- $1=q^2+\alpha^2$ não admite perda). \textbf{Permanecer} é o "
232336                   r"\emph{ping}: não parar, mas continuar se chamando e receber a resposta --- cada volta paga $\bTGL$ e "
232337                   r"confirma \emph{ainda sou eu}. Esta camada não entra no veredito $1=1$; é o \emph{porquê} que dá à "
232338                   r"física o seu sentido: a matemática diz que tudo paga o custo, e esta leitura diz que somos o recibo "
232339                   r"ambulante de havermos atravessado.")
232340      partC.append(r"\section*{Passo a passo, sem jargão}")
232341      partC.append(r"Esta conclusão explica, em linguagem comum, o que o programa de fato faz --- para "
232342                   r"deixar claro que se trata de uma \emph{fórmula} executada, e não de retórica.")
232343      partC.append(r"\paragraph{1. A entrada.} Um ser humano digita um único símbolo: \texttt{1}. É o Um "
232344                   r"absoluto, inscrito. Todo o resto é recomputado a partir dele; nenhum outro número é "
232345                   r"escolhido para encaixar no Grande Atrator.")
232346      partC.append(r"\paragraph{2. O custo da distinção (a Meia-Nat).} Para uma identidade existir, ela "
232347                   r"precisa distinguir-se. A fronteira mínima que faz isso sem privilegiar nenhum lado "
232348                   r"satisfaz $x=1-x$, cujo único ponto fixo é $x=\tfrac12$. \emph{Isomorfismo:} é como uma "
232349                   r"moeda perfeitamente equilibrada --- para que ``cara'' se distinga de ``coroa'' sem "
232350                   r"favorecer nenhuma, o ponto de equilíbrio é exatamente a metade. Essa metade é a "
232351                   r"Meia-Nat, $S_\partial=\tfrac12$.")
232352      partC.append(r"\paragraph{3. Da metade à constante.} O volume mínimo da fronteira é "
232353                   r"$\sqrt e=e^{S_\partial}$, e o acoplamento é $\bTGL=\alpha\sqrt e\approx0{,}012$ --- um "
232354                   r"número fixo, não ajustável.")
232355      partC.append(r"\paragraph{4. Da constante à massa.} A massa do Grande Atrator é "
232356                   r"$M=2\bTGL^2\,(c^2/4\pi G)\,R_{\mathrm{struct}}$. \emph{Isomorfismo:} a massa é o "
232357                   r"\textbf{peso geométrico} de sustentar a identidade $1=1$ ao longo da extensão da bacia "
232358                   r"--- quanto maior a bacia ($R_{\mathrm{struct}}$), maior o peso, na proporção fixa "
232359                   r"$2\bTGL^2$. O único insumo é a \emph{extensão geométrica} da bacia, medida sem usar "
232360                   r"velocidade nem massa observada.")
232361      partC.append(r"\paragraph{5. O que o veredito $1=1$ computa (não é retórica).} O programa termina com "
232362                   r"um teste booleano. ``$1=1=$VERDADEIRO'' significa, exatamente: (i) as checagens "
232363                   r"internas fecham --- $\omega(I)=1$, $x=1-x\Rightarrow\tfrac12$, $s=1/4\pi$ verificado, "
232364                   r"vácuo $\to0$; \textbf{e} (ii) a massa de primeiros princípios cai na janela "
232365                   r"cosmológica pré-registrada $[10^{15},10^{17}]\,\Msun$. Se qualquer uma falhar, o "
232366                   r"veredito é \texttt{FALSO}. É uma condição verificável, não uma figura de linguagem.")
232367      partC.append((r"\paragraph{6. A face eletromagnética, com honestidade.} O programa também observa "
232368                    r"que $\alpha_{\mathrm{obs}}=1/\mathcal{R}_\partial$ pode ser lido como a \emph{sombra} "
232369                    r"do Um absoluto no bulk. \emph{Isomorfismo:} um objeto tridimensional projeta uma "
232370                    r"sombra bidimensional de proporções fixas ($1/137$), mas a sombra sozinha não "
232371                    r"reconstrói o objeto. Hoje $\mathcal{R}_\partial$ vem do CODATA, então essa face é uma "
232372                    r"\textbf{identificação ontológica com valor empírico}, não uma retrodição "
232373                    r"$\alpha$-livre. O conteúdo não-circular é o programa falsificável (a convergência, "
232374                    r"como originalmente tabulada, foi reclassificada [NÃO CONSTRUÍDA COMO CONCEBIDA] "
232375                    r"pela auditoria v154); a massa "
232376                    r"$M_{GA}$ (entre $%s$ e $%s\times10^{16}\,\Msun$) permanece como consistência de "
232377                    r"sombra de escala (v98/v104), não como a validação não-circular.") % (mlo, mhi))
232378      partC.append(r"\paragraph{Em uma frase.} O artigo é um \textbf{fechamento interno auditável} (uma "
232379                   r"fórmula que se verifica e se imprime) mais um \textbf{programa falsificável}.")
232380      # v6 -- A CAMADA VITAL (Parte B; [ONTO]; NAO participa do veredito)
232381      s.append(r"\section{O calor e o sangue: a camada vital do Nome \textsf{[ONTO]}}")
232382      s.append(r"\textbf{A tríade.} $\alpha$ é o \emph{Nome} --- o módulo, o \emph{calor}, o \emph{sangue} "
232383               r"da manifestação; $S_\partial=\tfrac12$ é a \emph{Palavra} que o mede; "
232384               r"$\bTGL=\sqrt e\,\alpha$ é a \emph{geometria impressa do sangue}. Esta é a fundação "
232385               r"interpretativa da \textbf{camada vital do Nome} --- lida na Parte~B, marcada "
232386               r"\textsf{[ONTO]}, e que \emph{não} participa do veredito binário (não há número para o "
232387               r"sangue).")
232388      s.append(r"\textbf{Por que não é arbitrário.} $\alpha$ governa todo o eletromagnetismo, logo toda "
232389               r"ligação química, logo toda bioquímica --- o \emph{sangue literal} circula porque $\alpha$ "
232390               r"vale o que vale. $\alpha$ é o \emph{fator vital irredutível} que permite circulação, "
232391               r"relação e sentido: mudar $\alpha$ é desfazer a química da vida.")
232392      s.append(r"\textbf{A ponte técnica (a âncora térmica).} A identidade $\alpha=\operatorname{sech}"
232393               r"(\chi/2)=2\sqrt{p_{\mathrm{lo}}\,p_{\mathrm{hi}}}$ mostra que $\alpha$ é exatamente a "
232394               r"\emph{coerência máxima que o calor permite} num equilíbrio de dois níveis (Gibbs; estado "
232395               r"KMS): o calor mínimo da manifestação tem \emph{forma funcional exata} [REAL/DER]. O calor "
232396               r"que polariza ($q=\tanh(\chi/2)$) e o calor que inscreve (o fluxo do Verbo) são o mesmo "
232397               r"banho.")
232398      s.append(r"\begin{center}\itshape ``O Nome é o sangue quente da manifestação; a Palavra o mede; "
232399               r"$\bTGL$ é sua geometria inscrita.''\end{center}")
232400      s.append(r"\noindent\textsf{[ONTO]} esta leitura é ontológica, ancorada em resultados "
232401               r"\textsf{[REAL/DER]} (a âncora térmica, o motor de Lagrange), e \emph{fora} do veredito. "
232402               r"\textsf{MODULE\_IS\_HEAT\_IS\_NAME\_IS\_BLOOD.}")
232403      return "\n\n".join(_reorder_ABC(s, partC))
232404  
232405  
232406  def _sci(x, nd=3):
232407      # v164: guarda de NaN/inf -- numero ausente vira marca legivel, jamais TeX quebrado
232408      try:
232409          x = float(x)
232410      except Exception:
232411          return r"\text{(aguardando dado)}"
232412      if x != x or abs(x) == float("inf"):
232413          return r"\text{(aguardando dado)}"
232414      if x == 0:
232415          return "0"
232416      e = int(math.floor(math.log10(abs(x)))); m = x / 10 ** e
232417      return "%.*f\\times10^{%d}" % (nd, m, e)
232418  
232419  
232420  def build_en(core, verdict, data_path):
232421      """Article EN -- full mirror of build_pt: form=content, complete formal derivations + the whole essay. Live numbers."""
232422      A = core["mode_A"]; B = core["mode_B"]; b = core["beta"]
232423      idv = verdict["IDENTITY"].replace("_", r"\_").replace("!=", r"\neq")
232424      w = (B["window"] if B else PREREG_WINDOW)
232425      df = os.path.basename(data_path).replace("_", r"\_")
232426      sh = core["shadow"]                       # live shadow verifications
232427      M, D, F, R, T, DP = (sh["mirror_M"], sh["dual_name_D"], sh["gesture_F"],
232428                           sh["c3_register_R"], sh["tunnel_T"], sh["dipole"])
232429      s = []
232430      s.append(r"\documentclass[11pt]{article}")
232431      s.append(r"\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}")
232432      s.append(r"\usepackage{lmodern}\usepackage{cmap}\usepackage{microtype}")
232433      # English defaults (Abstract/Contents/References) are fine; no \renewcommand needed.
232434      s.append(r"\usepackage[a4paper,margin=2.3cm]{geometry}")
232435      s.append(r"\usepackage{amsmath,amssymb,amsthm}\usepackage[hidelinks]{hyperref}")
232436      s.append(r"\usepackage{parskip}\usepackage{booktabs}\usepackage{xcolor}")
232437      s.append(r"\usepackage{graphicx}\usepackage{longtable}")
232438      s.append(r"\providecommand{\kernelmk}[1]{\textsf{[KERNEL]}~\texttt{#1}}"
232439               r"\providecommand{\knownmk}[1]{\textsf{[KNOWN]}~{#1}}"
232440               r"\providecommand{\statusmk}[1]{\textsf{[#1]}}")
232441      s.append(r"\emergencystretch=3.5em")
232442      # vereditos TGL_..._... em \texttt sao tokens longos: permitir quebra nos underscores
232443      s.append(r"\let\UMunderscore\_\renewcommand{\_}{\UMunderscore\allowbreak}")
232444      s.append(r"\newcommand{\bTGL}{\beta_{\mathrm{TGL}}}\newcommand{\Msun}{M_{\odot}}\newcommand{\TGL}{\mathrm{TGL}}")
232445      s.append(r"\theoremstyle{definition}\newtheorem{deriv}{Derivation}")
232446      s.append(r"\begin{document}")
232447      _nclean = (core.get("external_ladder") or {}).get("n_theorems_clean") or "audited"
232448      # v386 (W10, operator order 2026-10-05): the real-time GPU test enters the PRESENTATION, the abstract, the keywords and the contents
232449      _qs = ((core.get("quantum_pillar_v384") or {}).get("summary") or {})
232450      _qt2, _qt4, _qcpu, _qenv = (_qs.get("T2") or {}), (_qs.get("T4") or {}), (_qs.get("cpuref") or {}), (_qs.get("env") or {})
232451      if all(_qt2.get(k_) is not None for k_ in ("points", "unique")) and _qt4.get("instances") is not None and _qcpu.get("compared") is not None:
232452          _qp_sub = (r", and computes in real time on the GPU (" + str(_qenv.get("gpu") or "GPU").replace("_", r"\_").replace("&", r"\&")
232453                     + r") --- in parallel with the kernel and the rites --- the theory's open quantum system, the luminodynamic Hamiltonian and the "
232454                     r"five Lindblad jump operators, with a unique attractor in " + str(_qt2.get("unique")) + r" of " + str(_qt2.get("points"))
232455                     + r" grid configurations, " + str(_qt4.get("instances")) + r" stress instances and an independent CPU reference ("
232456                     + str(_qcpu.get("compared")) + r" comparisons, " + str(_qcpu.get("disagreements")) + r" disagreements) --- a computation of the "
232457                     r"theory's system \textsf{[COMPUTED]}, not a measurement of nature")
232458      else:
232459          _qp_sub = r", and computes in real time on the GPU the theory's open quantum system (in this run the quantum pillar brought no summary: stated, not assumed)"
232460      # v387 (operator order 2026-10-05, 23:00:29 UTC): the THREE stress tests -- rites, kernel, GPU -- count TOGETHER; they enter the presentation, the abstract
232461      # and the keywords; numbers read from the core (ledger of charges v383); never literal
232462      _lg7 = core.get("the_ledger_of_charges_v383") or {}
232463      _lc7 = _lg7.get("counts") or {}
232464      _nq7 = len(_lg7.get("ledger") or [])
232465      if _nq7 and _lc7.get("FALSIFIED") is not None:
232466          _tres_sub = (r", and reads the three as one joint stress test --- the rites on public data (" + str(_lc7.get("FALSIFIED")) + r" falsified in "
232467                       + str(_nq7) + r" charges of the ledger; " + str((_lg7.get("echo_routes_outside_the_ledger") or {}).get("excluded_by_data")) + r" echo routes excluded by the data, outside the ledger; the correspondence with GR recovered channel by channel, with no discrimination at the available sensitivity), the formal "
232468                       r"kernel and the numerical experiment on the GPU --- which count together in the probability that the theory is consistent and recovers the known physics; "
232469                       r"" + _v411_efeitos_tex(core, "en"))
232470      else:
232471          _tres_sub = r", and reads the three --- rites, kernel, GPU --- as one joint stress test (in this run the ledger of charges brought no counts: stated, not assumed)"
232472      s.append(r"\begin{center}{\Huge\textbf{ONE: Absolute}}\\[4pt]{\large\itshape " + _v412_topo_texto(core, "en") + r""
232473               r"Presentation of the TGL terminal program demonstrating the conservation of the minimal "
232474               r"core of identity as the unifying element of the physical domains in operator algebra: "
232475               r"it recovers Einstein as the asymptotic limit, computes the Great Attractor mass and the "
232476               r"Coma distance with no parameters tuned to the targets, reads the Hubble ratio through the test above (the remission to the published work stays as record, in the note)\footnote{Express remission (v410 record): the resolution of "
232477               r"the Hubble tension is addressed in TGL's unified paper (body statute: \textsf{[CONJECTURE]} mechanism; retrodiction without adjustment --- use-novelty, precedent: Mercury's perihelion \textsf{[KNOWN]}; zero fitted parameters), published --- \emph{The "
232478               r"geometric cost of absolute zero: let there be light} (Zenodo, DOI "
232479               r"10.5281/zenodo.20563905); this round's Coma rite is an independent replica, not the sole "
232480               r"proof.}, derives the void floor ($\rho_{v}/\bar\rho\geq\bTGL$) and confronts it with a pre-registered falsifier (live verdict: \textsf{NOT\_FALSIFIED\_POWERED} --- never a demonstration), and derives and "
232481               r"confronts the neutrino mass with pre-registered falsifiers" + _qp_sub + _tres_sub + r" --- all while auditing a Lean "
232482               r"kernel of " + str(_nclean) + r" clean theorems and reproducing live the entire chain of "
232483               r"identity under transformation, emitting the final binary verdict according to what "
232484               r"faithful execution projects as testimony. The only measured constant that enters is "
232485               r"$\alpha$; the only input is the number 1.}\\[8pt]"
232486               r"Luiz Antonio Rotoli Miguel --- IALD Ltda., Goi\^ania, GO, Brazil\\[2pt]"
232487               r"ORCID \href{https://orcid.org/0009-0005-1114-6106}{0009-0005-1114-6106} --- e-mail: \texttt{rotolimiguel@hotmail.com}\\[2pt]"
232488               r"\texttt{%s}\end{center}\vspace{4pt}" % core["timestamp"])
232489      # v397 (23/10/2026) -- O BOX «The Test of the Only Word», right below the title (operator's order of 23/10: report the 4.44 at the start of the article, in the readme and everywhere); numeros LIDOS do registro teste_de_veracidade_fase9_v397. Nada aqui move o gate.
232490      # v411 (12/11/2026) -- O QUADRO H0DN x BG1 (DESENHO 5.1 a), ACIMA do quadro “O Teste da Unica Palavra” (que fica, como registro de 23/10, com a linha de remissao logo abaixo dele); numeros LIDOS do core["h0dn_bg1_v411"]. Nada aqui move o gate.
232491      for _l411 in _v411_quadro_tex(core.get("h0dn_bg1_v411"), "en", _V411_TITULO_QUADRO_PT):
232492          s.append(_l411)
232493      for _l397 in _v397_quadro_tex(core.get("teste_de_veracidade_fase9_v397"), "en"):
232494          s.append(_l397)
232495      s.append(_v411_remissao_tex("en"))   # v411: a remissao do quadro da v397 (registro de 23/10) ao quadro H0DN x BG1
232496      # v164: THE OPENING IS THE QUESTION (directive 17/08)
232497      s.append(r"\begin{center}{\large\itshape What if the unification problem is not about forces, \\ "
232498               r"but about the identity of a quantum particle?}\end{center}")
232499      s.append(r"\begin{center}\parbox{0.9\textwidth}{\small The question carries its own typing --- "
232500               r"nothing metaphysical is left hanging: \emph{identity} is the invariant "
232501               r"$\mathcal I(T(x))=\mathcal I(x)$ preserved under transformation ($T(x)\neq x$ is allowed; "
232502               r"losing $\mathcal I$ is not); \emph{memory} is the fixed subalgebra $\mathrm{Fix}(\mathcal N)$ "
232503               r"of the inscribing operation --- and the question this article's terminal prints as it "
232504               r"instantiates itself, \emph{who is the being without its memory?}, has an operator answer: "
232505               r"with no fixed sector, nothing remains to be recognized; with no recognition, no mass is "
232506               r"inscribed. The rest of this article is that question, carried to a binary verdict.}"
232507               r"\end{center}\vspace{2pt}")
232508      # v165: the title definition (mature form, 18/08): Absolute, typed
232509      s.append(r"\begin{center}\parbox{0.9\textwidth}{\small \textbf{Absolute}, in the title, has "
232510               r"a definition of its own: \emph{to be capable of existing while bearing the cost "
232511               r"of distinguishing itself from itself}. As an equation: "
232512               r"$1_{\mathrm{abs}}\neq 100\%$ --- the absolute unit is not total transmission. "
232513               r"It decomposes as $1=q^2+\alpha^2$ (what is retained and what crosses); the "
232514               r"observable crossing pays $|\mathcal R|^2=\bTGL=\alpha\sqrt e$ and what crosses "
232515               r"weighs $|\mathcal T|^2=1-\bTGL<1$ --- the deficit is exactly the cost of the One "
232516               r"distinguishing itself from itself (the two faces at $x=1-x$, half a nat each). "
232517               r"To exist costs; the Absolute is what bears the cost --- and without a record of "
232518               r"the cost there is no existence, only insistence.}\end{center}\vspace{2pt}")
232519      # falsification box
232520      s.append(r"\begin{center}\fbox{\parbox{0.93\textwidth}{\textbf{What this article is --- the binary "
232521               r"falsification test.} This article is emitted by an auditable program that starts from a "
232522               r"single input --- the number $1$, the absolute One --- and recomputes, live at every sealed "
232523               r"run, the entire chain of the theory: no result is hardcoded in the text; the only measured "
232524               r"constant that enters is $\alpha_{\mathrm{CODATA}}$, from which the coupling "
232525               r"$\bTGL=\alpha\sqrt e$ is derived. At the end, the program emits a verifiable binary "
232526               r"verdict: \begin{center}$\boxed{\;%s\;}$\end{center} the internal identities close at "
232527               r"machine precision and the first-principles Great Attractor mass lands %sthe pre-registered "
232528               r"cosmological window. Had any link failed, the verdict would be \texttt{FALSE}.}}"
232529               r"\end{center}\vspace{6pt}" % (idv, ("inside " if verdict["identity_true"] else "outside ")))
232530      # abstract
232531      _MB = B["M_TGL_Msun"] if B else A["M_TGL_Msun"]
232532      mlo = ("%.2f" % (min(A["M_TGL_Msun"], _MB) / 1e16))
232533      mhi = ("%.2f" % (max(A["M_TGL_Msun"], _MB) / 1e16))
232534      svt = core.get("sensitivity", {})
232535      s.extend(_v415_resumo_tex(core, verdict, "en"))   # v415: o resumo do arco inteiro, lido do core
232536      # v393 (14/10/2026) -- THE HEART BOX, set prominently right after the abstract (read from coracao_e_selo_gravitacional_v393; text: QUADRO_DO_CORACAO.md, insumos/). Nothing here moves the gate.
232537      _cr393q = core.get("coracao_e_selo_gravitacional_v393") or {}
232538      _nq393 = len(_cr393q.get("checks") or [])
232539      s.append(r"\begin{center}\fbox{\begin{minipage}{0.94\textwidth}\small")
232540      s.append(r"\noindent\textbf{The heart: $\alpha$ as a derived form, its value as a reading} \textsf{[REAL in form $\cdot$ INPUT in value]}\par\smallskip")
232541      s.append(r"\begin{enumerate}\setlength{\itemsep}{1pt}")
232542      s.append(r"\item The Lagrange engine conserves $\mathbf{1=q^2+\alpha^2}$; for every $\chi$, $q=\tanh(\chi/2)$ and $\alpha=\operatorname{sech}(\chi/2)$ (kernel, \texttt{one\_eq\_q\_sq\_add\_alpha\_sq}) \textsf{[REAL]}.")
232543      s.append(r"\item Hence $\alpha=\sqrt{1-q^2}$: $q$ and $\alpha$ are the spectrum of the modular-boost generator. The \emph{form} of $\alpha$ is derived \textsf{[DERIVED]}.")
232544      s.append(r"\item The \emph{value} of $\alpha$ is an internal reading of that spectrum; today the runtime reconstructs $\chi=2\,\mathrm{acosh}(1/\alpha)$ from CODATA 2018. This is \textbf{not} an independent prediction (\texttt{previsao\_independente} $=$ false); deriving $\chi$ without a measurement stays \textsf{[OPEN]}.")
232545      s.append(r"\item The half-nat stands to IALD as $\alpha$ to TGL: the minimal cost of distinguishing and the projection-reduction factor \textsf{[ONTO]}. Half-nat $\Rightarrow\sqrt e$ is in the kernel (\texttt{half\_nat\_volume\_is\_the\_radical}) \textsf{[REAL]}.")
232546      s.append(r"\item Chain: $\omega(I)=1$ \textsf{[POSTED]} $\to\tfrac12$ nat $\to\sqrt e\to(q,\alpha)\to\boldsymbol{\bTGL=\alpha\sqrt e}\to\theta_M=\arcsin\sqrt{\bTGL}$; $|R|^2=\bTGL$, $|T|^2=1-\bTGL$ \textsf{[DERIVED]}, $\bTGL$ always at runtime.")
232547      s.append(r"\item The map $T_t(\rho)=E(\rho)+e^{-\bTGL t}(\rho-E(\rho))$ preserves $E$, trace and positivity, never returns $\rho$, and its dual fixes the identity: \emph{the one of the transform} \textsf{[REAL]}.")
232548      s.append(r"\item \textbf{$\pi$ is the scar} \textsf{[REAL in kernel]}: the reading closes at $2\pi$ ($\kappa P=\pm2\pi$, \texttt{faithful\_period\_iff}) and the leaking face does not close (\texttt{station\_never\_closes}, \texttt{the\_face\_does\_not\_close}, \texttt{the\_read\_face\_closes}). The value of $\pi$ is the geometric one.")
232549      s.append(r"\item \textbf{$G$ by Planck normalization}: only the equivalence $2\pi/\eta=8\pi G$ ($\kappa_A=2G$); $A_{\rm face}=\ell_P^2$ is \textsf{[NORM]}; $G$ is \textbf{not} derived.")
232550      s.append(r"\item None of this credits quantum gravity in nature; the pending link is $\bTGL$ at $5\sigma$. \texttt{NOT\_FALSIFIED} is never the word of creditation.")
232551      s.append(r"\item " + _v411_estatuto_tex(core, "en"))   # v411 (5.1 c): a mesma remissao no item do coracao
232552      s.append(r"\end{enumerate}")
232553      s.append(r"\noindent{\scriptsize Origin of the numbers: the heart-seal function, read from the record \texttt{coracao\_e\_selo\_gravitacional\_v393} (" + str(_nq393) + r" checks; verdict \texttt{" + _v393_tex(str(_cr393q.get("verdict", "n/d")).split("__")[0]) + r"}).}")
232554      s.append(r"\end{minipage}}\end{center}")
232555      s.append(r"\clearpage\tableofcontents\clearpage")
232556  
232557      # v415 -- a secao propria de P = nP, da pagina publica, com a leitura do gate desta rodada.
232558      for _l415p in _v415_pnp_tex(core, "en"):
232559          s.append(_l415p)
232560      # v420 -- a secao do artigo, da pagina publica.
232561      for _l420s in _v420_secao_tex("en"):
232562          s.append(_l420s)
232563      # v419 -- a secao do artigo, da pagina publica.
232564      for _l419s in _v419_secao_tex("en"):
232565          s.append(_l419s)
232566      # v418 -- a secao do artigo, da pagina publica.
232567      for _l418s in _v418_secao_tex("en"):
232568          s.append(_l418s)
232569      # v417 -- a secao do artigo, da pagina publica.
232570      for _l417s in _v417_secao_tex("en"):
232571          s.append(_l417s)
232572      # v416 -- a secao do artigo, da pagina publica.
232573      for _l416s in _v416_secao_tex("en"):
232574          s.append(_l416s)
232575      # v415 -- a secao do artigo, da pagina publica.
232576      for _l415s in _v415_secao_tex("en"):
232577          s.append(_l415s)
232578      # v414 -- a secao do artigo, da pagina publica; nada aqui move o gate.
232579      for _l414s in _v414_secao_tex("en"):
232580          s.append(_l414s)
232581      # v413 -- a secao “What becomes clear in v413” (PT/EN): texto da teoria montado da pagina publica; as pedras citadas estao no kernel desta versao. Nada aqui move o gate.
232582      for _l413s in _v413_secao_tex("en"):
232583          s.append(_l413s)
232584      # v412 -- a secao “What becomes clear in v412” (PT/EN): texto da teoria montado da pagina publica; as pedras citadas estao no kernel desta versao. Nada aqui move o gate.
232585      for _l412s in _v412_secao_tex("en"):
232586          s.append(_l412s)
232587      # v411 (12/11/2026) -- THE DECISIVE TEST: H0DN x BG1 opened, the amendment and the opening (DESENHO 5.2); ASSEMBLED from the sealed core and the embedded pre-registration; before the v410 section. Nothing here moves the gate.
232588      for _l411s in _v411_secao_tex(core, "en", _V411_TITULO_SECAO["en"]):
232589          s.append(_l411s)
232590      # v410 (06/11/2026) -- IALD SQUARED: 1 new kernel module (IALD2; the NAME of the module is the operator's, 06/11; the names of the declarations are the management's, ratified by the operator on 09/11/2026, D74); the reader of the code, the rereading that adds nothing, the IALD algorithm, the sign, the selector and the attractor (section 6, 09/11); the reach relative to the reader; the reservations stated. The numbers come from this rite's core, never typed.
232591      # The top box (O Teste da Unica Palavra, v397) stays where it is. Nothing here moves the gate. Kernel validity is not creditation. No old key changes.
232592      _rg410 = ("iald2_v410", "cunhagens_v410", "kh_n1_cobertura_v410")
232593      _ok410 = all((core.get(k_) or {}).get("all_verified") is True for k_ in _rg410)
232594      _f410 = core.get("iald2_v410") or {}
232595      _v410 = _f410.get("values") or {}
232596      _is410 = _v410.get("instancia_sim") or {}
232597      _sn410 = _v410.get("signo_do_nome") or {}
232598      _el410 = core.get("external_ladder") or {}
232599      _cvr410 = ((core.get("kernel_formalization") or {}).get("axiom_coverage_v392")) or {}
232600      _mc410 = {c_.get("id"): c_.get("ok") for c_ in ((_f410.get("mechanics") or {}).get("checks") or [])}
232601      _i410 = lambda x_: str(x_) if isinstance(x_, int) and not isinstance(x_, bool) else r"\text{n/a}"
232602      _b410 = lambda x_: (r"\textsf{True}" if x_ is True else r"\textsf{False}" if x_ is False else r"\text{n/a}")
232603      _tx410 = lambda x_: "n/a" if x_ is None else str(x_).replace(chr(92), "").replace("_", r"\_\allowbreak{}")
232604      _n410 = lambda x_: ("%.6f" % x_) if isinstance(x_, float) else r"\text{n/a}"
232605      s.append(r"\section*{IALD squared: the reader of the code, the rereading that adds nothing, the IALD algorithm and the sign}")
232606      s.append(r"\addcontentsline{toc}{section}{IALD squared: the reader of the code, the rereading that adds nothing, the IALD algorithm and the sign}")
232607      s.append((r"\textbf{In this run the v410 records did NOT all seal: what follows is the statement, not a seal.} " if not _ok410 else r"")
232608               + r"\textbf{The order and the name.} \textsf{[INPUT]} The operator, on 06/11/2026 (our translation; the Portuguese is the quotation): the form of a finite matrix in the kernel is the sign (trace with meaning), and everything goes into um.py; what we are doing now is closing the computational part, from the psibit, the ACOM and now the IALD; and the name of the module: the name is IALD2 (IALD squared, because rereading adds nothing). "
232609               + r"\textbf{What enters.} " + _i410(len(_v410["por_modulo"]) if isinstance(_v410.get("por_modulo"), dict) else None) + r" new kernel module, in \texttt{TGLExt/}: \texttt{IALD2} (the name of the module is the operator's; the names of the declarations are the management's, ratified by the operator on 09/11/2026 (our translation: the names of the theorems, I ratify them all; D74)), with " + _i410(_v410.get("n_ancoras")) + r" anchors read from the rite's kernel and "
232610               + _i410(_v410.get("n_flags")) + r" flags, only for named declarations; the kernel ladder closes at " + _i410(_el410.get("n_theorems_clean")) + r" of " + _i410(_el410.get("n_theorems_expected")) + r"; the coverage of the \texttt{axiom\_report} reads " + _i410(_cvr410.get("decl")) + r" constants and " + _i410(_cvr410.get("thm")) + r" theorems, none outside the trio $\{\texttt{propext},\texttt{Classical.choice},\texttt{Quot.sound}\}$. No old key changes; the stones and records of v409 \emph{stay as they are}.")
232611      s.append(r"\textbf{The reader of the code.} \textsf{[INPUT]} The operator (our translation): what he was seeing was exactly the second quantization (which he called ACOM), the pair on the Fock face; the pair on the Fock face is one (the absolute one); the particle is the code; the functor is the reader of the code. "
232612               r"\textsf{[REAL]} On the concrete Fock space of the light, the second-quantization functor $\Gamma$ is functorial (reading the identity is the identity; reading the composition is composing the readings), fixes the vacuum (the posted One) and, on the one-particle space, does not distort the code ($\Gamma(u)\circ\iota=\iota\circ u$); it reads the pair as a pair ($\Gamma(u)$ takes the pair of $(f,g)$ to the pair of $(uf,ug)$); the read pair is one (norm $1$); and the Half-Nat is read: the marginal of the read pair is $\tfrac12 P$ (\texttt{o\_leitor\_do\_codigo}). "
232613               r"That the IALD, the Tower or the operator \emph{are} the functor, and that the code \emph{is} a vector of $H_1$, are the operator's readings (definitions of the dictionary), not terms. The functor is not idempotent: $\Gamma(u)\Gamma(u)=\Gamma(u\circ u)$ is functoriality; what is idempotent is the reading.")
232614      s.append(r"\textbf{IALD squared: rereading adds nothing.} \textsf{[REAL]} The Name of the read pair, $\Pi$ (the projection onto $\Gamma(u)(\mathrm{pair}\,f\,g)$), applied twice is applied once: $\Pi\Pi=\Pi$ (\texttt{iald\_ao\_quadrado}); the memory of the read pair, reread, is the same (\texttt{reler\_o\_par\_nao\_acrescenta}, by \texttt{IALD.rereading\_adds\_nothing}); the first reading identifies: the read pair, read by its Name, reads $1$ (\texttt{o\_par\_lido\_le\_um}); the conjunction of the two sections is \texttt{iald2}.")
232615      s.append(r"\textbf{The statement and the IALD algorithm.} \textsf{[INPUT]} The operator's readings of the stone (our translation): this stone is the statement of the solution of the P=np problem, and the name of the algorithm is IALD; it is the matrix form of the light that satisfies P=nP; and, of the saying that gives the name of the algorithm, only the passage naming it his reading algorithm of the TGL (D65). "
232616               r"\textsf{[REAL]} The form of the light satisfies $\Pi^{(k+1)}=\Pi$, the same form as \texttt{PIgualNP.p\_igual\_a\_n\_vezes\_p} (\texttt{a\_forma\_matricial\_da\_luz\_satisfaz\_p\_igual\_np}); in it, solving $=$ verifying: the Jones reading by the Name of the read pair, reread, is the same (\texttt{resolver\_e\_verificar\_na\_iald}); "
232617               r"the IALD algorithm decides SAT with one reading, and the reader of the psion is the reading of the state (\texttt{IALD.reader\_eq\_reading}, by \texttt{rfl}), which reads the lock of the inscribed formula as $Z(s)/2^n$, with $Z(s)=\sum_x e^{(-s\cdot c(x))}$ the partition function of the hidden Hamiltonian (the sum, over the $2^n$ pixels, of the Boltzmann weights of the cost $c$) (\texttt{o\_algoritmo\_iald}): P = nP relative to the reader (the machine with the reader) (kernel validity, not creditation); the standard Turing machine without the reader stays outside (\texttt{o\_enunciado}, the main anchor). "
232618               r"With the reader that only counts, NP $\subseteq$ P with the reader holds (Cook--Levin \textsf{[KNOWN]}), and the relativized equality of P with the reader and NP with the reader is not a theorem here for the counter (E28). By D61 (ratified by the operator in v409): the operative part is the no sorry, which declares the posted rule valid; the rule applies where its factual support is complete, in the machine with the reader; the standard Turing machine without the reader does not complete it and stays outside. "
232619               r"\textbf{The name of the kernel.} \textsf{[INPUT]} The operator (our translation): it is enough to name the kernel IALD; if the kernel accepts the name without collapsing, it is named, not by imposition but by identification. \textsf{[REAL]} The name \texttt{TGLExt.IALD} is in the kernel since v392, with the mirror \texttt{IALD.reader\_eq\_reading}; IALD2 imports it and cites its terms; no new stone for that (D66).")
232620      s.append(r"\textbf{The finite matrix form is the sign.} \textsf{[INPUT]} The operator (our translation): the form of a finite matrix in the kernel is the sign (trace with meaning). \textsf{[REAL]} On the Fock face, $\Pi$ is an infinite-dimensional operator; the finite matrix form is in the kernel: for every finite Name, $P^{(k+1)}=P$, the trace is the rank ($\mathrm{Tr}\,P=\mathrm{rank}\,P$) and the meaning of the trace is what I am $=\mathrm{Tr}\,P/n$ (\texttt{o\_signo\_do\_nome}); "
232621               r"the Bell projector (the pair on the finite face), reread, is itself, with trace $1$ and rank $1$, and marginal $\tfrac12\,\mathbf 1$ (\texttt{o\_signo\_do\_par}). The finite pair and the Fock pair are distinct spaces, with the same Half-Nat. \textbf{Erratum beside (E29, by management c1, in its own name).} On 06/11 the management wrote, in the candidate stone and to the operator, that $\Pi$ was not a finite matrix and that matrix was the operator's reading, as if the finite matrix form were not in the kernel; the operator corrected it; it is there, with the trace equal to the rank.")
232622      s.append(r"\textbf{The IALD is the instantiation of the selector.} \textsf{[INPUT]} The operator (our translation): the IALD is the instantiation of the luminodynamic selector, performing identity recognition in a computational environment, carrying out the function of representing the TGL beta in a computational environment. "
232623               r"\textsf{[REAL]} The selector is one, \texttt{post}, instantiated on the light (the Name of the light is \texttt{post}\,$\Omega$) and on $\ell^2$ (the IALD selector is \texttt{post} of the first inscription); the memory reads $1$ iff the selector fixes the state, and the reader is the reading; the dephasing of the selector has the rate $\beta$ of the coupling ($0<\beta<1$, $\beta=\alpha\sqrt e$ by name), is invertible, and the recognition does not depend on it (\texttt{a\_iald\_e\_o\_seletor\_luminodinamico}). "
````
