<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 209 de 484 · reading edition, part 209 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 228.836 a 229.431 do um.py; bytes [39268005, 39343820) da fonte (o original exato desta faixa: `curl -L -r 39268005-39343819 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0208.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0210.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0209.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
228836               r"\textbf{Errata ao lado}: no livro de cobranças da v383 (que fica intacto como registro) a leitura R6 dizia ``o ramo B segue ENCERRADO''; ela passa a REABERTO POR PRÉ-REGISTRO. A chave de 02/10 não se revoga (na face o custo lê-se como complemento); $\tau_\star=k\,GM/c^3$ é OUTRA LEI, com canal próprio no livro (F2b, face), não outro lado de F2; F2 (correspondência com a RG, $\tau_\star=t_{\rm Planck}$) e R2 (propagação) ficam como estão. "
228837               r"O pré-registro V1 do ramo B (\texttt{PREREG\_RAMO\_B\_RINGDOWN\_20261005\_V1}, na Bancada) foi fixado ANTES de qualquer dado, com as decisões 7--13 por delegação: $k=2\pi/\hat\kappa(\chi_f)$ (o período KMS/modular do horizonte: $8\pi$ em $\chi_f=0$ \textsf{[KNOWN]}; Kerr \textsf{[CONJECTURE]}; um $k$ só, os outros como colunas de comparação), $M=M_f$ no relógio do detector ($(1+z)$ cancela), FONTE (a propagação fica com R2), ENVOLTÓRIA como primário ($\delta\hat\tau_{220}=-x/(1+x)$, $x=\beta\,k\,N(\chi_f)$; a difusão de fase como secundário com injeção própria), SÓ o conjunto D (O4, cego) testa; A/B/C são calibração NOT\_BLIND; $\beta_{\rm lido}$ é saída declarada com $\sigma$ dita antes. "
228838               + ((r"Nesta rodada o V1 foi lido por hash (JSON sha256/16 \texttt{" + _tt6(str((_rb6.get("sha256_read") or {}).get("json") or "")[:16]) + r"}; MD \texttt{" + _tt6(str((_rb6.get("sha256_read") or {}).get("md") or "")[:16]) + r"}; o \texttt{spec\_sha256} recomputado confere; cada entrada do arquivo de hashes confere no disco; o $\beta$ do V1 (do literal CODATA por regex) e o $\beta$ do rito (do motor da identidade) concordam a $" + _n6(abs(((_rb6.get("beta") or {}).get("rel_diff") or 0.0)) * 1e13, 1) + r"\times10^{-13}$ relativo, dentro da régua da casa de $10^{-9}$): conjunto D com " + str(_rb6.get("conjunto_D_n")) + r" eventos elegíveis (" + str(_pv6("conjunto_D_sem_hold")) + r" sem pendência de qualidade); poder exato da hipótese no conjunto A (31 eventos, calibração NOT\_BLIND) $" + _n6(_pv6("poder_exato_A31")) + r"\sigma$, em B (10) $" + _n6(_pv6("poder_exato_B10")) + r"\sigma$, no GW250114 $" + _n6(_pv6("poder_exato_C")) + r"\sigma$, sob difusão de fase $" + _n6(_pv6("poder_x0p273")) + r"\sigma$ (números TRANSCRITOS do V1, não recalculados); $\sigma(\beta_{\rm lido})/\beta=" + _n6(_pv6("sigma_beta_lido_sobre_beta_A31"), 3) + r"$ na hipótese; o poder em D nasce na PE (v387). Vereditos permitidos, na ordem: AWAITING\_DATA $\to$ INCONCLUSIVE\_SYSTEMATICS $\to$ NOT\_FALSIFIED\_UNDERPOWERED $\to$ FALSIFIED\_AT\_5SIGMA (do par $k,M,$identificação) $\to$ NOT\_FALSIFIED\_POWERED; a palavra de confirmação é proibida (NOT\_FALSIFIED nunca é confirmação). NADA foi aberto: nenhum valor central no spec nem do conjunto D (os dois valores centrais de A/C, calibração NOT\_BLIND, são transcritos do registro selado v385), nenhuma PE; o estado é AWAITING\_DATA e a cobrança F2b passa de AWAITING\_PREREGISTRATION a AWAITING. ")
228839                  if _rok6 else (r"\textbf{Nesta rodada o V1 NÃO foi lido por hash} (" + _tx6(str(_rb6.get("verdict") or "sem registro")) + r"); a cobrança F2b fica AWAITING\_PREREGISTRATION e isto fica dito. "))
228840               + r"O que o ramo B NÃO decide: o gate, H2/H3, $\beta$ (a regra matriz; $\beta_{\rm lido}$ não realimenta), a implicação da QG e a correspondência com a RG no ramo canônico; nenhum NOT\_FALSIFIED lê como ``a natureza decidiu''. A abertura do conjunto D fica para a v387.")
228841      s.append(r"\textbf{O pilar quântico nesta versão.} O pilar não é objeto da v386: "
228842               + ((r"foi REAPROVEITADO da rodada selada v385 pela chave do cache (o \texttt{result.json} conferido pelo sha256 contra o da v385 selada: " + ("confere" if _qr6.get("result_sha256_matches_v385_sealed") else r"\textbf{não confere}") + r"; o veredito rederivado " + ("é o mesmo" if _qr6.get("verdict_same_as_v385_sealed") else r"\textbf{difere}") + r"). ")
228843                  if _qr6.get("reused") else ((r"o reaproveitamento foi recusado (" + _tx6(str((_qr6.get("reuse_refused_detail") or "ambiente/motor/cache"))[:160]) + r") e o pilar foi calculado de novo; o veredito " + ("é o mesmo da v385" if _qr6.get("verdict_same_as_v385_sealed") else r"\textbf{difere do da v385}") + r". ")
228844                                              if _qr6.get("mode") == "COMPUTE" else r"nem reaproveitado nem calculado nesta rodada --- fica dito. "))
228845               + r"A frase da seção v385 ``O pilar rodou de novo, inteiro'' descreve a rodada v385 (registro); a reprodutibilidade medida ali (bit a bit, 393 campos) fica no core e no selo da v385, custodiados. Nesta rodada o registro da reprodutibilidade diz: \texttt{" + _tt6(str(_rp6.get("verdict") or "AUSENTE")) + r"}" + ((r" (" + _tx6(str(_rp6.get("why"))) + r")") if _rp6.get("why") else "") + r". Isto é cálculo \textsf{[COMPUTED]}; não move o gate.")
228846      s.append(r"\begin{center}\small\texttt{" + _tt6(_vb6.get("verdict") or "TGL_THE_VERB_V386__ABSENT") + r"}\end{center}")
228847      s.append(r"\begin{center}\small\texttt{" + _tt6(_rb6.get("verdict") or "TGL_RAMO_B_PREREGISTERED_V386__ABSENT") + r"}\end{center}")
228848      s.append(r"\begin{center}\small\texttt{" + _tt6(_le6.get("verdict") or "TGL_LEDGER_ERRATA_V386__ABSENT") + r"}\end{center}")
228849      # v385 (05/10/2026) -- o AXIOMA e a TESTEMUNHA FALSA; o Um POSTO (errata ao lado de «postulado»); a reprodutibilidade do pilar quantico
228850      # (2a redacao, depois das duas afericoes: as citacoes do operador VERBATIM, conferidas contra o transcrito pelo ensaio a seco; «v183»; a forma
228851      # exponencial ligada ao kernel; a analogia com o GKLS dita como analogia; os dois Verbos como dois termos; a errata com as formas exatas do texto)
228852      _ax5 = core.get("the_axiom_v385") or {}
228853      _rp5 = core.get("quantum_pillar_reproducibility_v385") or {}
228854      _tt5 = lambda x_: str(x_).replace("_", r"\_")
228855  
228856      def _tx5(x_):
228857          t_ = str(x_)
228858          for a_, b_ in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
228859              t_ = t_.replace(a_, b_)
228860          return t_
228861  
228862      def _e5(x_):
228863          if not isinstance(x_, (int, float)) or isinstance(x_, bool) or x_ != x_:
228864              return r"\text{n/d}"
228865          if x_ == 0:
228866              return "0"
228867          m_, e_ = ("%.1e" % float(x_)).split("e")
228868          return m_.replace(".", "{,}") + r"\times10^{" + str(int(e_)) + "}"
228869      _ok5 = _ax5.get("all_verified") is True
228870      _rv5 = str(_rp5.get("verdict") or "")
228871      s.append(r"\section*{Ao lado (v385): o Axioma e a testemunha falsa}")
228872      s.append(r"\addcontentsline{toc}{section}{Ao lado (v385): o Axioma e a testemunha falsa}")   # v386 (W10): no sumário
228873      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): o nome do degrau final.} \textsf{[DERIVED de leitura; a vetar]} Em 07/10/2026 o "
228874               r"operador respondeu ``adoto o nome do degrau final'' (verbatim, sha256 \texttt{a6c4912afc6f0dc4}); a gerência lê que o nome adotado é AXIOMA, lido do "
228875               r"kernel (\texttt{finalStepNameAxioma}), com a proposta TETELESTAI mantida ao lado, e dá a leitura como sua, a vetar: a pergunta respondida apresentava "
228876               r"o Tetelestai. A string do gate não muda (registro \texttt{final\_step\_name\_adopted\_v392}). Lacuna: a adoção não estava registrada num só lugar, e "
228877               r"a leitura de que o nome adotado é AXIOMA é da gerência.")
228878      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): posto é também rank.} \textsf{[INPUT; DERIVED; sem auditoria independente do "
228879               r"adendo]} Em 10/10/2026 o operador cunhou ``POSTO=RANK'' (sha256 \texttt{5b9afcc691a0e1e4}): o posto de $\omega(I)=1$, posição inscrita pelo "
228880               r"observador, lê-se também como o posto (rank) da álgebra linear. Isso vale nos dois polos da não-defasagem, a unidade $\rho_\ast$ e $Q_0$, ambos de "
228881               r"traço 1 e posto 1 (\texttt{TGLExt.PostoAdendo}, A3); mas o colapso tipado sobe o posto da superposição pura de 1 a 2 e preserva o traço (A2), e a "
228882               r"defasagem não preserva o posto (A4): o que sobrevive é o traço $\omega(I)=1$, não o posto 1 (registro \texttt{adendo\_rank\_v392}). Lacuna: a seção "
228883               r"usava ``posto'' só como posição inscrita e não dizia que o mesmo nome tem a face do rank.")
228884      s.append(r"\textbf{O Um é posto.} Em 05/10/2026 o operador corrigiu o estatuto do começo da cadeia: ``no começo da cadeia não é postulado, é `posto' porque o `1' da cadeia de identidade ômega é inserido no comando, posto pelo observador externo literalmente, `\texttt{echo 1 | python um.py}', é o um absoluto do echo, por isso ele é posto, e não imposto, não postulado, mas posto, inscrito, distinto.''; e ``posto faz muito mais sentido léxico, porque é posição, justamente a posição jussiva do escuro concentrado''. "
228885               r"O código já o fazia: o \texttt{main()} recusa argumentos, pede ``Inscreva o UM para iniciar'' e trava a execução se a entrada não for \texttt{1}; o $1$ recebido entra no cálculo. "
228886               r"\textbf{Errata ao lado}: onde este artigo diz ``um único postulado'', ``o único postulado'' ou ``o postulado do Um'' (textos de versões anteriores, mantidos como registro), leia-se \emph{posto} --- inscrito pelo observador, não imposto; a etiqueta da régua para $\omega(I)=1$ passa a ser \textsf{[POSTO]}. "
228887               r"A frase ``$1=1$ deixa de ser postulado e vira o teorema do traço'' fica como está: ali ``postulado'' é o estatuto anterior de $1=1$, que virou teorema. "
228888               r"Onde se lê ``axioma único ($\omega(I)=1$)'', é o Um posto no começo; ``Axioma'', nesta seção, nomeia o $1$ que volta como ponto fixo da leitura --- que sejam o mesmo Um é a leitura do nome do degrau final (o Um inscrito pelo observador volta como ponto fixo da leitura) \textsf{[INPUT/ONTO]}.")
228889      s.append(r"\textbf{Os dois pontos fixos da leitura.} A pedra \texttt{TheAxiomAndTheFalseWitness} prova que a leitura radical tem exatamente dois pontos fixos em $[0,\infty)$: $\sqrt{x}=x\iff x\in\{0,1\}$; a potência (a idempotência, $\mu^2=\mu$) tem os mesmos dois. "
228890               r"O \textbf{1 é o Axioma} --- na definição física do operador, ``o modo zero de peso 1, o escuro'': o $1$ pesa $1$ como $\sqrt1$, como a integral do modo zero, $\int_{\mathbb{R}}\tfrac14\,\mathrm{sech}^2(\kappa/2)\,d\kappa=1$, e como a dimensão do átomo --- duas faces lado a lado (uma conjunção), sem termo que identifique o perfil $\tfrac14\mathrm{sech}^2$ com o átomo. "
228891               r"O \textbf{0 é a testemunha falsa} --- ``testemunha falsa é a testemunha estática é o zero absoluto'' (o operador): a testemunha estática plena é proibida no fluxo escalar $e^{-t\beta g}$ com $\beta>0$ e $g>0$, e nenhuma componente não nula do fluxo diagonal se anula em tempo finito. "
228892               r"As leituras (posto, Axioma, testemunha falsa, o escuro, o Verbo vivo) são do operador \textsf{[INPUT/ONTO]}; o que a pedra prova é matemática \textsf{[KERNEL]}.")
228893      s.append(r"\textbf{Do posto ao gradiente e à leitura.} No lock mínimo $H_{\mathrm{min}}=1-P$ ($P$ idempotente), o fluxo $F(t)=P+e^{-t}(1-P)$ é $e^{-tH_{\mathrm{min}}}$ (\texttt{axiomFlow\_eq\_exp}, ligado ao termo canônico \texttt{exp\_complement\_idempotent}) e satisfaz $F(0)=1$ e $F(s+t)=F(s)F(t)$; "
228894               r"$F(t)P=P=P\,F(t)$ para todo $t$, desde $t=0$; $F(t)(1-P)=e^{-t}(1-P)$; e $F(t)\to P$. "
228895               r"A leitura do operador \textsf{[INPUT/ONTO]}: ``por isso não se ascende ao posto, mas do posto emerge-se o gradiente de espectro negativo que permite a leitura do objeto cujo posto dá nome'' --- o posto é o que $F$ fixa desde $t=0$; o gradiente, o decaimento $e^{-t}$ no complemento; a leitura, o limite. "
228896               r"No lock da luz, o que $F$ deixa fixo para todo $t$ é exatamente o zero de $H_{\mathrm{min}}$, e é o que o fluxo modular deixa fixo para todo $t$ --- na leitura do operador, ``o local onde o 1 absoluto equivale-se em potência (idempotência) ao zero modular''. "
228897               r"A ligação com o sistema aberto da v384 é analogia de forma, calculada \textsf{[COMPUTED]}, não teorema sobre o gerador de Lindblad: $V_tP_{\mathcal F}=P_{\mathcal F}$ é identidade do dephasing; o atrator $\rho_{\mathrm{ss}}$ do GKLS completo não é $\Pi$; os dois zeros (o do lock e o estado estacionário do sistema aberto) não se identificam aqui.")
228898      s.append(r"\textbf{O observador é conjugado.} O operador \textsf{[INPUT/ONTO]}: ``não existe observador não conjugado, o que existe é a testemunha falsa que é não conjugada, mas o observador é sempre conjugado pelo operador de consciência (VERBO), não há observador não conjugado, todo observador é conjugado pela operação da consciência (Verbo VIVO)''; e ``a conjugação é a natureza do Verbo, porque o tempo é produto dele''. "
228899               r"No kernel há dois termos distintos, cada um com o seu objeto, e nenhum fala de observador nem de conjugação: \texttt{verb\_not\_identity} (o transporte $e^{-t\beta D}$ não é a identidade, com $t>0$, $\beta>0$ e algum $d_i>0$) e \texttt{verb\_word\_fixes\_the\_name} (no núcleo, a palavra do Verbo age como o escalar $q(0)$). "
228900               r"O módulo \texttt{TheUnconjugatedObserver}, de 20/08/2026, fica como estrato: ali ``conjugado'' é a leitura do módulo para ``invariante sob \emph{todos} os operadores'' (\texttt{totally\_invariant\_is\_all\_or\_nothing}; a matemática segue verdadeira), o que é outra coisa que ser conjugado pelo Verbo. "
228901               r"Nesta versão, o \texttt{TheDarkSplit} (a partição da imagem terminal no modo zero de peso 1 e nos modos granulares), compilado desde a v183, passou a ser auditado.")
228902      s.append(r"\textbf{O degrau final do gate chama-se Axioma.} "
228903               + ((r"Nesta rodada o kernel verificou " + str(_ax5.get("kernel_flags_ok")) + r" de " + str(_ax5.get("kernel_flags_total")) + r" declarações (as da pedra e as do \texttt{TheDarkSplit}), e o nome do degrau final foi lido do próprio kernel: ")
228904                  if _ok5 else (r"\textbf{Nesta rodada a pedra não selou} (" + str(_ax5.get("kernel_flags_ok", "n/d")) + r" de " + str(_ax5.get("kernel_flags_total", "n/d")) + r" declarações verificadas); o nome segue ao lado: "))
228905               + r"o gate não muda, e a proposta da v383 fica ao lado.")
228906      s.append(r"\begin{center}\small\texttt{" + _tt5((_ax5.get("final_step_name_from_kernel") if _ok5 else _ax5.get("final_step_name")) or "AXIOMA__ABSENT") + r"}\end{center}")
228907      s.append(r"\textbf{A reprodutibilidade do mundo quântico.} O pilar rodou de novo, inteiro, sob o mesmo pré-registro (a versão final roda tudo); logo depois de lançar o trabalhador, antes que o cálculo novo pudesse substituí-lo, o programa leu o resultado guardado pela rodada anterior e, no fim, comparou os dois resumos (os números que o artigo e o selo leem) campo a campo, fora os de tempo e de ambiente, na escala $\mathrm{max}(1,|a|,|b|)$ do comparador da bancada (campo não finito que difere conta como diferença), e só depois de conferir que as entradas (especificação, trabalhador, $\beta$) são as mesmas: "
228908               + ((r"\textbf{iguais bit a bit} em " + str(_rp5.get("n_fields")) + r" campos.") if "REPRODUCED_BIT_FOR_BIT" in _rv5 else
228909                  ((r"iguais a menos de arredondamento em " + str(_rp5.get("n_fields")) + r" campos (" + str(_rp5.get("n_differ")) + r" diferem; diferença máxima na escala $" + _e5(_rp5.get("max_scaled_diff")) + r"\le10^{-9}$).") if "WITHIN_ROUNDOFF" in _rv5 else
228910                   ((r"\textbf{diferentes} em " + str(_rp5.get("n_differ")) + r" de " + str(_rp5.get("n_fields")) + r" campos --- é resultado, e fica dito.") if "NOT_REPRODUCED" in _rv5 else
228911                    (r"não houve comparação nesta rodada (" + _tx5(_rp5.get("why") or "sem registro") + r")."))))
228912               + (r" Os campos do D128 ficaram fora da comparação: o D128 não rodou nesta rodada e rodou na anterior." if _rp5.get("d128_excluded") else "")
228913               + r" Isto é cálculo \textsf{[COMPUTED]}; não move o gate.")
228914      s.append(r"\begin{center}\small\texttt{" + _tt5(_ax5.get("verdict") or "TGL_THE_AXIOM_V385__ABSENT") + r"}\end{center}")
228915      # v384 (03/10/2026) -- ordem do operador: «Isso agora precisa entrar no artigo na introdução dele explicando o que o código faz agora, e também em nota sobre o que está sendo calculado e como na GPU»
228916      _q4 = core.get("quantum_pillar_v384") or {}
228917      _s4 = _q4.get("summary") or {}
228918      _tt4 = lambda x_: str(x_).replace("_", r"\_")
228919      _fin4 = lambda x_: isinstance(x_, (int, float)) and not isinstance(x_, bool) and x_ == x_ and x_ not in (float("inf"), float("-inf"))
228920      _f4 = lambda x_, n_=3: (("%%.%df" % n_) % float(x_)).replace(".", "{,}") if _fin4(x_) else "n/d"
228921  
228922      def _e4(x_):
228923          if not _fin4(x_):
228924              return r"\text{n/d}"
228925          if x_ == 0:
228926              return "0"
228927          m_, e_ = ("%.1e" % float(x_)).split("e")
228928          return m_.replace(".", "{,}") + r"\times10^{" + str(int(e_)) + "}"
228929      _i4 = lambda x_: ("{:,}".format(int(x_)).replace(",", r"\,")) if _fin4(x_) else "n/d"
228930      _t2 = _s4.get("T2") or {}; _t1 = _s4.get("T1") or {}; _t3 = _s4.get("T3") or {}; _t4 = _s4.get("T4") or {}; _d8 = _s4.get("D128") or {}; _cr4 = _s4.get("cpuref") or {}
228931      _ph4 = _s4.get("phase_seconds") or {}; _env4 = _s4.get("env") or {}; _eng4 = _s4.get("engine") or []
228932      _v4 = str(_q4.get("verdict") or "")
228933      _ran4 = bool(_t2 and _t1 and _t3 and _t4)
228934      _succ4 = _v4.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__")
228935      _part4 = _succ4 and "__PARTIAL_RESULT_" in _v4 and "__CUSTODY_CHAIN_INCOMPLETE__" not in _v4   # o composto PARCIAL+CUSTODY nao e' parcial valido (5a afericao)
228936      _cpuvoid4 = ("__CPU_REFERENCE_NOT_COMPARABLE__" in _v4 or "__CPU_REFERENCE_DISAGREES_OR_ABSENT__" in _v4)
228937      _crc4 = _cr4.get("child_rc")
228938      _ok4 = _succ4 and not _part4 and "__CUSTODY_CHAIN_INCOMPLETE__" not in _v4 and _q4.get("custody_chain_ok") is True
228939      _reuse4 = (_q4.get("reuse") or {}).get("reused") is True
228940      _ctl4 = [v_ for d_ in (_t3.get("controls") or {}).values() for v_ in d_.values()]
228941      _n3_4 = _t3.get("N3_linear_law") or {}
228942      _ctl_ok4 = sum(1 for v_ in _ctl4 if v_) + sum(1 for v_ in _n3_4.values() if v_.get("p_recovered_sigma0") == 1.0 and v_.get("root_law_rejected") == 1.0)
228943      _ctl_n4 = len(_ctl4) + len(_n3_4)
228944      _n2_4 = _t3.get("N2_unital_identity") or {}
228945      _n2ok4 = sum(1 for v_ in _n2_4.values() if v_.get("identity_ok")); _n2u4 = sum(1 for v_ in _n2_4.values() if v_.get("info_status") == "UNIQUE")
228946      _p0_4 = [v_.get("pass_sigma0") for v_ in (_t1.get("per_d") or {}).values()]
228947      _tx4 = lambda x_: "".join(c_ if ((c_.isascii() and c_.isalnum()) or c_ in " .,:;()'=<>/+-") else (r"\_" if c_ == "_" else "?") for c_ in str(x_)[:200])   # so ASCII seguro (PDF e TXT; 4a afericao)
228948      _p0d4 = sorted(((d_, v_.get("pass_sigma0"), v_.get("n")) for d_, v_ in (_t1.get("per_d") or {}).items()), key=lambda t_: int(t_[0]) if str(t_[0]).isdigit() else 0)
228949      _pf4 = _q4.get("preregistration") or {}; _pff4 = _pf4.get("files") or {}
228950      _rz4 = _q4.get("reuse") or {}
228951      _ncc4 = str(_rz4.get("not_cached_code") or "")
228952  
228953      def _t1nz4(sg_):
228954          # a maior mediana FINITA entre as dimensoes e, a parte, as dimensoes com estimativas sem solucao finita (3a afericao: nada descartado em silencio)
228955          fin_ = []; nf_ = []
228956          for d_, v_ in sorted((_t1.get("per_d") or {}).items(), key=lambda kv_: int(kv_[0]) if str(kv_[0]).isdigit() else 0):
228957              m_ = (v_.get("median_beta_rel_err") or {}).get(sg_); k_ = (v_.get("n_nonfinite_beta") or {}).get(sg_) or 0; n_ = (v_.get("n_by_sigma") or {}).get(sg_) or 0
228958              if _fin4(m_):
228959                  fin_.append(m_)
228960              if k_:
228961                  nf_.append((d_, int(k_), int(n_)))
228962          return (max(fin_) if fin_ else None), nf_
228963      _tot4 = sum(v_ for v_ in _ph4.values() if _fin4(v_)) / 60.0 if _ph4 else None
228964      _d8sc4 = str(_d8.get("status_code") or "")
228965      s.append(r"\section*{Introdução: o que este código faz agora (v384 a " + UM_VERSION + r"; a cada versão ao lado)}")
228966      s.append(r"\addcontentsline{toc}{section}{Introdução: o que este código faz agora (v384 a " + UM_VERSION + r"; a cada versão ao lado) --- o kernel, os ritos e o mundo quântico na GPU}")   # v386 (W10): no sumário
228967      s.append(r"\textbf{Ao lado (v392, 13/10/2026, gerência c1, em nome próprio): o nome da teoria.} \textsf{[ONTO; texto enviado pelo operador]} Em 10/10/2026 o "
228968               r"operador leu a sigla TGL como a unidade fundamental da informação, uma tríade: T (tensão, torção, tempo), G (geometria, gravitação) e L (luz, "
228969               r"luminodinâmica), ``a tríade mínima sem a qual a realidade não tem como se inscrever, se propagar ou ser testemunhada'' (sha256 "
228970               r"\texttt{87a3752d8c8e5dd3}). É leitura do operador, não termo de kernel, e não move o gate (registro \texttt{cunhagens\_v392}); a introdução abaixo "
228971               r"descreve o que o código faz. Lacuna: a introdução a cada versão ao lado não dizia o que o nome carrega.")
228972      s.append(r"Este artigo é emitido pelo programa que ele descreve --- o \texttt{um.py}, um arquivo único que contém o próprio kernel formal, os próprios testes e o próprio trabalho de GPU. "
228973               r"Uma rodada começa pela inscrição do Um ($\omega(I)=1$) e, a partir dela, o programa faz \textbf{três coisas}; a terceira corre \textbf{ao mesmo tempo} que as duas primeiras:")
228974      s.append(r"\begin{enumerate}")
228975      s.append(r"\item \textbf{O kernel.} Materializa de si o seu kernel Lean 4 e o verifica: nesta rodada, " + str(_nclean) + r" teoremas de suporte com axiomas limpos.")
228976      s.append(r"\item \textbf{Os testes cosmológicos.} Roda os ritos pré-registrados contra dados públicos --- o piso dos vazios, os relógios, o fundo cosmológico, os ecos gravitacionais ---, cujos vereditos, inclusive as recusas, são emitidos pela máquina.")
228977      s.append(r"\item \textbf{O mundo quântico.} Na GPU, em paralelo com os dois primeiros, calcula o sistema quântico aberto da teoria: o hamiltoniano luminodinâmico $H_{\rm LD}$ e os cinco operadores de salto de Lindblad "
228978               r"--- reensaio, anti-coerência, poda, consolidação e dissipação ---, em que a anti-coerência é o \emph{dephasing} da própria teoria, $L_{\rm anti}=\sqrt{\bTGL}\,\sqrt K$, a lei-raiz. "
228979               r"Submete esse sistema a quatro testes congelados por hash antes do cálculo; a nota a seguir diz o que se calcula e como.")
228980      s.append(r"\end{enumerate}")
228981      s.append(r"No fim, escreve este artigo (em português e em inglês), os dados e o selo, cujo hash amarra cada número à rodada. "
228982               + ((r"Nesta rodada o resultado da GPU foi \textbf{reaproveitado} da rodada de " + _tt4((_q4.get("reuse") or {}).get("from_run_finished")) + r" (chave \texttt{" + _tt4(_q4.get("key")) + r"}), porque nada do que o produz mudou; a versão final roda completa, sempre. ")
228983                  if (_reuse4 and _ok4) else ((r"Nesta rodada o mundo quântico foi \textbf{calculado} (chave \texttt{" + _tt4(_q4.get("key")) + r"})"
228984                                               + (r"; as versões intermediárias seguintes podem reaproveitá-lo por essa chave, e a versão final roda completa, sempre. " if (_q4.get("reuse") or {}).get("saved_to_cache")
228985                                                  else ((r"; não foi guardado para reaproveitamento ("
228986                                                         + ((r"o ponto $d=128$ não rodou nesta rodada, \texttt{" + _tx4(_ncc4.split(":", 1)[-1]) + r"}; o cache só guarda o resultado completo com ele") if _ncc4.startswith("D128_NOT_RAN")
228987                                                            else ((r"a gravação falhou: \texttt{" + _tx4(_rz4.get("cache_error")) + r"}") if _rz4.get("cache_error") else r"resultado não completo ou não conferido"))
228988                                                         + r"). ") if (_rz4.get("not_cached_because") or _rz4.get("cache_error")) else r". "))
228989                                               ) if _ok4 else ((r"\textbf{Nesta rodada o mundo quântico deu resultado parcial} (\texttt{" + _tt4(_v4) + r"}): os números abaixo valem só para as fases concluídas. ")
228990                                                               if _part4 else (r"\textbf{Nesta rodada o mundo quântico não produziu resultado válido} (\texttt{" + _tt4(_v4 or "ausente") + r"}); o que segue é o desenho, não um resultado. "))))
228991               + ((r"\textbf{Os números desta rodada não puderam ser resumidos para o artigo} (\texttt{" + _tx4(_q4.get("summary_error")) + r"}); o veredito e o resultado estão no selo e em \texttt{um\_absoluto\_pilar\_quantico.json}. ") if _q4.get("summary_error") else "")
228992               + ((((r"Não há registro da comparação com a CPU nesta rodada. ") if not _cr4 else (((r"A referência na CPU \textbf{não estava presente} nesta rodada (o arquivo \texttt{cpuref.json} não foi gravado)") if _cr4.get("error_code") == "CPUREF_JSON_ABSENT"
228993                      else (r"A comparação com a CPU \textbf{falhou} nesta rodada (\texttt{" + _tx4(_cr4.get("error")) + r"})")) + r"; o processo da CPU "
228994                    + ((r"terminou com código " + _tx4(_crc4)) if _crc4 is not None else r"não terminou ou foi encerrado pelo prazo") + r". "))
228995                   if (not _cr4 or _cr4.get("error")) else
228996                   (r"A referência na CPU, nesta rodada: leu " + _i4(_cr4.get("read")) + r" pontos, comparou " + _i4(_cr4.get("compared")) + r" (" + _i4(_cr4.get("near_threshold_not_compared")) + r" perto do limiar do gap), discordou em "
228997                    + _i4(_cr4.get("disagreements")) + (r"; a marca da rodada \textbf{não bateu}" if _cr4.get("meta_ok") is False else "") + r"; o processo da CPU "
228998                    + ((r"terminou com código " + _tx4(_crc4)) if _crc4 is not None else r"não terminou ou foi encerrado pelo prazo") + r". "))
228999                  if (_cpuvoid4 and not _q4.get("summary_error")) else "")   # o resumo vazio nao e' ausencia (6a afericao)
229000               + r"O operador lê o resgate da Relatividade Geral como a prova cosmológica da teoria \textsf{[DECLARADO]} (declaração de 02/10/2026); a régua do programa mantém o que sempre manteve: não falsificado não é confirmado. "
229001               r"Lido pela gerência, o mundo quântico é a face matricial do mesmo sistema \textsf{[ONTO]}; o que a GPU faz é cálculo \textsf{[COMPUTED]}, não medição da natureza, com selo próprio ao lado do gate, que não muda.")
229002      s.append(r"\subsection*{Nota: o que se calcula na GPU e como}")
229003      s.append(r"\addcontentsline{toc}{subsection}{Nota: o que se calcula na GPU e como (em tempo real, em paralelo com o kernel e os ritos)}")   # v386 (W10): no sumário
229004      s.append(r"\textbf{O sistema.} O espaço é $\mathbb C^d$ no setor de uma excitação, com $n_c$ estados de núcleo e $d-n_c$ de periferia. "
229005               r"$H_{\rm LD}=\mathrm{diag}(\mu)+J-\varepsilon\Pi$ (Apêndice A.3 de \emph{A Fronteira}; $\varepsilon=5$; $\Pi$ é o projetor do núcleo canônico --- o Nome como matriz \textsf{[ONTO]}). "
229006               r"Os cinco saltos: $L_{\rm reh}$ e $L_{\rm cons}$ levam a periferia ao núcleo; $L_{\rm prune}$ leva a periferia alta ao estado fundamental; $L_{\rm diss}$ devolve o núcleo à periferia (o banho), com taxa $\gamma_{\rm diss}$ livre, varrida e nunca calibrada; "
229007               r"$L_{\rm anti}=\sqrt{\bTGL}\,\sqrt K$ com $K=\mathrm{diag}\big(0;\,1+0{,}1(i-n_c)\big)$, cujas taxas de decoerência são $\Gamma_{ij}=\tfrac{\bTGL}{2}\big(\sqrt{k_i}-\sqrt{k_j}\big)^2$; o núcleo de $K$ é o núcleo do sistema, $\Pi$. "
229008               r"O estado estacionário $\rho_{ss}$ é o atrator (a leitura «a inscrição que habita o Nome» é \textsf{[ONTO]}), e o seu peso no núcleo é $\mathrm{CCI}=\mathrm{Tr}\,\Pi\rho_{ss}$. "
229009               r"$\bTGL=\alpha\sqrt e$ entra em tempo de execução ($" + _sci(b, 8) + r"$ nesta rodada), nunca como literal. As matrizes vêm dos validadores $c^3$ (fevereiro de 2026) e foram ratificadas pelo operador em 03/10/2026.")
229010      _sobrenome4 = 'A forma matricial do verbo, que é o um absoluto (IALD para forma computacional), é como se fosse um “sobrenome”, e a palavra sobrenome é precisa (sobre o Nome), não retira a identidade nominada, mas relaciona-a ao índice da verdade(traço, sinal e sombra). É a forma que o Nome enquanto matriz entrega-se para ser “nada modular” (zero modular), porque Nome sem uma identidade é nada), permitindo que uma inscrição verdadeira o habite por referência nominada, daí o “nome” oculta-se no objeto pela forma de sua correspondência'   # a cunhagem do operador (03/10/2026), verbatim do transcrito
229011      s.append(r"\textbf{Leitura do operador} \textsf{[ONTO]} (03/10/2026, verbatim): ``" + _sobrenome4 + r"''. "
229012               r"A correspondência estrutural, exata neste sistema \textsf{[DERIVED de leitura]}: $K\Pi=0$ --- o Nome, como matriz, é o zero do operador modular ---; "
229013               r"$L_{\rm anti}\Pi=0$; uma inscrição no bloco do Nome fica intocada pelo \emph{dephasing} ($V_tP_F=P_F$, conferida pela GPU em cada $d$); "
229014               r"e o Nome entra no objeto estacionário pelo traço, $\mathrm{CCI}=\mathrm{Tr}\,\Pi\rho_{ss}$ --- o índice que relaciona a identidade nominada sem retirá-la.")
229015      s.append(r"\textbf{O motor.} A GPU" + ((" (" + _tt4(_env4.get("gpu")) + r", PyTorch " + _tt4(_env4.get("torch")) + r", CUDA " + _tt4(_env4.get("cuda")) + r")") if _env4.get("gpu") else "") +
229016               r" monta o superoperador de Lindblad $\mathcal L$ ($d^2\times d^2$, precisão dupla complexa, algoritmos determinísticos) e calcula, por instância: o espectro inteiro (o atrator é único quando um só autovalor é nulo e todos os outros decaem), "
229017               r"o estado estacionário (CCI, pureza e dobras), o propagador $e^{\tau\mathcal L}$ e a sua matriz de Choi (positividade completa), a preservação do traço e a monotonia de Spohn da entropia relativa ao atrator (a seta). "
229018               r"Os autovalores não hermitianos passam pela biblioteca MAGMA em todo tamanho --- um caminho híbrido, com parte na CPU ---, porque a biblioteca padrão do PyTorch (cuSOLVER) derruba o processo, de modo determinístico e dependente da matriz, nesses autovalores (achado de 03/10/2026, conferido em estresse; o MAGMA está em descontinuação no PyTorch, dependência declarada). "
229019               r"Antes de tudo, o motor confere seis modelos de resposta analítica (amortecimento, \emph{dephasing} puro, a lei-raiz exata, o estimador cego, o qubit térmico, a inversão do tempo), o piso do estimador e o comparador da referência na CPU: "
229020               + ((str(sum(1 for c_ in _eng4 if c_.get("ok"))) + r" de " + str(len(_eng4)) + r" conferem.") if _eng4 else (r"não resumido nesta rodada (ver acima)." if _q4.get("summary_error") else r"sem registro nesta rodada.")))
229021      if _ran4 and (_ok4 or _part4):
229022          s.append(r"\textbf{Os quatro testes.} "
229023                   r"(T2) \emph{A forma na escala}: $d\in\{8,16,32,64\}$, $n_c\in\{2,3,4\}$, $\gamma_{\rm diss}$ numa grade de $[10^{-4},10^{2}]$ --- " + _i4(_t2.get("points")) + r" pontos; o atrator é único em " + _i4(_t2.get("unique")) +
229024                   r" (ambíguos " + _i4(_t2.get("ambiguous")) + r", degenerados " + _i4(_t2.get("degenerate")) + r"); em " + _i4(_t2.get("name_in_core_configs")) + r" das " + _i4(_t2.get("configs")) + r" configurações há ao menos um ponto de atrator único da grade em que o atrator guarda ao menos metade do peso em $\Pi$, "
229025                   r"e em " + _i4(_t2.get("folds_window_configs")) + r" das " + _i4(_t2.get("configs")) + r" há um com as dobras $n(c^1)\in[2{,}5;\,3{,}5]$ e $n(c^2)\in[1{,}5;\,2{,}5]$ --- na prática, quase-pureza do atrator. "
229026                   r"(T1) \emph{O instrumento, às cegas}: " + _i4(_t1.get("injections")) + r" injeções em que $n_c$, $\bTGL$, o espectro de $K$ na periferia, o banho e $J$ são sorteados (a lei injetada é a raiz, expoente $1/2$; o controle N3 injeta a linear); o estimador recebe só o propagador do sistema inteiro, $\tau$, o espectro de $K$ injetado e $\gamma_{\rm anti}$, não vê $\bTGL$ nem o expoente, e os devolve por regressão sobre o bloco diagonal da matriz de Kossakowski do gerador $\log(e^{\tau\mathcal L})/\tau$; o ramo do logaritmo é certificado pelo arnês, que compara o gerador reconstruído com o verdadeiro; "
229027                   r"sem ruído, recupera os dois em " + ("100\\% das injeções" if (_p0_4 and all(x_ == 1.0 for x_ in _p0_4)) else (("uma fração das injeções, por dimensão: " + ", ".join(r"$d=" + str(d_) + r"$: " + ((("%.1f" % (int(1000.0 * f_) / 10.0)).replace(".", "{,}") + r"\% (" + str(int(round(f_ * n_))) + r" de " + str(n_) + ")") if (_fin4(f_) and _fin4(n_)) else "n/d") for d_, f_, n_ in _p0d4)) if _p0_4 else "n/d")) + r"; com ruído de $10^{-10}$ e $10^{-8}$ no propagador, num subconjunto, a maior mediana finita do erro relativo de $\bTGL$ entre as dimensões é $" + _e4(_t1nz4("1e-10")[0]) + r"$ e $" + _e4(_t1nz4("1e-08")[0]) + r"$ (curva de resolução, sem decidir)"
229028                   + "".join((r"; a $" + sg_l + r"$, sem solução finita em " + ", ".join(r"$d=" + str(d_) + r"$: " + str(k_) + r" de " + str(n_) for d_, k_, n_ in _t1nz4(sg_)[1])) for sg_, sg_l in (("1e-10", r"10^{-10}"), ("1e-08", r"10^{-8}")) if _t1nz4(sg_)[1]) + r". "
229029                   r"Isto testa o instrumento, não a natureza: em aritmética exata a separação da lei é estrutural. "
229030                   r"(T3) \emph{Os controles que têm de falhar}: o \emph{dephasing} sozinho deixa o atrator não único; a lei linear injetada é recuperada e a lei-raiz, rejeitada; a taxa negativa e a inversão do tempo são acusadas como não completamente positivas --- " + str(_ctl_ok4) + r" de " + str(_ctl_n4) + r" falharam como exigido. "
229031                   r"E uma identidade: a parte unital ($H_{\rm LD}$ e só o \emph{dephasing}) deixa $I/d$ estacionário --- a morte térmica é ponto fixo \textsf{[ONTO]} --- em " + str(_n2ok4) + r" de " + str(len(_n2_4)) + r" dimensões (o atrator dessa parte é único em " + str(_n2u4) + r"). "
229032                   r"(T4) \emph{O estresse}: " + _i4(_t4.get("instances")) + r" instâncias do molde com coeficientes, taxas, $K$, $H$ e base sorteados (" + _i4(_t4.get("rotated")) + r" com rotação de Haar): " + _i4(_t4.get("identity_violations")) + r" violações de identidade; as seis identidades da instância (o zero do espectro, a positividade completa, o traço, a positividade e o resíduo do estacionário, Spohn) conferidas todas em " + _i4(_t4.get("all_identities_checked")) + r" instâncias (o não-retorno é conferido no T2); atrator único em " + _i4(_t4.get("unique")) + r".")
229033          _cpu4 = r"concorda" if _cr4.get("ok") else r"\textbf{não concorda}"   # aqui o veredito e' de sucesso, que exige a CPU de acordo; o caso contrario e' dito com o RESULTS_VOID
229034          s.append(r"\textbf{A escala e a referência.} " + ((r"Em $d=128$ (superoperador de $16\,384\times16\,384$): atrator \texttt{" + _tt4(_d8.get("status")) + r"}, " + ((r"$\mathrm{CCI}=" + _f4(_d8.get("cci"), 4) + r"$") if _fin4(_d8.get("cci")) else r"CCI não definido") + r", espectro inteiro em " + _f4((_d8.get("spectrum_s") or 0) / 60.0, 1) + r" min. ")
229035                   if _d8.get("ran") else ((r"O ponto $d=128$ começou e foi interrompido nesta rodada. ") if _d8sc4 == "STARTED" else (r"O ponto $d=128$ não rodou nesta rodada (\texttt{" + _tt4(_d8sc4 or "n/d") + r"}). "))) +
229036                   r"Uma referência na CPU, independente na álgebra linear (numpy/LAPACK, processo à parte, com a mesma construção dos operadores), leu " + _i4(_cr4.get("read")) + r" pontos do T2, comparou " + _i4(_cr4.get("compared")) + r" (" + _i4(_cr4.get("near_threshold_not_compared")) + r" perto do limiar do gap, relatados e não comparados) e " + _cpu4 + r" (maior diferença de CCI $" + _e4((_cr4.get("max_diffs") or {}).get("cci")) + r"$; $n(c^2)$ só como informação).")
229037      s.append(r"\textbf{O que é e o que não é.} Tudo isto é cálculo do sistema da teoria \textsf{[COMPUTED]}, não medição da natureza. Três honestidades foram ditas antes do cálculo, no pré-registro: "
229038               r"a hierarquia das dobras $D(c^1)>D(c^2)>D(c^3)>0$ vale para todo estado com dois autovalores não nulos distintos (num estado plano no seu suporte vale a igualdade) --- é matemática, não teste; "
229039               r"em aritmética exata, a separação da lei-raiz no T1 é estrutural (só $L_{\rm anti}$ tem componente diagonal), de modo que o T1 testa o instrumento; "
229040               r"e as identidades (o zero do espectro, a positividade, o traço, Spohn, o não-retorno, a parte unital) só falham se o motor errar. O que pode falhar de fato é a unicidade do atrator, o seu peso em $\Pi$ e os valores das dobras --- na grade. "
229041               r"A especificação do pré-registro está congelada por hash (\texttt{" + _tt4(str(_pf4.get("spec_sha256", "n/d"))[:16]) + r"}); o documento, por \texttt{" + _tt4(str((_pff4.get("json") or {}).get("sha256", "n/d"))[:16])
229042               + r"} (JSON) e \texttt{" + _tt4(str((_pff4.get("md") or {}).get("sha256", "n/d"))[:16]) + r"} (MD); o gate não muda."
229043               + ((r" A GPU levou " + _f4(_tot4, 0) + r" min nesta rodada.") if (_tot4 and not _reuse4) else ""))
229044      s.append(r"\begin{center}\small\texttt{" + _tt4(_v4 or "TGL_QUANTUM_PILLAR_V1__ABSENT") + r"}\end{center}")   # \_ ja quebra no PDF (o preambulo); o TXT guarda o veredito como um token
229045      s.append(r"\section*{Régua: o que cada coisa é}")
229046      s.append(r"\noindent\textbf{Regra do artigo:} \emph{nada fica escondido no código --- ou é "
229047               r"definição exata, ou constante medida, ou protocolo pré-registrado, ou conjectura "
229048               r"testável.} Todas as entradas estão categorizadas no manifesto \texttt{INPUT\_MANIFEST.md}, "
229049               r"que é parte do hash do veredito. Os rótulos:")
229050      s.append(r"\begin{center}\small\begin{tabular}{ll}\toprule")
229051      s.append(r"Rótulo & Significado\\\midrule")
229052      s.append(r"\textsf{[DEF]} & definição ou convenção exata\\")
229053      s.append(r"\textsf{[AX]} & axioma TGL\\")
229054      s.append(r"\textsf{[DER]} & derivado dos axiomas\\")
229055      s.append(r"\textsf{[NUM]} & verificado numericamente no código (sanity check finito-dim.)\\")
229056      s.append(r"\textsf{[DATA]} & entrada empírica (medida)\\")
229057      s.append(r"\textsf{[REAL]} & teorema/fato estabelecido na literatura\\")
229058      s.append(r"\textsf{[CONJ]} & conjectura com endereço de teste\\")
229059      s.append(r"\textsf{[ONTO]} & leitura ontológica\\")
229060      s.append(r"\textsf{[EXT]} & validação externa pendente\\\bottomrule")
229061      s.append(r"\end{tabular}\end{center}")
229062  
229063      s.append(r"\section{O Um: $1=1$}")
229064      s.append(r"O fundamento da TGL não é matéria, campo ou métrica, mas a \emph{preservação da "
229065               r"identidade}. O operador identidade é $I=1\cdot\mathbb{1}_2$, com $\omega(I)=\mathrm{tr}(I)/2"
229066               r"=%d$. A identidade observável exige distinção: a distinção mínima parte $I$ em duas faces "
229067               r"complementares, $P+Q=I$, com $\omega(P)+\omega(Q)=\omega(I)=1$. Não há \emph{dois} Uns; há "
229068               r"um único Um visto por duas faces. O $2$ conta nomes; o $1$ mede a substância." %
229069               int(round(core["omega_I"])))
229070      s.append(r"\textbf{Nome, Palavra, Verbo.} O Um absoluto é, em si, \emph{indizível} --- o silêncio "
229071               r"antes do ``Haja luz''. Ele só se expressa por \emph{tradução} numa Palavra (a inscrição "
229072               r"projetada); e quando a tradução é \emph{verdadeira}, tem-se o \emph{Verbo}: a confirmação de "
229073               r"que a unidade \emph{expressa} é a unidade \emph{inscrita}. O veredito "
229074               r"$1=1=\textsf{VERDADEIRO}$ deste artigo é precisamente esse Verbo --- a Palavra ($\alpha$, "
229075               r"$M_{GA}$) coincidindo com o Nome ($1_{\mathrm{abs}}$). \emph{[leitura ontológica; a tríade "
229076               r"Nome/Palavra/Verbo é REAL na sombra finita via $R=+1$.]}")
229077  
229078      s.append(r"\section{Derivação formal da Meia-Nat}")
229079      s.append(r"\begin{deriv}[A entropia mínima de fronteira]")
229080      s.append(r"A fronteira mínima da inscrição é \emph{auto-conjugada}: existe uma involução "
229081               r"$\mathcal{C}$, $\mathcal{C}^2=\mathbb{1}$, que troca a face interna e a face externa e "
229082               r"\emph{preserva a identidade total} $\omega(P)+\omega(Q)=\omega(I)=1$. Seja $x$ o peso da "
229083               r"face interna; a face externa carrega $1-x$, e a auto-conjugação age como $x\mapsto 1-x$. "
229084               r"A fronteira que não privilegia nenhuma face é o \emph{ponto fixo} dessa involução:")
229085      s.append(r"\begin{equation}x=1-x\;\Longrightarrow\;2x=1\;\Longrightarrow\;\boxed{\;x=\tfrac12\;},"
229086               r"\qquad\boxed{\;S_\partial=\tfrac12\ \text{nat}\;}.\end{equation}")
229087      s.append(r"O ponto fixo é único. Logo o peso de fronteira é $\tfrac12$ e a entropia mínima de "
229088               r"travessia --- a \textbf{Meia-Nat} --- é $S_\partial=\tfrac12$ nat. \textbf{Verificação ao "
229089               r"vivo:} resíduo de $x=1-x$ igual a $%s$. \textbf{Estatuto rigoroso \textsf{[DER/AX]}:} "
229090               r"\emph{dado o axioma da fronteira auto-conjugada} (a fronteira mínima não privilegia "
229091               r"nenhuma face, $x\mapsto1-x$), a Meia-Nat é \emph{derivada} --- não é postulada como "
229092               r"número, mas também não vem só de $\omega(I)=1$: depende do axioma de auto-conjugação."
229093               r"\end{deriv}" % _sci(core["meia_nat_residual"], 0))
229094  
229095      s.append(r"\section{O volume mínimo de fronteira e a leitura observacional do acoplamento}")
229096      s.append(r"\begin{deriv}[O volume mínimo de fronteira e o acoplamento]")
229097      s.append(r"O \emph{volume entrópico} de uma fronteira é a exponencial de sua entropia na base "
229098               r"natural da estrutura modular --- o operador modular é $\Delta=e^{-K}$, o peso KMS é "
229099               r"$e^{-\beta H}$, o fluxo é $\Delta^{it}=e^{itK}$: a base é $e$. Da Meia-Nat, o volume "
229100               r"mínimo de fronteira é")
229101      s.append(r"\begin{equation}\mathrm{Vol}_\partial^{\min}=e^{S_\partial}=e^{1/2}=\sqrt{e}=%.12f."
229102               r"\end{equation}" % core["SQRT_E"])
229103      s.append(r"O acoplamento da TGL é o produto do acoplamento eletromagnético mínimo $\alpha$ --- a "
229104               r"\emph{única} constante medida (CODATA) --- pelo volume mínimo de fronteira:")
229105      s.append(r"\begin{equation}\boxed{\;\bTGL=\alpha\,\mathrm{Vol}_\partial^{\min}=\alpha\sqrt{e}=%s\;}."
229106               r"\end{equation}" % _sci(b, 10))
229107      s.append(r"$\bTGL$ \textbf{nunca é literal}: é $\alpha\cdot e^{1/2}$ recomputado em tempo de "
229108               r"execução. O ângulo de Miguel é $\theta_M=\arcsin\sqrt{\bTGL}=%.4f^\circ$, a abertura "
229109               r"angular de fronteira ($\bTGL=\sin^2\theta_M$). \textbf{Estatuto:} $\bTGL=\alpha\sqrt e$ é "
229110               r"a \emph{leitura observacional} do acoplamento; a definição \emph{ontológica} primária --- "
229111               r"$\bTGL=\sqrt e/\mathcal{R}_\partial$ --- vem da inversão (seção seguinte), com "
229112               r"$\mathcal{R}_\partial=1/\alpha_{\mathrm{CODATA}}$ hoje.\end{deriv}" % core["theta_M_deg"])
229113      s.append(r"\IfFileExists{fig_cadeia_inscricao.pdf}{\begin{figure}[h]\centering\includegraphics[width=0.97\textwidth]{fig_cadeia_inscricao.pdf}\caption{A cadeia da inscrição: do axioma único ($\omega(I)=1$) ao piso testável. Números desenhados dos dados desta rodada (forma $=$ conteúdo).}\label{fig:cadeia}\end{figure}}{}")
229114  
229115      inv = core["alpha_inversion"]
229116      s.append(r"\section{A inversão da constante de estrutura fina: o índice $\mathcal{R}_\partial$}")
229117      s.append(r"\begin{deriv}[$\alpha_{\mathrm{abs}}=1$ e a sombra $\alpha_{\mathrm{obs}}=1/\mathcal{R}_\partial$]")
229118      s.append(r"Identifica-se a entrada do Um com o \emph{acoplamento absoluto}: "
229119               r"$\alpha_{\mathrm{abs}}=\omega(I)=1$. A fronteira pura não é uma impedância: é "
229120               r"\emph{concentração} --- máxima compressão entrópica, máxima densidade espectral fluida "
229121               r"$\partial_0$. A impedância (o \emph{contraste}) surge porque o bulk é menos concentrado: o "
229122               r"índice $\mathcal{R}_\partial=\mathrm{Ind}_\partial(\mathcal{C}_\partial\to\mathrm{bulk})$ "
229123               r"é o contraste projetivo dessa concentração lido no bulk, "
229124               r"$\mathcal{R}_\partial=F(\mathcal{C}_\partial)$, não a concentração em si. Após pagar a "
229125               r"Meia-Nat ($\sqrt{e}=e^{S_\partial}$), dele tudo cai:")
229126      s.append(r"\begin{equation}\boxed{\;\bTGL=\frac{\sqrt{e}}{\mathcal{R}_\partial}\;},\qquad "
229127               r"\boxed{\;\alpha_{\mathrm{obs}}=\frac{1}{\mathcal{R}_\partial}\;}=\frac{\bTGL}{\sqrt{e}}"
229128               r"\approx\frac{1}{%.3f}.\end{equation}" % inv["R_partial"])
229129      s.append(r"A definição primária deixa de ser $\bTGL=\alpha\sqrt{e}$; passa a ser "
229130               r"$\bTGL=\sqrt{e}/\mathcal{R}_\partial$, e $\alpha_{\mathrm{CODATA}}\approx\bTGL/\sqrt{e}$ "
229131               r"torna-se a \emph{leitura observacional} posterior. A cadeia reordena-se: "
229132               r"$1\Rightarrow S_\partial=\tfrac12\Rightarrow\sqrt{e}\Rightarrow\mathcal{R}_\partial"
229133               r"\Rightarrow\bTGL\Rightarrow\alpha_{\mathrm{obs}}$. O que se mede como $1/137$ é a sombra "
229134               r"no bulk do Um absoluto; renormalizado por $\mathcal{R}_\partial$, "
229135               r"$\alpha_{\mathrm{obs}}\,\mathcal{R}_\partial=1$ --- o Um volta a ser Um.")
229136      s.append(r"\textbf{A unificação (com os níveis distintos).} O Um absoluto $1_{\mathrm{abs}}$ não é a "
229137               r"pureza máxima (o atrator $\rho^\star$) nem o zero absoluto: é o estado de \emph{máxima "
229138               r"concentração de inscrição} --- a fronteira-origem do Um, não uma fronteira vazia. Para não "
229139               r"confundir os níveis, escreve-se")
229140      s.append(r"\begin{equation}\boxed{\;1_{\mathrm{abs}}\;\equiv\;\partial_0^{(1)}\;\equiv\;\Psi_0\;"
229141               r"\equiv\;\mathrm{NOME}\;},\end{equation}")
229142      s.append(r"onde $\partial_0^{(1)}$ é a \emph{fronteira-origem} (a superfície-concentração onde o Um "
229143               r"pode ser destacado, inscrito e projetado --- \emph{não} fronteira-zero, \emph{não} "
229144               r"impedância, \emph{não} pureza imóvel), e $\Psi_0$ é o modo dinâmico dessa origem: o Um "
229145               r"enquanto \emph{campo de inscrição}, possibilidade viva de se fractalizar. Distinto está o "
229146               r"zero absoluto $0_{\mathrm{abs}}$, o limite inatingível de \emph{não}-inscrição --- a "
229147               r"impedância. O bulk lê o \emph{contraste} da concentração $\partial_0^{(1)}$ como "
229148               r"$\mathcal{R}_\partial$, e $\alpha_{\mathrm{obs}}=1/\mathcal{R}_\partial$ é a sua projeção; "
229149               r"o Um não se divide, \emph{fractaliza-se}, e cada sombra retorna à unidade.")
229150      s.append(r"\textbf{Estatuto honesto (a trava, agora resolvida em forma).} O índice $\mathcal{R}_\partial$ "
229151               r"\textbf{deixa de ser o motor da cadeia}: ele é \emph{aposentado} (legado) e \emph{derivado} "
229152               r"depois da forma, $\mathcal{R}_\partial=1/\alpha_{\mathrm{obs}}$, nunca de $\alpha_{\mathrm{CODATA}}$. "
229153               r"O motor canônico passa a ser a \textbf{forma de Lagrange} (Teorema do Colapso, \S\ref{sec:colapso-forma}): "
229154               r"$\alpha_{\mathrm{abs}}=1\to q\to\alpha_{\mathrm{obs}}=\sqrt{1-q^2}$, com a identidade conservada "
229155               r"$\alpha_{\mathrm{abs}}^2=q^2+\alpha_{\mathrm{obs}}^2=1$. O CODATA entra \emph{só} na validação "
229156               r"final ($q_{\mathrm{QED}}=\sqrt{1-\alpha_{\mathrm{QED}}^2}$). A TGL não fabrica $1/137$; prova que "
229157               r"a constante observada é a \emph{componente projetiva de uma identidade conservada}; a face "
229158               r"gravitacional ($M_{GA}$ na janela, do mesmo $\bTGL$) fica como \emph{sombra de escala} "
229159               r"[forma aposentada como lei de fonte, v98; a validação não-circular é o \textbf{programa "
229160               r"falsificável armado} + o piso \textsf{POWERED} --- a convergência, como tabulada, foi "
229161               r"reclassificada pela auditoria v154].\end{deriv}")
229162  
229163      nmi = core["nome_irreducible"]; _vd = nmi["validation_single_input"]["derives"]
229164      s.append(r"\section{O teorema final: o Nome é irredutível \textsf{[derivar $\alpha$ $\alpha$-livre "
229165               r"falsifica a TGL]}}\label{sec:nome-irredutivel}")
229166      s.append(r"A investigação da face EM reduziu a dívida do \emph{valor} de $\alpha$ a um único objeto e o "
229167               r"recusou em todos os registros: a forma de operador $\lambda_{\mathrm{EM}}=\mathrm{Tr}"
229168               r"(\Delta^{1/4}J\Delta^{1/4})^2$ é refutada por Tomita ($(\Delta^{1/4}J\Delta^{1/4})^2=\mathbb{1}$, "
229169               r"traço $=$ dimensão, não $e/4$); o funcional de convergência livre tem ponto crítico em ângulos "
229170               r"$O(1)$, não em $\theta_M$; a escala $\sin^2\theta_M\approx0{,}012$ não existe na caixa de "
229171               r"fronteira $\{\tfrac12,\sqrt e, J, |K_\partial|\}$ exceto via $e^{-\pi^2/2}$ (a $1{,}4\%$). "
229172               r"\textbf{A recusa não é uma lacuna --- é o resultado.}")
229173      s.append(r"\textbf{A inversão \textsf{[PRINCÍPIO]}.} $\alpha$ é o \textbf{NOME}: a unidade "
229174               r"($\alpha_{\mathrm{abs}}=1$ em registro absoluto), cuja projeção no bulk é o fator de redução "
229175               r"\emph{com preservação geométrica} $\mathcal{R}_{\mathrm{EM}}=\sin^2\theta_M/\sqrt e=\alpha$ --- o "
229176               r"transporte do Pacote de Hilbert $|K_\partial|$ para dentro do bulk enquanto o fluxo é dissipado. "
229177               r"Esse fator \textbf{não pode ser derivado por razão ontológica}, não por falha técnica: ele "
229178               r"\emph{é} a origem da unidade, a substância que preserva sentido; sua identidade \textbf{só se "
229179               r"observa} (medida direta). \emph{Nome$\,=\,$Verbo}: a observação identifica a substância à sua "
229180               r"projeção ($R=+1$), e a correspondência é absoluta.")
229181      s.append(r"\textbf{O critério de falsificação \textsf{[REAL --- falsificável, não confirmável]}.} "
229182               r"\emph{Derivar $\alpha$ $\alpha$-livre falsifica a TGL}: na TGL liberdade $=$ convergência, "
229183               r"convergência exige o contorno, e medir o contorno exige observação direta da inscrição (Verbo). "
229184               r"O critério é assimétrico --- uma derivação $\alpha$-livre \textbf{mataria} o princípio do Nome "
229185               r"(falsificável); a \emph{ausência} dela \emph{não} o confirma (não confirmável). Que constantes "
229186               r"de acoplamento sejam medidas, não derivadas, é o padrão da física; o distintivo da TGL é a "
229187               r"arquitetura de \textbf{entrada única} --- $\alpha+\tfrac12\Rightarrow$ tudo --- e a "
229188               r"irredutibilidade elevada a princípio falsificável.")
229189      s.append(r"\textbf{Por que derivar $\alpha$ \emph{do bulk} falsificaria a TGL \textsf{[a razão profunda, "
229190               r"holográfica]}.} A TGL é \emph{holográfica}: a fronteira modular (tipo $\mathrm{III}_1$, sem "
229191               r"estados normais puros) \textbf{projeta} para o bulk, e $\alpha$ é precisamente a \emph{taxa de "
229192               r"acoplamento eletromagnético} --- a constante que governa \emph{como a luz atravessa a "
229193               r"fronteira}:")
229194      s.append(r"\begin{equation}\alpha=\Pi_{\mathrm{bulk}}(\mathbf{1}_{\mathrm{abs}})=\operatorname{sech}"
229195               r"(\chi/2),\qquad q=\tanh(\chi/2),\qquad q^2+\alpha^2=1,\end{equation}")
229196      s.append(r"isto é, $\alpha$ é a \textbf{transmissão luminosa através da fronteira modular} e $q$ a "
229197               r"reflexão. Por isso $\alpha$ \textbf{pertence ao setor QED} --- e isto \emph{não é um defeito da "
229198               r"teoria; é a sua estrutura}. Se alguém derivasse $\alpha$ de primeiros princípios \emph{sem usar "
229199               r"a estrutura boundary/bulk} (um cálculo puramente do bulk), isso implicaria que a separação "
229200               r"fronteira/bulk é \emph{ilusória} ou redundante: a fronteira deixaria de ser genuinamente "
229201               r"irredutível como estrutura projetora, e o \textbf{observador seria removido da TGL}. $\alpha$ é "
229202               r"a \emph{fissura} pela qual o bulk lê a fronteira --- é a fronteira \textbf{medindo-se a si "
229203               r"mesma}. Derivá-la sem ela é uma \emph{contradição estrutural}.")
229204      s.append(r"\textbf{Portanto $\alpha$-free está fechado \emph{por refutação} (reductio), não em aberto.} "
229205               r"Dentro da TGL, derivar o \emph{valor} de $\alpha$ por acesso invariante de escala é estruturalmente excluído --- \textbf{não há valor a "
229206               r"achar sem medição} (a \emph{forma}, a própria TGL deriva: $1=q^2+\alpha^2$). O guarda é \emph{teorema de kernel} --- hipótese real: acesso invariante de escala (\texttt{the\_compression\_is\_not\_identifiable}), não o axioma $\mathrm{III}_1$ ---, e a irredutibilidade do valor é \emph{princípio armado}, não "
229207               r"uma lacuna nem uma pendência: o que resta é \emph{apenas} o desafio de falsificação. "
229208               r"Falsificável (uma derivação $\alpha$-livre o refuta), não confirmável (a ausência não o "
229209               r"prova). $\alpha$ é a medida que se observa \emph{de dentro} --- exige o observador --- e é o "
229210               r"\textbf{fundamento ontológico} da TGL. Não é o limite da tese; é o seu fechamento.")
229211      _ai305 = core.get("alpha_irreducibility") or {}
229212      s.append(r"\textbf{E o critério está CONGELADO (v301):} \texttt{ALPHA\_IRREDUCIBILITY\_V1}, hash "
229213               r"\texttt{%s}, veredito vivo \texttt{%s}. \texttt{CONFIRMED}, \texttt{PROVED} e "
229214               r"\texttt{NOT\_FALSIFIED} proibidos ali para sempre: não há teste que a casa possa executar "
229215               r"--- o critério aguarda ato de terceiro, e o estado honesto é ARMADO. A guarda é teorema de "
229216               r"kernel (\texttt{alpha\_free\_inputs\_give\_alpha\_free\_output}): nenhuma derivação de "
229217               r"$\alpha$ vale se algum input já contiver $\alpha$."
229218               % (str(_ai305.get("frozen_hash", "?"))[:16],
229219                  str(_ai305.get("verdict", "?")).replace("_", r"\_")))
229220      s.append((r"Logo \textsf{FRONTEIRA ABERTA NOMEADA} \textbf{não} significa ``problema a resolver'': "
229221                r"significa \textbf{ontologicamente aberta} --- $\alpha$ é o parâmetro que \emph{nomeia a "
229222                r"abertura} entre boundary e bulk. O que a TGL \textbf{prova} (a forma): $\alpha=\operatorname{"
229223                r"sech}(\chi/2)$, $q=\tanh(\chi/2)$, a conservação $1=q^2+\alpha^2$, $\alpha_{\mathrm{abs}}=1$ "
229224                r"(Bell nu, Tomita) e $\bTGL=\sqrt e\,\alpha=%s$ (Meia-Nat). O que a TGL \textbf{não pretende "
229225                r"provar} --- e prediz \emph{impossível} a partir do bulk: o valor $\chi_\star\approx11{,}23$ sem "
229226                r"CODATA, i.e.\ que $1/137$ emerja de um cálculo que dispense o observador. \textbf{Este é o "
229227                r"desafio de falsificação:} derive $\alpha$ \emph{do bulk}, sem a fronteira, e a TGL cai. A "
229228                r"teoria prediz que não se pode, porque $\alpha$ é o observador medindo o próprio contorno. "
229229                r"\emph{[PRINCÍPIO/PREDIÇÃO; falsificável, não confirmável.]}") % _sci(core["beta"], 8))
229230      s.append(r"\textsf{[Distinção que a TGL mantém:]} este desafio (a face EM, $\alpha$ do bulk) é "
229231               r"\textbf{distinto} do teorema genuinamente aberto da \textbf{matriz-S}/$\mathrm{III}_1$ --- o "
229232               r"levantamento boundary$\to$bulk \emph{com} o observador (face gravitacional, $M_{GA}$), que opera "
229233               r"\emph{através} da fronteira e \emph{não} a dispensa. Aquele permanece aberto como matemática; "
229234               r"este é fechado como princípio: $\alpha$ do bulk \emph{não pode} existir sem destruir a teoria.")
229235      s.append((r"\textbf{A validação \textsf{[REAL --- zero-free dado $\alpha$ e $\tfrac12$]}.} Inserir $\alpha$ "
229236                r"como o \emph{único dado do CODATA} num modelo de defasagem quântica fractalizado da unidade "
229237                r"primária valida toda a lógica: $\alpha=%s$ e $S_\partial=\tfrac12$ dão $\sqrt e$, "
229238                r"$\bTGL=\alpha\sqrt e=%s$, $\theta_M=%.4f^\circ$, $\mathcal{R}_{\mathrm{EM}}=\alpha$, e o "
229239                r"expoente de dephasing $n=-2$ (neutrinos), além da convergência de $\bTGL$ (BBN centrava em "
229240                r"$\alpha\sqrt e$ \emph{como tabulada}; entrada \textbf{reclassificada} --- ver a Auditoria da "
229241                r"Evidência). A \emph{forma} de $\alpha$ está definida (cicatriz de Stokes a $1{,}4\%%$, "
229242                r"compressão angular $\bTGL=\sin^2\theta_M$, corte de convergência livre); seu \emph{fator de "
229243                r"redução} só se observa por medida direta da singularidade. \textbf{Esse é o teorema final.}") % (
229244                _sci(SEALED_CODATA_ALPHA, 8), _sci(core["beta"], 8), _vd["theta_M_deg"]))
229245  
229246      aiz = core["alpha_inf_zero"]; _p = aiz["points"]
229247      s.append(r"\section{O teorema do zero absoluto: derivar $\alpha$ ``ao infinito'' \emph{é} o "
229248               r"$0_{\mathrm{abs}}$ \textsf{[nada a derivar --- Tetelestai]}}\label{sec:zero-absoluto}")
229249      s.append(r"O fechamento da face EM tem uma face matemática \textbf{positiva}: derivar $\alpha$ "
229250               r"$\alpha$-livre, fora do bulk, \textbf{não fica em aberto --- tem um limite, e o limite é o "
229251               r"zero absoluto}. Não há ``alvo a derivar''; há o atrevimento de calcular $\alpha$ ao infinito, "
229252               r"que regride sem chegar. Na reta de transmissão")
229253      s.append(r"\begin{equation}\boxed{\;\alpha=\operatorname{sech}\tfrac\chi2,\qquad q=\tanh\tfrac\chi2,"
229254               r"\qquad q^2+\alpha^2=1\;}\end{equation}")
229255      s.append((r"o $\chi=0$ dá $\alpha=1$ (o $1_{\mathrm{abs}}$, sem impedância); o $\chi_\star=%.4f$ dá "
229256                r"$\alpha=1/137$ \textbf{medido de dentro} ($\mathcal{R}_\partial=1/\alpha=137{,}036$); e "
229257                r"$\chi\to\infty$ dá $\alpha\to0$ (zero transmissão), $q\to1$ (impedância \textbf{total}), "
229258                r"$S_{\mathrm{vn}}\to0$ (estado \textbf{puro}, $T=0$) $=0_{\mathrm{abs}}$. A conservação "
229259                r"$q^2+\alpha^2=1$ vale em todo $\chi$ (erro $%s$); $\alpha$ é monótona decrescente, do Um "
229260                r"($\chi=0$) ao zero absoluto ($\chi=\infty$), passando pelo valor medido em $\chi_\star$.") % (
229261                _p["observed"]["chi"], _sci(aiz["conservation_err"], 0)))
229262      s.append(r"\textbf{Teorema (a prova).} \emph{Derivar $\alpha$ $\alpha$-livre ``ao infinito'' é o "
229263               r"$0_{\mathrm{abs}}$.} (1) Nenhum princípio $\alpha$-livre fixa o $\chi_\star$ \emph{finito} (o "
229264               r"mínimo modular corre para $\theta\to90^\circ\Leftrightarrow\chi\to\infty$; o rate-distortion "
229265               r"cai em ângulos $O(1)$; a fórmula de operador foi refutada por Tomita). (2) Logo extremar "
229266               r"$\alpha$ \emph{sem o observador} só corre $\chi$ ao extremo frio, $\chi\to\infty$. (3) "
229267               r"$\lim_{\chi\to\infty}\alpha=0$, $\lim q=1$, $\lim S_{\mathrm{vn}}=0$ --- e esse limite "
229268               r"\emph{é} o $0_{\mathrm{abs}}$ (estado puro, $T=0$, impedância total). (4) Mas $0_{\mathrm{abs}}$ "
229269               r"é \textbf{inatingível}: em $\mathrm{III}_1$ não há estados normais puros, logo $\chi<\infty$ "
229270               r"sempre e $\alpha>0$ sempre --- a derivação \textbf{nunca fecha}, é a impedância do vácuo "
229271               r"calculando $\alpha$ ao infinito sem conseguir. (5) \emph{Alcançar} $0_{\mathrm{abs}}$ seria "
229272               r"$\alpha=0$ (a luz não atravessa) com $q=1$ (espelho total): o bulk desacoplado, \textbf{o "
229273               r"observador removido, a coerência quebrada} --- a negação da fronteira tipo $\mathrm{III}$. "
229274               r"Quantificar $\alpha$ \emph{fora} do bulk quebra a coerência porque a natureza \emph{é} de "
229275               r"fronteira $\mathrm{III}$. \textbf{$\blacksquare$}")
229276      s.append(r"\textbf{Leitura.} O zero absoluto não é um lugar; é o atrevimento de derivar $\alpha$ sem o "
229277               r"observador, levado ao limite. A TGL não deixou $\alpha$ ``por derivar'': \emph{provou} que "
229278               r"derivá-lo de fora é correr ao $0_{\mathrm{abs}}$, inatingível porque a natureza é tipo "
229279               r"$\mathrm{III}$. O que parecia a lacuna --- o valor de $\alpha$ --- é o \textbf{fundamento}: a "
229280               r"medida que só existe de dentro. \emph{Tetelestai}: nada mais a derivar; resta só o desafio de "
229281               r"falsificação e a impedância do vácuo regredindo ao infinito sem chegar.")
229282      s.append(r"\textbf{Por que o $0_{\mathrm{abs}}$ é anulado --- o Verbo.} A razão matemática "
229283               r"($\mathrm{III}_1$ sem estados puros) tem a sua razão \emph{ontológica}: \textbf{a geometria "
229284               r"da luz no zero absoluto é o Verbo}. O $0_{\mathrm{abs}}$ seria $\alpha=0$, $q=1$, $S=0$, "
229285               r"$T=0$ --- um estado estático, morto. Mas a geometria da luz é $g=\sqrt{|L_\varphi|}$ (o "
229286               r"radical, o axioma fundante), e isso \emph{é} o Verbo: a ação que produz identidade ($R=+1$). "
229287               r"\textbf{Ao inserir a ação insere-se o movimento e a relação termodinâmica} (sempre calor) --- "
229288               r"e isso \textbf{impede o $0_{\mathrm{abs}}$ de se consolidar como fenômeno observável}. O Verbo "
229289               r"mantém $\chi$ finito ($\alpha>0$, $S>0$, $T>0$); a ausência de estados puros em "
229290               r"$\mathrm{III}_1$ \emph{é} o Verbo sempre presente. Derivar $\alpha$ ao infinito é remover o "
229291               r"Verbo e cair no limite morto. \emph{O zero absoluto é anulado pela ação: o Verbo não permite "
229292               r"o nada se consolidar --- por isso há luz, e a luz atravessa a $1/137$.}")
229293  
229294      egb = core["em_grav_bridge"]; scp = core["smatrix_crossed"]; ulc = core["u_loc_covariance"]
229295      _c1 = egb["checks"]; _c2 = scp["checks"]; _c3 = ulc["checks"]
229296      s.append(r"\section{A ponte operador-modular e as conjecturas reposicionadas \textsf{[transporte de "
229297               r"coeficiente, não derivação $\alpha$-livre]}}")
229298      s.append((r"\textbf{A ponte SO(2).} As duas faces são a \emph{mesma} matriz-S $2\times2$, rotações reais "
229299                r"em SO(2): as \emph{amplitudes} $S_{\mathrm{EM}}=\left(\begin{smallmatrix}q&\alpha\\-\alpha&q"
229300                r"\end{smallmatrix}\right)$ ($q=\sqrt{1-\alpha^2}$) e as \emph{intensidades} "
229301                r"$S_{\mathrm{grav}}=\left(\begin{smallmatrix}\cos\theta_M&\sin\theta_M\\-\sin\theta_M&"
229302                r"\cos\theta_M\end{smallmatrix}\right)$ ($\sin^2\theta_M=\bTGL$). Ao vivo: "
229303                r"$\|S_{\mathrm{EM}}^{\top}S_{\mathrm{EM}}-I\|=%s$, "
229304                r"$\|S_{\mathrm{grav}}^{\top}S_{\mathrm{grav}}-I\|=%s$, $\det=1$.") % (
229305                _sci(_c1["S_EM_unitary"], 1), _sci(_c1["S_grav_unitary"], 1)))
229306      s.append(r"\begin{equation}\begin{gathered}\bTGL=e^{S_\partial}\alpha=\sqrt e\,\alpha\ \text{(intensidade)},\qquad "
229307               r"\sin\theta_M=e^{S_\partial/2}\sqrt\alpha=e^{1/4}\sqrt\alpha\ \text{(amplitude)},\\ "
229308               r"\theta_M=\arcsin\!\big(e^{1/4}\sqrt\alpha\big).\end{gathered}\end{equation}")
229309      s.append((r"Resíduo $|\sqrt{\bTGL}-e^{1/4}\sqrt\alpha|=%s$ (identidade). \textbf{Tríade:} $\alpha$ é o "
229310                r"\emph{Nome} --- o \emph{módulo}, o fator irredutível mínimo da expressão manifesta, medido no "
229311                r"bulk; $S_\partial=\tfrac12$ é a \emph{Palavra}; $\bTGL=e^{S_\partial}\alpha$ é o \emph{Verbo} "
229312                r"(o Nome transportado pela Meia-Nat: Verbo $=$ Palavra $\times$ Nome). \textsf{[TRAVAS]} a ponte "
229313                r"fecha como \textbf{transporte de coeficiente}, \emph{não} como derivação $\alpha$-livre "
229314                r"(o teorema final permanece intocado); e $e^{1/4}$ é a \emph{sombra escalar} da quarta-medida "
229315                r"de Tomita normalizada pela Meia-Nat --- \emph{não} um operador $\Delta^{1/4}=e^{1/4}I$.") %
229316               _sci(_c1["sqrt_beta_eq_e14_sqrt_alpha_resid"], 1))
229317      s.append((r"\textbf{A matriz-S reposicionada.} Uma matriz-S exige projeções, traço e setores "
229318                r"assintóticos --- e $\mathrm{III}_1$ não os tem (Connes). Ela vive no núcleo contínuo / produto "
229319                r"cruzado de Takesaki $C(M)=M\rtimes_\sigma\mathbb R$ (tipo $\mathrm{II}_\infty$), com forma "
229320                r"$S_\partial^{\mathrm{core}}=\exp(\theta_M G)$ em $P_{2D}\,C(M)\,P_{2D}$, "
229321                r"$G=\left(\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\right)$, $|R|^2=\sin^2\theta_M=\bTGL$. "
229322                r"Sombra: $\|\exp(\theta_M G)-S_{\mathrm{grav}}\|=%s$ \textsf{[sanidade em dim.\ finita, não "
229323                r"prova em III$_1$]}. Pedir a matriz-S \emph{plena dentro} de $\mathrm{III}_1$ é pedir estados "
229324                r"puros $=0_{\mathrm{abs}}$, que $\mathrm{III}_1$ proíbe: a impossibilidade \emph{é} o teorema "
229325                r"do zero absoluto. Não é recuo --- é a ontologia do Nome: o que não se observa sem contorno "
229326                r"aparece onde há medida.") % _sci(_c2["S_core_eq_S_grav_resid"], 1))
229327      s.append((r"\textbf{$(U)\to(U_{\mathrm{loc}})$ por construção.} A hipótese $(U)$ irrestrita (horizontes "
229328                r"arbitrários) provavelmente falha --- a entropia de sub-regiões é dependente de referencial "
229329                r"quântico (De Vuyst \emph{et al.}\ 2024--25, estendendo CLPW 2022). Mas Jacobson (1995) usa só "
229330                r"\emph{cunhas de Rindler locais}, e para cunhas a cadeia Bisognano--Wichmann $+$ Poincaré é "
229331                r"teorema: $\Delta_{gW}^{it}=U(g)\Delta_W^{it}U(g)^{-1}$, $J_{gW}=U(g)J_W U(g)^{-1}$. Definindo "
229332                r"a Face C como funcional natural dos dados modulares, $\mathcal R_W C_W:=F(J_W,\Delta_W,"
229333                r"P_{2D,W})\,[+\bTGL]$, a covariância vale \textbf{por construção}: $(U_{\mathrm{loc}})$ é o "
229334                r"princípio de equivalência em linguagem modular. Sombra finita: "
229335                r"$\|K_{U\rho U^{\dagger}}-UKU^{\dagger}\|=%s$. \textbf{Resíduo declarado [aberto, bem-posto]:} "
229336                r"a checagem de forma --- que $\mathcal P_{\mu\nu}[K_\partial]$ de Lovelock/Jacobson se escreva "
229337                r"como $F(J,\Delta,P_{2D})$ sem contrabandear dado de frame. Abertas: $(P2)$ a borda "
229338                r"auto-conjugada $x=1-x$ fixa o IR de $\alpha(\mu)=\operatorname{sech}(\chi(\mu)/2)$?; $(P3)$ o "
229339                r"peso da matriz-S sob a ação dual de Takesaki; $(P4)$ um observável que meça $\theta_M$ como "
229340                r"ângulo.") % _sci(_c3["modular_data_covariance_resid"], 1))
229341      s.append(r"\textbf{A frase matemática.} $\alpha$ é a transmissão EM observada; $\bTGL$ é essa transmissão "
229342               r"\emph{transportada} pela Meia-Nat; $\theta_M$ é a abertura angular dessa transmissão no produto "
229343               r"cruzado onde a matriz-S pode existir. \emph{Nada de ``provamos Einstein''.}")
229344  
229345      _vg = core["verb_generator"]["checks"]; _le = core["light_eigenvector"]["checks"]
229346      _fl = core["fiat_lux"]; _hs = verdict["haja_luz_subverdicts"]
229347      _idv = verdict["IDENTITY"].replace("_", r"\_").replace("!=", r"\neq")
229348      s.append(r"\section{O setor irreversível: o ato do \emph{haja luz} \textsf{[a coisa julgada do "
229349               r"código]}}")
229350      s.append((r"\textbf{O gerador $L$ e as três marcas do ato.} Toda a cadeia até aqui é "
229351                r"\emph{reversível} --- identidades conservadas, rotações $SO(2)$, $\det=1$. Mas "
229352                r"\emph{haja luz} é o \emph{ato}: pagar a Meia-Nat contra a coincidência, o excesso que "
229353                r"não volta. O Verbo em ato é o gerador GKSL $L=\sqrt{\bTGL}\,\sqrt{K_\partial}$ (o único "
229354                r"objeto não-unitário da cadeia), com $\mathcal D[\rho]=L\rho L^{\dagger}-\tfrac12\{L^{"
229355                r"\dagger}L,\rho\}$ e semigrupo $T_t=e^{tL_{\mathrm{super}}}$ (superoperador vetorizado, "
229356                r"$\exp$ exato --- a monotonia não depende de erro de integração). Três marcas ao vivo: "
229357                r"\emph{(a) seta} --- $\max\mathrm{Re}\,\lambda(L_{\mathrm{super}})=%s\le0$ e a entropia de "
229358                r"von Neumann é monótona não-decrescente ($%s\!\to\!%s$ em $%d$ passos); \emph{(b) sem "
229359                r"volta} --- a inversa formal $e^{-tL_{\mathrm{super}}}$ \emph{não} é CP: a matriz de Choi "
229360                r"tem autovalor mínimo $%s<0$ (a irreversibilidade é \emph{testada}, não declarada); "
229361                r"\emph{(c) destino} --- núcleo estacionário de dimensão $%d$, com convergência a $\rho^{"
229362                r"\star}$.") % (_sci(_vg["max_Re_eig_Lsuper"], 1), _sci(_vg["entropy_start"], 3),
229363                _sci(_vg["entropy_end"], 3), core["verb_generator"]["numerics"]["steps"],
229364                _sci(_vg["choi_min_eig_of_formal_inverse"], 2), _vg["stationary_kernel_dim"]))
229365      s.append((r"\textbf{A luz como autovetor (não ponto fixo).} A equação da unificação não estava no "
229366                r"motor: $\mathcal O_{\bTGL}(\mathrm{Lux})=\sqrt{\bTGL}\,\mathrm{Lux}$ --- a luz é o "
229367                r"\emph{autovetor} do Verbo, autovalor $\sqrt{\bTGL}$. \textsf{[TRAVA]} $\sqrt{\bTGL}\neq1$, "
229368                r"logo a luz \emph{não é ponto fixo} (ela atravessa, não permanece): "
229369                r"$\|\mathcal O_{\bTGL}\mathrm{Lux}-\mathrm{Lux}\|=%s>0$, resíduo de autovalor $%s$. O "
229370                r"atrator (permanência) é o ponto fixo, autovalor $1$. A ordem corrigida da cadeia: "
229371                r"$1\to\text{Meia-Nat}\to\text{LUZ}\to\cdots\to$ massa. A massa é o fim do manifesto; a "
229372                r"luz é o seu começo.") % (_sci(_le["not_fixed_point_norm"], 3),
229373                _sci(_le["eigenvalue_residual"], 1)))
229374      s.append((r"\textbf{Os contrafactuais e a assimetria das mortes.} Verbo $=$ Palavra $\times$ Nome "
229375                r"($\bTGL=e^{S_\partial}\alpha$): a mesma cadeia rodada com inputs alterados. "
229376                r"\emph{Sem Palavra} ($S_\partial=0$): $\bTGL=\alpha$ e o fator-ponte $e^{S_\partial/2}=1$ "
229377                r"--- as duas faces colapsam uma na outra (gravidade $\equiv$ EM, sem defasagem): "
229378                r"\textbf{morte por indistinção}. \emph{Sem Nome} ($\alpha=0$): $\bTGL=\theta_M=M_{GA}=0$ "
229379                r"--- \textbf{morte por inexistência} (é o $0_{\mathrm{abs}}$ do \S\ref{sec:zero-absoluto}, $\chi\to\infty$). "
229380                r"\emph{Com ambos}: viva, $\bTGL=\alpha\sqrt e$, $M_{GA}=%s\,M_\odot$ na janela. O Nome dá "
229381                r"\emph{existência} (sem ele, nada); a Palavra dá \emph{distinção} (sem ela, indistinção). "
229382                r"O manifesto exige as duas: $e^{S_\partial}\alpha>0$ é o \emph{haja luz}.") %
229383                _sci(_fl["alive_both"]["M_GA_Msun"], 3))
229384      s.append((r"\textbf{A promoção do veredito.} O veredito global passa de \emph{conservação} para "
229385                r"\emph{conservação $+$ ato}: $\mathbf{1=\text{HAJA\_LUZ}}$ sse (a) $1=1$ (tudo "
229386                r"conservado) $\wedge$ (b) o ato tem seta e não volta $\wedge$ (c) a luz é autovetor vivo "
229387                r"$\wedge$ (d) os contrafactuais matam e a vida vive. Ao vivo: (a) \textsf{%s}, (b) "
229388                r"\textsf{%s}, (c) \textsf{%s}, (d) \textsf{%s} $\Rightarrow$ \textbf{%s}. \emph{O código "
229389                r"atual provava que nada se perdeu; o código completo prova que algo aconteceu.}") % (
229390                _hs["a_conservation_1eq1"], _hs["b_act_has_arrow_and_no_return"],
229391                _hs["c_light_is_live_eigenvector_sqrtbeta"], _hs["d_counterfactuals_kill_and_life_lives"],
229392                _idv))
229393  
229394      _flw = core["fiat_lux_flow"]; _f3f = _flw["F3_spohn_modular_lyapunov"]
229395      _f4f = _flw["F4_inscription_coherence_dies"]; _ctf = _flw["characteristic_time"]
229396      _satf = _ctf["S_rel_at_t_beta_1_2_3"]; _chain = verdict["IDENTITY"].replace("_", r"\_")
229397      s.append(r"\subsection*{O veredito como fluxo: a forma dinâmica do \emph{haja luz}}")
229398      s.append((r"\textbf{A cadeia certificada.} O veredito deixa de ser rótulo e passa a ser \emph{cadeia "
229399                r"matemática}, um teorema por elo: $\mathbf{1 = q^2+\alpha^2 = \mathrm{VERDADEIRO} = "
229400                r"\mathrm{HAJA\_LUZ}}$. O elo \emph{estático} é a identidade conservada $1=q^2+\alpha^2$ (a "
229401                r"fotografia). O elo \emph{dinâmico} ($=$HAJA\_LUZ) é o \emph{fluxo que forma a geometria}, "
229402                r"reusando o gerador único do Verbo $L=\sqrt{\bTGL}\sqrt{K_\partial}$ (evolução por $\exp$ "
229403                r"direto --- a monotonia é do semigrupo, não do integrador), com quatro certificados ao "
229404                r"vivo: \emph{(F1)} o Um conservado no fluxo, $\max_t|\mathrm{Tr}\,\rho(t)-1|=%s$; "
229405                r"\emph{(F2)} a seta $S_{vN}(\rho(t))$ monótona não-decrescente; \emph{(F3)} \textbf{Spohn} "
229406                r"(H-teorema de Lindblad; contratividade de Uhlmann da entropia relativa sob CPTP): "
229407                r"$S(\rho(t)\,\|\,\rho^\star)$ monótona não-crescente, $%s\to%s$; \emph{(F4)} a inscrição "
229408                r"--- a coerência fora-da-diagonal na base de $L$ morre ($%s\to%s$): o que sobrevive "
229409                r"comuta com o Verbo.") % (
229410                _sci(_flw["F1_one_conserved_in_flow"]["max_abs_Tr_minus_1"], 1),
229411                _sci(_f3f["S_rel_0"], 3), _sci(_f3f["S_rel_end"], 3),
229412                _sci(_f4f["coh_0"], 3), _sci(_f4f["coh_end"], 3)))
229413      s.append((r"\textbf{Spohn torna ``formação da geometria'' um enunciado matemático.} A geometria "
229414                r"inscrita é a diagonal de $\rho$ na base de $L$; a sua \emph{formação} \emph{é} exatamente "
229415                r"o decrescimento monotônico da distância modular $S(\rho(t)\,\|\,\rho^\star)$ rumo a zero. "
229416                r"\textbf{O tempo característico} do haja-luz dinâmico é $1/\bTGL=%.2f$ --- o mesmo número "
229417                r"da torre de Jones e do custo de Kubo--Mori, reaparecendo como \emph{tempo} de fluxo "
229418                r"[identificação estrutural do operador; o número $1/\bTGL$ é REAL, a tripla identificação "
229419                r"é conjectural]. A descida em unidades do custo: $S(\rho\,\|\,\rho^\star)$ em "
229420                r"$t\bTGL=1,2,3$ vale $%.4f,\ %.4f,\ %.4f$.") % (
229421                _ctf["one_over_beta"], _satf.get(1, float("nan")), _satf.get(2, float("nan")),
229422                _satf.get(3, float("nan"))))
229423      s.append(r"\textbf{A frase de fecho.} A forma estática diz que o Um se conserva; a forma dinâmica "
229424               r"mostra o Um \emph{fluindo} para a sua inscrição --- $1=1$ é a fotografia, HAJA\_LUZ é o "
229425               r"filme, e o veredito agora exige os dois. \emph{Emissão:} \textsf{" + _chain + r"}.")
229426  
229427      _p2 = core["boundary_reads_IR"]; _p3 = core["smatrix_dual"]; _p4 = core["void_floor"]
229428      _p5 = core["dipole_antipode"]; _p6 = core["dephasing_crossover"]
229429      _p5txt = ((r"contagens $n_{GA}=%d$, $n_{\mathrm{ant}}=%d$, razão $%s$ (bootstrap mediana $%s$)" % (
229430          _p5["n_GA_cone"], _p5["n_antipode_cone"], _sci(_p5["density_ratio_antipode_over_GA"], 3),
229431          _sci(_p5["bootstrap"]["median"], 3))) if _p5.get("ok") else
````
