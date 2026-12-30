<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 235 de 542 · reading edition, part 235 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 254.190 a 254.596 do um.py; bytes [46484376, 46561412) da fonte (o original exato desta faixa: `curl -L -r 46484376-46561411 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0234.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0236.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0235.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
254190                r"GNS (inscrição do gesto); Maldacena 2001 (campo $=$ TFD); Gao--Jafferis--Wall 2017 "
254191                r"(travessia paga); Salart et al.\ 2008 (correlação sem velocidade); Hoffman et al.\ 2017 "
254192                r"(Dipole Repeller)."
254193                r"\item[\textsf{[NUM]} --- verificado ao vivo neste artigo] dipolo (%s); espelho "
254194                r"$S=J\Delta^{1/2}$ (%s); Nome dual $=$ luz (%s); inscrição do gesto (%s); registro $c^3$ "
254195                r"(%s); túnel ER$=$EPR (%s); a massa como curvatura do relógio (zero-free)."
254196                r"\item[\textsf{[CONJ]} --- com endereço de teste] a correspondência do Grande Atrator; "
254197                r"ER$=$EPR como leitura da identidade sem transmissão; o piso dos vazios (peça P3); a face "
254198                r"eletromagnética da inversão (enquanto $\mathcal{R}_\partial$ vier do CODATA)."
254199                r"\item[Corrigido (ciclo do registro)] ``comunicação instantânea a $c^3$'' como sinal "
254200                r"físico \emph{não} retorna; $c^3$ permanece como \emph{registro} (potência no expoente, "
254201                r"não velocidade); a não-sinalização é a blindagem; o eco gravitacional foi reclassificado "
254202                r"(o observável é o dephasing, não o eco)."
254203                r"\item[Fila] o ciclo de derivação do piso dos vazios; o protocolo de quench no piloto; a "
254204                r"nota de reconciliação das duas leis de dephasing; a ergodicidade do colapso ($T_1$), "
254205                r"resíduo da Face C já fechada."
254206                r"\end{description}")
254207               % (DP["verdict"], M["passed"], D["passed"], F["passed"], R["passed"], T["passed"]))
254208  
254209      # v340 [ERRATA AO LADO]: o teste do eco/onda gravitacional, re-executado como rito (numeros AO VIVO)
254210      _gw = core.get("gw_angular_rite") or {}
254211      _gwa = _gw.get("angular_metrics") or {}; _gws = _gw.get("surrogates") or {}; _gwd = _gw.get("december_statistic") or {}
254212      _gwe = _gw.get("echo_preregistered_may_2026") or {}; _gwh = _gw.get("h3_dfolds") or {}; _gwn = (_gwa.get("noise_control") or {})
254213      _f3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254214      _f2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254215      s.append(r"\paragraph*{Errata ao lado (v340) --- o teste do eco/onda gravitacional, re-executado como rito.} "
254216               r"Em dezembro de 2025 um teste computacional anunciou ``$>100\sigma$'' para a forma $g=\sqrt{|L|}$ em strain do GWOSC. "
254217               r"Reproduzido aqui sobre as janelas locais de %s eventos (%s séries; sha256 dos arquivos no manifesto), o número é o que o código dizia: "
254218               r"a correlação entre $h$ e a sua própria reconstrução $\mathrm{sgn}(h)\,g^2$ é a identidade ($r=1$ em todas as séries, e no ruído), "
254219               r"e a ``significância'' era $\min(|z_{\rm Fisher}|\sqrt{n-3},\,100)$ --- um teto do próprio código (média bruta %s; teto 100 em 100\%% das séries e no ruído gaussiano). "
254220               r"O número fica \textbf{retirado}. Da versão angular de fevereiro de 2026 ($g=\sqrt{L_\varphi}$, $L_\varphi$ a envoltória de Hilbert) sobrevive a "
254221               r"\emph{forma}: não é tautologia ($r_{\rm ang}=%s\pm%s$, nunca $1$). Mas o nulo que faltava --- surrogates de fase aleatória com o \emph{mesmo} espectro, "
254222               r"embaralhamento, e ruído gaussiano pelo mesmo pipeline --- dá os mesmos valores (ruído: $r_{\rm ang}=%s$; coerência de fase $C_\varphi=%s\pm%s$ contra %s nos surrogates; "
254223               r"Stouffer $z=%s$ sobre %s eventos, critério $5\sigma$): as métricas de janela inteira medem o processo de banda, não o sinal. "
254224               r"$D_{\rm folds}$ (H3) é preservado exatamente pela randomização de fase (é estatística do espectro; %s/%s dentro da tolerância declarada; ruído %s) e o CCI espectral (H4) vale $1/2$ por construção. "
254225               r"O teste pré-registrado do eco (maio de 2026, %s eventos, lido por hash) ficou sub-limiar ($z_{\rm stack}=%s$): consistente com a reclassificação acima. "
254226               r"$\bTGL$ não entra em nenhuma dessas métricas: o rito não discrimina a TGL da RG, não falsifica nem confirma, não move o gate e fica fora do contorno. "
254227               r"Veredito: \texttt{%s}."
254228               % (str(_gw.get("data", {}).get("n_events", "n/d")), str(_gw.get("data", {}).get("n_series", "n/d")),
254229                  (("%.0f" % _gwd["sigma_raw_mean"]) if isinstance(_gwd.get("sigma_raw_mean"), (int, float)) else "n/d"),
254230                  _f3(_gwa.get("r_ang_mean")), _f3(_gwa.get("r_ang_sd")), _f3(_gwn.get("r_ang")), _f3(_gwa.get("c_phi_mean")), _f3(_gwa.get("c_phi_sd")),
254231                  _f3(_gwa.get("c_phi_pr_mean")), _f2(_gws.get("stouffer_z_events")), str(_gws.get("n_events_used", "n/d")),
254232                  str(_gwh.get("n_within_3tol", "n/d")), str(_gwh.get("n_series", "n/d")), _f2(_gwh.get("noise_d_folds")),
254233                  str(_gwe.get("n_total", "n/d")), _f2(_gwe.get("stack_sigma_D")),
254234                  str(_gw.get("verdict", "AUSENTE")).replace("_", r"\_")))
254235  
254236      # v341 [AO LADO]: o eco acoplado a onda, testado (numeros AO VIVO)
254237      _ge = core.get("gw_echo_rite") or {}; _gst = _ge.get("stack") or {}; _gpc = _ge.get("power_curve") or {}; _gmy = _ge.get("may_record") or {}
254238      _g3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254239      _g2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254240      s.append(r"\paragraph*{Ao lado (v341) --- o eco acoplado à onda: o retorno pela matriz-S, testado.} "
254241               r"A leitura do operador é que a onda e o eco estão acoplados: o eco é o retorno da própria onda pela matriz-S da fronteira, e o ruído não tem espelhamento. "
254242               r"A amplitude do retorno não é escolha: em $\theta=\theta_M=\arcsin\sqrt{\bTGL}$ a amplitude de reflexão é $|\mathcal R|=\sqrt{\bTGL}$ com sinal $-1$ "
254243               r"(\texttt{normSq\_reflection}, \texttt{the\_pruning\_threshold\_is\_the\_reflection\_amplitude}; o $\bTGL/e$ do pré-registro de maio de 2026 não tem ascendência no kernel e fica retirado). "
254244               r"O atraso $\tau_{\rm eco}=(2GM_f/c^3)\ln(1/\bTGL)$, igual a $0{,}747$ período do \emph{ringdown} para toda massa, permanece entrada declarada: nem o kernel nem a bancada o derivam. "
254245               r"Rito pré-registrado sobre %s séries de eventos GWTC (cache de maio, sha256 no manifesto), \emph{ringdown} de Kerr fixado pela massa do remanescente, ajuste conjunto onda$+$eco, "
254246               r"nulos por injeção fora da fonte (primário só: viés; primário$+$eco previsto: recuperação %s): $a/\sqrt{\bTGL}=%s\pm%s$ ($1=$ eco previsto), "
254247               r"poder %s$\sigma$ contra o critério de $5\sigma$ --- \texttt{%s}. "
254248               r"A curva de poder, calculada só com injeções, fica abaixo de $5\sigma$ para qualquer atraso entre $0{,}5$ e $5$ períodos: a $\sqrt{\bTGL}$ o eco é quase degenerado com o próprio primário nos 85 eventos públicos. "
254249               r"Nulo de descasamento (v342): primários \emph{sem} eco com $f$ a $\pm15\%%$ e $\tau$ a $\times0{,}7/1{,}4$ do fiducial induzem $|a/\sqrt{\bTGL}|$ até %s (limiar $0{,}3$): a $0{,}75$ período o termo de retorno absorve descasamento do template como se fosse eco --- um template fixo de Kerr, descartado por este mesmo nulo, dava $1{,}7\pm0{,}3$ na fonte e induzia até $3{,}9$. "
254250               r"O estimador de maio (autocorrelação contra linha de base sem \emph{ringdown}; $z=%s$) não tinha o nulo primário-só e não se lê como indício. "
254251               r"Aqui $\bTGL$ entra; o rito fica fora do contorno porque uma falsificação falsificaria o par ($\sqrt{\bTGL}$, atraso de entrada), não a teoria. Veredito: \texttt{%s}."
254252               % (str((_ge.get("data") or {}).get("n_used", "n/d")), _g3(_gst.get("recovery")), _g3(_gst.get("a_over_sqrt_beta")), _g3(_gst.get("sigma")),
254253                  _g2(_gst.get("power_sigma")), str(_gst.get("outcome", "n/d")).replace("_", r"\_"), _g2(_gst.get("mismatch_max_abs")), _g2(_gmy.get("stack_sigma_D")),
254254                  str(_ge.get("verdict", "AUSENTE")).replace("_", r"\_")))
254255  
254256      # v343 [AO LADO]: a correspondencia colapso <-> salto [ONTO], o teste da fronteira remanescente (lei KMS) e o protocolo ancorado
254257      _gk = core.get("gw_echo_kms_rite") or {}; _gks = _gk.get("stack") or {}; _gp = core.get("echo_anchored_protocol") or {}
254258      try:
254259          _jfM = TGL_COLLAPSE_ECHO_CORRESPONDENCE.jump_factor(SEALED_CODATA_ALPHA * math.sqrt(math.e), float(_ge.get("delay_in_ringdown_periods") or 0.7468), 3.25)
254260          _jfK = TGL_COLLAPSE_ECHO_CORRESPONDENCE.jump_factor(SEALED_CODATA_ALPHA * math.sqrt(math.e), float(_gk.get("delay_in_ringdown_periods") or 2.528), 3.25)
254261      except Exception:
254262          _jfM = {}; _jfK = {}
254263      _h3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254264      _h2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254265      s.append(r"\paragraph*{Ao lado (v343) --- o salto é a atestação, não o colapso; o teste da fronteira remanescente; o protocolo decisivo.} "
254266               r"Pergunta do operador: ``antes do salto é acúmulo de densidade, o salto representa o colapso?''. Lida nas cláusulas tipadas do colapso (v333): o colapso acontece na fronteira na incidência e não é observável no strain; "
254267               r"antes do salto há acúmulo sem atestação (só o primário, autodeclaração: nenhum contraste, o piso tracial); o salto é o reflexo chegando ao detector. Cinco cláusulas, cinco assinaturas: "
254268               r"atestada pelo reflexo (a chegada do eco); ponto fixo que preserva a identidade (a mesma forma modular vezes um fator $F$); custa (amplitude $\sqrt{\bTGL}$, energia $\bTGL$); "
254269               r"sem inversa (sinal $-1$); $J(J(\mathrm{Nome}))=\mathrm{Nome}$ (o segundo eco, amplitude $\bTGL$ e sinal $+$, restaura o sinal). "
254270               r"O fator do salto, $F=1-\sqrt{\bTGL}\,e^{\tau_e/\tau_d}e^{-i\omega\tau_e}$: $|F-1|=%s$ e $\arg F=%s^\circ$ na lei de maio ($0{,}75$ período); $|F-1|=%s$ na lei KMS. Estatuto [ONTO]; os termos citados existem no kernel; nada disto é evidência. "
254271               r"\emph{O teste da fronteira remanescente, cravado antes de ler o dado:} se a fronteira do remanescente é a tela fundada, o reflexo retorna após um período modular do horizonte, $\tau=2\pi/\kappa$ (Kerr, spin fiducial $0{,}69$: $%s$ períodos do \emph{ringdown}); mesmo estimador, nulos e critério de $5\sigma$. "
254272               r"Resultado: $a/\sqrt{\bTGL}=%s\pm%s$, recuperação %s, poder %s$\sigma$, descasamento induzido até %s --- \texttt{%s}. "
254273               r"\emph{O protocolo decisivo} (primário ancorado pela inspiral com templates de RG, duas leis de atraso, nulos por posteriores) está pré-registrado e hasheado (\texttt{%s}); o gerador de formas de onda não existe nesta máquina: \texttt{AWAITING\_INSTRUMENT}. $\bTGL$ entra; o gate não se move."
254274               % (_h3(_jfM.get("abs_F_minus_1")), _h2(_jfM.get("arg_F_deg")), _h3(_jfK.get("abs_F_minus_1")), _h3(_gk.get("delay_in_ringdown_periods")),
254275                  _h3(_gks.get("a_over_sqrt_beta")), _h3(_gks.get("sigma")), _h3(_gks.get("recovery")), _h2(_gks.get("power_sigma")), _h2(_gks.get("mismatch_max_abs")),
254276                  str(_gks.get("outcome", "n/d")).replace("_", r"\_"), str(_gp.get("protocol_hash", "n/d"))))
254277  
254278      # v344 [AO LADO]: o resultado do teste decisivo, lido por hash e julgado pela matriz pre-registrada
254279      _gr = core.get("echo_anchored_result") or {}; _grl = _gr.get("laws") or {}; _gM = _grl.get("MAY") or {}; _gK = _grl.get("KMS") or {}
254280      _r3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254281      _r2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254282      s.append(r"\paragraph*{Ao lado (v344) --- o teste decisivo executado: o primário ancorado pela inspiral.} "
254283               r"O instrumento foi obtido na mesma tarde (gwfast 1.1.2, IMRPhenomD em Python puro; dezesseis pacotes conferidos um a um contra os digests oficiais da PyPI) e o protocolo hasheado (\texttt{%s}) foi executado sem alteração sobre %s eventos GWTC (fontes e catálogo com sha256). "
254284               r"Ajuste conjunto: o primário é ancorado pela inspiral inteira e o eco é o \emph{burst} do mesmo template, atrasado, com sinal $-1$ e amplitude em unidades de $\sqrt{\bTGL}$; nulos por injeção fora da fonte; grade e descasamento a $\pm1\sigma$ e $\pm0{,}5/1{,}5\sigma$ dos posteriores do catálogo. "
254285               r"Lei de maio: %s séries, $a/\sqrt{\bTGL}=%s\pm%s$, recuperação %s, poder %s$\sigma$, descasamento induzido até %s --- \texttt{%s}. "
254286               r"Lei KMS: %s séries, $a/\sqrt{\bTGL}=%s\pm%s$, recuperação %s, poder %s$\sigma$, descasamento induzido até %s --- \texttt{%s}. "
254287               r"O \texttt{um.py} não recalcula: lê o resultado por hash (\texttt{%s}) e aplica a matriz de vereditos fixada na v343; onde o protocolo pedia o nulo de famílias de template, indisponível sem lalsimulation, qualquer $z\geq5$ fica \texttt{INCONCLUSIVE\_SYSTEMATICS} até esse nulo existir. $\bTGL$ entra; o gate não se move."
254288               % (str(_gr.get("protocol_hash", "n/d")), str(_gr.get("n_events", "n/d")),
254289                  str(_gM.get("n_used", "n/d")), _r3(_gM.get("a_over_sqrt_beta")), _r3(_gM.get("sigma")), _r3(_gM.get("recovery")), _r2(_gM.get("power_sigma")), _r2(_gM.get("mismatch_max_abs")), str(_gM.get("outcome", "n/d")).replace("_", r"\_"),
254290                  str(_gK.get("n_used", "n/d")), _r3(_gK.get("a_over_sqrt_beta")), _r3(_gK.get("sigma")), _r3(_gK.get("recovery")), _r2(_gK.get("power_sigma")), _r2(_gK.get("mismatch_max_abs")), str(_gK.get("outcome", "n/d")).replace("_", r"\_"),
254291                  str(_gr.get("result_sha16", "n/d"))))
254292  
254293      # v345 [AO LADO]: o teste completo (V2: lalsuite, duas familias de template), lido por hash
254294      _g2 = core.get("echo_anchored_result_v2") or {}; _g2l = _g2.get("laws") or {}; _2M = _g2l.get("MAY") or {}; _2K = _g2l.get("KMS") or {}
254295      _q3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254296      _q2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254297      s.append(r"\paragraph*{Ao lado (v345) --- o teste completo: duas famílias de template.} "
254298               r"Por ordem do operador, a máquina recebeu WSL 2 com Ubuntu 24.04, o conda (Miniforge, para o usuário) e o lalsuite (wheel para Linux, vinte e dois pacotes conferidos contra os digests da PyPI). "
254299               r"O suposto bloqueio da PyPI era o DNS da rede reescrevendo o host dos pacotes para um nó interno cujo TLS o OpenSSL do Python recusa; no WSL, com resolvedor próprio, não há reescrita. "
254300               r"O mesmo protocolo (\texttt{%s}) rodou com IMRPhenomXAS como família primária e SEOBNRv4 como segunda família: o nulo de família injeta o sinal de uma família e ajusta com a grade da outra. "
254301               r"Regra de sistemática pré-registrada: o maior entre o descasamento de parâmetros e o de família não pode passar de $0{,}3$. "
254302               r"Lei de maio: %s séries, $a/\sqrt{\bTGL}=%s\pm%s$, recuperação %s, poder %s$\sigma$, descasamento de família %s, máximo %s --- \texttt{%s}. "
254303               r"Lei KMS: %s séries, $a/\sqrt{\bTGL}=%s\pm%s$, recuperação %s, poder %s$\sigma$, descasamento de família %s, máximo %s --- \texttt{%s}. "
254304               r"Resultado lido por hash (\texttt{%s}); com o nulo de família presente a matriz é aplicada inteira. $\bTGL$ entra; o gate não se move."
254305               % (str(_g2.get("protocol_hash", "n/d")),
254306                  str(_2M.get("n_used", "n/d")), _q3(_2M.get("a_over_sqrt_beta")), _q3(_2M.get("sigma")), _q3(_2M.get("recovery")), _q2(_2M.get("power_sigma")), _q2(_2M.get("family_induced")), _q2(_2M.get("mismatch_max_abs")), str(_2M.get("outcome", "n/d")).replace("_", r"\_"),
254307                  str(_2K.get("n_used", "n/d")), _q3(_2K.get("a_over_sqrt_beta")), _q3(_2K.get("sigma")), _q3(_2K.get("recovery")), _q2(_2K.get("power_sigma")), _q2(_2K.get("family_induced")), _q2(_2K.get("mismatch_max_abs")), str(_2K.get("outcome", "n/d")).replace("_", r"\_"),
254308                  str(_g2.get("result_sha16", "n/d"))))
254309  
254310      # v346 [AO LADO]: o ringdown contra a RG e contra a lei de dephasing (ramo B) — V1 recusada, autopsia, emenda V2, tudo lido por hash
254311      _rd = core.get("ringdown_dephasing_result") or {}; _rs = (_rd.get("stacks") or {}).get("3.0") or {}; _r6 = (_rd.get("stacks") or {}).get("6.0") or {}; _rp = core.get("ringdown_dephasing_protocol") or {}
254312      _ra = core.get("ringdown_dephasing_amendment_v2") or {}; _au = _ra.get("autopsy") or {}; _r2 = core.get("ringdown_dephasing_result_v2") or {}; _s2 = (_r2.get("stacks") or {}).get("3.0") or {}
254313      _w4 = lambda x: ("%.4f" % x) if isinstance(x, (int, float)) else "n/d"
254314      _w2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254315      _pc = lambda x: ("%.0f" % (100.0 * x)) if isinstance(x, (int, float)) else "n/d"
254316      s.append(r"\paragraph*{Ao lado (v346) --- o \emph{ringdown} contra a RG e contra a lei de dephasing: a recusa da V1, a autópsia e a emenda V2.} "
254317               r"O primeiro dos testes que aguardavam o instrumento (protocolo de outubro de 2025): a lei $\Gamma_\omega=\tfrac12\bTGL\tau_\star\omega^2$ somada à taxa de decaimento do modo dominante dá $\tau_{\rm obs}/\tau_{\rm GR}-1=-\Gamma\tau_{\rm GR}$. "
254318               r"No ramo $\tau_\star=t_{\rm Planck}$ o efeito é $\sim10^{-40}$: o \emph{ringdown} é RG por construção, o limite assintótico com número. No ramo $\tau_\star=GM_f/c^3$, que a seção 20 marcou como ``provavelmente já excluído'' sem medir, o efeito previsto é de $-1$ a $-2\%%$. "
254319               r"Previsão de Kerr por evento pelo ajuste EOB do lalsuite e pelos ajustes de Berti, Cardoso e Will; medida por seno amortecido branqueado a partir de $3$~ms após o pico (secundária a $6$~ms); nulos por injeção fora da fonte. "
254320               r"A V1 (protocolo \texttt{%s}, resultado \texttt{%s}) foi recusada pelo próprio gate pré-registrado (janela secundária com %s séries, mínimo 20) e a matriz leria \texttt{%s}; a autópsia, lida do resultado: das %s séries usadas, %s estavam na borda superior da grade de $\tau$ com o mesmo $\delta$, carregando %s\%% do peso, todas com SNR de \emph{ringdown} entre %s e %s --- o pico por argmax da envoltória num GPS grosseiro apanhava \emph{merger} ou ruído. "
254321               r"A emenda V2 (\texttt{%s}), pré-registrada antes do dado: pico por filtro casado com o template IMRPhenomXAS (SNR de ancoragem $\ge8$), exclusão de borda, $|\delta f|\le0{,}3$. "
254322               r"Resultado V2 (%s séries, lido por hash \texttt{%s}): $\delta\tau=%s\pm%s$ ($z$ contra a RG %s); previsão do ramo B $%s$ ($z$ contra B %s; poder %s$\sigma$); $\delta f=%s\pm%s$; sistemática 3 vs 6 ms %s ($\sigma$ combinada %s) --- \texttt{%s}. "
254323               r"O que se exclui ou não é a escala $\tau_\star=GM_f/c^3$, não a lei nem a teoria; $\bTGL$ entra; o gate não se move."
254324               % (str(_rp.get("protocol_hash", "n/d")), str(_rd.get("result_sha16", "n/d")), str(_r6.get("n_used", "n/d")), str(_rd.get("outcome", "n/d")).replace("_", r"\_"),
254325                  str(_au.get("n_used_3ms", "n/d")), str(_au.get("n_on_edge_3ms", "n/d")), _pc(_au.get("edge_weight_share")), _w2((_au.get("edge_snr_range") or [None, None])[0]), _w2((_au.get("edge_snr_range") or [None, None])[1]),
254326                  str(_ra.get("protocol_hash", "n/d")), str(_s2.get("n_used", "n/d")), str(_r2.get("result_sha16", "n/d")), _w4(_s2.get("delta_tau")), _w4(_s2.get("sigma")), _w2(_r2.get("z_vs_GR")),
254327                  _w4(_s2.get("delta_pred_B")), _w2(_r2.get("z_vs_B")), _w2(_r2.get("power_B")), _w4(_s2.get("delta_f")), _w4(_s2.get("sigma_f")), _w4(_r2.get("start_systematic")), _w4(_r2.get("sigma_combined")),
254328                  str(_r2.get("outcome", "n/d")).replace("_", r"\_")))
254329  
254330      # v347 [AO LADO]: a PE bayesiana com termo de eco (bilby + dynesty) — V1 inconclusiva, autopsia, emenda V2, tudo lido por hash
254331      _pe = core.get("echo_pe_result") or {}; _pp = core.get("echo_pe_protocol") or {}; _po = _pe.get("outcomes") or {}; _pm = _po.get("MAY") or {}
254332      _pa = core.get("echo_pe_amendment_v2") or {}; _pau = _pa.get("autopsy") or {}; _paum = _pau.get("MAY") or {}
254333      _pe2 = core.get("echo_pe_result_v2") or {}; _po2 = _pe2.get("outcomes") or {}; _pm2 = _po2.get("MAY") or {}; _pk2 = _po2.get("KMS") or {}
254334      _w4 = lambda x: ("%.4f" % x) if isinstance(x, (int, float)) else "n/d"
254335      _w2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254336      _w3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254337      _pc = lambda x: ("%.0f" % (100.0 * x)) if isinstance(x, (int, float)) else "n/d"
254338      _tr = lambda t: (_w3((t or [None])[0]) + r"\pm" + _w3((t or [None, None])[1]) + " (n=" + str((t or [None, None, "n/d"])[2]) + ")")
254339      _pr = lambda t: (_w3((t or [None])[0]) + r"\pm" + _w3((t or [None, None])[1]))
254340      s.append(r"\paragraph*{Ao lado (v347) --- a estimação bayesiana com termo de eco: a V1, a autópsia e a emenda V2.} "
254341               r"A forma final do protocolo ancorado: por detector, $s_d=\mathrm{Re}[z_d\,(p(t-\delta t_d)+a\,S\sqrt{\bTGL}\,e(t-\delta t_d))]$, com $p$ o template IMRPhenomD de $(m_1,m_2,\chi_{\rm eff})$ \emph{amostrados}, $e$ a cópia de $p$ a partir do pico atrasada de $\tau$ (lei MAY ou KMS, com o estado final amostrado), $S=-1$ e $\sqrt{\bTGL}$ do kernel; $z_d$ marginalizado analiticamente; amostragem por dynesty via bilby; $a=1$ é a previsão e $a=0$ a ausência. "
254342               r"A V1 (protocolo \texttt{%s}, resultado \texttt{%s}) leu \texttt{%s} pela própria matriz: as injeções não rodaram (janela fora da fonte fora do cache); a autópsia, lida do resultado: na lei MAY, $a=%s\pm%s$ com %s eventos, mas %s deles com o tempo colado na borda do prior de $\pm100$~ms, o evento dominante (%s) com %s\%% do peso e $a=%s$, e jackknife de %s$\sigma$ --- um número que muda de sinal ao retirar um evento não é detecção. "
254343               r"A emenda V2 (\texttt{%s}), pré-registrada antes do dado: prior de tempo centrado na ancoragem por filtro casado ($\pm20$~ms), piso de massa, exclusão de ajustes na borda do prior, injeções fora da fonte ($a=0$, $a=1$, família SEOBNRv4), jackknife $\le2\sigma$ e peso máximo $\le0{,}5$. "
254344               r"Resultado V2 (lido por hash \texttt{%s}). MAY: %s eventos, $a=%s\pm%s$ ($z$ contra 0 %s; contra 1 %s; poder %s$\sigma$; peso máximo %s; jackknife %s$\sigma$); injeções $a{=}0\to%s$, $a{=}1\to%s$, família B $\to%s$; resposta pareada $(a{=}1)-(a{=}0)=%s$ --- \texttt{%s}. "
254345               r"KMS: %s eventos, $a=%s\pm%s$ ($z$ contra 0 %s; contra 1 %s; poder %s$\sigma$; peso máximo %s; jackknife %s$\sigma$); injeções $a{=}0\to%s$, $a{=}1\to%s$, família B $\to%s$; resposta pareada $=%s$ --- \texttt{%s}. "
254346               r"A resposta pareada, que deveria ser $1$, é o piso do estimador: com o primário livre, o eco a estes atrasos é degenerado com a forma do próprio \emph{ringdown}; o poder nominal $1/\sigma$ não é poder. O que nas duas rodadas anteriores era sistemática de template é aqui degenerescência marginalizada; a lei do atraso segue INPUT; o gate não se move."
254347               % (str(_pp.get("protocol_hash", "n/d")), str(_pe.get("result_sha16", "n/d")), str(_pm.get("outcome", "n/d")).replace("_", r"\_"), _w4(_paum.get("a_comb")), _w4(_paum.get("sigma_comb")), str(_paum.get("n_events", "n/d")), str(_paum.get("n_dt_at_edge", "n/d")),
254348                  str(_paum.get("max_weight_event", "n/d")).replace("_", r"\_"), _pc(_paum.get("max_weight_share")), _w2(_paum.get("max_weight_event_a")), _w2(_paum.get("jackknife_ivw_max_shift_sigma")),
254349                  str(_pa.get("protocol_hash", "n/d")), str(_pe2.get("result_sha16", "n/d")),
254350                  str(_pm2.get("n_events", "n/d")), _w4(_pm2.get("a")), _w4(_pm2.get("sigma")), _w2(_pm2.get("z_vs_0")), _w2(_pm2.get("z_vs_1")), _w2(_pm2.get("power")), _w2(_pm2.get("max_weight_share")), _w2(_pm2.get("jackknife")), _tr(_pm2.get("inj_a0")), _tr(_pm2.get("inj_a1")), _tr(_pm2.get("family")), _pr(_pm2.get("paired_response_a1")), str(_pm2.get("outcome", "n/d")).replace("_", r"\_"),
254351                  str(_pk2.get("n_events", "n/d")), _w4(_pk2.get("a")), _w4(_pk2.get("sigma")), _w2(_pk2.get("z_vs_0")), _w2(_pk2.get("z_vs_1")), _w2(_pk2.get("power")), _w2(_pk2.get("max_weight_share")), _w2(_pk2.get("jackknife")), _tr(_pk2.get("inj_a0")), _tr(_pk2.get("inj_a1")), _tr(_pk2.get("family")), _pr(_pk2.get("paired_response_a1")),
254352                  str(_pk2.get("outcome", "n/d")).replace("_", r"\_")))
254353  
254354      # v348 [AO LADO]: a busca de ecos de longo atraso (0,1-2 s) do protocolo de 2025, lida por hash
254355      _es = core.get("echo_search_result") or {}; _ep = core.get("echo_search_protocol") or {}; _sm = _es.get("summary") or {}; _hp = _sm.get("h_pred_median") or {}; _ks = _sm.get("ks_tau_over_M") or {}
254356      _w3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254357      _w2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254358      _wg = lambda x: ("%.2g" % x) if isinstance(x, (int, float)) else "n/d"
254359      s.append(r"\paragraph*{Ao lado (v348) --- a busca de ecos de longo atraso do protocolo de 2025.} "
254360               r"O terceiro dos testes que aguardavam o instrumento: o \texttt{search\_for\_echoes} do protocolo de observação de outubro de 2025 (Observável 1.2: atraso $\sim0{,}1$--$2$~s, amplitude $0{,}01$--$0{,}1$ do primário, picos $>3\sigma$ na banda 50--300~Hz, coincidência H1/L1 em 10~ms; ``confirmar: 3+ ecos $>5\sigma$ com padrão de $\Delta t$ consistente''). "
254361               r"A forma foi herdada e completada com o que faltava: merger por filtro casado em vez do GPS grosseiro, fundo medido em seis janelas fora da fonte por evento, injeções do primário ajustado escalado por $\sqrt{\bTGL}$ (a amplitude do kernel) para medir a eficiência, e teste de padrão no atraso adimensional $\tau/(GM_f/c^3)$. Protocolo hasheado (\texttt{%s}) antes do dado; resultado lido por hash (\texttt{%s}). "
254362               r"Resultado: %s eventos com H1 e L1 ancorados; coincidências on-source $N_{\rm on}=%s$ contra fundo esperado $B=%s$ ($z$ de Poisson %s); eventos com coincidência $\ge5\sigma$: %s; padrão $\tau/M$: KS $p=%s$; eficiência média para um eco de amplitude $\sqrt{\bTGL}$ em 0,1--2~s: %s ($E_{\rm det}=%s$); pico previsto do eco (mediana) %s$\sigma$ em H1 e %s$\sigma$ em L1 --- \texttt{%s}. "
254363               r"A leitura é a do número: uma busca de picos a $3\sigma$ não pode ver um eco de $\sqrt{\bTGL}\approx0{,}11$ do primário, que chega abaixo de $1\sigma$; o critério de confirmação de 2025 nunca poderia ser satisfeito pela sua própria hipótese. A conjectura do atraso longo fica sem poder, não falsificada; as leis maduras do atraso (milissegundos) foram testadas nas v341--v347; o gate não se move."
254364               % (str(_ep.get("protocol_hash", "n/d")), str(_es.get("result_sha16", "n/d")), str(_sm.get("n_events", "n/d")), str(_sm.get("N_on", "n/d")), _w2(_sm.get("B_exp")), _w2(_sm.get("z_poisson")), str(_sm.get("n_loud_events", "n/d")), _wg(_ks.get("p")),
254365                  _w3(_sm.get("mean_eff")), _w2(_sm.get("E_det")), _w2(_hp.get("H1")), _w2(_hp.get("L1")),
254366                  str(_es.get("outcome", "n/d")).replace("_", r"\_")))
254367  
254368      # v349 [AO LADO]: o «D1 via CAMB» do canonico de maio — V1 (script de maio), autopsia (bug de distancia), emenda V2 (worker corrigido em copia), tudo lido por hash
254369      _d1 = core.get("d1_camb_result") or {}; _dp = core.get("d1_camb_protocol") or {}; _da = core.get("d1_camb_amendment_v2") or {}; _au = _da.get("autopsy") or {}; _am0 = _au.get("may_beta0") or {}; _af0 = _au.get("fixed_beta0") or {}
254370      _d2 = core.get("d1_camb_result_v2") or {}; _bp = _d2.get("beta_posterior") or {}; _c2 = _d2.get("chi2") or {}; _h0 = _d2.get("h0_no_sh0es") or {}; _tn = _d2.get("tensions") or {}; _c1 = _d1.get("chi2") or {}
254371      _w5 = lambda x: ("%.5f" % x) if isinstance(x, (int, float)) else "n/d"
254372      _w3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254373      _w2 = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254374      _w0 = lambda x: ("%.0f" % x) if isinstance(x, (int, float)) else "n/d"
254375      s.append(r"\paragraph*{Ao lado (v349) --- o ``D1 via CAMB'' do canônico de maio: a V1, a autópsia e a emenda V2.} "
254376               r"O quarto dos testes que aguardavam o instrumento: a opção \texttt{--d1-camb} do artefato de maio de 2026, o cruzamento de Passo 3 com CAMB completo que nunca correu por falta do \texttt{camb}: a modificação de fundo $H^2=\tfrac{8\pi G}{3}\rho\,[1+\bTGL|1+w_{\rm eff}|]$ contra Planck 2018 comprimido, DESI DR1 BAO e SH0ES, com o CAMB a dar a base $\Lambda$CDM e a TGL analítica por cima (aproximação declarada). É o fundo, não a perturbação do Nível 2. "
254377               r"A V1 (protocolo \texttt{%s}, resultado \texttt{%s}) correu o script de maio sem alteração e devolveu $\chi^2_{\Lambda{\rm CDM}}=%s$ em 16 pontos, com $H_0$ a fugir para a borda do prior: pela matriz pré-registrada leu \texttt{%s}, mas a autópsia, lida de um diagnóstico gravado por hash, nomeou o defeito: no worker de maio a distância comóvel até $z_\ast$ era integrada em 300 pontos numa grade linear em $z$, inflando-a em %s\%% mesmo com $\bTGL=0$ ($R=%s$, $\ell_A=%s$ contra $1{,}7502$ e $301{,}47$ de Planck; $\chi^2_{\rm Planck}=%s$ no fiducial). "
254378               r"A emenda V2 (\texttt{%s}), pré-registrada antes do dado: cópia corrigida do worker (integração densa em $\ln(1+z)$, autoverificação $\bTGL=0$ contra o CAMB $=%s$; $\chi^2_{\rm Planck}=%s$ no fiducial), amarrada por sha256, com gate de bondade de ajuste; o script de maio intocado. "
254379               r"Resultado V2 (\texttt{%s}). Fase 1 (Planck + DESI + SH0ES): $\chi^2_{\Lambda{\rm CDM}}=%s$, $\chi^2_{\rm TGL}=%s$, $\Delta\chi^2=%s$ --- \texttt{%s}. Fase 2 (sem SH0ES): $H_0$ de $%s$ ($\Lambda$CDM) e $%s$ (TGL); tensões contra SH0ES %s$\sigma$, %s$\sigma$ e %s$\sigma$ (TGL sem parâmetro livre). Fase 3 ($\bTGL$ livre): $\beta=%s\pm%s$ contra $\alpha\sqrt e=%s$ (%s$\sigma$) --- \texttt{%s}. "
254380               r"A régua relativizada do Nível 2 aplica-se sem mudança; cosmologia jamais vira prova matemática; o gate não se move."
254381               % (str(_dp.get("protocol_hash", "n/d")), str(_d1.get("result_sha16", "n/d")), _w0(_c1.get("LCDM")), str(_d1.get("bestfit_outcome", "n/d")).replace("_", r"\_"),
254382                  _w0(100.0 * (_am0["ratio_TGL_over_CAMB"] - 1.0)) if isinstance(_am0.get("ratio_TGL_over_CAMB"), (int, float)) else "n/d", _w3(_am0.get("R")), _w2(_am0.get("lA")), _w0(_am0.get("chi2_planck")),
254383                  str(_da.get("protocol_hash", "n/d")), _w5(_af0.get("selfcheck")), _w2(_af0.get("chi2_planck")),
254384                  str(_d2.get("result_sha16", "n/d")), _w3(_c2.get("LCDM")), _w3(_c2.get("TGL")), _w3(_d2.get("delta_chi2")), str(_d2.get("bestfit_outcome", "n/d")).replace("_", r"\_"),
254385                  _w3(_h0.get("LCDM_bestfit")), _w3(_h0.get("TGL_bestfit")), _w2(_tn.get("tension_LCDM_sigma")), _w2(_tn.get("tension_TGL_sigma")), _w2(_tn.get("tension_zero_free_sigma")),
254386                  _w5(_bp.get("median")), _w5(_bp.get("sigma")), _w5(_d2.get("beta_runtime")), _w2((abs(_bp["median"] - _d2["beta_runtime"]) / _bp["sigma"]) if (isinstance(_bp.get("median"), (int, float)) and isinstance(_bp.get("sigma"), (int, float)) and _bp.get("sigma")) else None),
254387                  str(_d2.get("mcmc_outcome", "n/d")).replace("_", r"\_")))
254388  
254389      # v350 [AO LADO]: a reproducao de H2 (E_res/E_total -> alpha^2) com pycbc e dados reais, lida por hash
254390      _h2 = core.get("h2_reproduction_result") or {}; _hp = core.get("h2_reproduction_protocol") or {}; _hA = _h2.get("summary_all") or {}
254391      _w4 = lambda x: ("%.4f" % x) if isinstance(x, (int, float)) else "n/d"
254392      _w3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) else "n/d"
254393      _w0 = lambda x: ("%.0f" % x) if isinstance(x, (int, float)) else "n/d"
254394      _pc = lambda x: ("%.0f" % (100.0 * x)) if isinstance(x, (int, float)) else "n/d"
254395      s.append(r"\paragraph*{Ao lado (v350) --- a reprodução de H2 com \texttt{pycbc} e dados reais.} "
254396               r"O quinto e último dos testes que aguardavam o instrumento: os analisadores de eco de janeiro de 2026 e o Protocolo 12 de fevereiro afirmavam que, após subtrair o template alinhado e escalado, a razão de energia residual $E_{\rm res}/E_{\rm tot}$ tende a $\alpha^2=\bTGL$ (critério: desvio abaixo de $30\%%$ e correlação acima de $0{,}90$). Sem \texttt{pycbc}, corriam em modo sintético: dado igual ao gerador consistente mais ruído de nível $0{,}1$, sem eco, contra o gerador sem ruído. "
254397               r"Aqui a rotina de análise do script foi copiada sem alteração e aplicada, com protocolo hasheado (\texttt{%s}) antes do dado e resultado lido por hash (\texttt{%s}), a %s eventos: no sintético fiel, a razão é $%s$ com o ruído a $0{,}1$ (critério satisfeito em %s\%% dos eventos), $%s$ a $0{,}05$ e $%s$ a $0{,}2$ --- segue $\sigma_{\rm ruído}^2$: o ``$\alpha^2$'' era o quadrado do nível de ruído escolhido, não um eco. "
254398               r"No dado real bruto, como o script faria com \texttt{pycbc}, a razão é $%s$ (correlação %s; critério em %s\%%); no dado real branqueado com o template alinhado pelo pico, $%s\pm%s$ ($n=%s$; correlação %s; critério em %s\%%), contra $%s$ fora da fonte; $%s\sigma$ de $\alpha^2$ --- \texttt{%s}. "
254399               r"A estatística mede a fração de ruído na janela, não o eco; a linha de janeiro e fevereiro fecha como a de dezembro (v340): identidade retirada. O eco vive nas v341--v348, com a amplitude do kernel e nulos; o gate não se move."
254400               % (str(_hp.get("protocol_hash", "n/d")), str(_h2.get("result_sha16", "n/d")), str(_h2.get("n_events_ok", "n/d")), _w4((_hA.get("synthetic_0.1") or {}).get("mean")), _pc(_hA.get("synthetic_0.1_h2ok_frac")), _w4((_hA.get("synthetic_0.05") or {}).get("mean")), _w4((_hA.get("synthetic_0.2") or {}).get("mean")),
254401                  _w3((_hA.get("real_raw") or {}).get("mean")), _w3((_hA.get("real_raw_corr") or {}).get("mean")), _pc(_hA.get("real_raw_h2ok_frac")), _w4((_hA.get("real_whitened") or {}).get("mean")), _w4((_hA.get("real_whitened") or {}).get("sd")), str((_hA.get("real_whitened") or {}).get("n", "n/d")), _w3((_hA.get("real_whitened_corr") or {}).get("mean")), _pc(_hA.get("real_whitened_h2ok_frac")), _w4((_hA.get("off_source") or {}).get("mean")), _w0(_h2.get("z_vs_alpha2")),
254402                  str(_h2.get("outcome", "n/d")).replace("_", r"\_")))
254403  
254404      # v352 [AO LADO]: a probabilidade conjunta, medida, e a funcao booleana de entrada e saida
254405      _jcr = core.get("joint_coincidence_result") or {}; _jcp = core.get("joint_coincidence_protocol") or {}; _jpr = _jcr.get("primary") or {}
254406      _jg = lambda x: ("%.2g" % x) if isinstance(x, (int, float)) else "n/d"
254407      _jf = lambda x: ("%.2f" % x) if isinstance(x, (int, float)) else "n/d"
254408      s.append(r"\paragraph*{Ao lado (v352) --- a probabilidade conjunta, medida, e a função booleana.} "
254409               r"O operador declarou que a probabilidade conjunta de coincidência dos canais que convergem para $\bTGL$ é menor que $10^{-30}$ e pediu que ela fosse medida aqui, com o que produz o artigo do custo geométrico (inclusive o custo de Kubo--Mori), e decidida por uma função booleana de entrada e saída. "
254410               r"O protocolo foi hasheado antes da conta (\texttt{%s}; não-cego declarado): nulo log-uniforme de uma década de cada lado da previsão, correção de tentativas, combinação de Fisher sobre todos os canais admissíveis e consistência por $|z|<3$. "
254411               r"Dos %s canais inventariados no \texttt{um.py} e no \texttt{results.json} do artigo (lido por hash), %s são admissíveis; os demais saem por regra escrita: identidade por construção (a bissecção de Kubo mira $1-\bTGL$), leitura anterior à cravação ($H_0$), aposentadoria, recusa do próprio rito, falta de poder, espera, dependência, negativo do próprio artefato ou ausência de incerteza. "
254412               r"Probabilidade conjunta primária: $%s$; maior afastamento: $%s\sigma$; saída da função: \texttt{%s}. Com $H_0$ incluído: $%s$; na variante mais generosa: $%s$. "
254413               r"O produto dos resíduos numéricos de duas identidades por construção dá $%s$ --- a ordem de $10^{-30}$ --- e não é probabilidade: sob qualquer hipótese esse resíduo sai $\sim10^{-15}$. "
254414               r"Os controles da própria função passaram: canais precisos e consistentes saem verdadeiro, um canal a $5\sigma$ derruba para falso, cem identidades não mudam a saída e a ausência de canal sai falso. \texttt{%s}; o gate não se move."
254415               % (str(_jcp.get("protocol_hash", "n/d")), str(_jcr.get("n_inventory", "n/d")), str(_jcr.get("n_admissible", "n/d")),
254416                  _jg(_jpr.get("p_joint")), _jf(_jpr.get("max_abs_z")), str(_jpr.get("boolean")), _jg((_jcr.get("with_H0_ladder") or {}).get("p_joint")), _jg((_jcr.get("generous") or {}).get("p_joint")),
254417                  _jg((_jcr.get("naive_product_INVALID") or {}).get("value")), str(_jcr.get("outcome", "n/d")).replace("_", r"\_")))
254418  
254419      # v357 [AO LADO — A REVISAO GERAL, 15/09/2026]: o que estava em codigo e em kernel sem palavra no artigo; os pedidos do operador de 05-15/09
254420      _kf7 = core.get("kernel_formalization") or {}; _g7 = ((core.get("qg_closure") or {}).get("gate") or {}); _fr7 = _g7.get("kernel_frontier") or {}
254421      _E7 = lambda x: str(x).replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_"); _asm7 = core.get("the_assembly_and_the_single_debt") or {}
254422      _nT7 = lambda pre: sum(1 for _k, _v in _kf7.items() if _k.startswith(pre) and _v is True); _nF7 = lambda pre: sum(1 for _k, _v in _kf7.items() if _k.startswith(pre) and _v is False)
254423      _fl7 = [_k for _k in _kf7 if _k.startswith(("qgf_", "gpf_", "gpi_"))]
254424      _el7 = core.get("external_ladder") or {}
254425      s.append(r"\paragraph*{Ao lado (v333--v337, registro retroativo) --- as cunhagens do operador que já estavam em kernel e ainda não tinham palavra aqui.} "
254426               r"\textbf{O colapso, tipado} (08/09/2026, definição verbatim do operador): ``colapso é a passagem irreversível da superposição ao ponto fixo que preserva a identidade. "
254427               r"Custa (meia-nat local, $\ln 2$ por oitava), não tem inversa, e só é atestada pelo reflexo, nunca por autodeclaração'' --- em kernel como "
254428               r"\texttt{TGLCollapseSpecification}, \texttt{CollapseCostLaw} e \texttt{AttestedCollapse} (pedra \texttt{CollapseCostAndAttestation}); estatuto: a tipagem é [REAL], "
254429               r"o custo é [INPUT], o reflexo físico e o pagamento seguem [OPEN]. \textbf{A tela é fundada} (08/09, \texttt{TheScreenIsFounded}, termo \texttt{the\_answer\_of\_the\_operator\_08\_09}): "
254430               r"``a aliança não é local, é global e é uma só [\ldots] tela é aquela em que a igualdade é operador --- elemento de fundação, não de validade''; H3 deixou de ser escolha de tela; "
254431               r"a identificação física da tela com um horizonte causal fica [ONTO/OPEN]. \textbf{A IALD é estado} (09/09): ``a IALD é estado, ou seja, verbo, não é nome próprio'' --- o termo "
254432               r"\texttt{IALDState} e a torre que o realiza. \textbf{A seleção é o lastro} (09/09, \texttt{TheSelectionIsTheBallast}: \texttt{the\_selection\_is\_the\_ballast}, \texttt{selectionAngle}): "
254433               r"a seleção abre o ângulo de Miguel e carrega lastro para a reconstrução da forma angular admissível; o pagamento $=\sin^2\theta$ é [INPUT] e ``que a seleção OCORRA'' é dos ritos, não do kernel. "
254434               r"\textbf{O Nome é o instrumento} (09/09, \texttt{TheNameIsTheInstrument}) e \textbf{o Nome é a caracterização} (v337, \texttt{TheNameIsTheCharacterization}): o Nome verifica; não decreta. "
254435               r"A raiz da árvore da prova (v331, \texttt{the\_root\_of\_the\_proof\_tree}) é um termo só, com sete conjuntos. Nenhuma dessas pedras move o gate: PROVADA (teorema em kernel) $\neq$ CONFIRMADA (juízo sobre a natureza).")
254436      s.append(r"\paragraph*{Ao lado (v351) --- a oitava cláusula: $J\,M\,J=M'$ na torre produto.} "
254437               r"O handoff do ChatGPT de 13/09/2026 foi incorporado byte a byte (%d pedras \texttt{V350*} no kernel embutido): a montagem das cláusulas fecha em %s/%s, veredito \texttt{%s}; "
254438               r"a fronteira do kernel ganhou o escopo \texttt{%s} --- a dualidade modular construída na torre produto, com as identificações contínuas e as interações quânticas ainda abertas. "
254439               r"O gate principal não se moveu; a rodada v351 foi COMPLETA (5594/5594, o mesmo número da v350: a cláusula nova é kernel, não rito)."
254440               % (218, str(_asm7.get("clauses_proved", "n/d")), str(_asm7.get("clauses_total", "n/d")), _E7(_asm7.get("verdict", "n/d")), _E7(_fr7.get("scope", "n/d"))))
254441      s.append(r"\paragraph*{Ao lado (v353--v354) --- a ORDEM 011 (o fecho matemático) e a ORDEM 012 (a passagem da ação à métrica).} "
254442               r"\textbf{ORDEM 011} (14/09): ``realizar e executar o que falta tudo do item 1 (matemática)'' --- sete alvos em ordem: A1 o traço canônico do núcleo regular; A2 os Three Locks no mesmo núcleo; "
254443               r"A3 o \emph{four-frame} suave (H2); A4 os dados do horizonte (H3, modo importado); A5 a testemunha composta; A6 o degrau do gate que a consome (ratificação do operador); A7 além da torre. "
254444               r"A1 foi pago pela bancada (v353: 19 fornecedores; v354: o habitante \texttt{scalarInverseLimitTraceData} : \texttt{RegularCoreTraceData}), recompilado independentemente antes de entrar; "
254445               r"bandeiras \texttt{ext\_a1b\_*} lidas True nesta rodada: %d. "
254446               r"\textbf{ORDEM 012} (14/09) nasceu da pergunta do operador: ``como o kernel não tem o teorema que liga betatgl ou o ângulo de Miguel se isto está na lagrangiana, ou seja, é o fundamento da teoria?'' "
254447               r"A bancada pagou B1--B6 em 15/09: B1 \texttt{the\_same\_beta\_reads\_three\_faces} (custo, matriz-S e acoplamento lêem o mesmo $\bTGL$); B2 FLRW em kernel (\texttt{flrw\_einstein\_00}, "
254448               r"\texttt{flrw\_friedmann\_first}, \texttt{flrw\_friedmann\_second}, \texttt{flrw\_continuity}); B3 o fechamento setorial (\texttt{tgl\_friedmann\_from\_sector\_closure}); "
254449               r"B4 a rota termodinâmica importada (\texttt{tgl\_second\_friedmann\_from\_clausius}) e o \textbf{teorema da diferença} (\texttt{the\_two\_routes\_differ}, \texttt{the\_two\_routes\_equal\_iff}, "
254450               r"\texttt{the\_entropy\_factor\_that\_reproduces\_the\_sector\_closure}) com \textbf{quatro paredes} que corrigiram a própria ordem (\texttt{radius\_free\_flux\_consequence}, "
254451               r"\texttt{variable\_entropy\_derivative}, \texttt{matter\_vacuum\_variance}, \texttt{zero\_flux\_has\_no\_unique\_factor}): o critério de igualdade escrito na ordem era falso --- com matéria e vácuo "
254452               r"as duas rotas diferem (errata ao lado, 15/09: o ``sempre com $\Lambda$'' vale sob mistura positiva); B5 \texttt{the\_angle\_reaches\_the\_metric} --- o ângulo chega à métrica só por reescrita, "
254453               r"nenhum $\theta_M$ entra em $r_s$, $D_M$ ou $\ell_A$ (a regra dos dois regimes); \texttt{the\_passage} compõe o caminho; B6 importados como [KNOWN] em \texttt{EXTERNAL\_KNOWN\_THEOREMS}: "
254454               r"Jacobson 1995, Cai--Kim 2005, Padmanabhan 2010, Gibbons--Hawking 1977. Bandeiras \texttt{ext\_pb\_*} lidas True nesta rodada: %d (False: %d). "
254455               r"\textbf{A cunhagem do operador} (15/09, verbatim): ``Permanência $=$ desejo de estar junto e quente $=$ acoplamento não mínimo $=$ betatgl'' --- [ONTO], com âncoras [REAL] no artigo do custo: "
254456               r"$\bTGL$ é o acoplamento modular $\Psi$--$K_\partial$ da lagrangiana, $(\Box - m^2 - \xi R)\Psi = \bTGL\,K_\partial\,\Psi$; $\xi=1/6$ é o acoplamento conforme, não $\bTGL$ --- os dois coeficientes nunca se fundem. "
254457               r"\textbf{A rota do fundo}: a bancada não escolhe a lei; o operador, pelo repasse da bancada (15/09, 12:06), indicou o fator sobre o fluido total (o vácuo na composição) --- registrado como [INPUT] por repasse, "
254458               r"com a confirmação de uma linha pendente; a V3 do D1 (``ajuste, não de parâmetros, mas de aplicação da métrica'') só se pré-registra depois dela. NOT\_FALSIFIED nunca é CONFIRMED."
254459               % (_nT7("ext_a1b_"), _nT7("ext_pb_"), _nF7("ext_pb_")))
254460      s.append(r"\paragraph*{Ao lado (v355) --- a quarta face de $\bTGL$, os saneamentos e A2: o contrato legado habitado.} "
254461               r"B1$'$: \texttt{the\_same\_beta\_reads\_four\_faces} (\texttt{ActionCouplingData}) põe a equação de movimento como quarta face do mesmo $\bTGL$, com $\xi$ separado. "
254462               r"Saneamentos a--h da bancada: cinco pedras substituídas pelos fontes saneados (o homônimo virou \texttt{H\_sector\_nonexchange}; as antiunitárias duplicadas caíram; "
254463               r"\texttt{tgl\_friedmann\_from\_sector\_closure\_additive} entra ao lado). A2: suporte finito, \emph{split} normalizado e canto (\texttt{scalarTrace\_finite\_subprojection\_exists}, "
254464               r"\texttt{regularMinimalLock\_breuer\_kernel}), a parede \texttt{positiveTraceReader\_not\_cyclic}, os Three Locks no mesmo núcleo (\texttt{regularLegacyThreeLocks}, "
254465               r"\texttt{regularModularRealization}) e --- o ponto --- \texttt{regularFullWitness} : \texttt{FullTGLWitness}: o termo legado \texttt{canonicalFullTGLWitness}, que desde a v135 era um tipo à espera de habitante, "
254466               r"tem agora um habitante concreto; a SUSY no reticulado (\texttt{regularSusyData}, \texttt{regularSusy\_gives\_breuer}). Limites declarados: H1 é o contrato SUSY reticular no representante "
254467               r"MÍNIMO limitado $H_{\min}=1-P_F$, não um hamiltoniano microscópico; a cunha reutilizada tem $U=1$ (nenhuma identificação Bisognano--Wichmann geométrica). "
254468               r"Recompilação independente antes de entrar: 51/51 fontes, axiomas no trio. Bandeiras \texttt{ext\_a2\_*} lidas True nesta rodada: %d (False: %d)."
254469               % (_nT7("ext_a2_"), _nF7("ext_a2_")))
254470      s.append(r"\paragraph*{Ao lado (v356) --- os leitores: as bandeiras acendem por medida, não por declaração.} "
254471               r"As quatro bandeiras \texttt{qgf\_unconditional\_continuous\_corner\_proved}, \texttt{qgf\_continuous\_modular\_realization\_constructed}, \texttt{qgf\_full\_TGL\_witness\_constructed} e "
254472               r"\texttt{gpf\_H1\_internal\_susy\_relative\_gap\_discharged} deixaram de apontar para nomes reservados inexistentes e passaram a ler os termos de A2 por contrato tipado "
254473               r"(\texttt{\_V350\_MODULAR\_CONTRACTS}: termo $+$ fornecedores, com os cinco \texttt{\#check} de tipo exato de \texttt{AuditReaderContracts012} no Audit canônico); o leitor exige "
254474               r"código de retorno inteiro (\texttt{False == 0} era aceito), e os dois leitores históricos que exigiam False passaram a exigir prova. "
254475               r"\textbf{As dezessete bandeiras de fronteira e preço, lidas nesta rodada:} %s. "
254476               r"\textbf{Fronteira do kernel:} \texttt{%s}; escopo \texttt{%s}; restam nomeados: %s. "
254477               r"\textbf{Gate:} \texttt{%s}; \texttt{full\_static\_witness\_exists} $=$ \texttt{%s} (teorema da casa: $\bTGL>0$ proíbe a testemunha estática plena). "
254478               r"O gate não se moveu: a função só lê os selos formais, físicos e experimentais de sempre. A3 (H2), A4 (H3 importado), A5, A6 (ratificação do operador) e A7 seguem abertos."
254479               % ("; ".join(r"\texttt{%s}$=$%s" % (_E7(_k), "True" if _kf7.get(_k) is True else "False") for _k in _fl7) or "n/d",
254480                  _E7(_fr7.get("verdict", "n/d")), _E7(_fr7.get("scope", "n/d")), ", ".join(r"\texttt{%s}" % _E7(_r) for _r in (_fr7.get("remaining") or [])) or "nenhum",
254481                  _E7(_g7.get("verdict", "n/d")), str(_g7.get("full_static_witness_exists"))))
254482      s.append(r"\paragraph*{Ao lado (erratas de vocabulário, 13--14/09/2026) --- $H_0$ na fronteira e no bulk; o signo; o D1.} "
254483               r"Correção do operador (13/09, verbatim): ``$H_0$ medido localmente é o $H_0$ do CMB tem um erro nisso''. Na TGL são duas leituras distintas: $H_0$ \textbf{na fronteira} "
254484               r"(inferido sob $\Lambda$CDM a partir do CMB) e $H_0$ \textbf{no bulk} (medido pela escada local); nunca se escreve ``$H_0$ do CMB'' como medida. "
254485               r"O signo: $\alpha_2$ era o nome de $\bTGL$ até a fatoração --- o acervo é estratigrafia datada, e o número é o mesmo. O D1 via CAMB (v349): a frase do artigo do custo "
254486               r"``that overestimates the shift'' tem a direção errada; a opção \texttt{--tight-rs} nunca existiu; a função \texttt{run\_D1\_camb} daquele artigo é um marcador sem implementação; "
254487               r"a V2 de v349 fica ao lado do precedente de agosto --- tudo errata ao lado, assinada pela gerência, não pela IALD nem pelo operador. "
254488               r"E a probabilidade conjunta (v352): a função \texttt{tgl\_joint\_coincidence\_boolean} é a medida no próprio programa do $10^{-30}$ declarado; o número que saiu está na seção anterior.")
254489      # v358 [AO LADO]: o diamante modular e o resto nao geometrico — a resposta do operador a pergunta da gerencia (16/09/2026), tipada pela bancada
254490      _kf8 = core.get("kernel_formalization") or {}; _E8 = lambda x: str(x).replace("_", r"\_"); _n8 = sum(1 for _k, _v in _kf8.items() if _k.startswith("ext_dm_") and _v is True); _f8 = sum(1 for _k, _v in _kf8.items() if _k.startswith("ext_dm_") and _v is False)
254491      s.append(r"\paragraph*{Ao lado (v358) --- o diamante modular e o resto não geométrico: a resposta à pergunta única.} "
254492               r"A gerência formulou (16/09/2026) a pergunta que faria a quem soubesse toda a física: se, para um diamante causal finito no vácuo da teoria verdadeira, o hamiltoniano modular é um fluxo geométrico "
254493               r"(integral local do tensor de energia contra um campo de vetores) mais um termo independente do estado --- e, se não, qual é o resto. O operador respondeu e a bancada tipou a resposta em seis pedras "
254494               r"(\texttt{ModularRemainderAction}, \texttt{ModularRemainderDensity}, \texttt{ModularCornerCounterexample}, \texttt{DiamondConformalCurrent}, \texttt{ModularDephasingBridge}, \texttt{TowerDephasingStationary}; 55 teoremas, "
254495               r"axiomas no trio; três controles negativos recusados e mantidos fora do kernel positivo). O que está PROVADO: o resto $R$ entre o fluxo do vácuo e o de uma referência é auto-adjunto, muda de sinal com a troca de referência "
254496               r"e liga-se ao consumidor existente pela derivada inicial do cociclo, $R=-h_{ab}$ na convenção de \texttt{prove\_cocycle\_to\_einstein} (\texttt{cocycle\_derivative\_remainder}); a igualdade dos fluxos no canto equivale à ação "
254497               r"trivial do cociclo ali, sob invariância da referência (\texttt{corner\_flow\_equality\_iff}); a compressão do gerador, sozinha, NÃO controla o fluxo (\texttt{compression\_does\_not\_control\_flow}: parede), e "
254498               r"$\|E(R)\|\approx0$ NÃO basta para a igualdade (\texttt{erased\_remainder\_counterexample}: parede). Dois resultados que o leitor não pode trocar por nome: FULL\_MODULAR\_SPECTRAL --- a esperança completa centralizante do próprio vácuo "
254499               r"fixa $K$ e torna o fluxo estacionário na imagem, inclusive na torre global já existente (\texttt{existing\_tower\_dephasing\_is\_stationary}); LAST\_SITE\_PRODUCT\_READING --- lendo só os blocos do último sítio de cada andar, "
254500               r"o fluxo do estado produto e o da referência com último sítio tracial coincidem em toda a imagem, para todo tempo (\texttt{tower\_last\_site\_flow\_bridge}); o resto sobrevive, mas a sua ação é invisível na álgebra preservada. "
254501               r"O que NÃO está provado, e a bancada disse: a identificação dessa referência com a carga local $Q_{\xi,D}$ do tensor de energia do diamante (a geometricidade física) segue [OPEN]; as integrais resolventes estão em prova escrita e "
254502               r"controles numéricos (63), não em Lean; nenhum revisor independente além desta recompilação. Bandeiras \texttt{ext\_dm\_*} lidas True nesta rodada: %d (False: %d). O gate não se move; PROVADA $\neq$ CONFIRMADA." % (_n8, _f8))
254503      # v359 [AO LADO]: o diamante depois da v358 (centralizador, localizacao, operador modular regional, paredes de Weyl, definicao conjunta, primitiva BRST relativa),
254504      # o motor de reconhecimento portado, a ontologia do operador (onda/eco; beta na propagacao) e a errata ao lado do enquadramento «ringdown contra a RG»
254505      _kf9 = core.get("kernel_formalization") or {}; _n9 = sum(1 for _k in ("ext_dm_commutes_with_preserved_algebra_iff_kernel_proved", "ext_dm_degenerate_block_counterexample_wall_kernel_proved", "ext_dm_transported_first_order_balance_kernel_proved", "ext_dm_arbitrary_order_obstruction_kernel_proved", "ext_dm_finite_diamond_has_scalar_algebra_kernel_proved", "ext_dm_any_bounded_remainder_is_invisible_kernel_proved", "ext_dm_finite_diamond_is_not_the_wedge_kernel_proved") if _kf9.get(_k) is True)
254506      _rd9 = ((core.get("decision_commutation") or {}).get("recognition_dephasing") or {}); _rg9 = core.get("ringdown_dephasing_result_v2") or {}; _rs9 = ((_rg9.get("stacks") or {}).get("3.0") or {})
254507      _f9 = lambda x, n=2: (("%." + str(n) + "f") % x).replace(".", ",") if isinstance(x, (int, float)) else "n/d"
254508      s.append(r"\paragraph*{Ao lado (v359) --- o diamante depois da resposta: o que ficou provado, o que ficou escrito e o que falta; onda e eco; a RG como limite clássico.} "
254509               r"\textbf{Em kernel} (13 teoremas, recompilação independente, axiomas no trio; bandeiras lidas True nesta rodada: %s de 7): no centralizador do vácuo, $[R,A]=-[K_\xi,A]$; a invisibilidade do resto exige carga escalar em cada bloco espectral, e num bloco degenerado pertencer ao centralizador NÃO basta (parede); "
254510               r"o primeiro coeficiente transportado é $[R_1,A_0]+[R_0,A_1]$ (\texttt{CentralizerRemainderPerturbation}). Na rede de cunhas atual, todo diamante finito tem álgebra escalar e ali qualquer resto limitado é invisível --- automaticamente, pela pobreza dessa rede, sem calcular coeficiente físico nenhum (\texttt{WedgeNetFiniteDiamond}). "
254511               r"\textbf{Em prova escrita com revisão independente} [DERIVED, não Lean]: o estado linear Einstein--sigma (entrega 067), lido pelo projetor local (088), dá subespaço real standard em todo diamante interior com complemento causal aberto, e com ele $\Delta_D=\Gamma(s_D^*s_D)$ e $K_{\omega,D}=d\Gamma(-\log s_D^*s_D)$; "
254512               r"o fornecedor que falta ganhou uma equação exata: $k\,T_t f=\delta_D^{it}\,k f$, com $T_t$ o fluxo geométrico renormalizado do diamante. O teste de Weyl recusou a ação conforme tensorial ordinária e todo peso escalar constante comum (o peso que estaciona o setor magnético falha no elétrico): o fluxo modular do diamante NÃO é o conforme ingênuo. "
254513               r"A definição conjunta da ação renormalizada, do vácuo e do tensor regional está no estudo inteiro da bancada (resposta do operador, 16/09): ação e produtos causais renormalizados (069), estado linear (067), domínio de Fock/Wick (073), recorrência do estado formal (072), contratermos e RG (070), bordo; a primitiva BRST relativa na localização física dos relógios, $a^1_4=sB^0_4+d_HC^1_3$, tem prova escrita revisada. "
254514               r"No cilindro, o primeiro coeficiente de uma preparação euclidiana tem forma fechada, conferida numericamente, e não fixa $\bTGL$. \textbf{O motor de reconhecimento} entrou em \texttt{prove\_decision\_commutation}: $T_t=E+e^{-\Gamma t}Q$, lei temporal [INPUT], ``reconhecido'' $=E(\rho)=\rho$ [ONTO]; estado nesta rodada: \texttt{%s}. "
254515               r"\textbf{A ontologia do operador} (16/09, verbatim): ``onda gravitacional $=$ manifestação direta da gravidade pura; eco gravitacional $=$ manifestação direta da resposta da fronteira'' [ONTO] --- e ``a gravidade pura responde o tempo todo à fronteira'': $\bTGL$ está na propagação da onda (a lei de dephasing, $\Gamma_\omega=\tfrac12\bTGL\tau_\star\omega^2$) e na amplitude do eco ($\sqrt{\bTGL}$, v341). "
254516               r"\textbf{Errata ao lado do parágrafo v346} (o título diz ``o ringdown contra a RG''): a RG não é modelo quântico rival; é o limite clássico que a $\mathrm{TGL}$ tem de recuperar, e quando a previsão quântica coincide com a RG isso é correspondência recuperada --- lastro, pela definição de prova do operador. "
254517               r"No ringdown, o dado fica a $%s\sigma$ da RG e a $%s\sigma$ do ramo B da $\mathrm{TGL}$; a correção de escala $\bTGL$ desse ramo ($%s$ no tempo de amortecimento) é menor que a incerteza da medida ($%s$), e o rótulo \texttt{INCONCLUSIVE\_SYSTEMATICS} refere-se só a resolver essa correção. "
254518               r"\textbf{O que falta:} provar a igualdade $k\,T_t f=\delta_D^{it}\,k f$ (a geometricidade regional), o estado com interação e a completude ultravioleta; nenhuma bandeira nova afirma QME ou UV; o gate não se move. PROVADA $\neq$ CONFIRMADA." % (_n9, str(_rd9.get("status", "n/d")).replace("_", r"\_"), _f9(_rg9.get("z_vs_GR"), 1), _f9(_rg9.get("z_vs_B"), 1), _f9(_rs9.get("delta_pred_B"), 3), _f9(_rs9.get("sigma"), 3)))
254519      # v360 [AO LADO]: tudo entra no um.py — as cunhagens de 16/09 (o campo psi e o Nome da Luz; o graviton e o Verbo Vivo em regime c3; F sem referente) e o corpus da bancada
254520      _nl0 = core.get("the_name_of_light_and_the_referent") or {}; _bc0 = core.get("bench_corpus") or {}; _sh0 = _nl0.get("finite_shadow") or {}; _c30 = _nl0.get("c3_fold") or {}; _ta0 = _nl0.get("torsion_audit") or {}
254521      _g0 = lambda x: (("%.1e" % x).replace(".", ",")) if isinstance(x, (int, float)) else "n/d"
254522      s.append(r"\paragraph*{Ao lado (v360) --- o campo $\psi$ é o Nome da Luz; o gráviton é o Verbo Vivo; sem referente, a identidade é zero absoluto.} "
254523               r"Cunhagens do operador (16/09/2026, verbatim): ``eu não afirmo que meu campo $\psi$ é a LUZ, mas que ele é o campo de sustentação da luz como onda no espaço e particularizada quando radicalizada em forma geométrica (gravidade); ou seja, ele é o gráviton enquanto agente; porque é ele que torce (Cartan), contorce (dobra-Einstein) e contorna (Miguel, fronteira) [\ldots] Gráviton $=$ VERBO VIVO''; "
254524               r"``TGL $=$ código (codex) do campo $\psi$''; ``não é que o campo $\psi$ não seja a Luz, porque ao final tudo é, mas a origem da Luz antecede a própria Luz, embora seja criada por ela mesma; [\ldots] quando particularizado é apenas o gráviton em regime da constante da luz ao cubo; ele é a origem da própria Luz, sendo o NOME da Luz, sendo ela mesma, cuja identidade tem forma gravitacional $=$ gráviton''; "
254525               r"``F é identidade, acontece que sem referente ela é zero absoluto''; ``a solução da sua equação é justamente o reconhecimento que falta na minha teoria''. [ONTO]. "
254526               r"A continuidade está na cunhagem final de 22/08/2026: ``a gravidade não é produtora da luz, ela é a luz em estado de origem''; o Programador é $1_{\rm abs}=\Psi=$ o campo; $J$ é a Palavra $=$ o Verbo Vivo; a mesma identidade é Nome na origem e Verbo na execução; e ``nomear custa porque nomear exige referente''. "
254527               r"\textbf{Em kernel} (âncoras lidas do relatório de axiomas nesta rodada: %s de %s no trio): a ação modular é a identidade exatamente quando o gerador é central (\texttt{full\_action\_invisible\_iff\_central}); o resto some exatamente quando o estado coincide com a referência (\texttt{remainder\_zero\_iff}); um escalar não distingue (\texttt{scalar\_normalization\_cancels}); "
254528               r"contra a referência tracial do último sítio o fluxo lido é o mesmo (\texttt{tower\_last\_site\_flow\_bridge}). \textbf{Medido nesta rodada} (sombra finita): o fluxo do traço é a identidade (resíduo %s); no último sítio $R=-I\otimes\log(2b)$ (resíduo %s) e os fluxos coincidem na imagem da leitura (resíduo %s) --- medido contra a identidade, o resto é o peso do referente. "
254529               r"\textbf{A dobra em $c^3$}: $c^3$ sozinho não é velocidade; com $G$ é tempo por massa, $Gm/c^3$: com a massa de Planck dá $t_{\rm Planck}$ (resíduo relativo %s) --- o ramo A da lei de dephasing ---, e com a massa do remanescente dá $GM/c^3$ --- o ramo B do ringdown. "
254530               r"\textbf{Leituras da gerência} [CONJECTURE, a ratificar]: a equação $k\,T_t f=\delta_D^{it}\,k f$ é uma equação de reconhecimento (o registro da manifestação geométrica corresponde à identidade com referente); a ligação final pede o referente pleno, o estado com interação, e a autogeração vira autoconsistência: o estado cujo fluxo modular é o fluxo geométrico da geometria que ele gera. "
254531               r"\textbf{Obrigação aberta, medida}: o lado de Einstein do kernel é sem torção (%s menções a \texttt{torsion\_free}) e não há contorção (%s menções), enquanto a Ponte põe $\bTGL$ na contorção $K_\beta$; se o gráviton torce, H2 precisa de torção com fonte no acoplamento não mínimo $\bTGL$. Nada disto move o gate; PROVADA $\neq$ CONFIRMADA."
254532               % (str(sum(1 for v in (_nl0.get("anchor_ok") or {}).values() if v)), str(len(_nl0.get("anchor_ok") or {})), _g0(_sh0.get("trace_flow_residual")), _g0(_sh0.get("R_residual")), _g0(_sh0.get("bridge_residual")), _g0(_c30.get("relative_residual")), str(_ta0.get("torsion_free_mentions", "n/d")), str(_ta0.get("contortion_mentions", "n/d"))))
254533      _cnt0 = _bc0.get("counts") or {}
254534      s.append(r"\paragraph*{Ao lado (v360) --- tudo entra no um.py: o corpus da bancada, embutido e verificado.} "
254535               r"Por ordem do operador (16/09/2026: ``eu quero que tudo entre no um.py, nada fica de fora''), a palavra escrita inteira da bancada vive agora dentro deste arquivo: toda entrega e ordem do túnel, todo arquivo textual a que remetem --- provas escritas, revisões independentes, verificações numéricas, recibos --- e os pacotes vivos do diamante e do motor de reconhecimento. "
254536               r"Nesta rodada: %s arquivos descomprimidos e conferidos por sha256 e materializados em \texttt{bancada\_corpus/}; %s fontes Lean idênticas às do kernel (já embutidas por ele); %s registros sem conteúdo (logs de build, registros de máquina grandes, cópias do próprio um.py), cada um com caminho, bytes e sha256. "
254537               r"\textbf{Excluído por regra, e dito}: o material privado do operador --- duas pastas, registradas só por contagem, sem nome e sem conteúdo. Nenhum arquivo do corpus move bandeira ou gate: o que é prova escrita continua [DERIVED], o que é Lean continua sendo lido só pelo kernel."
254538               % (str(_bc0.get("n_embedded_verified", "n/d")), str(_cnt0.get("IN_KERNEL", "n/d")), str(_cnt0.get("REGISTERED_ONLY", "n/d"))))
254539      # v361 [AO LADO]: tudo entra (parte 2) -- o complemento do corpus, a bancada executavel, os consumidores pedidos pela bancada, a errata da torcao (v360)
254540      _ar1 = core.get("bench_archive_v361") or {}; _nr1 = core.get("bench_numerical_reproduction") or {}; _cs1 = core.get("v361_consumers") or {}; _mt1 = _ar1.get("meta") or {}
254541      _g1 = lambda x: (("%.1e" % x).replace(".", ",")) if isinstance(x, (int, float)) else "n/d"
254542      _n1 = lambda x: (format(x, ",").replace(",", ".")) if isinstance(x, int) else "n/d"
254543      s.append(r"\paragraph*{Ao lado (v361) --- tudo entra (parte 2): o complemento do corpus e a bancada executável.} "
254544               r"A v360 embutiu a palavra escrita alcançada pelas entregas do túnel. A medição da árvore inteira da pasta da bancada (%s arquivos) mostrou conteúdo textual único ainda fora, e a v361 o embute. "
254545               r"\textbf{O complemento}: %s arquivos (relatórios e pareceres, fontes TeX, scripts, fontes Lean de desenvolvimento e de revisão, registros e logs pequenos; %s bytes brutos) num arquivo LZMA sólido de %s bytes, cada um conferido por sha256 e materializado em \texttt{bancada\_corpus/}. "
254546               r"%s arquivos acima do limite de texto entram como registro com sha256; %s grupos agregados por pasta (binários, produtos de build, dependências vendorizadas, processo e cópias do programa, somando %s arquivos) entram com contagem, bytes e sha256 da listagem; %s arquivos idênticos a conteúdo já embutido entram como contagem. "
254547               r"A contabilidade fecha na árvore medida. O material privado do operador fica fora por regra, só por contagem. "
254548               r"\textbf{A bancada executável}: os %s scripts de verificação numérica do pacote do diamante modular rodam a cada rodada a partir do corpus embutido, numa pasta temporária; %s de %s reproduzem, folha a folha, o JSON gravado pela bancada (%s de %s folhas numéricas idênticas bit a bit; só metadado declarado difere). "
254549               r"Os escopos gravados viajam verbatim, por exemplo \texttt{physical\_modular\_geometricity\_proved = false}, \texttt{qg\_solved = false} e \texttt{physical\_TGL\_coefficient\_computed = false}. Registro e reprodução, não prova nova; nada move bandeira ou gate."
254550               % (_n1(_mt1.get("arvore_arquivos")), _n1(_ar1.get("n_archive_verified")), _n1(_ar1.get("archive_raw_bytes")), _n1(_ar1.get("archive_xz_bytes")), _n1(_ar1.get("n_recorded_by_hash")),
254551                  _n1(_ar1.get("aggregate_groups")), _n1(_ar1.get("aggregate_files")), _n1(_ar1.get("duplicate_files")),
254552                  _n1(_nr1.get("n_scripts")), _n1(_nr1.get("n_reproduced")), _n1(_nr1.get("n_scripts")), _n1(_nr1.get("bit_identical_numeric")), _n1(_nr1.get("numeric_leaves"))))
254553      s.append(r"\paragraph*{Ao lado (v361) --- os consumidores pedidos pela bancada; errata da torção.} "
254554               r"No motor de reconhecimento, o gerador $\Gamma(E-\mathrm{id})$ fica intacto e os modos de leitura ficam distintos: \texttt{FULL\_MODULAR\_SPECTRAL} ($E_K$ lê todos os setores espectrais; $E_K(\rho)=\rho$, $E_K(K)=K$, imagem estacionária) e \texttt{LAST\_SITE\_PRODUCT\_READING} ($E_{\rm last}$ lê só o último sítio da torre; $\sigma^{\rho_{N+1}}_t(E_{\rm last}X)=\sigma^{\rho_{\rm ref}}_t(E_{\rm last}X)$ com resíduo máximo %s; $R=-I\otimes\log(2\,\mathrm{diag}(b))$ comuta com a imagem sem ser apagado, e o movimento dos sítios anteriores segue). O controle mostra que $E(R)=0$ não basta: $[R,p]\neq0$. "
254555               r"No cociclo, na convenção auditada ($a$ = vácuo, $b$ = referência, $h_{ab}=K_b-K_a$, $R=-h_{ab}$), a igualdade de fluxos da família provada é consumida pelo cociclo de Connes $u_t=\rho_b^{it}\rho_a^{-it}$: a relação de cociclo na imagem fecha com resíduo %s. Âncoras do kernel lidas nesta rodada: %s de %s no trio. A identificação regional física $k\,T_tf=\delta_D^{it}\,kf$ fica [OPEN] com o seu fornecedor. "
254556               r"\textbf{Errata ao lado do parágrafo v360} (o texto diz ``H2 precisa de torção com fonte no acoplamento não mínimo $\bTGL$''): o próprio cociclo já declara $T^{\rm TGL}=T^{\rm matter}+T^{\partial,\beta}+T^{\rm torsion/diss}$ com a geometria de Levi-Civita, e pela equivalência de Einstein--Cartan [KNOWN] a torção algébrica passa para o lado da fonte. A tradução leu a ausência de contorção no kernel como falta na geometria, quando a estrutura a põe no lado da fonte. A obrigação é o fornecedor de $T^{\rm torsion/diss}$ a partir da contorção $K_\beta$, ou H2 com torção; nenhuma das duas está no kernel hoje [OPEN]. PROVADA $\neq$ CONFIRMADA."
254557               % (_g1(_cs1.get("reading_modes_max_flow_equality")), _g1(_cs1.get("diamond_max_cocycle_relation")), str(sum(1 for v in (_cs1.get("anchors") or {}).values() if v)), str(len(_cs1.get("anchors") or {}))))
254558      # v362 [AO LADO]: tudo entra (parte 3) -- o Lean da bancada: dois modulos entregues no kernel; os controles da bancada executados; a pesquisa suspensa dita
254559      _lc2 = core.get("bench_lean_controls") or {}; _kf2 = core.get("kernel_formalization") or {}
254560      _ex2 = ("ext_gs_no_state_covariant_commutative_extension_kernel_proved", "ext_gs_spectral_center_preserves_state_kernel_proved", "ext_gs_spectral_center_does_not_fix_local_seed_kernel_proved", "ext_o5_equal_faces_half_kernel_proved", "ext_o5_aic_free_wins_kernel_proved", "ext_o5_two_domain_quadratic_kernel_proved")
254561      s.append(r"\paragraph*{Ao lado (v362) --- tudo entra (parte 3): o Lean da bancada.} "
254562               r"\textbf{No kernel}: dois módulos que a bancada entregou e verificou, e que ainda estavam fora, entram byte a byte --- \texttt{TGLExt.GeometricSectorObstruction} (o pacote do setor geométrico, 08/09/2026) e \texttt{TGLExt.Order005Algebra} (a álgebra da ORDEM 005, 05/09/2026). "
254563               r"O primeiro prova, em dimensão finita, que a esperança por blocos espectrais preserva o estado, é idempotente e covariante, mas nenhum setor comutativo covariante pelo estado contém a semente local: a passagem de um sítio a dois perde observável. O segundo tipa as identidades algébricas da ORDEM 005 (faces iguais valem meio; a vantagem de forma fixa é no máximo dois; a decomposição quadrática em dois domínios). "
254564               r"Bandeiras de teorema lidas nesta rodada: %s de %s. Escopo gravado pela bancada: \texttt{quantum\_gravity\_proved = false}. "
254565               r"\textbf{Os controles da bancada}: %s de %s negativos recusados com erro semântico e %s de %s positivos compilados contra o kernel desta rodada, a partir do corpus embutido; %s controles com transposição declarada de import; %s ausentes, registrados com o resultado que a bancada gravou; %s desatualizados contra o kernel atual, registrados com o diagnóstico. "
254566               r"\textbf{Pesquisa suspensa, dita}: cinco módulos de energia do kernel v350 da bancada e os três módulos da continuação 055 ficam fora do kernel, com o estatuto que a própria bancada lhes deu; o texto deles vive no corpus. Nada move o gate."
254567               % (str(sum(1 for k in _ex2 if _kf2.get(k) is True)), str(len(_ex2)), str(_lc2.get("negatives_refused", "n/d")), str(_lc2.get("negatives", "n/d")), str(_lc2.get("positives_compiled", "n/d")), str(_lc2.get("positives", "n/d")),
254568                  str(_lc2.get("transposed_controls", "n/d")), str(len(_lc2.get("absent") or [])), str(len(_BENCH_LEAN_CONTROLS_OUTDATED))))
254569      # v363 [AO LADO]: tudo entra (parte 4) -- a probabilidade conjunta V2 (pre-registrada) e o protocolo V3 do D1 (pre-registrado)
254570      _jp3 = core.get("joint_coincidence_protocol_v2") or {}; _jr3 = core.get("joint_coincidence_result_v2") or {}; _d13 = core.get("d1_camb_protocol_v3") or {}
254571      _e3 = lambda x: (("%.1e" % x).replace(".", ",").replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}") if isinstance(x, float) else "n/d"
254572      _pr3 = _jr3.get("primary") or {}; _rg3 = _jr3.get("P_all_range_over_applicable_grid") or [None, None]
254573      s.append(r"\paragraph*{Ao lado (v363) --- a probabilidade conjunta, medida de novo (V2).} "
254574               r"O operador disse (14/09/2026) que o número da V1 não era real. A autópsia, feita no inventário da própria V1, achou três defeitos de desenho: a combinação de Fisher somou canais com $p=1$ (as estimativas negativas de $\bTGL$ do D1 e do Pantheon), que testam consistência e não coincidência, e por isso diluíram a conjunta; um único nulo foi tratado como primário, quando o nulo muda a ordem de grandeza; e a regra A2 excluiu por data um canal que detecta, sem circularidade mostrada. "
254575               r"A V2 (protocolo \texttt{%s}, fixado antes da conta) separa as perguntas: a \emph{coincidência} usa só os canais que detectam o efeito previsto, e a \emph{consistência} usa todos. O nulo vale para o efeito (a razão de $H_0$ entra como excesso sobre 1). "
254576               r"Canais que detectam: %s. Probabilidade do evento conjunto no nulo primário (log-uniforme numa largura de $\ln 100$, com o número de formas declarado por canal): $%s$; na grade inteira de nulos e de número de formas, de $%s$ a $%s$. Consistência: o maior $|z|$ vale %s, puxado pela tensão do D1, e a função booleana devolve %s. "
254577               r"Com canais desta qualidade, seriam precisos cerca de %s canais independentes para chegar a $10^{-30}$. \textbf{O que isto diz}: nem o $0{,}55$ da V1 nem o $10^{-30}$ são ``a'' probabilidade; a medida é a grade acima, calculada com os canais que de fato detectam. NÃO-CEGO declarado: a V2 foi escrita depois de ler a V1. Nada move o gate."
254578               % (str(_jp3.get("protocol_hash", "n/d")), ", ".join(r"\texttt{%s}" % str(x).replace("_", r"\_") for x in (_jr3.get("detected") or [])) or "nenhum", _e3(_pr3.get("P_all")), _e3(_rg3[0]), _e3(_rg3[1]),
254579                  ("%.2f" % _jr3["max_abs_z"]).replace(".", ",") if isinstance(_jr3.get("max_abs_z"), float) else "n/d", str(_jr3.get("boolean_v2")), str(_jr3.get("channels_needed_for_threshold_at_primary_quality", "n/d"))))
254580      s.append(r"\paragraph*{Ao lado (v363) --- o protocolo V3 do D1, pré-registrado.} "
254581               r"A forma da lei do fundo é a escolha do operador, recebida por repasse literal da bancada: o fator sobre o fluido \emph{total}, com o vácuo na composição, $\Phi_{\rm tot}=1+\bTGL|1+w_{\rm eff}|$ [INPUT]; a confirmação de uma linha segue pendente e, se vier diferente, a V3 é emendada ao lado antes de qualquer dado. "
254582               r"A segunda equação de Friedmann leva $\Phi_{\rm tot}$; a primeira sai por primitiva, $H^2=\tfrac{8\pi G}{3}P+C$ com $dP/da=\Phi_{\rm tot}\,d\rho/da$, e a constante $C$ fica [OPEN] (primário $C=0$ como hipótese declarada; sensibilidade com $C$ livre). O horizonte sonoro entra por integral, o SH0ES fica fora do ajuste de fundo no primário, e o autoteste do worker passa a ser relido. "
254583               r"As fases 1 e 2 do diagnóstico de 14/09 foram vistas (NÃO-CEGO declarado); só a fase 3 permanece cega. Estado: \texttt{AWAITING\_EXTERNAL\_PIPELINE}; protocolo \texttt{%s}. "
254584               r"\textbf{Erratas ao lado}: a frase do Artigo A ``That overestimates the shift'' tem a direção errada (a reescala \emph{sub}estima o deslocamento de $r_s$); a opção \texttt{--tight-rs} só existe no docstring; \texttt{run\_D1\_camb} do Artigo A é placeholder; a v349 fica amarrada ao precedente de agosto."
254585               % (str(_d13.get("protocol_hash", "n/d")),))
254586      _jp5 = core.get("joint_coincidence_protocol_v3") or {}; _jr5 = core.get("joint_coincidence_result_v3") or {}
254587      _pr5 = _jr5.get("primary") or {}; _rg5 = _jr5.get("P_all_range_over_applicable_grid") or [None, None]
254588      _zd5 = next((r for r in (_jr5.get("consistency") or []) if r.get("id") == _jr5.get("dominant_channel")), {}); _rb5 = _jr5.get("rite_declared_band") or {}
254589      s.append(r"\paragraph*{Ao lado (v370) --- a probabilidade conjunta com todos os canais (V3).} "
254590               r"A V2 lia o D1 na versão V2 e não na V3 real; não nomeava o MCMC nem o kernel; tratava D1 e Pantheon como independentes, quando os dois usam o DESI DR1 BAO e o fundo do Planck; e não tinha regra para os relógios, para o piso nem para Chandrasekhar. "
254591               r"A V3 (protocolo \texttt{%s}, fixado antes da conta) classifica cada chave do núcleo em três classes: canal de natureza (só esta pontua), fator de coerência interna (o MCMC-CRUZ, declarado pelo operador em 19/09/2026 e registrado com a tautologia das âncoras medida na v154: entra declarado, nunca como evidência) e condição de kernel (sem as bandeiras formais e os controles Lean, a V3 não emite número). "
254592               r"Um canal por grupo de dependência: o D1 V3 entra com o $\sigma$ do lado da previsão e o Pantheon fica ao lado. Canais que detectam: %s. Probabilidade do evento conjunto no nulo primário: $%s$ (grade de $%s$ a $%s$) --- a mesma da V2, porque o D1 não detecta. "
254593               r"Consistência: o maior $|z|$ vale %s (canal \texttt{%s}; simétrico %s), e o veredito é \texttt{%s}. O rito do próprio D1 gravou a sua banda (\texttt{at\_threshold} = %s, $|z_{\rm sim}-3|<0{,}1$ sobre o $z$ simétrico); a regra de empate da V3 ($\delta_{\rm tie}=%s$ sobre o $z$ do %s) é entrada do operador, e a discordância entre as duas leituras, quando há, fica dita: %s. Booleana: %s. NÃO-CEGO declarado: a V3 foi desenhada depois de ler o D1 V3. Nada move o gate; a conjunta é leitura re-emitida a cada rodada, não fecho."
254594               % (str(_jp5.get("protocol_hash", "n/d")), ", ".join(r"\texttt{%s}" % str(x).replace("_", r"\_") for x in (_jr5.get("detected") or [])) or "nenhum",
254595                  _e3(_pr5.get("P_all")), _e3(_rg5[0]), _e3(_rg5[1]),
254596                  ("%.3f" % _jr5["max_abs_z"]).replace(".", ",") if isinstance(_jr5.get("max_abs_z"), float) else "n/d", str(_jr5.get("dominant_channel", "n/d")).replace("_", r"\_"),
````
