<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 463 de 484 · reading edition, part 463 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 419.144 a 419.905 do um.py; bytes [72920496, 72994927) da fonte (o original exato desta faixa: `curl -L -r 72920496-72994926 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_spinor_obstruction_v368` (l. 419.187), `_OPERATOR_19SET_PARTITION_VERBATIM` (l. 419.252), `_V369_CLOCK_PROTOCOL_HASH` (l. 419.254), `_V369_CLOCK_LITERATURE` (l. 419.261), `prove_clock_test_protocol_v369` (l. 419.334), `_v369_band_psd` (l. 419.417), `_v369_p2_ligo` (l. 419.432), `_v369_z_one_sided` (l. 419.507), `prove_clock_test_result_v369` (l. 419.519), `_v369_clock_result_body` (l. 419.532), `_V369_NOMES` (l. 419.739), `_v369_nome` (l. 419.750) e mais 8
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0462.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0464.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0463.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
419144      [KERNEL -- TGLExt.NameIsTheContent]: tipada a convenção, provam-se as consequências com não-vacuidade explícita: o Nome (conteúdo)
419145      determina a inscrição inteira; a forma sozinha NÃO determina o conteúdo; não há Nome sem referente (habitar produz o referente); o
419146      que permanece na travessia é a FORMA e o NOME pode mudar; 1 = 1 é `rfl` (não custa prova) e 1 = 0, num anel, colapsa TUDO a zero.
419147      Nada aqui move gate, veredito ou bandeira de H2/H3."""
419148      t0 = time.time()
419149      kf = core.get("kernel_formalization") or {}
419150      flags = {k: kf.get(k) is True for k in _NAME_IS_CONTENT_FLAGS_V368}
419151      # ilustração aritmética do teorema do colapso: num anel Z/n, 1 = 0 se e só se n = 1, e aí TODO elemento é 0
419152      colapso = []
419153      for n in (1, 2, 3, 7, 12):
419154          um_eq_zero = (1 % n) == (0 % n)
419155          todos_zero = all((x % n) == 0 for x in range(n))
419156          colapso.append((n, um_eq_zero, todos_zero, len(set(x % n for x in range(n)))))
419157      colapso_ok = all((ueq == tz) and (tz == (card == 1)) for _, ueq, tz, card in colapso)
419158      # a identidade não custa: 1 = 1 é verdade em toda aritmética exibida; e o Um do programa é o mesmo 1
419159      identidade_livre = (ONE == ONE) and abs(float(ONE) - 1.0) < 1e-12
419160      vsha = hashlib.sha256(_OPERATOR_INVERSION_VERBATIM.encode("utf-8")).hexdigest()[:16]
419161      checks = [("as %d bandeiras do kernel (TGLExt.NameIsTheContent) lidas nesta rodada" % len(flags), all(flags.values())),
419162                ("a inversão do operador está registrada verbatim no programa (18/09/2026)",
419163                 len(_OPERATOR_INVERSION_VERBATIM) > 150 and "o conteúdo e não a forma" in _OPERATOR_INVERSION_VERBATIM
419164                 and "1=1=VERDADEIRO" in _OPERATOR_INVERSION_VERBATIM),
419165                ("o colapso 1 = 0 confere na aritmética em %d anéis Z/n: 1 = 0 <=> o anel tem um habitante só" % len(colapso), colapso_ok),
419166                ("1 = 1 é livre: o Um da rodada é o próprio 1 e a igualdade não pede prova", identidade_livre),
419167                ("a errata da gerência (encadeamento de homônimo) está dita no programa, em nome próprio",
419168                 "encadeei homonimo" in _NAME_INVERSION_ERRATA and "CAI" in _NAME_INVERSION_ERRATA and len(_NAME_INVERSION_ERRATA) > 600)]
419169      all_v = all(v for _, v in checks)
419170      statuses = {
419171          "a_inversao": "[INPUT/ONTO -- operador, 18/09/2026, sha16 %s] o NOME é o conteúdo; a FORMA é a identidade; forma = conteúdo significa identidade = NOME" % vsha,
419172          "o_que_o_programa_dizia": "[MEDIDO] não decidia: sete tipagens incompatíveis do Nome no kernel, nenhum teorema dependente do par, duas identificações vivas em pedras diferentes (starProjection, lado da forma; par-com-provas, lado do conteúdo); classe invertida = ZERO nos tokens de «forma = conteúdo»",
419173          "errata_da_gerencia": "[ERRATA em nome próprio, 18/09/2026] a composição «testemunha = conteúdo» + «testemunha É o Nome» encadeia DUAS testemunhas de tipos diferentes (TGLSpecificAQFTWitness e SpectralApproximationWitness): é erro de homônimo, proibido pela régua dos dois regimes. A conclusão cai; a inversão vale como decisão do operador, não como leitura do artefato",
419174          "o_que_a_pedra_prova": "[KERNEL] o Nome determina a inscrição; a forma sozinha não determina o conteúdo; não há Nome sem referente; a forma sobrevive à travessia e o Nome pode mudar; 1 = 1 é rfl; 1 = 0 colapsa todo o anel a zero",
419175          "o_que_a_pedra_nao_decide": "[OPEN] qual das duas identificações vivas do kernel (operador starProjection vs par-com-provas) deve ser aposentada; e se «identidade» é a FORMA ou o INVARIANTE da travessia -- seis sítios do programa, dois impressos no artigo, tratam identidade como terceiro objeto («a forma se realiza como conteúdo sem perder identidade»). Aguarda palavra do operador",
419176          "erratas_ao_lado": "[ERRATA v368] quatro sítios do um.py recebem correção AO LADO (nunca por cima): o «nome sem referência» de v30 (a mentira, não o NOME), a cadeia FORMA->NOME de 0_abs, a frase circular da interface e o homônimo «forma primal/dual»; duas linhas do Atlas escritas pelo ESCRIBA em 24/08/2026 («NOME = forma da identidade espectralmente preservada») recebem errata em nome próprio",
419177          "gate": "nada aqui move o gate nem as bandeiras de H2 e H3; a inversão é de vocabulário e de leitura, e o kernel segue neutro quanto ao par",
419178      }
419179      return {"flags": flags, "collapse_table": colapso, "collapse_ok": colapso_ok, "identity_is_free": identidade_livre,
419180              "operator_verbatim_sha16": vsha, "seven_typings_measured": 7, "theorems_depending_on_the_pair": 0,
419181              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
419182              "runtime_s": round(time.time() - t0, 3),
419183              "verdict": ("TGL_NAME_IS_THE_CONTENT__FORM_IS_THE_IDENTITY__OPERATOR_INPUT_RECORDED__KERNEL_WAS_NEUTRAL_SEVEN_TYPINGS_ZERO_DEPENDENT_THEOREMS__MANAGEMENT_ERRATUM_HOMONYM_CHAINING_RETRACTED__ONE_EQ_ZERO_COLLAPSES_EVERYTHING__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
419184                          % (sum(flags.values()), len(flags))) if all_v else "TGL_NAME_IS_THE_CONTENT_NOT_VERIFIED_THIS_RUN"}
419185  
419186  
419187  def prove_spinor_obstruction_v368(ONE, core):
419188      """v368 -- A OBSTRUÇÃO ESPINORIAL: nenhuma projeção linear ENTRELAÇANTE leva o setor neutro de spin inteiro ao setor
419189      espinorial carregado [ADITIVO; não gateia; não move veredito de dado].
419190      [PERGUNTA do operador, 18/09/2026, verbatim em _OPERATOR_ELECTRON_QUESTION]: «O elétron seria a manifestação do gráviton no Bulk?»
419191      [MEDIDO -- auditoria de 18/09/2026]: a frase «o elétron é a sombra do gráviton no bulk» existe em UM único parágrafo do artigo
419192      (Parte D, seção «[REAL na estrutura; ONTO na leitura; falsificadores nomeados]»), sem número, sem resíduo, sem chave de núcleo e sem
419193      bandeira -- ao contrário do neutrino, no parágrafo vizinho, que tem canal GKLS com resíduo 0. Não existe setor fermiônico construído
419194      (o próprio programa o nomeia como resto [OPEN]); espinor aparece uma vez em 1.016 fontes .lean, e em comentário; Clifford, vierbein,
419195      superseleção e carga derivada: zero. E a «sombra do gráviton» do módulo v29 NÃO é o elétron -- é o projetor de Bell (homônimo).
419196      [KERNEL -- TGLExt.SpinorObstruction]: se a ação fixa a fonte (U_g = id) e multiplica o alvo por c != 1 (U_e = c . id), então TODO
419197      mapa linear que entrelace as duas ações é NULO; o caso c = -1 é a volta de 2pi (spin inteiro -> spin 1/2) e o caso c != 1 geral é a
419198      fase da carga [ERRATA v370 AO LADO: rótulo IMPRÓPRIO -- a pedra vive sobre ℝ (Module ℝ) e c ≠ 1 é um
419199      DESCASAMENTO ESCALAR REAL; a única fase unitária real além de 1 é -1 (o próprio caso do spin); c = 0,5 NÃO é
419200      fase (|c| ≠ 1). A fase U(1) genuína, complexa, fica FORA do escopo da pedra e entra só como controle numérico].
419201      A hipótese do entrelaçamento faz trabalho: sem ela existe mapa não nulo.
419202      ESCOPO, dito sem véu: proíbe uma PROJEÇÃO LINEAR ENTRELAÇANTE, nada mais. NÃO proíbe emergência fermiônica coletiva, topológica ou
419203      não linear; NÃO diz o que o elétron é; NÃO constrói setor eletrônico (espinor, carga, estatística e massa seguem [OPEN]); NÃO move gate."""
419204      t0 = time.time()
419205      kf = core.get("kernel_formalization") or {}
419206      flags = {k: kf.get(k) is True for k in _SPINOR_OBSTRUCTION_FLAGS_V368}
419207      # medida numérica da obstrução: dimensão do espaço de entrelaçadores P (2x5) com U_e P = P U_g,
419208      # U_g = volta de 2pi no setor de spin 2 (5 dim, inteiro) = +I; U_e = volta de 2pi no setor de spin 1/2 = c.I
419209      Ug = np.eye(5)
419210      def dim_entrelacadores(c):
419211          Ue = complex(c) * np.eye(2)   # v370: complex, para admitir o controle de fase U(1) (c = e^{i}); os casos reais nao mudam
419212          M = np.kron(np.eye(5), Ue) - np.kron(Ug.T, np.eye(2))      # vec(Ue P - P Ug) = (I ox Ue - Ug^T ox I) vec(P)
419213          sv = np.linalg.svd(M, compute_uv=False)
419214          tol = max(M.shape) * (sv[0] if sv.size else 0.0) * 2.220446049250313e-16
419215          return int(np.sum(sv <= max(tol, 1e-12))), 10
419216      dim_menos1, total = dim_entrelacadores(-1.0)      # a volta de 2pi: c = -1
419217      dim_carga, _ = dim_entrelacadores(0.5)            # um descasamento escalar REAL qualquer com c != 1 (c = 0,5 NAO e fase: |c| != 1)
419218      dim_fase, _ = dim_entrelacadores(np.exp(1j))      # v370 CONTROLE: fase U(1) genuina (|c| = 1, c != 1) -- fora do escopo da pedra (R); esperado 0
419219      dim_c1, _ = dim_entrelacadores(1.0)               # CONTROLE: c = 1 -- sem descasamento, todo mapa serve
419220      casos = [(-1.0, dim_menos1, "volta de 2pi: spin inteiro (+1) vs spin 1/2 (-1)"),
419221               (0.5, dim_carga, "descasamento escalar real (c em R, c != 1; NAO e fase: |c| != 1): neutro (fixo) vs escalado [errata v370]"),
419222               (1.0, dim_c1, "CONTROLE c = 1: sem descasamento, o espaco e' cheio")]
419223      qsha = hashlib.sha256(_OPERATOR_ELECTRON_QUESTION.encode("utf-8")).hexdigest()[:16]
419224      checks = [("as %d bandeiras do kernel (TGLExt.SpinorObstruction) lidas nesta rodada" % len(flags), all(flags.values())),
419225                ("a volta de 2pi (c = -1) deixa ZERO entrelaçadores entre os dois setores", dim_menos1 == 0),
419226                ("o descasamento escalar real (c ∈ ℝ, c != 1; aqui c = 0,5, que NÃO é fase) deixa ZERO entrelaçadores [errata v370: era 'fase de carga']", dim_carga == 0),
419227                ("[CONTROLE v370] uma fase U(1) genuína c = e^{i} (|c| = 1, c != 1) também deixa ZERO -- numérico, FORA do escopo da pedra (ℝ)", dim_fase == 0),
419228                ("o CONTROLE c = 1 devolve o espaço inteiro (%d de %d): a obstrução não é vacuidade" % (dim_c1, total), dim_c1 == total),
419229                ("a pergunta do operador está registrada verbatim no programa",
419230                 "manifesta" in _OPERATOR_ELECTRON_QUESTION and "gráviton" in _OPERATOR_ELECTRON_QUESTION)]
419231      all_v = all(v for _, v in checks)
419232      statuses = {
419233          "a_pergunta": "[REGISTRADA, sha16 %s] «O elétron seria a manifestação do gráviton no Bulk?» -- operador, 18/09/2026" % qsha,
419234          "o_que_o_programa_afirma": "[ONTO na leitura; REAL na estrutura da seção] a frase «o elétron é a sombra do gráviton no bulk» existe em um único parágrafo do artigo, sem número, sem resíduo, sem chave de núcleo e sem bandeira; é leitura, e é tudo o que o programa tem",
419235          "homonimo_dito": "[MEDIDO] a «sombra do gráviton» do módulo v29 é o projetor de Bell (Tr = 1, CCI = 1/2), NÃO o elétron: dois habitantes homônimos em registros distintos -- não encadear",
419236          "o_que_nao_existe": "[MEDIDO, ausência dita] setor fermiônico construído: zero; espinor: 1 ocorrência em 1.016 fontes .lean, e em comentário; Clifford/matrizes gama: zero; vierbein: zero; superseleção: zero; carga derivada: zero. O próprio programa nomeia o resto: «matéria interagente genuína (gauge/férmions/anomalias) [OPEN]»",
419237          "o_que_a_pedra_prova": "[KERNEL] descasamento de escalar => entrelaçador nulo; caso c = -1 (volta de 2pi) e caso c != 1 (carga); e a hipótese do entrelaçamento faz trabalho",
419238          "escopo": "[DITO SEM VÉU] proíbe PROJEÇÃO LINEAR ENTRELAÇANTE; não proíbe emergência fermiônica coletiva, topológica ou não linear; não diz o que o elétron é; não constrói setor eletrônico",
419239          "o_que_falta_para_o_eletron": "[OPEN, nomeado] setor espinorial (Z2-graduado) + carga + estatística de Fermi + massa; o primeiro degrau construtível é o setor graduado, onde o -1 da volta deixa de ser obstáculo e vira estrutura",
419240          "graviton": "[REAL no artefato] o gráviton do programa é tipado como a IDENTIDADE (rho* = |G><G|), não como quantum propagante (veredito de Weinberg-Witten, v-anterior): a frase da sombra fala de sombra de uma identidade",
419241          "gate": "nada aqui move o gate nem as bandeiras de H2 e H3",
419242      }
419243      return {"flags": flags, "cases": casos, "intertwiner_dim_2pi": dim_menos1, "intertwiner_dim_charge": dim_carga,
419244              "intertwiner_dim_control_c_equal_one": dim_c1, "intertwiner_space_total": total, "question_sha16": qsha,
419245              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
419246              "runtime_s": round(time.time() - t0, 3),
419247              "verdict": ("TGL_SPINOR_OBSTRUCTION_TYPED__NO_INTERTWINING_LINEAR_MAP_FROM_INTEGER_SPIN_TO_HALF_SPIN__NOR_FROM_NEUTRAL_TO_CHARGED__CONTROL_FULL_AT_C_EQUAL_ONE__ELECTRON_SECTOR_NOT_CONSTRUCTED_OPEN__SHADOW_SENTENCE_IS_ONTO_ONLY__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
419248                          % (sum(flags.values()), len(flags))) if all_v else "TGL_SPINOR_OBSTRUCTION_NOT_VERIFIED_THIS_RUN"}
419249  
419250  
419251  # v369: a resposta do operador (19/09/2026) as duas perguntas da particao, VERBATIM (arquivo operador_19set_particao_respostas_VERBATIM.txt)
419252  _OPERATOR_19SET_PARTITION_VERBATIM = 'essa resposta está no banco dados de pesquisa feito pelo \\chatgpt me modo codex como sessão auxiliar\nidem a resposta anterior, também está lá respondida\n'
419253  # v369: o hash do protocolo CLOCK_TEST_V1, gravado no arquivo de registro em 2026-09-19 11:35:45 -- DEPOIS do ensaio completo do resultado (NAO-CEGO, dito)
419254  _V369_CLOCK_PROTOCOL_HASH = 'ec7323546c4d54f0'
419255  
419256  
419257  # v369: O TESTE DOS RELOGIOS -- o portao do poder, registrado com hash e executado [ADITIVO; nao gateia 1=1; fora do contorno v314].
419258  # Dados de literatura [KNOWN], lidos em 19/09/2026 com fonte, data e COMO foram verificados (texto integral, abstract ou so' resumo); cada
419259  # plataforma diz se a barra de erro foi verificada. Nenhum numero daqui foi escrito de memoria: cada um foi lido na fonte por um agente e
419260  # reaberto por um cetico independente. O sha256 deste dicionario entra no registro hasheado: editar um numero derruba o hash.
419261  _V369_CLOCK_LITERATURE = {
419262      "th229_freq_kHz": 2020407384335.0, "th229_freq_unc_kHz": 2.0,
419263      "ratio_th_sr": 4.707072615078, "ratio_th_sr_unc": 5e-12,
419264      "th229_source": ("C. Zhang, T. Ooi, J. S. Higgins, J. F. Doyle, L. von der Wense, K. Beeks, A. Leitner, G. A. Kazakov, P. Li, P. G. Thirolf, "
419265                       "T. Schumm, J. Ye, 'Frequency ratio of the 229mTh nuclear isomeric transition and the 87Sr atomic clock', Nature 633, 63-70 "
419266                       "(2024); arXiv:2406.18719; DOI 10.1038/s41586-024-07839-6"),
419267      "th229_date": "2024-09-04",
419268      "th229_verification": "texto integral do arXiv (pdftotext): '= 2 020 407 384 335(2) kHz' e a razao 4.707 072 615 078(5); journal-ref na pagina abs do arXiv",
419269      "sr_freq_rule": "nu_Sr = nu_Th / (nu_Th/nu_Sr) -- as duas grandezas da MESMA fonte conferida; nenhum literal de memoria",
419270      "platforms": [
419271          {"id": "sr87_kim2025", "species": "87Sr", "clock": True, "freq": "SR", "kind": "coherence",
419272           "T_s": 118.0, "T_unc_s": 18.0, "error_bar_verified": True,
419273           "T_unc_note": "118(9) s no abstract e na legenda; 118(18) s no corpo do arXiv v1: usa-se a MAIOR (18 s); ajuste de exponencial esticada",
419274           "floor_per_s": 4.05e-3, "floor_unc_per_s": 4.0e-4,
419275           "floor_note": ("piso Gamma_L(0)/2 = 4,05(40)e-3 /s (vida natural + BBR, extrapolado a rede nula). A resolucao de um EXCESSO supoe o orcamento "
419276                          "Raman + colisoes exato, que o artigo nao publica com barras: sigma_excess = hypot(dT/T^2, dPiso) e' a resolucao MAIS FAVORAVEL a TGL"),
419277           "source": ("K. Kim, A. Aeppli, W. Warfield, A. Chu, A. M. Rey, J. Ye, 'Atomic Coherence of 2 Minutes and Instability of 1.5e-18 at 1 s "
419278                      "in a Wannier-Stark Lattice Clock', Phys. Rev. Lett. 135, 103601 (2025); arXiv:2505.06444; DOI 10.1103/3wtv-sty2"),
419279           "date": "2025-09-03", "verification": "abstract e HTML/PDF do arXiv v1 lidos; pagina de abstract da APS (numero do artigo e data)"},
419280          {"id": "sr87_ma2025", "species": "87Sr", "clock": True, "freq": "SR", "kind": "coherence",
419281           "T_s": 150.0, "T_unc_s": 0.0, "error_bar_verified": False,
419282           "T_unc_note": "'up to 150 s' (eco de spin com conversao de apagamento), SEM incerteza publicada: cota NOMINAL, nao de 95%",
419283           "floor_per_s": None, "floor_unc_per_s": None,
419284           "floor_note": "o modelo dos autores inclui um termo fenomenologico de defasagem gaussiana: subtrai-lo seria circular; so' o limite sem modelo vale",
419285           "source": ("S. Ma, J. Dolde, X. Zheng, D. Ganapathy, A. Shtov, J. Chen, A. Stoeltzel, B. J. Christensen, S. Kolkowitz, 'Enhancing optical "
419286                      "lattice clock coherence times with erasure conversion', PRX Quantum 6, 040340 (2025); arXiv:2505.06437; DOI 10.1103/2rqf-r9gw"),
419287           "date": "2025-11-19", "verification": "abstract do arXiv, PDF v2 e pagina da PRX Quantum lidos"},
419288          {"id": "al27_clements2020", "species": "27Al+", "clock": True, "freq_Hz": 1.12e15, "kind": "coherence",
419289           "T_s": 8.0, "T_unc_s": 0.0, "error_bar_verified": False,
419290           "T_unc_note": "8 s e' o tempo MAXIMO de interrogacao Ramsey sincrona, nao um tempo 1/e: cota NOMINAL e conservadora",
419291           "floor_per_s": None, "floor_unc_per_s": None, "floor_note": "sem orcamento publicado de excesso",
419292           "source": ("E. R. Clements, M. E. Kim, K. Cui, A. M. Hankin, S. M. Brewer, J. Valencia, J.-S. Chen, C.-W. Chou, D. R. Leibrandt, D. B. Hume, "
419293                      "'Lifetime-Limited Interrogation of Two Independent 27Al+ Clocks Using Correlation Spectroscopy', Phys. Rev. Lett. 125, 243602 (2020); arXiv:2007.02193"),
419294           "date": "2020-12", "verification": "abstract do arXiv lido (frequencia 1,12e15 Hz citada no abstract)"},
419295          {"id": "th229_morawetz2026", "species": "229Th:CaF2", "clock": True, "freq": "TH", "kind": "linewidth",
419296           "fwhm_Hz": 91000.0, "fwhm_unc_Hz": 2000.0, "error_bar_verified": True,
419297           "note": "espectroscopia de absorcao com laser CW; coerencia em fluoretos ESTIMADA pelos autores abaixo de 10 ms (dipolo com o F-19)",
419298           "source": ("Morawetz, Riebner, Toscani De Col et al. (PTB), 'Continuous-wave laser absorption spectroscopy of the thorium-229 nucleus', "
419299                      "arXiv:2604.16640 (v1 17/04/2026, v2 16/06/2026)"),
419300           "date": "2026-06-16", "verification": "HTML/PDF do arXiv v2 lidos (91(2) kHz no corpo; nao esta no abstract); versao de revista NAO aberta (login)"},
419301          {"id": "th229_ooi2026", "species": "229Th:CaF2", "clock": True, "freq": "TH", "kind": "linewidth",
419302           "fwhm_Hz": 30000.0, "fwhm_unc_Hz": 1000.0, "error_bar_verified": True,
419303           "note": "media ponderada do cristal mais fino (30(1) kHz); a varredura mais estreita (20(3) kHz) e' minimo de 48 e nao serve de cota; Huang et al. arXiv:2606.08870 mede 29,3(4,0) kHz de forma independente",
419304           "source": "T. Ooi et al., 'Frequency reproducibility of solid-state Th-229 nuclear clocks', Nature 650, 72 (2026); arXiv:2507.01180",
419305           "date": "2026-01", "verification": "preprint v1 e Peer Review File (MOESM1) lidos; larguras da versao final NAO conferidas (login)"},
419306          {"id": "zn67_potzel1976", "species": "67Zn (Mossbauer, 93 keV)", "clock": False, "kind": "mossbauer",
419307           "E_keV": 93.312, "tau_s": 13.085e-6, "width_um_s": 0.36, "width_unc_um_s": 0.04, "error_bar_verified": False,
419308           "note": ("NAO e' relogio e NAO e' a linha mais estreita: e' a medida DIRETA de largura com o MAIOR ALCANCE para uma lei em omega^2 (93 keV). "
419309                    "Largura BRUTA fonte (Ga)ZnO x absorvedor ZnO (sem subtrair espessura: conservador); excesso = 4 Gamma_phi (os dois lados defasam); "
419310                    "o +-0,04 lido como 1 sigma [NAO VERIFICADO]: cota NOMINAL"),
419311           "source": ("W. Potzel, A. Forster, G. M. Kalvius, J. Phys. Colloq. 37, C6-691 (1976), doi 10.1051/jphyscol:19766143; E e T1/2 do ENSDF "
419312                      "(IAEA LiveChart API: E = 93,312(5) keV, T1/2 = 9,07(4) us)"),
419313           "date": "1976-12", "verification": "SO' O RESUMO (HAL jpa-00216660 e CORE/EDP); texto integral NAO aberto (anti-bot); ENSDF baixado pela API da IAEA"},
419314      ],
419315      "gwosc_echo_npz_sha256": "d03536e834ae778dee66a143f859b4f0f416be84b373a894c03ecef67c008b16",
419316      "gwosc_echo_source": ("cache/gw/GWOSC_ECHO_WINDOWS_V1.npz (extrator v341, janelas [-16,+4] s em torno da fusao; strain calibrado do GWOSC a 4 kHz); "
419317                            "o pino sha256 acima foi lido por script em 19/09/2026 e e' conferido contra o ARQUIVO, nao so' contra o manifesto vizinho"),
419318      "ligo_published_reference": ("curvas LIGO-T2000012-v2 (O3 medido: L1 minimo 4,16e-24 /sqrt(Hz) em 209 Hz; H1 4,53e-24 em 165 Hz), baixadas do DCC "
419319                                   "publico em 19/09/2026; Buikema et al., PRD 102, 062003 (2020), abstract"),
419320      "lpi": [
419321          {"id": "galileo_delva2018", "quantity": "alpha_rs (violacao do redshift gravitacional)", "value": 0.19e-5, "sigma": 2.48e-5,
419322           "source": "P. Delva et al., 'Gravitational Redshift Test Using Eccentric Galileo Satellites', Phys. Rev. Lett. 121, 231101 (2018); arXiv:1812.03711",
419323           "date": "2018-12", "verification": "abstract do arXiv lido: '(+0.19 +- 2.48)x10^-5 at 1 sigma'"},
419324          {"id": "lpi_filzinger2023", "quantity": "(c^2/alpha) d alpha/d Phi (LPI dependente de especie, 171Yb+ E3/E2)", "value": -2.4e-9, "sigma": 3.0e-9,
419325           "source": "M. Filzinger et al., Phys. Rev. Lett. 130, 253001 (2023); arXiv:2301.03433",
419326           "date": "2023-06", "verification": "abstract e PDF do arXiv lidos (Eqs. 9 e 10 do apendice)"},
419327          {"id": "cassini_bertotti2003", "quantity": "gamma_PPN - 1 (atraso de Shapiro)", "value": 2.1e-5, "sigma": 2.3e-5,
419328           "source": "B. Bertotti, L. Iess, P. Tortora, 'A test of general relativity using radio links with the Cassini spacecraft', Nature 425, 374-376 (2003)",
419329           "date": "2003-09", "verification": "abstract via Europe PMC: 'gamma = 1 + (2.1 +/- 2.3) x 10(-5)'"},
419330      ],
419331  }
419332  
419333  
419334  def prove_clock_test_protocol_v369(ONE, core):
419335      """v369 -- O TESTE DOS RELOGIOS: O PROTOCOLO, REGISTRADO COM HASH [ADITIVO; nao gateia 1=1].
419336      Ordem do operador (19/09/2026): inserir no um.py e no artigo o teste com os relogios, com a expectativa [INPUT do operador] de que o
419337      arcabouco de agora permita alcancar 5 sigma. O portao do poder veio ANTES do registro: o alcance experimental foi reconferido com fonte
419338      e data, e o arcabouco foi varrido (um.py, kernel, acervo) em busca de mudanca de MAGNITUDE ou de OBSERVAVEL.
419339      NAO-CEGO, DITO SEM ATENUAR: a literatura foi lida, o ruido do LIGO foi medido pela gerencia (rascunho das 08:55 e teste das 09:19 de
419340      19/09/2026) e pelos ceticos, e a funcao FINAL deste rito foi executada inteira num ensaio ANTES de o hash ser gravado. O hash do
419341      protocolo trava as REGRAS (lei, leituras, estimadores, parametros executados, matriz de vereditos), o sha256 da literatura embutida e o
419342      pino do dado; o CODIGO e' travado pelo sha256 gravado no arquivo de registro (fn_sha256), conferido na incorporacao e na verificacao.
419343      Nada disso trava cegueira: um pre-registro de verdade exigiria dado novo.
419344      A lei nao diz a que Hamiltoniano se aplica. Perguntado (19/09/2026), o operador remeteu ao banco de pesquisa da sessao auxiliar (Codex);
419345      la', 'vacuo = dephasing' (frase dele) recebe duas realizacoes matematicas (pinching completo, estacionario; pinching parcial, com
419346      movimento) e a identificacao fisica fica ABERTA. Por isso as tres leituras de laboratorio entram CONDICIONAIS."""
419347      record = {
419348          "version": "CLOCK_TEST_V1", "status": "REGISTERED_AFTER_FULL_DRY_EVALUATION__NOT_BLIND_TO_LITERATURE_AND_TO_LIGO_NOISE",
419349          "law": "Gamma_omega = (1/2) beta tau_star omega^2 ; beta = alpha_CODATA2018 sqrt(e) em runtime ; tau_star = t_Planck [PRINCIPLED IDENTIFICATION]",
419350          "equivalence": ("forma de Milburn (PRA 44, 5401, 1991), com o TEMPO beta*tau_star no papel do inverso da taxa gamma de Milburn: "
419351                          "d rho/dt = -(beta tau_star/(2 hbar^2)) [H,[H,rho]]"),
419352          "readings": {
419353              "P1_LOCAL_MATTER": {"H": "Hamiltoniano interno de cada atomo/nucleo, independente por particula",
419354                                  "observable": "perda de contraste (Ramsey/eco) ou largura homogenea de linha",
419355                                  "estimator": ("cota de 95%: 1/(T - k95 dT) [coerencia] ; pi (FWHM + k95 dFWHM) [largura] ; "
419356                                                "((E/hbar)(w + k95 dw)/c - 2/tau)/4 [Mossbauer: fonte x absorvedor, os dois lados defasam]; "
419357                                                "sem barra verificada a cota e' NOMINAL; largura abaixo do natural = INPUT_INCONSISTENT, fora da conta"),
419358                                  "power": ("Z = Gamma_pred / sigma_excess, so' onde ha' piso modelado publicado; POWERED sse Z >= nsigma_power. POWERED e' "
419359                                            "afirmacao de PODER, nao de resultado: detectar ou falsificar pelo EXCESSO sobre o piso exige emenda datada (o "
419360                                            "orcamento Raman + colisoes nao e' publicado com barras); sem ela, POWERED nao conclui nada sobre a lei"),
419361                                  "falsification": ("FALSIFIED_IN_READING sse Gamma_pred excede a cota a z_bonf NA MESMA FORMA DO ESTIMADOR (1/(T - z dT) na "
419362                                                    "coerencia, infinita se T - z dT <= 0; pi (FWHM + z dFWHM) na largura; ((E/hbar)(w + z dw)/c - 2/tau)/4 no "
419363                                                    "Mossbauer), numa plataforma com barra de erro VERIFICADA, com z = um lado a nsigma_falsify com correcao "
419364                                                    "de Bonferroni sobre essas plataformas")},
419365              "P2_LOCAL_MODE_WITH_LIGHT": {"H": "hbar omega a^dagger a de cada modo de campo localizado (a luz de cada braco de um interferometro), independente entre regioes separadas",
419366                                           "observable": "ruido branco de deformacao na leitura diferencial de um interferometro de ondas gravitacionais",
419367                                           "estimator": ("PSD unilateral media em [band_Hz] de cada serie de cache/gw/GWOSC_ECHO_WINDOWS_V1 (sha256 do npz conferido contra o PINO "
419368                                                         "da literatura e contra o manifesto), so' t_rel <= t_max_s (longe da fusao), segmentos Hann de seg_s com 50% de "
419369                                                         "sobreposicao; erro = dispersao entre segmentos / sqrt(K) (subestimado ~10% pela sobreposicao; o fator de erro que desfaria a "
419370                                                         "exclusao e' CALCULADO no resultado: min_err_factor_to_undo_exclusion); series descartadas contadas com o motivo"),
419371                                           "prediction": ("PSD_pred = factor * beta tau_star (unilateral, deformacao^2/Hz): a forma de Milburn APLICADA POR MODO (generalizacao "
419372                                                          "local do tipo da eq. (12) de Diosi, Braz. J. Phys. 35, 260, 2005; a de Milburn vale para o H total, com um tempo "
419373                                                          "comum, e nela um Michelson de bracos iguais e' cego) = ruido branco de frequencia fracional "
419374                                                          "com S_y = 2 beta tau_star por braco; h = -(y_x - y_y); bracos independentes -> S_h = 4 beta tau_star; ASD = 2 sqrt(beta tau_star)"),
419375                                           "exclusion": "EXCLUDED_IN_READING sse, em >= frac_min das series, PSD_pred > (1 + cal_amplitude)^2 (PSD_med + nsigma sigma)",
419376                                           "validity": "so' vale com o jitter de cada braco coerente ao longo dos 4 km e independente entre os bracos (correlacao < ~0,98); supermodos coletivos ou tempo global: cego"},
419377              "P3_UNIVERSAL": {"H": "Hamiltoniano total (um tempo estocastico comum a tudo)",
419378                               "observable": "nenhum local: e' reparametrizacao do tempo; toda comparacao de relogios e todo interferometro sao cegos por construcao",
419379                               "verdict": "P3_NO_LOCAL_OBSERVABLE (nao e' teste; e' dito como tal)"},
419380          },
419381          "exec_params": {"P1": {"k95": 1.645, "nsigma_falsify": 5.0, "nsigma_power": 5.0, "nsigma_detect": 5.0,
419382                                 "coherence_T_unc_rule": "usa-se a MAIOR incerteza publicada"},
419383                          "P2": {"factor": 4.0, "band_Hz": [100.0, 300.0], "cal_amplitude": 0.20, "t_max_s": -2.0, "seg_s": 1.0, "frac_min": 0.75, "nsigma": 5.0,
419384                                 "injection_seed": 3691, "injection_tol": 0.20, "min_series": 10, "min_len_s": 4.0},
419385                          "P1_mc_sanity": {"T_s": [5.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0], "sigma_C": 0.01, "n": 400, "seed": 369,
419386                                           "status": "[SANITY, fora de all_verified]: parametros INPUT; mostra so' que o estimador de excesso morde, nao o alcance"}},
419387          "literature_sha256": sha_obj(_V369_CLOCK_LITERATURE),
419388          "root_law_transpositions": ("Gamma_ij = (1/2) beta (sqrt k_i - sqrt k_j)^2 com k = E tau_star/hbar e taxa em unidades de 1/tau_star, isto e' "
419389                                      "Gamma_ij = (beta/(2 hbar)) (sqrt E_i - sqrt E_j)^2, independente de tau_star; coeficiente IR = beta/(8 kbar); lidas kbar = 0, "
419390                                      "kbar = repouso do atomo, kbar = 1 (o codigo), kbar = 1/4 (Ebar = E_P/4, o canonico)"),
419391          "tau_star_alternatives": "t_P (canonico), t_P/beta (Artigo A), t_mod Unruh-g com g terrestre, G M/c^3 com M = Terra e com M = o atomo (o ramo B exige nomear M)",
419392          "lpi_conditional": "aritmetica CONDICIONAL: se houvesse correcao de ordem beta, sem supressao, em alpha_rs, em (c^2/alpha) d alpha/d Phi ou em gamma_PPN - 1, a quantos sigma estaria excluida (nao e' predicao da TGL)",
419393          "five_sigma_requirement": "sigma_excess <= Gamma_pred/5 em cada plataforma; hbar omega necessario com o sigma de hoje; GHZ N^2 [PROJECAO]",
419394          "questions_asked": "as duas perguntas da gerencia (19/09/2026): o ruido do tempo e' proprio de cada sistema ou comum? a luz defasa como sistema proprio?",
419395          "operator_answer_verbatim_sha256": hashlib.sha256(_OPERATOR_19SET_PARTITION_VERBATIM.encode("utf-8")).hexdigest(),
419396          "partition_declared": ("MODULAR_LAB_BRIDGE_OPEN -- [INPUT do operador, 19/09/2026; excerto TRANSLITERADO: 'essa resposta esta no banco dados de pesquisa "
419397                                 "feito pelo chatgpt me modo codex como sessao auxiliar' / 'idem a resposta anterior...'; o verbatim byte a byte esta em "
419398                                 "_OPERATOR_19SET_PARTITION_VERBATIM, sha256 acima]; lido o banco: 'vacuo=dephasing' e' frase do operador [INPUT/ONTO] com duas "
419399                                 "realizacoes matematicas; a identificacao fisica fica [OPEN]; se a luz sofre a lei, o banco nao diz (varredura declarada); as "
419400                                 "leituras P1, P2 e P3 sao CONDICIONAIS; qualquer escolha posterior entre elas sera declarada NAO-CEGA"),
419401          "verdict_composition": ("TGL_CLOCKS_V1__<P1>__<P2>__P3_NO_LOCAL_OBSERVABLE__PARTITION_<etiqueta>__<numeros> (as leituras primeiro: superficies cortam em 72). "
419402                                  "Checks = so' os que dependem de entrada externa (o dado do cache): P2 integro e injecao; all_verified = os dois. Injecao "
419403                                  "reprovada com o dado presente: a leitura P2 NAO se sela (token P2_INJECTION_FAILED; P1 intacta). Dado ausente: "
419404                                  "P2_AWAITING_DATA; dado que nao confere o pino ou leitura que falha: P2_INPUT_INTEGRITY_FAILED (recusas ditas; P1 se sela so'). "
419405                                  "Guardas (funcoes de entradas travadas: hash e literatura, cota finita, palavra proibida): nao contam como teste; "
419406                                  "se uma falha, NOT_SEALED_THIS_RUN__GUARD_FAILED. A lei-raiz e' RESULTADO (root_law), nao check"),
419407          "allowed_verdicts": ["TGL_CLOCKS_V1__P1_{POWERED|NOT_FALSIFIED_UNDERPOWERED|FALSIFIED_IN_READING}__P2_{EXCLUDED_IN_READING|NOT_EXCLUDED|AWAITING_DATA|INPUT_INTEGRITY_FAILED|INJECTION_FAILED}__P3_NO_LOCAL_OBSERVABLE__...",
419408                               "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__{PROTOCOL_EDITED_OR_ABSENT|GUARD_FAILED|EXCEPTION}__..."],
419409          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
419410      }
419411      ph = sha_obj(record)[:16]
419412      ok = bool(ph == _V369_CLOCK_PROTOCOL_HASH)
419413      return {"record": record, "protocol_hash": ph, "registered_hash": _V369_CLOCK_PROTOCOL_HASH, "all_verified": ok, "does_not_gate_core": True,
419414              "verdict": "CLOCK_TEST_V1_PROTOCOL_REGISTERED__HASH_MATCHES" if ok else "CLOCK_TEST_V1_PROTOCOL_EDITED_AFTER_REGISTRATION"}
419415  
419416  
419417  def _v369_band_psd(h, fs, f_lo, f_hi, seg_s=1.0):
419418      """PSD unilateral media na banda, por segmento (Hann, 50% de sobreposicao): devolve (media, erro da media, K)."""
419419      n = int(round(seg_s * fs)); step = n // 2; w = np.hanning(n); U = float((w ** 2).sum())
419420      f = np.fft.rfftfreq(n, 1.0 / fs); band = (f >= f_lo) & (f <= f_hi)
419421      vals = []
419422      for i in range(0, len(h) - n + 1, step):
419423          x = h[i:i + n] - float(np.mean(h[i:i + n]))
419424          P = 2.0 * np.abs(np.fft.rfft(x * w)) ** 2 / (fs * U)
419425          vals.append(float(P[band].mean()))
419426      v = np.asarray(vals)
419427      if len(v) < 3:
419428          return float("nan"), float("nan"), int(len(v))
419429      return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))), int(len(v))
419430  
419431  
419432  def _v369_p2_ligo(gam, prm, pin):
419433      """P2 -- leitura por modo localizado com a luz: PSD unilateral prevista = factor * gamma (deformacao^2/Hz), contra o ruido TOTAL medido
419434      nas series GWOSC do cache do programa. O ruido total e' cota superior de qualquer componente nao correlacionada: se a previsao passa do
419435      total medido, a leitura esta' excluida. Sem o arquivo: AWAITING_DATA (o espelho publico nao carrega o npz de ~111 MB). Arquivo que nao
419436      confere o pino, ou leitura que falha: INPUT_INTEGRITY_FAILED -- recusa dita, nunca excecao que derrube o rito."""
419437      gw_dir = os.path.join(CACHE, "gw")
419438      npz_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.npz"); man_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.manifest.json")
419439      if not (os.path.exists(npz_p) and os.path.exists(man_p)):
419440          return {"verdict": "P2_AWAITING_DATA", "expected": [npz_p, man_p],
419441                  "reason": "o strain GWOSC (npz de ~111 MB) nao esta' no cache desta rodada; o espelho publico nao o carrega (limite de 100 MB do GitHub)"}
419442      try:
419443          hs = hashlib.sha256()
419444          with open(npz_p, "rb") as fh:
419445              for b in iter(lambda: fh.read(1 << 22), b""):
419446                  hs.update(b)
419447          with open(man_p, "rb") as fh:
419448              mb = fh.read()
419449          man = json.loads(mb.decode("utf-8-sig"))
419450          npz_sha = hs.hexdigest()
419451          if npz_sha != pin or npz_sha != (man.get("npz") or {}).get("sha256"):
419452              return {"verdict": "P2_INPUT_INTEGRITY_FAILED", "npz_sha16": npz_sha[:16], "pin_sha16": pin[:16],
419453                      "manifest_sha16": hashlib.sha256(mb).hexdigest()[:16]}
419454          factor = float(prm["factor"]); band = [float(x) for x in prm["band_Hz"]]; cal = float(prm["cal_amplitude"])
419455          t_max = float(prm["t_max_s"]); seg = float(prm["seg_s"]); fmin = float(prm["frac_min"]); nsg = float(prm["nsigma"])
419456          n_min = int(prm["min_series"]); len_min = float(prm["min_len_s"])
419457          psd_pred = factor * gam
419458          rows = []; skipped = {}
419459          with np.load(npz_p) as Z:
419460              files = set(Z.files); ser = {}
419461              for s in man["series"]:
419462                  if s.get("status") != "OK":
419463                      continue
419464                  key = "%s_%s" % (s["event"], s["det"])
419465                  if key not in files:
419466                      skipped[key] = "chave ausente no npz"; continue
419467                  h = np.asarray(Z[key], dtype=np.float64); fs = float(s["fs"])
419468                  t = np.arange(len(h)) / fs + float(s["t_rel_start_s"])
419469                  x = h[t <= t_max]
419470                  if not np.all(np.isfinite(x)):
419471                      skipped[key] = "valores nao finitos antes de t_max"; continue
419472                  if len(x) < int(len_min * fs):
419473                      skipped[key] = "curta: %.2f s antes de t_max (minimo %.1f s)" % (len(x) / fs, len_min); continue
419474                  m, e, K = _v369_band_psd(x, fs, band[0], band[1], seg)
419475                  if not (m == m and e == e and m > 0):
419476                      skipped[key] = "PSD invalida (K = %d segmentos)" % K; continue
419477                  ser[key] = (x, fs)
419478                  thr = (1.0 + cal) ** 2 * (m + nsg * e)
419479                  rows.append({"series": key, "psd_mean": m, "psd_err": e, "K": K, "asd": math.sqrt(m), "ratio_asd_pred_over_meas": math.sqrt(psd_pred / m),
419480                               "z_excl_with_cal": ((psd_pred - (1.0 + cal) ** 2 * m) / ((1.0 + cal) ** 2 * e)) if e > 0 else float("nan"),
419481                               "err_factor_to_undo": (((psd_pred / (1.0 + cal) ** 2 - m) / (nsg * e)) if e > 0 else float("inf")),
419482                               "excluded": bool(psd_pred > thr)})
419483              if len(rows) < n_min:
419484                  return {"verdict": "P2_AWAITING_DATA", "reason": "menos de %d series validas no cache" % n_min, "n_series": len(rows),
419485                          "n_skipped": len(skipped), "skipped": skipped}
419486              frac = sum(1 for r in rows if r["excluded"]) / float(len(rows))
419487              asds = np.array([r["asd"] for r in rows]); med = float(np.median(asds)); best = float(asds.min())
419488              im = int(np.argsort(asds)[len(asds) // 2]); rk = rows[im]["series"]; x, fs = ser[rk]
419489              rng = np.random.default_rng(int(prm["injection_seed"]))
419490              xi = x + rng.normal(0.0, math.sqrt(psd_pred * fs / 2.0), len(x))
419491              m0, _, _ = _v369_band_psd(x, fs, band[0], band[1], seg); m1, _, _ = _v369_band_psd(xi, fs, band[0], band[1], seg)
419492              rec = (m1 - m0) / psd_pred
419493      except Exception as ex:
419494          return {"verdict": "P2_INPUT_INTEGRITY_FAILED", "error": repr(ex)[:300]}
419495      gamma_ub = (1.0 + cal) ** 2 * float(np.median([r["psd_mean"] for r in rows])) / factor
419496      exc = [r["err_factor_to_undo"] for r in rows if r["excluded"]]
419497      return {"verdict": ("P2_EXCLUDED_IN_READING" if frac >= fmin else "P2_NOT_EXCLUDED"), "n_series": len(rows), "fraction_excluded": frac,
419498              "n_excluded": sum(1 for r in rows if r["excluded"]), "psd_pred": psd_pred, "asd_pred": math.sqrt(psd_pred),
419499              "asd_meas_median": med, "asd_meas_best": best, "ratio_asd_median": math.sqrt(psd_pred) / med,
419500              "gamma_upper_bound_s_median_with_cal": gamma_ub, "orders_excluded_median_with_cal": math.log10(gam / gamma_ub),
419501              "gamma_upper_bound_note": "serie MEDIANA, com a margem de calibracao, sem nivel de confianca (nsigma nao entra)",
419502              "min_err_factor_to_undo_exclusion": (min(exc) if exc else None), "n_skipped": len(skipped), "skipped": skipped,
419503              "injection": {"series": rk, "recovered_over_injected": rec, "tol": float(prm["injection_tol"])}, "band_Hz": band, "cal_amplitude": cal,
419504              "factor": factor, "npz_sha16": npz_sha[:16], "manifest_sha16": hashlib.sha256(mb).hexdigest()[:16], "rows": rows}
419505  
419506  
419507  def _v369_z_one_sided(p):
419508      """z com cauda unilateral p (bissecao em erfc; sem scipy)."""
419509      lo, hi = 0.0, 40.0
419510      for _ in range(200):
419511          mid = 0.5 * (lo + hi)
419512          if 0.5 * math.erfc(mid / math.sqrt(2.0)) > p:
419513              lo = mid
419514          else:
419515              hi = mid
419516      return 0.5 * (lo + hi)
419517  
419518  
419519  def prove_clock_test_result_v369(ONE, core):
419520      """v369 -- O TESTE DOS RELOGIOS: O RESULTADO [ADITIVO; nao gateia 1=1; laboratorio jamais vira prova matematica].
419521      Le o protocolo registrado (hash travado), aplica-o aos dados de literatura embutidos (P1) e ao strain do GWOSC do cache do programa
419522      (P2, pino sha256), e diz que P3 nao tem observavel local. O numero corrige a frase: o '5 sigma' esperado pelo operador [INPUT] e' medido
419523      aqui contra o alcance de hoje. Qualquer excecao vira recusa dita (NOT_SEALED_THIS_RUN), nunca queda do rito inteiro."""
419524      t0 = time.time()
419525      try:
419526          return _v369_clock_result_body(ONE, core, t0)
419527      except Exception as ex:
419528          return {"verdict": "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__EXCEPTION", "error": repr(ex)[:300], "all_verified": False,
419529                  "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3)}
419530  
419531  
419532  def _v369_clock_result_body(ONE, core, t0):
419533      proto = core.get("clock_test_protocol_v369") or {}
419534      rec = proto.get("record") or {}
419535      ph = sha_obj(rec)[:16] if rec else None
419536      if not rec or ph != _V369_CLOCK_PROTOCOL_HASH or rec.get("literature_sha256") != sha_obj(_V369_CLOCK_LITERATURE):
419537          return {"verdict": "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__PROTOCOL_EDITED_OR_ABSENT", "all_verified": False, "protocol_hash": ph,
419538                  "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3)}
419539      P1p = rec["exec_params"]["P1"]; k95 = float(P1p["k95"]); nsf = float(P1p["nsigma_falsify"])
419540      nsp = float(P1p["nsigma_power"]); nsd = float(P1p["nsigma_detect"])
419541      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
419542      tau = math.sqrt(HBAR_EXACT * G_NEWTON / C_LIGHT ** 5)
419543      gam = beta * tau
419544      eV = 1.602176634e-19
419545      L = _V369_CLOCK_LITERATURE
419546      nu_th = L["th229_freq_kHz"] * 1e3; nu_sr = nu_th / L["ratio_th_sr"]
419547      w_of = {"TH": 2.0 * math.pi * nu_th, "SR": 2.0 * math.pi * nu_sr}
419548      n_ver = sum(1 for p in L["platforms"] if p.get("error_bar_verified"))
419549      z_bonf = _v369_z_one_sided(0.5 * math.erfc(nsf / math.sqrt(2.0)) / max(n_ver, 1))
419550      # ---------------- P1: materia local por particula ----------------
419551      p1 = []
419552      for p in L["platforms"]:
419553          if p["kind"] == "mossbauer":
419554              w = p["E_keV"] * 1e3 * eV / HBAR_EXACT
419555          else:
419556              w = w_of.get(p.get("freq")) or 2.0 * math.pi * float(p["freq_Hz"])
419557          g_pred = 0.5 * gam * w * w
419558          sx = None
419559          if p["kind"] == "coherence":
419560              cen = 1.0 / p["T_s"]; sig = p["T_unc_s"] / p["T_s"] ** 2
419561              T_lo = p["T_s"] - k95 * p["T_unc_s"]; ub = (1.0 / T_lo) if T_lo > 0 else float("inf")
419562              T_z = p["T_s"] - z_bonf * p["T_unc_s"]; thr_z = (1.0 / T_z) if T_z > 0 else float("inf")   # a MESMA forma do estimador (nao a linearizada)
419563              if p.get("floor_per_s") is not None:
419564                  sx = math.hypot(sig, p["floor_unc_per_s"])
419565          elif p["kind"] == "mossbauer":
419566              wc = w * p["width_um_s"] * 1e-6 / C_LIGHT; ws = w * p["width_unc_um_s"] * 1e-6 / C_LIGHT
419567              cen = (wc - 2.0 / p["tau_s"]) / 4.0; sig = ws / 4.0; ub = (wc + k95 * ws - 2.0 / p["tau_s"]) / 4.0
419568              thr_z = (wc + z_bonf * ws - 2.0 / p["tau_s"]) / 4.0
419569          else:
419570              cen = math.pi * p["fwhm_Hz"]; sig = math.pi * p["fwhm_unc_Hz"]; ub = math.pi * (p["fwhm_Hz"] + k95 * p["fwhm_unc_Hz"])
419571              thr_z = math.pi * (p["fwhm_Hz"] + z_bonf * p["fwhm_unc_Hz"])
419572          consistent = bool(ub > 0 and math.isfinite(ub))
419573          kind95 = "95CL" if (p.get("error_bar_verified") and sig > 0) else "NOMINAL"
419574          falsifiable = bool(consistent and kind95 == "95CL" and math.isfinite(thr_z))
419575          det5 = nsd * sx if sx else None
419576          p1.append({"id": p["id"], "species": p["species"], "clock": bool(p.get("clock")), "omega_rad_s": w, "Gamma_pred_per_s": g_pred,
419577                     "Gamma_central_per_s": cen, "sigma_per_s": sig, "Gamma_ub_per_s": (ub if consistent else float("nan")), "bound_kind": kind95,
419578                     "input_consistent": consistent, "sigma_excess_per_s": sx, "Z_expected": ((g_pred / sx) if sx else None),
419579                     "deficit_orders_bound": (math.log10(ub / g_pred) if consistent else float("nan")),
419580                     "deficit_orders_5sigma_detect": (math.log10(det5 / g_pred) if det5 else None),
419581                     "tau_star_max_s": ((2.0 * ub / (beta * w * w)) if consistent else float("nan")),
419582                     "falsify_threshold_per_s": thr_z, "falsifiable": falsifiable, "falsified_in_reading": bool(falsifiable and g_pred > thr_z),
419583                     "source": p["source"], "date": p["date"], "verification": p["verification"], "T_s": p.get("T_s")})
419584      ok_rows = [r for r in p1 if r["input_consistent"]]
419585      clk95 = [r for r in ok_rows if r["clock"] and r["bound_kind"] == "95CL"]
419586      det_rows = [r for r in ok_rows if r["deficit_orders_5sigma_detect"] is not None]
419587      best5 = min(det_rows, key=lambda r: r["deficit_orders_5sigma_detect"]) if det_rows else None
419588      best_clk = min(clk95, key=lambda r: r["deficit_orders_bound"]) if clk95 else None
419589      best_any = min(ok_rows, key=lambda r: r["deficit_orders_bound"]) if ok_rows else None
419590      th_rows = [r for r in clk95 if r["species"].startswith("229Th")]
419591      th_best = min(th_rows, key=lambda r: r["deficit_orders_bound"]) if th_rows else None
419592      tau_clk = min(r["tau_star_max_s"] for r in clk95) if clk95 else float("nan")
419593      tau_any_row = min(ok_rows, key=lambda r: r["tau_star_max_s"]) if ok_rows else None
419594      if any(r["falsified_in_reading"] for r in p1):
419595          v1 = "P1_FALSIFIED_IN_READING"
419596      elif any((r["Z_expected"] or 0.0) >= nsp for r in p1):
419597          v1 = "P1_POWERED"   # afirmacao de PODER, nao de resultado (registro: deteccao/falsificacao pelo excesso exige emenda datada)
419598      else:
419599          v1 = "P1_NOT_FALSIFIED_UNDERPOWERED"
419600      # [SANITY, fora de all_verified e fora do selamento]: o estimador de excesso morde (parametros INPUT do registro). Try proprio:
419601      # uma sanidade nao pode selar nem deixar de selar o resultado.
419602      mcp = rec["exec_params"]["P1_mc_sanity"]
419603      try:
419604          rng = np.random.default_rng(int(mcp["seed"]))
419605          Tj = np.array(mcp["T_s"], dtype=float); sC = float(mcp["sigma_C"]); kim = next(p for p in L["platforms"] if p["id"] == "sr87_kim2025")
419606          floor, sfl = kim["floor_per_s"], kim["floor_unc_per_s"]
419607          if floor is None or sfl is None:
419608              raise ValueError("o piso do Kim nao esta' na literatura embutida")
419609  
419610          def _fit_excess(gx, n=int(mcp["n"])):
419611              out = []
419612              for _ in range(n):
419613                  C = np.exp(-(floor + gx) * Tj) + rng.normal(0.0, sC, len(Tj))
419614                  C = np.clip(C, 1e-6, None); y = np.log(C); wts = (C / sC) ** 2
419615                  A = np.vstack([np.ones_like(Tj), -Tj]).T; Wm = np.diag(wts)
419616                  coef = np.linalg.solve(A.T @ Wm @ A, A.T @ Wm @ y)
419617                  out.append(coef[1] - rng.normal(floor, sfl))
419618              out = np.asarray(out); return float(out.mean()), float(out.std(ddof=1))
419619          m0, s0 = _fit_excess(0.0); m5, s5 = _fit_excess(5.0 * s0)
419620          sanity = {"status": mcp["status"], "null": {"mean": m0, "sd": s0, "z": m0 / s0}, "five_sigma": {"injected": 5.0 * s0, "mean": m5, "sd": s5, "z": m5 / s5},
419621                    "bites": bool(abs(m0 / s0) < 3.0 and 3.5 <= m5 / s5 <= 6.5)}
419622      except Exception as ex_s:
419623          sanity = {"status": mcp.get("status"), "skipped": repr(ex_s)[:200], "bites": None}
419624      # ---------------- P2: modo local com a luz (LIGO, dado real do cache, pino sha256) ----------------
419625      p2 = _v369_p2_ligo(gam, rec["exec_params"]["P2"], L["gwosc_echo_npz_sha256"])
419626      p2_rows = p2.pop("rows", [])
419627      tau_p2 = (p2["gamma_upper_bound_s_median_with_cal"] / beta) if "gamma_upper_bound_s_median_with_cal" in p2 else None
419628      # ---------------- P3 ----------------
419629      p3 = {"verdict": "P3_NO_LOCAL_OBSERVABLE",
419630            "reason": "com o Hamiltoniano total, [H,[H,rho]] preserva toda distribuicao de energia; um tempo estocastico comum e' reparametrizacao: nenhuma razao de frequencias, largura ou franja o ve"}
419631      # ---------------- lei-raiz e tau* alternativos (transposicoes; nenhuma e' a lei canonica) ----------------
419632      w_sr = w_of["SR"]; hw = HBAR_EXACT * w_sr
419633      m_u = 1.66053906660e-27; GM_E = 3.986004418e14            # [KNOWN, CODATA 2018 e IERS 2010 -- constantes de referencia, nao reabertas]
419634      Mc2 = 87.0 * m_u * C_LIGHT ** 2                             # 87Sr aproximado por A*m_u (erro < 0,2%; a margem da exclusao e' ~1e4)
419635      ub_sr = kim_ub = next(r["Gamma_ub_per_s"] for r in p1 if r["id"] == "sr87_kim2025")
419636  
419637      def _root(E_lo):
419638          # forma estavel: (sqrt(a+d) - sqrt(a))^2 = d^2/(sqrt(a+d) + sqrt(a))^2 (sem cancelamento quando a >> d)
419639          return (beta / (2.0 * HBAR_EXACT)) * hw * hw / (math.sqrt(E_lo + hw) + math.sqrt(E_lo)) ** 2
419640      E_P = HBAR_EXACT / tau
419641      rl = {"kbar_zero_Gamma_per_s": _root(0.0), "kbar_rest_mass_Gamma_per_s": _root(Mc2), "kbar_code_1_Gamma_per_s": _root(E_P),
419642            "kbar_quarter_EP_Gamma_per_s": _root(0.25 * E_P), "Gamma_canonical_per_s": 0.5 * gam * w_sr * w_sr, "Gamma_ub_Sr_95_per_s": kim_ub,
419643            "units_note": "as leituras usam as unidades do proprio modulo P6 (k = E tau*/hbar, taxa em 1/tau*): tau* cancela"}
419644      rl["kbar_zero_excluded"] = bool(rl["kbar_zero_Gamma_per_s"] > ub_sr)
419645      rl["kbar_rest_mass_excluded"] = bool(rl["kbar_rest_mass_Gamma_per_s"] > ub_sr)
419646      rl["code_over_canonical"] = rl["kbar_code_1_Gamma_per_s"] / rl["Gamma_canonical_per_s"]
419647      rl["quarter_EP_over_canonical"] = rl["kbar_quarter_EP_Gamma_per_s"] / rl["Gamma_canonical_per_s"]
419648      g_atom = 0.5 * beta * (G_NEWTON * 87.0 * m_u / C_LIGHT ** 3) * w_sr ** 2
419649      alt = {"tP_over_beta_vs_clock_5sigma_orders": ((best5["deficit_orders_5sigma_detect"] - math.log10(1.0 / beta)) if best5 else None),
419650             "tP_over_beta_vs_best_matter_bound_orders": ((best_any["deficit_orders_bound"] - math.log10(1.0 / beta)) if best_any else None),
419651             "unruh_g_Gamma_Sr_per_s": 0.5 * beta * (2.0 * math.pi * C_LIGHT / 9.80665) * w_sr ** 2,
419652             "GM_earth_over_c3_Gamma_Sr_per_s": 0.5 * beta * (GM_E / C_LIGHT ** 3) * w_sr ** 2,
419653             "Gm_atom_over_c3_Gamma_Sr_per_s": g_atom}
419654      alt["unruh_g_excluded"] = bool(alt["unruh_g_Gamma_Sr_per_s"] > ub_sr); alt["GM_earth_excluded"] = bool(alt["GM_earth_over_c3_Gamma_Sr_per_s"] > ub_sr)
419655      alt["Gm_atom_invisible"] = bool(g_atom < ub_sr)   # abaixo da cota do Sr: invisivel ao dado (e ainda abaixo da canonica)
419656      alt["Gm_atom_below_canonical"] = bool(g_atom < rl["Gamma_canonical_per_s"])
419657      # ---------------- EP/LPI: aritmetica CONDICIONAL (nao e' predicao da TGL) ----------------
419658      lpi = [{"id": e["id"], "quantity": e["quantity"], "sigma": e["sigma"], "sigmas_if_order_beta": beta / e["sigma"], "source": e["source"], "date": e["date"]}
419659             for e in L["lpi"]]
419660      lpi_range = [min(x["sigmas_if_order_beta"] for x in lpi), max(x["sigmas_if_order_beta"] for x in lpi)]
419661      # ---------------- 5 sigma ----------------
419662      req = {}
419663      if best5:
419664          w_req = math.sqrt(2.0 * nsd * best5["sigma_excess_per_s"] / gam)
419665          req = {"sigma_excess_needed_per_s": best5["Gamma_pred_per_s"] / nsd, "sigma_excess_today_per_s": best5["sigma_excess_per_s"],
419666                 "hbar_omega_needed_eV_at_todays_sigma": HBAR_EXACT * w_req / eV, "ghz_N_needed": math.sqrt(nsd * best5["sigma_excess_per_s"] / best5["Gamma_pred_per_s"]),
419667                 "platform": best5["id"], "note": "com a resolucao MAIS FAVORAVEL publicada: os numeros sao LIMITES INFERIORES"}
419668      # ---------------- veredito ----------------
419669      part = str(rec.get("partition_declared", "")); part_tag = part.split(" ")[0] if part else "UNDECLARED"
419670      _o = lambda x: ("%.1f" % x).replace(".", "P") if isinstance(x, float) and math.isfinite(x) else "NA"
419671      _e = lambda x: ("%.1e" % x).replace(".", "P").replace("+", "") if isinstance(x, float) and math.isfinite(x) else "NA"
419672      has_data = p2.get("verdict") in ("P2_EXCLUDED_IN_READING", "P2_NOT_EXCLUDED")
419673      inj = (p2.get("injection") or {}).get("recovered_over_injected")
419674      inj_ok = bool(has_data and isinstance(inj, float) and math.isfinite(inj)
419675                    and abs(inj - 1.0) < float(rec["exec_params"]["P2"]["injection_tol"]))
419676      if has_data and not inj_ok:
419677          # a injecao existe para pegar erro de fator no estimador: reprovada, a leitura P2 NAO se sela (recusa dita, P1 intacta)
419678          p2["verdict_measured_not_sealed"] = p2["verdict"]; p2["verdict"] = "P2_INJECTION_FAILED"
419679      verdict = ("TGL_CLOCKS_V1__%s__%s__%s__PARTITION_%s__CLOCK_5SIGMA_DEFICIT_GE_%s_ORDERS__TH229_TODAY_BOUND_%s__BEST_MATTER_%s_%s"
419680                 "__TAU_STAR_LE_%s_TP_CLOCK_95CL__%s_TP_%s__GATE_UNTOUCHED" % (
419681                     v1, p2.get("verdict"), p3["verdict"], part_tag, _o(best5["deficit_orders_5sigma_detect"] if best5 else None),
419682                     _o(th_best["deficit_orders_bound"] if th_best else None), _o(best_any["deficit_orders_bound"] if best_any else None),
419683                     ((best_any["bound_kind"] + ("_MOSSBAUER_ABSTRACT_ONLY" if best_any["id"] == "zn67_potzel1976" else "")) if best_any else "NA"),
419684                     _e(tau_clk / tau), _e(tau_any_row["tau_star_max_s"] / tau if tau_any_row else None),
419685                     (tau_any_row["bound_kind"] if tau_any_row else "NA")))
419686      toks = set(verdict.split("_"))
419687      # CHECKS: so' os que dependem de entrada externa (o dado do cache) e podem falhar numa rodada com o hash conferido (regra v303).
419688      checks = [
419689          ("P2 com dado integro: o npz confere o PINO sha256 e o manifesto (%s)" % p2.get("verdict"), has_data),
419690          ("injecao P2: o ruido branco injetado volta a +-%.0f%% (%s)" % (100.0 * float(rec["exec_params"]["P2"]["injection_tol"]),
419691                                                                           ("%.3f" % inj) if isinstance(inj, float) else "sem dado"), inj_ok),
419692      ]
419693      all_v = all(v for _, v in checks)
419694      # GUARDAS: funcoes de entradas travadas (hash, literatura, constantes seladas, tokens fixos). Nao contam como teste; se uma falhar,
419695      # o rito nao se sela (algo foi editado fora do registro).
419696      guards = [
419697          ("[GUARDA] o registro executado confere o hash (%s) e o sha256 da literatura embutida" % ph, bool(ph == _V369_CLOCK_PROTOCOL_HASH and rec.get("literature_sha256") == sha_obj(L))),
419698          ("[GUARDA] ha' ao menos um relogio com cota de 95% e toda plataforma consistente da' cota finita", bool(clk95) and all(math.isfinite(r["Gamma_ub_per_s"]) for r in ok_rows)),
419699          ("[GUARDA] nenhuma palavra proibida no veredito composto", not ({"CONFIRMED", "PROVED"} & toks)),
419700      ]
419701      if not all(v for _, v in guards):
419702          verdict = "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__GUARD_FAILED__%s__%s" % (v1, p2.get("verdict"))
419703          all_v = False   # nao selado => nao verificado (o selo o lista; fail-closed)
419704      _v200 = core.get("dephasing_reach") or prove_dephasing_reach_deficit(ONE)   # v200: a funcao e' pura
419705      v200 = _v200.get("Gamma_pred_Th229_per_s")
419706      g_th = next(r["Gamma_pred_per_s"] for r in p1 if r["species"].startswith("229Th"))
419707      declared = {"literatura_com_fonte_data_verificacao": all(p.get("source") and p.get("date") and p.get("verification") for p in L["platforms"]),
419708                  "v200_vs_frequencia_medida_rel": (abs(v200 / g_th - 1.0) if isinstance(v200, float) else None),
419709                  "v200_deficit_Th_orders": _v200.get("deficit_orders_Th229"),
419710                  "nota": "integridade DECLARADA: constantes contra constantes; fora da contagem (regra v303: um check que nao pode falhar nao testa)"}
419711      return {"protocol_hash": ph, "beta_runtime": beta, "tau_star_s": tau, "gamma_s": gam, "nu_Sr_Hz_from_ratio": nu_sr, "nu_Th_Hz": nu_th,
419712              "numpy_version": np.__version__, "partition_declared": part, "partition_tag": part_tag, "z_bonferroni": z_bonf, "n_platforms_bar_verified": n_ver,
419713              "P1": {"platforms": p1, "verdict": v1,
419714                     "best_5sigma_detect": (best5["id"] if best5 else None), "clock_5sigma_deficit_orders": (best5["deficit_orders_5sigma_detect"] if best5 else None),
419715                     # v370 [ERRATA AO LADO]: a string do veredito arredonda este campo com _o (uma casa decimal) e o grava como
419716                     # CLOCK_5SIGMA_DEFICIT_GE_<x>P<y>_ORDERS; o numero vigente e' o campo abaixo, LIDO (nunca literal):
419717                     "clock_5sigma_deficit_orders_read": (best5["deficit_orders_5sigma_detect"] if best5 else None),   # [W6_final: W1 escrevia P1[...], nome inexistente aqui]
419718                     "errata_v370": ("a string do veredito arredonda %r para CLOCK_5SIGMA_DEFICIT_GE_%s_ORDERS (_o, uma casa decimal); o numero vigente e' o campo clock_5sigma_deficit_orders, nunca a string [W6_final_v2: formatado em runtime, sem literal]"
419719                                     % ((best5["deficit_orders_5sigma_detect"] if best5 else None), _o((best5["deficit_orders_5sigma_detect"] if best5 else None)))),
419720                     "best_clock_95": (best_clk["id"] if best_clk else None), "best_clock_95_deficit_orders": (best_clk["deficit_orders_bound"] if best_clk else None),
419721                     "best_clock_95_T_s": (best_clk["T_s"] if best_clk else None), "best_clock_95_date": (best_clk["date"] if best_clk else None),
419722                     "th229_today_bound_orders": (th_best["deficit_orders_bound"] if th_best else None),
419723                     "best_matter": (best_any["id"] if best_any else None), "best_matter_bound_orders": (best_any["deficit_orders_bound"] if best_any else None),
419724                     "best_matter_bound_kind": (best_any["bound_kind"] if best_any else None),
419725                     "tau_star_bound_clock_95_s": tau_clk, "tau_star_bound_clock_95_in_tP": tau_clk / tau,
419726                     "tau_star_bound_best_s": (tau_any_row["tau_star_max_s"] if tau_any_row else None),
419727                     "tau_star_bound_best_in_tP": ((tau_any_row["tau_star_max_s"] / tau) if tau_any_row else None),
419728                     "tau_star_bound_best_platform": (tau_any_row["id"] if tau_any_row else None), "tau_star_bound_best_kind": (tau_any_row["bound_kind"] if tau_any_row else None),
419729                     "sanity_mc": sanity},
419730              "P2": dict(p2, n_rows=len(p2_rows), not_excluded=[r["series"] for r in p2_rows if not r["excluded"]],
419731                         tau_star_bound_if_reading_in_tP=((tau_p2 / tau) if tau_p2 else None)),
419732              "P3": p3, "root_law": rl, "tau_star_alternatives": alt, "lpi_conditional": {"entries": lpi, "sigmas_range_if_order_beta": lpi_range},
419733              "five_sigma_requirement": req, "declared_integrity": declared,
419734              "verdict_short": "P1=%s;P2=%s;P3=%s" % (v1[3:], str(p2.get("verdict"))[3:], p3["verdict"][3:]),
419735              "checks": checks, "guards": guards, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
419736              "runtime_s": round(time.time() - t0, 3), "verdict": verdict}
419737  
419738  
419739  _V369_NOMES = {   # v369: nome de cada plataforma por id (o texto nomeia o que o NUMERO leu; id desconhecido sai como id)
419740      "sr87_kim2025": (("estrôncio em rede, Kim et al.", "estrôncio de Kim et al."), ("lattice strontium, Kim et al.", "Kim et al.'s strontium")),
419741      "sr87_ma2025": (("estrôncio em rede com eco de spin, Ma et al.", "estrôncio de Ma et al."), ("lattice strontium with spin echo, Ma et al.", "Ma et al.'s strontium")),
419742      "al27_clements2020": (("íon de alumínio, Clements et al.", "alumínio de Clements et al."), ("aluminium ion, Clements et al.", "Clements et al.'s aluminium")),
419743      "th229_morawetz2026": (("tório-229 em CaF$_2$, Morawetz et al., preprint", "tório de Morawetz et al."), ("thorium-229 in CaF$_2$, Morawetz et al., preprint", "Morawetz et al.'s thorium")),
419744      "th229_ooi2026": (("tório-229 em CaF$_2$, Ooi et al.", "tório de Ooi et al."), ("thorium-229 in CaF$_2$, Ooi et al.", "Ooi et al.'s thorium")),
419745      "zn67_potzel1976": (("Mössbauer do zinco-67, 93 keV, Potzel et al., lida só no resumo, com a barra de erro não verificada", "Mössbauer do zinco-67"),
419746                          ("zinc-67 Mössbauer, 93 keV, Potzel et al., read from the abstract only, with the error bar unverified", "zinc-67 Mössbauer")),
419747  }
419748  
419749  
419750  def _v369_nome(P1, pid, lang, curto=False):
419751      """v369 -- o nome da plataforma pelo id LIDO (com o ano da fonte); id desconhecido sai escapado."""
419752      rows = {r.get("id"): r for r in (P1.get("platforms") or [])}
419753      nm = _V369_NOMES.get(pid)
419754      if not nm:
419755          return str(pid or ("n/d" if lang == "pt" else "n/a")).replace("_", r"\_")
419756      t = nm[0 if lang == "pt" else 1][1 if curto else 0]
419757      ano = str((rows.get(pid) or {}).get("date") or "")[:4]
419758      return t if (curto or not ano) else "%s, %s" % (t, ano)
419759  
419760  
419761  def _v369_tipo(kind, lang):
419762      return ({"95CL": "cota de 95 por cento", "NOMINAL": "cota nominal"} if lang == "pt" else
419763              {"95CL": "95 per cent bound", "NOMINAL": "nominal bound"}).get(kind, str(kind))
419764  
419765  
419766  def _v369_ao_lado(core, lang, onde):
419767      """v369 -- as frases AO LADO do artigo, nos pontos que prometiam sem o numero (regra 11: a frase falsa nao fica viva onde e' lida).
419768      Cada palavra de veredito e cada NOME de plataforma e' LIDO do nucleo desta rodada (forma = conteudo): sem o modulo, sem o dado do LIGO
419769      ou com a injecao reprovada, a frase diz isso."""
419770      ck = core.get("clock_test_result_v369") or {}
419771      p1 = (ck.get("P1") or {}).get("verdict"); p2 = (ck.get("P2") or {}).get("verdict")
419772      rl = ck.get("root_law") or {}; P1 = ck.get("P1") or {}
419773      selado = bool(ck) and not str(ck.get("verdict", "")).startswith("TGL_CLOCKS_V1_NOT_SEALED")
419774      pt = (lang == "pt")
419775      w1 = ({"P1_NOT_FALSIFIED_UNDERPOWERED": "muito além do alcance de hoje", "P1_POWERED": "ao alcance, em poder, de um teste a cinco desvios (afirmação de poder, não de resultado)",
419776             "P1_FALSIFIED_IN_READING": "falsificada"} if pt else
419777            {"P1_NOT_FALSIFIED_UNDERPOWERED": "far beyond today's reach", "P1_POWERED": "within the power of a five-sigma test (a statement of power, not of result)",
419778             "P1_FALSIFIED_IN_READING": "falsified"}).get(p1, "sem veredito nesta rodada" if pt else "without a verdict in this run")
419779      w2 = ({"P2_EXCLUDED_IN_READING": "excluída pelo LIGO", "P2_NOT_EXCLUDED": "não excluída nesta rodada",
419780             "P2_AWAITING_DATA": "aguardando o dado (o strain do LIGO não está no cache desta rodada)", "P2_INPUT_INTEGRITY_FAILED": "recusada por integridade do cache",
419781             "P2_INJECTION_FAILED": "não selada nesta rodada (a injeção de controle reprovou)"} if pt else
419782            {"P2_EXCLUDED_IN_READING": "excluded by LIGO", "P2_NOT_EXCLUDED": "not excluded in this run",
419783             "P2_AWAITING_DATA": "awaiting the data (the LIGO strain is not in this run's cache)", "P2_INPUT_INTEGRITY_FAILED": "refused on cache integrity",
419784             "P2_INJECTION_FAILED": "not sealed in this run (the control injection failed)"}).get(p2, "sem veredito nesta rodada" if pt else "without a verdict in this run")
419785      ver = (" --- ver o teste dos relógios" if pt else " --- see the clock test")
419786      if not selado:
419787          return (r"\emph{(Ao lado, v369: o teste dos relógios não se selou nesta rodada%s.)}" % ver) if pt else (r"\emph{(Beside, v369: the clock test did not seal in this run%s.)}" % ver)
419788      if onde == "forte":
419789          return ((r"\emph{(Ao lado, v369: na leitura por partícula, %s; na leitura por modo de luz de cada braço, %s; a partição é [OPEN]%s.)}" % (w1, w2, ver)) if pt else
419790                  (r"\emph{(Beside, v369: in the per-particle reading, %s; in the per-arm light-mode reading, %s; the partition is [OPEN]%s.)}" % (w1, w2, ver)))
419791      if onde == "raiz":
419792          exc = bool(rl.get("kbar_zero_excluded") and rl.get("kbar_rest_mass_excluded"))
419793          return ((r"\emph{(Ao lado, v369: nas unidades do próprio módulo e lida com os níveis de um átomo --- zero no fundamental ou na energia de repouso ---, esta lei %s pela coerência do estrôncio de Kim et al. (2025); ela só reproduz a banda canônica com o nível médio em um quarto da energia de Planck [INPUT], e não é pré-registrável como está.)}"
419794                   % ("já está excluída" if exc else "não fica excluída nesta rodada")) if pt else
419795                  (r"\emph{(Beside, v369: in the module's own units and read with the levels of an atom --- zero at the ground state or at the rest energy ---, this law is %s by Kim et al.'s strontium coherence (2025); it only reproduces the canonical band with the mean level at one quarter of the Planck energy [INPUT], and it is not pre-registrable as it stands.)}"
419796                   % ("already excluded" if exc else "not excluded in this run")))
419797      if onde == "magnitude":
419798          tc = P1.get("tau_star_bound_clock_95_in_tP"); tb = P1.get("tau_star_bound_best_in_tP")
419799          bc = P1.get("best_clock_95"); bt = P1.get("tau_star_bound_best_platform")
419800          fx = lambda x: ((r"%s\times10^{%d}" % ((("%.1f" % (x / 10.0 ** math.floor(math.log10(x)))).replace(".", "{,}") if pt else ("%.1f" % (x / 10.0 ** math.floor(math.log10(x))))),
419801                                                 int(math.floor(math.log10(x))))) if isinstance(x, float) and x > 0 else ("n/d" if pt else "n/a"))
419802          nao_th = not any(str(x or "").startswith("th229") for x in (bc, bt))
419803          return ((r"\emph{Ao lado (v369): o limite de $\tau_\star$ hoje vem, entre os relógios com barra de erro verificada, do %s ($\le %s$ tempos de Planck, cota de 95 por cento) e, entre todas as plataformas, do %s ($\le %s$, %s)%s: o que decide é a largura dividida por $\omega^2$. A inclinação $\neq 2$ não tem estimador hoje (todas as plataformas dão só cotas superiores) e não está no CLOCK\_TEST\_V1. Na leitura por partícula a lei está %s; na leitura por modo de luz de cada braço, %s. Ver o teste dos relógios.}"
419804                   % (_v369_nome(P1, bc, "pt", True), fx(tc), _v369_nome(P1, bt, "pt", True), fx(tb), _v369_tipo(P1.get("tau_star_bound_best_kind"), "pt"),
419805                      (" --- não do tório" if nao_th else ""), w1, w2)) if pt else
419806                  (r"\emph{Beside (v369): the limit on $\tau_\star$ today comes, among clocks with a verified error bar, from %s ($\le %s$ Planck times, 95 per cent bound) and, among all platforms, from %s ($\le %s$, %s)%s: what decides is the width divided by $\omega^2$. The slope $\neq 2$ has no estimator today (every platform gives only upper bounds) and is not in CLOCK\_TEST\_V1. In the per-particle reading the law is %s; in the per-arm light-mode reading, %s. See the clock test.}"
419807                   % (_v369_nome(P1, bc, "en", True), fx(tc), _v369_nome(P1, bt, "en", True), fx(tb), _v369_tipo(P1.get("tau_star_bound_best_kind"), "en"),
419808                      (" --- not from thorium" if nao_th else ""), w1, w2)))
419809      return ""
419810  
419811  
419812  # ---- v415: the article's form. The abstract tells the whole arc of the program, with every number read from this run's core; the
419813  # article has its own section on P = nP; the dedication and the closing are always the last thing in the article; the summary and
419814  # the PDF outline reach the end; the plain text never carries the summary commands. Every text passes the inherited phrase guard.
419815  def _v415_guardar(superficie_, linhas_):
419816      """v415 -- the inherited phrase guard over TeX lines; a violation (or no unit examined) is a visible failure, never a warning."""
419817      t_ = _v412_travessia(superficie_, list(linhas_), "tex")
419818      if not t_["ok"]:
419819          raise ValueError("the inherited phrase guard refuses %s: %r" % (superficie_, t_["violacoes"][:3]))
419820      return list(linhas_)
419821  
419822  
419823  def _v415_num(x_, d_, pt_):
419824      s_ = "%.*f" % (d_, x_)
419825      return s_.replace(".", "{,}") if pt_ else s_
419826  
419827  
419828  def _v415_leitura_do_gate(core_, pt_):
419829      """v415 -- the run's reading of the single gate, in one sentence, from the core (never from a literal)."""
419830      pf_ = core_.get("final_proof_v415") if isinstance(core_.get("final_proof_v415"), dict) else {}
419831      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
419832      comp_ = pf_.get("computation") if isinstance(pf_.get("computation"), dict) else {}
419833      if pf_.get("all_verified") is True and isinstance(gate_, str):
419834          if pt_:
419835              return (r"Nesta rodada, a bandeira do caminho da computação é %s, e o gate lê \path{%s} \textsf{[REAL]}."
419836                      % ("verdadeira" if comp_.get("flag") is True else "falsa", gate_))
419837          return (r"In this run, the flag of the path of computation is %s, and the gate reads \path{%s} \textsf{[REAL]}."
419838                  % ("true" if comp_.get("flag") is True else "false", gate_))
419839      if pt_:
419840          return (r"Nesta rodada, o degrau da prova final não selou; o gate lê \path{%s} \textsf{[REAL]}." % (gate_ or "n/d"))
419841      return (r"In this run, the degree of the final proof did not seal; the gate reads \path{%s} \textsf{[REAL]}." % (gate_ or "n/a"))
419842  
419843  
419844  def _v415_pnp_tex(core_, lang_):
419845      """v415 -- the article's own section on P = nP, from the public page, with the run's reading of the gate."""
419846      pt_ = lang_ == "pt"
419847      return _v415_guardar("artigo:pnp:" + lang_, list(_V415_PNP[lang_]) + [_v415_leitura_do_gate(core_, pt_)])
419848  
419849  
419850  def _v415_pnp_md(core_):
419851      """v415 -- the P = nP block of the canonical .md (Portuguese, like the rest of that file), with the run's reading of the gate."""
419852      md_ = []
419853      for ln_ in _V415_PNP_MD.split("\n"):
419854          md_.append(("#" + ln_) if ln_.startswith("#") else ln_)
419855      viva_ = _v415_leitura_do_gate(core_, True).replace(r"\path{", "`").replace(r"} \textsf{[REAL]}", "` [REAL]")
419856      md_ += ["", "> " + viva_, ""]
419857      t_ = _v412_travessia("md:pnp", "\n".join(md_), "dados")
419858      if not t_["ok"]:
419859          raise ValueError("the inherited phrase guard refuses the P = nP block of the canonical .md: %r" % (t_["violacoes"][:3],))
419860      return md_
419861  
419862  
419863  def _v415_resumo_tex(core_, verdict_, lang_):
419864      """v415 -- the abstract: the arc of the program from the posted One to the gate, short, with every number read from this run's
419865      core; a register that did not seal is said as such. Returns the lines from begin{abstract} to the keywords."""
419866      import math as m_
419867      pt_ = lang_ == "pt"
419868      b_ = core_.get("beta")
419869      bok_ = isinstance(b_, (int, float)) and not isinstance(b_, bool) and m_.isfinite(b_)
419870      lad_ = core_.get("external_ladder") if isinstance(core_.get("external_ladder"), dict) else {}
419871      nth_ = lad_.get("n_theorems_clean") if lad_.get("all_verified") is True else None
419872      h_ = core_.get("h0dn_bg1_v411") if isinstance(core_.get("h0dn_bg1_v411"), dict) else {}
419873      pr_ = (h_.get("values") or {}).get("primario") or {}
419874      cef_ = h_.get("linha_ao_lado_cefeidas_livres") or {}
419875      fin_ = lambda x_: isinstance(x_, (int, float)) and not isinstance(x_, bool) and m_.isfinite(x_)
419876      hok_ = h_.get("all_verified") is True and fin_(pr_.get("z_null")) and fin_(pr_.get("z_tgl")) and fin_(cef_.get("z_null"))
419877      nu_ = core_.get("neutrino_m2") if isinstance(core_.get("neutrino_m2"), dict) else (core_.get("neutrino_mass") or {})
419878      nuv_ = str(nu_.get("verdict") or "n/d")
419879      beta_ = (r"$\bTGL=%s$" % (_sci(b_, 8).replace(".", "{,}") if pt_ else _sci(b_, 8))) if bok_ else (r"$\bTGL$" + (" não lido" if pt_ else " not read"))
419880      nth_ = ("{:,}".format(nth_).replace(",", "." if pt_ else ",")) if isinstance(nth_, int) else nth_
419881      m2_ = (_v415_num(b_ * m_.sin(m_.pi / 4) * 1000.0, 4, pt_) if bok_ else "n/d")
419882      g_ = _v415_leitura_do_gate(core_, pt_)
419883      if pt_:
419884          par_ = [
419885              r"\textbf{O que a TGL é.} A Teoria da Gravitação Luminodinâmica (TGL) parte de uma única entrada posta, o Um, $\omega(I)=1$ "
419886              r"\textsf{[POSTO]}, inscrito pelo observador no terminal, e de uma constante medida, a de estrutura fina $\alpha$. A fronteira "
419887              r"auto-conjugada ($x=1-x$) dá a Meia-Nat ($S_\partial=\tfrac12$ nat); dela vêm o volume mínimo $\sqrt e$, o acoplamento "
419888              r"$\bTGL=\alpha\sqrt e$ (nesta rodada, " + beta_ + r", recalculado e nunca escrito como literal), o ângulo de Miguel "
419889              r"$\theta_M=\arcsin\sqrt{\bTGL}$ e a matriz-S da fronteira, com $|\mathcal R|^2=\bTGL$ \textsf{[DERIVED]}. A Relatividade Geral é "
419890              r"o limite clássico da teoria, e o $\Lambda$CDM, o limite de fronteira silenciosa.",
419891              r"\textbf{O método.} Este artigo é emitido pelo próprio programa terminal, o \texttt{um.py}: um arquivo único que materializa e "
419892              r"verifica o seu kernel Lean 4, roda os ritos com dados públicos e falsificadores pré-registrados, calcula na GPU o sistema "
419893              r"quântico aberto da teoria (cálculo do sistema, não medição da natureza) e imprime este texto a partir do resultado da rodada "
419894              r"(forma $=$ conteúdo). " + ((r"Nesta rodada, a escada do kernel fecha com %s teoremas, todos com axiomas só no trio padrão "
419895                                          r"\textsf{[REAL]}." % nth_) if nth_ is not None else
419896                                         r"Nesta rodada, a escada do kernel não fechou; o registro da escada diz onde \textsf{[REAL]}."),
419897              r"\textbf{A forma madura.} Um Um posto, uma $\alpha$ medida e as leituras que entram como definição; dadas essas entradas, a "
419898              r"forma é teorema do kernel: a massa $m_2=\bTGL\sin45^\circ\,u=" + m2_ + r"$ meV no Um posto ($u=1$ eV), a tônica e o "
419899              r"diminuto, o ponto zero do psíon, o observador terminal e a identidade, «[eu sou] $=$ [o que sou]» se e só se a projeção é o "
419900              r"Um. O valor absoluto da energia da tônica não é derivado: localiza-se no Um posto \textsf{[OPEN]}.",
419901              r"\textbf{A gravidade quântica.} A gravidade quântica da TGL está provada como fecho lógico, validade e não creditação, por três "
419902              r"apoios que contam juntos: o kernel, os ritos e o sistema da teoria na GPU. O que o kernel prova é a implicação: Clausius em "
419903              r"toda tela leva às equações de Einstein com $\Lambda$ único, condicionada à hipótese nomeada H3 do equilíbrio local de "
419904              r"horizonte (Jacobson, 1995) \textsf{[KNOWN]}; e a cláusula Ágape prova que acima da escala não há posto positivo. Para a rede de Maxwell livre no espaço de "
419905              r"Minkowski plano, a órbita da cunha direita pelo grupo de Poincaré é covariante, o vácuo é KMS para o fluxo de cada cunha da família, e o "
````
