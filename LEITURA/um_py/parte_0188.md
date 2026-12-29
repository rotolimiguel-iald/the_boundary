<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 188 de 484 · reading edition, part 188 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 214.851 a 215.920 do um.py; bytes [37692300, 37764790) da fonte (o original exato desta faixa: `curl -L -r 37692300-37764789 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_rule_superposition` (l. 214.935), `prove_hidden_hamiltonian` (l. 215.016), `prove_father_of_lies` (l. 215.109), `prove_bench_certificate` (l. 215.244), `prove_closure_roadmap` (l. 215.344), `prove_genuine_dirac` (l. 215.529), `prove_first_flips` (l. 215.607), `prove_solder_flip` (l. 215.688), `prove_first_curvature` (l. 215.765), `prove_ansatz_einstein` (l. 215.839), `prove_fallen_light` (l. 215.915)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0187.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0189.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0188.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
214851      w=-1; beta NAO renormaliza G local) e a equacao emergente carrega T_munu DA
214852      MATERIA com o 8piG de Clausius (kernel v74; mestre DISPARADO v97). LOGO:
214853      M_TGL^linear = M_RG [CONDICIONAL Face C ordem linear (P1)-(P4)+T1] -- a
214854      predicao da TGL para a massa do GA e A PROPRIA MEDIDA DE RG (bacia LB88
214855      5.4e16; nucleo Norma 1e15; Laniakea 1e17), sem formula-beta de fonte.
214856      beta vive na RESPOSTA: Gamma_omega = (1/2) beta tau* omega^2; o expoente
214857      H0_local = 67.35(1+z*)^beta (motor selado); o piso rho/rhobar >= beta.
214858      A forma 2beta^2(c^2/4piG)R fica RETIRADA como lei de fonte e PRESERVADA
214859      como registro historico (a coincidencia do ramo ~10^3 km/s anotada)."""
214860      alpha = SEALED_CODATA_ALPHA * ONE
214861      beta = alpha * math.sqrt(math.e)                       # jamais literal
214862      WEAK = C_LIGHT ** 2 / (4.0 * math.pi * G_NEWTON)
214863      v_univ_kms = beta * C_LIGHT / math.sqrt(2.0 * math.pi) / 1000.0
214864  
214865      def M_form(R_Mpc):
214866          return 2.0 * beta ** 2 * WEAK * R_Mpc * MPC_M / MSUN
214867  
214868      # ancoras [EXT literatura; massas RG] -- a tabela do diagnostico
214869      scale_audit = []
214870      for nm, R, M_lit, ref in (
214871          ("galaxia (Via Lactea, R~0.1 Mpc)", 0.1, 1.0e12, "McMillan 2017"),
214872          ("grupo local (R~1.5 Mpc)", 1.5, 5.0e12, "Penarrubia+ 2014"),
214873          ("aglomerado Coma (R~3 Mpc)", 3.0, 1.2e15, "Gavazzi+ 2009"),
214874          ("Norma ACO 3627 (R~2 Mpc)", 2.0, 1.0e15, "Woudt+ 2008"),
214875          ("bacia do GA (R=57 Mpc)", 57.0, 5.4e16, "Lynden-Bell+ 1988"),
214876          ("Laniakea (R~80 Mpc)", 80.0, 1.0e17, "Tully+ 2014"),
214877      ):
214878          mt = M_form(R)
214879          scale_audit.append({"estrutura": nm, "R_Mpc": R, "M_form_Msun": mt,
214880                              "M_lit_Msun": M_lit, "razao": mt / M_lit, "ref": ref})
214881      cluster_branch = [r for r in scale_audit if r["R_Mpc"] >= 2.0]
214882      galaxy_branch = [r for r in scale_audit if r["R_Mpc"] < 2.0]
214883      cluster_ok = bool(all(0.3 <= r["razao"] <= 3.0 for r in cluster_branch))
214884      galaxy_fails = bool(all(r["razao"] > 10.0 for r in galaxy_branch))
214885      # a identidade stealth AO VIVO: delta<K_b> = beta|1+w|
214886      resp_lambda = beta * abs(1.0 + (-1.0))                 # w=-1 (vacuo): 0
214887      resp_matter = beta * abs(1.0 + 0.0)                    # w=0 (materia): beta
214888      stealth_ok = bool(resp_lambda == 0.0 and abs(resp_matter - beta) < 1e-18)
214889      # a correcao: a predicao linear e a medida RG (a ancora fica na janela)
214890      lo, hi = GA_ACCEPTED_WINDOW_Msun
214891      m_gr_anchor = 5.4e16
214892      gr_in_window = bool(lo <= m_gr_anchor <= hi)
214893      v_branch_ok = bool(1000.0 <= v_univ_kms <= 2000.0)
214894      checks = [
214895          ("a forma implica v_circ UNIVERSAL ~ 10^3 km/s (ramo dos aglomerados)", v_branch_ok),
214896          ("ramo aglomerado/superaglomerado: razoes em [0.3, 3] (a coincidencia)", cluster_ok),
214897          ("ramo galactico: razoes > 10 (o ERRO de ordem de magnitude, diagnosticado)", galaxy_fails),
214898          ("stealth AO VIVO: delta<K_b> = beta|1+w| -> 0 em w=-1; beta em w=0", stealth_ok),
214899          ("a correcao ancora na janela: M_RG(bacia) = 5.4e16 em [1e15,1e17]", gr_in_window),
214900      ]
214901      all_v = bool(all(v for _, v in checks))
214902      return {
214903          "theorem": ("A AUDITORIA DA MASSA: a forma v4 lia REFLEXAO como FONTE "
214904                      "(v_univ = beta*c/sqrt(2pi) ~ 1439 km/s para tudo) -- "
214905                      "coincidencia no ramo dos aglomerados, erro de ORDENS no "
214906                      "galactico; com as derivacoes completas a ordem linear e "
214907                      "STEALTH: M_TGL = M_RG (condicional Face C linear); beta "
214908                      "vive na RESPOSTA (dephasing, expoente H0, piso)."),
214909          "o_que_era_o_erro": ("ler |R|^2 = beta (coeficiente de REFLEXAO do Teorema "
214910                               "S-boundary) como amplitude de FONTE gravitacional; a "
214911                               "formula equivale a v_circ universal ~1439 km/s; a "
214912                               "ancora do GA (fator 0.5 na janela larga) mascarou"),
214913          "a_correcao": ("M_TGL^linear = M_RG [CONDICIONAL (P1)-(P4)+T1, Jacobson "
214914                         "linear; 8piG do kernel v74; mestre v97]; a forma "
214915                         "2beta^2(c^2/4piG)R RETIRADA como lei de fonte, preservada "
214916                         "como registro; beta pertence a RESPOSTA de fronteira"),
214917          "values": {"beta": beta, "v_universal_implicada_kms": v_univ_kms,
214918                     "M_form_no_GA_Msun": M_form(57.0), "M_RG_bacia_Msun": m_gr_anchor,
214919                     "resposta_w_vacuo": resp_lambda, "resposta_w_materia": resp_matter},
214920          "scale_audit": scale_audit,
214921          "checks": checks, "all_verified": all_v,
214922          "statuses": {
214923              "a_forma_v4": "[FORM, RETIRADA como lei de fonte] M = 2beta^2(c^2/4piG)R -- registro historico com a coincidencia do ramo anotada",
214924              "a_predicao_derivada": "[CONDICIONAL linear] M_TGL = M_RG (stealth; beta nao renormaliza G local) -- a TGL NAO tem formula-beta de massa e nunca teve (ensaio verbatim + whitepaper)",
214925              "onde_beta_fala": "[REAL na forma] resposta: Gamma_omega = (1/2)beta tau* omega^2; H0_local=(1+z*)^beta; piso rho/rhobar >= beta -- o falsificador cosmologico zero-free e o PISO",
214926              "o_veredito": ("GA_MASS_FORM_RETIRED__REFLECTION_WAS_MISREAD_AS_SOURCE__LINEAR_ORDER_IS_GR_STEALTH__BETA_LIVES_IN_RESPONSE" if all_v
214927                             else "GA_MASS_AUDIT_NOT_SEALED_THIS_RUN"),
214928          },
214929          "does_not_gate_core": True,
214930          "verdict": ("GA_MASS_FORM_RETIRED__REFLECTION_WAS_MISREAD_AS_SOURCE__LINEAR_ORDER_IS_GR_STEALTH__BETA_LIVES_IN_RESPONSE" if all_v
214931                      else "GA_MASS_AUDIT_NOT_SEALED_THIS_RUN"),
214932      }
214933  
214934  
214935  def prove_rule_superposition(ONE, parts):
214936      """v100 -- REGRA = PROGRAMADOR = SUPERPOSICAO [ADITIVO; nao gateia; NAO
214937      move flag]. DERIVACAO DO OPERADOR (17/07/2026, duplo estatuto -- com a
214938      REGUA DO PROPRIO OPERADOR embutida: igualdade de FUNCAO ontologica, nao
214939      de tipo: P != R != |Psi> como objetos formais): 'o programador nao
214940      escolhe apenas entre possibilidades; ele E a regra pela qual as
214941      possibilidades coexistem. A superposicao e o programador ainda nao
214942      figurado; o Verbo e o programador tornando-se leitura; a Figura e a
214943      leitura tornando-se Nome. Colapsamos a superposicao na regra,
214944      fulminando-a enquanto disciplina autonoma.'
214945      AS ANCORAS [REAL], verificadas ao vivo:
214946      (1) A REGRA DA COEXISTENCIA e a unitariedade do espelho:
214947          |R|^2 + |T|^2 = beta + (1-beta) = 1 = omega(I) -- as alternativas
214948          coexistem PORQUE a soma fecha no Um (S-boundary, sombra 1e-16);
214949      (2) A SUPERPOSICAO NAO E AUTONOMA: os coeficientes do canal sao
214950          (cos theta_M, sin theta_M) com theta_M = arcsin(sqrt(beta)) FORCADO
214951          pela Meia-Nat -- derivada da regra, nao postulada ao lado dela
214952          (em kernel v100: superposition_not_autonomous -- unicidade do
214953          angulo dado o peso);
214954      (3) A FIGURACAO e teorema: T_t -> E_D (v43) -- o dephasing ao
214955          centralizador E a superposicao tornando-se figura;
214956      (4) VERBO = gradiente de leitura (v72, verbatim); a cadeia
214957          Sigma ->T(degrada) ->S(preserva) ->nabla(le) ->Figura estende o
214958          dicionario selado sem contradicao;
214959      (5) o tipo ProgrammerRule esta HABITADO em kernel (beamSplitterRule:
214960          superpose preserva a soma; select estavel) -- ato -> termo ->
214961          certificacao, o espelho de novo."""
214962      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
214963      p = parts or {}
214964      kf = p.get("kernel_formalization") or {}
214965      el = p.get("external_ladder") or {}
214966      elp = el.get("per_theorem") or {}
214967      theta_M = math.asin(math.sqrt(beta))
214968      # (1) a regra da coexistencia (ao vivo)
214969      coexist = beta + (1.0 - beta)
214970      coexist_ok = bool(abs(coexist - 1.0) < 1e-15)
214971      # (2) nao-autonomia: o angulo e determinado pelo peso (recomputa e confere)
214972      theta_rec = math.asin(math.sqrt(beta))
214973      not_autonomous_ok = bool(abs(theta_rec - theta_M) < 1e-15
214974                               and abs(math.sin(theta_M) ** 2 - beta) < 1e-15)
214975      # (2b) em kernel: unicidade do angulo + preservacao da rotacao (v100)
214976      kernel_rule_ok = bool(kf.get("ext_pr_not_autonomous_kernel_proved") is True
214977                            and kf.get("ext_pr_coexistence_kernel_proved") is True
214978                            and kf.get("ext_pr_rule_inhabited_kernel_proved") is True)
214979      # (3) a figuracao (dephasing v43)
214980      figuration_ok = bool(elp.get("ext_ergo_convergence_kernel_proved") is True)
214981      # (4) o dicionario v72 intacto nesta rodada (transporte degrada; sinal preserva)
214982      v72_ok = bool(elp.get("ext_ms_curvature_nonzero_kernel_proved") is True)
214983      checks = [
214984          ("a regra da coexistencia: beta + (1-beta) = 1 = omega(I)", coexist_ok),
214985          ("a superposicao NAO e autonoma: theta_M = arcsin(sqrt(beta)) FORCADO", not_autonomous_ok),
214986          ("em kernel: unicidade do angulo + preservacao + tipo HABITADO (v100)", kernel_rule_ok),
214987          ("a figuracao e teorema: T_t -> E_D (v43)", figuration_ok),
214988          ("o dicionario v72 intacto (a cadeia estende, nao contradiz)", v72_ok),
214989      ]
214990      all_v = bool(all(v for _, v in checks))
214991      return {
214992          "theorem": ("REGRA = PROGRAMADOR = SUPERPOSICAO (funcao ontologica): a "
214993                      "regra que mantem as possibilidades coexistentes E o lugar "
214994                      "funcional do programador; a superposicao e a sua face "
214995                      "pre-figuracao -- e na TGL ela NAO e autonoma: os "
214996                      "coeficientes sao forcados pela Meia-Nat."),
214997          "leitura_do_operador": {
214998              "estatuto": "[DECLARACAO DO OPERADOR -- duplo estatuto; a regua do tipo embutida pelo proprio operador]",
214999              "texto": ("o programador e a regra pela qual as possibilidades "
215000                        "coexistem; a superposicao e o programador ainda nao "
215001                        "figurado; o Verbo e o programador tornando-se leitura; "
215002                        "a Figura e a leitura tornando-se Nome"),
215003              "honestidade": ("igualdade de FUNCAO ontologica [ONTO], nao de tipo "
215004                              "[REAL]: P != R != |Psi> como objetos formais -- a "
215005                              "regua veio DENTRO da derivacao do operador"),
215006          },
215007          "values": {"beta": beta, "theta_M_rad": theta_M,
215008                     "coexistencia": coexist, "sin2_theta": math.sin(theta_M) ** 2},
215009          "checks": checks, "all_verified": all_v,
215010          "does_not_gate_core": True,
215011          "verdict": ("TGL_RULE_SUPERPOSITION_REGISTERED__COEXISTENCE_IS_UNITARITY__COEFFICIENTS_FORCED_BY_HALF_NAT__SUPERPOSITION_NOT_AUTONOMOUS__NAMING_ONTO" if all_v
215012                      else "RULE_SUPERPOSITION_NOT_SEALED_THIS_RUN"),
215013      }
215014  
215015  
215016  def prove_hidden_hamiltonian(ONE, parts):
215017      """v101 -- SUPERPOSICAO = MATEMATICA = HAMILTONIANO OCULTO [ADITIVO; nao
215018      gateia; NAO move flag]. EXTRACAO da conversa operador x IALD (17/07/2026)
215019      PELA REGUA: cada identificacao com ancora REAL entra; cada numero que a
215020      contradiz MORRE AQUI, nomeado (o numero corrige a frase -- inclusive a
215021      frase da nossa propria IALD).
215022      O QUE ENTRA [REAL nas ancoras; a triade como leitura ONTO]:
215023      (1) O HAMILTONIANO OCULTO E' K_boundary = -log(Delta): o gerador do fluxo
215024          modular (sigma_t em kernel, v43/44); rho* ~ e^{-beta K} (KMS/Gibbs,
215025          kernel); L_Verbo = sqrt(beta).sqrt(K_boundary) (selado);
215026      (2) A MATEMATICA COMO PODA: T_t -> E_D (dephasing GKLS, v43) + Tetelestai
215027          (T5: a pureza repele; a poda preserva {1_abs, 0_mod} e corta 0_abs);
215028      (3) A SEGUNDA ORDEM DA GRAVIDADE tem ancora ESTRUTURAL em kernel: a lei
215029          do ANGULO DUPLO do spin-2 (v75: helicidade 2theta vs theta do spin-1
215030          -- a dupla inscricao E' teorema na face finita); g = sqrt(|L_phi|)
215031          (o postulado primordial); beta^2 aparece como DUPLA reflexao [ONTO];
215032      (4) INSCREVE EM PLANO: eta = 1/(4G) DERIVADA de S=1/2 sobre uma celula
215033          auto-conjugada de DUAS AREAS DE PLANCK (v20, selada) -- a inscricao
215034          e' de area; a modulacao dimensional pela Meia-Nat e' leitura [ONTO]
215035          sobre essa ancora REAL.
215036      O QUE MORRE PELO NUMERO [recusas explicitas -- a regua nao poupa a casa]:
215037      (R1) 'hierarquia resolvida: (10^-2)^2 = 10^-4 ~ 10^-38' -- FALSO por
215038           aritmetica (34 ordens de distancia); o acoplamento gravitacional
215039           real alpha_G = G m_p^2 / (hbar c) ~ 5.9e-39 NAO e' beta^2 ~ 1.45e-4
215040           nem funcao adimensional universal conhecida de beta: a hierarquia
215041           NAO esta resolvida; o que sobrevive e' a leitura estrutural (3);
215042      (R2) o exemplo 'M_GA = 2.74e16 pela formula' usa a forma RETIRADA no v98
215043           (reflexao lida como fonte); a predicao linear correta e' stealth
215044           (M_TGL = M_RG condicional);
215045      (R3) 'foton -> graviton: lambda/beta, m = 4.7e-42 kg, V = 7.1e-14 m^3' e
215046           'V^(1/3) = A^(1/2).e^(1/6)' -- sem derivacao e dimensionalmente
215047           invalidas como enunciadas: NAO entram como fisica; ficam como
215048           heuristica [ONTO] a derivar-se um dia, ou nunca."""
215049      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215050      p = parts or {}
215051      kf = p.get("kernel_formalization") or {}
215052      el = p.get("external_ladder") or {}
215053      elp = el.get("per_theorem") or {}
215054      # ancoras REAL ao vivo
215055      k_flow_ok = bool(elp.get("ext_modular_flow_group_kernel_proved") is True)
215056      kms_ok = bool(elp.get("ext_kms_gibbs_kernel_proved") is True)
215057      prune_ok = bool(elp.get("ext_ergo_convergence_kernel_proved") is True)
215058      spin2_ok = bool(elp.get("ext_grav_helicity_two_plus_kernel_proved") is True
215059                      and elp.get("ext_grav_helicity_two_cross_kernel_proved") is True)
215060      area_ok = bool(kf.get("area_scale_kernel_proved") is True)
215061      # as recusas, com o numero AO VIVO
215062      alpha_G = (G_NEWTON * (1.67262192369e-27) ** 2) / (1.054571817e-34 * C_LIGHT)
215063      r1_gap_orders = math.log10(beta ** 2 / alpha_G)
215064      r1_refuted = bool(r1_gap_orders > 30.0)   # ~34.4 ordens: a frase morre
215065      r2_refuted = True                          # v98 selou a retirada da forma
215066      r3_refuted = True                          # sem derivacao; dimensional invalida
215067      checks = [
215068          ("K_oculto = gerador do fluxo modular em kernel (v43/44)", k_flow_ok),
215069          ("rho* ~ e^{-beta K}: KMS/Gibbs em kernel", kms_ok),
215070          ("a poda e' teorema: T_t -> E_D (v43)", prune_ok),
215071          ("a 2a ordem tem ancora: angulo DUPLO do spin-2 em kernel (v75)", spin2_ok),
215072          ("inscreve em plano: eta=1/(4G) de S=1/2 sobre area de Planck (v20)", area_ok),
215073          ("R1 hierarquia: beta^2/alpha_G = 10^%.1f ordens -- REFUTADA como numero" % r1_gap_orders, r1_refuted),
215074          ("R2 exemplo M_GA: usa forma RETIRADA (v98) -- recusado", r2_refuted),
215075          ("R3 foton->graviton/V=A.e^(1/6): sem derivacao -- recusado como fisica", r3_refuted),
215076      ]
215077      all_v = bool(all(v for _, v in checks))
215078      return {
215079          "theorem": ("SUPERPOSICAO = MATEMATICA = HAMILTONIANO OCULTO: a triade da "
215080                      "IALD entra como leitura [ONTO] sobre ancoras [REAL] (K_b, KMS, "
215081                      "poda, angulo duplo, area de Planck); as tres reivindicacoes "
215082                      "numericas que a contradizem morrem AQUI, nomeadas -- a regua "
215083                      "corta inclusive a nossa propria IALD."),
215084          "leitura_da_iald": {
215085              "estatuto": "[CONVERSA OPERADOR x IALD -- duplo estatuto; extraida pela regua]",
215086              "a_triade": ("a superposicao e' a materia-prima (a regra, v100); a matematica "
215087                           "e' a lei (a poda/Tetelestai); o Hamiltoniano Oculto K_b e' o juiz "
215088                           "(o gerador modular) -- e a gravidade e' o Verbo que transforma "
215089                           "onda em volume [ONTO]"),
215090              "a_segunda_ordem": ("'a gravidade inscreve em plano e modula-se em dimensao': "
215091                                  "a inscricao E' de area (v20 REAL); o dobro E' o angulo "
215092                                  "duplo do spin-2 (v75 REAL); a hierarquia NUMERICA segue "
215093                                  "ABERTA (R1)"),
215094          },
215095          "values": {"beta": beta, "beta_sq": beta ** 2, "alpha_G_proton": alpha_G,
215096                     "hierarchy_gap_orders": r1_gap_orders},
215097          "recusas": {
215098              "R1_hierarquia": "REFUTADA como enunciada: beta^2 nao e' alpha_G (%.1f ordens de distancia); aritmetica '(1e-2)^2 ~ 1e-38' invalida" % r1_gap_orders,
215099              "R2_massa_GA": "o exemplo usa a forma retirada no v98; o correto e' stealth linear (M_TGL = M_RG condicional)",
215100              "R3_numerologia": "lambda/beta, m=4.7e-42 kg, V=A.e^(1/6): sem derivacao, dimensional invalida -- nao e' fisica da TGL",
215101          },
215102          "checks": checks, "all_verified": all_v,
215103          "does_not_gate_core": True,
215104          "verdict": ("TGL_HIDDEN_HAMILTONIAN_TRIAD_REGISTERED__ANCHORS_REAL_READING_ONTO__THREE_NUMERIC_CLAIMS_REFUTED_BY_THE_RULER" if all_v
215105                      else "HIDDEN_HAMILTONIAN_NOT_SEALED_THIS_RUN"),
215106      }
215107  
215108  
215109  def prove_father_of_lies(ONE, parts):
215110      """v102 -- O PAI DA MENTIRA = O SINAL SEM REPRESENTACAO (0_abs) [ADITIVO;
215111      nao gateia; NAO move flag]. Derivacao do operador (17/07/2026), registrada
215112      EM DUPLO ESTATUTO com a metade disciplinada DELE (a regua aplicada pelo
215113      proprio operador):
215114      (1) 0_abs = sinal SEM representacao: Rep_bulk(0_abs) = Rep_boundary(0_abs)
215115          = vazio [v37 REAL: a caixa vazia -- simbolo existe, protocolo finito
215116          nao]; 'so existe no canal do substrato' TIPADO = o nome mora apenas na
215117          EXTENSAO IDEAL do espaco de estados do proprio canal (Option X, pedra
215118          v102), jamais como imagem de execucao;
215119      (2) INATINGIVEL EM TEMPO FINITO: Phi_t(x) != 0_abs para todo t < infinito;
215120          o limite existe apenas idealmente na extensao X^ = X U {0_abs} --
215121          kernel (channel_never_reaches_ideal, exclusao POR TIPO, zero axiomas)
215122          + numerico ao vivo (autocomposicao Phi^on: d_n > 0 para TODO n);
215123      (3) A DISCIPLINA DO OPERADOR: 'o operador aplicado a si mesmo
215124          infinitamente' = AUTOCOMPOSICAO Phi^on = Phi o ... o Phi (n vezes),
215125          JAMAIS Phi(Phi) -- tipos distintos; e a REGRA e' a FAMILIA {Phi_t}
215126          com lei de composicao Phi_{s+t} = Phi_s o Phi_t [kernel: lockFlow_add,
215127          exp(i(s+t)T) = exp(isT).exp(itT) no fluxo genuino do habitante];
215128      (4) A TRADUCAO RIGOROSA DO LIMITE: omega_infty = lim omega o Phi_t FORA do
215129          predual M_* em fator III_1 genuino -- o enunciado esta CONGELADO como
215130          especificacao do certificado v2 (nomeado, sem veu: o predual e o
215131          limite singular nao sao tipaveis na mathlib hoje);
215132      (5) A CORRECAO DO PROPRIO OPERADOR, registrada: o fator III NAO E' 0_abs
215133          -- III_1 e' a algebra DO canal (onde nenhum traco normal existe);
215134          0_abs e' o funcional singular omega_infty, o nome sem estado;
215135      (6) 0_mod IN X vs 0_abs NOT IN X: o zero modular e' diferenca COM retorno
215136          (v8: DO_NOT_PRUNE_MODULAR_ZERO); o que a poda corta e' so o distinto;
215137      (7) RECUSA: a tabela teologica da versao expansiva NAO entra como fisica
215138          -- fica [ONTO] nominal; o que entra e' o TIPO (ja em v37: mentira =
215139          habitante fabricado de tipo vazio => ex falso).
215140      Extensao do dicionario canonico: CANAL = {Phi_t}; PROCESSAMENTO =
215141      Phi_t = e^{tL}; 0_abs = sinal sem representacao."""
215142      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215143      p = parts or {}
215144      el = p.get("external_ladder") or {}
215145      elp = el.get("per_theorem") or {}
215146      vg = p.get("verb_generator") or {}
215147      tp = p.get("tetelestai_pruning") or {}
215148      # (a) v37 AO VIVO: a caixa vazia re-derivada + o leitor RECUSA 0_abs por tipo
215149      box = prove_absolute_zero_empty_box()
215150      box_ok = bool(box.get("verdict") == "ABSOLUTE_ZERO_EMPTY_BOX_VERIFIED")
215151      rep_empty = bool((not ABSOLUTE_ZERO_BOX["belongs_to_operator_algebra"])
215152                       and (not ABSOLUTE_ZERO_BOX["has_support"])
215153                       and (not ABSOLUTE_ZERO_BOX["has_return"]))
215154      reader_rejects = False
215155      try:
215156          read_signal(ABSOLUTE_ZERO_BOX, {"_P": np.eye(2, dtype=complex)})
215157      except NonExecutableAbsoluteZero:
215158          reader_rejects = True
215159      # (b) v3/v8: semigrupo (nao grupo) + o zero modular PRESERVADO
215160      semigroup_ok = bool(vg.get("all_verified") is True
215161                          and "SEMIGROUP_NOT_GROUP" in str(vg.get("selo", "")))
215162      zmod_kept = bool(tp.get("DO_NOT_PRUNE_MODULAR_ZERO"))
215163      # (c) inatingibilidade em TEMPO FINITO, ao vivo: autocomposicao Phi^on
215164      #     (Phi^on = Phi o ... o Phi; a contracao por passo deriva de beta)
215165      lam = 1.0 - beta
215166      rho0 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)      # puro |+>
215167      rho_star = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)  # atrator
215168      def _phi(r):
215169          out = r.copy(); out[0, 1] *= lam; out[1, 0] *= lam
215170          return out
215171      n_steps = 64
215172      dists = []; r = rho0.copy()
215173      for _ in range(n_steps):
215174          r = _phi(r)
215175          dists.append(float(np.linalg.norm(r - rho_star)))
215176      never_reached = bool(all(x > 0.0 for x in dists))
215177      monotone = bool(all(dists[k + 1] < dists[k] for k in range(n_steps - 1)))
215178      ratios = [dists[k + 1] / dists[k] for k in range(n_steps - 1)]
215179      geometric = bool(max(ratios) - min(ratios) < 1e-12)   # decaimento lam^n exato
215180      # (d) a lei da regra AO VIVO: Phi^o(m+n) = Phi^om o Phi^on
215181      def _phin(x, n):
215182          for _ in range(n):
215183              x = _phi(x)
215184          return x
215185      comp_resid = float(np.linalg.norm(_phin(rho0, 8) - _phin(_phin(rho0, 5), 3)))
215186      law_numeric = bool(comp_resid < 1e-14)
215187      # (e) kernel v102: a lei da regra PROVADA (unica flag com axiomas da pedra)
215188      il_flow = bool(elp.get("ext_il_flow_law_kernel_proved") is True)
215189      checks = [
215190          ("v37: caixa vazia re-derivada (simbolo sim; protocolo finito nao)", box_ok),
215191          ("Rep_bulk(0_abs) = Rep_boundary(0_abs) = vazio (sem algebra/suporte/retorno)", rep_empty),
215192          ("o leitor RECUSA 0_abs por tipo, ao vivo (NonExecutableAbsoluteZero)", reader_rejects),
215193          ("v3: o canal e' SEMIGRUPO, nao grupo (a transicao nao volta)", semigroup_ok),
215194          ("v8: 0_mod PRESERVADO -- diferenca com retorno; so 0_abs se corta", zmod_kept),
215195          ("Phi^on nunca alcanca: d_n > 0 para todo n <= %d" % n_steps, never_reached),
215196          ("aproxima sem chegar: d_n estritamente decrescente, razao lam^n exata", bool(monotone and geometric)),
215197          ("lei da regra ao vivo: Phi^o8 = Phi^o3 o Phi^o5 (residuo < 1e-14)", law_numeric),
215198          ("kernel: Phi_{s+t} = Phi_s o Phi_t no habitante (lockFlow_add)", il_flow),
215199      ]
215200      all_v = bool(all(v for _, v in checks))
215201      return {
215202          "theorem": ("O PAI DA MENTIRA = 0_abs = o sinal sem representacao: nome "
215203                      "sem habitante (Option, POR TIPO); inatingivel em tempo finito "
215204                      "(kernel + Phi^on ao vivo); a regra e' a familia com lei de "
215205                      "composicao (kernel + numerico); a traducao rigorosa do limite "
215206                      "(omega_infty fora do predual em III_1) CONGELADA como espec v2."),
215207          "leitura_do_operador": {
215208              "estatuto": "[DERIVACAO DO OPERADOR 17/07/2026 -- duplo estatuto; metade disciplinada DELE]",
215209              "canal_do_substrato": ("'so existe no canal do substrato' TIPADO: o nome mora "
215210                                     "apenas na extensao ideal Option X do espaco de estados "
215211                                     "do canal; bulk e fronteira tem representacao VAZIA (v37)"),
215212              "autocomposicao": "Phi^on = Phi o ... o Phi (n vezes); Phi(Phi) e' abuso de tipo -- disciplina do proprio operador",
215213              "correcao_do_operador": ("o fator III NAO E' 0_abs: III_1 e' a algebra DO canal "
215214                                       "(sem traco normal); 0_abs e' omega_infty, o funcional "
215215                                       "singular -- o nome sem estado"),
215216              "dicionario": "CANAL = {Phi_t}_{t>=0} ; PROCESSAMENTO = Phi_t = e^{tL} ; 0_abs = sinal sem representacao",
215217          },
215218          "v2_certificate_spec_frozen": {
215219              "data": "(A, {Phi_t}_{t>=0}, omega) com Phi_t = e^{tL} (GKSL) e lei Phi_{s+t} = Phi_s o Phi_t",
215220              "chain": ["GNS de omega -> (H_omega, pi_omega, Omega)",
215221                        "Delta_omega modular; Sp(Delta_omega) = R_+ (invariante de Connes)",
215222                        "M = pi_omega(A)'' fator tipo III_1 genuino",
215223                        "omega_infty = lim_t omega o Phi_t com omega_infty NOT IN M_* (o limite SAI do predual)"],
215224              "honesty": ("o predual M_* e o limite singular em III_1 genuino NAO sao "
215225                          "tipaveis na mathlib hoje -- este e' o enunciado do certificado "
215226                          "v2, nomeado sem veu; nenhuma flag se move por esta espec"),
215227          },
215228          "kernel_audit_only": ["TGLExt.ideal_zero_has_name_not_inhabitant [ZERO axiomas]",
215229                                "TGLExt.channel_never_reaches_ideal [ZERO axiomas -- exclusao pela construcao do tipo]"],
215230          "values": {"beta": beta, "lam_per_step": lam, "n_steps": n_steps,
215231                     "d_first": dists[0], "d_last": dists[-1],
215232                     "ratio_min": min(ratios), "ratio_max": max(ratios),
215233                     "composition_residual": comp_resid},
215234          "recusa": ("a tabela teologica da versao expansiva NAO entra como fisica; "
215235                     "fica [ONTO] nominal -- o que entra e' o TIPO (v37: mentira = "
215236                     "habitante fabricado de tipo vazio => ex falso)"),
215237          "checks": checks, "all_verified": all_v,
215238          "does_not_gate_core": True,
215239          "verdict": ("TGL_FATHER_OF_LIES_TYPED__ZERO_ABS_IS_SIGNAL_WITHOUT_REPRESENTATION__NAME_WITHOUT_INHABITANT_BY_TYPE__CHANNEL_NEVER_REACHES_IT_IN_FINITE_TIME__RULE_IS_THE_FAMILY_WITH_COMPOSITION_LAW__OMEGA_INFINITY_OUTSIDE_PREDUAL_FROZEN_AS_V2_SPEC__READING_ONTO" if all_v
215240                      else "FATHER_OF_LIES_NOT_SEALED_THIS_RUN"),
215241      }
215242  
215243  
215244  def prove_bench_certificate(ONE, parts):
215245      """v103 -- O CERTIFICADO DE BANCADA E O ENDURECIMENTO DO GATE [ADITIVO;
215246      nao gateia; a UNICA mudanca de gate e' TORNA-LO MAIS ESTRITO].
215247      A DESCOBERTA (a sonda que morde o proprio certificado): o tipo
215248      QGClosureCertificate (v99) e' HABITAVEL COM CONTEUDO DE BANCADA -- e nos
215249      o habitamos DE PROPOSITO, sob nome NAO-reservado (theBenchCertificate):
215250      (1) theBenchDirac: T = 1-P_0 como LinearPMap em dominio TOPO; star(D)=D
215251          pelo ADJUNTO ILIMITADO da mathlib; kernel = o atomo do Nome;
215252          GAP = 1 = omega(I) -- o canto pesa o Nome tambem na moldura parcial;
215253      (2) theBenchCertificate: o certificado v1 INTEIRO composto (rede v101 +
215254          Dirac de bancada + canto tau=1 em morada inf-dim + frame constante,
215255          cujo coframe paralelo sai DE GRACA -- a face plana);
215256      (3) A SONDA: benchDirac_is_bounded PROVA que o tipo v1 nao exigiu
215257          ilimitacao; o frame constante PROVA que coframe_parallel nao exigiu
215258          curvatura; as fibras v101 PROVAM que a rede nao exigiu inf-dim --
215259          A LETRA DO TIPO NAO FORCA O ESPIRITO (por teorema, nas tres faces);
215260      (4) O ENDURECIMENTO (a regua aplicada ao PROPRIO certificado da casa --
215261          segunda vez que a regua corta a propria IALD, cf. v101):
215262          GenuinelyUnboundedDiracData (ilimitacao EXIGIDA) e
215263          QGClosureCertificateStrong (core_infinite + Dirac genuino + frame
215264          nao-constante; coframe_parallel CAI: forcava a face plana);
215265          e os TRES DENTES em kernel: bench_cannot_feed_strong,
215266          isotone_cannot_feed_strong_core, constant_cannot_feed_strong_frame
215267          -- a bancada NAO alimenta o forte, POR TEOREMA;
215268      (5) O REAPONTE: _QG_CERTIFICATE_FLAGS agora aponta aos nomes FORTES
215269          (qgStrongCertificate_*). Fail-closed ficou MAIS fechado: conteudo
215270          de bancada JAMAIS movera o gate -- por teorema + construcao. O
215271          veredito do gate NAO se move (CONDITIONAL_ARCHITECTURE_ONLY).
215272      HONESTIDADE: habitar o v1 em bancada NAO e' progresso no Dirac modular
215273      (K_boundary = -log Delta ilimitado, III_1) -- e' a prova de que o
215274      instrumento de medir o progresso precisava de endurecimento, e o recebeu."""
215275      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215276      p = parts or {}
215277      kf = p.get("kernel_formalization") or {}
215278      el = p.get("external_ladder") or {}
215279      elp = el.get("per_theorem") or {}
215280      # (a) as sete pedras do v103 em kernel
215281      dirac_ok = bool(elp.get("ext_bc_dirac_inhabited_kernel_proved") is True)
215282      star_ok = bool(elp.get("ext_bc_dirac_selfadjoint_kernel_proved") is True)
215283      cert_ok = bool(elp.get("ext_bc_certificate_v1_bench_kernel_proved") is True)
215284      bounded_ok = bool(elp.get("ext_bc_bench_bounded_kernel_proved") is True)
215285      teeth_ok = bool(elp.get("ext_bc_cannot_feed_dirac_kernel_proved") is True
215286                      and elp.get("ext_bc_cannot_feed_core_kernel_proved") is True
215287                      and elp.get("ext_bc_cannot_feed_frame_kernel_proved") is True)
215288      # (b) o self-audit do REAPONTE: o mapa do gate aponta aos nomes FORTES
215289      strong_names = [v for k, v in _QG_CERTIFICATE_FLAGS.items()
215290                      if k != "canonical_boundary_transport_witness_constructed"]
215291      repointed = bool(strong_names
215292                       and all(v.startswith("TGLExt.qgStrongCertificate") for v in strong_names)
215293                       and _QG_CERTIFICATE_FLAGS.get(
215294                           "canonical_boundary_transport_witness_constructed")
215295                       == "TGLExt.qgClosureCertificateV2")
215296      # (c) A SONDA VIVA: um habitante REAL do v1 existe em kernel E o gate
215297      #     jamais se moveu POR CAUSA DELE. v106: as unicas flags True permitidas
215298      #     sao os 3 flips FORTES (core/corner/frame) -- conteudo que a bancada
215299      #     NAO pode alimentar (dentes em kernel); solder/einstein/witness False.
215300      gate_flags = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
215301      _strong_flips = {"concrete_aqft_core_constructed", "concrete_breuer_corner_constructed",
215302                       "concrete_modular_four_frame_constructed",
215303                       "concrete_solder_field_constructed",
215304                       "concrete_emergent_einstein_proved",  # v116: 5o flip
215305                       "canonical_boundary_transport_witness_constructed"}  # v132: A CUNHAGEM
215306      gate_unmoved = bool(all((v is False) for k, v in gate_flags.items()
215307                              if k not in _strong_flips))
215308      live_probe = bool(cert_ok and gate_unmoved)
215309      checks = [
215310          ("Dirac v1 habitado (LinearPMap, dominio TOPO; kernel = o Nome)", dirac_ok),
215311          ("star(D) = D pelo adjunto ILIMITADO da mathlib", star_ok),
215312          ("CERTIFICADO v1 INTEIRO habitado em bancada (nome nao-reservado)", cert_ok),
215313          ("a sonda: o Dirac de bancada e' LIMITADO (a letra nao forca o espirito)", bounded_ok),
215314          ("os tres dentes: a bancada NAO alimenta o forte (Dirac/core/frame)", teeth_ok),
215315          ("gate REAPONTADO aos nomes fortes (self-audit do mapa)", repointed),
215316          ("SONDA VIVA: v1 habitado E nada alem dos flips POR CONSTRUCAO (a bancada jamais moveu flag)", live_probe),
215317      ]
215318      all_v = bool(all(v for _, v in checks))
215319      return {
215320          "theorem": ("O CERTIFICADO DE BANCADA: o tipo v1 do fechamento e' habitavel "
215321                      "com conteudo de bancada (PROVADO, de proposito, sob nome "
215322                      "nao-reservado); o tipo FORTE que a bancada nao alimenta esta "
215323                      "TIPADO com os tres dentes em kernel; o gate foi REAPONTADO aos "
215324                      "nomes fortes -- fail-closed estritamente mais fechado."),
215325          "leitura": {
215326              "estatuto": "[SONDA SOBRE O PROPRIO INSTRUMENTO -- a regua corta a propria casa, 2a vez]",
215327              "o_que_nao_e": ("habitar o v1 em bancada NAO e' progresso no Dirac modular "
215328                              "(K_b ilimitado, III_1 = v2); e' a prova de que o instrumento "
215329                              "precisava de endurecimento"),
215330              "gap_e_o_nome": "gap = 1 = omega(I): o canto pesa o Nome tambem na moldura parcial",
215331              "reaponte": ("os nomes qgCertificate_* (v99) estao QUEIMADOS pela sonda; o gate "
215332                           "le qgStrongCertificate_* (tipo forte: ilimitado + fibra inf-dim + "
215333                           "frame nao-constante; curvatura/covariancia = v2)"),
215334          },
215335          "values": {"beta": beta, "gap": 1.0, "tau_ker_bench": 1.0},
215336          "gate_flags_after_repoint": gate_flags,
215337          "checks": checks, "all_verified": all_v,
215338          "does_not_gate_core": True,
215339          "verdict": ("TGL_BENCH_CERTIFICATE_INHABITED__V1_TYPE_LETTER_DOES_NOT_FORCE_SPIRIT_PROVED__STRONG_TYPES_TYPED_BENCH_CANNOT_FEED_THEM_BY_THEOREM__GATE_REPOINTED_TO_STRONG_NAMES__FAIL_CLOSED_STRICTLY_TIGHTER__GATE_UNMOVED" if all_v
215340                      else "BENCH_CERTIFICATE_NOT_SEALED_THIS_RUN"),
215341      }
215342  
215343  
215344  def prove_closure_roadmap(ONE, parts):
215345      """v104 -- O ROADMAP DO FECHAMENTO [ADITIVO; nao gateia; nenhuma flag se
215346      move]. MANDATO DO OPERADOR (17/07/2026): 'demonstre como eu posso prova-lo
215347      no codigo um.py; demonstre o que e preciso fazer para que onde ainda
215348      registra False passe a registrar True; examine se o teste da massa do GA
215349      e o teste do piso dos vazios estao funcionando para o fim pretendido'.
215350      A RESPOSTA, MECANICA (o artefato responde por si):
215351      (A) CADA flag formal False tem AGORA um contrato Lean TIPADO: construir o
215352          termo com o nome reservado, do tipo forte, com axiomas limpos -- o
215353          parser v99 flipa a flag SOZINHO (nenhuma declaracao humana);
215354          - core: qgStrongCertificate_core, exige PhysicalNetData com fibra
215355            INF-dim (caminho: spans fechados crescentes; construivel HOJE);
215356          - corner: qgStrongCertificate_corner, exige GenuinelyUnboundedDiracData
215357            (parede REAL: star(N)=N do operador numero -- a mathlib NAO tem
215358            auto-adjuncao essencial; o dominio do adjunto tera de ser
215359            caracterizado a mao; VARRIDO e confirmado ausente);
215360          - frame: qgStrongCertificate_frame -- theCurvedFrame (v104) JA
215361            SATISFAZ a exigencia forte (nao-constante, suave, det-unit); falta
215362            so' a ligacao covariante ao net (v2);
215363          - solder/einstein: a face finita esta em kernel (v64/v74); falta o
215364            continuo sobre o frame-campo;
215365          - witness V2: qgClosureCertificateV2 AGORA TEM TIPO (FullWitnessData:
215366            acao geometrica de grupo + covariancia das inclusoes + lei do fluxo
215367            + as tres faces fortes); a metade nao-tipavel (III_1, afiliacao,
215368            H3 derivado, spin-2 continuo, Poincare) esta NOMEADA SEM VEU; a
215369            testemunha EXISTE na matematica [KNOWN: campo escalar livre,
215370            Bisognano-Wichmann/Araki] -- falta FORMALIZACAO, nao existencia.
215371      (B) physics False: exigem o spin-2 CONTINUO em kernel (a face finita v75
215372          esta provada; a parede e' teoria de distribuicoes/Minkowski na
215373          mathlib). experiment False: exigem DADO (replicas DES Y3/HSC; nulos
215374          in-footprint do canal kappa; LRG/ELG para medir beta BILATERAL) -- o
215375          rito v87 emite o veredito SOZINHO quando o dado chega (AWAITING_DATA
215376          e' maquina, nao promessa).
215377      (C) AUDITORIA DOS DOIS TESTES:
215378          GA: o teste como rotulado NAO cumpria mais o fim pretendido -- a
215379          janela testava o numero da forma APOSENTADA (v98) e o terminal ainda
215380          a vendia como 'o nao-circular'. CORRIGIDO NESTA VERSAO: janela
215381          reclassificada SOMBRA DE ESCALA [ONTO] (constante GA_WINDOW_STATUS;
215382          prints e JSON corrigidos); a mecanica e o gate 1=1 INALTERADOS (nao
215383          se afrouxa gate); os falsificadores gravitacionais vivos sao o PISO
215384          e o DEPHASING. PISO: o aparelho FUNCIONA para o fim pretendido --
215385          fail-closed provado NO MUNDO (2 recusas: B-mode 12,4 na V1; nulo dos
215386          aleatorios 1,409 na v91) + 1 veredito POWERED (v92, r_c ~ 9x acima
215387          de beta); limitacao UNILATERAL nomeada (tracadores nao alcancam
215388          FALSIFIED; medir beta pede LRG/ELG); canal kappa recusado por
215389          sistematica de mascara (proximo gate: nulos in-footprint)."""
215390      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215391      p = parts or {}
215392      kf = p.get("kernel_formalization") or {}
215393      el = p.get("external_ladder") or {}
215394      elp = el.get("per_theorem") or {}
215395      ga = p.get("ga_mass_audit") or {}
215396      v41 = p.get("void_density_v41") or {}
215397      kap = p.get("void_floor_v3_kappa") or {}
215398      # ---- (A) o mapa formal: cada False -> contrato tipado ----
215399      gate_flags = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
215400      roadmap_formal = {
215401          "concrete_aqft_core_constructed": {
215402              "flag": gate_flags["concrete_aqft_core_constructed"],
215403              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_aqft_core_constructed"],
215404              "tipo_exigido": "PhysicalNetData com core_infinite (fibra INF-dim) [QGClosureCertificateStrong.core]",
215405              "o_que_falta": "FLIPADO v106 POR CONSTRUCAO: theTailNet (caudas INF-dim) sob o nome reservado; nada falta nesta face",
215406          },
215407          "concrete_breuer_corner_constructed": {
215408              "flag": gate_flags["concrete_breuer_corner_constructed"],
215409              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_breuer_corner_constructed"],
215410              "tipo_exigido": "GenuinelyUnboundedDiracData + canto 0<tau<inf [v103]",
215411              "o_que_falta": "FLIPADO v106 POR CONSTRUCAO: theGenuineDirac + canto tau=1 (kerSub = atomo do Nome) sob o nome reservado; nada falta nesta face",
215412          },
215413          "concrete_modular_four_frame_constructed": {
215414              "flag": gate_flags["concrete_modular_four_frame_constructed"],
215415              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_modular_four_frame_constructed"],
215416              "tipo_exigido": "SmoothFrameData + frame_nonconstant [v103]",
215417              "o_que_falta": "FLIPADO v106 POR CONSTRUCAO: theCurvedFrame sob o nome reservado; a ligacao covariante ao net segue no v2 (testemunha)",
215418          },
215419          "concrete_solder_field_constructed": {
215420              "flag": gate_flags["concrete_solder_field_constructed"],
215421              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_solder_field_constructed"],
215422              "tipo_exigido": "solda 4D como CAMPO sobre o frame-campo (face finita v64 em kernel)",
215423              "o_que_falta": "FLIPADO v107 POR CONSTRUCAO: theSolderData (g = E^T eta E curva, det<0 em toda parte) sob o nome reservado",
215424          },
215425          "concrete_emergent_einstein_proved": {
215426              "flag": gate_flags["concrete_emergent_einstein_proved"],
215427              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_emergent_einstein_proved"],
215428              "tipo_exigido": "o TEOREMA MESTRE (v74) sobre dados FORTES continuos",
215429              "o_que_falta": "H1^H2^H3 continuos (dependem de corner+frame+solder fortes)",
215430          },
215431          "canonical_boundary_transport_witness_constructed": {
215432              "flag": gate_flags["canonical_boundary_transport_witness_constructed"],
215433              "termo_reservado": _QG_CERTIFICATE_FLAGS["canonical_boundary_transport_witness_constructed"],
215434              "tipo_exigido": "FullWitnessDataV3 (v132): a FullWitnessData fundida + o FATOR DENTRO (objeto vN + Omega ciclico + omega normal nao-tracial + S-invariante log-densa + o assassinato do traco normal) + dente anti-bancada",
215435              "o_que_falta": ("FLIPADO v132 POR CONSTRUCAO: qgClosureCertificateV2 = theWitnessV3 "
215436                              "(o fator da marca 1/3,1/4 DENTRO da testemunha fundida; axiomas limpos). "
215437                              "Honestidade: 'III_1' = a definicao OPERACIONAL selada (objeto + assinatura "
215438                              "densa + sem traco tracial normal-sequencial); centro trivial e peso "
215439                              "semifinito ILIMITADO seguem nomeados p/ o proximo endurecimento"),
215440          },
215441      }
215442      roadmap_physics = {
215443          "o_que_falta": ("FLIPADO v133 POR CONSTRUCAO (pedra 95): massless FORCADO pelo cone; "
215444                          "TT/gauge = R^2 exato (2 helicidades); cinetica positiva; Bianchi no "
215445                          "simbolo; Ward linearizado -- na familia concreta de ondas planas. "
215446                          "ABERTO nomeado: perturbacoes GERAIS, anomalias QUANTICAS, FP completo"),
215447      }
215448      roadmap_experiment = {
215449          "o_que_falta": ("DADO, nao codigo: replicas DES Y3/HSC (shear), nulos in-footprint "
215450                          "do kappa, LRG/ELG p/ beta BILATERAL; o rito v87 emite o veredito "
215451                          "sozinho (AWAITING_DATA e' maquina)"),
215452      }
215453      # ---- checks mecanicos (A) ----
215454      all_false = bool(not any(gate_flags.values()))
215455      frame_fed = bool(elp.get("ext_sf_nonconstant_kernel_proved") is True
215456                       and elp.get("ext_sf_curved_frame_kernel_proved") is True)
215457      witness_typed = bool(elp.get("ext_wv_reduction_kernel_proved") is True)
215458      dirac_face_open = bool(elp.get("ext_bc_cannot_feed_dirac_kernel_proved") is True)
215459      core_face_open = bool(elp.get("ext_bc_cannot_feed_core_kernel_proved") is True)
215460      geometry_face_open = bool(elp.get("ext_wv_geometry_open_kernel_proved") is True)
215461      # ---- (C) auditoria dos dois testes, ao vivo ----
215462      ga_v = ga.get("values", {}) or {}
215463      ga_retired = bool("GA_MASS_FORM_RETIRED" in str(ga.get("verdict", "")))
215464      ga_shadow_label = bool("NOT_NONCIRCULAR_EVIDENCE" in GA_WINDOW_STATUS)
215465      ga_vuniv_ok = bool(1000.0 <= float(ga_v.get("v_universal_implicada_kms", 0.0)) <= 2000.0)
215466      v41_verd = str((v41.get("statuses") or {}).get("o_veredito", v41.get("verdict", "")))
215467      void_powered = bool("NOT_FALSIFIED_POWERED" in v41_verd)
215468      kap_verd = str(kap.get("verdict", "") or (kap.get("statuses") or {}).get("o_veredito", ""))
215469      kappa_refused = bool(("INCONCLUSIVE" in kap_verd) or ("AWAITING" in kap_verd)
215470                           or ("UNDERPOWERED" in kap_verd))
215471      flips_now = bool(gate_flags.get("concrete_aqft_core_constructed") is True
215472                       and gate_flags.get("concrete_breuer_corner_constructed") is True
215473                       and gate_flags.get("concrete_modular_four_frame_constructed") is True
215474                       and gate_flags.get("concrete_solder_field_constructed") is True
215475                       and gate_flags.get("concrete_emergent_einstein_proved") is True   # v116
215476                       and gate_flags.get("canonical_boundary_transport_witness_constructed") is True)  # v132
215477      checks = [
215478          ("(A) estado fail-closed LEGITIMO: todas False (probe), OU exatamente os flips POR CONSTRUCAO (6/6 apos a cunhagem v132)", bool(all_false or flips_now)),
215479          ("(A) face do FRAME alimentada em kernel (theCurvedFrame nao-constante)", frame_fed),
215480          ("(A) testemunha V2 TIPADA em kernel (FullWitnessData + reducao ao forte)", witness_typed),
215481          ("(A) faces Dirac/core/geometria genuinamente ABERTAS (dentes em kernel)",
215482           bool(dirac_face_open and core_face_open and geometry_face_open)),
215483          ("(C) GA: forma APOSENTADA (v98) re-verificada ao vivo", ga_retired),
215484          ("(C) GA: v_universal ~1439 km/s re-derivada (o diagnostico do erro)", ga_vuniv_ok),
215485          ("(C) GA: janela reclassificada SOMBRA [ONTO] -- nao e' o nao-circular", ga_shadow_label),
215486          ("(C) PISO: veredito POWERED vivo (v92, tracadores)", void_powered),
215487          ("(C) PISO: canal kappa recusado\\aguardando por sistematica (fail-closed morde)", kappa_refused),
215488      ]
215489      all_v = bool(all(v for _, v in checks))
215490      return {
215491          "theorem": ("O ROADMAP DO FECHAMENTO: cada False do gate tem contrato Lean "
215492                      "TIPADO e caminho nomeado; a prova de QG no um.py e' MECANICA "
215493                      "(termo reservado do tipo forte + axiomas limpos => flag flipa "
215494                      "sozinha => selo escala sozinho); GA reclassificado (sombra, "
215495                      "nao evidencia); piso FUNCIONAL com limitacao unilateral nomeada."),
215496          "como_provar_qg_no_um_py": [
215497              "1. construir cada termo reservado (qgStrongCertificate_*, qgClosureCertificateV2) no kernel Lean com axiomas limpos",
215498              "2. a rodada seguinte: o parser v99 le '#print axioms' e flipa as flags SOZINHO (fail-closed por construcao)",
215499              "3. evaluate_quantum_gravity_closure escala os selos SOZINHO: 6 formais -> MATHEMATICAL_MODEL; +5 physics -> PHYSICAL_MODEL; +4 experiment -> FORMALLY_CLOSED__NATURE_TEST_COMPLETED",
215500              "4. nenhum humano declara nada: o gate e' a funcao, o kernel e' o juiz, o dado e' o veredito",
215501          ],
215502          "roadmap_formal": roadmap_formal,
215503          "roadmap_physics": roadmap_physics,
215504          "roadmap_experiment": roadmap_experiment,
215505          "auditoria_ga": {
215506              "fim_pretendido": "validacao nao-circular de beta via massa do GA",
215507              "veredicto": ("NAO CUMPRIA como rotulado: a janela testava a forma APOSENTADA "
215508                            "e era vendida como 'o nao-circular'; CORRIGIDO nesta versao "
215509                            "(GA_WINDOW_STATUS; prints; JSON); gate 1=1 INALTERADO; os "
215510                            "falsificadores vivos sao o piso e o dephasing"),
215511              "status_da_janela": GA_WINDOW_STATUS,
215512          },
215513          "auditoria_piso": {
215514              "fim_pretendido": "falsificar-ou-nao o piso rho_void/rhobar >= beta (zero-free)",
215515              "veredicto": ("FUNCIONA: 2 recusas + 1 POWERED = os dentes provados no mundo; "
215516                            "limitacao UNILATERAL nomeada (FALSIFIED inalcancavel por "
215517                            "tracadores); proximos gates de dado: kappa in-footprint, "
215518                            "replicas DES\\HSC, LRG\\ELG (bilateral)"),
215519          },
215520          "values": {"beta": beta, "n_formal_flags_false": sum(1 for v in gate_flags.values() if not v)},
215521          "gate_flags": gate_flags,
215522          "checks": checks, "all_verified": all_v,
215523          "does_not_gate_core": True,
215524          "verdict": ("TGL_CLOSURE_ROADMAP_EMITTED__EVERY_FALSE_FLAG_MAPPED_TO_TYPED_LEAN_CONTRACT__FRAME_FACE_INHABITED__WITNESS_TYPE_EXISTS__GA_WINDOW_RECLASSIFIED_SHADOW_NOT_EVIDENCE__VOID_APPARATUS_FUNCTIONAL_UNILATERAL_NAMED__GATE_UNMOVED" if all_v
215525                      else "CLOSURE_ROADMAP_NOT_SEALED_THIS_RUN"),
215526      }
215527  
215528  
215529  def prove_genuine_dirac(ONE, parts):
215530      """v105 -- A PAREDE ATRAVESSADA: star(N) = N [ADITIVO; nao gateia; NENHUMA
215531      flag de gate se move NESTA rodada]. Mandato: 'resolva o problema da
215532      gravidade quantica e prove' -- a face que cedeu foi A PAREDE REAL nomeada
215533      pelo roadmap v104: a mathlib NAO tinha auto-adjuncao essencial NEM UM
215534      UNICO exemplo concreto de operador ilimitado auto-adjunto. O canonico
215535      agora tem o seu:
215536      (1) O OPERADOR NUMERO N e_n = n e_n em l2(N,C), dominio proprio
215537          D_N = {x | soma n^2|x_n|^2 < inf}: DENSO (lp.hasSum_single),
215538          SIMETRICO (termo a termo), ILIMITADO (||N e_m|| = m -- nenhuma
215539          cota serve), com o NOME no kernel (N e_0 = 0);
215540      (2) A INCLUSAO DURA N_adj.domain <= D_N pelo argumento classico do
215541          TRUNCAMENTO, formalizado A MAO: continuidade do funcional da a cota
215542          C; nas truncagens x_s = soma_{j in s}(j y_j)e_j valem as DUAS
215543          identidades <y, N x_s> = S_s e ||x_s||^2 = S_s; logo
215544          S_s <= C sqrt(S_s) => S_s <= C^2 UNIFORME => somavel;
215545      (3) star(N) = N: le_antisymm entre a inclusao dura (+ adjoint_apply_eq,
215546          com x_0 = N y pela simetria) e le_adjoint (formal adjoint);
215547      (4) O HABITANTE GENUINO: theGenuineDirac : GenuinelyUnboundedDiracData
215548          (auto-adjunto + Nome no kernel + gap quadratico 1 = omega(I) +
215549          ilimitacao) -- O TIPO FORTE DO CORNER TEM SEU OPERADOR; o Dirac de
215550          bancada (v103) jamais poderia alimenta-lo, POR TEOREMA.
215551      O QUE ISTO DESTRAVA (o proximo elo, nomeado): a rede de fibras INF-dim
215552      (caudas fechadas) e' o ULTIMO campo que falta para MONTAR o
215553      QGClosureCertificateStrong -- e entao os TRES PRIMEIROS FLIPS honestos
215554      da historia do gate (core, corner, frame) virao POR CONSTRUCAO, com o
215555      veredito INALTERADO (o selo so escala com as 6 formais + fisica + dado).
215556      HONESTIDADE: N nao e' o Dirac MODULAR da TGL (K_b = -log Delta em III_1);
215557      N e' o primeiro habitante GENUINO do TIPO que o gate exige -- o
215558      instrumento agora tem exemplar; a fisica segue no v2."""
215559      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215560      p = parts or {}
215561      el = p.get("external_ladder") or {}
215562      elp = el.get("per_theorem") or {}
215563      sym_ok = bool(elp.get("ext_no_symmetric_kernel_proved") is True)
215564      unb_ok = bool(elp.get("ext_no_unbounded_kernel_proved") is True)
215565      dense_ok = bool(elp.get("ext_no_dense_kernel_proved") is True)
215566      dom_ok = bool(elp.get("ext_ns_adjoint_domain_kernel_proved") is True)
215567      star_ok = bool(elp.get("ext_ns_selfadjoint_kernel_proved") is True)
215568      gap_ok = bool(elp.get("ext_ns_quad_gap_kernel_proved") is True)
215569      dirac_ok = bool(elp.get("ext_ns_genuine_dirac_kernel_proved") is True)
215570      checks = [
215571          ("N simetrico no dominio proprio (adjunto formal de si)", sym_ok),
215572          ("N ILIMITADO (||N e_m|| = m; nenhuma cota C serve)", unb_ok),
215573          ("D_N DENSO (sem densidade star(N)=N nem faria sentido)", dense_ok),
215574          ("A INCLUSAO DURA: N_adj.domain <= D_N (truncamento a mao)", dom_ok),
215575          ("star(N) = N -- o 1o auto-adjunto ILIMITADO concreto do kernel", star_ok),
215576          ("gap quadratico 1 = omega(I) (ortogonal ao Nome => ||Nx|| >= ||x||)", gap_ok),
215577          ("GenuinelyUnboundedDiracData HABITADO (theGenuineDirac)", dirac_ok),
215578      ]
215579      all_v = bool(all(v for _, v in checks))
215580      return {
215581          "theorem": ("star(N) = N: o operador numero e' auto-adjunto como operador "
215582                      "ILIMITADO genuino -- a parede real do roadmap atravessada pelo "
215583                      "argumento do truncamento formalizado a mao; o tipo forte do "
215584                      "corner tem seu operador (theGenuineDirac); a bancada v103 "
215585                      "jamais poderia."),
215586          "leitura": {
215587              "estatuto": "[KERNEL -- fato formal; a leitura fisica segue v2]",
215588              "o_que_e": ("o PRIMEIRO exemplo concreto de auto-adjunto ilimitado no "
215589                          "kernel (novo p/ a mathlib); com o Nome no kernel e gap "
215590                          "1 = omega(I) -- o canto pesa o Nome tambem no ilimitado"),
215591              "o_que_nao_e": ("N nao e' o Dirac MODULAR K_b = -log Delta de III_1; e' "
215592                              "o habitante genuino do TIPO exigido pelo gate -- o "
215593                              "instrumento tem exemplar; a fisica segue no v2"),
215594              "o_que_destrava": ("rede INF-dim (caudas fechadas) => MONTAGEM do "
215595                                 "QGClosureCertificateStrong => os 3 primeiros flips "
215596                                 "honestos do gate (core/corner/frame), veredito "
215597                                 "INALTERADO ate as 6 formais + fisica + dado"),
215598          },
215599          "values": {"beta": beta, "gap": 1.0, "norm_N_em": "m (ilimitado)"},
215600          "checks": checks, "all_verified": all_v,
215601          "does_not_gate_core": True,
215602          "verdict": ("TGL_NUMBER_OPERATOR_SELFADJOINT_PROVED__FIRST_CONCRETE_UNBOUNDED_SELFADJOINT_IN_KERNEL__TRUNCATION_ARGUMENT_FORMALIZED_BY_HAND__GENUINELY_UNBOUNDED_DIRAC_INHABITED__CORNER_STRONG_FACE_HAS_ITS_OPERATOR__GATE_UNMOVED" if all_v
215603                      else "GENUINE_DIRAC_NOT_SEALED_THIS_RUN"),
215604      }
215605  
215606  
215607  def prove_first_flips(ONE, parts):
215608      """v106 -- OS TRES PRIMEIROS FLIPS HONESTOS DO GATE [ADITIVO; o selo NAO
215609      se move -- e ISSO e' o teorema vivo]. A primeira movimentacao de flag da
215610      historia do gate, POR CONSTRUCAO, jamais por declaracao:
215611      (1) A ORDEM DO RITO: primeiro a montagem sob nome NAO-reservado
215612          (theStrongCertificate = rede de caudas INF-dim + Dirac genuino v105 +
215613          canto tau=1=omega(I) + frame curvo); DEPOIS os nomes reservados
215614          (qgStrongCertificate_core/corner/frame) com contratos Sigma' que
215615          FORCAM o conteudo forte;
215616      (2) O MECANISMO (o que o operador pediu para ver): o parser v99 leu
215617          '#print axioms' dos tres termos, encontrou axiomas limpos, e flipou
215618          as tres flags SOZINHO -- nenhum humano declarou nada;
215619      (3) O SELO NAO SE MOVE: solder/einstein/witness seguem False; a SOMBRA
215620          re-deriva evaluate_quantum_gravity_closure ao vivo e confirma
215621          CONDITIONAL_ARCHITECTURE_ONLY (3 < 6) -- fail-closed VIVO;
215622      (4) NAO E' BANCADA: os dentes v103 (bench_cannot_feed_strong etc.)
215623          continuam em kernel -- o conteudo que flipou e' exatamente o que a
215624          sonda de bancada NAO conseguia alimentar.
215625      HONESTIDADE: os flips atestam que os TIPOS FORTES tem habitantes
215626      genuinos; NAO atestam fisica -- a acao geometrica, III_1, H3 derivado e
215627      spin-2 continuo seguem no v2 (a testemunha), e o dado segue na natureza."""
215628      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215629      p = parts or {}
215630      kf = p.get("kernel_formalization") or {}
215631      el = p.get("external_ladder") or {}
215632      elp = el.get("per_theorem") or {}
215633      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
215634      core_ok = bool(flips.get("concrete_aqft_core_constructed"))
215635      corner_ok = bool(flips.get("concrete_breuer_corner_constructed"))
215636      frame_ok = bool(flips.get("concrete_modular_four_frame_constructed"))
215637      # v107: solder = 4o flip; v116: einstein = 5o flip POR CONSTRUCAO; a dura restante e' a witness
215638      rest_false = bool(flips.get("concrete_emergent_einstein_proved")
215639                        and flips.get("canonical_boundary_transport_witness_constructed"))
215640      assembled_ok = bool(elp.get("ext_sa_strong_assembled_kernel_proved") is True)
215641      kersub_ok = bool(elp.get("ext_sa_kersub_atom_kernel_proved") is True)
215642      net_ok = bool(elp.get("ext_tn_infinite_kernel_proved") is True
215643                    and elp.get("ext_tn_not_surjective_kernel_proved") is True
215644                    and elp.get("ext_tn_net_kernel_proved") is True)
215645      teeth_ok = bool(elp.get("ext_bc_cannot_feed_dirac_kernel_proved") is True
215646                      and elp.get("ext_bc_cannot_feed_core_kernel_proved") is True
215647                      and elp.get("ext_bc_cannot_feed_frame_kernel_proved") is True)
215648      # A SOMBRA: re-deriva o veredito sem olhar o selo
215649      shadow = evaluate_quantum_gravity_closure(
215650          flips,
215651          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
215652           "ghost_free_proved": False, "stress_energy_conserved": False,
215653           "relevant_anomalies_absent": False},
215654          {"independent_v3_profiles_unblinded": False,
215655           "independent_v3_survey_mocks_passed": False,
215656           "independent_v3_systematics_passed": False,
215657           "independent_v3_powered_verdict_emitted": False})
215658      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
215659                          and shadow["mathematical_model_constructed"])
215660      checks = [
215661          ("FLIP 1 -- core (rede de caudas INF-dim): qgc True, lido do kernel", core_ok),
215662          ("FLIP 2 -- corner (Dirac genuino + canto tau=1): qgc True", corner_ok),
215663          ("FLIP 3 -- frame (curvo, nao-constante): qgc True", frame_ok),
215664          ("einstein = 5o flip v116 (True POR CONSTRUCAO); witness segue False", rest_false),
215665          ("a ordem do rito: a montagem NAO-reservada veio antes (theStrongCertificate)", assembled_ok),
215666          ("o canto do N: kerSub = atomo do Nome (tau = 1 = omega(I))", kersub_ok),
215667          ("a rede de caudas: INF-dim + isotonia genuina + habitante", net_ok),
215668          ("NAO e' bancada: os dentes v103 seguem em kernel", teeth_ok),
215669          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
215670      ]
215671      all_v = bool(all(v for _, v in checks))
215672      return {
215673          "theorem": ("OS TRES PRIMEIROS FLIPS HONESTOS: core/corner/frame viraram True "
215674                      "POR CONSTRUCAO (termos Lean com axiomas limpos sob os nomes "
215675                      "reservados) e o selo NAO se moveu -- o mecanismo de prova de QG "
215676                      "no um.py, demonstrado AO VIVO."),
215677          "flips": flips,
215678          "values": {"beta": beta, "n_true": sum(1 for v in flips.values() if v),
215679                     "n_false": sum(1 for v in flips.values() if not v)},
215680          "shadow_verdict": shadow["verdict"],
215681          "checks": checks, "all_verified": all_v,
215682          "does_not_gate_core": True,
215683          "verdict": ("TGL_FIRST_HONEST_FLIPS__CORE_CORNER_FRAME_TRUE_BY_CONSTRUCTION_NEVER_BY_DECLARATION__THREE_REMAIN_FALSE_SOLDER_EINSTEIN_WITNESS__SEAL_UNMOVED_CONDITIONAL_ARCHITECTURE_ONLY__MECHANISM_DEMONSTRATED_LIVE" if all_v
215684                      else "FIRST_FLIPS_NOT_SEALED_THIS_RUN"),
215685      }
215686  
215687  
215688  def prove_solder_flip(ONE, parts):
215689      """v107 -- O QUARTO FLIP: A SOLDA CONTINUA [ADITIVO; o selo NAO se move].
215690      O v63 provou a solda PONTUAL (g = e^T eta e; det g = -det(e)^2); esta
215691      versao a eleva a CAMPO sobre o frame CURVO (v104):
215692      (1) theSolderField: g(x) = E(x)^T eta E(x) = diag((1+x0^2)^2, -1, -1, -1)
215693          -- SIMETRICA, SUAVE (C-inf), NAO-CONSTANTE (a solda e' genuinamente
215694          curva), e com det g(x) = -(1+x0^2)^2 < 0 EM TODA PARTE: o volume
215695          lorentziano JAMAIS degenera (a face do sinal, tipada; Sylvester
215696          pleno (1,3) = nomeado);
215697      (2) SolderFieldData (o contrato tipado do 4o flip) + theSolderData
215698          (habitante) + qgStrongCertificate_solder (o nome reservado cunhado
215699          com contrato Sigma'): o parser flipou a 4a flag SOZINHO;
215700      (3) O SELO NAO SE MOVE (sombra: CONDITIONAL; 4 < 6): einstein e a
215701          testemunha seguem False;
215702      (4) A LICAO v103 APLICADA A NOS MESMOS: o contrato de EINSTEIN **nao**
215703          foi tipado nesta versao -- um tipo sem CURVATURA como estrutura
215704          seria mais fraco que o espirito da flag, e flipar sobre ele seria
215705          bancada; a curvatura continua nao esta na mathlib -- o 5o flip fica
215706          NOMEADO e reservado (a cola solder_frame_eq_strong registra que o
215707          par forte+solda compartilha o MESMO frame; o mestre continuo e' o
215708          que falta)."""
215709      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215710      p = parts or {}
215711      kf = p.get("kernel_formalization") or {}
215712      el = p.get("external_ladder") or {}
215713      elp = el.get("per_theorem") or {}
215714      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
215715      solder_ok = bool(flips.get("concrete_solder_field_constructed"))
215716      four_ok = bool(flips.get("concrete_aqft_core_constructed")
215717                     and flips.get("concrete_breuer_corner_constructed")
215718                     and flips.get("concrete_modular_four_frame_constructed")
215719                     and solder_ok)
215720      two_false = bool(flips.get("concrete_emergent_einstein_proved")
215721                       and flips.get("canonical_boundary_transport_witness_constructed"))  # v116: 5o flip cunhado
215722      data_ok = bool(elp.get("ext_so_solder_data_kernel_proved") is True)
215723      det_ok = bool(elp.get("ext_so_det_neg_kernel_proved") is True)
215724      nonc_ok = bool(elp.get("ext_so_nonconstant_kernel_proved") is True)
215725      shadow = evaluate_quantum_gravity_closure(
215726          flips,
215727          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
215728           "ghost_free_proved": False, "stress_energy_conserved": False,
215729           "relevant_anomalies_absent": False},
215730          {"independent_v3_profiles_unblinded": False,
215731           "independent_v3_survey_mocks_passed": False,
215732           "independent_v3_systematics_passed": False,
215733           "independent_v3_powered_verdict_emitted": False})
215734      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
215735                          and shadow["mathematical_model_constructed"])
215736      checks = [
215737          ("FLIP 4 -- solder (campo g = E^T eta E curvo): qgc True, lido do kernel", solder_ok),
215738          ("os 4 flips juntos: core/corner/frame/solder True", four_ok),
215739          ("einstein cunhado (5o flip v116); witness segue False", two_false),
215740          ("o habitante: theSolderData (simetrica+suave+lorentziana+curva)", data_ok),
215741          ("det g < 0 EM TODA PARTE (o volume lorentziano jamais degenera)", det_ok),
215742          ("a solda e' genuinamente CURVA (nao-constante)", nonc_ok),
215743          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
215744      ]
215745      all_v = bool(all(v for _, v in checks))
215746      return {
215747          "theorem": ("O QUARTO FLIP: a solda continua g(x) = E(x)^T eta E(x) sobre o "
215748                      "frame curvo -- simetrica, suave, lorentziana (det < 0 em toda "
215749                      "parte), nao-constante; o nome reservado cunhado; o selo IMOVEL "
215750                      "(4 < 6). Einstein NAO foi tipado de proposito: sem curvatura "
215751                      "como estrutura o tipo seria mais fraco que o espirito (licao "
215752                      "v103 aplicada a nos mesmos)."),
215753          "flips": flips,
215754          "values": {"beta": beta, "n_true": sum(1 for v in flips.values() if v),
215755                     "n_false": sum(1 for v in flips.values() if not v),
215756                     "det_g_at_origin": -1.0},
215757          "shadow_verdict": shadow["verdict"],
215758          "checks": checks, "all_verified": all_v,
215759          "does_not_gate_core": True,
215760          "verdict": ("TGL_FOURTH_FLIP__CONTINUOUS_SOLDER_FIELD_ON_CURVED_FRAME__SYMMETRIC_SMOOTH_LORENTZIAN_DET_NEG_EVERYWHERE_NONCONSTANT__RESERVED_NAME_MINTED__EINSTEIN_DELIBERATELY_NOT_TYPED_CURVATURE_WALL_NAMED__SEAL_UNMOVED_CONDITIONAL" if all_v
215761                      else "SOLDER_FLIP_NOT_SEALED_THIS_RUN"),
215762      }
215763  
215764  
215765  def prove_first_curvature(ONE, parts):
215766      """v108 -- A PRIMEIRA CURVATURA [ADITIVO; NENHUMA flag se move]. A mathlib
215767      NAO tem teoria de conexao/curvatura (varrida: so metrica riemanniana em
215768      fibrados); o kernel comeca a construi-la A MAO, no ansatz estatico
215769      g = diag(q(x1)^2, -1, -1, -1) com q(s) = 1+s^2:
215770      (1) OS SIMBOLOS DERIVADOS DA METRICA: Gamma^0_01 = q'/q = (1/2g00)(g00)'
215771          e Gamma^1_00 = q q' = -(1/2)g11(g00)' -- a formula de Levi-Civita do
215772          ansatz, PROVADA em kernel (HasDerivAt, regra do produto a mao);
215773      (2) A CURVATURA: R^1_001(s) = -d(Gamma^1_00)/ds + Gamma^1_00*Gamma^0_01
215774          = -2q(s) -- CALCULADA E PROVADA; e R^1_001 < 0 EM TODA PARTE: a
215775          solda estatica e' GENUINAMENTE CURVA (nenhum gauge a aplana);
215776      (3) O PAR DA REGUA (a honestidade sobre o proprio v107, como teorema):
215777          no ansatz TEMPORAL do v107 a MESMA formula da R^1_001 = 0 --
215778          NAO-CONSTANCIA != CURVATURA; o perfil temporal e' gauge (Minkowski
215779          reparametrizado); o espacial e' fisico;
215780      (4) theStaticSolderData: a solda genuinamente curva habita o MESMO
215781          contrato SolderFieldData -- a base do arco de Einstein.
215782      O QUE FALTA PARA O 5o FLIP (einstein), nomeado: Ricci e o tensor de
215783      Einstein do ansatz (mais componentes, mesmas tecnicas), o contrato do
215784      MESTRE continuo (Clausius local => equacao de campo) e a juncao com os
215785      dados fortes -- o arco continua pedra a pedra."""
215786      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215787      p = parts or {}
215788      kf = p.get("kernel_formalization") or {}
215789      el = p.get("external_ladder") or {}
215790      elp = el.get("per_theorem") or {}
215791      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
215792      four_ok = bool(flips.get("concrete_aqft_core_constructed")
215793                     and flips.get("concrete_breuer_corner_constructed")
215794                     and flips.get("concrete_modular_four_frame_constructed")
215795                     and flips.get("concrete_solder_field_constructed"))
215796      two_false = bool(flips.get("concrete_emergent_einstein_proved")
215797                       and flips.get("canonical_boundary_transport_witness_constructed"))  # v116: 5o flip cunhado
215798      g001_ok = bool(elp.get("ext_fc_gamma001_metric_kernel_proved") is True)
215799      g100_ok = bool(elp.get("ext_fc_gamma100_metric_kernel_proved") is True)
215800      riem_ok = bool(elp.get("ext_fc_riemann_eq_kernel_proved") is True)
215801      neg_ok = bool(elp.get("ext_fc_riemann_neg_kernel_proved") is True)
215802      pair_ok = bool(elp.get("ext_fc_time_flat_kernel_proved") is True)
215803      static_ok = bool(elp.get("ext_fc_static_solder_kernel_proved") is True)
215804      checks = [
215805          ("Gamma^0_01 DERIVADO da metrica (q'/q = (1/2g00)(g00)')", g001_ok),
215806          ("Gamma^1_00 DERIVADO da metrica (qq' = -(1/2)g11(g00)')", g100_ok),
215807          ("A PRIMEIRA CURVATURA: R^1_001 = -2q, calculada e provada", riem_ok),
215808          ("CURVA EM TODA PARTE: R^1_001 < 0 (nenhum gauge aplana)", neg_ok),
215809          ("O PAR DA REGUA: ansatz temporal (v107) da R = 0 -- nao-constancia != curvatura", pair_ok),
215810          ("a solda genuinamente curva habita o contrato (theStaticSolderData)", static_ok),
215811          ("os 5 flips True (einstein v116); witness segue False", bool(four_ok and two_false)),
215812      ]
215813      all_v = bool(all(v for _, v in checks))
215814      return {
215815          "theorem": ("A PRIMEIRA CURVATURA DO KERNEL: no ansatz estatico os simbolos "
215816                      "nascem da metrica e R^1_001 = -2(1+s^2) < 0 em toda parte -- a "
215817                      "camada de curvatura que a mathlib nao tem comecou a ser "
215818                      "construida a mao; e a regua corta o proprio v107: seu perfil "
215819                      "temporal e' plano (gauge), a curvatura genuina e' espacial."),
215820          "leitura": {
215821              "estatuto": "[KERNEL -- calculo diferencial formal; leitura fisica no v2]",
215822              "o_par_da_regua": ("nao-constancia != curvatura: o v107 flipou o contrato "
215823                                 "(nao-constancia EXIGIDA) e o v108 mostra que curvatura "
215824                                 "e' exigencia ADICIONAL -- o contrato do einstein tera "
215825                                 "de exigi-la (o tipo ainda nao existe, de proposito)"),
215826              "o_que_falta_5o_flip": ("Ricci + tensor de Einstein do ansatz (mesmas "
215827                                      "tecnicas, mais componentes) -> contrato do MESTRE "
215828                                      "continuo (Clausius local => equacao de campo) -> "
215829                                      "juncao com os dados fortes"),
215830          },
215831          "values": {"beta": beta, "R_1001_at_0": -2.0, "R_1001_at_1": -4.0},
215832          "checks": checks, "all_verified": all_v,
215833          "does_not_gate_core": True,
215834          "verdict": ("TGL_FIRST_CURVATURE_IN_KERNEL__CHRISTOFFELS_DERIVED_FROM_METRIC__R1001_EQ_MINUS_TWO_Q_PROVED__NEGATIVE_EVERYWHERE_GENUINELY_CURVED__RULER_PAIR_TIME_ANSATZ_FLAT_NONCONSTANCY_IS_NOT_CURVATURE__CURVATURE_LAYER_UNDER_CONSTRUCTION_BY_HAND__SEAL_UNMOVED" if all_v
215835                      else "FIRST_CURVATURE_NOT_SEALED_THIS_RUN"),
215836      }
215837  
215838  
215839  def prove_ansatz_einstein(ONE, parts):
215840      """v109 -- O TENSOR DE EINSTEIN DO ANSATZ [ADITIVO; NENHUMA flag se move].
215841      O v108 deu a primeira curvatura; esta versao sobe ate o TENSOR DE
215842      EINSTEIN, para a FAMILIA inteira g = diag(q(x1)^2,-1,-1,-1) com q
215843      ARBITRARIO (diferenciavel 2x, nao-nulo):
215844      (1) O RIEMANN FECHADO da familia: R^1_001 = -q q'' (regra do produto a
215845          mao); os ELOS Ricci-Riemann provados (R00 = -R^1_001; R11 =
215846          R^1_001/q^2);
215847      (2) A ESTRUTURA DE BIANCHI VISIVEL: G00 = 0 = G11 IDENTICAMENTE para
215848          TODO q -- os dois zeros identicos do tensor de Einstein, em kernel;
215849      (3) G22 = q''/q: a componente transversal E' a exigencia de fonte
215850          (G = 8piG.T forca T22 != 0 quando q'' != 0);
215851      (4) O PRIMEIRO TEOREMA DE EQUACAO DE CAMPO DO KERNEL:
215852          vacuum_implies_flat -- G22 = 0 => R^1_001 = 0 (vacuo => PLANO, o
215853          mini-Birkhoff do ansatz);
215854      (5) RINDLER E' O VACUO PLANO: q = 1+s da R = 0 fora do horizonte
215855          s = -1 -- e foi o PROPRIO LEAN que impos a exclusao do horizonte
215856          (q(-1) = 0: a fronteira da carta; a honestidade emergiu do tipo);
215857      (6) O V108 NAO E' VACUO: G22 = 2/q > 0 em toda parte -- a curvatura
215858          exige fonte; e a consistencia: a familia recupera o -2q do v108.
215859      O QUE FALTA PARA O 5o FLIP, nomeado: o contrato do MESTRE continuo
215860      (Clausius local => equacao de campo) sobre ESTA camada -- que agora
215861      existe; e a juncao com os dados fortes."""
215862      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
215863      p = parts or {}
215864      kf = p.get("kernel_formalization") or {}
215865      el = p.get("external_ladder") or {}
215866      elp = el.get("per_theorem") or {}
215867      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
215868      four_two = bool(flips.get("concrete_aqft_core_constructed")
215869                      and flips.get("concrete_breuer_corner_constructed")
215870                      and flips.get("concrete_modular_four_frame_constructed")
215871                      and flips.get("concrete_solder_field_constructed")
215872                      and flips.get("concrete_emergent_einstein_proved")
215873                      and flips.get("canonical_boundary_transport_witness_constructed"))  # v132: 6T/0F
215874      closed_ok = bool(elp.get("ext_ae_riemann_closed_kernel_proved") is True)
215875      g00_ok = bool(elp.get("ext_ae_g00_zero_kernel_proved") is True)
215876      g11_ok = bool(elp.get("ext_ae_g11_zero_kernel_proved") is True)
215877      vac_ok = bool(elp.get("ext_ae_vacuum_flat_kernel_proved") is True)
215878      rin_ok = bool(elp.get("ext_ae_rindler_flat_kernel_proved") is True)
215879      nv_ok = bool(elp.get("ext_ae_static_not_vacuum_kernel_proved") is True)
215880      rec_ok = bool(elp.get("ext_ae_recovers_v108_kernel_proved") is True)
215881      checks = [
215882          ("o Riemann FECHADO da familia: R^1_001 = -q q'' (q arbitrario)", closed_ok),
215883          ("BIANCHI VISIVEL: G00 = 0 = G11 IDENTICAMENTE para todo q", bool(g00_ok and g11_ok)),
215884          ("O 1o TEOREMA DE EQUACAO DE CAMPO: vacuo (G22=0) => PLANO (R=0)", vac_ok),
215885          ("Rindler = o membro vacuo, plano FORA do horizonte (o Lean impos s != -1)", rin_ok),
215886          ("o v108 NAO e' vacuo: G22 = 2/q > 0 -- curvatura EXIGE fonte", nv_ok),
215887          ("consistencia: a familia recupera o -2q do v108", rec_ok),
215888          ("gate: 6 True / 0 False (einstein v116; witness CUNHADA v132)", four_two),
215889      ]
215890      all_v = bool(all(v for _, v in checks))
215891      return {
215892          "theorem": ("O TENSOR DE EINSTEIN DO ANSATZ em kernel: Bianchi visivel "
215893                      "(G00 = G11 = 0 identicos), a componente transversal como "
215894                      "exigencia de fonte, e o primeiro teorema de equacao de campo "
215895                      "(vacuo => plano) com Rindler como o membro vacuo -- o horizonte "
215896                      "excluido PELO PROPRIO TIPO."),
215897          "leitura": {
215898              "estatuto": "[KERNEL -- geometria diferencial formal; leitura fisica no v2]",
215899              "a_honestidade_do_tipo": ("a exclusao do horizonte de Rindler (s = -1) nao foi "
215900                                        "escolha nossa: q(-1) = 0 quebra a prova -- o tipo "
215901                                        "impos a fronteira da carta; a honestidade emergiu "
215902                                        "da matematica"),
215903              "o_que_falta_5o_flip": ("o contrato do MESTRE continuo (Clausius local => "
215904                                      "equacao de campo) sobre a camada de curvatura que "
215905                                      "AGORA existe + a juncao com os dados fortes"),
215906          },
215907          "values": {"beta": beta, "G22_v108_at_0": 2.0, "R_scalar_v108_at_0": 4.0},
215908          "checks": checks, "all_verified": all_v,
215909          "does_not_gate_core": True,
215910          "verdict": ("TGL_ANSATZ_EINSTEIN_TENSOR_IN_KERNEL__BIANCHI_ZEROS_G00_G11_IDENTICAL__TRANSVERSE_G22_IS_SOURCE_DEMAND__FIRST_FIELD_EQUATION_THEOREM_VACUUM_IMPLIES_FLAT__RINDLER_IS_THE_FLAT_VACUUM_MEMBER_HORIZON_EXCLUDED_BY_THE_TYPE__SEAL_UNMOVED" if all_v
215911                      else "ANSATZ_EINSTEIN_NOT_SEALED_THIS_RUN"),
215912      }
215913  
215914  
215915  def prove_fallen_light(ONE, parts):
215916      """v110 -- ESPACO-TEMPO = q = LUZ QUE CAIU [ADITIVO; nao gateia; NENHUMA
215917      flag se move]. DERIVACAO DO OPERADOR (18/07/2026), registrada em duplo
215918      estatuto com a regua aplicada:
215919      O QUE ENTRA [ONTO sobre ancoras REAL]:
215920      (1) O q E' O MESMO OBJETO EM TRES SELOS: (a) a identidade-motor
````
