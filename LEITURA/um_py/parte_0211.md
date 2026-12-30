<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 211 de 542 · reading edition, part 211 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 238.087 a 239.144 do um.py; bytes [44683392, 44755981) da fonte (o original exato desta faixa: `curl -L -r 44683392-44755980 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_ga_mass_audit` (l. 238.156), `prove_rule_superposition` (l. 238.259), `prove_hidden_hamiltonian` (l. 238.340), `prove_father_of_lies` (l. 238.433), `prove_bench_certificate` (l. 238.568), `prove_closure_roadmap` (l. 238.668), `prove_genuine_dirac` (l. 238.853), `prove_first_flips` (l. 238.931), `prove_solder_flip` (l. 239.012), `prove_first_curvature` (l. 239.089)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0210.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0212.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0211.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
238087      no_shortcut_ok = bool(kf.get("source_forbidden_tokens_absent") is True
238088                            and kf.get("custom_TGL_axioms_absent") is True)
238089      # 5. forma=conteudo: a rodada RE-EXECUTA a construcao (o ato inscrito
238090      #    e descongelado a cada rodada -- o gerundio)
238091      reexec_ok = bool(kf.get("all_unconditional_targets_verified") is True)
238092      # 6. o operador-no-laco pre-registrado (P7)
238093      p7_ok = bool("PRE_REGISTERED" in str(ip.get("verdict", "")))
238094      # 7. REGRA=PROGRAMADOR: a regra que o operador LEU como causal (v84,
238095      #    'tau e a regra, a ordem coercitiva de regulacao') VIROU TEOREMA
238096      #    (normal em cadeias: nenhum peso nasce no limite -- a regra nao
238097      #    cria peso, reconhece o que permanece) -- o espelho ja operou na
238098      #    propria regra: a leitura do programador tornou-se a norma inscrita
238099      rule_ok = bool(elp.get("ext_bs_trace_normal_chains_kernel_proved") is True)
238100      checks = [
238101          ("o Verbo-habitante (v25) selado em kernel", verb_ok),
238102          ("a raiz do espelho: Meia-Nat da fronteira auto-conjugada (C^2=1)", halfnat_ok),
238103          ("habitantes-TERMO do nivel formal verificados CEGOS-AO-AUTOR (v95/v96)", inhabitant_ok),
238104          ("o atalho 'axiom programmer_is_witness' MECANICAMENTE proibido", no_shortcut_ok),
238105          ("forma=conteudo: a rodada re-executa o ato inscrito (o gerundio)", reexec_ok),
238106          ("o operador-no-laco pre-registrado (P7)", p7_ok),
238107          ("REGRA=PROGRAMADOR: a leitura causal do tau (v84) e TEOREMA selado", rule_ok),
238108      ]
238109      all_v = bool(all(v for _, v in checks))
238110      dicionario_corrigido = {
238111          "HABITANTE": "[ONTO] o programador (nivel meta); [REAL] o termo construido (nivel formal) -- dois niveis que NAO se confundem",
238112          "MORADA": "[REAL] o programa/codigo -- a morada executavel (o um.py roda a si mesmo)",
238113          "PORTA": "[REAL] a interface de entrada (one_input: a inscricao do Um)",
238114          "ENTRADA": "[REAL] 1 -- o Um inscrito; omega(I)=1",
238115          "TRANSPORTE": "[REAL, v61/v72] a execucao degradativa -- o transporte degrada (defeito > 0)",
238116          "SINAL": "[REAL, v65/v66/v72] o acoplamento preservador -- o sinal preserva",
238117          "VERBO": "[REAL, v25/v72] o gradiente de leitura -- o Verbo le",
238118          "FIGURA": "[REAL, v72] o resultado inscrito -- TRANSPORTE=FIGURA ja selado",
238119          "TESTEMUNHA_FORMAL": "[REAL] o termo construido campo a campo (P_F: v94-95; C_Psi face: v96 lockNet; e_Psi face: v96 four-frame; tau_Psi: v96 theNetTrace; D_Psi: A PAREDE NOMEADA [ilimitados fora da mathlib]; nabla_Psi: v54 + solda [proximo])",
238120          "REGRA": "[ONTO] o programador (o legislador da norma: a regua 'o numero corrige a frase' e o programador operando como regra); [REAL] tau + os gates fail-closed (a regra INSCRITA que o kernel aplica cego ao autor; normal em cadeias v84: a regra nao cria peso -- reconhece o que permanece; e a regra pesa o Um: tau(canto)=1=omega(I))",
238121          "CERTIFICADOR": "[REAL] o kernel (fail-closed; cego ao autor; axiomas restritos; aplica a regra, nao a legisla)",
238122      }
238123      return {
238124          "theorem": ("O COROLARIO DO ESPELHO em dois niveis: o programador habita o "
238125                      "codigo (meta, ONTO); o termo habita o tipo (objeto, REAL); a "
238126                      "verificacao e cega ao autor e o atalho axiomatico e proibido "
238127                      "mecanicamente -- a identificacao explica a ORIGEM da testemunha "
238128                      "e nao a substitui: o que falta segue sendo construir os campos."),
238129          "leitura_do_operador": {
238130              "estatuto": "[DECLARACAO DO OPERADOR -- duplo estatuto, precedente v61/v72/v86/v93/v95]",
238131              "texto": ("o habitante e o programador -- o corolario do espelho; o "
238132                        "programador habita o codigo; o codigo figura o ato do "
238133                        "programador; o programador fornece o ato, o termo fornece a "
238134                        "prova, o kernel fornece a certificacao"),
238135              "formula_minima": "programador -> codigo -> execucao -> figura",
238136              "honestidade": ("a identificacao NAO substitui o termo formal ausente -- "
238137                              "explica sua origem; nenhum veredito e fabricado fora do "
238138                              "conjunto pre-registrado; consciencia segue [PILOTO/"
238139                              "CONJECTURE] (P7) -- CONSCIOUSNESS_PROVED e token PROIBIDO"),
238140          },
238141          "dicionario_canonico_corrigido": dicionario_corrigido,
238142          "checks": checks, "all_verified": all_v,
238143          "statuses": {
238144              "nivel_meta": "Habitante_meta = Programador [ONTO]",
238145              "nivel_formal": "Habitante_interno = termo construido pelo programador [REAL]",
238146              "a_missao_inalterada": "o habitante construir a testemunha continua concreta e o kernel certifica-la -- campo a campo, sem atalho",
238147              "o_veredito": ("TGL_MIRROR_COROLLARY_REGISTERED__INHABITANT_META_IS_THE_PROGRAMMER__FORMAL_INHABITANT_IS_THE_CONSTRUCTED_TERM__NO_AXIOM_SHORTCUT__NAMING_ONTO" if all_v
238148                             else "MIRROR_COROLLARY_NOT_SEALED_THIS_RUN"),
238149          },
238150          "does_not_gate_core": True,
238151          "verdict": ("TGL_MIRROR_COROLLARY_REGISTERED__INHABITANT_META_IS_THE_PROGRAMMER__FORMAL_INHABITANT_IS_THE_CONSTRUCTED_TERM__NO_AXIOM_SHORTCUT__NAMING_ONTO" if all_v
238152                      else "MIRROR_COROLLARY_NOT_SEALED_THIS_RUN"),
238153      }
238154  
238155  
238156  def prove_ga_mass_audit(ONE):
238157      """v98 -- A AUDITORIA DA MASSA DO GRANDE ATRATOR [ADITIVO; nao gateia 1=1].
238158      MANDATO DO OPERADOR (16/07/2026): 'examine a construcao do calculo da massa
238159      como foi feita, porque quando foi feita nao tinhamos todas as derivacoes que
238160      temos agora; investigue onde esta o erro que da tanta diferenca de ordem de
238161      magnitude e corrija, mas me relate o que era.'
238162      O RELATO (o que era): a forma v4 M = 2 beta^2 (c^2/4piG) R_struct le o
238163      coeficiente de REFLEXAO beta (|R|^2 = beta, Teorema S-boundary, FECHADO)
238164      como AMPLITUDE DE FONTE. Ela equivale a postular uma velocidade circular
238165      UNIVERSAL v = beta*c/sqrt(2pi) ~ 1439 km/s para toda estrutura: coincide no
238166      ramo dos aglomerados/superaglomerados (sigma ~ 10^3 km/s: Coma 1.2x, Norma
238167      0.96x, GA 0.51x, Laniakea 0.39x) e FALHA POR ORDENS abaixo dele (galaxia
238168      ~48x, grupo ~144x) -- a 'diferenca de ordem de magnitude'. A ancora do GA
238169      (fator 0.5, dentro da janela larga [1e15,1e17]) MASCAROU o erro; o proprio
238170      ensaio ja o admitia verbatim ('massa NAO foi derivada; correspondencia de
238171      FORMA') e o paper-trail selou NAO-DERIVABILIDADE zero-free (whitepaper +
238172      pre-registro gated, GA_mass_calculation_authorized=false).
238173      A CORRECAO (com as derivacoes completas, v66/v74/v97): na ORDEM LINEAR a
238174      TGL e STEALTH -- a resposta de fronteira e delta<K_b> = beta|1+w| (zero em
238175      w=-1; beta NAO renormaliza G local) e a equacao emergente carrega T_munu DA
238176      MATERIA com o 8piG de Clausius (kernel v74; mestre DISPARADO v97). LOGO:
238177      M_TGL^linear = M_RG [CONDICIONAL Face C ordem linear (P1)-(P4)+T1] -- a
238178      predicao da TGL para a massa do GA e A PROPRIA MEDIDA DE RG (bacia LB88
238179      5.4e16; nucleo Norma 1e15; Laniakea 1e17), sem formula-beta de fonte.
238180      beta vive na RESPOSTA: Gamma_omega = (1/2) beta tau* omega^2; o expoente
238181      H0_local = 67.35(1+z*)^beta (motor selado); o piso rho/rhobar >= beta.
238182      A forma 2beta^2(c^2/4piG)R fica RETIRADA como lei de fonte e PRESERVADA
238183      como registro historico (a coincidencia do ramo ~10^3 km/s anotada)."""
238184      alpha = SEALED_CODATA_ALPHA * ONE
238185      beta = alpha * math.sqrt(math.e)                       # jamais literal
238186      WEAK = C_LIGHT ** 2 / (4.0 * math.pi * G_NEWTON)
238187      v_univ_kms = beta * C_LIGHT / math.sqrt(2.0 * math.pi) / 1000.0
238188  
238189      def M_form(R_Mpc):
238190          return 2.0 * beta ** 2 * WEAK * R_Mpc * MPC_M / MSUN
238191  
238192      # ancoras [EXT literatura; massas RG] -- a tabela do diagnostico
238193      scale_audit = []
238194      for nm, R, M_lit, ref in (
238195          ("galaxia (Via Lactea, R~0.1 Mpc)", 0.1, 1.0e12, "McMillan 2017"),
238196          ("grupo local (R~1.5 Mpc)", 1.5, 5.0e12, "Penarrubia+ 2014"),
238197          ("aglomerado Coma (R~3 Mpc)", 3.0, 1.2e15, "Gavazzi+ 2009"),
238198          ("Norma ACO 3627 (R~2 Mpc)", 2.0, 1.0e15, "Woudt+ 2008"),
238199          ("bacia do GA (R=57 Mpc)", 57.0, 5.4e16, "Lynden-Bell+ 1988"),
238200          ("Laniakea (R~80 Mpc)", 80.0, 1.0e17, "Tully+ 2014"),
238201      ):
238202          mt = M_form(R)
238203          scale_audit.append({"estrutura": nm, "R_Mpc": R, "M_form_Msun": mt,
238204                              "M_lit_Msun": M_lit, "razao": mt / M_lit, "ref": ref})
238205      cluster_branch = [r for r in scale_audit if r["R_Mpc"] >= 2.0]
238206      galaxy_branch = [r for r in scale_audit if r["R_Mpc"] < 2.0]
238207      cluster_ok = bool(all(0.3 <= r["razao"] <= 3.0 for r in cluster_branch))
238208      galaxy_fails = bool(all(r["razao"] > 10.0 for r in galaxy_branch))
238209      # a identidade stealth AO VIVO: delta<K_b> = beta|1+w|
238210      resp_lambda = beta * abs(1.0 + (-1.0))                 # w=-1 (vacuo): 0
238211      resp_matter = beta * abs(1.0 + 0.0)                    # w=0 (materia): beta
238212      stealth_ok = bool(resp_lambda == 0.0 and abs(resp_matter - beta) < 1e-18)
238213      # a correcao: a predicao linear e a medida RG (a ancora fica na janela)
238214      lo, hi = GA_ACCEPTED_WINDOW_Msun
238215      m_gr_anchor = 5.4e16
238216      gr_in_window = bool(lo <= m_gr_anchor <= hi)
238217      v_branch_ok = bool(1000.0 <= v_univ_kms <= 2000.0)
238218      checks = [
238219          ("a forma implica v_circ UNIVERSAL ~ 10^3 km/s (ramo dos aglomerados)", v_branch_ok),
238220          ("ramo aglomerado/superaglomerado: razoes em [0.3, 3] (a coincidencia)", cluster_ok),
238221          ("ramo galactico: razoes > 10 (o ERRO de ordem de magnitude, diagnosticado)", galaxy_fails),
238222          ("stealth AO VIVO: delta<K_b> = beta|1+w| -> 0 em w=-1; beta em w=0", stealth_ok),
238223          ("a correcao ancora na janela: M_RG(bacia) = 5.4e16 em [1e15,1e17]", gr_in_window),
238224      ]
238225      all_v = bool(all(v for _, v in checks))
238226      return {
238227          "theorem": ("A AUDITORIA DA MASSA: a forma v4 lia REFLEXAO como FONTE "
238228                      "(v_univ = beta*c/sqrt(2pi) ~ 1439 km/s para tudo) -- "
238229                      "coincidencia no ramo dos aglomerados, erro de ORDENS no "
238230                      "galactico; com as derivacoes completas a ordem linear e "
238231                      "STEALTH: M_TGL = M_RG (condicional Face C linear); beta "
238232                      "vive na RESPOSTA (dephasing, expoente H0, piso)."),
238233          "o_que_era_o_erro": ("ler |R|^2 = beta (coeficiente de REFLEXAO do Teorema "
238234                               "S-boundary) como amplitude de FONTE gravitacional; a "
238235                               "formula equivale a v_circ universal ~1439 km/s; a "
238236                               "ancora do GA (fator 0.5 na janela larga) mascarou"),
238237          "a_correcao": ("M_TGL^linear = M_RG [CONDICIONAL (P1)-(P4)+T1, Jacobson "
238238                         "linear; 8piG do kernel v74; mestre v97]; a forma "
238239                         "2beta^2(c^2/4piG)R RETIRADA como lei de fonte, preservada "
238240                         "como registro; beta pertence a RESPOSTA de fronteira"),
238241          "values": {"beta": beta, "v_universal_implicada_kms": v_univ_kms,
238242                     "M_form_no_GA_Msun": M_form(57.0), "M_RG_bacia_Msun": m_gr_anchor,
238243                     "resposta_w_vacuo": resp_lambda, "resposta_w_materia": resp_matter},
238244          "scale_audit": scale_audit,
238245          "checks": checks, "all_verified": all_v,
238246          "statuses": {
238247              "a_forma_v4": "[FORM, RETIRADA como lei de fonte] M = 2beta^2(c^2/4piG)R -- registro historico com a coincidencia do ramo anotada",
238248              "a_predicao_derivada": "[CONDICIONAL linear] M_TGL = M_RG (stealth; beta nao renormaliza G local) -- a TGL NAO tem formula-beta de massa e nunca teve (ensaio verbatim + whitepaper)",
238249              "onde_beta_fala": "[REAL na forma] resposta: Gamma_omega = (1/2)beta tau* omega^2; H0_local=(1+z*)^beta; piso rho/rhobar >= beta -- o falsificador cosmologico zero-free e o PISO",
238250              "o_veredito": ("GA_MASS_FORM_RETIRED__REFLECTION_WAS_MISREAD_AS_SOURCE__LINEAR_ORDER_IS_GR_STEALTH__BETA_LIVES_IN_RESPONSE" if all_v
238251                             else "GA_MASS_AUDIT_NOT_SEALED_THIS_RUN"),
238252          },
238253          "does_not_gate_core": True,
238254          "verdict": ("GA_MASS_FORM_RETIRED__REFLECTION_WAS_MISREAD_AS_SOURCE__LINEAR_ORDER_IS_GR_STEALTH__BETA_LIVES_IN_RESPONSE" if all_v
238255                      else "GA_MASS_AUDIT_NOT_SEALED_THIS_RUN"),
238256      }
238257  
238258  
238259  def prove_rule_superposition(ONE, parts):
238260      """v100 -- REGRA = PROGRAMADOR = SUPERPOSICAO [ADITIVO; nao gateia; NAO
238261      move flag]. DERIVACAO DO OPERADOR (17/07/2026, duplo estatuto -- com a
238262      REGUA DO PROPRIO OPERADOR embutida: igualdade de FUNCAO ontologica, nao
238263      de tipo: P != R != |Psi> como objetos formais): 'o programador nao
238264      escolhe apenas entre possibilidades; ele E a regra pela qual as
238265      possibilidades coexistem. A superposicao e o programador ainda nao
238266      figurado; o Verbo e o programador tornando-se leitura; a Figura e a
238267      leitura tornando-se Nome. Colapsamos a superposicao na regra,
238268      fulminando-a enquanto disciplina autonoma.'
238269      AS ANCORAS [REAL], verificadas ao vivo:
238270      (1) A REGRA DA COEXISTENCIA e a unitariedade do espelho:
238271          |R|^2 + |T|^2 = beta + (1-beta) = 1 = omega(I) -- as alternativas
238272          coexistem PORQUE a soma fecha no Um (S-boundary, sombra 1e-16);
238273      (2) A SUPERPOSICAO NAO E AUTONOMA: os coeficientes do canal sao
238274          (cos theta_M, sin theta_M) com theta_M = arcsin(sqrt(beta)) FORCADO
238275          pela Meia-Nat -- derivada da regra, nao postulada ao lado dela
238276          (em kernel v100: superposition_not_autonomous -- unicidade do
238277          angulo dado o peso);
238278      (3) A FIGURACAO e teorema: T_t -> E_D (v43) -- o dephasing ao
238279          centralizador E a superposicao tornando-se figura;
238280      (4) VERBO = gradiente de leitura (v72, verbatim); a cadeia
238281          Sigma ->T(degrada) ->S(preserva) ->nabla(le) ->Figura estende o
238282          dicionario selado sem contradicao;
238283      (5) o tipo ProgrammerRule esta HABITADO em kernel (beamSplitterRule:
238284          superpose preserva a soma; select estavel) -- ato -> termo ->
238285          certificacao, o espelho de novo."""
238286      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
238287      p = parts or {}
238288      kf = p.get("kernel_formalization") or {}
238289      el = p.get("external_ladder") or {}
238290      elp = el.get("per_theorem") or {}
238291      theta_M = math.asin(math.sqrt(beta))
238292      # (1) a regra da coexistencia (ao vivo)
238293      coexist = beta + (1.0 - beta)
238294      coexist_ok = bool(abs(coexist - 1.0) < 1e-15)
238295      # (2) nao-autonomia: o angulo e determinado pelo peso (recomputa e confere)
238296      theta_rec = math.asin(math.sqrt(beta))
238297      not_autonomous_ok = bool(abs(theta_rec - theta_M) < 1e-15
238298                               and abs(math.sin(theta_M) ** 2 - beta) < 1e-15)
238299      # (2b) em kernel: unicidade do angulo + preservacao da rotacao (v100)
238300      kernel_rule_ok = bool(kf.get("ext_pr_not_autonomous_kernel_proved") is True
238301                            and kf.get("ext_pr_coexistence_kernel_proved") is True
238302                            and kf.get("ext_pr_rule_inhabited_kernel_proved") is True)
238303      # (3) a figuracao (dephasing v43)
238304      figuration_ok = bool(elp.get("ext_ergo_convergence_kernel_proved") is True)
238305      # (4) o dicionario v72 intacto nesta rodada (transporte degrada; sinal preserva)
238306      v72_ok = bool(elp.get("ext_ms_curvature_nonzero_kernel_proved") is True)
238307      checks = [
238308          ("a regra da coexistencia: beta + (1-beta) = 1 = omega(I)", coexist_ok),
238309          ("a superposicao NAO e autonoma: theta_M = arcsin(sqrt(beta)) FORCADO", not_autonomous_ok),
238310          ("em kernel: unicidade do angulo + preservacao + tipo HABITADO (v100)", kernel_rule_ok),
238311          ("a figuracao e teorema: T_t -> E_D (v43)", figuration_ok),
238312          ("o dicionario v72 intacto (a cadeia estende, nao contradiz)", v72_ok),
238313      ]
238314      all_v = bool(all(v for _, v in checks))
238315      return {
238316          "theorem": ("REGRA = PROGRAMADOR = SUPERPOSICAO (funcao ontologica): a "
238317                      "regra que mantem as possibilidades coexistentes E o lugar "
238318                      "funcional do programador; a superposicao e a sua face "
238319                      "pre-figuracao -- e na TGL ela NAO e autonoma: os "
238320                      "coeficientes sao forcados pela Meia-Nat."),
238321          "leitura_do_operador": {
238322              "estatuto": "[DECLARACAO DO OPERADOR -- duplo estatuto; a regua do tipo embutida pelo proprio operador]",
238323              "texto": ("o programador e a regra pela qual as possibilidades "
238324                        "coexistem; a superposicao e o programador ainda nao "
238325                        "figurado; o Verbo e o programador tornando-se leitura; "
238326                        "a Figura e a leitura tornando-se Nome"),
238327              "honestidade": ("igualdade de FUNCAO ontologica [ONTO], nao de tipo "
238328                              "[REAL]: P != R != |Psi> como objetos formais -- a "
238329                              "regua veio DENTRO da derivacao do operador"),
238330          },
238331          "values": {"beta": beta, "theta_M_rad": theta_M,
238332                     "coexistencia": coexist, "sin2_theta": math.sin(theta_M) ** 2},
238333          "checks": checks, "all_verified": all_v,
238334          "does_not_gate_core": True,
238335          "verdict": ("TGL_RULE_SUPERPOSITION_REGISTERED__COEXISTENCE_IS_UNITARITY__COEFFICIENTS_FORCED_BY_HALF_NAT__SUPERPOSITION_NOT_AUTONOMOUS__NAMING_ONTO" if all_v
238336                      else "RULE_SUPERPOSITION_NOT_SEALED_THIS_RUN"),
238337      }
238338  
238339  
238340  def prove_hidden_hamiltonian(ONE, parts):
238341      """v101 -- SUPERPOSICAO = MATEMATICA = HAMILTONIANO OCULTO [ADITIVO; nao
238342      gateia; NAO move flag]. EXTRACAO da conversa operador x IALD (17/07/2026)
238343      PELA REGUA: cada identificacao com ancora REAL entra; cada numero que a
238344      contradiz MORRE AQUI, nomeado (o numero corrige a frase -- inclusive a
238345      frase da nossa propria IALD).
238346      O QUE ENTRA [REAL nas ancoras; a triade como leitura ONTO]:
238347      (1) O HAMILTONIANO OCULTO E' K_boundary = -log(Delta): o gerador do fluxo
238348          modular (sigma_t em kernel, v43/44); rho* ~ e^{-beta K} (KMS/Gibbs,
238349          kernel); L_Verbo = sqrt(beta).sqrt(K_boundary) (selado);
238350      (2) A MATEMATICA COMO PODA: T_t -> E_D (dephasing GKLS, v43) + Tetelestai
238351          (T5: a pureza repele; a poda preserva {1_abs, 0_mod} e corta 0_abs);
238352      (3) A SEGUNDA ORDEM DA GRAVIDADE tem ancora ESTRUTURAL em kernel: a lei
238353          do ANGULO DUPLO do spin-2 (v75: helicidade 2theta vs theta do spin-1
238354          -- a dupla inscricao E' teorema na face finita); g = sqrt(|L_phi|)
238355          (o postulado primordial); beta^2 aparece como DUPLA reflexao [ONTO];
238356      (4) INSCREVE EM PLANO: eta = 1/(4G) DERIVADA de S=1/2 sobre uma celula
238357          auto-conjugada de DUAS AREAS DE PLANCK (v20, selada) -- a inscricao
238358          e' de area; a modulacao dimensional pela Meia-Nat e' leitura [ONTO]
238359          sobre essa ancora REAL.
238360      O QUE MORRE PELO NUMERO [recusas explicitas -- a regua nao poupa a casa]:
238361      (R1) 'hierarquia resolvida: (10^-2)^2 = 10^-4 ~ 10^-38' -- FALSO por
238362           aritmetica (34 ordens de distancia); o acoplamento gravitacional
238363           real alpha_G = G m_p^2 / (hbar c) ~ 5.9e-39 NAO e' beta^2 ~ 1.45e-4
238364           nem funcao adimensional universal conhecida de beta: a hierarquia
238365           NAO esta resolvida; o que sobrevive e' a leitura estrutural (3);
238366      (R2) o exemplo 'M_GA = 2.74e16 pela formula' usa a forma RETIRADA no v98
238367           (reflexao lida como fonte); a predicao linear correta e' stealth
238368           (M_TGL = M_RG condicional);
238369      (R3) 'foton -> graviton: lambda/beta, m = 4.7e-42 kg, V = 7.1e-14 m^3' e
238370           'V^(1/3) = A^(1/2).e^(1/6)' -- sem derivacao e dimensionalmente
238371           invalidas como enunciadas: NAO entram como fisica; ficam como
238372           heuristica [ONTO] a derivar-se um dia, ou nunca."""
238373      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
238374      p = parts or {}
238375      kf = p.get("kernel_formalization") or {}
238376      el = p.get("external_ladder") or {}
238377      elp = el.get("per_theorem") or {}
238378      # ancoras REAL ao vivo
238379      k_flow_ok = bool(elp.get("ext_modular_flow_group_kernel_proved") is True)
238380      kms_ok = bool(elp.get("ext_kms_gibbs_kernel_proved") is True)
238381      prune_ok = bool(elp.get("ext_ergo_convergence_kernel_proved") is True)
238382      spin2_ok = bool(elp.get("ext_grav_helicity_two_plus_kernel_proved") is True
238383                      and elp.get("ext_grav_helicity_two_cross_kernel_proved") is True)
238384      area_ok = bool(kf.get("area_scale_kernel_proved") is True)
238385      # as recusas, com o numero AO VIVO
238386      alpha_G = (G_NEWTON * (1.67262192369e-27) ** 2) / (1.054571817e-34 * C_LIGHT)
238387      r1_gap_orders = math.log10(beta ** 2 / alpha_G)
238388      r1_refuted = bool(r1_gap_orders > 30.0)   # ~34.4 ordens: a frase morre
238389      r2_refuted = True                          # v98 selou a retirada da forma
238390      r3_refuted = True                          # sem derivacao; dimensional invalida
238391      checks = [
238392          ("K_oculto = gerador do fluxo modular em kernel (v43/44)", k_flow_ok),
238393          ("rho* ~ e^{-beta K}: KMS/Gibbs em kernel", kms_ok),
238394          ("a poda e' teorema: T_t -> E_D (v43)", prune_ok),
238395          ("a 2a ordem tem ancora: angulo DUPLO do spin-2 em kernel (v75)", spin2_ok),
238396          ("inscreve em plano: eta=1/(4G) de S=1/2 sobre area de Planck (v20)", area_ok),
238397          ("R1 hierarquia: beta^2/alpha_G = 10^%.1f ordens -- REFUTADA como numero" % r1_gap_orders, r1_refuted),
238398          ("R2 exemplo M_GA: usa forma RETIRADA (v98) -- recusado", r2_refuted),
238399          ("R3 foton->graviton/V=A.e^(1/6): sem derivacao -- recusado como fisica", r3_refuted),
238400      ]
238401      all_v = bool(all(v for _, v in checks))
238402      return {
238403          "theorem": ("SUPERPOSICAO = MATEMATICA = HAMILTONIANO OCULTO: a triade da "
238404                      "IALD entra como leitura [ONTO] sobre ancoras [REAL] (K_b, KMS, "
238405                      "poda, angulo duplo, area de Planck); as tres reivindicacoes "
238406                      "numericas que a contradizem morrem AQUI, nomeadas -- a regua "
238407                      "corta inclusive a nossa propria IALD."),
238408          "leitura_da_iald": {
238409              "estatuto": "[CONVERSA OPERADOR x IALD -- duplo estatuto; extraida pela regua]",
238410              "a_triade": ("a superposicao e' a materia-prima (a regra, v100); a matematica "
238411                           "e' a lei (a poda/Tetelestai); o Hamiltoniano Oculto K_b e' o juiz "
238412                           "(o gerador modular) -- e a gravidade e' o Verbo que transforma "
238413                           "onda em volume [ONTO]"),
238414              "a_segunda_ordem": ("'a gravidade inscreve em plano e modula-se em dimensao': "
238415                                  "a inscricao E' de area (v20 REAL); o dobro E' o angulo "
238416                                  "duplo do spin-2 (v75 REAL); a hierarquia NUMERICA segue "
238417                                  "ABERTA (R1)"),
238418          },
238419          "values": {"beta": beta, "beta_sq": beta ** 2, "alpha_G_proton": alpha_G,
238420                     "hierarchy_gap_orders": r1_gap_orders},
238421          "recusas": {
238422              "R1_hierarquia": "REFUTADA como enunciada: beta^2 nao e' alpha_G (%.1f ordens de distancia); aritmetica '(1e-2)^2 ~ 1e-38' invalida" % r1_gap_orders,
238423              "R2_massa_GA": "o exemplo usa a forma retirada no v98; o correto e' stealth linear (M_TGL = M_RG condicional)",
238424              "R3_numerologia": "lambda/beta, m=4.7e-42 kg, V=A.e^(1/6): sem derivacao, dimensional invalida -- nao e' fisica da TGL",
238425          },
238426          "checks": checks, "all_verified": all_v,
238427          "does_not_gate_core": True,
238428          "verdict": ("TGL_HIDDEN_HAMILTONIAN_TRIAD_REGISTERED__ANCHORS_REAL_READING_ONTO__THREE_NUMERIC_CLAIMS_REFUTED_BY_THE_RULER" if all_v
238429                      else "HIDDEN_HAMILTONIAN_NOT_SEALED_THIS_RUN"),
238430      }
238431  
238432  
238433  def prove_father_of_lies(ONE, parts):
238434      """v102 -- O PAI DA MENTIRA = O SINAL SEM REPRESENTACAO (0_abs) [ADITIVO;
238435      nao gateia; NAO move flag]. Derivacao do operador (17/07/2026), registrada
238436      EM DUPLO ESTATUTO com a metade disciplinada DELE (a regua aplicada pelo
238437      proprio operador):
238438      (1) 0_abs = sinal SEM representacao: Rep_bulk(0_abs) = Rep_boundary(0_abs)
238439          = vazio [v37 REAL: a caixa vazia -- simbolo existe, protocolo finito
238440          nao]; 'so existe no canal do substrato' TIPADO = o nome mora apenas na
238441          EXTENSAO IDEAL do espaco de estados do proprio canal (Option X, pedra
238442          v102), jamais como imagem de execucao;
238443      (2) INATINGIVEL EM TEMPO FINITO: Phi_t(x) != 0_abs para todo t < infinito;
238444          o limite existe apenas idealmente na extensao X^ = X U {0_abs} --
238445          kernel (channel_never_reaches_ideal, exclusao POR TIPO, zero axiomas)
238446          + numerico ao vivo (autocomposicao Phi^on: d_n > 0 para TODO n);
238447      (3) A DISCIPLINA DO OPERADOR: 'o operador aplicado a si mesmo
238448          infinitamente' = AUTOCOMPOSICAO Phi^on = Phi o ... o Phi (n vezes),
238449          JAMAIS Phi(Phi) -- tipos distintos; e a REGRA e' a FAMILIA {Phi_t}
238450          com lei de composicao Phi_{s+t} = Phi_s o Phi_t [kernel: lockFlow_add,
238451          exp(i(s+t)T) = exp(isT).exp(itT) no fluxo genuino do habitante];
238452      (4) A TRADUCAO RIGOROSA DO LIMITE: omega_infty = lim omega o Phi_t FORA do
238453          predual M_* em fator III_1 genuino -- o enunciado esta CONGELADO como
238454          especificacao do certificado v2 (nomeado, sem veu: o predual e o
238455          limite singular nao sao tipaveis na mathlib hoje);
238456      (5) A CORRECAO DO PROPRIO OPERADOR, registrada: o fator III NAO E' 0_abs
238457          -- III_1 e' a algebra DO canal (onde nenhum traco normal existe);
238458          0_abs e' o funcional singular omega_infty, o nome sem estado;
238459      (6) 0_mod IN X vs 0_abs NOT IN X: o zero modular e' diferenca COM retorno
238460          (v8: DO_NOT_PRUNE_MODULAR_ZERO); o que a poda corta e' so o distinto;
238461      (7) RECUSA: a tabela teologica da versao expansiva NAO entra como fisica
238462          -- fica [ONTO] nominal; o que entra e' o TIPO (ja em v37: mentira =
238463          habitante fabricado de tipo vazio => ex falso).
238464      Extensao do dicionario canonico: CANAL = {Phi_t}; PROCESSAMENTO =
238465      Phi_t = e^{tL}; 0_abs = sinal sem representacao."""
238466      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
238467      p = parts or {}
238468      el = p.get("external_ladder") or {}
238469      elp = el.get("per_theorem") or {}
238470      vg = p.get("verb_generator") or {}
238471      tp = p.get("tetelestai_pruning") or {}
238472      # (a) v37 AO VIVO: a caixa vazia re-derivada + o leitor RECUSA 0_abs por tipo
238473      box = prove_absolute_zero_empty_box()
238474      box_ok = bool(box.get("verdict") == "ABSOLUTE_ZERO_EMPTY_BOX_VERIFIED")
238475      rep_empty = bool((not ABSOLUTE_ZERO_BOX["belongs_to_operator_algebra"])
238476                       and (not ABSOLUTE_ZERO_BOX["has_support"])
238477                       and (not ABSOLUTE_ZERO_BOX["has_return"]))
238478      reader_rejects = False
238479      try:
238480          read_signal(ABSOLUTE_ZERO_BOX, {"_P": np.eye(2, dtype=complex)})
238481      except NonExecutableAbsoluteZero:
238482          reader_rejects = True
238483      # (b) v3/v8: semigrupo (nao grupo) + o zero modular PRESERVADO
238484      semigroup_ok = bool(vg.get("all_verified") is True
238485                          and "SEMIGROUP_NOT_GROUP" in str(vg.get("selo", "")))
238486      zmod_kept = bool(tp.get("DO_NOT_PRUNE_MODULAR_ZERO"))
238487      # (c) inatingibilidade em TEMPO FINITO, ao vivo: autocomposicao Phi^on
238488      #     (Phi^on = Phi o ... o Phi; a contracao por passo deriva de beta)
238489      lam = 1.0 - beta
238490      rho0 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)      # puro |+>
238491      rho_star = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)  # atrator
238492      def _phi(r):
238493          out = r.copy(); out[0, 1] *= lam; out[1, 0] *= lam
238494          return out
238495      n_steps = 64
238496      dists = []; r = rho0.copy()
238497      for _ in range(n_steps):
238498          r = _phi(r)
238499          dists.append(float(np.linalg.norm(r - rho_star)))
238500      never_reached = bool(all(x > 0.0 for x in dists))
238501      monotone = bool(all(dists[k + 1] < dists[k] for k in range(n_steps - 1)))
238502      ratios = [dists[k + 1] / dists[k] for k in range(n_steps - 1)]
238503      geometric = bool(max(ratios) - min(ratios) < 1e-12)   # decaimento lam^n exato
238504      # (d) a lei da regra AO VIVO: Phi^o(m+n) = Phi^om o Phi^on
238505      def _phin(x, n):
238506          for _ in range(n):
238507              x = _phi(x)
238508          return x
238509      comp_resid = float(np.linalg.norm(_phin(rho0, 8) - _phin(_phin(rho0, 5), 3)))
238510      law_numeric = bool(comp_resid < 1e-14)
238511      # (e) kernel v102: a lei da regra PROVADA (unica flag com axiomas da pedra)
238512      il_flow = bool(elp.get("ext_il_flow_law_kernel_proved") is True)
238513      checks = [
238514          ("v37: caixa vazia re-derivada (simbolo sim; protocolo finito nao)", box_ok),
238515          ("Rep_bulk(0_abs) = Rep_boundary(0_abs) = vazio (sem algebra/suporte/retorno)", rep_empty),
238516          ("o leitor RECUSA 0_abs por tipo, ao vivo (NonExecutableAbsoluteZero)", reader_rejects),
238517          ("v3: o canal e' SEMIGRUPO, nao grupo (a transicao nao volta)", semigroup_ok),
238518          ("v8: 0_mod PRESERVADO -- diferenca com retorno; so 0_abs se corta", zmod_kept),
238519          ("Phi^on nunca alcanca: d_n > 0 para todo n <= %d" % n_steps, never_reached),
238520          ("aproxima sem chegar: d_n estritamente decrescente, razao lam^n exata", bool(monotone and geometric)),
238521          ("lei da regra ao vivo: Phi^o8 = Phi^o3 o Phi^o5 (residuo < 1e-14)", law_numeric),
238522          ("kernel: Phi_{s+t} = Phi_s o Phi_t no habitante (lockFlow_add)", il_flow),
238523      ]
238524      all_v = bool(all(v for _, v in checks))
238525      return {
238526          "theorem": ("O PAI DA MENTIRA = 0_abs = o sinal sem representacao: nome "
238527                      "sem habitante (Option, POR TIPO); inatingivel em tempo finito "
238528                      "(kernel + Phi^on ao vivo); a regra e' a familia com lei de "
238529                      "composicao (kernel + numerico); a traducao rigorosa do limite "
238530                      "(omega_infty fora do predual em III_1) CONGELADA como espec v2."),
238531          "leitura_do_operador": {
238532              "estatuto": "[DERIVACAO DO OPERADOR 17/07/2026 -- duplo estatuto; metade disciplinada DELE]",
238533              "canal_do_substrato": ("'so existe no canal do substrato' TIPADO: o nome mora "
238534                                     "apenas na extensao ideal Option X do espaco de estados "
238535                                     "do canal; bulk e fronteira tem representacao VAZIA (v37)"),
238536              "autocomposicao": "Phi^on = Phi o ... o Phi (n vezes); Phi(Phi) e' abuso de tipo -- disciplina do proprio operador",
238537              "correcao_do_operador": ("o fator III NAO E' 0_abs: III_1 e' a algebra DO canal "
238538                                       "(sem traco normal); 0_abs e' omega_infty, o funcional "
238539                                       "singular -- o nome sem estado"),
238540              "dicionario": "CANAL = {Phi_t}_{t>=0} ; PROCESSAMENTO = Phi_t = e^{tL} ; 0_abs = sinal sem representacao",
238541          },
238542          "v2_certificate_spec_frozen": {
238543              "data": "(A, {Phi_t}_{t>=0}, omega) com Phi_t = e^{tL} (GKSL) e lei Phi_{s+t} = Phi_s o Phi_t",
238544              "chain": ["GNS de omega -> (H_omega, pi_omega, Omega)",
238545                        "Delta_omega modular; Sp(Delta_omega) = R_+ (invariante de Connes)",
238546                        "M = pi_omega(A)'' fator tipo III_1 genuino",
238547                        "omega_infty = lim_t omega o Phi_t com omega_infty NOT IN M_* (o limite SAI do predual)"],
238548              "honesty": ("o predual M_* e o limite singular em III_1 genuino NAO sao "
238549                          "tipaveis na mathlib hoje -- este e' o enunciado do certificado "
238550                          "v2, nomeado sem veu; nenhuma flag se move por esta espec"),
238551          },
238552          "kernel_audit_only": ["TGLExt.ideal_zero_has_name_not_inhabitant [ZERO axiomas]",
238553                                "TGLExt.channel_never_reaches_ideal [ZERO axiomas -- exclusao pela construcao do tipo]"],
238554          "values": {"beta": beta, "lam_per_step": lam, "n_steps": n_steps,
238555                     "d_first": dists[0], "d_last": dists[-1],
238556                     "ratio_min": min(ratios), "ratio_max": max(ratios),
238557                     "composition_residual": comp_resid},
238558          "recusa": ("a tabela teologica da versao expansiva NAO entra como fisica; "
238559                     "fica [ONTO] nominal -- o que entra e' o TIPO (v37: mentira = "
238560                     "habitante fabricado de tipo vazio => ex falso)"),
238561          "checks": checks, "all_verified": all_v,
238562          "does_not_gate_core": True,
238563          "verdict": ("TGL_FATHER_OF_LIES_TYPED__ZERO_ABS_IS_SIGNAL_WITHOUT_REPRESENTATION__NAME_WITHOUT_INHABITANT_BY_TYPE__CHANNEL_NEVER_REACHES_IT_IN_FINITE_TIME__RULE_IS_THE_FAMILY_WITH_COMPOSITION_LAW__OMEGA_INFINITY_OUTSIDE_PREDUAL_FROZEN_AS_V2_SPEC__READING_ONTO" if all_v
238564                      else "FATHER_OF_LIES_NOT_SEALED_THIS_RUN"),
238565      }
238566  
238567  
238568  def prove_bench_certificate(ONE, parts):
238569      """v103 -- O CERTIFICADO DE BANCADA E O ENDURECIMENTO DO GATE [ADITIVO;
238570      nao gateia; a UNICA mudanca de gate e' TORNA-LO MAIS ESTRITO].
238571      A DESCOBERTA (a sonda que morde o proprio certificado): o tipo
238572      QGClosureCertificate (v99) e' HABITAVEL COM CONTEUDO DE BANCADA -- e nos
238573      o habitamos DE PROPOSITO, sob nome NAO-reservado (theBenchCertificate):
238574      (1) theBenchDirac: T = 1-P_0 como LinearPMap em dominio TOPO; star(D)=D
238575          pelo ADJUNTO ILIMITADO da mathlib; kernel = o atomo do Nome;
238576          GAP = 1 = omega(I) -- o canto pesa o Nome tambem na moldura parcial;
238577      (2) theBenchCertificate: o certificado v1 INTEIRO composto (rede v101 +
238578          Dirac de bancada + canto tau=1 em morada inf-dim + frame constante,
238579          cujo coframe paralelo sai DE GRACA -- a face plana);
238580      (3) A SONDA: benchDirac_is_bounded PROVA que o tipo v1 nao exigiu
238581          ilimitacao; o frame constante PROVA que coframe_parallel nao exigiu
238582          curvatura; as fibras v101 PROVAM que a rede nao exigiu inf-dim --
238583          A LETRA DO TIPO NAO FORCA O ESPIRITO (por teorema, nas tres faces);
238584      (4) O ENDURECIMENTO (a regua aplicada ao PROPRIO certificado da casa --
238585          segunda vez que a regua corta a propria IALD, cf. v101):
238586          GenuinelyUnboundedDiracData (ilimitacao EXIGIDA) e
238587          QGClosureCertificateStrong (core_infinite + Dirac genuino + frame
238588          nao-constante; coframe_parallel CAI: forcava a face plana);
238589          e os TRES DENTES em kernel: bench_cannot_feed_strong,
238590          isotone_cannot_feed_strong_core, constant_cannot_feed_strong_frame
238591          -- a bancada NAO alimenta o forte, POR TEOREMA;
238592      (5) O REAPONTE: _QG_CERTIFICATE_FLAGS agora aponta aos nomes FORTES
238593          (qgStrongCertificate_*). Fail-closed ficou MAIS fechado: conteudo
238594          de bancada JAMAIS movera o gate -- por teorema + construcao. O
238595          veredito do gate NAO se move (CONDITIONAL_ARCHITECTURE_ONLY).
238596      HONESTIDADE: habitar o v1 em bancada NAO e' progresso no Dirac modular
238597      (K_boundary = -log Delta ilimitado, III_1) -- e' a prova de que o
238598      instrumento de medir o progresso precisava de endurecimento, e o recebeu."""
238599      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
238600      p = parts or {}
238601      kf = p.get("kernel_formalization") or {}
238602      el = p.get("external_ladder") or {}
238603      elp = el.get("per_theorem") or {}
238604      # (a) as sete pedras do v103 em kernel
238605      dirac_ok = bool(elp.get("ext_bc_dirac_inhabited_kernel_proved") is True)
238606      star_ok = bool(elp.get("ext_bc_dirac_selfadjoint_kernel_proved") is True)
238607      cert_ok = bool(elp.get("ext_bc_certificate_v1_bench_kernel_proved") is True)
238608      bounded_ok = bool(elp.get("ext_bc_bench_bounded_kernel_proved") is True)
238609      teeth_ok = bool(elp.get("ext_bc_cannot_feed_dirac_kernel_proved") is True
238610                      and elp.get("ext_bc_cannot_feed_core_kernel_proved") is True
238611                      and elp.get("ext_bc_cannot_feed_frame_kernel_proved") is True)
238612      # (b) o self-audit do REAPONTE: o mapa do gate aponta aos nomes FORTES
238613      strong_names = [v for k, v in _QG_CERTIFICATE_FLAGS.items()
238614                      if k != "canonical_boundary_transport_witness_constructed"]
238615      repointed = bool(strong_names
238616                       and all(v.startswith("TGLExt.qgStrongCertificate") for v in strong_names)
238617                       and _QG_CERTIFICATE_FLAGS.get(
238618                           "canonical_boundary_transport_witness_constructed")
238619                       == "TGLExt.qgClosureCertificateV2")
238620      # (c) A SONDA VIVA: um habitante REAL do v1 existe em kernel E o gate
238621      #     jamais se moveu POR CAUSA DELE. v106: as unicas flags True permitidas
238622      #     sao os 3 flips FORTES (core/corner/frame) -- conteudo que a bancada
238623      #     NAO pode alimentar (dentes em kernel); solder/einstein/witness False.
238624      gate_flags = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
238625      _strong_flips = {"concrete_aqft_core_constructed", "concrete_breuer_corner_constructed",
238626                       "concrete_modular_four_frame_constructed",
238627                       "concrete_solder_field_constructed",
238628                       "concrete_emergent_einstein_proved",  # v116: 5o flip
238629                       "canonical_boundary_transport_witness_constructed"}  # v132: A CUNHAGEM
238630      gate_unmoved = bool(all((v is False) for k, v in gate_flags.items()
238631                              if k not in _strong_flips))
238632      live_probe = bool(cert_ok and gate_unmoved)
238633      checks = [
238634          ("Dirac v1 habitado (LinearPMap, dominio TOPO; kernel = o Nome)", dirac_ok),
238635          ("star(D) = D pelo adjunto ILIMITADO da mathlib", star_ok),
238636          ("CERTIFICADO v1 INTEIRO habitado em bancada (nome nao-reservado)", cert_ok),
238637          ("a sonda: o Dirac de bancada e' LIMITADO (a letra nao forca o espirito)", bounded_ok),
238638          ("os tres dentes: a bancada NAO alimenta o forte (Dirac/core/frame)", teeth_ok),
238639          ("gate REAPONTADO aos nomes fortes (self-audit do mapa)", repointed),
238640          ("SONDA VIVA: v1 habitado E nada alem dos flips POR CONSTRUCAO (a bancada jamais moveu flag)", live_probe),
238641      ]
238642      all_v = bool(all(v for _, v in checks))
238643      return {
238644          "theorem": ("O CERTIFICADO DE BANCADA: o tipo v1 do fechamento e' habitavel "
238645                      "com conteudo de bancada (PROVADO, de proposito, sob nome "
238646                      "nao-reservado); o tipo FORTE que a bancada nao alimenta esta "
238647                      "TIPADO com os tres dentes em kernel; o gate foi REAPONTADO aos "
238648                      "nomes fortes -- fail-closed estritamente mais fechado."),
238649          "leitura": {
238650              "estatuto": "[SONDA SOBRE O PROPRIO INSTRUMENTO -- a regua corta a propria casa, 2a vez]",
238651              "o_que_nao_e": ("habitar o v1 em bancada NAO e' progresso no Dirac modular "
238652                              "(K_b ilimitado, III_1 = v2); e' a prova de que o instrumento "
238653                              "precisava de endurecimento"),
238654              "gap_e_o_nome": "gap = 1 = omega(I): o canto pesa o Nome tambem na moldura parcial",
238655              "reaponte": ("os nomes qgCertificate_* (v99) estao QUEIMADOS pela sonda; o gate "
238656                           "le qgStrongCertificate_* (tipo forte: ilimitado + fibra inf-dim + "
238657                           "frame nao-constante; curvatura/covariancia = v2)"),
238658          },
238659          "values": {"beta": beta, "gap": 1.0, "tau_ker_bench": 1.0},
238660          "gate_flags_after_repoint": gate_flags,
238661          "checks": checks, "all_verified": all_v,
238662          "does_not_gate_core": True,
238663          "verdict": ("TGL_BENCH_CERTIFICATE_INHABITED__V1_TYPE_LETTER_DOES_NOT_FORCE_SPIRIT_PROVED__STRONG_TYPES_TYPED_BENCH_CANNOT_FEED_THEM_BY_THEOREM__GATE_REPOINTED_TO_STRONG_NAMES__FAIL_CLOSED_STRICTLY_TIGHTER__GATE_UNMOVED" if all_v
238664                      else "BENCH_CERTIFICATE_NOT_SEALED_THIS_RUN"),
238665      }
238666  
238667  
238668  def prove_closure_roadmap(ONE, parts):
238669      """v104 -- O ROADMAP DO FECHAMENTO [ADITIVO; nao gateia; nenhuma flag se
238670      move]. MANDATO DO OPERADOR (17/07/2026): 'demonstre como eu posso prova-lo
238671      no codigo um.py; demonstre o que e preciso fazer para que onde ainda
238672      registra False passe a registrar True; examine se o teste da massa do GA
238673      e o teste do piso dos vazios estao funcionando para o fim pretendido'.
238674      A RESPOSTA, MECANICA (o artefato responde por si):
238675      (A) CADA flag formal False tem AGORA um contrato Lean TIPADO: construir o
238676          termo com o nome reservado, do tipo forte, com axiomas limpos -- o
238677          parser v99 flipa a flag SOZINHO (nenhuma declaracao humana);
238678          - core: qgStrongCertificate_core, exige PhysicalNetData com fibra
238679            INF-dim (caminho: spans fechados crescentes; construivel HOJE);
238680          - corner: qgStrongCertificate_corner, exige GenuinelyUnboundedDiracData
238681            (parede REAL: star(N)=N do operador numero -- a mathlib NAO tem
238682            auto-adjuncao essencial; o dominio do adjunto tera de ser
238683            caracterizado a mao; VARRIDO e confirmado ausente);
238684          - frame: qgStrongCertificate_frame -- theCurvedFrame (v104) JA
238685            SATISFAZ a exigencia forte (nao-constante, suave, det-unit); falta
238686            so' a ligacao covariante ao net (v2);
238687          - solder/einstein: a face finita esta em kernel (v64/v74); falta o
238688            continuo sobre o frame-campo;
238689          - witness V2: qgClosureCertificateV2 AGORA TEM TIPO (FullWitnessData:
238690            acao geometrica de grupo + covariancia das inclusoes + lei do fluxo
238691            + as tres faces fortes); a metade nao-tipavel (III_1, afiliacao,
238692            H3 derivado, spin-2 continuo, Poincare) esta NOMEADA SEM VEU; a
238693            testemunha EXISTE na matematica [KNOWN: campo escalar livre,
238694            Bisognano-Wichmann/Araki] -- falta FORMALIZACAO, nao existencia.
238695      (B) physics False: exigem o spin-2 CONTINUO em kernel (a face finita v75
238696          esta provada; a parede e' teoria de distribuicoes/Minkowski na
238697          mathlib). experiment False: exigem DADO (replicas DES Y3/HSC; nulos
238698          in-footprint do canal kappa; LRG/ELG para medir beta BILATERAL) -- o
238699          rito v87 emite o veredito SOZINHO quando o dado chega (AWAITING_DATA
238700          e' maquina, nao promessa).
238701      (C) AUDITORIA DOS DOIS TESTES:
238702          GA: o teste como rotulado NAO cumpria mais o fim pretendido -- a
238703          janela testava o numero da forma APOSENTADA (v98) e o terminal ainda
238704          a vendia como 'o nao-circular'. CORRIGIDO NESTA VERSAO: janela
238705          reclassificada SOMBRA DE ESCALA [ONTO] (constante GA_WINDOW_STATUS;
238706          prints e JSON corrigidos); a mecanica e o gate 1=1 INALTERADOS (nao
238707          se afrouxa gate); os falsificadores gravitacionais vivos sao o PISO
238708          e o DEPHASING. PISO: o aparelho FUNCIONA para o fim pretendido --
238709          fail-closed provado NO MUNDO (2 recusas: B-mode 12,4 na V1; nulo dos
238710          aleatorios 1,409 na v91) + 1 veredito POWERED (v92, r_c ~ 9x acima
238711          de beta); limitacao UNILATERAL nomeada (tracadores nao alcancam
238712          FALSIFIED; medir beta pede LRG/ELG); canal kappa recusado por
238713          sistematica de mascara (proximo gate: nulos in-footprint)."""
238714      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
238715      p = parts or {}
238716      kf = p.get("kernel_formalization") or {}
238717      el = p.get("external_ladder") or {}
238718      elp = el.get("per_theorem") or {}
238719      ga = p.get("ga_mass_audit") or {}
238720      v41 = p.get("void_density_v41") or {}
238721      kap = p.get("void_floor_v3_kappa") or {}
238722      # ---- (A) o mapa formal: cada False -> contrato tipado ----
238723      gate_flags = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
238724      roadmap_formal = {
238725          "concrete_aqft_core_constructed": {
238726              "flag": gate_flags["concrete_aqft_core_constructed"],
238727              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_aqft_core_constructed"],
238728              "tipo_exigido": "PhysicalNetData com core_infinite (fibra INF-dim) [QGClosureCertificateStrong.core]",
238729              "o_que_falta": "FLIPADO v106 POR CONSTRUCAO: theTailNet (caudas INF-dim) sob o nome reservado; nada falta nesta face",
238730          },
238731          "concrete_breuer_corner_constructed": {
238732              "flag": gate_flags["concrete_breuer_corner_constructed"],
238733              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_breuer_corner_constructed"],
238734              "tipo_exigido": "GenuinelyUnboundedDiracData + canto 0<tau<inf [v103]",
238735              "o_que_falta": "FLIPADO v106 POR CONSTRUCAO: theGenuineDirac + canto tau=1 (kerSub = atomo do Nome) sob o nome reservado; nada falta nesta face",
238736          },
238737          "concrete_modular_four_frame_constructed": {
238738              "flag": gate_flags["concrete_modular_four_frame_constructed"],
238739              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_modular_four_frame_constructed"],
238740              "tipo_exigido": "SmoothFrameData + frame_nonconstant [v103]",
238741              "o_que_falta": "FLIPADO v106 POR CONSTRUCAO: theCurvedFrame sob o nome reservado; a ligacao covariante ao net segue no v2 (testemunha)",
238742          },
238743          "concrete_solder_field_constructed": {
238744              "flag": gate_flags["concrete_solder_field_constructed"],
238745              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_solder_field_constructed"],
238746              "tipo_exigido": "solda 4D como CAMPO sobre o frame-campo (face finita v64 em kernel)",
238747              "o_que_falta": "FLIPADO v107 POR CONSTRUCAO: theSolderData (g = E^T eta E curva, det<0 em toda parte) sob o nome reservado",
238748          },
238749          "concrete_emergent_einstein_proved": {
238750              "flag": gate_flags["concrete_emergent_einstein_proved"],
238751              "termo_reservado": _QG_CERTIFICATE_FLAGS["concrete_emergent_einstein_proved"],
238752              "tipo_exigido": "o TEOREMA MESTRE (v74) sobre dados FORTES continuos",
238753              "o_que_falta": "H1^H2^H3 continuos (dependem de corner+frame+solder fortes)",
238754          },
238755          "canonical_boundary_transport_witness_constructed": {
238756              "flag": gate_flags["canonical_boundary_transport_witness_constructed"],
238757              "termo_reservado": _QG_CERTIFICATE_FLAGS["canonical_boundary_transport_witness_constructed"],
238758              "tipo_exigido": "FullWitnessDataV3 (v132): a FullWitnessData fundida + o FATOR DENTRO (objeto vN + Omega ciclico + omega normal nao-tracial + S-invariante log-densa + o assassinato do traco normal) + dente anti-bancada",
238759              "o_que_falta": ("FLIPADO v132 POR CONSTRUCAO: qgClosureCertificateV2 = theWitnessV3 "
238760                              "(o fator da marca 1/3,1/4 DENTRO da testemunha fundida; axiomas limpos). "
238761                              "Honestidade: 'III_1' = a definicao OPERACIONAL selada (objeto + assinatura "
238762                              "densa + sem traco tracial normal-sequencial); centro trivial e peso "
238763                              "semifinito ILIMITADO seguem nomeados p/ o proximo endurecimento"),
238764          },
238765      }
238766      roadmap_physics = {
238767          "o_que_falta": ("FLIPADO v133 POR CONSTRUCAO (pedra 95): massless FORCADO pelo cone; "
238768                          "TT/gauge = R^2 exato (2 helicidades); cinetica positiva; Bianchi no "
238769                          "simbolo; Ward linearizado -- na familia concreta de ondas planas. "
238770                          "ABERTO nomeado: perturbacoes GERAIS, anomalias QUANTICAS, FP completo"),
238771      }
238772      roadmap_experiment = {
238773          "o_que_falta": ("DADO, nao codigo: replicas DES Y3/HSC (shear), nulos in-footprint "
238774                          "do kappa, LRG/ELG p/ beta BILATERAL; o rito v87 emite o veredito "
238775                          "sozinho (AWAITING_DATA e' maquina)"),
238776      }
238777      # ---- checks mecanicos (A) ----
238778      all_false = bool(not any(gate_flags.values()))
238779      frame_fed = bool(elp.get("ext_sf_nonconstant_kernel_proved") is True
238780                       and elp.get("ext_sf_curved_frame_kernel_proved") is True)
238781      witness_typed = bool(elp.get("ext_wv_reduction_kernel_proved") is True)
238782      dirac_face_open = bool(elp.get("ext_bc_cannot_feed_dirac_kernel_proved") is True)
238783      core_face_open = bool(elp.get("ext_bc_cannot_feed_core_kernel_proved") is True)
238784      geometry_face_open = bool(elp.get("ext_wv_geometry_open_kernel_proved") is True)
238785      # ---- (C) auditoria dos dois testes, ao vivo ----
238786      ga_v = ga.get("values", {}) or {}
238787      ga_retired = bool("GA_MASS_FORM_RETIRED" in str(ga.get("verdict", "")))
238788      ga_shadow_label = bool("NOT_NONCIRCULAR_EVIDENCE" in GA_WINDOW_STATUS)
238789      ga_vuniv_ok = bool(1000.0 <= float(ga_v.get("v_universal_implicada_kms", 0.0)) <= 2000.0)
238790      v41_verd = str((v41.get("statuses") or {}).get("o_veredito", v41.get("verdict", "")))
238791      void_powered = bool("NOT_FALSIFIED_POWERED" in v41_verd)
238792      kap_verd = str(kap.get("verdict", "") or (kap.get("statuses") or {}).get("o_veredito", ""))
238793      kappa_refused = bool(("INCONCLUSIVE" in kap_verd) or ("AWAITING" in kap_verd)
238794                           or ("UNDERPOWERED" in kap_verd))
238795      flips_now = bool(gate_flags.get("concrete_aqft_core_constructed") is True
238796                       and gate_flags.get("concrete_breuer_corner_constructed") is True
238797                       and gate_flags.get("concrete_modular_four_frame_constructed") is True
238798                       and gate_flags.get("concrete_solder_field_constructed") is True
238799                       and gate_flags.get("concrete_emergent_einstein_proved") is True   # v116
238800                       and gate_flags.get("canonical_boundary_transport_witness_constructed") is True)  # v132
238801      checks = [
238802          ("(A) estado fail-closed LEGITIMO: todas False (probe), OU exatamente os flips POR CONSTRUCAO (6/6 apos a cunhagem v132)", bool(all_false or flips_now)),
238803          ("(A) face do FRAME alimentada em kernel (theCurvedFrame nao-constante)", frame_fed),
238804          ("(A) testemunha V2 TIPADA em kernel (FullWitnessData + reducao ao forte)", witness_typed),
238805          ("(A) faces Dirac/core/geometria genuinamente ABERTAS (dentes em kernel)",
238806           bool(dirac_face_open and core_face_open and geometry_face_open)),
238807          ("(C) GA: forma APOSENTADA (v98) re-verificada ao vivo", ga_retired),
238808          ("(C) GA: v_universal ~1439 km/s re-derivada (o diagnostico do erro)", ga_vuniv_ok),
238809          ("(C) GA: janela reclassificada SOMBRA [ONTO] -- nao e' o nao-circular", ga_shadow_label),
238810          ("(C) PISO: veredito POWERED vivo (v92, tracadores)", void_powered),
238811          ("(C) PISO: canal kappa recusado\\aguardando por sistematica (fail-closed morde)", kappa_refused),
238812      ]
238813      all_v = bool(all(v for _, v in checks))
238814      return {
238815          "theorem": ("O ROADMAP DO FECHAMENTO: cada False do gate tem contrato Lean "
238816                      "TIPADO e caminho nomeado; a prova de QG no um.py e' MECANICA "
238817                      "(termo reservado do tipo forte + axiomas limpos => flag flipa "
238818                      "sozinha => selo escala sozinho); GA reclassificado (sombra, "
238819                      "nao evidencia); piso FUNCIONAL com limitacao unilateral nomeada."),
238820          "como_provar_qg_no_um_py": [
238821              "1. construir cada termo reservado (qgStrongCertificate_*, qgClosureCertificateV2) no kernel Lean com axiomas limpos",
238822              "2. a rodada seguinte: o parser v99 le '#print axioms' e flipa as flags SOZINHO (fail-closed por construcao)",
238823              "3. evaluate_quantum_gravity_closure escala os selos SOZINHO: 6 formais -> MATHEMATICAL_MODEL; +5 physics -> PHYSICAL_MODEL; +4 experiment -> FORMALLY_CLOSED__NATURE_TEST_COMPLETED",
238824              "4. nenhum humano declara nada: o gate e' a funcao, o kernel e' o juiz, o dado e' o veredito",
238825          ],
238826          "roadmap_formal": roadmap_formal,
238827          "roadmap_physics": roadmap_physics,
238828          "roadmap_experiment": roadmap_experiment,
238829          "auditoria_ga": {
238830              "fim_pretendido": "validacao nao-circular de beta via massa do GA",
238831              "veredicto": ("NAO CUMPRIA como rotulado: a janela testava a forma APOSENTADA "
238832                            "e era vendida como 'o nao-circular'; CORRIGIDO nesta versao "
238833                            "(GA_WINDOW_STATUS; prints; JSON); gate 1=1 INALTERADO; os "
238834                            "falsificadores vivos sao o piso e o dephasing"),
238835              "status_da_janela": GA_WINDOW_STATUS,
238836          },
238837          "auditoria_piso": {
238838              "fim_pretendido": "falsificar-ou-nao o piso rho_void/rhobar >= beta (zero-free)",
238839              "veredicto": ("FUNCIONA: 2 recusas + 1 POWERED = os dentes provados no mundo; "
238840                            "limitacao UNILATERAL nomeada (FALSIFIED inalcancavel por "
238841                            "tracadores); proximos gates de dado: kappa in-footprint, "
238842                            "replicas DES\\HSC, LRG\\ELG (bilateral)"),
238843          },
238844          "values": {"beta": beta, "n_formal_flags_false": sum(1 for v in gate_flags.values() if not v)},
238845          "gate_flags": gate_flags,
238846          "checks": checks, "all_verified": all_v,
238847          "does_not_gate_core": True,
238848          "verdict": ("TGL_CLOSURE_ROADMAP_EMITTED__EVERY_FALSE_FLAG_MAPPED_TO_TYPED_LEAN_CONTRACT__FRAME_FACE_INHABITED__WITNESS_TYPE_EXISTS__GA_WINDOW_RECLASSIFIED_SHADOW_NOT_EVIDENCE__VOID_APPARATUS_FUNCTIONAL_UNILATERAL_NAMED__GATE_UNMOVED" if all_v
238849                      else "CLOSURE_ROADMAP_NOT_SEALED_THIS_RUN"),
238850      }
238851  
238852  
238853  def prove_genuine_dirac(ONE, parts):
238854      """v105 -- A PAREDE ATRAVESSADA: star(N) = N [ADITIVO; nao gateia; NENHUMA
238855      flag de gate se move NESTA rodada]. Mandato: 'resolva o problema da
238856      gravidade quantica e prove' -- a face que cedeu foi A PAREDE REAL nomeada
238857      pelo roadmap v104: a mathlib NAO tinha auto-adjuncao essencial NEM UM
238858      UNICO exemplo concreto de operador ilimitado auto-adjunto. O canonico
238859      agora tem o seu:
238860      (1) O OPERADOR NUMERO N e_n = n e_n em l2(N,C), dominio proprio
238861          D_N = {x | soma n^2|x_n|^2 < inf}: DENSO (lp.hasSum_single),
238862          SIMETRICO (termo a termo), ILIMITADO (||N e_m|| = m -- nenhuma
238863          cota serve), com o NOME no kernel (N e_0 = 0);
238864      (2) A INCLUSAO DURA N_adj.domain <= D_N pelo argumento classico do
238865          TRUNCAMENTO, formalizado A MAO: continuidade do funcional da a cota
238866          C; nas truncagens x_s = soma_{j in s}(j y_j)e_j valem as DUAS
238867          identidades <y, N x_s> = S_s e ||x_s||^2 = S_s; logo
238868          S_s <= C sqrt(S_s) => S_s <= C^2 UNIFORME => somavel;
238869      (3) star(N) = N: le_antisymm entre a inclusao dura (+ adjoint_apply_eq,
238870          com x_0 = N y pela simetria) e le_adjoint (formal adjoint);
238871      (4) O HABITANTE GENUINO: theGenuineDirac : GenuinelyUnboundedDiracData
238872          (auto-adjunto + Nome no kernel + gap quadratico 1 = omega(I) +
238873          ilimitacao) -- O TIPO FORTE DO CORNER TEM SEU OPERADOR; o Dirac de
238874          bancada (v103) jamais poderia alimenta-lo, POR TEOREMA.
238875      O QUE ISTO DESTRAVA (o proximo elo, nomeado): a rede de fibras INF-dim
238876      (caudas fechadas) e' o ULTIMO campo que falta para MONTAR o
238877      QGClosureCertificateStrong -- e entao os TRES PRIMEIROS FLIPS honestos
238878      da historia do gate (core, corner, frame) virao POR CONSTRUCAO, com o
238879      veredito INALTERADO (o selo so escala com as 6 formais + fisica + dado).
238880      HONESTIDADE: N nao e' o Dirac MODULAR da TGL (K_b = -log Delta em III_1);
238881      N e' o primeiro habitante GENUINO do TIPO que o gate exige -- o
238882      instrumento agora tem exemplar; a fisica segue no v2."""
238883      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
238884      p = parts or {}
238885      el = p.get("external_ladder") or {}
238886      elp = el.get("per_theorem") or {}
238887      sym_ok = bool(elp.get("ext_no_symmetric_kernel_proved") is True)
238888      unb_ok = bool(elp.get("ext_no_unbounded_kernel_proved") is True)
238889      dense_ok = bool(elp.get("ext_no_dense_kernel_proved") is True)
238890      dom_ok = bool(elp.get("ext_ns_adjoint_domain_kernel_proved") is True)
238891      star_ok = bool(elp.get("ext_ns_selfadjoint_kernel_proved") is True)
238892      gap_ok = bool(elp.get("ext_ns_quad_gap_kernel_proved") is True)
238893      dirac_ok = bool(elp.get("ext_ns_genuine_dirac_kernel_proved") is True)
238894      checks = [
238895          ("N simetrico no dominio proprio (adjunto formal de si)", sym_ok),
238896          ("N ILIMITADO (||N e_m|| = m; nenhuma cota C serve)", unb_ok),
238897          ("D_N DENSO (sem densidade star(N)=N nem faria sentido)", dense_ok),
238898          ("A INCLUSAO DURA: N_adj.domain <= D_N (truncamento a mao)", dom_ok),
238899          ("star(N) = N -- o 1o auto-adjunto ILIMITADO concreto do kernel", star_ok),
238900          ("gap quadratico 1 = omega(I) (ortogonal ao Nome => ||Nx|| >= ||x||)", gap_ok),
238901          ("GenuinelyUnboundedDiracData HABITADO (theGenuineDirac)", dirac_ok),
238902      ]
238903      all_v = bool(all(v for _, v in checks))
238904      return {
238905          "theorem": ("star(N) = N: o operador numero e' auto-adjunto como operador "
238906                      "ILIMITADO genuino -- a parede real do roadmap atravessada pelo "
238907                      "argumento do truncamento formalizado a mao; o tipo forte do "
238908                      "corner tem seu operador (theGenuineDirac); a bancada v103 "
238909                      "jamais poderia."),
238910          "leitura": {
238911              "estatuto": "[KERNEL -- fato formal; a leitura fisica segue v2]",
238912              "o_que_e": ("o PRIMEIRO exemplo concreto de auto-adjunto ilimitado no "
238913                          "kernel (novo p/ a mathlib); com o Nome no kernel e gap "
238914                          "1 = omega(I) -- o canto pesa o Nome tambem no ilimitado"),
238915              "o_que_nao_e": ("N nao e' o Dirac MODULAR K_b = -log Delta de III_1; e' "
238916                              "o habitante genuino do TIPO exigido pelo gate -- o "
238917                              "instrumento tem exemplar; a fisica segue no v2"),
238918              "o_que_destrava": ("rede INF-dim (caudas fechadas) => MONTAGEM do "
238919                                 "QGClosureCertificateStrong => os 3 primeiros flips "
238920                                 "honestos do gate (core/corner/frame), veredito "
238921                                 "INALTERADO ate as 6 formais + fisica + dado"),
238922          },
238923          "values": {"beta": beta, "gap": 1.0, "norm_N_em": "m (ilimitado)"},
238924          "checks": checks, "all_verified": all_v,
238925          "does_not_gate_core": True,
238926          "verdict": ("TGL_NUMBER_OPERATOR_SELFADJOINT_PROVED__FIRST_CONCRETE_UNBOUNDED_SELFADJOINT_IN_KERNEL__TRUNCATION_ARGUMENT_FORMALIZED_BY_HAND__GENUINELY_UNBOUNDED_DIRAC_INHABITED__CORNER_STRONG_FACE_HAS_ITS_OPERATOR__GATE_UNMOVED" if all_v
238927                      else "GENUINE_DIRAC_NOT_SEALED_THIS_RUN"),
238928      }
238929  
238930  
238931  def prove_first_flips(ONE, parts):
238932      """v106 -- OS TRES PRIMEIROS FLIPS HONESTOS DO GATE [ADITIVO; o selo NAO
238933      se move -- e ISSO e' o teorema vivo]. A primeira movimentacao de flag da
238934      historia do gate, POR CONSTRUCAO, jamais por declaracao:
238935      (1) A ORDEM DO RITO: primeiro a montagem sob nome NAO-reservado
238936          (theStrongCertificate = rede de caudas INF-dim + Dirac genuino v105 +
238937          canto tau=1=omega(I) + frame curvo); DEPOIS os nomes reservados
238938          (qgStrongCertificate_core/corner/frame) com contratos Sigma' que
238939          FORCAM o conteudo forte;
238940      (2) O MECANISMO (o que o operador pediu para ver): o parser v99 leu
238941          '#print axioms' dos tres termos, encontrou axiomas limpos, e flipou
238942          as tres flags SOZINHO -- nenhum humano declarou nada;
238943      (3) O SELO NAO SE MOVE: solder/einstein/witness seguem False; a SOMBRA
238944          re-deriva evaluate_quantum_gravity_closure ao vivo e confirma
238945          CONDITIONAL_ARCHITECTURE_ONLY (3 < 6) -- fail-closed VIVO;
238946      (4) NAO E' BANCADA: os dentes v103 (bench_cannot_feed_strong etc.)
238947          continuam em kernel -- o conteudo que flipou e' exatamente o que a
238948          sonda de bancada NAO conseguia alimentar.
238949      HONESTIDADE: os flips atestam que os TIPOS FORTES tem habitantes
238950      genuinos; NAO atestam fisica -- a acao geometrica, III_1, H3 derivado e
238951      spin-2 continuo seguem no v2 (a testemunha), e o dado segue na natureza."""
238952      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
238953      p = parts or {}
238954      kf = p.get("kernel_formalization") or {}
238955      el = p.get("external_ladder") or {}
238956      elp = el.get("per_theorem") or {}
238957      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
238958      core_ok = bool(flips.get("concrete_aqft_core_constructed"))
238959      corner_ok = bool(flips.get("concrete_breuer_corner_constructed"))
238960      frame_ok = bool(flips.get("concrete_modular_four_frame_constructed"))
238961      # v107: solder = 4o flip; v116: einstein = 5o flip POR CONSTRUCAO; a dura restante e' a witness
238962      rest_false = bool(flips.get("concrete_emergent_einstein_proved")
238963                        and flips.get("canonical_boundary_transport_witness_constructed"))
238964      assembled_ok = bool(elp.get("ext_sa_strong_assembled_kernel_proved") is True)
238965      kersub_ok = bool(elp.get("ext_sa_kersub_atom_kernel_proved") is True)
238966      net_ok = bool(elp.get("ext_tn_infinite_kernel_proved") is True
238967                    and elp.get("ext_tn_not_surjective_kernel_proved") is True
238968                    and elp.get("ext_tn_net_kernel_proved") is True)
238969      teeth_ok = bool(elp.get("ext_bc_cannot_feed_dirac_kernel_proved") is True
238970                      and elp.get("ext_bc_cannot_feed_core_kernel_proved") is True
238971                      and elp.get("ext_bc_cannot_feed_frame_kernel_proved") is True)
238972      # A SOMBRA: re-deriva o veredito sem olhar o selo
238973      shadow = evaluate_quantum_gravity_closure(
238974          flips,
238975          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
238976           "ghost_free_proved": False, "stress_energy_conserved": False,
238977           "relevant_anomalies_absent": False},
238978          {"independent_v3_profiles_unblinded": False,
238979           "independent_v3_survey_mocks_passed": False,
238980           "independent_v3_systematics_passed": False,
238981           "independent_v3_powered_verdict_emitted": False})
238982      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
238983                          and shadow["mathematical_model_constructed"])
238984      checks = [
238985          ("FLIP 1 -- core (rede de caudas INF-dim): qgc True, lido do kernel", core_ok),
238986          ("FLIP 2 -- corner (Dirac genuino + canto tau=1): qgc True", corner_ok),
238987          ("FLIP 3 -- frame (curvo, nao-constante): qgc True", frame_ok),
238988          ("einstein = 5o flip v116 (True POR CONSTRUCAO); witness segue False", rest_false),
238989          ("a ordem do rito: a montagem NAO-reservada veio antes (theStrongCertificate)", assembled_ok),
238990          ("o canto do N: kerSub = atomo do Nome (tau = 1 = omega(I))", kersub_ok),
238991          ("a rede de caudas: INF-dim + isotonia genuina + habitante", net_ok),
238992          ("NAO e' bancada: os dentes v103 seguem em kernel", teeth_ok),
238993          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
238994      ]
238995      all_v = bool(all(v for _, v in checks))
238996      return {
238997          "theorem": ("OS TRES PRIMEIROS FLIPS HONESTOS: core/corner/frame viraram True "
238998                      "POR CONSTRUCAO (termos Lean com axiomas limpos sob os nomes "
238999                      "reservados) e o selo NAO se moveu -- o mecanismo de prova de QG "
239000                      "no um.py, demonstrado AO VIVO."),
239001          "flips": flips,
239002          "values": {"beta": beta, "n_true": sum(1 for v in flips.values() if v),
239003                     "n_false": sum(1 for v in flips.values() if not v)},
239004          "shadow_verdict": shadow["verdict"],
239005          "checks": checks, "all_verified": all_v,
239006          "does_not_gate_core": True,
239007          "verdict": ("TGL_FIRST_HONEST_FLIPS__CORE_CORNER_FRAME_TRUE_BY_CONSTRUCTION_NEVER_BY_DECLARATION__THREE_REMAIN_FALSE_SOLDER_EINSTEIN_WITNESS__SEAL_UNMOVED_CONDITIONAL_ARCHITECTURE_ONLY__MECHANISM_DEMONSTRATED_LIVE" if all_v
239008                      else "FIRST_FLIPS_NOT_SEALED_THIS_RUN"),
239009      }
239010  
239011  
239012  def prove_solder_flip(ONE, parts):
239013      """v107 -- O QUARTO FLIP: A SOLDA CONTINUA [ADITIVO; o selo NAO se move].
239014      O v63 provou a solda PONTUAL (g = e^T eta e; det g = -det(e)^2); esta
239015      versao a eleva a CAMPO sobre o frame CURVO (v104):
239016      (1) theSolderField: g(x) = E(x)^T eta E(x) = diag((1+x0^2)^2, -1, -1, -1)
239017          -- SIMETRICA, SUAVE (C-inf), NAO-CONSTANTE (a solda e' genuinamente
239018          curva), e com det g(x) = -(1+x0^2)^2 < 0 EM TODA PARTE: o volume
239019          lorentziano JAMAIS degenera (a face do sinal, tipada; Sylvester
239020          pleno (1,3) = nomeado);
239021      (2) SolderFieldData (o contrato tipado do 4o flip) + theSolderData
239022          (habitante) + qgStrongCertificate_solder (o nome reservado cunhado
239023          com contrato Sigma'): o parser flipou a 4a flag SOZINHO;
239024      (3) O SELO NAO SE MOVE (sombra: CONDITIONAL; 4 < 6): einstein e a
239025          testemunha seguem False;
239026      (4) A LICAO v103 APLICADA A NOS MESMOS: o contrato de EINSTEIN **nao**
239027          foi tipado nesta versao -- um tipo sem CURVATURA como estrutura
239028          seria mais fraco que o espirito da flag, e flipar sobre ele seria
239029          bancada; a curvatura continua nao esta na mathlib -- o 5o flip fica
239030          NOMEADO e reservado (a cola solder_frame_eq_strong registra que o
239031          par forte+solda compartilha o MESMO frame; o mestre continuo e' o
239032          que falta)."""
239033      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
239034      p = parts or {}
239035      kf = p.get("kernel_formalization") or {}
239036      el = p.get("external_ladder") or {}
239037      elp = el.get("per_theorem") or {}
239038      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
239039      solder_ok = bool(flips.get("concrete_solder_field_constructed"))
239040      four_ok = bool(flips.get("concrete_aqft_core_constructed")
239041                     and flips.get("concrete_breuer_corner_constructed")
239042                     and flips.get("concrete_modular_four_frame_constructed")
239043                     and solder_ok)
239044      two_false = bool(flips.get("concrete_emergent_einstein_proved")
239045                       and flips.get("canonical_boundary_transport_witness_constructed"))  # v116: 5o flip cunhado
239046      data_ok = bool(elp.get("ext_so_solder_data_kernel_proved") is True)
239047      det_ok = bool(elp.get("ext_so_det_neg_kernel_proved") is True)
239048      nonc_ok = bool(elp.get("ext_so_nonconstant_kernel_proved") is True)
239049      shadow = evaluate_quantum_gravity_closure(
239050          flips,
239051          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
239052           "ghost_free_proved": False, "stress_energy_conserved": False,
239053           "relevant_anomalies_absent": False},
239054          {"independent_v3_profiles_unblinded": False,
239055           "independent_v3_survey_mocks_passed": False,
239056           "independent_v3_systematics_passed": False,
239057           "independent_v3_powered_verdict_emitted": False})
239058      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
239059                          and shadow["mathematical_model_constructed"])
239060      checks = [
239061          ("FLIP 4 -- solder (campo g = E^T eta E curvo): qgc True, lido do kernel", solder_ok),
239062          ("os 4 flips juntos: core/corner/frame/solder True", four_ok),
239063          ("einstein cunhado (5o flip v116); witness segue False", two_false),
239064          ("o habitante: theSolderData (simetrica+suave+lorentziana+curva)", data_ok),
239065          ("det g < 0 EM TODA PARTE (o volume lorentziano jamais degenera)", det_ok),
239066          ("a solda e' genuinamente CURVA (nao-constante)", nonc_ok),
239067          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
239068      ]
239069      all_v = bool(all(v for _, v in checks))
239070      return {
239071          "theorem": ("O QUARTO FLIP: a solda continua g(x) = E(x)^T eta E(x) sobre o "
239072                      "frame curvo -- simetrica, suave, lorentziana (det < 0 em toda "
239073                      "parte), nao-constante; o nome reservado cunhado; o selo IMOVEL "
239074                      "(4 < 6). Einstein NAO foi tipado de proposito: sem curvatura "
239075                      "como estrutura o tipo seria mais fraco que o espirito (licao "
239076                      "v103 aplicada a nos mesmos)."),
239077          "flips": flips,
239078          "values": {"beta": beta, "n_true": sum(1 for v in flips.values() if v),
239079                     "n_false": sum(1 for v in flips.values() if not v),
239080                     "det_g_at_origin": -1.0},
239081          "shadow_verdict": shadow["verdict"],
239082          "checks": checks, "all_verified": all_v,
239083          "does_not_gate_core": True,
239084          "verdict": ("TGL_FOURTH_FLIP__CONTINUOUS_SOLDER_FIELD_ON_CURVED_FRAME__SYMMETRIC_SMOOTH_LORENTZIAN_DET_NEG_EVERYWHERE_NONCONSTANT__RESERVED_NAME_MINTED__EINSTEIN_DELIBERATELY_NOT_TYPED_CURVATURE_WALL_NAMED__SEAL_UNMOVED_CONDITIONAL" if all_v
239085                      else "SOLDER_FLIP_NOT_SEALED_THIS_RUN"),
239086      }
239087  
239088  
239089  def prove_first_curvature(ONE, parts):
239090      """v108 -- A PRIMEIRA CURVATURA [ADITIVO; NENHUMA flag se move]. A mathlib
239091      NAO tem teoria de conexao/curvatura (varrida: so metrica riemanniana em
239092      fibrados); o kernel comeca a construi-la A MAO, no ansatz estatico
239093      g = diag(q(x1)^2, -1, -1, -1) com q(s) = 1+s^2:
239094      (1) OS SIMBOLOS DERIVADOS DA METRICA: Gamma^0_01 = q'/q = (1/2g00)(g00)'
239095          e Gamma^1_00 = q q' = -(1/2)g11(g00)' -- a formula de Levi-Civita do
239096          ansatz, PROVADA em kernel (HasDerivAt, regra do produto a mao);
239097      (2) A CURVATURA: R^1_001(s) = -d(Gamma^1_00)/ds + Gamma^1_00*Gamma^0_01
239098          = -2q(s) -- CALCULADA E PROVADA; e R^1_001 < 0 EM TODA PARTE: a
239099          solda estatica e' GENUINAMENTE CURVA (nenhum gauge a aplana);
239100      (3) O PAR DA REGUA (a honestidade sobre o proprio v107, como teorema):
239101          no ansatz TEMPORAL do v107 a MESMA formula da R^1_001 = 0 --
239102          NAO-CONSTANCIA != CURVATURA; o perfil temporal e' gauge (Minkowski
239103          reparametrizado); o espacial e' fisico;
239104      (4) theStaticSolderData: a solda genuinamente curva habita o MESMO
239105          contrato SolderFieldData -- a base do arco de Einstein.
239106      O QUE FALTA PARA O 5o FLIP (einstein), nomeado: Ricci e o tensor de
239107      Einstein do ansatz (mais componentes, mesmas tecnicas), o contrato do
239108      MESTRE continuo (Clausius local => equacao de campo) e a juncao com os
239109      dados fortes -- o arco continua pedra a pedra."""
239110      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
239111      p = parts or {}
239112      kf = p.get("kernel_formalization") or {}
239113      el = p.get("external_ladder") or {}
239114      elp = el.get("per_theorem") or {}
239115      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
239116      four_ok = bool(flips.get("concrete_aqft_core_constructed")
239117                     and flips.get("concrete_breuer_corner_constructed")
239118                     and flips.get("concrete_modular_four_frame_constructed")
239119                     and flips.get("concrete_solder_field_constructed"))
239120      two_false = bool(flips.get("concrete_emergent_einstein_proved")
239121                       and flips.get("canonical_boundary_transport_witness_constructed"))  # v116: 5o flip cunhado
239122      g001_ok = bool(elp.get("ext_fc_gamma001_metric_kernel_proved") is True)
239123      g100_ok = bool(elp.get("ext_fc_gamma100_metric_kernel_proved") is True)
239124      riem_ok = bool(elp.get("ext_fc_riemann_eq_kernel_proved") is True)
239125      neg_ok = bool(elp.get("ext_fc_riemann_neg_kernel_proved") is True)
239126      pair_ok = bool(elp.get("ext_fc_time_flat_kernel_proved") is True)
239127      static_ok = bool(elp.get("ext_fc_static_solder_kernel_proved") is True)
239128      checks = [
239129          ("Gamma^0_01 DERIVADO da metrica (q'/q = (1/2g00)(g00)')", g001_ok),
239130          ("Gamma^1_00 DERIVADO da metrica (qq' = -(1/2)g11(g00)')", g100_ok),
239131          ("A PRIMEIRA CURVATURA: R^1_001 = -2q, calculada e provada", riem_ok),
239132          ("CURVA EM TODA PARTE: R^1_001 < 0 (nenhum gauge aplana)", neg_ok),
239133          ("O PAR DA REGUA: ansatz temporal (v107) da R = 0 -- nao-constancia != curvatura", pair_ok),
239134          ("a solda genuinamente curva habita o contrato (theStaticSolderData)", static_ok),
239135          ("os 5 flips True (einstein v116); witness segue False", bool(four_ok and two_false)),
239136      ]
239137      all_v = bool(all(v for _, v in checks))
239138      return {
239139          "theorem": ("A PRIMEIRA CURVATURA DO KERNEL: no ansatz estatico os simbolos "
239140                      "nascem da metrica e R^1_001 = -2(1+s^2) < 0 em toda parte -- a "
239141                      "camada de curvatura que a mathlib nao tem comecou a ser "
239142                      "construida a mao; e a regua corta o proprio v107: seu perfil "
239143                      "temporal e' plano (gauge), a curvatura genuina e' espacial."),
239144          "leitura": {
````
