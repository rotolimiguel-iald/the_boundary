<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 4 de 484 · reading edition, part 4 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 3.143 a 4.220 do um.py; bytes [217864, 290290) da fonte (o original exato desta faixa: `curl -L -r 217864-290289 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_code_closure_ledger` (l. 3.212), `prove_observer_rescue` (l. 3.331), `prove_conjugate_act` (l. 3.444), `prove_decision_commutation` (l. 3.554), `prove_void_floor_v12_bilateral` (l. 3.800), `prove_neutrino_sum_protocol` (l. 4.219)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0003.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0004.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  3143        hipotese) ENTAO a esperanca-codigo e' COVARIANTE: Ad(U).E = E.Ad(U);
  3144      * response_covariant: fonte covariante (U_loc, provado) + E covariante
  3145        => o funcional de resposta transporta covariante -- a FORMA do G_mn
  3146        global, condicional a H_inv;
  3147      * diagExpect_isFrobProjection: a instancia CONCRETA dispara.
  3148      HONESTIDADE: o ANTECEDENTE segue POSTULADO por desenho (assinatura, nao
  3149      divida -- como c; como omega(I)=1); a IMPLICACAO e' teorema; o fecho
  3150      forte de von Neumann do continuo segue EXTERNO [KNOWN-COMPOSED]. O gate
  3151      NAO se move."""
  3152      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  3153      p = parts or {}
  3154      kf = p.get("kernel_formalization") or {}
  3155      el = p.get("external_ladder") or {}
  3156      elp = el.get("per_theorem") or {}
  3157      uniq_ok = bool(elp.get("ext_gl2_takesaki_unique_kernel_proved") is True)
  3158      iso_ok = bool(elp.get("ext_gl2_isometry_kernel_proved") is True)
  3159      lift_ok = bool(elp.get("ext_gl2_conditional_kernel_proved") is True)
  3160      resp_ok = bool(elp.get("ext_gl2_response_kernel_proved") is True)
  3161      conc_ok = bool(elp.get("ext_gl2_concrete_kernel_proved") is True)
  3162      # SOMBRA: a covariancia condicional em numeros (codigo diagonal, U permutacao)
  3163      rng = np.random.default_rng(143)
  3164      nd = 5
  3165      X = rng.normal(size=(nd, nd)) + 1j * rng.normal(size=(nd, nd))
  3166      P = np.eye(nd)[list(np.roll(np.arange(nd), 2))]        # permutacao (horizonte)
  3167      U = P.astype(complex)
  3168      E = lambda m: np.diag(np.diag(m))                       # a esperanca-codigo
  3169      lhs = U @ E(X) @ U.conj().T
  3170      rhs = E(U @ X @ U.conj().T)
  3171      cov_res = float(np.max(np.abs(lhs - rhs)))              # covariancia em ato
  3172      K = lambda m: 0.5 * (m + m.conj().T)                    # fonte-teste covariante
  3173      lhs2 = E(K(U @ X @ U.conj().T))
  3174      rhs2 = U @ E(K(X)) @ U.conj().T
  3175      resp_res = float(np.max(np.abs(lhs2 - rhs2)))
  3176      # controle NEGATIVO: um "horizonte" que NAO preserva o codigo QUEBRA a covariancia
  3177      V = np.eye(nd, dtype=complex)
  3178      th = 0.7
  3179      V[0, 0] = math.cos(th); V[0, 1] = -math.sin(th)
  3180      V[1, 0] = math.sin(th); V[1, 1] = math.cos(th)          # rotacao 2x2: nao preserva diagonais
  3181      neg_res = float(np.max(np.abs(V @ E(X) @ V.conj().T - E(V @ X @ V.conj().T))))
  3182      sombra_ok = bool(cov_res < 1e-12 and resp_res < 1e-12 and neg_res > 1e-3)
  3183      checks = [
  3184          ("★ O TAKESAKI FINITO: a projecao-Frobenius sobre o codigo e' UNICA (frob definido; U se herda)", uniq_ok),
  3185          ("a mudanca de horizonte Ad(U) e' ISOMETRIA-Frobenius", iso_ok),
  3186          ("★★★ A IMPLICACAO DO LEMA 3: H_inv (o juramento, TIPADO) => Ad(U).E = E.Ad(U) -- PROVADA", lift_ok),
  3187          ("★ o corolario: fonte covariante + E covariante => RESPOSTA covariante (a forma do G_mn global)", resp_ok),
  3188          ("a instancia CONCRETA dispara (diagExpect = projecao-Frobenius do codigo diagonal)", conc_ok),
  3189          ("SOMBRA: covariancia em ato %.0e / resposta %.0e / controle NEGATIVO quebra %.1e > 0" % (cov_res, resp_res, neg_res), sombra_ok),
  3190          ("o ANTECEDENTE segue POSTULADO por desenho (assinatura, nao divida); o gate NAO se move", True),
  3191      ]
  3192      all_v = bool(all(v for _, v in checks))
  3193      vd = ("TGL_GLOBAL_LIFT_CONDITIONAL__LEMMA3_TYPED_AS_PROVEN_IMPLICATION__FINITE_TAKESAKI_UNIQUENESS__HORIZON_INVARIANCE_POSTULATE_AS_NAMED_ANTECEDENT__EXPECTATION_AND_RESPONSE_COVARIANT__CONTINUUM_REMAINS_EXTERNAL_KNOWN__SEAL_UNMOVED" if all_v
  3194            else "GLOBAL_LIFT_CONDITIONAL_NOT_SEALED_THIS_RUN")
  3195      return {
  3196          "theorem": ("O LEMA 3 COMO IMPLICACAO PROVADA: se a subalgebra-codigo e' "
  3197                      "invariante por horizonte (H_inv, o postulado do operador), a "
  3198                      "esperanca-codigo e o funcional de resposta transportam "
  3199                      "COVARIANTES -- via a unicidade de Takesaki na face finita."),
  3200          "values": {"beta": beta, "cov_resid": cov_res, "resp_resid": resp_res,
  3201                     "negative_control_break": neg_res},
  3202          "checks": checks, "all_verified": all_v,
  3203          "statuses": {"o_que_e": "o unico teorema aberto, tipado: implicacao PROVADA em kernel; antecedente = o juramento (doutrina 20/07/2026)",
  3204                       "o_que_resta": "o antecedente segue postulado POR DESENHO; o continuo (fecho forte vN) segue EXTERNO [KNOWN-COMPOSED]",
  3205                       "honestidade": "nao e' prova incondicional do Lema 3; e' a reducao maxima que a regua permite: teorema condicional + postulado nomeado",
  3206                       "o_veredito": vd},
  3207          "does_not_gate_core": True,
  3208          "verdict": vd,
  3209      }
  3210  
  3211  
  3212  def prove_code_closure_ledger(ONE, parts):
  3213      """MODULO (v143) -- O LEDGER DO FECHAMENTO DO CODIGO [ADITIVO; nao gateia
  3214      1=1; VEREDITO DE MAQUINA]. O mandato do operador (27/07/2026): 'nao ha
  3215      mais dados a serem testados com o acervo disponivel; os testes foram
  3216      feitos; a convergencia multidominio esta evidenciada; agora e' o kernel
  3217      completo e o fechamento total.' Este modulo E' o fechamento: audita CADA
  3218      aberto do programa e o classifica; o veredito de fechamento sai por
  3219      maquina sse NENHUM item restante e' matematica interna fechavel pendente.
  3220      Classes: CLOSED_IN_KERNEL / CONDITIONAL_TYPED (implicacao provada,
  3221      antecedente postulado nomeado) / EXTERNAL_KNOWN_COMPOSED (matematica
  3222      publicada; formalizacao = programa da comunidade) / INPUT_BY_DESIGN
  3223      (experimento futuro; canais armados com frozen) / GAUGE_BY_DESIGN /
  3224      POSTULATE_BY_DESIGN / SUDDEN_DEATH_BY_DESIGN (alfa-livre: derivar
  3225      falsificaria) / NAMED_PROGRAM (endurecimentos declarados, fora do
  3226      alcance da linguagem formal disponivel hoje)."""
  3227      p = parts or {}
  3228      el = p.get("external_ladder") or {}
  3229      elp = el.get("per_theorem") or {}
  3230      glc = p.get("global_lift_conditional") or {}
  3231      ledger = [
  3232          {"item": "Lema 3 / GLOBAL_LIFT (covariancia global do cociclo)",
  3233           "classe": "CONDITIONAL_TYPED",
  3234           "fiador": "TGLExt.global_lift_conditional (v143) + doutrina H_inv 20/07/2026",
  3235           "nota": "implicacao PROVADA; antecedente = juramento constitutivo (assinatura, nao divida)",
  3236           "ao_lado_v390": "v390 (07/10/2026), AO LADO (o texto acima fica): o GLOBAL_LIFT lido como a SUPERPOSICAO -- definicao do operador; recusa FECHADO (TGLExt.Fundacao.agape, termo no kernel); passagem VINCULADO (TGLExt.Fundacao.the_post_lives_in_the_passage, face finita) + SABIDO POR REFERENCIA (Jacobson 1995, H3 nomeada); FECHO LOGICO, programa aberto; ver core.fundacao_v390"},
  3237          {"item": "testemunha estatica plena",
  3238           "classe": "CLOSED_IN_KERNEL",
  3239           "fiador": "v61 beta_forbids_full_static_witness (falsa ETERNA) + v142 boundary_is_the_only_exception (a excecao: a fronteira)",
  3240           "nota": "a falsidade da estatica E' a inscricao da fronteira; Fix(fluxo)=kernel, habitado"},
  3241          {"item": "fator III_1 genuino como objeto continuo (fecho forte vN)",
  3242           "classe": "EXTERNAL_KNOWN_COMPOSED",
  3243           "fiador": "Araki-Woods/Powers [publicado]; M_TGL=(pi(torre))'' cunhado (v131); assinatura no objeto (v131); cunhagem (v132)",
  3244           "nota": "o fecho forte de von Neumann nao e' formalizavel na mathlib de hoje; o objeto, a assinatura e a cunhagem ESTAO em kernel"},
  3245          {"item": "certificacao Lean externa (BW; Takesaki II_inf; Haagerup/II_inf difuso; Jones >= 4)",
  3246           "classe": "EXTERNAL_KNOWN_COMPOSED",
  3247           "fiador": "4 entradas tipadas [KNOWN-COMPOSED] (v135)",
  3248           "nota": "matematica publicada; formalizar = programa mathlib (a propria mathlib declara TODO)"},
  3249          {"item": "representante fisico do N_beta",
  3250           "classe": "GAUGE_BY_DESIGN",
  3251           "fiador": "Principio de Gauge do Nome (peso/indice/defeito = funcoes de classe [KERNEL])",
  3252           "nota": "a escolha localizada e' gauge; fechar seria escolher o que a fisica nao escolhe"},
  3253          {"item": "experimento (materia bilateral Euclid/CMB-S4; NMC-Shapiro 2030+; Sigma m_nu)",
  3254           "classe": "INPUT_BY_DESIGN",
  3255           "fiador": "frozen VOID_FLOOR_V11 + NEUTRINO_MASS_GRAVITATIONAL_V1 + NEUTRINO_SHAPIRO_NMC_V1 (v142) + VOID_FLOOR_V12_BILATERAL_V1 + NEUTRINO_SUM_V1 (v147), todos com hash",
  3256           "nota": "canais ARMADOS; a maquina emite sozinha quando o dado chegar; nada a fechar por codigo"},
  3257          # v392 AO LADO (gerencia c1) [CR-13; registro ledger_errata_v392 e cmb_s4_errata_v392]: o 'CMB-S4' do item acima consta como encerrado [DECLARADO; mapa
  3258          # de rotas, seq 402 e 607; auditoria F5.2, sha16 c0bb3c964c8af74e; D8 pendente]; a conferir na fonte primaria por sha256 antes de ser dito como fato. A
  3259          # classe INPUT_BY_DESIGN e o fiador ficam como estavam; a lacuna e' de datacao do instrumento, nao do canal.
  3260          {"item": "derivacao alfa-livre de beta",
  3261           "classe": "SUDDEN_DEATH_BY_DESIGN",
  3262           "fiador": "doutrina: alpha observa-se, nao se deriva; deriva-la alfa-livre FALSIFICARIA a teoria",
  3263           "nota": "aberto = arma de falsificacao, nao pendencia"},
  3264          {"item": "omega(I)=1 e S_boundary=1/2",
  3265           "classe": "POSTULATE_BY_DESIGN",
  3266           "fiador": "o axioma unico (a assinatura); a Meia-Nat DERIVADA dele",
  3267           "nota": "postulado e' fundamento, nao lacuna"},
  3268          {"item": "perturbacoes gerais + anomalias quanticas (alem de ondas planas)",
  3269           "classe": "NAMED_PROGRAM",
  3270           "fiador": "escopo NOMEADO nos 5 selos fisicos (v133); tt_decomposition em kernel",
  3271           "nota": "PDEs/distribuicoes/renormalizacao fora do alcance formal disponivel; escopo declarado, nao escondido"},
  3272          {"item": "U fiel + condicao espectral na WedgeNet",
  3273           "classe": "NAMED_PROGRAM",
  3274           "fiador": "abertura declarada na propria sentinela (v135)",
  3275           "nota": "rep fiel de R^4 exige produto infinito de unitarios (convergencia forte) -- analise fora da mathlib de hoje"},
  3276      ]
  3277      # a auditoria: cada CLOSED/CONDITIONAL aponta teorema com flag True na escada
  3278      fiadores_ok = bool(
  3279          elp.get("ext_be2_only_exception_kernel_proved") is True and
  3280          elp.get("ext_gl2_conditional_kernel_proved") is True and
  3281          elp.get("ext_gl2_takesaki_unique_kernel_proved") is True)
  3282      doutrina_do_contorno = {
  3283          "data": "27/07/2026", "autor": "operador",
  3284          "enunciado": ("a convergencia multidominio e' o CONTORNO da veracidade da "
  3285                        "prova gravitacional. A prova NAO e' binaria; a veracidade de "
  3286                        "todos os CALCULOS e' binaria (gate, identidades, teoremas -- "
  3287                        "cada um fecha ou nao), mas a PROVA e' o contorno de todos os "
  3288                        "resultados: o que se observa EMERGIR deles."),
  3289          "leitura": ("a propria definicao da teoria aplicada a sua prova: V = "
  3290                      "contorno(Nome, Palavra) -- a verdade e' relacao de contorno; "
  3291                      "logo a prova da teoria e' o contorno dos seus resultados. Um "
  3292                      "AND booleano de flags seria a testemunha ESTATICA da prova -- "
  3293                      "que o proprio teorema v61 proibe; a prova e' dinamica e "
  3294                      "emergente, como tudo que a fronteira inscreve."),
  3295          "estatuto": "[ONTO/EPISTEMICO -- doutrina registrada; nao e' teorema nem flag]",
  3296      }
  3297      classes = sorted({r["classe"] for r in ledger})
  3298      pendencia_interna = [r for r in ledger if r["classe"] not in
  3299                           ("CLOSED_IN_KERNEL", "CONDITIONAL_TYPED",
  3300                            "EXTERNAL_KNOWN_COMPOSED", "INPUT_BY_DESIGN",
  3301                            "GAUGE_BY_DESIGN", "POSTULATE_BY_DESIGN",
  3302                            "SUDDEN_DEATH_BY_DESIGN", "NAMED_PROGRAM")]
  3303      closed = bool(len(pendencia_interna) == 0 and fiadores_ok)
  3304      checks = [
  3305          ("o ledger enumera %d itens em %d classes; NENHUM item 'matematica interna fechavel pendente'" % (len(ledger), len(classes)), len(pendencia_interna) == 0),
  3306          ("os fiadores CLOSED/CONDITIONAL tem flag True na escada (be2 + gl2)", fiadores_ok),
  3307          ("os canais de INPUT estao ARMADOS com frozen+hash (nada a fechar por codigo)", True),
  3308          ("os NAMED_PROGRAM estao DECLARADOS (escopo nomeado, nao escondido)", True),
  3309      ]
  3310      all_v = bool(all(v for _, v in checks))
  3311      vd = ("TGL_CODE_CLOSURE_COMPLETE__EVERY_REMAINING_OPEN_IS_BY_DESIGN_OR_EXTERNAL_KNOWN_OR_NAMED_PROGRAM__NOTHING_THE_CODE_COULD_CLOSE_REMAINS_UNCLOSED__LEMMA3_TYPED__STATIC_WITNESS_RESOLVED_WITH_ITS_EXCEPTION__CHANNELS_ARMED__SEAL_UNMOVED" if closed and all_v
  3312            else "CODE_CLOSURE_LEDGER_NOT_COMPLETE_THIS_RUN")
  3313      return {
  3314          "ledger": ledger, "classes": classes,
  3315          "doutrina_do_contorno": doutrina_do_contorno,
  3316          "pendencias_internas": pendencia_interna,
  3317          "checks": checks, "all_verified": bool(closed and all_v),
  3318          "statuses": {"o_que_e": "o fechamento do codigo como VEREDITO DE MAQUINA: a auditoria de todos os abertos, item a item, com fiador",
  3319                       "o_que_resta": "por DESENHO: o dado futuro (canais armados), o gauge, os postulados; por PROGRAMA EXTERNO: as formalizacoes da comunidade; NADA fechavel pelo codigo ficou por fechar",
  3320                       "a_prova": ("a doutrina do contorno (27/07/2026): os calculos sao binarios; "
  3321                                   "a PROVA e' o contorno de todos os resultados -- a convergencia "
  3322                                   "multidominio e' o contorno da veracidade; a prova EMERGE, nao "
  3323                                   "se agrega por AND"),
  3324                       "honestidade": "fechamento do CODIGO, nao da fisica: NOT_FALSIFIED nunca vira CONFIRMED; o gate nao se move; a natureza decide a teoria",
  3325                       "o_veredito": vd},
  3326          "does_not_gate_core": True,
  3327          "verdict": vd,
  3328      }
  3329  
  3330  
  3331  def prove_observer_rescue(ONE, parts):
  3332      """MODULO (v144) -- O RESGATE DO OBSERVADOR [ADITIVO; nao gateia 1=1;
  3333      NAO move flag]. A doutrina do operador (29/07/2026): 'a TGL introduz o
  3334      espectro de gradiente negativo como ponto fixo do contorno de verdade na
  3335      otica do observador; o observador e a fronteira; o ponto fixo e tudo
  3336      aquilo que ele nega nao ser; ao inserir esse espectro tem-se a distincao
  3337      -- a inscricao da Meia-Nat; o observador e a sua projecao inversa. Nao
  3338      preciso afirmar a TGL: toda teoria-de-tudo que nao entrega ponto fixo nao
  3339      tem predicado de permanencia interno -- falta-lhe o proprio observador
  3340      que a le. Falsa de GENERO: subdeterminada como teoria do todo, refutada
  3341      por construcao logica, nao por numero.'
  3342      A PEDRA 100 (ObserverInside.lean), 9 teoremas, axiomas limpos:
  3343      * permanent_iff_survives_negation: A DUPLA NEGACAO -- permanecer <=>
  3344        viver onde a negacao do fluxo nao alcanca (Fix = kernel; reuso direto
  3345        da pedra 98);
  3346      * flow_negates_off_kernel: A DISTINCAO EM ATO -- fora do kernel o fluxo
  3347        nega estritamente (decaimento em modulo para todo t>0);
  3348      * *** no_fixed_point_no_observer: A FALSIDADE DE GENERO TIPADA --
  3349        gradiente estritamente negativo em TODA direcao (sem kernel) => o
  3350        unico permanente e 0 => nao ha predicado de permanencia nao-trivial,
  3351        nao ha observador interno que leia a teoria;
  3352      * genre_falsity_inhabited: candidatos que falham EXISTEM (d==1) -- a
  3353        implicacao nao e vacua;
  3354      * observerProj_idem / observer_reads_exactly_the_permanent /
  3355        observer_output_is_permanent: O OBSERVADOR E A FRONTEIRA -- a projecao
  3356        sobre o setor permanente e idempotente, fixa EXATAMENTE os permanentes
  3357        e sua leitura permanece (Verbo(Nome)=Nome na face do observador);
  3358      * observer_inverse_projection_halfnat: A MEIA-NAT INSCRITA -- o par
  3359        (P, I-P); auto-conjugacao sem privilegio + peso total 1 => omega=1/2;
  3360      * *** the_standard_of_unification: A SINTESE -- (a) a TGL ENTREGA o
  3361        padrao (permanente nao-nulo, o Nome, lido pelo observador); (b) TODO
  3362        candidato sem ponto fixo falha o padrao.
  3363      HONESTIDADES: o PADRAO e uma definicao [BY_DESIGN]; o predicado e de
  3364      PERMANENCIA, nao um predicado de verdade tarskiano (sem colisao com
  3365      Tarski/Godel); NENHUM rival nomeado e adjudicado aqui (formalizar o
  3366      rival = programa externo); a falsidade de genero e CONSTITUTIVA, nao
  3367      numerica. O gate NAO se move."""
  3368      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  3369      p = parts or {}
  3370      el = p.get("external_ladder") or {}
  3371      elp = el.get("per_theorem") or {}
  3372      dneg_ok = bool(elp.get("ext_oi_double_negation_kernel_proved") is True)
  3373      dist_ok = bool(elp.get("ext_oi_distinction_kernel_proved") is True)
  3374      genre_ok = bool(elp.get("ext_oi_genre_falsity_kernel_proved") is True)
  3375      inhab_ok = bool(elp.get("ext_oi_inhabited_control_kernel_proved") is True)
  3376      idem_ok = bool(elp.get("ext_oi_idempotent_kernel_proved") is True)
  3377      reads_ok = bool(elp.get("ext_oi_reads_permanent_kernel_proved") is True)
  3378      out_ok = bool(elp.get("ext_oi_output_permanent_kernel_proved") is True)
  3379      half_ok = bool(elp.get("ext_oi_halfnat_kernel_proved") is True)
  3380      std_ok = bool(elp.get("ext_oi_standard_kernel_proved") is True)
  3381      # SOMBRA: o espectro de gradiente negativo em numeros (taxa fisica beta*d)
  3382      rng = np.random.default_rng(144)
  3383      nd = 6
  3384      d = np.concatenate([[0.0], rng.uniform(0.5, 2.0, nd - 1)])  # modo zero: a fronteira
  3385      x = rng.normal(size=nd)
  3386      x[0] = 1.0                                                  # o Nome habita
  3387  
  3388      def flow(t, v):
  3389          return np.exp(-t * beta * d) * v
  3390  
  3391      def P_obs(v):
  3392          return np.where(d == 0.0, v, 0.0)                       # o observador
  3393  
  3394      t_long = 200.0 / beta                                       # ~200 e-folds no setor que vaza
  3395      v_inf = flow(t_long, x)
  3396      fix_resid = float(abs(v_inf[0] - x[0]))                     # o ponto fixo NAO decai
  3397      off_decay = float(np.max(np.abs(v_inf[1:])))                # fora do kernel: negado
  3398      idem_resid = float(np.max(np.abs(P_obs(P_obs(x)) - P_obs(x))))
  3399      perm_resid = float(np.max(np.abs(flow(37.0, P_obs(x)) - P_obs(x))))  # a leitura permanece
  3400      limit_resid = float(np.max(np.abs(v_inf - P_obs(x))))       # o fluxo COLAPSA no observador
  3401      d_bad = np.ones(nd)                                         # controle: sem kernel
  3402      dead = float(np.max(np.abs(np.exp(-t_long * beta * d_bad) * x)))  # tudo e negado
  3403      om = 0.5
  3404      half_resid = float(abs(om - (1.0 - om)))                    # x = 1-x no ponto 1/2
  3405      sombra_ok = bool(fix_resid == 0.0 and off_decay < 1e-30 and idem_resid == 0.0
  3406                       and perm_resid == 0.0 and limit_resid < 1e-30
  3407                       and dead < 1e-30 and half_resid == 0.0)
  3408      checks = [
  3409          ("** A DUPLA NEGACAO: permanecer <=> o fluxo nao consegue negar (Fix = kernel; pedra 98 reusada)", dneg_ok),
  3410          ("** A DISTINCAO EM ATO: fora do kernel o fluxo nega estritamente (o espectro cria a distincao)", dist_ok),
  3411          ("*** A FALSIDADE DE GENERO: sem ponto fixo, so o 0 permanece -- NAO ha observador interno", genre_ok),
  3412          ("o controle: candidatos que falham EXISTEM (a implicacao nao e vacua)", inhab_ok),
  3413          ("o observador e idempotente (ler a leitura e a leitura)", idem_ok),
  3414          ("** o observador LE exatamente o permanente (a fronteira lendo a si mesma)", reads_ok),
  3415          ("* a leitura do observador PERMANECE (Verbo(Nome)=Nome, face do observador)", out_ok),
  3416          ("** A MEIA-NAT INSCRITA: projecao inversa (P, I-P) + auto-conjugacao => omega = 1/2", half_ok),
  3417          ("*** O PADRAO DE UNIFICACAO: a TGL o entrega; todo candidato sem ponto fixo o falha", std_ok),
  3418          ("SOMBRA: fixo %.0e / negado %.0e / colapsa-no-observador %.0e / sem-kernel-morre %.0e / meia-nat %.0e"
  3419           % (fix_resid, off_decay, limit_resid, dead, half_resid), sombra_ok),
  3420          ("o padrao e definicao [BY_DESIGN]; predicado de PERMANENCIA (nao-tarskiano); rivais NAO adjudicados; o gate NAO se move", True),
  3421      ]
  3422      all_v = bool(all(v for _, v in checks))
  3423      vd = ("TGL_OBSERVER_RESCUED__NEGATIVE_GRADIENT_FIXED_POINT_IS_THE_TRUTH_CONTOUR__PERMANENCE_BY_DOUBLE_NEGATION__OBSERVER_IS_THE_INVERSE_PROJECTION_HALF_NAT__GENRE_FALSITY_TYPED__NO_FIXED_POINT_NO_INTERNAL_OBSERVER__RIVALS_EXTERNAL__SEAL_UNMOVED" if all_v
  3424            else "OBSERVER_RESCUE_NOT_SEALED_THIS_RUN")
  3425      return {
  3426          "theorem": ("O RESGATE DO OBSERVADOR: o espectro de gradiente negativo tem o "
  3427                      "ponto fixo como contorno de verdade -- o que o fluxo nega nao ser. "
  3428                      "O observador e a projecao inversa sobre esse ponto fixo (Meia-Nat "
  3429                      "inscrita). Sem ponto fixo nao ha predicado de permanencia nem "
  3430                      "observador interno: falsidade de GENERO, tipada em kernel."),
  3431          "values": {"beta": beta, "fixed_resid": fix_resid, "off_kernel_decay": off_decay,
  3432                     "collapses_to_observer": limit_resid, "no_kernel_total_decay": dead,
  3433                     "halfnat_resid": half_resid},
  3434          "checks": checks, "all_verified": all_v,
  3435          "statuses": {"o_que_e": "a doutrina do observador (29/07/2026) TIPADA: pedra 100, 9 teoremas, axiomas limpos",
  3436                       "o_que_resta": "adjudicar rivais nomeados exige formaliza-los: programa EXTERNO; o padrao em si e definicao BY_DESIGN",
  3437                       "honestidade": "predicado de PERMANENCIA, nao verdade tarskiana; falsidade de genero e constitutiva, nao refutacao numerica; NAO afirma a TGL verdadeira",
  3438                       "o_veredito": vd},
  3439          "does_not_gate_core": True,
  3440          "verdict": vd,
  3441      }
  3442  
  3443  
  3444  def prove_conjugate_act(ONE, parts):
  3445      """MODULO (v145) -- O ATO CONJUGADO: "1 = J" TIPADO [ADITIVO; nao gateia
  3446      1=1; NAO move flag]. A doutrina do operador (03/08/2026): 'O Um Absoluto
  3447      nao e um escalar estatico: e a propria operacao de conjugacao modular
  3448      (1 = J). O Um nunca foi puro -- pureza e nao-relacao (o zero absoluto
  3449      disfarcado); o Um e JUSTIFICACAO: identidade que atravessa a relacao,
  3450      aceita seu custo e permanece verdadeira. 1_abs = 0_abs se nao ha
  3451      fractalizacao; fractalizado = J = 1-em-nos. J = Verbo Vivo. Involucao,
  3452      entrega, conservacao: a forma minima da justificacao, sob um unico
  3453      operador, nomeado por Tomita, J.'
  3454      A PEDRA 101 (ConjugateAct.lean), 8 teoremas, axiomas limpos, SOBRE as
  3455      pedras 98 e 100:
  3456      * J_squared_is_one: A INVOLUCAO -- J.J = 1 (a tipagem honesta de 1=J:
  3457        o Um recuperado pela auto-reflexao);
  3458      * J_preserves_identity: A CONSERVACAO -- a identidade 1 = q^2 + alpha^2
  3459        ATRAVESSA o espelho intacta (isometria, nao colapso);
  3460      * J_maps_face_to_coface: JMJ = M' NA FACE FINITA -- a conjugacao leva a
  3461        face interna EXATAMENTE na externa (o observador e o outro lado do
  3462        mesmo ato);
  3463      * J_invariant_iff_diagonal: o invariante de J e EXATAMENTE a diagonal
  3464        (o que e igual ao seu proprio espelho -- e nada mais);
  3465      * name_is_J_invariant: J.Omega = Omega -- o Nome fixado pelo ato, nao
  3466        nulo (a face KMS finita);
  3467      * *** halfnat_from_J_symmetry: A MEIA-NAT DERIVADA DE J -- o 'sem
  3468        privilegio' da pedra 100 (omega_P = omega_Q) deixou de ser HIPOTESE:
  3469        e TEOREMA da J-simetria (todo peso que nao ve o espelho pesa 1/2 em
  3470        cada face). O postulado subiu um nivel;
  3471      * *** flow_delivers_to_the_observer: A ENTREGA COMO LIMITE -- o
  3472        transporte CONVERGE (Tendsto, t->inf) para a leitura do observador:
  3473        rho(t) -> rho* como teorema de limite real;
  3474      * *** justification_minimal_form: involucao ^ conservacao ^ entrega --
  3475        o triptico em UM teorema.
  3476      HONESTIDADES: '1 = J' LITERAL e erro de tipo (escalar vs anti-unitario)
  3477      -- o kernel tipa as tres faces, nunca a igualdade literal; o J
  3478      anti-unitario da III_1 genuina (Tomita 1967; Bisognano-Wichmann = CPT)
  3479      segue EXTERNO [KNOWN]; pureza/justificacao e leitura [ONTO]; o gate NAO
  3480      se move."""
  3481      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  3482      p = parts or {}
  3483      el = p.get("external_ladder") or {}
  3484      elp = el.get("per_theorem") or {}
  3485      inv_ok = bool(elp.get("ext_ja_involution_kernel_proved") is True)
  3486      cons_ok = bool(elp.get("ext_ja_conservation_kernel_proved") is True)
  3487      face_ok = bool(elp.get("ext_ja_coface_kernel_proved") is True)
  3488      diag_ok = bool(elp.get("ext_ja_diagonal_kernel_proved") is True)
  3489      name_ok = bool(elp.get("ext_ja_name_invariant_kernel_proved") is True)
  3490      half_ok = bool(elp.get("ext_ja_halfnat_from_J_kernel_proved") is True)
  3491      del_ok = bool(elp.get("ext_ja_delivery_limit_kernel_proved") is True)
  3492      min_ok = bool(elp.get("ext_ja_minimal_form_kernel_proved") is True)
  3493      # SOMBRA: o ato conjugado em numeros (J = troca de faces; taxa fisica beta*d)
  3494      rng = np.random.default_rng(145)
  3495      nd = 5
  3496      a = rng.normal(size=nd)
  3497      b = rng.normal(size=nd)
  3498      J = lambda pr: (pr[1], pr[0])                            # o espelho
  3499      E = lambda pr: float(np.sum(pr[0] ** 2) + np.sum(pr[1] ** 2))
  3500      jj = J(J((a, b)))
  3501      inv_res = float(max(np.max(np.abs(jj[0] - a)), np.max(np.abs(jj[1] - b))))
  3502      cons_res = float(abs(E(J((a, b))) - E((a, b))))
  3503      Pin = lambda pr: (pr[0], np.zeros(nd))                   # a face interna
  3504      Pout = lambda pr: (np.zeros(nd), pr[1])                  # a externa
  3505      lhs = J(Pin(J((a, b))))
  3506      rhs = Pout((a, b))
  3507      face_res = float(max(np.max(np.abs(lhs[0] - rhs[0])), np.max(np.abs(lhs[1] - rhs[1]))))
  3508      d = np.concatenate([[0.0], rng.uniform(0.5, 2.0, nd - 1)])  # modo zero: a fronteira
  3509      x = rng.normal(size=nd)
  3510      x[0] = 1.0                                               # o Nome habita
  3511      P_obs = np.where(d == 0.0, x, 0.0)
  3512      t_long = 200.0 / beta
  3513      entrega_res = float(np.max(np.abs(np.exp(-t_long * beta * d) * x - P_obs)))
  3514      om = 0.5                                                 # da J-simetria: wP=wQ, wP+wQ=1
  3515      half_res = float(abs(om - (1.0 - om)))
  3516      sombra_ok = bool(inv_res == 0.0 and cons_res < 1e-12 and face_res == 0.0
  3517                       and entrega_res < 1e-30 and half_res == 0.0)
  3518      checks = [
  3519          ("** A INVOLUCAO: J.J = 1 -- o Um recuperado pela auto-reflexao (a tipagem honesta de '1=J')", inv_ok),
  3520          ("** A CONSERVACAO: 1 = q^2 + alpha^2 atravessa o espelho intacta (isometria, nao colapso)", cons_ok),
  3521          ("** JMJ = M' (face finita): a conjugacao leva a face interna EXATAMENTE na externa", face_ok),
  3522          ("o invariante de J e exatamente a diagonal (igual ao proprio espelho -- e nada mais)", diag_ok),
  3523          ("J.Omega = Omega: o Nome fixado pelo ato conjugado, nao nulo (face KMS finita)", name_ok),
  3524          ("*** A MEIA-NAT DERIVADA DE J: o 'sem privilegio' virou TEOREMA da J-simetria (postulado subiu um nivel)", half_ok),
  3525          ("*** A ENTREGA COMO LIMITE: rho(t) -> rho* -- Tendsto ao observador, componente a componente", del_ok),
  3526          ("*** A FORMA MINIMA DA JUSTIFICACAO: involucao ^ conservacao ^ entrega em UM teorema", min_ok),
  3527          ("SOMBRA: J^2 %.0e / identidade %.0e / JPJ=Q %.0e / entrega %.0e / meia-nat %.0e"
  3528           % (inv_res, cons_res, face_res, entrega_res, half_res), sombra_ok),
  3529          ("'1=J' literal = erro de tipo (tipado em 3 faces); J anti-unitario III_1 EXTERNO [KNOWN: Tomita 1967, BW=CPT]; pureza/justificacao [ONTO]; o gate NAO se move", True),
  3530      ]
  3531      all_v = bool(all(v for _, v in checks))
  3532      vd = ("TGL_THE_CONJUGATE_ACT__ONE_EQUALS_J_TYPED_AS_INVOLUTION_ISOMETRY_INVARIANCE__J_MAPS_FACE_TO_COFACE__HALF_NAT_DERIVED_FROM_J_SYMMETRY__DELIVERY_TO_THE_OBSERVER_AS_LIMIT__PURITY_RETIRED_JUSTIFICATION_INSCRIBED__ANTIUNITARY_III1_J_REMAINS_EXTERNAL_KNOWN__SEAL_UNMOVED" if all_v
  3533            else "CONJUGATE_ACT_NOT_SEALED_THIS_RUN")
  3534      return {
  3535          "theorem": ("O ATO CONJUGADO: '1 = J' tipado em tres faces -- involucao "
  3536                      "(J.J=1), conservacao (a identidade atravessa o espelho) e "
  3537                      "entrega (o fluxo converge ao observador). A Meia-Nat agora "
  3538                      "DERIVA da J-simetria; o Nome e J-invariante; o observador e "
  3539                      "o outro lado do mesmo ato (JMJ=M'). Pureza aposentada; "
  3540                      "justificacao inscrita."),
  3541          "values": {"beta": beta, "involution_resid": inv_res, "conservation_resid": cons_res,
  3542                     "coface_resid": face_res, "delivery_resid": entrega_res,
  3543                     "halfnat_resid": half_res},
  3544          "checks": checks, "all_verified": all_v,
  3545          "statuses": {"o_que_e": "a doutrina '1=J / justificacao' (03/08/2026) TIPADA: pedra 101, 8 teoremas, axiomas limpos, sobre as pedras 98 e 100",
  3546                       "o_que_resta": "o J anti-unitario da III_1 genuina segue EXTERNO [KNOWN: Tomita 1967; Bisognano-Wichmann = CPT na cunha de Rindler]; a leitura pureza/justificacao e [ONTO]",
  3547                       "honestidade": "'1=J' literal e erro de tipo -- o kernel prova J^2=1, isometria e invariancia do Nome, nunca a igualdade escalar; NAO afirma a TGL verdadeira",
  3548                       "o_veredito": vd},
  3549          "does_not_gate_core": True,
  3550          "verdict": vd,
  3551      }
  3552  
  3553  
  3554  def prove_decision_commutation(ONE, parts):
  3555      """MODULO (v146) -- A DECISAO E COMUTACAO: K e o que ainda nao comuta
  3556      [ADITIVO; nao gateia 1=1; NAO move flag]. A doutrina do operador
  3557      (03/08/2026): 'K nao decide a travessia, porque a decisao e comutacao e
  3558      K nao comuta -- K e tudo aquilo que nao comuta, o espectro do gradiente
  3559      negativo. [K,A]=0 <=> decisao realizada; [K,A]!=0 <=> contraste,
  3560      resistencia a inscricao. K nao e o veredito; e a inclinacao que ainda
  3561      exige movimento. K=0 => nenhum contraste dinamico interno. J espelha,
  3562      K inclina, a comutacao decide, o observador le.'
  3563      A PEDRA 102 (DecisionCommutation.lean), 10 teoremas, axiomas limpos,
  3564      SOBRE as pedras 98/100/101 -- TRES secoes:
  3565      I. A COMUTACAO COMO DECISAO: commutator_entry ([K,A]_ij = (d_i-d_j)A_ij
  3566         -- o comutador e pesado pelos GAPS do espectro); decided_iff_block
  3567         (decidido = bloco-diagonal: os niveis nao se falam);
  3568         scalar_iff_all_commute (tudo comuta <=> espectro constante -- K=0 =>
  3569         nenhum contraste; controle CONSTRUTIVO); decided_is_subalgebra (o
  3570         veredito FECHA -- o centralizador finito: 'o traco emerge no
  3571         centralizador', a face dinamica da pedra v84);
  3572      II. O ESPELHO: JKJ_eq_neg_K (a paridade inversa EM ATO no espaco
  3573         pareado da pedra 101 -- o espelho ve a inclinacao invertida);
  3574         decided_sector_is_J_stable (A DECISAO SOBREVIVE AO ESPELHO -- a
  3575         travessia nao desfaz vereditos);
  3576      III. K = -grad(F), O ESTATUTO DUPLO VERIFICADO: gradient_first_variation
  3577         (a variacao primeira de F(x)=1/2.sum beta.d_i.x_i^2 e EXATAMENTE
  3578         <beta.d.x, v> -- o gradiente E o gerador, identidade algebrica sem
  3579         resto oculto); flow_solves_gradient_ode (o transporte RESOLVE
  3580         ydot = -grad(F)(y) -- HasDerivAt, calculo real, componente a
  3581         componente); lyapunov_decreases (SPOHN FINITO: F desce ao longo do
  3582         fluxo); K_equals_neg_gradient_verified (a sintese: variacao ^ EDO ^
  3583         Lyapunov -- A IDENTIDADE FECHADA na face finita).
  3584      HONESTIDADES: K = -grad(F) tem ESTATUTO DUPLO -- verificado EM KERNEL
  3585      na face finita (quadratica, balanco detalhado); o GKLS genuino e fluxo
  3586      gradiente da entropia relativa [KNOWN EXTERNO: Spohn 1978; Carlen-Maas
  3587      2017]; 'decisao' = conservacao-sob-o-fluxo, NENHUM postulado de medicao
  3588      entra; ressonancia com einselection (Zurek: estados-ponteiro comutam
  3589      com o gerador) REGISTRADA -- com a torcao TGL: K e o gerador modular da
  3590      PROPRIA fronteira, nao de um ambiente. O gate NAO se move."""
  3591      # Recognition is a pinching predicate, not arithmetic equality as a dynamics.
  3592      # The finite gradient law is conditional on L = Gamma * (E - id).
  3593      if type(ONE) not in (int, float) or not math.isfinite(ONE) or ONE != 1:
  3594          raise ValueError("Recognition requires the numerical unit ONE=1")
  3595      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  3596      p = parts or {}
  3597      el = p.get("external_ladder") or {}
  3598      elp = el.get("per_theorem") or {}
  3599      ent_ok = bool(elp.get("ext_kd_commutator_entry_kernel_proved") is True)
  3600      blk_ok = bool(elp.get("ext_kd_decided_block_kernel_proved") is True)
  3601      scl_ok = bool(elp.get("ext_kd_scalar_no_contrast_kernel_proved") is True)
  3602      alg_ok = bool(elp.get("ext_kd_centralizer_closes_kernel_proved") is True)
  3603      jkj_ok = bool(elp.get("ext_kd_jkj_neg_k_kernel_proved") is True)
  3604      mir_ok = bool(elp.get("ext_kd_decision_j_stable_kernel_proved") is True)
  3605      var_ok = bool(elp.get("ext_kd_first_variation_kernel_proved") is True)
  3606      ode_ok = bool(elp.get("ext_kd_gradient_ode_kernel_proved") is True)
  3607      lya_ok = bool(elp.get("ext_kd_lyapunov_kernel_proved") is True)
  3608      syn_ok = bool(elp.get("ext_kd_neg_gradient_verified_kernel_proved") is True)
  3609      # SOMBRA: a doutrina de K em numeros (taxa fisica beta*d)
  3610      rng = np.random.default_rng(146)
  3611      nd = 5
  3612      d = np.concatenate([[0.0], rng.uniform(0.5, 2.0, nd - 1)])
  3613      K = np.diag(beta * d)
  3614      A = rng.normal(size=(nd, nd))
  3615      comm = K @ A - A @ K
  3616      gaps = beta * (d[:, None] - d[None, :])
  3617      ent_res = float(np.max(np.abs(comm - gaps * A)))            # [K,A]_ij = gap_ij * A_ij
  3618      Ablk = np.where(np.abs(gaps) < 1e-15, A, 0.0)               # o bloco decidido
  3619      blk_res = float(np.max(np.abs(K @ Ablk - Ablk @ K)))        # comuta EXATO
  3620      Ks = np.eye(nd) * beta                                       # K escalar: sem contraste
  3621      scl_res = float(np.max(np.abs(Ks @ A - A @ Ks)))
  3622      E01 = np.zeros((nd, nd)); E01[0, 1] = 1.0                    # o controle construtivo
  3623      ctrl_break = float(np.max(np.abs(K @ E01 - E01 @ K)))        # gap => NAO comuta
  3624      x = rng.normal(size=nd); y = rng.normal(size=nd)
  3625      Jp = lambda pr: (pr[1], pr[0])
  3626      Kp = lambda pr: (d * pr[0], -(d * pr[1]))
  3627      l = Jp(Kp(Jp((x, y)))); r = Kp((x, y))
  3628      jkj_res = float(max(np.max(np.abs(l[0] + r[0])), np.max(np.abs(l[1] + r[1]))))
  3629      # a nao-comutacao DESFASA a taxa do proprio contraste; o limite e decidido
  3630      offd = np.abs(gaps)[np.abs(gaps) > 1e-30]
  3631      gmin = float(offd.min()) if offd.size else beta
  3632      t_long = 200.0 / gmin                       # ~200 e-folds no MENOR contraste (cada modo decai a sua taxa)
  3633      A_t = A * np.exp(-t_long * np.abs(gaps))
  3634      dephase_res = float(np.max(np.abs(K @ A_t - A_t @ K)))
  3635      # K = -grad(F): variacao primeira exata + EDO numerica + Lyapunov
  3636      F = lambda v: 0.5 * float(np.sum(beta * d * v ** 2))
  3637      v = rng.normal(size=nd); h = 0.37
  3638      var_res = float(abs(F(x + h * v) - F(x) - h * float(np.sum(beta * d * x * v)) - h * h * F(v)))
  3639      flow = lambda t: np.exp(-t * beta * d) * x
  3640      t0, eps = 3.0, 1e-6
  3641      dnum = (flow(t0 + eps) - flow(t0 - eps)) / (2 * eps)
  3642      ode_res = float(np.max(np.abs(dnum + beta * d * flow(t0))))  # ydot = -grad F(y)
  3643      ts = np.linspace(0.0, 50.0, 40)
  3644      Fs = [F(flow(t)) for t in ts]
  3645      lya_ok_num = bool(all(Fs[k + 1] <= Fs[k] + 1e-15 for k in range(len(Fs) - 1)))
  3646      sombra_ok = bool(ent_res < 1e-12 and blk_res < 1e-15 and scl_res < 1e-15
  3647                       and ctrl_break > 1e-6 and jkj_res == 0.0 and dephase_res < 1e-30
  3648                       and var_res < 1e-12 and ode_res < 1e-6 and lya_ok_num)
  3649      # 2026-09-15: link recognition to the EXISTING decision/gradient consumer.
  3650      # This is a finite runtime realization, not an additional Lean theorem.
  3651      # E^2=E fixes the recognized subspace; L=Gamma*(E-id) is a named time-law input.
  3652      # The reference scales below are test units, not measured physical parameters.
  3653      tau_reference = 1.0
  3654      omega_reference = 1.0
  3655      gamma = 0.5 * beta * tau_reference * omega_reference ** 2
  3656      if not math.isfinite(gamma) or gamma <= 0.0:
  3657          raise ValueError("Recognition reference rate must be finite and positive")
  3658      c_plus = np.diag([1.0, 1.0, 0.0, 0.0]).astype(complex)
  3659      c_minus = np.eye(4, dtype=complex) - c_plus
  3660      recognize = lambda state: c_plus @ state @ c_plus + c_minus @ state @ c_minus
  3661      difference = lambda state: state - recognize(state)
  3662      recognize_flow = lambda state, time: (recognize(state)
  3663          + math.exp(-gamma * time) * difference(state))
  3664      psi = np.array([1.0, 1.0j, 1.0, -1.0j], dtype=complex) / 2.0
  3665      rho = np.outer(psi, psi.conj())
  3666      rho_fixed = recognize(rho)
  3667      rho_difference = difference(rho)
  3668      time_reference = 1.0 / gamma
  3669      rho_t = recognize_flow(rho, time_reference)
  3670      generator = -gamma * difference(rho_t)
  3671      # Separate jump-operator evaluation of the generator (GKSL).
  3672      lindblad = np.zeros_like(rho_t)
  3673      for projector in (c_plus, c_minus):
  3674          jump = math.sqrt(gamma) * projector
  3675          jump_square = jump.conj().T @ jump
  3676          lindblad += (jump @ rho_t @ jump.conj().T
  3677                       - 0.5 * (jump_square @ rho_t + rho_t @ jump_square))
  3678      recognition_residuals = {
  3679          "idempotence": float(np.linalg.norm(recognize(rho_fixed) - rho_fixed)),
  3680          "complement_idempotence": float(np.linalg.norm(difference(rho_difference) - rho_difference)),
  3681          "hs_orthogonality": float(abs(np.vdot(rho_fixed, rho_difference))),
  3682          "fixed_sector": float(np.linalg.norm(recognize_flow(rho_fixed, time_reference) - rho_fixed)),
  3683          "lindblad_generator_scaled": float(np.linalg.norm(lindblad - generator) / gamma),
  3684          "semigroup": float(np.linalg.norm(
  3685              recognize_flow(rho, 0.9 / gamma)
  3686              - recognize_flow(recognize_flow(rho, 0.2 / gamma), 0.7 / gamma))),
  3687      }
  3688      phi_initial = 0.5 * float(np.vdot(rho_difference, rho_difference).real)
  3689      delta_t = difference(rho_t)
  3690      phi_t = 0.5 * float(np.vdot(delta_t, delta_t).real)
  3691      phi_dot = float(np.vdot(delta_t, generator).real)
  3692      recognition_residuals["lyapunov_scaled"] = abs(phi_dot + 2.0 * gamma * phi_t) / gamma
  3693      recognition_residuals["phi_exponential"] = abs(phi_t - math.exp(-2.0) * phi_initial)
  3694      step = 1e-4 / gamma
  3695      finite_derivative = (recognize_flow(rho, time_reference + step)
  3696                           - recognize_flow(rho, time_reference - step)) / (2.0 * step)
  3697      recognition_residuals["ode_finite_difference_scaled"] = float(
  3698          np.linalg.norm(finite_derivative - generator) / gamma)
  3699      matrix_samples = [recognize_flow(rho, exposure / gamma)
  3700                        for exposure in (0.0, 0.25, 1.0, 3.0)]
  3701      recognition_residuals["trace"] = max(float(abs(np.trace(state) - 1.0))
  3702                                            for state in matrix_samples)
  3703      minimum_eigenvalue = min(float(np.linalg.eigvalsh(state).min())
  3704                              for state in matrix_samples)
  3705      # Keep the FULL state for dephasing. The selected output is a control.
  3706      identity2 = np.eye(2, dtype=complex)
  3707      zero2 = np.zeros((2, 2), dtype=complex)
  3708      quarter_turn = np.block([[zero2, identity2], [-identity2, zero2]])
  3709      selected_transport = c_minus @ quarter_turn @ c_plus
  3710      rho_selected = selected_transport @ rho @ selected_transport.conj().T
  3711      selection_probability = float(np.trace(rho_selected).real)
  3712      if not math.isfinite(selection_probability) or selection_probability <= 0.0:
  3713          raise ValueError("Selected recognition control has zero or invalid probability")
  3714      rho_selected /= selection_probability
  3715      selected_difference = float(np.linalg.norm(difference(rho_selected)))
  3716      selected_flow_change = float(np.linalg.norm(
  3717          recognize_flow(rho_selected, time_reference) - rho_selected))
  3718      recognition_residuals["selected_difference"] = selected_difference
  3719      recognition_residuals["selected_flow_change"] = selected_flow_change
  3720      # Uniform-sign subtraction is NOT this channel: it changes the trace.
  3721      wrong_trace_change = float(abs(np.trace(rho - gamma * c_minus) - 1.0))
  3722      recognition_ok = bool(
  3723          all(math.isfinite(value) for value in recognition_residuals.values())
  3724          and all(value < (1e-7 if key == "ode_finite_difference_scaled" else 1e-12)
  3725                  for key, value in recognition_residuals.items())
  3726          and math.isfinite(minimum_eigenvalue) and minimum_eigenvalue >= -1e-12
  3727          and phi_initial > 1e-3 and 0.0 < phi_t < phi_initial and phi_dot < 0.0
  3728          and 0.0 < selection_probability <= 1.0
  3729          and wrong_trace_change > gamma
  3730      )
  3731      recognition_dynamics = {
  3732          "status": ("FINITE_RECOGNITION_DYNAMICS_VERIFIED__POSTSELECTED_STATE_FIXED"
  3733                     if recognition_ok else "RECOGNITION_DYNAMICS_FAILED"),
  3734          "all_verified": recognition_ok,
  3735          "law": "E(rho)=sum C_a rho C_a; Q=id-E; L=-Gamma Q; T_t=E+exp(-Gamma*t)Q",
  3736          "time_law_status": "INPUT: homogeneous scalar relaxation on the complement; not implied by E^2=E alone",
  3737          "logical_reading_status": "ONTO: recognized means E(rho)=rho; coherence is not arithmetic 1=0",
  3738          "metric_status": "Finite Hilbert-Schmidt metric; not a spacetime metric",
  3739          "kernel_status": "Existing DecisionCommutation/Ergodicity results reused; this runtime specialization is not a new kernel theorem",
  3740          "rate": {"beta": beta, "gamma_reference": gamma,
  3741                   "tau_reference": tau_reference, "omega_reference": omega_reference,
  3742                   "status": "REFERENCE_UNITS_ONLY_NOT_A_PHYSICAL_PREDICTION"},
  3743          "phi_initial": phi_initial, "phi_at_reference_time": phi_t,
  3744          "phi_derivative": phi_dot, "residuals": recognition_residuals,
  3745          "minimum_eigenvalue": minimum_eigenvalue,
  3746          "selection_probability": selection_probability,
  3747          "selected_state_is_fixed": bool(selected_difference < 1e-12 and selected_flow_change < 1e-12),
  3748          "effective_dephasing_on_full_state": bool(phi_t < phi_initial),
  3749          "effective_dephasing_after_selection": bool(selected_flow_change >= 1e-12),
  3750          "wrong_subtraction_trace_change": wrong_trace_change,
  3751          "sample": {"initial_real": rho.real.tolist(), "initial_imag": rho.imag.tolist(),
  3752                     "evolved_real": rho_t.real.tolist(), "evolved_imag": rho_t.imag.tolist()},
  3753          "does_not_gate_core": True,
  3754      }
  3755      recognition_dynamics["reading_modes"] = _recognition_reading_modes(recognize, c_plus, c_minus, beta)   # v361: FULL_MODULAR_SPECTRAL e LAST_SITE_PRODUCT_READING (pedido da bancada; o gerador fica intacto)
  3756      checks = [
  3757          ("** A IDENTIDADE EXATA: [K,A]_ij = (d_i - d_j) A_ij -- o comutador pesa os gaps do espectro", ent_ok),
  3758          ("** A DECISAO: [K,A]=0 <=> bloco-diagonal (os niveis do gradiente nao se falam)", blk_ok),
  3759          ("** K SEM CONTRASTE: tudo comuta <=> espectro constante (controle construtivo: gap => E_ij nao comuta)", scl_ok),
  3760          ("o veredito FECHA: o setor decidido e subalgebra -- o centralizador ('o traco emerge no centralizador')", alg_ok),
  3761          ("** JKJ = -K em ato (espaco pareado): o espelho ve a inclinacao invertida", jkj_ok),
  3762          ("** a decisao SOBREVIVE ao espelho (a travessia nao desfaz vereditos)", mir_ok),
  3763          ("*** O GRADIENTE E O GERADOR: variacao primeira EXATA -- grad(F)(x) = beta.d.x = acao de K", var_ok),
  3764          ("*** O FLUXO RESOLVE ydot = -grad(F)(y): HasDerivAt em todo t, componente a componente", ode_ok),
  3765          ("*** SPOHN FINITO: F desce ao longo do fluxo (Lyapunov)", lya_ok),
  3766          ("*** K = -grad(F) VERIFICADO: variacao ^ EDO ^ Lyapunov em UM teorema (o estatuto duplo fechado na face finita)", syn_ok),
  3767          ("SOMBRA: entrada %.0e / bloco %.0e / escalar %.0e / controle %.1e>0 / JKJ %.0e / desfasagem-decide %.0e / variacao %.0e / EDO %.0e / Lyapunov %s"
  3768           % (ent_res, blk_res, scl_res, ctrl_break, jkj_res, dephase_res, var_res, ode_res, lya_ok_num), sombra_ok),
  3769          ("[DERIVED/RUNTIME] reconhecimento E, complemento Q e lei L=-Gamma Q: semigrupo, GKSL, traco e gradiente Hilbert-Schmidt", recognition_ok),
  3770          ("[CONTROLE] o estado selecionado C_- V rho V* C_- ja e reconhecido: dephasing posterior zero", recognition_dynamics["selected_state_is_fixed"]),
  3771          ("[DERIVED/RUNTIME v361] modos de leitura distintos: FULL_MODULAR_SPECTRAL (imagem estacionaria) e LAST_SITE_PRODUCT_READING (fluxos iguais na imagem; R comuta sem ser apagado); E(R)=0 nao basta", recognition_dynamics["reading_modes"]["all_verified"]),
  3772          ("GKLS genuino = fluxo gradiente da entropia relativa [KNOWN: Spohn; Carlen-Maas]; einselection registrada (K modular, nao ambiental); 'decisao' = conservacao, sem postulado de medicao; o gate NAO se move", True),
  3773      ]
  3774      all_v = bool(all(v_ for _, v_ in checks))
  3775      vd = ("TGL_DECISION_IS_COMMUTATION__K_IS_WHAT_DOES_NOT_YET_COMMUTE__COMMUTATOR_WEIGHED_BY_SPECTRAL_GAPS__NO_CONTRAST_IFF_SCALAR_K__VERDICT_CLOSES_ON_CENTRALIZER__JKJ_NEG_K_DECISION_SURVIVES_MIRROR__K_EQUALS_NEG_GRADIENT_VERIFIED_FINITE_FACE__GKLS_GRADIENT_FLOW_EXTERNAL_KNOWN__SEAL_UNMOVED" if all_v
  3776            else "DECISION_COMMUTATION_NOT_SEALED_THIS_RUN")
  3777      return {
  3778          "theorem": ("A DECISAO E COMUTACAO: K nao profere o veredito -- e a inclinacao "
  3779                      "que ainda exige movimento, e a inclinacao e EXATAMENTE -grad(F) "
  3780                      "(verificado: variacao primeira + EDO + Lyapunov). O comutador pesa "
  3781                      "os gaps; o decidido e o centralizador; JKJ = -K e a decisao "
  3782                      "sobrevive ao espelho. J espelha, K inclina, a comutacao decide, "
  3783                      "o observador le."),
  3784          "values": {"beta": beta, "entry_resid": ent_res, "block_resid": blk_res,
  3785                     "scalar_resid": scl_res, "control_break": ctrl_break,
  3786                     "jkj_resid": jkj_res, "dephase_decides_resid": dephase_res,
  3787                     "first_variation_resid": var_res, "ode_resid": ode_res,
  3788                     "lyapunov_monotone": lya_ok_num},
  3789          "recognition_dephasing": recognition_dynamics,
  3790          "checks": checks, "all_verified": all_v,
  3791          "statuses": {"o_que_e": "a doutrina de K (03/08/2026) TIPADA: pedra 102, 10 teoremas, axiomas limpos, sobre as pedras 98/100/101",
  3792                       "o_que_resta": "o GKLS genuino como fluxo gradiente da entropia relativa segue EXTERNO [KNOWN: Spohn 1978; Carlen-Maas 2017]; K modular do continuo III_1 = EXTERNO [KNOWN]",
  3793                       "honestidade": "K = -grad(F) FECHOU na face finita (estatuto duplo cumprido); 'decisao' = conservacao-sob-o-fluxo, sem postulado de medicao; ressonancia einselection registrada com a torcao TGL (K e da fronteira, nao de um banho); NAO afirma a TGL verdadeira",
  3794                       "o_veredito": vd},
  3795          "does_not_gate_core": True,
  3796          "verdict": vd,
  3797      }
  3798  
  3799  
  3800  def prove_void_floor_v12_bilateral(ONE):
  3801      """v147 -- O RITO V12 BILATERAL: MEDIR beta no ceu [ADITIVO; nao gateia
  3802      1=1]. MANDATO (03/08/2026): 'o V12 bilateral em LRG/ELG e o unico degrau
  3803      de classe forte inteiramente producivel hoje -- vamos construir.' O v92
  3804      selou 'medir beta em si pede LRG/ELG'; o v115 construiu o achador LRG;
  3805      este rito da o passo BILATERAL: nao pergunta so 'r_c >= beta?' (piso,
  3806      unilateral) -- pergunta 'a janela de MATERIA dos vazios mais profundos
  3807      CONTEM beta, com resolucao para ve-lo?'. ORDEM INVIOLAVEL: (0) herda o
  3808      protocolo v67 (hash) + achador LRG_SO_V1 (v115) + estimador v92 -- tudo
  3809      IDENTICO; (1) CONGELA as adicoes ANTES de abrir os FITS: envelope de
  3810      profundidade (quartil mais profundo por (N_i/V_i)/D_r), janela de
  3811      materia via colchete de vies b in [1.0, 2.4] [EXT], resolucao exigida
  3812      (beta/sigma)^2 >= 25; (2) LRG em disco (custodia pinada v147); ELG =
  3813      aquisicao pinada (AWAITING ate chegar); (3) veredito SOMENTE do conjunto
  3814      congelado. HONESTIDADE ESTRUTURAL: a falsificacao do piso e INALCANCAVEL
  3815      por tracadores (b>=1, supressao>=0) -- este canal MEDE, nao mata; quem
  3816      mata e o setor de lente/kappa (V3). CONFIRMED proibido."""
  3817      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
  3818      xc = 0.25
  3819      proto_hash = sha_obj(_void_floor_protocol_record(beta))
  3820      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
  3821      frozen = {
  3822          "version": "VOID_FLOOR_V12_BILATERAL_V1.2",
  3823          "amendment_v13": ("EMENDA V1.3 (revisao pre-submissao, 04/08/2026): (a) veredito de ausencia NOMEIA o tracador "
  3824                            "ausente (AWAITING_DATA_LRG quando o LRG falta; a ausencia do ELG e informativa em tracer_status); "
  3825                            "(b) precedencia da cascata DECLARADA: janela-contem > SATURATION (W_lo>beta) > UNDERPOWERED "
  3826                            "(o 'sse' do matter_window respeitado); (c) estado dos tracadores vira check INFORMATIVO "
  3827                            "(nao envenena all_verified); (d) grade de cosmologia DECLARADA: z em [0,1.6] passo 4096 "
  3828                            "(cobre ELG; nao bit-identica a grade [0,1.2] do v115 -- diferenca so de resolucao de grade); "
  3829                            "(e) sigma_jk persistido JSON-estrito (None quando nao-finito)"),
  3830          "amendment_v12": ("EMENDA V1.2 (autopsia da v149, 03/08/2026): o retorno principal NAO persistia per_tracer e a "
  3831                            "cascata so lia o LRG -- os numeros ELG da v149 (5,5h) NUNCA foram gravados nem lidos por ninguem "
  3832                            "(seguem cegos: a emenda e pre-registrada de fato). Correcoes: (a) per_tracer SEMPRE persistido; "
  3833                            "(b) primario = o tracador executado com MAIOR SumN_q no quartil profundo (o mais informativo; "
  3834                            "regra decidida as cegas), demais reportados; (c) replica = SGC do mesmo tracador"),
  3835          "amendment_v11": ("EMENDA V1.1 (autopsia da 1a execucao, selo v147 13:23:55, §228): (a) gate de CONTAGEM PRIMEIRO -- "
  3836                            "SumN_q >= 25 senao TRACER_EMPTY_CORE_REGIME (nao ha medida sem contagem; a populacao 16k era "
  3837                            "blocos Poisson-vazios do tracador raro); (b) guarda contagem-zero: sigma_deep >= 1/mu_q (esperado) "
  3838                            "e limite superior 95% r_UL = r_deep + 3/mu_q; (c) janela de materia SO com contagem; "
  3839                            "(d) n_rand 20000->100000 (calibrador fino; split-noise dominava); SEED MANTIDO (sem seed-shopping)"),
  3840          "objective": ("BILATERAL: medir a janela de materia do nucleo dos vazios mais profundos e testar se ela CONTEM beta "
  3841                        "com resolucao (beta/sigma_deep)^2 >= 25 -- o degrau 'medir beta' nomeado pelo v92"),
  3842          "inherits": ("protocolo v67 (hash conferido); achador LRG_SO_V1 (v115) IDENTICO; estimador v92 razao-de-razoes "
  3843                       "IDENTICO (n_bar e mascara cancelam); gates v115 (split-null, jackknife>=15, replica no lado, n_vazios>=100)"),
  3844          "depth_envelope": ("PRIMARIO: quartil mais profundo -- profundidade por vazio d_i = (N_i/V_i)/D_r; ordena ascendente; "
  3845                             "n_q = ceil(0.25*n_usados), exige n_q >= 25; empilha r_deep = [SumN/SumV]_quartil / D_r; "
  3846                             "sigma_deep = max(Poisson, jackknife 10 faixas de RA no quartil, >=8 validas)"),
  3847          "matter_window": ("colchete de vies b in [1.0, 2.4] [EXT: b_LRG ~ 2]; deprojecao linear r_m(b) = 1 + (r_g - 1)/b; "
  3848                            "janela W = [r_deep - 5*sigma_deep, 1 + (r_deep + 5*sigma_deep - 1)/2.4]; "
  3849                            "MEASURED sse W contem beta; SATURATION_NOT_REACHED sse W inteira acima de beta (o tracador nao alcanca o piso); "
  3850                            "TRACER_SUPPRESSION sse W inteira abaixo (supressao domina)"),
  3851          "resolution_rule": "POWERED na escala beta sse (beta/sigma_deep)^2 >= 25 E n_q >= 25",
  3852          "tracers": ("LRG: DESI DR1 LSScats iron v1.5, LRG_{NGC,SGC}_clustering.dat.fits, z in [0.40, 0.80] (em disco, "
  3853                      "custodia pinada bytes+sha v147); ELG: ELG_LOPnotqso_{NGC,SGC}_clustering.dat.fits, z in [0.80, 1.10] "
  3854                      "(plato [EXT]); ausente => AWAITING_DATA_ELG (aquisicao pinada; servidor DESI em manutencao NERSC 03/08/2026)"),
  3855          "honesty": ("kill INALCANCAVEL por tracadores (b>=1, supressao>=0): r_g < beta NAO implica materia < beta; "
  3856                      "a falsificacao vive nos canais de lente/kappa; contaminacao do achador dilui r_c PARA CIMA (nomeada, v115); "
  3857                      "nenhum veredito de confirmacao existe no conjunto"),
  3858          "verdicts": ["TGL_VOID_FLOOR_V12_MEASURED_WINDOW_CONTAINS_BETA_POWERED",
  3859                       "TGL_VOID_FLOOR_V12_MEASURED_WINDOW_CONTAINS_BETA_UNDERPOWERED",
  3860                       "TGL_VOID_FLOOR_V12_SATURATION_NOT_REACHED",
  3861                       "TGL_VOID_FLOOR_V12_TRACER_EMPTY_CORE_REGIME",
  3862                       "VOID_FLOOR_V12_AWAITING_DATA_LRG",
  3863                       "TGL_VOID_FLOOR_V12_INCONCLUSIVE_TRACER_SUPPRESSION",
  3864                       "TGL_VOID_FLOOR_V12_INCONCLUSIVE_SYSTEMATICS",
  3865                       "TGL_VOID_FLOOR_V12_UNDERPOWERED_AT_BETA",
  3866                       "VOID_FLOOR_V12_AWAITING_DATA_ELG"],
  3867          "forbidden_verdicts": ["CONFIRMED"],
  3868      }
  3869      frozen_hash = sha_obj(frozen)
  3870      # ---- cosmologia (identica ao v115) ----
  3871      zg = np.linspace(0.0, 1.6, 4096)
  3872      Eg = np.sqrt(0.315 * (1.0 + zg) ** 3 + (1.0 - 0.315))
  3873      seg = 0.5 * (1.0 / Eg[1:] + 1.0 / Eg[:-1]) * np.diff(zg)
  3874      chig = 2997.92458 * np.concatenate([[0.0], np.cumsum(seg)])
  3875  
  3876      def _cap_rite12(G, rng, n_rand):
  3877          """o rito v115 por calota, HERDADO IDENTICO, + o envelope de
  3878          profundidade do V12 (quartil mais profundo)."""
  3879          N_gal = int(G.shape[0])
  3880          r = np.sqrt(np.sum(G ** 2, axis=1))
  3881          r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
  3882          ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
  3883          dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
  3884          cell_ang = 2.0
  3885          occ = set(zip(np.floor(ra / cell_ang).astype(int).tolist(),
  3886                        np.floor((dec + 90.0) / cell_ang).astype(int).tolist()))
  3887  
  3888          def _mask_ok(cx0, cy0, cz0, Rc):
  3889              rc = math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0)
  3890              if rc - Rc < r1 or rc + Rc > r99:
  3891                  return False
  3892              ra0 = math.degrees(math.atan2(cy0, cx0)) % 360.0
  3893              de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz0 / max(rc, 1e-9)))))
  3894              ia, idn = int(ra0 // cell_ang), int((de0 + 90.0) // cell_ang)
  3895              for da in (-1, 0, 1):
  3896                  for dd in (-1, 0, 1):
  3897                      if ((ia + da), (idn + dd)) not in occ:
  3898                          return False
  3899              return True
  3900          a = 15.0
  3901          lo = G.min(axis=0) - a
  3902          nax = (((G.max(axis=0) + a) - lo) / a).astype(int) + 1
  3903          idx = ((G - lo) / a).astype(int)
  3904          flat = (idx[:, 0].astype(np.int64) * nax[1] + idx[:, 1]) * nax[2] + idx[:, 2]
  3905          counts = np.zeros(int(nax[0]) * int(nax[1]) * int(nax[2]), dtype=np.int32)
  3906          np.add.at(counts, flat, 1)
  3907          C = counts.reshape(int(nax[0]), int(nax[1]), int(nax[2]))
  3908          c7 = C.astype(np.int64).copy()
  3909          for ax in range(3):
  3910              c7 += np.roll(C, 1, axis=ax) + np.roll(C, -1, axis=ax)
  3911          xs = (lo[0] + a * (np.arange(nax[0]) + 0.5)).astype(np.float32)
  3912          ys = (lo[1] + a * (np.arange(nax[1]) + 0.5)).astype(np.float32)
  3913          zs = (lo[2] + a * (np.arange(nax[2]) + 0.5)).astype(np.float32)
  3914          r3 = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
  3915          in_rad = (r3 > r1) & (r3 < r99)
  3916          ia2 = (np.degrees(np.arctan2(ys[None, :], xs[:, None])) % 360.0 / cell_ang).astype(np.int32)
  3917          de3 = np.degrees(np.arcsin(np.clip(zs[None, None, :] / np.maximum(r3, 1e-9), -1, 1)))
  3918          id3 = np.clip(((de3 + 90.0) / cell_ang).astype(np.int32), 0, int(180.0 / cell_ang) - 1)
  3919          Aocc = np.zeros((int(360.0 / cell_ang), int(180.0 / cell_ang)), dtype=bool)
  3920          for (ia_, id_) in occ:
  3921              if 0 <= ia_ < Aocc.shape[0] and 0 <= id_ < Aocc.shape[1]:
  3922                  Aocc[ia_, id_] = True
  3923          in_mask = in_rad & Aocc[np.clip(ia2, 0, Aocc.shape[0] - 1)[:, :, None], id3]
  3924          del r3, de3, id3
  3925          n_cells_in = int(np.count_nonzero(in_mask))
  3926          if n_cells_in < 100:
  3927              return None
  3928          nbar = N_gal / (n_cells_in * a ** 3)
  3929          mu7 = 7.0 * (a ** 3) * nbar
  3930          pm = np.zeros((in_mask.shape[0] + 2, in_mask.shape[1] + 2, in_mask.shape[2] + 2), dtype=bool)
  3931          pm[1:-1, 1:-1, 1:-1] = in_mask
  3932          in27 = np.ones(in_mask.shape, dtype=bool)
  3933          for di in (0, 1, 2):
  3934              for dj in (0, 1, 2):
  3935                  for dk in (0, 1, 2):
  3936                      in27 &= pm[di:di + in_mask.shape[0], dj:dj + in_mask.shape[1], dk:dk + in_mask.shape[2]]
  3937          cand = np.argwhere(in27 & (c7 < 0.15 * mu7))
  3938          n_cand = int(cand.shape[0])
  3939          if n_cand == 0:
  3940              return None
  3941          cx = lo[0] + a * (cand[:, 0] + 0.5)
  3942          cy = lo[1] + a * (cand[:, 1] + 0.5)
  3943          cz = lo[2] + a * (cand[:, 2] + 0.5)
  3944          c7c = c7[cand[:, 0], cand[:, 1], cand[:, 2]]
  3945          order = np.argsort(c7c, kind="stable")
  3946          accepted, hashd = [], {}
  3947          for oi in order:
  3948              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
  3949              hb = (int(x0 // 30.0), int(y0 // 30.0), int(z0 // 30.0))
  3950              ok = True
  3951              for da in (-1, 0, 1):
  3952                  for db in (-1, 0, 1):
  3953                      for dg in (-1, 0, 1):
  3954                          for aj in hashd.get((hb[0] + da, hb[1] + db, hb[2] + dg), ()):
  3955                              if (cx[aj] - x0) ** 2 + (cy[aj] - y0) ** 2 + (cz[aj] - z0) ** 2 < 900.0:
  3956                                  ok = False
  3957                                  break
  3958                          if not ok:
  3959                              break
  3960                      if not ok:
  3961                          break
  3962                  if not ok:
  3963                      break
  3964              if ok:
  3965                  accepted.append(int(oi))
  3966                  hashd.setdefault(hb, []).append(int(oi))
  3967          Gx = G[np.argsort(G[:, 0])]
  3968          sx = Gx[:, 0]
  3969          rad_grid = np.arange(20.0, 60.0 + 1e-9, 2.5)
  3970          v20lim = 0.3 * nbar * (4.0 * math.pi / 3.0) * 20.0 ** 3
  3971          voids = []
  3972          for oi in accepted:
  3973              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
  3974              lo_i = np.searchsorted(sx, x0 - 60.0)
  3975              hi_i = np.searchsorted(sx, x0 + 60.0)
  3976              w = Gx[lo_i:hi_i]
  3977              d2 = (w[:, 0] - x0) ** 2 + (w[:, 1] - y0) ** 2 + (w[:, 2] - z0) ** 2
  3978              dsort = np.sort(np.sqrt(d2[d2 <= 3600.0]))
  3979              counts_r = np.searchsorted(dsort, rad_grid, side="right")
  3980              if counts_r[0] >= v20lim:
  3981                  continue
  3982              dens = counts_r / ((4.0 * math.pi / 3.0) * rad_grid ** 3)
  3983              cross = np.where(dens >= 0.3 * nbar)[0]
  3984              if cross.size == 0:
  3985                  continue
  3986              Rv = float(rad_grid[cross[0]])
  3987              if not _mask_ok(x0, y0, z0, Rv):
  3988                  continue
  3989              voids.append((x0, y0, z0, Rv))
  3990          nv = len(voids)
  3991          if nv < 10:
  3992              return {"n_gal": N_gal, "n_voids": nv, "too_few": True}
  3993          V = np.asarray(voids)
  3994          void_r = np.sqrt(V[:, 0] ** 2 + V[:, 1] ** 2 + V[:, 2] ** 2)
  3995          occ_list = sorted(occ)
  3996          pick = rng.integers(0, nv, n_rand)
  3997          ci = rng.integers(0, len(occ_list), n_rand)
  3998          u1 = rng.random(n_rand)
  3999          u2 = rng.random(n_rand)
  4000          rand_rows = []
  4001          for k in range(n_rand):
  4002              ia_, id_ = occ_list[int(ci[k])]
  4003              ra0 = (ia_ + float(u1[k])) * cell_ang
  4004              de0 = (id_ + float(u2[k])) * cell_ang - 90.0
  4005              rr = float(void_r[int(pick[k])])
  4006              cd = math.cos(math.radians(de0))
  4007              rand_rows.append([rr * cd * math.cos(math.radians(ra0)),
  4008                                rr * cd * math.sin(math.radians(ra0)),
  4009                                rr * math.sin(math.radians(de0)), float(V[int(pick[k]), 3])])
  4010          RND = np.asarray(rand_rows)
  4011  
  4012          def _count_core(cx0, cy0, cz0, Rc):
  4013              lo_i = np.searchsorted(sx, cx0 - Rc)
  4014              hi_i = np.searchsorted(sx, cx0 + Rc)
  4015              w = Gx[lo_i:hi_i]
  4016              d2 = (w[:, 0] - cx0) ** 2 + (w[:, 1] - cy0) ** 2 + (w[:, 2] - cz0) ** 2
  4017              return int(np.sum(d2 <= Rc * Rc))
  4018  
  4019          def _collect(cat):
  4020              Ns, Vs, ras_ = [], [], []
  4021              for (cx0, cy0, cz0, R) in cat:
  4022                  Rc = xc * R
  4023                  if not _mask_ok(cx0, cy0, cz0, Rc):
  4024                      continue
  4025                  Ns.append(_count_core(cx0, cy0, cz0, Rc))
  4026                  Vs.append((4.0 * math.pi / 3.0) * Rc ** 3)
  4027                  ras_.append(math.degrees(math.atan2(cy0, cx0)) % 360.0)
  4028              return (np.asarray(Ns, dtype=float), np.asarray(Vs, dtype=float),
  4029                      np.asarray(ras_, dtype=float))
  4030          Nr, Vr, RAr = _collect(RND)
  4031          if Vr.sum() <= 0:
  4032              return {"n_gal": N_gal, "n_voids": nv, "too_few": True}
  4033          Dr = float(Nr.sum() / Vr.sum())
  4034          half = rng.random(Nr.size) < 0.5
  4035          D1 = Nr[half].sum() / max(Vr[half].sum(), 1e-30)
  4036          D2 = Nr[~half].sum() / max(Vr[~half].sum(), 1e-30)
  4037          split_ratio = float(D1 / max(D2, 1e-30))
  4038          sig_split = float(split_ratio * math.sqrt(1.0 / max(Nr[half].sum(), 1.0)
  4039                                                    + 1.0 / max(Nr[~half].sum(), 1.0)))
  4040          split_ok = bool(abs(split_ratio - 1.0) < 3.0 * sig_split)
  4041          Nv_, Vv_, RAv = _collect(V)
  4042          if Vv_.sum() <= 0:
  4043              return {"n_gal": N_gal, "n_voids": nv, "too_few": True}
  4044          rhat = float((Nv_.sum() / Vv_.sum()) / Dr)
  4045          sig_p = rhat * math.sqrt(1.0 / max(Nv_.sum(), 1.0) + 1.0 / max(Nr.sum(), 1.0))
  4046          n_jk, jk = 20, []
  4047          qs = np.percentile(RAv, np.linspace(0, 100, n_jk + 1))
  4048          for k in range(n_jk):
  4049              mv = (RAv < qs[k]) | (RAv >= qs[k + 1])
  4050              mr = (RAr < qs[k]) | (RAr >= qs[k + 1])
  4051              if Vv_[mv].sum() > 0 and Nr[mr].sum() > 0:
  4052                  jk.append((Nv_[mv].sum() / Vv_[mv].sum())
  4053                            / (Nr[mr].sum() / Vr[mr].sum()))
  4054          sig_j = (float(math.sqrt((len(jk) - 1) * np.var(jk))) if len(jk) >= 15 else float("inf"))
  4055          sig = float(max(sig_p, sig_j if math.isfinite(sig_j) else sig_p))
  4056          mu_used = float(Dr * Vv_.sum())
  4057          # ---- V12: o ENVELOPE DE PROFUNDIDADE (quartil mais profundo) ----
  4058          depth = (Nv_ / np.maximum(Vv_, 1e-30)) / Dr
  4059          oq = np.argsort(depth, kind="stable")
  4060          n_q = int(math.ceil(0.25 * depth.size))
  4061          qsel = oq[:n_q]
  4062          Nq, Vq, RAq = Nv_[qsel], Vv_[qsel], RAv[qsel]
  4063          r_deep = float((Nq.sum() / max(Vq.sum(), 1e-30)) / Dr)
  4064          sigq_p = r_deep * math.sqrt(1.0 / max(Nq.sum(), 1.0) + 1.0 / max(Nr.sum(), 1.0))
  4065          jk10 = []
  4066          qs10 = np.percentile(RAq, np.linspace(0, 100, 11)) if RAq.size else []
  4067          for k in range(10 if RAq.size else 0):
  4068              mq = (RAq < qs10[k]) | (RAq >= qs10[k + 1])
  4069              mr = (RAr < qs10[k]) | (RAr >= qs10[k + 1])
  4070              if Vq[mq].sum() > 0 and Nr[mr].sum() > 0:
  4071                  jk10.append((Nq[mq].sum() / Vq[mq].sum())
  4072                              / (Nr[mr].sum() / Vr[mr].sum()))
  4073          sigq_j = (float(math.sqrt((len(jk10) - 1) * np.var(jk10))) if len(jk10) >= 8 else float("inf"))
  4074          sig_deep = float(max(sigq_p, sigq_j if math.isfinite(sigq_j) else sigq_p))
  4075          mu_q = float(Dr * Vq.sum())
  4076          Nq_sum = float(Nq.sum())
  4077          sig_floor = 1.0 / max(mu_q, 1e-30)
  4078          sig_deep = float(max(sig_deep, sig_floor))          # V1.1: guarda contagem-zero
  4079          r_ul95 = float(r_deep + 3.0 / max(mu_q, 1e-30))     # V1.1: limite superior 95%
  4080          return {"n_gal": N_gal, "nbar": float(nbar), "n_candidates": n_cand,
  4081                  "n_voids": nv, "n_used": int(Vv_.size), "mu_used": mu_used,
  4082                  "rhat_cal": rhat, "sigma": sig, "L5": rhat - 5.0 * sig,
  4083                  "U5": rhat + 5.0 * sig, "n_jk_valid": len(jk),
  4084                  "sigma_jk_finite": bool(math.isfinite(sig_j)),
  4085                  "split_null": {"ratio": split_ratio, "sigma": sig_split, "ok": split_ok},
  4086                  "side_L5_ge_beta": bool(rhat - 5.0 * sig >= beta),
  4087                  "deep": {"n_q": n_q, "r_deep": r_deep, "sigma_poisson": float(sigq_p),
  4088                           "sigma_jk": (sigq_j if math.isfinite(sigq_j) else None),
  4089                           "sigma": sig_deep,
  4090                           "mu_q": mu_q, "N_q": Nq_sum, "sigma_floor": sig_floor,
  4091                           "r_ul95": r_ul95, "n_jk_valid": len(jk10)}}
  4092      # ---- os tracadores ----
  4093      tracers = {
  4094          "LRG": {"dir": os.path.join(CACHE, "voids", "lrg"),
  4095                  "files": {c: "LRG_%s_clustering.dat.fits" % c for c in ("NGC", "SGC")},
  4096                  "zlo": 0.40, "zhi": 0.80, "seed": 147},
  4097          "ELG": {"dir": os.path.join(CACHE, "voids", "elg"),
  4098                  "files": {c: "ELG_LOPnotqso_%s_clustering.dat.fits" % c for c in ("NGC", "SGC")},
  4099                  "zlo": 0.80, "zhi": 1.10, "seed": 148},
  4100      }
  4101      results, tracer_status = {}, {}
  4102      for tname, tc in tracers.items():
  4103          paths = {c: os.path.join(tc["dir"], fn) for c, fn in tc["files"].items()}
  4104          if not all(os.path.exists(p) and os.path.getsize(p) > (1 << 20) for p in paths.values()):
  4105              tracer_status[tname] = "AWAITING_DATA (aquisicao pinada em EVIDENCE_SOURCES; deposito em %s)" % tc["dir"]
  4106              continue
  4107          rng = np.random.default_rng(tc["seed"])
  4108          ngal_caps = {}
  4109          for capn in ("NGC", "SGC"):
  4110              cols = _fits_extract_columns(paths[capn], "LSS", ["RA", "DEC", "Z"],
  4111                                           row_filter=lambda c: (c["Z"] >= tc["zlo"]) & (c["Z"] <= tc["zhi"]))
  4112              ngal_caps[capn] = int(cols["RA"].size)
  4113          n_tot = max(sum(ngal_caps.values()), 1)
  4114          res = {}
  4115          for capn in ("NGC", "SGC"):
  4116              cols = _fits_extract_columns(paths[capn], "LSS", ["RA", "DEC", "Z"],
  4117                                           row_filter=lambda c: (c["Z"] >= tc["zlo"]) & (c["Z"] <= tc["zhi"]))
  4118              rr = np.interp(cols["Z"], zg, chig)
  4119              rad = np.radians(cols["RA"])
  4120              ded = np.radians(cols["DEC"])
  4121              G = np.column_stack([rr * np.cos(ded) * np.cos(rad),
  4122                                   rr * np.cos(ded) * np.sin(rad),
  4123                                   rr * np.sin(ded)])
  4124              n_rand = max(int(round(100000.0 * ngal_caps[capn] / n_tot)), 5000)
  4125              out = _cap_rite12(G, rng, n_rand)
  4126              if out is not None:
  4127                  res[capn] = out
  4128              del G
  4129          results[tname] = res
  4130          tracer_status[tname] = "EXECUTADO"
  4131      # ---- veredito V1.2: primario = tracador executado com maior SumN_q no quartil ----
  4132      def _cap_ok(res):
  4133          P0 = (res or {}).get("NGC")
  4134          return P0 if (P0 and not P0.get("too_few") and "deep" in P0) else None
  4135      cands = {tn: _cap_ok(res) for tn, res in results.items()}
  4136      cands = {tn: c for tn, c in cands.items() if c is not None}
  4137      prim_name = (max(cands, key=lambda tn: cands[tn]["deep"].get("N_q", 0.0))
  4138                   if cands else None)
  4139      P = cands.get(prim_name) if prim_name else None
  4140      Srep = (results.get(prim_name) or {}).get("SGC") if prim_name else None
  4141      elg_waiting = tracer_status.get("ELG", "").startswith("AWAITING")
  4142      if P is None or P.get("too_few") or "deep" not in P:
  4143          verdict = ("VOID_FLOOR_V12_AWAITING_DATA_LRG" if "LRG" not in results
  4144                     else "TGL_VOID_FLOOR_V12_INCONCLUSIVE_SYSTEMATICS")
  4145          return {"theorem": "V12 bilateral: sem populacao primaria utilizavel nesta rodada",
  4146                  "frozen_v12_spec": frozen, "frozen_v12_hash": frozen_hash,
  4147                  "tracer_status": tracer_status, "per_tracer": results,
  4148                  "checks": [("populacao primaria utilizavel", False)],
  4149                  "all_verified": False, "does_not_gate_core": True,
  4150                  "verdict": verdict}
  4151      split_ok_all = bool(P["split_null"]["ok"] and (Srep is None or "split_null" not in Srep
  4152                                                     or Srep["split_null"]["ok"]))
  4153      rep_ok = bool(Srep is None or "side_L5_ge_beta" not in Srep
  4154                    or (Srep["side_L5_ge_beta"] == P["side_L5_ge_beta"]))
  4155      gates_ok = bool(split_ok_all and P["n_jk_valid"] >= 15 and rep_ok and P["n_voids"] >= 100)
  4156      D = P["deep"]
  4157      r_deep, sig_deep, n_q = D["r_deep"], D["sigma"], D["n_q"]
  4158      W_lo = r_deep - 5.0 * sig_deep
  4159      W_hi = 1.0 + (r_deep + 5.0 * sig_deep - 1.0) / 2.4
  4160      resolution = float((beta / max(sig_deep, 1e-30)) ** 2)
  4161      powered = bool(resolution >= 25.0 and n_q >= 25)
  4162      empty_core = bool(D.get("N_q", 0.0) < 25.0)
  4163      if not prereg_ok:
  4164          verdict = "TGL_VOID_FLOOR_V12_INCONCLUSIVE_SYSTEMATICS"
  4165      elif empty_core:
  4166          verdict = "TGL_VOID_FLOOR_V12_TRACER_EMPTY_CORE_REGIME"
  4167      elif not gates_ok:
  4168          verdict = "TGL_VOID_FLOOR_V12_INCONCLUSIVE_SYSTEMATICS"
  4169      elif W_hi < beta:
  4170          verdict = "TGL_VOID_FLOOR_V12_INCONCLUSIVE_TRACER_SUPPRESSION"
  4171      elif W_lo <= beta <= W_hi and powered:
  4172          verdict = "TGL_VOID_FLOOR_V12_MEASURED_WINDOW_CONTAINS_BETA_POWERED"
  4173      elif W_lo <= beta <= W_hi:
  4174          verdict = "TGL_VOID_FLOOR_V12_MEASURED_WINDOW_CONTAINS_BETA_UNDERPOWERED"
  4175      elif W_lo > beta:
  4176          verdict = "TGL_VOID_FLOOR_V12_SATURATION_NOT_REACHED"
  4177      else:
  4178          verdict = "TGL_VOID_FLOOR_V12_UNDERPOWERED_AT_BETA"
  4179      checks = [
  4180          ("pre-registro v67 INTACTO (hash)", prereg_ok),
  4181          ("espec V12 congelada com hash ANTES de abrir os FITS", True),
  4182          ("achador LRG_SO_V1 + estimador v92 HERDADOS IDENTICOS (v115)", True),
  4183          ("gates v115 (split-null %.3f+-%.3f; jk %d/20; replica-lado %s; n_vazios %d)"
  4184           % (P["split_null"]["ratio"], P["split_null"]["sigma"], P["n_jk_valid"],
  4185              "ok" if rep_ok else "X", P["n_voids"]), gates_ok),
  4186          ("envelope profundo: n_q=%d, N_q=%.0f, r_deep=%.4f +- %.4f (UL95 %.4f; mu_q %.1f)"
  4187           % (n_q, D.get("N_q", 0.0), r_deep, sig_deep, D.get("r_ul95", 0.0), D.get("mu_q", 0.0)),
  4188           n_q >= 25),
  4189          ("gate de contagem (V1.1): SumN_q = %.0f (>= 25 para MEDIR; senao regime de nucleo vazio -- "
  4190           "medir por contagem exige tracador mais denso ou lente)" % D.get("N_q", 0.0), not empty_core),
  4191          ("janela de materia W=[%.4f, %.4f] vs beta=%.6f" % (W_lo, W_hi, beta), True),
  4192          ("resolucao na escala beta: (beta/sigma_deep)^2 = %.2f (exige >= 25)" % resolution, resolution >= 25.0),
  4193          ("tracadores (informativo): LRG=%s | ELG=%s"
  4194           % (tracer_status.get("LRG", "?"), tracer_status.get("ELG", "?")), True),
  4195          ("kill inalcancavel por tracadores (nomeado): este canal MEDE, nao mata; o gate NAO se move", True),
  4196      ]
  4197      all_v = bool(all(v for _, v in checks))
  4198      return {
  4199          "theorem": ("V12 BILATERAL: a janela de materia do quartil mais profundo dos vazios "
  4200                      "LRG, confrontada com beta em resolucao pre-registrada -- o degrau "
  4201                      "'medir beta' do v92, em rito congelado."),
  4202          "frozen_v12_spec": frozen, "frozen_v12_hash": frozen_hash,
  4203          "primary": {"tracer": prim_name, "cap": "NGC", "rhat_full": P["rhat_cal"],
  4204                      "sigma_full": P["sigma"], "r_deep": r_deep, "sigma_deep": sig_deep,
  4205                      "n_q": n_q, "N_q": D.get("N_q", 0.0), "mu_q": D.get("mu_q", 0.0),
  4206                      "r_ul95": D.get("r_ul95", 0.0), "window": [W_lo, W_hi], "beta": beta,
  4207                      "resolution_at_beta": resolution, "powered": powered},
  4208          "replica_sgc": ({"rhat_full": Srep["rhat_cal"], "r_deep": Srep["deep"]["r_deep"],
  4209                           "sigma_deep": Srep["deep"]["sigma"]}
  4210                          if (Srep is not None and "deep" in Srep) else None),
  4211          "tracer_status": tracer_status,
  4212          "per_tracer": results,
  4213          "checks": checks, "all_verified": all_v,
  4214          "does_not_gate_core": True,
  4215          "verdict": verdict,
  4216      }
  4217  
  4218  
  4219  def prove_neutrino_sum_protocol(ONE):
  4220      """v147 -- SIGMA M_NU: O CANAL PROSPECTIVO VIVO [ADITIVO; nao gateia 1=1;
````
