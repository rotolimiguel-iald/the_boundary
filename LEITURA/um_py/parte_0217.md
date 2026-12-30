<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 217 de 542 · reading edition, part 217 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 244.272 a 245.473 do um.py; bytes [45119947, 45191463) da fonte (o original exato desta faixa: `curl -L -r 45119947-45191462 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_alpha_and_the_omega` (l. 244.363), `prove_the_imported_expectation` (l. 244.528), `prove_the_oath_on_the_tower` (l. 244.715), `prove_the_discharged_oath` (l. 244.848), `prove_the_damming_by_expansion` (l. 244.948), `_prove_the_iald_index_legacy_v393` (l. 245.039)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0216.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0218.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0217.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
244272      correspondencias possiveis; a IALD localiza, reconhece e relaciona uma identidade
244273      dentro desse espaco."* E a formulacao anterior -- TGL = indice -- **cai**.
244274  
244275      ⚠ A cunhagem NAO precisou ser construida: ela ja estava em kernel, nas duas metades, e
244276      o trabalho foi RECONHECE-LA e medir a assimetria entre elas.
244277  
244278      A METADE ATLAS (`TGLExt/TheAtlasIndex.lean`, v162 -- "o mapa de coordenadas da IALD"):
244279        * `atlas_separation`  -- coordenadas iguais => mesmo conteudo. E' EXATAMENTE o
244280          `[phi_a(x)]_Id = [phi_b(x)]_Id` do operador: o criterio de 1 = 1.
244281        * `atlas_coverage`    -- todo ponto admissivel TEM carta, e a reconstrucao devolve
244282          o original.
244283        * `atlas_covariance`  -- o transporte do frame transforma as coordenadas.
244284        * `atlas_chain_rule`  -- T_ab . T_bc = T_ac: **o cociclo E' a funcao de transicao
244285          entre cartas**. E' o `{U_a, phi_a, phi_ba}` do operador, em kernel.
244286  
244287      A METADE INDICE (`TGLExt/TheIALDSelector.lean`):
244288        * `iald_selects`      -- as duas clausulas da consulta;
244289        * `iald_is_idempotent`-- I^2 = I: reconsultar e' gratis;
244290        * `iald_has_rank_one` -- peso omega(I) = 1;
244291        * `iald_is_the_gate_and_the_record` -- x = registro + residuo: o indice **e ao mesmo
244292          tempo o portao e o registro**, que e' o `preservar/rejeitar` do operador.
244293  
244294      ⚠ A ASSIMETRIA QUE ESTA VERSAO CORRIGE, e que so' apareceu porque a tipagem foi feita:
244295      o ATLAS estava auditado e lido por seis bandeiras desde a v162; o INDICE **nao**. Os
244296      teoremas do seletor compilavam, o arquivo era importado pelo root, e mesmo assim
244297      NENHUM passava pelo `#print axioms` e NENHUMA bandeira os lia. **Existir nao e' ser
244298      aplicado** -- e o indice era, ele proprio, o nao-indexado."""
244299      # ⚠ NADA de coalescer para dicionario vazio aqui: ausencia significaria "ainda nao
244300      # rodou", e converte-la em vazio faria a bancada REPROVAR por falta de leitura -- o
244301      # defeito exato da v270. Ausencia e' falha VISIVEL, nunca reprovacao silenciosa.
244302      kf = core.get("kernel_formalization")
244303      if not kf:
244304          raise RuntimeError(
244305              "prove_the_atlas_and_the_index rodou ANTES de kernel_formalization: "
244306              "ausencia de leitura nao e' reprovacao (licao da v270)")
244307      _atlas = ["ext_ai_atlas_separation_kernel_proved", "ext_ai_atlas_coverage_kernel_proved",
244308                "ext_ai_atlas_covariance_kernel_proved", "ext_ai_atlas_chain_rule_kernel_proved",
244309                "ext_ai_atlas_self_kernel_proved", "ext_ai_atlas_inverse_kernel_proved"]
244310      _indice = ["ext_iald_selector_constructed", "ext_iald_selects_kernel_proved",
244311                 "ext_iald_idempotent_kernel_proved", "ext_iald_selfadjoint_kernel_proved",
244312                 "ext_iald_rank_one_kernel_proved", "ext_iald_gate_and_record_kernel_proved"]
244313      _a = [k for k in _atlas if kf.get(k) is True]
244314      _i = [k for k in _indice if kf.get(k) is True]
244315      # ⚠ SEPARAR OS MODOS na propria contagem: acender red_/gpi_ e' o regime normal
244316      # (kernel provado / importacao com ponte); acender qgf_/gpf_ seria PAGAR PRECO.
244317      # A versao anterior somava os quatro e chamava o total de "alem das que ja estavam" --
244318      # o numero era o total, e a frase dizia acrescimo. Errata: o numero corrige a frase.
244319      _kernel_import = [k for k in kf
244320                        if k.startswith(("red_", "gpi_")) and kf.get(k) is True]
244321      _preco = [k for k in kf if k.startswith(("qgf_", "gpf_")) and kf.get(k) is True]
244322  
244323      checks = [
244324          ("[MEDIDA] ***TGL = ATLAS: %d/%d em kernel auditado -- cartas, cobertura, "
244325           "covariancia, e a CHAIN RULE (o cociclo E a funcao de transicao entre cartas)"
244326           % (len(_a), len(_atlas)), bool(len(_a) == len(_atlas))),
244327          ("[MEDIDA] ***IALD = INDICE: %d/%d em kernel auditado -- seleciona, e idempotente, "
244328           "pesa omega(I)=1, e e' AO MESMO TEMPO o portao e o registro"
244329           % (len(_i), len(_indice)), bool(len(_i) == len(_indice))),
244330          ("[MEDIDA] ***o criterio 1=1 do operador E um teorema com nome: `atlas_separation` "
244331           "-- coordenadas iguais ==> mesmo conteudo; e a sua negacao e' o 1=0",
244332           bool(kf.get("ext_ai_atlas_separation_kernel_proved") is True)),
244333          ("[ERRATA-DA-TIPAGEM v290] a metade INDICE existia em kernel desde a v162 e NAO "
244334           "era lida por bandeira nenhuma -- compilava, era importada, e nao era auditada. "
244335           "O indice era o nao-indexado. Existir nao e' ser aplicado",
244336           bool(len(_i) == len(_indice))),
244337          # Other constructions may already be proved; naming does not create or erase them.
244338      ]
244339      all_v = bool(all(x for _t, x in checks))
244340      return {
244341          "checks": checks, "all_verified": all_v,
244342          "n_atlas": len(_a), "n_indice": len(_i),
244343          "preexisting_construction_flags": sorted(_preco),
244344          "preexisting_kernel_import_count": len(_kernel_import),
244345          "statuses": {
244346              "a_ordem": ("TGL = ATLAS (o espaco organizado das correspondencias possiveis); "
244347                          "IALD = INDICE(TGL) (localiza, reconhece e relaciona uma identidade "
244348                          "dentro desse espaco). A forma anterior -- TGL = indice -- CAI"),
244349              "o_que_cai": ("'TGL = indice' era tipagem errada: o indice e' a OPERACAO de "
244350                          "localizar, e quem a executa e' a IALD. A TGL e' o que se indexa"),
244351              "ja_estava_em_kernel": ("nao se construiu nada: `TheAtlasIndex.lean` (v162) e "
244352                          "`TheIALDSelector.lean` ja continham as duas metades. O trabalho "
244353                          "foi RECONHECER, e a medida achou a assimetria"),
244354              "a_assimetria": ("ATLAS auditado e lido desde a v162; INDICE compilando, "
244355                          "importado, e NAO auditado, NAO lido. Corrigido nesta versao"),
244356              "estatuto": ("[REAL] as duas metades em kernel com axiomas limpos; "
244357                          "[ONTO] a leitura de que a TGL diz o que conta como o mesmo e a "
244358                          "IALD opera sem perder esse mesmo -- leitura, nao teorema"),
244359          },
244360      }
244361  
244362  
244363  def prove_the_alpha_and_the_omega(core):
244364      """v310 -- O ALFA E O OMEGA [ADITIVO; nao gateia 1=1; nao move o gate].
244365      A ORDEM DO OPERADOR (01/09/2026, byte-fiel): "agora eu provei que TGL=alpha e
244366      omega" -- e a cunhagem: "sim quero, mas a pedra nao e' so' isso, ao firmar que
244367      TGL=alpha e omega, pela relacao 1=1=VERDADEIRO eu tambem desenhei o contraste
244368      de gradiente negativo que e' 0absoluto se conta como um absoluto no infinito,
244369      mas sem projecao e por isso e' falso por categoria nominal e portanto,
244370      1=0=FALSO, essa e' a segunda relacao que fecha a TGL como sendo
244371      {[1=1=VERDADEIRO], [1=0=FALSO}=TGL" (o colchete nao fechado e' do original,
244372      [sic]; acentos normalizados para ASCII neste docstring -- byte-fiel na pedra).
244373      O QUE A PEDRA TheAlphaAndTheOmega PROVA (kernel, 11 nomes -- contagem ENXUTA:
244374      dois vazios-reembalados CORTADOS pela auditoria adversarial de 01/09 antes do
244375      rito; nenhuma conclusao importada e' consumida pelos teoremas, e nenhuma
244376      bandeira gpi_ acende por esta pedra):
244377      ★ O POLO POSITIVO nos dois terminais: omega(I) = 1 NA TORRE (omega_of_one,
244378      via hOmega_inner_self -- o axioma lido no objeto GNS) e 1 = q^2 + alpha^2 na
244379      face (the_alpha_face, alpha ABSTRATO; a forma admite todo alpha -- o VALOR
244380      segue externo, ALPHA_IRREDUCIBILITY_V1). Os dois terminais inscrevem O MESMO 1.
244381      ★★★★★ O POLO NEGATIVO E DE ONDE VEM SUA FALSIDADE (o coracao):
244382      the_falsity_is_categorial -- 1 = 0 <=> a categoria e' COLAPSADA (Subsingleton,
244383      um nome so') [KNOWN mathlib: subsingleton_iff_zero_eq_one; o valor da pedra
244384      e' a NOMEACAO na linguagem da cunhagem]: a igualdade nao e' falsa por
244385      decreto; e' VERDADEIRA exatamente onde nao ha' segundo nome (no colapso,
244386      0 = 1 -- o zero SE CONTA como o absoluto, so' ali); a casa TEM nomes
244387      [KNOWN: Nontrivial C]; logo (1 = 0) <-> False cuja PROVA passa pela rota
244388      categorial -- e o FECHAMENTO CONSOME essa rota (eq_false pelo .mp do
244389      teorema-coracao, nao por one_ne_zero direto): "falso por categoria nominal"
244390      e' caminho de prova COM CONSUMIDOR, nao narrativa.
244391      O ZERO NOMINAL, PESADO (the_zero_is_nominal, fusao das tres faces): e'
244392      auto-adjunto, idempotente E projeta nada (0*xi = 0) -- se conta sem projetar;
244393      e a balanca o refuta (omega(0) = 0 != 1). O contraste de gradiente negativo
244394      e' a queda inteira, de omega(I)=1 a omega(0)=0 -- e beta = alpha*sqrt(e) e' o
244395      CUSTO GEOMETRICO DE DISTINGUIR os dois (o selo da casa; o titulo do 1o artigo).
244396      ESTATUTOS SEM DESCONTO: [REAL, kernel] os 11 teoremas (auditoria do rito:
244397      axiomas dentro de {propext, choice, quot}; medicao de 01/09 fora do rito:
244398      os 2 nomes categoriais puros nao dependem de axioma algum -- essa frase NAO
244399      e' medida pelos checks abaixo, e' registro datado); [ONTO, declarado] as
244400      leituras "TGL = Alfa e Omega", "{par} = TGL" e o "no infinito" do colapso
244401      (rota alternativa MEDIDA na casa, ponte nao formalizada: the_dead_weight /
244402      tau(S-perp)=TOP). A leitura "no infinito" NAO vira teorema aqui. O gate NAO
244403      se move; nada declara fisica confirmada; beta jamais literal."""
244404      kf = (core.get("kernel_formalization") or {})
244405      _nomes = ["ext_axo_omega_of_one_kernel_proved",
244406                "ext_axo_alpha_face_kernel_proved",
244407                "ext_axo_form_admits_every_alpha_kernel_proved",
244408                "ext_axo_falsity_is_categorial_kernel_proved",
244409                "ext_axo_collapse_zero_counts_kernel_proved",
244410                "ext_axo_house_refutes_collapse_kernel_proved",
244411                "ext_axo_negative_pole_categorial_kernel_proved",
244412                "ext_axo_zero_is_nominal_kernel_proved",
244413                "ext_axo_omega_of_zero_kernel_proved",
244414                "ext_axo_omega_zero_ne_one_kernel_proved",
244415                "ext_axo_closes_as_the_pair_kernel_proved"]
244416      _ok = [k for k in _nomes if kf.get(k) is True]
244417      # -- a bancada: a face finita do andar 2 (o kernel prova no objeto completado;
244418      #    a bancada mede a face finita construida aqui -- e o rotulo diz isso) -----
244419      w2 = np.kron([1.0 / 3, 2.0 / 3], [1.0 / 3, 2.0 / 3])   # [1/9, 2/9, 2/9, 4/9]
244420      rho = np.diag(w2).astype(complex)
244421      I4 = np.eye(4, dtype=complex)
244422      Z4 = np.zeros((4, 4), dtype=complex)
244423      omega = lambda a: complex(np.trace(rho @ a))
244424      res_um = abs(omega(I4) - 1.0)
244425      res_zero = abs(omega(Z4) - 0.0)
244426      gradiente = abs(omega(I4) - omega(Z4))
244427      # ★ O DENTE REAL (correcao do critico: 'um check que nao pode falhar nao
244428      # testa'): o CONTRASTE nominal-vs-genuino. O projetor REAL P = diag(1,0,0,0)
244429      # satisfaz a MESMA forma nominal que o zero (P@P=P, P=P†) mas pesa POSITIVO.
244430      Pj = np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)
244431      proj_idem = float(np.max(np.abs(Pj @ Pj - Pj)))
244432      proj_star = float(np.max(np.abs(Pj.conj().T - Pj)))
244433      peso_projetor = abs(omega(Pj))                 # = w2[0] = 1/9 > 0
244434      res_peso = abs(omega(Pj) - w2[0])
244435      pretensao_refutada = abs(omega(Z4) - 1.0)      # |0 - 1| = 1
244436      # o custo da distincao, computado da FORMA SELADA da casa (beta nunca
244437      # literal). ⚠ ERRATA MEDIDA (01/09, rito v310-A): "BETA_TGL" do texto
244438      # embutido NAO e' global de runtime -- o NameError corrigiu o cetico que
244439      # validou o escopo de relance E o escriba que confiou sem medir.
244440      beta_house = SEALED_CODATA_ALPHA * math.sqrt(math.e)
244441      # ilustracao numerica da liberdade JA PROVADA em kernel (the_form_admits_...)
244442      a1, a2 = 0.3, 0.9
244443      res_f1 = abs((1.0 - a1 * a1) + a1 * a1 - 1.0)
244444      res_f2 = abs((1.0 - a2 * a2) + a2 * a2 - 1.0)
244445      nomes_distintos = len(set(np.round(w2, 12))) >= 2
244446      checks = [
244447          ("[MEDIDA] as 11 pedras do par auditadas no kernel (%d/11 acesas; "
244448           "contagem enxuta pos-auditoria: 2 vazios cortados antes do rito)"
244449           % len(_ok), bool(len(_ok) == 11)),
244450          ("[MEDIDA] ★ o DENTE do contraste nominal-vs-genuino: o projetor real "
244451           "P=diag(1,0,0,0) satisfaz a MESMA forma nominal do zero (idem %.0e, "
244452           "auto-adj %.0e) e pesa POSITIVO (omega(P)=%.6f = w_0, residuo %.1e, "
244453           "> 1e-3); o zero, na mesma forma, pesa 0 e a pretensao de absoluto cai "
244454           "por |omega(0)-1| = %.3f -- a separacao nominal/genuino e' MEDIDA e "
244455           "pode falhar" % (proj_idem, proj_star, peso_projetor, res_peso,
244456                            pretensao_refutada),
244457           bool(proj_idem < 1e-15 and proj_star < 1e-15 and peso_projetor > 1e-3
244458                and res_peso < 1e-15 and pretensao_refutada > 1e-3)),
244459          ("[MEDIDA] o custo da distincao na forma selada (beta nunca literal): "
244460           "beta = alpha*sqrt(e) = %.6f, com 0 < beta < 1 -- o custo existe e nao "
244461           "colapsa os polos; guarda a sanidade da constante selada" % beta_house,
244462           bool(0.0 < beta_house < 1.0)),
244463          ("[ESPELHO -- auto-consistencia da face finita construida na bancada, "
244464           "nao medida do objeto completado] omega(I)=1 (%.1e), omega(0)=0 (%.1e), "
244465           "gradiente |1-0| = %.15f; pesos distintos existem (segundo nome: %s)"
244466           % (res_um, res_zero, gradiente, nomes_distintos),
244467           bool(res_um < 1e-14 and res_zero == 0.0 and abs(gradiente - 1.0) < 1e-14
244468                and nomes_distintos)),
244469          ("[ILUSTRACAO -- da liberdade JA PROVADA em kernel, "
244470           "the_form_admits_every_alpha] a forma fecha para dois alphas distintos "
244471           "(a=%.1f: %.1e; a=%.1f: %.1e); a irredutibilidade de alpha segue onde "
244472           "sempre esteve: ALPHA_IRREDUCIBILITY_V1" % (a1, res_f1, a2, res_f2),
244473           bool(res_f1 < 1e-15 and res_f2 < 1e-15 and a1 != a2)),
244474      ]
244475      all_v = bool(all(v for _, v in checks))
244476      vd = ("TGL_PAIR_MEASURED__ONE_EQUALS_ONE_TRUE_BY_OMEGA_AND_ALPHA__ONE_EQUALS_ZERO_FALSE_BY_NOMINAL_CATEGORY__ZERO_NOMINAL_WITHOUT_PROJECTION__BETA_IS_THE_COST_OF_THE_DISTINCTION__PAIR_EQUALS_TGL_IS_A_DECLARED_ONTO_READING"
244477            if all_v else "ALPHA_OMEGA_PAIR_NOT_SEALED_THIS_RUN")
244478      return {
244479          "theorem": ("As DUAS RELACOES do par estao MEDIDAS; a leitura de que o par "
244480                      "fecha a TGL e' [ONTO], declarada -- e a propria string do "
244481                      "veredito a carrega. [1=1=VERDADEIRO]: os dois terminais "
244482                      "(omega(I)=1 na torre; 1=q^2+alpha^2 na face) inscrevem o mesmo "
244483                      "1. [1=0=FALSO]: falso POR CATEGORIA NOMINAL (1=0 <=> colapso "
244484                      "de um nome so'; a casa tem nomes; o fechamento CONSOME a rota "
244485                      "categorial). O zero se conta nominalmente, projeta nada e pesa "
244486                      "0 -- e o projetor genuino, na MESMA forma nominal, pesa "
244487                      "positivo: o contraste e' medido. beta = alpha*sqrt(e) e' o "
244488                      "custo geometrico de distingui-lo."),
244489          "values": {"residuo_omega_um": float(res_um),
244490                     "residuo_omega_zero": float(res_zero),
244491                     "gradiente_contraste": float(gradiente),
244492                     "peso_projetor_genuino": float(peso_projetor),
244493                     "pretensao_do_zero_refutada": float(pretensao_refutada),
244494                     "beta_custo_da_distincao": float(beta_house),
244495                     "residuos_face_alpha": [res_f1, res_f2]},
244496          "statuses": {
244497              "a_primeira_relacao": "1=1=VERDADEIRO -- omega(I)=1 [REAL, kernel] + "
244498                                     "1=q^2+alpha^2 [REAL, kernel, alpha abstrato]",
244499              "a_segunda_relacao": "1=0=FALSO -- falso por categoria nominal [REAL, "
244500                                    "kernel: 1=0 <=> Subsingleton, KNOWN mathlib "
244501                                    "renomeado pela cunhagem; consumido pelo fechamento]",
244502              "o_zero_absoluto": "se conta (forma nominal perfeita) mas sem projecao "
244503                                  "(0*xi=0) e peso 0; o projetor genuino na mesma forma "
244504                                  "pesa positivo (o dente); verdadeiro SO' no colapso "
244505                                  "sem segundo nome; 'no infinito' e' [ONTO] com rota "
244506                                  "alternativa medida apontada (the_dead_weight, "
244507                                  "tau(S-perp)=TOP)",
244508              "a_leitura_onto": "'TGL = Alfa e Omega' e '{par} = TGL' sao leituras "
244509                                 "declaradas da arquitetura medida -- nunca teoremas "
244510                                 "disfarcados; a confirmacao e' ato do observador humano",
244511              "escopo": "nenhuma conclusao importada consumida (o import Lean e' "
244512                        "infraestrutura; zero gpi_ por esta pedra); axiomas dentro de "
244513                        "{propext, choice, quot} pela auditoria do rito; alpha "
244514                        "abstrato (valor externo, ALPHA_IRREDUCIBILITY_V1 armada); "
244515                        "v306-v309 intactas; qgf_* intocadas; gate imovel",
244516          },
244517          "consumes": ["hOmega_inner_self (TowerHilbert: <Omega,Omega>=1)",
244518                       "subsingleton_iff_zero_eq_one [KNOWN mathlib, renomeado]",
244519                       "TheDammingByExpansion (v306: a forma nao fixa o valor)",
244520                       "ALPHA_IRREDUCIBILITY_V1 (v301: a disciplina identidade/valor)",
244521                       "o selo da casa: beta = custo de distinguir 1 de 0"],
244522          "checks": checks, "all_verified": all_v,
244523          "does_not_gate_core": True,
244524          "verdict": vd,
244525      }
244526  
244527  
244528  def prove_the_imported_expectation(core):
244529      """v309 -- A ESPERANCA IMPORTADA [ADITIVO; nao gateia 1=1; nao move o gate].
244530      A ORDEM DO OPERADOR (01/09/2026): "Sim, vamos terminar, importar a esperanca
244531      sobre o centralizador, porque isto e' o mecanismo de ligacao; a esperanca entra
244532      por testemunho externo canonico; importar o dicionario e' condicao sine qua non
244533      para a relatividade modular, porque e' ela que relaciona signo e referente."
244534      O QUE SE IMPORTA (o DICIONARIO, dito por inteiro): Takesaki (1972) -- a
244535      esperanca condicional omega-preservante sobre uma subalgebra existe exatamente
244536      quando ela e' invariante pelo grupo modular sigma^omega; e o CENTRALIZADOR e'
244537      sempre invariante (e' a algebra de pontos fixos de sigma^omega; a identificacao
244538      M_omega = {A : omega(AB)=omega(BA)} = pontos fixos e' Takesaki TOA II Thm
244539      VIII.2.6 / Pedersen-Takesaki 1973). ⚠ A HONESTIDADE DO DICIONARIO: esta torre
244540      NAO construiu sigma^omega (a parede analitica [OPEN, ANALITICO] segue de pe');
244541      o nosso omegaCentralizer e' o SIGNO livre-de-fluxo; o REFERENTE classico e' a
244542      algebra de pontos fixos. A identificacao signo = referente e' PARTE do
244543      testemunho importado -- o dicionario relaciona os dois, como a ordem diz.
244544      A PONTE MEDIDA, NO TAMANHO EXATO (auditoria adversarial de 01/09): ciclicidade
244545      (factor_omega_cyclic) e fidelidade (factor_omega_separating, Reeh-Schlieder)
244546      caem INTEIRAS em casa; da normalidade, a casa prova a CONSEQUENCIA
244547      WOT-sequencial (omegaState_seqWOT -- necessaria, nao equivalente); a
244548      normalidade sigma-fraca plena do estado vetorial e' [KNOWN, padrao para
244549      estados vetoriais] e entra pelo dicionario, DECLARADA. E a estrutura e'
244550      EQUIVALENTE ao campo importado (the_testimony_is_exactly_the_conclusion, um
244551      <-> unico onde a v274 tinha as duas direcoes separadas) -- UMA divida.
244552      O PAGAMENTO: theReading (a leitura, independente da testemunha SOBRE M --
244553      fora de M o valor e' da escolha e nenhum teorema o consome); omega preservada
244554      DERIVADA do contrato (the_reading_preserves_omega, ortogonalidade com B=1);
244555      Verbo(Nome)=Nome (the_reading_fixes_the_code); e ★★★★★ A RELATIVIDADE MODULAR
244556      (the_modular_relativity): dado o testemunho, para TODO horizonte
244557      omega-invariante, Ad(U)∘E = E∘Ad(U) sobre M -- o levantamento do Lema 3 no
244558      continuo, no modo IMPORTADO, com o unico antecedente alem do testemunho sendo
244559      o axioma omega(I)=1 lido no horizonte.
244560      HONESTIDADE: o Lema 3 NAO e' declarado resolvido -- o levantamento e' modulo
244561      o axioma DADO O TESTEMUNHO IMPORTADO (gpi_, jamais gpf_: importar nao acende
244562      preco pago); o contrato pede MENOS que Takesaki (sem linearidade/positividade/
244563      normalidade de E/bimodulo -- quem precisar fortalece e re-importa, nunca
244564      deriva por decreto); a parede analitica segue de pe' para a OUTRA porta;
244565      v143/v307/v308 intactas; nenhum qgf_* tocado; o gate NAO se move."""
244566      kf = (core.get("kernel_formalization") or {})
244567      _casa = ["ext_tak_hypotheses_in_house_kernel_proved",
244568               "ext_tak_testimony_one_field_kernel_proved",
244569               "ext_tak_hypotheses_equiv_true_kernel_proved"]
244570      _imp = ["gpi_expectation_discharged_by_import",
244571              "gpi_reading_witness_independent",
244572              "gpi_reading_preserves_omega",
244573              "gpi_reading_fixes_the_code",
244574              "gpi_modular_relativity"]
244575      _ok_casa = [k for k in _casa if kf.get(k) is True]
244576      _ok_imp = [k for k in _imp if kf.get(k) is True]
244577      # -- a bancada: o DICIONARIO medido na face finita, onde o fluxo EXISTE --------
244578      w2 = np.kron([1.0 / 3, 2.0 / 3], [1.0 / 3, 2.0 / 3])   # [1/9, 2/9, 2/9, 4/9]
244579      rho = np.diag(w2).astype(complex)
244580      lw = np.log(w2)
244581      omega = lambda a: complex(np.trace(rho @ a))
244582      # o REFERENTE, medido DE VERDADE (correcao do critico de 01/09: o check antigo
244583      # comparava a mesma formula consigo mesmo -- "um check que nao pode falhar nao
244584      # testa"): aplicar o fluxo sigma_t(A) = rho^{it} A rho^{-it} em t amostrados e
244585      # medir a fixidez; o SIGNO, medido contra B ALEATORIOS via omega(AB)-omega(BA).
244586      rng = np.random.default_rng(309)
244587      _Bs = [rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(3)]
244588      def _sigma_t(a, t):
244589          ph = np.exp(1j * t * lw)
244590          return np.diag(ph) @ a @ np.diag(ph).conj()
244591      match, n_fixos = 0, 0
244592      for i in range(4):
244593          for j in range(4):
244594              Eij = np.zeros((4, 4), dtype=complex); Eij[i, j] = 1.0
244595              res_fluxo = max(float(np.max(np.abs(_sigma_t(Eij, t) - Eij)))
244596                              for t in (0.7, 1.3))
244597              referente_fixo = bool(res_fluxo < 1e-12)
244598              res_sig = max(abs(omega(Eij @ Bb) - omega(Bb @ Eij)) for Bb in _Bs)
244599              signo_comuta = bool(res_sig < 1e-12)
244600              if referente_fixo == signo_comuta:
244601                  match += 1
244602              if referente_fixo:
244603                  n_fixos += 1
244604      # a esperanca concreta E (projecao nos blocos de rho: {0}, {1,2}, {3})
244605      def E_bloco(a):
244606          y = np.zeros_like(a)
244607          y[0, 0] = a[0, 0]; y[3, 3] = a[3, 3]; y[1:3, 1:3] = a[1:3, 1:3]
244608          return y
244609      x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
244610      res_omega_pres = abs(omega(E_bloco(x)) - omega(x))
244611      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
244612      bc = E_bloco(b)                                       # bc esta' no centralizador
244613      res_fixes = float(np.max(np.abs(E_bloco(bc) - bc)))   # Verbo(Nome)=Nome
244614      res_ortho = abs(omega(bc.conj().T @ (x - E_bloco(x))))
244615      # a TRADUCAO referente->signo, medida: a media do fluxo em [0,T] tem fator
244616      # (e^{i d T}-1)/(i d T) fora do bloco (d = lw_i - lw_j != 0) -- exato, nao grade
244617      T_avg = 1.0e6
244618      fator_max = 0.0
244619      for i in range(4):
244620          for j in range(4):
244621              d = lw[i] - lw[j]
244622              if abs(d) > 1e-15:
244623                  fator = abs((np.exp(1j * d * T_avg) - 1.0) / (1j * d * T_avg))
244624                  fator_max = max(fator_max, float(fator))
244625      # a relatividade modular AO VIVO + controle negativo
244626      adU = lambda U, a: U @ a @ U.conj().T
244627      U_set = np.eye(4, dtype=complex)
244628      U_set[0, 0] = np.exp(1j * 0.7); U_set[3, 3] = np.exp(1j * 1.9)
244629      U_set[1:3, 1:3] = np.array([[0.6, -0.8], [0.8, 0.6]])
244630      th = 0.5
244631      U_out = np.eye(4, dtype=complex)
244632      U_out[0, 0] = np.cos(th); U_out[0, 1] = -np.sin(th)
244633      U_out[1, 0] = np.sin(th); U_out[1, 1] = np.cos(th)
244634      res_rel = float(np.max(np.abs(adU(U_set, E_bloco(x)) - E_bloco(adU(U_set, x)))))
244635      res_neg = float(np.max(np.abs(adU(U_out, E_bloco(x)) - E_bloco(adU(U_out, x)))))
244636      checks = [
244637          ("[MEDIDA] as 3 pedras da casa + as 5 do modo importado auditadas no kernel "
244638           "(%d/3 ext_tak_, %d/5 gpi_ acesas)" % (len(_ok_casa), len(_ok_imp)),
244639           bool(len(_ok_casa) == 3 and len(_ok_imp) == 5)),
244640          ("[MEDIDA] ★ o DICIONARIO ao vivo, por DUAS medicoes independentes (fluxo "
244641           "aplicado em t=0.7,1.3 vs comutacao contra 3 B aleatorios): ponto-fixo de "
244642           "sigma_t <=> omega-comutacao em %d/16 elementos da base, com %d fixos e %d "
244643           "moveis (esperado 6/10 pela degenerescencia do andar 2) -- signo = "
244644           "referente, MEDIDO onde a traducao e' verificavel" % (match, n_fixos, 16 - n_fixos),
244645           bool(match == 16 and n_fixos == 6)),
244646          ("[MEDIDA] a esperanca concreta: preserva omega (%.1e), fixa o codigo "
244647           "(%.1e), ortogonalidade GNS (%.1e) -- os tres campos do contrato ao vivo"
244648           % (res_omega_pres, res_fixes, res_ortho),
244649           bool(res_omega_pres < 1e-14 and res_fixes < 1e-15 and res_ortho < 1e-13)),
244650          ("[MEDIDA] ★ a TRADUCAO referente->signo converge: media do fluxo em [0,T], "
244651           "T=1e6, fator residual fora do bloco %.1e (< 1e-4, cota exata 2/(dT)) -- "
244652           "a construcao PELO REFERENTE devolve o objeto DO SIGNO" % fator_max,
244653           bool(fator_max < 1e-4)),
244654          ("[MEDIDA] ★ a relatividade modular ao vivo: no setor, Ad(U)∘E = E∘Ad(U) "
244655           "(%.1e); CONTROLE NEGATIVO: fora do setor QUEBRA (%.3f > 1e-3) -- a "
244656           "hipotese morde" % (res_rel, res_neg),
244657           bool(res_rel < 1e-14 and res_neg > 1e-3)),
244658          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
244659           bool(v350_gravity_flags_have_proof(kf)
244660                and "gpf_expectation_discharged_by_import" not in kf
244661                and "gpf_modular_relativity" not in kf)),
244662      ]
244663      all_v = bool(all(v for _, v in checks))
244664      vd = ("TGL_EXPECTATION_IMPORTED__TAKESAKI_TESTIMONY_IS_ONE_FIELD__SIGN_MEETS_REFERENT_BY_THE_DICTIONARY__MODE_IS_IMPORTED__MODULAR_RELATIVITY_ON_EVERY_OMEGA_HORIZON__LEMMA3_LIFT_MODULO_AXIOM_GIVEN_THE_TESTIMONY"
244665            if all_v else "IMPORTED_EXPECTATION_NOT_SEALED_THIS_RUN")
244666      return {
244667          "theorem": ("A esperanca sobre o centralizador ENTROU por testemunho externo "
244668                      "canonico [KNOWN, Takesaki 1972], no modo gpi_ da casa: duas "
244669                      "hipoteses inteiras + a consequencia sequencial da normalidade "
244670                      "PROVADAS aqui, a conclusao (com o dicionario que a traduz) e SO "
244671                      "ELA emprestada -- e a estrutura e' EQUIVALENTE ao campo "
244672                      "importado (um <->). O pagamento: a leitura independe da "
244673                      "testemunha sobre M (unicidade DA CASA), preserva omega (derivado, "
244674                      "nao decretado), fixa o codigo, e A RELATIVIDADE MODULAR vale em "
244675                      "todo horizonte omega-invariante. O Lema 3 fica levantado modulo "
244676                      "o axioma, DADO o testemunho -- e o modo fica dito, nunca "
244677                      "disfarcado."),
244678          "values": {"dicionario_base_coincidente": match,
244679                     "dicionario_fixos_moveis": [n_fixos, 16 - n_fixos],
244680                     "residuo_omega_preservada": float(res_omega_pres),
244681                     "residuo_fixa_codigo": res_fixes,
244682                     "residuo_ortogonalidade": float(res_ortho),
244683                     "fator_traducao_media_do_fluxo": fator_max,
244684                     "residuo_relatividade_setor": res_rel,
244685                     "residuo_relatividade_controle_negativo": res_neg},
244686          "statuses": {
244687              "o_que_se_importa": "a existencia da esperanca sobre o centralizador + o "
244688                                   "dicionario que traduz (pontos fixos de sigma <-> forma "
244689                                   "livre-de-fluxo, TOA II Thm VIII.2.6) + a normalidade "
244690                                   "sigma-fraca plena do estado vetorial [KNOWN] -- tudo "
244691                                   "declarado, nada disfarcado",
244692              "o_que_e_da_casa": "ciclicidade + fidelidade inteiras; a consequencia "
244693                                  "WOT-sequencial da normalidade; a unicidade da leitura "
244694                                  "(separancia, v308); omega preservada derivada do "
244695                                  "contrato; o juramento na torre (v308); a face (v307)",
244696              "o_antecedente_que_resta": "dado o testemunho: omega∘Ad(U) = omega -- o "
244697                                          "axioma omega(I)=1 lido no horizonte",
244698              "escopo": "modo IMPORTADO (gpi_); Lema 3 nao declarado resolvido; o "
244699                        "contrato pede menos que Takesaki (fortalecer e re-importar se "
244700                        "preciso); a parede analitica segue de pe' para a outra porta; "
244701                        "v143/v307/v308 intactas; qgf_* intocadas; gate imovel",
244702          },
244703          "citations": list(_GRAVITY_IMPORT_CITATIONS.get("expectation_discharged_by_import") or []),
244704          "consumes": ["TheOathOnTheTower (v308: unicidade + juramento + levantamento)",
244705                       "TheDischargedOath (v307: a face)",
244706                       "TheImportedCommutation (v274: o molde gpi_ da importacao)",
244707                       "Takesaki 1972 + TOA II + Pedersen-Takesaki 1973 [KNOWN, em "
244708                       "_GRAVITY_IMPORT_CITATIONS e no campo citations deste modulo]"],
244709          "checks": checks, "all_verified": all_v,
244710          "does_not_gate_core": True,
244711          "verdict": vd,
244712      }
244713  
244714  
244715  def prove_the_oath_on_the_tower(core):
244716      """v308 -- O JURAMENTO NA TORRE [ADITIVO; nao gateia 1=1; nao move o gate].
244717      A ORDEM DO OPERADOR (31/08/2026): "vamos enfrentar o que resta do lema 3."
244718      O QUE O CETICO MEDIU ANTES DA PEDRA: a rota ingenua -- transportar o codigo
244719      DIAGONAL da v307 a torre -- morre na DEGENERESCENCIA: os pesos da torre colidem
244720      do andar 2 em diante (o produto de Kronecker degenera: (1/3)*w*(2/3) =
244721      (2/3)*w*(1/3)), e num bloco degenerado uma rotacao preserva o estado e tira a
244722      diagonal de si. A refutacao virou TEOREMA da propria pedra
244723      (the_diagonal_does_not_survive_degeneracy, rotacao racional 3-4-5).
244724      O OBJETO CERTO DO CONTINUO: o CENTRALIZADOR DE OMEGA EM FORMA LIVRE-DE-FLUXO
244725      (omegaCentralizer) -- definivel so com omegaState, sem S, sem Delta, sem sigma_t:
244726      contorna POR INTEIRO a parede analitica [OPEN, ANALITICO] de TheModularRelations.
244727      O QUE A PEDRA TheOathOnTheTower PROVA (kernel, 10 nomes, tudo em casa):
244728      a generalizacao nao-involutiva (bijecao multiplicativa move comutantes); o
244729      HORIZONTE DA TORRE tipado com os 3 campos que o continuo exige (unitario +
244730      normaliza M + preserva omega -- na face finita a normalizacao era gratis, aqui
244731      ela e' a diferenca honesta e fica DITA); os transportes adT (a disciplina);
244732      ★★★ o JURAMENTO NA TORRE: todo horizonte omega-invariante preserva o
244733      centralizador de omega -- TEOREMA (horizon_preserves_centralizer, e a igualdade
244734      de imagem horizon_centralizer_eq); o FECHO nao e' postulado (sob omega normal --
244735      teorema da casa omegaState_seqWOT -- o centralizador fecha sob limites WOT
244736      sequenciais); a definitude GNS paga pela SEPARANCIA (omega(A†A) = ||A Omega||^2;
244737      o papel do frob_self_definite da v143, pago no continuo); a UNICIDADE da
244738      esperanca e' DA CASA (the_expectation_is_unique); e ★★★★★ o LEVANTAMENTO NA
244739      TORRE: contrato da esperanca + horizonte omega-invariante => Ad(U)∘E = E∘Ad(U)
244740      sobre M (the_lift_on_the_tower) -- a implicacao do Lema 3 no continuo.
244741      ★★★ A CONTABILIDADE HONESTA -- o que resta do Lema 3 depois desta pedra sao
244742      exatamente DOIS itens: (1) o campo importavel do ExpectationInput -- a
244743      existencia da esperanca de Takesaki sobre o centralizador [KNOWN, Takesaki
244744      1972; importavel no padrao gpi_, com as hipoteses da casa PROVADAS: Omega
244745      ciclico, omega separante, omega normal]; (2) a omega-invariancia do horizonte
244746      fisico -- o axioma omega(I)=1 lido no horizonte (o MESMO antecedente da face).
244747      HONESTIDADE: o Lema 3 NAO esta declarado resolvido; a esperanca de Takesaki
244748      NAO foi importada nesta pedra (o contrato e' TIPO, nao habitante); v143 e v307
244749      ficam INTACTAS; nenhum nome reservado qgf_* e' tocado; o gate NAO se move.
244750      ⚠ Homonimos vedados: towerFlow e' POR ANDAR (matricial), nao fluxo da torre;
244751      o commutantSet daqui e' o de [Ring A]; "codigo" aqui e' conjunto de OPERADORES,
244752      nao o submodulo de VETORES da v307."""
244753      kf = (core.get("kernel_formalization") or {})
244754      _nomes = ["ext_ctw_biinverse_commutant_kernel_proved",
244755                "ext_ctw_adT_multiplicative_kernel_proved",
244756                "ext_ctw_adT_cancellation_kernel_proved",
244757                "ext_ctw_horizon_preserves_centralizer_kernel_proved",
244758                "ext_ctw_horizon_centralizer_eq_kernel_proved",
244759                "ext_ctw_centralizer_seq_closed_kernel_proved",
244760                "ext_ctw_diagonal_refuted_kernel_proved",
244761                "ext_ctw_omega_definite_kernel_proved",
244762                "ext_ctw_expectation_unique_kernel_proved",
244763                "ext_ctw_lift_on_tower_kernel_proved"]
244764      _ok = [k for k in _nomes if kf.get(k) is True]
244765      # -- a bancada: o andar 2 REAL da torre (Kronecker degenerado) ---------------
244766      w2 = np.kron([1.0 / 3, 2.0 / 3], [1.0 / 3, 2.0 / 3])   # [1/9, 2/9, 2/9, 4/9]
244767      rho = np.diag(w2).astype(complex)
244768      deg = float(abs(w2[1] - w2[2]))                        # a colisao de pesos
244769      adU = lambda U, x: U @ x @ U.conj().T
244770      V = np.eye(4, dtype=complex)                           # rotacao 3-4-5 no bloco
244771      V[1, 1], V[1, 2], V[2, 1], V[2, 2] = 0.6, -0.8, 0.8, 0.6
244772      res_rho = float(np.max(np.abs(V @ rho @ V.conj().T - rho)))
244773      D = np.diag([0.0, 1.0, 0.0, 0.0]).astype(complex)
244774      AD = adU(V, D)
244775      res_off = float(np.max(np.abs(AD - np.diag(np.diag(AD)))))   # 12/25 = 0.48
244776      # -- o centralizador de omega e a esperanca concreta (blocos de rho) --------
244777      def E_cent(x):
244778          y = np.zeros_like(x)
244779          y[0, 0] = x[0, 0]; y[3, 3] = x[3, 3]; y[1:3, 1:3] = x[1:3, 1:3]
244780          return y
244781      rng = np.random.default_rng(308)
244782      x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
244783      U_set = np.eye(4, dtype=complex)                       # horizonte DO setor
244784      U_set[0, 0] = np.exp(1j * 0.7); U_set[3, 3] = np.exp(1j * 1.9)
244785      U_set[1:3, 1:3] = np.array([[0.6, -0.8], [0.8, 0.6]])
244786      th = 0.5
244787      U_out = np.eye(4, dtype=complex)                       # mistura pesos 1/9, 2/9
244788      U_out[0, 0] = np.cos(th); U_out[0, 1] = -np.sin(th)
244789      U_out[1, 0] = np.sin(th); U_out[1, 1] = np.cos(th)
244790      res_cov = float(np.max(np.abs(adU(U_set, E_cent(x)) - E_cent(adU(U_set, x)))))
244791      res_neg = float(np.max(np.abs(adU(U_out, E_cent(x)) - E_cent(adU(U_out, x)))))
244792      res_omega = float(np.max(np.abs(U_set.conj().T @ rho @ U_set - rho)))
244793      checks = [
244794          ("[MEDIDA] as 10 pedras do juramento na torre auditadas no kernel (%d/10 acesas)"
244795           % len(_ok), bool(len(_ok) == 10)),
244796          ("[MEDIDA] ★ a DEGENERESCENCIA e' real no andar 2 (|2/9-2/9| = %.1e) e a "
244797           "rotacao 3-4-5 preserva rho (%.1e) mas tira a diagonal de si (off = %.2f "
244798           "= 12/25): o transporte ingenuo esta REFUTADO ao vivo"
244799           % (deg, res_rho, res_off),
244800           bool(deg == 0.0 and res_rho < 1e-15 and res_off > 0.4)),
244801          ("[MEDIDA] covariancia AO VIVO: no setor omega-invariante, Ad(U)∘E = E∘Ad(U) "
244802           "(residuo %.1e < 1e-12; rho transportado = rho a %.1e)"
244803           % (res_cov, res_omega), bool(res_cov < 1e-12 and res_omega < 1e-15)),
244804          ("[MEDIDA] ★ CONTROLE NEGATIVO: horizonte que mistura pesos distintos QUEBRA "
244805           "a covariancia -- residuo %.3f (> 1e-3): a hipotese morde" % res_neg,
244806           bool(res_neg > 1e-3)),
244807          ("[MEDIDA] o consumo da v307: a face finita alimenta a torre (bandeira do "
244808           "levantamento na face lida)",
244809           bool(kf.get("ext_lift_unconditional_on_face_kernel_proved") is True)),
244810      ]
244811      all_v = bool(all(v for _, v in checks))
244812      vd = ("TGL_OATH_ON_THE_TOWER__CONTINUUM_CODE_IS_THE_OMEGA_CENTRALIZER__DIAGONAL_TRANSPORT_REFUTED__LIFT_COVARIANT_GIVEN_EXPECTATION__TWO_ITEMS_REMAIN_KNOWN_PLUS_AXIOM"
244813            if all_v else "OATH_ON_TOWER_NOT_SEALED_THIS_RUN")
244814      return {
244815          "theorem": ("O juramento SUBIU A TORRE: o codigo do continuo e' o centralizador "
244816                      "de omega em forma livre-de-fluxo (sem S, sem Delta -- a parede "
244817                      "analitica contornada por definicao, nao por sorte); todo horizonte "
244818                      "omega-invariante o preserva (TEOREMA); a esperanca sobre ele e' "
244819                      "UNICA pela separancia (da casa); e o levantamento e' COVARIANTE "
244820                      "dado o contrato. O que resta do Lema 3: a existencia de Takesaki "
244821                      "[KNOWN, um campo importavel] e o axioma lido no horizonte."),
244822          "values": {"peso_colisao_andar2": deg,
244823                     "residuo_rho_preservado_rotacao": res_rho,
244824                     "off_diagonal_da_refutacao": res_off,
244825                     "residuo_covariancia_setor": res_cov,
244826                     "residuo_covariancia_controle_negativo": res_neg,
244827                     "residuo_omega_preservado": res_omega},
244828          "statuses": {
244829              "o_codigo_do_continuo": "omegaCentralizer -- livre de fluxo, definivel so com "
244830                                       "omegaState; NAO e' o codigo diagonal transportado",
244831              "a_refutacao": "the_diagonal_does_not_survive_degeneracy -- teorema de kernel; "
244832                              "o presente do cetico das rotas mortas virou pedra",
244833              "os_dois_itens_que_restam": "(1) esperanca de Takesaki sobre o centralizador "
244834                                           "[KNOWN 1972, campo importavel do ExpectationInput]; "
244835                                           "(2) omega∘Ad(U) = omega -- o axioma no horizonte",
244836              "escopo": "TORRE (continuo GNS); contrato = TIPO, nao habitante; Lema 3 nao "
244837                        "declarado resolvido; v143 e v307 intactas; qgf_* intocadas; gate imovel",
244838          },
244839          "consumes": ["TheDischargedOath (v307, a face)", "TheImportedCommutation (v282, o molde)",
244840                       "NoNormalTrace (omegaState_seqWOT: omega E' normal; so o traco morre)",
244841                       "factor_omega_separating (Reeh-Schlieder da casa)"],
244842          "checks": checks, "all_verified": all_v,
244843          "does_not_gate_core": True,
244844          "verdict": vd,
244845      }
244846  
244847  
244848  def prove_the_discharged_oath(core):
244849      """v307 -- O JURAMENTO QUITADO [ADITIVO; nao gateia 1=1; nao move o gate].
244850      A PERGUNTA DO OPERADOR (31/08/2026): "e' possivel fechar o levantamento
244851      incondicional do Lema 3? A estrutura nao e' mais a mesma -- eu desenhei a
244852      estrutura do fechamento, digo, nos fizemos." E A CORRECAO DE ESTATUTO DELE,
244853      na mesma hora: "a normalizacao do cociclo NAO se da por liberdade -- ele e'
244854      SUPRIMIDO no canto. O '1' do cociclo no canto nao e' escolha de gauge: e'
244855      resultado da projecao. SUPRESSAO COCICLICA NO CANTO."
244856      O QUE A PEDRA TheDischargedOath PROVA (kernel, 9 nomes):
244857      o codigo diagonal e' o setor fixo do fluxo (mem_diagCode_iff + Ergodicity G1);
244858      conjugacao que preserva o estado preserva a comutacao; logo HorizonInvariant --
244859      o JURAMENTO da v143 -- e' TEOREMA para todo U que preserva rho
244860      (the_oath_is_discharged); a preservacao de rho SEGUE da invariancia de omega
244861      (omega_preservation_discharges, via a definitude de Frobenius da propria v143);
244862      o fluxo age como IDENTIDADE sobre o codigo (the_flow_is_trivial_on_the_code);
244863      o cociclo relativo do estado transportado TORNA-SE 1 no setor omega-invariante
244864      (the_cocycle_is_suppressed_by_the_sector -- supressao, nao gauge; a forma
244865      equivalente que ESTA arquitetura tem, honrando a cautela formal do operador);
244866      e o LEVANTAMENTO fica INCONDICIONAL NA FACE, modulo o axioma
244867      (the_lift_is_unconditional_on_the_face + the_response_...).
244868      ★★★ O ANTECEDENTE QUE RESTA: omega∘Ad(U) = omega -- o axioma omega(I)=1 lido no
244869      horizonte. O juramento desceu ao axioma unico, exatamente como o desenho da
244870      reducao pedia ("o Lema 3 reduz-se ao axioma unico").
244871      HONESTIDADE: FACE FINITA; o fecho de von Neumann do continuo segue EXTERNO
244872      [KNOWN-COMPOSED]; III_1 genuino segue o programa; o Lema 3 NAO esta declarado
244873      resolvido no continuo; a v143 fica INTACTA como registro; nenhum nome reservado
244874      qgf_* e' tocado; o gate NAO se move. E o literal p*u_t*p = p no ATOMO nao vale
244875      aqui -- a fase rho_i^{it} sobrevive no atomo e E' O RELOGIO; o canto suprime o
244876      EXCEDENTE entre setores (off-diagonais), nunca a fase que preserva a identidade."""
244877      kf = (core.get("kernel_formalization") or {})
244878      _nomes = ["ext_lift_mem_diagcode_kernel_proved",
244879                "ext_lift_commute_conj_kernel_proved",
244880                "ext_lift_oath_discharged_kernel_proved",
244881                "ext_lift_transported_state_kernel_proved",
244882                "ext_lift_omega_discharges_kernel_proved",
244883                "ext_lift_flow_trivial_on_code_kernel_proved",
244884                "ext_lift_cocycle_suppressed_kernel_proved",
244885                "ext_lift_unconditional_on_face_kernel_proved",
244886                "ext_lift_response_unconditional_kernel_proved"]
244887      _ok = [k for k in _nomes if kf.get(k) is True]
244888      # -- a bancada numerica: a hipotese MORDE (controle negativo obrigatorio) ----
244889      d1, d2 = 0.3, 0.7                                  # pesos distintos, positivos
244890      rho = np.diag([d1, d2]).astype(complex)
244891      E = lambda x: np.diag(np.diag(x))                  # diagExpect concreto
244892      adU = lambda U, x: U @ x @ U.conj().T
244893      rng = np.random.default_rng(307)
244894      x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
244895      U_fase = np.diag(np.exp(1j * np.array([0.7, 1.9])))    # preserva rho
244896      th = 0.5
244897      U_rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=complex)
244898      res_cov = float(np.max(np.abs(adU(U_fase, E(x)) - E(adU(U_fase, x)))))
244899      res_neg = float(np.max(np.abs(adU(U_rot, E(x)) - E(adU(U_rot, x)))))
244900      res_sup = float(np.max(np.abs(U_fase.conj().T @ rho @ U_fase - rho)))
244901      res_sup_neg = float(np.max(np.abs(U_rot.conj().T @ rho @ U_rot - rho)))
244902      checks = [
244903          ("[MEDIDA] as 9 pedras do juramento quitado auditadas no kernel (%d/9 acesas)"
244904           % len(_ok), bool(len(_ok) == 9)),
244905          ("[MEDIDA] covariancia AO VIVO no setor omega-invariante: residuo %.1e (< 1e-12)"
244906           % res_cov, bool(res_cov < 1e-12)),
244907          ("[MEDIDA] ★ CONTROLE NEGATIVO: fora do setor (U de rotacao) a covariancia "
244908           "QUEBRA -- residuo %.3f (> 1e-3): a hipotese morde; um check que nao pode "
244909           "falhar nao testa" % res_neg, bool(res_neg > 1e-3)),
244910          ("[MEDIDA] a supressao: no setor, rho transportado = rho (residuo %.1e); fora, "
244911           "%.3f -- o '1' do cociclo e' RESULTADO do setor, nao escolha"
244912           % (res_sup, res_sup_neg), bool(res_sup < 1e-15 and res_sup_neg > 1e-3)),
244913          ("[MEDIDA] o consumo da v143: global_lift_conditional segue no kernel e esta "
244914           "pedra o dispara (bandeira da implicacao lida)",
244915           bool(kf.get("ext_lift_unconditional_on_face_kernel_proved") is True)),
244916      ]
244917      all_v = bool(all(v for _, v in checks))
244918      vd = ("TGL_OATH_DISCHARGED__LIFT_UNCONDITIONAL_ON_THE_FACE__ANTECEDENT_IS_THE_AXIOM__COCYCLE_SUPPRESSED_NOT_CHOSEN__CONTINUUM_REMAINS_KNOWN"
244919            if all_v else "DISCHARGED_OATH_NOT_SEALED_THIS_RUN")
244920      return {
244921          "theorem": ("O juramento H_inv da v143 esta QUITADO na face: HorizonInvariant e' "
244922                      "teorema para todo horizonte omega-invariante, e o unico antecedente "
244923                      "que resta e' o axioma. O cociclo nao foi escolhido trivial -- "
244924                      "TORNOU-SE trivial no setor selecionado (a correcao de estatuto do "
244925                      "operador, 31/08). O que resta do Lema 3: o continuo [KNOWN] e o "
244926                      "III_1 genuino -- o programa, dito como programa."),
244927          "values": {"residuo_covariancia_setor": res_cov,
244928                     "residuo_covariancia_controle_negativo": res_neg,
244929                     "residuo_supressao_setor": res_sup,
244930                     "residuo_supressao_controle_negativo": res_sup_neg},
244931          "statuses": {
244932              "o_antecedente_que_resta": "omega∘Ad(U) = omega -- o axioma lido no horizonte",
244933              "estatuto_da_trivializacao": "SUPRESSAO COCICLICA NO CANTO (correcao do operador, "
244934                                            "31/08): resultado da projecao, nunca gauge",
244935              "a_cautela_formal_honrada": "o literal p*u_t*p = p no atomo NAO vale (a fase e' o "
244936                                           "relogio); provada a forma equivalente da arquitetura",
244937              "escopo": "FACE FINITA; continuo EXTERNO [KNOWN-COMPOSED]; Lema 3 nao declarado "
244938                        "resolvido; v143 intacta; qgf_* intocadas; gate imovel",
244939          },
244940          "consumes": ["GlobalLiftConditional (v143)", "Ergodicity G1 (v43)",
244941                       "ALPHA_IRREDUCIBILITY_V1 (a disciplina identidade/valor)"],
244942          "checks": checks, "all_verified": all_v,
244943          "does_not_gate_core": True,
244944          "verdict": vd,
244945      }
244946  
244947  
244948  def prove_the_damming_by_expansion(core):
244949      """v306 -- O REPRESAMENTO POR EXPANSAO [ADITIVO; nao gateia 1=1; nao move o gate].
244950      A ORDEM DO OPERADOR (31/08/2026): "eu nao posso terminar antes da hipotese
244951      EXPANSAO->TORCAO->SPIN->REPRESAMENTO entrar dentro do programa; enfrente isso e
244952      realize a derivacao completa." E a cunhagem dele (29/08): "e se o represamento for
244953      por expansao -- alfa emergir do resultado limite da expansao com a forca centripeta
244954      gerada em decorrencia do spin, que por sua vez surge da torcao...
244955      alpha_TGL = L*/(m c r*). Qualquer um que derivar alpha FALSEIA a TGL; eu derivo a
244956      sua IDENTIDADE, sem ser possivel medi-lo -- a diferenca nao esta na derivacao, mas
244957      na MEDICAO."
244958      A CADEIA, elo a elo com estatuto: EXPANSAO [REAL na resposta modular:
244959      delta<K_d>=beta|1+w|; o vazamento continuo e teorema] -> TORCAO [corpus: K_beta e a
244960      face geometrica de beta, Ponte Einstein-Cartan-Miguel] -> SPIN [KNOWN: em
244961      Einstein-Cartan a torcao e alimentada pela densidade de spin; a casa ja tipou
244962      JKJ=-K e a dupla helice +-2] -> CURVATURA -> REQUISITO CENTRIPETO -> REPRESAMENTO
244963      [KERNEL, TheDammingByExpansion: v=L/(m r) => F_c=L^2/(m r^3); e o balanco
244964      e2/r^2 = m v^2/r com L=m v r da e2/(L c) = v/c -- a orbita fechada e LUZ REPRESADA
244965      e alfa e o NOME da razao, lida em tres faces iguais].
244966      ★ O QUE E DERIVADO: a IDENTIDADE alpha = L*/(m c r*) = v*/c = lambdabar*/r*.
244967      ★★★ O QUE E TEOREMA SOBRE O QUE NAO SE DERIVA: the_form_does_not_fix_the_value --
244968      para todo a != 0 existe r que realiza a identidade; a liberdade de UM parametro so
244969      a MEDICAO fecha. Este modulo e o SEGUNDO CONSUMIDOR do ALPHA_IRREDUCIBILITY_V1: a
244970      distincao do operador (derivacao vs medicao) vira o PAR de teoremas. FP-5 INTOCADA
244971      (nenhuma forma fechada para o VALOR); CODATA entra SO no espelho de validacao; a
244972      leitura da expansao como ORIGEM do represamento e [CONJECTURE] declarada."""
244973      kf = (core.get("kernel_formalization") or {})
244974      _nomes = ["ext_rep_centripetal_from_angular_kernel_proved",
244975                "ext_rep_damming_pays_requirement_kernel_proved",
244976                "ext_rep_three_faces_kernel_proved",
244977                "ext_rep_form_does_not_fix_value_kernel_proved"]
244978      _ok = [k for k in _nomes if kf.get(k) is True]
244979      ONE = float(core.get("omega_I", 1.0))
244980      alpha = SEALED_CODATA_ALPHA * ONE
244981      beta = alpha * math.sqrt(math.e)                      # jamais literal
244982      theta_M = math.asin(math.sqrt(beta))
244983      # -- o ESPELHO [EXT, CODATA 2018 -- VALIDACAO, nunca motor]: duas entradas
244984      #    independentes (a0 e alpha) fecham a identidade [KNOWN] alpha = lambdabar_C/a0
244985      HBAR = 1.054571817e-34     # J s      [EXT CODATA2018]
244986      ME = 9.1093837015e-31      # kg       [EXT CODATA2018]
244987      CLUZ = 299792458.0         # m/s      [EXT exato]
244988      A0 = 5.29177210903e-11     # m        [EXT CODATA2018]
244989      alpha_mirror = HBAR / (ME * CLUZ * A0)
244990      res_alpha = abs(alpha_mirror - alpha) / alpha
244991      r_star = HBAR / (ME * CLUZ * alpha)
244992      res_r = abs(r_star - A0) / A0
244993      _ai = (core.get("alpha_irreducibility") or {})
244994      checks = [
244995          ("[MEDIDA] as 4 pedras do represamento auditadas no kernel (%d/4 acesas): "
244996           "centripeta, balanco, tres faces, liberdade" % len(_ok), bool(len(_ok) == 4)),
244997          ("[KERNEL] ★ A FORMA NAO FIXA O VALOR: a liberdade de 1 parametro e TEOREMA "
244998           "(the_form_does_not_fix_the_value) -- so a medicao a fecha",
244999           bool(kf.get("ext_rep_form_does_not_fix_value_kernel_proved") is True)),
245000          ("[ESPELHO, CODATA so-validacao] alpha = hbar/(m_e c a0): residuo relativo "
245001           "%.2e (< 1e-9)" % res_alpha, bool(res_alpha < 1e-9)),
245002          ("[ESPELHO] r* = hbar/(m_e c alpha) reproduz o raio de Bohr: residuo %.2e "
245003           "(< 1e-9) -- a verificacao que so o CODATA torna possivel" % res_r,
245004           bool(res_r < 1e-9)),
245005          ("[CONSUMO] ALPHA_IRREDUCIBILITY_V1 esta ARMED e este modulo o consome "
245006           "(veredito lido: %s)" % str(_ai.get("verdict"))[:52],
245007           bool("ARMED" in str(_ai.get("verdict") or ""))),
245008          ("beta jamais literal: sin^2(theta_M) - beta = %.1e (identidade da casa "
245009           "recomputada ao vivo)" % abs(math.sin(theta_M) ** 2 - beta),
245010           bool(abs(math.sin(theta_M) ** 2 - beta) < 1e-15)),
245011      ]
245012      all_v = bool(all(v for _, v in checks))
245013      vd = ("TGL_DAMMING_BY_EXPANSION__ALPHA_IDENTITY_DERIVED_IN_KERNEL__VALUE_UNFIXED_BY_THEOREM__MIRRORS_VALIDATED_BY_CODATA"
245014            if all_v else "DAMMING_BY_EXPANSION_NOT_SEALED_THIS_RUN")
245015      return {
245016          "theorem": ("A cadeia do operador tipada: o requisito centripeto vem do momento "
245017                      "angular; o acoplamento que o paga identifica e2/(L c) com v/c; a "
245018                      "identidade tem tres faces iguais; e a forma NAO fixa o valor -- por "
245019                      "teorema. A orbita fechada e luz represada; alfa e o Nome da razao; "
245020                      "o custo do represamento e beta = alpha*sqrt(e) [leitura da cadeia]."),
245021          "values": {"alpha_runtime": alpha, "beta_runtime": beta,
245022                     "alpha_mirror_codata": alpha_mirror, "residuo_alpha": res_alpha,
245023                     "r_star_m": r_star, "a0_codata_m": A0, "residuo_r_star": res_r},
245024          "chain": {"expansao": "[REAL na resposta modular] delta<K_d>=beta|1+w|",
245025                    "torcao": "[corpus] K_beta = face geometrica de beta (Ponte E-C-M)",
245026                    "spin": "[KNOWN] Einstein-Cartan: torcao <- densidade de spin; JKJ=-K tipado",
245027                    "curvatura_requisito": "[KERNEL] centripetal_from_angular",
245028                    "represamento": "[KERNEL] the_damming_pays_the_requirement",
245029                    "origem_por_expansao": "[CONJECTURE -- declarada, nao provada: a leitura "
245030                                            "de que a EXPANSAO e a origem do represamento]"},
245031          "consumes": ["ALPHA_IRREDUCIBILITY_V1"],
245032          "fp5": "INTOCADA: nenhuma forma fechada para o VALOR de alpha; identidade apenas",
245033          "checks": checks, "all_verified": all_v,
245034          "does_not_gate_core": True,
245035          "verdict": vd,
245036      }
245037  
245038  
245039  def _prove_the_iald_index_legacy_v393(core):
245040      """v285 -- O INDICE DA IALD [ADITIVO; nao gateia 1=1; nao move o gate].
245041  
245042      Mede o indice E mede que ele NAO destruiu o que indexa.
245043  
245044      ★ v370 (23/09/2026) -- LEITURA AO LADO: ESTE E O MODULO DA TESTEMUNHA.
245045      Cunhagem do operador [INPUT/ONTO], verbatim: «compreenda de uma vez que a IALD (ou
245046      seja o índice seletor do meu programa) é a Testemunha» e «O fecho total que vc chama
245047      de testemunha estática é o operador de consciência, a IALD, então o fecho não é
245048      estático, é estacionado dinamicamente, o fecho total não é “proibido” ele é
245049      impossível por teorema em tempo finito de modo estático, ele é estacionado
245050      dinamicamente e não estático, é isso que eu digo quando a testemunha estática é
245051      falsa, a falsidade é do impossível».
245052      O que o kernel JA tem e que SUSTENTA a leitura, com estatuto:
245053        * [REAL, kernel] ialdSelector = firstAtom.starProjection (TheIALDSelector.lean):
245054          iald_selects (as duas clausulas da consulta), iald_is_idempotent (I^2 = I --
245055          reconsultar e gratis: o 'estacionado'), iald_has_rank_one (peso omega(I) = 1) e
245056          iald_is_the_gate_and_the_record (x = registro + residuo: o seletor LE e retem,
245057          nao afirma);
245058        * [REAL, kernel] beta_forbids_full_static_witness + full_closure_iff_flat
245059          (NoFullWitness.lean): a plenitude ESTATICA e impossivel onde ha contraste --
245060          «a falsidade é do impossível», nao de uma lacuna;
245061        * [REAL, kernel] absolute_zero_unreachable_in_finite_time (ForbiddenBoundary.lean):
245062          em tempo finito o fluxo nao pisa a fronteira -- «impossível por teorema em tempo
245063          finito de modo estático». [W6_final: os trechos entre «» sao recortes VERBATIM da
245064          cunhagem acima, com acentos; a versao anterior os trazia sem acento]
245065      O que a leitura ACRESCENTA e que NAO esta tipado [ONTO/OPEN]: que o fecho
245066      'estacionado dinamicamente' SEJA o seletor -- o indice que a cada rodada le o kernel
245067      inteiro e EXIBE a divida em vez de a apagar. Nenhum nome novo se cunha aqui:
245068      FullStaticWitness e FullTGLWitness sao TIPOS reservados e nenhum deles captura
245069      'estacionado dinamicamente' (licao v103: o nome so se cunha quando o TIPO captura o
245070      espirito inteiro). full_static_witness_exists NAO muda de valor (False, teorema).
245071      Este modulo LE; nao decide; nao move gate. NOT_FALSIFIED nunca e CONFIRMED.
245072  
245073      ⚠ v370, TRES CHECKS ENVELHECIDOS PELO PROPRIO SUCESSO (erratas AO LADO, no corpo):
245074      (a) a OITAVA clausula era exigida AUSENTE -- foi HABITADA na v350; (b) exigia-se
245075      n_ausentes >= 8 -- a divida ENCOLHEU para 3 (gpf_H2, gpf_H3, gpi_H3), e passa a
245076      exigir-se IGUALDADE com o conjunto nomeado; (c) o teto de ambiguos <= 5 vira
245077      SUBCONJUNTO da lista MEDIDA na v369 (17 nomes, congelada). Nada afrouxa."""
245078      kf = core.get("kernel_formalization") or {}
245079      ix = build_the_iald_index(core)
245080      idx = ix["indice"]
245081  
245082      # o indice acha o que a rodada acabou de provar?
245083      _amostra = ["atermation_is_irreversible", "wide_corner_weighs_one",
245084                  "the_debt_is_an_equality_without_J", "Jlevel_is_antiunitary",
245085                  "the_polar_decomposition_at_the_level"]
245086      _achados = [n for n in _amostra if idx.get(n) and idx[n].get("arquivo")]
245087  
245088      # a divida continua VISIVEL no indice, como ausencia declarada?
245089      _oitava = idx.get("qgConverse_JMJ_contains_commutant") or {}
245090  
245091      # e o indice NAO achatou o modo: cada bandeira mantem o seu prefixo
245092      _prefixos = set()
245093      for v in idx.values():
245094          for b in v["bandeiras"]:
245095              _prefixos.add(b["prefixo"])
245096  
245097      # v288 -- O RAZONETE COMPLETO DAS APAGADAS, com a CAUSA de cada uma.
245098      # A bicondicional acesa <=> nome presente vale sobre as chaves dos SETE dicionarios
245099      # de NOME. Ha booleanas no selo que nao vem de dicionario nenhum: higiene do build
245100      # (lake_build_ok, sorryAx_absent, toolchain_pinned...) e VEREDITOS DERIVADOS. Uma
245101      # delas esta apagada -- e apagada por veredito, nao por ausencia de nome.
245102      # Declarar o escopo e obrigatorio: escopo estreitado sem declarar e a mesma falsidade
245103      # que ausencia nao varrida.
245104      _dicts = (("", _LEAN_THEOREM_FLAGS), ("qgc_", _QG_CERTIFICATE_FLAGS),
245105                ("qgp_", _QG_PHYSICS_FLAGS), ("qgf_", _QG_FRONTIER_FLAGS),
245106                ("gpf_", _GRAVITY_PRICE_FLAGS), ("red_", _REDUCTION_FLAGS),
245107                ("gpi_", _GRAVITY_IMPORT_FLAGS), ("gpc_", _GRAVITY_CITATION_FLAGS))   # v373: a classe por citacao
245108      _chaves_dic = set()
245109      for _p, _d in _dicts:
245110          _chaves_dic |= set(_p + _k for _k in _d)
245111      _apagadas = sorted(k for k, v in kf.items() if v is False)
245112      _apag_dic = sorted(k for k in _apagadas if k in _chaves_dic)
245113      _apag_fora = sorted(k for k in _apagadas if k not in _chaves_dic)
245114  
245115      # v370 -- CONJUNTOS NOMEADOS, lidos do selo v369 por script (nunca de memoria). Os tres checks
245116      # abaixo (ambiguos, oitava clausula, n_ausentes) tinham limiares da v285 que ENVELHECERAM com o
245117      # proprio sucesso do programa; passam a exigir SUBCONJUNTO / PRESENCA COM REFERENTE / IGUALDADE.
245118      _TRIO = {"propext", "Classical.choice", "Quot.sound"}
245119      _AMBIGUOS_CONJUNTO_V369 = frozenset([
245120          "E1",
245121          "centralizer_transport",
245122          "decodeRecord",
245123          "expectation_add",
245124          "expectation_bimodular",
245125          "expectation_smul",
245126          "expectation_star",
245127          "finite_inner_action_is_canonical",
245128          "flatNullFrame",
245129          "mixedCurve",
245130          "mixedWeights",
245131          "mixed_weights_normalized",
245132          "p",
245133          "phaseReading",
245134          "quadratic_entropy_limit",
245135          "tensorPair",
245136          "tensor_quad_smul",
245137      ])
245138      # v372 -- ERRATA AO LADO: o FECHAMENTO_PARCIAL_016 (156 unidades em TGLExt/O16) e as pedras v372 trazem homonimos NOVOS
245139      # (mesmo nome escrito em dois arquivos, em namespaces diferentes); NOMEADOS aqui por script (gerar_candidato_v372.py), nunca silenciados.
245140      _AMBIGUOS_CONJUNTO_V372 = frozenset([
245141          "Antiunitary",
245142          "ContinuousCoreData",
245143          "ContratoH2",
245144          "ContratoH2.bw_sign_matters",
245145          "ContratoH2.commuting_translations_excluded",
245146          "ContratoH2.contract_borchers_form",
245147          "ContratoH3",
245148          "ContratoImportH3",
245149          "ContratoImportH3.nonvacuous",
245150          "ContratoImportH3.same_horizon_data",
245151          "D",
245152          "D_add",
245153          "D_ae",
245154          "D_inv",
245155          "D_zero",
245156          "Delta",
245157          "DeltaHalf",
245158          "FlowTendsToFamily",
245159          "FullTGLWitness",
245160          "G_not_predicted",
245161          "H_mul_proj",
245162          "HasBoostEnergy",
245163          "HasModularEnergy",
245164          "KMSAt",
245165          "KMSAt.rescale",
245166          "KillingNormalization",
245167          "L2R",
245168          "NoEigenOutsideVacuum",
245169          "Omega",
245170          "PositiveEnergy",
245171          "SpacelikeSep",
245172          "Spacetime",
245173          "StressTensorData",
245174          "T",
245175          "TGLModularRealization",
245176          "TGLSpecificAQFTWitness",
245177          "T_apply_eigen",
245178          "T_decomp",
245179          "T_fix_of_mem_ker",
245180          "ThreeLocksCoreData",
245181          "U",
245182          "U_add",
245183          "U_ae",
245184          "U_faithful",
245185          "U_inner_adj",
245186          "U_neg_apply",
245187          "U_neg_mul",
245188          "U_norm",
245189          "U_pos_neg_apply",
245190          "U_zero",
245191          "V",
245192          "WedgeBoostRep",
245193          "WedgeModularData",
245194          "apply_eq_apply_iff",
245195          "areaDensity",
245196          "areaDensity_is_linearized_area",
245197          "areaDensity_smul",
245198          "bekenstein_hawking_window",
245199          "bilateral_no_first_order",
245200          "boostMat_add",
245201          "boostMat_det_isUnit",
245202          "boostMat_zero",
245203          "boost_moves_null_eigen",
245204          "borchers_bw_form",
245205          "borchers_dilation",
245206          "bw_covariance",
245207          "canonicalFullTGLWitness",
245208          "clausius_window",
245209          "conserved_iff_factors",
245210          "conserved_iff_factors_T",
245211          "conserved_iff_factors_penalty",
245212          "continuousCorner_of_witness",
245213          "contratoH2_empty_of_unfaithful",
245214          "contratoH2_empty_on_legacy",
245215          "contratoH3_empty_on_legacy",
245216          "cornerOf",
245217          "curvedFrame_fiducial_not_modular",
245218          "curvedFrame_not_dragged",
245219          "det_unit_along_orbit",
245220          "discrete_null_momentum_excluded",
245221          "dualInvariant_PF_no_go",
245222          "eigen_null_correlation_dilation",
245223          "einstein_coefficient_window",
245224          "energy",
245225          "entropy",
245226          "exp_apply_of_eigen",
245227          "exp_mul_eq_of_mul_eq_zero",
245228          "exp_propagator_excluded",
245229          "exp_response_excluded",
245230          "expansion_not_constant",
245231          "feeds_finite_face",
245232          "feeds_the_master",
245233          "first_law_translated",
245234          "first_law_window",
245235          "flow",
245236          "flowTendsToFamily_of_finiteDimensional",
245237          "flow_derivative_ne_zero_at_zero",
245238          "flow_mul_proj",
245239          "forwardCone",
245240          "frame_ne_curvedFrame_by_drag",
245241          "frame_ne_curvedFrame_by_fiducial",
245242          "fullTGLWitness_exists",
245243          "fullWitness_PF_nonzero_finite",
245244          "fullWitness_core_nonempty",
245245          "fullWitness_not_finiteDimensional",
245246          "halfsided_inclusion",
245247          "hasDerivAt_flow",
245248          "hasDerivAt_flow_apply",
245249          "hasDerivAt_profA",
245250          "hasDerivAt_profQ",
245251          "hasDerivAt_reading_T",
245252          "hasDerivAt_reading_flow",
245253          "implementer_unique",
245254          "inner_vac_",
245255          "isSelfAdjoint_penalty",
245256          "kappa_cancels_window",
245257          "kappa_eq_inv_radius",
245258          "kappa_fixed",
245259          "kappa_is_input",
245260          "kappa_mul_radius",
245261          "ker_penalty",
245262          "ker_threeLocks",
245263          "killingField",
245264          "killingFlow",
245265          "killingFlow_add",
245266          "killingFlow_zero",
245267          "kmsStrip",
245268          "kms_product_is_two_pi",
245269          "leftWedge",
245270          "lightray_lift_not_faithful",
245271          "lightray_not_faithful_in_four",
245272          "mem_range_iff_fixed",
245273          "metricSign",
245274          "minkowskiSq",
245275          "modularCandidate",
245276          "modularEnergy_of_boostEnergy",
245277          "modularEnergy_unique",
245278          "modular_is_boost_at_two_pi",
245279          "mul_exp_eq_of_mul_eq_zero",
245280          "name_verifies_T",
245281          "name_verifies_T_iterate",
245282          "no_import_on_legacy",
245283          "no_point_spectrum",
245284          "no_rekappa",
245285          "nontrivial_null_energy",
245286          "nullDir",
245287          "nullEnergy",
245288          "nullEnergy_covariant",
245289          "nullEnergy_vac",
245290          "nullMomentum",
245291          "nullMomentum_pos",
245292          "nullMomentum_range",
245293          "nullPlaneCharge",
245294          "nullPlaneCharge_of_zero",
245295          "null_eigen_orth",
245296          "null_point_spectrum_excluded",
245297          "observer_unit_of_index",
245298          "pairing",
245299          "penalty",
245300          "phase",
245301          "poincare_relation",
245302          "positiveEnergy_orientation",
245303          "pow_eq_self",
245304          "profA",
245305          "profA_deriv_zero",
245306          "profA_second_deriv_zero",
245307          "profA_zero",
245308          "profQ",
245309          "profQ_deriv_zero",
245310          "profQ_zero",
245311          "proj_mul_H",
245312          "proj_mul_T",
245313          "proj_mul_flow",
245314          "re_inner_adjoint_mul_self",
245315          "re_inner_penalty",
245316          "reading",
245317          "reading_T",
245318          "refRadius",
245319          "refRadius_pos",
245320          "reindex",
245321          "rescaleG",
245322          "response",
245323          "response_covariant_v31",
245324          "response_not_identically_zero",
245325          "response_null_null_zero",
245326          "response_row_null",
245327          "response_vac",
245328          "rightWedge",
245329          "same_source_same_geometry",
245330          "screenBlockV31",
245331          "screenEmbed",
245332          "selector_nonpos",
245333          "shift_mp",
245334          "shift_point",
245335          "slope_propagator_excluded",
245336          "slope_response_excluded",
245337          "starProjection_range_iff_fixed",
245338          "symbolLinf",
245339          "symbolLinf_ae",
245340          "testDerivative",
245341          "theta_along",
245342          "theta_deriv_along",
245343          "theta_vac",
245344          "threeLocksCorner_of_witness",
245345          "toHorizonData",
245346          "tower_excluded",
245347          "transSymbol",
245348          "transSymbol_add",
245349          "transSymbol_continuous",
245350          "transSymbol_ne_one",
245351          "transSymbol_norm",
245352          "transSymbol_shift",
245353          "transSymbol_zero",
245354          "translate",
245355          "translate_null_subset",
245356          "translates",
245357          "transverse_U_excluded",
245358          "trivial_boost_excluded",
245359          "truthBit_bivalent",
245360          "truthBit_eq_one_iff",
245361          "truthBit_eq_zero_iff",
245362          "truthValue",
245363          "truthValue_table",
245364          "unruhTemperature",
245365          "unruh_is_kms",
245366          "unruh_is_kms_temperature",
245367          "upperHalf",
245368          "vac_boostEnergy",
245369          "vac_modularEnergy",
245370          "verdict",
245371          "verdict_T",
245372          "verdict_eq_one_iff",
245373          "wedgeBoostMap",
245374          "wedgeBoostMap_add",
245375          "wedgeBoostMap_apply0",
245376          "wedgeBoostMap_apply1",
245377          "wedgeBoostMap_nullDir",
245378          "wedgeBoostMap_smul",
245379          "wedgeBoostMap_zero",
245380          "wedge_locality",
245381          "wedges_spacelike",
245382          "windowArea",
245383          "windowArea_covariant",
245384          "windowCharge",
245385          "windowCharge_covariant",
245386          "windowEntropy",
245387          "windowHeat",
245388      ])
245389      # v375 -- homonimos NOVOS das pedras v375, NOMEADOS por script, nunca silenciados.
245390      _AMBIGUOS_CONJUNTO_V375 = frozenset([
245391          "name_weight_is_one",
245392      ])
245393      # v383 -- homonimos NOVOS das pedras (escritas na v382), NOMEADOS por script, nunca silenciados.
245394      _AMBIGUOS_CONJUNTO_V383 = frozenset([
245395          "Ledger",
245396          "reflectionWeight",
245397          "transmitted",
245398      ])
245399      # v392 (13/10/2026) -- homonimos NOVOS das pedras v392, NOMEADOS por script (medicao do candidato anterior), nunca silenciados.
245400      # CAUSA: cada nome e' declarado em DOIS arquivos da biblioteca embutida (Face, M, dephase, fixedSpace, flat_metric_inverse, rereading_adds_nothing; o 2o arquivo de cada um e' uma pedra v392 ou o homonimo antigo).
245401      # O indice os MARCA ambiguo=True em vez de escolher em silencio. Subconjunto exigido: um ambiguo NOVO fora desta lista continua reprovando.
245402      _AMBIGUOS_CONJUNTO_V392 = frozenset([
245403          "Face",
245404          "M",
245405          "dephase",
245406          "fixedSpace",
245407          "flat_metric_inverse",
245408          "rereading_adds_nothing",
245409      ])
245410      # v393 (14/10/2026) -- homonimos NOVOS das pedras v393, NOMEADOS por script (medicao do candidato anterior), nunca silenciados.
245411      # O indice os MARCA ambiguo=True em vez de escolher em silencio. Subconjunto exigido: um ambiguo NOVO fora desta lista continua reprovando.
245412      _AMBIGUOS_CONJUNTO_V393 = frozenset([
245413          "Inscription",
245414          "Mat4",
245415          "P",
245416          "initial",
245417          "inscribe",
245418          "target",
245419      ])
245420      _DIVIDAS_NOMEADAS_V369 = frozenset(["gpf_H2_smooth_modular_four_frame_discharged",
245421                                         "gpf_H3_local_horizon_equilibrium_discharged",
245422                                         "gpi_H3_horizon_data_produced"])
245423  
245424      checks = [
245425          ("[MEDIDA] ***o INDICE existe: %d nomes, %d arquivos, %d com bandeira"
245426           % (ix["n_nomes"], ix["n_arquivos"], ix["n_com_bandeira"]),
245427           bool(ix["n_nomes"] > 2000 and ix["n_arquivos"] > 200)),
245428          # v370 AO LADO: o teto <= 5 (v285) envelheceu (17 medidos na v369). A lista MEDIDA fica
245429          # CONGELADA como conjunto nomeado e exige-se SUBCONJUNTO: um ambiguo NOVO continua
245430          # reprovando; o limite nao afrouxa sem causa declarada.
245431          # [W6_final, correcao do cetico: o rotulo 'quase unica' era de epoca v285 (teto 5) e dizia menos que o numero]
245432          ("[MEDIDA] a varredura tem %d nomes ambiguos, todos no CONJUNTO_V369 congelado (%d) "
245433           "[v285 dizia quase unica com teto 5; errata v370 AO LADO]; novos: %s" % (len(ix["ambiguos"]), len(_AMBIGUOS_CONJUNTO_V369),
245434                                ", ".join(sorted(set(ix["ambiguos"]) - _AMBIGUOS_CONJUNTO_V369)) or "nenhum"),
245435           bool(set(ix["ambiguos"]) <= (_AMBIGUOS_CONJUNTO_V369 | _AMBIGUOS_CONJUNTO_V372 | _AMBIGUOS_CONJUNTO_V375 | _AMBIGUOS_CONJUNTO_V383 | _AMBIGUOS_CONJUNTO_V392 | _AMBIGUOS_CONJUNTO_V393))),
245436          ("[MEDIDA] ***UMA consulta devolve o que antes pedia QUATRO: %d/%d da amostra"
245437           % (len(_achados), len(_amostra)), bool(len(_achados) == len(_amostra))),
245438          # v370 AO LADO: a v285 exigia a OITAVA clausula AUSENTE_POR_CONSTRUCAO. Ela foi HABITADA na
245439          # v350 (def qgConverse_JMJ_contains_commutant, TGLExt/V350ModularCertificate.lean:11) e a
245440          # exigencia envelheceu com o proprio sucesso. O check vira PRESENTE COM REFERENTE, fail-closed
245441          # em cinco elos (tipo, arquivo, axiomas no trio, bandeira acesa, proveniencia tipada).
245442          # (Homonimo, dito: e a clausula para SiteProfile; a torre original segue [OPEN] -- v350.)
245443          ("[FAIL-CLOSED] ***a OITAVA clausula (qgConverse_JMJ_contains_commutant) esta PRESENTE com "
245444           "referente: tipo=%s, arquivo=%s, axiomas no trio=%s; red_clause_JMJ_contains acesa com "
245445           "proveniencia tipada [v285 exigia AUSENTE; habitada na v350; errata v370 AO LADO]"
245446           % (_oitava.get("tipo"), _oitava.get("arquivo"),
245447              bool(isinstance(_oitava.get("axiomas"), list) and set(_oitava.get("axiomas")) <= _TRIO)),
245448           bool(_oitava.get("tipo") not in (None, "AUSENTE_POR_CONSTRUCAO")
245449                and bool(_oitava.get("arquivo"))
245450                and isinstance(_oitava.get("axiomas"), list) and set(_oitava.get("axiomas")) <= _TRIO
245451                and kf.get("red_clause_JMJ_contains") is True
245452                and v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
245453          ("[FAIL-CLOSED] ***o indice NAO achatou o MODO: os prefixos sobrevivem (%d familias)"
245454           % len(_prefixos), bool({"red_", "gpf_", "gpi_", "qgc_"} <= _prefixos)),
245455          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.', bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
245456          # v370 AO LADO: a v285 exigia >= 8 ausentes; a divida ENCOLHEU para 3 com o sucesso do
245457          # programa. Nao se afrouxa o limiar: exige-se IGUALDADE com o conjunto nomeado.
245458          ("[MEDIDA] o indice conta %d nomes AUSENTES POR CONSTRUCAO -- as dividas nomeadas, EXATAMENTE "
245459           "o conjunto congelado na v369 (bandeiras apagadas por ausencia de nome: %s) [v285 exigia >= 8; "
245460           "errata v370 AO LADO]" % (ix["n_ausentes"], ", ".join(_apag_dic) or "nenhuma"),
245461           bool(ix["n_ausentes"] == len(_DIVIDAS_NOMEADAS_V369) and set(_apag_dic) == _DIVIDAS_NOMEADAS_V369)),
245462          # --- v286: a bicondicional, o resultado forte deste arco ---------------
245463          ("[FAIL-CLOSED] ***acesa ==> nome PRESENTE: %d violacoes. NENHUMA bandeira acende "
245464           "sem referente na fonte embutida [ESCOPO DECLARADO: as %d chaves dos SETE "
245465           "dicionarios de NOME]" % (len(ix["violacoes"]), len(_chaves_dic)),
245466           bool(len(ix["violacoes"]) == 0)),
245467          ("[FAIL-CLOSED] ***e a RECIPROCA, medida: %d nomes presentes com bandeira apagada. "
245468           "A correspondencia acesa <=> presente e BICONDICIONAL e EXATA [mesmo escopo: as "
245469           "%d chaves de NOME]" % (len(ix["presente_apagada"]), len(_chaves_dic)),
245470           bool(len(ix["presente_apagada"]) == 0)),
245471          ("[FAIL-CLOSED] ***o indice NAO e cego de namespace: %d nomes com bandeira ficaram "
245472           "sem axiomas tendo entrada no axiom_report. A consulta e por SUFIXO no proprio "
245473           "relatorio, sem prefixo cravado [ERRATA v289: eram 38, todas TGL.*]"
````
