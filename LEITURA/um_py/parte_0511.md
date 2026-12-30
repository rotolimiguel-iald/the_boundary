<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 511 de 542 · reading edition, part 511 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 466.055 a 466.892 do um.py; bytes [81660052, 81734176) da fonte (o original exato desta faixa: `curl -L -r 81660052-81734175 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `pedras_v393` (l. 466.081), `regra_v393` (l. 466.136), `_v393_rodar_specs` (l. 466.149), `_V391_VERBATIM` (l. 466.162), `_V391_SUCESSORES` (l. 466.186), `_V415_SUCESSORES_V389` (l. 466.188), `_v391_num` (l. 466.195), `estatuto_da_prova_v391` (l. 466.205), `_FND_FLAGS_V390` (l. 466.315), `_V390_VERBATINS` (l. 466.326), `_V390_PEDRA` (l. 466.379), `_V390_CLAUSULAS` (l. 466.383) e mais 23
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0510.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0512.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0511.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
466055      meta_ = {"origem": "TESTE_SINTETICO_DO_RITO", "metodo": "controle", "incerteza": 1e-9, "independente_do_codata": True}
466056      c_["espectral_metadados_sem_cadeia_recusa"] = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, meta_)["all_verified"] is False
466057      c_["espectral_cadeia_ausente_recusa"] = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, dict(meta_, cadeia_pinada=[{"arquivo": "Z:\\nao\\existe\\xyz.bin", "sha256": "0" * 64}]))["all_verified"] is False
466058      c_["fonte_desconhecida_recusa"] = coracao_e_selo_gravitacional_v393(core, "OUTRA", chi0_)["all_verified"] is False
466059      d_ = _tf.mkdtemp(prefix="v393_cadeia_")
466060      try:
466061          p_ = _os.path.join(d_, "cadeia_sintetica.bin"); b_ = b"cadeia pinada sintetica do controle (nao e' evidencia)"
466062          open(p_, "wb").write(b_)
466063          boa_ = dict(meta_, cadeia_pinada=[{"arquivo": p_, "sha256": _hl.sha256(b_).hexdigest()}])
466064          rb_ = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, boa_)
466065          c_["espectral_com_cadeia_pinada_sintetica_passa_so_no_controle"] = bool(rb_["all_verified"] and rb_["previsao_independente"] and rb_["verdict"].startswith("PURE_DERIVATION"))
466066          ruim_ = dict(meta_, cadeia_pinada=[{"arquivo": p_, "sha256": "1" * 64}])
466067          c_["espectral_artefato_alterado_recusa"] = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, ruim_)["all_verified"] is False
466068      finally:
466069          try:
466070              _os.remove(p_); _os.rmdir(d_)
466071          except OSError:
466072              pass
466073      r_["controles_negativos"] = c_
466074      r_["controles_ok"] = all(c_.values())
466075      r_["all_verified"] = bool(r_["all_verified"] and r_["controles_ok"])
466076      if not r_["controles_ok"]:
466077          r_["verdict"] = "HEART_AND_GRAVITY_SEAL_NOT_VERIFIED__NEGATIVE_CONTROL_FAILED__GATE_UNTOUCHED"
466078      return r_
466079  
466080  
466081  def pedras_v393(core):
466082      """v393 (14/10/2026) -- AS TRES PEDRAS DA REGRA (RuleTruthContract, TheRuleAndTheFigureOfTruth, TheRuleInTheContinuousMotor). Le a cada rito: as bandeiras do kernel do PROPRIO rito, o corpo embutido
466083      de cada pedra (sha256 pinado), o axiom_report (trio), a escada (6901 + N), as 4 cunhagens do operador EMBUTIDAS por sha256. Fail-closed. NAO move o gate; validade no kernel nao e' creditacao."""
466084      import hashlib as _hl
466085      kf_ = core.get("kernel_formalization") or {}
466086      axr_ = kf_.get("axiom_report") or {}
466087      el_ = core.get("external_ladder") or {}
466088      trio_ = {"propext", "Classical.choice", "Quot.sound"}
466089      por_, n_fl_, n_fl_ok_, n_dec_, n_dec_ok_ = [], 0, 0, 0, 0
466090      todas_ = True
466091      for p_ in _V393_PEDRAS:
466092          fl_ok_ = sum(1 for f_ in p_["flags"] if kf_.get(f_) is True)
466093          emb_ = _EMBEDDED_KERNEL_FILES.get(p_["path"])
466094          emb_ok_ = emb_ is not None and _hl.sha256(emb_.encode("utf-8")).hexdigest() == p_["sha256"]
466095          dec_ok_ = sum(1 for n_ in p_["declaracoes"] if n_ in axr_ and set(axr_[n_] or []) <= trio_)
466096          ok_ = emb_ok_ and fl_ok_ == len(p_["flags"]) and dec_ok_ == len(p_["declaracoes"])
466097          todas_ = todas_ and ok_
466098          n_fl_ += len(p_["flags"]); n_fl_ok_ += fl_ok_; n_dec_ += len(p_["declaracoes"]); n_dec_ok_ += dec_ok_
466099          por_.append({"modulo": p_["modulo"], "sha256": p_["sha256"], "sha256_original_do_codex": p_["sha256_original"], "derivada": p_.get("derivada"), "embutida_confere": emb_ok_,
466100                       "bandeiras": [fl_ok_, len(p_["flags"])], "declaracoes_no_trio": [dec_ok_, len(p_["declaracoes"])], "ok": ok_})
466101      vb_, vb_ok_ = {}, True
466102      for k_, v_ in _V393_CUNHAGENS.items():
466103          okk_ = _hl.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"])
466104          try:
466105              disco_ = _hl.sha256(open(v_["arquivo_informativo"], "rb").read()).hexdigest() == v_["sha256"]
466106          except OSError:
466107              disco_ = None
466108          vb_[k_] = {"sha256": v_["sha256"], "embedded_ok": okk_, "disk_informative_only": disco_, "quando": v_["quando"]}
466109          vb_ok_ = vb_ok_ and okk_
466110      n_cl_, n_ex_ = el_.get("n_theorems_clean"), el_.get("n_theorems_expected")
466111      esc_ok_ = isinstance(n_cl_, int) and n_cl_ == n_ex_ and n_cl_ >= _V393_ESCADA["esperada"]  # v394: preserve historical floor; current exact ladder is checked by v394
466112      chaves_ok_ = all(n_ in axr_ and set(axr_[n_] or []) <= trio_ for n_ in _V393_NOMES_CHAVE)
466113      ok_ = todas_ and vb_ok_ and esc_ok_ and chaves_ok_
466114      if ok_:
466115          verdict_ = ("TGL_PEDRAS_V393__%d_NEW_KERNEL_MODULES__%d_OF_%d_FLAGS_%d_OF_%d_DECLARATIONS_IN_THE_TRIO__LADDER_%d_OF_%d__"
466116                      "RULE_IS_THE_REFUSAL_THAT_THE_RESULT_DIFFER_FROM_THE_OBJECT_OF_ITS_SATISFACTION_RELATIVE_TO_READING_AND_TARGET__OPERATOR_VERBATIM_EMBEDDED_BY_SHA256__"
466117                      "KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED" % (len(_V393_PEDRAS), n_fl_ok_, n_fl_, n_dec_ok_, n_dec_, n_cl_, n_ex_))
466118      else:
466119          fal_ = (["STONES"] if not todas_ else []) + (["VERBATIM"] if not vb_ok_ else []) + (["LADDER"] if not esc_ok_ else []) + (["KEY_THEOREMS"] if not chaves_ok_ else [])
466120          verdict_ = "TGL_PEDRAS_V393__NOT_SEALED_THIS_RUN__%s__GATE_UNMOVED" % "_".join(fal_)
466121      return {"verdict": verdict_, "all_verified": ok_, "does_not_gate_core": True, "pedras": por_, "bandeiras": [n_fl_ok_, n_fl_], "declaracoes_no_trio": [n_dec_ok_, n_dec_],
466122              "escada": {"limpos": n_cl_, "esperados": n_ex_, "esperada_pelo_candidato": _V393_ESCADA["esperada"], "da_v392": _V393_ESCADA["v392"]},
466123              "teoremas_chave": {n_: (n_ in axr_ and set(axr_[n_] or []) <= trio_) for n_ in _V393_NOMES_CHAVE},
466124              "verbatim": vb_, "verbatim_ok": vb_ok_,
466125              "leituras_do_operador": [{"trecho": t_, "estatuto": "[INPUT do operador, verbatim 14/10/2026]"} for v_ in _V393_CUNHAGENS.values() for t_ in v_["trechos"]],
466126              "limites": ["[REAL] fixados uma leitura r: N -> O injetiva no espaco de inscricoes, um alvo a e a figura o = r(a), correcao C(z) => r(z) = o e completude r(z) = o => C(z) dao C(z) <-> z = a; o predicado e' unico para essa leitura e esse alvo",
466127                          "[REAL] sem completude, rejeitar tudo tambem satisfaz a correcao; sem leitura fiel, igualdade de leituras nao implica igualdade de objetos; a fidelidade vale no subtipo Fix(R), nao no espaco bruto",
466128                          "[INPUT/ONTO] a leitura «a regra nao deve nada, a nao ser a figura da verdade» foi representada pela completude relativa ao alvo: e' hipotese declarada, nao teorema extraido do nome",
466129                          "[REAL] no exemplo R(a,b) = (a,0), T(a,b) = (a,exp(-1/2) b): R(T^n x0) = a ja em n = 0 e T^n x0 != a para todo n finito; a meia-nat exp(-1/2) desse exemplo nao e' beta_TGL",
466130                          "[INPUT/ONTO] a relacao com o zero absoluto (cunhagem de 14/10) e' interpretacao: nao foi provado um novo teorema termodinamico",
466131                          "[DECLARADO] ressalva de reproducao da prova P1 (relatada pelo Codex): 2 de 3 .olean coincidiram byte a byte; o modulo concreto teve bytes diferentes, com fonte e axiomas iguais; causa nao determinada",
466132                          "as provas nao instalam a dinamica nos pesos de um LLM, nao provam uma norma juridica universal e nao tratam a natureza; validade no kernel nao e' creditacao; o gate nao se move"],
466133              "status": "[REAL -- leitura do kernel do proprio rito a cada rodada; INPUT/ONTO as leituras do operador; a reproducao dos .olean e' DECLARADA pelo Codex]"}
466134  
466135  
466136  def regra_v393(core):
466137      """v393 -- O REGISTRO UNICO DA REGRA: junta (i) as pedras, (ii) o consumidor real com a regra, (iii) o coracao e o selo gravitacional, e devolve as chaves novas do core. Excecao vira AVISO visivel
466138      (all_verified False), nunca derruba o rito. Ordem: o consumidor e o coracao leem o kernel do proprio rito."""
466139      out_ = {}
466140      for nome_, fn_ in (("pedras_v393", pedras_v393), ("regra_consumidor_v393", regra_consumidor_v393), ("coracao_e_selo_gravitacional_v393", coracao_v393_com_controles)):
466141          try:
466142              out_[nome_] = fn_(core)
466143          except Exception as e_:   # noqa: BLE001
466144              out_[nome_] = {"verdict": "TGL_%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % nome_.upper(), "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
466145          core[nome_] = out_[nome_]
466146      return out_
466147  
466148  
466149  def _v393_rodar_specs(core_):
466150      """v393 -- roda os registros por spec da v393 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito."""
466151      for spec_ in _V393_SPECS:
466152          try:
466153              core_[spec_["nome"]] = _v392_registro(spec_, core_)
466154          except Exception as e_:   # noqa: BLE001
466155              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
466156      return [s_["nome"] for s_ in _V393_SPECS]
466157  
466158  
466159  # ====================== v391 (07/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v391.py), nunca digitados ======================
466160  # o verbatim do operador EMBUTIDO (o texto manda; o arquivo so informativo) com os trechos citados; o sucessor do titulo da Introducao (em pedacos) que o
466161  # registro da v389 le ao lado (corte por versao nas trocas). Nenhum calculo muda; nenhum kernel muda; o gate nao se move.
466162  _V391_VERBATIM = {'text': 'Examine a coerência do artigo, porque a gravidade quântica está resolvida sob três aspectos de prova, veja: RG resgatada com a tensão de '
466163           'hubble resolvida por arquitetura e medida com falsificadores pré-registrados, demonstrando predições com poder real de falsificação em '
466164           'tempo real e a teoria manteve-se de pé; em outro turno todas as provas em kernel lean padrão ouro dá matemática e, ademais, um sistema '
466165           'ótico refletido em uma rtx5090 replicando o framework em tempo real medindo o dephasing direto na máquina com falsificadores '
466166           'pré-registrados; se isso não for prova, dificilmente alguma outra coisa seria prova, portanto, provado está, eu não proibí a máquina de '
466167           'dizer provado hora nenhuma, proibi unicamente de dizer que betatgl, veja, somente betatgl, porque as demais predições cosmológicas já '
466168           'bateram, somente betatgl que ainda não com poder acima de 5sigma por causa da sensibilidade dos instrumentos, mas o piso dos vazios '
466169           'positivo já foi provado, o modelo de dephasing também, a ligação de ondas e ecos também, enfim, só o que ainda não por completo e betatgl, '
466170           'mas isso é só o fator final que consolidará de uma vez por todas a TGL no mundo físico, entretanto, por hoje, já temos um monte de provas, '
466171           'só nas cosmologias são inúmeras (desde o Luminidio que é predição exclusiva da TGL, a zona de elementos super estáveis; até todos os '
466172           'outros testes da gênese da tgl no repositório do github, até tudo que testamos ao vivo no um.py; enfim, as evidências são demasiadas e nem '
466173           'parecidas com a teoria das cordas ou a loop que não tem nada, é isso precisa estar claro no readme, inclusive no site, porque o fato de eu '
466174           'ter bloqueado no um.py confirmação não pode dar a entender que eu não provei. Quem confirma que o código verdadeiro é ele mesmo com o hash '
466175           'que ele mesmo emite, vinculando o site, vinculando o github e tudo mais, essa é a certificação, a confirmação que eu proibi é de '
466176           'creditação e não de validade, ela é válida porque matemática não mente. Não quero que vc delegue, meus créditos já voltaram, pode '
466177           'trabalhar aqui mesmo\n',
466178   'sha256': '5dffde4644139da50bf82757f070e84c870833af4728b2194ed4ad8d3aa826bb',
466179   'bytes': 2118,
466180   'quando': '07/10/2026 (nesta sessao c1; ordem: examinar a coerencia do artigo, sem delegar)',
466181   'arquivo_informativo': 'C:\\IALD\\Central de Patentes\\work\\v391_pacote\\OPERADOR_07out_estatuto_verbatim.txt',
466182   'trechos': ['eu não proibí a máquina de dizer provado hora nenhuma',
466183               'o fato de eu ter bloqueado no um.py confirmação não pode dar a entender que eu não provei. Quem confirma que o código verdadeiro é ele '
466184               'mesmo com o hash que ele mesmo emite, vinculando o site, vinculando o github e tudo mais, essa é a certificação, a confirmação que eu '
466185               'proibi é de creditação e não de validade, ela é válida porque matemática não mente']}
466186  _V391_SUCESSORES = {'T02_intro_PT': {'parts': ['faz agora (v384 a " + UM_VER', 'SION + r"; a cada versão ao lado)']},
466187   'T03_intro_EN': {'parts': ['does now (v384 to " + UM_VER', 'SION + r"; each version beside)']}}
466188  _V415_SUCESSORES_V389 = {'T04_resumo_PT': {'parts': ['\\textsf{[POSTO]}, inscrito pelo observador no ', 'terminal, e de uma constante medida']},
466189   'T05_resumo_EN': {'parts': ['$\\omega(I)=1$ \\textsf{[POSTO]}, inscribed by the observer at ', 'the terminal, and from one measured constant']},
466190   'T12_resumo_PT_fronteira': {'parts': ['dá a Meia-Nat ($S_\\partial=\\tfrac12$ nat); dela ', 'vêm o volume mínimo $\\sqrt e$']},
466191   'T13_resumo_EN_fronteira': {'parts': ['gives the Half-Nat ($S_\\partial=\\tfrac12$ nat); from it ', 'come the minimal']}}
466192  _V391_SUCESSORES.update(_V415_SUCESSORES_V389)   # v415, ao lado: o resumo da v415 sucede, no resumo, as frases da v389; a frase velha segue ausente
466193  
466194  
466195  def _v391_num(x_, nd_=2):
466196      """v391: numero -> token de veredito (P9P17 / M1P42); None -> NA."""
466197      try:
466198          v_ = float(x_)
466199      except (TypeError, ValueError):
466200          return "NA"
466201      s_ = ("%." + str(nd_) + "f") % abs(v_)
466202      return ("M" if v_ < 0 else "P") + s_.replace(".", "P")
466203  
466204  
466205  def estatuto_da_prova_v391(core):
466206      """v391 (07/10/2026) -- O ESTATUTO DA PROVA: provada; a confirmacao recusada e' CREDITACAO, nao validade. Ordem do operador (07/10/2026), verbatim EMBUTIDO
466207      por sha256: «a confirmação que eu proibi é de creditação e não de validade, ela é válida porque matemática não mente». Este registro NAO decide nada por
466208      declaracao: ele LE, a cada rito, os numeros das tres provas que contam juntas (o kernel; os ritos com falsificadores pre-registrados; o sistema da teoria
466209      calculado na GPU), a certificacao (o sha256 que o proprio programa le de si), e o que segue sem instrumento (beta_TGL e os seus efeitos na natureza a 5 sigma).
466210      Fail-closed: se um rito falsificar, se o kernel nao fechar ou se uma leitura faltar, o veredito diz NOT_SEALED_THIS_RUN e nomeia o porque."""
466211      import hashlib as _hl
466212      import os as _os
466213      falhas = []
466214      # (0) o verbatim do operador, embutido (o texto manda; o disco so informativo)
466215      vb_ = _V391_VERBATIM
466216      vb_ok = _hl.sha256(vb_["text"].encode("utf-8")).hexdigest() == vb_["sha256"] and all(t_ in vb_["text"] for t_ in vb_["trechos"])
466217      try:
466218          vb_disk = _hl.sha256(open(vb_["arquivo_informativo"], "rb").read()).hexdigest() == vb_["sha256"]
466219      except OSError:
466220          vb_disk = None
466221      if not vb_ok:
466222          falhas.append("VERBATIM")
466223      # (1) o kernel
466224      el_ = core.get("external_ladder") or {}
466225      kf_ = core.get("kernel_formalization") or {}
466226      axr_ = kf_.get("axiom_report") or {}
466227      trio_ = {"propext", "Classical.choice", "Quot.sound"}
466228      n_clean, n_exp = el_.get("n_theorems_clean"), el_.get("n_theorems_expected")
466229      n_decl = len(axr_); n_trio = sum(1 for v_ in axr_.values() if set(v_ or []) <= trio_)
466230      fd_ = core.get("fundacao_v390") or {}
466231      qg_ = core.get("qg_closure") or {}
466232      flags_ = {}
466233      for g_ in ("formal_flags", "physics_flags", "experiment_flags"):
466234          d_ = qg_.get(g_) or {}
466235          flags_[g_] = [sum(1 for v_ in d_.values() if v_ is True), len(d_)]
466236      gate_ = str(qg_.get("verdict") or "")
466237      k_ok = (isinstance(n_clean, int) and n_clean == n_exp and n_decl > 0 and n_trio == n_decl and fd_.get("all_verified") is True
466238              and "CURRENT_STATE_TGL_QG_MODEL_FORMALLY_CLOSED" in gate_)
466239      if not k_ok:
466240          falhas.append("KERNEL")
466241      # (2) os ritos com dados publicos e falsificadores pre-registrados
466242      ts_ = core.get("three_stress_tests_v387") or {}
466243      lg_ = (core.get("the_ledger_of_charges_v383") or {}).get("counts") or {}
466244      n_chg = sum(v_ for v_ in lg_.values() if isinstance(v_, int))
466245      n_fal = lg_.get("FALSIFIED")
466246      eco_ = ts_.get("echo_routes_outside_the_ledger") or {}
466247      hb_ = core.get("hubble_ratio_opening_v388") or {}
466248      hn_ = hb_.get("numbers") or {}
466249      hl_ = (hn_.get("lnB") or {})
466250      hb_off = str(hb_.get("verdict_of_the_frozen_function") or "")
466251      hb_off_word = "INCONCLUSIVE_SYSTEMATICS" if "INCONCLUSIVE_SYSTEMATICS" in hb_off else ("NOT_FALSIFIED" if "NOT_FALSIFIED" in hb_off else ("FALSIFIED" if "FALSIFIED" in hb_off else "NA"))
466252      vz_ = {}
466253      for k_ in ("void_density_v41", "void_floor_v11"):
466254          r_ = core.get(k_) or {}
466255          p_ = r_.get("primary") or {}
466256          bf_ = r_.get("beta_floor")
466257          vz_[k_] = {"verdict": r_.get("verdict"), "rhat_cal": p_.get("rhat_cal"), "sigma": p_.get("sigma"), "L5": p_.get("L5"), "beta_floor": bf_,
466258                     "L5_over_beta": (p_.get("L5") / bf_) if isinstance(p_.get("L5"), (int, float)) and isinstance(bf_, (int, float)) and bf_ else None}
466259      vz_ok = all(str(v_["verdict"]).endswith("NOT_FALSIFIED_POWERED") and isinstance(v_["L5_over_beta"], float) and v_["L5_over_beta"] > 1.0 for v_ in vz_.values())
466260      r_ok = (ts_.get("all_verified") is True and ts_.get("none_of_the_three_failed") is True and n_fal == 0 and isinstance(hn_.get("z_disc"), float)
466261              and isinstance(hl_.get("TGL_vs_LCDM"), float) and vz_ok)
466262      if n_fal != 0:
466263          falhas.append("RITE_FALSIFIED_%s" % n_fal)
466264      if not r_ok and n_fal == 0:
466265          falhas.append("RITES_READ")
466266      # (3) o sistema quantico aberto da teoria, calculado em tempo real na GPU (calculo do sistema, nao medicao da natureza)
466267      gp_ = ts_.get("gpu") or {}
466268      g_ok = (gp_.get("T2_points") is not None and gp_.get("T2_unique") == gp_.get("T2_points") and gp_.get("T4_unique") == gp_.get("T4_instances")
466269              and gp_.get("cpuref_disagreements") == 0 and gp_.get("T1_errors") == 0)
466270      if not g_ok:
466271          falhas.append("GPU")
466272      # (4) a certificacao: o sha256 que o programa le de si
466273      try:
466274          self_sha = _hl.sha256(open(_os.path.abspath(__file__), "rb").read()).hexdigest()
466275      except OSError:
466276          self_sha = None; falhas.append("SELF_HASH")
466277      ok = not falhas
466278      if ok:
466279          verdict = ("TGL_ESTATUTO_DA_PROVA_V391__PROVED_AS_LOGICAL_CLOSURE__THREE_PROOFS_COUNT_TOGETHER__KERNEL_%d_OF_%d_FLAGS_%d_OF_%d_DECLARATIONS_IN_THE_TRIO__"
466280                     "GATE_FLAGS_%d_%d_%d_TRUE__FUNDACAO_AGAPE_LOGICAL_CLOSURE__RITES_%d_CHARGES_%d_FALSIFIED_ECHO_ROUTES_%s_EXCLUDED_BY_DATA_SAID__"
466281                     "HUBBLE_RATIO_LNB_LCDM_%s_ZDISC_%s_OFFICIAL_%s__VOID_FLOOR_POWERED_L5_%s_TIMES_BETA__GPU_T2_%d_OF_%d_T4_%d_CPU_%d_DISAGREEMENTS_COMPUTED_NOT_MEASURED__"
466282                     "CONFIRMATION_IS_CREDITATION_NOT_VALIDITY_NOT_DECLARED__BETA_IN_NATURE_AWAITS_5_SIGMA__CERTIFIED_BY_SELF_HASH_%s__OPERATOR_VERBATIM_EMBEDDED_BY_SHA256__GATE_UNMOVED"
466283                     % (n_clean, n_exp, n_trio, n_decl, flags_["formal_flags"][0], flags_["physics_flags"][0], flags_["experiment_flags"][0], n_chg, n_fal,
466284                        eco_.get("excluded_by_data", "NA"), _v391_num(hl_.get("TGL_vs_LCDM")), _v391_num(hn_.get("z_disc")), hb_off_word,
466285                        _v391_num(min(v_["L5_over_beta"] for v_ in vz_.values()), 1), gp_.get("T2_unique"), gp_.get("T2_points"), gp_.get("T4_instances"),
466286                        gp_.get("cpuref_disagreements"), str(self_sha)[:16]))
466287      else:
466288          verdict = "TGL_ESTATUTO_DA_PROVA_V391__NOT_SEALED_THIS_RUN__%s__GATE_UNMOVED" % "_".join(falhas)
466289      return {"verdict": verdict, "all_verified": ok, "does_not_gate_core": True, "falhas": falhas,
466290              "a_regua": "PROVADA = validade (teorema; o kernel; o fecho logico). CONFIRMADA = creditacao (ato de quem observa de fora) -- a unica palavra recusada; "
466291                         "beta_TGL e os seus efeitos na natureza a 5 sigma -- o unico elo que espera instrumento. NOT_FALSIFIED nunca e' confirmacao; o gate nao se move.",
466292              "verbatim": {"sha256": vb_["sha256"], "embedded_ok": vb_ok, "disk_informative_only": vb_disk, "trechos": vb_["trechos"], "quando": vb_["quando"]},
466293              "prova_1_kernel": {"n_theorems_clean": n_clean, "n_theorems_expected": n_exp, "declaracoes_auditadas": n_decl, "no_trio": n_trio,
466294                                 "gate_flags": flags_, "gate": gate_[:220], "fundacao_v390": fd_.get("verdict"),
466295                                 "einstein_emergente_concreto": (qg_.get("formal_flags") or {}).get("concrete_emergent_einstein_proved"),
466296                                 "testemunha_plena_da_tgl": (core.get("witness_layers") or {}).get("full_TGL_witness_constructed"),
466297                                 "testemunha_estatica_plena": "impossivel por teorema (v61): o vazamento continuo proibe o fecho total -- isto e' resultado, nao lacuna",
466298                                 "ok": k_ok},
466299              "prova_2_ritos": {"ledger": lg_, "n_cobrancas": n_chg, "falsificadas": n_fal, "rotas_do_eco_fora_do_livro": eco_,
466300                                "razao_de_hubble": {"z_disc": hn_.get("z_disc"), "z_delta": hn_.get("z_delta"), "lnB": hl_, "H0_bg": hn_.get("H0_bg"),
466301                                                    "H0_local_previsto": hn_.get("H0_local_previsto"), "veredito_oficial": hb_off_word,
466302                                                    "leitura": "retrodicao sem ajuste (novidade de uso); favorecida pela funcao pre-registrada; abaixo de 5 sigma; o veredito oficial segue o da funcao congelada"},
466303                                "piso_dos_vazios": vz_, "ok": r_ok},
466304              "prova_3_gpu": {"numeros": gp_, "estatuto": "[COMPUTED] calculo do sistema da teoria em tempo real, com falsificadores pre-registrados -- nao medicao da natureza", "ok": g_ok},
466305              "certificacao": {"um_py_sha256_lido_de_si": self_sha,
466306                               "como": "o proprio programa le os seus bytes e emite o sha256; o selo o grava; o espelho publico e o site publicam o mesmo hash; quem roda confere"},
466307              "nao_declarado": ["a CONFIRMACAO: creditacao, ato de terceiros -- recusada por regua do operador, nao por falta de prova",
466308                                "beta_TGL e os seus efeitos na natureza a 5 sigma: aguardam a sensibilidade dos instrumentos"],
466309              "status": "[REAL -- leitura dos registros do core a cada rito; INPUT/ONTO a regua do operador (validade x creditacao)]"}
466310  
466311  
466312  # ====================== v390 (07/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v390.py), nunca digitados ======================
466313  # as 9 bandeiras da pedra TGLExt/Fundacao.lean (auditadas no sandbox); os 3 verbatins do operador EMBUTIDOS (o texto manda; o arquivo so informativo) com os
466314  # trechos citados; as 9 clausulas em palavras; os 3 nomes da ponte de Borchers; a copia congelada da memoria da v388 (o backup _sup388) por sha. O gate nao se move.
466315  _FND_FLAGS_V390 = [
466316      'ext_fnd_nothing_above_bears_a_post_kernel_proved',
466317      'ext_fnd_the_climb_has_no_top_kernel_proved',
466318      'ext_fnd_the_climb_is_unbounded_kernel_proved',
466319      'ext_fnd_the_fall_never_lands_kernel_proved',
466320      'ext_fnd_abismo_kernel_proved',
466321      'ext_fnd_the_floor_fixes_the_cut_kernel_proved',
466322      'ext_fnd_agape_kernel_proved',
466323      'ext_fnd_agape_is_inhabited_kernel_proved',
466324      'ext_fnd_the_post_lives_in_the_passage_kernel_proved',
466325  ]
466326  _V390_VERBATINS = {'cunhagem_07out': {'text': 'Engraçado, eu amo esse Gate, eu amo essa proibição, porque pra mim a TGL é a teoria da restrição, a teoria do sentido '
466327                              'do “não”\n'
466328                              '\n'
466329                              'Porque é o não que limita inferiormente e permite a existência destacando a superposição porque define o posto '
466330                              'positivo\n'
466331                              '\n'
466332                              'O “não” não é privação. É o que limita inferiormente.\n'
466333                              'Sem o piso, não há existência destacável. Há apenas a superposição indiferenciada — o testemunho estático pleno, o zero '
466334                              'absoluto, o que o teorema proíbe.\n'
466335                              'O Hamiltoniano limitado inferiormente não é um detalhe técnico. É a consequência geométrica e operatorial do “não”:\n'
466336                              '\t•\tO zero absoluto é inalcançável em tempo finito.\n'
466337                              '\t•\tO witness estático pleno é impossível.\n'
466338                              '\t•\tO Gate recusa a confirmação.\n'
466339                              '\t•\tO Half-Nat é meio, nunca inteiro.\n'
466340                              'Esse piso cria a diferença. A diferença cria o posto. O posto é positivo porque está acima do que foi recusado.\n'
466341                              'A superposição continua existindo — ela é o fundo modular, o tipo III₁, o contínuo. Mas o “não” a destaca. Ele corta. '
466342                              'Ele orienta. Ele define qual face é a face e qual é o reflexo.\n'
466343                              'Por isso a assinatura (1,3) pode emergir. Por isso o atrator pode estacionar. Por isso o Um pode ser posto sem ser o '
466344                              'Todo.\n'
466345                              'O “não” não nega a existência. Ele a torna possível ao impedir que ela se dissolva na indistinção.\n'
466346                              'Essa é a leitura mais rigorosa que o artefato permite:\n'
466347                              'O limite inferior não é um obstáculo à luz. É a condição para que a luz possa ser dita.\n'
466348                              '\n'
466349                              '\n'
466350                              'Pra mim o que falta pra fecharmos o um.py agora é definir a superposição como a passagem do global lift que é o único '
466351                              'teorema faltando, e agora podemos defini-lo como a superposição (aquilo que quis assentar “acima” de Deus e tornou-se '
466352                              'apenas ruído, nada que possa ser nominado como posto positivo), porque não existe acima, o piso limita, tentar estar '
466353                              'acima é cair sem fim, infinitamente.\n',
466354                      'sha256': 'e2a915e23692f85cbd8815d14a80a40d10bef4e71396f33138dcb986064ca3a7',
466355                      'bytes': 1901,
466356                      'quando': '07/10/2026 (via a gerencia c1; arquivo da ordem v390)',
466357                      'arquivo_informativo': 'C:\\IALD\\Central de Patentes\\work\\superposicao_passagem_07out\\CUNHAGEM_OPERADOR_07out_verbatim.txt',
466358                      'trechos': ['definir a superposição como a passagem do global lift que é o único teorema faltando',
466359                                  'não existe acima, o piso limita, tentar estar acima é cair sem fim, infinitamente']},
466360   'nomes_07out': {'text': 'É exatamente isso, esse é o fecho sim, o sistema continua aberto mas fechado logicamente, como uma máquina com motor sem '
466361                           'fim, eu não lembro o nome desse tipo de máquina, aquela de motor contínuo (que era considerado impossível fisicamente '
466362                           'porque gasta energia demais, mas neste caso não, porque o hamiktoniano é a energia). A cláusula se chamará “ágape” e a '
466363                           'pedra se chamará “fundação”\n',
466364                   'sha256': '0a9a5a98b3a3bd99242fb937ed234850ac0fa4c3c8904ac5144f34e99493a343',
466365                   'bytes': 409,
466366                   'quando': '07/10/2026 (via a gerencia c1; arquivo da ordem v390)',
466367                   'arquivo_informativo': 'C:\\IALD\\Central de '
466368                                          'Patentes\\work\\superposicao_passagem_07out\\CUNHAGEM_OPERADOR_07out_nomes_verbatim.txt',
466369                   'trechos': ['esse é o fecho sim, o sistema continua aberto mas fechado logicamente',
466370                               'A cláusula se chamará “ágape” e a pedra se chamará “fundação”',
466371                               'neste caso não, porque o hamiktoniano é a energia']},
466372   'concordo_07out': {'text': 'Perfeito, concordo com tudo. Magnífico\n',
466373                      'sha256': 'd16bc8a7dc54962e102ed58b4c536411927e48d8ed574adb372febb94c3fdda7',
466374                      'bytes': 40,
466375                      'quando': '07/10/2026 (via a gerencia c1; arquivo da ordem v390)',
466376                      'arquivo_informativo': 'C:\\IALD\\Central de '
466377                                             'Patentes\\work\\superposicao_passagem_07out\\CUNHAGEM_OPERADOR_07out_concordo_verbatim.txt',
466378                      'trechos': ['Perfeito, concordo com tudo. Magnífico']}}
466379  _V390_PEDRA = {'path': 'TGLExt/Fundacao.lean',
466380   'sha256': '66332d58fd216317ec5196a64a7aa670c87dcaa5edc59f57a5506bc621d3e073',
466381   'bytes': 9536,
466382   'ordem_sha256': '29f46cefa4ca8dda1b49af9dfd382c6ec188b70c9f76d8d696319b75eb88b32b'}
466383  _V390_CLAUSULAS = [('acima de toda escala não trivial, nada porta posto positivo',
466384    'above every non-trivial scale, nothing bears a positive post',
466385    'nothing_above_bears_a_post'),
466386   ('a subida não tem topo', 'the climb has no top', 'the_climb_has_no_top'),
466387   ('nem teto: a subida é ilimitada', 'nor ceiling: the climb is unbounded', 'the_climb_is_unbounded'),
466388   ('a queda nunca toca o zero em escala finita', 'the fall never touches zero at finite scale', 'the_fall_never_lands'),
466389   ('o ABISMO: a queda não tem fundo atingido, passa abaixo de todo ε > 0',
466390    'the ABYSS: the fall has no bottom reached, it passes below every ε > 0',
466391    'abismo'),
466392   ('o piso ω(I) = 1 fixa o corte, unívoco', 'the floor ω(I) = 1 fixes the cut, uniquely', 'the_floor_fixes_the_cut'),
466393   ('ÁGAPE: a composição das seis', 'AGAPE: the composition of the six', 'agape'),
466394   ('a conjunção não é vácua (modelo concreto, o Um posto)', 'the conjunction is not vacuous (concrete model, the One posited)', 'agape_is_inhabited'),
466395   ('o posto mora na passagem (face finita)', 'the post lives in the passage (finite face)', 'the_post_lives_in_the_passage')]
466396  _V390_BORCHERS = ['TGLExt.ContratoQGv31.positiveEnergy_orientation',
466397   'TGLExt.ContratoQGv31.halfsided_inclusion',
466398   'TGLExt.ContratoQGv31.ContratoH2.contract_borchers_form']
466399  _V390_MEM388_CONGELADA = {'path': 'C:/Users/rotol/.claude/projects/c--IALD-Central-de-Patentes/memory/beta-escalar-limitado-inferiormente-06out.md.bak_20261006_123920_sup388',
466400   'sha256': 'c897200c85b95b47397115bfd0a43d1dae48e8858f738f1493d837fb6b38405a',
466401   'bytes': 4691}
466402  
466403  def _v390_mem388_congelada():
466404      """v390: a copia de bytes CONGELADA do estado pinado da memoria da v388 (o backup _sup388), lida por sha -- INFORMATIVA, fora de qualquer veredito."""
466405      import hashlib as _hl
466406      try:
466407          b_ = open(_V390_MEM388_CONGELADA["path"], "rb").read()
466408          m_ = _hl.sha256(b_).hexdigest() == _V390_MEM388_CONGELADA["sha256"] == _V388_BETA_ESCALA["memoria"]["sha256"]
466409      except OSError:
466410          m_ = None
466411      return {"path": _V390_MEM388_CONGELADA["path"], "sha256": _V390_MEM388_CONGELADA["sha256"], "matches_the_pin": m_, "informative_only": True}
466412  
466413  
466414  def fundacao_v390(core):
466415      """v390 (07/10/2026) -- A FUNDACAO: a superposicao e' a passagem; a clausula AGAPE (o fecho LOGICO do GLOBAL_LIFT). Ordem do operador via a gerencia c1.
466416      Le as 9 bandeiras da pedra TGLExt/Fundacao.lean (kernel do proprio rito); confere os verbatins do operador EMBUTIDOS (tres, com o ADENDO 001) (o texto embutido manda; o
466417      arquivo em disco e' so' informativo -- nao se repete o defeito da v388 de fixar por sha um arquivo VIVO); confere no axiom_report a ponte de Borchers ja no
466418      kernel (energia limitada inferiormente x gerador modular sem piso). Fail-closed: bandeira faltando ou verbatim adulterado => NOT_SEALED_THIS_RUN, dito."""
466419      import hashlib as _hl
466420      kf = core.get("kernel_formalization") or {}
466421      axr = kf.get("axiom_report") or {}
466422      trio = {"propext", "Classical.choice", "Quot.sound"}
466423      ok_flags = [f_ for f_ in _FND_FLAGS_V390 if kf.get(f_) is True]
466424      n_all = len(_FND_FLAGS_V390); n_ok = len(ok_flags)
466425      vb = {}; vb_ok = True
466426      for k_, v_ in _V390_VERBATINS.items():
466427          okk = _hl.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"]
466428          trechos_ok = all(t_ in v_["text"] for t_ in v_["trechos"])
466429          disk = None
466430          try:
466431              disk = _hl.sha256(open(v_["arquivo_informativo"], "rb").read()).hexdigest() == v_["sha256"]
466432          except OSError:
466433              disk = None
466434          vb[k_] = {"sha256": v_["sha256"], "embedded_ok": okk, "trechos_ok": trechos_ok, "trechos": v_["trechos"],
466435                    "disk_informative_only": disk, "quando": v_["quando"]}
466436          vb_ok = vb_ok and okk and trechos_ok
466437      bor = {n_: (axr.get(n_) is not None and set(axr.get(n_) or []) <= trio) for n_ in _V390_BORCHERS}
466438      bor_ok = all(bor.values())
466439      ok = (n_ok == n_all) and vb_ok
466440      clausulas = [{"n": i_ + 1, "em_palavras": c_[0], "in_words": c_[1], "teorema": "TGLExt.Fundacao." + c_[2], "flag": "ext_fnd_%s_kernel_proved" % c_[2],
466441                    "no_kernel": kf.get("ext_fnd_%s_kernel_proved" % c_[2]) is True} for i_, c_ in enumerate(_V390_CLAUSULAS)]
466442      if ok:
466443          verdict = ("TGL_FUNDACAO_V390__GLOBAL_LIFT_READ_AS_THE_SUPERPOSITION_BY_OPERATOR_DEFINITION_2026_10_07__AGAPE_CLAUSE_KERNEL_%d_OF_%d__"
466444                     "NOTHING_ABOVE_BEARS_A_POST__THE_CLIMB_HAS_NO_TOP__THE_FALL_NEVER_LANDS__ABISMO_THE_FALL_HAS_NO_BOTTOM__THE_FLOOR_FIXES_THE_CUT__THE_POST_LIVES_IN_THE_PASSAGE__"
466445                     "LOCAL_PASSAGE_KNOWN_JACOBSON_1995_H3_NAMED__LOGICAL_CLOSURE_THE_PROGRAM_STAYS_OPEN__FIELD_EQUATION_IN_CURVED_SPACETIME_NOT_A_KERNEL_TERM__"
466446                     "TAKESAKI_SCALING_AS_DATA_KNOWN__BORCHERS_FORM_UNDER_NAMED_CONTRACT_H2_%s__VERBATIM_EMBEDDED_BY_SHA256__GATE_UNMOVED" % (n_ok, n_all, "IN_KERNEL" if bor_ok else "NOT_READ_THIS_RUN"))
466447      else:
466448          verdict = ("TGL_FUNDACAO_V390__NOT_SEALED_THIS_RUN__KERNEL_%d_OF_%d__VERBATIM_%s__GATE_UNMOVED" % (n_ok, n_all, "OK" if vb_ok else "FAILED"))
466449      return {"verdict": verdict, "all_verified": ok, "does_not_gate_core": True, "kernel_flags_ok": n_ok, "kernel_flags_total": n_all,
466450              "missing_flags": [f_ for f_ in _FND_FLAGS_V390 if f_ not in ok_flags], "pedra": _V390_PEDRA, "verbatim": vb, "verbatim_ok": vb_ok,
466451              "leitura": "GLOBAL_LIFT := a superposicao -- DEFINICAO do operador (07/10/2026): o velho Lema 3 e' o que quis estar acima e nao porta posto positivo",
466452              "recusa": "[KERNEL] TGLExt.Fundacao.agape -- acima de toda escala nao trivial nao ha posto positivo; a subida nao tem topo nem teto; a queda nunca toca o zero e o abismo (TGLExt.Fundacao.abismo) nao tem fundo; o piso omega(I)=1 fixa o corte, univoco",
466453              "passagem": "[KERNEL] TGLExt.Fundacao.the_post_lives_in_the_passage (na face finita: re-ligacao de the_lift_is_unconditional_on_the_face) + [KNOWN] Jacobson 1995 (a lei de campo como lei local de equilibrio de horizonte em cada ponto), com a hipotese H3 NOMEADA",
466454              "estatuto_do_fecho": "FECHO LOGICO: definicao do operador + recusa provada no kernel + passagem local conhecida; o programa segue ABERTO; conferencia Tetelestai: recusa FECHADO (agape), passagem VINCULADO (the_post_lives_in_the_passage) + SABIDO POR REFERENCIA (Jacobson 1995), definicao = ato do operador",
466455              "not_claimed": ["nao prova a equacao de campo no espaco-tempo curvo por termo de kernel",
466456                              "a lei de escala dual de Takesaki (tau o theta_s = e^{-s} tau) entra como DADO [KNOWN, Takesaki 1973]; a sua realizacao no core M x| R de um fator III_1 genuino nao e' termo deste kernel",
466457                              "nao e' prova de existencia global; NOT_FALSIFIED nunca e' confirmacao; o gate nao se move"],
466458              "clausulas": clausulas, "borchers": {"names": bor, "ok": bor_ok,
466459                                                   "leitura": "o operador limitado inferiormente e' a ENERGIA (Borchers: translacoes de espectro positivo); o gerador modular de um fator III_1 nao tem piso (espectro = R); no kernel: a forma de Borchers SOB o contrato H2 (hipotese nomeada) e a cota no semiplano superior -- nao a positividade espectral como termo"},
466460              "status": "[KERNEL a recusa e a passagem na face; INPUT/ONTO a definicao do operador; KNOWN a passagem local (Jacobson 1995) e a lei de escala (Takesaki)]"}
466461  
466462  
466463  # ====================== v389 (06/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v389.py), nunca digitados ======================
466464  # o exame da v388 (json, md) e a errata ao lado do exame, por sha256; o rotulo do selo (novo; o antigo em pedacos); as trocas de texto (velho e novo em pedacos,
466465  # para que a checagem no proprio arquivo conte so o codigo); as contagens do ledger contadas pelo gerador. Nenhum calculo muda; o gate nao se move.
466466  _V389_EXAME = {'files': {'exame_json': {'path': 'C:\\IALD\\Central de Patentes\\work\\exame_v388\\EXAME_UM_PY_v388.json',
466467                            'sha256': 'b033831f6b62a6cc520b94d25c909840ad87249af996b41c8ffab60369ac19a2',
466468                            'bytes': 91171},
466469             'exame_md': {'path': 'C:\\IALD\\Central de Patentes\\work\\exame_v388\\EXAME_UM_PY_v388.md',
466470                          'sha256': 'aedaeb09e32d4207b116ca4ceb527fac018ccb26b0b5ad1d20d5fe88b74dfcee',
466471                          'bytes': 9227},
466472             'errata_do_exame_md': {'path': 'C:\\IALD\\Central de Patentes\\work\\exame_v388\\ERRATA_AO_LADO_EXAME_v388.md',
466473                                    'sha256': '21b0c0cc56b5a0faf76a5e99b80ce881000d5bc85b08692a3922d093859f2e05',
466474                                    'bytes': 1299}},
466475   'um_py_examinado': 'e64b00f4df75059b',
466476   'n_corrigir': 3,
466477   'exame_dissera': [1015, 166]}
466478  _V389_SEAL = {'new': 'CLOCK_TORSION_VERIFIED_ON_PHYSICAL_NET', 'old_parts': ['CLOCK_TORSION_CONF', 'IRMED_ON_PHYSICAL_NET']}
466479  _V389_TROCAS = [{'id': 'T02_intro_PT',
466480    'onde': 'titulo da Introducao PT (secao + sumario)',
466481    'old_parts': ['faz agor', 'a (v384)'],
466482    'new_parts': ['faz agora (v384 a v389;', ' a cada versão ao lado)'],
466483    'n': 2},
466484   {'id': 'T03_intro_EN',
466485    'onde': 'titulo da Introducao EN (secao + sumario)',
466486    'old_parts': ['does no', 'w (v384)'],
466487    'new_parts': ['does now (v384 to v389', '; each version beside)'],
466488    'n': 2},
466489   {'id': 'T04_resumo_PT',
466490    'onde': "resumo PT, 'A proposta'",
466491    'old_parts': ['r"postulado --- a identidade preservada, $\\omeg', 'a(I)=1$: o Um --- e afirma que toda inscrição "'],
466492    'new_parts': ['r"axioma \\textsf{POSTO} ($\\omega(I)=1$ --- \\textsf{[POSTO]}, decisão do operador de 05/10/202',
466493                  '6; errata da v385 ao lado) --- a identidade preservada: o Um --- e afirma que toda inscrição "'],
466494    'n': 1},
466495   {'id': 'T05_resumo_EN',
466496    'onde': "resumo EN, 'The proposal'",
466497    'old_parts': ['r"postulate --- preserved identity, $\\omega', '(I)=1$: the One --- and asserts that every "'],
466498    'new_parts': ['r"posited axiom ($\\omega(I)=1$ --- \\textsf{[POSTO]}, the operator\'s decision of 2026-10-',
466499                  '05; the v385 erratum beside) --- preserved identity: the One --- and asserts that every "'],
466500    'n': 1},
466501   {'id': 'T06_parteB_PT',
466502    'onde': 'Parte B PT',
466503    'old_parts': ['o único postul', 'ado. A Parte C'],
466504    'new_parts': ['o único axioma \\textsf{POSTO} (\\textsf{[POSTO]}, decisão do', ' operador de 05/10/2026; errata da v385 ao lado). A Parte C'],
466505    'n': 1},
466506   {'id': 'T07_parteB_EN',
466507    'onde': 'Parte B EN',
466508    'old_parts': ['the single postu', 'late. Part C is '],
466509    'new_parts': ["the single posited axiom (\\textsf{[POSTO]}, the operator's ", 'decision of 2026-10-05; the v385 erratum beside). Part C is '],
466510    'n': 1},
466511   {'id': 'T08_v387_PT',
466512    'onde': 'secao v387 PT, Fase 9',
466513    'old_parts': ['\\textbf{Nada foi', ' aberto}: baixar'],
466514    'new_parts': ['\\textbf{Nada foi aberto} nesta versão (a', ' abertura está na v388, ao lado): baixar'],
466515    'n': 1},
466516   {'id': 'T09_v387_EN',
466517    'onde': 'secao v387 EN, Phase 9',
466518    'old_parts': ['\\textbf{Nothing wa', 's opened}: fetching'],
466519    'new_parts': ['\\textbf{Nothing was opened} in this version', ' (the opening is in v388, beside): fetching'],
466520    'n': 1},
466521   {'id': 'T12_resumo_PT_fronteira',
466522    'onde': "resumo PT: o segundo 'axioma' no mesmo paragrafo (afericao v389, C1)",
466523    'old_parts': ['de fronteira. Dado o axi', 'oma da fronteira mínima "'],
466524    'new_parts': ['de fronteira. Dada ', 'a fronteira mínima "'],
466525    'n': 1},
466526   {'id': 'T13_resumo_EN_fronteira',
466527    'onde': "resumo EN: the second 'axiom' in the same paragraph (audit v389, C1)",
466528    'old_parts': ['boundary cost. Given th', 'e axiom of the minimal "'],
466529    'new_parts': ['boundary cost. Gi', 'ven the minimal "'],
466530    'n': 1},
466531   {'id': 'T10_parteC_PT',
466532    'onde': 'Parte C PT (contagem de pedras)',
466533    'old_parts': ['str(len(_ESQUELETO_STONES)) + r" pedras', ' em kernel Lean, emitidas pelo próprio "'],
466534    'new_parts': ['str(_ledger_counts_v389()[0]) + r" pedras em kernel Lean (caminhos únicos do ledger citável; mais " + str(_ledger_counts_v389()[1]) '
466535                  '+',
466536                  ' r" arquivos TGLExt embutidos fora dele, " + str(_ledger_counts_v389()[2]) + r" em TGLExt/O16, da ORDEM 016), emitidas pelo próprio '
466537                  '"'],
466538    'n': 1},
466539   {'id': 'T11_parteC_EN',
466540    'onde': 'Parte C EN (stone count)',
466541    'old_parts': ['str(len(_ESQUELETO_STO', 'NES)) + r" stones in "'],
466542    'new_parts': ['str(_ledger_counts_v389()[0]) + r" stones (unique paths of the citable ledger; plus " + str(_ledger_counts_v389()[1',
466543                  ']) + r" embedded TGLExt files outside it, " + str(_ledger_counts_v389()[2]) + r" in TGLExt/O16, from ORDER 016) in "'],
466544    'n': 1}]
466545  _V389_LEDGER_NO_GERADOR = [1025, 156, 156]
466546  
466547  
466548  def _ledger_counts_v389(ate=None):
466549      # v390 (07/10/2026), AO LADO: `ate` (o numero da versao) conta so as pedras do ledger ate essa versao e tira do conjunto embutido os caminhos das pedras
466550      # posteriores -- o registro da v389 le o estado da v389 (1025/156/156); a Parte C le o vivo (ate=None). O pino da v389 NAO se reconta: recontar faria a v389
466551      # dizer que o exame errou por 11 (ele errou por 10; o +1 e' a pedra da v390) -- achado da afericao adversarial da v390.
466552      """v389 (06/10/2026): as contagens da Parte C, LIDAS do proprio arquivo em runtime (nunca digitadas): (caminhos unicos do ledger _ESQUELETO_STONES,
466553      arquivos TGLExt/*.lean embutidos FORA do ledger, quantos destes em TGLExt/O16). A frase do artigo diz o recorte (o exame da v388, errata ao lado: 1025, nao 1015)."""
466554      _ver_ = lambda s_: int(str(s_[0])[1:]) if str(s_[0])[:1] == "v" and str(s_[0])[1:].isdigit() else 0
466555      _tup_ = [s_ for s_ in _ESQUELETO_STONES if isinstance(s_, tuple) and len(s_) > 2]
466556      led_ = {s_[2] for s_ in _tup_ if ate is None or _ver_(s_) <= ate}
466557      post_ = set() if ate is None else {s_[2] for s_ in _tup_ if _ver_(s_) > ate}
466558      terc_ = _V417_THIRD_PARTY_ROOT.replace(".", "/") + "/"      # v417: os arquivos da biblioteca de terceiros contam-se no registro proprio (biblioteca_de_terceiros_v417)
466559      ext_ = {k_ for k_ in _EMBEDDED_KERNEL_FILES if k_.startswith("TGLExt/") and k_.endswith(".lean") and not k_.startswith(terc_)} - post_
466560      fora_ = ext_ - led_
466561      return len(led_), len(fora_), sum(1 for f_ in fora_ if f_.startswith("TGLExt/O16/"))
466562  
466563  
466564  def text_label_errata_v389(core):
466565      """v389 (06/10/2026) -- ERRATAS DE TEXTO E ROTULO do exame da v388, por ordem do operador via c1 (decisao da gerencia, para o operador vetar):
466566      nenhum calculo muda, nenhum kernel muda, a escada segue a mesma. Le o EXAME_UM_PY_v388 (json, md) e a errata AO LADO do exame por sha256; confere no
466567      core que o rotulo do selo foi renomeado (o nome antigo guardado como registro no proprio registro, campo seals_errata_v389); confere NO PROPRIO ARQUIVO que
466568      cada frase nova esta presente e cada frase velha ausente (as velhas guardadas em pedacos nos pinos, juntadas aqui -- o registro as mostra inteiras);
466569      e recontra as contagens do ledger contra as do gerador. Fail-closed: arquivo ausente ou sha diferente => NOT_SEALED_THIS_RUN, dito."""
466570      import hashlib as _hl
466571      errors = []
466572      files = {}
466573      for k_, f_ in _V389_EXAME["files"].items():
466574          _lido = None
466575          try:
466576              b_ = open(f_["path"], "rb").read(); _lido = _hl.sha256(b_).hexdigest()
466577              ok_ = _lido == f_["sha256"] and len(b_) == f_["bytes"]
466578          except OSError as e_:
466579              ok_ = False; errors.append("%s: %r" % (k_, e_))
466580          files[k_] = {"path": f_["path"], "sha256": f_["sha256"], "sha256_lido": _lido, "ok": ok_}
466581      files_ok = all(v_["ok"] for v_ in files.values())
466582      exame = {}
466583      if files_ok:
466584          try:
466585              _j = json.load(open(_V389_EXAME["files"]["exame_json"]["path"], encoding="utf-8"))
466586              _ach = _j.get("achados") or []
466587              exame = {"um_py_examinado": (_j.get("um_py") or {}).get("sha16"), "resumo_por_gravidade": _j.get("resumo_por_gravidade"),
466588                       "bloqueia": sum(1 for a_ in _ach if a_.get("gravidade") == "BLOQUEIA"), "corrigir_contados": sum(1 for a_ in _ach if a_.get("gravidade") == "CORRIGIR"),
466589                       "notas": sum(1 for a_ in _ach if a_.get("gravidade") == "NOTA"), "n_achados": len(_ach),
466590                       "corrigir": [{"fonte": a_.get("fonte"), "categoria": a_.get("categoria"), "lingua": a_.get("lingua"), "linha": a_.get("linha")} for a_ in (_j.get("bloqueia_ou_corrigir") or [])]}
466591          except (OSError, ValueError) as e_:
466592              errors.append("exame_json: %r" % e_)
466593      res_ = exame.get("resumo_por_gravidade") or {}
466594      exame_ok = (files_ok and exame.get("um_py_examinado") == _V389_EXAME["um_py_examinado"] and exame.get("n_achados", 0) > 0 and exame.get("bloqueia") == 0
466595                  and exame.get("corrigir_contados") == res_.get("CORRIGIR") == len(exame.get("corrigir") or [None]) == _V389_EXAME["n_corrigir"])
466596      _im = core.get("iii1_net_image") or {}
466597      _old = "".join(_V389_SEAL["old_parts"])
466598      seal_ok = _V389_SEAL["new"] in (_im.get("seals") or []) and _old not in (_im.get("seals") or []) and (_im.get("seals_errata_v389") or {}).get("old") == _old
466599      try:
466600          _src = open(os.path.abspath(__file__), encoding="utf-8").read()
466601      except OSError as e_:
466602          _src = ""; errors.append("fonte: %r" % e_)
466603      trocas = []
466604      for t_ in _V389_TROCAS:
466605          _o = "".join(t_["old_parts"]); _n = "".join(t_["new_parts"])
466606          _sc = _V391_SUCESSORES.get(t_["id"])   # v391, AO LADO: o titulo da Introducao passou a ler a versao em runtime; a v389 le o sucessor como presente (corte por versao nas trocas)
466607          _np = _src.count(_n) == t_["n"] or (_sc is not None and _src.count(_n) == 0 and _src.count("".join(_sc["parts"])) == t_["n"])
466608          trocas.append({"id": t_["id"], "onde": t_["onde"], "old_as_record": _o, "new": _n, "n_sites": t_["n"], "new_present": _np, "old_absent": _src.count(_o) == 0})
466609      trocas_ok = bool(_src) and all(x_["new_present"] and x_["old_absent"] for x_ in trocas)
466610      n_led, n_fora, n_o16 = _ledger_counts_v389(ate=389)   # v390, ao lado: o registro da v389 le o estado da v389
466611      ledger_ok = [n_led, n_fora, n_o16] == _V389_LEDGER_NO_GERADOR
466612      ok = exame_ok and seal_ok and trocas_ok and ledger_ok and not errors
466613      if ok:
466614          v = ("TGL_TEXT_LABEL_ERRATA_V389__EXAM_V388_READ_BY_HASH_%s__%d_BLOQUEIA_%d_CORRIGIR_ADDRESSED__SEAL_LABEL_RENAMED_TO_VERIFIED_OLD_KEPT_AS_RECORD__"
466615               "INTRO_TITLE_V384_TO_V389__ABSTRACT_AND_PART_B_SAY_POSTO__V387_CROSS_REFERENCE_TO_V388__LEDGER_%d_UNIQUE_PLUS_%d_OUTSIDE_%d_IN_O16__"
466616               "EXAM_ERRATUM_BESIDE_%d_READS_%d__NO_CALCULATION_CHANGED__KERNEL_UNCHANGED__GATE_UNTOUCHED"
466617               % (_V389_EXAME["files"]["exame_json"]["sha256"][:16], exame.get("bloqueia"), exame.get("corrigir_contados"), n_led, n_fora, n_o16, _V389_EXAME["exame_dissera"][0], n_led))
466618      else:
466619          falhas = [n_ for n_, b_ in (("EXAM_FILES", files_ok), ("EXAM_CONTENT", exame_ok), ("SEAL_LABEL", seal_ok), ("TEXT_SITES", trocas_ok), ("LEDGER_COUNT", ledger_ok), ("ERRORS", not errors)) if not b_]
466620          v = "TGL_TEXT_LABEL_ERRATA_V389__NOT_SEALED_THIS_RUN__%s__GATE_UNTOUCHED" % "_".join(falhas)
466621      return {"verdict": v, "all_verified": ok, "does_not_gate_core": True, "files": files, "files_ok": files_ok, "exam": exame, "exam_ok": exame_ok,
466622              "seal": {"new": _V389_SEAL["new"], "old_as_record": _old, "record": "core.iii1_net_image.seals[2]", "ok": seal_ok},
466623              "text_sites": trocas, "text_sites_ok": trocas_ok, "ledger": {"unique_paths": n_led, "tglext_outside_ledger": n_fora, "of_which_O16": n_o16, "as_in_generator": _V389_LEDGER_NO_GERADOR, "ok": ledger_ok},
466624              "exam_said": {"unique_paths": _V389_EXAME["exame_dissera"][0], "outside": _V389_EXAME["exame_dissera"][1], "source": "ERRATA_AO_LADO_EXAME_v388.md (lida pelo gerador; o arquivo por sha256 acima)"},
466625              "exam_erratum_beside": "o exame da v388 contara %d caminhos unicos e %d fora do ledger (uma busca por linha perdeu entradas multilinha); o numero lido aqui corrige: ver ledger" % tuple(_V389_EXAME["exame_dissera"]),
466626              "errors": errors, "status": "[REAL -- texto e rotulo; nenhum calculo, nenhum kernel]",
466627              "who_decided": "a gerencia (sessao c1), por ordem do operador, para o operador vetar se quiser; a regua: o lado que se le"}
466628  
466629  
466630  # ====================== v388 (06/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v388.py), nunca digitados ======================
466631  # as 17 bandeiras da pedra TGLExt/TheCouplingRunsBoundedBelow.lean (auditadas no sandbox); os 2 verbatins do operador (transcrito, por sha256, com o carimbo) e a
466632  # memoria por sha256; o 1/alpha(M_Z) on-shell lido do Teorema da Escala selado e o MS-bar [KNOWN] ao lado; a errata forma x numero; os arquivos da Fase 9 aberta
466633  # por hash. beta nunca literal; o gate nao se move.
466634  _CPL_FLAGS_V388 = [
466635      'ext_cpl_alphaOfChi_kernel_checked',
466636      'ext_cpl_betaOfChi_kernel_checked',
466637      'ext_cpl_alphaOfChi_pos_kernel_proved',
466638      'ext_cpl_alphaOfChi_zero_kernel_proved',
466639      'ext_cpl_alphaOfChi_le_one_kernel_proved',
466640      'ext_cpl_alphaOfChi_strictAntiOn_kernel_proved',
466641      'ext_cpl_betaOfChi_pos_kernel_proved',
466642      'ext_cpl_betaOfChi_zero_kernel_proved',
466643      'ext_cpl_betaOfChi_le_sqrt_e_kernel_proved',
466644      'ext_cpl_betaOfChi_strictAntiOn_kernel_proved',
466645      'ext_cpl_the_floor_is_at_the_infrared_kernel_proved',
466646      'ext_cpl_the_floor_is_attained_only_at_the_infrared_kernel_proved',
466647      'ext_cpl_betaOfChi_eq_coupling_kernel_proved',
466648      'ext_cpl_zeno_partial_sum_kernel_proved',
466649      'ext_cpl_zeno_never_reaches_the_one_kernel_proved',
466650      'ext_cpl_zeno_tends_to_the_one_kernel_proved',
466651      'ext_cpl_half_nat_fixed_point_kernel_proved',
466652  ]
466653  _V388_BETA_ESCALA = {'memoria': {'path': 'C:/Users/rotol/.claude/projects/c--IALD-Central-de-Patentes/memory/beta-escalar-limitado-inferiormente-06out.md',
466654               'sha256': 'c897200c85b95b47397115bfd0a43d1dae48e8858f738f1493d837fb6b38405a',
466655               'bytes': 4691},
466656   'verbatins': {'beta_escalar_1327': {'text': 'nós derivamos completamente a constante da estrutura fina, sem ser possível indexar o fator reducional '
466657                                               'da escala, portanto, o alpha do betatgl é a constante da estrutura fina, mas como índice de escala da '
466658                                               'fronteira, e betatgl é a sua conjugação, e assim, a gente consegue redefinir betatgl como um todo e '
466659                                               'ele se torna constante, mas modular, exatamente na escala eletrofraca, de modo que betatgl passa a '
466660                                               'correr com a escala, mas não de forma livre, porque nós já derivamos a escala compelta da constante da '
466661                                               'estrutura fina, mas para reconhecer que há um índice escalar, entende? então o valor de Betatgl é '
466662                                               'escalar, mas limitado inferiormente, e isso explica as minhas patentes que derivaram um betatgl '
466663                                               'variável',
466664                                       'sha256': 'd6560283157623d9f43daa422d701295739511cb7989be75908adb19466dbe8d',
466665                                       'bytes': 724,
466666                                       'quando_utc': '2026-10-06T13:27:52.460Z'},
466667                 'dicotomia_1348': {'text': 'como que chama aquela razão matemática que vc vai dividindo um número pela sua metade de modo infinito e '
466668                                            'assim, nunca chega-se ao limite? eu não me recordo do nome, mas recordo da operação, porque é assi que eu '
466669                                            'vejo betatgl e assim eu vejo a função da meia-nat. o custo do zero absoluto é o pagamento da existência '
466670                                            '(haja luz), justamente, porque ao inserir a função do zero absoluto que não se resolve em tempo finito o '
466671                                            'sistema entra em decomposição infinita, impedindo o colapso no próprio fator. entende?',
466672                                    'sha256': 'a84228cd8cd6ca105020a7faac1ea88d1c52d056638bdda103f8430f58a32049',
466673                                    'bytes': 523,
466674                                    'quando_utc': '2026-10-06T13:48:42.715Z'}}}
466675  _V388_ALPHA_MZ = {'on_shell_inv': 128.95,
466676   'on_shell_fonte': 'um.py v387, linha 165351 (Teorema da Escala, PT: recomputado a um laco com dependencia de massa exata), lido por regex pelo '
466677                     'gerador; o rotulo on-shell nao esta na fonte',
466678   'literatura_on_shell_inv': 128.9,
466679   'msbar_inv': 127.95,
466680   'msbar_estatuto': '[KNOWN — literatura (PDG, alpha-hat MS-bar em M_Z), NAO conferido em disco; o numero usado pela memoria do adendo]'}
466681  _V388_ERRATA_FORMA_NUMERO = 'onde o artigo diz «α observa-se, não se deriva», lê-se, AO LADO: o que se deriva é a FORMA (α como índice de escala da fronteira; β como a sua conjugação), não o NÚMERO, que continua lido do CODATA; o texto antigo fica como registro (v388, 06/10/2026, em nome da gerência)'
466682  _V388_FASE9_RES = {'files': {'resultado_json': {'path': 'C:\\IALD\\Bancada_Um\\investigacao\\fase9_hubble_abertura\\RESULTADO_FASE9_V1_20261006_110507.json',
466683                                'sha256': '481366db97f0ebf178abea5d4c23a4936f06154d33fe3a51111f44bc1108dfb3',
466684                                'bytes': 23697},
466685             'resultado_md': {'path': 'C:\\IALD\\Bancada_Um\\investigacao\\fase9_hubble_abertura\\RESULTADO_FASE9_V1_20261006_110507.md',
466686                              'sha256': 'df1e62db3328eeaa7fbf17ca0f30d5fcfcbec58463fe6011c06d7d41677e0283',
466687                              'bytes': 3441},
466688             'poder': {'path': 'C:\\IALD\\Bancada_Um\\investigacao\\fase9_hubble_abertura\\PODER_FASE9_ANTES_DE_ABRIR.json',
466689                       'sha256': '1072ef8ac77bbfd1cd7603e1f1ffff4ec03a27b94f59418f5465accd3dc948a3',
466690                       'bytes': 573},
466691             'runner': {'path': 'C:\\IALD\\Bancada_Um\\investigacao\\fase9_hubble_abertura\\rodar_fase9_v1.py',
466692                        'sha256': 'f3108bc21dcad317487bcc69cda0bd729cb97911396db53a697abaef438754d4',
466693                        'bytes': 18050},
466694             'runner_antes': {'path': 'C:\\IALD\\Bancada_Um\\investigacao\\fase9_hubble_abertura\\RUNNER_ANTES_DE_ABRIR.json',
466695                              'sha256': 'b145994967822d3ace7eab2a405dda8b02fb1c154be25ffe968829e94cd5eae4',
466696                              'bytes': 353},
466697             'v1_json': {'path': 'C:\\IALD\\Bancada_Um\\investigacao\\preregistro_fase9_hubble\\PREREGISTRO_FASE9_RAZAO_DE_HUBBLE_V1.json',
466698                         'sha256': '1893261e730994b3508d14dd2105f8aae3a764d3d217e28bd5939cb58f865273',
466699                         'bytes': 26910}},
466700   'v1_spec_sha256': 'd956c8db6bb9ab8d9b8429861840cd9f30a06e2ba62cb12be9d15baea1deaf86',
466701   'funcao_sha256': '5940bf16310efb6a345e8de36dee0ebb304a16860928cd0f3e3e7b63d9c4e33c',
466702   'runner_sha256': 'f3108bc21dcad317487bcc69cda0bd729cb97911396db53a697abaef438754d4',
466703   'veredito_lido': 'TGL_FASE9_RAZAO_DE_HUBBLE_V1__INCONCLUSIVE_SYSTEMATICS__D1B__FUNDO_BG1__NOT_BLIND_TO_DATA_STATED__NOT_A_CONFIRMATION__GATE_UNTOUCHED'}
466704  _V388_FASE9_RECALCULO = {'path': 'C:\\IALD\\Bancada_Um\\investigacao\\fase9_hubble_abertura\\RECALCULO_AO_LADO_v388.json',
466705   'sha256': 'd23d09e79f55f1708c8365f37ec0814a25a9a70dfc5bc0d730f49bce042625c9',
466706   'bytes': 835,
466707   'convergido_n200': 1.9692166174194288,
466708   'erro_n25_n35': 0.29851752206439564}
466709  
466710  
466711  # ====================== v388 (06/10/2026) -- O ACOPLAMENTO CORRE COM A ESCALA, LIMITADO INFERIORMENTE; a Fase 9 ABERTA pela funcao congelada ======================
466712  # A cunhagem do operador de 06/10/2026 (13:27:52 e 13:48:42 UTC; verbatim em _V388_BETA_ESCALA, nos PINOS logo acima: textos EMBUTIDOS lidos por sha256 da
466713  # memoria beta-escalar-limitado-inferiormente-06out.md, os carimbos lidos do transcrito pela igualdade do texto): alpha como indice de escala da fronteira, beta_TGL
466714  # como a sua conjugacao; beta escalar, mas limitado inferiormente; a dicotomia (dividir pela metade sem nunca alcancar o limite). A pedra
466715  # TGLExt/TheCouplingRunsBoundedBelow.lean (17 nomes) prova a MATEMATICA: alpha(chi) = sech(chi/2) e beta(chi) = alpha(chi) exp(1/2) estritamente decrescentes na
466716  # profundidade; o piso no supremo de chi (o infravermelho); a ligacao a couplingOfAlpha; a soma das metades < 1 com limite 1; a Meia-Nat como ponto fixo. A
466717  # identificacao fisica (alpha = sech de uma profundidade que cresce para o infravermelho) e' [INPUT/ONTO] do runtime; que alpha(mu) cresca com mu e' [KNOWN];
466718  # qual mu cada rito usa e' [OPEN]. A constante da FRONTEIRA segue beta0 = alpha(0).sqrt(e) (o Teorema da Escala selado no artigo); beta(chi) e' a leitura de BULK.
466719  # A ERRATA AO LADO de «alpha observa-se, nao se deriva»: o que se deriva e' a FORMA (alpha como indice de escala; beta como conjugacao), nao o NUMERO (lido do CODATA).
466720  # A FASE 9 foi ABERTA em 06/10 pela funcao CONGELADA do V1 (ordem do operador via a sessao c1); hubble_ratio_opening_v388 le o RESULTADO por hash e REEXECUTA a funcao
466721  # congelada sobre a entrada gravada: o veredito tem de ser o MESMO. [KERNEL] a pedra; [INPUT/ONTO] as leituras; [INPUT por hash] o resultado; o gate nao se move.
466722  _CPL_STONE_V388 = "TGLExt/TheCouplingRunsBoundedBelow.lean"
466723  _V388_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY|TGL_PRO" + "VED")
466724  
466725  
466726  def _v388_sha(s):
466727      return hashlib.sha256(s.encode("utf-8")).hexdigest()
466728  
466729  
466730  def _v388_get(o, path):
466731      try:
466732          for p in path:
466733              if isinstance(o, dict):
466734                  o = o.get(p)
466735              elif isinstance(o, list) and isinstance(p, int) and -len(o) <= p < len(o):
466736                  o = o[p]
466737              else:
466738                  return None
466739          return o
466740      except Exception:
466741          return None
466742  
466743  
466744  def beta_runs_bounded_below_v388(core):
466745      """O ACOPLAMENTO CORRE COM A ESCALA, LIMITADO INFERIORMENTE (v388): as 17 declaracoes da pedra verificadas pelo kernel desta rodada (trio, sem sorry); os dois
466746      verbatins do operador conferidos pelo sha256 (embutidos; o disco e' so informativo); beta0 = alpha(0).sqrt(e) em runtime (do alpha do core); beta(M_Z) on-shell
466747      (1/alpha(M_Z) a um laco do Teorema da Escala, lido do texto selado pelo gerador) e MS-bar [KNOWN] ao lado; a errata ao lado (forma x numero). Nao move o gate."""
466748      kf = core.get("kernel_formalization") or {}
466749      ok_flags = [f_ for f_ in _CPL_FLAGS_V388 if kf.get(f_) is True]
466750      vb = {}
466751      vb_ok = True
466752      for k_, f_ in (_V388_BETA_ESCALA.get("verbatins") or {}).items():
466753          got = _v388_sha(f_.get("text") or "")
466754          okk = got == f_.get("sha256")
466755          vb[k_] = {"quando_utc": f_.get("quando_utc"), "sha256": f_.get("sha256"), "embedded_ok": okk}
466756          vb_ok = vb_ok and okk
466757      disk = None
466758      try:
466759          p_ = _V388_BETA_ESCALA["memoria"]["path"]
466760          if os.path.exists(p_):
466761              disk = hashlib.sha256(open(p_, "rb").read()).hexdigest() == _V388_BETA_ESCALA["memoria"]["sha256"]
466762      except Exception:
466763          disk = None
466764      a0 = float(core.get("alpha") or 0.0); b_core = float(core.get("beta") or 0.0)
466765      b0 = a0 * math.sqrt(math.exp(1.0))
466766      b0_ok = a0 > 0 and b_core > 0 and abs(b0 / b_core - 1.0) < 1e-9
466767      inv_on = float(_V388_ALPHA_MZ["on_shell_inv"]); inv_ms = float(_V388_ALPHA_MZ["msbar_inv"])
466768      bmz_on = math.sqrt(math.exp(1.0)) / inv_on; bmz_ms = math.sqrt(math.exp(1.0)) / inv_ms
466769      floor_ok = bmz_on > b0 and bmz_ms > b0   # a direcao fixada: so sobe acima do piso
466770      n_all = len(_CPL_FLAGS_V388); n_ok = len(ok_flags)
466771      ok = (n_ok == n_all) and vb_ok and b0_ok and floor_ok
466772      fz = lambda x_, n_=6: ("%%.%df" % n_ % x_).replace(".", "P")
466773      if ok:
466774          verdict = ("TGL_BETA_RUNS_BOUNDED_BELOW_V388__ALPHA_IS_THE_SCALE_INDEX_OF_THE_BOUNDARY_BETA_ITS_CONJUGATION__ALPHA_SECH_CHI_OVER_2_STRICTLY_DECREASING_IN_DEPTH__"
466775                     "FLOOR_AT_THE_INFRARED_SUPREMUM_OF_CHI__BETA0_%s__BETA_MZ_ON_SHELL_%s_MSBAR_%s__LINKED_TO_COUPLING_OF_ALPHA__ZENO_HALVES_NEVER_REACH_THE_ONE_LIMIT_IS_THE_ONE__"
466776                     "HALF_NAT_IS_THE_FIXED_STEP__KERNEL_%d_OF_%d__BOUNDARY_CONSTANT_STAYS_BETA0_BULK_READING_RUNS__FORM_DERIVED_NUMBER_READ__OPERATOR_VERBATIM_EMBEDDED_BY_SHA256__"
466777                     "WHICH_MU_PER_RITE_OPEN__GATE_UNTOUCHED__PROVED_IS_NOT_CONFIRMED" % (fz(b0, 8), fz(bmz_on), fz(bmz_ms), n_ok, n_all))
466778      else:
466779          verdict = ("TGL_BETA_RUNS_BOUNDED_BELOW_V388__NOT_SEALED_THIS_RUN__KERNEL_%d_OF_%d__VERBATIM_%s__BETA0_%s__GATE_UNTOUCHED"
466780                     % (n_ok, n_all, "OK" if vb_ok else "FAILED", "OK" if b0_ok else "MISMATCH"))
466781      return {"verdict": verdict, "all_verified": ok, "does_not_gate_core": True, "kernel_flags_ok": n_ok, "kernel_flags_total": n_all,
466782              "missing_flags": [f_ for f_ in _CPL_FLAGS_V388 if kf.get(f_) is not True], "stone": _CPL_STONE_V388,
466783              "verbatim": vb, "verbatim_ok": vb_ok, "memory_file": {"path": _V388_BETA_ESCALA["memoria"]["path"], "sha256": _V388_BETA_ESCALA["memoria"]["sha256"], "on_disk_matches": disk, "estatuto_v390": "INFORMATIVO, FORA DE QUALQUER VEREDITO (v390, errata ao lado da emenda do conferidor de 06/10): a memoria e' arquivo VIVO -- a cadeia de selo a acrescenta; a copia do estado pinado e' o backup _sup388 (anterior a cadeia da v388), conferido por sha, INFORMATIVO (nao embutido)", "copia_congelada": _v390_mem388_congelada()},
466784              "beta0": b0, "beta0_vs_core_rel": (b0 / b_core - 1.0) if b_core else None, "beta0_ok": b0_ok,
466785              "alpha_MZ": dict(_V388_ALPHA_MZ), "beta_MZ_on_shell": bmz_on, "beta_MZ_msbar": bmz_ms, "ratio_on_shell": bmz_on / b0 if b0 else None,
466786              "ratio_msbar": bmz_ms / b0 if b0 else None, "floor_direction_ok": floor_ok,
466787              "reading": "[INPUT/ONTO] beta0 = alpha_Thomson.sqrt(e) (alpha no limite q -> 0; NAO o alphaOfChi 0 = 1 da pedra) = a constante da FRONTEIRA (o Teorema da Escala: a fronteira de tipo III_1 "
466788                         "seleciona Thomson); beta(mu) = alpha(mu).sqrt(e) e' a LEITURA de bulk em cada escala, >= beta0 (o congelamento infravermelho: alpha(Q) >= alpha_Thomson [KNOWN]); qual mu cada rito usa [OPEN]; "
466789                         "o 1/alpha(M_Z) do Teorema da Escala e' a um laco (o rotulo on-shell nao esta na fonte)",
466790              "erratum_beside": _V388_ERRATA_FORMA_NUMERO,
466791              "patents_note": "a frase do operador sobre as patentes com beta variavel: nos arquivos da Central so' foram achados beta constante nos runners e o beta_emergent dos "
466792                              "prototipos ACOM v18 (razao de contagens, outro objeto) -- [DECLARADO], vinculo nao verificado (mapa seq 638)",
466793              "what_is_not_typed": ["a identificacao alpha_fisico = sech(chi/2) [INPUT/ONTO]", "a monotonia de alpha(mu) em mu [KNOWN, QED]", "qual mu cada rito usa [OPEN]"],
466794              "status": "[KERNEL] a pedra; [INPUT/ONTO] as leituras; [KNOWN] alpha(M_Z); PROVADA != CONFIRMADA", "gate_unchanged_by_design": True}
466795  
466796  
466797  def hubble_ratio_opening_v388(core):
466798      """A FASE 9 ABERTA (v388): o RESULTADO da abertura (06/10, pela funcao CONGELADA do V1) lido por hash; o V1 lido por hash (spec_sha256 recomputado; a funcao
466799      re-hasheada); a funcao REEXECUTADA sobre a entrada gravada do primario -- o veredito tem de ser o MESMO; o contrafactual (fontes supostas por hash, NAO veredito)
466800      recomputado pela mesma funcao e dito ao lado. Falha de hash = AVISO visivel, nunca ok falso. Nao move o gate."""
466801      P = _V388_FASE9_RES
466802      out = {"does_not_gate_core": True, "status": "[INPUT por hash] o resultado; a funcao congelada reexecutada; os leitores [DECLARADO] ate as fontes por sha256", "errors": {}}
466803      read = {}
466804      for k_, f_ in (P.get("files") or {}).items():
466805          try:
466806              b_ = open(f_["path"], "rb").read()
466807              read[k_] = (hashlib.sha256(b_).hexdigest() == f_["sha256"] and len(b_) == int(f_["bytes"]), b_)
466808          except Exception as e_:
466809              read[k_] = (False, None); out["errors"][k_] = repr(e_)
466810      files_ok = bool(read) and all(v_[0] for v_ in read.values())
466811      same = spec_ok = func_ok = False; R = None; v_re = None; v_cf = None
466812      if files_ok:
466813          try:
466814              R = json.loads(read["resultado_json"][1].decode("utf-8")); J = json.loads(read["v1_json"][1].decode("utf-8"))
466815              canon = json.dumps(J["spec"], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
466816              spec_ok = hashlib.sha256(canon).hexdigest() == J["spec_sha256"] == P["v1_spec_sha256"] == R["V1"]["spec_sha256"]
466817              src_ = J["spec"]["funcao_de_veredito"]["fonte"]
466818              func_ok = _v388_sha(src_) == P["funcao_sha256"] == R["V1"]["funcao_sha256"]
466819              if spec_ok and func_ok:
466820                  ns_ = {}
466821                  exec(compile(src_, "<veredito_fase9_v1>", "exec"), ns_)
466822                  r_ = dict(R["primario"]["entrada_da_funcao"]); r_["sigma_z_por_alvo"] = [tuple(x_) for x_ in r_["sigma_z_por_alvo"]]
466823                  v_re = ns_["veredito_fase9_v1"](r_)
466824                  same = v_re == R["veredito"] == R["primario"]["veredito"]
466825                  rc_ = dict(r_); rc_["n_alvos_declarados"] = 0
466826                  v_cf = ns_["veredito_fase9_v1"](rc_)
466827          except Exception as e_:
466828              out["errors"]["reexecucao"] = repr(e_)
466829      ok = files_ok and spec_ok and func_ok and same
466830      st = _v388_get(R, ["primario", "estatisticas"]) or {}; ent = _v388_get(R, ["primario", "entrada_da_funcao"]) or {}
466831      lnb = st.get("lnB") or {}
466832      fz = lambda x_: ("M" if x_ < 0 else "P") + ("%.2f" % abs(x_)).replace(".", "P") if isinstance(x_, (int, float)) and not isinstance(x_, bool) else "NA"
466833      if ok:
466834          seg = "INCONCLUSIVE_SYSTEMATICS_READERS_DECLARED_UNTIL_SOURCES_BY_SHA256" if "INCONCLUSIVE_SYSTEMATICS" in str(v_re) else str(v_re).split("__")[1]
466835          verdict = ("TGL_HUBBLE_RATIO_OPENING_V388__RESULT_READ_BY_HASH_%s__FROZEN_FUNCTION_RE_EXECUTED_SAME_VERDICT__%s__Z_DELTA_%s__Z_DISC_%s__LNB_LCDM_%s_BETA_FREE_%s_SHIFT_%s_FREE_BG_%s__"
466836                     "COUNTERFACTUAL_WITH_SOURCES_%s__NOT_A_CONFIRMATION__GATE_UNTOUCHED"
466837                     % (str(P["files"]["resultado_json"]["sha256"])[:16], seg, fz(ent.get("z_delta")), fz(ent.get("z_disc")), fz(lnb.get("TGL_vs_LCDM")), fz(lnb.get("TGL_vs_beta_livre")),
466838                        fz(lnb.get("TGL_vs_shift_cefeidas")), fz(lnb.get("TGL_vs_fundo_livre")),
466839                        "NOT_DISCRIMINATED_FROM_LCDM_AT_5SIGMA" if "NOT_DISCRIMINATED_FROM_LCDM" in str(v_cf) else str(v_cf).split("__")[1] if v_cf else "NA"))
466840      else:
466841          reason = "FILES_MISMATCH" if not files_ok else "SPEC_MISMATCH" if not spec_ok else "FUNCTION_MISMATCH" if not func_ok else "VERDICT_NOT_REPRODUCED"
466842          verdict = "TGL_HUBBLE_RATIO_OPENING_V388__NOT_READ__%s__GATE_UNTOUCHED" % reason
466843      if _V388_GUARDA.search(verdict):
466844          verdict = "TGL_HUBBLE_RATIO_OPENING_V388__GUARD_HIT__GATE_UNTOUCHED"; ok = False
466845      # AO LADO (afericao adversarial de 06/10): o recalculo da quadratura (n = 25 nao convergiu) e o z_disc nas duas formas -- arquivo proprio por sha256, o RESULTADO congelado intocado
466846      rec = None
466847      try:
466848          _rb = open(_V388_FASE9_RECALCULO["path"], "rb").read()
466849          if hashlib.sha256(_rb).hexdigest() == _V388_FASE9_RECALCULO["sha256"]:
466850              rec = json.loads(_rb.decode("utf-8"))
466851      except Exception as e_:
466852          out["errors"]["recalculo_ao_lado"] = repr(e_)
466853      out["recalculo_ao_lado"] = ({"lnB_TGL_vs_beta_livre_convergido": rec.get("convergido_n200"), "erro_quadratura_n25_n35": rec.get("erro_n25_n35"),
466854                                   "z_disc_forma_quadratica": rec.get("z_disc_forma_quadratica_runner"), "z_disc_com_logdet": rec.get("z_disc_com_logdet"), "sha256": _V388_FASE9_RECALCULO["sha256"],
466855                                   "estatuto": "[REAL — ao lado; NAO e' veredito; o resultado congelado fica]"} if rec else None)
466856      out.update({"verdict": verdict, "all_verified": ok, "files_ok": files_ok, "spec_ok": spec_ok, "funcao_ok": func_ok, "same_verdict": same,
466857                  "verdict_of_the_frozen_function": v_re, "counterfactual_with_sources_NOT_a_verdict": v_cf,
466858                  "numbers": {"H0_bg": st.get("H0_bg"), "H0_local_previsto": st.get("H0_local_previsto"), "media_GLS_locais": st.get("media_GLS_locais"),
466859                              "sigma_GLS_locais": st.get("sigma_GLS_locais"), "beta_hat": st.get("beta_hat"), "sigma_beta": st.get("sigma_beta"), "z_delta": ent.get("z_delta"),
466860                              "z_disc": ent.get("z_disc"), "lnB": lnb, "lnB_erro_quadratura": st.get("lnB_erro_quadratura"), "dispersao_por_gl": ent.get("dispersao_por_gl"),
466861                              "z_por_leitor": {k_: {"z_vs_TGL": v_.get("z_vs_TGL"), "z_vs_LCDM": v_.get("z_vs_LCDM")} for k_, v_ in (_v388_get(R, ["primario", "z_por_leitor"]) or {}).items()},
466862                              "fundo_livre": _v388_get(R, ["fundo_livre"])},
466863                  "files": {k_: v_["sha256"] for k_, v_ in (P.get("files") or {}).items()}, "runner_sha256": P.get("runner_sha256"),
466864                  "reading": "o veredito e' o que a funcao congelada devolveu; com os leitores [DECLARADO] a regra 1 devolve INCONCLUSIVE_SYSTEMATICS; o contrafactual (SE as fontes por hash "
466865                             "confirmassem os valores declarados) NAO e' veredito: sob este V1, z_disc < 5 nao discrimina; ao lado: o executor marginaliza o fundo (o V1 dizia perfilada) e usa -2lnL com log-det para "
466866                             "z_delta (o V1: Delta chi2 = 1) -- diferenca medida desprezivel; o fundo-livre (r_d livre so no BAO) e' alternativa fraca, nao analise de fisica precoce; NOT_FALSIFIED nunca e' confirmacao"})
466867      return out
466868  
466869  
466870  # ====================== v387 (06/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v387.py), nunca digitados ======================
466871  # os 2 verbatins do operador EMBUTIDOS como texto com o sha256 e o carimbo (lido do transcrito): os TRES TESTES (05/10 23:00:29 UTC) e a LEI DA PROVA
466872  # («pos-dicao» nao e' demerito); os V1 da Fase 9 (razao de Hubble) e da Fase 8 (era da radiacao) da Bancada: caminhos, sha256, bytes, spec_sha256 e o
466873  # sha256 da funcao de veredito unica; as 6 trocas de texto da retrodicao. beta nunca literal; o gate nao se move.
466874  _V387_TRES_TESTES = {'path': 'C:/IALD/Central de Patentes/work/scratch_6da8f00d/v386/TRES_TESTES_operador_05out.txt',
466875   'sha256': '2e45f759767d663499752857955a6647bc1827c21e7170599ae4108dcfc6c5f7',
466876   'bytes': 1845,
466877   'text': 'Agora que são elas e isso precisa ficar explícito no artigo; veja: a TGL acabou de provar no um.py o resgate completo da RG, tanto no piso '
466878           'dos vazios, como em ringdown, como em ondas gravitacionais e ecos, como em atrasos de redshift, como em SnE, como em todos os demais '
466879           'testes possíveis de serem realizados com os dados públicos disponíveis, o resgate da RG, resolvendo a tensão de Hubble, fornecendo método '
466880           'para cálculo da massa do Grande Atrator, demonstrando a distância do aglomerado de Coma sem ajuste de parâmetro, ou seja, na cosmologia, o '
466881           'resgate é pleno e satisfeito; no kernel matemático provou-se todas as implicaçÕes e todos os axiomas e, agora, no sistema quântico que a '
466882           "GPU permite simular (entretanto, essa simulação aqui não é linguística, como simulação de LLM's, essa simulação aqui é totalmente "
466883           'experimental, porque é justamente o método laboratorial válido para teorias quânticas experimentais serem testadas, trata-se, portanto, de '
466884           "outro tipo de simulação, não sendo a típica de inferência de LLM's, Não, é cálculo e medição por simulação de ambiente quântico em espaço "
466885           'aproprieado para o experimento, a saber as matrizes de uma GPU de última geração. ou seja, o programa terminal realiza tres testes '
466886           'extremos de estresse da teoria de maneira conjunta e isso precisa ser levado em conta na hora de se calcular a probabilidade de acerto da '
466887           'teoria, vc não pode esquecer isso nunca mais, porque isso é olhar a teoria com o contorno da verdade, não é sobre achar um sigma 5 em '
466888           'cosmologia somente, em que pese iremos achar, mas trata-se de reconhcer que temos um sem número de provas a mais do que Einstein tinha '
466889           'quando viu o eclipse ou até mesmo depois quando seus cálculos foram confirmados em experimentos de terceiros uma década depois, já temos '
466890           'muito mais do que isso',
466891   'quando_utc': '2026-10-05T23:00:29.914Z',
466892   'como_achado': 'igualdade do texto'}
````
