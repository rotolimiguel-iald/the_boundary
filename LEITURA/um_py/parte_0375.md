<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 375 de 484 · reading edition, part 375 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 353.313 a 354.107 do um.py; bytes [65354966, 65429316) da fonte (o original exato desta faixa: `curl -L -r 65354966-65429315 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_v411_estatuto_tex` (l. 353.329), `_v411_guarda_frases` (l. 353.350), `_v411_p18_sem_cabeca` (l. 353.411), `_v411_h0dn_decode` (l. 353.419), `_v411_h0dn_carregar_codigo` (l. 353.437), `_v411_h0dn_guarda_finitude` (l. 353.463), `_v411_h0dn_compara` (l. 353.473), `_v411_h0dn_json` (l. 353.502), `_v411_h0dn_secao` (l. 353.515), `v411_h0dn_mechanics` (l. 353.521), `_V411_H0DN_RECUSA` (l. 353.748), `h0dn_bg1_v411` (l. 353.751) e mais 1
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0374.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0376.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0375.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
353313      r_ = core_.get("h0dn_bg1_v411") or {}; p2_ = r_.get("p2_ao_lado_da_v387") or {}
353314      if r_.get("all_verified") is not True or not p2_:
353315          return (r"\textbf{(v411, ao lado)} O registro do teste H0DN $\times$ BG1 não selou nesta rodada: o P2 segue como o registro selado da v387 o diz." if lang_ == "pt"
353316                  else r"\textbf{(v411, beside)} The H0DN $\times$ BG1 test record did not seal this round: P2 stays as the sealed v387 record says.")
353317      z_ = _v411_n(((r_.get("values") or {}).get("cefeidas_livres") or {}).get("z_null"), 2, lang_)
353318      if lang_ == "pt":
353319          return (r"\textbf{(v411, ao lado do $P_2$)} Os efeitos de $\beta$ na natureza foram lidos acima de $5\sigma$ num canal, a razão de Hubble (H0DN $\times$ BG1), sob o modelo de erros publicado; ao lado, no mesmo item, "
353320                  r"as Cefeidas livres dão $" + z_ + r"\sigma$, abaixo de 5; é retrodição sem ajuste, com emenda posterior à guarda, e o teste não é cego; provado é validade, não creditação; nos demais canais nenhum discrimina a RG "
353321                  r"à sensibilidade disponível. O rótulo selado da v387 (\texttt{" + _v411_tt(p2_.get("rotulo_selado_da_v387")) + r"}) fica como registro; esta leitura vai ao lado (\texttt{" + _v411_tt(p2_.get("rotulo")) + r"}"
353322                  + (r", rótulo provisório, em proposta" if p2_.get("rotulo_e_proposta") else "") + r").")
353323      return (r"\textbf{(v411, beside $P_2$)} The effects of $\beta$ in nature were read above $5\sigma$ in one channel, the Hubble ratio (H0DN $\times$ BG1), under the published error model; beside it, in the same item, "
353324              r"the free Cepheids give $" + z_ + r"\sigma$, below 5; it is a retrodiction without fit, with an amendment made after the guard, and the test is not blind; proved is validity, not creditation; in the other channels none "
353325              r"discriminates GR at the available sensitivity. The sealed v387 label (\texttt{" + _v411_tt(p2_.get("rotulo_selado_da_v387")) + r"}) stays as record; this reading goes beside it (\texttt{" + _v411_tt(p2_.get("rotulo")) + r"}"
353326              + (r", provisional label, under proposal" if p2_.get("rotulo_e_proposta") else "") + r").")
353327  
353328  
353329  def _v411_estatuto_tex(core_, lang_):
353330      """A frase AO LADO do “estatuto da prova (v391)” e do item do “coracao” (DESENHO 5.1 c), so' se o registro selou."""
353331      r_ = core_.get("h0dn_bg1_v411") or {}
353332      if r_.get("all_verified") is not True:
353333          return r"\textbf{(v411, ao lado)} O registro do teste H0DN $\times$ BG1 não selou nesta rodada." if lang_ == "pt" else r"\textbf{(v411, beside)} The H0DN $\times$ BG1 test record did not seal this round."
353334      if lang_ == "pt":
353335          return r"\textbf{(v411, ao lado)} " + _v411_tex_misto(_V411_ESTATUTO_AO_LADO_PT) + " " + _v411_tex_misto(_V411_TEXTOS_DA_GERENCIA["fecho_estatuto"]["pt"])   # (B-04) o fecho da gerencia
353336      return (r"\textbf{(v411, beside)} The link that was waiting for an instrument, $\beta_{TGL}$ in nature at $5\sigma$, was read on 12 Nov 2026 in the H0DN $\times$ BG1 test: closed at this sensitivity, under the published error model "
353337              r"(the free Cepheids stay below 5; more sensitive data may revise). What the programme keeps refusing is the creditation, which belongs to whoever observes from outside. " + _v411_tex_misto(_V411_TEXTOS_DA_GERENCIA["fecho_estatuto"]["en"]))   # (B-04) o fecho da gerencia
353338  
353339  
353340  # -*- coding: utf-8 -*-
353341  # [AUTORAL v411, 12/11/2026, claude-construtor-v411, a servico da gerencia c1] o registro com FUNCAO da v411 (DESENHO_v411 secao 2): H0DN x BG1 ABERTO UMA VEZ; o resultado RECALCULADO no rito a partir dos bytes embutidos.
353342  # ---- v411 (D159 a D170): H0DN x BG1 -- O TESTE DA RAZAO DE HUBBLE LOCAL/FUNDO, ABERTO UMA VEZ DEPOIS DO COMMIT PUBLICO DO PRE-REGISTRO. A cada rito este registro: (1) decodifica os insumos EMBUTIDOS (base64) e confere cada
353343  # um contra os pinos de producao, tambem embutidos; (2) executa, a partir dos BYTES embutidos e conferidos (compile + exec em modulos isolados, na ordem estimador, veredito, abertura: o mesmo modo do executor pinado),
353344  # a rotina `abrir` do pacote pre-registrado sobre o vetor embutido; o codigo que roda e' o que foi publicado antes da abertura, nada e' transcrito; (3) compara o recalculo com o resultado da abertura (embutido por
353345  # sha256): numeros a 1e-9, ramo, desfecho e cabeca por igualdade de texto; (4) emite as DUAS linhas juntas (o primario, sob o modelo de erros publicado, e as Cefeidas livres), os estresses, as sete ressalvas (lidas da
353346  # secao 8 do pre-registro embutido) e o que o teste nao decide. Retrodicao sem ajuste, com emenda posterior a guarda; teste nao cego; provado e' validade, nao creditacao; o gate nao se move. Fonte autoral deste bloco:
353347  # runtime_h0dn_v411.py (cadeia_de_selo/v411); o contrato (_V411_H0DN_CONTRACT), o texto (_V411_H0DN_TEXT) e os insumos (_V411_H0DN_INSUMOS) sao DERIVADOS dos arquivos pinados, nunca digitados.
353348  
353349  
353350  def _v411_guarda_frases(txt_):
353351      """v411 -- a GUARDA DAS FRASES da v411 (DESENHO_v411 secao 4): herda a da v410 (_v410_guarda_frases, que herda as anteriores), com DUAS regras da v410 SUPERADAS pela abertura de 12/11 (D169), ditas:
353352      F54 (a obrigacao “pre-registrado; nenhum dado observado lido” onde H0DN aparece) sai e da lugar a F67; da F56 sai so' a parte “o teste aberto / a abertura feita” (a covariancia fisica dita fechada e a forma HMS completa
353353      dita admitida continuam reprovadas). Acrescenta: F60 a palavra da creditacao afirmada (em qualquer forma, fora da negacao e do ato do observador); F61 “poder certificado” e as parafrases; F62 o vetor fora do suporte
353354      dito erro (ou parede) de montagem; F63 “teste cego” / “blind test” sem a negacao; F64 “evidencia independente” sem a negacao; F65 “descoberta” para o numero do teste (o rito conferiu a conta) fora da negacao;
353355      F66 beta literal; F67 (OBRIGACAO) no mesmo paragrafo ou bloco em que aparecer o Z do primario contra o nulo, a cabeca do teste ou “provado na natureza” ligado a este teste: “sob o modelo de erros publicado”, a linha das
353356      Cefeidas livres com o numero dela, “validade, nao creditacao”, “retrodicao” e “nao cego” (EN: under the published error model, free Cepheids, validity, not creditation, retrodiction, not blind). Devolve [(regra, trecho)]."""
353357      import re as _re
353358      out_ = []
353359      for v_ in _v410_guarda_frases(txt_):
353360          if v_[0].startswith("F54_"):
353361              continue   # (superada: D169; a obrigacao da v411 e' a F67)
353362          if v_[0].startswith("F56_") and not _re.search(r"covari[âa]ncia\s+f[íi]sica\s+(?:(?:est[áa]|foi|é|e'|j[áa])\s+)?fechad[ao]\b|fech(?:ou|amos|a)\s+a\s+covari[âa]ncia\s+f[íi]sica|(?:forma\s+)?HMS\s+complet", v_[1], _re.I):
353363              continue   # (da F56 sai so' “o teste aberto / a abertura feita”: o teste FOI aberto uma vez, D169)
353364          out_.append(v_)
353365      s_ = str(txt_)
353366      _NEG_ = r"(?:\bn[ãa]o\b|\bnunca\b|\bnem\b|\bnot\b|\bnever\b|\bnor\b|\bno\b|\bwithout\b|\bsem\b|\bisn't\b|\brecusad|\brefus|\bproibid|\bforbid)"
353367      blocos_ = [b_ for b_ in _re.split(r"\n\s*\n|\"\s*,\s*\"|\\n\\n|\"\s*:\s*\"|\"\s*\]|\[\s*\"", s_) if b_.strip()]
353368      for seg_ in blocos_:
353369          for m_ in _re.finditer(r"\bconfirm\w*|\bconfirmad[oa]s?\b|\bconfirma(?:ção|cao|ções|coes)\b", seg_, _re.I):   # F60
353370              ant_ = seg_[max(0, m_.start() - 60):m_.start()]
353371              if _re.search(_NEG_, ant_, _re.I) or _re.search(r"observador|observer|de\s+fora|from\s+outside|creditação|creditation", seg_[max(0, m_.start() - 80):m_.end() + 80], _re.I):
353372                  continue
353373              out_.append(("F60_a_palavra_da_creditacao_afirmada", seg_[max(0, m_.start() - 40):m_.end() + 40].strip()[:200]))
353374          if _re.search(r"poder\s+(?:preditivo\s+|de\s+desenho\s+)?(?:discriminante\s+)?certificad|certificad[oa]\s+(?:de|do)\s+poder|certificado\s+de\s+poder|power\s+(?:is\s+)?certified|certified\s+(?:predictive\s+|discriminating\s+)?power|power\s+certificate|certificate\s+of\s+power", seg_, _re.I):   # F61
353375              out_.append(("F61_poder_certificado", seg_.strip()[:200]))
353376          if _re.search(r"(?:fora\s+do\s+suporte|outside\s+(?:the\s+)?support)[^\n.;]{0,80}?(?:(?:erro|parede|falha)\s+de\s+montagem|assembly\s+(?:error|wall|fault))|(?:(?:erro|parede|falha)\s+de\s+montagem|assembly\s+(?:error|wall|fault))[^\n.;]{0,80}?(?:fora\s+do\s+suporte|outside\s+(?:the\s+)?support)", seg_, _re.I) \
353377                  and not _re.search(r"n[ãa]o\s+(?:é|e'|e)\s+(?:um\s+)?(?:erro|parede)|is\s+not\s+an?\s+assembly|leia-se|read\s+instead", seg_, _re.I):   # F62
353378              out_.append(("F62_o_vetor_fora_do_suporte_dito_erro_de_montagem", seg_.strip()[:200]))
353379          for m_ in _re.finditer(r"\bteste\s+cego\b|\b(?:é|e'|e|foi|era|seria)\s+cego\b|\bblind\s+test\b|\b(?:is|was|be)\s+blind\b|\bblinded\s+test\b", seg_, _re.I):   # F63
353380              if not _re.search(_NEG_, seg_[max(0, m_.start() - 24):m_.start()], _re.I):
353381                  out_.append(("F63_teste_dito_cego", seg_[max(0, m_.start() - 40):m_.end() + 40].strip()[:200]))
353382          for m_ in _re.finditer(r"\bevid[êe]ncia\s+independente\b|\bindependent\s+evidence\b", seg_, _re.I):   # F64
353383              if not _re.search(_NEG_, seg_[max(0, m_.start() - 40):m_.start()], _re.I):
353384                  out_.append(("F64_evidencia_independente_sem_a_negacao", seg_[max(0, m_.start() - 40):m_.end() + 40].strip()[:200]))
353385          _conv65_ = [(c_.start(), c_.end()) for c_ in _re.finditer(r"\bcrit[ée]rio\s+de\s+descoberta\b|\bescala\s+de\s+descoberta\b|\bdiscovery\s+(?:criterion|scale|threshold)\b", seg_, _re.I)]   # (D172/D173: o NOME da convencao dos 5 sigma passa)
353386          for m_ in _re.finditer(r"\bdescobert[ao]s?\b|\bdescobr(?:e|iu|imos|iram)\b|\bdiscover(?:y|ies|ed|s)?\b", seg_, _re.I):   # F65
353387              if any(a__ <= m_.start() and m_.end() <= b__ for a__, b__ in _conv65_):
353388                  continue
353389              if not _re.search(_NEG_, seg_[max(0, m_.start() - 30):m_.start()], _re.I):
353390                  out_.append(("F65_descoberta_para_o_numero_do_teste", seg_[max(0, m_.start() - 40):m_.end() + 40].strip()[:200]))
353391          if _re.search(r"(?<![0-9])0[.,]0120(?:3|31)\d*", seg_):   # F66
353392              out_.append(("F66_beta_literal", seg_.strip()[:200]))
353393          gat_ = _re.search(r"prova(?:do|da)\s+na\s+natureza|proved\s+in\s+nature|PROVED_IN_NATURE|BETA_TGL_PRO|\bprim[áa]rio\b[^\n]{0,160}?contra\s+o\s+nulo|\bprimary\b[^\n]{0,160}?against\s+the\s+null|Z\$?\s+(?:do\s+prim[áa]rio\s+)?contra\s+o\s+nulo|Z\$?\s+(?:of\s+the\s+primary\s+)?against\s+the\s+null", seg_, _re.I)
353394          if gat_ and _re.search(r"H0DN|BG1|raz[ãa]o\s+de\s+Hubble|Hubble\s+ratio|prim[áa]rio|primary|5\s*(?:σ|sigma)|SIGMA", seg_, _re.I):   # F67 (OBRIGACAO, ligada a este teste)
353395              faltam_ = []
353396              if not _re.search(r"sob\s+o\s+modelo\s+de\s+erros\s+publicado|under\s+the\s+(?:published\s+error\s+model|error\s+model\s+published)|UNDER_THE_PUBLISHED_MODEL", seg_, _re.I):
353397                  faltam_.append("modelo_publicado")
353398              if not _re.search(r"(?:Cefeidas\s+livres|free\s+Cepheids|FREE_CEPHEIDS)[^\n]{0,160}?(?:\d+(?:[,.]|\{,\})\d+|BELOW_5SIGMA|BRANCH_\d)", seg_, _re.I):   # (o decimal do LaTeX PT e' 4{,}38)
353399                  faltam_.append("cefeidas_livres_com_o_numero")
353400              if not _re.search(r"validade,?\s+n[ãa]o\s+credita(?:ç|c)(?:ã|a)o|validity,?\s+not\s+creditation|VALIDITY_NOT_CREDITATION", seg_, _re.I):
353401                  faltam_.append("validade_nao_creditacao")
353402              if not _re.search(r"retrodi(?:ç|c)(?:ã|a)o|retrodiction|RETRODICTION", seg_, _re.I):
353403                  faltam_.append("retrodicao")
353404              if not _re.search(r"n[ãa]o\s+(?:é\s+)?ceg[oa]|not\s+blind|NOT_BLIND", seg_, _re.I):
353405                  faltam_.append("nao_cego")
353406              if faltam_:
353407                  out_.append(("F67_o_resultado_sem_as_quatro_obrigacoes:" + ",".join(faltam_), seg_.strip()[:200]))
353408      return out_
353409  
353410  
353411  def _v411_p18_sem_cabeca(txt_, ramos_, n_):
353412      """v411 (decisao (c) da gerencia c1, 12/11/2026) -- a UNICA excecao da P18 (v392) para a cabeca do teste, usada por TODOS os conferidores (nada de filtro ad hoc): retira do texto SO' a cadeia EXATA que a c7 monta do literal
353413      pre-registrado ("".join(leitura_partes) %% n) e a forma dela escapada para o LaTeX; o resto passa pela P18 inteira. Uma cabeca com um caractere trocado NAO e' retirada e a P18 a recusa (o controle negativo da c16)."""
353414      cab_ = "".join(ramos_["vereditos"]["leitura_partes"]) % int(n_)
353415      tex_ = cab_.replace("\\", "").replace("_", r"\_\allowbreak{}")
353416      return _v392_guarda_texto(str(txt_).replace(tex_, " ").replace(cab_, " "))
353417  
353418  
353419  def _v411_h0dn_decode(c_, insumos_, insumos_v410_):
353420      """v411 -- decodifica os insumos EMBUTIDOS (base64) e confere cada um contra o pino do contrato (sha256 e bytes LIDOS na preparacao); os dois de REUSO (o estimador congelado e o BG1) sao lidos do blob que a v410
353421      ja' embute (_V410_H0DN_INSUMOS), com o MESMO sha256: nao se duplica. Fail-closed (ValueError) se um so' divergir. Devolve {nome: bytes}."""
353422      import base64 as _b64, hashlib as _h411
353423      out_ = {}
353424      for nome_, pino_ in c_["insumos"].items():
353425          ent_ = insumos_.get(nome_)
353426          if isinstance(ent_, dict) and isinstance(ent_.get("reuso_v410"), str):
353427              ent_ = (insumos_v410_ or {}).get(ent_["reuso_v410"])
353428          if not isinstance(ent_, dict) or not isinstance(ent_.get("b64"), str):
353429              raise ValueError("insumo embutido do H0DN v411 ausente: " + nome_)
353430          b_ = _b64.b64decode(ent_["b64"].encode("ascii"), validate=True)
353431          if _h411.sha256(b_).hexdigest() != pino_["sha256"] or len(b_) != pino_["bytes"]:
353432              raise ValueError("insumo embutido do H0DN v411 nao bate com o pino: " + nome_)
353433          out_[nome_] = b_
353434      return out_
353435  
353436  
353437  def _v411_h0dn_carregar_codigo(raw_, c_):
353438      """v411 -- executa os TRES modulos pinados a partir dos BYTES embutidos e ja' conferidos (ordem: estimador, veredito, abertura; compile + exec em modulos isolados: o mesmo modo do executor pinado). Nao le arquivo.
353439      O caminho dado a cada modulo e' VIRTUAL (nao existe no disco); sys.path e sys.modules sao restaurados depois. Devolve {nome_do_modulo: modulo}."""
353440      import os as _os411, sys as _s411, types as _t411
353441      vdir_ = _os411.path.join(_os411.path.dirname(_os411.path.abspath(globals().get("__file__") or "um.py")), "_V411_H0DN_INSUMOS_EMBUTIDOS")
353442      nomes_ = [n_[:-3] for n_ in c_["ordem_dos_modulos"]]
353443      salvo_path_ = list(_s411.path); salvo_mod_ = {n_: _s411.modules.get(n_) for n_ in nomes_}
353444      mods_ = {}
353445      try:
353446          for arq_ in c_["ordem_dos_modulos"]:
353447              n_ = arq_[:-3]
353448              m_ = _t411.ModuleType(n_)
353449              m_.__file__ = _os411.path.join(vdir_, arq_)
353450              _s411.modules[n_] = m_
353451              exec(compile(raw_[arq_], m_.__file__, "exec"), m_.__dict__)
353452              mods_[n_] = m_
353453      finally:
353454          _s411.path[:] = salvo_path_
353455          for n_, v_ in salvo_mod_.items():
353456              if v_ is None:
353457                  _s411.modules.pop(n_, None)
353458              else:
353459                  _s411.modules[n_] = v_
353460      return mods_
353461  
353462  
353463  def _v411_h0dn_guarda_finitude(z_null_, z_tgl_):
353464      """v411 (c12; a guarda de finitude, item da lista da v410) -- o INVOLUCRO do registro: RECUSA (ValueError) Z nao finito ANTES de ler o veredito; a funcao pinada nao e' tocada (com NaN ela cairia, calada, num ramo)."""
353465      import math as _m411
353466      for nome_, v_ in (("z_null", z_null_), ("z_tgl", z_tgl_)):
353467          for x_ in (v_ if isinstance(v_, (list, tuple)) else [v_]):
353468              if not isinstance(x_, (int, float)) or not _m411.isfinite(float(x_)):
353469                  raise ValueError("Z nao finito em %s: %r" % (nome_, x_))
353470      return True
353471  
353472  
353473  def _v411_h0dn_compara(a_, b_, tol_, caminho_="", dif_=None):
353474      """v411 -- compara duas arvores (dict/list/numero/texto/None): estrutura e textos por igualdade; numeros a `tol_` (absoluto). Devolve (iguais_na_estrutura, max_dif, [divergencias])."""
353475      dif_ = dif_ if dif_ is not None else {"max": 0.0, "div": []}
353476      if isinstance(a_, dict) and isinstance(b_, dict):
353477          if set(a_) != set(b_):
353478              dif_["div"].append(("chaves", caminho_, sorted(set(a_) ^ set(b_))[:6]))
353479          for k_ in sorted(set(a_) & set(b_), key=str):
353480              _v411_h0dn_compara(a_[k_], b_[k_], tol_, caminho_ + "/" + str(k_), dif_)
353481      elif isinstance(a_, (list, tuple)) and isinstance(b_, (list, tuple)):
353482          if len(a_) != len(b_):
353483              dif_["div"].append(("tamanho", caminho_, len(a_), len(b_)))
353484          for i_, (x_, y_) in enumerate(zip(a_, b_)):
353485              _v411_h0dn_compara(x_, y_, tol_, caminho_ + "[%d]" % i_, dif_)
353486      elif isinstance(a_, bool) or isinstance(b_, bool) or a_ is None or b_ is None or isinstance(a_, str) or isinstance(b_, str):
353487          if a_ != b_:
353488              dif_["div"].append(("valor", caminho_, str(a_)[:60], str(b_)[:60]))
353489      elif isinstance(a_, (int, float)) and isinstance(b_, (int, float)):
353490          d_ = abs(float(a_) - float(b_))
353491          if not d_ == d_:
353492              dif_["div"].append(("nan", caminho_))
353493          else:
353494              dif_["max"] = max(dif_["max"], d_)
353495              if d_ > tol_:
353496                  dif_["div"].append(("numero", caminho_, float(a_), float(b_)))
353497      else:
353498          dif_["div"].append(("tipo", caminho_, type(a_).__name__, type(b_).__name__))
353499      return (not dif_["div"]), dif_["max"], dif_["div"]
353500  
353501  
353502  def _v411_h0dn_json(x_):
353503      """v411 -- leva numpy a tipos do Python (a mesma conversao que o executor faz ao gravar o resultado), por ida e volta em JSON."""
353504      import json as _j411
353505  
353506      def _fl(v_):
353507          if hasattr(v_, "item") and getattr(v_, "ndim", 1) == 0:
353508              return v_.item()
353509          if hasattr(v_, "tolist"):
353510              return v_.tolist()
353511          raise TypeError("nao serializavel: %r" % type(v_))
353512      return _j411.loads(_j411.dumps(x_, ensure_ascii=False, default=_fl))
353513  
353514  
353515  def _v411_h0dn_secao(texto_, n_):
353516      import re as _re
353517      m_ = _re.search(r"^## %d\. [^\n]*\n(.*?)(?=^## \d+\. |\Z)" % n_, texto_, _re.M | _re.S)
353518      return m_.group(1) if m_ else ""
353519  
353520  
353521  def v411_h0dn_mechanics(beta_, core_, c_, t_=None, insumos_=None, insumos_v410_=None, tocados_=None, v410_=None):
353522      """v411 -- as 16 checagens do registro h0dn_bg1_v411 (DESENHO_v411 secao 2; beta em runtime; nada digitado: todo esperado e' LIDO de insumo embutido ou recalculado). As descricoes de cada checagem sao as do DESENHO
353523      (c_["checagens"]). `v410_` = {"veredito_h0dn", "contrato"}: a funcao CONGELADA da v410 e o contrato dela (os do um.py), para a c11."""
353524      import datetime as _dt411, hashlib as _h411, io as _io411, json as _j411, math as _m411, re as _re
353525      t_ = t_ if t_ is not None else _V411_H0DN_TEXT
353526      insumos_ = insumos_ if insumos_ is not None else _V411_H0DN_INSUMOS
353527      insumos_v410_ = insumos_v410_ if insumos_v410_ is not None else globals().get("_V410_H0DN_INSUMOS")
353528      v410_ = v410_ if v410_ is not None else {"veredito_h0dn": globals().get("veredito_h0dn"), "contrato": globals().get("_V410_H0DN_CONTRACT")}
353529      tol_ = float(c_["tolerancias"]["recalculo"]); tolK_ = float(c_["tolerancias"]["K"])
353530      sha_ = lambda b_: _h411.sha256(b_).hexdigest()
353531      raw_ = _v411_h0dn_decode(c_, insumos_, insumos_v410_)
353532      N_ = c_["nomes"]
353533      pinos_ = _j411.loads(raw_[N_["pinos"]].decode("utf-8"))
353534      emb_ = _j411.loads(raw_[N_["resultado"]].decode("utf-8")); er_ = emb_["resultado"]
353535      prereg_ = raw_[N_["pre_registro"]].decode("utf-8").replace("\r\n", "\n")
353536      mods_ = _v411_h0dn_carregar_codigo(raw_, c_)
353537      ab_ = mods_["abertura_v411"]; ve_ = mods_["veredito_v411"]; np_ = ab_.np
353538      # ---- c1 os pinos: cada insumo embutido == o pino de producao correspondente; o executor so' como texto; o sha256 dos proprios pinos == o do contrato; nada lido do disco sob a pasta vedada
353539      pmap_ = c_["pinos_por_campo"]
353540      p1_ = {campo_: {"nome": nome_, "sha256_ok": sha_(raw_[nome_]) == pinos_[campo_]["sha256"]} for campo_, nome_ in pmap_.items()}
353541      for arq_ in c_["ordem_dos_modulos"]:
353542          p1_["codigo:" + arq_] = {"nome": arq_, "sha256_ok": sha_(raw_[arq_]) == pinos_["codigo"][arq_]}
353543      exe_ = c_["executor"]
353544      p1_["codigo:" + exe_["nome"]] = {"nome": exe_["nome"], "so_como_texto": True, "sha256_ok": pinos_["codigo"].get(exe_["nome"]) == exe_["sha256"]}
353545      _nrm = lambda p__: str(p__).replace("/", "\\").lower().rstrip("\\")
353546      vedada_ = _nrm(c_["pasta_vedada"])
353547      sob_vedada_ = sorted({p__ for p__ in (tocados_ or []) if _nrm(p__).startswith(vedada_)})
353548      c1_ok_ = (all(v_["sha256_ok"] for v_ in p1_.values()) and len(p1_) == len(pmap_) + len(c_["ordem_dos_modulos"]) + 1 and sha_(raw_[N_["pinos"]]) == c_["insumos"][N_["pinos"]]["sha256"]
353549                and tocados_ is not None and not sob_vedada_)
353550      # ---- c2 o pre-registro: o sha256 do pino; o estado TEXTO_FINAL_PARA_SELAR__NADA_ABERTO; cita o sha256 do literal dos vereditos
353551      c2_ok_ = (sha_(raw_[N_["pre_registro"]]) == pinos_["pre_registro"]["sha256"] and ("`" + c_["estado_do_pre_registro"] + "`") in prereg_.split("\n## 1.")[0]
353552                and sha_(raw_[N_["ramos"]]) in prereg_ and sha_(raw_[N_["ramos"]]) == pinos_["ramos"]["sha256"])
353553      # ---- c3 a ordem dos atos, lida dos recibos embutidos
353554      pub_ = _j411.loads(raw_[N_["recibo_publicacao"]].decode("utf-8")); pubr_ = _j411.loads(raw_[N_["recibo_publicacao_resultado"]].decode("utf-8"))
353555      pv_ = _j411.loads(raw_[N_["pre_voo"]].decode("utf-8")); rab_ = _j411.loads(raw_[N_["recibo_abertura"]].decode("utf-8"))
353556      _ts = lambda s_: _dt411.datetime.fromisoformat(str(s_).replace("Z", "+00:00"))
353557      _push = lambda r_: [p__ for p__ in ((r_.get("github") or {}).get("push") or []) if p__.get("after") == r_.get("commit") and p__.get("ref") == "refs/heads/main"]
353558      pp_, pr_ = _push(pub_), _push(pubr_)
353559      atos_ = {"commit_do_pre_registro": pub_.get("commit"), "push_do_pre_registro_utc": pp_[0]["timestamp"] if pp_ else None, "inicio_da_abertura_utc": rab_.get("inicio_utc"), "fim_da_abertura_utc": rab_.get("fim_utc"),
353560               "commit_do_resultado": pubr_.get("commit"), "push_do_resultado_utc": pr_[0]["timestamp"] if pr_ else None, "commit_do_pre_voo": pv_.get("commit"), "repositorio": pub_.get("repositorio")}
353561      n_conf_ = sum(1 for v_ in (pv_.get("arquivos_pinados_publicos") or {}).values() if v_.get("confere") is True)
353562      n_falha_ = sum(1 for v_ in (pv_.get("arquivos_pinados_publicos") or {}).values() if v_.get("confere") is False)
353563      try:
353564          ordem_ok_ = bool(pp_ and pr_ and _ts(atos_["push_do_pre_registro_utc"]) < _ts(atos_["inicio_da_abertura_utc"]) < _ts(atos_["push_do_resultado_utc"]))
353565      except Exception:   # noqa: BLE001
353566          ordem_ok_ = False
353567      c3_ok_ = (ordem_ok_ and pv_.get("commit") == pub_.get("commit") and pv_.get("commit") == rab_.get("commit_publico") and n_conf_ == int(c_["n_pinados_do_pre_voo"]) and n_falha_ == 0
353568                and rab_.get("rc") == 0 and (rab_.get("saida") or {}).get("sha256") == sha_(raw_[N_["resultado"]]) and rab_.get("saida_confere_com_o_sha256_ao_lado") is True
353569                and (rab_.get("pre_voo") or {}).get("sha256") == sha_(raw_[N_["pre_voo"]]) and (rab_.get("ordem_do_operador") or {}).get("sha256") == c_["fala_da_ordem_de_abrir"]["sha256"]
353570                and (pubr_.get("resultado") or {}).get("sha256_raw") == sha_(raw_[N_["resultado"]]) and pubr_.get("commit_anterior") == pub_.get("commit")
353571                and (pv_.get("chaves_do_manifesto") or {}).get("pinos_de_producao") == sha_(raw_[N_["pinos"]]) and (pv_.get("chaves_do_manifesto") or {}).get("texto_final") == sha_(raw_[N_["pre_registro"]]))
353572      # ---- c4 a integridade de desenho (o modulo pinado, sobre os insumos embutidos)
353573      rede_ = ab_.carregar_rede(raw_[N_["rede"]]); cong_ = ab_.carregar_congelado(raw_[N_["congelado"]]); s0_ = ab_.carregar_s0(raw_[N_["s0"]]); bg_ = ab_.carregar_bg(raw_[N_["bg"]])
353574      ramos_ = _j411.loads(raw_[N_["ramos"]].decode("utf-8"))
353575      try:
353576          integ_ = ab_.conferir_integridade(rede_, cong_, s0_, bg_, ramos_); c4_ok_ = isinstance(integ_, dict) and integ_.get("model_names") == list(c_["modelos"])
353577      except ValueError as e_:
353578          integ_ = {"erro": str(e_)[:200]}; c4_ok_ = False
353579      # ---- c5 o portao 1 recalculado (alvos lidos do README embutido pelo proprio modulo; a impressao digital do pino)
353580      alvos_ = ab_.ler_alvos_readme(raw_[N_["readme"]], pinos_["readme"]["sha256"]); alvos_["fp"] = float(pinos_["alvo_fp"])
353581      y_ = np_.load(_io411.BytesIO(raw_[N_["vetor"]]), allow_pickle=False)[pinos_["vetor"]["chave"]]
353582      res_ = _v411_h0dn_json(ab_.abrir(y_, rede_, cong_, s0_, bg_, alvos_, ramos_, emenda=pinos_["emenda"]))
353583      p1r_ = res_.get("portao_1") or {}
353584      c5_ok_ = (res_.get("portao_1_ok") is True and (p1r_.get("1b") or {}).get("reproduz") is True and (p1r_.get("1d") or {}).get("ok") is True and (p1r_.get("1c") or {}).get("ok") is True
353585                and all(emb_["alvos"].get(k_) == alvos_.get(k_) for k_ in ("H0", "sig", "chi2", "ndof", "fp", "sha256")) and pinos_["vetor"].get("convencao") == c_["convencao_do_vetor"])
353586      # ---- c6 o recalculo e' o resultado da abertura (t, z_null, z_tgl dos dois modelos, a norma do suporte e D_s0 a 1e-9; ramo, desfecho e cabeca identicos nas duas linhas)
353587      est_r_, est_e_ = res_.get("estatistica") or {}, er_.get("estatistica") or {}
353588      c6_num_ = {k_: _v411_h0dn_compara(est_r_.get(k_), est_e_.get(k_), tol_) for k_ in ("t", "z_null", "z_tgl", "support_l2", "D_s0")}
353589      lin_ = lambda r_, k_: {x_: (r_.get(k_) or {}).get(x_) for x_ in ("ramo", "outcome", "cabeca", "modelo")}
353590      c6_ok_ = (all(v_[0] for v_ in c6_num_.values()) and len(est_r_.get("z_null") or []) == 2 and lin_(res_, "veredito") == lin_(er_, "veredito")
353591                and lin_(res_, "linha_ao_lado_cefeidas_livres") == lin_(er_, "linha_ao_lado_cefeidas_livres"))
353592      zn_, zt_, D_ = list(est_r_.get("z_null") or [None, None]), list(est_r_.get("z_tgl") or [None, None]), list(est_r_.get("D_s0") or [None, None])
353593      # ---- c12 a guarda de finitude (antes de ler o veredito): os Z do recalculo sao finitos; controles negativos com NaN e infinito sao RECUSADOS; a funcao pinada com NaN cairia calada num ramo (a razao da guarda)
353594      def _recusa_(a_, b_):
353595          try:
353596              _v411_h0dn_guarda_finitude(a_, b_); return False
353597          except ValueError:
353598              return True
353599      try:
353600          finito_ = _v411_h0dn_guarda_finitude(zn_, zt_)
353601      except ValueError:
353602          finito_ = False
353603      ctl12_ = {"nan_no_z_null": _recusa_(float("nan"), 0.0), "inf_no_z_tgl": _recusa_(1.0, float("inf")), "menos_inf_no_z_null": _recusa_(float("-inf"), 0.0), "nan_na_lista": _recusa_([1.0, float("nan")], [0.0, 0.0]),
353604                "texto_no_lugar_do_numero": _recusa_("6.1", 0.0)}
353605      nan_calado_ = ve_.veredito_h0dn_v411(float("nan"), 0.0, float(D_[0] if D_[0] is not None else 6.0), True, ramos_)
353606      c12_ok_ = bool(finito_ is True and all(ctl12_.values()) and nan_calado_[2] != 1 and sha_(raw_["veredito_v411.py"]) == pinos_["codigo"]["veredito_v411.py"])
353607      # ---- c7 o primario: o ramo e a cabeca (montada aqui das PARTES do literal, com n = parte inteira de Z contra o nulo, por conta propria)
353608      V_ = ramos_["vereditos"]
353609      n_ = int(_m411.floor(float(zn_[0]))) if finito_ else None
353610      cab_montada_ = ("".join(V_["leitura_partes"]) % n_) if n_ is not None else None
353611      v0_ = res_.get("veredito") or {}; v1_ = res_.get("linha_ao_lado_cefeidas_livres") or {}
353612      c7_ok_ = (finito_ is True and v0_.get("ramo") == c_["esperado_do_resultado"]["ramo_primario"] == (er_.get("veredito") or {}).get("ramo") and v0_.get("cabeca") == cab_montada_
353613                and v0_.get("cabeca") == (er_.get("veredito") or {}).get("cabeca") and v0_.get("modelo") == c_["modelos"][0] and v0_.get("outcome") == "NOT_FALSIFIED"
353614                and float(zn_[0]) >= float(ramos_["limiar"]) and abs(float(zt_[0])) <= float(ramos_["compat_95"]))
353615      # ---- c9 os estresses e a coerencia recalculados == os do resultado (a 1e-9): (i) tau e os dois Z; (ii) as tres ancoras; (iii) B = 0,02 e 0,05; os oito pares de coerencia
353616      c9_est_ = _v411_h0dn_compara(res_.get("estresse"), er_.get("estresse"), tol_)
353617      c9_coe_ = _v411_h0dn_compara(res_.get("coerencia"), er_.get("coerencia"), tol_)
353618      c9_dec_ = _v411_h0dn_compara(res_.get("decomposicao"), er_.get("decomposicao"), tol_)
353619      est_ = res_.get("estresse") or {}
353620      c9_ok_ = (c9_est_[0] and c9_coe_[0] and c9_dec_[0] and len(res_.get("coerencia") or {}) == int(c_["n_pares_de_coerencia"])
353621                and set(((est_.get("ii_ancora_unica") or {}).get("ancoras") or {})) == set(c_["ancoras"]) and all(("b_%g" % b_) in (est_.get("iii_vies_por_hospedeira") or {}) for b_ in c_["grade_B"])
353622                and isinstance((est_.get("i_tau_por_linha") or {}).get("tau_hat"), float))
353623      # ---- c10 a lei: K e log10 K de beta em runtime, com Omega_m, Omega_r e z* do BG1 embutido; iguais ao logK do estimador S0 e ao K do registro da v410 deste rito
353624      lei_ = bg_["law"]; Om_ = float(lei_["frozen_Omega_m"]); Or_ = float(lei_["frozen_Omega_r"]); zs_ = float(lei_["z_star"])
353625      E_ = _m411.sqrt(1.0 + Om_ * ((1.0 + zs_) ** 3 - 1.0) + Or_ * ((1.0 + zs_) ** 4 - 1.0)); K_ = E_ ** (2.0 * beta_ / 3.0); logK_ = _m411.log10(K_)
353626      v410v_ = ((core_.get("h0dn_bg1_v410") or {}).get("values") or {})
353627      c10_ok_ = (0.0 < beta_ < 1.0 and abs(logK_ - float(s0_["logK"])) < tolK_ and abs(logK_ - float(bg_["logK"])) < tolK_ and abs(K_ - float(bg_["K"])) < tolK_
353628                 and isinstance(v410v_.get("K"), (int, float)) and abs(K_ - float(v410v_["K"])) < tolK_ and isinstance(v410v_.get("log10K"), (int, float)) and abs(logK_ - float(v410v_["log10K"])) < tolK_ and lei_["form"] == c_["lei"]["form"])
353629      km_ = {"H0_fundo": float(bg_["H0"]), "previsao_de_K_para_o_local": float(bg_["H0"]) * K_, "lido_primario": float(bg_["H0"]) * 10 ** float((est_r_.get("t") or [0, 0])[0]),
353630             "lido_cefeidas_livres": float(bg_["H0"]) * 10 ** float((est_r_.get("t") or [0, 0])[1]), "publicado_pela_colaboracao": float(alvos_["H0"]), "desvio_publicado": float(alvos_["sig"])}
353631      # ---- c11 a emenda as claras: (a) a funcao CONGELADA da v410 (a do um.py) com os Z observados e o vetor fora do suporte devolve o ramo 1 antigo; (b) o literal da v411 so' difere do da v410 pelas insercoes da marca;
353632      #      (c) nos vetores deterministicos da v410, com o portao 1 passando, a funcao da v411 devolve os mesmos ramos 2 a 6 que a da v410
353633      f410_, c410_ = v410_.get("veredito_h0dn"), v410_.get("contrato") or {}
353634      r410_ = c410_.get("ramos") or {}
353635      c11_ = {}
353636      try:
353637          a1_ = f410_(zn_[0], zt_[0], D_[0], False, False, r410_); a2_ = f410_(zn_[0], zt_[0], D_[0], True, False, r410_); a3_ = f410_(zn_[0], zt_[0], D_[0], False, True, r410_)
353638          c11_["a"] = {"as_duas_clausulas": list(a1_), "so_fora_do_suporte": list(a2_), "so_covariancia_aberta": list(a3_), "ok": a1_[2] == a2_[2] == a3_[2] == 1}
353639          marcas_ = list(c_["marcas_da_emenda"])
353640          def _sem_marca_(s_):
353641              for mk_ in marcas_:
353642                  s_ = s_.replace(mk_, "")
353643              return s_
353644          def _folhas_(x_, cam_=""):
353645              if isinstance(x_, dict):
353646                  return [f__ for k_ in sorted(x_) for f__ in _folhas_(x_[k_], cam_ + "/" + k_)]
353647              if isinstance(x_, (list, tuple)):   # (o contrato da v410 traz tuplas; o literal da v411, listas: a forma e' a mesma)
353648                  return [f__ for i_, y__ in enumerate(x_) for f__ in _folhas_(y__, cam_ + "[%d]" % i_)]
353649              return [(cam_, x_)]
353650          f11_, f10_ = _folhas_(ramos_), _folhas_(r410_)
353651          mud_ = [c__ for (c__, x_), (c2__, y__) in zip(f11_, f10_) if x_ != y__]
353652          ok_b_ = ([c__ for c__, _ in f11_] == [c__ for c__, _ in f10_] and all((x_ == y__) if not isinstance(x_, str) else (_sem_marca_(x_) == y__) for (_, x_), (_, y__) in zip(f11_, f10_))
353653                   and len(mud_) >= 1 and all(isinstance(dict(f11_)[c__], str) for c__ in mud_))
353654          c11_["b"] = {"folhas": len(f11_), "folhas_que_mudam": mud_, "ok": bool(ok_b_)}
353655          Dp_ = {m_: float(cong_["logK"]) / float(cong_["sd_null"][i_]) for i_, m_ in enumerate(cong_["model_names"])}
353656          vt_ = []
353657          for v_ in c410_.get("vetores_c6") or []:
353658              if not (v_.get("fechada") and v_.get("suporte")):
353659                  continue
353660              Dv_ = Dp_[v_["D_de"]] if isinstance(v_.get("D_de"), str) else float(v_["D"])
353661              zn_v_ = Dp_[v_["z_null_de"]] * float(v_.get("z_null_fator", 1.0)) + float(v_.get("z_null_mais", 0.0)) if isinstance(v_.get("z_null_de"), str) else float(v_["z_null"])
353662              zt_v_ = Dp_[v_["z_tgl_de"]] * float(v_.get("z_tgl_fator", 1.0)) + float(v_.get("z_tgl_mais", 0.0)) if isinstance(v_.get("z_tgl_de"), str) else float(v_["z_tgl"])
353663              o_ = f410_(zn_v_, zt_v_, Dv_, True, True, r410_); n__ = ve_.veredito_h0dn_v411(zn_v_, zt_v_, Dv_, True, ramos_)
353664              vt_.append({"nome": v_["nome"], "ramo_v410": o_[2], "ramo_v411": n__[2], "outcome_v410": o_[1], "outcome_v411": n__[1], "ok": o_[2] == n__[2] and o_[1] == n__[1] and _sem_marca_(n__[0]) == o_[0]})
353665          c11_["c"] = {"vetores": vt_, "ramos": sorted({x_["ramo_v411"] for x_ in vt_}), "ok": bool(vt_) and all(x_["ok"] for x_ in vt_) and sorted({x_["ramo_v411"] for x_ in vt_}) == [2, 3, 4, 5, 6]}
353666          c11_ok_ = c11_["a"]["ok"] and c11_["b"]["ok"] and c11_["c"]["ok"]
353667      except Exception as e_:   # noqa: BLE001
353668          c11_["erro"] = repr(e_)[:200]; c11_ok_ = False
353669      # ---- c8 a linha ao lado: as Cefeidas livres no ramo do resultado; as duas linhas nos values; e no veredito de maquina (os trechos PRIMARY_ e BESIDE_FREE_CEPHEIDS_)
353670      faixa_ = V_["faixas"][0] if abs(float(zt_[0])) <= 1.0 else (V_["faixas"][1] if abs(float(zt_[0])) <= 3.0 else V_["faixas"][2]) if finito_ else None
353671      meio_ = c_["veredito_meio_molde"]
353672      if finito_:
353673          meio_ = (meio_.replace("<n>", str(n_)).replace(c_["marcador_da_faixa"], c_["prefixo_da_faixa"] + faixa_).replace(   # (decisao (a) da gerencia, 12/11: K_LAW_ + a faixa LIDA do literal)
353674  "BRANCH_4", "BRANCH_%d" % int(v0_.get("ramo") or 0)).replace("BRANCH_6", "BRANCH_%d" % int(v1_.get("ramo") or 0))
353675                   .replace("BESIDE_FREE_CEPHEIDS_BELOW_5SIGMA", "BESIDE_FREE_CEPHEIDS_" + ("BELOW_5SIGMA" if float(zn_[1]) < float(ramos_["limiar"]) else "AT_OR_ABOVE_5SIGMA"))
353676                   .replace("OUTCOME_NOT_FALSIFIED", "OUTCOME_" + str(v0_.get("outcome"))))
353677      veredito_ = c_["veredito_ok_prefixo"] + meio_ + c_["veredito_sufixo"]
353678      c8_ok_ = (v1_.get("ramo") == c_["esperado_do_resultado"]["ramo_cefeidas_livres"] == (er_.get("linha_ao_lado_cefeidas_livres") or {}).get("ramo") and v1_.get("modelo") == c_["modelos"][1]
353679                and float(zn_[1]) < float(ramos_["limiar"]) and "PRIMARY_" in veredito_ and "BESIDE_FREE_CEPHEIDS_" in veredito_ and "<" not in veredito_ and (finito_ is True and (c_["prefixo_da_faixa"] + faixa_) in veredito_) and v1_.get("rotulo") == "LINHA AO LADO, NAO E VEREDITO")
353680      # ---- c13 o esperado pelos agregados: o arquivo embutido tem o sha256 do contrato; o registro RELATA, linha a linha, o esperado e o observado (relato, nao portao)
353681      esp_ = _j411.loads(raw_[N_["esperado"]].decode("utf-8"))
353682      anc_ = (est_.get("ii_ancora_unica") or {}).get("ancoras") or {}
353683      obs_ = {"primario_publicado_13_fora": (zn_[0], zt_[0]), "cefeidas_livres_13_fora": (zn_[1], zt_[1])}
353684      for a_ in c_["ancoras"]:
353685          obs_["ancora_unica_%s_publicado" % a_] = ((anc_.get(a_) or {}).get("z_null") or [None])[0], ((anc_.get(a_) or {}).get("z_tgl") or [None])[0]
353686      relato_ = [{"linha": k_, "z_nulo_esperado": v_.get("z_nulo_esperado"), "z_nulo_observado": obs_.get(k_, (None, None))[0], "z_K_esperado": v_.get("z_K_esperado"), "z_K_observado": obs_.get(k_, (None, None))[1],
353687                  "prob_z_nulo_ge_5_dado_o_publicado": v_.get("prob_z_nulo_ge_5_dado_o_publicado")} for k_, v_ in (esp_.get("linhas") or {}).items()]
353688      c13_ok_ = (sha_(raw_[N_["esperado"]]) == c_["insumos"][N_["esperado"]]["sha256"] and len(relato_) == len(c_["ancoras"]) + 2
353689                 and all(isinstance(r__["z_nulo_observado"], float) and isinstance(r__["z_nulo_esperado"], float) for r__ in relato_))
353690      # ---- c14 o gate; c15 a escada
353691      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
353692      c14_ok_ = isinstance(gate_, str) and gate_ == c_["baseline"]["gate_verdict"]
353693      # (aditivo da gerencia c1, 12/11; achado da custodia) DENTRO da c14, sem mudar o numero de checagens: o rotulo SELADO da v387 (o trecho do veredito de three_stress_tests_v387 LIDO do core, nunca digitado)
353694      # traz P2_NOT_DETERMINED e fica como registro; a leitura nova do P2 vai AO LADO, no campo novo p2_ao_lado_da_v387; montar o campo nao altera o veredito selado
353695      p2c_ = c_.get("p2_ao_lado") or {}
353696      v387_antes_ = str((core_.get(p2c_.get("registro") or "") or {}).get("verdict") or "")
353697      seg387_ = [s__ for s__ in v387_antes_.split("__") if p2c_.get("token_selado") and p2c_["token_selado"] in s__]
353698      rot2_ = str(p2c_.get("rotulo") or "")
353699      if "<n>" in rot2_:
353700          rot2_ = rot2_.replace("<n>", str(n_)) if n_ is not None else ""
353701      p2_ = {"rotulo": rot2_ or None, "rotulo_e_proposta": bool(p2c_.get("rotulo_e_proposta")), "rotulo_de": p2c_.get("rotulo_de"), "rotulo_selado_da_v387": seg387_[0] if len(seg387_) == 1 else None,
353702             "registro_selado": p2c_.get("registro"), "canal": p2c_.get("canal"), "nota": p2c_.get("nota")}
353703      v387_depois_ = str((core_.get(p2c_.get("registro") or "") or {}).get("verdict") or "")
353704      c14_p2_ = {"token_no_rotulo_selado": bool(len(seg387_) == 1), "veredito_selado_igual_depois": v387_depois_ == v387_antes_ and bool(v387_antes_), "rotulo_novo_sem_o_token": bool(rot2_) and p2c_.get("token_selado", "") not in rot2_}
353705      c14_p2_["ok"] = bool(p2c_) and all(c14_p2_.values())
353706      c14_ok_ = c14_ok_ and c14_p2_["ok"]
353707      lad_ = core_.get("external_ladder") or {}
353708      c15_ok_ = (int(lad_.get("n_theorems_expected") or -1) == int(c_["baseline"]["escada"]) and int(lad_.get("n_theorems_clean") or -1) == int(c_["baseline"]["escada"]))
353709      # ---- c16 as duas guardas de texto (P18 e frases) sobre o texto do registro e o veredito de maquina
353710      txt_json_ = _j411.dumps(t_, ensure_ascii=False)
353711      p18_ = list(_v392_guarda_texto(txt_json_)) + list(_v392_guarda_texto(veredito_))
353712      fr_ = list(_v411_guarda_frases(txt_json_)) + [v__ for v__ in _v411_guarda_frases(veredito_) if not v__[0].startswith("F67_")]
353713      toks_ = [t__ for t__ in ("".join(p__) for p__ in c_["tokens_proibidos_partes"]) if t__ in veredito_ or t__ in txt_json_]   # (montados aqui: o contrato os traz em partes)
353714      exc16_ = {}
353715      if n_ is not None:   # (decisao (c)) a excecao ESTREITA da P18 para a cabeca: a exata e' retirada; com um caractere trocado NAO e' retirada e a P18 recusa
353716          _cab16_ = "".join(V_["leitura_partes"]) % n_; _troc16_ = _cab16_[:-1] + ("X" if _cab16_[-1] != "X" else "Y")
353717          exc16_ = {"exata_retirada": not _v411_p18_sem_cabeca("a cabeca do teste: " + _cab16_, ramos_, n_), "trocada_recusada": bool(_v411_p18_sem_cabeca("a cabeca do teste: " + _troc16_, ramos_, n_)),
353718                    "crua_recusada": bool(_v392_guarda_texto("a cabeca do teste: " + _cab16_))}
353719      c16_ok_ = not p18_ and not fr_ and not toks_ and bool(exc16_) and all(exc16_.values())
353720      # ---- as ressalvas (secao 8) e o que o teste nao decide (secao 6), LIDOS do pre-registro embutido
353721      s8_ = _v411_h0dn_secao(prereg_, 8)
353722      ressalvas_ = [" ".join(x_.split()) for x_ in _re.findall(r"^\d\. (.+?)(?=\n\d\. |\n\n|\Z)", s8_, _re.M | _re.S)]
353723      s6_ = _v411_h0dn_secao(prereg_, 6)
353724      m6_ = _re.search(r"\*\*O que o teste n[ãa]o decide\.\*\*\n\n(.*?)(?=\n\n|\Z)", s6_, _re.S)
353725      nao_decide_itens_ = [x_.strip() for x_ in _re.findall(r"^- (.+)$", m6_.group(1) if m6_ else "", _re.M)]
353726      checks_ = [
353727          ("c1", c1_ok_), ("c2", c2_ok_), ("c3", c3_ok_), ("c4", c4_ok_), ("c5", c5_ok_), ("c6", c6_ok_), ("c7", c7_ok_), ("c8", c8_ok_), ("c9", c9_ok_), ("c10", c10_ok_), ("c11", c11_ok_), ("c12", c12_ok_),
353728          ("c13", c13_ok_), ("c14", c14_ok_), ("c15", c15_ok_), ("c16", c16_ok_)]
353729      checks_ = [{"id": k_, "descricao": c_["checagens"][k_], "ok": bool(v_)} for k_, v_ in checks_]
353730      values_ = {"beta": beta_, "K": K_, "log10K": logK_, "E_zstar": E_, "z_star": zs_, "Omega_m": Om_, "Omega_r": Or_, "lei_em_km_s_Mpc": km_,
353731                 "primario": {"modelo": c_["modelos"][0], "rotulo": "o primario, sob o modelo de erros publicado", "t": (est_r_.get("t") or [None])[0], "z_null": zn_[0], "z_tgl": zt_[0], "D": D_[0],
353732                              "p_unilateral": (0.5 * _m411.erfc(float(zn_[0]) / _m411.sqrt(2.0))) if finito_ else None, "ramo": v0_.get("ramo"), "outcome": v0_.get("outcome"), "cabeca_do_teste": v0_.get("cabeca")},
353733                 "cefeidas_livres": {"modelo": c_["modelos"][1], "rotulo": "LINHA AO LADO, NAO E VEREDITO (no mesmo item)", "t": (est_r_.get("t") or [None, None])[1], "z_null": zn_[1], "z_tgl": zt_[1], "D": D_[1],
353734                                     "ramo": v1_.get("ramo"), "outcome": v1_.get("outcome"), "cabeca": v1_.get("cabeca")},
353735                 "support_l2": est_r_.get("support_l2"), "support_max_abs": est_r_.get("support_max_abs"), "portao_1": p1r_, "estresse": res_.get("estresse"), "coerencia": res_.get("coerencia"),
353736                 "decomposicao_conferencias": (res_.get("decomposicao") or {}).get("conferencias"), "esperado_pelos_agregados": relato_, "atos": atos_, "n_pinados_do_pre_voo_conferidos": n_conf_,
353737                 "pinos": p1_, "c6_max_dif": {k_: v_[1] for k_, v_ in c6_num_.items()}, "c9_max_dif": {"estresse": c9_est_[1], "coerencia": c9_coe_[1], "decomposicao": c9_dec_[1]},
353738                 "c6_divergencias": {k_: v_[2][:3] for k_, v_ in c6_num_.items() if v_[2]}, "c9_divergencias": (c9_est_[2] + c9_coe_[2] + c9_dec_[2])[:6],
353739                 "a_emenda_as_claras": c11_, "guarda_de_finitude": {"z_finitos": finito_ is True, "controles_negativos_recusados": ctl12_, "a_funcao_pinada_com_nan_cairia_no_ramo": nan_calado_[2]},
353740                 "ressalvas_secao8": ressalvas_, "n_ressalvas": len(ressalvas_), "nao_decide_secao6_n_itens": len(nao_decide_itens_), "nao_decide_secao6_sha256": sha_(s6_.encode("utf-8")),
353741                 "excecao_p18_da_cabeca": exc16_, "gate_verdict": gate_, "escada": lad_.get("n_theorems_expected"), "p18_violacoes": p18_[:5], "frases_violacoes": fr_[:5], "tokens_no_texto": toks_,
353742                 "caminhos_tocados": sorted({str(p__) for p__ in (tocados_ or [])})[:40], "n_caminhos_tocados": len(set(tocados_ or [])), "sob_pasta_vedada": sob_vedada_,
353743                 "veredito_montado": veredito_, "integridade_modelos": integ_.get("model_names") if isinstance(integ_, dict) else None, "pre_registro_estado": c_["estado_do_pre_registro"],
353744                 "p2_ao_lado_da_v387": p2_, "c14_inclui_o_p2_da_v387": c14_p2_}
353745      return {"passed": all(x_["ok"] for x_ in checks_) and len(ressalvas_) == 7, "n_checks": len(checks_), "checks": checks_, "values": values_, "veredito": veredito_}
353746  
353747  
353748  _V411_H0DN_RECUSA = "TGL_H0DN_BG1_V411__REFUSED_%s__GATE_UNMOVED"
353749  
353750  
353751  def h0dn_bg1_v411(core):
353752      """v411 -- H0DN x BG1 ABERTO (D169; a ordem do operador de 12/11/2026, citada por data e sha16 48612e7f3c9004f2, nao transcrita): o resultado da abertura, RECALCULADO neste rito a
353753      partir dos bytes embutidos, lido no PONTO REAL do main, LOGO DEPOIS do bloco da v410. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Retrodicao sem ajuste, com emenda posterior a guarda;
353754      teste nao cego; provado e' validade, nao creditacao; o primario nunca aparece sem a linha das Cefeidas livres."""
353755      c_ = _V411_H0DN_CONTRACT; t_ = _V411_H0DN_TEXT
353756      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
353757      out_ = {"all_verified": False, "runtime_executed": False, "does_not_gate_core": True, "observed_vector_read": True, "opened_once": True, "estatuto": t_["estatuto"], "scope": t_["escopo"], "limites": t_["limites"],
353758              "diz": t_["diz"], "nao_diz": t_["nao_diz"], "o_que_o_teste_nao_decide": t_["nao_decide"], "ressalvas_da_gerencia": t_["ressalvas"], "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_,
353759              "lei": dict(c_["lei"]), "modelos": list(c_["modelos"]), "n_checks_esperadas": c_["n_checks"], "insumos_pinados": {k_: {"sha256": v_["sha256"], "bytes": v_["bytes"], "rel": v_["rel"]} for k_, v_ in c_["insumos"].items()},
353760              "citados_nao_embutidos": list(c_["citados"]), "contratos_de_registro_fora_da_escada": list(c_["contratos_de_registro_fora_da_escada"]), "p2_ao_lado_da_v387": None}
353761      out_.update(t_["extras"])
353762      if not beta_ok_:
353763          out_["verdict"] = _V411_H0DN_RECUSA % "BETA_IS_NOT_ALPHA_SQRT_E"
353764      else:
353765          try:
353766              tocados_, restaura_ = _v410_h0dn_vigia_arquivos()   # (o veto herdado, MEDIDO) todo caminho tocado pela mecanica e' registrado; a c1 recusa se tocar a pasta do Kimi
353767              try:
353768                  mec_ = v411_h0dn_mechanics(beta_rt_, core, c_, t_, None, None, tocados_)
353769              finally:
353770                  restaura_()
353771              v_ = mec_["values"]
353772              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=v_, all_verified=bool(mec_["passed"] and mec_["n_checks"] == c_["n_checks"]))
353773              out_["cabeca_do_teste"] = v_["primario"]["cabeca_do_teste"]
353774              out_["outcome"] = v_["primario"]["outcome"]
353775              out_["linha_ao_lado_cefeidas_livres"] = dict(v_["cefeidas_livres"])
353776              out_["ressalvas_secao8"] = list(v_["ressalvas_secao8"])
353777              out_["verdict"] = (mec_["veredito"] if out_["all_verified"] else _V411_H0DN_RECUSA % "MECHANICS_CHECK_FAILED")
353778              _r2_ = v_["primario"].get("ramo")   # (o P2 ao lado so' quando o registro passa e o ramo primario recalculado e' o do molde do veredito: o BRANCH_ do primario, lido do contrato)
353779              if out_["all_verified"] and _r2_ == c_["esperado_do_resultado"]["ramo_primario"] and ("BRANCH_%s__" % _r2_) in c_["veredito_meio_molde"].split("BESIDE_")[0]:
353780                  out_["p2_ao_lado_da_v387"] = dict(v_["p2_ao_lado_da_v387"])
353781          except Exception as e_:   # noqa: BLE001
353782              out_.update(runtime_executed=True, error=repr(e_)[:300])
353783              out_["verdict"] = _V411_H0DN_RECUSA % "RUNTIME_ERROR"
353784      core["h0dn_bg1_v411"] = out_
353785      return out_
353786  
353787  
353788  # ---- v411: o contrato, o texto e os insumos do registro (derivados dos arquivos pinados e do core da v410 selada), as fontes, as falas e os specs
353789  _V411_H0DN_CONTRACT = {'registro': 'h0dn_bg1_v411',
353790   'tag': 'TGL_H0DN_BG1_V411',
353791   'n_checks': 16,
353792   'checagens': {'c1': 'os pinos: cada insumo embutido tem o sha256 do pino correspondente de `PINOS_DE_PRODUCAO.json` (os 8 insumos e os 3 módulos de '
353793                       'código embutidos; o do executor só como texto), e o sha256 dos próprios pinos é o do contrato',
353794                 'c2': 'o pré-registro embutido tem o sha256 do pino, traz o estado `TEXTO_FINAL_PARA_SELAR__NADA_ABERTO` e cita o sha256 do literal '
353795                       'dos vereditos',
353796                 'c3': 'a ordem dos atos, lida dos recibos embutidos: push do pré-registro < início da abertura < push do resultado; o commit do '
353797                       'pré-voo é o do recibo da custódia; os 13 arquivos pinados do pré-voo conferem; a abertura teve código 0 e o sha256 da saída no '
353798                       'recibo é o do resultado embutido',
353799                 'c4': 'a integridade de desenho: `conferir_integridade` do módulo pinado passa sobre os insumos embutidos',
353800                 'c5': 'o portão 1 recalculado: reproduz o número local publicado pela colaboração (alvos lidos do README embutido pelo próprio '
353801                       'módulo) e a impressão digital',
353802                 'c6': 'o recálculo é o resultado da abertura: `t`, `z_null`, `z_tgl` dos dois modelos, a norma do suporte e `D_s0` a 1e-9; ramo, '
353803                       'desfecho e cabeça idênticos, nas duas linhas',
353804                 'c7': 'o primário: ramo 4, e a cabeça é a que o literal `RAMOS_V411.json` monta com n = parte inteira de Z contra o nulo (a checagem '
353805                       'monta a cabeça das partes do literal, por conta própria, e compara)',
353806                 'c8': 'a linha ao lado: Cefeidas livres no ramo 6; as duas linhas estão nos `values` e no veredito de máquina (os dois trechos '
353807                       '`PRIMARY_` e `BESIDE_FREE_CEPHEIDS_` presentes)',
353808                 'c9': 'os estresses e a coerência recalculados são os do resultado (a 1e-9): (i) τ estimado e os dois Z; (ii) as três âncoras; (iii) '
353809                       'B = 0,02 e 0,05; os oito pares de coerência',
353810                 'c10': 'a lei: K e log10 K recomputados de β em runtime, com os parâmetros do fundo lidos do BG1 embutido, iguais ao `logK` do '
353811                        'estimador S0 e ao K do registro da v410 (mesma tolerância da v410)',
353812                 'c11': 'a emenda às claras: (a) com os Z observados, a função CONGELADA da v410 (a do `um.py`), chamada com o vetor fora do suporte, '
353813                        'devolve o ramo 1 antigo: fica dito o desfecho que a regra antiga daria; (b) o literal da v411 só difere do da v410 pelas '
353814                        'inserções da marca (comparação de texto, por script); (c) nos vetores determinísticos da v410, com o portão 1 passando, a '
353815                        'função da v411 devolve os mesmos ramos 2 a 6 que a da v410',
353816                 'c12': 'a guarda de finitude: o invólucro do registro RECUSA Z não finito (controles negativos com NaN e infinito), sem tocar a '
353817                        'função pinada',
353818                 'c13': 'o esperado pelos agregados: o arquivo embutido tem o sha256 do contrato e o registro RELATA, linha a linha, o esperado e o '
353819                        'observado; é relato, não portão novo',
353820                 'c14': 'o veredito do gate IDÊNTICO ao da v410 (frozen)',
353821                 'c15': 'a escada exata, a da v410 (`external_ladder.n_theorems_expected` lido do core da base)',
353822                 'c16': 'as duas guardas de texto (P18 e frases) limpas sobre o texto do registro, com as regras novas da seção 4'},
353823   'mecanica': 'v411_h0dn_mechanics',
353824   'veredito_ok_prefixo': 'TGL_H0DN_BG1_V411__OPENED_ONCE_AFTER_PUBLIC_PREREGISTRATION__RECOMPUTED_IN_THE_RITE_FROM_PINNED_BYTES__',
353825   'veredito_meio_molde': 'PRIMARY_UNDER_THE_PUBLISHED_MODEL_<n>SIGMA_AGAINST_THE_NULL__<faixa de |Z contra K| lida do '
353826                          'literal>__BRANCH_4__BESIDE_FREE_CEPHEIDS_BELOW_5SIGMA__BRANCH_6__POST_GUARD_AMENDMENT__RETRODICTION_NOT_BLIND__ZERO_FREE_PARAMETERS__OUTCOME_NOT_FALSIFIED__PROVED_IS_VALIDITY_NOT_CREDITATION',
353827   'veredito_sufixo': '__GATE_UNMOVED',
353828   'veredito_recusa': 'TGL_H0DN_BG1_V411__REFUSED_%s__GATE_UNMOVED',
353829   'marcador_da_faixa': '<faixa de |Z contra K| lida do literal>',
353830   'prefixo_da_faixa': 'K_LAW_',
353831   'insumos': {'network.npz': {'sha256': '3dd073c3a74abf34ef3d80368456a2698e8405a52417057149a35a8a5a5a6832',
353832                               'bytes': 242793,
353833                               'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\network\\network.npz',
353834                               'papel': 'rede',
353835                               'reuso_v410': False},
353836               'estimator_frozen.npz': {'sha256': '059ef7b6f2c671406058fdb6e647c011851e5761da91784b4ce213e9abbe07b8',
353837                                        'bytes': 84677,
353838                                        'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\estimator_frozen.npz',
353839                                        'papel': 'congelado (reuso v410)',
353840                                        'reuso_v410': True},
353841               'estimador_s0_v411.npz': {'sha256': '6cc9a23c4aa7b9ffe4d925273d044ac007d3646506bc5d3d80160e1ee839a617',
353842                                         'bytes': 97563,
353843                                         'rel': 'h0dn_bg1_v411_emenda_11nov\\artefatos\\estimador_s0_v411.npz',
353844                                         'papel': 's0',
353845                                         'reuso_v410': False},
353846               'BG1.json': {'sha256': '87b475a05700ddc2074217761502e239d6f33b1ad74ff5a763e1b577b724f6ca',
353847                            'bytes': 13463,
353848                            'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\background\\BG1.json',
353849                            'papel': 'bg (reuso v410)',
353850                            'reuso_v410': True},
353851               'README.md': {'sha256': '42430070c8fcc86ec1cbaaa13724c57aa9c6c9e79ce235451d91ff08e439b899',
353852                             'bytes': 5896,
353853                             'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\network\\upstream\\h0_constrainer\\README.md',
353854                             'papel': 'readme da colaboração (alvos)',
353855                             'reuso_v410': False},
353856               'RAMOS_V411.json': {'sha256': '47624a41242869708b61ccbd4fc55d6af186846da1eec81661ccf12013cf4c43',
353857                                   'bytes': 1212,
353858                                   'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\RAMOS_V411.json',
353859                                   'papel': 'literal dos vereditos',
353860                                   'reuso_v410': False},
353861               'EMENDA_E_PRE_REGISTRO_V411.md': {'sha256': '06af740a8812a622a6bc0c7fbd252f4d824c1428c7b0c62e313ccd3ae75199c8',
353862                                                 'bytes': 35322,
353863                                                 'rel': 'h0dn_bg1_v411_emenda_11nov\\EMENDA_E_PRE_REGISTRO_V411.md',
353864                                                 'papel': 'pré-registro (texto final)',
353865                                                 'reuso_v410': False},
353866               'vetor_y255.npz': {'sha256': '536b07e222e57732dc1075880038d73845e61b0c53eadf9880041576141ff131',
353867                                  'bytes': 2318,
353868                                  'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\vetor_y255.npz',
353869                                  'papel': 'vetor',
353870                                  'reuso_v410': False},
353871               'estimator_v411.py': {'sha256': 'af3908441a4f0a8d38a77b1ac836bc6ee47ac07f3b6f77cb9ef8305f64682333',
353872                                     'bytes': 5493,
353873                                     'rel': 'h0dn_bg1_v411_emenda_11nov\\codigo\\estimator_v411.py',
353874                                     'papel': 'código: estimador',
353875                                     'reuso_v410': False},
353876               'veredito_v411.py': {'sha256': '4a33389a01067e80f2675e19529a0e2017b37e1c52064cfb2e4277b097a730e1',
353877                                    'bytes': 2818,
353878                                    'rel': 'h0dn_bg1_v411_emenda_11nov\\codigo\\veredito_v411.py',
353879                                    'papel': 'código: veredito',
353880                                    'reuso_v410': False},
353881               'abertura_v411.py': {'sha256': '287c61b08793ac633042ccf76fa3a53e06d25bb75bdbfa8b0ae1666436dbc693',
353882                                    'bytes': 33363,
353883                                    'rel': 'h0dn_bg1_v411_emenda_11nov\\codigo\\abertura_v411.py',
353884                                    'papel': 'código: abertura',
353885                                    'reuso_v410': False},
353886               'PINOS_DE_PRODUCAO.json': {'sha256': '95adfeea37e1c8f6100876082c1f3e021b3eb2f67f44fecaf403302ab66d9c9d',
353887                                          'bytes': 3162,
353888                                          'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\PINOS_DE_PRODUCAO.json',
353889                                          'papel': 'pinos de produção',
353890                                          'reuso_v410': False},
353891               'RESULTADO_DA_ABERTURA_V411.json': {'sha256': '573fbf87db2ccfe836e7672a3fd6b3bfc98d9fcb4d2ebce1d7cdb30d42abfbed',
353892                                                   'bytes': 51049,
353893                                                   'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\RESULTADO_DA_ABERTURA_V411.json',
353894                                                   'papel': 'resultado da abertura',
353895                                                   'reuso_v410': False},
353896               'PRE_VOO_DA_ABERTURA_V411.json': {'sha256': '3764f934cb1b0189516913a38b9cd7bb4d0d7c37a8c974f2b13d5661b1ac5087',
353897                                                 'bytes': 4515,
353898                                                 'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\PRE_VOO_DA_ABERTURA_V411.json',
353899                                                 'papel': 'pré-voo da abertura',
353900                                                 'reuso_v410': False},
353901               'RECIBO_DA_ABERTURA_V411.json': {'sha256': '57cc9a76ea83c40a52b2df1a8f4cc7c56eb226b2993441f17fe8ece9ec8ed2b9',
353902                                                'bytes': 1696,
353903                                                'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\RECIBO_DA_ABERTURA_V411.json',
353904                                                'papel': 'recibo da abertura',
353905                                                'reuso_v410': False},
353906               'ESPERADO_PELOS_AGREGADOS.json': {'sha256': '47302eec3c17752dc3e54dca1f5a28c26abe1d7eb250c6fd33cd167fbc62b872',
353907                                                 'bytes': 2840,
353908                                                 'rel': 'h0dn_bg1_v411_emenda_11nov\\artefatos\\ESPERADO_PELOS_AGREGADOS.json',
353909                                                 'papel': 'esperado pelos agregados',
353910                                                 'reuso_v410': False},
353911               'RECIBO_PUBLICACAO_20261112_074508.json': {'sha256': '78c0612a57f8c3c91cc53e13a6c8020eb5915a1dbfba5ab71d016c171930e938',
353912                                                          'bytes': 5541,
353913                                                          'rel': 'pre_registro_h0dn_publicacao_12nov\\RECIBO_PUBLICACAO_20261112_074508.json',
353914                                                          'papel': 'recibo da publicação do pré-registro (custódia)',
353915                                                          'reuso_v410': False},
353916               'RECIBO_PUBLICACAO_RESULTADO_20261112_075315.json': {'sha256': 'cc83f866896a32a956d87133ab4c2111ce56c4b4c0923990f082c64b84c60eb7',
353917                                                                    'bytes': 5685,
353918                                                                    'rel': 'pre_registro_h0dn_publicacao_12nov\\RECIBO_PUBLICACAO_RESULTADO_20261112_075315.json',
353919                                                                    'papel': 'recibo da publicação do resultado (custódia)',
353920                                                                    'reuso_v410': False}},
353921   'nomes': {'pinos': 'PINOS_DE_PRODUCAO.json',
353922             'resultado': 'RESULTADO_DA_ABERTURA_V411.json',
353923             'pre_registro': 'EMENDA_E_PRE_REGISTRO_V411.md',
353924             'rede': 'network.npz',
353925             'congelado': 'estimator_frozen.npz',
353926             's0': 'estimador_s0_v411.npz',
353927             'bg': 'BG1.json',
353928             'readme': 'README.md',
353929             'ramos': 'RAMOS_V411.json',
353930             'vetor': 'vetor_y255.npz',
353931             'recibo_publicacao': 'RECIBO_PUBLICACAO_20261112_074508.json',
353932             'recibo_publicacao_resultado': 'RECIBO_PUBLICACAO_RESULTADO_20261112_075315.json',
353933             'pre_voo': 'PRE_VOO_DA_ABERTURA_V411.json',
353934             'recibo_abertura': 'RECIBO_DA_ABERTURA_V411.json',
353935             'esperado': 'ESPERADO_PELOS_AGREGADOS.json'},
353936   'pinos_por_campo': {'rede': 'network.npz',
353937                       'congelado': 'estimator_frozen.npz',
353938                       's0': 'estimador_s0_v411.npz',
353939                       'bg': 'BG1.json',
353940                       'readme': 'README.md',
353941                       'ramos': 'RAMOS_V411.json',
353942                       'pre_registro': 'EMENDA_E_PRE_REGISTRO_V411.md',
353943                       'vetor': 'vetor_y255.npz'},
353944   'ordem_dos_modulos': ['estimator_v411.py', 'veredito_v411.py', 'abertura_v411.py'],
353945   'executor': {'nome': 'executar_abertura_v411.py',
353946                'sha256': '2e5837a7a3794dadefdc6ea812d6da0232e1f18cbc3c8e5a0d890ea48edc8655',
353947                'bytes': 9575,
353948                'so_como_texto': True},
353949   'citados': [{'rel': 'codigo\\executar_abertura_v411.py',
353950                'nome': 'executar_abertura_v411.py',
353951                'sha256': '2e5837a7a3794dadefdc6ea812d6da0232e1f18cbc3c8e5a0d890ea48edc8655',
353952                'bytes': 9575},
353953               {'rel': 'artefatos\\DIFF_veredito_v410_para_v411.txt',
353954                'nome': 'DIFF_veredito_v410_para_v411.txt',
353955                'sha256': 'a3025a1d3e6071d30850baa4304060ef439c9e90a4323568bfd00e9b8ce74580',
353956                'bytes': 1962},
353957               {'rel': 'artefatos\\PINOS.json',
353958                'nome': 'PINOS.json',
353959                'sha256': '793fd06b196e69447a9afe9b2e8c54e9f61ca7cb0def6905acb62f8284ca8cd9',
353960                'bytes': 3080},
353961               {'rel': 'MANIFESTO_DA_PUBLICACAO_12nov.json',
353962                'nome': 'MANIFESTO_DA_PUBLICACAO_12nov.json',
353963                'sha256': '1c91af10c8795057c535a1a686997e15422ec5f99179cc453090804fa2aecb43',
353964                'bytes': 19269},
353965               {'rel': 'MANIFESTO_DA_PUBLICACAO_DO_RESULTADO_12nov.json',
353966                'nome': 'MANIFESTO_DA_PUBLICACAO_DO_RESULTADO_12nov.json',
353967                'sha256': '6c1d2d918f928478a0030c9699204e2984a49e38d0f7caa31e3dd22754b25327',
353968                'bytes': 2170},
353969               {'rel': 'h0dn_bg1_v410_09nov\\DESENHO_RATIFICADO_H0DN_11nov.md',
353970                'nome': 'DESENHO_RATIFICADO_H0DN_11nov.md',
353971                'sha256': 'c62858c238efea54fdbabe38e3983a8ac4415bf3070d5238b48223996bf1f6d4',
353972                'bytes': 5231},
353973               {'rel': 'h0dn_bg1_v410_09nov\\ACHADO_DA_GERENCIA_SUPORTE_E_GUARDA_11nov.md',
353974                'nome': 'ACHADO_DA_GERENCIA_SUPORTE_E_GUARDA_11nov.md',
353975                'sha256': '0ad5b0286fe56dce1c76a0e3febab96f91cc38146e90a3dc6e4e26a15d86808b',
353976                'bytes': 11965}],
353977   'pasta_vedada': 'C:\\IALD\\Central de Patentes\\work\\h0dn_bg1_v410_09nov\\kimi',
353978   'estado_do_pre_registro': 'TEXTO_FINAL_PARA_SELAR__NADA_ABERTO',
353979   'n_pinados_do_pre_voo': 13,
353980   'convencao_do_vetor': 'raw_MAS',
353981   'fala_da_ordem_de_abrir': {'quando': '12/11/2026',
353982                              'sha256': '48612e7f3c9004f25fad75df9324b667e7d808bae4db8333b5f9ca1f0363b796',
353983                              'bytes': 89,
353984                              'papel': 'a ORDEM DE ABRIR e a ordem da v411 (D169)',
353985                              'autor': 'operador'},
353986   'modelos': ['published_baseline', 'free_cepheid_host_differential_bias'],
353987   'ancoras': ['N4258', 'LMC', 'MW'],
353988   'grade_B': [0.02, 0.05],
353989   'n_pares_de_coerencia': 8,
353990   'esperado_do_resultado': {'ramo_primario': 4,
353991                             'ramo_cefeidas_livres': 6,
353992                             'de': 'o resultado da abertura embutido (sha256 573fbf87db2ccfe836e7672a3fd6b3bfc98d9fcb4d2ebce1d7cdb30d42abfbed)'},
353993   'marcas_da_emenda': ['__POST_GUARD_AMENDMENT_V411__RETRODICTION_NOT_BLIND', '__UNDER_THE_PUBLISHED_MODEL'],
353994   'tolerancias': {'recalculo': 1e-09, 'K': 1e-12},
353995   'lei': {'form': 'K=E(z_star)^(2 beta/3)',
353996           'beta_rule': 'ALPHA_FINE_CODATA_2018 * sqrt(e), em runtime (nunca literal; _v398_beta)',
353997           'parametros_do_fundo_de': 'frozen_Omega_m, frozen_Omega_r e z_star do BG1 embutido'},
353998   'baseline': {'version': 'v410',
353999                'gate_verdict': 'TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE',
354000                'escada': 35449,
354001                'um_py_sha256': '5d9497a721c3589ed10309178fcfb72d662844d80c13a667c417c886931f8450',
354002                'K_do_registro_v410': 1.0838071748529643,
354003                'log10K_do_registro_v410': 0.03495202173518074},
354004   'tokens_proibidos_partes': [['P_EQUAL', 'S_NP'],
354005                               ['TURING_SO', 'LVED'],
354006                               ['CLAY_SO', 'LVED'],
354007                               ['MILLEN', 'NIUM'],
354008                               ['IALD_SO', 'LVES'],
354009                               ['POLYNOMIAL_TU', 'RING'],
354010                               ['CONFI', 'RMED'],
354011                               ['PROVE', 'D_BY']],
354012   'contratos_de_registro_fora_da_escada': ['_V411_H0DN_CONTRACT'],
354013   'decisoes': {'D159': '(11/11) o desenho ratificado: primário = o modelo de erros publicado; Cefeidas livres ao lado, sempre; portão de 90 % de '
354014                        'poder de desenho; os 13 fora.',
354015                'D162': '(11/11) a emenda: o ramo (1) deixa de recusar o vetor fora do suporte e passa a ser “o portão 1 falhou”.',
354016                'D167': 'o pacote revisto por leitor distinto.',
354017                'D168': '(12/11) a marca ratificada (`__POST_GUARD_AMENDMENT_V411__RETRODICTION_NOT_BLIND` nos seis ramos; '
354018                        '`__UNDER_THE_PUBLISHED_MODEL` só na leitura do 5σ), o texto final e os pinos de produção.',
354019                'D169': '(12/11) a ordem de abrir, a publicação do pré-registro, a abertura (uma vez) e o resultado.',
354020                'D170': '(12/11) a ordem do topo: o resultado no README e no topo do resumo do artigo, com P = nP.',
354021                'D171': '(12/11) o acordo com a custódia, em `ACORDO_COM_A_CUSTODIA_v411_12nov.md` (sha16 `5ea2b436f67521ce` neste registro; vale como '
354022                        'ao lado das seções 5.3 e 6).',
354023                'D172': '(12/11) o operador ratificou a fórmula do topo nos três tamanhos e ordenou a leitura com o acervo.',
354024                'D173': '(12/11) o operador ratificou a redação do acréscimo, com os três pontos ditos pela gerência: nenhuma falsificada, com as '
354025                        'categorias do livro; a palavra de selar fica na fala do autor citada; o teste anterior entra com a regra do 4,44 e sem valer '
354026                        'como evidência independente.',
354027                'D181': '(12/11) ordem do operador: conversa entre os autores não se transcreve no programa nem no artigo; cita-se só por data e '
354028                        'sha256. As 11 falas de 11 e 12/11 deixam de ser embutidas e passam a citadas; o item da fala do autor sai do quadro do topo; '
354029                        'a linha da versão na saída do rito cita a ordem de abrir por data e sha16. Vale para o que a v411 escreve de novo; o texto '
354030                        'selado das versões anteriores não é reescrito.'},
354031   'erratas': [{'id': 'E41',
354032                'texto': 'errata da gerência c1, em nome próprio: o docstring de `veredito_h0dn_v411` (módulo pinado) ainda põe a centragem dentro do '
354033                         'primeiro portão; o código de `abrir` a trata como conferência interna (recusa de integridade). Vale o texto do pré-registro '
354034                         'e o código; o módulo pinado não é tocado.',
354035                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411 secao 4)',
354036                'ao_lado_de': "o docstring de veredito_h0dn_v411 (modulo pinado codigo\\veredito_v411.py; nao e' tocado)"},
354037               {'id': 'E42',
354038                'texto': 'errata da gerência c1, em nome próprio (A1 da revisão da v410): o colchete “[REAL o limiar de um pixel; INPUT/dicionário a '
354039                         'leitura do operador]” ficou em duas linhas da v410 contra a regra do nome (D122, D123); lê-se “definição e nome do '
354040                         'operador”. O texto selado da v410 não é reescrito; a errata vai ao lado.',
354041                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411 secao 4)',
354042                'ao_lado_de': 'o colchete das duas linhas da v410 (texto selado nao reescrito)'},
354043               {'id': 'E43',
354044                'texto': 'errata da gerência c1, em nome próprio (as seis aberturas da seção da Escala, no texto selado da v410): onde as seis '
354045                         'aberturas identificam o operador contra a regra do nome (D122, D123), lê-se “por definição e nome do operador”; o texto '
354046                         'selado da v410 não é reescrito e o artigo regenerado não diverge do registro selado; a errata vai ao lado.',
354047                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411, AO LADO de 12/11/2026)',
354048                'ao_lado_de': 'as seis aberturas da secao da Escala no texto selado da v410 (nao trocadas na renderizacao; o artigo nao diverge do '
354049                              'registro selado)'},
354050               {'id': 'E44',
354051                'texto': 'errata da gerência c1, em nome próprio (a seção “O teste pré-registrado da razão de Hubble com a rede de distâncias (H0DN × '
354052                         'BG1)”, texto selado da v410 que o artigo da v411 traz igual): a seção descreve o estado da v410, de 09 a 11/11/2026. Onde '
354053                         'ela diz “esta versão”, “nesta versão” e “hoje”, lê-se a v410. Onde diz que nenhum dado observado é lido, que o um.py não lê '
354054                         'esse vetor e que a abertura é de versão futura, lê-se: assim era na v410; a versão futura é a v411, em que o vetor está '
354055                         'embutido e o resultado é recalculado no rito. Onde trata o vetor fora do suporte como parede de montagem do dado, leia-se: é '
354056                         'propriedade do modelo de erros publicado (o achado da gerência de 11/11 e a emenda, D162); não é erro de montagem. Onde '
354057                         'condiciona a abertura a uma certificação prévia, às cegas, sob a covariância física, lê-se: a condição foi substituída em '
354058                         '11/11 pelo desenho ratificado (D159), com o primário no modelo de erros publicado e o portão de 90 % de poder de desenho; a '
354059                         'certificação não existiu e o teste aberto não é cego (ressalvas 1, 4 e 6). E onde textos de versões anteriores (o parágrafo '
354060                         '“O que não se declara”, da v392, e a cadeia de máquina do registro estatuto_da_prova_v391) dizem que β na natureza a 5σ '
354061                         'aguarda instrumento, vale o ao lado da v411 no estatuto da prova. O texto selado não é reescrito; a errata vai ao lado.',
354062                'texto_en': 'erratum of management c1, in its own name (the section “The pre-registered Hubble-ratio test with the distance network '
354063                            '(H0DN × BG1)”, sealed text of v410 that the v411 article carries unchanged): the section describes the state of v410, '
354064                            'from 9 to 11 Nov 2026. Where it says “this version”, “in this version” and “today”, read v410. Where it says that no '
354065                            'observed data are read, that um.py does not read that vector and that the opening belongs to a future version, read: so '
354066                            'it was in v410; the future version is v411, in which the vector is embedded and the result is recomputed in the rite. '
354067                            'Where it treats the vector outside the support as an assembly wall of the data, read instead: it is a property of the '
354068                            'published error model (the management finding of 11 Nov and the amendment, D162); it is not an assembly error. Where it '
354069                            'makes the opening conditional on a prior certification, blind, under the physical covariance, read: that condition was '
354070                            'replaced on 11 Nov by the ratified design (D159), with the primary under the published error model and the 90% '
354071                            'design-power gate; the certification did not exist and the opened test is not blind (reservations 1, 4 and 6). And where '
354072                            'texts of earlier versions (the paragraph “What is not declared”, from v392, and the machine string of the record '
354073                            'estatuto_da_prova_v391) say that β in nature at 5σ awaits instruments, the v411 note beside the statute of the proof '
354074                            'holds. The sealed text is not rewritten; the erratum goes beside it.',
354075                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411, AO LADO de 12/11/2026, noite)',
354076                'ao_lado_de': 'a secao da v410 sobre o teste pre-registrado da razao de Hubble (H0DN x BG1), que o artigo da v411 traz igual, e os '
354077                              "dois trechos antigos sobre beta a 5 sigma (o paragrafo 'O que nao se declara', da v392, e a cadeia de maquina do "
354078                              "registro estatuto_da_prova_v391); o texto selado nao e' reescrito"}],
354079   'falas': [{'quando': '11/11/2026',
354080              'sha256': '3267a0809a86feabaa20f41ba64be2ca1b637e26455bb48c186efa2acc4b401a',
354081              'papel': 'a pergunta que reabre o teste em 11/11',
354082              'autor': 'operador'},
354083             {'quando': '11/11/2026',
354084              'sha256': '63b4bb056e4923a9a490009fa55cf41fd619eb7909868e47d657bd4d123ab7c9',
354085              'papel': 'ratifica o desenho do teste (D159)',
354086              'autor': 'operador'},
354087             {'quando': '11/11/2026',
354088              'sha256': '0e63ccd0cdc03fb3f20af83ed83b33fbc519b5dc00f1f3b8a643b39105db0de3',
354089              'papel': 'manda avançar',
354090              'autor': 'operador'},
354091             {'quando': '11/11/2026',
354092              'sha256': '36a95f2e5c958f875224f085397a5720a14236d220b08b34c9f2ffd9d64ffa11',
354093              'papel': 'a EMENDA da regra (D162) e a regra das tentativas',
354094              'autor': 'operador'},
354095             {'quando': '11/11/2026',
354096              'sha256': '132448426284a6843f1b53c75ab7e4b9b2033f09c5565cfabb217648e51f955d',
354097              'papel': 'ratifica a precisão das tentativas e o portão dos quatro números',
354098              'autor': 'operador'},
354099             {'quando': '11/11/2026',
354100              'sha256': 'cd710b0519b22965871041cd6892c8b38ea83e3210493559d7119aa2d47cc11d',
354101              'papel': 'a forma de selar: publicar antes, abrir uma vez',
354102              'autor': 'operador'},
354103             {'quando': '12/11/2026',
354104              'sha256': 'c217c704da952200421c41c759bea35bd314ce956bc592d2223401e0b8606a2a',
354105              'papel': 'ratifica a marca da emenda (D168)',
354106              'autor': 'operador'},
354107             {'quando': '12/11/2026',
````
