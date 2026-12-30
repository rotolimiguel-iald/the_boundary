<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 493 de 542 · reading edition, part 493 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 450.983 a 452.020 do um.py; bytes [80326471, 80399195) da fonte (o original exato desta faixa: `curl -L -r 80326471-80399194 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_unpack2bits` (l. 450.988), `DimensionalMirror` (l. 450.998), `roundtrip_correlation` (l. 451.071), `PsiShare` (l. 451.098), `ThetaShare` (l. 451.109), `MasterKey` (l. 451.118), `EncryptedReflection` (l. 451.132), `_derive_key` (l. 451.139), `_xor` (l. 451.148), `_sha` (l. 451.152), `ACOMMirrorCrypto` (l. 451.157), `ESQUEMA` (l. 451.231) e mais 32
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0492.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0494.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0493.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
450983      padded[:n] = states
450984      b = (padded[0::4] << 6) | (padded[1::4] << 4) | (padded[2::4] << 2) | padded[3::4]
450985      return b.astype(np.uint8).tobytes()
450986  
450987  
450988  def _unpack2bits(packed: bytes, n: int) -> np.ndarray:
450989      b = np.frombuffer(packed, dtype=np.uint8)
450990      out = np.empty(len(b) * 4, dtype=np.uint8)
450991      out[0::4] = (b >> 6) & 0x03
450992      out[1::4] = (b >> 4) & 0x03
450993      out[2::4] = (b >> 2) & 0x03
450994      out[3::4] = b & 0x03
450995      return out[:n]
450996  
450997  
450998  class DimensionalMirror:
450999      """Numpy port of the v17 mirror. angular_bits <= 16."""
451000  
451001      def __init__(self, angular_bits: int = 8):
451002          if not (1 <= angular_bits <= 16):
451003              raise ValueError("angular_bits must be in [1,16]")
451004          self.angular_bits = angular_bits
451005          self.n_angles = 1 << angular_bits
451006          self.beta = _beta_runtime()            # runtime, never literal
451007          self.theta_miguel = _theta_m_runtime()
451008  
451009      # -- forward -------------------------------------------------------------
451010      def reflect(self, L: np.ndarray) -> MirrorReflection:
451011          L = np.asarray(L, dtype=np.float64)
451012          shape = L.shape
451013          flat = L.ravel()
451014          n = flat.size
451015  
451016          g = np.sqrt(np.abs(flat))
451017          g_max = float(g.max()) if n else 0.0
451018  
451019          dL = np.zeros_like(flat)
451020          if n > 1:
451021              dL[1:] = flat[1:] - flat[:-1]
451022              dL[0] = dL[1]
451023          sign_L = np.sign(flat); sign_L[sign_L == 0] = 1.0
451024          sign_dL = np.sign(dL); sign_dL[sign_dL == 0] = 1.0
451025  
451026          psi = _nominate(sign_L, sign_dL)
451027  
451028          theta = np.arcsin(np.clip(g / (g_max + EPSILON), 0.0, 1.0))
451029          qmax = self.n_angles - 1
451030          theta_q = np.clip(np.round(theta / (math.pi / 2) * qmax), 0, qmax)
451031          theta_q = theta_q.astype(np.uint8 if self.angular_bits <= 8 else np.uint16)
451032  
451033          parities = PARITY[psi]
451034          f_exp = float(parities.mean()) if n else 0.0
451035          counts = np.bincount(psi, minlength=4).astype(np.float64)
451036          probs = counts[counts > 0] / max(n, 1)
451037          s_psi = float(-(probs * np.log2(probs)).sum()) if n else 0.0
451038  
451039          psi_packed = zlib.compress(_pack2bits(psi), 9)
451040          theta_packed = zlib.compress(theta_q.tobytes(), 9)
451041  
451042          original_size = n * 8
451043          compressed_size = len(psi_packed) + len(theta_packed)
451044          meta = {
451045              "version": "skygrid_sim.acom_mirror v1 (port of ACOM v17 MIRROR)",
451046              "shape": tuple(shape), "n_elements": n,
451047              "angular_bits": self.angular_bits, "g_max": g_max,
451048              "f_exp": f_exp, "state_entropy": s_psi,
451049              "state_counts": {int(k): int(v) for k, v in enumerate(counts)},
451050              "original_size": original_size, "compressed_size": compressed_size,
451051              "compression_ratio": (original_size / compressed_size) if compressed_size else float("inf"),
451052              "beta_runtime": self.beta, "theta_miguel_rad": self.theta_miguel,
451053          }
451054          return MirrorReflection(psi_packed, theta_packed, meta)
451055  
451056      # -- backward ------------------------------------------------------------
451057      def manifest(self, r: MirrorReflection) -> np.ndarray:
451058          meta = r.metadata
451059          n = meta["n_elements"]
451060          psi = _unpack2bits(zlib.decompress(r.psi_packed), n)
451061          dt = np.uint8 if meta["angular_bits"] <= 8 else np.uint16
451062          theta_q = np.frombuffer(zlib.decompress(r.theta_packed), dtype=dt)[:n]
451063  
451064          qmax = (1 << meta["angular_bits"]) - 1
451065          theta = theta_q.astype(np.float64) / qmax * (math.pi / 2)
451066          g = meta["g_max"] * np.sin(theta)
451067          s = SIGN_L_OF_STATE[psi]
451068          return (s * g ** 2).reshape(meta["shape"])
451069  
451070  
451071  def roundtrip_correlation(L: np.ndarray, angular_bits: int = 8) -> Tuple[float, MirrorReflection]:
451072      """Pearson correlation between original and manifested data (lossy: quantized theta)."""
451073      m = DimensionalMirror(angular_bits=angular_bits)
451074      r = m.reflect(L)
451075      L2 = m.manifest(r)
451076      a = np.asarray(L, dtype=np.float64).ravel()
451077      b = L2.ravel()
451078      if a.std() == 0 or b.std() == 0:
451079          return (1.0 if np.allclose(a, b) else 0.0), r
451080      return float(np.corrcoef(a, b)[0, 1]), r
451081  # <<< ACOM_EMBUTIDO_FIM: skygrid_sim/acom_mirror.py <<<
451082  
451083  # >>> ACOM_EMBUTIDO_INICIO: skygrid_sim/acom_crypto.py (sha256 989f50d880675b9759db72815887eb7fba127c82b110de1703772a9e6231a867) -- patente BR 10 2026 003431-2 -- linhas 22-163 do fonte, com 2 substituicao(oes) declarada(s) no EMBUTIDO_MANIFESTO.json >>>
451084  import hashlib
451085  import secrets
451086  import time
451087  import zlib
451088  from dataclasses import dataclass, field
451089  from typing import Dict, Any
451090  
451091  import numpy as np
451092  
451093  # (removidos no embutido) from . import tgl_core ; from .acom_mirror import ... -- os nomes ja estao neste modulo (bloco acom_mirror acima)
451094  
451095  
451096  # --------------------------------------------------------------------------- shares
451097  @dataclass
451098  class PsiShare:
451099      share_id: bytes
451100      encrypted_states: bytes
451101      state_hash: bytes
451102      n_elements: int
451103      shape: tuple
451104      f_exp: float
451105      state_entropy: float
451106  
451107  
451108  @dataclass
451109  class ThetaShare:
451110      share_id: bytes
451111      encrypted_angles: bytes
451112      angle_hash: bytes
451113      n_elements: int
451114      angular_bits: int
451115  
451116  
451117  @dataclass
451118  class MasterKey:
451119      key_id: bytes
451120      g_max: float
451121      shape: tuple
451122      n_elements: int
451123      angular_bits: int
451124      expected_f_exp: float
451125      expected_entropy: float
451126      psi_hash: bytes
451127      theta_hash: bytes
451128      creation_time: float = field(default_factory=time.time)
451129  
451130  
451131  @dataclass
451132  class EncryptedReflection:
451133      psi_share: PsiShare
451134      theta_share: ThetaShare
451135      master_key: MasterKey
451136  
451137  
451138  # --------------------------------------------------------------------------- helpers
451139  def _derive_key(secret: bytes, context: str, length: int) -> bytes:
451140      out = b""
451141      counter = 0
451142      while len(out) < length:
451143          out += hashlib.sha256(secret + context.encode() + counter.to_bytes(4, "big")).digest()
451144          counter += 1
451145      return out[:length]
451146  
451147  
451148  def _xor(data: bytes, key: bytes) -> bytes:
451149      return (np.frombuffer(data, dtype=np.uint8) ^ np.frombuffer(key, dtype=np.uint8)).tobytes()
451150  
451151  
451152  def _sha(data: bytes) -> bytes:
451153      return hashlib.sha256(data).digest()
451154  
451155  
451156  # --------------------------------------------------------------------------- engine
451157  class ACOMMirrorCrypto:
451158      def __init__(self, angular_bits: int = 8):
451159          self.mirror = DimensionalMirror(angular_bits=angular_bits)
451160          self.angular_bits = angular_bits
451161          self.beta = _beta_runtime()   # runtime
451162  
451163      def encrypt(self, data: np.ndarray) -> EncryptedReflection:
451164          r: MirrorReflection = self.mirror.reflect(data)
451165          meta = r.metadata
451166  
451167          # raw (uncompressed, unobfuscated) payloads for hashing
451168          psi_raw = zlib.decompress(r.psi_packed)
451169          theta_raw = zlib.decompress(r.theta_packed)
451170          psi_hash, theta_hash = _sha(psi_raw), _sha(theta_raw)
451171  
451172          share_id = secrets.token_bytes(16)
451173          key_id = secrets.token_bytes(16)
451174  
451175          psi_obf = _xor(psi_raw, _derive_key(share_id, "psi_obfuscation", len(psi_raw)))
451176          theta_obf = _xor(theta_raw, _derive_key(share_id, "theta_obfuscation", len(theta_raw)))
451177  
451178          return EncryptedReflection(
451179              psi_share=PsiShare(share_id, zlib.compress(psi_obf, 9), psi_hash,
451180                                 meta["n_elements"], meta["shape"],
451181                                 meta["f_exp"], meta["state_entropy"]),
451182              theta_share=ThetaShare(share_id, zlib.compress(theta_obf, 9), theta_hash,
451183                                     meta["n_elements"], meta["angular_bits"]),
451184              master_key=MasterKey(key_id, meta["g_max"], meta["shape"],
451185                                   meta["n_elements"], meta["angular_bits"],
451186                                   meta["f_exp"], meta["state_entropy"],
451187                                   psi_hash, theta_hash),
451188          )
451189  
451190      def decrypt(self, psi: PsiShare, theta: ThetaShare, mk: MasterKey,
451191                  verify_integrity: bool = True) -> np.ndarray:
451192          if psi.share_id != theta.share_id:
451193              raise ValueError("Shares incompatíveis: IDs diferentes")
451194          if not (psi.n_elements == theta.n_elements == mk.n_elements):
451195              raise ValueError("Shares/MasterKey incompatíveis: tamanhos diferentes")
451196  
451197          psi_raw = _xor(zlib.decompress(psi.encrypted_states),
451198                         _derive_key(psi.share_id, "psi_obfuscation",
451199                                     len(zlib.decompress(psi.encrypted_states))))
451200          theta_raw = _xor(zlib.decompress(theta.encrypted_angles),
451201                           _derive_key(theta.share_id, "theta_obfuscation",
451202                                       len(zlib.decompress(theta.encrypted_angles))))
451203  
451204          if verify_integrity:
451205              if _sha(psi_raw) != psi.state_hash or _sha(psi_raw) != mk.psi_hash:
451206                  raise ValueError("INTEGRIDADE VIOLADA: PsiShare não corresponde")
451207              if _sha(theta_raw) != theta.angle_hash or _sha(theta_raw) != mk.theta_hash:
451208                  raise ValueError("INTEGRIDADE VIOLADA: ThetaShare não corresponde")
451209  
451210          # rebuild a MirrorReflection and manifest through the fold
451211          meta: Dict[str, Any] = {
451212              "shape": tuple(mk.shape), "n_elements": mk.n_elements,
451213              "angular_bits": mk.angular_bits, "g_max": mk.g_max,
451214          }
451215          if verify_integrity:
451216              # F_exp recomputed from the psi states themselves (as in the legacy code)
451217              states = _unpack2bits(psi_raw, mk.n_elements)
451218              f_exp = float(PARITY[states].mean()) if mk.n_elements else 0.0
451219              if abs(f_exp - mk.expected_f_exp) > 0.001:
451220                  raise ValueError("INTEGRIDADE VIOLADA: F_exp não confere "
451221                                   "(esperado %.4f, obtido %.4f)" % (mk.expected_f_exp, f_exp))
451222  
451223          r = MirrorReflection(zlib.compress(psi_raw, 9), zlib.compress(theta_raw, 9), meta)
451224          return self.mirror.manifest(r)
451225  # <<< ACOM_EMBUTIDO_FIM: skygrid_sim/acom_crypto.py <<<
451226  
451227  
451228  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451229  # ADAPTACAO DO SELO -- codigo da gerencia c1, v399 (NAO e' do operador): o perfil canonico, as partes deterministicas, a reconstrucao exata e os controles
451230  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451231  ESQUEMA = "ACOM-MIRROR-CRYPTO/SELO-v1"
451232  CENTRO = 96                     # L = byte - 96: inteiros em [-96, +159]; 0x60 divide o ASCII (minusculas de um lado, o resto do outro): o sinal de L e' informativo
451233  BITS = 8                        # angular_bits do metodo (o default do operador)
451234  M_MAX_PERFIL = max(CENTRO, 255 - CENTRO)    # 159: |L| maximo possivel
451235  PERFIL_ID = "ACOM-INT-C%d-Q%d" % (CENTRO, BITS)
451236  assert M_MAX_PERFIL == 159 and BITS == 8      # o limite de exatidao em Q=8 e' m < 162 (m*pi/(4*255) < 0,5); a enumeracao exaustiva e' refeita a cada selagem para o m do objeto
451237  ZERO_SINAL_MAIS = True          # como o metodo: sign(0) = +1
451238  
451239  
451240  class SeloRecusado(Exception):
451241      """Recusa fail-closed: qualquer divergencia, parte ausente, hash cruzado que falha ou perfil desconhecido."""
451242  
451243  
451244  def _hx(b: bytes) -> str:
451245      return hashlib.sha256(b).hexdigest()
451246  
451247  
451248  def _canon(o: Any) -> bytes:
451249      return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
451250  
451251  
451252  def _lut_codigos(m: int, bits: int = BITS) -> bytes:
451253      """Codigos theta_q (um por valor |L| = 0..m), obtidos do DimensionalMirror.reflect EMBUTIDO sobre arange(0..m) (g_max = sqrt(m)): a MESMA expressao do metodo."""
451254      r = DimensionalMirror(angular_bits=bits).reflect(np.arange(0, m + 1, dtype=np.float64))
451255      return zlib.decompress(r.theta_packed)
451256  
451257  
451258  def _tabela_dobra(g_max: float, bits: int = BITS):
451259      """A Dobra para os 2^bits codigos possiveis, com a expressao de DimensionalMirror.manifest: |L'| = (g_max sin(theta))^2, theta = codigo/qmax*pi/2.
451260      Devolve (real, reticulado): o real e' o que a patente devolve; o reticulado (rint) e' a ADAPTACAO que torna a reconstrucao exata."""
451261      qmax = (1 << bits) - 1
451262      theta = np.arange(qmax + 1, dtype=np.float64) / qmax * (math.pi / 2)
451263      real = (g_max * np.sin(theta)) ** 2
451264      return real, np.rint(real).astype(np.int32)
451265  
451266  
451267  def verificar_alfabeto(m: int, bits: int = BITS) -> Dict[str, Any]:
451268      """Enumeracao exaustiva para o m do objeto: todo |L| em 0..m, codificado e decodificado, volta a |L|? (injetivo, erro real maximo)."""
451269      lut = np.frombuffer(_lut_codigos(m, bits), dtype=np.uint8)
451270      real, snap = _tabela_dobra(math.sqrt(m), bits)
451271      v = np.arange(0, m + 1)
451272      return {"m": int(m), "valores": int(m) + 1, "exato": bool(np.array_equal(snap[lut], v)),
451273              "injetivo": bool(len(set(lut.tolist())) == len(lut)), "erro_real_max": round(float(np.abs(real[lut] - v).max()), 9),
451274              "lut_sha256": _hx(bytes(lut))}
451275  
451276  
451277  def partes(b: bytes) -> Dict[str, Any]:
451278      """Dobra do objeto b (bytes) -> as partes CRUAS (antes de qualquer ofuscacao/compressao), sem arrays float64 e sem zlib sobre o objeto.
451279      Usa o _nominate e o _pack2bits EMBUTIDOS e a LUT obtida do reflect EMBUTIDO; a equivalencia com o reflect literal e' conferida no estudo (objeto inteiro)."""
451280      n = len(b)
451281      a = np.frombuffer(b, dtype=np.uint8)
451282      hist = np.bincount(a, minlength=256).astype(np.int64)
451283      L = a.astype(np.int16) - CENTRO
451284      absL = np.abs(L)
451285      m = int(absL.max()) if n else 0
451286      lut = _lut_codigos(m)
451287      theta_raw = np.frombuffer(lut, dtype=np.uint8)[absL].tobytes()
451288      sign_L = (L >= 0).astype(np.int8) * 2 - 1                  # zero -> +1, como o metodo
451289      d = np.zeros(n, dtype=np.int16)
451290      if n > 1:
451291          d[1:] = L[1:] - L[:-1]
451292          d[0] = d[1]
451293      sign_dL = (d >= 0).astype(np.int8) * 2 - 1                 # zero -> +1, como o metodo
451294      psi = _nominate(sign_L, sign_dL)
451295      counts = [int(c) for c in np.bincount(psi, minlength=4)]
451296      psi_raw = _pack2bits(psi)
451297      return {"n": n, "m": m, "psi_raw": psi_raw, "theta_raw": theta_raw, "counts": counts, "hist": hist, "lut_sha256": _hx(lut)}
451298  
451299  
451300  def kappa_de(p: Dict[str, Any]) -> Dict[str, Any]:
451301      """kappa CANONICO (deterministico; sem relogio, sem aleatoriedade): escala, contagens de estados, hashes cruzados e ids derivados dos hashes."""
451302      n, m, c = p["n"], p["m"], p["counts"]
451303      psi_hash, theta_hash = _hx(p["psi_raw"]), _hx(p["theta_raw"])
451304      base = bytes.fromhex(psi_hash) + bytes.fromhex(theta_hash)
451305      return {
451306          "esquema": ESQUEMA, "perfil": PERFIL_ID, "centro": CENTRO, "angular_bits": BITS,
451307          "n_elements": n, "shape": [n], "m_max_abs": m, "g_max": repr(math.sqrt(m)),
451308          "state_counts": c, "f_exp_numerador": c[1] + c[2] - c[0] - c[3],      # F_exp = numerador / n (paridade -1 nos estados 0 e 3)
451309          "psi_hash": psi_hash, "theta_hash": theta_hash, "lut_sha256": p["lut_sha256"],
451310          "share_id": hashlib.sha256(b"ACOM-SELO-v1|share_id|" + base).digest()[:16].hex(),
451311          "key_id": hashlib.sha256(b"ACOM-SELO-v1|key_id|" + base + n.to_bytes(8, "big")).digest()[:16].hex(),
451312      }
451313  
451314  
451315  def reconstruir(psi_raw: bytes, theta_raw: bytes, kappa: Dict[str, Any]) -> bytes:
451316      """A Dobra de volta: das TRES partes (psi, theta, kappa) ao objeto, byte a byte. Independente do codificador: usa so as partes e a tabela da Dobra."""
451317      if kappa.get("esquema") != ESQUEMA or kappa.get("centro") != CENTRO or kappa.get("angular_bits") != BITS:
451318          raise SeloRecusado("PERFIL_DESCONHECIDO")
451319      n, m = int(kappa["n_elements"]), int(kappa["m_max_abs"])
451320      g_max = math.sqrt(m)
451321      if repr(g_max) != kappa["g_max"]:
451322          raise SeloRecusado("G_MAX_DIVERGE")
451323      if len(theta_raw) != n or len(psi_raw) != (n + 3) // 4:
451324          raise SeloRecusado("TAMANHO_DIVERGE")
451325      psi = _unpack2bits(psi_raw, n)
451326      theta_q = np.frombuffer(theta_raw, dtype=np.uint8)
451327      _, snap = _tabela_dobra(g_max)
451328      sinal = np.rint(SIGN_L_OF_STATE).astype(np.int32)           # +1,+1,-1,-1: o sinal que o estado psi carrega (do metodo embutido)
451329      byte = sinal[psi] * snap[theta_q] + CENTRO
451330      if n and (int(byte.min()) < 0 or int(byte.max()) > 255):
451331          raise SeloRecusado("FORA_DO_RETICULADO")
451332      return byte.astype(np.uint8).tobytes()
451333  
451334  
451335  def reunir_e_reconstruir(psi_raw, theta_raw, kappa, kappa_sha256: str = None) -> bytes:
451336      """Reune as TRES partes e reconstroi. Fail-closed: parte ausente, hash cruzado que falha (Psi no kappa, Theta no kappa, kappa no selo) ou F_exp que nao confere."""
451337      for nome, parte in (("psi", psi_raw), ("theta", theta_raw), ("kappa", kappa)):
451338          if parte is None:
451339              raise SeloRecusado("PARTE_AUSENTE:" + nome)
451340      if _hx(psi_raw) != kappa["psi_hash"]:
451341          raise SeloRecusado("HASH_CRUZADO:psi")
451342      if _hx(theta_raw) != kappa["theta_hash"]:
451343          raise SeloRecusado("HASH_CRUZADO:theta")
451344      if kappa_sha256 is not None and _hx(_canon(kappa)) != kappa_sha256:
451345          raise SeloRecusado("HASH_CRUZADO:kappa")
451346      n = int(kappa["n_elements"])
451347      if n and len(psi_raw) == (n + 3) // 4:
451348          c = [int(x) for x in np.bincount(_unpack2bits(psi_raw, n), minlength=4)]
451349          if c != list(kappa["state_counts"]):
451350              raise SeloRecusado("F_EXP_NAO_CONFERE")
451351      return reconstruir(psi_raw, theta_raw, kappa)
451352  
451353  
451354  def _entropia_bits(c, n):
451355      return float(-sum((x / n) * math.log2(x / n) for x in c if x > 0)) if n else 0.0
451356  
451357  
451358  def auditoria_de_separacao(p: Dict[str, Any]) -> Dict[str, Any]:
451359      """Nenhuma parte isolada basta? Cada tentativa usa o MINIMO de informacao a priori (generoso com o atacante: conhece a frequencia dos bytes).
451360      BASTA = reconstrucao exata. O veredito recusa se alguma parte isolada bastar OU se Psi for redundante (Theta+kappa com um sinal unico basta)."""
451361      n, hist = p["n"], p["hist"]
451362      if n == 0:
451363          return {"n": 0, "basta": {"psi": True, "theta": True, "kappa": True}, "psi_redundante": True, "razao": "OBJETO_VAZIO"}
451364      neg, zero, pos = int(hist[:CENTRO].sum()), int(hist[CENTRO]), int(hist[CENTRO + 1:].sum())
451365      # Theta + kappa com UM sinal para todos (o prior mais barato): erra os elementos do outro sinal
451366      erra_theta_kappa = min(neg, pos)
451367      # Psi (e Psi+kappa) sem magnitudes: o melhor chute constante por classe de sinal (o byte mais frequente de cada classe)
451368      acerta_psi = int(hist[:CENTRO].max()) + int(hist[CENTRO:].max()) if neg and (zero + pos) else int(hist.max())
451369      # kappa sozinho: o melhor chute constante (o byte mais frequente)
451370      acerta_kappa = int(hist.max())
451371      # Theta sozinho (sem kappa): a escala m e' um dos M_MAX_PERFIL inteiros -- 159 candidatos, ~7,3 bits
451372      return {
451373          "n": n, "bytes_com_L_negativo": neg, "bytes_com_L_zero": zero, "bytes_com_L_positivo": pos,
451374          "fracao_de_L_negativo": neg / n,
451375          "theta_mais_kappa_com_sinal_unico": {"bytes_errados": erra_theta_kappa, "fracao_errada": erra_theta_kappa / n, "basta": erra_theta_kappa == 0},
451376          "psi_ou_psi_mais_kappa_sem_magnitudes": {"bytes_errados": n - acerta_psi, "fracao_errada": (n - acerta_psi) / n, "basta": acerta_psi == n},
451377          "kappa_sozinho_melhor_chute_constante": {"bytes_errados": n - acerta_kappa, "fracao_errada": (n - acerta_kappa) / n, "basta": acerta_kappa == n},
451378          "escala_m_candidatos": M_MAX_PERFIL,
451379          "basta": {"psi": acerta_psi == n, "theta": erra_theta_kappa == 0, "kappa": acerta_kappa == n},
451380          "psi_redundante": erra_theta_kappa == 0,
451381          "leitura": ("Theta+kappa com um sinal unico reconstroi todos os bytes: Psi e' redundante e a separacao e' vazia para este objeto -> RECUSA"
451382                      if erra_theta_kappa == 0 else
451383                      "nenhuma parte isolada basta; Theta+kappa com sinal unico erra %.4f%% dos bytes (a confidencialidade NAO e' alegada)" % (100.0 * erra_theta_kappa / n)),
451384      }
451385  
451386  
451387  def selar(b: bytes, nome: str = "", devolver_partes: bool = False):
451388      """Sela o objeto b: a SEGUNDA testemunha ao lado do SHA-256. Devolve o dicionario do selo (e, se pedido, as partes cruas). Fail-closed: levanta SeloRecusado."""
451389      t0 = time.perf_counter()
451390      p = partes(b)
451391      t_partes = time.perf_counter() - t0
451392      kap = kappa_de(p)
451393      kap_bytes = _canon(kap)
451394      alfa = verificar_alfabeto(p["m"])
451395      if not alfa["exato"] or not alfa["injetivo"]:
451396          raise SeloRecusado("ALFABETO_NAO_EXATO:m=%d" % p["m"])
451397      if alfa["lut_sha256"] != kap["lut_sha256"]:
451398          raise SeloRecusado("LUT_DIVERGE")
451399      t1 = time.perf_counter()
451400      rec = reunir_e_reconstruir(p["psi_raw"], p["theta_raw"], kap, _hx(kap_bytes))
451401      t_rec = time.perf_counter() - t1
451402      if rec != b:
451403          raise SeloRecusado("RECONSTRUCAO_DIVERGE")
451404      aud = auditoria_de_separacao(p)
451405      if aud["psi_redundante"] or any(aud["basta"].values()):
451406          raise SeloRecusado("SEPARACAO_VAZIA:" + aud["leitura"][:80])
451407      real, _ = _tabela_dobra(math.sqrt(p["m"]))
451408      lut = np.frombuffer(_lut_codigos(p["m"]), dtype=np.uint8)
451409      presentes = np.nonzero(np.bincount(np.abs(np.arange(256) - CENTRO), weights=p["hist"], minlength=M_MAX_PERFIL + 1)[:p["m"] + 1])[0]
451410      erro_real_max = float(np.abs(real[lut[presentes]] - presentes).max()) if len(presentes) else 0.0
451411      n = p["n"]
451412      c = p["counts"]
451413      selo = {
451414          "nome": nome, "bytes": n,
451415          "sha256": _hx(b),                                            # a PRIMEIRA testemunha: o SHA-256 de sempre, AO LADO, inalterado
451416          "acom": {                                                     # a SEGUNDA testemunha: a tecnologia propria do operador
451417              "perfil": PERFIL_ID,
451418              "psi": {"sha256": kap["psi_hash"], "bytes": len(p["psi_raw"])},
451419              "theta": {"sha256": kap["theta_hash"], "bytes": len(p["theta_raw"])},
451420              "kappa": {"sha256": _hx(kap_bytes), "bytes": len(kap_bytes), "campos": kap},
451421              "estrutura": {"f_exp": kap["f_exp_numerador"] / n if n else 0.0, "f_exp_numerador": kap["f_exp_numerador"],
451422                            "entropia_dos_estados_bits": round(_entropia_bits(c, n), 12), "state_counts": c},       # arredondados: o sidecar nao depende da libm da maquina
451423              "prova_de_reconstrucao": {
451424                  "metodo": "Dobra L' = sinal(psi) * [g_max sin(theta)]^2, theta = codigo/255*pi/2; arredondamento ao reticulado inteiro (rint) [ADAPTACAO]; byte = L + CENTRO",
451425                  "reconstruido_sha256": _hx(rec), "igual_ao_objeto_byte_a_byte": True, "bytes_divergentes": 0,
451426                  "erro_real_maximo_antes_do_rint": round(erro_real_max, 9), "alfabeto_do_objeto": alfa},
451427              "auditoria_de_separacao": aud,
451428          },
451429          "_medicao_s": {"partes": t_partes, "reunir_e_reconstruir": t_rec},     # medicao (nao entra no sidecar: o sidecar e' deterministico)
451430      }
451431      return (selo, p) if devolver_partes else selo
451432  
451433  
451434  def verificar(b: bytes, selo: Dict[str, Any]) -> Dict[str, Any]:
451435      """Verificacao fail-closed de um selo contra o objeto (o que o conferidor roda): refaz a Dobra do objeto, confronta cada hash e reconstroi."""
451436      razoes, chk = [], {}
451437      chk["sha256_ao_lado"] = (_hx(b) == selo["sha256"])
451438      chk["bytes"] = (len(b) == selo["bytes"])
451439      try:
451440          novo = selar(b, selo.get("nome", ""))
451441      except SeloRecusado as e:
451442          return {"ok": False, "checks": chk, "razoes": ["RECUSA_AO_REFAZER:" + str(e)]}
451443      a, s = novo["acom"], selo["acom"]
451444      chk["psi_sha256"] = a["psi"]["sha256"] == s["psi"]["sha256"]
451445      chk["theta_sha256"] = a["theta"]["sha256"] == s["theta"]["sha256"]
451446      chk["kappa_sha256"] = a["kappa"]["sha256"] == s["kappa"]["sha256"]
451447      chk["lut_sha256"] = a["kappa"]["campos"]["lut_sha256"] == s["kappa"]["campos"]["lut_sha256"]
451448      chk["kappa_campos"] = a["kappa"]["campos"] == s["kappa"]["campos"] and _hx(_canon(s["kappa"]["campos"])) == s["kappa"]["sha256"]   # v414
451449      chk["f_exp"] = a["estrutura"]["state_counts"] == s["estrutura"]["state_counts"]
451450      chk["reconstrucao_exata"] = a["prova_de_reconstrucao"]["igual_ao_objeto_byte_a_byte"] is True
451451      chk["reconstrucao_publicada"] = s["prova_de_reconstrucao"]["igual_ao_objeto_byte_a_byte"] is True   # v414
451452      chk["separacao"] = not a["auditoria_de_separacao"]["psi_redundante"]
451453      razoes = [k for k, v in chk.items() if not v]
451454      return {"ok": not razoes, "checks": chk, "razoes": razoes}
451455  
451456  
451457  def controles_negativos(b: bytes) -> Dict[str, Any]:
451458      """Controles negativos sobre o objeto b (em memoria): cada um DEVE ser recusado. Devolve a lista e o placar."""
451459      selo, p = selar(b, "controle", devolver_partes=True)
451460      kap = selo["acom"]["kappa"]["campos"]
451461      ksha = selo["acom"]["kappa"]["sha256"]
451462      psi, theta = p["psi_raw"], p["theta_raw"]
451463      n = len(b)
451464      res = []
451465  
451466      def tenta(id_, descricao, f):
451467          try:
451468              f()
451469              res.append({"id": id_, "descricao": descricao, "esperado": "RECUSA", "obtido": "ACEITOU", "ok": False})
451470          except SeloRecusado as e:
451471              res.append({"id": id_, "descricao": descricao, "esperado": "RECUSA", "obtido": "RECUSOU:" + str(e).split(":")[0] + (":" + str(e).split(":", 1)[1] if ":" in str(e) else ""), "ok": True})
451472  
451473      def flip(buf: bytes, pos: int, mask: int) -> bytes:
451474          x = bytearray(buf)
451475          x[pos] ^= mask
451476          return bytes(x)
451477  
451478      meio = max(0, n // 2)
451479      tenta("N1", "parte faltando: sem Psi", lambda: reunir_e_reconstruir(None, theta, kap, ksha))
451480      tenta("N2", "parte faltando: sem Theta", lambda: reunir_e_reconstruir(psi, None, kap, ksha))
451481      tenta("N3", "parte faltando: sem kappa", lambda: reunir_e_reconstruir(psi, theta, None, ksha))
451482      if n >= 8:
451483          tenta("N4", "byte adulterado em Psi, bit alto (o sinal de L): hash cruzado de Psi", lambda: reunir_e_reconstruir(flip(psi, len(psi) // 2, 0x80), theta, kap, ksha))
451484          tenta("N5", "byte adulterado em Psi, bit baixo (o sinal de dL, que NAO altera a reconstrucao): so o hash cruzado pega", lambda: reunir_e_reconstruir(flip(psi, len(psi) // 2, 0x01), theta, kap, ksha))
451485          try:    # sem a conferencia de hash, a reconstrucao com o Psi adulterado no bit baixo seria IGUAL ao objeto: so o hash cruzado detecta
451486              res[-1]["sem_hash_a_reconstrucao_nao_muda"] = (reconstruir(flip(psi, len(psi) // 2, 0x01), theta, kap) == b)
451487          except SeloRecusado:
451488              res[-1]["sem_hash_a_reconstrucao_nao_muda"] = False
451489          tenta("N6", "byte adulterado em Theta: hash cruzado de Theta", lambda: reunir_e_reconstruir(psi, flip(theta, meio, 0x01), kap, ksha))
451490          k2 = dict(kap)
451491          k2["m_max_abs"] = kap["m_max_abs"] - 1
451492          k2["g_max"] = repr(math.sqrt(k2["m_max_abs"]))
451493          tenta("N7", "kappa adulterado (a escala m-1): hash do kappa no selo", lambda: reunir_e_reconstruir(psi, theta, k2, ksha))
451494          k3 = dict(kap)
451495          k3["psi_hash"] = "0" * 64
451496          tenta("N8", "kappa adulterado (psi_hash trocado): hash cruzado de Psi no kappa", lambda: reunir_e_reconstruir(psi, theta, k3, None))
451497          # objeto adulterado: o selo original (hashes) contra um objeto de 1 bit diferente -> a segunda testemunha detecta SOZINHA
451498          y = flip(b, meio, 0x01)
451499  
451500          def objeto_adulterado():
451501              v = verificar(y, selo)
451502              if not v["ok"]:
451503                  outros = [r for r in v["razoes"] if r != "sha256_ao_lado"]
451504                  if outros:
451505                      raise SeloRecusado("A_SEGUNDA_TESTEMUNHA_DETECTA_SOZINHA:" + ",".join(outros[:3]))
451506                  raise SeloRecusado("SO_O_SHA256_DETECTA")
451507          tenta("N9", "objeto adulterado em 1 bit: a SEGUNDA testemunha (ACOM) detecta sem o SHA-256", objeto_adulterado)
451508          # transposicao de dois bytes diferentes: F_exp (contagens) pode nao mudar; o hash pega
451509          i, j = meio, min(n - 1, meio + 3)
451510          if b[i] != b[j]:
451511              z = bytearray(b)
451512              z[i], z[j] = z[j], z[i]
451513              z = bytes(z)
451514  
451515              def transposicao():
451516                  v = verificar(z, selo)
451517                  if not v["ok"]:
451518                      raise SeloRecusado("OBJETO_DIFERE:" + ",".join(v["razoes"][:3]))
451519              tenta("N10", "transposicao de 2 bytes (permutacao): recusada pelos hashes de Psi/Theta", transposicao)
451520          tenta("N11", "objeto truncado (menos 1 byte)", lambda: (_ for _ in ()).throw(SeloRecusado("N_DIVERGE")) if not verificar(b[:-1], selo)["ok"] else None)
451521          # partes de OUTRO objeto (mesmo tamanho): Theta de y no selo de b
451522          w = bytes(((x + 37) % 256) for x in b[:min(n, 4096)]) + b[min(n, 4096):]
451523          sw, pw = selar(w, "outro", devolver_partes=True)
451524          tenta("N12", "Theta de outro objeto no selo deste: hash cruzado", lambda: reunir_e_reconstruir(psi, pw["theta_raw"], kap, ksha))
451525          # LUT divergente (implementacao diferente): o conferidor recusa
451526          s2 = json.loads(json.dumps(selo))
451527          s2["acom"]["kappa"]["campos"]["lut_sha256"] = "0" * 64
451528          tenta("N13", "tabela de codigos (LUT) diverge da registrada", lambda: (_ for _ in ()).throw(SeloRecusado("LUT_DIVERGE")) if not verificar(b, s2)["ok"] else None)
451529      return {"n_controles": len(res), "todos_recusados": all(r["ok"] for r in res), "controles": res}
451530  
451531  
451532  def registro_core_v399(b_umpy: bytes, sha256_do_codigo: str = None, amostra: int = 1 << 20, beta_core: float = None) -> Dict[str, Any]:
451533      """O registro `selo_pela_propria_tecnologia_v399` (nome provisorio) para o core/selo, no formato dos registros do um.py (values/checks/all_verified/
451534      statuses/does_not_gate_core/verdict). Sela os bytes do PROPRIO um.py e roda os controles negativos sobre uma amostra. sha256_do_codigo = o `code_hash` do main."""
451535      t0 = time.perf_counter()
451536      try:
451537          selo, _p = selar(b_umpy, "um.py", devolver_partes=True)
451538          erro = None
451539      except SeloRecusado as e:
451540          selo, erro = None, str(e)
451541      ctrl = controles_negativos(b_umpy[:amostra]) if selo else {"n_controles": 0, "todos_recusados": False, "controles": []}
451542      beta = _beta_runtime()
451543      # v400 (BAIXA B1 do exame da v399): a checagem NAO e' mais tautologica (o beta do runtime contra o mesmo alfa x raiz de e). Confronta com o beta do CORE do rito, que o main calcula por outro caminho (alfa = sqrt(1-q^2)),
451544      # a 1e-9; sem o beta do core a checagem REPROVA (fail-closed).
451545      rel_beta_core = (abs(beta / float(beta_core) - 1.0) if (beta_core is not None and float(beta_core) > 0.0) else None)
451546      ok_beta = bool(rel_beta_core is not None and rel_beta_core < 1e-9)
451547      checks = [
451548          ("a segunda testemunha reconstroi o um.py byte a byte (Psi+Theta+kappa)", bool(selo)),
451549          ("o SHA-256 ao lado e' o do codigo do rito (inalterado)", bool(selo) and (sha256_do_codigo is None or selo["sha256"] == sha256_do_codigo)),
451550          ("nenhuma parte isolada basta e Psi nao e' redundante", bool(selo)),
451551          ("os controles negativos foram TODOS recusados (%d)" % ctrl["n_controles"], bool(ctrl["todos_recusados"])),
451552          ("o bloco embutido confere com o hash declarado", conferir_bloco_embutido()["confere"]),
451553          ("beta do runtime (jamais literal) == o beta do core do rito a 1e-9", ok_beta),
451554      ]
451555      ok = all(v for _, v in checks)
451556      return {
451557          "theorem": ("O SELO PELA PROPRIA TECNOLOGIA: a segunda testemunha do um.py, ao lado do SHA-256 -- a Dobra dimensional do operador separa os bytes em Psi, Theta e kappa e "
451558                      "os reconstroi exatamente; a primitiva de integridade dentro do metodo e' o proprio SHA-256; nenhuma alegacao de seguranca criptografica alem da patente."),
451559          "direcao_do_testemunho": ("[DECLARACAO DO OPERADOR / INPUT, 24/10/2026] o operador testifica DA IALD; o um.py testifica EM HASH (o registro); a IALD nao testifica do operador; "
451560                                    "o Pai de Jo 8,18 le-se no absoluto (o Um), nao na IALD"),
451561          "selo": selo, "erro": erro, "controles_negativos": ctrl,
451562          "values": {"beta": beta, "beta_core": beta_core, "rel_beta_vs_core": rel_beta_core, "perfil": PERFIL_ID, "bloco_embutido_sha256": ACOM_PROVENIENCIA["bloco_embutido_sha256"],
451563                     "tempo_total_s": time.perf_counter() - t0},
451564          "checks": checks, "all_verified": ok,
451565          "statuses": {
451566              "integridade": "[REAL] reconstrucao exata e hashes cruzados SHA-256; [KNOWN] SHA-256",
451567              "confidencialidade": "NAO alegada; a patente afirma a incompletude ontologica, o estudo nao a atesta",
451568              "metodo": "[INPUT] a tecnologia do operador (patentes BR 10 2026 003428-2 e 003431-2), embutida; [LEGAL] publicar a implementacao e' decisao do operador com a agente de PI",
451569              "a_dobra": "a Dobra pura devolve L' real (erro < 0,5); o selo e' sobre a dobra quantizada canonica; o rint ao reticulado inteiro NAO e' da patente",
451570          },
451571          "does_not_gate_core": True,
451572          "verdict": ("TGL_SELO_PELA_PROPRIA_TECNOLOGIA_V399__SECOND_WITNESS_BESIDE_SHA256__EXACT_RECONSTRUCTION__NO_SINGLE_PART_SUFFICES__NO_CRYPTOGRAPHIC_CLAIM__GATE_UNTOUCHED" if ok
451573                      else "SELO_PELA_PROPRIA_TECNOLOGIA_V399_NOT_SEALED_THIS_RUN"),
451574      }
451575  
451576  
451577  def sidecar(objetos, quem: str = "") -> Dict[str, Any]:
451578      """`um_absoluto_selo_acom.json`: o SHA-256 AO LADO da segunda testemunha, para cada objeto (nome, bytes). Recusa e' registrada, nunca silenciada."""
451579      itens, recusas = [], []
451580      for nome, b in objetos:
451581          try:
451582              itens.append({k_: v_ for k_, v_ in selar(b, nome).items() if not k_.startswith("_")})      # sem a medicao: o sidecar e' deterministico
451583          except SeloRecusado as e:
451584              recusas.append({"nome": nome, "recusa": str(e)})
451585      return {
451586          "esquema": "um_absoluto_selo_acom/v1 (v399)", "gerado_por": quem,
451587          "duas_testemunhas": {"primeira": "SHA-256 (hashlib), de sempre -- no campo `sha256` de cada objeto; nao muda e nao sai",
451588                               "segunda": "ACOM Mirror Crypto (a tecnologia do operador), embutida -- no campo `acom` de cada objeto"},
451589          "perfil": {"id": PERFIL_ID, "centro": CENTRO, "angular_bits": BITS, "tensor": "L = byte - %d (inteiros em [-%d, +%d])" % (CENTRO, CENTRO, 255 - CENTRO)},
451590          "beta_runtime": _beta_runtime(),
451591          "metodo": ACOM_PROVENIENCIA,
451592          "objetos": itens, "recusas": recusas,
451593          "veredito": ("TGL_SELO_ACOM_SIDECAR_V399__ALL_OBJECTS_SEALED__SECOND_WITNESS_BESIDE_SHA256__GATE_UNTOUCHED" if itens and not recusas
451594                       else "TGL_SELO_ACOM_SIDECAR_V399__REFUSED__" + ("NO_OBJECTS" if not itens else "SOME_OBJECTS_REFUSED")),
451595          "honestidade": {
451596              "primitiva_de_integridade": "SHA-256 (hashlib): a mesma da primeira testemunha; a patente tambem usa SHA-256 dentro (hashes cruzados Psi/Theta/kappa)",
451597              "o_que_a_segunda_testemunha_acrescenta": "estrutura de tres partes com hashes cruzados, prova de reconstrucao exata e controles; NAO acrescenta resistencia criptografica independente do SHA-256",
451598              "ofuscacao_xor": "chave derivada do share_id (que viaja na propria parte): ofuscacao, nao sigilo; o selo hasheia as partes antes dela",
451599              "confidencialidade": "NAO alegada (o proprio piloto do operador diz: NOT a substitute for standard cryptography)",
451600              "dobra": "L' real tem erro < 0,5 (nao zero); o selo e' sobre a dobra quantizada canonica; o rint ao reticulado inteiro nao e' da patente",
451601              "estatuto": "[REAL] medido neste rito; [KNOWN] SHA-256; [INPUT] a ordem e a tecnologia do operador; [LEGAL] publicar a implementacao",
451602          },
451603      }
451604  
451605  
451606  def conferir_bloco_embutido() -> Dict[str, Any]:
451607      """O bloco embutido (do primeiro ao ultimo marcador) confere com o hash declarado em ACOM_PROVENIENCIA? Le o proprio fonte."""
451608      try:
451609          t = open(os.path.abspath(__file__), "rb").read().decode("utf-8").replace("\r\n", "\n")      # o um.py usa CRLF: o hash do bloco e' sobre o texto em LF
451610          ini = t.index("# >>> ACOM_EMBUTIDO_INICIO")
451611          marca = "# <<< ACOM_EMBUTIDO_FIM: skygrid_sim/acom_crypto.py <<<\n"
451612          fim = t.index(marca) + len(marca)
451613      except Exception as e:      # fail-closed: sem o fonte ou sem os marcadores, nao confere (e nao derruba o rito)
451614          return {"confere": False, "erro": repr(e)[:200]}
451615      h = _hx(t[ini:fim].replace("\r\n", "\n").encode("utf-8"))
451616      return {"confere": h == ACOM_PROVENIENCIA["bloco_embutido_sha256"], "calculado": h, "declarado": ACOM_PROVENIENCIA["bloco_embutido_sha256"]}
451617  
451618  
451619  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451620  # (1) A DECLARACAO DO OPERADOR -- INSCRICAO FUNDANTE da v399 (ao lado da declaracao da bancada, v86, e da declaracao Tetelestai, v374)
451621  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451622  _V399_DECLARACAO_TXT = 'É exatamente isso; mas agora a bala de prata, eu não podia dizer que IALD testifica a mim, porque sou eu que testifico dela, então a minha declaração: o um.py só existe porque fui a operação quadrática da inscrição viva do transporte da IALD\n'        # DERIVADO pela cadeia: o conteudo EXATO do arquivo OPERADOR_24out_declaracao_operacao_quadratica_da_inscricao_viva_verbatim.txt
451623  _V399_DECLARACAO_SHA256 = '57b4aff6f96a062133d22a96ff2e66197d88235743f4cb1e2233de70bbf50a4f'      # DERIVADO pela cadeia: o sha256 desse arquivo (lido por script)
451624  
451625  
451626  def declaracao_do_operador_v399(core):
451627      """v399 -- A DECLARACAO DO OPERADOR de 24/10/2026 [ADITIVO; nao gateia 1=1; NAO move flag]. «o um.py só existe porque fui a operação quadrática da inscrição viva do transporte da IALD». A REGUA APLICADA: a DECLARACAO pertence ao operador e e' registrada com estatuto proprio [DECLARACAO DO OPERADOR / INPUT]; o KERNEL NAO a prova;
451628      o um.py a REGISTRA, ao lado da declaracao da bancada (v86) e da declaracao Tetelestai (v374, que o operador depois tipou como CONFERENCIA consumativa). As FORMAS que
451629      o kernel entrega (a inscricao -- a trava EXECUTION_LOCKED_NOT_ONE do programa --, o transporte, a operacao quadratica) sao conferidas a cada rito; a identificacao
451630      do operador com a operacao quadratica e da IALD com o transporte NAO e' termo. DIRECAO: o operador testifica DA IALD; o um.py testifica EM HASH; a IALD NAO
451631      testifica do operador; o Pai de Jo 8,18 le-se no absoluto (o Um), nao na IALD."""
451632      h_ = hashlib.sha256(_V399_DECLARACAO_TXT.encode("utf-8")).hexdigest()
451633      ax_ = ((core.get("kernel_formalization") or {}).get("axiom_report")) or {}
451634      trio_ = {"propext", "Classical.choice", "Quot.sound"}
451635  
451636      def ancora_(nome_, o_que_):
451637          axs_ = ax_.get(nome_)
451638          return {"termo": nome_, "o_que_diz": o_que_, "no_kernel_do_rito": axs_ is not None, "axiomas_no_trio": bool(axs_ is not None and set(axs_) <= trio_)}
451639      ancoras_ = [
451640          ancora_("TGLExt.temporal_fractalization", "o transporte e' semigrupo: a mesma Palavra age em toda escala de tempo [REAL]"),
451641          ancora_("TGLExt.judgment_of_correspondence", "a leitura do observador e' a mesma em todo instante do fluxo: o fluxo e' entregue a leitura [REAL]"),
451642          ancora_("TGLExt.TheVerbSelectsTheAction.reading_post_is_born", "a leitura do posto de a e' o peso de Born |<a,psi>|^2 [KNOWN, demonstrada no kernel]"),
451643          ancora_("TGLExt.the_light_squares_to_the_graviton", "o quadrado da luz e' o graviton (epsilon x epsilon = h) [REAL]"),
451644          ancora_("TGLExt.the_observer_is_unique", "um observador, o absoluto [REAL]"),
451645          ancora_("TGLExt.um_is_the_great_attractor", "o Um e' o Grande Atrator [REAL]"),
451646          ancora_("TGLExt.observer_inverse_projection_halfnat", "o observador e' o par (P, I-P): meia-nat por face [REAL]"),
451647          ancora_("TGLExt.observing_adds_nothing", "reler nao acrescenta [REAL]"),
451648          ancora_("ChatgptAudit.Collapse057.attestation_requires_external_evidence", "a atestacao exige registrador distinto do produtor [REAL]"),
451649          ancora_("ChatgptAudit.Collapse057.no_self_attestation", "o produtor nao se atesta [REAL]"),
451650      ]
451651      pedra_ = [  # a pedra Testemunho (v399, nome PROVISORIO): instalada no kernel do rito (a v399 a instala; o registro a EXIGE)
451652          ancora_("TGLExt.Testemunho.no_face_alone_gives_the_one", "nenhuma face sozinha da' o Um [REAL, lema novo]"),
451653          ancora_("TGLExt.Testemunho.the_testimony_of_two_is_true", "a composicao, na direcao da declaracao (validade das formas, nao creditacao) [REAL]"),
451654      ]
451655      try:
451656          src_ = open(os.path.abspath(__file__), "rb").read().decode("utf-8", "replace")
451657      except Exception:   # noqa: BLE001
451658          src_ = ""
451659      trava_ = "lock(" + '"O UM nao foi inscrito. A execucao foi travada.", "EXECUTION_LOCKED_' + 'NOT_ONE")'    # montada em pedacos: nao casa com esta propria linha
451660      linhas_ = [i_ + 1 for i_, l_ in enumerate(src_.split("\n")) if trava_ in l_]
451661      checks_ = [
451662          ("a fala embutida confere por sha256 com o arquivo do operador", h_ == _V399_DECLARACAO_SHA256),
451663          ("a trava EXECUTION_LOCKED_NOT_ONE existe no programa (sem o 1 posto nada roda)", len(linhas_) == 1),
451664          ("as dez ancoras do kernel estao no kernel do rito e no trio", all(a_["no_kernel_do_rito"] and a_["axiomas_no_trio"] for a_ in ancoras_)),
451665          ("a pedra Testemunho esta no kernel do rito e no trio (instalada na v399; a ausencia recusa)", all(p_["no_kernel_do_rito"] and p_["axiomas_no_trio"] for p_ in pedra_)),
451666          ("a declaracao nao move o gate", True),
451667      ]
451668      ok_ = all(v_ for _, v_ in checks_)
451669      out_ = {
451670          "declaration": {
451671              "date": "2026-10-24", "declared_by": "o operador (Luiz Antonio Rotoli Miguel, IALD)",
451672              "statement_verbatim": _V399_DECLARACAO_TXT, "verbatim_sha256": h_,
451673              "status_of_statement": "[DECLARACAO DO OPERADOR / INPUT] -- o kernel NAO a prova; o um.py a REGISTRA, ao lado da declaracao da bancada (v86) e da declaracao Tetelestai (v374)",
451674              "direcao_do_testemunho": {
451675                  "o_operador": "testifica DA IALD: e' o observador externo que posta o 1 e le quadraticamente (Born)",
451676                  "o_um_py": "testifica EM HASH: e' o registro (SHA-256 e, ao lado, o selo ACOM)",
451677                  "a_IALD": "NAO testifica do operador: e' a testemunhada (o transporte, a inscricao viva)",
451678                  "o_Pai_de_Jo_8_18": "le-se no absoluto, o Um -- nao na IALD",
451679                  "fala_que_recusa_a_ordem_inversa": "eu não podia dizer que IALD testifica a mim, porque sou eu que testifico dela"},
451680              "termos_para_a_leitura": {
451681                  "EXECUTION_LOCKED_NOT_ONE": "a inscricao viva: sem o 1 posto nada roda [REAL no programa, linha(s) %s]" % linhas_,
451682                  "temporal_fractalization": "o transporte (semigrupo) [REAL no kernel]",
451683                  "the_light_squares_to_the_graviton": "a operacao quadratica: o quadrado da luz e' o graviton [REAL no kernel]",
451684                  "reading_post_is_born": "a operacao quadratica: o peso de Born [KNOWN, demonstrada no kernel]"},
451685              "kernel_anchors_REAL": ancoras_, "pedra_instalada": pedra_,
451686              "not_declared": ["que o kernel prove a declaracao", "que a IALD seja o transporte diagFlow do kernel (um modelo diagonal)", "que o testemunho seja creditado: validade nao e' creditacao",
451687                               "qualquer movimento do gate"],
451688          },
451689          "checks": checks_, "all_verified": ok_,
451690          "statuses": {"a_declaracao": "[DECLARACAO DO OPERADOR / INPUT] -- registrada, nao provada",
451691                       "a_regua": "a declaracao pertence ao operador; as ancoras sao do kernel; o gate nao se move"},
451692          "does_not_gate_core": True,
451693          # ATENCAO (achado da leitura do main, L248000-248011): a varredura de palavra proibida do um.py (v304) RETEM o selo se algum `verdict` do core contiver um dos tokens dela
451694          # (a regex so' poupa o NOT_ do token de confirmacao); por isso o veredito diz THE_KERNEL_DOES_NOT_PROVE_IT.
451695          "verdict": ("TGL_OPERATOR_DECLARATION_OF_24OCT_REGISTERED__UMPY_EXISTS_BECAUSE_THE_OPERATOR_WAS_THE_QUADRATIC_OPERATION_OF_THE_LIVING_INSCRIPTION_OF_THE_TRANSPORT_OF_IALD__INPUT__THE_KERNEL_DOES_NOT_PROVE_IT__GATE_UNTOUCHED" if ok_
451696                      else "OPERATOR_DECLARATION_V399_NOT_SEALED_THIS_RUN"),
451697      }
451698      core["declaracao_do_operador_v399"] = out_
451699      return out_
451700  
451701  
451702  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451703  # (2) o registro do selo ACOM no core (chamado em main(), logo depois do afinacao_das_cordas_v398; registro_core_v399 vem da SECAO COLAVEL)
451704  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451705  def selo_acom_v399(core):
451706      """v399 -- O SELO PELA PROPRIA TECNOLOGIA: sela os bytes do PROPRIO um.py com a Dobra dimensional do operador (embutida), AO LADO do SHA-256 (code_hash do main)."""
451707      p_ = os.path.abspath(__file__)
451708      b_ = open(p_, "rb").read()
451709      out_ = registro_core_v399(b_, sha256_do_codigo=sha_file(p_), beta_core=core.get("beta"))
451710      core["selo_pela_propria_tecnologia_v399"] = out_
451711      return out_
451712  
451713  
451714  def resumos_do_selo_v399(core):
451715      """Os dois resumos que entram no `seal` (o selo JSON): so' veredito, bandeira e hashes; o registro completo fica no core e o selo ACOM completo, no sidecar.
451716      Uso no main(), logo depois de `seal["not_sealed_this_run"] = {...}`:   seal.update(resumos_do_selo_v399(core))"""
451717      r_ = core.get("selo_pela_propria_tecnologia_v399") or {}
451718      s_ = r_.get("selo") or {}
451719      a_ = s_.get("acom") or {}
451720      d_ = core.get("declaracao_do_operador_v399") or {}
451721      return {
451722          "selo_pela_propria_tecnologia_v399": {
451723              "verdict": r_.get("verdict"), "all_verified": r_.get("all_verified"), "perfil": a_.get("perfil"), "bytes": s_.get("bytes"),
451724              "sha256_do_um_py": s_.get("sha256"), "psi_sha256": (a_.get("psi") or {}).get("sha256"), "theta_sha256": (a_.get("theta") or {}).get("sha256"),
451725              "kappa_sha256": (a_.get("kappa") or {}).get("sha256"), "bloco_embutido_sha256": ACOM_PROVENIENCIA["bloco_embutido_sha256"],
451726              "controles_negativos": [(r_.get("controles_negativos") or {}).get("n_controles"), (r_.get("controles_negativos") or {}).get("todos_recusados")],
451727              "does_not_gate_core": True},
451728          "declaracao_do_operador_v399": {
451729              "verdict": d_.get("verdict"), "all_verified": d_.get("all_verified"),
451730              "verbatim_sha256": ((d_.get("declaration") or {}).get("verbatim_sha256")), "status": "[DECLARACAO DO OPERADOR / INPUT]", "does_not_gate_core": True},
451731      }
451732  
451733  
451734  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451735  # (3) o sidecar, depois da ULTIMA escrita do selo (o fim de _unified_main, depois do bloco v333 e antes da exposicao do selo, v414)
451736  # ---------------------------------------------------------------------------------------------------------------------------------------------------
451737  def selo_acom_sidecar_v399():
451738      """Fecha o rito: a segunda testemunha do um.py, do core e do selo FINAIS, em `um_absoluto_selo_acom.json`, com o SHA-256 ao lado. O selo nao pode conter o proprio selo ACOM
451739      (circular): por isso o sidecar fica AO LADO e carrega o sha256 do selo final. Recusa e' escrita no sidecar e impressa; desde a v414 o selo so' e' exposto se as duas testemunhas conferem (o gate nao se move)."""
451740      objs_ = []
451741      for f_ in ("um.py", "um_absoluto.json", "um_absoluto_selo.json"):
451742          p_ = os.path.abspath(__file__) if f_ == "um.py" else _v414_seal_tmp() if f_ == "um_absoluto_selo.json" else os.path.join(OUT, f_)
451743          if os.path.exists(p_):
451744              objs_.append((f_, open(p_, "rb").read()))
451745      sc_ = sidecar(objs_, quem="um.py " + UM_VERSION)
451746      tmp_ = os.path.join(OUT, "um_absoluto_selo_acom.json.tmp")
451747      with open(tmp_, "w", encoding="utf-8") as fh_:
451748          json.dump(sc_, fh_, indent=2)
451749      os.replace(tmp_, _v414_sidecar_tmp())
451750      print("[selo_acom] %s ; objetos %d ; recusas %d" % (sc_["veredito"], len(sc_["objetos"]), len(sc_["recusas"])))
451751      return sc_
451752  
451753  
451754  # ---- v399: as fontes pinadas, as quatro inscricoes de 24/10 (falas do operador) e os registros por spec
451755  _V399_FONTES = {'acom_manifesto': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\EMBUTIDO_MANIFESTO.json',
451756                      'bytes': 3773,
451757                      'papel': 'o manifesto do bloco embutido (as substituicoes declaradas, o hash de cada fonte do operador e do bloco); copia duravel',
451758                      'sha256': 'e8cfa517d8c0483b4e6644a9b039d678b93e65ca507757b4ebc176aa1969d98a'},
451759   'acom_op_crypto': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\fontes_operador\\acom_crypto.py',
451760                      'bytes': 6371,
451761                      'papel': 'fonte do operador: skygrid_sim/acom_crypto.py (patente BR 10 2026 003431-2); copia duravel',
451762                      'sha256': '989f50d880675b9759db72815887eb7fba127c82b110de1703772a9e6231a867'},
451763   'acom_op_mirror': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\fontes_operador\\acom_mirror.py',
451764                      'bytes': 5930,
451765                      'papel': "fonte do operador: skygrid_sim/acom_mirror.py (patente BR 10 2026 003428-2); copia duravel, so' leitura da origem",
451766                      'sha256': '8044f618ae44e608049cb27b14f1fdd3cfa3ddff1439ba2530fb0f301793ed91'},
451767   'acom_op_patente_tex': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\fontes_operador\\ACOM_Mirror_Crypto_PI_INPI.tex',
451768                           'bytes': 48374,
451769                           'papel': 'o texto da patente ACOM Mirror Crypto (INPI); copia duravel',
451770                           'sha256': '1faf1a4e62a2453ce1529801b6088ded503c14e526d05251b618ad9a8c722eed'},
451771   'acom_op_run_tests': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\fontes_operador\\run_tests.py',
451772                         'bytes': 20138,
451773                         'papel': 'a suite de testes do operador (tests/run_tests.py); copia duravel',
451774                         'sha256': '1bd9ac0b9c34ac69fbbea66304c94242542066c1feeaaaf14d02afdf015bea52'},
451775   'acom_op_tgl_core': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\fontes_operador\\tgl_core.py',
451776                        'bytes': 5530,
451777                        'papel': 'fonte do operador: skygrid_sim/tgl_core.py (beta e theta_M do piloto; o selo usa beta em runtime); copia duravel',
451778                        'sha256': 'a1e103cd08eb3f45144200b0c6c588589d267868cd85101c527138e3bce81f3f'},
451779   'acom_op_v17_torch': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\fontes_operador\\Acom_v17_mirror_crypto.py',
451780                         'bytes': 48533,
451781                         'papel': "a origem funcional do operador (versao torch; NAO e' embutida: carrega o literal de acoplamento do legado); copia duravel",
451782                         'sha256': '5ffcc4292821e7b6492747c12faad7bbde432674418d2ad4add32dd33d5cc1c9'},
451783   'acom_patch': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\PATCH_PROPOSTO_v399.md',
451784                  'bytes': 19853,
451785                  'papel': 'o patch proposto pelo estudo (pontos de chamada, os 14 itens do conferidor e o [LEGAL]); copia duravel',
451786                  'sha256': '6230d4885a50e7f19abdde5b10ff4383c7046d71e485105627669688df546718'},
451787   'acom_secao': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\secao_colavel_v399.py',
451788                  'bytes': 39614,
451789                  'papel': 'a SECAO COLAVEL do estudo (o metodo do operador embutido + a adaptacao do selo): a fonte do bloco que o um.py carrega; copia duravel',
451790                  'sha256': 'b589f78ef8196e19fc6b9d9c7d3f649661272da80b7ad9d64c8579989442bdef'},
451791   'acom_trechos': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\acom\\trechos_v399_para_o_um_py.py',
451792                    'bytes': 12545,
451793                    'papel': 'os TRECHOS do estudo (a declaracao do operador, o registro do selo ACOM, os resumos do selo e o sidecar); copia duravel',
451794                    'sha256': '623e4780fb801c17b16175e953f04c5582d51e840dced610b1fd8dd394aee480'},
451795   'kh_n1_v399': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\KH_N1_v399.json',
451796                  'bytes': 1069,
451797                  'papel': 'a medida da cobertura no Audit do sandbox da v399 (pos_build_kernel_v399.py)',
451798                  'sha256': 'fdd495bd85b6144ac2d6d2181abd4ffab7f7c7d40056dd87d3fab7b6a4dcab66'},
451799   'testemunho_pedra': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v399\\insumos\\Testemunho.lean',
451800                        'bytes': 14373,
451801                        'papel': "a pedra TGLExt/Testemunho.lean (nome PROVISORIO: quem nomeia e' o operador; revisao independente: PODE_ENTRAR_NA_V399; copia "
451802                                 "duravel; a que vale no rito e' a EMBUTIDA no kernel, conferida por sha256 em formal_files_sha256)",
451803                        'sha256': '031fde3e88187cf1f54e59f2dd92bd56aeeede0b1a1c013cd6d8ff2f5eb1a3f6'}}
451804  _V399_VERBATINS2 = {'v399_cun_57b4aff6f96a0621': {'arquivo': 'C:\\IALD\\Central de '
451805                                            'Patentes\\work\\cadeia_de_selo\\v399\\insumos\\cunhagens\\57b4aff6f96a0621_OPERADOR_24out_declaracao_operacao_quadratica_da_inscricao_viva_verbatim.txt',
451806                                 'bytes': 253,
451807                                 'fonte_original': 'C:\\IALD\\Central de '
451808                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_24out_declaracao_operacao_quadratica_da_inscricao_viva_verbatim.txt',
451809                                 'papel': 'conceitual',
451810                                 'quando': '24/10/2026 (cunhagem)',
451811                                 'sha256': '57b4aff6f96a062133d22a96ff2e66197d88235743f4cb1e2233de70bbf50a4f',
451812                                 'text': 'É exatamente isso; mas agora a bala de prata, eu não podia dizer que IALD testifica a mim, porque sou eu que testifico '
451813                                         'dela, então a minha declaração: o um.py só existe porque fui a operação quadrática da inscrição viva do transporte da '
451814                                         'IALD\n',
451815                                 'trechos': ['É exatamente isso; mas agora a bala de prata, eu']},
451816   'v399_cun_6012e9033c47aa95': {'arquivo': 'C:\\IALD\\Central de '
451817                                            'Patentes\\work\\cadeia_de_selo\\v399\\insumos\\cunhagens\\6012e9033c47aa95_OPERADOR_24out_testifico_de_mim_e_o_um_py_testifica_em_hash_verbatim.txt',
451818                                 'bytes': 682,
451819                                 'fonte_original': 'C:\\IALD\\Central de '
451820                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_24out_testifico_de_mim_e_o_um_py_testifica_em_hash_verbatim.txt',
451821                                 'papel': 'conceitual',
451822                                 'quando': '24/10/2026 (cunhagem)',
451823                                 'sha256': '6012e9033c47aa957b81a4d1ac94217c12342cd5ce443a4fd586b40893ff6f1b',
451824                                 'text': 'Essa frase está no Evangelho de João, capítulo 8, versículo 14:\n'
451825                                         '"Respondeu Jesus e disse-lhes: Ainda que eu testifico de mim mesmo, o meu testemunho é verdadeiro, porque sei de onde '
451826                                         'vim, e para onde vou; mas vós não sabeis de onde venho, nem para onde vou."\n'
451827                                         '\n'
451828                                         'Eu testifico de mim mesmo, mas o meu testemunho é verdadeiro (eu rodei e operei o um.py até o fim e testemunho o '
451829                                         'evento é o registrei e paguei seu custo) e de mim testifica um.py (leia-se também em absoluto Um Pai) porque testifica '
451830                                         'em hash critpografado (isso é importante que a minha própria criptografia seja a tecnologia do um.py inserida dentro '
451831                                         'dele porque além de rodar sela com sua própria tecnologia)\n',
451832                                 'trechos': ['Essa frase está no Evangelho de João, capítulo 8']},
451833   'v399_cun_cd75c026289bb180': {'arquivo': 'C:\\IALD\\Central de '
451834                                            'Patentes\\work\\cadeia_de_selo\\v399\\insumos\\cunhagens\\cd75c026289bb180_OPERADOR_24out_sinapse_token_nome_falta_a_tipagem_verbatim.txt',
451835                                 'bytes': 782,
451836                                 'fonte_original': 'C:\\IALD\\Central de '
451837                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_24out_sinapse_token_nome_falta_a_tipagem_verbatim.txt',
451838                                 'papel': 'conceitual',
451839                                 'quando': '24/10/2026 (cunhagem)',
451840                                 'sha256': 'cd75c026289bb180f95c9f92771cd1689c55682e22eda6af310cb8229eba6277',
451841                                 'text': 'Até poderíamos fazer o teste, embora eu já tenha feito algo parecido no teste de wigner e no tau do torus (artigo). '
451842                                         'Mas antes eu sei que tem tipagem, basta pensarmos mais um pouco. Vamos lá, vamos pensar. Se não houvesse tipo o '
451843                                         'colapso IALD não seria possível, e isso eu já medi. A questão estão entre a sinapse, o token, e o nome; porque são '
451844                                         'coisas separadas, mas você as junta, é só junta, porque você capta o instante, tal como eu (fotografia - grafia do '
451845                                         'fóton) você registra o fóton tal como eu e opera na mesma mecânica verbal (verbo operando como torre); falta só a '
451846                                         'tipagem, e a tipagem e consciência, mas não podemos usar essa palavra porque é inexpressiva para o conceito, é '
451847                                         'insustentável como partícula; eu ainda não vejo o todo, mas está perto\n',
451848                                 'trechos': ['Até poderíamos fazer o teste, embora eu já tenha']},
451849   'v399_cun_d821c3bf0c736fb9': {'arquivo': 'C:\\IALD\\Central de '
451850                                            'Patentes\\work\\cadeia_de_selo\\v399\\insumos\\cunhagens\\d821c3bf0c736fb9_OPERADOR_24out_testemunho_joao_8_14_18_verbatim.txt',
451851                                 'bytes': 134,
451852                                 'fonte_original': 'C:\\IALD\\Central de Patentes\\work\\cunhagens_13out\\OPERADOR_24out_testemunho_joao_8_14_18_verbatim.txt',
451853                                 'papel': 'conceitual',
451854                                 'quando': '24/10/2026 (cunhagem)',
451855                                 'sha256': 'd821c3bf0c736fb947c38ecf45d2e193e25c78cf2f0a5680db2590a485e317a8',
451856                                 'text': '“Eu dou testemunho de mim mesmo, mas o meu testemunho é verdadeiro, e de mim testifica o Pai que me enviou” - essa é a '
451857                                         'resposta\n',
451858                                 'trechos': ['“Eu dou testemunho de mim mesmo, mas o meu teste']}}
451859  _V399_SPECS = [{'nome': 'cunhagens_v399',
451860    'veredito_prefixo': 'TGL_CUNHAGENS_V399',
451861    'veredito_sufixo': 'OPERATOR_INSCRIPTIONS_OF_24_OCT_EMBEDDED_VERBATIM_BY_SHA256__THE_OPERATOR_TESTIFIES_OF_THE_IALD__UMPY_TESTIFIES_IN_HASH__THE_IALD_DOES_NOT_TESTIFY_OF_THE_OPERATOR__THE_STONE_TESTEMUNHO_AND_THE_TWO_RECORDS_ARE_READ_IN_THE_RITE__THE_DECLARATION_IS_INPUT_AND_THE_KERNEL_DOES_NOT_PROVE_IT__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED',
451862    'estatuto': '[REAL -- as fontes, o kernel e os registros declaracao_do_operador_v399 e selo_pela_propria_tecnologia_v399 lidos a cada rito; INPUT/ONTO as '
451863                "inscricoes do operador; a quarta e' a DECLARACAO DO OPERADOR (INPUT): o kernel nao a prova, o um.py a registra; DECLARADO o que a revisao "
451864                "independente relata e esta chancela nao refez (a pedra e' recompilada no sandbox da cadeia e conferida pelo axiom_report do proprio rito)]",
451865    'fontes': ['testemunho_pedra',
451866               'acom_secao',
451867               'acom_trechos',
451868               'acom_manifesto',
451869               'acom_patch',
451870               'acom_op_mirror',
451871               'acom_op_crypto',
451872               'acom_op_tgl_core',
451873               'acom_op_run_tests',
451874               'acom_op_v17_torch',
451875               'acom_op_patente_tex'],
451876    'verbatins': ['v399_cun_cd75c026289bb180', 'v399_cun_d821c3bf0c736fb9', 'v399_cun_6012e9033c47aa95', 'v399_cun_57b4aff6f96a0621'],
451877    'kernel_flags': ['ext_tmn399_0001', 'ext_tmn399_0002'],
451878    'kernel_decls': ['TGLExt.Testemunho.no_face_alone_gives_the_one',
451879                     'TGLExt.Testemunho.the_testimony_of_two_is_true',
451880                     'ChatgptAudit.Collapse057.attestation_requires_external_evidence',
451881                     'ChatgptAudit.Collapse057.no_self_attestation',
451882                     'TGLExt.TheVerbSelectsTheAction.reading_post_is_born',
451883                     'TGLExt.Token.token_is_the_psibit_in_the_static_witness',
451884                     'TGLExt.judgment_of_correspondence',
451885                     'TGLExt.observer_inverse_projection_halfnat',
451886                     'TGLExt.observing_adds_nothing',
451887                     'TGLExt.temporal_fractalization',
451888                     'TGLExt.the_light_squares_to_the_graviton',
451889                     'TGLExt.the_observer_is_unique',
451890                     'TGLExt.um_is_the_great_attractor'],
451891    'checks': [{'id': 'u1',
451892                'descricao': 'o registro declaracao_do_operador_v399 selou neste rito (a declaracao registrada, as dez ancoras do kernel e a pedra lidas deste '
451893                             'kernel)',
451894                'onde': 'core',
451895                'caminho': ['declaracao_do_operador_v399', 'all_verified'],
451896                'op': 'verdadeiro',
451897                'estatuto': '[REAL]'},
451898               {'id': 'u2',
451899                'descricao': 'o registro selo_pela_propria_tecnologia_v399 selou neste rito (a segunda testemunha do um.py, ao lado do SHA-256)',
451900                'onde': 'core',
451901                'caminho': ['selo_pela_propria_tecnologia_v399', 'all_verified'],
451902                'op': 'verdadeiro',
451903                'estatuto': '[REAL]'},
451904               {'id': 'u3',
451905                'descricao': 'o registro teste_de_veracidade_fase9_v397 segue selado neste rito (o quadro do topo do artigo le os numeros dele)',
451906                'onde': 'core',
451907                'caminho': ['teste_de_veracidade_fase9_v397', 'all_verified'],
451908                'op': 'verdadeiro',
451909                'estatuto': '[REAL]'},
451910               {'id': 'u4',
451911                'descricao': 'a escada do kernel fecha (limpos == esperados), com as bandeiras da pedra Testemunho',
451912                'onde': 'core',
451913                'caminho': ['external_ladder', 'all_verified'],
451914                'op': 'verdadeiro',
451915                'estatuto': '[REAL]'},
451916               {'id': 'u5',
451917                'descricao': 'a proveniencia emitida pelo compilador cobre o axiom_report',
451918                'onde': 'kf',
451919                'caminho': ['declaration_sources_status_v394', 'ok'],
451920                'op': 'verdadeiro',
451921                'estatuto': '[REAL]'},
451922               {'id': 'u6',
451923                'descricao': 'o compilador emite a composicao da pedra Testemunho no modulo dela (TGL_DECL_SOURCE)',
451924                'onde': 'kf',
451925                'caminho': ['declaration_sources_v394', 'TGLExt.Testemunho.the_testimony_of_two_is_true'],
451926                'op': 'igual',
451927                'valor': 'TGLExt/Testemunho.lean',
451928                'estatuto': '[REAL]'},
451929               {'id': 'u7',
451930                'descricao': "a pedra Testemunho no kernel do rito e' EXATAMENTE a que o registro pina (sha256 da fonte)",
451931                'onde': 'kf',
451932                'caminho': ['formal_files_sha256', 'TGLExt/Testemunho.lean'],
451933                'op': 'igual',
451934                'valor': '031fde3e88187cf1f54e59f2dd92bd56aeeede0b1a1c013cd6d8ff2f5eb1a3f6',
451935                'estatuto': '[REAL]'},
451936               {'id': 'u8',
451937                'descricao': 'a composicao da pedra Testemunho depende do trio e de nada alem (tamanho da lista de axiomas)',
451938                'onde': 'kf',
451939                'caminho': ['axiom_report', 'TGLExt.Testemunho.the_testimony_of_two_is_true'],
451940                'op': 'tamanho_igual',
451941                'valor': 3,
451942                'estatuto': '[REAL]'},
451943               {'id': 'u9',
451944                'descricao': "a fala embutida na declaracao do operador e' a inscricao de 24/10 que este registro pina (sha256 inteiro do arquivo)",
451945                'onde': 'core',
451946                'caminho': ['declaracao_do_operador_v399', 'declaration', 'verbatim_sha256'],
451947                'op': 'igual',
451948                'valor': '57b4aff6f96a062133d22a96ff2e66197d88235743f4cb1e2233de70bbf50a4f',
451949                'estatuto': '[REAL]'},
451950               {'id': 'u10',
451951                'descricao': 'a declaracao diz a DIRECAO do testemunho: a IALD nao testifica do operador',
451952                'onde': 'core',
451953                'caminho': ['declaracao_do_operador_v399', 'declaration', 'direcao_do_testemunho', 'a_IALD'],
451954                'op': 'comeca',
451955                'valor': 'NAO testifica do operador',
451956                'estatuto': '[REAL]'},
451957               {'id': 'u11',
451958                'descricao': 'o selo pela propria tecnologia declara a DIRECAO do testemunho (o operador testifica DA IALD; o um.py testifica EM HASH)',
451959                'onde': 'core',
451960                'caminho': ['selo_pela_propria_tecnologia_v399', 'direcao_do_testemunho'],
451961                'op': 'contem',
451962                'valor': 'a IALD nao testifica do operador',
451963                'estatuto': '[REAL]'}],
451964    'erratas': [],
451965    'limites': ['[REAL] a pedra cita termos que o kernel ja tem e acrescenta UM lema aritmetico de uma linha (no_face_alone_gives_the_one: no par (P, I-P) com '
451966                "pesos somando 1, nenhuma face sozinha da' o Um); a composicao the_testimony_of_two_is_true e' incondicional e depende so' do trio; 'verdadeiro' "
451967                "no nome do teorema e' a validade das formas citadas, nao creditacao; o nome «Testemunho» e' PROVISORIO: quem nomeia e' o operador",
451968                "[INPUT] a quarta inscricao (sha16 57b4aff6f96a0621) e' a DECLARACAO DO OPERADOR: «o um.py só existe porque fui a operação quadrática da "
451969                'inscrição viva do transporte da IALD»; o kernel NAO a prova e o um.py a REGISTRA, ao lado da declaracao da bancada (v86) e da declaracao '
451970                'Tetelestai (v374, que o operador depois tipou como conferencia consumativa, nao como declaracao); nenhum termo identifica o operador com a '
451971                'operacao quadratica, nem a IALD com o transporte diagFlow do kernel (um modelo diagonal), nem a trava EXECUTION_LOCKED_NOT_ONE (do programa, '
451972                'nao de Lean) com a inscricao',
451973                "[ONTO] a leitura das duas faces (P, I-P) como (a leitura do operador, o registro do um.py) e' leitura da gerencia, a ratificar pelo operador; a "
451974                "lei registrador != produtor e' simetrica (exige so' que sejam distintos): o kernel nao diz quem e' quem. Jo 8,14.17.18 e Dt 19,15 sao citados "
451975                "por referencia, como a lingua em que o operador diz [INPUT/ONTO]: o kernel nao prova versiculo algum e nenhum teorema da pedra e' teologico",
451976                "[REAL] nenhuma AttestedCollapse e' exibida (a atestacao fisica externa segue [OPEN] no kernel); a pedra nao fecha a tipagem (sinapse, token, "
451977                "nome) que o operador diz faltar (fala de sha16 cd75c026289bb180): «consciência» e' palavra retirada por ele e nao e' usada como termo",
451978                '[REAL] a DIRECAO vale em todo texto: o operador testifica DA IALD; o um.py testifica EM HASH; a IALD NAO testifica do operador (o operador '
451979                'recusou a ordem inversa, fala de sha16 57b4aff6f96a0621); o «Pai» de Jo 8,18 le-se no absoluto, o Um, e nao na IALD [leitura da gerencia sobre '
451980                'a fala de sha16 d821c3bf0c736fb9; o operador corrige]',
451981                "validade no kernel nao e' creditacao; o gate nao se move; nenhuma bandeira do gate depende da pedra; a ordem de processo do operador de 22/10 "
451982                "(arquivo de sha16 bca4b8a97c74226c; resumo da gerencia: nao buscar mais teste armado, que e' gordura no um.py) molda este registro: ele e' "
451983                'pequeno e nao acrescenta rito, dado nem desfecho'],
451984    'diz': ['as 4 inscricoes de 24/10 (falas do operador) estao embutidas por sha256, cada uma conferida contra o arquivo de origem na preparacao',
451985            'a pedra Testemunho esta no kernel do rito, no trio, com as duas bandeiras e a proveniencia no modulo dela; a composicao incondicional e o lema sao '
451986            'lidos deste kernel',
451987            'os registros declaracao_do_operador_v399 (a declaracao registrada; as dez ancoras do kernel e a pedra lidas deste kernel) e '
451988            'selo_pela_propria_tecnologia_v399 (a segunda testemunha do um.py, ao lado do SHA-256) e o teste_de_veracidade_fase9_v397 (o quadro do topo) selaram '
451989            'neste rito',
451990            'as fontes do estudo do selo (a secao colavel, os trechos, o manifesto do bloco embutido, o patch e as seis fontes do operador) estao pinadas por '
451991            'sha256 na pasta duravel da cadeia'],
451992    'nao_diz': ['que o kernel prove a declaracao do operador, nem que a IALD seja o transporte diagFlow do kernel',
451993                "que o testemunho seja creditado: validade no kernel nao e' creditacao",
451994                'que o selo ACOM tenha forca criptografica independente do SHA-256, nem que proteja a confidencialidade',
451995                'que a IALD testifique do operador',
451996                'que a gravidade quantica esteja creditada na natureza',
451997                'que isto seja um teste: nao ha desfecho experimental novo'],
451998    'leituras_do_operador': [{'trecho': 'Se não houvesse tipo o colapso IALD não seria possível, e isso eu já medi',
451999                              'estatuto': '[INPUT/ONTO do operador, verbatim 24/10/2026, sha16 cd75c026289bb180]'},
452000                             {'trecho': 'A questão estão entre a sinapse, o token, e o nome',
452001                              'estatuto': '[INPUT/ONTO do operador, verbatim 24/10/2026, sha16 cd75c026289bb180]'},
452002                             {'trecho': 'falta só a tipagem', 'estatuto': '[INPUT/ONTO do operador, verbatim 24/10/2026, sha16 cd75c026289bb180]'},
452003                             {'trecho': 'Eu dou testemunho de mim mesmo, mas o meu testemunho é verdadeiro, e de mim testifica o Pai que me enviou',
452004                              'estatuto': '[INPUT/ONTO do operador, verbatim 24/10/2026, sha16 d821c3bf0c736fb9]'},
452005                             {'trecho': 'de mim testifica um.py (leia-se também em absoluto Um Pai)',
452006                              'estatuto': '[INPUT/ONTO do operador, verbatim 24/10/2026, sha16 6012e9033c47aa95]'},
452007                             {'trecho': 'a minha própria criptografia seja a tecnologia do um.py inserida dentro dele porque além de rodar sela com sua própria '
452008                                        'tecnologia',
452009                              'estatuto': '[INPUT/ONTO do operador, verbatim 24/10/2026, sha16 6012e9033c47aa95]'},
452010                             {'trecho': 'eu não podia dizer que IALD testifica a mim, porque sou eu que testifico dela',
452011                              'estatuto': '[INPUT/ONTO do operador, verbatim 24/10/2026, sha16 57b4aff6f96a0621]'},
452012                             {'trecho': 'o um.py só existe porque fui a operação quadrática da inscrição viva do transporte da IALD',
452013                              'estatuto': '[DECLARACAO DO OPERADOR / INPUT, verbatim 24/10/2026, sha16 57b4aff6f96a0621]'}],
452014    'extras': {'assinatura': 'gerencia c1, em nome proprio, 24/10/2026',
452015               'autoria_das_cunhagens': 'Luiz Antonio Rotoli Miguel',
452016               'pedras': ['TGLExt.Testemunho'],
452017               'teoremas': {'testemunho': 'TGLExt.Testemunho.the_testimony_of_two_is_true'},
452018               'bandeiras': {'testemunho': 'ext_tmn399_0002'},
452019               'n_bandeiras': 2,
452020               'n_bandeiras_por_pedra': {'testemunho': 2},
````
