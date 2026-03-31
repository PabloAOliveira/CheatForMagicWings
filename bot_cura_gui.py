import tkinter as tk
from tkinter import messagebox
import threading
import time
import mss
import numpy as np
import cv2
import pydirectinput
import sys
import os

# --- HSV verde da barra (ajuste fino se mudar resolução/Gamma) ---
L_GREEN = np.array([35, 80, 80])
U_GREEN = np.array([92, 255, 255])

# --- CONFIGURAÇÕES DE PRODUÇÃO / SEGURANÇA ---
TECLA_CURA = 'f4'
GATILHO_CURA = 0.60  # Cura quando vida <= 60% (barra)
VELOCIDADE_MONITORAMENTO = 0.008  # ~120 verificações/s (ajuste se CPU subir demais)
# Entre um F4 e o próximo: só evita duplo disparo no mesmo instante; mantém spam sob dano
INTERVALO_MINIMO_ENTRE_CURAS = 0.045
# Label de % não precisa atualizar a cada frame (libera o Tk)
INTERVALO_ATUALIZACAO_UI = 0.05
# Efeito visual “CURANDO” no máximo a cada X s (evita fila gigante no main thread)
INTERVALO_MINIMO_FLASH_UI = 0.25

# Nome do arquivo de template que o usuário deve ter
NOME_TEMPLATE = "barra_vida_template.png"

# Template matching: vídeo YouTube / escala diferente exige limiar mais baixo + multi-escala
CONF_TEMPLATE_MINIMA = 0.68
# Fatores de escala do template (largura da barra muda com resolução / janela)
ESCALAS_TEMPLATE = [
    0.42, 0.48, 0.55, 0.62, 0.70, 0.78, 0.85, 0.92, 1.0, 1.08, 1.15, 1.22, 1.30,
]
# Área de busca (canto superior esquerdo do monitor)
BUSCA_LARGURA = 720
BUSCA_ALTURA = 420

# --- PALETA DE CORES PROFISSIONAL ---
COR_FUNDO = "#121212"      # Preto fosco
COR_TEXTO = "#e0e0e0"      # Branco suave
COR_ACESSO = "#0078d4"     # Azul Windows
COR_SUCESSO = "#2ecc71"    # Verde vivo
COR_ALERTA = "#f1c40f"     # Amarelo/Dano

def resource_path(relative_path):
    """ Função auxiliar para lidar com caminhos de arquivos ao compilar em EXE """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def _bgra_para_hsv(bgra: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def _mascara_verde(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, L_GREEN, U_GREEN)


_KERNEL_BARRA_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))


def _mascara_barra_fechada(mask: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL_BARRA_CLOSE)


def largura_preenchimento_verde(mask_binaria: np.ndarray) -> int:
    """
    Estima o quanto da barra está cheio pela largura do verde, usando só
    faixas no topo e na base da ROI — o miolo costuma ter números brancos.
    """
    h, w = mask_binaria.shape[:2]
    if h < 8 or w < 4:
        return 0
    faixa = max(2, h // 5)
    topo = mask_binaria[:faixa, :]
    base = mask_binaria[h - faixa : h, :]
    slim = np.vstack([topo, base])
    col_sum = np.sum(slim, axis=0)
    thr = max(1.0, 0.12 * float(slim.shape[0]))
    cols = np.nonzero(col_sum >= thr)[0]
    if cols.size == 0:
        return 0
    return int(cols[-1] - cols[0] + 1)


def _melhor_match_template_multiescala(
    cinza_tela: np.ndarray, template_cinza: np.ndarray
) -> tuple[tuple[int, int], tuple[int, int], float] | None:
    """Retorna (x, y), (largura, altura) do template na escala vencedora, ou None."""
    melhor_val = -1.0
    melhor_loc: tuple[int, int] | None = None
    melhor_wh: tuple[int, int] | None = None
    th0, tw0 = template_cinza.shape[:2]
    sh, sw = cinza_tela.shape[:2]
    for escala in ESCALAS_TEMPLATE:
        nh = max(6, int(round(th0 * escala)))
        nw = max(12, int(round(tw0 * escala)))
        if nh > sh or nw > sw:
            continue
        tpl = cv2.resize(
            template_cinza,
            (nw, nh),
            interpolation=cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR,
        )
        res = cv2.matchTemplate(cinza_tela, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > melhor_val:
            melhor_val = float(max_val)
            melhor_loc = (int(max_loc[0]), int(max_loc[1]))
            melhor_wh = (nw, nh)
    if melhor_loc is None or melhor_wh is None or melhor_val < CONF_TEMPLATE_MINIMA:
        return None
    return melhor_loc, melhor_wh, melhor_val


def _roi_barra_por_cor_canto_superior(bgra: np.ndarray) -> dict | None:
    """
    Fallback sem template: maior retângulo verde “largo” no topo da região.
    Ajuda em vídeo (compressão) ou quando o PNG não bate com a escala na tela.
    """
    hsv = _bgra_para_hsv(bgra)
    mask = _mascara_verde(hsv)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3)),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = mask.shape[:2]
    candidatos: list[tuple[int, int, int, int, float]] = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if ch < 5 or cw < min(36, W // 6):
            continue
        if cw / float(max(ch, 1)) < 2.2:
            continue
        if y > H * 0.42:
            continue
        candidatos.append((y, cw, ch, x, y, cw, ch))
    if not candidatos:
        return None
    candidatos.sort(key=lambda t: (t[0], -t[1]))
    _, _, _, x, y, cw, ch = candidatos[0]
    return {"top": int(y), "left": int(x), "width": int(cw), "height": int(ch)}


class AssistenteCuraPro:
    def __init__(self, root):
        self.root = root
        self.root.title("Magic Wings - Assistente de Cura Pro Ultra")
        self.root.geometry("460x680")
        self.root.configure(bg=COR_FUNDO)
        self.root.attributes("-topmost", True) # Janela sempre visível

        self.bot_rodando = False
        self.calibrado = False
        self.barra_roi = None  # dict mss: top, left, width, height
        self.max_largura_verde = 0  # largura do preenchimento com HP cheio (px)
        self.thread_bot = None
        self._ultimo_flash_cura = 0.0

        # --- UI DESIGN PROFISSIONAL ---
        self.header = tk.Label(root, text="CONTROLE DE SAÚDE", font=("Segoe UI", 16, "bold"), 
                               bg=COR_FUNDO, fg=COR_TEXTO)
        self.header.pack(pady=20)

        # Quadro de Status Gigante (A "Flag")
        self.frame_flag = tk.Frame(root, bg="#222", bd=1, relief="flat")
        self.frame_flag.pack(pady=10, padx=25, fill="x")
        
        self.lbl_status_principal = tk.Label(self.frame_flag, text="SISTEMA: OFFLINE", font=("Segoe UI", 14, "bold"), 
                                             bg="#222", fg="#777")
        self.lbl_status_principal.pack(pady=20)

        # Área de Dados e Limite
        self.frame_dados = tk.Frame(root, bg=COR_FUNDO)
        self.frame_dados.pack(pady=10, padx=25, fill="x")
        
        tk.Label(self.frame_dados, text=f"Tecla de Cura: [{TECLA_CURA.upper()}]", font=("Consolas", 10), bg=COR_FUNDO, fg="#aaa").pack(side=tk.LEFT)
        self.lbl_info_hp = tk.Label(self.frame_dados, text="Limite: 60% | Vida: ---", font=("Consolas", 10, "bold"), bg=COR_FUNDO, fg="#aaa")
        self.lbl_info_hp.pack(side=tk.RIGHT)

        # Botões
        self.frame_botoes = tk.Frame(root, bg=COR_FUNDO)
        self.frame_botoes.pack(side=tk.BOTTOM, pady=25, padx=25, fill="x")
        
        self.btn_iniciar = tk.Button(self.frame_botoes, text="ATIVAR SISTEMA", font=("Segoe UI", 10, "bold"),
                                      bg=COR_ACESSO, fg="white", relief="flat", height=2,
                                      command=self.iniciar_thread)
        self.btn_iniciar.pack(fill="x", pady=5)
        
        self.btn_parar = tk.Button(self.frame_botoes, text="DESLIGAR", font=("Segoe UI", 10, "bold"),
                                    bg="#333", fg="white", relief="flat", height=2,
                                    state=tk.DISABLED, command=self.parar_bot)
        self.btn_parar.pack(fill="x", pady=5)

    def iniciar_thread(self):
        if not self.bot_rodando:
            self.bot_rodando = True
            self.btn_iniciar.config(state=tk.DISABLED)
            self.btn_parar.config(state=tk.NORMAL)
            self.thread_bot = threading.Thread(target=self.loop_principal, daemon=True)
            self.thread_bot.start()

    def parar_bot(self):
        self.bot_rodando = False
        self.calibrado = False
        self.btn_iniciar.config(state=tk.NORMAL)
        self.btn_parar.config(state=tk.DISABLED)
        self.lbl_status_principal.config(text="SISTEMA: OFFLINE", fg="#777", bg="#222")

    def piscar_cura(self):
        """ Efeito visual laranja brilhante quando o F4 é pressionado """
        self.lbl_status_principal.config(text=">> CURANDO [F4] <<", fg="black", bg=COR_ALERTA)
        self.root.after(700, lambda: self.lbl_status_principal.config(text="MONITORANDO VIDA...", fg=COR_SUCESSO, bg="#222"))

    def loop_principal(self):
        self.root.after(0, self.lbl_status_principal.config, {"text": "CALIBRANDO AUTO...", "fg": "#0078d4"})
        
        with mss.mss() as sct:
            # 1. AUTO-LOCALIZAÇÃO DA BARRA (Template Matching)
            # Tenta carregar o template que você forneceu (image_6.png compilado ou na pasta)
            path_template = resource_path(NOME_TEMPLATE)
            template = cv2.imread(path_template, cv2.IMREAD_GRAYSCALE)
            
            if template is None:
                self.root.after(0, messagebox.showerror, "Erro Crítico", f"O arquivo '{NOME_TEMPLATE}' não foi encontrado.\nO bot precisa dele para calibrar.")
                self.parar_bot()
                return

            regiao_busca = {
                "top": 0,
                "left": 0,
                "width": BUSCA_LARGURA,
                "height": BUSCA_ALTURA,
            }
            for _ in range(24):
                img_scan = np.array(sct.grab(regiao_busca))
                frame_gray = cv2.cvtColor(
                    cv2.cvtColor(img_scan, cv2.COLOR_BGRA2BGR), cv2.COLOR_BGR2GRAY
                )
                hit = _melhor_match_template_multiescala(frame_gray, template)
                if hit is not None:
                    (x, y), (tw, th), conf = hit
                    self.barra_roi = {
                        "top": y,
                        "left": x,
                        "width": tw,
                        "height": th,
                    }
                    self.calibrado = True
                    break
                roi_cor = _roi_barra_por_cor_canto_superior(img_scan)
                if roi_cor is not None:
                    self.barra_roi = roi_cor
                    self.calibrado = True
                    break
                time.sleep(0.35)

            if not self.calibrado:
                self.root.after(
                    0,
                    self.lbl_status_principal.config,
                    {
                        "text": "ERRO AUTO-MAPEAMENTO",
                        "fg": "red",
                    },
                )
                self.root.after(
                    0,
                    messagebox.showinfo,
                    "Não encontrou a barra",
                    "Dicas:\n"
                    "• YouTube: use tela cheia (F11) e qualidade alta; vídeo comprimido piora o match.\n"
                    "• Gere de novo o barra_vida_template.png recortando só a barra verde na MESMA escala que na tela.\n"
                    "• Ou teste com o cliente do jogo em janela — é o cenário ideal.\n"
                    "• Evite sobrepor outra janela no canto superior esquerdo.",
                )
                self.root.after(1000, lambda: self.parar_bot())
                return

            # 2. Referência com HP cheio: largura do verde (independe de 3065 ou 99999)
            self.root.after(0, self.lbl_status_principal.config, {"text": "MEDINDO HP CHEIO (largura)...", "fg": "#0078d4"})
            time.sleep(0.25)
            raw_full = np.array(sct.grab(self.barra_roi))
            hsv_full = _bgra_para_hsv(raw_full)
            mask_full = _mascara_barra_fechada(_mascara_verde(hsv_full))
            self.max_largura_verde = largura_preenchimento_verde(mask_full)
            if self.max_largura_verde < 8:
                self.root.after(0, self.lbl_status_principal.config, {"text": "ERRO: BARRA VERDE FRACA", "fg": "red"})
                self.root.after(
                    0,
                    messagebox.showwarning,
                    "Calibração",
                    "Com HP CHEIO, o verde da barra não foi medido direito.\n"
                    "Confirme: jogo em foco, vida máxima, template só na barra HP (canto superior esquerdo).",
                )
                self.root.after(800, lambda: self.parar_bot())
                return

            self.root.after(0, self.lbl_status_principal.config, {"text": "MONITORANDO VIDA...", "fg": COR_SUCESSO})

            pct_limite = int(round(GATILHO_CURA * 100))
            ultimo_f4 = 0.0
            ultimo_ui = 0.0

            # 3. LOOP DE MONITORAMENTO (latência mínima até o F4)
            while self.bot_rodando:
                agora = time.perf_counter()
                img_loop = np.array(sct.grab(self.barra_roi))
                hsv_loop = _bgra_para_hsv(img_loop)
                mask_loop = _mascara_barra_fechada(_mascara_verde(hsv_loop))
                largura_atual = largura_preenchimento_verde(mask_loop)

                hp_percent = largura_atual / self.max_largura_verde if self.max_largura_verde > 0 else 1.0
                hp_percent = max(0.0, min(1.0, hp_percent))

                if agora - ultimo_ui >= INTERVALO_ATUALIZACAO_UI:
                    ultimo_ui = agora
                    self.root.after(
                        0,
                        self.lbl_info_hp.config,
                        {
                            "text": f"Limite: {pct_limite}% | Vida: {hp_percent * 100:.1f}%",
                        },
                    )

                # <= limite: dispara na mesma leitura (sem esperar frame extra)
                if hp_percent <= GATILHO_CURA:
                    if agora - ultimo_f4 >= INTERVALO_MINIMO_ENTRE_CURAS:
                        pydirectinput.press(TECLA_CURA)
                        ultimo_f4 = agora
                        if agora - self._ultimo_flash_cura >= INTERVALO_MINIMO_FLASH_UI:
                            self._ultimo_flash_cura = agora
                            self.root.after(0, self.piscar_cura)

                time.sleep(VELOCIDADE_MONITORAMENTO)

if __name__ == "__main__":
    # Garante privilégios administrativos (Anti-Cheat)
    # No Windows, você deve rodar o terminal como Administrador
    root = tk.Tk()
    app = AssistenteCuraPro(root)
    root.mainloop()