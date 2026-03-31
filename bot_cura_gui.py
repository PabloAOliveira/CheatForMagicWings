import tkinter as tk
from tkinter import messagebox
import threading
import time
import mss
import numpy as np
import cv2
import pydirectinput
from PIL import Image, ImageTk

# --- CONFIGURAÇÕES DE PRODUÇÃO ---
TECLA_CURA = 'f4'
GATILHO_PERCENTUAL = 0.60  # 60%
FPS_MONITORAMENTO = 0.05   # Velocidade do loop (muito rápido)

# --- PALETA DE CORES ---
COR_FUNDO = "#1e1e1e"      # Grafite Escuro
COR_ACESSO = "#0078d4"     # Azul Windows/Tecnológico
COR_TEXTO = "#ffffff"      # Branco
COR_SUCESSO = "#28a745"    # Verde
COR_ALERTA = "#ffc107"     # Amarelo/Laranja

class AssistenteCuraPro:
    def __init__(self, root):
        self.root = root
        self.root.title("Magic Wings - Assistente de Cura Pro")
        self.root.geometry("450x650")
        self.root.configure(bg=COR_FUNDO)
        self.root.attributes("-topmost", True) # Mantém a janela sempre visível

        self.bot_rodando = False
        self.roi = None
        self.largura_maxima = 0
        self.thread_bot = None

        # --- CABEÇALHO ---
        tk.Label(root, text="ASSISTENTE DE CURA", font=("Segoe UI", 18, "bold"), 
                 bg=COR_FUNDO, fg=COR_TEXTO).pack(pady=20)

        # --- ÁREA DE COMANDO ---
        self.frame_cmd = tk.Frame(root, bg=COR_FUNDO)
        self.frame_cmd.pack(pady=10, padx=30, fill="x")

        self.btn_calib = tk.Button(self.frame_cmd, text="1. SELECIONAR BARRA DE VIDA", font=("Segoe UI", 10, "bold"),
                                   bg=COR_ACESSO, fg="white", relief="flat", height=2,
                                   command=self.selecionar_area)
        self.btn_calib.pack(fill="x", pady=5)

        self.btn_start = tk.Button(self.frame_cmd, text="2. ATIVAR MONITORAMENTO", font=("Segoe UI", 10, "bold"),
                                    bg=COR_SUCESSO, fg="white", state=tk.DISABLED, relief="flat", height=2,
                                    command=self.iniciar_thread)
        self.btn_start.pack(fill="x", pady=5)

        self.btn_stop = tk.Button(self.frame_cmd, text="PARAR ASSISTENTE", font=("Segoe UI", 10, "bold"),
                                   bg="#444444", fg="white", relief="flat", height=2,
                                   state=tk.DISABLED, command=self.parar_bot)
        self.btn_stop.pack(fill="x", pady=5)

        # --- INDICADOR DE STATUS (A FLAG) ---
        self.frame_flag = tk.Frame(root, bg="#2d2d2d", bd=1, relief="solid")
        self.frame_flag.pack(pady=20, padx=30, fill="x")
        
        self.lbl_flag = tk.Label(self.frame_flag, text="SISTEMA AGUARDANDO", font=("Segoe UI", 12, "bold"), 
                                 bg="#2d2d2d", fg="#888888")
        self.lbl_flag.pack(pady=15)

        # --- MONITOR DE DADOS ---
        self.lbl_hp = tk.Label(root, text="Vida: --- | Gatilho: 60%", font=("Segoe UI", 11),
                               bg=COR_FUNDO, fg="#cccccc")
        self.lbl_hp.pack()

        # --- VISÃO DO BOT (PREVIEW) ---
        tk.Label(root, text="VISÃO DA BARRA MAPEADA", font=("Segoe UI", 8), bg=COR_FUNDO, fg="#666").pack(pady=(15,0))
        self.canvas = tk.Canvas(root, width=320, height=60, bg="black", highlightthickness=1, highlightbackground="#444")
        self.canvas.pack(pady=5)

    def selecionar_area(self):
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            img = np.array(sct.grab(monitor))
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
            messagebox.showinfo("Calibragem", "Desenhe o retângulo sobre a barra de vida e aperte ENTER.")
            roi = cv2.selectROI("Selecione a Barra de Vida", img, False)
            cv2.destroyWindow("Selecione a Barra de Vida")
            
            if roi[2] > 0 and roi[3] > 0:
                self.roi = {"left": int(roi[0]), "top": int(roi[1]), "width": int(roi[2]), "height": int(roi[3])}
                self.largura_maxima = int(roi[2])
                self.btn_start.config(state=tk.NORMAL)
                self.lbl_flag.config(text="BARRA MAPEADA!", fg=COR_ACESSO)

    def iniciar_thread(self):
        if not self.bot_rodando:
            self.bot_rodando = True
            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)
            self.lbl_flag.config(text="MONITORANDO VIDA...", fg=COR_SUCESSO)
            self.thread_bot = threading.Thread(target=self.main_loop, daemon=True)
            self.thread_bot.start()

    def parar_bot(self):
        self.bot_rodando = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.lbl_flag.config(text="SISTEMA PARADO", fg="#888888", bg="#2d2d2d")

    def piscar_cura(self):
        """ Efeito visual quando o F4 é pressionado """
        self.lbl_flag.config(text="⚡ CURANDO (F4) ⚡", fg="black", bg=COR_ALERTA)
        self.root.after(600, lambda: self.lbl_flag.config(text="MONITORANDO VIDA...", fg=COR_SUCESSO, bg="#2d2d2d"))

    def main_loop(self):
        # Filtro para Verde (Barra de Vida)
        L_GREEN = np.array([35, 100, 100])
        U_GREEN = np.array([85, 255, 255])
        
        with mss.mss() as sct:
            while self.bot_rodando:
                # Captura ultra-rápida
                raw = np.array(sct.grab(self.roi))
                hsv = cv2.cvtColor(cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR), cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, L_GREEN, U_GREEN)
                
                # Cálculo de porcentagem
                pixels = cv2.countNonZero(mask)
                total_area = self.roi['width'] * self.roi['height']
                # Ajuste de sensibilidade para considerar apenas a parte verde
                hp_percent = (pixels / (total_area * 0.85)) 
                if hp_percent > 1.0: hp_percent = 1.0
                
                # Atualização de UI
                self.lbl_hp.config(text=f"Vida: {hp_percent*100:.1f}% | Gatilho: 60%")
                self.update_preview(mask)

                # Lógica de Disparo F4 (Rápida)
                if 0.01 < hp_percent < GATILHO_PERCENTUAL:
                    pydirectinput.press(TECLA_CURA)
                    self.root.after(0, self.piscar_cura)
                    time.sleep(0.3) # Delay curto para spam de cura sob dano constante

                time.sleep(FPS_MONITORAMENTO)

    def update_preview(self, mask):
        img_pil = Image.fromarray(mask)
        img_pil = img_pil.resize((320, 60), Image.NEAREST)
        img_tk = ImageTk.PhotoImage(img_pil)
        def _u():
            self.canvas.delete("all")
            self.canvas.create_image(160, 30, image=img_tk)
            self.canvas.image = img_tk
        self.root.after(0, _u)

if __name__ == "__main__":
    root = tk.Tk()
    app = AssistenteCuraPro(root)
    root.mainloop()