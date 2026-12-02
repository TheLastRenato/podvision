import argparse
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from detector import Processamento, Quadro


PASTA = Path(__file__).resolve().parent
FUNDO = "#0c1524"
PAINEL = "#182438"
TEXTO = "#f1f5f9"
SUAVE = "#a8b8cf"
DESTAQUE = "#64ead2"


class Aplicacao:
    def __init__(self, janela: tk.Tk, indice_camera: int, pesos: Path | None):
        self.janela = janela
        self.indice_camera = indice_camera
        self.pesos = pesos
        self.trabalho: Processamento | None = None
        self.quadro: Quadro | None = None
        self.foto = None
        self.encerrando = False

        self.status = tk.StringVar(value="Câmera desligada")
        self.modelo = tk.StringVar()
        self.total = tk.StringVar(value="—")
        self.classes = tk.StringVar(value="Aguardando imagem")
        self.valor_confianca = tk.DoubleVar(value=0.20)
        self.texto_confianca = tk.StringVar(value="0,20")

        self.criar_interface()
        self.atualizar_indicacao_modelo()
        janela.protocol("WM_DELETE_WINDOW", self.fechar)
        janela.after(30, self.atualizar_video)

    def criar_interface(self):
        janela = self.janela
        janela.title("PodVision | Detecção com YOLO11")
        janela.geometry("1020x680")
        janela.minsize(850, 560)
        janela.configure(bg=FUNDO)

        estilo = ttk.Style(janela)
        estilo.theme_use("clam")
        estilo.configure("Pod.TButton", padding=(10, 8), font=("Segoe UI", 10))

        cabecalho = tk.Frame(janela, bg=FUNDO)
        cabecalho.pack(fill="x", padx=24, pady=(18, 12))
        tk.Label(cabecalho, text="PROJETO DE VISÃO COMPUTACIONAL", bg=FUNDO, fg=DESTAQUE,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(cabecalho, text="PodVision", bg=FUNDO, fg=TEXTO,
                 font=("Segoe UI", 29, "bold")).pack(anchor="w")
        tk.Label(cabecalho, text="Pods, cigarros eletrônicos e acessórios", bg=FUNDO,
                 fg=SUAVE, font=("Segoe UI", 11)).pack(anchor="w")

        controles = tk.Frame(janela, bg=FUNDO)
        controles.pack(fill="x", padx=24, pady=(0, 10))
        self.iniciar = ttk.Button(controles, text="Iniciar câmera", command=self.iniciar_camera,
                                  style="Pod.TButton")
        self.parar = ttk.Button(controles, text="Parar câmera", command=self.parar_camera,
                                state="disabled", style="Pod.TButton")
        self.abrir = ttk.Button(controles, text="Abrir imagem", command=self.abrir_imagem,
                                style="Pod.TButton")
        self.escolher = ttk.Button(controles, text="Selecionar modelo", command=self.escolher_modelo,
                                   style="Pod.TButton")
        self.salvar = ttk.Button(controles, text="Salvar foto", command=self.salvar_foto,
                                 state="disabled", style="Pod.TButton")
        for botao in (self.iniciar, self.parar, self.abrir, self.escolher, self.salvar):
            botao.pack(side="left", padx=(0, 6))
        ttk.Button(controles, text="Sair", command=self.fechar,
                   style="Pod.TButton").pack(side="right")

        tk.Label(janela, textvariable=self.modelo, bg=FUNDO, fg=DESTAQUE, anchor="w",
                 font=("Segoe UI", 10)).pack(fill="x", padx=24, pady=(0, 8))

        corpo = tk.Frame(janela, bg=FUNDO)
        corpo.pack(fill="both", expand=True, padx=24)
        painel = tk.Frame(corpo, bg=PAINEL, width=220)
        painel.pack(side="right", fill="y", padx=(12, 0))
        painel.pack_propagate(False)

        def texto_painel(texto="", variavel=None, tamanho=10, cor=SUAVE, margem=(0, 0)):
            tk.Label(painel, text=texto, textvariable=variavel, bg=PAINEL, fg=cor,
                     font=("Segoe UI", tamanho), wraplength=188, justify="left").pack(
                         anchor="w", padx=15, pady=margem)

        texto_painel("OBJETOS NO QUADRO", cor=DESTAQUE, margem=(16, 0))
        texto_painel(variavel=self.total, tamanho=34, cor=TEXTO)
        texto_painel("CLASSES DETECTADAS", cor=DESTAQUE, margem=(8, 4))
        texto_painel(variavel=self.classes, cor=TEXTO)
        texto_painel("CONFIANÇA MÍNIMA", cor=DESTAQUE, margem=(20, 0))
        texto_painel(variavel=self.texto_confianca, cor=TEXTO)
        tk.Scale(painel, variable=self.valor_confianca, command=self.mudar_confianca,
                 from_=0.05, to=0.95, resolution=0.05, orient="horizontal", showvalue=False,
                 bg=PAINEL, fg=TEXTO, troughcolor=FUNDO, activebackground=DESTAQUE,
                 highlightthickness=0).pack(fill="x", padx=15)
        texto_painel("Use o controle para comparar detecções.", margem=(4, 0))

        visor = tk.Frame(corpo, bg="#080f1a")
        visor.pack(side="left", fill="both", expand=True)
        visor.pack_propagate(False)
        self.video = tk.Label(visor, text="Inicie a câmera ou abra uma imagem",
                              bg="#080f1a", fg=SUAVE, font=("Segoe UI", 13))
        self.video.pack(fill="both", expand=True)
        visor.bind("<Configure>", self.renderizar)
        tk.Label(janela, textvariable=self.status, bg=FUNDO, fg=TEXTO, anchor="w",
                 justify="left", wraplength=790, font=("Segoe UI", 10)).pack(
                     fill="x", padx=24, pady=(8, 12))

    def atualizar_indicacao_modelo(self):
        if self.pesos:
            self.modelo.set(f"Modelo selecionado — {self.pesos.name}")
        else:
            self.modelo.set("Modo prévia — selecione um modelo treinado para ativar a detecção")

    def escolher_modelo(self):
        caminho = filedialog.askopenfilename(
            title="Selecione pesos YOLO de uma fonte confiável",
            filetypes=[("Pesos YOLO", "*.pt")],
        )
        if caminho:
            self.pesos = Path(caminho)
            self.limpar_quadro()
            self.atualizar_indicacao_modelo()
            self.status.set("Modelo selecionado. Inicie a câmera ou abra uma imagem.")

    def abrir_imagem(self):
        caminho = filedialog.askopenfilename(
            title="Abrir imagem",
            initialdir=str(PASTA / "exemplos"),
            filetypes=[("Imagens", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if caminho:
            self.iniciar_trabalho(Path(caminho))

    def iniciar_camera(self):
        self.iniciar_trabalho(self.indice_camera)

    def iniciar_trabalho(self, fonte: int | Path):
        if self.trabalho is not None or self.encerrando:
            return
        self.limpar_quadro()
        self.status.set("Abrindo câmera..." if isinstance(fonte, int) else "Analisando imagem...")
        self.trabalho = Processamento(fonte, self.pesos, self.valor_confianca.get())
        self.atualizar_botoes()
        self.trabalho.start()

    def atualizar_botoes(self):
        livre = self.trabalho is None and not self.encerrando
        for botao in (self.iniciar, self.abrir, self.escolher):
            botao.configure(state="normal" if livre else "disabled")
        camera_ativa = (
            self.trabalho is not None
            and isinstance(self.trabalho.fonte, int)
            and not self.trabalho.interromper.is_set()
        )
        self.parar.configure(state="normal" if camera_ativa else "disabled")

    def mudar_confianca(self, valor):
        confianca = float(valor)
        self.texto_confianca.set(f"{confianca:.2f}".replace(".", ","))
        if self.trabalho:
            self.trabalho.confianca = confianca

    def atualizar_video(self):
        trabalho = self.trabalho
        if trabalho is not None:
            terminou = not trabalho.is_alive()
            if trabalho.quadros and not trabalho.interromper.is_set():
                if self.quadro is None:
                    self.status.set(
                        "Câmera ativa" if isinstance(trabalho.fonte, int) else "Imagem carregada"
                    )
                self.mostrar_quadro(trabalho.quadros.popleft())
            if terminou:
                self.trabalho = None
                if trabalho.erro and not trabalho.interromper.is_set():
                    self.limpar_quadro()
                    mensagem = "Câmera desligada" if isinstance(trabalho.fonte, int) else "Imagem"
                    self.status.set(f"{mensagem} | {trabalho.erro}")
                elif trabalho.interromper.is_set():
                    self.limpar_quadro()
                    self.status.set("Câmera desligada")
                self.atualizar_botoes()

        if self.encerrando and self.trabalho is None:
            self.janela.destroy()
            return
        self.janela.after(30, self.atualizar_video)

    def mostrar_quadro(self, quadro: Quadro):
        self.quadro = quadro
        if quadro.contagens is None:
            self.total.set("—")
            self.classes.set("Detecção desativada")
        else:
            self.total.set(str(sum(quadro.contagens.values())))
            self.classes.set(
                "\n".join(f"{classe}  ·  {n}" for classe, n in sorted(quadro.contagens.items()))
                or "Nenhuma classe detectada"
            )
        self.salvar.configure(state="normal")
        self.renderizar()

    def renderizar(self, evento=None):
        if self.quadro is None:
            return
        imagem = self.quadro.imagem.copy()
        tamanho = (max(1, self.video.winfo_width() - 8), max(1, self.video.winfo_height() - 8))
        imagem.thumbnail(tamanho, Image.Resampling.LANCZOS)
        self.foto = ImageTk.PhotoImage(imagem, master=self.janela)
        self.video.configure(image=self.foto, text="")

    def limpar_quadro(self):
        self.quadro = None
        self.video.configure(image="", text="Inicie a câmera ou abra uma imagem")
        self.foto = None
        self.total.set("—")
        self.classes.set("Aguardando imagem")
        self.salvar.configure(state="disabled")

    def salvar_foto(self):
        if self.quadro is None:
            return
        pasta = PASTA / "capturas"
        nome = datetime.now().strftime("podvision_%Y%m%d_%H%M%S_%f.png")
        try:
            pasta.mkdir(exist_ok=True)
            self.quadro.imagem.save(pasta / nome)
            estado = "Câmera ativa" if self.trabalho else "Imagem carregada"
            self.status.set(f"{estado} | Foto salva em capturas/{nome}")
        except OSError as erro:
            self.status.set(f"Falha ao salvar a foto | {erro}")

    def parar_camera(self):
        if self.trabalho:
            self.trabalho.interromper.set()
            mensagem = "Encerrando..." if self.encerrando else "Liberando câmera..."
            self.status.set(mensagem)
            self.atualizar_botoes()

    def fechar(self):
        self.encerrando = True
        self.parar_camera()


def main():
    parser = argparse.ArgumentParser(description="PodVision — detecção com YOLO11.")
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam (padrão 0).")
    parser.add_argument("--modelo", type=Path, help="Caminho para os pesos locais em .pt.")
    args = parser.parse_args()
    padrao = PASTA / "modelos" / "vape.pt"
    pesos = args.modelo or (padrao if padrao.is_file() else None)

    janela = tk.Tk()
    Aplicacao(janela, args.camera, pesos)
    janela.mainloop()


if __name__ == "__main__":
    main()
