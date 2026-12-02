from collections import Counter
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread

import cv2
import numpy as np
from PIL import Image, ImageOps


ROTULOS = {
    "pod": "Pod",
    "pod-device": "Pod",
    "vape-pod": "Pod",
    "vape": "Vape",
    "vape-bp5a": "Vape",
    "e-cigarette": "Cigarro eletrônico",
    "electronic-cigarette": "Cigarro eletrônico",
    "cigarro-eletronico": "Cigarro eletrônico",
    "cigarro-eletrônico": "Cigarro eletrônico",
    "mod": "Mod",
    "mod-device": "Mod",
    "cartridge": "Cartucho",
    "cartucho": "Cartucho",
}


@dataclass
class Quadro:
    imagem: Image.Image
    contagens: Counter[str] | None


class Detector:
    def __init__(self, pesos: Path):
        if not pesos.is_file():
            raise FileNotFoundError(f"Arquivo de pesos não encontrado: {pesos.name}")

        from ultralytics import YOLO

        self.modelo = YOLO(str(pesos))
        if self.modelo.task != "detect":
            raise ValueError("Selecione pesos de um modelo de detecção de objetos.")

        self.rotulos = {}
        for indice, nome in self.modelo.names.items():
            chave = nome.casefold().replace("_", "-").replace(" ", "-")
            if chave in ROTULOS:
                self.rotulos[indice] = ROTULOS[chave]

        if not self.rotulos:
            raise ValueError("O modelo selecionado não tem classes de pod, vape, mod ou cartucho.")

    def processar(self, frame: np.ndarray, confianca: float) -> Quadro:
        resultado = self.modelo.predict(
            frame, conf=confianca, classes=list(self.rotulos), imgsz=416, verbose=False
        )[0]
        contagens = Counter(self.rotulos[int(indice)] for indice in resultado.boxes.cls.tolist())
        imagem = Image.fromarray(cv2.cvtColor(resultado.plot(), cv2.COLOR_BGR2RGB))
        return Quadro(imagem, contagens)


class Processamento(Thread):
    def __init__(self, fonte: int | Path, pesos: Path | None, confianca: float):
        super().__init__()
        self.fonte = fonte
        self.pesos = pesos
        self.confianca = confianca
        self.interromper = Event()
        self.quadros: deque[Quadro] = deque(maxlen=1)
        self.erro = ""

    def run(self):
        camera = None
        try:
            detector = Detector(self.pesos) if self.pesos else None
            if self.interromper.is_set():
                return

            if isinstance(self.fonte, Path):
                with Image.open(self.fonte) as arquivo:
                    imagem = ImageOps.exif_transpose(arquivo).convert("RGB")
                frame = cv2.cvtColor(np.asarray(imagem), cv2.COLOR_RGB2BGR)
                self.publicar(frame, detector)
                return

            camera = cv2.VideoCapture(self.fonte)
            if not camera.isOpened():
                raise RuntimeError(f"Não foi possível abrir a câmera de índice {self.fonte}.")

            while not self.interromper.is_set():
                sucesso, frame = camera.read()
                if not sucesso:
                    raise RuntimeError("A câmera não enviou imagem.")
                self.publicar(frame, detector)
        except Exception as erro:
            self.erro = str(erro) or type(erro).__name__
        finally:
            if camera is not None:
                camera.release()

    def publicar(self, frame: np.ndarray, detector: Detector | None):
        if detector:
            quadro = detector.processar(frame, self.confianca)
        else:
            quadro = Quadro(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), None)
        # A interface só precisa do frame mais recente.
        self.quadros.append(quadro)
