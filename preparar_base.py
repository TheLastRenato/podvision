import argparse
from pathlib import Path, PurePosixPath
from random import Random
import re
from zipfile import ZipFile

import yaml


def preparar(arquivo_zip: Path, destino: Path):
    # O ZIP só tem train e valid. As amostras de validação e teste vêm de grupos distintos de valid.
    limites = {"test": (90, 45), "valid": (90, 45), "train": (440, 160)}
    nomes_usados = set()
    imagens_usadas = set()
    sorteio = Random(23)

    with ZipFile(arquivo_zip) as arquivo:
        membros = arquivo.namelist()
        yaml_origem, = (nome for nome in membros if nome.endswith("/data.yaml"))
        raiz = yaml_origem.removesuffix("data.yaml")
        metadados = yaml.safe_load(arquivo.read(yaml_origem))
        rotulos = metadados["names"]
        if isinstance(rotulos, list):
            rotulos = dict(enumerate(rotulos))
        vape, = (str(indice) for indice, nome in rotulos.items() if nome.casefold() == "vape")
        membros_validos = set(membros)

        for split, (positivas, negativas) in limites.items():
            pasta_imagens = destino / split / "images"
            pasta_rotulos = destino / split / "labels"
            pasta_imagens.mkdir(parents=True)
            pasta_rotulos.mkdir(parents=True)
            split_origem = "train" if split == "train" else "valid"
            pasta_origem = f"{raiz}{split_origem}/images/"
            imagens = sorted(
                nome for nome in membros
                if nome.startswith(pasta_origem)
                and PurePosixPath(nome).suffix.casefold() in {".jpg", ".jpeg", ".png"}
                and "_aug" not in PurePosixPath(nome).stem
            )
            sorteio.shuffle(imagens)
            cotas = {True: positivas, False: negativas}
            usados = {True: 0, False: 0}
            for caminho in imagens:
                imagem = PurePosixPath(caminho)
                nome_base = imagem.stem.split(".rf.", maxsplit=1)[0].casefold()
                grupo = re.split(r"_(?:mp4|mov|webm)(?:[-_]|$)", nome_base, maxsplit=1)[0]
                info = arquivo.getinfo(caminho)
                identidade = (info.CRC, info.file_size)
                if grupo in nomes_usados or identidade in imagens_usadas:
                    continue
                rotulo = f"{raiz}{split_origem}/labels/{imagem.stem}.txt"
                if rotulo not in membros_validos:
                    continue
                caixas = []
                for linha in arquivo.read(rotulo).decode("utf-8-sig").splitlines():
                    campos = linha.split()
                    if len(campos) == 5 and campos[0] == vape:
                        caixas.append(" ".join(["0", *campos[1:]]))
                positivo = bool(caixas)
                if usados[positivo] >= cotas[positivo]:
                    continue

                (pasta_imagens / imagem.name).write_bytes(arquivo.read(info))
                (pasta_rotulos / f"{imagem.stem}.txt").write_text(
                    "\n".join(caixas), encoding="utf-8"
                )
                usados[positivo] += 1
                nomes_usados.add(grupo)
                imagens_usadas.add(identidade)
                if usados == cotas:
                    break
            print(f"{split}: {usados[True]} imagens com vape e {usados[False]} sem rótulo vape")
            if not usados[True] or not usados[False]:
                raise ValueError(f"A partição {split} precisa de imagens positivas e negativas.")

    config = {
        "path": str(destino.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {0: "vape"},
    }
    (destino / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara uma amostra YOLO com a classe vape.")
    parser.add_argument("zip", type=Path)
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()
    if args.destino.exists():
        parser.error("Indique uma pasta de destino nova para evitar misturar amostras.")
    preparar(args.zip, args.destino)
