"""Descarga los datasets extra (solo las carpetas que usa el modelo) a descargas/.

- bangladesh:  Mendeley jttrv2w27r v2 (minador, sanas, mancha bacteriana)
- acaros:      Mendeley rbgx99ym6j v2 (araña roja y pulgón; se omiten las sanas, que son de café)
- plantdoc:    GitHub pratikkayal/PlantDoc-Dataset (solo carpetas de tomate útiles)
- tuta1:       Zenodo 4305416 (dataset_1_H.zip y dataset_1_NH.zip)
Se puede volver a ejecutar: salta lo que ya está descargado.
"""
import json, re, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DESTINO = Path(__file__).resolve().parent.parent / "descargas"
MENDELEY = "https://data.mendeley.com/public-api/datasets/{ds}/files?folder_id={fid}&version={v}"

CARPETAS_MENDELEY = [
    # (dataset, versión, id de carpeta, destino)
    ("jttrv2w27r", 2, "6e6093da-097f-4849-ad61-8a104f695a82", "bangladesh/Leaf Miner Flies"),
    ("jttrv2w27r", 2, "4d9f0de7-e68c-4851-8d95-96e54e79e4e4", "bangladesh/Healthy"),
    ("jttrv2w27r", 2, "820fa40b-9f69-4742-a94c-33f0864a264f", "bangladesh/Bacterial Spot"),
    ("rbgx99ym6j", 2, "f2d11ec0-8546-479c-9e26-d64d7ade8144", "acaros/entrenamiento/ARoja2022"),
    ("rbgx99ym6j", 2, "7a460129-277d-4149-b161-12e4bb8d4da9", "acaros/entrenamiento/Pulgon2022"),
    ("rbgx99ym6j", 2, "c469468f-f19d-4518-a7dc-583473cd306d", "acaros/validacion/ARoja2022"),
    ("rbgx99ym6j", 2, "1190c5e6-f9b3-4cea-9096-aa37e8fab24b", "acaros/validacion/Pulgon2022"),
]
CARPETAS_PLANTDOC = ["Tomato leaf", "Tomato leaf bacterial spot", "Tomato two spotted spider mites leaf"]
ZENODO = ["dataset_1_H.zip", "dataset_1_NH.zip"]


def leer_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "revisa-tu-tomate"}), timeout=60) as r:
        return json.load(r)


def bajar(url, ruta: Path, intentos=4):
    if ruta.exists() and ruta.stat().st_size > 0:
        return "ya estaba"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(ruta.suffix + ".parcial")
    for i in range(intentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "revisa-tu-tomate"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while bloque := r.read(1 << 20):
                    f.write(bloque)
            tmp.replace(ruta)
            return "ok"
        except Exception as e:
            if i == intentos - 1:
                return f"error: {e}"
            time.sleep(2 * (i + 1))


def tareas():
    for ds, v, fid, carpeta in CARPETAS_MENDELEY:
        for f in leer_json(MENDELEY.format(ds=ds, fid=fid, v=v)):
            yield f["content_details"]["download_url"], DESTINO / carpeta / f["filename"]
    arbol = leer_json("https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/git/trees/master?recursive=1")
    for t in arbol["tree"]:
        partes = t["path"].split("/")
        if t["type"] == "blob" and len(partes) == 3 and partes[1] in CARPETAS_PLANTDOC:
            url = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/" + urllib.parse.quote(t["path"])
            # algunos nombres traen "?", "&" o "%" (restos de URL) que Windows no acepta
            nombre = re.sub(r'[<>:"/\\|?*&%=]', "_", partes[2])[:120]
            yield url, DESTINO / "plantdoc" / partes[0] / partes[1] / nombre


def main():
    lista = list(tareas())
    print(f"{len(lista)} imágenes por descargar", flush=True)
    resultados = {}
    with ThreadPoolExecutor(8) as ex:
        for n, ((url, ruta), res) in enumerate(zip(lista, ex.map(lambda t: bajar(*t), lista)), 1):
            clave = res if not res.startswith("error") else "error"
            resultados[clave] = resultados.get(clave, 0) + 1
            if res.startswith("error"):
                print("  ", ruta.name, res, flush=True)
            if n % 500 == 0:
                print(f"  {n}/{len(lista)}", flush=True)
    print("imágenes:", resultados, flush=True)
    for nombre in ZENODO:
        print(nombre, bajar(f"https://zenodo.org/records/4305416/files/{nombre}?download=1", DESTINO / "tuta1" / nombre), flush=True)


if __name__ == "__main__":
    main()
