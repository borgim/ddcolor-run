# run_ddcolor.py
import sys, os, glob
import torch
from PIL import Image
from tqdm import tqdm

# Usa a classe utilitária do próprio repositório
sys.path.append(os.path.join(os.getcwd(), "DDColor"))
from infer_hf import DDColorHF  # do repo oficial

MODEL_NAME = os.environ.get("MODEL", "ddcolor_modelscope")
IN_DIR     = os.environ.get("INPUT", "./in")
OUT_DIR    = os.environ.get("OUTPUT", "./out")

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[DDColor] device: {device}")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(IN_DIR,  exist_ok=True)

# Carrega o modelo pela Hugging Face
# (Modelos disponíveis: ddcolor_paper, ddcolor_paper_tiny, ddcolor_modelscope, ddcolor_artistic)
ddc = DDColorHF.from_pretrained(f"piddnad/{MODEL_NAME}")
ddc.eval()
ddc.to(torch.device(device))

def colorize(img: Image.Image) -> Image.Image:
    # A util do repo aceita PIL diretamente (ver infer_hf.py)
    with torch.no_grad():
        return ddc.colorize_pil(img, device=device)

# Varre imagens do INPUT
paths = sorted(glob.glob(os.path.join(IN_DIR, "*.*")))
if not paths:
    print(f"Nenhuma imagem em {IN_DIR}. Coloque JPG/PNG lá e rode de novo.")
    sys.exit(0)

for p in tqdm(paths, desc="Colorizing"):
    try:
        im = Image.open(p).convert("RGB")
    except Exception as e:
        print(f"Falha abrindo {p}: {e}")
        continue
    out = colorize(im)
    base = os.path.splitext(os.path.basename(p))[0]
    out.save(os.path.join(OUT_DIR, f"{base}_ddcolor.png"))

print(f"Pronto! Resultados em: {OUT_DIR}")

