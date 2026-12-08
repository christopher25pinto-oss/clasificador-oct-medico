"""
app_streamlit.py - Sitio web (Streamlit) del clasificador de patrones patologicos en OCT.

Version para el modelo nuevo (Experimento 7, sin recorte): la imagen subida se predice tal cual, sin
recorte previo. El archivo del modelo debe llamarse mejor_modelo_oct.pt y estar en la misma carpeta
que este archivo (en el repositorio de GitHub).

Es una herramienta de apoyo con fines academicos y de investigacion; no esta validada para uso clinico.
El codigo de la app no guarda las imagenes: se procesan en memoria.
"""

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
import matplotlib.pyplot as plt

MODELO_PATH = "mejor_modelo_oct.pt"
CLASES = ["AMD", "CNV", "DME", "DRUSEN", "ERM", "NORMAL", "RVO"]
IMG_SIZE = 224
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

transform_eval = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


class GradCAM:
    """Grad-CAM sobre la ultima capa convolucional (layer4[-1]) de ResNet50."""

    def __init__(self, model, capa_objetivo):
        self.model = model
        self.gradientes = None
        self.activaciones = None
        capa_objetivo.register_forward_hook(self._guardar_activacion)
        capa_objetivo.register_full_backward_hook(self._guardar_gradiente)

    def _guardar_activacion(self, module, entrada, salida):
        self.activaciones = salida.detach()

    def _guardar_gradiente(self, module, grad_entrada, grad_salida):
        self.gradientes = grad_salida[0].detach()

    def generar_mapa(self, input_tensor):
        """Devuelve el mapa para la clase predicha, el indice predicho y las probabilidades."""
        self.model.zero_grad()
        salida = self.model(input_tensor)
        clase_idx = int(torch.argmax(salida, dim=1).item())
        salida[0, clase_idx].backward()
        pesos = self.gradientes.mean(dim=(2, 3), keepdim=True)
        mapa = torch.relu((pesos * self.activaciones).sum(dim=1, keepdim=True))
        mapa = mapa.squeeze().cpu().numpy()
        mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
        return mapa, clase_idx, torch.softmax(salida, dim=1).detach().cpu().numpy()[0]


@st.cache_resource
def cargar_modelo():
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 128), nn.ReLU(),
                             nn.Dropout(0.3), nn.Linear(128, len(CLASES)))
    model.load_state_dict(torch.load(MODELO_PATH, map_location="cpu"))
    model.eval()
    return model, GradCAM(model, model.layer4[-1])


def superponer(img_pil, mapa):
    mapa_img = Image.fromarray(np.uint8(mapa * 255)).resize(img_pil.size, Image.BILINEAR)
    heatmap = plt.get_cmap("jet")(np.array(mapa_img) / 255.0)[:, :, :3]
    return np.uint8(np.clip(0.5 * np.array(img_pil) / 255.0 + 0.5 * heatmap, 0, 1) * 255)


st.set_page_config(page_title="Clasificador de OCT", layout="wide")
st.title("Clasificador de patrones patológicos en OCT")
st.write(
    "Sube una imagen de tomografía de coherencia óptica (corte B-scan) para obtener una predicción entre "
    "7 categorías (AMD, CNV, DME, Drusas, ERM, Normal, RVO), junto con un mapa Grad-CAM que muestra en qué "
    "región de la imagen se basó el modelo."
)

archivo = st.file_uploader("Subir imagen de OCT (JPG/PNG)", type=["jpg", "jpeg", "png"])

if archivo is not None:
    img = Image.open(archivo).convert("RGB")
    modelo, gradcam = cargar_modelo()
    with st.spinner("Analizando la imagen..."):
        x = transform_eval(img).unsqueeze(0)
        with torch.enable_grad():
            mapa, idx, probs = gradcam.generar_mapa(x)

    st.subheader(f"Predicción: {CLASES[idx]} ({probs[idx] * 100:.1f}% de confianza)")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(img, caption="Imagen subida")
    with col2:
        st.image(superponer(img, mapa), caption=f"Grad-CAM (clase predicha: {CLASES[idx]})")
    with col3:
        st.write("**Confianza por categoría**")
        orden = np.argsort(-probs)
        st.dataframe({"Categoría": [CLASES[i] for i in orden],
                      "Confianza (%)": [round(float(probs[i]) * 100, 1) for i in orden]},
                     hide_index=True)
    if probs[idx] < 0.6:
        st.warning("La confianza del modelo es baja para esta imagen; interprétala con especial cautela.")

st.divider()
st.caption(
    "Esta es una herramienta de apoyo con fines académicos y de investigación. No sustituye el diagnóstico de "
    "un especialista. El modelo se desarrolló con bases de datos públicas y no ha sido validado clínicamente ni "
    "con imágenes de otros equipos; la confianza mostrada no es una probabilidad calibrada. No subas imágenes "
    "que permitan identificar a un paciente. La aplicación no guarda las imágenes subidas."
)
