import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import models, transforms
from PIL import Image
import matplotlib.cm as cm
import os
import csv
from datetime import datetime
import pandas as pd

# ============ CONFIGURACIÓN ============
MODELO_PATH = "mejor_modelo_oct.pt"
CARPETA_NUEVOS_DATOS = "nuevos_datos_validacion"
LOG_CORRECCIONES = "registro_correcciones.csv"

IMG_SIZE = 224
CLASES = ["AMD", "CNV", "DME", "DRUSEN", "ERM", "NORMAL", "RVO"]
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
UMBRAL_BRILLO = 15
MARGEN_PX = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_eval = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

# ---------- Inicialización del Estado de la Sesión ----------
if 'analisis_completado' not in st.session_state:
    st.session_state.analisis_completado = False
if 'imagen_original' not in st.session_state:
    st.session_state.imagen_original = None
if 'prediccion' not in st.session_state:
    st.session_state.prediccion = None
if 'confianza' not in st.session_state:
    st.session_state.confianza = None
if 'mapa_gradcam' not in st.session_state:
    st.session_state.mapa_gradcam = None
if 'dict_confianzas' not in st.session_state:
    st.session_state.dict_confianzas = None

# ---------- Funciones Base (Misma lógica de tu bitácora) ----------
def recortar_pil(img_pil):
    img_gray = np.array(img_pil.convert("L"))
    _, binaria = cv2.threshold(img_gray, UMBRAL_BRILLO, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return img_pil
    contorno_mayor = max(contornos, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contorno_mayor)
    alto, ancho = img_gray.shape
    x0 = max(0, x - MARGEN_PX)
    y0 = max(0, y - MARGEN_PX)
    x1 = min(ancho, x + w + MARGEN_PX)
    y1 = min(alto, y + h + MARGEN_PX)
    return img_pil.crop((x0, y0, x1, y1))

class GradCAM:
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

    def generar_mapa(self, input_tensor, clase_idx):
        self.model.zero_grad()
        salida = self.model(input_tensor)
        score = salida[0, clase_idx]
        score.backward()
        pesos = self.gradientes.mean(dim=(2, 3), keepdim=True)
        mapa = (pesos * self.activaciones).sum(dim=1, keepdim=True)
        mapa = torch.relu(mapa)
        mapa = mapa.squeeze().cpu().numpy()
        mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
        return mapa, torch.softmax(salida, dim=1).detach().cpu().numpy()[0]

@st.cache_resource
def inicializar_modelo_y_cam():
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, len(CLASES)),
    )
    # Evita errores en la nube forzando la carga en CPU
    model.load_state_dict(torch.load(MODELO_PATH, map_location=torch.device('cpu')))
    model = model.to(device)
    model.eval()
    gradcam = GradCAM(model, model.layer4[-1])
    return model, gradcam

modelo, gradcam = inicializar_modelo_y_cam()

# ---------- Interfaz de Streamlit ----------
st.set_page_config(page_title="Clasificador OCT", layout="wide")
st.title("Clasificador de patrones patológicos en OCT")
st.markdown("Sube una imagen de tomografía de coherencia óptica (corte B-scan) para obtener una predicción entre 7 categorías, junto con un mapa Grad-CAM que muestra en qué región de la imagen se basó el modelo.")

uploaded_file = st.file_uploader("Subir imagen de OCT (JPG/PNG)", type=["jpg", "jpeg", "png"])

# Si el usuario sube un archivo nuevo, reiniciamos el estado del análisis
if uploaded_file is not None:
    # Verificamos si la imagen actual es diferente a la almacenada
    img_original = Image.open(uploaded_file).convert("RGB")
    if st.session_state.imagen_original != img_original:
        st.session_state.analisis_completado = False
        st.session_state.imagen_original = img_original

    if not st.session_state.analisis_completado:
        if st.button("Analizar imagen", type="primary"):
            with st.spinner('Analizando tejido y procesando mapa de calor...'):
                img_recortada = recortar_pil(img_original)
                input_tensor = transform_eval(img_recortada).unsqueeze(0).to(device)

                salida_inicial = modelo(input_tensor)
                clase_predicha_idx = torch.argmax(salida_inicial, dim=1).item()
                mapa, probabilidades = gradcam.generar_mapa(input_tensor, clase_predicha_idx)

                # Procesamiento visual
                mapa_img = Image.fromarray(np.uint8(mapa * 255)).resize(img_recortada.size)
                mapa_np = np.array(mapa_img) / 255.0
                heatmap = cm.jet(mapa_np)[:, :, :3]
                img_np = np.array(img_recortada.resize(img_recortada.size)) / 255.0
                superpuesta = np.uint8((0.5 * img_np + 0.5 * heatmap) * 255)

                confianzas = {CLASES[i]: float(probabilidades[i]) * 100 for i in range(len(CLASES))}
                clase_predicha = CLASES[clase_predicha_idx]
                confianza_predicha = probabilidades[clase_predicha_idx] * 100

                # Guardar resultados en sesión
                st.session_state.prediccion = clase_predicha
                st.session_state.confianza = confianza_predicha
                st.session_state.mapa_gradcam = superpuesta
                st.session_state.dict_confianzas = confianzas
                st.session_state.analisis_completado = True
                st.rerun() # Fuerza a recargar la UI con los resultados

# --- Mostrar Resultados y Panel de Ingesta ---
if st.session_state.analisis_completado:
    st.success(f"**Resultado:** Predicción: {st.session_state.prediccion} ({st.session_state.confianza:.1f}% de confianza)")
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(st.session_state.imagen_original, caption="Imagen de OCT Original", use_container_width=True)
        
        # Módulo de corrección justo debajo de la imagen original
        st.markdown("---")
        st.markdown("### Módulo de Reentrenamiento")
        st.markdown("**¿La predicción fue incorrecta?** Indica la categoría correcta para retroalimentar el modelo.")
        
        clase_correcta = st.selectbox("Categoría diagnosticada por especialista:", CLASES, index=CLASES.index(st.session_state.prediccion))
        if st.button("Guardar corrección de diagnóstico"):
            os.makedirs(os.path.join(CARPETA_NUEVOS_DATOS, clase_correcta), exist_ok=True)
            marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
            nombre_archivo = f"{clase_correcta}_{marca_tiempo}.png"
            ruta_guardado = os.path.join(CARPETA_NUEVOS_DATOS, clase_correcta, nombre_archivo)
            
            st.session_state.imagen_original.save(ruta_guardado)

            existe_log = os.path.isfile(LOG_CORRECCIONES)
            with open(LOG_CORRECCIONES, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not existe_log:
                    writer.writerow(["fecha_hora", "prediccion_modelo", "confianza_modelo", "clase_corregida", "archivo_guardado"])
                writer.writerow([
                    marca_tiempo,
                    st.session_state.prediccion,
                    f"{st.session_state.confianza:.1f}%",
                    clase_correcta,
                    ruta_guardado,
                ])
            st.info(f"Corrección guardada como '{clase_correcta}'. La imagen se usará en el próximo ciclo de reentrenamiento.")

    with col2:
        st.image(st.session_state.mapa_gradcam, caption=f"Grad-CAM (Activación de anomalías para {st.session_state.prediccion})", use_container_width=True)
        st.markdown("**Confianza por categoría:**")
        # Formatear datos para el gráfico de barras nativo de Streamlit
        df_conf = pd.DataFrame(
            list(st.session_state.dict_confianzas.items()), 
            columns=['Categoría', 'Probabilidad (%)']
        ).set_index('Categoría')
        st.bar_chart(df_conf)

st.markdown("<br><hr><center><i>Esta es una herramienta de apoyo con fines académicos y de investigación. No sustituye el diagnóstico de un especialista.</i></center>", unsafe_allow_html=True)