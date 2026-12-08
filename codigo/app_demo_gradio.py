"""
Interfaz web de demostración para el clasificador de OCT, con módulo de
ingesta para el reentrenamiento periódico.

El usuario sube una imagen de OCT y la app muestra:
- La predicción del modelo con su nivel de confianza (para las 7 clases)
- El mapa de calor Grad-CAM superpuesto, para visualizar en qué se basó
  el modelo para llegar a esa predicción

Además, si la predicción es incorrecta, el usuario (idealmente un
especialista) puede indicar la clase correcta con el botón "Guardar
corrección". La imagen original y la etiqueta corregida se guardan en la
carpeta nuevos_datos_validacion/<clase>/, y el evento queda registrado en
registro_correcciones.csv. Estas imágenes validadas son las que alimentan
el ciclo de reentrenamiento periódico (ver reentrenar_periodico.py).

Version 2: el modelo nuevo (Experimento 7, sin recorte) se entreno sobre las imagenes ORIGINALES, por lo
que la app ya NO recorta la imagen antes de predecir. Copia el mejor_modelo.pt elegido a
mejor_modelo_oct.pt (misma carpeta que este archivo).

Es una herramienta de apoyo con fines academicos y de investigacion; no esta validada para uso clinico.
"""

import gradio as gr
import torch
import torch.nn as nn
import numpy as np
from torchvision import models, transforms
from PIL import Image
import matplotlib.cm as cm
import os
import csv
from datetime import datetime

# ============ CONFIGURA ESTA RUTA ============
MODELO_PATH = "mejor_modelo_oct.pt"
CARPETA_NUEVOS_DATOS = "nuevos_datos_validacion"
LOG_CORRECCIONES = "registro_correcciones.csv"
# ==============================================

IMG_SIZE = 224
CLASES = ["AMD", "CNV", "DME", "DRUSEN", "ERM", "NORMAL", "RVO"]

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_eval = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


# ---------- Grad-CAM (misma lógica que auditoria_gradcam.py) ----------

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


# ---------- Cargar el modelo una sola vez, al iniciar la app ----------

def cargar_modelo():
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, len(CLASES)),
    )
    model.load_state_dict(torch.load(MODELO_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model


modelo = cargar_modelo()
gradcam = GradCAM(modelo, modelo.layer4[-1])

# Guarda en memoria la última imagen y predicción, para poder usarlas
# cuando el usuario presione "Guardar corrección"
estado_ultima_prediccion = {"imagen_original": None, "prediccion": None, "confianza": None}


# ---------- Función principal que Gradio ejecuta con cada imagen subida ----------

def predecir(imagen_subida):
    if imagen_subida is None:
        return None, None, "Sube una imagen de OCT para comenzar.", gr.update(visible=False)

    img_original = Image.fromarray(imagen_subida).convert("RGB")
    input_tensor = transform_eval(img_original).unsqueeze(0).to(device)

    salida_inicial = modelo(input_tensor)
    clase_predicha_idx = torch.argmax(salida_inicial, dim=1).item()

    mapa, probabilidades = gradcam.generar_mapa(input_tensor, clase_predicha_idx)

    mapa_img = Image.fromarray(np.uint8(mapa * 255)).resize(img_original.size)
    mapa_np = np.array(mapa_img) / 255.0
    heatmap = cm.jet(mapa_np)[:, :, :3]
    img_np = np.array(img_original) / 255.0
    superpuesta = np.uint8((0.5 * img_np + 0.5 * heatmap) * 255)

    confianzas = {CLASES[i]: float(probabilidades[i]) for i in range(len(CLASES))}

    clase_predicha = CLASES[clase_predicha_idx]
    confianza_predicha = probabilidades[clase_predicha_idx] * 100
    texto_resultado = f"Predicción: {clase_predicha} ({confianza_predicha:.1f}% de confianza)"

    # Guardamos en memoria la imagen original y la predicción,
    # por si el usuario decide corregirla a continuación.
    estado_ultima_prediccion["imagen_original"] = img_original
    estado_ultima_prediccion["prediccion"] = clase_predicha
    estado_ultima_prediccion["confianza"] = confianza_predicha

    return superpuesta, confianzas, texto_resultado, gr.update(visible=True)


def guardar_correccion(clase_correcta):
    if estado_ultima_prediccion["imagen_original"] is None:
        return "Primero analiza una imagen antes de corregirla."

    os.makedirs(os.path.join(CARPETA_NUEVOS_DATOS, clase_correcta), exist_ok=True)

    marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_archivo = f"{clase_correcta}_{marca_tiempo}.png"
    ruta_guardado = os.path.join(CARPETA_NUEVOS_DATOS, clase_correcta, nombre_archivo)
    estado_ultima_prediccion["imagen_original"].save(ruta_guardado)

    # Registro en CSV para trazabilidad (auditoría del pipeline de reentrenamiento)
    existe_log = os.path.isfile(LOG_CORRECCIONES)
    with open(LOG_CORRECCIONES, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not existe_log:
            writer.writerow(["fecha_hora", "prediccion_modelo", "confianza_modelo", "clase_corregida", "archivo_guardado"])
        writer.writerow([
            marca_tiempo,
            estado_ultima_prediccion["prediccion"],
            f"{estado_ultima_prediccion['confianza']:.1f}%",
            clase_correcta,
            ruta_guardado,
        ])

    return (f"Corrección guardada: se registró como '{clase_correcta}' "
            f"(el modelo había predicho '{estado_ultima_prediccion['prediccion']}'). "
            f"Esta imagen se usará en el próximo ciclo de reentrenamiento.")


# ---------- Construcción de la interfaz ----------

with gr.Blocks(title="Clasificador de OCT — Demo") as demo:
    gr.Markdown(
        "# Clasificador de patrones patológicos en OCT\n"
        "Sube una imagen de tomografía de coherencia óptica (corte B-scan) para "
        "obtener una predicción entre 7 categorías (AMD, CNV, DME, Drusas, ERM, "
        "Normal, RVO), junto con un mapa Grad-CAM que muestra en qué región de "
        "la imagen se basó el modelo."
    )
    with gr.Row():
        with gr.Column():
            entrada_imagen = gr.Image(label="Imagen de OCT", type="numpy")
            boton_analizar = gr.Button("Analizar imagen", variant="primary")
        with gr.Column():
            salida_gradcam = gr.Image(label="Mapa de calor (Grad-CAM)")
            salida_confianza = gr.Label(label="Confianza por categoría", num_top_classes=7)
            salida_texto = gr.Textbox(label="Resultado", interactive=False)

    with gr.Group(visible=False) as panel_correccion:
        gr.Markdown("**¿La predicción fue incorrecta?** Indica la categoría correcta (según un especialista) para retroalimentar el modelo.")
        with gr.Row():
            selector_clase_correcta = gr.Dropdown(choices=CLASES, label="Categoría correcta")
            boton_corregir = gr.Button("Guardar corrección")
        texto_correccion = gr.Textbox(label="Estado de la corrección", interactive=False)

    boton_analizar.click(
        fn=predecir,
        inputs=entrada_imagen,
        outputs=[salida_gradcam, salida_confianza, salida_texto, panel_correccion],
    )

    boton_corregir.click(
        fn=guardar_correccion,
        inputs=selector_clase_correcta,
        outputs=texto_correccion,
    )

    gr.Markdown(
        "*Esta es una herramienta de apoyo con fines académicos y de investigación. "
        "No sustituye el diagnóstico de un especialista. El modelo se desarrolló con bases de datos públicas "
        "y no ha sido validado clínicamente ni con imágenes de otros equipos; la 'confianza' mostrada no es una "
        "probabilidad calibrada. No subas imágenes que permitan identificar a un paciente.*"
    )


if __name__ == "__main__":
    demo.launch()
