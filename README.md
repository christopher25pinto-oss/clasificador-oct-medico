# Clasificador OCT médico: adaptación por sitio

Clasificador de tomografía de coherencia óptica (OCT) retiniana en 7 categorías (NORMAL, DRUSEN, CNV, DME, AMD, RVO, ERM) y código del estudio **"Adaptación por sitio de un clasificador OCT: ¿cuántos pacientes locales se necesitan, y por qué las mitigaciones comunes no bastaron?"** (manuscrito en preparación).

> **Aviso:** es un proyecto de investigación y docencia. No es un dispositivo médico y **no debe usarse para diagnóstico**. El estudio usa sitios simulados con datos públicos y no es una validación clínica.

## Pregunta del estudio

Los clasificadores de OCT suelen perder rendimiento en un hospital o equipo nuevo. Medimos cuántos pacientes etiquetados del sitio nuevo hacen falta para recuperarlo y si las mitigaciones habituales (adaptación de dominio, preentrenamiento con segmentación, Grad-CAM, abstención por confianza) pueden reemplazar esos datos.

## Resultados principales

| Sitio simulado | Sin datos del sitio (k = 0) | Con 40 pacientes del sitio |
|---|---|---|
| Noor Eye Hospital (133 pacientes de prueba) | 49.8 % | 81.9 % (84.7 % con 80) |
| Duke iAMD (96 pacientes de prueba, otro equipo) | 76.4 % | 88.3–88.6 % (dos semillas) |

Medida: recall balanceado. El criterio fijado de antemano en Noor (≥ 80 % con ≤ 40 pacientes) se cumplió en k = 40.

- En iAMD, el AUROC por paciente ya era ≈ 0.99 sin datos del sitio: parte de la pérdida era un cambio de umbral. Recalibrar solo el umbral recuperó 0.6–3.7 puntos y reentrenar sumó hasta 6.3 más.
- FDA, DANN, una fuente adicional y el preentrenamiento con segmentación **no** quitaron la dependencia de la fuente de datos (localización: −2.64 puntos; IC 95 % −10.31 a +4.30).
- Grad-CAM cayó dentro de la lesión más que el azar, pero la prueba de oclusión fue inconclusa en el modelo principal: no se demostró que el modelo use la anatomía de la lesión.
- La abstención por confianza alcanzó 86–87 % de recall frente a la meta de 90 %.

![Curva de adaptación en Noor](imagenes/figura_noor_adaptacion.png)

![Curva de adaptación en Duke iAMD](imagenes/figura_iamd_adaptacion.png)

## Estructura del repositorio

```
├─ app_streamlit.py        demo en Streamlit
├─ mejor_modelo_oct.pt     pesos de la demo
├─ requirements.txt
├─ codigo/                 scripts de entrenamiento y análisis del estudio
├─ protocolos/             protocolos escritos y fechados antes de ver resultados
├─ resultados/             resúmenes (JSON/CSV) de los análisis
├─ imagenes/               figuras
└─ docs/                   póster del curso
```

## Demo en Streamlit

```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

La demo usa `mejor_modelo_oct.pt`, subido antes de los experimentos de adaptación por sitio descritos aquí. Los resultados del estudio no se aplican automáticamente a ese modelo.

## Cómo reproducir el estudio

Los scripts de `codigo/` van juntos y se ejecutan desde esa carpeta con Python 3.12 y PyTorch 2.11. La curva de Noor tiene tres etapas:

```bash
py -3.12 curva_sitio.py contar
py -3.12 curva_sitio.py correr --ks 0 5 10 20 40 --subs 1 --seed 1
py -3.12 curva_sitio.py analizar --ks 0 5 10 20 40 80 --subs 1 2 3 --seeds 1
```

Las demás etapas (Duke iAMD, abstención, recalibración, validación cruzada en AROI, oclusión) tienen su propio script en `codigo/`.

**Rigor y reproducibilidad.** Cada familia de análisis tiene un protocolo fechado en `protocolos/`; los análisis posteriores a ver resultados se marcan como extensión o exploratorios. Los intervalos de confianza remuestrean pacientes (5 000 remuestreos, semilla fija).

## Datos

No se redistribuyen imágenes. Los conjuntos se obtienen de sus fuentes originales y bajo sus licencias:

- Kermany et al., *Cell* 2018 (entrenamiento y prueba interna).
- OCTDL (Kulyabin et al., *Scientific Data* 2024) y OCTID (Gholami et al., 2020).
- Noor Eye Hospital (Rasti et al., *IEEE TMI* 2018): sitio simulado 1.
- Duke iAMD (Farsiu et al., *Ophthalmology* 2014): sitio simulado 2; **solo uso en investigación**.
- AROI (Melinščak et al., *Automatika* 2021): experimentos de segmentación.

## Autores

Christopher Pinto Torres, Karol Naymarie Choque Pereyra y Joel Gustavo Rondón Rodriguez. Facultad de Medicina Humana, Universidad Católica de Santa María, Arequipa, Perú.

## Licencia

Por definir.
