# Manual de Usuario — GhostPredict 

Aplicación de predicción de riesgo en un entorno inspirado en Pac-Man. Estima si Pac-Man perderá al menos una vida en las próximas 10 transiciones, a partir del estado actual del laberinto. 

## 1. Requisitos previos 

Antes de usar la aplicación, asegúrate de tener: 

- Python 3.10 o superior. 
- Las dependencias instaladas: 
```bash
pip install -r requirements.txt
``` 

Los datos originales en la carpeta documentos/: 

- games.csv 
- pacman_states.csv 
- ghost_states.csv 
- game_events.csv 
- game_metadata.csv 
- maze_layouts.json 

El modelo entrenado en artifacts/ghostpredict_models.joblib. Si no existe, ejecuta primero: python -m src.train 

## 2. Inicio de la aplicación 

Desde la raíz del proyecto: streamlit run app.py 

Se abrirá automáticamente en el navegador: 

```bash
 http://localhost:8501 
 ```

Si no se abre, copia la URL y pégala manualmente. 

## 3. Estructura de la interfaz 

La aplicación tiene 5 pestañas en la parte superior: 

![interfaz](/img/img(1).png)

|Pestaña|Propósito|
|---|---|
|Datos|Auditoría,integridadyreportes de limpieza<br>i|
|Exploración|Análisis exploratorio(EDA)interactivo|
|Entrenamiento|Ejecutar el entrenamiento de los 3 modelos|
|Evaluación|Métricas,matrices,exportación de resultados<br>ii|
|Predicción|Configurar un estadoyestimar el riesgo|



A continuación, se describe cada una. 

## 4. Pestaña  Datos 

### Qué muestra 

- **Fuentes originales:** tabla con filas, columnas, nulos y duplicados de cada CSV. 

- **Integridad referencial:** checks de claves y cardinalidades (partidas huérfanas, fantasmas faltantes, mapas inválidos). 

- **Reporte de limpieza por fuente:** filas antes/después, descartadas, nulos corregidos, duplicados eliminados. 

- **Reporte por variable:** una fila por columna con el detalle de qué se corrigió (texto -> número, centinela -> NaN, etc.). 

- **Dataset integrado:** vista previa de las primeras 20 filas del DataFrame final (138,234 estados × 29 columnas). 

### _Cómo usarla_ 

1. Abre la pestaña. 

2. Revisa que pacman_states tenga 138,234 filas tras la limpieza. 

3. Revisa que n_fantasmas sea 4 en todas las filas del integrado. 

4. Si hay advertencias (por ejemplo, "ejecuta python -m src.clean_all"), ejecuta el comando indicado y recarga. 

### _Qué hacer si falla_ 

|Síntoma|Solución|
|---|---|
|"Ejecutapython -m src.clean_allprimero"|Ejecuta ese comandoyrecarga|
|"No existe documentos/games.csv"|Copia los CSV a documentos/<br>i|
|Tabla vacía|Verificaque los CSV tengan contenido|

![interfaz](/img/img(1).png)
![interfaz](/img/img(2).png)
![interfaz](/img/img(3).png)
![interfaz](/img/img(4).png)
![interfaz](/img/img(5).png)


## 5. Pestaña  Exploración 

### Qué muestra 

- **Distribución de la etiqueta:** cuántos estados tienen pierde_vida=0 y =1, y el % de positivos. 

- **Distribución por mapa:** gráfico de barras comparando clases en M01–M05. 

- **Distribución por dirección:** gráfico de barras por N/S/E/O. 

- **Matriz de correlación:** mapa de calor de las variables numéricas. 

- **Comparación por clase:** boxplot de la variable seleccionada, separado por clase 0 vs clase 1. 

- **Interpretación automática:** top 10 de variables con mayor correlación absoluta con la etiqueta. 

### _Cómo usarla_ 

1. Abre la pestaña. 

2. Observa que la clase 0 domina (~69%) y la clase 1 es ~31%. Eso explica por qué usamos class_weight="balanced". 

3. En "Comparación por clase", selecciona g_bfs_min. La clase 1 (riesgo) tiene valores más bajos de distancia al fantasma. Esa es la señal principal del modelo. 

4. En "Interpretación automática", confirma que las features de ingeniería (BFS, Manhattan, amenazas) dominan la correlación. 

### _Interpretación_ 

- Si g_bfs_min es menor en clase 1 -> más cerca del fantasma -> más riesgo. 

- Si n_amenazas_3 es mayor en clase 1 -> más fantasmas peligrosos cerca. 

- Si tiempo_poder es menor en clase 1 -> menos protección. 

![interfaz](/img/img(6).png)
![interfaz](/img/img(7).png)

## 6. Pestaña  Entrenamiento 

### Qué muestra 

- Tamaño del dataset (filas y partidas). 

- Botón  Entrenar los 3 modelos y baseline". 

- Log de experimentos (artifacts/experiments_log.csv) con configuración, semilla, tiempo y métricas. 

### _Cómo usarla_ 

1. Abre la pestaña. 

2. Pulsa " Entrenar los 3 modelos y baseline". 

3. Espera 3-5 minutos (RandomForest es el más lento). 

4. Al terminar, verás: 

   - a. [baseline] F1=0.000  ROC-AUC=0.500 
   - b. [logreg] F1=0.710  ROC-AUC=0.888 
   - c. [dtree] F1=0.693  ROC-AUC=0.871 
   - d. [rf] F1=0.720  ROC-AUC=0.896 

5. El modelo se guarda en artifacts/ghostpredict_models.joblib. 

### _Advertencia_ 

- No cierres la pestaña durante el entrenamiento. 

- Si ya existe un modelo entrenado, este botón lo sobrescribe. 

![interfaz](/img/img(8).png)
![interfaz](/img/img(9).png)

## 7. Pestaña  Evaluación 

### _Qué muestra_ 

- **Comparativa de modelos:** tabla con Accuracy, Precision, Recall, F1, ROC-AUC y umbral de cada modelo. 

- **Detalle del modelo seleccionado:** umbral, matriz de confusión, curva precisión-recall. 

- **Errores por mapa:** FP_rate, FN_rate, precision y recall por M01–M05. 

- **4 experimentos:** tabla etapa × modelo con F1 comparativo. 

- **Exportación:** botones para descargar CSV y PDF. 

### _Cómo usarla_ 

1. Abre la pestaña. 

2. En "Comparativa de modelos", verifica que RandomForest es el mejor (F1=0.720, ROCAUC=0.896). 

3. En "Ver detalle", selecciona rf. 

**4. Observa la matriz de confusión:** 

   - a. TN=12,231: estados sin riesgo bien clasificados. 

   - b. FP=2,894: falsos positivos (se predijo riesgo y no hubo). 

   - c. FN=1,301: falsos negativos (se predijo sin riesgo y sí hubo). 

   - d. TP=5,396: estados con riesgo bien clasificados. 

5. En "Errores por mapa", confirma que M05 tiene el FN_rate más alto (0.270): es el mapa más difícil. 

6. Descarga el CSV o el PDF para el informe. 

### _Interpretación del umbral_ 

- El umbral 0.45 se eligió en validación, no en test. 

- Significa: si prob ≥ 0.45, se predice clase 1 (riesgo). 

- Umbral bajo -> más recall (detecta más riesgos) pero más falsos positivos. 

- Umbral alto -> más precision (menos falsas alarmas) pero más FN. 

![interfaz](/img/img(10).png)
![interfaz](/img/img(11).png)

## 8. Pestaña  Predicción 

Esta es la vista principal de uso. Permite configurar un estado del laberinto y obtener la probabilidad de que Pac-Man pierda una vida. 

### _Flujo de uso_ 

1. **Selecciona el mapa** (M01–M05) en el desplegable superior. 

2. **Configura Pac-Man:** coordenadas x (columna) e y (fila). 

3. **Configura los 4 fantasmas:** coordenadas y si están vulnerables. 

   - a. Un fantasma vulnerable (✓) no mata. 

   - b. Un fantasma no vulnerable (X) mata si colisiona. 

4. Configura las variables observables: 

   - a. Vidas (1-5). 

   - b. Tiempo de poder (0-20). 

   - c. Dirección (N/S/E/O). 

   - d. Estrategia (evasivo/híbrido/aleatorio). 

   - e. Agresividad (0.0-1.0). 

5. **Revisa el laberinto:** se dibuja con paredes azules, caminos oscuros,Pac-Man amarillo y fantasmas rojos (no vulnerables) o grises (vulnerables). 

6. **Pulsa** " Estimar riesgo". 

### _Qué muestra el resultado_ 

- **Probabilidad de perder vida:** valor entre 0 y 1 

- **Umbral:** valor congelado del modelo. 

- **Clase predicha:** 1 (riesgo) o 0 (sin riesgo). 

- **Mensaje interpretativo:** 

   - Riesgo alto: se espera al menos una muerte en 10 turnos. 

   - Riesgo bajo: no se espera muerte en 10 turnos. 

- **Nota:** "La probabilidad no garantiza el resultado futuro." 

### _Validaciones automáticas_ 

La app rechaza configuraciones inválidas: 

|Error|Causa|
|---|---|
|"Pac-Man enpared"|Coordenada sobre #|
|"Pac-Man fuera del mapa"|Coordenada fuera de rango|
|"Fantasma N enpared"|Ídempara fantasmas|
|"Pac-Man colisiona con fantasma N no vulnerable"|Misma celdayfantasma no vulnerable|



Si hay errores, no se produce predicción. Corrige la configuración y vuelve a intentar. 

Ejemplo práctico 
Estado de riesgo alto: 
- Mapa: M01. 
- Pac-Man: (3, 3). 
- Fantasma 1 (no vulnerable): (4, 3) -> a 1 celda de distancia. 
- Fantasma 2 (no vulnerable): (5, 4). 
- Fantasmas 3 y 4: vulnerables o lejanos. 
- Vidas: 1. 
- Tiempo de poder: 0. 
Resultado esperado: probabilidad ~0.85 -> clase 1 (riesgo). 

Estado de riesgo bajo:
- Mapa: M01. 
- Pac-Man: (1, 1). 
- Todos los fantasmas lejos (esquinas opuestas). 
- Vidas: 3. 
- Tiempo de poder: 5. 

Resultado esperado: probabilidad ~0.10 -> clase 0 (sin riesgo). 

![interfaz](/img/img(12).png)
![interfaz](/img/img(13).png)
![interfaz](/img/img(14).png)
![interfaz](/img/img(15).png)

## 9. Flujo completo recomendado 

Primera vez que usas la app: 

1. Datos -> verifica que los CSV se cargaron correctamente. 
2. Exploración -> familiarízate con la distribución de clases. 
3. Entrenamiento -> pulsa "Entrenar" si no hay modelo guardado.
4. Evaluación -> revisa las métricas del modelo. 
5. Predicción -> configura un estado y obtén la probabilidad. 

Usos posteriores: 

1. Abre la app (el modelo ya está cargado). 
2. Ve directo a Predicción. 
3. Configura el estado y pulsa "Estimar riesgo". 
   
## 10. Solución de errores comunes 

### **"ModuleNotFoundError: No module named 'streamlit'"** 

```bash
pip install -r requirements.txt 
```

**"FileNotFoundError: documentos/pacman_states.csv"** 

Copia los CSV a documentos/: 

proyecto/ 

- ├ ── app.py 
- ├ ── documentos/ 
- │ ├ ── games.csv 
- │ ├ ── pacman_states.csv 
- │ ├ ── ghost_states.csv 
- │ ├ ── game_events.csv 
- │ ├ ── game_metadata.csv
- │   └── maze_layouts.json 

### **"No existe artifacts/ghostpredict_models.joblib"** 

Ejecuta primero: 
```bash 
python -m src.train 
```

### **"ImportError: attempted relative import with no known parent package"** 

Asegúrate de ejecutar: streamlit run app.py Desde la raíz del proyecto, no desde src/. 

### **La app carga, pero la pestaña Datos está vacía** 

Ejecuta el pipeline completo: 

```bash 
python -m src.clean_all 
``` 
```bash 
python -m src.integrate 
```
```bash 
python -m src.features_fast 
```

### **"Pac-Man en pared"** 

Revisa el laberinto: las celdas azules son paredes. Elige una celda oscura. 

### **La predicción tarda mucho** 

La primera predicción puede tardar 5-10 segundos porque carga el modelo. Las siguientes son instantáneas. 

## 11. Glosario 

|Término|Significado|
|---|---|
|Estado|Observación de unapartida en un turno t:(partida_id,turno)|
|Etiqueta|pierde_vida∈ {0,1}|
|Umbral|Probabilidad mínimaparapredecir clase 1|
|BFS<br>t|Búsqueda en anchura: distancia realpor caminos transitables|
|Manhattan|Distanciageométrica ignorandoparedes|
|Fuga de información|Usar datos no disponibles en t(prohibido)<br>i|
|Split agrupado|Separarporpartidapara evitar fuga entre conjuntos|
|Baseline|Modelo de referencia(clase mayoritaria)|



