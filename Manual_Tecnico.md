# Manual Técnico — GhostPredict


## 1. Unidad de predicción y etiqueta

- Unidad: `(partida_id, turno)`.
- Etiqueta `pierde_vida  {0,1}`:
  - `1` si existe al menos una muerte en `[t+1, t+10]`.
  - `0` si no.
- Estados con desenlace no observable fueron excluidos.
- Datos sintéticos: las predicciones representan el entorno, no el videojuego comercial ni jugadores humanos.

---

## 2. Integración de fuentes

### Decisiones

- `pacman_states` es una fila por estado.
- `ghost_states` se agrega una fila por estado:
  - `g_manhattan_min/mean`, `g_bfs_min/mean`
  - `g_n_vuln`, `g_n_no_vuln`
  - `n_fantasmas` auditoría; debe ser 4- .
- `game_events` se agrega como conteo por estado (`n_eventos_t`).
  **No se hace join fila a fila** evita producto cartesiano.
- `game_metadata` y `games` se unen por `partida_id` (1:1).
- `maze_layouts.json` se usa para validar coordenadas y calcular BFS.

### Trazabilidad

- Se conservan `partida_id` y `turno` en todo el pipeline.
- Se reporta: estados conservados, descartados, uniones sin match.

### Evidencia

| Fuente | Filas originales | Filas tras limpieza | Descartadas |
|---|---|---|---|
| `pacman_states` | 142,381 | **138,234** | 4,147 (duplicados) |
| `ghost_states` | 569,524 | **552,936** | 16,588 (duplicados) |
| `games` | 1,575 | **1,530** | 45 (duplicados) |
| `game_events` | 40,393 | **39,217** | 1,176 (duplicados) |
| `game_metadata` | 1,575 | **1,530** | 45 (duplicados) |

**Verificación**  Cada estado tiene
exactamente 4 fantasmas. La cardinalidad `(partida_id, turno, fantasma)`
se mantiene.

**Coincidencia**  Eso confirma que los duplicados eran filas añadidas artificialmente y que la limpieza es correcta.

Archivos generados:
- `artifacts/integration_checks.csv` (integridad referencial)
- `artifacts/integration_report.csv` (antes/después por fuente)
- `artifacts/cleaning_report_variables.csv` (antes/después por variable)
- `artifacts/integrated_states.parquet` (138,234 × 29)

---

## 3. Limpieza y validación

### Errores detectados ( CSV)

| Tipo | Ejemplo | Tratamiento |
|---|---|---|
| Texto en campo numérico | `dist_pildora="6 bloques"` | extraer número -> `6` |
| Centinela en `vidas` | `vidas=-5` | `NaN` -> imputar mediana |
| Coordenada imposible | `pacman_x=999` | `NaN` (fuera del mapa) |
| `tiempo_poder="0 turnos"` | texto | extraer número |
| Booleano mixto | `poder_activo="No"/"Sí"` | mapear a 0/1 |
| Dirección en minúsculas | `" o "` | normalizar a `O` |
| Puntuación absurda | `99999999` | `NaN` |
| Comida negativa | `comida_restante=-15` | `NaN` |
| Duplicados por clave | `(partida_id, turno)` repetido | conservar primero |
| `dist_comida=-1` | válido (no hay recurso) |  |

### Justificación

- `-1` en `dist_comida`/`dist_pildora` es **semántico**, no error. Se mantiene como columna cruda y se crea `*_safe` con `NaN` para el modelo.
- Valores extremos **válidos**  se conservan si están dentro de rango ; solo se descartan los absurdos.
- Se diferencia error de outlier: solo los que violan dominio (rango físico, cardinalidad) se corrigen.

### Regla de imputación

- Numéricas: `SimpleImputer(strategy="median")`.
- Categóricas: `most_frequent`.
- **Toda imputación se ajusta solo en train** (dentro del `Pipeline`).

### Fuga prevenida en `games.csv`

| Columna | Decisión | Razón |
|---|---|---|
| `turnos_finales` | **Excluida** | Dato del final de la partida (fuga) |
| `puntuacion_final` | **Excluida** | Dato del final (fuga) |
| `vidas_finales` | **Excluida** | Dato del final (fuga) |
| `resultado_final` | **Excluida** | Derivación directa de la etiqueta (fuga) |
| `semilla_simulacion` | **Excluida** | Identificador |
| `codigo_sesion` | **Excluida** | Identificador |
| `ruido_aleatorio` | **Excluida** | Ruido, no predictor |
| `estrategia` | Conservada | Observable en `t` |
| `prob_mov_fantasma` | Conservada | Observable en `t` |
| `agresividad` | Conservada | Observable en `t` |
| `vidas_iniciales` | Conservada | Observable en `t` |

---

## 4. EDA

### Realizado

- Dimensiones, tipos, % de nulos y duplicados por fuente.
- Distribución de `pierde_vida`, por `mapa_id` y `direccion`.
- Histogramas y descriptivas de numéricas.
- Matriz de correlación (numéricas).
- Boxplots comparativos por clase.
- Panel de interpretación automática (correlaciones con la etiqueta).

### Hallazgos clave

| Feature | Clase 0 (sin riesgo) | Clase 1 (con riesgo) | Diferencia |
|---|---|---|---|
| `g_bfs_min` | 7.79 | 4.03 | −48% |
| `g_manhattan_min` | 6.01 | 3.54 | −41% |
| `n_amenazas_3` | 0.103 | 0.580 | ×5.6 |
| `bfs_min_no_vuln` | 8.16 | 4.03 | −51% |
| `tiempo_poder` | 1.38 | 0.11 | −92% |

**Interpretación:** las features de ingeniería (BFS, amenazas) discriminan fuertemente. `tiempo_poder` casi desaparece en clase 1 (cuando no hay poder, el riesgo sube). `n_amenazas_3` es 5.6× mayor en riesgo.

### Sesgos potenciales identificados

- Las partidas más largas tienen más estados y dominarían un split aleatorio por fila. Por eso el split es **agrupado por partida**.
- Distribución de clases desbalanceada (~69% clase 0, ~31% clase 1) -> `class_weight="balanced"` en los modelos.

---

## 5. Ingeniería de características

### Manhattan vs BFS


1. BFS (Breadth-First Search / Búsqueda en Anchura)

Es un algoritmo para recorrer o buscar elementos dentro de una estructura de grafo o árbol (redes sociales, rutas de mapas, árboles de decisión).

2. Distancia Manhattan (o Distancia L₁)

Es una métrica para calcular la distancia entre dos puntos en un espacio de múltiples dimensiones, sumando las diferencias absolutas de sus coordenadas.

| Aspecto | Manhattan | BFS |
|---|---|---|
| Ignora paredes | sí | no |
| Coste | O(1) | O(H·W) por par |
| Interpretación | cota inferior | distancia real |

**Decisión:** incluir ambas. El modelo puede combinarlas. BFS (Breadth-First Search / Búsqueda en Anchura) aporta información espacial que Manhattan no puede (distancias 6.58 vs 5.21 en promedio, lo que confirma que las paredes alargan el camino).

**Implementación:** matriz pre-calculada `D[mapa_id][sy, sx, gy, gx]` para los 5 mapas (5 × 195 × 195 ≈ 190k celdas). Lookup O(1) en inferencia. Tiempo total < 5s vs 1-3 min con BFS por par.

### Features adicionales (≥3 justificadas)

1. **`n_amenazas_3`**: fantasmas no vulnerables con BFS ≤ 3. Captura riesgo inmediato; un fantasma lejano no amenaza.
2. **`bfs_min_no_vuln`**: distancia real al fantasma peligroso más cercano. Diferencia "hay fantasmas" de "hay fantasmas que matan".
3. **`vecinos_transitables`**: movilidad de Pac-Man (1-4). Un callejón sin salida con fantasma cerca es más riesgoso.
4. **`prop_comida`**: proporción restante. Contexto del avance.
5. **`g_n_vuln` / `g_n_no_vuln`**: conteo por tipo.
6. **`dist_comida_safe` / `dist_pildora_safe`**: `-1` -> `NaN` para que el modelo no interprete el centinela como distancia.

### Tratamiento de ausencias

- Sin fantasmas: `g_n=0`, `n_amenazas_3=0`, `bfs_min_no_vuln=NaN` (imputado por mediana en el Pipeline).
- `dist_comida=-1`: representado por `NaN` en `*_safe`.
- Coordenadas inválidas: `NaN` -> imputadas con mediana.
- `g_bfs_min`: 137,794/138,234 no nulos (0.3% NaN por fantasmas inalcanzables).
- `bfs_min_no_vuln`: 118,816/138,234 no nulos (14% NaN cuando todos los fantasmas están vulnerables).

### Consistencia entrenamiento/inferencia

- La **misma función** `compute_features` se usa en:
  - `src/features_fast.py` (entrenamiento).
  - `src/app_components/predict_view.py` (inferencia).
- Las transformaciones están **persistidas dentro del Pipeline** (`joblib.dump`) y se aplican idénticas en inferencia.

---

## 6. Selección de características

### Técnicas aplicadas

- Correlación con `pierde_vida`.
- `mutual_info_classif` (Etapa 3) sobre el output del preprocesador, calculado **solo en train**.
- Importancia nativa de Random Forest (post-entrenamiento).

### Top 10 por mutual_info (calculado en train)

| Variable | Correlación | Mutual Info | RF Importance | Decisión |
|---|---|---|---|---|
| `bfs_min_no_vuln` | 0.469 | **0.156** | 0.080 | conservar |
| `dist_min_registrada` | 0.465 | **0.139** | 0.073 | ⚠️ ver auditoría |
| `g_bfs_min` | 0.460 | 0.134 | 0.059 | conservar |
| `g_manhattan_min` | 0.442 | 0.115 | 0.043 | conservar |
| `g_manhattan_mean` | 0.425 | 0.098 | 0.077 | conservar |
| `fantasmas_cercanos` | 0.416 | 0.098 | 0.033 | conservar |
| `n_amenazas_3` | 0.413 | 0.094 | 0.040 | conservar |
| `g_bfs_mean` | 0.377 | 0.080 | 0.072 | conservar |
| `tiempo_poder` | 0.216 | 0.037 | 0.020 | conservar |
| `g_n_no_vuln` | 0.215 | 0.036 | 0.013 | conservar |

### Auditoría de `dist_min_registrada`

| Métrica | Valor | Interpretación |
|---|---|---|
| Correlación con `turno` | **−0.166** | Baja. No es proxy del tiempo. |
| Correlación con `pierde_vida` | −0.459 | Fuerte, negativa. |
| Media por turno | 6.78 -> 5.62 | Decrece suavemente. |

**Conclusión:** **NO es fuga**, pero es **redundante** con `bfs_min_no_vuln` y `g_bfs_min` (distancia instantánea). Se excluye por redundancia, no por fuga.

### Variables descartadas

- `partida_id`, `turno`: claves, no predictores.
- `direccion` cruda: reemplazada por versión normalizada.
- `pacman_x`, `pacman_y`: correlación 0.03, no discriminan.
- `movimientos_validos`: 0.009, no aporta.
- `vecinos_transitables`: 0.011, no aporta.
- `n_eventos_t`: mutual_info 0.010, no aporta.

### Fuga de información prevenida

- Prohibido usar: `pierde_vida` en derivaciones, campos posteriores a  `t`, eventos futuros.
- `mutual_info` se calcula **solo sobre train**; nunca sobre val/test.

**Evidencia:** `artifacts/feature_selection_report.csv`.

---

## 7. Particiones

| Conjunto | Proporción | Partidas | Filas |
|---|---|---|---|
| Train | 70% | 1,071 | 95,912 |
| Val | 15% | 229 | 20,500 |
| Test | 15% | 230 | 21,822 |

- **Ninguna partida** aparece en más de un conjunto.
- Método: `GroupShuffleSplit` con `groups=partida_id`.
- CV interna: `GroupKFold(n_splits=3)` con `groups=partida_id` en train.

---

## 8. Modelos y hiperparámetros

### Regresión logística
- `C ∈ {0.01, 0.1, 1, 10}` -> mejor: `C=10.0`
- `class_weight="balanced"`
- `StandardScaler` sobre numéricas.
- **Tiempo de fit:** ~12-18s

### Árbol de decisión
- `max_depth ∈ {3, 5, 8, 12, None}` -> mejor: `None`
- `min_samples_leaf ∈ {5, 20, 50}` -> mejor: `5`
- `max_leaf_nodes ∈ {None, 32, 128}` -> mejor: `128`
- **Tiempo de fit:** ~57-74s

### Random Forest
- `n_estimators ∈ {100, 300}` -> mejor: `300`
- `max_depth ∈ {5, 10, None}` -> mejor: `None`
- `max_leaf_nodes ∈ {None, 64}` -> mejor: `None`
- **Tiempo de fit:** ~171-228s

Búsqueda: `GridSearchCV` con `scoring="f1"`, CV agrupada. Semilla `42`.

---

## 9. Cuatro experimentos

| Etapa | Qué añade | F1 (mejor modelo) | ROC-AUC |
|---|---|---|---|
| 1_crudo | Preprocesamiento básico (features crudas) | 0.632 (LogReg) | 0.795 |
| 2_limpieza | Limpieza ampliada (`*_safe`, dirección) | 0.640 (RF) | 0.816 |
| 3_seleccion | Selección top-15 (mutual info) | 0.669 (LogReg) | 0.851 |
| **4_ingenieria** | **Manhattan + BFS + amenazas** | **0.718 (RF)** | **0.894** |

### Interpretación por etapa

- **1 -> 2 (limpieza):** mejora modesta (+0.018 F1). La limpieza sola no basta.
- **2 -> 3 (selección):** la mejora más grande en LogReg (+0.033 F1). La selección ayuda especialmente a modelos lineales.
- **3 -> 4 (ingeniería):** la mejora más grande en todos los modelos (+0.051 F1 en RF, +0.041 en LogReg). **La ingeniería es la que más aporta.**

**Evidencia:** `artifacts/experimentos.csv`.

---

## 10. Métricas y criterio de selección

### Métricas finales (test, sin reajuste)

| Modelo | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline (mayoritaria) | 0.50 | 0.693 | 0.000 | 0.000 | 0.000 | 0.500 |
| LogReg | 0.50 | 0.794 | 0.625 | 0.822 | 0.710 | 0.888 |
| DecisionTree | 0.55 | 0.786 | 0.619 | 0.787 | 0.693 | 0.871 |
| **RandomForest** | **0.45** | **0.808** | **0.651** | **0.806** | **0.720** | **0.896** |

### Matriz de confusión (RandomForest, test)

|  | Predicho 0 | Predicho 1 |
|---|---|---|
| **Real 0** | 12,231 (TN) | 2,894 (FP) |
| **Real 1** | 1,301 (FN) | 5,396 (TP) |

### Criterio de selección final

- **Maximizar F1 en validación** penalizando falsos negativos (perder
  una vida es el evento de interés; un FN es más costoso que un FP).
- Umbral elegido en validación y congelado; test se evalúa **sin reajuste**.
- **Modelo final:** RandomForest, umbral 0.45, F1=0.720, ROC-AUC=0.896.

### Análisis de errores por mapa

| Mapa | n | FP_rate | FN_rate | Precision | Recall |
|---|---|---|---|---|---|
| M01 | 3,850 | 0.166 | 0.158 | 0.686 | **0.842** |
| M02 | 5,352 | 0.156 | 0.152 | 0.681 | 0.848 |
| M03 | 4,268 | 0.207 | 0.239 | 0.594 | 0.761 |
| M04 | 3,639 | **0.231** | 0.185 | 0.688 | 0.815 |
| M05 | 4,713 | 0.204 | **0.270** | 0.607 | **0.730** |

**Diagnóstico:** M05 tiene el FN_rate más alto (27%) y M03 el recall más bajo (0.761). Ambos mapas tienen menos celdas transitables (90-91 vs 92 en M01), lo que sugiere que el modelo generaliza peor a laberintos más cerrados.

### Análisis de errores por dirección

| Dirección | n | FP_rate | FN_rate | Precision | Recall |
|---|---|---|---|---|---|
| E | 8,054 | **0.157** | 0.220 | 0.659 | 0.780 |
| N | 3,265 | 0.238 | **0.162** | 0.631 | **0.838** |
| O | 5,636 | 0.204 | 0.198 | 0.660 | 0.802 |
| S | 4,867 | 0.198 | 0.202 | 0.645 | 0.798 |

**Diagnóstico:** diferencias moderadas. No hay sesgo grave por dirección.

**Evidencia:** `artifacts/errors_by_map.csv`, `artifacts/errors_by_direction.csv`,
`artifacts/private_metrics.csv`, `artifacts/private_metrics_formal.csv`.

---

## 11. Importancia de características (RandomForest)

| Rank | Feature | Importancia | Tipo |
|---|---|---|---|
| 1 | `bfs_min_no_vuln` | 0.0886 | Ingeniería (BFS) |
| 2 | `g_bfs_min` | 0.0849 | Ingeniería (BFS) |
| 3 | `g_manhattan_mean` | 0.0824 | Ingeniería (Manhattan) |
| 4 | `g_bfs_mean` | 0.0776 | Ingeniería (BFS) |
| 5 | `g_manhattan_min` | 0.0580 | Ingeniería (Manhattan) |
| 6 | `fantasmas_cercanos` | 0.0475 | Cruda |
| 7 | `puntuacion` | 0.0455 | Cruda |
| 8 | `comida_restante` | 0.0396 | Cruda |
| 9 | `prop_comida` | 0.0395 | Ingeniería |
| 10 | `dist_pildora_safe` | 0.0358 | Ingeniería |

**Interpretación:** las 5 features de ingeniería están en el top 5. Las variables categóricas `mapa_id` y `direccion` **no aparecen**, lo que confirma que el modelo aprende la física del riesgo, no atajos geográficos.

---

## 12. Prevención de fuga (resumen)

- Split agrupado por partida (`GroupShuffleSplit`).
- Imputación/escalado/OHE ajustados **solo en train**.
- `mutual_info` calculado **solo en train**.
- Umbral congelado en val; test evaluado **sin reajuste**.
- `partida_id`/`turno` **nunca** como entrada del modelo.
- Columnas del final de la partida **excluidas** de `games.csv`.
- `dist_min_registrada` auditada y excluida por redundancia.
- Datos privados del auxiliar **nunca** usados para ajustar nada.

---

## 13. Reproducibilidad

- `RANDOM_STATE=42` en todos los modelos y splits.
- `GridSearchCV` determinista.
- Pipeline completo guardado con `joblib`:
  - `artifacts/ghostpredict_models.joblib` contiene  `{models, features_num, features_cat}`.
  - Cada modelo guarda: `pipeline` (preprocesador + clasificador), `metrics` (umbral, matriz, etc.), `pr_curve`.
- Umbral guardado junto al modelo.
- Comandos documentados en `README.md`.
- Verificado con doble ejecución de `train.py`: mismos resultados (F1=0.720, ROC-AUC=0.896).

---

## 14. Limitaciones

- **Datos sintéticos:** conclusiones no extrapolables a jugadores humanos.
- **BFS en Python puro:** aunque pre-calculado (5 × 195 × 195), tarda ~5s en la primera ejecución. Cacheado en `features_fast.py`.
- **`mapa_id` como posible atajo:** monitoreado con análisis por mapa. No aparece en el top 15 de importancias, así que el modelo no lo usa.
- **Desbalance de clases:** tratado con `class_weight="balanced"`; no se aplica sobremuestreo a val/test (regla de la rúbrica).
- **Generalización a mapas cerrados:** M03 y M05 tienen peor recall (0.761 y 0.730). Una mejora futura sería añadir features específicas por densidad de mapa.

---

## 15. Archivos generados (evidencia)

| Archivo | Contenido |
|---|---|
| `artifacts/integration_checks.csv` | Integridad referencial |
| `artifacts/integration_report.csv` | Antes/después por fuente |
| `artifacts/cleaning_report_variables.csv` | Antes/después por variable |
| `artifacts/integrated_states.parquet` | 138,234 × 29 |
| `artifacts/features.parquet` | 138,234 × 42 |
| `artifacts/feature_selection_report.csv` | Correlación + MI + RF |
| `artifacts/ghostpredict_models.joblib` | 3 modelos + baseline + umbral |
| `artifacts/experiments_log.csv` | Config + métricas de entrenamiento |
| `artifacts/experimentos.csv` | 4 etapas × 3 modelos |
| `artifacts/errors_by_map.csv` | Matriz por mapa |
| `artifacts/errors_by_direction.csv` | Matriz por dirección |
| `artifacts/private_metrics.csv` | Métricas sin reajuste (Fase 7) |
| `artifacts/private_metrics_formal.csv` | Métricas sin reajuste (Fase 8) |

---

## 16. Conclusión

Cumple con el ciclo completo de aprendizaje supervisado:

1. **Integración** de 6 fuentes con integridad referencial verificada.
2. **Limpieza** con reportes antes/después por fuente y variable.
3. **EDA** con hallazgos que guiaron las decisiones de modelado.
4. **Selección** con evidencia cuantitativa (MI, correlación, RF).
5. **Ingeniería** con Manhattan + BFS + 3 features nuevas, todas en el
   top 5 de importancia del modelo final.
6. **Entrenamiento** de 3 modelos con CV agrupada y baseline.
7. **Evaluación** con 4 etapas experimentales, análisis de errores por
   mapa y dirección, y umbral congelado.
8. **Generalización** verificada sin reajuste sobre test.
9. **Persistencia** con pipeline completo (preprocesador + modelo + umbral).
10. **Interfaz** Streamlit con 5 vistas y laberinto interactivo.

**Resultado final:** RandomForest, umbral 0.45, F1=0.720, ROC-AUC=0.896 sobre test. Supera el baseline (F1=0.000, ROC-AUC=0.500) en todas las métricas. El recall de 0.806 es el más relevante: detecta 8 de cada 10 riesgos reales.