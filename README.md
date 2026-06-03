# Modelación Hidrológica de la Cuenca del Río Uré mediante GR4J y Machine Learning

**Curso:** Modelación de Hidrosistemas – ICYA 4715  
**Universidad de los Andes | Primer semestre 2026**  
**Autores:** Estefanía Aguirre R., Laura J. Gutiérrez A., Juan Felipe Martínez S., Mariana S. Plata C.

---

## Descripción

Este repositorio contiene el código, datos y resultados del proyecto final del curso ICYA 4715. Se implementa el modelo conceptual lluvia-escorrentía **GR4J** sobre la cuenca del río Uré (Córdoba, Colombia) e integra tres enfoques de análisis:

1. **Análisis de sensibilidad global** mediante el método de Sobol (SALib)
2. **Calibración y propagación de incertidumbre** con Differential Evolution y GLUE (Monte Carlo)
3. **Inversión de parámetros** con Physics-Informed Neural Networks (PINN-LSTM) y un modelo híbrido GR4J-LSTM diferenciable

---

## Estructura del repositorio

```
gr4j-ure/
│
├── data/
│   └── Datos.csv                  # Serie diaria: Date, P, ETP, Qmm (2007–2019)
│
├── notebooks/
│   ├── proyecto_V3.ipynb          # Pipeline principal: GR4J, Sobol, DE, GLUE
│   └── Modelo_Hibrido.ipynb       # Modelo híbrido GR4J diferenciable + LSTM
│
├── src/
│   ├── gr4j_pinn_lstm.py          # PINN-LSTM para inversión de parámetros
│   ├── camels_dataset.py          # Clase de dataset adaptada al CSV propio
│   ├── create_datasets.py         # Preprocesamiento y creación de splits
│   └── evaluation.py              # Función NSE y visualización de hidrogramas
│
├── results/
│   ├── result.csv                 # Resultados PINN-LSTM (NSE, parámetros)
│   └── multi_seed_summary.csv     # Repetibilidad PINN-LSTM (10 semillas)
│
├── environment.yml                # Entorno Conda reproducible
└── README.md
```

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/<usuario>/gr4j-ure.git
cd gr4j-ure
```

### 2. Crear el entorno Conda

```bash
conda env create -f environment.yml
conda activate gr4j-ure
```

---

## Reproducción de resultados

Todos los resultados del artículo se reproducen desde los notebooks y scripts indicados a continuación. Las semillas están fijas en el código para garantizar reproducibilidad exacta.

### Análisis de sensibilidad, calibración y GLUE

Abrir y ejecutar completamente:

```bash
jupyter notebook notebooks/proyecto_V3.ipynb
```

Este notebook reproduce:
- **Figura 3:** Series temporales de entrada (P, ETP, Q)
- **Tabla 2:** Índices de Sobol S1 y ST con intervalos de confianza
- **Tabla 3:** Índices de segundo orden S2
- **Tabla 4:** Parámetros calibrados con Differential Evolution
- **Figura 6:** Hidrogramas calibración y validación
- **Figura 7 y 8:** Diagramas de dispersión Q simulado vs observado
- **Tabla 4 (repetibilidad):** 10 semillas del optimizador
- **Figura 9 y 10:** Curvas de duración de caudales
- **Figura 11:** Bandas de incertidumbre GLUE (5–95%)
- **Figura 12:** Diagramas de identificabilidad (scatter KGE vs parámetros)
- **Figura 13:** Distribuciones posteriores
- **Figura 14:** Análisis de sensibilidad regional (RSA)

Semillas fijas relevantes:
- Calibración DE: `seed = 42`
- Monte Carlo GLUE: `seed = 22`

### Modelo híbrido GR4J-LSTM

```bash
jupyter notebook notebooks/Modelo_Hibrido.ipynb
```

Reproduce:
- **Anexo 7:** Serie de entrenamiento del modelo híbrido
- **Anexo 8:** Serie de validación del modelo híbrido
- **Tabla 5:** Parámetros estimados por el modelo híbrido

### PINN-LSTM (inversión de parámetros)

```bash
python src/gr4j_pinn_lstm.py \
    --data-dir data/Datos.csv \
    --run-dir results/pinn_lstm \
    --n-epoch 500 \
    --lstm-dim 128 \
    --n-layers 2 \
    --dropout 0.1 \
    --batch-size 32 \
    --seq-len 365 \
    --train-frac 0.7 \
    --warmup 40 \
    --patience 80 \
    --seed 42
```

Para reproducir el análisis de repetibilidad con 10 semillas (genera `multi_seed_summary.csv`), ejecutar el bloque `__main__` completo del script con las semillas `[1, 5, 10, 20, 42, 100, 123, 2024, 2025, 77]`.

Reproduce:
- **Anexo 9:** Entrenamiento PINN-LSTM
- **Anexo 10:** Validación PINN-LSTM
- **Tabla 6:** Parámetros estimados por PINN-LSTM
- **Tabla 8:** Resultados para diferentes semillas

---

## Datos

### Datos incluidos en el repositorio

| Archivo | Descripción | Periodo |
|---|---|---|
| `data/Datos.csv` | Serie diaria: precipitación (P, mm/d), evapotranspiración potencial (ETP, mm/d) y caudal observado (Qmm, mm/d) | 2007–2019 |

Formato del CSV (separador `;`):
```
Date;P;ETP;Qmm
1/01/2007;5.2;5.8;3.1
...
```

### Fuentes originales

- **Caudal:** Estación limnimétrica en el sitio de captación del río Uré. Niveles transformados a caudal mediante curva de calibración hidráulica y promediados a escala diaria.
- **Precipitación:** Estaciones pluviométricas Uré (código 25010060) y Hacienda Cuba (código 25025160) — IDEAM. Vacíos completados con métodos estadísticos estándar.
- **Evapotranspiración potencial:** Estimada con el método de Thornthwaite a partir de temperatura de la estación Hacienda Cuba.

---

## Partición de datos

| Periodo | Fechas | Uso |
|---|---|---|
| Calentamiento | 2007-01-01 – 2007-12-31 | Inicialización de almacenamientos |
| Calibración | 2008-01-01 – 2011-12-31 | Ajuste de parámetros |
| Validación | 2012-01-01 – 2019-12-31 | Evaluación independiente |

---

## Semillas fijas

| Componente | Semilla |
|---|---|
| Calibración Differential Evolution | 42 |
| Monte Carlo GLUE | 22 |
| PINN-LSTM (análisis multi-semilla) | 1, 5, 10, 20, 42, 100, 123, 2024, 2025, 77 |
| Análisis de Sobol (SALib) | Fija en el notebook |

---

## Referencia

> Aguirre R., E., Gutiérrez A., L. J., Martínez S., J. F., & Plata C., M. S. (2026). *Modelación hidrológica de la cuenca del río Uré mediante GR4J y Machine Learning*. Proyecto Final ICYA 4715, Universidad de los Andes.
