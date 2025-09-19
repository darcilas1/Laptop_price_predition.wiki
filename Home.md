# 📓 Proyecto de Machine Learning: Predicción de Precios de Laptops

---

## 1. Análisis preliminar del problema

### a. Tipo de problema
Este es un problema de **regresión supervisada**, ya que la variable objetivo (`Price_euros`) es **numérica continua**.  
El objetivo del modelo es **predecir el precio en euros de un laptop** dadas sus características técnicas.

### b. Tipos de variables
En el dataset encontramos los siguientes tipos de variables:

- **Numéricas continuas**: `Ram`, `Weight`, `ScreenResolution`, `GHz`, `SSD`, `HDD`.  
- **Categóricas nominales**: `Company`, `TypeName`, `Cpu` (antes de limpieza), `Gpu` (antes de limpieza).  
- **Binarias**: `GTX` (si la tarjeta gráfica es Nvidia GeForce GTX o no).  
- **Variable objetivo**: `Price_euros`.

### c. Protocolo de adquisición de datos
Este dataset proviene de un repositorio público (**Kaggle**) y fue generado recopilando las especificaciones técnicas y precios de laptops en el mercado europeo.  
El protocolo consistió en **web scraping** de diferentes portales de ventas en línea, para luego consolidar la información en un solo dataset estructurado.

---

## 2. Análisis exploratorio de datos (EDA)

### Distribuciones de variables
Se generaron histogramas para variables numéricas como **RAM, Peso, Resolución de Pantalla, SSD y HDD**.  
- La **RAM** se concentra entre 4 GB y 8 GB, aunque hay valores extremos hasta 64 GB.  
- El **peso** se ubica mayormente entre 1 kg y 3 kg.  
- El **almacenamiento** muestra mucha dispersión, con picos en **256 GB SSD** y **1 TB HDD**.  

### Estadísticos descriptivos
Los estadísticos básicos (`mean`, `median`, `std`, `min`, `max`) confirmaron la existencia de **outliers** en precios y almacenamiento.  

### Relación con variables categóricas
- **Precio promedio por compañía**: Apple y Razer presentan los precios más altos, mientras que Acer y Lenovo están en gamas más bajas.  
- **Precio promedio por tipo de laptop**: Las **Gaming y Workstation** tienen precios significativamente superiores a las Notebooks tradicionales.  

### Correlaciones
El mapa de calor muestra que:
- `RAM`, `SSD`, `GHz` y `ScreenResolution` tienen correlaciones positivas con el precio.  
- `Weight` tiene una correlación baja y negativa, indicando que laptops más pesadas tienden a ser más baratas (excepto las Workstations).  

---

## 3. Procesamiento de datos

Se aplicaron las siguientes transformaciones:

- **Manejo de valores nulos**: se imputaron con la **mediana** en numéricas y la **moda** en categóricas.  
- **Codificación de variables categóricas**: se aplicó **One-Hot Encoding** con `scikit-learn`.  
- **Normalización**: se aplicó `StandardScaler` a variables numéricas.  
- **Ingeniería de características**:  
  - `ScreenResolution` → total de píxeles.  
  - `Cpu` → frecuencia en GHz.  
  - `Gpu` → indicador binario `GTX`.  
  - `Memory` → dividido en `SSD` y `HDD`.  
  - `OpSys` se eliminó por redundancia.  

### Pipeline de procesamiento
Se implementó un **pipeline en scikit-learn**:

```python
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])

```

### División de datos

El dataset se dividió en:

- **Train**: 70%  
- **Validation**: 15%  
- **Test**: 15%  

---

## 4. Entrenamiento de modelos

Se entrenaron y compararon los siguientes modelos:

- **k-Nearest Neighbors (kNN, k=5)**  
- **RandomForest Regressor (200 árboles)**  
- **Deep Neural Network (3 capas ocultas)**  

### Resultados comparativos

| Modelo        | Train RMSE | Val RMSE | Test RMSE | Train R² | Val R² | Test R² |
|---------------|-----------:|---------:|----------:|---------:|-------:|--------:|
| RandomForest  | 108.73     | 335.36   | **290.11** | 0.97     | 0.83   | **0.79** |
| DNN           | 152.19     | **252.92** | 306.48   | 0.95     | **0.90** | 0.76 |
| kNN           | 273.05     | 398.00   | 358.47   | 0.84     | 0.76   | 0.67 |

### Conclusiones del entrenamiento

- **Mejor modelo**: **RandomForest**, con RMSE en test de ~290 € y R² de 0.79.  
- **Overfitting/Underfitting**:  
  - RandomForest: balanceado, no muestra sobreajuste grave.  
  - DNN: muy buen ajuste en validación, pero pierde en test → posible **overfitting ligero**.  
  - kNN: peor desempeño en todos los conjuntos → **underfitting**.  
- **Modelo para producción**: **RandomForest**, por su mayor estabilidad y precisión.  

---

## 5. Prueba con muestra artificial

Se generó una muestra ficticia con valores promedio de las variables.  
El modelo predijo un **precio de ~959 €**, lo cual es consistente con un laptop de gama media en el dataset.  

Si se modificaran variables:
- Aumentar **RAM y SSD** → el precio estimado subiría.  
- Quitar **GPU GTX** o reducir **GHz** → el precio estimado bajaría.  

---

## 6. Estrategias de validación

### a. K-Fold Cross Validation
Divide el dataset en *k* pliegues, entrena el modelo *k* veces y promedia los resultados.  
- **Beneficio**: mejor estimación del desempeño.  
- **Aplicable**: sí, porque el dataset es de tamaño moderado.  

### b. Leave-One-Out Cross Validation (LOOCV)
Usa **n-1 registros para entrenar y 1 para probar**, repitiendo el proceso para cada dato.  
- **Beneficio**: evalúa al máximo la generalización.  
- **Desventaja**: computacionalmente costoso (no práctico aquí porque tenemos cientos de registros).  

### Comparación con train/val/test
- **K-Fold** brinda una estimación más robusta que una sola partición.  
- **LOOCV** es más preciso pero demasiado lento.  
- Para este proyecto, **K-Fold** sería la mejor alternativa.  

## 7. Diagrama de flujo

```mermaid
flowchart TD
    A[Dataset original] --> B[Limpieza y procesamiento]
    B --> C[Pipeline de preprocesamiento]
    C --> D[División Train / Val / Test]
    D --> E1[kNN]
    D --> E2[RandomForest]
    D --> E3[DNN]
    E1 --> F[Comparación de métricas]
    E2 --> F
    E3 --> F
    F --> G[Modelo seleccionado: RandomForest]
    G --> H[Predicción en muestra artificial]
