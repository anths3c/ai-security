# Redes neuronales y Deep Learning

## Redes neuronales artificiales (ANN)

Una red neuronal artificial es un modelo matemático compuesto por unidades de procesamiento conectadas. Está inspirada en las neuronas biológicas, pero no reproduce exactamente el cerebro humano.

## Arquitectura

| Capa | Función |
|---|---|
| Input Layer | Recibe las entradas, representadas numéricamente. |
| Hidden Layers | Transforman las entradas en representaciones intermedias. |
| Output Layer | Produce la predicción o resultado. |

## Pesos (weights)

Un peso es un parámetro numérico que determina cómo influye una entrada en el cálculo de una neurona. Normalmente se ajusta durante el entrenamiento y se utiliza sin cambios durante la inferencia.

### Ejemplo ilustrativo

Para una neurona simplificada que analiza conexiones SSH, supongamos entradas normalizadas entre 0 y 1:

| Entrada | Peso hipotético |
|---|---:|
| Intentos fallidos | 0,60 |
| IP desconocida | 0,25 |
| Cuenta privilegiada | 0,10 |
| Horario inusual | 0,05 |

Si todas las entradas valen 1, la suma ponderada es 1,00. Si únicamente la IP desconocida vale 1, la suma es 0,25.

Estos pesos son manuales y didácticos: no representan un detector entrenado ni probabilidades de ataque. En una red real pueden ser negativos, y su magnitud por sí sola no determina la importancia global de una característica.

### Ampliación matemática

Una neurona puede calcular:

`z = w1*x1 + w2*x2 + ... + wn*xn + b`

`a = f(z)`

Donde x son las entradas, w los pesos, b el sesgo (bias) y f la función de activación. Las funciones de activación no lineales permiten aprender relaciones complejas.

## Entrenamiento e inferencia

| Entrenamiento | Inferencia |
|---|---|
| Se ajustan los parámetros. | Se utilizan los parámetros aprendidos. |
| Se aprende de datos y señales de entrenamiento. | Se procesan nuevas entradas. |
| Se optimiza un objetivo de aprendizaje. | Se genera una predicción. |

Forward Propagation es el proceso de calcular las salidas de las capas sucesivas. También se realiza durante el entrenamiento. Como ampliación, Backpropagation permite calcular gradientes de la pérdida respecto a los parámetros para que un optimizador pueda ajustarlos.

## Fundamentos del entrenamiento

### Parámetros, hiperparámetros y activaciones

| Concepto | Qué representa | Ejemplo |
|---|---|---|
| Parameter | Valor interno ajustado durante el entrenamiento. | Weight, bias. |
| Hyperparameter | Configuración del modelo o del entrenamiento, normalmente elegida antes de entrenar. | Learning rate, batch size, número de épocas. |
| Activation | Valor calculado al procesar una entrada en una capa. | Representación intermedia o salida numérica. |

En una capa lineal con una entrada, la predicción se expresa como `ŷ = w*x + b`. El peso controla la pendiente y el sesgo permite desplazar la salida, incluso cuando la entrada es cero. En este contexto, bias no significa prejuicio algorítmico.

Ejemplo independiente: con peso 3 y sesgo 2, la entrada 2 produce 8 y la entrada 5 produce 17. Durante la inferencia ordinaria cambian las activaciones, no los parámetros. PyTorch puede inicializar pesos y sesgos automáticamente antes de entrenar; inicializar no equivale a aprender.

### Loss y gradient

La **loss** cuantifica el error según el objetivo escogido. Para una regresión, MSE (Mean Squared Error) calcula la media de los errores al cuadrado:

`MSE = media((predicción - objetivo)^2)`

Si el objetivo es 10, las predicciones 8 y 12 tienen el mismo error cuadrático (4). La pérdida por sí sola no indica cómo ajustar un parámetro.

El **gradient** reúne las derivadas de la pérdida respecto a los parámetros. Cada componente indica la dirección y sensibilidad local del cambio de la pérdida al variar un parámetro. Se calcula a partir de las entradas, los parámetros actuales y la función de pérdida. No es una predicción, ni una cantidad que el usuario elija.

### Optimizer, SGD y learning rate

El optimizador modifica los parámetros utilizando los gradientes. En SGD (Stochastic Gradient Descent) sin momentum ni otros términos adicionales:

`w_nuevo = w_actual - learning_rate * gradiente_w`

Un gradiente positivo implica disminuir ese peso y uno negativo, aumentarlo (con una tasa positiva). La magnitud del gradiente y el learning rate determinan el tamaño del ajuste.

Ejemplo ilustrativo: peso actual 1, gradiente -4 y learning rate 0.1 producen un nuevo peso de 1.4.

| Learning rate | Posible efecto |
|---|---|
| Muy bajo | Progreso lento; puede necesitar más actualizaciones. |
| Adecuado | Descenso estable de la pérdida. |
| Muy alto | Oscilaciones, divergencia y, eventualmente, valores Inf o NaN (Not a Number). |

En PyTorch, el ciclo habitual de entrenamiento incluye:

| Operación | Función |
|---|---|
| `optimizer.zero_grad()` | Limpia gradientes acumulados, no parámetros. |
| Forward pass | Calcula las predicciones. |
| Loss function | Calcula la pérdida. |
| `loss.backward()` | Calcula los gradientes por diferenciación automática. |
| `optimizer.step()` | Actualiza los parámetros. |

El gradiente puede ser pequeño incluso lejos de una solución adecuada, y una pérdida baja en entrenamiento no garantiza generalización.

### Reproducibilidad (seed)

Una semilla fija permite reproducir la secuencia pseudoaleatoria utilizada, por ejemplo, al inicializar un modelo. Al comparar dos learning rates conviene partir de la misma inicialización y mantener constantes los datos y el número de pasos. Una llamada como `torch.manual_seed(123)` antes de crear cada modelo permite reproducir esa inicialización bajo condiciones equivalentes; una semilla no garantiza reproducibilidad absoluta entre versiones, dispositivos u operaciones no deterministas.

### Epoch, batch, batch size y step

- **Epoch:** una pasada completa por el conjunto de entrenamiento.
- **Batch:** grupo de ejemplos procesados conjuntamente.
- **Batch size:** número de ejemplos por lote.
- **Step:** una actualización del optimizador.

Ejemplo: con 1.200 ejemplos, batch size 300 y 3 épocas hay 4 lotes por época y 12 actualizaciones en total, suponiendo una actualización por lote. Con acumulación de gradientes, no necesariamente se realiza un step por cada batch.

### Training loss y validation loss

La pérdida de entrenamiento se calcula sobre los ejemplos utilizados para ajustar el modelo. La pérdida de validación se calcula sobre un conjunto separado, sin actualizar parámetros mediante esos datos. Permite comparar configuraciones y observar la generalización durante el desarrollo.

| Patrón orientativo | Training loss | Validation loss |
|---|---|---|
| Buen ajuste | Baja | Baja |
| Overfitting | Baja | Alta o creciente |
| Underfitting | Alta | Alta |

Una curva de pérdida muestra la evolución del objetivo durante el aprendizaje. Si el error de entrenamiento disminuye y el de validación aumenta, conviene investigar el sobreajuste. Los valores solo se comparan directamente cuando las funciones de pérdida y las condiciones son comparables.

Consulta también [generalización y sobreajuste](fundamentos-ia.md#generalización-y-sobreajuste) y [particiones de datasets](tensores-transformers-datasets.md#particiones).

## Deep Learning (DL)

Es una rama del Machine Learning basada en redes neuronales con múltiples capas de procesamiento. Puede aprender representaciones complejas de texto, imágenes y audio.

AI > Machine Learning > Deep Learning > LLM modernos (relación simplificada de subconjuntos).

| ML tradicional | Deep Learning |
|---|---|
| Frecuentemente requiere características diseñadas manualmente. | Puede aprender representaciones automáticamente. |
| Puede funcionar con menos datos y recursos. | Suele requerir más recursos y datos, según el problema. |
| Interpretabilidad variable. | Interpretación interna frecuentemente difícil. |

**Matices técnicos:** Deep Learning puede utilizar datos etiquetados o no etiquetados, dependiendo del método de aprendizaje. No existe un umbral universal de capas que defina todas las redes profundas.

## Ejercicio didáctico: NEURON-1

Objetivo: simular manualmente la inferencia de una red neuronal clasificando un correo ficticio.

| Etapa | Ejemplo |
|---|---|
| Entrada | Dominio desconocido, plazo de 24 horas, amenaza de suspensión, solicitud de contraseña y enlace externo. |
| Capas ocultas | Patrones compatibles con ingeniería social, presión psicológica y posible suplantación bancaria. |
| Salida | Probable phishing. |

En el ejercicio, el estudiante escribe las características, interpreta los patrones y propone la clasificación. En una red real, el procesamiento interno se realiza mediante operaciones matemáticas y no requiere que el usuario describa manualmente cada capa.

**Alcance:** es una simulación conceptual mediante conversación, no un entrenamiento real ni una auditoría de seguridad. No se modificaron pesos ni se desarrolló un clasificador. Una clasificación sospechosa tampoco constituye por sí sola evidencia concluyente de un ataque.

## Ampliación: relación con AI Security

| Riesgo | Descripción |
|---|---|
| Data Poisoning | Manipulación de datos de entrenamiento. |
| Adversarial Examples | Entradas modificadas para inducir errores en la predicción. |
| Model Backdoor | Comportamiento oculto activado bajo determinadas condiciones. |
| Model Stealing | Obtención o reproducción no autorizada de un modelo. |
| Model Tampering | Alteración no autorizada del modelo o sus parámetros. |

## Referencia

- [PyTorch — Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html), referencia de consulta para la ampliación sobre entrenamiento.


[TryHackMe — The Building Blocks of AI](https://tryhackme.com/room/aimlsecuritythreats). Apuntes personales, ejemplo didáctico realizado mediante NEURON-1 y ampliaciones técnicas identificadas en el texto.
