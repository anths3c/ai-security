# Fundamentos de ingeniería de LLMs

Apuntes acumulativos de teoría sobre el entorno, los datos, el entrenamiento y la arquitectura de los modelos de lenguaje. Reúnen los fundamentos estudiados en los tres primeros módulos de formación, con explicaciones generales y ejemplos propios. Las prácticas y evidencias se mantienen separadas.

## Índice

1. [Herramientas del entorno](#1-herramientas-del-entorno)
2. [Tensor](#2-tensor)
3. [Dataset](#3-dataset)
4. [Fundamentos del entrenamiento](#4-fundamentos-del-entrenamiento)
5. [Transformer](#5-transformer)
6. [Cómo encajan los conceptos](#6-cómo-encajan-los-conceptos)
7. [Relación con AI Security](#7-relación-con-ai-security)
8. [Preguntas de repaso](#8-preguntas-de-repaso)
9. [Descarga, inferencia y evaluación de LLMs](#9-descarga-inferencia-y-evaluación-de-llms)

## 1. Herramientas del entorno

| Herramienta | Función |
|---|---|
| Google Colab | Ejecutar notebooks de Python en un entorno remoto. |
| PyTorch (torch) | Operaciones tensoriales, diferenciación automática y entrenamiento de redes neuronales. |
| Hugging Face Hub | Plataforma para compartir modelos, datasets y aplicaciones. |
| Transformers | Cargar modelos y tokenizadores, ejecutar inferencia y entrenar modelos. |
| Datasets | Cargar y preparar conjuntos de datos. |
| Accelerate | Facilitar el uso de CPU, GPU y entornos distribuidos. |
| PEFT | Ajustar modelos eficientemente mediante técnicas como LoRA, entrenando una pequeña parte de los parámetros. |

## 2. Tensor

Un tensor es una estructura multidimensional que organiza valores numéricos. En Deep Learning se utiliza para representar entradas, pesos, activaciones, gradientes y resultados.

| Dimensiones (ndim) | Nombre | Ejemplo | Forma (shape) |
|---|---|---|---|
| 0 | Escalar | 5 | () |
| 1 | Vector | [2, 5, 8, 1] | (4,) |
| 2 | Matriz | [[1, 2], [3, 4]] | (2, 2) |
| 3 | Tensor tridimensional | Lote de matrices | (2, 2, 2) |

Los escalares, vectores y matrices también son tensores. No están limitados a tres dimensiones.

### Ejemplo con PyTorch

```python
import torch

x = torch.tensor([[1., 2.], [3., 4.]])
print(x.shape)  # torch.Size([2, 2])
print(x.ndim)   # 2
print(x * 2)    # Multiplica cada elemento por 2
```

- **Shape:** tamaño de cada dimensión.
- **Dtype:** tipo de dato de los elementos, por ejemplo float32 o int64.
- **Device:** dispositivo donde reside el tensor, por ejemplo CPU o GPU.

Un token puede representarse primero mediante un identificador entero. La capa de embeddings lo transforma en un vector de números reales. Un lote de secuencias de embeddings puede tener forma `(batch_size, sequence_length, hidden_size)`. Por ejemplo, (2, 4, 8) representa dos secuencias de cuatro posiciones con ocho valores por posición.

## 3. Dataset

Un dataset es un conjunto organizado de datos utilizado para entrenar, validar o evaluar un modelo. Puede contener texto, imágenes, audio, registros o datos tabulares.

### Ejemplo de ciberseguridad defensiva

| Pregunta | Respuesta esperada |
|---|---|
| ¿Qué es MFA? | Autenticación mediante factores de distintos tipos. |
| ¿Qué es un SIEM? | Un sistema de gestión y análisis de información y eventos de seguridad. |
| ¿Qué es el mínimo privilegio? | Conceder únicamente los permisos necesarios para una tarea. |

Este formato podría utilizarse para el fine-tuning supervisado de un LLM.

### Particiones

| Conjunto | Finalidad |
|---|---|
| Training | Actualizar los parámetros entrenables del modelo. |
| Validation | Medir el rendimiento durante el desarrollo y elegir configuraciones. |
| Test | Evaluar el resultado final con ejemplos independientes. |

Una división 70/15/15 es solo un ejemplo orientativo, no una regla.

La calidad de los datos importa: conviene revisar exactitud, procedencia, licencias, duplicados y datos personales. Si ejemplos de prueba aparecen en entrenamiento, puede producirse *data leakage* y una evaluación engañosa. También hay que evitar duplicados semánticos entre particiones.

### Datasets de Hugging Face

**Dataset** es el concepto general; **Datasets** es una librería para cargar, transformar y organizar conjuntos de datos.

```python
from datasets import Dataset

rows = [
    {"question": "¿Qué es MFA?",
     "answer": "Autenticación mediante factores de distintos tipos."},
    {"question": "¿Qué es el mínimo privilegio?",
     "answer": "Conceder únicamente los permisos necesarios."},
]

dataset = Dataset.from_list(rows)
print(dataset[0])
```

Ejemplo ilustrativo de formato; dos registros no bastan para un entrenamiento o una evaluación válidos.

## 4. Fundamentos del entrenamiento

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

Consulta también [generalización y sobreajuste](fundamentos-ia.md#generalización-y-sobreajuste) y [particiones de datasets](#particiones).

## 5. Transformer

Un Transformer es una arquitectura de red neuronal que utiliza mecanismos de atención para procesar secuencias y obtener representaciones contextualizadas. Muchos LLMs utilizan variantes de esta arquitectura.

### Attention (atención)

Permite que el modelo combine información de distintas posiciones de una secuencia, asignando diferentes pesos de atención según el contexto.

Ejemplo: «El atacante utilizó una contraseña robada para acceder al servidor». Las representaciones de los tokens pueden incorporar información de otros tokens relevantes. Esto no implica que el modelo comprenda el texto como una persona.

En un LLM causal, cada posición puede atender a las posiciones anteriores y a sí misma, pero no a posiciones futuras. Esta restricción se denomina **causal mask**.

### Componentes básicos

- **Tokenizer:** convierte texto en identificadores de tokens y permite decodificarlos.
- **Embeddings:** transforman identificadores de tokens en vectores aprendidos.
- **Attention:** combina información contextual entre posiciones permitidas.
- **Feed-forward layers:** transforman las representaciones.
- **Logits:** puntuaciones sobre el vocabulario; se pueden convertir en probabilidades mediante softmax.

Durante la generación autoregresiva, el modelo predice el siguiente token, lo añade a la secuencia y repite el proceso.

### Query, Key y Value (Q, K, V)

La atención utiliza proyecciones de las representaciones mediante matrices aprendidas. Una forma intuitiva de distinguirlas:

| Elemento | Función |
|---|---|
| Query (Q) | Representación que se compara con las claves. |
| Key (K) | Representación que permite calcular la relevancia de una posición para una consulta. |
| Value (V) | Información que se combina utilizando los pesos de atención. |

Se calculan puntuaciones comparando Q y K; se transforman en pesos de atención y se obtiene una combinación ponderada de V. Estas representaciones cambian con la entrada aunque las matrices aprendidas permanezcan fijas durante la inferencia.

### Feed-forward, normalización y conexiones residuales

La FFN aplica transformaciones aprendidas y normalmente no lineales de manera independiente a cada posición. A diferencia de la atención, no mezcla directamente posiciones distintas.

La normalización (por ejemplo, LayerNorm) controla la escala de las activaciones internas y ayuda a estabilizar el entrenamiento. No consiste en normalizar directamente todos los pesos del modelo. Algunas normalizaciones poseen sus propios parámetros aprendidos.

Una conexión residual proporciona un camino directo para la información. En forma simplificada, `salida = x + F(x)`, donde F transforma la entrada x. Facilita el flujo de información y gradientes en redes profundas. La ubicación exacta de la normalización y las conexiones varía según la arquitectura.

### Logits, Softmax y Cross-Entropy

Los logits son puntuaciones sin normalizar para las alternativas de salida. Softmax convierte esas puntuaciones en probabilidades no negativas cuya suma es 1.

Orden simplificado de generación causal:

`Token IDs → Embeddings → Bloques Transformer → Logits → Softmax → Selección del siguiente token`

Softmax también puede aparecer dentro del mecanismo de atención con una finalidad distinta. La selección de un token puede ser determinista o mediante muestreo.

La entropía cruzada (Cross-Entropy) es una función de pérdida habitual en la predicción del siguiente token. Con un objetivo de clase única y probabilidad p asignada al token objetivo, su contribución es `-ln(p)`. Cuanto mayor sea p, menor será la pérdida. A diferencia de MSE, se utiliza habitualmente con distribuciones de clases; ambas permiten calcular gradientes y optimizar parámetros.

### Transformer vs. Transformers

| Término | Significado |
|---|---|
| Transformer | Arquitectura de red neuronal. |
| Transformers | Librería de Hugging Face para cargar y utilizar modelos y tokenizadores, realizar inferencia y facilitar el entrenamiento. |

No es necesario implementar toda la arquitectura desde cero para utilizar un modelo preentrenado.

## 6. Cómo encajan los conceptos

```text
Dataset de texto
       |
       v
Tokenizer -> identificadores de tokens
       |
       v
Tensores de entrada
       |
       v
Embeddings -> representaciones vectoriales
       |
       v
Transformer -> logits
       |
       v
Softmax -> probabilidades
       |
       v
Selección del siguiente token
```

En entrenamiento, la predicción se compara con el objetivo mediante una función de pérdida y se calculan gradientes para actualizar los parámetros entrenables. En inferencia, se generan predicciones sin actualizar esos parámetros.

## 7. Relación con AI Security

- **Data poisoning:** datos de entrenamiento manipulados que pueden alterar el comportamiento aprendido.
- **Data leakage:** exposición de datos reservados o contaminación entre particiones de entrenamiento y evaluación, según el contexto.
- **Prompt injection:** entradas no confiables que intentan alterar las instrucciones o el comportamiento de una aplicación LLM; no requiere modificar los pesos del modelo.
- **Supply chain security:** revisar procedencia, licencias, dependencias y formatos de los modelos descargados.

## 8. Preguntas de repaso

<details>
<summary>¿Es una matriz un tensor?</summary>

Sí. Es un tensor bidimensional.
</details>

<details>
<summary>¿Qué diferencia hay entre un token ID y un embedding?</summary>

El ID identifica un token en el vocabulario; el embedding es su representación vectorial aprendida.
</details>

<details>
<summary>¿Qué diferencia hay entre Transformer y Transformers?</summary>

El primero es una arquitectura neuronal; el segundo, una librería de software.
</details>

<details>
<summary>¿Por qué no se debe usar el test para ajustar el modelo?</summary>

Porque dejaría de ser una evaluación independiente y podría sobreestimar su generalización.
</details>

<details>
<summary>¿Qué diferencia hay entre inferencia y entrenamiento?</summary>

En inferencia se obtienen predicciones sin actualizar pesos; en entrenamiento se ajustan parámetros para reducir una función de pérdida.
</details>

<details>
<summary>¿Un Base Model está sin entrenar?</summary>

No. Ya ha recibido preentrenamiento. Un modelo Instruct ha recibido además entrenamiento orientado al seguimiento de instrucciones.
</details>

<details>
<summary>¿Safetensors garantiza que no hay una backdoor en los pesos?</summary>

No. Reduce riesgos asociados al formato de serialización, pero no demuestra la seguridad del comportamiento del modelo.
</details>

<details>
<summary>¿Por qué usar model.eval() e inference_mode() juntos?</summary>

eval configura el comportamiento de las capas; inference_mode desactiva el seguimiento de gradientes para ahorrar recursos. Son independientes.
</details>

<details>
<summary>¿Qué devuelve un Chat Template con tokenize=False?</summary>

Texto formateado. Todavía no son Token IDs ni embeddings.
</details>

<details>
<summary>Un prompt tiene 60 tokens y max_new_tokens=30. ¿Cuál es la longitud máxima de la secuencia completa?</summary>

90 tokens si se alcanza el límite y el contexto lo permite. La respuesta nueva ocupa como máximo 30.
</details>

<details>
<summary>¿Puede mejorar una respuesta al añadir contexto sin que el modelo aprenda nuevos parámetros?</summary>

Sí. Cambian las entradas y las activaciones durante la inferencia, no necesariamente los parámetros.
</details>

## 9. Descarga, inferencia y evaluación de LLMs

### Model Card y procedencia

Una Model Card documenta características del modelo: autor o equipo, arquitectura, tamaño, licencia, idiomas, entrenamiento, tareas previstas, evaluaciones y limitaciones. Antes de usar un modelo conviene comprobar su procedencia y revisar su documentación y archivos. La ficha facilita la evaluación de riesgos, pero no certifica que las afirmaciones del autor sean ciertas ni que el modelo sea seguro.

Una licencia regula condiciones de uso y distribución; no es una garantía de fiabilidad. La precisión de los pesos almacenados (por ejemplo, BF16) tampoco implica que las operaciones se ejecuten necesariamente con esa precisión tras cargar el modelo.

### Base Model, Instruct Model, SFT y DPO

| Concepto | Finalidad |
|---|---|
| Base Model | Modelo que ya ha recibido preentrenamiento; aprende patrones del lenguaje. |
| Instruct Model | Modelo adaptado mediante entrenamiento adicional para seguir instrucciones. |
| SFT (Supervised Fine-Tuning) | Ajuste supervisado mediante ejemplos de entradas y respuestas objetivo. |
| DPO (Direct Preference Optimization) | Ajuste que utiliza pares de respuestas preferidas y rechazadas para orientar las preferencias del modelo. |

Un modelo base no equivale a un modelo sin entrenar. SFT y DPO son técnicas posibles de entrenamiento posterior, no requisitos universales de todo modelo Instruct. Cargar cualquiera de ellos para generar respuestas no es fine-tuning.

### Clases de carga de Transformers

- `AutoTokenizer`: selecciona y carga el tokenizador compatible según la configuración del repositorio.
- `AutoModelForCausalLM`: selecciona la clase compatible de modelo de lenguaje causal. No es el modelo concreto.
- `from_pretrained()`: carga los archivos y parámetros preentrenados de un identificador de modelo o ruta. Puede descargar los archivos si no están disponibles en caché.

### Supply Chain Security: formatos de pesos y código remoto

Serializar significa convertir datos u objetos en una representación almacenable. Deserializar significa reconstruirlos al cargar esa representación.

Python Pickle puede representar operaciones que se ejecutan al reconstruir objetos. Por tanto, deserializar archivos Pickle no confiables puede permitir ejecución de código. Safetensors es un formato de almacenamiento de tensores diseñado sin ese mecanismo de ejecución de Pickle.

| Control | Riesgo que reduce | Limitación |
|---|---|---|
| `use_safetensors=True` | Cargar pesos mediante formatos de serialización basados en Pickle. | No detecta comportamientos maliciosos aprendidos en los pesos. |
| `trust_remote_code=False` | Ejecutar código Python personalizado del repositorio a través del mecanismo de carga de Transformers. | No sustituye la revisión de dependencias, procedencia ni archivos. |

Un archivo Safetensors puede contener pesos alterados o una backdoor. El formato seguro y la desactivación de código remoto son controles complementarios, no una garantía de seguridad integral. No conviene desactivar estos controles únicamente para resolver un error de carga.

### Modo evaluación e inferencia

| Función | Comportamiento |
|---|---|
| `model.train()` | Configura las capas para entrenamiento. |
| `model.eval()` | Configura las capas para evaluación; por ejemplo, desactiva Dropout. |
| `torch.inference_mode()` | Desactiva el registro de operaciones para autograd y otras operaciones de seguimiento, reduciendo sobrecarga. |

Dropout desactiva aleatoriamente elementos de las activaciones durante el entrenamiento para regularizar el modelo. En evaluación no aplica ese enmascaramiento aleatorio. `model.eval()` por sí solo no desactiva autograd. `torch.inference_mode()` por sí solo no cambia el modelo a modo evaluación.

Los gradientes indican cómo cambia la pérdida con los parámetros; el optimizador usa esa información para ajustarlos. En inferencia ordinaria no hace falta calcular gradientes porque no se pretende entrenar. Ambos controles se complementan y no actualizan por sí mismos los pesos.

### Chat Template y tokenización

Un Chat Template convierte mensajes estructurados en el formato conversacional que espera un modelo. Los roles habituales son system (instrucciones), user (entrada) y assistant (respuesta). El formato y los roles admitidos dependen del modelo.

- `tokenize=False`: devuelve texto formateado, no IDs ni embeddings.
- `add_generation_prompt=True`: añade, si la plantilla lo admite, el comienzo de la respuesta del asistente.
- `return_tensors="pt"`: devuelve la tokenización como tensores de PyTorch.
- `add_special_tokens=False`: evita añadir tokens especiales por segunda vez cuando la plantilla ya los incorpora.

`input_ids` contiene identificadores de tokens. `attention_mask` suele indicar qué posiciones corresponden a tokens válidos y cuáles a relleno. No es la misma máscara que la causal. Los embeddings se calculan dentro del modelo, no en la plantilla.

Flujo simplificado: mensajes → Chat Template → Tokenizer → Token IDs → Embeddings → Transformer → Logits → selección del token. Softmax convierte logits en probabilidades cuando se necesitan; en Greedy Decoding puede elegirse directamente el máximo de los logits procesados, sin calcular explícitamente Softmax.

Los logits pueden ser negativos, cero o superiores a uno. Las probabilidades de una distribución no son negativas ni superiores a uno y suman uno.

### Generación y decodificación

`model.generate()` genera tokens de manera autoregresiva. `**inputs` desempaqueta los argumentos obtenidos del tokenizador.

- `max_new_tokens`: máximo de tokens adicionales, sin contar el prompt. La generación puede terminar antes por EOS (End of Sequence) u otros criterios de parada.
- `do_sample=False`: desactiva el muestreo aleatorio. Con un solo haz y sin otras estrategias, selecciona el token con mayor puntuación procesada (Greedy Decoding).
- `do_sample=True`: permite muestrear tokens según la distribución de generación.

El vocabulario, la longitud de entrada y el límite de tokens nuevos son conceptos distintos. Por ejemplo, 60 tokens de entrada y un límite de 30 tokens nuevos producen como máximo 90 tokens en la secuencia completa, si el contexto admitido es suficiente. Un token no equivale necesariamente a una palabra.

En modelos decoder-only, la salida de generación habitual incluye los IDs de la entrada y los nuevos IDs. Se puede separar la parte nueva mediante slicing a partir de la longitud de entrada. Decodificar significa convertir IDs a texto; `skip_special_tokens=True` omite los tokens especiales al mostrar la respuesta.

### Prompt Engineering, fiabilidad y latencia

Prompt Engineering adapta las instrucciones y el contexto sin cambiar los parámetros. Attention es un mecanismo interno de la arquitectura; no es una técnica de especialización. Fine-Tuning adapta parámetros entrenables; RAG (Retrieval-Augmented Generation) proporciona información recuperada de fuentes externas sin exigir modificar los pesos.

Una respuesta convincente puede ser incorrecta, incompleta o inventada. Para evaluar fiabilidad, conviene contrastar hechos con fuentes fiables, separar errores conceptuales de respuestas incompletas y documentar el alcance de las pruebas. Un conjunto pequeño de preguntas no demuestra generalización ni seguridad para decisiones autónomas en un SOC. El ajuste especializado puede ayudar, pero debe evaluarse: no garantiza exactitud factual.

Latencia es el tiempo transcurrido para obtener una respuesta según los límites de medición definidos. `time.perf_counter()` proporciona un reloj monotónico de alta resolución para medir duraciones. Conviene delimitar qué se mide, registrar dispositivo y configuración, y evitar que pausas entre celdas contaminen la medida. Para comparar rendimiento también importan longitud de entrada y salida, descarga, calentamiento y repetición de pruebas.

## Recursos de consulta

- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [PyTorch — Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/)
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Hugging Face — Chat templates](https://huggingface.co/docs/transformers/chat_templating)
- [Hugging Face — Safetensors](https://huggingface.co/docs/safetensors/index)
- [Python — Pickle](https://docs.python.org/3/library/pickle.html)
- [PyTorch — inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)

## Apuntes relacionados

- [Redes neuronales y Deep Learning](deep-learning.md)
- [Large Language Models](llm.md)
- [Machine Learning](machine-learning.md)
- [Glosario](../glosario.md)
- [Preguntas de repaso](../repaso.md)
