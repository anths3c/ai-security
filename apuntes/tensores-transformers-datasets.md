# Tensores, Transformers y Datasets

Apuntes de consulta rápida sobre los fundamentos y herramientas de ingeniería de LLMs. Son explicaciones generales y ejemplos propios.

## 1. Tensor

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

## 2. Dataset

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

## 3. Transformer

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

## 4. Herramientas del entorno

| Herramienta | Función |
|---|---|
| Google Colab | Ejecutar notebooks de Python en un entorno remoto. |
| PyTorch (torch) | Operaciones tensoriales, diferenciación automática y entrenamiento de redes neuronales. |
| Hugging Face Hub | Plataforma para compartir modelos, datasets y aplicaciones. |
| Transformers | Cargar modelos y tokenizadores, ejecutar inferencia y entrenar modelos. |
| Datasets | Cargar y preparar conjuntos de datos. |
| Accelerate | Facilitar el uso de CPU, GPU y entornos distribuidos. |
| PEFT | Ajustar modelos eficientemente mediante técnicas como LoRA, entrenando una pequeña parte de los parámetros. |

## 5. Cómo encajan los conceptos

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

## 6. Relación con AI Security

- **Data poisoning:** datos de entrenamiento manipulados que pueden alterar el comportamiento aprendido.
- **Data leakage:** exposición de datos reservados o contaminación entre particiones de entrenamiento y evaluación, según el contexto.
- **Prompt injection:** entradas no confiables que intentan alterar las instrucciones o el comportamiento de una aplicación LLM; no requiere modificar los pesos del modelo.
- **Supply chain security:** revisar procedencia, licencias, dependencias y formatos de los modelos descargados.

## 7. Preguntas de repaso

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

## Recursos de consulta

- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/)
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## Apuntes relacionados

- [Redes neuronales y Deep Learning](deep-learning.md)
- [Large Language Models](llm.md)
- [Machine Learning](machine-learning.md)
- [Glosario](../glosario.md)
