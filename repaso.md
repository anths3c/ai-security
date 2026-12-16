# Preguntas de repaso

Intenta responder antes de desplegar las soluciones.

## Fundamentos de IA

### ¿Qué diferencia existe entre AI y ML?
<details><summary>Respuesta</summary>ML es una rama de AI que aprende patrones a partir de datos. No toda AI necesita ML.</details>

### ¿En qué se diferencia una regla de Wazuh de un modelo de ML?
<details><summary>Respuesta</summary>Una regla aplica condiciones explícitas; un modelo realiza predicciones a partir de patrones aprendidos. El modelo no piensa necesariamente ni aprende en tiempo real.</details>

### ¿Por qué monitorizar un modelo aunque esté bien entrenado?
<details><summary>Respuesta</summary>Los datos y las amenazas pueden cambiar después del despliegue. La monitorización permite detectar pérdidas de rendimiento y errores de clasificación.</details>

### ¿Qué es el overfitting?
<details><summary>Respuesta</summary>El modelo se ajusta demasiado a las particularidades del entrenamiento y pierde capacidad de generalizar ante nuevos datos.</details>

### ¿Por qué las restricciones de un prompt no son suficientes?
<details><summary>Respuesta</summary>Las instrucciones pueden no cumplirse de forma fiable. Se necesitan controles externos, permisos mínimos y validación de las acciones.</details>

## Caso práctico

Un detector obtiene un 99 % de aciertos en entrenamiento y un 55 % con datos nuevos. ¿Qué investigarías?

<details><summary>Respuesta</summary>El sobreajuste es una hipótesis importante. También conviene comprobar diferencias entre los conjuntos de datos y la calidad de la evaluación.</details>

## Algoritmos de Machine Learning

### Tenemos 50.000 correos etiquetados como phishing o legítimos. ¿Qué aprendizaje utilizarías para clasificarlos?
<details><summary>Respuesta</summary>Supervised Learning: los ejemplos tienen etiquetas conocidas.</details>

### Tenemos registros de red sin clasificar y queremos descubrir anomalías.
<details><summary>Respuesta</summary>Unsupervised Learning: buscamos patrones sin etiquetas.</details>

### Tenemos 20.000 muestras de malware y solo 800 están clasificadas. Queremos aprovechar ambos conjuntos.
<details><summary>Respuesta</summary>Semi-supervised Learning: se combinan muestras etiquetadas y no etiquetadas.</details>

### Un agente recibe recompensas al bloquear ataques en una red simulada.
<details><summary>Respuesta</summary>Reinforcement Learning: aprende una estrategia a partir de acciones y recompensas.</details>

### Queremos predecir precios de viviendas con datos históricos y precios conocidos.
<details><summary>Respuesta</summary>Supervised Learning, concretamente regresión si se predice un precio numérico.</details>

## Redes neuronales y Deep Learning

### ¿Qué diferencia existe entre la capa de entrada, las ocultas y la de salida?
<details><summary>Respuesta</summary>La entrada recibe los datos representados numéricamente; las capas ocultas los transforman y la salida genera el resultado.</details>

### ¿Qué es un peso y cuándo se modifica normalmente?
<details><summary>Respuesta</summary>Es un parámetro que determina la influencia de una entrada en el cálculo de una neurona. Normalmente se ajusta durante el entrenamiento y se mantiene fijo durante la inferencia.</details>

### ¿Qué es Deep Learning y necesita siempre datos etiquetados?
<details><summary>Respuesta</summary>Es ML basado en redes neuronales profundas. La necesidad de etiquetas depende del método de aprendizaje.</details>

### ¿Qué diferencia existe entre forward propagation y backpropagation?
<details><summary>Respuesta</summary>La primera calcula resultados a través de las capas; la segunda calcula gradientes de la pérdida para facilitar el ajuste de parámetros durante el entrenamiento.</details>

### ¿Qué se consiguió realmente con NEURON-1?
<details><summary>Respuesta</summary>Simular manualmente las etapas de inferencia. No se entrenó una red neuronal, no se ajustaron pesos ni se descubrieron vulnerabilidades.</details>

### Caso práctico: un correo solicita credenciales y amenaza con suspender una cuenta en 24 horas. ¿Cómo representarías las tres etapas?
<details><summary>Respuesta</summary>Entrada: características observables del correo. Capas ocultas: representación simplificada de patrones de urgencia, suplantación e ingeniería social. Salida: probable phishing, pendiente de verificar con otras evidencias.</details>

## Large Language Models

### ¿Cómo genera texto un LLM autoregresivo?
<details><summary>Respuesta</summary>Predice sucesivamente el siguiente token utilizando el contexto disponible.</details>

### ¿Puede una palabra estar formada por varios tokens?
<details><summary>Respuesta</summary>Sí. La división depende del tokenizador; un token puede representar una palabra, parte de ella o un símbolo.</details>

### ¿Qué significa que un modelo tenga 4B parámetros?
<details><summary>Respuesta</summary>Que contiene aproximadamente 4.000 millones de parámetros numéricos aprendidos, no caracteres ni tokens.</details>

### ¿Cómo aprende un LLM durante el preentrenamiento autoregresivo?
<details><summary>Respuesta</summary>Predice tokens, calcula la pérdida respecto a los objetivos del propio texto y ajusta los parámetros mediante gradientes y optimización.</details>

### ¿Para qué sirve el mecanismo de atención de un Transformer?
<details><summary>Respuesta</summary>Combina información de diferentes posiciones de la secuencia según relaciones calculadas a partir del contexto.</details>

### ¿Qué diferencia existe entre un peso y una puntuación de atención?
<details><summary>Respuesta</summary>El peso es un parámetro aprendido que normalmente permanece fijo durante la inferencia; la puntuación de atención depende de la entrada y se calcula al procesarla.</details>

### ¿Qué es RLHF?
<details><summary>Respuesta</summary>Una técnica de entrenamiento posterior que utiliza preferencias humanas para construir una señal de recompensa y optimizar el comportamiento del modelo.</details>

### ¿RLHF garantiza la seguridad de una aplicación de IA?
<details><summary>Respuesta</summary>No. Es necesario evaluar el comportamiento y aplicar controles externos como permisos mínimos y validación de acciones.</details>

## Entrenamiento y arquitectura Transformer — ampliación

### ¿Qué diferencia hay entre parámetros, hiperparámetros y activaciones?
<details><summary>Respuesta</summary>Los parámetros se aprenden durante el entrenamiento. Los hiperparámetros configuran el modelo o el entrenamiento. Las activaciones se calculan para cada entrada; pueden ser intermedias.</details>

### Dos predicciones tienen el mismo MSE. ¿Por qué hace falta calcular los gradientes?
<details><summary>Respuesta</summary>La pérdida cuantifica el error, pero el gradiente proporciona la dirección y sensibilidad local del cambio de ese error respecto a cada parámetro. El optimizador usa esa información para actualizar los parámetros.</details>

### ¿Qué hace zero_grad y en qué se diferencia de backward y step?
<details><summary>Respuesta</summary>zero_grad limpia gradientes acumulados, backward calcula gradientes y step aplica la actualización. zero_grad no reinicia pesos ni sesgos.</details>

### ¿Qué riesgo tiene un learning rate demasiado alto y cómo compararlo con otro valor de forma justa?
<details><summary>Respuesta</summary>Puede causar inestabilidad o divergencia. Mantener iguales los datos, los parámetros iniciales y los pasos; fijar una semilla puede ayudar a reproducir la inicialización.</details>

### Tenemos 2.400 ejemplos, batch size 400 y 4 epochs. ¿Cuántas actualizaciones se realizan si hay un step por batch?
<details><summary>Respuesta</summary>6 batches por época y 24 actualizaciones en total.</details>

### La training loss disminuye y la validation loss aumenta. ¿Qué investigarías? ¿Actualizarías pesos con datos de validación?
<details><summary>Respuesta</summary>Investigar el sobreajuste y la calidad de las particiones. La evaluación de validación no debe actualizar los parámetros con sus ejemplos.</details>

### ¿En qué se diferencian Q, K y V dentro de la atención?
<details><summary>Respuesta</summary>Se comparan consultas y claves para determinar pesos de atención; estos pesos se usan para combinar los valores.</details>

### ¿Qué diferencia hay entre atención y FFN?
<details><summary>Respuesta</summary>La atención mezcla información entre posiciones permitidas; la FFN transforma independientemente la representación de cada posición.</details>

### ¿Por qué necesita una máscara causal un modelo que aprende a predecir tokens siguientes?
<details><summary>Respuesta</summary>Para evitar que las representaciones de una posición consulten tokens futuros que contienen la respuesta objetivo.</details>

### ¿Para qué sirven la normalización y las conexiones residuales?
<details><summary>Respuesta</summary>La normalización controla la escala de activaciones. Las conexiones residuales proporcionan un camino directo para la información y los gradientes.</details>

### Ordena: Softmax, bloques Transformer, tokenización, logits, embeddings, selección de token.
<details><summary>Respuesta</summary>Tokenización, embeddings, bloques Transformer, logits, Softmax, selección de token (orden simplificado de salida).</details>

### ¿Cómo cambia la entropía cruzada cuando aumenta la probabilidad del token objetivo?
<details><summary>Respuesta</summary>Disminuye, ya que la pérdida de un objetivo único es el negativo del logaritmo de su probabilidad.</details>

## Fundamentos de ingeniería de LLMs — conceptos adicionales (módulos 01 y 02)

### ¿Es una matriz un tensor?

<details>
<summary>Respuesta</summary>

Sí. Es un tensor bidimensional.
</details>

### ¿Qué diferencia hay entre un token ID y un embedding?

<details>
<summary>Respuesta</summary>

El ID identifica un token en el vocabulario; el embedding es su representación vectorial aprendida.
</details>

### ¿Qué diferencia hay entre Transformer y Transformers?

<details>
<summary>Respuesta</summary>

El primero es una arquitectura neuronal; el segundo, una librería de software.
</details>

### ¿Por qué no se debe usar el test para ajustar el modelo?

<details>
<summary>Respuesta</summary>

Porque dejaría de ser una evaluación independiente y podría sobreestimar su generalización.
</details>

### ¿Qué diferencia hay entre inferencia y entrenamiento?

<details>
<summary>Respuesta</summary>

En inferencia se obtienen predicciones sin actualizar pesos; en entrenamiento se ajustan parámetros para reducir una función de pérdida.
</details>

## Descarga, inferencia y generación (módulo 03)

### ¿Un Base Model está sin entrenar?

<details>
<summary>Respuesta</summary>

No. Ya ha recibido preentrenamiento. Un modelo Instruct ha recibido además entrenamiento orientado al seguimiento de instrucciones.
</details>

### ¿Safetensors garantiza que no hay una backdoor en los pesos?

<details>
<summary>Respuesta</summary>

No. Reduce riesgos asociados al formato de serialización, pero no demuestra la seguridad del comportamiento del modelo.
</details>

### ¿Por qué usar model.eval() e inference_mode() juntos?

<details>
<summary>Respuesta</summary>

eval configura el comportamiento de las capas; inference_mode desactiva el seguimiento de gradientes para ahorrar recursos. Son independientes.
</details>

### ¿Qué devuelve un Chat Template con tokenize=False?

<details>
<summary>Respuesta</summary>

Texto formateado. Todavía no son Token IDs ni embeddings.
</details>

### Un prompt tiene 60 tokens y max_new_tokens=30. ¿Cuál es la longitud máxima de la secuencia completa?

<details>
<summary>Respuesta</summary>

90 tokens si se alcanza el límite y el contexto lo permite. La respuesta nueva ocupa como máximo 30.
</details>

### ¿Puede mejorar una respuesta al añadir contexto sin que el modelo aprenda nuevos parámetros?

<details>
<summary>Respuesta</summary>

Sí. Cambian las entradas y las activaciones durante la inferencia, no necesariamente los parámetros.
</details>

## Tokenización, generación y memoria (módulo 04)

### ¿Por qué dos traducciones equivalentes pueden necesitar diferente número de tokens?

<details>
<summary>Respuesta</summary>

El vocabulario y las reglas de segmentación pueden representar fragmentos de un idioma de forma más compacta; una comparación no basta para generalizar.
</details>

### ¿Qué diferencia existe entre Greedy Decoding y Sampling?

<details>
<summary>Respuesta</summary>

Greedy selecciona el token mejor puntuado; Sampling extrae un candidato de una distribución. Ninguno garantiza exactitud.
</details>

### ¿Qué ocurre al reducir temperature con do_sample=True?

<details>
<summary>Respuesta</summary>

La distribución se concentra en los tokens más probables; el comportamiento se aproxima a Greedy, pero sigue siendo muestreo.
</details>

### ¿Qué diferencia hay entre Top-p y Top-k?

<details>
<summary>Respuesta</summary>

Top-p limita la masa acumulada de probabilidad; Top-k limita el número de candidatos.
</details>

### ¿Los parámetros de generación modifican los pesos?

<details>
<summary>Respuesta</summary>

No en inferencia ordinaria; controlan la selección de tokens o la longitud.
</details>

### ¿Una seed garantiza resultados idénticos en cualquier entorno?

<details>
<summary>Respuesta</summary>

No; facilita reproducibilidad bajo condiciones equivalentes.
</details>

### ¿Qué diferencia hay entre FP16 y BF16?

<details>
<summary>Respuesta</summary>

Ambos usan 16 bits; BF16 tiene rango de exponentes similar a FP32 y menor precisión significativa que FP16.
</details>

### ¿Cuánto ocupan idealmente los pesos de un modelo 7B cuantizado a 4 bits?

<details>
<summary>Respuesta</summary>

3,5 GB decimales; 7000000000 × 0,5 bytes, sin metadatos ni otros recursos.
</details>

### ¿Cuantizar significa eliminar parámetros?

<details>
<summary>Respuesta</summary>

No necesariamente; se cambia la representación numérica con posibles errores de aproximación.
</details>

### ¿Qué guarda la KV Cache y por qué consume memoria?

<details>
<summary>Respuesta</summary>

Representaciones Key y Value de tokens previos; se reutilizan para reducir cálculos y normalmente crecen con la secuencia.
</details>

### ¿Por qué la RAM real supera el tamaño ideal de los pesos?

<details>
<summary>Respuesta</summary>

Por activaciones, KV Cache, buffers, librerías y sobrecostes, entre otros.
</details>

### Si los pesos permanecen fijos y aumenta el contexto, ¿por qué puede aumentar la memoria?

<details>
<summary>Respuesta</summary>

Se procesan más tokens y normalmente crecen las activaciones y la KV Cache.
</details>
