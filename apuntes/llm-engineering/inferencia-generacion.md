# Inferencia y generación de LLMs

Apuntes de los módulos 03 y 04 sobre carga segura, inferencia, tokenización, estrategias de generación, precisión numérica y memoria.

## Índice

1. [Model Card y procedencia](#model-card-y-procedencia)
2. [Base Model, Instruct Model, SFT y DPO](#base-model-instruct-model-sft-y-dpo)
3. [Clases de carga de Transformers](#clases-de-carga-de-transformers)
4. [Supply Chain Security: formatos de pesos y código remoto](#supply-chain-security-formatos-de-pesos-y-código-remoto)
5. [Modo evaluación e inferencia](#modo-evaluación-e-inferencia)
6. [Chat Template y tokenización](#chat-template-y-tokenización)
7. [Generación y decodificación](#generación-y-decodificación)
8. [Prompt Engineering, fiabilidad y latencia](#prompt-engineering-fiabilidad-y-latencia)
9. [Tokenización entre idiomas y ventana de contexto](#tokenización-entre-idiomas-y-ventana-de-contexto)
10. [Estrategias de generación y parámetros](#estrategias-de-generación-y-parámetros)
11. [Precisión numérica y cuantización](#precisión-numérica-y-cuantización)
12. [Memoria durante la inferencia y KV Cache](#memoria-durante-la-inferencia-y-kv-cache)

## Model Card y procedencia

Una Model Card documenta características del modelo: autor o equipo, arquitectura, tamaño, licencia, idiomas, entrenamiento, tareas previstas, evaluaciones y limitaciones. Antes de usar un modelo conviene comprobar su procedencia y revisar su documentación y archivos. La ficha facilita la evaluación de riesgos, pero no certifica que las afirmaciones del autor sean ciertas ni que el modelo sea seguro.

Una licencia regula condiciones de uso y distribución; no es una garantía de fiabilidad. La precisión de los pesos almacenados (por ejemplo, BF16) tampoco implica que las operaciones se ejecuten necesariamente con esa precisión tras cargar el modelo.

## Base Model, Instruct Model, SFT y DPO

| Concepto | Finalidad |
|---|---|
| Base Model | Modelo que ya ha recibido preentrenamiento; aprende patrones del lenguaje. |
| Instruct Model | Modelo adaptado mediante entrenamiento adicional para seguir instrucciones. |
| SFT (Supervised Fine-Tuning) | Ajuste supervisado mediante ejemplos de entradas y respuestas objetivo. |
| DPO (Direct Preference Optimization) | Ajuste que utiliza pares de respuestas preferidas y rechazadas para orientar las preferencias del modelo. |

Un modelo base no equivale a un modelo sin entrenar. SFT y DPO son técnicas posibles de entrenamiento posterior, no requisitos universales de todo modelo Instruct. Cargar cualquiera de ellos para generar respuestas no es fine-tuning.

## Clases de carga de Transformers

- `AutoTokenizer`: selecciona y carga el tokenizador compatible según la configuración del repositorio.
- `AutoModelForCausalLM`: selecciona la clase compatible de modelo de lenguaje causal. No es el modelo concreto.
- `from_pretrained()`: carga los archivos y parámetros preentrenados de un identificador de modelo o ruta. Puede descargar los archivos si no están disponibles en caché.

## Supply Chain Security: formatos de pesos y código remoto

Serializar significa convertir datos u objetos en una representación almacenable. Deserializar significa reconstruirlos al cargar esa representación.

Python Pickle puede representar operaciones que se ejecutan al reconstruir objetos. Por tanto, deserializar archivos Pickle no confiables puede permitir ejecución de código. Safetensors es un formato de almacenamiento de tensores diseñado sin ese mecanismo de ejecución de Pickle.

| Control | Riesgo que reduce | Limitación |
|---|---|---|
| `use_safetensors=True` | Cargar pesos mediante formatos de serialización basados en Pickle. | No detecta comportamientos maliciosos aprendidos en los pesos. |
| `trust_remote_code=False` | Ejecutar código Python personalizado del repositorio a través del mecanismo de carga de Transformers. | No sustituye la revisión de dependencias, procedencia ni archivos. |

Un archivo Safetensors puede contener pesos alterados o una backdoor. El formato seguro y la desactivación de código remoto son controles complementarios, no una garantía de seguridad integral. No conviene desactivar estos controles únicamente para resolver un error de carga.

## Modo evaluación e inferencia

| Función | Comportamiento |
|---|---|
| `model.train()` | Configura las capas para entrenamiento. |
| `model.eval()` | Configura las capas para evaluación; por ejemplo, desactiva Dropout. |
| `torch.inference_mode()` | Desactiva el registro de operaciones para autograd y otras operaciones de seguimiento, reduciendo sobrecarga. |

Dropout desactiva aleatoriamente elementos de las activaciones durante el entrenamiento para regularizar el modelo. En evaluación no aplica ese enmascaramiento aleatorio. `model.eval()` por sí solo no desactiva autograd. `torch.inference_mode()` por sí solo no cambia el modelo a modo evaluación.

Los gradientes indican cómo cambia la pérdida con los parámetros; el optimizador usa esa información para ajustarlos. En inferencia ordinaria no hace falta calcular gradientes porque no se pretende entrenar. Ambos controles se complementan y no actualizan por sí mismos los pesos.

## Chat Template y tokenización

Un Chat Template convierte mensajes estructurados en el formato conversacional que espera un modelo. Los roles habituales son system (instrucciones), user (entrada) y assistant (respuesta). El formato y los roles admitidos dependen del modelo.

- `tokenize=False`: devuelve texto formateado, no IDs ni embeddings.
- `add_generation_prompt=True`: añade, si la plantilla lo admite, el comienzo de la respuesta del asistente.
- `return_tensors="pt"`: devuelve la tokenización como tensores de PyTorch.
- `add_special_tokens=False`: evita añadir tokens especiales por segunda vez cuando la plantilla ya los incorpora.

`input_ids` contiene identificadores de tokens. `attention_mask` suele indicar qué posiciones corresponden a tokens válidos y cuáles a relleno. No es la misma máscara que la causal. Los embeddings se calculan dentro del modelo, no en la plantilla.

Flujo simplificado: mensajes → Chat Template → Tokenizer → Token IDs → Embeddings → Transformer → Logits → selección del token. Softmax convierte logits en probabilidades cuando se necesitan; en Greedy Decoding puede elegirse directamente el máximo de los logits procesados, sin calcular explícitamente Softmax.

Los logits pueden ser negativos, cero o superiores a uno. Las probabilidades de una distribución no son negativas ni superiores a uno y suman uno.

## Generación y decodificación

`model.generate()` genera tokens de manera autoregresiva. `**inputs` desempaqueta los argumentos obtenidos del tokenizador.

- `max_new_tokens`: máximo de tokens adicionales, sin contar el prompt. La generación puede terminar antes por EOS (End of Sequence) u otros criterios de parada.
- `do_sample=False`: desactiva el muestreo aleatorio. Con un solo haz y sin otras estrategias, selecciona el token con mayor puntuación procesada (Greedy Decoding).
- `do_sample=True`: permite muestrear tokens según la distribución de generación.

El vocabulario, la longitud de entrada y el límite de tokens nuevos son conceptos distintos. Por ejemplo, 60 tokens de entrada y un límite de 30 tokens nuevos producen como máximo 90 tokens en la secuencia completa, si el contexto admitido es suficiente. Un token no equivale necesariamente a una palabra.

En modelos decoder-only, la salida de generación habitual incluye los IDs de la entrada y los nuevos IDs. Se puede separar la parte nueva mediante slicing a partir de la longitud de entrada. Decodificar significa convertir IDs a texto; `skip_special_tokens=True` omite los tokens especiales al mostrar la respuesta.

## Prompt Engineering, fiabilidad y latencia

Prompt Engineering adapta las instrucciones y el contexto sin cambiar los parámetros. Attention es un mecanismo interno de la arquitectura; no es una técnica de especialización. Fine-Tuning adapta parámetros entrenables; RAG (Retrieval-Augmented Generation) proporciona información recuperada de fuentes externas sin exigir modificar los pesos.

Una respuesta convincente puede ser incorrecta, incompleta o inventada. Para evaluar fiabilidad, conviene contrastar hechos con fuentes fiables, separar errores conceptuales de respuestas incompletas y documentar el alcance de las pruebas. Un conjunto pequeño de preguntas no demuestra generalización ni seguridad para decisiones autónomas en un SOC. El ajuste especializado puede ayudar, pero debe evaluarse: no garantiza exactitud factual.

Latencia es el tiempo transcurrido para obtener una respuesta según los límites de medición definidos. `time.perf_counter()` proporciona un reloj monotónico de alta resolución para medir duraciones. Conviene delimitar qué se mide, registrar dispositivo y configuración, y evitar que pausas entre celdas contaminen la medida. Para comparar rendimiento también importan longitud de entrada y salida, descarga, calentamiento y repetición de pruebas.

## Tokenización entre idiomas y ventana de contexto

El vocabulario contiene tokens distintos; la ventana de contexto limita la longitud de la secuencia de entrada y salida. El espacio restante para generar depende de la entrada ya formateada, incluidos los tokens especiales. Por ejemplo, con un límite de 8192 posiciones y una entrada de 7000 tokens, quedan como máximo 1192 posiciones.

En tokenizadores de subpalabras basados en bytes, fragmentos que incluyen un espacio inicial pueden tener un ID diferente al mismo texto sin espacio. En algunas representaciones, Ġ indica ese espacio y ciertos caracteres Unicode aparecen como símbolos de bytes intermedios. No significa que el texto se haya corrompido. La decodificación reconstruye el texto.

La frecuencia de fragmentos durante la construcción del vocabulario puede influir en cuántos tokens necesita un idioma. Dos traducciones equivalentes pueden ocupar cantidades distintas. Comparar una sola pareja de frases no permite generalizar a todo un idioma. Contar tokens sin plantilla y contar tokens de un prompt formateado son mediciones diferentes.

## Estrategias de generación y parámetros

Con un solo haz y sin muestreo, Greedy Decoding selecciona el token de mayor puntuación procesada en cada paso. Sampling extrae un candidato según una distribución de probabilidad. El token más probable no garantiza una respuesta verdadera ni la mejor secuencia completa.

| Parámetro | Efecto |
|---|---|
| do_sample | Activa o desactiva el muestreo. |
| temperature | Divide los logits por una temperatura positiva antes de convertirlos en probabilidades. Una temperatura baja concentra la distribución; una alta la hace más uniforme. |
| top_p | Conserva los candidatos mejor puntuados hasta alcanzar el umbral acumulado de probabilidad (Nucleus Sampling). |
| top_k | Restringe los candidatos a los k mejor puntuados; en Transformers, 0 desactiva este filtro. |
| num_beams | Número de haces de búsqueda; un haz sin muestreo permite Greedy Decoding. |
| max_new_tokens | Límite de tokens nuevos. |

Temperature, Top-p y Top-k se emplean en el muestreo ordinario y no modifican parámetros aprendidos. Con temperatura baja, Sampling puede parecerse a Greedy, pero no es idéntico. Por ejemplo, ante probabilidades 60 %, 25 %, 10 % y 5 %, Greedy elige el primer candidato; Top-p=0.85 conserva los dos primeros (caso ideal de suma exacta), y Top-k=2 selecciona dos candidatos por rango. Se renormaliza la distribución de los candidatos que quedan.

Una semilla fija (torch.manual_seed) facilita reproducir el muestreo bajo condiciones equivalentes; no garantiza reproducibilidad entre dispositivos, versiones o implementaciones. Comparar estrategias requiere mantener fijos modelo, prompt, longitud y condiciones de ejecución. La latencia debe especificar qué operaciones incluye. La diversidad no equivale a calidad factual: para tareas defensivas que requieren consistencia puede ser razonable comenzar con Greedy y validar el resultado; Sampling permite explorar hipótesis, sin garantizar que sean correctas.

## Precisión numérica y cuantización

El dtype determina cómo se representan los valores y cuántos bits se requieren.

| Formato | Bits | Bytes por elemento | Característica |
|---|---:|---:|---|
| FP32 | 32 | 4 | Mayor precisión que los formatos de 16 bits. |
| FP16 | 16 | 2 | Menor rango y precisión que FP32. |
| BF16 | 16 | 2 | Rango de exponentes similar a FP32, menor precisión significativa que FP16. |
| INT8 | 8 | 1 | Representación entera de 8 bits. |
| INT4 | 4 | 0.5 | Representación entera de 4 bits empaquetada. |

La cuantización aproxima valores mediante representaciones de menos bits, generalmente con escalas y, según el método, otros metadatos. No equivale necesariamente a eliminar parámetros. Puede reducir almacenamiento y memoria, pero introducir errores numéricos; la velocidad y calidad dependen del método y del hardware. FP16 y BF16 son formatos de punto flotante de menor precisión; no equivalen automáticamente a aplicar cuantización entera.

Tamaño ideal de los pesos = número de parámetros × bytes por parámetro. Ejemplo: un modelo de 4B ocuparía 16 GB en FP32, 8 GB en FP16 o BF16, 4 GB en INT8 y 2 GB en INT4 (unidades decimales). Los valores reales pueden incluir escalas, metadatos, capas sin cuantizar y otros costes. En PyTorch, numel() cuenta elementos y element_size() indica bytes por elemento. Sumar ambos productos sobre los parámetros estima su tamaño lógico; no mide RAM total ni identifica el dtype a partir de una media.

## Memoria durante la inferencia y KV Cache

La memoria de ejecución incluye pesos, activaciones, caché y sobrecostes (overhead), además de posibles buffers y asignaciones temporales.

- Pesos: valores aprendidos, fijos en inferencia ordinaria.
- Activaciones: resultados intermedios del procesamiento de entradas.
- KV Cache: almacena las representaciones Key y Value de los tokens ya procesados en las capas de atención para reutilizarlas al generar nuevos tokens. Ahorra cálculos, pero normalmente crece con la longitud de la secuencia si no se limita la caché.
- Overhead: memoria de librerías, estructuras, buffers y operaciones.

Con los mismos pesos y precisión, un contexto más largo puede necesitar más memoria. Cuantizar los pesos no elimina las activaciones ni la caché, ni implica que estos componentes usen el mismo formato. El tamaño teórico de los pesos no basta para decidir si el modelo cabe en RAM o VRAM. No debe confundirse el tamaño del archivo descargado con la memoria total de ejecución.

## Recursos de consulta

- [PyTorch — Tensor attributes](https://docs.pytorch.org/docs/stable/tensor_attributes.html)
- [Hugging Face — Quantization](https://huggingface.co/docs/transformers/quantization/overview)
- [Hugging Face — Text generation](https://huggingface.co/docs/transformers/main_classes/text_generation)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1)
- [Hugging Face — Chat templates](https://huggingface.co/docs/transformers/chat_templating)
- [Hugging Face — Safetensors](https://huggingface.co/docs/safetensors/index)
- [Python — Pickle](https://docs.python.org/3/library/pickle.html)
- [PyTorch — inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)


## Apuntes relacionados

- [Redes neuronales y Deep Learning](../deep-learning.md)
- [Large Language Models](../llm.md)
- [Machine Learning](../machine-learning.md)
- [Glosario](../../glosario.md)
- [Preguntas de repaso](../../repaso.md)
- [Fundamentos de ingeniería de LLMs](fundamentos-llm.md)
