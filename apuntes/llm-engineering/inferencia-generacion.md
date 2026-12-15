# Inferencia y generación de LLMs

Apuntes del módulo 03 sobre carga segura de modelos, inferencia y evaluación inicial de respuestas. Este documento queda preparado para incorporar la teoría de tokenización y generación del módulo 04 cuando se estudie, sin adelantar contenidos.

## Índice

1. [Model Card y procedencia](#model-card-y-procedencia)
2. [Base Model, Instruct Model, SFT y DPO](#base-model-instruct-model-sft-y-dpo)
3. [Clases de carga de Transformers](#clases-de-carga-de-transformers)
4. [Supply Chain Security: formatos de pesos y código remoto](#supply-chain-security-formatos-de-pesos-y-código-remoto)
5. [Modo evaluación e inferencia](#modo-evaluación-e-inferencia)
6. [Chat Template y tokenización](#chat-template-y-tokenización)
7. [Generación y decodificación](#generación-y-decodificación)
8. [Prompt Engineering, fiabilidad y latencia](#prompt-engineering-fiabilidad-y-latencia)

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

## Recursos de consulta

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
