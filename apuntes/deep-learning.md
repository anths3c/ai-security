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

Para ampliar estos conceptos (gradientes, SGD, learning rate, activaciones, épocas y lotes), consulta [Fundamentos de ingeniería de LLMs](llm-engineering/fundamentos-llm.md#4-fundamentos-del-entrenamiento).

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

[TryHackMe — The Building Blocks of AI](https://tryhackme.com/room/aimlsecuritythreats). Apuntes personales, ejemplo didáctico realizado mediante NEURON-1 y ampliaciones técnicas identificadas en el texto.
