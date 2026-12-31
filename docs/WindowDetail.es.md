# Especificación de pantallas de LLM Visual Step Debugger (WindowDetail)

Este documento especifica **todas las pantallas (páginas) de LLM Visual Step Debugger, y cada área, panel, botón, campo de entrada e indicador que contienen**. Cada página se describe con los mismos apartados, en el mismo orden:

1. **Propósito e intención**: para qué sirve la página y qué muestra.
2. **Cuándo se muestra**: cuándo se puede abrir la página y qué muestra en cada estado al abrirla.
3. **Disposición**: las áreas de la página, de arriba abajo y de izquierda a derecha.
4. **Controles**: para cada control, su etiqueta en la interfaz en español, su etiqueta en la interfaz en inglés, su tipo (botón, interruptor, pestaña, campo, casilla, enlace, etc.), su valor inicial y rango, y lo que ocurre al usarlo, incluidos los efectos en otras páginas.
5. **Indicadores**: qué muestra cada área y cómo leerla (ejes, colores, unidades).
6. **Teclado**: las teclas que funcionan en la página.
7. **Estados**: antes de una ejecución, durante la ejecución, cuando un resultado está desactualizado, y cuándo un control está desactivado y por qué.

El README (`README.es.md`) explica qué es la aplicación y cómo iniciarla, y el manual (`docs/MANUAL.es.md`) explica cómo preparar el entorno. Este documento trata las pantallas de la aplicación en marcha.

Otros idiomas: [English](WindowDetail.md) · [简体中文](WindowDetail.zh-CN.md) · [日本語](WindowDetail.ja.md)

---

## Contenido

- [0. Conceptos básicos y notación](#0-conceptos-básicos-y-notación)
  - 0-1. Qué es la aplicación
  - 0-2. Modelos admitidos
  - 0-3. Notación
  - 0-4. Lista de páginas
  - 0-5. Relación entre páginas (la sesión y el seguimiento del depurador)
  - 0-6. Definiciones de las medidas
- [1. Partes comunes a todas las páginas](#1-partes-comunes-a-todas-las-páginas)
  - 1-1. Estructura de la ventana
  - 1-2. Barra superior
  - 1-3. Indicador de contexto
  - 1-4. Barra de estado de depuración
  - 1-5. Barra de estado inferior
  - 1-6. Teclado
  - 1-7. Colores
  - 1-8. Parte común: mapa de calor
  - 1-9. Parte común: «Dónde estás» (minidiagrama de la red)
  - 1-10. Parte común: fichas de tokens
- [2. Inicio (Home)](#2-inicio-home)
- [3. Depurador (Debugger)](#3-depurador-debugger)
- [4. Red (Network)](#4-red-network)
- [5. 2D (Arcos, Mapa de calor, Texto)](#5-2d-arcos-mapa-de-calor-texto)
- [6. 3D (Terraza de atención, Espiral KV, Filtro, Red neuronal)](#6-3d-terraza-de-atención-espiral-kv-filtro-red-neuronal)
- [7. Pesos (Weights)](#7-pesos-weights)
- [8. Análisis (Analysis)](#8-análisis-analysis)
- [9. Experimento (Experiment)](#9-experimento-experiment)
- [10. Registros (Logs)](#10-registros-logs)
- [11. Ajustes (Settings)](#11-ajustes-settings)
- [12. Apéndice](#12-apéndice)
  - 12-1. Atajos de teclado
  - 12-2. Las operaciones de un token (GPT-2 / SmolLM2)
  - 12-3. Lo que la aplicación guarda en el navegador
  - 12-4. Efectos entre páginas
  - 12-5. Mensajes de estado
  - 12-6. Términos
  - 12-7. Tabla de etiquetas (español ⇄ inglés)

---

## 0. Conceptos básicos y notación

### 0-1. Qué es la aplicación

LLM Visual Step Debugger es una aplicación de navegador que ejecuta un modelo de lenguaje pequeño ya entrenado y se detiene en cada operación del cálculo que produce un token, con los mismos comandos que el depurador de un programa (entrar, pasar por encima, salir, puntos de interrupción, continuar). Todo el cálculo se hace en JavaScript dentro del navegador, en la CPU.

| Concepto del depurador de programas | En esta aplicación |
| --- | --- |
| Una línea (una sentencia) | Una operación (producto de matrices, Softmax, normalización, función de activación, suma residual, etc.) |
| Función | Bloque (una capa del Transformer) |
| Pila de llamadas | El árbol a la izquierda del Depurador (Embedding → Bloque 0 … → salida) |
| Valor de una variable | La salida de la operación (una matriz de números) y los pesos que usa la operación |
| Una ejecución del programa | El cálculo de un token (una pasada). Se repite una vez por cada token generado |

La aplicación tiene 10 páginas. Las páginas distintas del Depurador (Red, 2D, 3D, Pesos, Análisis) muestran de otra forma el mismo cálculo en el que está detenido el Depurador, y se actualizan al avanzar (0-5).

### 0-2. Modelos admitidos

La aplicación trabaja con los dos modelos siguientes. Solo se carga uno a la vez (se cambia en el panel «Modelo» de Inicio; 2-5).

| Elemento | GPT-2 small | SmolLM2-135M-Instruct |
| --- | --- | --- |
| Nombre en pantalla | GPT-2 small | SmolLM2-135M-Instruct |
| Parámetros (como se muestran en la barra superior) | 124.4M | 134.5M |
| Bloques | 12 | 30 |
| Dimensiones del flujo residual | 768 | 576 |
| Cabezas de atención | 12 (64 dimensiones cada una; cada cabeza tiene su propia K y V) | 9 cabezas de consulta, 3 cabezas de clave/valor (64 dimensiones cada una; GQA) |
| Tamaño oculto del MLP | 3.072 (GELU) | 1.536 (SwiGLU) |
| Normalización | LayerNorm (γ y β) | RMSNorm (solo γ) |
| Codificación de posición | Suma el embedding de posición wpe | RoPE (gira Q y K dentro de la atención) |
| Sesgos | En todas las capas lineales | Ninguno |
| Vocabulario | 50.257 | 49.152 |
| Límite de contexto | 1.024 tokens | 8.192 tokens |
| Operaciones por token | 149 | 395 |
| Formato del prompt | Solo texto sin plantilla | Plantilla de chat (ChatML) o texto sin plantilla |
| Matriz de salida | Reutiliza wte (el embedding de tokens) | Reutiliza embed_tokens |

### 0-3. Notación

- El idioma de la interfaz puede ser inglés, español, chino simplificado o japonés (1-2). El texto de este documento cita **las etiquetas que se ven con la interfaz en español**, y la columna «Inglés» de las tablas da la etiqueta de la interfaz en inglés. Las etiquetas se escriben exactamente como aparecen en pantalla (con paréntesis, símbolos y flechas).
- Las partes de una etiqueta que cambian (números, texto de tokens, números de bloque, etc.) se escriben como `N`, `l`, `h`, `s`, etc., o con un ejemplo concreto. Ejemplo: «MLP del bloque l».
- Los números que muestra la interfaz usan el formato numérico del navegador (por ejemplo, «1,024» en un navegador configurado en inglés y «1.024» en uno configurado en español). Este documento los escribe con el formato de un navegador en inglés cuando cita textos de la pantalla.
- Las teclas se escriben como `→`, `F8`, `Esc`, etc.
- Las fórmulas de las operaciones, los nombres de los pesos (`h.0.attn.c_attn.weight`, `q_proj`, etc.), el texto de los tokens y el texto de los registros se muestran en inglés en todos los idiomas de la interfaz. En este documento también se escriben en inglés.
- «GPT-2» significa GPT-2 small y «SmolLM2» significa SmolLM2-135M-Instruct. Cuando los dos modelos muestran textos o números distintos, se dan los dos.
- «Token n.º N» es **el número correlativo de un token generado (contando desde 1)**. «Posición N», «fila N» y «pos. N» son **una posición en la secuencia de tokens, incluido el prompt (contando desde 0)**.
- La columna «Tipo» usa los siguientes nombres para los controles.

| Tipo | Significado |
| --- | --- |
| Botón | Hace una acción cada vez que se pulsa |
| Interruptor | Un botón que alterna entre activado y desactivado cada vez que se pulsa. Activado, empieza con «✓» o se dibuja resaltado |
| Botones de opción | Un grupo de botones del que se elige uno. El elegido se ve resaltado |
| Pestaña | Un encabezado que cambia lo que se muestra dentro de la página |
| Casilla | Un campo con una marca cuadrada para activado y desactivado |
| Campo | Un campo de texto de una línea |
| Área de texto | Un campo de texto de varias líneas |
| Campo numérico | Un campo para un número. Sus flechas arriba y abajo cambian el valor |
| Control deslizante | Un mando que se mueve a izquierda y derecha para elegir un número |
| Desplegable | Elige un elemento de una lista |
| Enlace | Texto que lleva a otra página o vista al pulsarlo |
| Ficha | Un elemento pequeño con marco. Algunas fichas se pueden pulsar y otras no |
| Solo visualización | Un indicador que no se puede manejar |

### 0-4. Lista de páginas

Las pestañas de la barra superior, en orden.

| Pestaña (español) | Pestaña (inglés) | Capítulo | Contenido | Se puede abrir antes de cargar un modelo |
| --- | --- | --- | --- | --- |
| Inicio | Home | 2 | Escribir el prompt, elegir el modelo, ajustes de generación, iniciar una ejecución | Sí |
| Depurador | Debugger | 3 | Ejecutar una operación cada vez; las entradas, la salida y los pesos de cada operación, y los candidatos al siguiente token | No |
| Red | Network | 4 | Diagramas del modelo completo y del interior de un bloque, con la posición de la operación actual | No |
| 2D | 2D | 5 | Vistas planas de la atención (arcos, mapa de calor, texto) | No |
| 3D | 3D | 6 | Vistas 3D de la atención y de la caché KV, y una vista 3D de todo el cálculo de un token (Filtro) | No |
| Pesos | Weights | 7 | Los valores de cada matriz de pesos | No |
| Análisis | Analysis | 8 | Logit lens, todas las cabezas de atención, neuronas del MLP | No |
| Experimento | Experiment | 9 | Comparar ejecuciones con las salidas de partes multiplicadas por un factor (0 = desactivada), y steering (sumar un vector de dirección) | No |
| Registros | Logs | 10 | Registro de lo que hace la aplicación | Sí |
| Ajustes | Settings | 11 | Idioma, de dónde vienen los archivos del modelo, la caché del navegador | Sí |

Las pestañas de las páginas marcadas con «No» se ven grises y no se pueden pulsar hasta que el modelo termina de cargarse.

### 0-5. Relación entre páginas (la sesión y el seguimiento del depurador)

- **Sesión**: una ejecución, iniciada desde el panel «Empezar» de Inicio (2-4) o con «Abrir en el Depurador» en la página Experimento (capítulo 9). Contiene el prompt, los tokens generados, la operación en la que está detenida, la caché KV, los puntos de interrupción y el resultado de cada operación. Solo existe una sesión a la vez.
- La sesión se conserva al cambiar de página. Termina cuando:
  - se inicia una ejecución nueva (la sesión anterior se descarta; los puntos de interrupción se conservan)
  - se cambia de modelo en Inicio
  - se pulsa «⟲ Vaciar» en el indicador de contexto (1-3)
  - se recarga la página en el navegador
- **Seguimiento**: las páginas Red, 2D, 3D, Pesos y Análisis cambian lo que muestran para coincidir con la operación actual de la sesión. Cada una tiene un interruptor para dejar de seguir («Seguir al depurador», etc.). Cuando está desactivado, la página sigue mostrando el bloque o la cabeza que eligió el usuario.
- **Avanzar**: los comandos de paso se pueden dar desde tres sitios: la barra de herramientas del Depurador, los botones de la barra de estado de depuración (en las páginas distintas del Depurador) y el teclado (en las páginas Depurador, Red, 2D, 3D, Pesos y Análisis). Venga de donde venga el comando, avanza la misma sesión.
- **Ajustes del experimento**: los factores definidos en la pestaña «Desactivar o escalar partes» de la página Experimento también se aplican a las ejecuciones iniciadas desde Inicio (2-4). El steering solo se aplica a las ejecuciones iniciadas con «Abrir en el Depurador» en la página Experimento.

### 0-6. Definiciones de las medidas

Varios valores tienen al lado un pequeño **ⓘ**. Al pasar el ratón por encima (o enfocarlo con Tab) se ve una definición de una línea; al hacer clic se abre la ayuda en la definición correspondiente de abajo. La definición de una línea es la primera frase de cada entrada.

#### Respuesta recuperada (recuperación)

Cuánto de la distancia en la diferencia de logits (LD) de las dos respuestas, de la ejecución rota a la limpia, se recuperó: (LD de la ejecución con intercambio − LD de la rota) / (LD de la limpia − LD de la rota), con LD = logit de la respuesta limpia − logit de la otra respuesta. 100 % = recuperada del todo; más de 100 % significa que superó a la ejecución limpia; menos de 0 %, que se movió en sentido contrario. Se muestra en la pestaña «Intercambiar valores (patching)». Con la dirección «romper», la misma fórmula mide cuánto se rompió.

#### Divergencia KL

Cuánto difieren dos distribuciones del siguiente token, en nats: KL(p ‖ q) = Σ p log(p / q), donde p es la ejecución sin cambios y q la cambiada (q se limita a un mínimo de 10⁻¹² para que un token que la ejecución cambiada descarta no dé infinito). 0 = iguales. No es simétrica: KL(p ‖ q) y KL(q ‖ p) son distintas. Se muestra en las comparaciones por posición de la página Experimento.

#### Entropía

Lo repartida que está una distribución, en nats: H(p) = −Σ p log p. 0 = un token es seguro; el máximo es log(tamaño del vocabulario) cuando todos los tokens son igual de probables (unos 10.8 en GPT-2). Se usa en las explicaciones y lecciones; la app no la muestra como número.

#### Logit

La puntuación bruta de un token antes de Softmax: el vector residual final normalizado por la fila del token en la matriz de salida (ninguno de los dos modelos tiene sesgo de salida). Solo importan las diferencias: sumar el mismo número a todos los logits da las mismas probabilidades. Se muestra en la vista de logits del Depurador.

#### Similitud coseno

Cuánto se parecen las direcciones de dos vectores: cos = a·b / (|a| |b|). 1 = misma dirección, 0 = sin relación (perpendiculares), −1 = opuestas. La longitud de los vectores no cuenta. Se muestra en la pestaña «Posición» y en la pestaña «Trayectoria residual».

#### Norma L2 (longitud del vector)

La longitud de un vector: |x| = √(Σ xᵢ²). Se muestra como longitud del vector de dirección y del flujo residual en la pestaña «Sumar una dirección (steering)».

#### Peso de atención

Cuánto lee una posición de consulta cada posición anterior: una fila de Softmax(Q Kᵀ / √d_head) con máscara causal. Los pesos de una fila suman 1. Se muestra en la página 3D (espiral KV, vistas 2D).

#### Aporte del valor (value share)

Parte de la salida de una cabeza que viene de cada posición en caché: wⱼ · |Vⱼ| / Σₖ wₖ · |Vₖ|, donde w es el peso de atención y |V| la longitud del vector valor de esa posición. Un peso grande sobre un valor corto aporta poco a la salida. Son las barras verdes de la vista de arcos 2D.

#### Temperatura

El número por el que se dividen los logits antes de Softmax: p = Softmax(logits / T). Menos de 1 afila la distribución, más de 1 la aplana; 0 toma siempre el primer token (voraz). Las comparaciones de la página Experimento se miden siempre a temperatura 1. Se ajusta en Inicio (2-7).

---

## 1. Partes comunes a todas las páginas

### 1-1. Estructura de la ventana

La ventana está formada por las cinco bandas siguientes, de arriba abajo. Las bandas ①, ②, ③ y ⑤ son iguales en todas las páginas.

```
┌────────────────────────────────────────────────────────────────────────────┐
│ ① Barra superior: nombre de la aplicación | 10 pestañas | estado del modelo · dispositivo de cálculo · idioma │
├────────────────────────────────────────────────────────────────────────────┤
│ ② Indicador de contexto: CONTEXTO [■■■■□□□□□□□□] usados / límite % | aviso | ⟲ Vaciar │
├────────────────────────────────────────────────────────────────────────────┤
│ ③ Barra de estado de depuración: secuencia de tokens | indicación AUTO | botones de paso │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ ④ Cuerpo de cada página                                                    │
│                                                                            │
├────────────────────────────────────────────────────────────────────────────┤
│ ⑤ Barra de estado inferior: izquierda = versión del código, últimas acciones | derecha = dónde está detenida la ejecución │
└────────────────────────────────────────────────────────────────────────────┘
```

| Banda | Cuándo se muestra |
| --- | --- |
| ① Barra superior | Siempre |
| ② Indicador de contexto | Cuando el modelo ha terminado de cargarse. Antes y durante la carga no muestra nada (una banda vacía) |
| ③ Barra de estado de depuración | Siempre. Los botones de paso solo se muestran en las páginas distintas del Depurador |
| ④ Cuerpo | Siempre |
| ⑤ Barra de estado inferior | Siempre |

Con el paso automático activado (1-4), toda la ventana tiene un marco naranja y el fondo de la barra superior se vuelve pardo.

### 1-2. Barra superior

#### Controles

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial / rango | Efecto |
| --- | --- | --- | --- | --- |
| LLM Visual Step Debugger | LLM Visual Step Debugger | Solo visualización | — | No hace nada (nombre de la aplicación) |
| Inicio | Home | Pestaña | La página que se abre al empezar | Abre Inicio. Siempre se puede pulsar |
| Depurador | Debugger | Pestaña | — | Abre el Depurador. No se puede pulsar antes de cargar el modelo |
| Red | Network | Pestaña | — | Abre Red. No se puede pulsar antes de cargar el modelo |
| 2D | 2D | Pestaña | — | Abre 2D. La primera vez muestra «Cargando las vistas 2D…» (Loading the 2D views…) antes de la página. No se puede pulsar antes de cargar el modelo |
| 3D | 3D | Pestaña | — | Abre 3D. La primera vez muestra «Cargando la vista 3D…» (Loading the 3D view…) antes de la página. No se puede pulsar antes de cargar el modelo |
| Pesos | Weights | Pestaña | — | Abre Pesos. No se puede pulsar antes de cargar el modelo |
| Análisis | Analysis | Pestaña | — | Abre Análisis. No se puede pulsar antes de cargar el modelo |
| Experimento | Experiment | Pestaña | — | Abre Experimento. No se puede pulsar antes de cargar el modelo |
| Registros | Logs | Pestaña | — | Abre Registros. Siempre se puede pulsar |
| Ajustes | Settings | Pestaña | — | Abre Ajustes. Siempre se puede pulsar |
| Nombre del origen (la última parte del estado del modelo) | — | Enlace | — | Abre la página Ajustes. Descripción emergente «Mostrar las rutas completas y las URL de los archivos del modelo» (Show the full paths and URLs of the model files) |
| Por defecto / Con cambios (N) | Defaults / Changed (N) | Botón | Por defecto | Aparece cuando el modelo se ha cargado. Cuántas condiciones de ejecución difieren de los valores por defecto del modelo cargado; abre su lista con el restablecimiento (abajo). Descripción emergente: «Condiciones de ejecución distintas de los valores por defecto de este modelo. Haz clic para verlas y restablecerlas.» |
| Dispositivo de cálculo («Cálculo: CPU (JavaScript)», «Cálculo: GPU», …) | Compute: CPU (JavaScript), … | Botón | Cálculo: CPU (JavaScript) | Abre la página Ajustes. El texto y el color dependen del dispositivo de cálculo (abajo). Descripción emergente: el nombre de la GPU o el motivo por el que calcula la CPU, y «Dónde se hacen los cálculos. Haz clic para cambiarlo en Ajustes.» |
| EN / ES / 中文 / 日本語 | Igual | Botones de opción | Al principio se elige según el idioma del navegador; después, el último idioma elegido | Cambia el idioma de la interfaz (abajo) |
| ? Ayuda | ? Help | Botón | Cerrada | Abre o cierra el panel de ayuda (abajo). Descripción emergente «Ayuda: qué muestra cada pantalla, búsqueda, instalación, licencia (F1)» |

- La pestaña de la página abierta se ve resaltada.
- Cambiar de pestaña no detiene un cálculo en curso (como «Generar todo» o «Continuar»).

#### Estado del modelo

A la derecha de la barra superior se muestra el estado del modelo en una línea.

| Estado | Texto (español) | Inglés |
| --- | --- | --- |
| Cargado | Con la forma «● GPT-2 small · 124.4M parámetros · archivo local (public/models)». ● es un punto verde | «● GPT-2 small · 124.4M params · local file (public/models)» |
| Cargando | «Cargando GPT-2 small…» | «Loading GPT-2 small…» |
| Sin cargar o con error | «Modelo no cargado» | «Model not loaded» |

- «124.4M parámetros» es el número total de parámetros en millones, con un decimal (124.4M para GPT-2, 134.5M para SmolLM2).
- La última parte es el origen, uno de estos:

| Origen (español) | Inglés | Significado |
| --- | --- | --- |
| archivo local (public/models) | local file (public/models) | Los archivos de `public/models/<modelo>/` |
| caché del navegador | browser cache | Una copia guardada en el navegador en una descarga anterior |
| Hugging Face | Hugging Face | Descargado de Hugging Face |
| archivo elegido en Inicio | file chosen on Home | Un archivo elegido con «Cargar .safetensors local…» en Inicio |

- Al pasar el ratón por la línea, el mismo texto aparece como descripción emergente.

#### Cambio de idioma

| Botón | Descripción emergente | Idioma |
| --- | --- | --- |
| EN | English | Inglés |
| ES | Español | Español |
| 中文 | 简体中文 | Chino simplificado |
| 日本語 | 日本語 | Japonés |

- El grupo de botones se llama «Idioma» (Language) y su descripción emergente es «Idioma de la aplicación» (Display language of the app).
- Al pulsar uno, cambia en el acto el texto de toda la pantalla. El modelo cargado, la sesión, la posición del paso, los puntos de interrupción y el prompt que se está escribiendo no cambian.
- El idioma elegido se guarda en el navegador (`lsd.lang`) y se usa la próxima vez que se abre la aplicación.
- Las fórmulas, los nombres de los pesos, los tokens y el texto de los registros siguen en inglés en todos los idiomas.
- El mismo selector está también al principio de la página Ajustes (11-2).

#### Dispositivo de cálculo

Se muestra en todas las páginas. Con la GPU elegida (11-7) aparece resaltado, para que siempre se vea que la GPU está activada.

| Estado | Visualización |
| --- | --- |
| CPU elegida (predeterminado) | «Cálculo: CPU (JavaScript)» (Compute: CPU (JavaScript)), texto gris |
| GPU elegida y lista | «Cálculo: GPU» (Compute: GPU), fondo azul |
| GPU elegida, buscando la GPU | «GPU: comprobando…» (GPU: checking…), fondo azul |
| GPU elegida, pero el navegador no tiene una GPU utilizable | «GPU no disponible: se usa la CPU» (GPU unavailable: CPU in use), fondo amarillo |
| GPU elegida, pero el modelo cargado no puede ejecutarse en la GPU (no pasa con GPT-2 small ni con SmolLM2; queda para modelos futuros) | «GPU elegida: este modelo usa la CPU» (GPU set: this model uses the CPU), fondo amarillo |
| GPU elegida, pero la GPU falló en la ejecución actual (continuó en la CPU) | «Error de GPU: se usa la CPU» (GPU error: CPU in use), fondo amarillo |

- Las versiones azul y amarilla nunca se reducen a «…» aunque la barra sea estrecha.
- La versión gris de la CPU es solo «CPU» cuando la ventana mide 2.400 px de ancho o menos. Con 1.800 px o menos, el botón **? Ayuda** muestra solo el «?» y el interruptor **Grabación** solo su punto (las descripciones emergentes siguen igual), para dejar sitio al nombre del modelo. En una ventana de 820 px de ancho o más, el nombre del modelo nunca se recorta con «…»: primero ceden los parámetros y el origen, y si aún no cabe, la parte derecha de la barra pasa a una segunda fila.

#### Condiciones de ejecución (Por defecto / Con cambios)

El botón a la izquierda del dispositivo de cálculo dice **Por defecto** (Defaults, gris) o **Con cambios (N)** (Changed (N), amarillo) cuando N condiciones difieren de los valores por defecto del modelo cargado. Los ajustes de una visita anterior siguen vigentes tras reiniciar, así que esto muestra de un vistazo si una ejecución los usa.

| Se cuenta | Se aplica a |
| --- | --- |
| Los seis ajustes de generación de Inicio; en SmolLM2 también el formato del prompt y el mensaje del sistema | Todas las ejecuciones, también desde Inicio |
| Cada cabeza, atención completa y MLP desactivada o escalada (una por una) | Todas las ejecuciones, también desde Inicio |
| Las opciones de cada pestaña de Experimento, las fórmulas activadas en ¿Y si…? y una dirección traída de Encontrar una dirección | Solo la página Experimento |
| Las fórmulas activadas en el Depurador | Solo esta ejecución del Depurador |

- No se cuentan ni se restablecen: el prompt, el dispositivo de cálculo (una elección para todos los modelos) y los ajustes de pantalla como el idioma, la disposición, las vistas 3D y la pestaña de Experimento abierta.
- Un clic abre la lista **Condiciones de ejecución** (Run conditions) con el modelo y el dispositivo de cálculo en uso y, para cada condición, su nombre, **Por defecto**, **Ahora** y **Se aplica a**. Del mensaje del sistema solo se muestra el número de caracteres; **Mostrar el texto** lo abre.
- **↺ Restablecer las condiciones de este modelo** (Reset this model’s conditions) pregunta una vez más bajo la lista y después restablece todo lo que contiene. Las fórmulas editadas se desactivan, no se borran. Se conservan el prompt, el registro de experimentos, los ajustes de otros modelos, los de pantalla y el dispositivo de cálculo. Una ejecución ya empezada conserva sus condiciones; los valores por defecto se usan desde la próxima, también tras reiniciar.
- `Esc`, **Cerrar** o un clic fuera cierran la lista.
- **Aviso al arrancar**: si los ajustes restaurados de la última visita difieren de los valores por defecto, abajo a la derecha aparece «Se restauraron tus últimos ajustes: con cambios (N)» con **Detalles** (abre la lista) y ✕. Desaparece a los 8 segundos, pero se queda mientras el ratón está encima. Con los valores por defecto no aparece nada.
- La advertencia sobre partes desactivadas bajo los botones de inicio de Inicio se muestra como antes.

#### Ayuda

El botón **? Ayuda** del extremo derecho de la barra abre el panel de ayuda a la derecha de la ventana, debajo de la barra superior. La página sigue visible y se puede usar a la izquierda, así que puedes leer mientras avanzas paso a paso.

| Parte | Qué hace |
| --- | --- |
| Cuadro de búsqueda | Busca en esta especificación y en el manual de uso mientras escribes. Deben coincidir todas las palabras; no distingue mayúsculas ni acentos. Cada resultado muestra dónde está (capítulo › sección) con las palabras marcadas. `↑` `↓` eligen un resultado, `Enter` lo abre y `Esc` vacía el cuadro |
| Filtros de resultados | Todo · la página abierta (su capítulo) · Instalar y usar (el manual), cada uno con su número |
| Esta pantalla: <página> | El capítulo de esta especificación para la página abierta, con su índice a la izquierda. Sigue a la página cuando cambias de página |
| Todas las pantallas | Cualquier capítulo de esta especificación |
| Instalar y usar | El manual de uso (instalar en un PC, iniciar, actualizar, solución de problemas). Los comandos tienen un botón **Copiar** |
| Acerca de la app | Versión y código en ejecución, derechos de autor, licencia (con el texto completo), el permiso para creadores de contenido (vídeos, cursos, artículos y charlas, incluso monetizados, citando el proyecto y enlazando su repositorio; no incluye vender, redistribuir ni alojar el software), el permiso de investigación en empresas (usar y modificar la app para investigar dentro de una organización con ánimo de lucro, y publicar y presentar esa investigación con capturas y figuras, citando el proyecto con un enlace o citando el artículo; no incluye vender, redistribuir, alojar, integrarla en un producto o servicio ni dar servicio a clientes), las cuentas oficiales de X y YouTube (con una nota: otras cuentas que usen el nombre de la app no son oficiales), que no se aceptan pull requests (usa los issues) y el software, los modelos y las fuentes de terceros |
| ✕ | Cierra el panel |

- Teclas: `F1` abre o cierra la ayuda, `Ctrl`+`K` (`⌘`+`K`) la abre con el foco en el cuadro de búsqueda, `Esc` dentro del panel la cierra.
- El texto es el de estos documentos (`docs/WindowDetail*.md` y `docs/MANUAL*.md`) en el idioma de la interfaz; se carga la primera vez que se abre la ayuda.

#### Modo grabación

**Grabación** (Interruptor, también Alt+R) y **▾** (Botón) están a la izquierda del cambio de idioma. El modo grabación es para clases y grabaciones de pantalla: oculta el medidor de CPU / memoria / GPU y su panel, la primera línea de la barra de estado inferior (versión y últimas acciones), los textos grises de ayuda y las pistas bajo los controles, y las pistas 3D de «qué hace un clic». Se mantienen el nombre del modelo, las partes desactivadas o cambiadas, los avisos, los errores y las notas de «recalculando». No cambia nada de la ejecución ni de los ajustes. El menú ▾ tiene dos casillas que se aplican mientras el modo está activo: **Sin tooltips** (activada por defecto: no se muestran los tooltips del navegador ni los 3D) y **Números más grandes** (títulos, probabilidades y tablas algo más grandes). La elección se guarda en el navegador.

### 1-3. Indicador de contexto

Una barra ancha que muestra cuánto de la ventana de contexto del modelo (el máximo de tokens que el modelo puede leer a la vez: 1.024 en GPT-2, 8.192 en SmolLM2) usa la ejecución actual. Se muestra justo debajo de la barra superior, a todo el ancho de la ventana, cuando el modelo ha terminado de cargarse.

#### Disposición

```
CONTEXTO [▓▓▓▓▓▒▒▒░░░░░░░░░░░░░░░░░░░░░░░] 38 / 1,024 4% | aviso | ⟲ Vaciar
 etiqueta barra (4 tramos de color y marcas)     números     aviso  botón
```

#### Controles e indicadores

| Control (etiqueta en español) | Inglés | Tipo | Contenido y efecto |
| --- | --- | --- | --- |
| CONTEXTO | CONTEXT | Solo visualización | Nombre del indicador |
| próxima ejecución | next run | Solo visualización | Se muestra en letra pequeña a la derecha de la etiqueta, solo con Inicio abierto. Indica que el indicador describe la ejecución que está a punto de empezar (abajo) |
| Barra | — | Solo visualización (medidor) | Muestra cuatro tramos de izquierda a derecha: sistema, prompt, generados, reservados. La longitud total de la barra es el límite de contexto. Hay marcas finas en el 25 %, el 50 % y el 75 % |
| `usados / límite porcentaje%` | Igual | Solo visualización | Ejemplo «38 / 1,024 4%». La cifra de usados va en negrita. El porcentaje lleva un decimal cuando es mayor que 0 y menor que 10 % (ejemplo «3.7%»); si no, es un número entero |
| Texto del aviso | — | Solo visualización | Se muestra según el uso (abajo) |
| ⟲ Vaciar | ⟲ Reset | Botón | Descarta la sesión actual (abajo). No se muestra en Inicio. No se puede pulsar si no hay sesión |

Al pasar el ratón por el indicador aparece esta descripción emergente:

> Ventana de contexto: el modelo lee como máximo 1,024 tokens. Mensaje del sistema: 24 tokens. Prompt: 14 tokens. Generados: 0 tokens. Aún se pueden generar hasta 20 tokens (máx. de tokens de salida).

(En inglés: «Context window: the model reads at most 1,024 tokens. System message 24 tokens. Prompt 14 tokens. Generated 0 tokens. Up to 20 more tokens can still be generated (Max output tokens).». La parte «Mensaje del sistema: … tokens.» solo aparece cuando hay un mensaje de sistema).

#### Tramos de la barra

| Tramo | Color | Contenido |
| --- | --- | --- |
| Sistema | Morado | Con la plantilla de chat de SmolLM2, el número de tokens de la sección del mensaje de sistema. En otro caso es 0 y el tramo no se dibuja |
| Prompt | Azul | El número de tokens del prompt (sin la sección de sistema) |
| Generados | Verde | El número de tokens generados hasta ahora. Los que pasan del límite no se cuentan |
| Reservados | Rayas verdes (semitransparentes) | El máximo de tokens que aún se pueden generar: «Máx. de tokens de salida − generados», sin pasar de lo que queda hasta el límite. 0 cuando la ejecución ha terminado |

Los usados son «sistema + prompt + generados». El tramo reservado no cuenta como usado.

#### Qué describe

| Página abierta | Qué describe el indicador |
| --- | --- |
| Inicio | «próxima ejecución»: el uso si se empezara una ejecución con lo que hay ahora en el cuadro de prompt de Inicio. Generados es 0 y reservados es el «Máx. de tokens de salida» de Inicio. Se actualiza con cada tecla |
| Cualquier otra página | La sesión actual. Todo es 0 si no hay sesión |

#### Avisos

| Condición | Texto (español) | Inglés | Aspecto |
| --- | --- | --- | --- |
| Uso por debajo del 80 % | Ninguno | — | El marco de la barra es gris |
| Uso del 80 % o más y por debajo del 95 % | Casi lleno | Nearly full | El marco de la barra, el porcentaje y el aviso son amarillos |
| Uso del 95 % o más | Lleno | Full | El marco de la barra, el porcentaje y el aviso son rojos. El marco parpadea una vez por segundo |
| En Inicio, el prompt de la próxima ejecución pasa del límite | Sobran N: la ejecución se detendría antes del primer token | Over by N: the run would stop before the first token | Rojo. La barra se redibuja con la longitud de los usados y una línea vertical roja marca el límite. Las marcas desaparecen |

#### ⟲ Vaciar

- Descripción emergente: «Vaciar la ventana de contexto: descarta la ejecución actual (texto, caché KV y pasos). El prompt de Inicio se conserva.» (Empty the context window: discard the current run (text, KV cache and steps). The prompt on Home is kept.)
- Al pulsarlo se descarta la sesión sin pedir confirmación. Después todo queda como si nunca se hubiera empezado una ejecución (la barra de estado de depuración muestra «Todavía no hay ejecución.» y el Depurador muestra «Todavía no hay sesión»).
- El prompt de Inicio, los ajustes de generación, los ajustes de la página Experimento y el modelo cargado no cambian.
- El registro anota «Context reset: the current run was discarded» (session).

### 1-4. Barra de estado de depuración

La banda bajo el indicador de contexto. Muestra la secuencia de tokens de la sesión actual y los botones de paso.

#### Qué muestra según el estado

| Estado | Texto |
| --- | --- |
| No hay sesión | «Todavía no hay ejecución.» (No run yet.) y un botón «Empieza una en Inicio» (Start one on Home). El botón abre Inicio |
| Hay una sesión | La secuencia de tokens a la izquierda y los botones de paso a la derecha (en las páginas distintas del Depurador). La indicación AUTO con el paso automático activado |

#### Secuencia de tokens

Los tokens del prompt y los generados, una ficha por token.

| Aspecto | Significado |
| --- | --- |
| Marco normal | Un token del prompt |
| Marco verde | Un token generado |
| Marco azul | El token que se está calculando ahora (el token de entrada a partir del cual se predice el siguiente) |
| «?» verde punteado al final | El siguiente token (aún no generado). No se muestra cuando la generación ha terminado |
| «sistema ▸ N tokens» morado punteado | El mensaje de sistema plegado (abajo) |

- Los tokens de las fichas se escriben como en las fichas de tokens (1-10) (␣ es un espacio inicial, ↵ es un salto de línea).
- La fila se desplaza en horizontal. Cuando se añaden tokens, se desplaza sola para que se vea el extremo derecho.
- **Al pulsar cualquier ficha se abre la página Depurador.** La descripción emergente es «Haz clic para abrir el Depurador» (Click to open the Debugger).

#### Plegar el mensaje de sistema

Solo se usa cuando SmolLM2 se ejecuta con la plantilla de chat.

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| sistema ▸ N tokens | system ▸ N tokens | Ficha (botón) | Plegado | Muestra todos los tokens del mensaje de sistema. N es el número de tokens desde `<\|im_start\|>system↵` hasta `<\|im_end\|>↵`. Descripción emergente «Mostrar los tokens del mensaje de sistema» (Show the system message tokens) |
| sistema ▾ | system ▾ | Ficha (botón) | Solo cuando está desplegado | Los vuelve a reunir en una ficha. Descripción emergente «Ocultar los tokens del mensaje de sistema» (Hide the system message tokens) |

Plegar solo afecta a la visualización, no al cálculo.

#### Indicación AUTO (solo con el paso automático activado)

```
● AUTO  Entrar cada 1 s · 37 pasos  ▁▁▁▁▁  ■ Detener
```

| Parte | Contenido |
| --- | --- |
| ● AUTO | Un punto y un texto naranjas que parpadean |
| Entrar cada 1 s · N pasos | En inglés «Step into every 1s · N steps». N es el número de operaciones avanzadas desde que empezó el paso automático. Descripción emergente «El paso automático está activado: se pulsa Entrar cada segundo. Cualquier otro comando de paso, Esc o A lo detiene.» |
| Barra fina | Tiempo que falta para el siguiente paso. Se llena en 1 segundo |
| ■ Detener (■ Stop) | Detiene el paso automático. Descripción emergente «Detener el paso automático (A o Esc)» (Stop auto step (A or Esc)) |

#### Botones de paso (páginas distintas del Depurador)

| Botón | Descripción emergente (español) | Inglés | Tecla | Efecto | Desactivado cuando |
| --- | --- | --- | --- | --- | --- |
| ⟳ Auto | Paso automático: pulsa Entrar cada segundo (A) | ⟳ Auto / Auto step: press Step into every second (A) | `A` | Empieza el paso automático | La generación ha terminado. No se muestra con el paso automático activado |
| ▶ | Continuar hasta un punto de interrupción (F8) | Continue to breakpoint (F8) | `F8` | Avanza hasta el siguiente punto de interrupción o hasta el final de la generación. Se convierte en ❚❚ mientras calcula | La generación ha terminado |
| ❚❚ | Pausa (Esc) | Pause (Esc) | `Esc` | Detiene el cálculo en curso en el siguiente límite entre operaciones | — |
| ⤵ | Entrar (→) | Step into (→) | `→` | Avanza una operación | Calculando; la generación ha terminado |
| ⤼ | Pasar por encima (↓) | Step over (↓) | `↓` | Avanza hasta la primera operación después del bloque actual. Fuera de un bloque (embedding, salida) avanza una operación | Calculando; la generación ha terminado |
| ⤴ | Salir (↑) | Step out (↑) | `↑` | Avanza hasta la operación de muestreo de este token. Si ya está detenido en el muestreo, hasta el muestreo del siguiente token | Calculando; la generación ha terminado |
| ◀ | Atrás (←) | Back (←) | `←` | Retrocede una operación (solo dentro del token actual) | Calculando; en la primera operación del token actual |
| ⏭ | Siguiente token (N) | Next token (N) | `N` | Calcula el resto de este token y se detiene en la primera operación del siguiente token | Calculando; la generación ha terminado |

Cada comando se describe en detalle en el capítulo del Depurador (3-2). Estos botones no se muestran en la página Depurador; allí los mismos comandos están en la barra de herramientas del Depurador.

### 1-5. Barra de estado inferior

La banda de la parte inferior de la ventana.

#### Izquierda: versión del código en ejecución

```
v1.0.0 · main · @ 1fe98f2 · 2026-12-09 10:12
```

| Parte | Contenido |
| --- | --- |
| v1.0.0 | La versión de `package.json` |
| main | El nombre de la rama de git |
| @ 1fe98f2 | El ID corto del commit |
| 2026-12-09 10:12 | La fecha y hora de ese commit |

- Descripción emergente: «El código en ejecución: versión · rama de git · commit · fecha del commit» (The code that is running: version · git branch · commit · commit date).
- Si no se puede leer la información de git, «versión desconocida» (version unknown).
- Si la rama o el commit de git cambian mientras el servidor de desarrollo (`npm run dev`) está en marcha, la página se recarga y el texto se actualiza.

#### Centro: últimas acciones

```
🖱 15:42:07 Experimento › «▶ Comparar» ← 15:41:55 Experimento › Máx. de tokens de salida → 12 ← 15:41:40 Experimento › «Bloque 0, cabeza 0»
```

- Las tres últimas acciones, de la más reciente a la más antigua; las dos más antiguas aparecen atenuadas. Cada una muestra la hora (HH:MM:SS), la página en la que se hizo y qué se hizo.
- Se registran: clics en botones, pestañas y enlaces (su nombre visible, o su texto de ayuda si no tienen texto), clics en una vista 3D / lienzo (no los arrastres para girarla), valores cambiados (casillas → activado / desactivado, listas → el elemento elegido, números y deslizadores → el nuevo valor, texto → los caracteres escritos) y teclas de paso (por ejemplo `tecla ←`).
- Si se repite la misma acción, se muestra un contador, por ejemplo `×3`.
- Cuando la banda es estrecha, las acciones más antiguas se recortan primero con «…».
- Texto de ayuda: las 10 últimas acciones.
- Cada acción también se escribe en el registro (categoría `action`), en la página Logs y en el archivo de registro.
- Objetivo: una captura de pantalla indica qué se acaba de hacer, lo que facilita usarla como evidencia.

#### Segunda línea, izquierda: ajustes de la ejecución

Se muestra mientras hay una ejecución. La banda tiene entonces dos líneas: versión y últimas acciones en la primera; estos ajustes y dónde está detenida la ejecución en la segunda.

```
⚙ Máx. tokens de salida 40 · Temperatura 0 · Top-k 40 · Top-p 0.95 · Semilla 42
```

- Los valores con los que se inició la ejecución actual (fijados en Inicio). Cambiar los valores de Inicio después no los cambia hasta que empiece una ejecución nueva.
- Donde existe el ajuste de penalización por repetición, también se muestra.
- Texto de ayuda: «Ajustes con los que se inició esta ejecución (de Inicio)» y los mismos valores.

#### Segunda línea, derecha: dónde está detenida la ejecución

| Estado | Texto (español) | Inglés |
| --- | --- | --- |
| No hay sesión | Nada | — |
| Antes de la ejecución | Listo | Ready |
| Durante la ejecución | `■ Token #3/20 · Bloque 5 · Softmax · op. 53/149` | `■ Token #3/20 · Block 5 · Softmax · op 53/149` |
| Calculando | Lo anterior seguido de « · en ejecución…» | « · running…» |
| Paso automático activado | Lo anterior seguido de « · paso AUTOMÁTICO cada 1 s» | « · AUTO step every 1s» |
| Generación terminada | «Terminado · » seguido del motivo del final | «Finished · » seguido del motivo |

| Parte | Contenido |
| --- | --- |
| ■ | El color del tipo de la operación actual (1-7) |
| Token #3/20 | Número del token que se genera / «Máx. de tokens de salida» de Inicio |
| Bloque 5 | El bloque actual. No se muestra en las operaciones de embedding y de salida |
| Softmax | El nombre de la operación actual (12-2) |
| op. 53/149 | Número de la operación dentro de este token / operaciones por token (149 en GPT-2, 395 en SmolLM2) |

Los textos de los motivos del final están en 12-5. Al pulsar la parte derecha de esta banda se abre la página Depurador. La descripción emergente es «Abrir el Depurador en esta operación» (Open the Debugger at this op).

### 1-6. Teclado

Las páginas en las que funcionan y no funcionan las teclas de paso:

| Páginas en las que funcionan | Páginas en las que no funcionan |
| --- | --- |
| Depurador, Red, 2D, 3D, Pesos, Análisis | Inicio, Experimento, Registros, Ajustes |

| Tecla | Comando |
| --- | --- |
| `→` o `F11` | Entrar |
| `↓` o `F10` | Pasar por encima |
| `↑` o `Shift`+`F11` | Salir |
| `←` | Atrás |
| `N` | Siguiente token |
| `F8` | Continuar (hasta un punto de interrupción) |
| `Esc` | Pausa. Con el paso automático activado, lo detiene |
| `A` | Empieza y detiene el paso automático |

Incluso en esas páginas, las teclas se ignoran:

- cuando el foco está en un campo, un área de texto, un campo numérico o un desplegable
- cuando se pulsan junto con `Ctrl`, `Alt` o `Cmd` (`Meta`)

Las teclas funcionan cuando el foco está en una casilla o un botón.

Con el paso automático activado, cualquier comando de paso distinto de `A` y `Esc` (tecla o botón) detiene el paso automático y después ejecuta ese comando.

### 1-7. Colores

#### Colores de los tipos de operación

| Color | Se aplica a | Ejemplos de operaciones |
| --- | --- | --- |
| Azul | Embedding | Embedding |
| Rojo | Operaciones del lado de la atención | LayerNorm 1 / RMSNorm 1, Proyección Q, K, V, RoPE, Puntuaciones de atención, Softmax, Suma ponderada de valores, Proyección de salida, Suma residual (atención) |
| Amarillo | Operaciones del lado del MLP | LayerNorm 2 / RMSNorm 2, Proyección de subida del MLP / Proyecciones gate y up, GELU / SwiGLU, Proyección de bajada del MLP, Suma residual (MLP) |
| Verde | Operaciones de salida | LayerNorm final / RMSNorm final, Logits, Probabilidades, Muestreo |
| Morado | Partes que GPT-2 no tiene (solo SmolLM2) | Las cajas RMSNorm, RoPE y SwiGLU del diagrama de la red y del minidiagrama |

Estos colores se comparten entre las líneas del árbol del Depurador y la línea de operaciones, el ■ de la barra de estado inferior, el diagrama de la red, el minidiagrama y la barra de operaciones de Filtro.

#### Colores de los valores

| Color | Significado |
| --- | --- |
| Rojo | Valores positivos (más oscuro cuanto mayor) |
| Azul | Valores negativos (más oscuro cuanto mayor es el valor absoluto) |
| Casi negro | Valores cercanos a 0 |
| Degradado de negro a rojo | Valores de 0 a 1 (probabilidades de atención, etc.) |
| Filas grises | Filas reutilizadas de la caché KV (calculadas para un token anterior) |
| Línea horizontal verde | El límite entre las filas reutilizadas y las calculadas esta vez |
| Marco blanco | La celda seleccionada |

#### Colores de las cabezas (GQA de SmolLM2)

Las 9 cabezas de consulta de SmolLM2 se dibujan con el mismo color de marco para cada cabeza de clave/valor que comparten.

| Cabezas de consulta | Cabeza de clave/valor que leen | Color |
| --- | --- | --- |
| H0, H1, H2 | Cabeza K/V 0 | Rojo |
| H3, H4, H5 | Cabeza K/V 1 | Amarillo |
| H6, H7, H8 | Cabeza K/V 2 | Azul |

#### Otros colores y marcas

| Color o marca | Significado |
| --- | --- |
| Amarillo | La consulta (el token actual) en 2D y 3D. En Filtro, el bloque que se está calculando |
| × roja, caja gris, tachado, «OFF» | Una parte desactivada en la página Experimento (factor 0) |
| Un factor (×0.5, ×2, ×−1, etc.) | Una parte cuyo factor se cambió en la página Experimento |
| Marco naranja (toda la ventana) | Paso automático activado |

### 1-8. Parte común: mapa de calor

Una parte que dibuja una matriz de números como celdas de color. Se usa en las páginas Depurador, Pesos y Análisis.

| Acción | Efecto |
| --- | --- |
| Pasar el ratón por una celda | Muestra `[fila, col] = valor` junto al puntero. En las tablas que distinguen las filas de la caché se añade « · cached» (reutilizada) o « · new» (calculada esta vez) |
| Hacer clic en una celda | Selecciona la celda con un marco blanco. El valor de la celda seleccionada aparece en la indicación propia de la página (la Inspección en el Depurador; la barra de herramientas y «Valores alrededor de la selección» en Pesos) |
| Hacer clic en una etiqueta de fila a la izquierda | Selecciona esa fila |

| Regla de dibujo | Contenido |
| --- | --- |
| Rango de color | El percentil 99 de los valores absolutos corresponde al color más oscuro. Los valores mayores se dibujan con el color más oscuro |
| Dibujo reducido | Una matriz con más columnas (o filas) que píxeles de pantalla se dibuja reducida. Cada píxel muestra el valor con mayor valor absoluto de su rango |
| Separadores | Se trazan líneas verticales en los límites entre Q/K/V, entre cabezas, entre gate/up, etc., con encabezados encima (Q · K · V, H0 · H1 …, gate · up, etc.) |
| Números en las celdas | Cuando las celdas son lo bastante grandes, el valor se escribe dentro de cada una |
| Máscara | Las posiciones futuras de las puntuaciones de atención (−∞) no se dibujan (quedan como fondo) |

### 1-9. Parte común: «Dónde estás» (minidiagrama de la red)

Una versión pequeña del diagrama de bloque de la página Red. Su encabezado es «Dónde estás» (Where you are). Se muestra en:

- Depurador: a la derecha del centro
- 2D: al final del panel izquierdo
- 3D (Terraza de atención, Espiral KV): arriba de la columna derecha

#### Disposición

```
Dónde estás                                  Red ↗
[Emb]||||||||||||||||||||||||||||[Out]        ← banda del modelo completo
            bloque 5 de 12                      ← posición actual
 ┣━ [LN]→[QKV]→ [cuadros de cabezas] → [Softmax] → [Out proj]   ← lado de la atención
 ⊕ ←──────────────────────────────────────┘
 ┣━ [LN]→[MLP up]→[GELU]→[MLP down]                    ← lado del MLP
 ⊕ ←────────────────────────────┘
Relleno = op. actual · clic en una caja para ir
```

#### Indicadores

| Parte | Contenido |
| --- | --- |
| Banda superior | «Emb» a la izquierda es el embedding, «Out» a la derecha es la salida (de la normalización final al muestreo), y cada barra vertical entre ellos es un bloque. El bloque actual es una barra blanca alta, los bloques calculados son grises y los no calculados son oscuros. Un bloque con una parte cuyo factor se cambió en la página Experimento tiene un marco rojo |
| Texto bajo la banda | La posición actual: «bloque 5 de 12» (block 5 of 12); «antes del bloque 0 · embedding» (before block 0 · embedding) para el embedding; «tras el último bloque · …» (after the last block · …) con el nombre de la operación actual para la salida |
| Al pasar el ratón por la banda | Esa barra se vuelve alta y amarilla, y el texto bajo la banda cambia a «Bloque 7 · haz clic para ir» (Block 7 · click to go). En un bloque con una parte cambiada, «Bloque 7 · partes desactivadas · haz clic para ir» (· parts off) |
| Diagrama inferior | El interior del bloque actual. La caja de la operación actual está rellena, las calculadas se ven nítidas y las no calculadas, tenues |
| Cuadros de cabezas | Un cuadro pequeño por cabeza. En SmolLM2 se colorean por grupo GQA, con un texto como «9 cabezas · 3 K/V» debajo |
| Caja Softmax | Una caja entre los cuadros de cabezas y la proyección de salida. Se dibuja en color y con marco grueso |
| Cajas moradas en SmolLM2 | RMSNorm, RoPE, SwiGLU |
| Marcas de desactivado y factor | La caja de una parte cuyo factor se cambió en la página Experimento tiene marco punteado |
| Leyenda | «Relleno = op. actual · clic en una caja para ir» (Filled = current op · click a box to jump) |

En la operación de embedding se muestra tenue el diagrama del bloque 0; en las operaciones de salida, el del último bloque.

#### Acciones

| Acción | Efecto |
| --- | --- |
| Hacer clic en una caja del diagrama | Va a esa operación. Si aún no se ha calculado, la ejecución calcula hasta ella y se detiene (los puntos de interrupción del camino no la detienen). Si ya se ha calculado, la ejecución vuelve a esa operación. La descripción emergente tiene la forma «Bloque 5 · Softmax (haz clic para ir)» (en inglés «… (click to go there)») |
| Hacer clic en una barra de la banda | Va a la primera operación de ese bloque |
| Hacer clic en «Emb» | Va a la operación de embedding |
| Hacer clic en «Out» | Va a la operación de normalización final |
| Red ↗ (Network ↗) | Enlace. Abre la página Red |

Mientras se calcula, hacer clic en las cajas y la banda no mueve la ejecución.

### 1-10. Parte común: fichas de tokens

Una parte que muestra cada token en un marco pequeño. Se usa en la vista previa de la tokenización de Inicio, el texto de la parte inferior del Depurador, Análisis, el prompt de Experimento, etc.

```
┌──────┐
│ ␣cat │  ← texto del token
│ 3797 │  ← ID del token (solo donde se muestra)
└──────┘
```

| Símbolo | Significado |
| --- | --- |
| ␣ | Un espacio inicial. `␣cat` y `cat` son tokens distintos |
| ↵ | Un salto de línea |
| � | Parte de un carácter dividido en varios bytes (aparece con caracteres no ASCII) |

Con la plantilla de chat de SmolLM2, las fichas se colorean por rol. A la derecha del encabezado de la fila de fichas aparece una leyenda solo con los roles presentes. Al pasar el ratón por una ficha aparece el nombre del rol como descripción emergente. En Home la leyenda muestra además cuántos tokens tiene cada rol y el total de entrada (ver Home, Vista previa de la tokenización).

| Rol (español) | Inglés | Aspecto |
| --- | --- | --- |
| token especial | special token | Marco morado y fondo violáceo (`<\|im_start\|>`, `<\|im_end\|>`) |
| nombre de rol / salto de línea | role name / line break | Marco punteado y texto gris (`system`, `user`, `assistant` y el salto de línea que los sigue) |
| mensaje de sistema | system message | Fondo grisáceo |
| mensaje del usuario | user message | Fondo azul oscuro |
| respuesta | answer | Fondo verde oscuro |

---

## 2. Inicio (Home)

### 2-1. Propósito e intención

Inicio es el punto de partida de una ejecución. La sesión empieza después de decidir estas cuatro cosas:

1. El modelo (GPT-2 small o SmolLM2-135M-Instruct)
2. La entrada al modelo (el prompt; en SmolLM2 también el formato del prompt y el mensaje de sistema)
3. Cómo se eligen los tokens (Máx. de tokens de salida, Temperatura, Top-k, Top-p, Semilla)
4. Cómo empezar (detenerse en la primera operación, ejecutar hasta un punto de interrupción o generar hasta el final)

La columna derecha muestra las teclas, las diferencias entre los dos modelos, prompts de ejemplo y el recorrido del cálculo de un token.

### 2-2. Cuándo se muestra

Inicio se puede abrir siempre. Es la primera página que se muestra al abrir la aplicación.

| Estado | Qué se muestra |
| --- | --- |
| Cargando el modelo | El progreso en el panel «Modelo». La vista previa de la tokenización muestra «Se muestra cuando el modelo (y su tokenizador) se han cargado.» y «Cómo se produce un token» muestra «Se muestra cuando el modelo se ha cargado.». Los botones de inicio no se pueden pulsar |
| Error al cargar el modelo | Un error en rojo en el panel «Modelo», qué hacer y un botón «Reintentar». Los botones de inicio no se pueden pulsar |
| Cargado, entrada vacía | Un aviso amarillo a la derecha del encabezado «Empezar». Los botones de inicio no se pueden pulsar |
| Cargado, con entrada | Se pueden usar todos los controles |

En Inicio, el indicador de contexto (1-3) muestra la «próxima ejecución»: el uso si se empezara una ejecución con el prompt que se está escribiendo. En Inicio no se muestra «⟲ Vaciar».

### 2-3. Disposición

```
┌────────────── Columna izquierda ───────┐ ┌──────── Columna derecha ─────┐
│ ② Empezar (3 botones, partes cambiadas)│ │ ⑤ Teclado                     │
├────────────────────────────────────────┤ ├─────────────────────────────┤
│ ① Prompt + ④ Ajustes de generación     │ │ ⑥ GPT-2 frente a              │
│    Formato del prompt (SmolLM2)        │ │    SmolLM2-Instruct           │
│    Sistema (SmolLM2, chat)             │ ├─────────────────────────────┤
│    Usuario / cuadro del prompt         │ │ ⑦ Prompts / preguntas de      │
│    Aviso de caracteres no ASCII        │ │    ejemplo                    │
│    Vista previa de la tokenización     │ ├─────────────────────────────┤
│    Nota sobre la plantilla (SmolLM2)   │ │ ⑧ Cómo se produce un token    │
│    Línea del token de parada           │ │                             │
├────────────────────────────────────────┤ └─────────────────────────────┘
│ ⑨ Salida (texto generado, solo lectura)│
├────────────────────────────────────────┤
│ ③ Modelo (2 tarjetas, estado de carga) │
└────────────────────────────────────────┘
```

### 2-4. ① Prompt

#### Encabezado

| Control (etiqueta en español) | Inglés | Tipo | Contenido |
| --- | --- | --- | --- |
| Prompt | Prompt | Solo visualización | Encabezado del panel |
| N tokens | N tokens | Solo visualización | Bajo el encabezado. El número de tokens de la entrada actual. Con la plantilla de chat incluye los tokens especiales y el mensaje de sistema. Se actualiza con cada tecla |

#### Formato del prompt (solo SmolLM2)

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Formato del prompt | Prompt format | Solo visualización | — | Nombre del grupo de botones de opción |
| Plantilla de chat (ChatML) | Chat template (ChatML) | Botón de opción | Elegido | Envuelve la entrada como mensaje de sistema y mensaje del usuario en formato ChatML. Muestra la fila Sistema, el encabezado «Usuario» y la nota sobre la plantilla de chat |
| Texto sin plantilla | Raw text (no template) | Botón de opción | — | Pasa la entrada al modelo tal cual. Bajo el cuadro muestra «Sin la plantilla, este modelo de chat solo continúa tu texto, como GPT-2. Compara la respuesta con el modo Plantilla de chat.» |

- El formato elegido se guarda por modelo (`lsd.chat.<modelo>`).
- Es el mismo valor que el formato del prompt de la página Experimento (capítulo 9). Cambiarlo en cualquiera de las dos páginas cambia las dos.
- En GPT-2 estos botones no se muestran y el formato es siempre texto sin plantilla.

#### Sistema (solo SmolLM2 con la plantilla de chat)

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| ▸ Sistema / ▾ Sistema | ▸ System / ▾ System | Interruptor | Cerrado | Al abrirlo muestra el área de texto del mensaje de sistema. Cerrado, muestra el mensaje de sistema actual en gris en una línea (acortado con «…» si es largo). «(vacío)» ((empty)) si está vacío |
| Cuadro del mensaje de sistema | — | Área de texto | `You are a helpful AI assistant named SmolLM, trained by Hugging Face` | El texto va después de `<\|im_start\|>system`. Se guarda por modelo (`lsd.chat.<modelo>`) |
| Restaurar el mensaje de sistema por defecto | Restore default system message | Botón | — | Restaura el mensaje de sistema por defecto. No se puede pulsar si el texto ya es el de por defecto |

#### Cuadro de entrada

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial | Contenido |
| --- | --- | --- | --- | --- |
| Usuario | User | Solo visualización | — | Encabezado del cuadro, solo con la plantilla de chat |
| Cuadro de entrada (plantilla de chat) | — | Área de texto | Vacío | El mensaje del usuario (la pregunta). Texto de ejemplo «Haz una pregunta en inglés, por ejemplo: What is the capital of France?» (Ask a question in English, for example: …) |
| Cuadro de entrada (texto sin plantilla) | — | Área de texto | Vacío | El comienzo de un texto. Texto de ejemplo «Escribe el comienzo de un texto en inglés, por ejemplo: The cat sat on the mat. It was» (Type the start of a text in English, for example: …) |

- Arrastrando la esquina inferior derecha del cuadro se cambia su altura. La corrección ortográfica está desactivada.
- Hay un único texto de entrada para todos los modelos; se conserva al cambiar de modelo. Se guarda en el navegador (`lsd.text`).
- Es el mismo valor que el cuadro del prompt de la página Experimento (capítulo 9).

#### Aviso de caracteres no ASCII

Si la entrada (con la plantilla de chat, incluido el mensaje de sistema) contiene caracteres no ASCII, se muestra un aviso amarillo bajo el cuadro:

> ⚠ Hay caracteres que no son ASCII: 日 本 語. El modelo se entrenó sobre todo con texto en inglés, así que se dividen en tokens de bytes (se ven como �) y la salida probablemente no tendrá sentido. Para mejores resultados, usa inglés sin acentos (ASCII).

- Se listan hasta 12 caracteres distintos encontrados. Si hay más, se añade «…».
- Se puede empezar una ejecución aunque se muestre el aviso.

#### Vista previa de la tokenización

| Control (etiqueta en español) | Inglés | Tipo | Contenido |
| --- | --- | --- | --- |
| Vista previa de la tokenización | Tokenization preview | Solo visualización | Encabezado |
| Leyenda de roles | — | Solo visualización | Con la plantilla de chat, una leyenda de los colores de los roles a la derecha del encabezado (1-10). Cada rol muestra su número de tokens, p. ej. `token especial 5 · nombre de rol / salto de línea 9 · mensaje de sistema 16 · mensaje del usuario 7`. Al pasar el ratón: "rol: N tokens". En una pantalla estrecha (600 px o menos) la leyenda pasa debajo del encabezado |
| total de entrada N | input total N | Solo visualización | El número de tokens que el modelo lee como entrada: la suma de los números por rol. Con texto sin plantilla (y con GPT-2) solo se muestra este total. La respuesta generada no se cuenta. Sigue al instante cada cambio del prompt, del mensaje de sistema y del formato |
| ␣ = espacio inicial · ↵ = salto de línea | ␣ = leading space · ↵ = line break | Solo visualización | Explica los símbolos |
| Fila de fichas de tokens | — | Solo visualización | La secuencia de tokens que lee el modelo, con el ID del token bajo cada ficha. Se actualiza con cada tecla. Se desplaza en vertical si ocupa más de unas 10 filas |

Antes de cargar el modelo muestra «Se muestra cuando el modelo (y su tokenizador) se han cargado.» (Shown when the model (and its tokenizer) has loaded.).

#### Nota sobre la plantilla de chat (solo SmolLM2 con la plantilla de chat)

Bajo la vista previa, un recuadro titulado «¿Qué es una plantilla de chat?» (What is a chat template?) explica estos cuatro puntos:

- El modelo ve un único texto en el que unos tokens especiales indican quién habla.
- `<|im_start|>` y un nombre de rol abren un mensaje, y `<|im_end|>` lo cierra.
- El prompt termina justo después de `<|im_start|>assistant↵`, así que la continuación es una respuesta.
- Cuando termina la respuesta, el modelo escribe `<|im_end|>` y la generación se detiene.

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| ▸ Mostrar el texto que lee el modelo | ▸ Show the text the model reads | Interruptor (plegable) | Cerrado | Al abrirlo muestra todo el texto ya envuelto en la plantilla, con letra monoespaciada |

Ejemplo del texto mostrado:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant

```

### 2-4b. ⑨ Salida

Un cuadro de solo lectura bajo el prompt, del mismo tamaño que el cuadro del prompt (se puede arrastrar para agrandarlo), que muestra el texto que ha generado la ejecución actual. Es gris y con borde discontinuo para no confundirlo con un cuadro de entrada. No se puede editar, pero el texto se puede seleccionar y copiar.

| Control (etiqueta) | Tipo | Contenido |
| --- | --- | --- |
| Salida | Solo visualización | Título del panel |
| N tokens · generando… / en pausa / terminado | Solo visualización | A la derecha del título, solo cuando hay una ejecución. El número de tokens generados y el estado de la ejecución: generando… mientras se calculan operaciones, en pausa mientras la ejecución está detenida en una operación (paso a paso o punto de interrupción), terminado cuando la ejecución ha acabado |
| Cuadro de salida | Solo visualización (cuadro de texto de solo lectura) | Los tokens generados convertidos en texto, sin tokens especiales (en una ejecución de chat, solo la respuesta del modelo; sin `<|im_end|>`). Se actualiza tras cada token nuevo, también mientras otra página está abierta. Antes de la primera ejecución muestra la pista «El texto que genera el modelo aparece aquí cuando pulsas uno de los botones de inicio de arriba.». Sigue mostrando la ejecución actual aunque se cambie el prompt de arriba; tras Reset (1-3) o un cambio de modelo vuelve a estar vacío. También muestra las ejecuciones empezadas en la página Experimento («Abrir en el Depurador») |
| Quitar saltos de línea | Casilla (en la fila del título) | Por defecto: Desactivada (o el estado guardado, se conserva al recargar). Muestra la respuesta como un solo párrafo: cada salto de línea pasa a ser un espacio, los espacios seguidos se reducen a uno y no queda nada al principio ni al final; desaparecen las marcas ↵ y la nota bajo el cuadro lo indica. Al copiar se copia lo que se ve. Solo en pantalla: los tokens de la ejecución y el Depurador no cambian |
| ↓ Lo último | Botón (en la fila del título, a la izquierda del número de tokens) | Mientras se genera texto, el cuadro se desplaza solo para que el texto más nuevo siga a la vista, siempre que esté desplazado hasta el final. Al subir para leer texto anterior deja de seguirlo y aparece este botón; con él (o volviendo al final) va al final y sigue de nuevo |
| Solo lectura. En una ejecución de chat … | Solo visualización | Nota bajo el cuadro |
| ↵ = salto de línea (no se incluye al copiar). | Solo visualización | Tras la nota. Cada salto de línea de la respuesta se muestra con una marca ↵ delante, como en la vista previa de la tokenización, así que se ve incluso al principio (GPT-2 suele seguir una pregunta con una línea nueva). Al copiar del cuadro no se incluyen las marcas |

### 2-5. ② Empezar

#### Encabezado y aviso

| Control (etiqueta en español) | Inglés | Tipo | Contenido |
| --- | --- | --- | --- |
| Empezar | Start | Solo visualización | Encabezado |
| Primero escribe una pregunta en el cuadro Usuario de abajo | Type a question in the User box below first | Solo visualización (amarillo) | Con la plantilla de chat, si la entrada está vacía |
| Primero escribe un prompt abajo | Type a prompt below first | Solo visualización (amarillo) | Con texto sin plantilla, si la entrada está vacía |

#### Botones de inicio

Cada uno de los tres botones crea una sesión nueva y abre la página Depurador. La sesión anterior se descarta. Los puntos de interrupción pasan a la sesión nueva. Los factores definidos en la pestaña «Desactivar o escalar partes» de la página Experimento se aplican a la sesión nueva.

| Botón (español) | Inglés | Color | Texto al pasar el ratón (español) | Efecto |
| --- | --- | --- | --- | --- |
| ▶ Paso a paso desde el inicio | ▶ Step from the start | Rojo | Se detiene en la primera operación (embedding). Avanza una operación cada vez. | Calcula la primera operación (embedding) y se detiene |
| ⏩ Ejecutar hasta un punto de interrupción | ⏩ Run to breakpoint | Azul | Se ejecuta hasta un punto de interrupción (N definidos) o hasta el final. Los puntos de interrupción se ponen en el árbol del Depurador. | Se ejecuta hasta el primer punto de interrupción o hasta el final de la generación. «(N definidos)» solo aparece si hay al menos un punto de interrupción |
| ⏭ Generar todo | ⏭ Generate all | Verde | Genera todos los tokens sin detenerse. Después puedes revisar las operaciones del último token. | Ignora los puntos de interrupción y se ejecuta hasta el final de la generación |

Los botones muestran solo el icono y el título, en una fila compacta; la explicación aparece al pasar el ratón. En una ventana estrecha se apilan, uno por línea.

Los textos en inglés son, por orden, «Stops at the first op (embedding). Step through one op at a time.», «Runs until a breakpoint (N set) or the end. Set breakpoints in the Debugger tree.» y «Generates every token without stopping. Inspect the last token's ops afterwards.».

Desactivados cuando: la entrada está vacía, el modelo se está cargando o el modelo no se pudo cargar.

#### Partes desactivadas o cambiadas (solo si se cambió el factor de alguna parte en la página Experimento)

Bajo los botones de inicio se muestra esta línea:

```
[Partes desactivadas: cabezas 9.6, 9.9, 10.0]  Las ejecuciones iniciadas aquí las usan. [Editar en Experimento] [Volver a activar todo]
```

| Control (etiqueta en español) | Inglés | Tipo | Contenido y efecto |
| --- | --- | --- | --- |
| Partes desactivadas: … | Parts switched off: … | Solo visualización (etiqueta roja) | Cuando todas las partes cambiadas tienen factor 0 (desactivadas) |
| Partes cambiadas: … | Parts changed: … | Solo visualización (etiqueta roja) | Cuando al menos una parte tiene un factor distinto de 0 |
| Las ejecuciones iniciadas aquí las usan. | Runs started here use them. | Solo visualización | — |
| Editar en Experimento | Edit in Experiment | Botón | Abre la página Experimento |
| Volver a activar todo | Switch all back on | Botón | Devuelve el factor de todas las partes a 1 (sin cambios). Igual que el botón del mismo nombre de la página Experimento. La línea desaparece |

Formato de la lista de la etiqueta:

- Los tipos de parte se separan con « · », en el orden cabezas, atención, MLP.
- Una cabeza se escribe «bloque.cabeza» (ejemplo: `9.6`). Una cabeza con factor 0 no lleva factor; las demás llevan su factor detrás (ejemplo: `9.6 ×0.5`).
- La salida de atención completa se escribe «atención del bloque 5», y el MLP «MLP del bloque 5 ×2» («de los bloques» si son varios). En inglés, «attention of block 5» y «MLP of block 5 ×2».
- Si un tipo tiene más de 6 elementos, se añade «… (total)» después de 6.
- Los factores se escriben «×0.5», «×2», «×−1» (el signo menos es «−»).

### 2-6. ③ Modelo

#### Encabezado

| Control (etiqueta en español) | Inglés | Tipo | Contenido |
| --- | --- | --- | --- |
| Modelo | Model | Solo visualización | Encabezado |
| haz clic para cambiar · se descarta la ejecución actual | click to switch · the current run is discarded | Solo visualización | A la derecha del encabezado |

#### Tarjetas de modelo

| Elemento (español) | Inglés | GPT-2 small | SmolLM2-135M-Instruct |
| --- | --- | --- | --- |
| (autor y año) | — | 2019 · OpenAI | 2024 · Hugging Face |
| parámetros | params | 124.4M | 134.5M |
| bloques | blocks | 12 · 768 dimensiones | 30 · 576 dimensiones |
| cabezas | heads | 12 (Q = K = V) | 9 Q / 3 KV (GQA) |
| vocabulario | vocab | 50,257 | 49,152 |
| descarga | download | 548 MB (F32) | 269 MB (BF16) |

| Acción | Efecto |
| --- | --- |
| Pulsar una tarjeta (tipo: botón) | Empieza a cargar ese modelo. La sesión actual se descarta y se borran los puntos de interrupción. El modelo anterior se libera de la memoria. El modelo elegido se guarda en `lsd.model` y se carga la próxima vez |

- La tarjeta del modelo elegido tiene un marco brillante. La tarjeta de un modelo que se está cargando no se puede pulsar.
- Al cambiar de modelo, el formato del prompt, el mensaje de sistema, los ajustes de generación y los ajustes de la página Experimento pasan a los valores guardados para el nuevo modelo. El texto del cuadro de entrada no cambia.
- F32 guarda cada número en 4 bytes y BF16 en 2 bytes. Dentro de la aplicación los dos se convierten a F32 para calcular.

#### Estado de la carga

| Estado | Texto (español) | Inglés |
| --- | --- | --- |
| Cargando | Una línea como «Descargando de Hugging Face · 120 MB de 548 MB» y una barra de progreso. Debajo, «La primera vez que se inicia GPT-2 small se descargan unos 548 MB una sola vez; después se leen de la caché del navegador.» | «Downloading from Hugging Face · 120 MB of 548 MB» |
| Terminado | «GPT-2 small cargado desde **archivo local (public/models)** · 148 tensores de parámetros · 124,439,808 parámetros» | «GPT-2 small loaded from local file (public/models) · 148 parameter tensors · 124,439,808 parameters» |
| Error | «No se pudo cargar el modelo: (motivo)» en rojo, qué hacer y un botón «Reintentar» | «Could not load the model: …», «Retry» |

- El comienzo de la línea de carga depende del origen: «Leyendo el archivo local», «Leyendo la caché del navegador» o «Descargando de Hugging Face».
- Los orígenes se prueban en este orden: archivo local (`public/models/<modelo>/`), caché del navegador, Hugging Face (11-3).
- Hay 148 tensores de parámetros en GPT-2 y 272 en SmolLM2.
- El texto sobre qué hacer tras un error depende de cómo se ejecuta la aplicación:
  - Con `npm start`: «Ejecuta `npm run download-model` para guardar los archivos en `public/models/gpt2/`, o elige un archivo `model.safetensors` local.» (En SmolLM2 el comando es `npm run download-model -- smollm2-135m-instruct` y la carpeta `public/models/smollm2-135m-instruct/`.)
  - En otro caso (como la copia publicada): «Los pesos se descargan de Hugging Face (huggingface.co). Revisa tu conexión a internet y pulsa Reintentar, o elige un archivo `model.safetensors` local.»

| Control (etiqueta en español) | Inglés | Tipo | Efecto |
| --- | --- | --- | --- |
| Reintentar | Retry | Botón | Solo tras un error. Vuelve a cargar el mismo modelo, probando los orígenes en el mismo orden |
| Cargar .safetensors local… | Load local .safetensors… | Botón | Abre un selector de archivos (solo muestra `.safetensors`). Carga el archivo elegido y decide por los nombres de los pesos si tiene formato GPT-2 o SmolLM2 (Llama). En formato SmolLM2, `config.json` y `tokenizer.json` se leen de SmolLM2-135M-Instruct. El origen pasa a ser «archivo elegido en Inicio». La sesión actual se descarta |
| Borrar la caché del navegador | Clear browser cache | Botón | Borra todos los archivos de modelo guardados en la caché del navegador. El modelo cargado sigue en memoria |

#### Comprobación de seguridad de los archivos del modelo

Cada archivo se comprueba cada vez que se lee, antes de usar sus valores. Con GPT-2 esto añadió unos 0,6 segundos en nuestra medición; depende del equipo.

| Comprobación | Qué busca |
| --- | --- |
| Origen | Las descargas vienen de una versión fija de Hugging Face, no de la más reciente |
| Huella | El SHA-256 del archivo debe ser igual al del archivo publicado |
| Estructura | Sin datos ocultos, de más o de menos, y solo los pesos propios de ese tipo de modelo |
| Números | Sin NaN ni infinitos (se omite si la huella coincide) |

El resultado es una marca en la tarjeta del modelo. Los detalles están en la página Ajustes (11-6).

| Marca | Significado | Qué ocurre |
| --- | --- | --- |
| ✓ Verificado (Verified) | Todos los archivos son los publicados | El modelo se carga como siempre |
| ! No registrado (Unregistered) | El archivo está bien formado, pero no se puede saber quién lo hizo | Con un archivo que elegiste, primero pregunta «¿Usar (nombre del archivo)?». «Usarlo de todos modos» (Use it anyway) lo carga. «Cancelar» (Cancel, o Esc) no carga nada, y un botón ofrece el modelo publicado |
| × Bloqueado (Blocked) | El archivo no pasó una comprobación | La carga se detiene. Un recuadro rojo da el motivo y cómo reemplazar el archivo |

- El botón del recuadro rojo depende de dónde estaba el archivo: «Borrar y cargar de nuevo» (Delete and load again) para la caché del navegador (pregunta antes de descargar), y «Reintentar» (Retry) para un archivo de `public/models`, después de ejecutar la orden `npm run download-model` con `--replace` que se muestra.
- Un archivo elegido por ti que queda bloqueado nunca se usa. La marca no aparece en la tarjeta, porque el modelo publicado no tiene ningún problema.
- La huella solo se puede calcular en localhost o HTTPS. En otros casos, los archivos cuentan como no registrados.
- «Verificado» significa que el archivo es el que publicó su autor. No juzga lo que escribe el modelo.

### 2-7. ④ Ajustes de generación

Seis campos numéricos y un botón, en una fila a la derecha del encabezado «Prompt» (en una ventana estrecha pasan a más líneas, bajo el encabezado). Estos ajustes solo afectan a las operaciones «Probabilidades» y «Muestreo» del final del cálculo. El cálculo hasta los logits no cambia.

| Control (etiqueta en español) | Inglés | Tipo | Rango | Valor inicial en GPT-2 | Valor inicial en SmolLM2 | Significado |
| --- | --- | --- | --- | --- | --- | --- |
| Máx. de tokens de salida | Max output tokens | Campo numérico (entero) | 1 a (límite de contexto − tokens del prompt) | 20 | 128 | El máximo de tokens a generar |
| Temperatura | Temperature | Campo numérico | 0 – 3 | 0.8 | 0.2 | El valor por el que se dividen los logits. 0 es voraz (siempre el token más probable) |
| Top-k (0 = desactivado) | Top-k (0 = off) | Campo numérico (entero) | 0 – tamaño del vocabulario | 40 | 40 | Cuántos candidatos se conservan, empezando por el más probable. 0 significa sin límite |
| Top-p | Top-p | Campo numérico | 0 – 1 | 0.95 | 0.9 | Conserva candidatos desde arriba hasta que sus probabilidades suman p. 0 y 1 significan sin límite |
| Penalización por repetición | Repetition penalty | Campo numérico | 0.5 – 2 | 1 | 1 | Hace menos probables (más de 1) o más probables (menos de 1) los tokens que ya están en el texto. 1 significa desactivada |
| Semilla | Seed | Campo numérico (entero) | 0 – 4,294,967,295 | 42 | 42 | Semilla de los números aleatorios del muestreo |

#### Indicaciones de rango bajo los campos

| Campo | Texto (español) | Inglés |
| --- | --- | --- |
| Máx. de tokens de salida | «hasta 1,015». Debajo, un pequeño enlace «Usar el máximo» que pone el máximo (no aparece si ya tiene el máximo o si se muestra el aviso de abajo). Si el prompt ya llena el contexto, «hasta 0» y sin enlace: no se puede generar nada | «up to 1,015», «Use the maximum» |
| Temperatura | 0 – 3 | 0 – 3 |
| Top-k | «0 – 50,257», «(vocabulario)» | «0 – 50,257», «(vocabulary)» |
| Top-p | 0 – 1 | 0 – 1 |
| Penalización por repetición | «0.5 – 2 ·», «1 = desactivada», «(más de 1: menos repeticiones)» | «0.5 – 2 ·», «1 = off», «(above 1: fewer repeats)» |
| Semilla | 0 – 4,294,967,295 | Igual |

Al pasar el ratón por el campo o la indicación de Máx. de tokens de salida se muestra «Hasta 1,015: contexto 1,024 − prompt 9 tokens» (Up to 1,015: context 1,024 − prompt 9 tokens).

#### Corrección de valores

| Entrada | Tratamiento |
| --- | --- |
| Un valor mayor que el máximo | Se sustituye por el máximo mientras se escribe |
| Un campo vacío | Se trata como 0 mientras se escribe y se sustituye por el mínimo al salir del campo |
| Un decimal en un campo entero | Se redondea a entero |
| Un valor que queda fuera de rango por un valor guardado o un cambio del prompt | Se devuelve al rango |

#### Botón e indicación

| Control (etiqueta en español) | Inglés | Tipo | Contenido y efecto |
| --- | --- | --- | --- |
| ↺ Por defecto | ↺ Defaults | Botón pequeño al final de la fila | Devuelve los seis campos a los valores iniciales del modelo. Al pasar el ratón muestra «Restaurar los valores por defecto de GPT-2 small» (en SmolLM2, «Restaurar los valores por defecto de SmolLM2-135M-Instruct»). No se puede pulsar si ya los tienen |
| Se detiene antes en `<\|endoftext\|>` | Stops early at `<\|endoftext\|>` | Solo visualización | Al final del panel Prompt, bajo la vista previa de la tokenización. El token que detiene la generación. En SmolLM2, «`<\|im_end\|>` o `<\|endoftext\|>`» |

#### Aviso de límite de salida bajo

Cuando el máx. de tokens de salida está por debajo del valor por defecto del modelo (GPT-2 20, SmolLM2 128) y aún se puede subir, la etiqueta, el campo y la indicación se ponen en rojo, y aparece un recuadro rojo bajo la fila de ajustes, encima del cuadro de entrada:

> El máx. de tokens de salida (1) está por debajo del valor por defecto de GPT-2 small (20). La respuesta se detendrá tras 1 token, quizá a mitad de frase.
> Volver al valor por defecto (20) · Poner el máximo (1,015)

| Control (etiqueta en español) | Inglés | Tipo | Efecto |
| --- | --- | --- | --- |
| Volver al valor por defecto (20) | Back to the default (20) | Botón tipo enlace | Pone el valor por defecto del modelo (o el máximo, si el prompt deja menos sitio). El aviso desaparece |
| Poner el máximo (1,015) | Set it to the maximum (1,015) | Botón tipo enlace | Pone el máx. de tokens de salida en el máximo. El aviso desaparece |

- Se comprueba con cada tecla y cada vez que cambia el prompt. Detecta un límite que un prompt largo bajó antes (hasta 1) y que no se volvió a subir.
- No hay aviso si el valor es el de por defecto o más, ni si ya es el máximo (un prompt largo no deja sitio para más).
- Es solo un aviso: los botones de inicio siguen funcionando.

- Los seis valores se guardan por modelo (`lsd.settings.<modelo>`).
- La comparación y el steering de la página Experimento usan la Temperatura, el Top-k, el Top-p y la Semilla de aquí (capítulo 9; la temperatura se puede sustituir con «Temperatura 0» en la página Experimento). Allí, el máximo de tokens de salida es un valor aparte.

### 2-8. ⑤ Teclado

Encabezado «Teclado» (Keyboard). Cuatro líneas con las teclas. No se puede manejar nada.

| Línea | Texto (español) | Inglés |
| --- | --- | --- |
| 1 | → / F11 entrar · ↓ / F10 pasar por encima | → / F11 step into · ↓ / F10 step over |
| 2 | ↑ / Shift+F11 salir · ← atrás | ↑ / Shift+F11 step out · ← back |
| 3 | F8 continuar · Esc pausa · N siguiente token | F8 continue · Esc pause · N next token |
| 4 | A paso automático (Entrar cada 1 s) | A auto step (Step into every 1s) |

Las teclas de paso no funcionan en Inicio (1-6).

### 2-9. ⑥ GPT-2 frente a SmolLM2-Instruct

Encabezado «GPT-2 frente a SmolLM2-Instruct» (GPT-2 vs SmolLM2-Instruct), con «mira cada parte en Red» (see each part on Network) a su derecha. Una tabla de 7 filas y 3 columnas. La columna del modelo elegido se ve resaltada. No se puede manejar nada.

| Elemento | GPT-2 small | SmolLM2-135M-Instruct |
| --- | --- | --- |
| Entrenamiento | continúa cualquier texto | entrenado además con chats: responde preguntas |
| Posición | se suma el vector wpe al embedding | RoPE: Q y K se rotan según la posición |
| Normalización | LayerNorm (γ y β) | RMSNorm (solo γ) |
| Atención | 12 cabezas, cada una con sus propias K, V | 9 cabezas de consulta comparten 3 cabezas K/V (GQA) |
| MLP | 768 → 3072 → GELU → 768 | gate, up → SiLU(gate) × up → down |
| Sesgos | en todas las capas | ninguno |
| Números | "2024" puede ser un solo token | cada dígito es su propio token |

### 2-10. ⑦ Prompts de ejemplo / Preguntas de ejemplo

Seis botones con textos de ejemplo. Al pulsar uno, el contenido del cuadro de entrada se sustituye por ese texto (tipo: botón).

| Modelo | Encabezado (español / inglés) | A la derecha del encabezado |
| --- | --- | --- |
| GPT-2 | Prompts de ejemplo / Sample prompts | el modelo continúa el texto / the model continues the text |
| SmolLM2 | Preguntas de ejemplo / Sample questions | el modelo responde / the model answers |

Ejemplos de GPT-2:

1. `The cat sat on the mat. It was`
2. `Once upon a time, there was a`
3. `The capital of France is`
4. `1, 2, 3, 4, 5,`
5. `def fibonacci(n):`
6. `When Mary and John went to the store, John gave a drink to`

Ejemplos de SmolLM2:

1. `What is the capital of France?`
2. `Explain photosynthesis in one sentence.`
3. `Write a short poem about the sea.`
4. `What is 12 + 7?`
5. `Give me three tips for studying for an exam.`
6. `Translate "good morning" into French.`

En SmolLM2, bajo los ejemplos se muestra «Un modelo de 135M parámetros es diminuto: a menudo se equivoca en datos y en aritmética. Ver cómo llega a una respuesta equivocada también es parte de la lección.».

### 2-11. ⑧ Cómo se produce un token

Encabezado «Cómo se produce un token» (How one token is produced), con el número de operaciones por token («149 operaciones» / «395 operaciones») a su derecha. Cuatro líneas de explicación; no se puede manejar nada. La parte en negrita de cada línea va en el color del tipo de operación (1-7).

| Línea | Texto (español, GPT-2) | Qué cambia en SmolLM2 |
| --- | --- | --- |
| 1 (azul) | Embedding: id del token → 768 números | 576 números |
| 2 (rojo) | Atención × 12 bloques: los tokens leen de los tokens anteriores | × 30 bloques, y « (posiciones mediante RoPE)» al final |
| 3 (amarillo) | MLP × 12 bloques: cada token se procesa por separado | × 30 bloques, y « (SwiGLU)» al final |
| 4 (verde) | Logits → muestreo: puntúa los 50,257 tokens y elige uno | 49,152 tokens |

El número de operaciones es: embedding 1 + operaciones por bloque × bloques + salida 4 (normalización final, logits, probabilidades, muestreo). En GPT-2 es 1 + 12 × 12 + 4 = 149, y en SmolLM2 1 + 13 × 30 + 4 = 395 (12-2).

### 2-12. Valores que guarda Inicio

| Valor | Clave | Alcance |
| --- | --- | --- |
| El modelo elegido | `lsd.model` | Uno |
| El texto del cuadro de entrada | `lsd.text` | Común a todos los modelos (y a la página Experimento) |
| El formato del prompt y el mensaje de sistema | `lsd.chat.<modelo>` | Por modelo (solo SmolLM2) |
| Los cinco ajustes de generación | `lsd.settings.<modelo>` | Por modelo |

La sesión (tokens generados, posición en la que está detenida, puntos de interrupción) no se guarda.

---

## 3. Depurador (Debugger)

### 3-1. Propósito e intención

El Depurador ejecuta, una operación cada vez, el cálculo con el que el modelo produce un token (149 operaciones en GPT-2, 395 en SmolLM2) y, para la operación en la que está detenido, muestra a la vez:

- la posición dentro de todo el cálculo (el árbol de la izquierda, la línea de operaciones de abajo, el minidiagrama de la red)
- qué es la operación (nombre, fórmula, explicación)
- la salida de la operación (mapa de calor, gráfico de barras, tabla de candidatos) y sus valores individuales (Inspección)
- los pesos que usó la operación (enlaces a la página Pesos)
- los candidatos al siguiente token y sus probabilidades

### 3-2. Cuándo se muestra

| Estado | Qué se muestra |
| --- | --- |
| Modelo sin cargar | No se puede abrir, porque la pestaña no se puede pulsar |
| No hay sesión | Encabezado «Todavía no hay sesión» (No session yet), texto «Escribe un prompt en la página Inicio y pulsa «Paso a paso desde el inicio».» (Enter a prompt on the Home page and press “Step from the start”.) y un botón «Ir a Inicio» (Go to Home) que abre Inicio |
| Hay sesión pero aún no se ha calculado ninguna operación | «Pulsa Entrar para empezar.» (Press Step into to start.) en el centro |
| Hay sesión | La disposición de abajo |

### 3-3. Disposición

```
┌─Barra de herramientas: botones de paso | etiquetas de desactivado, cambio y dirección | posición actual ─┐
├───────────────┬─────────────────────────────────────────┬──────────────────────┤
│ ① Red (pila de │ ② Operación actual                         │ ③ Inspección          │
│   llamadas)     │   Fila de título (nombre, bloque, forma,  │   Estadísticas        │
│   Embedding     │   tiempo, pesos)                          │   seleccionado        │
│ ▾ Bloque 0      │   Fila de fórmula                         │   Valores de la fila  │
│     LayerNorm 1 │   Notas (caché, desactivado, dirección)   │   (64 cada vez)       │
│     …           │ ┌─────────────────────────┬────────────┐ │   pesos usados        │
│ ▸ Bloque 1      │ │ Cuerpo (mapa de calor,    │ Dónde estás │ │   (valores más      │
│   …             │ │ barras, tabla)            │ (minidiagrama)│ │   grandes)         │
│   LN final …    │ │ Dimensiones más grandes   │ Qué ocurre  │ │                      │
│ Detener en la   │ │                           │ aquí        │ │                      │
│ operación en    │ └─────────────────────────┴────────────┘ │                      │
│ todos los bloques├─────────────────────────────────────────┼──────────────────────┤
│                 │ ④ Texto: fichas · respuesta hasta ahora · línea de operaciones │ ⑤ Candidatos │
└───────────────┴─────────────────────────────────────────┴──────────────────────┘
```

En esta página no se muestran los botones de paso de la barra de estado de depuración (la barra de herramientas tiene los mismos comandos).

### 3-4. Barra de herramientas

#### Botones de paso

| Botón (español) | Inglés | Tecla | Efecto | Desactivado cuando |
| --- | --- | --- | --- | --- |
| ▶ Continuar | ▶ Continue | `F8` | Se ejecuta hasta el siguiente punto de interrupción o hasta el final de la generación. Mientras calcula se convierte en «❚❚ Pausa» | La generación ha terminado y la ejecución está al final de su registro |
| ❚❚ Pausa | ❚❚ Pause | `Esc` | Detiene el cálculo en el siguiente límite entre operaciones | — |
| ⤵ Entrar | ⤵ Step into | `→`, `F11` | Avanza una operación | Calculando; la generación ha terminado y está al final del registro |
| ⤼ Pasar por encima | ⤼ Step over | `↓`, `F10` | Dentro de un bloque, se ejecuta hasta la primera operación después de ese bloque. Fuera de un bloque (embedding y operaciones de salida), avanza una operación | Igual que arriba |
| ⤴ Salir | ⤴ Step out | `↑`, `Shift`+`F11` | Se ejecuta hasta la operación de muestreo de este token. Si ya está en el muestreo, hasta el muestreo del siguiente token | Igual que arriba |
| ◀ Atrás | ◀ Back | `←` | Muestra el resultado de la operación anterior. Solo dentro del token actual | Calculando; en la primera operación del token actual |
| ⏭ Siguiente token | ⏭ Next token | `N` | Calcula el resto de este token y se detiene en la primera operación (embedding) del siguiente | Calculando; la generación ha terminado |
| ⏩ Ejecutar hasta el final | ⏩ Run to end | Ninguna | Ignora los puntos de interrupción y se ejecuta hasta el final de la generación | Calculando; la generación ha terminado |
| ⟳ Paso automático (1 s) | ⟳ Auto step (1s) | `A` | Pulsa Entrar una vez por segundo. Descripción emergente «Pulsa Entrar cada segundo hasta que lo detengas, se llegue a un punto de interrupción o termine la ejecución». Mientras está activo se convierte en «■ Detener auto» (■ Stop auto) | La generación ha terminado y la ejecución está al final de su registro |
| ⟲ Nueva ejecución | ⟲ New run | Ninguna | Abre Inicio. La sesión actual se conserva hasta que se empiece una ejecución nueva en Inicio | — |

#### Reglas de los pasos

| Regla | Contenido |
| --- | --- |
| Comandos que se detienen en los puntos de interrupción | Continuar, Pasar por encima, Salir, Siguiente token, el paso automático y «Ejecutar hasta un punto de interrupción» de Inicio |
| Comandos que ignoran los puntos de interrupción | Ejecutar hasta el final, «Generar todo» de Inicio, y moverse haciendo clic en el árbol, la línea de operaciones o el minidiagrama |
| Atrás | Solo retrocede por el registro de las operaciones del token actual. Al pasar al siguiente token, el registro de las operaciones del token anterior se descarta (la caché KV y los pesos de atención se conservan) |
| Entrar después de retroceder | Vuelve a mostrar los resultados registrados. Al llegar al final del registro, calcula operaciones nuevas |
| Qué detiene el paso automático | Llegar a un punto de interrupción, llegar al final de la generación, pulsar `A` o `Esc`, o cualquier otro comando de paso (que luego se ejecuta) |

#### Etiquetas

| Etiqueta (español) | Inglés | Se muestra cuando | Descripción emergente |
| --- | --- | --- | --- |
| Desactivado: cabezas 9.6, 9.9, 10.0 | Switched off: heads 9.6, 9.9, 10.0 | Se aplican a la ejecución los factores de la página Experimento y todos son 0 | Partes desactivadas en esta ejecución (página Experimento) |
| Cambiado: cabezas 9.6 ×0.5 · MLP del bloque 5 ×2 | Changed: heads 9.6 ×0.5 · MLP of block 5 ×2 | Al menos una parte tiene un factor distinto de 0 | Igual que arriba |
| Dirección: “Love” − “Hate” ×1 en el bloque 6 | Steering: “Love” − “Hate” ×1 at block 6 | La ejecución se inició con «Abrir en el Depurador» en la pestaña de steering de la página Experimento | En esta ejecución se suma una dirección al flujo residual (página Experimento, pestaña de dirección) |

- La lista de una etiqueta tiene el mismo formato que en Inicio (2-5), salvo que se acorta después de 4 elementos de un tipo.
- En la etiqueta de dirección, «“Love” − “Hate”» son los textos de la dirección A y la dirección B. Si B está vacía, se escribe «“␣…”». «×1» es la intensidad elegida (los valores negativos como «×−1»).

#### Posición actual

Se muestra en el extremo derecho de la barra de herramientas.

| Estado | Texto (español) | Inglés |
| --- | --- | --- |
| Normal | Token #3 de 20 · Bloque 5 · Op. 53 / 149 | Token #3 of 20 · Block 5 · Op 53 / 149 |
| Calculando | «En ejecución…» al principio | Running… |
| Generación terminada | «Terminado» y el motivo al principio | Finished |

El «de 20» es el máximo de tokens de salida de esta ejecución. El bloque no se muestra en las operaciones fuera de un bloque.

### 3-5. ① Izquierda: Red (pila de llamadas)

Encabezado «Red (pila de llamadas)» (Network (call stack)), con «● = punto de interrupción» (● = breakpoint) a su derecha.

#### Orden de las filas del árbol

1. Embedding
2. Bloque 0 a Bloque 11 (29 en SmolLM2). Cada bloque contiene sus operaciones (12 en GPT-2, 13 en SmolLM2)
3. LayerNorm final (RMSNorm final en SmolLM2), Logits, Probabilidades, Muestreo

Los nombres de las operaciones están en 12-2.

#### Marcas de las filas

| Marca | Significado |
| --- | --- |
| Círculo en el extremo izquierdo | Punto de interrupción. Al pulsarlo se pone (se enciende en rojo) o se quita. Descripción emergente «Poner o quitar punto de interrupción» (Toggle breakpoint) |
| ▶ (rojo) | La operación en la que está detenida la ejecución |
| ✓ | Una operación calculada para este token, o un bloque calculado |
| ▸ / ▾ | Un bloque cerrado / un bloque abierto |
| Línea fina de color a la izquierda | El color del tipo de operación (1-7) |
| Texto tenue | Una operación aún no calculada |
| Fila resaltada (bloque cerrado) | La operación actual está dentro de ese bloque |

#### Al hacer clic en una fila

| Fila | Efecto |
| --- | --- |
| Una fila de operación | Va a esa operación. Si está calculada, muestra su resultado; si no, la ejecución calcula hasta ella y se detiene (los puntos de interrupción no la detienen) |
| Una fila de bloque | Abre o cierra el bloque. No mueve la ejecución |

- El bloque que contiene la operación actual se abre solo. Se puede cerrar con un clic.
- Los demás bloques permanecen abiertos una vez abiertos con un clic.

#### Puntos de interrupción

| Fila cuyo círculo se pulsa | Dónde se detiene |
| --- | --- |
| Una fila de operación | Esa operación de ese bloque |
| Una fila de bloque | La primera operación de ese bloque (LayerNorm 1 / RMSNorm 1). Se muestra como «Bloque 5 (su primera operación)» (Block 5 (its first op)) |
| Filas de embedding, normalización final, Logits, Probabilidades y Muestreo | Esa operación |

- Los puntos de interrupción valen para todos los tokens.
- Se conservan al empezar una ejecución nueva. Se borran al cambiar de modelo o recargar la página. No se guardan en el navegador.

#### Etiquetas en las filas de bloque

| Etiqueta | Significado | Descripción emergente |
| --- | --- | --- |
| BP N | El número de puntos de interrupción activos en el bloque (incluidos los de «Detener en la operación en todos los bloques») | «Puntos de interrupción: Bloque 5 (su primera operación) · Softmax». Si hay alguno puesto en todos los bloques, se añade « (algunos están puestos en todos los bloques)» (Breakpoints: … (some are set for every block)) |
| OFF N (rojo) | El número de partes cuyo factor se cambió en la página Experimento, cuando todos los cambios de ese bloque son factor 0 | La lista de partes cambiadas. Ejemplo «Cabezas 6, 9 · atención» |
| × N (rojo) | Igual, cuando hay algún factor distinto de 0 | Ejemplo «Cabezas 3 ×0.5, 5 · MLP ×2» |
| STEER (azul) | En una ejecución con dirección, el bloque que contiene el punto donde se suma el vector (si se suma al bloque l, la fila del bloque l − 1; por ejemplo, al sumarlo al bloque 6 va en la fila del bloque 5). Solo se muestra con el bloque cerrado; abierto, la etiqueta va en la fila de la operación | «Aquí se suma la dirección: esta salida entra en el bloque 6» |

#### Etiquetas en las filas de operación

| Etiqueta | En la operación | Condición | Descripción emergente (español) |
| --- | --- | --- | --- |
| OFF | Suma ponderada de valores | Todas las cabezas cambiadas de ese bloque tienen factor 0 | Las cabezas 6, 9 están desactivadas: sus columnas valen 0 |
| × | Suma ponderada de valores | Hay alguna cabeza con factor distinto de 0 | Cabezas cambiadas: 3 ×0.5, 5 (sin factor = desactivada) |
| OFF | Proyección de salida de la atención (Proyección de salida en SmolLM2) | Toda la salida de atención tiene factor 0 | La salida de atención de este bloque está desactivada (0) |
| ×0.5, etc. | Igual | Toda la salida de atención tiene un factor distinto de 0 | La salida de atención de este bloque se multiplica por 0.5 |
| OFF | Proyección de bajada del MLP | El MLP tiene factor 0 | El MLP de este bloque está desactivado (0) |
| ×2, etc. | Igual | El MLP tiene un factor distinto de 0 | La salida del MLP de este bloque se multiplica por 2 |
| STEER | La «Suma residual (MLP)» justo antes del bloque donde se suma la dirección; «Embedding» si se suma al bloque 0 | En una ejecución con dirección | Aquí se suma la dirección: esta salida entra en el bloque l |

Las descripciones emergentes en inglés son, por orden, «Heads 6, 9 are switched off: their columns are 0», «Heads changed: … (no factor = switched off)», «The attention output of this block is switched off (0)», «The attention output of this block is multiplied by 0.5», «The MLP of this block is switched off (0)», «The MLP output of this block is multiplied by 2» y «Steering is added here: this output enters block l».

#### Detener en la operación en todos los bloques

Bajo el árbol están el encabezado «Detener en la operación en todos los bloques» (Break on op in every block) e interruptores.

| Modelo | Interruptores |
| --- | --- |
| GPT-2 | Softmax, Proyección de subida del MLP, Suma residual (MLP) |
| SmolLM2 | RoPE, Softmax, SwiGLU, Suma residual (MLP) |

Al activar uno se pone un punto de interrupción en esa operación de todos los bloques. Al desactivarlo se quitan.

### 3-6. ② Operación actual

#### Fila de título

```
Softmax        Bloque 5 · forma [12, 9, 9] · 0.3 ms          [h.5.attn.c_attn.weight ↗]
```

| Parte | Contenido |
| --- | --- |
| Nombre de la operación | En el color del tipo de operación |
| Bloque N | Solo en operaciones dentro de un bloque |
| forma [ … ] | La forma de la salida. `[T, 768]` es tokens × dimensiones, `[12, T, T]` es cabezas × token que mira × token mirado, `[50257]` es un valor por token del vocabulario. Etiqueta «forma» (shape) |
| N ms | El tiempo de cálculo de esta operación (milisegundos) |
| GPU · pasada completa del token N ms | En lugar de N ms, cuando el token se calculó en la GPU (11-7): la GPU calcula todas las operaciones del token de una vez, así que es el tiempo de todo el token (milisegundos) |
| Botones de pesos (extremo derecho) | Los nombres de los pesos que usa la operación, con «↗». Al pulsar uno se abre esa matriz en la página Pesos. No se muestran en las operaciones sin pesos |

#### Fila de fórmula

Bajo el título se muestra la fórmula de la operación con símbolos en inglés (ejemplo: `A = softmax(S) per row`). Las fórmulas de todas las operaciones están en 12-2. Las operaciones cuya fórmula se puede reescribir tienen un botón **✎ Editar fórmula** en el extremo derecho (3-13).

#### Notas

Encima del cuerpo se muestran estas notas según la condición.

| Nota | Condición | Texto (español) |
| --- | --- | --- |
| Caché | Desde el segundo token | Las filas grises (0–8) se **reutilizan de la caché**: se calcularon para tokens anteriores y no cambian. Solo se calculan ahora las filas bajo la línea verde. (En las operaciones de atención termina con «, usando las claves guardadas de todos los tokens anteriores (la caché KV).») |
| Cabezas desactivadas (rojo) | En Suma ponderada de valores, si todas las cabezas cambiadas del bloque tienen factor 0 | **Desactivado:** las cabezas 6, 9 del bloque 9. Sus columnas (64 cada una) se sustituyen aquí por 0, así que no aportan nada a través de la proyección de salida. El patrón de atención (Softmax) se calculó igualmente y se puede consultar. |
| Factores de cabezas (rojo) | En Suma ponderada de valores, si hay alguna cabeza con factor distinto de 0 | **Cambiado:** cabeza 6 ×0.5, cabeza 9 (desactivada) del bloque 9. Las 64 columnas de cada cabeza se multiplican aquí por su factor (0 = se sustituyen por 0), así que aporta más o menos a través de la proyección de salida. El patrón de atención (Softmax) no cambia. |
| Parte desactivada (rojo) | En la proyección de salida de la atención o la proyección de bajada del MLP, con factor 0 | **Desactivado:** esta salida se sustituye por 0, así que la atención del bloque 3 no añade nada al flujo residual (residual stream) (también se descarta su sesgo). Los valores anteriores se calcularon como siempre. («(también se descarta su sesgo)» solo en GPT-2) |
| Factor de una parte (rojo) | Igual, con un factor distinto de 0 | **Cambiado:** esta salida se multiplica por 2 (también su sesgo), así que el MLP del bloque 3 suma al flujo residual más de lo normal. Los valores anteriores se calcularon como siempre. (Con factor negativo «su aporte con el signo invertido»; de 0 a 1 «menos de lo normal») |
| Dirección | En la operación donde se suma la dirección (la de la etiqueta STEER) | **Dirección:** se sumó ×1 el vector “Love” − “Hate” a todas las filas de esta salida salvo la primera (fila 0), para el prompt y para cada token generado. El bloque 6 lee la suma. Los valores anteriores se calcularon como siempre. |

#### Cuerpo: vista por filas

Se muestra en las operaciones cuya salida es una matriz «tokens × dimensiones» (embedding, normalizaciones, proyecciones, activaciones, sumas residuales, etc.).

| Elemento | Contenido |
| --- | --- |
| Mapa de calor | Una fila por token, una columna por dimensión. Etiquetas de fila a la izquierda con la forma «␣cat 3» (token y posición). Acciones como en 1-8 |
| Encabezados de columna | Proyección Q, K, V: Q / K / V (768 columnas cada una en GPT-2; en SmolLM2 Q 576 columnas, K y V 192 cada una). RoPE: Q (rotada) / K (rotada) (Q (rotated) / K (rotated)). Suma ponderada de valores: H0 a H11 (64 columnas cada una). Proyecciones gate y up: gate / up (1,536 columnas cada una) |
| Filas de la caché | Las reutilizadas son grises, con una línea verde en el límite con las calculadas esta vez |
| Nota de color | Bajo la tabla, «Azul = negativo, rojo = positivo, escalado al percentil 99 de \|valor\|. Las filas anchas se comprimen: cada píxel muestra su valor más grande.» |
| Dimensiones más grandes | Bajo la tabla. Encabezado «Dimensiones más grandes para « Paris» (fila 9)» (Largest dimensions for “ Paris” (row 9)). Muestra las 10 columnas con mayor valor absoluto de la fila seleccionada como fichas con la forma «#447 12.35» |
| Neuronas más activas | En Proyección de subida del MLP, Activación GELU, Proyecciones gate y up y SwiGLU, este encabezado (Most active neurons) sustituye al anterior y se muestran las 10 columnas con los valores más grandes (sin valor absoluto) |

Al pulsar una ficha se selecciona la celda de esa columna y se muestra en la Inspección.

#### Cuerpo: vista de atención (Puntuaciones de atención y Softmax)

| Control (etiqueta en español) | Inglés | Tipo | Efecto |
| --- | --- | --- | --- |
| Cabeza 0 … Cabeza 11 (los botones muestran H0 a H11; H0 a H8 en SmolLM2) | Head 0 … | Botones de opción | Muestra la tabla de esa cabeza. Valor inicial H0 |
| Todas las cabezas | All heads | Botón de opción | Muestra tablas pequeñas de todas las cabezas una junto a otra. Al hacer clic en una tabla pequeña se pasa a esa cabeza |

- En SmolLM2 los botones de cabeza tienen el marco del color de su grupo GQA, y la descripción emergente «La cabeza de consulta 4 lee la cabeza de clave/valor 1» (Query head 4 reads key/value head 1). Encima de la tabla se muestra «Atención de consultas agrupadas (GQA): 9 cabezas de consulta comparten 3 cabezas de clave/valor. Los botones del mismo color usan las mismas K y V. La cabeza 4 lee la cabeza K/V 1.».
- El botón de una cabeza con factor 0 en la página Experimento es gris, con « · desactivada: su patrón se calcula y su salida se sustituye por 0» al final de la descripción emergente. Al elegirla, encima de la tabla se muestra «La cabeza 6 está desactivada en esta ejecución: este patrón se calcula como siempre, pero su salida se sustituye por 0 en «Suma ponderada de valores».».
- El botón de una cabeza con un factor distinto de 0 tiene « · su salida se multiplica por 0.5» al final de la descripción emergente. Al elegirla se muestra «La cabeza 6 está cambiada en esta ejecución: este patrón se calcula como siempre y la salida de la cabeza se multiplica por 0.5 en «Suma ponderada de valores».».

| Elemento de la tabla | Contenido |
| --- | --- |
| Filas | El token que mira |
| Columnas | El token mirado (en el mismo orden que las filas) |
| Triángulo superior derecho | Posiciones futuras. Enmascaradas y sin dibujar |
| Color | Puntuaciones de atención: rojo (positivo) y azul (negativo). Softmax: de negro (0) a rojo (1) |
| Números en las celdas | Cuando las celdas son lo bastante grandes. En Softmax sin el 0 inicial, como «.85» |
| Caché | Desde el segundo token, las filas reutilizadas son grises. Solo se calcula la fila de abajo |
| Nota bajo la tabla | «Fila = token que mira, columna = token mirado (mismo orden). La parte superior derecha es el futuro y está enmascarada.» |

#### Cuerpo: vista de logits

Encabezado «Puntuaciones más altas de 50,257» (Highest scores out of 50,257; 49,152 en SmolLM2). Los 20 tokens con mayor puntuación se muestran como barras horizontales verdes. El número a la derecha de cada barra es el logit (la puntuación bruta). La longitud de las barras va de la puntuación del puesto 20 (longitud 0) a la del puesto 1 (longitud máxima).

#### Cuerpo: vista de probabilidades y muestreo

| Elemento | Contenido |
| --- | --- |
| Encabezado (temperatura 0) | Temperatura 0: voraz (greedy), se toma el token con más probabilidad (Temperature 0: greedy, the top token is taken) |
| Encabezado (otros casos) | Temperatura 0.8 · top-k 40 · top-p 0.95 → se conservan 23 candidatos |
| Número aleatorio (solo muestreo) | «número aleatorio r = 0.4171» (random draw r = …) a la derecha del encabezado |
| Barra del sorteo | Bajo el encabezado, «Barra del sorteo» (Draw bar): la banda de 0–100% repartida en un tramo por candidato que queda, por orden de rango (el orden en que el sorteo los recorre), cada uno con un ancho igual a su probabilidad tras los ajustes de muestreo. Un tramo lo bastante ancho muestra su token; al pasar el ratón se ven su rango, probabilidad e intervalo (por ejemplo «#4 ␣a · p 7.91% · 58.93%–66.84%»). Con más de 20 candidatos, los 19 primeros quedan sueltos y el resto se junta en un tramo rayado «otros N candidatos», salvo el candidato elegido, que mantiene su lugar y su ancho. Operación Probabilidades: solo la banda, con «Los N candidatos que quedan se reparten la banda de 0–100% por orden de rango, cada uno con un ancho igual a su probabilidad. Luego la operación Sampling saca r y toma el tramo donde cae r.» Operación Muestreo: una línea amarilla marcada r en el número sacado, el tramo elegido en verde y «r = 0.6011 (60.11%) cae en el tramo de ␣a (rango 4): 58.93%–66.84%». Temperatura 0: un solo tramo y sin línea, con «Temperatura 0: no hay sorteo. Se toma el candidato con más probabilidad.» Los valores son los que usó la ejecución; no se vuelve a sortear |
| Tabla | Los 20 primeros tokens. Columnas abajo |
| Token elegido (solo muestreo) | Bajo la tabla, «Elegido: ␣Paris (id 6342). Es el primer token cuya probabilidad acumulada supera r.» (Chosen: … It is the first token whose cumulative probability passes r.) |

| Columna (español) | Inglés | Contenido |
| --- | --- | --- |
| token | token | El token candidato. En el muestreo, el elegido lleva ▶ y se resalta en verde |
| probabilidad tras los ajustes de muestreo | probability after sampling settings | Una barra de la probabilidad tras aplicar temperatura, Top-k y Top-p. Longitud relativa al primero |
| p | p | La misma probabilidad (%) |
| T=1 | T=1 | La probabilidad con temperatura 1 sin Top-k ni Top-p (%) |
| acum. | cum. | La suma de probabilidades desde arriba (%). «–» en los candidatos por debajo del número conservado |

Las filas de los candidatos descartados por Top-k o Top-p se dibujan tenues.

#### Cuerpo: tabla de ángulos de RoPE (solo la operación RoPE de SmolLM2)

Bajo la tabla del cuerpo se muestra una segunda tabla.

| Elemento | Contenido |
| --- | --- |
| Encabezado | Rotación por posición: cos θ para cada uno de los 32 pares de dimensiones (Rotation per position: cos θ for each of the 32 dimension pairs) |
| A la derecha del encabezado | `θ = position / 100,000^(2i/64)` |
| Filas | Posiciones (tokens) |
| Columnas | Par de dimensiones i (0 a 31) |
| Color | cos θ (−1 a 1, de azul a rojo) |
| Nota | Las columnas de la izquierda (i pequeño) giran rápido: su color cambia de una fila a otra. Las de la derecha apenas giran. Se usan los mismos ángulos en todos los bloques y cabezas; solo importa la posición. |

### 3-7. A la derecha de ②: Dónde estás y Qué ocurre aquí

La columna a la derecha del cuerpo muestra estas dos cosas, de arriba abajo.

| Elemento | Contenido |
| --- | --- |
| Dónde estás | El minidiagrama de la red (1-9) |
| Qué ocurre aquí (What happens here) | Una explicación de la operación actual. En las operaciones cuya matriz es «tokens × dimensiones» termina con «Las **filas** son tokens y las **columnas** son dimensiones. Haz clic en una celda para verla en el panel Inspección.». Las explicaciones cambian según el modelo (12-2) |

### 3-8. ③ Derecha: Inspección

Encabezado «Inspección» (Watch). Muestra el valor de la celda elegida en la tabla central y los valores de alrededor, en este orden desde arriba.

| Sección | Texto (ejemplo) | Contenido |
| --- | --- | --- |
| Operación y estadísticas | `h.5.softmax [12, 9, 9]` / `mean 0.111 · std 0.215` / `min 0.000 · max 1.000` | El nombre interno de la operación (`h.<bloque>.<op>` en GPT-2, `layers.<bloque>.<op>` en SmolLM2, `embed`, `ln_f`, etc. fuera de los bloques), la forma, y la media, la desviación típica, el mínimo y el máximo de toda la salida (sin −∞) |
| seleccionado (selected) | `[3, 8]` / «token « It» · valor 0.41235» (token “ It” · value 0.41235) | La posición de la celda elegida (`[cabeza, fila, col]` en atención), el token de la fila y el valor (5 decimales). En la atención de SmolLM2 también «la cabeza de consulta 4 lee la cabeza de clave/valor 1» |
| Valores de la fila | «fila 8», «0–63 de 768» (row 8 / 0–63 of 768) | Los valores de la fila elegida, de 64 en 64, cada uno con su número de columna. Fondo rojo para positivos, azul para negativos. La columna elegida tiene marco blanco |
| ◀ anterior / siguiente ▶ | ◀ prev / next ▶ | Botones. Pasan a los 64 valores anteriores o siguientes. Descripciones emergentes «64 valores anteriores» y «64 valores siguientes» |
| pesos usados (weights used) | `h.5.attn.c_attn.weight [768, 2304]` | Los nombres y formas de los pesos y sesgos de la operación. Al pulsar un nombre se abre esa matriz en la página Pesos |
| valores más grandes (largest values) | «id del token: valor» (token id: value) | Solo cuando la salida es unidimensional (logits, probabilidades, muestreo): los 24 valores más altos en lugar de los valores de la fila |

Al elegir una celda en la tabla central o pulsar una ficha de «Dimensiones más grandes», se muestra automáticamente la página de 64 valores que contiene esa columna.

### 3-9. ④ Abajo: Texto

#### Fila del encabezado

| Elemento | Contenido |
| --- | --- |
| Texto (Text) | Encabezado |
| Leyenda de roles | En ejecuciones con plantilla de chat |
| Ajustes de generación | «temperatura 0.8 · top-k 40 · top-p 0.95 · semilla 42» (temperature … · seed …): los valores de esta ejecución. Si Top-k es 0, «top-k desactivado» |

#### Fila de tokens

| Elemento | Contenido |
| --- | --- |
| Fichas | Los tokens del prompt y los generados (1-10). Los generados tienen marco verde. Se ven tres filas de fichas; si hay más, se desplaza. Mientras se ve el final, sigue a los tokens nuevos |
| Ficha «? siguiente» | Al final mientras la generación no ha terminado (en inglés «next») |
| Al pulsar una ficha | Selecciona la fila de ese token en la tabla central y cambia la Inspección y «Dimensiones más grandes» a esa fila. La fila elegida se conserva al avanzar (si cambia el número de filas, pasa a la última) |

#### Respuesta hasta ahora (en ejecuciones con plantilla de chat, tras generar al menos un token)

Encabezado «▸ Respuesta hasta ahora» (Answer so far). Al principio está plegada, porque las fichas de arriba muestran los mismos tokens. Pulsa el encabezado para abrirla o plegarla; se mantiene así hasta recargar la aplicación. Abierta: la respuesta generada como texto, sin tokens especiales. Se desplaza si ocupa más de unas 5 líneas. Mientras se ve el final, se desplaza sola hasta abajo al añadirse tokens.

#### Línea de operaciones

| Elemento | Contenido |
| --- | --- |
| Encabezado | «Operaciones de este token (149)» (Ops of this token (149)) |
| Leyenda | azul embedding · rojo atención · amarillo MLP · verde salida · haz clic para saltar |
| Barras | Una barra por operación. El embedding a la izquierda, el muestreo a la derecha. Color según el tipo de operación |
| Altura de las barras | Las de embedding y salida son las más altas; Softmax, GELU, SwiGLU y RoPE, medianas; las demás, bajas |
| Operación actual | Resaltada |
| Operaciones no calculadas | Tenues |
| Puntos de interrupción | Marcados |
| Pasar el ratón | Número y nombre con la forma «53. Bloque 4 · Softmax» |
| Clic | Va a esa operación (calculando hasta ella si hace falta; los puntos de interrupción no la detienen) |

### 3-10. ⑤ Abajo a la derecha: Candidatos al siguiente token

| Estado | Encabezado (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| En la operación de probabilidades o muestreo | Candidatos al siguiente token | Next-token candidates | Los candidatos del token actual |
| En otra operación, tras generar al menos un token | Último token muestreado (n.º 2) | Last sampled token (#2) | Los candidatos cuando se eligió el token anterior |
| Aún no se ha generado ningún token | Candidatos al siguiente token | — | «Se muestra cuando se muestrea el primer token (operación 149).» (Shown when the first token is sampled (op 149).) |

| Elemento | Contenido |
| --- | --- |
| Filas | Los 8 primeros tokens, con barras y probabilidades (%) |
| Token elegido | Resaltado |
| A la derecha del encabezado | «40 conservados» (40 kept): el número de candidatos que quedan tras Top-k y Top-p |
| Color de las barras | Verde oscuro para los conservados, verde claro para los descartados |

#### Columna de comparación (ejecuciones iniciadas desde la página Experimento)

| Tipo de ejecución | A la derecha del encabezado (español) | Inglés | Número de la izquierda | Número gris de la derecha (descripción emergente) |
| --- | --- | --- | --- | --- |
| Desactivar o escalar partes | T=1 · partes desactivadas / sin modificar | T=1 · parts off / unmodified | La probabilidad en el modelo con los factores aplicados (temperatura 1) | La probabilidad en el modelo sin modificar con el mismo texto previo («Probabilidad en el modelo sin modificar, con el mismo texto previo») |
| Dirección | T=1 · con dirección / intensidad 0 | T=1 · steered / strength 0 | La probabilidad con la dirección (temperatura 1) | La probabilidad con intensidad 0 («Probabilidad sin dirección (intensidad 0), con el mismo texto hasta aquí») |

Cuando el texto generado empieza a diferir del texto con el que se compara (el modelo sin modificar o la intensidad 0), la columna derecha desaparece y se muestra este texto:

| Tipo de ejecución | Texto (español) |
| --- | --- |
| Desactivar o escalar partes | El texto ya es distinto de la respuesta del modelo sin modificar, así que aquí ya no se comparan. |
| Dirección | El texto ya difiere del texto de intensidad 0, así que aquí ya no se comparan. |

#### Tokens especiales en los candidatos

Un token especial como `<|endoftext|>`, `<|im_start|>` o `<|im_end|>` conserva su texto y lleva un marco morado punteado y una pequeña etiqueta debajo: «fin del texto», «inicio de mensaje», «fin de mensaje», o «token especial» para cualquier otro que el modelo defina como especial (por ejemplo `<file_sep>`). Al pasar el cursor, o al llegar con Tab, se muestran su ID y su significado, por ejemplo «<|im_end|> · ID 2 · fin de mensaje. Termina un mensaje de un chat. Si el modelo lo elige a continuación, la generación se detiene.». Lo mismo en la tabla de muestreo de la operación actual, en la lista de logits y en las tablas top 5 de Experimento.

### 3-11. Visualización de la caché KV

| Token | Filas que se calculan | Visualización |
| --- | --- | --- |
| Primer token | Todos los tokens del prompt | Todas las filas se calculan esta vez |
| Del segundo en adelante | Solo la fila del token nuevo | Las filas de tokens anteriores son grises, con una línea verde en el límite, y la descripción emergente del mapa de calor muestra « · cached» / « · new». En las tablas de atención solo la fila de abajo es nueva |

Las filas de los tokens anteriores (las claves y valores de cada bloque, el flujo residual, etc.) no se vuelven a calcular. Desde el segundo token, las operaciones tardan menos que en el primero.

### 3-12. Cuerpo y forma de cada operación (GPT-2)

| Operación | Cuerpo | Forma (T es el número de tokens) |
| --- | --- | --- |
| Embedding | Vista por filas | [T, 768] |
| LayerNorm 1 | Vista por filas | [T, 768] |
| Proyección Q, K, V | Vista por filas (Q / K / V) | [T, 2304] |
| Puntuaciones de atención | Vista de atención | [12, T, T] |
| Softmax | Vista de atención | [12, T, T] |
| Suma ponderada de valores | Vista por filas (H0 a H11) | [T, 768] |
| Proyección de salida de la atención | Vista por filas | [T, 768] |
| Suma residual (atención) | Vista por filas | [T, 768] |
| LayerNorm 2 | Vista por filas | [T, 768] |
| Proyección de subida del MLP | Vista por filas (Neuronas más activas) | [T, 3072] |
| Activación GELU | Vista por filas (Neuronas más activas) | [T, 3072] |
| Proyección de bajada del MLP | Vista por filas | [T, 768] |
| Suma residual (MLP) | Vista por filas | [T, 768] |
| LayerNorm final | Vista por filas | [T, 768] |
| Logits | Vista de logits | [50257] |
| Probabilidades | Vista de probabilidades (con la barra del sorteo, aún sin sorteo) | [50257] |
| Muestreo | Vista de probabilidades (con la barra del sorteo y su línea r, el número aleatorio y el token elegido) | [50257] |

Las formas de SmolLM2 están en 12-2.

---

### 3-13. Editar una fórmula

Cada operación cuya fórmula se puede reescribir tiene un botón **✎ Editar fórmula** al final de la fila de la fórmula. Al pulsarlo se abre un panel debajo de la fórmula; **✕ Cerrar** lo cierra. El botón está desactivado mientras la ejecución avanza.

#### Qué se puede editar

La fórmula se calcula para **cada valor por separado** (elemento a elemento), así que el resultado siempre tiene la forma de la salida original y todo lo que viene después sigue funcionando. No se pueden editar los productos de matrices, la suma ponderada de valores, las probabilidades ni el muestreo. Los pesos nunca cambian.

| Operación | Nombres | Fórmula original | Variantes |
| --- | --- | --- | --- |
| Embedding (solo GPT-2) | t (embedding del token), p (embedding de posición) | `t + p` | Sin posición, Solo posición, Mitad de posición, Posición × α (deslizador) |
| LayerNorm 1, 2 y final (RMSNorm en SmolLM2) | x (entrada), n (normalizada, antes de γ y β), g (γ), b (β, solo GPT-2) | `n * g + b` (SmolLM2 `n * g`) | Sin normalizar, Sin γ ni β (Sin γ) |
| Proyección Q, K, V, proyección de salida de la atención, proyección de subida del MLP, gate/up, proyección de bajada del MLP | y (salida, con sesgo), b (sesgo, solo GPT-2) | `y` | Sin sesgo (GPT-2), × 0,5, × 2 (SmolLM2), 0 (apagar) |
| RoPE (SmolLM2) | p (posición), i (par de dimensiones), d (tamaño de la cabeza); el resultado es el ángulo θ | `p / 100000^(2 * i / d)` | Sin rotación, Base 10.000, Base 1.000.000, Posición × α (deslizador) |
| Puntuaciones de atención | s (Q·K/√d), d (tamaño de la cabeza) | `s` | Sin ÷√d, ÷ d (÷√d dos veces), ÷ c en vez de ÷√d (deslizador, c de 1 a 64; con cabezas de tamaño 64, c = 8 da el original), Más marcada (× 2), Más suave (× 0,5). Las celdas ocultas siguen en −∞ |
| Softmax | s (puntuación); la fórmula es lo que va dentro de softmax( … ) | `s` | Temperatura 2, Temperatura 0,5, Mismo peso en todo, Solo el mayor |
| Suma residual (atención) | x (flujo residual), a (salida de la atención) | `x + a` | Mitad de atención, Sin residual, Saltar atención, Atención × 2, Mezcla con α y β (deslizadores) |
| GELU (GPT-2) | u (valor antes de GELU) | `gelu(u)` | ReLU, Sin no linealidad, tanh, SiLU |
| SwiGLU (SmolLM2) | g (compuerta), u (up) | `silu(g) * u` | Sin compuerta, Compuerta ReLU, Solo SiLU(u) |
| Suma residual (MLP) | x (flujo residual), m (salida del MLP) | `x + m` | Mitad del MLP, Sin residual, Saltar el MLP, MLP × 2, Mezcla con α y β (deslizadores) |
| Logits | z (puntuación de cada token) | `z` | ÷ 2, × 2 |

#### Panel

| Parte | Contenido |
| --- | --- |
| Variantes | **Fórmula original** y las variantes de la operación. Al pulsar una, su fórmula pasa a la casilla (solo se aplica con el botón Aplicar). Al pasar el ratón se ve su fórmula. Si el número del botón no es el de la fórmula (Temperatura 0,5 da `s * 2`, porque dividir por 0,5 es lo mismo que multiplicar por 2), el texto al pasar el ratón y una línea bajo la casilla explican por qué |
| Deslizadores | Aparecen bajo las variantes al elegir una con deslizador (α, β, c). Al moverlo, su valor se escribe en la fórmula; solo se ejecuta con Aplicar |
| Casilla | `g =` y similares a la izquierda; en la casilla, el lado derecho. Máximo 120 caracteres |
| Línea de comprobación | «OK: esta fórmula se puede usar.» en verde, o un mensaje en rojo con la posición del carácter y la fórmula con el carácter erróneo marcado |
| No escrito | Los caracteres que no son dígitos, letras minúsculas, `+ - * / ^ ( ) ,`, el punto decimal o espacios no se escriben; una línea ámbar los nombra. Las mayúsculas pasan a minúsculas |
| Nombres | Los nombres de esta operación y su significado |
| Funciones | `relu gelu silu sigmoid tanh exp log sqrt abs sin cos min max clip pi` (`min`/`max` reciben 2 valores, `clip(x, lo, hi)` 3) |
| Dónde | Solo en operaciones dentro de un bloque: Este bloque (N) o Todos los bloques |
| Estos bloques / Cabezas (v1.1) | **Estos bloques**: una lista de bloques como `0-3, 7` (números y rangos separados por comas; uno solo equivale a Este bloque, todos a Todos los bloques). **Cabezas** (solo Puntuaciones de atención y Softmax): las cabezas de consulta que usan la fórmula editada, como `0, 3`; vacío = todas. Una lista incorrecta se muestra en rojo y los botones no se pueden pulsar. Las ediciones de la misma operación no pueden compartir un bloque, aunque sus cabezas difieran |
| ▶ Aplicar y ejecutar desde el inicio | Pone la fórmula editada en la lista **Fórmulas modificadas**, activada (una fila de la misma operación y lugar se reemplaza), y vuelve a ejecutar el mismo prompt y ajustes desde el primer token con todas las ediciones activas; se detiene en esta operación del primer token. Se conservan los puntos de interrupción y los cambios del Experimento. Se rechaza con una línea roja bajo los botones cuando ya hay 6 ediciones activas, o cuando otra edición activa cambia la misma operación en un lugar que se solapa (por ejemplo Todos los bloques y el Bloque 5): desactívala primero. Aplicar la fórmula original equivale a Volver a la fórmula original |
| ＋ Solo aplicar | Pone igual la fórmula editada en la lista, activada, pero no ejecuta de nuevo: la fila se marca «sin aplicar» y el panel dice «En la lista, sin aplicar: …». Añade así hasta 6 ediciones y pulsa una vez **▶ Aplicar y ejecutar desde el inicio** en la lista. Mismos límites y rechazos que Aplicar. Con la fórmula original, desactiva en la lista la edición de esta operación |
| ▶ Aplicar desde aquí | Pone igual la fórmula editada en la lista, activada, y sigue con esta ejecución: cada operación que se calcule desde ahora usa las fórmulas activadas (ver «Aplicar durante la ejecución» abajo). Mismos límites y rechazos que Aplicar. Desactivado mientras la ejecución calcula y cuando ya ha terminado (su ayuda emergente indica entonces ejecutar de nuevo desde el inicio). Con la fórmula original, desactiva desde aquí la edición de esta operación |
| ↺ Volver a la fórmula original | Desactiva la edición que cambia esta operación aquí (se queda en la lista) y ejecuta de nuevo desde el inicio; las demás ediciones siguen activas (solo cuando esta operación está editada) |

Fórmulas rechazadas: vacías, demasiado largas, nombres o funciones desconocidos, una función sin paréntesis o con un número de valores incorrecto, paréntesis que no cuadran, dos valores sin operador, números mal escritos, más de 80 partes o 24 niveles de paréntesis. La fórmula la lee el analizador propio de la app; no se ejecuta JavaScript.

#### Varias ediciones a la vez

Hasta **6 ediciones** pueden estar activas a la vez; una edición de Todos los bloques cuenta como una. La lista **✎ Fórmulas modificadas** se muestra siempre bajo la barra de herramientas mientras tenga filas (se mantiene al cambiar de página; una ejecución nueva desde Inicio o Experimento desactiva todas las filas, y cargar otro modelo la vacía). Las filas van en dos columnas (una en páginas estrechas); una fórmula larga se desplaza en horizontal dentro de su columna.

| Parte | Muestra y acción |
| --- | --- |
| Encabezado | **✎ Fórmulas modificadas**, **N / 6 activas** y, mientras la lista difiere de esta ejecución, la línea ámbar «Sin aplicar: esta ejecución aún usa las fórmulas de antes de tus cambios. Aplica para ejecutar de nuevo desde el inicio.» |
| Plegada en una línea | Mientras todas las entradas están desactivadas y esta ejecución usa las fórmulas originales, solo se ve la línea **▸ ✎ Fórmulas modificadas**, **0 / 6 activas** y «Todas las ediciones están desactivadas: esta ejecución usa las fórmulas originales.», para dar más altura a la operación actual. Pulsa el encabezado para abrir la lista con sus botones, y otra vez (**▾**) para plegarla. Una ejecución nueva la vuelve a plegar. Siempre está abierta mientras haya una entrada activada o esta ejecución use una modificación o la haya usado antes (para seguir mostrando los textos) |
| ▶ Aplicar y ejecutar desde el inicio | Ejecuta de nuevo desde el primer token con las filas activas y se detiene en la primera operación editada. Desactivado si no hay cambios pendientes |
| ▶ Aplicar desde aquí | Usa las filas activas en esta ejecución desde la próxima operación que se calcule, sin ejecutar de nuevo. Desactivado si no hay cambios pendientes, mientras calcula y cuando la ejecución ha terminado |
| ↺ Desactivar todas y ejecutar | Desactiva todas las filas (se quedan en la lista) y ejecuta de nuevo desde el inicio con las fórmulas originales |
| Una fila | Casilla SÍ/NO, operación · dónde (Bloque N, Todos los bloques; nada fuera de los bloques), fórmula original → editada (naranja), «sin aplicar» cuando la fila difiere de esta ejecución, ✎ (editar la fórmula en la fila: Intro o Guardar, Esc o Cancelar; la fórmula original misma se rechaza) y ✕ (quitar). Una fila desactivada se ve atenuada y conserva su fórmula. Dónde muestra una lista de bloques como «Bloques 0–3, 7» y las cabezas como «· cabezas 0, 3». Las fórmulas se componen para leerlas (nombres en cursiva, · para ×, barra de fracción para /, √ con barra, exponentes elevados); la descripción emergente las muestra tal como se escribieron |
| Activar una fila | Se rechaza con una línea roja bajo la fila cuando ya hay 6 activas («Como máximo 6 ediciones pueden estar activas a la vez. Desactiva una primero.») o cuando otra fila activa cambia la misma operación en un lugar que se solapa («Otra edición activa ya cambia esta operación (…). Desactívala primero.»). Los ajustes actuales se mantienen |

Activar, editar y quitar filas solo cambia la lista; la ejecución cambia al pulsar **▶ Aplicar y ejecutar desde el inicio**. El orden de las ediciones no importa: cada operación usa su propia fórmula, y una operación editada alimenta a la siguiente como siempre. La columna, el texto y la diferencia Original comparan siempre con el modelo sin ninguna edición.

#### Aplicar durante la ejecución

**▶ Aplicar desde aquí** (en el panel o en la lista) cambia las fórmulas de la ejecución en curso en lugar de empezar de nuevo. La primera operación calculada tras pulsarlo es la primera con las fórmulas nuevas: una operación que aún está por delante en el token actual las usa en este token; una ya pasada, desde el siguiente token. Los pasos ya calculados quedan como estaban, igual que las claves y valores guardados de los tokens anteriores (la atención de los tokens posteriores los sigue leyendo), así que el resultado puede diferir de **▶ Aplicar y ejecutar desde el inicio** con las mismas fórmulas. Al retroceder con ◀ Atrás se ven los pasos guardados: el cambio empieza en la primera operación aún no calculada.

| Lugar | Muestra |
| --- | --- |
| Fórmulas modificadas (bajo la lista) | Una línea ámbar por cambio: «⇢ Cambiado durante la ejecución: N ediciones activas desde Token #T · Bloque B · Operación.» («todas las ediciones desactivadas» si se desactivaron todas), y después «Los pasos calculados antes, y las claves y valores guardados de los tokens anteriores, conservan las fórmulas con que se calcularon: el resultado puede diferir de una ejecución desde el inicio.» |
| Primer cambio de una ejecución | Primero el modelo original se pone al día hasta el paso actual (calcula los tokens hasta aquí): la lista muestra «Preparando el modelo original para comparar (calculando los tokens hasta aquí)…» y los botones quedan desactivados hasta terminar. Después la comparación (Editado / Original / Diferencia, columna Original, ambos textos) funciona como en una ejecución editada desde el inicio; los pasos anteriores al cambio son iguales en ambos |
| Un paso calculado antes del cambio | El cuadro de la fórmula muestra la fórmula con que se calculó el paso, y la línea ámbar «Este paso se calculó antes de cambiar las fórmulas durante la ejecución: muestra la fórmula con que se calculó.» cuando la operación tiene ahora otra fórmula |
| Barra de estado | **✎ Fórmula editada** con «(desde Token #T · Bloque B · Operación)» del último cambio |
| GPU elegida | Un token que se está calculando en la GPU no puede cambiar a mitad: ese token conserva los resultados de la GPU, el cambio empieza en el siguiente token y la ejecución sigue en la CPU. La línea del cambio añade «Ese token se calculó en la GPU, así que el cambio empieza en el siguiente token, en la CPU.» |
| Registros | session: «Formulas changed mid-run: N edited, from token #T op K» con las fórmulas y el dispositivo |

#### Durante una ejecución editada

| Lugar | Muestra |
| --- | --- |
| Fórmulas modificadas (bajo la barra de herramientas) | Ver «Varias ediciones a la vez» arriba. Bajo la lista, dos textos: Editado (esta ejecución) y Original (el texto propio del modelo sin editar con el mismo prompt y semilla, calculado en segundo plano, «(calculando…)» hasta terminar). Los tokens desde la primera diferencia se marcan en naranja, con «Los textos difieren desde el token #N.» o «Mismo texto hasta ahora.» |
| Fila del título | Una etiqueta naranja **Editada** en la operación editada |
| Fila de la fórmula | La fórmula original tachada y debajo, en naranja, la editada |
| Sobre el cuerpo | **Mostrar: Editado / Original / Diferencia** y «Comparado con la fórmula original: mayor cambio …, cambio medio … (…% del tamaño original).» o «Mismos valores que con la fórmula original.» El modelo original se ejecuta a la par con los mismos tokens, así que cada operación se puede comparar. Diferencia es editado − original (no en Probabilidades ni Muestreo) |
| Red (pila de llamadas) | Una etiqueta naranja **EDIT** en la operación editada y una pequeña barra naranja en cada operación (y fila de bloque) cuya salida difiere de la original; su descripción da el tamaño del cambio |
| Candidatos al siguiente token | T=1 · editado / original: la columna derecha es la probabilidad con la fórmula original sobre el mismo texto |
| Barra de estado inferior | Junto a los ajustes de la ejecución, en naranja: **✎ Fórmula editada** (con **×N** cuando hay N activas) y cada edición como dónde · operación · fórmula editada, separadas por `\|`; la descripción emergente las lista una por línea. El registro guarda la ejecución como "New run (Modified: N formula(s) edited)" con las ediciones. Mientras la lista difiere de la ejecución, también **✎ N activas, sin aplicar** (amarillo), y bajo la lista «Esta ejecución usa las fórmulas originales. N ediciones están activas pero sin aplicar: …» cuando la ejecución no tiene ediciones. Tras **✎ Fórmula editada**, la página dice si usa la ejecución editada: «se usa en esta página» (verde) en Depurador, Red, 2D, 3D y Análisis; «una ejecución nueva desde Inicio usa las fórmulas originales» en Inicio; «no se usa aquí (la pestaña ¿Y si…? tiene su propia lista)» en Experimento; «los pesos no cambian» en Pesos |
| Barra superior, con GPU elegida | En amarillo **GPU elegida: CPU mientras se edita una fórmula**. Una fórmula editada se calcula solo en la CPU (la banda también lo dice). Al volver a la fórmula original se usa de nuevo la GPU |
| Página Experimento | «Las fórmulas editadas en el Depurador no se aplican aquí: Experimento siempre usa las fórmulas originales (la pestaña ¿Y si…? tiene su propia lista).» a la derecha de las pestañas (no en la pestaña ¿Y si…?, 9-29) |

Si la fórmula da NaN o ±∞ en algún punto, la ejecución se detiene y el estado dice «La fórmula editada dio un valor que no es un número (NaN o ∞) en el bloque N, operación; la ejecución se detuvo».

Solo cambia el cálculo de esta ejecución: los pesos son los mismos, así que una ejecución editada no es un modelo reentrenado con la nueva fórmula (la banda y el panel lo dicen).

## 4. Red (Network)

### 4-1. Propósito e intención

La página Red muestra la estructura del modelo con diagramas.

- «Modelo completo», a la izquierda, lista las partes del embedding al muestreo, de arriba abajo, con el número de parámetros de cada parte y el progreso del cálculo.
- «Bloque l en detalle», a la derecha, dibuja el interior de un bloque (normalización, Q/K/V, cabezas, puntuaciones, Softmax, Atención × Valor, proyección de salida, sumas residuales, MLP).
- La operación en la que está detenido el Depurador se muestra como una caja rellena en el diagrama.

### 4-2. Cuándo se muestra

| Estado | Qué se muestra |
| --- | --- |
| Modelo sin cargar | No se puede abrir, porque la pestaña no se puede pulsar |
| No hay sesión | Muestra la estructura y los números de parámetros. No hay ninguna caja rellena ni número de tokens |
| Hay sesión | Se rellena la caja de la operación actual y el progreso del cálculo se muestra con colores |

Las teclas de paso (1-6) funcionan.

### 4-3. Disposición

```
┌ Barra: Total … parámetros · … bloques · … dimensiones · … cabezas · vocabulario … · contexto …  [Seguir al depurador] ┐
├──────────────────────────────┬───────────────────────────────────────────────┤
│ Izquierda: Modelo completo    │ Derecha: Bloque l en detalle                   │
│   Secuencia de tokens         │   Diagrama del bloque (GPT-2 o SmolLM2)        │
│   wte · embedding de tokens   │                                               │
│   wpe · embedding de posición │                                               │
│   Atención MLP por bloque     │                                               │
│   Bloque 0 [■][■] 7.09M       │                                               │
│   …                           │   Leyenda                                     │
│   ln_f · LayerNorm final      │   Nota de partes cambiadas (si se cambiaron)  │
│   Logits (reutiliza wte)      │                                               │
│   Muestreo                    │                                               │
└──────────────────────────────┴───────────────────────────────────────────────┘
```

### 4-4. Barra de herramientas

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial | Contenido y efecto |
| --- | --- | --- | --- | --- |
| Total 124,439,808 parámetros · 12 bloques · 768 dimensiones · 12 cabezas · vocabulario 50,257 · contexto 1,024 | Total 124,439,808 parameters · 12 blocks · 768 dims · 12 heads · vocabulary 50,257 · context 1,024 | Solo visualización | — | El tamaño del modelo. En SmolLM2, «Total 134,515,008 parámetros · 30 bloques · 576 dimensiones · 9 cabezas (3 cabezas de clave/valor, GQA) · vocabulario 49,152 · contexto 8,192» |
| Seguir al depurador | Follow debugger | Interruptor | Activado | Activado, el diagrama de detalle de la derecha muestra el bloque en el que está el Depurador. Elegir un bloque a la izquierda lo desactiva. Descripción emergente «Mostrar el bloque en el que está el depurador» (Show the block the debugger is in) |

### 4-5. Izquierda: Modelo completo

Encabezado «Modelo completo» (Whole model), con «parámetros» (parameters) a su derecha.

#### Filas

| Fila (español) | Forma | Parámetros | Efecto al pulsar |
| --- | --- | --- | --- |
| Secuencia de tokens (Token sequence) | [T] (el número real de tokens cuando hay sesión) | — | Ninguno |
| wte · embedding de tokens (SmolLM2: embed_tokens · embedding de tokens) | 50257×768 (SmolLM2: 49152×576) | 38.60M (SmolLM2: 28.31M) | Abre esa matriz en la página Pesos |
| wpe · embedding de posición (solo GPT-2) | 1024×768 | 0.79M | La abre en la página Pesos |
| sin embedding de posición · RoPE en la atención (solo SmolLM2; no position embedding · RoPE in attention) | — | 0 | Ninguno |
| Fila de encabezado: Atención / MLP / por bloque | — | — | Ninguno |
| Bloque 0 a Bloque 11 (29 en SmolLM2) | — | Por bloque (7.09M en GPT-2) | Cambia el diagrama de detalle de la derecha a ese bloque y desactiva «Seguir al depurador» |
| ln_f · LayerNorm final (SmolLM2: norm · RMSNorm final) | 768×2 (SmolLM2: 576) | 1,536 (SmolLM2: 576) | La abre en la página Pesos |
| Logits (reutiliza wte) (SmolLM2: Logits (reutiliza embed_tokens)) | 768×50257 | 0 (compartido) | Abre la matriz de embedding en la página Pesos |
| Muestreo (Sampling) | temperature · top-k · top-p | — | Ninguno |

Los números de parámetros de 10.000 o más se muestran en millones con 2 decimales (ejemplo «7.09M»); los menores, tal cual (ejemplo «1,536»). «0 (compartido)» significa que la matriz de salida es la misma que la de embedding (weight tying).

#### Filas de bloque

```
Bloque 5   [■rojo■] [■amarillo■]   7.09M
```

| Elemento | Contenido |
| --- | --- |
| Color del número de bloque | Verde si está calculado, blanco brillante mientras se calcula, gris si aún no se ha calculado |
| Banda izquierda (atención) | Roja. Rojo oscuro para los bloques calculados y el actual, rojo claro para los no calculados |
| Banda derecha (MLP) | Amarilla. Amarillo oscuro para los bloques calculados y para el actual cuando la ejecución está en el lado del MLP; amarillo claro en otro caso |
| Rayas grises en una banda | Una parte cuyo factor se cambió en la página Experimento: cabezas o toda la salida de atención en el lado de la atención; el MLP en el lado del MLP |
| Número a la derecha | El número de parámetros del bloque |
| Fila resaltada | El bloque que se muestra en el diagrama de detalle |

Descripciones emergentes al pasar el ratón por una banda gris:

| Condición | Español | Inglés |
| --- | --- | --- |
| Toda la salida de atención tiene factor 0 | atención desactivada | attention switched off |
| Toda la salida de atención tiene un factor distinto de 0 | atención multiplicada por 0.5 | attention multiplied by 0.5 |
| Todas las cabezas cambiadas tienen factor 0 | cabezas 6, 9 desactivadas | heads 6, 9 switched off |
| Hay alguna cabeza con factor distinto de 0 | cabezas 3 ×0.5, 6 cambiadas | heads 3 ×0.5, 6 changed |
| El MLP tiene factor 0 | MLP desactivado | MLP switched off |
| El MLP tiene un factor distinto de 0 | MLP multiplicado por 2 | MLP multiplied by 2 |

### 4-6. Derecha: Bloque l en detalle

| Elemento | Texto (español) | Inglés |
| --- | --- | --- |
| Encabezado | Bloque 5 en detalle (con « (siguiendo al depurador)» al final mientras sigue) | Block 5 in detail (following the debugger) |
| A la derecha del encabezado | 7,087,872 parámetros · haz clic en una caja para ver sus pesos | 7,087,872 parameters · click a box to see its weights |

#### Diagrama del bloque de GPT-2

```
flujo residual x [T, 768]
 ┃
 ┣━[LN1 γ, β 768 cada uno]→[Proyección Q K V 768 → 2304]→ [0][1][2][3][4][5]
 ┃                                                       [6][7][8][9][10][11]
 ┃                                                        12 cabezas × 64
 ┃              [Puntajes QKᵀ/√64]→[Softmax → probab. (suma 1)]→[Atención × Valor suma pond. de V]
 ┃                                                                   ↓
 ┃                                                     [Proyección de salida 768 → 768]
 ⊕←───────────────────────────────────────────────────────────────┘
 ┣━[LN2 γ, β 768 cada uno]→[MLP up (fc) 768 → 3072]→[GELU 3072 neuronas]
 ┃                                                  ↓
 ┃                                        [MLP down (proj) 3072 → 768]
 ⊕←─────────────────────────────────────────────┘
```

| Caja (texto del diagrama) | Color del tipo | Texto pequeño debajo | Operación correspondiente | Efecto al pulsar |
| --- | --- | --- | --- | --- |
| flujo residual x [T, 768] (residual stream x) | Línea vertical azul | — | — | Ninguno |
| LN1 | Rojo | γ, β 768 cada uno (γ, β 768 each) | LayerNorm 1 | Abre `h.l.ln_1.weight` en la página Pesos |
| Proyección Q K V (Q K V projection) | Rojo | 768 → 2304 · 1.77M | Proyección Q, K, V | Abre `h.l.attn.c_attn.weight` |
| Cuadros 0 a 11 | Rojo | 12 cabezas × 64 (12 heads × 64) | Rellenos durante Puntuaciones de atención y Softmax | Ninguno |
| Puntajes (Scores) | Rojo | QKᵀ/√64 | Puntuaciones de atención | Ninguno |
| Softmax | Rojo (relleno rojo claro, marco grueso, contorno punteado) | → probab. (suma 1) (→ probs (sum 1)) | Softmax | Ninguno |
| Atención × Valor (Attention × Value) | Rojo | suma pond. de V (weighted V) | Suma ponderada de valores | Ninguno |
| Proyección de salida (Output projection) | Rojo | 768 → 768 · 0.59M | Proyección de salida de la atención | Abre `h.l.attn.c_proj.weight` |
| ⊕ (arriba) | Círculo azul | — | Suma residual (atención) | Ninguno |
| LN2 | Amarillo | γ, β 768 cada uno | LayerNorm 2 | Abre `h.l.ln_2.weight` |
| MLP up (fc) | Amarillo | 768 → 3072 · 2.36M | Proyección de subida del MLP | Abre `h.l.mlp.c_fc.weight` |
| GELU | Amarillo | 3072 neuronas (3072 neurons) | Activación GELU | Ninguno |
| MLP down (proj) | Amarillo | 3072 → 768 · 2.36M | Proyección de bajada del MLP | Abre `h.l.mlp.c_proj.weight` |
| ⊕ (abajo) | Círculo azul | — | Suma residual (MLP) | Ninguno |

Leyenda: «Caja rellena = la operación en la que está detenido el depurador. La atención mezcla tokens; el MLP trabaja con cada token por separado.» (Filled box = the op the debugger is stopped at. Attention mixes tokens; the MLP works on each token separately.)

#### Diagrama del bloque de SmolLM2

Las diferencias con el diagrama de GPT-2:

| Caja (texto del diagrama) | Color | Texto pequeño debajo | Operación correspondiente | Efecto al pulsar |
| --- | --- | --- | --- | --- |
| RMSNorm 1 | Morado | γ 576 · sin β (γ 576 · no β) | RMSNorm 1 | Abre `layers.l.input_layernorm.weight` |
| Q 576→576 | Rojo | Número de parámetros | Proyección Q, K, V | Abre `q_proj` |
| K 576→192 | Rojo | Número de parámetros | Proyección Q, K, V | Abre `k_proj` |
| V 576→192 | Rojo | Número de parámetros | Proyección Q, K, V | Abre `v_proj` |
| RoPE | Morado | rotar Q y K (rotate Q and K) | RoPE | Ninguno |
| Grupos de cabezas (3) | Marcos punteados rojo, amarillo y azul | Cada grupo tiene 3 cabezas de consulta, como Q0 a Q2, y una cabeza K/V compartida, como «K0 · V0» | Rellenos durante Puntuaciones de atención y Softmax | Ninguno |
| Texto bajo los grupos | Rojo | 9 cabezas de consulta × 64 · 3 por cabeza K/V (GQA) (9 query heads × 64 · 3 per K/V head (GQA)) | — | — |
| Puntajes / Softmax / Atención × Valor | Rojo | Igual que en GPT-2 | Igual | Ninguno |
| Output (o_proj) | Rojo | 576 → 576 · número de parámetros | Proyección de salida | Abre `o_proj` |
| RMSNorm 2 | Morado | γ 576 · sin β | RMSNorm 2 | Abre `post_attention_layernorm` |
| gate 576→1536 | Amarillo | Número de parámetros | Proyecciones gate y up | Abre `gate_proj` |
| up 576→1536 | Amarillo | Número de parámetros | Proyecciones gate y up | Abre `up_proj` |
| SwiGLU | Morado | SiLU(gate) × up | SwiGLU | Ninguno |
| MLP down | Amarillo | 1536 → 576 · número de parámetros | Proyección de bajada del MLP | Abre `down_proj` |

Leyenda (2 líneas): «Morado = partes que GPT-2 no tiene (RMSNorm, RoPE, SwiGLU). No hay sesgos en ninguna parte. Caja rellena = la operación en la que está detenido el depurador.» y «La atención mezcla tokens; el MLP trabaja con cada token por separado.»

#### Estados de las cajas

| Estado | Aspecto |
| --- | --- |
| El Depurador está en esta operación de este bloque | La caja se rellena con el color de su tipo |
| En otro caso | Fondo oscuro con marco del color del tipo |
| El bloque del diagrama no es el del Depurador | No se rellena nada |

#### Partes cuyo factor se cambió en la página Experimento

| Parte | Aspecto en el diagrama (igual con factor 0 y con otros factores) |
| --- | --- |
| Cabeza | Un cuadro gris con una × roja |
| Toda la salida de atención | La caja de la proyección de salida tiene marco gris punteado y un «OFF» rojo arriba a la derecha |
| MLP | La caja MLP down tiene marco gris punteado y un «OFF» rojo arriba a la derecha |

Bajo el diagrama se describen las partes cambiadas del bloque mostrado:

| Condición | Texto (español) | Inglés |
| --- | --- | --- |
| Todas con factor 0 | Desactivado en esta ejecución (gris, tachado): cabezas 6, 9, el MLP. Se cambia en la página Experimento. | Switched off in this run (grey, crossed out): heads 6, 9, the MLP. Change this on the Experiment page. |
| Hay algún factor distinto de 0 | Cambiado en esta ejecución (gris, tachado; × = factor, sin factor = desactivado): cabezas 3 ×0.5, 6, la salida de atención ×2. Se cambia en la página Experimento. | Changed in this run (grey, crossed out; × = factor, no factor = switched off): heads 3 ×0.5, 6, the attention output ×2. Change this on the Experiment page. |

---

## 5. 2D (Arcos, Mapa de calor, Texto)

### 5-1. Propósito e intención

La página 2D dibuja en un diagrama plano cuánta atención presta el token actual (la consulta) a cada token (clave) de la caché KV: los pesos de atención tras el Softmax. Hay tres vistas. Cada vista cabe con todos los tokens de la caché en una pantalla.

| Vista (español) | Inglés | Descripción de una línea a la derecha de los botones (español) | Qué muestra |
| --- | --- | --- | --- |
| Arcos | Arcs | Una cabeza sobre un eje de posiciones: los arcos muestran adónde va la atención de la consulta. | Los pesos de una cabeza (o la media) como arcos sobre los tokens puestos en fila |
| Mapa de calor | Heatmap | Todas las cabezas a la vez: las filas son cabezas (o bloques) y las columnas, los tokens en caché. | Los pesos de todas las cabezas (o todos los bloques) como una matriz |
| Texto | Text | Una cabeza: el contexto como texto, con cada token coloreado según cuánta atención le presta la consulta. | Los tokens como texto, coloreados según el peso |

Las descripciones en inglés son, por orden, «One head on a position axis: arcs show where the query’s attention goes.», «Every head at once: rows are heads (or blocks), columns are the cached tokens.» y «One head: the context as text, each token tinted by how much the query attends to it.».

### 5-2. Cuándo se muestra

| Estado | Qué se muestra |
| --- | --- |
| Modelo sin cargar | No se puede abrir, porque la pestaña no se puede pulsar |
| La primera vez que se abre | «Cargando las vistas 2D…» antes de la página |
| No hay sesión | «Todavía no hay sesión» (No session yet) y «Primero empieza una ejecución desde Inicio. Las vistas 2D siguen al Depurador paso a paso.» (Start a run from Home first. The 2D views follow the Debugger step by step.) |
| La atención aún no se ha calculado en la primera pasada del prompt | Un aviso en el escenario (5-9) |
| Hay sesión | La disposición de abajo |

Las teclas de paso (1-6) funcionan.

### 5-3. Disposición

```
┌ [Arcos] [Mapa de calor] [Texto]   descripción de una línea                       ┐
├───────────────┬────────────────────────────────────────────────────────────┤
│ Panel izquierdo │ Escenario                                                     │
│  SEGUIR AL      │  Título (ejemplo: Arcos de atención · adónde mira « Paris»)   │
│  DEPURADOR      │  Descripción (bloque · cabeza × tokens en caché)              │
│   □ Sincronizar │  Aviso (si hace falta)                                        │
│     con el paso │  Medidores: Contexto · Caché KV · Claves comparadas · Cálculo · Consulta │
│  BLOQUE (CAPA)  │ ┌────────────────────────────────────────────────────┐ │
│   deslizante    │ │ Diagrama (arcos, matriz, texto)                       │ │
│  CABEZA         │ │                                      ┌──────────┐ │ │
│   [Media][H0]…  │ │                                      │ Tarjeta de │ │ │
│  Gráficos por   │ │                                      │ detalle    │ │ │
│  cabeza         │ │                                      └──────────┘ │ │
│  FILAS / ESCALA │ └────────────────────────────────────────────────────┘ │
│  MOSTRAR        │                                                              │
│  Ayuda          │                                                              │
│  Dónde estás    │                                                              │
└───────────────┴────────────────────────────────────────────────────────────┘
```

### 5-4. Cambio de vista

| Control | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| Arcos / Mapa de calor / Texto | Botones de opción | La última elegida; Arcos la primera vez | Cambia la vista. La vista elegida se guarda en `lsd.attn2d.view` |

### 5-5. Panel izquierdo (común a las tres vistas)

| Control (etiqueta en español) | Inglés | Tipo | Valor inicial / rango | Efecto |
| --- | --- | --- | --- | --- |
| SEGUIR AL DEPURADOR | FOLLOW THE DEBUGGER | Solo visualización (encabezado de sección) | — | — |
| Sincronizar con el paso actual | Sync with current step | Casilla | Activada | Activada, muestra el bloque en el que está el Depurador: el bloque 0 en la operación de embedding, el último bloque en las operaciones de salida. En la primera pasada del prompt, si la atención de ese bloque aún no existe, el último bloque calculado |
| BLOQUE (CAPA) | BLOCK (LAYER) | Solo visualización (encabezado de sección) | — | — |
| Bloque 5 de 0–11 | Block 5 of 0–11 | Solo visualización | — | El bloque mostrado |
| Control deslizante de bloque | — | Control deslizante | 0 a bloques − 1 | Elige el bloque que se muestra. Al moverlo se desactiva «Sincronizar con el paso actual» |
| CABEZA | HEAD | Solo visualización (encabezado de sección) | — | — |
| Media | Avg | Botón de opción | Elegido en Mapa de calor | Muestra la media de los pesos de todas las cabezas que no tienen factor 0 en la página Experimento. Descripción emergente «Media de las cabezas activadas» (Mean of the heads that are switched on) |
| H0 a H11 (H0 a H8 en SmolLM2) | Igual | Botones de opción | H0 en Arcos y Texto | Muestra esa cabeza. En SmolLM2, descripción emergente «Lee la cabeza de clave/valor 1» (Reads key/value head 1). Una cabeza con factor 0 se ve gris, con la descripción emergente «Desactivada en la página Experimento» (Switched off on the Experiment page) |

#### Gráficos por cabeza (Arcos y Texto)

Bajo los botones de cabeza, los pesos de todas las cabezas se muestran como pequeños gráficos de barras.

| Elemento | Contenido |
| --- | --- |
| Fila | Una cabeza |
| Eje horizontal | Posición del token (el más antiguo a la izquierda, el más nuevo a la derecha) |
| Altura de la barra | El peso sobre ese token |
| Barra amarilla en el extremo derecho | La propia consulta |
| Más de 60 tokens | Los tokens se agrupan de pocos en pocos y se muestra el valor máximo de cada grupo |
| Clic en una fila | Elige esa cabeza |

#### Texto de ayuda

Cada vista muestra este texto:

| Vista | Texto (español) | Inglés |
| --- | --- | --- |
| Arcos | Cada columna es un token en caché, el más antiguo a la izquierda. Pasa el cursor por una columna para ver su peso · haz clic para inspeccionar | Each column is one cached token, oldest on the left. Hover a column for its weight · click to inspect |
| Mapa de calor | Una fila por cabeza (o bloque), una columna por token en caché. Brillante = atención fuerte. Pasa el cursor por una celda · haz clic para inspeccionar | One row per head (or block), one column per cached token. Bright = strong attention. Hover a cell · click to inspect |
| Texto | Más brillante = más atención. Pasa el cursor por una palabra para ver su peso · haz clic para inspeccionar | Brighter = more attention. Hover a word for its weight · click to inspect |

Al final del panel está «Dónde estás» (el minidiagrama de la red; 1-9).

### 5-6. Arcos

#### Diagrama

```
rojo = peso · verde = parte de la salida (peso × |V|)
                  1 ␣Paris 41%
         ╭──────────────────────╮
     ╭───┼──────────╮   2 ␣of 12% │
 ────┴───┴──────────┴───────────●Q──    ← línea base (el más antiguo a la izquierda)
  ▌▎  ▌▎    ▌ ▎  ▎▌    ▌▎       ▌       ← rojo = peso, verde = barras de la parte
  T  h  e  c  a  p  i  t  a  l          ← tokens (texto vertical)
```

| Elemento | Contenido |
| --- | --- |
| Leyenda (encima del diagrama) | «rojo = peso» (red = weight). Con una cabeza elegida le sigue « · verde = parte de la salida (peso × \|V\|)» ( · green = share of the output (weight × \|V\|)) |
| Eje horizontal | Posición del token. El más antiguo a la izquierda |
| Q (círculo amarillo) | La consulta (el token actual), en el extremo derecho |
| Arcos | La atención de la consulta a cada clave. Los pesos altos son más gruesos y amarillos; los bajos, más finos y azules. Las claves más lejanas tienen arcos más altos |
| Barras rojas | Pesos de atención |
| Barras verdes | Parte de la salida (peso × longitud del vector de valor). Solo con una cabeza elegida |
| Etiquetas principales | «puesto token peso%» en los 8 tokens con más peso |
| Nombres de tokens abajo | Texto vertical. La consulta en amarillo, el token elegido resaltado, más brillantes cuanto más peso. Si no hay espacio se omiten y se muestra «N tokens: demasiados para etiquetarlos, pasa el cursor por una columna» |

Con Media elegida, en lugar de las barras verdes se muestra «Elige una cabeza para ver la parte del valor (la media de las cabezas no la tiene).» (Pick a head to see the value share (the mean of the heads has none).).

#### Casillas de MOSTRAR

El encabezado de la sección es «MOSTRAR» (SHOW).

| Casilla (español) | Inglés | Valor inicial | Activada |
| --- | --- | --- | --- |
| Arcos a todas las claves | Arcs to every key | Activada | Dibuja arcos a todas las claves. Desactivada, solo a las 8 primeras |
| Parte del valor (verde) | Value share (green) | Activada | Dibuja las barras verdes |
| Ocultar enlaces por debajo del 1 % | Hide links below 1% | Desactivada | No dibuja arcos con un peso inferior al 1 % |
| Etiquetar los 8 primeros | Label top 8 | Activada | Dibuja etiquetas para las 8 primeras claves |

#### Acciones

| Acción | Efecto |
| --- | --- |
| Pasar el ratón por una columna | «pos. 3 « capital» · peso 0.4123 (puesto 1) · parte 0.31» (la parte solo con una cabeza elegida). En inglés «pos 3 “ capital” · weight 0.4123 (rank 1) · share 0.31» |
| Clic en una columna | Abre la tarjeta de detalle de ese token (5-9) |

Las posiciones aún no calculadas muestran «aún no calculado para este token» (not computed yet for this token).

### 5-7. Mapa de calor

#### Diagrama

```
Cabeza × token · adónde mira « Paris», en cada cabeza
Bloque 5 · 12 cabezas × 10 tokens en caché. Haz clic en una celda para inspeccionarla y seleccionar esa fila.
         T  h  e  … (tokens)
 Media ■ □ □ ▪ …
 H0    ■ ● □ …
 H1    □ □ ■ ● …
 …
peso bajo ▁▂▃▅▇ alto · ● 3 primeros de cada fila
```

| Elemento | Contenido |
| --- | --- |
| Filas («Cabezas (este bloque)») | Media y H0 a H11 (H8 en SmolLM2) |
| Filas («Bloques (esta cabeza)») | B0 a B11 (B29 en SmolLM2): los pesos de la cabeza elegida (o la media) en cada bloque. Las filas de bloques no calculados son oscuras |
| Columnas | Los tokens de la caché (el más antiguo a la izquierda) |
| Brillo de la celda | El peso. Más brillante es mayor |
| ● | Las 3 primeras celdas de cada fila |
| Filas de cabezas con factor 0 | Se dibujan distinto |
| Leyenda | «peso bajo … alto · ● 3 primeros de cada fila» (weight low … high · ● top 3 of each row) |
| Nombres de columna | Se omiten si hay demasiados tokens, con «N tokens: demasiados para etiquetarlos, pasa el cursor por una celda» |

#### FILAS y ESCALA DE COLOR

| Control (español) | Inglés | Tipo | Valor inicial | Contenido |
| --- | --- | --- | --- | --- |
| FILAS | ROWS | Encabezado de sección | — | — |
| Cabezas (este bloque) | Heads (this block) | Botón de opción | Elegido | Las filas son todas las cabezas del bloque mostrado |
| Bloques (esta cabeza) | Blocks (this head) | Botón de opción | — | Las filas son todos los bloques |
| ESCALA DE COLOR | COLOR SCALE | Encabezado de sección | — | — |
| Por fila | Per row | Botón de opción | Elegido | El mayor valor de cada fila es el color más brillante |
| Común | Shared | Botón de opción | — | El mayor valor de toda la tabla es el color más brillante |
| Log | Log | Botón de opción | — | Muestra de 0.0001 a 1 en escala logarítmica |

Con «Por fila» y «Común», el brillo sigue la raíz cuadrada del valor.

#### Casillas de MOSTRAR

| Casilla (español) | Inglés | Valor inicial | Activada |
| --- | --- | --- | --- |
| Ocultar la posición 0 (sumidero) | Hide position 0 (sink) | Desactivada | Oscurece la columna del primer token y la deja fuera de la escala de color |
| Marcas de los 3 primeros | Top-3 markers | Activada | Pone ● en las 3 primeras celdas de cada fila |

#### Acciones

| Acción | Efecto |
| --- | --- |
| Pasar el ratón por una celda | Muestra la fila (cabeza o bloque), el token y el peso de esa celda |
| Clic en una celda | Abre la tarjeta de detalle de ese token y elige esa fila (esa cabeza con «Cabezas (este bloque)», ese bloque con «Bloques (esta cabeza)») |

### 5-8. Texto

#### Diagrama

```
Vista de texto · a qué presta atención « Paris»
Bloque 5 · cabeza 3 × 10 tokens en caché. Cuanto más brillante la palabra, más de su valor fluye a la salida.

  The capital¹ of France² is³ ?                     │ 10 CLAVES PRINCIPALES · CABEZA 3
                                                    │ 1 ␣capital #1  ▇▇▇▇ 41.2%
                                                    │ 2 ␣France  #3  ▇▇   20.1%
                                                    │ …
                                                    │ Top 5 = 82 % de la atención
                                                    │ SALIDA DE H3 · Σ peso × V
                                                    │ ▁▂▅▃▁▇… (64 valores)
```

| Elemento | Contenido |
| --- | --- |
| Cuerpo | Los tokens de la caché como texto (se conservan los saltos de línea). Cada token se tiñe de amarillo según su peso |
| Consulta | Se dibuja distinta, con «?» al final del texto |
| Tokens especiales | Se muestran tal cual |
| Más de 400 tokens | La letra se hace más pequeña |
| 10 CLAVES PRINCIPALES (TOP 10 KEYS) | La columna derecha. Bajo el encabezado «10 CLAVES PRINCIPALES · CABEZA 3»: puesto, token, posición (#número), barra y peso (%). Al pulsar una fila se abre la tarjeta de detalle |
| Top 5 = N % de la atención | La suma de los pesos de las 5 primeras claves (Top 5 = N% of the attention) |
| SALIDA DE H3 · Σ peso × V | Con una cabeza elegida, el vector de salida de la cabeza (64 valores) como barras pequeñas, con «64 valores mezclados de 10 tokens» debajo. Al pasar el ratón se ven todos los valores |

Con Media elegida, en lugar del vector de salida se muestra «Elige una cabeza para ver su vector de salida (la media de las cabezas no lo tiene).».

#### Casillas de MOSTRAR

| Casilla (español) | Inglés | Valor inicial | Activada |
| --- | --- | --- | --- |
| Números de puesto (top 5) | Rank numbers (top 5) | Activada | Pone los números 1 a 5 arriba a la derecha de los 5 primeros tokens |
| Mostrar ␣ espacios | Show ␣ spaces | Desactivada | Muestra los espacios como ␣ y los saltos de línea como ↵ |
| Peso en % | Weight as % | Desactivada | Pone el peso en % arriba a la derecha de los tokens con 1 % o más (en lugar de los números de puesto) |

#### Acciones

| Acción | Efecto |
| --- | --- |
| Pasar el ratón por una palabra | «pos. 3 « capital» · peso 0.4123» |
| Clic en una palabra | Abre la tarjeta de detalle (en Texto aparece arriba a la izquierda del escenario) |

### 5-9. Partes del escenario comunes a todas las vistas y tarjeta de detalle

#### Título y descripción

| Vista | Título (español) | Inglés | Final de la descripción |
| --- | --- | --- | --- |
| Arcos | Arcos de atención · adónde mira « Paris» | Attention arcs · where “ Paris” looks | Arcos más gruesos y amarillos = más peso. |
| Mapa de calor | Cabeza × token · adónde mira « Paris», en cada cabeza / Bloque × token · adónde mira « Paris», en cada bloque | Head × token · where “ Paris” looks, in every head / Block × token · …, in every block | Haz clic en una celda para inspeccionarla y seleccionar esa fila. |
| Texto | Vista de texto · a qué presta atención « Paris» | Text view · what “ Paris” pays attention to | Cuanto más brillante la palabra, más de su valor fluye a la salida. |

La primera mitad de la descripción tiene la forma «Bloque 5 · cabeza 3 × 10 tokens en caché.» (con Media, «media de las cabezas»; con filas de cabezas, «Bloque 5 · 12 cabezas»; con filas de bloques, «Cabeza 3 · 12 bloques»). El texto entre comillas es el token de consulta.

#### Avisos

| Condición | Aviso (español) | Botón |
| --- | --- | --- |
| El token actual aún no ha llegado al Softmax de este bloque | Este token aún no ha llegado al softmax del bloque 5, así que estos son los pesos del token anterior (ya en la caché). | Ejecutar hasta Bloque 5 › Softmax (Run to Block 5 › Softmax) |
| Siguiendo, y en la primera pasada del prompt la atención del bloque del Depurador aún no existe | El depurador está en el bloque 7, cuya atención para el prompt aún no se ha calculado: se muestra el bloque 6, el último completado. | Ejecutar hasta Bloque 7 › Softmax |
| No se ha calculado nada | No hay nada en caché antes de la primera pasada del prompt. | Ejecutar hasta Bloque N › Softmax |
| Sin seguir, y la atención del bloque elegido no se ha calculado | Bloque 9: la atención de este token aún no se ha calculado. | Ejecutar hasta Bloque 9 › Softmax |

Al pulsar el botón, el Depurador calcula hasta el Softmax de ese bloque (la página no cambia).

#### Medidores

```
Contexto 10 / 1,024 · Caché KV 720 KB · Claves comparadas 1,440 · Cálculo 312 ms · Consulta « Paris» pos. 9
```

| Elemento (español) | Inglés | Contenido |
| --- | --- | --- |
| Contexto | Context | Tokens actuales / límite de contexto. Amarillo desde el 80 %, rojo desde el 95 % |
| Caché KV | KV cache | El tamaño total de las claves y los valores de la caché (todos los bloques) |
| Claves comparadas | Keys compared | El número de productos escalares consulta·clave del token actual (claves × cabezas × bloques) |
| Cálculo | Compute | El tiempo de cálculo del último token generado (sin pausas) |
| Consulta | Query | El token de consulta y su posición (pos.) |

#### Tarjeta de detalle

Al hacer clic en un token del diagrama se abre en la parte superior derecha del escenario (superior izquierda en Texto). La × de arriba a la derecha la cierra (descripción emergente «Cerrar» / Close).

| Elemento (español) | Inglés | Contenido |
| --- | --- | --- |
| SELECCIÓN · H3 × « capital» (pos. 1) | SELECTED · H3 × “ capital” (pos 1) | La cabeza y el token elegidos |
| peso de atención | attention weight | El peso y el puesto (ejemplo «0.412», «puesto 1») |
| puntuación antes del softmax | score before softmax | La puntuación antes del Softmax (solo con una cabeza elegida) |
| en caché desde | cached since | «pasada del prompt» (prompt pass) o «token n.º 2», y «reutilizado 3×» (reused 3×) |
| Ver el cálculo ▾ / Ocultar el cálculo ▴ | Show calculation ▾ / Hide calculation ▴ | Botón de enlace. Abre o cierra el cálculo del peso elegido (abajo). Se recuerda entre visitas |
| K · cabeza 3 · 64 | K · head 3 · 64 | 64 barras del vector de clave (azul). En SmolLM2, «K · cabeza kv 1 · tras RoPE» |
| V · cabeza 3 · 64 | V · head 3 · 64 | 64 barras del vector de valor (verde) |
| LAS 12 CABEZAS PARA ESTE TOKEN | ALL 12 HEADS FOR THIS TOKEN | Un pequeño gráfico de barras con los pesos de todas las cabezas. La cabeza elegida se resalta y las de factor 0 se ven grises |
| Abrir Bloque 5 › Softmax en el Depurador ↗ | Open Block 5 › Softmax in the Debugger ↗ | Botón. Lleva el Depurador hasta el Softmax de ese bloque y abre la página Depurador |

- Con Media elegida se muestran K y V de la cabeza 0, con «Clave y valor de la cabeza 0: elige una cabeza para ver los suyos.».
- Cuando se muestran los pesos del token anterior, aparece «Pesos del token anterior (ver la nota en la escena).».
- Al pasar el ratón por las barras se muestran todos los valores como números.

##### Ver el cálculo (Show calculation)

Cómo salió el peso elegido de la fórmula estándar de atención, con los valores de esta ejecución. No se vuelve a muestrear nada; el producto escalar, las exponenciales y la suma se calculan en doble precisión para mostrarlos, y el redondeo (4 cifras significativas) solo se aplica en pantalla.

| Paso (español) | Texto en inglés | Contenido |
| --- | --- | --- |
| ① q · k (suma de 64 productos) | q · k (64 products added) | El producto escalar de la consulta (el token que se calcula) y la clave del token elegido, recalculado con Q y K de la caché |
| ② ÷ √d_k = ÷ 8 → puntuación | ÷ √d_k = ÷ 8 → score | El producto dividido por √d_k (√64 = 8 en ambos modelos). Debajo, «puntuación del modelo» (la que guardó el modelo y leyó el Softmax), con ✓ si coinciden |
| ③ exp(puntuación) | exp(score) | e elevado a la puntuación. Con puntuaciones grandes: «exp(puntuación − m)» (ver abajo) |
| ④ suma de exp en las N posiciones que este token puede leer | sum of exp over the N positions this token can read | La suma de ③ en todas las posiciones en caché 0..consulta (la máscara causal oculta las posteriores) |
| ⑤ peso = ③ ÷ ④ | weight = ③ ÷ ④ | El peso como número y porcentaje. Debajo, «peso del modelo» (la salida del Softmax), con ✓ si coinciden (≠ en rojo si no) |

- Si la mayor puntuación de la fila pasa de 30, se resta esa mayor puntuación m en cada exp y en la suma por igual: «Las puntuaciones son grandes, así que se resta la mayor de la fila, m = …, antes de exp, igual en cada exp y en la suma. El peso no cambia.»
- En SmolLM2: «Q y K se toman tras RoPE. La cabeza h lee la cabeza KV g, cuya clave comparte con las demás cabezas de su grupo.»
- Última línea: «Calculado en doble precisión con los valores de esta ejecución; solo se redondea al mostrarlo. ✓ = coincide con el valor del propio modelo.»
- El cálculo no se muestra, y una línea dice por qué, cuando la fórmula estándar no explicaría el peso mostrado:
  - Media elegida: «Elige una cabeza para ver el cálculo: la línea Avg es la media de varios softmax, no uno solo.»
  - Se muestran los pesos del token anterior: «Son los pesos del token anterior: el cálculo se muestra cuando este token llega al Softmax de este bloque.»
  - Una posición aún no calculada: «Esta posición aún no se ha calculado.»
  - La fórmula de Scores o Softmax del bloque está modificada (edición de fórmulas del Depurador): «La fórmula de Scores o Softmax de este bloque está modificada, así que la fórmula estándar no explica estos pesos.» Los cambios en otras operaciones (LayerNorm, Q·K·V, RoPE) no lo ocultan, porque el cálculo parte de los Q y K realmente usados.

---

## 6. 3D (Terraza de atención, Espiral KV, Filtro, Red neuronal)

### 6-1. Propósito e intención

La página 3D muestra en tres dimensiones los valores del mismo cálculo que el Depurador. Hay cuatro vistas.

| Vista (español) | Inglés | Descripción de una línea a la derecha de los botones (español) | Qué muestra |
| --- | --- | --- | --- |
| Terraza de atención | Attention terrace | Todas las cabezas a la vez: ¿qué tokens de la caché lee cada cabeza? | Los pesos de atención de todas las cabezas de un bloque, como pilares en un carril por cabeza, con las piezas de la caché KV delante |
| Espiral KV | KV spiral | Una cabeza paso a paso: compara la consulta con cada clave y luego mezcla los valores. | Para una cabeza: la caché apilada en espiral, la comparación de la consulta con las claves, los pesos, la mezcla de los valores y la salida |
| Filtro | Filter | La pasada completa de un token: cada bloque es una tela y el siguiente token, una gota que cae a través de ellas. | Todo el cálculo de un token, como una torre de telas apiladas, una por bloque |
| Red neuronal | Neural net | Toda la red a la vez: las neuronas MLP de cada bloque se encienden al calcular el token. | Toda la red como una torre, un piso por bloque: cabezas de atención, flujo residual y todas las neuronas MLP (6-9) |

Las descripciones en inglés son, por orden, «Every head at once: which cached tokens does each head read?», «One head step by step: compare the query with every key, then mix the values.» «The whole pass of one token: every block a cloth, the next token a drop falling through.» y «The whole network at once: every MLP neuron of each block lights up as the token is computed.».

#### Tooltip y arrastre

El tooltip (y la pista tenue debajo) no se muestra mientras se arrastra la vista. Tras un arrastre sigue oculto, aunque la escena se mueva bajo un puntero quieto, hasta que el puntero se mueva de nuevo. Clic y doble clic funcionan igual. Se aplica a todas las vistas 3D (Terraza de atención, Espiral KV, Filtro, Red 3D, vistas 3D de los estudios de Experimento).

### 6-2. Cuándo se muestra

| Estado | Qué se muestra |
| --- | --- |
| Modelo sin cargar | No se puede abrir, porque la pestaña no se puede pulsar |
| La primera vez que se abre | «Cargando la vista 3D…» antes de la página |
| Sin sesión | «Todavía no hay sesión» y «Primero empieza una ejecución desde Inicio. Las vistas 3D siguen al Depurador paso a paso.» |
| WebGL no disponible | No se dibuja nada en 3D. El registro guarda «WebGL is not available, the 3D view cannot be drawn» (kv3d, error) |
| Hay una sesión | La disposición que sigue |

Las teclas de paso (1-6) funcionan.

### 6-3. Cambiar de vista

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Terraza de atención / Espiral KV / Filtro / Red neuronal | Attention terrace / KV spiral / Filter / Neural net | Botones de elección | La última elegida; la primera vez, Terraza de atención | Cambia de vista. La vista elegida se guarda en `lsd.kv3d.view` |

### 6-4. Manejo de la escena 3D (común a las vistas)

| Acción | Efecto |
| --- | --- |
| Arrastrar con el botón izquierdo | Si la elección «Arrastrar» es «Girar», gira alrededor del centro; si es «Mover», desplaza toda la vista |
| Arrastrar con el botón derecho, o `Shift`+arrastrar | Lo contrario del botón izquierdo (mover si se gira, girar si se mueve) |
| Rueda del ratón | Acercar y alejar |
| Pasar el cursor | Muestra el token y el peso (el valor, en Filtro) |
| Clic | En la terraza y la espiral, selecciona ese token y lo muestra en «SELECCIÓN» de la columna derecha. En Filtro, muestra el valor o enfoca una tela |

#### Controles en la esquina superior izquierda del escenario

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Arrastrar | Drag | Solo texto | — | Nombre de los dos botones de elección siguientes |
| Mover | Move | Botón de elección | Elegido en la espiral y en Filtro | Hace que arrastrar con el botón izquierdo desplace la vista. Descripción emergente «Arrastrar con el botón izquierdo desplaza toda la vista (para llegar a las vueltas inferiores)» (en Filtro, «… (para llegar a los bloques inferiores)») |
| Girar | Rotate | Botón de elección | Elegido en la terraza | Hace que arrastrar con el botón izquierdo gire. Descripción emergente «Arrastrar con el botón izquierdo gira la vista alrededor de su centro» |
| Frente / Lado / Arriba | Front / Side / Top | Botones | Frente | Devuelve la cámara a una dirección fija |
| Seguir | Follow | Botón (encendido mientras está activo) | Activado | Solo en la Torre de Filtro. Encendido mientras la cámara sigue la gota de frente (en la Torre sustituye al botón Frente; solo se ofrecen Lado y Arriba). Solo este botón activa o desactiva el seguimiento: arrastrar o hacer zoom mueve la cámara solo hasta el siguiente paso, y luego vuelve a seguir. Lado y Arriba se desactivan mientras sigue. Desactivado con la vista fijada. Descripción emergente «Encendido: la cámara sigue la gota. Arrastrar o hacer zoom la mueve solo hasta el siguiente paso. Solo este botón activa o desactiva el seguimiento» |
| Modo de seguimiento | Follow mode | Botón de menú (las flechas siguen avanzando el Depurador) | Suave (o la elección guardada) | Solo en la Torre de Filtro. Cómo sigue la cámara a la gota, como la cámara de un juego sigue a un personaje. La cámara se acerca un poco en cada fotograma a donde quiere estar (sin depender de la tasa de fotogramas), así que no salta entre pasos; al elegir un modo, o al pulsar Seguir tras arrastrar, pasa a él suavemente. Opciones: «Suave» (De frente, deslizándose con un ligero retraso: la gota, los bloques de arriba y el siguiente); «Detrás» (Justo detrás y encima de la gota, siguiéndola por las telas); «Amplia» (Más lejos; solo se mueve cuando la gota se acerca al borde superior o inferior); «Órbita» (De frente, girando despacio alrededor de la torre mientras la gota baja); «Cine» (Como una película: bandas negras, teleobjetivo y, en cada bloque, un fundido a negro hacia un nuevo plano en movimiento (contrapicado, grúa, travelling lateral o acercamiento) con un rótulo; al final se aleja mostrando la taza). Se guarda en `lsd.kv3d.filter.follow`. Desactivado con la vista fijada. Con «Animar en cada paso» desactivado, todos los modos saltan. Descripción emergente «Cómo sigue la cámara a la gota» |
| 🔓 Fijar vista | 🔓 Lock view |
| 🔒 Vista fijada | 🔒 View locked |
| Deja la cámara donde la pusiste: los pasos y los nuevos tokens ya no la mueven (se recuerda para la próxima vez) | Keep the camera where you put it: stepping and new tokens no longer move it (remembered next time) |
| Desbloquear: la cámara vuelve a seguir la gota | Unlock: the camera follows the drop again |
| 🎯 Mirar la gota | 🎯 Watch the drop |
| Cómo sigue la cámara a la gota | How the camera follows the drop |
| Suave | Smooth |
| Detrás | Chase |
| Amplia | Wide |
| Órbita | Orbit |
| Cine | Cinematic |
| De frente, deslizándose con un ligero retraso: la gota, los bloques de arriba y el siguiente | From the front, gliding with a slight lag: the drop, the blocks above it and the next one |
| Justo detrás y encima de la gota, siguiéndola por las telas | Close behind and above the drop, trailing it across and down the cloths |
| Más lejos; solo se mueve cuando la gota se acerca al borde superior o inferior | Farther away; moves only when the drop nears the top or bottom of the picture |
| De frente, girando despacio alrededor de la torre mientras la gota baja | From the front, slowly turning around the tower as the drop goes down |
| Como una película: bandas negras, teleobjetivo y, en cada bloque, un fundido a negro hacia un nuevo plano en movimiento (contrapicado, grúa, travelling lateral o acercamiento) con un rótulo; al final se aleja mostrando la taza | Like a film: letterbox bars, a long lens, and at every block a fade through black to a new moving shot (low angle, crane, side dolly or push-in) with a caption; at the end a slow reveal of the cup |
| ESCENA 4 (rótulo de Cine) | SCENE 4 |
| Con la vista fijada, la cámara no se mueve pero gira para mirar la gota | While the view is locked, the camera stays where it is but turns to look at the drop |
| 🔓 Fijar vista / 🔒 Vista fijada | 🔓 Lock view / 🔒 View locked | Botón de alternancia | Desactivado (o el estado guardado) | Solo en la Torre de Filtro. Fija la cámara donde está: los pasos y los nuevos tokens ya no la mueven, y Seguir, Frente, Lado y Arriba se desactivan. Mientras está fijada se puede seguir arrastrando y usando la rueda, y se conserva la nueva vista. La vista se guarda en `lsd.kv3d.filter.lock` y se recupera la próxima vez. Al pulsarlo otra vez se desbloquea y la cámara vuelve a seguir la gota. Descripciones emergentes «Deja la cámara donde la pusiste: los pasos y los nuevos tokens ya no la mueven (se recuerda para la próxima vez)» / «Desbloquear: la cámara vuelve a seguir la gota» |
| 🎯 Mirar la gota | 🎯 Watch the drop | Botón de alternancia | Desactivado (o el estado guardado) | Solo aparece con la vista fijada. La cámara no cambia de posición pero gira suavemente para mirar la gota en cada paso (la taza una vez elegido el token). Se guarda en `lsd.kv3d.filter.aim`. Descripción emergente «Con la vista fijada, la cámara no se mueve pero gira para mirar la gota» |

La elección de Arrastrar se guarda por vista (`lsd.kv3d.drag.terrace`, `lsd.kv3d.drag.spiral`, `lsd.kv3d.drag.filter`).

Texto de ayuda del panel izquierdo (terraza y espiral): «Arrastra para girar · arrastra con el botón derecho o Shift+arrastrar para mover · rueda para hacer zoom · pasa el cursor para ver el token y el peso · haz clic para inspeccionar · Frente restaura la vista» (cuando la elección de Arrastrar es «Mover», la primera mitad dice «Arrastra para mover · arrastra con el botón derecho o Shift+arrastrar para girar»).

#### Animar en cada paso

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Animar en cada paso | Animate on each step | Casilla | Activada | Activada, cada paso se muestra con movimiento: los pilares crecen, la gota cae, etc. Desactivada, el estado siguiente se dibuja de inmediato. Mientras se avanzan muchos pasos seguidos (Continuar, etc.), el movimiento se omite aunque esté activada |

### 6-5. Terraza de atención

#### La escena

```
     fondo ← cabeza H11 ……… H1 H0 media → delante
        ┃ ┃ ┃▌┃ ┃ ┃▌┃   ← pilares (altura = peso)
        ┃ ┃ ┃▌┃ ┃ ┃▌┃
   ─────────────────────
   [K][K][K][K][K][Q]     ← raíl KV: piezas K azules
   [V][V][V][V][V]        ← piezas V verdes (la consulta es amarilla)
   tokens antiguos a la izquierda → tokens nuevos a la derecha
```

| Elemento | Contenido |
| --- | --- |
| Carril | Una fila por cabeza. El carril de la media, el más cercano, es la media de las cabezas cuyo factor no es 0 |
| Pilar | Uno por token de la caché. Su altura es el peso de esa cabeza para ese token |
| Raíl KV | Delante: una pieza K (clave) azul y una pieza V (valor) verde por token. La consulta es amarilla |
| Carril de una cabeza con factor 0 | Gris |
| Carril de la cabeza elegida | Resaltado |

| Elemento | Texto mostrado |
| --- | --- |
| Título | Terraza de atención · “ Paris” mira hacia atrás (Attention terrace · “ Paris” looks back) |
| Descripción | Bloque 5 · cada carril es una cabeza y cada pilar una posición en caché (0–9); altura del pilar = cuánto lee esa cabeza el token. Delante, la caché KV: una pieza K y una V por token. |

#### Panel izquierdo

| Control | Contenido |
| --- | --- |
| Sincronizar con el paso actual, BLOQUE (CAPA), CABEZA | Como en 2D (5-5). CABEZA empieza en «Media» |
| Carril de la media (Average lane) | Casilla, activada al inicio. Dibuja el carril de la media |
| Raíl KV (piezas K y V) (KV rail (K and V tiles)) | Casilla, activada al inicio. Dibuja las piezas de delante |
| Animar en cada paso | 6-4 |

#### Clic

Al hacer clic en un pilar o una pieza, ese token se muestra en «SELECCIÓN» de la columna derecha. Al hacer clic en un pilar, además se elige la cabeza de ese carril (la media, en el carril de la media).

#### Enlaces con la torre del Filtro, y cuándo cambia la terraza

| Elemento | Contenido |
| --- | --- |
| Línea «Depurador ahora» | Bajo «Sincronizar con el paso actual», en todas las vistas de esta página: «Depurador ahora: Bloque 2 › MLP subida. Estos pesos solo cambian cuando se ejecuta el Softmax de un bloque; próximo cambio: Bloque 3 › Softmax.» En un paso de Softmax: «Depurador ahora: Bloque 2 › Softmax. Los pesos mostrados se acaban de calcular.» Tras el Softmax del último bloque, el próximo cambio es «Bloque 0 › Softmax del siguiente token» |
| Ver el Bloque n en la torre del Filtro ↗ | Solo en la terraza, bajo el deslizador de bloque, con la nota «El mismo bloque en dos vistas: …». Cambia a ① Torre del Filtro, selecciona la tela de ese bloque (token más nuevo, su pico) y lleva la cámara a ella |
| Abierta desde el Filtro | Muestra el bloque desde el que se abrió (y el token clave y la cabeza, si se conocen). «Sincronizar con el paso actual» sigue activado solo si ese bloque es el que se está calculando |

### 6-6. Espiral KV

#### La escena

```
          ┌──────────────┐
          │ panel de salida │  ← la salida de la cabeza (Σ peso × V), una barra por valor
          └──────▲───────┘
                 ┊ líneas de puntos verdes (desde los valores con más peso)
     escalón 9 ─[K]───●Q───   ← esfera amarilla = la consulta, unida a cada clave por un tubo
     escalón 8 ─[K]──╱
     escalón 7 ─[K]─╱     ← sube en espiral, un escalón por token en caché
       [V]                  K arriba y V abajo en cada escalón
```

| Elemento | Contenido |
| --- | --- |
| Espiral | Los tokens de la caché se apilan hacia arriba, un escalón cada uno. K está arriba y V abajo en cada escalón |
| Esfera amarilla | La consulta (en el eje) |
| Tubos | Unen la consulta con cada clave. Su grosor y su color son el peso de atención |
| Líneas de puntos verdes | Desde los valores con más peso hasta el panel central |
| Panel central | La salida de la cabeza (Σ peso × V), una barra por valor. Etiqueta «salida de H3 = Σ peso × V (64 valores)» |
| Tres etapas bajo el escenario | «1 comparar Q con cada K», «2 softmax → pesos», «3 mezclar las V en la salida» (compare Q with every K / softmax → weights / mix the V into the output) |

| Elemento | Texto mostrado |
| --- | --- |
| Título | Espiral KV · cómo reúne “ Paris” su contexto (KV spiral · how “ Paris” gathers its context) |
| Descripción | Bloque 5 · cabeza 3 · la caché sube en espiral, un escalón por token. La consulta del eje se compara con cada clave; las coincidencias más fuertes llevan sus valores a la salida. |

#### Panel izquierdo

| Control | Contenido |
| --- | --- |
| Sincronizar con el paso actual, BLOQUE (CAPA), CABEZA | Como en 2D (5-5). CABEZA empieza en H0 |
| Pequeño gráfico por cabeza | Como en 2D (5-5). Pulsar una fila elige esa cabeza |
| Valores que fluyen a la salida (Values flowing into the output) | Casilla, activada al inicio. Dibuja las líneas de puntos verdes y el panel de salida |
| Ocultar enlaces por debajo del 1 % (Hide links below 1%) | Casilla, desactivada al inicio. No dibuja los tubos con un peso menor del 1 % |
| Animar en cada paso | 6-4 |

Con la media elegida, el panel de salida no se dibuja y se muestra «Elige una cabeza para ver su vector de salida (la media de las cabezas no lo tiene).».

### 6-7. Columna derecha (Terraza de atención y Espiral KV)

Se muestran estas tarjetas, de arriba abajo.

#### DÓNDE ESTÁS

El minidiagrama de la red (1-9).

#### VENTANA DE CONTEXTO (CONTEXT WINDOW)

| Elemento | Contenido |
| --- | --- |
| Gráfico de anillo | Uso del contexto. Verde; amarillo desde el 80 % y rojo desde el 95 % |
| Número | «10 / 1,024 tokens» (tokens usados / límite) |
| Leyenda | Normalmente «se vuelve ámbar al 80 % y rojo al 95 %». Cerca del límite, «cerca del límite: la generación se detiene a los 1,024 tokens» |

#### TAMAÑO DE LA CACHÉ KV (KV CACHE SIZE)

| Elemento | Contenido |
| --- | --- |
| Número grande | Tamaño total de las claves y los valores de todos los bloques que hay ahora en la caché (por ejemplo «720 KB») |
| Fila de celdas | Una celda por bloque. El bloque mostrado es amarillo. Al pasar el cursor, «Bloque 5: 60 KB» |
| Leyenda | «12 bloques (una celda cada uno, este bloque en amarillo) · 72 KB por token · contexto completo 72.0 MB» |

El tamaño por token es de 72 KB en GPT-2 (2 × 12 bloques × 12 cabezas × 64 dimensiones × 4 bytes) y de 45 KB en SmolLM2 (2 × 30 bloques × 3 cabezas K/V × 64 dimensiones × 4 bytes). Para el contexto completo, 72.0 MB en GPT-2 y 360.0 MB en SmolLM2.

#### ESTE TOKEN (THIS TOKEN)

| Elemento (español) | Inglés | Contenido |
| --- | --- | --- |
| tiempo de cálculo | compute time | Tiempo de cálculo del token recién generado (sin las pausas) |
| claves comparadas (q·k) | keys compared (q·k) | Claves × cabezas × bloques |
| valores mezclados | values mixed | Claves comparadas × dimensión de la cabeza (64) |
| Leyenda | — | «10 claves × 12 cabezas × 12 bloques · el tiempo no incluye las pausas» |

#### SELECCIÓN (SELECTED)

Los detalles del token pulsado. El contenido es el mismo que el de la tarjeta de detalle de 2D (5-9). En la espiral se añade el elemento «SALIDA DE H3 · Σ peso × V» (el vector de salida de la cabeza, en rojo). Si no se ha pulsado nada, se elige el token con el mayor peso. Si no se puede elegir ninguno, se muestra «Haz clic en un pilar o una pieza para ver su clave, su valor y sus pesos.» (Click a pillar or a tile to see its key, value and weights.).

### 6-8. Filtro

Filtro tiene dos vistas. Avanzar un paso no cambia de una a otra automáticamente.

| Vista (español) | Inglés | Contenido |
| --- | --- | --- |
| ① Torre | ① Tower | Una torre de telas apiladas, una por bloque, desde el embedding hasta la normalización final. Una gota (el siguiente token) cae desde arriba |
| ② Enfoque | ② Focus | Las operaciones del bloque que se está calculando hasta ahora, cada una como una tela grande |
| ③ Desglose | ③ Breakdown | Una tabla bloques × cabezas de cuánto empujó cada parte la palabra de salida, y una comprobación que apaga partes |
| ④ Una tela | ④ One cloth | Una sola tela, en grande |

#### ① Torre

```
   Filtro · el token n.º 3 gotea a través de 12 bloques
   ┌──────────┐  Embedding
   │～～～～～～│
   ├──────────┤  Bloque 0
   │～～～▲～～│  ← la gota (cae en el pico que reaccionó con más fuerza)
   ├──────────┤  Bloque 1   ← marco amarillo = el bloque que se está calculando (valores de la operación actual)
   │          │  ← los bloques a los que aún no se ha llegado son solo un marco
   …
   └──────────┘  Normalización final
      ●  ●  ●    ← los 5 mejores candidatos (gotas de tamaño proporcional a la probabilidad)
        ↓
      [taza]     ← cae la gota elegida; aquí se reúne la respuesta hasta ahora
```

| Elemento | Contenido |
| --- | --- |
| Tela | Una por salida de bloque (el flujo residual). Las filas son tokens, las columnas dimensiones, y la altura y el color el valor (rojo positivo, azul negativo). Recortada en el percentil 99; los picos recortados tienen la punta blanca |
| Nombres de las telas | «Embedding», «Bloque 0» … «Normalización final» (Embedding / Block 0 / Final norm) |
| Tela con marco amarillo | El bloque que se está calculando. Muestra los valores de la operación actual del Depurador (por ejemplo, los pesos de atención durante la operación Softmax) |
| Tela solo con marco | Un bloque al que el cálculo aún no ha llegado |
| Gota | El siguiente token. Cae, en la fila del token más reciente de la tela, en la dimensión con el mayor \|valor\| (en las operaciones de atención, en el token con la mayor puntuación o el mayor peso), con esa dimensión o ese token y el valor |
| Recorrido de la gota | Una línea amarilla desde lo alto de la torre hasta la gota. En cada bloque terminado pasa por un punto naranja (con un anillo) donde el nuevo token reaccionó más: a lo ancho de la tela, el token que más leyó en ese bloque (pesos de atención, media de las cabezas); en profundidad, la dimensión que ese bloque más cambió (salida del bloque menos entrada). En el embedding el punto está en el propio token nuevo, en su mayor \|valor\|. La línea y los puntos se dibujan por encima de las telas para que nunca queden ocultos |
| Rastros de tokens anteriores | Los recorridos de los últimos 3 tokens, como líneas finas azul pálido (cuanto más antiguos, más tenues). Se recuerdan mientras la página está abierta, para la ejecución actual |
| Los 5 mejores candidatos | Bajo la torre. Gotas de tamaño proporcional a la probabilidad |
| Taza | Una taza de vidrio de café con leche sobre un platillo. Cae el token elegido, y el café (espresso, leche, espuma) sube a medida que se generan tokens. Muestra el final de la respuesta hasta ahora (unos 60 caracteres). Al principio, «(aquí se reúne la respuesta)» ((the answer collects here)). Las partes antiguas se muestran como «… N tokens anteriores» |
| Rango mostrado | Los 48 tokens más recientes. Las dimensiones se agrupan en 96 columnas; cada columna dibuja el valor con el mayor \|valor\| de su rango |
| Título | Filtro · el token n.º 3 gotea a través de 12 bloques (Filter · token #3 drips through 12 blocks) |
| Descripción | Cada tela es la salida de un bloque (el flujo residual): una fila por token y una columna por dimensión. La tela amarilla es el bloque que se está calculando y muestra la operación actual. Bajo la torre cuelgan como gotas los candidatos al siguiente token; el elegido cae en la taza. |

Al principio la cámara sigue a la gota. En cada paso baja suavemente por la torre (unos 0,6 s, con aceleración y frenado), y como la separación de las telas no cambia, se ve como un viaje hacia abajo; la tela actual queda en la parte baja de la imagen con hasta 3 bloques terminados encima. Cuando la pasada llega a la normalización final, la cámara sigue bajando con la gota: al elegirse el siguiente token muestra la última tela, los candidatos y la taza, y la gota cae hasta tocar el café, se hunde del todo y las ondas se calman. Todos los modos de seguimiento terminan con la taza entera y la respuesta debajo. Con «Animar en cada paso» desactivado, o al avanzar muchos pasos de una vez, salta en lugar de deslizarse. Arrastrar o hacer zoom mueve la cámara solo hasta el siguiente paso; solo «Seguir» desactiva o reactiva el seguimiento. «🔓 Fijar vista» deja la cámara fija donde está (ver la tabla de la barra en 6-4).

#### Panel izquierdo de ① Torre

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| VISTA | VIEW | Encabezado de sección | — | — |
| ① Torre / ② Enfoque / ③ Desglose / ④ Una tela | ① Tower / ② Focus / ③ Breakdown / ④ One cloth | Botones de elección | ① Torre | Cambia la vista. Debajo: «Haz clic en la tela amarilla (el bloque que se está calculando) para enfocarla.» |
| Pequeña torre | — | Diagrama (botón) | — | Una barra horizontal por bloque. El bloque actual es amarillo y los calculados, de otro color. Llevan número Emb, Out, los bloques múltiplos de 5 y el bloque actual. Al pulsarla se vuelve a la Torre |
| Misma escala de altura para todos los bloques | Same height scale for all blocks | Casilla | Desactivada | Desactivada, cada tela tiene su propia escala de altura. Activada, todos los bloques se dibujan con la misma escala |
| Rastros de los últimos 3 tokens | Trails of the last 3 tokens | Casilla | Activada | Muestra los recorridos tenues de los últimos 3 tokens (solo en la Torre) |
| Animar en cada paso | Animate on each step | Casilla | Activada | 6-4 |
| Texto de ayuda | — | Solo texto | — | «Altura y color = valor (rojo +, azul −), recortado en el percentil 99 (puntas blancas). Filas = tokens (los 48 más recientes), columnas = dimensiones agrupadas por el mayor \|valor\|. Arrastra para mover · arrastra con el botón derecho o Shift+arrastrar para girar · rueda para hacer zoom · pasa el cursor para ver los valores.» |

#### Clic en ① Torre

| Dónde | Efecto |
| --- | --- |
| La tela amarilla | Cambia a ② Enfoque (descripción emergente «haz clic para enfocar esta tela») |
| Un pico de otra tela | Muestra la tela, el token, la dimensión y el valor en «SELECCIÓN» de la columna derecha |

#### ② Enfoque

| Elemento | Contenido |
| --- | --- |
| Telas | Las operaciones del bloque que se está calculando hasta ahora. La operación actual es una tela grande; las anteriores se apilan tenues encima (la más antigua arriba) |
| Barra de operaciones | Encima del escenario. Todas las operaciones de este token como cuadraditos del color de su tipo. La actual va resaltada y las aún no calculadas, pálidas. Al pasar el cursor, el nombre de la operación |
| Título | «← Torre» (← Tower; al pulsarlo se vuelve a la Torre) y luego «Bloque 5 ▸ Softmax» |
| Descripción | «Las operaciones de Bloque 5 hasta ahora, la más antigua arriba. La tela grande es la operación actual. Haz clic en un pico para leer su valor.» |
| Logits, Probabilidades, Muestreo | Barras de los 20 primeros tokens en lugar de una tela. La descripción añade « (un valor por token del vocabulario: los 20 primeros se muestran como barras)» |
| Rango mostrado | Las dimensiones se agrupan en 192 columnas |
| Cuando un paso cambia de bloque | Sigue en Enfoque y pasa a las operaciones del bloque siguiente |

#### Panel izquierdo de ② Enfoque

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| VISTA | VIEW | Botones de elección | — | Como en la Torre. Debajo: «Al avanzar se mantiene esta vista: la tela sigue al Depurador al siguiente bloque.» |
| CABEZA (OPERACIONES DE ATENCIÓN) | HEAD (ATTENTION OPS) | Encabezado de sección | — | — |
| Media / H0 … | Avg / H0 … | Botones de elección | H0 | Elige la cabeza usada para las telas de Puntuaciones de atención y Softmax. Si la operación actual es una de ellas, se muestra «Puntuaciones y Softmax tienen una matriz T × T por cabeza.»; si no, «Se usa cuando la operación actual es Puntuaciones de atención o Softmax.» |
| Animar en cada paso | Animate on each step | Casilla | Activada | 6-4 |

Al hacer clic en un pico de la tela grande, su valor se muestra en «SELECCIÓN» de la columna derecha.

#### ③ Desglose y color por efecto

Qué partes produjeron la palabra de salida. Disponible cuando este token llega a sus probabilidades (avanza hasta Logits o después); antes, las tarjetas dicen «Se muestra cuando este token llega a sus probabilidades (avanza hasta Logits o después).»

| Elemento (en español) | Etiqueta en inglés | Contenido |
| --- | --- | --- |
| EFECTO EN LA SALIDA (panel izquierdo, ① Torre y ③ Desglose) | EFFECT ON THE OUTPUT | Casilla «Colorear por efecto» (desactivada al inicio, se recuerda). «Medir para»: «la palabra «…»» (el token elegido, por defecto) o «frente al 2.º «…»» (la palabra menos el segundo candidato). Leyenda: verde «empujó la palabra hacia arriba», violeta «la empujó hacia abajo», gris «apenas importó (menos del 10 % del mayor)» |
| Puntuación | — | Lo que una parte (la atención de un bloque, su MLP o una cabeza) sumó al logit de la palabra, menos la media de todos los tokens, en la última posición (atribución directa al logit). La escala de la norma final se toma de la ejecución, así que las puntuaciones suman exactamente la diferencia de logits. Se calcula con valores ya registrados: sin pasada extra |
| Torre coloreada por efecto | coloured by effect | Cada tela se vuelve verde o violeta según la puntuación de su bloque (gris pálido si apenas importó) y lleva la etiqueta «Bloque 3 A +0.11 · M +0.14» (A = atención, M = MLP). El título lleva «coloreado por efecto». Cuando se elige el token, la cámara incluye también la taza, así que se ve caer la gota |
| PARTES QUE PRODUJERON «…» (columna derecha, Torre) | PARTS THAT MADE “…” | Partes que «empujaron hacia arriba» y «hacia abajo», con barra y puntuación; «suma +0.77 = diferencia de logits +0.77 ✓» (✗ si no coinciden); el resto (Embedding, steering, sesgo de la norma final). Botones «Apagar para comprobar…» (abre ③ Desglose y comprueba la Atn y el MLP de cada bloque) y «Por cabeza en ③ Desglose ›» |
| Candidatos al siguiente token | NEXT-TOKEN CANDIDATES | Con el color activado o en ③ Desglose, hacer clic en un candidato mide esa palabra |
| ③ Desglose: título | — | «③ Desglose · token #20: qué partes produjeron la palabra» |
| PUNTUACIÓN PARA «…», POR CABEZA | SCORE FOR “…”, PER HEAD | Tabla: una fila por bloque (B0, B1, …), una columna por cabeza (H0, …), luego «Atn» (suma de las cabezas del bloque más el sesgo de la proyección de salida) y «MLP». Las cabezas se colorean respecto a la mayor cabeza, Atn y MLP respecto a la mayor parte de bloque. Clic en una celda = elegir esa parte |
| APAGAR PARA COMPROBAR · «…» | SWITCH OFF TO CHECK · “…” | «Partes»: Atn y MLP de cada bloque, las cabezas de un bloque o todas las cabezas. «Sustituir por»: «0» (la salida de la parte pasa a 0) o «su media» (su media sobre los tokens de esta ejecución, sin el primero). «▶ Comprobar» sustituye cada parte por turno y vuelve a ejecutar la red desde ese bloque (los bloques anteriores se reutilizan); «Cancelar» lo detiene |
| Resultados | — | Columnas: parte, puntuación directa, probabilidad de la palabra apagada (temperatura 1), cambio (puntos, razón) y veredicto: «ayudó» (baja a 2/3 o menos), «la empujaba hacia abajo» (sube 1,5× o más), «ayudó indirectamente» (puntuación directa pequeña pero gran caída), «apenas importó». Clic en un encabezado para ordenar |
| PARTE ELEGIDA (columna derecha, ③ Desglose) | PICKED PART | La parte, su puntuación directa y su puesto, los tokens que más leyó una cabeza (última posición), el botón «Apagar esta parte para comprobar» y el resultado «Apagada: «…» a → b». Sin elección, «Haz clic en una celda de la tabla.» |
| Ventanas estrechas | — | Por debajo de 1100 px de ancho la tabla ocupa todo el ancho y los paneles laterales pasan debajo |

#### ④ Una tela

| Elemento | Contenido |
| --- | --- |
| Cómo abrirla | «Ver solo esta tela en grande ↗» bajo SELECCIÓN tras hacer clic en una tela de la Torre, o el botón ④ Una tela (la tela seleccionada, si no la actual) |
| Tela | Solo esa tela, en grande (192 columnas, como Enfoque), sin que la tapen las de arriba y abajo. Se actualiza con el Depurador al avanzar. Un bloque aún no calculado para este token muestra «Este bloque aún no se ha calculado para este token. …» |
| Título | «← Torre» (vuelve a la Torre) y luego «Bloque 2 ▸ Activación GELU» |
| QUÉ TELA (panel izquierdo) | El nombre de la tela, ▲ / ▼ (la tela de arriba / abajo) y un deslizador del Embedding a la normalización final |
| Clic en un pico | Muestra su valor bajo «SELECCIÓN» |

#### Enlaces con la Terraza de atención

La atención dentro del Bloque n de la torre es el Bloque n de la Terraza de atención.

| Botón | Dónde | Efecto |
| --- | --- | --- |
| Ver la atención del Bloque n en la Terraza de atención ↗ | SELECCIÓN (la tela de un bloque en la Torre, con una nota), DÓNDE ESTÁS (el bloque actual), el panel izquierdo de Enfoque (con la cabeza elegida) y el de Una tela | Cambia a la Terraza de atención en el Bloque n. Si la tela pulsada es Puntuaciones de atención o Softmax, ese token clave queda seleccionado |

#### Columna derecha (Filtro)

| Tarjeta (español) | Inglés | Contenido |
| --- | --- | --- |
| DÓNDE ESTÁS | WHERE YOU ARE | El minidiagrama de la red (1-9) |
| SELECCIÓN | SELECTED | Para el pico pulsado: tela (cloth), token y posición, dimensión (dimension) o clave (key), y valor (value). Una columna agrupada se muestra como «dims. 384–391 (mayor \|v\|)». Debajo, «Forma de la tela [9, 768] dibujada como 9 × 96.». Sin nada elegido, «Haz clic en una tela para leer un valor (la amarilla abre Enfoque).» (en Enfoque, «Haz clic en un pico de la tela grande para leer su valor.») |
| CANDIDATOS AL SIGUIENTE TOKEN | NEXT-TOKEN CANDIDATES | Cuando el cálculo de este token llega a las probabilidades, los mejores candidatos y sus probabilidades, con ✓ en el token elegido. Hasta entonces, «Se muestra cuando este token llega a las probabilidades (tras la normalización final).» |
| Posición (token y operación) | — | «token #3», «op. 53 / 149 · Softmax» y el botón «Abrir este paso en el Depurador ↗» (Open this step in the Debugger ↗; abre la página del Depurador; descripción emergente «Abrir el Depurador en esta operación»). En Enfoque, también el botón «Volver a la Torre» (Back to the Tower) |
| RECORRIDO DE LA GOTA | ROUTE OF THE DROP | Solo en la Torre. Una fila por bloque terminado: el bloque, el token más leído y su peso de atención («él mismo» en el embedding), y «dim 594 · -1.4457» (la dimensión que más cambió y el cambio). La fila más reciente queda a la vista. Hasta que termina el primer bloque, «Se completa a medida que la gota pasa por cada bloque.». Debajo: «Por bloque: el token que el nuevo token más leyó (peso de atención, media de las cabezas) y la dimensión que el bloque más cambió. La línea amarilla de la torre une esos puntos.» |

### 6-9. Red neuronal (Neural net)

Toda la red a la vez, como una torre con un piso por bloque, con los valores reales del token más nuevo (el token que se está calculando). Sirve para ver, mientras avanzas paso a paso, qué neuronas se activan con este token y de dónde reciben su entrada.

#### Título y leyenda

- Título: "Red neuronal · calculando "token" (token n.º n)".
- Texto debajo: cada piso es un bloque con sus H cabezas de atención, el flujo residual de D dimensiones y las F neuronas MLP del token más nuevo; los pisos se iluminan desde abajo al avanzar, el op actual va enmarcado en amarillo y los pisos grises aún no se han calculado.
- Leyenda bajo la escena: negativo (azul) · positivo (rojo) · aún no calculado (gris).

#### La torre

| Parte | Qué muestra |
| --- | --- |
| Piso | Un bloque. Los pisos se iluminan desde abajo a medida que se calcula el token |
| Cabezas de atención (izquierda) | Un cilindro por cabeza; altura = el tamaño (RMS) de la salida de la cabeza. Las cabezas desactivadas en la página Experimento llevan una marca. Al pasar el ratón: "cabeza h · tamaño de la salida (RMS) v" |
| Flujo residual (centro) | Una celda por dimensión: la salida del bloque, o el valor tras la mitad de atención mientras el bloque se calcula |
| Neuronas MLP (derecha) | Todas las neuronas del bloque (3.072 en GPT-2, 1.536 en SmolLM2). Altura y color = el valor tras GELU / SwiGLU, rojo positivo, azul negativo, escalado al percentil 99 de cada piso (o una sola escala para todos, abajo) |
| Planta baja | El embedding |
| Azotea | Los 5 mejores candidatos al siguiente token como barras; su lista aparece sobre la azotea en el orden de las barras |
| Marco amarillo | El bloque que se está calculando, con el nombre del op actual |
| Piso gris | Aún no calculado para este token. Haz clic para ejecutar hasta él |
| Nombre del bloque | Clic: mostrar solo los pisos hasta este bloque. Otro clic: todos los bloques |
| Nombres de columna sobre la torre | Se acortan o se ocultan cuando la torre está lejos, para no solaparse |
| Barras iluminadas | Con "Iluminarlas en la torre" activado, cada bloque calculado ilumina sus 5 neuronas MLP más activas según su puesto (la 1.ª la más brillante, la 5.ª apenas). Los pisos iluminados siguen así; el siguiente token vuelve a empezar desde abajo |

#### Ratón y teclas

| Acción | Efecto |
| --- | --- |
| Arrastrar con el botón izquierdo | Mueve o gira, según la opción "Arrastrar" (Mover la primera vez; se guarda en `lsd.net3d.drag`) |
| Arrastrar con el botón derecho, o `Mayús`+arrastrar | Lo contrario del botón izquierdo |
| Rueda del ratón | Acercar y alejar |
| Pasar el ratón | El valor de una neurona ("neurona MLP #n · valor v"), una dimensión o una cabeza. La ayuda de una neurona dice también "doble clic: fijar / quitar · clic derecho: menú" |
| Clic en una neurona MLP | La selecciona y dibuja sus conexiones más fuertes (abajo) |
| Doble clic en una neurona MLP | La fija con un pin o le quita el pin |
| Clic derecho | Abre un menú junto al cursor: "📌 Fijar esta neurona" o "✕ Quitar el pin", "Mostrar solo hasta el bloque l" o "Mostrar todos los bloques", "Elegir en 2D en el bloque l" o "Volver a 3D (Esc)". Se cierra al elegir, al hacer clic fuera, con la rueda, Esc o al cambiar el tamaño. Con la lista de pines llena, el elemento del pin lo avisa (20 como máximo) |
| `Mayús`+flechas | Mueven la neurona seleccionada a la vecina en la cuadrícula. Un pin que acabas de poner viaja con ella (saltando otros pines); los pines por los que solo pasa la selección se quedan donde están |
| `Mayús`+`RePág` / `AvPág` | La misma neurona un bloque arriba o abajo |
| `Alt`+flechas | Igual que `Mayús`, pero `Alt`+`←` es "Atrás" del navegador en otras páginas, así que `Mayús` es la costumbre más segura |

Controles arriba a la izquierda de la escena: **Arrastrar** Mover / Girar, luego **Todo** (ayuda "Mostrar toda la torre"), **Lado**, **Arriba**.

#### Columna izquierda

| Control (texto en la UI) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| La cámara va al bloque actual | Casilla | Activada | Mantiene tu ángulo y se desliza al bloque que se calcula (`lsd.net3d.follow`) |
| Misma escala de color en todos los bloques | Casilla | Desactivada | Compara los bloques con una sola escala en vez del percentil 99 de cada piso (`lsd.net3d.shared`) |
| Conexiones dibujadas (las más fuertes primero) | Botones 8 / 16 / 32 / 64 | 32 | Cuántas conexiones de la neurona seleccionada se dibujan (`lsd.net3d.links`) |
| Pisos mostrados | Menú | Todos los bloques | "Hasta el bloque l" oculta los pisos de encima, para que sus neuronas sean fáciles de pulsar |
| Separación entre pisos | Deslizador 0,5–2 | 1 | Separa los pisos (`lsd.net3d.spacing`) |
| Cómo usar la torre | Plegable | Cerrado | La lista de controles de ratón y teclado |
| Dónde estás | Mini red | — | Como en 1-9 |
| Elegir por número | Cuadro de texto + **Elegir** + **Fijar** | — | Un bloque y un número de neurona en un solo cuadro: `17 1353`, `17,1353` o `bloque 17 · #1353` (el formato de la lista, así se puede copiar y pegar). Una pista encima muestra un ejemplo y los rangos del modelo. Formato erróneo: "Escribe un bloque y un número de neurona, p. ej. 17 1353." Fuera de rango: los rangos válidos |

#### Columna derecha

Las tarjetas, de arriba abajo:

| Tarjeta | Contenido |
| --- | --- |
| Neurona seleccionada | Antes de elegir: "Haz clic en una neurona MLP (parte derecha de un piso) para ver sus conexiones más fuertes y sus pesos." Después: bloque y número, **Valor (tras la no linealidad)**, el valor anterior (**Antes de GELU** en GPT-2, **gate · up** en SmolLM2), **Entradas** y **Salidas** (las 5 más fuertes de cada una, peso × valor = contribución, por dimensión) y dos enlaces "Abrir <peso> <corte> en Pesos ↗". Botones: 📌 Fijar / ✕ Quitar, "Mostrar solo hasta el bloque l", "Elegir en 2D en el bloque l". Si el MLP del bloque aún no se ha calculado para este token: un aviso y "Ejecutar hasta el MLP del bloque l". Si el MLP está desactivado en la página Experimento: "Este MLP está desactivado en la página Experimento: su salida vale 0." × quita la selección; la selección se mantiene al ir a Pesos y volver |
| Neuronas fijadas (n/20) | Aparece cuando hay pines. Por pin: una casilla (dibujar sus conexiones en la torre con el color del pin; dos o tres a la vez se leen bien), su color, "bloque l · #n" (clic para seleccionar), ✎ (editar el bloque y el número ahí mismo: Enter aplica, Esc cancela; no acepta un pin que ya existe), el valor para el token que se calcula ("–" si su bloque aún no se ha calculado), × para quitarlo. × en el título quita todos. Los pines se mantienen entre pasos, tokens y reinicios y se guardan por tipo de modelo (`lsd.net3d.pins.<arch>`) |
| Neuronas fijadas · experimentos | 6-10 |
| Selecciones recientes | Las 10 últimas neuronas elegidas en esta ejecución, la más nueva primero, con su valor ahora, ✎ y un botón de pin. Clic para volver a seleccionarla. × en el título o un reinicio vacía la lista |
| Neuronas más activas | Un menú: "Seguir al depurador (ahora bloque l)" o un bloque. **Iluminarlas en la torre** (casilla, activada; `lsd.net3d.glow`). "Neuronas con \|valor\| > 1": cantidad / total. Las 5 neuronas con mayor \|valor\| (rojo o azul) para el token que se calcula, por puesto, con el color de su pin si lo tienen y un botón de pin; clic para seleccionar; al pasar el ratón por una fila, su barra brilla más. **📌 Fijar las 3 primeras** (desactivado, con la ayuda "Las 3 primeras ya están fijadas", si ya lo están). Antes de calcular el MLP del bloque: "Se muestra cuando se haya calculado el MLP de este bloque." |
| Qué se dibuja | Neuronas y dimensiones (puntos), pesos del modelo, conexiones dibujadas ahora (entradas + salidas). Solo se dibujan las conexiones más fuertes de la neurona seleccionada, porque hay demasiados pesos para dibujarlos todos |
| Candidatos al siguiente token | Los candidatos con su probabilidad (✓ = el token elegido) y **Abrir este paso en el Depurador ↗** |

#### Elegir en 2D

El bloque enfocado o seleccionado muestra un botón **Elegir en 2D** en la esquina del fondo de sus neuronas MLP (también en la tarjeta de la neurona seleccionada y en el menú del clic derecho). Gira ese piso hacia ti como una cuadrícula plana, con el número de la primera neurona de cada 4.ª fila a la izquierda. Haz clic en una celda para seleccionarla; los pines funcionan como en 3D (botón de la etiqueta, doble clic, clic derecho). **Volver a 3D (Esc)** o `Esc` devuelve la cámara a donde estaba.

#### Cuando la lista de pines está llena

Se pueden fijar hasta 20 neuronas. Con la lista llena, cualquier forma de fijar (📌 Fijar de la etiqueta, doble clic, el menú, Elegir por número, Fijar las 3 primeras) fija las que caben y muestra un aviso junto al ratón (sobre la torre si vino de una tecla): "n neuronas no se fijaron: la lista está llena (20 pines).", con **Quitar los n pines más antiguos y fijarlas** y **Dejar los pines como están**. Esc o un clic fuera lo cierra.

### 6-10. Neural net: experimentos con neuronas fijadas

Una tarjeta en la columna derecha de la vista Neural net, «Neuronas fijadas · experimentos». Usa todas las neuronas fijadas (marcadas o no), en el orden y con los colores de las fijaciones. El cálculo se hace en la CPU con modelos nuevos que comparten los pesos y llevan los cambios de la página Experiment de la ejecución (ablación, steering); la ejecución del depurador nunca cambia. Las entradas y los últimos resultados se guardan por ejecución mientras la página está cerrada.

| Control (texto en la UI) | Tipo | Por defecto | Efecto |
| --- | --- | --- | --- |
| Apagar / Comparar prompts | Pestañas | Apagar | Elige el experimento |
| Poner a 0 / Poner su media | Botones de opción | Poner a 0 | Solo Apagar. 0 = ablación a cero; media = cada neurona da su media sobre el texto en cada token (ablación por la media) |
| Ejecutar con N neuronas fijas | Botón | — | Lee el texto leído hasta ahora (prompt + tokens calculados, o el prompt antes del primer paso) dos veces: sin cambios y con las neuronas fijadas en el valor elegido en cada token. Desactivado sin neuronas fijadas o mientras calcula |
| B | Cuadro de texto (2 líneas) | vacío | Solo Comparar prompts. El segundo prompt. En una ejecución de chat se envuelve con la misma plantilla de chat y el mismo texto de sistema |
| Comparar | Botón | — | Lee A (el texto de la ejecución) y B y toma los valores de las neuronas fijadas en cada token. Desactivado sin neuronas fijadas, con B vacío o mientras calcula |
| Cancelar | Enlace | — | Aparece con «Calculando… pasada k / 2 (CPU)» mientras calcula; detiene el cálculo |

#### Resultado de Apagar

| Parte | Contenido |
| --- | --- |
| Valor en el último token → fijado en | Una fila por neurona: punto de color, «bloque l · #n», valor en el último token, → valor fijado (0 o la media) |
| Siguiente token tras «token» | Tabla Token / Antes / Fijado / Δ pt: los 8 tokens principales de cualquiera de los dos modelos, ordenados por la probabilidad antes (temperatura 1). ① = token principal antes, ★ = otro token principal después. Δ pt en puntos porcentuales, rojo = sube, azul = baja |
| Pie | Explica ①, ★ y Δ pt, y da la divergencia KL (nats) de las dos distribuciones |

#### Resultado de Comparar prompts

| Parte | Contenido |
| --- | --- |
| A (esta ejecución) | El final del texto de la ejecución (texto completo en la información emergente) |
| Tabla Bloque · # / A / B / B − A | El valor de cada neurona en el último token de cada prompt (3 cifras significativas; valor completo en la información emergente) |
| Tiras de barras | Por neurona, una fila para A y otra para B: una barra por token (los 40 más recientes), hacia arriba en color = positivo, hacia abajo en gris = negativo, ambas filas en una escala. El mayor \|valor\| tiene borde y se escribe bajo la fila («pico «token» valor»). Al pasar el ratón por una barra: «token i «texto» · valor» |

Un resultado se marca «Desactualizado: el texto, las neuronas fijadas o el ajuste cambiaron después. Vuelve a ejecutar.» cuando cambian el texto de la ejecución, las neuronas fijadas o el ajuste de Apagar. Los errores (por ejemplo, B no da tokens o se alcanza el límite de contexto) se muestran en una nota ámbar.

---

## 7. Pesos (Weights)

### 7-1. Propósito e intención

La página Pesos muestra todos los parámetros del modelo (pesos y sesgos). GPT-2 tiene 148 tensores (124,439,808 valores en total); SmolLM2 tiene 272 tensores (134,515,008 valores en total). Para un tensor muestra un mapa de calor de toda la matriz, un zoom de 48 × 48, la distribución y las estadísticas de los valores, los valores alrededor de una posición elegida y una descripción del papel de la matriz. Una función de seguimiento muestra automáticamente el peso que usa la operación actual del Depurador.

### 7-2. Cuándo se muestra

| Estado | Qué se muestra |
| --- | --- |
| Modelo sin cargar | No se puede abrir, porque la pestaña no se puede pulsar |
| Sin sesión | La lista de pesos y todas las vistas se pueden usar. La fila «Operación actual» no se muestra |
| Hay una sesión | Se muestra la fila «Operación actual» y, con el seguimiento activado, el peso de la operación actual |

Las teclas de paso (1-6) funcionan. Se desactivan mientras el campo de filtro tiene el foco.

### 7-3. Disposición

```
┌ Barra: nombre del peso [forma] · N valores | Matriz completa | Zoom 48 × 48 | ☑ Seguir al depurador | Seleccionado [fila, col] = valor ┐
├ Fila de la operación actual: Operación actual Bloque 5 · Proyección Q, K, V usa: [h.5.attn.c_attn.weight [768×2304]] [h.5.attn.c_attn.bias [2304]] ┤
├───────────────┬───────────────────────────────────────┬───────────────────┤
│ Izq.: Parámetros │ Centro: mapa de calor                    │ Der.: Distribución   │
│  [filtro]        │                                       ├───────────────────┤
│  wte 50257×768   │                                       │ Valores alrededor de │
│  wpe 1024×768    │                                       │ la selección         │
│  …              │ Haz clic para seleccionar un valor. …     ├───────────────────┤
│                  │                                       │ Qué hace esta matriz │
└───────────────┴───────────────────────────────────────┴───────────────────┘
```

### 7-4. Barra de herramientas

| Control (español) | Inglés | Tipo | Valor inicial | Contenido / efecto |
| --- | --- | --- | --- | --- |
| Nombre del peso y «[forma] · N valores» | `[shape] · N values` | Solo texto | `wte.weight` al principio (`embed_tokens.weight` en SmolLM2). El peso de la operación actual durante el seguimiento | El tensor mostrado |
| Matriz completa | Whole matrix | Botón de elección | Elegido | Muestra todo el tensor como un único mapa de calor |
| Zoom 48 × 48 | Zoom 48 × 48 | Botón de elección | — | Muestra 48 filas × 48 columnas alrededor de la posición elegida, una celda por parámetro. No se puede pulsar con un tensor de una dimensión |
| Seguir al depurador | Follow debugger | Casilla | Activada (o el valor guardado) | 7-5. Descripción emergente «Mostrar el peso que usa la operación en la que está detenido el depurador». El estado se guarda en `lsd.weightsFollow` |
| Seleccionado [fila, col] = valor | Selected [row, col] = value | Solo texto | [0, 0] | Posición y valor del parámetro elegido (6 decimales) |

### 7-5. Fila de la operación actual y seguimiento

Si hay una sesión, bajo la barra se muestra esta fila.

```
Operación actual Bloque 5 · Proyección Q, K, V usa: [h.5.attn.c_attn.weight [768×2304]] [h.5.attn.c_attn.bias [2304]]
```

| Elemento (español) | Inglés | Contenido / efecto |
| --- | --- | --- |
| Operación actual | Current op | Encabezado |
| Bloque 5 · Proyección Q, K, V | — | La operación actual del Depurador |
| usa: | uses: | — |
| Botones de pesos | — | Los pesos y sesgos (nombre y forma) que usa la operación. Al pulsar uno se muestra ese tensor. El que se está mostrando aparece brillante |
| sin pesos (esta operación solo hace aritmética con los valores) | no weights (this op only does arithmetic on the values) | Para una operación que no usa pesos. Con el seguimiento activado sigue «; se muestra el último peso usado, h.5.attn.c_attn.weight» |

Comportamiento con «Seguir al depurador» activado:

| Regla | Contenido |
| --- | --- |
| Tensor mostrado | El peso de la operación actual (el `.weight`; el sesgo si no lo hay) |
| Operaciones que no usan pesos | Sigue mostrándose el peso de la última operación que usó uno |
| Cuándo cambia | 0.2 segundos después de que un paso se detiene. No cambia mientras se mantiene pulsada una tecla ni mientras Continuar y similares están calculando |
| Con la pestaña del navegador en segundo plano | No cambia |
| Al cambiar | La posición elegida vuelve a [0, 0] |

### 7-6. Izquierda: Parámetros

| Control (español) | Inglés | Tipo | Contenido / efecto |
| --- | --- | --- | --- |
| Parámetros | Parameters | Solo texto | Encabezado |
| N tensores | N tensors | Solo texto | A la derecha del encabezado. 148 en GPT-2, 272 en SmolLM2 |
| Filtrar, p. ej. h.5.mlp | Filter, e.g. h.5.mlp | Campo de texto | Deja en la lista solo los tensores cuyo nombre contiene el texto escrito (sin distinguir mayúsculas). El ejemplo para SmolLM2 es `layers.5.mlp` |
| Fila de tensor | — | Botón | Nombre (sin el `.weight` final) y forma. Al pulsarla se muestra ese tensor. La fila mostrada va resaltada. Al cambiar la vista, la lista se desplaza para que la fila sea visible. Un nombre cortado se muestra entero en una descripción emergente |

#### Tensores de GPT-2 (un bloque; N es el número de bloque)

| Nombre | Forma | Contenido |
| --- | --- | --- |
| `h.N.ln_1.weight` / `h.N.ln_1.bias` | 768 / 768 | γ / β de LayerNorm 1 |
| `h.N.attn.c_attn.weight` | 768×2304 | Proyección Q, K, V |
| `h.N.attn.c_attn.bias` | 2304 | Sesgo de Q, K, V |
| `h.N.attn.c_proj.weight` / `.bias` | 768×768 / 768 | Proyección de salida de la atención |
| `h.N.ln_2.weight` / `h.N.ln_2.bias` | 768 / 768 | γ / β de LayerNorm 2 |
| `h.N.mlp.c_fc.weight` / `.bias` | 768×3072 / 3072 | Proyección de subida del MLP |
| `h.N.mlp.c_proj.weight` / `.bias` | 3072×768 / 768 | Proyección de bajada del MLP |

Tensores fuera de los bloques: `wte.weight` (50257×768), `wpe.weight` (1024×768), `ln_f.weight` (768), `ln_f.bias` (768). En total 12 × 12 + 4 = 148. Las matrices de GPT-2 se guardan como `[entrada, salida]` y se muestran tal cual.

#### Tensores de SmolLM2 (un bloque)

| Nombre | Forma | Contenido |
| --- | --- | --- |
| `layers.N.input_layernorm.weight` | 576 | γ de RMSNorm 1 |
| `layers.N.self_attn.q_proj.weight` | 576×576 | Proyección de consulta |
| `layers.N.self_attn.k_proj.weight` | 192×576 | Proyección de clave (3 cabezas) |
| `layers.N.self_attn.v_proj.weight` | 192×576 | Proyección de valor (3 cabezas) |
| `layers.N.self_attn.o_proj.weight` | 576×576 | Proyección de salida |
| `layers.N.post_attention_layernorm.weight` | 576 | γ de RMSNorm 2 |
| `layers.N.mlp.gate_proj.weight` | 1536×576 | Gate del MLP |
| `layers.N.mlp.up_proj.weight` | 1536×576 | Up del MLP |
| `layers.N.mlp.down_proj.weight` | 576×1536 | Down del MLP |

Tensores fuera de los bloques: `embed_tokens.weight` (49152×576), `norm.weight` (576). En total 30 × 9 + 2 = 272. No hay sesgos. Las matrices de SmolLM2 se guardan como `[salida, entrada]` y se muestran tal cual.

### 7-7. Centro: mapa de calor

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado (normal) | Mapa de calor | Heatmap | — |
| Encabezado (comprimido) | Comprimido: cada píxel muestra el mayor \|valor\| que cubre | Squeezed: each pixel shows the largest \|value\| it covers | Cuando se muestra entera una matriz de más de 600 filas o 1,200 columnas |
| Encabezado (zoom) | Filas 120–167, columnas 300–347 | Rows 120–167, columns 300–347 | El rango mostrado |
| A la derecha del encabezado | azul negativo · rojo positivo · ±0.123 (percentil 99) | blue negative · red positive · ±0.123 (99th pct.) | El valor de referencia de la escala de color |
| Separadores de columnas | Q / K / V | — | Cada 768 columnas en `c_attn.weight` de GPT-2 |
| Nota inferior | Haz clic para seleccionar un valor. En la vista de zoom cada celda es un parámetro. | Click to select a value. In the zoom view each cell is one parameter. | — |

- Un clic elige el parámetro de esa posición (en la vista comprimida, el parámetro más cercano al clic). Se actualizan «Seleccionado» en la barra y «Valores alrededor de la selección» a la derecha.
- En la vista de zoom, el rango mostrado sigue a la posición elegida cuando esta cambia.
- Un tensor de una dimensión se muestra como un mapa de calor largo y estrecho de una fila.
- El manejo y los colores comunes de los mapas de calor son los de 1-8.

### 7-8. Derecha: distribución, valores cercanos, papel

#### Distribución

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | Distribución | Distribution | — |
| A la derecha del encabezado | 1,769,472 valores | 1,769,472 values | Número de valores del tensor |
| Histograma | — | — | Recuentos en 48 intervalos del mínimo al máximo. Los intervalos por debajo de 0 son azules y los de 0 o más, rojos. Al pasar el cursor por una barra, «-0.123 … -0.098: 12345» (intervalo y recuento) |
| Estadísticas | mean · std · min · max | igual | Media, desviación típica, mínimo, máximo |

#### Valores alrededor de la selección

| Elemento | Contenido |
| --- | --- |
| Encabezado | Valores alrededor de la selección (Values around the selection) |
| Tabla | Los valores de 9 filas × 8 columnas alrededor de la posición elegida. Números de fila a la izquierda y de columna arriba. Fondo rojo para positivos y azul para negativos, más oscuro cuanto mayor es el valor absoluto. La celda elegida va resaltada |
| Clic en una celda | Elige ese parámetro y centra el rango de la tabla en él |

#### Qué hace esta matriz

Encabezado «Qué hace esta matriz» (What this matrix does). Una frase que describe el papel del tensor mostrado. El texto para cada nombre de tensor es el siguiente.

| Nombre (patrón) | Descripción (texto de la interfaz) |
| --- | --- |
| `wte` | Embedding de tokens: una fila de 768 números por token (50.257 filas). También se usa como matriz de salida que convierte el vector final en logits. |
| `wpe` | Embedding de posición: una fila de 768 números por posición (de 0 a 1023), que se suma al embedding del token. |
| `ln_N.weight`, `ln_f.weight` | Ganancia γ de LayerNorm: multiplica cada dimensión tras la normalización. |
| `ln_N.bias`, `ln_f.bias` | Sesgo β de LayerNorm: se suma a cada dimensión tras la normalización. |
| `c_attn.weight` | Proyección Q, K, V. Las columnas 0–767 forman la consulta, 768–1535 la clave y 1536–2303 el valor; cada una se divide en 12 cabezas de 64 columnas. |
| `c_attn.bias` | Sesgo que se suma a Q, K y V. |
| `attn.c_proj.weight` | Proyección de salida de la atención: mezcla las 12 cabezas (768 → 768). |
| `attn.c_proj.bias` | Sesgo de la proyección de salida de la atención. |
| `c_fc.weight` | Proyección de subida del MLP: cada una de las 3.072 columnas es el patrón de entrada de una neurona. |
| `c_fc.bias` | Sesgos de las neuronas del MLP (3.072). |
| `mlp.c_proj.weight` | Proyección de bajada del MLP: cada una de las 3.072 filas es lo que una neurona escribe de vuelta en el flujo residual. |
| `mlp.c_proj.bias` | Sesgo de la proyección de bajada del MLP. |
| `embed_tokens` | Embedding de tokens: una fila de 576 números por token (49.152 filas). También se usa como matriz de salida que convierte el vector final en logits. No hay embedding de posición: las posiciones entran mediante RoPE. |
| `input_layernorm` | Ganancia γ de RMSNorm 1: multiplica cada dimensión tras dividir por la raíz cuadrática media. RMSNorm no tiene sesgo β. |
| `post_attention_layernorm` | Ganancia γ de RMSNorm 2 (antes del MLP). Sin sesgo β. |
| `norm.weight` | Ganancia γ de la RMSNorm final, aplicada tras el último bloque. |
| `q_proj` | Proyección de consulta, guardada como [out, in] = [576, 576]: las filas 0–63 son la cabeza de consulta 0, 64–127 la cabeza 1, … (9 cabezas). |
| `k_proj` | Proyección de clave [192, 576]: solo 3 cabezas de clave de 64 filas (atención de consultas agrupadas); cada una la comparten 3 cabezas de consulta. |
| `v_proj` | Proyección de valor [192, 576]: 3 cabezas de valor de 64 filas, compartidas como las claves. |
| `o_proj` | Proyección de salida de la atención [576, 576]: mezcla las 9 cabezas. Las columnas h·64 a h·64+63 leen la cabeza h. |
| `gate_proj` | Gate del MLP [1536, 576]: cada fila es el patrón de compuerta de una neurona. El SiLU del resultado decide cuánto pasa del valor up. |
| `up_proj` | Up del MLP [1536, 576]: cada fila es el patrón de entrada de una neurona (el valor que deja pasar la compuerta). |
| `down_proj` | Down del MLP [576, 1536]: cada columna es lo que una neurona escribe de vuelta en el flujo residual. |

### 7-9. Otros lugares que abren la página Pesos

| Lugar | Control | Tensor que se abre |
| --- | --- | --- |
| Depurador | Botones de pesos de la fila del título (3-6) | El tensor de ese botón |
| Depurador | Nombres bajo «pesos usados» en la inspección (3-8) | El tensor con ese nombre |
| Red | Las filas wte, wpe, ln_f y logits de la izquierda (4-5) | El tensor de esa fila |
| Red | Las cajas con pesos del diagrama de bloque (4-6) | Ese tensor de ese bloque |

Al abrirla desde otra página se muestra el tensor indicado.

---

## 8. Análisis (Analysis)

### 8-1. Propósito e intención

La página Análisis resume el estado interno del modelo de tres maneras.

| Pestaña (español) | Inglés | Qué muestra |
| --- | --- | --- |
| Logit lens | Logit lens | Para cada posición de token, el mejor candidato al siguiente token y su probabilidad cuando la salida de cada bloque pasa por la normalización final y la matriz de salida |
| Todas las cabezas de atención | All attention heads | Las probabilidades de atención tras el Softmax de todas las cabezas de un bloque |
| Neuronas del MLP | MLP neurons | Los valores tras la función de activación del MLP de un bloque y las neuronas principales |

### 8-2. Cuándo se muestra

| Estado | Qué se muestra |
| --- | --- |
| Modelo sin cargar | No se puede abrir, porque la pestaña no se puede pulsar |
| Sin sesión | «Todavía no hay sesión» y «Primero empieza una ejecución desde Inicio.» (Start a run from Home first.) |
| Logit lens, antes de que alguna pasada haya llegado a la normalización final | «Primero ejecuta al menos una pasada completa (hasta la LayerNorm final).» (Run at least one full pass (to the Final LayerNorm) first.) |
| Todas las cabezas de atención, con la atención del bloque sin calcular | «Este bloque aún no se ha ejecutado.» (This block has not run yet.) |
| Neuronas del MLP, con el MLP del bloque sin calcular | «El MLP de este bloque aún no se ha ejecutado.» (This block's MLP has not run yet.) |

Las teclas de paso (1-6) funcionan.

### 8-3. Pestañas

| Control | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| Logit lens / Todas las cabezas de atención / Neuronas del MLP | Pestañas | Logit lens | Cambia la vista. Al ir a otra página y volver, se vuelve a Logit lens |

### 8-4. Logit lens

#### Disposición

```
Logit lens: la mejor apuesta para el siguiente token en cada capa   más verde = más seguro · última actualización: 1 columna nueva calculada, 9 reutilizadas
Cada celda envía … (descripción)
Las columnas NEW … (descripción)
┌────────────────────────────────────────────────────────┬──────────────────────────┐
│ bloque \ token    ␣The     ␣capital  ␣of     ␣France  ␣is   │ Top 5 de la celda bajo el │
│                  en caché en caché  en caché en caché nuevo │ cursor                    │
│ embedding         …                                       │  1 ␣Paris ▇▇▇▇ 41%        │
│ tras 0            …                                       │  2 ␣the   ▇▇   12%        │
│ …                                                         │  …                       │
│ 12 (salida)       …                          ␣Paris 41%    │                          │
└────────────────────────────────────────────────────────┴──────────────────────────┘
Columnas [5] [10] [16]   Cada celda puntúa los 50,257 tokens, así que las tablas anchas tardan unos segundos.
```

#### Encabezado y descripción

| Elemento | Texto (español) | Inglés |
| --- | --- | --- |
| Encabezado | Logit lens: la mejor apuesta para el siguiente token en cada capa | Logit lens: the top next-token guess at every layer |
| A la derecha del encabezado | más verde = más seguro | green = more confident |
| Mientras calcula | « · calculando la nueva columna…» | · computing the new column… |
| Tras una actualización | « · última actualización: 1 columna nueva calculada, 9 reutilizadas» | · last update: 1 new column computed, 9 reused |
| Descripción 1 | Cada celda envía el flujo residual de ese bloque directamente a través de la LayerNorm final y la matriz de salida. Los primeros bloques suelen repetir la entrada; la respuesta se forma en los últimos. (En SmolLM2, «RMSNorm final») | Each cell sends the residual stream at that block straight through the final LayerNorm and the output matrix. … |
| Descripción 2 | Las columnas NEW las calculó el modelo en la última pasada. Las columnas CACHED (en gris) son tokens anteriores: el modelo reutiliza sus valores guardados en lugar de recalcularlos, así que sus celdas no cambian. Así funciona la caché KV. | NEW columns were computed by the model in the latest pass. CACHED columns (greyed) … |

#### Tabla

| Elemento | Contenido |
| --- | --- |
| Celda superior izquierda | bloque \ token (block \ token) |
| Columnas | Tantas posiciones como indique «Columnas», terminando en el token más reciente. El encabezado de cada columna es ese token. El resultado de predecir el siguiente token en esa posición |
| Etiquetas de columna | nuevo (new; marco verde; calculada en la última pasada) / en caché (cached; gris; calculada para un token anterior) |
| Filas | De arriba abajo: «embedding», «tras 0» (after 0), «tras 1» …; la última fila es «12 (salida)» (12 (output); «30 (salida)» en SmolLM2). La última fila va en negrita y es igual a la predicción real del modelo |
| Celda | El token candidato principal en esa posición y capa, y su probabilidad (%). Cuanto más oscuro es el fondo verde, mayor es la probabilidad. Las celdas con probabilidad alta tienen el texto negro |
| Pasar el cursor por una celda | El panel derecho muestra los 5 mejores candidatos de esa celda (barras y probabilidades) |

El encabezado del panel derecho es «Top 5 de la celda bajo el cursor» (Top 5 for the hovered cell); sin nada bajo el cursor muestra «Pasa el cursor por una celda.» (Hover a cell.).

#### Columnas

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Columnas | Columns | Solo texto | — | Encabezado |
| 5 / 10 / 16 | igual | Botones de elección | 10 | Cambia el número de columnas mostradas |
| Cada celda puntúa los 50,257 tokens, así que las tablas anchas tardan unos segundos. | Each cell scores all 50,257 tokens, so wide tables take a few seconds. | Solo texto | — | 49,152 en SmolLM2 |

Las columnas calculadas se conservan; cuando se genera un token nuevo, solo se calcula la columna nueva.

#### Tokens especiales en la tabla

Una celda cuya primera opción es un token especial (`<|endoftext|>`, `<|im_end|>` …) lleva un marco punteado sin etiqueta (las celdas son estrechas). Al pasar el cursor se muestran su ID y su significado. La lista «Top 5 de la celda bajo el cursor» muestra la etiqueta como en el Depurador (3-10).

#### Seguir un token

La tarjeta **Seguir un token** de la columna derecha (bajo el top 5) recibe un token: escríbelo y pulsa **Seguir** o Intro (el espacio inicial forma parte del token, así que ` Ottawa` y `Ottawa` son distintos; `#N` elige el token con id N), o pulsa **⌖** junto a un token del top 5. Un texto de más de un token da un error que dice cuántos tokens son. Mientras se sigue un token:

- cada celda muestra **⌖N**, el puesto del token en todo el vocabulario en esa profundidad y posición;
- una tabla muestra, para la columna elegida (al principio la última; haz clic en el encabezado de otra columna para cambiarla), cada profundidad (0 = embedding, n = tras el bloque n − 1, la última = salida) con la probabilidad y el puesto del token. Por debajo de 0.01 % la probabilidad se muestra como «<0.01%» (no es cero), y el puesto dice cuánto ha bajado;
- **Dejar de seguir** lo termina. El token seguido se comparte con la página Experimento (9-7) y se suelta al cargar otro modelo.

### 8-5. Todas las cabezas de atención

#### Disposición

```
Bloque 5: probabilidades de atención de las 12 cabezas (siguiendo al depurador)        10 tokens
[Seguir al depurador] [0] [1] [2] … [11]
┌Cabeza 0─┐ ┌Cabeza 1─┐ ┌Cabeza 2─┐ ┌Cabeza 3─┐ …
│ ◣       │ │ ◣       │ │ ◣       │ │ ◣       │
└─────────┘ └─────────┘ └─────────┘ └─────────┘
(descripción)
```

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | Bloque 5: probabilidades de atención de las 12 cabezas (durante el seguimiento se añade « (siguiendo al depurador)» al final) | Block 5: attention probabilities of all 12 heads | — |
| A la derecha del encabezado | 10 tokens | 10 tokens | Número de tokens |
| Mapas de calor pequeños | Cabeza 3 (en SmolLM2, «Cabeza 3 · lee la cabeza K/V 1») | Head 3 · reads K/V head 1 | Las probabilidades tras el Softmax de cada cabeza. Las filas son el token que atiende y las columnas el token atendido; la parte superior derecha está enmascarada. En SmolLM2 el marco tiene el color del grupo GQA |
| Nota de la caché | Las filas grises son tokens anteriores reutilizados de la caché; las filas bajo la línea verde se calcularon en la última pasada. | Grey rows are earlier tokens reused from the cache; … | A partir del segundo token |
| Nota GQA (SmolLM2) | Atención de consultas agrupadas: las cabezas con el mismo color de marco comparten una cabeza de clave/valor (3 cabezas de consulta por cabeza K/V). Leen las mismas claves, pero pueden atender de forma distinta. | — | — |
| Nota de patrones | Busca patrones: una diagonal brillante justo debajo de la principal = cabeza de «token anterior»; una primera columna brillante = atención al primer token (a menudo se usa como lugar de descanso). | — | — |

#### Elegir el bloque

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Seguir al depurador | Follow debugger | Botón de elección | Elegido | Muestra el bloque en el que está el Depurador. Fuera de un bloque, el último bloque en el que estuvo |
| 0 a 11 (0 a 29 en SmolLM2) | igual | Botones de elección | — | Fija la vista en ese bloque |

### 8-6. Neuronas del MLP

#### Disposición

```
MLP del bloque 5: neuronas más activas tras GELU (siguiendo al depurador)   41 de 3,072 neuronas por encima de 0,5
[Seguir al depurador] [0] [1] … [11]
▁▁▁▂▁▇▁▁▁▃▁ … (todas las neuronas, mapa de calor de una fila)       │ Posición del token
#1234  ▇▇▇▇▇▇▇  3.21                                       │ [␣The][␣capital]…[␣is]
#567   ▇▇▇▇▇    2.40                                       │
… (las 20 principales)                                        │ (descripción)
```

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | MLP del bloque 5: neuronas más activas tras GELU («tras SwiGLU» en SmolLM2) | Block 5 MLP: most active neurons after GELU | Durante el seguimiento se añade « (siguiendo al depurador)» al final |
| A la derecha del encabezado | 41 de 3,072 neuronas por encima de 0,5 | 41 of 3,072 neurons above 0.5 | Número de neuronas con un valor mayor de 0.5 |
| Mapa de calor de una fila | — | — | Los valores de todas las neuronas (3,072 en GPT-2, 1,536 en SmolLM2) en la posición elegida |
| Lista principal | — | — | Las 20 neuronas con los valores más altos: número (#1234), barra, valor |
| Posición del token (panel derecho) | Posición del token | Token position | Una fila de fichas de token. Al pulsar una se pasa a los valores de esa posición. Por defecto, el último token |
| Descripción (GPT-2) | Cada neurona es una columna de mlp.c_fc.weight (su patrón de entrada) y una fila de mlp.c_proj.weight (lo que escribe de vuelta). Ábrelas en la página Pesos para ver los números reales. | — | — |
| Descripción (SmolLM2) | Cada neurona es una fila de mlp.gate_proj.weight y de mlp.up_proj.weight (sus patrones de entrada) y una columna de mlp.down_proj.weight (lo que escribe de vuelta). Ábrelas en la página Pesos para ver los números reales. | — | — |

La elección del bloque funciona como en Todas las cabezas de atención (8-5).

---

## 9. Experimento (Experiment)

### 9-1. Propósito e intención

La página Experimento interviene en el cálculo del modelo y muestra cómo cambian el texto generado y la probabilidad de cada token, comparados con el modelo sin modificar. Además ejecuta seis estudios de interpretabilidad muy conocidos, cada uno con una vista 3D (9-15 a 9-19, 9-23, 9-25), apaga por turnos cada cabeza (9-27) y mide el sumidero de atención (9-24). Las pestañas están agrupadas (9-2).

| Pestaña (español) | Inglés | Descripción emergente (español) | Intervención |
| --- | --- | --- | --- |
| Desactivar o escalar partes | Switch off or scale parts | Multiplica la salida de cabezas, atención o MLP por un factor (0 = desactivar) y compara con el modelo sin modificar | Multiplica por un factor la salida de las partes elegidas (cabezas de atención, toda la salida de atención de un bloque, el MLP de un bloque). El factor 0 desactiva la parte (ablación) |
| Sumar una dirección (steering) | Add a direction (steering) | Suma la diferencia de dos prompts al flujo residual en un bloque, con varias intensidades, y compara los textos | Construye un vector de dirección A − B a partir de dos cadenas cortas A y B, y lo suma con varias intensidades al flujo residual que entra en un bloque elegido |
| Atribución de logits | Logit attribution | Reparte el logit de la respuesta en la parte que cada cabeza y MLP escribió directamente (una ejecución) | Ninguna: reparte el logit de una ejecución entre las partes (9-16) |
| Cabezas de inducción | Induction heads | Pasa dos veces una secuencia aleatoria y busca las cabezas que copian lo que vino después la primera vez | Una secuencia aleatoria pasada dos veces; opcionalmente una cabeza desactivada (9-17) |
| Importancia de la entrada | Input importance | Oculta cada token del prompt por turnos y mira cuánto depende la respuesta de él | Cada token del prompt sustituido por un espacio o quitado, uno a uno (9-18) |
| Trayectoria residual | Residual trajectory | Dibuja cómo se mueve el vector interno de un token por los bloques, en sus tres direcciones principales | Ninguna: proyecta el flujo residual sobre sus direcciones principales (9-19) |
| Encontrar una dirección | Find a direction | Pasar dos grupos de frases, restar sus promedios en cada bloque y ver dónde los separa mejor | Ninguna: construye una dirección a partir de dos grupos de frases (9-21); luego se puede sumar en la pestaña Steering o dibujar en la pestaña Trayectoria residual |
| Apagar cada cabeza | Knock out each head | Apaga por turnos cada cabeza, cada capa de atención completa y cada MLP, y ordénalas por cuánto baja la respuesta | Cada cabeza, la atención completa de cada bloque y cada MLP puestos a 0 o a su media, uno a uno (9-27) |
| Sumidero de atención | Attention sink | Mira cuántas cabezas dejan su atención en el primer token, y qué pasa cuando el primer token cambia o se oculta | `<\|endoftext\|>` delante; el primer token oculto para todas las cabezas (9-24) |
| Memoria de hechos | Factual recall | Añadir ruido al sujeto de un hecho, devolver un lugar cada vez y ver dónde vuelve la respuesta (rastreo causal) | Ruido en los embeddings del sujeto; un lugar cada vez devuelto de la ejecución limpia (9-25) |
| Posición | Position | Poner la misma palabra en otras posiciones, cambiar el orden y ver cómo guarda el modelo las posiciones | Ninguna: la misma palabra en varias posiciones, dos órdenes de palabras y los embeddings de posición o RoPE en 3D (9-23) |
| Tokenización | Tokenization | Ver cómo se cortan en tokens distintas formas de escribir lo mismo, y pasar un texto cortado de forma inusual | Ninguna: ejecuta cada forma de escribir una vez; también puede pasar un texto como tokens inusuales (9-26) |
| Muestreo | Sampling | Generar muchas veces desde el mismo prompt con hasta tres ajustes de muestreo y comparar lo que sale | Ninguna: solo cambian los ajustes de muestreo y las semillas (9-22) |
| Destilación | Distillation | Dos alumnos (vectores de puntuaciones) aprenden la distribución del siguiente token del modelo en un prompt: uno solo de su primera respuesta, el otro de la distribución completa | Ninguna: el modelo solo se lee una vez (9-28) |
| ¿Y si…? (fórmulas) | What if (formulas) | Cambiar fórmulas del modelo y compararlo con el modelo original: textos, KL, entropía y puesto del siguiente token, el interior del modelo, un barrido de un número | Fórmulas de las operaciones elegidas, en un bloque o en todos (9-29) |

Las descripciones emergentes en inglés son, por orden, «Multiply the output of heads, attention or MLPs by a factor (0 = switch off) and compare with the unmodified model» y «Add the difference of two prompts to the residual stream at one block, with several strengths, and compare the texts».

### 9-2. Cuándo se muestra y reglas comunes

| Estado | Qué se muestra |
| --- | --- |
| Modelo sin cargar | No se puede abrir, porque la pestaña no se puede pulsar |
| Modelo cargado | Todos los controles se pueden usar, haya o no sesión |

| Regla | Contenido |
| --- | --- |
| Pestaña recordada | La pestaña elegida se guarda por modelo (`tab` en `lsd.experiment.<modelo>`) |
| Cambiar de pestaña durante una ejecución | Mientras haya cualquier ejecución en curso, las demás pestañas no se pueden pulsar |
| Las ejecuciones continúan | Una ejecución sigue aunque se pase a otra página, y sus resultados se conservan |
| Prompt | Usa el mismo texto (`lsd.text`) y el mismo formato de prompt (`lsd.chat.<modelo>`) que Inicio. Un cambio en cualquiera de las dos páginas se ve en ambas. Se usa el mensaje de sistema fijado en Inicio |
| Ajustes de generación | Usa la temperatura, Top-k, Top-p y semilla de Inicio. El máximo de tokens de salida es el valor propio de esta página (1 a 200, inicial 10). Con «Temperatura 0» activada, la temperatura es 0 |
| Ajustes guardados | Los ajustes de esta página se guardan por modelo en `lsd.experiment.<modelo>`; los factores de las partes, en `lsd.ablation.<modelo>` |
| Teclas | Las teclas de paso no funcionan (1-6) |
| Reutilización del resultado sin modificar | La salida del modelo sin modificar se conserva mientras el prompt y los ajustes no cambian, y la siguiente comparación la reutiliza |
| Errores | Un error durante una ejecución se muestra en rojo encima del área de resultados |

#### Fila de pestañas

```
┌ Apagar partes ─────────────────────────────────────────────────────────────────┐┌ Direcciones ─────────────────────┐┌ Leer el interior ──────────────────────────────────────────────────────────────────────────────────────────────────┐┌ Entrada ────────────────────────────────┐
│ [Desactivar o escalar partes] [Apagar cada cabeza] [Intercambiar valores (patching)] ││ [Sumar una dirección (steering)] [Encontrar una dirección] ││ [Atribución de logits] [Memoria de hechos] [Cabezas de inducción] [Sumidero de atención] [Trayectoria residual] ││ [Importancia de la entrada] [Posición] │
                                                         ⤓ Guardar CSV  Copiar tabla  ⤓ Guardar registro (n)  Borrar registro
```

Las pestañas están en siete grupos, en orden de aprendizaje, cada uno con un marco y un pequeño título: **Apagar partes**, **Cambiar fórmulas**, **Direcciones**, **Leer el interior**, **Entrada**, **Salida** y **Entrenar un alumno**. Un grupo que aún no tiene pestañas (Salida) no se muestra. Si la fila es demasiado estrecha, los grupos enteros pasan a la línea siguiente. En una ventana de hasta 600 px de ancho (un teléfono), un desplegable **Grupo** (cada grupo con su número de pestañas) sustituye a los títulos y solo se muestran las pestañas del grupo elegido; elegir un grupo abre su primera pestaña. Mientras hay una ejecución, el desplegable y las demás pestañas no se pueden usar.

La barra de herramientas y el área de debajo dependen de la pestaña elegida.

---

### 9-3. Disposición de la pestaña «Desactivar o escalar partes»

```
┌ Barra: ▶ Comparar | ✓ Temperatura 0 | Máx. de tokens de salida [10] | Un clic aplica [×0 (desactivar)][×0.5][×2][×−1][Factor 1.5] | Abrir en el Depurador | Volver a activar todo | estado ┐
├ Barra de progreso (solo durante la ejecución) ────────────────────────────────────────┤
├──────────────────────────────────┬────────────────────────────────────────────┤
│ Partes que desactivar o escalar      │ Resultados                                   │
│     0 1 2 … 11   Attn MLP          │  Texto generado (Sin modificar / Partes        │
│ B0  □ □ □ … □    □    □            │  desactivadas, Cambiado)                      │
│ B1  □ × □ … □    □    □            │  Probabilidad del token del modelo sin         │
│ …                                │  modificar, en cada posición                   │
│ Leyenda, nota, (SmolLM2) grupo K/V  │  Top 5 de la posición n.º N                    │
├──────────────────────────────────┤                                            │
│ Prompt (compartido con Inicio)      │                                            │
│ Ejemplo (tarea de objeto indirecto) │                                            │
│ Tokens · línea de ajustes           │                                            │
└──────────────────────────────────┴────────────────────────────────────────────┘
```

### 9-4. «Desactivar o escalar partes»: barra de herramientas

| Control (español) | Inglés | Tipo | Valor inicial / rango | Efecto | Cuándo no se puede pulsar |
| --- | --- | --- | --- | --- | --- |
| ▶ Comparar | ▶ Compare | Botón | — | Genera a partir del mismo prompt con el modelo sin modificar y con el modelo con los factores aplicados, y muestra los resultados a la derecha. Descripción emergente «Ejecutar con el mismo prompt el modelo sin modificar y el modelo con partes desactivadas, y compararlos». Durante la ejecución pasa a «■ Cancelar» | El prompt está vacío |
| ■ Cancelar | ■ Cancel | Botón | — | Detiene la ejecución. Los resultados no se actualizan | — |
| Temperatura 0 | Temperature 0 | Interruptor | Activado («✓ Temperatura 0») | Activado, ambos modelos toman siempre su token más probable. Desactivado, se usan la temperatura, Top-k y Top-p de Inicio. Descripción emergente «Temperatura 0: ambos modelos toman siempre su token más probable». Compartido con la pestaña de dirección | — |
| Máx. de tokens de salida | Max output tokens | Campo numérico (entero) | 10, rango 1 a 200 | Número de tokens que genera cada comparación. Distinto del valor homónimo de Inicio. Los valores mayores de 200 pasan a 200; un campo vacío pasa a 1 al perder el foco. Compartido con la pestaña de dirección | — |
| Un clic aplica | A click applies | Solo texto | — | Nombre del grupo de botones de elección siguiente. Descripción emergente «El factor por el que un clic multiplica la salida de la parte: 0 la desactiva, 1 la deja igual, 0,5 la debilita, 2 la refuerza, −1 la invierte. Rango de −5 a 5.» | — |
| ×0 (desactivar) | ×0 (off) | Botón de elección | Elegido | Un clic en la tabla pone el factor 0 | — |
| ×0.5 | ×0.5 | Botón de elección | — | Un clic en la tabla pone el factor 0.5 | — |
| ×2 | ×2 | Botón de elección | — | Un clic en la tabla pone el factor 2 | — |
| ×−1 | ×−1 | Botón de elección | — | Un clic en la tabla pone el factor −1 | — |
| Factor | Factor | Botón de elección + campo numérico | 1.5, rango −5 a 5, paso 0.1 | Al enfocar el campo o cambiar su valor, se elige este factor. El valor se limita a −5…5 y se redondea a 3 decimales | — |
| Abrir en el Depurador | Open in Debugger | Botón | — | 9-8 | Durante la ejecución (descripción emergente «Espera a que termine la ejecución»); prompt vacío («Escribe primero un prompt»). Descripción emergente cuando se puede pulsar: «Avanza paso a paso con estas partes desactivadas; los candidatos muestran al lado el modelo sin modificar» |
| Volver a activar todo | Switch all back on | Botón | — | Devuelve a 1 el factor de todas las partes. También desaparecen las etiquetas «Desactivado: …» / «Cambiado: …» de Inicio | No hay ninguna parte cambiada |
| Estado | — | Solo texto | — | Abajo | — |

El factor elegido se guarda como `scale` en `lsd.experiment.<modelo>`.

#### Indicador de estado

| Estado | Texto (español) | Inglés |
| --- | --- | --- |
| Nada cambiado | No hay nada desactivado ni escalado | Nothing switched off or scaled |
| Todos los factores son 0 | Etiqueta roja «Desactivado: cabezas 9.6, 9.9, 10.0» | Switched off: heads 9.6, 9.9, 10.0 |
| Algún factor distinto de 0 | Etiqueta roja «Cambiado: cabezas 9.6 ×0.5 · MLP del bloque 5 ×2» | Changed: … |
| En ejecución | El nombre de la etapa y « · token 3 de 10…» | «Unmodified model · token 3 of 10…» |

El formato de la lista de etiquetas es el mismo que en Inicio (2-5; más de 6 de un tipo se abrevian). Durante la ejecución, el nombre de la etapa cambia en este orden.

| Etapa (español) | Inglés |
| --- | --- |
| Modelo sin modificar | Unmodified model |
| Modelo con partes desactivadas | Model with parts switched off |
| Leyendo el texto sin modificar con partes desactivadas | Reading the unmodified text with parts switched off |

Cuando se reutiliza el resultado sin modificar, se omite la primera etapa.

#### Barra de progreso (común a ambas pestañas)

Se muestra bajo la barra de herramientas solo durante la ejecución.

| Elemento | Contenido |
| --- | --- |
| Barra | Progreso total. Se reparte por igual entre las etapas; dentro de una etapa avanza con la proporción de tokens terminados. Nunca retrocede |
| Texto (español) | «42 % · 3 s transcurridos · quedan unos 4 s». Los segundos restantes se muestran cuando el progreso supera el 3 % |
| Texto (inglés) | «42% · 3 s so far · about 4 s left» |
| Nombre | Progreso (Progress) |

### 9-5. «Desactivar o escalar partes»: la tabla de partes

#### Encabezado

| Elemento | Texto (español) | Inglés |
| --- | --- | --- |
| Encabezado | Partes que desactivar o escalar | Parts to switch off or scale |
| A la derecha del encabezado | 3 cabezas · 0 atención · 1 MLP | 3 heads · 0 attention · 1 MLP |

A la derecha del encabezado se cuentan las partes cambiadas de cada tipo.

#### Estructura de la tabla

| Elemento | Contenido |
| --- | --- |
| Filas | Bloques. Encabezados de fila B0 a B11 (B0 a B29 en SmolLM2) |
| Columnas | Cabezas 0 a 11 (0 a 8 en SmolLM2), un hueco, Attn (toda la salida de atención del bloque) y MLP (el MLP del bloque) |
| Color de los encabezados de las columnas de cabeza | En SmolLM2, el color del grupo GQA. El subrayado de las celdas tiene el mismo color |
| Texto de la celda | El factor 1 (sin cambios) está vacío. El factor 0 es «×». Los demás son números (0.5 es «.5», −1 es «−1», −0.5 es «−.5») |
| Color de la celda | Los cuatro tipos de la leyenda de abajo |

#### Clic

| Dónde | Efecto | Descripción emergente (español) |
| --- | --- | --- |
| Una celda de cabeza | Pone el factor elegido en esa cabeza de ese bloque. Si ya tiene ese factor, lo devuelve a 1 | Bloque 9, cabeza 6 (con el factor actual: « (desactivada)» para 0; si no, como « (×0.5)») |
| Un encabezado de columna de cabeza (0 a 11) | Pone el factor elegido en esa cabeza en todos los bloques. Si todos los bloques ya tienen ese factor, los devuelve todos a 1 | Cabeza 3 en todos los bloques (SmolLM2 añade « (grupo K/V 1)») |
| Un encabezado de fila (B0 …) | Pone todas las cabezas de ese bloque con la misma regla | Todas las cabezas del bloque 5 |
| Una celda Attn | Pone el factor elegido en toda la salida de atención de ese bloque. Si ya tiene ese factor, la devuelve | Toda la salida de atención del bloque 5 |
| Una celda MLP | Pone el MLP de ese bloque con la misma regla | MLP del bloque 5 |

Las descripciones emergentes en inglés son, por orden, «Block 9, head 6 (off)», «Head 3 in every block (K/V group 1)», «All heads of block 5», «Whole attention output of block 5» y «MLP of block 5».

#### Leyenda y nota

| Leyenda (español) | Inglés | Factor |
| --- | --- | --- |
| desactivada (×0) | off (×0) | 0 |
| más débil (0 a 1) | weaker (0 to 1) | Mayor que 0 y menor que 1 |
| más fuerte (más de 1) | stronger (over 1) | Mayor que 1 |
| invertida (menos de 0) | turned around (below 0) | Menor que 0 |

Nota bajo la leyenda:

> Haz clic en una celda para multiplicar la salida de esa cabeza por el factor elegido arriba (× = 0, desactivada). Otro clic con el mismo factor la devuelve a su estado. Haz clic en un número de bloque para todas sus cabezas, o en un número de cabeza para esa cabeza en todos los bloques. **Attn** cambia toda la salida de atención de un bloque, **MLP** su MLP. Las conexiones residuales se mantienen.

#### Interruptor de grupo K/V (solo SmolLM2)

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Un clic cambia todo el grupo K/V (3 cabezas) | Click switches the whole K/V group (3 heads) | Interruptor | Desactivado | Activado, un clic en una celda de cabeza pone el factor, con la misma regla, en las tres cabezas que comparten una cabeza de clave/valor. Activado, se muestra «✓» delante |

#### Dónde se aplica el factor

| Parte | Valor que se multiplica |
| --- | --- |
| Cabeza (l, h) | Las 64 columnas de la cabeza h en la «Suma ponderada de valores» del bloque l, antes de la proyección de salida. El patrón de atención (Softmax) no cambia |
| Attn (bloque l) | El resultado de la proyección de salida de la atención del bloque l (con el sesgo, en GPT-2) |
| MLP (bloque l) | El resultado de la proyección de bajada del MLP del bloque l (con el sesgo, en GPT-2) |

Las conexiones residuales no cambian. Los factores son fijos durante una ejecución; las filas de la caché calculadas para tokens anteriores se calcularon con los mismos factores.

### 9-6. «Desactivar o escalar partes»: prompt

| Control (español) | Inglés | Tipo | Contenido / efecto |
| --- | --- | --- | --- |
| Prompt | Prompt | Solo texto | Encabezado |
| N tokens · compartido con Inicio | N tokens · shared with Home | Solo texto | A la derecha del encabezado |
| Plantilla de chat / Texto sin plantilla | Chat template / Raw text | Botones de elección | Solo SmolLM2. El mismo valor que el formato del prompt de Inicio |
| Campo del prompt | — | Área de texto | El mismo texto que Inicio. Texto de ejemplo «Una pregunta en inglés» (chat) / «El comienzo de un texto en inglés» (texto sin plantilla) |
| Ejemplo | Example | Solo texto | Encabezado del ejemplo. A su derecha, «objeto indirecto: ¿quién recibe la bebida?» (indirect object: who gets the drink?) |
| “When Mary and John went to the store, John gave a drink to” | igual | Botón | Pone esta frase en el prompt. En SmolLM2 cambia a texto sin plantilla |
| … y desactiva las cabezas name mover 9.6, 9.9, 10.0 | … and switch off the name mover heads 9.6, 9.9, 10.0 | Botón (solo GPT-2) | Pone la frase de arriba en el prompt y sustituye los ajustes de las partes por el factor 0 solo en las cabezas 9.6, 9.9 y 10.0 |
| … y desactiva las cabezas S-inhibition 7.3, 7.9, 8.6, 8.10 | … and switch off the S-inhibition heads 7.3, 7.9, 8.6, 8.10 | Botón (solo GPT-2) | Pone la frase de arriba en el prompt y sustituye los ajustes de las partes por el factor 0 solo en las cabezas 7.3, 7.9, 8.6 y 8.10 |
| Fichas de tokens | — | Solo texto | Los tokens del prompt |
| Línea de ajustes | — | Solo texto | Abajo |

«9.6» significa la cabeza 6 del bloque 9.

Nota bajo el ejemplo (GPT-2):

> Una tarea clásica de la investigación en interpretabilidad: GPT-2 small responde « Mary» (44,6 %). Wang et al. (2022) encontraron las cabezas que lo hacen.
> · **cabezas name mover 9.6, 9.9, 10.0**: Copian el nombre «Mary» a la salida. Desactivadas: p(« Mary») baja del 44,6 % al 25,2 % y « them» pasa a ser el primer token.
> · **cabezas S-inhibition 7.3, 7.9, 8.6, 8.10**: Indican a las name movers que ignoren el nombre repetido «John». Desactivadas: p(« Mary») baja al 34,2 % y p(« John») sube del 6,0 % al 15,5 %.
> Desactivar solo 9.6 y 9.9 sube un poco p(« Mary») (47,5 %): otras cabezas toman el relevo. Desactivar cabezas poniéndolas a 0 es una herramienta tosca, y eso también se puede ver aquí.

Nota bajo el ejemplo (SmolLM2): «Una tarea clásica de la investigación en interpretabilidad, estudiada con GPT-2 small. Desactiva cabezas y mira cuáles cambian la respuesta « Mary».»

Línea de ajustes (ambas pestañas):

| Condición | Texto (español) |
| --- | --- |
| Temperatura 0 activada, o temperatura 0 | Ajustes: temperatura 0 (voraz) · semilla 42 · máx. 10 tokens de salida. Los ajustes de muestreo vienen de Inicio; ambas ejecuciones usan la misma semilla, así que cualquier diferencia viene de las partes que cambiaste. |
| En otro caso | Ajustes: temperatura 0.8 · top-k 40 · top-p 0.95 · semilla 42 · máx. 10 tokens de salida. (El resto igual. Con Top-k 0, «top-k desactivado») |

### 9-7. «Desactivar o escalar partes»: resultados

#### Antes de una comparación

Se muestran el encabezado «Resultados» (Results) y «Desactiva o escala algunas partes y pulsa **▶ Comparar**. Ambos modelos generan a partir del prompt; aquí se muestran los textos, la probabilidad de cada token y los mejores candidatos.»

#### Cuando los resultados están desfasados

Si después de una comparación cambian los factores de las partes, el prompt o los ajustes, se muestra un aviso amarillo encima de los resultados. Los resultados mostrados corresponden a las condiciones anteriores.

> Las partes, el prompt o los ajustes han cambiado desde esta comparación. Pulsa ▶ Comparar para actualizarla.

(En inglés: The parts, prompt or settings changed since this comparison. Press ▶ Compare to update it.)

#### Texto generado

```
Texto generado                 los textos difieren desde el token n.º 2 (en rojo) · 2.4 s
Sin modificar         [␣Mary] [.] …
Partes desactivadas   [␣them] [.] …
Desactivado: cabezas 9.6, 9.9, 10.0
```

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | Texto generado | Generated text | — |
| A la derecha del encabezado | «los dos textos son iguales» o «los textos difieren desde el token n.º 2 (en rojo)», y el tiempo empleado (segundos). Con GPU elegida en Ajustes: « · GPU» (azul) si la calculó la GPU, o « · CPU (falló la GPU)» (amarillo) si la GPU falló durante el trabajo y la CPU lo terminó | the two texts are the same / the texts differ from token #2 (red) | — |
| Etiqueta de la fila 1 | Sin modificar | Unmodified | Los tokens generados por el modelo sin modificar |
| Etiqueta de la fila 2 | Partes desactivadas (cuando todos los factores son 0) / Cambiado (cuando algún factor no es 0) | Parts off / Changed | Los tokens generados por el modelo con los factores aplicados |
| Colores de las fichas | — | — | El primer token distinto es rojo. Los anteriores, iguales en ambos, comparten un color. Los posteriores se muestran diferenciados |
| Línea inferior | «Desactivado: …» o «Cambiado: …» | — | La lista de partes usadas en la comparación (hasta 20 de cada tipo) |

#### Probabilidad del token del modelo sin modificar, en cada posición

```
■ sin modificar  ■ partes desactivadas · haz clic en una posición
 ┃▌  ┃▌  ┃ ▌ …
␣Mary  .   ␣She
44.6%  …
25.2%
KL 0.31
```

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | Probabilidad del token del modelo sin modificar, en cada posición | Probability of the unmodified model's token, at each position | — |
| Leyenda | «■ sin modificar» (azul) y «■ partes desactivadas · haz clic en una posición» (rojo; «cambiado · haz clic en una posición» cuando algún factor no es 0) | unmodified / parts off · click a position / changed · click a position | — |
| Pares de barras | — | — | Para cada token generado por el modelo sin modificar: su probabilidad en el modelo sin modificar (azul) y en el modelo con factores aplicados (rojo) |
| Bajo las barras | — | — | El token, la probabilidad sin modificar, la probabilidad cambiada y «KL 0.31» (la divergencia KL de las dos distribuciones completas; 0 significa idénticas) |
| Pasar el cursor por una barra | «#1 “ Mary”: 44.6% → 25.2% (−19.44 pp) · puesto #1 → #2 · KL 0.312» | igual | — |
| Clic en una barra | — | — | Elige esa posición y la muestra abajo en «Posición n.º N». Por defecto, la posición con la mayor KL |
| Nota | El modelo modificado lee el texto del modelo sin modificar, así que se pueden comparar todas las posiciones aunque los textos libres ya difieran. Bajo cada token: su probabilidad en el modelo sin modificar, en el modificado, y la divergencia KL (cuánto difieren las dos distribuciones completas; 0 = idénticas). Media 0.123, máxima en n.º 1. | — | La media y la máxima son valores de KL |

Formato de las probabilidades: desde el 99.5% como entero («100%»), desde el 10% con 1 decimal, por debajo con 2 decimales.

#### Top 5 en la posición n.º N

```
Posición n.º 1: « Mary»                  44.6% → 25.2% (−19.44 pp) · puesto #1 → #2 · KL 0.312 · temperatura 1
puesto  sin modificar   p      desactivadas   p
1       ␣Mary        44.6%   ␣them       28.1%
2       ␣John        6.0%    ␣Mary       25.2%
…
```

| Elemento | Texto (español) | Inglés |
| --- | --- | --- |
| Encabezado | Posición n.º 1: « Mary» | Position #1: “ Mary” |
| A la derecha del encabezado | 44.6% → 25.2% (−19.44 pp) · puesto #1 → #2 · KL 0.312 · temperatura 1 | … · temperature 1 |
| Columnas | puesto / sin modificar / p / desactivadas (o cambiado) / p | rank / unmodified / p / parts off (changed) / p |

Las probabilidades son a temperatura 1. El token que eligió el modelo sin modificar va resaltado en ambas columnas.

#### El mismo token en ambas ejecuciones: cambio en puntos y puesto

A la derecha del encabezado «Posición n.º N» se muestran la probabilidad del token del modelo sin modificar en ambas ejecuciones, la diferencia en puntos porcentuales («modificada − sin modificar», a partir de los valores sin redondear, 2 decimales) y su puesto en todo el vocabulario en cada ejecución: `44.6% → 25.2% (−19.44 pp) · puesto #1 → #2 · KL 0.312 · temperatura 1`. Puesto = 1 + el número de tokens con mayor probabilidad (los empates comparten puesto; temperatura 1). El tooltip de cada barra muestra lo mismo.

En la tabla top 5 las filas son puestos, así que los dos tokens de una fila pueden ser distintos: no restes a lo largo de una fila. Debajo de cada probabilidad una línea pequeña da el mismo token en la otra ejecución: «→ 25.2% · #2» bajo un token sin modificar (su probabilidad y puesto en la ejecución modificada), «← 44.6% · #1» bajo un token de la ejecución modificada. Un resultado guardado antes de registrar esto muestra «sin datos». Una nota bajo la tabla lo explica. Igual en la comparación de steering (9-11) y en toda pestaña que use esta vista por posición. Los tokens especiales se muestran como en 3-10. La exportación CSV no cambia.

#### Mientras un resultado se recalcula, se cancela o falla

La columna de resultados de cada pestaña (Desactivar o escalar, Patching, Steering, Atribución, Inducción, Oclusión, Trayectorias) muestra el estado de su resultado:

| Estado | Visualización |
| --- | --- |
| Recalculando con un resultado ya mostrado | Aviso azul «Recalculando… El resultado de abajo es el anterior.» y el resultado anterior atenuado |
| Patching y Oclusión (su resultado se completa mientras avanza) | «Calculando… El resultado se completa mientras avanza.» (sin atenuar) |
| Cancelado | Aviso naranja «Se canceló esta ejecución. El resultado de abajo es el anterior.» (Patching / Oclusión / un barrido de What if con algunos valores ya calculados: «… está incompleto.») |
| Fallo | El error y «Esta ejecución falló. El resultado de abajo es el anterior.» (Patching / Oclusión / un barrido de What if con algunos valores ya calculados: «… está incompleto.») |
| Terminado | Sin aviso |

Para grabar la pantalla y automatizar, el elemento de la columna (`.respane`) lleva `data-result-state` = `empty` (nunca ejecutado), `running`, `fresh`, `stale` (las entradas cambiaron), `cancelled` o `error`, `data-run-id` (el número de ejecuciones iniciadas en esa pestaña; +1 al empezar cada una) y `aria-busy` mientras se ejecuta. Una ejecución terminó cuando `data-run-id` ha subido y `data-result-state` es `fresh`.

#### Seguir un token

Bajo el top 5, la tarjeta **Seguir un token** funciona como en el logit lens (8-4): escribe un token o pulsa **⌖** junto a cualquier token de la tabla del top 5. Para cada posición, una tabla muestra el token de esa posición, la probabilidad y el puesto del token seguido (todo el vocabulario, temperatura 1) en la ejecución sin cambios y en la cambiada, el cambio en puntos y, si hay un resultado guardado, su probabilidad y puesto en él. Haz clic en una fila para elegir esa posición. La misma tarjeta está bajo la comparación de la pestaña de steering (9-13). Los resultados hechos antes de esta versión muestran «Vuelve a ejecutarlo».

#### Guardar un resultado

**Guardar este resultado** (Botón, sobre las barras) conserva en memoria el resultado mostrado (solo uno; no se graba y se pierde al recargar). Mientras hay uno guardado, una tarjeta con borde discontinuo sobre las barras muestra **Guardado:** con su descripción (el cambio y la probabilidad del primer token), **Guardar este en su lugar** y **Soltar**. Para la posición elegida muestra «n.º N «token»: guardado p → ahora p (± pts)» y los puestos; una línea amarilla en cada barra marca la probabilidad guardada del token de esa posición. Si el resultado guardado leyó otro texto de entrada, la tarjeta lo avisa. Un resultado guardado en la otra pestaña (desactivar ↔ steering) lleva el nombre de su pestaña. Cargar otro modelo lo suelta y lo avisa una vez.

### 9-8. «Desactivar o escalar partes»: Abrir en el Depurador

Al pulsar «Abrir en el Depurador» en la barra de herramientas ocurre lo siguiente, en orden.

1. Genera a partir del mismo prompt con el modelo sin modificar (reutiliza un resultado conservado si lo hay; se muestra la barra de progreso).
2. Crea una sesión nueva con los factores actuales de las partes, abre la página del Depurador y se detiene en la primera operación (Embedding).

En esta sesión, el Depurador muestra además lo siguiente.

| Lugar | Qué se muestra |
| --- | --- |
| Barra de herramientas | La etiqueta «Desactivado: …» o «Cambiado: …» (3-4) |
| Árbol | Las etiquetas de bloque «OFF N» y «× N», y las de operación «OFF» y «×…» (3-5) |
| Operación actual | Una nota roja (3-6) |
| Candidatos al siguiente token | Las columnas de comparación «T=1 · partes desactivadas / sin modificar» (3-10) |

Red, 2D, 3D y el minidiagrama de la red también marcan las partes cambiadas (1-9, capítulos 4, 5 y 6).

---

### 9-9. Disposición de la pestaña «Sumar una dirección (steering)»

```
┌ Barra: ▶ Generar con cada intensidad | ✓ Temperatura 0 | Máx. de tokens de salida [10] | Abrir en el Depurador | estado (tiempo) ┐
├ Barra de progreso (solo durante la ejecución) ───────────────────────────────────┤
├──────────────────────────────────┬──────────────────────────────────────┤
│ Dirección A (se suma)  [Love    ]    │ Texto con cada intensidad                  │
│ Dirección B (se resta) [Hate    ]    │  −1   I think that you are …              │
│ Bloque en el que entra [0]…[6]…[11]  │  −.5  I think that you are …              │
│ Intensidad −4 ──●── +4 [1]          │   0   I think that you are … · sin modificar│
│ [5 intensidades] [1 intensidad]     │  +.5  I think that you are …              │
│ El vector A − B                     │  +1   I think that you are …  ← elegida   │
│  longitud / flujo residual (media)  │ Intensidad +1 comparada con intensidad 0   │
│  Sube / Baja                        │  (barras de probabilidad, top 5)          │
│ Dibujo del vector (2D)              │                                      │
│ ▸ Cómo funciona                     │                                      │
├──────────────────────────────────┤                                      │
│ Prompt de entrada (compartido)      │                                      │
│ Ejemplos (3)                        │                                      │
│ Tokens · línea de ajustes           │                                      │
└──────────────────────────────────┴──────────────────────────────────────┘
```

### 9-10. «Dirección»: barra de herramientas

| Control (español) | Inglés | Tipo | Valor inicial / rango | Efecto | Cuándo no se puede pulsar |
| --- | --- | --- | --- | --- | --- |
| ▶ Generar con cada intensidad | ▶ Generate at each strength | Botón | — | Construye el vector A − B y genera a partir del prompt una vez por cada intensidad probada (mismos ajustes y semilla). Después calcula la comparación de la intensidad elegida con la intensidad 0. Descripción emergente «Construye la dirección A − B y genera a partir del prompt una vez por intensidad, con los mismos ajustes y semilla». «■ Cancelar» durante la ejecución | El prompt está vacío; la dirección A está vacía (descripción emergente «Escribe primero la dirección A.» / Type direction A first.) |
| Temperatura 0 | Temperature 0 | Interruptor | Activado | Compartido con la pestaña de desactivar | — |
| Máx. de tokens de salida | Max output tokens | Campo numérico | 10, rango 1 a 200 | Compartido con la pestaña de desactivar | — |
| Abrir en el Depurador | Open in Debugger | Botón | — | 9-14 | Durante la ejecución («Espera a que termine la ejecución»); sin ejecutar aún («Pulsa primero ▶ Generar con cada intensidad»); resultados desfasados («Cambiaron A, B, el bloque, las intensidades, el prompt o los ajustes: pulsa otra vez ▶ Generar con cada intensidad»). Descripción emergente cuando se puede pulsar: «Recorre paso a paso la ejecución de la intensidad elegida: el paso donde se suma el vector está marcado y los candidatos muestran al lado la ejecución de intensidad 0» |
| Estado | — | Solo texto | — | Durante la ejecución, el nombre de la etapa y « · token 3 de 10…». Tras una ejecución, el tiempo empleado (por ejemplo «4.2 s»). Con GPU elegida en Ajustes: « · GPU» (azul) si la calculó la GPU, o « · CPU (falló la GPU)» (amarillo) si la GPU falló durante el trabajo y la CPU lo terminó | — |

#### Experimento (pestañas de estudios)

| English | Japanese | Spanish | Chinese |
| --- | --- | --- | --- |
| Logit attribution | 寄与の分解 | Atribución de logits | 贡献分解 |
| Induction heads | 帰納ヘッド | Cabezas de inducción | 归纳头 |
| Input importance | 入力の重要度 | Importancia de la entrada | 输入重要性 |
| Residual trajectory | 表現の軌跡 | Trayectoria residual | 表示轨迹 |
| Factual recall | 事実の記憶 | Memoria de hechos | 事实记忆 |
| Position | 位置 | Posición | 位置 |
| Subject | 主語 | Sujeto | 主语 |
| ▶ Trace (MLP) | ▶ 追跡する（MLP） | ▶ Rastrear (MLP) | ▶ 追踪（MLP） |
| Residual stream / MLP / Attention | 残差ストリーム / MLP / アテンション | Flujo residual / MLP / Atención | 残差流 / MLP / 注意力 |
| ▶ Compare (Position) | ▶ 比べる | ▶ Comparar | ▶ 比较 |
| Sampling | サンプリング | Muestreo | 抽样 |
| Tokenization | トークン化 | Tokenización | 分词 |
| ▶ Split the logit | ▶ ロジットを分解 | ▶ Repartir el logit | ▶ 分解 logit |
| Answer | 答え | Respuesta | 答案 |
| Compared with (optional) | 比べる相手（任意） | Comparada con (opcional) | 对比答案（可选） |
| Largest shares | 取り分の大きい部品 | Partes más grandes | 份额最大的部分 |
| Switch this head off and compare → | このヘッドをオフにして比べる → | Desactivar esta cabeza y comparar → | 关闭这个头并比较 → |
| ▶ Run the repeated sequence | ▶ 繰り返し列を流す | ▶ Ejecutar la secuencia repetida | ▶ 运行重复序列 |
| Length | 長さ | Longitud | 长度 |
| Seed | 乱数の種 | Semilla | 随机种子 |
| Loss at each token | トークンごとの損失 | Pérdida en cada token | 每个 token 的损失 |
| Induction score | 帰納スコア | Puntuación de inducción | 归纳分数 |
| Previous-token score | 直前トークンスコア | Puntuación de token anterior | 前一 token 分数 |
| Run again with this head off | このヘッドをオフにしてもう一度実行 | Ejecutar de nuevo con esta cabeza desactivada | 关闭这个头后再次运行 |
| ▶ Hide each token | ▶ 1 つずつ隠す | ▶ Ocultar cada token | ▶ 逐个隐藏 |
| Replace with a space | 空白に置換 | Sustituir por un espacio | 替换为空格 |
| Remove | 消す | Quitar | 删除 |
| Tokens that matter most | 答えへの影響が大きいトークン | Tokens que más importan | 影响最大的 token |
| ▶ Draw the paths | ▶ 軌跡を描く | ▶ Dibujar las trayectorias | ▶ 绘制轨迹 |
| Prompt B (optional) | プロンプト B（任意） | Prompt B (opcional) | 提示词 B（可选） |
| Last token | 最後のトークン | Último token | 最后一个 token |
| Every token of A | A の全トークン | Todos los tokens de A | A 的所有 token |
| Normalised (as the logit lens reads it) | 正規化した値（ロジットレンズと同じ） | Normalizado (como lo lee la lente de logits) | 归一化（与 logit lens 相同） |
| Logit lens along the path (last token) | 軌跡に沿ったロジットレンズ（最後のトークン） | Lente de logits a lo largo del camino (último token) | 沿路径的 logit lens（最后一个 token） |
| Reset view | 視点を戻す | Restablecer vista | 重置视角 |
| The settings changed since this run. Press ▶ again to update it. | この実行の後で設定が変わりました。もう一度 ▶ を押すと更新されます。 | Los ajustes cambiaron desde esta ejecución. Pulsa ▶ de nuevo para actualizarla. | 此次运行之后设置已更改。再次按 ▶ 即可更新。 |

Nombres de las etapas durante la ejecución:

| Etapa (español) | Inglés |
| --- | --- |
| Construyendo el vector de dirección | Building the steering vector |
| Generando con intensidad −1 (se repite para cada intensidad) | Generating with strength -1 |
| Leyendo el texto de intensidad 0 con la dirección añadida | Reading the unmodified text with steering |

Si se ejecuta con la dirección A vacía, el error mostrado es «Error: la dirección A está vacía» (Error: Direction A is empty).

### 9-11. «Dirección»: panel izquierdo (definir la dirección)

| Control (español) | Inglés | Tipo | Valor inicial / rango | Contenido / efecto |
| --- | --- | --- | --- | --- |
| Dirección A (se suma) | Direction A (added) | Solo texto | — | Encabezado. «N tokens» a su derecha |
| Campo de la dirección A | — | Campo de texto | Love | La cadena que se suma |
| Dirección B (se resta) | Direction B (subtracted) | Solo texto | — | Encabezado. «N tokens» a su derecha. Con B vacío, «vacío = tantos espacios como tokens tiene A» (empty = as many spaces as A has tokens) |
| Campo de la dirección B | — | Campo de texto | Hate | La cadena que se resta. Si está vacío, se usan como B tantos espacios como tokens tiene A |
| Aviso de longitud | — | Solo texto | — | Cuando A o B tiene más de 12 tokens: «Las direcciones A y B son cortas a propósito: una palabra o unas pocas.» |
| Bloque en el que entra | Block it enters | Solo texto | — | Encabezado. «flujo residual que entra en el bloque 6» (residual stream entering block 6) a su derecha |
| 0 a 11 (0 a 29 en SmolLM2) | igual | Botones de elección | 6 (la mitad del número de bloques en modelos más pequeños) | El bloque donde se suma el vector. Descripción emergente «Suma el vector al flujo residual que entra en el bloque 6» |
| Intensidad | Strength | Solo texto | — | Encabezado. «se prueban: −1, −.5, 0, +.5, +1» (tried: …) a su derecha |
| Deslizador de intensidad | — | Deslizador | 1, rango −4 a +4, paso 0.05 | La intensidad máxima. «−4» y «+4» en los extremos |
| Campo numérico de intensidad | — | Campo numérico | 1, rango −20 a 20, paso 0.05 | El mismo valor que el deslizador. Los valores fuera de rango se limitan a −20…20 |
| Nota del signo | — | Solo texto | — | «La intensidad multiplica todo el vector A − B: + empuja hacia A, − hacia B (A y B no tienen intensidades separadas).» |
| 5 intensidades | 5 strengths | Botón de elección | Elegido | Genera 5 veces: −máx, −máx/2, 0, +máx/2, +máx (máx es el valor absoluto de la intensidad; si es 0, una sola vez, con 0). Descripción emergente «Genera con −máx, −máx/2, 0, +máx/2 y +máx» |
| 1 intensidad | 1 strength | Botón de elección | — | Genera dos veces: con 0 y con la intensidad elegida (con su signo). Descripción emergente «Genera con 0 y con la intensidad elegida aquí» |

A, B, el bloque, la intensidad y 5 intensidades / 1 intensidad se guardan por modelo en `lsd.experiment.<modelo>` (`steerA`, `steerB`, `steerLayer`, `steerMax`, `steerFive`).

**Una dirección de la pestaña «Encontrar una dirección».** Tras **Hacer steering con esta dirección →** en esa pestaña (9-21), una tarjeta amarilla de borde discontinuo sustituye los campos Dirección A y B: «Dirección de los grupos de frases · de la pestaña «Encontrar una dirección»», la etiqueta (por ejemplo «Positivo − Negativo (8 + 8) · Bloque 6») y dos botones, «← Volver a Encontrar una dirección» y «Usar dos palabras» (olvida la dirección; se vuelven a usar A y B). Mientras se muestra la tarjeta, el bloque queda fijo en el bloque donde se encontró la dirección («fijo: el bloque donde se encontró la dirección»; los demás botones de bloque están desactivados), y ▶ Generar con cada intensidad usa media(A) − media(B) de los dos grupos en lugar de las dos palabras. La tarjeta del vector y el dibujo 2D lo muestran igual, con los nombres de los grupos en lugar de A y B. El traspaso solo se guarda en memoria.

#### El vector A − B

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | El vector A − B | The vector A − B | Tras una ejecución, «“Love” − “Hate” · bloque 6» a su derecha («“␣…”» si B está vacío) |
| Antes de una ejecución | Se muestra después de ▶ Generar con cada intensidad. | Shown after ▶ Generate at each strength. | — |
| Longitud del vector | longitud del vector | length of the vector | Barra amarilla y número. La longitud del vector A − B |
| Flujo residual (media) | flujo residual en este bloque (media) | residual stream at this block (average) | Barra gris y número. La longitud media de las filas del flujo residual de A y de B que entra en ese bloque. Las dos barras se dibujan tomando la más larga como ancho completo |
| Sube | Sube | Raises | Los 5 tokens con el mayor valor al multiplicar el vector por la matriz de salida. Al pasar el cursor, el valor |
| Baja | Baja | Lowers | Los 5 tokens con el menor valor |
| Nota | El vector multiplicado directamente por la matriz de salida (sin la normalización final): una pista de lo que significa la dirección. | The vector multiplied straight by the output matrix (no final norm): a hint of what the direction means. | — |

#### Dibujo del vector (tras una ejecución)

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | Dibujo del vector | Picture of the vector | «2D · haz clic en un punto» (2D · click a point) a su derecha |
| Punto B | B “Hate” | igual | Rojo. La posición de la media de B |
| Punto A | A “Love” | igual | Azul. La posición de la media de A |
| Flecha | A − B | igual | Amarilla. De B a A |
| Punto del prompt | prompt | prompt | La posición del último token del prompt (intensidad 0) |
| Puntos por intensidad | +1, −.5, etc. | igual | El punto del prompt desplazado a lo largo de A − B para cada intensidad. + es azul, − rojo, 0 blanco. Líneas de puntos grises unen los puntos. Al hacer clic en un punto se elige la fila de esa intensidad (desactivado durante la ejecución) |
| Nota | Un corte plano del flujo residual de 768 dimensiones que entra en el bloque 6: el plano que pasa por A, B y el último token del prompt, así que las distancias entre ellos son reales. A y B son las medias de sus tokens; la flecha amarilla A − B es el vector que se suma. Los puntos son el último token del prompt en cada intensidad: cada una lo mueve a lo largo de A − B (+ hacia A, − hacia B), y el punto de intensidad 0 es el prompt tal cual. | — | Con un prompt de un token no se dibujan el punto del prompt ni los de intensidad, y la nota dice «Un corte plano del flujo residual de 768 dimensiones que entra en el bloque 6. A y B son las medias de sus tokens; la flecha amarilla A − B es el vector que se suma. Un prompt de un solo token nunca se modifica, así que no se muestra ningún punto.» |

#### Cómo funciona

| Control (español) | Inglés | Tipo | Valor inicial | Contenido |
| --- | --- | --- | --- | --- |
| ▸ Cómo funciona | ▸ How it works | Plegable | Cerrado | Al abrirlo, el texto siguiente |

> A y B pasan cada uno por el modelo (con el token de inicio `<|endoftext|>` delante). En el bloque elegido se promedia el flujo residual de cada prompt sobre sus tokens; el vector es la media de A menos la de B. Al generar, se suma **intensidad × vector** al flujo residual que entra en ese bloque en todas las posiciones salvo la primera, para el prompt y para cada token nuevo. La fila de intensidad 0 es el modelo sin modificar. Un empujón demasiado fuerte rompe el texto: eso también se puede ver aquí.

### 9-12. «Dirección»: prompt de entrada y ejemplos

| Control (español) | Inglés | Tipo | Contenido / efecto |
| --- | --- | --- | --- |
| Prompt de entrada | Input prompt | Solo texto | Encabezado. «N tokens · compartido con Inicio» a su derecha |
| Plantilla de chat / Texto sin plantilla | Chat template / Raw text | Botones de elección | Solo SmolLM2. Compartido con Inicio |
| Campo de texto | — | Área de texto | El mismo texto que Inicio |
| Ejemplos | Examples | Solo texto | Encabezado |
| Botones de ejemplo (3) | — | Botones | Ponen A, B, el bloque, la intensidad y 5 intensidades con los valores del ejemplo, y sustituyen el prompt. En SmolLM2 cambian a texto sin plantilla. La descripción emergente es la nota del ejemplo |
| Fichas de tokens y línea de ajustes | — | Solo texto | Como en la pestaña de desactivar (9-6) |

| Botón de ejemplo (español) | A | B | Bloque | Intensidad máxima | Prompt | Descripción emergente |
| --- | --- | --- | --- | --- | --- | --- |
| Love − Hate, bloque 6 · “I think that you are” | Love | Hate | 6 | 1 | I think that you are | El ejemplo clásico. Desde «I think that you are», +0.5 escribe « a good person» y +1 « the best of the best … I love this story»; −0.5 habla de gente «very upset». |
| Happy − Sad, bloque 4 · “Today I feel” | Happy | Sad | 4 | 1 | Today I feel | Una dirección de ánimo. Desde «Today I feel», −0.5 va «al hospital» y +1 escribe « like a new one!». |
| “ weddings” − espacios, bloque 4 · “I went up to my friend and said” | ` weddings` (con un espacio delante) | Vacío | 4 | 0.5 | I went up to my friend and said | Una dirección de tema: B está vacío, así que A se compara con espacios. Con +0.5 el amigo dice «the best wedding ever». Es fuerte: desde +1 el texto se rompe. |

En modelos distintos de GPT-2, bajo los ejemplos se muestra «Los ejemplos se eligieron con GPT-2 small; en este modelo pueden funcionar mejor otros bloques e intensidades.».

### 9-13. «Dirección»: resultados

#### Antes de una ejecución

Se muestran el encabezado «Texto con cada intensidad» (Text at each strength) y «Elige A, B y un bloque, y pulsa **▶ Generar con cada intensidad**. El modelo escribe a partir del prompt una vez por intensidad y los textos aparecen aquí uno debajo de otro.»

#### Cuando los resultados están desfasados

Si después de una ejecución cambian A, B, el bloque, las intensidades probadas, el prompt o los ajustes, se muestra un aviso amarillo encima de los resultados.

> A, B, el bloque, las intensidades, el prompt o los ajustes cambiaron desde esta ejecución. Pulsa ▶ Generar con cada intensidad para actualizarla.

#### Texto con cada intensidad

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Encabezado | Texto con cada intensidad | Text at each strength | — |
| A la derecha del encabezado | misma semilla · la única diferencia es la dirección · haz clic en una fila | same seed · the only difference is the steering · click a row | — |
| Filas | — | — | Una por intensidad probada. La intensidad a la izquierda (+ azul, − rojo, 0 blanco; por ejemplo «+.5», «−1», «0»); el prompt (en cursiva) y el texto generado a la derecha. Se omiten los tokens especiales |
| Fila de intensidad 0 | « · sin modificar» al final | · unmodified | La generación sin dirección |
| Fila elegida | — | — | Resaltada. Justo después de una ejecución, la fila de +\|intensidad\| (el valor absoluto del deslizador «Intensidad», en positivo), o la última fila si no existe |
| Clic en una fila | — | — | Elige esa intensidad y muestra la comparación de abajo (calculándola si hace falta). Desactivado durante la ejecución |

#### Intensidad s comparada con intensidad 0

| Estado | Qué se muestra |
| --- | --- |
| La fila de intensidad 0 está elegida | «Elige una fila distinta de 0 para compararla con el modelo sin modificar.» (Pick a row other than 0 to compare it with the unmodified model.) |
| Calculando la comparación | El encabezado y «…» |
| Hay una comparación | La misma disposición que la comparación de probabilidades de la pestaña de desactivar (9-7), con los textos siguientes |

| Elemento | Texto (español) | Inglés |
| --- | --- | --- |
| Encabezado | Intensidad +1 comparada con intensidad 0 · el modelo con dirección lee el texto de intensidad 0 | Strength +1 compared with strength 0 · the steered model reads the strength 0 text |
| Leyenda | ■ intensidad 0 ■ con dirección · haz clic en una posición | strength 0 / steered · click a position |
| Nota | El modelo con dirección lee el texto escrito con intensidad 0, así que todas las posiciones se pueden comparar incluso después de que los textos difieran. Debajo de cada token: su probabilidad con intensidad 0, con dirección y la divergencia KL (0 = idénticas). Media 0.123, máxima en #2. | — |
| Columnas del top 5 | puesto / intensidad 0 / p / con dirección / p | rank / strength 0 / p / steered / p |

### 9-14. «Dirección»: Abrir en el Depurador

Al pulsar «Abrir en el Depurador» en la barra de herramientas, la ejecución de la intensidad elegida se crea como una sesión nueva, se abre la página del Depurador y se detiene en la primera operación.

| Elemento | Contenido |
| --- | --- |
| Prompt y ajustes | Los de la última ejecución |
| Factores de las partes | No se aplican (no se usan los ajustes de la pestaña de desactivar) |
| Con la intensidad 0 elegida | Una ejecución sin dirección |
| Qué muestra el Depurador | La etiqueta «Dirección: …» de la barra de herramientas, la etiqueta STEER, la nota de dirección (3-4 a 3-6) y las columnas de candidatos «T=1 · con dirección / intensidad 0» (3-10) |

La dirección suma «intensidad × vector» a todas las filas salvo la fila 0 del flujo residual que entra en el bloque elegido: las filas del prompt y la fila de cada token generado.

### 9-15. Las pestañas de estudios (partes comunes)

Las pestañas de estudios (Atribución de logits, Cabezas de inducción, Importancia de la entrada, Trayectoria residual, Memoria de hechos, Posición) ejecutan sobre el modelo cargado un estudio conocido de interpretabilidad y muestran cada resultado de dos formas: como números exactos (mapas de calor y tablas) y como una vista 3D de los mismos números. Lo que se elige en una se elige también en la otra.

```
┌ Barra: ▶ (ejecutar el estudio) | Abrir en el Depurador | estado ┐
├ Barra de progreso (solo durante la ejecución) ─────────────────────────┤
├──────────────────────────────┬──────────────────────────────────────┤
│ Ajustes del estudio              │ Resultados (mapas de calor, tablas)      │
│ (prompt compartido con Inicio,    │──────────────────────────────────────│
│  respuestas, ejemplos)            │ Vista 3D            [Restablecer vista] │
│ ▾ Cómo funciona                   │ nota · Arrastra para girar · …           │
└──────────────────────────────┴──────────────────────────────────────┘
```

| Parte | Contenido |
| --- | --- |
| Botón de ejecutar | Ejecuta el estudio. «■ Cancelar» durante la ejecución. No se puede pulsar con el prompt vacío |
| Abrir en el Depurador | Crea una sesión con la entrada del estudio (temperatura 0, como mucho 10 tokens nuevos) y abre el Depurador. Cada pestaña indica qué usa |
| Estado | Durante la ejecución, la etapa y «n / total»; después, el tiempo empleado |
| Cuadro del prompt | Atribución de logits, Importancia de la entrada y Trayectoria residual usan el prompt compartido con Inicio (mismo texto y formato). No se muestra la línea de ajustes de generación, porque estos estudios no muestrean |
| Resultados antiguos | Si los ajustes cambian tras una ejecución: «Los ajustes cambiaron desde esta ejecución. Pulsa ▶ de nuevo para actualizarla.» |
| Vista 3D | three.js. Arrastra para mover, arrastre con el botón derecho para girar (como en las otras pantallas 3D), rueda para acercar, pasa el ratón para ver una descripción, clic para elegir. «Restablecer vista» vuelve a la primera vista, que ajusta toda la escena al ancho y alto del panel; el panel crece con la ventana (55 % de su altura, de 420 a 720 px). La cámara se encuadra una vez por resultado nuevo y luego se mantiene mientras eliges. Sin WebGL, una nota indica que no se puede dibujar |
| Ajustes guardados | `attrAnswer`, `attrOther`, `indLen`, `indSeed`, `occMode`, `occAnswer`, `trajB`, `trajWhich`, `trajNorm`, `factSubject`, `factAnswer`, `factKind`, `factSamples`, `factWindow`, `posWord`, `posFiller`, `posList`, `posA`, `posB` en `lsd.experiment.<modelo>`. Los resultados se guardan en memoria mientras el modelo sigue cargado |

Nombres de las etapas durante la ejecución:

| Etapa (texto en pantalla) | Inglés | Pestaña |
| --- | --- | --- |
| Ejecutando el prompt | Running the prompt | Atribución de logits |
| Repartiendo el logit | Splitting the logit | Atribución de logits |
| Ejecutando la secuencia repetida | Running the repeated sequence | Cabezas de inducción |
| Midiendo la pérdida | Measuring the loss | Cabezas de inducción |
| Ocultando tokens uno a uno | Occluding tokens | Importancia de la entrada |
| Ejecutando los prompts | Running the prompts | Trayectoria residual |
| Buscando las direcciones principales | Finding the main directions | Trayectoria residual |
| Lente de logits | Logit lens | Trayectoria residual |
| Ejecutando el prompt limpio y los prompts con ruido | Running the clean and noised prompts | Memoria de hechos |
| Ejecutando con un lugar devuelto cada vez (ejecuciones) | Restoring (runs) | Memoria de hechos (cuenta ejecuciones, la misma unidad que la línea de ejecuciones) |
| Repartiendo el logit | Splitting the logit | Memoria de hechos (tras el mapa, la parte directa de los MLP) |
| Ejecutando la palabra en cada posición | Running the word at each position | Posición |
| Ejecutando los dos prompts | Running both prompts | Posición |
| Generando con el ajuste A (B, C) | Sampling with setting A (B, C) | Muestreo |
| Ejecutando las líneas | Running the lines | Tokenización |
| Ejecutando el corte habitual | Running the usual tokens | Tokenización |
| Ejecutando el corte inusual | Running the unusual tokens | Tokenización |

### 9-16. Pestaña «Atribución de logits»

Reparte el logit de un token de respuesta en la parte que cada cabeza y cada MLP escribió directamente (atribución directa de logits, Elhage et al. 2021). El flujo residual en la última posición, antes de la normalización final, es la suma del embedding, la salida de cada cabeza, la salida de cada MLP y los sesgos. Con la escala de la normalización fijada en su valor real, la parte de cada componente se calcula por separado y las partes suman exactamente el logit. Basta una ejecución del prompt.

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Repartir el logit | Botón | — | Ejecuta el prompt una vez y calcula las partes |
| Respuesta | Campo de texto | « Mary» | El token de respuesta (el primer token del texto). Vacío = el siguiente token más probable. El token se muestra a la derecha |
| Comparada con (opcional) | Campo de texto | « John» | Un segundo token: las partes pasan a ser de logit(respuesta) − logit(otra). Vacío = solo el logit de la respuesta |
| Ejemplo | Botón | — | Pone el prompt «When Mary and John went to the store, John gave a drink to» (formato de texto) y las respuestas « Mary» y « John» |

Resultados:

| Parte | Contenido |
| --- | --- |
| Mapa de calor | Bloques (filas) × cabezas (columnas), más una columna MLP. Azul = sube la respuesta, rojo = la baja; el color es relativo a la mayor parte. El encabezado muestra el valor del modelo y la suma de las partes (coinciden). Clic en una celda para elegirla |
| Fuera del mapa | La parte del embedding, y los sesgos con la constante de la normalización |
| Partes más grandes | Las 8 partes más grandes por tamaño. Clic en una fila de cabeza o MLP para elegirla |
| Probabilidades | p(respuesta), y p(otra) si se indica |
| Elegido | La parte elegida y su porcentaje del total. Para una cabeza, «Desactivar esta cabeza y comparar →» la desactiva en la primera pestaña y la abre |
| Vista 3D | Una escalera de bloques: B0 abajo a la izquierda, cada bloque algo a la derecha del de abajo (más en un panel ancho), para usar el ancho del panel y que las barras altas tapen menos. En un panel ancho, un modelo con más de 12 bloques se muestra en escaleras de 10 bloques una al lado de otra (B0–9, B10–19, B20–29). Cada bloque es una fila de piezas de cabezas con una pieza MLP al final; altura y color = la parte. La parte elegida tiene un marco blanco |

Abrir en el Depurador usa el prompt. Solo se cuenta el camino directo a la salida: una cabeza cuya salida leen cabezas posteriores no recibe aquí ese mérito (para esos efectos usa Intercambiar valores).

### 9-17. Pestaña «Cabezas de inducción»

Introduce dos veces seguidas una secuencia aleatoria de tokens, tras un token de inicio de texto, y mide la pérdida en cada token y la atención de cada cabeza (Olsson et al. 2022). La primera copia no se puede predecir; en la segunda el modelo puede copiar lo que siguió a la aparición anterior, así que la pérdida baja. La puntuación de inducción de una cabeza es su atención, desde cada token de la segunda copia, al token siguiente a la aparición anterior de ese token, promediada sobre la segunda copia. La puntuación de token anterior es la atención al token justo anterior.

| Control (texto en pantalla) | Tipo | Valor inicial / rango | Efecto |
| --- | --- | --- | --- |
| ▶ Ejecutar la secuencia repetida | Botón | — | Ejecuta la prueba |
| Longitud | Campo numérico | 30, de 4 a 200 (limitado por el contexto) | Longitud de la secuencia aleatoria; la entrada tiene 2 × longitud + 1 tokens |
| Semilla | Campo numérico | 1 | La misma semilla da los mismos tokens. Los ids se toman de la parte normal del vocabulario, sin repetir |
| Ejecutar de nuevo con esta cabeza desactivada | Botón (bajo la cabeza elegida) | — | Ejecuta la misma secuencia con solo la cabeza elegida desactivada. Su pérdida se dibuja en rojo junto a la normal |

Resultados:

| Parte | Contenido |
| --- | --- |
| Pérdida en cada token | Una línea con la pérdida (nats) en cada token predicho; una línea amarilla discontinua separa la primera y la segunda copia. El encabezado muestra la pérdida media de cada copia |
| Puntuación de inducción | Bloques × cabezas, amarillo = alta (escala fija de 0 a 100 %). Clic en una celda para elegir una cabeza |
| Puntuación de token anterior | La misma disposición, para la atención al token justo anterior |
| Mayores puntuaciones de inducción | Las 6 cabezas con mayor puntuación, con ambas puntuaciones |
| Vista 3D | Las dos copias en el suelo (la primera gris, la segunda azul). Los arcos muestran la atención de la cabeza elegida desde la segunda copia (peso del 5 % o más, y siempre el más fuerte); un arco amarillo va al token siguiente a la aparición anterior. Detrás, una pared con la puntuación de inducción de cada cabeza (x = cabeza, y = bloque, grosor = puntuación); clic en una pieza para elegir una cabeza, o en un token para ver solo sus arcos (otro clic para verlos todos) |

Abrir en el Depurador usa la secuencia repetida. En GPT-2 small, cabezas como 5.1, 5.5, 6.9, 7.2 y 7.10 son cabezas de inducción conocidas.

### 9-18. Pestaña «Importancia de la entrada»

Oculta por turnos cada token del prompt, vuelve a ejecutarlo y mide la probabilidad de la respuesta (oclusión, también llamada borrado). Las posiciones anteriores al token oculto se copian de la primera ejecución, así que cada ejecución solo calcula el resto.

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Ocultar cada token | Botón | — | Una ejecución sin cambios y luego una por token |
| Sustituir por un espacio / Quitar | Botones de opción | Sustituir por un espacio | Sustituir mantiene las posiciones, así que el cambio dentro de la red se compara posición a posición (3D). Quitar acorta el prompt en un token |
| Respuesta | Campo de texto | vacío | El token de respuesta; vacío = el siguiente token más probable del prompt sin cambios |
| Ejemplo | Botón | — | «The Eiffel Tower is in the city of» (formato de texto) |

En formato de chat solo se ocultan los tokens del texto del usuario, no la plantilla.

Resultados:

| Parte | Contenido |
| --- | --- |
| Fichas de tokens | Los tokens del prompt, coloreados según el cambio de la probabilidad de la respuesta al ocultarlos: rojo = baja, azul = sube. Cada ficha muestra el cambio en puntos porcentuales. Los tokens de la plantilla aparecen atenuados. Las fichas se colorean durante la ejecución |
| Tokens que más importan | Los 8 tokens cuyo ocultamiento más baja la respuesta, con la probabilidad y el cambio |
| Elegido | Los 3 tokens principales de la ejecución con el token elegido oculto |
| Vista 3D | Un terreno: a lo ancho = posición, al fondo = frontera de bloque (embedding, tras B0, …), altura y color = cuánto cambió el flujo residual (\|x′ − x\| / \|x\|) con el token elegido oculto. La columna del token oculto se marca en amarillo en el suelo. La escala de altura es común a todos los tokens. Solo con Sustituir por un espacio |

Abrir en el Depurador usa el prompt con el token elegido oculto.

### 9-19. Pestaña «Trayectoria residual»

Reúne el flujo residual de un token en cada frontera de bloque (embedding, tras el bloque 0, …), encuentra sus tres direcciones principales con análisis de componentes principales y dibuja sobre ellas el camino de cada token por los bloques. Los puntos llevan el token principal de la lente de logits.

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Dibujar las trayectorias | Botón | — | Ejecuta los prompts y calcula los caminos |
| Prompt A | Cuadro del prompt | compartido con Inicio | El primer prompt |
| Prompt B (opcional) | Campo de texto | vacío | Un segundo prompt, proyectado sobre los mismos ejes (en rojo). No se usa con «Todos los tokens de A» |
| Último token / Todos los tokens de A | Botones de opción | Último token | Un camino por prompt (su último token), o uno por cada token del prompt A |
| Normalizado (como lo lee la lente de logits) | Interruptor | Activado | Pasa antes cada vector por la normalización final; desactivado = los vectores en bruto, que crecen mucho de bloque en bloque |
| Ejemplo | Botón | — | «The capital of France is» y «The capital of Japan is» |

Resultados:

| Parte | Contenido |
| --- | --- |
| Lente de logits a lo largo del camino | Una fila por frontera de bloque: el token principal de la lente de logits y su probabilidad en el último token de cada prompt, y el giro (1 − coseno con el punto anterior, prompt A, espacio completo) |
| Tres ejes | La parte de la dispersión que explica cada eje |
| Vista 3D | Ejes PC1 a PC3 (cada uno ajustado a los datos; un eje menor se estira hasta 4 veces para que el camino conserve profundidad; la vista se ajusta a los caminos), flechas a lo largo de cada camino van del embedding al último bloque, su primer punto se rotula «Inicio (embedding)» y el último «Fin (último bloque)»; un punto por frontera de bloque (más grande hacia el último bloque), unidos en un camino. Prompt A azul, B rojo; con todos los tokens, los colores van del azul (primer token) al rojo (último). Las etiquetas muestran el token principal de la lente de logits en el primer punto de cada tramo con el mismo token y al final (no en el embedding; se omiten las que se solapan). El punto final es la predicción real del modelo; los intermedios son una lectura aproximada, así que una palabra vista a mitad de camino puede dar paso a otra al final. Clic en un punto (o en una fila de la tabla) para elegirlo |

Los ejes no tienen un significado fijo: son las direcciones de mayor variación de los datos y cambian con los prompts.

**Una dirección dibujada sobre las trayectorias.** Tras **Dibujarla sobre la trayectoria →** en la pestaña «Encontrar una dirección» (9-21), una tarjeta amarilla de borde discontinuo bajo el interruptor Normalizado muestra «Dirección dibujada sobre las trayectorias», su etiqueta y su frontera, y «← Volver a Encontrar una dirección» / «Quitar la dirección». El siguiente ▶ Dibujar las trayectorias (hasta entonces el resultado cuenta como desactualizado) añade a la vista 3D: una flecha amarilla del centro del grupo B al centro del grupo A en esa frontera (ambos pasan por los mismos pasos que los puntos: normalización final si está activada, centrado y los tres ejes), una línea amarilla tenue que la prolonga por toda la vista, y colores de los puntos según el lado de la dirección de grupos de su propia frontera (azul hacia A, rojo hacia B, oscuro cerca del punto medio; −1 = centro de B, +1 = centro de A). La nota bajo la vista explica la flecha y los colores.

---

### 9-21. Pestaña «Encontrar una dirección»

Dos grupos de frases que se diferencian en una sola cosa (positivo / negativo, pasado / presente, …) pasan por el modelo. En cada frontera de bloque cada frase da una fila del flujo residual, y la dirección de esa frontera es media(A) − media(B) (la diferencia de medias). La pestaña mide cuánto separa los grupos la dirección de cada frontera, dibuja las frases a lo largo de ella en 2D y 3D, prueba una frase nueva y pasa la dirección a la pestaña Steering (9-11) y a la pestaña Trayectoria residual (9-19).

```
┌ Barra: ▶ Encontrar la dirección | Abrir en el Depurador | estado ┐
├──────────────────────────────┬─────────────────────────────────────────────────┤
│ Dos grupos de frases          │ Cuánto separa cada frontera   │ Frontera elegida   │
│  A [Positivo] 8 frases        │  emb  ████ 0.37      31%     │ puntuación, lado,  │
│  [una frase por línea]        │  1 ★  ████████ 1.34    0%    │ apartadas, longitudes │
│  B [Negativo] 8 frases        │  …                           │ Sube / Baja        │
│  Fila de cada frase [Último token][Promedio] │                  │ Steering → / Trayectoria → │
│  Ejemplos (4)                 │ Las frases a lo largo de la dirección (franja 2D) │
│ Probar una frase nueva [▶ ¿De qué lado?] │ ◀ Antes del bloque 1 ▶                 │
│ Cómo funciona                 │ 3D: las frases a lo largo de la dirección         │
└──────────────────────────────┴─────────────────────────────────────────────────┘
```

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Encontrar la dirección | Botón | — | Pasa todas las frases de ambos grupos (con `<\|endoftext\|>` delante) y construye la dirección en cada frontera. Desactivado hasta que cada grupo tenga al menos 2 frases («Cada grupo necesita al menos 2 frases (una por línea).») |
| Abrir en el Depurador | Botón | — | Recorre una frase a temperatura 0: la frase nueva si se probó; si no, la elegida; si no, la primera de A. Desactivado antes de ejecutar |
| Nombre de A / B | Campo | A / B | Los nombres que se muestran en los resultados, la vista 3D y los traspasos |
| Frases de A / B | Área de texto | vacío | Una frase por línea; se omiten las líneas vacías. «N frases» junto al nombre. Las frases se tokenizan como texto plano (sin plantilla de chat) |
| Fila de cada frase: Último token / Promedio de sus tokens | Botones de opción | Último token | El flujo residual en el último token de la frase, o el promedio de sus tokens (el token inicial nunca forma parte de una fila) |
| Ejemplos | Botones | — | Positivo / negativo, Pasado / presente, Pregunta / afirmación, Inglés / francés (8 + 8 cada uno); también rellenan los nombres y una frase de prueba. Las frases están en inglés (en francés el grupo francés) en todos los idiomas de la interfaz |
| Probar una frase nueva | Campo + ▶ ¿De qué lado? | — | Pasa una frase que no está en ningún grupo y muestra su lado en la frontera mostrada («Cae del lado de A (Positivo) +0.70 · +1 = centro de A, −1 = centro de B, 0 = punto medio») y en todas las fronteras («Del lado de Positivo en 2 de 3 fronteras.»). Necesita un resultado vigente (no desactualizado) |

Resultados:

| Parte | Contenido |
| --- | --- |
| Cuánto separa los grupos cada frontera | Una fila por frontera: «emb» (el embedding, antes del bloque 0), 1 … último − 1 (antes de ese bloque), «fin» (después del último bloque). Barra = puntuación de separación, derecha = precisión con frases apartadas. ★ marca la frontera elegida al principio: la puntuación más alta entre las fronteras que puede usar la pestaña Steering (el embedding solo si ninguna posterior iguala su puntuación; nunca «fin»). Haz clic en una fila para mostrar esa frontera |
| Puntuación de separación | (proyección media de A − proyección media de B) ÷ desviación típica conjunta de las proyecciones, como la d de Cohen. «∞» cuando las proyecciones no se dispersan en absoluto |
| De su propio lado (estas frases) | Proporción de frases del lado de su grupo respecto al punto medio |
| Precisión con frases apartadas | Cada frase se aparta por turno, la dirección se construye con las demás y se juzga la frase apartada (50% = azar). Es la prueba justa: las propias frases construyeron la dirección |
| Longitud de media(A) − media(B), flujo residual aquí | El tamaño de la dirección junto a la longitud media de las filas en esa frontera |
| Sube / Baja | Los 5 tokens cuyo logit de salida más sube y baja la dirección (dirección × matriz de salida, sin normalización final) |
| Hacer steering con esta dirección → | Abre la pestaña Steering con esta dirección y este bloque (9-11). Desactivado en «fin» y mientras el resultado está desactualizado |
| Dibujarla sobre la trayectoria → | Abre la pestaña Trayectoria residual con esta dirección (9-19) |
| Las frases a lo largo de la dirección (2D) | A encima de la línea (azul), B debajo (rojo), la frase nueva como triángulo blanco; +1 y −1 marcan los centros de A y B, la línea discontinua el punto medio. Haz clic en un punto para elegir una frase: su texto, su lado y «del lado del otro grupo» cuando cruza el punto medio |
| ◀ frontera ▶ | Recorre las fronteras; la vista 3D, la franja y los números cambian a la vez (la cámara se mantiene) |
| Vista 3D | Un punto por frase (azul A, rojo B, blanco la frase nueva). De izquierda a derecha va la propia dirección, 0 = el punto medio (un plano gris); los otros dos ejes son las dos direcciones principales (PCA) de lo que queda al quitar la dirección. Una flecha amarilla va del centro de B al de A. Cada eje se escala por separado, así que muestra el orden de los puntos, no distancias reales. Arrastrar mueve, arrastrar con el botón derecho gira, la rueda acerca; haz clic en un punto para elegir su frase |

Nombres de las etapas durante la ejecución: «Pasando las frases» (n / total), «Comparando los grupos», «Pasando la frase nueva». Errores: «Cada grupo necesita al menos 2 frases», «La frase está vacía».

Ajustes guardados: `dirA`, `dirB`, `dirNameA`, `dirNameB`, `dirPool`, `dirTest` en `lsd.experiment.<modelo>`. El resultado se guarda en memoria mientras el modelo sigue cargado.

---

### 9-20. Guardar resultados (CSV)

En el extremo derecho de la fila de pestañas hay botones que escriben los resultados como texto, para analizarlos en Excel, LibreOffice o Google Sheets. Funcionan en todas las pestañas.

| Control (texto en pantalla) | Tipo | Se muestra | Efecto |
| --- | --- | --- | --- |
| ⤓ Guardar CSV | Botón | Siempre; se puede usar cuando la pestaña visible tiene un resultado y no hay nada en marcha | Guarda el último resultado de la pestaña visible como `lsd_<pestaña>_<modelo>_<fecha-hora>.csv` |
| Copiar tabla | Botón | Igual que Guardar CSV | Copia el mismo contenido como texto separado por tabuladores; se pega directamente en las celdas. Muestra «Copiado» un momento |
| ⤓ Guardar registro (n) | Botón | Siempre; se puede usar cuando el registro tiene filas | Guarda el registro de experimentos (una fila por ejecución terminada) como `lsd_log_<modelo>_<fecha-hora>.csv` |
| Borrar registro | Botón | Cuando el registro tiene filas | Primer clic: el botón pasa a «Pulsa otra vez para borrar» unos segundos; el segundo clic borra todas las filas |

**Un resultado (Guardar CSV, Copiar tabla)**: cuatro bloques, de arriba abajo, con una fila vacía entre ellos.

| Bloque | Contenido |
| --- | --- |
| [1] Entrada | Fecha y hora, modelo, experimento (nombre de la pestaña), el prompt como texto, sus tokens, ids y número; y los ajustes de generación en las pestañas que generan texto |
| [2] Lo que se cambió | Un resumen de una línea y los detalles: partes y factores (desactivar o escalar), A, B, bloque e intensidades (steering), sentido y lugares probados (patching), modo (importancia de la entrada), la cabeza desactivada (inducción). Las pestañas que solo miden dicen «Sin cambios (solo medición)» |
| [3] Salida | La salida del modelo sin cambios y tras el cambio (textos), o los 3 siguientes tokens más probables y la probabilidad de la respuesta (pestañas que miran un solo token siguiente) |
| [4] Dentro del modelo | Una o más tablas largas, un valor por fila, con fila de encabezado: por token generado (desactivar, steering), por lugar probado (patching), por parte (atribución), por cabeza y por posición (inducción), por token ocultado y por bloque × posición (importancia de la entrada), por punto de la trayectoria, por celda del mapa y por bloque (memoria de hechos), por posición × límite de bloque y por límite de bloque (posición), por límite de bloque y por frase × límite, más la frase nueva si se probó (encontrar una dirección) |

**Registro de experimentos**: cada ejecución terminada añade una fila: fecha y hora, modelo, experimento, prompt, cambio, salida del modelo sin cambios, salida tras el cambio, resultado principal. El registro se guarda en este navegador (`lsd.explog`, todos los modelos, las últimas 2.000 ejecuciones) hasta que se borra.

Reglas de formato:

| Regla | Contenido |
| --- | --- |
| Codificación | UTF-8 con marca de orden de bytes, para que Excel abra con doble clic el japonés, el chino y los símbolos de los tokens |
| Idioma | Los títulos de bloque, elementos y encabezados siguen el idioma de la pantalla al guardar (el registro conserva el idioma de cada ejecución) |
| Números | Probabilidades de 0 a 1 (no %), 6 cifras significativas. Un valor que no se pudo calcular es una celda vacía |
| Tokens | Id y texto del token en columnas distintas; el texto usa las marcas de la app (␣ espacio, ↵ salto de línea) |
| Posiciones | Las posiciones del prompt cuentan desde 0 (como las fichas de tokens); los tokens generados, desde 1 |
| Seguridad | Un texto que empieza por = + − o @ recibe un ' delante, para que la hoja de cálculo no lo lea como fórmula |
| Qué resultado | La última ejecución terminada de la pestaña, aunque después se hayan cambiado los ajustes |

**Copiar condiciones** (Botón) copia como texto las condiciones del resultado mostrado, una línea `key: value` por dato con claves en inglés (solo el título de la primera línea va en el idioma de la interfaz): versión, commit y fecha de compilación de la app, modelo, formato de entrada (chat o raw, solo SmolLM2), dispositivo de cálculo (`compute`: dónde se calculó el resultado, `GPU`, `CPU` o `CPU (the GPU failed)`; si en Ajustes está elegida la GPU se añade `debugger_device_setting`), experimento (pestaña), si las condiciones son las del resultado mostrado o los ajustes actuales (aún sin resultado), los datos de entrada del bloque [1] y el cambio del bloque [2]. **con el texto de entrada** (Casilla, activada por defecto) incluye el texto del prompt, sus tokens e id; desactivada, solo queda el número de tokens. No se envía nada a ningún sitio.

En la pestaña de steering la fila muestra también **Generados n/n · detallados c/m**: textos generados y comparaciones detalladas (probabilidades por posición) calculadas entre las intensidades distintas de cero. Una intensidad recibe su comparación detallada al elegirla; el CSV solo contiene esas. **Calcular el resto** (Botón, visible mientras falten) calcula las demás.

### 9-23. Pestaña «Posición»

Muestra cómo sabe el modelo en qué posición está un token. Un transformer lee todos los tokens a la vez, así que el orden hay que añadirlo: GPT-2 suma un vector aprendido para cada posición (el embedding de posición, `wpe`, 1024 × 768) al embedding del token; SmolLM2 no tiene ninguno y, en su lugar, gira las consultas y las claves dentro de la atención un ángulo que crece con la posición (RoPE). La pestaña no usa el prompt compartido con Inicio: sus textos entran como texto plano (sin formato de chat).

| Control (etiqueta en la interfaz) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Comparar | Botón | — | Ejecuta la prueba A (una ejecución por posición) y la prueba B (dos ejecuciones) |
| Palabra | Campo de texto | « cat» | La palabra que se pone en cada posición (se mide su último token). Sus tokens aparecen a la derecha |
| Posiciones | Campo de texto | «2, 8, 16, 32, 64» | Dónde empieza la palabra (índice de token desde 0). Los números fuera del contexto se descartan; hacen falta al menos dos. El número aparece a la derecha |
| Texto de relleno | Área de texto | « The weather was nice, so we walked along the river and talked about many things before dinner.» | Se repite delante de la palabra hasta la posición |
| “ the the the …” / Una frase normal | Botones | — | Ponen el relleno en « the» (solo cambia la posición) o lo devuelven a la frase (también cambia el contexto) |
| A, B | Áreas de texto | «Mary gave John a book. The book now belongs to» / «John gave Mary a book. The book now belongs to» | Prueba B: las mismas palabras en dos órdenes |
| Ejemplo | Botones | — | El par Mary / John (los dos modelos siguen el orden: GPT-2 small responde « John» 17 % para A y « her» 15 % para B; SmolLM2 « John» 29 % y « Mary» 24 %), «The dog bit the man. The one who got hurt was the» con su versión invertida (los dos modelos responden « one» en ambos: aquí el orden apenas les importa) o «The cat chased the mouse. The animal that ran away was the» con su versión invertida |

Resultados:

| Parte | Contenido |
| --- | --- |
| A. tabla de similitud | Filas = posiciones, columnas = límites de bloque (emb, B0, …). Cada celda es la similitud coseno del vector de la palabra con su vector en la primera posición, en el mismo límite (1 = misma dirección); azul = alta. Con 16 columnas o menos se muestran los números; al pasar el ratón, la longitud del vector. La última columna es el primer token siguiente. Un clic en una fila la elige: su prompt aparece debajo y Abrir en el Depurador lo abre |
| Columna del embedding | GPT-2: ya por debajo de 1, porque ahí se suma el embedding de posición. SmolLM2: exactamente 1, porque la posición solo entra dentro de la atención |
| B. token siguiente | Los 5 primeros tokens siguientes de A y B uno al lado del otro, si los dos tienen los mismos tokens y la probabilidad del primer token de cada uno en el otro |
| B. similitud de los últimos tokens | Una línea con el coseno del vector del último token en A y en B en cada límite de bloque, con el primer límite por debajo de 0,99 |
| Vista 3D (GPT-2) | Los 1024 embeddings de posición sobre sus tres direcciones principales (PCA), unidos en orden del azul (posición 0) al rojo (1023); cada 8.ª posición es un punto y las posiciones de la prueba A son puntos blancos grandes. Forman una hélice. Al pasar el ratón, la posición. Funciona sin ejecutar |
| Vista 3D (SmolLM2) | Tres pares de dimensiones de una cabeza (pares 0, 8 y 16 de 32), cada uno como una hélice: alrededor = su ángulo RoPE, hacia arriba = posición 0 a 255. El par rápido da una vuelta cada 6,3 tokens; el lento, una cada ~2.000. Las posiciones de la prueba A son blancas. Funciona sin ejecutar |

Abrir en el Depurador abre el prompt de la posición elegida, o el prompt A si no hay ninguna elegida.

### 9-24. Pestaña «Sumidero de atención»

Muchas cabezas ponen la mayor parte de su atención en el primer token cuando no tienen nada útil que mirar, como lugar para «no hacer nada» (attention sink, Xiao et al. 2023). Esta pestaña lo mide y prueba qué pasa cuando el primer token cambia o se oculta. No tiene vista 3D.

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Medir el sumidero | Botón | — | Ejecuta el prompt tres veces: tal cual, con `<\|endoftext\|>` delante y con el primer token oculto |
| Respuesta | Campo | vacío | El token de la respuesta. Vacío = el token siguiente más probable de la ejecución tal cual |
| Ejemplo | Botones | — | El prompt IOI → « Mary», y «The Eiffel Tower is in the city of» → « Paris» |

Resultados:

| Parte | Contenido |
| --- | --- |
| Atención al primer token | Mapa bloques × cabezas: para cada cabeza, el peso medio de atención en la posición 0 sobre las consultas 1 … T−1 (la consulta 0 solo se ve a sí misma y no se cuenta). Amarillo = alto. El título muestra la media de todas las cabezas. Clic en una cabeza para ver su atención abajo. Con un prompt de un solo token, una nota dice que no hay consultas después de la primera |
| Respuesta en tres ejecuciones | Una fila por ejecución: **Tal cual**, **<\|endoftext\|> delante** (no se ejecuta si el prompt ya empieza por él o el modelo no tiene ese token), **Primer token oculto** (no se ejecuta con un prompt de un token). Columnas: p(respuesta), token más probable y peso medio en el primer token sobre todas las cabezas (0 cuando está oculto). Ocultar: en todas las cabezas de todos los bloques, las consultas después de la primera solo atienden a las posiciones 1 … i, con los pesos renormalizados. Solo se usa en este experimento; el Depurador siempre ejecuta el modelo normal |
| Atención de la cabeza l.h | La atención de la cabeza elegida como una cuadrícula triangular inferior: filas = consulta, columnas = clave, como en el Depurador. La primera columna (el primer token) en amarillo, las demás en azul; al pasar el ratón, el peso |
| Longitud del vector del primer token | En cada límite de bloque (embedding, tras B0 …): la longitud del vector del flujo residual del primer token (barra amarilla), la longitud media de los demás tokens (barra azul) y su razón |

Abrir en el Depurador usa el prompt (temperatura 0). Ajustes guardados: `sinkAnswer` en `lsd.experiment.<modelo>`. Etapas: «Ejecutando el prompt», «Probando otros primeros tokens».

CSV (9-20): [3] p(respuesta) en cada ejecución; [4] tres tablas: atención al primer token por cabeza, la respuesta en cada ejecución y la longitud de los vectores en cada límite de bloque.


### 9-25. Pestaña «Memoria de hechos»

Una versión pequeña del rastreo causal (causal tracing) del artículo de ROME (Meng et al. 2022, «Locating and Editing Factual Associations in GPT»). El prompt se ejecuta tal cual (limpio); después se suma ruido al embedding de cada token del sujeto, de modo que el modelo ya no sabe de qué trata la frase y la probabilidad de la respuesta baja (con ruido). Luego la ejecución con ruido se repite devolviendo un lugar de la ejecución limpia, en un token: la salida de un bloque (flujo residual), su salida MLP o su salida de atención. Donde la respuesta vuelve, ese lugar lleva lo que el modelo necesita saber del sujeto.

| Control (etiqueta en la interfaz) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Rastrear (MLP) | Botón | — | Ejecuta el mapa mostrado (la etiqueta lo nombra). Los otros mapas ya ejecutados con los mismos ajustes se conservan, así que un segundo mapa solo ejecuta sus propias celdas. «■ Cancelar» mientras se ejecuta |
| Cuadro del prompt | Cuadro del prompt | compartido con Inicio | El hecho. Usa sus propias fichas de tokens para elegir el sujeto |
| Sujeto | Fichas de tokens | — | Un clic en una ficha empieza ahí el sujeto; arrastrar (o Mayús+clic) toma más tokens. Los tokens del sujeto son amarillos; la línea de debajo los nombra. El sujeto se guarda como texto y se vuelve a buscar en el prompt |
| Respuesta | Campo de texto | vacío | El token de la respuesta (el primer token del texto, con un espacio delante como en las otras pestañas). Vacío = el token siguiente más probable de la ejecución limpia |
| Ejemplo | Botones | — | Cuatro hechos por modelo que el modelo cargado responde con su primer token (comprobado con PyTorch en CI): ver abajo. Ponen el prompt (formato de texto), el sujeto y la respuesta |
| Muestras de ruido | Campo numérico | 3, de 1 a 10 | El ruido se genera estas veces (semillas fijas); cada probabilidad es la media |
| Bloques devueltos a la vez | Botones de opción | 3 bloques | MLP y atención: se devuelven juntos el bloque de la columna y sus vecinos (la ventana del artículo, 10 de 48 bloques en GPT-2 XL; GPT-2 small tiene 12). El flujo residual es siempre un bloque |
| Flujo residual / MLP / Atención | Botones de opción (sobre el mapa) | MLP | El mapa mostrado y el que se ejecuta después. ✓ = ya ejecutado con estos ajustes |

El ruido es gaussiano, con una desviación típica de 3 × la dispersión (desviación típica) de todos los valores de los embeddings de token, como en el artículo. Un mapa necesita (tokens desde el sujeto) × bloques × muestras ejecuciones (por ejemplo 6 × 12 × 3 = 216 para «Bill Gates was the founder of» en GPT-2 small); los tokens anteriores al sujeto no se ejecutan, porque ahí nada cambia (muestran 0). Cada ejecución copia de la ejecución con ruido los bloques por debajo del primer bloque devuelto y los tokens anteriores al token devuelto, como hace el patching.

Resultados:

| Parte | Contenido |
| --- | --- |
| Encabezado | p(respuesta) limpia y con ruido (media de las muestras). Si el ruido la baja menos de 2 puntos, una nota avisa de que el mapa es sobre todo ruido |
| Mapa | Filas = tokens (* = sujeto), columnas = bloques. Color = parte de la caída que vuelve, (p − con ruido) / (limpia − con ruido): oscuro = nada, amarillo = la mitad, rojo = todo. Al pasar el ratón, p y la parte; un clic elige la celda. Con 3 bloques, cada columna devuelve el bloque y sus dos vecinos (uno en los extremos) |
| Elegida | Qué lugar se devolvió (por ejemplo «MLP B3–B5 en “ Tower” (#4)»), su p y su parte |
| Devolver frente a escribir directamente | Por bloque: arriba, cuánto vuelve al devolver su MLP en el último token del sujeto (del mapa MLP); abajo, lo que su MLP escribe directamente en el logit de la respuesta en el último token (atribución de logits del prompt limpio: azul sube, rojo baja) |
| Vista 3D | Un terreno: a lo ancho = token, al fondo = bloque, altura y color = parte devuelta, para el mapa mostrado; las columnas del sujeto son amarillas en el suelo; un poste por celda (blanco = elegido). Un clic en un poste lo elige |

Qué buscar (según el artículo): los MLP de los bloques iniciales y medios en el último token del sujeto, y la atención en el último token en bloques posteriores. GPT-2 small es mucho más pequeño que el modelo del artículo, así que sus mapas son más débiles y ruidosos.

Ejemplos (p(respuesta) medida con PyTorch; los ejemplos cambian con el modelo cargado):

| Modelo | Prompt → respuesta | Sujeto | p limpia → con ruido | Qué muestran los mapas (3 muestras, 3 bloques) |
| --- | --- | --- | --- | --- |
| GPT-2 small | «Bill Gates was the founder of» → « Microsoft» | Bill Gates | 0,83 → 0,001 | Flujo residual en « Gates»: vuelve un 33–50 % en los bloques 0–4 y luego se apaga; en « of», desde el bloque 8. MLP en « Gates»: 21 % y 15 % en las dos primeras columnas |
| GPT-2 small | «Steve Jobs was the founder of» → « Apple» | Steve Jobs | 0,69 → 0,002 | Flujo residual en « Jobs»: 70 % en el bloque 1, se apaga tras el bloque 5. Atención en « of»: 27 % hacia el bloque 9 |
| GPT-2 small | «Tiger Woods plays the sport of» → « golf» | Tiger Woods | 0,62 → 0,007 | MLP en « Woods»: 14–23 % en los bloques 0–1. Atención en « of»: hasta 39 % en los bloques 8–11 |
| GPT-2 small | «The iPhone is made by» → « Apple» | iPhone | 0,40 | — |
| SmolLM2 | «The Eiffel Tower is located in the city of» → « Paris» | Eiffel Tower | 0,97 → 0,03 | Flujo residual y MLP en «iffel» (no en « Tower»): MLP 53–63 % en los bloques 0–1, residual cerca del 80 % hasta el bloque 10 |
| SmolLM2 | «The capital of Japan is the city of» → « Tokyo» | Japan | 0,81 → 0,02 | MLP en « Japan»: 100 % en los bloques 0–1, 8–18 % en los bloques 4–8 |
| SmolLM2 | «Tiger Woods plays the sport of» → « golf» | Tiger Woods | 0,68 | — |
| SmolLM2 | «Mount Fuji is located in the country of» → « Japan» | Mount Fuji | 0,57 | — |

En estos modelos pequeños, los primeros MLP (bloques 0–1) en el sujeto hacen la mayor parte del trabajo, antes que los bloques medios que el artículo encontró en GPT-2 XL.

Abrir en el Depurador usa el prompt (temperatura 0).

### 9-27. Pestaña «Apagar cada cabeza»

Apaga una a una cada cabeza de atención, la salida de atención completa de cada bloque y cada MLP, y mide cuánto cambia la respuesta cada vez. «Desactivar o escalar partes» te deja elegir las partes a mano; esta pestaña las prueba todas y las ordena: un primer vistazo cuando aún no sabes dónde mirar.

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Apagar cada parte | Botón | — | Ejecuta el prompt una vez sin cambios y luego una vez por parte con solo esa parte apagada. La descripción emergente indica el número de ejecuciones. «■ Cancelar» mientras se ejecuta |
| Respuesta | Campo | vacío | El token de la respuesta. Vacío = el token siguiente más probable de la ejecución sin cambios |
| Comparada con (opcional) | Campo | vacío | Un segundo token: la medida pasa a ser logit(respuesta) − logit(otra). Vacío = la probabilidad de la respuesta |
| Cómo se apaga una parte | Botones de opción | Poner a 0 | **Poner a 0**: la parte da 0 en cada token (lo mismo que el factor 0 en la primera pestaña). **Poner su media**: la parte da su media sobre este prompt en cada token (ablación por la media) |
| Ejemplo | Botones | — | «When Mary and John went to the store, John gave a drink to» → « Mary» − « John», y «The Eiffel Tower is in the city of» → « Paris» (formato de texto) |

Número de ejecuciones: cabezas + 2 × bloques (GPT-2 small: 144 + 24 = 168; SmolLM2: 270 + 60 = 330). Solo se ejecuta el prompt; no se genera nada. Los bloques anteriores al de la parte se copian de la ejecución sin cambios, así que cada ejecución solo calcula desde ese bloque. Se calcula en la CPU, también cuando se ha elegido GPU en Ajustes.

Resultados:

| Parte | Contenido |
| --- | --- |
| Mapa | Título «Cambio de p(respuesta) con cada parte apagada» (o «… de logit(respuesta) − logit(otra)»); a la derecha el valor sin cambios, y «n / total» mientras se ejecuta. Filas = bloques, columnas = cabezas, y luego **Attn** (la atención completa del bloque) y **MLP**. Rojo = apagar la parte baja la respuesta, azul = la sube; el color es relativo al mayor cambio. Las celdas se llenan mientras se ejecuta. Al pasar el ratón: el cambio y el token más probable con la parte apagada. Clic para elegir |
| Partes que más importan | Los 12 cambios mayores: parte y cambio (puntos porcentuales, o logits con una segunda respuesta). Clic en una fila para elegirla. Debajo de la lista: «Esta lista ordena el efecto de apagar cada parte sola. No es lo mismo que la contribución directa de una cabeza (pestaña “Atribución de logits”): con una cabeza apagada, otras pueden hacer su trabajo, así que una cabeza importante (en GPT-2, las cabezas que mueven nombres 9.6, 9.9 y 10.0 en el ejemplo Mary/John) puede quedar abajo. Las partes de los primeros bloques quedan arriba, porque apagarlas estropea lo que leen todos los bloques siguientes. Para apagar varias cabezas a la vez, usa la pestaña “Desactivar o escalar partes”.» (GPT-2 real, Mary/John, poner a 0: 9.6, 9.9 y 10.0 quedan en los puestos 147, 75 y 26; las tres apagadas a la vez en la primera pestaña bajan p(Mary) de 44.6% a 25.2%.) |
| Comparar con la atribución de logits | Botón, tras una ejecución completa. Ejecuta la atribución de logits (9-16) con el mismo prompt y respuestas y añade dos columnas en logits: **directa** (lo que la parte escribe directamente en la salida; para Attn, la suma de las cabezas del bloque y el sesgo de la atención) y **total** (cuánto baja el logit o la diferencia al apagar la parte aquí). Una nota explica que una gran diferencia significa que la parte actúa a través de bloques posteriores; con Poner su media añade que no se espera que coincidan |
| Elegida | El cambio de la parte elegida, su p(respuesta) y el token más probable con ella apagada. **Apagar esta parte y comparar textos →** abre «Desactivar o escalar partes» con solo esa parte apagada (factor 0). Esa pestaña siempre apaga con factor 0: tras una ejecución con Poner su media, una nota bajo el botón lo indica |
| Vista 3D | La torre de cabezas: la escalera de la pestaña Atribución de logits (9-16), con una barra por cabeza y luego la atención completa y el MLP de cada bloque. Altura = tamaño del cambio, rojo = la respuesta baja, azul = sube. Clic en una barra para elegir la parte |

Abrir en el Depurador usa el prompt (temperatura 0). Ajustes guardados: `koMode`, `koAnswer`, `koOther` en `lsd.experiment.<modelo>`. Etapas: «Ejecutando el prompt», «Apagando partes una a una».

CSV (9-20): [2] indica cómo se apagaron las partes y qué se midió; [3] los 3 primeros sin cambios, p(respuesta) y la parte cuya eliminación más baja la respuesta; [4] una fila por parte: tipo, bloque, cabeza, probabilidad y su cambio, logit (diferencia) y su cambio, token más probable y su probabilidad, y la parte directa si se ejecutó la comparación con la atribución de logits.
---

### 9-22. Pestaña «Muestreo»

Genera desde el mismo prompt muchas veces con hasta tres ajustes de muestreo, para mostrar lo que oculta el único sorteo del Depurador. La ejecución *s* de un ajuste usa la semilla *s* (1, 2, 3, …) y el mismo código de muestreo que el Depurador, así que el mismo ajuste y la misma semilla dan siempre el mismo texto. El modelo no cambia; solo cambia el sorteo. El prompt se ejecuta una vez y cada ejecución sigue desde una copia.

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Generar muchas veces | Botón | — | Ejecuta cada ajuste una vez por semilla. Las columnas se llenan de una en una; Cancelar detiene |
| Abrir en el Depurador | Botón | — | Recorre la salida elegida con su ajuste y su primera semilla (se puede usar tras elegir una salida) |
| Prompt | Cuadro de prompt | compartido con Inicio | El prompt (formato de chat o tal cual, como en Inicio) |
| Ajustes que comparar A / B / C | Campos numéricos por columna | A: temperatura 0 · B: temperatura 0,7, top-p 0,9 · C: temperatura 1,5 | Temperatura (0 – 2), top-k (0 = no), top-p (1 = no) y penalización por repetición (1 – 2) de cada columna |
| × | Botón | — | Quita la columna (siempre queda al menos una) |
| De Inicio | Botón por columna | — | Copia en la columna los ajustes de generación de Inicio |
| + Añadir un ajuste / Volver a los tres ejemplos | Botones | — | Añade una columna (hasta 3) / vuelve a las tres columnas de ejemplo |
| Ejecuciones por ajuste | Campo numérico | 20 (SmolLM2: 10) | De 5 a 50 semillas por ajuste. Una columna con temperatura 0 se ejecuta una vez (todas las semillas dan el mismo texto) |
| Tokens por ejecución | Campo numérico | 10 | De 1 a 50 tokens nuevos; una ejecución también termina con un token de parada o en el límite de contexto |

Resultados:

| Parte | Contenido |
| --- | --- |
| Primer token | Un bloque por ajuste: los 8 primeros tokens más probables con su probabilidad tras el ajuste (barra), una marca blanca y × con las veces que salió, y «otros» para el resto. Las filas grises las cortó top-k o top-p y nunca salen |
| Los textos generados | Un botón por ajuste; los textos iguales se agrupan (×veces, el texto, sus semillas). La línea de arriba muestra cuántos textos distintos hay, la longitud media y distinct-2 (pares distintos de tokens vecinos ÷ todos los pares). Haz clic en un texto para elegirlo (para Abrir en el Depurador y la vista 3D) |
| Mover la temperatura | Un deslizador (0 – 2) que redibuja las probabilidades de los 8 primeros tokens más probables con otra temperatura a partir de los mismos logits (sin ejecutar de nuevo; sin top-k, top-p ni penalización). Las barras tenues son la temperatura 1 |
| Vista 3D | Un árbol por ajuste, uno junto a otro sobre el suelo. La raíz es el prompt; cada nivel hacia arriba es un token más; una bifurcación es donde las ejecuciones sacaron tokens distintos, y un camino que no se bifurca sube recto (una columna voraz es un solo poste). Grosor de la rama y tamaño del nodo = proporción de ejecuciones que pasaron por ahí. El texto elegido es blanco. Haz clic en un nodo para elegir el texto más frecuente que pasa por él |

---

### 9-26. Pestaña «Tokenización»

Muestra cómo se cortan en tokens distintas formas de escribir lo mismo y cómo cambia con ello el siguiente token, y pasa un texto cortado de forma inusual. Cada ejecución pasa el texto tal cual (sin la plantilla de chat) una vez y lo lee en la última posición con temperatura 1. Sin vista 3D.

| Control (texto en pantalla) | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- |
| ▶ Ejecutar las líneas | Botón | — | Una ejecución por línea de «Formas de escribirlo» |
| Abrir en el Depurador | Botón | — | Recorre la línea elegida (temperatura 0) |
| Formas de escribirlo | Área de texto | el ejemplo de la suma | Una forma de escribir por línea; los espacios cuentan y las líneas vacías se saltan |
| Respuesta | Campo | 5 | Se muestra su probabilidad en cada línea. Una palabra lleva un espacio delante salvo que la línea termine en espacio. Vacío = sin columna de respuesta |
| Ejemplo | Botones | — | La suma escrita de cuatro formas · Números grandes (1000 / 1,000 / 1 000) · Un espacio al final · Mayúsculas y minúsculas · Otros idiomas |
| Cortar un texto de forma inusual: texto | Campo | «Paris is the capital of» | El texto que se pasa con otros tokens |
| Caracteres / Bytes / Mis cortes (\|) | Botones de opción | Caracteres | Un token por carácter / por byte UTF-8 / cada trozo entre marcas \| se tokeniza por separado |
| Solo esta parte | Campo | Paris | Solo Caracteres y Bytes: solo se corta esta parte (su primera aparición); vacío = todo el texto |
| Respuesta (corte inusual) | Campo | France | Su probabilidad con los dos cortes |
| ▶ Comparar los dos cortes | Botón | — | Ejecuta una vez los tokens habituales y una vez los inusuales |

Resultados:

| Parte | Contenido |
| --- | --- |
| Tokens y siguiente token | Una fila por línea: la línea (␣ = espacio), sus tokens, cuántos son, los 3 siguientes tokens más probables y la probabilidad de la respuesta. Un token que contiene solo parte de un carácter muestra sus bytes (‹E6 97›). Haz clic en una fila para ver sus bytes |
| Bytes de la línea | Tres filas alineadas byte a byte: caracteres, bytes UTF-8 (hex) y tokens. Un token que contiene solo parte de un carácter sale en rojo con su número. Se muestran los primeros 96 bytes |
| Corte habitual y corte inusual | Las dos filas de tokens (la parte cortada con borde rojo), los 5 siguientes tokens más probables de cada una, la probabilidad de la respuesta con cada corte, si cambia el primer token y la KL entre las dos distribuciones. «Abrir el corte inusual en el Depurador» recorre los tokens inusuales |

---

### 9-28. Pestaña «Destilación»

Destilación de conocimiento, nivel 1. **Maestro = el modelo LLM cargado. Alumno = un vector de puntuaciones**, un número (un logit) por candidato. Normalmente el alumno también es un modelo pequeño; aquí lo sustituye un vector, para practicar, y no existe un segundo modelo. Dos alumnos aprenden la distribución del siguiente token del maestro en un prompt. La predicción del maestro se lee una vez (el prompt pasa una vez por otra copia del modelo, a temperatura 1); las partes apagadas en otras pestañas y el steering no le afectan, y sus pesos y la ejecución del Debugger no cambian nunca. Sus K siguientes tokens más probables pasan a ser los candidatos. Los dos alumnos empiezan con las mismas puntuaciones y reciben las mismas actualizaciones (descenso de gradiente simple, misma tasa): el **alumno A** solo aprende el token n.º 1 del maestro (entropía cruzada con una etiqueta one-hot, temperatura 1); el **alumno B** aprende toda la distribución del maestro dentro de los candidatos (T² × KL(maestro ‖ alumno) a la temperatura de destilación T; su gradiente es T × (alumno − maestro) a T). El aprendizaje no es aleatorio: los mismos ajustes dan siempre los mismos números. Solo se sortea la palabra que B añade a la frase. La pestaña está en su propio grupo, **Entrenar un alumno**.

| Control (etiqueta) | Tipo | Por defecto | Efecto |
| --- | --- | --- | --- |
| ▶ Leer la predicción del maestro | Botón | — | Ejecuta el prompt una vez y pone a los dos alumnos al principio (actualización 0) |
| Abrir en Debugger | Botón | — | Recorre paso a paso el prompt del maestro (temperatura 0) |
| Cuadro de definiciones (a la derecha de los botones; debajo en una ventana estrecha) | Texto, siempre visible | — | «Maestro = modelo LLM (nombre del modelo cargado)», «Alumno = vector de puntuaciones (K números, uno por candidato)», con el K en uso, y una línea que dice que un vector sustituye al modelo pequeño |
| Prompt | Cuadro de prompt | compartido con Inicio | El prompt (formato de chat o texto tal cual, como en Inicio) |
| Ejemplo | Botones | — | «List: red dog blue cat red» (la lista de animales del estudio S53) · «The capital of France is Tokyo. The capital of France is» (GPT-2 pone Tokyo primero: el maestro se equivoca y el alumno A solo aprende ese error; con otro modelo cargado, la nota bajo los ejemplos no afirma nada y pide mirar si queda primero Tokyo o Paris) |
| Candidatos (K) | Campo numérico | 5 | 2 – 20 |
| Temperatura de destilación T | Campo numérico | 1 | 0,1 – 10. Solo se usa mientras aprende el alumno B; no es la temperatura de generación de Inicio y nunca se usa para generar texto |
| Tasa de aprendizaje | Campo numérico | 1 | 0,001 – 10, igual para los dos alumnos |
| Logit inicial | Campo numérico | 0 | −10 – 10, todos los candidatos de ambos alumnos (así los dos empiezan con 1/K cada uno) |
| Volver a los valores por defecto | Botón | — | K 5, T 1, tasa 1, logit inicial 0 |
| +1 actualización / +10 / +100 | Botones | — | Actualiza a los dos alumnos ese número de veces |
| ▶ Automático / ⏸ Pausa | Botón | — | Una actualización por fotograma hasta pausar; salir de la pestaña la pausa |
| ↺ Empezar de nuevo | Botón | — | Los dos alumnos vuelven a los logits iniciales (sin volver a ejecutar el modelo) |

Cambiar un ajuste hace empezar de nuevo a los dos alumnos desde la predicción ya leída del maestro (sin nueva ejecución); un valor fuera de rango se usa en el límite más cercano, y una línea amarilla dice qué valores usan los alumnos. Las actualizaciones se detienen en 10.000.

**Frase destilada** (cuadro verde de la columna izquierda, sobre el prompt, siempre visible) y **Palabra siguiente** (en la tarjeta de entrenamiento). Destila una palabra, añádela al texto y sigue con la siguiente hasta terminar la frase:

| Control (etiqueta) | Tipo | Efecto |
| --- | --- | --- |
| Añadir la n.º 1 de A, «…», y seguir → | Botón (naranja) | Añade al texto el token más probable del alumno A, lee al maestro con el texto más largo y los dos alumnos empiezan de nuevo. A copia el n.º 1 del maestro, así que usando solo este botón sale el texto que el maestro escribe a temperatura 0 |
| Sortear una palabra con B y seguir → | Botón (azul) | Sortea una palabra entre las K primeras del maestro (los candidatos) y sigue igual. Cada una sale con la probabilidad que ha aprendido el alumno B, que con más actualizaciones se acerca a la del maestro dentro de los candidatos. El sorteo no es repetible |
| ↶ Una palabra atrás | Botón | Quita la última palabra; el maestro y los alumnos vuelven a como estaban, sin nueva ejecución |
| Reiniciar la frase | Botón | Quita todas las palabras añadidas |

Los dos botones de añadir necesitan al menos una actualización: antes todos los candidatos son iguales. Se añade un token cada vez, así que una palabra larga puede necesitar varios pasos. Las palabras naranjas las añadió A y las azules B; la descripción emergente da la probabilidad del alumno, las actualizaciones y el puesto según el maestro. Con texto tal cual, las palabras entran también en el cuadro de prompt (compartido con Inicio); con la plantilla de chat van a la respuesta y la pregunta no cambia. Tras un punto, «!», «?» o un salto de línea la página avisa de que la frase ha terminado, y se puede seguir; la marca de fin del modelo termina el texto y no se añade. En el límite de contexto del modelo no se pueden añadir más palabras. Editar el prompt termina la frase. Cada palabra usa vectores nuevos: los alumnos no recuerdan la frase. El CSV lleva una fila por palabra añadida.

Resultados:

| Parte | Contenido |
| --- | --- |
| Nota (siempre visible) | «Los alumnos copian la distribución del maestro solo para esta entrada. Esto no muestra cómo les iría con otras frases (generalización).» |
| Entrenamiento | El número de actualizaciones, los botones, KL(maestro ‖ A) y KL(maestro ‖ B) ahora, y qué alumno está más cerca del maestro |
| Maestro y alumnos | Una fila por candidato (el más probable primero; el primero lleva «n.º 1 del maestro»): el token, la probabilidad del maestro sobre todo el vocabulario en letra pequeña, y tres barras: maestro, alumno A y alumno B, cada una dentro de los candidatos (suman 100%). Bajo las barras: la parte de la probabilidad del maestro que tienen los candidatos y la parte fuera, que los alumnos nunca ven. Con T ≠ 1, una línea da el objetivo de B a T |
| KL(maestro ‖ alumno) a temperatura 1 | Gráfico de líneas de los dos alumnos a lo largo de las actualizaciones (naranja A, azul B); la medida común |
| Pérdida de entrenamiento de cada alumno | Gráfico de líneas de la pérdida de cada alumno: A entropía cruzada con el n.º 1, B T² × KL a T |

Con los valores del ejemplo S53 (dog, cat, fox, car, wolf; logit inicial 0, T 1, tasa 1) A está más cerca del maestro tras la primera actualización (KL 0,1886 frente a 0,2755) y B desde la tercera (0,1879 frente a 0,1074); tras 100 actualizaciones A pone el 99,19% en el primer token y B coincide con el maestro. Como los logits de B son libres, B acaba igual que el maestro con cualquier T; T solo cambia el camino. El CSV (ver 9-20) contiene los ajustes, los candidatos con los logits y probabilidades del maestro y de los alumnos, y la pérdida y la KL de los dos alumnos tras cada actualización.

---

### 9-29. Pestaña «¿Y si…? (fórmulas)»

Cambia fórmulas del modelo, como en el Depurador (3-13), y compara el modelo con el modelo original con la misma instrucción y los mismos ajustes: los dos textos libres, las distribuciones del siguiente token sobre el mismo texto y el interior del modelo. Se puede hacer un barrido de un número de una fórmula. La pestaña tiene su propia lista de ediciones; las ediciones del Depurador no cambian las demás pestañas de Experimento. Todo se calcula en la CPU.

| Control (texto en la interfaz) | Tipo | Por defecto | Efecto |
| --- | --- | --- | --- |
| ▶ Comparar | Botón | — | Genera con el modelo original y con las ediciones activadas (misma instrucción, ajustes y semilla) y luego hace que ambos modelos lean el mismo texto en una pasada cada uno. No se puede pulsar sin una edición activada ni mientras una fórmula activada usa c |
| Temperatura 0 / Máx. de tokens de salida | Interruptor / Campo | como las demás pestañas | Compartidos con las demás pestañas de comparación (9-2) |
| Abrir en el Depurador | Botón | — | Recorre la instrucción con las ediciones activadas de esta pestaña, que pasan a ser la lista de fórmulas modificadas del Depurador |
| Fórmulas editadas | Lista | vacía | Hasta 6 activadas (una edición de todos los bloques cuenta como una), con SÍ/NO y ✕. La misma operación en lugares que se solapan se rechaza con el motivo, como en el Depurador |
| Operación / Dónde | Listas | Puntuaciones de atención / Todos los bloques | La operación que se cambia y el bloque donde se aplica (todos o uno; las operaciones fuera de los bloques no tienen elección) |
| Variantes / fórmula / ＋ Añadir | Botones / Campo / Botón | la fórmula original | Las mismas variantes y el mismo lenguaje de expresiones que el Depurador. El nombre **c** se puede usar para un barrido. Como en el Depurador, el texto al pasar el ratón y una línea bajo la casilla explican por qué la fórmula de algunas variantes no coincide con el texto del botón (3-13) |
| Copiar la lista del Depurador (n) | Botón | — | Sustituye la lista de esta pestaña por la del Depurador |
| Ideas para empezar | Botones | — | Se muestran con la lista vacía: puntuaciones de atención ÷ c (todos los bloques), Softmax a temperatura 2 (todos los bloques), suma residual (MLP) × 0.5 (bloque 0) |
| Texto que leen ambos | Botones de opción | El texto del modelo original | Qué texto libre leen ambos modelos en la comparación sobre la misma secuencia (`reference_sequence` original / edited) |
| Dentro del modelo | Botones de opción | Flujo residual + atención | Flujo residual + atención: las dos sumas residuales de cada bloque y las puntuaciones y pesos de atención por cabeza. Todas las operaciones: todas salvo logits, probabilidades y muestreo |
| Valores de c | Campo | 1, 2, 4, 8, 16, 32, 64 | De 1 a 20 números separados por comas o espacios |
| Generar también el texto con cada valor | Casilla | desactivada | Desactivada: cada valor compara solo el siguiente token tras la instrucción. Activada: cada valor también genera el texto y anota su primera diferencia |
| ▶ Barrido (n valores) | Botón | — | Necesita exactamente una fórmula activada que use c. Los valores se ejecutan en orden; Cancelar conserva los valores ya hechos |

Resultados:

| Parte | Contenido |
| --- | --- |
| Texto generado | Los dos textos libres; se marca el primer token donde difieren |
| Mismo texto, siguiente token | KL(original ‖ editado) media, KL máxima, entropía media de cada uno y posiciones donde cambió el primer token. Una fila por token del texto leído: el token, su probabilidad y puesto con cada modelo, la entropía de cada distribución, KL y el primer token de cada uno. Probabilidades a temperatura 1, sin penalización por repetición. KL sobre todo el vocabulario en nats; las probabilidades editadas menores que 1e-12 cuentan como 1e-12 |
| Probabilidad de cada token / posición | Las mismas barras y la tabla de los 5 primeros que en «Desactivar o escalar partes» (9-4) |
| Dentro del modelo | Un mapa de bloques × operaciones: la media de ‖editado − original‖ / ‖original‖ sobre posiciones (y cabezas). Pulsa una celda para ver una fila por posición: similitud coseno, norma L2 de cada lado y de la diferencia, mayor diferencia absoluta, media y desviación típica (de la población) de cada lado. Se omiten las celdas de atención enmascaradas; un vector todo ceros no tiene coseno |
| Barrido | Un gráfico de líneas sobre los valores de c (rojo: KL del siguiente token; azul: la probabilidad que da el modelo editado al primer token del modelo original) y una tabla: la fórmula, KL, ambas entropías, la probabilidad del primer token original con ambos, el primer token editado y, con generación de texto, la primera diferencia. Un valor cuya fórmula da NaN o ∞ indica dónde se detuvo |
| Exportación para análisis | **JSON**: todo para programas y la fuente para restaurar una ejecución: `schema_version` 1, versión y commit de la app (`app_commit`), modelo, tokens de la instrucción, ajustes de generación (`top_k_zero_means_off`), `score_temperature` 1, dirección, unidad y mínimo de la KL, las ediciones (operación, alcance, `block_ids_0based`, fórmula original y editada, variables), `reference_sequence`, ambos textos con `first_diff_generated_index_0based` y todas las tablas. **CSV · next_token / inside / generation / sweep**: una tabla cada uno. Claves en inglés, números sin redondear (el texto más corto que devuelve el mismo número), índices desde 0 salvo que la clave diga `1based`, tokens como `token_id`, `token_raw` (decodificado solo, con el espacio inicial), `token_display` y `token_bytes_hex`. Un número no finito es una celda vacía y el `status` de la fila dice por qué. UTF-8 sin BOM, saltos de línea LF. El botón **Guardar CSV** de la página guarda el informe habitual para hojas de cálculo (9-20) |

Si la fórmula editada da NaN o ∞, la ejecución editada se detiene y el mensaje dice en qué bloque y operación; el texto original se sigue mostrando. El resultado se marca como desfasado cuando cambian la instrucción, los ajustes, las ediciones activadas o las opciones de comparación. Las ediciones solo cambian el cálculo de esta ejecución, no los pesos: no es un modelo reentrenado con la nueva fórmula.

---

## 10. Registros (Logs)

### 10-1. Propósito e intención

La página Registros muestra, con hora, lo que ha hecho la aplicación (carga del modelo, tokens generados, puntos de interrupción, acciones, errores, etc.). El registro se puede copiar y guardar como archivo.

### 10-2. Cuándo se muestra

| Estado | Qué se muestra |
| --- | --- |
| Siempre | Se puede abrir (también antes de cargar un modelo y tras un fallo de carga) |
| Ninguna entrada coincide | «No hay entradas.» (No entries.) |

Las teclas de paso no funcionan (1-6).

### 10-3. Disposición

```
┌ Barra: Nivel de registro [debug][info][warn][error] | Mostrar [debug y superior ▼] | [Filtrar texto] | Copiar todo | Descargar todo (.log) | (con filtro: Copiar las N mostradas | Descargar las N mostradas (.log)) | Limpiar la vista | estado ┐
├──────────────────────────────────────────────────────────────────────────────┤
│ 2026-12-09T21:40:12.345+09:00 INFO  [token] #3 " Paris" {…}                                │
│ …                                                                                      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 10-4. Barra de herramientas

| Control (español) | Inglés | Tipo | Valor inicial | Efecto |
| --- | --- | --- | --- | --- |
| Nivel de registro | Record level | Solo texto | — | Nombre de los botones de elección siguientes |
| debug / info / warn / error | igual | Botones de elección | info (o el valor guardado) | Elige el nivel mínimo que se registrará a partir de ahora. Se guarda en `lsd.logLevel`. Las entradas ya registradas no cambian |
| Mostrar | Show | Solo texto | — | Nombre del desplegable siguiente |
| debug y superior / info y superior / warn y superior / error y superior | debug and above / … | Desplegable | debug y superior | Elige el nivel mínimo que se muestra entre las entradas registradas |
| Filtrar texto | Filter text | Campo de texto | Vacío | Muestra solo las líneas que contienen el texto escrito (sin distinguir mayúsculas) |
| Copiar todo | Copy all | Botón | — | Copia al portapapeles todas las entradas registradas. Si funciona, «Copiado» (Copied); si falla, «No se pudo copiar» (Copy failed) |
| Descargar todo (.log) | Download all (.log) | Botón | — | Guarda todas las entradas, sea cual sea el filtro, como `llm-step-debugger-<número>.log` |
| Copiar las N mostradas | Copy the N shown | Botón | — | Solo cuando «Mostrar» está por encima de debug o «Filtrar texto» no está vacío. Copia solo las entradas listadas ahora (el mismo N del estado, como máximo las 1.500 más recientes). Desactivado si no hay ninguna. Tooltip «Solo las entradas que muestra el filtro ahora (nivel y texto), de la más antigua a la más reciente, como máximo 1.500» |
| Descargar las N mostradas (.log) | Download the N shown (.log) | Botón | — | Misma condición. Guarda solo las entradas listadas ahora como `llm-step-debugger-<número>-filtered.log` |
| Limpiar la vista | Clear view | Botón | — | Borra las entradas de la memoria. Los archivos de la carpeta `logs` no se borran |
| Estado | — | Solo texto | — | «85 de 120 entradas · también se guardan en logs/app-YYYY-MM-DD.log mientras se ejecuta npm start» (85 of 120 entries · also saved to logs/app-YYYY-MM-DD.log while npm start is running) |

#### Niveles de registro

| Nivel | Qué se registra |
| --- | --- |
| debug | Todo, incluido el tiempo de cálculo de cada operación, los comandos de paso, las pulsaciones de teclas y los cambios de página |
| info | Información de arranque, carga del modelo, tokens generados, puntos de interrupción, inicio y fin de ejecuciones, inicio y fin de experimentos, reinicios del contexto |
| warn | Cosas que requieren atención |
| error | Errores |

Las entradas por debajo del nivel de registro no se guardan, así que con el nivel de registro en info, «debug y superior» no muestra ninguna entrada debug.

### 10-5. El registro

| Elemento | Contenido |
| --- | --- |
| Una línea | Una entrada. Formato `hora nivel [categoría] mensaje {información adicional}` |
| Hora | La hora del equipo (ISO 8601 con zona horaria) |
| Color | debug gris, info blanco, warn amarillo, error rojo |
| Líneas mostradas | Hasta las 1,500 entradas coincidentes más recientes |
| Entradas conservadas | Hasta 5,000 en memoria |

El mensaje y la información adicional están en inglés sea cual sea el idioma de la interfaz.

| Categoría | Contenido |
| --- | --- |
| `weights` | Carga de los archivos del modelo |
| `model` | Cambio de modelo |
| `session` | Inicio y fin de ejecuciones, puntos de interrupción, paso automático, reinicios del contexto |
| `token` | Tokens generados (ID, probabilidad, puesto, número aleatorio, candidatos restantes, top 3, tiempo, memoria) |
| `experiment` | Inicio, fin, cancelación y fallo de comparaciones y direcciones |
| `kv3d` | Creación de las vistas 3D, errores de WebGL |
| `op` | Una entrada por operación (debug) |
| `command` | Comandos de paso (debug) |
| `ui`, `keys` | Cambios de página, pulsaciones de teclas (debug) |

### 10-6. Guardado en archivo

Al ejecutar con `npm start`, las entradas también se añaden a `logs/app-YYYY-MM-DD.log` (un archivo por día). En otros entornos (una copia alojada, etc.) no se guarda nada en archivo.

---

## 11. Ajustes (Settings)

### 11-1. Propósito e intención

La página Ajustes cambia el idioma de la interfaz y muestra y gestiona de dónde se cargan los archivos del modelo (archivo local, caché del navegador, Hugging Face). Para cada archivo muestra de dónde se leyó, si cada origen lo tiene, rutas y URL, y el uso de almacenamiento del navegador, y permite borrar la caché del navegador.

### 11-2. Cuándo se muestra

Se puede abrir siempre. También se abre al pulsar el enlace del origen en el estado del modelo de la barra superior (1-2). Las teclas de paso no funcionan.

### 11-3. Disposición

```
┌ Idioma  Idioma de la aplicación   [EN][ES][中文][日本語] ───────────────────────────────┐
├ De dónde vienen los archivos del modelo  se comprueban en este orden cada vez que se carga un modelo ┤
│  1. Archivo local … 2. Caché del navegador … 3. Hugging Face …                            │
│  Nota sobre el entorno                                                                │
│  Almacenamiento del navegador usado por este sitio: … [Borrar toda la caché del navegador] [Volver a comprobar] │
├ Panel de GPT-2 small ───────────────────────────────────────────────────────────┤
│  Un bloque por archivo                                                                │
├ Panel de SmolLM2-135M-Instruct ─────────────────────────────────────────────────┤
│  Un bloque por archivo                                                                │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 11-4. Idioma

| Control (español) | Inglés | Tipo | Contenido |
| --- | --- | --- | --- |
| Idioma | Language | Solo texto | Encabezado |
| Idioma de la aplicación | Display language of the app | Solo texto | A la derecha del encabezado |
| EN / ES / 中文 / 日本語 | igual | Botones de elección | Igual que el selector de idioma de la barra superior (1-2) |

### 11-5. De dónde vienen los archivos del modelo

| Elemento | Texto (español) | Inglés |
| --- | --- | --- |
| Encabezado | De dónde vienen los archivos del modelo | Where model files come from |
| A la derecha del encabezado | se comprueban en este orden cada vez que se carga un modelo | checked in this order each time a model loads |
| 1 | **Archivo local** en `public/models/<model>/` (guardado por `npm run download-model`) | **Local file** in `public/models/<model>/` (saved by `npm run download-model`) |
| 2 | **Caché del navegador** `llm-step-debugger-v1` (una copia guardada tras la primera descarga) | **Browser cache** `llm-step-debugger-v1` (a copy kept after the first download) |
| 3 | **Hugging Face** (se descarga y luego se guarda en la caché del navegador) | **Hugging Face** (downloaded, then saved to the browser cache) |

Nota sobre el entorno:

| Estado | Texto (español) |
| --- | --- |
| Comprobando | Comprobando el servidor de desarrollo… (Checking for the dev server…) |
| Ejecutándose con `npm start` | Ejecutándose con `npm start`: se muestran las rutas completas en este equipo. |
| En otro caso | No se está ejecutando con `npm start` (por ejemplo, una copia alojada): un navegador no puede ver las carpetas del disco, así que solo se muestran URL. |

#### Almacenamiento y acciones

| Control (español) | Inglés | Tipo | Contenido / efecto |
| --- | --- | --- | --- |
| Almacenamiento del navegador usado por este sitio: 834.2 MB de 120.5 GB permitidos | Browser storage used by this site: 834.2 MB of 120.5 GB allowed | Solo texto | Cuánto guarda en el navegador la dirección de esta aplicación, y el límite que permite el navegador |
| Borrar toda la caché del navegador | Clear whole browser cache | Botón | Borra la caché del navegador de los dos modelos (igual que «Borrar la caché del navegador» en Inicio) |
| Volver a comprobar | Re-check | Botón | Vuelve a comprobar si cada origen tiene cada archivo y su tamaño, y el uso del almacenamiento |

### 11-6. Paneles por modelo

Se muestran dos paneles uno junto a otro: GPT-2 small y SmolLM2-135M-Instruct.

#### Encabezado del panel

```
GPT-2 small [en uso] · openai-community/gpt2                    [Quitar de la caché del navegador]
```

| Control (español) | Inglés | Tipo | Contenido / efecto |
| --- | --- | --- | --- |
| Nombre del modelo | — | Solo texto | GPT-2 small / SmolLM2-135M-Instruct |
| en uso | in use | Solo texto (etiqueta) | El modelo cargado ahora. El panel también va resaltado |
| Nombre del repositorio de Hugging Face | — | Solo texto | `openai-community/gpt2` / `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Quitar de la caché del navegador | Remove from browser cache | Botón | Borra solo la caché del navegador de este modelo |

#### Un bloque por archivo

Para GPT-2 el único archivo `model.safetensors`, y para SmolLM2 los tres archivos `config.json`, `tokenizer.json` y `model.safetensors`, se muestran así.

```
model.safetensors     leído desde archivo local (public/models) · 548.1 MB · 2026-12-09 21:30:05 · 2310 ms

 1  Archivo local · encontrado · 548.1 MB        [usado]
    ruta   C:\myprojects\llm-visual-step-debugger\public\models\gpt2\model.safetensors   [Copiar]
    URL    http://localhost:5173/models/gpt2/model.safetensors                          [Copiar]
 2  Caché del navegador · no está en caché
    clave  https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors  [Copiar]
 3  Hugging Face · solo se descarga si faltan 1 y 2
    URL    https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors  [Copiar]
```

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| A la derecha del nombre del archivo | «leído desde archivo local (public/models) · 548.1 MB · 2026-12-09 21:30:05 · 2310 ms» | read from … | El origen realmente leído en esta pestaña, tamaño, hora y duración |
| Igual (sin leer) | no leído en esta pestaña | not read in this tab | — |
| Fila 1 | Archivo local · encontrado / no encontrado | Local file · found / not found | Con el tamaño |
| Fila 2 | Caché del navegador · en caché / no está en caché | Browser cache · cached / not cached | Con el tamaño |
| Fila 3 | Hugging Face · solo se descarga si faltan 1 y 2 | Hugging Face · downloaded only when 1 and 2 are missing | — |
| Comprobando | comprobando… | checking… | Mientras se comprueba si existe el archivo |
| usado | usado | used | Etiqueta en la fila del origen realmente usado. La fila también va resaltada |
| ruta | ruta | path | Solo con `npm start`. La ruta completa en este equipo |
| URL | URL | URL | La URL del archivo |
| clave | clave | key | La clave de la caché del navegador |
| Copiar | Copy | Botón | Copia al portapapeles la ruta, URL o clave de esa fila. Tras pulsarlo muestra «Copiado» (Copied) |

Cuando se usa un archivo elegido con «Cargar .safetensors local…» en Inicio, se añade una fila con el encabezado «Archivo elegido en Inicio» (File chosen on Home), que muestra el nombre del archivo en «nombre» (name), y «Los navegadores solo dan a la página el nombre del archivo elegido, nunca su carpeta.».

#### Comprobación de seguridad de cada archivo

Arriba de cada modelo, «versión» (version) muestra la versión fija (commit) de Hugging Face que usa la app. Debajo del nombre de un archivo leído aparece esto:

| Elemento | Texto (español) | Inglés | Contenido |
| --- | --- | --- | --- |
| Marca | ✓ Verificado / ! No registrado | ✓ Verified / ! Unregistered | El resultado, con el motivo al lado |
| SHA-256 | SHA-256 | SHA-256 | La huella calculada a partir del archivo, con un botón Copiar |
| Estructura y números | sin datos de más ni de menos · números no comprobados de nuevo (archivo publicado) | no extra or missing data · numbers not checked again (published file) | Solo para `model.safetensors`. En un archivo no registrado, la segunda parte es «sin NaN ni infinitos» (no NaN or infinity) |

---

### 11-7. Dispositivo de cálculo

El panel entre Idioma y De dónde vienen los archivos del modelo. Elige dónde se hacen los cálculos del modelo. Lo usan las ejecuciones iniciadas después del cambio (una ejecución ya iniciada mantiene su dispositivo).

| Control (texto en pantalla) | Texto en inglés | Tipo | Predeterminado | Contenido / efecto |
| --- | --- | --- | --- | --- |
| Dispositivo de cálculo | Compute device | Solo visualización | — | Título. A su derecha: «dónde se hacen los cálculos del modelo» |
| CPU (JavaScript) | Igual | Botón de opción | Elegido | «Predeterminado. Sus resultados son los comprobados con PyTorch.» |
| GPU (WebGPU) | Igual | Botón de opción | — | «Usa la tarjeta gráfica (NVIDIA, AMD, Intel o Apple) a través del navegador. Mucho más rápido con prompts largos y con «Generar todo».» Al elegirlo busca una GPU enseguida |
| Estado de la GPU | — | Solo visualización | — | Solo con la GPU elegida: «Buscando una GPU…», «GPU encontrada: <nombre>» o, en amarillo, «GPU no disponible (<motivo>). Se usa la CPU.» |
| Último error de GPU | — | Solo visualización | — | Solo después de que falle una ejecución en la GPU: «La última ejecución en la GPU falló y continuó en la CPU: <mensaje>» (amarillo) |
| Alcance | — | Solo visualización | — | «GPT-2 small y SmolLM2 se ejecutan en la GPU. En la página Experimento también la usan «Desactivar o escalar partes» y «Sumar una dirección (steering)»; los demás estudios usan la CPU.» y «El cambio se aplica a la próxima ejecución iniciada desde Inicio.» |
| Atención | — | Solo visualización (recuadro amarillo) | — | Que la GPU funcione depende del modelo de tarjeta gráfica, de su controlador y del navegador (se recomienda Chrome o Edge); solo se ha probado con tres tarjetas (AMD Radeon 680M, NVIDIA GeForce GTX 1050 Ti y AMD Radeon 8060S), así que con otras puede haber errores; si falla, va lenta o da valores incorrectos, hay que volver a la CPU; qué significan las diferencias de la comparación |
| Comparar CPU y GPU | Compare CPU and GPU | Botón | — | Hace una pasada (temperatura 0) sobre una frase fija en inglés en los dos dispositivos. Usa el modelo cargado. No se puede pulsar hasta cargar un modelo («Carga un modelo en Inicio para comparar.») |

- La elección se guarda en el navegador (`lsd.device`) y se usa la próxima vez que se abre la aplicación.
- En la GPU se calcula primero todo el token y se copian de vuelta todos los resultados intermedios; después el Depurador muestra las operaciones una a una como con la CPU. La ejecución paso a paso, los puntos de interrupción, Atrás, todas las páginas, las partes apagadas o escaladas y el steering funcionan igual.

Resultado de la comparación:

| Elemento | Contenido |
| --- | --- |
| Veredicto | En verde «Mismos resultados: las diferencias son solo de redondeo.» si todas las diferencias son 0,001 o menos; si no, en rojo «Resultados distintos: esta GPU no calcula bien aquí. Usa la CPU.» |
| Tiempos y siguiente token | «Una pasada sobre N tokens: CPU N ms, GPU N ms» · «Siguiente token en ambos: …» o «El siguiente token difiere: CPU …, GPU …» |
| Tabla | Una fila por tipo de operación: Operación, Bloque (el bloque con la mayor diferencia), Mayor diferencia (relativa al mayor valor de la CPU, p. ej. 7.2e-7; en rojo por encima de 0,001) |

## 12. Apéndice

### 12-1. Atajos de teclado

| Tecla | Acción | Pulsada durante un cálculo | Puntos de interrupción | Pulsada durante el paso automático |
| --- | --- | --- | --- | --- |
| `→` / `F11` | Entrar (avanza una operación) | Se ignora | No intervienen | Detiene el paso automático y luego se ejecuta |
| `↓` / `F10` | Pasar por encima (hasta la primera operación tras salir del bloque; fuera de un bloque, una operación) | Se ignora | Se detiene | Igual |
| `↑` / `Shift`+`F11` | Salir (hasta el Muestreo de este token) | Se ignora | Se detiene | Igual |
| `←` | Atrás (una operación, dentro del token actual) | Se ignora | — | Igual |
| `N` | Siguiente token (hasta la primera operación del siguiente token) | Se ignora | Se detiene | Igual |
| `F8` | Continuar (hasta un punto de interrupción o el final de la generación) | — | Se detiene | Igual |
| `Esc` | Pausa | Se detiene en el siguiente límite entre operaciones | — | Detiene el paso automático |
| `A` | Iniciar o detener el paso automático (Entrar cada segundo) | Detiene el cálculo y luego inicia el paso automático | Se detiene | Detiene el paso automático |

| Elemento | Contenido |
| --- | --- |
| Páginas donde funcionan las teclas | Depurador, Red, 2D, 3D, Pesos, Análisis |
| Páginas donde no funcionan | Inicio, Experimento, Registros, Ajustes |
| Cuándo se ignoran | Un campo de texto, área de texto, campo numérico o desplegable tiene el foco; se mantiene pulsado `Ctrl`, `Alt` o `Cmd` |
| Foco con el que siguen funcionando | Casillas, botones de opción, botones |

### 12-2. Las operaciones de un token

#### GPT-2 small (149 operaciones)

| N.º | Operación (español) | Inglés | Color | Fórmula (como en pantalla) | Pesos usados | Forma de la salida |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Embedding | Embedding | azul | `x = wte[token] + wpe[position]` | wte, wpe | [T, 768] |
| 1 + 12b + 1 | LayerNorm 1 | LayerNorm 1 | rojo | `h = (x − mean(x)) / std(x) · γ + β` | h.b.ln_1 | [T, 768] |
| 1 + 12b + 2 | Proyección Q, K, V | Q, K, V projection | rojo | `[Q \| K \| V] = h · W_attn + b_attn   (768 → 2304)` | h.b.attn.c_attn | [T, 2304] |
| 1 + 12b + 3 | Puntuaciones de atención | Attention scores | rojo | `S = Q · Kᵀ / √64   (future positions masked)` | — | [12, T, T] |
| 1 + 12b + 4 | Softmax | Softmax | rojo | `A = softmax(S) per row` | — | [12, T, T] |
| 1 + 12b + 5 | Suma ponderada de valores | Weighted sum of values | rojo | `O_head = A · V_head, heads concatenated` | — | [T, 768] |
| 1 + 12b + 6 | Proyección de salida de la atención | Attention output projection | rojo | `a = O · W_proj + b_proj   (768 → 768)` | h.b.attn.c_proj | [T, 768] |
| 1 + 12b + 7 | Suma residual (atención) | Residual add (attention) | rojo | `x = x + a` | — | [T, 768] |
| 1 + 12b + 8 | LayerNorm 2 | LayerNorm 2 | amarillo | `h = (x − mean(x)) / std(x) · γ + β` | h.b.ln_2 | [T, 768] |
| 1 + 12b + 9 | Proyección de subida del MLP | MLP up-projection | amarillo | `u = h · W_fc + b_fc   (768 → 3072)` | h.b.mlp.c_fc | [T, 3072] |
| 1 + 12b + 10 | Activación GELU | GELU activation | amarillo | `g = GELU(u) ≈ 0.5u(1 + tanh(√(2/π)(u + 0.044715u³)))` | — | [T, 3072] |
| 1 + 12b + 11 | Proyección de bajada del MLP | MLP down-projection | amarillo | `m = g · W_proj + b_proj   (3072 → 768)` | h.b.mlp.c_proj | [T, 768] |
| 1 + 12b + 12 | Suma residual (MLP) | Residual add (MLP) | amarillo | `x = x + m` | — | [T, 768] |
| 146 | LayerNorm final | Final LayerNorm | verde | `h = LN_f(x)` | ln_f | [T, 768] |
| 147 | Logits | Logits | verde | `z = h_last · wteᵀ   (768 → 50,257)` | wte | [50257] |
| 148 | Probabilidades | Probabilities | verde | `p = softmax(z / T), keep top-k, then top-p` | — | [50257] |
| 149 | Muestreo | Sampling | verde | `r ~ U(0,1); pick first token whose cumulative p > r` | — | [50257] |

b es el número de bloque (0 a 11) y T el número de tokens. Por ejemplo, el Softmax del bloque 4 es la operación 1 + 48 + 4 = 53.

#### SmolLM2-135M-Instruct (395 operaciones)

| N.º | Operación (español) | Inglés | Color | Fórmula (como en pantalla) | Pesos usados | Forma de la salida |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Embedding | Embedding | azul | `x = embed_tokens[token]` | embed_tokens | [T, 576] |
| 1 + 13b + 1 | RMSNorm 1 | RMSNorm 1 | rojo | `h = x / √(mean(x²) + ε) · γ` | layers.b.input_layernorm | [T, 576] |
| 1 + 13b + 2 | Proyección Q, K, V | Q, K, V projection | rojo | `Q = h·W_qᵀ (576 → 576),  K = h·W_kᵀ,  V = h·W_vᵀ (576 → 192 each)` | q_proj, k_proj, v_proj | [T, 960] |
| 1 + 13b + 3 | RoPE | RoPE | rojo | `[a, b] → [a·cos θ − b·sin θ,  b·cos θ + a·sin θ]   θ = p / 100000^(2i/64)` | — | [T, 768] (Q y K rotadas) |
| 1 + 13b + 4 | Puntuaciones de atención | Attention scores | rojo | `S = Q_h · K_⌊h/3⌋ᵀ / √64   (future positions masked)` | — | [9, T, T] |
| 1 + 13b + 5 | Softmax | Softmax | rojo | `A = softmax(S) per row` | — | [9, T, T] |
| 1 + 13b + 6 | Suma ponderada de valores | Weighted sum of values | rojo | `O_h = A_h · V_⌊h/3⌋, heads concatenated` | — | [T, 576] |
| 1 + 13b + 7 | Proyección de salida | Output projection | rojo | `a = O · W_oᵀ   (576 → 576, no bias)` | o_proj | [T, 576] |
| 1 + 13b + 8 | Suma residual (atención) | Residual add (attention) | rojo | `x = x + a` | — | [T, 576] |
| 1 + 13b + 9 | RMSNorm 2 | RMSNorm 2 | amarillo | `h = x / √(mean(x²) + ε) · γ` | post_attention_layernorm | [T, 576] |
| 1 + 13b + 10 | Proyecciones gate y up | Gate and up projections | amarillo | `g = h · W_gateᵀ,  u = h · W_upᵀ   (576 → 1536 each)` | gate_proj, up_proj | [T, 3072] |
| 1 + 13b + 11 | SwiGLU | SwiGLU | amarillo | `s = SiLU(g) × u,   SiLU(g) = g · sigmoid(g)` | — | [T, 1536] |
| 1 + 13b + 12 | Proyección de bajada del MLP | MLP down projection | amarillo | `m = s · W_downᵀ   (1536 → 576, no bias)` | down_proj | [T, 576] |
| 1 + 13b + 13 | Suma residual (MLP) | Residual add (MLP) | amarillo | `x = x + m` | — | [T, 576] |
| 392 | RMSNorm final | Final RMSNorm | verde | `h = RMSNorm_f(x)` | norm | [T, 576] |
| 393 | Logits | Logits | verde | `z = h_last · embed_tokensᵀ   (576 → 49,152)` | embed_tokens | [49152] |
| 394 | Probabilidades | Probabilities | verde | Igual que en GPT-2 | — | [49152] |
| 395 | Muestreo | Sampling | verde | Igual que en GPT-2 | — | [49152] |

b es el número de bloque (0 a 29). Por ejemplo, el Softmax del bloque 4 es la operación 1 + 52 + 5 = 58. Las formas se escriben como aparecen en la fila del título del Depurador. A partir del segundo token, las tablas incluyen las filas de los tokens anteriores (la caché).

#### Textos de «Qué ocurre aquí»

Los textos que se muestran en «Qué ocurre aquí» del Depurador (3-7). En SmolLM2, Softmax, las sumas residuales, Probabilidades y Muestreo muestran el mismo texto que en GPT-2.

#### GPT-2 small

| Operación (español) | Texto de «Qué ocurre aquí» |
| --- | --- |
| Embedding | Cada id de token selecciona una fila de la matriz de embedding de tokens wte (50.257 × 768). Se suma un vector de posición de wpe para que el modelo sepa dónde está el token. El resultado es el inicio del flujo residual (residual stream): un vector de 768 números por token. |
| LayerNorm 1 | Cada vector de token se desplaza a media 0 y se escala a desviación típica 1; después se multiplica por la ganancia aprendida γ y se desplaza con el sesgo aprendido β. Así los valores se mantienen en un rango estable antes de la atención. |
| Proyección Q, K, V | Una multiplicación de matrices produce tres vectores por token: una consulta Q (¿qué busco?), una clave K (¿qué contengo?) y un valor V (¿qué transmito?). Cada uno tiene 768 de ancho y se divide en 12 cabezas de 64 números. |
| Puntuaciones de atención | En cada cabeza, cada token compara su consulta con las claves de sí mismo y de todos los tokens anteriores. Un producto escalar grande indica una buena coincidencia. Los tokens posteriores se ocultan (−∞) para que el modelo no pueda mirar hacia delante. |
| Softmax | Cada fila de puntuaciones se convierte en una distribución de probabilidad que suma 1: cuánto atiende este token a cada token anterior. Muchas cabezas muestran patrones claros, como mirar al token anterior o al primer token. |
| Suma ponderada de valores | Cada token reúne una mezcla de los vectores de valor de los tokens a los que atiende, ponderada por las probabilidades de atención. Las 12 cabezas (64 números cada una) se colocan una junto a otra en un único vector de 768 números. |
| Proyección de salida de la atención | Una capa lineal mezcla las salidas de las 12 cabezas en la actualización que la atención suma al flujo residual. |
| Suma residual (atención) | El resultado de la atención se suma al flujo residual en lugar de sustituirlo. La información de las capas anteriores pasa sin modificar; cada capa solo escribe una actualización. |
| LayerNorm 2 | El flujo residual se normaliza de nuevo, esta vez como entrada del MLP. |
| Proyección de subida del MLP | Cada vector de token se expande a 3.072 «neuronas». Cada neurona es un detector de patrones aprendido; su valor indica con qué fuerza está presente el patrón. |
| Activación GELU | Una no linealidad suave: los valores negativos se llevan cerca de cero y los positivos pasan. Para cada token solo unas pocas neuronas quedan muy activas. |
| Proyección de bajada del MLP | Las neuronas activas escriben sus vectores de salida aprendidos de vuelta en 768 dimensiones. Se cree que las capas MLP guardan buena parte del conocimiento factual del modelo. |
| Suma residual (MLP) | La actualización del MLP se suma al flujo residual. Esta es la salida del bloque y la entrada del siguiente. |
| LayerNorm final | Tras el último bloque, el flujo residual se normaliza por última vez. Solo el vector del último token se usa para predecir el siguiente token. |
| Logits | El vector del último token se compara (producto escalar) con cada fila de la matriz de embedding de tokens. GPT-2 reutiliza wte como matriz de salida. Cada uno de los 50.257 resultados es una puntuación bruta para un posible siguiente token. |
| Probabilidades | Las puntuaciones se dividen por la temperatura T (más baja = más concentrada), se convierten en probabilidades y luego se recortan a los k tokens más probables y al menor conjunto cuyas probabilidades suman p. El resto se pone a 0. |
| Muestreo | Un número aleatorio (de la semilla fija, así que las ejecuciones se repiten) elige un token en proporción a su probabilidad. Con temperatura 0 se elige siempre el token más probable. El token se añade al final y toda la pasada se repite para el siguiente. |

#### SmolLM2-135M-Instruct

| Operación (español) | Texto de «Qué ocurre aquí» |
| --- | --- |
| Embedding | Cada id de token selecciona una fila de embed_tokens (49.152 × 576). A diferencia de GPT-2, aquí no se suma un vector de posición: SmolLM2 distingue las posiciones más tarde, dentro de la atención, rotando las consultas y las claves (RoPE). |
| RMSNorm 1 | Cada vector de token se divide por su raíz cuadrática media y luego se multiplica por la ganancia aprendida γ. A diferencia de la LayerNorm de GPT-2, no se resta la media y no hay sesgo β. Es más barata y funciona igual de bien. |
| Proyección Q, K, V | Tres matrices separadas crean la consulta, la clave y el valor de cada token. Hay 9 cabezas de consulta pero solo 3 cabezas de clave/valor de 64 números (atención de consultas agrupadas, GQA), así que K y V tienen un tercio del tamaño de Q. Eso hace la caché KV 3 veces más pequeña. Columnas: Q 0–575, K 576–767, V 768–959. |
| RoPE | Embedding de posición rotatorio (rotary position embedding). Cada cabeza de consulta y de clave (64 números) se divide en 32 pares (la dimensión i con i + 32), y cada par se rota un ángulo θ que crece con la posición p del token. Los primeros pares giran rápido; los últimos apenas se mueven. Tras la rotación, el producto escalar de una consulta y una clave depende de lo separados que estén los dos tokens: así sabe el modelo el orden de las palabras. V no se rota. Columnas: Q 0–575, K 576–767. |
| Puntuaciones de atención | Cada una de las 9 cabezas de consulta compara su consulta (rotada) con las claves de sí mismo y de todos los tokens anteriores. Las cabezas 0–2 comparten la cabeza de clave 0, las 3–5 la cabeza de clave 1 y las 6–8 la cabeza de clave 2. Los tokens posteriores se ocultan (−∞) para que el modelo no pueda mirar hacia delante. |
| Suma ponderada de valores | Cada token reúne una mezcla de vectores de valor, ponderada por las probabilidades de atención. Tres cabezas de consulta leen los mismos vectores de valor, pero cada una con sus propios pesos. Las 9 salidas de cabeza (64 números cada una) se colocan una junto a otra en un único vector de 576 números. |
| Proyección de salida | Una capa lineal mezcla las salidas de las 9 cabezas en la actualización que la atención suma al flujo residual. SmolLM2 no tiene vectores de sesgo en ninguna parte. |
| RMSNorm 2 | El flujo residual se normaliza de nuevo (raíz cuadrática media, solo ganancia γ), esta vez como entrada del MLP. |
| Proyecciones gate y up | Dos matrices expanden cada vector de token a 1.536 neuronas cada una. «up» lleva el contenido y «gate» decide cuánto de él pasa. Columnas: gate 0–1535, up 1536–3071. |
| SwiGLU | La compuerta pasa por SiLU (cerca de 0 para valores negativos, cerca de g para positivos) y multiplica el valor up neurona a neurona. Una neurona es fuerte solo cuando su compuerta se abre y su valor up es grande. Este MLP con compuerta sustituye al GELU de GPT-2 y aprende mejor con el mismo tamaño. |
| Proyección de bajada del MLP | Las 1.536 neuronas escriben sus vectores de salida aprendidos de vuelta en 576 dimensiones. |
| RMSNorm final | Tras el bloque 30, el flujo residual se normaliza por última vez. Solo el vector del último token se usa para predecir el siguiente token. |
| Logits | El vector del último token se compara (producto escalar) con cada fila de la matriz de embedding de tokens. Como GPT-2, SmolLM2 reutiliza embed_tokens como matriz de salida. Cada uno de los 49.152 resultados es una puntuación bruta para un posible siguiente token. |

### 12-3. Información guardada en el navegador

Claves de localStorage y su contenido. Al borrar los datos de este sitio en el navegador, todo vuelve a los valores iniciales.

| Clave | Contenido | Dónde se cambia | Alcance |
| --- | --- | --- | --- |
| `lsd.lang` | Idioma de la interfaz (en / es / zh / ja) | Barra superior, Ajustes | Toda la aplicación |
| `lsd.model` | El modelo elegido | Inicio | Toda la aplicación |
| `lsd.text` | El texto del prompt | Inicio, Experimento | Común a todos los modelos |
| `lsd.chat.<modelo>` | Formato del prompt (chat / raw) y mensaje de sistema | Inicio, Experimento (solo el formato) | Por modelo |
| `lsd.settings.<modelo>` | Los 5 ajustes de generación | Inicio | Por modelo |
| `lsd.ablation.<modelo>` | Factor por parte (las partes con factor 1 no se guardan) | Experimento (desactivar o escalar), «Volver a activar todo» en Inicio | Por modelo |
| `lsd.experiment.<modelo>` | Ajustes de la página Experimento: pestaña, máx. de tokens de salida, temperatura 0, interruptor de grupo K/V, factor que aplica un clic, direcciones A y B, bloque, intensidad máxima, 5 intensidades / 1 intensidad y los ajustes de las cuatro pestañas de estudios (9-15) | Experimento | Por modelo |
| `lsd.weightsFollow` | «Seguir al depurador» de la página Pesos (on / off) | Pesos | Toda la aplicación |
| `lsd.attn2d.view` | La última vista elegida en 2D | 2D | Página |
| `lsd.kv3d.view` | La última vista elegida en 3D | 3D | Página |
| `lsd.kv3d.drag.terrace` / `.spiral` / `.filter` | La elección «Arrastrar» de 3D (move / rotate) | 3D | Por vista |
| `lsd.kv3d.filter.lock` | La vista de cámara fijada de la Torre de Filtro (posición y objetivo), con «Fijar vista» activado | 3D | — |
| `lsd.kv3d.filter.follow` | El modo de seguimiento de la Torre de Filtro (smooth / chase / wide / orbit / cinema) | 3D | — |
| `lsd.kv3d.filter.aim` | «Mirar la gota» con la vista de Filtro fijada (1 / 0) | 3D | — |
| `lsd.net3d.drag` / `.follow` / `.shared` / `.links` / `.spacing` / `.glow` | Ajustes de la vista Red neuronal: Arrastrar, la cámara va al bloque actual, misma escala de color, conexiones dibujadas, separación entre pisos, iluminarlas en la torre (6-9) | 3D | — |
| `lsd.net3d.pins.<arch>` | Neuronas fijadas (bloque, número, color, conexiones visibles) | 3D | Por tipo de modelo |
| `lsd.logLevel` | Nivel de registro de los registros | Registros | Toda la aplicación |

El Cache Storage del navegador guarda, con el nombre de caché `llm-step-debugger-v1`, copias de los archivos del modelo descargados de Hugging Face (se consultan y borran en la página Ajustes).

No se guarda (se pierde al recargar la página): la sesión (tokens generados, posición de parada, registros de operaciones, caché KV), los puntos de interrupción, los resultados de los experimentos, las opciones de las vistas 2D y 3D (casillas, cabeza, bloque), la pestaña y el bloque de Análisis, la celda elegida en un mapa de calor, y el nivel mostrado y el filtro de los registros.

### 12-4. Efectos entre páginas

| Dónde | Acción | Páginas y vistas afectadas |
| --- | --- | --- |
| Barra superior / Ajustes | Cambiar el idioma | El texto de todas las páginas |
| Inicio | Pulsar una tarjeta de modelo | Descarta la sesión y los puntos de interrupción. El modelo de todas las páginas. El formato del prompt, el mensaje de sistema, los ajustes de generación y los del experimento pasan a los valores guardados del nuevo modelo |
| Inicio | Escribir el prompt | El prompt de la página Experimento (mismo valor). El indicador de contexto (mientras Inicio está abierto) |
| Inicio | Cambiar el formato del prompt | El formato del prompt de la página Experimento (mismo valor) |
| Inicio | Cambiar los ajustes de generación | La siguiente sesión. Las comparaciones y direcciones de la página Experimento (temperatura, Top-k, Top-p, semilla) |
| Inicio | Botones de inicio | Una sesión nueva. Abre la página del Depurador. Aplica los factores del experimento |
| Inicio | Volver a activar todo | Los factores de las partes de la página Experimento |
| Indicador de contexto | ⟲ Vaciar | Descarta la sesión. La barra de estado de depuración, la barra de estado inferior y todas las páginas que usan la sesión |
| Barra de estado de depuración / Depurador / teclas | Comandos de paso | Red, 2D, 3D, Pesos, Análisis, minidiagrama de la red, barra de estado de depuración, barra de estado inferior, indicador de contexto |
| Depurador | Poner puntos de interrupción | También pasan a la siguiente sesión |
| Depurador / Red | Pulsar un nombre o una caja de peso | Abre la página Pesos con ese tensor |
| Minidiagrama de la red | Pulsar una caja o una banda | La posición de la sesión (todas las páginas) |
| 2D / 3D | «Ejecutar hasta Bloque N › Softmax» | La posición de la sesión |
| 2D / 3D | «Abrir Bloque N › Softmax en el Depurador ↗» | La posición de la sesión. Abre la página del Depurador |
| 3D (Filtro) | «Abrir este paso en el Depurador ↗» | Abre la página del Depurador |
| Experimento (desactivar o escalar) | Clics en la tabla, ajustes predefinidos, Volver a activar todo | La indicación de partes desactivadas y cambiadas de Inicio. La siguiente sesión iniciada desde Inicio |
| Experimento | Escribir el prompt | El prompt de Inicio (mismo valor) |
| Experimento | Abrir en el Depurador | Una sesión nueva. Depurador, Red, 2D, 3D y el minidiagrama de la red muestran los cambios o la dirección |
| Barra superior | Enlace del origen | Abre la página Ajustes |
| Inicio / Ajustes | Borrar la caché del navegador | De dónde se carga el modelo la próxima vez |

### 12-5. Mensajes de estado

#### Por qué terminó la generación (barra de estado inferior, posición actual del Depurador)

| Texto (español) | Inglés | Condición |
| --- | --- | --- |
| Se alcanzó el límite de N tokens (sube «Máx. de tokens de salida» en Inicio para generar más) | Reached the N-token limit (raise "Max output tokens" on Home for more) | Una ejecución iniciada desde Inicio alcanzó su máximo de tokens de salida |
| Se alcanzó el límite de N tokens | Reached the N-token limit | Una ejecución iniciada desde la página Experimento alcanzó su máximo de tokens de salida |
| Fin del turno: el modelo escribió <\|im_end\|> | End of turn: the model wrote <\|im_end\|> | Con la plantilla de chat de SmolLM2, se eligió el token de fin de respuesta |
| Token de fin de texto <\|endoftext\|> | End-of-text token <\|endoftext\|> | Se eligió el token de fin de texto |
| Token de parada … | Stop token … | Se eligió otro token de parada |
| Se alcanzó el límite de contexto | Context limit reached | Se agotó el límite de contexto |
| Error | Error | Ocurrió un error durante el cálculo (detalles en el registro) |

#### Carga del modelo

| Texto (español) | Inglés |
| --- | --- |
| Leyendo el archivo local | Reading local file |
| Leyendo la caché del navegador | Reading browser cache |
| Descargando de Hugging Face | Downloading from Hugging Face |
| Cargando GPT-2 small… | Loading GPT-2 small… |
| Modelo no cargado | Model not loaded |
| No se pudo cargar el modelo: … | Could not load the model: … |

#### Etapas durante un experimento

| Texto (español) | Inglés | Pestaña |
| --- | --- | --- |
| Modelo sin modificar | Unmodified model | Desactivar o escalar, Abrir en el Depurador |
| Modelo con partes desactivadas | Model with parts switched off | Desactivar o escalar |
| Leyendo el texto sin modificar con partes desactivadas | Reading the unmodified text with parts switched off | Desactivar o escalar |
| Construyendo el vector de dirección | Building the steering vector | Dirección |
| Generando con intensidad s | Generating with strength s | Dirección |
| Leyendo el texto de intensidad 0 con la dirección añadida | Reading the unmodified text with steering | Dirección |
| Error: la dirección A está vacía | Error: Direction A is empty | Dirección |
| Ejecutando el prompt · Repartiendo el logit | Running the prompt · Splitting the logit | Atribución de logits |
| Ejecutando la secuencia repetida · Midiendo la pérdida | Running the repeated sequence · Measuring the loss | Cabezas de inducción |
| Ocultando tokens uno a uno | Occluding tokens | Importancia de la entrada |
| Ejecutando el prompt · Apagando partes una a una | Running the prompt · Switching parts off one by one | Apagar cada cabeza |
| Ejecutando el prompt · Probando otros primeros tokens | Running the prompt · Trying other first tokens | Sumidero de atención |
| Ejecutando los prompts · Buscando las direcciones principales · Lente de logits | Running the prompts · Finding the main directions · Logit lens | Trayectoria residual |
| Ejecutando el prompt limpio y los prompts con ruido · Ejecutando con un lugar devuelto cada vez (ejecuciones) · Repartiendo el logit | Running the clean and noised prompts · Restoring (runs) · Splitting the logit | Memoria de hechos |
| Ejecutando la palabra en cada posición · Ejecutando los dos prompts | Running the word at each position · Running both prompts | Posición |
| Ejecutando el prompt · Generando con el ajuste A (B, C) | Running the prompt · Sampling with setting A (B, C) | Muestreo |
| Ejecutando las líneas · Ejecutando el corte habitual · Ejecutando el corte inusual | Running the lines · Running the usual tokens · Running the unusual tokens | Tokenización |
| Error: el prompt está vacío | Error: The prompt is empty | Pestañas de estudios |

#### Textos cuando no hay sesión

| Página | Texto (español) |
| --- | --- |
| Barra de estado de depuración | Todavía no hay ejecución. [Empieza una en Inicio] |
| Depurador | Todavía no hay sesión / Escribe un prompt en la página Inicio y pulsa «Paso a paso desde el inicio». [Ir a Inicio] |
| 2D / 3D | Todavía no hay sesión / Primero empieza una ejecución desde Inicio. Las vistas 2D (3D) siguen al Depurador paso a paso. |
| Análisis | Todavía no hay sesión / Primero empieza una ejecución desde Inicio. |

#### Botones que no se pueden pulsar, y por qué (en las descripciones emergentes)

| Página | Botón | Texto del motivo |
| --- | --- | --- |
| Inicio | Los 3 botones de inicio | Primero escribe una pregunta en el cuadro Usuario de abajo / Primero escribe un prompt abajo (a la derecha del encabezado) |
| Experimento (desactivar o escalar) | Abrir en el Depurador | Espera a que termine la ejecución / Escribe primero un prompt |
| Experimento (dirección) | ▶ Generar con cada intensidad | Escribe primero la dirección A. |
| Experimento (dirección) | Abrir en el Depurador | Espera a que termine la ejecución / Pulsa primero ▶ Generar con cada intensidad / Cambiaron A, B, el bloque, las intensidades, el prompt o los ajustes: pulsa otra vez ▶ Generar con cada intensidad |
| Indicador de contexto | ⟲ Vaciar | (No se puede pulsar sin sesión. La descripción emergente es la normal) |

### 12-6. Glosario

El significado de los términos que se usan en pantalla.

| Término | Definición |
| --- | --- |
| Token | La unidad con la que el modelo maneja el texto: una palabra, parte de una palabra, un símbolo, una palabra con espacio delante, etc. GPT-2 tiene 50,257 tipos y SmolLM2, 49,152 |
| ID de token | El número de un token en el vocabulario |
| Prompt | La secuencia de tokens que se da primero al modelo. Con la plantilla de chat de SmolLM2 incluye los tokens especiales y el mensaje de sistema |
| Mensaje de sistema | En una plantilla de chat, las instrucciones que van antes del mensaje del usuario |
| Sesión | Una ejecución. Guarda el prompt, los tokens generados, la posición de parada, la caché KV y los puntos de interrupción |
| Pasada | El cálculo de un token (de Embedding a Muestreo). La primera pasada calcula todos los tokens del prompt |
| Operación | La unidad de cálculo en la que el Depurador se detiene en cada paso (12-2) |
| Bloque (capa) | La unidad que se repite en un Transformer: un par de atención y MLP |
| Embedding | La operación que convierte los ID de token en vectores de números |
| Flujo residual | La corriente principal del vector de cada token. Se le suman las salidas de la atención y del MLP de cada bloque |
| LayerNorm / RMSNorm | Operaciones que normalizan un vector. RMSNorm no resta la media y no tiene β |
| Atención | El cálculo en el que cada token reúne información de sí mismo y de los tokens anteriores |
| Consulta (Q), clave (K), valor (V) | Los tres vectores que usa la atención |
| Cabeza | Una unidad de atención que se calcula en paralelo; 64 dimensiones cada una |
| GQA (atención de consultas agrupadas) | Varias cabezas de consulta comparten una cabeza de clave/valor (SmolLM2) |
| Puntuación de atención | El producto escalar de Q y K dividido por √64. Las posiciones futuras son −∞ (enmascaradas) |
| Softmax | Una función que convierte una fila de valores en probabilidades que suman 1 |
| RoPE | Gira Q y K según la posición (SmolLM2) |
| MLP | La parte que procesa cada token por separado. GPT-2: subida → GELU → bajada; SmolLM2: gate y up → SwiGLU → down |
| Neurona | Una dimensión de la capa oculta del MLP (3,072 en GPT-2, 1,536 en SmolLM2) |
| Logit | La puntuación bruta de cada token del vocabulario |
| Temperatura | El valor entre el que se dividen los logits. 0 significa voraz |
| Top-k / Top-p | Conservar solo los candidatos probables: los k más probables / el conjunto más pequeño cuyas probabilidades llegan a p |
| Semilla | La semilla de los números aleatorios del muestreo |
| Caché KV | Guarda las claves y los valores de los tokens anteriores y los reutiliza al calcular el siguiente token |
| Ventana de contexto | El mayor número de tokens que el modelo puede leer de una vez (1,024 en GPT-2, 8,192 en SmolLM2) |
| Punto de interrupción | Una marca en una operación donde la ejecución se detiene |
| Entrar / Pasar por encima / Salir | Avanzar una operación / hasta salir del bloque / hasta el Muestreo |
| Logit lens | Pasa el flujo residual de un bloque intermedio por la normalización final y la matriz de salida para ver la predicción en ese punto |
| Ablación (desactivar) | Poner a 0 la salida de una parte (factor 0) |
| Factor | El valor por el que se multiplica la salida de una parte en la página Experimento (−5 a 5). 1 la deja igual |
| Dirección (steering) | Sumar un vector de dirección (A − B) al flujo residual para cambiar la generación |
| Intensidad | El valor por el que se multiplica el vector de dirección |
| Divergencia KL | Cuánto difieren dos distribuciones de probabilidad. 0 significa iguales |
| Weight tying | Reutilizar la matriz de embedding como matriz de salida (ambos modelos) |

### 12-7. Correspondencia de los textos de la interfaz (español ⇄ inglés)

Los textos fijos de la interfaz (botones, encabezados, casillas, notas breves, etc.) en español y en inglés. Los textos que contienen números o tokens, y las descripciones largas, están en los capítulos anteriores.

#### Barra superior

| Español | Inglés |
| --- | --- |
| Inicio | Home |
| Depurador | Debugger |
| Red | Network |
| 2D | 2D |
| 3D | 3D |
| Pesos | Weights |
| Análisis | Analysis |
| Experimento | Experiment |
| Registros | Logs |
| Ajustes | Settings |
| Mostrar las rutas completas y las URL de los archivos del modelo | Show the full paths and URLs of the model files |
| Modelo no cargado | Model not loaded |
| Cálculo: CPU (JavaScript) | Compute: CPU (JavaScript) |
| Cálculo: GPU | Compute: GPU |
| Dispositivo de cálculo | Compute device |
| Comparar CPU y GPU | Compare CPU and GPU |
| Cargando la vista 3D… | Loading the 3D view… |
| Cargando las vistas 2D… | Loading the 2D views… |

#### Papeles de los tokens

| Español | Inglés |
| --- | --- |
| token especial | special token |
| nombre de rol / salto de línea | role name / line break |
| mensaje de sistema | system message |
| mensaje del usuario | user message |
| respuesta | answer |

#### Orígenes

| Español | Inglés |
| --- | --- |
| archivo local (public/models) | local file (public/models) |
| caché del navegador | browser cache |
| Hugging Face | Hugging Face |
| archivo elegido en Inicio | file chosen on Home |

#### Inicio

| Español | Inglés |
| --- | --- |
| Prompt | Prompt |
| Formato del prompt | Prompt format |
| Plantilla de chat (ChatML) | Chat template (ChatML) |
| Texto sin plantilla | Raw text (no template) |
| Sistema | System |
| (vacío) | (empty) |
| Restaurar el mensaje de sistema por defecto | Restore default system message |
| Usuario | User |
| Vista previa de la tokenización | Tokenization preview |
| total de entrada | input total |
| ␣ = espacio inicial · ↵ = salto de línea | ␣ = leading space · ↵ = line break |
| Se muestra cuando el modelo (y su tokenizador) se han cargado. | Shown when the model (and its tokenizer) has loaded. |
| Mostrar el texto que lee el modelo | Show the text the model reads |
| Empezar | Start |
| Primero escribe una pregunta en el cuadro Usuario de abajo | Type a question in the User box below first |
| Primero escribe un prompt abajo | Type a prompt below first |
| Paso a paso desde el inicio | Step from the start |
| Se detiene en la primera operación (embedding). Avanza una operación cada vez. | Stops at the first op (embedding). Step through one op at a time. |
| Ejecutar hasta un punto de interrupción | Run to breakpoint |
| Generar todo | Generate all |
| Las ejecuciones iniciadas aquí las usan. | Runs started here use them. |
| Editar en Experimento | Edit in Experiment |
| Volver a activar todo | Switch all back on |
| Modelo | Model |
| haz clic para cambiar · se descarta la ejecución actual | click to switch · the current run is discarded |
| parámetros | params |
| bloques | blocks |
| cabezas | heads |
| vocabulario | vocab |
| descarga | download |
| Reintentar | Retry |
| Cargar .safetensors local… | Load local .safetensors… |
| Verificado | Verified |
| No registrado | Unregistered |
| Bloqueado | Blocked |
| Usarlo de todos modos | Use it anyway |
| Cancelar | Cancel |
| No se usó el archivo no registrado, así que no hay ningún modelo cargado. | The unregistered file was not used, so nothing is loaded. |
| Carga detenida: el archivo no pasó las comprobaciones de seguridad | Loading stopped: the file did not pass the safety checks |
| Esperado | Expected |
| Encontrado | Found |
| Borrar y cargar de nuevo | Delete and load again |
| Úsalo solo si confías en el sitio de donde lo obtuviste. | Use it only if you trust the place you got it from. |
| Estructura | Structure |
| Números | Numbers |
| Borrar la caché del navegador | Clear browser cache |
| Máx. de tokens de salida | Max output tokens |
| Temperatura | Temperature |
| Top-k (0 = desactivado) | Top-k (0 = off) |
| Top-p | Top-p |
| Semilla | Seed |
| Se detiene antes en | Stops early at |
| ↺ Por defecto | ↺ Defaults |
| Poner el máximo (1,015) | Set it to the maximum (1,015) |
| Volver al valor por defecto (20) | Back to the default (20) |
| Usar el máximo | Use the maximum |
| o | or |
| Teclado | Keyboard |
| GPT-2 frente a SmolLM2-Instruct | GPT-2 vs SmolLM2-Instruct |
| mira cada parte en Red | see each part on Network |
| Preguntas de ejemplo | Sample questions |
| Prompts de ejemplo | Sample prompts |
| el modelo responde | the model answers |
| el modelo continúa el texto | the model continues the text |
| Cómo se produce un token | How one token is produced |
| Embedding | Embedding |
| Atención | Attention |
| MLP | MLP |
| Logits → muestreo | Logits → sampling |
| Se muestra cuando el modelo se ha cargado. | Shown when the model has loaded. |

#### Indicador de contexto

| Español | Inglés |
| --- | --- |
| CONTEXTO | CONTEXT |
| Vaciar | Reset |
| Vaciar la ventana de contexto: descarta la ejecución actual (texto, caché KV y pasos). El prompt de Inicio se conserva. | Empty the context window: discard the current run (text, KV cache and steps). The prompt on Home is kept. |
| próxima ejecución | next run |
| Casi lleno | Nearly full |
| Lleno | Full |

#### Barra de estado de depuración y barra de estado inferior

| Español | Inglés |
| --- | --- |
| El código en ejecución: versión · rama de git · commit · fecha del commit | The code that is running: version · git branch · commit · commit date |
| versión desconocida | version unknown |
| Todavía no hay ejecución. | No run yet. |
| Empieza una en Inicio | Start one on Home |
| Haz clic para abrir el Depurador | Click to open the Debugger |
| Mostrar los tokens del mensaje de sistema | Show the system message tokens |
| Ocultar los tokens del mensaje de sistema | Hide the system message tokens |
| sistema ▾ | system ▾ |
| Paso automático: pulsa Entrar cada segundo (A) | Auto step: press Step into every second (A) |
| ⟳ Auto | ⟳ Auto |
| Pausa (Esc) | Pause (Esc) |
| Continuar hasta un punto de interrupción (F8) | Continue to breakpoint (F8) |
| Entrar (→) | Step into (→) |
| Pasar por encima (↓) | Step over (↓) |
| Salir (↑) | Step out (↑) |
| Atrás (←) | Back (←) |
| Siguiente token (N) | Next token (N) |
| El paso automático está activado: se pulsa Entrar cada segundo. Cualquier otro comando de paso, Esc o A lo detiene. | Auto step is on: Step into is pressed every second. Any other step command, Esc or A stops it. |
| Detener el paso automático (A o Esc) | Stop auto step (A or Esc) |
| ■ Detener | ■ Stop |
| Abrir el Depurador en esta operación | Open the Debugger at this op |
| Terminado | Finished |
| Token | Token |
| Bloque | Block |
| op. | op |
| Listo | Ready |
| · en ejecución… | · running… |

#### Depurador

| Español | Inglés |
| --- | --- |
| Todavía no hay sesión | No session yet |
| Escribe un prompt en la página Inicio y pulsa «Paso a paso desde el inicio». | Enter a prompt on the Home page and press “Step from the start”. |
| Ir a Inicio | Go to Home |
| ❚❚ Pausa | ❚❚ Pause |
| ▶ Continuar | ▶ Continue |
| ⤵ Entrar | ⤵ Step into |
| ⤼ Pasar por encima | ⤼ Step over |
| ⤴ Salir | ⤴ Step out |
| ◀ Atrás | ◀ Back |
| ⏭ Siguiente token | ⏭ Next token |
| ⏩ Ejecutar hasta el final | ⏩ Run to end |
| ■ Detener auto | ■ Stop auto |
| Pulsa Entrar cada segundo hasta que lo detengas, se llegue a un punto de interrupción o termine la ejecución | Press Step into every second until you stop it, a breakpoint is hit, or the run ends |
| ⟳ Paso automático (1 s) | ⟳ Auto step (1s) |
| ⟲ Nueva ejecución | ⟲ New run |
| Partes desactivadas en esta ejecución (página Experimento) | Parts switched off for this run (Experiment page) |
| En esta ejecución se suma una dirección al flujo residual (página Experimento, pestaña de dirección) | A direction is added to the residual stream in this run (Experiment page, Steering tab) |
| Terminado | Finished |
| En ejecución… | Running… |
| Bloque | Block |
| Op. | Op |
| Pulsa Entrar para empezar. | Press Step into to start. |
| Texto | Text |
| desactivado | off |
| Poner o quitar punto de interrupción | Toggle breakpoint |
| La salida de atención de este bloque está desactivada (0) | The attention output of this block is switched off (0) |
| El MLP de este bloque está desactivado (0) | The MLP of this block is switched off (0) |
| atención | attention |
| Red (pila de llamadas) | Network (call stack) |
| ● = punto de interrupción | ● = breakpoint |
| Detener en la operación en todos los bloques | Break on op in every block |
| Qué ocurre aquí | What happens here |
| forma | shape |
| Neuronas más activas | Most active neurons |
| Dimensiones más grandes | Largest dimensions |
| · desactivada: su patrón se calcula y su salida se sustituye por 0 | · switched off: its pattern is computed, its output is replaced by 0 |
| Todas las cabezas | All heads |
| Q (rotada) | Q (rotated) |
| K (rotada) | K (rotated) |
| Temperatura 0: voraz (greedy), se toma el token con más probabilidad | Temperature 0: greedy, the top token is taken |
| número aleatorio r = | random draw r = |
| Barra del sorteo | Draw bar |
| otros N candidatos | N other candidates |
| token | token |
| probabilidad tras los ajustes de muestreo | probability after sampling settings |
| acum. | cum. |
| Elegido: | Chosen: |
| Es el primer token cuya probabilidad acumulada supera r. | It is the first token whose cumulative probability passes r. |
| Inspección | Watch |
| seleccionado | selected |
| pesos usados | weights used |
| ◀ anterior | ◀ prev |
| siguiente ▶ | next ▶ |
| 64 valores anteriores | Previous 64 values |
| 64 valores siguientes | Next 64 values |
| siguiente | next |
| Respuesta hasta ahora | Answer so far |
| azul embedding · rojo atención · amarillo MLP · verde salida · haz clic para saltar | blue embedding · red attention · yellow MLP · green output · click to jump |
| Candidatos al siguiente token | Next-token candidates |
| T=1 · partes desactivadas / sin modificar | T=1 · parts off / unmodified |
| T=1 · con dirección / intensidad 0 | T=1 · steered / strength 0 |
| Probabilidad sin dirección (intensidad 0), con el mismo texto hasta aquí | Probability without steering (strength 0), same text so far |
| El texto ya difiere del texto de intensidad 0, así que aquí ya no se comparan. | The text now differs from the strength 0 text, so the two are no longer compared here. |
| Probabilidad en el modelo sin modificar, con el mismo texto previo | Probability in the unmodified model, same text so far |
| valores más grandes | largest values |
| id del token: valor | token id: value |

#### Dónde estás (minidiagrama de la red)

| Español | Inglés |
| --- | --- |
| Dónde estás | Where you are |
| Bloque | Block |
| Red ↗ | Network ↗ |
| (haz clic para ir) | (click to go there) |
| antes del bloque 0 · embedding | before block 0 · embedding |
| Relleno = op. actual · clic en una caja para ir | Filled = current op · click a box to jump |

#### Red

| Español | Inglés |
| --- | --- |
| Mostrar el bloque en el que está el depurador | Show the block the debugger is in |
| Seguir al depurador | Follow debugger |
| Modelo completo | Whole model |
| parámetros | parameters |
| Secuencia de tokens | Token sequence |
| embedding de tokens | token embedding |
| embedding de posición | position embedding |
| sin embedding de posición | no position embedding |
| RoPE en la atención | RoPE in attention |
| por bloque | per block |
| Atención | Attention |
| Bloque | Block |
| atención desactivada | attention switched off |
| MLP desactivado | MLP switched off |
| RMSNorm final | final RMSNorm |
| LayerNorm final | final LayerNorm |
| 0 (compartido) | 0 (shared) |
| Muestreo | Sampling |
| la salida de atención | the attention output |
| el MLP | the MLP |
| flujo residual x | residual stream x |
| γ, β  768 cada uno | γ, β  768 each |
| Proyección Q K V | Q K V projection |
| 12 cabezas × 64 | 12 heads × 64 |
| Puntajes | Scores |
| → probab. (suma 1) | → probs (sum 1) |
| suma pond. de V | weighted V |
| Atención × Valor | Attention × Value |
| Proyección de salida | Output projection |
| 3072 neuronas | 3072 neurons |
| rotar Q y K | rotate Q and K |
| La atención mezcla tokens; el MLP trabaja con cada token por separado. | Attention mixes tokens; the MLP works on each token separately. |

#### Pesos

| Español | Inglés |
| --- | --- |
| Matriz completa | Whole matrix |
| Zoom 48 × 48 | Zoom 48 × 48 |
| Mostrar el peso que usa la operación en la que está detenido el depurador | Show the weight used by the op the debugger is stopped at |
| Seguir al depurador | Follow debugger |
| Seleccionado | Selected |
| Operación actual | Current op |
| usa: | uses: |
| sin pesos (esta operación solo hace aritmética con los valores) | no weights (this op only does arithmetic on the values) |
| ; se muestra el último peso usado, | ; showing the last weight used, |
| Parámetros | Parameters |
| Comprimido: cada píxel muestra el mayor \|valor\| que cubre | Squeezed: each pixel shows the largest \|value\| it covers |
| Mapa de calor | Heatmap |
| Haz clic para seleccionar un valor. En la vista de zoom cada celda es un parámetro. | Click to select a value. In the zoom view each cell is one parameter. |
| Distribución | Distribution |
| Valores alrededor de la selección | Values around the selection |
| Qué hace esta matriz | What this matrix does |

#### Análisis

| Español | Inglés |
| --- | --- |
| Todavía no hay sesión | No session yet |
| Primero empieza una ejecución desde Inicio. | Start a run from Home first. |
| Logit lens | Logit lens |
| Todas las cabezas de atención | All attention heads |
| Neuronas del MLP | MLP neurons |
| Primero ejecuta al menos una pasada completa (hasta la LayerNorm final). | Run at least one full pass (to the Final LayerNorm) first. |
| Logit lens: la mejor apuesta para el siguiente token en cada capa | Logit lens: the top next-token guess at every layer |
| más verde = más seguro | green = more confident |
| · calculando la nueva columna… | · computing the new column… |
| var(--G) | var(--G) |
| bloque \\ token | block \\ token |
| nuevo | new |
| en caché | cached |
| embedding | embedding |
| Columnas | Columns |
| Top 5 de la celda bajo el cursor | Top 5 for the hovered cell |
| Pasa el cursor por una celda. | Hover a cell. |
| Seguir al depurador | Follow debugger |
| Este bloque aún no se ha ejecutado. | This block has not run yet. |
| Posición del token | Token position |

#### Experimento (común, desactivar o escalar)

| Español | Inglés |
| --- | --- |
| desactivada (×0) | off (×0) |
| Tipo de experimento | Kind of experiment |
| cabezas S-inhibition 7.3, 7.9, 8.6, 8.10 | S-inhibition heads 7.3, 7.9, 8.6, 8.10 |
| ■ Cancelar | ■ Cancel |
| Ejecutar con el mismo prompt el modelo sin modificar y el modelo con partes desactivadas, y compararlos | Run the unmodified model and the model with parts switched off on the same prompt, and compare |
| ▶ Comparar | ▶ Compare |
| Temperatura 0: ambos modelos toman siempre su token más probable | Temperature 0: both models always take their most likely token |
| Temperatura 0 | Temperature 0 |
| Máx. de tokens de salida | Max output tokens |
| Avanza paso a paso con estas partes desactivadas; los candidatos muestran al lado el modelo sin modificar | Step through the run with these parts switched off; the candidates show the unmodified model next to it |
| Espera a que termine la ejecución | Wait until the run has finished |
| Escribe primero un prompt | Type a prompt first |
| Progreso | Progress |
| Abrir en el Depurador | Open in Debugger |
| Volver a activar todo | Switch all back on |
| No hay nada desactivado ni escalado | Nothing switched off or scaled |
| Un clic aplica | A click applies |
| ×0 (desactivar) | ×0 (off) |
| Factor | Factor |
| Partes que desactivar o escalar | Parts to switch off or scale |
| más débil (0 a 1) | weaker (0 to 1) |
| más fuerte (más de 1) | stronger (over 1) |
| invertida (menos de 0) | turned around (below 0) |
| Prompt | Prompt |
| Formato del prompt | Prompt format |
| Plantilla de chat | Chat template |
| Texto sin plantilla | Raw text |
| Una pregunta en inglés | A question in English |
| El comienzo de un texto en inglés | The start of a text in English |
| Ejemplo | Example |
| objeto indirecto: ¿quién recibe la bebida? | indirect object: who gets the drink? |
| temperatura 0 (voraz) | temperature 0 (greedy) |
| Resultados | Results |
| Cabezas y MLP que desactivar | Heads and MLPs to switch off |
| Las partes, el prompt o los ajustes han cambiado desde esta comparación. Pulsa ▶ Comparar para actualizarla. | The parts, prompt or settings changed since this comparison. Press ▶ Compare to update it. |
| Texto generado | Generated text |
| los dos textos son iguales | the two texts are the same |
| Sin modificar | Unmodified |
| Partes desactivadas | Parts off |
| Cambiado | Changed |
| sin modificar | unmodified |
| partes desactivadas · haz clic en una posición | parts off · click a position |
| cambiado · haz clic en una posición | changed · click a position |
| temperatura 1 | temperature 1 |
| puesto | rank |
| desactivadas | parts off |
| cambiado | changed |

#### Experimento (dirección)

| Español | Inglés |
| --- | --- |
| ▶ Generar con cada intensidad | ▶ Generate at each strength |
| Construye la dirección A − B y genera a partir del prompt una vez por intensidad, con los mismos ajustes y semilla | Build the direction A − B, then generate from the prompt once per strength, with the same settings and seed |
| Pulsa primero ▶ Generar con cada intensidad | Press ▶ Generate at each strength first |
| Dirección A (se suma) | Direction A (added) |
| Dirección B (se resta) | Direction B (subtracted) |
| vacío = tantos espacios como tokens tiene A | empty = as many spaces as A has tokens |
| Bloque en el que entra | Block it enters |
| Intensidad | Strength |
| 5 intensidades | 5 strengths |
| 1 intensidad | 1 strength |
| Genera con −máx, −máx/2, 0, +máx/2 y +máx | Generate at −max, −max/2, 0, +max/2 and +max |
| Genera con 0 y con la intensidad elegida aquí | Generate at 0 and at the strength set here |
| Dibujo del vector | Picture of the vector |
| 2D · haz clic en un punto | 2D · click a point |
| prompt | prompt |
| El vector A − B | The vector A − B |
| longitud del vector | length of the vector |
| flujo residual en este bloque (media) | residual stream at this block (average) |
| Sube | Raises |
| Baja | Lowers |
| El vector multiplicado directamente por la matriz de salida (sin la normalización final): una pista de lo que significa la dirección. | The vector multiplied straight by the output matrix (no final norm): a hint of what the direction means. |
| Se muestra después de ▶ Generar con cada intensidad. | Shown after ▶ Generate at each strength. |
| Prompt de entrada | Input prompt |
| Ejemplos | Examples |
| “ weddings” − espacios, bloque 4 | “ weddings” − spaces, block 4 |
| Los ejemplos se eligieron con GPT-2 small; en este modelo pueden funcionar mejor otros bloques e intensidades. | The examples were chosen on GPT-2 small; on this model other blocks and strengths may work better. |
| Cómo funciona | How it works |
| Texto con cada intensidad | Text at each strength |
| misma semilla · la única diferencia es la dirección · haz clic en una fila | same seed · the only difference is the steering · click a row |
| sin modificar | unmodified |
| el modelo con dirección lee el texto de intensidad 0 | the steered model reads the strength 0 text |
| Elige una fila distinta de 0 para compararla con el modelo sin modificar. | Pick a row other than 0 to compare it with the unmodified model. |
| intensidad 0 | strength 0 |
| con dirección · haz clic en una posición | steered · click a position |
| con dirección | steered |
| Escribe primero la dirección A. | Type direction A first. |
| Las direcciones A y B son cortas a propósito: una palabra o unas pocas. | Direction A and B are short on purpose: a word or a few words. |

#### Experimento (guardar resultados)

| Español | Inglés |
| --- | --- |
| Guardar CSV | Save CSV |
| Copiar tabla | Copy table |
| Copiado | Copied |
| Guardar registro (n) | Save log (n) |
| Borrar registro | Clear log |
| Pulsa otra vez para borrar | Click again to clear |
| [1] Entrada | [1] Input |
| [2] Lo que se cambió | [2] What was changed |
| [3] Salida | [3] Output |
| [4] Dentro del modelo | [4] Inside the model |
| Sin cambios (solo medición) | Nothing changed (measurement only) |


#### Experimento (apagar cada cabeza, sumidero de atención)

| Español | Inglés |
| --- | --- |
| Apagar partes | Switch parts off |
| Direcciones | Directions |
| Leer el interior | Read the inside |
| Entrada | Input |
| Salida | Output |
| Grupo | Group |
| Apagar cada cabeza | Knock out each head |
| ▶ Apagar cada parte | ▶ Knock out every part |
| Cómo se apaga una parte | How a part is switched off |
| Poner a 0 | Set to 0 |
| Poner su media | Set to its mean |
| Partes que más importan | Parts that matter most |
| Parte | Part |
| cambio | change |
| directa | direct |
| total | total |
| Comparar con la atribución de logits | Compare with logit attribution |
| Apagar esta parte y comparar textos → | Switch this part off and compare texts → |
| Sumidero de atención | Attention sink |
| ▶ Medir el sumidero | ▶ Measure the sink |
| Atención al primer token | Attention on the first token |
| Tal cual | As it is |
| <\|endoftext\|> delante | <\|endoftext\|> in front |
| Primer token oculto | First token hidden |
| Longitud del vector del primer token | Length of the first token’s vector |

#### Ajustes

| Español | Inglés |
| --- | --- |
| Copiar | Copy |
| Copiado | Copied |
| De dónde vienen los archivos del modelo | Where model files come from |
| se comprueban en este orden cada vez que se carga un modelo | checked in this order each time a model loads |
| Comprobando el servidor de desarrollo… | Checking for the dev server… |
| Almacenamiento del navegador usado por este sitio: | Browser storage used by this site: |
| Borrar toda la caché del navegador | Clear whole browser cache |
| Volver a comprobar | Re-check |
| versión | version |
| Misma huella que el archivo publicado | Same fingerprint as the published file |
| sin datos de más ni de menos | no extra or missing data |
| sin NaN ni infinitos | no NaN or infinity |
| números no comprobados de nuevo (archivo publicado) | numbers not checked again (published file) |
| en uso | in use |
| Quitar de la caché del navegador | Remove from browser cache |
| usado | used |
| comprobando… | checking… |
| no leído en esta pestaña | not read in this tab |
| Archivo elegido en Inicio | File chosen on Home |
| nombre | name |
| Los navegadores solo dan a la página el nombre del archivo elegido, nunca su carpeta. | Browsers give a page only the name of a chosen file, never its folder. |
| Archivo local | Local file |
| encontrado | found |
| no encontrado | not found |
| Caché del navegador | Browser cache |
| en caché | cached |
| no está en caché | not cached |
| Hugging Face | Hugging Face |
| solo se descarga si faltan 1 y 2 | downloaded only when 1 and 2 are missing |
| ruta | path |
| clave | key |

#### Registros

| Español | Inglés |
| --- | --- |
| Copiado | Copied |
| No se pudo copiar | Copy failed |
| Nivel de registro | Record level |
| Mostrar | Show |
| Filtrar texto | Filter text |
| Copiar todo | Copy all |
| Descargar todo (.log) | Download all (.log) |
| Copiar las N mostradas | Copy the N shown |
| Descargar las N mostradas (.log) | Download the N shown (.log) |
| Limpiar la vista | Clear view |
| No hay entradas. | No entries. |

#### 2D y 3D

| Español | Inglés |
| --- | --- |
| Todavía no hay sesión | No session yet |
| SEGUIR AL DEPURADOR | FOLLOW THE DEBUGGER |
| Sincronizar con el paso actual | Sync with current step |
| BLOQUE (CAPA) | BLOCK (LAYER) |
| CABEZA | HEAD |
| Media de las cabezas activadas | Mean of the heads that are switched on |
| Media | Avg |
| Desactivada en la página Experimento | Switched off on the Experiment page |
| FILAS | ROWS |
| Cabezas (este bloque) | Heads (this block) |
| Bloques (esta cabeza) | Blocks (this head) |
| ESCALA DE COLOR | COLOR SCALE |
| Por fila | Per row |
| Común | Shared |
| Log | Log |
| MOSTRAR | SHOW |
| Carril de la media | Average lane |
| Raíl KV (piezas K y V) | KV rail (K and V tiles) |
| Valores que fluyen a la salida | Values flowing into the output |
| Ocultar enlaces por debajo del 1 % | Hide links below 1% |
| Arcos a todas las claves | Arcs to every key |
| Parte del valor (verde) | Value share (green) |
| Etiquetar los 8 primeros | Label top 8 |
| Ocultar la posición 0 (sumidero) | Hide position 0 (sink) |
| Marcas de los 3 primeros | Top-3 markers |
| Números de puesto (top 5) | Rank numbers (top 5) |
| Mostrar ␣ espacios | Show ␣ spaces |
| Peso en % | Weight as % |
| Animar en cada paso | Animate on each step |
| Cada columna es un token en caché, el más antiguo a la izquierda. Pasa el cursor por una columna para ver su peso · haz clic para inspeccionar | Each column is one cached token, oldest on the left. Hover a column for its weight · click to inspect |
| Más brillante = más atención. Pasa el cursor por una palabra para ver su peso · haz clic para inspeccionar | Brighter = more attention. Hover a word for its weight · click to inspect |
| Media de las cabezas | Mean of the heads |
| media de las cabezas | mean of the heads |
| Arcos más gruesos y amarillos = más peso. | Thicker, yellower arcs = higher weight. |
| Haz clic en una celda para inspeccionarla y seleccionar esa fila. | Click a cell to inspect it and select that row. |
| Cuanto más brillante la palabra, más de su valor fluye a la salida. | The brighter the word, the more of its value flows into the output. |
| No hay nada en caché antes de la primera pasada del prompt. | Nothing is cached before the prompt’s first pass. |
| MEDIA | AVG |
| Elige una cabeza para ver la parte del valor (la media de las cabezas no la tiene). | Pick a head to see the value share (the mean of the heads has none). |
| peso | weight |
| bajo | low |
| alto | high |
| · ● 3 primeros de cada fila | · ● top 3 of each row |
| Cerrar | Close |
| Elige una cabeza para ver su vector de salida (la media de las cabezas no lo tiene). | Pick a head to see its output vector (the mean of the heads has none). |
| Arrastrar | Drag |
| Arrastrar con el botón izquierdo desplaza toda la vista (para llegar a las vueltas inferiores) | Left-drag slides the whole view (to reach the lower turns) |
| Arrastrar con el botón izquierdo gira la vista alrededor de su centro | Left-drag turns the view around its centre |
| Mover | Move |
| Girar | Rotate |
| Frente | Front |
| Lado | Side |
| Arriba | Top |
| comparar Q con cada K | compare Q with every K |
| softmax → pesos | softmax → weights |
| mezclar las V en la salida | mix the V into the output |
| Contexto | Context |
| Caché KV | KV cache |
| Claves comparadas | Keys compared |
| Cálculo | Compute |
| Consulta | Query |
| pos. | pos |
| VENTANA DE CONTEXTO | CONTEXT WINDOW |
| se vuelve ámbar al 80 % y rojo al 95 % | turns amber at 80%, red at 95% |
| TAMAÑO DE LA CACHÉ KV | KV CACHE SIZE |
| ESTE TOKEN | THIS TOKEN |
| tiempo de cálculo | compute time |
| claves comparadas (q·k) | keys compared (q·k) |
| valores mezclados | values mixed |
| SELECCIÓN | SELECTED |
| Haz clic en un pilar o una pieza para ver su clave, su valor y sus pesos. | Click a pillar or a tile to see its key, value and weights. |
| peso de atención | attention weight |
| puntuación antes del softmax | score before softmax |
| en caché desde | cached since |
| Ver el cálculo ▾ | Show calculation ▾ |
| Ocultar el cálculo ▴ | Hide calculation ▴ |
| puntuación del modelo | model’s score |
| peso del modelo | model’s weight |
| pasada del prompt | prompt pass |
| Pesos del token anterior (ver la nota en la escena). | Previous token’s weights (see the note in the scene). |
| · tras RoPE | · after RoPE |
| Clave y valor de la cabeza 0: elige una cabeza para ver los suyos. | Head 0’s key and value: pick a head to see its own. |
| todas las cabezas | all heads |
| media | avg |
| · consulta | · query |
| · generado | · generated |
| · prompt | · prompt |

#### 3D (Filtro)

| Español | Inglés |
| --- | --- |
| VISTA | VIEW |
| ① Torre | ① Tower |
| ② Enfoque | ② Focus |
| ③ Desglose | ③ Breakdown |
| ④ Una tela | ④ One cloth |
| Haz clic en la tela amarilla (el bloque que se está calculando) para enfocarla. | Click the yellow cloth (the block being computed) to focus on it. |
| Al avanzar se mantiene esta vista: la tela sigue al Depurador al siguiente bloque. | Stepping keeps this view: the cloth follows the Debugger into the next block. |
| CABEZA (OPERACIONES DE ATENCIÓN) | HEAD (ATTENTION OPS) |
| Media | Avg |
| Puntuaciones y Softmax tienen una matriz T × T por cabeza. | Scores and Softmax have one T × T matrix per head. |
| Se usa cuando la operación actual es Puntuaciones de atención o Softmax. | Used when the current op is Attention scores or Softmax. |
| MOSTRAR | SHOW |
| Misma escala de altura para todos los bloques | Same height scale for all blocks |
| Rastros de los últimos 3 tokens | Trails of the last 3 tokens |
| Animar en cada paso | Animate on each step |
| ← Torre | ← Tower |
| Arrastrar | Drag |
| Arrastrar con el botón izquierdo desplaza toda la vista (para llegar a los bloques inferiores) | Left-drag slides the whole view (to reach the lower blocks) |
| Arrastrar con el botón izquierdo gira la vista alrededor de su centro | Left-drag turns the view around its centre |
| Mover | Move |
| Girar | Rotate |
| Encendido: la cámara sigue la gota. Arrastrar o hacer zoom la mueve solo hasta el siguiente paso. Solo este botón activa o desactiva el seguimiento | On (lit): the camera follows the drop. Dragging or zooming moves it only until the next step. Only this button turns following on or off |
| Seguir | Follow |
| Frente | Front |
| Lado | Side |
| Arriba | Top |
| CANDIDATOS AL SIGUIENTE TOKEN | NEXT-TOKEN CANDIDATES |
| Se muestra cuando este token llega a las probabilidades (tras la normalización final). | Shown when this token reaches the probabilities (after Final norm). |
| RECORRIDO DE LA GOTA | ROUTE OF THE DROP |
| Se completa a medida que la gota pasa por cada bloque. | Fills in as the drop passes each block. |
| él mismo | itself |
| Por bloque: el token que el nuevo token más leyó (peso de atención, media de las cabezas) y la dimensión que el bloque más cambió. La línea amarilla de la torre une esos puntos. | Per block: the token the new token read most (attention weight, mean of the heads) and the dimension the block changed most. The yellow line on the tower joins these spots. |
| DÓNDE ESTÁS | WHERE YOU ARE |
| token | token |
| op. | op |
| Abrir el Depurador en esta operación | Open the Debugger at this op |
| Abrir este paso en el Depurador ↗ | Open this step in the Debugger ↗ |
| Volver a la Torre | Back to the Tower |
| SELECCIÓN | SELECTED |
| Haz clic en una tela para leer un valor (la amarilla abre Enfoque). | Click a cloth to read a value (the yellow one opens Focus). |
| Haz clic en un pico de la tela grande para leer su valor. | Click a peak of the big cloth to read its value. |
| tela | cloth |
| clave | key |
| dimensión | dimension |
| valor | value |
| media de las cabezas | avg of heads |
| (aquí se reúne la respuesta) | (the answer collects here) |
| (muestreado) | (sampled) |
| haz clic para enfocar esta tela | click to focus on this cloth |
| claves → | keys → |
| dims. → | dims → |

#### 2D (textos del diagrama)

| Español | Inglés |
| --- | --- |
| rojo = peso | red = weight |
| · verde = parte de la salida (peso × \|V\|) | · green = share of the output (weight × \|V\|) |
| aún no calculado para este token | not computed yet for this token |
| peso | weight |
