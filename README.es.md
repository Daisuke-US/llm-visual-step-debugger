<p align="center"><img src="docs/images/logo.png" alt="LLM Visual Step Debugger" width="180"></p>

# LLM Visual Step Debugger

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25567082.svg)](https://doi.org/10.5281/zenodo.25567082)

[English](README.md) · **Español** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

Mira cómo un modelo de lenguaje convierte un prompt en texto, **una operación cada vez**, como en un depurador de programas.
A pesar del nombre, no sirve para buscar ni corregir errores: toma prestados los controles de un depurador (puntos de interrupción, entrar / pasar por encima / salir, inspección de valores) para recorrer el cálculo de un modelo de lenguaje operación a operación y ver lo que ocurre dentro.

En la página Home (Inicio) se puede elegir entre dos modelos reales:

| Modelo | Parámetros | Arquitectura | Operaciones por token |
| --- | --- | --- | --- |
| GPT-2 small (OpenAI, 2019) | 124M | LayerNorm, embedding de posición aprendido, MLP con GELU, 12 bloques | 149 |
| SmolLM2-135M-Instruct (Hugging Face, 2024) | 135M | Tipo Llama: RMSNorm, RoPE, atención de consultas agrupadas (9 cabezas de consulta / 3 de clave y valor), MLP SwiGLU, sin sesgos, 30 bloques. Ajustado para chat: responde preguntas | 395 |

El modelo se ejecuta por completo en tu navegador, con los pesos reales y un paso hacia delante (forward pass) escrito en
TypeScript, así que se puede ver cada valor intermedio y cada peso con sus números reales. El texto que escribes no se envía a ningún servidor.

Con SmolLM2-135M-Instruct, la pregunta se envuelve en la plantilla de chat del modelo (ChatML) antes de dividirla en tokens.
La vista de tokens muestra los tokens especiales `<|im_start|>` y `<|im_end|>`, que indican quién habla, y la
generación se detiene cuando el modelo escribe `<|im_end|>` al final de su respuesta.

**Recomendado: ejecutarla en tu propio PC** (ver [Dos formas de usarla](#dos-formas-de-usarla)). Existe una versión en línea en https://daisuke-us.github.io/llm-visual-step-debugger/, pero descarga unos 817 MB en el navegador y no se recomienda. **No la abras nunca en un móvil ni en una tableta.**

**Guía de instalación y manual de uso (Windows 11): [English](docs/MANUAL.md) · [Español](docs/MANUAL.es.md) · [简体中文](docs/MANUAL.zh-CN.md) · [日本語](docs/MANUAL.ja.md)**

**Especificación de pantallas (cada botón, indicador y comportamiento de cada página): [English](docs/WindowDetail.md) · [Español](docs/WindowDetail.es.md) · [简体中文](docs/WindowDetail.zh-CN.md) · [日本語](docs/WindowDetail.ja.md)**

**Cuentas oficiales** (solo estas las gestiona el autor): X [@LLMStepDebugger](https://x.com/LLMStepDebugger) · YouTube [@LLMStepDebugger](https://www.youtube.com/@LLMStepDebugger)

![La vista dividida con páginas 3D: GPT-2 acaba de elegir «Latin» como la palabra que sigue a «The word computer comes from the». Arriba a la izquierda: 3D · Espiral KV, la consulta comparada con cada clave en caché. Arriba a la derecha: 3D · Terraza de atención, todas las cabezas del bloque 3. Abajo a la izquierda: 2D · Arcos, adónde mira la cabeza 0 del bloque 11. Abajo a la derecha: el Depurador en el muestreo, con «Greek» y «Latin» casi empatados en un 44 % cada uno](docs/images/19-split-view-3d.png)

<sub>La vista dividida con páginas 3D: GPT-2 acaba de elegir «Latin» como la palabra que sigue a «The word computer comes from the». Arriba a la izquierda: 3D · Espiral KV, la consulta comparada con cada clave en caché. Arriba a la derecha: 3D · Terraza de atención, todas las cabezas del bloque 3. Abajo a la izquierda: 2D · Arcos, adónde mira la cabeza 0 del bloque 11. Abajo a la derecha: el Depurador en el muestreo, con «Greek» y «Latin» casi empatados en un 44 % cada uno</sub>

![El Depurador: GPT-2 detenido en el Softmax del bloque 9, con el árbol de operaciones, las probabilidades de atención, el panel de inspección y los candidatos al siguiente token](docs/images/01-debugger.png)

<sub>El Depurador: GPT-2 detenido en el Softmax del bloque 9, con el árbol de operaciones, las probabilidades de atención, el panel de inspección y los candidatos al siguiente token</sub>

## Capturas de pantalla

![La vista dividida de la aplicación: cuatro páginas de una misma ejecución de GPT-2 en una sola ventana, en pausa mientras se calcula la palabra que sigue a «is». Arriba a la izquierda: el Depurador en el bloque 2, Proyección de subida del MLP. Arriba a la derecha: 3D · Red neuronal, con los pisos ya calculados iluminados. Abajo a la izquierda: 2D · Mapa de calor, qué tokens lee cada cabeza. Abajo a la derecha: Análisis · Logit lens, la mejor apuesta para el siguiente token después de cada bloque](docs/images/00-split-view.png)

<sub>La vista dividida de la aplicación: cuatro páginas de una misma ejecución de GPT-2 en una sola ventana, en pausa mientras se calcula la palabra que sigue a «is». Arriba a la izquierda: el Depurador en el bloque 2, Proyección de subida del MLP. Arriba a la derecha: 3D · Red neuronal, con los pisos ya calculados iluminados. Abajo a la izquierda: 2D · Mapa de calor, qué tokens lee cada cabeza. Abajo a la derecha: Análisis · Logit lens, la mejor apuesta para el siguiente token después de cada bloque</sub>

<table>
<tr><td width="50%"><a href="docs/images/05-3d-attention-terrace.png"><img src="docs/images/05-3d-attention-terrace.png" alt="3D · Terraza de atención: todas las cabezas de un bloque a la vez; la altura de cada columna = cuánto lee cada cabeza cada token en caché"></a><br><sub>3D · Terraza de atención: todas las cabezas de un bloque a la vez; la altura de cada columna = cuánto lee cada cabeza cada token en caché</sub></td><td width="50%"><a href="docs/images/06-3d-kv-spiral.png"><img src="docs/images/06-3d-kv-spiral.png" alt="3D · Espiral KV: la consulta de una cabeza se compara con cada clave en caché y mezcla sus valores"></a><br><sub>3D · Espiral KV: la consulta de una cabeza se compara con cada clave en caché y mezcla sus valores</sub></td></tr>
<tr><td width="50%"><a href="docs/images/07-3d-filter.png"><img src="docs/images/07-3d-filter.png" alt="3D · Filtro: toda la pasada de un token, una tela por bloque, y el siguiente token como una gota que cae en la taza"></a><br><sub>3D · Filtro: toda la pasada de un token, una tela por bloque, y el siguiente token como una gota que cae en la taza</sub></td><td width="50%"><a href="docs/images/03-2d-arcs.png"><img src="docs/images/03-2d-arcs.png" alt="2D · Arcos: adónde va la atención de la consulta, con el peso de cada token (rojo) y su parte en la salida (verde)"></a><br><sub>2D · Arcos: adónde va la atención de la consulta, con el peso de cada token (rojo) y su parte en la salida (verde)</sub></td></tr>
<tr><td width="50%"><a href="docs/images/04-2d-heatmap.png"><img src="docs/images/04-2d-heatmap.png" alt="2D · Mapa de calor: cabezas × tokens en caché de un bloque"></a><br><sub>2D · Mapa de calor: cabezas × tokens en caché de un bloque</sub></td><td width="50%"><a href="docs/images/14-2d-text.png"><img src="docs/images/14-2d-text.png" alt="2D · Texto: un contexto largo teñido según la atención, con las claves principales ordenadas"></a><br><sub>2D · Texto: un contexto largo teñido según la atención, con las claves principales ordenadas</sub></td></tr>
<tr><td width="50%"><a href="docs/images/08-experiment-scale.png"><img src="docs/images/08-experiment-scale.png" alt="Experimento · Desactivar o escalar partes: algunas cabezas debilitadas, reforzadas o invertidas, comparadas con el modelo sin modificar"></a><br><sub>Experimento · Desactivar o escalar partes: algunas cabezas debilitadas, reforzadas o invertidas, comparadas con el modelo sin modificar</sub></td><td width="50%"><a href="docs/images/09-experiment-steering.png"><img src="docs/images/09-experiment-steering.png" alt="Experimento · Steering: Love − Hate sumado en el bloque 2, el mismo prompt generado con cinco intensidades"></a><br><sub>Experimento · Steering: Love − Hate sumado en el bloque 2, el mismo prompt generado con cinco intensidades</sub></td></tr>
<tr><td width="50%"><a href="docs/images/02-network.png"><img src="docs/images/02-network.png" alt="Red: toda la arquitectura; dentro de la atención, Scores → Softmax → Attention × Value"></a><br><sub>Red: toda la arquitectura; dentro de la atención, Scores → Softmax → Attention × Value</sub></td><td width="50%"><a href="docs/images/15-debugger-smollm2-rope.png"><img src="docs/images/15-debugger-smollm2-rope.png" alt="Depurador con SmolLM2-135M-Instruct: ángulos de rotación de RoPE sobre los tokens de la plantilla de chat"></a><br><sub>Depurador con SmolLM2-135M-Instruct: ángulos de rotación de RoPE sobre los tokens de la plantilla de chat</sub></td></tr>
<tr><td width="50%"><a href="docs/images/11-weights.png"><img src="docs/images/11-weights.png" alt="Pesos: el embedding de tokens wte (50.257 × 768) como mapa de calor, con su distribución y los valores exactos"></a><br><sub>Pesos: el embedding de tokens wte (50.257 × 768) como mapa de calor, con su distribución y los valores exactos</sub></td><td width="50%"><a href="docs/images/12-analysis-logit-lens.png"><img src="docs/images/12-analysis-logit-lens.png" alt="Análisis · Logit lens: la mejor apuesta para el siguiente token después de cada bloque"></a><br><sub>Análisis · Logit lens: la mejor apuesta para el siguiente token después de cada bloque</sub></td></tr>
<tr><td width="50%"><a href="docs/images/13-analysis-mlp-neurons.png"><img src="docs/images/13-analysis-mlp-neurons.png" alt="Análisis · Neuronas del MLP: las neuronas más activas de un bloque"></a><br><sub>Análisis · Neuronas del MLP: las neuronas más activas de un bloque</sub></td><td width="50%"><a href="docs/images/10-home.png"><img src="docs/images/10-home.png" alt="Inicio: SmolLM2-135M-Instruct en modo plantilla de chat, con los mensajes de sistema y de usuario, los tokens ChatML coloreados y la tabla GPT-2 vs SmolLM2"></a><br><sub>Inicio: SmolLM2-135M-Instruct en modo plantilla de chat, con los mensajes de sistema y de usuario, los tokens ChatML coloreados y la tabla GPT-2 vs SmolLM2</sub></td></tr>
</table>

## Dos formas de usarla

| | **En tu propio PC** (recomendado) | **En línea**: solo abrir el enlace (no recomendado) |
| --- | --- | --- |
| Cómo | Obtén el código de GitHub y luego `npm install`, `npm run download-model -- all`, `npm start` | Abre https://daisuke-us.github.io/llm-visual-step-debugger/ en Chrome o Edge |
| Qué necesitas | Git, Node.js 20 o posterior, **unos 2 GB libres en disco (se recomiendan 5 GB o más)** y **8 GB de RAM o más (se recomiendan 16 GB o más)**; la tarjeta gráfica (GPU) es opcional | Solo Chrome o Edge en un PC (de sobremesa o portátil) con **8 GB de RAM o más (se recomiendan 16 GB o más)** y **aproximadamente 1 GB libre en disco para el almacenamiento del navegador (se recomiendan 3 GB o más)** |
| Pesos del modelo | Se descargan una vez con `npm run download-model` y se guardan como archivos normales | Se descargan de Hugging Face la primera vez que se usa cada modelo (GPT-2 unos 548 MB, SmolLM2 unos 269 MB) |
| Dónde se guardan | En `public/models/` dentro de la carpeta del proyecto; la página Settings muestra la ruta completa | En el almacenamiento propio del navegador (Cache Storage). No es un archivo que puedas ver en el Explorador; la página Settings muestra la URL de Hugging Face de la que vinieron |
| Cuánto duran | Hasta que borres los archivos | Se mantienen de un día para otro, pero se pierden si borras los datos del sitio, si el navegador libera espacio porque el disco está casi lleno o si abres la aplicación en otro navegador. Entonces se descargan de nuevo |
| Archivos de registro en disco | Sí, en `logs/` | No (solo la página Logs) |
| Móviles y tabletas | No compatible | **No la abras nunca en un móvil ni en una tableta** |

> [!WARNING]
> **La versión en línea descarga unos 817 MB en total** (GPT-2 unos 548 MB + SmolLM2 unos 269 MB) en el almacenamiento del navegador, en tu disco.
> Si al disco le queda poco espacio libre, puede llenarse. Comprueba primero el espacio libre. No recomendamos usar la aplicación en línea.
>
> **No la abras nunca en un móvil ni en una tableta.** Descargaría unos 817 MB, con un gran consumo de datos móviles y de almacenamiento, y los móviles y tabletas no son compatibles.

**Recomendamos obtener el código de GitHub y ejecutarla en tu propio PC**: los archivos grandes se descargan una sola vez, puedes ver dónde están y los problemas quedan en archivos de registro. No recomendamos la versión en línea.

Las dos formas necesitan Chrome o Edge en un ordenador de sobremesa o portátil: la pestaña usa entre 1 y 3 GB de memoria. No funciona en móviles ni tabletas.

**Memoria (RAM) y velocidad**: funciona con 8 GB de RAM, pero cierra antes las demás aplicaciones. En un portátil con 8 GB (Intel Celeron N5100, Windows 11), el uso de memoria de todo el PC llegó a unos 7,7 GB. Con 16 GB o más se trabaja con holgura. Con una CPU de gama baja, una generación puede tardar desde decenas de segundos hasta unos 2 minutos (en ese portátil, GPT-2 con 20 tokens: 129 s en la CPU y 31 s en la GPU). Activar la GPU (**Settings → Dispositivo de cálculo → GPU (WebGPU)**) lo hace unas 4 veces más rápido.

Funciona en cualquier sistema operativo (Windows, macOS o Linux) en el que funcionen Node.js y Chrome o Edge. Se usa a diario en Windows 11 y las comprobaciones automáticas se ejecutan en Linux. El manual paso a paso está escrito para Windows 11.

**Tarjeta gráfica (GPU), opcional**: la aplicación puede calcular con la tarjeta gráfica, pero no la necesita. La opción predeterminada es la CPU, cuyos resultados están comprobados con PyTorch. El modo GPU usa WebGPU en el navegador (se recomienda Chrome o Edge), funciona con las dos formas de ejecutar la aplicación y ejecuta tanto GPT-2 small como SmolLM2. Los prompts largos y `Generate all` van mucho más rápido, y la ejecución paso a paso funciona igual.

- **Cómo activarla**: abre **Settings → Dispositivo de cálculo** y elige **GPU (WebGPU)**. La aplicación busca una tarjeta gráfica y muestra su nombre (**GPU encontrada: …**). El cambio se aplica a la siguiente ejecución que empieces desde Home, y mientras la GPU está elegida, la barra superior lo muestra en todas las páginas.
- **Si no se puede usar ninguna GPU**: la página dice **GPU no disponible** y se usa la CPU. Si una ejecución en la GPU falla, la aplicación continúa en la CPU y muestra el error. En la página Experimento, **Desactivar o escalar partes** y **Sumar una dirección (steering)** también usan la GPU; los demás estudios y las ejecuciones con una fórmula editada siempre usan la CPU.
- **Cómo comprobarla**: **Comparar CPU y GPU**, en la misma página, ejecuta el modelo una vez en cada una. Diferencias de unos 0,000001 son normales (la GPU suma en otro orden); por encima de 0,001, esa GPU no calcula bien y conviene volver a la CPU.

El modo GPU solo se ha probado con los tres chips gráficos de abajo. En todos, los tokens generados en la GPU fueron los mismos que en la CPU. Otras tarjetas (NVIDIA, AMD, Intel o Apple) deberían funcionar si el navegador admite WebGPU, pero no se han probado y pueden dar errores: que no funcionen, que vayan lentas o que den valores incorrectos.

| Chip gráfico | PC en el que se probó | Velocidad frente a la CPU del mismo PC |
| --- | --- | --- |
| AMD Radeon 680M (integrado en la CPU) | PC con Ryzen 7 6800H | GPT-2 unas 3,8×, SmolLM2 unas 4,7× más rápido |
| AMD Radeon 8060S (integrado en la CPU) | PC con AMD Strix Halo | SmolLM2 unas 3,6× más rápido |
| NVIDIA GeForce GTX 1050 Ti (4 GB) | PC | GPT-2 unas 3,4× más rápido |

Cada velocidad se midió una o pocas veces, así que en tu PC los números serán distintos.

## Idioma de la pantalla

Las pantallas se pueden mostrar en **inglés, español, chino simplificado o japonés**. Elige el idioma con el selector
**EN | ES | 中文 | 日本語** del extremo derecho de la barra superior, o en el panel Idioma de la página Settings (Ajustes).
El inglés es el idioma por defecto, sea cual sea el idioma del navegador; la elección se guarda en el navegador. Cambiar de idioma solo
vuelve a dibujar las pantallas: el modelo cargado, la ejecución en curso y la posición del paso se mantienen.

Los nombres de los pesos (`q_proj`, `wte`, …), las fórmulas, símbolos como Q/K/V, la entrada y la salida del modelo y la
página Logs (Registros) siguen en inglés. **Escribe el prompt en inglés, sea cual sea el idioma de la pantalla**: los dos modelos se
entrenaron casi solo con texto en inglés, y los demás caracteres se dividen en tokens de bytes, así que la salida
suele no tener sentido (Home muestra un aviso).

## Ejecutar en tu PC

Para una guía paso a paso (instalar Git y Node.js, descargar los modelos, iniciar y detener la aplicación, solución de problemas),
consulta el manual: **[docs/MANUAL.es.md](docs/MANUAL.es.md)** (Windows 11). La versión corta:

```bash
npm install
npm run download-model                  # opcional: guarda GPT-2 (≈548 MB) en public/models/gpt2/
npm run download-model -- smollm2       # opcional: guarda SmolLM2-135M-Instruct (≈269 MB) en public/models/smollm2-135m-instruct/
npm start                               # compila la app y abre http://localhost:5173
```

> **¿Windows 11 dice "No se puede cargar el archivo npm.ps1 porque la ejecución de scripts está deshabilitada en este sistema"?** Es muy habitual en un PC con Windows 11 recién configurado. npm está instalado; la configuración predeterminada de PowerShell lo bloquea. Ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, confirma y vuelve a abrir PowerShell (o escribe `npm.cmd` en lugar de `npm`). Detalles y captura: [manual, apartado 2-3](docs/MANUAL.es.md).

`npm start` compila la aplicación cada vez que arranca (unos segundos), así que siempre ejecuta el código que tienes; se detiene con `Ctrl + C`. Para cambiar el código, `npm run dev` inicia en su lugar el servidor de desarrollo, que recarga la página cada vez que cambia un archivo.

`npm run download-model -- all` guarda los dos. Si te saltas `download-model`, la aplicación descarga los archivos de Hugging Face
la primera vez que eliges un modelo y los guarda en la caché del navegador. También puedes cargar un archivo
`model.safetensors` de GPT-2 o de SmolLM2 desde la página Home (la arquitectura se detecta por los nombres de los pesos).

Los archivos del modelo se comprueban antes de usarlos: las descargas vienen de una versión fija de Hugging Face, el SHA-256 de cada archivo se compara con el publicado cada vez que se lee, y se rechaza un `.safetensors` con datos ocultos, incompletos o con valores NaN. Si abres un archivo tuyo, la aplicación avisa de que su origen es desconocido y pregunta antes de usarlo.

Cambiar de modelo descarta la ejecución en curso y libera los pesos anteriores; solo hay un modelo en memoria a la vez (unos 0,5 GB).

Para detenerla, pulsa Ctrl + C en la ventana de comandos y cierra también la pestaña de la aplicación (el modelo está en la memoria de la pestaña y no se libera hasta que la cierras).

### Actualizar a la última versión

La aplicación en GitHub recibe correcciones (también de seguridad en las bibliotecas que usa) y funciones nuevas. La copia de tu PC no cambia sola, así que actualízala **antes de cada uso**, o al menos cuando se anuncie una versión nueva. Detén la aplicación (`Ctrl + C`) y ejecuta esto en su carpeta:

```bash
git pull        # trae el código más reciente de GitHub ("Already up to date." = no hay nada nuevo)
npm install     # añade o actualiza las bibliotecas que necesita la nueva versión (rápido si nada cambió)
npm start
```

Los modelos descargados en `public/models/` se conservan; no hace falta descargarlos otra vez. Para ver qué cambió, lee [CHANGELOG.md](CHANGELOG.md) (en inglés) o la [página de Releases](https://github.com/Daisuke-US/llm-visual-step-debugger/releases). Si `git pull` se detiene con "Your local changes … would be overwritten", no se ha perdido nada: consulta la [apartado 6-3 del manual](docs/MANUAL.es.md#6-3-actualizar-a-la-última-versión).

## Páginas

| Página | Qué muestra |
| --- | --- |
| Home (Inicio) | Selector de modelo (GPT-2 / SmolLM2-Instruct) con una comparación pieza por pieza, prompt (en SmolLM2-Instruct: mensajes de sistema y de usuario envueltos en la plantilla de chat, o texto sin plantilla), tokenización en directo coloreada por papel, con el número de tokens de cada papel y el total de entrada, ajustes de muestreo con valores por defecto de cada modelo (siempre dentro del rango que el modelo admite, ver abajo) y tres formas de empezar: **Step from the start** (Paso a paso desde el inicio), **Run to breakpoint** (Ejecutar hasta un punto de interrupción) y **Generate all** (Generar todo), arriba del todo; bajo el prompt, un cuadro **Output** (Salida) de solo lectura muestra el texto generado |
| Debugger (Depurador) | Avanza por las operaciones de cada token (149 en GPT-2, 395 en SmolLM2), incluida RoPE con sus ángulos de rotación y las cabezas de atención de consultas agrupadas, coloreadas según la cabeza de clave y valor que comparten: árbol de operaciones con puntos de interrupción (una etiqueta **BP** marca los bloques que tienen uno; el bloque en ejecución también se pliega con un clic), el tensor de la operación actual, mapas de atención, panel de inspección con valores exactos, línea de tiempo, candidatos al siguiente token con una **barra del sorteo** (la banda de 0–100% repartida según la probabilidad de cada candidato, y dónde cae el número aleatorio r), **paso automático** y **Where you are** (Dónde estás), una copia pequeña del diagrama de Network con el bloque y la operación actuales rellenos |
| Network (Red) | Arquitectura completa con el número de parámetros y diagrama de bloques con la operación actual resaltada. Dentro de la atención, **Scores** (QKᵀ/√d) → **Softmax** (probabilidades que suman 1) → **Attention × Value** (Atención × Valor) son cajas separadas, y Softmax se dibuja para que destaque |
| 2D | Tres vistas planas de la misma atención, con todos los tokens de la caché en una pantalla, sincronizadas con el paso del depurador. **Arcs** (Arcos): arcos de la consulta a cada clave. **Heatmap** (Mapa de calor): cabeza × token (o bloque × token). **Text** (Texto): el contexto como texto teñido según la atención |
| 3D | Dos vistas 3D de la caché KV, sincronizadas con el paso del depurador. **Attention terrace** (Terraza de atención): todas las cabezas a la vez, una fila por cabeza y una columna por token en caché; la altura de la columna es el peso de atención, con las baldosas K y V de la caché delante. **KV spiral** (Espiral KV): una cabeza paso a paso; la caché sube en espiral un escalón por token, la consulta se compara con cada clave (tubos según el peso) y los valores se mezclan en el vector de salida de la cabeza. Indicadores de la ventana de contexto (usado / máximo, ámbar desde el 80 %, rojo desde el 95 %), memoria KV, tiempo por token y lecturas de claves por token. Haz clic en una columna o baldosa y **Ver el cálculo** muestra paso a paso cómo salió su peso con los números de la ejecución: q·k, ÷ √d_k (la puntuación), exp, la suma de la fila y el peso, cada uno comparado con el valor del propio modelo. **Filter** (Filtro): toda la pasada de un token como una cafetera de goteo, una tela por bloque (flujo residual, token × dimensión); el siguiente token es una gota que cae en una taza con la respuesta hasta ahora; su recorrido es una línea amarilla que pasa, en cada bloque terminado, por el punto donde el nuevo token reaccionó más (el token que más leyó × la dimensión que el bloque más cambió), con rastros tenues de los últimos 3 tokens. Haz clic en la tela amarilla para ver las operaciones de ese bloque, o abre cualquier tela sola y en grande (**④ Una tela**). El Bloque n de la torre y el Bloque n de la Attention terrace son el mismo bloque: un clic salta de uno a otro. **Neural net** (Red neuronal): toda la red como una torre, un piso por bloque con las cabezas de atención, el flujo residual y todas las neuronas MLP del token más reciente, que se encienden al avanzar; haz clic en una neurona para dibujar sus conexiones más fuertes (peso × valor); fija neuronas para apagarlas (a 0 o a su media) y ver cómo cambian las probabilidades del siguiente token, o para comparar sus valores en dos prompts. Se fija en la propia torre: doble clic en una neurona, o el botón 📌 de su etiqueta, para fijarla o quitar el pin, y clic derecho para un menú. La tarjeta Neuronas más activas muestra las 5 primeras de un bloque con botones para fijar y Fijar las 3 primeras, y las ilumina en la torre (hasta 20 pines) |
| Weights (Pesos) | Todos los tensores de parámetros (148 en GPT-2, 272 en SmolLM2): mapa de calor, zoom hasta valores sueltos, distribución y tabla de valores |
| Analysis (Análisis) | Logit lens, todas las cabezas de atención de un bloque y las neuronas del MLP más activas |
| Experiment (Experimento) | Dieciséis pestañas en siete grupos (Apagar partes, Cambiar fórmulas, Direcciones, Leer el interior, Entrada, Salida, Entrenar un alumno; en un teléfono, un menú de grupos). **Desactivar o escalar partes**: multiplica cabezas de atención, la atención completa de un bloque o su MLP por un factor (×0 = desactivar, ×0.5, ×2, ×−1, …) y compara con el modelo sin modificar: los dos textos, la probabilidad de cada token y los mejores candidatos. **Sumar una dirección (steering)**: suma la diferencia de dos prompts (por ejemplo Love − Hate) al flujo residual en un bloque y compara los textos con varias intensidades. **Encontrar una dirección**: construye esa dirección a partir de dos grupos de frases (por ejemplo positivas y negativas) y mira en qué bloque los separa mejor. Las dos ejecuciones se pueden recorrer paso a paso en el Depurador. Además, **Intercambiar valores (patching)** y seis estudios con vista 3D: **Atribución de logits**, **Cabezas de inducción**, **Importancia de la entrada**, **Trayectoria residual**, **Memoria de hechos**, **Posición** (ver abajo), además de **Apagar cada cabeza** (cada cabeza, atención y MLP apagados por turnos y ordenados, con una torre de cabezas en 3D) y **Sumidero de atención**, y dos pestañas sobre el texto que entra y sale: **Tokenización** y **Muestreo**, y **Destilación**, donde dos alumnos diminutos aprenden la distribución del siguiente token del modelo (ver abajo). **¿Y si…? (fórmulas)**: cambia fórmulas del modelo como en el Depurador y compáralo con el modelo original sobre el mismo texto (KL, entropía, puesto, primera diferencia, el interior del modelo), haz un barrido de un número de una fórmula y exporta el resultado para análisis (JSON + CSV, claves en inglés, sin redondear). Todos los resultados se pueden guardar en CSV para Excel |
| Logs (Registros) | El registro de la aplicación: filtrar, copiar, descargar y nivel de registro |
| Settings (Ajustes) | Idioma de la pantalla; de dónde se leyó cada archivo del modelo (archivo local, caché del navegador o Hugging Face) con su ruta o URL completa; el resultado de la comprobación de seguridad y el SHA-256 de cada archivo; almacenamiento del navegador usado y botones para quitar un modelo de la caché del navegador o vaciarla |

## Ajustes de generación

Cada número de Home se mantiene dentro del rango que admite el modelo cargado. Un valor por encima del máximo se convierte
en el máximo al instante; una casilla se puede vaciar mientras escribes y recibe su mínimo cuando sales de ella. El rango aparece
debajo de cada casilla.

| Ajuste | Rango |
| --- | --- |
| Max output tokens (Máx. de tokens de salida) | De 1 a (longitud de contexto − tokens del prompt): contexto de 1.024 en GPT-2 y 8.192 en SmolLM2. Se muestra p. ej. como `hasta 1,015` (al pasar el ratón: `contexto 1,024 − prompt 9`). Por debajo del valor por defecto del modelo (20 / 128), la casilla se pone en rojo con un aviso y los botones **Volver al valor por defecto** / **Poner el máximo** |
| Temperature (Temperatura) | 0 – 3 (0 = tomar siempre el token más probable) |
| Top-k | 0 – tamaño del vocabulario (50.257 / 49.152); 0 = desactivado |
| Top-p | 0 – 1 |
| Seed (Semilla) | 0 – 4.294.967.295 |

La casilla de tokens de salida de la página Experiment se mantiene entre 1 y 200.

## Experiment: desactivar, escalar y dirigir

La página Experiment muestra una tabla de bloques × cabezas de atención, más la salida completa de la atención de cada bloque (Attn) y su
MLP. Haz clic en una celda para desactivar esa parte: su salida se sustituye por 0 antes de sumarse al flujo residual
(ablación por cero). Las conexiones residuales se mantienen, así que el modelo funciona como si solo faltara esa parte.
Haz clic en el número de un bloque para cambiar todas sus cabezas, o en el número de una cabeza para cambiarla en todos los bloques. En SmolLM2
también puedes cambiar un grupo de clave y valor completo (3 cabezas de consulta) con un clic.

En lugar de desactivar una parte, puedes multiplicar su salida por un **factor**: elige ×0 (desactivar), ×0.5, ×2, ×−1
o cualquier valor de −5 a 5 en la barra de herramientas y haz clic en las celdas. Cada celda muestra su factor y su color
(rojo = desactivada, naranja = más débil, azul = más fuerte, morado = invertida). Haz clic otra vez con el mismo factor
para devolver la parte a su estado normal.

**▶ Compare** (Comparar) ejecuta el modelo sin modificar y el modelo con partes desactivadas con el mismo prompt, ajustes y semilla
(temperatura 0 por defecto), y muestra:

- los dos textos generados, con el primer token en el que difieren en rojo;
- para cada token del texto sin modificar, su probabilidad en los dos modelos y la divergencia KL de las dos
  distribuciones. Para ello, el modelo con partes desactivadas lee el texto sin modificar en una sola pasada, así que cada posición
  se compara incluso después de que los textos libres se separen;
- los 5 mejores candidatos de los dos modelos en la posición elegida.

**Open in Debugger** (Abrir en el Depurador) recorre paso a paso la ejecución con las partes desactivadas. Las operaciones desactivadas se marcan con **OFF** en el árbol, las
cabezas aparecen tachadas y los candidatos muestran al lado la probabilidad del modelo sin modificar (mientras los dos
textos sigan siendo iguales). Network pone en gris esas partes. Mientras haya partes desactivadas, las ejecuciones que empiezan en Home también
las usan; Home lo indica junto a los botones de inicio. Las partes se guardan por modelo en el navegador.

Los botones **Example** (Ejemplo) cargan una tarea clásica de la investigación en interpretabilidad,
`When Mary and John went to the store, John gave a drink to` (Wang et al., 2022, “Interpretability in the Wild”).
GPT-2 small responde ` Mary` (44,6 %). Con GPT-2, dos botones más desactivan grupos de cabezas encontrados en ese artículo
(probabilidades medidas con PyTorch en la CI, `scripts/reference.py`):

| Desactivado | p(` Mary`) | p(` John`) |
| --- | --- | --- |
| nada | 44,6 % | 6,0 % |
| cabezas name mover 9.6, 9.9, 10.0 (copian el nombre a la salida) | 25,2 % (` them` pasa a ser el primero) | 6,3 % |
| cabezas S-inhibition 7.3, 7.9, 8.6, 8.10 (suprimen el nombre repetido) | 34,2 % | 15,5 % |
| solo las cabezas 9.6 y 9.9 | 47,5 % (otras cabezas toman el relevo) | 4,7 % |

Una comparación de 10 tokens nuevos tarda unas tres veces lo que tarda generarlos una vez (ejecución sin modificar, ejecución con
partes desactivadas y una pasada para leer el texto).

### Steering (dirigir el modelo)

La pestaña **Add a direction (steering)** (Sumar una dirección) suma una dirección al flujo residual (activation addition,
Turner et al., 2023). Escribe **Dirección A** y **Dirección B** (prompts cortos; B puede quedar vacío y entonces se rellena
con espacios). En el bloque elegido se promedia el flujo residual de cada uno sobre sus tokens, y el vector es A − B.
Después, el prompt se genera con cinco intensidades (−máx, −máx/2, 0, +máx/2, +máx), o con 0 y una intensidad, con los
mismos ajustes y la misma semilla, sumando intensidad × vector al flujo residual que entra en ese bloque en todas las
posiciones menos la primera.

- La tarjeta del vector muestra su longitud junto a la longitud media del flujo residual en ese bloque, y los tokens que
  más sube y baja. Un dibujo en 2D muestra A, B y adónde mueve cada intensidad el prompt.
- Haz clic en una fila para comparar esa intensidad con la intensidad 0 token a token, o ábrela en el Depurador, donde la
  operación que recibe el vector lleva la etiqueta **STEER**.
- Los ejemplos se eligieron con GPT-2: Love − Hate en el bloque 6 desde `I think that you are` (+0,5 escribe “a good person”),
  Happy − Sad en el bloque 4 desde `Today I feel`, y ` weddings` en el bloque 4 desde `I went up to my friend and said`
  (+0,5 escribe “the best wedding ever”).
- El vector es más o menos tan largo como el propio flujo residual, así que con intensidades de 2 o más el texto se
  convierte en palabras repetidas; la intensidad máxima por defecto es 1. El steering solo se aplica a las ejecuciones que
  empiezan en esta pestaña.

### Encontrar una dirección

La pestaña **Find a direction** (Encontrar una dirección) construye una dirección a partir de dos grupos de frases en
lugar de dos palabras (la diferencia de medias). Escribe una frase por línea en los grupos A y B (o elige un ejemplo:
positivo / negativo, pasado / presente, pregunta / afirmación, inglés / francés) y pulsa **▶ Encontrar la
dirección**. Cada frase pasa una vez; en cada frontera de bloque se toma su fila del flujo residual (su último token o
el promedio de sus tokens), y la dirección es media(A) − media(B).

- **Cuánto separa los grupos cada frontera**: la puntuación de separación (distancia entre las proyecciones medias de
  los grupos ÷ su dispersión, como la d de Cohen) y la precisión con frases apartadas (cada frase se aparta por turno
  y se juzga con la dirección de las demás). ★ marca la mejor frontera que puede usar la pestaña Steering.
- Una franja 2D y una vista 3D muestran las frases a lo largo de la dirección (de izquierda a derecha; los otros dos
  ejes son las direcciones principales del resto), con una flecha del centro de B al de A. ◀ ▶ recorre las fronteras.
- **Probar una frase nueva** muestra de qué lado cae una frase que no está en ningún grupo: la dirección funciona como
  un clasificador sencillo.
- **Hacer steering con esta dirección →** abre la pestaña Steering con ella (en su bloque) en lugar de A − B;
  **Dibujarla sobre la trayectoria →** la dibuja como flecha en la pestaña Trayectoria residual y colorea los puntos
  según su lado.

### Estudios con vista 3D

Otras seis pestañas ejecutan estudios de interpretabilidad muy conocidos con el modelo cargado. Cada una muestra los números exactos (mapas de calor, tablas) y una vista 3D de esos mismos números; lo que se elige en una se elige también en la otra.

- **Atribución de logits** (direct logit attribution, Elhage et al., 2021): una ejecución del prompt; el logit de la respuesta (o respuesta − otra respuesta) se reparte en la parte que cada cabeza y cada MLP escribió directamente. La vista 3D levanta una barra por cabeza sobre un suelo de bloques × cabezas, con el total acumulado como una línea. **Desactivar esta cabeza y comparar →** abre la primera pestaña con esa cabeza desactivada.
- **Cabezas de inducción** (Olsson et al., 2022): una secuencia aleatoria de tokens se pasa dos veces. Las cabezas que, desde cada token de la segunda copia, miran al token que siguió a su primera aparición tienen una puntuación de inducción alta, y la pérdida baja en la segunda copia. La vista 3D dibuja la atención más fuerte como arcos sobre las dos copias. **Ejecutar de nuevo con esta cabeza desactivada** muestra cuánto sube la pérdida.
- **Importancia de la entrada** (oclusión): cada token del prompt se sustituye por un espacio o se quita, uno a uno, y se mide cuánto cambia la probabilidad de la respuesta, además de cuánto cambia el flujo residual en cada bloque (una superficie 3D).
- **Trayectoria residual**: el flujo residual del último token (o de todos) se proyecta sobre sus tres direcciones principales (PCA) y se dibuja como un camino a través de los bloques; la lente de logits (nostalgebraist, 2020) muestra el token principal en cada bloque. Un segundo prompt B dibuja un segundo camino para comparar.
- **Memoria de hechos** (rastreo causal, Meng et al., 2022): el ruido en el sujeto de un hecho ("Bill Gates was the founder of" → " Microsoft") hace que el modelo lo olvide; luego se devuelve un lugar cada vez desde la ejecución limpia (la salida de un bloque, su MLP o su atención, en un token). Un mapa tokens × bloques y un terreno 3D muestran dónde vuelve la respuesta.
- **Posición**: la misma palabra en varias posiciones (cómo cambia su vector de bloque en bloque), las mismas palabras en dos órdenes ("Mary gave John a book" / "John gave Mary a book") y, en 3D, cómo guarda el modelo las posiciones: los embeddings de posición aprendidos de GPT-2 forman una hélice; SmolLM2 gira pares de dimensiones según la posición (RoPE).
- **Tokenización**: varias formas de escribir lo mismo (2 + 3 = / 2+3= / two plus three is, un espacio al final,
  mayúsculas, otros idiomas), una por línea: sus tokens, los siguientes tokens más probables y la probabilidad de una
  respuesta, con una vista de caracteres / bytes UTF-8 / tokens. También se puede pasar un texto cortado de forma
  inusual (un token por carácter o por byte, o en las marcas |) para ver si el modelo sigue prediciendo lo mismo.
- **Muestreo**: el mismo prompt generado muchas veces (una semilla por ejecución) con hasta tres ajustes de muestreo:
  cuántas veces sale cada primer token frente a su probabilidad, los textos distintos y distinct-2, un deslizador de
  temperatura y un árbol 3D de dónde se separan las ejecuciones.
- **Destilación** (destilación de conocimiento, nivel 1): el modelo cargado es el maestro, leído una vez en un prompt;
  sus K siguientes tokens más probables son los candidatos. El alumno A solo aprende el n.º 1 del maestro y el alumno B
  toda su distribución dentro de los candidatos (temperatura de destilación T, distinta de la de generación). Actualízalos
  1, 10 o 100 veces o en automático y mira las barras y las curvas de KL: A está más cerca al principio y luego lo apuesta
  todo a un token, mientras que B conserva las demás opciones. Después añade
  al texto la primera palabra de A o una sorteada con las probabilidades de B y sigue, palabra a palabra, hasta terminar la
  frase. Los alumnos copian una entrada cada vez, no otras frases.

Nada en estas pestañas cambia el modelo; los resultados se conservan mientras el modelo siga cargado.

### Apagar cada cabeza y el sumidero de atención

- **Apagar cada cabeza**: en lugar de elegir partes a mano, se apaga por turnos cada cabeza, la atención completa de
  cada bloque y cada MLP (GPT-2 small: 144 + 24 = 168 ejecuciones del prompt; SmolLM2: 270 + 60 = 330), y el cambio
  de la probabilidad de la respuesta (o de la diferencia de logits con una segunda respuesta) se dibuja como un mapa
  bloques × cabezas, una lista ordenada y una torre de cabezas en 3D. **Poner a 0** quita la parte; **Poner su media**
  la sustituye por su media sobre el prompt, lo que estropea menos el modelo. **Comparar con la atribución de logits**
  pone la parte directa de cada pieza junto a su efecto total: una gran diferencia significa que actúa a través de
  bloques posteriores. Elige una parte y pulsa **Apagar esta parte y comparar textos →** para ver el texto sin ella.
- **Sumidero de atención** (attention sink, Xiao et al., 2023): muchas cabezas dejan su atención en el primer token
  cuando no tienen nada que mirar. Un mapa bloques × cabezas muestra la atención media de cada cabeza al primer token
  (haz clic en una cabeza para ver su atención); después el prompt se ejecuta con `<|endoftext|>` delante y con el
  primer token oculto para todas las cabezas, y se compara la probabilidad de la respuesta. Una tabla muestra cuánto
  más largo es el vector del primer token en cada bloque que el de los demás. Solo 2D.

### Seguir un token y guardar un resultado para comparar

- **Seguir un token**: en las comparaciones de «Desactivar o escalar partes» y de «Steering», pulsa ⌖ junto a un token
  de la tabla del top 5, o escribe uno (`␣Tokyo` con su espacio inicial, o `#11790` por id). Una tabla muestra en cada
  posición su probabilidad y su puesto en todo el vocabulario en las dos ejecuciones, aunque esté muy por debajo del
  top 5 («<0.01%» no es cero; el puesto dice cuánto ha bajado). **Análisis → Logit lens** tiene la misma casilla:
  muestra la probabilidad y el puesto del token en cada profundidad para la columna elegida, y su puesto en cada celda.
- **Guardar este resultado** conserva una comparación en memoria (no se graba). El siguiente resultado muestra, para la
  posición elegida, la probabilidad del mismo token en el resultado guardado y ahora, y el cambio en puntos; una marca
  amarilla en las barras indica el valor guardado. Avisa si el texto de entrada es distinto y se suelta al cargar otro
  modelo.

### Guardar resultados para Excel (CSV)

En el extremo derecho de la fila de pestañas, **Guardar CSV** guarda el último resultado de la pestaña visible, y
**Copiar tabla** lo copia como tabla para pegarlo en Excel o Google Sheets. El archivo tiene cuatro bloques:
**[1] Entrada** (prompt, tokens, ajustes), **[2] Lo que se cambió** (partes y factores, la dirección de steering, el
sentido del patching, …), **[3] Salida** (las salidas sin cambios y con cambio, o los siguientes tokens más probables)
y **[4] Dentro del modelo** (tablas largas, un valor por fila: por token, por cabeza, por bloque × posición, …), listas
para filtros y tablas dinámicas. **Guardar registro** guarda el registro de experimentos: una fila por ejecución
terminada (fecha, modelo, experimento, prompt, cambio, ambas salidas, resultado principal), para comparar muchas
ejecuciones en una sola hoja. Los archivos son UTF-8 con marca de orden de bytes, así que Excel abre bien los acentos;
las probabilidades se escriben de 0 a 1, y el botón junto a **Copiar tabla**,
**Copiar condiciones**, copia como texto las condiciones del resultado mostrado (una línea `key: value` por dato,
claves en inglés: versión y commit, modelo, formato de entrada, dispositivo de cálculo, experimento, ajustes y lo que
se cambió; desmarca **con el texto de entrada** para omitir el prompt). En la pestaña de steering la fila muestra
también cuánto del resultado contiene el CSV (**Generados 5/5 · detallados 2/4**) con **Calcular el resto**.

## Definiciones junto a los valores y modo grabación

Un pequeño **ⓘ** junto a varios valores (respuesta recuperada, KL, logits, coseno, longitud del vector, peso de
atención, aporte del valor, temperatura) muestra una definición de una línea; al hacer clic se abre la definición
completa en la ayuda (especificación de pantallas 0-6). **Grabación** en la barra superior (o **Alt+R**) oculta los
medidores de la máquina, la línea de versión y los textos grises de ayuda para clases y grabaciones; su menú ▾ también
puede quitar los tooltips y mostrar más grandes los números principales. Los resultados y ajustes no cambian.

## Condiciones de ejecución: qué difiere de los valores por defecto

La barra superior siempre indica **Por defecto** o **Con cambios (N)** para el modelo cargado. Un clic muestra cada
condición distinta (valor por defecto, valor actual y si afecta a todas las ejecuciones o solo a la página Experimento),
y un botón las restablece todas. Si la aplicación arranca con ajustes restaurados de la última visita, un aviso breve lo
dice. El prompt, el registro de experimentos, los otros modelos, los ajustes de pantalla y la elección de CPU / GPU no
se cuentan ni se restablecen.

## Indicador de la ventana de contexto

En todas las páginas, justo debajo de la barra superior, una barra muestra cuánto está ocupada la ventana de contexto del modelo (GPT-2 lee como máximo 1.024 tokens, SmolLM2 8.192): el mensaje de sistema en morado, el prompt en azul, los tokens generados en verde y una parte rayada para los tokens que la ejecución aún puede escribir (hasta Max output tokens). Se vuelve ámbar al 80 % y roja al 95 %. En Home muestra una vista previa de la próxima ejecución y avisa si el prompt solo ya no cabe. **Reset** (Vaciar) vacía el contexto: descarta la ejecución actual (texto, caché KV y pasos) y conserva el prompt de Home.

## Barra de estado de depuración

Todas las páginas muestran, bajo el menú, una barra con el texto hasta ahora (una ficha por token, con el token que se está calculando recuadrado; el mensaje de sistema del modelo de chat se pliega en una sola ficha) y los botones de paso. Dónde está detenido el depurador (`Token #3/20 · Block 5 · Softmax · op 53/149`) aparece en una barra de estado abajo a la derecha de la ventana, y la versión en ejecución (`v1.0.0 · rama · @ commit · fecha`) abajo a la izquierda. Junto a la versión se muestran las tres últimas acciones, de la más reciente a la más antigua, con la hora y la página (`🖱 15:42:07 Experimento › «▶ Comparar» ← 15:41:55 Experimento › Máx. de tokens de salida → 12 ← …`), así que una captura también indica qué se acaba de hacer. Pasa el ratón para ver las 10 últimas; cada acción también se escribe en el registro. Si hay una ejecución, una segunda línea muestra los ajustes con los que se inició (`⚙ Máx. tokens de salida 40 · Temperatura 0 · Top-k 40 · Top-p 0.95 · Semilla 42`). Haz clic en un token o en la posición para abrir el Depurador.

## Paso automático

**⟳ Auto** (barra superior), **⟳ Auto step (1s)** (barra de herramientas del Depurador) o la tecla **A** pulsan Entrar (Step into) una vez por segundo, así
puedes ver trabajar al modelo sin mantener una tecla pulsada. Mientras está activo, la ventana tiene un marco naranja y la barra superior muestra una insignia
**AUTO** con una barra de ritmo y **■ Stop** (Detener). Se detiene en un punto de interrupción, al final de la ejecución o cuando pulsas cualquier
otro comando de paso, Esc o A.

## Editar una fórmula

![Editar una fórmula: GPT-2 en Block 5 › activación GELU, con ✎ Editar fórmula abierto y `max(u, 0)` escrito en lugar de `gelu(u)` para todos los bloques](docs/images/17-debugger-formula-edit.png)

En el Depurador, **✎ Editar fórmula** (a la derecha de la fórmula) permite reescribir una operación y ver cómo cambia el modelo: elige una variante (GELU → ReLU, sin residual, temperatura 2 en softmax, sin ÷√d, sin embedding de posición, etc.) o escribe tú el lado derecho, como `max(u, 0)` o `x + 0.5*m`. Las fórmulas se calculan valor a valor, así que la forma nunca cambia; solo pueden usar los nombres de las entradas de la operación, números, `+ - * / ^`, paréntesis y una lista fija de funciones. Otros caracteres no se pueden escribir y los errores se muestran con su posición antes de ejecutar nada (la app lee la fórmula por sí misma, no se ejecuta JavaScript). **Aplicar** vuelve a ejecutar el mismo prompt desde el primer token con la edición, en un bloque o en todos. El modelo sin editar se ejecuta al lado con los mismos tokens, así que cada operación se puede ver como Editado, Original o su Diferencia, la pila de llamadas marca hasta dónde llega el cambio y una banda muestra los dos textos generados. **↺ Volver a la fórmula original** lo deshace. Algunas variantes tienen deslizadores (posición × α, ÷ c en vez de ÷√d, α·x + β·F en las sumas residuales). Solo cambia el cálculo de esta ejecución, no los pesos: no es un modelo reentrenado con la nueva fórmula. Una ejecución editada muestra **✎ Fórmula editada** en la barra de estado inferior, siempre se calcula en la CPU (también con la GPU elegida) y la página Experimento mantiene las fórmulas originales. Hasta seis ediciones pueden estar activas a la vez (una edición de todos los bloques cuenta como una): la lista **Fórmulas modificadas** sobre el Depurador muestra cada una (operación, dónde, fórmula original → editada) con SÍ/NO, ✎ (cambiar la fórmula) y ✕ (quitarla). Una edición desactivada conserva su fórmula, así que vuelve sin escribirla de nuevo; los cambios se marcan *sin aplicar* hasta **▶ Aplicar y ejecutar desde el inicio**, y **↺ Desactivar todas y ejecutar** vuelve a las fórmulas originales. Una séptima edición, o una segunda edición de la misma operación en un lugar que se solapa (por ejemplo todos los bloques y el bloque 5), se rechaza con el motivo.

**Dos formas de aplicar:** **▶ Aplicar y ejecutar desde el inicio** vuelve a ejecutar el mismo prompt desde el primer token con las ediciones. **▶ Aplicar desde aquí** sigue con la ejecución que estás recorriendo: cada operación que se calcule desde entonces usa las fórmulas nuevas (una operación ya pasada en este token las usa desde el siguiente token). Los pasos ya calculados, y las claves y valores guardados de los tokens anteriores, conservan las fórmulas con que se calcularon, así que el resultado puede diferir de una ejecución desde el inicio; la lista indica desde qué token y operación se aplica cada cambio. En la GPU, el token que se está calculando conserva los resultados de la GPU y el cambio empieza en el siguiente token, en la CPU.

![Seis cambios activos a la vez: la lista de fórmulas modificadas muestra 6 / 6 ON en dos columnas, con los dos textos generados (modificado y original) debajo de ella](docs/images/18-debugger-formula-six.png)

## Puntos de interrupción

![GPT-2 detenido en un punto de interrupción: el punto rojo en Block 9 › Softmax, la etiqueta BP 1 en el bloque 9, ▶ en la operación, y su mapa de atención y valores exactos](docs/images/16-debugger-breakpoint.png)

<sub>GPT-2 detenido en un punto de interrupción: el punto rojo en Block 9 › Softmax, la etiqueta BP 1 en el bloque 9, ▶ en la operación, y su mapa de atención y valores exactos</sub>

Los puntos de interrupción funcionan como en un depurador de programas. Primero inicia una ejecución (por ejemplo **Step from the start** en Home) y luego:

1. **Pon un punto de interrupción** en el árbol de la izquierda del Depurador: haz clic en el punto (●) a la izquierda de una operación. Un punto rojo es un punto de interrupción; haz clic otra vez para quitarlo. El punto de la fila de un bloque se detiene en la primera operación de ese bloque. Debajo del árbol, **Break on op in every block** (Detener en la operación en todos los bloques) pone un punto de interrupción en una operación (por ejemplo Softmax) en todos los bloques a la vez. Un bloque con puntos de interrupción muestra una etiqueta **BP N** (N = cuántos), para encontrarlo aunque esté plegado.
2. **Ejecuta hasta él**: pulsa **▶ Continue** o **F8** (o, para una ejecución nueva, **Run to breakpoint** en Home). El modelo calcula una operación tras otra sin detenerse hasta llegar a un punto de interrupción.
3. **Se detiene allí**: el árbol marca la operación con ▶; el panel central muestra el tensor de esa operación (mapas de atención en las operaciones de atención), el panel de inspección sus valores exactos y la barra de estado la posición, por ejemplo `Token #3/20 · Block 5 · Softmax · op 53/149`. Las demás páginas (Network, 2D, 3D, Weights, Analysis) muestran el mismo momento. Desde ahí, avanza con → ↓ ↑, o pulsa **F8** otra vez para ir al siguiente punto de interrupción (la misma operación se alcanza de nuevo en el siguiente token). El paso automático también se detiene en los puntos de interrupción.

Los puntos de interrupción se mantienen al iniciar una ejecución nueva desde Home.

## Teclas del depurador

| Tecla | Acción |
| --- | --- |
| → o F11 | Entrar (una operación) |
| ↓ o F10 | Pasar por encima (terminar el bloque actual) |
| ↑ o Mayús+F11 | Salir (ejecutar hasta que se elige el token) |
| ← | Atrás una operación (dentro del token actual) |
| N | Siguiente token |
| F8 | Continuar hasta el siguiente punto de interrupción |
| Esc | Pausa |
| A | Activar / desactivar el paso automático (Entrar cada segundo) |

Las teclas funcionan en las páginas Debugger, Network, 2D, 3D, Weights y Analysis, así que esas vistas se actualizan al avanzar.
En la página Weights, **Follow debugger** (Seguir al depurador, activado por defecto) muestra la matriz de pesos que usa la operación actual; solo cambia cuando el avance se detiene 0,2 s, así que mantener una tecla pulsada no redibuja matrices grandes.

## Registros

- En la aplicación: página **Logs** (filtrar, copiar, descargar). Nivel de registro `info` por defecto; `debug` añade cada operación y cada comando.
- En disco mientras se ejecuta `npm start`: `logs/app-YYYY-MM-DD.log` (las líneas de registro del navegador se envían al servidor local de la app).
- Descarga del modelo: `logs/download-model.log`.

## Cómo funciona

- `src/engine/models.ts` enumera los modelos; `src/engine/weights.ts` lee sus archivos (archivo local → caché del navegador → Hugging Face). `src/engine/integrity.ts` los comprueba con `src/engine/modelManifest.json`.
- `src/engine/tokenizer.ts` cambia el tokenizador con el modelo: el BPE a nivel de bytes de GPT-2 (con `js-tiktoken`), o
  `src/engine/bpe.ts`, que lee el `tokenizer.json` de SmolLM2 (los dígitos se separan uno a uno y luego BPE a nivel de bytes).
- `src/engine/model.ts` tiene las matemáticas comunes y el paso hacia delante de GPT-2; `src/engine/llama.ts`, el de SmolLM2. Los dos son generadores que se detienen después de cada operación.
  Las filas de los tokens anteriores se conservan, así que cada token nuevo calcula solo su propia fila, mientras que cada paso sigue
  mostrando el tensor completo `[tokens, dimensiones]`.
  La interfaz muestra esta caché: en el Depurador, las filas reutilizadas de tokens anteriores son grises y una línea verde marca
  las filas calculadas en esta pasada; el logit lens de Analysis marca las columnas como NEW o CACHED y solo calcula las nuevas.
- `src/engine/session.ts` es el depurador: historial para retroceder, puntos de interrupción, pasar por encima / salir.
- `src/engine/attn2d.ts`, `kv3d.ts` y `filter3d.ts` preparan los datos de las vistas 2D, 3D y Filter; las escenas 3D están en `src/ui/three/` (three.js).
- `src/ui/i18n/` contiene el texto de las pantallas: un diccionario por idioma (`en.tsx`, `es.tsx`, `zh.tsx`, `ja.tsx`). Los demás
  idiomas tienen el mismo tipo que el inglés, así que una clave que falte o sobre hace fallar la comprobación de tipos, y `tests/i18n.ts` también los revisa.
- `src/engine/ablation.ts` guarda las partes desactivadas de una ejecución; los pasos hacia delante las leen. `src/engine/compare.ts` ejecuta
  la comparación de la página Experiment (las dos generaciones y luego la lectura del texto en una pasada) por partes, para que la página siga respondiendo.
- `src/engine/direction.ts` construye una dirección a partir de dos grupos de frases (diferencia de medias) en cada frontera de bloque, con sus puntuaciones de separación y la prueba de una frase nueva.
- `src/engine/steering.ts` construye el vector de steering, genera con cada intensidad y compara cada posición con la intensidad 0.
- `src/engine/gpu/` ejecuta la pasada hacia delante de los dos modelos en la GPU (WebGPU): shaders WGSL para cada operación (`kernels.ts`), una pasada que calcula todo un token y copia de vuelta todos los resultados intermedios (`run.ts`, con las pasadas de GPT-2 y Llama en `gpt2.ts` y `llama.ts`), de los que los generadores de arriba devuelven las mismas operaciones, y la comparación CPU/GPU de la página Settings (`check.ts`).

## Comprobar los números con PyTorch

```bash
pip install torch transformers safetensors tokenizers
python scripts/reference.py                    # GPT-2 real (necesita public/models/gpt2/model.safetensors)
python scripts/reference.py --model smollm2    # SmolLM2-135M-Instruct real, su tokenizador y su plantilla de chat (necesita public/models/smollm2-135m-instruct/)
npm test
```

Añade `--random` a cualquiera de los dos comandos para usar pesos aleatorios con la misma arquitectura (no hace falta descargar nada).
`npm test` también compara el lector de tokenizer.json con la biblioteca `tokenizers` de Hugging Face usando un tokenizador pequeño
con los ajustes de SmolLM2 (`tests/data/tiny-tokenizer.json`, creado con `scripts/tokenizer_fixture.py`).
La CI lo ejecuta todo con los pesos reales de los dos modelos.
Los logits con partes desactivadas (algunas cabezas, la salida completa de una atención y un MLP) se comparan con
hooks de PyTorch que hacen lo mismo; con el GPT-2 real, también la probabilidad de ` Mary` en el ejemplo de la página Experiment.
La salida de cada bloque, las probabilidades de atención y los logits deben coincidir con `transformers` de Hugging Face
con un margen de 1e-4 del valor más grande (normalmente coinciden hasta 1e-6 aproximadamente).
GitHub Actions ejecuta esta comprobación con los pesos reales de GPT-2 en cada push que cambia el código (`.github/workflows/ci.yml`; los cambios que solo tocan la documentación se la saltan).

## Sobre este proyecto

Es un proyecto personal, hecho para entender lo básico de cómo funciona un LLM por dentro.
Como es un proyecto personal, no acepto pull requests. Las preguntas, las ideas y las experiencias de uso son bienvenidas en [Discussions](https://github.com/Daisuke-US/llm-visual-step-debugger/discussions). Para avisar de errores o pedir funciones, abre un issue. Las respuestas pueden tardar. Si quieres modificarla, puedes hacer un fork según la [PolyForm Noncommercial License 1.0.0](LICENSE) (solo para fines no comerciales).

Es un proyecto completamente personal. No está afiliado a ninguna empresa ni organización, incluida la empresa donde trabaja el autor, ni cuenta con su aval, ni se hace por encargo de ellas.

### ¿La usas en un centro educativo o un laboratorio?

Si usas esta herramienta en una clase, un curso, un colegio, una universidad o un laboratorio de investigación, me alegraría mucho saber el nombre de la institución (y el país). Cuéntamelo en un issue. Basta con el nombre y el país. Solo con tu permiso, podría mencionarlo de forma general, por ejemplo: "se usa en universidades de EE. UU., Europa y Australia".

## Cómo citar

Si usas esta herramienta en docencia o investigación, o escribes sobre cómo se construyó, cita el artículo
[Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents](paper/building-an-llm-visual-step-debugger-with-claude-and-codex.md) (en inglés, Version 1.0, 2026-12-23, [PDF](paper/building-an-llm-visual-step-debugger-with-claude-and-codex.pdf), DOI [10.5281/zenodo.25491369](https://doi.org/10.5281/zenodo.25491369)).
El botón **Cite this repository**, a la derecha de la página del repositorio, da la misma referencia en APA y BibTeX.
Si también quieres citar el propio software, usa su DOI [10.5281/zenodo.25567082](https://doi.org/10.5281/zenodo.25567082) (todas las versiones; Zenodo asigna además un DOI a cada versión).

```bibtex
@techreport{daisuke2026stepdebugger,
  author      = {Daisuke U.},
  title       = {{Building an LLM Visual Step Debugger without ML Expertise: A Case Report on Organizing and Running a Multi-Vendor Team of AI Agents}},
  institution = {Zenodo},
  type        = {Case report},
  number      = {Version 1.0},
  year        = {2026},
  month       = dec,
  doi         = {10.5281/zenodo.25491369},
  url         = {https://doi.org/10.5281/zenodo.25491369}
}
```

## Licencia y créditos

El código de este repositorio se publica con la [PolyForm Noncommercial License 1.0.0](LICENSE). En resumen: puedes usarlo, estudiarlo, modificarlo y compartirlo con fines no comerciales (uso personal, aprendizaje, enseñanza, investigación, proyectos de afición, organizaciones sin ánimo de lucro e instituciones educativas), pero no puedes venderlo ni usarlo con fines comerciales. Quien lo redistribuya debe incluir el texto de la licencia (o su URL) y la línea `Required Notice:` del archivo LICENSE. Es una licencia de código disponible (source-available), no una licencia de código abierto aprobada por la OSI.

El artículo de [paper/](paper/) (texto y figuras) se publica con [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es); las fotografías acreditadas en su apéndice C conservan sus propias condiciones.

**Creadores de contenido, bienvenidos (permiso adicional)**: puedes usar esta herramienta para hacer vídeos, cursos, artículos y charlas, incluidos los monetizados (YouTube, Udemy, etc.), siempre que menciones el proyecto y enlaces a este repositorio. Este permiso no incluye vender, redistribuir ni alojar el propio software. El texto oficial es el siguiente, en inglés.

> **Content creators welcome.** You may use this tool to make videos, courses, articles and talks, including monetized ones (YouTube, Udemy, etc.), as long as you credit the project and link to this repository. This does not permit selling, redistributing or hosting the software itself.

**Investigación en empresas (permiso adicional)**: puedes usar y modificar esta herramienta para investigar dentro de una empresa u otra organización con ánimo de lucro, y puedes publicar y presentar esa investigación (artículos, ponencias en congresos, pósteres, informes técnicos y similares), incluso describiendo la herramienta y mostrando capturas y figuras hechas con ella, siempre que menciones el proyecto y enlaces a este repositorio (o cites el artículo). Este permiso no incluye vender, redistribuir ni alojar el software, integrarlo en un producto o servicio, ni usarlo para dar servicio a clientes. El texto oficial es el siguiente, en inglés, y también está al principio del archivo [LICENSE](LICENSE).

> **Research at companies (additional permission).** You may use this tool, and change it, for research inside a company or other for-profit organization, and you may publish and present that research (papers, conference talks, posters, technical reports and similar), including describing the tool and showing screenshots and figures made with it, as long as you credit the project and link to this repository (or cite the paper). This does not permit selling, redistributing or hosting the software, building it into a product or service, or using it to serve customers.

Las bibliotecas de terceros (React, three.js, js-tiktoken y otras, todas MIT) conservan sus propias licencias. La lista completa de bibliotecas, modelos y fuentes con sus licencias está en [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (solo en inglés).

Los pesos de los modelos no forman parte de este repositorio ni de la versión en línea. El navegador los descarga de Hugging Face,
y mantienen sus propias licencias:

| Modelo | Origen | Licencia |
| --- | --- | --- |
| GPT-2 small (OpenAI, 2019) | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | [MIT](https://github.com/openai/gpt-2/blob/master/LICENSE) |
| SmolLM2-135M-Instruct (Hugging Face, 2024) | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | [Apache 2.0](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |

Esta es una herramienta de aprendizaje independiente. No está afiliada a OpenAI ni a Hugging Face, ni cuenta con su respaldo.
Los modelos son pequeños y pueden producir texto erróneo, extraño u ofensivo; la salida no refleja las opiniones del autor.
