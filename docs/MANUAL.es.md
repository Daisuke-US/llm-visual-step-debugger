# Manual de uso de LLM Visual Step Debugger (Windows 11)

[English](MANUAL.md) · **Español** · [简体中文](MANUAL.zh-CN.md) · [日本語](MANUAL.ja.md)

Esta aplicación muestra cómo GPT-2 small o SmolLM2-135M-Instruct escriben texto token a token, y te deja detener el navegador en cada operación. Los dos modelos se cambian en la página Home (Inicio).
Este manual explica cómo poner en marcha la aplicación en un PC con Windows 11 que todavía no tiene nada instalado.

- Tiempo necesario: unos 30 minutos (depende de la velocidad de descarga)
- Espacio libre en disco: unos 2 GB (GPT-2 548 MB + SmolLM2 269 MB + bibliotecas unos 300 MB + margen); se recomiendan 5 GB o más
- Memoria (RAM): funciona con 8 GB si cierras las demás aplicaciones; con 16 GB o más hay holgura (más abajo)
- Idioma de la pantalla: inglés por defecto; en la aplicación se puede elegir español, chino simplificado o japonés (apartado 6-4). Este manual da los nombres de botones y páginas tal como aparecen en inglés, con el texto en español entre paréntesis cuando ayuda.

---

## Dos formas de usarla

| | **En tu propio PC** (recomendado) | **En línea**: solo abrir el enlace (no recomendado) |
| --- | --- | --- |
| Cómo | Obtén el código de GitHub y luego `npm install`, `npm run download-model -- all`, `npm start` | Abre https://daisuke-us.github.io/llm-visual-step-debugger/ en Chrome o Edge |
| Qué necesitas | Git, Node.js 20 o posterior, unos 2 GB libres en disco (se recomiendan 5 GB o más) y 8 GB de RAM o más (se recomiendan 16 GB o más) | Solo Chrome o Edge en un PC (de sobremesa o portátil) con 8 GB de RAM o más (se recomiendan 16 GB o más) y aproximadamente 1 GB libre en disco para el almacenamiento del navegador (se recomiendan 3 GB o más) |
| Pesos del modelo | Se descargan una vez con `npm run download-model` y se guardan como archivos normales | Se descargan de Hugging Face la primera vez que se usa cada modelo (GPT-2 unos 548 MB, SmolLM2 unos 269 MB) |
| Dónde se guardan | En `public\models\` dentro de la carpeta del proyecto; la página Settings muestra la ruta completa | En el almacenamiento propio del navegador (Cache Storage). No es un archivo que puedas ver en el Explorador; la página Settings muestra la URL de Hugging Face de la que vinieron |
| Cuánto duran | Hasta que borres los archivos | Se mantienen de un día para otro, pero se pierden si borras los datos del sitio, si el navegador libera espacio porque el disco está casi lleno o si abres la aplicación en otro navegador. Entonces se descargan de nuevo |
| Archivos de registro en disco | Sí, en `logs\` | No (solo la página Logs) |
| Móviles y tabletas | No compatible | **No la abras nunca en un móvil ni en una tableta** |

> [!WARNING]
> **La versión en línea descarga unos 817 MB en total** (GPT-2 unos 548 MB + SmolLM2 unos 269 MB) en el almacenamiento del navegador, en tu disco.
> Si al disco le queda poco espacio libre, puede llenarse. Comprueba primero el espacio libre. No recomendamos usar la aplicación en línea.
>
> **No la abras nunca en un móvil ni en una tableta.** Descargaría unos 817 MB, con un gran consumo de datos móviles y de almacenamiento, y los móviles y tabletas no son compatibles.

**Recomendamos obtener el código de GitHub y ejecutarla en tu propio PC**: los archivos grandes se descargan una sola vez, puedes ver dónde están y los problemas quedan en archivos de registro. No recomendamos la versión en línea.

Las dos formas necesitan Chrome o Edge en un ordenador de sobremesa o portátil: la pestaña usa entre 1 y 3 GB de memoria. No funciona en móviles ni tabletas.

**Memoria (RAM) y velocidad**: funciona con 8 GB de RAM, pero cierra antes las demás aplicaciones. En un portátil con 8 GB (Intel Celeron N5100, Windows 11), el uso de memoria de todo el PC llegó a unos 7,7 GB. Con 16 GB o más se trabaja con holgura. Con una CPU de gama baja, una generación puede tardar desde decenas de segundos hasta unos 2 minutos (en ese portátil, GPT-2 con 20 tokens: 129 s en la CPU y 31 s en la GPU). Activar la GPU (**Settings → Dispositivo de cálculo → GPU (WebGPU)**) lo hace unas 4 veces más rápido.

El resto de este manual explica cómo ejecutar la aplicación en tu propio PC.

---

## 1. Resumen

| Paso | Qué haces | Una vez / cada vez |
| --- | --- | --- |
| 2 | Instalar el software necesario (Git, Node.js) | Una vez |
| 3 | Obtener el código de GitHub | Una vez |
| 4 | Instalar las bibliotecas | Una vez (y después de actualizar) |
| 5 | Descargar los modelos (GPT-2, SmolLM2) | Una vez |
| 6 | Iniciar la aplicación | Cada vez |

Escribe los comandos en **PowerShell**. Busca "PowerShell" en el menú Inicio y ábrelo.
Pega los comandos línea a línea y pulsa Intro.

---

## 2. Instalar el software necesario

### 2-1. Git (la herramienta que obtiene el código de GitHub)

Ejecuta esto en PowerShell:

```powershell
winget install --id Git.Git -e
```

### 2-2. Node.js y npm (las herramientas que ejecutan la aplicación)

**npm viene con Node.js.** Al instalar Node.js también se instala npm, así que no hace falta instalarlo por separado.
npm es el comando que descarga las bibliotecas que necesita la aplicación y la inicia.

```powershell
winget install --id OpenJS.NodeJS.LTS -e
```

### 2-3. Comprobar

**Cierra PowerShell y vuelve a abrirlo**, y ejecuta:

```powershell
git --version
node --version
npm --version
```

Si los tres muestran un número de versión (por ejemplo `git version 2.x.x`, `v22.x.x`, `10.x.x`), ya está. Node.js debe ser la versión 20 o posterior.

#### Un error frecuente en Windows 11: "la ejecución de scripts está deshabilitada"

Muchas personas que instalan Node.js por primera vez en Windows 11 ven un error en rojo como el de abajo al ejecutar `npm --version`. **No hay nada roto y npm está bien instalado.**

![Al ejecutar npm --version aparece en rojo que no se puede cargar npm.ps1 porque la ejecución de scripts está deshabilitada en este sistema](images/install-npm-scripts-disabled.png)

*(La captura es de Windows en japonés. En español la primera línea dice: `npm : No se puede cargar el archivo C:\Program Files\nodejs\npm.ps1 porque la ejecución de scripts está deshabilitada en este sistema.`)*

Por defecto, Windows PowerShell no ejecuta scripts (archivos `.ps1`). Al escribir `npm` en PowerShell se ejecuta un script llamado `npm.ps1`, así que esta opción lo bloquea.

**Solución (una sola vez)**

1. Ejecuta esto en PowerShell (no hace falta abrirlo como administrador):
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
2. Si pide confirmar el "Cambio de directiva de ejecución", escribe `S` (o `Y`, según el idioma de Windows) y pulsa Enter. Si no pregunta nada, sigue adelante.
3. Cierra PowerShell, vuelve a abrirlo y ejecuta otra vez `npm --version`. Si muestra un número de versión (por ejemplo `10.x.x`), está resuelto.

Es una opción estándar de Windows que solo afecta al usuario con la sesión iniciada. Los scripts creados en tu propio PC se pueden ejecutar, y los descargados de internet solo si su autor los ha firmado. Para deshacerlo, ejecuta `Set-ExecutionPolicy -Scope CurrentUser Undefined`.

> Si prefieres no cambiar la opción, escribe `npm.cmd` en lugar de `npm` (por ejemplo `npm.cmd --version`, `npm.cmd install`, `npm.cmd start`). O abre el "Símbolo del sistema" en lugar de PowerShell y ejecuta allí los mismos comandos.

**Si solo falla `npm --version` (o también `node --version`)**

| Mensaje | Causa y solución |
| --- | --- |
| "El término 'npm' no se reconoce como nombre de un cmdlet…" | PowerShell todavía no ha leído la nueva configuración tras la instalación. **Cierra todas las ventanas de PowerShell y abre una nueva.** Si no basta, **reinicia el PC** |
| Sigue sin reconocerse después de reiniciar | La instalación de Node.js falló a medias. Desinstala Node.js en Configuración → Aplicaciones → Aplicaciones instaladas y repite el paso 2-2 |
| "No se puede cargar el archivo npm.ps1 porque la ejecución de scripts está deshabilitada en este sistema" | npm está instalado, pero una opción de seguridad de Windows lo bloquea. Sigue los pasos de "Un error frecuente en Windows 11" de arriba |

> Para comprobarlo, ejecuta `where.exe npm`. Muestra dónde está npm (normalmente `C:\Program Files\nodejs\npm.cmd`). Si no muestra nada, prueba las filas 1 y 2 de la tabla.

> Si `winget` no está disponible, abre https://git-scm.com y https://nodejs.org en el navegador,
> descarga los instaladores (para Node.js, el marcado como "LTS") y sigue las instrucciones. Todas las opciones por defecto sirven.

---

## 3. Obtener el código de GitHub

Crea una carpeta de trabajo `C:\myprojects` y copia el código en ella (esto se llama "clonar").

```powershell
mkdir C:\myprojects   # si la carpeta ya existe, da un error; continúa sin más
cd C:\myprojects
git clone https://github.com/Daisuke-US/llm-visual-step-debugger.git
cd llm-visual-step-debugger
```

- Al terminar tendrás la carpeta `C:\myprojects\llm-visual-step-debugger`. Todo lo que sigue se hace en esta carpeta.
- Si el repositorio es privado, la primera vez se abre en el navegador una **página de inicio de sesión de GitHub**. Inicia sesión y permite el acceso, y la clonación continúa.

---

## 4. Instalar las bibliotecas

```powershell
cd C:\myprojects\llm-visual-step-debugger
npm install
```

Ha funcionado si aparece una carpeta `node_modules` (tarda unos minutos).

> **Si ves "…la ejecución de scripts está deshabilitada en este sistema"**
> Ejecuta esto una vez y vuelve a ejecutar `npm install`.
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

---

## 5. Descargar los modelos

La aplicación puede usar dos modelos reales. Se cambia de uno a otro con las tarjetas de la página Home.

| Modelo | Tamaño | Archivos | Notas |
| --- | --- | --- | --- |
| GPT-2 small (OpenAI, 2019) | 124M parámetros | `model.safetensors` (unos 548 MB) | Diseño clásico, 12 bloques |
| SmolLM2-135M-Instruct (Hugging Face, 2024) | 135M parámetros | `model.safetensors` (unos 269 MB), `config.json`, `tokenizer.json` | Diseño moderno tipo Llama (RoPE, RMSNorm, SwiGLU, GQA), 30 bloques. Ajustado para chat, así que responde preguntas |

### Opción A: descargar con un comando (recomendada)

```powershell
npm run download-model                # GPT-2
npm run download-model -- smollm2     # SmolLM2-135M-Instruct
npm run download-model -- all         # los dos
```

Los archivos se guardan aquí:

```
C:\myprojects\llm-visual-step-debugger\public\models\gpt2\model.safetensors
C:\myprojects\llm-visual-step-debugger\public\models\smollm2-135m-instruct\ (model.safetensors, config.json, tokenizer.json)
```

La opción A comprueba el SHA-256 de todos los archivos, también de los que ya están. Si un archivo no es el publicado, se detiene y lo deja como está; añade `--replace` para descargarlo de nuevo (por ejemplo, `npm run download-model -- gpt2 --replace`). La aplicación hace la misma comprobación al cargar un modelo.

### Opción B: descargar a mano con el navegador

Si la opción A no funciona, abre esta URL en el navegador, guarda el archivo y colócalo en el mismo sitio que arriba
(la carpeta `public\models\gpt2\`; créala si no existe) con el nombre `model.safetensors`.

```
https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors?download=true
```

Para SmolLM2, coloca estos tres archivos, con los mismos nombres, en `public\models\smollm2-135m-instruct\`:

```
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/model.safetensors?download=true
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json?download=true
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json?download=true
```

### Opción C: no descargar nada

Incluso sin los archivos, la aplicación descarga el modelo de Hugging Face la primera vez que se inicia y lo guarda en el navegador.
Pero si borras los datos del navegador, tendrá que descargarlo otra vez, así que se recomienda la opción A.

### La carpeta después de la descarga

```
C:\myprojects\llm-visual-step-debugger\
├─ public\
│  └─ models\
│     ├─ gpt2\
│     │  └─ model.safetensors   ← GPT-2 (548 MB)
│     └─ smollm2-135m-instruct\
│        ├─ model.safetensors   ← SmolLM2 (269 MB)
│        ├─ config.json
│        └─ tokenizer.json
├─ logs\                         ← registros (se crea sola)
├─ src\                          ← el código de la aplicación
├─ scripts\                      ← scripts de descarga y verificación
├─ docs\                         ← este manual
└─ package.json
```

`public\models` y `logs` nunca se suben a GitHub (contienen archivos grandes y tus propios registros).

---

## 6. Iniciar la aplicación

```powershell
cd C:\myprojects\llm-visual-step-debugger
npm start
```

Primero se compila la aplicación (unos segundos; la ventana muestra `✓ built in …`). Después el navegador (Chrome o Edge) se abre solo en `http://localhost:5173`.
Si no se abre, escribe `http://localhost:5173` en la barra de direcciones.

- El modelo se ha cargado bien si arriba a la derecha aparece `GPT-2 small · 124.4M params · local file (public/models)`.
- Para usar SmolLM2, haz clic en la tarjeta **SmolLM2-135M-Instruct** bajo "Model" (Modelo) en la página Home. El cambio está hecho cuando arriba a la derecha aparece `SmolLM2-135M-Instruct · 134.5M params · …`.
  - Al cambiar se descarta la ejecución en curso (el texto generado hasta ahora y los puntos de interrupción).
  - La aplicación recuerda el modelo elegido y lo vuelve a cargar la próxima vez.
  - El modelo anterior se libera de la memoria (queda en la caché del navegador, así que volver a él es rápido).
  - SmolLM2 tiene 30 bloques, así que cada token necesita 395 operaciones (GPT-2, 149). Avanzar bloque a bloque con `↓` (pasar por encima) lo hace más fácil de seguir.
  - La tabla "GPT-2 vs SmolLM2-Instruct" a la derecha de la página Home resume en qué se diferencian los dos modelos. En el diagrama de bloques de la página Network, las cajas moradas son las partes que GPT-2 no tiene (RMSNorm, RoPE, SwiGLU).
  - SmolLM2-Instruct es un modelo de chat. Escribe una pregunta en inglés en **User** (Usuario), dentro del cuadro Prompt (por ejemplo `What is the capital of France?`).
    - El cuadro está vacío al principio (el texto gris es solo un ejemplo). Los botones de inicio no se pueden pulsar hasta que escribas algo.
    - Lo que escribiste se mantiene al cambiar de modelo.
    - La pregunta se envuelve en una "plantilla de chat" antes de llegar al modelo. En Tokenization preview (Vista previa de la tokenización) se ven los tokens especiales (`<|im_start|>`, `<|im_end|>`) en cajas moradas, y las partes de sistema y de usuario en colores distintos. La leyenda sobre las fichas cuenta los tokens de cada rol y el total de entrada: tu pregunta es solo una pequeña parte de lo que lee el modelo.
    - Haz clic en **System** (Sistema) para ver o cambiar las instrucciones que recibe el modelo antes de tu pregunta (el mensaje de sistema).
    - La generación se detiene sola cuando el modelo termina su respuesta y escribe `<|im_end|>`. El límite (Max output tokens) es 128 por defecto.
    - Cambia a **Raw text (no template)** (Texto sin plantilla) para que simplemente continúe tu texto, como hace GPT-2. Prueba a comparar los dos.
    - Es un modelo pequeño, así que a menudo se equivoca en datos y cuentas.
- **Mantén abierta la ventana de PowerShell donde ejecutaste `npm start`** mientras usas la aplicación (si la cierras, la aplicación se detiene).

### 6-1. Detener la aplicación

Cómo detener la aplicación también aparece en la ventana de PowerShell donde ejecutaste `npm start` (`To stop the app:`).

1. Haz clic en la ventana de PowerShell donde ejecutaste `npm start` para seleccionarla.
2. Pulsa `Ctrl + C`.
3. Si pregunta `¿Desea terminar el trabajo por lotes (S/N)?`, pulsa `S` y luego `Intro`. (Puede que no pregunte.)
4. La aplicación se ha detenido cuando vuelves a ver `PS C:\myprojects\llm-visual-step-debugger>`.

- Cerrar la ventana de PowerShell con la × de arriba a la derecha también la detiene.
- **Cerrar solo la pestaña del navegador no detiene la aplicación** (sigue funcionando en segundo plano).
- **Sobre la memoria**: el modelo y los resultados intermedios se guardan **dentro de la pestaña del navegador** (de unos cientos de MB a cerca de 1 GB; más tokens usan más). La parte de PowerShell (`npm start`) usa poca memoria, y `Ctrl + C` la libera.
  Para liberar toda la memoria, **detén la aplicación con `Ctrl + C` y cierra también su pestaña del navegador**. Al cerrar la pestaña se devuelve la memoria; no hace falta reiniciar el PC.
  (Puedes ver el uso de memoria en las líneas `memory` de la página Logs o en `logs\app-YYYY-MM-DD.log`.)
- Si vuelves a iniciar la aplicación sin haberla detenido, aparece `Port 5173 is in use`. Detén la anterior en su ventana de PowerShell como se explica arriba (ver el apartado 9).

### 6-2. Volver a iniciarla (reiniciar)

Después de detenerla, ejecuta esto en la misma ventana de PowerShell:

```powershell
cd C:\myprojects\llm-visual-step-debugger
npm start
```

Después de actualizar a la última versión (apartado 6-3), o si la aplicación se comporta de forma extraña, detenla e iníciala de nuevo.

### 6-3. Actualizar a la última versión

La aplicación en GitHub recibe de vez en cuando correcciones (también de seguridad en las bibliotecas que usa) y funciones nuevas. La copia de tu PC **no** cambia sola: la versión nueva se trae con `git pull`.
Acostúmbrate a actualizar **antes de cada uso**, y al menos cada vez que se anuncie una versión nueva. Si nada cambió, tarda solo unos segundos.

1. Si la aplicación está en marcha, detenla (6-1).
2. Ejecuta esto en PowerShell:

```powershell
cd C:\myprojects\llm-visual-step-debugger
git pull
npm install
npm start
```

- `git pull` descarga el código más reciente de GitHub y actualiza los archivos de tu carpeta. `Already up to date.` significa que no había nada nuevo.
- `npm install` instala las bibliotecas que necesita la versión nueva. Si nada cambió, termina enseguida, así que puedes ejecutarlo siempre. Si te lo saltas cuando las bibliotecas cambiaron, `npm start` puede fallar con un error como `Cannot find module`.
- `npm start` compila la versión nueva y la inicia (6-2). Si la pestaña de la aplicación seguía abierta, recárgala (`F5`).

**Lo que se conserva:** los modelos de `public\models\`, los registros de `logs\` y los ajustes guardados en el navegador (idioma de la pantalla, modelo elegido). Git no los toca, así que no hace falta volver a descargar los modelos.

#### 6-3-1. Ver qué cambió

- `CHANGELOG.md`, en la carpeta de la aplicación, lista los cambios de cada versión, de la más nueva a la más antigua (en inglés). Las mismas notas están en la [página de Releases](https://github.com/Daisuke-US/llm-visual-step-debugger/releases).
- La versión que usas se muestra en la aplicación: **?** (ayuda) → **Acerca de la app**.

#### 6-3-2. Si `git pull` se detiene con un error

**`Your local changes to the following files would be overwritten by merge`** (o `Please commit your changes or stash them before you merge`)

Un archivo de tu carpeta se cambió en tu PC. Suele ser `package-lock.json`, que `npm install` a veces reescribe, o un archivo que editaste tú. Git se detiene para que no pierdas nada; **todavía no ha cambiado nada**. Ejecuta:

```powershell
git status     # lista los archivos cambiados (en rojo)
git stash      # aparta tus cambios; se guardan, no se borran
git pull
npm install
npm start
```

- `git stash` guarda tus cambios en un lugar seguro y devuelve los archivos a la versión de GitHub, así `git pull` puede continuar.
- Si el único archivo de la lista era `package-lock.json`, no necesitas recuperar tu copia.
- Si editaste archivos a propósito y quieres recuperar tus cambios, ejecuta `git stash pop` después de `git pull`. Si git muestra entonces `CONFLICT`, las mismas líneas cambiaron también en GitHub; usa 6-3-3.

**`Need to specify how to reconcile divergent branches`** o **`Not possible to fast-forward`**

Hiciste tus propios commits en esta carpeta. Consulta 6-3-3.

#### 6-3-3. Si tienes dudas: una copia nueva

Esto nunca pierde nada: deja tu carpeta actual como está.

```powershell
cd C:\myprojects
git clone https://github.com/Daisuke-US/llm-visual-step-debugger.git llm-visual-step-debugger-new
```

Copia las carpetas de `C:\myprojects\llm-visual-step-debugger\public\models\` al mismo lugar en `llm-visual-step-debugger-new` (así no tienes que volver a descargar los modelos) y ejecuta `npm install` y `npm start` en la carpeta nueva (secciones 4 y 6). Borra la carpeta antigua cuando ya no necesites nada de ella.

> **Cuidado con los comandos que encuentres en internet.** `git reset --hard` borra tus cambios para siempre, y `git clean -fdx` borra también los archivos ignorados, entre ellos los modelos descargados y `node_modules`. No necesitas ninguno de los dos para actualizar.

### 6-4. Cambiar el idioma de la pantalla

Haz clic en **EN**, **ES**, **中文** o **日本語** en el extremo derecho de la barra superior (el mismo selector está arriba del todo en la página **Settings** (Ajustes)).
Las pantallas cambian al instante; el modelo, el texto generado hasta ahora y la posición del paso se mantienen. La elección se guarda en el navegador, así que la aplicación se abre en ese idioma la próxima vez. El inglés es el idioma por defecto.

- Los nombres de los pesos (`q_proj` …), las fórmulas, la entrada y la salida del modelo y la página Logs siguen en inglés.
- **Escribe el prompt en inglés, sea cual sea el idioma de la pantalla.** Los dos modelos aprendieron casi solo inglés. Los demás caracteres se dividen en tokens de bytes (que se muestran como �), y la página Home muestra un aviso.
- En español, por ejemplo, `Step from the start` aparece como «Paso a paso desde el inicio» y `Debugger` como «Depurador».

---

## 7. Cómo usarla (guía rápida)

1. **Home** (Inicio): escribe un prompt (en inglés) y elige uno de los tres botones de inicio:
   - **Step from the start** (Paso a paso desde el inicio): se detiene en la primera operación (embedding), para que avances una operación cada vez.
   - **Run to breakpoint** (Ejecutar hasta un punto de interrupción): se ejecuta hasta un punto de interrupción que hayas puesto en el Depurador, o hasta el final.
   - **Generate all** (Generar todo): escribe todos los tokens sin detenerse. Después puedes ver las operaciones del último token.

   Los botones de inicio están arriba del todo; solo muestran su nombre, y al pasar el ratón se ve lo que hace cada uno. El cuadro **Output** (Salida) bajo el prompt muestra el texto que la ejecución ha generado hasta ahora (solo lectura; en una ejecución de chat, solo la respuesta). Mientras crece mantiene a la vista el texto más nuevo; sube para leer texto anterior y **↓ Lo último** te devuelve al final. Los saltos de línea se ven como ↵ (no se incluyen al copiar); marca **Quitar saltos de línea** para leer la respuesta como un solo párrafo.

   Los ajustes a la derecha del encabezado **Prompt** (**Max output tokens**, **Temperature**, **Top-k**, **Top-p**, **Repetition penalty**, **Seed** y un pequeño botón **↺ Por defecto**) solo aceptan valores que el modelo puede usar; el rango aparece bajo cada casilla. Un número demasiado grande se convierte en el máximo al instante. Max output tokens puede ser como mucho el contexto del modelo (GPT-2 1.024 tokens, SmolLM2 8.192) menos el prompt, mostrado como `hasta 1,015` (al pasar el ratón: `contexto 1,024 − prompt 9`) con un pequeño enlace **Usar el máximo**. Si está por debajo del valor por defecto del modelo (GPT-2 20, SmolLM2 128), por ejemplo después de que un prompt largo lo bajara a 1, la casilla se pone en rojo y un aviso ofrece **Volver al valor por defecto** o **Poner el máximo**. La barra superior dice **Por defecto** o **Con cambios (N)**: haz clic para ver todos los ajustes que difieren de los valores por defecto del modelo y restablecerlos con **Restablecer las condiciones de este modelo**.
2. **Debugger** (Depurador): avanza una operación cada vez con el teclado.

| Tecla | Acción |
| --- | --- |
| → | Avanzar una operación (entrar) |
| ↓ | Terminar el bloque actual (pasar por encima) |
| ↑ | Ejecutar hasta que se elige este token (salir) |
| ← | Retroceder una operación |
| N | Siguiente token |
| F8 | Ejecutar hasta el siguiente punto de interrupción |
| Esc | Pausa |
| A | Activar / desactivar el paso automático |

**Puntos de interrupción**

![GPT-2 detenido en un punto de interrupción: el punto rojo en Block 9 › Softmax, la etiqueta BP 1 en el bloque 9, ▶ en la operación, y su mapa de atención y valores exactos](images/16-debugger-breakpoint.png)

<sub>GPT-2 detenido en un punto de interrupción: el punto rojo en Block 9 › Softmax, la etiqueta BP 1 en el bloque 9, ▶ en la operación, y su mapa de atención y valores exactos</sub>

Los puntos de interrupción funcionan como en un depurador de programas. Primero inicia una ejecución (por ejemplo **Step from the start** en Home) y luego:

1. **Pon un punto de interrupción** en el árbol de la izquierda del Depurador: haz clic en el punto (●) a la izquierda de una operación. Un punto rojo es un punto de interrupción; haz clic otra vez para quitarlo. El punto de la fila de un bloque se detiene en la primera operación de ese bloque. Debajo del árbol, **Break on op in every block** (Detener en la operación en todos los bloques) pone un punto de interrupción en una operación (por ejemplo Softmax) en todos los bloques a la vez. Un bloque con puntos de interrupción muestra una etiqueta **BP N** (N = cuántos), para encontrarlo aunque esté plegado.
2. **Ejecuta hasta él**: pulsa **▶ Continue** o **F8** (o, para una ejecución nueva, **Run to breakpoint** en Home). El modelo calcula una operación tras otra sin detenerse hasta llegar a un punto de interrupción.
3. **Se detiene allí**: el árbol marca la operación con ▶; el panel central muestra el tensor de esa operación (mapas de atención en las operaciones de atención), el panel de inspección sus valores exactos y la barra de estado la posición, por ejemplo `Token #3/20 · Block 5 · Softmax · op 53/149`. Las demás páginas (Network, 2D, 3D, Weights, Analysis) muestran el mismo momento. Desde ahí, avanza con → ↓ ↑, o pulsa **F8** otra vez para ir al siguiente punto de interrupción (la misma operación se alcanza de nuevo en el siguiente token). El paso automático también se detiene en los puntos de interrupción.

Los puntos de interrupción se mantienen al iniciar una ejecución nueva desde Home.

**Barra del sorteo (Probabilities y Sampling)**

En las dos últimas operaciones de un token, una **Barra del sorteo** bajo el encabezado reparte la banda de 0–100% en un tramo por candidato que queda, por orden de rango, cada uno con un ancho igual a su probabilidad tras temperatura, Top-k y Top-p. En **Probabilities** (Probabilidades) solo se ve la banda, antes de sortear nada. En **Sampling** (Muestreo) una línea amarilla marca el número aleatorio r, el tramo donde cae se pone verde y una línea bajo la barra nombra el token elegido, su rango y su intervalo (por ejemplo `r = 0.6011 (60.11%) cae en el tramo de ␣a (rango 4): 58.93%–66.84%`). Así se ve que el sorteo y las probabilidades son cosas distintas: un token con un tramo pequeño también sale si r cae en él. Con más de 20 candidatos el resto se junta en un tramo rayado «otros», pero el elegido mantiene su lugar. Con temperatura 0 no hay sorteo ni línea: se toma el primer candidato. Pasa el ratón por un tramo para ver su rango, probabilidad e intervalo. Los valores son los de la ejecución; no se vuelve a sortear.

**Editar una fórmula**

En el Depurador, pulsa **✎ Editar fórmula** a la derecha de la fórmula de una operación, elige una variante (por ejemplo GELU → **ReLU**) o escribe tú el lado derecho (por ejemplo `max(u, 0)`), elige **Este bloque** o **Todos los bloques** y pulsa **▶ Aplicar y ejecutar desde el inicio**. La ejecución empieza de nuevo con la edición, junto al modelo sin editar: cambia **Mostrar: Editado / Original / Diferencia** sobre cada operación y compara los dos textos en la banda naranja. **↺ Volver a la fórmula original** lo deshace. Solo se pueden escribir dígitos, letras minúsculas, `+ - * / ^ ( ) ,` y el punto decimal; un error se muestra en rojo antes de ejecutar nada. Las variantes con deslizadores (α, β, c) escriben su valor en la fórmula. Los pesos no cambian (no es un modelo reentrenado); la ejecución muestra **✎ Fórmula editada** en la barra de estado inferior y se calcula en la CPU aunque esté elegida la GPU. Hasta seis ediciones pueden estar activas a la vez: cada edición aplicada se añade a la lista **Fórmulas modificadas** sobre el Depurador, donde la activas o desactivas (SÍ/NO), la cambias (✎) o la quitas (✕), y luego pulsas **▶ Aplicar y ejecutar desde el inicio**; **↺ Desactivar todas y ejecutar** vuelve a las fórmulas originales. Para probar varias ediciones en una sola ejecución, pulsa **＋ Solo aplicar** en cada cuadro de fórmula (solo la pone en la lista) y luego pulsa una vez **▶ Aplicar y ejecutar desde el inicio** en la lista. Para cambiar las fórmulas sin empezar de nuevo, pulsa **▶ Aplicar desde aquí** (en el cuadro de la fórmula o en la lista): las operaciones calculadas desde entonces las usan, mientras que los pasos ya calculados y las claves y valores de los tokens anteriores quedan como estaban, así que el resultado puede diferir de una ejecución desde el inicio. La lista indica desde qué token y operación se aplica cada cambio; en la GPU, el cambio empieza en el siguiente token, en la CPU.

**Paso automático**: pulsa **A**, **⟳ Auto** en la barra superior o **⟳ Auto step (1s)** (Paso automático (1 s)) en la barra de herramientas del Depurador, y se pulsa Entrar por ti una vez por segundo. La ventana recibe un marco naranja y la barra superior muestra **AUTO** con **■ Stop** (Detener). Se detiene en un punto de interrupción o al final, o cuando pulsas **A**, **Esc** u otra tecla o botón de paso. Es útil para ver cómo se mueve sola la vista 3D o Filter.

Estas teclas funcionan en **todas las páginas: Debugger, Network, 2D, 3D, Weights y Analysis**. Al avanzar, la página que tengas abierta también se actualiza.

**Barra de estado de depuración**: todas las páginas muestran, justo debajo del menú:
- el texto hasta ahora, token a token (el token que se está calculando tiene un contorno azul)
- botones de paso (⟳ Auto, ▶ continuar, ⤵ entrar, ⤼ pasar por encima, ⤴ salir, ◀ atrás, ⏭ siguiente token)

Con SmolLM2-Instruct, el mensaje de sistema se pliega en una sola ficha (`system ▸ N tokens`); haz clic en ella para ver sus tokens.

Dónde está detenido el depurador (por ejemplo `Token #3/20 · Block 5 · Softmax · op 53/149`) se muestra **abajo a la derecha de la ventana**. **Abajo a la izquierda** se ve qué código se está ejecutando (`v1.0.0 · rama · @ commit · fecha del commit`), así que cualquier captura de pantalla indica la versión; después de `git checkout` o `git pull` la página se recarga para actualizarlo. A su lado se muestran las **tres últimas acciones** (clics, valores cambiados, teclas de paso) con la hora y la página, de la más reciente a la más antigua, así que una captura también indica qué se acaba de hacer; pasa el ratón para ver las 10 últimas. Debajo se muestran los **ajustes con los que se inició la ejecución** (máx. tokens de salida, temperatura, top-k, top-p, semilla).

Haz clic en un token o en la posición para ir a la página del Depurador.

**Indicador de la ventana de contexto**: En todas las páginas, justo debajo de la barra superior, una barra muestra cuánto está ocupada la ventana de contexto del modelo (GPT-2 lee como máximo 1.024 tokens, SmolLM2 8.192): el mensaje de sistema en morado, el prompt en azul, los tokens generados en verde y una parte rayada para los tokens que la ejecución aún puede escribir (hasta Max output tokens). Se vuelve ámbar al 80 % y roja al 95 %. En Home muestra una vista previa de la próxima ejecución y avisa si el prompt solo ya no cabe. **Reset** (Vaciar) vacía el contexto: descarta la ejecución actual (texto, caché KV y pasos) y conserva el prompt de Home.

**Where you are** (Dónde estás) (página Debugger, encima de "What happens here" (Qué ocurre aquí); también arriba de la columna derecha en la página 3D y abajo del panel izquierdo en la página 2D): una versión pequeña del diagrama de bloques de la página Network. La franja superior es el modelo completo (Emb, cada bloque, Out) con el bloque actual en blanco; debajo está el bloque actual, con la caja de la operación actual rellena. Haz clic en una caja o en un bloque para saltar allí, o en **Network ↗** (Red ↗) para abrir el diagrama completo.

**La página Weights sigue al depurador**: mientras `Follow debugger` (Seguir al depurador) esté marcado (por defecto), la página muestra los pesos que usa la operación actual. En las operaciones que no usan pesos (como Softmax), sigue mostrando los últimos pesos usados. No cambia mientras mantienes una tecla pulsada; cambia 0,2 segundos después de que te detienes. Desmárcalo para elegir los pesos tú.

3. **Network** (Red): la estructura de todo el modelo y qué parte se está calculando ahora. Dentro de la atención de cada bloque, tres cajas muestran los pasos en orden: **Scores** (QKᵀ/√d, cuánto encaja la consulta con cada clave) → **Softmax** (convierte las puntuaciones en probabilidades que suman 1; se dibuja con un marco rojo grueso para que destaque) → **Attention × Value** (Atención × Valor) (la suma ponderada de los valores). La caja de la operación actual aparece rellena.
4. **Weights** (Pesos): todos los tensores de pesos (148 en GPT-2, 272 en SmolLM2), hasta los números reales.
5. **Analysis** (Análisis): qué predice cada capa (logit lens), todas las cabezas de atención y las neuronas del MLP.

**Cómo se muestra la caché KV**: a partir del segundo token, los resultados calculados para las palabras anteriores se guardan y se reutilizan, y solo se calcula la palabra nueva.
- Depurador: las filas reutilizadas son **grises**; las calculadas en esta pasada tienen color, con una línea verde entre ellas.
- Logit lens de Analysis: las columnas calculadas en esta pasada se marcan como **NEW** (contorno verde) y las reutilizadas como **CACHED** (gris). La tabla solo calcula las columnas nuevas.
- Página **3D**: dos vistas 3D de la caché KV, la vista Filter de toda la pasada y la vista Neural net de todas las neuronas; página **2D**: tres vistas planas de los mismos datos. Cambia de vista con los botones de arriba de cada página (la elección se recuerda).
  - **Attention terrace** (Terraza de atención) muestra todas las cabezas a la vez. Cada fila es una cabeza (la de delante, **avg**, es la media de las cabezas activadas) y cada columna un token en caché: cuanto más alta la columna, más lee esa cabeza ese token. Delante está la propia caché KV: una baldosa K azul y una V verde por token, con el token más nuevo (la consulta) en amarillo. Las cabezas desactivadas son grises.
  - **KV spiral** (Espiral KV) sigue a una cabeza. La caché sube en espiral, un escalón por token, con K encima y V debajo de cada escalón. La esfera amarilla de la consulta en el eje se une a cada clave con un tubo cuyo grosor y color muestran el peso de atención; líneas verdes discontinuas llevan los valores más fuertes hasta la placa del centro, que muestra la salida de la cabeza (Σ peso × V, una barra por valor). Los gráficos pequeños de la izquierda muestran los pesos de cada cabeza; haz clic en uno para cambiar de cabeza.
  - En la página **2D**, **Arcs** (Arcos), **Heatmap** (Mapa de calor) y **Text** (Texto) muestran el mismo paso en plano, con todos los tokens en caché en una pantalla (sin girar ni hacer zoom). **Arcs** pone los tokens en una línea, el más antiguo a la izquierda, y dibuja un arco de la consulta a cada clave (más grueso y amarillo = más peso); las barras rojas son los pesos y las verdes la parte de cada token en la salida de la cabeza (peso × longitud de su valor). **Heatmap** tiene una fila por cabeza del bloque (más **Avg**) y una columna por token, para comparar las cabezas; **Rows: Blocks** (Filas: Bloques (esta cabeza)) muestra en cambio cómo atiende una cabeza (o la media) en cada bloque. **Text** muestra el contexto como texto normal con cada token teñido según su peso, los cinco primeros numerados y las diez claves principales ordenadas a la derecha. En las tres, pasa el cursor para ver el peso y haz clic en un token o celda para abrir una tarjeta con su puntuación, sus valores K y V y el peso de cada cabeza (ciérrala con ×). Los indicadores aparecen en una línea encima de la vista.
  - Todas las vistas de la caché KV (no Filter): con **Sync with current step** (Sincronizar con el paso actual) activado, el bloque sigue al Depurador; hasta que el token actual llega al Softmax de ese bloque, se muestran los pesos del token anterior con una nota amarilla. En la primera pasada del prompt, cuando aún no hay nada en caché, se muestra el último bloque ya calculado. En las vistas 3D, arrastra para desplazar, arrastra con el botón derecho para orbitar (**Drag: Rotate** los intercambia), usa la rueda para hacer zoom, usa **Front / Side / Top** (Frente / Lado / Arriba) para vistas fijas, pasa el cursor para ver el token y su peso, y haz clic en una columna, baldosa o cubo para ver su peso, su puntuación, cuánto tiempo lleva en caché, sus valores K y V (y en la espiral la salida de la cabeza) y el peso de cada cabeza. Las tarjetas de la derecha muestran la ventana de contexto (usado / máximo: 1.024 tokens en GPT-2, 8.192 en SmolLM2; ámbar desde el 80 %, rojo desde el 95 %), el tamaño de la caché KV (una celda por bloque), el tiempo de cálculo del token y cuántas claves lee. En la tarjeta del token elegido, **Ver el cálculo ▾** muestra cómo se calculó su peso con los valores de esta ejecución: ① q·k, ② ÷ √d_k = la puntuación (con la puntuación del propio modelo y ✓), ③ exp(puntuación), ④ la suma de exp en todas las posiciones que el token puede leer, ⑤ el peso = ③ ÷ ④ (con el peso del propio modelo y ✓). En SmolLM2, Q y K son los valores tras RoPE y la nota indica la cabeza KV compartida. Cuando las puntuaciones son grandes, primero se resta la mayor de la fila, m (exp(puntuación − m)), lo que no cambia el peso. El cálculo no se muestra con Avg, con los pesos del token anterior ni cuando la fórmula de Scores o Softmax del bloque está modificada; en su lugar aparece el motivo en una línea.
  - **Filter** (Filtro) muestra toda la pasada de un token como una cafetera de goteo. **① Tower** (Torre) apila una tela por bloque, del Embedding arriba al Final norm abajo: cada tela es la salida de ese bloque (una fila por token, una columna por dimensión; la altura y el color son el valor, rojo positivo, azul negativo, recortado en el percentil 99 con las puntas blancas). El bloque que se está calculando tiene un marco amarillo y muestra la operación actual del Depurador; los bloques a los que aún no se ha llegado son marcos vacíos. Una gota (el siguiente token) cae sobre esa tela, en el pico de la fila del token más nuevo (la dimensión con el mayor |valor|, o en la atención el token en caché con la puntuación o el peso más altos), con esa dimensión o token y su valor como etiqueta, y baja a medida que avanzas. Su recorrido queda como una línea amarilla: en cada bloque terminado pasa por un punto naranja donde el nuevo token reaccionó más, a lo ancho de la tela el token que más leyó en ese bloque (pesos de atención, media de las cabezas) y en profundidad la dimensión que ese bloque más cambió (salida menos entrada); la tarjeta **RECORRIDO DE LA GOTA** de la columna derecha lista esos puntos. **Rastros de los últimos 3 tokens** conserva los recorridos de los tokens anteriores como líneas azules tenues. Bajo la torre cuelgan los 5 mejores candidatos como gotas de tamaño según su probabilidad, y el elegido cae en la taza, que guarda la respuesta hasta ahora. Mientras **Follow** (Seguir) está encendido, la cámara sigue a la gota (arrastrar o hacer zoom la mueve solo hasta el siguiente paso, y solo ese botón activa o desactiva el seguimiento); el modo de seguimiento de al lado elige cómo la sigue, como la cámara de un juego: **Suave** (por defecto), **Detrás** (detrás de la gota), **Amplia** (solo se mueve cuando la gota se acerca al borde), **Órbita** (gira alrededor de la torre) o **Cine** (un plano en movimiento distinto en cada bloque); en cada paso baja suavemente por la torre, mantiene a la vista los bloques de arriba y al final sigue a la gota hasta la taza, donde cae en el café. **🔓 Fijar vista** deja la cámara donde la pusiste, aunque avancen los pasos o los tokens o recargues la página; con **🎯 Mirar la gota** se queda ahí pero gira para no perder la gota de vista. Arrastrar con el botón izquierdo desplaza la vista (**Drag: Rotate** (Arrastrar: Girar) hace que gire; el botón derecho o Mayús+arrastrar hace lo otro); **Same height scale for all blocks** (Misma escala de altura para todos los bloques) compara los bloques en una sola escala. Haz clic en la tela amarilla para abrir **② Focus** (Enfoque): las operaciones de ese bloque hasta ahora, la actual como una tela grande y las anteriores tenues encima, con la barra de operaciones del token arriba. Haz clic en un pico para leer su token, dimensión y valor; en Attention scores y Softmax elige una cabeza (o Avg); las operaciones finales (logits, probabilidades, muestreo) se dibujan como barras de los 20 mejores tokens. Avanzar nunca cambia entre Tower y Focus: en Focus la tela sigue al Depurador al siguiente bloque. En textos largos se muestran los 48 tokens más nuevos y las dimensiones se agrupan (Tower 96, Focus 192 columnas), conservando el valor de mayor magnitud. **④ One cloth** (Una tela) muestra una sola tela, sola y en grande, sin que la tapen las de arriba y abajo: ábrela con «Ver solo esta tela en grande ↗» bajo SELECCIÓN tras hacer clic en una tela de la torre, o con el botón ④ (la tela seleccionada, si no la actual); ▲ / ▼ y el deslizador cambian de tela, se actualiza con el Depurador al avanzar y «← Torre» vuelve. La atención dentro del Bloque n de la torre es el Bloque n de la **Attention terrace**: «Ver la atención del Bloque n en la Terraza de atención ↗» (bajo SELECCIÓN, bajo DÓNDE ESTÁS, en Enfoque y en Una tela) abre la terraza en ese bloque, y el «Ver el Bloque n en la torre del Filtro ↗» de la terraza abre la torre con la tela de ese bloque seleccionada. La terraza solo cambia cuando se ejecuta el Softmax de un bloque (avanzar por LayerNorm o el MLP no cambia los pesos de atención), así que bajo «Sincronizar con el paso actual» una línea dice dónde está el Depurador y qué Softmax la cambiará a continuación.
  - **Neural net** (Red neuronal) muestra toda la red como una torre, un piso por bloque, con los valores reales del token más reciente: a la izquierda las cabezas de atención (un cilindro por cabeza, altura = tamaño de su salida), en el centro el flujo residual (una celda por dimensión: la salida del bloque, o el valor tras la atención mientras se calcula el bloque) y a la derecha todas las neuronas MLP (3072 por bloque en GPT-2, 1536 en SmolLM2; altura y color = valor tras GELU / SwiGLU, rojo positivo, azul negativo, escalado al percentil 99 de cada piso). El embedding es la planta baja y los 5 mejores candidatos al siguiente token están en la azotea. Los pisos se encienden de abajo arriba al avanzar; el bloque que se calcula lleva un marco amarillo con el nombre de la operación actual, y los pisos aún no alcanzados son grises (haz clic en uno para ejecutar hasta él). Haz clic en una neurona para dibujar sus conexiones más fuertes (8, 16, 32 o 64, elegidas por |peso × valor|): las entradas vienen del flujo residual de abajo y las salidas van al flujo residual del bloque. La tarjeta de la derecha muestra peso, valor y contribución, el valor antes de la no linealidad y enlaces a la fila o columna de la neurona en la página **Weights**. La selección se mantiene al ir a Weights y volver. Las últimas 10 neuronas elegidas aparecen en Selecciones recientes, de la más reciente a la más antigua; haz clic en una para volver a seleccionarla. Reiniciar vacía la lista. **Fijar** guarda hasta 20 neuronas hasta que las quites, entre pasos, tokens y reinicios. Se puede fijar en la propia torre: la etiqueta de la neurona seleccionada tiene un botón **📌 Fijar** (**✕ Quitar** si ya está fijada), un doble clic en una neurona la fija o le quita el pin, y un clic derecho abre un menú junto al cursor (fijar o quitar, mostrar solo hasta este bloque, Elegir en 2D). Las neuronas son pequeñas: fija una cerca del objetivo y llévala con el teclado. **Mayús+flechas** mueven la neurona seleccionada a la vecina en la cuadrícula; un pin que acabas de poner ahí viaja con ella (saltando otros pines), y los pines por los que solo pasa la selección se quedan donde están, y **Mayús+RePág / AvPág** a la misma neurona un bloque arriba o abajo. En esta vista también sirve Alt+flechas, pero en otras páginas Alt+← es «Atrás» del navegador y sale de la aplicación, así que Mayús es la costumbre más segura. La tarjeta de la neurona seleccionada, la lista reciente y Elegir por número también tienen botones para fijar. La tarjeta **Neuronas más activas** de la derecha muestra las 5 neuronas MLP con mayor |valor| (rojo o azul) para el token que se calcula, en el bloque que se calcula o en el que elijas; haz clic para seleccionar una, fíjala desde su fila o pulsa **📌 Fijar las 3 primeras**. Con **Iluminarlas en la torre** (activado por defecto) cada bloque calculado ilumina en la torre sus 5 barras primeras (la 1.ª la que más, la 5.ª apenas), así que la luz sube piso a piso al avanzar (los pisos encendidos siguen encendidos, y el siguiente token vuelve a empezar desde abajo con sus propias 5 primeras); el bloque de la tarjeta muestra además los puestos, y la fila bajo el ratón hace brillar más su barra; las demás barras no cambian. Si la lista está llena (20 pines), cualquier forma de fijar (ese botón, el de la etiqueta, el doble clic, el menú, Elegir por número) fija las que caben y muestra junto al ratón (sobre la torre si se usó el teclado) cuántas no cupieron, con un botón para quitar los pines más antiguos y hacer sitio y otro para dejarlos como están. Cada una tiene su color; marca su casilla para dibujar sus conexiones en ese color (dos o tres a la vez se leen bien). La lista muestra el valor de cada neurona para el token que se calcula, para seguirla paso a paso. La columna izquierda tiene los ajustes de la vista, **Dónde estás** (el mapa pequeño de la red) y **Elegir por número**, con la lista de controles del ratón y el teclado plegada en **Cómo usar la torre**; la columna derecha tiene las tarjetas sobre neuronas. **Elegir por número** acepta un bloque y un número de neurona en una sola casilla: `17 1353`, `17,1353` o el formato de la lista `bloque 17 · #1353`, así que se puede copiar y pegar. Encima de la casilla hay un ejemplo con los rangos del modelo, y un número fuera de rango muestra el rango válido. El ✎ junto a una neurona fijada o reciente edita su bloque y número ahí mismo (Intro aplica, Esc cancela). Las neuronas de los pisos bajos quedan tapadas por los de encima: elige **Pisos mostrados** en el panel izquierdo, o haz clic en el nombre de un bloque en la torre, para ocultar los pisos por encima de ese bloque (otro clic los vuelve a mostrar). **Elegir en 2D**: el bloque enfocado o seleccionado muestra un botón Elegir en 2D en la esquina del fondo de sus neuronas MLP (también en la tarjeta de la neurona seleccionada). Gira ese piso hacia ti como una cuadrícula plana, con la primera neurona de cada 4 filas numerada a la izquierda; haz clic en una celda para elegirla; fijar funciona igual que en 3D (botón de la etiqueta, doble clic, clic derecho). **Volver a 3D** o Esc devuelve la cámara a donde estaba. Con la torre lejos, los nombres de las columnas se acortan o se ocultan para no solaparse. Los candidatos al siguiente token aparecen en una lista sobre el tejado, en el orden de las barras. **La cámara va al bloque actual** mantiene tu ángulo y se desliza al bloque que se calcula; **Todo** muestra toda la torre; **Misma escala de color en todos los bloques** compara los bloques con una escala; **Separación entre pisos** separa los pisos (los 30 pisos de SmolLM2 empiezan más juntos).
  - **Neuronas fijadas · experimentos** (vista Neural net, columna derecha) usa todas las neuronas fijadas (marcadas o no). **Apagar** las mantiene en un valor fijo en cada token del texto leído hasta ahora: **Poner a 0** (ablación a cero) o **Poner su media** (cada neurona da su media sobre el texto, así deja de reaccionar a los tokens). Pulsa **Ejecutar con N neuronas fijas** para ver el valor de cada neurona en el último token y el valor en que se fija, los candidatos al siguiente token con la probabilidad antes y después y el cambio en puntos porcentuales (① = token principal antes, ★ = nuevo token principal), y la divergencia KL de las dos distribuciones. **Comparar prompts** lee un segundo prompt B (en una ejecución de chat recibe la misma plantilla de chat y el mismo texto de sistema) y muestra el valor de cada neurona en el último token de A (el texto de esta ejecución) y de B, con B − A, y una tira de barras por prompt (una barra por token, los 40 más recientes, misma escala en ambas filas, el mayor |valor| con borde; pasa el ratón para ver el token). Ambos se calculan en la CPU con una copia aparte del modelo que incluye los cambios de la página Experiment, así que la ejecución del depurador no cambia; un resultado se marca como desactualizado cuando cambian el texto, las neuronas fijadas o el ajuste. Cada experimento hace dos pasadas (unos segundos cada una con GPT-2 small).
  - **Efecto en la salida** (Filtro): activa **Colorear por efecto** para ver qué partes produjeron la palabra de salida cuando el token llega a sus logits. Cada tela se vuelve verde si su bloque empujó la palabra hacia arriba, violeta si la empujó hacia abajo y gris pálido si apenas importó (menos del 10 % del mayor), con las puntuaciones de su atención (A) y su MLP (M). Una puntuación es lo que la parte sumó al logit de la palabra, menos la media de todos los tokens, en la última posición (atribución directa a los logits: la escala de la norma final se toma de la ejecución, así que las puntuaciones suman exactamente la diferencia de logits, y la tarjeta de la derecha lo comprueba). **frente al 2.º** mide la palabra contra el segundo candidato, y al hacer clic en un candidato se mide ese. **③ Desglose** muestra una tabla de bloques × cabezas (haz clic en una celda para ver los tokens que más leyó una cabeza), y **Apagar para comprobar** sustituye cada parte por **0** o por **su media** sobre los tokens de la ejecución y vuelve a ejecutar la red desde ese bloque, para ver la probabilidad (temperatura 1) que conserva la palabra. Bajar a 2/3 o menos = ayudó, subir 1,5× o más = la empujaba hacia abajo, y poca puntuación con una gran bajada = ayudó indirectamente (prepara algo para partes posteriores).

6. **Experiment** (Experimento): cambia partes del modelo y mira cómo cambia la salida. La página tiene dieciséis pestañas en siete grupos: **Apagar partes** (Desactivar o escalar partes, Apagar cada cabeza, Intercambiar valores), **Cambiar fórmulas** (¿Y si…?: cambiar fórmulas, comparar con el modelo original, barrer un número, exportar para análisis), **Direcciones** (steering, Encontrar una dirección), **Leer el interior** (Atribución de logits, Memoria de hechos, Cabezas de inducción, Sumidero de atención, Trayectoria residual), **Entrada** (Importancia de la entrada, Posición, Tokenización), **Salida** (Muestreo) y **Entrenar un alumno** (Destilación). Cada grupo tiene un marco y un pequeño título. En un teléfono (ventana estrecha) los grupos pasan a un menú **Grupo** y solo se muestran las pestañas del grupo elegido.

   **Switch off or scale parts** (Desactivar o escalar partes)
   - En la barra de herramientas, elige el factor que aplica un clic: **×0 (off)**, **×0.5**, **×2**, **×−1** o cualquier número de −5 a 5 en **Factor**. 0 desactiva una parte, 1 la deja como está, 0,5 la debilita, 2 la refuerza y −1 invierte su dirección.
   - Haz clic en las celdas de la tabla (filas = bloques, columnas = cabezas; **Attn** y **MLP** = la salida completa de la atención o el MLP del bloque). La salida de esa parte se multiplica por el factor. Una × roja es desactivada; naranja = más débil, azul = más fuerte, morado = invertida, con el factor en la celda. Haz clic otra vez con el mismo factor para devolver la parte a su estado normal.
   - Pulsa **▶ Compare** (Comparar). El modelo sin modificar y el modelo con partes cambiadas generan a partir del mismo prompt (temperatura 0 por defecto). Verás los dos textos (el primer token distinto en rojo), un gráfico de barras con la probabilidad de cada token del texto sin modificar en los dos modelos y los 5 mejores candidatos en la posición en la que hagas clic.
   - **Example** (Ejemplo) carga `When Mary and John went to the store, John gave a drink to` (GPT-2 responde « Mary», 44,6 %). Con GPT-2, dos botones más desactivan también un grupo de cabezas del artículo de investigación: las cabezas *name mover* 9.6, 9.9, 10.0 (p(« Mary») baja al 25,2 %) o las cabezas *S-inhibition* 7.3, 7.9, 8.6, 8.10 (p(« John») sube del 6,0 % al 15,5 %).
   - **Open in Debugger** (Abrir en el Depurador) recorre paso a paso la ejecución con las partes cambiadas. Las partes desactivadas se marcan con **OFF** en rojo (las escaladas muestran su factor), y los candidatos muestran al lado la probabilidad del modelo sin modificar.
   - Mientras haya partes desactivadas o escaladas, **las ejecuciones que empiezan en Home también las usan** (Home muestra una etiqueta roja). Pulsa **Switch all back on** (Volver a activar todo) para volver al modelo normal.

   **Add a direction (steering)** (Sumar una dirección)
   - Escribe dos prompts cortos: **Direction A** (Dirección A, se suma) y **Direction B** (Dirección B, se resta), por ejemplo `Love` y `Hate`. Deja B vacío para comparar A con espacios.
   - Elige el **bloque** en el que se suma la dirección y la **intensidad** máxima. Con **5 strengths** (5 intensidades) el modelo genera a −máx, −máx/2, 0, +máx/2 y +máx; con **1 strength** (1 intensidad), a 0 y a la intensidad elegida.
   - Pulsa **▶ Generate at each strength** (Generar con cada intensidad). A y B pasan por el modelo; en el bloque elegido se promedia el flujo residual de cada uno sobre sus tokens, y el vector es A − B. Después, el prompt (el mismo que en Home) se genera una vez por intensidad sumando **intensidad × vector** al flujo residual que entra en ese bloque, en todas las posiciones menos la primera. Todas las ejecuciones usan los mismos ajustes y la misma semilla, así que la única diferencia es el steering. La fila de intensidad 0 es el modelo sin modificar.
   - La **tarjeta del vector** muestra la longitud del vector junto a la longitud media del flujo residual en ese bloque, y las palabras que el vector sube y baja (el vector multiplicado por la matriz de salida).
   - La intensidad multiplica todo el vector A − B: + empuja hacia A, − hacia B. **Picture of the vector** (Dibujo del vector) lo dibuja en 2D: el plano que pasa por A, B (cada uno, la media de sus tokens) y el último token del prompt, con las distancias reales entre ellos. La flecha amarilla es A − B, y los puntos muestran adónde mueve cada intensidad el prompt (haz clic en uno para elegir esa fila).
   - Haz clic en una fila para comparar esa intensidad con la intensidad 0: el modelo con steering lee el texto de intensidad 0, y las barras muestran la probabilidad de cada token en los dos. **Open in Debugger** recorre paso a paso la intensidad elegida; la operación cuya salida recibe el vector se marca con **STEER**.
   - Una intensidad demasiado grande rompe el texto. El vector es más o menos tan largo como el propio flujo residual, así que con GPT-2 una intensidad de 0,5 a 1 suele bastar, y a partir de 2 aproximadamente el texto se convierte en palabras repetidas. Los ejemplos se eligieron con GPT-2 small; SmolLM2 puede necesitar otros bloques e intensidades.
   - El steering solo lo usan las ejecuciones que empiezan en esta pestaña; no cambia las que empiezan en Home.
   **Encontrar una dirección**
   - Escribe dos grupos de frases, una por línea, que se diferencien en una sola cosa (grupo **A** y grupo **B**, cada uno con un nombre), o elige un ejemplo (**Positivo / negativo**, **Pasado / presente**, **Pregunta / afirmación**, **Inglés / francés**). Cada grupo necesita al menos 2 frases.
   - Elige la **fila de cada frase**: su **Último token** (ya ha leído la frase entera) o el **Promedio de sus tokens**.
   - Pulsa **▶ Encontrar la dirección**. Cada frase pasa una vez (con `<|endoftext|>` delante). En cada frontera de bloque, la dirección es la fila media de A menos la fila media de B.
   - **Cuánto separa los grupos cada frontera** lista cada frontera con su **puntuación de separación** (distancia entre las proyecciones medias ÷ su dispersión; por encima de 2 apenas se solapan) y su **precisión con frases apartadas** (cada frase se aparta por turno y se juzga con la dirección de las demás; 50% = azar). ★ marca la frontera elegida al principio. Haz clic en una fila, o usa ◀ ▶, para ver otra frontera: la franja 2D y la vista 3D (de izquierda a derecha = la dirección; flecha del centro de B al de A) cambian con ella.
   - **Probar una frase nueva**: escribe una frase que no esté en ningún grupo y pulsa **▶ ¿De qué lado?** para ver de qué lado cae (+1 = centro de A, −1 = centro de B).
   - **Hacer steering con esta dirección →** abre la pestaña Steering con esta dirección y este bloque en lugar de A − B (una tarjeta discontinua lo indica; **Usar dos palabras** vuelve atrás). **Dibujarla sobre la trayectoria →** abre la pestaña Trayectoria residual: tras ▶ Dibujar las trayectorias, la dirección es una flecha y los puntos se colorean según su lado.
   - Los ejemplos se escribieron para GPT-2 small; cuánto separan en un modelo real hay que comprobarlo en él.
   **Swap in values (patching)** (Intercambiar valores)
   - Escribe un **prompt limpio** y un **prompt corrupto** con el mismo número de tokens que difieran en una o dos palabras, y pulsa **▶ Probar todos los lugares**. El prompt corrupto se ejecuta una vez por lugar, cada vez con solo ese lugar sustituido por su valor de la ejecución limpia, y cada celda muestra cuánto de la respuesta vuelve (detalles en la sección 9 de WindowDetail).

   **Estudios con vista 3D: Atribución de logits, Cabezas de inducción, Importancia de la entrada, Trayectoria residual, Memoria de hechos, Posición**
   - Estas seis pestañas no cambian el modelo. Ejecutan estudios de interpretabilidad muy conocidos y muestran el resultado dos veces: arriba con números exactos (mapas de calor, tablas) y abajo como **vista 3D** de los mismos números. Lo que eliges en una se elige también en la otra. En 3D, arrastra para mover, arrastra con el botón derecho para girar (como en las otras pantallas 3D), usa la rueda para acercar y pulsa **Restablecer vista** para volver. **▾ Cómo funciona** explica cada estudio en pocas líneas.
   - **Atribución de logits**: escribe la **Respuesta** (y si quieres **Comparada con**) y pulsa **▶ Repartir el logit**. El prompt se ejecuta una vez y el logit de la respuesta (o respuesta − otra respuesta) se reparte en la parte que cada cabeza y cada MLP escribió directamente (azul = a favor, rojo = en contra). La vista 3D levanta una barra por cabeza sobre un suelo de bloques × cabezas, con el total acumulado como una línea. **Desactivar esta cabeza y comparar →** abre la primera pestaña con esa cabeza desactivada, para comprobar si de verdad importa.
   - **Cabezas de inducción**: elige la **Longitud** y la **Semilla** y pulsa **▶ Ejecutar la secuencia repetida**. Una secuencia aleatoria de tokens se pasa dos veces. La gráfica de pérdida muestra que la segunda copia es mucho más fácil, y el mapa de **Puntuación de inducción** ilumina las cabezas que, desde cada token de la segunda copia, miran al token que siguió a su primera aparición. La vista 3D dibuja la atención más fuerte de la cabeza elegida como arcos sobre las dos copias. **Ejecutar de nuevo con esta cabeza desactivada** muestra cuánto sube la pérdida.
   - **Importancia de la entrada**: escribe la **Respuesta** (vacía = el token más probable del modelo), elige **Sustituir por un espacio** o **Quitar** y pulsa **▶ Ocultar cada token**. Cada token del prompt se oculta por turnos; las fichas y la tabla muestran cuánto cambia la probabilidad de la respuesta, y la superficie 3D cuánto cambia el flujo residual en cada bloque (tokens × bloques).
   - **Trayectoria residual**: si quieres, escribe un **Prompt B**, elige **Último token** o **Todos los tokens de A** y pulsa **▶ Dibujar las trayectorias**. El flujo residual se proyecta sobre sus tres direcciones principales (PCA) y se dibuja como un camino a través de los bloques. **Lente de logits a lo largo del camino** muestra el token principal en cada bloque, para ver dónde aparece la respuesta.
   - **Memoria de hechos**: elige un ejemplo (o escribe un hecho, arrastra sobre los tokens del **Sujeto** y escribe la **Respuesta**) y pulsa **▶ Rastrear (MLP)**. El ruido en los embeddings del sujeto hace que el modelo olvide el hecho; cada celda del mapa tokens × bloques es una ejecución con un solo lugar devuelto desde la ejecución limpia. Las celdas rojas devuelven la respuesta. Cambia a **Flujo residual** o **Atención** y pulsa ▶ otra vez para añadir esos mapas. **Devolver frente a escribir directamente** compara el efecto causal de cada MLP con lo que escribe directamente en la respuesta. Un mapa son tokens × bloques × muestras de ruido ejecuciones (unas 400 en GPT-2 small), así que tarda unos minutos en la CPU.
   - **Posición**: pulsa **▶ Comparar**. **A** pone la **Palabra** en cada una de las **Posiciones** tras el texto de relleno y muestra, en cada bloque, cuánto se parece su vector al de la palabra en la primera posición. **B** ejecuta las mismas palabras en dos órdenes y muestra las dos listas de tokens siguientes y dónde empiezan a diferir los dos últimos tokens. La vista 3D (sin ejecutar) muestra cómo guarda el modelo las posiciones: los embeddings de posición de GPT-2 como una hélice; el RoPE de SmolLM2 como tres pares de dimensiones que giran.
   **Texto que entra y sale: Tokenización y Muestreo**
   - **Tokenización**: escribe lo mismo de varias formas, una por línea (o elige un ejemplo como **La suma escrita de cuatro formas** o **Un espacio al final**), escribe una **Respuesta** si quieres y pulsa **▶ Ejecutar las líneas**. La tabla muestra los tokens de cada línea, los 3 siguientes tokens más probables y la probabilidad de la respuesta; haz clic en una línea para ver alineados sus caracteres, bytes UTF-8 y tokens (un token que contiene solo parte de un carácter sale en rojo). En **Cortar un texto de forma inusual**, elige **Caracteres**, **Bytes** o **Mis cortes (|)** y pulsa **▶ Comparar los dos cortes**: el mismo texto se pasa como otros tokens y se comparan los siguientes tokens de los dos cortes.
   - **Muestreo**: prepara hasta tres columnas de ajustes de muestreo (temperatura, top-k, top-p, penalización por repetición; **De Inicio** copia los de Inicio), elige **Ejecuciones por ajuste** y **Tokens por ejecución** y pulsa **▶ Generar muchas veces**. La ejecución *s* usa la semilla *s*, así que cada resultado se puede repetir. Las barras del primer token comparan la probabilidad de cada token con las veces que salió; los textos se agrupan con sus veces y distinct-2; **Mover la temperatura** redibuja el primer token con otra temperatura; los árboles 3D muestran dónde se separan las ejecuciones. Elige un texto y pulsa **Abrir en el Depurador** para recorrerlo con su ajuste y su semilla.
   - Los resultados se conservan mientras el modelo siga cargado. Si cambias los ajustes después de una ejecución, un aviso pide pulsar ▶ de nuevo.
   **Apagar cada cabeza**
   - Escribe la **Respuesta** (y si quieres **Comparada con**), elige **Poner a 0** o **Poner su media** y pulsa **▶ Apagar cada parte**. El prompt se ejecuta una vez sin cambios y luego una vez por parte con solo esa parte apagada: cada cabeza, la atención completa de cada bloque y cada MLP (GPT-2 small: 168 ejecuciones; SmolLM2: 330). No se genera nada. El mapa se llena mientras se ejecuta, y **■ Cancelar** lo detiene.
   - El mapa tiene los bloques en filas y las cabezas en columnas, y luego **Attn** (la atención completa del bloque) y **MLP**. Rojo = apagar la parte baja la respuesta, azul = la sube. Sin segunda respuesta, los números son el cambio de p(respuesta) en puntos porcentuales; con ella, el cambio de logit(respuesta) − logit(otra).
   - **Poner a 0** quita la salida de la parte. **Poner su media** la sustituye por su media sobre el prompt: la parte sigue sumando su valor habitual pero ya no reacciona a los tokens, así que estropea menos el modelo. Prueba las dos con el mismo prompt.
   - **Partes que más importan** lista los 12 cambios mayores. **Comparar con la atribución de logits** añade dos columnas, ambas en logits: **directa** (lo que la parte escribe directamente en la salida, de la pestaña Atribución de logits) y **total** (cuánto baja el logit al apagarla aquí). Una gran diferencia significa que la parte actúa sobre todo a través de bloques posteriores; en el ejemplo IOI lo hacen las cabezas de S-inhibition 7.3, 7.9, 8.6 y 8.10.
   - Haz clic en una parte y luego en **Apagar esta parte y comparar textos →**: se abre la primera pestaña con solo esa parte apagada; pulsa ▶ Comparar para leer el texto sin ella.
   - La **torre de cabezas** en 3D dibuja los mismos números como barras (altura = tamaño del cambio, rojo = la respuesta baja), una fila por bloque.
   **Sumidero de atención**
   - Escribe la **Respuesta** (vacío = el token más probable del modelo) y pulsa **▶ Medir el sumidero**. El prompt se ejecuta tres veces: tal cual, con `<|endoftext|>` delante y con el primer token oculto para todas las cabezas (las consultas después de la primera solo atienden a los demás tokens, con los pesos renormalizados).
   - **Atención al primer token** muestra, para cada cabeza, el peso medio en el primer token sobre todas las consultas posteriores (amarillo = alto). Haz clic en una cabeza para ver toda su atención abajo (filas = consulta, columnas = clave, la primera columna en amarillo).
   - **Respuesta en tres ejecuciones** compara p(respuesta) y el token más probable. Si ocultar el primer token rompe la respuesta, el modelo depende del sumidero. Ocultarlo solo se usa en este experimento; el Depurador siempre ejecuta el modelo normal.
   - **Longitud del vector del primer token** compara, en cada límite de bloque, el vector del primer token con la media de los demás. En muchos modelos se hace decenas de veces más largo en los bloques intermedios.
   - Esta pestaña no tiene vista 3D.
   **Entrenar un alumno: Destilación**
   - Destilación de conocimiento, nivel 1. Escribe un prompt (o elige un ejemplo) y pulsa **▶ Leer la predicción del maestro**: el modelo cargado (el maestro) ejecuta el prompt una vez, y sus K siguientes tokens más probables pasan a ser los candidatos. Las partes apagadas en otras pestañas y el steering no afectan al maestro, y nada del modelo cambia.
   - Los dos alumnos no son modelos, sino vectores de puntuaciones (un logit por candidato): sustituyen al modelo pequeño que entrenaría una destilación real. Empiezan iguales. El **alumno A** solo aprende el token n.º 1 del maestro; el **alumno B** aprende cuán probable ve el maestro cada candidato. Pulsa **+1 actualización**, **+10**, **+100** o **▶ Automático**, y **↺ Empezar de nuevo** para volver. Las barras muestran al maestro, A y B dentro de los candidatos (el valor del maestro sobre todo el vocabulario en letra pequeña, la parte fuera de los candidatos bajo las barras); las curvas muestran KL(maestro ‖ alumno) a temperatura 1 y la pérdida de cada alumno.
   - **Seguir palabra a palabra**: tras al menos una actualización, pulsa **Añadir la n.º 1 de A** o **Sortear una palabra con B** (un sorteo según las probabilidades de B) en **Palabra siguiente**. La palabra entra en el texto y en el cuadro verde **Frase destilada** (con la plantilla de chat, en la respuesta), el maestro lee el texto más largo y empiezan dos alumnos nuevos. Sigue hasta terminar la frase; **↶ Una palabra atrás** la quita.
   - Mira la primera actualización: al principio A está más cerca del maestro, luego pone casi todo en un token y se aleja, mientras que B conserva la segunda y la tercera opción. Con «The capital of France is Tokyo. The capital of France is» el n.º 1 de GPT-2 es erróneo, y A solo aprende ese error.
   - La **temperatura de destilación T** solo se usa mientras aprende B; no es la temperatura de generación de Inicio. Aquí B acaba igual que el maestro con cualquier T, así que T solo cambia el camino. Los alumnos solo copian esta entrada: la pestaña no muestra cómo les iría con otras frases.
7. **Logs** (Registros): el registro de la aplicación (apartado siguiente).
8. **Settings** (Ajustes):
   - **Language** (Idioma): el idioma de la pantalla (apartado 6-4).
   - **Compute device** (Dispositivo de cálculo): dónde se hacen los cálculos del modelo.
     - **CPU (JavaScript)** es la opción predeterminada. Sus resultados son los comprobados con PyTorch.
     - **GPU (WebGPU)** usa la tarjeta gráfica (NVIDIA, AMD, Intel o Apple) a través del navegador. Los prompts largos y `Generate all` van mucho más rápido. La ejecución paso a paso, los puntos de interrupción, Back, todas las páginas, las partes apagadas o escaladas y el steering funcionan igual: la GPU calcula todo el token de una vez y después el Debugger muestra sus operaciones una a una, con el tiempo de todo el token (`GPU · pasada completa del token … ms`) en lugar del de cada operación. GPT-2 small y SmolLM2 se ejecutan en la GPU; en la página Experiment también la usan **Desactivar o escalar partes** y **Sumar una dirección (steering)** (su tiempo muestra `· GPU`, o `· CPU (falló la GPU)` en amarillo si la GPU falló durante el trabajo); los demás estudios usan la CPU. El cambio se aplica a la próxima ejecución iniciada desde Home.
     - Mientras la GPU está elegida, la barra superior lo muestra en todas las páginas: `Cálculo: GPU` en azul, o en amarillo cuando se eligió la GPU pero calcula la CPU (no hay una GPU utilizable, un modelo que la GPU aún no puede ejecutar o un error de GPU). Haz clic en ella para abrir Settings.
     - Que la GPU funcione depende del modelo de tarjeta gráfica, de su controlador y del navegador (se recomienda Chrome o Edge). El modo GPU solo se ha probado con tres tarjetas (AMD Radeon 680M, NVIDIA GeForce GTX 1050 Ti y AMD Radeon 8060S), así que con otras puede haber errores. **Comparar CPU y GPU** hace una pasada en ambas y muestra la mayor diferencia de cada operación: alrededor de 0,000001 es redondeo normal; más de 0,001 significa que la GPU no calcula bien, así que vuelve a la CPU.
   - **Where model files come from** (De dónde vienen los archivos del modelo): para cada modelo, si se leyó de un archivo local (`public/models`), de la caché del navegador o de Hugging Face, con la ruta o URL completa, su tamaño y cuándo se leyó. El enlace con el origen arriba a la derecha de la ventana abre esta página.
   - **Almacenamiento del navegador usado por este sitio**, con **Remove from browser cache** (Quitar de la caché del navegador) para un modelo y **Clear whole browser cache** (Borrar toda la caché del navegador). Un modelo quitado de la caché se descarga de nuevo la próxima vez que se usa (salvo que esté en `public/models`).

---

## 8. Registros (para investigar problemas después)

La aplicación guarda automáticamente lo que hace (un registro).

| Registro | Dónde | Qué contiene |
| --- | --- | --- |
| Registro de la aplicación | `logs\app-YYYY-MM-DD.log` (uno por día) | Datos del PC al iniciar, carga del modelo, cada token generado y su tiempo, puntos de interrupción, errores |
| Registro de descarga | `logs\download-model.log` | Progreso y errores de la descarga del modelo |
| Registro en pantalla | La página **Logs** de la aplicación | El mismo contenido que el registro de la aplicación. Puedes filtrarlo, copiarlo o guardarlo como archivo `.log` |

Cambia **cuánto se registra** con `Record level` (Nivel de registro) en la página Logs.

- `info` (por defecto): suficiente para el uso normal.
- `debug`: registra también el tiempo de cada operación y cada pulsación de botón. Úsalo al investigar un problema.
- `warn` / `error`: registra solo cuando algo va mal.

**Al informar de un problema**, incluye:

1. El `app-YYYY-MM-DD.log` de ese día de la carpeta `logs` (o `download-model.log` si falló la descarga del modelo)
2. Qué hiciste y qué pasó (por ejemplo "Pulsé Step over y se quedó congelada")

> Las horas del registro son la hora local de tu PC. Los archivos de registro solo se escriben mientras la aplicación se ejecuta con `npm start`.

---

## 9. Solución de problemas

| Problema | Solución |
| --- | --- |
| No se encuentra `git` / `node` / `npm` | Vuelve a abrir PowerShell. Si no basta, reinicia el PC |
| "la ejecución de scripts está deshabilitada" | Ejecuta `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` una vez en PowerShell y vuelve a abrir PowerShell (apartado 4) |
| Falla `npm run download-model` | Revisa `logs\download-model.log`. Descarga a mano con la opción B del apartado 5 |
| `Could not load the model` en pantalla | Comprueba que están `public\models\gpt2\model.safetensors` (unos 548 MB) o los tres archivos de `public\models\smollm2-135m-instruct\`. También puedes elegir el archivo directamente con `Load local .safetensors…` en la página Home |
| `Carga detenida: el archivo no pasó las comprobaciones de seguridad` | El archivo está dañado, fue reemplazado o no es un modelo publicado. El recuadro rojo muestra el motivo. Para un archivo de `public\models`, ejecuta `npm run download-model -- all --replace`; para la caché del navegador, pulsa `Borrar y cargar de nuevo` |
| `Port 5173 is in use` | Sigue funcionando una copia anterior de la aplicación. Pulsa `Ctrl + C` en su ventana de PowerShell, o ejecuta `npm start -- --port 5174` |
| Página en blanco | Pulsa `F12` en el navegador y revisa los mensajes rojos de Console, y la página Logs |
| `npm warn install-scripts ... esbuild ... not yet covered by allowScripts` al final de `npm install` | Las versiones nuevas de npm (v12 y posteriores) impiden que las bibliotecas ejecuten sus propios programas durante la instalación salvo que estén permitidas. esbuild (el conversor que usa Vite) ya está permitido en `allowScripts` de `package.json`. Actualizar a la última versión (apartado 6-3) hace desaparecer el aviso. Si vuelve tras actualizar las bibliotecas, revísalo y permítelo con `npm install-scripts approve esbuild` |
| `X high severity vulnerability` al final de `npm install` | Se ha encontrado un problema conocido en una de las bibliotecas. `npm audit` muestra los detalles. No uses `npm audit fix --force`: hace actualizaciones mayores por su cuenta y puede romper la aplicación. Actualiza a la última versión (apartado 6-3). Si sigue apareciendo, infórmalo junto con tu registro |
| Un número que escribí en Home cambió solo | La casilla solo acepta valores que el modelo puede usar (apartado 7). El rango aparece bajo la casilla |
| La pantalla está en un idioma que no entiendo | Haz clic en **ES** (o **EN** para inglés) en el extremo derecho de la barra superior (apartado 6-4) |
| La generación es lenta | El primer token calcula todo el prompt, así que tarda unos segundos. Después, unos 0,3 segundos por token. **Settings → Dispositivo de cálculo → GPU** lo acelera |
| Elegí la GPU, pero la barra superior está en amarillo | La GPU no se puede usar (el navegador no tiene WebGPU, no hay una GPU utilizable, un modelo que la GPU aún no puede ejecutar o un error de GPU), así que calcula la CPU. Pasa el ratón sobre la barra superior o abre Settings para ver el motivo. Prueba con Chrome o Edge, o actualiza el controlador de la tarjeta gráfica |

---

## 10. Comprobar que los números son correctos (opcional)

Puedes comprobar que la aplicación calcula los mismos resultados que PyTorch (la biblioteca habitual en investigación).
Esto también se ejecuta automáticamente cada vez que se sube un cambio a GitHub (la pestaña Actions de GitHub).

```powershell
winget install --id Python.Python.3.12 -e
# vuelve a abrir PowerShell y después
pip install torch transformers safetensors tokenizers
python scripts\reference.py                    # GPT-2
python scripts\reference.py --model smollm2    # SmolLM2-135M-Instruct
npm test
```

Si termina con `all checks passed`, los valores de cada capa coinciden con PyTorch.
