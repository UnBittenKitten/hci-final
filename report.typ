#set document(title: "Visualizador de Imágenes por Gestos", author: "Proyecto Final HCI")
#set page(paper: "us-letter", margin: (x: 1.2in, y: 1in))
#set text(font: "New Computer Modern", size: 11pt)
#set heading(numbering: "1.")
#set par(justify: true, leading: 0.65em)
#show link: underline

#align(center)[
  #text(size: 18pt, weight: "bold")[Visualizador de Imágenes por Gestos]
  #v(0.3em)
  #text(size: 12pt)[Proyecto Final HCI — Documentación Técnica]
  #v(0.2em)
  #text(size: 10pt, fill: gray)[Python · MediaPipe · OpenCV]
]

#v(1em)
#line(length: 100%, stroke: 0.5pt)
#v(1em)

= Descripción general

Este proyecto es un sistema de visualización de imágenes controlado por gestos en tiempo real, desarrollado en Python. La señal de la cámara web se procesa fotograma a fotograma mediante la API de tareas de MediaPipe de Google para detectar poses de manos y expresiones faciales. Cuando el usuario mantiene un gesto reconocido durante aproximadamente un segundo, la imagen correspondiente se muestra en pantalla completa. Al presionar *R* se regresa al modo de detección.

El sistema reconoce cuatro gestos:

#table(
  columns: (auto, auto, auto),
  stroke: 0.4pt,
  inset: 7pt,
  fill: (_, row) => if row == 0 { luma(230) } else { white },
  [*Gesto*], [*Cómo realizarlo*], [*Imagen mostrada*],
  [Sonrisa],           [Sonreír de forma natural frente a la cámara],        [images/image1.\*],
  [Ambas palmas abiertas], [Levantar ambas manos abiertas hacia la cámara],  [images/image2.\*],
  [Pulgar arriba],     [Puño con el pulgar extendido hacia arriba],           [images/image3.\*],
  [Señal de paz],      [Índice y dedo medio extendidos en forma de V],        [images/image4.\*],
)

= Estructura del proyecto

```
hci-final/
├── main.py              # bucle principal, interfaz, máquina de estados
├── gestures.py          # funciones de detección de gestos
├── download_models.py   # descarga los modelos de MediaPipe
├── requirements.txt     # dependencias de Python
├── setup.bat            # crea el venv, instala deps y descarga modelos
├── run.bat              # activa el venv e inicia la aplicación
├── models/
│   ├── face_landmarker.task   # modelo de malla facial + blendshapes (~3.6 MB)
│   └── hand_landmarker.task   # modelo de landmarks de mano (~7.6 MB)
└── images/
    ├── image1.*   ← se muestra con Sonrisa
    ├── image2.*   ← se muestra con Ambas palmas abiertas
    ├── image3.*   ← se muestra con Pulgar arriba
    └── image4.*   ← se muestra con Señal de paz
```

= Instalación y ejecución

MediaPipe genera conflictos con varios paquetes instalados globalmente (en particular con versiones antiguas de NumPy), por lo que el proyecto se ejecuta dentro de un entorno virtual aislado.

+ *Instalar Python 3.9 o superior* y verificar que esté en el `PATH` del sistema.
+ *Ejecutar `setup.bat`* — crea `.venv\`, actualiza pip, instala todas las dependencias y descarga los dos archivos de modelos de MediaPipe desde los servidores de Google.
+ *Colocar las imágenes* en la carpeta `images\`, con los nombres `image1` a `image4`. Extensiones soportadas: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
+ *Ejecutar `run.bat`* para iniciar la aplicación.

Si falta algún archivo de imagen, la aplicación muestra una pantalla de marcador de posición con color sólido para que la detección pueda seguir probándose.

= Dependencias

#table(
  columns: (auto, auto, auto),
  stroke: 0.4pt,
  inset: 7pt,
  fill: (_, row) => if row == 0 { luma(230) } else { white },
  [*Paquete*], [*Versión instalada*], [*Propósito*],
  [`mediapipe`],        [0.10.35], [Inferencia de landmarks faciales y de mano],
  [`opencv-python`],    [4.13.0],  [Captura de cámara, lectura de imágenes, dibujo],
  [`numpy`],            [2.4.6],   [Manipulación de buffers de fotogramas],
)

Las tres dependencias están especificadas en `requirements.txt` con restricciones de versión mínima, por lo que versiones más recientes también son aceptadas automáticamente.

= Arquitectura

== Bucle principal (`main.py`)

La aplicación ejecuta un único bucle `while True` controlado por `cv2.waitKey`. La ejecución se ramifica según uno de tres estados:

- *`detecting`* — lee un fotograma de la cámara, ejecuta ambos detectores y verifica si hay un gesto. Al detectar uno por primera vez, transiciona a `confirming`.
- *`confirming`* — cuenta los fotogramas consecutivos en que el mismo gesto está presente. Tras `GESTURE_CONFIRM_FRAMES` (25 fotogramas, ≈1 s a 25 fps) se carga la imagen y el estado pasa a `showing`. Si el gesto desaparece en cualquier fotograma, el contador se reinicia a `detecting`.
- *`showing`* — muestra la imagen cargada hasta que el usuario presiona *R*.

#figure(
  align(center)[
    #box(stroke: 0.5pt, inset: 10pt, radius: 4pt)[
      ```
      detecting ──(gesto detectado)──► confirming
          ▲                                 │
          │    (gesto perdido)              │  (25 fotogramas mantenidos)
          └─────────────────────────────────┤
                                            ▼
                                         showing
                                            │
                                      (R presionado)
                                            │
                                            ▼
                                         detecting
      ```
    ]
  ],
  caption: [Máquina de estados de la aplicación],
)

== Detección de gestos (`gestures.py`)

La detección está dividida por modalidad.

*Expresión facial — sonrisa:* utiliza la salida de blendshapes de MediaPipe. El modelo produce 52 coeficientes de mezcla nombrados (0–1) por cada rostro. La puntuación de sonrisa es el promedio de `mouthSmileLeft` y `mouthSmileRight`. Se usa un umbral de 0.40; los valores por debajo se tratan como expresión neutral.

*Gestos de mano:* se basan en los 21 landmarks normalizados que MediaPipe devuelve por mano (muñeca + 4 articulaciones por dedo). El sistema de coordenadas tiene (0, 0) en la esquina superior izquierda del fotograma, por lo que la punta de un dedo con un valor `y` menor que su articulación PIP está apuntando hacia arriba.

#table(
  columns: (auto, 1fr),
  stroke: 0.4pt,
  inset: 7pt,
  fill: (_, row) => if row == 0 { luma(230) } else { white },
  [*Gesto*], [*Regla de detección*],
  [Pulgar arriba],
    [Punta del pulgar `y` < IP del pulgar `y` < MCP del pulgar `y` (pulgar apunta arriba) _y_ las cuatro puntas de los dedos por debajo de sus articulaciones PIP (dedos cerrados).],
  [Ambas palmas abiertas],
    [Exactamente dos manos detectadas, y en cada una las cuatro puntas de los dedos están por encima de sus articulaciones PIP.],
  [Señal de paz],
    [Las puntas del índice y el dedo medio por encima de sus articulaciones PIP; anular y meñique por debajo de las suyas. La posición del pulgar no se verifica para evitar falsos negativos cuando está recogido o en posición lateral.],
)

Orden de prioridad en `detect_gesture()`:

+ Ambas palmas abiertas (requiere dos manos — el más específico, se verifica primero para evitar colisión con reglas de una sola mano).
+ Pulgar arriba (una mano).
+ Señal de paz (una mano).
+ Sonrisa (rostro).

= Detalles de implementación

*Ventana de confirmación.* Exigir 25 fotogramas consecutivos (~1 s) evita disparos accidentales por poses transitorias, manteniendo al mismo tiempo una respuesta ágil. Si el gesto se interrumpe aunque sea un fotograma, el contador se reinicia. Esto sacrifica algo de robustez a cambio de simplicidad; podría añadirse un búfer de fotogramas de gracia si fuese necesario.

*Fotograma espejado.* El fotograma de la cámara se voltea horizontalmente con `cv2.flip(frame, 1)` antes de procesarlo, de modo que la pantalla funcione como un espejo, lo cual resulta más intuitivo para el usuario. MediaPipe recibe el fotograma ya espejado, por lo que las etiquetas de lateralidad de la mano son relativas a la pantalla, no al cuerpo del usuario.

*Redimensionado de imágenes.* Al cargar una imagen para mostrarla, se redimensiona a la resolución de la cámara web con `cv2.resize` para que las dimensiones de la ventana permanezcan constantes y no haya saltos visuales.

*Blendshapes vs. landmarks para el rostro.* Las primeras versiones calculaban la puntuación de sonrisa a partir de las posiciones brutas de los landmarks (elevación de las comisuras respecto al centro de la boca, normalizada por la distancia entre los ojos). Se reemplazó con blendshapes porque el modelo interno de MediaPipe, compatible con ARKit, produce una puntuación mucho más estable y calibrada, especialmente ante variaciones de ángulo de cabeza e iluminación.

*Eliminación de `mouthFrownLeft/Right`.* Las versiones iniciales incluían un gesto de ceño fruncido usando los blendshapes de ceño. En la práctica, estos coeficientes rara vez superan 0.15 en expresiones naturales, lo que dificulta un disparo fiable sin pedir al usuario que exagere el gesto. Se reemplazó por Ambas palmas abiertas, que es visualmente inequívoco y se detecta de forma consistente.

= Controles

#table(
  columns: (auto, 1fr),
  stroke: 0.4pt,
  inset: 7pt,
  fill: (_, row) => if row == 0 { luma(230) } else { white },
  [*Tecla*], [*Acción*],
  [Q], [Cerrar la aplicación en cualquier momento, desde cualquier estado.],
  [R], [Volver al modo de detección (cancela una confirmación pendiente o cierra la imagen mostrada).],
)

= Limitaciones y posibles extensiones

- *Asunción de un solo usuario.* El detector de rostros está configurado con `num_faces = 1`. En un entorno multi-usuario, solo se seguiría un rostro.
- *Sensibilidad a la iluminación.* La calidad de los landmarks de MediaPipe se degrada con contraluz intenso o poca luz; añadir una verificación de brillo y un aviso al usuario mejoraría la robustez.
- *Ambigüedad entre señal de paz y pulgar arriba.* Al transicionar entre ambos gestos, uno podría interpretarse brevemente como el otro. Añadir un breve período de espera tras disparar un gesto evitaría dobles activaciones.
- *Mapeos configurables.* Los mapeos de gesto a imagen están codificados de forma fija. Un pequeño archivo de configuración JSON haría el proyecto reutilizable sin modificar el código.