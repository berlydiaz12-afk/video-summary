# preproc_variants — variantes de control del resumen

Genera, para cada video, **el mismo número de miniclips N_V que el resumen** (`seleccion.miniclips` de `meta/<id>.json`), pero con posiciones elegidas sin criterio:

- `uniforme`: N_V ventanas centradas en N_V tramos iguales del video.
- `aleatorio`: N_V ventanas al azar, sin solaparse si caben, con una semilla por video (SHA-256 de `"<semilla>:<id>"`).

Se usa el video completo decodificado a 25 fps (índices 0 … T−1, T = `cuadros.paso1`), sin filtrado, TransNet ni pHash. Cada miniclip tiene 32 cuadros con r = 2 (L = 64). Con 32 ≤ T < 64 se usa r = 1, y con T < 32 el respaldo del resumen (`preproc.selection.uniform_indices`).

La extracción es la del resumen (`preproc.pipeline.iter_miniclip_frames`). El formato de salida también: 224 × 224, H.264 yuv420p (BT.601), con el crf y el preset de `config.yaml`, 25 / r fps de reproducción y un mp4 por miniclip. Antes de empezar se comprueba que ese formato coincide con el `salida.formato` de los metas del resumen.

La codificación es distinta en un punto (`encoding.StreamClipWriter`). El resumen lanzaba un ffmpeg por miniclip, y arrancar el proceso más inicializar x264 costaba más que codificar los 32 cuadros. Aquí cada video y variante usa **un solo** ffmpeg:

- recibe los miniclips seguidos y fuerza un IDR cada 32 cuadros, así que cada miniclip es una GOP cerrada e independiente;
- el muxer `segment` corta en esos IDR y escribe `<id>_000.mp4`, `<id>_001.mp4`…;
- x264 usa 1 hilo (`--encoder-threads`), porque el paralelismo lo dan los trabajadores;
- un hilo aparte alimenta al codificador mientras se sigue decodificando.

Al cerrar se comprueba en cada mp4 (caja `stsz`) que tiene exactamente 32 cuadros. Los archivos no son idénticos bit a bit a los de un ffmpeg por miniclip, porque el estado interno de x264 continúa entre miniclips, pero la configuración y la calidad (crf) son las mismas. El meta lo registra en `codificacion`.

## Requisitos

Instala el paquete `preproc` desde `preprocesamiento/` con `pip install -e preprocesamiento`; incluye `preproc_variants`. Necesita ffmpeg con libx264. No requiere TransNet ni GPU.

## Generar las dos variantes en los dos conjuntos

`--videos` es la misma carpeta que se pasó como `--input` al resumen: se une con el campo `ruta` de cada meta.

```bash
python -m preproc_variants generate --dataset pornographic2k --variant ambas \
    --summary resumen/pornographic2k --videos /content/pornography2k \
    --output variantes --config config.yaml --seed 2026

python -m preproc_variants generate --dataset ldsp --variant ambas \
    --summary resumen/ldsp --videos /content/lspd \
    --output variantes --config config.yaml --seed 2026
```

Por defecto hay un trabajador por núcleo (`--workers`). Cada uno tiene el decodificador con `núcleos // workers` hilos, salvo que `ffmpeg.threads` lo fije, y un codificador x264 de 1 hilo por variante. La parte cara es el decodificador; los codificadores de 224 × 224 suman alrededor de un tercio más. Con un trabajador por núcleo la CPU queda llena.

El tiempo total lo marca la decodificación: hay que decodificar unas 410 h de video completo (269 h de ldsp y 141 h de pornographic2k), sin ninguna GPU. En una CPU de 2 núcleos puede pasar de un día aunque la codificación ya no pese. Un entorno con más núcleos reduce el tiempo casi en proporción: por ejemplo, Colab con más RAM (8 núcleos) o un entorno con GPU usado solo por sus núcleos de CPU.

Con `--variant ambas`, cada video se decodifica **una sola vez**: los miniclips de las dos variantes se extraen en la misma pasada de ffmpeg y cada uno se codifica en la carpeta de su variante. La decodificación del video completo es lo más caro, así que conviene generar siempre las dos variantes juntas.

`generate` se puede reanudar: si un video ya tiene su meta con el mismo `config_hash`, N_V correcto y todos sus mp4, se omite. Con `--force` se regenera. La versión 0.2.0 cambió la codificación y con ella el `config_hash`, así que los videos generados con la 0.1.0 se vuelven a generar; si mezclaran las dos codificaciones, la comparación con el resumen quedaría menos limpia. Al terminar cada variante se ejecuta la verificación.

## Solo verificar

```bash
python -m preproc_variants verify --dataset pornographic2k --variant ambas \
    --summary resumen/pornographic2k --output variantes --config config.yaml --seed 2026
python -m preproc_variants verify --dataset ldsp --variant ambas \
    --summary resumen/ldsp --output variantes --config config.yaml --seed 2026
```

La verificación sale con código 1 si falla alguna de estas comprobaciones:

1. N_V de cada video igual al del resumen.
2. 32 índices por miniclip en `[0, T)`, con paso r constante (salvo el respaldo).
3. Los N_V mp4 de cada video están en disco.
4. El total de miniclips del conjunto es igual al del resumen.
5. Los totales por clase son iguales a los del resumen.
6. Al recalcular las posiciones con la misma semilla se obtiene el meta guardado.

Los totales de referencia se calculan desde los metas del resumen, no se escriben en el código.

## Salida

```
variantes/<conjunto>/<variante>/
    meta/<id>.json                               # mismo esquema que el resumen + variante, semilla,
                                                 # solapamiento, nv_resumen, meta_resumen, codificacion
    miniclips/<id>/<id>_<orden:03d>.mp4
    estadisticas_<conjunto>_<variante>.json
    comparacion_nv_<conjunto>_<variante>.csv     # id, conjunto, clase, T, nv_resumen, nv_variante,
                                                 # coincide, r, solapamiento, respaldo
    errores_<conjunto>_<variante>.log
    logs/
```

Las salidas del resumen solo se leen; nunca se modifican.
