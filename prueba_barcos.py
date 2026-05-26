import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque

# 1. Mantener el modelo potente (Medium)
model = YOLO("yolov8m.pt")

# 2. Abrir el video de prueba
video_path = "Prueba_barcos1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: No se pudo abrir el video {video_path}")
    exit()

# Propiedades originales del video
fps = int(cap.get(cv2.CAP_PROP_FPS))
orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# =========================================================================
# CONFIGURACIÓN DE OPTIMIZACIÓN Y ESCALA
# =========================================================================
# Definimos un ancho fijo de procesamiento para acelerar el pipeline y evitar el zoom
ANCHO_PROCESAMIENTO = 960
FACTOR_ESCALA = ANCHO_PROCESAMIENTO / orig_width
ALTO_PROCESAMIENTO = int(orig_height * FACTOR_ESCALA)

# Calibración original (basada en el tamaño original del video)
PIXELS_PER_METER_ORIGINAL = 15.0


# MEJORA: Ajuste automático de la escala para que la velocidad no se altere al reducir el video
PIXELS_PER_METER = PIXELS_PER_METER_ORIGINAL * FACTOR_ESCALA

UMBRAL_MOVIMIENTO_MINIMO = 1.0  # Ajustado a la nueva resolución
VENTANA_SUAVIZADO = 12  # Ventana ligeramente más corta para mayor fluidez
# =========================================================================

# Configurar video de salida con las nuevas dimensiones optimizadas
out = cv2.VideoWriter('resultado_yolo_largo.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps,
                      (ANCHO_PROCESAMIENTO, ALTO_PROCESAMIENTO))

# Configurar la ventana de OpenCV para que sea flexible y no fuerce el tamaño real
cv2.namedWindow("Deteccion Optimizada", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Deteccion Optimizada", ANCHO_PROCESAMIENTO, ALTO_PROCESAMIENTO)

posiciones_previas = {}
historial_velocidades = {}

print(f"Procesando video optimizado a resolución: {ANCHO_PROCESAMIENTO}x{ALTO_PROCESAMIENTO}...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # OPTIMIZACIÓN CRUCIAL: Redimensionar el frame antes de pasarlo al modelo o procesarlo
    frame = cv2.resize(frame, (ANCHO_PROCESAMIENTO, ALTO_PROCESAMIENTO))

    # Ejecutar tracking con el frame ya optimizado (clase 8 = boat)
    results = model.track(frame, persist=True, classes=[8], verbose=False)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box

            # Centroide en la nueva escala optimizada
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            velocidad_instantanea = 0.0

            if track_id in posiciones_previas:
                prev_cx, prev_cy = posiciones_previas[track_id]

                distancia_pixeles = np.sqrt((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2)

                if distancia_pixeles > UMBRAL_MOVIMIENTO_MINIMO:
                    distancia_metros = distancia_pixeles / PIXELS_PER_METER
                    tiempo_segundos = 1.0 / fps
                    velocidad_ms = distancia_metros / tiempo_segundos
                    velocidad_instantanea = velocidad_ms * 3.6  # km/h

            posiciones_previas[track_id] = (cx, cy)

            if track_id not in historial_velocidades:
                historial_velocidades[track_id] = deque(maxlen=VENTANA_SUAVIZADO)

            historial_velocidades[track_id].append(velocidad_instantanea)
            velocidad_suavizada = np.mean(historial_velocidades[track_id])

            # -----------------------------------------------------------------
            # DISEÑO VISUAL MEJORADO (Limpio, sin ID)
            # -----------------------------------------------------------------
            # Caja de delimitación fina para no saturar visualmente
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 127), 2)
            cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

            texto_etiqueta = f"{velocidad_suavizada:.1f} km/h"

            # Fondo del texto adaptado al tamaño de la nueva resolución
            (w_texto, h_texto), _ = cv2.getTextSize(texto_etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(frame, (int(x1), int(y1) - h_texto - 8), (int(x1) + w_texto + 6, int(y1)), (0, 255, 127), -1)

            # Texto limpio en negro
            cv2.putText(frame, texto_etiqueta, (int(x1) + 3, int(y1) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    # Mostrar la ventana (ahora adaptada y sin desbordamiento)
    cv2.imshow("Deteccion Optimizada", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Proceso optimizado finalizado.")