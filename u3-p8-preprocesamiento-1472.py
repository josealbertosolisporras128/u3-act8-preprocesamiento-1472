import cv2
import numpy as np
import math
print("jose solis nc 1472")
# Ruta de la imagen proporcionada
ruta_imagen = 'bosque.jpeg'

# ==========================================
# 1. CARGA DE IMÁGENES Y DIMENSIONES
# ==========================================
img = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

if img is None:
    raise FileNotFoundError(f"No se pudo encontrar o abrir la imagen: {ruta_imagen}")

print("Tipo de dato:", type(img))
print("Dimensiones (alto, ancho, canales):", img.shape)

cv2.imshow('1. Imagen Original', img)
cv2.waitKey(0)

# ==========================================
# 2. AISLAR LOS 3 CANALES (AZUL, VERDE, ROJO)
# ==========================================
# Canal Azul (B) - Anulamos Verde (1) y Rojo (2)
img_azul = img.copy()
img_azul[:, :, 1] = 0
img_azul[:, :, 2] = 0
cv2.imshow('2a. Canal Azul', img_azul)
cv2.waitKey(0)

# Canal Verde (G) - Anulamos Azul (0) y Rojo (2)
img_verde = img.copy()
img_verde[:, :, 0] = 0
img_verde[:, :, 2] = 0
cv2.imshow('2b. Canal Verde', img_verde)
cv2.waitKey(0)

# Canal Rojo (R) - Anulamos Azul (0) y Verde (1)
img_rojo = img.copy()
img_rojo[:, :, 0] = 0
img_rojo[:, :, 1] = 0
cv2.imshow('2c. Canal Rojo', img_rojo)
cv2.waitKey(0)

# ==========================================
# 3. VERSIÓN EN ESCALA DE GRISES
# ==========================================
img_gray = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)

cv2.imshow('3. Escala de Grises', img_gray)
cv2.waitKey(0)

# ==========================================
# 4. DETECCIÓN DE ROSTRO (SOLO CARA)
# ==========================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

face_orig = img.copy()
img_rostro = img.copy()

rows, cols = img.shape[:2]
x, y, w, h = 50, 50, min(200, cols - 100), min(200, rows - 100)
# Ángulo por defecto (45 grados) para que se note la rotación en el bosque
angle = 45.0

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_rostro, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imshow('4. Deteccion de Rostro', img_rostro)
cv2.waitKey(0)

# ==========================================
# 5. DETECCIÓN DE ROSTRO + OJOS
# ==========================================
img_rostro_ojos = img_rostro.copy()

if len(faces_detected) > 0:
    roi_gray = img_gray[y:y+h, x:x+w]
    eyes = eyes_cascade.detectMultiScale(roi_gray)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_rostro_ojos, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

    if len(eyes) >= 2:
        eyes = sorted(eyes, key=lambda e: e[0])
        eye_1_center = (eyes[0][0] + eyes[0][2] // 2, eyes[0][1] + eyes[0][3] // 2)
        eye_2_center = (eyes[1][0] + eyes[1][2] // 2, eyes[1][1] + eyes[1][3] // 2)

        delta_x = eye_2_center[0] - eye_1_center[0]
        delta_y = eye_2_center[1] - eye_1_center[1]
        angle = math.degrees(math.atan2(delta_y, delta_x))

cv2.imshow('5. Deteccion de Rostro y Ojos', img_rostro_ojos)
cv2.waitKey(0)

# ==========================================
# 6. ENDEREZAR (ROTAR) Y RECORTAR IMAGEN
# ==========================================
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
img_rotated = cv2.warpAffine(face_orig, M, (cols, rows))

cv2.imshow('6a. Imagen Rotada', img_rotated)
cv2.waitKey(0)

# Recorte con padding (p)
p = 10
y1 = max(0, y - p + 1)
y2 = min(rows, y + h + p)
x1 = max(0, x - p + 1)
x2 = min(cols, x + w + p)

img_cropped = img_rotated[y1:y2, x1:x2]
cv2.imwrite('crop.jpg', img_cropped)

cv2.imshow('6b. Imagen Recortada (crop.jpg)', img_cropped)
cv2.waitKey(0)

# ==========================================
# 7. REDIMENSIONAMIENTO DE IMÁGENES
# ==========================================
width, height = 300, 300
img_resized = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)

cv2.imshow('7. Imagen Redimensionada (300x300)', img_resized)
cv2.waitKey(0)

# ==========================================
# 8. NORMALIZACIÓN
# ==========================================
norm_img = np.zeros((300, 300))
norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)

cv2.imshow('8. Imagen Normalizada', norm_img)
cv2.waitKey(0)

cv2.destroyAllWindows()

print("jose solis nc 1472")