"""
LBLM368 - Derin Öğrenme ve Sınıflandırma Teknikleri
Proje: Gerçek Zamanlı Nesne Tespiti (YOLOv8)

Bu program, bilgisayar kamerasından alınan canlı görüntüler üzerinde
YOLOv8 (CNN tabanlı) modeli kullanarak gerçek zamanlı nesne tespiti yapar.
"""

import cv2
import time
from ultralytics import YOLO


def load_model(model_path: str):
    """
    YOLOv8 modelini yükler.
    COCO veri seti ile önceden eğitilmiş ağırlıklar kullanılır.
    """
    model = YOLO(model_path)
    model.to("cpu")  # GPU olmadığı için bilinçli olarak CPU kullanılıyor
    return model


def initialize_camera(camera_index=0, width=640, height=480):
    """
    Kamerayı başlatır ve çözünürlüğü sabitler.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def calculate_fps(prev_time, alpha, fps_smooth):
    """
    FPS değerini yumuşatarak (smoothing) hesaplar.
    """
    current_time = time.time()
    instant_fps = 1.0 / max(1e-6, current_time - prev_time)
    fps_smooth = (1 - alpha) * fps_smooth + alpha * instant_fps
    return current_time, fps_smooth


def draw_info(frame, fps, conf):
    """
    FPS ve confidence bilgilerini ekrana yazdırır.
    """
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | Confidence >= {conf:.2f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


def main():
    # -------------------- MODEL VE KAMERA --------------------
    model = load_model("yolov8n.pt")
    cap = initialize_camera()

    # -------------------- HİPERPARAMETRELER --------------------
    conf_threshold = 0.50
    iou_threshold = 0.45
    image_size = 640

    # FPS hesaplama için
    prev_time = time.time()
    fps_smooth = 0.0
    alpha = 0.1

    print("Sistem başlatıldı. Çıkmak için 'q' tuşuna basınız.")

    # -------------------- ANA DÖNGÜ --------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Nesne tespiti
        results = model(
            frame,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=image_size,
            verbose=False
        )

        # Sonuçları çiz
        annotated_frame = results[0].plot()

        # FPS hesapla
        prev_time, fps_smooth = calculate_fps(prev_time, alpha, fps_smooth)

        # Bilgi yazıları
        draw_info(annotated_frame, fps_smooth, conf_threshold)

        # Görüntüyü göster
        cv2.imshow("YOLOv8 - Real Time Object Detection", annotated_frame)

        # Klavye kontrolleri
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('+'):
            conf_threshold = min(0.95, conf_threshold + 0.05)
        elif key == ord('-'):
            conf_threshold = max(0.05, conf_threshold - 0.05)

    # -------------------- TEMİZ KAPANIŞ --------------------
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
