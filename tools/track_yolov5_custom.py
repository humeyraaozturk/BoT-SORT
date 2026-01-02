import sys
import os
import time
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# --- Gerekli Modüller ve Timer ---
# Timer için BoT-SORT'un kendi utility'sini kullanıyoruz
try:
    from tracker.tracking_utils.timer import Timer 
except ImportError:
    # Eğer bu modül bulunamazsa, basit bir zamanlayıcı tanımlayalım
    class Timer:
        def __init__(self): self.t0 = time.time(); self.total_time = 0; self.average_time = 0; self.calls = 0
        def tic(self): self.t0 = time.time()
        def toc(self): 
            t1 = time.time() - self.t0; self.total_time += t1; self.calls += 1
            self.average_time = self.total_time / self.calls
            return t1

# Global Timer nesnelerini tanımlama
trackerTimer = Timer()
timer = Timer()

# --- Gerekli Klasörleri Path'e Ekle ---
sys.path.insert(0, os.path.join(os.getcwd(), "yolov5"))

# --- YOLOv5 Modülleri ---
from yolov5.utils.general import non_max_suppression, scale_boxes, check_img_size
from yolov5.utils.torch_utils import select_device
from yolov5.utils.dataloaders import letterbox

# --- BoT-SORT Modülleri ---
try:
    from tracker.mc_bot_sort import BoTSORT # Ana BoT-SORT Tracker
    from fast_reid.fast_reid_interfece import FastReIDInterface # ReID Modülü
    from yolox.utils.visualize import plot_tracking # Görselleştirme
except ImportError as e:
    print(f"BoT-SORT Modül Hatası: {e}")
    exit()

# ------------------ 1️⃣ BoT-SORT argümanları ------------------
class Args:
    # Tracker Parametreleri
    track_high_thresh = 0.3
    track_low_thresh = 0.05
    track_buffer = 30
    match_thresh = 0.8
    new_track_thresh = 0.4
    
    # ReID Parametreleri
    with_reid = True
    fuse_score = True
    fast_reid_config = 'fast_reid/configs/MOT17/sbs_S50.yml' 
    fast_reid_weights = 'pretrained/mot17_sbs_S50.pth'
    
    proximity_thresh = 0.5 
    appearance_thresh = 0.25 
    
    cmc_method = 'orb'
    
    name = 'yolov5_bot_sort'
    ablation = False
    
    # Yeni Eklenenler (FP16/Warmup İçin)
    fp16 = True # <-- Yarı hassasiyeti etkinleştir
    
    # Diğer gerekli argümanlar
    frame_rate = 30
    device = 'cuda:0' 
    mot20 = False

args = Args()

# ------------------ 2️⃣ Modeli ve ReID'yi yükle ------------------
device = select_device('0')  # GPU varsa GPU'yu, yoksa CPU'yu seç
print(f"Using device: {device}")

# FP16 ayarı: CPU'da desteklenmez
half = args.fp16 and device.type != 'cpu'

# BoT-SORT Tracker'ı Başlatma
tracker = BoTSORT(args, frame_rate=args.frame_rate)

model_path = "D:\\workspace\\Term_7\\Tasarim\\models\\best_yolov5.pt" 
try:
    model = torch.hub.load('./yolov5', 'custom', path=model_path, device=device, source="local")
except Exception as e:
    print(f"❌ YOLOv5 Modeli Yüklenirken Hata Oluştu: {e}")
    exit()

# Model ayarları
if half:
    model.half() # <-- FP16 Uygulama
    print("✨ Model FP16 (Yarı Hassasiyet) modunda başlatıldı.")

# Model Warmup (Isıtma)
imgsz = 640
stride = 32 # YOLOv5'in varsayılan stride değeri
imgsz = check_img_size(imgsz, s=stride)

if device.type != 'cpu':
    # Tek bir boş tensörle çalıştırma
    model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))
    print(f"🔥 Model Warmup tamamlandı ({imgsz}x{imgsz}).")


# ------------------ 3️⃣ Video kaynağı ------------------
video_path = "D:\\workspace\\Term_7\\Tasarim\\videos\\2022_Oturum1_Part1.mp4" 
cap = cv2.VideoCapture(video_path)

# ------------------ 4️⃣ Kayıt başlatma ve Timer ayarları ------------------
frame_id = 0
prev_time = time.time()
mot_results = [] # Tüm takip sonuçlarını MOT formatında tutacak liste

# Video kaydedici ayarları
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
os.makedirs("runs/tracks_botsort", exist_ok=True)
save_path = os.path.join("runs/tracks_botsort", Path(video_path).name)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#out = cv2.VideoWriter(save_path, fourcc, fps_video, (frame_width, frame_height))
print(f"💾 Takip videosu: {save_path}")

# ------------------ 5️⃣ Frame döngüsü ------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("🎬 Video bitti veya okunamadı.")
        break

    frame_id += 1
    timer.tic() # <-- Toplam zamanlayıcıyı başlat

    # YOLO giriş boyutu (640x640)
    img = letterbox(frame, 640, stride=stride, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    
    # Tensor'a dönüştürme ve normalizasyon
    img = torch.from_numpy(img).to(device)
    img = img.half() if half else img.float() # <-- FP16'ya dönüştürme
    img /= 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # ------------------ 6️⃣ Tahmin ------------------
    preds = model(img)
    preds = non_max_suppression(preds, conf_thres=0.6, iou_thres=0.2) 

    # ------------------ 7️⃣ Takip (BoT-SORT) ------------------
    result_frame = frame.copy()
    
    for pred in preds:
        if pred is not None and len(pred):
            pred[:, :4] = scale_boxes(img.shape[2:], pred[:, :4], frame.shape).round()
            detections = pred[:, [0, 1, 2, 3, 4, 5]].cpu().numpy()
            
            trackerTimer.tic() # <-- Tracker zamanlayıcısını başlat
            online_targets = tracker.update(detections, frame) 
            trackerTimer.toc() # <-- Tracker zamanlayıcısını durdur
            
            online_tlwhs, online_ids = [], []

            for t in online_targets:
                tlwh = t.tlwh  # x, y, w, h
                tid = t.track_id
                
                # Sadece geçerli kutuları al
                if tlwh[2] * tlwh[3] > 0:
                    online_tlwhs.append(tlwh)
                    online_ids.append(tid)

                    # MOT Kayıt Formatı: {frame},{id},{x1},{y1},{w},{h},{s},-1,-1,-1
                    x, y, w, h = tlwh
                    score = t.score 
                    
                    # Yuvarlama ve formatlama (Resmi track.py'nin kullandığı format)
                    mot_results.append(
                        f"{frame_id},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{score:.2f},-1,-1,-1\n"
                    )

            safe_fps = 1.0 / timer.average_time if timer.average_time > 0 else 1.0
            result_frame = plot_tracking(frame, online_tlwhs, online_ids, frame_id=frame_id, fps=safe_fps)
        
        else:
            online_targets = tracker.update(np.empty((0, 6)), frame) 
            result_frame = frame
    
    timer.toc() # <-- Toplam zamanlayıcıyı durdur
            
    # 🎞️ Frame’i kaydet ve göster
    #out.write(result_frame)
    display_frame = cv2.resize(result_frame, (1280, 720)) 
    cv2.imshow("YOLOv5 + BoT-SORT", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 Kullanıcı tarafından durduruldu.")
        break

cap.release()
#out.release() # <-- Video kaydediciyi serbest bırak
cv2.destroyAllWindows()
print("✅ Takip tamamlandı.")

# ------------------ Sonuçları Kaydetme ve FPS Raporu ------------------

# 1. MOT Sonuçlarını Dosyaya Kaydetme
res_file = os.path.join("runs/tracks_botsort", "botsort_predictions.txt")
if mot_results:
    with open(res_file, 'w') as f:
        f.writelines(mot_results)
    print(f"✅ Tahminler MOT formatında kaydedildi: {res_file}")
else:
    print("❌ Hiçbir takip sonucu kaydedilmedi.")

# 2. Performans Raporu
print("--- Performans Raporu ---")
print(f"TOTAL TIME (Detector + Tracker): {timer.total_time:.3f}s, FPS: {1.0 / timer.average_time:.2f}")
print(f"TOTAL TIME (Tracker only): {trackerTimer.total_time:.3f}s, FPS: {1.0 / trackerTimer.average_time:.2f}")
"""
--- Performans Raporu ---
TOTAL TIME (Detector + Tracker): 585.980s, FPS: 0.67
TOTAL TIME (Tracker only): 561.002s, FPS: 0.70
"""