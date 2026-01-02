"""
python det.py --weights D:\workspace\Term_7\Tasarim\yolov5\uav_multi_class\exp2\weights\best.pt --source D:\workspace\Term_7\Tasarim\Visdrone_uav0000009_03358_v.mp4 --conf-thres 0.3 --mot-output-dir D:/workspace/Term_7/Tasarim/BoT-SORT/BoT-SORT/data/MySeq01/det --save-name det.txt
"""
# inference_to_mot_det.py
import argparse
import os
import cv2
import torch
from pathlib import Path

# YOLOv5 deposundan gerekli modüllerin içe aktarılması
# Bu script'in, YOLOv5 deposunun kök dizininde veya
# o depoya gerekli yolların ayarlandığı bir ortamda çalışması GEREKİR.
# Eğer bu bir sorunsa, yolov5'i direkt pip ile kurup, gerekli fonksiyonları elle yazmak gerekebilir.
try:
    from models.common import DetectMultiBackend
    from utils.general import non_max_suppression, scale_boxes, check_img_size
    from utils.dataloaders import LoadImages, LoadStreams
    from utils.torch_utils import select_device
except ImportError:
    print("YOLOv5 modülleri bulunamadı. Lütfen bu script'i YOLOv5 deposunun kök dizininde çalıştırın VEYA gerekli modülleri projenize kopyalayın.")
    exit()

# --- Argümanları Tanımlama ---
def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='yolov5s.pt', help='model path(s)')
    parser.add_argument('--source', type=str, default='data/images', help='file/dir/URL/glob, 0 for webcam')
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IOU threshold')
    parser.add_argument('--max-det', type=int, default=1000, help='maximum detections per image')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--mot-output-dir', type=str, default='mot_detections/MySeq', help='Directory to save MOT detection file (.txt)')
    parser.add_argument('--save-name', type=str, default='det.txt', help='Name of the output detection file')
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    return opt

# --- Ana Çıkarım (Inference) Fonksiyonu ---
@torch.no_grad()
def run(opt):
    weights, source, imgsz, conf_thres, iou_thres, device_str, mot_output_dir, save_name = \
        opt.weights, opt.source, opt.imgsz, opt.conf_thres, opt.iou_thres, opt.device, opt.mot_output_dir, opt.save_name
    
    # Çıktı klasörünü hazırlama
    save_dir = Path(mot_output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    det_file_path = save_dir / save_name

    # Cihazı seçme
    device = select_device(device_str)

    # Modeli yükleme
    model = DetectMultiBackend(weights, device=device, fp16=False)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)  # Görüntü boyutunu kontrol et
    
    # Veri yükleyiciyi başlatma
    dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt)
    bs = 1  # Toplu iş boyutu (batch size)
    
    # Modeli ilk çalıştırma (jit, vb. için)
    model.warmup(imgsz=(1, 3, *imgsz))

    # --- Başlatma ---
    frame_count = 0
    total_detections = 0
    
    print(f"Tespitler '{det_file_path}' dosyasına kaydediliyor...")

    with open(det_file_path, 'w') as f:
        for path, im, im0s, vid_cap, s in dataset:
            frame_count += 1
            im = torch.from_numpy(im).to(device).float()
            im /= 255  # 0 - 255'ten 0.0 - 1.0'a normalleştirme
            if len(im.shape) == 3:
                im = im[None]  # toplu boyut (batch dimension) ekle

            # Çıkarım (Inference)
            pred = model(im)

            # NMS (Non-Max Suppression) uygulama
            pred = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False, max_det=opt.max_det)

            # Tespitleri İşleme
            for det in pred:  # Her görüntü için
                if len(det):
                    # Orijinal görüntü boyutlarına ölçeklendirme
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0s.shape).round()
                    
                    # --- MOT Formatına Kaydetme ---
                    # Format: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>
                    # ID (ikinci sütun) takip aşamasında atanacağı için -1 kullanılır.
                    # Son 3 sütun (-1) varsayılan değerlerdir.
                    
                    for *xyxy, conf, cls in det:
                        # xyxy formatından MOT formatına (x_tl, y_tl, w, h) dönüşüm
                        x_tl = int(xyxy[0])
                        y_tl = int(xyxy[1])
                        w = int(xyxy[2] - xyxy[0])
                        h = int(xyxy[3] - xyxy[1])
                        score = float(conf)
                        
                        # Sadece belirli bir sınıfı takip etmek isterseniz (opsiyonel)
                        # if int(cls) == 0: # Sadece sınıf 0 (örneğin insan)
                        
                        line = f"{frame_count},-1,{x_tl},{y_tl},{w},{h},{score},-1,-1,-1\n"
                        f.write(line)
                        total_detections += 1
                        
            print(f"Kare {frame_count}: {len(det)} tespit kaydedildi.", end='\r')
            
    print(f"\n--- BİTTİ ---")
    print(f"Toplam {frame_count} karede {total_detections} tespit kaydedildi.")
    print(f"Çıktı Dosyası: {det_file_path}")


if __name__ == '__main__':
    opt = parse_opt()
    run(opt)