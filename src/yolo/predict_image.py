import argparse
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="YOLO image detection")
    p.add_argument("--source", required=True)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    args = p.parse_args()
    model = YOLO(args.model)
    results = model(args.source, device=args.device, imgsz=args.imgsz, conf=args.conf,
                    save=True, project=str(Path(__file__).resolve().parents[2] / "results/generated/yolo"), name="image")
    for result in results:
        for box in result.boxes:
            cls = model.names[int(box.cls.item())]
            conf = box.conf.item()
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            print(f"{cls:12s} conf={conf:.2f} box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
