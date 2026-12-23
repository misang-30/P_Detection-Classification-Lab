import argparse
import time
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="YOLO video detection and FPS measurement")
    p.add_argument("--source", required=True)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--show", action="store_true")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()
    model = YOLO(args.model)
    t0, n, total, maximum = time.perf_counter(), 0, 0, 0
    for result in model.predict(source=args.source, stream=True, conf=args.conf, imgsz=args.imgsz,
                                device=args.device, verbose=False, show=args.show, save=not args.no_save,
                                project=str(Path(__file__).resolve().parents[2] / "results/generated/yolo"), name="video"):
        n += 1
        count = sum(model.names[int(b.cls.item())] == "person" for b in result.boxes)
        total += count
        maximum = max(maximum, count)
        print(f"frame {n:4d}: person {count}")
    elapsed = time.perf_counter() - t0
    if n:
        print(f"Frames: {n}, FPS: {n / elapsed:.1f}, total person detections: {total}, mean/frame: {total / n:.2f}, max/frame: {maximum}")
    else:
        print("No frames processed.")
