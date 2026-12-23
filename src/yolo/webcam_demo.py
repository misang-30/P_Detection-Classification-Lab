import argparse
import cv2
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Real-time webcam detection")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = model(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)
            cv2.imshow("YOLO webcam (press q to quit)", results[0].plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
