import os, sys, time, multiprocessing as mp
os.environ["WANDB_DISABLED"] = "true"

def main():
    from ultralytics import YOLO
    data, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    m = YOLO("pretrained_weights/train_source_only_cityscapes/weights/best.pt")
    t = time.time()
    m.train(data=data, cfg="ultralytics/yolo/cfg/default_nostop.yaml",
            cfg_t="ultralytics/yolo/cfg/default_teacher_nostop.yaml",
            seed=seed, project="runs_fat", name=name, exist_ok=False)
    print(f"TRAIN_HOURS {(time.time() - t) / 3600:.2f}", flush=True)

if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    main()
