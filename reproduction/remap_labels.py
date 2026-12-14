import os, glob, shutil

# old_id -> new_id
MAP = {0:5, 1:6, 2:3, 3:8, 4:1, 5:7, 6:4, 7:2}

def remap_dir(src_dir, dst_dir):
    files = glob.glob(os.path.join(src_dir, "*.txt"))
    print(f"Remapping {len(files)} files: {src_dir} -> {dst_dir}")
    for src in files:
        fname = os.path.basename(src)
        dst = os.path.join(dst_dir, fname)
        with open(src, "r") as f_in, open(dst, "w") as f_out:
            for line in f_in:
                parts = line.strip().split()
                if not parts:
                    continue
                old_id = int(parts[0])
                new_id = MAP[old_id]
                f_out.write(" ".join([str(new_id)] + parts[1:]) + "\n")
    print(f"Done: {len(files)} files written to {dst_dir}")

remap_dir(
    "/home/daljit/datasets/cityscapes_yolo/cityscapes_yolo/labels/train",
    "/home/daljit/FA_Teather/datasets/Cityscapes/labels/Normal_train"
)
remap_dir(
    "/home/daljit/datasets/foggy_cs_yolo/foggy_cs_yolo/labels/val",
    "/home/daljit/FA_Teather/datasets/Cityscapes/labels/Foggy_val"
)
