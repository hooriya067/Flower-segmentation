import os
import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import shutil
from tkinter import ttk, scrolledtext
import pipeline
from PIL import Image, ImageTk

# === Clear all exisitng images from inside the given output directory ===
def clear_output_folder(folder_path):
    """Delete everything inside the output directory."""
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path, exist_ok=True)

# === Define dataset paths ===
DATASET1_INPUT = "./Datasets/Dataset_1/input_images/"
DATASET1_OUTPUT = "../Output/output-dataset1/"
DATASET2_INPUT = "./Datasets/Dataset_2/input_images/"
DATASET2_OUTPUT = "../Output/output-dataset2/"
DATASET1_GT = "./Datasets/Dataset_1/ground_truths"
DATASET2_GT = "./Datasets/Dataset_2/ground_truths/"

# === Main GUI Runner ===
def run_gui():

    # === Threading wrapper for smooth GUI operation ===
    def threaded(fn):
        threading.Thread(target=fn).start()

    # === Folder chooser dialog ===
    def choose_folder(var):
        folder = filedialog.askdirectory()
        if folder:
            var.set(folder)

    # === Open output folder for Dataset 1 ===
    def open_output_folder_dataset1():
        if os.path.exists(DATASET1_OUTPUT):
            os.startfile(os.path.abspath(DATASET1_OUTPUT))
        else:
            messagebox.showerror("Error", "Dataset 1 output folder not found.")

    # === Open output folder for Dataset 2 ===
    def open_output_folder_dataset2():
        if os.path.exists(DATASET2_OUTPUT):
            os.startfile(os.path.abspath(DATASET2_OUTPUT))
        else:
            messagebox.showerror("Error", "Dataset 2 output folder not found.")

    # === Display segmentation outputs with IoU scores in tabs ===
    def display_output_tabs(output_dir, iou_scores):
        tab_win = tk.Toplevel()
        tab_win.title("Segmentation Outputs")
        tab_win.configure(bg="black")
        notebook = ttk.Notebook(tab_win)
        notebook.pack(fill='both', expand=True)

        # Loop through categories: easy, medium, hard
        for category in ["easy", "medium", "hard"]:
            cat_path = os.path.join(output_dir, category)
            if not os.path.exists(cat_path):
                continue
            for folder in sorted(os.listdir(cat_path)):
                full_path = os.path.join(cat_path, folder)
                if not os.path.isdir(full_path):
                    continue

                tab = ttk.Frame(notebook)
                notebook.add(tab, text=folder)

                canvas = tk.Canvas(tab)
                x_scroll = ttk.Scrollbar(tab, orient="horizontal", command=canvas.xview)
                y_scroll = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
                scrollable_frame = ttk.Frame(canvas)

                scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
                canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
                canvas.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)

                canvas.pack(side="left", fill="both", expand=True)
                y_scroll.pack(side="right", fill="y")
                x_scroll.pack(side="bottom", fill="x")

                # Display all step images
                descriptions = ["1_original", "2_bilateral_filtered", "3_grayscale", "4_median_filtered",
                                "5_kmeans_mask", "6_watershed_mask", "7_final_mask", "8_segmented"]
                row = 0
                col = 0
                for i, desc in enumerate(descriptions):
                    img_path = os.path.join(full_path, f"{desc}.png")
                    if not os.path.exists(img_path):
                        img_path = img_path.replace(".png", ".jpg")
                    if os.path.exists(img_path):
                        img = Image.open(img_path)
                        img.thumbnail((250, 250))
                        img_tk = ImageTk.PhotoImage(img)
                        frame = ttk.Frame(scrollable_frame)
                        frame.grid(row=row, column=col, padx=10, pady=10)
                        ttk.Label(frame, text=desc.replace("_", " ").title()).pack()
                        label = tk.Label(frame, image=img_tk)
                        label.image = img_tk
                        label.pack()

                        col += 1
                        if col >= 4:
                            col = 0
                            row += 1

                # Display IoU score
                iou_text = iou_scores.get(folder, "IoU not calculated")
                ttk.Label(scrollable_frame, text=f"IoU: {iou_text}", font=("Helvetica", 10, "italic")).grid(
                    row=row + 1, column=0, columnspan=3, pady=10
                )

    # === Run processing for selected dataset ===
    def run_process(in_var, out_var, gt_var, nested=False):
        inp, out = in_var.get(), out_var.get()
        gt_root = gt_var.get()

        if not inp or not out:
            messagebox.showerror("Missing paths", "Select both input and output folders")
            return

        try:
            files = []
            if nested:
                for cat in ["easy", "medium", "hard"]:
                    cat_path = os.path.join(inp, cat)
                    files += [(cat, f) for f in os.listdir(cat_path) if f.lower().endswith((".jpg", ".png"))]
            else:
                files = [(None, f) for f in os.listdir(inp) if f.lower().endswith((".jpg", ".png"))]

            total = len(files)
            count = 0

            def process():
                nonlocal count
                iou_scores = {}
                clear_output_folder(out)


                for cat, filename in files:
                    input_dir = os.path.join(inp, cat) if cat else inp
                    output_dir = os.path.join(out, cat) if cat else out
                    gt_root = DATASET1_GT if nested else DATASET2_GT

                    # Process image and compute IoU
                    iou = pipeline.process_single_image(filename, input_dir, out, gt_root, cat)

                    if iou is not None:
                        base = os.path.splitext(filename)[0].split('_')[-1]
                        folder_name = f"{cat}_{base}" if cat else base
                        iou_scores[folder_name] = f"{iou:.4f}"

                    count += 1
                    percent = (count / total) * 100
                    progress.set(percent)
                    update_log(f"{count}/{total} done ({percent:.1f}%) — {filename}")

                # After processing all
                mean_iou = pipeline.compute_mean_iou(list(map(float, iou_scores.values())))
                if mean_iou is not None:
                    update_log(f"\n📊 Mean IoU across dataset: {mean_iou:.4f}")
                else:
                    update_log(f"\n⚠️ No IoUs calculated.")

                messagebox.showinfo("Done", f"{count}/{total} images processed.")
                if nested:
                    display_output_tabs(out, iou_scores)

            threaded(process)

        except Exception as e:
            messagebox.showerror("Error", str(e))

    # === Update live log ===
    def update_log(message):
        log.insert(tk.END, message + "\n")
        log.see(tk.END)
        win.update_idletasks()

    # === Run Dataset 1 (nested folders) ===
    def run_dataset_1():
        input_var = tk.StringVar(value=DATASET1_INPUT)
        output_var = tk.StringVar(value=DATASET1_OUTPUT)
        gt_var = tk.StringVar(value=DATASET1_GT)
        run_process(input_var, output_var, gt_var, nested=True)

    # === Run Dataset 2 (flat folder) ===
    def run_dataset_2():
        input_var = tk.StringVar(value=DATASET2_INPUT)
        output_var = tk.StringVar(value=DATASET2_OUTPUT)
        gt_var = tk.StringVar(value=DATASET2_GT)
        run_process(input_var, output_var, gt_var, nested=False)

    # === Initialize Main Window ===
    win = tk.Tk()
    win.title("Flower Segmentation GUI")
    win.geometry("1000x720")
    win.configure(bg="black")

    # === Progress Bar ===
    progress = tk.DoubleVar()
    progress_bar = ttk.Progressbar(win, variable=progress, maximum=100)
    progress_bar.pack(fill="x", padx=20, pady=10)

    # === Log Window ===
    log = tk.Text(win, height=8, bg="#222222", fg="white")
    log.pack(fill="both", padx=20, pady=10)

    # === Title Label ===
    title = tk.Label(win, text="🌼 Flower Segmentation Panel", font=("Helvetica", 18, "bold"), fg="white", bg="black")
    title.pack(pady=20)

    # === Action Buttons ===
    button_style = {
        "width": 30,
        "height": 2,
        "bg": "#3399ff",
        "fg": "white",
        "activebackground": "#66ccff",
        "font": ("Helvetica", 10, "bold")
    }

    tk.Button(win, text="▶ Run Dataset 1", command=run_dataset_1, **button_style).pack(pady=10)
    tk.Button(win, text="▶ Run Dataset 2", command=run_dataset_2, **button_style).pack(pady=10)
    tk.Button(win, text="📂 Open Dataset 1 Output Folder", command=open_output_folder_dataset1, **button_style).pack(pady=5)
    tk.Button(win, text="📂 Open Dataset 2 Output Folder", command=open_output_folder_dataset2, **button_style).pack(pady=5)

    win.mainloop()

# === Run GUI if executed as script ===
if __name__ == "__main__":
    run_gui()
