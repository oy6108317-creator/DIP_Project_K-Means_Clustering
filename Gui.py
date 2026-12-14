import os
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from sklearn.cluster import KMeans

cached_data = {}


def apply_hist_eq(bgr_img, is_grayscale):
    if is_grayscale:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l, a, b_ch = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((cv2.equalizeHist(l), a, b_ch)), cv2.COLOR_LAB2RGB)


def show_image(label, img_array):
    pil_img = Image.fromarray(img_array)
    pil_img.thumbnail((240, 220))
    tk_img = ImageTk.PhotoImage(pil_img)
    label.image = tk_img
    label.config(image=tk_img, text="")


def choose_image():
    path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")],
    )
    if not path:
        return

    img = cv2.imread(path)
    if img is None:
        messagebox.showerror("Error", "Make sure the image or folder path does not contain invalid characters.")
        return

    denoised_img = cv2.GaussianBlur(img, (5, 5), 0)
    b, g, r = cv2.split(denoised_img)
    is_grayscale = np.array_equal(b, g) and np.array_equal(g, r)

    original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    denoised_rgb = cv2.cvtColor(denoised_img, cv2.COLOR_BGR2RGB)
    equalized_only = apply_hist_eq(img, is_grayscale)
    equalized_combined = apply_hist_eq(denoised_img, is_grayscale)

    channels = 1 if is_grayscale else 3
    pixel_values = np.float32(equalized_combined.reshape((-1, channels)))

    cached_data.clear()
    cached_data.update({
        "is_grayscale": is_grayscale,
        "original_rgb": original_rgb,
        "denoised_rgb": denoised_rgb,
        "equalized_only": equalized_only,
        "equalized_combined": equalized_combined,
        "pixel_values": pixel_values,
    })

    img_type = "Grayscale" if is_grayscale else "Color"
    status_label.config(text=f"Loaded | Image Type: {img_type}")
    show_image(image_labels[0], original_rgb)

    for i in range(1, 8):
        image_labels[i].config(image="", text="Click Run & Save Results")


def run_and_save():
    if not cached_data:
        messagebox.showwarning("Warning", "Please select an image first before running!")
        return

    try:
        k_values = [int(x.strip()) for x in k_entry.get().split(",") if x.strip()]
        if not k_values or any(k < 2 for k in k_values):
            raise ValueError
        k_values = k_values[:4]
    except ValueError:
        messagebox.showerror("Error", "Please enter valid integers greater than 1 separated by commas, e.g., 2, 3, 5, 8")
        return

    status_label.config(text="Processing and applying K-Means... Please wait")
    root.update()

    is_grayscale = cached_data["is_grayscale"]
    equalized_combined = cached_data["equalized_combined"]
    pixel_values = cached_data["pixel_values"]

    results_list = [
        ("1. Original Image", "1_original.png", cached_data["original_rgb"]),
        ("2. Denoised Only", "2_denoised_only.png", cached_data["denoised_rgb"]),
        ("3. Hist Equalized Only", "3_hist_equalized_only.png", cached_data["equalized_only"]),
        ("4. Denoised + Hist Equalized", "4_denoised_and_equalized.png", equalized_combined),
    ]

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixel_values)
        centers = np.uint8(kmeans.cluster_centers_)
        segmented_img = centers[labels].reshape(equalized_combined.shape)
        results_list.append((f"Segmented (K = {k})", f"segmented_K_{k}.png", segmented_img))

    output_dir = "gui_output_results"
    os.makedirs(output_dir, exist_ok=True)

    for i in range(8):
        if i < len(results_list):
            title, filename, img_arr = results_list[i]
            title_labels[i].config(text=title)
            show_image(image_labels[i], img_arr)

            save_path = os.path.join(output_dir, filename)
            if is_grayscale:
                cv2.imwrite(save_path, img_arr)
            else:
                cv2.imwrite(save_path, cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR))
        else:
            title_labels[i].config(text="-")
            image_labels[i].config(image="", text="")

    img_type = "Grayscale" if is_grayscale else "Color"
    status_label.config(text=f"Completed Successfully! | Image Type: {img_type}")
    messagebox.showinfo("Completed", f"Images displayed and saved successfully in folder:\n{output_dir}")



root = tk.Tk()
root.title("Image Segmentation Using K-Means")
root.geometry("1150x680")
root.configure(bg="#f1f5f9")

top_frame = tk.Frame(root, bg="#1e293b", pady=10, padx=10)
top_frame.pack(fill=tk.X)

btn_select = tk.Button(
    top_frame, text="1. Select Image", command=choose_image,
    font=("Arial", 11, "bold"), bg="#0284c7", fg="white", padx=12, pady=5
)
btn_select.pack(side=tk.LEFT, padx=5)

tk.Label(top_frame, text="K Values:", font=("Arial", 11, "bold"), bg="#1e293b", fg="white").pack(side=tk.LEFT, padx=(15, 5))
k_entry = tk.Entry(top_frame, font=("Arial", 11), width=12, justify="center")
k_entry.insert(0, "2, 3, 5, 8")
k_entry.pack(side=tk.LEFT, padx=5)

btn_run = tk.Button(
    top_frame, text="2. Run & Save Results", command=run_and_save,
    font=("Arial", 11, "bold"), bg="#059669", fg="white", padx=12, pady=5
)
btn_run.pack(side=tk.LEFT, padx=15)

status_label = tk.Label(top_frame, text="Select an image to start", font=("Arial", 11, "bold"), bg="#1e293b", fg="#38bdf8")
status_label.pack(side=tk.RIGHT, padx=10)

grid_frame = tk.Frame(root, bg="#f1f5f9", padx=10, pady=10)
grid_frame.pack(fill=tk.BOTH, expand=True)

titles = [
    "1. Original Image", "2. Denoised Only", "3. Hist Equalized Only", "4. Denoised + Hist Equalized",
    "5. Segmented (K #1)", "6. Segmented (K #2)", "7. Segmented (K #3)", "8. Segmented (K #4)"
]

title_labels = []
image_labels = []

for i in range(8):
    row = i // 4
    col = i % 4
    grid_frame.rowconfigure(row, weight=1)
    grid_frame.columnconfigure(col, weight=1)

    box = tk.Frame(grid_frame, bg="white", bd=1, relief=tk.SOLID)
    box.grid(row=row, column=col, padx=6, pady=6, sticky="nsew")

    t_lbl = tk.Label(box, text=titles[i], font=("Arial", 10, "bold"), bg="#e2e8f0", pady=4)
    t_lbl.pack(fill=tk.X)

    i_lbl = tk.Label(box, text="Waiting for image...", bg="white", fg="gray")
    i_lbl.pack(fill=tk.BOTH, expand=True)

    title_labels.append(t_lbl)
    image_labels.append(i_lbl)

root.mainloop()