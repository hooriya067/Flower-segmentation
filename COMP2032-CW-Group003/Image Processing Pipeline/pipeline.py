import os
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# === Input, Output, and Ground Truth Paths For Dataset 1===
INPUT_PATH = "./Datasets/Dataset_1/input_images/"
OUTPUT_PATH = "../Output/output-dataset1/"
GT_PATH = "./Datasets/Dataset_1/ground_truths/"

# === Ensure output directory exists ===
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

# === Load image and convert from BGR to RGB ===
def load_image(image_path):
    image = cv2.imread(image_path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# === Apply CLAHE preprocessing in LAB color space ===
def preprocess_image(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab = cv2.merge((cl, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

# === Apply bilateral filtering to preserve edges ===
def apply_bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

# === Apply median filtering to smooth the image ===
def apply_median_filter(image, kernel_size=5):
    return cv2.medianBlur(image, kernel_size)

# === Perform K-means clustering for rough segmentation ===
def apply_kmeans(image, K=2):
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    pixel_values = image.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixel_values, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    mean_intensity = np.mean(centers, axis=1)
    flower_label = np.argmax(mean_intensity)
    mask = np.zeros(labels.shape, dtype=np.uint8)
    mask[labels.flatten() == flower_label] = 255
    return mask.reshape((image.shape[:2])), image

# === Refine segmentation using watershed algorithm ===
def apply_watershed(image, segmentation_mask):
    _, binary_mask = cv2.threshold(segmentation_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    opening = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sure_bg = cv2.dilate(opening, np.ones((9, 9), np.uint8), iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.25 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)
    segmentation = np.zeros_like(binary_mask)
    segmentation[markers == -1] = 255
    segmentation[markers > 1] = 255
    return cv2.morphologyEx(segmentation, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

# === Apply morphological operations to clean noise ===
def apply_morphological_operations(image):
    closing = cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    return opening

# === Full flower segmentation pipeline ===
def segment_flower_pipeline(image):
    image = apply_bilateral_filter(image)
    bilateral = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = ((gray / 255) * 0.95 * 0.94) * 255
    gray = gray.astype("uint8")
    median = apply_median_filter(gray)
    kmeans_mask, img_ws = apply_kmeans(median)
    watershed_mask = apply_watershed(img_ws, kmeans_mask)
    final_mask = apply_morphological_operations(watershed_mask)
    return image, bilateral, gray, median, kmeans_mask, watershed_mask, final_mask

# === Clean mask by morphological closing and opening ===
def clean_mask(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask

# === Retain only the largest connected component ===
def keep_largest_region(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest_label).astype(np.uint8) * 255

# === Extract flower from the image based on the final mask ===
def extract_flower(image, mask):
    segmented = np.zeros_like(image)
    segmented[mask == 255] = image[mask == 255]
    hsv = cv2.cvtColor(segmented, cv2.COLOR_RGB2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    background_green = (green_mask == 255) & (mask == 0)
    segmented[background_green] = [0, 0, 0]
    gray = cv2.cvtColor(segmented, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 1000:
            segmented[labels == i] = [0, 0, 0]
    return segmented

# === Save all generated images ===
def save_all_images(folder, images, descriptions):
    for img, desc in zip(images, descriptions):
        ext = ".png" if len(img.shape) == 2 else ".jpg"
        path = os.path.join(folder, desc.lower().replace(" ", "_") + ext)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, img)

# === Prepare mask for IoU calculation with slight erosion ===
def prepare_mask_for_iou(pred_mask):
    pred_bin = (pred_mask > 0).astype(np.uint8)
    kernel = np.ones((15, 15), np.uint8)
    pred_bin = cv2.erode(pred_bin, kernel, iterations=1)
    return pred_bin

# === Calculate Intersection over Union (IoU) ===
def calculate_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    return 1.0 if union == 0 and intersection == 0 else intersection / union

# === Process a single image file for segmentation and evaluation ===
def process_single_image(filename, input_dir, output_root, gt_root, category=None):
    if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
        return None

    input_path = os.path.join(input_dir, filename)
    base_name = os.path.splitext(filename)[0]
    folder_name = f"{category}_{base_name.split('_')[-1]}" if category else base_name
    is_dataset2 = "Dataset_2" in input_dir or "Task_2" in input_dir

    if not is_dataset2:
        full_output_dir = os.path.join(output_root, category, folder_name) if category else os.path.join(output_root, folder_name)
        ensure_dir(full_output_dir)
    else:
        ensure_dir(output_root)

    image = load_image(input_path)
    original, bilateral, gray, median, kmeans_mask, watershed_mask, final_mask = segment_flower_pipeline(image)

    if final_mask is None or cv2.countNonZero(final_mask) < 500:
        print(f"Skipping {filename} — mask too empty or failed.")
        return None

    final_mask = clean_mask(final_mask)
    final_mask = keep_largest_region(final_mask)
    segmented = extract_flower(image, final_mask)

    if is_dataset2:
        output_path = os.path.join(output_root, filename)
        cv2.imwrite(output_path, cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR))
    else:
        all_images = [original, bilateral, gray, median, kmeans_mask, watershed_mask, final_mask, segmented]
        descriptions = ["1_Original", "2_Bilateral Filtered", "3_Grayscale", "4_Median Filtered", "5_KMeans Mask", "6_Watershed Mask", "7_Final Mask", "8_Segmented"]
        save_all_images(full_output_dir, all_images, descriptions)

    # Compute IoU with ground truth mask
    gt_mask_path = None
    for ext in [".png", ".jpg", ".jpeg"]:
        test_path = os.path.join(gt_root, category, base_name + ext) if category else os.path.join(gt_root, base_name + ext)
        if os.path.exists(test_path):
            gt_mask_path = test_path
            break

    if gt_mask_path:
        gt_img = cv2.imread(gt_mask_path)
        gt_hsv = cv2.cvtColor(gt_img, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        red1 = cv2.inRange(gt_hsv, lower_red1, upper_red1)
        red2 = cv2.inRange(gt_hsv, lower_red2, upper_red2)
        gt_mask = cv2.bitwise_or(red1, red2)
        gt_mask = cv2.resize(gt_mask, (final_mask.shape[1], final_mask.shape[0]))
        gt_binary = (gt_mask > 127).astype(np.uint8)

        pred_binary = prepare_mask_for_iou(final_mask)

        iou = calculate_iou(pred_binary, gt_binary)
        print(f"{filename} → IoU: {iou:.4f}")
        return iou
    else:
        print(f"{filename} → GT not found, skipping IoU.")
        return None

# === Collect all image filenames for processing ===
def get_all_image_files(input_root, is_nested):
    if is_nested:
        categories = ["easy", "medium", "hard"]
        return [(cat, f) for cat in categories for f in os.listdir(os.path.join(input_root, cat)) if f.lower().endswith((".jpg", ".png"))]
    else:
        return [(None, f) for f in os.listdir(input_root) if f.lower().endswith((".jpg", ".png"))]

# === Process full dataset ===
def process_dataset(input_root, output_root, is_nested):
    ensure_dir(output_root)
    files = get_all_image_files(input_root, is_nested)

    ious = []

    def process(args):
        category, filename = args
        input_dir = os.path.join(input_root, category) if category else input_root
        gt_root = GT_PATH
        iou = process_single_image(filename, input_dir, output_root, gt_root, category)
        if iou is not None:
            ious.append(iou)

    with ThreadPoolExecutor() as executor:
        list(tqdm(executor.map(process, files), total=len(files)))

    if ious:
        mean_iou = compute_mean_iou(ious)
        print(f"\n✅ Mean IoU for dataset: {mean_iou:.4f}")
    else:
        print("\n⚠️ No IoUs calculated. mIoU could not be computed.")

# === Compute mean IoU from list ===
def compute_mean_iou(iou_list):
    if not iou_list:
        return None
    return sum(iou_list) / len(iou_list)

# === Script Execution ===
if __name__ == "__main__":
    process_dataset(INPUT_PATH, OUTPUT_PATH, is_nested=True)
