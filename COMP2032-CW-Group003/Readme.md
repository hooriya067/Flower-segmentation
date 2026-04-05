Flower Segmentation Pipeline — README
Group 3

Project Structure
	Datasets/Dataset_1/input_images/ – Input images for dataset 1 (.jpg) (already provided)
	Datasets/Dataset_1/ground_truths/ – Ground truth masks for dataset 1 (.png) (already provided)
	Datasets/Dataset_2/input_images/ – Input images for dataset 2 (.jpg) (already provided)
	Datasets/Dataset_2/ground_truths/ – Ground truth masks for dataset 2 (.png) (already provided)
    Output folder has output-dataset1, output-dataset2 –  Output folders where results will be saved automatically
	GUI.py – Main file to run the application (GUI)
	pipeline.py – Segmentation and processing functions


Requirements
Install the following libraries before running:
pip install opencv-python-headless tqdm pillow
(if using PyCharm, you can install from the terminal.)

How to Run
If using PyCharm:
1.	Open the project folder in PyCharm.
2.	Open the file GUI.py.
3.	Right-click GUI.py and choose Run 'GUI'.
4.	The GUI will open automatically.

Running Dataset 1:
1.	Press the button "Run Dataset 1" in the GUI.
2.	Processing will start for Dataset 1 images.
3.	Outputs (segmented flowers and all intermediate stages) will be saved inside Output/output-dataset1.
4.	Segmented outputs will also be displayed on the GUI.
5.	Intermediate stages (bilateral filter, grayscale, kmeans mask, etc.) are only saved for Dataset 1.

Running Dataset 2:
1.	Press the button "Run Dataset 2" in the GUI if you want to try Dataset 2.
2.	Only the final segmented outputs are saved for Dataset 2 (no intermediate stages).
3.	The outputs from Dataset 2 can later be used as inputs to a model — however, this is not included in the current pipeline.

Important Notes
	Dataset 1 is fully structured with intermediate steps for visualization and evaluation.
	Dataset 2 produces only final segmentations for quick model usage.
	Input images must be .jpg, and ground truth masks must be .png (filenames must match).
