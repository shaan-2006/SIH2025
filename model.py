import torch
from ultralytics import YOLO


def train_custom_yolo():
    """
    This function performs transfer learning on a custom dataset using a pre-trained YOLOv8 model.
    """
    # 1. SETUP
    # =================
    # Check for GPU availability and set the device accordingly
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Path to your dataset's YAML configuration file
    # IMPORTANT: You MUST change this path to point to your 'data.yaml' file.
    data_yaml_path = 'path/to/your_dataset/data.yaml'

    # 2. LOAD A PRE-TRAINED MODEL
    # ============================
    # Load a pre-trained YOLOv8 model. 'yolov8n.pt' is the nano version (small and fast).
    # The 'ultralytics' library automatically downloads the weights from the internet.
    print("Loading pre-trained YOLOv8n model...")
    model = YOLO('yolov8n.pt')
    model.to(device)

    # 3. TRAIN THE MODEL
    # ====================
    # The `train` method handles the entire transfer learning process.
    # It fine-tunes the pre-trained weights on your custom data.
    print("Starting model training...")
    results = model.train(
        data=data_yaml_path,
        epochs=100,
        imgsz=640,
        batch=16,
        name='yolov8_custom_run'  # The name of the output folder for results
    )

    print("Training finished.")
    print("Your trained model has been saved as 'best.pt' in the 'runs/detect/yolov8_custom_run/weights/' directory.")


if __name__ == '__main__':
    train_custom_yolo()
