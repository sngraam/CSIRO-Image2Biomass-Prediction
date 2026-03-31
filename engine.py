
import cv2
import os
import pandas as pd
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader


def clean_image(img):
    """
    Clean image by removing orange markers and cropping bottom.
    """
    h, w = img.shape[:2]
    img = img[0:int(h*0.90), :]  # Crop bottom 10%
    
    # Remove orange markers
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lower = np.array([5, 150, 150])
    upper = np.array([25, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    
    if np.sum(mask) > 0:
        img = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    
    return img

def get_inference_transforms(img_size):
    """
    Basic inference transforms (no augmentation).
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def create_submission(predictions, image_ids, target_cols, output_path):
    """
    Create submission file in competition format.
    """
    rows = []
    
    for img_id, preds in zip(image_ids, predictions):
        for i, target_name in enumerate(target_cols):
            sample_id = f'{img_id}__{target_name}'
            value = float(preds[i])
            # Ensure non-negative predictions (biomass can't be negative)
            value = max(0.0, value)
            rows.append({'sample_id': sample_id, 'target': value})
    
    submission_df = pd.DataFrame(rows)
    submission_df.to_csv(output_path, index=False)
    print(submission_df.head(10))
    
    return submission_df

class TestDataset(Dataset):
    """
    Dataset for inference - returns image ID along with tensors.
    """
    
    def __init__(self, df, img_dir, transform, img_size):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform
        self.img_size = img_size
        
        # Get unique image paths
        self.image_ids = df['sample_id'].str.split('__').str[0].unique()
        self.image_paths = {
            img_id: df[df['sample_id'].str.startswith(img_id)]['image_path'].iloc[0]
            for img_id in self.image_ids
        }
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img_path = self.image_paths[image_id]
        full_path = os.path.join(self.img_dir, os.path.basename(img_path))
        
        # Load and preprocess image
        img = cv2.imread(full_path)
        if img is None:
            print(f'Warning: Could not load {full_path}')
            img = np.zeros((1000, 2000, 3), dtype=np.uint8)
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = clean_image(img)
        
        # Split into left and right halves
        h, w, _ = img.shape
        mid = w // 2
        left_img = img[:, :mid]
        right_img = img[:, mid:]
        
        # Apply transforms
        left = self.transform(image=left_img)['image']
        right = self.transform(image=right_img)['image']
        
        return image_id, left, right
    
def post_process(models_predictions: list, target_cols: list) -> np.ndarray:
    """
    Combines predictions from multiple models using MinT (Minimum Trace) Reconciliation.
    """

    y_hat = np.mean(models_predictions, axis=0)
    col_map = {name: i for i, name in enumerate(target_cols)}
    
    ordered_names = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    order_idx = [col_map[name] for name in ordered_names]
    

    y_hat_ordered = y_hat[:, order_idx].T 
    
    S = np.array([
        [1, 0, 0], 
        [0, 1, 0], 
        [0, 0, 1],  
        [1, 0, 1], 
        [1, 1, 1]   
    ])
    
    weights = np.array([0.1, 0.1, 0.1, 0.2, 0.5]) 
    W = np.diag(weights)
    
    St_W = S.T @ W 
    inv_part = np.linalg.inv(St_W @ S)
    P = S @ inv_part @ St_W
    y_reconciled = P @ y_hat_ordered
    y_reconciled = y_reconciled.T
    
    # Restore original column order
    final_preds = np.zeros_like(y_hat)
    for i, name in enumerate(ordered_names):
        original_col_idx = col_map[name]
        final_preds[:, original_col_idx] = y_reconciled[:, i]
        
    final_preds = np.nan_to_num(final_preds, nan=0.0)
    final_preds = np.maximum(final_preds, 0.0)
    
    return final_preds

def inference(test_df, cfg, model, models):
    
    transform = get_inference_transforms(cfg.IMG_SIZE)
    test_dataset = TestDataset(test_df, cfg.TEST_IMAGE_DIR, transform, cfg.IMG_SIZE)
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True
    )
    
    if len(models) == 0:
        raise ValueError('No models loaded! Check MODEL_DIR and USE_FOLDS')

    all_image_ids = []
    all_predictions = []
    
    for batch in test_loader:
        image_ids, left, right = batch
        
        # Predict
        preds = model.predict(models, left, right, cfg.DEVICE)
        
        all_image_ids.extend(image_ids)
        all_predictions.append(preds.cpu().numpy())
    
    all_predictions = np.concatenate(all_predictions, axis=0)
    
    return all_predictions
