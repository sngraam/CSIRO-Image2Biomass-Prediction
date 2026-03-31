
# base
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from block import MLP, LocalMambaBlock


class ModelB(nn.Module):
    def __init__(self, model_name, pretrained=True, backbone_path=None):
        super().__init__()
        self.model_name = model_name
        self.backbone_path = backbone_path
        self.backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0, global_pool='')
        
        nf = self.backbone.num_features
        self.fusion = nn.Sequential(
            LocalMambaBlock(nf, kernel_size=5, dropout=0.1),
            LocalMambaBlock(nf, kernel_size=5, dropout=0.1)
        )
        
        # 4. Pooling & Heads
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # Heads (using the same logic as before, but on fused features)
        self.head_green_raw = MLP(nf)
        self.head_clover_raw = MLP(nf)
        self.head_dead_raw = MLP(nf)
        
        if pretrained:
            self.load_pretrained()
    
    def load_pretrained(self):
        try:
            # Load weights normally
            if self.backbone_path and os.path.exists(self.backbone_path):
                print(f"Loading backbone weights from local file: {self.backbone_path}")
                sd = torch.load(self.backbone_path, map_location='cpu')
                # Handle common checkpoint wrappers (e.g. if saved with 'model' key)
                if 'model' in sd: sd = sd['model']
                elif 'state_dict' in sd: sd = sd['state_dict']
                    
            self.backbone.load_state_dict(sd, strict=False)
            print('Pretrained weights loaded.')
        except Exception as e:
            print(f'Warning: pretrained load failed: {e}')
    
    def forward(self, left, right):
    
        x_l = self.backbone(left)
        x_r = self.backbone(right)

        x_cat = torch.cat([x_l, x_r], dim=1)

        x_fused = self.fusion(x_cat)
        x_pool = self.pool(x_fused.transpose(1, 2)).flatten(1)
        
        # 5. Prediction Heads
        green  = self.head_green_raw(x_pool)
        clover = self.head_clover_raw(x_pool)
        dead   = self.head_dead_raw(x_pool)
        
        # Summation logic
        gdm    = green + clover
        total  = gdm + dead
        
        return total, gdm, green, clover, dead
    
    @torch.no_grad()
    def predict(self, models, left, right, device):
        """
        Run inference on a batch with model ensemble.
        """
        all_preds = []

        for model in models:
            model.eval()
            total, gdm, green, clover, dead = model(left.to(device), right.to(device))
            preds = torch.cat([green, dead, clover, gdm, total], dim=1)
            all_preds.append(preds)

        # Average across models
        ensemble_preds = torch.stack(all_preds).mean(dim=0)
        return ensemble_preds

def mb_load_folds(cfg, model_dir, folds):
    """
    Load multiple fold models for ensemble inference.
    """
    models = []

    for fold in folds:
        ckpt_path = os.path.join(model_dir, f'best_model_fold{fold}.pth')

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # Create a fresh model instance
        model = ModelB(
            model_name=cfg.MODEL_NAME,
            pretrained=False,
            backbone_path=cfg.MODEL_DIR
        )

        checkpoint = torch.load(ckpt_path, map_location=cfg.DEVICE)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if "model" in checkpoint:
                checkpoint = checkpoint["model"]
            elif "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]

        model.load_state_dict(checkpoint, strict=True)
        model.to(cfg.DEVICE)
        model.eval()

        models.append(model)

    print(f"\n✓ Loaded {len(models)} fold models for ensemble")
    return models

