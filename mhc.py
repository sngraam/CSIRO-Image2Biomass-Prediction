
import os
import torch
import torch.nn as nn
import timm

from block import mHCBlock, DesMamba, MLP, AttentionHead

class MHCModel(nn.Module):
    def __init__(self, model_name='resnet18', pretrained=True, expansion_n=4):
        super().__init__()
        self.model_name = model_name
        self.n = expansion_n # mHC expansion rate
        self.backbone = timm.create_model(
            self.model_name, pretrained=False, num_classes=0, global_pool='')
        
        nf = self.backbone.num_features * 2 
        self.expand_proj = nn.Linear(nf, nf * self.n)
        self.mhc_fusion = nn.Sequential(
            mHCBlock(
                DesMamba(nf, kernel_size=5, dropout=0.1),
                input_dim=nf, 
                expansion_rate=self.n
            ),
            mHCBlock(
                DesMamba(nf, kernel_size=5, dropout=0.1),
                input_dim=nf, 
                expansion_rate=self.n
            )
        )

        # Collapse the n streams back to 1 for the heads
        self.contract_proj = nn.Linear(nf * self.n, nf)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head_green_raw = MLP(nf)
        self.head_clover_raw = AttentionHead(nf + 3)
        self.head_dead_raw = AttentionHead(nf + 2)
        self.head_total = MLP(nf)
        self.head_gdm = MLP(nf)
        
        if pretrained:
            self.load_pretrained()

    def load_pretrained(self):
        try:
            if self.model_name and os.path.exists(self.model_name):
                sd = torch.load(self.model_name, map_location='cpu')
                if 'model' in sd:
                    sd = sd['model']
                elif 'state_dict' in sd: 
                    sd = sd['state_dict']
            
            self.backbone.load_state_dict(sd, strict=False)
        except Exception as e:
            print(f'Warning: pretrained load failed: {e}')

    def forward(self, left, right):
    
        x_l = self.backbone(left)
        x_r = self.backbone(right)
        
        B, S, C = x_l.shape
        x = torch.cat([x_l, x_r], dim=2)  # [B, S, C*2]

        x_expanded = self.expand_proj(x)  
        nf = self.backbone.num_features * 2
        x_expanded = x_expanded.view(B, S, self.n, nf)  
        
        x_processed = self.mhc_fusion(x_expanded)  

        x_flat = x_processed.view(B, S, -1)  
        x_out = self.contract_proj(x_flat)  
        x_pool = self.pool(x_out.transpose(1, 2)).flatten(1)  

        green = self.head_green_raw(x_pool)
        gdm = self.head_gdm(x_pool)
        total = self.head_total(x_pool)

        dead_in = torch.cat([x_pool, green, total], dim=1)
        dead = self.head_dead_raw(dead_in)
        
        clover_in = torch.cat([x_pool, green, total, dead], dim=1)
        clover = self.head_clover_raw(clover_in)
        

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
    

def mhc_load_folds(cfg, model_dir, folds):
    """
    Load multiple fold models for ensemble inference.
    """
    models = []

    for fold in folds:
        ckpt_path = os.path.join(model_dir, f'best_model_fold{fold}.pth')

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # Create a fresh model instance
        model = MHCModel(
            model_name=cfg.MODEL_NAME,
            pretrained=False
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
