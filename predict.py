import os
import torch
import pandas as pd

from base import BaseBiomass, load_folds 
from mhc import MHCModel, mhc_load_folds 
from modelb import ModelB, mb_load_folds 

from engine import inference, post_process, create_submission

class BaseConfig:

    MODEL_NAME: str = 'vit_large_patch16_dinov3.lvd1689m'
    IMG_SIZE: int = 768
    
    BASE_PATH: str = '/kaggle/input/csiro-biomass'
    TEST_CSV: str = os.path.join(BASE_PATH, 'test.csv')
    TEST_IMAGE_DIR: str = os.path.join(BASE_PATH, 'test')
    MODEL_DIR: str = '/kaggle/input/biomass-0-780-73/checkpoints'

    USE_FOLDS: list = [0, 1, 2, 3, 4]  
    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    
    # Device
    DEVICE: torch.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # Inference settings
    BATCH_SIZE: int = 1
    NUM_WORKERS: int = 4
    USE_TTA: bool = False  

class TwoFold(BaseConfig):
    USE_FOLDS: list = [0, 3]
    MODEL_DIR: str = '/kaggle/input/biomass-0-3/checkpoints'

class Config74(BaseConfig):
    MODEL_DIR: str = '/kaggle/input/cisro-dinov3-83850314/pytorch/default/1'
    DEVICE: torch.device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

# baseline model with 0.73 LB
basecfg = BaseConfig()
midmodel = BaseBiomass(basecfg.MODEL_NAME, pretrained=False, backbone_path=basecfg.MODEL_DIR)
midmodels = load_folds(basecfg, basecfg.MODEL_DIR, basecfg.USE_FOLDS)


# mhc model 2 fold only LB: 0.73
mhccfg = TwoFold()
mhcmodel = MHCModel(mhccfg.MODEL_NAME, pretrained=False, expansion_n=4)
mhcmodels = mhc_load_folds(mhccfg, mhccfg.MODEL_DIR, mhccfg.USE_FOLDS)

# kh0a seed model LB: 0.74
seedcfg = Config74()
modelb_net = ModelB(seedcfg.MODEL_NAME, pretrained=False)
modelbmodels = mb_load_folds(seedcfg, seedcfg.MODEL_DIR, seedcfg.USE_FOLDS)

test_df = pd.read_csv(basecfg.TEST_CSV)

modelb = inference(test_df, basecfg, midmodel, midmodels)
modelc = inference(test_df, mhccfg, mhcmodel, mhcmodels)
modeld = inference(test_df, seedcfg, modelb_net, modelbmodels)

weights: list = [0.2, 0.35, 0.45]
esambles = modelb * weights[0] + \
          modelc * weights[1] + \
          modeld * weights[2]

#preds = post_process([modela, modelb, modelc, modeld], basecfg.TARGET_COLS)

# Extract unique image IDs from sample_id (format: IMG_ID__TARGET_NAME)
image_ids = test_df['sample_id'].str.split('__').str[0].unique()
create_submission(esambles, image_ids, basecfg.TARGET_COLS, 'submission.csv')