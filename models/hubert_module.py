import torch
import torch.nn as nn
from transformers import HubertModel

class HubertAccentClassifier(nn.Module):
    def __init__(self, num_classes, model_name="facebook/hubert-base-ls960", freeze=True, target_layer=12):
        super().__init__()
        print(f"Loading HuBERT: {model_name}...")
        self.hubert = HubertModel.from_pretrained(model_name)
        
        # Freeze HuBERT weights (Standard for inference)
        if freeze:
            for param in self.hubert.parameters():
                param.requires_grad = False
        
        self.hidden_dim = self.hubert.config.hidden_size # 768
        self.target_layer = target_layer
        
        # --- UPDATED CLASSIFIER TO MATCH KAGGLE TRAINING ---
        # Changed 256 -> 512 to match your "High Accuracy" model
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, 512), 
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
        # ---------------------------------------------------

    def forward(self, x):
        # x: [Batch, Time]
        if x.dim() == 3: x = x.squeeze(1)
            
        outputs = self.hubert(x, output_hidden_states=True)
        
        # Extract specific layer
        layer_feat = outputs.hidden_states[self.target_layer] 
        
        # Mean pooling
        pooled = torch.mean(layer_feat, dim=1) 
        
        logits = self.classifier(pooled)
        return logits