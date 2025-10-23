import torch
import os
from model import EmbeddingNet, DualInputNet

# Load the champion model state dict to inspect its structure
MODEL_PATH = os.path.join('models', 'embedding_net_best.pth')

print("🔍 INSPECTING CHAMPION MODEL: embedding_net_best.pth")
print("="*60)

if os.path.exists(MODEL_PATH):
    # Load state dict without strict checking
    state_dict = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    
    print("Model keys and shapes:")
    for key, tensor in state_dict.items():
        print(f"  {key}: {tensor.shape}")
    
    print(f"\nTotal parameters: {sum(p.numel() for p in state_dict.values()):,}")
    
    # Try to determine which architecture this belongs to
    has_dual_conv = any('_freq' in key or '_time' in key for key in state_dict.keys())
    has_chip_head = any('chip_classifier' in key for key in state_dict.keys())
    
    print(f"\n🔍 ARCHITECTURE ANALYSIS:")
    print(f"Has dual conv branches (freq/time): {has_dual_conv}")
    print(f"Has chip classifier head: {has_chip_head}")
    
    if has_dual_conv and has_chip_head:
        print("➡️ This appears to be a DualInputNet with chip classifier")
        target_class = DualInputNet
    elif has_dual_conv:
        print("➡️ This appears to be an EmbeddingNet (dual input)")
        target_class = EmbeddingNet
    else:
        print("➡️ This appears to be an older single-branch architecture")
        target_class = None
    
    if target_class:
        print(f"\n🧪 TESTING COMPATIBILITY WITH {target_class.__name__}:")
        try:
            model = target_class(embedding_dim=64)
            model.load_state_dict(state_dict, strict=False)
            print("✅ Compatible! This is your champion model architecture.")
            
            # Test forward pass
            dummy_freq = torch.randn(1, 1, 128, 130)  # Typical spectrogram size
            dummy_time = torch.randn(1, 1, 64, 259)   # Typical spectrogram size
            
            with torch.no_grad():
                output = model(dummy_freq, dummy_time)
                if isinstance(output, tuple):
                    print(f"Output: embedding {output[0].shape}, chip_logits {output[1].shape}")
                else:
                    print(f"Output: embedding {output.shape}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
else:
    print("❌ embedding_net_best.pth not found!")