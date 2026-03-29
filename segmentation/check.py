import torch
import sys
sys.path.append('src')

# Load checkpoint
try:
    cp = torch.load('checkpoints/fold1_epoch_40_best.pth', map_location='cpu', weights_only=False)
    print("="*80)
    print("Checkpoint Analysis")
    print("="*80)
    print("\n[Top-level Keys]:")
    for key in cp.keys():
        if key not in ['model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict']:
            print(f"  - {key}: {type(cp[key])}")
    
    print("\n[History Keys]:")
    history = cp.get('history', {})
    for key in history.keys():
        print(f"  - {key}: length={len(history[key])}")
    
    print("\n[Best Metric]:")
    print(f"  {cp.get('best_metric', 'Not found')}")
    
    print("\n[Config]:")
    config = cp.get('config', {})
    for key, val in config.items():
        print(f"  - {key}: {val}")
        
    print("\n" + "="*80)
    print("CONCLUSION: Does checkpoint have per-class Dice?")
    print("="*80)
    
    # Check if we can extract per-class dice
    has_per_class = False
    for key in cp.keys():
        if 'dice' in key.lower() and key != 'best_metric':
            has_per_class = True
            print(f"Found: {key}")
    
    for key in history.keys():
        if 'dice' in key.lower() and 'class' in key.lower():
            has_per_class = True
            print(f"Found in history: {key}")
    
    if not has_per_class:
        print("\n[NO] - Checkpoint does NOT contain per-class Dice values")
        print("     Only contains 'best_metric' which is mean_dice (includes Background)")
        print("\n[SOLUTION] Need to modify train.py to save per-class metrics")
    else:
        print("\n[YES] - Can extract per-class Dice from checkpoint")
        
except Exception as e:
    print(f"Error: {e}")


