import torch

cp = torch.load('checkpoints/fold1_epoch_40_best.pth', map_location='cpu', weights_only=False)
print('Keys in checkpoint:', list(cp.keys()))
print('\nHistory keys:', list(cp.get('history', {}).keys()) if 'history' in cp else 'No history')
print('\nBest metric:', cp.get('best_metric', 'Not found'))

# Check if there are per-class metrics
history = cp.get('history', {})
if history:
    print('\nSample of first epoch in history:')
    for key in history:
        if len(history[key]) > 0:
            print(f'  {key}: {history[key][0]}')


