# Hardware Requirements

## Minimum Requirements

| Component | Minimum |
|-----------|---------|
| CPU | Apple Silicon M1/M2/M3 or x86_64 |
| RAM | 8 GB |
| Disk | 5 GB (code + logs, datasets separate) |
| OS | macOS, Linux, or Windows |

## Recommended Requirements

| Component | Recommended |
|-----------|-------------|
| CPU | Apple Silicon M3 or newer |
| RAM | 16 GB |
| GPU | Apple Silicon MPS (for best performance) |
| Disk | 50 GB (including datasets) |

## Platform Support

| Platform | Status | Notes |
|----------|--------|-------|
| macOS Apple Silicon | Tested | MPS acceleration available |
| macOS Intel | Supported | CPU fallback |
| Linux x86_64 | Supported | CPU or CUDA |
| Windows | Supported | CPU or CUDA |

## Performance Notes

- DINOv2-ViT-S/14 backbone loading: ~5-15 seconds
- Feature extraction per image: ~10-50 ms (MPS), ~50-200 ms (CPU)
- Full VisA evaluation (1,728 records): ~30-60 minutes on M3 MPS
- Memory footprint: ~1-2 GB during evaluation

## Known Platform-Specific Limitations

1. **Apple Silicon MPS**: Preferred device. Some operations may fall back to CPU.
2. **CUDA**: Not explicitly tested but should work via `torch.device("cuda")`.
3. **Memory**: Large batches may cause OOM on devices with limited VRAM.
