# Memory-Optimized Streaming Packing for GPTQ Models

## Overview

The streaming packing feature addresses a critical memory bottleneck when packing very large GPTQ models. Traditional packing loads the entire model into memory, creating multiple copies during the process. For a 437GB FP32 model, this can require up to 1.3TB of RAM.

With streaming packing, weights are loaded layer-by-layer from disk, reducing peak memory usage to approximately the size of the packed model plus 3× the largest layer (typically 70-100GB total).

## Problem Statement

During standard packing in `pack_module()`, the following copies exist simultaneously:
1. **Original weights** - `linear.weight.data` (437GB)
2. **Cloned weights** - `W = linear.weight.data.clone()` (437GB)
3. **Int32 intermediate** - Conversion for packing (437GB)
4. **Packed representation** - Final 4-bit format (55GB)

**Total peak memory: ~1.3TB for a 437GB model**

## Solution: Streaming Layer-by-Layer Packing

### Core Concept

1. Never load the full model weights into memory
2. Use memory-mapped file access to load one layer's weights at a time
3. Pack the layer (which creates temporary copies)
4. Immediately release all temporary data
5. Move to next layer

### Memory Savings

- **Traditional approach**: 1.3TB peak memory
- **Streaming approach**: 70-100GB peak memory
- **Reduction**: ~92% less memory required

## Usage

### Integrated Workflow Example

The streaming pack mode is fully integrated into GPTQModel's standard workflow. Simply enable it in your QuantizeConfig:

```python
from gptqmodel import GPTQModel, QuantizeConfig

# Configure quantization with streaming pack
quantize_config = QuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=False,
    sym=True,
    parallel_packing=False,      # Must be False for streaming
    streaming_pack=True,         # Enable streaming pack
    checkpoint_path=model_path,  # Path to original weights
)

# Load and quantize model normally
model = GPTQModel.from_pretrained(
    model_path,
    quantize_config=quantize_config,
    use_cuda_fp16=True,
)

# Quantize with calibration data
model.quantize(calibration_data)

# The packing phase will automatically use streaming mode
model.save_quantized(output_path)
```

### Low-Level API Example

For advanced users who need direct control:

```python
from transformers import AutoModelForCausalLM
from gptqmodel.utils.model import pack_model

# Step 1: Load model structure only (no weights) on meta device
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map={"": "meta"},  # Critical: must be meta device
    low_cpu_mem_usage=True,
)

# Step 2: Pack with streaming mode
quant_linear_cls = pack_model(
    model=model,
    quant_result=quant_result,  # From quantization
    bits=4,
    group_size=128,
    backend="AUTO",
    format="gptq",
    quant_method="gptq",
    lm_head_name="lm_head",
    streaming_mode=True,        # Enable streaming
    checkpoint_path=model_path,  # Path to weights
)
```

### Important Requirements

1. **Model must be on meta device**: The model must be created on meta device FROM THE START, not moved there after loading.
   ```python
   # Correct
   model = AutoModelForCausalLM.from_pretrained(
       model_path,
       device_map={"": "meta"},
       low_cpu_mem_usage=True,
   )
   
   # Incorrect - this loads weights first
   model = AutoModelForCausalLM.from_pretrained(model_path)
   model.to("meta")  # Too late, weights already in memory
   ```

2. **Checkpoint path required**: When using `streaming_mode=True`, you must provide `checkpoint_path`.

3. **Sequential processing**: Streaming mode processes layers sequentially, not in parallel.

## Supported Formats

### Safetensors Only
- ✅ Single file checkpoints
- ✅ Sharded checkpoints with index.json
- ✅ Automatic shard detection and mapping

**Note**: Streaming pack currently only supports safetensors format. PyTorch checkpoint (.bin/.pt/.pth) support may be added in the future.

## Technical Details

### Memory Materialization

When accessing memory-mapped tensors, calling `.contiguous()` forces the entire tensor into RAM. This is unavoidable for packing but still saves memory overall since only one layer is loaded at a time.

### Peak Memory Calculation

Due to the `.clone()` inside `pack()` and int32 conversion, peak memory per layer is:
- Materialized weight tensor: 1× layer size
- Clone inside pack(): 1× layer size  
- Int32 conversion: 1× layer size
- **Total: ~3× largest layer size**

For the full model:
- Packed model accumulating: ~55GB (for 437GB FP32 model)
- Per-layer peak: ~15GB (assuming 5GB largest layer)
- Overhead: ~10GB
- **Total peak: ~80-100GB**

### Garbage Collection

The implementation aggressively frees memory after each layer:
- Deletes temporary tensors
- Explicitly calls `gc.collect()`
- Ensures no references remain

## Limitations

1. **Sequential only**: Cannot parallelize layer packing in streaming mode
2. **Safetensors only**: PyTorch checkpoints (.bin/.pt/.pth) are not supported
3. **Memory spikes**: Each layer still creates 3× copies during packing
4. **Integrated workflow only**: Currently no support for packing pre-quantized models separately

## Best Practices

1. **Use safetensors format**: Better support for sharded models
2. **Monitor memory**: Use tools like `htop` or `nvidia-smi` to verify memory usage
3. **SSD recommended**: Fast disk access improves streaming performance
4. **Pre-quantize**: Have quantization results ready before packing

## Example Script

See `examples/streaming_pack_example.py` for a complete working example.

## Troubleshooting

### "Model must be on meta device" error
- Ensure you're loading with `device_map={"": "meta"}`
- Don't move model to meta after loading

### "checkpoint_path is required" error  
- Provide the path to model weights when `streaming_mode=True`

### Out of memory during packing
- Check largest layer size
- Ensure sufficient RAM for 3× largest layer
- Close other applications to free memory

### Slow packing performance
- Use SSD instead of HDD
- Ensure checkpoint files are local (not network mounted)