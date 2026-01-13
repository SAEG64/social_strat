import os
import logging

# Configure JAX before importing
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"  # Use 90% of GPU memory

# Initialize logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("JAX-GPU")

# Import and configure JAX
try:
    import jax
    import jax.numpy as jnp
    from jax.lib import xla_bridge
    
    # Check if GPU is available
    platform = xla_bridge.get_backend().platform
    logger.info(f"JAX is using: {platform}")
    logger.info(f"Available devices: {jax.devices()}")
    
    # Configure JAX for optimal GPU performance
    jax.config.update("jax_enable_x64", False)  # 32-bit is faster and sufficient
    
    JAX_GPU_AVAILABLE = platform == 'gpu'
    
    if JAX_GPU_AVAILABLE:
        logger.info("✅ SUCCESS: JAX GPU acceleration enabled!")
    else:
        logger.warning("❌ WARNING: JAX is using CPU despite configuration attempt")
        
except ImportError as e:
    logger.error(f"Could not import JAX: {e}")
    JAX_GPU_AVAILABLE = False