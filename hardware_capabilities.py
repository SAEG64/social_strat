# %% Check system requirements for GPU acceleration with Theano/PyMC3
"""=== Check system requirements ===
    - GPU availability
    - CUDA compatibility
    - cuDNN compatibility"""
# =============================================================================
import os
import random
import platform
import subprocess
import numpy as np

# Random seed
np.random.seed(42)
random.seed(42)

# Set the path to the current directory
path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)

# First, detect if you have an NVIDIA GPU
import subprocess

def check_gpu_hardware():
    """Check if NVIDIA GPU hardware is present before worrying about drivers/CUDA"""
    try:
        # Just check if nvidia-smi command exists and returns GPU info
        result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                               capture_output=True, text=True, check=False)
        
        if result.returncode == 0 and result.stdout.strip():
            gpu_name = result.stdout.strip()
            print(f"✓ NVIDIA GPU detected: {gpu_name}")
            return True, gpu_name
        else:
            print("✗ No NVIDIA GPU detected - cannot use GPU acceleration")
            return False, None
    except Exception as e:
        print(f"✗ Error checking GPU hardware: {e}")
        return False, None

def check_cudnn_availability():
    """
    Check if cuDNN is available and which version.
    
    Returns:
        tuple: (is_available, version_str)
    """
    try:
        # Import theano
        import theano
        
        # Check for cuDNN through Theano
        try:
            from theano.gpuarray import dnn
            if hasattr(dnn, 'version'):
                v = dnn.version()
                if v:
                    return True, v
            
            # Alternative detection
            from theano.gpuarray.dnn import GpuDnnConvDesc
            return True, "Unknown version"
        except ImportError:
            # Check for any other indicators of cuDNN
            # ... rest of your detection code ...
            
            return False, None
    except:
        return False, None

def check_cudnn_availability_and_test_gpu_acceleration(gpu_info):
    """
    Check for cuDNN availability and test GPU acceleration
    """
    # Skip if no GPU or CUDA detected
    if not gpu_info.get('gpu_available', False) or not gpu_info.get('cuda_available', False):
        print("\nGPU Acceleration Test: SKIPPED (No GPU/CUDA detected)")
        gpu_info['acceleration_working'] = False
        return gpu_info
    
    print("\nChecking cuDNN availability and testing GPU acceleration...")
    
    # Use the modular function for cuDNN check
    is_available, version = check_cudnn_availability()
    gpu_info['cudnn_available'] = is_available
    if is_available:
        gpu_info['cudnn_version'] = version
        print(f"✓ cuDNN detected: version {version}")
    
            
        # Alternative detection method
        if not gpu_info['cudnn_available']:
            # Try to import specific cuDNN modules
            try:
                from theano.gpuarray.dnn import GpuDnnConvDesc
                gpu_info['cudnn_available'] = True
                print("✓ cuDNN detected (version unknown)")
            except ImportError:
                pass
            
        # 2. Perform acceleration test
        import numpy as np
        import theano.tensor as tt
        import time
        
        # Restore flags
        os.environ['THEANO_FLAGS'] = old_flags
        
        # Test parameters
        matrix_size = 1000
        n_iterations = 3
        
        # Create test data
        test_data = np.random.randn(matrix_size, matrix_size).astype('float32')
        
        # Define test functions
        def test_cpu():
            # Force CPU
            os.environ['THEANO_FLAGS'] = 'device=cpu,floatX=float32'
            x = tt.matrix('x')
            # Compute matrix power - computationally intensive
            y = tt.dot(tt.dot(x, x), x)
            cpu_func = theano.function([x], y)
            
            # Time execution
            start = time.time()
            for _ in range(n_iterations):
                result = cpu_func(test_data)
            end = time.time()
            return end - start
            
        def test_gpu():
            # Force GPU
            os.environ['THEANO_FLAGS'] = 'device=cuda,floatX=float32'
            x = tt.matrix('x')
            # Compute matrix power - computationally intensive
            y = tt.dot(tt.dot(x, x), x)
            gpu_func = theano.function([x], y)
            
            # Time execution
            start = time.time()
            for _ in range(n_iterations):
                result = gpu_func(test_data)
            end = time.time()
            return end - start
        
        # Run tests
        try:
            print(f"Running performance test (matrix size: {matrix_size}x{matrix_size}, iterations: {n_iterations})")
            
            # Run CPU test
            print("Testing CPU performance...", end='', flush=True)
            cpu_time = test_cpu()
            print(f" done in {cpu_time:.3f}s")
            
            # Run GPU test
            print("Testing GPU performance...", end='', flush=True)
            gpu_time = test_gpu()
            print(f" done in {gpu_time:.3f}s")
            
            # Compare results
            speedup = cpu_time / gpu_time if gpu_time > 0 else 0
            gpu_info['gpu_speedup'] = speedup
            
            if speedup > 1.5:
                print(f"✓ GPU acceleration CONFIRMED! ({speedup:.1f}x speedup)")
                gpu_info['acceleration_working'] = True
            else:
                print(f"⚠️ GPU acceleration NOT WORKING EFFECTIVELY ({speedup:.1f}x speedup)")
                print("  This suggests issues with your GPU setup or drivers.")
            
        except Exception as e:
            print(f"Error running performance test: {str(e)}")
            
        # Restore original flags
        os.environ['THEANO_FLAGS'] = old_flags
        
        # 3. Additional cuDNN specific checks
        if gpu_info['cudnn_available'] and not gpu_info['acceleration_working']:
            print("\n⚠️ cuDNN is detected but acceleration is not working effectively.")
            print("  This could indicate a version mismatch between CUDA and cuDNN.")
            
        if not gpu_info['cudnn_available']:
            # Determine which cuDNN version is needed based on Theano version
            if theano_version:
                version_major = int(theano_version.split('.')[0])
                if version_major >= 2:
                    print("\n⚠️ cuDNN NOT DETECTED. For Theano 2.0+, cuDNN 7.6 is required.")
                elif version_major >= 1:
                    print("\n⚠️ cuDNN NOT DETECTED. For Theano 1.0+, cuDNN 7.x is required.")
                else:
                    print("\n⚠️ cuDNN NOT DETECTED. For Theano 0.9, cuDNN 5.1 is required.")
            else:
                print("\n⚠️ cuDNN NOT DETECTED. Required for optimal GPU performance.")
                
            print("  Download cuDNN from: https://developer.nvidia.com/cudnn")
            print("  (NVIDIA developer account required)")
    
    return gpu_info

def check_gpu_availability():
    """
    Check if GPU acceleration is available and compatible with Theano/PyMC3.
    
    Returns:
        dict: Information about GPU availability and configuration
    """
    gpu_info = {
        'gpu_available': False,
        'cuda_available': False,
        'gpu_name': None,
        'gpu_memory': None,
        'cuda_version': None,
        'recommended_flags': {},
        'diagnostics': []
    }
    
    # Check if we're on Windows, Linux or Mac
    system = platform.system()
    gpu_info['system'] = system
    
    try:
        # Try to get NVIDIA GPU information using nvidia-smi
        if system == 'Windows':
            result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', 
                                  '--format=csv,noheader'], 
                                 capture_output=True, text=True, check=False)
        else:
            result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', 
                                  '--format=csv,noheader'], 
                                 capture_output=True, text=True, check=False)
        
        if result.returncode == 0 and result.stdout.strip():
            # NVIDIA GPU detected
            gpu_info['gpu_available'] = True
            gpu_data = result.stdout.strip().split(',')
            gpu_info['gpu_name'] = gpu_data[0].strip()
            gpu_info['gpu_memory'] = gpu_data[1].strip()
            gpu_info['driver_version'] = gpu_data[2].strip()
            gpu_info['diagnostics'].append(f"Found NVIDIA GPU: {gpu_info['gpu_name']} with {gpu_info['gpu_memory']}")
            
            # Try to detect CUDA version
            cuda_version_cmd = subprocess.run(['nvcc', '--version'], 
                                            capture_output=True, text=True, check=False)
            if cuda_version_cmd.returncode == 0:
                cuda_version_output = cuda_version_cmd.stdout
                import re
                version_match = re.search(r'release (\d+\.\d+)', cuda_version_output)
                if version_match:
                    gpu_info['cuda_version'] = version_match.group(1)
                    gpu_info['cuda_available'] = True
                    gpu_info['diagnostics'].append(f"CUDA version: {gpu_info['cuda_version']}")
            
            # Get recommended Theano flags based on GPU memory
            memory_str = gpu_info['gpu_memory']
            if 'MiB' in memory_str:
                memory_mb = int(memory_str.split('MiB')[0].strip())
                # Reserve 512MB for system
                usable_memory = max(512, memory_mb - 512)
                gpu_info['recommended_flags']['device'] = 'cuda'
                gpu_info['recommended_flags']['floatX'] = 'float32'
                gpu_info['recommended_flags']['fastmath'] = True
                gpu_info['recommended_flags']['optimizer_including'] = 'fusion'
                
                # Different configuration based on available memory
                if memory_mb > 8000:  # High-end GPU (>8GB)
                    gpu_info['diagnostics'].append("High-end GPU detected, optimizing for performance")
                    gpu_info['recommended_flags']['allow_gc'] = False
                    gpu_info['recommended_flags']['nvcc.fastmath'] = True
                else:  # Lower memory GPU
                    gpu_info['diagnostics'].append("Limited GPU memory detected, optimizing for stability")
                    gpu_info['recommended_flags']['allow_gc'] = True
        else:
            gpu_info['diagnostics'].append("No NVIDIA GPU detected via nvidia-smi")
            
        # Additional checks for PyMC3/Theano GPU compatibility
        try:
            import theano
            gpu_info['theano_version'] = theano.__version__
            
            # Check if GPU configuration is working in Theano
            if gpu_info['gpu_available']:
                # Temporarily set flags to test GPU
                old_flags = os.environ.get('THEANO_FLAGS', '')
                os.environ['THEANO_FLAGS'] = 'device=cuda,floatX=float32'
                try:
                    # Try to create a simple GPU operation
                    test_passed = False
                    import theano.tensor as tt
                    x = tt.matrix('x')
                    f = theano.function([x], x + 1)
                    test_value = np.ones((10, 10), dtype='float32')
                    result = f(test_value)
                    if np.all(result == test_value + 1):
                        test_passed = True
                    
                    if test_passed:
                        gpu_info['theano_gpu_ok'] = True
                        gpu_info['diagnostics'].append("Theano GPU test passed successfully")
                    else:
                        gpu_info['theano_gpu_ok'] = False
                        gpu_info['diagnostics'].append("Theano GPU test failed")
                except Exception as e:
                    gpu_info['theano_gpu_ok'] = False
                    gpu_info['diagnostics'].append(f"Theano GPU test error: {str(e)}")
                finally:
                    # Restore original flags
                    os.environ['THEANO_FLAGS'] = old_flags
        except ImportError:
            gpu_info['diagnostics'].append("Theano not installed or not importable")
            
    except Exception as e:
        gpu_info['diagnostics'].append(f"Error checking GPU: {str(e)}")
    
    # CPU information as fallback
    import multiprocessing
    gpu_info['cpu_count'] = multiprocessing.cpu_count()
    
    # Provide CUDA compatibility information for PyMC3/Theano
    gpu_info['cuda_compatibility'] = {
        'theano_2.0+': 'CUDA 10.1 or 10.2 with cuDNN 7.6',
        'theano_1.0+': 'CUDA 9.0, 9.1, or 9.2 with cuDNN 7.x',
        'theano_0.9': 'CUDA 8.0 with cuDNN 5.1',
        'pymc3_3.9+': 'Compatible with Theano 1.0+',
        'installation_note': 'Install specific CUDA toolkit from NVIDIA website'
    }
    
    return gpu_info

def get_cuda_requirement_info(gpu_info):
    """
    Print information about required CUDA version based on detected Theano version
    """
    try:
        import theano
        theano_version = theano.__version__
        version_major = int(theano_version.split('.')[0])
        # version_minor = int(theano_version.split('.')[1])
        
        print("\nCUDA Version Requirements for Theano/PyMC3:")
        print("-------------------------------------------")
        
        if version_major >= 2:
            print("- For Theano 2.0+: CUDA 10.1 or 10.2 with cuDNN 7.6")
            recommended_cuda = "10.2"
        elif version_major >= 1:
            print("- For Theano 1.0+: CUDA 9.0, 9.1, or 9.2 with cuDNN 7.x")
            recommended_cuda = "9.2"
        else:
            print("- For Theano 0.9: CUDA 8.0 with cuDNN 5.1")
            recommended_cuda = "8.0"
            
        print(f"\nYour Theano version: {theano_version}")
        print(f"Recommended CUDA version: {recommended_cuda}")
        
        if gpu_info.get('cuda_available'):
            detected_cuda = gpu_info.get('cuda_version')
            print(f"Detected CUDA version: {detected_cuda}")
            
            if detected_cuda:
                major_detected = detected_cuda.split('.')[0]
                major_recommended = recommended_cuda.split('.')[0]
                
                if major_detected == major_recommended:
                    print("✓ Your CUDA version is compatible with your Theano version")
                else:
                    print("⚠️ Your CUDA version might not be compatible with your Theano version.")
                    print(f"  Consider installing CUDA {recommended_cuda}")
        else:
            print("\nNo CUDA installation detected. To enable GPU acceleration:")
            print(f"1. Install CUDA {recommended_cuda} from NVIDIA website")
            print("2. Install compatible cuDNN library")
            print("3. Ensure the CUDA paths are properly set in your environment")
            
    except ImportError:
        print("Theano not installed. Cannot determine CUDA version requirements.")
    except Exception as e:
        print(f"Error determining CUDA requirements: {e}")

    # Also check for cuDNN and test actual acceleration
    gpu_info = check_cudnn_availability_and_test_gpu_acceleration(gpu_info)
    
    # Summary status
    print("\nGPU Acceleration Status:")
    print("------------------------")
    if gpu_info.get('acceleration_working', False):
        print("✓ GPU acceleration is WORKING")
        if gpu_info.get('gpu_speedup'):
            print(f"  Performance boost: {gpu_info.get('gpu_speedup', 0):.1f}x faster than CPU")
    else:
        print("✗ GPU acceleration is NOT WORKING")
        if gpu_info.get('gpu_available'):
            if not gpu_info.get('cuda_available'):
                print("  CUDA not available or not installed")
            elif not gpu_info.get('cudnn_available'):
                print("  cuDNN not available or not installed")
            else:
                print("  Configuration issue with PyMC3/Theano and GPU")
    
    return gpu_info

# Run the hardware check
has_gpu, gpu_name = check_gpu_hardware()

# Only if GPU is detected, proceed with software checks
if has_gpu:
    # Now check for CUDA and cuDNN compatibility
    gpu_info = check_gpu_availability()
    get_cuda_requirement_info(gpu_info)
else:
    print("\nSkipping CUDA/cuDNN checks since no compatible GPU was detected.")
    print("Your code will run using CPU only.")

gpu_info = check_gpu_availability()
get_cuda_requirement_info(gpu_info)
