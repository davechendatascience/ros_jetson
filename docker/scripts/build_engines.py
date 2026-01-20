#!/usr/bin/env python3
import os
import subprocess
import glob

# Determine project root relative to this script
# Assumes script is in <project>/docker/scripts/ or <project>/scripts/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
TRTEXEC_PATH = "/usr/src/tensorrt/bin/trtexec"

def build_trt_engine(onnx_path):
    trt_path = onnx_path.replace(".onnx", ".trt")
    
    if os.path.exists(trt_path):
        print(f"Engine {trt_path} already exists. Skipping build.")
        return

    print(f"Building TensorRT engine for {onnx_path}...")
    
    # Construct trtexec command
    # Using --fp16 for performance on Jetson
    cmd = [
        TRTEXEC_PATH,
        f"--onnx={onnx_path}",
        f"--saveEngine={trt_path}",
        "--fp16"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    try:
        subprocess.check_call(cmd)
        print(f"Successfully built {trt_path}")
    except subprocess.CalledProcessError as e:
        print(f"Failed to build engine: {e}")
    except FileNotFoundError:
        print(f"Error: trtexec not found at {TRTEXEC_PATH}. Is TensorRT installed?")

def main():
    if not os.path.exists(MODELS_DIR):
        print(f"Models directory {MODELS_DIR} not found. Ensure volume is mounted correctly.")
        return

    print("----- Starting Model Build Pipeline -----")
    print("Scanning for .onnx files...")

    # Scan for .onnx files and build engines
    onnx_files = glob.glob(os.path.join(MODELS_DIR, "**/*.onnx"), recursive=True)
    
    if not onnx_files:
        print("No .onnx files found.")
    
    for onnx_file in onnx_files:
        build_trt_engine(onnx_file)
        
    print("----- Model Build Pipeline Completed -----")

if __name__ == "__main__":
    main()
