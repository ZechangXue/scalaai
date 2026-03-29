#!/usr/bin/env python3
"""
Verify LLM Module Installation
Quick check for dependencies and configuration
"""
import sys
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed"""
    print("="*80)
    print("Checking LLM Module Dependencies")
    print("="*80)
    
    required_packages = {
        'openai': 'OpenAI API client',
        'dotenv': 'Environment management',
        'numpy': 'Numerical processing',
        'cv2': 'OpenCV',
        'tqdm': 'Progress bars'
    }
    
    missing = []
    
    for package, description in required_packages.items():
        try:
            if package == 'cv2':
                import cv2
            elif package == 'dotenv':
                import dotenv
            else:
                __import__(package)
            print(f"[OK] {package:15s} - {description}")
        except ImportError:
            print(f"[MISSING] {package:15s} - {description}")
            missing.append(package)
    
    return len(missing) == 0

def check_api_key():
    """Check if API key is configured"""
    print("\n" + "="*80)
    print("Checking API Configuration")
    print("="*80)
    
    env_file = Path(".env")
    
    if not env_file.exists():
        print("[ERROR] .env file not found")
        print("   Please copy .env.template to .env and add your API key")
        return False
    
    print("[OK] .env file exists")
    
    # Try to load
    try:
        from dotenv import load_dotenv
        import os
        load_dotenv()
        
        api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            print("[WARNING] OPENAI_API_KEY not set in .env")
            print("   Add: OPENAI_API_KEY=sk-your-key-here")
            return False
        
        if api_key == "your_key_here" or api_key == "sk-your-key-here":
            print("[WARNING] OPENAI_API_KEY is still placeholder")
            print("   Replace with your actual API key")
            return False
        
        print(f"[OK] OPENAI_API_KEY configured ({api_key[:10]}...)")
        return True
        
    except Exception as e:
        print(f"[ERROR] Error loading .env: {e}")
        return False

def check_directories():
    """Check if required directories exist"""
    print("\n" + "="*80)
    print("Checking Directory Structure")
    print("="*80)
    
    required_dirs = [
        "llm",
        "llm/outputs",
        "llm/cache"
    ]
    
    all_exist = True
    
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"[OK] {dir_path}")
        else:
            print(f"[INFO] {dir_path} (will be created automatically)")
            all_exist = False
    
    return all_exist

def check_module_imports():
    """Check if LLM module components can be imported"""
    print("\n" + "="*80)
    print("Checking LLM Module Components")
    print("="*80)
    
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    components = [
        ('llm.config', 'LLMConfig'),
        ('llm.state_exporter', 'VideoStateExporter'),
        ('llm.frame_selector', 'FrameSelector'),
        ('llm.llm_interpreter', 'LLMInterpreter')
    ]
    
    all_ok = True
    
    for module_name, class_name in components:
        try:
            module = __import__(module_name, fromlist=[class_name])
            getattr(module, class_name)
            print(f"[OK] {module_name:30s} - {class_name}")
        except Exception as e:
            print(f"[ERROR] {module_name:30s} - Error: {e}")
            all_ok = False
    
    return all_ok

def main():
    """Run all checks"""
    print("\nDeepSurg-AI LLM Module Verification\n")
    
    results = {
        "Dependencies": check_dependencies(),
        "API Configuration": check_api_key(),
        "Directories": check_directories(),
        "Module Imports": check_module_imports()
    }
    
    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)
    
    for check_name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{check_name:20s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*80)
    
    if all_passed:
        print("[OK] All checks passed! LLM module is ready to use.")
        print("\nNext steps:")
        print("  python llm/llm_ask_optimized.py \\")
        print("      --video Lap-Ar-3_IMV_segment2_18-45_to_19-00_demo \\")
        print("      --interactive \\")
        print("      --show-frame")
    else:
        print("[WARNING] Some checks failed. Please address the issues above.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r llm/requirements.txt")
        print("  - Create .env file: cp .env.template .env")
        print("  - Add API key to .env: OPENAI_API_KEY=sk-...")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

