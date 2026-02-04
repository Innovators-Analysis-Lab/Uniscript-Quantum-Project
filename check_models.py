# Quick diagnostic script - save as check_models.py
import os
import sys

print("🔍 Analyzing model files...")
print("=" * 60)

# Check baseline_model.py
print("\n1. Checking baseline_model.py...")
baseline_path = os.path.join(os.path.dirname(__file__), 'models', 'baseline_model.py')
if os.path.exists(baseline_path):
    with open(baseline_path, 'r') as f:
        content = f.read()

    # Check for class definitions
    class_names = []
    lines = content.split('\n')
    for line in lines:
        if 'class ' in line and ':' in line:
            class_name = line.split('class ')[1].split('(')[0].strip()
            class_names.append(class_name)

    print(f"   Found classes: {class_names}")

    # Check for CapsNetLSTM
    if 'CapsNetLSTM' in content:
        print("   ✅ CapsNetLSTM class found")
    else:
        print("   ❌ CapsNetLSTM class NOT found")
        # Check what class names exist
        print("   Looking for alternative class names...")
        for line in lines:
            if 'class ' in line:
                print(f"     - {line.strip()}")
else:
    print("   ❌ File not found at:", baseline_path)

# Check proposed_model.py
print("\n2. Checking proposed_model.py...")
proposed_path = os.path.join(os.path.dirname(__file__), 'models', 'proposed_model.py')
if os.path.exists(proposed_path):
    with open(proposed_path, 'r') as f:
        content = f.read()

    # Check for class definitions
    class_names = []
    lines = content.split('\n')
    for line in lines:
        if 'class ' in line and ':' in line:
            class_name = line.split('class ')[1].split('(')[0].strip()
            class_names.append(class_name)

    print(f"   Found classes: {class_names}")

    if 'UniScriptQuantumModel' in content:
        print("   ✅ UniScriptQuantumModel class found")
    else:
        print("   ❌ UniScriptQuantumModel class NOT found")
else:
    print("   ❌ File not found at:", proposed_path)

# Check __init__.py files
print("\n3. Checking for __init__.py files...")
models_dir = os.path.join(os.path.dirname(__file__), 'models')
if os.path.exists(models_dir):
    init_file = os.path.join(models_dir, '__init__.py')
    if os.path.exists(init_file):
        print("   ✅ models/__init__.py exists")
        with open(init_file, 'r') as f:
            print(f"   Content: {f.read().strip()}")
    else:
        print("   ❌ models/__init__.py missing - creating one...")
        with open(init_file, 'w') as f:
            f.write("from .baseline_model import CapsNetLSTM\n")
            f.write("from .proposed_model import UniScriptQuantumModel\n")
        print("   ✅ Created models/__init__.py")
else:
    print("   ❌ models directory not found")

print("\n" + "=" * 60)
print("Analysis complete.")