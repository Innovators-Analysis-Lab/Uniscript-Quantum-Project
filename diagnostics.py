# diagnostics.py
import os
import sys
import importlib


def analyze_visualization_module():
    """Analyze the visualization module structure"""
    print("🔍 Analyzing visualization.py...")
    print("=" * 60)

    # Path to visualization.py
    viz_path = os.path.join(os.path.dirname(__file__), 'utils', 'visualization.py')

    if not os.path.exists(viz_path):
        print(f"❌ File not found: {viz_path}")
        return False

    # Read the file
    with open(viz_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Check for class definitions
    class_names = []
    lines = content.split('\n')
    for i, line in enumerate(lines):
        if 'class ' in line and ':' in line:
            class_name = line.split('class ')[1].split('(')[0].strip()
            class_names.append(class_name)
            print(f"   Line {i + 1}: Found class '{class_name}'")

    print(f"\nTotal classes found: {class_names}")

    # Check for ModelVisualizer specifically
    if 'ModelVisualizer' in class_names:
        print("✅ ModelVisualizer class found in file")
    else:
        print("❌ ModelVisualizer class NOT found in file")

        # Check for similar class names
        similar = [c for c in class_names if 'Visual' in c or 'Viz' in c]
        if similar:
            print(f"   Similar class names found: {similar}")

    # Check imports at the top
    print("\nChecking imports in visualization.py...")
    import_lines = [line for line in lines[:50] if 'import ' in line or 'from ' in line]
    for line in import_lines:
        print(f"   {line.strip()}")

    # Check for missing imports
    required_imports = ['matplotlib', 'seaborn', 'numpy', 'sklearn']
    missing_imports = []
    for imp in required_imports:
        if imp not in content.lower():
            missing_imports.append(imp)

    if missing_imports:
        print(f"\n⚠️  Missing imports: {missing_imports}")

    return 'ModelVisualizer' in class_names


def check_module_structure():
    """Check the utils module structure"""
    print("\n🔍 Checking utils module structure...")
    print("=" * 60)

    utils_dir = os.path.join(os.path.dirname(__file__), 'utils')

    if not os.path.exists(utils_dir):
        print(f"❌ utils directory not found: {utils_dir}")
        return False

    # List files
    files = os.listdir(utils_dir)
    print(f"Files in utils directory: {files}")

    # Check for __init__.py
    init_file = os.path.join(utils_dir, '__init__.py')
    if os.path.exists(init_file):
        print("✅ utils/__init__.py exists")
        with open(init_file, 'r') as f:
            content = f.read()
            print(f"Content:\n{content}")
    else:
        print("⚠️  utils/__init__.py not found")

    return True


def test_import_directly():
    """Try to import visualization module directly"""
    print("\n🔧 Testing direct import...")
    print("=" * 60)

    try:
        # Add utils to path
        utils_dir = os.path.join(os.path.dirname(__file__), 'utils')
        sys.path.insert(0, utils_dir)

        # Try to import
        import visualization
        print("✅ Successfully imported visualization module")

        # List available attributes
        print(f"\nAvailable attributes in visualization module:")
        attrs = [attr for attr in dir(visualization) if not attr.startswith('_')]
        for attr in attrs:
            print(f"  - {attr}")

        # Check if ModelVisualizer exists
        if hasattr(visualization, 'ModelVisualizer'):
            print("\n✅ ModelVisualizer class is available")
            return True
        else:
            print("\n❌ ModelVisualizer class not found in module")
            return False

    except ImportError as e:
        print(f"❌ ImportError: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    print("\n" + "=" * 60)
    print("VISUALIZATION MODULE DIAGNOSTICS")
    print("=" * 60)

    # Step 1: Analyze the file
    file_ok = analyze_visualization_module()

    # Step 2: Check module structure
    structure_ok = check_module_structure()

    # Step 3: Test import
    import_ok = test_import_directly()

    print("\n" + "=" * 60)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 60)

    if file_ok and import_ok:
        print("✅ All checks passed!")
        print("\nRecommendation: The issue might be in how verify_models.py imports.")
    elif file_ok and not import_ok:
        print("⚠️  File has ModelVisualizer but import fails")
        print("\nRecommendation: Check for import errors or dependencies")
    else:
        print("❌ ModelVisualizer not found in file")
        print("\nRecommendation: Need to create/fix visualization.py")

    return file_ok and import_ok


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)