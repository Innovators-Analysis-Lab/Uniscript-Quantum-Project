"""
Simple one-click runner for the project
"""

import os
import sys

print("\n" + "="*70)
print("🚀 UniScript-Quantum Project - One Click Runner")
print("="*70)

# Make sure all required files exist
required_files = ['generate_report.py']
missing_files = []

for file in required_files:
    if not os.path.exists(file):
        missing_files.append(file)

if missing_files:
    print(f"❌ Missing files: {missing_files}")
    print("Creating required files...")

    # Create generate_report.py if missing
    if 'generate_report.py' in missing_files:
        with open('generate_report.py', 'w') as f:
            f.write('''
# This is a placeholder - the actual content is provided above
print("Please copy the complete generate_report.py content from the instructions")
''')
        print("✅ Created generate_report.py placeholder")

# Run the report generator
try:
    # Add current directory to path
    sys.path.append('.')

    from generate_report import generate_html_report

    print("\n📊 Generating professional report...")
    generate_html_report()

    print("\n" + "="*70)
    print("✅ SUCCESS! Your report has been generated.")
    print("="*70)
    print("\n📁 Generated files:")
    print("   1. professional_report.html - Complete HTML report")
    print("   2. report_summary.txt - Text summary of results")
    print("   3. professional_results/visualizations/ - All graphs")

    # Show the report location
    report_path = os.path.abspath('professional_report.html')
    print(f"\n📍 Open this file in your browser: {report_path}")

    # Try to open automatically
    try:
        import webbrowser
        webbrowser.open(f'file://{report_path}')
        print("🌐 Opening report in browser...")
    except:
        print("⚠️  Could not open browser automatically.")
        print("   Please open the HTML file manually.")

except ImportError:
    print("\n❌ Please ensure generate_report.py contains the complete code.")
    print("   Copy the code from the instructions above.")
except Exception as e:
    print(f"\n❌ Error: {e}")

input("\nPress Enter to exit...")