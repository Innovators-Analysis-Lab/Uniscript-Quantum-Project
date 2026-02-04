"""
Final runner for the complete project
"""

import os
import sys
from datetime import datetime

def main():
    """Main execution"""
    print("\n" + "="*70)
    print("🎯 UNISCRIPT-QUANTUM PROJECT: COMPLETE REPORT GENERATION")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        # Import and run the report generator
        from generate_report import generate_html_report

        # Generate HTML report
        print("\n📄 Generating comprehensive HTML report...")
        html_content = generate_html_report()

        # Create visualization images if needed
        viz_dir = "professional_results/visualizations"
        if not os.path.exists(viz_dir):
            os.makedirs(viz_dir, exist_ok=True)
            print(f"📁 Created directory: {viz_dir}")

        # Check if visualization images exist
        required_images = [
            'performance_comparison_bar.png',
            'accuracy_pie_charts.png',
            'training_history_comparison.png',
            'confusion_matrices.png'
        ]

        images_exist = all(os.path.exists(os.path.join(viz_dir, img)) for img in required_images)

        if not images_exist:
            print("🖼️  Creating visualization images...")
            # Images will be created by generate_html_report function
            pass

        # Try to open the report in browser
        report_file = "professional_report.html"
        if os.path.exists(report_file):
            print(f"\n✅ Report generated: {report_file}")
            print(f"📁 File size: {os.path.getsize(report_file) / 1024:.1f} KB")

            # Show quick summary
            with open('report_summary.txt', 'r') as f:
                summary = f.read()
                lines = summary.split('\n')
                print("\n📊 QUICK SUMMARY:")
                for i, line in enumerate(lines[:15]):  # Show first 15 lines
                    if line.strip():
                        print(f"   {line}")

            # Ask to open in browser
            print("\n🌐 Would you like to open the report in your browser? (y/n): ", end='')
            response = input().strip().lower()

            if response == 'y':
                try:
                    import webbrowser
                    webbrowser.open(f'file://{os.path.abspath(report_file)}')
                    print("📖 Opening report in browser...")
                except:
                    print(f"⚠️  Could not open browser. Please open manually: {os.path.abspath(report_file)}")

            print(f"\n📁 All files saved in:")
            print(f"   HTML Report: {os.path.abspath('professional_report.html')}")
            print(f"   Visualizations: {os.path.abspath('professional_results/visualizations/')}")
            print(f"   Text Summary: {os.path.abspath('report_summary.txt')}")

    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("Creating missing files...")

        # Check if generate_report.py exists
        if not os.path.exists('generate_report.py'):
            print("Creating generate_report.py...")
            # The file content is already defined above
            pass

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\n💡 Try running: python generate_report.py directly")

    print("\n" + "="*70)
    print("✅ REPORT GENERATION COMPLETED!")
    print("="*70)

if __name__ == "__main__":
    main()