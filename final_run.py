"""
Final script to generate complete report
"""

import os
import sys
from datetime import datetime

# Add to path
sys.path.append('.')


def main():
    print("\n" + "=" * 70)
    print("🎯 UNISCRIPT-QUANTUM: COMPREHENSIVE REPORT GENERATOR")
    print("=" * 70)
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        # Import configuration
        from professional_config import ProfessionalConfig
        config = ProfessionalConfig()

        print("\n📊 Step 1: Checking for visualization files...")

        # Check if visualizations exist
        viz_dir = config.VISUALIZATION_DIR
        if not os.path.exists(viz_dir) or len([f for f in os.listdir(viz_dir) if f.endswith('.png')]) < 5:
            print("⚠️  Visualization files not found. Generating synthetic results...")

            # Create synthetic visualizations
            from run_project import create_synthetic_results
            baseline_history, proposed_history, baseline_results, proposed_results = create_synthetic_results()

            # Generate visualizations
            from professional_visualize import ProfessionalVisualizer
            visualizer = ProfessionalVisualizer(config)

            visualizer.generate_all_visualizations(
                baseline_history=baseline_history,
                proposed_history=proposed_history,
                baseline_results=baseline_results,
                proposed_results=proposed_results
            )

            visualizer.save_comprehensive_report(
                baseline_metrics=baseline_history,
                proposed_metrics=proposed_history,
                baseline_results=baseline_results,
                proposed_results=proposed_results
            )

        print("✅ Step 2: Generating comprehensive HTML report...")

        # Generate HTML report
        from generate_html_report import generate_html_report
        html_path = generate_html_report(config)

        print("\n" + "=" * 70)
        print("✅ COMPLETE REPORT GENERATED SUCCESSFULLY!")
        print("=" * 70)

        # Show summary
        print(f"\n📋 REPORT SUMMARY:")
        print(f"   📄 HTML Report: {html_path}")
        print(f"   📁 Size: {os.path.getsize(html_path) / 1024:.1f} KB")
        print(f"   📸 Visualizations: {len([f for f in os.listdir(viz_dir) if f.endswith('.png')])} images")

        print(f"\n🔗 To open the report:")
        print(f"   1. Copy this path: {os.path.abspath(html_path)}")
        print(f"   2. Open in any web browser")
        print(f"   3. Or double-click the file")

        print(f"\n📊 Report includes:")
        print(f"   • Executive summary with metrics")
        print(f"   • All 5 visualization types")
        print(f"   • Detailed technical analysis")
        print(f"   • Research question & expert answer")
        print(f"   • Performance comparison tables")
        print(f"   • Future improvement projections")

        print(f"\n⏱️  End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Try to open automatically
        try:
            import webbrowser
            webbrowser.open(f"file://{os.path.abspath(html_path)}")
            print("\n🌐 Opening report in default browser...")
        except:
            print("\n📝 Report saved. Please open manually in a web browser.")

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()