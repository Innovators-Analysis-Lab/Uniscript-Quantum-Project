"""
Complete Pipeline: Generate Results and HTML Report
"""

import os
import sys
from datetime import datetime

def print_banner():
    print("\n" + "="*80)
    print("🚀 UNISCRIPT-QUANTUM COMPLETE PIPELINE")
    print("="*80)
    print("Generating results, visualizations, and comprehensive HTML report")

def main():
    print_banner()
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        # Step 1: Generate visualizations (using the simplified version)
        print("\n1️⃣  Generating visualizations...")
        from run_project import main as generate_viz
        generate_viz()

        # Step 2: Generate HTML report
        print("\n2️⃣  Generating HTML report...")
        from generate_html_report import main as generate_report
        generate_report()

        print("\n" + "="*80)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)

        # Show summary
        from professional_config import ProfessionalConfig
        config = ProfessionalConfig()

        print(f"\n📁 Output Files Generated:")
        print(f"   Visualizations: {config.VISUALIZATION_DIR}/")
        print(f"   HTML Report: {os.path.join(config.RESULTS_DIR, 'html_report/comprehensive_report.html')}")
        print(f"   JSON Report: {os.path.join(config.RESULTS_DIR, 'comprehensive_report.json')}")

        print(f"\n📋 Open the HTML report to view:")
        print(f"   - Methodology comparison tables")
        print(f"   - Technical advantages analysis")
        print(f"   - All visualizations")
        print(f"   - FAQ with detailed answer")
        print(f"   - Interactive results")

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()