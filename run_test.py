"""
Simple script to run testing and visualization
"""

import subprocess
import sys


def run_command(command):
    """Run a shell command and print output"""
    print(f"\n🚀 Running: {command}")
    print("-" * 50)

    result = subprocess.run(command, shell=True, capture_output=True, text=True)

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print("ERROR OUTPUT:")
        print(result.stderr)

    return result.returncode


def main():
    print("\n" + "=" * 70)
    print("UNISCRIPT-QUANTUM PROJECT: TESTING PIPELINE")
    print("=" * 70)

    # Check if models are trained
    import os
    from config import Config

    config = Config()

    baseline_model_path = os.path.join(config.RESULTS_DIR, 'baseline', 'best_model.pth')
    proposed_model_path = os.path.join(config.RESULTS_DIR, 'proposed', 'best_model.pth')

    if not os.path.exists(baseline_model_path) or not os.path.exists(proposed_model_path):
        print("❌ Models not trained. Training models first...")
        print("\n" + "=" * 70)
        print("TRAINING MODELS")
        print("=" * 70)

        # Train models
        returncode = run_command("python main.py --mode train --model both --epochs 10")
        if returncode != 0:
            print("❌ Training failed!")
            sys.exit(1)

    print("\n" + "=" * 70)
    print("RUNNING TESTS")
    print("=" * 70)

    # Run tests
    returncode = run_command("python test.py")
    if returncode != 0:
        print("❌ Testing failed!")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    # Generate visualizations
    returncode = run_command("python visualize.py --mode auto")
    if returncode != 0:
        print("❌ Visualization generation failed!")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("✅ TESTING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    # Show where results are stored
    print("\n📁 RESULTS ARE AVAILABLE IN:")
    print(f"  Test Reports: {os.path.join(config.RESULTS_DIR, 'test_reports')}")
    print(f"  Visualizations: {os.path.join(config.RESULTS_DIR, 'visualizations')}")

    # Open the visualization index if possible
    viz_index = os.path.join(config.RESULTS_DIR, 'visualizations', 'index.html')
    if os.path.exists(viz_index):
        print(f"\n📊 Open visualization index in browser:")
        print(f"  file://{viz_index}")


if __name__ == "__main__":
    main()