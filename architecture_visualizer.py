import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.patches import Rectangle, Circle, Arrow, FancyBboxPatch, Polygon
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as path_effects


class UniScriptQuantumVisualizer:
    def __init__(self):
        """Initialize the visualizer with proper color scheme and settings"""
        # Create output directory
        self.output_dir = "architecture_diagrams"
        os.makedirs(self.output_dir, exist_ok=True)

        # Set font to avoid Unicode warnings
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
        plt.rcParams['axes.unicode_minus'] = False

        # Quantum-inspired color palette
        self.colors = {
            'input': '#3B82F6',  # Quantum Blue
            'multi_scale': '#10B981',  # Quantum Green
            'quantum': '#8B5CF6',  # Quantum Purple
            'attention': '#06B6D4',  # Quantum Cyan
            'output': '#EF4444',  # Quantum Red
            'highlight': '#00FF88',  # Quantum Neon
            'bg_dark': '#0F172A',  # Dark background
            'bg_light': '#1E293B',  # Light background
            'text': '#E2E8F0',  # Text color
            'grid': '#334155'  # Grid color
        }

        # Model specifications from research paper
        self.model_config = {
            'input_size': (64, 64),
            'multi_scales': [(3, 3), (5, 5), (7, 7)],
            'quantum_qubits': 8,
            'attention_heads': 8,
            'output_tasks': ['Character Recognition', 'Script Identification', 'Degradation Level'],
            'feature_maps': 128
        }

        print(f"UniScript-Quantum Visualizer initialized")
        print(f"Output directory: {self.output_dir}")

    def create_all_diagrams(self):
        """Create all required architecture diagrams"""
        print("\n" + "=" * 60)
        print("CREATING UNISCRIPT-QUANTUM ARCHITECTURE DIAGRAMS")
        print("=" * 60)

        diagrams = [
            ("Overall Architecture Overview", self.create_overall_architecture),
            ("Image Analysis Pipeline", self.create_analysis_pipeline_simple),
            ("Multi-Scale Feature Extraction", self.create_multi_scale_diagram_fixed),
            ("Quantum-Inspired Processing", self.create_quantum_processing_fixed),
            ("Attention Mechanism", self.create_attention_mechanism_fixed),
            ("Multi-Task Learning", self.create_multi_task_diagram_fixed)
        ]

        for name, func in diagrams:
            print(f"\nCreating: {name}")
            try:
                fig = func()
                filename = name.lower().replace(' ', '_').replace('-', '_') + '.png'
                filepath = os.path.join(self.output_dir, filename)
                fig.savefig(filepath, dpi=300, bbox_inches='tight',
                            facecolor=fig.get_facecolor())
                print(f"  ✓ Saved: {filename}")
                plt.close(fig)
            except Exception as e:
                print(f"  ✗ Error: {e}")

        print("\n" + "=" * 60)
        print(f"All diagrams saved in: {self.output_dir}")
        print("=" * 60)

        # Create summary README with ASCII only
        self.create_readme_simple()

    def create_readme_simple(self):
        """Create a README file with ASCII only"""
        readme_content = """# UniScript-Quantum Architecture Diagrams

This directory contains visualizations of the UniScript-Quantum model architecture for multi-script character recognition.

## Generated Diagrams:

1. **overall_architecture_overview.png**
   - Complete architectural overview showing all components
   - Input -> Multi-Scale CNN -> Quantum Layer -> Transformer -> Output Heads
   - Shows data flow and interconnections

2. **image_analysis_pipeline_simple.png**
   - Step-by-step image processing pipeline
   - How images are analyzed at each stage
   - Detailed processing steps with visual examples

3. **multi_scale_feature_extraction_fixed.png**
   - Detailed view of multi-scale feature extraction
   - Shows 3x3, 5x5, 7x7 convolution kernels
   - Feature map generation and fusion

4. **quantum_inspired_processing_fixed.png**
   - Visualization of quantum-inspired layers
   - Feature entanglement and superposition
   - Quantum circuit representation

5. **attention_mechanism_fixed.png**
   - Self-attention mechanism visualization
   - Query-Key-Value attention heads
   - Global context understanding

6. **multi_task_learning_fixed.png**
   - Multi-task learning architecture
   - Parallel classification tasks
   - Task-specific feature sharing

## Model Specifications (from Research Paper):
- Input: 64x64 character images
- Multi-Scale CNN: 3x3, 5x5, 7x7 kernels
- Quantum Layer: 8-qubit inspired entanglement
- Transformer: 8 attention heads
- Output: Character + Script + Degradation classification
- Dataset: 35,000 images across 7 script families

## Color Legend:
- Blue (#3B82F6): Input Processing
- Green (#10B981): Multi-Scale Features
- Purple (#8B5CF6): Quantum Layers
- Cyan (#06B6D4): Attention Mechanisms
- Red (#EF4444): Output Classification
- Neon Green (#00FF88): Feature Fusion

## Usage in Research Paper:
These diagrams illustrate the innovative architecture of UniScript-Quantum model, demonstrating:
1. Quantum-inspired feature learning
2. Multi-scale document understanding
3. Degradation-aware processing
4. Cross-lingual script recognition

---
Generated by UniScript-Quantum Research Project
Date: January 2026
"""

        with open(os.path.join(self.output_dir, "README.md"), 'w', encoding='utf-8') as f:
            f.write(readme_content)

    def create_overall_architecture(self):
        """Create overall architecture overview diagram"""
        fig = plt.figure(figsize=(16, 8))
        fig.patch.set_facecolor(self.colors['bg_dark'])

        gs = gridspec.GridSpec(1, 1, figure=fig)
        ax = fig.add_subplot(gs[0])
        ax.set_facecolor(self.colors['bg_dark'])
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 10)
        ax.axis('off')

        # Title
        ax.text(8, 9.5, 'UniScript-Quantum: Overall Architecture',
                fontsize=18, fontweight='bold', ha='center',
                color=self.colors['text'])
        ax.text(8, 9.0, 'Multi-Script Character Recognition with Quantum-Inspired Learning',
                fontsize=12, ha='center', color=self.colors['text'], alpha=0.8)

        # Main components
        components = [
            ('Input\nLayer', 2, 6, self.colors['input'], 'Character Images\n64x64 pixels\n7 Script Families'),
            ('Multi-Scale\nCNN', 5, 6, self.colors['multi_scale'],
             '3x3, 5x5, 7x7 kernels\n128 feature maps\nMulti-resolution'),
            ('Quantum\nEntanglement\nLayer', 8, 6, self.colors['quantum'],
             '8-qubit inspired\nFeature superposition\nEntangled representations'),
            ('Transformer\nAttention', 11, 6, self.colors['attention'],
             '8 attention heads\nGlobal context\nSelf-attention'),
            ('Multi-Task\nOutput', 14, 6, self.colors['output'],
             'Character recognition\nScript identification\nDegradation level')
        ]

        # Draw components
        for name, x, y, color, description in components:
            # Component box
            box_width = 2.5 if 'Quantum' in name else 2.0
            box_height = 2.0 if 'Quantum' in name else 1.5

            box = FancyBboxPatch((x - box_width / 2, y - box_height / 2),
                                 box_width, box_height,
                                 boxstyle="round,pad=0.1",
                                 facecolor=color,
                                 edgecolor=color,
                                 alpha=0.15,
                                 linewidth=2)
            ax.add_patch(box)

            # Component name
            ax.text(x, y + 0.3, name, ha='center', va='center',
                    fontsize=11, fontweight='bold', color=color)

            # Component description
            ax.text(x, y - 0.3, description, ha='center', va='center',
                    fontsize=8, color=self.colors['text'], alpha=0.8)

            # Use simple symbols instead of emojis
            if 'Input' in name:
                ax.text(x, y + 0.6, 'IN', fontsize=14, ha='center', va='center',
                        fontweight='bold', color=color)
            elif 'CNN' in name:
                ax.text(x, y + 0.6, 'CNN', fontsize=14, ha='center', va='center',
                        fontweight='bold', color=color)
            elif 'Quantum' in name:
                ax.text(x, y + 0.6, 'Q', fontsize=16, ha='center', va='center',
                        fontweight='bold', color=color)
            elif 'Attention' in name:
                ax.text(x, y + 0.6, 'A', fontsize=14, ha='center', va='center',
                        fontweight='bold', color=color)
            elif 'Output' in name:
                ax.text(x, y + 0.6, 'OUT', fontsize=12, ha='center', va='center',
                        fontweight='bold', color=color)

        # Draw connecting arrows
        for i in range(len(components) - 1):
            x1, y1 = components[i][1] + 1.0, components[i][2]
            x2, y2 = components[i + 1][1] - 1.0, components[i + 1][2]

            # Arrow
            arrow = Arrow(x1, y1, x2 - x1, 0, width=0.05,
                          facecolor=self.colors['highlight'],
                          edgecolor=self.colors['highlight'])
            ax.add_patch(arrow)

            # Data flow label
            flow_labels = ['Raw Image', 'Features', 'Entangled Features',
                           'Context Features', 'Predictions']
            ax.text((x1 + x2) / 2, y1 + 0.2, flow_labels[i],
                    ha='center', va='center', fontsize=9,
                    color=self.colors['highlight'], fontweight='bold')

        # Add quantum circuit representation
        self._draw_quantum_circuit(ax, 8, 3.5)

        # Add multi-scale visualization
        self._draw_multi_scale_viz(ax, 5, 3.5)

        # Add attention visualization
        self._draw_attention_viz(ax, 11, 3.5)

        # Key metrics from research
        metrics = [
            ("Accuracy", "89.76%", "+11.34%"),
            ("Scripts", "7 Families", "Universal"),
            ("Degradation", "4 Levels", "Aware"),
            ("Speed", "Real-time", "Optimized")
        ]

        y_pos = 1.5
        for i, (metric, value, improvement) in enumerate(metrics):
            x_pos = 3 + i * 3.5
            # Metric box
            metric_box = Rectangle((x_pos - 1.5, y_pos - 0.5), 3.0, 1.0,
                                   facecolor=self.colors['bg_light'],
                                   edgecolor=self.colors['grid'],
                                   linewidth=1,
                                   alpha=0.3)
            ax.add_patch(metric_box)

            ax.text(x_pos, y_pos + 0.2, metric, ha='center', va='center',
                    fontsize=10, color=self.colors['text'])
            ax.text(x_pos, y_pos - 0.1, value, ha='center', va='center',
                    fontsize=12, fontweight='bold', color=self.colors['highlight'])
            ax.text(x_pos, y_pos - 0.3, improvement, ha='center', va='center',
                    fontsize=8, color=self.colors['text'], alpha=0.7)

        plt.tight_layout()
        return fig

    def create_analysis_pipeline_simple(self):
        """Create simplified image analysis pipeline diagram"""
        fig = plt.figure(figsize=(14, 10))
        fig.patch.set_facecolor(self.colors['bg_dark'])

        gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1, 1])

        # Title
        fig.suptitle('Image Analysis Pipeline: Step-by-Step Processing',
                     fontsize=16, fontweight='bold', color=self.colors['text'], y=0.98)

        # Example processing stages
        stages = [
            ('Input\nCharacter', 'I', self.colors['input'], 'Raw image input\n64x64 pixels'),
            ('Preprocessing', 'P', self.colors['multi_scale'], 'Normalization\nNoise reduction'),
            ('Feature\nExtraction', 'F', self.colors['quantum'], 'Multi-scale\nfeature learning'),
            ('Quantum\nProcessing', 'Q', self.colors['attention'], 'Entangled\nrepresentations'),
            ('Attention', 'A', self.colors['output'], 'Global\ncontext'),
            ('Classification', 'C', self.colors['highlight'], 'Multi-task\noutput')
        ]

        for idx, (stage_name, symbol, color, desc) in enumerate(stages):
            ax = fig.add_subplot(gs[idx // 3, idx % 3])
            ax.set_facecolor(self.colors['bg_dark'])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')

            # Stage symbol in center
            circle = Circle((0.5, 0.65), 0.15,
                            facecolor=color,
                            edgecolor=color,
                            alpha=0.2,
                            linewidth=2)
            ax.add_patch(circle)
            ax.text(0.5, 0.65, symbol, fontsize=24, ha='center', va='center',
                    color=color, fontweight='bold')

            # Stage name
            ax.text(0.5, 0.85, stage_name, ha='center', va='center',
                    fontsize=11, fontweight='bold', color=self.colors['text'])

            # Description
            ax.text(0.5, 0.4, desc, ha='center', va='center',
                    fontsize=9, color=self.colors['text'], alpha=0.8, style='italic')

            # Processing flow indicator
            if idx < len(stages) - 1:
                ax.text(0.9, 0.65, '→', fontsize=20, ha='center', va='center',
                        color=self.colors['highlight'])

            # Add internal processing visualization
            if 'Feature' in stage_name:
                # Draw small feature grid
                for i in range(3):
                    for j in range(3):
                        cell = Rectangle((0.35 + i * 0.1, 0.55 + j * 0.05), 0.08, 0.04,
                                         facecolor=color, alpha=0.3 + (i + j) * 0.05)
                        ax.add_patch(cell)
            elif 'Quantum' in stage_name:
                # Draw quantum symbol
                ax.text(0.5, 0.5, 'Ψ', fontsize=18, ha='center', va='center',
                        color=color, fontweight='bold')
            elif 'Attention' in stage_name:
                # Draw attention rays
                center_x, center_y = 0.5, 0.65
                for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                    x = center_x + 0.12 * np.cos(angle)
                    y = center_y + 0.12 * np.sin(angle)
                    ax.plot([center_x, x], [center_y, y],
                            color=color, alpha=0.4, linewidth=1)

        plt.tight_layout()
        return fig

    def create_multi_scale_diagram_fixed(self):
        """Create multi-scale feature extraction diagram with fixed alpha values"""
        fig = plt.figure(figsize=(12, 8))
        fig.patch.set_facecolor(self.colors['bg_dark'])

        gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.2, 1])

        # Main title
        fig.suptitle('Multi-Scale Feature Extraction Architecture',
                     fontsize=16, fontweight='bold', color=self.colors['text'], y=0.98)

        # Character input
        ax_char = fig.add_subplot(gs[0, 0])
        ax_char.set_facecolor(self.colors['bg_dark'])
        ax_char.set_xlim(0, 1)
        ax_char.set_ylim(0, 1)
        ax_char.axis('off')

        # Use simple letter instead of Chinese character
        ax_char.text(0.5, 0.7, 'A', fontsize=48, ha='center', va='center',
                     color=self.colors['multi_scale'], fontweight='bold')
        ax_char.text(0.5, 0.4, 'Input Character\n64x64 pixels',
                     ha='center', va='center', fontsize=10, color=self.colors['text'])

        # Pixel grid
        for i in range(8):
            for j in range(8):
                intensity = 0.3 + 0.4 * abs(np.sin(i * 0.5 + j * 0.5))
                pixel = Rectangle((0.1 + i * 0.1, 0.1 + j * 0.1), 0.08, 0.08,
                                  facecolor=self.colors['multi_scale'],
                                  edgecolor=self.colors['multi_scale'],
                                  alpha=min(0.9, max(0.1, intensity)))
                ax_char.add_patch(pixel)

        # Multi-scale convolution
        ax_conv = fig.add_subplot(gs[0, 1])
        ax_conv.set_facecolor(self.colors['bg_dark'])
        ax_conv.set_xlim(0, 1)
        ax_conv.set_ylim(0, 1)
        ax_conv.axis('off')

        # Three scale kernels
        scales = [('3x3\nFine Details', 0.2, 0.7, 3),
                  ('5x5\nMedium Features', 0.5, 0.7, 5),
                  ('7x7\nGlobal Structure', 0.8, 0.7, 7)]

        for label, x, y, size in scales:
            # Kernel grid
            cell_size = 0.06 if size == 3 else (0.045 if size == 5 else 0.035)
            offset = cell_size * size / 2

            for i in range(size):
                for j in range(size):
                    alpha = 0.3 + (i + j) * 0.05
                    cell = Rectangle((x - offset + i * cell_size,
                                      y - offset + j * cell_size),
                                     cell_size * 0.9, cell_size * 0.9,
                                     facecolor=self.colors['multi_scale'],
                                     edgecolor=self.colors['multi_scale'],
                                     alpha=min(0.9, alpha))
                    ax_conv.add_patch(cell)

            ax_conv.text(x, y - offset - 0.05, label, ha='center', va='top',
                         fontsize=8, color=self.colors['text'])

        # Feature map fusion
        ax_fusion = fig.add_subplot(gs[1, :])
        ax_fusion.set_facecolor(self.colors['bg_dark'])
        ax_fusion.set_xlim(0, 1)
        ax_fusion.set_ylim(0, 1)
        ax_fusion.axis('off')

        # Three feature maps converging
        feature_sources = [(0.2, 0.8), (0.5, 0.8), (0.8, 0.8)]
        fusion_point = (0.5, 0.4)

        for i, (sx, sy) in enumerate(feature_sources):
            # Feature map
            feature_map = Rectangle((sx - 0.08, sy - 0.08), 0.16, 0.16,
                                    facecolor=self.colors['multi_scale'],
                                    edgecolor=self.colors['multi_scale'],
                                    alpha=0.4)
            ax_fusion.add_patch(feature_map)

            # Internal grid
            for fi in range(3):
                for fj in range(3):
                    alpha = 0.4 + (fi + fj) * 0.1
                    cell = Rectangle((sx - 0.07 + fi * 0.05, sy - 0.07 + fj * 0.05),
                                     0.04, 0.04,
                                     facecolor=self.colors['multi_scale'],
                                     edgecolor=self.colors['multi_scale'],
                                     alpha=min(0.9, alpha))
                    ax_fusion.add_patch(cell)

            # Connection to fusion
            ax_fusion.plot([sx, fusion_point[0]], [sy - 0.08, fusion_point[1] + 0.1],
                           color=self.colors['multi_scale'], linewidth=2, alpha=0.5)

            # Scale label
            scale_labels = ['Fine', 'Medium', 'Coarse']
            ax_fusion.text(sx, sy + 0.1, scale_labels[i], ha='center', va='center',
                           fontsize=9, color=self.colors['text'], fontweight='bold')

        # Fusion point
        fusion_circle = Circle(fusion_point, 0.1,
                               facecolor=self.colors['highlight'],
                               edgecolor=self.colors['highlight'],
                               alpha=0.3)
        ax_fusion.add_patch(fusion_circle)
        ax_fusion.text(fusion_point[0], fusion_point[1], 'Fusion', ha='center', va='center',
                       fontsize=11, fontweight='bold', color=self.colors['highlight'])

        # Output feature
        output_feature = Rectangle((fusion_point[0] - 0.15, fusion_point[1] - 0.5),
                                   0.3, 0.2,
                                   facecolor=self.colors['multi_scale'],
                                   edgecolor=self.colors['multi_scale'],
                                   alpha=0.6)
        ax_fusion.add_patch(output_feature)
        ax_fusion.text(fusion_point[0], fusion_point[1] - 0.4, 'Fused Features',
                       ha='center', va='center', fontsize=10, color=self.colors['text'])

        plt.tight_layout()
        return fig

    def create_quantum_processing_fixed(self):
        """Create quantum-inspired processing diagram with fixed math text"""
        fig = plt.figure(figsize=(12, 8))
        fig.patch.set_facecolor(self.colors['bg_dark'])

        gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1, 1], height_ratios=[1, 1])

        # Title
        fig.suptitle('Quantum-Inspired Feature Processing',
                     fontsize=16, fontweight='bold', color=self.colors['text'], y=0.98)

        # Quantum circuit diagram
        ax_circuit = fig.add_subplot(gs[0, 0])
        ax_circuit.set_facecolor(self.colors['bg_dark'])
        ax_circuit.set_xlim(0, 1)
        ax_circuit.set_ylim(0, 1)
        ax_circuit.axis('off')

        ax_circuit.text(0.5, 0.9, 'Quantum Circuit Simulation', ha='center', va='center',
                        fontsize=12, fontweight='bold', color=self.colors['quantum'])

        # Draw quantum circuit
        n_qubits = 4
        qubit_spacing = 0.15

        for i in range(n_qubits):
            y = 0.7 - i * qubit_spacing

            # Qubit line
            ax_circuit.plot([0.1, 0.9], [y, y], color=self.colors['quantum'],
                            linewidth=2, alpha=0.7)

            # Qubit start
            start_circle = Circle((0.1, y), 0.02,
                                  facecolor=self.colors['quantum'],
                                  edgecolor=self.colors['quantum'])
            ax_circuit.add_patch(start_circle)

            # Gates - use simple boxes with letters
            gates = [('H', 0.3), ('X', 0.5), ('C', 0.7)]

            for gate_symbol, gate_x in gates:
                gate_box = Rectangle((gate_x - 0.04, y - 0.04), 0.08, 0.08,
                                     facecolor=self.colors['quantum'],
                                     edgecolor=self.colors['quantum'],
                                     alpha=0.3)
                ax_circuit.add_patch(gate_box)
                ax_circuit.text(gate_x, y, gate_symbol, ha='center', va='center',
                                fontsize=9, color=self.colors['bg_dark'], fontweight='bold')

        # Quantum entanglement visualization
        ax_entanglement = fig.add_subplot(gs[0, 1])
        ax_entanglement.set_facecolor(self.colors['bg_dark'])
        ax_entanglement.set_xlim(0, 1)
        ax_entanglement.set_ylim(0, 1)
        ax_entanglement.axis('off')

        ax_entanglement.text(0.5, 0.9, 'Feature Entanglement', ha='center', va='center',
                             fontsize=12, fontweight='bold', color=self.colors['quantum'])

        # Feature points
        center_x, center_y = 0.5, 0.5
        n_features = 6

        for i in range(n_features):
            angle = 2 * np.pi * i / n_features
            radius = 0.25
            x = center_x + radius * np.cos(angle)
            y = center_y + radius * np.sin(angle)

            # Feature point
            feature_circle = Circle((x, y), 0.03,
                                    facecolor=self.colors['quantum'],
                                    edgecolor=self.colors['quantum'])
            ax_entanglement.add_patch(feature_circle)

            # Feature label
            ax_entanglement.text(x, y + 0.05, f'F{i + 1}', ha='center', va='center',
                                 fontsize=9, color=self.colors['quantum'])

            # Entanglement lines to all other features
            for j in range(i + 1, n_features):
                angle_j = 2 * np.pi * j / n_features
                xj = center_x + radius * np.cos(angle_j)
                yj = center_y + radius * np.sin(angle_j)

                ax_entanglement.plot([x, xj], [y, yj],
                                     color=self.colors['quantum'], alpha=0.2, linewidth=1)

        # Superposition state in center
        superposition = Circle((center_x, center_y), 0.1,
                               facecolor=self.colors['quantum'],
                               edgecolor=self.colors['quantum'],
                               alpha=0.2)
        ax_entanglement.add_patch(superposition)
        ax_entanglement.text(center_x, center_y, '|Psi>', ha='center', va='center',
                             fontsize=16, color=self.colors['quantum'], fontweight='bold')

        # Mathematical formulation - using plain text
        ax_math = fig.add_subplot(gs[1, 0])
        ax_math.set_facecolor(self.colors['bg_dark'])
        ax_math.set_xlim(0, 1)
        ax_math.set_ylim(0, 1)
        ax_math.axis('off')

        equations = [
            '|Ψ⟩ = Σ α_i |f_i⟩',
            'α_i = exp(Wf_i) / Σ exp(Wf_j)',
            'E(f) = softmax(QK^T) V'
        ]

        for i, eq in enumerate(equations):
            ax_math.text(0.5, 0.8 - i * 0.2, eq, ha='center', va='center',
                         fontsize=14, color=self.colors['text'])

        ax_math.text(0.5, 0.2, 'Quantum-Inspired Formulations', ha='center', va='center',
                     fontsize=11, color=self.colors['quantum'], fontweight='bold')

        # Real-world analogy
        ax_analogy = fig.add_subplot(gs[1, 1])
        ax_analogy.set_facecolor(self.colors['bg_dark'])
        ax_analogy.set_xlim(0, 1)
        ax_analogy.set_ylim(0, 1)
        ax_analogy.axis('off')

        analogy_text = [
            'Quantum Analogy:',
            '• Superposition: Features exist in',
            '  multiple states simultaneously',
            '• Entanglement: Features are correlated',
            '  across different scales',
            '• Measurement: Collapse to specific',
            '  character recognition'
        ]

        for i, line in enumerate(analogy_text):
            ax_analogy.text(0.1, 0.9 - i * 0.12, line, ha='left', va='top',
                            fontsize=9 if i == 0 else 8,
                            color=self.colors['highlight'] if i == 0 else self.colors['text'])

        plt.tight_layout()
        return fig

    def create_attention_mechanism_fixed(self):
        """Create attention mechanism diagram with fixed math text"""
        fig = plt.figure(figsize=(12, 8))
        fig.patch.set_facecolor(self.colors['bg_dark'])

        gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.2, 1])

        # Title
        fig.suptitle('Self-Attention Mechanism for Global Context',
                     fontsize=16, fontweight='bold', color=self.colors['text'], y=0.98)

        # Character with attention weights
        ax_char = fig.add_subplot(gs[0, 0])
        ax_char.set_facecolor(self.colors['bg_dark'])
        ax_char.set_xlim(0, 1)
        ax_char.set_ylim(0, 1)
        ax_char.axis('off')

        # Use simple letter instead of Chinese character
        ax_char.text(0.5, 0.7, 'A', fontsize=48, ha='center', va='center',
                     color=self.colors['attention'], fontweight='bold')

        # Attention points
        attention_points = [
            (0.3, 0.8, 0.9, 'Top-left'),
            (0.7, 0.8, 0.8, 'Top-right'),
            (0.5, 0.9, 0.7, 'Top'),
            (0.5, 0.5, 0.5, 'Center'),
            (0.4, 0.3, 0.6, 'Bottom L'),
            (0.6, 0.3, 0.6, 'Bottom R')
        ]

        for x, y, weight, label in attention_points:
            # Attention circle
            radius = 0.03 + weight * 0.02
            circle = Circle((x, y), radius,
                            facecolor=self.colors['attention'],
                            edgecolor=self.colors['attention'],
                            alpha=min(0.9, weight))
            ax_char.add_patch(circle)

            # Connection to center
            ax_char.plot([0.5, x], [0.7, y],
                         color=self.colors['attention'], linewidth=weight * 2, alpha=0.4)

            # Label
            ax_char.text(x, y + 0.05, label, ha='center', va='bottom',
                         fontsize=7, color=self.colors['text'], alpha=0.8)

        # Attention head visualization
        ax_heads = fig.add_subplot(gs[0, 1])
        ax_heads.set_facecolor(self.colors['bg_dark'])
        ax_heads.set_xlim(0, 1)
        ax_heads.set_ylim(0, 1)
        ax_heads.axis('off')

        ax_heads.text(0.5, 0.9, 'Multi-Head Attention', ha='center', va='center',
                      fontsize=12, fontweight='bold', color=self.colors['attention'])

        # Multiple attention heads
        n_heads = 4
        head_height = 0.15

        for i in range(n_heads):
            y = 0.7 - i * head_height

            # Head representation
            head_box = Rectangle((0.2, y - 0.05), 0.6, 0.1,
                                 facecolor=self.colors['attention'],
                                 edgecolor=self.colors['attention'],
                                 alpha=0.2)
            ax_heads.add_patch(head_box)

            ax_heads.text(0.5, y, f'Head {i + 1}', ha='center', va='center',
                          fontsize=10, color=self.colors['attention'])

            # Q, K, V indicators
            indicators = [('Q', 0.3), ('K', 0.5), ('V', 0.7)]
            for label, x_pos in indicators:
                indicator = Circle((x_pos, y), 0.02,
                                   facecolor=self.colors['attention'],
                                   edgecolor=self.colors['attention'])
                ax_heads.add_patch(indicator)
                ax_heads.text(x_pos, y - 0.03, label, ha='center', va='top',
                              fontsize=7, color=self.colors['text'])

        # Attention computation - plain text
        ax_compute = fig.add_subplot(gs[1, 0])
        ax_compute.set_facecolor(self.colors['bg_dark'])
        ax_compute.set_xlim(0, 1)
        ax_compute.set_ylim(0, 1)
        ax_compute.axis('off')

        computation_text = [
            'Attention Computation:',
            'Attention(Q,K,V) = softmax(QK^T/√d_k) V',
            '',
            'Where:',
            '• Q: Query matrix',
            '• K: Key matrix',
            '• V: Value matrix',
            '• d_k: Dimension of keys'
        ]

        for i, line in enumerate(computation_text):
            y_pos = 0.9 - i * 0.1
            color = self.colors['attention'] if i == 0 else self.colors['text']
            fontsize = 11 if i == 0 else (10 if i == 1 else 9)
            ax_compute.text(0.05, y_pos, line, ha='left', va='top',
                            fontsize=fontsize, color=color)

        # Global context visualization
        ax_context = fig.add_subplot(gs[1, 1])
        ax_context.set_facecolor(self.colors['bg_dark'])
        ax_context.set_xlim(0, 1)
        ax_context.set_ylim(0, 1)
        ax_context.axis('off')

        ax_context.text(0.5, 0.9, 'Global Context Understanding', ha='center', va='center',
                        fontsize=12, fontweight='bold', color=self.colors['attention'])

        # Context connections
        center_x, center_y = 0.5, 0.5

        # Context points
        context_points = [
            ('Similar\nStrokes', 0.2, 0.7),
            ('Script\nStyle', 0.8, 0.7),
            ('Historical\nContext', 0.3, 0.3),
            ('Degradation\nPatterns', 0.7, 0.3)
        ]

        for label, x, y in context_points:
            # Connection line
            ax_context.plot([center_x, x], [center_y, y],
                            color=self.colors['attention'], alpha=0.4, linewidth=1.5)

            # Context point
            point = Circle((x, y), 0.05,
                           facecolor=self.colors['attention'],
                           edgecolor=self.colors['attention'],
                           alpha=0.3)
            ax_context.add_patch(point)

            ax_context.text(x, y, label, ha='center', va='center',
                            fontsize=8, color=self.colors['bg_dark'], fontweight='bold')

        # Center character
        center_char = Circle((center_x, center_y), 0.1,
                             facecolor=self.colors['attention'],
                             edgecolor=self.colors['attention'],
                             alpha=0.2)
        ax_context.add_patch(center_char)
        ax_context.text(center_x, center_y, 'A', ha='center', va='center',
                        fontsize=20, color=self.colors['attention'], fontweight='bold')

        plt.tight_layout()
        return fig

    def create_multi_task_diagram_fixed(self):
        """Create multi-task learning diagram with ASCII characters"""
        fig = plt.figure(figsize=(12, 8))
        fig.patch.set_facecolor(self.colors['bg_dark'])

        gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1, 1.2])

        # Title
        fig.suptitle('Multi-Task Learning Architecture',
                     fontsize=16, fontweight='bold', color=self.colors['text'], y=0.98)

        # Shared backbone
        ax_backbone = fig.add_subplot(gs[0, :])
        ax_backbone.set_facecolor(self.colors['bg_dark'])
        ax_backbone.set_xlim(0, 1)
        ax_backbone.set_ylim(0, 1)
        ax_backbone.axis('off')

        # Shared feature extraction
        backbone = Rectangle((0.1, 0.3), 0.8, 0.4,
                             facecolor=self.colors['multi_scale'],
                             edgecolor=self.colors['multi_scale'],
                             alpha=0.2)
        ax_backbone.add_patch(backbone)
        ax_backbone.text(0.5, 0.5, 'Shared Backbone\n(Multi-Scale + Quantum + Attention)',
                         ha='center', va='center', fontsize=12,
                         color=self.colors['text'], fontweight='bold')

        # Input
        input_arrow = Arrow(0.05, 0.5, 0.05, 0, width=0.02,
                            facecolor=self.colors['input'], edgecolor=self.colors['input'])
        ax_backbone.add_patch(input_arrow)
        ax_backbone.text(0.075, 0.6, 'Input\nFeatures', ha='center', va='center',
                         fontsize=9, color=self.colors['input'])

        # Task-specific branches
        ax_tasks = fig.add_subplot(gs[1, :])
        ax_tasks.set_facecolor(self.colors['bg_dark'])
        ax_tasks.set_xlim(0, 1)
        ax_tasks.set_ylim(0, 1)
        ax_tasks.axis('off')

        # Three task branches
        tasks = [
            ('Character\nRecognition', 0.25, 0.7, self.colors['output'],
             '399 character classes\n89.76% overall accuracy'),
            ('Script\nIdentification', 0.5, 0.7, self.colors['multi_scale'],
             '7 script families\n100% identification'),
            ('Degradation\nLevel', 0.75, 0.7, self.colors['attention'],
             '4 degradation levels\nRobust recognition')
        ]

        for name, x, y, color, metrics in tasks:
            # Task branch
            branch = FancyBboxPatch((x - 0.15, y - 0.15), 0.3, 0.3,
                                    boxstyle="round,pad=0.1",
                                    facecolor=color,
                                    edgecolor=color,
                                    alpha=0.15,
                                    linewidth=2)
            ax_tasks.add_patch(branch)

            # Task name
            ax_tasks.text(x, y, name, ha='center', va='center',
                          fontsize=11, fontweight='bold', color=color)

            # Connection from backbone
            ax_tasks.plot([x, x], [0.4, y - 0.15],
                          color=color, linewidth=2, alpha=0.5, linestyle='--')

            # Metrics
            ax_tasks.text(x, y - 0.25, metrics, ha='center', va='top',
                          fontsize=7, color=self.colors['text'], alpha=0.8)

            # Output examples - use ASCII
            if 'Character' in name:
                ax_tasks.text(x, y - 0.4, 'A, B, C, ...', ha='center', va='center',
                              fontsize=9, color=color)
            elif 'Script' in name:
                ax_tasks.text(x, y - 0.4, 'Latin, Arabic, Devanagari', ha='center', va='center',
                              fontsize=8, color=color)
            else:
                ax_tasks.text(x, y - 0.4, 'Clean, Mild, Moderate, Severe', ha='center', va='center',
                              fontsize=8, color=color)

        # Loss function visualization - plain text
        ax_loss = fig.add_subplot(gs[0, 0])
        ax_loss.set_facecolor(self.colors['bg_dark'])
        ax_loss.set_xlim(0, 1)
        ax_loss.set_ylim(0, 1)
        ax_loss.axis('off')

        loss_text = [
            'Multi-Task Loss:',
            'L = λ_c L_c + λ_s L_s + λ_d L_d',
            '',
            'Where:',
            'λ_c = 0.6 (Character)',
            'λ_s = 0.25 (Script)',
            'λ_d = 0.15 (Degradation)'
        ]

        for i, line in enumerate(loss_text):
            y_pos = 0.9 - i * 0.15
            color = self.colors['highlight'] if i == 0 else self.colors['text']
            fontsize = 11 if i == 0 else (10 if i == 1 else 9)
            ax_loss.text(0.1, y_pos, line, ha='left', va='top',
                         fontsize=fontsize, color=color)

        plt.tight_layout()
        return fig

    def _draw_quantum_circuit(self, ax, x, y):
        """Draw quantum circuit representation"""
        # Circuit box
        circuit_box = Rectangle((x - 1.5, y - 0.5), 3.0, 1.0,
                                facecolor=self.colors['quantum'],
                                edgecolor=self.colors['quantum'],
                                alpha=0.1)
        ax.add_patch(circuit_box)

        # Qubit lines
        for i in range(4):
            line_y = y + 0.3 - i * 0.2
            ax.plot([x - 1.3, x + 1.3], [line_y, line_y],
                    color=self.colors['quantum'], alpha=0.5, linewidth=1)

            # Qubit label
            ax.text(x - 1.4, line_y, f'q{i}', ha='right', va='center',
                    fontsize=8, color=self.colors['quantum'])

            # Gates
            gates_x = [x - 0.9, x - 0.3, x + 0.3, x + 0.9]
            for gate_x in gates_x:
                gate = Circle((gate_x, line_y), 0.03,
                              facecolor=self.colors['quantum'],
                              edgecolor=self.colors['quantum'])
                ax.add_patch(gate)

        ax.text(x, y - 0.7, 'Quantum Circuit (Simulated)', ha='center', va='center',
                fontsize=9, color=self.colors['quantum'])

    def _draw_multi_scale_viz(self, ax, x, y):
        """Draw multi-scale visualization"""
        scales = [(0.05, 3), (0.08, 5), (0.12, 7)]

        for i, (size, cells) in enumerate(scales):
            scale_x = x - 0.4 + i * 0.4

            # Scale box
            scale_box = Rectangle((scale_x - size / 2, y - size / 2), size, size,
                                  facecolor=self.colors['multi_scale'],
                                  edgecolor=self.colors['multi_scale'],
                                  alpha=0.2)
            ax.add_patch(scale_box)

            # Grid cells
            cell_size = size / cells
            for ci in range(cells):
                for cj in range(cells):
                    alpha = 0.3 + (ci + cj) * 0.02
                    cell = Rectangle((scale_x - size / 2 + ci * cell_size,
                                      y - size / 2 + cj * cell_size),
                                     cell_size * 0.9, cell_size * 0.9,
                                     facecolor=self.colors['multi_scale'],
                                     edgecolor=self.colors['multi_scale'],
                                     alpha=min(0.9, alpha))
                    ax.add_patch(cell)

            # Scale label
            ax.text(scale_x, y - size / 2 - 0.1, f'{cells}x{cells}', ha='center', va='top',
                    fontsize=8, color=self.colors['multi_scale'])

        ax.text(x, y - 0.7, 'Multi-Scale Kernels', ha='center', va='center',
                fontsize=9, color=self.colors['multi_scale'])

    def _draw_attention_viz(self, ax, x, y):
        """Draw attention visualization"""
        # Attention center
        center = Circle((x, y), 0.1,
                        facecolor=self.colors['attention'],
                        edgecolor=self.colors['attention'],
                        alpha=0.2)
        ax.add_patch(center)
        ax.text(x, y, 'O', ha='center', va='center',
                fontsize=16, color=self.colors['attention'])

        # Attention rays
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            angle_offset = angle + np.pi / 8  # Offset for better visual
            ray_length = 0.3
            x_end = x + ray_length * np.cos(angle_offset)
            y_end = y + ray_length * np.sin(angle_offset)

            ax.plot([x, x_end], [y, y_end],
                    color=self.colors['attention'], alpha=0.4, linewidth=1)

            # Attention point
            point = Circle((x_end, y_end), 0.02,
                           facecolor=self.colors['attention'],
                           edgecolor=self.colors['attention'])
            ax.add_patch(point)

        ax.text(x, y - 0.7, 'Multi-Head Attention', ha='center', va='center',
                fontsize=9, color=self.colors['attention'])


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    print("=" * 70)
    print("UNISCRIPT-QUANTUM RESEARCH PROJECT")
    print("ARCHITECTURAL VISUALIZATION SYSTEM")
    print("=" * 70)
    print("\nThis system creates professional architecture diagrams for:")
    print("1. Overall model architecture")
    print("2. Image analysis pipeline")
    print("3. Multi-scale feature extraction")
    print("4. Quantum-inspired processing")
    print("5. Attention mechanism")
    print("6. Multi-task learning")

    # Create visualizer instance
    visualizer = UniScriptQuantumVisualizer()

    # Generate all diagrams
    visualizer.create_all_diagrams()

    print("\n" + "=" * 70)
    print("DIAGRAMS SUCCESSFULLY GENERATED!")
    print("=" * 70)
    print("\nThe diagrams illustrate:")
    print("- How UniScript-Quantum analyzes images step-by-step")
    print("- Multi-scale feature extraction at different resolutions")
    print("- Quantum-inspired feature entanglement")
    print("- Self-attention for global context understanding")
    print("- Multi-task learning for comprehensive recognition")
    print("\nThese visualizations are suitable for:")
    print("- Research papers and publications")
    print("- Conference presentations")
    print("- Project documentation")
    print("- Thesis and dissertation materials")