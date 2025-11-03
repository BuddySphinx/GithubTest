#!/usr/bin/env python3
"""
Example Usage: DGR De Novo Design with Evo2

This script demonstrates various ways to use the DGR design system.
Perfect for getting started with DGR design!

Run this script with: python example_usage.py
"""

from dgr_design_evo2 import Evo2DGRDesigner


# ============================================================================
# EXAMPLE 1: Complete DGR System Design (Recommended for Beginners)
# ============================================================================

def example_1_complete_system():
    """
    Design a complete DGR system with all components.
    This is the easiest way to get started.
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: Complete DGR System Design")
    print("="*70 + "\n")

    # Step 1: Create the designer
    # -------------------------------------------------------------------------
    # The designer is your main interface to Evo2
    # Change device to "cuda" if you have a GPU for faster generation
    designer = Evo2DGRDesigner(
        model_name="evo2-7b-base",  # 7 billion parameter model
        device="cpu"                 # Use "cuda" for GPU
    )

    # Step 2: Design the complete system
    # -------------------------------------------------------------------------
    # This single function call designs everything:
    # - Template region
    # - Variable region
    # - Reverse transcriptase
    # - Accessory genes
    # - Promoters and terminators
    dgr_system = designer.design_complete_dgr_system(
        target_function="binding",       # What should the protein do?
        organism_context="E.coli",       # What organism will host this?
        include_accessory_genes=True     # Include helper genes?
    )

    # Step 3: Analyze the design
    # -------------------------------------------------------------------------
    # Get quality metrics and recommendations
    analysis = designer.analyze_dgr_system(dgr_system)

    # Step 4: Export the results
    # -------------------------------------------------------------------------
    # Save as GenBank file for DNA synthesis
    designer.export_to_genbank(dgr_system, "example1_dgr_system.gb")

    print(f"\n✅ Example 1 Complete!")
    print(f"   Check output files:")
    print(f"   - example1_dgr_system.gb (GenBank format)")
    print(f"   Quality score: {analysis['overall_assessment']['score']:.1f}/100\n")


# ============================================================================
# EXAMPLE 2: Design Individual Components
# ============================================================================

def example_2_individual_components():
    """
    Design DGR components one at a time for more control.
    Useful when you want to customize specific parts.
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: Individual Component Design")
    print("="*70 + "\n")

    designer = Evo2DGRDesigner(model_name="evo2-7b-base", device="cpu")

    # Design only a Template Region
    # -------------------------------------------------------------------------
    print("Designing Template Region...")
    tr_design = designer.design_template_region(
        length=120,                 # Length in base pairs
        target_gc_content=50.0,     # GC percentage
        temperature=1.0             # Diversity (0.0 = conservative, 2.0 = creative)
    )
    print(f"✅ Template Region: {tr_design['length']} bp")
    print(f"   GC content: {tr_design['gc_content']}%")
    print(f"   Mutagenic positions: {tr_design['mutagenic_count']}\n")

    # Design only a Variable Region
    # -------------------------------------------------------------------------
    print("Designing Variable Region...")
    vr_design = designer.design_variable_region(
        template_region=tr_design['sequence'],
        protein_function="catalytic",   # Options: binding, catalytic, structural
        diversity_level="high"          # Options: low, moderate, high
    )
    print(f"✅ Variable Region: {vr_design['length']} bp")
    print(f"   Protein length: {vr_design['protein_length']} amino acids")
    print(f"   Complementarity: {vr_design['complementarity_score']:.2f}\n")

    # Design only a Reverse Transcriptase
    # -------------------------------------------------------------------------
    print("Designing Reverse Transcriptase...")
    rt_design = designer.design_reverse_transcriptase(
        mutagenesis_pattern="A->NNN",  # What mutations to introduce
        fidelity="moderate"            # Options: low, moderate, high
    )
    print(f"✅ Reverse Transcriptase: {rt_design['length']} bp")
    print(f"   Protein length: {rt_design['protein_length']} amino acids")
    print(f"   Predicted activity: {rt_design['predicted_activity']}\n")

    print("✅ Example 2 Complete!\n")


# ============================================================================
# EXAMPLE 3: Design for Different Target Functions
# ============================================================================

def example_3_different_functions():
    """
    Create DGR systems optimized for different protein functions.
    Shows how to customize for specific applications.
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: Different Target Functions")
    print("="*70 + "\n")

    designer = Evo2DGRDesigner(model_name="evo2-7b-base", device="cpu")

    # Design for protein-protein binding
    # -------------------------------------------------------------------------
    print("1. Designing DGR for BINDING function...")
    dgr_binding = designer.design_complete_dgr_system(
        target_function="binding",
        organism_context="E.coli",
        include_accessory_genes=False  # Minimal system
    )
    print(f"   Total length: {dgr_binding['total_length']:,} bp\n")

    # Design for catalytic activity
    # -------------------------------------------------------------------------
    print("2. Designing DGR for CATALYTIC function...")
    dgr_catalytic = designer.design_complete_dgr_system(
        target_function="catalytic",
        organism_context="E.coli",
        include_accessory_genes=False
    )
    print(f"   Total length: {dgr_catalytic['total_length']:,} bp\n")

    # Design for structural protein
    # -------------------------------------------------------------------------
    print("3. Designing DGR for STRUCTURAL function...")
    dgr_structural = designer.design_complete_dgr_system(
        target_function="structural",
        organism_context="E.coli",
        include_accessory_genes=False
    )
    print(f"   Total length: {dgr_structural['total_length']:,} bp\n")

    print("✅ Example 3 Complete!\n")


# ============================================================================
# EXAMPLE 4: Design for Different Organisms
# ============================================================================

def example_4_different_organisms():
    """
    Create DGR systems optimized for different bacterial hosts.
    Each organism gets appropriate promoters and codon usage.
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: Different Organism Contexts")
    print("="*70 + "\n")

    designer = Evo2DGRDesigner(model_name="evo2-7b-base", device="cpu")

    # Design for E. coli (most common lab strain)
    # -------------------------------------------------------------------------
    print("1. Designing for E. coli...")
    dgr_ecoli = designer.design_complete_dgr_system(
        target_function="binding",
        organism_context="E.coli",
        include_accessory_genes=True
    )
    print(f"   GC content: {dgr_ecoli['gc_content']}%\n")

    # Design for Bacillus (high GC organism)
    # -------------------------------------------------------------------------
    print("2. Designing for Bacillus...")
    dgr_bacillus = designer.design_complete_dgr_system(
        target_function="binding",
        organism_context="Bacillus",
        include_accessory_genes=True
    )
    print(f"   GC content: {dgr_bacillus['gc_content']}%\n")

    print("✅ Example 4 Complete!\n")


# ============================================================================
# EXAMPLE 5: Analysis and Quality Control
# ============================================================================

def example_5_analysis():
    """
    Demonstrate comprehensive analysis features.
    Shows how to evaluate design quality.
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: Analysis and Quality Control")
    print("="*70 + "\n")

    designer = Evo2DGRDesigner(model_name="evo2-7b-base", device="cpu")

    # Design a system
    # -------------------------------------------------------------------------
    print("Designing DGR system...\n")
    dgr_system = designer.design_complete_dgr_system(
        target_function="binding",
        organism_context="E.coli",
        include_accessory_genes=True
    )

    # Perform detailed analysis
    # -------------------------------------------------------------------------
    print("Analyzing design quality...\n")
    analysis = designer.analyze_dgr_system(dgr_system)

    # Print key quality metrics
    # -------------------------------------------------------------------------
    print("=" * 70)
    print("QUALITY METRICS")
    print("=" * 70)

    print(f"\n1. Overall Assessment:")
    print(f"   Score: {analysis['overall_assessment']['score']:.1f}/100")
    print(f"   Grade: {analysis['overall_assessment']['grade']}")
    print(f"   Confidence: {analysis['overall_assessment']['confidence']}")
    print(f"   Ready for synthesis: {analysis['overall_assessment']['ready_for_synthesis']}")

    print(f"\n2. Template-Variable Alignment:")
    print(f"   Alignment score: {analysis['tr_vr_alignment']['score']:.2f}")
    print(f"   Status: {analysis['tr_vr_alignment']['status']}")

    print(f"\n3. Reverse Transcriptase Quality:")
    print(f"   Protein length: {analysis['rt_quality']['length']} aa")
    print(f"   Length status: {analysis['rt_quality']['length_status']}")
    print(f"   Conserved motifs: {analysis['rt_quality']['motifs_found']}")

    print(f"\n4. Mutagenic Potential:")
    print(f"   Mutagenic positions: {analysis['mutagenic_potential']['mutagenic_positions']}")
    print(f"   Mutation rate: {analysis['mutagenic_potential']['mutation_rate']:.1f}%")
    print(f"   Expected diversity: {analysis['mutagenic_potential']['expected_diversity']}")

    print(f"\n5. Sequence Quality:")
    print(f"   Issues found: {analysis['sequence_quality']['issues_found']}")
    print(f"   Status: {analysis['sequence_quality']['status']}")
    if analysis['sequence_quality']['issues']:
        print(f"   Issues:")
        for issue in analysis['sequence_quality']['issues']:
            print(f"      - {issue}")

    # Export with analysis
    # -------------------------------------------------------------------------
    print(f"\n" + "=" * 70)
    print("EXPORTING RESULTS")
    print("=" * 70 + "\n")

    designer.export_to_genbank(dgr_system, "example5_analyzed_dgr.gb")
    print(f"✅ GenBank file: example5_analyzed_dgr.gb")

    # Save detailed report
    with open("example5_quality_report.txt", 'w') as f:
        f.write("DGR DESIGN QUALITY REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Overall Score: {analysis['overall_assessment']['score']:.1f}/100\n")
        f.write(f"Grade: {analysis['overall_assessment']['grade']}\n\n")
        f.write("RECOMMENDATIONS:\n")
        for rec in dgr_system['recommendations']:
            f.write(f"{rec}\n")

    print(f"✅ Quality report: example5_quality_report.txt\n")
    print("✅ Example 5 Complete!\n")


# ============================================================================
# EXAMPLE 6: Quick Start (Minimal Code)
# ============================================================================

def example_6_quick_start():
    """
    The absolute minimal code to design a DGR system.
    Perfect for quick prototyping.
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: Quick Start (Minimal Code)")
    print("="*70 + "\n")

    # This is ALL you need for a basic DGR system!
    # -------------------------------------------------------------------------
    designer = Evo2DGRDesigner()
    dgr = designer.design_complete_dgr_system()
    designer.export_to_genbank(dgr, "example6_minimal.gb")

    print(f"✅ DGR system designed and exported!")
    print(f"   File: example6_minimal.gb")
    print(f"   Length: {dgr['total_length']:,} bp\n")


# ============================================================================
# MAIN FUNCTION - Run All Examples
# ============================================================================

def main():
    """
    Run examples based on user choice.
    """
    print("\n" + "="*70)
    print("  DGR DESIGN WITH EVO2 - EXAMPLE USAGE")
    print("="*70)
    print("\nAvailable examples:")
    print("  1. Complete DGR System Design (Recommended)")
    print("  2. Individual Component Design")
    print("  3. Different Target Functions")
    print("  4. Different Organism Contexts")
    print("  5. Analysis and Quality Control")
    print("  6. Quick Start (Minimal Code)")
    print("  7. Run ALL examples")
    print("  0. Exit")

    choice = input("\nWhich example would you like to run? (0-7): ").strip()

    if choice == "1":
        example_1_complete_system()
    elif choice == "2":
        example_2_individual_components()
    elif choice == "3":
        example_3_different_functions()
    elif choice == "4":
        example_4_different_organisms()
    elif choice == "5":
        example_5_analysis()
    elif choice == "6":
        example_6_quick_start()
    elif choice == "7":
        print("\n🚀 Running all examples...\n")
        example_1_complete_system()
        example_2_individual_components()
        example_3_different_functions()
        example_4_different_organisms()
        example_5_analysis()
        example_6_quick_start()
        print("\n" + "="*70)
        print("🎉 ALL EXAMPLES COMPLETED!")
        print("="*70 + "\n")
    elif choice == "0":
        print("\nExiting. Happy DGR designing! 🧬\n")
    else:
        print("\n❌ Invalid choice. Please run again and select 0-7.\n")


if __name__ == "__main__":
    """
    Entry point when script is run directly.

    To run:
        python example_usage.py

    To run a specific example in Python:
        from example_usage import example_1_complete_system
        example_1_complete_system()
    """
    main()
