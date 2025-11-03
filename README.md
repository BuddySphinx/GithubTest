# DGR De Novo Design Using Evo2

**De novo design of Diversity-Generating Retroelement (DGR) systems using the Evo2 genomic foundation model**

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-experimental-orange)

## Overview

This project provides a comprehensive framework for designing DGR (Diversity-Generating Retroelement) systems from scratch using **Evo2**, a large-scale genomic foundation model. DGR systems are sophisticated bacterial genetic elements that create targeted diversity in proteins through reverse transcription-based mutagenesis.

### What are DGR Systems?

DGR systems are natural "protein evolution engines" found in bacteria and bacteriophages. They consist of:

- **Template Region (TR)**: DNA sequence that serves as the source of genetic diversity
- **Variable Region (VR)**: Target protein-coding sequence that gets mutagenized
- **Reverse Transcriptase (RT)**: Enzyme that performs the mutagenesis process
- **Accessory Genes**: Helper proteins that enhance DGR functionality

DGRs enable bacteria to rapidly evolve specific proteins (like those involved in host recognition, immune evasion, or binding) without affecting the rest of their genome.

### What is Evo2?

Evo2 is a state-of-the-art genomic foundation model trained on vast amounts of DNA sequence data. It understands patterns in genomic sequences and can generate novel, functional DNA sequences for synthetic biology applications.

## Features

- **Complete DGR System Design**: Generate all components (TR, VR, RT, accessory genes) in one workflow
- **Organism-Specific Optimization**: Adapt designs for different bacterial hosts (E. coli, Bacillus, etc.)
- **Customizable Parameters**: Control diversity levels, protein functions, and RT fidelity
- **Comprehensive Analysis**: Automated quality assessment and functional prediction
- **Export Ready**: GenBank format output ready for DNA synthesis
- **Extensively Annotated**: Every line of code explained for educational purposes

## Installation

### Prerequisites

- Python 3.8 or higher
- (Optional but recommended) NVIDIA GPU with CUDA support for faster generation

### Quick Start

```bash
# Clone the repository
git clone https://github.com/BuddySphinx/GithubTest.git
cd GithubTest

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the example
python dgr_design_evo2.py
```

### GPU Support (Recommended)

For faster generation with GPU acceleration:

```bash
# Install PyTorch with CUDA support (example for CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Then install other requirements
pip install -r requirements.txt
```

## Usage

### Basic Example

```python
from dgr_design_evo2 import Evo2DGRDesigner

# Initialize the designer
designer = Evo2DGRDesigner(
    model_name="evo2-7b-base",
    device="cuda"  # Use "cpu" if no GPU available
)

# Design a complete DGR system
dgr_system = designer.design_complete_dgr_system(
    target_function="binding",       # Protein function
    organism_context="E.coli",       # Target organism
    include_accessory_genes=True     # Include helper genes
)

# Analyze the design
analysis = designer.analyze_dgr_system(dgr_system)

# Export to GenBank format
designer.export_to_genbank(dgr_system, "my_dgr_system.gb")
```

### Advanced Usage

#### Design Individual Components

```python
# Design just a template region
tr_design = designer.design_template_region(
    length=120,
    target_gc_content=50.0,
    temperature=1.0  # Higher = more diverse
)

# Design a variable region
vr_design = designer.design_variable_region(
    template_region=tr_design['sequence'],
    protein_function="catalytic",
    diversity_level="high"  # Options: low, moderate, high
)

# Design a reverse transcriptase
rt_design = designer.design_reverse_transcriptase(
    mutagenesis_pattern="A->NNN",
    fidelity="moderate"  # Options: low, moderate, high
)
```

#### Customize for Different Organisms

```python
# Design for different hosts
dgr_system_ecoli = designer.design_complete_dgr_system(
    organism_context="E.coli",
    target_function="binding"
)

dgr_system_bacillus = designer.design_complete_dgr_system(
    organism_context="Bacillus",
    target_function="catalytic"
)
```

## Project Structure

```
GithubTest/
├── dgr_design_evo2.py          # Main DGR design framework
├── example_usage.py             # Example usage script
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── dgr_system_design.gb        # Generated GenBank file (output)
└── dgr_analysis_report.txt     # Generated analysis report (output)
```

## Output Files

### GenBank File (`dgr_system_design.gb`)

Contains the complete DGR system with annotations:
- Ready for DNA synthesis (order from IDT, Twist, GenScript, etc.)
- Import into SnapGene, Benchling, or other sequence editors
- Use for cloning planning

### Analysis Report (`dgr_analysis_report.txt`)

Detailed analysis including:
- Overall quality score (0-100)
- TR-VR complementarity assessment
- RT quality metrics
- Mutagenic potential predictions
- Experimental recommendations

## Understanding the Code

The code is extensively annotated for beginners. Each section includes:

- **Detailed comments** explaining what each line does
- **Docstrings** describing function purposes and parameters
- **Conceptual explanations** of how Evo2 and DGR systems work
- **Examples** showing expected inputs and outputs

### Key Code Sections

1. **Part 1-2**: Evo2 setup and DNA utilities
2. **Part 3**: Template region design
3. **Part 4**: Variable region design
4. **Part 5**: Reverse transcriptase design
5. **Part 6**: Complete system assembly
6. **Part 7**: Analysis and export functions
7. **Part 8**: Helper functions
8. **Part 9**: Example usage

## Educational Resources

### For Understanding DGR Systems

- [DGR Review Paper](https://doi.org/10.1146/annurev-genet-102108-134500) - Comprehensive overview
- [DGR Mechanism](https://doi.org/10.1016/j.molcel.2011.10.019) - How DGRs work
- [Natural DGR Examples](https://doi.org/10.1093/nar/gkw1295) - Database of known DGRs

### For Understanding Evo2

- [Evo Model Paper](https://arcinstitute.org/news/evo) - Arc Institute's Evo announcement
- [Genomic LLMs](https://doi.org/10.1101/2024.02.27.582234) - Foundation models for genomics
- [Transformer Models](https://arxiv.org/abs/1706.03762) - Understanding the architecture

### For Synthetic Biology Beginners

- Start with the extensively commented code in `dgr_design_evo2.py`
- Read the docstrings for each function
- Follow the example in `example_usage.py`
- Check the analysis reports to understand quality metrics

## Limitations and Considerations

### Current Limitations

1. **Evo2 Access**: This code uses simulated sequence generation. For actual Evo2 usage, you'll need access to the real model
2. **Experimental Validation**: Generated designs are computational predictions and require wet-lab validation
3. **Host Specificity**: Designs may need optimization for specific bacterial strains
4. **Computational Resources**: Large models require significant RAM/VRAM (8GB+ recommended)

### Important Notes

- **This is a research tool**: Designed systems should be validated experimentally
- **Safety First**: Follow biosafety guidelines when working with synthetic genetic elements
- **Iterative Process**: Design → Synthesize → Test → Refine
- **Consult Experts**: Work with molecular biologists familiar with DGR systems

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'evo'`
**Solution**: The Evo2 model may need separate installation or HuggingFace access. Check the latest Evo2 documentation.

**Issue**: CUDA out of memory errors
**Solution**:
- Use CPU instead: `device="cpu"`
- Reduce model size: use a smaller Evo variant
- Increase GPU memory or use model quantization

**Issue**: Generated sequences have extreme GC content
**Solution**: Adjust `target_gc_content` parameter and regenerate

**Issue**: Low TR-VR complementarity scores
**Solution**: Increase `identity_target` in VR generation or redesign with different parameters

## Contributing

Contributions are welcome! Areas for improvement:

- Integration with real Evo2 model
- Additional organism-specific promoters/terminators
- Structure-based protein design validation
- Experimental validation data integration
- Additional export formats (FASTA, SBOL, etc.)

## Citation

If you use this code in your research, please cite:

```bibtex
@software{dgr_evo2_design,
  title = {DGR De Novo Design Using Evo2},
  author = {GithubTest Contributors},
  year = {2025},
  url = {https://github.com/BuddySphinx/GithubTest}
}
```

## License

This project is provided for educational and research purposes. Please ensure compliance with:
- Evo2 model usage terms
- Biosafety regulations in your jurisdiction
- Institutional review boards if applicable

## Contact

For questions, issues, or suggestions:
- Open an issue on GitHub
- Check the documentation in the code comments
- Consult the referenced papers for theoretical background

## Acknowledgments

- **Arc Institute** for developing the Evo genomic foundation model
- **DGR researchers** whose work has elucidated these fascinating systems
- **Open-source community** for the excellent Python libraries used in this project

---

**Happy DGR Designing!** 🧬